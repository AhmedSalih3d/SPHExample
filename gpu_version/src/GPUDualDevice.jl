"""
Dual-GPU spatial domain-decomposition solver for SPHExampleGPU.

Splits a uniform-resolution 2D or 3D SPH simulation across two CUDA devices at a
shared cell-face cut plane along a chosen axis (default: longest fluid span).
Each GPU owns its spatial half (`x[axis] < cut` on rank 1, `x[axis] >= cut` on
rank 2), keeps a cell-sorted `[owned + halo]` local particle pool backed by
capacity-preserving device allocations (no owned/sorted duplication), and reuses
the package's full gather, partitioned, packed, spherical-clipping, mDBC,
Updated-mDBC, shifting, damping, external-force, and Antuono-diffusion kernels.

Between cell-list rebuilds, halo membership stays fixed using a conservative
displacement skin (`halo_skin`) plus any mDBC ghost-point reach past the cut.
Per-stage halo exchanges pack updated `(Position, Velocity, Density)` records
on each rank's dedicated `copy_stream`, transfer via direct peer-to-peer DMA
(`cuMemcpyPeerAsync`) or portable page-locked host staging (`MEMHOSTALLOC_PORTABLE`)
when P2P is unavailable, and unpack into halo slots while `compute_stream`
simultaneously evaluates strictly interior owned particles whose entire neighbor
stencil avoids every halo cell. At rebuild boundaries, particles that crossed
the cut migrate cleanly and optional whole-cell dynamic load balancing shifts
the cut using a lightweight 1D `H`-cell histogram.

Pass `devices = (0, 0)` in [`DualGPUConfig`](@ref) to exercise the full dual-rank
domain decomposition, halo exchange, migration, and output-stitching pipeline on
a single-GPU workstation.
"""
module GPUDualDevice

export DualGPU, DualGPUConfig, dual_gpu_available, dual_gpu_devices, benchmark_dual_gpu_link, resolve_dual_gpu_config

using CUDA
using StaticArrays
using LinearAlgebra
using Printf
using TimerOutputs
using Logging

using ..SimulationEquations
using ..SimulationGeometry
using ..AuxiliaryFunctions
using ..SimulationMetaDataConfiguration
using ..SimulationMetaDataConfiguration: mirror_wall_viscosity, free_slip_wall_viscosity, normal_wall_impedance,
    is_planar_shifting, is_consistent_shifting, is_concentration_shifting, host_position_float_type,
    periodic_images_enabled, WallContactMDBC, shifting_ricci
using ..PeriodicBoundaries: AbstractPeriodicBoundary, PeriodicBoundary, PeriodicBox,
    wrap_periodic_position, periodic_min_span, periodic_inside, shift_periodic_origin, periodic_expansion_flags
using ..SimulationConstantsConfiguration
using ..SimulationLoggerConfiguration
using ..PreProcess
using ..ProduceHDFVTK
using ..SPHMeasurements: MeasurementConfig, has_measurements, required_particle_fields
using ..OpenExternalPrograms
using ..SPHKernels
using ..SPHViscosityModels
using ..SPHDensityDiffusionModels
using ..SPHDensityDiffusionModels: AbstractFourtakasDiffusion
using ..Constraints: RigidBodyDynamics
using ..GPUReductions
using ..GPUStepState
using ..ExternalForces: prepare_external_forces, launch_external_forces!
using ..DampingZones: prepare_damping, shift_damping, launch_damping!
using ..GPUCellGrid
using ..GPUCellGrid: cell_coords, bin_scale, axis_reach, global_coords, is_sparse, host_cell_grid,
    YMajorCellGrid, SplitXCellGrid, brick_shift_x, brick_shift_yz
using ..GPUL2Policy: L2AccessPolicy, activate_l2_set_aside!, restore_l2_set_aside!
using ..GPUKernels
using ..GPUPPE
using ..GPUKernels: launch_updated_mdbc!, launch_salih_bc!, launch_fluid_wall_normals!, launch_rk4_stage!, launch_rk4_final!,
    launch_refresh_floating_ghosts!, launch_step_reduction!, ContiguousTargets,
    store_vel_rho_state!, store_pos_cell_overflow!, store_inverse_density!, store_pressure!,
    launch_renormalized_density_gradient!, step_reduce, choose_lanes, choose_interaction_threads,
    _load_partial4, step_reduce_max4, _nonneg_sqrt
using ..GPUPairwiseTimesteps: reset_pair_signal!
using ..GPUDivergenceCleaning: DivergenceCleaning, CleaningWorkspace, validate_cleaning, cleaning_fields, cleaning_configuration
using ..GPUConservativePressure
using ..GPUConservativePressure: ConservativePressure, ConservativePressureState, ConservativePressureWorkspace,
    _cp_uses_advect_shift, launch_conservative_pressure_advect_shift!
using ..OpenBoundaries: OpenChannel, ImpingingJet, SpinningInlet,
    prepare_open_boundary, launch_open_boundary_values!, launch_open_boundary_events!, open_boundary_state
using ..PrescribedRotation: RotationMotion, prepare_rotation, launch_rotation!
using ..PrescribedMotions: PrescribedMotion, MotionSystem, motion_position, motion_velocity,
    combine_motions, validate_simple_mdbc_motion, validate_periodic_motion
import ..PrescribedRotation
import ..PrescribedMotions
using ..MotionStageSampling: MotionStageSampler
using ..GPUFloating
using ..GPUFloating: FloatingArrays, initialize_floating_velocities!, launch_floating_forces!, launch_floating_update!,
    prepare_floating_rk4, launch_floating_rk4_stage!, launch_floating_rk4_final!,
    launch_floating_particles!, launch_floating_derivative!, floating_state, freeze_body_state!,
    floating_spring_state, attach_rigid_dynamics, prepare_rigid_stage!, solve_rigid_stage!,
    rigid_configuration, initialize_rigid_velocities!, rigid_dynamics_state, rigid_timestep_controller
using ..GPUConfiguration: effective_configuration, log_effective_configuration
using ..SimulationResults: SimulationResult
using ..SimulationRestart: RestartCheckpoint, load_restart_checkpoint, prepare_restart!
using ..LiveViewerModule: LiveViewer, begin_simulation!, publish_host_frame!, publish_telemetry!,
                          publish_measurement_sample!, end_simulation!, resolve_live_viewer,
                          wait_for_live_step!, build_simulation_metadata_json
using ..SPHCellList
using ..SPHCellList: GPUParticles, GPUSupportArrays, MotionArrays,
    dual_gpu_available, resolve_dual_gpu_config, run_dual_variable_resolution,
    rebuild_cell_list!, predictor_arrays, predictor_density, predictor_vel_rho, accepted_vel_rho,
    has_canonical_pos4, has_canonical_vel_rho, has_canonical_vel_rho_p,
    canonical_pos4_enabled, canonical_vel_rho_enabled, canonical_vel_rho_p_enabled,
    predictor_fusion_enabled, corrector_fusion_enabled,
    origin_shift_enabled, compute_position_origin,
    next_output_time, output_deadline, GridExportSchedule, grid_export_due, advance_grid_export!,
    validate_shifting, resolve_pair_coordinates, periodic_bounds,
    dual_time_step, reference_viscous_limit, grid_freeze_state, periodic_particle_state

import StructArrays: StructArray, components

#---------------------------------------------------------------
# Public configuration & hardware discovery API
#---------------------------------------------------------------

"""
    DualGPUConfig(; devices = nothing, split_axis = :auto, cut = nothing,
                    transfer_mode = :auto, overlap_communication = true,
                    rebalance_every = cut === nothing ? 8 : 0,
                    rebalance_threshold = 0.08, halo_skin_factor = 1.5,
                    capacity_headroom = 1.25, dt_sync_every = 1,
                    dt_sync_margin = 0.95, zero_copy_stats = true)

Configure dual-GPU spatial domain decomposition for [`RunSimulation`](@ref) via
`SimDualGPU = DualGPUConfig(...)`.

- `devices`: `nothing` selects `(0, 1)` on a multi-GPU machine. Pass a 2-tuple of
  0-based CUDA device ordinals (or `CuDevice`s), such as `(0, 1)` on a dual-GPU PC
  or `(0, 0)` for virtual single-GPU dual-partition validation.
- `split_axis`: `:auto` (longest fluid bounding-box axis), `:x` (`1`), `:y` (`2`),
  or `:z` (`3`).
- `cut`: optional world-space cut coordinate along `split_axis` (snapped to a
  coarse `H`-cell face when `nothing`, or used directly when provided).
- `transfer_mode`: `:auto` enables direct peer-to-peer DMA (`cuMemcpyPeerAsync`)
  when both GPUs support bidirectional peer access and otherwise uses reusable
  portable page-locked host staging (`MEMHOSTALLOC_PORTABLE`); `:p2p` requires
  peer access (or same-device D2D); `:host_staged` forces pinned host staging.
- `overlap_communication`: overlap halo pack, transfer, and unpack on a dedicated
  `copy_stream` with strictly interior owned interactions on `compute_stream`.
- `rebalance_every`: check owned-fluid balance every `N` cell-list rebuilds and
  shift the cut by whole `H`-cells when imbalance exceeds `rebalance_threshold`
  (`0` keeps the initial cut static).
- `halo_skin_factor`: displacement skin width in multiples of smoothing length `h`
  added to the interaction radius `H` so halo membership stays static between
  cell-list rebuilds (`>= 0.5`, default `1.5`).
- `capacity_headroom`: initial per-rank device capacity multiplier (`>= 1.05`,
  default `1.25`) to absorb migration without frequent reallocations.
- `dt_sync_every`: synchronize the global adaptive timestep and rebuild stats
  across both GPUs every `M` steps inside multi-step batches (`>= 1`, default `1`
  for exact single-GPU timestep parity; values such as `4`–`8` remove per-step
  inter-GPU stats barriers while holding a conservative locked `dt`).
- `dt_sync_margin`: conservative timestep safety factor applied when
  `dt_sync_every > 1` (`0.5 <= m <= 1.0`, default `0.95`).
- `zero_copy_stats`: use portable device-mapped pinned host memory
  (`MEMHOSTALLOC_PORTABLE | MEMHOSTALLOC_DEVICEMAP`) for the tiny stats exchange
  in `:host_staged` mode (and direct VRAM read in `:same_device` mode), removing
  the separate D2H/H2D copy-engine DMA nodes on every sync step (default `true`).
"""
struct DualGPUConfig
    devices::Union{Nothing, Tuple{Int, Int}}
    split_axis::Symbol
    cut::Union{Nothing, Float64}
    transfer_mode::Symbol
    overlap_communication::Bool
    rebalance_every::Int
    rebalance_threshold::Float64
    halo_skin_factor::Float64
    capacity_headroom::Float64
    fallback_single_gpu::Bool
    virtual_single_gpu::Bool
    dt_sync_every::Int
    dt_sync_margin::Float64
    zero_copy_stats::Bool
end

"""
    DualGPU

Ergonomic alias for [`DualGPUConfig`](@ref). Enables dual-GPU execution via
either `RunSimulation(...; SimDualGPU = ...)` or
`SimulationMetaData(...; GPUDualGPU = ...)`.

Convenient shorthands accepted by both `SimDualGPU` and `GPUDualGPU`:
- `true` or `DualGPU()` — split across CUDA devices `(0, 1)` (requires >= 2 GPUs).
- `:auto` or `DualGPU(:auto)` — split across `(0, 1)` when >= 2 GPUs are present,
  otherwise run seamlessly on single GPU.
- `:virtual` or `DualGPU(:virtual)` — split across `(0, 1)` on >= 2 GPUs, or
  virtual `(0, 0)` dual-partition on a 1-GPU workstation.
- `(d0, d1)` or `DualGPU(d0, d1)` — split across explicit 0-based CUDA devices.
- `:x`, `:y`, `:z` or `DualGPU(:x; ...)` — split along the chosen axis.
- `false` or `nothing` — disable Dual-GPU (single GPU).
"""
const DualGPU = DualGPUConfig

function _parse_device_ordinal(d)
    d isa CuDevice && return Int(CUDA.deviceid(d))
    d isa Integer && !(d isa Bool) && d >= 0 && return Int(d)
    throw(ArgumentError("DualGPUConfig device entries must be nonnegative 0-based integers or CuDevices, got $d"))
end

function _parse_split_axis(axis)
    axis === :auto && return :auto
    (axis === :x || axis === 1) && return :x
    (axis === :y || axis === 2) && return :y
    (axis === :z || axis === 3) && return :z
    throw(ArgumentError("DualGPUConfig split_axis must be :auto, :x/:y/:z, or 1/2/3, got $axis"))
end

function DualGPUConfig(;
        devices = nothing,
        split_axis = :auto,
        cut = nothing,
        transfer_mode::Symbol = :auto,
        overlap_communication::Bool = true,
        rebalance_every::Integer = cut === nothing ? 8 : 0,
        rebalance_threshold::Real = 0.08,
        halo_skin_factor::Real = 1.5,
        capacity_headroom::Real = 1.25,
        fallback_single_gpu::Bool = false,
        virtual_single_gpu::Bool = false,
        dt_sync_every::Integer = 1,
        dt_sync_margin::Real = 0.95,
        zero_copy_stats::Bool = true)
    if devices === :auto
        devices = nothing
        fallback_single_gpu = true
    elseif devices === :virtual
        devices = nothing
        virtual_single_gpu = true
    end
    parsed_devices = if devices === nothing
        nothing
    elseif devices isa Tuple && length(devices) == 2
        (_parse_device_ordinal(devices[1]), _parse_device_ordinal(devices[2]))
    elseif devices isa AbstractVector && length(devices) == 2
        (_parse_device_ordinal(devices[1]), _parse_device_ordinal(devices[2]))
    else
        throw(ArgumentError("DualGPUConfig devices must be nothing, :auto, :virtual, or a 2-element tuple/vector of device ordinals, got $devices"))
    end
    parsed_axis = _parse_split_axis(split_axis)
    parsed_cut = if cut === nothing
        nothing
    else
        v = Float64(cut)
        isfinite(v) || throw(ArgumentError("DualGPUConfig cut must be finite, got $cut"))
        v
    end
    transfer_mode in (:auto, :p2p, :host_staged) ||
        throw(ArgumentError("DualGPUConfig transfer_mode must be :auto, :p2p, or :host_staged, got $transfer_mode"))
    rebalance_every >= 0 ||
        throw(ArgumentError("DualGPUConfig rebalance_every must be nonnegative, got $rebalance_every"))
    rthresh = Float64(rebalance_threshold)
    (isfinite(rthresh) && 0.0 < rthresh < 1.0) ||
        throw(ArgumentError("DualGPUConfig rebalance_threshold must lie in (0, 1), got $rebalance_threshold"))
    skin = Float64(halo_skin_factor)
    (isfinite(skin) && skin >= 0.5) ||
        throw(ArgumentError("DualGPUConfig halo_skin_factor must be finite and at least 0.5, got $halo_skin_factor"))
    headroom = Float64(capacity_headroom)
    (isfinite(headroom) && headroom >= 1.05) ||
        throw(ArgumentError("DualGPUConfig capacity_headroom must be finite and at least 1.05, got $capacity_headroom"))
    dtsync = Int(dt_sync_every)
    dtsync >= 1 ||
        throw(ArgumentError("DualGPUConfig dt_sync_every must be at least 1, got $dt_sync_every"))
    dtmargin = Float64(dt_sync_margin)
    (isfinite(dtmargin) && 0.5 <= dtmargin <= 1.0) ||
        throw(ArgumentError("DualGPUConfig dt_sync_margin must lie in [0.5, 1.0], got $dt_sync_margin"))
    return DualGPUConfig(parsed_devices, parsed_axis, parsed_cut, transfer_mode,
        Bool(overlap_communication), Int(rebalance_every), rthresh, skin, headroom,
        Bool(fallback_single_gpu), Bool(virtual_single_gpu),
        dtsync, dtmargin, Bool(zero_copy_stats))
end

# Ergonomic positional constructors for `DualGPU(...)` / `DualGPUConfig(...)`
DualGPUConfig(d0::Union{Integer, CuDevice}, d1::Union{Integer, CuDevice}; kwargs...) =
    DualGPUConfig(; devices = (d0, d1), kwargs...)
DualGPUConfig(devices::Union{Tuple{Any, Any}, AbstractVector}; kwargs...) =
    DualGPUConfig(; devices, kwargs...)
function DualGPUConfig(mode::Symbol; kwargs...)
    mode === :auto && return DualGPUConfig(; fallback_single_gpu = true, kwargs...)
    mode === :virtual && return DualGPUConfig(; virtual_single_gpu = true, kwargs...)
    mode in (:x, :y, :z) && return DualGPUConfig(; split_axis = mode, kwargs...)
    throw(ArgumentError("DualGPU positional symbol must be :auto, :virtual, :x, :y, or :z, got :$mode"))
end
DualGPUConfig(enabled::Bool; kwargs...) = enabled ? DualGPUConfig(; kwargs...) : nothing

function Base.show(io::IO, cfg::DualGPUConfig)
    devs = cfg.devices !== nothing ? string(cfg.devices) :
           cfg.virtual_single_gpu ? ":virtual" :
           cfg.fallback_single_gpu ? ":auto" : "(0, 1)"
    print(io, "DualGPU(devices=", devs, ", split_axis=:", cfg.split_axis)
    cfg.cut !== nothing && print(io, ", cut=", cfg.cut)
    print(io, ", transfer_mode=:", cfg.transfer_mode,
          ", overlap=", cfg.overlap_communication,
          ", rebalance_every=", cfg.rebalance_every,
          ", halo_skin_factor=", cfg.halo_skin_factor)
    cfg.dt_sync_every > 1 && print(io, ", dt_sync_every=", cfg.dt_sync_every)
    print(io, ")")
end

"""
    dual_gpu_available() -> Bool

Return `true` when CUDA is functional and at least two NVIDIA GPUs are visible.
"""
function SPHCellList.dual_gpu_available()
    return CUDA.functional() && length(CUDA.devices()) >= 2
end

"""
    resolve_dual_gpu_config(spec) -> Union{Nothing, DualGPUConfig}

Normalize any `SimDualGPU` or `SimulationMetaData.GPUDualGPU` shorthand
(`nothing`, `false`, `true`, `:auto`, `:virtual`, `:x`/`:y`/`:z`, `(d0, d1)`,
`[d0, d1]`, or `DualGPUConfig`) into `nothing` (single GPU) or a `DualGPUConfig`.
"""
SPHCellList.resolve_dual_gpu_config(::Nothing) = nothing
SPHCellList.resolve_dual_gpu_config(cfg::DualGPUConfig) = cfg
SPHCellList.resolve_dual_gpu_config(enabled::Bool) = enabled ? DualGPUConfig() : nothing
function SPHCellList.resolve_dual_gpu_config(mode::Symbol)
    mode === :off && return nothing
    mode === :on && return DualGPUConfig()
    return DualGPUConfig(mode)
end
function SPHCellList.resolve_dual_gpu_config(devices::Union{Tuple, AbstractVector})
    return DualGPUConfig(; devices)
end
function SPHCellList.resolve_dual_gpu_config(other)
    throw(ArgumentError(
        "SimDualGPU / GPUDualGPU must be nothing, false, true, :auto, :virtual, :x/:y/:z, " *
        "a 2-element device tuple/vector like (0, 1), or DualGPU(...); got $(typeof(other)) ($other)."))
end

"""
    dual_gpu_devices() -> NamedTuple

Inspect available CUDA devices and their peer-to-peer accessibility matrix.
Returns `(; count, devices, peer_access_matrix)`.
"""
function dual_gpu_devices()
    CUDA.functional() || error("CUDA is not functional on this machine.")
    devs = collect(CUDA.devices())
    n = length(devs)
    info = map(devs) do d
        (; index = Int(CUDA.deviceid(d)),
           name = String(CUDA.name(d)),
           capability = CUDA.capability(d),
           total_memory_bytes = Int(CUDA.totalmem(d)),
           uuid = string(CUDA.uuid(d)))
    end
    p2p = falses(n, n)
    for i in 1:n, j in 1:n
        p2p[i, j] = (i == j) || CUDA.can_access_peer(devs[i], devs[j])
    end
    return (; count = n, devices = info, peer_access_matrix = Matrix{Bool}(p2p))
end

function _resolve_dual_devices(cfg::DualGPUConfig)
    CUDA.functional() || error("CUDA is not functional on this machine.")
    devs = collect(CUDA.devices())
    nd = length(devs)
    d0, d1 = if cfg.devices === nothing
        if nd >= 2
            (0, 1)
        elseif cfg.virtual_single_gpu
            (0, 0)
        else
            throw(ArgumentError(
                "DualGPU() with devices=nothing requires at least 2 CUDA devices (found $nd). " *
                "Use SimDualGPU = :auto (fallback to single GPU), SimDualGPU = :virtual / DualGPU(0, 0) " *
                "(single-GPU virtual dual-partition), or specify explicit device ordinals."))
        end
    else
        cfg.devices
    end
    (0 <= d0 < nd && 0 <= d1 < nd) ||
        throw(ArgumentError("Requested CUDA devices ($d0, $d1) out of range 0:$(nd - 1)."))
    dev0, dev1 = devs[d0 + 1], devs[d1 + 1]
    same = (d0 == d1)
    ctx0 = CUDA.device!(dev0) do; CUDA.context(); end
    ctx1 = same ? ctx0 : (CUDA.device!(dev1) do; CUDA.context(); end)
    p01 = same || CUDA.can_access_peer(dev0, dev1)
    p10 = same || CUDA.can_access_peer(dev1, dev0)
    p2p_enabled = same
    if !same && p01 && p10 && cfg.transfer_mode !== :host_staged
        ok01 = CUDA.CUDACore.maybe_enable_peer_access(dev0, dev1) == 1
        ok10 = CUDA.CUDACore.maybe_enable_peer_access(dev1, dev0) == 1
        p2p_enabled = ok01 && ok10
    end
    mode = if cfg.transfer_mode === :host_staged
        :host_staged
    elseif same
        :same_device
    elseif p2p_enabled
        :p2p
    elseif cfg.transfer_mode === :p2p
        throw(ArgumentError(
            "Peer-to-peer access between CUDA devices ($d0, $d1) is unavailable " *
            "(can_access_peer = ($p01, $p10)). Use transfer_mode = :auto or :host_staged."))
    else
        :host_staged
    end
    can_map0 = CUDA.attribute(dev0, CUDA.CUDACore.CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY) == 1
    can_map1 = same ? can_map0 : (CUDA.attribute(dev1, CUDA.CUDACore.CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY) == 1)
    return (; ordinals = (d0, d1), devs = (dev0, dev1), ctxs = (ctx0, ctx1),
              names = (String(CUDA.name(dev0)), String(CUDA.name(dev1))),
              same_device = same, peer_access = (p01, p10), transfer_mode = mode,
              can_map_host_memory = (can_map0, can_map1))
end

#---------------------------------------------------------------
# Portable page-locked host staging buffers
#---------------------------------------------------------------

mutable struct PortableHostBuffer{T}
    mem::CUDA.HostMemory
    arr::Vector{T}
    capacity::Int
end

function PortableHostBuffer{T}(cap::Int = 0) where {T}
    if cap <= 0
        return PortableHostBuffer{T}(CUDA.HostMemory(), T[], 0)
    end
    mem = CUDA.alloc(CUDA.HostMemory, cap * sizeof(T), CUDA.CUDACore.MEMHOSTALLOC_PORTABLE)
    arr = unsafe_wrap(Array, convert(Ptr{T}, mem), cap; own = false)
    return PortableHostBuffer{T}(mem, arr, cap)
end

function ensure_capacity!(buf::PortableHostBuffer{T}, n::Int) where {T}
    n <= buf.capacity && return buf
    new_cap = max(n, ceil(Int, 1.35 * n), 64)
    if buf.capacity > 0 && pointer(buf.mem) != C_NULL
        CUDA.free(buf.mem)
    end
    mem = CUDA.alloc(CUDA.HostMemory, new_cap * sizeof(T), CUDA.CUDACore.MEMHOSTALLOC_PORTABLE)
    buf.mem = mem
    buf.arr = unsafe_wrap(Array, convert(Ptr{T}, mem), new_cap; own = false)
    buf.capacity = new_cap
    return buf
end

function free_portable!(buf::PortableHostBuffer{T}) where {T}
    if buf.capacity > 0 && pointer(buf.mem) != C_NULL
        CUDA.free(buf.mem)
    end
    buf.mem = CUDA.HostMemory()
    buf.arr = T[]
    buf.capacity = 0
    return nothing
end

portable_bytes(buf::PortableHostBuffer{T}) where {T} = buf.capacity * sizeof(T)

# Portable device-mapped pinned host buffer (`MEMHOSTALLOC_PORTABLE | MEMHOSTALLOC_DEVICEMAP`)
# for zero-copy 24-byte stats exchange across two GPUs without D2H/H2D DMA engine handoffs.
mutable struct MappedHostStats{T}
    mem::CUDA.HostMemory
    arr::Vector{T}
    capacity::Int
end

function MappedHostStats{T}(cap::Int = 0) where {T}
    if cap <= 0
        return MappedHostStats{T}(CUDA.HostMemory(), T[], 0)
    end
    flags = CUDA.CUDACore.MEMHOSTALLOC_PORTABLE | CUDA.CUDACore.MEMHOSTALLOC_DEVICEMAP
    mem = CUDA.alloc(CUDA.HostMemory, cap * sizeof(T), flags)
    arr = unsafe_wrap(Array, convert(Ptr{T}, mem), cap; own = false)
    fill!(arr, zero(T))
    return MappedHostStats{T}(mem, arr, cap)
end

function mapped_device_view(buf::MappedHostStats{T}) where {T}
    buf.capacity > 0 || return CuVector{T}(undef, 0)
    devptr_ref = Ref{CUDA.CUDACore.CUdeviceptr}(0)
    CUDA.CUDACore.cuMemHostGetDevicePointer_v2(devptr_ref, pointer(buf.mem), UInt32(0))
    return unsafe_wrap(CuArray, CuPtr{T}(devptr_ref[]), buf.capacity; own = false)
end

function free_mapped!(buf::MappedHostStats{T}) where {T}
    if buf.capacity > 0 && pointer(buf.mem) != C_NULL
        CUDA.free(buf.mem)
    end
    buf.mem = CUDA.HostMemory()
    buf.arr = T[]
    buf.capacity = 0
    return nothing
end

mapped_bytes(buf::MappedHostStats{T}) where {T} = buf.capacity * sizeof(T)

function _bench_mapped_stats_write_kernel!(out::CuDeviceVector{Float32}, v::Float32)
    if threadIdx().x == Int32(1)
        @inbounds begin
            out[1] = v; out[2] = v; out[3] = v; out[4] = v; out[5] = v; out[6] = v
        end
        CUDA.threadfence_system()
    end
    return nothing
end

function _bench_mapped_stats_read_kernel!(dst::CuDeviceVector{Float32}, s1::CuDeviceVector{Float32}, s2::CuDeviceVector{Float32})
    if threadIdx().x == Int32(1)
        @inbounds dst[1] = max(s1[1], s2[1]) + max(s1[5], s2[5])
    end
    return nothing
end

"""
    benchmark_dual_gpu_link(; devices = nothing, bytes = 16 * 1024^2, rounds = 5)

Measure bidirectional GPU-to-GPU transfer bandwidth (GB/s) for direct P2P / D2D
copies (when supported) and portable page-locked host staging between two CUDA
devices, plus per-GPU unidirectional PCIe H2D/D2H bandwidth and 24-byte stats
exchange round-trip latency (zero-copy mapped pinned memory vs host-staged DMA).
Useful for verifying PCIe / NVLink peer access and slot bandwidth on a dual-GPU PC.
"""
function benchmark_dual_gpu_link(; devices = nothing, bytes::Integer = 16 * 1024^2, rounds::Integer = 5)
    bytes > 0 || throw(ArgumentError("bytes must be positive"))
    rounds >= 1 || throw(ArgumentError("rounds must be at least 1"))
    info = _resolve_dual_devices(DualGPUConfig(; devices, transfer_mode = :auto))
    dev0, dev1 = info.devs
    ctx0, ctx1 = info.ctxs
    can_map = info.can_map_host_memory
    n = Int(bytes)
    s0 = CUDA.device!(dev0) do; CuStream(; flags = CUDA.STREAM_NON_BLOCKING); end
    s1 = CUDA.device!(dev1) do; CuStream(; flags = CUDA.STREAM_NON_BLOCKING); end
    src0 = CUDA.device!(dev0) do; CUDA.ones(UInt8, n); end
    dst0 = CUDA.device!(dev0) do; CUDA.zeros(UInt8, n); end
    src1 = CUDA.device!(dev1) do; CUDA.ones(UInt8, n); end
    dst1 = CUDA.device!(dev1) do; CUDA.zeros(UInt8, n); end
    ev0 = CUDA.device!(dev0) do; CuEvent(CUDA.EVENT_DISABLE_TIMING); end
    ev1 = CUDA.device!(dev1) do; CuEvent(CUDA.EVENT_DISABLE_TIMING); end
    h0 = PortableHostBuffer{UInt8}(n)
    h1 = PortableHostBuffer{UInt8}(n)
    p2p_gb_s = NaN
    host_gb_s = NaN
    h2d_gb_s = (NaN, NaN)
    d2h_gb_s = (NaN, NaN)
    mapped_stats_us = NaN
    staged_stats_us = NaN
    try
        # Per-GPU unidirectional PCIe H2D and D2H bandwidth
        uni_h2d = Float64[NaN, NaN]
        uni_d2h = Float64[NaN, NaN]
        for (idx, dev, s, src, dst, h) in ((1, dev0, s0, src0, dst0, h0), (2, dev1, s1, src1, dst1, h1))
            CUDA.device!(dev) do
                GC.@preserve h dst unsafe_copyto!(pointer(dst), pointer(h.arr), n; stream = s, async = true)
                CUDA.synchronize(s)
                ts = Float64[]
                for _ in 1:rounds
                    t0 = time_ns()
                    GC.@preserve h dst unsafe_copyto!(pointer(dst), pointer(h.arr), n; stream = s, async = true)
                    CUDA.synchronize(s)
                    push!(ts, (time_ns() - t0) * 1e-9)
                end
                sort!(ts)
                uni_h2d[idx] = (n / 1e9) / ts[cld(length(ts), 2)]

                GC.@preserve h src unsafe_copyto!(pointer(h.arr), pointer(src), n; stream = s, async = true)
                CUDA.synchronize(s)
                ts = Float64[]
                for _ in 1:rounds
                    t0 = time_ns()
                    GC.@preserve h src unsafe_copyto!(pointer(h.arr), pointer(src), n; stream = s, async = true)
                    CUDA.synchronize(s)
                    push!(ts, (time_ns() - t0) * 1e-9)
                end
                sort!(ts)
                uni_d2h[idx] = (n / 1e9) / ts[cld(length(ts), 2)]
            end
        end
        h2d_gb_s = (uni_h2d[1], uni_h2d[2])
        d2h_gb_s = (uni_d2h[1], uni_d2h[2])

        if info.transfer_mode in (:p2p, :same_device)
            function _run_p2p()
                CUDA.device!(dev0) do
                    if info.same_device
                        CUDA.CUDACore.cuMemcpyDtoDAsync_v2(pointer(dst1), pointer(src0), n, s0)
                    else
                        CUDA.CUDACore.cuMemcpyPeerAsync(pointer(dst1), ctx1, pointer(src0), ctx0, n, s0)
                    end
                end
                CUDA.device!(dev1) do
                    if info.same_device
                        CUDA.CUDACore.cuMemcpyDtoDAsync_v2(pointer(dst0), pointer(src1), n, s1)
                    else
                        CUDA.CUDACore.cuMemcpyPeerAsync(pointer(dst0), ctx0, pointer(src1), ctx1, n, s1)
                    end
                end
                CUDA.device!(dev0) do; CUDA.synchronize(s0); end
                CUDA.device!(dev1) do; CUDA.synchronize(s1); end
            end
            _run_p2p()
            times = Float64[]
            for _ in 1:rounds
                t0 = time_ns()
                _run_p2p()
                push!(times, (time_ns() - t0) * 1e-9)
            end
            sort!(times)
            p2p_gb_s = (2.0 * n / 1e9) / times[cld(length(times), 2)]
        end

        function _run_host()
            CUDA.device!(dev0) do
                GC.@preserve h0 src0 begin
                    unsafe_copyto!(pointer(h0.arr), pointer(src0), n; stream = s0, async = true)
                end
                CUDA.record(ev0, s0)
            end
            CUDA.device!(dev1) do
                GC.@preserve h1 src1 begin
                    unsafe_copyto!(pointer(h1.arr), pointer(src1), n; stream = s1, async = true)
                end
                CUDA.record(ev1, s1)
            end
            CUDA.device!(dev0) do
                CUDA.wait(ev1, s0)
                GC.@preserve h1 dst0 begin
                    unsafe_copyto!(pointer(dst0), pointer(h1.arr), n; stream = s0, async = true)
                end
            end
            CUDA.device!(dev1) do
                CUDA.wait(ev0, s1)
                GC.@preserve h0 dst1 begin
                    unsafe_copyto!(pointer(dst1), pointer(h0.arr), n; stream = s1, async = true)
                end
            end
            CUDA.device!(dev0) do; CUDA.synchronize(s0); end
            CUDA.device!(dev1) do; CUDA.synchronize(s1); end
        end
        _run_host()
        htimes = Float64[]
        for _ in 1:rounds
            t0 = time_ns()
            _run_host()
            push!(htimes, (time_ns() - t0) * 1e-9)
        end
        sort!(htimes)
        host_gb_s = (2.0 * n / 1e9) / htimes[cld(length(htimes), 2)]

        # 24-byte stats exchange round-trip latency (50 back-to-back iterations): host-staged DMA vs zero-copy mapped
        n_lat = 50
        d0_loc = CUDA.device!(dev0) do; CUDA.zeros(Float32, 6); end
        d0_peer = CUDA.device!(dev0) do; CUDA.zeros(Float32, 6); end
        d0_out = CUDA.device!(dev0) do; CUDA.zeros(Float32, 1); end
        d1_loc = CUDA.device!(dev1) do; CUDA.zeros(Float32, 6); end
        d1_peer = CUDA.device!(dev1) do; CUDA.zeros(Float32, 6); end
        d1_out = CUDA.device!(dev1) do; CUDA.zeros(Float32, 1); end
        hs0 = PortableHostBuffer{Float32}(6)
        hs1 = PortableHostBuffer{Float32}(6)
        ms0 = (can_map[1] && can_map[2]) ? MappedHostStats{Float32}(6) : MappedHostStats{Float32}(0)
        ms1 = (can_map[1] && can_map[2]) ? MappedHostStats{Float32}(6) : MappedHostStats{Float32}(0)
        try
            function _run_staged_stats()
                for _ in 1:n_lat
                    CUDA.device!(dev0) do
                        CUDA.stream!(s0) do
                            @cuda threads=1 blocks=1 _bench_mapped_stats_write_kernel!(d0_loc, 1.0f0)
                            GC.@preserve hs0 d0_loc unsafe_copyto!(pointer(hs0.arr), pointer(d0_loc), 6; stream = s0, async = true)
                        end
                        CUDA.record(ev0, s0)
                    end
                    CUDA.device!(dev1) do
                        CUDA.stream!(s1) do
                            @cuda threads=1 blocks=1 _bench_mapped_stats_write_kernel!(d1_loc, 2.0f0)
                            GC.@preserve hs1 d1_loc unsafe_copyto!(pointer(hs1.arr), pointer(d1_loc), 6; stream = s1, async = true)
                        end
                        CUDA.record(ev1, s1)
                    end
                    CUDA.device!(dev0) do
                        CUDA.wait(ev1, s0)
                        CUDA.stream!(s0) do
                            GC.@preserve hs1 d0_peer unsafe_copyto!(pointer(d0_peer), pointer(hs1.arr), 6; stream = s0, async = true)
                            @cuda threads=1 blocks=1 _bench_mapped_stats_read_kernel!(d0_out, d0_loc, d0_peer)
                        end
                    end
                    CUDA.device!(dev1) do
                        CUDA.wait(ev0, s1)
                        CUDA.stream!(s1) do
                            GC.@preserve hs0 d1_peer unsafe_copyto!(pointer(d1_peer), pointer(hs0.arr), 6; stream = s1, async = true)
                            @cuda threads=1 blocks=1 _bench_mapped_stats_read_kernel!(d1_out, d1_peer, d1_loc)
                        end
                    end
                end
                CUDA.device!(dev0) do; CUDA.synchronize(s0); end
                CUDA.device!(dev1) do; CUDA.synchronize(s1); end
            end
            _run_staged_stats()
            t_s = Float64[]
            for _ in 1:max(3, rounds)
                t0 = time_ns()
                _run_staged_stats()
                push!(t_s, (time_ns() - t0) * 1e-3 / n_lat)
            end
            sort!(t_s)
            staged_stats_us = t_s[cld(length(t_s), 2)]

            if can_map[1] && can_map[2]
                m0_loc, m0_peer = CUDA.device!(dev0) do
                    (mapped_device_view(ms0), mapped_device_view(ms1))
                end
                m1_loc, m1_peer = CUDA.device!(dev1) do
                    (mapped_device_view(ms1), mapped_device_view(ms0))
                end
                function _run_mapped_stats()
                    for _ in 1:n_lat
                        CUDA.device!(dev0) do
                            CUDA.stream!(s0) do
                                @cuda threads=1 blocks=1 _bench_mapped_stats_write_kernel!(m0_loc, 1.0f0)
                            end
                            CUDA.record(ev0, s0)
                        end
                        CUDA.device!(dev1) do
                            CUDA.stream!(s1) do
                                @cuda threads=1 blocks=1 _bench_mapped_stats_write_kernel!(m1_loc, 2.0f0)
                            end
                            CUDA.record(ev1, s1)
                        end
                        CUDA.device!(dev0) do
                            CUDA.wait(ev1, s0)
                            CUDA.stream!(s0) do
                                @cuda threads=1 blocks=1 _bench_mapped_stats_read_kernel!(d0_out, m0_loc, m0_peer)
                            end
                        end
                        CUDA.device!(dev1) do
                            CUDA.wait(ev0, s1)
                            CUDA.stream!(s1) do
                                @cuda threads=1 blocks=1 _bench_mapped_stats_read_kernel!(d1_out, m1_peer, m1_loc)
                            end
                        end
                    end
                    CUDA.device!(dev0) do; CUDA.synchronize(s0); end
                    CUDA.device!(dev1) do; CUDA.synchronize(s1); end
                end
                _run_mapped_stats()
                t_m = Float64[]
                for _ in 1:max(3, rounds)
                    t0 = time_ns()
                    _run_mapped_stats()
                    push!(t_m, (time_ns() - t0) * 1e-3 / n_lat)
                end
                sort!(t_m)
                mapped_stats_us = t_m[cld(length(t_m), 2)]
            end
        finally
            CUDA.device!(dev0) do; CUDA.synchronize(s0); end
            CUDA.device!(dev1) do; CUDA.synchronize(s1); end
            free_portable!(hs0)
            free_portable!(hs1)
            free_mapped!(ms0)
            free_mapped!(ms1)
        end
    finally
        CUDA.device!(dev0) do; CUDA.synchronize(s0); end
        CUDA.device!(dev1) do; CUDA.synchronize(s1); end
        free_portable!(h0)
        free_portable!(h1)
    end
    recommended = info.same_device ? :same_device :
        (isfinite(p2p_gb_s) && p2p_gb_s >= host_gb_s ? :p2p : :host_staged)
    return (; devices = info.ordinals, device_names = info.names,
              same_device = info.same_device, peer_access = info.peer_access,
              can_map_host_memory = can_map,
              bytes = n,
              unidirectional_h2d_gb_s = h2d_gb_s,
              unidirectional_d2h_gb_s = d2h_gb_s,
              bidirectional_p2p_gb_s = p2p_gb_s,
              bidirectional_host_staged_gb_s = host_gb_s,
              mapped_stats_latency_us = mapped_stats_us,
              host_staged_stats_latency_us = staged_stats_us,
              recommended_mode = recommended)
end

#---------------------------------------------------------------
# Packed transfer record structs (bitstypes for single-DMA copies)
#---------------------------------------------------------------

struct DualMotionRef{D}
    ref::SVector{D, Float64}
    owner::Int32
    kind::UInt8
end

@inline DualMotionRef{D}() where {D} = DualMotionRef{D}(zero(SVector{D, Float64}), Int32(0), UInt8(0))

struct DualCPCarry{D, T}
    lam::SVector{D, T}
    mu::T
    pmass::T
end

@inline DualCPCarry{D, T}() where {D, T} = DualCPCarry{D, T}(zero(SVector{D, T}), zero(T), zero(T))

struct HaloStateRecord{D, T, TP}
    pos::SVector{D, TP}
    vel::SVector{D, T}
    rho::T
end

struct HaloStateRecord16{D, TP}
    pos::SVector{D, TP}
    vel::SVector{D, Float16}
    drho::Float16
end

struct HaloBoundaryState{D, T, CO, WN}
    rho::T
    velocity::SVector{D, T}
    tangent_velocity::SVector{D, T}
    contact_offset::CO
    wall_normal::WN
    active::UInt8
end

struct DualParticleRecord{D, T, TP, I <: Integer, G <: Unsigned, GP, GN, SV, RP, PSI, CPL}
    pos::SVector{D, TP}
    vel::SVector{D, T}
    rho::T
    acc::SVector{D, T}
    drhodt::T
    id::I
    ptype::ParticleType
    group::G
    ghost_point::GP
    ghost_normal::GN
    shift_vel::SV
    motion_ref::RP
    psi::PSI
    cp_carry::CPL
end

#---------------------------------------------------------------
# Zero-allocation CuVector sub-wrapper over capacity-backed buffers
#---------------------------------------------------------------

@inline function _subcu(v::CuVector{E}, n::Int) where {E}
    n == 0 && return CuVector{E}(undef, 0)
    n == length(v) && return v
    n <= length(v) || throw(BoundsError(v, n))
    return unsafe_wrap(CuArray, pointer(v), n; own = false)
end

@inline function _subcu_offset(v::CuVector{E}, offset::Int, n::Int) where {E}
    n == 0 && return CuVector{E}(undef, 0)
    (offset >= 0 && offset + n <= length(v)) || throw(BoundsError(v, offset + n))
    return unsafe_wrap(CuArray, pointer(v, offset + 1), n; own = false)
end

@inline function _ensure_cuvec!(v::CuVector{E}, n::Int) where {E}
    length(v) >= n && return v
    new_cap = max(n, ceil(Int, 1.35 * n), 64)
    return CuVector{E}(undef, new_cap)
end

const STOP_DUAL_ERROR = Int32(99)

@inline _dual_step_active(::Nothing) = true
@inline _dual_step_active(step) = step_active(step)

#---------------------------------------------------------------
# GPU kernels for halo pack/unpack, migration, classification & local reduction
#---------------------------------------------------------------

function dual_pack_halo_state_kernel!(dst::CuDeviceVector{HaloStateRecord{D, T, TP}},
                                      Position, Velocity, Density, vel_rho,
                                      send_indices, n::Int32, step,
                                      send_shifts) where {D, T, TP}
    _dual_step_active(step) || return nothing
    idx = thread_index()
    idx > n && return nothing
    @inbounds begin
        s = send_indices[idx]
        x = load_vec(Position, s)
        if send_shifts !== nothing
            x = x + send_shifts[idx]
        end
        v, ρ = if vel_rho !== nothing
            vr = load_vel_rho(vel_rho, s)
            vr.vel, vr.rho
        else
            load_vec(Velocity, s), Density[s]
        end
        dst[idx] = HaloStateRecord{D, T, TP}(x, v, ρ)
    end
    return nothing
end

function dual_unpack_halo_state_kernel!(Position, Velocity, Density, vel_rho,
                                        PosCells, InvDensity, Pressure,
                                        ParticleType, CellID, gridarg, H,
                                        cell_overflow, ov_slot::Int32,
                                        SimConstants, boundary_mode,
                                        src::CuDeviceVector{HaloStateRecord{D, T, TP}},
                                        recv_indices, n::Int32, step) where {D, T, TP}
    _dual_step_active(step) || return nothing
    idx = thread_index()
    ov = zero(T)
    if idx <= n
        (; c₀, ρ₀, BackgroundPressure) = SimConstants
        ρ₀⁻¹ = inv(ρ₀)
        canonical_vr = is_canonical_vel_rho(vel_rho, Velocity, Density)
        @inbounds begin
            s = recv_indices[idx]
            rec = src[idx]
            store_vec!(Position, s, rec.pos)
            if canonical_vr
                store_vel_rho_state!(vel_rho, s, rec.vel, rec.rho, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            else
                store_vec!(Velocity, s, rec.vel)
                Density[s] = rec.rho
                store_vel_rho_state!(vel_rho, s, rec.vel, rec.rho, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            end
            store_inverse_density!(InvDensity, s, rec.rho)
            if Pressure !== nothing
                store_pressure!(Pressure, s, particle_pressure(rec.rho, ParticleType[s], c₀, ρ₀, boundary_mode, ρ₀⁻¹, BackgroundPressure))
            end
            ov = store_pos_cell_overflow!(PosCells, cell_overflow, s, rec.pos, CellID, gridarg, H, ov_slot)
        end
    end
    block_update_cell_overflow!(cell_overflow, ov, ov_slot)
    return nothing
end

function dual_pack_halo_state16_kernel!(dst::CuDeviceVector{HaloStateRecord16{D, TP}},
                                        Position, Velocity, Density, vel_rho,
                                        send_indices, n::Int32, rho0::Float32, step,
                                        send_shifts) where {D, TP}
    _dual_step_active(step) || return nothing
    idx = thread_index()
    idx > n && return nothing
    @inbounds begin
        s = send_indices[idx]
        x = load_vec(Position, s)
        if send_shifts !== nothing
            x = x + send_shifts[idx]
        end
        v, ρ = if vel_rho !== nothing
            vr = load_vel_rho(vel_rho, s)
            vr.vel, vr.rho
        else
            load_vec(Velocity, s), Density[s]
        end
        v16 = SVector{D, Float16}(ntuple(d -> reinterpret(Float16, GPUCellGrid._f32_to_f16_hw(Float32(v[d]))), Val(D)))
        dr16 = reinterpret(Float16, GPUCellGrid._f32_to_f16_hw(Float32(ρ) - rho0))
        dst[idx] = HaloStateRecord16{D, TP}(x, v16, dr16)
    end
    return nothing
end

function dual_unpack_halo_state16_kernel!(Position, Velocity, Density, vel_rho,
                                          PosCells, InvDensity, Pressure,
                                          ParticleType, CellID, gridarg, H,
                                          cell_overflow, ov_slot::Int32,
                                          SimConstants, boundary_mode,
                                          src::CuDeviceVector{HaloStateRecord16{D, TP}},
                                          recv_indices, n::Int32, step) where {D, TP}
    _dual_step_active(step) || return nothing
    idx = thread_index()
    ov = 0.0f0
    if idx <= n
        (; c₀, ρ₀, BackgroundPressure) = SimConstants
        ρ₀⁻¹ = inv(ρ₀)
        canonical_vr = is_canonical_vel_rho(vel_rho, Velocity, Density)
        @inbounds begin
            s = recv_indices[idx]
            rec = src[idx]
            v = SVector{D, Float32}(ntuple(d -> GPUCellGrid._f16_to_f32_hw(reinterpret(UInt16, rec.vel[d])), Val(D)))
            ρ = ρ₀ + GPUCellGrid._f16_to_f32_hw(reinterpret(UInt16, rec.drho))
            store_vec!(Position, s, rec.pos)
            if canonical_vr
                store_vel_rho_state!(vel_rho, s, v, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            else
                store_vec!(Velocity, s, v)
                Density[s] = ρ
                store_vel_rho_state!(vel_rho, s, v, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            end
            store_inverse_density!(InvDensity, s, ρ)
            if Pressure !== nothing
                store_pressure!(Pressure, s, particle_pressure(ρ, ParticleType[s], c₀, ρ₀, boundary_mode, ρ₀⁻¹, BackgroundPressure))
            end
            ov = store_pos_cell_overflow!(PosCells, cell_overflow, s, rec.pos, CellID, gridarg, H, ov_slot)
        end
    end
    block_update_cell_overflow!(cell_overflow, ov, ov_slot)
    return nothing
end

function dual_pack_vec_kernel!(dst, src, indices, n::Int32, step)
    _dual_step_active(step) || return nothing
    idx = thread_index()
    idx > n && return nothing
    @inbounds dst[idx] = src[indices[idx]]
    return nothing
end

function dual_unpack_vec_kernel!(dst, src, indices, n::Int32, step)
    _dual_step_active(step) || return nothing
    idx = thread_index()
    idx > n && return nothing
    @inbounds dst[indices[idx]] = src[idx]
    return nothing
end

function dual_pack_wall_rho_kernel!(dst, Density, vel_rho, indices, n::Int32, step)
    _dual_step_active(step) || return nothing
    idx = thread_index()
    idx > n && return nothing
    @inbounds begin
        s = indices[idx]
        dst[idx] = vel_rho !== nothing ? load_vel_rho(vel_rho, s).rho : Density[s]
    end
    return nothing
end

function dual_unpack_wall_rho_kernel!(Density, Velocity, vel_rho, InvDensity, Pressure,
                                      ParticleType, SimConstants, boundary_mode,
                                      src, indices, n::Int32, step)
    _dual_step_active(step) || return nothing
    idx = thread_index()
    idx > n && return nothing
    (; c₀, ρ₀, BackgroundPressure) = SimConstants
    ρ₀⁻¹ = inv(ρ₀)
    canonical_vr = is_canonical_vel_rho(vel_rho, Velocity, Density)
    @inbounds begin
        s = indices[idx]
        ρ = src[idx]
        if canonical_vr
            v = load_vel_rho(vel_rho, s).vel
            store_vel_rho_state!(vel_rho, s, v, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
        else
            Density[s] = ρ
            if vel_rho !== nothing
                store_vel_rho_state!(vel_rho, s, Velocity[s], ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            end
        end
        store_inverse_density!(InvDensity, s, ρ)
        if Pressure !== nothing
            store_pressure!(Pressure, s, particle_pressure(ρ, ParticleType[s], c₀, ρ₀, boundary_mode, ρ₀⁻¹, BackgroundPressure))
        end
    end
    return nothing
end

function dual_pack_boundary_state_kernel!(dst::CuDeviceVector{HaloBoundaryState{D, T, CO, WN}},
                                          Density, vel_rho, BoundarySlot, bdata,
                                          indices, n::Int32, step) where {D, T, CO, WN}
    _dual_step_active(step) || return nothing
    idx = thread_index()
    idx > n && return nothing
    has_contact = CO !== Nothing && hasproperty(bdata, :contact_offsets)
    has_wn = WN !== Nothing && hasproperty(bdata, :wall_normals)
    @inbounds begin
        s = indices[idx]
        bs = BoundarySlot === nothing ? s : BoundarySlot[s]
        ρ = vel_rho !== nothing ? load_vel_rho(vel_rho, s).rho : Density[s]
        act = UInt8(bdata.active[bs] ? 1 : 0)
        vel = bdata.velocity[bs]
        tvel = bdata.tangent_velocity[bs]
        coff = CO === Nothing ? nothing : (has_contact ? bdata.contact_offsets[bs] : zero(SVector{D, T}))
        wn = WN === Nothing ? nothing : (has_wn ? bdata.wall_normals[bs] : zero(SVector{D, T}))
        dst[idx] = HaloBoundaryState{D, T, CO, WN}(ρ, vel, tvel, coff, wn, act)
    end
    return nothing
end

function dual_unpack_boundary_state_kernel!(Density, Velocity, vel_rho, InvDensity, Pressure,
                                            ParticleType, BoundarySlot, bdata,
                                            SimConstants, boundary_mode,
                                            src::CuDeviceVector{HaloBoundaryState{D, T, CO, WN}},
                                            indices, n::Int32, step) where {D, T, CO, WN}
    _dual_step_active(step) || return nothing
    idx = thread_index()
    idx > n && return nothing
    (; c₀, ρ₀, BackgroundPressure) = SimConstants
    ρ₀⁻¹ = inv(ρ₀)
    canonical_vr = is_canonical_vel_rho(vel_rho, Velocity, Density)
    has_contact = hasproperty(bdata, :contact_offsets)
    has_wn = hasproperty(bdata, :wall_normals)
    @inbounds begin
        s = indices[idx]
        bs = BoundarySlot === nothing ? s : BoundarySlot[s]
        st = src[idx]
        ρ = st.rho
        if canonical_vr
            v = load_vel_rho(vel_rho, s).vel
            store_vel_rho_state!(vel_rho, s, v, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
        else
            Density[s] = ρ
            if vel_rho !== nothing
                store_vel_rho_state!(vel_rho, s, Velocity[s], ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            end
        end
        store_inverse_density!(InvDensity, s, ρ)
        if Pressure !== nothing
            p_wall = st.active != UInt8(0) ?
                particle_pressure(ρ, ParticleType[s], c₀, ρ₀, boundary_mode, ρ₀⁻¹, BackgroundPressure) :
                BackgroundPressure
            store_pressure!(Pressure, s, p_wall)
        end
        bdata.active[bs] = st.active != UInt8(0)
        bdata.velocity[bs] = st.velocity
        bdata.tangent_velocity[bs] = st.tangent_velocity
        if has_contact && st.contact_offset !== nothing
            bdata.contact_offsets[bs] = st.contact_offset
        end
        if has_wn && st.wall_normal !== nothing
            bdata.wall_normals[bs] = st.wall_normal
        end
    end
    return nothing
end

# Deterministically flag staying vs migrating owned particles (preserving order across runs).
function dual_flag_migrate_kernel!(flag_stay, flag_mig, Position, owned_indices,
                                   cut::TP, axis::Int32, is_left::Bool,
                                   n_owned::Int32) where {TP}
    idx = thread_index()
    idx > n_owned && return nothing
    @inbounds begin
        s = owned_indices[idx]
        x_a = load_vec(Position, s)[axis]
        migrates = is_left ? (x_a >= cut) : (x_a < cut)
        flag_stay[idx] = migrates ? Int32(0) : Int32(1)
        flag_mig[idx] = migrates ? Int32(1) : Int32(0)
    end
    return nothing
end

function dual_scatter_migrate_kernel!(stay_slots, mig_slots,
                                      flag_stay, scan_stay, flag_mig, scan_mig,
                                      owned_indices, n_owned::Int32)
    idx = thread_index()
    idx > n_owned && return nothing
    @inbounds begin
        s = owned_indices[idx]
        if flag_stay[idx] != Int32(0)
            stay_slots[scan_stay[idx]] = s
        elseif flag_mig[idx] != Int32(0)
            mig_slots[scan_mig[idx]] = s
        end
    end
    return nothing
end

function dual_pack_records_kernel!(dst::CuDeviceVector{DualParticleRecord{D, T, TP, I, G, GP, GN, SV, RP, PSI, CPL}},
                                   Position, Velocity, Density, vel_rho,
                                   Acceleration, dρdtI, ID, ParticleType, GroupMarker,
                                   GhostPoints, GhostNormals, BoundarySlot, ShiftVelocity,
                                   ref_pos, cleaning_psi, cp_lam, cp_mu, cp_pmass,
                                   slots, n::Int32) where {D, T, TP, I, G, GP, GN, SV, RP, PSI, CPL}
    idx = thread_index()
    idx > n && return nothing
    has_ghosts = GP !== Nothing && !isempty(GhostPoints)
    has_sv = SV !== Nothing && ShiftVelocity !== nothing
    has_rp = RP !== Nothing && ref_pos !== nothing
    has_psi = PSI !== Nothing && cleaning_psi !== nothing
    has_cp = CPL !== Nothing && cp_lam !== nothing
    has_cp_mu = has_cp && cp_mu !== nothing && !isempty(cp_mu)
    has_cp_pm = has_cp && cp_pmass !== nothing && !isempty(cp_pmass)
    @inbounds begin
        s = slots[idx]
        x = load_vec(Position, s)
        v, ρ = if vel_rho !== nothing
            vr = load_vel_rho(vel_rho, s)
            vr.vel, vr.rho
        else
            load_vec(Velocity, s), Density[s]
        end
        acc = load_vec(Acceleration, s)
        rate = dρdtI[s]
        pid = ID[s]
        pt = ParticleType[s]
        grp = GroupMarker[s]
        gp = GP === Nothing ? nothing : zero(SVector{D, TP})
        gn = GN === Nothing ? nothing : zero(SVector{D, T})
        if has_ghosts
            gslot = BoundarySlot === nothing ? s : BoundarySlot[s]
            if gslot != Int32(0)
                gp = GhostPoints[gslot]
                gn = GhostNormals[gslot]
            end
        end
        sv = SV === Nothing ? nothing : (has_sv ? ShiftVelocity[s] : zero(SVector{D, T}))
        rp = RP === Nothing ? nothing : (has_rp ? ref_pos[s] : DualMotionRef{D}())
        psi = PSI === Nothing ? nothing : (has_psi ? cleaning_psi[s] : zero(T))
        cpl = CPL === Nothing ? nothing : (has_cp ?
            DualCPCarry{D, T}(cp_lam[s], has_cp_mu ? cp_mu[s] : zero(T), has_cp_pm ? cp_pmass[s] : zero(T)) :
            DualCPCarry{D, T}())
        dst[idx] = DualParticleRecord{D, T, TP, I, G, GP, GN, SV, RP, PSI, CPL}(
            x, v, ρ, acc, rate, pid, pt, grp, gp, gn, sv, rp, psi, cpl)
    end
    return nothing
end

# Compute maximum distance any owned wall ghost point extends past `cut` toward the peer side.
function dual_ghost_reach_kernel!(max_bits::CuDeviceVector{UInt32},
                                  owned_records::CuDeviceVector{DualParticleRecord{D, T, TP, I, G, GP, GN, SV, RP, PSI, CPL}},
                                  cut::Float64, axis::Int32, is_left::Bool, n::Int32) where {D, T, TP, I, G, GP, GN, SV, RP, PSI, CPL}
    GP === Nothing && return nothing
    idx = thread_index()
    idx > n && return nothing
    @inbounds begin
        rec = owned_records[idx]
        if is_pressure_boundary(rec.ptype) && !iszero(rec.ghost_point)
            gp = rec.ptype == Moving ? (rec.pos + SVector{D, TP}(rec.ghost_normal)) : rec.ghost_point
            ext = is_left ? (Float64(gp[axis]) - cut) : (cut - Float64(gp[axis]))
            if ext > 0.0
                bits = reinterpret(UInt32, Float32(ext))
                CUDA.atomic_max!(pointer(max_bits, 1), bits)
            end
        end
    end
    return nothing
end

# Deterministically flag & pack owned particles within `reach_dist` of `cut` for export to peer GPU.
# Walls go `wall_extra` further: halo fluid needs its own walls for `fluid_wall_normals`.
function dual_flag_halo_kernel!(flags::CuDeviceVector{Int32},
                                owned_records::CuDeviceVector{DualParticleRecord{D, T, TP, I, G, GP, GN, SV, RP, PSI, CPL}},
                                cut::TP, reach_dist::TP, wall_extra::TP, axis::Int32, is_left::Bool,
                                n_owned::Int32) where {D, T, TP, I, G, GP, GN, SV, RP, PSI, CPL}
    idx = thread_index()
    idx > n_owned && return nothing
    @inbounds begin
        rec = owned_records[idx]
        if rec.ptype == Frozen
            flags[idx] = Int32(0)
            return nothing
        end
        x_a = rec.pos[axis]
        reach = is_pressure_boundary(rec.ptype) ? reach_dist + wall_extra : reach_dist
        in_halo = is_left ? (x_a >= cut - reach) : (x_a <= cut + reach)
        flags[idx] = in_halo ? Int32(1) : Int32(0)
    end
    return nothing
end

function dual_scatter_halo_kernel!(send_buf::CuDeviceVector{DualParticleRecord{D, T, TP, I, G, GP, GN, SV, RP, PSI, CPL}},
                                   send_tags::CuDeviceVector{Int32},
                                   flags::CuDeviceVector{Int32},
                                   scan_inclusive::CuDeviceVector{Int32},
                                   owned_records::CuDeviceVector{DualParticleRecord{D, T, TP, I, G, GP, GN, SV, RP, PSI, CPL}},
                                   n_owned::Int32) where {D, T, TP, I, G, GP, GN, SV, RP, PSI, CPL}
    idx = thread_index()
    idx > n_owned && return nothing
    @inbounds if flags[idx] != Int32(0)
        m = scan_inclusive[idx]
        send_buf[m] = owned_records[idx]
        send_tags[idx] = m
    else
        send_tags[idx] = Int32(0)
    end
    return nothing
end

# Count owned and halo boundary particles so compact boundary slots stay separated
# (1..n_owned_ghosts for owned walls, n_owned_ghosts+1..total for halo walls).
function dual_count_ghosts_kernel!(counts::CuDeviceVector{Int32},
                                   owned_records, n_owned::Int32,
                                   halo_records, n_halo::Int32,
                                   use_mdbc::Bool, salih_bc::Bool = false)
    idx = thread_index()
    if !use_mdbc
        return nothing
    end
    if idx <= n_owned
        @inbounds begin
            rec = owned_records[idx]
            has_g = salih_bc ? is_pressure_boundary(rec.ptype) :
                (rec.ghost_point !== nothing && is_pressure_boundary(rec.ptype) && !iszero(rec.ghost_point))
            if has_g
                CUDA.atomic_add!(pointer(counts, 1), Int32(1))
            end
        end
    elseif idx <= n_owned + n_halo
        @inbounds begin
            rec = halo_records[idx - n_owned]
            has_g = salih_bc ? is_pressure_boundary(rec.ptype) :
                (rec.ghost_point !== nothing && is_pressure_boundary(rec.ptype) && !iszero(rec.ghost_point))
            if has_g
                CUDA.atomic_add!(pointer(counts, 2), Int32(1))
            end
        end
    end
    return nothing
end

function dual_unpack_records_to_gpu_kernel!(Position, Velocity, Density, vel_rho,
                                            Acceleration, dρdtI, ID, ParticleType, GroupMarker,
                                            GhostPoints, GhostNormals, BoundarySlot, ShiftVelocity,
                                            ref_pos, cleaning_psi, cp_lam, cp_mu, cp_pmass,
                                            slot_tag, slot_tag2, ghost_counters,
                                            owned_records, send_tags, send_tags2, n_owned::Int32,
                                            halo_records, n_halo::Int32,
                                            n_owned_ghosts::Int32, n_peer_halo::Int32,
                                            SimConstants, use_mdbc::Bool, salih_bc::Bool = false)
    idx = thread_index()
    n_total = n_owned + n_halo
    idx > n_total && return nothing
    (; c₀, ρ₀, BackgroundPressure) = SimConstants
    ρ₀⁻¹ = inv(ρ₀)
    canonical_vr = is_canonical_vel_rho(vel_rho, Velocity, Density)
    has_sv = ShiftVelocity !== nothing
    has_rp = ref_pos !== nothing
    has_psi = cleaning_psi !== nothing
    has_cp = cp_lam !== nothing
    has_cp_mu = has_cp && cp_mu !== nothing && !isempty(cp_mu)
    has_cp_pm = has_cp && cp_pmass !== nothing && !isempty(cp_pmass)
    compact_ghosts = BoundarySlot !== nothing
    @inbounds begin
        is_owned = idx <= n_owned
        rec = is_owned ? owned_records[idx] : halo_records[idx - n_owned]
        store_vec!(Position, idx, rec.pos)
        if canonical_vr
            store_vel_rho_state!(vel_rho, idx, rec.vel, rec.rho, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
        else
            store_vec!(Velocity, idx, rec.vel)
            Density[idx] = rec.rho
            store_vel_rho_state!(vel_rho, idx, rec.vel, rec.rho, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
        end
        store_vec!(Acceleration, idx, rec.acc)
        dρdtI[idx] = rec.drhodt
        ID[idx] = rec.id
        ParticleType[idx] = rec.ptype
        GroupMarker[idx] = rec.group
        if has_sv && rec.shift_vel !== nothing
            ShiftVelocity[idx] = rec.shift_vel
        end
        if has_rp && rec.motion_ref !== nothing
            ref_pos[idx] = rec.motion_ref
        end
        if has_psi && rec.psi !== nothing
            cleaning_psi[idx] = rec.psi
        end
        if has_cp && rec.cp_carry !== nothing
            cp_lam[idx] = rec.cp_carry.lam
            has_cp_mu && (cp_mu[idx] = rec.cp_carry.mu)
            has_cp_pm && (cp_pmass[idx] = rec.cp_carry.pmass)
        end
        if is_owned
            slot_tag[idx] = send_tags[idx]
            if slot_tag2 !== nothing
                slot_tag2[idx] = send_tags2 === nothing ? Int32(0) : send_tags2[idx]
            end
        else
            h_rel = idx - n_owned
            # Peer halo slots carry negative tags `-1:-n_peer_halo`; local 3D PeriodicBox self-images carry `typemin(Int32)`.
            slot_tag[idx] = h_rel <= n_peer_halo ? -h_rel : typemin(Int32)
            if slot_tag2 !== nothing
                slot_tag2[idx] = Int32(0)
            end
        end
        if use_mdbc && (salih_bc || rec.ghost_point !== nothing)
            has_g = salih_bc ? is_pressure_boundary(rec.ptype) : (is_pressure_boundary(rec.ptype) && !iszero(rec.ghost_point))
            if compact_ghosts
                if has_g
                    if is_owned
                        gslot = CUDA.atomic_add!(pointer(ghost_counters, 1), Int32(1)) + Int32(1)
                    else
                        gslot = n_owned_ghosts + CUDA.atomic_add!(pointer(ghost_counters, 2), Int32(1)) + Int32(1)
                    end
                    BoundarySlot[idx] = gslot
                    if !salih_bc
                        GhostPoints[gslot] = rec.ghost_point
                        GhostNormals[gslot] = rec.ghost_normal
                    end
                else
                    BoundarySlot[idx] = Int32(0)
                end
            elseif !salih_bc
                GhostPoints[idx] = rec.ghost_point
                GhostNormals[idx] = rec.ghost_normal
            end
        end
    end
    return nothing
end

# After cell-list sorting (`cl.Perm`), recover 1-to-1 `send_indices`, `recv_indices`,
# `is_owned_sorted`, and extreme halo cell coordinate along `split_axis`.
# Uses `global_coords` so both dense `CellGrid` and 3D sparse `LoadedBrickGrid` work seamlessly!
function dual_post_sort_tags_kernel!(send_indices, recv_indices, is_owned_sorted,
                                     halo_cell_ext::CuDeviceVector{Int32},
                                     slot_tag, slot_tag2, perm, CellID, ParticleType, gridarg,
                                     axis::Int32, is_left::Bool, n_total::Int32)
    s = thread_index()
    s > n_total && return nothing
    grid = load_grid(gridarg)
    @inbounds begin
        p = perm[s]
        tag = slot_tag[p]
        if tag >= Int32(0)
            is_owned_sorted[s] = UInt8(1)
            if tag > Int32(0)
                send_indices[tag] = s
            end
            if slot_tag2 !== nothing
                t2 = slot_tag2[p]
                if t2 > Int32(0)
                    send_indices[t2] = s
                end
            end
        else
            is_owned_sorted[s] = UInt8(0)
            if tag > typemin(Int32)
                recv_indices[-tag] = s
            end
            if ParticleType[s] != Frozen
                gc = global_coords(grid, CellID[s])
                c_axis = gc[axis]
                if is_left
                    CUDA.atomic_min!(pointer(halo_cell_ext, 1), c_axis)
                else
                    CUDA.atomic_max!(pointer(halo_cell_ext, 1), c_axis)
                end
            end
        end
    end
    return nothing
end

# Pre-sort kernel computing extreme halo cell coordinate along `axis` directly from
# `halo_records[1:n_halo]` so `SplitXCellGrid` and sparse brick zone sorting can
# partition strictly interior cells contiguously ahead of interface + halo during sorting.
function dual_halo_axis_ext_kernel!(halo_cell_ext::CuDeviceVector{Int32},
                                    halo_records, inv_cell_axis::TP,
                                    axis::Int32, is_left::Bool, n_halo::Int32) where {TP}
    idx = thread_index()
    idx > n_halo && return nothing
    @inbounds begin
        rec = halo_records[idx]
        if rec.ptype != Frozen
            c_axis = map_floor(rec.pos[axis], inv_cell_axis)
            if is_left
                CUDA.atomic_min!(pointer(halo_cell_ext, 1), c_axis)
            else
                CUDA.atomic_max!(pointer(halo_cell_ext, 1), c_axis)
            end
        end
    end
    return nothing
end

# Classify sorted particles into owned / interior / interface (and fluid / wall)
# flags in ascending sorted order so prefix-sum compaction preserves full cell locality!
# When `brick_zone` is `(int_lim, bshift)` (3D sparse zone-sorted bricks), interior
# classification aligns to the brick boundary so zone-0 interior particles occupy a
# single contiguous prefix `1:n_int`.
function dual_classify_sorted_kernel!(flag_owned, flag_int_f, flag_ifc_f, flag_int_w, flag_ifc_w,
                                      is_owned_sorted, ParticleType, CellID, gridarg,
                                      halo_cell_ext::CuDeviceVector{Int32},
                                      axis::Int32, is_left::Bool, partitioned::Bool,
                                      has_halo::Bool, n_total::Int32,
                                      brick_zone = nothing)
    s = thread_index()
    s > n_total && return nothing
    grid = load_grid(gridarg)
    @inbounds begin
        owned = is_owned_sorted[s] != UInt8(0)
        flag_owned[s] = owned ? Int32(1) : Int32(0)
        if !owned || ParticleType[s] == Frozen
            flag_int_f[s] = Int32(0)
            flag_ifc_f[s] = Int32(0)
            flag_int_w[s] = Int32(0)
            flag_ifc_w[s] = Int32(0)
            return nothing
        end
        is_interior = if !has_halo
            true
        else
            gc = global_coords(grid, CellID[s])
            c_axis = gc[axis]
            if brick_zone !== nothing
                int_lim, bshift = brick_zone
                bc = c_axis >> bshift
                is_left ? (bc < int_lim) : (bc > int_lim)
            else
                r_axis = axis_reach(grid, axis)
                ext = halo_cell_ext[1]
                is_left ? (c_axis < ext - r_axis) : (c_axis > ext + r_axis)
            end
        end
        is_fl = !partitioned || ParticleType[s] == Fluid
        flag_int_f[s] = (is_fl && is_interior) ? Int32(1) : Int32(0)
        flag_ifc_f[s] = (is_fl && !is_interior) ? Int32(1) : Int32(0)
        flag_int_w[s] = (!is_fl && is_interior) ? Int32(1) : Int32(0)
        flag_ifc_w[s] = (!is_fl && !is_interior) ? Int32(1) : Int32(0)
    end
    return nothing
end

function dual_scatter_flagged_kernel!(out, flags, scan_inclusive, n::Int32)
    s = thread_index()
    s > n && return nothing
    @inbounds if flags[s] != Int32(0)
        out[scan_inclusive[s]] = s
    end
    return nothing
end

function dual_flag_wall_slots_kernel!(flags, ParticleType, indices, n::Int32)
    m = thread_index()
    m > n && return nothing
    @inbounds flags[m] = is_pressure_boundary(ParticleType[indices[m]]) ? Int32(1) : Int32(0)
    return nothing
end

function dual_flag_nonwall_slots_kernel!(flags, ParticleType, indices, n::Int32)
    m = thread_index()
    m > n && return nothing
    @inbounds flags[m] = is_pressure_boundary(ParticleType[indices[m]]) ? Int32(0) : Int32(1)
    return nothing
end

function dual_seed_static_wall_predictor_kernel!(pos_h, vel_h, rho_h, vr_h, pc_h, inv_d_h, p_h,
                                                 pos, vel, rho, vr, pc, inv_d, p,
                                                 indices, n::Int32)
    m = thread_index()
    m > n && return nothing
    @inbounds begin
        i = indices[m]
        store_vec!(pos_h, i, load_vec(pos, i))
        if vr_h !== nothing && vr !== nothing
            vr_h[i] = vr[i]
        else
            store_vec!(vel_h, i, load_vec(vel, i))
            rho_h[i] = rho[i]
        end
        pc_h !== nothing && pc !== nothing && (pc_h[i] = pc[i])
        inv_d_h !== nothing && inv_d !== nothing && (inv_d_h[i] = inv_d[i])
        p_h !== nothing && p !== nothing && (p_h[i] = p[i])
    end
    return nothing
end

function dual_scatter_wall_slots_kernel!(out, flags, scan_inclusive, indices, n::Int32)
    m = thread_index()
    m > n && return nothing
    @inbounds if flags[m] != Int32(0)
        out[scan_inclusive[m]] = indices[m]
    end
    return nothing
end

# 1D H-cell histogram of owned fluid particles for whole-cell dynamic load balancing.
function dual_fluid_histogram_kernel!(hist, Position, ParticleType, owned_indices,
                                      inv_H::Float64, min_cell::Int32, nbins::Int32,
                                      axis::Int32, n_owned::Int32)
    idx = thread_index()
    idx > n_owned && return nothing
    @inbounds begin
        s = owned_indices[idx]
        if ParticleType[s] == Fluid
            c = map_floor(Float64(load_vec(Position, s)[axis]), inv_H)
            bin = clamp(c - min_cell + Int32(1), Int32(1), nbins)
            CUDA.atomic_add!(pointer(hist, bin), Int32(1))
        end
    end
    return nothing
end

# Helper invoked by thread 1 of `dual_local_stats_*_kernel!` to either:
# - `Publish == Val(true)`: merge current step into `stats_accum` (if present),
#   write 6 elements `[visc, dt1, maxdisp, pair_max, ov, sum_d4]` to `out` (with
#   `CUDA.threadfence_system()` when `FlushSystem == Val(true)` for zero-copy
#   mapped pinned host memory), and reset `stats_accum`.
# - `Publish == Val(false)`: accumulate stats locally and advance `step` clock
#   without any cross-GPU stats barrier (used for relaxed `dt_sync_every > 1`).
@inline function _dual_publish_or_accum_stats!(out::CuDeviceVector{T},
                                               visc::T, dt1::T, maxdisp::T, pair_max::T, ov::T,
                                               step, stats_accum, window_steps, next_dt_dev,
                                               ::Val{Publish}, ::Val{FlushSystem}) where {T, Publish, FlushSystem}
    @inbounds begin
        d4_cur = T(4) * maxdisp
        if stats_accum !== nothing
            visc     = max(stats_accum[1], visc)
            dt1      = min(stats_accum[2], dt1)
            maxdisp  = max(stats_accum[3], maxdisp)
            pair_max = max(stats_accum[4], pair_max)
            ov       = max(stats_accum[5], ov)
            sum_d4   = stats_accum[6] + d4_cur
            if window_steps !== nothing
                window_steps[1] += Int32(1)
            end
            if Publish
                out[1] = visc
                out[2] = dt1
                out[3] = maxdisp
                out[4] = pair_max
                out[5] = ov
                out[6] = sum_d4
                if FlushSystem
                    CUDA.threadfence_system()
                end
                stats_accum[1] = zero(T)
                stats_accum[2] = T(Inf)
                stats_accum[3] = zero(T)
                stats_accum[4] = zero(T)
                stats_accum[5] = zero(T)
                stats_accum[6] = zero(T)
            else
                stats_accum[1] = visc
                stats_accum[2] = dt1
                stats_accum[3] = maxdisp
                stats_accum[4] = pair_max
                stats_accum[5] = ov
                stats_accum[6] = sum_d4
                # Advance device step clock identically on BOTH ranks with locked `dt`!
                f = step.f
                s = step.i
                new_time = f[F_TIME] + f[F_DT]
                f[F_TIME] = new_time
                s[I_ITER] += Int32(1)
                clip_out = s[I_CLIP_OUTPUT] != Int32(0)
                if GPUStepState.output_time_reached(new_time, f[F_TOUT], clip_out)
                    s[I_STOP] = STOP_OUTPUT
                else
                    dt_locked = next_dt_dev[1]
                    f[F_DT] = clip_out ? min(dt_locked, f[F_TCLIP] - new_time) : dt_locked
                end
            end
        else
            out[1] = visc
            out[2] = dt1
            out[3] = maxdisp
            out[4] = pair_max
            out[5] = ov
            if length(out) >= 6
                out[6] = d4_cur
            end
            if FlushSystem
                CUDA.threadfence_system()
            end
        end
    end
    return nothing
end

# Single-block local reduction summarizing `red.partial`, `pair_signal`, and `cell_overflow`
# into a 6-element vector `[visc, dt1, maxdisp, pair_max, ov, sum_d4]` (24 B in Float32).
function dual_local_stats_kernel!(out::CuDeviceVector{T}, partial, nblocks::Int32,
                                  pair_signal, cell_overflow, step = nothing,
                                  stats_accum = nothing, window_steps = nothing,
                                  next_dt_dev = nothing,
                                  ::Val{Publish} = Val(true),
                                  ::Val{FlushSystem} = Val(false)) where {T, Publish, FlushSystem}
    _dual_step_active(step) || return nothing
    acc = SVector{3, T}(zero(T), T(Inf), zero(T))
    b = threadIdx().x
    @inbounds while b <= nblocks
        acc = step_reduce(acc, partial[b])
        b += blockDim().x
    end
    r = block_reduce(acc, step_reduce)
    if threadIdx().x == Int32(1)
        @inbounds begin
            pm = pair_signal === nothing ? zero(T) : pair_signal[1]
            ov = cell_overflow === nothing ? zero(T) : load_cell_overflow(cell_overflow, T)
            _dual_publish_or_accum_stats!(out, r[1], r[2], r[3], pm, ov,
                step, stats_accum, window_steps, next_dt_dev, Val(Publish), Val(FlushSystem))
        end
    end
    return nothing
end

# Strict-math 1-block squared-norm reducer for `GPUFuseCorrector = true`:
# reduces `fused_partials[1:nblocks]` (`SVector{4, T}` of `(||v||^2, ||a||^2, ||dx||^2, pair_rate)`)
# into the exact same 6-element `[visc, dt1, maxdisp, pair_max, ov, sum_d4]` format.
function dual_local_stats_squared_kernel!(out::CuDeviceVector{T}, squared_partials, nblocks::Int32,
                                          h::T, cell_overflow, step = nothing,
                                          stats_accum = nothing, window_steps = nothing,
                                          next_dt_dev = nothing,
                                          ::Val{Publish} = Val(true),
                                          ::Val{FlushSystem} = Val(false)) where {T, Publish, FlushSystem}
    _dual_step_active(step) || return nothing
    acc4 = SVector{4, T}(zero(T), zero(T), zero(T), zero(T))
    b = threadIdx().x
    @inbounds while b <= nblocks
        acc4 = step_reduce_max4(acc4, _load_partial4(squared_partials, b))
        b += blockDim().x
    end
    r4 = block_reduce(acc4, step_reduce_max4)
    if threadIdx().x == Int32(1)
        @inbounds begin
            visc = _nonneg_sqrt(r4[1])
            dt1 = r4[2] > zero(T) ? _nonneg_sqrt(h / _nonneg_sqrt(r4[2])) : T(Inf)
            maxdisp = _nonneg_sqrt(r4[3])
            ov = cell_overflow === nothing ? zero(T) : load_cell_overflow(cell_overflow, T)
            _dual_publish_or_accum_stats!(out, visc, dt1, maxdisp, r4[4], ov,
                step, stats_accum, window_steps, next_dt_dev, Val(Publish), Val(FlushSystem))
        end
    end
    return nothing
end

# 1-thread on-device global finish kernel executed identically on BOTH GPUs with
# canonical `(stats1, stats2)` ordering so both `StepState`s advance identically
# across K-step zero-sync batches without CPU synchronization!
function dual_global_finish_kernel!(step::DeviceStep{T},
                                    cum_d4::CuDeviceVector{Float64},
                                    next_dt_dev::CuDeviceVector{Float64},
                                    stats1::CuDeviceVector{T},
                                    stats2::CuDeviceVector{T},
                                    CFL::T, c₀::T, h::T,
                                    rebuild_limit::T, rebuild_skin::T,
                                    halo_skin_trigger::Float64,
                                    ::Val{LegacyTimestep},
                                    ::Val{NetDispRebuild},
                                    ::Val{UseOverflow},
                                    dt_limit::Float64 = Inf,
                                    rigid_ctrl = nothing,
                                    force_rebuild::Bool = false,
                                    window_steps = nothing,
                                    dt_margin::Float64 = 1.0) where {T, LegacyTimestep, NetDispRebuild, UseOverflow}
    step_active(step) || return nothing
    f = step.f
    s = step.i
    @inbounds begin
        dt_done = f[F_DT]
        new_time = f[F_TIME] + dt_done
        f[F_TIME] = new_time
        s[I_ITER] += Int32(1)

        visc     = max(stats1[1], stats2[1])
        dt1      = min(stats1[2], stats2[2])
        maxdisp  = max(stats1[3], stats2[3])
        pair_max = max(stats1[4], stats2[4])
        ov       = max(stats1[5], stats2[5])

        w_steps = Int32(1)
        if window_steps !== nothing
            w_raw = window_steps[1]
            w_steps = w_raw > Int32(0) ? w_raw : Int32(1)
            window_steps[1] = Int32(0)
        end

        acoustic = LegacyTimestep ?
            (h / (c₀ + visc)) :
            (h / (max(c₀, T(10) * visc) + h * pair_max))
        dt_base = Float64(CFL * min(dt1, acoustic))
        dt_next = min(dt_base, dt_limit)
        if rigid_ctrl !== nothing
            dt_next = Float64(GPUStepState.controlled_timestep(rigid_ctrl, T(dt_next)))
        end
        if dt_margin < 1.0
            dt_next *= dt_margin
        end
        next_dt_dev[1] = dt_next

        d4_single = Float64(T(4) * maxdisp)
        window_d4 = if w_steps > Int32(1) && length(stats1) >= 6 && length(stats2) >= 6
            min(Float64(w_steps) * d4_single, Float64(stats1[6]) + Float64(stats2[6]))
        else
            d4_single
        end
        prev_dx = T(f[F_DX])
        new_cum = cum_d4[1] + window_d4
        cum_d4[1] = new_cum
        if NetDispRebuild && UseOverflow
            dx = prev_dx >= rebuild_limit ? prev_dx : T(2) * ov
            step_disp = prev_dx >= rebuild_limit ? T(window_d4 / Float64(w_steps)) : max((dx - prev_dx) / T(w_steps), maxdisp)
        else
            dx = prev_dx + T(window_d4)
            step_disp = T(window_d4 / Float64(w_steps))
        end
        f[F_DX] = Float64(dx)
        f[F_DISP] = Float64(step_disp)
        f[F_UMAX] = LegacyTimestep ? 0.0 : Float64(visc)

        if !(isfinite(dt_next) && dt_next > 0.0)
            s[I_STOP] = STOP_DUAL_ERROR
            return nothing
        end

        clip_out = s[I_CLIP_OUTPUT] != Int32(0)
        if GPUStepState.output_time_reached(new_time, f[F_TOUT], clip_out)
            s[I_STOP] = STOP_OUTPUT
            return nothing
        end

        # Exact triangle-inequality halo closing bound: 2 * sum(maxdisp) = 0.5 * cum_d4.
        skin_exceeded = (UseOverflow && rebuild_skin > zero(T) && ov >= rebuild_skin) ||
                        (0.5 * new_cum >= halo_skin_trigger)
        if force_rebuild || dx >= rebuild_limit || skin_exceeded
            s[I_STOP] = STOP_REBUILD
            return nothing
        end

        f[F_DT] = clip_out ? min(dt_next, f[F_TCLIP] - new_time) : dt_next
    end
    return nothing
end

# Compact owned ghost data into full owned-length host-download buffers (zeros for fluids).
function dual_expand_owned_ghosts_kernel!(dst_gp, dst_gn, GhostPoints, GhostNormals,
                                          BoundarySlot, owned_indices, n_owned::Int32)
    idx = thread_index()
    idx > n_owned && return nothing
    @inbounds begin
        s = owned_indices[idx]
        gslot = BoundarySlot === nothing ? s : BoundarySlot[s]
        if gslot != Int32(0)
            dst_gp[idx] = GhostPoints[gslot]
            dst_gn[idx] = GhostNormals[gslot]
        else
            dst_gp[idx] = zero(eltype(dst_gp))
            dst_gn[idx] = zero(eltype(dst_gn))
        end
    end
    return nothing
end

include("GPUDualRankState.jl")
include("GPUDualHaloExchange.jl")
include("GPUDualDriver.jl")

include("GPUDualPhysics.jl")
include("GPUDualIntegrators.jl")
include("GPUDualISPH.jl")

end # module
