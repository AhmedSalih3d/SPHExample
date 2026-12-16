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

export DualGPUConfig, dual_gpu_devices, benchmark_dual_gpu_link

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
    is_planar_shifting, is_consistent_shifting, is_concentration_shifting, host_position_float_type
using ..SimulationConstantsConfiguration
using ..SimulationLoggerConfiguration
using ..PreProcess
using ..ProduceHDFVTK
using ..SPHMeasurements: MeasurementConfig, has_measurements, required_particle_fields
using ..OpenExternalPrograms
using ..SPHKernels
using ..SPHViscosityModels
using ..SPHDensityDiffusionModels
using ..GPUReductions
using ..GPUStepState
using ..ExternalForces: prepare_external_forces, launch_external_forces!
using ..DampingZones: prepare_damping, shift_damping
using ..GPUCellGrid
using ..GPUCellGrid: cell_coords, bin_scale, axis_reach
using ..GPUKernels
using ..GPUPPE
using ..GPUKernels: launch_updated_mdbc!, store_vel_rho_state!, store_pos_cell_overflow!, store_inverse_density!, store_pressure!,
    launch_renormalized_density_gradient!, step_reduce, choose_lanes,
    _load_partial4, step_reduce_max4, _nonneg_sqrt
using ..GPUPairwiseTimesteps: reset_pair_signal!
using ..GPUConfiguration: effective_configuration, log_effective_configuration
using ..SimulationResults: SimulationResult
using ..SimulationRestart: RestartCheckpoint, load_restart_checkpoint, prepare_restart!
using ..LiveViewerModule: LiveViewer, begin_simulation!, publish_host_frame!, publish_telemetry!,
                          publish_measurement_sample!, end_simulation!, resolve_live_viewer,
                          wait_for_live_step!, build_simulation_metadata_json
using ..SPHCellList
using ..SPHCellList: GPUParticles, GPUSupportArrays, MotionArrays,
    rebuild_cell_list!, predictor_arrays, predictor_density, predictor_vel_rho, accepted_vel_rho,
    has_canonical_pos4, has_canonical_vel_rho, has_canonical_vel_rho_p,
    canonical_pos4_enabled, canonical_vel_rho_enabled, canonical_vel_rho_p_enabled,
    predictor_fusion_enabled, corrector_fusion_enabled,
    origin_shift_enabled, compute_position_origin,
    next_output_time, output_deadline, GridExportSchedule, grid_export_due, advance_grid_export!,
    validate_shifting, resolve_pair_coordinates

import StructArrays: StructArray, components

#---------------------------------------------------------------
# Public configuration & hardware discovery API
#---------------------------------------------------------------

"""
    DualGPUConfig(; devices = nothing, split_axis = :auto, cut = nothing,
                    transfer_mode = :auto, overlap_communication = true,
                    rebalance_every = cut === nothing ? 8 : 0,
                    rebalance_threshold = 0.08, halo_skin_factor = 1.0,
                    capacity_headroom = 1.25)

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
  cell-list rebuilds (`>= 0.5`, default `1.0`).
- `capacity_headroom`: initial per-rank device capacity multiplier (`>= 1.05`,
  default `1.25`) to absorb migration without frequent reallocations.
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
end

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
        halo_skin_factor::Real = 1.0,
        capacity_headroom::Real = 1.25)
    parsed_devices = if devices === nothing
        nothing
    elseif devices isa Tuple && length(devices) == 2
        (_parse_device_ordinal(devices[1]), _parse_device_ordinal(devices[2]))
    elseif devices isa AbstractVector && length(devices) == 2
        (_parse_device_ordinal(devices[1]), _parse_device_ordinal(devices[2]))
    else
        throw(ArgumentError("DualGPUConfig devices must be nothing or a 2-element tuple/vector of device ordinals, got $devices"))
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
    return DualGPUConfig(parsed_devices, parsed_axis, parsed_cut, transfer_mode,
        Bool(overlap_communication), Int(rebalance_every), rthresh, skin, headroom)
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
        nd >= 2 || throw(ArgumentError(
            "DualGPUConfig() with devices=nothing requires at least 2 CUDA devices (found $nd). " *
            "Pass DualGPUConfig(devices=(0, 0)) for single-GPU virtual dual-partition testing."))
        (0, 1)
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
    return (; ordinals = (d0, d1), devs = (dev0, dev1), ctxs = (ctx0, ctx1),
              names = (String(CUDA.name(dev0)), String(CUDA.name(dev1))),
              same_device = same, peer_access = (p01, p10), transfer_mode = mode)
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

"""
    benchmark_dual_gpu_link(; devices = nothing, bytes = 16 * 1024^2, rounds = 5)

Measure bidirectional GPU-to-GPU transfer bandwidth (GB/s) for direct P2P / D2D
copies (when supported) and portable page-locked host staging between two CUDA
devices. Useful for verifying PCIe / NVLink peer access on a dual-GPU PC.
"""
function benchmark_dual_gpu_link(; devices = nothing, bytes::Integer = 16 * 1024^2, rounds::Integer = 5)
    bytes > 0 || throw(ArgumentError("bytes must be positive"))
    rounds >= 1 || throw(ArgumentError("rounds must be at least 1"))
    info = _resolve_dual_devices(DualGPUConfig(; devices, transfer_mode = :auto))
    dev0, dev1 = info.devs
    ctx0, ctx1 = info.ctxs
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
    try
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
              bytes = n, bidirectional_p2p_gb_s = p2p_gb_s,
              bidirectional_host_staged_gb_s = host_gb_s,
              recommended_mode = recommended)
end

#---------------------------------------------------------------
# Packed transfer record structs (bitstypes for single-DMA copies)
#---------------------------------------------------------------

struct HaloStateRecord{D, T, TP}
    pos::SVector{D, TP}
    vel::SVector{D, T}
    rho::T
end

struct HaloBoundaryState{D, T, CO}
    rho::T
    velocity::SVector{D, T}
    tangent_velocity::SVector{D, T}
    contact_offset::CO
    active::UInt8
end

struct DualParticleRecord{D, T, TP, I <: Integer, G <: Unsigned, GP, GN, SV}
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
                                      send_indices, n::Int32, step = nothing) where {D, T, TP}
    _dual_step_active(step) || return nothing
    idx = thread_index()
    idx > n && return nothing
    @inbounds begin
        s = send_indices[idx]
        x = load_vec(Position, s)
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
                                        recv_indices, n::Int32, step = nothing) where {D, T, TP}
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

function dual_pack_vec_kernel!(dst, src, indices, n::Int32, step = nothing)
    _dual_step_active(step) || return nothing
    idx = thread_index()
    idx > n && return nothing
    @inbounds dst[idx] = src[indices[idx]]
    return nothing
end

function dual_unpack_vec_kernel!(dst, src, indices, n::Int32, step = nothing)
    _dual_step_active(step) || return nothing
    idx = thread_index()
    idx > n && return nothing
    @inbounds dst[indices[idx]] = src[idx]
    return nothing
end

function dual_pack_wall_rho_kernel!(dst, Density, vel_rho, indices, n::Int32, step = nothing)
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
                                      src, indices, n::Int32, step = nothing)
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

function dual_pack_boundary_state_kernel!(dst::CuDeviceVector{HaloBoundaryState{D, T, CO}},
                                          Density, vel_rho, BoundarySlot, bdata,
                                          indices, n::Int32, step = nothing) where {D, T, CO}
    _dual_step_active(step) || return nothing
    idx = thread_index()
    idx > n && return nothing
    has_contact = CO !== Nothing && hasproperty(bdata, :contact_offsets)
    @inbounds begin
        s = indices[idx]
        bs = BoundarySlot === nothing ? s : BoundarySlot[s]
        ρ = vel_rho !== nothing ? load_vel_rho(vel_rho, s).rho : Density[s]
        act = UInt8(bdata.active[bs] ? 1 : 0)
        vel = bdata.velocity[bs]
        tvel = bdata.tangent_velocity[bs]
        coff = CO === Nothing ? nothing : (has_contact ? bdata.contact_offsets[bs] : zero(SVector{D, T}))
        dst[idx] = HaloBoundaryState{D, T, CO}(ρ, vel, tvel, coff, act)
    end
    return nothing
end

function dual_unpack_boundary_state_kernel!(Density, Velocity, vel_rho, InvDensity, Pressure,
                                            ParticleType, BoundarySlot, bdata,
                                            SimConstants, boundary_mode,
                                            src::CuDeviceVector{HaloBoundaryState{D, T, CO}},
                                            indices, n::Int32, step = nothing) where {D, T, CO}
    _dual_step_active(step) || return nothing
    idx = thread_index()
    idx > n && return nothing
    (; c₀, ρ₀, BackgroundPressure) = SimConstants
    ρ₀⁻¹ = inv(ρ₀)
    canonical_vr = is_canonical_vel_rho(vel_rho, Velocity, Density)
    has_contact = hasproperty(bdata, :contact_offsets)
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

function dual_pack_records_kernel!(dst::CuDeviceVector{DualParticleRecord{D, T, TP, I, G, GP, GN, SV}},
                                   Position, Velocity, Density, vel_rho,
                                   Acceleration, dρdtI, ID, ParticleType, GroupMarker,
                                   GhostPoints, GhostNormals, BoundarySlot, ShiftVelocity,
                                   slots, n::Int32) where {D, T, TP, I, G, GP, GN, SV}
    idx = thread_index()
    idx > n && return nothing
    has_ghosts = GP !== Nothing && !isempty(GhostPoints)
    has_sv = SV !== Nothing && ShiftVelocity !== nothing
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
        dst[idx] = DualParticleRecord{D, T, TP, I, G, GP, GN, SV}(x, v, ρ, acc, rate, pid, pt, grp, gp, gn, sv)
    end
    return nothing
end

# Compute maximum distance any owned wall ghost point extends past `cut` toward the peer side.
function dual_ghost_reach_kernel!(max_bits::CuDeviceVector{UInt32},
                                  owned_records::CuDeviceVector{DualParticleRecord{D, T, TP, I, G, GP, GN, SV}},
                                  cut::Float64, axis::Int32, is_left::Bool, n::Int32) where {D, T, TP, I, G, GP, GN, SV}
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
function dual_flag_halo_kernel!(flags::CuDeviceVector{Int32},
                                owned_records::CuDeviceVector{DualParticleRecord{D, T, TP, I, G, GP, GN, SV}},
                                cut::TP, reach_dist::TP, axis::Int32, is_left::Bool,
                                n_owned::Int32) where {D, T, TP, I, G, GP, GN, SV}
    idx = thread_index()
    idx > n_owned && return nothing
    @inbounds begin
        x_a = owned_records[idx].pos[axis]
        in_halo = is_left ? (x_a >= cut - reach_dist) : (x_a <= cut + reach_dist)
        flags[idx] = in_halo ? Int32(1) : Int32(0)
    end
    return nothing
end

function dual_scatter_halo_kernel!(send_buf::CuDeviceVector{DualParticleRecord{D, T, TP, I, G, GP, GN, SV}},
                                   send_tags::CuDeviceVector{Int32},
                                   flags::CuDeviceVector{Int32},
                                   scan_inclusive::CuDeviceVector{Int32},
                                   owned_records::CuDeviceVector{DualParticleRecord{D, T, TP, I, G, GP, GN, SV}},
                                   n_owned::Int32) where {D, T, TP, I, G, GP, GN, SV}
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
                                   use_mdbc::Bool)
    idx = thread_index()
    if !use_mdbc
        return nothing
    end
    if idx <= n_owned
        @inbounds begin
            rec = owned_records[idx]
            if rec.ghost_point !== nothing && is_pressure_boundary(rec.ptype) && !iszero(rec.ghost_point)
                CUDA.atomic_add!(pointer(counts, 1), Int32(1))
            end
        end
    elseif idx <= n_owned + n_halo
        @inbounds begin
            rec = halo_records[idx - n_owned]
            if rec.ghost_point !== nothing && is_pressure_boundary(rec.ptype) && !iszero(rec.ghost_point)
                CUDA.atomic_add!(pointer(counts, 2), Int32(1))
            end
        end
    end
    return nothing
end

function dual_unpack_records_to_gpu_kernel!(Position, Velocity, Density, vel_rho,
                                            Acceleration, dρdtI, ID, ParticleType, GroupMarker,
                                            GhostPoints, GhostNormals, BoundarySlot, ShiftVelocity,
                                            slot_tag, ghost_counters,
                                            owned_records, send_tags, n_owned::Int32,
                                            halo_records, n_halo::Int32,
                                            n_owned_ghosts::Int32,
                                            SimConstants, use_mdbc::Bool)
    idx = thread_index()
    n_total = n_owned + n_halo
    idx > n_total && return nothing
    (; c₀, ρ₀, BackgroundPressure) = SimConstants
    ρ₀⁻¹ = inv(ρ₀)
    canonical_vr = is_canonical_vel_rho(vel_rho, Velocity, Density)
    has_sv = ShiftVelocity !== nothing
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
        slot_tag[idx] = is_owned ? send_tags[idx] : -(idx - n_owned)
        if use_mdbc && rec.ghost_point !== nothing
            has_g = is_pressure_boundary(rec.ptype) && !iszero(rec.ghost_point)
            if compact_ghosts
                if has_g
                    if is_owned
                        gslot = CUDA.atomic_add!(pointer(ghost_counters, 1), Int32(1)) + Int32(1)
                    else
                        gslot = n_owned_ghosts + CUDA.atomic_add!(pointer(ghost_counters, 2), Int32(1)) + Int32(1)
                    end
                    BoundarySlot[idx] = gslot
                    GhostPoints[gslot] = rec.ghost_point
                    GhostNormals[gslot] = rec.ghost_normal
                else
                    BoundarySlot[idx] = Int32(0)
                end
            else
                GhostPoints[idx] = rec.ghost_point
                GhostNormals[idx] = rec.ghost_normal
            end
        end
    end
    return nothing
end

# After cell-list sorting (`cl.Perm`), recover 1-to-1 `send_indices`, `recv_indices`,
# `is_owned_sorted`, and extreme halo cell coordinate along `split_axis`.
function dual_post_sort_tags_kernel!(send_indices, recv_indices, is_owned_sorted,
                                     halo_cell_ext::CuDeviceVector{Int32},
                                     slot_tag, perm, CellID, gridarg,
                                     axis::Int32, is_left::Bool, n_total::Int32)
    s = thread_index()
    s > n_total && return nothing
    grid = load_grid(gridarg)
    @inbounds begin
        tag = slot_tag[perm[s]]
        if tag >= Int32(0)
            is_owned_sorted[s] = UInt8(1)
            if tag > Int32(0)
                send_indices[tag] = s
            end
        else
            is_owned_sorted[s] = UInt8(0)
            recv_indices[-tag] = s
            lc = local_coords(grid, CellID[s])
            c_axis = lc[axis]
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
function dual_classify_sorted_kernel!(flag_owned, flag_int_f, flag_ifc_f, flag_int_w, flag_ifc_w,
                                      is_owned_sorted, ParticleType, CellID, gridarg,
                                      halo_cell_ext::CuDeviceVector{Int32},
                                      axis::Int32, is_left::Bool, partitioned::Bool,
                                      has_halo::Bool, n_total::Int32)
    s = thread_index()
    s > n_total && return nothing
    grid = load_grid(gridarg)
    @inbounds begin
        owned = is_owned_sorted[s] != UInt8(0)
        flag_owned[s] = owned ? Int32(1) : Int32(0)
        if !owned
            flag_int_f[s] = Int32(0)
            flag_ifc_f[s] = Int32(0)
            flag_int_w[s] = Int32(0)
            flag_ifc_w[s] = Int32(0)
            return nothing
        end
        is_interior = if !has_halo
            true
        else
            lc = local_coords(grid, CellID[s])
            c_axis = lc[axis]
            r_axis = axis_reach(grid, axis)
            ext = halo_cell_ext[1]
            is_left ? (c_axis < ext - r_axis) : (c_axis > ext + r_axis)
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

# Single-block local reduction summarizing `red.partial`, `pair_signal`, and `cell_overflow`
# into a 5-element vector `[visc, dt1, maxdisp, pair_max, ov]` (20 B in Float32).
function dual_local_stats_kernel!(out::CuDeviceVector{T}, partial, nblocks::Int32,
                                  pair_signal, cell_overflow, step = nothing) where {T}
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
            out[1] = r[1]
            out[2] = r[2]
            out[3] = r[3]
            out[4] = pair_signal === nothing ? zero(T) : pair_signal[1]
            out[5] = cell_overflow === nothing ? zero(T) : load_cell_overflow(cell_overflow, T)
        end
    end
    return nothing
end

# Strict-math 1-block squared-norm reducer for `GPUFuseCorrector = true`:
# reduces `fused_partials[1:nblocks]` (`SVector{4, T}` of `(||v||^2, ||a||^2, ||dx||^2, pair_rate)`)
# into the exact same 5-element `[visc, dt1, maxdisp, pair_max, ov]` format.
function dual_local_stats_squared_kernel!(out::CuDeviceVector{T}, squared_partials, nblocks::Int32,
                                          h::T, cell_overflow, step = nothing) where {T}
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
            out[1] = _nonneg_sqrt(r4[1])
            out[2] = r4[2] > zero(T) ? _nonneg_sqrt(h / _nonneg_sqrt(r4[2])) : T(Inf)
            out[3] = _nonneg_sqrt(r4[3])
            out[4] = r4[4]
            out[5] = cell_overflow === nothing ? zero(T) : load_cell_overflow(cell_overflow, T)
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
                                    ::Val{UseOverflow}) where {T, LegacyTimestep, NetDispRebuild, UseOverflow}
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

        acoustic = LegacyTimestep ?
            (h / (c₀ + visc)) :
            (h / (max(c₀, T(10) * visc) + h * pair_max))
        dt_next = Float64(CFL * min(dt1, acoustic))
        next_dt_dev[1] = dt_next

        d4 = T(4) * maxdisp
        prev_dx = T(f[F_DX])
        new_cum = cum_d4[1] + Float64(d4)
        cum_d4[1] = new_cum
        if NetDispRebuild && UseOverflow
            dx = prev_dx >= rebuild_limit ? prev_dx : T(2) * ov
            step_disp = prev_dx >= rebuild_limit ? d4 : max(dx - prev_dx, maxdisp)
        else
            dx = prev_dx + d4
            step_disp = d4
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

        skin_exceeded = (UseOverflow && rebuild_skin > zero(T) && ov >= rebuild_skin) ||
                        (new_cum >= halo_skin_trigger)
        if dx >= rebuild_limit || skin_exceeded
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

#---------------------------------------------------------------
# Per-rank device state & backing pool
#---------------------------------------------------------------

mutable struct DualRankBacking{D, T, TP, I <: Integer, G <: Unsigned}
    capacity::Int
    ghost_capacity::Int
    # Double-buffered persistent particle arrays (a = primary, b = scratch)
    pos_a::CuVector{SVector{D, TP}}; pos_b::CuVector{SVector{D, TP}}
    pos4_a::Union{Nothing, CuVector{Pos4{D, TP}}}; pos4_b::Union{Nothing, CuVector{Pos4{D, TP}}}
    vel_a::CuVector{SVector{D, T}}; vel_b::CuVector{SVector{D, T}}
    rho_a::CuVector{T}; rho_b::CuVector{T}
    vr_a::Any; vr_b::Any
    id_a::CuVector{I}; id_b::CuVector{I}
    type_a::CuVector{ParticleType}; type_b::CuVector{ParticleType}
    grp_a::CuVector{G}; grp_b::CuVector{G}
    acc_a::CuVector{SVector{D, T}}; acc_b::CuVector{SVector{D, T}}
    cid::CuVector{Int32}
    bslot_a::Union{Nothing, CuVector{Int32}}; bslot_b::Union{Nothing, CuVector{Int32}}
    gp::CuVector{SVector{D, TP}}; gn::CuVector{SVector{D, T}}
    ghost_idx::CuVector{Int32}
    kern::CuVector{T}; kgrad::CuVector{SVector{D, T}}
    # Support arrays
    drhodt::CuVector{T}
    pos_half::CuVector{SVector{D, TP}}
    pos4_half::Union{Nothing, CuVector{Pos4{D, TP}}}
    vel_half::CuVector{SVector{D, T}}
    rho_half::CuVector{T}
    vr_half::Any
    pos_cells::Union{Nothing, CuVector{PosCell{D, T}}}
    pos_cells_half::Union{Nothing, CuVector{PosCell{D, T}}}
    grad_c::CuVector{SVector{D, T}}
    div_r::CuVector{T}
    inv_rho::Union{Nothing, CuVector{T}}
    inv_rho_half::Union{Nothing, CuVector{T}}
    pressure::Union{Nothing, CuVector{T}}
    pressure_half::Union{Nothing, CuVector{T}}
    shift_vel::Union{Nothing, CuVector{SVector{D, T}}}
    shift_vel_half::Union{Nothing, CuVector{SVector{D, T}}}
    density_grad::Union{Nothing, CuVector{SVector{D, T}}}
    # UpdatedMDBC boundary_data backing
    bd_active::Union{Nothing, CuVector{Bool}}
    bd_vel::Union{Nothing, CuVector{SVector{D, T}}}
    bd_tvel::Union{Nothing, CuVector{SVector{D, T}}}
    bd_contact::Union{Nothing, CuVector{SVector{D, T}}}
    # CellListWorkspace per-particle backing
    cl_perm::CuVector{Int32}
    cl_cid_scratch::CuVector{Int32}
    cl_multi::CuVector{Int32}
    # Classification / compaction scratch
    slot_tag::CuVector{Int32}
    is_owned_sorted::CuVector{UInt8}
    flags_owned::CuVector{Int32}
    flags_int_f::CuVector{Int32}
    flags_ifc_f::CuVector{Int32}
    flags_int_w::CuVector{Int32}
    flags_ifc_w::CuVector{Int32}
    scan_tmp::CuVector{Int32}
    owned_idx_back::CuVector{Int32}
    int_f_idx_back::CuVector{Int32}
    ifc_f_idx_back::CuVector{Int32}
    int_w_idx_back::CuVector{Int32}
    ifc_w_idx_back::CuVector{Int32}
end

function _alloc_vr_backing(::Val{D}, ::Type{T}, cap::Int, pack_vr::Bool, pack_vrp::Bool) where {D, T}
    if pack_vrp
        return CuVector{VelRhoP{2, Float32}}(undef, cap)
    elseif pack_vr
        return CuVector{VelRho{D, T}}(undef, cap)
    else
        return nothing
    end
end

function _allocate_rank_backing(::Val{D}, ::Type{T}, ::Type{TP}, ::Type{I}, ::Type{G},
                                cap::Int, gcap::Int;
                                pack_pos4::Bool, pack_vr::Bool, pack_vrp::Bool,
                                use_pos_cells::Bool, use_mdbc::Bool, cloned_boundary::Bool,
                                no_penetration::Bool, free_slip_contact::Bool, store_kernel::Bool,
                                need_grad_c::Bool, need_div_r::Bool,
                                cache_fields::Bool, consistent_shift::Bool,
                                antuono::Bool, deterministic::Bool) where {D, T, TP, I, G}
    cap = max(cap, 64)
    gcap = use_mdbc ? max(gcap, 32) : 0
    pos_a = pack_pos4 ? CuVector{SVector{D, TP}}(undef, 0) : CuVector{SVector{D, TP}}(undef, cap)
    pos_b = pack_pos4 ? CuVector{SVector{D, TP}}(undef, 0) : CuVector{SVector{D, TP}}(undef, cap)
    pos4_a = pack_pos4 ? CuVector{Pos4{D, TP}}(undef, cap) : nothing
    pos4_b = pack_pos4 ? CuVector{Pos4{D, TP}}(undef, cap) : nothing
    vr_a = _alloc_vr_backing(Val(D), T, cap, pack_vr, pack_vrp)
    vr_b = _alloc_vr_backing(Val(D), T, cap, pack_vr, pack_vrp)
    use_packed_vr = vr_a !== nothing
    vel_a = use_packed_vr ? CuVector{SVector{D, T}}(undef, 0) : CuVector{SVector{D, T}}(undef, cap)
    vel_b = use_packed_vr ? CuVector{SVector{D, T}}(undef, 0) : CuVector{SVector{D, T}}(undef, cap)
    rho_a = use_packed_vr ? CuVector{T}(undef, 0) : CuVector{T}(undef, cap)
    rho_b = use_packed_vr ? CuVector{T}(undef, 0) : CuVector{T}(undef, cap)

    pos_half = pack_pos4 ? CuVector{SVector{D, TP}}(undef, 0) : CuVector{SVector{D, TP}}(undef, cap)
    pos4_half = pack_pos4 ? CuVector{Pos4{D, TP}}(undef, cap) : nothing
    vr_half = _alloc_vr_backing(Val(D), T, cap, pack_vr, pack_vrp)
    vel_half = use_packed_vr ? CuVector{SVector{D, T}}(undef, 0) : CuVector{SVector{D, T}}(undef, cap)
    rho_half = use_packed_vr ? CuVector{T}(undef, 0) : CuVector{T}(undef, cap)

    return DualRankBacking{D, T, TP, I, G}(
        cap, gcap,
        pos_a, pos_b, pos4_a, pos4_b, vel_a, vel_b, rho_a, rho_b, vr_a, vr_b,
        CuVector{I}(undef, cap), CuVector{I}(undef, cap),
        CuVector{ParticleType}(undef, cap), CuVector{ParticleType}(undef, cap),
        CuVector{G}(undef, cap), CuVector{G}(undef, cap),
        CuVector{SVector{D, T}}(undef, cap), CuVector{SVector{D, T}}(undef, cap),
        CuVector{Int32}(undef, cap),
        use_mdbc ? CuVector{Int32}(undef, cap) : nothing,
        use_mdbc ? CuVector{Int32}(undef, cap) : nothing,
        CuVector{SVector{D, TP}}(undef, gcap),
        CuVector{SVector{D, T}}(undef, gcap),
        CuVector{Int32}(undef, gcap),
        CuVector{T}(undef, store_kernel ? cap : 0),
        CuVector{SVector{D, T}}(undef, store_kernel ? cap : 0),
        CuVector{T}(undef, cap),
        pos_half, pos4_half, vel_half, rho_half, vr_half,
        use_pos_cells ? CuVector{PosCell{D, T}}(undef, cap) : nothing,
        use_pos_cells ? CuVector{PosCell{D, T}}(undef, cap) : nothing,
        CuVector{SVector{D, T}}(undef, need_grad_c ? cap : 0),
        CuVector{T}(undef, need_div_r ? cap : 0),
        cache_fields ? CuVector{T}(undef, cap) : nothing,
        cache_fields ? CuVector{T}(undef, cap) : nothing,
        cache_fields ? CuVector{T}(undef, cap) : nothing,
        cache_fields ? CuVector{T}(undef, cap) : nothing,
        consistent_shift ? CUDA.zeros(SVector{D, T}, cap) : nothing,
        consistent_shift ? CUDA.zeros(SVector{D, T}, cap) : nothing,
        antuono ? CUDA.zeros(SVector{D, T}, cap) : nothing,
        cloned_boundary ? CUDA.ones(Bool, gcap) : nothing,
        cloned_boundary ? CUDA.zeros(SVector{D, T}, gcap) : nothing,
        cloned_boundary ? CUDA.zeros(SVector{D, T}, gcap) : nothing,
        (cloned_boundary && (no_penetration || free_slip_contact)) ? CUDA.zeros(SVector{D, T}, gcap) : nothing,
        CuVector{Int32}(undef, cap),
        CuVector{Int32}(undef, cap),
        CuVector{Int32}(undef, deterministic ? max(1, cld(cap, 2)) : 0),
        CuVector{Int32}(undef, cap),
        CuVector{UInt8}(undef, cap),
        CuVector{Int32}(undef, cap),
        CuVector{Int32}(undef, cap),
        CuVector{Int32}(undef, cap),
        CuVector{Int32}(undef, cap),
        CuVector{Int32}(undef, cap),
        CuVector{Int32}(undef, cap),
        CuVector{Int32}(undef, cap),
        CuVector{Int32}(undef, cap),
        CuVector{Int32}(undef, cap),
        CuVector{Int32}(undef, cap),
        CuVector{Int32}(undef, cap),
    )
end

function _backing_device_bytes(b::DualRankBacking)
    bytes = 0
    for f in fieldnames(typeof(b))
        v = getfield(b, f)
        if v isa CuArray
            bytes += sizeof(v)
        end
    end
    return bytes
end

mutable struct DualStepGraphs
    g_motion::Union{Nothing, CUDA.CuGraphExec}
    g_pack1::Union{Nothing, CUDA.CuGraphExec}
    g_unpack1::Union{Nothing, CUDA.CuGraphExec}
    g_mdbc1_send::Union{Nothing, CUDA.CuGraphExec}
    g_mdbc1_recv::Union{Nothing, CUDA.CuGraphExec}
    g_int1::Union{Nothing, CUDA.CuGraphExec}
    g_s1_compute::Union{Nothing, CUDA.CuGraphExec}
    g_pack2::Union{Nothing, CUDA.CuGraphExec}
    g_unpack2::Union{Nothing, CUDA.CuGraphExec}
    g_mdbc2_send::Union{Nothing, CUDA.CuGraphExec}
    g_mdbc2_recv::Union{Nothing, CUDA.CuGraphExec}
    g_int2::Union{Nothing, CUDA.CuGraphExec}
    g_s2_compute_stats_send::CUDA.CuGraphExec
    g_finish::CUDA.CuGraphExec
end

function _count_captured_graphs(g::Union{Nothing, DualStepGraphs})
    g === nothing && return 0
    c = 0
    for f in fieldnames(DualStepGraphs)
        getfield(g, f) === nothing || (c += 1)
    end
    return c
end

mutable struct DualRankState{D, T, TP, I <: Integer, G <: Unsigned, R, B}
    rank::Int
    dev::CuDevice
    ctx::CuContext
    compute_stream::CuStream
    copy_stream::CuStream
    # Events (created in this rank's context, except host_buf_free_ev/stats_free_ev which are in peer's context!)
    pack_ready_ev::CuEvent
    send_done_ev::CuEvent
    halo_ready_ev::CuEvent
    unpack_done_ev::CuEvent
    stats_ready_ev::CuEvent
    stats_sent_ev::CuEvent
    host_buf_free_ev::CuEvent
    stats_free_ev::CuEvent
    # Backing storage + active views
    backing::DualRankBacking{D, T, TP, I, G}
    gpu::Any
    sup::Any
    cl::CellListWorkspace{D, TP}
    red::ReductionWorkspace{SVector{3, T}}
    pair_signal::Union{Nothing, CuVector{T}}
    motion::Any
    external_forces::Any
    damping::Any
    # Device-resident step state & fusion/graph buffers
    step_state::StepState{T}
    cum_d4_dev::CuVector{Float64}
    next_dt_dev::CuVector{Float64}
    peer_stats_dev::CuVector{T}
    host_stats_exchange::PortableHostBuffer{T}
    fused_partials::CuVector{SVector{4, T}}
    n_int_corr_blocks::Int
    n_ifc_corr_blocks::Int
    graphs::Union{Nothing, DualStepGraphs}
    # Live particle counts & index lists (views into backing)
    n_owned::Int
    n_halo::Int
    n_total::Int
    n_owned_ghosts::Int
    n_halo_walls::Int
    n_send::Int
    n_recv::Int
    n_send_walls::Int
    n_recv_walls::Int
    owned_indices::CuVector{Int32}
    interior_fluid_indices::CuVector{Int32}
    interface_fluid_indices::CuVector{Int32}
    interior_wall_indices::CuVector{Int32}
    interface_wall_indices::CuVector{Int32}
    send_indices::CuVector{Int32}
    recv_indices::CuVector{Int32}
    send_wall_indices::CuVector{Int32}
    recv_wall_indices::CuVector{Int32}
    # Halo & migration communication buffers
    send_state_buf::CuVector{HaloStateRecord{D, T, TP}}
    recv_state_buf::CuVector{HaloStateRecord{D, T, TP}}
    send_wall_rho::CuVector{T}
    recv_wall_rho::CuVector{T}
    send_bstate_buf::CuVector{B}
    recv_bstate_buf::CuVector{B}
    send_vec_buf::CuVector{SVector{D, T}}
    recv_vec_buf::CuVector{SVector{D, T}}
    owned_stage::CuVector{R}
    mig_send_buf::CuVector{R}
    mig_recv_buf::CuVector{R}
    halo_send_buf::CuVector{R}
    halo_recv_buf::CuVector{R}
    stay_slots::CuVector{Int32}
    mig_slots::CuVector{Int32}
    send_tags::CuVector{Int32}
    wall_flags::CuVector{Int32}
    wall_scan::CuVector{Int32}
    small_counts::CuVector{Int32}
    ghost_reach_bits::CuVector{UInt32}
    halo_cell_ext::CuVector{Int32}
    local_stats_dev::CuVector{T}
    local_stats_host::PortableHostBuffer{T}
    # Portable pinned host staging for :host_staged transfer mode (owned by sender rank)
    host_state_stage::PortableHostBuffer{HaloStateRecord{D, T, TP}}
    host_wall_rho_stage::PortableHostBuffer{T}
    host_bstate_stage::PortableHostBuffer{B}
    host_vec_stage::PortableHostBuffer{SVector{D, T}}
    host_rec_stage::PortableHostBuffer{R}
    # Dynamic rebalancing histogram buffer
    hist_dev::CuVector{Int32}
    # Output gather scratch on device
    out_pos::CuVector{SVector{D, TP}}
    out_vec::CuVector{SVector{D, T}}
    out_scalar::CuVector{T}
    out_id::CuVector{I}
    out_type::CuVector{ParticleType}
    out_grp::CuVector{G}
    out_gp::CuVector{SVector{D, TP}}
    out_gn::CuVector{SVector{D, T}}
    # Peak telemetry
    peak_owned::Int
    peak_halo::Int
end

function _make_support_arrays(::Val{D}, ::Type{T}, ::Type{TP},
                              drhodt, vel_half, pos_half, pos4_half, rho_half,
                              inv_rho, pressure, inv_rho_half, pressure_half,
                              grad_c, div_r, sv, sv_half, dgrad,
                              pc, pc_half, vr_half, bdata, pair_signal) where {D, T, TP}
    pbounds = CuVector{SVector{6, Float64}}(undef, 0)
    return GPUSupportArrays{D, T, TP, typeof(drhodt), typeof(pos_half), typeof(pos4_half),
        typeof(vel_half), typeof(rho_half), typeof(pc), typeof(vr_half), typeof(bdata),
        typeof(inv_rho), Nothing, Nothing, typeof(pair_signal), Nothing, Nothing,
        typeof(sv), typeof(sv_half), typeof(dgrad), Nothing}(
        drhodt, vel_half, pos_half, pos4_half, rho_half,
        inv_rho, pressure, inv_rho_half, pressure_half,
        grad_c, div_r, sv, sv_half, dgrad, nothing,
        pc, pc_half, nothing, vr_half, bdata, pbounds,
        nothing, nothing, pair_signal, nothing, nothing,
        false, false, false)
end

function _wrap_rank_views!(r::DualRankState{D, T, TP, I, G}, n_total::Int, n_ghosts::Int,
                           origin::SVector{D, Float64};
                           pack_pos4::Bool, pack_vr::Bool, pack_vrp::Bool,
                           use_mdbc::Bool, cloned_boundary::Bool, no_penetration::Bool, free_slip_contact::Bool,
                           store_kernel::Bool, need_grad_c::Bool, need_div_r::Bool,
                           cache_fields::Bool, consistent_shift::Bool, antuono::Bool,
                           deterministic::Bool) where {D, T, TP, I, G}
    b = r.backing
    # Primary & scratch particle arrays
    pos4_a = pack_pos4 ? _subcu(b.pos4_a, n_total) : nothing
    pos4_b = pack_pos4 ? _subcu(b.pos4_b, n_total) : nothing
    pos_a = pack_pos4 ? Pos4PosView(pos4_a) : _subcu(b.pos_a, n_total)
    pos_b = pack_pos4 ? Pos4PosView(pos4_b) : _subcu(b.pos_b, n_total)
    vr_a = (pack_vr || pack_vrp) ? _subcu(b.vr_a, n_total) : nothing
    vr_b = (pack_vr || pack_vrp) ? _subcu(b.vr_b, n_total) : nothing
    vel_a = vr_a !== nothing ? VelRhoVelView(vr_a) : _subcu(b.vel_a, n_total)
    vel_b = vr_b !== nothing ? VelRhoVelView(vr_b) : _subcu(b.vel_b, n_total)
    rho_a = vr_a !== nothing ? VelRhoRhoView(vr_a) : _subcu(b.rho_a, n_total)
    rho_b = vr_b !== nothing ? VelRhoRhoView(vr_b) : _subcu(b.rho_b, n_total)
    id_a = _subcu(b.id_a, n_total); id_b = _subcu(b.id_b, n_total)
    type_a = _subcu(b.type_a, n_total); type_b = _subcu(b.type_b, n_total)
    grp_a = _subcu(b.grp_a, n_total); grp_b = _subcu(b.grp_b, n_total)
    acc_a = _subcu(b.acc_a, n_total); acc_b = _subcu(b.acc_b, n_total)
    cid = _subcu(b.cid, n_total)
    bslot_a = use_mdbc ? _subcu(b.bslot_a, n_total) : nothing
    bslot_b = use_mdbc ? _subcu(b.bslot_b, n_total) : nothing
    gp = use_mdbc ? _subcu(b.gp, n_ghosts) : CuVector{SVector{D, TP}}(undef, 0)
    gn = use_mdbc ? _subcu(b.gn, n_ghosts) : CuVector{SVector{D, T}}(undef, 0)
    ghost_idx = use_mdbc ? _subcu(b.ghost_idx, n_ghosts) : CuVector{Int32}(undef, 0)
    kern = store_kernel ? _subcu(b.kern, n_total) : CuVector{T}(undef, 0)
    kgrad = store_kernel ? _subcu(b.kgrad, n_total) : CuVector{SVector{D, T}}(undef, 0)

    scratch = (
        Position = pos_b, Pos4 = pos4_b, Velocity = vel_b, Density = rho_b, VelRho = vr_b,
        ID = id_b, Type = type_b, GroupMarker = grp_b,
        GhostPoints = CuVector{SVector{D, TP}}(undef, 0),
        GhostNormals = CuVector{SVector{D, T}}(undef, 0),
        BoundarySlot = bslot_b,
        Acceleration = acc_b, AccRate = nothing,
    )
    r.gpu = GPUParticles{D, T, TP, typeof(scratch)}(
        pos_a, pos4_a, vel_a, rho_a, vr_a, id_a, type_a, grp_a,
        gp, gn, acc_a, nothing, cid, ghost_idx, bslot_a, kern, kgrad, scratch, origin)

    # Support arrays
    drhodt = _subcu(b.drhodt, n_total)
    pos4_half = pack_pos4 ? _subcu(b.pos4_half, n_total) : nothing
    pos_half = pack_pos4 ? Pos4PosView(pos4_half) : _subcu(b.pos_half, n_total)
    vr_half = (pack_vr || pack_vrp) ? _subcu(b.vr_half, n_total) : nothing
    vel_half = vr_half !== nothing ? VelRhoVelView(vr_half) : _subcu(b.vel_half, n_total)
    rho_half = vr_half !== nothing ? VelRhoRhoView(vr_half) : _subcu(b.rho_half, n_total)
    pc = b.pos_cells !== nothing ? _subcu(b.pos_cells, n_total) : nothing
    pc_half = b.pos_cells_half !== nothing ? _subcu(b.pos_cells_half, n_total) : nothing
    grad_c = need_grad_c ? _subcu(b.grad_c, n_total) : CuVector{SVector{D, T}}(undef, 0)
    div_r = need_div_r ? _subcu(b.div_r, n_total) : CuVector{T}(undef, 0)
    inv_rho = cache_fields ? _subcu(b.inv_rho, n_total) : nothing
    inv_rho_half = cache_fields ? _subcu(b.inv_rho_half, n_total) : nothing
    pressure = cache_fields ? _subcu(b.pressure, n_total) : nothing
    pressure_half = cache_fields ? _subcu(b.pressure_half, n_total) : nothing
    sv = consistent_shift ? _subcu(b.shift_vel, n_total) : nothing
    sv_half = consistent_shift ? _subcu(b.shift_vel_half, n_total) : nothing
    dgrad = antuono ? _subcu(b.density_grad, n_total) : nothing

    bdata = if cloned_boundary
        base = (; active = _subcu(b.bd_active, n_ghosts),
                  velocity = _subcu(b.bd_vel, n_ghosts),
                  tangent_velocity = _subcu(b.bd_tvel, n_ghosts),
                  slots = bslot_a)
        if no_penetration || free_slip_contact
            base = merge(base, (; contact_offsets = _subcu(b.bd_contact, n_ghosts)))
            free_slip_contact && (base = merge(base, (; free_slip_contact = Val(true))))
        end
        base
    else
        nothing
    end

    r.sup = _make_support_arrays(Val(D), T, TP,
        drhodt, vel_half, pos_half, pos4_half, rho_half,
        inv_rho, pressure, inv_rho_half, pressure_half,
        grad_c, div_r, sv, sv_half, dgrad,
        pc, pc_half, vr_half, bdata, r.pair_signal)

    # CellListWorkspace per-particle scratch views
    r.cl.Perm = _subcu(b.cl_perm, n_total)
    r.cl.CellIDScratch = _subcu(b.cl_cid_scratch, n_total)
    r.cl.MultiCells = deterministic ? _subcu(b.cl_multi, max(1, cld(n_total, 2))) : CuVector{Int32}(undef, 0)
    return nothing
end

function _ensure_rank_capacity!(r::DualRankState{D, T, TP, I, G}, n_total::Int, n_ghosts::Int;
                                kwargs...) where {D, T, TP, I, G}
    b = r.backing
    need_p = n_total > b.capacity
    need_g = n_ghosts > b.ghost_capacity
    if need_p || need_g
        new_cap = need_p ? max(n_total + 256, ceil(Int, 1.35 * n_total)) : b.capacity
        new_gcap = need_g ? max(n_ghosts + 128, ceil(Int, 1.35 * n_ghosts)) : b.ghost_capacity
        CUDA.device!(r.dev) do
            CUDA.synchronize(r.compute_stream)
            CUDA.synchronize(r.copy_stream)
            r.backing = _allocate_rank_backing(Val(D), T, TP, I, G, new_cap, new_gcap; kwargs...)
        end
    end
    return nothing
end

function _rank_device_bytes(r::DualRankState)
    bytes = _backing_device_bytes(r.backing)
    cl = r.cl
    for v in (cl.CellStart, cl.Counts, cl.WallRowMask, cl.n_fluid_dev, cl.cell_overflow,
              cl.grid_dev, cl.grid_state_dev, cl.MultiCellCount,
              r.red.partial, r.pair_signal,
              r.send_state_buf, r.recv_state_buf, r.send_wall_rho, r.recv_wall_rho,
              r.send_bstate_buf, r.recv_bstate_buf, r.send_vec_buf, r.recv_vec_buf,
              r.owned_stage, r.mig_send_buf, r.mig_recv_buf, r.halo_send_buf, r.halo_recv_buf,
              r.stay_slots, r.mig_slots, r.send_tags, r.wall_flags, r.wall_scan,
              r.small_counts, r.ghost_reach_bits, r.halo_cell_ext, r.local_stats_dev,
              r.step_state.raw_dev, r.cum_d4_dev, r.next_dt_dev, r.peer_stats_dev, r.fused_partials,
              r.hist_dev, r.out_pos, r.out_vec, r.out_scalar, r.out_id, r.out_type, r.out_grp,
              r.out_gp, r.out_gn)
        if v isa CuArray
            bytes += sizeof(v)
        end
    end
    return bytes
end

function _rank_host_staging_bytes(r::DualRankState)
    return portable_bytes(r.local_stats_host) +
           portable_bytes(r.host_stats_exchange) +
           portable_bytes(r.host_state_stage) +
           portable_bytes(r.host_wall_rho_stage) +
           portable_bytes(r.host_bstate_stage) +
           portable_bytes(r.host_vec_stage) +
           portable_bytes(r.host_rec_stage)
end

#---------------------------------------------------------------
# Unified bidirectional GPU-to-GPU async transfer engine
#---------------------------------------------------------------

function _bidirectional_transfer!(ranks::Tuple{DualRankState, DualRankState},
                                  src_bufs::Tuple{CuVector{E}, CuVector{E}},
                                  dst_bufs::Tuple{CuVector{E}, CuVector{E}},
                                  host_stages::Tuple{PortableHostBuffer{E}, PortableHostBuffer{E}},
                                  counts::Tuple{Int, Int},
                                  transfer_mode::Symbol;
                                  wait_pack_ready::Bool = false) where {E}
    # Phase 1: enqueue send from each rank on its copy_stream
    for r_idx in 1:2
        r = ranks[r_idx]
        p_idx = 3 - r_idx
        p = ranks[p_idx]
        n = counts[r_idx]
        CUDA.device!(r.dev) do
            s = r.copy_stream
            if wait_pack_ready
                CUDA.wait(r.pack_ready_ev, s)
            end
            if n > 0
                nbytes = n * sizeof(E)
                if transfer_mode === :same_device
                    CUDA.wait(p.unpack_done_ev, s)
                    GC.@preserve src_bufs dst_bufs begin
                        CUDA.CUDACore.cuMemcpyDtoDAsync_v2(pointer(dst_bufs[p_idx]), pointer(src_bufs[r_idx]), nbytes, s)
                    end
                elseif transfer_mode === :p2p
                    CUDA.wait(p.unpack_done_ev, s)
                    GC.@preserve src_bufs dst_bufs begin
                        CUDA.CUDACore.cuMemcpyPeerAsync(pointer(dst_bufs[p_idx]), p.ctx, pointer(src_bufs[r_idx]), r.ctx, nbytes, s)
                    end
                else # :host_staged
                    if n > host_stages[r_idx].capacity
                        CUDA.synchronize(r.host_buf_free_ev)
                        ensure_capacity!(host_stages[r_idx], n)
                    else
                        CUDA.wait(r.host_buf_free_ev, s)
                    end
                    GC.@preserve host_stages src_bufs begin
                        unsafe_copyto!(pointer(host_stages[r_idx].arr), pointer(src_bufs[r_idx]), n; stream = s, async = true)
                    end
                end
            end
            CUDA.record(r.send_done_ev, s)
        end
    end

    # Phase 2: on each receiver's copy_stream, wait on peer's send_done_ev and complete H2D if host-staged
    for r_idx in 1:2
        r = ranks[r_idx]
        p_idx = 3 - r_idx
        p = ranks[p_idx]
        n = counts[p_idx]
        CUDA.device!(r.dev) do
            s = r.copy_stream
            CUDA.wait(p.send_done_ev, s)
            if transfer_mode === :host_staged && n > 0
                GC.@preserve host_stages dst_bufs begin
                    unsafe_copyto!(pointer(dst_bufs[r_idx]), pointer(host_stages[p_idx].arr), n; stream = s, async = true)
                end
                CUDA.record(p.host_buf_free_ev, s)
            end
        end
    end
    return (counts[1] + counts[2]) * sizeof(E)
end

# Helper to synchronize a 1D integer prefix scan on active stream using `cl.scan_ws`
function _gpu_inclusive_scan!(cl::CellListWorkspace, out::CuVector{Int32}, input::CuVector{Int32}, n::Int)
    n == 0 && return 0
    GPUCellGrid.scan_int32!(cl.scan_ws, out, input; inclusive = true)
    return Int(Array(view(out, n:n))[1])
end

#---------------------------------------------------------------
# Dual-GPU simulation coordinator
#---------------------------------------------------------------

mutable struct DualSimTelemetry
    rebalances::Int
    total_migrated::Int
    halo_exchanges::Int
    total_halo_bytes::Int
    total_migration_bytes::Int
    step_readbacks::Int
    graph_batches::Int
    direct_batches::Int
    graph_capture_failures::Int
    graph_capture_error::Union{Nothing, String}
    total_captured_graphs::Int
end

function _choose_initial_split(SimParticles, SimKernel, origin::SVector{D, Float64},
                               cfg::DualGPUConfig) where {D}
    n = length(SimParticles)
    n > 0 || throw(ArgumentError("DualGPU requires at least 1 particle"))
    fluid_idx = findall(==(Fluid), SimParticles.Type)
    ref_idx = isempty(fluid_idx) ? collect(1:n) : fluid_idx

    axis = if cfg.split_axis === :auto
        best_a = 1
        best_span = -1.0
        for d in 1:D
            lo = Inf; hi = -Inf
            @inbounds for i in ref_idx
                v = Float64(SimParticles.Position[i][d])
                lo = min(lo, v); hi = max(hi, v)
            end
            span = hi - lo
            if span > best_span
                best_span = span
                best_a = d
            end
        end
        best_a
    elseif cfg.split_axis === :x
        1
    elseif cfg.split_axis === :y
        2
    else
        D >= 3 || throw(ArgumentError("DualGPUConfig split_axis = :z requires a 3D simulation"))
        3
    end

    H = Float64(SimKernel.H)
    inv_H = 1.0 / H
    cut_dev = if cfg.cut !== nothing
        cfg.cut - origin[axis]
    else
        coords = Vector{Float64}(undef, length(ref_idx))
        @inbounds for (k, i) in enumerate(ref_idx)
            coords[k] = Float64(SimParticles.Position[i][axis]) - origin[axis]
        end
        sort!(coords)
        med = coords[cld(length(coords), 2)]
        c_med = Int(map_floor(med, inv_H))
        # Snap to the coarse H-cell face closest to the median.
        face_hi = (c_med + 0.5) * H
        face_lo = (c_med - 0.5) * H
        abs(med - face_lo) < abs(med - face_hi) ? face_lo : face_hi
    end
    return axis, cut_dev
end

function _maybe_rebalance_cut!(ranks::Tuple{DualRankState, DualRankState},
                               cut::Float64, axis::Int, H::Float64,
                               cfg::DualGPUConfig, telemetry::DualSimTelemetry)
    n1, n2 = ranks[1].n_owned, ranks[2].n_owned
    ntot = n1 + n2
    ntot == 0 && return cut
    # Use owned fluid counts when partitioned, otherwise total owned counts.
    f1 = ranks[1].cl.partitioned ? (length(ranks[1].interior_fluid_indices) + length(ranks[1].interface_fluid_indices)) : n1
    f2 = ranks[2].cl.partitioned ? (length(ranks[2].interior_fluid_indices) + length(ranks[2].interface_fluid_indices)) : n2
    ftot = f1 + f2
    w1, w2, wtot = ftot > 0 ? (f1, f2, ftot) : (n1, n2, ntot)
    imbalance = abs(w1 - w2) / max(1, wtot)
    imbalance <= cfg.rebalance_threshold && return cut

    # Build a compact 1D H-cell histogram along `axis` from both GPUs' local grid bounds.
    g1, g2 = ranks[1].cl.grid, ranks[2].cl.grid
    r_a = Int(axis_reach(g1, axis))
    lo_c = min(Int(g1.origin[axis]) ÷ max(1, r_a), Int(g2.origin[axis]) ÷ max(1, r_a)) - 2
    hi_c = max((Int(g1.origin[axis]) + Int(g1.dims[axis])) ÷ max(1, r_a),
               (Int(g2.origin[axis]) + Int(g2.dims[axis])) ÷ max(1, r_a)) + 2
    nbins = clamp(hi_c - lo_c + 1, 1, 4096)
    nbins <= 2 && return cut
    inv_H = 1.0 / H

    hists = ntuple(2) do r_idx
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                r.hist_dev = _ensure_cuvec!(r.hist_dev, nbins)
                hview = _subcu(r.hist_dev, nbins)
                fill!(hview, Int32(0))
                if r.n_owned > 0
                    @cuda threads=256 blocks=cld(r.n_owned, 256) dual_fluid_histogram_kernel!(
                        hview, r.gpu.Position, r.gpu.Type, r.owned_indices,
                        inv_H, Int32(lo_c), Int32(nbins), Int32(axis), Int32(r.n_owned))
                end
                Array(hview)
            end
        end
    end
    combined = hists[1] .+ hists[2]
    total_h = sum(combined)
    total_h == 0 && return cut
    half_target = total_h ÷ 2
    running = 0
    best_bin = 1
    best_err = total_h
    for b in 1:(nbins - 1)
        running += combined[b]
        err = abs(running - half_target)
        if err < best_err
            best_err = err
            best_bin = b
        end
    end
    cur_cell = Int(map_floor(cut - 0.5 * H, inv_H))
    target_cell = lo_c + best_bin - 1
    max_step = max(1, nbins ÷ 8)
    new_cell = clamp(target_cell, cur_cell - max_step, cur_cell + max_step)
    new_cut = (new_cell + 0.5) * H
    if abs(new_cut - cut) > 0.25 * H
        telemetry.rebalances += 1
        return new_cut
    end
    return cut
end

# Full migration + halo selection + local cell-list rebuild + interior/interface classification.
function _dual_rebuild_and_migrate!(ranks::Tuple{DualRankState{D, T, TP, I, G}, DualRankState{D, T, TP, I, G}},
                                    cut::Float64, axis::Int, SimKernel, SimConstants,
                                    boundary_mode, halo_skin::Float64,
                                    transfer_mode::Symbol, origin::SVector{D, Float64},
                                    alloc_opts::NamedTuple,
                                    telemetry::DualSimTelemetry;
                                    initial_owned::Union{Nothing, Tuple{Vector, Vector}} = nothing,
                                    threads_i::Int = 128, K_i::Int = 1, fuse_corrector::Bool = false) where {D, T, TP, I, G}
    use_mdbc = !(boundary_mode isa NoMDBC)
    cloned_boundary = boundary_mode isa ClonedPressureBoundary
    cut_tp = TP(cut)
    n_owned_new = (0, 0)

    if initial_owned !== nothing
        # Startup: upload pre-partitioned host owned records directly into `owned_stage`.
        n_owned_new = (length(initial_owned[1]), length(initial_owned[2]))
        for r_idx in 1:2
            r = ranks[r_idx]
            recs = initial_owned[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    r.owned_stage = _ensure_cuvec!(r.owned_stage, max(1, length(recs)))
                    if !isempty(recs)
                        copyto!(r.owned_stage, 1, recs, 1, length(recs))
                    end
                end
            end
        end
    else
        # Step M1: deterministically partition each rank's current owned particles into stay vs migrate.
        stay_mig = Vector{NTuple{2, Int}}(undef, 2)
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    if r.n_owned > 0
                        n_own = r.n_owned
                        r.stay_slots = _ensure_cuvec!(r.stay_slots, n_own)
                        r.mig_slots = _ensure_cuvec!(r.mig_slots, n_own)
                        f_stay = _subcu(r.backing.flags_owned, n_own)
                        f_mig = _subcu(r.backing.flags_int_f, n_own)
                        s_stay = _subcu(r.backing.flags_ifc_f, n_own)
                        s_mig = _subcu(r.backing.scan_tmp, n_own)
                        @cuda threads=256 blocks=cld(n_own, 256) dual_flag_migrate_kernel!(
                            f_stay, f_mig, r.gpu.Position, r.owned_indices,
                            cut_tp, Int32(axis), r_idx == 1, Int32(n_own))
                        ns = _gpu_inclusive_scan!(r.cl, s_stay, f_stay, n_own)
                        nm = _gpu_inclusive_scan!(r.cl, s_mig, f_mig, n_own)
                        @cuda threads=256 blocks=cld(n_own, 256) dual_scatter_migrate_kernel!(
                            r.stay_slots, r.mig_slots, f_stay, s_stay, f_mig, s_mig,
                            r.owned_indices, Int32(n_own))
                        stay_mig[r_idx] = (ns, nm)
                    else
                        stay_mig[r_idx] = (0, 0)
                    end
                end
            end
        end
        n_stay = (stay_mig[1][1], stay_mig[2][1])
        n_mig = (stay_mig[1][2], stay_mig[2][2])
        telemetry.total_migrated += n_mig[1] + n_mig[2]

        # Pack migrating particles and transfer across GPUs.
        for r_idx in 1:2
            r = ranks[r_idx]
            p_idx = 3 - r_idx
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    if n_mig[r_idx] > 0
                        r.mig_send_buf = _ensure_cuvec!(r.mig_send_buf, n_mig[r_idx])
                        @cuda threads=256 blocks=cld(n_mig[r_idx], 256) dual_pack_records_kernel!(
                            r.mig_send_buf, r.gpu.Position, r.gpu.Velocity, r.gpu.Density, accepted_vel_rho(r.gpu),
                            r.gpu.Acceleration, r.sup.dρdtI, r.gpu.ID, r.gpu.Type, r.gpu.GroupMarker,
                            r.gpu.GhostPoints, r.gpu.GhostNormals, r.gpu.BoundarySlot, r.sup.ShiftVelocity,
                            r.mig_slots, Int32(n_mig[r_idx]))
                    end
                    if n_mig[p_idx] > 0
                        r.mig_recv_buf = _ensure_cuvec!(r.mig_recv_buf, n_mig[p_idx])
                    end
                    CUDA.record(r.pack_ready_ev, r.compute_stream)
                end
            end
        end
        if n_mig[1] > 0 || n_mig[2] > 0
            telemetry.total_migration_bytes += _bidirectional_transfer!(
                ranks,
                (ranks[1].mig_send_buf, ranks[2].mig_send_buf),
                (ranks[1].mig_recv_buf, ranks[2].mig_recv_buf),
                (ranks[1].host_rec_stage, ranks[2].host_rec_stage),
                n_mig, transfer_mode; wait_pack_ready = true)
            for r_idx in 1:2
                r = ranks[r_idx]
                CUDA.device!(r.dev) do
                    CUDA.record(r.halo_ready_ev, r.copy_stream)
                    CUDA.wait(r.halo_ready_ev, r.compute_stream)
                end
            end
        end

        # Assemble `[stay; mig_recv]` into `owned_stage` on each GPU.
        n_owned_new = (n_stay[1] + n_mig[2], n_stay[2] + n_mig[1])
        for r_idx in 1:2
            r = ranks[r_idx]
            p_idx = 3 - r_idx
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    r.owned_stage = _ensure_cuvec!(r.owned_stage, max(1, n_owned_new[r_idx]))
                    if n_stay[r_idx] > 0
                        @cuda threads=256 blocks=cld(n_stay[r_idx], 256) dual_pack_records_kernel!(
                            r.owned_stage, r.gpu.Position, r.gpu.Velocity, r.gpu.Density, accepted_vel_rho(r.gpu),
                            r.gpu.Acceleration, r.sup.dρdtI, r.gpu.ID, r.gpu.Type, r.gpu.GroupMarker,
                            r.gpu.GhostPoints, r.gpu.GhostNormals, r.gpu.BoundarySlot, r.sup.ShiftVelocity,
                            r.stay_slots, Int32(n_stay[r_idx]))
                    end
                    if n_mig[p_idx] > 0
                        copyto!(r.owned_stage, n_stay[r_idx] + 1, r.mig_recv_buf, 1, n_mig[p_idx])
                    end
                end
            end
        end
    end

    # Step M2: if mDBC is active, compute how far owned wall ghost points reach past `cut`.
    ghost_ext = (0.0, 0.0)
    if use_mdbc
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    fill!(r.ghost_reach_bits, UInt32(0))
                    if n_owned_new[r_idx] > 0
                        @cuda threads=256 blocks=cld(n_owned_new[r_idx], 256) dual_ghost_reach_kernel!(
                            r.ghost_reach_bits, r.owned_stage, cut, Int32(axis), r_idx == 1, Int32(n_owned_new[r_idx]))
                    end
                end
            end
        end
        ext_vals = ntuple(2) do r_idx
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.synchronize(r.compute_stream)
                Float64(reinterpret(Float32, Array(r.ghost_reach_bits)[1]))
            end
        end
        ghost_ext = ext_vals
    end

    # Step M3: select halo particles from `owned_stage` and exchange across GPUs.
    H = Float64(SimKernel.H)
    eps_pad = 1e-4 * H
    # Rank 1 exports particles needed by Rank 2 (which uses Rank 2's ghost_ext[2]).
    reach_sent_by = (TP(H + halo_skin + ghost_ext[2] + eps_pad),
                     TP(H + halo_skin + ghost_ext[1] + eps_pad))
    n_halo_send_vec = Vector{Int}(undef, 2)
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                n_own = n_owned_new[r_idx]
                if n_own > 0
                    r.halo_send_buf = _ensure_cuvec!(r.halo_send_buf, n_own)
                    r.send_tags = _ensure_cuvec!(r.send_tags, n_own)
                    r.wall_flags = _ensure_cuvec!(r.wall_flags, n_own)
                    r.wall_scan = _ensure_cuvec!(r.wall_scan, n_own)
                    hf = _subcu(r.wall_flags, n_own)
                    hs = _subcu(r.wall_scan, n_own)
                    @cuda threads=256 blocks=cld(n_own, 256) dual_flag_halo_kernel!(
                        hf, r.owned_stage, cut_tp, reach_sent_by[r_idx], Int32(axis), r_idx == 1,
                        Int32(n_own))
                    n_hs = _gpu_inclusive_scan!(r.cl, hs, hf, n_own)
                    @cuda threads=256 blocks=cld(n_own, 256) dual_scatter_halo_kernel!(
                        r.halo_send_buf, r.send_tags, hf, hs, r.owned_stage, Int32(n_own))
                    n_halo_send_vec[r_idx] = n_hs
                else
                    n_halo_send_vec[r_idx] = 0
                end
                CUDA.record(r.pack_ready_ev, r.compute_stream)
            end
        end
    end
    n_halo_send = (n_halo_send_vec[1], n_halo_send_vec[2])
    n_halo_recv = (n_halo_send[2], n_halo_send[1])

    for r_idx in 1:2
        r = ranks[r_idx]
        if n_halo_recv[r_idx] > 0
            CUDA.device!(r.dev) do
                r.halo_recv_buf = _ensure_cuvec!(r.halo_recv_buf, n_halo_recv[r_idx])
            end
        end
    end
    if n_halo_send[1] > 0 || n_halo_send[2] > 0
        telemetry.total_halo_bytes += _bidirectional_transfer!(
            ranks,
            (ranks[1].halo_send_buf, ranks[2].halo_send_buf),
            (ranks[1].halo_recv_buf, ranks[2].halo_recv_buf),
            (ranks[1].host_rec_stage, ranks[2].host_rec_stage),
            n_halo_send, transfer_mode; wait_pack_ready = true)
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.record(r.halo_ready_ev, r.copy_stream)
                CUDA.record(r.unpack_done_ev, r.copy_stream)
                CUDA.wait(r.halo_ready_ev, r.compute_stream)
            end
        end
    end

    # Step M4: count owned & halo ghosts, resize/rewrap views, unpack records, and rebuild local cell list!
    for r_idx in 1:2
        r = ranks[r_idx]
        n_own = n_owned_new[r_idx]
        n_hal = n_halo_recv[r_idx]
        n_tot = n_own + n_hal
        r.n_owned = n_own
        r.n_halo = n_hal
        r.n_total = n_tot
        r.n_send = n_halo_send[r_idx]
        r.n_recv = n_hal
        r.peak_owned = max(r.peak_owned, n_own)
        r.peak_halo = max(r.peak_halo, n_hal)

        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                n_own_g = 0
                n_hal_w = 0
                if use_mdbc && n_tot > 0
                    fill!(r.small_counts, Int32(0))
                    @cuda threads=256 blocks=cld(n_tot, 256) dual_count_ghosts_kernel!(
                        r.small_counts, r.owned_stage, Int32(n_own),
                        r.halo_recv_buf, Int32(n_hal), true)
                    CUDA.synchronize(r.compute_stream)
                    gc = Array(r.small_counts)
                    n_own_g = Int(gc[1])
                    n_hal_w = Int(gc[2])
                end
                r.n_owned_ghosts = n_own_g
                r.n_halo_walls = n_hal_w
                n_tot_g = n_own_g + n_hal_w

                _ensure_rank_capacity!(r, n_tot, n_tot_g; alloc_opts...)
                _wrap_rank_views!(r, n_tot, n_tot_g, origin;
                    pack_pos4 = alloc_opts.pack_pos4, pack_vr = alloc_opts.pack_vr,
                    pack_vrp = alloc_opts.pack_vrp, use_mdbc = alloc_opts.use_mdbc,
                    cloned_boundary = alloc_opts.cloned_boundary, no_penetration = alloc_opts.no_penetration,
                    free_slip_contact = alloc_opts.free_slip_contact,
                    store_kernel = alloc_opts.store_kernel, need_grad_c = alloc_opts.need_grad_c,
                    need_div_r = alloc_opts.need_div_r, cache_fields = alloc_opts.cache_fields,
                    consistent_shift = alloc_opts.consistent_shift, antuono = alloc_opts.antuono,
                    deterministic = alloc_opts.deterministic)

                slot_tag = _subcu(r.backing.slot_tag, n_tot)
                if n_tot > 0
                    fill!(r.small_counts, Int32(0))
                    @cuda threads=256 blocks=cld(n_tot, 256) dual_unpack_records_to_gpu_kernel!(
                        r.gpu.Position, r.gpu.Velocity, r.gpu.Density, accepted_vel_rho(r.gpu),
                        r.gpu.Acceleration, r.sup.dρdtI, r.gpu.ID, r.gpu.Type, r.gpu.GroupMarker,
                        r.gpu.GhostPoints, r.gpu.GhostNormals, r.gpu.BoundarySlot, r.sup.ShiftVelocity,
                        slot_tag, r.small_counts,
                        r.owned_stage, r.send_tags, Int32(n_own),
                        r.halo_recv_buf, Int32(n_hal), Int32(n_own_g),
                        SimConstants, use_mdbc)

                    # Reorder ALL owned + halo particles into local cell-sorted (and fluid|wall partitioned) order!
                    # Preserve carried acceleration (needed for SingleNeighbor & output downloads).
                    rebuild_cell_list!(r.gpu, r.cl, SimKernel.H⁻¹;
                        prepared = false, support = r.sup, constants = SimConstants,
                        boundary_mode, discard_acceleration = false,
                        preserve_pressure = false, kernel = SimKernel)
                    # Also reorder dρdtI using `r.cl.Perm` so SingleNeighbor carried density rate stays aligned!
                    r.out_scalar = _ensure_cuvec!(r.out_scalar, n_tot)
                    dtmp = _subcu(r.out_scalar, n_tot)
                    @cuda threads=256 blocks=cld(n_tot, 256) gather_kernel!(
                        r.cl.Perm, (r.sup.dρdtI,), (dtmp,), Int32(n_tot))
                    copyto!(r.sup.dρdtI, 1, dtmp, 1, n_tot)

                    # Re-sync `boundary_data.slots` to point at the post-swap `r.gpu.BoundarySlot`!
                    if cloned_boundary && r.sup.boundary_data !== nothing
                        s0 = r.sup
                        r.sup = _make_support_arrays(Val(D), T, TP,
                            s0.dρdtI, s0.Velocityₙ⁺, s0.Positionₙ⁺, s0.Pos4ₙ⁺, s0.ρₙ⁺,
                            s0.InvDensity, s0.Pressure, s0.InvDensityₙ⁺, s0.Pressureₙ⁺,
                            s0.∇Cᵢ, s0.∇◌rᵢ, s0.ShiftVelocity, s0.ShiftVelocityₙ⁺, s0.DensityGradient,
                            s0.PosCells, s0.PosCellsₙ⁺, s0.VelRhoₙ⁺,
                            merge(s0.boundary_data, (; slots = r.gpu.BoundarySlot)), s0.PairSignal)
                    end

                    # Recover post-sort `send_indices`, `recv_indices`, `is_owned_sorted`, and halo cell bound.
                    r.send_indices = _ensure_cuvec!(r.send_indices, max(1, r.n_send))
                    r.recv_indices = _ensure_cuvec!(r.recv_indices, max(1, r.n_recv))
                    r.send_state_buf = _ensure_cuvec!(r.send_state_buf, max(1, r.n_send))
                    r.recv_state_buf = _ensure_cuvec!(r.recv_state_buf, max(1, r.n_recv))
                    if alloc_opts.consistent_shift || alloc_opts.antuono
                        r.send_vec_buf = _ensure_cuvec!(r.send_vec_buf, max(1, r.n_send))
                        r.recv_vec_buf = _ensure_cuvec!(r.recv_vec_buf, max(1, r.n_recv))
                    end
                    is_owned_sorted = _subcu(r.backing.is_owned_sorted, n_tot)
                    fill!(r.halo_cell_ext, r_idx == 1 ? typemax(Int32) : typemin(Int32))
                    @cuda threads=256 blocks=cld(n_tot, 256) dual_post_sort_tags_kernel!(
                        r.send_indices, r.recv_indices, is_owned_sorted, r.halo_cell_ext,
                        slot_tag, r.cl.Perm, r.gpu.CellID, kernel_grid(r.cl),
                        Int32(axis), r_idx == 1, Int32(n_tot))

                    # Classify sorted particles into owned / interior / interface lists preserving cell order!
                    f_own = _subcu(r.backing.flags_owned, n_tot)
                    f_if = _subcu(r.backing.flags_int_f, n_tot)
                    f_cf = _subcu(r.backing.flags_ifc_f, n_tot)
                    f_iw = _subcu(r.backing.flags_int_w, n_tot)
                    f_cw = _subcu(r.backing.flags_ifc_w, n_tot)
                    scan = _subcu(r.backing.scan_tmp, n_tot)
                    @cuda threads=256 blocks=cld(n_tot, 256) dual_classify_sorted_kernel!(
                        f_own, f_if, f_cf, f_iw, f_cw,
                        is_owned_sorted, r.gpu.Type, r.gpu.CellID, kernel_grid(r.cl),
                        r.halo_cell_ext, Int32(axis), r_idx == 1, r.cl.partitioned,
                        n_hal > 0, Int32(n_tot))

                    function _compact_flags(flags, dst_back)
                        cnt = _gpu_inclusive_scan!(r.cl, scan, flags, n_tot)
                        out = _subcu(dst_back, cnt)
                        if cnt > 0
                            @cuda threads=256 blocks=cld(n_tot, 256) dual_scatter_flagged_kernel!(
                                out, flags, scan, Int32(n_tot))
                        end
                        return out
                    end
                    r.owned_indices = _compact_flags(f_own, r.backing.owned_idx_back)
                    r.interior_fluid_indices = _compact_flags(f_if, r.backing.int_f_idx_back)
                    r.interface_fluid_indices = _compact_flags(f_cf, r.backing.ifc_f_idx_back)
                    r.interior_wall_indices = _compact_flags(f_iw, r.backing.int_w_idx_back)
                    r.interface_wall_indices = _compact_flags(f_cw, r.backing.ifc_w_idx_back)

                    # Deterministic 1-to-1 wall subsets of `send_indices` / `recv_indices` for mDBC wall exchange!
                    if use_mdbc
                        if r.n_send > 0
                            r.wall_flags = _ensure_cuvec!(r.wall_flags, r.n_send)
                            r.wall_scan = _ensure_cuvec!(r.wall_scan, r.n_send)
                            wf = _subcu(r.wall_flags, r.n_send)
                            ws = _subcu(r.wall_scan, r.n_send)
                            @cuda threads=256 blocks=cld(r.n_send, 256) dual_flag_wall_slots_kernel!(
                                wf, r.gpu.Type, r.send_indices, Int32(r.n_send))
                            nw = _gpu_inclusive_scan!(r.cl, ws, wf, r.n_send)
                            r.n_send_walls = nw
                            r.send_wall_indices = _ensure_cuvec!(r.send_wall_indices, max(1, nw))
                            if nw > 0
                                @cuda threads=256 blocks=cld(r.n_send, 256) dual_scatter_wall_slots_kernel!(
                                    r.send_wall_indices, wf, ws, r.send_indices, Int32(r.n_send))
                                if cloned_boundary
                                    r.send_bstate_buf = _ensure_cuvec!(r.send_bstate_buf, nw)
                                else
                                    r.send_wall_rho = _ensure_cuvec!(r.send_wall_rho, nw)
                                end
                            end
                        else
                            r.n_send_walls = 0
                        end
                        if r.n_recv > 0
                            r.wall_flags = _ensure_cuvec!(r.wall_flags, r.n_recv)
                            r.wall_scan = _ensure_cuvec!(r.wall_scan, r.n_recv)
                            wf = _subcu(r.wall_flags, r.n_recv)
                            ws = _subcu(r.wall_scan, r.n_recv)
                            @cuda threads=256 blocks=cld(r.n_recv, 256) dual_flag_wall_slots_kernel!(
                                wf, r.gpu.Type, r.recv_indices, Int32(r.n_recv))
                            nw = _gpu_inclusive_scan!(r.cl, ws, wf, r.n_recv)
                            r.n_recv_walls = nw
                            r.recv_wall_indices = _ensure_cuvec!(r.recv_wall_indices, max(1, nw))
                            if nw > 0
                                @cuda threads=256 blocks=cld(r.n_recv, 256) dual_scatter_wall_slots_kernel!(
                                    r.recv_wall_indices, wf, ws, r.recv_indices, Int32(r.n_recv))
                                if cloned_boundary
                                    r.recv_bstate_buf = _ensure_cuvec!(r.recv_bstate_buf, nw)
                                else
                                    r.recv_wall_rho = _ensure_cuvec!(r.recv_wall_rho, nw)
                                end
                            end
                        else
                            r.n_recv_walls = 0
                        end
                    end

                    # Refresh cached InvDensity / Pressure after rebuild when GPUCacheInteractionFields = true.
                    if alloc_opts.cache_fields
                        launch_prepare_interactions!(r.gpu.Position, HostStep(zero(T), 0.0);
                            inverse_density = r.sup.InvDensity, pressure = r.sup.Pressure,
                            Density = r.gpu.Density, SimConstants, ParticleType = r.gpu.Type, boundary_mode)
                    end
                    # Zero wall outputs for ClonedPressureBoundary when wall targets are skipped.
                    if cloned_boundary && r.cl.partitioned && 0 <= r.cl.n_fluid < n_tot
                        wrange = (r.cl.n_fluid + 1):n_tot
                        fill!(view(r.gpu.Acceleration, wrange), zero(SVector{D, T}))
                        fill!(view(r.sup.dρdtI, wrange), zero(T))
                    end
                else
                    r.owned_indices = CuVector{Int32}(undef, 0)
                    r.interior_fluid_indices = CuVector{Int32}(undef, 0)
                    r.interface_fluid_indices = CuVector{Int32}(undef, 0)
                    r.interior_wall_indices = CuVector{Int32}(undef, 0)
                    r.interface_wall_indices = CuVector{Int32}(undef, 0)
                    r.n_send_walls = 0
                    r.n_recv_walls = 0
                end
            end
        end
    end

    # Synchronize both devices after rebuild, invalidate old graphs, and pre-size
    # fused-corrector partials & portable pinned host buffers so pointers remain
    # completely fixed across captured CUDA graph replays until the next rebuild.
    for r_idx in 1:2
        r = ranks[r_idx]
        r.graphs = nothing
        CUDA.device!(r.dev) do
            CUDA.synchronize(r.compute_stream)
            CUDA.synchronize(r.copy_stream)
            if r.cl.partitioned
                b_if = isempty(r.interior_fluid_indices) ? 0 : cld(length(r.interior_fluid_indices) * K_i, threads_i)
                b_iw = isempty(r.interior_wall_indices) ? 0 : cld(length(r.interior_wall_indices) * K_i, threads_i)
                b_cf = isempty(r.interface_fluid_indices) ? 0 : cld(length(r.interface_fluid_indices) * K_i, threads_i)
                b_cw = isempty(r.interface_wall_indices) ? 0 : cld(length(r.interface_wall_indices) * K_i, threads_i)
                r.n_int_corr_blocks = b_if + b_iw
                r.n_ifc_corr_blocks = b_cf + b_cw
            else
                r.n_int_corr_blocks = isempty(r.interior_fluid_indices) ? 0 : cld(length(r.interior_fluid_indices) * K_i, threads_i)
                r.n_ifc_corr_blocks = isempty(r.interface_fluid_indices) ? 0 : cld(length(r.interface_fluid_indices) * K_i, threads_i)
            end
            if fuse_corrector
                total_cb = max(1, r.n_int_corr_blocks + r.n_ifc_corr_blocks)
                r.fused_partials = _ensure_cuvec!(r.fused_partials, total_cb)
                fill!(view(r.fused_partials, 1:total_cb), zero(SVector{4, T}))
            end
        end
        if transfer_mode === :host_staged
            r.n_send > 0 && ensure_capacity!(r.host_state_stage, r.n_send)
            if use_mdbc && r.n_send_walls > 0
                if cloned_boundary
                    ensure_capacity!(r.host_bstate_stage, r.n_send_walls)
                else
                    ensure_capacity!(r.host_wall_rho_stage, r.n_send_walls)
                end
            end
            if (alloc_opts.consistent_shift || alloc_opts.antuono) && r.n_send > 0
                ensure_capacity!(r.host_vec_stage, r.n_send)
            end
        end
    end
    return nothing
end

#---------------------------------------------------------------
# Per-stage halo exchange & overlapped interaction execution
#---------------------------------------------------------------

function _dual_predictor_output(r::DualRankState, SimKernel, boundary_mode, FlagShift, use_cell_overflow::Bool)
    position, velocity = predictor_arrays(r.sup, r.gpu)
    density = predictor_density(r.sup, r.gpu)
    use_vr = has_canonical_vel_rho(r.gpu)
    return (; position, velocity, density,
        source_position = r.gpu.Position, source_velocity = r.gpu.Velocity, source_density = r.gpu.Density,
        source_vel_rho = use_vr ? accepted_vel_rho(r.gpu) : nothing,
        types = r.gpu.Type, pos_cells = r.sup.PosCellsₙ⁺, cell_ids = r.gpu.CellID,
        grid = kernel_grid(r.cl), H = SimKernel.H,
        inverse_density = r.sup.InvDensityₙ⁺, pressure = r.sup.Pressureₙ⁺,
        vel_rho = use_vr ? predictor_vel_rho(r.sup, r.gpu) : nothing,
        cell_overflow = use_cell_overflow ? r.cl.cell_overflow : nothing,
        boundary_mode,
        reuse_predictors = Val(false),
        store_acc = Val(false),
        shift_velocity = r.sup.ShiftVelocity,
        shift_velocity_out = r.sup.ShiftVelocityₙ⁺,
        flag_shift = FlagShift,
        h = SimKernel.h)
end

function _dual_corrector_output(r::DualRankState, boundary_mode, FlagShift, SingleNeighbor::Bool,
                                use_cell_overflow::Bool, cache_final::Bool, partials_slice)
    position_half, velocity_half = predictor_arrays(r.sup, r.gpu)
    density_half = predictor_density(r.sup, r.gpu)
    use_vr = has_canonical_vel_rho(r.gpu)
    has_moving = r.motion.active
    return (; position = r.gpu.Position, velocity = r.gpu.Velocity, density = r.gpu.Density,
        position_half, velocity_half, density_half,
        vel_rho = use_vr ? accepted_vel_rho(r.gpu) : nothing,
        vel_rho_half = use_vr ? predictor_vel_rho(r.sup, r.gpu) : nothing,
        types = r.gpu.Type, pos_cells = r.sup.PosCells, cell_ids = r.gpu.CellID, grid = kernel_grid(r.cl),
        inverse_density = r.sup.InvDensityₙ⁺,
        next_inverse_density = cache_final ? r.sup.InvDensity : nothing,
        next_pressure = cache_final ? r.sup.Pressure : nothing,
        cell_overflow = use_cell_overflow ? r.cl.cell_overflow : nothing,
        partials = partials_slice,
        boundary_mode,
        damping = r.damping,
        has_floating = Val(false),
        has_moving = Val(has_moving),
        ghost_points = has_moving ? r.gpu.GhostPoints : nothing,
        ghost_normals = has_moving ? r.gpu.GhostNormals : nothing,
        boundary_slots = has_moving ? r.gpu.BoundarySlot : nothing,
        store_rate = Val(SingleNeighbor),
        zero_wall_partials = Val(true),
        shift_velocity = r.sup.ShiftVelocityₙ⁺ !== nothing ? r.sup.ShiftVelocityₙ⁺ : r.sup.ShiftVelocity,
        shift_velocity_out = r.sup.ShiftVelocity,
        flag_shift = FlagShift)
end

function _enqueue_halo_state_exchange!(ranks::Tuple{DualRankState, DualRankState},
                                       half::Bool, SimKernel, SimConstants, boundary_mode,
                                       transfer_mode::Symbol, telemetry::DualSimTelemetry;
                                       use_cell_overflow::Bool = false,
                                       steps = (nothing, nothing),
                                       record_telemetry::Bool = true)
    counts = (ranks[1].n_send, ranks[2].n_send)
    (counts[1] == 0 && counts[2] == 0) && return nothing

    # Record pack_ready on compute_stream and pack on copy_stream for each rank.
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.record(r.pack_ready_ev, r.compute_stream)
            CUDA.stream!(r.copy_stream) do
                CUDA.wait(r.pack_ready_ev, r.copy_stream)
                if r.n_send > 0
                    pos, vel, rho, vr = if half
                        ph, vh = predictor_arrays(r.sup, r.gpu)
                        (ph, vh, predictor_density(r.sup, r.gpu), predictor_vel_rho(r.sup, r.gpu))
                    else
                        (r.gpu.Position, r.gpu.Velocity, r.gpu.Density, accepted_vel_rho(r.gpu))
                    end
                    @cuda threads=256 blocks=cld(r.n_send, 256) dual_pack_halo_state_kernel!(
                        r.send_state_buf, pos, vel, rho, vr, r.send_indices, Int32(r.n_send), steps[r_idx])
                end
            end
        end
    end

    bytes = _bidirectional_transfer!(
        ranks,
        (ranks[1].send_state_buf, ranks[2].send_state_buf),
        (ranks[1].recv_state_buf, ranks[2].recv_state_buf),
        (ranks[1].host_state_stage, ranks[2].host_state_stage),
        counts, transfer_mode; wait_pack_ready = false)
    if record_telemetry
        telemetry.halo_exchanges += 1
        telemetry.total_halo_bytes += bytes
    end

    ov_slot = Int32(half ? 2 : 1)
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.copy_stream) do
                if r.n_recv > 0
                    pos, vel, rho, vr, pc, inv_d, p_c = if half
                        ph, vh = predictor_arrays(r.sup, r.gpu)
                        (ph, vh, predictor_density(r.sup, r.gpu), predictor_vel_rho(r.sup, r.gpu),
                         r.sup.PosCellsₙ⁺, r.sup.InvDensityₙ⁺, r.sup.Pressureₙ⁺)
                    else
                        (r.gpu.Position, r.gpu.Velocity, r.gpu.Density, accepted_vel_rho(r.gpu),
                         r.sup.PosCells, r.sup.InvDensity, r.sup.Pressure)
                    end
                    @cuda threads=256 blocks=cld(r.n_recv, 256) dual_unpack_halo_state_kernel!(
                        pos, vel, rho, vr, pc, inv_d, p_c,
                        r.gpu.Type, r.gpu.CellID, kernel_grid(r.cl), SimKernel.H,
                        use_cell_overflow ? r.cl.cell_overflow : nothing, ov_slot,
                        SimConstants, boundary_mode,
                        r.recv_state_buf, r.recv_indices, Int32(r.n_recv), steps[r_idx])
                end
                CUDA.record(r.halo_ready_ev, r.copy_stream)
                CUDA.record(r.unpack_done_ev, r.copy_stream)
            end
        end
    end
    return nothing
end

function _exchange_halo_vector!(ranks::Tuple{DualRankState, DualRankState},
                                get_vec, transfer_mode::Symbol, telemetry::DualSimTelemetry;
                                steps = (nothing, nothing), record_telemetry::Bool = true)
    counts = (ranks[1].n_send, ranks[2].n_send)
    (counts[1] == 0 && counts[2] == 0) && return nothing
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.record(r.pack_ready_ev, r.compute_stream)
            CUDA.stream!(r.copy_stream) do
                CUDA.wait(r.pack_ready_ev, r.copy_stream)
                if r.n_send > 0
                    @cuda threads=256 blocks=cld(r.n_send, 256) dual_pack_vec_kernel!(
                        r.send_vec_buf, get_vec(r), r.send_indices, Int32(r.n_send), steps[r_idx])
                end
            end
        end
    end
    bytes = _bidirectional_transfer!(
        ranks,
        (ranks[1].send_vec_buf, ranks[2].send_vec_buf),
        (ranks[1].recv_vec_buf, ranks[2].recv_vec_buf),
        (ranks[1].host_vec_stage, ranks[2].host_vec_stage),
        counts, transfer_mode; wait_pack_ready = false)
    record_telemetry && (telemetry.total_halo_bytes += bytes)
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.copy_stream) do
                if r.n_recv > 0
                    @cuda threads=256 blocks=cld(r.n_recv, 256) dual_unpack_vec_kernel!(
                        get_vec(r), r.recv_vec_buf, r.recv_indices, Int32(r.n_recv), steps[r_idx])
                end
                CUDA.record(r.halo_ready_ev, r.copy_stream)
                CUDA.record(r.unpack_done_ev, r.copy_stream)
            end
            CUDA.wait(r.halo_ready_ev, r.compute_stream)
        end
    end
    return nothing
end

function _run_dual_mdbc!(ranks::Tuple{DualRankState, DualRankState},
                         steps, half::Bool, SimKernel, SimConstants,
                         boundary_mode, mdbc_threads::Int, mdbc_lanes::Val,
                         use_cell_overflow::Bool, sph_clip::Val,
                         transfer_mode::Symbol, telemetry::DualSimTelemetry;
                         record_telemetry::Bool = true)
    step_pair = steps isa Tuple ? steps : (steps, steps)
    cloned = boundary_mode isa ClonedPressureBoundary
    # Run mDBC strictly on owned ghost owners (`1:n_owned_ghosts`) on each GPU.
    for r_idx in 1:2
        r = ranks[r_idx]
        r.n_owned_ghosts == 0 && continue
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                pos, vel, rho, vr, pc, inv_d, p_c = if half
                    ph, vh = predictor_arrays(r.sup, r.gpu)
                    (ph, vh, predictor_density(r.sup, r.gpu), predictor_vel_rho(r.sup, r.gpu),
                     r.sup.PosCellsₙ⁺, r.sup.InvDensityₙ⁺, r.sup.Pressureₙ⁺)
                else
                    (r.gpu.Position, r.gpu.Velocity, r.gpu.Density, accepted_vel_rho(r.gpu),
                     r.sup.PosCells, r.sup.InvDensity, r.sup.Pressure)
                end
                owned_gidx = _subcu(r.gpu.GhostIndex, r.n_owned_ghosts)
                cell_ov = use_cell_overflow ? r.cl.cell_overflow : nothing
                if cloned
                    launch_updated_mdbc!(rho, pos, vel, r.gpu.GhostPoints, r.gpu.GhostNormals,
                        owned_gidx, r.gpu.Type, r.cl.CellStart, kernel_grid(r.cl), step_pair[r_idx],
                        SimKernel, SimConstants, r.sup.boundary_data;
                        threads = mdbc_threads, lanes = mdbc_lanes, pos_cells = pc,
                        motion = r.motion, groups = r.gpu.GroupMarker,
                        compact_ghosts = Val(r.gpu.BoundarySlot !== nothing),
                        inverse_density = inv_d, pressure = p_c,
                        mirror_viscosity = mirror_wall_viscosity(boundary_mode),
                        free_slip = free_slip_wall_viscosity(boundary_mode),
                        normal_impedance = normal_wall_impedance(boundary_mode),
                        fluid_only = Val(r.cl.partitioned), vel_rho = vr,
                        cell_overflow = cell_ov, spherical_row_clip = sph_clip)
                else
                    launch_mdbc!(rho, pos, r.gpu.GhostPoints, owned_gidx, r.gpu.Type,
                        r.cl.CellStart, kernel_grid(r.cl), step_pair[r_idx], SimKernel, SimConstants;
                        threads = mdbc_threads, lanes = mdbc_lanes, pos_cells = pc,
                        ghost_normals = r.gpu.GhostNormals,
                        compact_ghosts = Val(r.gpu.BoundarySlot !== nothing),
                        inverse_density = inv_d, pressure = p_c,
                        fluid_only = Val(r.cl.partitioned), vel_rho = vr, Velocity = vel,
                        cell_overflow = cell_ov, spherical_row_clip = sph_clip)
                end
            end
        end
    end

    # Exchange corrected halo wall state across the split!
    wcounts = (ranks[1].n_send_walls, ranks[2].n_send_walls)
    (wcounts[1] == 0 && wcounts[2] == 0) && return nothing

    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.record(r.pack_ready_ev, r.compute_stream)
            CUDA.stream!(r.copy_stream) do
                CUDA.wait(r.pack_ready_ev, r.copy_stream)
                if r.n_send_walls > 0
                    rho = half ? predictor_density(r.sup, r.gpu) : r.gpu.Density
                    vr = half ? predictor_vel_rho(r.sup, r.gpu) : accepted_vel_rho(r.gpu)
                    if cloned
                        @cuda threads=256 blocks=cld(r.n_send_walls, 256) dual_pack_boundary_state_kernel!(
                            r.send_bstate_buf, rho, vr, r.gpu.BoundarySlot, r.sup.boundary_data,
                            r.send_wall_indices, Int32(r.n_send_walls), step_pair[r_idx])
                    else
                        @cuda threads=256 blocks=cld(r.n_send_walls, 256) dual_pack_wall_rho_kernel!(
                            r.send_wall_rho, rho, vr, r.send_wall_indices, Int32(r.n_send_walls), step_pair[r_idx])
                    end
                end
            end
        end
    end

    wbytes = if cloned
        _bidirectional_transfer!(
            ranks,
            (ranks[1].send_bstate_buf, ranks[2].send_bstate_buf),
            (ranks[1].recv_bstate_buf, ranks[2].recv_bstate_buf),
            (ranks[1].host_bstate_stage, ranks[2].host_bstate_stage),
            wcounts, transfer_mode; wait_pack_ready = false)
    else
        _bidirectional_transfer!(
            ranks,
            (ranks[1].send_wall_rho, ranks[2].send_wall_rho),
            (ranks[1].recv_wall_rho, ranks[2].recv_wall_rho),
            (ranks[1].host_wall_rho_stage, ranks[2].host_wall_rho_stage),
            wcounts, transfer_mode; wait_pack_ready = false)
    end
    record_telemetry && (telemetry.total_halo_bytes += wbytes)

    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.copy_stream) do
                if r.n_recv_walls > 0
                    vel, rho, vr, inv_d, p_c = if half
                        _, vh = predictor_arrays(r.sup, r.gpu)
                        (vh, predictor_density(r.sup, r.gpu), predictor_vel_rho(r.sup, r.gpu),
                         r.sup.InvDensityₙ⁺, r.sup.Pressureₙ⁺)
                    else
                        (r.gpu.Velocity, r.gpu.Density, accepted_vel_rho(r.gpu),
                         r.sup.InvDensity, r.sup.Pressure)
                    end
                    if cloned
                        @cuda threads=256 blocks=cld(r.n_recv_walls, 256) dual_unpack_boundary_state_kernel!(
                            rho, vel, vr, inv_d, p_c, r.gpu.Type, r.gpu.BoundarySlot, r.sup.boundary_data,
                            SimConstants, boundary_mode, r.recv_bstate_buf, r.recv_wall_indices, Int32(r.n_recv_walls), step_pair[r_idx])
                    else
                        @cuda threads=256 blocks=cld(r.n_recv_walls, 256) dual_unpack_wall_rho_kernel!(
                            rho, vel, vr, inv_d, p_c, r.gpu.Type, SimConstants, boundary_mode,
                            r.recv_wall_rho, r.recv_wall_indices, Int32(r.n_recv_walls), step_pair[r_idx])
                    end
                end
                CUDA.record(r.halo_ready_ev, r.copy_stream)
                CUDA.record(r.unpack_done_ev, r.copy_stream)
            end
            CUDA.wait(r.halo_ready_ev, r.compute_stream)
        end
    end
    return nothing
end

function _launch_rank_interaction_subset!(r::DualRankState,
                                          fluid_targets::CuVector{Int32},
                                          wall_targets::CuVector{Int32},
                                          half::Bool, step,
                                          SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                          FlagKernel::Val, FlagShift::Val, boundary_mode,
                                          opts::NamedTuple;
                                          include_gravity::Val = Val(false),
                                          collect_pair_signal::Bool = true,
                                          pair_signal_precleared::Bool = true,
                                          predictor_output = nothing,
                                          corrector_output = nothing)
    isempty(fluid_targets) && isempty(wall_targets) && return nothing
    pos, vel, rho, vr, pc, inv_d, p_c, sv = if half
        ph, vh = predictor_arrays(r.sup, r.gpu)
        sv_use = r.sup.ShiftVelocityₙ⁺ !== nothing ? r.sup.ShiftVelocityₙ⁺ : r.sup.ShiftVelocity
        (ph, vh, predictor_density(r.sup, r.gpu), predictor_vel_rho(r.sup, r.gpu),
         r.sup.PosCellsₙ⁺, r.sup.InvDensityₙ⁺, r.sup.Pressureₙ⁺, sv_use)
    else
        (r.gpu.Position, r.gpu.Velocity, r.gpu.Density, accepted_vel_rho(r.gpu),
         r.sup.PosCells, r.sup.InvDensity, r.sup.Pressure, r.sup.ShiftVelocity)
    end
    cell_ov = opts.use_cell_overflow ? r.cl.cell_overflow : nothing
    ps = (collect_pair_signal && corrector_output === nothing) ? r.pair_signal : nothing

    if r.cl.partitioned
        launch_interactions!(r.sup.dρdtI, r.gpu.Acceleration, r.gpu.Kernel, r.gpu.KernelGradient,
            r.sup.∇Cᵢ, r.sup.∇◌rᵢ, pos, rho, vel, r.gpu.Type, r.cl.CellStart, r.gpu.CellID,
            kernel_grid(r.cl), step, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
            FlagKernel, FlagShift;
            threads = opts.threads, lanes = opts.lanes, boundary_forces = opts.bforces,
            pos_cells = pc, boundary_data = r.sup.boundary_data,
            radial = opts.radial, scalar_sps = opts.scalar_sps, preload_types = opts.preload_types,
            inverse_density = inv_d, pressure = p_c,
            frozen_particles = Val(false), include_gravity,
            always_inline = opts.always_inline, fastmath = opts.fastmath,
            target_indices = isempty(fluid_targets) ? nothing : fluid_targets,
            target_count = length(fluid_targets),
            wall_target_indices = isempty(wall_targets) ? nothing : wall_targets,
            inplace_targets = Val(true),
            predictor_output, corrector_output,
            pair_signal = ps, pair_signal_precleared,
            short_row_bit_walk = opts.short_row_bit_walk,
            boundary_mode, wall_cell_start = wall_cell_start(r.cl),
            wall_row_mask = wall_row_mask(r.cl), n_fluid_dev = r.cl.n_fluid_dev,
            stationary_walls = Val(opts.stationary_walls),
            vel_rho = vr, cell_overflow = cell_ov, spherical_row_clip = opts.sph_clip,
            tensile_instability_control = opts.tic, shift_velocity = sv,
            density_gradient = r.sup.DensityGradient)
    else
        # Unpartitioned: `fluid_targets` holds ALL targets (fluid + wall).
        launch_interactions!(r.sup.dρdtI, r.gpu.Acceleration, r.gpu.Kernel, r.gpu.KernelGradient,
            r.sup.∇Cᵢ, r.sup.∇◌rᵢ, pos, rho, vel, r.gpu.Type, r.cl.CellStart, r.gpu.CellID,
            kernel_grid(r.cl), step, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
            FlagKernel, FlagShift;
            threads = opts.threads, lanes = opts.lanes, boundary_forces = opts.bforces,
            pos_cells = pc, boundary_data = r.sup.boundary_data,
            radial = opts.radial, scalar_sps = opts.scalar_sps, preload_types = opts.preload_types,
            inverse_density = inv_d, pressure = p_c,
            frozen_particles = Val(false), include_gravity,
            always_inline = opts.always_inline, fastmath = opts.fastmath,
            target_indices = fluid_targets, target_count = length(fluid_targets),
            inplace_targets = Val(true),
            predictor_output, corrector_output,
            pair_signal = ps, pair_signal_precleared,
            short_row_bit_walk = opts.short_row_bit_walk,
            boundary_mode,
            vel_rho = vr, cell_overflow = cell_ov, spherical_row_clip = opts.sph_clip,
            tensile_instability_control = opts.tic, shift_velocity = sv,
            density_gradient = r.sup.DensityGradient)
    end
    return nothing
end

# Execute one complete force evaluation stage (accepted or predictor) across both GPUs,
# supporting both fused predictor/corrector outputs and compute-communication overlap.
function _dual_evaluate_forces!(ranks::Tuple{DualRankState, DualRankState},
                                half::Bool, steps,
                                SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                FlagKernel::Val, FlagShift::Val, boundary_mode,
                                opts::NamedTuple, transfer_mode::Symbol,
                                telemetry::DualSimTelemetry;
                                exchange_state::Bool = true,
                                run_mdbc::Bool = false,
                                include_gravity::Val = Val(false),
                                collect_pair_signal::Bool = true,
                                fuse_predictor::Bool = false,
                                fuse_corrector::Bool = false,
                                SingleNeighbor::Bool = false,
                                cache_final::Bool = false,
                                record_telemetry::Bool = true)
    step_pair = steps isa Tuple ? steps : (steps, steps)
    use_antuono = SimDensityDiffusion isa AntuonoDensityDiffusion
    use_consistent = is_consistent_shifting(FlagShift)
    flag_shift = (!half && is_planar_shifting(FlagShift)) ? Val(false) : FlagShift
    overlap = opts.overlap_communication && !run_mdbc && !use_antuono && !use_consistent

    # Reset per-rank atomic pair_signal before launching interior + interface subsets (unfused corrector).
    if collect_pair_signal && !fuse_corrector
        for r_idx in 1:2
            r = ranks[r_idx]
            r.pair_signal === nothing && continue
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    reset_pair_signal!(r.pair_signal, step_pair[r_idx])
                end
            end
        end
    end

    if exchange_state
        _enqueue_halo_state_exchange!(ranks, half, SimKernel, SimConstants, boundary_mode,
            transfer_mode, telemetry; use_cell_overflow = opts.use_cell_overflow,
            steps = step_pair, record_telemetry)
    end

    function _pred_out(r)
        fuse_predictor ? _dual_predictor_output(r, SimKernel, boundary_mode, flag_shift, opts.use_cell_overflow) : nothing
    end
    function _corr_out_int(r)
        fuse_corrector && r.n_int_corr_blocks > 0 ?
            _dual_corrector_output(r, boundary_mode, flag_shift, SingleNeighbor, opts.use_cell_overflow, cache_final,
                _subcu_offset(r.fused_partials, 0, r.n_int_corr_blocks)) : nothing
    end
    function _corr_out_ifc(r)
        fuse_corrector && r.n_ifc_corr_blocks > 0 ?
            _dual_corrector_output(r, boundary_mode, flag_shift, SingleNeighbor, opts.use_cell_overflow, cache_final,
                _subcu_offset(r.fused_partials, r.n_int_corr_blocks, r.n_ifc_corr_blocks)) : nothing
    end

    if overlap
        # TRUE COMPUTE-COMMUNICATION OVERLAP:
        # Interior targets' stencils contain ZERO halo cells -> launch on `compute_stream`
        # immediately while `copy_stream` packs, transfers, and unpacks halo particles!
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    _launch_rank_interaction_subset!(r, r.interior_fluid_indices, r.interior_wall_indices,
                        half, step_pair[r_idx], SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                        FlagKernel, flag_shift, boundary_mode, opts;
                        include_gravity, collect_pair_signal, pair_signal_precleared = true,
                        predictor_output = _pred_out(r), corrector_output = _corr_out_int(r))
                end
            end
        end
        # Wait for incoming halo on `compute_stream` (GPU-side event wait, ZERO CPU sync!),
        # then launch interface targets!
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    if exchange_state && (ranks[1].n_send > 0 || ranks[2].n_send > 0)
                        CUDA.wait(r.halo_ready_ev, r.compute_stream)
                    end
                    _launch_rank_interaction_subset!(r, r.interface_fluid_indices, r.interface_wall_indices,
                        half, step_pair[r_idx], SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                        FlagKernel, flag_shift, boundary_mode, opts;
                        include_gravity, collect_pair_signal, pair_signal_precleared = true,
                        predictor_output = _pred_out(r), corrector_output = _corr_out_ifc(r))
                end
            end
        end
    else
        # Wait for incoming halo state on compute_stream (non-blocking GPU event wait).
        if exchange_state && (ranks[1].n_send > 0 || ranks[2].n_send > 0)
            for r_idx in 1:2
                r = ranks[r_idx]
                CUDA.device!(r.dev) do
                    CUDA.wait(r.halo_ready_ev, r.compute_stream)
                end
            end
        end
        # ConsistentShifting: exchange owned ShiftVelocity for halo fluid particles.
        if use_consistent
            _exchange_halo_vector!(ranks,
                r -> (half && r.sup.ShiftVelocityₙ⁺ !== nothing) ? r.sup.ShiftVelocityₙ⁺ : r.sup.ShiftVelocity,
                transfer_mode, telemetry; steps = step_pair, record_telemetry)
        end
        # mDBC / UpdatedMDBC: correct owned wall particles using fresh halo fluid state, then exchange wall corrections.
        if run_mdbc
            _run_dual_mdbc!(ranks, step_pair, half, SimKernel, SimConstants, boundary_mode,
                opts.mdbc_threads, opts.mdbc_lanes, opts.use_cell_overflow, opts.sph_clip,
                transfer_mode, telemetry; record_telemetry)
        end
        # AntuonoDensityDiffusion: compute renormalized DensityGradient on owned fluids, then exchange for halo fluids.
        if use_antuono
            for r_idx in 1:2
                r = ranks[r_idx]
                CUDA.device!(r.dev) do
                    CUDA.stream!(r.compute_stream) do
                        pos, rho, vr, pc, inv_d = if half
                            ph, _ = predictor_arrays(r.sup, r.gpu)
                            (ph, predictor_density(r.sup, r.gpu), predictor_vel_rho(r.sup, r.gpu),
                             r.sup.PosCellsₙ⁺, r.sup.InvDensityₙ⁺)
                        else
                            (r.gpu.Position, r.gpu.Density, accepted_vel_rho(r.gpu),
                             r.sup.PosCells, r.sup.InvDensity)
                        end
                        cell_ov = opts.use_cell_overflow ? r.cl.cell_overflow : nothing
                        for targets in (r.interior_fluid_indices, r.interface_fluid_indices)
                            isempty(targets) && continue
                            launch_renormalized_density_gradient!(r.sup.DensityGradient, pos, rho, r.gpu.Type,
                                r.cl.CellStart, r.gpu.CellID, kernel_grid(r.cl), step_pair[r_idx], SimKernel, SimConstants;
                                threads = opts.threads, lanes = opts.lanes, pos_cells = pc,
                                inverse_density = inv_d, frozen_particles = Val(false),
                                target_indices = targets, target_count = length(targets),
                                vel_rho = vr, fluid_only = Val(r.cl.partitioned),
                                cell_overflow = cell_ov, spherical_row_clip = opts.sph_clip,
                                short_row_bit_walk = opts.short_row_bit_walk,
                                accepted_overflow = Val(!half),
                                inplace_targets = Val(true),
                                always_inline = opts.always_inline, fastmath = opts.fastmath)
                        end
                    end
                end
            end
            _exchange_halo_vector!(ranks, r -> r.sup.DensityGradient, transfer_mode, telemetry;
                steps = step_pair, record_telemetry)
        end

        # Launch owned interactions on each GPU (interior + interface).
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    _launch_rank_interaction_subset!(r, r.interior_fluid_indices, r.interior_wall_indices,
                        half, step_pair[r_idx], SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                        FlagKernel, flag_shift, boundary_mode, opts;
                        include_gravity, collect_pair_signal, pair_signal_precleared = true,
                        predictor_output = _pred_out(r), corrector_output = _corr_out_int(r))
                    _launch_rank_interaction_subset!(r, r.interface_fluid_indices, r.interface_wall_indices,
                        half, step_pair[r_idx], SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                        FlagKernel, flag_shift, boundary_mode, opts;
                        include_gravity, collect_pair_signal, pair_signal_precleared = true,
                        predictor_output = _pred_out(r), corrector_output = _corr_out_ifc(r))
                end
            end
        end
    end

    # External forces (applied directly on each rank's GPU; absent whenever fusion is active).
    for r_idx in 1:2
        r = ranks[r_idx]
        isempty(r.external_forces) && continue
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                pos, vel = half ? predictor_arrays(r.sup, r.gpu) : (r.gpu.Position, r.gpu.Velocity)
                launch_external_forces!(r.external_forces, r.gpu.Acceleration, pos, vel,
                    r.gpu.Type, r.gpu.GroupMarker, step_pair[r_idx], SimConstants.g;
                    half_time = half, prepared = false)
            end
        end
    end
    return nothing
end

#---------------------------------------------------------------
# On-device stats exchange, global finish, & per-phase CUDA Graph engine
#---------------------------------------------------------------

function _dual_enqueue_stats_and_finish!(ranks::Tuple{DualRankState{D, T}, DualRankState{D, T}},
                                         SimKernel, SimConstants, transfer_mode::Symbol,
                                         fuse_corrector::Bool, legacy_timestep::Bool,
                                         use_net_disp_rebuild::Bool, use_cell_overflow::Bool,
                                         rebuild_limit::T, rebuild_skin::T,
                                         halo_skin_trigger::Float64) where {D, T}
    # 1. Local 1-block stats reduction + 20-byte send on each rank's compute_stream.
    for r_idx in 1:2
        r = ranks[r_idx]
        p_idx = 3 - r_idx
        p = ranks[p_idx]
        CUDA.device!(r.dev) do
            s = r.compute_stream
            CUDA.stream!(s) do
                cell_ov = use_cell_overflow ? r.cl.cell_overflow : nothing
                if fuse_corrector
                    nblk = Int32(r.n_int_corr_blocks + r.n_ifc_corr_blocks)
                    @cuda threads=GPUReductions.REDUCE_THREADS blocks=1 dual_local_stats_squared_kernel!(
                        r.local_stats_dev, r.fused_partials, nblk, SimKernel.h, cell_ov, r.step_state)
                else
                    @cuda threads=GPUReductions.REDUCE_THREADS blocks=1 dual_local_stats_kernel!(
                        r.local_stats_dev, r.red.partial, Int32(r.red.nblocks), r.pair_signal, cell_ov, r.step_state)
                end
                CUDA.wait(r.stats_free_ev, s)
                nbytes = 5 * sizeof(T)
                if transfer_mode === :same_device
                    GC.@preserve r p CUDA.CUDACore.cuMemcpyDtoDAsync_v2(pointer(p.peer_stats_dev), pointer(r.local_stats_dev), nbytes, s)
                elseif transfer_mode === :p2p
                    GC.@preserve r p CUDA.CUDACore.cuMemcpyPeerAsync(pointer(p.peer_stats_dev), p.ctx, pointer(r.local_stats_dev), r.ctx, nbytes, s)
                else
                    GC.@preserve r unsafe_copyto!(pointer(r.host_stats_exchange.arr), pointer(r.local_stats_dev), 5; stream = s, async = true)
                end
                CUDA.record(r.stats_sent_ev, s)
            end
        end
    end

    # 2. Receive peer's 20-byte stats and run 1-thread canonical global finish on BOTH GPUs!
    for r_idx in 1:2
        r = ranks[r_idx]
        p_idx = 3 - r_idx
        p = ranks[p_idx]
        CUDA.device!(r.dev) do
            s = r.compute_stream
            CUDA.wait(p.stats_sent_ev, s)
            CUDA.stream!(s) do
                if transfer_mode === :host_staged
                    GC.@preserve r p unsafe_copyto!(pointer(r.peer_stats_dev), pointer(p.host_stats_exchange.arr), 5; stream = s, async = true)
                end
                s1 = r_idx == 1 ? r.local_stats_dev : r.peer_stats_dev
                s2 = r_idx == 1 ? r.peer_stats_dev : r.local_stats_dev
                @cuda threads=1 blocks=1 dual_global_finish_kernel!(
                    r.step_state, r.cum_d4_dev, r.next_dt_dev, s1, s2,
                    SimConstants.CFL, SimConstants.c₀, SimKernel.h,
                    rebuild_limit, rebuild_skin, halo_skin_trigger,
                    Val(legacy_timestep), Val(use_net_disp_rebuild), Val(use_cell_overflow))
                CUDA.record(p.stats_free_ev, s)
            end
        end
    end
    return nothing
end

# Enqueue ONE complete step directly on `r.step_state` (DeviceStep) with full fusion & overlap!
function _dual_enqueue_one_step_direct!(ranks::Tuple{DualRankState{D, T}, DualRankState{D, T}},
                                        SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                        FlagKernel::Val, FlagShift::Val, boundary_mode,
                                        opts::NamedTuple, transfer_mode::Symbol,
                                        telemetry::DualSimTelemetry;
                                        exchange_accepted::Bool,
                                        SingleNeighbor::Bool,
                                        UseMDBC::Bool,
                                        cloned_boundary::Bool,
                                        fuse_predictor::Bool,
                                        fuse_corrector::Bool,
                                        cache_final::Bool,
                                        legacy_timestep::Bool,
                                        use_net_disp_rebuild::Bool,
                                        rebuild_limit::T,
                                        rebuild_skin::T,
                                        halo_skin_trigger::Float64) where {D, T}
    steps = (ranks[1].step_state, ranks[2].step_state)
    motion_active = ranks[1].motion.active || ranks[2].motion.active

    # 1. Optional prescribed motion (first half increment) on owned particles.
    if motion_active
        for r_idx in 1:2
            r = ranks[r_idx]
            r.motion.active || continue
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    launch_motion!(r.gpu.Position, r.gpu.Velocity, r.gpu.Type, r.gpu.GroupMarker,
                        r.motion, r.step_state; pos_cells = r.sup.PosCells, CellID = r.gpu.CellID,
                        grid = kernel_grid(r.cl), H = SimKernel.H,
                        vel_rho = accepted_vel_rho(r.gpu), Density = r.gpu.Density,
                        cell_overflow = opts.use_cell_overflow ? r.cl.cell_overflow : nothing,
                        target_indices = r.owned_indices)
                end
            end
        end
        exchange_accepted = true
    end

    # 2. Stage 1: accepted forces (+ fused predictor!) or pre-predictor mDBC (SingleNeighbor).
    if SingleNeighbor
        if UseMDBC
            if exchange_accepted
                _enqueue_halo_state_exchange!(ranks, false, SimKernel, SimConstants, boundary_mode,
                    transfer_mode, telemetry; use_cell_overflow = opts.use_cell_overflow,
                    steps, record_telemetry = false)
                for r_idx in 1:2
                    CUDA.device!(ranks[r_idx].dev) do
                        CUDA.wait(ranks[r_idx].halo_ready_ev, ranks[r_idx].compute_stream)
                    end
                end
            end
            _run_dual_mdbc!(ranks, steps, false, SimKernel, SimConstants, boundary_mode,
                opts.mdbc_threads, opts.mdbc_lanes, opts.use_cell_overflow,
                opts.sph_clip, transfer_mode, telemetry; record_telemetry = false)
        end
    else
        _dual_evaluate_forces!(ranks, false, steps, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
            FlagKernel, FlagShift, boundary_mode, opts, transfer_mode, telemetry;
            exchange_state = exchange_accepted, run_mdbc = UseMDBC,
            include_gravity = Val(false), collect_pair_signal = false,
            fuse_predictor, fuse_corrector = false, SingleNeighbor, cache_final,
            record_telemetry = false)
    end

    # 3. Predictor (`half_step`) when not fused into Stage 1!
    if !fuse_predictor
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    pos_h, vel_h = predictor_arrays(r.sup, r.gpu)
                    rho_h = predictor_density(r.sup, r.gpu)
                    vr_h = predictor_vel_rho(r.sup, r.gpu)
                    launch_half_step!(pos_h, vel_h, rho_h,
                        r.gpu.Position, r.gpu.Velocity, r.gpu.Acceleration, r.gpu.Density, r.sup.dρdtI,
                        r.gpu.Type, r.gpu.GroupMarker, r.motion, r.step_state, SimConstants;
                        pos_cells = r.sup.PosCellsₙ⁺, CellID = r.gpu.CellID, grid = kernel_grid(r.cl),
                        SimKernel, boundary_mode, reuse_predictors = false,
                        inverse_density = r.sup.InvDensityₙ⁺, pressure = r.sup.Pressureₙ⁺,
                        carried = SingleNeighbor, first_motion = false,
                        vel_rho_half = vr_h,
                        cell_overflow = opts.use_cell_overflow ? r.cl.cell_overflow : nothing,
                        shift_velocity = r.sup.ShiftVelocity, ∇Cᵢ = r.sup.∇Cᵢ,
                        flag_shift = FlagShift, shift_velocity_out = r.sup.ShiftVelocityₙ⁺,
                        target_indices = r.owned_indices)
                end
            end
        end
    end

    # 4. Stage 2 (Corrector): exchange predictor halo + evaluate corrector (+ fused final step!).
    _dual_evaluate_forces!(ranks, true, steps, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
        FlagKernel, FlagShift, boundary_mode, opts, transfer_mode, telemetry;
        exchange_state = true, run_mdbc = cloned_boundary,
        include_gravity = Val(false), collect_pair_signal = !legacy_timestep,
        fuse_predictor = false, fuse_corrector, SingleNeighbor, cache_final,
        record_telemetry = false)

    # 5. Final integration when not fused into Stage 2!
    if !fuse_corrector
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    pos_h, vel_h = predictor_arrays(r.sup, r.gpu)
                    rho_h = predictor_density(r.sup, r.gpu)
                    vr_h = predictor_vel_rho(r.sup, r.gpu)
                    launch_final_step!(r.gpu.Position, r.gpu.Velocity, r.gpu.Acceleration,
                        r.gpu.Density, r.sup.dρdtI, rho_h, pos_h, vel_h,
                        r.gpu.Type, r.sup.∇Cᵢ, r.sup.∇◌rᵢ, r.step_state, SimKernel, SimConstants,
                        r.red, FlagShift;
                        boundary_mode, ghost_points = r.gpu.GhostPoints,
                        ghost_normals = r.gpu.GhostNormals, boundary_slots = r.gpu.BoundarySlot,
                        pos_cells = r.sup.PosCells, CellID = r.gpu.CellID, grid = kernel_grid(r.cl),
                        commit_step = false,
                        inverse_density = r.sup.InvDensityₙ⁺,
                        next_inverse_density = cache_final ? r.sup.InvDensity : nothing,
                        next_pressure = cache_final ? r.sup.Pressure : nothing,
                        damping = r.damping, pair_signal = r.pair_signal,
                        vel_rho = accepted_vel_rho(r.gpu),
                        cell_overflow = opts.use_cell_overflow ? r.cl.cell_overflow : nothing,
                        vel_rho_half = vr_h,
                        shift_velocity = r.sup.ShiftVelocity,
                        shift_velocity_in = r.sup.ShiftVelocityₙ⁺,
                        target_indices = r.owned_indices)
                end
            end
        end
    end

    # 6. On-device 20-byte stats exchange + canonical global finish kernel on BOTH GPUs!
    _dual_enqueue_stats_and_finish!(ranks, SimKernel, SimConstants, transfer_mode,
        fuse_corrector, legacy_timestep, use_net_disp_rebuild, opts.use_cell_overflow,
        rebuild_limit, rebuild_skin, halo_skin_trigger)
    return nothing
end

# Capture a single-stream CUDA graph cleanly, returning `CuGraphExec`.
function _capture_single_stream(s::CuStream, fn)
    g = CUDA.stream!(s) do
        CUDA.capture(; flags = CUDA.STREAM_CAPTURE_MODE_RELAXED, throw_error = true) do
            fn()
        end
    end
    return CUDA.instantiate(g)
end

# Pre-convert raw arguments and launch a single kernel on `s` without `take_ownership!`
# cross-stream queries during CUDA graph capture.
@inline function _launch_preconverted!(s::CuStream, k, dev_args, raw_args, threads::Int, blocks::Int)
    GC.@preserve raw_args k(dev_args...; threads, blocks, stream = s)
    return nothing
end

# Capture per-rank single-stream phase graphs for the current rebuild's exact
# pointers and partition sizes. Returns `true` on success, `false` on fallback.
function _dual_capture_step_graphs!(ranks::Tuple{DualRankState{D, T}, DualRankState{D, T}},
                                    SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                    FlagKernel::Val, FlagShift::Val, boundary_mode,
                                    opts::NamedTuple, transfer_mode::Symbol,
                                    telemetry::DualSimTelemetry;
                                    SingleNeighbor::Bool,
                                    UseMDBC::Bool,
                                    cloned_boundary::Bool,
                                    fuse_predictor::Bool,
                                    fuse_corrector::Bool,
                                    cache_final::Bool,
                                    legacy_timestep::Bool,
                                    use_net_disp_rebuild::Bool,
                                    rebuild_limit::T,
                                    rebuild_skin::T,
                                    halo_skin_trigger::Float64) where {D, T}
    # Drain both GPUs once right before capture so every stream is quiescent and
    # no stale cross-stream ownership checks can interfere with stream capture.
    for r_idx in 1:2
        CUDA.device!(ranks[r_idx].dev) do
            CUDA.synchronize(ranks[r_idx].compute_stream)
            CUDA.synchronize(ranks[r_idx].copy_stream)
        end
    end

    overlap1 = opts.overlap_communication && !SingleNeighbor && !UseMDBC
    overlap2 = opts.overlap_communication && !cloned_boundary
    flag_shift1 = is_planar_shifting(FlagShift) ? Val(false) : FlagShift
    flag_shift2 = FlagShift

    try
        captured = ntuple(2) do r_idx
            r = ranks[r_idx]
            p_idx = 3 - r_idx
            p = ranks[p_idx]
            CUDA.device!(r.dev) do
                s_comp = r.compute_stream
                s_copy = r.copy_stream
                cell_ov = opts.use_cell_overflow ? r.cl.cell_overflow : nothing

                # Helper: capture pack+send graph on `copy_stream` for accepted (half=false) or predictor (half=true).
                function _cap_pack_send(half::Bool)
                    r.n_send == 0 && return nothing
                    pos, vel, rho, vr = if half
                        ph, vh = predictor_arrays(r.sup, r.gpu)
                        (ph, vh, predictor_density(r.sup, r.gpu), predictor_vel_rho(r.sup, r.gpu))
                    else
                        (r.gpu.Position, r.gpu.Velocity, r.gpu.Density, accepted_vel_rho(r.gpu))
                    end
                    raw = (r.send_state_buf, pos, vel, rho, vr, r.send_indices, Int32(r.n_send), r.step_state)
                    dev_a = map(CUDA.cudaconvert, raw)
                    k_pack = @cuda launch=false dual_pack_halo_state_kernel!(dev_a...)
                    nb = cld(r.n_send, 256)
                    nbytes = r.n_send * sizeof(eltype(r.send_state_buf))
                    return _capture_single_stream(s_copy, () -> begin
                        _launch_preconverted!(s_copy, k_pack, dev_a, raw, 256, nb)
                        if transfer_mode === :same_device
                            GC.@preserve r p CUDA.CUDACore.cuMemcpyDtoDAsync_v2(pointer(p.recv_state_buf), pointer(r.send_state_buf), nbytes, s_copy)
                        elseif transfer_mode === :p2p
                            GC.@preserve r p CUDA.CUDACore.cuMemcpyPeerAsync(pointer(p.recv_state_buf), p.ctx, pointer(r.send_state_buf), r.ctx, nbytes, s_copy)
                        else
                            GC.@preserve r unsafe_copyto!(pointer(r.host_state_stage.arr), pointer(r.send_state_buf), r.n_send; stream = s_copy, async = true)
                        end
                    end)
                end

                function _cap_recv_unpack(half::Bool)
                    r.n_recv == 0 && return nothing
                    pos, vel, rho, vr, pc, inv_d, p_c = if half
                        ph, vh = predictor_arrays(r.sup, r.gpu)
                        (ph, vh, predictor_density(r.sup, r.gpu), predictor_vel_rho(r.sup, r.gpu),
                         r.sup.PosCellsₙ⁺, r.sup.InvDensityₙ⁺, r.sup.Pressureₙ⁺)
                    else
                        (r.gpu.Position, r.gpu.Velocity, r.gpu.Density, accepted_vel_rho(r.gpu),
                         r.sup.PosCells, r.sup.InvDensity, r.sup.Pressure)
                    end
                    ov_slot = Int32(half ? 2 : 1)
                    raw = (pos, vel, rho, vr, pc, inv_d, p_c,
                           r.gpu.Type, r.gpu.CellID, kernel_grid(r.cl), SimKernel.H,
                           cell_ov, ov_slot, SimConstants, boundary_mode,
                           r.recv_state_buf, r.recv_indices, Int32(r.n_recv), r.step_state)
                    dev_a = map(CUDA.cudaconvert, raw)
                    k_unp = @cuda launch=false dual_unpack_halo_state_kernel!(dev_a...)
                    nb = cld(r.n_recv, 256)
                    return _capture_single_stream(s_copy, () -> begin
                        if transfer_mode === :host_staged
                            GC.@preserve r p unsafe_copyto!(pointer(r.recv_state_buf), pointer(p.host_state_stage.arr), r.n_recv; stream = s_copy, async = true)
                        end
                        _launch_preconverted!(s_copy, k_unp, dev_a, raw, 256, nb)
                    end)
                end

                function _cap_mdbc_send(half::Bool)
                    (r.n_owned_ghosts == 0 && r.n_send_walls == 0) && return nothing
                    pos, vel, rho, vr, pc, inv_d, p_c = if half
                        ph, vh = predictor_arrays(r.sup, r.gpu)
                        (ph, vh, predictor_density(r.sup, r.gpu), predictor_vel_rho(r.sup, r.gpu),
                         r.sup.PosCellsₙ⁺, r.sup.InvDensityₙ⁺, r.sup.Pressureₙ⁺)
                    else
                        (r.gpu.Position, r.gpu.Velocity, r.gpu.Density, accepted_vel_rho(r.gpu),
                         r.sup.PosCells, r.sup.InvDensity, r.sup.Pressure)
                    end
                    owned_gidx = _subcu(r.gpu.GhostIndex, r.n_owned_ghosts)
                    return _capture_single_stream(s_comp, () -> begin
                        if r.n_owned_ghosts > 0
                            if cloned_boundary
                                launch_updated_mdbc!(rho, pos, vel, r.gpu.GhostPoints, r.gpu.GhostNormals,
                                    owned_gidx, r.gpu.Type, r.cl.CellStart, kernel_grid(r.cl), r.step_state,
                                    SimKernel, SimConstants, r.sup.boundary_data;
                                    threads = opts.mdbc_threads, lanes = opts.mdbc_lanes, pos_cells = pc,
                                    motion = r.motion, groups = r.gpu.GroupMarker,
                                    compact_ghosts = Val(r.gpu.BoundarySlot !== nothing),
                                    inverse_density = inv_d, pressure = p_c,
                                    mirror_viscosity = mirror_wall_viscosity(boundary_mode),
                                    free_slip = free_slip_wall_viscosity(boundary_mode),
                                    normal_impedance = normal_wall_impedance(boundary_mode),
                                    fluid_only = Val(r.cl.partitioned), vel_rho = vr,
                                    cell_overflow = cell_ov, spherical_row_clip = opts.sph_clip)
                            else
                                launch_mdbc!(rho, pos, r.gpu.GhostPoints, owned_gidx, r.gpu.Type,
                                    r.cl.CellStart, kernel_grid(r.cl), r.step_state, SimKernel, SimConstants;
                                    threads = opts.mdbc_threads, lanes = opts.mdbc_lanes, pos_cells = pc,
                                    ghost_normals = r.gpu.GhostNormals,
                                    compact_ghosts = Val(r.gpu.BoundarySlot !== nothing),
                                    inverse_density = inv_d, pressure = p_c,
                                    fluid_only = Val(r.cl.partitioned), vel_rho = vr, Velocity = vel,
                                    cell_overflow = cell_ov, spherical_row_clip = opts.sph_clip)
                            end
                        end
                        if r.n_send_walls > 0
                            if cloned_boundary
                                @cuda threads=256 blocks=cld(r.n_send_walls, 256) dual_pack_boundary_state_kernel!(
                                    r.send_bstate_buf, rho, vr, r.gpu.BoundarySlot, r.sup.boundary_data,
                                    r.send_wall_indices, Int32(r.n_send_walls), r.step_state)
                                nb_w = r.n_send_walls * sizeof(eltype(r.send_bstate_buf))
                                if transfer_mode === :same_device
                                    GC.@preserve r p CUDA.CUDACore.cuMemcpyDtoDAsync_v2(pointer(p.recv_bstate_buf), pointer(r.send_bstate_buf), nb_w, s_comp)
                                elseif transfer_mode === :p2p
                                    GC.@preserve r p CUDA.CUDACore.cuMemcpyPeerAsync(pointer(p.recv_bstate_buf), p.ctx, pointer(r.send_bstate_buf), r.ctx, nb_w, s_comp)
                                else
                                    GC.@preserve r unsafe_copyto!(pointer(r.host_bstate_stage.arr), pointer(r.send_bstate_buf), r.n_send_walls; stream = s_comp, async = true)
                                end
                            else
                                @cuda threads=256 blocks=cld(r.n_send_walls, 256) dual_pack_wall_rho_kernel!(
                                    r.send_wall_rho, rho, vr, r.send_wall_indices, Int32(r.n_send_walls), r.step_state)
                                nb_w = r.n_send_walls * sizeof(T)
                                if transfer_mode === :same_device
                                    GC.@preserve r p CUDA.CUDACore.cuMemcpyDtoDAsync_v2(pointer(p.recv_wall_rho), pointer(r.send_wall_rho), nb_w, s_comp)
                                elseif transfer_mode === :p2p
                                    GC.@preserve r p CUDA.CUDACore.cuMemcpyPeerAsync(pointer(p.recv_wall_rho), p.ctx, pointer(r.send_wall_rho), r.ctx, nb_w, s_comp)
                                else
                                    GC.@preserve r unsafe_copyto!(pointer(r.host_wall_rho_stage.arr), pointer(r.send_wall_rho), r.n_send_walls; stream = s_comp, async = true)
                                end
                            end
                        end
                    end)
                end

                function _cap_mdbc_recv(half::Bool)
                    r.n_recv_walls == 0 && return nothing
                    vel, rho, vr, inv_d, p_c = if half
                        _, vh = predictor_arrays(r.sup, r.gpu)
                        (vh, predictor_density(r.sup, r.gpu), predictor_vel_rho(r.sup, r.gpu),
                         r.sup.InvDensityₙ⁺, r.sup.Pressureₙ⁺)
                    else
                        (r.gpu.Velocity, r.gpu.Density, accepted_vel_rho(r.gpu),
                         r.sup.InvDensity, r.sup.Pressure)
                    end
                    return _capture_single_stream(s_comp, () -> begin
                        if cloned_boundary
                            if transfer_mode === :host_staged
                                GC.@preserve r p unsafe_copyto!(pointer(r.recv_bstate_buf), pointer(p.host_bstate_stage.arr), r.n_recv_walls; stream = s_comp, async = true)
                            end
                            @cuda threads=256 blocks=cld(r.n_recv_walls, 256) dual_unpack_boundary_state_kernel!(
                                rho, vel, vr, inv_d, p_c, r.gpu.Type, r.gpu.BoundarySlot, r.sup.boundary_data,
                                SimConstants, boundary_mode, r.recv_bstate_buf, r.recv_wall_indices, Int32(r.n_recv_walls), r.step_state)
                        else
                            if transfer_mode === :host_staged
                                GC.@preserve r p unsafe_copyto!(pointer(r.recv_wall_rho), pointer(p.host_wall_rho_stage.arr), r.n_recv_walls; stream = s_comp, async = true)
                            end
                            @cuda threads=256 blocks=cld(r.n_recv_walls, 256) dual_unpack_wall_rho_kernel!(
                                rho, vel, vr, inv_d, p_c, r.gpu.Type, SimConstants, boundary_mode,
                                r.recv_wall_rho, r.recv_wall_indices, Int32(r.n_recv_walls), r.step_state)
                        end
                    end)
                end

                # 1. Motion graph (if active)
                g_motion = if r.motion.active
                    _capture_single_stream(s_comp, () -> begin
                        launch_motion!(r.gpu.Position, r.gpu.Velocity, r.gpu.Type, r.gpu.GroupMarker,
                            r.motion, r.step_state; pos_cells = r.sup.PosCells, CellID = r.gpu.CellID,
                            grid = kernel_grid(r.cl), H = SimKernel.H,
                            vel_rho = accepted_vel_rho(r.gpu), Density = r.gpu.Density,
                            cell_overflow = cell_ov, target_indices = r.owned_indices)
                    end)
                else
                    nothing
                end

                # 2. Stage 1 pack/unpack & mDBC graphs
                need_s1_halo = !SingleNeighbor || UseMDBC
                g_pack1 = need_s1_halo ? _cap_pack_send(false) : nothing
                g_unpack1 = need_s1_halo ? _cap_recv_unpack(false) : nothing
                g_mdbc1_send = UseMDBC ? _cap_mdbc_send(false) : nothing
                g_mdbc1_recv = UseMDBC ? _cap_mdbc_recv(false) : nothing

                pred_out = fuse_predictor ? _dual_predictor_output(r, SimKernel, boundary_mode, flag_shift1, opts.use_cell_overflow) : nothing

                # Stage 1 interior graph (runs in parallel with `g_pack1` + DMA + `g_unpack1` when overlapped!)
                g_int1 = if overlap1 && (!isempty(r.interior_fluid_indices) || !isempty(r.interior_wall_indices))
                    _capture_single_stream(s_comp, () -> begin
                        _launch_rank_interaction_subset!(r, r.interior_fluid_indices, r.interior_wall_indices,
                            false, r.step_state, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                            FlagKernel, flag_shift1, boundary_mode, opts;
                            include_gravity = Val(false), collect_pair_signal = false,
                            pair_signal_precleared = true, predictor_output = pred_out)
                    end)
                else
                    nothing
                end

                # Stage 1 remaining compute (+ external forces + half_step if unfused)
                g_s1_compute = _capture_single_stream(s_comp, () -> begin
                    if !SingleNeighbor
                        if !overlap1
                            _launch_rank_interaction_subset!(r, r.interior_fluid_indices, r.interior_wall_indices,
                                false, r.step_state, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                FlagKernel, flag_shift1, boundary_mode, opts;
                                include_gravity = Val(false), collect_pair_signal = false,
                                pair_signal_precleared = true, predictor_output = pred_out)
                        end
                        _launch_rank_interaction_subset!(r, r.interface_fluid_indices, r.interface_wall_indices,
                            false, r.step_state, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                            FlagKernel, flag_shift1, boundary_mode, opts;
                            include_gravity = Val(false), collect_pair_signal = false,
                            pair_signal_precleared = true, predictor_output = pred_out)
                        if !isempty(r.external_forces)
                            launch_external_forces!(r.external_forces, r.gpu.Acceleration, r.gpu.Position, r.gpu.Velocity,
                                r.gpu.Type, r.gpu.GroupMarker, r.step_state, SimConstants.g;
                                half_time = false, prepared = false)
                        end
                    end
                    if !fuse_predictor
                        pos_h, vel_h = predictor_arrays(r.sup, r.gpu)
                        rho_h = predictor_density(r.sup, r.gpu)
                        vr_h = predictor_vel_rho(r.sup, r.gpu)
                        launch_half_step!(pos_h, vel_h, rho_h,
                            r.gpu.Position, r.gpu.Velocity, r.gpu.Acceleration, r.gpu.Density, r.sup.dρdtI,
                            r.gpu.Type, r.gpu.GroupMarker, r.motion, r.step_state, SimConstants;
                            pos_cells = r.sup.PosCellsₙ⁺, CellID = r.gpu.CellID, grid = kernel_grid(r.cl),
                            SimKernel, boundary_mode, reuse_predictors = false,
                            inverse_density = r.sup.InvDensityₙ⁺, pressure = r.sup.Pressureₙ⁺,
                            carried = SingleNeighbor, first_motion = false,
                            vel_rho_half = vr_h, cell_overflow = cell_ov,
                            shift_velocity = r.sup.ShiftVelocity, ∇Cᵢ = r.sup.∇Cᵢ,
                            flag_shift = FlagShift, shift_velocity_out = r.sup.ShiftVelocityₙ⁺,
                            target_indices = r.owned_indices)
                    end
                end)

                # 3. Stage 2 pack/unpack & predictor mDBC graphs
                g_pack2 = _cap_pack_send(true)
                g_unpack2 = _cap_recv_unpack(true)
                g_mdbc2_send = cloned_boundary ? _cap_mdbc_send(true) : nothing
                g_mdbc2_recv = cloned_boundary ? _cap_mdbc_recv(true) : nothing

                corr_int = fuse_corrector && r.n_int_corr_blocks > 0 ?
                    _dual_corrector_output(r, boundary_mode, flag_shift2, SingleNeighbor, opts.use_cell_overflow, cache_final,
                        _subcu_offset(r.fused_partials, 0, r.n_int_corr_blocks)) : nothing
                corr_ifc = fuse_corrector && r.n_ifc_corr_blocks > 0 ?
                    _dual_corrector_output(r, boundary_mode, flag_shift2, SingleNeighbor, opts.use_cell_overflow, cache_final,
                        _subcu_offset(r.fused_partials, r.n_int_corr_blocks, r.n_ifc_corr_blocks)) : nothing

                # Stage 2 interior graph (runs in parallel with `g_pack2` + DMA + `g_unpack2` when overlapped!)
                g_int2 = if overlap2 && (!isempty(r.interior_fluid_indices) || !isempty(r.interior_wall_indices))
                    _capture_single_stream(s_comp, () -> begin
                        if !legacy_timestep && !fuse_corrector && r.pair_signal !== nothing
                            reset_pair_signal!(r.pair_signal, r.step_state)
                        end
                        _launch_rank_interaction_subset!(r, r.interior_fluid_indices, r.interior_wall_indices,
                            true, r.step_state, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                            FlagKernel, flag_shift2, boundary_mode, opts;
                            include_gravity = Val(false), collect_pair_signal = !legacy_timestep,
                            pair_signal_precleared = true, corrector_output = corr_int)
                    end)
                else
                    nothing
                end

                # Stage 2 remaining compute + final_step (if unfused) + 1-block local stats + 20B stats send!
                g_s2_compute_stats_send = _capture_single_stream(s_comp, () -> begin
                    if g_int2 === nothing && !legacy_timestep && !fuse_corrector && r.pair_signal !== nothing
                        reset_pair_signal!(r.pair_signal, r.step_state)
                    end
                    if !overlap2
                        _launch_rank_interaction_subset!(r, r.interior_fluid_indices, r.interior_wall_indices,
                            true, r.step_state, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                            FlagKernel, flag_shift2, boundary_mode, opts;
                            include_gravity = Val(false), collect_pair_signal = !legacy_timestep,
                            pair_signal_precleared = true, corrector_output = corr_int)
                    end
                    _launch_rank_interaction_subset!(r, r.interface_fluid_indices, r.interface_wall_indices,
                        true, r.step_state, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                        FlagKernel, flag_shift2, boundary_mode, opts;
                        include_gravity = Val(false), collect_pair_signal = !legacy_timestep,
                        pair_signal_precleared = true, corrector_output = corr_ifc)
                    if !isempty(r.external_forces)
                        pos_h, vel_h = predictor_arrays(r.sup, r.gpu)
                        launch_external_forces!(r.external_forces, r.gpu.Acceleration, pos_h, vel_h,
                            r.gpu.Type, r.gpu.GroupMarker, r.step_state, SimConstants.g;
                            half_time = true, prepared = false)
                    end
                    if !fuse_corrector
                        pos_h, vel_h = predictor_arrays(r.sup, r.gpu)
                        rho_h = predictor_density(r.sup, r.gpu)
                        vr_h = predictor_vel_rho(r.sup, r.gpu)
                        launch_final_step!(r.gpu.Position, r.gpu.Velocity, r.gpu.Acceleration,
                            r.gpu.Density, r.sup.dρdtI, rho_h, pos_h, vel_h,
                            r.gpu.Type, r.sup.∇Cᵢ, r.sup.∇◌rᵢ, r.step_state, SimKernel, SimConstants,
                            r.red, FlagShift;
                            boundary_mode, ghost_points = r.gpu.GhostPoints,
                            ghost_normals = r.gpu.GhostNormals, boundary_slots = r.gpu.BoundarySlot,
                            pos_cells = r.sup.PosCells, CellID = r.gpu.CellID, grid = kernel_grid(r.cl),
                            commit_step = false,
                            inverse_density = r.sup.InvDensityₙ⁺,
                            next_inverse_density = cache_final ? r.sup.InvDensity : nothing,
                            next_pressure = cache_final ? r.sup.Pressure : nothing,
                            damping = r.damping, pair_signal = r.pair_signal,
                            vel_rho = accepted_vel_rho(r.gpu),
                            cell_overflow = cell_ov, vel_rho_half = vr_h,
                            shift_velocity = r.sup.ShiftVelocity,
                            shift_velocity_in = r.sup.ShiftVelocityₙ⁺,
                            target_indices = r.owned_indices)
                        @cuda threads=GPUReductions.REDUCE_THREADS blocks=1 dual_local_stats_kernel!(
                            r.local_stats_dev, r.red.partial, Int32(r.red.nblocks), r.pair_signal, cell_ov, r.step_state)
                    else
                        nblk = Int32(r.n_int_corr_blocks + r.n_ifc_corr_blocks)
                        @cuda threads=GPUReductions.REDUCE_THREADS blocks=1 dual_local_stats_squared_kernel!(
                            r.local_stats_dev, r.fused_partials, nblk, SimKernel.h, cell_ov, r.step_state)
                    end
                    nbytes = 5 * sizeof(T)
                    if transfer_mode === :same_device
                        GC.@preserve r p CUDA.CUDACore.cuMemcpyDtoDAsync_v2(pointer(p.peer_stats_dev), pointer(r.local_stats_dev), nbytes, s_comp)
                    elseif transfer_mode === :p2p
                        GC.@preserve r p CUDA.CUDACore.cuMemcpyPeerAsync(pointer(p.peer_stats_dev), p.ctx, pointer(r.local_stats_dev), r.ctx, nbytes, s_comp)
                    else
                        GC.@preserve r unsafe_copyto!(pointer(r.host_stats_exchange.arr), pointer(r.local_stats_dev), 5; stream = s_comp, async = true)
                    end
                end)

                # 4. On-device 20B stats receive (if host-staged) + canonical 1-thread global finish!
                g_finish = _capture_single_stream(s_comp, () -> begin
                    if transfer_mode === :host_staged
                        GC.@preserve r p unsafe_copyto!(pointer(r.peer_stats_dev), pointer(p.host_stats_exchange.arr), 5; stream = s_comp, async = true)
                    end
                    s1 = r_idx == 1 ? r.local_stats_dev : r.peer_stats_dev
                    s2 = r_idx == 1 ? r.peer_stats_dev : r.local_stats_dev
                    @cuda threads=1 blocks=1 dual_global_finish_kernel!(
                        r.step_state, r.cum_d4_dev, r.next_dt_dev, s1, s2,
                        SimConstants.CFL, SimConstants.c₀, SimKernel.h,
                        rebuild_limit, rebuild_skin, halo_skin_trigger,
                        Val(legacy_timestep), Val(use_net_disp_rebuild), Val(opts.use_cell_overflow))
                end)

                DualStepGraphs(g_motion, g_pack1, g_unpack1, g_mdbc1_send, g_mdbc1_recv, g_int1, g_s1_compute,
                    g_pack2, g_unpack2, g_mdbc2_send, g_mdbc2_recv, g_int2, g_s2_compute_stats_send, g_finish)
            end
        end
        ranks[1].graphs = captured[1]
        ranks[2].graphs = captured[2]
        telemetry.total_captured_graphs += _count_captured_graphs(captured[1]) + _count_captured_graphs(captured[2])
        return true
    catch err
        telemetry.graph_capture_failures += 1
        if telemetry.graph_capture_error === nothing
            telemetry.graph_capture_error = sprint(showerror, err)
        end
        ranks[1].graphs = nothing
        ranks[2].graphs = nothing
        return false
    end
end

# Replay ONE complete step across BOTH GPUs purely via captured `CuGraphExec` launches
# and GPU-side `CuEvent` stream waits (ZERO Julia `@cuda` launches, ZERO CPU sync!).
function _dual_launch_step_graphs!(ranks::Tuple{DualRankState, DualRankState},
                                   transfer_mode::Symbol)
    g1 = ranks[1].graphs::DualStepGraphs
    g2 = ranks[2].graphs::DualStepGraphs
    gs = (g1, g2)

    # Optional motion
    for r_idx in 1:2
        gm = gs[r_idx].g_motion
        gm === nothing && continue
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.launch(gm, r.compute_stream)
        end
    end

    # Stage 1: pack+send on copy_stream overlapped with g_int1 on compute_stream!
    has_s1_halo = (gs[1].g_pack1 !== nothing || gs[2].g_pack1 !== nothing)
    if has_s1_halo
        for r_idx in 1:2
            r = ranks[r_idx]
            p = ranks[3 - r_idx]
            g = gs[r_idx]
            CUDA.device!(r.dev) do
                CUDA.record(r.pack_ready_ev, r.compute_stream)
                CUDA.wait(r.pack_ready_ev, r.copy_stream)
                if g.g_pack1 !== nothing
                    if transfer_mode === :host_staged
                        CUDA.wait(r.host_buf_free_ev, r.copy_stream)
                    else
                        CUDA.wait(p.unpack_done_ev, r.copy_stream)
                    end
                    CUDA.launch(g.g_pack1, r.copy_stream)
                end
                CUDA.record(r.send_done_ev, r.copy_stream)
                # Launch Stage 1 interior concurrently while DMA is in flight!
                g.g_int1 !== nothing && CUDA.launch(g.g_int1, r.compute_stream)
            end
        end
        for r_idx in 1:2
            r = ranks[r_idx]
            p = ranks[3 - r_idx]
            g = gs[r_idx]
            CUDA.device!(r.dev) do
                CUDA.wait(p.send_done_ev, r.copy_stream)
                if g.g_unpack1 !== nothing
                    CUDA.launch(g.g_unpack1, r.copy_stream)
                    if transfer_mode === :host_staged
                        CUDA.record(p.host_buf_free_ev, r.copy_stream)
                    end
                end
                CUDA.record(r.halo_ready_ev, r.copy_stream)
                CUDA.record(r.unpack_done_ev, r.copy_stream)
                CUDA.wait(r.halo_ready_ev, r.compute_stream)
            end
        end
    else
        for r_idx in 1:2
            g = gs[r_idx]
            g.g_int1 === nothing && continue
            CUDA.device!(ranks[r_idx].dev) do
                CUDA.launch(g.g_int1, ranks[r_idx].compute_stream)
            end
        end
    end

    # Optional Stage 1 mDBC + wall halo exchange
    if gs[1].g_mdbc1_send !== nothing || gs[2].g_mdbc1_send !== nothing
        for r_idx in 1:2
            r = ranks[r_idx]
            p = ranks[3 - r_idx]
            g = gs[r_idx]
            CUDA.device!(r.dev) do
                if g.g_mdbc1_send !== nothing
                    if transfer_mode === :host_staged
                        CUDA.wait(r.host_buf_free_ev, r.compute_stream)
                    else
                        CUDA.wait(p.unpack_done_ev, r.compute_stream)
                    end
                    CUDA.launch(g.g_mdbc1_send, r.compute_stream)
                end
                CUDA.record(r.send_done_ev, r.compute_stream)
            end
        end
        for r_idx in 1:2
            r = ranks[r_idx]
            p = ranks[3 - r_idx]
            g = gs[r_idx]
            CUDA.device!(r.dev) do
                CUDA.wait(p.send_done_ev, r.compute_stream)
                if g.g_mdbc1_recv !== nothing
                    CUDA.launch(g.g_mdbc1_recv, r.compute_stream)
                    if transfer_mode === :host_staged
                        CUDA.record(p.host_buf_free_ev, r.compute_stream)
                    end
                end
                CUDA.record(r.unpack_done_ev, r.compute_stream)
            end
        end
    end

    # Stage 1 remaining compute (+ Stage 2 pack+send overlapped with g_int2!)
    has_s2_halo = (gs[1].g_pack2 !== nothing || gs[2].g_pack2 !== nothing)
    for r_idx in 1:2
        r = ranks[r_idx]
        p = ranks[3 - r_idx]
        g = gs[r_idx]
        CUDA.device!(r.dev) do
            g.g_s1_compute !== nothing && CUDA.launch(g.g_s1_compute, r.compute_stream)
            if has_s2_halo
                CUDA.record(r.pack_ready_ev, r.compute_stream)
                CUDA.wait(r.pack_ready_ev, r.copy_stream)
                if g.g_pack2 !== nothing
                    if transfer_mode === :host_staged
                        CUDA.wait(r.host_buf_free_ev, r.copy_stream)
                    else
                        CUDA.wait(p.unpack_done_ev, r.copy_stream)
                    end
                    CUDA.launch(g.g_pack2, r.copy_stream)
                end
                CUDA.record(r.send_done_ev, r.copy_stream)
            end
            # Launch Stage 2 interior concurrently while predictor DMA is in flight!
            g.g_int2 !== nothing && CUDA.launch(g.g_int2, r.compute_stream)
        end
    end

    if has_s2_halo
        for r_idx in 1:2
            r = ranks[r_idx]
            p = ranks[3 - r_idx]
            g = gs[r_idx]
            CUDA.device!(r.dev) do
                CUDA.wait(p.send_done_ev, r.copy_stream)
                if g.g_unpack2 !== nothing
                    CUDA.launch(g.g_unpack2, r.copy_stream)
                    if transfer_mode === :host_staged
                        CUDA.record(p.host_buf_free_ev, r.copy_stream)
                    end
                end
                CUDA.record(r.halo_ready_ev, r.copy_stream)
                CUDA.record(r.unpack_done_ev, r.copy_stream)
                CUDA.wait(r.halo_ready_ev, r.compute_stream)
            end
        end
    end

    # Optional Stage 2 predictor mDBC (ClonedPressureBoundary)
    if gs[1].g_mdbc2_send !== nothing || gs[2].g_mdbc2_send !== nothing
        for r_idx in 1:2
            r = ranks[r_idx]
            p = ranks[3 - r_idx]
            g = gs[r_idx]
            CUDA.device!(r.dev) do
                if g.g_mdbc2_send !== nothing
                    if transfer_mode === :host_staged
                        CUDA.wait(r.host_buf_free_ev, r.compute_stream)
                    else
                        CUDA.wait(p.unpack_done_ev, r.compute_stream)
                    end
                    CUDA.launch(g.g_mdbc2_send, r.compute_stream)
                end
                CUDA.record(r.send_done_ev, r.compute_stream)
            end
        end
        for r_idx in 1:2
            r = ranks[r_idx]
            p = ranks[3 - r_idx]
            g = gs[r_idx]
            CUDA.device!(r.dev) do
                CUDA.wait(p.send_done_ev, r.compute_stream)
                if g.g_mdbc2_recv !== nothing
                    CUDA.launch(g.g_mdbc2_recv, r.compute_stream)
                    if transfer_mode === :host_staged
                        CUDA.record(p.host_buf_free_ev, r.compute_stream)
                    end
                end
                CUDA.record(r.unpack_done_ev, r.compute_stream)
            end
        end
    end

    # Stage 2 remaining compute + local stats + 20B stats send!
    for r_idx in 1:2
        r = ranks[r_idx]
        g = gs[r_idx]
        CUDA.device!(r.dev) do
            CUDA.wait(r.stats_free_ev, r.compute_stream)
            CUDA.launch(g.g_s2_compute_stats_send, r.compute_stream)
            CUDA.record(r.stats_sent_ev, r.compute_stream)
        end
    end

    # Receive 20B peer stats + canonical 1-thread global finish!
    for r_idx in 1:2
        r = ranks[r_idx]
        p = ranks[3 - r_idx]
        g = gs[r_idx]
        CUDA.device!(r.dev) do
            CUDA.wait(p.stats_sent_ev, r.compute_stream)
            CUDA.launch(g.g_finish, r.compute_stream)
            CUDA.record(p.stats_free_ev, r.compute_stream)
        end
    end
    return nothing
end

function _dual_sync_step_states!(ranks::Tuple{DualRankState, DualRankState},
                                 dt::Float64, time::Float64, dx::Float64, disp::Float64,
                                 t_out::Float64, t_clip::Float64, u_max::Float64,
                                 iteration::Int, clip_output::Bool, cum_d4::Float64, next_dt::Float64)
    for r_idx in 1:2
        r = ranks[r_idx]
        st = r.step_state
        st.fh[F_DT] = dt
        st.fh[F_TIME] = time
        st.fh[F_DX] = dx
        st.fh[F_TOUT] = t_out
        st.fh[F_DISP] = disp
        st.fh[F_TCLIP] = t_clip
        st.fh[F_UMAX] = u_max
        st.ih[I_STOP] = STOP_NONE
        st.ih[I_PHASE] = GPUStepState.PHASE_DT_READY
        st.ih[I_ITER] = Int32(iteration)
        st.ih[I_CLIP_OUTPUT] = Int32(clip_output ? 1 : 0)
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                copyto!(st.raw_dev, st.raw_host)
                fill!(r.cum_d4_dev, cum_d4)
                fill!(r.next_dt_dev, next_dt)
            end
        end
    end
    return nothing
end

function _dual_batch_size(st::StepState, cum_d4::Float64, rebuild_limit::Float64,
                          halo_skin_trigger::Float64, t_out::Float64, kmax::Int)
    kmax <= 1 && return 1
    fh = st.fh
    dx = fh[F_DX]
    (dx >= rebuild_limit || cum_d4 >= halo_skin_trigger) && return 1
    d4 = fh[F_DISP]
    dt = fh[F_DT]
    rem_reb = min(rebuild_limit - dx, halo_skin_trigger - cum_d4)
    est_reb = d4 > 0.0 ? rem_reb / d4 : Inf
    est_out = dt > 0.0 ? (t_out - fh[F_TIME]) / dt : Inf
    est = min(est_reb, est_out)
    isfinite(est) || return kmax
    return clamp(floor(Int, est) + 1, 1, kmax)
end

# Global timestep & rebuild reduction across both GPUs (1 tiny 20-byte D2H per rank!).
function _dual_global_reduce!(ranks::Tuple{DualRankState{D, T}, DualRankState{D, T}},
                              use_cell_overflow::Bool, telemetry::DualSimTelemetry) where {D, T}
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                cell_ov = use_cell_overflow ? r.cl.cell_overflow : nothing
                @cuda threads=GPUReductions.REDUCE_THREADS blocks=1 dual_local_stats_kernel!(
                    r.local_stats_dev, r.red.partial, Int32(r.red.nblocks), r.pair_signal, cell_ov)
                GC.@preserve r begin
                    unsafe_copyto!(pointer(r.local_stats_host.arr), pointer(r.local_stats_dev), 5;
                        stream = r.compute_stream, async = true)
                end
                CUDA.record(r.stats_ready_ev, r.compute_stream)
            end
        end
    end
    for r_idx in 1:2
        CUDA.device!(ranks[r_idx].dev) do
            CUDA.synchronize(ranks[r_idx].stats_ready_ev)
        end
    end
    telemetry.step_readbacks += 1
    s1 = ranks[1].local_stats_host.arr
    s2 = ranks[2].local_stats_host.arr
    return (visc = max(s1[1], s2[1]),
            dt1 = min(s1[2], s2[2]),
            maxdisp = max(s1[3], s2[3]),
            pair_max = max(s1[4], s2[4]),
            ov = max(s1[5], s2[5]))
end

function _dual_compute_timestep(stats, SimKernel, SimConstants, legacy_timestep::Bool,
                                time::Float64, clip_output::Bool, clip_time::Float64)
    T = typeof(SimConstants.c₀)
    h = SimKernel.h
    c₀ = SimConstants.c₀
    acoustic = legacy_timestep ?
        (h / (c₀ + stats.visc)) :
        (h / (max(c₀, T(10) * stats.visc) + h * stats.pair_max))
    dt = Float64(SimConstants.CFL * min(stats.dt1, acoustic))
    if clip_output
        dt = min(dt, clip_time - time)
    end
    (isfinite(dt) && dt > 0.0) || error(
        "Dual-GPU computed nonfinite or nonpositive timestep dt=$dt " *
        "(visc=$(stats.visc), dt1=$(stats.dt1), pair_max=$(stats.pair_max)).")
    return dt
end

#---------------------------------------------------------------
# Host output stitching (owned particles only -> merged SimParticles)
#---------------------------------------------------------------

function _dual_gather_owned_to_host!(SimParticles::StructArray,
                                     ranks::Tuple{DualRankState{D, T, TP, I, G}, DualRankState{D, T, TP, I, G}},
                                     fields::Tuple, origin::SVector{D, Float64}) where {D, T, TP, I, G}
    n1, n2 = ranks[1].n_owned, ranks[2].n_owned
    n_total = n1 + n2
    length(SimParticles) == n_total ||
        throw(DimensionMismatch("Dual-GPU owned particle count ($n_total = $n1 + $n2) differs from host SimParticles ($(length(SimParticles)))"))

    need_ghosts = any(f -> f in (:GhostPoints, :GhostNormals), fields)
    # Gather owned particles into contiguous rank staging buffers on both GPUs in parallel,
    # then download into disjoint slices of `SimParticles` (1:n1 and n1+1:n_total).
    for r_idx in 1:2
        r = ranks[r_idx]
        n = r.n_owned
        n == 0 && continue
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                r.out_pos = _ensure_cuvec!(r.out_pos, n)
                @cuda threads=256 blocks=cld(n, 256) dual_pack_vec_kernel!(
                    r.out_pos, r.gpu.Position, r.owned_indices, Int32(n))
                if need_ghosts && !isempty(r.gpu.GhostPoints)
                    r.out_gp = _ensure_cuvec!(r.out_gp, n)
                    r.out_gn = _ensure_cuvec!(r.out_gn, n)
                    @cuda threads=256 blocks=cld(n, 256) dual_expand_owned_ghosts_kernel!(
                        r.out_gp, r.out_gn, r.gpu.GhostPoints, r.gpu.GhostNormals,
                        r.gpu.BoundarySlot, r.owned_indices, Int32(n))
                end
            end
        end
    end

    # Copy Position (unshifting origin back to world coordinates) and all requested fields.
    offsets = (0, n1)
    HostPosType = eltype(eltype(SimParticles.Position))
    for r_idx in 1:2
        r = ranks[r_idx]
        n = r.n_owned
        n == 0 && continue
        off = offsets[r_idx]
        CUDA.device!(r.dev) do
            CUDA.synchronize(r.compute_stream)
            # Position
            p_host = Array(view(r.out_pos, 1:n))
            dst_pos = SimParticles.Position
            if iszero(origin)
                @inbounds for k in 1:n
                    dst_pos[off + k] = SVector{D, HostPosType}(p_host[k])
                end
            else
                @inbounds for k in 1:n
                    dst_pos[off + k] = SVector{D, HostPosType}(SVector{D, Float64}(p_host[k]) + origin)
                end
            end

            for f in fields
                if f === :Velocity
                    r.out_vec = _ensure_cuvec!(r.out_vec, n)
                    CUDA.stream!(r.compute_stream) do
                        @cuda threads=256 blocks=cld(n, 256) dual_pack_vec_kernel!(
                            r.out_vec, r.gpu.Velocity, r.owned_indices, Int32(n))
                    end
                    CUDA.synchronize(r.compute_stream)
                    copyto!(SimParticles.Velocity, off + 1, Array(view(r.out_vec, 1:n)), 1, n)
                elseif f === :Density
                    r.out_scalar = _ensure_cuvec!(r.out_scalar, n)
                    CUDA.stream!(r.compute_stream) do
                        @cuda threads=256 blocks=cld(n, 256) dual_pack_vec_kernel!(
                            r.out_scalar, r.gpu.Density, r.owned_indices, Int32(n))
                    end
                    CUDA.synchronize(r.compute_stream)
                    copyto!(SimParticles.Density, off + 1, Array(view(r.out_scalar, 1:n)), 1, n)
                elseif f === :Pressure && hasproperty(SimParticles, :Pressure)
                    r.out_scalar = _ensure_cuvec!(r.out_scalar, n)
                    CUDA.stream!(r.compute_stream) do
                        @cuda threads=256 blocks=cld(n, 256) dual_pack_vec_kernel!(
                            r.out_scalar, r.sup.dρdtI, r.owned_indices, Int32(n))
                    end
                    CUDA.synchronize(r.compute_stream)
                    copyto!(SimParticles.Pressure, off + 1, Array(view(r.out_scalar, 1:n)), 1, n)
                elseif f === :Acceleration
                    r.out_vec = _ensure_cuvec!(r.out_vec, n)
                    CUDA.stream!(r.compute_stream) do
                        @cuda threads=256 blocks=cld(n, 256) dual_pack_vec_kernel!(
                            r.out_vec, r.gpu.Acceleration, r.owned_indices, Int32(n))
                    end
                    CUDA.synchronize(r.compute_stream)
                    copyto!(SimParticles.Acceleration, off + 1, Array(view(r.out_vec, 1:n)), 1, n)
                elseif f === :ID
                    r.out_id = _ensure_cuvec!(r.out_id, n)
                    CUDA.stream!(r.compute_stream) do
                        @cuda threads=256 blocks=cld(n, 256) dual_pack_vec_kernel!(
                            r.out_id, r.gpu.ID, r.owned_indices, Int32(n))
                    end
                    CUDA.synchronize(r.compute_stream)
                    ids_h = Array(view(r.out_id, 1:n))
                    dst_id = SimParticles.ID
                    @inbounds for k in 1:n
                        dst_id[off + k] = ids_h[k]
                    end
                elseif f === :Type
                    r.out_type = _ensure_cuvec!(r.out_type, n)
                    CUDA.stream!(r.compute_stream) do
                        @cuda threads=256 blocks=cld(n, 256) dual_pack_vec_kernel!(
                            r.out_type, r.gpu.Type, r.owned_indices, Int32(n))
                    end
                    CUDA.synchronize(r.compute_stream)
                    copyto!(SimParticles.Type, off + 1, Array(view(r.out_type, 1:n)), 1, n)
                elseif f === :GroupMarker
                    r.out_grp = _ensure_cuvec!(r.out_grp, n)
                    CUDA.stream!(r.compute_stream) do
                        @cuda threads=256 blocks=cld(n, 256) dual_pack_vec_kernel!(
                            r.out_grp, r.gpu.GroupMarker, r.owned_indices, Int32(n))
                    end
                    CUDA.synchronize(r.compute_stream)
                    grps_h = Array(view(r.out_grp, 1:n))
                    dst_grp = SimParticles.GroupMarker
                    @inbounds for k in 1:n
                        dst_grp[off + k] = grps_h[k]
                    end
                elseif f === :Kernel && !isempty(r.gpu.Kernel)
                    r.out_scalar = _ensure_cuvec!(r.out_scalar, n)
                    CUDA.stream!(r.compute_stream) do
                        @cuda threads=256 blocks=cld(n, 256) dual_pack_vec_kernel!(
                            r.out_scalar, r.gpu.Kernel, r.owned_indices, Int32(n))
                    end
                    CUDA.synchronize(r.compute_stream)
                    copyto!(SimParticles.Kernel, off + 1, Array(view(r.out_scalar, 1:n)), 1, n)
                elseif f === :KernelGradient && !isempty(r.gpu.KernelGradient)
                    r.out_vec = _ensure_cuvec!(r.out_vec, n)
                    CUDA.stream!(r.compute_stream) do
                        @cuda threads=256 blocks=cld(n, 256) dual_pack_vec_kernel!(
                            r.out_vec, r.gpu.KernelGradient, r.owned_indices, Int32(n))
                    end
                    CUDA.synchronize(r.compute_stream)
                    copyto!(SimParticles.KernelGradient, off + 1, Array(view(r.out_vec, 1:n)), 1, n)
                elseif f === :GhostPoints && !isempty(r.gpu.GhostPoints)
                    gp_h = Array(view(r.out_gp, 1:n))
                    dst_gp = SimParticles.GhostPoints
                    if iszero(origin)
                        @inbounds for k in 1:n
                            dst_gp[off + k] = SVector{D, HostPosType}(gp_h[k])
                        end
                    else
                        @inbounds for k in 1:n
                            v = gp_h[k]
                            dst_gp[off + k] = iszero(v) ? zero(SVector{D, HostPosType}) :
                                SVector{D, HostPosType}(SVector{D, Float64}(v) + origin)
                        end
                    end
                elseif f === :GhostNormals && !isempty(r.gpu.GhostNormals)
                    copyto!(SimParticles.GhostNormals, off + 1, Array(view(r.out_gn, 1:n)), 1, n)
                end
            end
        end
    end
    return nothing
end

#---------------------------------------------------------------
# Main Dual-GPU RunSimulation backend (`SPHCellList.run_dual_gpu`)
#---------------------------------------------------------------

function _validate_dual_gpu_run(SimDualGPU::DualGPUConfig, SimGeometry,
                                SimMetaData::SimulationMetaData{D, T, SMode, KMode, BMode, LMode},
                                SimParticles, SimTimeStepping, SimRigidBodyDynamics,
                                SimOpenBoundaries, SimDivergenceCleaning, SimDensityObserver,
                                SimStateSampling, SimOutputClipTimes, SimRotation, SimMotion) where {D, T, SMode, KMode, BMode, LMode}
    D in (2, 3) || throw(ArgumentError("DualGPU requires 2D or 3D simulation, got D=$D"))
    SimTimeStepping isa Union{SymplecticTimeStepping, SingleNeighborTimeStepping, ISPHTimeStepping} ||
        throw(ArgumentError("DualGPU currently supports SymplecticTimeStepping, SingleNeighborTimeStepping, and ISPHTimeStepping; got $(typeof(SimTimeStepping))"))
    SimMetaData.VariableResolution === nothing ||
        throw(ArgumentError("DualGPU cannot be combined with VariableResolution"))
    SimMetaData.Periodicity === nothing ||
        throw(ArgumentError("DualGPU does not yet support periodic boundaries"))
    !SimMetaData.GPUFixedGrid ||
        throw(ArgumentError("DualGPU does not yet support GPUFixedGrid"))
    !SimMetaData.GPUSparseGrid ||
        throw(ArgumentError("DualGPU currently requires the dense uniform cell grid (GPUSparseGrid = false)"))
    SimOpenBoundaries === nothing ||
        throw(ArgumentError("DualGPU does not yet support SimOpenBoundaries"))
    SimDivergenceCleaning === nothing ||
        throw(ArgumentError("DualGPU does not yet support SimDivergenceCleaning"))
    SimRigidBodyDynamics === nothing && !any(g -> g.Type == Floating || g.Floating !== nothing, SimGeometry) ||
        throw(ArgumentError("DualGPU does not yet support floating or native rigid bodies"))
    SimRotation === nothing && SimMotion === nothing ||
        throw(ArgumentError("DualGPU currently supports MotionDetails on SPHGeometry, not SimRotation/SimMotion"))
    SimDensityObserver === nothing ||
        throw(ArgumentError("DualGPU does not support SimDensityObserver"))
    SimStateSampling === nothing ||
        throw(ArgumentError("DualGPU does not yet support SimStateSampling"))
    SimOutputClipTimes === nothing ||
        throw(ArgumentError("DualGPU does not yet support SimOutputClipTimes"))
    SimMetaData.GPUTimestepDiagnosticsEvery == 0 ||
        throw(ArgumentError("DualGPU does not yet support GPUTimestepDiagnosticsEvery"))
    validate_shifting(SMode, SimTimeStepping, nothing)
    return nothing
end

function SPHCellList.run_dual_gpu(;
        SimDualGPU::DualGPUConfig,
        SimGeometry, SimMetaData, SimConstants, SimKernel, SimLogger, SimParticles,
        SimViscosity, SimDensityDiffusion, SimTimeStepping, ParticleNormalsPath = nothing,
        SimMeasurements = nothing, SimExternalForces = nothing, SimRigidBodyDynamics = nothing,
        SimOpenBoundaries = nothing, SimDamping = nothing, SimDivergenceCleaning = nothing,
        SimDensityObserver = nothing, SimStateSampling = nothing, SimOutputClipTimes = nothing,
        SimRotation = nothing, SimMotion = nothing,
        ParaviewPressureRange = nothing, SimL2Policy = nothing,
        SimLiveViewer = nothing, SimRestart = nothing)

    Dimensions, FloatType, SMode, KMode, BMode, LMode = typeof(SimMetaData).parameters
    is_isph = SimTimeStepping isa ISPHTimeStepping
    if is_isph && !hasproperty(SimParticles, :Pressure)
        SimParticles = StructArray(merge(components(SimParticles), (; Pressure = zeros(FloatType, length(SimParticles)))))
    end
    if SimRestart !== nothing
        checkpoint = SimRestart isa AbstractString ? load_restart_checkpoint(SimRestart) : SimRestart
        prepare_restart!(SimParticles, SimMetaData, checkpoint;
            SimConstants, SimKernel, SimViscosity, SimDensityDiffusion, SimTimeStepping)
    end
    SimLiveViewer = resolve_live_viewer(SimLiveViewer)
    _validate_dual_gpu_run(SimDualGPU, SimGeometry, SimMetaData, SimParticles, SimTimeStepping,
        SimRigidBodyDynamics, SimOpenBoundaries, SimDivergenceCleaning, SimDensityObserver,
        SimStateSampling, SimOutputClipTimes, SimRotation, SimMotion)

    dev_info = _resolve_dual_devices(SimDualGPU)
    dev0, dev1 = dev_info.devs
    ctx0, ctx1 = dev_info.ctxs
    transfer_mode = dev_info.transfer_mode

    SimulationLoggerConfiguration.start_runtime!(SimLogger, SimMetaData.TotalTime)
    initial_time = Float64(SimMetaData.TotalTime)
    initial_steps = Int(SimMetaData.Iteration)
    HourGlass = SimMetaData.HourGlass
    SimMetaData.TimeSteppingMode = SimTimeStepping
    StoreLogOutput = LMode === StoreLog
    PositionType = position_float_type(SimMetaData)
    HostPositionType = host_position_float_type(SimMetaData)
    NumberOfPoints = length(SimParticles)::Int
    UseMDBC = BMode !== NoMDBC
    boundary_mode = BMode()
    cloned_boundary = BMode <: ClonedPressureBoundary
    no_penetration = BMode === UpdatedMDBCNoPenetration
    free_slip_contact = BMode === FreeSlipMDBCNoPenetration
    SingleNeighbor = SimTimeStepping isa SingleNeighborTimeStepping
    FlagKernel = Val(KMode === StoreKernelOutput)
    FlagShift = Val((SMode <: PlanarShifting || SMode <: ConsistentShifting) ? SMode : false)
    need_grad_c = (SMode !== NoShifting) || SimMetaData.GPUTensileInstabilityControl
    need_div_r = SMode === ShiftingMode && false # kept false; true only for old Bool shifting
    consistent_shift = SMode <: ConsistentShifting
    antuono = SimDensityDiffusion isa AntuonoDensityDiffusion

    # Load mDBC boundary normals onto host particles (identical to single-GPU RunSimulation).
    if UseMDBC
        if ParticleNormalsPath === nothing
            all(geom -> !is_pressure_boundary(geom.Type) ||
                (hasproperty(geom.Particles, :GhostPoints) &&
                 hasproperty(geom.Particles, :GhostNormals)), SimGeometry) ||
                throw(ArgumentError("$(BMode) requires ParticleNormalsPath or geometry ghost fields."))
        else
            points, ghosts, normals = LoadBoundaryNormals(Val(Dimensions), HostPositionType, ParticleNormalsPath)
            if all(geom -> isempty(geom.CSVFile), SimGeometry)
                tol = Float64(SimConstants.dx) * 1e-3
                key(x) = ntuple(d -> round(Int, x[d] / tol), Dimensions)
                lookup = Dict(key(x) => i for (i, x) in enumerate(points))
                for i in eachindex(SimParticles.Position)
                    is_pressure_boundary(SimParticles.Type[i]) || continue
                    j = get(lookup, key(SimParticles.Position[i]), 0)
                    j > 0 || error("Boundary normals do not match generated particles.")
                    SimParticles.GhostPoints[i] = ghosts[j]
                    SimParticles.GhostNormals[i] = normals[j]
                end
            else
                for i in eachindex(ghosts)
                    SimParticles.GhostPoints[i] = ghosts[i]
                    SimParticles.GhostNormals[i] = normals[i]
                end
            end
        end
        if cloned_boundary
            for i in eachindex(SimParticles.Type)
                is_pressure_boundary(SimParticles.Type[i]) || continue
                normal = SimParticles.GhostNormals[i]
                ghost = SimParticles.GhostPoints[i]
                all(isfinite, normal) && norm(normal) > zero(FloatType) && all(isfinite, ghost) && !iszero(ghost) ||
                    error("$(BMode) requires a finite nonzero normal and ghost point for every wall particle (particle $i).")
            end
        end
    end

    output_vars = resolve_output_variables!(SimMetaData)
    function _device_fields_for(vars)
        fs = Symbol[]
        for v in vars
            sym = Symbol(v)
            if sym === :Pressure
                if is_isph
                    push!(fs, :Pressure)
                else
                    push!(fs, :Density)
                    cloned_boundary && push!(fs, :Type)
                end
            else
                push!(fs, sym)
            end
        end
        return unique!(fs)
    end
    measurement_raw = SimMeasurements === nothing || !has_measurements(SimMeasurements) ?
        Symbol[] : required_particle_fields(SimMeasurements)
    download_fields = Tuple(_device_fields_for(vcat(Symbol.(output_vars), measurement_raw)))
    if SimLiveViewer !== nothing
        lv_req = is_isph ? [:Velocity, :Density, :Pressure, :Type, :GroupMarker] : [:Velocity, :Density, :Type, :GroupMarker]
        download_fields = Tuple(unique(vcat(collect(download_fields), lv_req)))
    end
    all_final_fields = Tuple(unique(vcat(
        [:Velocity, :Density, :ID, :Type, :GroupMarker, :Acceleration],
        is_isph ? [:Pressure] : Symbol[],
        KMode === StoreKernelOutput ? [:Kernel, :KernelGradient] : Symbol[],
        UseMDBC ? [:GhostPoints, :GhostNormals] : Symbol[],
    )))

    # Shared coordinate origin across BOTH GPUs.
    use_origin_shift = origin_shift_enabled(SimMetaData)
    origin = use_origin_shift ? compute_position_origin(SimParticles.Position) : zero(SVector{Dimensions, Float64})
    damping = prepare_damping(SimDamping, Val(Dimensions))
    device_damping = shift_damping(damping, origin)

    # Resolve split axis & initial cut (in shifted device coordinates).
    split_axis, cut_dev = _choose_initial_split(SimParticles, SimKernel, origin, SimDualGPU)
    initial_cut_world = cut_dev + origin[split_axis]

    # Resolve GPU execution options cleanly (matching single-GPU configuration semantics).
    base_cfg = effective_configuration(SimMetaData, SimKernel, SimDensityDiffusion, SimViscosity;
        particle_count = cld(NumberOfPoints, 2))
    eff = base_cfg.effective
    has_motion_details = any(g -> g.Motion !== nothing, SimGeometry) && any(==(Moving), SimParticles.Type)
    motion_stub = (; active = has_motion_details)
    ext_stub = SimExternalForces === nothing ? () : (SimExternalForces,)
    fuse_predictor = !is_isph && predictor_fusion_enabled(SimMetaData;
        motion = motion_stub, floating = nothing, external_forces = ext_stub,
        rotation = nothing, open_boundary = nothing, divergence_cleaning = nothing,
        symmetric_interactions = false, lanes = eff.lanes_per_particle, kernel = SimKernel)
    fuse_corrector = !is_isph && corrector_fusion_enabled(SimMetaData;
        motion = motion_stub, floating = nothing, external_forces = ext_stub,
        rotation = nothing, open_boundary = nothing, damping = device_damping,
        divergence_cleaning = nothing, density_observer = nothing, diagnostics = nothing,
        symmetric_interactions = false, lanes = eff.lanes_per_particle, kernel = SimKernel)
    use_graph = !is_isph && SimMetaData.GPUUseGraph && !SimMetaData.GPUSyncTimers && !antuono && !consistent_shift
    kmax = SimMetaData.GPUSyncTimers ? 1 : max(1, SimMetaData.GPUMaxStepsPerSync)

    dual_fallbacks = NamedTuple[base_cfg.fallbacks...]
    for (opt, req, eff_v) in (
            (:GPUSymmetricInteractions, SimMetaData.GPUSymmetricInteractions, false),
            (:GPUFusePredictor, SimMetaData.GPUFusePredictor, fuse_predictor),
            (:GPUFuseCorrector, SimMetaData.GPUFuseCorrector, fuse_corrector),
            (:GPUUseGraph, SimMetaData.GPUUseGraph, use_graph))
        req == eff_v || push!(dual_fallbacks, (; option = opt, requested = req, effective = eff_v, reason = :dual_gpu_backend))
    end

    pack_pos4 = !is_isph && canonical_pos4_enabled(SimMetaData)
    pack_vr = !is_isph && canonical_vel_rho_enabled(SimMetaData)
    pack_vrp = !is_isph && canonical_vel_rho_p_enabled(SimMetaData)
    use_pos_cells = !is_isph && PositionType !== FloatType
    partitioned = SimMetaData.GPUPartitionedCellList &&
        !(Dimensions == 2 && BMode === NoMDBC && SimMetaData.GPUBoundaryForces && !is_isph)
    cache_fields = !is_isph && SimMetaData.GPUCacheInteractionFields
    deterministic = SimMetaData.GPUDeterministicSort
    use_sph_clip = eff.spherical_row_clip
    use_net_disp_rebuild = eff.net_displacement_rebuild
    use_cell_overflow = use_sph_clip || use_net_disp_rebuild
    rebuild_skin = FloatType(eff.rebuild_skin)
    rebuild_limit = SimKernel.h
    # Halo skin guarantees static halo membership across a full cell-list rebuild cycle
    # (`cumulative_d4 < halo_skin_trigger`, plus `0.25 h` margin for the triggering step).
    halo_skin_trigger = Float64(SimDualGPU.halo_skin_factor) * Float64(SimKernel.h)
    halo_skin_actual = halo_skin_trigger + 0.25 * Float64(SimKernel.h)

    stationary_walls = !any(g -> g.Motion !== nothing, SimGeometry) &&
        all(i -> SimParticles.Type[i] == Fluid || (SimParticles.Type[i] == Fixed && iszero(SimParticles.Velocity[i])),
            eachindex(SimParticles.Type))

    # Compact device metadata types (identical to single-GPU GPUCompactBuffers).
    id_type = SimMetaData.GPUCompactBuffers && NumberOfPoints <= typemax(Int32) &&
        all(id -> 0 <= id <= typemax(Int32), SimParticles.ID) ? Int32 : eltype(SimParticles.ID)
    grp_type = SimMetaData.GPUCompactBuffers &&
        all(g -> g <= typemax(UInt16), SimParticles.GroupMarker) ? UInt16 : eltype(SimParticles.GroupMarker)

    alloc_opts = (; pack_pos4, pack_vr, pack_vrp, use_pos_cells, use_mdbc = UseMDBC,
                    cloned_boundary, no_penetration, free_slip_contact, store_kernel = KMode === StoreKernelOutput,
                    need_grad_c, need_div_r, cache_fields, consistent_shift, antuono, deterministic)

    inter_opts = (;
        threads = SimMetaData.GPUInteractionThreads,
        lanes = Val(eff.lanes_per_particle),
        bforces = Val(SimMetaData.GPUBoundaryForces),
        radial = Val(eff.radial_interactions),
        scalar_sps = Val(eff.scalar_sps_viscosity),
        preload_types = Val(eff.preload_interaction_types),
        always_inline = eff.interaction_always_inline,
        fastmath = eff.interaction_fastmath,
        short_row_bit_walk = Val(eff.short_row_bit_walk),
        mdbc_threads = eff.mdbc_threads === nothing ? SimMetaData.GPUInteractionThreads : eff.mdbc_threads,
        mdbc_lanes = Val(eff.mdbc_lanes_per_ghost === nothing ? 1 : eff.mdbc_lanes_per_ghost),
        stationary_walls,
        use_cell_overflow,
        sph_clip = Val(use_sph_clip),
        tic = Val(eff.tensile_instability_control),
        overlap_communication = SimDualGPU.overlap_communication,
    )

    # Partition initial host particles by `cut_dev` into Rank 1 (`x[axis] < cut_dev`) and Rank 2 (`x[axis] >= cut_dev`).
    GPType = UseMDBC ? SVector{Dimensions, PositionType} : Nothing
    GNType = UseMDBC ? SVector{Dimensions, FloatType} : Nothing
    SVType = consistent_shift ? SVector{Dimensions, FloatType} : Nothing
    COType = (no_penetration || free_slip_contact) ? SVector{Dimensions, FloatType} : Nothing
    RecT = DualParticleRecord{Dimensions, FloatType, PositionType, id_type, grp_type, GPType, GNType, SVType}
    BStateT = HaloBoundaryState{Dimensions, FloatType, COType}
    recs1 = RecT[]
    recs2 = RecT[]
    sizehint!(recs1, cld(NumberOfPoints, 2) + 64)
    sizehint!(recs2, cld(NumberOfPoints, 2) + 64)
    has_host_gp = hasproperty(SimParticles, :GhostPoints)
    has_host_gn = hasproperty(SimParticles, :GhostNormals)
    cut_tp = PositionType(cut_dev)
    @inbounds for i in 1:NumberOfPoints
        x_dev = SVector{Dimensions, PositionType}(SVector{Dimensions, Float64}(SimParticles.Position[i]) - origin)
        v = SVector{Dimensions, FloatType}(SimParticles.Velocity[i])
        ρ = FloatType(SimParticles.Density[i])
        a = SVector{Dimensions, FloatType}(SimParticles.Acceleration[i])
        pid = id_type(SimParticles.ID[i])
        pt = SimParticles.Type[i]
        grp = grp_type(SimParticles.GroupMarker[i])
        gp = if !UseMDBC
            nothing
        elseif has_host_gp && !iszero(SimParticles.GhostPoints[i])
            SVector{Dimensions, PositionType}(SVector{Dimensions, Float64}(SimParticles.GhostPoints[i]) - origin)
        else
            zero(SVector{Dimensions, PositionType})
        end
        gn = !UseMDBC ? nothing : (has_host_gn ? SVector{Dimensions, FloatType}(SimParticles.GhostNormals[i]) : zero(SVector{Dimensions, FloatType}))
        sv = consistent_shift ? zero(SVector{Dimensions, FloatType}) : nothing
        init_drho_or_p = (is_isph && hasproperty(SimParticles, :Pressure)) ? FloatType(SimParticles.Pressure[i]) : zero(FloatType)
        rec = RecT(x_dev, v, ρ, a, init_drho_or_p, pid, pt, grp, gp, gn, sv)
        if x_dev[split_axis] < cut_tp
            push!(recs1, rec)
        else
            push!(recs2, rec)
        end
    end

    # Allocate both rank states on their respective CUDA devices!
    ranks = @timeit HourGlass "00a Dual-GPU Setup & Upload" begin
        # Create streams and events in each rank's own device context first.
        streams = ntuple(2) do r_idx
            CUDA.device!(dev_info.devs[r_idx]) do
                (CuStream(; flags = CUDA.STREAM_NON_BLOCKING),
                 CuStream(; flags = CUDA.STREAM_NON_BLOCKING))
            end
        end
        rank_events = ntuple(2) do r_idx
            CUDA.device!(dev_info.devs[r_idx]) do
                (CuEvent(CUDA.EVENT_DISABLE_TIMING),
                 CuEvent(CUDA.EVENT_DISABLE_TIMING),
                 CuEvent(CUDA.EVENT_DISABLE_TIMING),
                 CuEvent(CUDA.EVENT_DISABLE_TIMING),
                 CuEvent(CUDA.EVENT_DISABLE_TIMING),
                 CuEvent(CUDA.EVENT_DISABLE_TIMING))
            end
        end
        # `host_buf_free_ev[r]` and `stats_free_ev[r]` are recorded on `peer`'s streams -> create in `peer`'s context!
        peer_free_evs = ntuple(2) do r_idx
            CUDA.device!(dev_info.devs[3 - r_idx]) do
                (CuEvent(CUDA.EVENT_DISABLE_TIMING),
                 CuEvent(CUDA.EVENT_DISABLE_TIMING))
            end
        end

        init_counts = (length(recs1), length(recs2))
        init_ghosts = UseMDBC ? (
            count(r -> !iszero(r.ghost_point), recs1),
            count(r -> !iszero(r.ghost_point), recs2),
        ) : (0, 0)
        ntuple(2) do r_idx
            dev = dev_info.devs[r_idx]
            ctx = dev_info.ctxs[r_idx]
            CUDA.device!(dev) do
                est_n = max(64, ceil(Int, SimDualGPU.capacity_headroom * init_counts[r_idx]) + 512)
                est_g = UseMDBC ? max(32, ceil(Int, SimDualGPU.capacity_headroom * init_ghosts[r_idx]) + 64) : 0
                backing = _allocate_rank_backing(Val(Dimensions), FloatType, PositionType, id_type, grp_type,
                    est_n, est_g; alloc_opts...)
                cl = CellListWorkspace{Dimensions, PositionType}(est_n;
                    reach = SimMetaData.GPUCellSubdivision, x_reach = SimMetaData.GPUXCellSubdivision,
                    max_cells = SimMetaData.GPUMaxCells, deterministic, partitioned, sparse = false)
                red = ReductionWorkspace{SVector{3, FloatType}}(est_n)
                ps = SimMetaData.GPULegacyTimestep ? nothing : CUDA.zeros(FloatType, 1)
                mot = MotionArrays(SimGeometry, SimParticles)
                ext = prepare_external_forces(SimExternalForces, SimParticles, Val(Dimensions), FloatType; origin)
                st = StepState{FloatType}(; time = initial_time, iteration = initial_steps, dx = zero(FloatType))
                cstream, kstream = streams[r_idx]
                ev_pr, ev_sd, ev_hr, ev_ud, ev_sr, ev_ss = rank_events[r_idx]
                ev_hbf, ev_sf = peer_free_evs[r_idx]
                DualRankState{Dimensions, FloatType, PositionType, id_type, grp_type, RecT, BStateT}(
                    r_idx, dev, ctx, cstream, kstream,
                    ev_pr, ev_sd, ev_hr, ev_ud, ev_sr, ev_ss, ev_hbf, ev_sf,
                    backing, nothing, nothing, cl, red, ps, mot, ext, device_damping,
                    st, CUDA.zeros(Float64, 1), CUDA.zeros(Float64, 1),
                    CUDA.zeros(FloatType, 5), PortableHostBuffer{FloatType}(5),
                    CUDA.zeros(SVector{4, FloatType}, fuse_corrector ? max(1, cld(est_n * eff.lanes_per_particle, SimMetaData.GPUInteractionThreads) + 4) : 1),
                    0, 0, nothing,
                    0, 0, 0, 0, 0, 0, 0, 0, 0,
                    CuVector{Int32}(undef, 0), CuVector{Int32}(undef, 0), CuVector{Int32}(undef, 0),
                    CuVector{Int32}(undef, 0), CuVector{Int32}(undef, 0),
                    CuVector{Int32}(undef, 1), CuVector{Int32}(undef, 1),
                    CuVector{Int32}(undef, 1), CuVector{Int32}(undef, 1),
                    CuVector{HaloStateRecord{Dimensions, FloatType, PositionType}}(undef, 1),
                    CuVector{HaloStateRecord{Dimensions, FloatType, PositionType}}(undef, 1),
                    CuVector{FloatType}(undef, 1), CuVector{FloatType}(undef, 1),
                    CuVector{BStateT}(undef, 1),
                    CuVector{BStateT}(undef, 1),
                    CuVector{SVector{Dimensions, FloatType}}(undef, 1),
                    CuVector{SVector{Dimensions, FloatType}}(undef, 1),
                    CuVector{RecT}(undef, 1),
                    CuVector{RecT}(undef, 1), CuVector{RecT}(undef, 1),
                    CuVector{RecT}(undef, 1), CuVector{RecT}(undef, 1),
                    CuVector{Int32}(undef, 1), CuVector{Int32}(undef, 1),
                    CuVector{Int32}(undef, 1), CuVector{Int32}(undef, 1), CuVector{Int32}(undef, 1),
                    CUDA.zeros(Int32, 4), CUDA.zeros(UInt32, 1), CUDA.zeros(Int32, 1),
                    CUDA.zeros(FloatType, 5), PortableHostBuffer{FloatType}(5),
                    PortableHostBuffer{HaloStateRecord{Dimensions, FloatType, PositionType}}(0),
                    PortableHostBuffer{FloatType}(0),
                    PortableHostBuffer{BStateT}(0),
                    PortableHostBuffer{SVector{Dimensions, FloatType}}(0),
                    PortableHostBuffer{RecT}(0),
                    CuVector{Int32}(undef, 1),
                    CuVector{SVector{Dimensions, PositionType}}(undef, 1),
                    CuVector{SVector{Dimensions, FloatType}}(undef, 1),
                    CuVector{FloatType}(undef, 1),
                    CuVector{id_type}(undef, 1),
                    CuVector{ParticleType}(undef, 1),
                    CuVector{grp_type}(undef, 1),
                    CuVector{SVector{Dimensions, PositionType}}(undef, 1),
                    CuVector{SVector{Dimensions, FloatType}}(undef, 1),
                    0, 0,
                )
            end
        end
    end

    telemetry = DualSimTelemetry(0, 0, 0, 0, 0, 0, 0, 0, 0, nothing, 0)
    resolved_config = merge(base_cfg, (;
        effective = merge(eff, (;
            origin_shift = use_origin_shift,
            pair_coordinates = resolve_pair_coordinates(eff.pair_coordinates, use_origin_shift),
            interaction_kernel = :interaction_kernel!,
            symmetric_interactions = false,
            fuse_predictor,
            fuse_corrector,
            use_graph,
            max_steps_per_sync = kmax,
            partitioned_cell_list = partitioned,
            pack_vel_rho = pack_vr,
            pack_vel_rho_p = pack_vrp,
            pack_position = pack_pos4,
            spherical_row_clip = use_sph_clip,
            net_displacement_rebuild = use_net_disp_rebuild,
            sparse_grid = false,
            dual_gpu = (;
                devices = dev_info.ordinals,
                device_names = dev_info.names,
                same_device = dev_info.same_device,
                peer_access = dev_info.peer_access,
                transfer_mode,
                split_axis,
                initial_cut = initial_cut_world,
                overlap_communication = SimDualGPU.overlap_communication,
                rebalance_every = SimDualGPU.rebalance_every,
                rebalance_threshold = SimDualGPU.rebalance_threshold,
                halo_skin_factor = SimDualGPU.halo_skin_factor),
        )),
        fallbacks = Tuple(dual_fallbacks),
    ))

    paraview_pressure_range = ParaviewPressureRange === nothing ?
        OpenExternalPrograms.hydrostatic_pressure_range(SimParticles, SimConstants) :
        ParaviewPressureRange

    sim_metadata_json = build_simulation_metadata_json(
        SimGeometry, SimMetaData, SimConstants, SimKernel, SimParticles,
        SimViscosity, SimDensityDiffusion, SimTimeStepping;
        configuration = resolved_config,
        damping = damping,
        paraview_pressure_range = paraview_pressure_range,
        output_vars = Vector{String}(SimMetaData.OutputVariables),
    )

    output = SetupVTKOutput(
        SimMetaData, SimParticles, SimKernel, Dimensions;
        measurements = SimMeasurements, fluid_type = Fluid,
        constants = SimConstants, damping,
        on_measurement_sample = SimLiveViewer === nothing ? nothing :
            (t, mw) -> publish_measurement_sample!(SimLiveViewer, t, mw),
        simulation_metadata = sim_metadata_json,
    )

    export_scale = typeof(SimKernel.H⁻¹)(SimMetaData.GPUCellSubdivision) * SimKernel.H⁻¹
    grid_schedule = GridExportSchedule(SimMetaData.GridOutputTimes, initial_time, Float64(SimMetaData.SimulationTime))
    grid_cells_scratch = CartesianIndex{Dimensions}[]
    grid_cells_seen = Set{CartesianIndex{Dimensions}}()

    if StoreLogOutput
        log_effective_configuration(SimLogger, resolved_config; phase = "startup, Dual-GPU resolved before launches")
        InitializeLogger(SimLogger, SimConstants, SimMetaData, SimKernel, SimViscosity,
            SimDensityDiffusion, SimGeometry, SimParticles)
        with_logger(SimLogger.Logger) do
            @info "Dual-GPU configuration" devices = dev_info.ordinals device_names = dev_info.names transfer_mode = transfer_mode peer_access = dev_info.peer_access split_axis = split_axis initial_cut = initial_cut_world initial_owned = (length(recs1), length(recs2)) overlap = SimDualGPU.overlap_communication rebalance_every = SimDualGPU.rebalance_every
        end
        LogStep(SimLogger, SimMetaData, HourGlass)
        SimMetaData.StepsTakenForLastOutput = SimMetaData.Iteration
    end

    if SimLiveViewer !== nothing
        begin_simulation!(SimLiveViewer, SimGeometry, SimMetaData, SimConstants, SimKernel,
            SimParticles, SimViscosity, SimDensityDiffusion, SimTimeStepping;
            configuration = resolved_config, damping, paraview_pressure_range,
            output_vars = output.variable_names,
            measurement_writer = output.measurement_writer)
    end

    # Write initial frame (t = initial_time), matching single-GPU OutputIterationCounter semantics.
    output_offset = SPHCellList._initial_output_offset(SimMetaData.OutputTimes, initial_time)
    SimMetaData.OutputIterationCounter = 1 + output_offset
    write_time = 0.0
    output_frames = 1
    frame_counter = 1
    t_write0 = time()
    output.save_particles(frame_counter)
    init_grid_cells = nothing
    if SimMetaData.ExportGridCells
        output.save_grid(frame_counter, CartesianIndex{Dimensions}[], SimParticles)
        if grid_export_due(grid_schedule, initial_time)
            advance_grid_export!(grid_schedule, initial_time)
        end
        if SimLiveViewer !== nothing
            init_grid_cells = occupied_cells_host(SimParticles.Position, export_scale, grid_cells_scratch, grid_cells_seen)
        end
    end
    write_time += time() - t_write0
    if SimLiveViewer !== nothing
        publish_host_frame!(SimLiveViewer, SimParticles;
            frame_index = frame_counter, iteration = Int(SimMetaData.Iteration),
            sim_time = Float64(SimMetaData.TotalTime), dt = Float64(SimMetaData.CurrentTimeStep),
            wall_time = SimulationLoggerConfiguration.elapsed_wall_time(SimLogger),
            grid_cells = init_grid_cells)
    end

    # Initial dual-GPU build (upload owned -> halo exchange -> local cell lists -> interior/interface split).
    @timeit HourGlass "02a Dual-GPU Initial Build" _dual_rebuild_and_migrate!(
        ranks, cut_dev, split_axis, SimKernel, SimConstants, boundary_mode,
        halo_skin_actual, transfer_mode, origin, alloc_opts, telemetry;
        initial_owned = (recs1, recs2),
        threads_i = SimMetaData.GPUInteractionThreads,
        K_i = eff.lanes_per_particle, fuse_corrector)

    # Compute initial derivative (for SingleNeighbor, external forces, or pairwise signal) & initial timestep!
    sim_time = initial_time
    iteration = initial_steps
    isph_diag = nothing
    u_max = 0.0
    dx_accum = 0.0
    disp_last = 0.0
    cumulative_d4 = 0.0
    rebuild_count = 1
    run_status = "finished"
    next_unclipped_dt = 0.0
    current_dt = 0.0
    halo_accepted_fresh = true
    if !is_isph
        init_step = HostStep(zero(FloatType), sim_time, zero(FloatType))
        need_init_deriv = SingleNeighbor || SimExternalForces !== nothing || !SimMetaData.GPULegacyTimestep
        if need_init_deriv
            @timeit HourGlass "00b Dual-GPU Initial Derivative" _dual_evaluate_forces!(
                ranks, false, init_step, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                FlagKernel, FlagShift, boundary_mode, inter_opts, transfer_mode, telemetry;
                exchange_state = false, run_mdbc = UseMDBC,
                include_gravity = Val(true), collect_pair_signal = !SimMetaData.GPULegacyTimestep)
        end
        # Initial reduction over owned particles on both GPUs.
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    launch_step_reduction!(r.red, r.gpu.Position, r.gpu.Velocity, r.gpu.Acceleration,
                        r.gpu.Position, SimKernel; pair_signal = r.pair_signal,
                        target_indices = r.owned_indices)
                end
            end
        end
        init_stats = _dual_global_reduce!(ranks, use_cell_overflow, telemetry)
        u_max = SimMetaData.GPULegacyTimestep ? 0.0 : Float64(init_stats.visc)

        # Compute first step's unclipped dt.
        first_deadline = Float64(next_output_time(SimMetaData))
        next_unclipped_dt = _dual_compute_timestep(init_stats, SimKernel, SimConstants,
            SimMetaData.GPULegacyTimestep, sim_time, false, first_deadline)
        current_dt = SimMetaData.GPUClipTimeStepToOutput ? min(next_unclipped_dt, first_deadline - sim_time) : next_unclipped_dt
        SimMetaData.CurrentTimeStep = FloatType(current_dt)
    end

    # Exact per-step halo byte accounting helper for multi-step batches.
    rec_state_bytes = sizeof(HaloStateRecord{Dimensions, FloatType, PositionType})
    wall_rec_bytes = cloned_boundary ? sizeof(BStateT) : sizeof(FloatType)
    vec_rec_bytes = sizeof(SVector{Dimensions, FloatType})
    function _record_batch_halo_telemetry!(n_steps::Int, skipped_first_accepted::Bool)
        n_steps <= 0 && return nothing
        ns = ranks[1].n_send + ranks[2].n_send
        nw = ranks[1].n_send_walls + ranks[2].n_send_walls
        if ns > 0
            s1_exchanges = (!SingleNeighbor || UseMDBC) ? (skipped_first_accepted ? max(0, n_steps - 1) : n_steps) : 0
            s2_exchanges = n_steps
            telemetry.halo_exchanges += s1_exchanges + s2_exchanges
            telemetry.total_halo_bytes += (s1_exchanges + s2_exchanges) * ns * rec_state_bytes
            if consistent_shift
                telemetry.total_halo_bytes += (SingleNeighbor ? n_steps : 2 * n_steps) * ns * vec_rec_bytes
            end
            if antuono
                telemetry.total_halo_bytes += (SingleNeighbor ? n_steps : 2 * n_steps) * ns * vec_rec_bytes
            end
        end
        if UseMDBC && nw > 0
            w_stages = cloned_boundary ? 2 : 1
            telemetry.total_halo_bytes += n_steps * w_stages * nw * wall_rec_bytes
        end
        return nothing
    end

    dev_mem = (0, 0)
    host_mem = 0
    fluid_counts = (0, 0)
    try
        if is_isph
            isph_res = _run_dual_gpu_isph_loop!(
                ranks, SimDualGPU, SimMetaData, SimConstants, SimKernel, SimLogger, SimParticles,
                SimViscosity, SimTimeStepping, boundary_mode, inter_opts, alloc_opts,
                transfer_mode, origin, split_axis, cut_dev, halo_skin_actual,
                output, grid_schedule, export_scale, grid_cells_scratch, grid_cells_seen,
                download_fields, all_final_fields, telemetry, StoreLogOutput, SimLiveViewer,
            )
            sim_time = isph_res.sim_time
            iteration = isph_res.iteration
            cut_dev = isph_res.cut_dev
            output_frames = isph_res.output_frames
            write_time += isph_res.write_time
            run_status = isph_res.run_status
            isph_diag = isph_res.isph_diag
        else
        while !GPUStepState.output_time_reached(sim_time, Float64(SimMetaData.SimulationTime), SimMetaData.GPUClipTimeStepToOutput)
            if SimLiveViewer !== nothing && !wait_for_live_step!(SimLiveViewer)
                run_status = "cancelled"
                break
            end
            t_out = Float64(next_output_time(SimMetaData))
            clip_out = SimMetaData.GPUClipTimeStepToOutput
            dt_start = clip_out ? min(next_unclipped_dt, t_out - sim_time) : next_unclipped_dt
            _dual_sync_step_states!(ranks, dt_start, sim_time, dx_accum, disp_last,
                t_out, t_out, u_max, iteration, clip_out, cumulative_d4, next_unclipped_dt)

            # Advance steps in K-step zero-sync batches until reaching `t_out`.
            @timeit HourGlass "00 Dual-GPU SimulationLoop" while true
                st1 = ranks[1].step_state
                K = _dual_batch_size(st1, cumulative_d4, Float64(rebuild_limit), halo_skin_trigger, t_out, kmax)
                iter_before = iteration
                skipped_first_accepted = false

                if halo_accepted_fresh
                    # Warm step 1 right after startup/rebuild: skips redundant accepted halo exchange
                    # AND compiles every kernel specialization outside CUDA graph capture!
                    @timeit HourGlass "03 Dual-GPU Direct Step" _dual_enqueue_one_step_direct!(
                        ranks, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                        FlagKernel, FlagShift, boundary_mode, inter_opts, transfer_mode, telemetry;
                        exchange_accepted = false, SingleNeighbor, UseMDBC, cloned_boundary,
                        fuse_predictor, fuse_corrector, cache_final = cache_fields,
                        legacy_timestep = SimMetaData.GPULegacyTimestep, use_net_disp_rebuild,
                        rebuild_limit, rebuild_skin, halo_skin_trigger)
                    telemetry.direct_batches += 1
                    halo_accepted_fresh = false
                    skipped_first_accepted = true

                    # Capture steady-state per-phase CUDA graphs once per rebuild if more steps remain!
                    if K > 1
                        if use_graph && ranks[1].graphs === nothing
                            @timeit HourGlass "03a Dual-GPU Capture Graphs" _dual_capture_step_graphs!(
                                ranks, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                FlagKernel, FlagShift, boundary_mode, inter_opts, transfer_mode, telemetry;
                                SingleNeighbor, UseMDBC, cloned_boundary, fuse_predictor, fuse_corrector,
                                cache_final = cache_fields, legacy_timestep = SimMetaData.GPULegacyTimestep,
                                use_net_disp_rebuild, rebuild_limit, rebuild_skin, halo_skin_trigger)
                        end
                        if use_graph && ranks[1].graphs !== nothing
                            @timeit HourGlass "03b Dual-GPU Graph Batch" begin
                                for _ in 2:K
                                    _dual_launch_step_graphs!(ranks, transfer_mode)
                                end
                                telemetry.graph_batches += 1
                            end
                        else
                            @timeit HourGlass "03 Dual-GPU Direct Batch" begin
                                for _ in 2:K
                                    _dual_enqueue_one_step_direct!(
                                        ranks, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                        FlagKernel, FlagShift, boundary_mode, inter_opts, transfer_mode, telemetry;
                                        exchange_accepted = true, SingleNeighbor, UseMDBC, cloned_boundary,
                                        fuse_predictor, fuse_corrector, cache_final = cache_fields,
                                        legacy_timestep = SimMetaData.GPULegacyTimestep, use_net_disp_rebuild,
                                        rebuild_limit, rebuild_skin, halo_skin_trigger)
                                end
                                telemetry.direct_batches += 1
                            end
                        end
                    end
                else
                    if use_graph && ranks[1].graphs === nothing
                        @timeit HourGlass "03a Dual-GPU Capture Graphs" _dual_capture_step_graphs!(
                            ranks, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                            FlagKernel, FlagShift, boundary_mode, inter_opts, transfer_mode, telemetry;
                            SingleNeighbor, UseMDBC, cloned_boundary, fuse_predictor, fuse_corrector,
                            cache_final = cache_fields, legacy_timestep = SimMetaData.GPULegacyTimestep,
                            use_net_disp_rebuild, rebuild_limit, rebuild_skin, halo_skin_trigger)
                    end
                    if use_graph && ranks[1].graphs !== nothing
                        @timeit HourGlass "03b Dual-GPU Graph Batch" begin
                            for _ in 1:K
                                _dual_launch_step_graphs!(ranks, transfer_mode)
                            end
                            telemetry.graph_batches += 1
                        end
                    else
                        @timeit HourGlass "03 Dual-GPU Direct Batch" begin
                            for _ in 1:K
                                _dual_enqueue_one_step_direct!(
                                    ranks, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                    FlagKernel, FlagShift, boundary_mode, inter_opts, transfer_mode, telemetry;
                                    exchange_accepted = true, SingleNeighbor, UseMDBC, cloned_boundary,
                                    fuse_predictor, fuse_corrector, cache_final = cache_fields,
                                    legacy_timestep = SimMetaData.GPULegacyTimestep, use_net_disp_rebuild,
                                    rebuild_limit, rebuild_skin, halo_skin_trigger)
                            end
                            telemetry.direct_batches += 1
                        end
                    end
                end

                # ONE readback per K-step batch (on Rank 1; Rank 2 has the exact canonical mirror)!
                @timeit HourGlass "12 Dual-GPU Batch Readback" begin
                    CUDA.device!(ranks[1].dev) do
                        CUDA.stream!(ranks[1].compute_stream) do
                            readback!(ranks[1].step_state)
                            cumulative_d4 = Array(ranks[1].cum_d4_dev)[1]
                            next_unclipped_dt = Array(ranks[1].next_dt_dev)[1]
                        end
                    end
                    telemetry.step_readbacks += 1
                end

                fh = ranks[1].step_state.fh
                ih = ranks[1].step_state.ih
                sim_time = fh[F_TIME]
                iteration = Int(ih[I_ITER])
                dx_accum = fh[F_DX]
                disp_last = fh[F_DISP]
                u_max = fh[F_UMAX]
                current_dt = fh[F_DT]
                stop = ih[I_STOP]
                SimMetaData.TotalTime = sim_time
                SimMetaData.Iteration = iteration
                SimMetaData.CurrentTimeStep = FloatType(current_dt)
                _record_batch_halo_telemetry!(iteration - iter_before, skipped_first_accepted)

                if stop == STOP_DUAL_ERROR
                    error("Dual-GPU computed nonfinite or nonpositive timestep (next_dt=$next_unclipped_dt) at time=$sim_time, step=$iteration.")
                elseif stop == STOP_OUTPUT || GPUStepState.output_time_reached(sim_time, t_out, clip_out)
                    # Drain both GPUs cleanly before stitching output frame.
                    for r_idx in 1:2
                        CUDA.device!(ranks[r_idx].dev) do
                            CUDA.synchronize(ranks[r_idx].compute_stream)
                            CUDA.synchronize(ranks[r_idx].copy_stream)
                        end
                    end
                    break
                elseif stop == STOP_REBUILD
                    # Drain both GPUs cleanly before migration & cell-list rebuild!
                    for r_idx in 1:2
                        CUDA.device!(ranks[r_idx].dev) do
                            CUDA.synchronize(ranks[r_idx].compute_stream)
                            CUDA.synchronize(ranks[r_idx].copy_stream)
                        end
                    end
                    @timeit HourGlass "02 Dual-GPU Rebuild & Migrate" begin
                        if SimDualGPU.rebalance_every > 0 && rebuild_count % SimDualGPU.rebalance_every == 0
                            cut_dev = _maybe_rebalance_cut!(ranks, cut_dev, split_axis, Float64(SimKernel.H),
                                SimDualGPU, telemetry)
                        end
                        _dual_rebuild_and_migrate!(ranks, cut_dev, split_axis, SimKernel, SimConstants,
                            boundary_mode, halo_skin_actual, transfer_mode, origin, alloc_opts, telemetry;
                            threads_i = SimMetaData.GPUInteractionThreads,
                            K_i = eff.lanes_per_particle, fuse_corrector)
                        rebuild_count += 1
                        dx_accum = 0.0
                        cumulative_d4 = 0.0
                        halo_accepted_fresh = true

                        if SingleNeighbor
                            # Refresh carried derivative cleanly after rebuild (matching single-GPU contract).
                            rstep = HostStep(FloatType(next_unclipped_dt), sim_time, FloatType(u_max))
                            _dual_evaluate_forces!(ranks, false, rstep, SimDensityDiffusion, SimViscosity,
                                SimKernel, SimConstants, FlagKernel, FlagShift, boundary_mode,
                                inter_opts, transfer_mode, telemetry;
                                exchange_state = false, run_mdbc = UseMDBC,
                                include_gravity = Val(true), collect_pair_signal = false)
                        end
                        dt_resume = clip_out ? min(next_unclipped_dt, t_out - sim_time) : next_unclipped_dt
                        _dual_sync_step_states!(ranks, dt_resume, sim_time, 0.0, disp_last,
                            t_out, t_out, u_max, iteration, clip_out, 0.0, next_unclipped_dt)
                    end
                end
            end

            # Output frame at accepted `sim_time`!
            if StoreLogOutput
                LogStep(SimLogger, SimMetaData, HourGlass)
                SimMetaData.StepsTakenForLastOutput = SimMetaData.Iteration
            end
            SimMetaData.OutputIterationCounter += 1
            frame_counter += 1
            output_frames += 1

            @timeit HourGlass "13 Dual-GPU Output Stitch & Write" begin
                _dual_gather_owned_to_host!(SimParticles, ranks, download_fields, origin)
                t_w0 = time()
                output.save_particles(frame_counter, sim_time)
                frame_grid_cells = nothing
                if SimMetaData.ExportGridCells && grid_export_due(grid_schedule, sim_time)
                    cells = occupied_cells_host(SimParticles.Position, export_scale, grid_cells_scratch, grid_cells_seen)
                    SimMetaData.IndexCounter = length(cells)
                    output.save_grid(frame_counter, cells, SimParticles, sim_time)
                    advance_grid_export!(grid_schedule, sim_time)
                    frame_grid_cells = cells
                end
                write_time += time() - t_w0
                if SimLiveViewer !== nothing
                    wall_t = SimulationLoggerConfiguration.elapsed_wall_time(SimLogger)
                    publish_host_frame!(SimLiveViewer, SimParticles;
                        frame_index = frame_counter, iteration = iteration,
                        sim_time = sim_time, dt = Float64(SimMetaData.CurrentTimeStep),
                        wall_time = wall_t, grid_cells = frame_grid_cells)
                    lv_exec = telemetry.graph_batches > 0 ?
                        (telemetry.direct_batches > 0 ? :dual_gpu_mixed : :dual_gpu_graph) : :dual_gpu_direct
                    publish_telemetry!(SimLiveViewer;
                        frame = frame_counter, iteration = iteration,
                        sim_time = sim_time, dt = Float64(SimMetaData.CurrentTimeStep),
                        wall_time = wall_t,
                        cell_list_rebuilds = ranks[1].cl.nrebuilds + ranks[2].cl.nrebuilds,
                        grid_dims = Tuple(ranks[1].cl.grid.dims),
                        frozen_particles = 0,
                        readbacks = telemetry.step_readbacks,
                        captured_graphs = telemetry.total_captured_graphs,
                        execution_path = lv_exec)
                end
            end

            # If a rebuild also came due on the output-reaching step, run it cleanly before the next interval!
            if !GPUStepState.output_time_reached(sim_time, Float64(SimMetaData.SimulationTime), clip_out) &&
                    (dx_accum >= Float64(rebuild_limit) || cumulative_d4 >= halo_skin_trigger)
                @timeit HourGlass "02 Dual-GPU Rebuild & Migrate" begin
                    if SimDualGPU.rebalance_every > 0 && rebuild_count % SimDualGPU.rebalance_every == 0
                        cut_dev = _maybe_rebalance_cut!(ranks, cut_dev, split_axis, Float64(SimKernel.H),
                            SimDualGPU, telemetry)
                    end
                    _dual_rebuild_and_migrate!(ranks, cut_dev, split_axis, SimKernel, SimConstants,
                        boundary_mode, halo_skin_actual, transfer_mode, origin, alloc_opts, telemetry;
                        threads_i = SimMetaData.GPUInteractionThreads,
                        K_i = eff.lanes_per_particle, fuse_corrector)
                    rebuild_count += 1
                    dx_accum = 0.0
                    cumulative_d4 = 0.0
                    halo_accepted_fresh = true
                    if SingleNeighbor
                        rstep = HostStep(FloatType(next_unclipped_dt), sim_time, FloatType(u_max))
                        _dual_evaluate_forces!(ranks, false, rstep, SimDensityDiffusion, SimViscosity,
                            SimKernel, SimConstants, FlagKernel, FlagShift, boundary_mode,
                            inter_opts, transfer_mode, telemetry;
                            exchange_state = false, run_mdbc = UseMDBC,
                            include_gravity = Val(true), collect_pair_signal = false)
                    end
                end
            end
        end
        end
    catch e
        if e isa InterruptException
            @warn "Dual-GPU simulation interrupted; closing output files and returning latest state."
            run_status = "interrupted"
        else
            run_status = "failed"
            rethrow()
        end
    finally
        try
            if run_status != "failed"
                for r_idx in 1:2
                    CUDA.device!(ranks[r_idx].dev) do
                        CUDA.synchronize(ranks[r_idx].compute_stream)
                        CUDA.synchronize(ranks[r_idx].copy_stream)
                    end
                end
                @timeit HourGlass "13d Dual-GPU Final Download" begin
                    _dual_gather_owned_to_host!(SimParticles, ranks, all_final_fields, origin)
                end
            end
        finally
            output.close_files()
            for r_idx in 1:2
                r = ranks[r_idx]
                CUDA.device!(r.dev) do
                    CUDA.synchronize(r.compute_stream)
                    CUDA.synchronize(r.copy_stream)
                end
                r.graphs = nothing
            end
            fluid_counts = ntuple(2) do r_idx
                r = ranks[r_idx]
                if r.cl.partitioned
                    length(r.interior_fluid_indices) + length(r.interface_fluid_indices)
                elseif r.n_owned == 0
                    0
                else
                    CUDA.device!(r.dev) do
                        count(==(Fluid), Array(r.gpu.Type[r.owned_indices]))
                    end
                end
            end
            dev_mem = (_rank_device_bytes(ranks[1]), _rank_device_bytes(ranks[2]))
            host_mem = _rank_host_staging_bytes(ranks[1]) + _rank_host_staging_bytes(ranks[2])
            for r_idx in 1:2
                r = ranks[r_idx]
                free_portable!(r.local_stats_host)
                free_portable!(r.host_stats_exchange)
                free_portable!(r.host_state_stage)
                free_portable!(r.host_wall_rho_stage)
                free_portable!(r.host_bstate_stage)
                free_portable!(r.host_vec_stage)
                free_portable!(r.host_rec_stage)
            end
            if StoreLogOutput
                LogFinal(SimLogger, HourGlass)
            end
        end
    end

    # Compute final diagnostics & SimulationResult
    steps = max(0, iteration - initial_steps)
    simulated_time = max(0.0, sim_time - initial_time)
    elapsed = SimulationLoggerConfiguration.elapsed_wall_time(SimLogger)

    final_cut_world = cut_dev + origin[split_axis]
    wall_counts = (ranks[1].n_owned - fluid_counts[1], ranks[2].n_owned - fluid_counts[2])

    # Union grid dims across both ranks
    g1, g2 = ranks[1].cl.grid, ranks[2].cl.grid
    union_dims = ntuple(d -> Int(max(g1.origin[d] + g1.dims[d], g2.origin[d] + g2.dims[d]) - min(g1.origin[d], g2.origin[d])), Dimensions)

    final_state = (;
        particles = SimParticles,
        floating = nothing,
        time = SimMetaData.TotalTime,
        iteration = SimMetaData.Iteration,
        timestep = SimMetaData.CurrentTimeStep,
        complete = run_status == "finished",
    )
    performance = (;
        steps,
        simulated_time,
        wall_time_seconds = elapsed,
        mean_timestep = steps > 0 ? simulated_time / steps : NaN,
        milliseconds_per_step = steps > 0 ? 1e3 * elapsed / steps : NaN,
        mparticle_steps_per_second = elapsed > 0 && steps > 0 ? (steps * NumberOfPoints / 1e6) / elapsed : NaN,
        output_write_seconds = write_time,
        phase_timings = copy(HourGlass),
        phase_timings_synchronized = SimMetaData.GPUSyncTimers,
    )
    dual_diag = (;
        devices = dev_info.ordinals,
        device_names = dev_info.names,
        same_device = dev_info.same_device,
        peer_access = dev_info.peer_access,
        transfer_mode,
        overlap_communication = SimDualGPU.overlap_communication,
        split_axis,
        initial_cut = initial_cut_world,
        final_cut = final_cut_world,
        rebalances = telemetry.rebalances,
        final_owned_counts = (ranks[1].n_owned, ranks[2].n_owned),
        final_fluid_counts = fluid_counts,
        final_wall_counts = wall_counts,
        final_halo_counts = (ranks[1].n_halo, ranks[2].n_halo),
        peak_owned_counts = (ranks[1].peak_owned, ranks[2].peak_owned),
        peak_halo_counts = (ranks[1].peak_halo, ranks[2].peak_halo),
        total_migrated_particles = telemetry.total_migrated,
        halo_exchanges = telemetry.halo_exchanges,
        total_halo_bytes = telemetry.total_halo_bytes,
        total_migration_bytes = telemetry.total_migration_bytes,
        device_memory_bytes = dev_mem,
        host_staging_bytes = host_mem,
    )
    run_diagnostics = (;
        particle_count = NumberOfPoints,
        output_frames,
        cell_list_rebuilds = ranks[1].cl.nrebuilds,
        grid_dims = union_dims,
        periodic_source_rebuilds = 0,
        periodic_source_count = 0,
        frozen_particles = 0,
        step_state_readbacks = telemetry.step_readbacks,
        grid_status_readbacks = ranks[1].cl.grid_status_readbacks + ranks[2].cl.grid_status_readbacks,
        capacity_growths = ranks[1].cl.capacity_growths + ranks[2].cl.capacity_growths,
        bbox_host_readbacks = ranks[1].cl.bbox_host_readbacks + ranks[2].cl.bbox_host_readbacks,
        captured_graphs = telemetry.total_captured_graphs,
        dual_gpu = dual_diag,
    )
    if isph_diag !== nothing
        run_diagnostics = merge(run_diagnostics, (; isph = isph_diag))
    end
    exec_path = telemetry.graph_batches > 0 ?
        (telemetry.direct_batches > 0 ? :dual_gpu_mixed : :dual_gpu_graph) :
        (telemetry.direct_batches > 0 ? :dual_gpu_direct : :not_run)
    final_config = merge(resolved_config, (;
        execution = (;
            path = exec_path,
            graph_batches = telemetry.graph_batches,
            direct_batches = telemetry.direct_batches,
            graph_capture_failures = telemetry.graph_capture_failures,
            graph_capture_error = telemetry.graph_capture_error),
    ))
    termination_reason = run_status == "finished" ? :completed : Symbol(run_status)
    result = SimulationResult(final_state, performance, run_diagnostics, termination_reason, final_config)

    if SimLiveViewer !== nothing
        end_simulation!(SimLiveViewer, run_status == "finished" ? "completed" : run_status,
            SimParticles, performance, run_diagnostics, result.configuration, nothing, nothing;
            final_time = Float64(SimMetaData.TotalTime),
            final_iteration = Int(SimMetaData.Iteration),
            final_dt = Float64(SimMetaData.CurrentTimeStep),
            final_frame = Int(output_frames))
    end
    if SimMetaData.VisualizeInParaview
        OpenParaviewFile(SimMetaData.SaveLocation, SimMetaData.SimulationName, SimMetaData;
            pressure_range = paraview_pressure_range)
    end
    if StoreLogOutput && SimMetaData.OpenLogFile
        AutoOpenLogFile(SimLogger)
    end
    return result
end

include("GPUDualISPH.jl")

end # module
