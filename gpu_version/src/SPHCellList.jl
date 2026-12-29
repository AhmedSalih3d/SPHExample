"""
GPU time stepping driver.

`RunSimulation` has the same signature as the CPU version. Particles are
loaded on the host (`AllocateDataStructures`), uploaded once, integrated on
the GPU and copied back to the host `StructArray` only when an output is
written, so the host arrays always hold the most recently written state.
"""
module SPHCellList

export GPUParticles, GPUSupportArrays, MotionArrays, upload_particles, download_particles!,
       RunSimulation, SimulationLoop, enqueue_step!, batch_size, position_type, uses_pos_cells

using CUDA
using StaticArrays
using LinearAlgebra
using Printf
using TimerOutputs
using Logging, LoggingExtras

using ..SimulationEquations
using ..SimulationGeometry
using ..PeriodicBoundaries: AbstractPeriodicBoundary, PeriodicBoundary, PeriodicBox, wrap_periodic_position,
    periodic_min_span, periodic_inside, shift_periodic_origin, periodic_image_factor
using ..AuxiliaryFunctions
using ..SimulationMetaDataConfiguration
using ..SimulationMetaDataConfiguration: periodic_images_enabled, torus_search_enabled, mirror_wall_viscosity, free_slip_wall_viscosity, normal_wall_impedance,
    is_planar_shifting, is_consistent_shifting, is_concentration_shifting, shifting_fraction, shifting_ale, shifting_ricci, host_position_float_type, WallContactMDBC
using ..SimulationConstantsConfiguration
using ..SimulationLoggerConfiguration
using ..PreProcess
using ..ProduceHDFVTK
using ..SPHMeasurements: MeasurementConfig, has_measurements,
    required_particle_fields
using ..OpenExternalPrograms
using ..SPHKernels
using ..SPHViscosityModels
using ..SPHDensityDiffusionModels
using ..GPUReductions
using ..GPUStepState
using ..GPUL2Policy: L2AccessPolicy, activate_l2_set_aside!, restore_l2_set_aside!, reset_persisting_l2!
using ..ExternalForces: prepare_external_forces, launch_external_forces!
using ..DampingZones: prepare_damping, shift_damping, launch_damping!
using ..GPUDivergenceCleaning: DivergenceCleaning, CleaningWorkspace, validate_cleaning,
    cleaning_fields, cleaning_configuration, reorder_cleaning!
using ..GPUConservativePressure: ConservativePressure, ConservativePressureState,
    launch_conservative_pressure_delta!, launch_conservative_pressure_projection!,
    launch_conservative_pressure_advect_shift!, _cp_uses_advect_shift, _cp_uses_var_mass,
    reorder_conservative_pressure!, prepare_conservative_pressure!,
    launch_conservative_pressure_pre_interaction!, provides_density_gradient, validate_conservative_pressure,
    launch_conservative_pressure_post_interaction!
using ..PrescribedRotation: RotationMotion, prepare_rotation, launch_rotation!, update_rotation_indices!
using ..PrescribedMotions: PrescribedMotion, MotionSystem, combine_motions,
    validate_periodic_motion, validate_simple_mdbc_motion
using ..MotionStageSampling: MotionStageSampler
using ..GPUCellGrid
using ..GPUPPE
using ..GPUKernels
using ..GPUPairwiseTimesteps: PairSignalPartials, predictor_reset_signal
using ..GPUConfiguration: effective_configuration, configuration_snapshot, log_effective_configuration
using ..GPUFloating
using ..OpenBoundaries
using ..SimulationRestart: RestartCheckpoint, load_restart_checkpoint, prepare_restart!
using ..LiveViewerModule: LiveViewer, begin_simulation!, publish_download_frame!, publish_telemetry!,
                          publish_measurement_sample!, end_simulation!, resolve_live_viewer,
                          wait_for_live_step!, build_simulation_metadata_json, AutoOpenLiveViewer, compute_moving_forces
using ..Constraints: RigidBodyDynamics
using ..SimulationResults: SimulationResult

import StructArrays
import StructArrays: StructArray

#---------------------------------------------------------------
# Device data containers
#---------------------------------------------------------------

"""
Device copy of the particle `StructArray`. The first group of fields is the
persistent state, which is physically reordered whenever the cell list is
rebuilt; the second group is recomputed from scratch every step and therefore
never needs reordering. `scratch` holds a second set of the persistent arrays
used as the target of the reordering (the two sets are swapped afterwards).
`GhostIndex` lists the particles that own a ghost node. With boundary-only
storage it maps stable boundary slots to current particle indices, while
`BoundarySlot` maps particle indices back to slots (zero for non-owners).
Ghost fields then have one entry per owner and no reorder scratch. Full
storage instead relists owners in cell order after every rebuild.

`T` is the working precision, `TP` the precision of the positions and ghost
node positions (`Float64` with `GPUDoublePosition`, otherwise `T`). Nothing
else is stored in `TP`: velocities, densities, accelerations and the kernel
sums stay in `T`, as in DualSPHysics.

Compact buffers omit acceleration/pressure reorder destinations: pressure is
Compact buffers omit the acceleration reorder destination: acceleration is either
overwritten by the next derivative evaluation or reordered using idle velocity scratch.
Unused ghost and kernel-output fields may be empty device vectors. IDs and
group markers may use lossless 32-bit device storage; host and output fields
retain their original types.
"""
mutable struct GPUParticles{D, T, TP, S, I <: Integer, G <: Unsigned,
                            PV <: AbstractVector{SVector{D, TP}},
                            P4 <: Union{Nothing, CuVector{Pos4{D, TP}}},
                            VV <: AbstractVector{SVector{D, T}},
                            DV <: AbstractVector{T},
                            VR <: Union{Nothing, AbstractVector{<:AbstractVelRho{D, T}}},
                            AV <: AbstractVector{SVector{D, T}},
                            AR <: Union{Nothing, CuVector{AccRate{D, T}}, CuVector{AccRate16{D, T}}},
                            CID <: AbstractVector{Int32}}
    Position::PV
    Pos4::P4
    Velocity::VV
    Density::DV
    VelRho::VR
    ID::CuVector{I}
    Type::CuVector{ParticleType}
    GroupMarker::CuVector{G}
    GhostPoints::CuVector{SVector{D, TP}}
    GhostNormals::CuVector{SVector{D, T}}
    Acceleration::AV
    AccRate::AR
    CellID::CID
    GhostIndex::CuVector{Int32}
    BoundarySlot::Union{Nothing, CuVector{Int32}}

    Kernel::CuVector{T}
    KernelGradient::CuVector{SVector{D, T}}

    scratch::S
    origin::SVector{D, Float64}
end

function GPUParticles{D, T, TP, S}(Position::PV, Pos4::P4, Velocity::VV, Density::DV, VelRho::VR,
                                  ID::CuVector{I}, Type, GroupMarker::CuVector{G},
                                  GhostPoints, GhostNormals, Acceleration::AV, AccRate::AR, CellID::CID,
                                  GhostIndex, BoundarySlot, Kernel, KernelGradient,
                                  scratch::S,
                                  origin::SVector{D, Float64} = zero(SVector{D, Float64})) where {D, T, TP, S, I <: Integer, G <: Unsigned,
                                                     PV <: AbstractVector{SVector{D, TP}},
                                                     P4 <: Union{Nothing, CuVector{Pos4{D, TP}}},
                                                     VV <: AbstractVector{SVector{D, T}},
                                                     DV <: AbstractVector{T},
                                                     VR <: Union{Nothing, AbstractVector{<:AbstractVelRho{D, T}}},
                                                     AV <: AbstractVector{SVector{D, T}},
                                                     AR <: Union{Nothing, CuVector{AccRate{D, T}}, CuVector{AccRate16{D, T}}},
                                                     CID <: AbstractVector{Int32}}
    return GPUParticles{D, T, TP, S, I, G, PV, P4, VV, DV, VR, AV, AR, CID}(Position, Pos4, Velocity, Density, VelRho,
        ID, Type, GroupMarker, GhostPoints, GhostNormals, Acceleration, AccRate, CellID,
        GhostIndex, BoundarySlot, Kernel, KernelGradient, scratch, origin)
end

function GPUParticles{D, T, TP, S}(Position::PV, Velocity::VV, Density::DV, VelRho::VR,
                                  ID::CuVector{I}, Type, GroupMarker::CuVector{G},
                                  GhostPoints, GhostNormals, Acceleration::AV, AccRate::AR, CellID,
                                  GhostIndex, BoundarySlot, Kernel, KernelGradient,
                                  scratch::S,
                                  origin::SVector{D, Float64} = zero(SVector{D, Float64})) where {D, T, TP, S, I <: Integer, G <: Unsigned,
                                                     PV <: AbstractVector{SVector{D, TP}},
                                                     VV <: AbstractVector{SVector{D, T}},
                                                     DV <: AbstractVector{T},
                                                     VR <: Union{Nothing, AbstractVector{<:AbstractVelRho{D, T}}},
                                                     AV <: AbstractVector{SVector{D, T}},
                                                     AR <: Union{Nothing, CuVector{AccRate{D, T}}, CuVector{AccRate16{D, T}}}}
    return GPUParticles{D, T, TP, S}(Position, nothing, Velocity, Density, VelRho,
        ID, Type, GroupMarker, GhostPoints, GhostNormals, Acceleration, AccRate, CellID,
        GhostIndex, BoundarySlot, Kernel, KernelGradient, scratch, origin)
end

function GPUParticles{D, T, TP, S}(Position::PV, Velocity::VV, Density::DV, VelRho::VR,
                                  ID::CuVector{I}, Type, GroupMarker::CuVector{G},
                                  GhostPoints, GhostNormals, Acceleration, CellID,
                                  GhostIndex, BoundarySlot, Kernel, KernelGradient,
                                  scratch::S,
                                  origin::SVector{D, Float64} = zero(SVector{D, Float64})) where {D, T, TP, S, I <: Integer, G <: Unsigned,
                                                     PV <: AbstractVector{SVector{D, TP}},
                                                     VV <: AbstractVector{SVector{D, T}},
                                                     DV <: AbstractVector{T},
                                                     VR <: Union{Nothing, AbstractVector{<:AbstractVelRho{D, T}}}}
    return GPUParticles{D, T, TP, S}(Position, nothing, Velocity, Density, VelRho,
        ID, Type, GroupMarker, GhostPoints, GhostNormals, Acceleration, nothing, CellID,
        GhostIndex, BoundarySlot, Kernel, KernelGradient, scratch, origin)
end

function GPUParticles{D, T, TP, S}(Position::CuVector{SVector{D, TP}}, Velocity::CuVector{SVector{D, T}}, Density::CuVector{T},
                                  ID::CuVector{I}, Type, GroupMarker::CuVector{G},
                                  GhostPoints, GhostNormals, Acceleration, CellID,
                                  GhostIndex, BoundarySlot, Kernel, KernelGradient,
                                  scratch::S,
                                  origin::SVector{D, Float64} = zero(SVector{D, Float64})) where {D, T, TP, S, I <: Integer, G <: Unsigned}
    return GPUParticles{D, T, TP, S}(Position, nothing, Velocity, Density, nothing,
        ID, Type, GroupMarker, GhostPoints, GhostNormals, Acceleration, nothing, CellID,
        GhostIndex, BoundarySlot, Kernel, KernelGradient, scratch, origin)
end

@inline has_canonical_pos4(gpu::GPUParticles) = gpu.Pos4 !== nothing
@inline has_canonical_vel_rho(gpu::GPUParticles) = gpu.VelRho !== nothing
@inline has_canonical_vel_rho_p(gpu::GPUParticles) = gpu.VelRho isa CuVector{VelRhoP{2, Float32}}
@inline has_canonical_acc_rate(gpu::GPUParticles) = gpu.AccRate !== nothing
@inline cell_id_multi_cells_alias(cid::CuVector{Int32}) = cid
@inline cell_id_multi_cells_alias(cid::CuPosCellIDView) = reinterpret(Int32, parent(cid))

function acceleration_reorder_scratch_alias(gpu::GPUParticles)
    n = length(gpu)
    n == 0 && return nothing
    raw = gpu.AccRate !== nothing ? gpu.AccRate :
          gpu.Acceleration isa VecF16View ? parent(gpu.Acceleration) : gpu.Acceleration
    raw isa CuArray || return nothing
    sizeof(eltype(raw)) * n >= 2 * n * sizeof(Int32) || return nothing
    return unsafe_wrap(CuArray, CuPtr{Int32}(pointer(raw)), 2 * n; own = false)
end

canonical_pos4_enabled(meta::SimulationMetaData{D, T}) where {D, T} =
    meta.GPUPackPosition && D == 3 && position_float_type(meta) === Float32 && meta.VariableResolution === nothing &&
    !(meta.TimeSteppingMode isa DualSPHysicsSymplectic) && !(meta.TimeSteppingMode isa ISPHTimeStepping)

canonical_vel_rho_enabled(meta::SimulationMetaData{D, T}) where {D, T} =
    (meta.GPUPackVelRho || meta.GPUQuantizedStorage) && D == 3 && T === Float32 &&
    !(meta.TimeSteppingMode isa DualSPHysicsSymplectic) && !(meta.TimeSteppingMode isa ISPHTimeStepping)

quantized_storage_enabled(meta::SimulationMetaData{D, T}) where {D, T} =
    meta.GPUQuantizedStorage && (D == 2 || D == 3) && T === Float32 && meta.VariableResolution === nothing &&
    !(meta.TimeSteppingMode isa DualSPHysicsSymplectic)

canonical_vel_rho_p_enabled(meta::SimulationMetaData{D, T, S, K, B}) where {D, T, S, K, B} =
    meta.GPUPackVelRhoP && D == 2 && T === Float32 && (B === NoMDBC || B === SimpleMDBC || B === SalihBC) &&
    (meta.Periodicity === nothing || torus_search_enabled(meta)) && meta.VariableResolution === nothing &&
    !(meta.TimeSteppingMode isa DualSPHysicsSymplectic) && !(meta.TimeSteppingMode isa ISPHTimeStepping)

origin_shift_enabled(meta::SimulationMetaData{D, T}) where {D, T} =
    meta.GPUOriginShift && T === Float32 && !meta.GPUDoublePosition && !meta.GPULegacyTimestep &&
    !(meta.TimeSteppingMode isa DualSPHysicsSymplectic)

function compute_position_origin(positions::AbstractVector{SVector{D, TP}}) where {D, TP}
    isempty(positions) && return zero(SVector{D, Float64})
    lo = SVector{D, Float64}(ntuple(_ -> Inf, Val(D)))
    hi = SVector{D, Float64}(ntuple(_ -> -Inf, Val(D)))
    found = false
    @inbounds for x in positions
        xf = SVector{D, Float64}(x)
        all(isfinite, xf) || continue
        lo = min.(lo, xf)
        hi = max.(hi, xf)
        found = true
    end
    found || return zero(SVector{D, Float64})
    return 0.5 .* (lo .+ hi)
end

Base.length(p::GPUParticles) = length(p.Position)

"""
    position_type(gpu) -> TP

Element precision of the positions stored on the device.
"""
position_type(::GPUParticles{D, T, TP}) where {D, T, TP} = TP

const PERSISTENT_FIELDS = (:Position, :Velocity, :Density,
                           :ID, :Type, :GroupMarker, :GhostPoints, :GhostNormals,
                           :Acceleration)

# Device fields that can be copied back into the host `StructArray`.
const DOWNLOADABLE_FIELDS = (:Velocity, :Density, :ID, :Type, :GroupMarker, :GhostPoints, :GhostNormals,
                             :Acceleration, :Kernel, :KernelGradient)
const OPTIONAL_PARTICLE_FIELDS = (:GhostPoints, :GhostNormals, :Kernel, :KernelGradient)

function _is_allocated_download_field(gpu::GPUParticles, f::Symbol)
    f in OPTIONAL_PARTICLE_FIELDS || return true
    arr = getproperty(gpu, f)
    if f in (:GhostPoints, :GhostNormals) && gpu.BoundarySlot !== nothing
        return length(arr) == length(gpu.GhostIndex)
    end
    return !isempty(arr)
end

allocated_download_fields(gpu::GPUParticles) =
    filter(f -> _is_allocated_download_field(gpu, f), DOWNLOADABLE_FIELDS)

# Device copy of a host vector, converted to element type `E` when it differs.
_upload(::Type{E}, x::AbstractVector) where {E} = CuArray(convert(Vector{E}, x))

function _upload_shifted(::Type{SVector{D, TP}}, x::AbstractVector, origin::SVector{D, Float64};
                         skip_zero::Bool = false) where {D, TP}
    iszero(origin) && return _upload(SVector{D, TP}, x)
    buf = Vector{SVector{D, TP}}(undef, length(x))
    @inbounds for i in eachindex(x)
        v = x[i]
        buf[i] = skip_zero && iszero(v) ? zero(SVector{D, TP}) : SVector{D, TP}(SVector{D, Float64}(v) - origin)
    end
    return CuArray(buf)
end

function _upload_pos4_shifted(::Type{SVector{D, TP}}, x::AbstractVector, origin::SVector{D, Float64}) where {D, TP}
    buf = Vector{Pos4{D, TP}}(undef, length(x))
    shifted = !iszero(origin)
    @inbounds for i in eachindex(x)
        v = x[i]
        p = shifted ? SVector{D, TP}(SVector{D, Float64}(v) - origin) : SVector{D, TP}(v)
        buf[i] = Pos4{D, TP}(p, zero(TP))
    end
    return CuArray(buf)
end

function _copy_shifted_to_device!(dst::AbstractVector{SVector{D, TP}}, src::AbstractVector, origin::SVector{D, Float64};
                                  skip_zero::Bool = false) where {D, TP}
    if iszero(origin)
        return copyto!(dst, convert(Vector{SVector{D, TP}}, src))
    end
    buf = Vector{SVector{D, TP}}(undef, length(src))
    @inbounds for i in eachindex(src)
        v = src[i]
        buf[i] = skip_zero && iszero(v) ? zero(SVector{D, TP}) : SVector{D, TP}(SVector{D, Float64}(v) - origin)
    end
    return copyto!(dst, buf)
end

function _pack_vel_rho_host(v_host::AbstractVector{SVector{D, TV}}, r_host::AbstractVector{TR}, ::Type{T}) where {D, TV, TR, T}
    n = length(v_host)
    vr_host = Vector{VelRho{D, T}}(undef, n)
    @inbounds for i in 1:n
        vr_host[i] = VelRho{D, T}(SVector{D, T}(v_host[i]), T(r_host[i]))
    end
    return vr_host
end

function _pack_vel_rho_p_host(v_host::AbstractVector{SVector{D, TV}}, r_host::AbstractVector{TR}, ::Type{T}) where {D, TV, TR, T}
    n = length(v_host)
    vr_host = Vector{VelRhoP{D, T}}(undef, n)
    @inbounds for i in 1:n
        vr_host[i] = VelRhoP{D, T}(SVector{D, T}(v_host[i]), T(r_host[i]))
    end
    return vr_host
end

function _pack_vel_rho16_host(v_host::AbstractVector{SVector{D, TV}}, r_host::AbstractVector{TR}, ::Type{T}, rho0::T) where {D, TV, TR, T}
    n = length(v_host)
    vr_host = Vector{VelRho16{D, T}}(undef, n)
    @inbounds for i in 1:n
        vr_host[i] = VelRho16{D, T}(SVector{D, Float16}(v_host[i]), Float16(T(r_host[i]) - rho0))
    end
    return vr_host
end

function _pack_acc_rate16_host(a_host::AbstractVector{SVector{D, TA}}, ::Type{T}) where {D, TA, T}
    n = length(a_host)
    ar_host = Vector{AccRate16{D, T}}(undef, n)
    @inbounds for i in 1:n
        ar_host[i] = AccRate16{D, T}(SVector{D, Float16}(a_host[i]), Float16(0))
    end
    return ar_host
end

function _pack_acc_rate_host(a_host::AbstractVector{SVector{D, TA}}, ::Type{T}) where {D, TA, T}
    n = length(a_host)
    ar_host = Vector{AccRate{D, T}}(undef, n)
    @inbounds for i in 1:n
        ar_host[i] = AccRate{D, T}(SVector{D, T}(a_host[i]), zero(T))
    end
    return ar_host
end

function _unpack_vel_host!(dst::AbstractVector, vr_host::Vector)
    @inbounds for i in eachindex(vr_host)
        dst[i] = vr_host[i].vel
    end
    return dst
end

function _unpack_rho_host!(dst::AbstractVector, vr_host::Vector)
    @inbounds for i in eachindex(vr_host)
        dst[i] = vr_host[i].rho
    end
    return dst
end

"""
    upload_particles(SimParticles::StructArray; position_type = eltype of the host positions,
                     compact_metadata = false, kernel_output = true, ghost_data = true,
                     reconstruct_fields = false, boundary_only = false) -> GPUParticles
    upload_particles(SimParticles::StructArray, SimMetaData) -> GPUParticles

Copy every stored field of the host particle array to the GPU. The ghost
node owners (`GhostIndex`) are listed from the host `GhostPoints`, so set
those before uploading. `position_type` is the element precision of the
device positions and ghost node positions (`Float64` with
`GPUDoublePosition`); the host arrays are converted when they differ. The
working precision is that of the host densities.

The one-argument form retains full buffers and host-width metadata by default.
`compact_metadata` selects `Int32` IDs and narrow unsigned group markers
(`UInt8`, `UInt16`, or `UInt32`) only when every value fits; otherwise each
field independently retains its wider integer type.
`kernel_output = false` or `ghost_data = false` omits those fields and their
reorder scratch. The metadata form selects these options from the simulation
modes and `GPUCompactBuffers`, and uses `position_float_type(SimMetaData)`.
`reconstruct_fields = true` omits acceleration reorder scratch.
`boundary_only = true` stores ghost fields only for ghost owners, without
sorting copies. The metadata form enables it with `GPUCompactBuffers`.
"""
function upload_particles(@nospecialize(SimParticles::StructArray);
                          @nospecialize(position_type = eltype(eltype(SimParticles.Position))),
                          compact_metadata::Bool = false,
                          compact_ids::Bool = compact_metadata,
                          compact_group_markers::Bool = compact_metadata,
                          kernel_output::Bool = true,
                          ghost_data::Bool = true, reconstruct_fields::Bool = false,
                          reconstruct_position::Bool = false,
                          reconstruct_velocity::Bool = false,
                          reconstruct_density::Bool = false,
                          constant_density::Bool = false,
                          reconstruct_metadata::Bool = false,
                          reconstruct_boundary_slot::Bool = false,
                          boundary_only::Bool = false, salih_bc::Bool = false,
                          partitioned_salih::Bool = false,
                          pack_vel_rho::Bool = false,
                          pack_vel_rho_p::Bool = false,
                          quantized_storage::Bool = false,
                          quantized_isph::Bool = false,
                          rho0 = nothing,
                          pack_position::Bool = false,
                          pack_cell_id::Bool = false,
                          @nospecialize(origin = nothing))
    TP = position_type::DataType
    D = length(eltype(SimParticles.Position))
    T = eltype(SimParticles.Density)
    n = length(SimParticles)
    pos_origin = origin === nothing ? zero(SVector{D, Float64}) : SVector{D, Float64}(origin)

    use_pos4 = pack_position && D == 3 && TP === Float32
    if use_pos4
        pos4_dev = _upload_pos4_shifted(SVector{D, TP}, SimParticles.Position, pos_origin)
        pos4_scratch = CuVector{Pos4{D, TP}}(undef, n)
        Position = Pos4PosView(pos4_dev)
        scratch_position = Pos4PosView(pos4_scratch)
    else
        pos4_dev = nothing
        pos4_scratch = CuVector{Pos4{D, TP}}(undef, 0)
        Position = _upload_shifted(SVector{D, TP}, SimParticles.Position, pos_origin)
        scratch_position = if quantized_storage && !quantized_isph && (D == 2 || D == 3) && TP === Float32 && T === Float32 && !reconstruct_position
            PosDelta16View(Position, CUDA.zeros(VecF16{D}, n))
        else
            CuVector{SVector{D, TP}}(undef, reconstruct_position ? 0 : n)
        end
    end
    use_quantized_isph = quantized_isph && (D == 2 || D == 3) && T === Float32
    use_quantized = !use_quantized_isph && quantized_storage && (D == 2 || D == 3) && T === Float32
    use_vel_rho = !use_quantized && !use_quantized_isph && pack_vel_rho && D == 3 && T === Float32
    use_vel_rho_p = !use_quantized && !use_quantized_isph && !use_vel_rho && pack_vel_rho_p && D == 2 && T === Float32
    if use_quantized_isph
        vel_rho_dev = nothing
        vel_rho_scratch = CuVector{VelRho{D, T}}(undef, 0)
        v16_host = [VecF16{D}(SVector{D, Float16}(v)) for v in SimParticles.Velocity]
        a16_host = [VecF16{D}(SVector{D, Float16}(a)) for a in SimParticles.Acceleration]
        Velocity = VecF16View(CuArray(v16_host))
        r0_i = rho0 === nothing ? (n > 0 ? T(SimParticles.Density[1]) : T(1000)) : T(rho0)
        Density = constant_density ? ConstScalarVector{T}(r0_i, n) : CuArray(SimParticles.Density)
        scratch_velocity = VecF16View(CuVector{VecF16{D}}(undef, reconstruct_velocity ? 0 : n))
        scratch_density = CuVector{T}(undef, (reconstruct_density || constant_density) ? 0 : n)
        acc_rate_dev = nothing
        acc_rate_scratch = CuVector{AccRate{D, T}}(undef, 0)
        Acceleration = VecF16View(CuArray(a16_host))
        scratch_acceleration = VecF16View(CuVector{VecF16{D}}(undef, reconstruct_fields ? 0 : n))
    elseif use_quantized
        r0 = rho0 === nothing ? (n > 0 ? T(SimParticles.Density[1]) : T(1000)) : T(rho0)
        vr16_host = _pack_vel_rho16_host(SimParticles.Velocity, SimParticles.Density, T, r0)
        vr16_raw = CuArray(vr16_host)
        vr16_scratch_raw = CuVector{VelRho16{D, T}}(undef, n)
        vel_rho_dev = VelRho16Array(vr16_raw, r0)
        vel_rho_scratch = VelRho16Array(vr16_scratch_raw, r0)
        Velocity = VelRho16VelView(vr16_raw)
        Density = VelRho16RhoView(vr16_raw, r0)
        scratch_velocity = VelRho16VelView(vr16_scratch_raw)
        scratch_density = VelRho16RhoView(vr16_scratch_raw, r0)
        ar16_host = _pack_acc_rate16_host(SimParticles.Acceleration, T)
        acc_rate_dev = CuArray(ar16_host)
        acc_rate_scratch = CuVector{AccRate16{D, T}}(undef, reconstruct_fields ? 0 : n)
        Acceleration = AccRate16AccView(acc_rate_dev)
        scratch_acceleration = AccRate16AccView(acc_rate_scratch)
    elseif use_vel_rho
        vr_host = _pack_vel_rho_host(SimParticles.Velocity, SimParticles.Density, T)
        vel_rho_dev = CuArray(vr_host)
        vel_rho_scratch = CuVector{VelRho{D, T}}(undef, n)
        Velocity = VelRhoVelView(vel_rho_dev)
        Density = VelRhoRhoView(vel_rho_dev)
        scratch_velocity = VelRhoVelView(vel_rho_scratch)
        scratch_density = VelRhoRhoView(vel_rho_scratch)
        ar_host = _pack_acc_rate_host(SimParticles.Acceleration, T)
        acc_rate_dev = CuArray(ar_host)
        acc_rate_scratch = CuVector{AccRate{D, T}}(undef, reconstruct_fields ? 0 : n)
        Acceleration = AccRateAccView(acc_rate_dev)
        scratch_acceleration = AccRateAccView(acc_rate_scratch)
    elseif use_vel_rho_p
        vr_host = _pack_vel_rho_p_host(SimParticles.Velocity, SimParticles.Density, T)
        vel_rho_dev = CuArray(vr_host)
        vel_rho_scratch = CuVector{VelRhoP{D, T}}(undef, n)
        Velocity = VelRhoVelView(vel_rho_dev)
        Density = VelRhoRhoView(vel_rho_dev)
        scratch_velocity = VelRhoVelView(vel_rho_scratch)
        scratch_density = VelRhoRhoView(vel_rho_scratch)
        acc_rate_dev = nothing
        acc_rate_scratch = CuVector{AccRate{D, T}}(undef, 0)
        Acceleration = CuArray(SimParticles.Acceleration)
        scratch_acceleration = CuVector{SVector{D, T}}(undef, reconstruct_fields ? 0 : n)
    else
        vel_rho_dev = nothing
        vel_rho_scratch = CuVector{VelRho{D, T}}(undef, 0)
        Velocity = CuArray(SimParticles.Velocity)
        r0_u = rho0 === nothing ? (n > 0 ? T(SimParticles.Density[1]) : T(1000)) : T(rho0)
        Density = constant_density ? ConstScalarVector{T}(r0_u, n) : CuArray(SimParticles.Density)
        scratch_velocity = CuVector{SVector{D, T}}(undef, reconstruct_velocity ? 0 : n)
        scratch_density = CuVector{T}(undef, (reconstruct_density || constant_density) ? 0 : n)
        acc_rate_dev = nothing
        acc_rate_scratch = CuVector{AccRate{D, T}}(undef, 0)
        Acceleration = CuArray(SimParticles.Acceleration)
        scratch_acceleration = CuVector{SVector{D, T}}(undef, reconstruct_fields ? 0 : n)
    end
    I = compact_ids ? metadata_storage_type(Int32, Int, SimParticles.ID) : Int
    G = compact_group_markers ? group_marker_storage_type(SimParticles.GroupMarker, UInt) : UInt
    has_host_ghosts = hasproperty(SimParticles, :GhostPoints) && hasproperty(SimParticles, :GhostNormals)
    salih_implicit_slots = salih_bc && partitioned_salih
    owners = if salih_implicit_slots
        Int[]
    elseif salih_bc
        findall(is_pressure_boundary, SimParticles.Type)
    elseif ghost_data && has_host_ghosts
        findall(!iszero, SimParticles.GhostPoints)
    else
        Int[]
    end
    GhostIndex = CuArray(Int32.(owners))
    compact_ghosts = !salih_implicit_slots && ((ghost_data && boundary_only) || salih_bc)
    slots = compact_ghosts ? zeros(Int32, n) : nothing
    if compact_ghosts
        slots[owners] = Int32.(eachindex(owners))
    end
    BoundarySlot = compact_ghosts ? CuArray(slots) : nothing
    selected = compact_ghosts ? owners : eachindex(SimParticles)
    GhostPoints = if !ghost_data || salih_bc
        CuVector{SVector{D, TP}}(undef, 0)
    elseif has_host_ghosts
        _upload_shifted(SVector{D, TP}, SimParticles.GhostPoints[selected], pos_origin; skip_zero = !compact_ghosts)
    else
        CUDA.zeros(SVector{D, TP}, length(selected))
    end
    GhostNormals = if !ghost_data || salih_bc
        CuVector{SVector{D, T}}(undef, 0)
    elseif has_host_ghosts
        CuArray(SimParticles.GhostNormals[selected])
    else
        CUDA.zeros(SVector{D, T}, length(selected))
    end
    scratch = (
        Position      = scratch_position,
        Pos4          = pos4_scratch,
        Velocity      = scratch_velocity,
        Density       = scratch_density,
        VelRho        = vel_rho_scratch,
        ID            = CuVector{I}(undef, reconstruct_metadata ? 0 : n),
        Type          = CuVector{ParticleType}(undef, reconstruct_metadata ? 0 : n),
        GroupMarker   = CuVector{G}(undef, reconstruct_metadata ? 0 : n),
        GhostPoints   = similar(GhostPoints, compact_ghosts ? 0 : length(GhostPoints)),
        GhostNormals  = similar(GhostNormals, compact_ghosts ? 0 : length(GhostNormals)),
        BoundarySlot  = CuVector{Int32}(undef, (compact_ghosts && !reconstruct_boundary_slot) ? n : 0),
        Acceleration  = scratch_acceleration,
        AccRate       = acc_rate_scratch,
    )

    cell_id = if pack_cell_id && TP !== T
        pos_cells = CuVector{PosCell{D, T}}(undef, n)
        fill!(pos_cells, zero(PosCell{D, T}))
        PosCellIDView(pos_cells)
    else
        CUDA.zeros(Int32, n)
    end

    return GPUParticles{D, T, TP, typeof(scratch)}(
        Position,
        pos4_dev,
        Velocity,
        Density,
        vel_rho_dev,
        _upload(I, SimParticles.ID),
        CuArray(SimParticles.Type),
        _upload(G, SimParticles.GroupMarker),
        GhostPoints,
        GhostNormals,
        Acceleration,
        acc_rate_dev,
        cell_id,
        GhostIndex,
        BoundarySlot,
        kernel_output ? (hasproperty(SimParticles, :Kernel) ? CuArray(SimParticles.Kernel) : CUDA.zeros(T, n)) :
                        CuVector{T}(undef, 0),
        kernel_output ? (hasproperty(SimParticles, :KernelGradient) ? CuArray(SimParticles.KernelGradient) : CUDA.zeros(SVector{D, T}, n)) :
                        CuVector{SVector{D, T}}(undef, 0),
        scratch,
        pos_origin,
    )
end

function upload_particles(@nospecialize(SimParticles::StructArray), @nospecialize(meta::SimulationMetaData);
                          pack_vel_rho::Bool = canonical_vel_rho_enabled(meta),
                          pack_vel_rho_p::Bool = canonical_vel_rho_p_enabled(meta),
                          quantized_storage::Bool = quantized_storage_enabled(meta),
                          rho0 = nothing,
                          pack_position::Bool = canonical_pos4_enabled(meta),
                          partitioned_salih::Bool = false,
                          @nospecialize(origin = nothing))
    D, T, S, K, B = typeof(meta).parameters[1:5]
    compact = meta.GPUCompactBuffers
    is_isph = meta.TimeSteppingMode isa ISPHTimeStepping
    pos_origin = origin === nothing ? zero(SVector{D, Float64}) : SVector{D, Float64}(origin)
    return upload_particles(SimParticles; position_type = position_float_type(meta),
        compact_metadata = compact, kernel_output = !compact || K === StoreKernelOutput,
        ghost_data = (!compact && B !== SalihBC) || (B !== NoMDBC && B !== SalihBC), reconstruct_fields = compact,
        reconstruct_position = is_isph && compact && position_float_type(meta) === T,
        reconstruct_velocity = is_isph && compact,
        reconstruct_density = is_isph,
        constant_density = is_isph && compact,
        reconstruct_metadata = compact,
        reconstruct_boundary_slot = compact && meta.VariableResolution === nothing,
        boundary_only = compact,
        salih_bc = B === SalihBC,
        partitioned_salih = partitioned_salih && B === SalihBC,
        pack_vel_rho, pack_vel_rho_p, quantized_storage = quantized_storage && !is_isph,
        quantized_isph = quantized_storage && is_isph, rho0, pack_position,
        pack_cell_id = compact && position_float_type(meta) !== T && !is_isph,
        origin = pos_origin)
end

# Host copy of a device vector; converted element-wise when the host element
# type differs (positions of a different precision than the host arrays).
function _download!(dst::AbstractVector, src::AbstractVector)
    if eltype(dst) === eltype(src)
        copyto!(dst, src)
    else
        copyto!(dst, Array(src))
    end
    return dst
end

function _copy_unshifted!(dst::AbstractVector{SVector{D, E}}, src::AbstractVector{SVector{D, S}},
                          origin::SVector{D, Float64}; skip_zero::Bool = false) where {D, E, S}
    iszero(origin) && return copyto!(dst, src)
    @inbounds for i in eachindex(dst, src)
        v = src[i]
        dst[i] = skip_zero && iszero(v) ? zero(SVector{D, E}) : SVector{D, E}(SVector{D, Float64}(v) + origin)
    end
    return dst
end

function _download_unshifted!(dst::AbstractVector{SVector{D, E}}, src::AbstractVector{SVector{D, S}},
                              origin::SVector{D, Float64}; skip_zero::Bool = false) where {D, E, S}
    iszero(origin) && return _download!(dst, src)
    return _copy_unshifted!(dst, Array(src), origin; skip_zero)
end

"""
    download_particles!(SimParticles, gpu, grid, fields = allocated downloadable fields; cells = false)

Copy `Position` and the device fields named in `fields` back into the host
`StructArray`. Host fields that are not listed are left untouched, so pass
exactly the fields that are written to the output. With `cells = true` the
cell of every particle is also stored as a `CartesianIndex`. Returns the cell
ids as a host vector (empty unless `cells = true`). Fields whose host element
type differs from the device type (positions when the host array was not
allocated for `GPUDoublePosition`) are converted.
Omitted device fields are excluded from the default field list; requesting
one explicitly throws `ArgumentError`.
"""
function download_particles!(@nospecialize(SimParticles::StructArray), @nospecialize(gpu::GPUParticles), @nospecialize(grid),
                             @nospecialize(fields = allocated_download_fields(gpu, SimParticles));
                             cells::Bool = false)
    foreach(f -> require_particle_field(gpu, f, SimParticles), fields)
    _download_unshifted!(SimParticles.Position, gpu.Position, gpu.origin)
    owners = gpu.BoundarySlot !== nothing && any(f -> f in (:GhostPoints, :GhostNormals), fields) ?
        Array(gpu.GhostIndex) : nothing
    vr_host = has_canonical_vel_rho(gpu) && any(f -> f in (:Velocity, :Density), fields) ?
        Array(gpu.VelRho) : nothing
    for f in fields
        if owners !== nothing && f in (:GhostPoints, :GhostNormals)
            expand_boundary_field!(getproperty(SimParticles, f), Array(getproperty(gpu, f)), owners;
                origin = f === :GhostPoints ? gpu.origin : nothing)
        elseif f === :GhostPoints && !iszero(gpu.origin)
            _download_unshifted!(SimParticles.GhostPoints, gpu.GhostPoints, gpu.origin; skip_zero = true)
        elseif vr_host !== nothing && f === :Velocity
            _unpack_vel_host!(SimParticles.Velocity, vr_host)
        elseif vr_host !== nothing && f === :Density
            _unpack_rho_host!(SimParticles.Density, vr_host)
        else
            _download!(getproperty(SimParticles, f), getproperty(gpu, f))
        end
    end
    cells || return Int32[]

    cid = Array(gpu.CellID)
    store_cells!(SimParticles, grid, cid)
    return cid
end

allocated_download_fields(@nospecialize(gpu::GPUParticles), @nospecialize(SimParticles::StructArray)) =
    filter(f -> hasproperty(SimParticles, f), allocated_download_fields(gpu))

function require_particle_field(gpu::GPUParticles, field::Symbol, SimParticles = nothing)
    if SimParticles !== nothing && !hasproperty(SimParticles, field)
        throw(ArgumentError("Host particle field $field was not allocated; enable its mode or set GPUCompactBuffers = false when allocating particles."))
    end
    array = getproperty(gpu, field)
    if field in (:GhostPoints, :GhostNormals) && gpu.BoundarySlot !== nothing
        length(array) == length(gpu.GhostIndex) ||
            throw(ArgumentError("GPU boundary field $field must have one entry per ghost owner."))
        return array
    end
    length(array) == length(gpu) ||
        throw(ArgumentError("GPU particle field $field was not allocated; enable its buffer when uploading particles."))
    return array
end

function expand_boundary_field!(dst, src, owners; origin = nothing)
    fill!(dst, zero(eltype(dst)))
    shifted = origin !== nothing && !iszero(origin)
    E = eltype(dst)
    @inbounds for slot in eachindex(owners)
        dst[owners[slot]] = shifted ? E(SVector{length(origin), Float64}(src[slot]) + origin) : src[slot]
    end
    return dst
end

# Store the cell of every particle in the host `StructArray` (when allocated) from
# a host copy of the device cell ids and return the distinct cells in cell order.
function store_cells!(SimParticles::StructArray, grid::Union{CellGrid{D}, SparseHostGrid{D}}, cid::AbstractVector{Int32}) where {D}
    if hasproperty(SimParticles, :Cells)
        @inbounds for i in eachindex(cid)
            cg = global_coords(grid, cid[i])
            SimParticles.Cells[i] = CartesianIndex(ntuple(d -> Int(cg[d]), Val(D)))
        end
    end
    return unique_cells_host(grid, cid)
end

#---------------------------------------------------------------
# Asynchronous download of an output frame
#---------------------------------------------------------------

"""
Page-locked host staging buffers for the fields of an output frame and the
event that marks their arrival.

`copyto!(::Array, ::CuArray)` waits for the device before it copies, so a
download after every output interval drained the GPU pipeline and left the
GPU idle for the whole host side of an output (copy, cell bookkeeping, log
line, task spawn), several milliseconds per frame. Instead,
`enqueue_download!` issues asynchronous device to host copies into these
buffers on the stream of the step kernels: they read the state at the output
time, the kernels of the next interval (which overwrite the device arrays)
queue up behind them and the host continues at once. `finish_download!`,
called by the output writer, waits on the event and moves the buffers into
the host `StructArray`, converting fields whose host element type differs
(`Float32` host positions of a `GPUDoublePosition` run).

Julia arrays are not registered as pinned memory: small arrays share memory
pages with other objects and CUDA cannot register a page twice. The buffers
are separate page-locked allocations; release them with `free!`.
"""
mutable struct OutputDownload{D}
    fields::Vector{Symbol}          # `Position` and the downloaded fields, in the order of `buffers`
    buffers::Vector{AbstractVector} # pinned staging buffer (or component view) per field
    buffer_ptrs::Vector{Ptr{UInt8}} # raw host pointers for type-stable async D2H copies
    buffer_bytes::Vector{Int}       # byte sizes matching `buffer_ptrs`
    pos4::Any                       # single pinned `Vector{Pos4{3, Float32}}` for canonical Pos4, or `nothing`
    vel_rho::Any                    # single pinned `Vector{VelRho{3, Float32}}` for canonical VelRho, or `nothing`
    acc_rate::Any                   # single pinned `Vector{AccRate{3, Float32}}` for canonical AccRate, or `nothing`
    cid::Vector{Int32}              # pinned cell ids (empty unless the cells are exported)
    ghost_index::Union{Nothing, Vector{Int32}}
    floating::Union{Nothing, NamedTuple} # body state captured with this particle frame
    memory::Vector{CUDA.HostMemory} # the page-locked allocations behind the buffers
    event::CuEvent                  # recorded behind the copies of the current frame
    changing_fields::UInt           # one bit per field to refresh between rebuilds
    rebuild_count::Union{Nothing, Int}
    origin::SVector{D, Float64}     # world-space origin subtracted on GPU upload
    grid_linear::Vector{Int32}      # pinned/pooled ascending occupied linear cell indices
    grid_header::Vector{Int32}      # 2-element [count, overflow_flag] from GPU occupied-cell pass
    grid_box_origin::NTuple{D, Int32}
    grid_box_dims::NTuple{D, Int32}
    grid_gpu_used::Bool
    grid_due::Bool
    grid_fallback::Vector{CartesianIndex{D}}
end

@inline _raw_buffer_ptr(v::Vector) = isempty(v) ? Ptr{UInt8}(C_NULL) : Ptr{UInt8}(pointer(v))
@inline _raw_buffer_ptr(::AbstractVector) = Ptr{UInt8}(C_NULL)
@inline _raw_buffer_bytes(v::Vector) = sizeof(v)
@inline _raw_buffer_bytes(::AbstractVector) = 0

function OutputDownload{D}(fields, buffers, cid, ghost_index, floating, memory, event,
                           changing_fields, rebuild_count) where {D}
    zero_t = ntuple(_ -> Int32(0), Val(D))
    ptrs = Ptr{UInt8}[_raw_buffer_ptr(b) for b in buffers]
    nbytes = Int[_raw_buffer_bytes(b) for b in buffers]
    return OutputDownload{D}(fields, buffers, ptrs, nbytes, nothing, nothing, nothing, cid, ghost_index, floating, memory, event,
        changing_fields, rebuild_count, zero(SVector{D, Float64}),
        Int32[], Int32[], zero_t, zero_t, false, false, CartesianIndex{D}[])
end

function OutputDownload(gpu::GPUParticles{D}, fields; cells::Bool, floating = nothing,
                        gpu_grid::Bool = false, extra_pressure = nothing,
                        extra_free_surface = nothing) where {D}
    names = Symbol[:Position, fields...]
    length(names) <= 8 * sizeof(UInt) || throw(ArgumentError("Too many particle fields for the output download mask."))
    foreach(f -> (f === :Pressure && extra_pressure !== nothing) ||
                 (f === :FreeSurface && extra_free_surface !== nothing) ||
                 require_particle_field(gpu, f), fields)
    stage_pos4 = has_canonical_pos4(gpu)
    stage_vr = has_canonical_vel_rho(gpu) && any(f -> f in (:Velocity, :Density), names)
    stage_ar = has_canonical_acc_rate(gpu) && (:Acceleration in names)
    changing_fields = UInt(0)
    for (i, f) in pairs(names)
        if !(f in (:ID, :Type, :GroupMarker)) && !(stage_pos4 && f === :Position) && !(stage_vr && f in (:Velocity, :Density)) && !(stage_ar && f === :Acceleration)
            changing_fields |= UInt(1) << (i - 1)
        end
    end
    memory = CUDA.HostMemory[]
    function pinned(::Type{T}, n) where {T}
        n == 0 && return T[]
        mem = CUDA.alloc(CUDA.HostMemory, n * sizeof(T))
        push!(memory, mem)
        return unsafe_wrap(Array, convert(Ptr{T}, mem), n)
    end
    pos4 = stage_pos4 ? pinned(eltype(gpu.Pos4), length(gpu.Pos4)) : nothing
    vel_rho_raw = stage_vr ? pinned(eltype(parent(gpu.VelRho)), length(gpu.VelRho)) : nothing
    vel_rho = (stage_vr && gpu.VelRho isa VelRho16Array) ? VelRho16Array(vel_rho_raw, gpu.VelRho.rho0) : vel_rho_raw
    acc_rate = stage_ar ? pinned(eltype(gpu.AccRate), length(gpu.AccRate)) : nothing
    buffers = AbstractVector[
        if stage_pos4 && f === :Position
            Pos4PosView(pos4)
        elseif stage_vr && f === :Velocity
            vel_rho isa VelRho16Array ? VelRho16VelView(vel_rho.data) : VelRhoVelView(vel_rho)
        elseif stage_vr && f === :Density
            vel_rho isa VelRho16Array ? VelRho16RhoView(vel_rho.data, vel_rho.rho0) : VelRhoRhoView(vel_rho)
        elseif stage_ar && f === :Acceleration
            acc_rate isa Vector{<:AccRate16} ? AccRate16AccView(acc_rate) : AccRateAccView(acc_rate)
        elseif f === :Pressure && extra_pressure !== nothing
            pinned(eltype(extra_pressure), length(extra_pressure))
        elseif f === :FreeSurface && extra_free_surface !== nothing
            pinned(eltype(extra_free_surface), length(extra_free_surface))
        elseif getproperty(gpu, f) isa VecF16View
            VecF16View(pinned(eltype(parent(getproperty(gpu, f))), length(gpu)))
        else
            pinned(eltype(getproperty(gpu, f)), length(getproperty(gpu, f)))
        end
        for f in names
    ]
    cid     = cells ? pinned(Int32, length(gpu)) : Int32[]
    grid_linear = gpu_grid ? pinned(Int32, length(gpu)) : Int32[]
    grid_header = gpu_grid ? pinned(Int32, 2) : Int32[]
    zero_t = ntuple(_ -> Int32(0), Val(D))
    ghost_index = gpu.BoundarySlot !== nothing && any(f -> f in (:GhostPoints, :GhostNormals), fields) ?
        pinned(Int32, length(gpu.GhostIndex)) : nothing
    body_fields = D == 2 ? (:center, :velocity, :angle, :omega, :load_force, :load_torque) :
        (:center, :velocity, :orientation, :omega, :load_force, :load_torque)
    if floating !== nothing && hasproperty(floating, :mechanics)
        body_fields = (body_fields..., :constraint_force, :constraint_torque, :gravity_force)
    end
    body_state = if floating === nothing || !floating.active
        nothing
    else
        NamedTuple{body_fields}(map(body_fields) do name
            src = getproperty(floating, name)
            pinned(eltype(src), length(src))
        end)
    end
    buffer_ptrs = Ptr{UInt8}[_raw_buffer_ptr(b) for b in buffers]
    buffer_bytes = Int[_raw_buffer_bytes(b) for b in buffers]
    return OutputDownload{D}(names, buffers, buffer_ptrs, buffer_bytes, pos4, vel_rho, acc_rate, cid, ghost_index, body_state, memory,
        CuEvent(CUDA.EVENT_DISABLE_TIMING), changing_fields, nothing, gpu.origin,
        grid_linear, grid_header, zero_t, zero_t, false, false, CartesianIndex{D}[])
end

# Asynchronous device to host copy into page-locked memory on the current stream.
function copy_async!(dst::Vector{T}, src::CuVector{T}) where {T}
    length(dst) == length(src) || throw(DimensionMismatch("host buffer of length $(length(dst)) for $(length(src)) elements"))
    GC.@preserve dst src unsafe_copyto!(pointer(dst), pointer(src), length(src); async = true)
    return dst
end

copy_async!(dst::Vector{Int32}, src::CuPosCellIDView) = copyto!(dst, src)

@inline function _copy_async_raw!(dst::Ptr{UInt8}, src::CuVector{T}, nbytes::Int) where {T}
    nbytes == length(src) * sizeof(T) || throw(DimensionMismatch("host buffer of $nbytes bytes for $(length(src) * sizeof(T)) bytes"))
    nbytes == 0 && return nothing
    GC.@preserve src unsafe_copyto!(Ptr{T}(dst), pointer(src), length(src); async = true)
    return nothing
end

@inline function _copy_gpu_field_async!(dl::OutputDownload, i::Int, f::Symbol, gpu::GPUParticles)
    ptr = @inbounds dl.buffer_ptrs[i]
    nb  = @inbounds dl.buffer_bytes[i]
    if f === :Position && gpu.Position isa CuVector
        _copy_async_raw!(ptr, gpu.Position, nb)
    elseif f === :Velocity && gpu.Velocity isa CuVector
        _copy_async_raw!(ptr, gpu.Velocity, nb)
    elseif f === :Velocity && gpu.Velocity isa VecF16View
        copy_async!(parent(dl.buffers[i]), parent(gpu.Velocity))
    elseif f === :Density && gpu.Density isa CuVector
        _copy_async_raw!(ptr, gpu.Density, nb)
    elseif f === :Density && gpu.Density isa ConstScalarVector
        fill!(dl.buffers[i], gpu.Density.val)
    elseif f === :Acceleration && gpu.Acceleration isa CuVector
        _copy_async_raw!(ptr, gpu.Acceleration, nb)
    elseif f === :Acceleration && gpu.Acceleration isa VecF16View
        copy_async!(parent(dl.buffers[i]), parent(gpu.Acceleration))
    elseif f === :ID
        _copy_async_raw!(ptr, gpu.ID, nb)
    elseif f === :Type
        _copy_async_raw!(ptr, gpu.Type, nb)
    elseif f === :GroupMarker
        _copy_async_raw!(ptr, gpu.GroupMarker, nb)
    else
        copy_async!(dl.buffers[i], getproperty(gpu, f))
    end
    return nothing
end

"""
    enqueue_download!(download, gpu; floating = nothing, rebuild_count = nothing)

Enqueue the asynchronous copies of the current device state into the staging
buffers and record the event behind them, including floating-body state when
the download was allocated with `floating`. Returns at once; the copies complete
in stream order, before any kernel enqueued afterwards runs.

Pass the current cell-list rebuild count only when the particle IDs, types,
group markers and cell IDs cannot change between rebuilds. After the first
download for that count, the same staging slot reuses those fields. The
default downloads every field.
"""
function enqueue_download!(dl::OutputDownload{D}, gpu::GPUParticles{D}; floating = nothing,
                           rebuild_count::Union{Nothing, Int} = nothing,
                           occ_ws::Union{Nothing, OccupiedCellsWorkspace} = nothing,
                           grid::Union{Nothing, CellGrid{D}} = nothing,
                           H = nothing, export_scale = nothing,
                           export_grid::Bool = false,
                           async_output::Bool = false,
                           extra_pressure = nothing,
                           extra_free_surface = nothing) where {D}
    dl.floating !== nothing && floating === nothing &&
        throw(ArgumentError("This output frame requires floating-body state when enqueuing its download."))
    reuse_order = rebuild_count !== nothing && dl.rebuild_count === rebuild_count
    dl.rebuild_count = nothing
    pending = reuse_order ? dl.changing_fields : (UInt(1) << length(dl.fields)) - UInt(1)
    while !iszero(pending)
        i = trailing_zeros(pending) + 1
        f = dl.fields[i]
        if f === :Pressure && extra_pressure !== nothing
            copy_async!(dl.buffers[i], extra_pressure)
        elseif f === :FreeSurface && extra_free_surface !== nothing
            copy_async!(dl.buffers[i], extra_free_surface)
        elseif (dl.pos4 === nothing || f !== :Position) &&
                (dl.vel_rho === nothing || !(f in (:Velocity, :Density))) &&
                (dl.acc_rate === nothing || f !== :Acceleration)
            GC.@preserve dl _copy_gpu_field_async!(dl, i, f, gpu)
        end
        pending &= pending - UInt(1)
    end
    dl.pos4 === nothing || copy_async!(dl.pos4, gpu.Pos4)
    dl.vel_rho === nothing || copy_async!(parent(dl.vel_rho), parent(gpu.VelRho))
    dl.acc_rate === nothing || copy_async!(dl.acc_rate, gpu.AccRate)
    reuse_order || isempty(dl.cid) || copy_async!(dl.cid, gpu.CellID)
    dl.ghost_index === nothing || copy_async!(dl.ghost_index, gpu.GhostIndex)
    if dl.floating !== nothing
        for (name, buf) in pairs(dl.floating)
            copy_async!(buf, getproperty(floating, name))
        end
    end
    dl.grid_due = export_grid
    dl.grid_gpu_used = false
    if export_grid && occ_ws !== nothing && grid !== nothing && !isempty(dl.grid_linear) && !isempty(dl.grid_header)
        box_origin, box_dims, box_ncells = export_grid_box(grid, H, gpu.origin, export_scale)
        dl.grid_box_origin = box_origin
        dl.grid_box_dims = box_dims
        use_collector_bitmask = async_output &&
            length(gpu.Position) <= HOST_GRID_OCCUPANCY_MAX_PARTICLES &&
            1 <= box_ncells <= Int64(DIRECT_BITMASK_MAX_WORDS) * 32 &&
            !isempty(dl.fields) && first(dl.fields) === :Position
        if !use_collector_bitmask && enqueue_occupied_cells_gpu!(occ_ws, dl.grid_linear, dl.grid_header,
                gpu.Position, gpu.origin, export_scale, box_origin, box_dims, box_ncells)
            dl.grid_gpu_used = true
        end
    end
    CUDA.record(dl.event)
    dl.rebuild_count = rebuild_count
    return dl
end

# Collected frames own ordinary host arrays. Their event belongs to the pinned
# staging buffer and must not be used after that buffer returns to the producer.
# When `fields` is specified, only those particle buffers are allocated (used
# when the collector converts particle output fields directly into the HDF5
# writer's slab buffer and only needs to carry auxiliary/measurement fields).
function host_output_frame(prototype::OutputDownload{D}; fields = nothing) where {D}
    selected = fields === nothing ? nothing : Set{Symbol}(fields)
    need_pos4 = prototype.pos4 !== nothing &&
        (selected === nothing || (:Position in selected))
    pos4 = need_pos4 ? similar(prototype.pos4) : nothing
    need_vr = prototype.vel_rho !== nothing &&
        (selected === nothing || any(f -> f in (:Velocity, :Density), selected))
    vel_rho = need_vr ? (prototype.vel_rho isa VelRho16Array ?
        VelRho16Array(similar(prototype.vel_rho.data), prototype.vel_rho.rho0) :
        similar(prototype.vel_rho)) : nothing
    need_ar = prototype.acc_rate !== nothing &&
        (selected === nothing || (:Acceleration in selected))
    acc_rate = need_ar ? similar(prototype.acc_rate) : nothing
    buffers = AbstractVector[
        if prototype.pos4 !== nothing && f === :Position
            need_pos4 ? Pos4PosView(pos4) : eltype(buf)[]
        elseif prototype.vel_rho !== nothing && f === :Velocity
            need_vr ? (vel_rho isa VelRho16Array ? VelRho16VelView(vel_rho.data) : VelRhoVelView(vel_rho)) : eltype(buf)[]
        elseif prototype.vel_rho !== nothing && f === :Density
            need_vr ? (vel_rho isa VelRho16Array ? VelRho16RhoView(vel_rho.data, vel_rho.rho0) : VelRhoRhoView(vel_rho)) : eltype(buf)[]
        elseif prototype.acc_rate !== nothing && f === :Acceleration
            need_ar ? (acc_rate isa Vector{<:AccRate16} ? AccRate16AccView(acc_rate) : AccRateAccView(acc_rate)) : eltype(buf)[]
        elseif selected === nothing || f in selected
            similar(buf)
        else
            similar(buf, 0)
        end
        for (f, buf) in zip(prototype.fields, prototype.buffers)
    ]
    need_ghosts = prototype.ghost_index !== nothing &&
        (selected === nothing || any(f -> f in (:GhostPoints, :GhostNormals), selected))
    zero_t = ntuple(_ -> Int32(0), Val(D))
    buffer_ptrs = Ptr{UInt8}[_raw_buffer_ptr(b) for b in buffers]
    buffer_bytes = Int[_raw_buffer_bytes(b) for b in buffers]
    return OutputDownload{D}(prototype.fields, buffers, buffer_ptrs, buffer_bytes, pos4, vel_rho, acc_rate, similar(prototype.cid),
        need_ghosts ? similar(prototype.ghost_index) : nothing,
        prototype.floating === nothing ? nothing : map(similar, prototype.floating),
        CUDA.HostMemory[], prototype.event, UInt(0), nothing, prototype.origin,
        similar(prototype.grid_linear), similar(prototype.grid_header),
        zero_t, zero_t, false, false, CartesianIndex{D}[])
end

# Only the collector acquires frames and updates `allocated`; the writer returns
# completed frames through `free`. Capacity includes queued and in-use frames.
mutable struct OutputFramePool{D}
    prototype::OutputDownload{D}
    fields::Union{Nothing, Vector{Symbol}}
    free::Channel{OutputDownload{D}}
    capacity::Int
    allocated::Int
end

function OutputFramePool(prototype::OutputDownload{D}, capacity::Int;
                         fields = nothing) where {D}
    capacity >= 1 || throw(ArgumentError("Output frame pool capacity must be positive"))
    selected = fields === nothing ? nothing : collect(Symbol, fields)
    return OutputFramePool{D}(prototype, selected,
        Channel{OutputDownload{D}}(capacity), capacity, 0)
end

function acquire_output_frame!(pool::OutputFramePool)
    if isready(pool.free) || pool.allocated >= pool.capacity || !isopen(pool.free)
        return take!(pool.free)
    end
    frame = host_output_frame(pool.prototype; fields = pool.fields)
    pool.allocated += 1
    return frame
end

function collect_download!(frame::OutputDownload{D}, staging::OutputDownload{D};
                           export_scale = nothing) where {D}
    CUDA.synchronize(staging.event)
    for (f, dst, src) in zip(frame.fields, frame.buffers, staging.buffers)
        staging.pos4 !== nothing && f === :Position && continue
        staging.vel_rho !== nothing && f in (:Velocity, :Density) && continue
        staging.acc_rate !== nothing && f === :Acceleration && continue
        isempty(dst) || copyto!(dst, src)
    end
    frame.pos4 === nothing || copyto!(frame.pos4, staging.pos4)
    frame.vel_rho === nothing || copyto!(frame.vel_rho, staging.vel_rho)
    frame.acc_rate === nothing || copyto!(frame.acc_rate, staging.acc_rate)
    copyto!(frame.cid, staging.cid)
    frame.ghost_index === nothing || copyto!(frame.ghost_index, staging.ghost_index)
    if frame.floating !== nothing
        for (dst, src) in zip(frame.floating, staging.floating)
            copyto!(dst, src)
        end
    end
    frame.grid_due = staging.grid_due
    frame.grid_gpu_used = false
    empty!(frame.grid_fallback)
    if staging.grid_due
        if staging.grid_gpu_used && gpu_occupied_cells_valid(staging.grid_header, staging.grid_linear)
            h1 = Int(staging.grid_header[1])
            frame.grid_header[1] = Int32(h1)
            frame.grid_header[2] = Int32(0)
            ncopy = h1 < 0 ? (-h1 + 1) : h1
            ncopy > 0 && copyto!(frame.grid_linear, 1, staging.grid_linear, 1, ncopy)
            frame.grid_box_origin = staging.grid_box_origin
            frame.grid_box_dims = staging.grid_box_dims
            frame.grid_gpu_used = true
        elseif export_scale !== nothing
            # Compute occupied cells on the collector thread before the staging buffer
            # returns to the producer (fast bitmask when inside the grid box, with exact
            # host fallback for outliers).
            if occupied_cells_host_bitmask!(frame.grid_linear, frame.grid_header, first(staging.buffers),
                    export_scale, staging.grid_box_origin, staging.grid_box_dims; origin = staging.origin)
                frame.grid_box_origin = staging.grid_box_origin
                frame.grid_box_dims = staging.grid_box_dims
                frame.grid_gpu_used = true
            else
                occupied_cells_host(first(staging.buffers), export_scale, frame.grid_fallback; origin = staging.origin)
            end
        end
    end
    return frame
end

"""
    finish_download!(download, SimParticles, grid) -> UniqueCells

Wait for the copies of the frame and move them into the host `StructArray`
(fields with a different host element type are converted). With exported
cells the particle cells are stored as well and the distinct cells are
returned; `grid` must be the cell grid at the time of `enqueue_download!`.
Runs on the writer task.
"""
function finish_download!(dl::OutputDownload{D}, SimParticles::StructArray, grid::CellGrid{D}) where {D}
    CUDA.synchronize(dl.event)
    return apply_download!(dl, SimParticles, grid)
end

# Apply a completed frame using its own ghost-owner snapshot. Collected host
# frames have already been synchronized and must not wait on the staging event.
function apply_download!(dl::OutputDownload{D}, SimParticles::StructArray, grid::CellGrid{D};
                         fields = nothing) where {D}
    for (f, buf) in zip(dl.fields, dl.buffers)
        fields === nothing || f in fields || continue
        if dl.ghost_index !== nothing && f in (:GhostPoints, :GhostNormals)
            expand_boundary_field!(getproperty(SimParticles, f), buf, dl.ghost_index;
                origin = f === :GhostPoints ? dl.origin : nothing)
        elseif f === :Position && !iszero(dl.origin)
            _copy_unshifted!(SimParticles.Position, buf, dl.origin)
        elseif f === :GhostPoints && !iszero(dl.origin)
            _copy_unshifted!(SimParticles.GhostPoints, buf, dl.origin; skip_zero = true)
        else
            copyto!(getproperty(SimParticles, f), buf)
        end
    end
    isempty(dl.cid) && return CartesianIndex{D}[]
    return store_cells!(SimParticles, grid, dl.cid)
end

"""
    free!(download)

Release the page-locked staging buffers; the download must not be used afterwards.
"""
function free!(dl::OutputDownload)
    foreach(CUDA.free, dl.memory)
    empty!(dl.memory)
    return nothing
end

mutable struct GridExportSchedule
    mode::Union{Nothing, Float64, Vector{Float64}}
    initial_time::Float64
    sim_time::Float64
    index::Int
    next_time::Float64
end

function GridExportSchedule(mode::Union{Nothing, Float64, Vector{Float64}}, initial_time::Float64, sim_time::Float64)
    if mode === nothing
        return GridExportSchedule(nothing, initial_time, sim_time, 1, -Inf)
    elseif mode isa Float64
        return GridExportSchedule(mode, initial_time, sim_time, 1, min(initial_time + mode, sim_time))
    else
        idx = searchsortedfirst(mode, initial_time + 1e-12 * max(1.0, abs(initial_time)))
        nxt = idx <= length(mode) ? mode[idx] : Inf
        return GridExportSchedule(mode, initial_time, sim_time, idx, nxt)
    end
end

@inline function grid_export_due(s::GridExportSchedule, t::Float64)
    s.mode === nothing && return true
    isfinite(s.next_time) || return false
    return t >= s.next_time - 1e-12 * max(1.0, abs(s.next_time))
end

function advance_grid_export!(s::GridExportSchedule, t::Float64)
    s.mode === nothing && return nothing
    tol = 1e-12 * max(1.0, abs(t))
    if s.mode isa Float64
        if s.next_time >= s.sim_time - tol && t >= s.sim_time - tol
            s.next_time = Inf
            return nothing
        end
        while s.next_time <= t + tol
            s.index += 1
            candidate = s.initial_time + s.index * s.mode
            if candidate >= s.sim_time - tol
                s.next_time = s.next_time < s.sim_time - tol ? s.sim_time : Inf
                break
            else
                s.next_time = candidate
            end
        end
    else
        while s.index <= length(s.mode) && s.mode[s.index] <= t + tol
            s.index += 1
        end
        s.next_time = s.index <= length(s.mode) ? s.mode[s.index] : Inf
    end
    return nothing
end

"""
Sets of staging buffers (`OutputDownload`) that rotate between the
simulation thread and the output writer. With one set the simulation thread
had to wait for the previous frame to be written before it could enqueue the
next download; with two, a frame whose write takes longer than an output
interval (a flush of the buffered file writer, a slow disk) no longer stalls
the GPU unless the writer falls a whole ring behind.
"""
const OUTPUT_STAGING_FRAMES = 2

"""
One output frame handed from the simulation thread to the writer task: the
staging buffers that receive its copies, the output counter and time, the
cell grid at the time of the download (the simulation thread may rebuild the
cell list while the frame is written).
"""
struct OutputFrameJob{D}
    download::OutputDownload{D}
    counter::Int
    time::Float64
    grid::CellGrid{D}
    dt::Float64
    wall_time::Float64
    iteration::Int
end

OutputFrameJob{D}(download::OutputDownload{D}, counter::Int, time::Float64, grid::CellGrid{D}) where {D} =
    OutputFrameJob{D}(download, counter, time, grid, 0.0, 0.0, 0)

struct _TaskRunner
    f::Any
end
(r::_TaskRunner)() = r.f()

# Keep the lightweight collector with the simulation pool so a blocking disk
# write on the other pool cannot prevent downloads from being collected.
function spawn_collector(@nospecialize(f))
    runner = _TaskRunner(f)
    if Threads.threadpool() === :interactive
        return Threads.@spawn :interactive runner()
    end
    return Threads.@spawn :default runner()
end

# Spawn the output writer on a thread pool other than the one of the calling
# thread, so that the file write never shares a thread with the kernel
# launches. With the default `-t 1,1` of Julia 1.12 the script runs on the
# interactive thread (thread 1) and the writer goes to the default thread;
# with `-t N,0` there is no other pool and the writer competes with the
# simulation for the default threads.
function spawn_writer(@nospecialize(f))
    runner = _TaskRunner(f)
    here = Threads.threadpool()
    if here === :interactive && Threads.nthreads(:default) >= 1
        return Threads.@spawn :default runner()
    elseif here === :default && Threads.nthreads(:interactive) >= 1
        return Threads.@spawn :interactive runner()
    else
        return Threads.@spawn runner()
    end
end

include("GPUPeriodicImages.jl")

"""
Device arrays that are recomputed every step (half step state and shifting
terms). They are never reordered because they are overwritten after every
cell list update. `InvDensity` and `Pressure` optionally cache reciprocals and
pressures for the state being evaluated; otherwise both are `nothing` and
interactions compute them on demand. `Positionₙ⁺` is in the
position precision `TP`. When that differs from the working precision `T`,
`PosCells` and `PosCellsₙ⁺` hold the cell relative form (`PosCell`) of the
start-of-step and half step positions for the pair loops; otherwise both are
`nothing` and the pair loops read the positions directly. With compact buffers
or `share_pos_cells = true`, `PosCells` and `PosCellsₙ⁺` alias the same buffer
(since start-of-step and half-step pair loops do not overlap, and the final
step refreshes the start-of-step `PosCell`s for the next step).
With `ReusePredictors`, the half-step position/velocity arrays are omitted.
The driver instead uses the existing reorder scratch, which is idle between
rebuilds. Fixed entries are initialized after sorting and left untouched during
steps. Neighbor reads remain dense, without an index map or extra allocation.
"""
struct GPUSupportArrays{D, T, TP, DR <: AbstractVector{T}, PV <: AbstractVector{SVector{D, TP}}, P4, VV <: AbstractVector{SVector{D, T}}, DV <: AbstractVector{T}, PC, VR, BD, IC, DS, PI, PS, NA, FSP, SV, SV2, DG, FSM}
    dρdtI::DR
    Velocityₙ⁺::VV
    Positionₙ⁺::PV
    Pos4ₙ⁺::P4
    ρₙ⁺::DV
    InvDensity::IC
    Pressure::IC
    InvDensityₙ⁺::IC
    Pressureₙ⁺::IC
    ∇Cᵢ::CuVector{SVector{D, T}}
    ∇◌rᵢ::CuVector{T}
    ShiftVelocity::SV
    ShiftVelocityₙ⁺::SV2
    DensityGradient::DG
    FreeSurfaceMasks::FSM
    PosCells::PC
    PosCellsₙ⁺::PC
    VelRho::Nothing
    VelRhoₙ⁺::VR
    boundary_data::BD
    PeriodicBounds::CuVector{SVector{6,Float64}}
    dual_state::DS
    PeriodicImages::PI
    PairSignal::PS
    N3LAcc::NA
    FusedStepPartials::FSP
    ReusePredictors::Bool
    FusePredictor::Bool
    FuseCorrector::Bool
end

"""
    GPUSupportArrays{D, T}(n; position_type = T, updated_mdbc = false, shifting = true)
    GPUSupportArrays{D, T}(n, SimMetaData)
    GPUSupportArrays{D, T}(gpu, SimMetaData)

Support arrays for `n` particles in the working precision `T`, with positions
of precision `position_type`. The cell relative positions are allocated
exactly when `position_type !== T`; `share_pos_cells = true` (enabled by metadata
constructors with `GPUCompactBuffers`) shares one `PosCell` buffer between
`PosCells` and `PosCellsₙ⁺`. `updated_mdbc` allocates the boundary
activation mask and physical-continuity/tangential-viscosity wall velocities; these are
scratch fields recomputed after sorting and before each interaction stage.
The device-particle form stores these fields per ghost owner when ghosts are
compact, sharing the particle slot map. Integer-count forms retain dense
boundary state because they do not know which particles own ghosts.
`shifting = false` omits the two shifting work arrays. The metadata form
selects the position precision, updated-mDBC and shifting buffers from the
simulation modes and `GPUCompactBuffers`.
The device-particle form omits separate position/velocity predictors when compact
buffers are enabled. Pass `support` to `rebuild_cell_list!` to initialize fixed
entries in the reorder scratch after sorting. Density predictors remain allocated
for all particles. `cache_interaction_fields = true` allocates shared reciprocal
density and pressure buffers; metadata constructors select it with
`GPUCacheInteractionFields`.
`fuse_predictor = true` separates predictor pressure, reciprocal density and
cell-relative positions from the accepted-state inputs. `RunSimulation` selects
it for eligible `GPUFusePredictor` runs; low-level constructors default to false.
The two half-state cache fields otherwise alias their accepted-state fields.
Periodic metadata also allocates a small reduction buffer for conservative
cell-offset bounds, refreshed for each evaluated interaction state.
The reference scheme's `cache_periodic_queries` option additionally allocates
three pairs of integer cell limits per particle; ordinary support omits it.
`fluid_wall_normals = true` adds one direction per fluid particle for laminar SalihBC
friction; refresh it with `GPUKernels.launch_fluid_wall_normals!` for each evaluated
state. `RunSimulation` selects it for `Laminar` and `LaminarSPS` viscosity. Without it,
friction uses the averaged normal of each wall particle.
Metadata constructors enable dense periodic sources by default for DBC and
either time integrator. `GPUPeriodicImages = false` selects translated queries.
The low-level constructor keeps `periodic_images = false`. Pass `kernel` to a
metadata constructor to resolve the short-period query fallback before allocation.
"""
mutable struct _SupportArraysCfg
    D::Int; T::DataType; TP::DataType; n::Int
    updated_mdbc::Bool; no_penetration::Bool; free_slip_contact::Bool; salih_bc::Bool; omit_salih_velocity::Bool; fluid_wall_normals::Bool; shifting::Bool; shifting_metric::Bool; consistent_shifting::Bool; non_ale_shifting::Bool; antuono_diffusion::Bool
    rk4::Bool; isph::Bool
    reuse_predictors::Bool; share_pos_cells::Bool; pos_cells::Any
    pack_vel_rho::Bool; pack_vel_rho_p::Bool; pack_position::Bool
    acc_rate::Any; cache_interaction_fields::Bool
    fuse_predictor::Bool; fuse_corrector::Bool; fused_corrector_blocks::Int
    symmetric_interactions::Bool; pairwise_timestep::Bool; periodic::Bool
    dual_time_stepping::Bool; cache_periodic_queries::Bool
    periodic_images::Bool; image_reach::Int; image_x_reach::Int
    image_max_cells::Int; image_deterministic::Bool; partitioned_images::Bool; image_factor::Int
    periodic_pmass::Bool
    boundary_slots::Any; boundary_count::Int
    rho0::Float64
    _SupportArraysCfg() = new()
end

function GPUSupportArrays{D, T}(n::Integer; position_type::Type{TP} = T, updated_mdbc::Bool = false,
                              no_penetration::Bool = false,
                              free_slip_contact::Bool = false,
                              salih_bc::Bool = false,
                              omit_salih_velocity::Bool = false,
                              fluid_wall_normals::Bool = false,
                              shifting::Bool = true, shifting_metric::Bool = shifting, consistent_shifting::Bool = false,
                              non_ale_shifting::Bool = false,
                              antuono_diffusion::Bool = false,
                              rk4::Bool = false,
                              isph::Bool = false,
                              reuse_predictors::Bool = false,
                              share_pos_cells::Bool = reuse_predictors,
                              pos_cells = nothing,
                              pack_vel_rho::Bool = false,
                              pack_vel_rho_p::Bool = false,
                              pack_position::Bool = false,
                              acc_rate = nothing,
                              cache_interaction_fields::Bool = false,
                              fuse_predictor::Bool = false, fuse_corrector::Bool = false,
                              fused_corrector_blocks::Integer = 0,
                              symmetric_interactions::Bool = false,
                              pairwise_timestep::Bool = false,
                              periodic::Bool = false,
                              dual_time_stepping::Bool = false,
                              cache_periodic_queries::Bool = false,
                              periodic_images::Bool = false, image_reach::Integer = 1,
                              image_x_reach::Integer = image_reach,
                              image_max_cells::Integer = 50_000_000, image_deterministic::Bool = true,
                              partitioned_images::Bool = false, image_factor::Integer = 2,
                              periodic_pmass::Bool = false,
                              boundary_slots = nothing, boundary_count::Integer = n,
                              rho0::Real = 1000.0) where {D, T, TP}
    cfg = _SupportArraysCfg()
    cfg.D = D; cfg.T = T; cfg.TP = TP; cfg.n = Int(n)
    cfg.updated_mdbc = updated_mdbc; cfg.no_penetration = no_penetration; cfg.free_slip_contact = free_slip_contact; cfg.salih_bc = salih_bc; cfg.omit_salih_velocity = omit_salih_velocity
    cfg.fluid_wall_normals = fluid_wall_normals
    cfg.shifting = shifting; cfg.shifting_metric = shifting_metric; cfg.consistent_shifting = consistent_shifting; cfg.non_ale_shifting = non_ale_shifting
    cfg.antuono_diffusion = antuono_diffusion; cfg.rk4 = rk4; cfg.isph = isph
    cfg.reuse_predictors = reuse_predictors; cfg.share_pos_cells = share_pos_cells; cfg.pos_cells = pos_cells
    cfg.pack_vel_rho = pack_vel_rho; cfg.pack_vel_rho_p = pack_vel_rho_p; cfg.pack_position = pack_position
    cfg.acc_rate = acc_rate; cfg.cache_interaction_fields = cache_interaction_fields
    cfg.fuse_predictor = fuse_predictor; cfg.fuse_corrector = fuse_corrector
    cfg.fused_corrector_blocks = Int(fused_corrector_blocks)
    cfg.symmetric_interactions = symmetric_interactions; cfg.pairwise_timestep = pairwise_timestep
    cfg.periodic = periodic; cfg.dual_time_stepping = dual_time_stepping
    cfg.cache_periodic_queries = cache_periodic_queries; cfg.periodic_images = periodic_images
    cfg.image_reach = Int(image_reach); cfg.image_x_reach = Int(image_x_reach)
    cfg.image_max_cells = Int(image_max_cells); cfg.image_deterministic = image_deterministic
    cfg.partitioned_images = partitioned_images; cfg.image_factor = Int(image_factor)
    cfg.periodic_pmass = periodic_pmass
    cfg.boundary_slots = boundary_slots
    cfg.boundary_count = Int(boundary_count)
    cfg.rho0 = Float64(rho0)
    return _build_gpu_support_arrays(cfg)
end

@noinline function _build_gpu_support_arrays(cfg::_SupportArraysCfg)
    (; D, T, TP, n, updated_mdbc, no_penetration, free_slip_contact, salih_bc, omit_salih_velocity, fluid_wall_normals, shifting, shifting_metric, consistent_shifting, non_ale_shifting, antuono_diffusion, rk4, isph,
       reuse_predictors, share_pos_cells, pos_cells, pack_vel_rho, pack_vel_rho_p, pack_position,
       acc_rate, cache_interaction_fields, fuse_predictor, fuse_corrector, fused_corrector_blocks,
       symmetric_interactions, pairwise_timestep, periodic, dual_time_stepping,
       cache_periodic_queries, periodic_images, image_reach, image_x_reach,
       image_max_cells, image_deterministic, partitioned_images, image_factor, periodic_pmass, boundary_slots, boundary_count) = cfg
    !cache_periodic_queries || (periodic && dual_time_stepping) ||
        throw(ArgumentError("Cached periodic queries require periodic DualSPHysicsSymplectic support"))
    !periodic_images || (periodic && !cache_periodic_queries && !updated_mdbc) ||
        throw(ArgumentError("Periodic images require periodic DBC support without query caching"))
    !fuse_predictor || ((!periodic || periodic_images) && !dual_time_stepping) ||
        throw(ArgumentError("Fused predictors require nonperiodic or periodic-image ordinary stepping support"))
    !fuse_corrector || ((!periodic || periodic_images) && !dual_time_stepping && !symmetric_interactions) ||
        throw(ArgumentError("Fused correctors require nonperiodic or periodic-image ordinary gather support"))
    pc = if TP === T || isph
        nothing
    elseif pos_cells !== nothing
        pos_cells::CuVector{PosCell{D, T}}
    else
        CuVector{PosCell{D, T}}(undef, n)
    end
    pcₙ⁺ = (TP === T || isph) ? nothing : (share_pos_cells && !fuse_predictor && !fuse_corrector ? pc : CuVector{PosCell{D, T}}(undef, n))
    use_vr = pack_vel_rho && D == 3 && T === Float32 && !dual_time_stepping
    use_vrp = !use_vr && pack_vel_rho_p && D == 2 && T === Float32 && !dual_time_stepping && (!updated_mdbc || salih_bc) && !periodic
    use_any_vr = use_vr || use_vrp
    use_p4 = pack_position && D == 3 && TP === Float32 && !dual_time_stepping
    if use_p4 && !reuse_predictors
        pos4ₙ⁺ = CuVector{Pos4{D, TP}}(undef, n)
        fill!(pos4ₙ⁺, Pos4{D, TP}(zero(SVector{D, TP}), zero(TP)))
        posₙ⁺ = Pos4PosView(pos4ₙ⁺)
    else
        pos4ₙ⁺ = nothing
        posₙ⁺ = CUDA.zeros(SVector{D, TP}, (reuse_predictors || isph) ? 0 : n)
    end
    # Canonical VelRho4 / VelRhoP lives on GPUParticles (accepted) and either
    # gpu.scratch.VelRho (when ReusePredictors = true) or VelRhoₙ⁺ here (when
    # ReusePredictors = false), eliminating separate shadow copies.
    vr = nothing
    if use_vr && !reuse_predictors
        vrₙ⁺ = CuVector{VelRho{D, T}}(undef, n)
        velₙ⁺ = VelRhoVelView(vrₙ⁺)
        rhoₙ⁺ = VelRhoRhoView(vrₙ⁺)
    elseif use_vrp && !reuse_predictors
        vrₙ⁺ = CuVector{VelRhoP{D, T}}(undef, n)
        velₙ⁺ = VelRhoVelView(vrₙ⁺)
        rhoₙ⁺ = VelRhoRhoView(vrₙ⁺)
    else
        vrₙ⁺ = nothing
        velₙ⁺ = CUDA.zeros(SVector{D, T}, (reuse_predictors || isph) ? 0 : n)
        rhoₙ⁺ = CUDA.zeros(T, ((use_any_vr && reuse_predictors) || isph) ? 0 : n)
    end
    boundary_slots === nothing || length(boundary_slots) == n ||
        throw(DimensionMismatch("boundary slot map must have one entry per particle"))
    boundary_data = updated_mdbc ? (; active = CUDA.ones(Bool, boundary_count),
        velocity = (salih_bc && omit_salih_velocity) ? nothing : CUDA.zeros(SVector{D, T}, boundary_count),
        tangent_velocity = CUDA.zeros(SVector{D, T}, boundary_count), slots = boundary_slots) : nothing
    if no_penetration || free_slip_contact
        updated_mdbc || throw(ArgumentError("Normal contact requires UpdatedMDBC state"))
        boundary_data = merge(boundary_data, (; contact_offsets = CUDA.zeros(SVector{D,T}, boundary_count)))
        free_slip_contact && (boundary_data = merge(boundary_data, (; free_slip_contact = Val(true))))
    end
    if salih_bc
        updated_mdbc || throw(ArgumentError("SalihBC wall normals require cloned-pressure boundary state"))
        boundary_data = merge(boundary_data, (; wall_normals = CUDA.zeros(SVector{D, T}, boundary_count)))
        if fluid_wall_normals
            n_fluid = boundary_slots isa GPUKernels.PartitionedWallSlots ? Int(boundary_slots.n_fluid) : n
            boundary_data = merge(boundary_data, (; fluid_wall_normals = CUDA.zeros(SVector{D, T}, n_fluid)))
        end
    end
    inverse_density = cache_interaction_fields ? CUDA.zeros(T, n) : nothing
    pressure = cache_interaction_fields ? CUDA.zeros(T, n) : nothing
    # Cloned-pressure boundaries never enable `cache_final_state`, so fused corrector
    # does not write accepted-state caches while reading half-state caches.
    separate_half_cache = cache_interaction_fields && (fuse_predictor || (fuse_corrector && !updated_mdbc))
    inverse_half = separate_half_cache ? similar(inverse_density) : inverse_density
    pressure_half = separate_half_cache ? similar(pressure) : pressure
    images = periodic_images ? PeriodicImageWorkspace{D,T,TP}(n; reach=image_reach, x_reach=image_x_reach,
        max_cells=image_max_cells, deterministic=image_deterministic, cache_fields=cache_interaction_fields,
        preserve_pair_order=!dual_time_stepping, partitioned=partitioned_images && !dual_time_stepping,
        pack_vel_rho=use_vr, pack_position=use_p4, image_factor=image_factor,
        shift_velocity=consistent_shifting, density_gradient=antuono_diffusion, pmass=periodic_pmass) : nothing
    dual_state = dual_time_stepping ? GPUKernels.DualStepSupport{T}(n; dimensions=D, cache_periodic_queries, images) : nothing
    signal = pairwise_timestep ? CUDA.zeros(T,1) : nothing
    n3l_acc = symmetric_interactions ? (D == 3 && T === Float32 ? CUDA.zeros(AccRate{3, Float32}, n) : CUDA.zeros(SVector{D, T}, n)) : nothing
    fused_partials = fuse_corrector ? CUDA.zeros(SVector{4, T}, max(1, Int(fused_corrector_blocks))) : nothing
    rate_buf = if isph
        CUDA.zeros(T, 0)
    elseif acc_rate === nothing
        CUDA.zeros(T, n)
    elseif acc_rate isa CuVector{AccRate16{D, T}}
        r0 = T(cfg.rho0)
        AccRate16RateView(acc_rate, r0, inv(r0))
    else
        AccRateRateView(acc_rate)
    end
    shift_vel = consistent_shifting ? CUDA.zeros(SVector{D, T}, n) : nothing
    shift_vel_half = (consistent_shifting && (fuse_predictor || fuse_corrector || rk4)) ? CUDA.zeros(SVector{D, T}, n) : nothing
    density_grad = antuono_diffusion ? CUDA.zeros(SVector{D, T}, n) : nothing
    fs_masks = non_ale_shifting ? (CUDA.zeros(UInt8, n), CUDA.zeros(UInt8, n)) : nothing
    return GPUSupportArrays{D, T, TP, typeof(rate_buf), typeof(posₙ⁺), typeof(pos4ₙ⁺), typeof(velₙ⁺), typeof(rhoₙ⁺), typeof(pc), typeof(vrₙ⁺), typeof(boundary_data), typeof(inverse_density), typeof(dual_state), typeof(images), typeof(signal), typeof(n3l_acc), typeof(fused_partials), typeof(shift_vel), typeof(shift_vel_half), typeof(density_grad), typeof(fs_masks)}(
        rate_buf,
        velₙ⁺,
        posₙ⁺,
        pos4ₙ⁺,
        rhoₙ⁺,
        inverse_density,
        pressure,
        inverse_half,
        pressure_half,
        CUDA.zeros(SVector{D, T}, (shifting || consistent_shifting) ? n : 0),
        CUDA.zeros(T, shifting_metric ? n : 0),
        shift_vel,
        shift_vel_half,
        density_grad,
        fs_masks,
        pc,
        pcₙ⁺,
        vr,
        vrₙ⁺,
        boundary_data,
        CuVector{SVector{6,Float64}}(undef, periodic ? 1 + max(1, min(512, cld(n, 256))) : 0),
        dual_state,
        images,
        signal,
        n3l_acc,
        fused_partials,
        reuse_predictors,
        fuse_predictor,
        fuse_corrector,
    )
end

function GPUSupportArrays{D, T}(@nospecialize(gpu::GPUParticles), @nospecialize(meta::SimulationMetaData); @nospecialize(kernel = nothing),
                              fuse_predictor::Bool = false,
                              fuse_corrector::Bool = false,
                              fused_corrector_blocks::Integer = 0,
                              symmetric_interactions::Bool = false,
                              pack_vel_rho::Bool = (gpu.VelRho isa Union{CuVector{VelRho{D, T}}, VelRho16Array{D, T}}) && (meta.GPUPackVelRho || meta.GPUQuantizedStorage),
                              pack_vel_rho_p::Bool = has_canonical_vel_rho_p(gpu) && meta.GPUPackVelRhoP,
                              pack_position::Bool = has_canonical_pos4(gpu) && meta.GPUPackPosition,
                              partitioned_images::Bool = false,
                              antuono_diffusion::Bool = false,
                              periodic_pmass::Bool = false,
                              partitioned_salih::Bool = false,
                              omit_salih_velocity::Bool = false,
                              fluid_wall_normals::Bool = false,
                              n_fluid::Integer = 0) where {D, T}
    S, K, B = typeof(meta).parameters[3:5]
    !fuse_predictor || (B === NoMDBC || B === SimpleMDBC || B <: ClonedPressureBoundary) || throw(ArgumentError("Fused predictors require NoMDBC, SimpleMDBC, or ClonedPressureBoundary support"))
    !fuse_corrector || (B === NoMDBC || B === SimpleMDBC || B <: ClonedPressureBoundary) || throw(ArgumentError("Fused correctors require NoMDBC, SimpleMDBC, or ClonedPressureBoundary support"))
    (!pack_vel_rho && !pack_vel_rho_p) || has_canonical_vel_rho(gpu) ||
        throw(ArgumentError("Packed VelRho support arrays require GPUParticles uploaded with canonical VelRho storage"))
    position_type(gpu) === position_float_type(meta) ||
        throw(ArgumentError("GPU positions and support-array metadata must use the same precision"))
    fc_blocks = if !fuse_corrector
        0
    elseif fused_corrector_blocks > 0
        Int(fused_corrector_blocks)
    else
        lanes = meta.GPULanesPerParticle <= 0 ? choose_lanes(length(gpu), Val(D)) : meta.GPULanesPerParticle
        cld(length(gpu) * lanes, choose_interaction_threads(length(gpu), meta.GPUInteractionThreads)) + (partitioned_images ? 1 : 0)
    end
    isph = meta.TimeSteppingMode isa ISPHTimeStepping
    use_part_salih = partitioned_salih && B === SalihBC && gpu.BoundarySlot === nothing
    bslots = use_part_salih ? GPUKernels.PartitionedWallSlots(Int32(n_fluid), Int32(length(gpu))) : gpu.BoundarySlot
    bcount = use_part_salih ? max(0, length(gpu) - Int(n_fluid)) :
        (gpu.BoundarySlot === nothing ? length(gpu) : length(gpu.GhostIndex))
    return GPUSupportArrays{D, T}(length(gpu); position_type = position_type(gpu),
        updated_mdbc = B <: ClonedPressureBoundary, no_penetration = B === UpdatedMDBCNoPenetration,
        free_slip_contact = B === FreeSlipMDBCNoPenetration, salih_bc = B === SalihBC,
        omit_salih_velocity = omit_salih_velocity && B === SalihBC,
        fluid_wall_normals = fluid_wall_normals && (B === SalihBC || (isph && B <: ClonedPressureBoundary)),
        shifting = !isph && (!meta.GPUCompactBuffers || S <: PlanarShifting || S <: ConsistentShifting),
        shifting_metric = !isph && !meta.GPUCompactBuffers,
        consistent_shifting = !isph && S <: ConsistentShifting,
        non_ale_shifting = !isph && S <: ConsistentShifting && shifting_ricci(S),
        antuono_diffusion,
        periodic_pmass,
        rk4 = meta.TimeSteppingMode isa RK4TimeStepping,
        isph,
        cache_interaction_fields = !isph && meta.GPUCacheInteractionFields,
        fuse_predictor,
        fuse_corrector,
        fused_corrector_blocks = fc_blocks,
        symmetric_interactions,
        pack_vel_rho = pack_vel_rho,
        pack_vel_rho_p = pack_vel_rho_p && meta.VariableResolution === nothing,
        pack_position = pack_position && meta.VariableResolution === nothing,
        acc_rate = gpu.AccRate,
        periodic = !isph && meta.Periodicity !== nothing && !torus_search_enabled(meta, kernel),
        dual_time_stepping = meta.TimeSteppingMode isa DualSPHysicsSymplectic,
        pairwise_timestep = !isph && !meta.GPULegacyTimestep && !(meta.TimeSteppingMode isa DualSPHysicsSymplectic),
        cache_periodic_queries = meta.TimeSteppingMode isa DualSPHysicsSymplectic && meta.TimeSteppingMode.cache_periodic_queries,
        periodic_images = periodic_images_enabled(meta,kernel),
        image_reach = meta.GPUCellSubdivision, image_x_reach = meta.GPUXCellSubdivision,
        image_max_cells = meta.GPUMaxCells, image_deterministic = meta.GPUDeterministicSort,
        partitioned_images, image_factor = periodic_image_factor(meta.Periodicity),
        reuse_predictors = meta.GPUCompactBuffers, share_pos_cells = meta.GPUCompactBuffers,
        pos_cells = gpu.CellID isa CuPosCellIDView{D, T} ? parent(gpu.CellID) : nothing,
        boundary_slots = bslots,
        boundary_count = bcount,
        rho0 = gpu.VelRho isa VelRho16Array ? Float64(gpu.VelRho.rho0) : 1000.0)
end

@inline function predictor_arrays(sup::GPUSupportArrays, gpu::GPUParticles)
    return sup.ReusePredictors ? (gpu.scratch.Position, gpu.scratch.Velocity) :
                                (sup.Positionₙ⁺, sup.Velocityₙ⁺)
end

@inline function predictor_density(sup::GPUSupportArrays, gpu::GPUParticles)
    return sup.ReusePredictors && has_canonical_vel_rho(gpu) ? gpu.scratch.Density : sup.ρₙ⁺
end

@inline function predictor_vel_rho(sup::GPUSupportArrays, gpu::GPUParticles)
    has_canonical_vel_rho(gpu) || return nothing
    return sup.ReusePredictors ? gpu.scratch.VelRho : sup.VelRhoₙ⁺
end

@inline accepted_vel_rho(gpu::GPUParticles) = gpu.VelRho

function fixed_predictors_kernel!(Positionₙ⁺, Velocityₙ⁺, VelRhoₙ⁺, Position, Velocity, VelRho, types, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds if types[i] == Fixed
        store_vec!(Positionₙ⁺, i, load_vec(Position, i))
        if VelRhoₙ⁺ isa AbstractVector{VelRhoP{2, Float32}} && VelRho isa AbstractVector{VelRhoP{2, Float32}}
            vr = load_vel_rho(VelRho, i)
            store_vel_rho_p!(VelRhoₙ⁺, i, vr.vel, vr.rho, vr.p)
        elseif VelRhoₙ⁺ !== nothing && VelRho !== nothing
            vr = load_vel_rho(VelRho, i)
            store_vel_rho!(VelRhoₙ⁺, i, vr.vel, vr.rho)
        else
            Velocityₙ⁺[i] = Velocity[i]
        end
    end
    return nothing
end

function initialize_fixed_predictors!(sup::GPUSupportArrays, gpu::GPUParticles)
    sup.ReusePredictors || return nothing
    n = length(gpu)
    n == 0 && return nothing
    position_half, velocity_half = predictor_arrays(sup, gpu)
    vel_rho_half = predictor_vel_rho(sup, gpu)
    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n, ELEMENTWISE_THREADS) fixed_predictors_kernel!(
        position_half, velocity_half, vel_rho_half, gpu.Position, gpu.Velocity, accepted_vel_rho(gpu), gpu.Type, Int32(n))
    return nothing
end

function GPUSupportArrays{D, T}(n::Integer, @nospecialize(meta::SimulationMetaData); @nospecialize(kernel = nothing), antuono_diffusion::Bool = false) where {D, T}
    S, K, B = typeof(meta).parameters[3:5]
    isph = meta.TimeSteppingMode isa ISPHTimeStepping
    return GPUSupportArrays{D, T}(n; position_type = position_float_type(meta),
        updated_mdbc = B <: ClonedPressureBoundary, no_penetration = B === UpdatedMDBCNoPenetration,
        free_slip_contact = B === FreeSlipMDBCNoPenetration, salih_bc = B === SalihBC,
        shifting = !isph && (!meta.GPUCompactBuffers || S <: PlanarShifting || S <: ConsistentShifting),
        shifting_metric = !isph && !meta.GPUCompactBuffers,
        consistent_shifting = !isph && S <: ConsistentShifting,
        non_ale_shifting = !isph && S <: ConsistentShifting && shifting_ricci(S),
        antuono_diffusion,
        rk4 = meta.TimeSteppingMode isa RK4TimeStepping,
        isph,
        share_pos_cells = meta.GPUCompactBuffers,
        pack_vel_rho = meta.GPUPackVelRho && meta.VariableResolution === nothing,
        pack_vel_rho_p = meta.GPUPackVelRhoP && (B === NoMDBC || B === SimpleMDBC || B === SalihBC) &&
            (meta.Periodicity === nothing || torus_search_enabled(meta, kernel)) && meta.VariableResolution === nothing,
        pack_position = meta.GPUPackPosition && meta.VariableResolution === nothing,
        cache_interaction_fields = !isph && meta.GPUCacheInteractionFields,
        periodic = !isph && meta.Periodicity !== nothing,
        dual_time_stepping = meta.TimeSteppingMode isa DualSPHysicsSymplectic,
        pairwise_timestep = !isph && !meta.GPULegacyTimestep && !(meta.TimeSteppingMode isa DualSPHysicsSymplectic),
        cache_periodic_queries = meta.TimeSteppingMode isa DualSPHysicsSymplectic && meta.TimeSteppingMode.cache_periodic_queries,
        periodic_images = periodic_images_enabled(meta,kernel),
        image_reach = meta.GPUCellSubdivision, image_x_reach = meta.GPUXCellSubdivision,
        image_max_cells = meta.GPUMaxCells, image_deterministic = meta.GPUDeterministicSort,
        image_factor = periodic_image_factor(meta.Periodicity))
end

"""
    uses_pos_cells(sup) -> Bool

Whether the pair loops read cell relative positions (positions of a higher
precision than the working precision).
"""
uses_pos_cells(sup::GPUSupportArrays) = sup.PosCells !== nothing

"""
    MotionArrays(SimGeometry, SimParticles) -> NamedTuple of device arrays

Prescribed motion parameters indexed by group marker, for use in kernels.
"""
function MotionArrays(SimGeometry::Vector{SPHGeometry{D, T}}, @nospecialize(SimParticles)) where {D, T}
    ngroups = max(1, Int(maximum(SimParticles.GroupMarker; init = 0)))
    has       = zeros(Bool, ngroups)
    velocity  = zeros(T, ngroups)
    start     = zeros(T, ngroups)
    duration  = zeros(T, ngroups)
    direction = zeros(SVector{D, T}, ngroups)
    move_particles = ones(Bool, ngroups)
    for geom in SimGeometry
        m = geom.Motion
        if m !== nothing
            g = geom.GroupMarker
            has[g]       = true
            velocity[g]  = m.Velocity
            start[g]     = m.StartTime
            duration[g]  = m.Duration
            direction[g] = m.Direction
            move_particles[g] = m.MoveParticles
        end
    end
    active = any(has) && any(==(Moving), SimParticles.Type)
    return (active = active, has = CuArray(has), velocity = CuArray(velocity), start = CuArray(start),
            duration = CuArray(duration), direction = CuArray(direction),
            move_particles = CuArray(move_particles))
end

#---------------------------------------------------------------
# Cell list rebuild with reordering of the persistent fields
#---------------------------------------------------------------

function grid_freeze_state(gpu, floating = nothing)
    bodies = floating !== nothing && floating.active && hasproperty(floating, :frozen)
    return (; types = gpu.Type, velocity = gpu.Velocity, acceleration = gpu.Acceleration,
        groups = gpu.GroupMarker, body = bodies ? floating.body : nothing,
        frozen_bodies = bodies ? floating.frozen : nothing)
end

function periodic_particle_state(gpu, floating = nothing)
    body = floating === nothing || !floating.active ? nothing :
        (; floating.nbodies, floating.body, floating.center, floating.center_n,
           floating.center_half, floating.constraints, floating.frozen)
    return (; types = gpu.Type, ghosts = isempty(gpu.GhostPoints) ? nothing : gpu.GhostPoints, slots = gpu.BoundarySlot,
        normals = gpu.GhostNormals, groups = gpu.GroupMarker, floating = body)
end

function log_frozen_particles!(cl, gpu, inverse_cutoff; logger = nothing, time = 0, iteration = 0)
    n = cl.newly_frozen
    n == 0 && return nothing
    # Event indices refer to the order before histogram/scatter reuses Perm.
    indices = CuArray(Array(view(cl.Perm, 1:n)))
    ids = Array(gpu.ID[indices])
    positions = Array(gpu.Position[indices])
    groups = Array(gpu.GroupMarker[indices])
    scale = bin_scale(cl.grid, inverse_cutoff)
    target = logger === nothing ? current_logger() : logger.Logger
    with_logger(target) do
        @warn "Fixed grid: froze $n particle(s) at time=$time s, step=$iteration; total frozen=$(cl.frozen_total)."
        for i in sortperm(ids)
            sides = GPUCellGrid.locked_grid_sides(positions[i], cl.grid, scale, cl.expansion)
            names = String[]
            for d in eachindex(cl.expansion), side in 1:2
                (sides & (UInt32(1) << (2d + side - 3))) == 0 && continue
                push!(names, (side == 1 ? "-" : "+") * ("x", "y", "z")[d])
            end
            reason = isempty(names) ? "floating body crossed a locked limit" : "locked limits=" * join(names, ",")
            @warn "Frozen particle ID=$(ids[i]), group=$(groups[i]), position=$(Tuple(positions[i])); $reason."
        end
    end
    logger === nothing || flush(logger.LoggerIo)
    cl.newly_frozen = 0
    return nothing
end

function boundary_indices_kernel!(slots, owners, sorted_slots, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        slot = sorted_slots[i]
        slots[i] = slot
        slot == 0 || (owners[slot] = i)
    end
    return nothing
end

function rebuild_epilogue_kernel!(slots, owners, sorted_slots,
                                  Positionₙ⁺, Velocityₙ⁺, VelRhoₙ⁺, PosCells,
                                  Position, Velocity, VelRho, types, CellID, gridarg, H, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        if sorted_slots !== nothing
            slot = sorted_slots[i]
            slots[i] = slot
            slot == 0 || (owners[slot] = i)
        end
        if Positionₙ⁺ !== nothing || PosCells !== nothing
            x = Position[i]
            if Positionₙ⁺ !== nothing && types[i] == Fixed
                Positionₙ⁺[i] = x
                if VelRhoₙ⁺ isa AbstractVector{VelRhoP{2, Float32}} && VelRho isa AbstractVector{VelRhoP{2, Float32}}
                    vr = load_vel_rho(VelRho, i)
                    store_vel_rho_p!(VelRhoₙ⁺, i, vr.vel, vr.rho, vr.p)
                elseif VelRhoₙ⁺ !== nothing && VelRho !== nothing
                    vr = load_vel_rho(VelRho, i)
                    store_vel_rho!(VelRhoₙ⁺, i, vr.vel, vr.rho)
                else
                    Velocityₙ⁺[i] = Velocity[i]
                end
            end
            GPUKernels.store_pos_cell!(PosCells, i, x, CellID, gridarg, H)
        end
    end
    return nothing
end

function launch_rebuild_epilogue!(gpu::GPUParticles, cl::CellListWorkspace, support, kernel, sorted_slots; grid_override = nothing)
    n = length(gpu)
    n == 0 && return nothing
    reuse_predictors = support !== nothing && support.ReusePredictors && !isempty(gpu.scratch.Velocity)
    position_half, velocity_half = reuse_predictors ? predictor_arrays(support, gpu) : (nothing, nothing)
    vel_rho_half = reuse_predictors ? predictor_vel_rho(support, gpu) : nothing
    pos_cells = support !== nothing && uses_pos_cells(support) ? support.PosCells : nothing
    sorted_slots === nothing && position_half === nothing && pos_cells === nothing && return nothing
    H = kernel === nothing ? zero(eltype(gpu.Density)) : kernel.H
    gdev = grid_override === nothing ? kernel_grid(cl) : grid_override[1]
    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n, ELEMENTWISE_THREADS) rebuild_epilogue_kernel!(
        gpu.BoundarySlot, gpu.GhostIndex, sorted_slots,
        position_half, velocity_half, vel_rho_half, pos_cells,
        gpu.Position, gpu.Velocity, accepted_vel_rho(gpu), gpu.Type, gpu.CellID, gdev, H, Int32(n))
    return nothing
end

"""
    rebuild_cell_list!(gpu, cl, InverseCutOff; constants = nothing, boundary_mode = NoMDBC(),
                       discard_acceleration = false, preserve_pressure = false,
                       prepared = false, support = nothing, floating = nothing, rotation = nothing, kernel = nothing)

Sort persistent particle state. Acceleration is preserved by default,
using idle velocity reorder scratch when its own destination is omitted.
`discard_acceleration = true` leaves acceleration in the old order: only use it
when a derivative evaluation will overwrite every entry before any reader,
including timestep reductions, floating forces and downloads. Single-neighbor
carried derivatives and body acceleration caches must also be refreshed.
When `support` holds cell relative positions (`uses_pos_cells`), `kernel`
(the `SPHKernelInstance`) is required and they are rewritten for the new order
and cells; the time step keeps them current until the next rebuild.
For fixed grids, escaped particles become `Frozen`. Pass `logger`, `time`
and `iteration` to record events in a simulation log; without `logger`, events
use Julia's current logger. Frozen density remains unchanged.
Pass the prepared `rotation` state when rotating particles are present, so its
stable reference owners follow the sorting permutation before scratch is reused.
`sort_inactive = false` leaves the reserved inactive cell in scatter order,
avoiding a quadratic insertion sort for large private particle pools. Active
cell ordering is unchanged; the default retains the full deterministic sort.
`inactive_particles = true` supplies particle types to exclude inactive reserves
from grid bounds and neighbor cells even on an expanding grid.
"""
function rebuild_cell_list!(@nospecialize(gpu::GPUParticles), @nospecialize(cl::CellListWorkspace), InverseCutOff;
                            prepared::Bool = false, @nospecialize(support = nothing), @nospecialize(floating = nothing), @nospecialize(rotation = nothing),
                            @nospecialize(divergence_cleaning = nothing),
                            @nospecialize(conservative_pressure = nothing),
                            @nospecialize(constants = nothing), @nospecialize(boundary_mode = NoMDBC()), discard_acceleration::Bool = false,
                            preserve_pressure::Bool = false, @nospecialize(kernel = nothing),
                            @nospecialize(logger = nothing), time = 0, iteration = 0, sort_inactive::Bool = true, inactive_particles::Bool = false,
                            @nospecialize(grid_override = nothing), @nospecialize(brick_zone_split = nothing),
                            @nospecialize(position_scratch = nothing), swap_position_scratch::Bool = false)
    support !== nothing && uses_pos_cells(support) && kernel === nothing &&
        throw(ArgumentError("Rebuilding with cell relative positions requires the SPH kernel."))
    if cl.periodicity !== nothing && cl.nrebuilds == 0 && floating === nothing
        any(==(Floating), Array(gpu.Type)) && throw(ArgumentError("Periodic floating-body rebuilds require the floating state"))
    end
    freeze_state = cl.fixed_grid || cl.frozen_total > 0 || inactive_particles ? grid_freeze_state(gpu, floating) : nothing
    if !prepared
        prepare_cell_grid!(cl, gpu.Position, InverseCutOff; freeze_state, periodic_state = periodic_particle_state(gpu, floating))
        sync_cell_grid!(cl)
        prepared = true
    end
    if cl.newly_frozen > 0
        freeze_body_state!(floating)
        log_frozen_particles!(cl, gpu, InverseCutOff; logger, time, iteration)
    end
    s = gpu.scratch
    reconstruct = isempty(s.Acceleration) && !isempty(gpu.Acceleration)
    pos_delta16 = s.Position isa PosDelta16View
    reconstruct_position = (isempty(s.Position) || pos_delta16) && !isempty(gpu.Position)
    reconstruct_velocity = isempty(s.Velocity) && !isempty(gpu.Velocity)
    reconstruct_density = isempty(s.Density) && !isempty(gpu.Density) && !(gpu.Density isa ConstScalarVector)
    reconstruct_id = isempty(s.ID) && !isempty(gpu.ID)
    reconstruct_type = isempty(s.Type) && !isempty(gpu.Type)
    reconstruct_gm = isempty(s.GroupMarker) && !isempty(gpu.GroupMarker)
    canonical_pos4 = has_canonical_pos4(gpu)
    canonical_vr = has_canonical_vel_rho(gpu)
    canonical_ar = has_canonical_acc_rate(gpu) && !reconstruct
    fields = filter(f -> (!canonical_pos4 || f !== :Position) && (!pos_delta16 || f !== :Position) && (!canonical_vr || !(f in (:Velocity, :Density))) && (!canonical_ar || f !== :Acceleration) && !isempty(getproperty(s, f)), PERSISTENT_FIELDS)
    compact_ghosts = gpu.BoundarySlot !== nothing
    reconstruct_bslot = compact_ghosts && isempty(s.BoundarySlot)
    pos_ext_owned = false
    pos_ext = if reconstruct_position
        if position_scratch !== nothing && length(position_scratch) == length(gpu) && eltype(position_scratch) === eltype(gpu.Position)
            position_scratch
        else
            pos_ext_owned = true
            similar(gpu.Position)
        end
    else
        nothing
    end
    srcs = (map(f -> getproperty(gpu, f), fields)...,
        (reconstruct_position ? (gpu.Position,) : ())...,
        (canonical_pos4 ? (gpu.Pos4,) : ())...,
        (canonical_vr ? (parent(gpu.VelRho),) : ())...,
        (canonical_ar ? (gpu.AccRate,) : ())...,
        (compact_ghosts && !reconstruct_bslot ? (gpu.BoundarySlot,) : ())..., cl.CellIDScratch)
    dsts = (map(f -> getproperty(s, f), fields)...,
        (reconstruct_position ? (pos_ext,) : ())...,
        (canonical_pos4 ? (s.Pos4,) : ())...,
        (canonical_vr ? (parent(s.VelRho),) : ())...,
        (canonical_ar ? (s.AccRate,) : ())...,
        (compact_ghosts && !reconstruct_bslot ? (s.BoundarySlot,) : ())..., gpu.CellID)

    grid = update_cell_list!(cl, gpu.Position, InverseCutOff, srcs, dsts; prepared, freeze_state, sort_inactive, particle_types = gpu.Type,
        grid_override, brick_zone_split)

    # Swap the two sets of persistent arrays.
    gpu.scratch = (
        Position = reconstruct_position ? s.Position : gpu.Position,
        Pos4 = canonical_pos4 ? gpu.Pos4 : s.Pos4,
        Velocity = reconstruct_velocity ? s.Velocity : gpu.Velocity,
        Density = reconstruct_density ? s.Density : gpu.Density,
        VelRho = canonical_vr ? gpu.VelRho : s.VelRho,
        ID = reconstruct_id ? s.ID : gpu.ID,
        Type = reconstruct_type ? s.Type : gpu.Type,
        GroupMarker = reconstruct_gm ? s.GroupMarker : gpu.GroupMarker,
        GhostPoints = compact_ghosts ? s.GhostPoints : gpu.GhostPoints,
        GhostNormals = compact_ghosts ? s.GhostNormals : gpu.GhostNormals,
        BoundarySlot = s.BoundarySlot,
        Acceleration = reconstruct ? s.Acceleration : gpu.Acceleration,
        AccRate = canonical_ar ? gpu.AccRate : s.AccRate,
    )
    old_pos_buf = gpu.Position
    swapped_pos = false
    if reconstruct_position
        if swap_position_scratch && !pos_ext_owned && pos_ext !== nothing && typeof(pos_ext) === typeof(gpu.Position)
            gpu.Position = pos_ext
            swapped_pos = true
        else
            copyto!(gpu.Position, pos_ext)
        end
    else
        gpu.Position = s.Position
    end
    if canonical_pos4
        gpu.Pos4 = s.Pos4
    end
    pos_raw = reconstruct_position ? (swapped_pos ? old_pos_buf : pos_ext) : (canonical_pos4 ? gpu.scratch.Pos4 : gpu.scratch.Position)
    if reconstruct_velocity
        n_vel = Int32(length(gpu))
        vel_raw = gpu.Velocity isa VecF16View ? parent(gpu.Velocity) : gpu.Velocity
        tmp_vel = eltype(pos_raw) === eltype(vel_raw) ? pos_raw :
            unsafe_wrap(CuArray, CuPtr{eltype(vel_raw)}(pointer(pos_raw)), Int(n_vel); own = false)
        GC.@preserve pos_raw begin
            @cuda threads=ELEMENTWISE_THREADS blocks=cld(n_vel, ELEMENTWISE_THREADS) gather_kernel!(
                cl.Perm, (vel_raw,), (tmp_vel,), n_vel)
            copyto!(vel_raw, tmp_vel)
        end
    else
        gpu.Velocity = s.Velocity
    end
    if reconstruct_density
        n_rho = Int32(length(gpu))
        rho_backing = reconstruct_velocity ? pos_raw : gpu.scratch.Velocity
        tmp_rho = unsafe_wrap(CuArray, CuPtr{eltype(gpu.Density)}(pointer(rho_backing)), Int(n_rho); own = false)
        GC.@preserve rho_backing begin
            @cuda threads=ELEMENTWISE_THREADS blocks=cld(n_rho, ELEMENTWISE_THREADS) gather_kernel!(
                cl.Perm, (gpu.Density,), (tmp_rho,), n_rho)
            copyto!(gpu.Density, tmp_rho)
        end
    elseif !(gpu.Density isa ConstScalarVector)
        gpu.Density = s.Density
    end
    if canonical_vr
        gpu.VelRho = s.VelRho
    end
    if canonical_ar
        gpu.AccRate = s.AccRate
    end
    if reconstruct_id || reconstruct_type || reconstruct_gm
        n_meta = Int32(length(gpu))
        raw_u8 = reinterpret(UInt8, pos_raw)
        id_bytes = reconstruct_id ? Int(n_meta) * sizeof(eltype(gpu.ID)) : 0
        gm_bytes = reconstruct_gm ? Int(n_meta) * sizeof(eltype(gpu.GroupMarker)) : 0
        tp_bytes = reconstruct_type ? Int(n_meta) * sizeof(ParticleType) : 0
        if reconstruct_id && reconstruct_type && reconstruct_gm && id_bytes + gm_bytes + tp_bytes <= length(raw_u8)
            tmp_id = reinterpret(eltype(gpu.ID), view(raw_u8, 1:id_bytes))
            tmp_gm = reinterpret(eltype(gpu.GroupMarker), view(raw_u8, (id_bytes + 1):(id_bytes + gm_bytes)))
            tmp_tp = reinterpret(ParticleType, view(raw_u8, (id_bytes + gm_bytes + 1):(id_bytes + gm_bytes + tp_bytes)))
            @cuda threads=ELEMENTWISE_THREADS blocks=cld(n_meta, ELEMENTWISE_THREADS) gather_kernel!(
                cl.Perm, (gpu.ID, gpu.GroupMarker, gpu.Type), (tmp_id, tmp_gm, tmp_tp), n_meta)
            copyto!(gpu.ID, tmp_id)
            copyto!(gpu.GroupMarker, tmp_gm)
            copyto!(gpu.Type, tmp_tp)
        else
            if reconstruct_id
                tmp_id = reinterpret(eltype(gpu.ID), view(raw_u8, 1:id_bytes))
                @cuda threads=ELEMENTWISE_THREADS blocks=cld(n_meta, ELEMENTWISE_THREADS) gather_kernel!(
                    cl.Perm, (gpu.ID,), (tmp_id,), n_meta)
                copyto!(gpu.ID, tmp_id)
            else
                gpu.ID = s.ID
            end
            if reconstruct_type
                tmp_tp = reinterpret(ParticleType, view(raw_u8, 1:tp_bytes))
                @cuda threads=ELEMENTWISE_THREADS blocks=cld(n_meta, ELEMENTWISE_THREADS) gather_kernel!(
                    cl.Perm, (gpu.Type,), (tmp_tp,), n_meta)
                copyto!(gpu.Type, tmp_tp)
            else
                gpu.Type = s.Type
            end
            if reconstruct_gm
                tmp_gm = reinterpret(eltype(gpu.GroupMarker), view(raw_u8, 1:gm_bytes))
                @cuda threads=ELEMENTWISE_THREADS blocks=cld(n_meta, ELEMENTWISE_THREADS) gather_kernel!(
                    cl.Perm, (gpu.GroupMarker,), (tmp_gm,), n_meta)
                copyto!(gpu.GroupMarker, tmp_gm)
            else
                gpu.GroupMarker = s.GroupMarker
            end
        end
    else
        gpu.ID          = s.ID
        gpu.Type        = s.Type
        gpu.GroupMarker = s.GroupMarker
    end
    if !compact_ghosts
        gpu.GhostPoints = s.GhostPoints
        gpu.GhostNormals = s.GhostNormals
    end
    if reconstruct
        # The old velocity (or position when velocity scratch is omitted) buffer is idle until fixed predictors are initialized.
        if !discard_acceleration
            n = Int32(length(gpu))
            acc_raw = gpu.Acceleration isa VecF16View ? parent(gpu.Acceleration) : gpu.Acceleration
            tmp_acc = if reconstruct_velocity
                eltype(pos_raw) === eltype(acc_raw) ? pos_raw :
                    unsafe_wrap(CuArray, CuPtr{eltype(acc_raw)}(pointer(pos_raw)), Int(n); own = false)
            else
                gpu.scratch.Velocity
            end
            GC.@preserve pos_raw begin
                @cuda threads=ELEMENTWISE_THREADS blocks=cld(n, ELEMENTWISE_THREADS) gather_kernel!(
                    cl.Perm, (acc_raw,), (tmp_acc,), n)
                copyto!(acc_raw, tmp_acc)
            end
        end
    else
        gpu.Acceleration = s.Acceleration
    end

    reorder_cleaning!(divergence_cleaning,cl.Perm,gpu.Type)
    reorder_conservative_pressure!(conservative_pressure, cl.Perm, cl.grid, cl.partitioned && cl.n_fluid >= 0 ? cl.n_fluid : nothing;
        p_scratch = pos_raw)
    if support !== nothing && support.ShiftVelocity !== nothing
        n_sv = Int32(length(support.ShiftVelocity))
        if n_sv > Int32(0)
            @cuda threads=ELEMENTWISE_THREADS blocks=cld(n_sv, ELEMENTWISE_THREADS) gather_kernel!(
                cl.Perm, (support.ShiftVelocity,), (support.∇Cᵢ,), n_sv)
            copyto!(support.ShiftVelocity, support.∇Cᵢ)
        end
    end
    if support !== nothing && support.FreeSurfaceMasks !== nothing
        fs_a, fs_b = support.FreeSurfaceMasks
        n_fs = Int32(length(fs_a))
        if n_fs > Int32(0)
            @cuda threads=ELEMENTWISE_THREADS blocks=cld(n_fs, ELEMENTWISE_THREADS) gather_kernel!(
                cl.Perm, (fs_a,), (fs_b,), n_fs)
            copyto!(fs_a, fs_b)
        end
    end
    update_rotation_indices!(rotation, cl)
    # Floating membership needs the reorder permutation before ghost compaction
    # reuses it. Retain frozen body members and the existing index-buffer size.
    floating === nothing || update_floating_indices!(floating, gpu.Type, cl; preserve_membership = true)
    # The reorder moved the ghost node owners: relist them in the new (cell)
    # order. Their number never changes, so the list keeps its length and
    # device pointer, and captured graphs stay valid.
    compact_ghosts || isempty(gpu.GhostIndex) || compact_nonzero!(cl, gpu.GhostPoints, gpu.GhostIndex)
    sorted_slots = if compact_ghosts
        if reconstruct_bslot
            n_bs = Int32(length(gpu))
            @cuda threads=ELEMENTWISE_THREADS blocks=cld(n_bs, ELEMENTWISE_THREADS) gather_kernel!(
                cl.Perm, (gpu.BoundarySlot,), (cl.CellIDScratch,), n_bs)
            cl.CellIDScratch
        else
            s.BoundarySlot
        end
    else
        nothing
    end
    launch_rebuild_epilogue!(gpu, cl, support, kernel, sorted_slots; grid_override)
    pos_ext_owned && CUDA.unsafe_free!(pos_ext)

    return grid
end

#---------------------------------------------------------------
# Time loop
#---------------------------------------------------------------

function UpdateMetaData!(SimMetaData, dt)
    SimMetaData.Iteration      += 1
    SimMetaData.CurrentTimeStep = dt
    SimMetaData.TotalTime      += dt
    return nothing
end

@inline next_output_time(SimMetaData) = output_deadline(SimMetaData, SimMetaData.OutputIterationCounter)
# Deadline of the interval that ends with output frame `counter`.
@inline output_deadline(SimMetaData, counter::Integer) = next_output_time(SimMetaData.OutputTimes, SimMetaData, counter)
# Deadline for the current output interval. The GPU frame counter is one
# based because it indexes the writer's file handle vector directly, so
# `interval * counter` here is the CPU's `interval * (counter + 1)` with its
# zero based counter. The deadline is clamped to the simulation end so the
# last interval never overshoots `SimulationTime` by up to one interval.
@inline function next_output_time(interval::Real, SimMetaData, counter::Integer = SimMetaData.OutputIterationCounter)
    return min(interval * counter, SimMetaData.SimulationTime)
end
@inline function next_output_time(times::AbstractVector, SimMetaData, counter::Integer = SimMetaData.OutputIterationCounter)
    idx = counter
    if idx <= length(times)
        return min(times[idx], SimMetaData.SimulationTime)
    else
        return SimMetaData.SimulationTime
    end
end

function _initial_output_offset(interval::Real, initial_time::Float64)
    initial_time <= 0.0 && return 0
    return floor(Int, initial_time / Float64(interval) + 1e-12)
end

function _initial_output_offset(times::AbstractVector, initial_time::Float64)
    initial_time <= 0.0 && return 0
    tol = 1e-12 * max(1.0, abs(initial_time))
    idx = findfirst(t -> Float64(t) > initial_time + tol, times)
    return idx === nothing ? length(times) : idx - 1
end

@inline maybe_sync(SimMetaData) = (SimMetaData.GPUSyncTimers && CUDA.synchronize(); nothing)

_format_timer_table(io::IO, timer::TimerOutput) = print_timer(io, timer; sortby = :name)

include("SPHCellListStep.jl")
include("SPHCellListLoop.jl")
include("SPHCellListDriver.jl")

end # module
