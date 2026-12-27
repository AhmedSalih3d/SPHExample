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
                            VR <: Union{Nothing, CuVector{<:AbstractVelRho{D, T}}},
                            AV <: AbstractVector{SVector{D, T}},
                            AR <: Union{Nothing, CuVector{AccRate{D, T}}},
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
                                                     VR <: Union{Nothing, CuVector{<:AbstractVelRho{D, T}}},
                                                     AV <: AbstractVector{SVector{D, T}},
                                                     AR <: Union{Nothing, CuVector{AccRate{D, T}}},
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
                                                     VR <: Union{Nothing, CuVector{<:AbstractVelRho{D, T}}},
                                                     AV <: AbstractVector{SVector{D, T}},
                                                     AR <: Union{Nothing, CuVector{AccRate{D, T}}}}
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
                                                     VR <: Union{Nothing, CuVector{<:AbstractVelRho{D, T}}}}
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

canonical_pos4_enabled(meta::SimulationMetaData{D, T}) where {D, T} =
    meta.GPUPackPosition && D == 3 && position_float_type(meta) === Float32 && meta.VariableResolution === nothing &&
    !(meta.TimeSteppingMode isa DualSPHysicsSymplectic) && !(meta.TimeSteppingMode isa ISPHTimeStepping)

canonical_vel_rho_enabled(meta::SimulationMetaData{D, T}) where {D, T} =
    meta.GPUPackVelRho && D == 3 && T === Float32 &&
    !(meta.TimeSteppingMode isa DualSPHysicsSymplectic) && !(meta.TimeSteppingMode isa ISPHTimeStepping)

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
                          reconstruct_density::Bool = false,
                          boundary_only::Bool = false, salih_bc::Bool = false,
                          partitioned_salih::Bool = false,
                          pack_vel_rho::Bool = false,
                          pack_vel_rho_p::Bool = false,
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
        scratch_position = similar(Position)
    end
    use_vel_rho = pack_vel_rho && D == 3 && T === Float32
    use_vel_rho_p = !use_vel_rho && pack_vel_rho_p && D == 2 && T === Float32
    if use_vel_rho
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
        Density = CuArray(SimParticles.Density)
        scratch_velocity = CuVector{SVector{D, T}}(undef, n)
        scratch_density = CuVector{T}(undef, reconstruct_density ? 0 : n)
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
        ID            = CuVector{I}(undef, n),
        Type          = CuVector{ParticleType}(undef, n),
        GroupMarker   = CuVector{G}(undef, n),
        GhostPoints   = similar(GhostPoints, compact_ghosts ? 0 : length(GhostPoints)),
        GhostNormals  = similar(GhostNormals, compact_ghosts ? 0 : length(GhostNormals)),
        BoundarySlot  = CuVector{Int32}(undef, compact_ghosts ? n : 0),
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
        reconstruct_density = is_isph,
        boundary_only = compact,
        salih_bc = B === SalihBC,
        partitioned_salih = partitioned_salih && B === SalihBC,
        pack_vel_rho, pack_vel_rho_p, pack_position,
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
    vel_rho = stage_vr ? pinned(eltype(gpu.VelRho), length(gpu.VelRho)) : nothing
    acc_rate = stage_ar ? pinned(eltype(gpu.AccRate), length(gpu.AccRate)) : nothing
    buffers = AbstractVector[
        if stage_pos4 && f === :Position
            Pos4PosView(pos4)
        elseif stage_vr && f === :Velocity
            VelRhoVelView(vel_rho)
        elseif stage_vr && f === :Density
            VelRhoRhoView(vel_rho)
        elseif stage_ar && f === :Acceleration
            AccRateAccView(acc_rate)
        elseif f === :Pressure && extra_pressure !== nothing
            pinned(eltype(extra_pressure), length(extra_pressure))
        elseif f === :FreeSurface && extra_free_surface !== nothing
            pinned(eltype(extra_free_surface), length(extra_free_surface))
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
    elseif f === :Density && gpu.Density isa CuVector
        _copy_async_raw!(ptr, gpu.Density, nb)
    elseif f === :Acceleration && gpu.Acceleration isa CuVector
        _copy_async_raw!(ptr, gpu.Acceleration, nb)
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
    dl.vel_rho === nothing || copy_async!(dl.vel_rho, gpu.VelRho)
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
    vel_rho = need_vr ? similar(prototype.vel_rho) : nothing
    need_ar = prototype.acc_rate !== nothing &&
        (selected === nothing || (:Acceleration in selected))
    acc_rate = need_ar ? similar(prototype.acc_rate) : nothing
    buffers = AbstractVector[
        if prototype.pos4 !== nothing && f === :Position
            need_pos4 ? Pos4PosView(pos4) : eltype(buf)[]
        elseif prototype.vel_rho !== nothing && f === :Velocity
            need_vr ? VelRhoVelView(vel_rho) : eltype(buf)[]
        elseif prototype.vel_rho !== nothing && f === :Density
            need_vr ? VelRhoRhoView(vel_rho) : eltype(buf)[]
        elseif prototype.acc_rate !== nothing && f === :Acceleration
            need_ar ? AccRateAccView(acc_rate) : eltype(buf)[]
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
                              boundary_slots = nothing, boundary_count::Integer = n) where {D, T, TP}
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
    rate_buf = isph ? CUDA.zeros(T, 0) : (acc_rate === nothing ? CUDA.zeros(T, n) : AccRateRateView(acc_rate))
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
                              pack_vel_rho::Bool = (gpu.VelRho isa CuVector{VelRho{D, T}}) && meta.GPUPackVelRho,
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
        cld(length(gpu) * lanes, meta.GPUInteractionThreads) + (partitioned_images ? 1 : 0)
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
        boundary_count = bcount)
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
    reuse_predictors = support !== nothing && support.ReusePredictors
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
                            @nospecialize(grid_override = nothing), @nospecialize(brick_zone_split = nothing))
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
    reconstruct_density = isempty(s.Density) && !isempty(gpu.Density)
    canonical_pos4 = has_canonical_pos4(gpu)
    canonical_vr = has_canonical_vel_rho(gpu)
    canonical_ar = has_canonical_acc_rate(gpu) && !reconstruct
    fields = filter(f -> (!canonical_pos4 || f !== :Position) && (!canonical_vr || !(f in (:Velocity, :Density))) && (!canonical_ar || f !== :Acceleration) && !isempty(getproperty(s, f)), PERSISTENT_FIELDS)
    compact_ghosts = gpu.BoundarySlot !== nothing
    srcs = (map(f -> getproperty(gpu, f), fields)...,
        (canonical_pos4 ? (gpu.Pos4,) : ())...,
        (canonical_vr ? (gpu.VelRho,) : ())...,
        (canonical_ar ? (gpu.AccRate,) : ())...,
        (compact_ghosts ? (gpu.BoundarySlot,) : ())..., cl.CellIDScratch)
    dsts = (map(f -> getproperty(s, f), fields)...,
        (canonical_pos4 ? (s.Pos4,) : ())...,
        (canonical_vr ? (s.VelRho,) : ())...,
        (canonical_ar ? (s.AccRate,) : ())...,
        (compact_ghosts ? (s.BoundarySlot,) : ())..., gpu.CellID)

    grid = update_cell_list!(cl, gpu.Position, InverseCutOff, srcs, dsts; prepared, freeze_state, sort_inactive, particle_types = gpu.Type,
        grid_override, brick_zone_split)

    # Swap the two sets of persistent arrays.
    gpu.scratch = (
        Position = gpu.Position,
        Pos4 = canonical_pos4 ? gpu.Pos4 : s.Pos4,
        Velocity = gpu.Velocity, Density = reconstruct_density ? s.Density : gpu.Density,
        VelRho = canonical_vr ? gpu.VelRho : s.VelRho,
        ID = gpu.ID, Type = gpu.Type,
        GroupMarker = gpu.GroupMarker,
        GhostPoints = compact_ghosts ? s.GhostPoints : gpu.GhostPoints,
        GhostNormals = compact_ghosts ? s.GhostNormals : gpu.GhostNormals,
        BoundarySlot = s.BoundarySlot,
        Acceleration = reconstruct ? s.Acceleration : gpu.Acceleration,
        AccRate = canonical_ar ? gpu.AccRate : s.AccRate,
    )
    gpu.Position      = s.Position
    if canonical_pos4
        gpu.Pos4 = s.Pos4
    end
    gpu.Velocity      = s.Velocity
    if reconstruct_density
        n_rho = Int32(length(gpu))
        tmp_rho = view(reinterpret(eltype(gpu.Density), gpu.scratch.Velocity), 1:Int(n_rho))
        @cuda threads=ELEMENTWISE_THREADS blocks=cld(n_rho, ELEMENTWISE_THREADS) gather_kernel!(
            cl.Perm, (gpu.Density,), (tmp_rho,), n_rho)
        copyto!(gpu.Density, tmp_rho)
    else
        gpu.Density = s.Density
    end
    if canonical_vr
        gpu.VelRho = s.VelRho
    end
    if canonical_ar
        gpu.AccRate = s.AccRate
    end
    gpu.ID            = s.ID
    gpu.Type          = s.Type
    gpu.GroupMarker   = s.GroupMarker
    if !compact_ghosts
        gpu.GhostPoints = s.GhostPoints
        gpu.GhostNormals = s.GhostNormals
    end
    if reconstruct
        # The old velocity buffer is idle until fixed predictors are initialized.
        if !discard_acceleration
            n = Int32(length(gpu))
            @cuda threads=ELEMENTWISE_THREADS blocks=cld(n, ELEMENTWISE_THREADS) gather_kernel!(
                cl.Perm, (gpu.Acceleration,), (gpu.scratch.Velocity,), n)
            copyto!(gpu.Acceleration, gpu.scratch.Velocity)
        end
    else
        gpu.Acceleration = s.Acceleration
    end

    reorder_cleaning!(divergence_cleaning,cl.Perm,gpu.Type)
    reorder_conservative_pressure!(conservative_pressure, cl.Perm, cl.grid, cl.partitioned && cl.n_fluid >= 0 ? cl.n_fluid : nothing)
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
    launch_rebuild_epilogue!(gpu, cl, support, kernel, compact_ghosts ? s.BoundarySlot : nothing; grid_override)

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

#---------------------------------------------------------------
# Launch sequence of one time step
#---------------------------------------------------------------

# Time a phase (and wait for the GPU) only when `timed` is set; otherwise
# just enqueue it, so that the same code can be captured into a graph.
macro phase(hg, name, timed, ex)
    quote
        if $(esc(timed))
            TimerOutputs.@timeit $(esc(hg)) $(esc(name)) begin
                $(esc(ex))
                CUDA.synchronize()
            end
        else
            $(esc(ex))
        end
    end
end

mutable struct StepContext
    gpu::Any
    cl::Any
    sup::Any
    red::Any
    motion::Any
    floating::Any
    external_forces::Any
    damping::Any
    divergence_cleaning::Any
    conservative_pressure::Any
    rotation::Any
    open_boundary::Any
    state::Any
    SimKernel::Any
    SimConstants::Any
    SimDensityDiffusion::Any
    SimViscosity::Any
    FlagKernel::Any
    FlagShift::Any
    UseMDBC::Bool
    SingleNeighbor::Bool
    threads::Int
    lanes::Any
    bforces::Any
    radial::Any
    scalar_sps::Any
    preload_types::Any
    symmetric_interactions::Bool
    interaction_always_inline::Bool
    interaction_fastmath::Bool
    HourGlass::TimerOutput
    boundary_mode::Any
    mdbc_threads::Any
    mdbc_lanes::Any
    short_row_bit_walk::Any
    frozen_particles::Any
    cache_final_state::Bool
    fuse_predictor::Bool
    fuse_corrector::Bool
    diagnostics::Any
    periodic_cell_coordinates::Bool
    logger::Any
    density_observer::Any
    pair_signal::Any
    stationary_walls::Bool
    ghost_cache::Any
    wall_dispatch::Any
    use_vel_rho::Bool
    cell_overflow::Any
    spherical_row_clip::Any
    rebuild_skin::Any
    rebuild_limit::Any
    net_disp_rebuild::Bool
    l2_policy::Any
    tensile_instability_control::Any
    rk4_state::Any
    torus_search::Any
    StepContext() = new()
end

function _make_step_context()
    return StepContext()
end

Base.get(ctx::StepContext, key::Symbol, default) = hasfield(StepContext, key) ? getfield(ctx, key) : default

_with_state(@nospecialize(ctx::NamedTuple), @nospecialize(state)) = merge(ctx, (; state))
function _with_state(ctx::StepContext, @nospecialize(state))
    c = StepContext()
    for i in 1:fieldcount(StepContext)
        setfield!(c, i, getfield(ctx, i))
    end
    c.state = state
    return c
end

function prepare_state_caches!(@nospecialize(ctx), @nospecialize(step))
    (; gpu, sup, SimConstants, boundary_mode) = ctx
    launch_prepare_interactions!(gpu.Position, step; inverse_density = sup.InvDensity,
        pressure = sup.Pressure, Density = gpu.Density, ParticleType = gpu.Type,
        SimConstants, boundary_mode)
    return nothing
end

# Periodic neighbour search of the interaction and pressure-correction kernels.
function search_periodicity(@nospecialize(ctx))
    torus = get(ctx, :torus_search, nothing)
    return torus === nothing ? ctx.cl.periodicity : torus
end

# Recompute scratch boundary data after every reorder and at both evaluated states.
@inline periodic_bounds(sup) = isempty(sup.PeriodicBounds) ? nothing : sup.PeriodicBounds
function prepare_periodic_bounds!(@nospecialize(ctx), @nospecialize(position), @nospecialize(step))
    (ctx.sup.PeriodicImages !== nothing || isempty(ctx.sup.PeriodicBounds)) && return nothing
    GPUKernels.launch_periodic_halo!(ctx.sup.PeriodicBounds, position, ctx.gpu.CellID,
        ctx.cl.grid_dev, ctx.SimKernel.H, step)
    return nothing
end

function _cp_ale_bundle(@nospecialize(ctx))
    cp = get(ctx, :conservative_pressure, nothing)
    _cp_uses_advect_shift(cp) || return nothing
    ws = cp.ws
    isempty(ws.shift_vel) && return nothing
    use_vmas = _cp_uses_var_mass(cp) && !isempty(ws.pmass)
    return (; shift_vel = ws.shift_vel,
              pmass = use_vmas ? ws.pmass : nothing,
              pmass_half = use_vmas ? ws.pmass_half : nothing,
              dm_dt = use_vmas ? ws.dm_dt : nothing)
end

function predictor_outputs(@nospecialize(ctx))
    (; gpu, sup, cl, SimKernel) = ctx
    position, velocity = predictor_arrays(sup, gpu)
    density = predictor_density(sup, gpu)
    use_vel_rho = get(ctx, :use_vel_rho, has_canonical_vel_rho(gpu))
    return (; position, velocity, density,
        source_position = gpu.Position, source_velocity = gpu.Velocity, source_density = gpu.Density,
        source_vel_rho = use_vel_rho ? accepted_vel_rho(gpu) : nothing,
        types = gpu.Type, pos_cells = sup.PosCellsₙ⁺, cell_ids = gpu.CellID, grid = kernel_grid(cl),
        H = SimKernel.H, inverse_density = sup.InvDensityₙ⁺, pressure = sup.Pressureₙ⁺,
        vel_rho = use_vel_rho ? predictor_vel_rho(sup, gpu) : nothing,
        cell_overflow = get(ctx, :cell_overflow, nothing),
        boundary_mode = get(ctx, :boundary_mode, NoMDBC()),
        reuse_predictors = Val(sup.ReusePredictors),
        store_acc = Val(get(ctx, :density_observer, nothing) !== nothing),
        shift_velocity = sup.ShiftVelocity,
        shift_velocity_out = sup.ShiftVelocityₙ⁺,
        flag_shift = ctx.FlagShift,
        h = SimKernel.h,
        cp_ale = _cp_ale_bundle(ctx))
end

function allocate_rk4_state(gpu::GPUParticles{D, T}, sup::GPUSupportArrays, divergence_cleaning, floating;
                            fuse_stages::Bool = false) where {D, T}
    n = length(gpu)
    TP = position_type(gpu)
    stage_b = if fuse_stages
        if gpu.Pos4 !== nothing
            pos4_b = CuVector{Pos4{D, TP}}(undef, n)
            fill!(pos4_b, Pos4{D, TP}(zero(SVector{D, TP}), zero(TP)))
            pos_b = Pos4PosView(pos4_b)
        else
            pos4_b = nothing
            pos_b = CUDA.zeros(SVector{D, TP}, n)
        end
        vr_acc = accepted_vel_rho(gpu)
        if vr_acc !== nothing
            vr_b = similar(vr_acc)
            vel_b = VelRhoVelView(vr_b)
            rho_b = VelRhoRhoView(vr_b)
        else
            vr_b = nothing
            vel_b = CUDA.zeros(SVector{D, T}, n)
            rho_b = CUDA.zeros(T, n)
        end
        pc_b = sup.PosCellsₙ⁺ === nothing ? nothing : similar(sup.PosCellsₙ⁺)
        inv_b = sup.InvDensityₙ⁺ === nothing ? nothing : similar(sup.InvDensityₙ⁺)
        prs_b = sup.Pressureₙ⁺ === nothing ? nothing : similar(sup.Pressureₙ⁺)
        sv_b = sup.ShiftVelocity === nothing ? nothing : CUDA.zeros(SVector{D, T}, n)
        (; position = pos_b, pos4 = pos4_b, velocity = vel_b, density = rho_b, vel_rho = vr_b,
           pos_cells = pc_b, inv_density = inv_b, pressure = prs_b, shift_velocity = sv_b)
    else
        nothing
    end
    return (; pos_sum = CUDA.zeros(SVector{D, TP}, n),
              vel_sum = CUDA.zeros(SVector{D, T}, n),
              rho_sum = CUDA.zeros(T, n),
              psi_sum = divergence_cleaning === nothing ? nothing : CUDA.zeros(T, n),
              floating = prepare_floating_rk4(floating),
              stage_b)
end

function rk4_stage_outputs(@nospecialize(ctx), rk4, ::Val{Stage}; reset_signal = nothing) where {Stage}
    (; gpu, sup, cl, SimKernel) = ctx
    use_vel_rho = get(ctx, :use_vel_rho, has_canonical_vel_rho(gpu))
    pos_a, vel_a = predictor_arrays(sup, gpu)
    rho_a = predictor_density(sup, gpu)
    vr_a = use_vel_rho ? predictor_vel_rho(sup, gpu) : nothing
    sb = rk4.stage_b
    dst_pos, dst_vel, dst_rho, dst_vr, dst_pc, dst_inv, dst_prs, reuse_pred = if Stage == 2
        sb.position, sb.velocity, sb.density, sb.vel_rho, sb.pos_cells, sb.inv_density, sb.pressure, Val(false)
    else
        pos_a, vel_a, rho_a, vr_a, sup.PosCellsₙ⁺, sup.InvDensityₙ⁺, sup.Pressureₙ⁺, Val(sup.ReusePredictors)
    end
    stg_vel, stg_vr = if Stage == 1
        gpu.Velocity, use_vel_rho ? accepted_vel_rho(gpu) : nothing
    elseif Stage == 2
        vel_a, vr_a
    else
        sb.velocity, sb.vel_rho
    end
    sv_in, sv_out = if sup.ShiftVelocity === nothing
        nothing, nothing
    elseif Stage == 1
        sup.ShiftVelocity, sup.ShiftVelocityₙ⁺
    elseif Stage == 2
        sup.ShiftVelocityₙ⁺, sb.shift_velocity
    else
        sb.shift_velocity, sup.ShiftVelocityₙ⁺
    end
    return (; position = dst_pos, velocity = dst_vel, density = dst_rho,
        source_position = gpu.Position, source_velocity = gpu.Velocity, source_density = gpu.Density,
        source_vel_rho = use_vel_rho ? accepted_vel_rho(gpu) : nothing,
        stage_velocity = stg_vel, stage_vel_rho = stg_vr,
        pos_sum = rk4.pos_sum, vel_sum = rk4.vel_sum, rho_sum = rk4.rho_sum,
        rk4_stage = Val(Stage),
        types = gpu.Type, pos_cells = dst_pc, cell_ids = gpu.CellID, grid = kernel_grid(cl),
        H = SimKernel.H, inverse_density = dst_inv, pressure = dst_prs,
        vel_rho = dst_vr,
        cell_overflow = get(ctx, :cell_overflow, nothing),
        boundary_mode = get(ctx, :boundary_mode, NoMDBC()),
        reuse_predictors = reuse_pred,
        store_acc = Val(false),
        shift_velocity = sv_in,
        shift_velocity_out = sv_out,
        flag_shift = ctx.FlagShift,
        h = SimKernel.h,
        reset_signal)
end

function rk4_final_outputs(@nospecialize(ctx), rk4; zero_wall_partials::Bool = true)
    (; gpu, sup, cl) = ctx
    position_half, velocity_half = predictor_arrays(sup, gpu)
    density_half = predictor_density(sup, gpu)
    use_vel_rho = get(ctx, :use_vel_rho, has_canonical_vel_rho(gpu))
    cache_final = get(ctx, :cache_final_state, false)
    floating = get(ctx, :floating, nothing)
    has_floating = floating !== nothing && floating.active
    has_moving = ctx.motion.active || get(ctx, :rotation, nothing) !== nothing
    return (; position = gpu.Position, velocity = gpu.Velocity, density = gpu.Density,
        position_half, velocity_half, density_half,
        pos_sum = rk4.pos_sum, vel_sum = rk4.vel_sum, rho_sum = rk4.rho_sum,
        rk4_final = Val(true),
        vel_rho = use_vel_rho ? accepted_vel_rho(gpu) : nothing,
        vel_rho_half = use_vel_rho ? predictor_vel_rho(sup, gpu) : nothing,
        types = gpu.Type, pos_cells = sup.PosCells, cell_ids = gpu.CellID, grid = kernel_grid(cl),
        inverse_density = sup.InvDensityₙ⁺,
        next_inverse_density = cache_final ? sup.InvDensity : nothing,
        next_pressure = cache_final ? sup.Pressure : nothing,
        cell_overflow = get(ctx, :cell_overflow, nothing),
        partials = sup.FusedStepPartials,
        boundary_mode = get(ctx, :boundary_mode, NoMDBC()),
        damping = get(ctx, :damping, ()),
        motion = ctx.motion,
        groups = gpu.GroupMarker,
        has_floating = Val(has_floating),
        has_moving = Val(has_moving),
        ghost_points = (has_moving && !isempty(gpu.GhostPoints)) ? gpu.GhostPoints : nothing,
        ghost_normals = (has_moving && !isempty(gpu.GhostNormals)) ? gpu.GhostNormals : nothing,
        boundary_slots = has_moving ? gpu.BoundarySlot : nothing,
        store_rate = Val(false),
        zero_wall_partials = Val(zero_wall_partials),
        shift_velocity = sup.ShiftVelocityₙ⁺ !== nothing ? sup.ShiftVelocityₙ⁺ : sup.ShiftVelocity,
        shift_velocity_out = sup.ShiftVelocity,
        flag_shift = ctx.FlagShift)
end

function corrector_outputs(@nospecialize(ctx); zero_wall_partials::Bool = true)
    (; gpu, sup, cl, SingleNeighbor) = ctx
    position_half, velocity_half = predictor_arrays(sup, gpu)
    density_half = predictor_density(sup, gpu)
    use_vel_rho = get(ctx, :use_vel_rho, has_canonical_vel_rho(gpu))
    cache_final = get(ctx, :cache_final_state, false)
    floating = get(ctx, :floating, nothing)
    has_floating = floating !== nothing && floating.active
    has_moving = ctx.motion.active || get(ctx, :rotation, nothing) !== nothing
    return (; position = gpu.Position, velocity = gpu.Velocity, density = gpu.Density,
        position_half, velocity_half, density_half,
        vel_rho = use_vel_rho ? accepted_vel_rho(gpu) : nothing,
        vel_rho_half = use_vel_rho ? predictor_vel_rho(sup, gpu) : nothing,
        types = gpu.Type, pos_cells = sup.PosCells, cell_ids = gpu.CellID, grid = kernel_grid(cl),
        inverse_density = sup.InvDensityₙ⁺,
        next_inverse_density = cache_final ? sup.InvDensity : nothing,
        next_pressure = cache_final ? sup.Pressure : nothing,
        cell_overflow = get(ctx, :cell_overflow, nothing),
        partials = sup.FusedStepPartials,
        boundary_mode = get(ctx, :boundary_mode, NoMDBC()),
        damping = get(ctx, :damping, ()),
        has_floating = Val(has_floating),
        has_moving = Val(has_moving),
        ghost_points = (has_moving && !isempty(gpu.GhostPoints)) ? gpu.GhostPoints : nothing,
        ghost_normals = (has_moving && !isempty(gpu.GhostNormals)) ? gpu.GhostNormals : nothing,
        boundary_slots = has_moving ? gpu.BoundarySlot : nothing,
        store_rate = Val(SingleNeighbor),
        zero_wall_partials = Val(zero_wall_partials),
        shift_velocity = sup.ShiftVelocityₙ⁺ !== nothing ? sup.ShiftVelocityₙ⁺ : sup.ShiftVelocity,
        shift_velocity_out = sup.ShiftVelocity,
        flag_shift = ctx.FlagShift,
        cp_ale = _cp_ale_bundle(ctx))
end

simulation_pair_signal(::Nothing, particle_count, configuration, integration_blocks; dynamic_partition::Bool = false) = nothing
function simulation_pair_signal(signal, particle_count, configuration, integration_blocks; dynamic_partition::Bool = false)
    blocks = cld(particle_count * configuration.lanes_per_particle, configuration.interaction_threads)
    # Partitioned Fluid + Wall launches can total `blocks + 1` blocks (or `2 * blocks`
    # when open boundaries keep full-domain launch counts so CUDA graphs survive
    # emission/retirement without invalidation); allocate disjoint slots for both.
    slots = configuration.partitioned_cell_list ? (dynamic_partition ? 2 * blocks : blocks + 1) : blocks
    if get(configuration, :symmetric_interactions, false)
        sym_slots = symmetric_interaction_blocks(particle_count, SYMMETRIC_DEFAULT_THREADS)
        slots = max(slots, configuration.partitioned_cell_list ? (2 * sym_slots + 2) : sym_slots)
    end
    return PairSignalPartials(CUDA.zeros(eltype(signal), slots), CUDA.zeros(eltype(signal), integration_blocks))
end

function symmetric_interactions_enabled(meta::SimulationMetaData{D,T,S,K,B}, kernel, diffusion, viscosity;
                                        floating, external_forces, rotation, open_boundary,
                                        divergence_cleaning = nothing, conservative_pressure = nothing,
                                        density_observer = nothing) where {D,T,S,K,B}
    return meta.GPUSymmetricInteractions && !meta.GPUTensileInstabilityControl && meta.GPURadialInteractions &&
        radial_interactions_supported(kernel, diffusion, viscosity) &&
        symmetric_interactions_supported(kernel, diffusion, viscosity) &&
        T === Float32 && position_float_type(meta) === Float32 && D in (2, 3) &&
        S === NoShifting && K === NoKernelOutput && (B === NoMDBC || B === SimpleMDBC) &&
        meta.Periodicity === nothing && meta.VariableResolution === nothing &&
        !(meta.TimeSteppingMode isa DualSPHysicsSymplectic) &&
        !meta.GPUSparseGrid &&
        (floating === nothing || !floating.active) && isempty(external_forces) &&
        rotation === nothing && open_boundary === nothing &&
        divergence_cleaning === nothing && conservative_pressure === nothing && density_observer === nothing
end

function _cp_supports_stage_fusion(meta::SimulationMetaData{D,T,S,K,B}, cp, viscosity, open_boundary;
                                   floating = nothing, for_corrector::Bool = false) where {D,T,S,K,B}
    cp === nothing && return true
    cfg = hasproperty(cp, :cfg) ? cp.cfg : cp
    nu0 = (viscosity !== nothing && hasproperty(viscosity, :ν₀)) ? Float64(viscosity.ν₀) : 0.0
    no_fs_masks = !(S <: ConsistentShifting && S.parameters[4])
    base_ok = meta.GPUPartitionedCellList &&
        (meta.TimeSteppingMode isa SymplecticTimeStepping || meta.TimeSteppingMode isa SingleNeighborTimeStepping) &&
        !(meta.VariableResolution === nothing && D == 2 && B === NoMDBC && meta.GPUBoundaryForces) &&
        (meta.Periodicity === nothing || torus_search_enabled(meta)) &&
        open_boundary === nothing &&
        !cfg.apply_to_density &&
        !(cfg.conservative_viscosity > zero(cfg.conservative_viscosity) && nu0 > 0) &&
        no_fs_masks
    for_corrector || return base_ok
    return base_ok &&
        (floating === nothing || !floating.active)
end

function predictor_fusion_enabled(meta::SimulationMetaData{D,T,S,K,B}; motion, floating,
                                  external_forces, rotation, open_boundary,
                                  divergence_cleaning = nothing, conservative_pressure = nothing,
                                  viscosity = nothing,
                                  symmetric_interactions::Bool = false,
                                  lanes::Int = 1, kernel = nothing) where {D,T,S,K,B}
    rk4_3d_cloned_sph = D == 3 && B <: ClonedPressureBoundary && meta.GPUSphericalRowClip && meta.GPUCellSubdivision >= 2
    shift_ok = (S === NoShifting) || (S <: ConsistentShifting && D == 2 && lanes == 1)
    periodic_ok = meta.Periodicity === nothing || torus_search_enabled(meta, kernel) ||
        (periodic_images_enabled(meta, kernel) && lanes == 1)
    scheme_ok = (B === NoMDBC || B === SimpleMDBC || B <: ClonedPressureBoundary) &&
                ((meta.TimeSteppingMode isa SymplecticTimeStepping && shift_ok && periodic_ok) ||
                 (meta.TimeSteppingMode isa RK4TimeStepping && S === NoShifting && meta.Periodicity === nothing &&
                  divergence_cleaning === nothing && !rk4_3d_cloned_sph))
    cp_ok = _cp_supports_stage_fusion(meta, conservative_pressure, viscosity, open_boundary; for_corrector = false)
    rotation_ok = rotation === nothing || meta.TimeSteppingMode isa SymplecticTimeStepping
    return !symmetric_interactions && meta.GPUFusePredictor && meta.GPUInteractionFastMath &&
        scheme_ok && cp_ok &&
        meta.VariableResolution === nothing && !motion.active &&
        (floating === nothing || !floating.active) && isempty(external_forces) &&
        rotation_ok && open_boundary === nothing
end

function corrector_fusion_enabled(meta::SimulationMetaData{D,T,S,K,B}; motion, floating,
                                  external_forces, rotation, open_boundary,
                                  damping = (), divergence_cleaning = nothing, conservative_pressure = nothing,
                                  viscosity = nothing,
                                  density_observer = nothing, diagnostics = nothing,
                                  symmetric_interactions::Bool = false,
                                  lanes::Int = 1, kernel = nothing) where {D,T,S,K,B}
    ordinary_floating = floating === nothing || !floating.active || !hasproperty(floating, :mechanics)
    rk4_3d_cloned_sph = D == 3 && B <: ClonedPressureBoundary && meta.GPUSphericalRowClip && meta.GPUCellSubdivision >= 2
    shift_ok = (S === NoShifting) || (S <: ConsistentShifting && D == 2 && lanes == 1)
    periodic_ok = meta.Periodicity === nothing || torus_search_enabled(meta, kernel) ||
        (periodic_images_enabled(meta, kernel) && lanes == 1)
    rk4_floating_ok = ordinary_floating && !(B <: ClonedPressureBoundary && floating !== nothing && floating.active)
    scheme_ok = (B === NoMDBC || B === SimpleMDBC || B <: ClonedPressureBoundary) &&
                (((meta.TimeSteppingMode isa SymplecticTimeStepping || meta.TimeSteppingMode isa SingleNeighborTimeStepping) &&
                    shift_ok && periodic_ok && ordinary_floating) ||
                 (meta.TimeSteppingMode isa RK4TimeStepping && shift_ok && meta.Periodicity === nothing &&
                    rk4_floating_ok && !rk4_3d_cloned_sph))
    cp_ok = _cp_supports_stage_fusion(meta, conservative_pressure, viscosity, open_boundary; floating, for_corrector = true)
    return !symmetric_interactions && meta.GPUFuseCorrector && meta.GPUInteractionFastMath &&
        !meta.GPULegacyTimestep && scheme_ok && cp_ok &&
        meta.VariableResolution === nothing &&
        isempty(external_forces) &&
        open_boundary === nothing &&
        divergence_cleaning === nothing && density_observer === nothing &&
        diagnostics === nothing && meta.GPUTimestepDiagnosticsEvery == 0
end

function launch_solver_interactions!(@nospecialize(ctx), @nospecialize(position), @nospecialize(density), @nospecialize(velocity), @nospecialize(pairs), @nospecialize(step); @nospecialize(include_gravity = Val(false)), @nospecialize(predictor_output = nothing), @nospecialize(corrector_output = nothing), cleaning_half::Bool = false, collect_pair_signal::Bool = true, pair_signal_precleared::Bool = false, @nospecialize(flag_shift = ctx.FlagShift), @nospecialize(shift_velocity = nothing), refresh_density_gradient::Bool = false)
    (;gpu,cl,sup,SimKernel,SimConstants,SimDensityDiffusion,SimViscosity,FlagKernel,threads,lanes,bforces)=ctx
    floating = get(ctx, :floating, nothing)
    native_rigid = floating !== nothing && hasproperty(floating, :mechanics)
    interaction_mass = floating === nothing || floating.interaction_mass === nothing ? nothing :
        (;values = floating.interaction_mass,groups = gpu.GroupMarker)
    interaction_mass === nothing || cl.periodicity === nothing || throw(ArgumentError("custom floating interaction masses currently require a nonperiodic case"))
    if native_rigid && floating.mechanics.solid_only && FlagKernel isa Val{false} && flag_shift isa Val{false}
        # No solid-solid SPH pairs remain when native contacts own them. The
        # grid is still built/reordered for contact detection and rigid motion.
        zero_rigid_interactions!(gpu.Acceleration, sup.dρdtI, step)
        return nothing
    end
    images=sup.PeriodicImages
    if images === nothing
        source=(;Position=position,Density=density,Velocity=velocity,Type=gpu.Type)
        cells,starts,grid=gpu.CellID,cl.CellStart,kernel_grid(cl)
        torus = get(ctx,:torus_search,nothing)
        periodicity,bounds = torus === nothing ? (cl.periodicity,periodic_bounds(sup)) : (torus,get(ctx,:cell_overflow,nothing))
        rk4_ctx = get(ctx, :rk4_state, nothing)
        inverse_density,pressure = if density === gpu.Density
            (sup.InvDensity,sup.Pressure)
        elseif rk4_ctx !== nothing && rk4_ctx.stage_b !== nothing && density === rk4_ctx.stage_b.density
            (rk4_ctx.stage_b.inv_density, rk4_ctx.stage_b.pressure)
        else
            (sup.InvDensityₙ⁺,sup.Pressureₙ⁺)
        end
        targets,order=nothing,nothing
        periodic_coordinates=get(ctx,:periodic_cell_coordinates,false)
    else
        step isa HostStep && !images.initialized && throw(ArgumentError("Configure the periodic source grid before a standalone force evaluation"))
        build_periodic_images!(images,position,velocity,density,gpu.Type,cl.periodicity,nothing,SimKernel;
            original_cells=gpu.CellID,constants=SimConstants,step,
            shift_velocity=(shift_velocity === nothing ? sup.ShiftVelocity : shift_velocity))
        if step isa HostStep
            only(Array(images.invalid)) == 0 || throw(ArgumentError("Invalid periodic force source; rebuild the source grid before evaluating this state"))
        end
        source=images.sorted
        pairs=images.pairs
        cells,starts,grid=images.cells,images.cl.CellStart,images.cl.grid_dev
        periodicity,bounds=nothing,nothing
        inverse_density,pressure=images.inverse_density,images.pressure
        targets,order=images.targets,images.order
        periodic_coordinates=false
    end
    if images !== nothing && images.cl.partitioned && !cl.partitioned
        throw(ArgumentError("Partitioned PeriodicImageWorkspace requires a partitioned CellListWorkspace"))
    end
    use_partitioned = cl.partitioned && (images === nothing || images.cl.partitioned)
    wall_cell_start_arg = periodicity isa GPUKernels.TorusSearch ? GPUKernels.NoWallCells() :
        use_partitioned ? wall_cell_start(images === nothing ? cl : images.cl) : nothing
    wall_row_mask_arg = (use_partitioned && images === nothing) ? wall_row_mask(cl) : nothing
    n_fluid_dev = use_partitioned ? cl.n_fluid_dev : nothing
    open_boundary = get(ctx, :open_boundary, nothing)
    n_fluid = use_partitioned && open_boundary === nothing && cl.n_fluid >= 0 ? cl.n_fluid : nothing
    stationary_walls = Val(get(ctx, :stationary_walls, false))
    has_floating = Val(floating !== nothing && floating.active)
    vel_rho = get(ctx, :use_vel_rho, has_canonical_vel_rho(gpu)) ?
        (images === nothing ? vel_rho_pair(velocity, density) : images.sorted.VelRho) : nothing
    spherical_row_clip = get(ctx, :spherical_row_clip, Val(false))
    cell_overflow = images === nothing ? get(ctx, :cell_overflow, nothing) :
        (spherical_row_clip isa Val{true} ? images.zero_overflow : nothing)
    if get(ctx, :symmetric_interactions, false) && sup.N3LAcc !== nothing &&
            include_gravity isa Val{false} && predictor_output === nothing &&
            images === nothing && periodicity === nothing && pairs === nothing
        launch_symmetric_interactions!(
            sup.N3LAcc, sup.dρdtI, source.Position, source.Density, source.Velocity, source.Type,
            starts, cells, grid, step, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants;
            threads = SYMMETRIC_DEFAULT_THREADS,
            boundary_forces = bforces,
            inverse_density, pressure,
            frozen_particles = get(ctx, :frozen_particles, Val(true)),
            always_inline = get(ctx, :interaction_always_inline, true),
            fastmath = get(ctx, :interaction_fastmath, true),
            pair_signal = collect_pair_signal ? get(ctx, :pair_signal, sup.PairSignal) : nothing,
            vel_rho,
            l2_policy = get(ctx, :l2_policy, nothing),
            wall_cell_start = wall_cell_start_arg,
            wall_row_mask = wall_row_mask_arg,
            n_fluid_dev, n_fluid,
            wall_dispatch = use_partitioned ? get(ctx, :wall_dispatch, nothing) : nothing,
            stationary_walls,
            cell_overflow,
            spherical_row_clip)
        observe_density_stage!(get(ctx, :density_observer, nothing), cleaning_half ? :corrector_rate : :predictor_rate, ctx, step)
        return nothing
    end
    pair_signal_arg = if !collect_pair_signal
        nothing
    else
        sig = get(ctx, :pair_signal, sup.PairSignal)
        if sig isa PairSignalPartials && get(ctx, :symmetric_interactions, false)
            base_blocks = cld(length(gpu) * typeof(lanes).parameters[1], threads)
            length(sig.values) > base_blocks ? PairSignalPartials(view(sig.values, 1:base_blocks), sig.reduced) : sig
        else
            sig
        end
    end
    icfg = GPUKernels._InteractionLaunchCfg()
    icfg.dρdtI = sup.dρdtI; icfg.Acceleration = gpu.Acceleration; icfg.Kernel = gpu.Kernel
    icfg.KernelGradient = gpu.KernelGradient; icfg.∇Cᵢ = sup.∇Cᵢ; icfg.∇◌rᵢ = sup.∇◌rᵢ
    icfg.Position = source.Position; icfg.Density = source.Density; icfg.Velocity = source.Velocity
    icfg.ParticleType = source.Type; icfg.CellStart = starts; icfg.CellID = cells
    icfg.grid = grid; icfg.step = step; icfg.SimDensityDiffusion = SimDensityDiffusion
    icfg.SimViscosity = SimViscosity; icfg.SimKernel = SimKernel; icfg.SimConstants = SimConstants
    icfg.FlagKernel = FlagKernel; icfg.FlagShift = flag_shift
    icfg.threads = Int(threads); icfg.lanes = lanes; icfg.boundary_forces = bforces
    icfg.pos_cells = pairs; icfg.boundary_data = sup.boundary_data
    icfg.radial = get(ctx, :radial, Val(false)); icfg.scalar_sps = get(ctx, :scalar_sps, Val(false))
    icfg.inverse_density = inverse_density; icfg.preload_types = get(ctx, :preload_types, Val(false))
    icfg.pressure = pressure; icfg.frozen_particles = get(ctx, :frozen_particles, Val(true))
    icfg.include_gravity = include_gravity; icfg.periodicity = periodicity; icfg.periodic_bounds = bounds
    icfg.periodic_cell_coordinates = periodic_coordinates; icfg.viscous_dt = nothing; icfg.fast_math = false
    icfg.always_inline = get(ctx, :interaction_always_inline, true)
    icfg.fastmath = get(ctx, :interaction_fastmath, true)
    icfg.fuse_reference_forces = icfg.fastmath
    icfg.target_indices = targets; icfg.target_count = Int(length(gpu)); icfg.pair_order = order
    icfg.native_rigid = Val(native_rigid); icfg.interaction_mass = interaction_mass
    icfg.predictor_output = predictor_output; icfg.corrector_output = corrector_output
    icfg.cleaning = cleaning_fields(get(ctx, :divergence_cleaning, nothing), cleaning_half)
    icfg.pair_signal = pair_signal_arg; icfg.density_budget = nothing
    icfg.pair_signal_precleared = pair_signal_precleared
    icfg.pair_signal_trailing_zeroed = use_partitioned
    icfg.short_row_bit_walk = get(ctx, :short_row_bit_walk, Val(false))
    icfg.boundary_mode = get(ctx, :boundary_mode, nothing)
    icfg.wall_cell_start = wall_cell_start_arg; icfg.wall_row_mask = wall_row_mask_arg
    icfg.n_fluid_dev = n_fluid_dev; icfg.n_fluid = n_fluid
    icfg.wall_dispatch = use_partitioned ? get(ctx, :wall_dispatch, nothing) : nothing
    icfg.stationary_walls = stationary_walls; icfg.has_floating = has_floating
    icfg.vel_rho = vel_rho; icfg.cell_overflow = cell_overflow; icfg.spherical_row_clip = spherical_row_clip
    icfg.l2_policy = get(ctx, :l2_policy, nothing)
    icfg.tensile_instability_control = get(ctx, :tensile_instability_control, Val(false))
    icfg.shift_velocity = images === nothing ? (shift_velocity === nothing ? sup.ShiftVelocity : shift_velocity) : images.sorted.ShiftVelocity
    icfg.free_surface_masks = (sup.FreeSurfaceMasks === nothing || images !== nothing) ? nothing :
        (cleaning_half ? (sup.FreeSurfaceMasks[2], sup.FreeSurfaceMasks[1]) : (sup.FreeSurfaceMasks[1], sup.FreeSurfaceMasks[2]))
    cp_state = get(ctx, :conservative_pressure, nothing)
    cp_pmass = (cp_state !== nothing && _cp_uses_var_mass(cp_state) && !isempty(cp_state.ws.pmass)) ?
        (cleaning_half ? cp_state.ws.pmass_half : cp_state.ws.pmass) : nothing
    if cp_pmass !== nothing
        if images !== nothing
            gather_periodic_pmass!(images, cp_pmass, length(gpu), step)
            icfg.interaction_mass = images.pmass
        elseif icfg.interaction_mass === nothing
            icfg.interaction_mass = length(cp_pmass) < length(gpu) ?
                GPUKernels.FluidOnlyMass(cp_pmass, Int32(cl.n_fluid)) : cp_pmass
        else
            icfg.interaction_mass = GPUKernels.FluidFloatingMass(cp_pmass, icfg.interaction_mass, Int32(cl.n_fluid))
        end
    end
    nu0_cp = hasproperty(icfg.SimViscosity, :ν₀) ? icfg.SimViscosity.ν₀ : 0.0
    can_fuse_cp = cp_state !== nothing &&
        use_partitioned && images === nothing && open_boundary === nothing &&
        icfg.wall_cell_start !== nothing && icfg.n_fluid !== nothing &&
        !cp_state.cfg.apply_to_density &&
        !(cp_state.cfg.conservative_viscosity > zero(cp_state.cfg.conservative_viscosity) && nu0_cp > 0) &&
        icfg.free_surface_masks === nothing
    cp_density_gradient = nothing
    if SimDensityDiffusion isa AntuonoDensityDiffusion
        sup.DensityGradient !== nothing ||
            throw(ArgumentError("AntuonoDensityDiffusion requires DensityGradient support arrays; allocate support with antuono_diffusion = true."))
        frozen_gradient = SimDensityDiffusion.frozen && get(ctx, :rk4_state, nothing) === nothing
        is_pred_cp = !cleaning_half && !get(ctx, :SingleNeighbor, false)
        can_fuse_grad_exact = can_fuse_cp && provides_density_gradient(cp_state, step) &&
            cp_state.cfg.solve_every == 1 && !(is_pred_cp && cp_state.cfg.predictor_iterations == 0)
        if ((frozen_gradient && cleaning_half) || (!frozen_gradient && can_fuse_grad_exact)) &&
                can_fuse_cp && provides_density_gradient(cp_state, step)
            cp_density_gradient = sup.DensityGradient
        elseif !frozen_gradient || cleaning_half || refresh_density_gradient
            launch_renormalized_density_gradient!(
                sup.DensityGradient, source.Position, source.Density, source.Type,
                starts, cells, grid, step, SimKernel, SimConstants;
                threads = Int(threads), lanes, pos_cells = pairs, inverse_density,
                frozen_particles = get(ctx, :frozen_particles, Val(true)),
                periodicity, periodic_bounds = bounds, periodic_cell_coordinates = periodic_coordinates,
                target_indices = targets, target_count = Int(length(gpu)), vel_rho,
                fluid_only = Val(use_partitioned && open_boundary === nothing && images === nothing),
                n_fluid_dev = images === nothing ? n_fluid_dev : nothing,
                n_fluid = images === nothing ? n_fluid : nothing,
                cell_overflow,
                spherical_row_clip,
                short_row_bit_walk = Val(false),
                accepted_overflow = Val(GPUKernels.is_accepted_gather_overflow(predictor_output)),
                always_inline = get(ctx, :interaction_always_inline, true),
                fastmath = get(ctx, :interaction_fastmath, true))
        end
        if images !== nothing
            gather_periodic_density_gradient!(images, sup.DensityGradient, length(gpu), step)
            icfg.density_gradient = images.density_gradient
        else
            icfg.density_gradient = sup.DensityGradient
        end
    else
        icfg.density_gradient = nothing
    end
    # The corrector rate decides the accepted density; RK4 weights all four stages.
    constrain_volume = cleaning_half || get(ctx, :rk4_state, nothing) !== nothing
    cp_commit = nothing
    if can_fuse_cp
        cp_periodicity = search_periodicity(ctx)
        cp_sph_clip = cp_periodicity === nothing ? icfg.spherical_row_clip : Val(false)
        cp_apply, cp_commit = launch_conservative_pressure_pre_interaction!(
            cp_state, icfg.Position, icfg.Density, icfg.ParticleType,
            icfg.CellStart, cp_periodicity isa GPUKernels.TorusSearch ? nothing : icfg.wall_cell_start, icfg.grid, icfg.SimKernel, icfg.SimConstants, icfg.n_fluid;
            boundary_data = icfg.boundary_data, Velocity = icfg.Velocity, Pressure = icfg.pressure,
            InvDensity = icfg.inverse_density, CellID = icfg.CellID,
            WallRowMask = icfg.wall_row_mask, vel_rho = icfg.vel_rho, cell_overflow = icfg.cell_overflow,
            spherical_row_clip = cp_sph_clip,
            is_predictor = !cleaning_half && !get(ctx, :SingleNeighbor, false),
            step = icfg.step, periodicity = cp_periodicity, pmass = cp_pmass, constrain_volume,
            density_gradient = cp_density_gradient)
        icfg.cp_apply = cp_apply
    else
        icfg.cp_apply = nothing
    end
    GPUKernels._launch_interactions_impl!(icfg)
    if can_fuse_cp
        cp_periodicity = search_periodicity(ctx)
        cp_sph_clip = cp_periodicity === nothing ? icfg.spherical_row_clip : Val(false)
        launch_conservative_pressure_post_interaction!(
            cp_state, cp_commit, icfg.Acceleration, icfg.Position, icfg.Density, icfg.ParticleType,
            icfg.CellStart, icfg.grid, icfg.SimKernel, icfg.SimConstants;
            boundary_data = icfg.boundary_data, Velocity = icfg.Velocity, Pressure = icfg.pressure,
            InvDensity = icfg.inverse_density, CellID = icfg.CellID, cell_overflow = icfg.cell_overflow,
            spherical_row_clip = cp_sph_clip, GroupMarker = gpu.GroupMarker, floating = floating,
            step = icfg.step, periodicity = cp_periodicity)
    elseif cp_state !== nothing
        # Pass the freshly updated 2h free-surface zone mask (slot 2 of free_surface_masks,
        # just written by _launch_interactions_impl!) so Layers 1..3 inside the 2h free-surface
        # zone stay strictly undisturbed Sym SPH.
        fs_mask = icfg.free_surface_masks === nothing ? nothing : icfg.free_surface_masks[2]
        cp_pos = images === nothing ? icfg.Position : position
        cp_rho = images === nothing ? icfg.Density : density
        cp_vel = images === nothing ? icfg.Velocity : velocity
        cp_type = images === nothing ? icfg.ParticleType : gpu.Type
        cp_starts = images === nothing ? icfg.CellStart : cl.CellStart
        cp_periodicity = search_periodicity(ctx)
        cp_wall_starts = cp_periodicity isa GPUKernels.TorusSearch ? nothing :
            images === nothing ? icfg.wall_cell_start : (cl.partitioned ? wall_cell_start(cl) : nothing)
        cp_grid = images === nothing ? icfg.grid : kernel_grid(cl)
        cp_n_fluid = images === nothing ? icfg.n_fluid : (cl.partitioned && open_boundary === nothing && cl.n_fluid >= 0 ? cl.n_fluid : nothing)
        cp_inv_rho = images === nothing ? icfg.inverse_density : nothing
        cp_press = images === nothing ? icfg.pressure : nothing
        cp_cells = images === nothing ? icfg.CellID : gpu.CellID
        cp_sph_clip = cp_periodicity === nothing ? icfg.spherical_row_clip : Val(false)
        launch_conservative_pressure_delta!(
            cp_state, icfg.Acceleration, cp_pos, cp_rho, cp_type,
            cp_starts, cp_wall_starts, cp_grid, icfg.SimKernel, icfg.SimConstants, cp_n_fluid;
            free_surface_mask = fs_mask, boundary_data = icfg.boundary_data,
            dρdtI = icfg.dρdtI, Velocity = cp_vel, Pressure = cp_press, InvDensity = cp_inv_rho,
            CellID = cp_cells,
            WallRowMask = images === nothing ? icfg.wall_row_mask : nothing,
            vel_rho = images === nothing ? icfg.vel_rho : nothing,
            cell_overflow = images === nothing ? icfg.cell_overflow : get(ctx, :cell_overflow, nothing),
            spherical_row_clip = cp_sph_clip,
            is_predictor = !cleaning_half && !get(ctx, :SingleNeighbor, false),
            GroupMarker = gpu.GroupMarker, floating = floating, nu0 = nu0_cp, step = icfg.step,
            periodicity = cp_periodicity, pmass = cp_pmass, constrain_volume)
    end
    observe_density_stage!(get(ctx, :density_observer, nothing), cleaning_half ? :corrector_rate : :predictor_rate, ctx, step)
    return nothing
end

# Sorting invalidates the gradient carried from the previous corrector. Unless a rebuild
# derivative follows (periodic images), evaluate it for the accepted state here.
function refresh_frozen_density_gradient!(@nospecialize(ctx), @nospecialize(step))
    (; gpu, cl, sup, SimKernel, SimConstants) = ctx
    torus = get(ctx, :torus_search, nothing)
    cl.periodicity === nothing || torus !== nothing || return nothing
    cell_overflow = get(ctx, :cell_overflow, nothing)
    fluid_only = cl.partitioned && get(ctx, :open_boundary, nothing) === nothing
    launch_renormalized_density_gradient!(
        sup.DensityGradient, gpu.Position, gpu.Density, gpu.Type,
        cl.CellStart, gpu.CellID, kernel_grid(cl), step, SimKernel, SimConstants;
        threads = Int(ctx.threads), lanes = ctx.lanes, pos_cells = sup.PosCells,
        frozen_particles = get(ctx, :frozen_particles, Val(true)),
        vel_rho = get(ctx, :use_vel_rho, false) ? accepted_vel_rho(gpu) : nothing,
        fluid_only = Val(fluid_only), n_fluid_dev = cl.partitioned ? cl.n_fluid_dev : nothing,
        n_fluid = fluid_only && cl.n_fluid >= 0 ? cl.n_fluid : nothing,
        periodicity = torus, periodic_bounds = torus === nothing ? nothing : cell_overflow, cell_overflow,
        spherical_row_clip = get(ctx, :spherical_row_clip, Val(false)),
        always_inline = get(ctx, :interaction_always_inline, true),
        fastmath = get(ctx, :interaction_fastmath, true))
    return nothing
end

observe_density_stage!(::Nothing, stage, ctx, step) = nothing
observe_density_stage!(observer, stage, ctx, step) = observer(stage, ctx, step)

function floating_mdbc_pose(@nospecialize(ctx), half::Bool)
    f = get(ctx, :floating, nothing)
    (f === nothing || !f.active) && return nothing
    if length(eltype(ctx.gpu.Position)) == 2
        return (; groups = ctx.gpu.GroupMarker, body = f.body, angle = f.angle, turn = half ? f.turn : nothing)
    end
    return (; groups = ctx.gpu.GroupMarker, body = f.body, orientation = half ? f.orientation_half : f.orientation)
end

function floating_mdbc_state(@nospecialize(ctx), half::Bool; fraction::Float64 = half ? 0.5 : 0.0)
    f = get(ctx, :floating, nothing)
    (f === nothing || !f.active) && return nothing
    return (; pose = floating_mdbc_pose(ctx, half), center = half ? f.center_half : f.center,
        omega = half ? f.omega_half : f.omega, f.acceleration, f.angular_acceleration,
        f.pause, fraction)
end

refresh_ghost_query_cache!(::Nothing, gpu, cl, sup, SimKernel) = nothing
function refresh_ghost_query_cache!(@nospecialize(cache), @nospecialize(gpu), @nospecialize(cl), @nospecialize(sup), @nospecialize(SimKernel))
    GPUKernels.launch_refresh_ghost_query_cache!(
        cache, gpu.Position, gpu.GhostPoints, gpu.GhostIndex,
        gpu.Type, cl.CellStart, kernel_grid(cl), SimKernel;
        pos_cells = sup.PosCells,
        compact_ghosts = Val(gpu.BoundarySlot !== nothing),
        fluid_only = Val(cl.partitioned))
    return nothing
end

function enqueue_boundary_correction!(@nospecialize(ctx), @nospecialize(step), half::Bool;
                                      prepared::Bool = false, @nospecialize(stage_override = nothing),
                                      fraction::Float64 = half ? 0.5 : 0.0,
                                      coefficient_slot::Int = half ? 2 : 1)
    (; gpu, sup, cl, SimKernel, SimConstants) = ctx
    threads = get(ctx, :mdbc_threads, ctx.threads)
    lanes = get(ctx, :mdbc_lanes, ctx.lanes)
    if stage_override !== nothing
        density = stage_override.density
        position = stage_override.position
        velocity = stage_override.velocity
        pairs = stage_override.pos_cells
        vel_rho = get(ctx, :use_vel_rho, has_canonical_vel_rho(gpu)) ? stage_override.vel_rho : nothing
        inv_density = stage_override.inv_density
        pressure_cache = stage_override.pressure
    else
        density = half ? predictor_density(sup, gpu) : gpu.Density
        position, velocity = half ? predictor_arrays(sup, gpu) : (gpu.Position, gpu.Velocity)
        pairs = half ? sup.PosCellsₙ⁺ : sup.PosCells
        vel_rho = get(ctx, :use_vel_rho, has_canonical_vel_rho(gpu)) ?
            (half ? predictor_vel_rho(sup, gpu) : accepted_vel_rho(gpu)) : nothing
        inv_density = half ? sup.InvDensityₙ⁺ : sup.InvDensity
        pressure_cache = half ? sup.Pressureₙ⁺ : sup.Pressure
    end
    prepare_periodic_bounds!(ctx, position, step)
    boundary_mode = get(ctx, :boundary_mode, SimpleMDBC())
    # Ghost interpolation reads only fluid neighbors, whose densities are unchanged
    # by correction. Each corrected wall refreshes its own cache entry in the kernel.
    if !half && stage_override === nothing
        launch_prepare_interactions!(position, step; inverse_density = sup.InvDensity,
            pressure = sup.Pressure, Density = density, ParticleType = gpu.Type,
            SimConstants = SimConstants, boundary_mode = boundary_mode)
    end
    cell_overflow = get(ctx, :cell_overflow, nothing)
    spherical_row_clip = get(ctx, :spherical_row_clip, Val(false))
    ghost_cache = get(ctx, :ghost_cache, nothing)
    hybrid_ghost_cache = Val(ghost_cache !== nothing && !get(ctx, :stationary_walls, false))
    fluid_only = Val(cl.partitioned && get(ctx, :open_boundary, nothing) === nothing)
    l2_policy = get(ctx, :l2_policy, nothing)
    wall_dispatch = get(ctx, :wall_dispatch, nothing)
    if boundary_mode isa SalihBC
        salih_owners = (isempty(gpu.GhostIndex) && sup.boundary_data !== nothing &&
                        sup.boundary_data.slots isa GPUKernels.PartitionedWallSlots) ?
            GPUKernels.PartitionedWallOwners(sup.boundary_data.slots.n_fluid,
                Int32(length(gpu) - Int(sup.boundary_data.slots.n_fluid))) :
            gpu.GhostIndex
        GPUKernels.launch_fluid_wall_normals!(sup.boundary_data, position, gpu.Type, gpu.CellID,
            cl.partitioned ? wall_cell_start(cl) : cl.CellStart, kernel_grid(cl), step, SimKernel;
            wall_row_mask = wall_row_mask(cl), periodicity = cl.periodicity, periodic_bounds = periodic_bounds(sup),
            n_fluid = cl.partitioned && get(ctx, :open_boundary, nothing) === nothing && cl.n_fluid >= 0 ? cl.n_fluid : nothing)
        GPUKernels.launch_salih_bc!(density, position, velocity,
            salih_owners, gpu.Type, cl.CellStart, kernel_grid(cl),
            step, SimKernel, SimConstants, sup.boundary_data; threads, lanes,
            motion = get(ctx, :motion, nothing), groups = gpu.GroupMarker,
            prescribed_motion = get(ctx, :rotation, nothing), prepared,
            coefficient_slot, fraction,
            inverse_density = inv_density, pressure = pressure_cache,
            pressure_ready = Val(pressure_cache !== nothing && (!half || stage_override === nothing)),
            periodicity = cl.periodicity, periodic_bounds = periodic_bounds(sup),
            floating_state = floating_mdbc_state(ctx, half; fraction),
            fluid_only, vel_rho, cell_overflow, spherical_row_clip)
    elseif boundary_mode isa ClonedPressureBoundary
        GPUKernels.launch_updated_mdbc!(density, position, velocity,
            gpu.GhostPoints, gpu.GhostNormals, gpu.GhostIndex, gpu.Type, cl.CellStart, kernel_grid(cl),
            step, SimKernel, SimConstants, sup.boundary_data; threads, lanes, pos_cells = pairs,
            motion = get(ctx, :motion, nothing), groups = gpu.GroupMarker,
            prescribed_motion = get(ctx, :rotation, nothing), prepared,
            coefficient_slot, fraction,
            compact_ghosts = Val(gpu.BoundarySlot !== nothing), inverse_density = inv_density,
            pressure = pressure_cache, periodicity = cl.periodicity, periodic_bounds = periodic_bounds(sup),
            mirror_viscosity = mirror_wall_viscosity(boundary_mode),
            free_slip = free_slip_wall_viscosity(boundary_mode),
            normal_impedance = normal_wall_impedance(boundary_mode), floating_state = floating_mdbc_state(ctx, half; fraction),
            fluid_only, vel_rho, cell_overflow, spherical_row_clip, ghost_cache, hybrid_ghost_cache, l2_policy, wall_dispatch)
    else
        launch_mdbc!(density, position, gpu.GhostPoints, gpu.GhostIndex, gpu.Type,
            cl.CellStart, kernel_grid(cl), step, SimKernel, SimConstants; threads, lanes, pos_cells = pairs,
            ghost_normals = gpu.GhostNormals,
            floating_pose = floating_mdbc_pose(ctx, half),
            compact_ghosts = Val(gpu.BoundarySlot !== nothing), inverse_density = inv_density,
            pressure = pressure_cache, periodicity = cl.periodicity, periodic_bounds = periodic_bounds(sup),
            reset_dry = Val(get(ctx,:open_boundary,nothing) !== nothing && ctx.open_boundary.configuration isa ImpingingJet),
            fluid_only, vel_rho, Velocity = velocity, cell_overflow, spherical_row_clip, ghost_cache, hybrid_ghost_cache, l2_policy, wall_dispatch)
    end
    return nothing
end

"""
    enqueue_state_derivative!(ctx, step, timed, mdbc_name, loop_name)

Enqueue the evaluation of the start-of-step state: the mDBC correction of
the boundary densities (`launch_mdbc!`, with `SimpleMDBC`) and the
neighbour loop that produces `dρdtI` and the acceleration. With
`GPUDoublePosition` the cell relative positions must be current: the final
step and `rebuild_cell_list!` write them, and the prescribed motion fused into
the DBC preparation (`prepare_motion`) refreshes the moved particles. The symplectic
scheme runs this at every step as its first neighbour loop. The single
neighbour scheme carries the corrector derivative of the previous step into
the predictor instead and only runs this to start that derivative: before
the first step and after a cell list rebuild (`SimulationLoop`). These
single-neighbor evaluations include gravity so every carried acceleration
has the same convention as the previous corrector's total acceleration. `step`
gates every kernel; `mdbc_name` and `loop_name` are the timer labels.
"""
function enqueue_state_derivative!(@nospecialize(ctx), @nospecialize(step), timed::Bool, mdbc_name::AbstractString, loop_name::AbstractString;
                                   prepare_motion::Bool = false, total_acceleration::Bool = get(ctx, :SingleNeighbor, false),
                                   prepared_forces::Bool = false, @nospecialize(predictor_output = nothing), collect_pair_signal::Bool = true,
                                   refresh_density_gradient::Bool = !prepared_forces)
    (; gpu, cl, sup, SimKernel, SimConstants, SimDensityDiffusion, SimViscosity,
       FlagKernel, FlagShift, UseMDBC, threads, lanes, bforces, HourGlass) = ctx
    grid      = kernel_grid(cl)
    CellStart = cl.CellStart

    launch_open_boundary_values!(get(ctx,:open_boundary,nothing),gpu.Position,gpu.Velocity,gpu.Density,
        gpu.Type,gpu.GroupMarker,CellStart,grid,SimKernel,SimConstants,step)
    if UseMDBC
        @phase HourGlass mdbc_name timed enqueue_boundary_correction!(ctx, step, false; prepared = prepared_forces)
    else
        prepare_periodic_bounds!(ctx, gpu.Position, step)
    end

    @phase HourGlass loop_name timed begin
        if !UseMDBC && !get(ctx, :cache_final_state, false) &&
            (sup.InvDensity !== nothing || sup.Pressure !== nothing || prepare_motion)
            launch_prepare_interactions!(gpu.Position, step;
                pos_cells = !UseMDBC && prepare_motion ? sup.PosCells : nothing,
                CellID = gpu.CellID, grid = grid, H = SimKernel.H,
                Velocity = gpu.Velocity, ParticleType = gpu.Type, GroupMarker = gpu.GroupMarker,
                motion = !UseMDBC && prepare_motion ? ctx.motion : nothing,
                inverse_density = sup.InvDensity, pressure = sup.Pressure,
                Density = gpu.Density, SimConstants = SimConstants,
                boundary_mode = get(ctx, :boundary_mode, NoMDBC()),
                vel_rho = !UseMDBC && prepare_motion && get(ctx, :use_vel_rho, has_canonical_vel_rho(gpu)) ? accepted_vel_rho(gpu) : nothing,
                cell_overflow = !UseMDBC && prepare_motion ? get(ctx, :cell_overflow, nothing) : nothing)
        end
        flag_shift = is_planar_shifting(FlagShift) ? Val(false) : FlagShift
        launch_solver_interactions!(ctx,gpu.Position,gpu.Density,gpu.Velocity,sup.PosCells,step;
            include_gravity=Val(total_acceleration), predictor_output, collect_pair_signal, flag_shift, refresh_density_gradient)
    end
    launch_external_forces!(get(ctx, :external_forces, ()), gpu.Acceleration, gpu.Position, gpu.Velocity,
        gpu.Type, gpu.GroupMarker, step, SimConstants.g; prepared = prepared_forces)
    floating = get(ctx, :floating, nothing)
    if get(ctx, :SingleNeighbor, false) && floating !== nothing && floating.active
        @phase HourGlass "02d Rebuild Floating Derivative" timed begin
            launch_floating_forces!(floating, gpu.Acceleration, gpu.Position, gpu.Type, gpu.GroupMarker,
                                    floating.center, SimConstants.m₀, step)
            launch_floating_derivative!(floating, step, SimConstants.g)
        end
    end
    return nothing
end

"""
    enqueue_step!(ctx, timed)

Enqueue every kernel of one time step. Nothing in here reads the device:
the time step and the time are taken from `ctx.state` by the kernels, the
grid from `ctx.cl.grid_dev`, and every kernel exits at once when the device
side stop flag is set. The sequence is therefore identical from step to step
and can be captured as a CUDA graph (`launch_step_graph!`). With `timed`
every phase is followed by a synchronization and timed separately.

The step follows the CPU `SimulationLoop` of the selected scheme. Symplectic:
motion, mDBC, first neighbour loop, half step, second neighbour loop, final
step. Single neighbour: motion, mDBC correction of the densities the
predictor starts from, half step, neighbour loop, final step. (The CPU
additionally re-evaluates the carried derivative every 20 steps; the GPU
does not, the carried derivative is only re-evaluated after a cell list
rebuild, see `SimulationLoop`.) With floating bodies, each evaluated
neighbour loop is followed by the force on the bodies and their predictor or
corrector update, and the half step and final step by the rigid placement of
the body particles (see `GPUFloating`). The single-neighbor predictor uses
cached body linear/angular acceleration from the previous corrector; startup
and rebuild evaluations refresh that cache at the accepted full state.

Interior steps of a multi-block CUDA graph use `finish_next = true` to commit
this step and select the next timestep together; the following step then sets
`finish_current = false`. The first and last steps retain standalone batch
boundaries. Without floating bodies, open boundaries, density observers or
`timed`, the last block of a multi-block final integration commits the step,
or commits it and selects the next timestep, in the same launch
(`complete_final_step!`).
"""
@inline function _cp_projection_active(@nospecialize(ctx))
    cp = get(ctx, :conservative_pressure, nothing)
    return cp !== nothing && cp.cfg.pressure_projection > zero(cp.cfg.pressure_projection)
end

function enqueue_cp_projection!(@nospecialize(ctx), @nospecialize(state), vel_rho)
    cp = get(ctx, :conservative_pressure, nothing)
    (cp === nothing || cp.cfg.pressure_projection <= zero(cp.cfg.pressure_projection)) && return nothing
    (; gpu, cl, sup, SimKernel, SimConstants) = ctx
    grid = cl.grid_dev
    CellStart = cl.CellStart
    WallCellStart = cl.WallCellStart
    n_fluid = (cl.partitioned && get(ctx, :open_boundary, nothing) === nothing && cl.n_fluid >= 0) ? cl.n_fluid : nothing
    cache_final = get(ctx, :cache_final_state, false)
    fs_mask = (cp.cfg.free_surface_threshold > zero(cp.cfg.free_surface_threshold) && sup.FreeSurfaceMasks !== nothing) ?
        sup.FreeSurfaceMasks[2] : nothing
    floating = get(ctx, :floating, nothing)
    cp_periodicity = search_periodicity(ctx)
    cp_sph_clip = cp_periodicity === nothing ? get(ctx, :spherical_row_clip, Val(false)) : Val(false)
    launch_conservative_pressure_projection!(
        cp, gpu.Position, gpu.Velocity, gpu.Density, gpu.Type,
        CellStart, WallCellStart, grid, SimKernel, SimConstants, n_fluid;
        free_surface_mask = fs_mask,
        boundary_data = sup.boundary_data,
        InvDensity = (cache_final && sup.PeriodicImages === nothing) ? sup.InvDensity : nothing,
        Pressure = (cache_final && sup.PeriodicImages === nothing) ? sup.Pressure : nothing,
        vel_rho = vel_rho,
        CellID = gpu.CellID,
        WallRowMask = (cl.partitioned && !isempty(cl.WallRowMask)) ? cl.WallRowMask : nothing,
        cell_overflow = get(ctx, :cell_overflow, nothing),
        spherical_row_clip = cp_sph_clip,
        GroupMarker = gpu.GroupMarker,
        floating = floating,
        step = state,
        periodicity = cp_periodicity)
    return nothing
end

function enqueue_rk4_step!(@nospecialize(ctx), timed::Bool; finish_current::Bool = true, finish_next::Bool = false)
    (; gpu, cl, sup, red, motion, state, SimKernel, SimConstants, FlagShift, UseMDBC, HourGlass) = ctx
    rk4 = ctx.rk4_state
    grid = kernel_grid(cl)
    CellStart = cl.CellStart
    floating = get(ctx, :floating, nothing)
    floats = floating !== nothing && floating.active
    rotation = get(ctx, :rotation, nothing)
    open_boundary = get(ctx, :open_boundary, nothing)
    divergence_cleaning = get(ctx, :divergence_cleaning, nothing)
    cleaning = cleaning_fields(divergence_cleaning)
    psi_sum = rk4.psi_sum
    position_stage, velocity_stage = predictor_arrays(sup, gpu)
    density_stage = predictor_density(sup, gpu)
    pair_signal = get(ctx, :pair_signal, sup.PairSignal)
    use_vel_rho = get(ctx, :use_vel_rho, has_canonical_vel_rho(gpu))
    vel_rho = use_vel_rho ? accepted_vel_rho(gpu) : nothing
    vel_rho_stage = use_vel_rho ? predictor_vel_rho(sup, gpu) : nothing
    cell_overflow = get(ctx, :cell_overflow, nothing)
    rebuild_limit = get(ctx, :rebuild_limit, SimKernel.h)
    rebuild_skin = get(ctx, :rebuild_skin, zero(eltype(gpu.Density)))
    net_disp_rebuild = get(ctx, :net_disp_rebuild, false)
    boundary_mode = get(ctx, :boundary_mode, SimpleMDBC())
    sampler = MotionStageSampler(rotation, get(ctx, :external_forces, ()), Val(false))
    dt_limit = min(floats ? floating.spring_dt : Inf, viscous_time_step_limit(ctx.SimViscosity, SimKernel))
    rigid_controller = floats ? rigid_timestep_controller(floating, SimConstants) : nothing

    fuse_predictor = get(ctx, :fuse_predictor, false) && rk4.stage_b !== nothing
    fuse_corrector = get(ctx, :fuse_corrector, false) && sup.FusedStepPartials !== nothing
    squared_partials = fuse_corrector ? sup.FusedStepPartials : nothing
    use_unified_fluid_partials = fuse_corrector && cl.partitioned &&
        get(ctx, :stationary_walls, false) && ctx.bforces isa Val{false} &&
        !floats && (FlagShift isa Val{false} || is_consistent_shifting(FlagShift)) && cl.periodicity === nothing &&
        open_boundary === nothing &&
        cl.n_fluid > 0 && cl.n_fluid < length(gpu) &&
        ctx.SimDensityDiffusion isa Union{ZeroDensityDiffusion, LinearDensityDiffusion, AbstractFourtakasDiffusion, AbstractComplexDiffusion, AntuonoDensityDiffusion} &&
        divergence_cleaning === nothing &&
        get(ctx, :conservative_pressure, nothing) === nothing &&
        boundary_mode isa Union{NoMDBC, SimpleMDBC}
    fluid_blocks_u = use_unified_fluid_partials ? cld(cl.n_fluid * typeof(ctx.lanes).parameters[1], ctx.threads) : 0
    use_unified_fluid_partials = use_unified_fluid_partials &&
        fluid_blocks_u >= cld(length(gpu), GPUKernels.ELEMENTWISE_THREADS) &&
        fluid_blocks_u <= length(sup.FusedStepPartials)
    squared_nblocks = !fuse_corrector ? 0 :
        (use_unified_fluid_partials ? fluid_blocks_u : length(sup.FusedStepPartials))

    if finish_current
        @phase HourGlass "01 Update TimeStep" timed launch_finish!(state, red, SimKernel, SimConstants;
            diagnostics = get(ctx, :diagnostics, nothing), stage_sampler = sampler,
            dt_limit, cleaning, pair_signal, timestep_controller = rigid_controller,
            rebuild_limit, cell_overflow, rebuild_skin, net_disp_rebuild,
            squared_partials, squared_nblocks)
    end

    launch_rotation!(rotation, gpu.Position, gpu.Velocity, gpu.Type, gpu.GroupMarker, gpu.ID, state;
        pos_cells = sup.PosCells, cell_ids = gpu.CellID, grid, H = SimKernel.H, prepared = true,
        vel_rho, density = gpu.Density, cell_overflow)

    fused_motion = !UseMDBC
    if motion.active && !fused_motion
        @phase HourGlass "Motion" timed launch_motion!(gpu.Position, gpu.Velocity, gpu.Type, gpu.GroupMarker,
                                                       motion, state; pos_cells = sup.PosCells,
                                                       CellID = gpu.CellID, grid, H = SimKernel.H,
                                                       vel_rho, Density = gpu.Density, cell_overflow)
    end

    # Stage 1 (t): evaluate RHS at y_n, initialize RK4 sums, build y_2 = y_n + 0.5 dt k_1.
    enqueue_state_derivative!(ctx, state, timed, "04a RK4 Stage 1 MDBC", "04 RK4 Stage 1";
        prepare_motion = fused_motion && motion.active, prepared_forces = true, collect_pair_signal = false,
        predictor_output = fuse_predictor ? rk4_stage_outputs(ctx, rk4, Val(1);
            reset_signal = fuse_corrector ? nothing : predictor_reset_signal(pair_signal)) : nothing)
    if floats
        @phase HourGlass "05a RK4 Stage 1 Floating" timed begin
            launch_floating_forces!(floating, gpu.Acceleration, gpu.Position, gpu.Type, gpu.GroupMarker,
                                    floating.center, SimConstants.m₀, state)
            prepare_rigid_stage!(floating, state)
            launch_floating_rk4_stage!(floating, rk4.floating, state, SimConstants.g, Val(1);
                cache_derivative = boundary_mode isa ClonedPressureBoundary)
            solve_rigid_stage!(floating, gpu, cl, SimKernel, state, false)
        end
    end
    if !fuse_predictor
        @phase HourGlass "05b RK4 Stage 1 Update" timed launch_rk4_stage!(
            rk4.pos_sum, rk4.vel_sum, rk4.rho_sum,
            position_stage, velocity_stage, density_stage,
            gpu.Position, gpu.Velocity, gpu.Acceleration, gpu.Density, sup.dρdtI,
            gpu.Type, gpu.GroupMarker, motion, state, SimConstants, Val(1);
            pos_cells = sup.PosCellsₙ⁺, CellID = gpu.CellID, grid, SimKernel,
            boundary_mode, inverse_density = sup.InvDensityₙ⁺, pressure = sup.Pressureₙ⁺,
            cleaning, psi_sum, vel_rho_stage, cell_overflow,
            shift_velocity = sup.ShiftVelocity, ∇Cᵢ = sup.∇Cᵢ, flag_shift = FlagShift,
            shift_velocity_out = sup.ShiftVelocityₙ⁺)
    end
    if floats
        @phase HourGlass "05c RK4 Stage 1 Floating Particles" timed launch_floating_particles!(
            floating, position_stage, velocity_stage, gpu.Position, gpu.Type, gpu.GroupMarker, state, false;
            pos_cells = sup.PosCellsₙ⁺, CellID = gpu.CellID, grid, H = SimKernel.H, particle_ids = gpu.ID,
            vel_rho = vel_rho_stage, Density = density_stage, cell_overflow)
    end
    launch_rotation!(rotation, position_stage, velocity_stage, gpu.Type, gpu.GroupMarker, gpu.ID, state;
        fraction = 0.5, pos_cells = sup.PosCellsₙ⁺, cell_ids = gpu.CellID, grid, H = SimKernel.H,
        prepared = true, coefficient_slot = 2,
        vel_rho = vel_rho_stage, density = density_stage, cell_overflow, overflow_slot = Int32(2))

    # Helper macro-free loop over interior stages 2 (t + 0.5 dt) and 3 (t + 0.5 dt).
    sv_stage = sup.ShiftVelocityₙ⁺ !== nothing ? sup.ShiftVelocityₙ⁺ : sup.ShiftVelocity
    if fuse_predictor
        sb = rk4.stage_b
        if boundary_mode isa ClonedPressureBoundary
            @phase HourGlass "06a RK4 Stage 2 MDBC" timed enqueue_boundary_correction!(ctx, state, true; prepared = true)
        end
        @phase HourGlass "06b RK4 Stage 2" timed launch_solver_interactions!(
            ctx, position_stage, density_stage, velocity_stage, sup.PosCellsₙ⁺, state;
            cleaning_half = true, collect_pair_signal = false,
            shift_velocity = sv_stage,
            predictor_output = rk4_stage_outputs(ctx, rk4, Val(2)))
        if boundary_mode isa ClonedPressureBoundary
            @phase HourGlass "07a RK4 Stage 3 MDBC" timed enqueue_boundary_correction!(ctx, state, true; prepared = true, stage_override = sb)
        end
        @phase HourGlass "07b RK4 Stage 3" timed launch_solver_interactions!(
            ctx, sb.position, sb.density, sb.velocity, sb.pos_cells, state;
            cleaning_half = true, collect_pair_signal = false,
            shift_velocity = sb.shift_velocity !== nothing ? sb.shift_velocity : sv_stage,
            predictor_output = rk4_stage_outputs(ctx, rk4, Val(3)))
    else
        for (stage_val, next_frac, next_slot, mdbc_lbl, loop_lbl, frc_lbl, fl_lbl, upd_lbl, fp_lbl) in (
            (Val(2), 0.5, 2, "06a RK4 Stage 2 MDBC", "06b RK4 Stage 2", "06c RK4 Stage 2 Forces",
                "06d RK4 Stage 2 Floating", "06e RK4 Stage 2 Update", "06f RK4 Stage 2 Floating Particles"),
            (Val(3), 1.0, 3, "07a RK4 Stage 3 MDBC", "07b RK4 Stage 3", "07c RK4 Stage 3 Forces",
                "07d RK4 Stage 3 Floating", "07e RK4 Stage 3 Update", "07f RK4 Stage 3 Floating Particles"),
        )
            launch_open_boundary_values!(open_boundary, position_stage, velocity_stage, density_stage,
                gpu.Type, gpu.GroupMarker, CellStart, grid, SimKernel, SimConstants, state)
            if open_boundary !== nothing
                launch_prepare_interactions!(position_stage, state; inverse_density = sup.InvDensity, pressure = sup.Pressure,
                    Density = density_stage, SimConstants, ParticleType = gpu.Type, boundary_mode)
            end
            if boundary_mode isa ClonedPressureBoundary
                @phase HourGlass mdbc_lbl timed enqueue_boundary_correction!(ctx, state, true; prepared = true)
            else
                prepare_periodic_bounds!(ctx, position_stage, state)
            end
            @phase HourGlass loop_lbl timed launch_solver_interactions!(
                ctx, position_stage, density_stage, velocity_stage, sup.PosCellsₙ⁺, state;
                cleaning_half = true, collect_pair_signal = false,
                shift_velocity = sv_stage)
            @phase HourGlass frc_lbl timed launch_external_forces!(get(ctx, :external_forces, ()),
                gpu.Acceleration, position_stage, velocity_stage, gpu.Type, gpu.GroupMarker, state, SimConstants.g;
                time_fraction = 0.5, prepared = true)
            if floats
                @phase HourGlass fl_lbl timed begin
                    launch_floating_forces!(floating, gpu.Acceleration, position_stage, gpu.Type, gpu.GroupMarker,
                                            floating.center_half, SimConstants.m₀, state)
                    prepare_rigid_stage!(floating, state)
                    launch_floating_rk4_stage!(floating, rk4.floating, state, SimConstants.g, stage_val;
                        cache_derivative = boundary_mode isa ClonedPressureBoundary)
                    solve_rigid_stage!(floating, gpu, cl, SimKernel, state, false)
                end
            end
            @phase HourGlass upd_lbl timed launch_rk4_stage!(
                rk4.pos_sum, rk4.vel_sum, rk4.rho_sum,
                position_stage, velocity_stage, density_stage,
                gpu.Position, gpu.Velocity, gpu.Acceleration, gpu.Density, sup.dρdtI,
                gpu.Type, gpu.GroupMarker, motion, state, SimConstants, stage_val;
                pos_cells = sup.PosCellsₙ⁺, CellID = gpu.CellID, grid, SimKernel,
                boundary_mode, inverse_density = sup.InvDensityₙ⁺, pressure = sup.Pressureₙ⁺,
                cleaning, psi_sum, vel_rho_stage, cell_overflow,
                shift_velocity = sv_stage, ∇Cᵢ = sup.∇Cᵢ, flag_shift = FlagShift,
                shift_velocity_out = sv_stage)
            if floats
                @phase HourGlass fp_lbl timed launch_floating_particles!(
                    floating, position_stage, velocity_stage, gpu.Position, gpu.Type, gpu.GroupMarker, state, false;
                    pos_cells = sup.PosCellsₙ⁺, CellID = gpu.CellID, grid, H = SimKernel.H, particle_ids = gpu.ID,
                    vel_rho = vel_rho_stage, Density = density_stage, cell_overflow)
            end
            launch_rotation!(rotation, position_stage, velocity_stage, gpu.Type, gpu.GroupMarker, gpu.ID, state;
                fraction = next_frac, pos_cells = sup.PosCellsₙ⁺, cell_ids = gpu.CellID, grid, H = SimKernel.H,
                prepared = true, coefficient_slot = next_slot,
                vel_rho = vel_rho_stage, density = density_stage, cell_overflow, overflow_slot = Int32(2))
        end
    end

    # Stage 4 (t + dt): evaluate RHS at y_4, collect pair_signal, and commit final RK4 update.
    launch_open_boundary_values!(open_boundary, position_stage, velocity_stage, density_stage,
        gpu.Type, gpu.GroupMarker, CellStart, grid, SimKernel, SimConstants, state)
    if open_boundary !== nothing
        launch_prepare_interactions!(position_stage, state; inverse_density = sup.InvDensity, pressure = sup.Pressure,
            Density = density_stage, SimConstants, ParticleType = gpu.Type, boundary_mode)
    end
    if boundary_mode isa ClonedPressureBoundary
        @phase HourGlass "08a RK4 Stage 4 MDBC" timed enqueue_boundary_correction!(ctx, state, true;
            prepared = true, fraction = 1.0, coefficient_slot = 3)
    else
        prepare_periodic_bounds!(ctx, position_stage, state)
    end
    if fuse_corrector
        launch_rotation!(rotation, gpu.Position, gpu.Velocity, gpu.Type, gpu.GroupMarker, gpu.ID, state;
            fraction = 1.0, pos_cells = sup.PosCells, cell_ids = gpu.CellID, grid, H = SimKernel.H,
            prepared = true, coefficient_slot = 3,
            vel_rho, density = gpu.Density, cell_overflow)
    end
    @phase HourGlass "08b RK4 Stage 4" timed launch_solver_interactions!(
        ctx, position_stage, density_stage, velocity_stage, sup.PosCellsₙ⁺, state;
        cleaning_half = true, collect_pair_signal = true,
        pair_signal_precleared = fuse_predictor || fuse_corrector,
        shift_velocity = sv_stage,
        corrector_output = fuse_corrector ? rk4_final_outputs(ctx, rk4; zero_wall_partials = !use_unified_fluid_partials) : nothing)
    @phase HourGlass "08c RK4 Stage 4 Forces" timed launch_external_forces!(get(ctx, :external_forces, ()),
        gpu.Acceleration, position_stage, velocity_stage, gpu.Type, gpu.GroupMarker, state, SimConstants.g;
        time_fraction = 1.0, prepared = true)
    if floats
        @phase HourGlass "10 RK4 Final Floating" timed begin
            launch_floating_forces!(floating, gpu.Acceleration, position_stage, gpu.Type, gpu.GroupMarker,
                                    floating.center_half, SimConstants.m₀, state)
            prepare_rigid_stage!(floating, state)
            launch_floating_rk4_final!(floating, rk4.floating, state, SimConstants.g)
            solve_rigid_stage!(floating, gpu, cl, SimKernel, state, true)
        end
    end

    if !fuse_corrector
        launch_rotation!(rotation, gpu.Position, gpu.Velocity, gpu.Type, gpu.GroupMarker, gpu.ID, state;
            fraction = 1.0, pos_cells = sup.PosCells, cell_ids = gpu.CellID, grid, H = SimKernel.H,
            prepared = true, coefficient_slot = 3,
            vel_rho, density = gpu.Density, cell_overflow)
    end

    density_observer = get(ctx, :density_observer, nothing)
    cp_proj = _cp_projection_active(ctx)
    fused_end = !fuse_corrector && red.nblocks != 1 && !floats && open_boundary === nothing && density_observer === nothing && !cp_proj && !timed
    batch_end = !fused_end ? nothing : (; done = state.blocks_done,
        finish = !finish_next ? nothing : GPUKernels.finish_arguments(red, SimKernel, SimConstants;
            diagnostics = get(ctx, :diagnostics, nothing), stage_sampler = sampler, dt_limit,
            cleaning, pair_signal, commit_previous = true, rebuild_limit, cell_overflow, rebuild_skin, net_disp_rebuild))

    if !fuse_corrector
        @phase HourGlass "11 RK4 Final Update" timed launch_rk4_final!(
            rk4.pos_sum, rk4.vel_sum, rk4.rho_sum,
            gpu.Position, gpu.Velocity, gpu.Acceleration, gpu.Density, sup.dρdtI,
            position_stage, velocity_stage, density_stage,
            gpu.Type, gpu.GroupMarker, motion, sup.∇Cᵢ, sup.∇◌rᵢ, state, SimKernel, SimConstants, red, FlagShift;
            boundary_mode,
            ghost_points = isempty(gpu.GhostPoints) ? nothing : gpu.GhostPoints,
            ghost_normals = isempty(gpu.GhostNormals) ? nothing : gpu.GhostNormals,
            boundary_slots = gpu.BoundarySlot,
            pos_cells = sup.PosCells, CellID = gpu.CellID, grid,
            commit_step = red.nblocks == 1 && open_boundary === nothing && !cp_proj,
            next_inverse_density = get(ctx, :cache_final_state, false) ? sup.InvDensity : nothing,
            next_pressure = get(ctx, :cache_final_state, false) ? sup.Pressure : nothing,
            diagnostics = get(ctx, :diagnostics, nothing), particle_ids = gpu.ID,
            damping = get(ctx, :damping, ()), cleaning, psi_sum, pair_signal, batch_end,
            vel_rho, cell_overflow, vel_rho_stage, shift_velocity = sup.ShiftVelocity,
            shift_velocity_in = sv_stage)
    end
    cp_proj && enqueue_cp_projection!(ctx, state, vel_rho)
    observe_density_stage!(density_observer, :corrector_stored, ctx, state)

    if floats
        @phase HourGlass "11b RK4 Final Floating Particles" timed launch_floating_particles!(
            floating, gpu.Position, gpu.Velocity, gpu.Position, gpu.Type, gpu.GroupMarker, state, true;
            pos_cells = sup.PosCells, CellID = gpu.CellID, grid, H = SimKernel.H, particle_ids = gpu.ID,
            vel_rho, Density = gpu.Density, cell_overflow)
        UseMDBC && GPUKernels.launch_refresh_floating_ghosts!(gpu, floating_mdbc_pose(ctx, false), state)
    end

    launch_open_boundary_events!(open_boundary, gpu, sup, cl, SimKernel, SimConstants, state)
    launch_open_boundary_values!(open_boundary, gpu.Position, gpu.Velocity, gpu.Density,
        gpu.Type, gpu.GroupMarker, CellStart, grid, SimKernel, SimConstants, state)

    if (red.nblocks != 1 || open_boundary !== nothing || fuse_corrector || cp_proj) && !fused_end
        if finish_next
            launch_finish!(state, red, SimKernel, SimConstants;
                diagnostics = get(ctx, :diagnostics, nothing), stage_sampler = sampler,
                dt_limit, cleaning, pair_signal, timestep_controller = rigid_controller,
                commit_previous = true, rebuild_limit, cell_overflow, rebuild_skin, net_disp_rebuild,
                squared_partials, squared_nblocks)
        else
            @phase HourGlass "12 Update MetaData" timed launch_commit!(state)
        end
    end
    return nothing
end

function enqueue_step!(@nospecialize(ctx), timed::Bool; finish_current::Bool = true, finish_next::Bool = false)
    get(ctx, :rk4_state, nothing) !== nothing &&
        return enqueue_rk4_step!(ctx, timed; finish_current, finish_next)
    (; gpu, cl, sup, red, motion, state, SimKernel, SimConstants, SimDensityDiffusion, SimViscosity,
       FlagKernel, FlagShift, UseMDBC, SingleNeighbor, threads, lanes, bforces, HourGlass) = ctx
    grid      = kernel_grid(cl)
    CellStart = cl.CellStart
    floating  = get(ctx, :floating, nothing)
    floats    = floating !== nothing && floating.active
    position_half, velocity_half = predictor_arrays(sup, gpu)
    density_half = predictor_density(sup, gpu)
    fuse_predictor = get(ctx, :fuse_predictor, false)
    fuse_corrector = get(ctx, :fuse_corrector, false) && sup.FusedStepPartials !== nothing
    squared_partials = fuse_corrector ? sup.FusedStepPartials : nothing
    use_unified_fluid_partials = fuse_corrector && cl.partitioned &&
        get(ctx, :stationary_walls, false) && bforces isa Val{false} &&
        !floats && (FlagShift isa Val{false} || is_consistent_shifting(FlagShift)) && cl.periodicity === nothing &&
        get(ctx, :open_boundary, nothing) === nothing &&
        cl.n_fluid > 0 && cl.n_fluid < length(gpu) &&
        SimDensityDiffusion isa Union{ZeroDensityDiffusion, LinearDensityDiffusion, AbstractFourtakasDiffusion, AbstractComplexDiffusion, AntuonoDensityDiffusion} &&
        get(ctx, :divergence_cleaning, nothing) === nothing &&
        get(ctx, :conservative_pressure, nothing) === nothing &&
        get(ctx, :boundary_mode, NoMDBC()) isa Union{NoMDBC, SimpleMDBC}
    fluid_blocks_u = use_unified_fluid_partials ? cld(cl.n_fluid * typeof(lanes).parameters[1], threads) : 0
    use_unified_fluid_partials = use_unified_fluid_partials &&
        fluid_blocks_u >= cld(length(gpu), GPUKernels.ELEMENTWISE_THREADS) &&
        fluid_blocks_u <= length(sup.FusedStepPartials)
    squared_nblocks = !fuse_corrector ? 0 :
        (use_unified_fluid_partials ? fluid_blocks_u : length(sup.FusedStepPartials))
    pair_signal = get(ctx, :pair_signal, sup.PairSignal)
    use_vel_rho = get(ctx, :use_vel_rho, has_canonical_vel_rho(gpu))
    vel_rho = use_vel_rho ? accepted_vel_rho(gpu) : nothing
    vel_rho_half = use_vel_rho ? predictor_vel_rho(sup, gpu) : nothing
    cell_overflow = get(ctx, :cell_overflow, nothing)
    rebuild_limit = get(ctx, :rebuild_limit, SimKernel.h)
    rebuild_skin = get(ctx, :rebuild_skin, zero(eltype(gpu.Density)))
    net_disp_rebuild = get(ctx, :net_disp_rebuild, false)

    # dt of this step from the reduction of the previous one; also decides
    # whether the step may run at all (cell list rebuild, output time).
    rotation = get(ctx, :rotation, nothing)
    sampler = MotionStageSampler(rotation, get(ctx, :external_forces, ()), Val(SingleNeighbor))
    dt_limit = min(floats ? floating.spring_dt : Inf, viscous_time_step_limit(ctx.SimViscosity, SimKernel))
    if finish_current
        @phase HourGlass "01 Update TimeStep" timed launch_finish!(state, red, SimKernel, SimConstants;
            diagnostics = get(ctx, :diagnostics, nothing), stage_sampler = sampler,
            dt_limit,
            cleaning=cleaning_fields(get(ctx,:divergence_cleaning,nothing)),pair_signal,
            timestep_controller = floats ? rigid_timestep_controller(floating, SimConstants) : nothing,
            rebuild_limit, cell_overflow, rebuild_skin, net_disp_rebuild,
            squared_partials, squared_nblocks)
    end

    launch_rotation!(rotation, gpu.Position, gpu.Velocity, gpu.Type, gpu.GroupMarker, gpu.ID, state;
        pos_cells = sup.PosCells, cell_ids = gpu.CellID, grid, H = SimKernel.H, prepared = true,
        vel_rho, density = gpu.Density, cell_overflow)

    # Stationary cached DBC steps carry the accepted-state caches from final
    # integration; startup and sorting explicitly refresh them.
    # DBC has no neighbor evaluation between motion and per-particle preparation.
    # mDBC needs the moved geometry before its separate boundary correction.
    fused_motion = !UseMDBC
    if motion.active && !fused_motion
        @phase HourGlass "Motion" timed launch_motion!(gpu.Position, gpu.Velocity, gpu.Type, gpu.GroupMarker,
                                                       motion, state; pos_cells = sup.PosCells,
                                                       CellID = gpu.CellID, grid = grid, H = SimKernel.H,
                                                       vel_rho, Density = gpu.Density, cell_overflow)
    end

    if SingleNeighbor
        launch_open_boundary_values!(get(ctx,:open_boundary,nothing),gpu.Position,gpu.Velocity,gpu.Density,
            gpu.Type,gpu.GroupMarker,CellStart,grid,SimKernel,SimConstants,state)
        # CPU "02 Apply MDBC before Half TimeStep": the boundary densities the
        # predictor and the final density update start from are corrected
        # every step, the carried derivative is kept.
        # ClonedPressureBoundary modes overwrite wall densities at the half-step
        # (07 Updated mDBC corrector) and copy them directly into the final step,
        # so the pre-predictor pass is redundant unless an observer or open
        # boundary inspects pre-corrector wall densities.
        if UseMDBC && (!(get(ctx, :boundary_mode, SimpleMDBC()) isa ClonedPressureBoundary) ||
                get(ctx, :density_observer, nothing) !== nothing ||
                get(ctx, :open_boundary, nothing) !== nothing)
            @phase HourGlass "04a NeighborLoopMDBC before Half TimeStep" timed enqueue_boundary_correction!(ctx, state, false; prepared = true)
        end
    else
        # Only the corrector's pair signal is consumed by the next timestep.
        enqueue_state_derivative!(ctx, state, timed, "04a First NeighborLoopMDBC", "04 First NeighborLoop";
            prepare_motion = fused_motion && motion.active, prepared_forces = true, collect_pair_signal = false,
            predictor_output = fuse_predictor ? merge(predictor_outputs(ctx), (; reset_signal = predictor_reset_signal(pair_signal))) : nothing)
    end

    if floats
        @phase HourGlass "05a Floating Predictor" timed begin
            if !SingleNeighbor
                launch_floating_forces!(floating, gpu.Acceleration, gpu.Position, gpu.Type, gpu.GroupMarker,
                                        floating.center, SimConstants.m₀, state)
            end
            prepare_rigid_stage!(floating, state)
            launch_floating_update!(floating, state, SimConstants.g, false; carried = SingleNeighbor,
                cache_derivative = get(ctx, :boundary_mode, NoMDBC()) isa ClonedPressureBoundary)
            solve_rigid_stage!(floating, gpu, cl, SimKernel, state, false)
        end
    end

    if !fuse_predictor
        use_symmetric = get(ctx, :symmetric_interactions, false) && sup.N3LAcc !== nothing
        @phase HourGlass "05b Update To Half TimeStep" timed launch_half_step!(
            position_half, velocity_half, density_half,
            gpu.Position, gpu.Velocity, gpu.Acceleration, gpu.Density, sup.dρdtI,
            gpu.Type, gpu.GroupMarker, motion, state, SimConstants;
            pos_cells = sup.PosCellsₙ⁺, CellID = gpu.CellID, grid = grid, SimKernel = SimKernel,
            boundary_mode = get(ctx, :boundary_mode, SimpleMDBC()),
            reuse_predictors = sup.ReusePredictors, inverse_density = sup.InvDensityₙ⁺,
            pressure = sup.Pressureₙ⁺, carried = SingleNeighbor,
            first_motion = SingleNeighbor && fused_motion && motion.active,
            cleaning = cleaning_fields(get(ctx,:divergence_cleaning,nothing)),
            vel_rho_half, cell_overflow,
            acc_source = use_symmetric ? sup.N3LAcc : nothing,
            clear_rate = use_symmetric,
            shift_velocity = sup.ShiftVelocity, ∇Cᵢ = sup.∇Cᵢ, flag_shift = FlagShift,
            shift_velocity_out = sup.ShiftVelocityₙ⁺,
            cp_ale = _cp_ale_bundle(ctx))
    end
    observe_density_stage!(get(ctx, :density_observer, nothing), :predictor_stored, ctx, state)

    if floats
        @phase HourGlass "05c Floating Half TimeStep" timed launch_floating_particles!(
            floating, position_half, velocity_half, gpu.Position, gpu.Type, gpu.GroupMarker, state, false;
            pos_cells = sup.PosCellsₙ⁺, CellID = gpu.CellID, grid = grid, H = SimKernel.H, particle_ids = gpu.ID,
            vel_rho = vel_rho_half, Density = density_half, cell_overflow)
    end

    launch_rotation!(rotation, position_half, velocity_half, gpu.Type, gpu.GroupMarker, gpu.ID, state;
        fraction = 0.5, pos_cells = sup.PosCellsₙ⁺, cell_ids = gpu.CellID, grid, H = SimKernel.H,
        prepared = true, coefficient_slot = 2,
        vel_rho = vel_rho_half, density = density_half, cell_overflow, overflow_slot = Int32(2))

    launch_open_boundary_values!(get(ctx,:open_boundary,nothing),position_half,velocity_half,density_half,
        gpu.Type,gpu.GroupMarker,CellStart,grid,SimKernel,SimConstants,state)

    if get(ctx,:open_boundary,nothing) !== nothing
        launch_prepare_interactions!(position_half,state;inverse_density = sup.InvDensity,pressure = sup.Pressure,
            Density = density_half,SimConstants,ParticleType = gpu.Type,boundary_mode = get(ctx,:boundary_mode,NoMDBC()))
    end

    if get(ctx, :boundary_mode, SimpleMDBC()) isa ClonedPressureBoundary
        @phase HourGlass "07 Updated mDBC corrector" timed begin
            enqueue_boundary_correction!(ctx, state, true; prepared = true)
        end
    else
        prepare_periodic_bounds!(ctx, position_half, state)
    end

    # With fused corrector, place the accepted moving/rotating wall at t + dt
    # before the corrector gather (which reads only disjoint predictor arrays)
    # so `correct_after_gather!` observes the accepted pose for displacement,
    # velocity, and ghost-point updates identically to `final_step_kernel!`.
    if fuse_corrector
        launch_rotation!(rotation, gpu.Position, gpu.Velocity, gpu.Type, gpu.GroupMarker, gpu.ID, state;
            fraction = 1.0, pos_cells = sup.PosCells, cell_ids = gpu.CellID, grid, H = SimKernel.H,
            prepared = true, coefficient_slot = 3,
            vel_rho, density = gpu.Density, cell_overflow)
    end

    # Corrector: every term, including the viscosity and density diffusion
    # models, is evaluated at the predictor state.
    @phase HourGlass "08 Second NeighborLoop" timed launch_solver_interactions!(
        ctx,position_half,density_half,velocity_half,sup.PosCellsₙ⁺,state; cleaning_half=true,
        pair_signal_precleared=fuse_predictor || fuse_corrector,
        shift_velocity = sup.ShiftVelocityₙ⁺ !== nothing ? sup.ShiftVelocityₙ⁺ : sup.ShiftVelocity,
        corrector_output = fuse_corrector ? corrector_outputs(ctx; zero_wall_partials = !use_unified_fluid_partials) : nothing)

    @phase HourGlass "09 External Forces" timed launch_external_forces!(get(ctx, :external_forces, ()),
        gpu.Acceleration, position_half, velocity_half, gpu.Type, gpu.GroupMarker, state, SimConstants.g;
        half_time = true, prepared = true)

    if floats
        @phase HourGlass "10 Floating Corrector" timed begin
            launch_floating_forces!(floating, gpu.Acceleration, position_half, gpu.Type, gpu.GroupMarker,
                                    floating.center_half, SimConstants.m₀, state)
            prepare_rigid_stage!(floating, state)
            launch_floating_update!(floating, state, SimConstants.g, true)
            solve_rigid_stage!(floating, gpu, cl, SimKernel, state, true)
        end
    end

    # Place the accepted wall before final integration/reduction, so its motion
    # contributes to the next displacement bound and timestep. The step can
    # commit inside final integration, after this absolute placement has run.
    if !fuse_corrector
        launch_rotation!(rotation, gpu.Position, gpu.Velocity, gpu.Type, gpu.GroupMarker, gpu.ID, state;
            fraction = 1.0, pos_cells = sup.PosCells, cell_ids = gpu.CellID, grid, H = SimKernel.H,
            prepared = true, coefficient_slot = 3,
            vel_rho, density = gpu.Density, cell_overflow)
    end

    # The last final-integration block can commit the step and select the next
    # timestep when nothing else of the step follows it.
    open_boundary = get(ctx,:open_boundary,nothing)
    density_observer = get(ctx, :density_observer, nothing)
    cp_proj = _cp_projection_active(ctx)
    cp_post = cp_proj
    fused_end = !fuse_corrector && red.nblocks != 1 && !floats && open_boundary === nothing && density_observer === nothing && !cp_post && !timed
    batch_end = !fused_end ? nothing : (; done = state.blocks_done,
        finish = !finish_next ? nothing : GPUKernels.finish_arguments(red, SimKernel, SimConstants;
            diagnostics = get(ctx, :diagnostics, nothing), stage_sampler = sampler, dt_limit,
            cleaning = cleaning_fields(get(ctx,:divergence_cleaning,nothing)), pair_signal, commit_previous = true,
            rebuild_limit, cell_overflow, rebuild_skin, net_disp_rebuild))

    if !fuse_corrector
        use_symmetric_final = get(ctx, :symmetric_interactions, false) && sup.N3LAcc !== nothing
        @phase HourGlass "11 Update To Final TimeStep" timed launch_final_step!(
            gpu.Position, gpu.Velocity, gpu.Acceleration, gpu.Density,
            sup.dρdtI, density_half, position_half, velocity_half, gpu.Type,
            sup.∇Cᵢ, sup.∇◌rᵢ, state, SimKernel, SimConstants, red, FlagShift;
            boundary_mode = get(ctx, :boundary_mode, SimpleMDBC()),
            ghost_points = isempty(gpu.GhostPoints) ? nothing : gpu.GhostPoints,
            ghost_normals = isempty(gpu.GhostNormals) ? nothing : gpu.GhostNormals,
            boundary_slots = gpu.BoundarySlot,
            pos_cells = sup.PosCells, CellID = gpu.CellID, grid = grid, commit_step = red.nblocks == 1 && open_boundary === nothing && !cp_post,
            inverse_density = sup.InvDensityₙ⁺,
            next_inverse_density = get(ctx, :cache_final_state, false) ? sup.InvDensity : nothing,
            next_pressure = get(ctx, :cache_final_state, false) ? sup.Pressure : nothing,
            diagnostics = get(ctx, :diagnostics, nothing), particle_ids = gpu.ID,
            damping = get(ctx, :damping, ()),cleaning = cleaning_fields(get(ctx,:divergence_cleaning,nothing)),pair_signal,
            batch_end, vel_rho, cell_overflow, vel_rho_half,
            acc_source = use_symmetric_final ? sup.N3LAcc : nothing,
            clear_rate = use_symmetric_final && !SingleNeighbor,
            shift_velocity = sup.ShiftVelocity,
            shift_velocity_in = sup.ShiftVelocityₙ⁺,
            cp_ale = _cp_ale_bundle(ctx))
    end
    cp_proj && enqueue_cp_projection!(ctx, state, vel_rho)
    observe_density_stage!(density_observer, :corrector_stored, ctx, state)

    # Rigid final placement reads neither time nor phase, so a one-block
    # integration may commit before this launch without changing body placement.
    if floats
        @phase HourGlass "11b Floating Final TimeStep" timed launch_floating_particles!(
            floating, gpu.Position, gpu.Velocity, gpu.Position, gpu.Type, gpu.GroupMarker, state, true;
            pos_cells = sup.PosCells, CellID = gpu.CellID, grid = grid, H = SimKernel.H, particle_ids = gpu.ID,
            vel_rho, Density = gpu.Density, cell_overflow)
        UseMDBC && GPUKernels.launch_refresh_floating_ghosts!(gpu, floating_mdbc_pose(ctx, false), state)
    end

    launch_open_boundary_events!(open_boundary,gpu,sup,cl,SimKernel,SimConstants,state)
    launch_open_boundary_values!(open_boundary,gpu.Position,gpu.Velocity,gpu.Density,
        gpu.Type,gpu.GroupMarker,CellStart,grid,SimKernel,SimConstants,state)
    if (red.nblocks != 1 || open_boundary !== nothing || fuse_corrector || cp_post) && !fused_end
        if finish_next
            launch_finish!(state, red, SimKernel, SimConstants;
                diagnostics = get(ctx, :diagnostics, nothing), stage_sampler = sampler,
                dt_limit,
                cleaning = cleaning_fields(get(ctx,:divergence_cleaning,nothing)),pair_signal,
                timestep_controller = floats ? rigid_timestep_controller(floating, SimConstants) : nothing,
                commit_previous = true, rebuild_limit, cell_overflow, rebuild_skin, net_disp_rebuild,
                squared_partials, squared_nblocks)
        else
            @phase HourGlass "12 Update MetaData" timed launch_commit!(state)
        end
    end
    return nothing
end

"""
    prepare_step_graph!(ctx)

Compile and link the current step's exact kernel specializations outside graph
capture. A separate, stopped device step makes every kernel return before
reading or changing simulation data. The stream is drained before releasing
that temporary state. Preparation is repeated after graph invalidation.
"""
function _prepare_step_graph_impl!(@nospecialize(ctx))
    state = ctx.state
    state.graph_kernels_prepared && return nothing
    stopped = typeof(state)()
    stopped.ih[I_STOP] = STOP_OUTPUT
    copyto!(stopped.i, stopped.ih)
    try
        enqueue_step!(_with_state(ctx, stopped), false)
        (ctx.red.nblocks > 1 || get(ctx, :fuse_corrector, false)) &&
            enqueue_step!(_with_state(ctx, stopped), false; finish_next = true)
    finally
        CUDA.synchronize()
    end
    state.graph_kernels_prepared = true
    return nothing
end

function prepare_step_graph!(ctx::NamedTuple)
    @nospecialize ctx
    return _prepare_step_graph_impl!(ctx)
end
prepare_step_graph!(ctx::StepContext) = _prepare_step_graph_impl!(ctx)

"""
    launch_step_graph!(ctx, steps = 1)

Replay the launch sequence of a step batch as a CUDA graph. The graph bakes in the
device pointers of its arguments, and the persistent particle arrays are
swapped with their scratch copies at every cell list rebuild, so one graph
is kept per set of pointers and batch length, keyed by the position array,
the reallocation generation of the cell list and the number of steps. The first call
prepares kernels outside capture, then captures and instantiates the graph.
A capture that fails falls back to direct launches for that batch, retaining
the underlying error when CUDA invalidation would otherwise suppress it.
"""
@inline function _launch_cached_graph!(state::StepState, pos_ptr::UInt, generation::Int, steps::Int)::Bool
    exec = get(state.graphs, (pos_ptr, generation, steps), nothing)
    exec === nothing && return false
    CUDA.launch(exec)
    state.graph_batches += 1
    return true
end

@noinline function _capture_step_graph!(@nospecialize(ctx), steps::Int, @nospecialize(capture))
    state = ctx.state::StepState
    key = (UInt(pointer(ctx.gpu.Position)), Int(ctx.cl.generation), steps)
    prepare_step_graph!(ctx)
    capture_error = Ref{Union{Nothing, String}}(nothing)
    # Output workers query events recorded outside this capture on their
    # own streams. Global capture mode would reject those concurrent calls.
    graph = capture(; flags = CUDA.STREAM_CAPTURE_MODE_RELAXED,
                           throw_error = false) do
        try
            for index in 1:steps
                # Interior graph steps share a commit/next-timestep launch.
                # Keep both ends complete so every batch remains standalone.
                if (ctx isa StepContext || ctx isa NamedTuple) && (ctx.red.nblocks > 1 || get(ctx, :fuse_corrector, false))
                    enqueue_step!(ctx, false; finish_current = index == 1, finish_next = index < steps)
                else
                    enqueue_step!(ctx, false)
                end
            end
        catch err
            # CUDA.capture may return from its finally block on invalidation,
            # suppressing the exception that caused the failure.
            capture_error[] = sprint(showerror, err)
            rethrow()
        end
    end
    if graph === nothing
        state.graph_capture_failures += 1
        state.direct_batches += 1
        if state.graph_capture_error === nothing
            state.graph_capture_error = capture_error[]
        end
        if state.graph_capture_failures == 1
            cause = something(capture_error[], "CUDA invalidated capture without exposing an underlying exception.")
            message = "CUDA graph capture failed for a $steps-step batch; this batch will use direct kernel launches. " *
                "Graphs remain enabled and later batches may capture successfully. Cause: $cause " *
                "configuration.fallbacks retains this event; configuration.execution reports actual graph/direct batch counts."
            logger = hasproperty(ctx, :logger) ? ctx.logger : nothing
            if logger === nothing
                @warn message
            else
                with_logger(logger.Logger) do
                    @warn message
                end
            end
        end
        for _ in 1:steps
            enqueue_step!(ctx, false)
        end
        return nothing
    end
    exec = CUDA.instantiate(graph)
    state.graphs[key] = exec
    CUDA.launch(exec)
    state.graph_batches += 1
    return nothing
end

function launch_step_graph!(@nospecialize(ctx), steps::Int = 1; @nospecialize(capture = CUDA.capture))
    state = ctx.state::StepState
    pos_ptr = UInt(pointer(ctx.gpu.Position))
    gen = Int(ctx.cl.generation)
    _launch_cached_graph!(state, pos_ptr, gen, steps) && return nothing
    return _capture_step_graph!(ctx, steps, capture)
end

"""
    batch_size(state, h, t_out, kmax) -> K

Number of steps to enqueue before the next host read back: the estimated
number of steps until the cell list must be rebuilt or the output time is
reached (from the last read back), plus one so that the device rather than
the host makes the final decision, capped by `kmax`. Steps enqueued beyond
the device side stop are no-ops.
"""
function batch_size(state::StepState{T}, h, t_out, kmax::Int) where {T}
    kmax <= 1 && return 1
    fh = state.fh
    dx = fh[F_DX]
    dx >= h && return 1                        # a rebuild is already due
    d4 = fh[F_DISP]
    dt = fh[F_DT]
    est_rebuild = d4 > zero(T) ? (h - dx) / d4 : T(Inf)
    est_output  = dt > zero(T) ? (Float64(t_out) - fh[F_TIME]) / dt : Inf
    est = min(est_rebuild, est_output)
    isfinite(est) || return kmax
    return clamp(floor(Int, est) + 1, 1, kmax)
end

"""
    OutputPipeline(state, acquire, enqueue, release)

Host bookkeeping for queuing the next batch of steps before waiting for the
current one, so the device keeps working while the host reads the step state,
logs progress, and hands output frames to the writer.

Batches read back into two alternating pinned mirrors. A batch expected to
reach its output deadline is followed by the frame download (`enqueue` into a
buffer from `acquire`), a device-side deadline advance, and the first batch of
the next interval. Otherwise, the queued batch continues the current
interval. Stop flags turn queued steps into no-ops after a rebuild request or
an output that was not anticipated. The host then discards that work and
proceeds as without the pipeline. `release` returns an unused frame buffer.
"""
mutable struct OutputPipeline
    raw::NTuple{2, Vector{UInt8}}
    events::NTuple{2, CuEvent}
    slot::Int             # mirror for the next queued readback
    queued::Int           # mirror of a queued batch not yet waited for; 0 if none
    queued_next::Bool     # that batch follows a deadline advance
    queued_steps::Int
    queued_prepared::Bool # whether the queued batch ran conditional `prepare_cell_grid!`
    advanced::Float64     # deadline installed by the latest device-side advance
    deadline::Float64     # deadline of the interval after the current one; NaN if none
    download::Any         # frame download queued behind the latest batch, or nothing
    acquire::Any
    enqueue::Any
    release::Any
    frames::Int           # frames whose download was queued behind their batch
    discarded::Int        # queued downloads that did not hold an output state
end

function OutputPipeline(state::StepState, acquire, enqueue, release)
    pinned_raw() = (a = zeros(UInt8, length(state.raw_host)); CUDA.pin(a); a)
    raw = (pinned_raw(), pinned_raw())
    events = (CuEvent(CUDA.EVENT_DISABLE_TIMING), CuEvent(CUDA.EVENT_DISABLE_TIMING))
    return OutputPipeline(raw, events, 1, 0, false, 0, false, NaN, NaN, nothing, acquire, enqueue, release, 0, 0)
end

function queue_readback!(p::OutputPipeline, state::StepState)
    slot = p.slot
    enqueue_readback!(state, p.raw[slot], p.events[slot])
    p.slot = 3 - slot
    return slot
end

wait_readback!(p::OutputPipeline, state::StepState, slot::Int) =
    complete_readback!(state, p.raw[slot], p.events[slot])

function discard_download!(p::OutputPipeline)
    if p.download !== nothing
        p.release(p.download)
        p.download = nothing
        p.discarded += 1
    end
    return nothing
end

# Size of a batch queued behind the current one, which starts near `start`
# with the displacement bound `dx`. Like `batch_size`, it ends at the projected
# rebuild or deadline, with one step of margin for timestep variation towards
# the deadline. The device stop flags still end the batch exactly.
function queued_batch_size(start, deadline, dt, dx, d4, h, kmax::Int)
    est_output = (deadline - start) / dt + 1
    est_rebuild = d4 > 0 ? (h - dx) / d4 : Inf
    est = min(est_output, est_rebuild)
    isfinite(est) || return kmax
    return clamp(floor(Int, est) + 1, 1, kmax)
end

@inline function needs_batch_grid_prepare(cl, open_boundary, dx_curr, K::Int, d4, rebuild_limit, rebuild_skin,
                                          net_disp_rebuild::Bool = false)
    (cl.fixed_grid || cl.periodicity !== nothing || open_boundary !== nothing || !cl.grid_initialized ||
        (rebuild_skin > 0 && !net_disp_rebuild)) && return true
    # Conservative 2x displacement margin keeps predictable rebuilds on the
    # zero-extra-sync path while skipping both guarded bbox kernels on batches
    # far from a rebuild. Non-finite inputs safely fall back to preparing.
    return !(dx_curr + 2 * K * d4 < rebuild_limit)
end

"""
    launch_step_batch!(ctx, K, use_graph, timed; prepare_grid = true)

Enqueue `K` steps, optionally followed by the conditional cell-grid preparation
whose header the next step-state readback publishes.
"""
@noinline function _launch_direct_batch!(@nospecialize(ctx), state::StepState, K::Int, timed::Bool)
    state.direct_batches += 1
    for _ in 1:K
        enqueue_step!(ctx, timed)
    end
    return nothing
end

@noinline function _prepare_batch_grid!(@nospecialize(ctx), state::StepState)
    (; gpu, cl, SimKernel, floating, open_boundary) = ctx
    prepare_cell_grid!(cl, gpu.Position, SimKernel.H⁻¹; step = state,
        freeze_state = cl.fixed_grid || open_boundary !== nothing ? grid_freeze_state(gpu, floating) : nothing,
        periodic_state = periodic_particle_state(gpu, floating))
    return nothing
end

const MAX_EXACT_STEP_GRAPHS = 8

@inline function _launch_graph_batch!(@nospecialize(ctx), state::StepState, pos_ptr::UInt, generation::Int, K::Int)
    if K <= 64
        _launch_cached_graph!(state, pos_ptr, generation, K) && return nothing
        if K > 1 && !ispow2(K) && state.exact_graphs_cached < MAX_EXACT_STEP_GRAPHS
            seen = get(state.exact_graph_counts, K, 0) + 1
            state.exact_graph_counts[K] = seen
            if seen >= 2
                _capture_step_graph!(ctx, K, CUDA.capture)
                if haskey(state.graphs, (pos_ptr, generation, K))
                    state.exact_graphs_cached += 1
                end
                return nothing
            end
        end
    end
    remaining = K
    while remaining > 0
        steps = prevpow(2, min(remaining, 64))
        _launch_cached_graph!(state, pos_ptr, generation, steps) ||
            _capture_step_graph!(ctx, steps, CUDA.capture)
        remaining -= steps
    end
    return nothing
end

function _launch_step_batch_fast!(ctx::StepContext, state::StepState{T}, pos_ptr::UInt, generation::Int,
                                  K::Int, use_graph::Bool, timed::Bool, prepare_grid::Bool,
                                  HourGlass::TimerOutput) where {T}
    @timeit HourGlass "03 Launch Steps" begin
        if use_graph
            _launch_graph_batch!(ctx, state, pos_ptr, generation, K)
        else
            _launch_direct_batch!(ctx, state, K, timed)
        end
    end
    if prepare_grid
        @timeit HourGlass "02a Prepare Cell Grid" _prepare_batch_grid!(ctx, state)
    end
    return nothing
end

function launch_step_batch!(@nospecialize(ctx), K::Int, use_graph::Bool, timed::Bool; prepare_grid::Bool = true)
    state = ctx.state::StepState
    HourGlass = ctx.HourGlass::TimerOutput
    pos_ptr = UInt(pointer(ctx.gpu.Position))
    generation = Int(ctx.cl.generation)
    @timeit HourGlass "03 Launch Steps" begin
        if use_graph
            _launch_graph_batch!(ctx, state, pos_ptr, generation, K)
        else
            _launch_direct_batch!(ctx, state, K, timed)
        end
    end

    # Batch ends have accepted full positions. Fixed grids also check for
    # escapes here and request a rebuild before further steps or output.
    # Publish the grid header in the existing timestep readback when needed.
    if prepare_grid
        @timeit HourGlass "02a Prepare Cell Grid" _prepare_batch_grid!(ctx, state)
    end
    return nothing
end

# Mirror the device state into the meta data after a read back.
function sync_meta_data!(@nospecialize(SimMetaData), state::StepState)
    ih = state.ih
    fh = state.fh
    @inbounds begin
        SimMetaData.Iteration = Int(ih[I_ITER])
        SimMetaData.TotalTime = fh[F_TIME]
        if ih[I_PHASE] == PHASE_NEED_DT
            # otherwise `dt` belongs to the step that still has to run
            SimMetaData.CurrentTimeStep = fh[F_DT]
        end
    end
    return nothing
end

#---------------------------------------------------------------
# Time loop
#---------------------------------------------------------------

function validate_shifting(::Type{S}, scheme, variable_resolution) where {S <: ShiftingMode}
    if S <: ConsistentShifting
        scheme isa DualSPHysicsSymplectic &&
            throw(ArgumentError("ConsistentShifting requires SymplecticTimeStepping or SingleNeighborTimeStepping"))
        variable_resolution !== nothing &&
            throw(ArgumentError("ConsistentShifting requires uniform resolution"))
        return nothing
    end
    S <: PlanarShifting || return nothing
    if variable_resolution !== nothing
        isinf(shifting_fraction(S)) || throw(ArgumentError("A PlanarShifting cap requires fixed resolution"))
    end
    return nothing
end

"""
Advance the simulation on the GPU until the next output time. Mirrors the CPU
`SimulationLoop` step for step; see `GPUKernels` for the fused kernels.

The host enqueues batches of steps (`batch_size`) and reads the device
resident step state back once per batch (`GPUStepState`). The device decides
when the cell list has to be rebuilt and when the output time is reached; the
host reacts to the read back state by rebuilding (`rebuild_cell_list!`) or
returning. With `GPUUseGraph` a step is replayed as a CUDA graph.
`GPUClipTimeStepToOutput` shortens steps to reach the deadline exactly;
otherwise full adaptive steps continue until strictly beyond it.
`GPUSyncTimers` forces one step per batch with a synchronization after every
phase so that the timer output is meaningful. `floating` is the state of the
floating bodies (`FloatingArrays`), or `nothing` for a case without them.
"""
@inline function resolve_pair_coordinates(base::Symbol, use_origin_shift::Bool)
    if use_origin_shift
        base === :absolute && return :origin_shifted
        base === :periodic_images_absolute && return :periodic_images_origin_shifted
        base === :translated_absolute && return :periodic_origin_shifted
        base === :torus_absolute && return :torus_origin_shifted
    else
        base === :origin_shifted && return :absolute
        base === :periodic_images_origin_shifted && return :periodic_images_absolute
        base === :periodic_origin_shifted && return :translated_absolute
        base === :torus_origin_shifted && return :torus_absolute
    end
    return base
end

mutable struct _SimLoopArgs
    SimDensityDiffusion::Any; SimViscosity::Any; SimKernel::Any; SimMetaData::Any
    SimConstants::Any; gpu::Any; cl::Any; sup::Any; red::Any; motion::Any; state::Any
    floating::Any; external_forces::Any; damping::Any; rotation::Any; open_boundary::Any
    logger::Any; diagnostics::Any; divergence_cleaning::Any; conservative_pressure::Any; density_observer::Any
    output_clip_times::Any; sample_deadline::Float64; clip_to_sample::Bool
    pair_signal::Any; pipeline::Any; stationary_walls::Bool
    ghost_cache::Any; wall_dispatch::Any; l2_policy::Any; rk4_state::Any; isph_state::Any
    _SimLoopArgs() = new()
end

struct _CachedLoopState{T}
    ctx::StepContext
    batch_rebuild_limit::T
    rebuild_skin::T
    kmax::Int
    use_graph::Bool
    timed::Bool
    use_net_disp_rebuild::Bool
    simple_grid_prep::Bool
    skip_wall_outputs::Bool
    SingleNeighbor::Bool
    cache_final_state::Bool
    fuse_corrector::Bool
    use_symmetric::Bool
    clip_to_output::Bool
end

function _simulation_loop_cached!(
        cs::_CachedLoopState{T}, state::StepState{T}, @nospecialize(SimMetaData),
        gpu::GPUParticles, cl::CellListWorkspace,
        pipeline::Union{Nothing, OutputPipeline}, output_clip_times,
        sample_deadline::Float64, clip_to_sample::Bool) where {T}
    ctx = cs.ctx
    HourGlass = ctx.HourGlass
    frame_time = Float64(next_output_time(SimMetaData))
    t_out = min(frame_time, sample_deadline)
    clip_time = output_clip_times === nothing ? frame_time :
        Float64(output_clip_times[searchsortedfirst(output_clip_times, frame_time)])
    clip_to_sample && (clip_time = min(clip_time, sample_deadline))
    if pipeline !== nothing && pipeline.queued != 0
        pipeline.queued_next && pipeline.advanced == t_out ||
            error("A queued step batch does not start the requested output interval.")
    else
        set_output_time!(state, t_out; clip_timestep = cs.clip_to_output, clip_time)
    end
    pos_ptr = UInt(pointer(gpu.Position))
    return _advance_output_interval!(
        ctx, state, SimMetaData, pipeline, HourGlass,
        t_out, cs.batch_rebuild_limit, cs.rebuild_skin, cs.kmax,
        cs.use_graph, cs.timed, cs.use_net_disp_rebuild, cs.clip_to_output,
        cs.simple_grid_prep, cs.skip_wall_outputs, false,
        cs.SingleNeighbor, cs.cache_final_state, cs.fuse_corrector, cs.use_symmetric,
        pos_ptr, Int(cl.generation), 0, cl.grid_initialized)
end

function SimulationLoop(SimDensityDiffusion::SPHDensityDiffusion, SimViscosity::SPHViscosity, SimKernel,
                        SimMetaData::SimulationMetaData{Dimensions, FloatType},
                        SimConstants, gpu::GPUParticles{Dimensions, FloatType},
                        cl::CellListWorkspace, sup::GPUSupportArrays, red::Union{ReductionWorkspace, Nothing},
                        motion, state::StepState{FloatType};
                        floating = nothing, external_forces = (), damping = (), rotation = nothing, open_boundary = nothing, logger = nothing, diagnostics = nothing,
                        divergence_cleaning = nothing, conservative_pressure = nothing, density_observer = nothing, output_clip_times = nothing,
                        sample_deadline = Inf, clip_to_sample::Bool = false, pair_signal = sup.PairSignal,
                        pipeline::Union{Nothing, OutputPipeline} = nothing, stationary_walls::Bool = false,
                        ghost_cache = nothing, wall_dispatch = nothing, l2_policy = nothing, rk4_state = nothing,
                        isph_state = nothing) where {Dimensions, FloatType}
    if state.reuse_loop_context && state.primed && state.cached_loop_state isa _CachedLoopState{FloatType}
        return _simulation_loop_cached!(
            state.cached_loop_state::_CachedLoopState{FloatType}, state, SimMetaData, gpu, cl,
            pipeline, output_clip_times, Float64(sample_deadline), clip_to_sample)
    end
    a = _SimLoopArgs()
    a.SimDensityDiffusion = SimDensityDiffusion; a.SimViscosity = SimViscosity; a.SimKernel = SimKernel
    a.SimMetaData = SimMetaData; a.SimConstants = SimConstants; a.gpu = gpu; a.cl = cl; a.sup = sup
    a.red = red; a.motion = motion; a.state = state; a.floating = floating
    a.external_forces = external_forces; a.damping = damping; a.rotation = rotation
    a.open_boundary = open_boundary; a.logger = logger; a.diagnostics = diagnostics
    a.divergence_cleaning = divergence_cleaning; a.conservative_pressure = conservative_pressure; a.density_observer = density_observer
    a.output_clip_times = output_clip_times; a.sample_deadline = Float64(sample_deadline)
    a.clip_to_sample = clip_to_sample; a.pair_signal = pair_signal; a.pipeline = pipeline
    a.stationary_walls = stationary_walls; a.ghost_cache = ghost_cache; a.wall_dispatch = wall_dispatch
    a.l2_policy = l2_policy; a.rk4_state = rk4_state; a.isph_state = isph_state
    return _simulation_loop_body!(a)
end

@noinline function _handle_step_rebuild!(
        ctx::StepContext, state::StepState{T}, @nospecialize(SimMetaData),
        batch_prepared::Bool, skip_wall_outputs::Bool, initialize_external_forces::Bool,
        SingleNeighbor::Bool, cache_final_state::Bool, fuse_corrector::Bool, use_symmetric::Bool,
        timed::Bool, generation::Int, image_generation::Int) where {T}
    (; gpu, cl, sup, red, floating, rotation, divergence_cleaning, conservative_pressure, open_boundary,
       SimKernel, SimConstants, boundary_mode, logger, pair_signal, diagnostics,
       ghost_cache, l2_policy) = ctx
    if batch_prepared
        consume_cell_grid!(cl, state.ih) || error("A requested cell-list rebuild has no prepared grid.")
    else
        prepare_cell_grid!(cl, gpu.Position, SimKernel.H⁻¹;
            freeze_state = cl.fixed_grid || open_boundary !== nothing ? grid_freeze_state(gpu, floating) : nothing,
            periodic_state = periodic_particle_state(gpu, floating))
        sync_cell_grid!(cl)
    end
    froze_particles = cl.newly_frozen > 0
    if froze_particles && ctx.frozen_particles isa Val{false}
        # Keep the original pair arithmetic until exclusions exist.
        # Cached graphs captured that specialization and must change.
        invalidate_graphs!(state)
        ctx.frozen_particles = Val(true)
    end
    if cl.generation != generation
        # Capacity growth changed device pointers. Drop cached
        # graphs before any subsequent launches or replay.
        invalidate_graphs!(state)
        generation = cl.generation
    end
    rebuild_cell_list!(gpu, cl, SimKernel.H⁻¹; prepared = true, support = sup, floating, rotation, divergence_cleaning, conservative_pressure,
        constants = SimConstants, boundary_mode, discard_acceleration = true,
        preserve_pressure = cl.nrebuilds == 0, kernel = SimKernel,
        logger, time = SimMetaData.TotalTime, iteration = SimMetaData.Iteration,
        inactive_particles = open_boundary !== nothing, sort_inactive = open_boundary === nothing)
    reset_persisting_l2!(l2_policy)
    if cl.generation != generation
        # Fluid freezing changed the partitioned fluid/wall launch split.
        invalidate_graphs!(state)
        generation = cl.generation
        if pair_signal isa PairSignalPartials
            fill!(pair_signal.values, zero(eltype(pair_signal.values)))
        end
    end
    if skip_wall_outputs && (cl.nrebuilds == 1 || froze_particles || open_boundary !== nothing)
        if open_boundary !== nothing && cl.partitioned
            cl.n_fluid = Int(only(Array(cl.n_fluid_dev)))
        end
        if 0 <= cl.n_fluid < length(gpu)
            wall_range = (cl.n_fluid + 1):length(gpu)
            !isempty(gpu.Acceleration) && fill!(view(gpu.Acceleration, wall_range), zero(eltype(gpu.Acceleration)))
            !isempty(sup.dρdtI) && fill!(view(sup.dρdtI, wall_range), zero(eltype(sup.dρdtI)))
            !isempty(sup.∇Cᵢ) && fill!(view(sup.∇Cᵢ, wall_range), zero(eltype(sup.∇Cᵢ)))
        end
    end
    refresh_ghost_query_cache!(ghost_cache, gpu, cl, sup, SimKernel)
    if sup.PeriodicImages !== nothing
        configure_periodic_images!(sup.PeriodicImages, cl.periodicity, cl.grid, SimKernel)
        if image_generation != sup.PeriodicImages.cl.generation
            invalidate_graphs!(state)
            image_generation = sup.PeriodicImages.cl.generation
        end
    end
    resume_after_rebuild!(state)
    if cache_final_state
        prepare_state_caches!(ctx, state)
    end
    if conservative_pressure !== nothing && !conservative_pressure.ws.fused_ready && open_boundary === nothing
        prepare_conservative_pressure!(
            conservative_pressure, gpu.Position, gpu.Density, gpu.Type,
            cl.CellStart, cl.partitioned ? wall_cell_start(cl) : nothing, kernel_grid(cl),
            SimKernel, SimConstants, cl.partitioned && cl.n_fluid >= 0 ? cl.n_fluid : nothing;
            # Mirrored and moving walls fill the reciprocal cache only in the next evaluation.
            InvDensity = cache_final_state ? sup.InvDensity : nothing, CellID = gpu.CellID,
            Velocity = gpu.Velocity, boundary_data = sup.boundary_data,
            spherical_row_clip = cl.periodicity === nothing ? get(ctx, :spherical_row_clip, Val(false)) : Val(false),
            periodicity = search_periodicity(ctx))
        invalidate_graphs!(state)
    end
    if ctx.SimDensityDiffusion isa AntuonoDensityDiffusion && ctx.SimDensityDiffusion.frozen
        refresh_frozen_density_gradient!(ctx, state)
    end
    # The torus search keeps the accepted derivative and timestep reduction across wrapping.
    rederive = cl.periodicity !== nothing && get(ctx, :torus_search, nothing) === nothing
    if SingleNeighbor || froze_particles || rederive || initialize_external_forces
        enqueue_state_derivative!(ctx, state, timed, "02b Rebuild MDBC", "02c Rebuild NeighborLoop";
            total_acceleration = SingleNeighbor || rederive || initialize_external_forces)
        if sup.PeriodicImages !== nothing && Array(sup.PeriodicImages.invalid)[1] == Int32(2)
            needed = Int(Array(sup.PeriodicImages.count)[1])
            if ensure_periodic_image_capacity!(sup.PeriodicImages, needed)
                invalidate_graphs!(state)
                image_generation = sup.PeriodicImages.cl.generation
                GPUStepState.set_slot!(state.i, state.ih, I_STOP, STOP_NONE)
                enqueue_state_derivative!(ctx, state, timed, "02b Rebuild MDBC", "02c Rebuild NeighborLoop";
                    total_acceleration = SingleNeighbor || rederive || initialize_external_forces)
            end
        end
    end
    if froze_particles || rederive || initialize_external_forces
        launch_step_reduction!(red, gpu.Position, gpu.Velocity, gpu.Acceleration, gpu.Position, SimKernel;
            diagnostics, particle_ids = gpu.ID, cleaning_state = divergence_cleaning, density = gpu.Density,
            types = gpu.Type, constants = SimConstants, pair_signal)
        if fuse_corrector
            fc_max = cl.partitioned ? max(1, cld(length(gpu) * typeof(ctx.lanes).parameters[1], ctx.threads)) : length(sup.FusedStepPartials)
            launch_squared_step_reduction!(sup.FusedStepPartials, gpu.Position, gpu.Velocity, gpu.Acceleration, gpu.Position;
                pair_signal, max_blocks = fc_max)
        end
        GPUStepState.set_slot!(state.i, state.ih, I_PHASE, PHASE_NEED_DT)
        initialize_external_forces = false
    elseif fuse_corrector && cl.partitioned && cl.generation != generation
        fill!(sup.FusedStepPartials, zero(eltype(sup.FusedStepPartials)))
    end
    if use_symmetric
        fill!(sup.N3LAcc, zero(eltype(sup.N3LAcc)))
        if !(sup.N3LAcc isa CuVector{AccRate{3, Float32}})
            SingleNeighbor || fill!(sup.dρdtI, zero(eltype(sup.dρdtI)))
        end
        if pair_signal isa PairSignalPartials
            fill!(pair_signal.values, zero(eltype(pair_signal.values)))
        end
    end
    pos_ptr = UInt(pointer(gpu.Position))
    grid_init = cl.grid_initialized::Bool
    return pos_ptr, Int(generation), Int(image_generation), initialize_external_forces, grid_init
end

function _advance_output_interval!(
        ctx::StepContext, state::StepState{T}, @nospecialize(SimMetaData),
        pipeline::Union{Nothing, OutputPipeline}, HourGlass::TimerOutput,
        t_out::Float64, batch_rebuild_limit::T, rebuild_skin::T, kmax::Int,
        use_graph::Bool, timed::Bool, use_net_disp_rebuild::Bool, clip_to_output::Bool,
        simple_grid_prep::Bool, skip_wall_outputs::Bool, initialize_external_forces::Bool,
        SingleNeighbor::Bool, cache_final_state::Bool, fuse_corrector::Bool, use_symmetric::Bool,
        pos_ptr::UInt, generation::Int, image_generation::Int, grid_initialized::Bool) where {T}
    fh = state.fh
    ih = state.ih
    skin_needs_prep = rebuild_skin > zero(T) && !use_net_disp_rebuild
    while true
        batch_prepared = true
        if pipeline === nothing
            K = batch_size(state, batch_rebuild_limit, t_out, kmax)
            dx_curr = fh[F_DX]
            d4 = fh[F_DISP]
            batch_prepared = if simple_grid_prep && grid_initialized && !skin_needs_prep
                !(dx_curr + 2 * K * d4 < batch_rebuild_limit)
            else
                needs_batch_grid_prepare(ctx.cl, ctx.open_boundary, dx_curr, K, d4, batch_rebuild_limit, rebuild_skin, use_net_disp_rebuild)
            end
            _launch_step_batch_fast!(ctx, state, pos_ptr, generation, K, use_graph, timed, batch_prepared, HourGlass)
            @timeit HourGlass "13 Read Back State" begin
                readback!(state)
                sync_meta_data!(SimMetaData, state)
            end
        else
            start = fh[F_TIME]
            dt = fh[F_DT]
            d4 = fh[F_DISP]
            dx_curr = fh[F_DX]
            if pipeline.queued != 0
                slot = pipeline.queued
                K = pipeline.queued_steps
                batch_prepared = pipeline.queued_prepared
                pipeline.queued = 0
            else
                K = batch_size(state, batch_rebuild_limit, t_out, kmax)
                batch_prepared = if simple_grid_prep && grid_initialized && !skin_needs_prep
                    !(dx_curr + 2 * K * d4 < batch_rebuild_limit)
                else
                    needs_batch_grid_prepare(ctx.cl, ctx.open_boundary, dx_curr, K, d4, batch_rebuild_limit, rebuild_skin, use_net_disp_rebuild)
                end
                _launch_step_batch_fast!(ctx, state, pos_ptr, generation, K, use_graph, timed, batch_prepared, HourGlass)
                slot = queue_readback!(pipeline, state)
            end
            dx_end = dx_curr + K * d4
            if dt > 0 && dx_end < batch_rebuild_limit
                reaches = start + K * dt > t_out
                queue_next = !reaches || isfinite(pipeline.deadline)
                if reaches && queue_next
                    pipeline.download === nothing || error("An output download is still pending.")
                    dl = pipeline.acquire()
                    pipeline.enqueue(dl)
                    pipeline.download = dl
                    launch_advance_output!(state, pipeline.deadline)
                    pipeline.advanced = pipeline.deadline
                    pipeline.queued_steps = queued_batch_size(t_out, pipeline.deadline, dt, dx_end, d4, batch_rebuild_limit, kmax)
                elseif queue_next
                    pipeline.queued_steps = queued_batch_size(start + K * dt, t_out, dt, dx_end, d4, batch_rebuild_limit, kmax)
                end
                if queue_next
                    pipeline.queued_next = reaches
                    qK = pipeline.queued_steps
                    qprep = if simple_grid_prep && grid_initialized && !skin_needs_prep
                        !(dx_end + 2 * qK * d4 < batch_rebuild_limit)
                    else
                        needs_batch_grid_prepare(ctx.cl, ctx.open_boundary, dx_end, qK, d4, batch_rebuild_limit, rebuild_skin, use_net_disp_rebuild)
                    end
                    pipeline.queued_prepared = qprep
                    _launch_step_batch_fast!(ctx, state, pos_ptr, generation, qK, use_graph, timed, qprep, HourGlass)
                    pipeline.queued = queue_readback!(pipeline, state)
                end
            end
            @timeit HourGlass "13 Read Back State" begin
                wait_readback!(pipeline, state, slot)
                sync_meta_data!(SimMetaData, state)
            end
        end

        stop = ih[I_STOP]
        cur_time = fh[F_TIME]
        if pipeline !== nothing
            reached = stop == STOP_OUTPUT || (stop == STOP_NONE &&
                GPUStepState.output_time_reached(cur_time, t_out, clip_to_output))
            reached || discard_download!(pipeline)
            if pipeline.queued != 0
                if reached ? !pipeline.queued_next : stop != STOP_NONE
                    CUDA.synchronize()
                    pipeline.queued = 0
                elseif !reached
                    pipeline.queued_next = false
                end
            end
        end
        if stop == STOP_REBUILD
            @timeit HourGlass "02a Actual Calculate IndexCounter" begin
                pos_ptr, generation, image_generation, initialize_external_forces, grid_initialized =
                    _handle_step_rebuild!(ctx, state, SimMetaData, batch_prepared, skip_wall_outputs,
                        initialize_external_forces, SingleNeighbor, cache_final_state, fuse_corrector,
                        use_symmetric, timed, generation, image_generation)
            end
        elseif stop == STOP_PERIODIC_IMAGES
            imgs = ctx.sup.PeriodicImages
            if imgs !== nothing && Array(imgs.invalid)[1] == Int32(2)
                needed = Int(Array(imgs.count)[1])
                if ensure_periodic_image_capacity!(imgs, needed)
                    invalidate_graphs!(state)
                    image_generation = imgs.cl.generation
                    GPUStepState.set_slot!(state.i, state.ih, I_STOP, STOP_NONE)
                    continue
                end
            end
            throw(ArgumentError("An active periodic force source became nonfinite or left its grid; inspect particle motion and domain bounds"))
        elseif stop == STOP_OUTPUT || GPUStepState.output_time_reached(cur_time, t_out, clip_to_output)
            break
        end
    end
    return nothing
end

@noinline function _simulation_loop_body!(a::_SimLoopArgs)
    state = a.state::StepState
    SimMetaData = a.SimMetaData
    pipeline = a.pipeline::Union{Nothing, OutputPipeline}
    if state.reuse_loop_context && state.primed && state.cached_loop_state !== nothing
        cs = state.cached_loop_state
        ctx = cs.ctx
        HourGlass = ctx.HourGlass
        frame_time = Float64(next_output_time(SimMetaData))
        t_out = min(frame_time, a.sample_deadline)
        output_clip_times = a.output_clip_times
        clip_time = output_clip_times === nothing ? frame_time : Float64(output_clip_times[searchsortedfirst(output_clip_times, frame_time)])
        a.clip_to_sample && (clip_time = min(clip_time, a.sample_deadline))
        if pipeline !== nothing && pipeline.queued != 0
            pipeline.queued_next && pipeline.advanced == t_out ||
                error("A queued step batch does not start the requested output interval.")
        else
            set_output_time!(state, t_out; clip_timestep = cs.clip_to_output, clip_time)
        end
        pos_ptr = UInt(pointer(ctx.gpu.Position))
        cl = ctx.cl
        return _advance_output_interval!(
            ctx, state, SimMetaData, pipeline, HourGlass,
            t_out, cs.batch_rebuild_limit, cs.rebuild_skin, cs.kmax,
            cs.use_graph, cs.timed, cs.use_net_disp_rebuild, cs.clip_to_output,
            cs.simple_grid_prep, cs.skip_wall_outputs, false,
            cs.SingleNeighbor, cs.cache_final_state, cs.fuse_corrector, cs.use_symmetric,
            pos_ptr, Int(cl.generation), 0, cl.grid_initialized::Bool)
    end
    (; SimDensityDiffusion, SimViscosity, SimKernel, SimConstants, gpu, cl, sup, red, motion,
       floating, external_forces, damping, rotation, open_boundary, logger, diagnostics, divergence_cleaning, conservative_pressure,
       density_observer, output_clip_times, sample_deadline, clip_to_sample, pair_signal,
       stationary_walls, ghost_cache, wall_dispatch, l2_policy, rk4_state, isph_state) = a
    Dimensions, FloatType, SMode, KMode, BMode, LMode = typeof(SimMetaData).parameters
    validate_shifting(SMode, SimMetaData.TimeSteppingMode, SimMetaData.VariableResolution)
    if divergence_cleaning !== nothing
        (SimMetaData.TimeSteppingMode isa SymplecticTimeStepping || SimMetaData.TimeSteppingMode isa RK4TimeStepping) &&
            sup.PeriodicImages === nothing &&
            open_boundary === nothing && diagnostics === nothing && (floating === nothing || !floating.active) ||
            throw(ArgumentError("Divergence cleaning requires symplectic or RK4 stepping, translated queries and no open/floating/diagnostic state"))
        length(divergence_cleaning.psi) == length(gpu) || throw(DimensionMismatch("Cleaning state must cover all particles"))
    end
    if SimMetaData.TimeSteppingMode isa DualSPHysicsSymplectic
        return dual_simulation_loop!(SimDensityDiffusion, SimViscosity, SimKernel,
            SimMetaData, SimConstants, gpu, cl, sup, rotation, state, damping; sample_deadline)
    end
    if SimMetaData.TimeSteppingMode isa ISPHTimeStepping
        scheme = SimMetaData.TimeSteppingMode
        do_shift = scheme.shifting_strength > 0.0 && scheme.max_shift_fraction > 0.0
        st = isph_state === nothing ? allocate_isph_state(gpu, SimViscosity; shifting = do_shift) : isph_state
        return isph_simulation_loop!(SimViscosity, SimKernel, SimMetaData, SimConstants,
            gpu, cl, sup, motion, rotation, floating, external_forces, damping,
            state, st; open_boundary, logger, diagnostics, sample_deadline)
    end
    HourGlass = SimMetaData.HourGlass
    h = SimKernel.h

    # The mode type parameters of the meta data select the kernel variants at
    # compile time; the time stepping scheme is a run time field set by
    # `RunSimulation`.
    FlagKernel     = Val(KMode === StoreKernelOutput)
    FlagShift      = Val((SMode <: PlanarShifting || SMode <: ConsistentShifting) ? SMode : false)
    UseMDBC        = BMode !== NoMDBC
    periodic_images_enabled(SimMetaData,SimKernel) == (sup.PeriodicImages !== nothing) ||
        throw(ArgumentError("GPUPeriodicImages must match the allocated support arrays; reallocate after changing this option"))
    if sup.PeriodicImages !== nothing && cl.nrebuilds > 0
        previous_image_generation = sup.PeriodicImages.cl.generation
        configure_periodic_images!(sup.PeriodicImages,cl.periodicity,cl.grid,SimKernel)
        previous_image_generation == sup.PeriodicImages.cl.generation || invalidate_graphs!(state)
    end
    SimMetaData.GPUCacheInteractionFields == (sup.InvDensity !== nothing && sup.Pressure !== nothing) &&
        (sup.InvDensity === nothing) == (sup.Pressure === nothing) ||
        throw(ArgumentError("GPUCacheInteractionFields must match the allocated support arrays; reallocate support arrays after changing this option."))
    if KMode === StoreKernelOutput
        require_particle_field(gpu, :Kernel)
        require_particle_field(gpu, :KernelGradient)
    end
    if UseMDBC && BMode !== SalihBC
        require_particle_field(gpu, :GhostPoints)
        require_particle_field(gpu, :GhostNormals)
    end
    if FlagShift !== Val(false)
        length(sup.∇Cᵢ) == length(gpu) ||
            throw(ArgumentError("GPU shifting buffers were not allocated; enable shifting when allocating support arrays."))
        if SMode <: ConsistentShifting
            (sup.ShiftVelocity !== nothing && length(sup.ShiftVelocity) == length(gpu)) ||
                throw(ArgumentError("ConsistentShifting requires ShiftVelocity support arrays; allocate support with consistent_shifting = true."))
        end
    end
    if SimDensityDiffusion isa AntuonoDensityDiffusion
        (sup.DensityGradient !== nothing && length(sup.DensityGradient) == length(gpu)) ||
            throw(ArgumentError("AntuonoDensityDiffusion requires DensityGradient support arrays; allocate support with antuono_diffusion = true."))
        (sup.PeriodicImages === nothing || sup.PeriodicImages.density_gradient !== nothing) ||
            throw(ArgumentError("AntuonoDensityDiffusion with GPUPeriodicImages requires PeriodicImageWorkspace allocated with density_gradient = true."))
    end
    boundary_mode = BMode()
    SingleNeighbor = SimMetaData.TimeSteppingMode isa SingleNeighborTimeStepping
    configuration = effective_configuration(SimMetaData, SimKernel, SimDensityDiffusion, SimViscosity;
        particle_count = length(gpu))
    configuration = rigid_configuration(configuration, floating)
    configuration = cleaning_configuration(configuration,divergence_cleaning)
    use_symmetric = sup.N3LAcc !== nothing && symmetric_interactions_enabled(SimMetaData, SimKernel, SimDensityDiffusion, SimViscosity;
        floating, external_forces, rotation, open_boundary, divergence_cleaning, conservative_pressure, density_observer)
    fuse_predictor = !use_symmetric && sup.FusePredictor && predictor_fusion_enabled(SimMetaData;
        motion, floating, external_forces, rotation, open_boundary, divergence_cleaning, conservative_pressure,
        viscosity = SimViscosity,
        symmetric_interactions = use_symmetric, lanes = configuration.effective.lanes_per_particle, kernel = SimKernel)
    fuse_corrector = !use_symmetric && sup.FuseCorrector && sup.FusedStepPartials !== nothing &&
        corrector_fusion_enabled(SimMetaData;
            motion, floating, external_forces, rotation, open_boundary, damping,
            divergence_cleaning, conservative_pressure, viscosity = SimViscosity, density_observer, diagnostics,
            symmetric_interactions = use_symmetric, lanes = configuration.effective.lanes_per_particle, kernel = SimKernel)
    use_vel_rho = (gpu.VelRho isa CuVector{VelRho{Dimensions, FloatType}}) &&
        (sup.PeriodicImages === nothing || sup.PeriodicImages.sorted.VelRho !== nothing)
    use_vel_rho_p = has_canonical_vel_rho_p(gpu)
    use_pos4 = has_canonical_pos4(gpu) &&
        (sup.PeriodicImages === nothing || sup.PeriodicImages.sorted.Pos4 !== nothing)
    use_sph_clip = configuration.effective.spherical_row_clip &&
        (cl.periodicity === nothing || sup.PeriodicImages !== nothing) &&
        density_observer === nothing
    use_net_disp_rebuild = configuration.effective.net_displacement_rebuild &&
        density_observer === nothing
    use_origin_shift = configuration.effective.origin_shift &&
        (!iszero(gpu.origin) || state.configuration === nothing || state.configuration.effective.origin_shift)
    configuration = merge(configuration, (; effective = merge(configuration.effective,
        (; origin_shift = use_origin_shift,
           pair_coordinates = resolve_pair_coordinates(configuration.effective.pair_coordinates, use_origin_shift),
           interaction_kernel = use_symmetric ? :symmetric_interaction_kernel! : configuration.effective.interaction_kernel,
           symmetric_interactions = use_symmetric,
           fuse_predictor, fuse_corrector, partitioned_cell_list = cl.partitioned,
           pack_vel_rho = use_vel_rho, pack_vel_rho_p = use_vel_rho_p, pack_position = use_pos4, spherical_row_clip = use_sph_clip,
           net_displacement_rebuild = use_net_disp_rebuild,
           sparse_grid = is_sparse(cl),
           rebuild_skin = (use_sph_clip || use_net_disp_rebuild) ? configuration.effective.rebuild_skin : 0.0))))
    if state.configuration != configuration
        if state.configuration !== nothing && state.configuration.effective != configuration.effective
            invalidate_graphs!(state)
        end
        state.configuration = configuration
        if logger !== nothing && LMode === StoreLog
            log_effective_configuration(logger, configuration; phase = "resolved before launches", to_console = false)
        end
    end
    effective = configuration.effective
    threads    = effective.interaction_threads
    lanes      = Val(effective.lanes_per_particle)
    bforces    = Val(SimMetaData.GPUBoundaryForces)
    use_radial = effective.radial_interactions
    use_scalar_sps = effective.scalar_sps_viscosity
    use_preloaded_types = effective.preload_interaction_types
    interaction_always_inline = effective.interaction_always_inline
    interaction_fastmath = effective.interaction_fastmath
    interaction_mode_changed = state.radial_interactions != use_radial ||
        state.symmetric_interactions != use_symmetric ||
        state.scalar_sps_viscosity != use_scalar_sps ||
        state.preload_interaction_types != use_preloaded_types ||
        state.interaction_always_inline != interaction_always_inline ||
        state.interaction_fastmath != interaction_fastmath
    if interaction_mode_changed
        invalidate_graphs!(state)
        state.radial_interactions = use_radial
        state.symmetric_interactions = use_symmetric
        state.scalar_sps_viscosity = use_scalar_sps
        state.preload_interaction_types = use_preloaded_types
        state.interaction_always_inline = interaction_always_inline
        state.interaction_fastmath = interaction_fastmath
    end
    radial = Val(use_radial)
    scalar_sps = Val(use_scalar_sps)
    preload_types = Val(use_preloaded_types)

    timed     = SimMetaData.GPUSyncTimers
    use_graph = effective.use_graph
    kmax      = effective.max_steps_per_sync
    cache_final_state = open_boundary === nothing && !UseMDBC && !motion.active && (floating === nothing || !floating.active) &&
        sup.InvDensity !== nothing && sup.Pressure !== nothing
    rebuild_skin = (use_sph_clip || use_net_disp_rebuild) && effective.rebuild_skin > 0 ?
        FloatType(effective.rebuild_skin) * SimKernel.H : zero(FloatType)
    rebuild_limit = h
    batch_rebuild_limit = rebuild_skin > zero(FloatType) ?
        min(h, (use_net_disp_rebuild ? FloatType(2) : FloatType(4)) * rebuild_skin) : h
    use_torus = torus_search_enabled(SimMetaData, SimKernel)
    cell_overflow = (use_sph_clip || use_net_disp_rebuild || use_torus) ? cl.cell_overflow : nothing
    spherical_row_clip = Val(use_sph_clip)

    ctx = StepContext()
    ctx.gpu = gpu
    ctx.cl = cl
    ctx.sup = sup
    ctx.red = red
    ctx.motion = motion
    ctx.floating = floating
    ctx.external_forces = external_forces
    ctx.damping = damping
    ctx.divergence_cleaning = divergence_cleaning
    ctx.conservative_pressure = conservative_pressure
    ctx.rotation = rotation
    ctx.open_boundary = open_boundary
    ctx.state = state
    ctx.SimKernel = SimKernel
    ctx.SimConstants = SimConstants
    ctx.SimDensityDiffusion = SimDensityDiffusion
    ctx.SimViscosity = SimViscosity
    ctx.FlagKernel = FlagKernel
    ctx.FlagShift = FlagShift
    ctx.UseMDBC = UseMDBC
    ctx.SingleNeighbor = SingleNeighbor
    ctx.threads = threads
    ctx.lanes = lanes
    ctx.bforces = bforces
    ctx.radial = radial
    ctx.scalar_sps = scalar_sps
    ctx.preload_types = preload_types
    ctx.symmetric_interactions = use_symmetric
    ctx.interaction_always_inline = interaction_always_inline
    ctx.interaction_fastmath = interaction_fastmath
    ctx.HourGlass = HourGlass
    ctx.boundary_mode = boundary_mode
    ctx.mdbc_threads = effective.mdbc_threads
    ctx.mdbc_lanes = Val(effective.mdbc_lanes_per_ghost)
    ctx.short_row_bit_walk = Val(effective.short_row_bit_walk)
    ctx.frozen_particles = Val(open_boundary !== nothing || cl.frozen_total > 0)
    ctx.cache_final_state = cache_final_state
    ctx.fuse_predictor = fuse_predictor
    ctx.fuse_corrector = fuse_corrector
    ctx.diagnostics = diagnostics
    ctx.periodic_cell_coordinates = SimMetaData.GPUPeriodicCellCoordinates
    ctx.logger = LMode === StoreLog ? logger : nothing
    ctx.density_observer = density_observer
    ctx.pair_signal = pair_signal
    ctx.stationary_walls = stationary_walls
    ctx.ghost_cache = ghost_cache
    ctx.wall_dispatch = timed ? nothing : wall_dispatch
    ctx.use_vel_rho = use_vel_rho || use_vel_rho_p
    ctx.cell_overflow = cell_overflow
    ctx.spherical_row_clip = spherical_row_clip
    ctx.rebuild_skin = rebuild_skin
    ctx.rebuild_limit = rebuild_limit
    ctx.net_disp_rebuild = use_net_disp_rebuild
    ctx.l2_policy = l2_policy
    ctx.tensile_instability_control = Val(effective.tensile_instability_control)
    ctx.torus_search = use_torus ? GPUKernels.TorusSearch(cl.periodicity, SimKernel.H, cl.grid) : nothing
    ctx.rk4_state = if SimMetaData.TimeSteppingMode isa RK4TimeStepping
        rk4_state !== nothing ? rk4_state :
            allocate_rk4_state(gpu, sup, divergence_cleaning, floating; fuse_stages = fuse_predictor)
    else
        nothing
    end

    frame_time = next_output_time(SimMetaData)
    t_out = min(frame_time, sample_deadline)
    clip_time = output_clip_times === nothing ? frame_time : output_clip_times[searchsortedfirst(output_clip_times, frame_time)]
    clip_to_sample && (clip_time = min(clip_time, sample_deadline))
    if pipeline !== nothing && pipeline.queued != 0
        # The device advanced to this deadline behind the batch queued last call.
        pipeline.queued_next && pipeline.advanced == t_out && !interaction_mode_changed ||
            error("A queued step batch does not start the requested output interval.")
    else
        set_output_time!(state, t_out; clip_timestep = SimMetaData.GPUClipTimeStepToOutput, clip_time)
    end

    if SingleNeighbor && interaction_mode_changed && state.primed && cl.nrebuilds > 0
        # The carried derivative belongs to the previous operator/compiler options.
        step = HostStep(state)
        enqueue_state_derivative!(ctx, step, timed, "00a Refresh Interaction MDBC", "00b Refresh Interaction Derivative")
    end

    initialize_external_forces = !state.primed && (!isempty(external_forces) || sup.PairSignal !== nothing)
    skip_wall_outputs = cl.partitioned && boundary_mode isa ClonedPressureBoundary &&
        (stationary_walls || (boundary_mode isa SalihBC &&
         (!fuse_corrector || !(SimMetaData.TimeSteppingMode isa RK4TimeStepping)))) &&
        bforces isa Val{false} &&
        FlagKernel isa Val{false} && (FlagShift isa Val{false} || is_concentration_shifting(FlagShift)) &&
        (floating === nothing || !floating.active) && divergence_cleaning === nothing
    if !state.primed
        # A caller may supply an already sorted cell list with fresh support arrays.
        if cl.partitioned && pair_signal isa PairSignalPartials
            fill!(pair_signal.values, zero(eltype(pair_signal.values)))
        end
        if skip_wall_outputs && cl.nrebuilds > 0 && 0 <= cl.n_fluid < length(gpu)
            wall_range = (cl.n_fluid + 1):length(gpu)
            !isempty(gpu.Acceleration) && fill!(view(gpu.Acceleration, wall_range), zero(eltype(gpu.Acceleration)))
            !isempty(sup.dρdtI) && fill!(view(sup.dρdtI, wall_range), zero(eltype(sup.dρdtI)))
            !isempty(sup.∇Cᵢ) && fill!(view(sup.∇Cᵢ, wall_range), zero(eltype(sup.∇Cᵢ)))
        end
        if ghost_cache !== nothing && cl.nrebuilds > 0
            refresh_ghost_query_cache!(ghost_cache, gpu, cl, sup, SimKernel)
        end
        if cache_final_state && cl.nrebuilds > 0
            prepare_state_caches!(ctx, HostStep(state))
        end
        if initialize_external_forces && cl.nrebuilds > 0
            enqueue_state_derivative!(ctx, HostStep(state), timed,
                "00a Initial Force MDBC", "00b Initial Force Derivative"; total_acceleration = true)
            initialize_external_forces = false
        end
        if use_symmetric && cl.nrebuilds > 0
            fill!(sup.N3LAcc, zero(eltype(sup.N3LAcc)))
            if !(sup.N3LAcc isa CuVector{AccRate{3, Float32}})
                SingleNeighbor || fill!(sup.dρdtI, zero(eltype(sup.dρdtI)))
            end
        end
        # No final step kernel has run yet: reduce the initial state for the
        # first time step. There is no half state yet; the initial displacement
        # bound already forces a cell list rebuild before the first step.
        position_half = sup.ReusePredictors ? gpu.Position : sup.Positionₙ⁺
        launch_step_reduction!(red, gpu.Position, gpu.Velocity, gpu.Acceleration, position_half, SimKernel;
            diagnostics, particle_ids = gpu.ID,cleaning_state=divergence_cleaning,density=gpu.Density,types=gpu.Type,constants=SimConstants,pair_signal)
        if fuse_corrector
            fc_max = cl.partitioned ? max(1, cld(length(gpu) * typeof(lanes).parameters[1], threads)) : length(sup.FusedStepPartials)
            launch_squared_step_reduction!(sup.FusedStepPartials, gpu.Position, gpu.Velocity, gpu.Acceleration, position_half;
                pair_signal, max_blocks = fc_max)
        end
        if use_symmetric && pair_signal isa PairSignalPartials
            sym_blocks = symmetric_interaction_blocks(length(gpu), SYMMETRIC_DEFAULT_THREADS)
            if length(pair_signal.values) > sym_blocks
                fill!(view(pair_signal.values, (sym_blocks + 1):length(pair_signal.values)), zero(eltype(pair_signal.values)))
            end
        end
        state.primed = true
    end

    generation = Int(cl.generation)
    image_generation = sup.PeriodicImages === nothing ? 0 : Int(sup.PeriodicImages.cl.generation)
    simple_grid_prep = !cl.fixed_grid && cl.periodicity === nothing && open_boundary === nothing
    clip_to_output = SimMetaData.GPUClipTimeStepToOutput::Bool
    if state.reuse_loop_context && sup.PeriodicImages === nothing
        state.cached_loop_state = _CachedLoopState{FloatType}(
            ctx, FloatType(batch_rebuild_limit), FloatType(rebuild_skin), Int(kmax),
            Bool(use_graph), Bool(timed), Bool(use_net_disp_rebuild), simple_grid_prep,
            skip_wall_outputs, SingleNeighbor, cache_final_state, fuse_corrector, use_symmetric,
            clip_to_output)
    end
    pos_ptr = UInt(pointer(gpu.Position))
    return _advance_output_interval!(
        ctx, state, SimMetaData, pipeline, HourGlass::TimerOutput,
        Float64(t_out), FloatType(batch_rebuild_limit), FloatType(rebuild_skin), Int(kmax),
        Bool(use_graph), Bool(timed), Bool(use_net_disp_rebuild), clip_to_output,
        simple_grid_prep, skip_wall_outputs, initialize_external_forces,
        SingleNeighbor, cache_final_state, fuse_corrector, use_symmetric,
        pos_ptr, generation, image_generation, cl.grid_initialized::Bool)
end

#---------------------------------------------------------------
# Driver
#---------------------------------------------------------------

include("GPUDualSymplecticDriver.jl")
include("GPUISPHDriver.jl")

function run_variable_resolution end
function run_dual_variable_resolution end
function run_dual_gpu end
function resolve_dual_gpu_config end
function dual_gpu_available end

"""
    RunSimulation(; SimGeometry, SimMetaData, SimConstants, SimKernel, SimLogger,
                    SimParticles, SimViscosity, SimDensityDiffusion, SimTimeStepping,
                    ParticleNormalsPath, SimMeasurements = nothing, SimExternalForces = nothing,
                    SimRotation = nothing,
                    SimMotion = nothing,
                    ParaviewPressureRange = nothing)

Run a complete simulation on the GPU. Same interface as the CPU version: the
shifting, kernel output, mDBC and log modes are the type parameters of
`SimMetaData`, the time stepping scheme is `SimTimeStepping`
(`SymplecticTimeStepping()` or `SingleNeighborTimeStepping()`). On return the
host `SimParticles` hold the final state (reordered by cell, like the CPU
version). Returns a [`SimulationResult`](@ref) with final host state,
performance statistics, diagnostics and a termination reason. Ignoring the
return value preserves existing usage. Interrupted runs return
`:interrupted` with `final_state.complete = false`; other errors propagate.
`DualSPHysicsSymplectic()` selects the separate reference DBC integration,
Float64 clock and neighbour-relative timestep limits. It requires direct
execution and the supported reference physics; see the wave-maker case guide.
`result.configuration` reports requested/supported/effective settings and
fallback reasons, plus observed graph/direct batch counts. It is available
with `NoLog` too; `StoreLog` prints the startup configuration before the progress
table and keeps subsequent configuration reports in the saved log only.

`SimMetaData.GPUClipTimeStepToOutput = true` clips adaptive steps to output
deadlines and ends exactly at `SimulationTime` in the metadata's precision.
The default `false` preserves full adaptive steps and strict overshoot.
Clipping changes trajectories and may change step counts.
`SimOutputClipTimes` can specify a subset of the output schedule
at which to clip in the standard symplectic solver. Other outputs sample
the first accepted step at or after their requested time.

With `SimMetaData.GPUDoublePosition` the positions (and ghost node
positions) are integrated in `Float64` while everything else stays in
`FloatType`; the pair loops then work on cell relative positions in
`FloatType` (see `GPUCellGrid`). Host particle arrays allocated with
`AllocateDataStructures(SimGeometry, SimMetaData)` already hold `Float64`
positions; other host arrays are converted on upload and download.

`SimMeasurements` optionally records selected pressure, velocity, water-column
and free-surface series at output times. With asynchronous output, samples are
computed by the output worker rather than the timestep kernels.

`SimExternalForces` accepts an `ExternalForce` or a tuple/vector of histories,
one per fluid `GroupMarker`. Forces are evaluated on the device at each
derivative evaluation, including startup/rebuilds and the predictor state at
half time. The single-neighbor scheme carries the previous evaluated total
acceleration into its next predictor. Gravity is applied once and the final
total acceleration participates in the adaptive timestep reduction.

`SimDamping` accepts `DampingZone`, `DampingBox`, `DampingCylinder`, or `UniformFlowZone` values,
individually or in a tuple/vector. Completed fluid velocities are damped or relaxed at
their accepted positions after integration; boundaries, floating bodies and
frozen particles are unchanged. This works with both CPU-style schemes, CUDA
graphs and `DualSPHysicsSymplectic`.

`SimMetaData.VariableResolution = VariableResolutionConfig(region; fine_geometry, ...)`
selects the two-domain GPU backend. The ordinary `SimGeometry`, `SimConstants`,
`SimKernel` and `SimParticles` describe its coarse domain. Fine constants/kernel
can be supplied or derived from the ratio. The normal output names, selected
fields, schedules, logger and `SimulationResult` are used; `SimParticles` is
resized to the final exported combined state. `final_state.resolution` contains
the two host domain snapshots. See `VariableResolutionConfig` for supported
models and boundary modes. `SimDamping` acts on both domains.

`SimRotation = RotationMotion(...)` prescribes physical rotation of one
`Moving` group in nonperiodic 2D DBC cases. The input geometry is the zero-angle
reference. Walls are placed absolutely at the start, predictor and accepted
times, with matching angular wall velocity and refreshed cell-relative
positions. Gravity remains in world coordinates; no external forces are implied.

`SimMotion = PrescribedMotion(...)` or `MotionSystem(...)` extends absolute
placement to translations, arbitrary-axis 3D rotations, circular translation,
sequences and hierarchical motion in nonperiodic 2D/3D DBC cases. Nonperiodic
Simple mDBC cases support translation-only motion; the moving ghost point is
rebuilt from its fixed wall-normal offset. Sampled histories and analytical
segments provide matching trajectory derivatives. Periodic DBC cases also
support independent translations with zero displacement along the periodic
axis; rotations and parent hierarchies remain unsupported.
`SimMotion`, `SimRotation` and `MotionDetails` must target disjoint groups.
These motion features do not imply numerical equivalence with DualSPHysics'
increment-based wall velocities or its event/XML system.

`ParaviewPressureRange = (min, max)` fixes the generated ParaView pressure color
scale in Pa. By default use zero through the hydrostatic pressure of the initial
fluid height plus one particle spacing. This scale stays fixed across frames;
use an explicit range for impacts or negative pressures.
"""
mutable struct _RunOutputState
    Dimensions::Int
    SimMetaData::Any
    SimConstants::Any
    SimParticles::Any
    SimKernel::Any
    SimLogger::SimulationLogger
    HourGlass::TimerOutput
    StoreLogOutput::Bool
    NumberOfPoints::Int
    initial_steps::Int
    damping::Any
    paraview_pressure_range::Any
    gpu::Any
    cl::Any
    state::Any
    floating::Any
    floating_markers::Any
    floating_log::Any
    has_floating::Bool
    sample_floating::Bool
    output::Any
    gpu_buffers::Any
    output_memory::Any
    staging::Any
    free::Any
    jobs::Any
    host_frames::Any
    ready::Any
    writer::Any
    collector::Any
    pipeline::Union{Nothing, OutputPipeline}
    measurement_fields::Any
    direct_writer_slabs::Bool
    reuse_output_order::Bool
    occ_ws::Union{Nothing, OccupiedCellsWorkspace}
    export_scale::Any
    current_grid_due::Bool
    write_time::Float64
    output_frames::Int
    grid_cells_scratch::Any
    grid_cells_seen::Any
    output_workers_stopped::Bool
    output_streams_closed::Bool
    output_finalized::Bool
    live_viewer::Union{Nothing, LiveViewer}
    isph_state::Any
    _RunOutputState() = new()
end

function _run_log_floating!(os::_RunOutputState, t, @nospecialize(s))
    os.floating_log === nothing && return nothing
    floating = os.floating
    floating_markers = os.floating_markers
    Dimensions = os.Dimensions
    for b in 1:Int(floating.nbodies)
        if Dimensions == 2
            row = (t, b, floating_markers[b], s.center[b]..., s.velocity[b]..., s.angle[b], s.omega[b], s.load_force[b]..., s.load_torque[b])
            if hasproperty(s, :constraint_force)
                total = s.load_force[b] + s.constraint_force[b] + s.gravity_force[b]
                row = (row..., s.constraint_force[b]..., s.constraint_torque[b], s.gravity_force[b]..., total...)
            end
            println(os.floating_log, join(row, ","))
        else
            row = (t, b, floating_markers[b], s.center[b]..., s.velocity[b]...,
                s.orientation[b]..., s.omega[b]..., s.load_force[b]..., s.load_torque[b]...)
            if hasproperty(s, :constraint_force)
                total = s.load_force[b] + s.constraint_force[b] + s.gravity_force[b]
                row = (row..., s.constraint_force[b]..., s.constraint_torque[b]..., s.gravity_force[b]..., total...)
            end
            println(os.floating_log, join(row, ","))
        end
    end
    flush(os.floating_log)
    return nothing
end

function _run_enqueue_frame!(os::_RunOutputState, @nospecialize(dl))
    return enqueue_download!(dl, os.gpu; floating = os.floating,
        rebuild_count = os.reuse_output_order ? os.cl.nrebuilds : nothing,
        occ_ws = os.occ_ws, grid = os.cl.grid, H = os.SimKernel.H,
        export_scale = os.export_scale, export_grid = os.current_grid_due,
        async_output = os.SimMetaData.GPUAsyncOutput,
        extra_pressure = os.isph_state === nothing ? nothing : os.isph_state.pressure,
        extra_free_surface = os.isph_state === nothing ? nothing : os.isph_state.ppe.free_surface)
end

@inline function _live_publish_collector!(os::_RunOutputState, @nospecialize(dl), @nospecialize(job::OutputFrameJob))
    lv = os.live_viewer
    lv === nothing && return nothing
    publish_download_frame!(lv, dl, job.counter, job.time, job.dt, job.wall_time, job.iteration;
        export_scale = os.export_scale)
    st = os.state
    cl = os.cl
    exec_path = st.graph_batches > 0 ? (st.direct_batches > 0 ? :mixed : :cuda_graph) :
        (st.direct_batches > 0 ? :direct : :not_run)
    flt = os.floating
    flt_masses = flt !== nothing ? Array(flt.mass) : nothing
    spr_forces = nothing
    spr_torques = nothing
    if flt !== nothing && hasproperty(flt, :springs) && !isempty(flt.springs)
        try
            nb = Int(flt.nbodies)
            sf = [zeros(Float64, 3) for _ in 1:nb]
            stq = [zeros(Float64, 3) for _ in 1:nb]
            for sp in floating_spring_state(flt)
                b = Int(sp.body)
                if 1 <= b <= nb
                    f = sp.force
                    sf[b][1] += Float64(f[1]); sf[b][2] += Float64(f[2])
                    length(f) >= 3 && (sf[b][3] += Float64(f[3]))
                    t = sp.torque
                    if t isa Number
                        stq[b][3] += Float64(t)
                    else
                        stq[b][1] += Float64(t[1]); stq[b][2] += Float64(t[2])
                        length(t) >= 3 && (stq[b][3] += Float64(t[3]))
                    end
                end
            end
            spr_forces = sf
            spr_torques = stq
        catch
        end
    end
    moving_forces = compute_moving_forces(dl, Float64(os.SimConstants.m₀), os.Dimensions, dl.origin)
    publish_telemetry!(lv;
        frame = job.counter,
        iteration = job.iteration,
        sim_time = job.time,
        dt = job.dt,
        wall_time = job.wall_time,
        cell_list_rebuilds = cl.nrebuilds,
        grid_dims = cl.grid.dims,
        frozen_particles = cl.frozen_total,
        readbacks = st.readbacks,
        captured_graphs = length(st.graphs) + (os.isph_state === nothing ? 0 : GPUPPE._captured_graph_count(os.isph_state.ppe)),
        execution_path = exec_path,
        floating_state = dl.floating,
        floating_markers = os.floating_markers,
        floating_masses = flt_masses,
        gravity_g = Float64(os.SimConstants.g),
        spring_forces = spr_forces,
        spring_torques = spr_torques,
        moving_forces = moving_forces,
        origin = dl.origin)
    return nothing
end

function _run_write_frame!(os::_RunOutputState, @nospecialize(job::OutputFrameJob))
    t0 = time()
    dl = job.download
    SimMetaData = os.SimMetaData
    SimParticles = os.SimParticles
    Dimensions = os.Dimensions
    if !SimMetaData.GPUAsyncOutput
        CUDA.synchronize(dl.event)
        _live_publish_collector!(os, dl, job)
    end
    UniqueCells = if os.measurement_fields === nothing && isempty(dl.cid)
        CartesianIndex{Dimensions}[]
    else
        apply_download!(dl, SimParticles, job.grid;
            fields = os.measurement_fields === nothing ? () : os.measurement_fields)
    end
    os.sample_floating || _run_log_floating!(os, job.time, dl.floating === nothing || iszero(dl.origin) ? dl.floating :
        merge(dl.floating, (; center = [SVector{Dimensions, Float64}(c) + dl.origin for c in dl.floating.center])))
    SimMetaData.IndexCounter = length(UniqueCells)
    os.output.save_particles(job.counter, job.time; download = dl, staged_slot = os.direct_writer_slabs)
    if SimMetaData.ExportGridCells && dl.grid_due
        grid_cells = if dl.grid_gpu_used && gpu_occupied_cells_valid(dl.grid_header, dl.grid_linear)
            decode_occupied_cells!(os.grid_cells_scratch, dl.grid_linear, Int(dl.grid_header[1]),
                dl.grid_box_origin, dl.grid_box_dims)
        elseif !isempty(dl.grid_fallback)
            dl.grid_fallback
        else
            occupied_cells_host(first(dl.buffers), os.export_scale,
                os.grid_cells_scratch, os.grid_cells_seen; origin = dl.origin)
        end
        SimMetaData.IndexCounter = length(grid_cells)
        os.output.save_grid(job.counter, grid_cells, SimParticles, job.time)
    end
    if !SimMetaData.GPUAsyncOutput
        put!(os.free, dl)
    end
    os.write_time += time() - t0
    os.output_frames += 1
    return nothing
end

function _run_writer_task!(os::_RunOutputState)
    for job in os.ready
        _run_write_frame!(os, job)
        put!(os.host_frames.free, job.download)
    end
    return nothing
end

function _run_collector_task!(os::_RunOutputState)
    D = os.Dimensions
    try
        for job in os.jobs
            frame = acquire_output_frame!(os.host_frames)
            collect_download!(frame, job.download; export_scale = os.export_scale)
            _live_publish_collector!(os, job.download, job)
            os.direct_writer_slabs && os.output.stage_particles(job.download)
            put!(os.free, job.download)
            put!(os.ready, OutputFrameJob{D}(frame, job.counter, job.time, job.grid, job.dt, job.wall_time, job.iteration))
        end
    finally
        close(os.ready)
    end
    return nothing
end

function _run_stop_output_workers!(os::_RunOutputState)
    os.output_workers_stopped && return nothing
    os.output_workers_stopped = true
    close(os.jobs)
    try
        os.collector === nothing || wait(os.collector)
    finally
        try
            os.writer === nothing || wait(os.writer)
        finally
            try
                CUDA.synchronize()
                foreach(free!, os.staging)
            finally
                os.floating_log === nothing || close(os.floating_log)
            end
        end
    end
    return nothing
end

function _run_close_output_streams!(os::_RunOutputState)
    os.output_streams_closed && return nothing
    @timeit os.HourGlass "13c Close Data Streams" begin
        try
            _run_stop_output_workers!(os)
        finally
            os.output.close_files()
        end
    end
    os.output_streams_closed = true
    return nothing
end

function _run_finalize_output!(os::_RunOutputState, status::String, exit_finalizer::Ref{Union{Nothing, Function}})
    os.output_finalized && return nothing
    _run_close_output_streams!(os)

    SimMetaData = os.SimMetaData
    SimLogger = os.SimLogger
    HourGlass = os.HourGlass
    cl = os.cl
    state = os.state
    pipeline = os.pipeline

    AutoOpenParaview(SimMetaData, os.SimConstants, os.output.variable_names;
        pressure_range = os.paraview_pressure_range,
        show_damping = !isempty(os.damping))
    AutoOpenLiveViewer(SimMetaData; viewer = os.live_viewer)

    if os.StoreLogOutput
        log_effective_configuration(SimLogger, configuration_snapshot(state); phase = "final", to_console = false)
        elapsed = SimulationLoggerConfiguration.elapsed_wall_time(SimLogger)
        steps_taken = max(0, SimMetaData.Iteration - os.initial_steps)
        physical_progress = max(0.0, Float64(SimMetaData.TotalTime) - SimLogger.clock.initial_time)
        ms_per_step = steps_taken > 0 ? 1e3 * elapsed / steps_taken : NaN
        mparticle_steps_per_s = elapsed > 0 && steps_taken > 0 ?
            (steps_taken * os.NumberOfPoints / 1e6) / elapsed : NaN
        mean_dt = steps_taken > 0 ? physical_progress / steps_taken : NaN
        log_lines = String[
            "Cell list rebuilds: $(cl.nrebuilds), grid dims: $(cl.grid.dims)",
        ]
        cl.fixed_grid && push!(log_lines, "Fixed-grid frozen particles (total): $(cl.frozen_total)")
        push!(log_lines, "Device grid status reads: $(cl.grid_status_readbacks), capacity growths: $(cl.capacity_growths), " *
              "bounding-box host partial reads: $(cl.bbox_host_readbacks)")
        captured_graphs_count = length(state.graphs) + (os.isph_state === nothing ? 0 : GPUPPE._captured_graph_count(os.isph_state.ppe))
        push!(log_lines, "Host read backs of the step state: $(state.readbacks) for $(SimMetaData.Iteration) steps, " *
              "captured step graphs: $(captured_graphs_count)")
        os.isph_state === nothing ||
            push!(log_lines, SimulationLoggerConfiguration.pcg_summary_line(
                GPUPPE.pcg_telemetry_summary(os.isph_state.ppe)))
        pipeline === nothing ||
            push!(log_lines, "Pipelined batches: $(pipeline.frames) output frames queued behind their batch, " *
                  "$(pipeline.discarded) queued downloads discarded")
        if steps_taken > 0 && isfinite(ms_per_step) && isfinite(mparticle_steps_per_s)
            push!(log_lines, @sprintf("Solver throughput: %.4f ms/step, %.4f M particle-steps/s, mean dt = %.6e s (%d steps)",
                           ms_per_step, mparticle_steps_per_s, mean_dt, steps_taken))
        end
        if !SimMetaData.GPUSyncTimers
            push!(log_lines, "TimerOutput note: GPUSyncTimers = false; phase timings reflect asynchronous host enqueue and readback wait boundaries rather than per-kernel GPU execution time.")
        end
        push!(log_lines, @sprintf("Output frame write time (%s): %.2f [s], %d frames buffered per file flush",
                       SimMetaData.GPUAsyncOutput ? "writer task, overlapped with GPU work" : "simulation thread",
                       os.write_time, os.output.frames_per_flush))
        SimulationLoggerConfiguration.emit_log_lines(SimLogger.Logger, log_lines)
        SimulationLoggerConfiguration.log_gpu_memory(SimLogger, os.gpu_buffers, os.NumberOfPoints;
            phase = "final, current cell-list capacity", output_memory = os.output_memory)
        LogFinal(SimLogger, HourGlass; status = status)

        close(SimLogger.LoggerIo)
        AutoOpenLogFile(SimLogger, SimMetaData)
    else
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
    end

    println(stdout, sprint(_format_timer_table, HourGlass))
    os.output_finalized = true
    exit_finalizer[] = nothing
    return nothing
end

struct _OutputAcquireFn; os::_RunOutputState; end
(f::_OutputAcquireFn)() = take!(f.os.free)
struct _OutputEnqueueFn; os::_RunOutputState; end
(f::_OutputEnqueueFn)(@nospecialize(dl)) = _run_enqueue_frame!(f.os, dl)
struct _OutputReleaseFn; os::_RunOutputState; end
(f::_OutputReleaseFn)(@nospecialize(dl)) = put!(f.os.free, dl)
struct _OutputWriterFn; os::_RunOutputState; end
(f::_OutputWriterFn)() = _run_writer_task!(f.os)
struct _OutputCollectorFn; os::_RunOutputState; end
(f::_OutputCollectorFn)() = _run_collector_task!(f.os)
struct _ExitFinalizerFn
    os::_RunOutputState
    ref::Ref{Union{Nothing, Function}}
end
function (f::_ExitFinalizerFn)()
    if !f.os.output_finalized
        @warn "Julia is exiting before the simulation completed; closing VTKHDF output, " *
              "finalizing the log, and opening ParaView for the data written so far."
        _run_finalize_output!(f.os, "stopped as Julia exited", f.ref)
    end
    return nothing
end

mutable struct _RunSimArgs
    SimGeometry::Any; SimMetaData::Any; SimConstants::Any
    SimKernel::Any; SimLogger::SimulationLogger; SimParticles::Any
    SimViscosity::Any; SimDensityDiffusion::Any; SimTimeStepping::Any
    ParticleNormalsPath::Union{Nothing, String}
    SimMeasurements::Union{Nothing, MeasurementConfig}
    SimExternalForces::Any; SimRigidBodyDynamics::Any; SimOpenBoundaries::Any
    SimDamping::Any; SimDivergenceCleaning::Any; SimConservativePressure::Any; SimDensityObserver::Any
    SimStateSampling::Any; SimOutputClipTimes::Union{Nothing, Vector{Float64}}
    SimRotation::Union{Nothing, RotationMotion}
    SimMotion::Union{Nothing, PrescribedMotion, MotionSystem}
    ParaviewPressureRange::Any; SimL2Policy::Union{Nothing, L2AccessPolicy}
    SimLiveViewer::Union{Nothing, LiveViewer}
    SimRestart::Union{Nothing, RestartCheckpoint, AbstractString}
    SimDualGPU::Any
    _RunSimArgs() = new()
end

function RunSimulation(; SimGeometry::AbstractVector,
    SimMetaData::SimulationMetaData,
    SimConstants::SimulationConstants,
    SimKernel::SPHKernelInstance,
    SimLogger::SimulationLogger,
    SimParticles::StructArray,
    SimViscosity::SPHViscosity,
    SimDensityDiffusion::SPHDensityDiffusion,
    SimTimeStepping::TimeSteppingMode,
    ParticleNormalsPath::Union{Nothing, String} = nothing,
    SimMeasurements::Union{Nothing, MeasurementConfig} = nothing,
    SimExternalForces = nothing,
    SimRigidBodyDynamics = nothing,
    SimOpenBoundaries = nothing,
    SimDamping = nothing,
    SimDivergenceCleaning = nothing,
    SimConservativePressure::Union{Nothing, ConservativePressure} = nothing,
    # Opt-in synchronous stage observer; see validation case density_budget.jl.
    SimDensityObserver = nothing,
    SimStateSampling = nothing,
    SimOutputClipTimes::Union{Nothing,Vector{Float64}} = nothing,
    SimRotation::Union{Nothing,RotationMotion} = nothing,
    SimMotion::Union{Nothing,PrescribedMotion,MotionSystem} = nothing,
    ParaviewPressureRange = nothing,
    SimL2Policy::Union{Nothing, L2AccessPolicy} = nothing,
    SimLiveViewer::Union{Nothing, LiveViewer} = nothing,
    SimRestart::Union{Nothing, RestartCheckpoint, AbstractString} = nothing,
    SimDualGPU = nothing,
    )
    a = _RunSimArgs()
    a.SimGeometry = SimGeometry; a.SimMetaData = SimMetaData
    a.SimConstants = SimConstants; a.SimKernel = SimKernel; a.SimLogger = SimLogger
    a.SimParticles = SimParticles; a.SimViscosity = SimViscosity
    a.SimDensityDiffusion = SimDensityDiffusion; a.SimTimeStepping = SimTimeStepping
    a.ParticleNormalsPath = ParticleNormalsPath; a.SimMeasurements = SimMeasurements
    a.SimExternalForces = SimExternalForces; a.SimRigidBodyDynamics = SimRigidBodyDynamics
    a.SimOpenBoundaries = SimOpenBoundaries; a.SimDamping = SimDamping
    a.SimDivergenceCleaning = SimDivergenceCleaning; a.SimConservativePressure = SimConservativePressure; a.SimDensityObserver = SimDensityObserver
    a.SimStateSampling = SimStateSampling; a.SimOutputClipTimes = SimOutputClipTimes
    a.SimRotation = SimRotation; a.SimMotion = SimMotion
    a.ParaviewPressureRange = ParaviewPressureRange; a.SimL2Policy = SimL2Policy
    a.SimLiveViewer = SimLiveViewer; a.SimRestart = SimRestart; a.SimDualGPU = SimDualGPU
    return _run_simulation_body!(a)
end

@noinline function _run_simulation_body!(a::_RunSimArgs)
    (; SimGeometry, SimMetaData, SimConstants, SimKernel, SimLogger, SimParticles,
       SimViscosity, SimDensityDiffusion, SimTimeStepping, ParticleNormalsPath, SimMeasurements,
       SimExternalForces, SimRigidBodyDynamics, SimOpenBoundaries, SimDamping, SimDivergenceCleaning, SimConservativePressure,
       SimDensityObserver, SimStateSampling, SimOutputClipTimes, SimRotation, SimMotion,
       ParaviewPressureRange, SimL2Policy, SimLiveViewer, SimRestart, SimDualGPU) = a
    effective_dual_spec = SimDualGPU !== nothing ? SimDualGPU : SimMetaData.GPUDualGPU
    dual_cfg = resolve_dual_gpu_config(effective_dual_spec)
    if dual_cfg !== nothing
        if dual_cfg.fallback_single_gpu && dual_cfg.devices === nothing && !dual_gpu_available()
            @info "DualGPU (:auto): fewer than 2 CUDA devices detected; running on single GPU."
        else
            return run_dual_gpu(; SimDualGPU = dual_cfg, SimGeometry, SimMetaData, SimConstants, SimKernel, SimLogger,
                SimParticles, SimViscosity, SimDensityDiffusion, SimTimeStepping, ParticleNormalsPath,
                SimMeasurements, SimExternalForces, SimRigidBodyDynamics, SimOpenBoundaries, SimDamping,
                SimDivergenceCleaning, SimConservativePressure, SimDensityObserver, SimStateSampling, SimOutputClipTimes,
                SimRotation, SimMotion, ParaviewPressureRange, SimL2Policy,
                SimLiveViewer, SimRestart)
        end
    end
    Dimensions, FloatType, SMode, KMode, BMode, LMode = typeof(SimMetaData).parameters
    if SimTimeStepping isa ISPHTimeStepping && !hasproperty(SimParticles, :Pressure)
        SimParticles = StructArray(merge(StructArrays.components(SimParticles), (; Pressure = zeros(FloatType, length(SimParticles)))))
    end
    has_floating_geom = any(g -> g.Type == Floating || g.Floating !== nothing, SimGeometry)
    restart_floating = nothing
    if SimRestart !== nothing
        checkpoint = SimRestart isa AbstractString ? load_restart_checkpoint(SimRestart) : SimRestart
        restart_floating = checkpoint.floating
        if has_floating_geom || restart_floating !== nothing
            SimRigidBodyDynamics === nothing && SimMetaData.VariableResolution === nothing &&
                !hasproperty(restart_floating, :constraint_force) ||
                throw(ArgumentError("Floating-body restart does not support native multibody dynamics or variable resolution."))
            has_floating_geom && restart_floating !== nothing ||
                throw(ArgumentError("Floating-body restart requires the original floating geometry and a checkpoint with body state."))
            if hasproperty(restart_floating, :group_markers)
                markers = [g.GroupMarker for g in SimGeometry if g.Type == Floating]
                restart_floating.group_markers == markers ||
                    throw(ArgumentError("Floating-body restart requires the original order of floating group markers."))
            end
        end
        prepare_restart!(SimParticles, SimMetaData, checkpoint;
            SimConstants, SimKernel, SimViscosity, SimDensityDiffusion, SimTimeStepping)
    end
    # Background sweep workers share cancellation but must not attach to the default viewer.
    builder_cancel = get(task_local_storage(), :sph_builder_cancel, nothing)
    if builder_cancel === nothing || SimLiveViewer !== nothing
        SimLiveViewer = resolve_live_viewer(SimLiveViewer)
    end
    SimGeometry isa Vector{SPHGeometry{Dimensions, FloatType}} ||
        throw(MethodError(RunSimulation, (SimGeometry, SimMetaData)))

    validate_shifting(SMode, SimTimeStepping, SimMetaData.VariableResolution)
    sample_floating = SimStateSampling !== nothing && get(SimStateSampling, :floating_history, false)
    if SimStateSampling !== nothing
        times = SimStateSampling.times
        independent_body_history = Dimensions == 3 && sample_floating && SimMetaData.GPUClipTimeStepToOutput
        (SimMetaData.VariableResolution === nothing || independent_body_history) && !isempty(times) &&
            all(isfinite, times) && all(>(0), diff(times)) && SimMetaData.TotalTime < first(times) &&
            last(times) <= SimMetaData.SimulationTime ||
            throw(ArgumentError("State sampling requires strictly increasing deadlines within the run; variable resolution supports only clipped 3D floating histories"))
    end
    CUDA.functional() || error("CUDA is not functional on this machine; use the CPU package SPHExample instead.")
    if SimOutputClipTimes !== nothing
        outputs = SimMetaData.OutputTimes
        SimMetaData.GPUClipTimeStepToOutput && SimTimeStepping isa SymplecticTimeStepping &&
            SimMetaData.VariableResolution === nothing && SimOpenBoundaries === nothing &&
            outputs isa Vector{Float64} && !isempty(SimOutputClipTimes) &&
            all(>(0), diff(SimOutputClipTimes)) && first(SimOutputClipTimes) > 0 &&
            last(SimOutputClipTimes) == SimMetaData.SimulationTime && all(in(outputs), SimOutputClipTimes) ||
            throw(ArgumentError("SimOutputClipTimes requires standard clipped symplectic output and an increasing subset of OutputTimes ending at SimulationTime"))
    end
    if SimDensityObserver !== nothing
        !SimMetaData.GPUUseGraph && !SimMetaData.GPUFusePredictor &&
            !SimMetaData.GPUCacheInteractionFields && !SimMetaData.GPURadialInteractions &&
            !SimMetaData.GPUInteractionFastMath && SimMetaData.GPULanesPerParticle == 1 &&
            BMode === NoMDBC && SMode === NoShifting &&
            SimTimeStepping isa SymplecticTimeStepping && SimMetaData.VariableResolution === nothing &&
            SimMetaData.Periodicity === nothing && SimOpenBoundaries === nothing &&
            SimDivergenceCleaning === nothing && SimRigidBodyDynamics === nothing &&
            SimRotation === nothing && SimExternalForces === nothing && SimDamping === nothing &&
            all(g -> g.Type in (Fluid, Fixed, Moving), SimGeometry) &&
            SimDensityDiffusion isa Union{ZeroDensityDiffusion, ZeroGravityLinearDensityDiffusion, LinearDensityDiffusion} ||
            throw(ArgumentError("Density observer requires direct one-lane unfused uncached reference DBC/NoShifting symplectic stepping with no additional physics"))
    end
    !(SimTimeStepping isa ISPHTimeStepping) && !SimMetaData.GPULegacyTimestep && SimMetaData.GPUTimestepDiagnosticsEvery > 0 &&
        throw(ArgumentError("Pairwise timestep limiter provenance is not implemented; set GPULegacyTimestep=true for the legacy diagnostic"))
    validate_cleaning(SimDivergenceCleaning,SimMetaData,SimKernel,SimTimeStepping;
        open_boundary=SimOpenBoundaries,floating=any(g -> g.Type == Floating,SimGeometry))
    if BMode <: WallContactMDBC
        SimMetaData.VariableResolution === nothing && SimMetaData.Periodicity === nothing &&
            (SimTimeStepping isa SymplecticTimeStepping || SimTimeStepping isa ISPHTimeStepping) &&
            (SMode === NoShifting || SMode <: ConsistentShifting) ||
            throw(ArgumentError("$BMode requires uniform, nonperiodic symplectic or ISPH stepping with NoShifting or ConsistentShifting"))
    end
    if SimMetaData.VariableResolution !== nothing && SimTimeStepping isa DualSPHysicsSymplectic && SimTimeStepping.respect_stability_limits
        throw(ArgumentError("Current-stage timestep retries require uniform resolution; strict variable-resolution stepping is not implemented"))
    end
    if SimOpenBoundaries !== nothing
        is_isph_open = SimTimeStepping isa ISPHTimeStepping
        supported_open_mode = (SimOpenBoundaries isa OpenChannel{FloatType} && (BMode in (NoMDBC, SalihBC) || (is_isph_open && BMode in (SimpleMDBC, UpdatedMDBC, FreeSlipMDBC)))) ||
            (SimOpenBoundaries isa ImpingingJet{FloatType} && (BMode in (SimpleMDBC, UpdatedMDBC, SalihBC) || (is_isph_open && BMode in (NoMDBC, FreeSlipMDBC))))
        supported_open_mode |= SimOpenBoundaries isa SpinningInlet{FloatType} && !is_isph_open && BMode === NoMDBC
        valid_dims = SimOpenBoundaries isa SpinningInlet ? Dimensions == 3 : SimOpenBoundaries isa OpenChannel ? Dimensions in (2,3) : Dimensions == 2
        supported_open_mode && valid_dims && SMode === NoShifting &&
            SimMetaData.Periodicity === nothing && SimMetaData.VariableResolution === nothing && !SimMetaData.GPUFixedGrid &&
            !(SimTimeStepping isa DualSPHysicsSymplectic) && SimMetaData.TotalTime == 0 && SimMetaData.Iteration == 0 &&
            SimMotion === nothing && SimRotation === nothing &&
            SimExternalForces === nothing && SimDamping === nothing ||
            throw(ArgumentError("Open boundaries require matching precision, a nonperiodic expanding grid, no shifting and no prescribed/external particle motion. Use 3D WCSPH and NoMDBC for SpinningInlet, 2D/3D for OpenChannel or 2D for ImpingingJet. WCSPH channels use DBC or SalihBC and impinging jets require mDBC or SalihBC."))
    end
    custom_interaction_mass = any(g -> g.Floating !== nothing && g.Floating.InteractionMass !== nothing,SimGeometry)
    if custom_interaction_mass
        SimMetaData.Periodicity === nothing && SimMetaData.VariableResolution === nothing &&
            !(SimTimeStepping isa DualSPHysicsSymplectic) &&
            (SimDensityDiffusion isa ZeroDensityDiffusion || SimDensityDiffusion isa AbstractFourtakasDiffusion) ||
            throw(ArgumentError("custom floating InteractionMass requires nonperiodic single-resolution standard stepping and zero/Fourtakas diffusion"))
    end
    if SimRigidBodyDynamics !== nothing
        SimRigidBodyDynamics isa RigidBodyDynamics || throw(ArgumentError("SimRigidBodyDynamics must be RigidBodyDynamics or nothing"))
        Dimensions in (2,3) && SimMetaData.Periodicity === nothing && SimMetaData.VariableResolution === nothing ||
            throw(ArgumentError("native multibody dynamics requires nonperiodic, single-resolution 2D or 3D"))
        SimTimeStepping isa DualSPHysicsSymplectic && throw(ArgumentError("native multibody dynamics requires the standard symplectic or single-neighbor integrator"))
        SimRigidBodyDynamics.max_timestep === nothing || SimMetaData.GPUTimestepDiagnosticsEvery == 0 ||
            throw(ArgumentError("SPH acoustic/force timestep diagnostics do not support the native rigid timestep controller"))
    end
    if SimMetaData.GPUTensileInstabilityControl && (SimTimeStepping isa DualSPHysicsSymplectic || SimMetaData.VariableResolution !== nothing)
        throw(ArgumentError("GPUTensileInstabilityControl requires uniform-resolution SymplecticTimeStepping, SingleNeighborTimeStepping, or RK4TimeStepping"))
    end
    if SimTimeStepping isa RK4TimeStepping
        SimMetaData.VariableResolution === nothing ||
            throw(ArgumentError("RK4TimeStepping currently requires uniform resolution"))
    end
    validate_conservative_pressure(SimConservativePressure; rk4 = SimTimeStepping isa RK4TimeStepping,
        open_boundaries = SimOpenBoundaries !== nothing)
    if SimMetaData.VariableResolution !== nothing
        return run_variable_resolution(; SimGeometry,SimMetaData,SimConstants,SimKernel,SimLogger,SimParticles,
            SimViscosity,SimDensityDiffusion,SimTimeStepping,ParticleNormalsPath,SimMeasurements,SimExternalForces,
            SimDamping,SimRotation,SimMotion,ParaviewPressureRange,SimStateSampling,SimLiveViewer)
    end
    SimRotation === nothing || (Dimensions == 2 && BMode === NoMDBC && SimMetaData.Periodicity === nothing) ||
        throw(ArgumentError("SimRotation currently requires a nonperiodic 2D DBC case (NoMDBC)"))
    SimMotion === nothing || (Dimensions in (2,3) &&
        (BMode === NoMDBC || BMode === SimpleMDBC || BMode <: ClonedPressureBoundary)) ||
        throw(ArgumentError("SimMotion requires 2D/3D DBC, SimpleMDBC or a cloned-pressure boundary"))
    SimMotion === nothing || !(BMode === SimpleMDBC) ||
        validate_simple_mdbc_motion(SimMotion, BMode)
    validate_periodic_motion(SimMotion, SimMetaData.Periodicity)
    damping = prepare_damping(SimDamping, Val(Dimensions))
    SimMetaData.GPUTimestepDiagnosticsEvery >= 0 || throw(ArgumentError("GPUTimestepDiagnosticsEvery must be nonnegative"))
    SimulationLoggerConfiguration.start_runtime!(SimLogger, SimMetaData.TotalTime)
    initial_time = SimMetaData.TotalTime

    if SimMetaData.GPURadialInteractions
        if radial_interactions_supported(SimKernel, SimDensityDiffusion, SimViscosity)
            @warn "GPURadialInteractions uses symmetric reciprocal-density weighting for linear diffusion, changing the reference diffusion operator as well as rounding. Validate accuracy and convergence for this case."
        else
            @warn "GPURadialInteractions does not support this kernel/model combination; using reference interactions." kernel = typeof(SimKernel) diffusion = typeof(SimDensityDiffusion) viscosity = typeof(SimViscosity)
        end
    end
    if SimMetaData.GPUScalarSPSViscosity
        if scalar_sps_supported(SimKernel, SimViscosity)
            @warn "GPUScalarSPSViscosity uses experimental reassociated SPS stress arithmetic; validate accuracy and convergence for this case."
        else
            @warn "GPUScalarSPSViscosity requires a supported LaminarSPS configuration; scalar SPS is disabled and the supported viscosity path is retained." kernel = typeof(SimKernel) viscosity = typeof(SimViscosity)
        end
    end
    if SimMetaData.GPUPreloadInteractionTypes
        options = GPUKernels.interaction_options(SimKernel, SimDensityDiffusion, SimViscosity;
            radial = SimMetaData.GPURadialInteractions, preload_types = true)
        if !options.preload_types || SimMetaData.VariableResolution !== nothing
            @warn "GPUPreloadInteractionTypes requires reference LinearDensityDiffusion without variable resolution; using the selected diffusion path without type preloading."
        end
    end

    (; HourGlass) = SimMetaData

    SimMetaData.TimeSteppingMode = SimTimeStepping
    use_origin_shift = origin_shift_enabled(SimMetaData) &&
        (SimStateSampling === nothing || sample_floating)
    if SimTimeStepping isa DualSPHysicsSymplectic
        (BMode === NoMDBC && KMode === NoKernelOutput &&
            SimKernel.kernel isa WendlandC2 && SimViscosity isa Union{ArtificialViscosity,Laminar} &&
            SimDensityDiffusion isa AbstractFourtakasDiffusion && SimExternalForces === nothing &&
            !SimMetaData.GPUUseGraph && !SimMetaData.GPUFixedGrid && !SimMetaData.GPUCacheInteractionFields &&
            !SimMetaData.GPUBoundaryForces && SimMetaData.GPULanesPerParticle == 1 &&
            SimMetaData.GPUTimestepDiagnosticsEvery == 0 &&
            SimMetaData.GPUDoublePosition && all(g -> g.Type != Floating && g.Motion === nothing, SimGeometry)) ||
            throw(ArgumentError("DualSPHysicsSymplectic requires double-position DBC, Wendland C2, artificial or laminar viscosity, Fourtakas inner diffusion, a dynamic grid, direct steps and no external forces/floating bodies"))
    end
    if SimMetaData.GPUPeriodicCellCoordinates && !periodic_images_enabled(SimMetaData,SimKernel)
        (BMode === NoMDBC && SimMetaData.Periodicity !== nothing && position_float_type(SimMetaData) !== FloatType) ||
            throw(ArgumentError("GPUPeriodicCellCoordinates requires periodic DBC with mixed position precision"))
    end
    StoreLogOutput = LMode === StoreLog
    PositionType   = position_float_type(SimMetaData)
    HostPositionType = host_position_float_type(SimMetaData)
    paraview_pressure_range = ParaviewPressureRange === nothing ?
        OpenExternalPrograms.hydrostatic_pressure_range(SimParticles, SimConstants) :
        ParaviewPressureRange

    # Only the fields that end up in the output files are copied back from the
    # GPU at every output, plus any fields needed by the optional measurements.
    # Pressure is computed on the host from Density with EquationOfStateGamma7
    # when writing output frames or sampling pressure probes.
    output_vars = resolve_output_variables!(SimMetaData)
    function device_fields_for(vars)
        fields = Symbol[]
        for var in vars
            sym = Symbol(var)
            if sym === :Pressure
                if SimTimeStepping isa ISPHTimeStepping
                    push!(fields, :Pressure)
                else
                    push!(fields, :Density)
                end
            else
                push!(fields, sym)
            end
        end
        return unique!(fields)
    end
    measurement_raw = SimMeasurements === nothing || !has_measurements(SimMeasurements) ?
        Symbol[] : required_particle_fields(SimMeasurements)
    download_fields = Tuple(device_fields_for(vcat(Symbol.(output_vars), measurement_raw)))

    if BMode !== NoMDBC && BMode !== SalihBC
        if restart_floating !== nothing
            all(name -> hasproperty(checkpoint.particles, name), (:GhostPoints, :GhostNormals)) ||
                throw(ArgumentError("Floating-body restart with $BMode requires saved ghost points and normals."))
        elseif ParticleNormalsPath === nothing
            all(geom -> !is_pressure_boundary(geom.Type) ||
                (hasproperty(geom.Particles, :GhostPoints) &&
                 hasproperty(geom.Particles, :GhostNormals)), SimGeometry) ||
                throw(ArgumentError("$(BMode) requires ParticleNormalsPath or geometry ghost fields."))
        else
            # Directions use working precision; ghost positions use host position precision
            # so offset world coordinates are preserved before subtracting the origin on upload.
            points, ghosts, normals = LoadBoundaryNormals(
                Val(Dimensions), HostPositionType, ParticleNormalsPath)
            if all(geom -> isempty(geom.CSVFile), SimGeometry)
                # Generated particles can have a different order from the CSV normals.
                tolerance = Float64(SimConstants.dx) * 1e-3
                key(x) = ntuple(d -> round(Int, x[d] / tolerance), Dimensions)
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
    end

    if BMode <: ClonedPressureBoundary
        if any(==(Floating), SimParticles.Type)
            BMode in (UpdatedMDBC, UpdatedMDBCWithImpedance, UpdatedMDBCNoPenetration, FreeSlipMDBC, FreeSlipMDBCNoPenetration, SalihBC) ||
                throw(ArgumentError("Floating cloned-pressure boundaries require an UpdatedMDBC, FreeSlipMDBC, or SalihBC mode"))
            if BMode !== SalihBC
                SimRigidBodyDynamics === nothing && SimMetaData.Periodicity === nothing ||
                    throw(ArgumentError("Floating cloned-pressure boundaries currently require nonperiodic ordinary rigid bodies"))
                supports_constraints(c) = c === nothing || !c.active ||
                    (Dimensions == 2 && !c.hinge && c.translation_free == SVector(false, true) &&
                     !c.rotation_free[1] && iszero(c.velocity) && iszero(c.omega))
                all(g -> g.Type != Floating || g.Floating === nothing ||
                    supports_constraints(g.Floating.Constraints), SimGeometry) ||
                    throw(ArgumentError("Floating cloned-pressure boundaries support free bodies or planar heave-only locks"))
            end
        end
        if BMode !== SalihBC
            for i in eachindex(SimParticles.Type)
                is_pressure_boundary(SimParticles.Type[i]) || continue
                normal = SimParticles.GhostNormals[i]
                ghost = SimParticles.GhostPoints[i]
                all(isfinite, normal) && norm(normal) > zero(FloatType) && all(isfinite, ghost) && !iszero(ghost) ||
                    error("$(BMode) requires a finite nonzero normal and ghost point for every wall particle (particle $i).")
            end
        end
    end

    NumberOfPoints = length(SimParticles)::Int

    if SimMetaData.Periodicity !== nothing
        p = SimMetaData.Periodicity
        periodic_min_span(p) > 2SimKernel.H || throw(ArgumentError("Periodic interval must exceed twice the kernel support radius"))
        if p isa PeriodicBox && !periodic_images_enabled(SimMetaData, SimKernel) && !(SimTimeStepping isa ISPHTimeStepping)
            torus_search_enabled(SimMetaData, SimKernel) && all(==(Fluid), SimParticles.Type) && SimDensityObserver === nothing &&
                SimDivergenceCleaning === nothing ||
                throw(ArgumentError("PeriodicBox requires GPUPeriodicImages = true and NoMDBC. GPUPeriodicImages = false is " *
                    "available for all-fluid SymplecticTimeStepping cases with GPUDoublePosition = false and " *
                    "GPUBoundaryForces = false, without particle shifting, kernel output or divergence cleaning"))
        end
        for i in eachindex(SimParticles.Position)
            x = SimParticles.Position[i]
            if SimParticles.Type[i] == Fixed
                periodic_inside(x, p) || throw(ArgumentError("Fixed boundary particles must lie inside the periodic interval"))
                continue
            end
            SimParticles.Type[i] in (Floating, Frozen) && continue
            wrapped = wrap_periodic_position(x, p)
            SimParticles.Position[i] = wrapped
            if hasproperty(SimParticles, :GhostPoints) && !iszero(SimParticles.GhostPoints[i])
                SimParticles.GhostPoints[i] += wrapped - x
            end
        end
        for geom in SimGeometry
            geom.Type == Floating || continue
            positions = SimParticles.Position[(SimParticles.Type .== Floating) .& (SimParticles.GroupMarker .== geom.GroupMarker)]
            center = sum(positions) / length(positions)
            periodic_inside(center, p) || throw(ArgumentError("Initial floating body centers must lie inside the periodic interval"))
            radius = maximum(x -> norm(x - center), positions)
            2(radius + SimKernel.H) < periodic_min_span(p) ||
                throw(ArgumentError("Floating body diameter plus twice the support radius must be smaller than the periodic interval"))
        end
    end

    # Device side data
    @timeit HourGlass "00a Upload To GPU" begin
        gpu_origin = use_origin_shift ? compute_position_origin(SimParticles.Position) : zero(SVector{Dimensions, Float64})
        symmetric_pre = SimMetaData.GPUSymmetricInteractions && !SimMetaData.GPUTensileInstabilityControl && SimMetaData.GPURadialInteractions &&
            radial_interactions_supported(SimKernel, SimDensityDiffusion, SimViscosity) &&
            symmetric_interactions_supported(SimKernel, SimDensityDiffusion, SimViscosity) &&
            FloatType === Float32 && PositionType === Float32 && Dimensions in (2, 3) &&
            SMode === NoShifting && KMode === NoKernelOutput && (BMode === NoMDBC || BMode === SimpleMDBC) &&
            SimMetaData.Periodicity === nothing && SimMetaData.VariableResolution === nothing &&
            !(SimTimeStepping isa DualSPHysicsSymplectic) &&
            !(SimTimeStepping isa ISPHTimeStepping) &&
            !SimMetaData.GPUSparseGrid &&
            SimExternalForces === nothing && SimRotation === nothing && SimMotion === nothing &&
            SimOpenBoundaries === nothing && SimDivergenceCleaning === nothing &&
            SimConservativePressure === nothing &&
            SimDensityObserver === nothing && SimRigidBodyDynamics === nothing &&
            !any(g -> g.Type == Floating, SimGeometry)
        partitioned = SimMetaData.GPUPartitionedCellList && SimMetaData.VariableResolution === nothing &&
            !(SimTimeStepping isa DualSPHysicsSymplectic) &&
            !(Dimensions == 2 && symmetric_pre) &&
            !(Dimensions == 2 && BMode === NoMDBC && SimMetaData.GPUBoundaryForces && !(SimTimeStepping isa ISPHTimeStepping)) &&
            SimDensityObserver === nothing &&
            (SimRigidBodyDynamics === nothing || any(==(Fluid), SimParticles.Type))
        n_fluid_initial = partitioned ? count(==(Fluid), SimParticles.Type) : NumberOfPoints
        partitioned_salih = BMode === SalihBC && partitioned && !SimMetaData.GPUFixedGrid &&
            SimOpenBoundaries === nothing && SimMetaData.GPUCompactBuffers
        gpu    = upload_particles(SimParticles, SimMetaData; origin = gpu_origin, partitioned_salih)
        red    = SimTimeStepping isa ISPHTimeStepping ? nothing : ReductionWorkspace{SVector{3, FloatType}}(NumberOfPoints)
        divergence_cleaning = CleaningWorkspace(SimDivergenceCleaning,NumberOfPoints,FloatType)
        diagnostics = if SimMetaData.GPUTimestepDiagnosticsEvery == 0
            nothing
        elseif SimTimeStepping isa ISPHTimeStepping
            GPUPPE.ISPHTimestepDiagnostics{FloatType, eltype(gpu.ID)}(NumberOfPoints)
        else
            GPUKernels.TimestepDiagnostics{FloatType, eltype(gpu.ID)}(NumberOfPoints)
        end
        device_periodicity = if SimMetaData.Periodicity === nothing || iszero(gpu.origin)
            SimMetaData.Periodicity
        else
            shift_periodic_origin(SimMetaData.Periodicity, gpu.origin)
        end
        sparse = SimMetaData.GPUSparseGrid && Dimensions == 3 && SimMetaData.VariableResolution === nothing &&
            !(SimTimeStepping isa DualSPHysicsSymplectic) && !(SimTimeStepping isa ISPHTimeStepping) && SimMetaData.Periodicity === nothing &&
            SimRigidBodyDynamics === nothing && SimOpenBoundaries === nothing && SimDensityObserver === nothing
        cl     = CellListWorkspace{Dimensions, PositionType}(NumberOfPoints;
                     reach = SimMetaData.GPUCellSubdivision, x_reach = SimMetaData.GPUXCellSubdivision,
                     max_cells = SimMetaData.GPUMaxCells,
                     fixed_grid = SimMetaData.GPUFixedGrid, expansion = SimMetaData.GPUGridExpansion,
                     periodicity = device_periodicity,
                     deterministic = SimMetaData.GPUDeterministicSort,
                     partitioned, sparse,
                     multi_cells = cell_id_multi_cells_alias(gpu.CellID))
        if partitioned
            cl.n_fluid = n_fluid_initial
        end
        external_forces = prepare_external_forces(SimExternalForces, SimParticles, Val(Dimensions), FloatType; origin = gpu.origin)
        device_damping = shift_damping(damping, gpu.origin)
        motion = MotionArrays(SimGeometry, SimParticles)
        rotation = combine_motions(SimRotation, SimMotion, SimGeometry, SimParticles; origin = gpu.origin)
        if rotation !== nothing && !(SimTimeStepping isa DualSPHysicsSymplectic)
            launch_rotation!(rotation, gpu.Position, gpu.Velocity, gpu.Type, gpu.GroupMarker, gpu.ID,
                HostStep(zero(FloatType), SimMetaData.TotalTime))
            _download_unshifted!(SimParticles.Position, gpu.Position, gpu.origin)
            copyto!(SimParticles.Velocity, gpu.Velocity)
        end
        floating = (has_floating_geom || SimRigidBodyDynamics !== nothing) ?
            FloatingArrays(SimGeometry, SimParticles, SimConstants; position_type = PositionType,
                           time = SimMetaData.TotalTime, origin = gpu.origin, restarting = restart_floating !== nothing) : nothing
        open_boundary = prepare_open_boundary(SimOpenBoundaries,SimParticles,SimConstants,SimKernel,SimMetaData; origin = gpu.origin)
        if SimRigidBodyDynamics !== nothing
            floating = attach_rigid_dynamics(floating, SimRigidBodyDynamics, SimParticles, SimKernel; gravity = SimConstants.g)
            initialize_rigid_velocities!(floating, SimMetaData.TotalTime)
        end
        has_floating = floating !== nothing && floating.active
        if restart_floating !== nothing
            restore_floating_state!(floating, restart_floating)
        elseif floating !== nothing && (floating.constrained || floating.initial_velocity)
            initialize_floating_velocities!(floating, gpu)
            copyto!(SimParticles.Velocity, gpu.Velocity)
        end
        symmetric_interactions = symmetric_interactions_enabled(SimMetaData, SimKernel, SimDensityDiffusion, SimViscosity;
            floating, external_forces, rotation, open_boundary, divergence_cleaning, conservative_pressure = SimConservativePressure, density_observer = SimDensityObserver)
        fc_lanes = SimMetaData.GPULanesPerParticle <= 0 ? choose_lanes(NumberOfPoints, Val(Dimensions)) : SimMetaData.GPULanesPerParticle
        fuse_predictor = predictor_fusion_enabled(SimMetaData;
            motion, floating, external_forces, rotation, open_boundary, divergence_cleaning, conservative_pressure = SimConservativePressure,
            viscosity = SimViscosity,
            symmetric_interactions, lanes = fc_lanes, kernel = SimKernel)
        fuse_corrector = corrector_fusion_enabled(SimMetaData;
            motion, floating, external_forces, rotation, open_boundary, damping = device_damping,
            divergence_cleaning, conservative_pressure = SimConservativePressure, viscosity = SimViscosity, density_observer = SimDensityObserver, diagnostics,
            symmetric_interactions, lanes = fc_lanes, kernel = SimKernel)
        pack_vel_rho = gpu.VelRho isa CuVector{VelRho{Dimensions, FloatType}}
        pack_vel_rho_p = has_canonical_vel_rho_p(gpu)
        pack_position = has_canonical_pos4(gpu)
        fc_blocks = if fuse_corrector
            cld(NumberOfPoints * fc_lanes, SimMetaData.GPUInteractionThreads) + (cl.partitioned ? 1 : 0)
        else
            0
        end
        sup = GPUSupportArrays{Dimensions, FloatType}(gpu, SimMetaData; kernel=SimKernel, fuse_predictor,
            fuse_corrector, fused_corrector_blocks = fc_blocks,
            symmetric_interactions, pack_vel_rho, pack_vel_rho_p, pack_position, partitioned_images = cl.partitioned,
            antuono_diffusion = SimDensityDiffusion isa AntuonoDensityDiffusion,
            periodic_pmass = _cp_uses_var_mass(SimConservativePressure),
            partitioned_salih,
            omit_salih_velocity = SimMetaData.GPUCompactBuffers && BMode === SalihBC,
            fluid_wall_normals = SimViscosity isa Union{Laminar, LaminarSPS} && (!(SimTimeStepping isa ISPHTimeStepping) || BMode <: ClonedPressureBoundary),
            n_fluid = n_fluid_initial)
        conservative_pressure = if SimConservativePressure === nothing
            nothing
        else
            nu0_cp = hasproperty(SimViscosity, :ν₀) ? Float64(SimViscosity.ν₀) : 0.0
            cp_has_visc = SimConservativePressure.conservative_viscosity > zero(SimConservativePressure.conservative_viscosity) && nu0_cp > 0.0
            cp_fluid_only = partitioned && open_boundary === nothing && sup.PeriodicImages === nothing
            n_cp = cp_fluid_only ? n_fluid_initial : NumberOfPoints
            cp_fused_setup = open_boundary === nothing &&
                !SimConservativePressure.apply_to_density &&
                !SimConservativePressure.coarse_grid &&
                !SimConservativePressure.mixed_precision &&
                !cp_has_visc &&
                !(SimTimeStepping isa DualSPHysicsSymplectic)
            cp_can_fuse_apply = cp_fluid_only &&
                !SimConservativePressure.apply_to_density &&
                !cp_has_visc &&
                sup.FreeSurfaceMasks === nothing &&
                !(SimTimeStepping isa DualSPHysicsSymplectic)
            cp_r_scratch = (SimMetaData.GPUCompactBuffers && cp_can_fuse_apply && isempty(gpu.scratch.Acceleration)) ?
                (gpu.AccRate !== nothing ? gpu.AccRate : gpu.Acceleration) : nothing
            cp_reorder_scratch = (SimMetaData.GPUCompactBuffers && open_boundary === nothing && !(SimTimeStepping isa DualSPHysicsSymplectic)) ?
                cl.ReorderScratch : nothing
            ConservativePressureState(SimConservativePressure, Val(Dimensions), FloatType, n_cp;
                n_tau = NumberOfPoints, n_total = NumberOfPoints,
                prefer_fused = cp_fused_setup,
                r_scratch = cp_r_scratch, reorder_scratch = cp_reorder_scratch)
        end
        if conservative_pressure !== nothing && !isempty(conservative_pressure.ws.pmass)
            fill!(conservative_pressure.ws.pmass, FloatType(SimConstants.m₀))
            fill!(conservative_pressure.ws.pmass_half, FloatType(SimConstants.m₀))
            conservative_pressure.ws.pmass_ready = true
        end
        launch_refresh_vel_rho_p!(gpu.VelRho, SimConstants)
        if sup.dual_state !== nothing && sup.dual_state.images !== nothing &&
            all(isfinite,SimTimeStepping.domain_min) && all(isfinite,SimTimeStepping.domain_max)
            initialize_periodic_images!(sup.dual_state.images,SimMetaData.Periodicity,SimTimeStepping,SimKernel)
        end
        # Device resident loop state. The displacement bound starts above `h`
        # so that the cell list is built before the first step.
        state = StepState{FloatType}(; time = SimMetaData.TotalTime, iteration = SimMetaData.Iteration,
            dx = one(FloatType) + SimKernel.h)
        state.configuration = effective_configuration(SimMetaData, SimKernel, SimDensityDiffusion, SimViscosity;
            particle_count = NumberOfPoints)
        state.configuration = rigid_configuration(state.configuration, floating)
        state.configuration = cleaning_configuration(state.configuration,divergence_cleaning)
        effective_vel_rho = (gpu.VelRho isa CuVector{VelRho{Dimensions, FloatType}}) &&
            (sup.PeriodicImages === nothing || sup.PeriodicImages.sorted.VelRho !== nothing)
        effective_vel_rho_p = has_canonical_vel_rho_p(gpu)
        effective_pos4 = has_canonical_pos4(gpu) &&
            (sup.PeriodicImages === nothing || sup.PeriodicImages.sorted.Pos4 !== nothing)
        effective_sph_clip = state.configuration.effective.spherical_row_clip &&
            (cl.periodicity === nothing || sup.PeriodicImages !== nothing) &&
            SimDensityObserver === nothing
        effective_net_disp_rebuild = state.configuration.effective.net_displacement_rebuild &&
            SimDensityObserver === nothing
        state.configuration = merge(state.configuration,
            (; effective = merge(state.configuration.effective,
                (; origin_shift = use_origin_shift,
                   pair_coordinates = resolve_pair_coordinates(state.configuration.effective.pair_coordinates, use_origin_shift),
                   interaction_kernel = symmetric_interactions ? :symmetric_interaction_kernel! : state.configuration.effective.interaction_kernel,
                   symmetric_interactions,
                   fuse_predictor, fuse_corrector, partitioned_cell_list = cl.partitioned,
                   pack_vel_rho = effective_vel_rho, pack_vel_rho_p = effective_vel_rho_p, pack_position = effective_pos4, spherical_row_clip = effective_sph_clip,
                   net_displacement_rebuild = effective_net_disp_rebuild,
                   sparse_grid = is_sparse(cl),
                   rebuild_skin = (effective_sph_clip || effective_net_disp_rebuild) ? state.configuration.effective.rebuild_skin : 0.0))))
        stationary_walls = !motion.active && rotation === nothing && !has_floating &&
            all(i -> SimParticles.Type[i] == Fluid || (SimParticles.Type[i] == Fixed && iszero(SimParticles.Velocity[i])),
                eachindex(SimParticles.Type))
        # Split hybrid GhostQueryCache: compact boundary slots keep permanent
        # slot numbers across rebuilds, so Fixed ghosts use the lean 68-reg cached
        # kernel while Moving/Floating ghosts run in a tiny separate dynamic pass.
        ghost_cache = if BMode !== NoMDBC && BMode !== SalihBC &&
                SimMetaData.Periodicity === nothing &&
                open_boundary === nothing && !isempty(gpu.GhostIndex) &&
                !(SimTimeStepping isa DualSPHysicsSymplectic) &&
                (2 * SimMetaData.GPUCellSubdivision + 1)^(Dimensions - 1) <= 31
            if stationary_walls
                GPUKernels.GhostQueryCache{Dimensions, FloatType}(length(gpu.GhostIndex); pos_cells = uses_pos_cells(sup))
            elseif gpu.BoundarySlot !== nothing
                ghost_owners_host = Int32.(Array(gpu.GhostIndex))
                pt_host = SimParticles.Type
                n_fixed_g = 0
                dyn_owners = Int32[]
                for (slot_g, pid) in enumerate(ghost_owners_host)
                    if pt_host[pid] == Fixed
                        n_fixed_g += 1
                    else
                        push!(dyn_owners, Int32(slot_g))
                    end
                end
                n_fixed_g > 0 ? GPUKernels.GhostQueryCache{Dimensions, FloatType}(length(gpu.GhostIndex);
                    pos_cells = uses_pos_cells(sup), dynamic_owners = isempty(dyn_owners) ? nothing : dyn_owners) : nothing
            else
                nothing
            end
        else
            nothing
        end
        CUDA.synchronize()
    end

    pair_signal = simulation_pair_signal(sup.PairSignal, NumberOfPoints, state.configuration.effective, red === nothing ? 0 : red.nblocks;
        dynamic_partition = open_boundary !== nothing)
    occ_ws = SimMetaData.ExportGridCells ? OccupiedCellsWorkspace(NumberOfPoints) : nothing
    gpu_buffers = (; particles = gpu, support = sup, cells = cl,
        auxiliary = (motion, rotation, external_forces, floating, open_boundary, divergence_cleaning, conservative_pressure, red === nothing ? nothing : red.partial, state.raw_dev, state.blocks_done, diagnostics, pair_signal, ghost_cache, occ_ws))

    initial_floating = has_floating ? floating_state(floating) : nothing
    floating_markers = [geom.GroupMarker for geom in SimGeometry if geom.Type == Floating]
    sim_metadata_json = build_simulation_metadata_json(
        SimGeometry, SimMetaData, SimConstants, SimKernel, SimParticles,
        SimViscosity, SimDensityDiffusion, SimTimeStepping;
        configuration = state.configuration,
        gpu_buffers = gpu_buffers,
        damping = damping,
        paraview_pressure_range = paraview_pressure_range,
        initial_floating = initial_floating,
        floating_markers = floating_markers,
        output_vars = Vector{String}(SimMetaData.OutputVariables),
    )
    output = SetupVTKOutput(
        SimMetaData, SimParticles, SimKernel, Dimensions;
        measurements = SimMeasurements, fluid_type = Fluid,
        constants = SimConstants,
        damping,
        floating_state = initial_floating, floating_markers,
        on_measurement_sample = SimLiveViewer === nothing ? nothing :
            (t, mw) -> publish_measurement_sample!(SimLiveViewer, t, mw),
        simulation_metadata = sim_metadata_json,
    )

    # Motion of the floating bodies at every output time, one row per body.
    floating_log = nothing
    if has_floating
        floating_log = open(joinpath(SimMetaData.SaveLocation, SimMetaData.SimulationName * "_Floating.csv"), "w")
        if Dimensions == 2
            header = "Time,Body,GroupMarker,Center:0,Center:1,Velocity:0,Velocity:1,Angle,Omega,Force:0,Force:1,Torque"
            if SimRigidBodyDynamics !== nothing
                header *= ",ConstraintForce:0,ConstraintForce:1,ConstraintTorque,GravityForce:0,GravityForce:1,TotalForce:0,TotalForce:1"
            end
            println(floating_log,header)
        else
            header = "Time,Body,GroupMarker,Center:0,Center:1,Center:2," *
                                "Velocity:0,Velocity:1,Velocity:2,Orientation:0,Orientation:1," *
                                "Orientation:2,Orientation:3,Omega:0,Omega:1,Omega:2,Force:0,Force:1,Force:2,Torque:0,Torque:1,Torque:2"
            if SimRigidBodyDynamics !== nothing
                header *= ",ConstraintForce:0,ConstraintForce:1,ConstraintForce:2,ConstraintTorque:0,ConstraintTorque:1,ConstraintTorque:2," *
                    "GravityForce:0,GravityForce:1,GravityForce:2,TotalForce:0,TotalForce:1,TotalForce:2"
            end
            println(floating_log, header)
        end
    end
    os = _RunOutputState()
    os.Dimensions = Dimensions
    os.SimMetaData = SimMetaData
    os.SimConstants = SimConstants
    os.SimParticles = SimParticles
    os.SimKernel = SimKernel
    os.SimLogger = SimLogger
    os.HourGlass = HourGlass
    os.StoreLogOutput = StoreLogOutput
    os.NumberOfPoints = NumberOfPoints
    os.initial_steps = 0
    os.damping = damping
    os.paraview_pressure_range = paraview_pressure_range
    os.gpu = gpu
    os.cl = cl
    os.state = state
    os.floating = floating
    os.floating_markers = floating_markers
    os.floating_log = floating_log
    os.has_floating = has_floating
    os.sample_floating = sample_floating
    os.output = output
    os.gpu_buffers = gpu_buffers
    os.output_memory = nothing
    os.staging = nothing
    os.free = nothing
    os.jobs = nothing
    os.host_frames = nothing
    os.ready = nothing
    os.writer = nothing
    os.collector = nothing
    os.pipeline = nothing
    os.measurement_fields = nothing
    os.direct_writer_slabs = false
    os.reuse_output_order = false
    os.occ_ws = occ_ws
    os.export_scale = nothing
    os.current_grid_due = false
    os.write_time = 0.0
    os.output_frames = 1
    os.grid_cells_scratch = CartesianIndex{Dimensions}[]
    os.grid_cells_seen = Set{CartesianIndex{Dimensions}}()
    os.output_workers_stopped = false
    os.output_streams_closed = false
    os.output_finalized = false
    os.live_viewer = SimLiveViewer
    isph_state = if SimTimeStepping isa ISPHTimeStepping
        allocate_isph_state(gpu, SimViscosity;
            initial_pressure = hasproperty(SimParticles, :Pressure) ? SimParticles.Pressure : nothing,
            shifting = SimTimeStepping.shifting_strength > 0.0 && SimTimeStepping.max_shift_fraction > 0.0)
    else
        nothing
    end
    os.isph_state = isph_state
    has_floating && _run_log_floating!(os, SimMetaData.TotalTime, initial_floating)

    # When LiveViewer is active, ensure Velocity, Density, Type, and GroupMarker
    # (plus Pressure for ISPH) are included in device-to-host staging downloads
    # without altering the OutputVariables written to VTKHDF. Zero-viewer runs
    # keep download_fields untouched.
    if SimLiveViewer !== nothing
        want_live = any(==(Moving), SimParticles.Type) ?
            (:Velocity, :Density, :Type, :GroupMarker, :Acceleration) :
            (:Velocity, :Density, :Type, :GroupMarker)
        live_extras = Symbol[f for f in want_live
                             if hasproperty(gpu, f) && !isempty(getproperty(gpu, f))]
        if isph_state !== nothing
            push!(live_extras, :Pressure)
            push!(live_extras, :FreeSurface)
        end
        download_fields = Tuple(unique(vcat(collect(download_fields), live_extras)))
    end

    # Two pinned download buffers feed a collector, which copies completed
    # frames into a reusable, memory-budgeted host queue. The disk writer owns
    # SimParticles and consumes queued frames in order. Staging buffers return
    # before any HDF5 work; backpressure occurs only when the host queue fills.
    staging = OutputDownload{Dimensions}[OutputDownload(gpu, download_fields; cells = false,
                                         gpu_grid = SimMetaData.ExportGridCells, floating,
                                         extra_pressure = isph_state === nothing ? nothing : isph_state.pressure,
                                         extra_free_surface = isph_state === nothing ? nothing : isph_state.ppe.free_surface)
                                         for _ in 1:(SimMetaData.GPUAsyncOutput ? OUTPUT_STAGING_FRAMES : 1)]
    prototype = first(staging)
    measurement_fields = isempty(measurement_raw) ?
        nothing : Tuple(unique(vcat(:Position, device_fields_for(measurement_raw))))
    direct_writer_slabs = SimMetaData.GPUAsyncOutput && output.frame_writer !== nothing
    has_ghost_measurements = measurement_fields !== nothing &&
        any(f -> f in (:GhostPoints, :GhostNormals), measurement_fields)
    pooled_fields = if direct_writer_slabs
        needed = Symbol[]
        measurement_fields === nothing || append!(needed, measurement_fields)
        unique!(needed)
    else
        copy(prototype.fields)
    end
    _buffer_bytes(buf) = buf isa Vector ? sizeof(buf) : 0
    pinned_frame_bytes = sum(_buffer_bytes, prototype.buffers; init = 0) +
        (prototype.vel_rho === nothing ? 0 : sizeof(prototype.vel_rho)) + sizeof(prototype.cid) +
        sizeof(prototype.grid_linear) + sizeof(prototype.grid_header) +
        (prototype.ghost_index === nothing ? 0 : sizeof(prototype.ghost_index)) +
        (prototype.floating === nothing ? 0 : sum(sizeof, prototype.floating))
    need_pooled_vr = prototype.vel_rho !== nothing && any(f -> f in (:Velocity, :Density), pooled_fields)
    pooled_frame_bytes = sum(_buffer_bytes(buf) for (f, buf) in zip(prototype.fields, prototype.buffers) if f in pooled_fields; init = 0) +
        (need_pooled_vr ? sizeof(prototype.vel_rho) : 0) + sizeof(prototype.cid) +
        sizeof(prototype.grid_linear) + sizeof(prototype.grid_header) +
        ((!direct_writer_slabs || has_ghost_measurements) && prototype.ghost_index !== nothing ? sizeof(prototype.ghost_index) : 0) +
        (prototype.floating === nothing ? 0 : sum(sizeof, prototype.floating))
    queue_frames = if !SimMetaData.GPUAsyncOutput
        0
    elseif direct_writer_slabs
        1
    else
        max(1, div(SimMetaData.GPUOutputQueueBytes, max(pooled_frame_bytes, 1)))
    end
    output_memory = (;
        pinned_bytes = length(staging) * pinned_frame_bytes,
        queue_bytes = queue_frames * pooled_frame_bytes,
        queue_frames = queue_frames,
        writer_bytes = output.writer_buffer_bytes,
    )

    os.output_memory = output_memory
    os.staging = staging
    os.measurement_fields = measurement_fields
    os.direct_writer_slabs = direct_writer_slabs

    if StoreLogOutput
        log_effective_configuration(SimLogger, state.configuration; phase = "startup, resolved before launches")
        InitializeLogger(SimLogger, SimConstants, SimMetaData, SimKernel, SimViscosity,
            SimDensityDiffusion, SimGeometry, SimParticles; gpu_buffers, output_memory)
        LogStep(SimLogger, SimMetaData, HourGlass)
        SimMetaData.StepsTakenForLastOutput = SimMetaData.Iteration
    end

    initial_steps = SimMetaData.Iteration
    os.initial_steps = initial_steps

    if SimLiveViewer !== nothing
        begin_simulation!(SimLiveViewer, SimGeometry, SimMetaData, SimConstants, SimKernel,
            SimParticles, SimViscosity, SimDensityDiffusion, SimTimeStepping;
            configuration = state.configuration, gpu_buffers, output_memory,
            damping, paraview_pressure_range, initial_floating, floating_markers,
            output_vars = output.variable_names,
            measurement_writer = output.measurement_writer)
    end

    # Save initial state, use 1 else this cannot be used to index fid vector
    output_offset = _initial_output_offset(SimMetaData.OutputTimes, Float64(initial_time))
    SimMetaData.OutputIterationCounter = 1 + output_offset
    frame_counter = 1
    output.save_particles(frame_counter; body_state = initial_floating)
    output.save_grid(frame_counter, CartesianIndex{Dimensions}[], SimParticles)

    free    = Channel{OutputDownload{Dimensions}}(length(staging))
    jobs    = Channel{OutputFrameJob{Dimensions}}(length(staging))
    foreach(dl -> put!(free, dl), staging)
    # These modes can change particle types or expose device arrays between rebuilds.
    reuse_output_order = !cl.fixed_grid && open_boundary === nothing &&
        !(SimTimeStepping isa DualSPHysicsSymplectic) && SimStateSampling === nothing && SimDensityObserver === nothing
    export_scale = typeof(SimKernel.H⁻¹)(SimMetaData.GPUCellSubdivision) * SimKernel.H⁻¹
    grid_schedule = GridExportSchedule(SimMetaData.GridOutputTimes, Float64(initial_time), Float64(SimMetaData.SimulationTime))
    os.free = free
    os.jobs = jobs
    os.reuse_output_order = reuse_output_order
    os.export_scale = export_scale
    os.current_grid_due = false
    pipeline = if SimMetaData.GPUAsyncOutput && !SimMetaData.GPUSyncTimers && !SimMetaData.GPUClipTimeStepToOutput &&
            SimStateSampling === nothing && SimOutputClipTimes === nothing && diagnostics === nothing &&
            SimDensityObserver === nothing && !(SimTimeStepping isa DualSPHysicsSymplectic) &&
            !(SimTimeStepping isa ISPHTimeStepping) &&
            open_boundary === nothing && !has_floating && cl.periodicity === nothing &&
            sup.PeriodicImages === nothing
        OutputPipeline(state, _OutputAcquireFn(os), _OutputEnqueueFn(os), _OutputReleaseFn(os))
    else
        nothing
    end
    os.pipeline = pipeline
    if SimMetaData.GPUAsyncOutput
        host_frames = OutputFramePool(prototype, queue_frames;
            fields = direct_writer_slabs ? pooled_fields : nothing)
        ready = Channel{OutputFrameJob{Dimensions}}(queue_frames)
        os.host_frames = host_frames
        os.ready = ready
        writer = spawn_writer(_OutputWriterFn(os))
        os.writer = writer
        bind(host_frames.free, writer)
        bind(ready, writer)
        collector = spawn_collector(_OutputCollectorFn(os))
        os.collector = collector
        bind(free, collector)
        bind(jobs, collector)
    end

    exit_finalizer = Ref{Union{Nothing, Function}}(nothing)
    exit_fn = _ExitFinalizerFn(os, exit_finalizer)
    exit_finalizer[] = () -> exit_fn()
    atexit() do
        finalizer = exit_finalizer[]
        finalizer === nothing || finalizer()
    end
    Base.exit_on_sigint(false)

    run_status = "finished"
    wall_dispatch = cl.partitioned && !SimMetaData.GPUSyncTimers ?
        (; stream = CuStream(; flags = CUDA.STREAM_NON_BLOCKING),
           fork = CuEvent(CUDA.EVENT_DISABLE_TIMING),
           join = CuEvent(CUDA.EVENT_DISABLE_TIMING)) : nothing
    active_l2_policy, saved_l2_limit = activate_l2_set_aside!(SimL2Policy)

    final_floating = nothing
    rk4_state = if SimTimeStepping isa RK4TimeStepping
        allocate_rk4_state(gpu, sup, divergence_cleaning, floating; fuse_stages = fuse_predictor)
    else
        nothing
    end
    state.reuse_loop_context = SimStateSampling === nothing && SimDensityObserver === nothing &&
        cl.periodicity === nothing && sup.PeriodicImages === nothing &&
        !(SimTimeStepping isa DualSPHysicsSymplectic) && !(SimTimeStepping isa ISPHTimeStepping)
    state.cached_loop_state = nothing
    try
        diagnostic_path = joinpath(SimMetaData.SaveLocation, SimMetaData.SimulationName * "_Timestep.csv")
        if diagnostics !== nothing
            open(diagnostic_path, "w") do io
                if diagnostics isa GPUPPE.ISPHTimestepDiagnostics
                    GPUPPE.write_isph_timestep_diagnostic_header!(io)
                else
                    println(io, "OutputTime,Iteration,Time,TimeStep,Criterion,ParticleID,ForceTimeStep,AcousticViscousTimeStep")
                end
            end
        end
        sample_times = SimStateSampling === nothing ? () : SimStateSampling.times
        sample_index = 1
        if SimStateSampling !== nothing && !sample_floating
            SimStateSampling.sample(SimMetaData.TotalTime, SimParticles)
        end
        while true
            if (builder_cancel !== nothing && builder_cancel[]) ||
               (SimLiveViewer !== nothing && !wait_for_live_step!(SimLiveViewer))
                run_status = "cancelled"
                break
            end
            frame_deadline = next_output_time(SimMetaData)
            sample_deadline = sample_index <= length(sample_times) ? sample_times[sample_index] : Inf
            os.current_grid_due = SimMetaData.ExportGridCells && grid_export_due(grid_schedule, Float64(frame_deadline))
            if pipeline !== nothing
                # The interval after this one, if the run continues past this frame.
                pipeline.deadline = frame_deadline < SimMetaData.SimulationTime ?
                    Float64(output_deadline(SimMetaData, SimMetaData.OutputIterationCounter + 1)) : NaN
            end
            @timeit HourGlass "00 SimulationLoop" SimulationLoop(SimDensityDiffusion, SimViscosity, SimKernel, SimMetaData,
                                                                 SimConstants, gpu, cl, sup, red, motion, state;
                                                                 floating = floating, external_forces, damping = device_damping, divergence_cleaning, conservative_pressure, rotation, open_boundary, logger = SimLogger, diagnostics,
                                                                 density_observer = SimDensityObserver, output_clip_times = SimOutputClipTimes,
                                                                 sample_deadline, clip_to_sample = sample_floating, pair_signal, pipeline, stationary_walls, ghost_cache, wall_dispatch,
                                                                 l2_policy = active_l2_policy, rk4_state, isph_state)
            accepted_time = SimMetaData.TotalTime
            if sample_index <= length(sample_times) && accepted_time >= sample_deadline
                if sample_floating
                    has_floating && _run_log_floating!(os, accepted_time, floating_state(floating))
                else
                    SimStateSampling.sample(accepted_time, gpu)
                end
                while sample_index <= length(sample_times) && sample_times[sample_index] <= accepted_time
                    sample_index += 1
                end
            end
            if sample_deadline < frame_deadline
                frame_reached = (SimTimeStepping isa DualSPHysicsSymplectic || SimTimeStepping isa ISPHTimeStepping) ? accepted_time >= frame_deadline :
                    GPUStepState.output_time_reached(accepted_time, frame_deadline, SimMetaData.GPUClipTimeStepToOutput)
                frame_reached || continue
            end

            # Publish progress immediately, independently of the queued disk writes.
            if StoreLogOutput
                if isph_state !== nothing
                    LogStep(SimLogger, SimMetaData, HourGlass;
                        pcg = GPUPPE.consume_pcg_interval_telemetry!(isph_state.ppe))
                else
                    LogStep(SimLogger, SimMetaData, HourGlass)
                end
                SimMetaData.StepsTakenForLastOutput = SimMetaData.Iteration
            end

            SimMetaData.OutputIterationCounter += 1
            frame_counter += 1
            counter = frame_counter
            t_out   = SimMetaData.TotalTime
            grid    = cl.grid
            if diagnostics !== nothing && (counter - 1) % SimMetaData.GPUTimestepDiagnosticsEvery == 0
                open(diagnostic_path, "a") do io
                    if diagnostics isa GPUPPE.ISPHTimestepDiagnostics
                        GPUPPE.write_isph_timestep_diagnostic!(io, diagnostics, t_out)
                    else
                        GPUKernels.write_timestep_diagnostic!(io, diagnostics, t_out)
                    end
                end
            end

            @timeit HourGlass "13 Output Frame" begin
                grid_due_now = SimMetaData.ExportGridCells && grid_export_due(grid_schedule, Float64(t_out))
                dl = if pipeline !== nothing && pipeline.download !== nothing
                    # Already copied behind the batch that reached this frame.
                    queued = pipeline.download
                    pipeline.download = nothing
                    pipeline.frames += 1
                    if grid_due_now && !queued.grid_due
                        queued.grid_due = true
                        queued.grid_gpu_used = false
                    elseif !grid_due_now && queued.grid_due
                        queued.grid_due = false
                        queued.grid_gpu_used = false
                    end
                    queued
                else
                    staged = @timeit HourGlass "13a Wait For Staging Buffers" take!(free)
                    os.current_grid_due = grid_due_now
                    _run_enqueue_frame!(os, staged)
                end
                grid_due_now && advance_grid_export!(grid_schedule, Float64(t_out))
                job = OutputFrameJob{Dimensions}(dl, counter, Float64(t_out), grid,
                    Float64(SimMetaData.CurrentTimeStep),
                    SimulationLoggerConfiguration.elapsed_wall_time(SimLogger),
                    Int(SimMetaData.Iteration))
                if SimMetaData.GPUAsyncOutput
                    put!(jobs, job)
                else
                    @timeit HourGlass "13b Write Frame" _run_write_frame!(os, job)
                end
            end

            if GPUStepState.output_time_reached(SimMetaData.TotalTime, SimMetaData.SimulationTime, SimMetaData.GPUClipTimeStepToOutput)
                break
            end
        end
    catch e
        if e isa InterruptException
            @warn "Simulation interrupted; closing VTKHDF output, finalizing the log, " *
                  "and opening ParaView for the data written so far."
            run_status = "interrupted"
        else
            run_status = "failed"
            rethrow()
        end
    finally
        try
            if run_status != "failed"
                _run_close_output_streams!(os)
                if run_status == "interrupted"
                    # Work queued before the interrupt may have committed more steps.
                    readback!(state)
                    sync_meta_data!(SimMetaData, state)
                end
                # Drain writers before refreshing all allocated host particle fields.
                @timeit HourGlass "13d Final Download From GPU" begin
                    download_particles!(SimParticles, gpu, host_cell_grid(cl);
                        cells = hasproperty(SimParticles, :Cells) && cl.nrebuilds > 0)
                    if isph_state !== nothing && hasproperty(SimParticles, :Pressure)
                        _download!(SimParticles.Pressure, isph_state.pressure)
                    end
                    final_floating = has_floating ? merge(floating_state(floating), (; group_markers = floating_markers)) : nothing
                end
            end
        catch
            run_status = "failed"
            rethrow()
        finally
            state.reuse_loop_context = false
            state.cached_loop_state = nothing
            restore_l2_set_aside!(saved_l2_limit)
            _run_finalize_output!(os, run_status, exit_finalizer)
        end
    end

    periodic_images = sup.PeriodicImages
    periodic_source_count = periodic_images === nothing ? 0 : Int(only(Array(periodic_images.count)))
    periodic_source_rebuilds = periodic_images === nothing ? 0 : Int(only(Array(periodic_images.builds)))
    periodic_images === nothing || (periodic_images.cl.nrebuilds = periodic_source_rebuilds)
    steps = max(0, SimMetaData.Iteration - initial_steps)
    simulated_time = max(0.0, Float64(SimMetaData.TotalTime) - Float64(initial_time))
    final_state = (; particles = SimParticles, floating = final_floating,
        time = SimMetaData.TotalTime, iteration = SimMetaData.Iteration,
        timestep = SimMetaData.CurrentTimeStep, complete = run_status == "finished")
    if divergence_cleaning !== nothing
        final_state = merge(final_state,(; divergence_cleaning = (; psi = Array(divergence_cleaning.psi),
            parameters = divergence_cleaning.model)))
    end
    if SimRigidBodyDynamics !== nothing
        final_state = merge(final_state, (; rigid = rigid_dynamics_state(floating)))
    end
    if open_boundary !== nothing
        final_state = merge(final_state,(;open_boundary = open_boundary_state(open_boundary,SimParticles)))
    end
    elapsed = SimulationLoggerConfiguration.elapsed_wall_time(SimLogger)
    performance = (; steps, simulated_time, wall_time_seconds = elapsed,
        mean_timestep = steps > 0 ? simulated_time / steps : NaN,
        milliseconds_per_step = steps > 0 ? 1e3 * elapsed / steps : NaN,
        mparticle_steps_per_second = elapsed > 0 && steps > 0 ? (steps * NumberOfPoints / 1e6) / elapsed : NaN,
        output_write_seconds = os.write_time, phase_timings = copy(HourGlass),
        phase_timings_synchronized = SimMetaData.GPUSyncTimers)
    run_diagnostics = (; particle_count = NumberOfPoints, output_frames = os.output_frames,
        cell_list_rebuilds = cl.nrebuilds, grid_dims = Tuple(cl.grid.dims),
        periodic_source_rebuilds,
        periodic_source_count,
        frozen_particles = open_boundary === nothing ? cl.frozen_total : count(==(Frozen),SimParticles.Type), step_state_readbacks = state.readbacks,
        grid_status_readbacks = cl.grid_status_readbacks, capacity_growths = cl.capacity_growths,
        bbox_host_readbacks = cl.bbox_host_readbacks,
        captured_graphs = length(state.graphs) + (isph_state === nothing ? 0 : GPUPPE._captured_graph_count(isph_state.ppe)))
    if sup.dual_state !== nothing && SimTimeStepping.respect_stability_limits
        clock = sup.dual_state
        run_diagnostics = merge(run_diagnostics,(; timestep_criteria = (;
            proposed_limit_ratio_max = clock.proposed_limit_ratio,
            accepted_limit_ratio_max = clock.accepted_limit_ratio,timestep_retries = clock.timestep_retries)))
    end
    if isph_state !== nothing
        run_diagnostics = merge(run_diagnostics, (; pcg = GPUPPE.pcg_telemetry_summary(isph_state.ppe)))
    end
    termination_reason = run_status == "finished" ? :completed : Symbol(run_status)
    result = SimulationResult(final_state, performance, run_diagnostics, termination_reason, configuration_snapshot(state))
    if SimLiveViewer !== nothing
        end_simulation!(SimLiveViewer, run_status == "finished" ? "completed" : run_status,
            SimParticles, performance, run_diagnostics, result.configuration, gpu_buffers, output_memory;
            final_time = Float64(SimMetaData.TotalTime),
            final_iteration = Int(SimMetaData.Iteration),
            final_dt = Float64(SimMetaData.CurrentTimeStep),
            final_frame = Int(os.output_frames))
    end
    return result
end

end # module
