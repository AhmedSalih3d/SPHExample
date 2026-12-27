"""Native nested variable-resolution SPH on CUDA."""
module VariableResolution

using CUDA
using Adapt
using StaticArrays
using LinearAlgebra
using Printf
using TimerOutputs
using ..SimulationLoggerConfiguration: SimulationLogger, log_line, LogStep, LogFinal
import ..SimulationLoggerConfiguration as LOGGER
using ..SimulationGeometry
using ..SimulationConstantsConfiguration
using ..SimulationMetaDataConfiguration: DualSPHysicsSymplectic, SymplecticTimeStepping, SingleNeighborTimeStepping,
    ISPHTimeStepping, SimpleMDBC, NoMDBC, UpdatedMDBC, SalihBC, ClonedPressureBoundary,
    mirror_wall_viscosity, free_slip_wall_viscosity
using ..VariableResolutionConfiguration: VariableResolutionBox, VariableResolutionConfig
using ..SPHKernels
using ..SPHDensityDiffusionModels: SPHDensityDiffusion, LinearDensityDiffusion, FourtakasDensityDiffusion, TaylorFourtakasDensityDiffusion, AbstractFourtakasDiffusion
using ..SPHViscosityModels: SPHViscosity, ArtificialViscosity, Laminar, LaminarSPS
using ..PreProcess: AllocateDataStructures
using ..SPHCellList: upload_particles, GPUSupportArrays, rebuild_cell_list!, dual_time_step,
    origin_shift_enabled, compute_position_origin, group_marker_storage_type,
    predictor_arrays, predictor_density, predictor_vel_rho, expand_boundary_field!
using ..GPUCellGrid
using ..GPUKernels
using ..GPUPPE
using ..GPUStepState: HostStep
import ..GPUStepState
using ..GPUReductions
using ..DampingZones: launch_damping!, shift_damping
using ..ProduceHDFVTK: SaveVTKHDF
using ..AuxiliaryFunctions: to_3d
using ..GPUFloating
using ..PrescribedMotions: PrescribedMotion, MotionSystem, MotionPose, motion_position, motion_velocity,
    prepare_prescribed_motion, sample_nodes!
using ..MotionTrajectories: SampledTrajectory
import ..MotionTrajectories
import ..PrescribedMotions

export VariableResolutionBox, VariableResolutionConfig, run_variable_resolution_simulation

@inline inside_box(x, lo, hi) = all(x .>= lo) && all(x .<= hi)

include("GPUResolutionAttachment.jl")

function resolution_limits(region, coarse_h, fine_h)
    overlap = region.overlap_h * fine_h
    inset = overlap + region.buffer_h * coarse_h
    all(region.upper - region.lower .> 2inset) ||
        throw(ArgumentError("refinement rectangle is too small for its coarse buffer and overlap"))
    return (; fine_inner_lo = region.lower, fine_inner_hi = region.upper,
        fine_outer_lo = region.lower .- region.buffer_h * fine_h,
        fine_outer_hi = region.upper .+ region.buffer_h * fine_h,
        coarse_outer_lo = region.lower .+ overlap, coarse_outer_hi = region.upper .- overlap,
        coarse_inner_lo = region.lower .+ inset, coarse_inner_hi = region.upper .- inset)
end

function shift_resolution_limits(limits::NamedTuple, origin)
    (origin === nothing || iszero(origin)) && return limits
    return (;
        fine_inner_lo = limits.fine_inner_lo .- origin,
        fine_inner_hi = limits.fine_inner_hi .- origin,
        fine_outer_lo = limits.fine_outer_lo .- origin,
        fine_outer_hi = limits.fine_outer_hi .- origin,
        coarse_outer_lo = limits.coarse_outer_lo .- origin,
        coarse_outer_hi = limits.coarse_outer_hi .- origin,
        coarse_inner_lo = limits.coarse_inner_lo .- origin,
        coarse_inner_hi = limits.coarse_inner_hi .- origin,
    )
end

resolution_box_origin(region::VariableResolutionBox{D}, use_origin_shift::Bool) where {D} =
    use_origin_shift ? 0.5 .* (region.lower .+ region.upper) : zero(SVector{D, Float64})

function resolution_coarse_origin(geometry, region::VariableResolutionBox{D}, use_origin_shift::Bool) where {D}
    use_origin_shift || return zero(SVector{D, Float64})
    lo = SVector{D, Float64}(ntuple(_ -> Inf, Val(D)))
    hi = SVector{D, Float64}(ntuple(_ -> -Inf, Val(D)))
    found = false
    for g in geometry
        for x in g.Particles.Position
            xf = SVector{D, Float64}(x)
            all(isfinite, xf) || continue
            lo = min.(lo, xf)
            hi = max.(hi, xf)
            found = true
        end
    end
    return found ? 0.5 .* (lo .+ hi) : 0.5 .* (region.lower .+ region.upper)
end

@inline function buffer_particle(x, limits, fine)
    x, limits = resolution_local(x,limits), resolution_base(limits)
    return fine ? !inside_box(x, limits.fine_inner_lo, limits.fine_inner_hi) :
        inside_box(x, limits.coarse_outer_lo, limits.coarse_outer_hi)
end

@inline function outside_domain(x, limits, fine)
    x, limits = resolution_local(x,limits), resolution_base(limits)
    return fine ? !inside_box(x, limits.fine_outer_lo, limits.fine_outer_hi) :
        inside_box(x, limits.coarse_inner_lo, limits.coarse_inner_hi)
end

"Midpoint quadrature on the box boundary with outward receiving-domain normals."
function interface_points(limits, fine, dx)
    limits = resolution_base(limits)
    lo = fine ? limits.fine_outer_lo : limits.coarse_inner_lo
    hi = fine ? limits.fine_outer_hi : limits.coarse_inner_hi
    dimension = length(lo)
    points, normals, widths = SVector{dimension,Float64}[], SVector{dimension,Float64}[], Float64[]
    for axis in 1:dimension, side in (-1, 1)
        counts = ntuple(d -> d == axis ? 1 : max(1, round(Int, (hi[d] - lo[d]) / dx)), dimension)
        spacing = ntuple(d -> d == axis ? 1.0 : (hi[d] - lo[d]) / counts[d], dimension)
        face_measure = prod(spacing)
        normal = SVector{dimension,Float64}(ntuple(d -> d == axis ? side * (fine ? 1 : -1) : 0, dimension))
        for index in CartesianIndices(counts)
            point = SVector{dimension,Float64}(ntuple(d -> d == axis ? (side < 0 ? lo[d] : hi[d]) :
                lo[d] + (index[d] - 0.5) * spacing[d], dimension))
            push!(points, point)
            push!(normals, normal)
            push!(widths, face_measure)
        end
    end
    return (; points, normals, widths)
end

struct ResolutionDomain{P,C,S,K,F,I,PP,POOL,B,A,M,GC}
    particles::P
    cells::C
    support::S
    kernel::K
    constants::F
    interface::I
    predictor::PP
    free_slots::CuVector{Int32}
    allocation::CuVector{Int32}
    allocation_host::Vector{Int32}
    next_id::CuVector{Int64}
    events::CuVector{Int64}
    fine::Bool
    pool::POOL
    boundary_mode::B
    attachment::A
    prescribed::M
    id_stride::Int64
    ghost_cache::GC
end

function _make_resolution_ghost_cache(host, gpu, boundary_mode, ::Val{D}, ::Type{T}, pos_cells::Bool) where {D, T}
    (boundary_mode isa NoMDBC || boundary_mode isa SalihBC || isempty(gpu.GhostIndex)) && return nothing
    owners = findall(!iszero, host.GhostPoints)
    dyn_owners = Int32[]
    n_fixed = 0
    for (slot_g, pid) in enumerate(owners)
        if host.Type[pid] == Fixed
            n_fixed += 1
        else
            push!(dyn_owners, Int32(slot_g))
        end
    end
    n_fixed == 0 && return nothing
    return GPUKernels.GhostQueryCache{D, T}(length(owners);
        pos_cells, dynamic_owners = isempty(dyn_owners) ? nothing : dyn_owners)
end

function make_resolution_domain(geometry, constants::SimulationConstants{T}, kernel::SPHKernelInstance{K,D}, limits, fine, reserve;
        resident = false, standard = false, pairwise_timestep = standard, shifting = false, boundary_mode = SimpleMDBC(), attachment_config=nothing, prescribed_system=nothing, time=0.0,
        id_stride=2, id_offset=fine ? 2 : 1, x_reach = 1, partitioned = false, pack_vel_rho = false, use_ghost_cache = false,
        position_type::Type{TP} = Float64, origin = nothing,
        compact::Bool = false, allocate_predictor::Bool = true, isph::Bool = false, fluid_wall_normals::Bool = false) where {T,K,D,TP}
    pos_origin = origin === nothing ? zero(SVector{D, Float64}) : SVector{D, Float64}(origin)
    geometry isa AbstractVector && !isempty(geometry) && all(g -> g isa SPHGeometry{D,T},geometry) ||
        throw(ArgumentError("each domain needs a nonempty vector of $D-dimensional geometries matching its constants' precision"))
    geometry = SPHGeometry{D,T}[geometry...]
    fluid_markers = unique([g.GroupMarker for g in geometry if g.Type == Fluid])
    length(fluid_markers) <= 1 || throw(ArgumentError("each resolution domain supports a single fluid group"))
    fluid_marker = isempty(fluid_markers) ? UInt(2) : UInt(only(fluid_markers))
    if isempty(fluid_markers)
        while any(g -> g.GroupMarker == fluid_marker,geometry)
            fluid_marker += UInt(1)
        end
    end
    all(g -> g.Type in (Fixed, Fluid) && g.Motion === nothing && g.Floating === nothing ||
        (attachment_config !== nothing && g.GroupMarker == attachment_config.marker && g.Type in (Moving,Floating)) ||
        (prescribed_system !== nothing && g.Type == Moving && g.Motion === nothing && g.Floating === nothing), geometry) ||
        throw(ArgumentError("variable resolution supports fluid, fixed walls and the configured followed body"))
    is_salih = boundary_mode isa SalihBC
    needs_ghosts(kind) = boundary_mode isa ClonedPressureBoundary ? is_pressure_boundary(kind) : is_wall(kind)
    boundary_mode isa NoMDBC || is_salih || all(g -> !needs_ghosts(g.Type) || (hasproperty(g.Particles, :GhostPoints) && hasproperty(g.Particles, :GhostNormals)), geometry) ||
        throw(ArgumentError("mDBC boundary particles require ghost points and normals"))
    for g in geometry
        all(x -> all(isfinite,x),g.Particles.Position) && all(isfinite,g.Particles.Density) ||
            throw(ArgumentError("initial particle positions and densities must be finite"))
        !hasproperty(g.Particles,:Velocity) || all(x -> all(isfinite,x),g.Particles.Velocity) ||
            throw(ArgumentError("initial particle velocities must be finite"))
        all(ρ -> 0.7constants.ρ₀ <= ρ <= 1.3constants.ρ₀,g.Particles.Density) ||
            throw(ArgumentError("initial densities must lie within 70–130% of the reference density"))
        if needs_ghosts(g.Type) && !(boundary_mode isa NoMDBC) && !is_salih
            all(x -> all(isfinite,x) && !iszero(x),g.Particles.GhostPoints) &&
                all(x -> all(isfinite,x) && !iszero(x),g.Particles.GhostNormals) ||
                throw(ArgumentError("mDBC walls require finite nonzero ghost points and normals"))
        end
    end
    reserve isa Integer && reserve > 0 || throw(ArgumentError("particle reserve must be a positive integer"))
    initial_count = sum(length(g.Particles) for g in geometry)
    initial_count > 0 || throw(ArgumentError("each domain needs initial fluid or wall particles"))
    reserve < typemax(Int32) - initial_count || throw(ArgumentError("particle capacity exceeds Int32 indexing"))
    dormant = SPHGeometry{D,T}(fill(pos_origin, reserve);
        Density = constants.ρ₀, Type = Frozen, GroupMarker = 0)
    host = AllocateDataStructures([geometry; dormant]; position_type = Float64, cells = false, kernel_output = false)
    # A residue class per level keeps IDs globally unique after creation.
    # The two-level default preserves the original odd/even namespaces.
    maximum(host.ID) <= typemax(Int64) ÷ (2id_stride) || throw(ArgumentError("particle IDs exceed the supported domain namespace"))
    host.ID .= id_stride .* (host.ID .- 1) .+ id_offset
    use_vr = !isph && pack_vel_rho && D == 3 && T === Float32 && standard
    ghost_data = !(boundary_mode isa NoMDBC) && !is_salih
    boundary_only = compact && !(boundary_mode isa NoMDBC)
    gm_type = compact ? group_marker_storage_type(host.GroupMarker, UInt) : UInt
    compact_gm = compact && (fluid_marker <= typemax(gm_type))
    gpu = upload_particles(host; position_type = TP, compact_ids = false, compact_group_markers = compact_gm,
        kernel_output = false, ghost_data, reconstruct_fields = true, boundary_only, salih_bc = is_salih,
        pack_vel_rho = use_vr, origin = pos_origin)
    n = length(gpu)
    cells = CellListWorkspace{D,TP}(n; reach = 1, x_reach, partitioned)
    # Dormant pool slots are excluded from grid bounds and all force sums.
    cells.frozen_total = reserve
    boundary_count = gpu.BoundarySlot === nothing ? n : length(gpu.GhostIndex)
    support = if isph
        use_visc_mirror = mirror_wall_viscosity(boundary_mode) || free_slip_wall_viscosity(boundary_mode)
        use_visc_mirror ? (; boundary_data = (;
            active = CUDA.ones(Bool, boundary_count),
            velocity = CUDA.zeros(SVector{D, T}, boundary_count),
            tangent_velocity = CUDA.zeros(SVector{D, T}, boundary_count),
            slots = gpu.BoundarySlot)) : nothing
    else
        GPUSupportArrays{D,T}(n; position_type = TP, shifting, dual_time_stepping = !standard, pairwise_timestep,
            updated_mdbc = boundary_mode isa ClonedPressureBoundary, salih_bc = is_salih, fluid_wall_normals,
            pack_vel_rho = use_vr, acc_rate = gpu.AccRate,
            reuse_predictors = compact && resident, share_pos_cells = compact,
            boundary_slots = gpu.BoundarySlot, boundary_count)
    end
    attachment = make_resolution_attachment(attachment_config,geometry,host,constants;time,position_type=TP,origin=pos_origin)
    prescribed = make_resolution_prescribed(prescribed_system,geometry,host;origin=pos_origin)
    use_pos_cells = support !== nothing && hasproperty(support, :PosCells) && support.PosCells !== nothing
    ghost_cache = (!isph && use_ghost_cache) ? _make_resolution_ghost_cache(host, gpu, boundary_mode, Val(D), T, use_pos_cells) : nothing
    pool = if !resident
        nothing
    elseif gpu.BoundarySlot !== nothing
        ResolutionPool(host, initial_count; standard, owners = gpu.BoundarySlot, owner_scratch = gpu.scratch.BoundarySlot)
    elseif compact && !ghost_data
        ResolutionPool(host, initial_count; standard, owners = nothing, owner_scratch = nothing)
    else
        ResolutionPool(host, initial_count; standard)
    end
    # Predictor neighbors are sorted independently. Keep their inputs dense and
    # scatter only the evaluated derivatives back to the accepted-state order.
    # ISPH does not use a predictor domain; omit it to save >50% VRISPH VRAM.
    predictor = if !allocate_predictor
        nothing
    else
        pred_gpu = upload_particles(host; position_type = TP, compact_ids = compact, compact_group_markers = compact_gm,
            kernel_output = false, ghost_data, reconstruct_fields = true, boundary_only, salih_bc = is_salih,
            pack_vel_rho = use_vr, origin = pos_origin)
        pred_boundary_count = pred_gpu.BoundarySlot === nothing ? n : length(pred_gpu.GhostIndex)
        pred_support = GPUSupportArrays{D,T}(n; position_type = TP, shifting, dual_time_stepping = !standard, pairwise_timestep,
            updated_mdbc = boundary_mode isa ClonedPressureBoundary, salih_bc = is_salih, fluid_wall_normals,
            pack_vel_rho = use_vr, acc_rate = pred_gpu.AccRate,
            reuse_predictors = true, share_pos_cells = true,
            boundary_slots = pred_gpu.BoundarySlot, boundary_count = pred_boundary_count)
        pred_ghost_cache = (use_ghost_cache && (boundary_mode isa UpdatedMDBC || !standard)) ?
            _make_resolution_ghost_cache(host, pred_gpu, boundary_mode, Val(D), T, pred_support.PosCells !== nothing) : nothing
        pred_pool = if !resident
            nothing
        elseif pred_gpu.BoundarySlot !== nothing
            ResolutionPool(host, initial_count; owners = pred_gpu.BoundarySlot, owner_scratch = pred_gpu.scratch.BoundarySlot)
        elseif compact && !ghost_data
            ResolutionPool(host, initial_count; owners = nothing, owner_scratch = nothing)
        else
            ResolutionPool(host, initial_count)
        end
        (; particles = pred_gpu,
            cells = CellListWorkspace{D,TP}(n; reach = 1, x_reach, partitioned),
            support = pred_support,
            kernel, constants, boundary_mode, attachment=predictor_attachment(attachment),prescribed=predictor_attachment(prescribed),
            pool = pred_pool,
            ghost_cache = pred_ghost_cache)
    end
    faces = interface_points(limits, fine, Float64(constants.dx))
    interface = (; points = CuArray(faces.points), normals = CuArray(faces.normals),
        widths = CuArray(faces.widths), mass = CUDA.zeros(Float64, length(faces.points)), fluid_marker)
    return ResolutionDomain(gpu, cells, support, kernel, constants, interface, predictor,
        CUDA.zeros(Int32, resident ? 0 : n), CUDA.zeros(Int32, 2), zeros(Int32, 2),
        CuArray([Int64(maximum(host.ID) + id_stride)]), CUDA.zeros(Int64, 4), fine,
        pool,boundary_mode,attachment,prescribed,Int64(id_stride),ghost_cache)
end

include("GPUVariableResolution.jl")
include("GPUVariableResolutionDriver.jl")
include("GPUResolutionHierarchy.jl")
include("VariableResolutionLogging.jl")

function rebuild_domain!(domain)
    # Always supply the frozen-particle state, even if a previous transfer filled
    # the last dormant slot. This is a private pool, not a public frozen output.
    domain.cells.frozen_total = 1
    rebuild_cell_list!(domain.particles, domain.cells, domain.kernel.H⁻¹;
        support = domain.support, kernel = domain.kernel, discard_acceleration = true, sort_inactive = false)
end

function domain_force_stage!(domain, position, velocity, density, pairs, time; density_diffusion=LinearDensityDiffusion(), viscosity=ArtificialViscosity())
    (; particles, cells, support, kernel, constants) = domain
    step = HostStep(0.0, time)
    pairs === nothing || launch_pos_cells!(pairs, position, particles.CellID, cells.grid_dev, step, kernel)
    launch_mdbc!(density, position, particles.GhostPoints, particles.GhostIndex, particles.Type,
        cells.CellStart, cells.grid_dev, step, kernel, constants; pos_cells = pairs,
        compact_ghosts = Val(particles.BoundarySlot !== nothing))
    launch_interactions!(support.dρdtI, particles.Acceleration, particles.Kernel, particles.KernelGradient,
        support.∇Cᵢ, support.∇◌rᵢ, position, density, velocity, particles.Type,
        cells.CellStart, particles.CellID, cells.grid_dev, step,
        density_diffusion, viscosity, kernel, constants,
        Val(false), Val(false); boundary_forces = Val(false), pos_cells = pairs,
        viscous_dt = support.dual_state.viscous, fastmath = false)
    criteria = GPUKernels.launch_dual_criteria!(support.dual_state, velocity, particles.Acceleration, particles.Type)
    scheme = DualSPHysicsSymplectic(; smoothing_length = Float64(kernel.h), sound_speed = Float64(constants.c₀))
    return dual_time_step(criteria, kernel, constants, scheme)
end

function predictor_force_stage!(domain, time; density_diffusion=LinearDensityDiffusion(), viscosity=ArtificialViscosity())
    p,s,half = domain.particles,domain.support,domain.predictor
    q = half.particles
    copy_ghosts = p.BoundarySlot === nothing && !isempty(p.GhostPoints)
    @cuda threads=128 blocks=cld(length(p),128) copy_predictor_kernel!(
        q.Position,q.Velocity,q.Density,q.Type,q.ID,q.GroupMarker,
        copy_ghosts ? q.GhostPoints : nothing, copy_ghosts ? q.GhostNormals : nothing,
        s.Positionₙ⁺,s.Velocityₙ⁺,s.ρₙ⁺,p.Type,p.GroupMarker,
        copy_ghosts ? p.GhostPoints : nothing, copy_ghosts ? p.GhostNormals : nothing, Int32(length(p)))
    rebuild_domain!(half)
    limit = domain_force_stage!(half,q.Position,q.Velocity,q.Density,half.support.PosCells,time; density_diffusion, viscosity)
    @cuda threads=128 blocks=cld(length(p),128) scatter_predictor_kernel!(
        p.Acceleration,s.dρdtI,s.ρₙ⁺,q.Acceleration,half.support.dρdtI,q.Density,q.ID,Int32(length(p)))
    return limit
end

function exchange_buffers!(target, source, limits)
    p, s, c = target.particles, source.particles, source.cells
    target_limits = shift_resolution_limits(limits, p.origin)
    source_limits = shift_resolution_limits(limits, s.origin)
    origin_delta = p.origin - s.origin
    @cuda threads=128 blocks=cld(length(p),128) reconstruct_buffers_kernel!(
        p.Position, p.Velocity, p.Density, p.Type, s.Position, s.Velocity, s.Density, s.Type,
        c.CellStart, c.grid_dev, source.kernel, source.constants, target_limits, target.fine, source.fine, Int32(length(p)),
        source_limits, c.partitioned ? wall_cell_start(c) : nothing, origin_delta)
end

function transfer_particles!(target, source, limits, dt)
    p, s, c = target.particles, source.particles, source.cells
    source_limits = shift_resolution_limits(limits, s.origin)
    fill!(target.free_slots, Int32(0))
    compact_nonzero!(target.cells, p.Type, target.free_slots; predicate = is_dormant)
    fill!(target.allocation, Int32(0))
    face = target.interface
    @cuda threads=128 blocks=cld(length(face.points),128) interface_flux_kernel!(
        face.points, face.normals, face.widths, face.mass,
        p.Position, p.Velocity, p.Density, p.Type, p.ID, p.GroupMarker,
        target.free_slots, target.allocation, target.next_id, target.events,
        target.cells.CellStart, target.cells.grid_dev, target.kernel,
        s.Position, s.Velocity, s.Density, s.Type, c.CellStart, c.grid_dev,
        source.kernel, source.constants, target.constants, face.fluid_marker, limits, source.fine, dt, Int32(length(face.points)),
        nothing, source_limits, target.id_stride,
        target.cells.partitioned ? wall_cell_start(target.cells) : nothing,
        c.partitioned ? wall_cell_start(c) : nothing, p.origin, s.origin)
    copyto!(target.allocation_host, target.allocation)
    target.allocation_host[2] == 0 || error("Variable-resolution particle reserve exhausted; increase particle_reserve (no buffer particles were silently dropped)")
    return target.allocation_host[1] > 0
end

function retire_particles!(domain, limits)
    p = domain.particles
    local_limits = shift_resolution_limits(limits, p.origin)
    @cuda threads=128 blocks=cld(length(p),128) retire_particles_kernel!(
        p.Position, p.Velocity, p.Density, p.Type, domain.events, local_limits, domain.fine, domain.constants.ρ₀, Int32(length(p)))
end

function resolution_snapshot(domain, region, limits; include_buffers = false)
    p = domain.particles
    x_local, v, rho, types, ids = Array(p.Position), Array(p.Velocity), Array(p.Density), Array(p.Type), Array(p.ID)
    D = length(eltype(x_local))
    x = iszero(p.origin) ? SVector{D,Float64}.(x_local) : [SVector{D,Float64}(pos) + p.origin for pos in x_local]
    owned = [inside_box(position, region.lower, region.upper) == domain.fine for position in x]
    keep = findall(i -> types[i] != Frozen && (include_buffers || owned[i]), eachindex(types))
    c = domain.constants
    pressure = [Float64(c.Cb) * ((Float64(rho[i]) / c.ρ₀)^c.γ - 1) + Float64(c.BackgroundPressure) for i in keep]
    return (; position = x[keep], velocity = to_3d(v[keep]), density = rho[keep], pressure,
        type = Int8.(types[keep]), id = Int64.(ids[keep]), level = fill(Int8(domain.fine), length(keep)),
        spacing = fill(c.dx, length(keep)), mass = fill(c.m₀, length(keep)), owned = Int8.(owned[keep]),
        buffer = Int8[types[i] == Fluid && buffer_particle(x[i], limits, domain.fine) for i in keep])
end

function validate_resolution_physics(coarse_constants,fine_constants,coarse_kernel,fine_kernel,region::VariableResolutionBox{D}) where D
    for (constants, kernel) in ((coarse_constants, coarse_kernel), (fine_constants, fine_kernel))
        typeof(constants.dx) in (Float32,Float64) && typeof(kernel.h) == typeof(constants.dx) ||
            throw(ArgumentError("each domain requires matching Float32 or Float64 constants and kernel precision"))
        kernel isa SPHKernelInstance{<:WendlandC2,D} || throw(ArgumentError("variable resolution requires Wendland C2 kernels matching the box dimension"))
        positive = (constants.dx, constants.m₀, constants.c₀, constants.ρ₀, constants.Cb, constants.γ⁻¹, kernel.h)
        all(isfinite,positive) && minimum(positive) > 0 ||
            throw(ArgumentError("spacings, masses, sound speeds, reference densities, EOS coefficients and smoothing lengths must be positive and finite"))
        isapprox(constants.m₀, constants.ρ₀ * constants.dx^D; rtol = 1e-5) ||
            throw(ArgumentError("resolution domains require mass = reference density * spacing^dimension"))
        isfinite(constants.γ) && constants.γ > 0 && isfinite(constants.CFL) && constants.CFL > 0 &&
            all(v -> isfinite(v) && v >= 0,(constants.g,constants.δᵩ,constants.BackgroundPressure)) ||
            throw(ArgumentError("gamma and CFL must be positive; gravity, diffusion and background pressure must be finite and nonnegative"))
        kernel.k == 2 || throw(ArgumentError("Wendland support radius must be 2h"))
    end
    isapprox(coarse_constants.dx / fine_constants.dx, region.ratio; rtol = 1e-5) || throw(ArgumentError("domain spacings do not match the refinement ratio"))
    isapprox(coarse_kernel.h / fine_kernel.h, region.ratio; rtol = 1e-5) || throw(ArgumentError("domain smoothing lengths do not match the refinement ratio"))
    for field in (:ρ₀, :c₀, :g, :γ, :γ⁻¹, :Cb, :δᵩ, :CFL, :BackgroundPressure)
        getproperty(coarse_constants,field) == getproperty(fine_constants,field) || throw(ArgumentError("domain constants must agree on $field"))
    end
    return nothing
end

"""
    run_variable_resolution_simulation(; coarse_geometry, fine_geometry,
        coarse_constants, fine_constants, coarse_kernel, fine_kernel, region,
        simulation_time = 1, output_interval = 0.0025, save_location,
        particle_reserve = nothing, include_buffers = false, execution = :gpu,
        batch_steps = 32, use_graphs = true, density_diffusion::SPHDensityDiffusion = LinearDensityDiffusion())

Run two native CUDA SPH domains with a common adaptive timestep, mDBC density
correction and symplectic predictor/corrector stages. Buffers exchange density
and velocity using first-order moving least squares with Shepard fallback.
Face-integrated mass flux creates particles; particles leaving each domain
are retired and their slots reused. Reserve exhaustion fails explicitly.

This initial implementation supports one fixed 2D refinement rectangle and
fixed walls. It uses MLS reconstruction instead of DualSPHysics' default
Liu–Liu reconstruction and is experimental, not a trajectory-equivalent port.
Numbered VTKHDF frames and a `.vtkhdf.series` time index contain current owned
particles (or both domains with `include_buffers=true`). `History.csv` records
particle counts, represented mass and transfer/exclusion events.
`SimulationOutput.log` uses the standard progress/ETA table and final wall-time
report, with separate initialization, solver and output timings. CUDA is
synchronized at output boundaries for complete interval timings. The driver
clock includes first-use JIT but excludes package loading and caller geometry
construction. The result exposes `log_path` and `timings`.

`execution=:gpu` keeps timestep, transfer and grid decisions on the device and
checks status once per `batch_steps` (1–256, default 32). CUDA graphs are enabled
by default; `use_graphs=false` uses direct launches of the same device phases.
Grid capacity growth resumes the pending rebuild without repeating a step.
`execution=:host` retains the original host-controlled reference driver.
Both execution paths accept any GPU-compatible `SPHDensityDiffusion` model
through `density_diffusion`, defaulting to `LinearDensityDiffusion()`.
"""
function run_variable_resolution_simulation(; coarse_geometry, fine_geometry, coarse_constants,
        fine_constants, coarse_kernel, fine_kernel, region::VariableResolutionBox,
        simulation_time = 1.0, output_interval = 0.0025, save_location,
        particle_reserve = nothing, include_buffers = false, execution = :gpu,
        batch_steps = 32, use_graphs = true, density_diffusion::SPHDensityDiffusion = LinearDensityDiffusion(),
        viscosity::SPHViscosity = ArtificialViscosity())
    region isa VariableResolutionBox{2} ||
        throw(ArgumentError("the standalone variable-resolution driver is 2D; use RunSimulation for 3D"))
    CUDA.functional() || error("variable resolution requires a functional CUDA device")
    execution in (:gpu, :host) || throw(ArgumentError("execution must be :gpu or :host"))
    batch_steps isa Integer && 1 <= batch_steps <= 256 || throw(ArgumentError("batch_steps must be an integer from 1 to 256"))
    isfinite(simulation_time) && simulation_time > 0 || throw(ArgumentError("simulation_time must be finite and positive"))
    isfinite(output_interval) && output_interval > 0 || throw(ArgumentError("output_interval must be finite and positive"))
    validate_resolution_physics(coarse_constants,fine_constants,coarse_kernel,fine_kernel,region)
    output = abspath(save_location)
    isdir(output) && !isempty(readdir(output)) && throw(ArgumentError("save_location must be empty: $output"))
    limits = resolution_limits(region, Float64(coarse_kernel.h), Float64(fine_kernel.h))
    area = prod(limits.fine_outer_hi - limits.fine_outer_lo)
    coarse_reserve = particle_reserve === nothing ? max(1024, ceil(Int, 2area / coarse_constants.dx^2)) : particle_reserve
    fine_reserve = particle_reserve === nothing ? max(1024, ceil(Int, 2area / fine_constants.dx^2)) : particle_reserve
    return with_resolution_logger(output) do logger,timer
        @timeit timer "00 Initialization" begin
            settings = (; coarse_constants, fine_constants, coarse_kernel, fine_kernel,
                coarse_geometry, fine_geometry, coarse_reserve, fine_reserve, region, simulation_time, output_interval, execution, batch_steps, use_graphs, density_diffusion, viscosity)
            initialize_resolution_log!(logger,settings)
            coarse = make_resolution_domain(coarse_geometry, coarse_constants, coarse_kernel, limits, false, coarse_reserve; resident = execution == :gpu)
            fine = make_resolution_domain(fine_geometry, fine_constants, fine_kernel, limits, true, fine_reserve; resident = execution == :gpu)
            domains = (coarse, fine)
            foreach(d -> retire_particles!(d, limits), domains)
            device_state = execution == :gpu ? initialize_resident_domains!(domains) : nothing
            execution == :host && foreach(rebuild_domain!, domains)
            exchange_buffers!(coarse, fine, limits)
            exchange_buffers!(fine, coarse, limits)
            device_state === nothing || prepare_resolution_graph!(domains, limits, device_state; batch_steps, use_graphs, density_diffusion, viscosity)
            CUDA.synchronize()
        end
        log_line(logger,logger.ValuesToPrint)
        log_line(logger,logger.ValuesToPrintC)
        times, files = Float64[], String[]
        time, iterations, frame = 0.0, 0, 0
        previous_limit = Inf
        last_logged_steps = 0
        last_counts, last_mass = (0,0), 0.0
        history_path = joinpath(output, "History.csv")
        open(history_path, "w") do history
            println(history, "time,iteration,coarse_fluid,fine_fluid,represented_fluid_mass,coarse_created,fine_created,coarse_retired,fine_retired,coarse_excluded,fine_excluded,coarse_nonfinite,fine_nonfinite")
            function write_frame()
                @timeit timer "02 Output Frame" begin
                    events = map(d -> Array(d.events),domains)
                    all(e -> e[4] == 0,events) || error("Non-finite variable-resolution particle state at t=$time; coarse/fine failures=$(events[1][4])/$(events[2][4])")
                    snapshots = map(d -> resolution_snapshot(d,region,limits; include_buffers), domains)
                    fields = map(name -> vcat((getproperty(s,name) for s in snapshots)...), keys(first(snapshots)))
                    data = NamedTuple{keys(first(snapshots))}(fields)
                    file = @sprintf("DamBreak2D_VRes_%04d.vtkhdf", frame)
                    SaveVTKHDF(joinpath(output,file), to_3d(data.position),
                        ["Velocity", "Density", "Pressure", "Type", "ID", "Resolution", "Spacing", "Mass", "Owned", "IsBuffer"],
                        data.velocity, data.density, data.pressure, data.type, data.id, data.level, data.spacing, data.mass, data.owned, data.buffer)
                    counts = map(s -> count(==(Int8(Fluid)),s.type), snapshots)
                    mass = sum(data.mass[i] for i in eachindex(data.mass) if data.type[i] == Int8(Fluid) && data.owned[i] == 1; init = 0.0)
                    println(history, join((time,iterations,counts...,mass,events[1][1],events[2][1],events[1][2],events[2][2],events[1][3],events[2][3],events[1][4],events[2][4]),','))
                    flush(history)
                    push!(times,time); push!(files,file)
                    open(joinpath(output,"DamBreak2D_VRes.vtkhdf.series"),"w") do io
                        println(io,"{\"file-series-version\": \"1.0\", \"files\": [")
                        for i in eachindex(files)
                            println(io,"{\"name\": \"",files[i],"\", \"time\": ",times[i],"}",i == length(files) ? "" : ",")
                        end
                        println(io,"]}")
                    end
                    last_counts, last_mass = counts, mass
                end
                progress = (; OutputIterationCounter = frame, TotalTime = time, Iteration = iterations,
                    StepsTakenForLastOutput = last_logged_steps, SimulationTime = Float64(simulation_time))
                LogStep(logger,progress,timer)
                last_logged_steps = iterations
                frame += 1
            end
            write_frame()
            while time < simulation_time
                deadline = min(length(times) * Float64(output_interval), Float64(simulation_time))
                @timeit timer "01 Solver" begin
                    if device_state !== nothing
                        advance_resolution!(domains, limits, device_state, deadline; batch_steps, use_graphs, density_diffusion, viscosity)
                        time = device_state.fh[GPUStepState.F_TIME]
                        iterations = Int(device_state.ih[GPUStepState.I_ITER])
                    end
                    while device_state === nothing && time < deadline
                        limits_dt = map(domains) do d
                            p,s = d.particles,d.support
                            domain_force_stage!(d,p.Position,p.Velocity,p.Density,s.PosCells,time; density_diffusion, viscosity)
                        end
                        dt = min(limits_dt...,previous_limit,deadline-time)
                        isfinite(dt) && dt > 0 || error("nonpositive or nonfinite VRes timestep")
                        previous_limit = Inf
                        for d in domains
                            p,s,c = d.particles,d.support,d.constants
                            GPUKernels.launch_dual_predictor!(s.Positionₙ⁺,s.Velocityₙ⁺,s.ρₙ⁺,
                                p.Position,p.Velocity,p.Density,p.Acceleration,s.dρdtI,p.Type,dt,c)
                            previous_limit = min(previous_limit,predictor_force_stage!(d,time+dt/2; density_diffusion, viscosity))
                            GPUKernels.launch_dual_corrector!(p.Position,p.Velocity,p.Density,s.Positionₙ⁺,
                                s.ρₙ⁺,p.Acceleration,s.dρdtI,p.Type,dt,c)
                            retire_particles!(d,limits)
                            rebuild_domain!(d)
                        end
                        created_coarse = transfer_particles!(coarse,fine,limits,dt)
                        created_fine = transfer_particles!(fine,coarse,limits,dt)
                        exchange_buffers!(coarse,fine,limits)
                        exchange_buffers!(fine,coarse,limits)
                        created_coarse && rebuild_domain!(coarse)
                        created_fine && rebuild_domain!(fine)
                        time = dt == deadline-time ? deadline : time+dt
                        iterations += 1
                    end
                    CUDA.synchronize()
                end
                write_frame()
            end
        end
        device_state === nothing || sync_resolution_counters!(domains)
        return (; coarse, fine, time, iterations, output, times, files, history_path,
            particle_counts = (; coarse = last_counts[1], fine = last_counts[2]), represented_fluid_mass = last_mass,
            configuration = (; method = :two_domain_mls, region, limits, include_buffers, execution,
                control_readbacks = device_state === nothing ? nothing : device_state.readbacks,
                graph_batches = device_state === nothing ? 0 : device_state.graph_batches,
                direct_batches = device_state === nothing ? 0 : device_state.direct_batches,
                density_diffusion = density_diffusion isa LinearDensityDiffusion ? :linear :
                    density_diffusion isa TaylorFourtakasDensityDiffusion ? (density_diffusion.full ? :taylor_fourtakas_full : :taylor_fourtakas_inner) :
                    density_diffusion isa FourtakasDensityDiffusion ? (density_diffusion.full ? :fourtakas_full : :fourtakas_inner) : nameof(typeof(density_diffusion)),
                boundary = :mdbc, cell_subdivision = 2,
                coarse_spacing = coarse_constants.dx, fine_spacing = fine_constants.dx,
                coarse_mass = coarse_constants.m₀, fine_mass = fine_constants.m₀))
    end
end

include("VariableResolutionSolver.jl")
include("VariableResolutionHierarchySolver.jl")
include("GPUVariableResolutionISPH.jl")
include("GPUDualVariableResolution.jl")

end
