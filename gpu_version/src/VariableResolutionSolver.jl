# Normal RunSimulation integration; the standalone validation driver remains
# available, while both entry points share the same GPU phase machine.
using StructArrays: StructArray, components
import ..PreProcess
using ..SimulationMetaDataConfiguration: SimulationMetaData, NoShifting, PlanarShifting, NoKernelOutput,
    SimpleMDBC, StoreLog, resolve_output_variables!
using ..SPHCellList: run_variable_resolution
import ..SPHCellList
using ..SimulationResults: SimulationResult
using ..GPUConfiguration: effective_configuration, configuration_snapshot, log_effective_configuration, mdbc_launch_shape
using ..DampingZones: prepare_damping
using ..ProduceHDFVTK: SetupVTKOutput
using ..SPHMeasurements: has_measurements
using ..OpenExternalPrograms: AutoOpenParaview, AutoOpenLogFile
using ..LiveViewerModule: LiveViewer, begin_simulation!, publish_host_frame!, publish_telemetry!, end_simulation!, wait_for_live_step!, AutoOpenLiveViewer

struct LiveRunCancelled <: Exception end

function fine_resolution_parameters(config,constants::SimulationConstants{T},kernel::SPHKernelInstance{K,D}) where {T,K,D}
    ratio = config.region.ratio
    fine_constants = if config.fine_constants === nothing
        fields = NamedTuple{fieldnames(typeof(constants))}(Tuple(getfield(constants,f) for f in fieldnames(typeof(constants))))
        SimulationConstants{T}(; merge(fields,(; dx=constants.dx/ratio,m₀=constants.m₀/ratio^D))...)
    else
        config.fine_constants
    end
    fine_kernel = config.fine_kernel === nothing ? SPHKernelInstance{D,T}(kernel.kernel;
        h=T(kernel.h/ratio),k=kernel.k,η²=T(kernel.η²/ratio^2),αD=T(kernel.αD*ratio^D)) : config.fine_kernel
    typeof(fine_constants) === typeof(constants) || throw(ArgumentError("fine and coarse constants must use the same precision"))
    validate_resolution_physics(constants,fine_constants,kernel,fine_kernel,config.region)
    return fine_constants,fine_kernel
end

function fixed_resolution_attachment_config(config,coarse_geometry,limits,coarse_kernel)
    bodies = filter(g -> g.Type == Floating,config.fine_geometry)
    isempty(bodies) && return nothing
    length(bodies) == 1 || throw(ArgumentError("a fixed 3D refinement box supports one floating body"))
    body = only(bodies)
    marker = body.GroupMarker
    body.Floating !== nothing && body.Floating.InteractionMass === nothing && body.Motion === nothing &&
        !isempty(body.Particles) && marker > 0 ||
        throw(ArgumentError("the fine floating body needs particles, a positive marker and FloatingDetails with standard interaction mass"))
    all(g -> g.GroupMarker != marker,coarse_geometry) &&
        count(g -> g.GroupMarker == marker,config.fine_geometry) == 1 ||
        throw(ArgumentError("the fine floating body's marker must be unique across both domains"))
    clearance = (;lower=limits.coarse_inner_lo .+ coarse_kernel.H,upper=limits.coarse_inner_hi .- coarse_kernel.H)
    all(x -> inside_box(x,clearance.lower,clearance.upper),body.Particles.Position) ||
        throw(ArgumentError("the fine floating body needs one coarse support radius of clearance inside the coarse exclusion box"))
    return (;marker,motion=nothing,boundary_motion=nothing,clearance)
end

function validate_resolution_solver(meta::SimulationMetaData{D,T,S,K,B},geometry,particles,
        viscosity,diffusion,scheme,measurements,external,rotation,motion) where {D,T,S,K,B}
    config = meta.VariableResolution
    config.region isa VariableResolutionBox{D} && K === NoKernelOutput ||
        throw(ArgumentError("variable resolution requires a box matching the simulation dimension and NoKernelOutput"))
    if scheme isa ISPHTimeStepping
        D in (2, 3) && S === NoShifting && config.follow === nothing && config.child === nothing ||
            throw(ArgumentError("variable-resolution ISPHTimeStepping requires a single fixed 2D/3D refinement box and NoShifting (use ISPHTimeStepping.shifting_strength for ISPH shifting)"))
    elseif D == 3
        S === NoShifting && B in (UpdatedMDBC, SalihBC) && scheme isa SymplecticTimeStepping &&
            config.follow === nothing && config.child === nothing ||
            throw(ArgumentError("3D variable resolution requires one fixed box, NoShifting, UpdatedMDBC or SalihBC, and SymplecticTimeStepping"))
    else
        D == 2 && S in (NoShifting,PlanarShifting) && B in (NoMDBC,SimpleMDBC,SalihBC) ||
            throw(ArgumentError("2D variable resolution requires NoShifting or PlanarShifting and NoMDBC, SimpleMDBC, or SalihBC"))
    end
    scheme isa Union{SymplecticTimeStepping,SingleNeighborTimeStepping,DualSPHysicsSymplectic,ISPHTimeStepping} ||
        throw(ArgumentError("unsupported variable-resolution timestep scheme: $(typeof(scheme))"))
    S === PlanarShifting && scheme isa DualSPHysicsSymplectic &&
        throw(ArgumentError("variable-resolution PlanarShifting requires SymplecticTimeStepping or SingleNeighborTimeStepping"))
    if scheme isa DualSPHysicsSymplectic
        viscosity isa ArtificialViscosity || throw(ArgumentError("reference variable-resolution stepping requires ArtificialViscosity(); select a normal timestep scheme for other viscosity models"))
        all(!isfinite,scheme.domain_min) && all(!isfinite,scheme.domain_max) &&
            !isfinite(scheme.density_min) && !isfinite(scheme.density_max) &&
            !isfinite(scheme.smoothing_length) && !isfinite(scheme.sound_speed) && !scheme.cache_periodic_queries ||
            throw(ArgumentError("variable resolution derives per-domain timestep lengths and uses its own domain/density retirement policy; custom reference bounds are unsupported"))
    end
    meta.Periodicity === nothing && !meta.GPUFixedGrid && meta.GPUCellSubdivision == 1 && meta.GPUXCellSubdivision >= 1 ||
        throw(ArgumentError("variable resolution requires nonperiodic expanding grids and GPUCellSubdivision=1"))
    meta.GPUTimestepDiagnosticsEvery == 0 || throw(ArgumentError("variable-resolution timestep-ID diagnostics are not supported"))
    measurements === nothing || !has_measurements(measurements) ||
        throw(ArgumentError("variable-resolution measurements require per-particle mass weighting and are not supported yet"))
    external === nothing || throw(ArgumentError("variable resolution does not support SimExternalForces"))
    if meta.VariableResolution.follow === nothing
        rotation === nothing && motion === nothing &&
            all(g -> g.Type in (Fixed,Fluid) && g.Motion === nothing && g.Floating === nothing,geometry) ||
            throw(ArgumentError("moving/floating refinement requires VariableResolutionConfig(...; follow=GroupMarker)"))
        all(t -> t in (Fixed,Fluid),particles.Type) || throw(ArgumentError("variable resolution requires initially active fluid/fixed particles"))
    else
        scheme isa DualSPHysicsSymplectic && throw(ArgumentError("attached refinement requires SymplecticTimeStepping or SingleNeighborTimeStepping"))
        all(t -> t in (Fixed,Fluid,Moving,Floating),particles.Type) || throw(ArgumentError("attached refinement requires initially active particles"))
    end
    eltype(eltype(particles.Position)) === Float64 ||
        throw(ArgumentError("allocate particles with AllocateDataStructures(geometry, metadata) after enabling VariableResolution so host positions retain Float64 precision"))
    isfinite(meta.TotalTime) && isfinite(meta.SimulationTime) && meta.SimulationTime > meta.TotalTime ||
        throw(ArgumentError("SimulationTime must be finite and greater than TotalTime"))
    meta.Iteration >= 0 && meta.GPUMaxStepsPerSync > 0 && meta.GPUMaxCells > 0 ||
        throw(ArgumentError("iteration must be nonnegative and GPU batch/cell limits must be positive"))
    meta.GPUInteractionThreads in (0,32,64,128,256,512,1024) ||
        throw(ArgumentError("GPUInteractionThreads must be 0 (automatic) or a supported whole-warp block size"))
    return nothing
end

function resolution_output_deadlines(meta)
    initial,finish = Float64(meta.TotalTime),Float64(meta.SimulationTime)
    times = if meta.OutputTimes isa AbstractVector
        all(isfinite,meta.OutputTimes) && issorted(meta.OutputTimes) && all(>(0),diff(meta.OutputTimes)) ||
            throw(ArgumentError("OutputTimes must be finite and strictly increasing"))
        filter(t -> initial < t < finish,meta.OutputTimes)
    else
        interval = Float64(meta.OutputTimes)
        isfinite(interval) && interval > 0 || throw(ArgumentError("OutputTimes must be a positive finite interval"))
        count = floor(Int,finish/interval)
        [i*interval for i in 1:count if initial < i*interval < finish]
    end
    return [times;finish]
end

function resolution_geometry(particles,::Type{T}; normals_path=nothing,spacing) where T
    D = length(eltype(particles.Position))
    if normals_path !== nothing
        points,ghosts,normals = PreProcess.LoadBoundaryNormals(Val(D),Float64,normals_path)
        tolerance = Float64(spacing)*1e-3
        key(x) = ntuple(d -> round(Int,x[d]/tolerance),D)
        lookup = Dict(key(x) => i for (i,x) in enumerate(points))
        for i in eachindex(particles.Type)
            particles.Type[i] == Fixed || continue
            j = get(lookup,key(particles.Position[i]),0)
            j > 0 || throw(ArgumentError("Boundary normals do not match generated particles"))
            particles.GhostPoints[i],particles.GhostNormals[i] = ghosts[j],normals[j]
        end
    end
    fields = filter(f -> hasproperty(particles,f),(:Position,:Density,:Velocity,:ID,:GhostPoints,:GhostNormals))
    geometry = SPHGeometry{D,T}[]
    for (kind,marker) in unique(collect(zip(particles.Type,particles.GroupMarker)))
        indices = findall(i -> particles.Type[i] == kind && particles.GroupMarker[i] == marker,eachindex(particles.Type))
        data = StructArray(NamedTuple{fields}(map(f -> getproperty(particles,f)[indices],fields)))
        push!(geometry,SPHGeometry{D,T}(;Particles=data,Type=kind,GroupMarker=Int(marker)))
    end
    return geometry
end

function _build_resolution_snapshot(x, v, rho, acc, types, ids, groups, ghosts, normals, domain, host_limits;
        include_buffers=false, scheme=DualSPHysicsSymplectic(), resolution_level::Int8=Int8(domain.fine),
        pressure=nothing, ghost_index=nothing)
    c = domain.constants
    origin = domain.particles.origin
    D = length(origin)
    local_limits = shift_resolution_limits(host_limits, origin)
    owned = [resolution_owned(position,local_limits,domain.fine) for position in x]
    keep = findall(i -> types[i] != Frozen && (include_buffers || owned[i]),eachindex(types))
    rho_k = rho[keep]
    pressure_k = pressure !== nothing ? pressure[keep] : [scheme isa DualSPHysicsSymplectic ? eltype(rho_k)(Float64(c.Cb)*((Float64(r)/c.ρ₀)^c.γ-1)+Float64(c.BackgroundPressure)) :
        GPUKernels.particle_pressure(r,types[i],c.c₀,c.ρ₀,domain.boundary_mode,inv(c.ρ₀),c.BackgroundPressure)
        for (i,r) in zip(keep,rho_k)]
    pos_k = iszero(origin) && eltype(eltype(x)) === Float64 ? x[keep] :
        [SVector{D, Float64}(x[i]) + origin for i in keep]
    T = eltype(rho)
    ghosts_k, normals_k = if isempty(ghosts)
        zeros(SVector{D, Float64}, length(keep)), zeros(SVector{D, T}, length(keep))
    elseif ghost_index !== nothing
        n_full = length(x)
        full_g = Vector{SVector{D, Float64}}(undef, n_full)
        expand_boundary_field!(full_g, ghosts, ghost_index; origin = iszero(origin) ? nothing : origin)
        full_n = Vector{SVector{D, T}}(undef, n_full)
        expand_boundary_field!(full_n, normals, ghost_index)
        full_g[keep], full_n[keep]
    else
        g_k = iszero(origin) && eltype(eltype(ghosts)) === Float64 ? ghosts[keep] :
            [iszero(ghosts[i]) ? zero(SVector{D, Float64}) : SVector{D, Float64}(ghosts[i]) + origin for i in keep]
        g_k, normals[keep]
    end
    ids_k = eltype(ids) === Int64 ? ids[keep] : Int64[Int64(ids[i]) for i in keep]
    groups_k = eltype(groups) === UInt ? groups[keep] : UInt[UInt(groups[i]) for i in keep]
    return StructArray((;
        Position=pos_k,Velocity=v[keep],Density=rho_k,
        Pressure=pressure_k,
        Acceleration=acc[keep],Type=types[keep],ID=ids_k,
        GroupMarker=groups_k,GhostPoints=ghosts_k,GhostNormals=normals_k,
        Resolution=fill(resolution_level,length(keep)),Spacing=fill(c.dx,length(keep)),Mass=fill(c.m₀,length(keep)),
        Owned=Int8.(owned[keep]),IsBuffer=Int8[types[i] == Fluid && buffer_particle(x[i],local_limits,domain.fine) for i in keep],
        Cells=[CartesianIndex(Int.(cell_coords(position,domain.kernel.H⁻¹))) for position in pos_k]))
end

function solver_resolution_snapshot(domain,region,limits; include_buffers=false,scheme=DualSPHysicsSymplectic(),
        resolution_level::Int8=Int8(domain.fine), pressure=nothing)
    p = domain.particles
    x = Array(p.Position)
    if p.VelRho !== nothing
        vr = Array(p.VelRho)
        v = [entry.vel for entry in vr]
        rho = [entry.rho for entry in vr]
    else
        v = Array(p.Velocity)
        rho = Array(p.Density)
    end
    acc = p.AccRate !== nothing ? [entry.acc for entry in Array(p.AccRate)] : Array(p.Acceleration)
    ghost_index = p.BoundarySlot !== nothing ? Array(p.GhostIndex) : nothing
    return _build_resolution_snapshot(x, v, rho, acc, Array(p.Type), Array(p.ID),
        Array(p.GroupMarker), Array(p.GhostPoints), Array(p.GhostNormals), domain, resolution_host_limits(limits);
        include_buffers, scheme, resolution_level, pressure, ghost_index)
end

struct ResolutionDomainStaging{P,VR,V,R,AR,A,ID,GM,GN,GI}
    position::P
    vel_rho::VR
    velocity::V
    density::R
    acc_rate::AR
    acceleration::A
    type::Vector{ParticleType}
    id::ID
    group_marker::GM
    ghost_points::P
    ghost_normals::GN
    ghost_index::GI
    events::Vector{Int64}
end

struct ResolutionOutputSlot{DS,FR,BD}
    domains::DS
    frames::FR
    body::BD
    event::CuEvent
    memory::Vector{CUDA.HostMemory}
end

function _vr_pinned!(memory::Vector{CUDA.HostMemory}, ::Type{E}, n::Int) where E
    n == 0 && return E[]
    mem = CUDA.alloc(CUDA.HostMemory, n * sizeof(E))
    push!(memory, mem)
    return unsafe_wrap(Array, convert(Ptr{E}, mem), n)
end

function make_resolution_output_slot(domains, limits, floating, ::Val{D}) where D
    memory = CUDA.HostMemory[]
    try
        dst = map(domains) do d
            p = d.particles
            n = length(p)
            pos = _vr_pinned!(memory, eltype(p.Position), n)
            if p.VelRho !== nothing
                vr = _vr_pinned!(memory, eltype(p.VelRho), n)
                vel, rho = nothing, nothing
            else
                vr = nothing
                vel = _vr_pinned!(memory, eltype(p.Velocity), n)
                rho = _vr_pinned!(memory, eltype(p.Density), n)
            end
            if p.AccRate !== nothing
                ar = _vr_pinned!(memory, eltype(p.AccRate), n)
                acc = nothing
            else
                ar = nothing
                acc = _vr_pinned!(memory, eltype(p.Acceleration), n)
            end
            gi = p.BoundarySlot !== nothing ? _vr_pinned!(memory, Int32, length(p.GhostIndex)) : nothing
            ResolutionDomainStaging(
                pos, vr, vel, rho, ar, acc,
                _vr_pinned!(memory, ParticleType, n),
                _vr_pinned!(memory, eltype(p.ID), n),
                _vr_pinned!(memory, eltype(p.GroupMarker), n),
                _vr_pinned!(memory, eltype(p.GhostPoints), length(p.GhostPoints)),
                _vr_pinned!(memory, eltype(p.GhostNormals), length(p.GhostNormals)),
                gi,
                _vr_pinned!(memory, Int64, length(d.events)),
            )
        end
        frames = if limits isa AttachedResolutionLimits
            _vr_pinned!(memory, eltype(limits.frames), length(limits.frames))
        elseif limits isa ResolutionHierarchy && first(limits.pairs) isa AttachedResolutionLimits
            f = first(limits.pairs).frames
            _vr_pinned!(memory, eltype(f), length(f))
        else
            nothing
        end
        body = if floating === nothing
            nothing
        else
            fields = D == 2 ? (:center, :velocity, :angle, :omega, :load_force, :load_torque) :
                (:center, :velocity, :orientation, :omega, :load_force, :load_torque)
            NamedTuple{fields}(map(fields) do name
                src = getproperty(floating, name)
                _vr_pinned!(memory, eltype(src), length(src))
            end)
        end
        return ResolutionOutputSlot(dst, frames, body, CuEvent(CUDA.EVENT_DISABLE_TIMING), memory)
    catch
        foreach(CUDA.free, memory)
        rethrow()
    end
end

function free_resolution_slot!(slot::ResolutionOutputSlot)
    foreach(CUDA.free, slot.memory)
    empty!(slot.memory)
    return nothing
end

function enqueue_resolution_download!(slot::ResolutionOutputSlot, domains, limits, floating)
    for (ds, d) in zip(slot.domains, domains)
        p = d.particles
        SPHCellList.copy_async!(ds.position, p.Position)
        if ds.vel_rho !== nothing
            SPHCellList.copy_async!(ds.vel_rho, p.VelRho)
        else
            SPHCellList.copy_async!(ds.velocity, p.Velocity)
            SPHCellList.copy_async!(ds.density, p.Density)
        end
        if ds.acc_rate !== nothing
            SPHCellList.copy_async!(ds.acc_rate, p.AccRate)
        else
            SPHCellList.copy_async!(ds.acceleration, p.Acceleration)
        end
        SPHCellList.copy_async!(ds.type, p.Type)
        SPHCellList.copy_async!(ds.id, p.ID)
        SPHCellList.copy_async!(ds.group_marker, p.GroupMarker)
        isempty(p.GhostPoints) || SPHCellList.copy_async!(ds.ghost_points, p.GhostPoints)
        isempty(p.GhostNormals) || SPHCellList.copy_async!(ds.ghost_normals, p.GhostNormals)
        if ds.ghost_index !== nothing && !isempty(p.GhostIndex)
            SPHCellList.copy_async!(ds.ghost_index, p.GhostIndex)
        end
        SPHCellList.copy_async!(ds.events, d.events)
    end
    if slot.frames !== nothing
        src_frames = limits isa AttachedResolutionLimits ? limits.frames : first(limits.pairs).frames
        SPHCellList.copy_async!(slot.frames, src_frames)
    end
    if slot.body !== nothing && floating !== nothing
        for (name, buf) in pairs(slot.body)
            SPHCellList.copy_async!(buf, getproperty(floating, name))
        end
    end
    CUDA.record(slot.event)
    return slot
end

function _staged_host_limits(limits, frames)
    limits isa AttachedResolutionLimits && return AttachedResolutionLimits(limits.reference, copy(frames), limits.origin)
    return limits
end

function _staged_hierarchy_levels(h::ResolutionHierarchy, frames)
    if frames === nothing
        return map(resolution_host_limits, h.levels)
    end
    fcopy = copy(frames)
    pairs_host = map(p -> AttachedResolutionLimits(p.reference, fcopy, p.origin), h.pairs)
    n = length(pairs_host) + 1
    return ntuple(i -> ResolutionLevelLimits(i == 1 ? nothing : pairs_host[i-1], i == n ? nothing : pairs_host[i]), n)
end

function snapshot_from_staging(ds::ResolutionDomainStaging, domain, host_limits;
        include_buffers=false, scheme=DualSPHysicsSymplectic(), resolution_level::Int8=Int8(domain.fine))
    v = ds.vel_rho !== nothing ? [entry.vel for entry in ds.vel_rho] : ds.velocity
    rho = ds.vel_rho !== nothing ? [entry.rho for entry in ds.vel_rho] : ds.density
    acc = ds.acc_rate !== nothing ? [entry.acc for entry in ds.acc_rate] : ds.acceleration
    return _build_resolution_snapshot(ds.position, v, rho, acc, ds.type, ds.id,
        ds.group_marker, ds.ghost_points, ds.ghost_normals, domain, host_limits;
        include_buffers, scheme, resolution_level, ghost_index = ds.ghost_index)
end

function _staged_body_copy(body, origin = nothing)
    body === nothing && return nothing
    copied = map(copy, body)
    if origin !== nothing && !iszero(origin)
        D = length(origin)
        return merge(copied, (; center = [SVector{D, Float64}(c) + origin for c in copied.center]))
    end
    return copied
end

function _world_host_springs(f)
    springs = Array(f.springs)
    origin = hasproperty(f, :origin) ? f.origin : nothing
    (origin === nothing || iszero(origin)) && return springs
    D = length(origin)
    return [GPUFloating.DeviceSpring(SVector{D, Float64}(s.anchor) + origin, SVector{D, Float64}(s.offset),
        s.stiffness, s.damping, s.rest_length, s.coulomb_force) for s in springs]
end

function _spring_records_from_state(body_state, springs, starts, nbodies::Int, ::Val{D}) where D
    (body_state === nothing || isempty(springs)) && return NamedTuple[]
    records = NamedTuple[]
    for b in 1:nbodies, j in starts[b]:starts[b+1]-1
        spring = springs[j]
        orientation = D == 2 ? body_state.angle[b] : body_state.orientation[b]
        point = body_state.center[b] + GPUFloating.spring_offset(spring.offset, orientation)
        force, torque = GPUFloating.spring_load(spring, body_state.center[b], body_state.velocity[b], body_state.omega[b], orientation)
        len = sqrt(sum(abs2, point - spring.anchor))
        push!(records, (; body = b, spring = j, anchor = spring.anchor, attachment = point,
            length = len, extension = len - spring.rest_length, force, torque))
    end
    return records
end

function replace_resolution_particles!(destination,source)
    for (name,values) in pairs(components(destination))
        resize!(values,length(source))
        hasproperty(source,name) ? copyto!(values,getproperty(source,name)) : fill!(values,zero(eltype(values)))
    end
    return destination
end

function refresh_resolution_output!(domains,state,interaction; density_diffusion=LinearDensityDiffusion(),viscosity=ArtificialViscosity(),scheme=DualSPHysicsSymplectic())
    # Rebuilds discard derivatives. Evaluate the accepted state once at a frame
    # boundary so acceleration and mDBC wall density are current in host output.
    stop = state.ih[GPUStepState.I_STOP]
    GPUStepState.set_slot!(state.i,state.ih,GPUStepState.I_STOP,0)
    for d in domains
        resident_force_stage!(d,ResolutionStep(state,d,0); density_diffusion,viscosity,scheme,
            include_gravity=Val(!(scheme isa DualSPHysicsSymplectic)),interaction)
    end
    GPUStepState.set_slot!(state.i,state.ih,GPUStepState.I_STOP,stop)
    return nothing
end

function SPHCellList.run_variable_resolution(; SimGeometry,SimMetaData,SimConstants,SimKernel,SimLogger,SimParticles,
        SimViscosity,SimDensityDiffusion,SimTimeStepping,ParticleNormalsPath,SimMeasurements,SimExternalForces,
        SimDamping,SimRotation,SimMotion,ParaviewPressureRange,SimStateSampling=nothing,SimLiveViewer=nothing)
    meta,config = SimMetaData,SimMetaData.VariableResolution
    D = length(eltype(SimParticles.Position))
    T = eltype(SimParticles.Density)
    validate_resolution_solver(meta,SimGeometry,SimParticles,SimViscosity,SimDensityDiffusion,SimTimeStepping,
        SimMeasurements,SimExternalForces,SimRotation,SimMotion)
    SimTimeStepping isa ISPHTimeStepping && return run_variable_resolution_isph(; SimGeometry,SimMetaData,SimConstants,SimKernel,SimLogger,SimParticles,
        SimViscosity,SimDensityDiffusion,SimTimeStepping,ParticleNormalsPath,SimMeasurements,SimExternalForces,
        SimDamping,SimRotation,SimMotion,ParaviewPressureRange,SimStateSampling,SimLiveViewer)
    config.child === nothing || return run_nested_variable_resolution(;SimGeometry,SimMetaData,SimConstants,SimKernel,SimLogger,SimParticles,
        SimViscosity,SimDensityDiffusion,SimTimeStepping,ParticleNormalsPath,SimMeasurements,SimExternalForces,
        SimDamping,SimRotation,SimMotion,ParaviewPressureRange,SimLiveViewer)
    fine_constants,fine_kernel = fine_resolution_parameters(config,SimConstants,SimKernel)
    limits = resolution_limits(config.region,Float64(SimKernel.h),Float64(fine_kernel.h))
    attachment_config = D == 3 ? fixed_resolution_attachment_config(config,SimGeometry,limits,SimKernel) :
        resolution_attachment_config(config,SimGeometry,SimRotation,SimMotion,SimKernel)
    body_marker = attachment_config === nothing ? nothing : attachment_config.marker
    deadlines = resolution_output_deadlines(meta)
    sample_times = SimStateSampling === nothing ? Float64[] : Float64.(SimStateSampling.times)
    isempty(sample_times) || body_marker !== nothing ||
        throw(ArgumentError("independent variable-resolution body sampling requires a fine floating body"))
    resolve_output_variables!(meta)
    damping = prepare_damping(SimDamping,Val(D))
    meta.TimeSteppingMode = SimTimeStepping
    initial_time,initial_steps = meta.TotalTime,meta.Iteration
    cfg = effective_configuration(meta,SimKernel,SimDensityDiffusion,SimViscosity;particle_count=length(SimParticles))
    batch_steps = cfg.effective.max_steps_per_sync
    use_graphs = cfg.effective.use_graph
    async_output = cfg.effective.async_output
    mdbc = mdbc_launch_shape(meta, 1)
    interaction = (; force = (; threads = cfg.effective.interaction_threads,
                                always_inline = meta.GPUInteractionAlwaysInline,
                                fastmath = cfg.effective.interaction_fastmath,
                                fuse_reference_forces = cfg.effective.force_fusion),
        mdbc = (; threads = mdbc.threads, lanes = Val(mdbc.lanes)))
    density_diffusion = SimDensityDiffusion
    viscosity = SimViscosity
    scheme = SimTimeStepping
    boundary_mode = typeof(meta).parameters[5]()
    LOGGER.start_runtime!(SimLogger,initial_time)
    timer = meta.HourGlass
    output,history,floating_history,spring_history = nothing,nothing,nothing,nothing
    status = "failed"
    frames,write_seconds = 0,0.0
    times,files = Float64[],String[]
    snapshots = nothing
    staging_slots = ResolutionOutputSlot[]
    free_slots = nothing
    jobs = nothing
    writer = nothing
    writer_error = Ref{Any}(nothing)
    latest_snapshots = Ref{Any}(nothing)
    latest_grid_cells = Ref{Int}(0)
    write_seconds_ref = Ref{Float64}(0.0)
    host_springs = nothing
    host_spring_starts = nothing
    host_nbodies = 0
    local state,coarse,fine,domains,frame,vr_gpu_buffers
    history_path = joinpath(meta.SaveLocation,meta.SimulationName*"_History.csv")
    store_log = typeof(meta).parameters[6] === StoreLog
    try
        @timeit timer "00 Initialization" begin
            coarse_geometry = resolution_geometry(SimParticles,T; normals_path=ParticleNormalsPath,spacing=SimConstants.dx)
            if config.follow !== nothing
                filter!(g -> g.GroupMarker != config.follow,coarse_geometry)
            end
            reserves = map((SimConstants,fine_constants),(false,true)) do c,is_fine
                config.particle_reserve === nothing || return config.particle_reserve
                if D == 2
                    return max(1024,ceil(Int,2prod(limits.fine_outer_hi-limits.fine_outer_lo)/c.dx^2))
                end
                return max(1024,2length(interface_points(limits,is_fine,Float64(c.dx)).points))
            end
            standard = !(scheme isa DualSPHysicsSymplectic)
            shifting = typeof(meta).parameters[3] === PlanarShifting
            prescribed_system = attachment_config === nothing ? nothing : attachment_config.boundary_motion
            x_reach = cfg.effective.x_cell_subdivision
            partitioned = cfg.effective.partitioned_cell_list
            pack_vel_rho = cfg.effective.pack_vel_rho
            use_ghost_cache = !(boundary_mode isa NoMDBC) && !(boundary_mode isa SalihBC)
            use_origin_shift = cfg.effective.origin_shift
            vr_pos_type = cfg.effective.position_type
            compact = cfg.effective.compact_buffers
            coarse_origin = resolution_coarse_origin(coarse_geometry, config.region, use_origin_shift)
            fine_origin = resolution_box_origin(config.region, use_origin_shift)
            coarse = make_resolution_domain(coarse_geometry,SimConstants,SimKernel,limits,false,reserves[1];
                resident=true,standard,pairwise_timestep=standard && !meta.GPULegacyTimestep,shifting,boundary_mode,
                prescribed_system,x_reach,partitioned,pack_vel_rho,use_ghost_cache,
                position_type=vr_pos_type,origin=coarse_origin,compact,
                fluid_wall_normals=boundary_mode isa SalihBC && SimViscosity isa Union{Laminar,LaminarSPS})
            fine = make_resolution_domain(config.fine_geometry,fine_constants,fine_kernel,limits,true,reserves[2];
                resident=true,standard,pairwise_timestep=standard && !meta.GPULegacyTimestep,shifting,boundary_mode,
                attachment_config,prescribed_system,time=initial_time,x_reach,partitioned,pack_vel_rho,use_ghost_cache,
                position_type=vr_pos_type,origin=fine_origin,compact,
                fluid_wall_normals=boundary_mode isa SalihBC && SimViscosity isa Union{Laminar,LaminarSPS})
            if config.follow !== nothing
                limits = AttachedResolutionLimits(limits,CuArray(fill(identity_resolution_pose(),2)))
            end
            domains = (coarse,fine)
            for d in (domains...,coarse.predictor,fine.predictor)
                d.cells.max_cells = meta.GPUMaxCells
                d.cells.deterministic = meta.GPUDeterministicSort
            end
            state = GPUStepState.StepState{Float64}(;time=initial_time,iteration=initial_steps)
            initialize_resolution_attachment!(fine,limits,state)
            for d in domains
                place_resolution_prescribed!(d,ResolutionStep(state,d,0),0.0)
            end
            foreach(d -> retire_particles!(d,limits),domains)
            initialize_resident_domains!(domains;state)
            exchange_buffers!(coarse,fine,limits)
            exchange_buffers!(fine,coarse,limits)
            initialize_resolution_numerics!(domains,state,scheme;density_diffusion,viscosity,interaction)
            prepare_resolution_graph!(domains,limits,state;batch_steps,use_graphs,density_diffusion,viscosity,scheme,damping,interaction)
            state.configuration = cfg
            refresh_resolution_output!(domains,state,interaction; density_diffusion,viscosity,scheme)
            snapshots = map(d -> solver_resolution_snapshot(d,config.region,limits;include_buffers=config.include_buffers,scheme),domains)
            latest_snapshots[] = snapshots
            frame = vcat(snapshots...)
            replace_resolution_particles!(SimParticles,frame)
            floating_dev = fine.attachment === nothing ? nothing : fine.attachment.floating
            body = floating_dev === nothing ? nothing : floating_state(floating_dev)
            output = SetupVTKOutput(meta,frame,SimKernel,D;constants=SimConstants,damping,variable_count=true,
                floating_state=body,floating_markers=body === nothing ? Int[] : [body_marker])
            history = open(history_path,"w")
            println(history,"time,iteration,coarse_fluid,fine_fluid,represented_fluid_mass,coarse_created,fine_created,coarse_retired,fine_retired,coarse_excluded,fine_excluded,coarse_nonfinite,fine_nonfinite")
            if floating_dev !== nothing
                floating_history = open(joinpath(meta.SaveLocation,meta.SimulationName*"_Floating.csv"),"w")
                header = D == 2 ? "Time,Body,GroupMarker,Center:0,Center:1,Velocity:0,Velocity:1,Angle,Omega,Force:0,Force:1,Torque" :
                    "Time,Body,GroupMarker,Center:0,Center:1,Center:2,Velocity:0,Velocity:1,Velocity:2,Orientation:0,Orientation:1,Orientation:2,Orientation:3,Omega:0,Omega:1,Omega:2,Force:0,Force:1,Force:2,Torque:0,Torque:1,Torque:2"
                println(floating_history,header)
                if D == 2 && !isempty(floating_dev.springs)
                    spring_history = open(joinpath(meta.SaveLocation,meta.SimulationName*"_Springs.csv"),"w")
                    println(spring_history,"Time,Body,Spring,Anchor:0,Anchor:1,Attachment:0,Attachment:1,Length,Extension,Force:0,Force:1,Torque")
                    host_springs = _world_host_springs(floating_dev)
                    host_spring_starts = Array(floating_dev.spring_starts)
                    host_nbodies = Int(floating_dev.nbodies)
                end
            end
            if async_output
                nslots = SPHCellList.OUTPUT_STAGING_FRAMES
                free_slots = Channel{ResolutionOutputSlot}(nslots)
                jobs = Channel{Any}(max(nslots, 8))
                for _ in 1:nslots
                    slot = make_resolution_output_slot(domains,limits,floating_dev,Val(D))
                    push!(staging_slots,slot)
                    put!(free_slots,slot)
                end
            end
            vr_gpu_buffers = (;
                particles=(coarse.particles,fine.particles,coarse.predictor.particles,fine.predictor.particles),
                support=(coarse.support,fine.support,coarse.predictor.support,fine.predictor.support),
                cells=(coarse.cells,fine.cells,coarse.predictor.cells,fine.predictor.cells),
                auxiliary=(coarse,fine,state.f,state.i),
            )
            if store_log
                log_effective_configuration(SimLogger,state.configuration;phase="variable-resolution startup")
                LOGGER.InitializeLogger(SimLogger,SimConstants,meta,SimKernel,SimViscosity,SimDensityDiffusion,
                    [coarse_geometry;config.fine_geometry],SimParticles;
                    gpu_buffers=vr_gpu_buffers)
                log_line(SimLogger,"Variable resolution: ratio=$(config.region.ratio), coarse/fine spacing=$(SimConstants.dx)/$(fine_constants.dx)")
                config.follow === nothing || log_line(SimLogger,"Refinement follows body GroupMarker=$(config.follow); fine-domain body forces and GPU rigid transforms")
                log_line(SimLogger,"Resolution pool capacities (coarse/fine): $(length(coarse.particles))/$(length(fine.particles)); includes dormant creation reserves")
            end
            if SimLiveViewer !== nothing
                begin_simulation!(SimLiveViewer, [coarse_geometry;config.fine_geometry], meta, SimConstants, SimKernel,
                    frame, SimViscosity, SimDensityDiffusion, SimTimeStepping;
                    configuration=state.configuration, gpu_buffers=vr_gpu_buffers,
                    damping, paraview_pressure_range=ParaviewPressureRange,
                    initial_floating=body, floating_markers=body === nothing ? Int[] : Int[body_marker],
                    output_vars=output.variable_names)
                wait_for_live_step!(SimLiveViewer) || throw(LiveRunCancelled())
            end
            CUDA.synchronize()
        end
        function write_body!(body, t)
            orientation = D == 2 ? (body.angle[1],body.omega[1]) : (body.orientation[1]...,body.omega[1]...)
            torque = D == 2 ? (body.load_torque[1],) : Tuple(body.load_torque[1])
            println(floating_history,join((t,1,body_marker,body.center[1]...,body.velocity[1]...,
                orientation...,body.load_force[1]...,torque...),','))
            flush(floating_history)
        end
        function write_frame_data!(counter, t, iter, events, cur_snapshots, body, write_body_flag; replace_frame::Bool=true, dt::Float64=Float64(meta.CurrentTimeStep))
            started = time_ns()
            all(e -> e[4] == 0,events) || error("Non-finite variable-resolution particle state at t=$t")
            if replace_frame
                replace_resolution_particles!(frame,vcat(cur_snapshots...))
            end
            latest_snapshots[] = cur_snapshots
            output.save_particles(counter,t;body_state=body)
            grid_cells = nothing
            if meta.ExportGridCells
                cells = occupied_cells_host(frame.Position,SimKernel.H⁻¹)
                output.save_grid(counter,cells,frame,t)
                latest_grid_cells[] = length(cells)
                grid_cells = cells
            end
            if SimLiveViewer !== nothing && counter > 1
                wall_t = LOGGER.elapsed_wall_time(SimLogger)
                publish_host_frame!(SimLiveViewer, frame;
                    frame_index=counter, iteration=iter, sim_time=Float64(t),
                    dt=dt, wall_time=wall_t, grid_cells=grid_cells)
                exec_path = state.graph_batches > 0 ? (state.direct_batches > 0 ? :mixed : :cuda_graph) : :direct
                publish_telemetry!(SimLiveViewer;
                    frame=counter, iteration=iter, sim_time=Float64(t),
                    dt=dt, wall_time=wall_t,
                    cell_list_rebuilds=coarse.cells.nrebuilds+fine.cells.nrebuilds+coarse.predictor.cells.nrebuilds+fine.predictor.cells.nrebuilds,
                    grid_dims=Tuple(coarse.cells.grid.dims),
                    frozen_particles=coarse.cells.frozen_total+fine.cells.frozen_total,
                    readbacks=state.readbacks, captured_graphs=length(state.graphs),
                    execution_path=exec_path, floating_state=body,
                    floating_markers=body === nothing ? Int[] : Int[body_marker])
            end
            counts = map(s -> count(==(Fluid),s.Type),cur_snapshots)
            mass = sum(frame.Mass[i] for i in eachindex(frame.Type) if frame.Type[i] == Fluid && frame.Owned[i] == 1;init=0.0)
            println(history,join((t,iter,counts...,mass,events[1][1],events[2][1],events[1][2],events[2][2],events[1][3],events[2][3],events[1][4],events[2][4]),','))
            flush(history)
            if floating_history !== nothing && write_body_flag
                write_body!(body, t)
            end
            if spring_history !== nothing
                for spring in _spring_records_from_state(body, host_springs, host_spring_starts, host_nbodies, Val(D))
                    println(spring_history,join((t,spring.body,spring.spring,spring.anchor...,
                        spring.attachment...,spring.length,spring.extension,spring.force...,spring.torque),','))
                end
                flush(spring_history)
            end
            push!(times,t)
            if !meta.ExportSingleVTKHDF
                push!(files,meta.SimulationName*"_"*lpad(string(counter),6,'0')*".vtkhdf")
                open(joinpath(meta.SaveLocation,meta.SimulationName*".vtkhdf.series"),"w") do io
                    println(io,"{\"file-series-version\": \"1.0\", \"files\": [")
                    for i in eachindex(files)
                        println(io,"{\"name\": \"",files[i],"\", \"time\": ",times[i],"}",i == length(files) ? "" : ",")
                    end
                    println(io,"]}")
                end
            end
            write_seconds_ref[] += (time_ns()-started)/1e9
            return nothing
        end
        function write_frame_sync!(; initial=false)
            @timeit timer "13 Output Frame" begin
                events = map(d -> Array(d.events),domains)
                if !initial
                    refresh_resolution_output!(domains,state,interaction; density_diffusion,viscosity,scheme)
                    snapshots = map(d -> solver_resolution_snapshot(d,config.region,limits;include_buffers=config.include_buffers,scheme),domains)
                end
                meta.OutputIterationCounter = frames+1
                floating_dev = fine.attachment === nothing ? nothing : fine.attachment.floating
                body = floating_dev === nothing ? nothing : floating_state(floating_dev)
                write_body_flag = isempty(sample_times) || initial || meta.TotalTime in sample_times
                write_frame_data!(meta.OutputIterationCounter,meta.TotalTime,meta.Iteration,events,snapshots,body,write_body_flag;replace_frame=!initial)
                if meta.ExportGridCells
                    meta.IndexCounter = latest_grid_cells[]
                end
                store_log && LogStep(SimLogger,meta,timer)
                meta.StepsTakenForLastOutput = meta.Iteration
                frames += 1
            end
            return nothing
        end
        write_frame_sync!(;initial=true)
        if async_output
            writer = SPHCellList.spawn_writer() do
                try
                    for job in jobs
                        if job.kind === :body
                            write_body!(job.body, job.time)
                        else
                            slot = job.slot
                            try
                                CUDA.synchronize(slot.event)
                                events = map(ds -> copy(ds.events), slot.domains)
                                h_limits = _staged_host_limits(limits, slot.frames)
                                cur_snaps = map((ds, d) -> snapshot_from_staging(ds, d, h_limits;
                                    include_buffers=config.include_buffers, scheme), slot.domains, domains)
                                body_origin = fine.attachment === nothing || fine.attachment.floating === nothing ? nothing : fine.attachment.floating.origin
                                body_snap = _staged_body_copy(slot.body, body_origin)
                                write_frame_data!(job.counter, job.time, job.iteration, events, cur_snaps, body_snap, job.write_body; dt=job.dt)
                            finally
                                isopen(free_slots) && put!(free_slots, slot)
                            end
                        end
                    end
                catch err
                    writer_error[] = err
                    close(free_slots)
                    rethrow()
                end
            end
        end
        for deadline in sort!(union(deadlines,sample_times))
            # Keep cancellation on the solver task so pending frame writes can drain.
            if SimLiveViewer !== nothing && !wait_for_live_step!(SimLiveViewer)
                throw(LiveRunCancelled())
            end
            GPUStepState.output_time_reached(meta.TotalTime,deadline,meta.GPUClipTimeStepToOutput) && continue
            @timeit timer "03 Launch Steps" advance_resolution!(domains,limits,state,deadline;
                batch_steps,use_graphs,clip_timestep=meta.GPUClipTimeStepToOutput,density_diffusion,viscosity,scheme,damping,interaction)
            meta.TotalTime,meta.Iteration,meta.CurrentTimeStep = state.fh[2],Int(state.ih[3]),T(state.fh[1])
            if deadline in deadlines
                if async_output
                    @timeit timer "13 Output Frame" begin
                        writer_error[] === nothing || throw(writer_error[])
                        slot = try
                            take!(free_slots)
                        catch
                            writer_error[] !== nothing && throw(writer_error[])
                            rethrow()
                        end
                        refresh_resolution_output!(domains,state,interaction; density_diffusion,viscosity,scheme)
                        floating_dev = fine.attachment === nothing ? nothing : fine.attachment.floating
                        enqueue_resolution_download!(slot,domains,limits,floating_dev)
                        frames += 1
                        meta.OutputIterationCounter = frames
                        store_log && LogStep(SimLogger,meta,timer)
                        meta.StepsTakenForLastOutput = meta.Iteration
                        write_body_flag = isempty(sample_times) || meta.TotalTime in sample_times
                        put!(jobs,(; kind=:frame, slot, counter=frames, time=meta.TotalTime, iteration=meta.Iteration, dt=Float64(meta.CurrentTimeStep), write_body=write_body_flag))
                    end
                else
                    write_frame_sync!()
                end
            elseif floating_history !== nothing
                body_now = floating_state(fine.attachment.floating)
                if async_output
                    writer_error[] === nothing || throw(writer_error[])
                    put!(jobs,(; kind=:body, time=meta.TotalTime, body=body_now))
                else
                    write_body!(body_now, meta.TotalTime)
                end
            end
        end
        if writer !== nothing
            close(jobs)
            wait(writer)
            writer = nothing
            snapshots = latest_snapshots[]
            if meta.ExportGridCells
                meta.IndexCounter = latest_grid_cells[]
            end
        end
        write_seconds = write_seconds_ref[]
        sync_resolution_counters!(domains)
        replace_resolution_particles!(SimParticles,frame)
        status = "finished"
    catch failure
        if writer !== nothing
            try
                isopen(jobs) && close(jobs)
                wait(writer)
            catch
            end
            writer = nothing
        end
        if failure isa Union{InterruptException, LiveRunCancelled} && output !== nothing && snapshots !== nothing
            GPUStepState.readback!(state)
            meta.TotalTime,meta.Iteration,meta.CurrentTimeStep = state.fh[2],Int(state.ih[3]),T(state.fh[1])
            sync_resolution_counters!(domains)
            snapshots = map(d -> solver_resolution_snapshot(d,config.region,limits;include_buffers=config.include_buffers,scheme),domains)
            replace_resolution_particles!(SimParticles,vcat(snapshots...))
            status = failure isa LiveRunCancelled ? "cancelled" : "interrupted"
        else
            store_log && log_line(SimLogger,"Simulation error: "*sprint(showerror,failure))
            rethrow()
        end
    finally
        if writer !== nothing
            try
                isopen(jobs) && close(jobs)
                wait(writer)
            catch
            end
        end
        foreach(free_resolution_slot!, staging_slots)
        empty!(staging_slots)
        try
            try
                output === nothing || output.close_files()
            finally
                try
                    history === nothing || close(history)
                finally
                    try
                        floating_history === nothing || close(floating_history)
                    finally
                        spring_history === nothing || close(spring_history)
                    end
                end
            end
        catch
            status = "failed"
            rethrow()
        finally
            if store_log
                if @isdefined(state)
                    log_effective_configuration(SimLogger,configuration_snapshot(state);phase="variable-resolution final",to_console=false)
                end
                LogFinal(SimLogger,timer;status)
                close(SimLogger.LoggerIo)
                AutoOpenLogFile(SimLogger,meta)
            end
        end
    end
    elapsed = LOGGER.elapsed_wall_time(SimLogger)
    steps,simulated = meta.Iteration-initial_steps,meta.TotalTime-initial_time
    configuration = configuration_snapshot(state)
    body_state = fine.attachment === nothing || fine.attachment.floating === nothing ? nothing : floating_state(fine.attachment.floating)
    springs = fine.attachment === nothing || fine.attachment.floating === nothing ? NamedTuple[] : floating_spring_state(fine.attachment.floating)
    region_pose = limits isa AttachedResolutionLimits ? first(Array(limits.frames)) : identity_resolution_pose(Val(D))
    final_state = (;particles=SimParticles,floating=body_state,time=meta.TotalTime,iteration=meta.Iteration,
        timestep=meta.CurrentTimeStep,complete=status == "finished",resolution=(;coarse=snapshots[1],fine=snapshots[2]),resolution_pose=region_pose,springs)
    performance = (;steps,simulated_time=simulated,wall_time_seconds=elapsed,mean_timestep=steps > 0 ? simulated/steps : NaN,
        milliseconds_per_step=steps > 0 ? 1e3elapsed/steps : NaN,mparticle_steps_per_second=NaN,
        output_write_seconds=write_seconds,phase_timings=copy(timer),phase_timings_synchronized=meta.GPUSyncTimers)
    cells = (coarse.cells,fine.cells,coarse.predictor.cells,fine.predictor.cells)
    diagnostics = (;particle_count=length(SimParticles),output_frames=frames,cell_list_rebuilds=sum(c.nrebuilds for c in cells),
        grid_dims=(;coarse=Tuple(coarse.cells.grid.dims),fine=Tuple(fine.cells.grid.dims)),
        periodic_source_rebuilds=0,periodic_source_count=0,frozen_particles=0,
        step_state_readbacks=state.readbacks,grid_status_readbacks=sum(c.grid_status_readbacks for c in cells),
        capacity_growths=sum(c.capacity_growths for c in cells),bbox_host_readbacks=sum(c.bbox_host_readbacks for c in cells),
        captured_graphs=length(state.graphs),resolution=(;coarse_particles=length(snapshots[1]),fine_particles=length(snapshots[2]),
            capacities=(length(coarse.particles),length(fine.particles)),
            dormant_slots=(coarse.cells.frozen_total,fine.cells.frozen_total),
            events=map(d -> Array(d.events),domains),history_path))
    AutoOpenParaview(meta,SimConstants,meta.OutputVariables;pressure_range=ParaviewPressureRange,show_damping=!isempty(damping))
    AutoOpenLiveViewer(meta; viewer = SimLiveViewer)
    result = SimulationResult(final_state,performance,diagnostics,status == "finished" ? :completed : Symbol(status),configuration)
    if SimLiveViewer !== nothing
        end_simulation!(SimLiveViewer, status == "finished" ? "completed" : status,
            SimParticles, performance, diagnostics, configuration, vr_gpu_buffers, nothing;
            final_time=Float64(meta.TotalTime), final_iteration=Int(meta.Iteration),
            final_dt=Float64(meta.CurrentTimeStep), final_frame=Int(frames))
    end
    return result
end
