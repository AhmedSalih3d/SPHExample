# Included in SPHCellList.jl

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
    active_walls::Any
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
            read_periodic_invalid(images) == Int32(0) || throw(ArgumentError("Invalid periodic force source; rebuild the source grid before evaluating this state"))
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
    bm_icfg = icfg.boundary_mode
    use_aw_icfg = use_partitioned && images === nothing && open_boundary === nothing && cl.periodicity === nothing &&
        (bm_icfg isa SalihBC || bm_icfg isa Union{NoMDBC, SimpleMDBC})
    aw_sub, aw_cap = use_aw_icfg ? GPUKernels.active_wall_subset(get(ctx, :active_walls, nothing)) : (nothing, 0)
    icfg.active_walls = aw_sub; icfg.wall_launch_cap = aw_cap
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
    is_pred_cp = !cleaning_half && !get(ctx, :SingleNeighbor, false)
    can_fuse_stage_extras = can_fuse_cp && provides_density_gradient(cp_state, step; is_predictor = is_pred_cp)
    if SimDensityDiffusion isa AntuonoDensityDiffusion
        sup.DensityGradient !== nothing ||
            throw(ArgumentError("AntuonoDensityDiffusion requires DensityGradient support arrays; allocate support with antuono_diffusion = true."))
        frozen_gradient = SimDensityDiffusion.frozen && get(ctx, :rk4_state, nothing) === nothing
        if can_fuse_stage_extras && (!frozen_gradient || cleaning_half || refresh_density_gradient)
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
        cp_fwn = (can_fuse_stage_extras && cp_periodicity === nothing &&
                  icfg.boundary_data !== nothing && hasproperty(icfg.boundary_data, :fluid_wall_normals)) ?
            icfg.boundary_data.fluid_wall_normals : nothing
        cp_apply, cp_commit = launch_conservative_pressure_pre_interaction!(
            cp_state, icfg.Position, icfg.Density, icfg.ParticleType,
            icfg.CellStart, cp_periodicity isa GPUKernels.TorusSearch ? nothing : icfg.wall_cell_start, icfg.grid, icfg.SimKernel, icfg.SimConstants, icfg.n_fluid;
            boundary_data = icfg.boundary_data, Velocity = icfg.Velocity, Pressure = icfg.pressure,
            InvDensity = icfg.inverse_density, CellID = icfg.CellID,
            WallRowMask = icfg.wall_row_mask, vel_rho = icfg.vel_rho, cell_overflow = icfg.cell_overflow,
            spherical_row_clip = cp_sph_clip,
            is_predictor = is_pred_cp,
            step = icfg.step, periodicity = cp_periodicity, pmass = cp_pmass, constrain_volume,
            density_gradient = cp_density_gradient,
            fluid_wall_normals = cp_fwn)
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

function refresh_active_walls_ctx!(@nospecialize(ctx))
    aw = get(ctx, :active_walls, nothing)
    aw === nothing && return false
    (; gpu, cl, sup, SimKernel, SimConstants) = ctx
    (cl.partitioned && cl.periodicity === nothing && !is_sparse(cl) &&
     get(ctx, :open_boundary, nothing) === nothing && cl.n_fluid > 0) || return false
    boundary_mode = get(ctx, :boundary_mode, NoMDBC())
    wall_reset_mode = if boundary_mode isa SalihBC
        :salih
    elseif boundary_mode isa Union{NoMDBC, SimpleMDBC}
        :simple_or_dbc
    else
        :none
    end
    ghost_reset_mode = if boundary_mode isa SalihBC
        :none
    elseif boundary_mode isa ClonedPressureBoundary
        :updated_mdbc
    elseif boundary_mode isa SimpleMDBC
        :simple_mdbc
    else
        :none
    end
    use_vr = get(ctx, :use_vel_rho, has_canonical_vel_rho(gpu))
    changed = GPUKernels.refresh_active_walls!(
        aw, gpu.Position, gpu.Type, gpu.CellID, cl.CellStart, cl.n_fluid_dev,
        cl.n_fluid, length(gpu), kernel_grid(cl), SimKernel, SimConstants, cl.scan_ws;
        GhostPoints = gpu.GhostPoints, GhostNormals = gpu.GhostNormals, GhostIndex = gpu.GhostIndex,
        compact_ghosts = Val(gpu.BoundarySlot !== nothing),
        ghost_cache = get(ctx, :ghost_cache, nothing),
        Density = gpu.Density, Velocity = gpu.Velocity,
        vel_rho = use_vr ? accepted_vel_rho(gpu) : nothing,
        InvDensity = sup.InvDensity, Pressure = sup.Pressure,
        Density_half = predictor_density(sup, gpu),
        vel_rho_half = use_vr ? predictor_vel_rho(sup, gpu) : nothing,
        InvDensity_half = sup.InvDensityₙ⁺, Pressure_half = sup.Pressureₙ⁺,
        dρdtI = sup.dρdtI, boundary_data = sup.boundary_data,
        wall_reset_mode, ghost_reset_mode,
        rebuild_limit = get(ctx, :rebuild_limit, SimKernel.h),
    )
    if changed
        cl.generation += 1
    end
    return changed
end

@inline function _cp_fuses_fluid_wall_normals(@nospecialize(ctx), @nospecialize(step), cleaning_half::Bool)
    cp_state = get(ctx, :conservative_pressure, nothing)
    cp_state === nothing && return false
    (; cl, sup, SimViscosity) = ctx
    (cl.partitioned && sup.PeriodicImages === nothing && get(ctx, :open_boundary, nothing) === nothing &&
     cl.periodicity === nothing && cl.n_fluid >= 0 && wall_cell_start(cl) !== nothing &&
     sup.FreeSurfaceMasks === nothing && sup.boundary_data !== nothing &&
     hasproperty(sup.boundary_data, :fluid_wall_normals)) || return false
    nu0_cp = hasproperty(SimViscosity, :ν₀) ? SimViscosity.ν₀ : 0.0
    (!cp_state.cfg.apply_to_density &&
     !(cp_state.cfg.conservative_viscosity > zero(cp_state.cfg.conservative_viscosity) && nu0_cp > 0)) || return false
    is_pred_cp = !cleaning_half && !get(ctx, :SingleNeighbor, false)
    return provides_density_gradient(cp_state, step; is_predictor = is_pred_cp)
end

function enqueue_boundary_correction!(@nospecialize(ctx), @nospecialize(step), half::Bool;
                                      prepared::Bool = false, @nospecialize(stage_override = nothing),
                                      fraction::Float64 = half ? 0.5 : 0.0,
                                      coefficient_slot::Int = half ? 2 : 1,
                                      skip_fluid_wall_normals::Bool = false)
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
    aw_ctx = (cl.partitioned && cl.periodicity === nothing && !is_sparse(cl) && get(ctx, :open_boundary, nothing) === nothing) ?
        get(ctx, :active_walls, nothing) : nothing
    aw_walls, aw_wall_cap = GPUKernels.active_wall_subset(aw_ctx)
    aw_ghosts, aw_ghost_cap = GPUKernels.active_ghost_subset(aw_ctx)
    if boundary_mode isa SalihBC
        salih_owners = (isempty(gpu.GhostIndex) && sup.boundary_data !== nothing &&
                        sup.boundary_data.slots isa GPUKernels.PartitionedWallSlots) ?
            GPUKernels.PartitionedWallOwners(sup.boundary_data.slots.n_fluid,
                Int32(length(gpu) - Int(sup.boundary_data.slots.n_fluid))) :
            gpu.GhostIndex
        if !skip_fluid_wall_normals
            GPUKernels.launch_fluid_wall_normals!(sup.boundary_data, position, gpu.Type, gpu.CellID,
                cl.partitioned ? wall_cell_start(cl) : cl.CellStart, kernel_grid(cl), step, SimKernel;
                wall_row_mask = wall_row_mask(cl), periodicity = cl.periodicity, periodic_bounds = periodic_bounds(sup),
                n_fluid = cl.partitioned && get(ctx, :open_boundary, nothing) === nothing && cl.n_fluid >= 0 ? cl.n_fluid : nothing)
        end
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
            fluid_only, vel_rho, cell_overflow, spherical_row_clip,
            external_forces = get(ctx, :external_forces, ()),
            active_walls = aw_walls, launch_cap = aw_wall_cap)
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
            fluid_only, vel_rho, cell_overflow, spherical_row_clip, ghost_cache, hybrid_ghost_cache, l2_policy, wall_dispatch,
            active_ghosts = aw_ghosts, ghost_launch_cap = aw_ghost_cap)
    else
        launch_mdbc!(density, position, gpu.GhostPoints, gpu.GhostIndex, gpu.Type,
            cl.CellStart, kernel_grid(cl), step, SimKernel, SimConstants; threads, lanes, pos_cells = pairs,
            ghost_normals = gpu.GhostNormals,
            floating_pose = floating_mdbc_pose(ctx, half),
            compact_ghosts = Val(gpu.BoundarySlot !== nothing), inverse_density = inv_density,
            pressure = pressure_cache, periodicity = cl.periodicity, periodic_bounds = periodic_bounds(sup),
            reset_dry = Val(get(ctx,:open_boundary,nothing) !== nothing && ctx.open_boundary.configuration isa ImpingingJet),
            fluid_only, vel_rho, Velocity = velocity, cell_overflow, spherical_row_clip, ghost_cache, hybrid_ghost_cache, l2_policy, wall_dispatch,
            active_ghosts = aw_ghosts, ghost_launch_cap = aw_ghost_cap)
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
        @phase HourGlass mdbc_name timed enqueue_boundary_correction!(ctx, step, false;
            prepared = prepared_forces,
            skip_fluid_wall_normals = _cp_fuses_fluid_wall_normals(ctx, step, false))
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
            enqueue_boundary_correction!(ctx, state, true; prepared = true,
                skip_fluid_wall_normals = _cp_fuses_fluid_wall_normals(ctx, state, true))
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

