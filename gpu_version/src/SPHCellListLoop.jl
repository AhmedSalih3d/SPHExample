# Included in SPHCellList.jl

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
    ghost_cache::Any; active_walls::Any; wall_dispatch::Any; l2_policy::Any; rk4_state::Any; isph_state::Any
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
                        ghost_cache = nothing, active_walls = nothing, wall_dispatch = nothing, l2_policy = nothing, rk4_state = nothing,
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
    a.stationary_walls = stationary_walls; a.ghost_cache = ghost_cache; a.active_walls = active_walls; a.wall_dispatch = wall_dispatch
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
            cl.n_fluid = GPUCellGrid.read_n_fluid(cl)
        end
        if 0 <= cl.n_fluid < length(gpu)
            wall_range = (cl.n_fluid + 1):length(gpu)
            !isempty(gpu.Acceleration) && fill!(view(gpu.Acceleration, wall_range), zero(eltype(gpu.Acceleration)))
            !isempty(sup.dρdtI) && fill!(view(sup.dρdtI, wall_range), zero(eltype(sup.dρdtI)))
            !isempty(sup.∇Cᵢ) && fill!(view(sup.∇Cᵢ, wall_range), zero(eltype(sup.∇Cᵢ)))
        end
    end
    refresh_ghost_query_cache!(ghost_cache, gpu, cl, sup, SimKernel)
    if refresh_active_walls_ctx!(ctx) && cl.generation != generation
        invalidate_graphs!(state)
        generation = cl.generation
    end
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
        if sup.PeriodicImages !== nothing && read_periodic_invalid(sup.PeriodicImages) == Int32(2)
            needed = read_periodic_count(sup.PeriodicImages)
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
            if imgs !== nothing && read_periodic_invalid(imgs) == Int32(2)
                needed = read_periodic_count(imgs)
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
       stationary_walls, ghost_cache, active_walls, wall_dispatch, l2_policy, rk4_state, isph_state) = a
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
        st = isph_state === nothing ? allocate_isph_state(gpu, SimViscosity; shifting = do_shift,
            reorder_scratch = cl.ReorderScratch, compact = SimMetaData.GPUCompactBuffers) : isph_state
        return isph_simulation_loop!(SimViscosity, SimKernel, SimMetaData, SimConstants,
            gpu, cl, sup, motion, rotation, floating, external_forces, damping,
            state, st; open_boundary, logger, diagnostics, sample_deadline, active_walls)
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
        particle_count = length(gpu), conservative_pressure = conservative_pressure !== nothing)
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
    ctx.active_walls = active_walls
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
        if active_walls !== nothing && cl.nrebuilds > 0
            refresh_active_walls_ctx!(ctx)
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

