function nested_resolution_plan(config,constants,kernel)
    configs,cs,ks = VariableResolutionConfig[config],[constants],[kernel]
    current = config
    while true
        c,k = fine_resolution_parameters(current,last(cs),last(ks))
        push!(cs,c); push!(ks,k)
        current.child === nothing && break
        current = current.child
        push!(configs,current)
    end
    length(cs) <= 128 || throw(ArgumentError("Resolution output supports at most 128 nested levels"))
    references = Tuple(resolution_limits(c.region,Float64(ks[i].h),Float64(ks[i+1].h)) for (i,c) in enumerate(configs))
    for i in 2:length(references)
        parent,child = references[i-1],references[i]
        all(child.fine_outer_lo .- ks[i].H .> parent.fine_inner_lo) &&
            all(child.fine_outer_hi .+ ks[i].H .< parent.fine_inner_hi) ||
            throw(ArgumentError("nested refinement buffers need one parent-level support radius of clearance inside the parent owned rectangle"))
    end
    return (;configs=Tuple(configs),constants=Tuple(cs),kernels=Tuple(ks),references)
end

function hierarchy_snapshots(domains,h,config,scheme)
    return map(eachindex(domains)) do i
        snapshot = solver_resolution_snapshot(domains[i],config.region,h.levels[i];include_buffers=config.include_buffers,scheme)
        snapshot.Resolution .= Int8(i-1)
        snapshot
    end |> Tuple
end

function run_nested_variable_resolution(;SimGeometry,SimMetaData,SimConstants,SimKernel,SimLogger,SimParticles,
        SimViscosity,SimDensityDiffusion,SimTimeStepping,ParticleNormalsPath,SimMeasurements,SimExternalForces,
        SimDamping,SimRotation,SimMotion,ParaviewPressureRange,SimLiveViewer=nothing)
    meta,config = SimMetaData,SimMetaData.VariableResolution
    validate_resolution_solver(meta,SimGeometry,SimParticles,SimViscosity,SimDensityDiffusion,SimTimeStepping,
        SimMeasurements,SimExternalForces,SimRotation,SimMotion)
    SimTimeStepping isa Union{SymplecticTimeStepping,SingleNeighborTimeStepping} ||
        throw(ArgumentError("nested resolution supports ordinary symplectic or single-neighbor stepping"))
    meta.ExportSingleVTKHDF || throw(ArgumentError("nested resolution requires ExportSingleVTKHDF=true"))
    ParticleNormalsPath === nothing || throw(ArgumentError("supply nested boundary ghost fields in the geometry instead of ParticleNormalsPath"))
    SimMotion === nothing && SimRotation === nothing || throw(ArgumentError("nested tracking currently supports a force-responsive floating body"))
    plan = nested_resolution_plan(config,SimConstants,SimKernel)
    n = length(plan.constants)
    leaf_config = last(plan.configs)
    attachment = resolution_attachment_config(leaf_config,SimGeometry,nothing,nothing,plan.kernels[end-1])
    attachment === nothing || attachment.motion === nothing && attachment.boundary_motion === nothing ||
        throw(ArgumentError("nested tracking supports one floating body without additional prescribed walls"))
    geometries = (SimGeometry,map(c -> c.fine_geometry,plan.configs)...)
    for i in 1:n-1
        all(g -> g.Type in (Fixed,Fluid) && g.Floating === nothing && g.Motion === nothing,geometries[i]) ||
            throw(ArgumentError("only the finest nested level may contain the followed floating body"))
    end
    deadlines = resolution_output_deadlines(meta)
    resolve_output_variables!(meta)
    meta.TimeSteppingMode = SimTimeStepping
    damping = prepare_damping(SimDamping,Val(2))
    scheme,density_diffusion,viscosity = SimTimeStepping,SimDensityDiffusion,SimViscosity
    boundary_mode = typeof(meta).parameters[5]()
    cfg = effective_configuration(meta,SimKernel,density_diffusion,viscosity;particle_count=sum(length(g.Particles) for g in vcat(geometries...)))
    mdbc = mdbc_launch_shape(meta, 1)
    interaction = (; force = (; threads = cfg.effective.interaction_threads,
                                always_inline = meta.GPUInteractionAlwaysInline,
                                fastmath = cfg.effective.interaction_fastmath,
                                fuse_reference_forces = cfg.effective.force_fusion),
        mdbc = (; threads = mdbc.threads, lanes = Val(mdbc.lanes)))
    batch_steps = cfg.effective.max_steps_per_sync
    use_graphs = cfg.effective.use_graph
    async_output = cfg.effective.async_output
    initial_time,initial_steps = meta.TotalTime,meta.Iteration
    LOGGER.start_runtime!(SimLogger,initial_time)
    timer = meta.HourGlass
    store_log = typeof(meta).parameters[6] === StoreLog
    output,history,floating_history,spring_history = nothing,nothing,nothing,nothing
    status,frames,write_seconds = "failed",0,0.0
    snapshots = nothing
    staging_slots = ResolutionOutputSlot[]
    free_slots = nothing
    jobs = nothing
    writer = nothing
    writer_error = Ref{Any}(nothing)
    latest_snapshots = Ref{Any}(nothing)
    write_seconds_ref = Ref{Float64}(0.0)
    host_springs = nothing
    host_spring_starts = nothing
    host_nbodies = 0
    local domains,h,state,frame,nested_gpu_buffers
    history_path = joinpath(meta.SaveLocation,meta.SimulationName*"_History.csv")
    try
        @timeit timer "00 Initialization" begin
            poses = config.follow === nothing ? nothing : CuArray(fill(identity_resolution_pose(),2))
            pairs = poses === nothing ? plan.references : map(l -> AttachedResolutionLimits(l,poses),plan.references)
            x_reach = cfg.effective.x_cell_subdivision
            partitioned = cfg.effective.partitioned_cell_list
            pack_vel_rho = cfg.effective.pack_vel_rho
            use_ghost_cache = !(boundary_mode isa NoMDBC) && !(boundary_mode isa SalihBC)
            use_origin_shift = cfg.effective.origin_shift
            vr_pos_type = cfg.effective.position_type
            compact = cfg.effective.compact_buffers
            domains = ntuple(n) do i
                ci = plan.configs[max(1,i-1)]
                pair = pairs[max(1,i-1)]
                area = prod(resolution_base(pair).fine_outer_hi-resolution_base(pair).fine_outer_lo)
                reserve = ci.particle_reserve === nothing ? max(1024,ceil(Int,2area/plan.constants[i].dx^2)) : ci.particle_reserve
                level_origin = i == 1 ? resolution_coarse_origin(geometries[1], plan.configs[1].region, use_origin_shift) :
                    resolution_box_origin(plan.configs[i-1].region, use_origin_shift)
                make_resolution_domain(geometries[i],plan.constants[i],plan.kernels[i],pair,i>1,reserve;
                    resident=true,standard=true,pairwise_timestep=!meta.GPULegacyTimestep,
                    shifting=typeof(meta).parameters[3] === PlanarShifting,boundary_mode,attachment_config=i == n ? attachment : nothing,
                    time=initial_time,id_stride=n,id_offset=i,x_reach,partitioned,pack_vel_rho,use_ghost_cache,
                    position_type=vr_pos_type,origin=level_origin,compact,
                    fluid_wall_normals=boundary_mode isa SalihBC && viscosity isa Union{Laminar,LaminarSPS})
            end
            h = resolution_hierarchy(pairs,domains)
            for d in (domains...,map(d -> d.predictor,domains)...)
                d.cells.max_cells = meta.GPUMaxCells
                d.cells.deterministic = meta.GPUDeterministicSort
            end
            state = GPUStepState.StepState{Float64}(;time=initial_time,iteration=initial_steps)
            initialize_resolution_attachment!(last(domains),first(pairs),state)
            for (i,d) in enumerate(domains)
                retire_particles!(d,h.levels[i])
            end
            initialize_resident_domains!(domains;state)
            exchange_hierarchy!(domains,h,state,0)
            initialize_resolution_numerics!(domains,state,scheme;density_diffusion,viscosity,interaction)
            state.configuration = effective_configuration(meta,SimKernel,density_diffusion,viscosity;particle_count=sum(length(d.particles) for d in domains))
            refresh_resolution_output!(domains,state,interaction;density_diffusion,viscosity,scheme)
            snapshots = hierarchy_snapshots(domains,h,config,scheme)
            latest_snapshots[] = snapshots
            frame = vcat(snapshots...)
            replace_resolution_particles!(SimParticles,frame)
            floating_dev = last(domains).attachment === nothing ? nothing : last(domains).attachment.floating
            body = floating_dev === nothing ? nothing : floating_state(floating_dev)
            output = SetupVTKOutput(meta,frame,SimKernel,2;constants=SimConstants,damping,variable_count=true,
                floating_state=body,floating_markers=body === nothing ? Int[] : [config.follow])
            history = open(history_path,"w")
            println(history,join(vcat(["time","iteration"],["level$(i-1)_fluid" for i in 1:n],["represented_fluid_mass"],
                ["level$(i-1)_$(event)" for event in ("created","retired","excluded","nonfinite") for i in 1:n]),','))
            if floating_dev !== nothing
                floating_history = open(joinpath(meta.SaveLocation,meta.SimulationName*"_Floating.csv"),"w")
                println(floating_history,"Time,Body,GroupMarker,Center:0,Center:1,Velocity:0,Velocity:1,Angle,Omega,Force:0,Force:1,Torque")
                if !isempty(floating_dev.springs)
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
                    slot = make_resolution_output_slot(domains,h,floating_dev,Val(2))
                    push!(staging_slots,slot)
                    put!(free_slots,slot)
                end
            end
            nested_gpu_buffers = (;
                particles=map(d -> (d.particles,d.predictor.particles),domains),
                support=map(d -> (d.support,d.predictor.support),domains),
                cells=map(d -> (d.cells,d.predictor.cells),domains),
                auxiliary=(domains,h,state.f,state.i),
            )
            if store_log
                log_effective_configuration(SimLogger,state.configuration;phase="nested-resolution startup")
                LOGGER.InitializeLogger(SimLogger,SimConstants,meta,SimKernel,viscosity,density_diffusion,
                    vcat(geometries...),SimParticles;
                    gpu_buffers=nested_gpu_buffers)
                log_line(SimLogger,"Nested resolution: $n levels; spacings=$(map(c -> c.dx,plan.constants)); followed group=$(config.follow)")
            end
            if SimLiveViewer !== nothing
                begin_simulation!(SimLiveViewer, vcat(geometries...), meta, SimConstants, SimKernel,
                    frame, viscosity, density_diffusion, scheme;
                    configuration=state.configuration, gpu_buffers=nested_gpu_buffers,
                    damping, paraview_pressure_range=ParaviewPressureRange,
                    initial_floating=body, floating_markers=body === nothing ? Int[] : Int[config.follow],
                    output_vars=output.variable_names)
                wait_for_live_step!(SimLiveViewer) || throw(LiveRunCancelled())
            end
            CUDA.synchronize()
        end
        function write_hierarchy_frame_data!(counter, t, iter, events, cur_snapshots, body; replace_frame::Bool=true, dt::Float64=Float64(meta.CurrentTimeStep))
            started = time_ns()
            all(e -> e[4] == 0,events) || error("Non-finite nested-resolution state at t=$t")
            if replace_frame
                replace_resolution_particles!(frame,vcat(cur_snapshots...))
            end
            latest_snapshots[] = cur_snapshots
            output.save_particles(counter,t;body_state=body)
            grid_cells = nothing
            if meta.ExportGridCells
                cells = occupied_cells_host(frame.Position,SimKernel.H⁻¹)
                output.save_grid(counter,cells,frame,t)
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
                    cell_list_rebuilds=sum(d.cells.nrebuilds+d.predictor.cells.nrebuilds for d in domains),
                    grid_dims=Tuple(first(domains).cells.grid.dims),
                    frozen_particles=sum(d.cells.frozen_total for d in domains),
                    readbacks=state.readbacks, captured_graphs=length(state.graphs),
                    execution_path=exec_path, floating_state=body,
                    floating_markers=body === nothing ? Int[] : Int[config.follow])
            end
            counts = map(s -> count(==(Fluid),s.Type),cur_snapshots)
            mass = sum(frame.Mass[i] for i in eachindex(frame.Type) if frame.Type[i] == Fluid && frame.Owned[i] == 1;init=0.0)
            println(history,join((t,iter,counts...,mass,(events[i][event] for event in 1:4 for i in 1:n)...),','))
            flush(history)
            if floating_history !== nothing
                println(floating_history,join((t,1,config.follow,body.center[1]...,body.velocity[1]...,body.angle[1],body.omega[1],
                    body.load_force[1]...,body.load_torque[1]),','))
                flush(floating_history)
            end
            if spring_history !== nothing
                for spring in _spring_records_from_state(body, host_springs, host_spring_starts, host_nbodies, Val(2))
                    println(spring_history,join((t,spring.body,spring.spring,spring.anchor...,
                        spring.attachment...,spring.length,spring.extension,spring.force...,spring.torque),','))
                end
                flush(spring_history)
            end
            write_seconds_ref[] += (time_ns()-started)/1e9
            return nothing
        end
        function write_frame_sync!(initial=false)
            if !initial
                refresh_resolution_output!(domains,state,interaction;density_diffusion,viscosity,scheme)
                snapshots = hierarchy_snapshots(domains,h,config,scheme)
            end
            events = map(d -> Array(d.events),domains)
            meta.OutputIterationCounter = frames+1
            floating_dev = last(domains).attachment === nothing ? nothing : last(domains).attachment.floating
            body = floating_dev === nothing ? nothing : floating_state(floating_dev)
            write_hierarchy_frame_data!(meta.OutputIterationCounter,meta.TotalTime,meta.Iteration,events,snapshots,body;replace_frame=!initial)
            store_log && LogStep(SimLogger,meta,timer)
            meta.StepsTakenForLastOutput = meta.Iteration
            frames += 1
            return nothing
        end
        write_frame_sync!(true)
        if async_output
            writer = SPHCellList.spawn_writer() do
                try
                    for job in jobs
                        slot = job.slot
                        try
                            CUDA.synchronize(slot.event)
                            events = map(ds -> copy(ds.events), slot.domains)
                            h_levels = _staged_hierarchy_levels(h, slot.frames)
                            cur_snaps = ntuple(n) do i
                                snapshot_from_staging(slot.domains[i], domains[i], h_levels[i];
                                    include_buffers=config.include_buffers, scheme, resolution_level=Int8(i-1))
                            end
                            leaf_att = last(domains).attachment
                            body_origin = leaf_att === nothing || leaf_att.floating === nothing ? nothing : leaf_att.floating.origin
                            body_snap = _staged_body_copy(slot.body, body_origin)
                            write_hierarchy_frame_data!(job.counter, job.time, job.iteration, events, cur_snaps, body_snap; dt=job.dt)
                        finally
                            isopen(free_slots) && put!(free_slots, slot)
                        end
                    end
                catch err
                    writer_error[] = err
                    close(free_slots)
                    rethrow()
                end
            end
        end
        for deadline in deadlines
            if SimLiveViewer !== nothing && !wait_for_live_step!(SimLiveViewer)
                throw(LiveRunCancelled())
            end
            advance_resolution!(domains,h,state,deadline;batch_steps,use_graphs,clip_timestep=meta.GPUClipTimeStepToOutput,
                density_diffusion,viscosity,scheme,damping,interaction)
            meta.TotalTime,meta.Iteration,meta.CurrentTimeStep = state.fh[2],Int(state.ih[3]),typeof(SimConstants.dx)(state.fh[1])
            if async_output
                writer_error[] === nothing || throw(writer_error[])
                slot = try
                    take!(free_slots)
                catch
                    writer_error[] !== nothing && throw(writer_error[])
                    rethrow()
                end
                refresh_resolution_output!(domains,state,interaction;density_diffusion,viscosity,scheme)
                floating_dev = last(domains).attachment === nothing ? nothing : last(domains).attachment.floating
                enqueue_resolution_download!(slot,domains,h,floating_dev)
                frames += 1
                meta.OutputIterationCounter = frames
                store_log && LogStep(SimLogger,meta,timer)
                meta.StepsTakenForLastOutput = meta.Iteration
                put!(jobs,(; slot, counter=frames, time=meta.TotalTime, iteration=meta.Iteration, dt=Float64(meta.CurrentTimeStep)))
            else
                write_frame_sync!()
            end
        end
        if writer !== nothing
            close(jobs)
            wait(writer)
            writer = nothing
            snapshots = latest_snapshots[]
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
        if failure isa Union{InterruptException, LiveRunCancelled} && snapshots !== nothing
            GPUStepState.readback!(state)
            meta.TotalTime,meta.Iteration = state.fh[2],Int(state.ih[3])
            snapshots = hierarchy_snapshots(domains,h,config,scheme)
            replace_resolution_particles!(SimParticles,vcat(snapshots...))
            sync_resolution_counters!(domains)
            status = failure isa LiveRunCancelled ? "cancelled" : "interrupted"
        else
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
                try
                    LogFinal(SimLogger,timer;status)
                finally
                    isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
                end
            end
        end
    end
    elapsed = LOGGER.elapsed_wall_time(SimLogger)
    steps,simulated = meta.Iteration-initial_steps,meta.TotalTime-initial_time
    leaf = last(domains)
    body = leaf.attachment === nothing ? nothing : floating_state(leaf.attachment.floating)
    pose = leaf.attachment === nothing ? identity_resolution_pose() : first(Array(first(h.pairs).frames))
    final_state = (;particles=SimParticles,floating=body,time=meta.TotalTime,iteration=meta.Iteration,
        timestep=meta.CurrentTimeStep,complete=status == "finished",resolution=(;levels=snapshots,coarse=first(snapshots),fine=last(snapshots)),
        resolution_pose=pose,springs=leaf.attachment === nothing ? NamedTuple[] : floating_spring_state(leaf.attachment.floating))
    performance = (;steps,simulated_time=simulated,wall_time_seconds=elapsed,mean_timestep=steps > 0 ? simulated/steps : NaN,
        milliseconds_per_step=steps > 0 ? 1e3elapsed/steps : NaN,mparticle_steps_per_second=NaN,
        output_write_seconds=write_seconds,phase_timings=copy(timer),phase_timings_synchronized=meta.GPUSyncTimers)
    cells = (map(d -> d.cells,domains)...,map(d -> d.predictor.cells,domains)...)
    diagnostics = (;particle_count=length(SimParticles),output_frames=frames,cell_list_rebuilds=sum(c.nrebuilds for c in cells),
        grid_dims=map(d -> Tuple(d.cells.grid.dims),domains),periodic_source_rebuilds=0,periodic_source_count=0,frozen_particles=0,
        step_state_readbacks=state.readbacks,grid_status_readbacks=sum(c.grid_status_readbacks for c in cells),
        capacity_growths=sum(c.capacity_growths for c in cells),bbox_host_readbacks=sum(c.bbox_host_readbacks for c in cells),
        captured_graphs=length(state.graphs),resolution=(;level_particles=map(length,snapshots),capacities=map(d -> length(d.particles),domains),
            dormant_slots=map(d -> d.cells.frozen_total,domains),events=map(d -> Array(d.events),domains),history_path))
    AutoOpenParaview(meta,SimConstants,meta.OutputVariables;pressure_range=ParaviewPressureRange,show_damping=!isempty(damping))
    AutoOpenLiveViewer(meta; viewer = SimLiveViewer)
    cfg_snap = configuration_snapshot(state)
    result = SimulationResult(final_state,performance,diagnostics,status == "finished" ? :completed : Symbol(status),cfg_snap)
    if SimLiveViewer !== nothing
        end_simulation!(SimLiveViewer, status == "finished" ? "completed" : status,
            SimParticles, performance, diagnostics, cfg_snap, nested_gpu_buffers, nothing;
            final_time=Float64(meta.TotalTime), final_iteration=Int(meta.Iteration),
            final_dt=Float64(meta.CurrentTimeStep), final_frame=Int(frames))
    end
    return result
end
