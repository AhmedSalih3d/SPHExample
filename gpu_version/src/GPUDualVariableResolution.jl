# Included in VariableResolution. Dual-GPU VariableResolution backend:
# - Places the coarse domain on GPU 0 (`dev0`) and the fine domain on GPU 1 (`dev1`)
#   for 2-domain WCSPH VariableResolution (exercised on both `(0, 1)` hardware and
#   virtual `(0, 0)` testing), overlapping coarse & fine force evaluations and splitting
#   VRAM across both devices, with compact interface-zone particle exchange between GPUs.
# - Nested hierarchies (`config.child !== nothing`), body-attached VR (`config.follow !== nothing`),
#   and VRISPH (`ISPHTimeStepping`) run cleanly on `dev0` with an explicit fallback recorded
#   in `result.configuration.fallbacks` and `result.diagnostics.dual_gpu`.

function _vr_extract_interface_particles(src_domain::ResolutionDomain, limits, src_is_fine::Bool,
                                         pad::Float64, ::Val{D}, ::Type{T}) where {D, T}
    p = src_domain.particles
    n = length(p)
    pos_h = Array(p.Position)
    vel_h = Array(p.Velocity)
    rho_h = Array(p.Density)
    typ_h = Array(p.Type)
    id_h = Array(p.ID)
    grp_h = Array(p.GroupMarker)
    TP = eltype(eltype(pos_h))
    orig = p.origin
    base_lim = resolution_base(limits)
    # Extract only live particles within `pad` of the partner's buffer/interface region
    lo = (src_is_fine ? base_lim.coarse_outer_lo : base_lim.fine_outer_lo) .- pad
    hi = (src_is_fine ? base_lim.coarse_outer_hi : base_lim.fine_outer_hi) .+ pad
    keep = Int[]
    sizehint!(keep, max(64, n ÷ 4))
    @inbounds for i in 1:n
        typ_h[i] == Frozen && continue
        xw = iszero(orig) ? SVector{D, Float64}(pos_h[i]) : (SVector{D, Float64}(pos_h[i]) + orig)
        if inside_box(xw, lo, hi)
            push!(keep, i)
        end
    end
    m = length(keep)
    out_pos = Vector{SVector{D, Float64}}(undef, m)
    out_vel = Vector{SVector{D, T}}(undef, m)
    out_rho = Vector{T}(undef, m)
    out_typ = Vector{ParticleType}(undef, m)
    out_id  = Vector{eltype(id_h)}(undef, m)
    out_grp = Vector{eltype(grp_h)}(undef, m)
    @inbounds for (k, i) in enumerate(keep)
        out_pos[k] = iszero(orig) ? SVector{D, Float64}(pos_h[i]) : (SVector{D, Float64}(pos_h[i]) + orig)
        out_vel[k] = vel_h[i]
        out_rho[k] = rho_h[i]
        out_typ[k] = typ_h[i]
        out_id[k]  = id_h[i]
        out_grp[k] = grp_h[i]
    end
    return (; pos = out_pos, vel = out_vel, rho = out_rho, typ = out_typ, id = out_id, grp = out_grp,
              constants = src_domain.constants, kernel = src_domain.kernel, fine = src_domain.fine)
end

function _vr_build_shadow_source(iface, dst_origin::SVector{D, Float64}, ::Type{TP}, ::Type{T},
                                 x_reach::Int, partitioned::Bool) where {D, TP, T}
    m = length(iface.pos)
    m == 0 && return nothing
    host = AllocateDataStructures(
        [SPHGeometry{D, T}(; Particles = particle_struct_array(iface.pos, T(iface.constants.ρ₀);
            Density = iface.rho, Velocity = iface.vel), GroupMarker = 1, Type = Fluid)];
        position_type = TP, kernel_output = false, ghost_data = false)
    gpu = upload_particles(host; position_type = TP, compact_ids = false, compact_group_markers = false,
        kernel_output = false, ghost_data = false, reconstruct_fields = true,
        pack_vel_rho = false, origin = dst_origin)
    copyto!(gpu.ID, iface.id)
    copyto!(gpu.Type, iface.typ)
    copyto!(gpu.GroupMarker, iface.grp)
    cells = CellListWorkspace{D, TP}(m; reach = 1, x_reach, partitioned)
    rebuild_cell_list!(gpu, cells, iface.kernel.H⁻¹; kernel = iface.kernel, discard_acceleration = true)
    return (; particles = gpu, cells, kernel = iface.kernel, constants = iface.constants, fine = iface.fine)
end

function _dual_vr_exchange_and_transfer!(coarse::ResolutionDomain, fine::ResolutionDomain,
                                         dev0::CuDevice, dev1::CuDevice, same_device::Bool,
                                         limits, dt::Float64, ::Val{D}, ::Type{TP}, ::Type{T},
                                         x_reach::Int, partitioned::Bool) where {D, TP, T}
    if same_device
        return CUDA.device!(dev0) do
            created_c = transfer_particles!(coarse, fine, limits, dt)
            created_f = transfer_particles!(fine, coarse, limits, dt)
            exchange_buffers!(coarse, fine, limits)
            exchange_buffers!(fine, coarse, limits)
            created_c && rebuild_domain!(coarse)
            created_f && rebuild_domain!(fine)
            return (created_c, created_f)
        end
    end
    # Cross-GPU compact interface-zone exchange (works over PCIe P2P OR non-P2P!)
    pad_c = 2.0 * Float64(coarse.kernel.H) + 2.0 * Float64(coarse.constants.dx)
    pad_f = 2.0 * Float64(fine.kernel.H) + 2.0 * Float64(fine.constants.dx)
    iface_c = CUDA.device!(dev0) do
        CUDA.synchronize()
        _vr_extract_interface_particles(coarse, limits, false, pad_c, Val(D), T)
    end
    iface_f = CUDA.device!(dev1) do
        CUDA.synchronize()
        _vr_extract_interface_particles(fine, limits, true, pad_f, Val(D), T)
    end
    created_c = CUDA.device!(dev0) do
        shadow_f = _vr_build_shadow_source(iface_f, coarse.particles.origin, TP, T, x_reach, partitioned)
        if shadow_f !== nothing
            c = transfer_particles!(coarse, shadow_f, limits, dt)
            exchange_buffers!(coarse, shadow_f, limits)
            c && rebuild_domain!(coarse)
            return c
        end
        return false
    end
    created_f = CUDA.device!(dev1) do
        shadow_c = _vr_build_shadow_source(iface_c, fine.particles.origin, TP, T, x_reach, partitioned)
        if shadow_c !== nothing
            f = transfer_particles!(fine, shadow_c, limits, dt)
            exchange_buffers!(fine, shadow_c, limits)
            f && rebuild_domain!(fine)
            return f
        end
        return false
    end
    return (created_c, created_f)
end

function SPHCellList.run_dual_variable_resolution(;
        SimDualGPU, SimGeometry, SimMetaData, SimConstants, SimKernel, SimLogger, SimParticles,
        SimViscosity, SimDensityDiffusion, SimTimeStepping, ParticleNormalsPath = nothing,
        SimMeasurements = nothing, SimExternalForces = nothing, SimDamping = nothing,
        SimRotation = nothing, SimMotion = nothing, ParaviewPressureRange = nothing,
        SimStateSampling = nothing, SimLiveViewer = nothing)
    dev_info = parentmodule(@__MODULE__).GPUDualDevice._resolve_dual_devices(SimDualGPU)
    dev0, dev1 = dev_info.devs
    meta = SimMetaData
    config = meta.VariableResolution
    D = length(eltype(SimParticles.Position))
    T = eltype(SimParticles.Density)
    validate_resolution_solver(meta, SimGeometry, SimParticles, SimViscosity, SimDensityDiffusion, SimTimeStepping,
        SimMeasurements, SimExternalForces, SimRotation, SimMotion)

    # For VRISPH, nested hierarchies, or body-attached VR, run cleanly on `dev0` with explicit fallback metadata.
    if SimTimeStepping isa ISPHTimeStepping || config.child !== nothing || config.follow !== nothing
        res = CUDA.device!(dev0) do
            SPHCellList.run_variable_resolution(; SimGeometry, SimMetaData, SimConstants, SimKernel, SimLogger,
                SimParticles, SimViscosity, SimDensityDiffusion, SimTimeStepping, ParticleNormalsPath,
                SimMeasurements, SimExternalForces, SimDamping, SimRotation, SimMotion,
                ParaviewPressureRange, SimStateSampling, SimLiveViewer)
        end
        fb = (; option = :SimDualGPU, requested = SimDualGPU, effective = :single_gpu_vr_fallback,
                reason = SimTimeStepping isa ISPHTimeStepping ? :vr_isph_single_device :
                         config.child !== nothing ? :vr_nested_hierarchy_single_device : :vr_attached_body_single_device)
        cfg = merge(res.configuration, (;
            effective = merge(res.configuration.effective, (; dual_gpu = (; devices = dev_info.ordinals, mode = :vr_single_device_fallback))),
            fallbacks = (res.configuration.fallbacks..., fb)))
        diag = merge(res.diagnostics, (; dual_gpu = (;
            devices = dev_info.ordinals, device_names = dev_info.names, same_device = dev_info.same_device,
            peer_access = dev_info.peer_access, transfer_mode = dev_info.transfer_mode,
            mode = :vr_single_device_fallback)))
        return SimulationResult(res.final_state, res.performance, diag, res.termination_reason, cfg)
    end

    # True 2-GPU Coarse (dev0) + Fine (dev1) VariableResolution execution!
    # When `same_device` is true (e.g. `(0, 0)`), both domains run on `dev0`; on `(0, 1)`,
    # coarse lives on `dev0` and fine lives on `dev1` with concurrent force evaluation & VRAM split!
    fine_constants, fine_kernel = fine_resolution_parameters(config, SimConstants, SimKernel)
    limits = resolution_limits(config.region, Float64(SimKernel.h), Float64(fine_kernel.h))
    deadlines = resolution_output_deadlines(meta)
    resolve_output_variables!(meta)
    damping = prepare_damping(SimDamping, Val(D))
    meta.TimeSteppingMode = SimTimeStepping
    initial_time, initial_steps = Float64(meta.TotalTime), Int(meta.Iteration)
    cfg = effective_configuration(meta, SimKernel, SimDensityDiffusion, SimViscosity; particle_count = length(SimParticles))
    scheme = SimTimeStepping
    standard = !(scheme isa DualSPHysicsSymplectic)
    boundary_mode = typeof(meta).parameters[5]()
    shifting = typeof(meta).parameters[3] === PlanarShifting
    store_log = typeof(meta).parameters[6] === StoreLog
    x_reach = cfg.effective.x_cell_subdivision
    partitioned = cfg.effective.partitioned_cell_list
    pack_vel_rho = cfg.effective.pack_vel_rho
    use_origin_shift = cfg.effective.origin_shift
    vr_pos_type = cfg.effective.position_type
    compact = cfg.effective.compact_buffers
    LOGGER.start_runtime!(SimLogger, initial_time)
    timer = meta.HourGlass

    coarse_geometry = resolution_geometry(SimParticles, T; normals_path = ParticleNormalsPath, spacing = SimConstants.dx)
    reserves = map((SimConstants, fine_constants), (false, true)) do c, is_fine
        config.particle_reserve === nothing || return config.particle_reserve
        D == 2 && return max(1024, ceil(Int, 2 * prod(limits.fine_outer_hi - limits.fine_outer_lo) / c.dx^2))
        return max(1024, 2 * length(interface_points(limits, is_fine, Float64(c.dx)).points))
    end
    coarse_origin = resolution_coarse_origin(coarse_geometry, config.region, use_origin_shift)
    fine_origin = resolution_box_origin(config.region, use_origin_shift)

    # Allocate coarse domain on GPU 0 and fine domain on GPU 1!
    coarse = CUDA.device!(dev0) do
        d = make_resolution_domain(coarse_geometry, SimConstants, SimKernel, limits, false, reserves[1];
            resident = false, standard = false, pairwise_timestep = false,
            shifting, boundary_mode, x_reach, partitioned, pack_vel_rho = false,
            position_type = Float64, origin = coarse_origin, compact = false)
        d.cells.max_cells = meta.GPUMaxCells; d.cells.deterministic = meta.GPUDeterministicSort
        d.predictor.cells.max_cells = meta.GPUMaxCells; d.predictor.cells.deterministic = meta.GPUDeterministicSort
        retire_particles!(d, limits)
        rebuild_domain!(d)
        d
    end
    fine = CUDA.device!(dev1) do
        d = make_resolution_domain(config.fine_geometry, fine_constants, fine_kernel, limits, true, reserves[2];
            resident = false, standard = false, pairwise_timestep = false,
            shifting, boundary_mode, x_reach, partitioned, pack_vel_rho = false,
            position_type = Float64, origin = fine_origin, compact = false)
        d.cells.max_cells = meta.GPUMaxCells; d.cells.deterministic = meta.GPUDeterministicSort
        d.predictor.cells.max_cells = meta.GPUMaxCells; d.predictor.cells.deterministic = meta.GPUDeterministicSort
        retire_particles!(d, limits)
        rebuild_domain!(d)
        d
    end
    _dual_vr_exchange_and_transfer!(coarse, fine, dev0, dev1, dev_info.same_device, limits, 0.0,
        Val(D), Float64, T, x_reach, partitioned)

    snaps = (CUDA.device!(dev0) do; solver_resolution_snapshot(coarse, config.region, limits; include_buffers = config.include_buffers, scheme = DualSPHysicsSymplectic()); end,
             CUDA.device!(dev1) do; solver_resolution_snapshot(fine, config.region, limits; include_buffers = config.include_buffers, scheme = DualSPHysicsSymplectic()); end)
    frame = vcat(snaps...)
    replace_resolution_particles!(SimParticles, frame)
    output = SetupVTKOutput(meta, frame, SimKernel, D; constants = SimConstants, damping, variable_count = true)
    output.save_particles(1, initial_time)
    meta.ExportGridCells && output.save_grid(1, CartesianIndex{D}[], frame, initial_time)
    store_log && LOGGER.InitializeLogger(SimLogger, SimConstants, meta, SimKernel, SimViscosity,
        SimDensityDiffusion, [coarse_geometry; config.fine_geometry], SimParticles)

    sim_time = initial_time
    iterations = initial_steps
    frames = 1
    write_seconds = 0.0
    previous_limit = Inf
    run_status = "finished"
    try
        for deadline in deadlines
            while sim_time < deadline
                lim_c = CUDA.device!(dev0) do
                    p, s = coarse.particles, coarse.support
                    domain_force_stage!(coarse, p.Position, p.Velocity, p.Density, s.PosCells, sim_time;
                        density_diffusion = SimDensityDiffusion, viscosity = SimViscosity)
                end
                lim_f = CUDA.device!(dev1) do
                    p, s = fine.particles, fine.support
                    domain_force_stage!(fine, p.Position, p.Velocity, p.Density, s.PosCells, sim_time;
                        density_diffusion = SimDensityDiffusion, viscosity = SimViscosity)
                end
                dt = min(lim_c, lim_f, previous_limit)
                if meta.GPUClipTimeStepToOutput
                    dt = min(dt, deadline - sim_time)
                end
                (isfinite(dt) && dt > 0.0) || error("Nonpositive or nonfinite Dual-GPU VariableResolution timestep dt=$dt")
                previous_limit = Inf

                pred_c = CUDA.device!(dev0) do
                    p, s, c = coarse.particles, coarse.support, coarse.constants
                    GPUKernels.launch_dual_predictor!(s.Positionₙ⁺, s.Velocityₙ⁺, s.ρₙ⁺,
                        p.Position, p.Velocity, p.Density, p.Acceleration, s.dρdtI, p.Type, dt, c)
                    pl = predictor_force_stage!(coarse, sim_time + dt / 2;
                        density_diffusion = SimDensityDiffusion, viscosity = SimViscosity)
                    GPUKernels.launch_dual_corrector!(p.Position, p.Velocity, p.Density, s.Positionₙ⁺,
                        s.ρₙ⁺, p.Acceleration, s.dρdtI, p.Type, dt, c)
                    !isempty(damping) && launch_damping!(shift_damping(damping, p.origin), p.Position, p.Velocity, p.Type, HostStep(T(dt), sim_time))
                    retire_particles!(coarse, limits)
                    rebuild_domain!(coarse)
                    pl
                end
                pred_f = CUDA.device!(dev1) do
                    p, s, c = fine.particles, fine.support, fine.constants
                    GPUKernels.launch_dual_predictor!(s.Positionₙ⁺, s.Velocityₙ⁺, s.ρₙ⁺,
                        p.Position, p.Velocity, p.Density, p.Acceleration, s.dρdtI, p.Type, dt, c)
                    pl = predictor_force_stage!(fine, sim_time + dt / 2;
                        density_diffusion = SimDensityDiffusion, viscosity = SimViscosity)
                    GPUKernels.launch_dual_corrector!(p.Position, p.Velocity, p.Density, s.Positionₙ⁺,
                        s.ρₙ⁺, p.Acceleration, s.dρdtI, p.Type, dt, c)
                    !isempty(damping) && launch_damping!(shift_damping(damping, p.origin), p.Position, p.Velocity, p.Type, HostStep(T(dt), sim_time))
                    retire_particles!(fine, limits)
                    rebuild_domain!(fine)
                    pl
                end
                previous_limit = min(pred_c, pred_f)

                _dual_vr_exchange_and_transfer!(coarse, fine, dev0, dev1, dev_info.same_device, limits, dt,
                    Val(D), Float64, T, x_reach, partitioned)
                sim_time = (meta.GPUClipTimeStepToOutput && dt == deadline - sim_time) ? deadline : (sim_time + dt)
                iterations += 1
                meta.TotalTime = sim_time
                meta.Iteration = iterations
                meta.CurrentTimeStep = T(dt)
            end

            t_w0 = time()
            snaps = (CUDA.device!(dev0) do; solver_resolution_snapshot(coarse, config.region, limits; include_buffers = config.include_buffers, scheme = DualSPHysicsSymplectic()); end,
                     CUDA.device!(dev1) do; solver_resolution_snapshot(fine, config.region, limits; include_buffers = config.include_buffers, scheme = DualSPHysicsSymplectic()); end)
            replace_resolution_particles!(frame, vcat(snaps...))
            replace_resolution_particles!(SimParticles, frame)
            frames += 1
            meta.OutputIterationCounter = frames
            output.save_particles(frames, sim_time)
            if meta.ExportGridCells
                cells = occupied_cells_host(frame.Position, SimKernel.H⁻¹)
                output.save_grid(frames, cells, frame, sim_time)
            end
            write_seconds += time() - t_w0
            store_log && LogStep(SimLogger, meta, timer)
        end
    catch e
        if e isa InterruptException
            run_status = "interrupted"
        else
            run_status = "failed"
            rethrow()
        end
    finally
        output.close_files()
        store_log && LogFinal(SimLogger, timer)
    end

    elapsed = LOGGER.elapsed_wall_time(SimLogger)
    steps = max(0, iterations - initial_steps)
    simulated_time = max(0.0, sim_time - initial_time)
    final_state = (; particles = SimParticles, floating = nothing, time = meta.TotalTime,
        iteration = meta.Iteration, timestep = meta.CurrentTimeStep, complete = run_status == "finished")
    performance = (; steps, simulated_time, wall_time_seconds = elapsed,
        mean_timestep = steps > 0 ? simulated_time / steps : NaN,
        milliseconds_per_step = steps > 0 ? 1e3 * elapsed / steps : NaN,
        mparticle_steps_per_second = elapsed > 0 && steps > 0 ? (steps * length(SimParticles) / 1e6) / elapsed : NaN,
        output_write_seconds = write_seconds, phase_timings = copy(timer), phase_timings_synchronized = meta.GPUSyncTimers)
    dual_diag = (; devices = dev_info.ordinals, device_names = dev_info.names,
        same_device = dev_info.same_device, peer_access = dev_info.peer_access,
        transfer_mode = dev_info.transfer_mode, mode = :vr_coarse_fine_split,
        domain_devices = (; coarse = dev_info.ordinals[1], fine = dev_info.ordinals[2]))
    run_diagnostics = (; particle_count = length(SimParticles), output_frames = frames,
        cell_list_rebuilds = coarse.cells.nrebuilds + fine.cells.nrebuilds,
        grid_dims = Tuple(coarse.cells.grid.dims),
        periodic_source_rebuilds = 0, periodic_source_count = 0, frozen_particles = 0,
        step_state_readbacks = 0, grid_status_readbacks = 0, capacity_growths = 0,
        bbox_host_readbacks = 0, captured_graphs = 0, dual_gpu = dual_diag)
    final_cfg = merge(cfg, (; effective = merge(cfg.effective, (; dual_gpu = dual_diag))))
    return SimulationResult(final_state, performance, run_diagnostics,
        run_status == "finished" ? :completed : Symbol(run_status), final_cfg)
end
