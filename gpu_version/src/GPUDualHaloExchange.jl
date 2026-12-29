# Included in GPUDualDevice.jl

#---------------------------------------------------------------
# Per-stage halo exchange & overlapped interaction execution
#---------------------------------------------------------------

@inline function _dual_cp_ale_bundle(r::DualRankState)
    cp = r.cp
    (cp === nothing || !_cp_uses_advect_shift(cp)) && return nothing
    ws = cp.ws
    isempty(ws.shift_vel) && return nothing
    use_vmas = GPUConservativePressure._cp_uses_var_mass(cp) && !isempty(ws.pmass)
    return (; shift_vel = ws.shift_vel,
              pmass = use_vmas ? ws.pmass : nothing,
              pmass_half = use_vmas ? ws.pmass_half : nothing,
              dm_dt = use_vmas ? ws.dm_dt : nothing)
end

function _dual_predictor_output(r::DualRankState, SimKernel, boundary_mode, FlagShift, use_cell_overflow::Bool)
    position, velocity = predictor_arrays(r.sup, r.gpu)
    density = predictor_density(r.sup, r.gpu)
    use_vr = has_canonical_vel_rho(r.gpu)
    return (; position, velocity, density,
        source_position = r.gpu.Position, source_velocity = r.gpu.Velocity, source_density = r.gpu.Density,
        source_vel_rho = use_vr ? accepted_vel_rho(r.gpu) : nothing,
        types = r.gpu.Type, pos_cells = r.sup.PosCellsₙ⁺, cell_ids = r.gpu.CellID,
        grid = _rank_kernel_grid(r), H = SimKernel.H,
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
        types = r.gpu.Type, pos_cells = r.sup.PosCells, cell_ids = r.gpu.CellID, grid = _rank_kernel_grid(r),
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

@inline function _state16_view(buf::CuVector{HaloStateRecord{D, Float32, TP}}, n::Int) where {D, TP}
    n == 0 && return CuVector{HaloStateRecord16{D, TP}}(undef, 0)
    return unsafe_wrap(CuArray, CuPtr{HaloStateRecord16{D, TP}}(pointer(buf)), n; own = false)
end

function _enqueue_halo_state_exchange!(ranks::Tuple{DualRankState, DualRankState},
                                       half::Bool, SimKernel, SimConstants, boundary_mode,
                                       transfer_mode::Symbol, telemetry::DualSimTelemetry;
                                       use_cell_overflow::Bool = false,
                                       steps = (nothing, nothing),
                                       record_telemetry::Bool = true,
                                       use_compute_stream::Bool = false)
    fluid_only = !half || (boundary_mode isa ClonedPressureBoundary)
    counts = fluid_only ? (ranks[1].n_send_state, ranks[2].n_send_state) : (ranks[1].n_send, ranks[2].n_send)
    (counts[1] == 0 && counts[2] == 0) && return nothing

    use_cs = use_compute_stream || ranks[1].capturing_cp_graph || _dual_cp_seg_active(ranks)
    use_q16 = ranks[1].quantized_halo
    # Record pack_ready on compute_stream and pack on copy_stream (or directly on compute_stream when capturing CP graph).
    for r_idx in 1:2
        r = ranks[r_idx]
        n_s = fluid_only ? r.n_send_state : r.n_send
        s_idx = fluid_only ? r.send_state_indices : r.send_indices
        CUDA.device!(r.dev) do
            s = use_cs ? r.compute_stream : r.copy_stream
            if !use_cs
                CUDA.record(r.pack_ready_ev, r.compute_stream)
                CUDA.wait(r.pack_ready_ev, s)
            end
            CUDA.stream!(s) do
                if n_s > 0
                    pos, vel, rho, vr = if half
                        ph, vh = predictor_arrays(r.sup, r.gpu)
                        (ph, vh, predictor_density(r.sup, r.gpu), predictor_vel_rho(r.sup, r.gpu))
                    else
                        (r.gpu.Position, r.gpu.Velocity, r.gpu.Density, accepted_vel_rho(r.gpu))
                    end
                    shifts_arg = (r.backing.slot_tag2 !== nothing && length(r.send_shifts) >= n_s) ? r.send_shifts : nothing
                    if use_q16
                        dst16 = _state16_view(r.send_state_buf, n_s)
                        GC.@preserve r @cuda threads=256 blocks=cld(n_s, 256) dual_pack_halo_state16_kernel!(
                            dst16, pos, vel, rho, vr, s_idx, Int32(n_s), Float32(SimConstants.ρ₀), steps[r_idx], shifts_arg)
                    else
                        @cuda threads=256 blocks=cld(n_s, 256) dual_pack_halo_state_kernel!(
                            r.send_state_buf, pos, vel, rho, vr, s_idx, Int32(n_s), steps[r_idx], shifts_arg)
                    end
                end
            end
        end
    end

    bytes = if use_q16
        r1, r2 = ranks[1], ranks[2]
        GC.@preserve r1 r2 _bidirectional_transfer!(
            ranks,
            (_state16_view(r1.send_state_buf, counts[1]), _state16_view(r2.send_state_buf, counts[2])),
            (_state16_view(r1.recv_state_buf, counts[2]), _state16_view(r2.recv_state_buf, counts[1])),
            (r1.host_state16_stage, r2.host_state16_stage),
            counts, transfer_mode; wait_pack_ready = false, use_compute_stream = use_cs)
    else
        _bidirectional_transfer!(
            ranks,
            (ranks[1].send_state_buf, ranks[2].send_state_buf),
            (ranks[1].recv_state_buf, ranks[2].recv_state_buf),
            (ranks[1].host_state_stage, ranks[2].host_state_stage),
            counts, transfer_mode; wait_pack_ready = false, use_compute_stream = use_cs)
    end
    if record_telemetry
        telemetry.halo_exchanges += 1
        telemetry.total_halo_bytes += bytes
    end

    ov_slot = Int32(half ? 2 : 1)
    for r_idx in 1:2
        r = ranks[r_idx]
        n_r = fluid_only ? r.n_recv_state : r.n_recv
        r_idx_buf = fluid_only ? r.recv_state_indices : r.recv_indices
        CUDA.device!(r.dev) do
            s = use_cs ? r.compute_stream : r.copy_stream
            CUDA.stream!(s) do
                if n_r > 0
                    pos, vel, rho, vr, pc, inv_d, p_c = if half
                        ph, vh = predictor_arrays(r.sup, r.gpu)
                        (ph, vh, predictor_density(r.sup, r.gpu), predictor_vel_rho(r.sup, r.gpu),
                         r.sup.PosCellsₙ⁺, r.sup.InvDensityₙ⁺, r.sup.Pressureₙ⁺)
                    else
                        (r.gpu.Position, r.gpu.Velocity, r.gpu.Density, accepted_vel_rho(r.gpu),
                         r.sup.PosCells, r.sup.InvDensity, r.sup.Pressure)
                    end
                    if use_q16
                        src16 = _state16_view(r.recv_state_buf, n_r)
                        GC.@preserve r @cuda threads=256 blocks=cld(n_r, 256) dual_unpack_halo_state16_kernel!(
                            pos, vel, rho, vr, pc, inv_d, p_c,
                            r.gpu.Type, r.gpu.CellID, _rank_kernel_grid(r), SimKernel.H,
                            use_cell_overflow ? r.cl.cell_overflow : nothing, ov_slot,
                            SimConstants, boundary_mode,
                            src16, r_idx_buf, Int32(n_r), steps[r_idx])
                    else
                        @cuda threads=256 blocks=cld(n_r, 256) dual_unpack_halo_state_kernel!(
                            pos, vel, rho, vr, pc, inv_d, p_c,
                            r.gpu.Type, r.gpu.CellID, _rank_kernel_grid(r), SimKernel.H,
                            use_cell_overflow ? r.cl.cell_overflow : nothing, ov_slot,
                            SimConstants, boundary_mode,
                            r.recv_state_buf, r_idx_buf, Int32(n_r), steps[r_idx])
                    end
                end
                if !_dual_cp_seg_active(ranks)
                    CUDA.record(r.halo_ready_ev, s)
                    CUDA.record(r.unpack_done_ev, s)
                end
            end
        end
    end
    if ranks[1].n_box_imgs > 0 || ranks[2].n_box_imgs > 0
        if !_dual_cp_seg_active(ranks)
            for r_idx in 1:2
                r = ranks[r_idx]
                CUDA.device!(r.dev) do
                    CUDA.wait(r.halo_ready_ev, r.compute_stream)
                end
            end
        end
        _dual_refresh_box_images_state!(ranks, half, SimKernel, SimConstants, boundary_mode;
            use_cell_overflow, steps)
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
            CUDA.stream!(r.compute_stream) do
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
        counts, transfer_mode; wait_pack_ready = false, use_compute_stream = true)
    record_telemetry && (telemetry.total_halo_bytes += bytes)
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                if r.n_recv > 0
                    @cuda threads=256 blocks=cld(r.n_recv, 256) dual_unpack_vec_kernel!(
                        get_vec(r), r.recv_vec_buf, r.recv_indices, Int32(r.n_recv), steps[r_idx])
                end
                _dual_cp_seg_active(ranks) || CUDA.record(r.unpack_done_ev, r.compute_stream)
            end
        end
    end
    _dual_refresh_box_images_field!(ranks, get_vec; steps)
    return nothing
end

function _run_dual_mdbc!(ranks::Tuple{DualRankState, DualRankState},
                         steps, half::Bool, SimKernel, SimConstants,
                         boundary_mode, mdbc_threads::Int, mdbc_lanes::Val,
                         use_cell_overflow::Bool, sph_clip::Val,
                         transfer_mode::Symbol, telemetry::DualSimTelemetry;
                         record_telemetry::Bool = true,
                         fraction::Float64 = half ? 0.5 : 0.0,
                         coeff_slot::Int = half ? 2 : 1)
    step_pair = steps isa Tuple ? steps : (steps, steps)
    cloned = boundary_mode isa ClonedPressureBoundary
    is_salih = boundary_mode isa SalihBC
    # Run mDBC / SalihBC strictly on owned ghost/wall owners (`1:n_owned_ghosts`) on each GPU.
    for r_idx in 1:2
        r = ranks[r_idx]
        r.n_owned_ghosts == 0 && !(is_salih && r.n_halo_walls > 0) && continue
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
                per = r.local_periodicity
                pbounds = periodic_bounds(r.sup)
                if per !== nothing && pbounds !== nothing
                    GPUKernels.launch_periodic_halo!(pbounds, pos, r.gpu.CellID, kernel_grid(r.cl), SimKernel.H, step_pair[r_idx])
                end
                fl_only = Val(r.cl.partitioned && r.open_boundary === nothing)
                sc_eff = per === nothing ? sph_clip : Val(false)
                if is_salih
                    launch_fluid_wall_normals!(r.sup.boundary_data, pos, r.gpu.Type, r.gpu.CellID,
                        r.cl.partitioned ? _rank_wall_cell_start(r) : r.cl.CellStart, _rank_kernel_grid(r), step_pair[r_idx], SimKernel;
                        wall_row_mask = wall_row_mask(r.cl), periodicity = per, periodic_bounds = pbounds)
                    launch_salih_bc!(rho, pos, vel, owned_gidx, r.gpu.Type,
                        r.cl.CellStart, _rank_kernel_grid(r), step_pair[r_idx], SimKernel, SimConstants,
                        r.sup.boundary_data;
                        threads = mdbc_threads, motion = r.motion, groups = r.gpu.GroupMarker,
                        prescribed_motion = r.rotation, prepared = false,
                        coefficient_slot = coeff_slot, fraction,
                        inverse_density = inv_d, pressure = p_c,
                        periodicity = per, periodic_bounds = pbounds,
                        floating_state = _dual_floating_mdbc_state(r, half; fraction),
                        fluid_only = fl_only, vel_rho = vr,
                        cell_overflow = cell_ov, spherical_row_clip = sc_eff)
                elseif cloned
                    launch_updated_mdbc!(rho, pos, vel, r.gpu.GhostPoints, r.gpu.GhostNormals,
                        owned_gidx, r.gpu.Type, r.cl.CellStart, _rank_kernel_grid(r), step_pair[r_idx],
                        SimKernel, SimConstants, r.sup.boundary_data;
                        threads = mdbc_threads, lanes = mdbc_lanes, pos_cells = pc,
                        motion = r.motion, groups = r.gpu.GroupMarker,
                        prescribed_motion = r.rotation, prepared = false,
                        coefficient_slot = coeff_slot, fraction,
                        compact_ghosts = Val(r.gpu.BoundarySlot !== nothing),
                        inverse_density = inv_d, pressure = p_c,
                        periodicity = per, periodic_bounds = pbounds,
                        mirror_viscosity = mirror_wall_viscosity(boundary_mode),
                        free_slip = free_slip_wall_viscosity(boundary_mode),
                        normal_impedance = normal_wall_impedance(boundary_mode),
                        floating_state = _dual_floating_mdbc_state(r, half; fraction),
                        fluid_only = fl_only, vel_rho = vr,
                        cell_overflow = cell_ov, spherical_row_clip = sc_eff)
                else
                    launch_mdbc!(rho, pos, r.gpu.GhostPoints, owned_gidx, r.gpu.Type,
                        r.cl.CellStart, _rank_kernel_grid(r), step_pair[r_idx], SimKernel, SimConstants;
                        threads = mdbc_threads, lanes = mdbc_lanes, pos_cells = pc,
                        ghost_normals = r.gpu.GhostNormals,
                        floating_pose = _dual_floating_mdbc_pose(r, half),
                        compact_ghosts = Val(r.gpu.BoundarySlot !== nothing),
                        inverse_density = inv_d, pressure = p_c,
                        periodicity = per, periodic_bounds = pbounds,
                        reset_dry = Val(r.open_boundary !== nothing && r.open_boundary.configuration isa ImpingingJet),
                        fluid_only = fl_only, vel_rho = vr, Velocity = vel,
                        cell_overflow = cell_ov, spherical_row_clip = sc_eff)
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
            CUDA.stream!(r.compute_stream) do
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
            wcounts, transfer_mode; wait_pack_ready = false, use_compute_stream = true)
    else
        _bidirectional_transfer!(
            ranks,
            (ranks[1].send_wall_rho, ranks[2].send_wall_rho),
            (ranks[1].recv_wall_rho, ranks[2].recv_wall_rho),
            (ranks[1].host_wall_rho_stage, ranks[2].host_wall_rho_stage),
            wcounts, transfer_mode; wait_pack_ready = false, use_compute_stream = true)
    end
    record_telemetry && (telemetry.total_halo_bytes += wbytes)

    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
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
                _dual_cp_seg_active(ranks) || CUDA.record(r.unpack_done_ev, r.compute_stream)
            end
        end
    end
    return nothing
end

function _launch_rank_interaction_subset!(r::DualRankState,
                                          fluid_targets::Union{CuVector{Int32}, ContiguousTargets},
                                          wall_targets::Union{CuVector{Int32}, ContiguousTargets},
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
    per = r.local_periodicity
    pbounds = periodic_bounds(r.sup)
    sc_eff = per === nothing ? opts.sph_clip : Val(false)
    cln = cleaning_fields(r.cleaning, half)
    flt = r.floating
    has_flt = flt !== nothing && flt.active
    nat_rigid = has_flt && hasproperty(flt, :mechanics)
    imass = (has_flt && flt.interaction_mass !== nothing) ? (; groups = r.gpu.GroupMarker, values = flt.interaction_mass) : nothing
    cp_pmass = (r.cp !== nothing && GPUConservativePressure._cp_uses_var_mass(r.cp) && !isempty(r.cp.ws.pmass)) ?
        (half ? r.cp.ws.pmass_half : r.cp.ws.pmass) : nothing
    if cp_pmass !== nothing
        pm_view = length(cp_pmass) >= length(rho) ? _subcu(cp_pmass, length(rho)) : cp_pmass
        imass = imass === nothing ?
            (length(pm_view) < length(rho) ? GPUKernels.FluidOnlyMass(pm_view, Int32(r.cl.n_fluid)) : pm_view) :
            GPUKernels.FluidFloatingMass(pm_view, imass, Int32(r.cl.n_fluid))
    end
    fs_masks = r.sup.FreeSurfaceMasks === nothing ? nothing :
        (half ? (r.sup.FreeSurfaceMasks[2], r.sup.FreeSurfaceMasks[1]) : (r.sup.FreeSurfaceMasks[1], r.sup.FreeSurfaceMasks[2]))
    frz_val = Val(opts.frozen_particles)

    if r.cl.partitioned
        launch_interactions!(r.sup.dρdtI, r.gpu.Acceleration, r.gpu.Kernel, r.gpu.KernelGradient,
            r.sup.∇Cᵢ, r.sup.∇◌rᵢ, pos, rho, vel, r.gpu.Type, r.cl.CellStart, r.gpu.CellID,
            _rank_kernel_grid(r), step, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
            FlagKernel, FlagShift;
            threads = opts.threads, lanes = opts.lanes, boundary_forces = opts.bforces,
            pos_cells = pc, boundary_data = r.sup.boundary_data,
            radial = opts.radial, scalar_sps = opts.scalar_sps, preload_types = opts.preload_types,
            inverse_density = inv_d, pressure = p_c,
            frozen_particles = frz_val, include_gravity,
            periodicity = per, periodic_bounds = pbounds,
            always_inline = opts.always_inline, fastmath = opts.fastmath,
            target_indices = isempty(fluid_targets) ? nothing : fluid_targets,
            target_count = length(fluid_targets),
            wall_target_indices = isempty(wall_targets) ? nothing : wall_targets,
            inplace_targets = Val(true),
            native_rigid = Val(nat_rigid), interaction_mass = imass,
            has_floating = Val(has_flt),
            predictor_output, corrector_output,
            cleaning = cln,
            pair_signal = ps, pair_signal_precleared,
            short_row_bit_walk = opts.short_row_bit_walk,
            boundary_mode, wall_cell_start = _rank_wall_cell_start(r),
            wall_row_mask = wall_row_mask(r.cl), n_fluid_dev = r.cl.n_fluid_dev,
            stationary_walls = Val(opts.stationary_walls),
            vel_rho = vr, cell_overflow = cell_ov, spherical_row_clip = sc_eff,
            tensile_instability_control = opts.tic, shift_velocity = sv,
            free_surface_masks = fs_masks,
            density_gradient = r.sup.DensityGradient)
    else
        # Unpartitioned: `fluid_targets` holds ALL targets (fluid + wall).
        launch_interactions!(r.sup.dρdtI, r.gpu.Acceleration, r.gpu.Kernel, r.gpu.KernelGradient,
            r.sup.∇Cᵢ, r.sup.∇◌rᵢ, pos, rho, vel, r.gpu.Type, r.cl.CellStart, r.gpu.CellID,
            _rank_kernel_grid(r), step, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
            FlagKernel, FlagShift;
            threads = opts.threads, lanes = opts.lanes, boundary_forces = opts.bforces,
            pos_cells = pc, boundary_data = r.sup.boundary_data,
            radial = opts.radial, scalar_sps = opts.scalar_sps, preload_types = opts.preload_types,
            inverse_density = inv_d, pressure = p_c,
            frozen_particles = frz_val, include_gravity,
            periodicity = per, periodic_bounds = pbounds,
            always_inline = opts.always_inline, fastmath = opts.fastmath,
            target_indices = fluid_targets, target_count = length(fluid_targets),
            inplace_targets = Val(true),
            native_rigid = Val(nat_rigid), interaction_mass = imass,
            has_floating = Val(has_flt),
            predictor_output, corrector_output,
            cleaning = cln,
            pair_signal = ps, pair_signal_precleared,
            short_row_bit_walk = opts.short_row_bit_walk,
            boundary_mode,
            vel_rho = vr, cell_overflow = cell_ov, spherical_row_clip = sc_eff,
            tensile_instability_control = opts.tic, shift_velocity = sv,
            free_surface_masks = fs_masks,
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
                                record_telemetry::Bool = true,
                                nu0::Real = 0.0,
                                time_fraction::Union{Nothing, Float64} = nothing,
                                coeff_slot::Int = half ? 2 : 1)
    step_pair = steps isa Tuple ? steps : (steps, steps)
    use_antuono = SimDensityDiffusion isa AntuonoDensityDiffusion
    use_consistent = is_consistent_shifting(FlagShift)
    use_cleaning = ranks[1].cleaning !== nothing
    use_cp = ranks[1].cp !== nothing
    has_per = ranks[1].local_periodicity !== nothing || ranks[1].backing.slot_tag2 !== nothing || ranks[1].n_box_imgs > 0
    has_open = ranks[1].open_boundary !== nothing
    flag_shift = (!half && is_planar_shifting(FlagShift)) ? Val(false) : FlagShift
    overlap = opts.overlap_communication && !run_mdbc && !use_antuono && !use_consistent &&
              !use_cleaning && !use_cp && !has_per && !has_open && !opts.has_floating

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
            steps = step_pair, record_telemetry, use_compute_stream = !overlap)
    end
    if use_cp && GPUConservativePressure._cp_uses_var_mass(ranks[1].cp) && !isempty(ranks[1].cp.ws.pmass)
        T_cp = eltype(ranks[1].gpu.Density)
        m₀_cp = T_cp(SimConstants.m₀)
        ρ₀_cp = T_cp(SimConstants.ρ₀)
        for r in ranks
            ws_r = r.cp.ws
            if !ws_r.pmass_ready
                CUDA.device!(r.dev) do
                    fill!(ws_r.pmass, m₀_cp)
                    fill!(ws_r.pmass_half, m₀_cp)
                    if r.cp.cfg.uniform_initial_volume && r.n_total > 0
                        n_act_r = Int32(r.cl.partitioned && 0 <= r.cl.n_fluid <= r.n_total ? r.cl.n_fluid : r.n_total)
                        n_act_r > Int32(0) && GPUConservativePressure.equalize_particle_volumes!(
                            ws_r, r.gpu.Density, r.gpu.Type, m₀_cp, ρ₀_cp, n_act_r, Val(r.cl.partitioned))
                    end
                end
                ws_r.pmass_ready = true
            end
        end
        _exchange_halo_scalar!(ranks, r -> (half ? r.cp.ws.pmass_half : r.cp.ws.pmass),
            transfer_mode, telemetry; steps = step_pair, record_telemetry)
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
                    _launch_rank_interaction_subset!(r, r.interior_fluid_targets, r.interior_wall_targets,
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
                    if exchange_state && (ranks[1].n_send > 0 || ranks[2].n_send > 0) && !_dual_cp_seg_active(ranks)
                        CUDA.wait(r.halo_ready_ev, r.compute_stream)
                    end
                    _launch_rank_interaction_subset!(r, r.interface_fluid_targets, r.interface_wall_targets,
                        half, step_pair[r_idx], SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                        FlagKernel, flag_shift, boundary_mode, opts;
                        include_gravity, collect_pair_signal, pair_signal_precleared = true,
                        predictor_output = _pred_out(r), corrector_output = _corr_out_ifc(r))
                end
            end
        end
    else
        # Wait for incoming halo state on compute_stream (non-blocking GPU event wait).
        if exchange_state && (ranks[1].n_send > 0 || ranks[2].n_send > 0) && !_dual_cp_seg_active(ranks)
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
        # DivergenceCleaning: exchange halo psi (or half-step psi) alongside halo state!
        if use_cleaning
            _dual_exchange_cleaning_psi!(ranks, half, transfer_mode, telemetry; steps = step_pair, record_telemetry)
        end
        # Prepare rank-local periodic bounds when a non-split periodic axis is present.
        if ranks[1].local_periodicity !== nothing
            for r_idx in 1:2
                r = ranks[r_idx]
                pbounds = periodic_bounds(r.sup)
                pbounds === nothing && continue
                CUDA.device!(r.dev) do
                    CUDA.stream!(r.compute_stream) do
                        pos = half ? predictor_arrays(r.sup, r.gpu)[1] : r.gpu.Position
                        GPUKernels.launch_periodic_halo!(pbounds, pos, r.gpu.CellID, kernel_grid(r.cl), SimKernel.H, step_pair[r_idx])
                    end
                end
            end
        end
        # mDBC / UpdatedMDBC / SalihBC: correct owned wall particles using fresh halo fluid state, then exchange wall corrections.
        if run_mdbc
            _run_dual_mdbc!(ranks, step_pair, half, SimKernel, SimConstants, boundary_mode,
                opts.mdbc_threads, opts.mdbc_lanes, opts.use_cell_overflow, opts.sph_clip,
                transfer_mode, telemetry; record_telemetry,
                fraction = time_fraction === nothing ? (half ? 0.5 : 0.0) : time_fraction,
                coeff_slot)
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
                        per = r.local_periodicity
                        pbounds = periodic_bounds(r.sup)
                        sc_eff = per === nothing ? opts.sph_clip : Val(false)
                        for targets in (r.interior_fluid_targets, r.interface_fluid_targets)
                            isempty(targets) && continue
                            launch_renormalized_density_gradient!(r.sup.DensityGradient, pos, rho, r.gpu.Type,
                                r.cl.CellStart, r.gpu.CellID, _rank_kernel_grid(r), step_pair[r_idx], SimKernel, SimConstants;
                                threads = opts.threads, lanes = opts.lanes, pos_cells = pc,
                                inverse_density = inv_d, frozen_particles = Val(opts.frozen_particles),
                                periodicity = per, periodic_bounds = pbounds,
                                target_indices = targets, target_count = length(targets),
                                vel_rho = vr, fluid_only = Val(r.cl.partitioned && r.open_boundary === nothing),
                                cell_overflow = cell_ov, spherical_row_clip = sc_eff,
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
                    _launch_rank_interaction_subset!(r, r.interior_fluid_targets, r.interior_wall_targets,
                        half, step_pair[r_idx], SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                        FlagKernel, flag_shift, boundary_mode, opts;
                        include_gravity, collect_pair_signal, pair_signal_precleared = true,
                        predictor_output = _pred_out(r), corrector_output = _corr_out_int(r))
                    _launch_rank_interaction_subset!(r, r.interface_fluid_targets, r.interface_wall_targets,
                        half, step_pair[r_idx], SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                        FlagKernel, flag_shift, boundary_mode, opts;
                        include_gravity, collect_pair_signal, pair_signal_precleared = true,
                        predictor_output = _pred_out(r), corrector_output = _corr_out_ifc(r))
                end
            end
        end
    end

    # Distributed ConservativePressure delta (Block-PCG force/continuity + viscosity + TVF/ALE + floating reaction)
    if use_cp
        _dual_cp_delta!(ranks, half, step_pair, SimKernel, SimConstants, nu0, transfer_mode, telemetry;
            SingleNeighbor, sph_clip = opts.sph_clip, record_telemetry)
    end

    # External forces (applied directly on each rank's GPU; absent whenever fusion is active).
    for r_idx in 1:2
        r = ranks[r_idx]
        isempty(r.external_forces) && continue
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                pos, vel = half ? predictor_arrays(r.sup, r.gpu) : (r.gpu.Position, r.gpu.Velocity)
                if time_fraction === nothing
                    launch_external_forces!(r.external_forces, r.gpu.Acceleration, pos, vel,
                        r.gpu.Type, r.gpu.GroupMarker, step_pair[r_idx], SimConstants.g;
                        half_time = half, prepared = false, target_indices = r.owned_indices)
                else
                    launch_external_forces!(r.external_forces, r.gpu.Acceleration, pos, vel,
                        r.gpu.Type, r.gpu.GroupMarker, step_pair[r_idx], SimConstants.g;
                        time_fraction, prepared = false, target_indices = r.owned_indices)
                end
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
                                         halo_skin_trigger::Float64;
                                         force_rebuild::Bool = false,
                                         sync_stats::Bool = true,
                                         use_accum::Bool = false,
                                         dt_margin::Float64 = 1.0) where {D, T}
    # Relaxed non-sync step: accumulate local stats & advance device clock with ZERO inter-GPU barrier!
    if !sync_stats && use_accum
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    cell_ov = use_cell_overflow ? r.cl.cell_overflow : nothing
                    if fuse_corrector
                        nblk = Int32(r.n_int_corr_blocks + r.n_ifc_corr_blocks)
                        @cuda threads=GPUReductions.REDUCE_THREADS blocks=1 dual_local_stats_squared_kernel!(
                            r.local_stats_dev, r.fused_partials, nblk, SimKernel.h, cell_ov, r.step_state,
                            r.stats_accum_dev, r.window_steps_dev, r.next_dt_dev, Val(false), Val(false))
                    else
                        @cuda threads=GPUReductions.REDUCE_THREADS blocks=1 dual_local_stats_kernel!(
                            r.local_stats_dev, r.red.partial, Int32(r.red.nblocks), r.pair_signal, cell_ov, r.step_state,
                            r.stats_accum_dev, r.window_steps_dev, r.next_dt_dev, Val(false), Val(false))
                    end
                end
            end
        end
        return nothing
    end

    # Optional global timestep bounds from springs, rigid body controller, and divergence cleaning.
    has_flt = ranks[1].floating !== nothing && ranks[1].floating.active
    dt_lim = has_flt ? Float64(ranks[1].floating.spring_dt) : Inf
    if ranks[1].cleaning !== nothing
        clean_spd = _dual_cleaning_max_speed(ranks)
        cm = ranks[1].cleaning.model
        clean_dt = Float64(cm.courant) * Float64(SimKernel.h) / max(Float64(SimConstants.c₀), clean_spd)
        dt_lim = min(dt_lim, clean_dt)
    end
    seg = _dual_cp_seg_active(ranks)
    zero_copy_host = ranks[1].use_zero_copy_stats && transfer_mode === :host_staged &&
                     ranks[1].mapped_stats_local_dev !== nothing && ranks[2].mapped_stats_local_dev !== nothing
    zero_copy_same = ranks[1].use_zero_copy_stats && transfer_mode === :same_device && !seg && !_DUAL_FORCE_SEGMENTED_CP_GRAPH[]

    # 1. Local 1-block stats reduction + publish/send on each rank's compute_stream.
    for r_idx in 1:2
        r = ranks[r_idx]
        p_idx = 3 - r_idx
        p = ranks[p_idx]
        CUDA.device!(r.dev) do
            s = r.compute_stream
            CUDA.stream!(s) do
                cell_ov = use_cell_overflow ? r.cl.cell_overflow : nothing
                accum_arg = use_accum ? r.stats_accum_dev : nothing
                wsteps_arg = use_accum ? r.window_steps_dev : nothing
                if zero_copy_host
                    # Wait for peer to finish reading previous mapped slot, then write directly over PCIe!
                    seg || CUDA.wait(r.stats_free_ev, s)
                    out_buf = r.mapped_stats_local_dev::CuVector{T}
                    if fuse_corrector
                        nblk = Int32(r.n_int_corr_blocks + r.n_ifc_corr_blocks)
                        @cuda threads=GPUReductions.REDUCE_THREADS blocks=1 dual_local_stats_squared_kernel!(
                            out_buf, r.fused_partials, nblk, SimKernel.h, cell_ov, r.step_state,
                            accum_arg, wsteps_arg, r.next_dt_dev, Val(true), Val(true))
                    else
                        @cuda threads=GPUReductions.REDUCE_THREADS blocks=1 dual_local_stats_kernel!(
                            out_buf, r.red.partial, Int32(r.red.nblocks), r.pair_signal, cell_ov, r.step_state,
                            accum_arg, wsteps_arg, r.next_dt_dev, Val(true), Val(true))
                    end
                elseif zero_copy_same
                    seg || CUDA.wait(r.stats_free_ev, s)
                    if fuse_corrector
                        nblk = Int32(r.n_int_corr_blocks + r.n_ifc_corr_blocks)
                        @cuda threads=GPUReductions.REDUCE_THREADS blocks=1 dual_local_stats_squared_kernel!(
                            r.local_stats_dev, r.fused_partials, nblk, SimKernel.h, cell_ov, r.step_state,
                            accum_arg, wsteps_arg, r.next_dt_dev, Val(true), Val(false))
                    else
                        @cuda threads=GPUReductions.REDUCE_THREADS blocks=1 dual_local_stats_kernel!(
                            r.local_stats_dev, r.red.partial, Int32(r.red.nblocks), r.pair_signal, cell_ov, r.step_state,
                            accum_arg, wsteps_arg, r.next_dt_dev, Val(true), Val(false))
                    end
                else
                    if fuse_corrector
                        nblk = Int32(r.n_int_corr_blocks + r.n_ifc_corr_blocks)
                        @cuda threads=GPUReductions.REDUCE_THREADS blocks=1 dual_local_stats_squared_kernel!(
                            r.local_stats_dev, r.fused_partials, nblk, SimKernel.h, cell_ov, r.step_state,
                            accum_arg, wsteps_arg, r.next_dt_dev, Val(true), Val(false))
                    else
                        @cuda threads=GPUReductions.REDUCE_THREADS blocks=1 dual_local_stats_kernel!(
                            r.local_stats_dev, r.red.partial, Int32(r.red.nblocks), r.pair_signal, cell_ov, r.step_state,
                            accum_arg, wsteps_arg, r.next_dt_dev, Val(true), Val(false))
                    end
                    if !seg
                        CUDA.wait(r.stats_free_ev, s)
                        nbytes = 6 * sizeof(T)
                        if transfer_mode === :same_device
                            GC.@preserve r p CUDA.CUDACore.cuMemcpyDtoDAsync_v2(pointer(p.peer_stats_dev), pointer(r.local_stats_dev), nbytes, s)
                        elseif transfer_mode === :p2p
                            GC.@preserve r p CUDA.CUDACore.cuMemcpyPeerAsync(pointer(p.peer_stats_dev), p.ctx, pointer(r.local_stats_dev), r.ctx, nbytes, s)
                        else
                            GC.@preserve r unsafe_copyto!(pointer(r.host_stats_exchange.arr), pointer(r.local_stats_dev), 6; stream = s, async = true)
                        end
                    end
                end
                seg || CUDA.record(r.stats_sent_ev, s)
            end
        end
    end

    if seg
        _dual_seg_barrier!(ranks, () -> begin
            nbytes = 6 * sizeof(T)
            for r_idx in 1:2
                r = ranks[r_idx]
                p = ranks[3 - r_idx]
                CUDA.device!(r.dev) do
                    s = r.compute_stream
                    if !zero_copy_host && !zero_copy_same
                        CUDA.wait(r.stats_free_ev, s)
                        if transfer_mode === :same_device
                            GC.@preserve r p CUDA.CUDACore.cuMemcpyDtoDAsync_v2(pointer(p.peer_stats_dev), pointer(r.local_stats_dev), nbytes, s)
                        elseif transfer_mode === :p2p
                            GC.@preserve r p CUDA.CUDACore.cuMemcpyPeerAsync(pointer(p.peer_stats_dev), p.ctx, pointer(r.local_stats_dev), r.ctx, nbytes, s)
                        else
                            GC.@preserve r unsafe_copyto!(pointer(r.host_stats_exchange.arr), pointer(r.local_stats_dev), 6; stream = s, async = true)
                        end
                    end
                    CUDA.record(r.stats_sent_ev, s)
                end
            end
            for r_idx in 1:2
                r = ranks[r_idx]
                p = ranks[3 - r_idx]
                CUDA.device!(r.dev) do
                    s = r.compute_stream
                    CUDA.wait(p.stats_sent_ev, s)
                    if !zero_copy_host && !zero_copy_same && transfer_mode === :host_staged
                        GC.@preserve r p unsafe_copyto!(pointer(r.peer_stats_dev), pointer(p.host_stats_exchange.arr), 6; stream = s, async = true)
                    end
                end
            end
            nothing
        end)
    end

    # 2. Receive peer's 24-byte stats and run 1-thread canonical global finish on BOTH GPUs!
    for r_idx in 1:2
        r = ranks[r_idx]
        p_idx = 3 - r_idx
        p = ranks[p_idx]
        CUDA.device!(r.dev) do
            s = r.compute_stream
            seg || CUDA.wait(p.stats_sent_ev, s)
            CUDA.stream!(s) do
                s_loc, s_peer = if zero_copy_host
                    (r.mapped_stats_local_dev::CuVector{T}, r.mapped_stats_peer_dev::CuVector{T})
                elseif zero_copy_same
                    (r.local_stats_dev, p.local_stats_dev)
                else
                    if !seg && transfer_mode === :host_staged
                        GC.@preserve r p unsafe_copyto!(pointer(r.peer_stats_dev), pointer(p.host_stats_exchange.arr), 6; stream = s, async = true)
                    end
                    (r.local_stats_dev, r.peer_stats_dev)
                end
                s1 = r_idx == 1 ? s_loc : s_peer
                s2 = r_idx == 1 ? s_peer : s_loc
                rctrl = has_flt ? rigid_timestep_controller(r.floating, SimConstants) : nothing
                wsteps_arg = use_accum ? r.window_steps_dev : nothing
                @cuda threads=1 blocks=1 dual_global_finish_kernel!(
                    r.step_state, r.cum_d4_dev, r.next_dt_dev, s1, s2,
                    SimConstants.CFL, SimConstants.c₀, SimKernel.h,
                    rebuild_limit, rebuild_skin, halo_skin_trigger,
                    Val(legacy_timestep), Val(use_net_disp_rebuild), Val(use_cell_overflow),
                    dt_lim, rctrl, force_rebuild, wsteps_arg, dt_margin)
                seg || CUDA.record(p.stats_free_ev, s)
            end
        end
    end
    return nothing
end

# Enqueue ONE complete step directly on `r.step_state` (DeviceStep) with full fusion, overlap & physics!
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
                                        halo_skin_trigger::Float64,
                                        nu0::Real = 0.0,
                                        per_plan = nothing,
                                        density_observer = nothing,
                                        SimParticles = nothing,
                                        origin = zero(SVector{D, Float64}),
                                        sync_stats::Bool = true,
                                        use_accum::Bool = false,
                                        dt_margin::Float64 = 1.0) where {D, T}
    steps = (ranks[1].step_state, ranks[2].step_state)
    motion_active = ranks[1].motion.active || ranks[2].motion.active
    has_rot = ranks[1].rotation !== nothing
    has_floats = ranks[1].floating !== nothing && ranks[1].floating.active
    has_open = ranks[1].open_boundary !== nothing
    has_open_values = has_open && !(ranks[1].open_boundary.configuration isa SpinningInlet)
    has_cp = ranks[1].cp !== nothing
    is_salih = boundary_mode isa SalihBC

    # 1. Optional prescribed rotation / linear motion on owned particles.
    if has_rot
        _dual_launch_rotation!(ranks, false, steps, SimKernel;
            fraction = 0.0, coeff_slot = 1, use_cell_overflow = opts.use_cell_overflow)
        exchange_accepted = true
    end
    if motion_active
        for r_idx in 1:2
            r = ranks[r_idx]
            r.motion.active || continue
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    launch_motion!(r.gpu.Position, r.gpu.Velocity, r.gpu.Type, r.gpu.GroupMarker,
                        r.motion, r.step_state; pos_cells = r.sup.PosCells, CellID = r.gpu.CellID,
                        grid = _rank_kernel_grid(r), H = SimKernel.H,
                        vel_rho = accepted_vel_rho(r.gpu), Density = r.gpu.Density,
                        cell_overflow = opts.use_cell_overflow ? r.cl.cell_overflow : nothing,
                        target_indices = r.owned_indices)
                end
            end
        end
        exchange_accepted = true
    end
    if has_open_values
        _dual_open_boundary_values!(ranks, false, steps, SimKernel, SimConstants, boundary_mode,
            transfer_mode, telemetry; use_cell_overflow = opts.use_cell_overflow)
        exchange_accepted = false
    end

    # 2. Stage 1: accepted forces (+ fused predictor!) or pre-predictor mDBC (SingleNeighbor).
    if SingleNeighbor
        if UseMDBC
            if exchange_accepted
                _enqueue_halo_state_exchange!(ranks, false, SimKernel, SimConstants, boundary_mode,
                    transfer_mode, telemetry; use_cell_overflow = opts.use_cell_overflow,
                    steps, record_telemetry = false)
                if !_dual_cp_seg_active(ranks)
                    for r_idx in 1:2
                        CUDA.device!(ranks[r_idx].dev) do
                            CUDA.wait(ranks[r_idx].halo_ready_ev, ranks[r_idx].compute_stream)
                        end
                    end
                end
            end
            _run_dual_mdbc!(ranks, steps, false, SimKernel, SimConstants, boundary_mode,
                opts.mdbc_threads, opts.mdbc_lanes, opts.use_cell_overflow,
                opts.sph_clip, transfer_mode, telemetry; record_telemetry = false,
                fraction = 0.0, coeff_slot = 1)
        end
    else
        _dual_evaluate_forces!(ranks, false, steps, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
            FlagKernel, FlagShift, boundary_mode, opts, transfer_mode, telemetry;
            exchange_state = exchange_accepted, run_mdbc = UseMDBC,
            include_gravity = Val(false), collect_pair_signal = false,
            fuse_predictor, fuse_corrector = false, SingleNeighbor, cache_final,
            record_telemetry = false, nu0, time_fraction = 0.0, coeff_slot = 1)
        density_observer !== nothing && _dual_observe_density!(density_observer, :predictor_rate, ranks, SimParticles, origin, ranks[1].step_state)
    end

    # 2b. Floating body predictor update (before particle half-step / placement).
    if has_floats
        _dual_floating_update_and_place!(ranks, SimKernel, SimConstants, steps, false, transfer_mode;
            SingleNeighbor, cloned_boundary, use_mdbc = UseMDBC, is_salih,
            use_cell_overflow = opts.use_cell_overflow, place_particles = false, do_forces = !SingleNeighbor)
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
                        pos_cells = r.sup.PosCellsₙ⁺, CellID = r.gpu.CellID, grid = _rank_kernel_grid(r),
                        SimKernel, boundary_mode, reuse_predictors = false,
                        inverse_density = r.sup.InvDensityₙ⁺, pressure = r.sup.Pressureₙ⁺,
                        carried = SingleNeighbor, first_motion = false,
                        cleaning = cleaning_fields(r.cleaning, false),
                        vel_rho_half = vr_h,
                        cell_overflow = opts.use_cell_overflow ? r.cl.cell_overflow : nothing,
                        shift_velocity = r.sup.ShiftVelocity, ∇Cᵢ = r.sup.∇Cᵢ,
                        flag_shift = FlagShift, shift_velocity_out = r.sup.ShiftVelocityₙ⁺,
                        target_indices = r.owned_indices,
                        cp_ale = _dual_cp_ale_bundle(r))
                end
            end
        end
    end
    density_observer !== nothing && _dual_observe_density!(density_observer, :predictor_stored, ranks, SimParticles, origin, ranks[1].step_state)
    if has_floats
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    pos_h, vel_h = predictor_arrays(r.sup, r.gpu)
                    rho_h = predictor_density(r.sup, r.gpu)
                    vr_h = predictor_vel_rho(r.sup, r.gpu)
                    launch_floating_particles!(r.floating, pos_h, vel_h, r.gpu.Position,
                        r.gpu.Type, r.gpu.GroupMarker, r.step_state, false;
                        pos_cells = r.sup.PosCellsₙ⁺, CellID = r.gpu.CellID, grid = _rank_kernel_grid(r),
                        H = SimKernel.H, particle_ids = r.gpu.ID,
                        vel_rho = vr_h, Density = rho_h,
                        cell_overflow = opts.use_cell_overflow ? r.cl.cell_overflow : nothing)
                end
            end
        end
    end
    if has_rot
        _dual_launch_rotation!(ranks, true, steps, SimKernel;
            fraction = 0.5, coeff_slot = 2, use_cell_overflow = opts.use_cell_overflow)
    end
    if has_open_values
        _dual_open_boundary_values!(ranks, true, steps, SimKernel, SimConstants, boundary_mode,
            transfer_mode, telemetry; use_cell_overflow = opts.use_cell_overflow)
    end

    # 4. Stage 2 (Corrector): exchange predictor halo + evaluate corrector (+ fused final step!).
    _dual_evaluate_forces!(ranks, true, steps, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
        FlagKernel, FlagShift, boundary_mode, opts, transfer_mode, telemetry;
        exchange_state = !has_open_values, run_mdbc = cloned_boundary,
        include_gravity = Val(false), collect_pair_signal = !legacy_timestep,
        fuse_predictor = false, fuse_corrector, SingleNeighbor, cache_final,
        record_telemetry = false, nu0, time_fraction = 0.5, coeff_slot = 2)
    density_observer !== nothing && _dual_observe_density!(density_observer, :corrector_rate, ranks, SimParticles, origin, ranks[1].step_state)

    if has_floats
        _dual_floating_update_and_place!(ranks, SimKernel, SimConstants, steps, true, transfer_mode;
            SingleNeighbor, cloned_boundary, use_mdbc = UseMDBC, is_salih,
            use_cell_overflow = opts.use_cell_overflow, place_particles = false, do_forces = true)
    end
    if has_rot
        _dual_launch_rotation!(ranks, false, steps, SimKernel;
            fraction = 1.0, coeff_slot = 3, use_cell_overflow = opts.use_cell_overflow)
    end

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
                        boundary_mode, ghost_points = isempty(r.gpu.GhostPoints) ? nothing : r.gpu.GhostPoints,
                        ghost_normals = isempty(r.gpu.GhostNormals) ? nothing : r.gpu.GhostNormals,
                        boundary_slots = r.gpu.BoundarySlot,
                        pos_cells = r.sup.PosCells, CellID = r.gpu.CellID, grid = _rank_kernel_grid(r),
                        commit_step = false,
                        inverse_density = r.sup.InvDensityₙ⁺,
                        next_inverse_density = cache_final ? r.sup.InvDensity : nothing,
                        next_pressure = cache_final ? r.sup.Pressure : nothing,
                        damping = r.damping, cleaning = cleaning_fields(r.cleaning, false),
                        pair_signal = r.pair_signal,
                        vel_rho = accepted_vel_rho(r.gpu),
                        cell_overflow = opts.use_cell_overflow ? r.cl.cell_overflow : nothing,
                        vel_rho_half = vr_h,
                        shift_velocity = r.sup.ShiftVelocity,
                        shift_velocity_in = r.sup.ShiftVelocityₙ⁺,
                        target_indices = r.owned_indices,
                        cp_ale = _dual_cp_ale_bundle(r))
                end
            end
        end
    end
    if has_cp
        _dual_cp_projection!(ranks, steps, SimKernel, SimConstants, boundary_mode,
            transfer_mode, telemetry; cache_final, sph_clip = opts.sph_clip,
            use_cell_overflow = opts.use_cell_overflow, record_telemetry = false)
    end
    density_observer !== nothing && _dual_observe_density!(density_observer, :corrector_stored, ranks, SimParticles, origin, ranks[1].step_state)
    if has_floats
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    launch_floating_particles!(r.floating, r.gpu.Position, r.gpu.Velocity, r.gpu.Position,
                        r.gpu.Type, r.gpu.GroupMarker, r.step_state, true;
                        pos_cells = r.sup.PosCells, CellID = r.gpu.CellID, grid = _rank_kernel_grid(r),
                        H = SimKernel.H, particle_ids = r.gpu.ID,
                        vel_rho = accepted_vel_rho(r.gpu), Density = r.gpu.Density,
                        cell_overflow = opts.use_cell_overflow ? r.cl.cell_overflow : nothing)
                    if UseMDBC && !is_salih
                        launch_refresh_floating_ghosts!(r.gpu, _dual_floating_mdbc_pose(r, false), r.step_state)
                    end
                end
            end
        end
    end

    # Periodic wrap & open-boundary emission/retirement events
    force_rebuild = false
    if per_plan !== nothing && per_plan.active
        force_rebuild |= _dual_wrap_periodic_owned!(ranks, per_plan)
    end
    if has_open
        force_rebuild |= _dual_open_boundary_events!(ranks, SimKernel, SimConstants, steps)
    end

    # 6. On-device 24-byte stats exchange + canonical global finish kernel on BOTH GPUs!
    _dual_enqueue_stats_and_finish!(ranks, SimKernel, SimConstants, transfer_mode,
        fuse_corrector, legacy_timestep, use_net_disp_rebuild, opts.use_cell_overflow,
        rebuild_limit, rebuild_skin, halo_skin_trigger;
        force_rebuild, sync_stats = sync_stats || force_rebuild, use_accum, dt_margin)
    return nothing
end

# Capture a single-stream CUDA graph and either patch an existing `CuGraphExec`
# in-place via `CUDA.update` (`cuGraphExecUpdate`) or instantiate a fresh one.
function _capture_or_update_single_stream(s::CuStream, old_exec::Union{Nothing, CUDA.CuGraphExec}, fn,
                                          telemetry::DualSimTelemetry)
    g = CUDA.stream!(s) do
        CUDA.capture(; flags = CUDA.STREAM_CAPTURE_MODE_RELAXED, throw_error = true) do
            fn()
        end
    end
    if old_exec !== nothing
        if CUDA.update(old_exec, g; throw_error = false)
            telemetry.graph_updates += 1
            return old_exec
        end
    end
    exec = CUDA.instantiate(g)
    telemetry.graph_instantiations += 1
    return exec
end

# Pre-convert raw arguments and launch a single kernel on `s` without `take_ownership!`
# cross-stream queries during CUDA graph capture.
@inline function _launch_preconverted!(s::CuStream, k, dev_args, raw_args, threads::Int, blocks::Int)
    GC.@preserve raw_args k(dev_args...; threads, blocks, stream = s)
    return nothing
end

# Capture or in-place update (`cuGraphExecUpdate`) per-rank single-stream phase
# graphs for the current rebuild's exact pointers and partition sizes.
# Returns `true` on success, `false` on fallback.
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
                                    halo_skin_trigger::Float64,
                                    use_accum::Bool = false,
                                    dt_margin::Float64 = 1.0) where {D, T}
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
    zero_copy_host = ranks[1].use_zero_copy_stats && transfer_mode === :host_staged &&
                     ranks[1].mapped_stats_local_dev !== nothing && ranks[2].mapped_stats_local_dev !== nothing
    zero_copy_same = ranks[1].use_zero_copy_stats && transfer_mode === :same_device
    had_prev = (ranks[1].graphs !== nothing && ranks[2].graphs !== nothing)

    try
        captured = ntuple(2) do r_idx
            r = ranks[r_idx]
            p_idx = 3 - r_idx
            p = ranks[p_idx]
            old_g = r.graphs
            CUDA.device!(r.dev) do
                s_comp = r.compute_stream
                s_copy = r.copy_stream
                cell_ov = opts.use_cell_overflow ? r.cl.cell_overflow : nothing
                kgrid = _rank_kernel_grid(r)

                # Helper: capture/update pack+send graph on `copy_stream` for accepted (half=false) or predictor (half=true).
                function _cap_pack_send(half::Bool, old_exec)
                    fluid_only = !half || cloned_boundary
                    n_s = fluid_only ? r.n_send_state : r.n_send
                    s_idx = fluid_only ? r.send_state_indices : r.send_indices
                    n_s == 0 && return nothing
                    pos, vel, rho, vr = if half
                        ph, vh = predictor_arrays(r.sup, r.gpu)
                        (ph, vh, predictor_density(r.sup, r.gpu), predictor_vel_rho(r.sup, r.gpu))
                    else
                        (r.gpu.Position, r.gpu.Velocity, r.gpu.Density, accepted_vel_rho(r.gpu))
                    end
                    if r.quantized_halo
                        dst16 = _state16_view(r.send_state_buf, n_s)
                        raw = (dst16, pos, vel, rho, vr, s_idx, Int32(n_s), Float32(SimConstants.ρ₀), r.step_state, nothing)
                        dev_a = map(CUDA.cudaconvert, raw)
                        k_pack = @cuda launch=false dual_pack_halo_state16_kernel!(dev_a...)
                        nb = cld(n_s, 256)
                        nbytes = n_s * sizeof(eltype(dst16))
                        return _capture_or_update_single_stream(s_copy, old_exec, () -> begin
                            _launch_preconverted!(s_copy, k_pack, dev_a, raw, 256, nb)
                            if transfer_mode === :same_device
                                GC.@preserve r p CUDA.CUDACore.cuMemcpyDtoDAsync_v2(pointer(p.recv_state_buf), pointer(r.send_state_buf), nbytes, s_copy)
                            elseif transfer_mode === :p2p
                                GC.@preserve r p CUDA.CUDACore.cuMemcpyPeerAsync(pointer(p.recv_state_buf), p.ctx, pointer(r.send_state_buf), r.ctx, nbytes, s_copy)
                            else
                                GC.@preserve r unsafe_copyto!(pointer(r.host_state16_stage.arr), pointer(dst16), n_s; stream = s_copy, async = true)
                            end
                        end, telemetry)
                    end
                    raw = (r.send_state_buf, pos, vel, rho, vr, s_idx, Int32(n_s), r.step_state, nothing)
                    dev_a = map(CUDA.cudaconvert, raw)
                    k_pack = @cuda launch=false dual_pack_halo_state_kernel!(dev_a...)
                    nb = cld(n_s, 256)
                    nbytes = n_s * sizeof(eltype(r.send_state_buf))
                    return _capture_or_update_single_stream(s_copy, old_exec, () -> begin
                        _launch_preconverted!(s_copy, k_pack, dev_a, raw, 256, nb)
                        if transfer_mode === :same_device
                            GC.@preserve r p CUDA.CUDACore.cuMemcpyDtoDAsync_v2(pointer(p.recv_state_buf), pointer(r.send_state_buf), nbytes, s_copy)
                        elseif transfer_mode === :p2p
                            GC.@preserve r p CUDA.CUDACore.cuMemcpyPeerAsync(pointer(p.recv_state_buf), p.ctx, pointer(r.send_state_buf), r.ctx, nbytes, s_copy)
                        else
                            GC.@preserve r unsafe_copyto!(pointer(r.host_state_stage.arr), pointer(r.send_state_buf), n_s; stream = s_copy, async = true)
                        end
                    end, telemetry)
                end

                function _cap_recv_unpack(half::Bool, old_exec)
                    fluid_only = !half || cloned_boundary
                    n_r = fluid_only ? r.n_recv_state : r.n_recv
                    r_idx_buf = fluid_only ? r.recv_state_indices : r.recv_indices
                    n_r == 0 && return nothing
                    pos, vel, rho, vr, pc, inv_d, p_c = if half
                        ph, vh = predictor_arrays(r.sup, r.gpu)
                        (ph, vh, predictor_density(r.sup, r.gpu), predictor_vel_rho(r.sup, r.gpu),
                         r.sup.PosCellsₙ⁺, r.sup.InvDensityₙ⁺, r.sup.Pressureₙ⁺)
                    else
                        (r.gpu.Position, r.gpu.Velocity, r.gpu.Density, accepted_vel_rho(r.gpu),
                         r.sup.PosCells, r.sup.InvDensity, r.sup.Pressure)
                    end
                    ov_slot = Int32(half ? 2 : 1)
                    if r.quantized_halo
                        src16 = _state16_view(r.recv_state_buf, n_r)
                        raw = (pos, vel, rho, vr, pc, inv_d, p_c,
                               r.gpu.Type, r.gpu.CellID, kgrid, SimKernel.H,
                               cell_ov, ov_slot, SimConstants, boundary_mode,
                               src16, r_idx_buf, Int32(n_r), r.step_state)
                        dev_a = map(CUDA.cudaconvert, raw)
                        k_unp = @cuda launch=false dual_unpack_halo_state16_kernel!(dev_a...)
                        nb = cld(n_r, 256)
                        return _capture_or_update_single_stream(s_copy, old_exec, () -> begin
                            if transfer_mode === :host_staged
                                GC.@preserve r p unsafe_copyto!(pointer(src16), pointer(p.host_state16_stage.arr), n_r; stream = s_copy, async = true)
                            end
                            _launch_preconverted!(s_copy, k_unp, dev_a, raw, 256, nb)
                        end, telemetry)
                    end
                    raw = (pos, vel, rho, vr, pc, inv_d, p_c,
                           r.gpu.Type, r.gpu.CellID, kgrid, SimKernel.H,
                           cell_ov, ov_slot, SimConstants, boundary_mode,
                           r.recv_state_buf, r_idx_buf, Int32(n_r), r.step_state)
                    dev_a = map(CUDA.cudaconvert, raw)
                    k_unp = @cuda launch=false dual_unpack_halo_state_kernel!(dev_a...)
                    nb = cld(n_r, 256)
                    return _capture_or_update_single_stream(s_copy, old_exec, () -> begin
                        if transfer_mode === :host_staged
                            GC.@preserve r p unsafe_copyto!(pointer(r.recv_state_buf), pointer(p.host_state_stage.arr), n_r; stream = s_copy, async = true)
                        end
                        _launch_preconverted!(s_copy, k_unp, dev_a, raw, 256, nb)
                    end, telemetry)
                end

                function _cap_mdbc_send(half::Bool, old_exec)
                    (r.n_owned_ghosts == 0 && r.n_send_walls == 0 && !(boundary_mode isa SalihBC && r.n_halo_walls > 0)) && return nothing
                    pos, vel, rho, vr, pc, inv_d, p_c = if half
                        ph, vh = predictor_arrays(r.sup, r.gpu)
                        (ph, vh, predictor_density(r.sup, r.gpu), predictor_vel_rho(r.sup, r.gpu),
                         r.sup.PosCellsₙ⁺, r.sup.InvDensityₙ⁺, r.sup.Pressureₙ⁺)
                    else
                        (r.gpu.Position, r.gpu.Velocity, r.gpu.Density, accepted_vel_rho(r.gpu),
                         r.sup.PosCells, r.sup.InvDensity, r.sup.Pressure)
                    end
                    owned_gidx = _subcu(r.gpu.GhostIndex, r.n_owned_ghosts)
                    return _capture_or_update_single_stream(s_comp, old_exec, () -> begin
                        boundary_mode isa SalihBC && launch_fluid_wall_normals!(r.sup.boundary_data, pos, r.gpu.Type, r.gpu.CellID,
                            r.cl.partitioned ? _rank_wall_cell_start(r) : r.cl.CellStart, kgrid, r.step_state, SimKernel;
                            wall_row_mask = wall_row_mask(r.cl))
                        if r.n_owned_ghosts > 0
                            if boundary_mode isa SalihBC
                                launch_salih_bc!(rho, pos, vel, owned_gidx, r.gpu.Type,
                                    r.cl.CellStart, kgrid, r.step_state, SimKernel, SimConstants,
                                    r.sup.boundary_data;
                                    threads = opts.mdbc_threads, motion = r.motion, groups = r.gpu.GroupMarker,
                                    inverse_density = inv_d, pressure = p_c,
                                    fluid_only = Val(r.cl.partitioned), vel_rho = vr,
                                    cell_overflow = cell_ov, spherical_row_clip = opts.sph_clip)
                            elseif cloned_boundary
                                launch_updated_mdbc!(rho, pos, vel, r.gpu.GhostPoints, r.gpu.GhostNormals,
                                    owned_gidx, r.gpu.Type, r.cl.CellStart, kgrid, r.step_state,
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
                                    r.cl.CellStart, kgrid, r.step_state, SimKernel, SimConstants;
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
                    end, telemetry)
                end

                function _cap_mdbc_recv(half::Bool, old_exec)
                    r.n_recv_walls == 0 && return nothing
                    vel, rho, vr, inv_d, p_c = if half
                        _, vh = predictor_arrays(r.sup, r.gpu)
                        (vh, predictor_density(r.sup, r.gpu), predictor_vel_rho(r.sup, r.gpu),
                         r.sup.InvDensityₙ⁺, r.sup.Pressureₙ⁺)
                    else
                        (r.gpu.Velocity, r.gpu.Density, accepted_vel_rho(r.gpu),
                         r.sup.InvDensity, r.sup.Pressure)
                    end
                    return _capture_or_update_single_stream(s_comp, old_exec, () -> begin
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
                    end, telemetry)
                end

                # 1. Motion graph (if active)
                g_motion = if r.motion.active
                    _capture_or_update_single_stream(s_comp, old_g === nothing ? nothing : old_g.g_motion, () -> begin
                        launch_motion!(r.gpu.Position, r.gpu.Velocity, r.gpu.Type, r.gpu.GroupMarker,
                            r.motion, r.step_state; pos_cells = r.sup.PosCells, CellID = r.gpu.CellID,
                            grid = kgrid, H = SimKernel.H,
                            vel_rho = accepted_vel_rho(r.gpu), Density = r.gpu.Density,
                            cell_overflow = cell_ov, target_indices = r.owned_indices)
                    end, telemetry)
                else
                    nothing
                end

                # 2. Stage 1 pack/unpack & mDBC graphs
                need_s1_halo = !SingleNeighbor || UseMDBC
                g_pack1 = need_s1_halo ? _cap_pack_send(false, old_g === nothing ? nothing : old_g.g_pack1) : nothing
                g_unpack1 = need_s1_halo ? _cap_recv_unpack(false, old_g === nothing ? nothing : old_g.g_unpack1) : nothing
                g_mdbc1_send = UseMDBC ? _cap_mdbc_send(false, old_g === nothing ? nothing : old_g.g_mdbc1_send) : nothing
                g_mdbc1_recv = UseMDBC ? _cap_mdbc_recv(false, old_g === nothing ? nothing : old_g.g_mdbc1_recv) : nothing

                pred_out = fuse_predictor ? _dual_predictor_output(r, SimKernel, boundary_mode, flag_shift1, opts.use_cell_overflow) : nothing

                # Stage 1 interior graph (runs in parallel with `g_pack1` + DMA + `g_unpack1` when overlapped!)
                g_int1 = if overlap1 && (!isempty(r.interior_fluid_targets) || !isempty(r.interior_wall_targets))
                    _capture_or_update_single_stream(s_comp, old_g === nothing ? nothing : old_g.g_int1, () -> begin
                        _launch_rank_interaction_subset!(r, r.interior_fluid_targets, r.interior_wall_targets,
                            false, r.step_state, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                            FlagKernel, flag_shift1, boundary_mode, opts;
                            include_gravity = Val(false), collect_pair_signal = false,
                            pair_signal_precleared = true, predictor_output = pred_out)
                    end, telemetry)
                else
                    nothing
                end

                # Stage 1 remaining compute (+ external forces + half_step if unfused)
                g_s1_compute = _capture_or_update_single_stream(s_comp, old_g === nothing ? nothing : old_g.g_s1_compute, () -> begin
                    if !SingleNeighbor
                        if !overlap1
                            _launch_rank_interaction_subset!(r, r.interior_fluid_targets, r.interior_wall_targets,
                                false, r.step_state, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                FlagKernel, flag_shift1, boundary_mode, opts;
                                include_gravity = Val(false), collect_pair_signal = false,
                                pair_signal_precleared = true, predictor_output = pred_out)
                        end
                        _launch_rank_interaction_subset!(r, r.interface_fluid_targets, r.interface_wall_targets,
                            false, r.step_state, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                            FlagKernel, flag_shift1, boundary_mode, opts;
                            include_gravity = Val(false), collect_pair_signal = false,
                            pair_signal_precleared = true, predictor_output = pred_out)
                        if !isempty(r.external_forces)
                            launch_external_forces!(r.external_forces, r.gpu.Acceleration, r.gpu.Position, r.gpu.Velocity,
                                r.gpu.Type, r.gpu.GroupMarker, r.step_state, SimConstants.g;
                                half_time = false, prepared = false, target_indices = r.owned_indices)
                        end
                    end
                    if !fuse_predictor
                        pos_h, vel_h = predictor_arrays(r.sup, r.gpu)
                        rho_h = predictor_density(r.sup, r.gpu)
                        vr_h = predictor_vel_rho(r.sup, r.gpu)
                        launch_half_step!(pos_h, vel_h, rho_h,
                            r.gpu.Position, r.gpu.Velocity, r.gpu.Acceleration, r.gpu.Density, r.sup.dρdtI,
                            r.gpu.Type, r.gpu.GroupMarker, r.motion, r.step_state, SimConstants;
                            pos_cells = r.sup.PosCellsₙ⁺, CellID = r.gpu.CellID, grid = kgrid,
                            SimKernel, boundary_mode, reuse_predictors = false,
                            inverse_density = r.sup.InvDensityₙ⁺, pressure = r.sup.Pressureₙ⁺,
                            carried = SingleNeighbor, first_motion = false,
                            vel_rho_half = vr_h, cell_overflow = cell_ov,
                            shift_velocity = r.sup.ShiftVelocity, ∇Cᵢ = r.sup.∇Cᵢ,
                            flag_shift = FlagShift, shift_velocity_out = r.sup.ShiftVelocityₙ⁺,
                            target_indices = r.owned_indices)
                    end
                end, telemetry)

                # 3. Stage 2 pack/unpack & predictor mDBC graphs
                g_pack2 = _cap_pack_send(true, old_g === nothing ? nothing : old_g.g_pack2)
                g_unpack2 = _cap_recv_unpack(true, old_g === nothing ? nothing : old_g.g_unpack2)
                g_mdbc2_send = cloned_boundary ? _cap_mdbc_send(true, old_g === nothing ? nothing : old_g.g_mdbc2_send) : nothing
                g_mdbc2_recv = cloned_boundary ? _cap_mdbc_recv(true, old_g === nothing ? nothing : old_g.g_mdbc2_recv) : nothing

                corr_int = fuse_corrector && r.n_int_corr_blocks > 0 ?
                    _dual_corrector_output(r, boundary_mode, flag_shift2, SingleNeighbor, opts.use_cell_overflow, cache_final,
                        _subcu_offset(r.fused_partials, 0, r.n_int_corr_blocks)) : nothing
                corr_ifc = fuse_corrector && r.n_ifc_corr_blocks > 0 ?
                    _dual_corrector_output(r, boundary_mode, flag_shift2, SingleNeighbor, opts.use_cell_overflow, cache_final,
                        _subcu_offset(r.fused_partials, r.n_int_corr_blocks, r.n_ifc_corr_blocks)) : nothing

                # Stage 2 interior graph (runs in parallel with `g_pack2` + DMA + `g_unpack2` when overlapped!)
                g_int2 = if overlap2 && (!isempty(r.interior_fluid_targets) || !isempty(r.interior_wall_targets))
                    _capture_or_update_single_stream(s_comp, old_g === nothing ? nothing : old_g.g_int2, () -> begin
                        if !legacy_timestep && !fuse_corrector && r.pair_signal !== nothing
                            reset_pair_signal!(r.pair_signal, r.step_state)
                        end
                        _launch_rank_interaction_subset!(r, r.interior_fluid_targets, r.interior_wall_targets,
                            true, r.step_state, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                            FlagKernel, flag_shift2, boundary_mode, opts;
                            include_gravity = Val(false), collect_pair_signal = !legacy_timestep,
                            pair_signal_precleared = true, corrector_output = corr_int)
                    end, telemetry)
                else
                    nothing
                end

                function _enqueue_s2_body!()
                    if g_int2 === nothing && !legacy_timestep && !fuse_corrector && r.pair_signal !== nothing
                        reset_pair_signal!(r.pair_signal, r.step_state)
                    end
                    if !overlap2
                        _launch_rank_interaction_subset!(r, r.interior_fluid_targets, r.interior_wall_targets,
                            true, r.step_state, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                            FlagKernel, flag_shift2, boundary_mode, opts;
                            include_gravity = Val(false), collect_pair_signal = !legacy_timestep,
                            pair_signal_precleared = true, corrector_output = corr_int)
                    end
                    _launch_rank_interaction_subset!(r, r.interface_fluid_targets, r.interface_wall_targets,
                        true, r.step_state, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                        FlagKernel, flag_shift2, boundary_mode, opts;
                        include_gravity = Val(false), collect_pair_signal = !legacy_timestep,
                        pair_signal_precleared = true, corrector_output = corr_ifc)
                    if !isempty(r.external_forces)
                        pos_h, vel_h = predictor_arrays(r.sup, r.gpu)
                        launch_external_forces!(r.external_forces, r.gpu.Acceleration, pos_h, vel_h,
                            r.gpu.Type, r.gpu.GroupMarker, r.step_state, SimConstants.g;
                            half_time = true, prepared = false, target_indices = r.owned_indices)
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
                            pos_cells = r.sup.PosCells, CellID = r.gpu.CellID, grid = kgrid,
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
                    end
                end

                accum_arg = use_accum ? r.stats_accum_dev : nothing
                wsteps_arg = use_accum ? r.window_steps_dev : nothing

                # Stage 2 remaining compute + final_step (if unfused) + 1-block local stats + 24B stats publish/send!
                g_s2_compute_stats_send = _capture_or_update_single_stream(s_comp,
                        old_g === nothing ? nothing : old_g.g_s2_compute_stats_send, () -> begin
                    _enqueue_s2_body!()
                    stats_out = zero_copy_host ? (r.mapped_stats_local_dev::CuVector{T}) : r.local_stats_dev
                    flush_val = Val(zero_copy_host)
                    if !fuse_corrector
                        @cuda threads=GPUReductions.REDUCE_THREADS blocks=1 dual_local_stats_kernel!(
                            stats_out, r.red.partial, Int32(r.red.nblocks), r.pair_signal, cell_ov, r.step_state,
                            accum_arg, wsteps_arg, r.next_dt_dev, Val(true), flush_val)
                    else
                        nblk = Int32(r.n_int_corr_blocks + r.n_ifc_corr_blocks)
                        @cuda threads=GPUReductions.REDUCE_THREADS blocks=1 dual_local_stats_squared_kernel!(
                            stats_out, r.fused_partials, nblk, SimKernel.h, cell_ov, r.step_state,
                            accum_arg, wsteps_arg, r.next_dt_dev, Val(true), flush_val)
                    end
                    if !zero_copy_host && !zero_copy_same
                        nbytes = 6 * sizeof(T)
                        if transfer_mode === :same_device
                            GC.@preserve r p CUDA.CUDACore.cuMemcpyDtoDAsync_v2(pointer(p.peer_stats_dev), pointer(r.local_stats_dev), nbytes, s_comp)
                        elseif transfer_mode === :p2p
                            GC.@preserve r p CUDA.CUDACore.cuMemcpyPeerAsync(pointer(p.peer_stats_dev), p.ctx, pointer(r.local_stats_dev), r.ctx, nbytes, s_comp)
                        else
                            GC.@preserve r unsafe_copyto!(pointer(r.host_stats_exchange.arr), pointer(r.local_stats_dev), 6; stream = s_comp, async = true)
                        end
                    end
                end, telemetry)

                # Optional Stage 2 barrier-free local-step graph when `dt_sync_every > 1`!
                g_s2_compute_local = if use_accum
                    _capture_or_update_single_stream(s_comp,
                            old_g === nothing ? nothing : old_g.g_s2_compute_local, () -> begin
                        _enqueue_s2_body!()
                        if !fuse_corrector
                            @cuda threads=GPUReductions.REDUCE_THREADS blocks=1 dual_local_stats_kernel!(
                                r.local_stats_dev, r.red.partial, Int32(r.red.nblocks), r.pair_signal, cell_ov, r.step_state,
                                r.stats_accum_dev, r.window_steps_dev, r.next_dt_dev, Val(false), Val(false))
                        else
                            nblk = Int32(r.n_int_corr_blocks + r.n_ifc_corr_blocks)
                            @cuda threads=GPUReductions.REDUCE_THREADS blocks=1 dual_local_stats_squared_kernel!(
                                r.local_stats_dev, r.fused_partials, nblk, SimKernel.h, cell_ov, r.step_state,
                                r.stats_accum_dev, r.window_steps_dev, r.next_dt_dev, Val(false), Val(false))
                        end
                    end, telemetry)
                else
                    nothing
                end

                # 4. On-device 24B stats receive + canonical 1-thread global finish!
                g_finish = _capture_or_update_single_stream(s_comp, old_g === nothing ? nothing : old_g.g_finish, () -> begin
                    s_loc, s_peer = if zero_copy_host
                        (r.mapped_stats_local_dev::CuVector{T}, r.mapped_stats_peer_dev::CuVector{T})
                    elseif zero_copy_same
                        (r.local_stats_dev, p.local_stats_dev)
                    else
                        if transfer_mode === :host_staged
                            GC.@preserve r p unsafe_copyto!(pointer(r.peer_stats_dev), pointer(p.host_stats_exchange.arr), 6; stream = s_comp, async = true)
                        end
                        (r.local_stats_dev, r.peer_stats_dev)
                    end
                    s1 = r_idx == 1 ? s_loc : s_peer
                    s2 = r_idx == 1 ? s_peer : s_loc
                    @cuda threads=1 blocks=1 dual_global_finish_kernel!(
                        r.step_state, r.cum_d4_dev, r.next_dt_dev, s1, s2,
                        SimConstants.CFL, SimConstants.c₀, SimKernel.h,
                        rebuild_limit, rebuild_skin, halo_skin_trigger,
                        Val(legacy_timestep), Val(use_net_disp_rebuild), Val(opts.use_cell_overflow),
                        Inf, nothing, false, wsteps_arg, dt_margin)
                end, telemetry)

                DualStepGraphs(g_motion, g_pack1, g_unpack1, g_mdbc1_send, g_mdbc1_recv, g_int1, g_s1_compute,
                    g_pack2, g_unpack2, g_mdbc2_send, g_mdbc2_recv, g_int2,
                    g_s2_compute_stats_send, g_s2_compute_local, g_finish)
            end
        end
        ranks[1].graphs = captured[1]
        ranks[2].graphs = captured[2]
        ranks[1].graphs_dirty = false
        ranks[2].graphs_dirty = false
        if !had_prev
            telemetry.total_captured_graphs = _count_captured_graphs(captured[1]) + _count_captured_graphs(captured[2])
        else
            telemetry.total_captured_graphs = max(telemetry.total_captured_graphs,
                _count_captured_graphs(captured[1]) + _count_captured_graphs(captured[2]))
        end
        return true
    catch err
        telemetry.graph_capture_failures += 1
        if telemetry.graph_capture_error === nothing
            telemetry.graph_capture_error = sprint(showerror, err)
        end
        ranks[1].graphs = nothing
        ranks[2].graphs = nothing
        ranks[1].graphs_dirty = true
        ranks[2].graphs_dirty = true
        return false
    end
end

function _dual_capture_cp_segmented_graph!(ranks::Tuple{DualRankState, DualRankState},
                                           fn, telemetry::DualSimTelemetry)
    r1, r2 = ranks[1], ranks[2]
    old_seg = r1.cp_seg_graph
    rec = DualSegmentedCPRecorder(CUDA.CuGraph[], CUDA.CuGraph[], Function[], true)
    gc_state = GC.enable(false)
    try
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.synchronize(r.compute_stream)
                CUDA.synchronize(r.copy_stream)
            end
        end
        r1.cp_dot_bank = 0
        r1.cp_seg_recorder = rec
        CUDA.device!(r1.dev) do; CUDA.CUDACore.cuStreamBeginCapture_v2(r1.compute_stream, CUDA.STREAM_CAPTURE_MODE_RELAXED); end
        CUDA.device!(r2.dev) do; CUDA.CUDACore.cuStreamBeginCapture_v2(r2.compute_stream, CUDA.STREAM_CAPTURE_MODE_RELAXED); end
        try
            fn()
        finally
            rec.active = false
            r1.cp_seg_recorder = nothing
        end
        g1_last = CUDA.device!(r1.dev) do; _dual_end_stream_capture(r1.compute_stream); end
        g2_last = CUDA.device!(r2.dev) do; _dual_end_stream_capture(r2.compute_stream); end
        push!(rec.graphs1, g1_last)
        push!(rec.graphs2, g2_last)
        GC.enable(gc_state)

        nseg = length(rec.graphs1)
        if old_seg !== nothing && length(old_seg.segments) == nseg
            all_updated = true
            for i in 1:nseg
                ok1 = CUDA.device!(r1.dev) do; CUDA.update(old_seg.segments[i].exec1, rec.graphs1[i]; throw_error = false); end
                ok2 = ok1 && (CUDA.device!(r2.dev) do; CUDA.update(old_seg.segments[i].exec2, rec.graphs2[i]; throw_error = false); end)
                if !ok2
                    all_updated = false
                    break
                end
            end
            if all_updated
                old_seg.barriers = rec.barriers
                telemetry.graph_updates += nseg
                r1.graphs_dirty = false
                r2.graphs_dirty = false
                return true
            end
        end

        segs = Vector{DualCPSegment}(undef, nseg)
        for i in 1:nseg
            e1 = CUDA.device!(r1.dev) do; CUDA.instantiate(rec.graphs1[i]); end
            e2 = CUDA.device!(r2.dev) do; CUDA.instantiate(rec.graphs2[i]); end
            segs[i] = DualCPSegment(e1, e2)
        end
        r1.cp_seg_graph = DualSegmentedCPGraph(segs, rec.barriers)
        r1.cp_step_graph = nothing
        telemetry.graph_instantiations += nseg
        r1.graphs_dirty = false
        r2.graphs_dirty = false
        telemetry.total_captured_graphs = max(telemetry.total_captured_graphs, 2 * nseg)
        return true
    catch err
        rec.active = false
        r1.cp_seg_recorder = nothing
        for r_idx in 1:2
            r = ranks[r_idx]
            try
                CUDA.device!(r.dev) do
                    href = Ref{CUDA.CUDACore.CUgraph}()
                    CUDA.CUDACore.unchecked_cuStreamEndCapture(r.compute_stream, href)
                end
            catch
            end
        end
        GC.enable(gc_state)
        telemetry.graph_capture_failures += 1
        if telemetry.graph_capture_error === nothing
            telemetry.graph_capture_error = sprint(showerror, err)
        end
        r1.cp_seg_graph = nothing
        r1.graphs_dirty = true
        r2.graphs_dirty = true
        return false
    end
end

function _dual_launch_cp_segmented_graph!(ranks::Tuple{DualRankState, DualRankState})
    r1, r2 = ranks[1], ranks[2]
    sg = r1.cp_seg_graph::DualSegmentedCPGraph
    segs = sg.segments
    bars = sg.barriers
    nseg = length(segs)
    @inbounds for i in 1:nseg
        seg = segs[i]
        CUDA.device!(r1.dev) do; CUDA.launch(seg.exec1, r1.compute_stream); end
        CUDA.device!(r2.dev) do; CUDA.launch(seg.exec2, r2.compute_stream); end
        if i < nseg
            bars[i]()
        end
    end
    # Mark both ranks' stats buffers free after final global finish completes.
    CUDA.device!(r1.dev) do; CUDA.record(r2.stats_free_ev, r1.compute_stream); end
    CUDA.device!(r2.dev) do; CUDA.record(r1.stats_free_ev, r2.compute_stream); end
    return nothing
end

const _DUAL_FORCE_SEGMENTED_CP_GRAPH = Ref(false)

function _dual_capture_cp_step_graph!(ranks::Tuple{DualRankState, DualRankState},
                                      fn, telemetry::DualSimTelemetry;
                                      transfer_mode::Symbol = :same_device,
                                      force_segmented::Bool = _DUAL_FORCE_SEGMENTED_CP_GRAPH[])
    if transfer_mode !== :same_device || force_segmented
        return _dual_capture_cp_segmented_graph!(ranks, fn, telemetry)
    end
    r1, r2 = ranks[1], ranks[2]
    s1 = r1.compute_stream
    old_s2 = r2.compute_stream
    old_exec = r1.cp_step_graph
    try
        CUDA.device!(r1.dev) do
            CUDA.synchronize(s1)
            CUDA.synchronize(old_s2)
            CUDA.synchronize(r1.copy_stream)
            CUDA.synchronize(r2.copy_stream)
            r2.compute_stream = s1
            r1.capturing_cp_graph = true
            graph = try
                CUDA.stream!(s1) do
                    CUDA.capture(; flags = CUDA.STREAM_CAPTURE_MODE_RELAXED, throw_error = true) do
                        # Re-record pre-synchronized "free" events inside the capture so CUDA stream-capture
                        # isolation sees every wait dependency originate inside this graph.
                        CUDA.record(r1.unpack_done_ev, s1); CUDA.record(r1.cp_dot_free_ev, s1); CUDA.record(r1.stats_free_ev, s1)
                        CUDA.record(r2.unpack_done_ev, s1); CUDA.record(r2.cp_dot_free_ev, s1); CUDA.record(r2.stats_free_ev, s1)
                        fn()
                    end
                end
            finally
                r1.capturing_cp_graph = false
                r2.compute_stream = old_s2
            end
            if old_exec !== nothing
                if CUDA.update(old_exec, graph; throw_error = false)
                    telemetry.graph_updates += 1
                    r1.graphs_dirty = false
                    r2.graphs_dirty = false
                    return true
                end
            end
            r1.cp_step_graph = CUDA.instantiate(graph)
            r1.cp_seg_graph = nothing
            telemetry.graph_instantiations += 1
            r1.graphs_dirty = false
            r2.graphs_dirty = false
            telemetry.total_captured_graphs = max(telemetry.total_captured_graphs, 1)
            return true
        end
    catch err
        r1.capturing_cp_graph = false
        r2.compute_stream = old_s2
        CUDA.device!(r1.dev) do
            CUDA.record(r1.unpack_done_ev, s1); CUDA.record(r1.cp_dot_free_ev, s1); CUDA.record(r1.stats_free_ev, s1)
            CUDA.record(r2.unpack_done_ev, old_s2); CUDA.record(r2.cp_dot_free_ev, old_s2); CUDA.record(r2.stats_free_ev, old_s2)
        end
        telemetry.graph_capture_failures += 1
        if telemetry.graph_capture_error === nothing
            telemetry.graph_capture_error = sprint(showerror, err)
        end
        r1.cp_step_graph = nothing
        r1.graphs_dirty = true
        r2.graphs_dirty = true
        return false
    end
end

function _dual_launch_cp_step_graph!(ranks::Tuple{DualRankState, DualRankState})
    r1 = ranks[1]
    if r1.cp_seg_graph !== nothing
        return _dual_launch_cp_segmented_graph!(ranks)
    end
    exec = r1.cp_step_graph::CUDA.CuGraphExec
    CUDA.device!(r1.dev) do
        CUDA.launch(exec, r1.compute_stream)
    end
    return nothing
end

# Replay ONE complete step across BOTH GPUs purely via captured `CuGraphExec` launches
# and GPU-side `CuEvent` stream waits (ZERO Julia `@cuda` launches, ZERO CPU sync!).
function _dual_launch_step_graphs!(ranks::Tuple{DualRankState, DualRankState},
                                   transfer_mode::Symbol;
                                   sync_stats::Bool = true)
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

    # Stage 2 remaining compute + local stats!
    if !sync_stats && gs[1].g_s2_compute_local !== nothing && gs[2].g_s2_compute_local !== nothing
        # Barrier-free non-sync step: ZERO inter-GPU event wait, ZERO g_finish!
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.launch(gs[r_idx].g_s2_compute_local, r.compute_stream)
            end
        end
        return nothing
    end

    # Sync step: publish 24B local stats -> wait peer -> canonical 1-thread global finish!
    for r_idx in 1:2
        r = ranks[r_idx]
        g = gs[r_idx]
        CUDA.device!(r.dev) do
            CUDA.wait(r.stats_free_ev, r.compute_stream)
            CUDA.launch(g.g_s2_compute_stats_send, r.compute_stream)
            CUDA.record(r.stats_sent_ev, r.compute_stream)
        end
    end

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
                _reset_stats_accum!(r)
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
    halo_d4_limit = 2.0 * halo_skin_trigger
    (dx >= rebuild_limit || cum_d4 >= halo_d4_limit) && return 1
    d4 = fh[F_DISP]
    dt = fh[F_DT]
    rem_reb = min(rebuild_limit - dx, halo_d4_limit - cum_d4)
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

