# Included in GPUDualDevice. Distributed Dual-GPU integrators for:
# - RK4TimeStepping (4-stage 4th-order Runge-Kutta with full physics parity)
# - DualSPHysicsSymplectic (reference Float64 PosCell predictor/corrector with retries & exclusions)

#---------------------------------------------------------------
# Distributed RK4TimeStepping (one complete 4-stage step)
#---------------------------------------------------------------

function _dual_rk4_stage_update!(ranks::Tuple{DualRankState, DualRankState},
                                 SimKernel, SimConstants, FlagShift::Val, boundary_mode,
                                 use_cell_overflow::Bool, stage::Val)
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                pos_s, vel_s = predictor_arrays(r.sup, r.gpu)
                rho_s = predictor_density(r.sup, r.gpu)
                vr_s = predictor_vel_rho(r.sup, r.gpu)
                cln = cleaning_fields(r.cleaning, false)
                sv_in = (stage === Val(1) || r.sup.ShiftVelocityₙ⁺ === nothing) ? r.sup.ShiftVelocity : r.sup.ShiftVelocityₙ⁺
                sv_out = r.sup.ShiftVelocityₙ⁺ !== nothing ? r.sup.ShiftVelocityₙ⁺ : r.sup.ShiftVelocity
                launch_rk4_stage!(
                    r.rk4_pos_sum, r.rk4_vel_sum, r.rk4_rho_sum,
                    pos_s, vel_s, rho_s,
                    r.gpu.Position, r.gpu.Velocity, r.gpu.Acceleration, r.gpu.Density, r.sup.dρdtI,
                    r.gpu.Type, r.gpu.GroupMarker, r.motion, r.step_state, SimConstants, stage;
                    pos_cells = r.sup.PosCellsₙ⁺, CellID = r.gpu.CellID, grid = _rank_kernel_grid(r),
                    SimKernel, boundary_mode,
                    inverse_density = r.sup.InvDensityₙ⁺, pressure = r.sup.Pressureₙ⁺,
                    cleaning = cln, psi_sum = r.rk4_psi_sum,
                    vel_rho_stage = vr_s,
                    cell_overflow = use_cell_overflow ? r.cl.cell_overflow : nothing,
                    shift_velocity = sv_in, ∇Cᵢ = r.sup.∇Cᵢ, flag_shift = FlagShift,
                    shift_velocity_out = sv_out, target_indices = r.owned_indices)
            end
        end
    end
    return nothing
end

function _dual_rk4_floating_stage!(ranks::Tuple{DualRankState, DualRankState},
                                   SimKernel, SimConstants, steps, stage::Val,
                                   transfer_mode::Symbol;
                                   final::Bool = false, cloned_boundary::Bool = false,
                                   use_mdbc::Bool = false, is_salih::Bool = false,
                                   use_cell_overflow::Bool = false)
    (ranks[1].floating === nothing || !ranks[1].floating.active) && return nothing
    step_pair = steps isa Tuple ? steps : (steps, steps)
    is_stage1 = (stage === Val(1))
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                pos_eval = is_stage1 ? r.gpu.Position : predictor_arrays(r.sup, r.gpu)[1]
                ctr_eval = is_stage1 ? r.floating.center : r.floating.center_half
                launch_floating_forces!(r.floating, r.gpu.Acceleration, pos_eval,
                    r.gpu.Type, r.gpu.GroupMarker, ctr_eval, SimConstants.m₀, step_pair[r_idx])
            end
        end
    end
    _dual_exchange_and_sum_floating_forces!(ranks, transfer_mode; steps = step_pair)
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                prepare_rigid_stage!(r.floating, step_pair[r_idx])
                if final
                    launch_floating_rk4_final!(r.floating, r.rk4_floating, step_pair[r_idx], SimConstants.g)
                else
                    launch_floating_rk4_stage!(r.floating, r.rk4_floating, step_pair[r_idx], SimConstants.g, stage;
                        cache_derivative = cloned_boundary)
                end
            end
        end
    end
    _dual_solve_rigid_stage!(ranks, SimKernel, step_pair, final)
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                cell_ov = use_cell_overflow ? r.cl.cell_overflow : nothing
                if final
                    launch_floating_particles!(r.floating, r.gpu.Position, r.gpu.Velocity, r.gpu.Position,
                        r.gpu.Type, r.gpu.GroupMarker, step_pair[r_idx], true;
                        pos_cells = r.sup.PosCells, CellID = r.gpu.CellID, grid = _rank_kernel_grid(r),
                        H = SimKernel.H, particle_ids = r.gpu.ID,
                        vel_rho = accepted_vel_rho(r.gpu), Density = r.gpu.Density, cell_overflow = cell_ov)
                    if use_mdbc && !is_salih
                        launch_refresh_floating_ghosts!(r.gpu, _dual_floating_mdbc_pose(r, false), step_pair[r_idx])
                    end
                else
                    pos_s, vel_s = predictor_arrays(r.sup, r.gpu)
                    rho_s = predictor_density(r.sup, r.gpu)
                    vr_s = predictor_vel_rho(r.sup, r.gpu)
                    launch_floating_particles!(r.floating, pos_s, vel_s, r.gpu.Position,
                        r.gpu.Type, r.gpu.GroupMarker, step_pair[r_idx], false;
                        pos_cells = r.sup.PosCellsₙ⁺, CellID = r.gpu.CellID, grid = _rank_kernel_grid(r),
                        H = SimKernel.H, particle_ids = r.gpu.ID,
                        vel_rho = vr_s, Density = rho_s, cell_overflow = cell_ov)
                end
            end
        end
    end
    return nothing
end

function _dual_enqueue_one_rk4_step!(ranks::Tuple{DualRankState{D, T}, DualRankState{D, T}},
                                     SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                     FlagKernel::Val, FlagShift::Val, boundary_mode,
                                     opts::NamedTuple, transfer_mode::Symbol,
                                     telemetry::DualSimTelemetry;
                                     exchange_accepted::Bool,
                                     UseMDBC::Bool,
                                     cloned_boundary::Bool,
                                     is_salih::Bool,
                                     cache_final::Bool,
                                     legacy_timestep::Bool,
                                     use_net_disp_rebuild::Bool,
                                     rebuild_limit::T,
                                     rebuild_skin::T,
                                     halo_skin_trigger::Float64,
                                     nu0::Real = 0.0,
                                     per_plan = nothing) where {D, T}
    steps = (ranks[1].step_state, ranks[2].step_state)
    has_rot = ranks[1].rotation !== nothing
    has_open = ranks[1].open_boundary !== nothing
    has_open_values = has_open && !(ranks[1].open_boundary.configuration isa SpinningInlet)
    has_floats = ranks[1].floating !== nothing && ranks[1].floating.active
    has_cp = ranks[1].cp !== nothing
    motion_active = ranks[1].motion.active || ranks[2].motion.active

    # 0. Start-of-step prescribed rotation / linear motion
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

    # Stage 1 (t): RHS at y_n -> y_2 = y_n + 0.5 dt k_1
    _dual_evaluate_forces!(ranks, false, steps, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
        FlagKernel, FlagShift, boundary_mode, opts, transfer_mode, telemetry;
        exchange_state = exchange_accepted, run_mdbc = UseMDBC,
        include_gravity = Val(false), collect_pair_signal = false,
        fuse_predictor = false, fuse_corrector = false, SingleNeighbor = false, cache_final,
        record_telemetry = false, nu0, time_fraction = 0.0, coeff_slot = 1)
    _dual_rk4_stage_update!(ranks, SimKernel, SimConstants, FlagShift, boundary_mode,
        opts.use_cell_overflow, Val(1))
    has_floats && _dual_rk4_floating_stage!(ranks, SimKernel, SimConstants, steps, Val(1), transfer_mode;
        final = false, cloned_boundary, use_mdbc = UseMDBC, is_salih, use_cell_overflow = opts.use_cell_overflow)
    has_rot && _dual_launch_rotation!(ranks, true, steps, SimKernel;
        fraction = 0.5, coeff_slot = 2, use_cell_overflow = opts.use_cell_overflow)

    # Stages 2 (t + 0.5 dt -> y_3) and 3 (t + 0.5 dt -> y_4)
    for (stage_val, next_frac, next_slot) in ((Val(2), 0.5, 2), (Val(3), 1.0, 3))
        if has_open_values
            _dual_open_boundary_values!(ranks, true, steps, SimKernel, SimConstants, boundary_mode,
                transfer_mode, telemetry; use_cell_overflow = opts.use_cell_overflow)
        end
        _dual_evaluate_forces!(ranks, true, steps, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
            FlagKernel, FlagShift, boundary_mode, opts, transfer_mode, telemetry;
            exchange_state = !has_open_values, run_mdbc = cloned_boundary,
            include_gravity = Val(false), collect_pair_signal = false,
            fuse_predictor = false, fuse_corrector = false, SingleNeighbor = false, cache_final,
            record_telemetry = false, nu0, time_fraction = 0.5, coeff_slot = 2)
        _dual_rk4_stage_update!(ranks, SimKernel, SimConstants, FlagShift, boundary_mode,
            opts.use_cell_overflow, stage_val)
        has_floats && _dual_rk4_floating_stage!(ranks, SimKernel, SimConstants, steps, stage_val, transfer_mode;
            final = false, cloned_boundary, use_mdbc = UseMDBC, is_salih, use_cell_overflow = opts.use_cell_overflow)
        has_rot && _dual_launch_rotation!(ranks, true, steps, SimKernel;
            fraction = next_frac, coeff_slot = next_slot, use_cell_overflow = opts.use_cell_overflow)
    end

    # Stage 4 (t + dt): RHS at y_4 + final weighted RK4 commit
    if has_open_values
        _dual_open_boundary_values!(ranks, true, steps, SimKernel, SimConstants, boundary_mode,
            transfer_mode, telemetry; use_cell_overflow = opts.use_cell_overflow)
    end
    _dual_evaluate_forces!(ranks, true, steps, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
        FlagKernel, FlagShift, boundary_mode, opts, transfer_mode, telemetry;
        exchange_state = !has_open_values, run_mdbc = cloned_boundary,
        include_gravity = Val(false), collect_pair_signal = !legacy_timestep,
        fuse_predictor = false, fuse_corrector = false, SingleNeighbor = false, cache_final,
        record_telemetry = false, nu0, time_fraction = 1.0, coeff_slot = 3)
    has_rot && _dual_launch_rotation!(ranks, false, steps, SimKernel;
        fraction = 1.0, coeff_slot = 3, use_cell_overflow = opts.use_cell_overflow)

    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                pos_s, vel_s = predictor_arrays(r.sup, r.gpu)
                rho_s = predictor_density(r.sup, r.gpu)
                vr_s = predictor_vel_rho(r.sup, r.gpu)
                cln = cleaning_fields(r.cleaning, false)
                sv_in = r.sup.ShiftVelocityₙ⁺ !== nothing ? r.sup.ShiftVelocityₙ⁺ : r.sup.ShiftVelocity
                launch_rk4_final!(
                    r.rk4_pos_sum, r.rk4_vel_sum, r.rk4_rho_sum,
                    r.gpu.Position, r.gpu.Velocity, r.gpu.Acceleration, r.gpu.Density, r.sup.dρdtI,
                    pos_s, vel_s, rho_s,
                    r.gpu.Type, r.gpu.GroupMarker, r.motion, r.sup.∇Cᵢ, r.sup.∇◌rᵢ,
                    r.step_state, SimKernel, SimConstants, r.red, FlagShift;
                    boundary_mode,
                    ghost_points = isempty(r.gpu.GhostPoints) ? nothing : r.gpu.GhostPoints,
                    ghost_normals = isempty(r.gpu.GhostNormals) ? nothing : r.gpu.GhostNormals,
                    boundary_slots = r.gpu.BoundarySlot,
                    pos_cells = r.sup.PosCells, CellID = r.gpu.CellID, grid = _rank_kernel_grid(r),
                    commit_step = false,
                    next_inverse_density = cache_final ? r.sup.InvDensity : nothing,
                    next_pressure = cache_final ? r.sup.Pressure : nothing,
                    damping = r.damping, cleaning = cln, psi_sum = r.rk4_psi_sum,
                    pair_signal = r.pair_signal,
                    vel_rho = accepted_vel_rho(r.gpu),
                    cell_overflow = opts.use_cell_overflow ? r.cl.cell_overflow : nothing,
                    vel_rho_stage = vr_s,
                    shift_velocity = r.sup.ShiftVelocity,
                    shift_velocity_in = sv_in,
                    target_indices = r.owned_indices)
            end
        end
    end

    if has_cp
        _dual_cp_projection!(ranks, steps, SimKernel, SimConstants, boundary_mode,
            transfer_mode, telemetry; cache_final, sph_clip = opts.sph_clip,
            use_cell_overflow = opts.use_cell_overflow, record_telemetry = false)
    end
    has_floats && _dual_rk4_floating_stage!(ranks, SimKernel, SimConstants, steps, Val(4), transfer_mode;
        final = true, cloned_boundary, use_mdbc = UseMDBC, is_salih, use_cell_overflow = opts.use_cell_overflow)

    # Periodic wrap & open-boundary events check
    force_rebuild = false
    if per_plan !== nothing && per_plan.active
        force_rebuild |= _dual_wrap_periodic_owned!(ranks, per_plan)
    end
    if has_open
        emitted = _dual_open_boundary_events!(ranks, SimKernel, SimConstants, steps)
        force_rebuild |= emitted
    end

    # Global stats exchange & canonical finish
    _dual_enqueue_stats_and_finish!(ranks, SimKernel, SimConstants, transfer_mode,
        false, legacy_timestep, use_net_disp_rebuild, opts.use_cell_overflow,
        rebuild_limit, rebuild_skin, halo_skin_trigger; force_rebuild)
    return nothing
end

#---------------------------------------------------------------
# Distributed DualSPHysicsSymplectic Simulation Loop
#---------------------------------------------------------------

@inline function _dual_symp_compute_dt_limit(
    c1::T, c2::T, c3::T, c4::T,
    h_ref::Float64, c0_ref::Float64, cfl::Float64, viscous_limit::Float64,
    respect_stability::Bool,
) where {T}
    iszero(c4) || return (-1.0, false)
    acc = CUDA.sqrt(Float64(c1))
    spd = CUDA.sqrt(Float64(c2))
    force_limit = iszero(acc) ? Inf : CUDA.sqrt(h_ref / acc)
    acoustic_limit = h_ref / (max(c0_ref, 10.0 * spd) + h_ref * Float64(c3))
    limited_dt = cfl * min(force_limit, acoustic_limit)
    dt_val = respect_stability ? limited_dt : max(0.05 * h_ref / c0_ref, limited_dt)
    if !(isfinite(dt_val) && dt_val > 0.0)
        return (-1.0, false)
    end
    return (min(dt_val, viscous_limit), true)
end

function dual_symp_pred_reduce_and_dt_kernel!(
    dev_f::CuDeviceVector{Float64},
    dev_i::CuDeviceVector{Int32},
    partial1::CuDeviceVector{SVector{4, T}}, nblocks1::Int32,
    partial2::CuDeviceVector{SVector{4, T}}, nblocks2::Int32,
    h_ref::Float64, c0_ref::Float64, cfl::Float64, viscous_limit::Float64,
    respect_stability::Bool, clip_to_output::Bool,
) where {T}
    @inbounds dev_i[I_STOP] != STOP_NONE && return nothing
    tid = threadIdx().x
    v = zero(SVector{4, T})
    b = tid
    @inbounds while b <= nblocks1
        v = max.(v, partial1[b])
        b += blockDim().x
    end
    b = tid
    @inbounds while b <= nblocks2
        v = max.(v, partial2[b])
        b += blockDim().x
    end
    sh = CuStaticSharedArray(SVector{4, T}, 256)
    @inbounds sh[tid] = v
    sync_threads()
    s = Int32(128)
    while s >= Int32(1)
        if tid <= s
            @inbounds sh[tid] = max.(sh[tid], sh[tid + s])
        end
        sync_threads()
        s >>= Int32(1)
    end
    if tid == Int32(1)
        @inbounds begin
            res = sh[1]
            pred_limit, ok = _dual_symp_compute_dt_limit(
                res[1], res[2], res[3], res[4],
                h_ref, c0_ref, cfl, viscous_limit, respect_stability,
            )
            if !ok
                dev_i[I_STOP] = Int32(4)
                return nothing
            end
            sim_t = dev_f[F_TIME]
            dt_c = dev_f[F_DISP]
            deadline = dev_f[F_TOUT]
            dt_step = clip_to_output ? min(dt_c, deadline - sim_t) : dt_c
            if respect_stability
                dev_f[8] = max(dev_f[8], dt_step / pred_limit)
                dt_step = min(dt_step, pred_limit)
            end
            dev_f[F_DT] = dt_step
            dev_f[F_TCLIP] = pred_limit
        end
    end
    return nothing
end

function dual_symp_predictor_dev_kernel!(
    xp, vp, rp, x, v, rho, acceleration, rate, types,
    dev_f::CuDeviceVector{Float64}, dev_i::CuDeviceVector{Int32},
    constants, exclusions, periodicity, scheme, n::Int32, target_indices,
)
    @inbounds dev_i[I_STOP] != STOP_NONE && return nothing
    idx = GPUKernels.thread_index()
    idx > n && return nothing
    T = eltype(rho)
    @inbounds begin
        dt = dev_f[F_DT]
        i = target_indices === nothing ? idx : target_indices[idx]
        kind = types[i]
        xp[i], vp[i], rp[i] = x[i], v[i], rho[i]
        kind == Frozen && return nothing
        density = T(Float64(rho[i]) + (dt / 2) * Float64(rate[i]))
        rp[i] = GPUKernels.is_wall(kind) ? max(constants.ρ₀, density) : density
        if kind == Fluid
            gravity = GPUKernels.ConstructGravitySVector(v[i], -constants.g)
            total = SVector{length(v[i]), Float64}(acceleration[i]) + SVector{length(v[i]), Float64}(gravity)
            xp[i] = x[i] + SVector{length(v[i]), Float64}(v[i]) * (dt / 2)
            vp[i] = SVector{length(v[i]), T}(SVector{length(v[i]), Float64}(v[i]) + total * (dt / 2))
            if exclusions !== nothing
                checked_position = periodicity === nothing ? xp[i] : GPUCellGrid.wrap_periodic_position(xp[i], periodicity)
                out_position = GPUKernels.dual_outside(checked_position, scheme)
                out_density = density < scheme.density_min || density > scheme.density_max
                if out_position || out_density
                    exclusions[i] = out_position ? UInt8(1) : UInt8(2)
                    types[i] = Frozen
                    x[i], rho[i], v[i], acceleration[i] = checked_position, density, zero(v[i]), zero(acceleration[i])
                end
            end
        end
    end
    return nothing
end

function dual_symp_retry_pred_reduce_and_dt_kernel!(
    dev_f::CuDeviceVector{Float64},
    dev_i::CuDeviceVector{Int32},
    dev_retry_i::CuDeviceVector{Int32},
    partial1::CuDeviceVector{SVector{4, T}}, nblocks1::Int32,
    partial2::CuDeviceVector{SVector{4, T}}, nblocks2::Int32,
    h_ref::Float64, c0_ref::Float64, cfl::Float64, viscous_limit::Float64,
    respect_stability::Bool,
) where {T}
    @inbounds dev_retry_i[I_STOP] != STOP_NONE && return nothing
    tid = threadIdx().x
    v = zero(SVector{4, T})
    b = tid
    @inbounds while b <= nblocks1
        v = max.(v, partial1[b])
        b += blockDim().x
    end
    b = tid
    @inbounds while b <= nblocks2
        v = max.(v, partial2[b])
        b += blockDim().x
    end
    sh = CuStaticSharedArray(SVector{4, T}, 256)
    @inbounds sh[tid] = v
    sync_threads()
    s = Int32(128)
    while s >= Int32(1)
        if tid <= s
            @inbounds sh[tid] = max.(sh[tid], sh[tid + s])
        end
        sync_threads()
        s >>= Int32(1)
    end
    if tid == Int32(1)
        @inbounds begin
            res = sh[1]
            pred_limit, ok = _dual_symp_compute_dt_limit(
                res[1], res[2], res[3], res[4],
                h_ref, c0_ref, cfl, viscous_limit, respect_stability,
            )
            if !ok
                dev_i[I_STOP] = Int32(4)
                dev_retry_i[I_STOP] = Int32(1)
                return nothing
            end
            dev_f[F_TCLIP] = pred_limit
            dev_f[F_DT] = min(dev_f[F_DT], pred_limit)
        end
    end
    return nothing
end

function dual_symp_corr_reduce_and_check_kernel!(
    dev_f::CuDeviceVector{Float64},
    dev_i::CuDeviceVector{Int32},
    guard_i::CuDeviceVector{Int32},
    dev_retry_i::CuDeviceVector{Int32},
    partial1::CuDeviceVector{SVector{4, T}}, nblocks1::Int32,
    partial2::CuDeviceVector{SVector{4, T}}, nblocks2::Int32,
    h_ref::Float64, c0_ref::Float64, cfl::Float64, viscous_limit::Float64,
    respect_stability::Bool, allow_in_graph_retry::Bool,
) where {T}
    @inbounds guard_i[I_STOP] != STOP_NONE && return nothing
    tid = threadIdx().x
    v = zero(SVector{4, T})
    b = tid
    @inbounds while b <= nblocks1
        v = max.(v, partial1[b])
        b += blockDim().x
    end
    b = tid
    @inbounds while b <= nblocks2
        v = max.(v, partial2[b])
        b += blockDim().x
    end
    sh = CuStaticSharedArray(SVector{4, T}, 256)
    @inbounds sh[tid] = v
    sync_threads()
    s = Int32(128)
    while s >= Int32(1)
        if tid <= s
            @inbounds sh[tid] = max.(sh[tid], sh[tid + s])
        end
        sync_threads()
        s >>= Int32(1)
    end
    if tid == Int32(1)
        @inbounds begin
            res = sh[1]
            corr_limit, ok = _dual_symp_compute_dt_limit(
                res[1], res[2], res[3], res[4],
                h_ref, c0_ref, cfl, viscous_limit, respect_stability,
            )
            if !ok
                dev_i[I_STOP] = Int32(4)
                dev_retry_i[I_STOP] = Int32(1)
                return nothing
            end
            dev_f[F_UMAX] = corr_limit
            dt_step = dev_f[F_DT]
            if respect_stability && dt_step > corr_limit
                if allow_in_graph_retry
                    dev_f[F_DT] = 0.95 * min(dt_step, dev_f[F_TCLIP], corr_limit)
                    dev_retry_i[I_STOP] = STOP_NONE
                    dev_i[8] = Int32(1)
                else
                    dev_i[I_STOP] = Int32(3)
                    dev_retry_i[I_STOP] = Int32(1)
                end
                return nothing
            end
            if allow_in_graph_retry
                dev_retry_i[I_STOP] = Int32(1)
                dev_i[8] = Int32(0)
            end
            sim_t = dev_f[F_TIME]
            if !(sim_t + dt_step > sim_t)
                dev_i[I_STOP] = Int32(4)
                return nothing
            end
            if respect_stability
                pred_limit = dev_f[F_TCLIP]
                dev_f[9] = max(dev_f[9], dt_step / min(pred_limit, corr_limit))
            end
        end
    end
    return nothing
end

function dual_symp_corrector_dev_kernel!(
    x, v, rho, xp, rp, acceleration, rate, types,
    dev_f::CuDeviceVector{Float64}, dev_i::CuDeviceVector{Int32},
    constants, n::Int32, gradient, predictor_velocity, h::Float64, fraction::Float64, target_indices,
)
    @inbounds dev_i[I_STOP] != STOP_NONE && return nothing
    idx = GPUKernels.thread_index()
    idx > n && return nothing
    T = eltype(rho)
    @inbounds begin
        dt = dev_f[F_DT]
        i = target_indices === nothing ? idx : target_indices[idx]
        kind = types[i]
        kind == Frozen && return nothing
        epsilon = -Float64(rate[i]) / Float64(rp[i]) * dt
        density = T(Float64(rho[i]) * (2 - epsilon) / (2 + epsilon))
        rho[i] = GPUKernels.is_wall(kind) ? max(constants.ρ₀, density) : density
        if kind == Fluid
            old_velocity = SVector{length(v[i]), Float64}(v[i])
            gravity = GPUKernels.ConstructGravitySVector(v[i], -constants.g)
            total = SVector{length(v[i]), Float64}(acceleration[i]) + SVector{length(v[i]), Float64}(gravity)
            velocity = SVector{length(v[i]), T}(old_velocity + total * dt)
            predicted = xp[i]
            xp[i] = x[i]
            x[i] += (old_velocity + SVector{length(v[i]), Float64}(velocity)) * (dt / 2)
            if gradient !== nothing
                x[i] += GPUKernels.planar_shifting_displacement(gradient[i], predictor_velocity[i], dt, h, constants.dx, fraction)
                d1 = predicted - xp[i]
                d2 = x[i] - predicted
                travel = CUDA.sqrt(max(dot(d1, d1), dot(d2, d2)))
                predictor_velocity[i] = setindex(zero(velocity), T(travel), 1)
            end
            v[i] = velocity
        end
    end
    return nothing
end

function dual_symp_motion_finish_dev_kernel!(
    partial, x, v, rho, previous, types, exclusions,
    dev_f::CuDeviceVector{Float64}, dev_i::CuDeviceVector{Int32},
    periodicity, domain_min, domain_max, rho_min, rho_max,
    n::Int32, predictor_travel, target_indices,
)
    @inbounds dev_i[I_STOP] != STOP_NONE && return nothing
    value = zero(eltype(partial))
    T = eltype(eltype(v))
    dt = @inbounds dev_f[F_DT]
    idx = GPUKernels.thread_index()
    @inbounds while idx <= n
        i = target_indices === nothing ? idx : target_indices[idx]
        if types[i] == Frozen
            event = exclusions[i]
            value = GPUKernels.dual_finish_merge(value, SVector(T(event == 1), T(event == 2), zero(T), zero(T)))
            exclusions[i] = 0
        else
            displacement = x[i] - previous[i]
            travel = CUDA.sqrt(dot(displacement, displacement))
            if predictor_travel !== nothing && types[i] == Fluid
                travel = max(travel, predictor_travel[i][1])
            end
            wrapped = false
            if periodicity !== nothing && types[i] == Fluid
                position = GPUCellGrid.wrap_periodic_position(x[i], periodicity)
                wrapped = position != x[i]
                x[i] = position
            end
            if types[i] == Moving
                v[i] = SVector{length(displacement), T}(displacement / dt)
            end
            out_position = false
            if types[i] == Fluid
                for d in 1:length(displacement)
                    out_position |= x[i][d] < domain_min[d] || x[i][d] > domain_max[d]
                end
            end
            out_density = types[i] == Fluid && (rho[i] < rho_min || rho[i] > rho_max)
            if out_position || out_density
                types[i] = Frozen
                v[i] = zero(v[i])
            end
            value = GPUKernels.dual_finish_merge(value, SVector(T(out_position), T(out_density && !out_position), T(wrapped), T(travel)))
        end
        idx += blockDim().x * gridDim().x
    end
    GPUKernels.block_reduce_store!(partial, value, GPUKernels.dual_finish_merge)
    return nothing
end

function dual_symp_finish_reduce_and_advance_kernel!(
    dev_f::CuDeviceVector{Float64},
    dev_i::CuDeviceVector{Int32},
    partial1::CuDeviceVector{SVector{4, T}}, nblocks1::Int32,
    partial2::CuDeviceVector{SVector{4, T}}, nblocks2::Int32,
) where {T}
    @inbounds dev_i[I_STOP] != STOP_NONE && return nothing
    tid = threadIdx().x
    v = zero(SVector{4, T})
    b = tid
    @inbounds while b <= nblocks1
        v = GPUKernels.dual_finish_merge(v, partial1[b])
        b += blockDim().x
    end
    b = tid
    @inbounds while b <= nblocks2
        v = GPUKernels.dual_finish_merge(v, partial2[b])
        b += blockDim().x
    end
    sh = CuStaticSharedArray(SVector{4, T}, 256)
    @inbounds sh[tid] = v
    sync_threads()
    s = Int32(128)
    while s >= Int32(1)
        if tid <= s
            @inbounds sh[tid] = GPUKernels.dual_finish_merge(sh[tid], sh[tid + s])
        end
        sync_threads()
        s >>= Int32(1)
    end
    if tid == Int32(1)
        @inbounds begin
            res = sh[1]
            ex_pos = unsafe_trunc(Int32, res[1])
            ex_rho = unsafe_trunc(Int32, res[2])
            wrapped = res[3] > zero(T) ? Int32(1) : Int32(0)
            fin_travel = Float64(res[4])
            dev_i[I_ITER] += Int32(1)
            dev_i[4] += ex_pos
            dev_i[5] += ex_rho
            dev_i[6] += wrapped
            dev_i[7] += dev_i[8]
            dev_i[8] = Int32(0)
            sim_t = dev_f[F_TIME] + dev_f[F_DT]
            dev_f[F_TIME] = sim_t
            dev_f[F_DISP] = min(dev_f[F_TCLIP], dev_f[F_UMAX])
            tr = dev_f[F_DX] + 2.0 * fin_travel
            dev_f[F_DX] = tr
            if tr >= dev_f[10] || ex_pos + ex_rho > Int32(0) || wrapped > Int32(0)
                dev_i[I_STOP] = Int32(2)
            elseif sim_t >= dev_f[F_TOUT]
                dev_i[I_STOP] = Int32(1)
            end
        end
    end
    return nothing
end

function _dual_symplectic_enqueue_force_kernels!(
    ranks::Tuple{DualRankState{D, T}, DualRankState{D, T}},
    half::Bool, step, SimDensityDiffusion, SimViscosity,
    SimKernel, SimConstants, scheme::DualSPHysicsSymplectic,
    FlagShift::Val, opts::NamedTuple,
    transfer_mode::Symbol, telemetry::DualSimTelemetry;
    exchange_state::Bool = true,
) where {D, T}
    if exchange_state
        _enqueue_halo_state_exchange!(ranks, half, SimKernel, SimConstants, NoMDBC(),
            transfer_mode, telemetry; use_cell_overflow = false, steps = (step, step),
            record_telemetry = false, use_compute_stream = true)
    end
    for r_idx in 1:2
        r = ranks[r_idx]
        pos, vel, rho, pc = if half
            ph, vh = predictor_arrays(r.sup, r.gpu)
            (ph, vh, predictor_density(r.sup, r.gpu), r.sup.PosCellsₙ⁺)
        else
            (r.gpu.Position, r.gpu.Velocity, r.gpu.Density, r.sup.PosCells)
        end
        launch_pos_cells!(pc, pos, r.gpu.CellID, r.cl.grid_dev, step, SimKernel)
        per = r.local_periodicity
        pbounds = periodic_bounds(r.sup)
        if per !== nothing && pbounds !== nothing
            GPUKernels.launch_periodic_halo!(pbounds, pos, r.gpu.CellID, r.cl.grid_dev, SimKernel.H, step)
        end
        if r.n_owned > 0
            launch_interactions!(r.sup.dρdtI, r.gpu.Acceleration, r.gpu.Kernel, r.gpu.KernelGradient,
                r.sup.∇Cᵢ, r.sup.∇◌rᵢ, pos, rho, vel, r.gpu.Type, r.cl.CellStart, r.gpu.CellID,
                r.cl.grid_dev, step, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                Val(false), FlagShift;
                threads = opts.threads, lanes = Val(1), boundary_forces = Val(false),
                pos_cells = pc, periodicity = per, periodic_bounds = pbounds,
                viscous_dt = r.dual_symp.viscous,
                target_indices = r.owned_indices, target_count = r.n_owned,
                inplace_targets = Val(true),
                fast_math = scheme.fast_math,
                always_inline = opts.always_inline, fastmath = opts.fastmath)
            @cuda threads=GPUKernels.REDUCE_THREADS blocks=r.dual_symp.reduction.nblocks GPUKernels.dual_criteria_kernel!(
                r.dual_symp.reduction.partial, vel, r.gpu.Acceleration, r.gpu.Type, r.dual_symp.viscous,
                Int32(r.n_owned), r.dual_symp.images === nothing ? nothing : r.dual_symp.images.invalid, r.owned_indices)
        end
    end
    return nothing
end

function _dual_symplectic_capture_step_graph!(
    ranks::Tuple{DualRankState{D, T}, DualRankState{D, T}},
    dev_f::CuVector{Float64}, dev_i::CuVector{Int32}, dev_retry_i::CuVector{Int32},
    SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
    eff_scheme::DualSPHysicsSymplectic, FlagShift::Val,
    has_shift::Bool, fraction::Float64, per_tp,
    h_ref::Float64, c0_ref::Float64, clip_to_output::Bool,
    capture_retry_pass::Bool,
    opts::NamedTuple, transfer_mode::Symbol, telemetry::DualSimTelemetry,
) where {D, T}
    r1, r2 = ranks[1], ranks[2]
    s1 = r1.compute_stream
    old_s2 = r2.compute_stream
    old_c1 = r1.copy_stream
    old_c2 = r2.copy_stream
    if transfer_mode === :host_staged
        for r_idx in 1:2
            r = ranks[r_idx]
            n_s = max(r.n_send_state, r.n_send)
            n_s > r.host_state_stage.capacity && ensure_capacity!(r.host_state_stage, n_s)
        end
    end
    dev_step = DeviceStep{T}(dev_f, dev_i)
    retry_step = DeviceStep{T}(dev_f, dev_retry_i)
    visc_lim = reference_viscous_limit(SimViscosity, SimKernel, SimConstants)
    cfl = Float64(SimConstants.CFL)
    nb1 = r1.n_owned > 0 ? Int32(r1.dual_symp.reduction.nblocks) : Int32(0)
    nb2 = r2.n_owned > 0 ? Int32(r2.dual_symp.reduction.nblocks) : Int32(0)
    p1 = r1.dual_symp.reduction.partial
    p2 = r2.dual_symp.reduction.partial
    try
        return CUDA.device!(r1.dev) do
            CUDA.synchronize(s1)
            CUDA.synchronize(old_s2)
            CUDA.synchronize(old_c1)
            CUDA.synchronize(old_c2)
            r2.compute_stream = s1
            r1.copy_stream = s1
            r2.copy_stream = s1
            graph = try
                CUDA.stream!(s1) do
                    CUDA.capture(; flags = CUDA.STREAM_CAPTURE_MODE_RELAXED, throw_error = true) do
                        CUDA.record(r1.unpack_done_ev, s1)
                        CUDA.record(r2.unpack_done_ev, s1)
                        CUDA.record(r1.host_buf_free_ev, s1)
                        CUDA.record(r2.host_buf_free_ev, s1)

                        # 1. Predictor force stage + device dt computation
                        _dual_symplectic_enqueue_force_kernels!(ranks, false, dev_step,
                            SimDensityDiffusion, SimViscosity, SimKernel, SimConstants, eff_scheme,
                            Val(false), opts, transfer_mode, telemetry; exchange_state = true)
                        @cuda threads=256 blocks=1 dual_symp_pred_reduce_and_dt_kernel!(
                            dev_f, dev_i, p1, nb1, p2, nb2,
                            h_ref, c0_ref, cfl, visc_lim,
                            eff_scheme.respect_stability_limits, clip_to_output)

                        # 2. Predictor update
                        for r_idx in 1:2
                            r = ranks[r_idx]
                            r.n_owned == 0 && continue
                            pos_h, vel_h = predictor_arrays(r.sup, r.gpu)
                            rho_h = predictor_density(r.sup, r.gpu)
                            @cuda threads=GPUKernels.ELEMENTWISE_THREADS blocks=cld(r.n_owned, GPUKernels.ELEMENTWISE_THREADS) dual_symp_predictor_dev_kernel!(
                                pos_h, vel_h, rho_h, r.gpu.Position, r.gpu.Velocity, r.gpu.Density,
                                r.gpu.Acceleration, r.sup.dρdtI, r.gpu.Type, dev_f, dev_i, SimConstants,
                                r.dual_symp.exclusions, per_tp, eff_scheme, Int32(r.n_owned), r.owned_indices)
                        end

                        # 3. Corrector force stage + device stability check
                        _dual_symplectic_enqueue_force_kernels!(ranks, true, dev_step,
                            SimDensityDiffusion, SimViscosity, SimKernel, SimConstants, eff_scheme,
                            FlagShift, opts, transfer_mode, telemetry; exchange_state = true)
                        @cuda threads=256 blocks=1 dual_symp_corr_reduce_and_check_kernel!(
                            dev_f, dev_i, dev_i, dev_retry_i, p1, nb1, p2, nb2,
                            h_ref, c0_ref, cfl, visc_lim, eff_scheme.respect_stability_limits, capture_retry_pass)

                        # 3b. Conditional 1-retry pass (only captured when retries occur)
                        if capture_retry_pass
                            _dual_symplectic_enqueue_force_kernels!(ranks, false, retry_step,
                                SimDensityDiffusion, SimViscosity, SimKernel, SimConstants, eff_scheme,
                                Val(false), opts, transfer_mode, telemetry; exchange_state = false)
                            @cuda threads=256 blocks=1 dual_symp_retry_pred_reduce_and_dt_kernel!(
                                dev_f, dev_i, dev_retry_i, p1, nb1, p2, nb2,
                                h_ref, c0_ref, cfl, visc_lim, eff_scheme.respect_stability_limits)
                            for r_idx in 1:2
                                r = ranks[r_idx]
                                r.n_owned == 0 && continue
                                pos_h, vel_h = predictor_arrays(r.sup, r.gpu)
                                rho_h = predictor_density(r.sup, r.gpu)
                                @cuda threads=GPUKernels.ELEMENTWISE_THREADS blocks=cld(r.n_owned, GPUKernels.ELEMENTWISE_THREADS) dual_symp_predictor_dev_kernel!(
                                    pos_h, vel_h, rho_h, r.gpu.Position, r.gpu.Velocity, r.gpu.Density,
                                    r.gpu.Acceleration, r.sup.dρdtI, r.gpu.Type, dev_f, dev_retry_i, SimConstants,
                                    r.dual_symp.exclusions, per_tp, eff_scheme, Int32(r.n_owned), r.owned_indices)
                            end
                            _dual_symplectic_enqueue_force_kernels!(ranks, true, retry_step,
                                SimDensityDiffusion, SimViscosity, SimKernel, SimConstants, eff_scheme,
                                FlagShift, opts, transfer_mode, telemetry; exchange_state = true)
                            @cuda threads=256 blocks=1 dual_symp_corr_reduce_and_check_kernel!(
                                dev_f, dev_i, dev_retry_i, dev_retry_i, p1, nb1, p2, nb2,
                                h_ref, c0_ref, cfl, visc_lim, eff_scheme.respect_stability_limits, false)
                        end

                        # 4. Corrector update + motion finish
                        for r_idx in 1:2
                            r = ranks[r_idx]
                            r.n_owned == 0 && continue
                            pos_h, vel_h = predictor_arrays(r.sup, r.gpu)
                            rho_h = predictor_density(r.sup, r.gpu)
                            @cuda threads=GPUKernels.ELEMENTWISE_THREADS blocks=cld(r.n_owned, GPUKernels.ELEMENTWISE_THREADS) dual_symp_corrector_dev_kernel!(
                                r.gpu.Position, r.gpu.Velocity, r.gpu.Density, pos_h, rho_h,
                                r.gpu.Acceleration, r.sup.dρdtI, r.gpu.Type, dev_f, dev_i, SimConstants,
                                Int32(r.n_owned), has_shift ? r.sup.∇Cᵢ : nothing,
                                has_shift ? vel_h : nothing, Float64(SimKernel.h), fraction, r.owned_indices)
                            @cuda threads=GPUKernels.REDUCE_THREADS blocks=r.dual_symp.reduction.nblocks dual_symp_motion_finish_dev_kernel!(
                                r.dual_symp.reduction.partial, r.gpu.Position, r.gpu.Velocity, r.gpu.Density,
                                pos_h, r.gpu.Type, r.dual_symp.exclusions, dev_f, dev_i, per_tp,
                                eff_scheme.domain_min, eff_scheme.domain_max, eff_scheme.density_min, eff_scheme.density_max,
                                Int32(r.n_owned), has_shift ? vel_h : nothing, r.owned_indices)
                        end

                        # 5. Finish reduction + advance clock/travel/stop flags
                        @cuda threads=256 blocks=1 dual_symp_finish_reduce_and_advance_kernel!(
                            dev_f, dev_i, p1, nb1, p2, nb2)
                    end
                end
            finally
                r2.compute_stream = old_s2
                r1.copy_stream = old_c1
                r2.copy_stream = old_c2
                CUDA.record(r1.unpack_done_ev, s1)
                CUDA.record(r2.unpack_done_ev, old_s2)
                CUDA.record(r1.host_buf_free_ev, s1)
                CUDA.record(r2.host_buf_free_ev, old_s2)
            end
            exec = CUDA.instantiate(graph)
            telemetry.graph_instantiations += 1
            telemetry.total_captured_graphs = max(telemetry.total_captured_graphs, 1)
            return exec
        end
    catch err
        r2.compute_stream = old_s2
        r1.copy_stream = old_c1
        r2.copy_stream = old_c2
        telemetry.graph_capture_failures += 1
        if telemetry.graph_capture_error === nothing
            telemetry.graph_capture_error = sprint(showerror, err)
        end
        return nothing
    end
end

function _dual_symplectic_force_stage!(ranks::Tuple{DualRankState{D, T}, DualRankState{D, T}},
                                       half::Bool, step, SimDensityDiffusion, SimViscosity,
                                       SimKernel, SimConstants, scheme::DualSPHysicsSymplectic,
                                       FlagShift::Val, opts::NamedTuple,
                                       transfer_mode::Symbol, telemetry::DualSimTelemetry;
                                       exchange_state::Bool = true) where {D, T}
    if exchange_state
        _enqueue_halo_state_exchange!(ranks, half, SimKernel, SimConstants, NoMDBC(),
            transfer_mode, telemetry; use_cell_overflow = false, steps = (step, step))
        for r_idx in 1:2
            CUDA.device!(ranks[r_idx].dev) do
                (ranks[1].n_send > 0 || ranks[2].n_send > 0) && CUDA.wait(ranks[r_idx].halo_ready_ev, ranks[r_idx].compute_stream)
            end
        end
    end
    crits = Vector{SVector{4, T}}(undef, 2)
    for r_idx in 1:2
        r = ranks[r_idx]
        crits[r_idx] = CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                pos, vel, rho, pc = if half
                    ph, vh = predictor_arrays(r.sup, r.gpu)
                    (ph, vh, predictor_density(r.sup, r.gpu), r.sup.PosCellsₙ⁺)
                else
                    (r.gpu.Position, r.gpu.Velocity, r.gpu.Density, r.sup.PosCells)
                end
                launch_pos_cells!(pc, pos, r.gpu.CellID, r.cl.grid_dev, step, SimKernel)
                per = r.local_periodicity
                pbounds = periodic_bounds(r.sup)
                if per !== nothing && pbounds !== nothing
                    GPUKernels.launch_periodic_halo!(pbounds, pos, r.gpu.CellID, r.cl.grid_dev, SimKernel.H, step)
                end
                if r.n_owned > 0
                    launch_interactions!(r.sup.dρdtI, r.gpu.Acceleration, r.gpu.Kernel, r.gpu.KernelGradient,
                        r.sup.∇Cᵢ, r.sup.∇◌rᵢ, pos, rho, vel, r.gpu.Type, r.cl.CellStart, r.gpu.CellID,
                        r.cl.grid_dev, step, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                        Val(false), FlagShift;
                        threads = opts.threads, lanes = Val(1), boundary_forces = Val(false),
                        pos_cells = pc, periodicity = per, periodic_bounds = pbounds,
                        viscous_dt = r.dual_symp.viscous,
                        target_indices = r.owned_indices, target_count = r.n_owned,
                        inplace_targets = Val(true),
                        fast_math = scheme.fast_math,
                        always_inline = opts.always_inline, fastmath = opts.fastmath)
                end
                GPUKernels.launch_dual_criteria!(r.dual_symp, vel, r.gpu.Acceleration, r.gpu.Type;
                    target_indices = r.owned_indices)
            end
        end
    end
    global_crit = max.(crits[1], crits[2])
    return min(dual_time_step(global_crit, SimKernel, SimConstants, scheme),
               reference_viscous_limit(SimViscosity, SimKernel, SimConstants))
end

function _run_dual_gpu_dualsphysics_loop!(
    ranks::Tuple{DualRankState{D, T, TP, I, G}, DualRankState{D, T, TP, I, G}},
    SimDualGPU::DualGPUConfig,
    SimMetaData, SimConstants, SimKernel, SimLogger, SimParticles,
    SimViscosity, SimDensityDiffusion, SimTimeStepping::DualSPHysicsSymplectic,
    FlagShift::Val, inter_opts::NamedTuple, alloc_opts::NamedTuple,
    transfer_mode::Symbol, origin::SVector{D, Float64},
    split_axis::Int, cut_dev::Float64, halo_skin_actual::Float64,
    per_plan, fixed_grid_cfg,
    output, grid_schedule, export_scale, grid_cells_scratch, grid_cells_seen,
    download_fields::Tuple, telemetry::DualSimTelemetry, StoreLogOutput::Bool,
    SimLiveViewer, SimStateSampling, builder_cancel,
) where {D, T, TP, I, G}
    HourGlass = SimMetaData.HourGlass
    scheme = SimTimeStepping
    SMode = typeof(SimMetaData).parameters[3]
    has_shift = SMode <: PlanarShifting
    fraction = has_shift ? SimulationMetaDataConfiguration.shifting_fraction(SMode) : Inf
    has_rot = ranks[1].rotation !== nothing
    has_damp = !isempty(ranks[1].damping)
    h_ref = isfinite(scheme.smoothing_length) ? scheme.smoothing_length : Float64(SimKernel.h)
    c0_ref = isfinite(scheme.sound_speed) ? scheme.sound_speed : Float64(SimConstants.c₀)

    sim_time = Float64(SimMetaData.TotalTime)
    iteration = Int(SimMetaData.Iteration)
    dt_cur = h_ref / c0_ref
    travel = 0.0
    excluded_position = 0
    excluded_density = 0
    proposed_limit_ratio = 0.0
    accepted_limit_ratio = 0.0
    timestep_retries = 0
    rebuild_count = 1
    output_frames = 1
    frame_counter = 1
    write_time = 0.0
    run_status = "finished"
    halo_fresh = true

    sample_times = SimStateSampling === nothing ? Float64[] : Float64.(SimStateSampling.times)
    sample_index = 1
    if SimStateSampling !== nothing
        SimStateSampling.sample(sim_time, SimParticles)
    end
    per_tp = per_plan.active ? convert(AbstractPeriodicBoundary{D, TP}, per_plan.full_periodicity) : nothing
    # Shift domain_min/domain_max by origin if origin is nonzero
    eff_scheme = if iszero(origin)
        scheme
    else
        dmin = ntuple(d -> d <= D ? scheme.domain_min[d] - origin[d] : scheme.domain_min[d], 3)
        dmax = ntuple(d -> d <= D ? scheme.domain_max[d] - origin[d] : scheme.domain_max[d], 3)
        DualSPHysicsSymplectic(; smoothing_length = scheme.smoothing_length, sound_speed = scheme.sound_speed,
            domain_min = dmin, domain_max = dmax, density_min = scheme.density_min, density_max = scheme.density_max,
            fast_math = scheme.fast_math, cache_periodic_queries = scheme.cache_periodic_queries,
            periodic_images = scheme.periodic_images, respect_stability_limits = scheme.respect_stability_limits)
    end

    can_step_graph = SimMetaData.GPUUseGraph && (ranks[1].dev == ranks[2].dev) && !has_rot && !has_damp
    step_graph = Ref{Union{Nothing, CUDA.CuGraphExec}}(nothing)
    retry_step_graph = Ref{Union{Nothing, CUDA.CuGraphExec}}(nothing)
    use_retry_graph = false
    dev_f = can_step_graph ? CUDA.device!(ranks[1].dev) do; CUDA.zeros(Float64, 10); end : nothing
    dev_i = can_step_graph ? CUDA.device!(ranks[1].dev) do; CUDA.zeros(Int32, 13); end : nothing
    dev_retry_i = can_step_graph ? CUDA.device!(ranks[1].dev) do; CUDA.fill(Int32(1), 13); end : nothing
    host_f = can_step_graph ? Vector{Float64}(undef, 10) : nothing
    host_i = can_step_graph ? Vector{Int32}(undef, 13) : nothing

    while sim_time < Float64(SimMetaData.SimulationTime)
        if (builder_cancel !== nothing && builder_cancel[]) ||
           (SimLiveViewer !== nothing && !wait_for_live_step!(SimLiveViewer))
            run_status = "cancelled"
            break
        end
        frame_deadline = Float64(next_output_time(SimMetaData))
        sample_deadline = sample_index <= length(sample_times) ? sample_times[sample_index] : Inf
        stop_deadline = min(frame_deadline, sample_deadline)
        rebuild_thresh = min(Float64(SimKernel.h), halo_skin_actual)

        @timeit HourGlass "00 Dual-GPU DualSPHysicsSymplectic" while sim_time < stop_deadline
            # Fast batched full-step CUDA Graph path (zero host syncs within a K-step batch)
            if can_step_graph && !halo_fresh
                active_ref = use_retry_graph ? retry_step_graph : step_graph
                if active_ref[] === nothing
                    active_ref[] = _dual_symplectic_capture_step_graph!(ranks, dev_f, dev_i, dev_retry_i,
                        SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                        eff_scheme, FlagShift, has_shift, Float64(fraction), per_tp,
                        h_ref, c0_ref, SimMetaData.GPUClipTimeStepToOutput, use_retry_graph,
                        inter_opts, transfer_mode, telemetry)
                    if active_ref[] === nothing
                        can_step_graph = false
                    end
                end
                if active_ref[] !== nothing
                    est_steps = dt_cur > 0.0 ? ceil(Int, (stop_deadline - sim_time) / dt_cur) : 1
                    k_batch = clamp(est_steps, 1, 16)
                    @inbounds begin
                        host_f[F_DT] = 0.0
                        host_f[F_TIME] = sim_time
                        host_f[F_DX] = travel
                        host_f[F_TOUT] = stop_deadline
                        host_f[F_DISP] = dt_cur
                        host_f[F_TCLIP] = 0.0
                        host_f[F_UMAX] = 0.0
                        host_f[8] = proposed_limit_ratio
                        host_f[9] = accepted_limit_ratio
                        host_f[10] = rebuild_thresh
                        fill!(host_i, Int32(0))
                    end
                    r1 = ranks[1]
                    exec = active_ref[]
                    CUDA.device!(r1.dev) do
                        s1 = r1.compute_stream
                        copyto!(dev_f, host_f)
                        copyto!(dev_i, host_i)
                        for _ in 1:k_batch
                            CUDA.launch(exec, s1)
                        end
                        CUDA.synchronize(s1)
                        copyto!(host_f, dev_f)
                        copyto!(host_i, dev_i)
                    end
                    status = Int(@inbounds host_i[I_STOP])
                    steps_done = Int(@inbounds host_i[I_ITER])
                    retries_done = Int(@inbounds host_i[7])
                    if steps_done > 0
                        sim_time = @inbounds host_f[F_TIME]
                        dt_cur = @inbounds host_f[F_DISP]
                        travel = @inbounds host_f[F_DX]
                        proposed_limit_ratio = @inbounds host_f[8]
                        accepted_limit_ratio = @inbounds host_f[9]
                        excluded_position += Int(@inbounds host_i[4])
                        excluded_density += Int(@inbounds host_i[5])
                        timestep_retries += retries_done
                        iteration += steps_done
                        telemetry.direct_batches += 1
                        telemetry.step_readbacks += 1
                        SimMetaData.TotalTime = sim_time
                        SimMetaData.Iteration = iteration
                        SimMetaData.CurrentTimeStep = T(dt_cur)
                        elem_bytes = ranks[1].quantized_halo ?
                            sizeof(HaloStateRecord16{D, TP}) :
                            sizeof(eltype(ranks[1].send_state_buf))
                        pred_bytes = (ranks[1].n_send_state + ranks[2].n_send_state) * elem_bytes
                        corr_bytes = (ranks[1].n_send + ranks[2].n_send) * elem_bytes
                        if pred_bytes > 0
                            telemetry.halo_exchanges += steps_done
                            telemetry.total_halo_bytes += steps_done * pred_bytes
                        end
                        if corr_bytes > 0
                            telemetry.halo_exchanges += steps_done + retries_done
                            telemetry.total_halo_bytes += (steps_done + retries_done) * corr_bytes
                        end
                    end
                    if status == 0
                        continue
                    elseif status == 1
                        break
                    elseif status == 2
                        for r_idx in 1:2
                            CUDA.device!(ranks[r_idx].dev) do
                                CUDA.synchronize(ranks[r_idx].compute_stream)
                                CUDA.synchronize(ranks[r_idx].copy_stream)
                            end
                        end
                        if SimDualGPU.rebalance_every > 0 && rebuild_count % SimDualGPU.rebalance_every == 0
                            cut_dev = _maybe_rebalance_cut!(ranks, cut_dev, split_axis, Float64(SimKernel.H), SimDualGPU, telemetry)
                        end
                        _dual_rebuild_and_migrate!(ranks, cut_dev, split_axis, SimKernel, SimConstants,
                            NoMDBC(), halo_skin_actual, transfer_mode, origin, alloc_opts, telemetry;
                            threads_i = inter_opts.threads, K_i = 1, fuse_corrector = false,
                            per_plan = per_plan)
                        rebuild_count += 1
                        travel = 0.0
                        halo_fresh = true
                        step_graph[] = nothing
                        retry_step_graph[] = nothing
                        continue
                    elseif status == 3 && !use_retry_graph
                        # Promote to the 1-retry graph on future batches; handle this step via host retry
                        use_retry_graph = true
                    end
                    # status == 3 (retry_needed) or status == 4 (invalid_state):
                    # fall through to the exact host path for this step (Position/Velocity/Density untouched).
                end
            end

            dt = SimMetaData.GPUClipTimeStepToOutput ? min(dt_cur, stop_deadline - sim_time) : dt_cur
            step = HostStep(dt, sim_time)
            predictor_limit = _dual_symplectic_force_stage!(ranks, false, step,
                SimDensityDiffusion, SimViscosity, SimKernel, SimConstants, eff_scheme,
                Val(false), inter_opts, transfer_mode, telemetry; exchange_state = !halo_fresh)
            halo_fresh = false
            if eff_scheme.respect_stability_limits
                proposed_limit_ratio = max(proposed_limit_ratio, dt / predictor_limit)
                dt = min(dt, predictor_limit)
                step = HostStep(dt, sim_time)
            end
            retries = 0
            corrector_limit = Inf
            while true
                for r_idx in 1:2
                    r = ranks[r_idx]
                    CUDA.device!(r.dev) do
                        CUDA.stream!(r.compute_stream) do
                            pos_h, vel_h = predictor_arrays(r.sup, r.gpu)
                            rho_h = predictor_density(r.sup, r.gpu)
                            GPUKernels.launch_dual_predictor!(pos_h, vel_h, rho_h,
                                r.gpu.Position, r.gpu.Velocity, r.gpu.Density, r.gpu.Acceleration, r.sup.dρdtI,
                                r.gpu.Type, dt, SimConstants;
                                exclusions = r.dual_symp.exclusions, periodicity = per_tp,
                                scheme = eff_scheme, target_indices = r.owned_indices)
                        end
                    end
                end
                corrector_limit = _dual_symplectic_force_stage!(ranks, true, step,
                    SimDensityDiffusion, SimViscosity, SimKernel, SimConstants, eff_scheme,
                    FlagShift, inter_opts, transfer_mode, telemetry; exchange_state = true)
                if !(eff_scheme.respect_stability_limits && dt > corrector_limit)
                    break
                end
                retries += 1
                retries <= 32 || error("Dual-GPU reference predictor timestep failed to satisfy corrector limit after 32 retries")
                dt = 0.95 * min(dt, predictor_limit, corrector_limit)
                step = HostStep(dt, sim_time)
                predictor_limit = _dual_symplectic_force_stage!(ranks, false, step,
                    SimDensityDiffusion, SimViscosity, SimKernel, SimConstants, eff_scheme,
                    Val(false), inter_opts, transfer_mode, telemetry; exchange_state = false)
                dt = min(dt, predictor_limit)
                step = HostStep(dt, sim_time)
            end
            if eff_scheme.respect_stability_limits
                accepted_limit_ratio = max(accepted_limit_ratio, dt / min(predictor_limit, corrector_limit))
                timestep_retries += retries
            end
            sim_time + dt > sim_time || error("Dual-GPU DualSPHysicsSymplectic timestep underflowed Float64 clock")

            for r_idx in 1:2
                r = ranks[r_idx]
                CUDA.device!(r.dev) do
                    CUDA.stream!(r.compute_stream) do
                        pos_h, vel_h = predictor_arrays(r.sup, r.gpu)
                        rho_h = predictor_density(r.sup, r.gpu)
                        GPUKernels.launch_dual_corrector!(r.gpu.Position, r.gpu.Velocity, r.gpu.Density,
                            pos_h, rho_h, r.gpu.Acceleration, r.sup.dρdtI, r.gpu.Type, dt, SimConstants;
                            gradient = has_shift ? r.sup.∇Cᵢ : nothing,
                            predictor_velocity = has_shift ? vel_h : nothing,
                            h = SimKernel.h, fraction, target_indices = r.owned_indices)
                    end
                end
            end
            if has_rot
                _dual_launch_rotation!(ranks, false, step, SimKernel;
                    fraction = 1.0, coeff_slot = 1, use_cell_overflow = false)
            end
            if has_damp
                for r_idx in 1:2
                    r = ranks[r_idx]
                    CUDA.device!(r.dev) do
                        CUDA.stream!(r.compute_stream) do
                            launch_damping!(r.damping, r.gpu.Position, r.gpu.Velocity, r.gpu.Type, step)
                        end
                    end
                end
            end

            fin_excl_pos = 0
            fin_excl_rho = 0
            fin_wrapped = 0.0
            fin_travel = 0.0
            for r_idx in 1:2
                r = ranks[r_idx]
                fin = CUDA.device!(r.dev) do
                    CUDA.stream!(r.compute_stream) do
                        pos_h, vel_h = predictor_arrays(r.sup, r.gpu)
                        GPUKernels.launch_dual_motion_finish!(r.dual_symp, r.gpu.Position, r.gpu.Velocity,
                            r.gpu.Density, pos_h, r.gpu.Type, dt, per_tp, eff_scheme;
                            predictor_travel = has_shift ? vel_h : nothing, target_indices = r.owned_indices)
                    end
                end
                fin_excl_pos += Int(fin[1])
                fin_excl_rho += Int(fin[2])
                fin_wrapped = max(fin_wrapped, Float64(fin[3]))
                fin_travel = max(fin_travel, Float64(fin[4]))
            end
            excluded_position += fin_excl_pos
            excluded_density += fin_excl_rho
            sim_time += dt
            dt_cur = min(predictor_limit, corrector_limit)
            travel += 2.0 * fin_travel
            iteration += 1
            telemetry.direct_batches += 1
            telemetry.step_readbacks += 3 + 2 * retries
            SimMetaData.TotalTime = sim_time
            SimMetaData.Iteration = iteration
            SimMetaData.CurrentTimeStep = T(dt_cur)

            if travel >= rebuild_thresh || fin_excl_pos + fin_excl_rho > 0 || fin_wrapped > 0.0
                for r_idx in 1:2
                    CUDA.device!(ranks[r_idx].dev) do
                        CUDA.synchronize(ranks[r_idx].compute_stream)
                        CUDA.synchronize(ranks[r_idx].copy_stream)
                    end
                end
                if SimDualGPU.rebalance_every > 0 && rebuild_count % SimDualGPU.rebalance_every == 0
                    cut_dev = _maybe_rebalance_cut!(ranks, cut_dev, split_axis, Float64(SimKernel.H), SimDualGPU, telemetry)
                end
                _dual_rebuild_and_migrate!(ranks, cut_dev, split_axis, SimKernel, SimConstants,
                    NoMDBC(), halo_skin_actual, transfer_mode, origin, alloc_opts, telemetry;
                    threads_i = inter_opts.threads, K_i = 1, fuse_corrector = false,
                    per_plan = per_plan)
                rebuild_count += 1
                travel = 0.0
                halo_fresh = true
                step_graph[] = nothing
                retry_step_graph[] = nothing
            end
        end

        if sample_index <= length(sample_times) && sim_time >= sample_deadline
            _dual_gather_owned_to_host!(SimParticles, ranks, download_fields, origin)
            SimStateSampling.sample(sim_time, SimParticles)
            while sample_index <= length(sample_times) && sample_times[sample_index] <= sim_time
                sample_index += 1
            end
            sim_time < frame_deadline && continue
        end

        for r_idx in 1:2
            CUDA.device!(ranks[r_idx].dev) do
                CUDA.synchronize(ranks[r_idx].compute_stream)
                CUDA.synchronize(ranks[r_idx].copy_stream)
            end
        end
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
                publish_telemetry!(SimLiveViewer;
                    frame = frame_counter, iteration = iteration,
                    sim_time = sim_time, dt = Float64(SimMetaData.CurrentTimeStep),
                    wall_time = wall_t,
                    cell_list_rebuilds = ranks[1].cl.nrebuilds + ranks[2].cl.nrebuilds,
                    grid_dims = Tuple(_dual_grid_origin_dims(ranks[1].cl)[2]),
                    frozen_particles = excluded_position + excluded_density,
                    readbacks = telemetry.step_readbacks,
                    captured_graphs = 0,
                    execution_path = :dual_gpu_direct)
            end
        end
    end

    dual_symp_diag = eff_scheme.respect_stability_limits ? (;
        proposed_limit_ratio,
        accepted_limit_ratio,
        timestep_retries,
    ) : nothing
    return (; sim_time, iteration, cut_dev, output_frames, write_time, run_status,
              frozen_particles = excluded_position + excluded_density,
              timestep_criteria = dual_symp_diag)
end
