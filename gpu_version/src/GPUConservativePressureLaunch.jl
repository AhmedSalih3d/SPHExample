# Included in GPUConservativePressure.jl

@inline _cp_cellgrid_params(::Type{CellGrid{D, R, Rx}}) where {D, R, Rx} = (D, R, Rx)
@inline _cp_cellgrid_params(::CellGrid{D, R, Rx}) where {D, R, Rx} = (D, R, Rx)
@inline _cp_cellgrid_params(g::AbstractArray{<:CellGrid}) = _cp_cellgrid_params(eltype(g))
@inline _cp_cellgrid_params(::Any) = nothing

function _cp_ensure_row_masks!(ws::ConservativePressureWorkspace, n::Int, nrows::Int)
    if size(ws.row_masks, 1) < n || size(ws.row_masks, 2) != nrows
        ws.row_masks = CuMatrix{Tuple{Int32, UInt32}}(undef, n, nrows)
    end
    return ws.row_masks
end

# ---------------------------------------------------------------------------
# Shared CP Kernel Launch Wrappers (Single-GPU & Dual-GPU)
# ---------------------------------------------------------------------------

@inline function _cp_launch_detect_fs_skin!(
        fs_skin, Position, Density, InvDensity, ParticleType,
        CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
        m₀::T, fs_thresh::T, n_active::Int32, step, periodicity,
        part_val, sph_clip; fastmath::Bool = (T === Float32)) where {T}
    blocks = cld(Int(n_active), _CP_THREADS)
    @cuda threads=_CP_THREADS blocks=blocks fastmath=fastmath _cp_detect_fs_skin_kernel!(
        fs_skin, Position, Density, InvDensity, ParticleType,
        CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
        m₀, fs_thresh, n_active, step, periodicity, part_val, sph_clip, Val(fastmath))
    return nothing
end

@inline function _cp_launch_rhs_mask!(
        ws, free_surface_mask,
        Position, Density, InvDensity, Velocity, Pressure, ParticleType,
        CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
        m₀::T, c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, fs_thresh::T, bulk_visc::T, p_shift::T, shift_damp::T,
        n_active::Int32, step, periodicity,
        part_val, check_types, apply_density, use_bulk, warm_start, has_directions, consistent_wall, sph_clip, shift_val,
        pmass = nothing; fastmath::Bool = (T === Float32)) where {T}
    blocks = cld(Int(n_active), _CP_THREADS)
    @cuda threads=_CP_THREADS blocks=blocks fastmath=fastmath _cp_rhs_mask_kernel!(
        ws.lambda, ws.r, ws.mu, ws.r_mu, ws.p_bulk,
        ws.active, ws.scalars, free_surface_mask,
        Position, Density, InvDensity, Velocity, Pressure, ParticleType,
        CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
        m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, fs_thresh, bulk_visc, p_shift, shift_damp, n_active, step, periodicity,
        part_val, check_types, apply_density, use_bulk, warm_start, has_directions, consistent_wall, sph_clip,
        Val(fastmath), shift_val, pmass)
    return nothing
end

@inline function _cp_launch_diag_init!(
        ws, r_c, dmat_c, off_c, cdims, shifts,
        Position, Density, InvDensity, ParticleType, CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
        m₀::T, n_active::Int32, step, periodicity,
        part_val, check_types, neumann_fs, apply_density, warm_start, sph_clip, use_tol, coarse_val, ew_val,
        pmass = nothing; fastmath::Bool = (T === Float32)) where {T}
    blocks = cld(Int(n_active), _CP_THREADS)
    @cuda threads=_CP_THREADS blocks=blocks fastmath=fastmath _cp_diag_init_kernel!(
        ws.lambda, ws.r, ws.p, ws.dmat,
        ws.mu, ws.r_mu, ws.p_mu, ws.d_mu,
        ws.active, ws.scalars,
        r_c, dmat_c, off_c, cdims, shifts,
        Position, Density, InvDensity, ParticleType, CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
        m₀, n_active, step, periodicity, part_val, check_types, neumann_fs, apply_density, warm_start, sph_clip,
        Val(fastmath), use_tol, coarse_val, ew_val, pmass)
    return nothing
end

@inline function _cp_launch_spmv!(
        ws, Position, PositionRef, Density, InvDensity, ParticleType, CellStart, CellID, grid, cell_overflow, SimKernel,
        m₀::T, n_active::Int32, cur::Int32, nxt::Int32, tol_sq::Float64, step, periodicity,
        part_val, check_types, solve_mu, sph_clip, use_tol, ew_val,
        pmass = nothing, fused_val = Val(false), next_val = Val(true), pos4 = nothing; fastmath::Bool = (T === Float32)) where {T}
    blocks = cld(Int(n_active), _CP_THREADS)
    @cuda threads=_CP_THREADS blocks=blocks fastmath=fastmath _cp_spmv_kernel!(
        ws.Ap, ws.p, ws.dmat, ws.Ap_mu, ws.p_mu, ws.d_mu,
        ws.active, ws.scalars,
        Position, PositionRef, Density, InvDensity, ParticleType, CellStart, CellID, grid, cell_overflow, SimKernel,
        m₀, n_active, cur, nxt, tol_sq, step, periodicity, part_val, check_types, solve_mu, sph_clip,
        Val(fastmath), use_tol, ew_val, pmass, fused_val, next_val, pos4)
    return nothing
end

@inline function _cp_launch_update!(
        ws, n_active::Int32, cur::Int32, nxt::Int32, tol_sq::Float64, step, ::Type{T},
        solve_mu, use_tol, is_last = Val(false), Density = nothing, pmass = nothing, fused_val = Val(false),
        lam_shift = nothing, shift_vel = nothing;
        fastmath::Bool = (T === Float32)) where {T}
    vec_blocks = cld(Int(n_active), _CP_VEC_THREADS)
    @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=fastmath _cp_update_kernel!(
        ws.lambda, ws.r, ws.p, ws.Ap, ws.dmat,
        ws.mu, ws.r_mu, ws.p_mu, ws.Ap_mu, ws.d_mu,
        ws.active, ws.scalars, n_active, cur, nxt, tol_sq, step, Val(T), solve_mu, use_tol, is_last,
        Density, pmass, fused_val, lam_shift, shift_vel)
    return nothing
end

@inline function _cp_launch_p_update!(
        ws, n_active::Int32, cur::Int32, nxt::Int32, tol_sq::Float64, step, ::Type{T},
        solve_mu, use_tol, Density = nothing, InvDensity = nothing, pmass = nothing, fused_val = Val(false);
        fastmath::Bool = (T === Float32)) where {T}
    vec_blocks = cld(Int(n_active), _CP_VEC_THREADS)
    @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=fastmath _cp_p_update_kernel!(
        ws.p, ws.Ap, ws.p_mu, ws.Ap_mu, ws.active,
        ws.scalars, n_active, cur, nxt, tol_sq, step, Val(T), solve_mu, use_tol,
        Density, InvDensity, pmass, fused_val)
    return nothing
end

@inline function _cp_launch_bulk_pressure!(
        p_bulk, fs_mask,
        Position, Density, InvDensity, Velocity, ParticleType,
        CellStart, WallCellStart, WallRowMask, vel_rho, CellID, grid, cell_overflow, SimKernel,
        m₀::T, c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, fs_thresh::T, bulk_visc::T,
        n_active::Int32, step, periodicity, part_val, sph_clip, pmass = nothing, pos4 = nothing;
        fastmath::Bool = (T === Float32)) where {T}
    blocks = cld(Int(n_active), _CP_THREADS)
    @cuda threads=_CP_THREADS blocks=blocks fastmath=fastmath _cp_bulk_pressure_kernel!(
        p_bulk, fs_mask, Position, Density, InvDensity, Velocity, ParticleType,
        CellStart, WallCellStart, WallRowMask, vel_rho, CellID, grid, cell_overflow, SimKernel,
        m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, fs_thresh, bulk_visc,
        n_active, step, periodicity, part_val, sph_clip, Val(fastmath), pmass,
        nothing, nothing, nothing, nothing, nothing, nothing, Val(false), pos4)
    return nothing
end

@inline function _cp_launch_visc_tau!(
        tau, vel_grad, fs_mask, Position, Density, InvDensity, Velocity, ParticleType,
        CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
        m₀::T, nu0::T, fs_thresh::T, r_g_inv::T, n_v::Int32, step, periodicity,
        part_val, sph_clip, consistent_wall, use_visc, use_vfilt, pmass = nothing;
        fastmath::Bool = (T === Float32)) where {T}
    blocks_v = cld(Int(n_v), _CP_THREADS)
    @cuda threads=_CP_THREADS blocks=blocks_v fastmath=fastmath _cp_visc_tau_kernel!(
        tau, vel_grad, fs_mask, Position, Density, InvDensity, Velocity, ParticleType,
        CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
        m₀, nu0, fs_thresh, r_g_inv, n_v, step, periodicity, part_val, sph_clip, Val(fastmath),
        consistent_wall, use_visc, use_vfilt, pmass)
    return nothing
end

@inline function _cp_launch_solver_apply_delta!(
        Acceleration, dρdtI, lam, mu, tau, vel_grad, active,
        Position, Density, InvDensity, Velocity, Pressure, ParticleType,
        CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
        m₀::T, c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, max_ratio::T, p_shift_lim::T, p_shift_pot::T,
        r0_sq::T, r0_inv::T, k_el::T, k_damp::T, alpha_v::T, nu0::T, nu_hp::T, r_hp_inv::T,
        n_active::Int32, step, periodicity, part_val, apply_rho, sph_clip,
        use_reg, ew_val, use_pot, use_visc, consistent_wall, use_vfilt,
        pmass = nothing, p_bulk = nothing; fastmath::Bool = (T === Float32)) where {T}
    blocks = cld(Int(n_active), _CP_THREADS)
    @cuda threads=_CP_THREADS blocks=blocks fastmath=fastmath _cp_solver_apply_delta_kernel!(
        Acceleration, dρdtI, lam, mu, tau, vel_grad, active,
        Position, Density, InvDensity, Velocity, Pressure, ParticleType,
        CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
        m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, max_ratio, p_shift_lim, p_shift_pot,
        r0_sq, r0_inv, k_el, k_damp, alpha_v, nu0, nu_hp, r_hp_inv,
        n_active, step, periodicity, part_val, apply_rho, sph_clip, Val(fastmath),
        use_reg, ew_val, use_pot, use_visc, consistent_wall, use_vfilt, pmass, p_bulk)
    return nothing
end

@inline function _cp_launch_compute_shift_vel!(
        shift_vel, fs_mask, pmass_buf, Position, Density, InvDensity, ParticleType,
        CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
        m₀::T, c₀::T, ρ₀::T, ρ₀⁻¹::T, dx::T, alpha_tv::T,
        n_active::Int32, step, periodicity, part_val, sph_clip, consistent_wall, use_vmas,
        Velocity, shifting_flow_coeff::T; fastmath::Bool = (T === Float32)) where {T}
    blocks = cld(Int(n_active), _CP_THREADS)
    @cuda threads=_CP_THREADS blocks=blocks fastmath=fastmath _cp_compute_shift_vel_kernel!(
        shift_vel, fs_mask, pmass_buf, Position, Density, InvDensity, ParticleType,
        CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
        m₀, c₀, ρ₀, ρ₀⁻¹, dx, alpha_tv,
        n_active, step, periodicity, part_val, sph_clip, Val(fastmath), consistent_wall, use_vmas,
        Velocity, shifting_flow_coeff)
    return nothing
end

@inline function _cp_launch_apply_tv_ale!(
        Acceleration, dρdtI, dm_dt, shift_vel, pmass_buf,
        Position, Density, InvDensity, Velocity, ParticleType,
        CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
        m₀::T, n_active::Int32, step, periodicity, part_val, sph_clip, use_vmas;
        fastmath::Bool = (T === Float32)) where {T}
    blocks = cld(Int(n_active), _CP_THREADS)
    @cuda threads=_CP_THREADS blocks=blocks fastmath=fastmath _cp_apply_tv_ale_kernel!(
        Acceleration, dρdtI, dm_dt, shift_vel, pmass_buf,
        Position, Density, InvDensity, Velocity, ParticleType,
        CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
        m₀, n_active, step, periodicity, part_val, sph_clip, Val(fastmath), use_vmas)
    return nothing
end

@inline function _cp_launch_floating_reaction!(
        Acceleration, lam, tau, active,
        Position, Density, InvDensity, Velocity, Pressure, ParticleType,
        GroupMarker, floating_indices, interaction_mass,
        CellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
        m₀::T, c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, max_ratio::T, p_shift_lim::T, p_shift_pot::T,
        r0_sq::T, r0_inv::T, k_el::T, k_damp::T, alpha_v::T, nu0::T,
        n_fl::Int32, step, periodicity, part_val, sph_clip,
        use_reg, ew_val, use_pot, use_visc, consistent_wall,
        pmass = nothing, p_bulk = nothing; fastmath::Bool = (T === Float32)) where {T}
    fl_blocks = cld(Int(n_fl), _CP_THREADS)
    @cuda threads=_CP_THREADS blocks=fl_blocks fastmath=fastmath _cp_solver_floating_reaction_kernel!(
        Acceleration, lam, tau, active,
        Position, Density, InvDensity, Velocity, Pressure, ParticleType,
        GroupMarker, floating_indices, interaction_mass,
        CellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
        m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, max_ratio, p_shift_lim, p_shift_pot,
        r0_sq, r0_inv, k_el, k_damp, alpha_v, nu0,
        n_fl, step, periodicity, part_val, sph_clip, Val(fastmath),
        use_reg, ew_val, use_pot, use_visc, consistent_wall, pmass, p_bulk)
    return nothing
end

function _run_force_pcg!(ws::ConservativePressureWorkspace{D, T, S}, Position, Density, InvDensity, Velocity, Pressure,
                         ParticleType, CellStart, WallCellStart, boundary_data, grid, cell_overflow, SimKernel,
                         m₀::T, c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, fs_thresh::T, bulk_visc::T, p_shift::T, shift_damp::T,
                         iterations::Int, mu_iterations::Int, tol_sq::Float64,
                         n_active::Int32, free_surface_mask, step,
                         part_val::Val{Partitioned}, check_types::Val{CheckTypes},
                         apply_density::Val{ApplyDensity},
                         use_bulk::Val{UseBulk}, neumann_fs::Val{NeumannFS}, warm_start::Val{WarmStart},
                         sph_clip::Val{SphClip}, ew_val::Val{EdgeWeight}, shift_val::Val{ShiftMode};
                         fastmath::Bool = false,
                         coarse_grid::Bool = false,
                         mixed_precision::Bool = false, consistent_wall::Val = Val(false),
                         periodicity = nothing, CellID = nothing, pmass = nothing) where {D, T, S, Partitioned, CheckTypes, ApplyDensity, UseBulk, NeumannFS, WarmStart, SphClip, EdgeWeight, ShiftMode}
    blocks = cld(Int(n_active), _CP_THREADS)
    vec_blocks = cld(Int(n_active), _CP_VEC_THREADS)
    n_total = Int32(length(Position))
    pack_blocks = cld(Int(n_total), _CP_VEC_THREADS)
    has_directions = Val(CheckTypes && _cp_wall_directions(boundary_data, consistent_wall) !== nothing)
    fm_val = Val(fastmath)
    use_tol = Val(tol_sq > 0.0)
    use_coarse = coarse_grid && periodicity === nothing && _cp_is_dense_cellgrid(grid) && iterations > 0
    coarse_val = Val(use_coarse)
    cws = use_coarse ? _ensure_coarse_workspace!(ws, grid) : nothing
    r_c_arg = cws === nothing ? nothing : cws.r_c
    dmat_c_arg = cws === nothing ? nothing : cws.dmat_c
    off_c_arg = cws === nothing ? nothing : cws.off_c
    cdims_arg = cws === nothing ? nothing : cws.dims
    shifts_arg = cws === nothing ? nothing : cws.shifts
    eff_mu_iters = ApplyDensity ? (mu_iterations < 0 ? iterations : min(mu_iterations, iterations)) : 0
    if use_coarse
        nc = cws.n_coarse
        cblocks = cld(Int(nc), _CP_VEC_THREADS)
        @cuda threads=_CP_VEC_THREADS blocks=cblocks _cp_coarse_zero_kernel!(
            cws.r_c, cws.lam_c, cws.dmat_c, cws.off_c, cws.scalars_c, nc, step, Val(D), Val(T), Val(S))
    end
    _cp_launch_rhs_mask!(ws, free_surface_mask,
        Position, Density, InvDensity, Velocity, Pressure, ParticleType,
        CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
        m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, fs_thresh, bulk_visc, p_shift, shift_damp, n_active, step, periodicity,
        part_val, check_types, apply_density, use_bulk, warm_start, has_directions, consistent_wall, sph_clip,
        shift_val, pmass; fastmath)
    _cp_launch_diag_init!(ws, r_c_arg, dmat_c_arg, off_c_arg, cdims_arg, shifts_arg,
        Position, Density, InvDensity, ParticleType, CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
        m₀, n_active, step, periodicity, part_val, check_types, neumann_fs, apply_density, warm_start, sph_clip,
        use_tol, coarse_val, ew_val, pmass; fastmath)

    # Optional 2-level cell-aggregate Galerkin coarse-grid warm-start (A_c = P^T A P, fused into diag_init!)
    if use_coarse
        nc = cws.n_coarse
        cblocks = cld(Int(nc), _CP_VEC_THREADS)
        @cuda threads=_CP_VEC_THREADS blocks=cblocks _cp_coarse_diag_inv_kernel!(
            cws.r_c, cws.z_c, cws.p_c, cws.dmat_c, cws.dinv_c, cws.scalars_c, nc, step, Val(D), Val(T), Val(S))
        coarse_iters = 12
        for ck in 1:coarse_iters
            ccur = Int32((ck - 1) & 1)
            cnxt = Int32(ck & 1)
            @cuda threads=_CP_VEC_THREADS blocks=cblocks fastmath=fastmath _cp_coarse_spmv_kernel!(
                cws.Ap_c, cws.p_c, cws.dmat_c, cws.off_c, cws.scalars_c, cws.dims, nc, ccur, cnxt, step, Val(T))
            @cuda threads=_CP_VEC_THREADS blocks=cblocks fastmath=fastmath _cp_coarse_update_kernel!(
                cws.lam_c, cws.r_c, cws.z_c, cws.p_c, cws.Ap_c, cws.dinv_c, cws.scalars_c, nc, ccur, cnxt, step, Val(T))
            if ck < coarse_iters
                @cuda threads=_CP_VEC_THREADS blocks=cblocks fastmath=fastmath _cp_coarse_p_update_kernel!(
                    cws.p_c, cws.z_c, cws.dinv_c, cws.scalars_c, nc, ccur, cnxt, step, Val(T))
            end
        end
        @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_coarse_prolong_kernel!(
            ws.lambda, ws.p, cws.lam_c, ws.active,
            Position, CellID, grid, SimKernel, cws.dims, cws.shifts, n_active, step)
        # Recompute fine residual r <- r - A (P lam_c) via 1 fine SpMV (cur=1, nxt=0 zeroes scalars[1] before refresh!)
        @cuda threads=_CP_THREADS blocks=blocks fastmath=fastmath _cp_spmv_kernel!(
            ws.Ap, ws.p, ws.dmat, ws.Ap_mu, ws.p_mu, ws.d_mu,
            ws.active, ws.scalars,
            Position, nothing, Density, InvDensity, ParticleType, CellStart, CellID, grid, cell_overflow, SimKernel,
            m₀, n_active, Int32(1), Int32(0), 0.0, step, periodicity, part_val, check_types, Val(false), sph_clip, fm_val, Val(false), ew_val, pmass, Val(false), Val(true))
        @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_coarse_refresh_r_kernel!(
            ws.r, ws.p, ws.Ap, ws.dmat, ws.active, ws.scalars, n_active, step)
    end

    # Optional Mixed-Precision Float32 defect-correction inner PCG for Float64 runs
    if mixed_precision && T === Float64 && ws.mixed !== nothing && iterations > 0
        mx = ws.mixed
        kern32 = SPHKernelInstance{D, Float32}(SimKernel.kernel; h = Float32(SimKernel.h), k = Float32(SimKernel.k))
        m₀_32 = Float32(m₀)
        @cuda threads=_CP_VEC_THREADS blocks=pack_blocks _cp_cast_to_f32_kernel!(
            mx.pos32, mx.inv_rho32, mx.lam32, mx.r32, mx.p32, mx.dmat32,
            mx.mu32, mx.r_mu32, mx.p_mu32, mx.d_mu32,
            Position, Density, InvDensity, ws.r, ws.p, ws.dmat,
            ws.r_mu, ws.p_mu, ws.d_mu,
            n_total, n_active, step, Val(D), Val(S), apply_density)
        for k in 1:iterations
            solve_mu_k = Val(ApplyDensity && k <= eff_mu_iters)
            cur = Int32((k - 1) & 1)
            nxt = Int32(k & 1)
            @cuda threads=_CP_THREADS blocks=blocks fastmath=true _cp_spmv_kernel!(
                mx.Ap32, mx.p32, mx.dmat32, mx.Ap_mu32, mx.p_mu32, mx.d_mu32,
                ws.active, ws.scalars,
                mx.pos32, Position, Density, mx.inv_rho32, ParticleType, CellStart, CellID, grid, cell_overflow, kern32,
                m₀_32, n_active, cur, nxt, tol_sq, step, periodicity, part_val, check_types, solve_mu_k, sph_clip, Val(true), use_tol, ew_val, nothing, Val(false), Val(true))
            @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=true _cp_update_kernel!(
                mx.lam32, mx.r32, mx.p32, mx.Ap32, mx.dmat32,
                mx.mu32, mx.r_mu32, mx.p_mu32, mx.Ap_mu32, mx.d_mu32,
                ws.active, ws.scalars, n_active, cur, nxt, tol_sq, step, Val(Float32), solve_mu_k, use_tol, Val(k == iterations), nothing, nothing, Val(false), nothing, nothing)
            if k < iterations
                @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=true _cp_p_update_kernel!(
                    mx.p32, mx.Ap32, mx.p_mu32, mx.Ap_mu32, ws.active,
                    ws.scalars, n_active, cur, nxt, tol_sq, step, Val(Float32), solve_mu_k, use_tol, nothing, nothing, nothing, Val(false))
            end
        end
        @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_accum_from_f32_kernel!(
            ws.lambda, mx.lam32, ws.mu, mx.mu32, ws.active, n_active, step, Val(D), apply_density)
        return ws.lambda
    end

    for k in 1:iterations
        solve_mu_k = Val(ApplyDensity && k <= eff_mu_iters)
        cur = Int32((k - 1) & 1)
        nxt = Int32(k & 1)
        _cp_launch_spmv!(ws, Position, nothing, Density, InvDensity, ParticleType, CellStart, CellID, grid, cell_overflow, SimKernel,
            m₀, n_active, cur, nxt, tol_sq, step, periodicity, part_val, check_types, solve_mu_k, sph_clip, use_tol, ew_val, pmass; fastmath)
        _cp_launch_update!(ws, n_active, cur, nxt, tol_sq, step, T, solve_mu_k, use_tol, Val(k == iterations); fastmath)
        if k < iterations
            _cp_launch_p_update!(ws, n_active, cur, nxt, tol_sq, step, T, solve_mu_k, use_tol; fastmath)
        end
    end
    return ws.lambda
end

"""
    solve_conservative_pressure_lambda!(ws, Position, Density, Pressure, CellStart, grid, SimKernel, m₀, cfg)

Compute the 1st-order strictly-central force projection multipliers `λ ∈ R^D`
in `ws` using `cfg.iterations` Block-PCG sweeps. Returns `ws.lambda`.
"""
function solve_conservative_pressure_lambda!(ws::ConservativePressureWorkspace{D, T}, Position, Density, Pressure,
                                             CellStart, grid, SimKernel, m₀, cfg::ConservativePressure;
                                             periodicity = nothing) where {D, T}
    n = Int32(length(Position))
    n == 0 && return ws.lambda
    eff_tol = cfg.tolerance < zero(cfg.tolerance) ? 0.0 : Float64(cfg.tolerance)
    tol_sq = eff_tol * eff_tol
    ew_val = _cp_ew_val(cfg.edge_weight)
    return _run_force_pcg!(ws, Position, Density, nothing, nothing, Pressure, nothing, CellStart, nothing, nothing, grid, nothing, SimKernel,
                           T(m₀), zero(T), one(T), one(T), zero(T), T(cfg.free_surface_threshold), zero(T), zero(T), zero(T),
                           cfg.iterations, cfg.mu_iterations, tol_sq, n, nothing, nothing,
                           Val(false), Val(false), Val(false), Val(false), Val(false), Val(false), Val(false), ew_val, Val(:none);
                           fastmath = false, coarse_grid = cfg.coarse_grid, mixed_precision = cfg.mixed_precision, periodicity)
end

"""
    launch_conservative_pressure_acceleration!(Acceleration, ws, Position, Density, Pressure,
                                               CellStart, grid, SimKernel, m₀, cfg)

Solve for the 1st-order force-projection multipliers `λ` and write the
strictly-central, 1st-order conservative pressure acceleration into `Acceleration`.
"""
function launch_conservative_pressure_acceleration!(Acceleration, ws::ConservativePressureWorkspace{D, T},
                                                    Position, Density, Pressure, CellStart, grid,
                                                    SimKernel, m₀, cfg::ConservativePressure;
                                                    periodicity = nothing) where {D, T}
    n = Int32(length(Position))
    n == 0 && return nothing
    lam = solve_conservative_pressure_lambda!(ws, Position, Density, Pressure, CellStart, grid, SimKernel, m₀, cfg; periodicity)
    blocks = cld(Int(n), _CP_THREADS)
    @cuda threads=_CP_THREADS blocks=blocks _cp_accel_kernel!(
        Acceleration, lam, ws.active, Position, Density, Pressure, CellStart, grid, SimKernel,
        T(m₀), T(cfg.max_correction_ratio), n, periodicity, _cp_ew_val(cfg.edge_weight))
    return nothing
end

# ---------------------------------------------------------------------------
# Unified Advection-Shifting Modes:
#   - :transport_velocity (Adami et al. 2013 constant-mass TVF)
#   - :conservative_ale   (skew-symmetric variable-mass conservative ALE-SPH)
# ---------------------------------------------------------------------------

function _cp_compute_shift_vel_kernel!(shift_vel, free_surface_mask, pmass,
                                       Position, Density, InvDensity, ParticleType,
                                       CellStart, WallCellStart, CellID, boundary_data, gridarg, cell_overflow, SimKernel,
                                       m₀::T, c₀::T, ρ₀::T, ρ₀⁻¹::T, dx::T, alpha_tv::T,
                                       n_active::Int32, step, periodicity, ::Val{Partitioned}, ::Val{SphClip},
                                       ::Val{FastMath}, ::Val{ConsistentWall}, ::Val{VarMass},
                                       Velocity = nothing, flow_coeff::T = zero(T)) where {T, Partitioned, SphClip, FastMath, ConsistentWall, VarMass}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    D = length(eltype(Position))
    @inbounds if (!Partitioned && Int32(ParticleType[i]) != Int32(Fluid))
        shift_vel[i] = zero(SVector{D, T})
        return nothing
    end
    @inbounds if free_surface_mask !== nothing && free_surface_mask[i] != UInt8(0)
        shift_vel[i] = zero(SVector{D, T})
        return nothing
    end
    grid = load_grid(gridarg)
    TP = eltype(eltype(Position))
    L = D * D
    (; h, h⁻¹, H, H⁻¹, H²) = SimKernel
    R = _cp_stencil_reach(grid, periodicity)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    use_clip = SphClip && periodicity === nothing && grid isa CellGrid
    s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
    s_clip = use_clip ? cell_size(grid, H) : zero(T)
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    wall_dirs = _cp_wall_directions(boundary_data, Val(ConsistentWall))
    wall_slots = _cp_boundary_slots(boundary_data)
    has_dirs = wall_dirs !== nothing
    need_flow_vel = (flow_coeff > zero(T)) && (Velocity !== nothing)
    n_img = _cp_periodic_shift_count(periodicity)
    @inbounds begin
        xi = Position[i]
        vi = need_flow_vel ? Velocity[i] : zero(SVector{D, T})
        V0 = m₀ * ρ₀⁻¹
        use_rep = dx > zero(T)
        inv_W_dx = use_rep ? inv(Wᵢⱼ(SimKernel, dx * h⁻¹)) : zero(T)
        grad_C = zero(SVector{D, T})
        wall_dir = zero(SVector{D, T})
        w_wall_sum = zero(T)
        Mw_acc = zero(SMatrix{D, D, T, L})
        u_rel_num = zero(T)
        u_rel_den = zero(T)
        has_wall = false
        min_d2_fs = H²
        WallStart = (Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
        for img in Int32(1):n_img
            active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
            active_img || continue
            xq = xi + shift
            c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
            relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? _rel_finite(relᵢ) : false
            for dz in dz_lo:dz_hi
                δ_dz = δ_ov
                r_z² = zero(T)
                ok_dz = rel_ok
                if use_clip && D == 3
                    δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                    r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                    ok_dz && r_z² > H² && continue
                end
                zoff = dz * ny
                for dy in -R:R
                    rowoff = (dy + zoff) * nx
                    dx_lo = Int32(0); dx_hi = Int32(-1)
                    if use_clip
                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    end
                    j = jlo
                    while j <= jhi
                        if j != i && (Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                            is_fluid_j = Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                            xij = SVector{D, T}(xq - Position[j])
                        r2 = dot(xij, xij)
                        if r2 > zero(T) && r2 <= H²
                            inv_d = _cp_inv_d(r2, Val(FastMath))
                            d = r2 * inv_d
                            q = d * h⁻¹
                            # Measure purely geometric spacing disorder with constant V0 = m₀/ρ₀
                            # so neither variable particle masses nor density/pressure gradients
                            # pump particles into high-pressure corners on a uniform lattice.
                            mj = (VarMass && is_fluid_j) ? pmass[j] : m₀
                            Vj = mj * _cp_inv_rho(InvDensity, Density, j, T)
                            if is_fluid_j
                                if free_surface_mask !== nothing && free_surface_mask[j] != UInt8(0)
                                    min_d2_fs = min(min_d2_fs, r2)
                                end
                                if (need_flow_vel || use_rep) && has_radial_gradient(SimKernel)
                                    w_f, rf_f = kernel_value_and_radial_factor(SimKernel, q, d)
                                    g = rf_f * xij
                                else
                                    g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xij) : ∇Wᵢⱼ(SimKernel, q, xij, d)
                                    w_f = (need_flow_vel || use_rep) ? Wᵢⱼ(SimKernel, q) : zero(T)
                                end
                                if need_flow_vel
                                    dv_f = vi - Velocity[j]
                                    vw_f = Vj * w_f
                                    u_rel_num += vw_f * dot(dv_f, dv_f)
                                    u_rel_den += vw_f
                                end
                                if use_rep
                                    wr_f = w_f * inv_W_dx
                                    wr_f2 = wr_f * wr_f
                                    grad_C += (V0 * (one(T) + T(0.2) * (wr_f2 * wr_f2))) * g
                                else
                                    grad_C += V0 * g
                                end
                            else
                                has_wall = true
                                w = Wᵢⱼ(SimKernel, q)
                                g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xij) : ∇Wᵢⱼ(SimKernel, q, xij, d)
                                if use_rep
                                    wr_w = w * inv_W_dx
                                    wr_w2 = wr_w * wr_w
                                    grad_C += (V0 * (one(T) + T(0.2) * (wr_w2 * wr_w2))) * g
                                else
                                    grad_C += V0 * g
                                end
                                Vj_w = Vj * w
                                if need_flow_vel
                                    dv_w = vi - Velocity[j]
                                    u_rel_num += Vj_w * dot(dv_w, dv_w)
                                    u_rel_den += Vj_w
                                end
                                if has_dirs
                                    slot_j = wall_slots === nothing ? j : wall_slots[j]
                                    if slot_j > Int32(0)
                                        nj = wall_dirs[slot_j]
                                        n2 = dot(nj, nj)
                                        if n2 > zero(T)
                                            inv_n2 = _cp_inv_d(n2, Val(FastMath))
                                            Mw_acc += (Vj_w * (inv_n2 * inv_n2)) * (nj * nj')
                                        end
                                    end
                                else
                                    wall_dir += Vj * g
                                    w_wall_sum += Vj_w
                                end
                            end
                        end
                    end
                    j += Int32(1)
                end
                if WallStart !== nothing
                    wlo, whi = use_clip ? clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi) : _cp_row_range(periodicity, grid, WallStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    widx = wlo
                    while widx <= whi
                        xij = SVector{D, T}(xq - Position[widx])
                        r2 = dot(xij, xij)
                        if r2 > zero(T) && r2 <= H²
                            has_wall = true
                            inv_d = _cp_inv_d(r2, Val(FastMath))
                            d = r2 * inv_d
                            q = d * h⁻¹
                            Vw = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                            w = Wᵢⱼ(SimKernel, q)
                            g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xij) : ∇Wᵢⱼ(SimKernel, q, xij, d)
                            if use_rep
                                wr_w = w * inv_W_dx
                                wr_w2 = wr_w * wr_w
                                grad_C += (V0 * (one(T) + T(0.2) * (wr_w2 * wr_w2))) * g
                            else
                                grad_C += V0 * g
                            end
                            Vw_w = Vw * w
                            if need_flow_vel
                                dv_w = vi - Velocity[widx]
                                u_rel_num += Vw_w * dot(dv_w, dv_w)
                                u_rel_den += Vw_w
                            end
                            if has_dirs
                                slot_w = wall_slots === nothing ? widx : wall_slots[widx]
                                if slot_w > Int32(0)
                                    nw = wall_dirs[slot_w]
                                    n2 = dot(nw, nw)
                                    if n2 > zero(T)
                                        inv_n2 = _cp_inv_d(n2, Val(FastMath))
                                        Mw_acc += (Vw_w * (inv_n2 * inv_n2)) * (nw * nw')
                                    end
                                end
                            else
                                wall_dir += Vw * g
                                w_wall_sum += Vw_w
                            end
                        end
                        widx += Int32(1)
                    end
                end
            end
        end
        end
        g_tan = grad_C
        if has_wall
            Mw = if has_dirs
                Mw_acc
            else
                wd2 = dot(wall_dir, wall_dir)
                if wd2 > zero(T) && w_wall_sum > zero(T)
                    nw = wall_dir * _cp_inv_d(wd2, Val(FastMath))
                    w_wall_sum * (nw * nw')
                else
                    zero(SMatrix{D, D, T, L})
                end
            end
            g_tan = _wall_normal_filter(Mw, g_tan, T(0.03))
        end
        s_fs = free_surface_mask === nothing ? one(T) : _cp_fs_ramp(min_d2_fs, H, H²)
        u_rms = (need_flow_vel && u_rel_den > zero(T)) ? CUDA.sqrt(u_rel_num / u_rel_den) : zero(T)
        u_shift = min(alpha_tv * c₀ + flow_coeff * u_rms, T(0.1) * c₀)
        dv = -(s_fs * h * u_shift) * g_tan
        dv2 = dot(dv, dv)
        dt = _cp_step_dt(step, zero(T))
        v_cap = dt > zero(T) ? min(T(0.05) * c₀, T(0.2) * dx / dt) : T(0.05) * c₀
        if dv2 > v_cap * v_cap
            dv = dv * (v_cap * _cp_inv_d(dv2, Val(FastMath)))
        end
        shift_vel[i] = dv
    end
    return nothing
end

function _cp_apply_tv_ale_kernel!(Acceleration, dρdtI, dm_dt, shift_vel, pmass,
                                  Position, Density, InvDensity, Velocity, ParticleType,
                                  CellStart, WallCellStart, CellID, gridarg, cell_overflow, SimKernel,
                                  m₀::T, n_active::Int32, step, periodicity,
                                  ::Val{Partitioned}, ::Val{SphClip}, ::Val{FastMath}, ::Val{VarMass}) where {T, Partitioned, SphClip, FastMath, VarMass}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if (!Partitioned && Int32(ParticleType[i]) != Int32(Fluid))
        if VarMass
            dm_dt[i] = zero(T)
        end
        return nothing
    end
    grid = load_grid(gridarg)
    D = length(eltype(Position))
    TP = eltype(eltype(Position))
    (; h⁻¹, H, H⁻¹, H²) = SimKernel
    R = _cp_stencil_reach(grid, periodicity)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    use_clip = SphClip && periodicity === nothing && grid isa CellGrid
    s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
    s_clip = use_clip ? cell_size(grid, H) : zero(T)
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    n_img = _cp_periodic_shift_count(periodicity)
    @inbounds begin
        xi = Position[i]
        ρi = Density[i]
        mi = VarMass ? pmass[i] : m₀
        Vi = mi * _cp_inv_rho(InvDensity, Density, i, T)
        vi = Velocity[i]
        dvi = shift_vel[i]
        f_acc = zero(SVector{D, T})
        drho_acc = zero(T)
        dm_acc = zero(T)
        WallStart = (Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
        for img in Int32(1):n_img
            active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
            active_img || continue
            xq = xi + shift
            c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
            relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? _rel_finite(relᵢ) : false
            for dz in dz_lo:dz_hi
                δ_dz = δ_ov
                r_z² = zero(T)
                ok_dz = rel_ok
                if use_clip && D == 3
                    δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                    r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                    ok_dz && r_z² > H² && continue
                end
                zoff = dz * ny
                for dy in -R:R
                    rowoff = (dy + zoff) * nx
                    dx_lo = Int32(0); dx_hi = Int32(-1)
                    if use_clip
                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    end
                    j = jlo
                    while j <= jhi
                        if j != i && (Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                            is_fluid_j = Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                            xij = SVector{D, T}(xq - Position[j])
                        r2 = dot(xij, xij)
                        if r2 > zero(T) && r2 <= H²
                            inv_d = _cp_inv_d(r2, Val(FastMath))
                            d = r2 * inv_d
                            q = d * h⁻¹
                            g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xij) : ∇Wᵢⱼ(SimKernel, q, xij, d)
                            ρj = Density[j]
                            if is_fluid_j
                                inv_rhoj = _cp_inv_rho(InvDensity, Density, j, T)
                                Vj_m0 = m₀ * inv_rhoj
                                mj = VarMass ? pmass[j] : m₀
                                Vj = VarMass ? (mj * inv_rhoj) : Vj_m0
                                ViVj = Vi * Vj
                                vj = Velocity[j]
                                dvj = shift_vel[j]
                                if VarMass
                                    # Skew-symmetric variable-mass conservative ALE-SPH with
                                    # symmetric pairwise mass-bound limiter: exact global mass,
                                    # linear momentum, kinetic-energy neutrality, and Galilean
                                    # invariance to machine precision. The density gains the same
                                    # flux, so m/ρ changes only through the divergence of δv.
                                    v_flux = ViVj * dot(dvi + dvj, g)
                                    q_raw = T(0.5) * (ρi + ρj) * v_flux
                                    q_ij = _cp_limit_mass_flux(q_raw, mi, mj, m₀)
                                    dm_acc += q_ij
                                    f_acc += (T(0.5) * q_ij) * (vj - vi)
                                    drho_acc += Vj * (ρi * dot(dvi - dvj, g)) + q_ij * (ρi / mi)
                                else
                                    # Adami et al. (2013) Transport-Velocity Formulation (constant mass m₀)
                                    # paired with Sun et al. (2019) Eq. 14 ratchet-free ALE continuity.
                                    f_acc += ViVj * (ρi * vi * dot(dvi, g) + ρj * vj * dot(dvj, g))
                                    drho_acc += Vj_m0 * (ρi * dot(dvi - dvj, g) + dot(ρi * dvi + ρj * dvj, g))
                                end
                            else
                                # Wall neighbor (dv_w = 0, no mass exchange): variable-mass particles
                                # only dilate, ρ_i V_w (dv_i · ∇W). Constant-mass TVF adds the
                                # half-support tangential advection.
                                Vw = m₀ * _cp_inv_rho(InvDensity, Density, j, T)
                                drho_acc += (VarMass ? ρi : T(0.5) * (ρi + ρj)) * Vw * dot(dvi, g)
                            end
                        end
                    end
                    j += Int32(1)
                end
                if WallStart !== nothing
                    wlo, whi = use_clip ? clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi) : _cp_row_range(periodicity, grid, WallStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    widx = wlo
                    while widx <= whi
                        xij = SVector{D, T}(xq - Position[widx])
                        r2 = dot(xij, xij)
                        if r2 > zero(T) && r2 <= H²
                            inv_d = _cp_inv_d(r2, Val(FastMath))
                            d = r2 * inv_d
                            q = d * h⁻¹
                            g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xij) : ∇Wᵢⱼ(SimKernel, q, xij, d)
                            ρw = Density[widx]
                            Vw = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                            drho_acc += (VarMass ? ρi : T(0.5) * (ρi + ρw)) * Vw * dot(dvi, g)
                        end
                        widx += Int32(1)
                    end
                end
            end
        end
        end
        Acceleration[i] += f_acc / mi
        if dρdtI !== nothing
            dρdtI[i] += drho_acc
        end
        if VarMass
            dm_dt[i] = dm_acc
        end
    end
    return nothing
end

function _cp_advect_shift_kernel!(Position, PosCells, CellID, pmass, shift_vel, dm_dt, ParticleType,
                                  gridarg, cell_overflow, H::T, m₀::T, factor::T, dt_fb::T,
                                  n_active::Int32, step, ov_slot::Int32, ::Val{Partitioned}, ::Val{UpdateMass}) where {T, Partitioned, UpdateMass}
    _cp_step_active(step) || return nothing
    i = thread_index()
    D = length(eltype(Position))
    TP = eltype(eltype(Position))
    ov = zero(T)
    @inbounds if i <= n_active && (Partitioned || Int32(ParticleType[i]) == Int32(Fluid))
        dt = _cp_step_dt(step, dt_fb)
        dt_eff = factor * dt
        x = Position[i] + SVector{D, TP}(shift_vel[i] * dt_eff)
        Position[i] = x
        if PosCells !== nothing || cell_overflow !== nothing
            grid = load_grid(gridarg)
            c = CellID[i]
            if c == Int32(1)
                PosCells === nothing || (PosCells[i] = eltype(PosCells)(zero(x), c))
            else
                s = cell_size(grid, H)
                pc = pos_cell(x, c, grid, s)
                PosCells === nothing || (PosCells[i] = pc)
                if cell_overflow !== nothing
                    ov = cell_overflow_distance(pc.rel, s)
                    if D == 3 && ov > zero(T) && length(cell_overflow) >= CELL_OVERFLOW_SLAB_LEN
                        update_slab_overflow!(cell_overflow, ov, cell_local_z(grid, c), ov_slot)
                    end
                end
            end
        end
        if UpdateMass
            pmass[i] = max(pmass[i] + dm_dt[i] * dt_eff, T(0.25) * m₀)
        end
    end
    if cell_overflow !== nothing
        block_update_cell_overflow!(cell_overflow, ov, ov_slot)
    end
    return nothing
end

function launch_conservative_pressure_advect_shift!(state::ConservativePressureState{D, T}, Position, ParticleType,
                                                    PosCells, CellID, grid, H, m₀, step, factor::Real, n_fluid = nothing;
                                                    update_mass::Bool = false, cell_overflow = nothing,
                                                    overflow_slot::Int32 = Int32(1), dt_fallback::Real = 0.0) where {D, T}
    (; cfg, ws) = state
    _cp_uses_advect_shift(cfg) || return nothing
    isempty(ws.shift_vel) && return nothing
    partitioned = n_fluid !== nothing
    n_active = Int32(partitioned ? n_fluid : length(Position))
    n_active <= Int32(0) && return nothing
    do_mass = update_mass && cfg.shifting_mode === :conservative_ale && !isempty(ws.pmass) && ws.pmass_ready
    blocks = cld(Int(n_active), _CP_VEC_THREADS)
    @cuda threads=_CP_VEC_THREADS blocks=blocks _cp_advect_shift_kernel!(
        Position, PosCells, CellID, ws.pmass, ws.shift_vel, ws.dm_dt, ParticleType,
        grid, cell_overflow, T(H), T(m₀), T(factor), T(dt_fallback),
        n_active, step, overflow_slot, Val(partitioned), Val(do_mass))
    return nothing
end

"""
    launch_conservative_pressure_delta!(state, Acceleration, Position, Density, ParticleType,
                                        CellStart, WallCellStart, grid, SimKernel, SimConstants, n_fluid;
                                        free_surface_mask = nothing, dρdtI = nothing, Velocity = nothing, step = nothing)

Solve for the 1st-order force-projection multipliers `λ ∈ R^D` (and optional `K = 1`
pairwise-conservative continuity multipliers `μ` and zero-shear bulk divergence damping)
and accumulate the additive strictly-central conservative corrections directly into
`Acceleration` (and `dρdtI` when `apply_to_density = true`) on top of standard symmetric SPH.
"""
# Lightweight zero-lag Stokes bulk pressure pass for stages where the full PCG setup kernel
# does not execute (predictor half-steps with predictor_iterations = 0, odd steps with
# solve_every > 1, or standalone iterations = 0 with bulk_viscosity > 0):
#   p_bulk[i] = -(s_fs * α_bulk * ρ_i * c_0 * h) * tr(B_i^{-1} ∇v_i)
# Strictly zero on free surfaces (s_fs = 0) and active everywhere in the fluid interior
# right up to solid and floating walls (homogeneous Neumann p_bulk,w = p_bulk,i).
function _cp_bulk_pressure_kernel!(p_bulk_out, fs_skin_in,
                                   Position, Density, InvDensity, Velocity, ParticleType,
                                   CellStart, WallCellStart, WallRowMask, vel_rho, CellID, gridarg, cell_overflow, SimKernel,
                                   m₀::T, c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, fs_thresh::T, bulk_visc::T,
                                   n_active::Int32, step, periodicity,
                                   ::Val{Partitioned}, ::Val{SphClip}, ::Val{FastMath},
                                   pmass = nothing,
                                   density_gradient_out = nothing,
                                   fluid_wall_normals_out = nothing,
                                   pack3d_out = nothing, lam_in = nothing, shift_vel_in = nothing, active_in = nothing,
                                   ::Val{AllActive} = Val(false),
                                   pos4 = nothing,
                                   row_masks = nothing) where {T, Partitioned, SphClip, FastMath, AllActive}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if !Partitioned && Int32(ParticleType[i]) != Int32(Fluid)
        p_bulk_out[i] = zero(T)
        density_gradient_out === nothing || (density_gradient_out[i] = zero(SVector{length(eltype(Position)), T}))
        return nothing
    end
    D = length(eltype(Position))
    TP = eltype(eltype(Position))
    if pos4 !== nothing
        xi_p4, wi_p4 = _cp_load_pos4(pos4, i)
        xi = SVector{D, TP}(xi_p4)
        mi = pmass === nothing ? m₀ : abs(T(wi_p4))
        is_skin_i = (fs_skin_in !== nothing && wi_p4 < 0.0f0)
    else
        is_skin_i = @inbounds (fs_skin_in !== nothing && fs_skin_in[i] != UInt8(0))
        xi = zero(SVector{D, TP})
        mi = zero(T)
    end
    if is_skin_i && density_gradient_out === nothing && fluid_wall_normals_out === nothing && row_masks === nothing
        @inbounds begin
            p_bulk_out[i] = zero(T)
            if pack3d_out !== nothing
                act = AllActive || (active_in[i] != UInt8(0))
                li = act ? lam_in[i] : zero(SVector{3, Float32})
                sv = shift_vel_in === nothing ? zero(SVector{3, Float32}) : shift_vel_in[i]
                mi_p = pos4 !== nothing ? Float32(mi) : Float32(_cp_mass(pmass, i, m₀))
                pack3d_out[i] = SVector{8, Float32}(
                    Float32(li[1]), Float32(li[2]), Float32(li[3]), 0.0f0,
                    Float32(sv[1]), Float32(sv[2]), Float32(sv[3]), act ? mi_p : -mi_p)
            end
        end
        return nothing
    end
    grid = load_grid(gridarg)
    L = D * D
    S = (D * (D + 1)) ÷ 2
    (; h, h⁻¹, H, H⁻¹, H²) = SimKernel
    R = _cp_stencil_reach(grid, periodicity)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    use_clip = SphClip && periodicity === nothing && grid isa CellGrid
    s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
    s_clip = use_clip ? cell_size(grid, H) : zero(T)
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    need_w = fs_thresh > zero(T)
    n_img = _cp_periodic_shift_count(periodicity)
    @inbounds begin
        if pos4 === nothing
            xi = Position[i]
            mi = _cp_mass(pmass, i, m₀)
        end
        vi, inv_ρi, _, ρi = _cp_load_state(vel_rho, Velocity, Density, InvDensity, nothing, i, c₀, ρ₀, ρ₀⁻¹, p_bg, !is_skin_i, Val(true))
        Vi = mi * inv_ρi
        Bi = zero(SVector{S, T})
        J_sym = zero(SVector{S, T})
        grho_diff = density_gradient_out === nothing ? nothing : zero(SVector{D, T})
        w_sum = need_w ? (Vi * Wᵢⱼ(SimKernel, zero(T))) : zero(T)
        min_d2_fs = H²
        WallStart = (Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
        if !is_skin_i || density_gradient_out !== nothing || row_masks !== nothing
            row_stride = Int32(2) * R + Int32(1)
            for img in Int32(1):n_img
                active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
                active_img || continue
                xq = xi + shift
                c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
                relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
                rel_ok = use_clip ? _rel_finite(relᵢ) : false
                for dz in dz_lo:dz_hi
                    dz_base = (dz - dz_lo) * row_stride
                    δ_dz = δ_ov; r_z² = zero(T); ok_dz = rel_ok
                    if use_clip && D == 3
                        δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                        r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                        if ok_dz && r_z² > H²
                            if row_masks !== nothing
                                for dy_z in -R:R
                                    row_masks[i, dz_base + (dy_z + R) + Int32(1)] = (Int32(0), UInt32(0))
                                end
                            end
                            continue
                        end
                    end
                    zoff = dz * ny
                    for dy in -R:R
                        row_idx = dz_base + (dy + R) + Int32(1)
                        rowoff = (dy + zoff) * nx
                        if use_clip
                            dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                            if dx_lo > dx_hi
                                row_masks !== nothing && (row_masks[i, row_idx] = (Int32(0), UInt32(0)))
                                continue
                            end
                            jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                        else
                            jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                        end
                        rm_lo = Int32(0); rm_bits = UInt32(0); rm_ovf = false
                        j = jlo
                        while j <= jhi
                            if j != i && (Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                                if pos4 !== nothing
                                    xj_p4, wj_p4 = _cp_load_pos4(pos4, j)
                                    xij = SVector{D, T}(xq - SVector{D, TP}(xj_p4))
                                else
                                    xij = SVector{D, T}(xq - Position[j])
                                    wj_p4 = 0.0f0
                                end
                                r2 = dot(xij, xij)
                                if r2 <= H² && r2 > zero(T)
                                    is_fluid_j = Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                                    if row_masks !== nothing && is_fluid_j && !rm_ovf
                                        if rm_lo == Int32(0)
                                            rm_lo = j
                                            rm_bits = UInt32(1)
                                        else
                                            rm_off = j - rm_lo
                                            if rm_off < Int32(32)
                                                rm_bits |= UInt32(1) << rm_off
                                            else
                                                rm_ovf = true
                                            end
                                        end
                                    end
                                    if is_skin_i && density_gradient_out === nothing
                                        j += Int32(1)
                                        continue
                                    end
                                    if !is_skin_i && is_fluid_j && fs_skin_in !== nothing &&
                                       (pos4 !== nothing ? (wj_p4 < 0.0f0) : (fs_skin_in[j] != UInt8(0)))
                                        min_d2_fs = min(min_d2_fs, r2)
                                    end
                                    inv_d = _cp_inv_d(r2, Val(FastMath))
                                    d = r2 * inv_d
                                    q = d * h⁻¹
                                    vj, inv_ρj, _, ρj = _cp_load_state(vel_rho, Velocity, Density, InvDensity, nothing, j, c₀, ρ₀, ρ₀⁻¹, p_bg, !is_skin_i, Val(density_gradient_out !== nothing))
                                    mj = is_fluid_j ? (pos4 !== nothing ? (pmass === nothing ? m₀ : abs(T(wj_p4))) : _cp_mass(pmass, j, m₀)) : m₀
                                    Vj = mj * inv_ρj
                                    if need_w && !is_skin_i && has_radial_gradient(SimKernel)
                                        wj, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                        Vj_rf = Vj * rf
                                        vg = Vj_rf * xij
                                        w_sum += Vj * wj
                                        Bi += _cp_sym_outer(-Vj_rf, xij)
                                    elseif has_radial_gradient(SimKernel)
                                        rf = radial_gradient_factor(SimKernel, q, d)
                                        Vj_rf = Vj * rf
                                        vg = Vj_rf * xij
                                        Bi += _cp_sym_outer(-Vj_rf, xij)
                                    else
                                        g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                        vg = Vj * g
                                        (need_w && !is_skin_i) && (w_sum += Vj * Wᵢⱼ(SimKernel, q))
                                        Bi = _cp_sym_b_accum(Bi, xij, g, Vj)
                                    end
                                    if !is_skin_i
                                        J_sym = _cp_sym_j_accum(J_sym, vj - vi, vg)
                                    end
                                    if density_gradient_out !== nothing
                                        grho_diff += (ρj - ρi) * vg
                                    end
                                end
                            end
                            j += Int32(1)
                        end
                        if row_masks !== nothing
                            row_masks[i, row_idx] = rm_ovf ? (-jlo, UInt32(jhi)) : (rm_lo, rm_bits)
                        end
                    end
                end
            end
            if density_gradient_out !== nothing
                density_gradient_out[i] = _sym_solve_renorm(Bi, grho_diff)
            end
        end
        if WallStart !== nothing && (!is_skin_i || fluid_wall_normals_out !== nothing)
            need_ww = (need_w && !is_skin_i) || (fluid_wall_normals_out !== nothing)
            fwn = fluid_wall_normals_out === nothing ? nothing : zero(SVector{D, T})
            if WallRowMask !== nothing && periodicity === nothing
                c = _cp_stencil_cell(CellID, i, Int32(1), grid, xi, inv_s)
                wmask = WallRowMask[c]
                if wmask != zero(wmask)
                    relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xi, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
                    rel_ok = use_clip ? _rel_finite(relᵢ) : false
                    while wmask != zero(wmask)
                        bit = Int32(trailing_zeros(wmask))
                        wmask &= wmask - one(wmask)
                        row = wall_mask_row(grid, bit)
                        wlo, whi = if use_clip
                            δ_row = (D == 3 && cell_overflow !== nothing) ? load_slab_overflow(cell_overflow, lzᵢ + row.dz, T, Val(false)) : δ_ov
                            r_z², ok_dz = D == 3 ? sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_row, row.dz) : (zero(T), rel_ok)
                            (ok_dz && r_z² > H²) && continue
                            dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_row, row.dy, r_z², ok_dz)
                            dx_lo > dx_hi && continue
                            clipped_row_range(WallStart, c + row.off, dx_lo, dx_hi)
                        else
                            row_range(grid, WallStart, c, row.off)
                        end
                        widx = wlo
                        while widx <= whi
                            xij = SVector{D, T}(xi - Position[widx])
                            r2 = dot(xij, xij)
                            if r2 <= H² && r2 > zero(T)
                                inv_d = _cp_inv_d(r2, Val(FastMath))
                                d = r2 * inv_d
                                q = d * h⁻¹
                                if is_skin_i
                                    fwn += Wᵢⱼ(SimKernel, q) * xij
                                else
                                    vw, inv_ρw, _ = _cp_load_state(vel_rho, Velocity, Density, InvDensity, nothing, widx, c₀, ρ₀, ρ₀⁻¹, p_bg, true)
                                    Vw = m₀ * inv_ρw
                                    if need_ww && has_radial_gradient(SimKernel)
                                        ww, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                        Vw_rf = Vw * rf
                                        vg = Vw_rf * xij
                                        need_w && (w_sum += Vw * ww)
                                        fluid_wall_normals_out !== nothing && (fwn += ww * xij)
                                        Bi += _cp_sym_outer(-Vw_rf, xij)
                                    elseif has_radial_gradient(SimKernel)
                                        rf = radial_gradient_factor(SimKernel, q, d)
                                        Vw_rf = Vw * rf
                                        vg = Vw_rf * xij
                                        Bi += _cp_sym_outer(-Vw_rf, xij)
                                    else
                                        g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                        vg = Vw * g
                                        if need_ww
                                            ww = Wᵢⱼ(SimKernel, q)
                                            need_w && (w_sum += Vw * ww)
                                            fluid_wall_normals_out !== nothing && (fwn += ww * xij)
                                        end
                                        Bi = _cp_sym_b_accum(Bi, xij, g, Vw)
                                    end
                                    J_sym = _cp_sym_j_accum(J_sym, vw - vi, vg)
                                end
                            end
                            widx += Int32(1)
                        end
                    end
                    if fluid_wall_normals_out !== nothing
                        fwn2 = dot(fwn, fwn)
                        fluid_wall_normals_out[i] = fwn2 > zero(T) ? fwn * CUDA.rsqrt(fwn2) : zero(fwn)
                    end
                end
            else
                for img in Int32(1):n_img
                    active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
                    active_img || continue
                    xq = xi + shift
                    c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
                    relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
                    rel_ok = use_clip ? _rel_finite(relᵢ) : false
                    for dz in dz_lo:dz_hi
                        δ_dz = δ_ov; r_z² = zero(T); ok_dz = rel_ok
                        if use_clip && D == 3
                            δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                            r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                            ok_dz && r_z² > H² && continue
                        end
                        zoff = dz * ny
                        for dy in -R:R
                            rowoff = (dy + zoff) * nx
                            wlo, whi = if use_clip
                                dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                                dx_lo > dx_hi && continue
                                clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi)
                            else
                                _cp_row_range(periodicity, grid, WallStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                            end
                            widx = wlo
                            while widx <= whi
                                xij = SVector{D, T}(xq - Position[widx])
                                r2 = dot(xij, xij)
                                if r2 <= H² && r2 > zero(T)
                                    inv_d = _cp_inv_d(r2, Val(FastMath))
                                    d = r2 * inv_d
                                    q = d * h⁻¹
                                    if is_skin_i
                                        fwn += Wᵢⱼ(SimKernel, q) * xij
                                    else
                                        vw, inv_ρw, _ = _cp_load_state(vel_rho, Velocity, Density, InvDensity, nothing, widx, c₀, ρ₀, ρ₀⁻¹, p_bg, true)
                                        Vw = m₀ * inv_ρw
                                        if need_ww && has_radial_gradient(SimKernel)
                                            ww, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                            Vw_rf = Vw * rf
                                            vg = Vw_rf * xij
                                            need_w && (w_sum += Vw * ww)
                                            fluid_wall_normals_out !== nothing && (fwn += ww * xij)
                                            Bi += _cp_sym_outer(-Vw_rf, xij)
                                        elseif has_radial_gradient(SimKernel)
                                            rf = radial_gradient_factor(SimKernel, q, d)
                                            Vw_rf = Vw * rf
                                            vg = Vw_rf * xij
                                            Bi += _cp_sym_outer(-Vw_rf, xij)
                                        else
                                            g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                            vg = Vw * g
                                            if need_ww
                                                ww = Wᵢⱼ(SimKernel, q)
                                                need_w && (w_sum += Vw * ww)
                                                fluid_wall_normals_out !== nothing && (fwn += ww * xij)
                                            end
                                            Bi = _cp_sym_b_accum(Bi, xij, g, Vw)
                                        end
                                        J_sym = _cp_sym_j_accum(J_sym, vw - vi, vg)
                                    end
                                end
                                widx += Int32(1)
                            end
                        end
                    end
                end
                if fluid_wall_normals_out !== nothing
                    fwn2 = dot(fwn, fwn)
                    fluid_wall_normals_out[i] = fwn2 > zero(T) ? fwn * CUDA.rsqrt(fwn2) : zero(fwn)
                end
            end
        end
        pb_val = if is_skin_i
            zero(T)
        else
            s_fs = fs_skin_in === nothing ? one(T) : _cp_fs_ramp(min_d2_fs, H, H²)
            si = zero(T)
            if s_fs > zero(T)
                if fs_thresh <= zero(T)
                    si = s_fs
                elseif w_sum > fs_thresh
                    t = clamp((w_sum - fs_thresh) / T(0.10), zero(T), one(T))
                    si = s_fs * t * t * (T(3) - T(2) * t)
                end
            end
            okB, Binv = si > zero(T) ? _safe_B_inv(_cp_sym_to_mat(Bi)) : (false, zero(SMatrix{D, D, T, L}))
            okB ? (-(si * bulk_visc * ρi * c₀ * h) * _cp_sym_trace_prod(Binv, J_sym)) : zero(T)
        end
        p_bulk_out[i] = pb_val
        if pack3d_out !== nothing
            act = AllActive || (active_in[i] != UInt8(0))
            li = act ? lam_in[i] : zero(SVector{3, Float32})
            sv = shift_vel_in === nothing ? zero(SVector{3, Float32}) : shift_vel_in[i]
            mi_p = Float32(mi)
            pack3d_out[i] = SVector{8, Float32}(
                Float32(li[1]), Float32(li[2]), Float32(li[3]), Float32(pb_val),
                Float32(sv[1]), Float32(sv[2]), Float32(sv[3]), act ? mi_p : -mi_p)
        end
    end
    return nothing
end

function launch_conservative_pressure_delta!(state::ConservativePressureState{D, T}, Acceleration,
                                             Position, Density, ParticleType, CellStart, WallCellStart,
                                             grid, SimKernel, SimConstants, n_fluid;
                                             free_surface_mask = nothing,
                                             boundary_data = nothing,
                                             dρdtI = nothing, Velocity = nothing,
                                             Pressure = nothing,
                                             InvDensity = nothing,
                                             CellID = nothing,
                                             WallRowMask = nothing,
                                             vel_rho = nothing,
                                             cell_overflow = nothing,
                                             spherical_row_clip::Val = Val(false),
                                             is_predictor::Bool = false,
                                             GroupMarker = nothing, floating = nothing,
                                             nu0::Real = zero(T),
                                             step = nothing,
                                             periodicity = nothing,
                                             pmass = nothing,
                                             constrain_volume::Bool = false) where {D, T}
    (; cfg, ws) = state
    consistent_wall = Val(cfg.salih_consistent_operators && hasproperty(boundary_data, :wall_normals))
    nu0_t = T(nu0)
    use_visc = cfg.conservative_viscosity > zero(T) && nu0_t > zero(T) && Velocity !== nothing && !isempty(ws.tau)
    use_vfilt = cfg.velocity_filter > zero(T) && Velocity !== nothing && !isempty(ws.vel_grad)
    use_bulk_cfg = cfg.bulk_viscosity > zero(T) && Velocity !== nothing && !isempty(ws.p_bulk)
    cfg.iterations == 0 && !use_bulk_cfg && cfg.regularization <= zero(T) && cfg.regularization_damping <= zero(T) &&
        cfg.shifting_pressure <= zero(T) && cfg.shifting_pressure_coeff <= zero(T) &&
        cfg.shifting_flow_coeff <= zero(T) && cfg.volume_conservation <= zero(T) && !use_visc && !use_vfilt && return nothing
    partitioned = WallCellStart !== nothing && n_fluid !== nothing
    n_active = Int32(partitioned ? n_fluid : length(Position))
    n_active <= Int32(0) && return nothing
    part_val = Val(partitioned)
    m₀ = T(SimConstants.m₀)
    c₀ = T(SimConstants.c₀)
    ρ₀ = T(SimConstants.ρ₀)
    ρ₀⁻¹ = inv(ρ₀)
    p_bg = T(SimConstants.BackgroundPressure)
    apply_rho = cfg.apply_to_density && dρdtI !== nothing && Velocity !== nothing && !isempty(ws.mu)
    use_bulk = cfg.bulk_viscosity > zero(T) && Velocity !== nothing && !isempty(ws.p_bulk)

    # Determine effective iteration count (predictor_iterations & CUDA-graph-safe solve_every).
    eff_iters = if is_predictor && cfg.predictor_iterations >= 0
        cfg.predictor_iterations
    elseif step === nothing && cfg.solve_every > 1
        call_idx = ws.call_counter
        ws.call_counter = call_idx + 1
        (call_idx % cfg.solve_every) == 0 ? cfg.iterations : 0
    else
        cfg.iterations
    end

    ew_val = _cp_ew_val(cfg.edge_weight)
    p_shift = cfg.shifting_pressure + cfg.shifting_pressure_coeff * ρ₀ * (c₀ * c₀)
    use_advect_shift = _cp_uses_advect_shift(cfg) && !isempty(ws.shift_vel) && Velocity !== nothing
    use_vmas = use_advect_shift && cfg.shifting_mode === :conservative_ale && !isempty(ws.pmass)
    if use_vmas && !ws.pmass_ready
        fill!(ws.pmass, m₀)
        fill!(ws.pmass_half, m₀)
        ws.pmass_ready = true
    end
    eff_pmass = use_vmas ? (pmass !== nothing ? pmass : ws.pmass) : nothing
    alpha_tv = use_advect_shift ? (T(2) * p_shift * ρ₀⁻¹ / (c₀ * c₀)) : zero(T)
    shift_val = _cp_shift_val(p_shift, cfg.shifting_mode)
    use_pot = p_shift > zero(T) && cfg.shifting_mode === :kernel_potential
    p_shift_lim = (p_shift > zero(T) && !use_pot && !use_advect_shift) ? p_shift : zero(T)
    p_shift_pot = use_pot ? p_shift : zero(T)
    use_self_fs = free_surface_mask === nothing && cfg.free_surface_threshold > zero(T) && !isempty(ws.fs_skin)
    eff_fs_mask = use_self_fs ? ws.fs_skin : free_surface_mask
    r_g_inv = inv(min(SimKernel.H, T(2.85) * T(SimConstants.dx)))
    r_hp_inv = inv(min(SimKernel.h, T(1.8) * T(SimConstants.dx)))
    blocks = cld(Int(n_active), _CP_THREADS)
    vec_blocks = cld(Int(n_active), _CP_VEC_THREADS)
    fm = (T === Float32)
    fm_val = Val(fm)
    use_fused = (ws.fused_ready || ws.prefer_fused) && step !== nothing && eff_iters > 0 && !apply_rho &&
                !cfg.coarse_grid && !cfg.mixed_precision && !use_visc
    solve_step = (step !== nothing && cfg.solve_every > 1) ? _SolveStep(step, Int32(cfg.solve_every)) : step
    shift_vel_fused = false
    use_pos4 = (D == 3 && T === Float32 && partitioned && eltype(eltype(Position)) === Float32 && !isempty(ws.pos4))
    pos4_packed = false
    if use_fused
        if use_pos4
            @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=fm _cp_pack_pos4_kernel!(
                ws.pos4, Position, eff_pmass, eff_fs_mask, Float32(m₀), n_active, step)
            pos4_packed = true
        end
        eff_tol = _cp_solver_tolerance(cfg)
        tol_sq = eff_tol * eff_tol
        use_tol = Val(tol_sq > 0.0)
        has_directions = Val(_cp_wall_directions(boundary_data, consistent_wall) !== nothing)
        gp_d = periodicity === nothing ? _cp_cellgrid_params(grid) : nothing
        use_rm_d = gp_d !== nothing && eff_iters >= 2 && (gp_d[1] == 2 || gp_d[3] >= 2)
        rm_arg_d = if use_rm_d
            nrows_d = gp_d[1] == 2 ? (2 * gp_d[2] + 1) : (2 * gp_d[2] + 1)^2
            _cp_ensure_row_masks!(ws, Int(n_active), nrows_d)
        else
            nothing
        end
        @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_fused_rhs_diag_kernel!(
            ws.lambda, ws.r, ws.p, ws.dmat,
            ws.vel_grad, ws.p_bulk,
            ws.active, ws.active_scratch, eff_fs_mask, ws.fs_skin_next, ws.scalars,
            Position, Density, InvDensity, Velocity, Pressure, ParticleType,
            CellStart, WallCellStart, WallRowMask, vel_rho, CellID, boundary_data, grid, cell_overflow, SimKernel,
            m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, cfg.free_surface_threshold, cfg.bulk_viscosity,
            p_shift, cfg.shifting_damping, r_g_inv,
            n_active, solve_step, periodicity,
            part_val, Val(use_bulk), Val(use_vfilt), Val(use_self_fs),
            has_directions, consistent_wall, spherical_row_clip, fm_val,
            use_tol, ew_val, shift_val,
            eff_pmass, use_advect_shift ? ws.shift_vel : nothing,
            alpha_tv, cfg.shifting_flow_coeff, T(SimConstants.dx), Val(use_advect_shift),
            nothing, Val(true), nothing, pos4_packed ? ws.pos4 : nothing, rm_arg_d)
        shift_vel_fused = use_advect_shift
        used_coop_d = false
        if D == 2 && eff_iters >= 2
            coop_ok_d, dev_sms_d = _cp_device_coop_caps()
            if coop_ok_d
                pos4_arg_d = pos4_packed ? ws.pos4 : nothing
                k_coop_d = @cuda launch=false fastmath=fm _cp_coop_pcg_kernel!(
                    ws.lambda, ws.r, ws.p, ws.Ap, ws.dmat, ws.active, ws.scalars,
                    Position, Density, InvDensity, ParticleType,
                    CellStart, CellID, grid, cell_overflow, SimKernel,
                    m₀, n_active, Int32(eff_iters), tol_sq, solve_step, periodicity,
                    part_val, spherical_row_clip, fm_val, use_tol, ew_val,
                    eff_pmass, pos4_arg_d, rm_arg_d,
                    nothing, nothing, nothing, nothing, Float32(m₀), Val(false))
                max_cb_d = _cp_coop_max_blocks(k_coop_d.fun, _CP_THREADS, dev_sms_d)
                if max_cb_d >= 1
                    cb_d = max(1, min(max_cb_d, blocks))
                    k_coop_d(ws.lambda, ws.r, ws.p, ws.Ap, ws.dmat, ws.active, ws.scalars,
                        Position, Density, InvDensity, ParticleType,
                        CellStart, CellID, grid, cell_overflow, SimKernel,
                        m₀, n_active, Int32(eff_iters), tol_sq, solve_step, periodicity,
                        part_val, spherical_row_clip, fm_val, use_tol, ew_val,
                        eff_pmass, pos4_arg_d, rm_arg_d,
                        nothing, nothing, nothing, nothing, Float32(m₀), Val(false);
                        threads = _CP_THREADS, blocks = cb_d, cooperative = true)
                    used_coop_d = true
                end
            end
        end
        if !used_coop_d
            for k in 1:eff_iters
                cur = Int32((k - 1) & 1)
                nxt = Int32(k & 1)
                @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_spmv_kernel!(
                    ws.Ap, ws.p, ws.dmat, ws.Ap_mu, ws.p_mu, ws.d_mu,
                    ws.active, ws.scalars,
                    Position, nothing, Density, InvDensity, ParticleType, CellStart, CellID, grid, cell_overflow, SimKernel,
                    m₀, n_active, cur, nxt, tol_sq, solve_step, periodicity, part_val, Val(true), Val(false), spherical_row_clip, fm_val, use_tol, ew_val, eff_pmass, Val(true), Val(k < eff_iters), pos4_packed ? ws.pos4 : nothing, rm_arg_d)
                @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=fm _cp_update_kernel!(
                    ws.lambda, ws.r, ws.p, ws.Ap, ws.dmat,
                    ws.mu, ws.r_mu, ws.p_mu, ws.Ap_mu, ws.d_mu,
                    ws.active, ws.scalars, n_active, cur, nxt, tol_sq, solve_step, Val(T), Val(false), use_tol, Val(k == eff_iters), Density, eff_pmass, Val(true))
                if k < eff_iters
                    @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=fm _cp_p_update_kernel!(
                        ws.p, ws.Ap, ws.p_mu, ws.Ap_mu, ws.active,
                        ws.scalars, n_active, cur, nxt, tol_sq, solve_step, Val(T), Val(false), use_tol, Density, InvDensity, eff_pmass, Val(true))
                end
            end
        end
        lam = ws.lambda
    elseif eff_iters > 0
        eff_tol = _cp_solver_tolerance(cfg)
        tol_sq = eff_tol * eff_tol
        eff_mu = cfg.mu_iterations < 0 ? (T === Float32 ? min(2, eff_iters) : eff_iters) : cfg.mu_iterations
        if use_self_fs
            _cp_launch_detect_fs_skin!(ws.fs_skin, Position, Density, InvDensity, ParticleType,
                CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
                m₀, cfg.free_surface_threshold, n_active, solve_step, periodicity,
                part_val, spherical_row_clip; fastmath = fm)
        end
        lam = _run_force_pcg!(ws, Position, Density, InvDensity, Velocity, Pressure, ParticleType, CellStart, WallCellStart, boundary_data,
                              grid, cell_overflow, SimKernel,
                              m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, cfg.free_surface_threshold, cfg.bulk_viscosity, p_shift, cfg.shifting_damping,
                              eff_iters, eff_mu, tol_sq, n_active, eff_fs_mask, solve_step,
                              part_val, Val(true), Val(apply_rho), Val(use_bulk), Val(true), Val(true),
                              spherical_row_clip, ew_val, shift_val; fastmath = fm, coarse_grid = cfg.coarse_grid,
                              mixed_precision = cfg.mixed_precision, consistent_wall, periodicity, CellID, pmass = eff_pmass)
    else
        # Reuse cached λ / μ with fresh geometry, pressure, and exact symmetric limiter (1 pass!).
        if use_self_fs && cfg.iterations == 0 && (use_bulk || use_visc || use_vfilt || use_advect_shift)
            _cp_launch_detect_fs_skin!(ws.fs_skin, Position, Density, InvDensity, ParticleType,
                CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
                m₀, cfg.free_surface_threshold, n_active, step, periodicity,
                part_val, spherical_row_clip; fastmath = fm)
        end
        lam = ws.lambda
    end
    if use_bulk && (eff_iters == 0 || (step !== nothing && cfg.solve_every > 1))
        bulk_step = eff_iters == 0 ? step : _SkipSolveStep(step, Int32(cfg.solve_every))
        if use_pos4 && !pos4_packed
            @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=fm _cp_pack_pos4_kernel!(
                ws.pos4, Position, eff_pmass, eff_fs_mask, Float32(m₀), n_active, bulk_step)
            pos4_packed = true
        end
        _cp_launch_bulk_pressure!(ws.p_bulk, eff_fs_mask,
            Position, Density, InvDensity, Velocity, ParticleType,
            CellStart, WallCellStart, WallRowMask, vel_rho, CellID, grid, cell_overflow, SimKernel,
            m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, cfg.free_surface_threshold, cfg.bulk_viscosity,
            n_active, bulk_step, periodicity, part_val, spherical_row_clip, eff_pmass,
            pos4_packed ? ws.pos4 : nothing; fastmath = fm)
    end
    if !use_fused && (use_visc || (use_vfilt && !(is_predictor && cfg.predictor_iterations == 0)))
        # Compute variational adjoint stress tensor tau_k (fluid+wall) and/or compact 1st-order velocity
        # gradient G_c (for 4th-order high-pass velocity filter) in a single pass per stage.
        # Like λ/μ, predictor half-steps that reuse the corrector solve also reuse G_c.
        n_v = use_visc ? Int32(length(Position)) : n_active
        _cp_launch_visc_tau!(ws.tau, ws.vel_grad, eff_fs_mask, Position, Density, InvDensity, Velocity, ParticleType,
            CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
            m₀, nu0_t, cfg.free_surface_threshold, r_g_inv, n_v, step, periodicity, part_val, spherical_row_clip,
            consistent_wall, Val(use_visc), Val(use_vfilt), eff_pmass; fastmath = fm)
    end
    use_reg = cfg.regularization > zero(T) || cfg.regularization_damping > zero(T)
    r0 = cfg.regularization_radius * T(SimConstants.dx)
    r0_sq = use_reg ? (r0 * r0) : zero(T)
    r0_inv = use_reg ? inv(r0) : zero(T)
    k_el = use_reg ? (m₀ * cfg.regularization * (c₀ * c₀) * r0_inv) : zero(T)
    k_damp = use_reg ? (m₀ * cfg.regularization_damping * c₀ * r0_inv) : zero(T)
    alpha_v = use_visc ? cfg.conservative_viscosity : zero(T)
    nu_hp = use_vfilt ? (cfg.velocity_filter * c₀ * SimKernel.h) : zero(T)
    p_bulk = use_bulk ? ws.p_bulk : nothing
    _cp_launch_solver_apply_delta!(Acceleration, dρdtI, lam, ws.mu, ws.tau, ws.vel_grad, ws.active,
        Position, Density, InvDensity, Velocity, Pressure, ParticleType,
        CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel, m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, cfg.max_correction_ratio,
        p_shift_lim, p_shift_pot,
        r0_sq, r0_inv, k_el, k_damp, alpha_v, nu0_t, nu_hp, r_hp_inv,
        n_active, step, periodicity, part_val, Val(apply_rho), spherical_row_clip, Val(use_reg), ew_val, Val(use_pot), Val(use_visc), consistent_wall, Val(use_vfilt), eff_pmass, p_bulk; fastmath = fm)
    if use_advect_shift
        if !shift_vel_fused && !(is_predictor && cfg.predictor_iterations == 0 && ws.fused_ready && cfg.iterations > 0)
            _cp_launch_compute_shift_vel!(ws.shift_vel, eff_fs_mask, eff_pmass === nothing ? ws.pmass : eff_pmass,
                Position, Density, InvDensity, ParticleType,
                CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
                m₀, c₀, ρ₀, ρ₀⁻¹, T(SimConstants.dx), alpha_tv,
                n_active, step, periodicity, part_val, spherical_row_clip, consistent_wall, Val(use_vmas),
                Velocity, cfg.shifting_flow_coeff; fastmath = fm)
        end
        _cp_launch_apply_tv_ale!(Acceleration, dρdtI, ws.dm_dt, ws.shift_vel, eff_pmass === nothing ? ws.pmass : eff_pmass,
            Position, Density, InvDensity, Velocity, ParticleType,
            CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
            m₀, n_active, step, periodicity, part_val, spherical_row_clip, Val(use_vmas); fastmath = fm)
    end
    if dρdtI !== nothing
        volume_rate = !constrain_volume ? nothing :
            launch_closed_volume_rate!(state, Density, InvDensity, ParticleType, SimKernel, SimConstants,
                n_active, part_val, eff_pmass, step)
        volume_rate === nothing || @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_apply_volume_rate_kernel!(
            dρdtI, volume_rate, ParticleType, n_active, step, part_val)
    end
    if floating !== nothing && floating.active && GroupMarker !== nothing
        n_fl = Int32(length(floating.indices))
        if n_fl > Int32(0)
            _cp_launch_floating_reaction!(Acceleration, lam, ws.tau, ws.active, Position, Density, InvDensity, Velocity, Pressure, ParticleType,
                GroupMarker, floating.indices, floating.interaction_mass,
                CellStart, CellID, boundary_data, grid, cell_overflow, SimKernel, m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, cfg.max_correction_ratio,
                p_shift_lim, p_shift_pot,
                r0_sq, r0_inv, k_el, k_damp, alpha_v, nu0_t,
                n_fl, step, periodicity, part_val, spherical_row_clip, Val(use_reg), ew_val, Val(use_pot), Val(use_visc), consistent_wall, eff_pmass, p_bulk; fastmath = fm)
        end
    end
    if use_fused
        @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_commit_fused_state_kernel!(
            ws.active, ws.active_scratch, ws.lambda, ws.fs_skin, ws.fs_skin_next,
            n_active, solve_step, Val(use_self_fs))
    end
    return nothing
end

# Auto tolerance defaults to 0.0 (fixed sweeps) so warm-started pressurized flows never
# skip solves and enter a relaxation limit cycle against a static hydrostatic background.
_cp_solver_tolerance(cfg::ConservativePressure{T}) where {T} =
    cfg.tolerance < zero(cfg.tolerance) ? 0.0 : Float64(cfg.tolerance)

# Split pre-/post-interaction entry points for fusing CP pair acceleration directly into
# GPUKernels.partitioned_fluid_interaction_kernel! (eliminating both predictor and corrector
# apply_delta neighbor passes while preserving exact fresh-lambda evaluation and conservation).
# Whether the corrector's fused setup pass also yields the renormalized density gradient. All
# fluid particles must be processed there, which excludes free-surface masks.
provides_density_gradient(::Nothing, step; is_predictor::Bool = false) = false
function provides_density_gradient(state::ConservativePressureState, step; is_predictor::Bool = false)
    (; cfg, ws) = state
    step === nothing && return false
    (cfg.coarse_grid || cfg.mixed_precision) && return false
    has_fused = (ws.fused_ready || ws.prefer_fused) && cfg.iterations > 0
    has_bulk = cfg.bulk_viscosity > zero(cfg.bulk_viscosity) && !isempty(ws.p_bulk)
    if is_predictor
        return cfg.predictor_iterations > 0 ? has_fused : has_bulk
    end
    if cfg.iterations == 0
        return has_bulk
    elseif cfg.solve_every == 1
        return has_fused
    else
        return has_fused && has_bulk
    end
end

function launch_conservative_pressure_pre_interaction!(state::ConservativePressureState{D, T},
                                                       Position, Density, ParticleType, CellStart, WallCellStart,
                                                       grid, SimKernel, SimConstants, n_fluid;
                                                       boundary_data = nothing,
                                                       Velocity = nothing,
                                                       Pressure = nothing,
                                                       InvDensity = nothing,
                                                       CellID = nothing,
                                                       WallRowMask = nothing,
                                                       vel_rho = nothing,
                                                       cell_overflow = nothing,
                                                       spherical_row_clip::Val = Val(false),
                                                       is_predictor::Bool = false,
                                                       step = nothing,
                                                       periodicity = nothing,
                                                       pmass = nothing,
                                                       constrain_volume::Bool = false,
                                                       density_gradient = nothing,
                                                       fluid_wall_normals = nothing) where {D, T}
    (; cfg, ws) = state
    consistent_wall = Val(cfg.salih_consistent_operators && hasproperty(boundary_data, :wall_normals))
    use_vfilt = cfg.velocity_filter > zero(T) && Velocity !== nothing && !isempty(ws.vel_grad)
    use_bulk_cfg = cfg.bulk_viscosity > zero(T) && Velocity !== nothing && !isempty(ws.p_bulk)
    if cfg.iterations == 0 && !use_bulk_cfg && cfg.regularization <= zero(T) && cfg.regularization_damping <= zero(T) &&
            cfg.shifting_pressure <= zero(T) && cfg.shifting_pressure_coeff <= zero(T) &&
            cfg.shifting_flow_coeff <= zero(T) && cfg.volume_conservation <= zero(T) && !use_vfilt
        return nothing, nothing
    end
    n_active = Int32(n_fluid)
    n_active <= Int32(0) && return nothing, nothing
    part_val = Val(true)
    m₀ = T(SimConstants.m₀)
    c₀ = T(SimConstants.c₀)
    ρ₀ = T(SimConstants.ρ₀)
    ρ₀⁻¹ = inv(ρ₀)
    p_bg = T(SimConstants.BackgroundPressure)
    use_bulk = cfg.bulk_viscosity > zero(T) && Velocity !== nothing && !isempty(ws.p_bulk)
    eff_iters = if is_predictor && cfg.predictor_iterations >= 0
        cfg.predictor_iterations
    elseif step === nothing && cfg.solve_every > 1
        call_idx = ws.call_counter
        ws.call_counter = call_idx + 1
        (call_idx % cfg.solve_every) == 0 ? cfg.iterations : 0
    else
        cfg.iterations
    end
    ew_val = _cp_ew_val(cfg.edge_weight)
    p_shift = cfg.shifting_pressure + cfg.shifting_pressure_coeff * ρ₀ * (c₀ * c₀)
    use_advect_shift = _cp_uses_advect_shift(cfg) && !isempty(ws.shift_vel) && Velocity !== nothing
    use_vmas = use_advect_shift && cfg.shifting_mode === :conservative_ale && !isempty(ws.pmass)
    if use_vmas && !ws.pmass_ready
        fill!(ws.pmass, m₀)
        fill!(ws.pmass_half, m₀)
        ws.pmass_ready = true
    end
    eff_pmass = use_vmas ? (pmass !== nothing ? pmass : ws.pmass) : nothing
    alpha_tv = use_advect_shift ? (T(2) * p_shift * ρ₀⁻¹ / (c₀ * c₀)) : zero(T)
    shift_val = _cp_shift_val(p_shift, cfg.shifting_mode)
    use_pot = p_shift > zero(T) && cfg.shifting_mode === :kernel_potential
    p_shift_lim = (p_shift > zero(T) && !use_pot && !use_advect_shift) ? p_shift : zero(T)
    p_shift_pot = use_pot ? p_shift : zero(T)
    use_self_fs = cfg.free_surface_threshold > zero(T) && !isempty(ws.fs_skin)
    eff_fs_mask = use_self_fs ? ws.fs_skin : nothing
    r_g_inv = inv(min(SimKernel.H, T(2.85) * T(SimConstants.dx)))
    r_hp_inv = inv(min(SimKernel.h, T(1.8) * T(SimConstants.dx)))
    blocks = cld(Int(n_active), _CP_THREADS)
    vec_blocks = cld(Int(n_active), _CP_VEC_THREADS)
    fm = (T === Float32)
    fm_val = Val(fm)
    use_fused = (ws.fused_ready || ws.prefer_fused) && step !== nothing && eff_iters > 0 &&
                !cfg.coarse_grid && !cfg.mixed_precision
    solve_step = (step !== nothing && cfg.solve_every > 1) ? _SolveStep(step, Int32(cfg.solve_every)) : step
    shift_vel_fused = false
    all_active_val = Val(cfg.free_surface_threshold == zero(T) && eff_fs_mask === nothing)
    use_pack3d = (D == 3 && T === Float32 && !isempty(ws.pack3d))
    reuse_canon_pos4 = (D == 3 && T === Float32 && Position isa Pos4PosView{3, Float32} &&
                        eff_pmass === nothing && eff_fs_mask === nothing)
    use_pos4 = !reuse_canon_pos4 && (D == 3 && T === Float32 && eltype(eltype(Position)) === Float32 && !isempty(ws.pos4))
    pos4_buf = reuse_canon_pos4 ? Position.data : nothing
    pos4_packed = reuse_canon_pos4
    pack3d_fused_solve = false
    pack3d_fused_bulk = false
    rm_fused_built = nothing
    rm_bulk_built = nothing
    gp_pre = periodicity === nothing ? _cp_cellgrid_params(grid) : nothing
    rm_pre_nrows = gp_pre === nothing ? 0 : (gp_pre[1] == 2 ? (2 * gp_pre[2] + 1) : (2 * gp_pre[2] + 1)^2)
    rm_pre_ready_2d = gp_pre !== nothing && gp_pre[1] == 2 &&
                      size(ws.row_masks, 1) >= Int(n_active) && size(ws.row_masks, 2) == rm_pre_nrows
    if use_fused
        if use_pos4
            @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=fm _cp_pack_pos4_kernel!(
                ws.pos4, Position, eff_pmass, eff_fs_mask, Float32(m₀), n_active, step)
            pos4_buf = ws.pos4
            pos4_packed = true
        end
        eff_tol = _cp_solver_tolerance(cfg)
        tol_sq = eff_tol * eff_tol
        use_tol = Val(tol_sq > 0.0)
        has_directions = Val(_cp_wall_directions(boundary_data, consistent_wall) !== nothing)
        use_rm = gp_pre !== nothing && eff_iters >= 2 && (gp_pre[1] == 2 || gp_pre[3] >= 2)
        rm_arg = use_rm ? _cp_ensure_row_masks!(ws, Int(n_active), rm_pre_nrows) : nothing
        rm_fused_built = rm_arg
        @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_fused_rhs_diag_kernel!(
            ws.lambda, ws.r, ws.p, ws.dmat,
            ws.vel_grad, ws.p_bulk,
            ws.active, ws.active_scratch, eff_fs_mask, ws.fs_skin_next, ws.scalars,
            Position, Density, InvDensity, Velocity, Pressure, ParticleType,
            CellStart, WallCellStart, WallRowMask, vel_rho, CellID, boundary_data, grid, cell_overflow, SimKernel,
            m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, cfg.free_surface_threshold, cfg.bulk_viscosity,
            p_shift, cfg.shifting_damping, r_g_inv,
            n_active, solve_step, periodicity,
            part_val, Val(use_bulk), Val(use_vfilt), Val(use_self_fs),
            has_directions, consistent_wall, spherical_row_clip, fm_val,
            use_tol, ew_val, shift_val,
            eff_pmass, use_advect_shift ? ws.shift_vel : nothing,
            alpha_tv, cfg.shifting_flow_coeff, T(SimConstants.dx), Val(use_advect_shift),
            density_gradient, Val(true), fluid_wall_normals, pos4_buf, rm_arg)
        shift_vel_fused = use_advect_shift
        used_coop = false
        if D == 2 && eff_iters >= 2
            coop_ok, dev_sms = _cp_device_coop_caps()
            if coop_ok
                pack_ls_c = use_advect_shift && !isempty(ws.lam_shift)
                pack_p3_c = use_pack3d
                ls_arg = pack_ls_c ? ws.lam_shift : nothing
                sv_arg = (pack_ls_c || pack_p3_c) && use_advect_shift ? ws.shift_vel : nothing
                p3_arg = pack_p3_c ? ws.pack3d : nothing
                pb_arg = (pack_p3_c && use_bulk) ? ws.p_bulk : nothing
                k_coop = @cuda launch=false fastmath=fm _cp_coop_pcg_kernel!(
                    ws.lambda, ws.r, ws.p, ws.Ap, ws.dmat, ws.active, ws.scalars,
                    Position, Density, InvDensity, ParticleType,
                    CellStart, CellID, grid, cell_overflow, SimKernel,
                    m₀, n_active, Int32(eff_iters), tol_sq, solve_step, periodicity,
                    part_val, spherical_row_clip, fm_val, use_tol, ew_val,
                    eff_pmass, pos4_buf, rm_arg,
                    ls_arg, sv_arg, p3_arg, pb_arg, Float32(m₀), all_active_val)
                max_cblocks = _cp_coop_max_blocks(k_coop.fun, _CP_THREADS, dev_sms)
                if max_cblocks >= 1
                    cblocks = max(1, min(max_cblocks, blocks))
                    k_coop(ws.lambda, ws.r, ws.p, ws.Ap, ws.dmat, ws.active, ws.scalars,
                        Position, Density, InvDensity, ParticleType,
                        CellStart, CellID, grid, cell_overflow, SimKernel,
                        m₀, n_active, Int32(eff_iters), tol_sq, solve_step, periodicity,
                        part_val, spherical_row_clip, fm_val, use_tol, ew_val,
                        eff_pmass, pos4_buf, rm_arg,
                        ls_arg, sv_arg, p3_arg, pb_arg, Float32(m₀), all_active_val;
                        threads = _CP_THREADS, blocks = cblocks, cooperative = true)
                    pack_p3_c && (pack3d_fused_solve = true)
                    used_coop = true
                end
            end
        end
        if !used_coop
            for k in 1:eff_iters
                cur = Int32((k - 1) & 1)
                nxt = Int32(k & 1)
                @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_spmv_kernel!(
                    ws.Ap, ws.p, ws.dmat, ws.Ap_mu, ws.p_mu, ws.d_mu,
                    ws.active, ws.scalars,
                    Position, nothing, Density, InvDensity, ParticleType, CellStart, CellID, grid, cell_overflow, SimKernel,
                    m₀, n_active, cur, nxt, tol_sq, solve_step, periodicity, part_val, Val(true), Val(false), spherical_row_clip, fm_val, use_tol, ew_val, eff_pmass, Val(true), Val(k < eff_iters), pos4_buf, rm_arg)
                pack_ls = (k == eff_iters) && use_advect_shift && !isempty(ws.lam_shift)
                pack_p3 = (k == eff_iters) && use_pack3d
                pack_p3 && (pack3d_fused_solve = true)
                @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=fm _cp_update_kernel!(
                    ws.lambda, ws.r, ws.p, ws.Ap, ws.dmat,
                    ws.mu, ws.r_mu, ws.p_mu, ws.Ap_mu, ws.d_mu,
                    ws.active, ws.scalars, n_active, cur, nxt, tol_sq, solve_step, Val(T), Val(false), use_tol, Val(k == eff_iters), Density, eff_pmass, Val(true),
                    pack_ls ? ws.lam_shift : nothing, (pack_ls || pack_p3) && use_advect_shift ? ws.shift_vel : nothing,
                    pack_p3 ? ws.pack3d : nothing, (pack_p3 && use_bulk) ? ws.p_bulk : nothing, Float32(m₀), all_active_val)
                if k < eff_iters
                    @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=fm _cp_p_update_kernel!(
                        ws.p, ws.Ap, ws.p_mu, ws.Ap_mu, ws.active,
                        ws.scalars, n_active, cur, nxt, tol_sq, solve_step, Val(T), Val(false), use_tol, Density, InvDensity, eff_pmass, Val(true))
                end
            end
        end
    elseif eff_iters > 0
        eff_tol = _cp_solver_tolerance(cfg)
        tol_sq = eff_tol * eff_tol
        if use_self_fs
            @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_detect_fs_skin_kernel!(
                ws.fs_skin, Position, Density, InvDensity, ParticleType,
                CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
                m₀, cfg.free_surface_threshold, n_active, solve_step, periodicity,
                part_val, spherical_row_clip, fm_val)
        end
        _run_force_pcg!(ws, Position, Density, InvDensity, Velocity, Pressure, ParticleType, CellStart, WallCellStart, boundary_data,
                        grid, cell_overflow, SimKernel,
                        m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, cfg.free_surface_threshold, cfg.bulk_viscosity, p_shift, cfg.shifting_damping,
                        eff_iters, 0, tol_sq, n_active, eff_fs_mask, solve_step,
                        part_val, Val(true), Val(false), Val(use_bulk), Val(true), Val(true),
                        spherical_row_clip, ew_val, shift_val; fastmath = fm, coarse_grid = cfg.coarse_grid,
                        mixed_precision = cfg.mixed_precision, consistent_wall, periodicity, CellID, pmass = eff_pmass)
        if use_vfilt
            @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_visc_tau_kernel!(
                ws.tau, ws.vel_grad, eff_fs_mask, Position, Density, InvDensity, Velocity, ParticleType,
                CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
                m₀, zero(T), cfg.free_surface_threshold, r_g_inv, n_active, solve_step, periodicity, part_val, spherical_row_clip, fm_val,
                consistent_wall, Val(false), Val(true), eff_pmass)
        end
    elseif use_vfilt && cfg.iterations == 0 && !(is_predictor && cfg.predictor_iterations == 0)
        if use_self_fs
            @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_detect_fs_skin_kernel!(
                ws.fs_skin, Position, Density, InvDensity, ParticleType,
                CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
                m₀, cfg.free_surface_threshold, n_active, step, periodicity,
                part_val, spherical_row_clip, fm_val)
        end
        @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_visc_tau_kernel!(
            ws.tau, ws.vel_grad, eff_fs_mask, Position, Density, InvDensity, Velocity, ParticleType,
            CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
            m₀, zero(T), cfg.free_surface_threshold, r_g_inv, n_active, step, periodicity, part_val, spherical_row_clip, fm_val,
            consistent_wall, Val(false), Val(true), eff_pmass)
    end
    if use_advect_shift && !shift_vel_fused && !(is_predictor && cfg.predictor_iterations == 0 && ws.fused_ready && cfg.iterations > 0)
        if use_self_fs && cfg.iterations == 0 && !use_vfilt
            @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_detect_fs_skin_kernel!(
                ws.fs_skin, Position, Density, InvDensity, ParticleType,
                CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
                m₀, cfg.free_surface_threshold, n_active, step, periodicity,
                part_val, spherical_row_clip, fm_val)
        end
        @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_compute_shift_vel_kernel!(
            ws.shift_vel, eff_fs_mask, eff_pmass === nothing ? ws.pmass : eff_pmass,
            Position, Density, InvDensity, ParticleType,
            CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
            m₀, c₀, ρ₀, ρ₀⁻¹, T(SimConstants.dx), alpha_tv,
            n_active, step, periodicity, part_val, spherical_row_clip, fm_val, consistent_wall, Val(use_vmas),
            Velocity, cfg.shifting_flow_coeff)
    end
    if use_bulk && (eff_iters == 0 || (step !== nothing && cfg.solve_every > 1))
        if use_self_fs && cfg.iterations == 0 && !use_vfilt && !use_advect_shift
            @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_detect_fs_skin_kernel!(
                ws.fs_skin, Position, Density, InvDensity, ParticleType,
                CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
                m₀, cfg.free_surface_threshold, n_active, step, periodicity,
                part_val, spherical_row_clip, fm_val)
        end
        bulk_step = eff_iters == 0 ? step : _SkipSolveStep(step, Int32(cfg.solve_every))
        if use_pos4 && !pos4_packed
            @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=fm _cp_pack_pos4_kernel!(
                ws.pos4, Position, eff_pmass, eff_fs_mask, Float32(m₀), n_active, bulk_step)
            pos4_buf = ws.pos4
            pos4_packed = true
        end
        pack_p3_bulk = use_pack3d
        pack_p3_bulk && (pack3d_fused_bulk = true)
        rm_bulk_arg = rm_pre_ready_2d ? ws.row_masks : nothing
        rm_bulk_built = rm_bulk_arg
        @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_bulk_pressure_kernel!(
            ws.p_bulk, eff_fs_mask,
            Position, Density, InvDensity, Velocity, ParticleType,
            CellStart, WallCellStart, WallRowMask, vel_rho, CellID, grid, cell_overflow, SimKernel,
            m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, cfg.free_surface_threshold, cfg.bulk_viscosity,
            n_active, bulk_step, periodicity, part_val, spherical_row_clip, fm_val, eff_pmass,
            density_gradient, fluid_wall_normals,
            pack_p3_bulk ? ws.pack3d : nothing, pack_p3_bulk ? ws.lambda : nothing,
            (pack_p3_bulk && use_advect_shift) ? ws.shift_vel : nothing, pack_p3_bulk ? ws.active : nothing,
            all_active_val, pos4_buf, rm_bulk_arg)
    end
    use_reg = cfg.regularization > zero(T) || cfg.regularization_damping > zero(T)
    r0 = cfg.regularization_radius * T(SimConstants.dx)
    r0_sq = use_reg ? (r0 * r0) : zero(T)
    r0_inv = use_reg ? inv(r0) : zero(T)
    # Acceleration units (divided by m₀) for direct fusion into partitioned_fluid_interaction_kernel!
    k_el_a = use_reg ? (cfg.regularization * (c₀ * c₀) * r0_inv) : zero(T)
    k_damp_a = use_reg ? (cfg.regularization_damping * c₀ * r0_inv) : zero(T)
    nu_hp = use_vfilt ? (cfg.velocity_filter * c₀ * SimKernel.h) : zero(T)
    need_fallback_pack3d = use_pack3d && !((eff_iters == 0 && pack3d_fused_bulk) ||
        (eff_iters > 0 && pack3d_fused_solve && (step === nothing || cfg.solve_every <= 1 || pack3d_fused_bulk)))
    if need_fallback_pack3d
        @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=fm _cp_pack3d_kernel!(
            ws.pack3d, ws.lambda, use_bulk ? ws.p_bulk : nothing,
            use_advect_shift ? ws.shift_vel : nothing, eff_pmass, ws.active,
            Float32(m₀), n_active, step, all_active_val)
    end
    interact_rm = if D != 2
        nothing
    elseif eff_iters > 0 && use_fused && rm_fused_built !== nothing &&
           (step === nothing || cfg.solve_every <= 1 || rm_bulk_built !== nothing)
        rm_fused_built
    elseif eff_iters == 0 && rm_bulk_built !== nothing
        rm_bulk_built
    else
        nothing
    end
    cp_apply = (;
        lam = ws.lambda,
        active = ws.active,
        all_active = all_active_val,
        row_masks = interact_rm,
        lam_shift = (use_fused && use_advect_shift && !isempty(ws.lam_shift)) ? ws.lam_shift : nothing,
        pack3d = use_pack3d ? ws.pack3d : nothing,
        p_bulk = use_bulk ? ws.p_bulk : nothing,
        vel_grad = use_vfilt ? ws.vel_grad : nothing,
        beta = cfg.max_correction_ratio,
        beta_finite = Val(isfinite(cfg.max_correction_ratio)),
        two_p_shift_lim = p_shift_lim > zero(T) ? (T(2) * p_shift_lim) : nothing,
        two_p_shift_pot = use_pot ? (T(2) * p_shift_pot) : nothing,
        r0_sq = use_reg ? r0_sq : nothing,
        r0_inv = use_reg ? r0_inv : nothing,
        k_el = use_reg ? k_el_a : nothing,
        k_damp = (use_reg && k_damp_a > zero(T)) ? k_damp_a : nothing,
        vfilt_coeff = use_vfilt ? (T(4) * m₀ * nu_hp) : nothing,
        r_hp_inv = use_vfilt ? r_hp_inv : nothing,
        edge_weight = ew_val,
        use_reg = Val(use_reg),
        use_vfilt = Val(use_vfilt),
        shift_vel = use_advect_shift ? ws.shift_vel : nothing,
        pmass = eff_pmass,
        dm_dt = use_vmas ? ws.dm_dt : nothing,
        volume_rate = !constrain_volume ? nothing :
            launch_closed_volume_rate!(state, Density, InvDensity, ParticleType, SimKernel, SimConstants,
                n_active, part_val, eff_pmass, step),
        use_ale = Val(use_advect_shift ? (use_vmas ? :conservative_ale : :transport_velocity) : :none),
    )
    commit_info = (; use_fused, solve_step, n_active, use_self_fs, use_bulk,
        p_shift_lim, p_shift_pot, r0_sq, r0_inv, k_el = k_el_a * m₀, k_damp = k_damp_a * m₀,
        ew_val, use_reg, use_pot, consistent_wall, eff_pmass)
    return cp_apply, commit_info
end

function launch_conservative_pressure_post_interaction!(state::ConservativePressureState{D, T}, commit_info,
                                                        Acceleration, Position, Density, ParticleType, CellStart,
                                                        grid, SimKernel, SimConstants;
                                                        boundary_data = nothing, Velocity = nothing,
                                                        Pressure = nothing, InvDensity = nothing,
                                                        CellID = nothing, cell_overflow = nothing,
                                                        spherical_row_clip::Val = Val(false),
                                                        GroupMarker = nothing, floating = nothing,
                                                        step = nothing, periodicity = nothing) where {D, T}
    commit_info === nothing && return nothing
    (; cfg, ws) = state
    if floating !== nothing && floating.active && GroupMarker !== nothing
        n_fl = Int32(length(floating.indices))
        if n_fl > Int32(0)
            m₀ = T(SimConstants.m₀)
            c₀ = T(SimConstants.c₀)
            ρ₀ = T(SimConstants.ρ₀)
            ρ₀⁻¹ = inv(ρ₀)
            p_bg = T(SimConstants.BackgroundPressure)
            fl_blocks = cld(Int(n_fl), _CP_THREADS)
            fm = (T === Float32)
            @cuda threads=_CP_THREADS blocks=fl_blocks fastmath=fm _cp_solver_floating_reaction_kernel!(
                Acceleration, ws.lambda, ws.tau, ws.active, Position, Density, InvDensity, Velocity, Pressure, ParticleType,
                GroupMarker, floating.indices, floating.interaction_mass,
                CellStart, CellID, boundary_data, grid, cell_overflow, SimKernel, m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, cfg.max_correction_ratio,
                commit_info.p_shift_lim, commit_info.p_shift_pot,
                commit_info.r0_sq, commit_info.r0_inv, commit_info.k_el, commit_info.k_damp, zero(T), zero(T),
                n_fl, step, periodicity, Val(true), spherical_row_clip, Val(fm), Val(commit_info.use_reg),
                commit_info.ew_val, Val(commit_info.use_pot), Val(false), commit_info.consistent_wall, commit_info.eff_pmass,
                commit_info.use_bulk ? ws.p_bulk : nothing)
        end
    end
    if commit_info.use_fused
        vec_blocks = cld(Int(commit_info.n_active), _CP_VEC_THREADS)
        @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_commit_fused_state_kernel!(
            ws.active, ws.active_scratch, ws.lambda, ws.fs_skin, ws.fs_skin_next,
            commit_info.n_active, commit_info.solve_step, Val(commit_info.use_self_fs))
    end
    return nothing
end

