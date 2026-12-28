# Included in GPUPPE.jl

# -----------------------------------------------------------------------------
# 3. PPE RHS, Free-Surface Detection, Outlet Dirichlet & Density-Invariant Kernel
# -----------------------------------------------------------------------------

function ppe_rhs_kernel!(
    b::CuDeviceVector{T},
    diag::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    Density::CuDeviceVector{T},
    Position::CuDeviceVector{SVector{D, TP}},
    Velocity::CuDeviceVector{SVector{D, T}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    WallCellStart,
    WallRowMask,
    CellID,
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    m0::T,
    rho0::T,
    dt::T,
    inv_dt::T,
    g_scalar::T,
    grav::SVector{D, T},
    detect_fs::Bool,
    precomputed_fs::Bool,
    fs_thresh::T,
    density_inv::Bool,
    alpha_rho::T,
    update_density::Bool,
    open_cfg,
    per,
    stats_scalars,
    stats_flags,
    ::Val{SphClip} = Val(false),
    ::Val{Renorm} = Val(false),
    renorm_min_eig::T = T(0.25),
    incremental::Bool = false,
    ::Val{GeoFS} = Val(false),
    lambda_min = nothing,
    fs_normal = nothing,
    lambda_low::T = zero(T),
    lambda_high::T = zero(T),
    wall_stamp = nothing,
    stamp_val::Int32 = Int32(0),
    dt_device = nothing,
    step_f64 = nothing,
    step_i32 = nothing,
    mirror_wall_velocity::Bool = false,
    row_masks = nothing,
    initial_apply = nothing,
) where {D, T, TP, SphClip, Renorm, GeoFS}
    i = _thread_id()
    Partitioned = WallCellStart !== nothing
    n_lim = _target_fluid_count(n_fluid_dev, length(Position) % Int32)
    b_contrib = zero(T)
    ndir_contrib = Int32(0)
    nfl_contrib = Int32(0)
    nfs_contrib = Int32(0)
    dt_step = dt
    inv_dt_step = inv_dt
    if dt_device !== nothing
        @inbounds dt_step = T(dt_device[1])
        inv_dt_step = inv(dt_step)
    elseif step_f64 !== nothing
        @inbounds dt_step = T(step_f64[2])
        inv_dt_step = inv(dt_step)
    end
    sv = step_i32 === nothing ? stamp_val : (@inbounds step_i32[1])

    if i <= n_lim
        @inbounds begin
            pti = Partitioned ? Int32(Fluid) : Int32(ParticleType[i])
            grpi = _group_at(GroupMarker, i)
            if !_is_interior_fluid(open_cfg, pti, grpi)
                b[i] = zero(T)
                diag[i] = one(T)
                is_out = (pti == Int32(Fluid)) && _is_outlet_buffer(open_cfg, grpi)
                free_surface[i] = is_out ? UInt8(2) : UInt8(0)
                if GeoFS
                    lambda_min[i] = one(T)
                end
                ndir_contrib = is_out ? Int32(1) : Int32(0)
            else
                grid = load_grid(gridarg)
                R = typeof(grid).parameters[2]
                xi = Position[i]
                vi = Velocity[i]
                fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
                H_p = TP(SimKernel.H)
                Hinv_p = TP(SimKernel.H⁻¹)
                inv_s = bin_scale(grid, Hinv_p)
                use_clip = SphClip && (D == 3) && (per === nothing)
                clip_δ = use_clip ? clip_overflow(gridarg, T) : zero(T)
                s = use_clip ? cell_size(grid, SimKernel.H) : zero(T)
                nx = grid.dims[1]
                ny = D == 3 ? grid.dims[2] : Int32(1)
                dz_lo = D == 3 ? Int32(-R) : Int32(0)
                dz_hi = D == 3 ? Int32(R) : Int32(0)
                vol0 = m0 / rho0
                neg2_vol0 = -T(2) * vol0
                p_i = initial_apply === nothing ? zero(T) : initial_apply.p[i]
                ap = initial_apply === nothing ? zero(T) : initial_apply.gauge * p_i
                div_v = zero(T)
                B_renorm = _zero_sym_b(Val(D), T)
                G_renorm = _zero_sym_b(Val(D), T)
                grad_w = zero(SVector{D, T})
                d_ii = zero(T)
                dirichlet_rhs = zero(T)
                need_w = (detect_fs && !precomputed_fs && !GeoFS) || density_inv || update_density
                w_sum = need_w ? vol0 * Wᵢⱼ(SimKernel, zero(T)) : one(T)
                nimg = _periodic_shift_count(per)
                for img in Int32(1):nimg
                    ok, sh = _periodic_shift(xi, H_p, per, img)
                    ok || continue
                    xq = xi + sh
                    if CellID !== nothing && img == Int32(1)
                        c = CellID[i]
                        (GeoFS && c <= Int32(1)) && continue
                        rel = use_clip ? SVector{D, T}(xi - cell_anchor(global_coords(grid, c), s, TP)) : zero(SVector{D, T})
                    else
                        cg = cell_coords(xq, inv_s)
                        c = linear_cell(grid, cg)
                        (GeoFS && c <= Int32(1)) && continue
                        rel = use_clip ? SVector{D, T}(xq - cell_anchor(cg, s, TP)) : zero(SVector{D, T})
                    end
                    rel_ok = use_clip ? _rel_finite(rel) : false

                    # Pass 1: Fluid neighbors (or all neighbors if unpartitioned)
                    for dz in dz_lo:dz_hi
                        r_z², ok_dz = use_clip ? _ppe_sph_clip_dz_r2(rel, rel_ok, s, SimKernel, dz, clip_δ) : (zero(T), false)
                        zoff = dz * ny
                        for dy in Int32(-R):Int32(R)
                            rowoff = (dy + zoff) * nx
                            if use_clip
                                dx_lo, dx_hi = _ppe_sph_clip_row_xbounds(grid, rel, rel_ok, s, SimKernel, dy, r_z², ok_dz, clip_δ)
                                dx_lo > dx_hi && continue
                                jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                            else
                                jlo, jhi = row_range(grid, CellStart, c, rowoff)
                            end
                            Partitioned || (jlo = max(jlo, fz_start))
                            bits = D == 2 ? UInt32(0) : UInt64(0)
                            for j in jlo:jhi
                                (img == Int32(1) && j == i) && continue
                                ptj = Partitioned ? Int32(Fluid) : Int32(ParticleType[j])
                                (!Partitioned && ptj == Int32(Frozen)) && continue
                                xj = Position[j]
                                xij = SVector{D, T}(xq - xj)
                                d2 = sum(abs2, xij)
                                (zero(T) < d2 < SimKernel.H²) || continue
                                if row_masks !== nothing
                                    bits |= one(bits) << (j - jlo)
                                end
                                dij = CUDA.sqrt(d2)
                                q = dij * SimKernel.h⁻¹
                                if need_w
                                    w_sum += vol0 * Wᵢⱼ(SimKernel, q)
                                end
                                vj = Velocity[j]
                                is_in_j = false
                                is_out_j = false
                                if open_cfg !== nothing && ptj == Int32(Fluid)
                                    grpj = _group_at(GroupMarker, j)
                                    is_in_j = _is_inlet_buffer(open_cfg, grpj)
                                    is_out_j = _is_outlet_buffer(open_cfg, grpj)
                                    if is_in_j
                                        vj = vj + dt_step * _inlet_tangential_grav(open_cfg, grav)
                                    elseif is_out_j
                                        vj = vj + dt_step * _outlet_tangential_grav(open_cfg, grav)
                                    end
                                end
                                dv = (mirror_wall_velocity && ptj != Int32(Fluid)) ? (T(2) * (vj - vi)) : (vj - vi)
                                if has_radial_gradient(SimKernel)
                                    rf = radial_gradient_factor(SimKernel, q, dij)
                                    w_g = vol0 * rf
                                    if Renorm || GeoFS
                                        B_renorm = _accum_sym_b_radial(B_renorm, xij, -w_g)
                                    end
                                    if GeoFS
                                        grad_w += w_g * xij
                                    end
                                    if Renorm
                                        G_renorm = _accum_sym_g_radial(G_renorm, dv, xij, w_g)
                                    else
                                        div_v += w_g * dot(dv, xij)
                                    end
                                    if ptj == Int32(Fluid) && !is_in_j
                                        w = neg2_vol0 * rf * (d2 / (d2 + SimKernel.η²))
                                        d_ii += w
                                        if initial_apply !== nothing
                                            ap += w * (p_i - initial_apply.p[j])
                                        end
                                        if is_out_j && !incremental
                                            dirichlet_rhs += w * _outlet_pressure(open_cfg, xj, rho0, g_scalar)
                                        end
                                    end
                                else
                                    gW = ∇Wᵢⱼ(SimKernel, q, xij)
                                    if Renorm || GeoFS
                                        g_vol = vol0 * gW
                                        B_renorm = _accum_sym_b(B_renorm, xij, g_vol)
                                        if GeoFS
                                            grad_w += g_vol
                                        end
                                        if Renorm
                                            G_renorm = _accum_sym_g(G_renorm, dv, g_vol)
                                        else
                                            div_v += dot(dv, g_vol)
                                        end
                                    else
                                        div_v += vol0 * dot(dv, gW)
                                    end
                                    if ptj == Int32(Fluid) && !is_in_j
                                        w = neg2_vol0 * dot(xij, gW) / (d2 + SimKernel.η²)
                                        d_ii += w
                                        if initial_apply !== nothing
                                            ap += w * (p_i - initial_apply.p[j])
                                        end
                                        if is_out_j && !incremental
                                            dirichlet_rhs += w * _outlet_pressure(open_cfg, xj, rho0, g_scalar)
                                        end
                                    end
                                end
                            end
                            if row_masks !== nothing
                                row = (dz - dz_lo) * Int32(3) + dy + Int32(2)
                                row_masks[i, row] = _ppe_mask_entry(jlo, jhi, bits)
                            end
                        end
                    end

                    if initial_apply !== nothing
                        initial_apply.out[i] = ap
                    end
                    # Pass 2: Fluid-Wall neighbors when partitioned (only div_v & w_sum; walls don't contribute to d_ii)
                    if Partitioned
                        WallStart = resolve_wall_cell_start(WallCellStart, grid)
                        wfz = WallStart[Int32(2)] + Int32(1)
                        if WallRowMask !== nothing && per === nothing
                            wmask = WallRowMask[c]
                            while wmask != zero(wmask)
                                bit = Int32(trailing_zeros(wmask))
                                wmask &= wmask - one(wmask)
                                row = wall_mask_row(grid, bit)
                                if use_clip
                                    r_z², ok_dz = _ppe_sph_clip_dz_r2(rel, rel_ok, s, SimKernel, row.dz, clip_δ)
                                    dx_lo, dx_hi = _ppe_sph_clip_row_xbounds(grid, rel, rel_ok, s, SimKernel, row.dy, r_z², ok_dz, clip_δ)
                                    dx_lo > dx_hi && continue
                                    wlo, whi = clipped_row_range(WallStart, c + row.off, dx_lo, dx_hi)
                                else
                                    wlo, whi = row_range(grid, WallStart, c, row)
                                end
                                wlo = max(wlo, wfz)
                                for j in wlo:whi
                                    Int32(ParticleType[j]) == Int32(Frozen) && continue
                                    xij = SVector{D, T}(xq - Position[j])
                                    d2 = sum(abs2, xij)
                                    (zero(T) < d2 < SimKernel.H²) || continue
                                    if wall_stamp !== nothing && wall_stamp[j] != sv
                                        wall_stamp[j] = sv
                                    end
                                    dij = CUDA.sqrt(d2)
                                    q = dij * SimKernel.h⁻¹
                                    if need_w
                                        w_sum += vol0 * Wᵢⱼ(SimKernel, q)
                                    end
                                    dv = mirror_wall_velocity ? (T(2) * (Velocity[j] - vi)) : (Velocity[j] - vi)
                                    if has_radial_gradient(SimKernel)
                                        rf = radial_gradient_factor(SimKernel, q, dij)
                                        w_g = vol0 * rf
                                        if Renorm || GeoFS
                                            B_renorm = _accum_sym_b_radial(B_renorm, xij, -w_g)
                                        end
                                        if GeoFS
                                            grad_w += w_g * xij
                                        end
                                        if Renorm
                                            G_renorm = _accum_sym_g_radial(G_renorm, dv, xij, w_g)
                                        else
                                            div_v += w_g * dot(dv, xij)
                                        end
                                    else
                                        gW = ∇Wᵢⱼ(SimKernel, q, xij)
                                        if Renorm || GeoFS
                                            g_vol = vol0 * gW
                                            B_renorm = _accum_sym_b(B_renorm, xij, g_vol)
                                            if GeoFS
                                                grad_w += g_vol
                                            end
                                            if Renorm
                                                G_renorm = _accum_sym_g(G_renorm, dv, g_vol)
                                            else
                                                div_v += dot(dv, g_vol)
                                            end
                                        else
                                            div_v += vol0 * dot(dv, gW)
                                        end
                                    end
                                end
                            end
                        else
                            for dz in dz_lo:dz_hi
                                r_z², ok_dz = use_clip ? _ppe_sph_clip_dz_r2(rel, rel_ok, s, SimKernel, dz, clip_δ) : (zero(T), false)
                                zoff = dz * ny
                                for dy in Int32(-R):Int32(R)
                                    rowoff = (dy + zoff) * nx
                                    if use_clip
                                        dx_lo, dx_hi = _ppe_sph_clip_row_xbounds(grid, rel, rel_ok, s, SimKernel, dy, r_z², ok_dz, clip_δ)
                                        dx_lo > dx_hi && continue
                                        wlo, whi = clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi)
                                    else
                                        wlo, whi = row_range(grid, WallStart, c, rowoff)
                                    end
                                    wlo = max(wlo, wfz)
                                    for j in wlo:whi
                                        Int32(ParticleType[j]) == Int32(Frozen) && continue
                                        xij = SVector{D, T}(xq - Position[j])
                                        d2 = sum(abs2, xij)
                                        (zero(T) < d2 < SimKernel.H²) || continue
                                        if wall_stamp !== nothing && wall_stamp[j] != sv
                                            wall_stamp[j] = sv
                                        end
                                        dij = CUDA.sqrt(d2)
                                        q = dij * SimKernel.h⁻¹
                                        if need_w
                                            w_sum += vol0 * Wᵢⱼ(SimKernel, q)
                                        end
                                        dv = mirror_wall_velocity ? (T(2) * (Velocity[j] - vi)) : (Velocity[j] - vi)
                                        if has_radial_gradient(SimKernel)
                                            rf = radial_gradient_factor(SimKernel, q, dij)
                                            w_g = vol0 * rf
                                            if Renorm || GeoFS
                                                B_renorm = _accum_sym_b_radial(B_renorm, xij, -w_g)
                                            end
                                            if GeoFS
                                                grad_w += w_g * xij
                                            end
                                            if Renorm
                                                G_renorm = _accum_sym_g_radial(G_renorm, dv, xij, w_g)
                                            else
                                                div_v += w_g * dot(dv, xij)
                                            end
                                        else
                                            gW = ∇Wᵢⱼ(SimKernel, q, xij)
                                            if Renorm || GeoFS
                                                g_vol = vol0 * gW
                                                B_renorm = _accum_sym_b(B_renorm, xij, g_vol)
                                                if GeoFS
                                                    grad_w += g_vol
                                                end
                                                if Renorm
                                                    G_renorm = _accum_sym_g(G_renorm, dv, g_vol)
                                                else
                                                    div_v += dot(dv, g_vol)
                                                end
                                            else
                                                div_v += vol0 * dot(dv, gW)
                                            end
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
                if update_density
                    Density[i] = rho0 * w_sum
                end
                min_fs_diag = detect_fs ? max(T(1e-12), T(0.05) * (SimKernel.h⁻¹ * SimKernel.h⁻¹)) : T(1e-12)
                if GeoFS
                    lmin = _ppe_sym_min_eigenvalue(B_renorm)
                    lambda_min[i] = lmin
                    if (d_ii <= min_fs_diag) || (lmin <= lambda_low)
                        free_surface[i] = UInt8(1)
                        b[i] = zero(T)
                        diag[i] = one(T)
                        ndir_contrib = Int32(1)
                        nfs_contrib = Int32(1)
                    else
                        if Renorm
                            div_v = _sym_renorm_div(B_renorm, G_renorm, renorm_min_eig)
                        end
                        rhs = -(rho0 * inv_dt_step) * div_v + dirichlet_rhs
                        if density_inv
                            rho_star = rho0 * w_sum
                            rho_err = detect_fs ? min(zero(T), rho0 - rho_star) : (rho0 - rho_star)
                            rhs -= alpha_rho * rho_err * (inv_dt_step * inv_dt_step)
                        end
                        if lmin >= lambda_high
                            free_surface[i] = UInt8(0)
                            b[i] = rhs
                            diag[i] = d_ii > T(1e-12) ? d_ii : one(T)
                            b_contrib = rhs
                            nfl_contrib = Int32(1)
                        else
                            n_raw = _ppe_sym_solve_normal(B_renorm, -grad_w)
                            n2 = sum(abs2, n_raw)
                            if n2 <= T(1e-24)
                                n_raw = -grad_w
                                n2 = sum(abs2, n_raw)
                            end
                            if n2 <= T(1e-24)
                                free_surface[i] = UInt8(1)
                                b[i] = zero(T)
                                diag[i] = one(T)
                                ndir_contrib = Int32(1)
                                nfs_contrib = Int32(1)
                            else
                                n_hat = n_raw * inv(CUDA.sqrt(n2))
                                _ppe_store_normal!(fs_normal, i, n_hat)
                                free_surface[i] = UInt8(3) # candidate finalized by Step 2 cone-umbrella scan
                                b[i] = rhs
                                diag[i] = d_ii > T(1e-12) ? d_ii : one(T)
                            end
                        end
                    end
                else
                    is_fs = if detect_fs
                        (precomputed_fs ? (free_surface[i] == UInt8(1)) : (w_sum < fs_thresh)) || (d_ii <= min_fs_diag)
                    else
                        false
                    end
                    free_surface[i] = is_fs ? UInt8(1) : UInt8(0)
                    if is_fs
                        b[i] = zero(T)
                        diag[i] = one(T)
                        ndir_contrib = Int32(1)
                        nfs_contrib = Int32(1)
                    else
                        if Renorm
                            div_v = _sym_renorm_div(B_renorm, G_renorm, renorm_min_eig)
                        end
                        rhs = -(rho0 * inv_dt_step) * div_v + dirichlet_rhs
                        if density_inv
                            rho_star = rho0 * w_sum
                            rho_err = detect_fs ? min(zero(T), rho0 - rho_star) : (rho0 - rho_star)
                            rhs -= alpha_rho * rho_err * (inv_dt_step * inv_dt_step)
                        end
                        b[i] = rhs
                        diag[i] = d_ii > T(1e-12) ? d_ii : one(T)
                        b_contrib = rhs
                        nfl_contrib = Int32(1)
                    end
                end
            end
        end
    end

    if stats_scalars !== nothing && stats_flags !== nothing
        sb, sd, sf, ss = _block_sum_rhs_stats(b_contrib, ndir_contrib, nfl_contrib, nfs_contrib)
        if threadIdx().x == Int32(1)
            sb != zero(T) && _red_add_pcg!(stats_scalars, SC_SUM, sb)
            sd != Int32(0) && _red_add_i32!(stats_flags, FL_N_DIR, sd)
            sf != Int32(0) && _red_add_i32!(stats_flags, FL_N_FLUID, sf)
            ss != Int32(0) && _red_add_i32!(stats_flags, FL_N_FS, ss)
        end
    end
    return nothing
end

# -----------------------------------------------------------------------------
# 4. Matrix-Free SPD PPE Operator (-L + gauge * I) + Fused PCG & Preconditioners
# -----------------------------------------------------------------------------

# A reach-one row covers (2 + 1/Rx) support lengths along x. Avoid paying
# for nine masks if even a uniform 3D packing would overflow them on average.
@inline _ppe_mask_fits(::Type{<:CellGrid{2, 1}}, H, volume) = true
@inline _ppe_mask_fits(::Type{<:CellGrid{3, 1, Rx}}, H, volume) where {Rx} =
    (2 * Rx + 1) * H^3 <= 64 * Rx * volume

@inline function _ppe_mask_range(grid::CellGrid{D}, starts, c, r) where {D}
    dy = D == 2 ? r - Int32(2) : (r - Int32(1)) % Int32(3) - Int32(1)
    dz = D == 2 ? Int32(0) : (r - Int32(1)) ÷ Int32(3) - Int32(1)
    return row_range(grid, starts, c, (dy + dz * grid.dims[2]) * grid.dims[1])
end

# Each row uses eight bytes. In 2D store its start (negative for overflow)
# and 32 bits. In 3D recover the range from the unchanged bins to fit 64 bits.
@inline _ppe_mask_entry(lo, hi, bits::UInt32) = hi - lo >= Int32(32) ? (-lo, UInt32(hi)) : (lo, bits)
@inline _ppe_mask_entry(lo, hi, bits::UInt64) = hi - lo >= Int32(64) ? typemax(UInt64) : bits

function ppe_build_row_masks_kernel!(rows, Position, CellStart, CellID, nf_dev, gridarg, kernel::SPHKernelInstance{<:Any, D}) where {D}
    i = _thread_id()
    i <= _target_fluid_count(nf_dev, length(Position) % Int32) || return nothing
    grid = load_grid(gridarg)
    @inbounds begin
        xi = Position[i]
        c = CellID[i]
        for r in Int32(1):Int32(D == 2 ? 3 : 9)
            lo, hi = _ppe_mask_range(grid, CellStart, c, r)
            bits = D == 2 ? UInt32(0) : UInt64(0)
            if hi - lo < Int32(D == 2 ? 32 : 64)
                for j in lo:hi
                    d2 = sum(abs2, xi - Position[j])
                    if zero(d2) < d2 < kernel.H²
                        bits |= one(bits) << (j - lo)
                    end
                end
            end
            rows[i, r] = _ppe_mask_entry(lo, hi, bits)
        end
    end
    return nothing
end

@inline function _ppe_decode_mask(grid::CellGrid{2}, starts, c, r, entry)
    lo, bits = entry
    overflow = lo < Int32(0)
    hi = overflow ? Int32(bits) : Int32(0)
    return abs(lo), hi, bits, overflow
end

@inline function _ppe_decode_mask(grid::CellGrid{3}, starts, c, r, bits)
    lo, hi = _ppe_mask_range(grid, starts, c, r)
    return lo, hi, bits, hi - lo >= Int32(64)
end

@inline function _ppe_apply_masked(i, x, free_surface, Position, rows, kernel::SPHKernelInstance{<:Any, D}, neg2_vol0, g_reg, mask_dir, grid, CellStart) where {D}
    @inbounds begin
        xi = Position[i]
        pi = x[i]
        acc = g_reg * pi
        for r in Int32(1):Int32(D == 2 ? 3 : 9)
            c = D == 2 ? Int32(0) : rows.ids[i]
            lo, hi, bits, overflow = _ppe_decode_mask(grid, CellStart, c, r, rows.masks[i, r])
            if overflow
                for j in lo:hi
                    xij = xi - Position[j]
                    d2 = sum(abs2, xij)
                    zero(d2) < d2 < kernel.H² || continue
                    pj = mask_dir && free_surface[j] != UInt8(0) ? zero(pi) : x[j]
                    acc += _ppe_pair_weight(kernel, xij, d2, neg2_vol0) * (pi - pj)
                end
            else
                if D == 2
                    # Issue two independent gathers before evaluating either weight.
                    while !iszero(bits & (bits - one(bits)))
                        j = lo + Int32(trailing_zeros(bits))
                        bits &= bits - one(bits)
                        k = lo + Int32(trailing_zeros(bits))
                        bits &= bits - one(bits)
                        xij = xi - Position[j]
                        xik = xi - Position[k]
                        pj = mask_dir && free_surface[j] != UInt8(0) ? zero(pi) : x[j]
                        pk = mask_dir && free_surface[k] != UInt8(0) ? zero(pi) : x[k]
                        acc += _ppe_pair_weight(kernel, xij, sum(abs2, xij), neg2_vol0) * (pi - pj)
                        acc += _ppe_pair_weight(kernel, xik, sum(abs2, xik), neg2_vol0) * (pi - pk)
                    end
                end
                while !iszero(bits)
                    j = lo + Int32(trailing_zeros(bits))
                    bits &= bits - one(bits)
                    xij = xi - Position[j]
                    pj = mask_dir && free_surface[j] != UInt8(0) ? zero(pi) : x[j]
                    acc += _ppe_pair_weight(kernel, xij, sum(abs2, xij), neg2_vol0) * (pi - pj)
                end
            end
        end
        return acc
    end
end

@inline function _ppe_apply_at(
    i::Int32,
    x,
    free_surface::CuDeviceVector{UInt8},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    CellID,
    gridarg::GridOV,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    neg2_vol0::T,
    g_reg::T,
    use_dir::Bool,
    open_cfg,
    per,
    ::Val{Partitioned},
    ::Val{SphClip},
    ::Val{SkipDirNeighbor} = Val(false),
) where {D, T, TP, GridOV, Partitioned, SphClip, SkipDirNeighbor}
    grid = load_grid(gridarg)
    R = typeof(grid).parameters[2]
    @inbounds begin
        if use_dir && free_surface[i] != UInt8(0)
            return x[i]
        end
        if CellID isa NamedTuple{(:ids, :masks)}
            return _ppe_apply_masked(i, x, free_surface, Position, CellID, SimKernel, neg2_vol0, g_reg, use_dir && !SkipDirNeighbor, grid, CellStart)
        end
        if !Partitioned
            pti = Int32(ParticleType[i])
            grpi = _group_at(GroupMarker, i)
            if !_is_interior_fluid(open_cfg, pti, grpi)
                return zero(T)
            end
        elseif open_cfg !== nothing
            grpi = _group_at(GroupMarker, i)
            if !_is_interior_fluid(open_cfg, Int32(Fluid), grpi)
                return zero(T)
            end
        end
        xi = Position[i]
        pi = x[i]
        fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
        H_p = TP(SimKernel.H)
        Hinv_p = TP(SimKernel.H⁻¹)
        inv_s = bin_scale(grid, Hinv_p)
        use_clip = SphClip && (D == 3) && (per === nothing)
        clip_δ = use_clip ? clip_overflow(gridarg, T) : zero(T)
        s = use_clip ? cell_size(grid, SimKernel.H) : zero(T)
        nx = grid.dims[1]
        ny = D == 3 ? grid.dims[2] : Int32(1)
        dz_lo = D == 3 ? Int32(-R) : Int32(0)
        dz_hi = D == 3 ? Int32(R) : Int32(0)
        acc = g_reg * pi
        nimg = _periodic_shift_count(per)
        for img in Int32(1):nimg
            ok, sh = _periodic_shift(xi, H_p, per, img)
            ok || continue
            xq = xi + sh
            if CellID !== nothing && img == Int32(1)
                c = CellID[i]
                rel = use_clip ? SVector{D, T}(xi - cell_anchor(global_coords(grid, c), s, TP)) : zero(SVector{D, T})
            else
                cg = cell_coords(xq, inv_s)
                c = linear_cell(grid, cg)
                rel = use_clip ? SVector{D, T}(xq - cell_anchor(cg, s, TP)) : zero(SVector{D, T})
            end
            rel_ok = use_clip ? _rel_finite(rel) : false
            for dz in dz_lo:dz_hi
                r_z², ok_dz = use_clip ? _ppe_sph_clip_dz_r2(rel, rel_ok, s, SimKernel, dz, clip_δ) : (zero(T), false)
                zoff = dz * ny
                for dy in Int32(-R):Int32(R)
                    rowoff = (dy + zoff) * nx
                    if use_clip
                        dx_lo, dx_hi = _ppe_sph_clip_row_xbounds(grid, rel, rel_ok, s, SimKernel, dy, r_z², ok_dz, clip_δ)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = row_range(grid, CellStart, c, rowoff)
                    end
                    Partitioned || (jlo = max(jlo, fz_start))
                    for j in jlo:jhi
                        (img == Int32(1) && j == i) && continue
                        if !Partitioned
                            Int32(ParticleType[j]) == Int32(Fluid) || continue
                        end
                        if open_cfg !== nothing && _is_inlet_buffer(open_cfg, _group_at(GroupMarker, j))
                            continue
                        end
                        xij = SVector{D, T}(xq - Position[j])
                        d2 = sum(abs2, xij)
                        (zero(T) < d2 < SimKernel.H²) || continue
                        w = _ppe_pair_weight(SimKernel, xij, d2, neg2_vol0)
                        pj = (!SkipDirNeighbor && use_dir && free_surface[j] != UInt8(0)) ? zero(pi) : x[j]
                        acc += w * (pi - pj)
                    end
                end
            end
        end
        return acc
    end
end

function ppe_apply_kernel!(
    y::CuDeviceVector{T},
    x::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    CellID,
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    neg2_vol0::T,
    gauge::T,
    use_dirichlet::Bool,
    open_cfg,
    per,
    scalars,
    flags,
    ::Val{Partitioned},
    ::Val{SphClip},
) where {D, T, TP, Partitioned, SphClip}
    if flags !== nothing
        @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    end
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, length(Position) % Int32)
    i <= n_lim || return nothing
    use_dir = flags !== nothing ? (@inbounds flags[FL_N_DIR] > Int32(0)) : use_dirichlet
    g_reg = scalars !== nothing ? T(@inbounds scalars[SC_GAUGE]) : gauge
    grid = load_grid(gridarg)
    @inbounds y[i] = _ppe_apply_at(
        i, x, free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
        gridarg, SimKernel, neg2_vol0, g_reg, use_dir, open_cfg, per,
        Val(Partitioned), Val(SphClip),
    )
    return nothing
end

# Fused SpMV + ⟨d, Ad⟩ dot product + parity next-bank zeroing + exact device-side
# stop checks (status, maxiter, and iter-0 warm-start convergence).
function ppe_apply_dot_kernel!(
    y::CuDeviceVector{T},
    d_cur::CuDeviceVector{T},
    d_prev::CuDeviceVector{T},
    z::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    CellID,
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    neg2_vol0::T,
    open_cfg,
    per,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    ::Val{CurBank},
    ::Val{Partitioned},
    ::Val{SphClip},
) where {D, T, TP, CurBank, Partitioned, SphClip}
    beta = zero(T)
    @inbounds begin
        flags[FL_STATUS] != Int32(0) && return nothing
        iters = flags[FL_ITERS]
        if iters == Int32(0)
            if scalars[SC_LAST_R2] <= scalars[SC_RTOL2] * scalars[SC_B2]
                if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                    flags[FL_STATUS] = Int32(1)
                end
                return nothing
            end
        else
            prev = _bank_prev(Val(CurBank))
            r2 = scalars[_bank_r2(Val(CurBank))]
            rz_new = scalars[_bank_rz(Val(CurBank))]
            rz_old = scalars[_bank_rz(prev)]
            if !_pcg_finite(r2) || r2 <= scalars[SC_RTOL2] * scalars[SC_B2]
                if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                    scalars[SC_LAST_R2] = r2
                    flags[FL_STATUS] = _pcg_finite(r2) ? Int32(1) : Int32(2)
                end
                return nothing
            end
            if !(rz_new > zero(T) && _pcg_finite(rz_new) && rz_old > zero(T) && _pcg_finite(rz_old))
                if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                    scalars[SC_LAST_R2] = r2
                    flags[FL_STATUS] = Int32(2)
                end
                return nothing
            end
            if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                scalars[SC_LAST_R2] = r2
            end
            beta = T(rz_new / rz_old)
        end
        if iters >= flags[FL_MAXITER]
            if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                flags[FL_STATUS] = Int32(4)
            end
            return nothing
        end
        if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
            nxt = _bank_next(Val(CurBank))
            scalars[_bank_dad(nxt)] = 0.0
            scalars[_bank_r2(nxt)]  = 0.0
            scalars[_bank_rz(nxt)]  = 0.0
        end
    end
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, length(Position) % Int32)
    contrib = zero(T)
    if i <= n_lim
        @inbounds begin
            di = z[i] + beta * d_prev[i]
            d_cur[i] = di
            bv = _BetaVec(z, d_prev, beta)
            use_dir = flags[FL_N_DIR] > Int32(0)
            g_reg = T(scalars[SC_GAUGE])
            grid = load_grid(gridarg)
            yi = _ppe_apply_at(
                i, bv, free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                gridarg, SimKernel, neg2_vol0, g_reg, use_dir, open_cfg, per,
                Val(Partitioned), Val(SphClip), Val(true),
            )
            y[i] = yi
            contrib = di * yi
        end
    end
    blk_sum = _block_sum_T(contrib)
    if threadIdx().x == Int32(1) && blk_sum != zero(T)
        _red_add_pcg!(scalars, _bank_dad(Val(CurBank)), blk_sum)
    end
    return nothing
end

@inline function _ensure_ppe_cache_meta!(ws::PPEWorkspace{T}, n_rows::Int, kmax::Int) where {T}
    n_slices = cld(n_rows, 32)
    if length(ws.nbr_count) < n_rows
        ws.nbr_count = CuVector{Int32}(undef, n_rows)
    end
    if length(ws.nbr_slice_width) < n_slices
        ws.nbr_slice_width = CuVector{Int32}(undef, n_slices)
    end
    if length(ws.nbr_slice_ptr) < n_slices + 1
        ws.nbr_slice_ptr = CuVector{Int32}(undef, n_slices + 1)
    end
    ws.nbr_kmax = kmax
    return n_slices
end

@inline function _ensure_ppe_cache_entries!(ws::PPEWorkspace{T}, max_entries::Int, use_fp16::Bool) where {T}
    req = max(1, max_entries)
    if length(ws.nbr_j) < req
        cap = max(req, (5 * length(ws.nbr_j)) ÷ 4)
        ws.nbr_j = CUDA.zeros(eltype(ws.nbr_j), cap)
    end
    if use_fp16
        if length(ws.nbr_w16) < req
            cap = max(req, (5 * length(ws.nbr_w16)) ÷ 4)
            ws.nbr_w16 = CUDA.zeros(Float16, cap)
        end
    else
        if length(ws.nbr_w) < req
            cap = max(req, (5 * length(ws.nbr_w)) ÷ 4)
            ws.nbr_w = CUDA.zeros(T, cap)
        end
    end
    ws.nbr_total_entries = max_entries
    return nothing
end

# Single-block, zero-allocation, sync-free exclusive prefix sum for SELL-32 slice offsets:
# sets slice_ptr[1] = 0 and slice_ptr[k + 1] = sum(slice_width[1:k]) for k = 1:n_slices.
function ppe_sell32_prefix_sum_kernel!(
    slice_ptr::CuDeviceVector{Int32},
    slice_width::CuDeviceVector{Int32},
    n_slices::Int32,
)
    tid = threadIdx().x
    lane = (tid - Int32(1)) & Int32(31)
    warp = ((tid - Int32(1)) >> Int32(5)) + Int32(1)
    sh_warp = CuStaticSharedArray(Int32, 8)
    carry = Int32(0)
    if tid == Int32(1)
        @inbounds slice_ptr[Int32(1)] = Int32(0)
    end
    base = Int32(0)
    while base < n_slices
        idx = base + tid
        val = idx <= n_slices ? (@inbounds slice_width[idx]) : Int32(0)
        inc = val
        for offset in (Int32(1), Int32(2), Int32(4), Int32(8), Int32(16))
            up = CUDA.shfl_up_sync(0xffffffff, inc, offset)
            if lane >= offset
                inc += up
            end
        end
        if lane == Int32(31)
            @inbounds sh_warp[warp] = inc
        end
        sync_threads()
        if warp == Int32(1)
            wval = lane < Int32(8) ? (@inbounds sh_warp[lane + Int32(1)]) : Int32(0)
            winc = wval
            for offset in (Int32(1), Int32(2), Int32(4))
                up = CUDA.shfl_up_sync(0xffffffff, winc, offset)
                if lane >= offset
                    winc += up
                end
            end
            if lane < Int32(8)
                @inbounds sh_warp[lane + Int32(1)] = winc
            end
        end
        sync_threads()
        warp_off = warp > Int32(1) ? (@inbounds sh_warp[warp - Int32(1)]) : Int32(0)
        if idx <= n_slices
            @inbounds slice_ptr[idx + Int32(1)] = carry + warp_off + inc
        end
        carry += @inbounds sh_warp[Int32(8)]
        sync_threads()
        base += Int32(256)
    end
    return nothing
end

# Pass 1 of fluid-only Sliced-ELLPACK (SELL-32) pair-weight cache:
# Count valid fluid-fluid PPE neighbors per row and record per-warp slice element count (32 * max_cnt).
# Sentinels in nbr_count[i]: -2 = Dirichlet ((Ax)_i = x_i), -3 = non-interior (0), -1 = overflow fallback.
function ppe_count_sell32_kernel!(
    nbr_count::CuDeviceVector{Int32},
    slice_width::CuDeviceVector{Int32},
    n_slices::Int32,
    kmax::Int32,
    free_surface::CuDeviceVector{UInt8},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    CellID,
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    open_cfg,
    per,
    flags::CuDeviceVector{Int32},
    ::Val{Partitioned},
    ::Val{SphClip},
) where {D, T, TP, Partitioned, SphClip}
    i = _thread_id()
    s_idx = ((i - Int32(1)) >> Int32(5)) + Int32(1)
    lane = (i - Int32(1)) & Int32(31)
    n_lim = _target_fluid_count(n_fluid_dev, length(Position) % Int32)
    slot_cnt = Int32(0)
    if i <= n_lim
        @inbounds begin
            use_dir = flags[FL_N_DIR] > Int32(0)
            if use_dir && free_surface[i] != UInt8(0)
                nbr_count[i] = Int32(-2)
            else
                is_int = true
                if !Partitioned
                    pti = Int32(ParticleType[i])
                    grpi = _group_at(GroupMarker, i)
                    is_int = _is_interior_fluid(open_cfg, pti, grpi)
                elseif open_cfg !== nothing
                    grpi = _group_at(GroupMarker, i)
                    is_int = _is_interior_fluid(open_cfg, Int32(Fluid), grpi)
                end
                if !is_int
                    nbr_count[i] = Int32(-3)
                else
                    xi = Position[i]
                    grid = load_grid(gridarg)
                    R = typeof(grid).parameters[2]
                    fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
                    H_p = TP(SimKernel.H)
                    Hinv_p = TP(SimKernel.H⁻¹)
                    inv_s = bin_scale(grid, Hinv_p)
                    use_clip = SphClip && (D == 3) && (per === nothing)
                    clip_δ = use_clip ? clip_overflow(gridarg, T) : zero(T)
                    s = use_clip ? cell_size(grid, SimKernel.H) : zero(T)
                    nx = grid.dims[1]
                    ny = D == 3 ? grid.dims[2] : Int32(1)
                    dz_lo = D == 3 ? Int32(-R) : Int32(0)
                    dz_hi = D == 3 ? Int32(R) : Int32(0)
                    cnt = Int32(0)
                    overflow = false
                    nimg = _periodic_shift_count(per)
                    for img in Int32(1):nimg
                        ok, sh = _periodic_shift(xi, H_p, per, img)
                        ok || continue
                        xq = xi + sh
                        if CellID !== nothing && img == Int32(1)
                            c = CellID[i]
                            rel = use_clip ? SVector{D, T}(xi - cell_anchor(global_coords(grid, c), s, TP)) : zero(SVector{D, T})
                        else
                            cg = cell_coords(xq, inv_s)
                            c = linear_cell(grid, cg)
                            rel = use_clip ? SVector{D, T}(xq - cell_anchor(cg, s, TP)) : zero(SVector{D, T})
                        end
                        rel_ok = use_clip ? _rel_finite(rel) : false
                        for dz in dz_lo:dz_hi
                            r_z², ok_dz = use_clip ? _ppe_sph_clip_dz_r2(rel, rel_ok, s, SimKernel, dz, clip_δ) : (zero(T), false)
                            zoff = dz * ny
                            for dy in Int32(-R):Int32(R)
                                rowoff = (dy + zoff) * nx
                                if use_clip
                                    dx_lo, dx_hi = _ppe_sph_clip_row_xbounds(grid, rel, rel_ok, s, SimKernel, dy, r_z², ok_dz, clip_δ)
                                    dx_lo > dx_hi && continue
                                    jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                                else
                                    jlo, jhi = row_range(grid, CellStart, c, rowoff)
                                end
                                Partitioned || (jlo = max(jlo, fz_start))
                                for j in jlo:jhi
                                    (img == Int32(1) && j == i) && continue
                                    if !Partitioned
                                        Int32(ParticleType[j]) == Int32(Fluid) || continue
                                    end
                                    if open_cfg !== nothing && _is_inlet_buffer(open_cfg, _group_at(GroupMarker, j))
                                        continue
                                    end
                                    if use_dir && free_surface[j] != UInt8(0)
                                        continue
                                    end
                                    xij = SVector{D, T}(xq - Position[j])
                                    d2 = sum(abs2, xij)
                                    (zero(T) < d2 < SimKernel.H²) || continue
                                    if cnt < kmax
                                        cnt += Int32(1)
                                    else
                                        overflow = true
                                    end
                                end
                            end
                        end
                    end
                    if overflow
                        nbr_count[i] = Int32(-1)
                    else
                        nbr_count[i] = cnt
                        slot_cnt = cnt
                    end
                end
            end
        end
    end
    w_max = slot_cnt
    w_max = max(w_max, CUDA.shfl_down_sync(0xffffffff, w_max, Int32(16)))
    w_max = max(w_max, CUDA.shfl_down_sync(0xffffffff, w_max, Int32(8)))
    w_max = max(w_max, CUDA.shfl_down_sync(0xffffffff, w_max, Int32(4)))
    w_max = max(w_max, CUDA.shfl_down_sync(0xffffffff, w_max, Int32(2)))
    w_max = max(w_max, CUDA.shfl_down_sync(0xffffffff, w_max, Int32(1)))
    if lane == Int32(0) && s_idx <= n_slices
        @inbounds slice_width[s_idx] = w_max << Int32(5)
    end
    return nothing
end

# Pass 2 of fluid-only Sliced-ELLPACK (SELL-32) pair-weight cache:
# Populate coalesced per-warp neighbor indices and weights (optional h^2-normalized Float16).
function ppe_fill_sell32_kernel!(
    nbr_count::CuDeviceVector{Int32},
    slice_ptr::CuDeviceVector{Int32},
    nbr_j::CuDeviceVector{<:Union{UInt16, Int32}},
    nbr_w::CuDeviceVector{TW},
    inv_w_scale::T,
    free_surface::CuDeviceVector{UInt8},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    CellID,
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    neg2_vol0::T,
    open_cfg,
    per,
    flags::CuDeviceVector{Int32},
    ::Val{Partitioned},
    ::Val{SphClip},
) where {D, T, TP, TW, Partitioned, SphClip}
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, length(Position) % Int32)
    i <= n_lim || return nothing
    @inbounds begin
        cnt_expected = nbr_count[i]
        cnt_expected > Int32(0) || return nothing
        s_idx = ((i - Int32(1)) >> Int32(5)) + Int32(1)
        lane = (i - Int32(1)) & Int32(31)
        base = slice_ptr[s_idx] + lane + Int32(1)
        use_dir = flags[FL_N_DIR] > Int32(0)
        xi = Position[i]
        grid = load_grid(gridarg)
        R = typeof(grid).parameters[2]
        fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
        H_p = TP(SimKernel.H)
        Hinv_p = TP(SimKernel.H⁻¹)
        inv_s = bin_scale(grid, Hinv_p)
        use_clip = SphClip && (D == 3) && (per === nothing)
        clip_δ = use_clip ? clip_overflow(gridarg, T) : zero(T)
        s = use_clip ? cell_size(grid, SimKernel.H) : zero(T)
        nx = grid.dims[1]
        ny = D == 3 ? grid.dims[2] : Int32(1)
        dz_lo = D == 3 ? Int32(-R) : Int32(0)
        dz_hi = D == 3 ? Int32(R) : Int32(0)
        k = Int32(0)
        nimg = _periodic_shift_count(per)
        for img in Int32(1):nimg
            ok, sh = _periodic_shift(xi, H_p, per, img)
            ok || continue
            xq = xi + sh
            if CellID !== nothing && img == Int32(1)
                c = CellID[i]
                rel = use_clip ? SVector{D, T}(xi - cell_anchor(global_coords(grid, c), s, TP)) : zero(SVector{D, T})
            else
                cg = cell_coords(xq, inv_s)
                c = linear_cell(grid, cg)
                rel = use_clip ? SVector{D, T}(xq - cell_anchor(cg, s, TP)) : zero(SVector{D, T})
            end
            rel_ok = use_clip ? _rel_finite(rel) : false
            for dz in dz_lo:dz_hi
                r_z², ok_dz = use_clip ? _ppe_sph_clip_dz_r2(rel, rel_ok, s, SimKernel, dz, clip_δ) : (zero(T), false)
                zoff = dz * ny
                for dy in Int32(-R):Int32(R)
                    rowoff = (dy + zoff) * nx
                    if use_clip
                        dx_lo, dx_hi = _ppe_sph_clip_row_xbounds(grid, rel, rel_ok, s, SimKernel, dy, r_z², ok_dz, clip_δ)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = row_range(grid, CellStart, c, rowoff)
                    end
                    Partitioned || (jlo = max(jlo, fz_start))
                    for j in jlo:jhi
                        (img == Int32(1) && j == i) && continue
                        if !Partitioned
                            Int32(ParticleType[j]) == Int32(Fluid) || continue
                        end
                        if open_cfg !== nothing && _is_inlet_buffer(open_cfg, _group_at(GroupMarker, j))
                            continue
                        end
                        if use_dir && free_surface[j] != UInt8(0)
                            continue
                        end
                        xij = SVector{D, T}(xq - Position[j])
                        d2 = sum(abs2, xij)
                        (zero(T) < d2 < SimKernel.H²) || continue
                        w = _ppe_pair_weight(SimKernel, xij, d2, neg2_vol0)
                        idx = base + (k << Int32(5))
                        # Width is chosen for all particle indices, including
                        # nonpartitioned rows. Only the stored index is narrowed.
                        nbr_j[idx] = j % eltype(nbr_j)
                        nbr_w[idx] = TW === Float16 ? Float16(w * inv_w_scale) : TW(w)
                        k += Int32(1)
                    end
                end
            end
        end
    end
    return nothing
end

function ppe_apply_cached_kernel!(
    y::CuDeviceVector{T},
    x::CuDeviceVector{T},
    diag::CuDeviceVector{T},
    nbr_count::CuDeviceVector{Int32},
    slice_ptr::CuDeviceVector{Int32},
    nbr_j::CuDeviceVector{<:Union{UInt16, Int32}},
    nbr_w::CuDeviceVector{TW},
    w_scale::T,
    free_surface::CuDeviceVector{UInt8},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    CellID,
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    neg2_vol0::T,
    open_cfg,
    per,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    ::Val{Partitioned},
    ::Val{SphClip},
) where {D, T, TP, TW, Partitioned, SphClip}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, length(Position) % Int32)
    i <= n_lim || return nothing
    @inbounds begin
        cnt = nbr_count[i]
        if cnt >= Int32(0)
            g_reg = T(scalars[SC_GAUGE])
            use_dir = flags[FL_N_DIR] > Int32(0)
            s_idx = ((i - Int32(1)) >> Int32(5)) + Int32(1)
            lane = (i - Int32(1)) & Int32(31)
            base = slice_ptr[s_idx] + lane + Int32(1)
            xi = x[i]
            acc_nbr = zero(T)
            if use_dir
                for k in Int32(0):(cnt - Int32(1))
                    idx = base + (k << Int32(5))
                    acc_nbr += T(nbr_w[idx]) * x[Int32(nbr_j[idx])]
                end
                y[i] = diag[i] * xi - (TW === Float16 ? w_scale * acc_nbr : acc_nbr)
            else
                for k in Int32(0):(cnt - Int32(1))
                    idx = base + (k << Int32(5))
                    acc_nbr += T(nbr_w[idx]) * (xi - x[Int32(nbr_j[idx])])
                end
                y[i] = (TW === Float16 ? w_scale * acc_nbr : acc_nbr) + g_reg * xi
            end
        else
            grid = load_grid(gridarg)
            use_dir = flags[FL_N_DIR] > Int32(0)
            g_reg = T(scalars[SC_GAUGE])
            y[i] = _ppe_apply_at(
                i, x, free_surface, Position, ParticleType, GroupMarker,
                CellStart, CellID, gridarg, SimKernel, neg2_vol0, g_reg, use_dir, open_cfg, per,
                Val(Partitioned), Val(SphClip),
            )
        end
    end
    return nothing
end

function ppe_apply_dot_cached_kernel!(
    y::CuDeviceVector{T},
    d_cur::CuDeviceVector{T},
    d_prev::CuDeviceVector{T},
    z::CuDeviceVector{T},
    diag::CuDeviceVector{T},
    nbr_count::CuDeviceVector{Int32},
    slice_ptr::CuDeviceVector{Int32},
    nbr_j::CuDeviceVector{<:Union{UInt16, Int32}},
    nbr_w::CuDeviceVector{TW},
    w_scale::T,
    free_surface::CuDeviceVector{UInt8},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    CellID,
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    neg2_vol0::T,
    open_cfg,
    per,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    ::Val{CurBank},
    ::Val{Partitioned},
    ::Val{SphClip},
) where {D, T, TP, TW, CurBank, Partitioned, SphClip}
    beta = zero(T)
    @inbounds begin
        flags[FL_STATUS] != Int32(0) && return nothing
        iters = flags[FL_ITERS]
        if iters == Int32(0)
            if scalars[SC_LAST_R2] <= scalars[SC_RTOL2] * scalars[SC_B2]
                if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                    flags[FL_STATUS] = Int32(1)
                end
                return nothing
            end
        else
            prev = _bank_prev(Val(CurBank))
            r2 = scalars[_bank_r2(Val(CurBank))]
            rz_new = scalars[_bank_rz(Val(CurBank))]
            rz_old = scalars[_bank_rz(prev)]
            if !_pcg_finite(r2) || r2 <= scalars[SC_RTOL2] * scalars[SC_B2]
                if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                    scalars[SC_LAST_R2] = r2
                    flags[FL_STATUS] = _pcg_finite(r2) ? Int32(1) : Int32(2)
                end
                return nothing
            end
            if !(rz_new > zero(T) && _pcg_finite(rz_new) && rz_old > zero(T) && _pcg_finite(rz_old))
                if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                    scalars[SC_LAST_R2] = r2
                    flags[FL_STATUS] = Int32(2)
                end
                return nothing
            end
            if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                scalars[SC_LAST_R2] = r2
            end
            beta = T(rz_new / rz_old)
        end
        if iters >= flags[FL_MAXITER]
            if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                flags[FL_STATUS] = Int32(4)
            end
            return nothing
        end
        if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
            nxt = _bank_next(Val(CurBank))
            scalars[_bank_dad(nxt)] = 0.0
            scalars[_bank_r2(nxt)]  = 0.0
            scalars[_bank_rz(nxt)]  = 0.0
        end
    end
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, length(Position) % Int32)
    contrib = zero(T)
    if i <= n_lim
        @inbounds begin
            xi_val = z[i] + beta * d_prev[i]
            d_cur[i] = xi_val
            cnt = nbr_count[i]
            if cnt >= Int32(0)
                g_reg = T(scalars[SC_GAUGE])
                use_dir = flags[FL_N_DIR] > Int32(0)
                s_idx = ((i - Int32(1)) >> Int32(5)) + Int32(1)
                lane = (i - Int32(1)) & Int32(31)
                base = slice_ptr[s_idx] + lane + Int32(1)
                acc_nbr = zero(T)
                if use_dir
                    for k in Int32(0):(cnt - Int32(1))
                        idx = base + (k << Int32(5))
                        jj = Int32(nbr_j[idx])
                        acc_nbr += T(nbr_w[idx]) * (z[jj] + beta * d_prev[jj])
                    end
                    yi = diag[i] * xi_val - (TW === Float16 ? w_scale * acc_nbr : acc_nbr)
                else
                    for k in Int32(0):(cnt - Int32(1))
                        idx = base + (k << Int32(5))
                        jj = Int32(nbr_j[idx])
                        acc_nbr += T(nbr_w[idx]) * (xi_val - (z[jj] + beta * d_prev[jj]))
                    end
                    yi = (TW === Float16 ? w_scale * acc_nbr : acc_nbr) + g_reg * xi_val
                end
            elseif cnt == Int32(-2)
                yi = xi_val
            elseif cnt == Int32(-3)
                yi = zero(T)
            else
                bv = _BetaVec(z, d_prev, beta)
                use_dir = flags[FL_N_DIR] > Int32(0)
                g_reg = T(scalars[SC_GAUGE])
                grid = load_grid(gridarg)
                yi = _ppe_apply_at(
                    i, bv, free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                    gridarg, SimKernel, neg2_vol0, g_reg, use_dir, open_cfg, per,
                    Val(Partitioned), Val(SphClip), Val(true),
                )
            end
            y[i] = yi
            contrib = xi_val * yi
        end
    end
    blk_sum = _block_sum_T(contrib)
    if threadIdx().x == Int32(1) && blk_sum != zero(T)
        _red_add_pcg!(scalars, _bank_dad(Val(CurBank)), blk_sum)
    end
    return nothing
end

# -----------------------------------------------------------------------------
# 4b. Fused Zero-Allocation PCG Vector / Dot / Prepare / Mean-Shift Kernels
#     (always launched with strict IEEE math so finiteness checks are preserved)
# -----------------------------------------------------------------------------

function ppe_reset_state_kernel!(
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    rtol2::Float64,
    gauge::Float64,
    maxiter::Int32,
    step_f64 = nothing,
) where {T<:Union{Float32, Float64}}
    @inbounds begin
        scalars[SC_B2]      = 0.0
        scalars[SC_LAST_R2] = 0.0
        scalars[SC_RTOL2]   = step_f64 === nothing ? rtol2 : step_f64[1]
        scalars[SC_SUM]     = 0.0
        scalars[SC_GAUGE]   = gauge
        scalars[SC_B0_DAD]  = 0.0
        scalars[SC_B0_R2]   = 0.0
        scalars[SC_B0_RZ]   = 0.0
        scalars[SC_B1_DAD]  = 0.0
        scalars[SC_B1_R2]   = 0.0
        scalars[SC_B1_RZ]   = 0.0
        scalars[SC_B2_DAD]  = 0.0
        scalars[SC_B2_R2]   = 0.0
        scalars[SC_B2_RZ]   = 0.0
        flags[FL_STATUS]    = Int32(0)
        flags[FL_ITERS]     = Int32(0)
        flags[FL_MAXITER]   = maxiter
        flags[FL_N_DIR]     = Int32(0)
        flags[FL_N_FLUID]   = Int32(0)
        flags[FL_N_FS]      = Int32(0)
    end
    return nothing
end

# Runs over 1:n once before PCG: shifts b to zero-mean on closed Neumann domains,
# computes exact post-shift SC_B2 = ‖b‖², masks Pressure, precomputes inv_diag,
# and optionally assigns multigrid coarse cell IDs when `mg_coarse_id !== nothing`.
function ppe_prepare_kernel!(
    Pressure::CuDeviceVector{T},
    b::CuDeviceVector{T},
    diag::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    ParticleType::CuDeviceVector,
    GroupMarker,
    n_fluid_dev,
    open_cfg,
    gauge::T,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    mg_coarse_id = nothing,
    mg_meta_dev = nothing,
    Position = nothing,
    CellID = nothing,
    gridarg = nothing,
    Hinv_p = zero(T),
    coarse_diag_sum = nothing,
) where {T}
    i = _thread_id()
    n = length(Pressure) % Int32
    nf = _target_fluid_count(n_fluid_dev, n)
    @inbounds begin
        has_dir = flags[FL_N_DIR] > Int32(0)
        g_reg = has_dir ? zero(T) : gauge
        if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
            scalars[SC_GAUGE] = T(g_reg)
        end
        nfl = flags[FL_N_FLUID]
        b_mean = (!has_dir && nfl > Int32(0)) ? T(scalars[SC_SUM] / T(nfl)) : zero(T)
    end
    b2_contrib = zero(T)
    coarse_cell = Int32(0)
    active_diagonal = zero(T)
    if i <= n
        @inbounds begin
            if n_fluid_dev !== nothing && i > nf
                Pressure[i] = zero(T)
                b[i] = zero(T)
                diag[i] = one(T)
                inv_diag[i] = zero(T)
                free_surface[i] = UInt8(0)
            else
                pti = n_fluid_dev === nothing ? Int32(ParticleType[i]) : Int32(Fluid)
                grpi = _group_at(GroupMarker, i)
                is_int = _is_interior_fluid(open_cfg, pti, grpi)
                is_dir = has_dir && free_surface[i] != UInt8(0)
                if is_int && !is_dir
                    bi = has_dir ? b[i] : (b[i] - b_mean)
                    b[i] = bi
                    b2_contrib = bi * bi
                    di = diag[i] + g_reg
                    inv_diag[i] = inv(di)
                    if mg_coarse_id !== nothing
                        grid = load_grid(gridarg)
                        meta = mg_meta_dev[1]
                        ci_fine = CellID !== nothing ? CellID[i] : linear_cell(grid, cell_coords(Position[i], bin_scale(grid, Hinv_p)))
                        _, coarse_cell = _coarse_coords_and_id(grid, meta, ci_fine)
                        mg_coarse_id[i] = coarse_cell
                        active_diagonal = di
                    end
                else
                    Pressure[i] = zero(T)
                    b[i] = zero(T)
                    inv_diag[i] = zero(T)
                    if mg_coarse_id !== nothing
                        mg_coarse_id[i] = Int32(0)
                    end
                end
            end
        end
    end
    if coarse_diag_sum !== nothing
        _warp_add_coarse!(coarse_diag_sum, coarse_cell, active_diagonal)
    end
    blk_b2 = _block_sum_T(b2_contrib)
    if threadIdx().x == Int32(1) && blk_b2 != zero(T)
        _red_add_pcg!(scalars, SC_B2, blk_b2)
    end
    return nothing
end

function ppe_load_rhs_override_kernel!(
    b::CuDeviceVector{T},
    diag::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    rhs::CuDeviceVector{TR},
    diag_src::CuDeviceVector{TD},
    free_surface_src::CuDeviceVector{UInt8},
    flags_src::CuDeviceVector{Int32},
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
) where {T<:Union{Float32, Float64}, TR<:Union{Float32, Float64}, TD<:Union{Float32, Float64}}
    i = _thread_id()
    n = length(b) % Int32
    if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
        @inbounds begin
            flags[FL_N_DIR] = flags_src[FL_N_DIR]
            flags[FL_N_FLUID] = flags_src[FL_N_FLUID]
            flags[FL_N_FS] = flags_src[FL_N_FS]
        end
    end
    contrib = zero(T)
    if i <= n
        @inbounds begin
            bi = T(rhs[i])
            b[i] = bi
            diag[i] = T(diag_src[i])
            free_surface[i] = free_surface_src[i]
            contrib = bi
        end
    end
    block_sum = _block_sum_T(contrib)
    if threadIdx().x == Int32(1) && block_sum != zero(T)
        _red_add_pcg!(scalars, SC_SUM, block_sum)
    end
    return nothing
end

function ppe_add_correction_kernel!(
    Pressure::CuDeviceVector{Float64},
    correction::CuDeviceVector{Float32},
    n_fluid_dev,
)
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, length(Pressure) % Int32)
    i <= n_lim || return nothing
    @inbounds Pressure[i] += Float64(correction[i])
    return nothing
end

function ppe_zero_last_r2_kernel!(scalars::CuDeviceVector{Float64})
    @inbounds scalars[SC_LAST_R2] = 0.0
    return nothing
end

function ppe_true_residual_dot_kernel!(
    r::CuDeviceVector{T},
    b::CuDeviceVector{T},
    Ad::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    n_fluid_dev,
    scalars::CuDeviceVector{T},
) where {T<:Union{Float32, Float64}}
    i = _thread_id()
    n = length(r) % Int32
    n_lim = _target_fluid_count(n_fluid_dev, n)
    contrib = zero(T)
    if i <= n_lim
        @inbounds begin
            ri = free_surface[i] == UInt8(0) ? (b[i] - Ad[i]) : zero(T)
            r[i] = ri
            contrib = ri * ri
        end
    elseif i <= n
        @inbounds r[i] = zero(T)
    end
    block_sum = _block_sum_T(contrib)
    if threadIdx().x == Int32(1) && block_sum != zero(T)
        _red_add_pcg!(scalars, SC_LAST_R2, block_sum)
    end
    return nothing
end

# Jacobi PCG init: checks b2 == 0, else r = b - Ad (or r = b if ZeroAd), z = inv_diag * r, d = z,
# and accumulates SC_LAST_R2 = ‖r‖² and SC_B0_RZ = ⟨r, z⟩.
function pcg_init_rz_kernel!(
    Pressure::CuDeviceVector{T},
    b::CuDeviceVector{T},
    Ad::CuDeviceVector{T},
    r::CuDeviceVector{T},
    z::CuDeviceVector{T},
    d::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    n_fluid_dev,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    ::Val{ZeroAd} = Val(false),
) where {T, ZeroAd}
    @inbounds b2 = scalars[SC_B2]
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, length(Pressure) % Int32)
    if !(b2 > zero(T) && _pcg_finite(b2))
        if i <= n_lim
            @inbounds Pressure[i] = zero(T)
        end
        if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
            @inbounds flags[FL_STATUS] = Int32(3)
        end
        return nothing
    end
    r2_c = zero(T)
    rz_c = zero(T)
    if i <= n_lim
        @inbounds begin
            ri = ZeroAd ? b[i] : (b[i] - Ad[i])
            zi = ri * inv_diag[i]
            r[i] = ri
            z[i] = zi
            d[i] = zi
            r2_c = ri * ri
            rz_c = ri * zi
        end
    end
    s_r2, s_rz = _block_sum_2T(r2_c, rz_c)
    if threadIdx().x == Int32(1)
        s_r2 != zero(T) && _red_add_pcg!(scalars, SC_LAST_R2, s_r2)
        s_rz != zero(T) && _red_add_pcg!(scalars, SC_B0_RZ, s_rz)
    end
    return nothing
end

# Non-Jacobi PCG init (Mode 1 = :chebyshev step 0, Mode 2 = :multigrid restriction,
# Mode 3 = :multigrid V-cycle damped Jacobi pre-smooth z = ω * inv_diag * r)
function pcg_init_r_kernel!(
    Pressure::CuDeviceVector{T},
    b::CuDeviceVector{T},
    Ad::CuDeviceVector{T},
    r::CuDeviceVector{T},
    z::CuDeviceVector{T},
    cheb_aux,
    inv_diag::CuDeviceVector{T},
    coarse_id,
    r_c,
    inv_theta::T,
    n_fluid_dev,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    ::Val{Mode},
    ::Val{ZeroAd} = Val(false),
) where {T, Mode, ZeroAd}
    @inbounds b2 = scalars[SC_B2]
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, length(Pressure) % Int32)
    if !(b2 > zero(T) && _pcg_finite(b2))
        if i <= n_lim
            @inbounds Pressure[i] = zero(T)
        end
        if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
            @inbounds flags[FL_STATUS] = Int32(3)
        end
        return nothing
    end
    r2_c = zero(T)
    ri_val = zero(T)
    ci_val = Int32(0)
    if i <= n_lim
        @inbounds begin
            ri = ZeroAd ? b[i] : (b[i] - Ad[i])
            r[i] = ri
            ri_val = ri
            r2_c = ri * ri
            if Mode == 1
                z1 = inv_theta * inv_diag[i] * ri
                z[i] = z1
                cheb_aux[i] = z1
            elseif Mode == 2
                ci_val = coarse_id[i]
            elseif Mode == 3
                z[i] = inv_theta * inv_diag[i] * ri
            end
        end
    end
    if Mode == 2
        _warp_add_coarse!(r_c, ci_val, ri_val)
    end
    s_r2 = _block_sum_T(r2_c)
    if threadIdx().x == Int32(1) && s_r2 != zero(T)
        _red_add_pcg!(scalars, SC_LAST_R2, s_r2)
    end
    return nothing
end

# Fused Jacobi PCG update: p += α d, r -= α Ad, z = inv_diag * r,
# and simultaneous reduction of bank[nxt].r2 and bank[nxt].rz.
function pcg_update_pr_z_kernel!(
    Pressure::CuDeviceVector{T},
    r::CuDeviceVector{T},
    z::CuDeviceVector{T},
    d::CuDeviceVector{T},
    Ad::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    n_fluid_dev,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    ::Val{CurBank},
) where {T, CurBank}
    @inbounds begin
        flags[FL_STATUS] != Int32(0) && return nothing
        dAd = scalars[_bank_dad(Val(CurBank))]
        rz_old = scalars[_bank_rz(Val(CurBank))]
        if !(dAd > zero(T) && _pcg_finite(dAd) && rz_old > zero(T) && _pcg_finite(rz_old))
            if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                flags[FL_STATUS] = Int32(2)
            end
            return nothing
        end
        if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
            flags[FL_ITERS] += Int32(1)
        end
    end
    α = T(rz_old / dAd)
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, length(Pressure) % Int32)
    r2_c = zero(T)
    rz_c = zero(T)
    if i <= n_lim
        @inbounds begin
            Pressure[i] += α * d[i]
            rn = r[i] - α * Ad[i]
            r[i] = rn
            zn = rn * inv_diag[i]
            z[i] = zn
            r2_c = rn * rn
            rz_c = rn * zn
        end
    end
    s_r2, s_rz = _block_sum_2T(r2_c, rz_c)
    if threadIdx().x == Int32(1)
        nxt = _bank_next(Val(CurBank))
        s_r2 != zero(T) && _red_add_pcg!(scalars, _bank_r2(nxt), s_r2)
        s_rz != zero(T) && _red_add_pcg!(scalars, _bank_rz(nxt), s_rz)
    end
    return nothing
end

# Fused non-Jacobi PCG update: p += α d, r -= α Ad, bank[nxt].r2,
# plus Chebyshev step 0 (Mode=1) OR warp-aggregated coarse restriction (Mode=2).
function pcg_update_pr_only_kernel!(
    Pressure::CuDeviceVector{T},
    r::CuDeviceVector{T},
    z::CuDeviceVector{T},
    cheb_aux,
    d::CuDeviceVector{T},
    Ad::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    coarse_id,
    r_c,
    inv_theta::T,
    n_fluid_dev,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    ::Val{CurBank},
    ::Val{Mode},
) where {T, CurBank, Mode}
    @inbounds begin
        flags[FL_STATUS] != Int32(0) && return nothing
        dAd = scalars[_bank_dad(Val(CurBank))]
        rz_old = scalars[_bank_rz(Val(CurBank))]
        if !(dAd > zero(T) && _pcg_finite(dAd) && rz_old > zero(T) && _pcg_finite(rz_old))
            if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                flags[FL_STATUS] = Int32(2)
            end
            return nothing
        end
        if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
            flags[FL_ITERS] += Int32(1)
        end
    end
    α = T(rz_old / dAd)
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, length(Pressure) % Int32)
    r2_c = zero(T)
    rn_val = zero(T)
    ci_val = Int32(0)
    if i <= n_lim
        @inbounds begin
            Pressure[i] += α * d[i]
            rn = r[i] - α * Ad[i]
            r[i] = rn
            rn_val = rn
            r2_c = rn * rn
            if Mode == 1
                z1 = inv_theta * inv_diag[i] * rn
                z[i] = z1
                cheb_aux[i] = z1
            elseif Mode == 2
                ci_val = coarse_id[i]
            elseif Mode == 3
                z[i] = inv_theta * inv_diag[i] * rn
            end
        end
    end
    if Mode == 2
        _warp_add_coarse!(r_c, ci_val, rn_val)
    end
    s_r2 = _block_sum_T(r2_c)
    if threadIdx().x == Int32(1) && s_r2 != zero(T)
        _red_add_pcg!(scalars, _bank_r2(_bank_next(Val(CurBank))), s_r2)
    end
    return nothing
end

# The residual reduction is complete only after the pressure update kernel.
# A converged step needs neither a new preconditioned residual nor a direction.
function pcg_check_residual_kernel!(scalars, flags, bank)
    @inbounds begin
        flags[FL_STATUS] == Int32(0) || return nothing
        r2 = scalars[_bank_r2(bank)]
        if !_pcg_finite(r2) || r2 <= scalars[SC_RTOL2] * scalars[SC_B2]
            scalars[SC_LAST_R2] = r2
            flags[FL_STATUS] = _pcg_finite(r2) ? Int32(1) : Int32(2)
        end
    end
    return nothing
end

# SPD Chebyshev polynomial preconditioner inner step (reusing Ad as A*z scratch)
function cheb_step_kernel!(
    z::CuDeviceVector{T},
    cheb_aux::CuDeviceVector{T},
    r::CuDeviceVector{T},
    Az::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    γ::T,
    ω::T,
    n_fluid_dev,
    flags::CuDeviceVector{Int32},
) where {T}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, length(z) % Int32)
    i <= n_lim || return nothing
    @inbounds begin
        pk = γ * cheb_aux[i] + ω * inv_diag[i] * (r[i] - Az[i])
        cheb_aux[i] = pk
        z[i] += pk
    end
    return nothing
end

function cheb_step_final_dot_kernel!(
    z::CuDeviceVector{T},
    d::CuDeviceVector{T},
    cheb_aux::CuDeviceVector{T},
    r::CuDeviceVector{T},
    Az::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    γ::T,
    ω::T,
    n_fluid_dev,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    ::Val{TargetBank},
    ::Val{InitD},
) where {T, TargetBank, InitD}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, length(z) % Int32)
    rz_c = zero(T)
    if i <= n_lim
        @inbounds begin
            ri = r[i]
            pk = γ * cheb_aux[i] + ω * inv_diag[i] * (ri - Az[i])
            zi = z[i] + pk
            z[i] = zi
            if InitD
                d[i] = zi
            end
            rz_c = ri * zi
        end
    end
    s_rz = _block_sum_T(rz_c)
    if threadIdx().x == Int32(1) && s_rz != zero(T)
        _red_add_pcg!(scalars, _bank_rz(Val(TargetBank)), s_rz)
    end
    return nothing
end

# Fused PCG convergence check + search direction update: d = z + β d
function pcg_update_d_kernel!(
    d::CuDeviceVector{T},
    z::CuDeviceVector{T},
    n_fluid_dev,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    ::Val{CurBank},
) where {T, CurBank}
    @inbounds begin
        flags[FL_STATUS] != Int32(0) && return nothing
        nxt = Val(1 - CurBank)
        r2 = scalars[_bank_r2(nxt)]
        rz_new = scalars[_bank_rz(nxt)]
        rz_old = scalars[_bank_rz(Val(CurBank))]
        b2 = scalars[SC_B2]
        rtol2 = scalars[SC_RTOL2]
        if !_pcg_finite(r2) || r2 <= rtol2 * b2
            if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                scalars[SC_LAST_R2] = r2
                flags[FL_STATUS] = _pcg_finite(r2) ? Int32(1) : Int32(2)
            end
            return nothing
        end
        if !(rz_new > zero(T) && _pcg_finite(rz_new) && rz_old > zero(T) && _pcg_finite(rz_old))
            if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                scalars[SC_LAST_R2] = r2
                flags[FL_STATUS] = Int32(2)
            end
            return nothing
        end
        if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
            scalars[SC_LAST_R2] = r2
        end
    end
    β = T(rz_new / rz_old)
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, length(d) % Int32)
    i <= n_lim || return nothing
    @inbounds d[i] = z[i] + β * d[i]
    return nothing
end

# Zero-sync closed-Neumann pressure mean removal (replaces allocating sum/broadcast)
@inline function _ppe_pipeline_finished(flags::CuDeviceVector{Int32})
    @inbounds begin
        return flags[FL_STATUS] != Int32(0) || flags[FL_ITERS] >= flags[FL_MAXITER]
    end
end

@inline function _ppe_pipeline_needs_mean_shift(flags::CuDeviceVector{Int32})
    @inbounds begin
        status = flags[FL_STATUS]
        return _ppe_pipeline_finished(flags) &&
               status != Int32(3) && flags[FL_N_DIR] == Int32(0)
    end
end

function ppe_sum_fluid_kernel!(
    Pressure::CuDeviceVector{T},
    ParticleType::CuDeviceVector,
    GroupMarker,
    n_fluid_dev,
    open_cfg,
    scalars::CuDeviceVector{T},
    flags,
    guarded::Bool,
) where {T}
    if guarded
        flags === nothing && return nothing
        _ppe_pipeline_needs_mean_shift(flags) || return nothing
    end
    if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
        # Note: SC_SUM was zeroed before launch by caller or ppe_zero_sum_kernel!
    end
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, length(Pressure) % Int32)
    contrib = zero(T)
    if i <= n_lim
        @inbounds begin
            pti = n_fluid_dev === nothing ? Int32(ParticleType[i]) : Int32(Fluid)
            grpi = _group_at(GroupMarker, i)
            if _is_interior_fluid(open_cfg, pti, grpi)
                contrib = Pressure[i]
            end
        end
    end
    s = _block_sum_T(contrib)
    if threadIdx().x == Int32(1) && s != zero(T)
        _red_add_pcg!(scalars, SC_SUM, s)
    end
    return nothing
end

function ppe_zero_sum_kernel!(
    scalars::CuDeviceVector{T},
    flags,
    guarded::Bool,
) where {T<:Union{Float32, Float64}}
    if guarded
        flags === nothing && return nothing
        _ppe_pipeline_needs_mean_shift(flags) || return nothing
    end
    @inbounds scalars[SC_SUM] = zero(T)
    return nothing
end

function ppe_subtract_mean_kernel!(
    Pressure::CuDeviceVector{T},
    ParticleType::CuDeviceVector,
    GroupMarker,
    n_fluid_dev,
    open_cfg,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    guarded::Bool,
) where {T}
    if guarded
        _ppe_pipeline_needs_mean_shift(flags) || return nothing
    end
    @inbounds nfl = flags[FL_N_FLUID]
    nfl > Int32(0) || return nothing
    @inbounds p_mean = T(scalars[SC_SUM] / T(nfl))
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, length(Pressure) % Int32)
    i <= n_lim || return nothing
    @inbounds begin
        pti = n_fluid_dev === nothing ? Int32(ParticleType[i]) : Int32(Fluid)
        grpi = _group_at(GroupMarker, i)
        if _is_interior_fluid(open_cfg, pti, grpi)
            Pressure[i] -= p_mean
        else
            Pressure[i] = zero(T)
        end
    end
    return nothing
end

