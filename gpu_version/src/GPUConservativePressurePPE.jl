# Included in GPUConservativePressure.jl

# ---------------------------------------------------------------------------
# ISPH-Style Weakly-Compressible Pressure Projection (WCSPH-ISPH Hybrid, K = 1)
# ---------------------------------------------------------------------------

@inline _cp_step_dt(::Nothing, dt_fb::T) where {T} = dt_fb
@inline _cp_step_dt(s::_SolveStep, dt_fb::T) where {T} = _cp_step_dt(s.step, dt_fb)
@inline _cp_step_dt(step, ::T) where {T} = T(step_dt(step))

function _ensure_coarse_ppe_workspace!(ppe::PressureProjectionWorkspace{D, T}, grid) where {D, T}
    if !(grid isa CellGrid) && ppe.coarse !== nothing
        return ppe.coarse
    end
    g = grid isa CellGrid ? grid : Array(grid)[1]
    R = Int32(reach(g))
    Rx = Int32(x_reach(g))
    # 1H coarse cells (matching CoarseCPWorkspace): every pair r <= H lies in |dc| <= 1
    # while keeping prolongation jumps small enough for 4 fine PCG sweeps to smooth cleanly.
    shifts = D == 2 ? (_cp_coarse_shift(Rx), _cp_coarse_shift(R)) :
                      (_cp_coarse_shift(Rx), _cp_coarse_shift(R), _cp_coarse_shift(R))
    cdims = ntuple(d -> ((g.dims[d] - Int32(1)) >> shifts[d]) + Int32(1), Val(D))
    if ppe.coarse === nothing || ppe.coarse.dims != cdims || ppe.coarse.shifts != shifts
        ppe.coarse = CoarsePPEWorkspace{D, T}(cdims, shifts)
    end
    return ppe.coarse
end

function _cp_ppe_mark_fs_kernel!(active_out, free_surface_mask, Position, Density, InvDensity, ParticleType,
                                 CellStart, WallCellStart, CellID, gridarg, cell_overflow, SimKernel,
                                 m₀::T, fs_thresh::T, n_active::Int32, step, periodicity,
                                 ::Val{Partitioned}, ::Val{SphClip}, ::Val{FastMath}) where {T, Partitioned, SphClip, FastMath}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if (!Partitioned && Int32(ParticleType[i]) != Int32(Fluid)) ||
                 (free_surface_mask !== nothing && free_surface_mask[i] != UInt8(0))
        active_out[i] = UInt8(0)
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
        Vi = m₀ * _cp_inv_rho(InvDensity, Density, i, T)
        w_sum = Vi * Wᵢⱼ(SimKernel, zero(T))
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
                δ_dz = δ_ov; r_z² = zero(T); ok_dz = rel_ok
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
                            xij = SVector{D, T}(xq - Position[j])
                            r2 = dot(xij, xij)
                            if r2 <= H² && r2 > zero(T)
                                is_fluid_j = Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                                if is_fluid_j && free_surface_mask !== nothing && free_surface_mask[j] != UInt8(0)
                                    min_d2_fs = min(min_d2_fs, r2)
                                end
                                d = r2 * _cp_inv_d(r2, Val(FastMath))
                                w_sum += (m₀ * _cp_inv_rho(InvDensity, Density, j, T)) * Wᵢⱼ(SimKernel, d * h⁻¹)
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
                            if r2 <= H² && r2 > zero(T)
                                d = r2 * _cp_inv_d(r2, Val(FastMath))
                                w_sum += (m₀ * _cp_inv_rho(InvDensity, Density, widx, T)) * Wᵢⱼ(SimKernel, d * h⁻¹)
                            end
                            widx += Int32(1)
                        end
                    end
                end
            end
        end
        r_fs_lo = T(0.80) * H
        active_out[i] = ((free_surface_mask === nothing || min_d2_fs > r_fs_lo * r_fs_lo) && w_sum >= fs_thresh) ? UInt8(1) : UInt8(0)
    end
    return nothing
end

function _cp_ppe_zero_scalars_kernel!(scalars, step)
    _cp_step_active(step) || return nothing
    if thread_index() == Int32(1)
        @inbounds for s in Int32(1):Int32(8)
            scalars[s] = 0.0
        end
    end
    return nothing
end

function _cp_ppe_coarse_zero_kernel!(r_c, dp_c, d_c, cnt_c, off_c, scalars_c, fine_scalars, nc::Int32, step, ::Val{D}, ::Val{T}) where {D, T}
    _cp_step_active(step) || return nothing
    i = thread_index()
    if i == Int32(1)
        @inbounds for s in Int32(1):Int32(4)
            scalars_c[s] = 0.0
        end
        @inbounds for s in Int32(1):Int32(8)
            fine_scalars[s] = 0.0
        end
    end
    i > nc && return nothing
    nslots = D == 2 ? Int32(8) : Int32(26)
    @inbounds begin
        r_c[i] = zero(T)
        dp_c[i] = zero(T)
        d_c[i] = zero(T)
        cnt_c[i] = zero(T)
        for s in Int32(1):nslots
            off_c[i, s] = zero(T)
        end
    end
    return nothing
end

@inline function _cp_ppe_weight(SimKernel, q::T, xij::SVector{D, T}, d::T, inv_d::T, ViVj::T) where {D, T}
    # Morris-Cummins SPD scalar Laplacian edge weight: a_ij = 2 V_i V_j |∇W_ij| / d_ij
    if has_radial_gradient(SimKernel)
        return T(2) * ViVj * abs(radial_gradient_factor(SimKernel, q, d))
    end
    return T(2) * ViVj * abs(dot(∇Wᵢⱼ(SimKernel, q, xij, d), xij * inv_d)) * inv_d
end

function _cp_ppe_rhs_diag_kernel!(dp_out, r_out, d_out, active, scalars,
                                  r_c, d_c, cnt_c, off_c, cdims, shifts,
                                  Position, Density, InvDensity, Velocity, ParticleType,
                                  CellStart, WallCellStart, CellID, gridarg, cell_overflow, SimKernel,
                                  m₀::T, tau_fixed::T, inv_ell2::T, dt_scale::T, dt_fb::T, n_active::Int32, step, periodicity,
                                  ::Val{Partitioned}, ::Val{HasFS}, ::Val{SphClip},
                                  ::Val{FastMath}, ::Val{CoarseGrid}, WallRowMask = nothing) where {T, Partitioned, HasFS, SphClip, FastMath, CoarseGrid}
    _cp_step_active(step) || return nothing
    i = thread_index()
    D = length(eltype(Position))
    L = D * D
    q_local = 0.0
    cnt_local = 0.0
    if i <= n_active
        @inbounds begin
            is_act = if HasFS
                active[i] != UInt8(0)
            else
                Partitioned || Int32(ParticleType[i]) == Int32(Fluid)
            end
            if !is_act
                active[i] = UInt8(0)
                dp_out[i] = zero(T)
                r_out[i] = zero(T)
                d_out[i] = zero(T)
            else
                grid = load_grid(gridarg)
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
                dt = tau_fixed > zero(T) ? tau_fixed : (dt_scale * _cp_step_dt(step, dt_fb))
                inv_dt = dt > zero(T) ? inv(dt) : zero(T)
                n_img = _cp_periodic_shift_count(periodicity)

                xi = Position[i]
                Vi = m₀ * _cp_inv_rho(InvDensity, Density, i, T)
                Vi_m0 = Vi * m₀
                vi = Velocity[i]
                Bi = zero(SMatrix{D, D, T, L})
                J_raw = zero(SMatrix{D, D, T, L})
                J_visc = zero(SMatrix{D, D, T, L})
                div_sph = zero(T)
                Di = zero(T)
                c0 = CoarseGrid ? _cp_stencil_cell(CellID, i, Int32(1), grid, xi, inv_s) : Int32(0)
                WallStart = (Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
                cci = CoarseGrid ? _cp_coarse_coords(grid, c0, shifts, cdims) : ntuple(_ -> Int32(0), Val(D))
                Ci = CoarseGrid ? _cp_coarse_lin(cci, cdims) : Int32(0)
                dc_loc = zero(T)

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
                                    xij = SVector{D, T}(xq - Position[j])
                                r2 = dot(xij, xij)
                                if r2 <= H² && r2 > zero(T)
                                    inv_d = _cp_inv_d(r2, Val(FastMath))
                                    d = r2 * inv_d
                                    q = d * h⁻¹
                                    inv_ρj = _cp_inv_rho(InvDensity, Density, j, T)
                                    Vj = m₀ * inv_ρj
                                    dv = Velocity[j] - vi
                                    if has_radial_gradient(SimKernel)
                                        rf = radial_gradient_factor(SimKernel, q, d)
                                        g = rf * xij
                                    else
                                        g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                    end
                                    Bi += -Vj * (xij * g')
                                    J_raw += Vj * (dv * g')
                                    div_sph += Vj * dot(dv, g)
                                    is_fluid_j = Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                                    if is_fluid_j
                                        aij = _cp_ppe_weight(SimKernel, q, xij, d, inv_d, Vi_m0 * inv_ρj)
                                        Di += aij
                                        if CoarseGrid
                                            act_j = !HasFS || active[j] != UInt8(0)
                                            if act_j
                                                cj = _cp_stencil_cell(CellID, j, Int32(1), grid, Position[j], inv_s)
                                                slot = _cp_coarse_slot(cci, _cp_coarse_coords(grid, cj, shifts, cdims))
                                                if slot != Int32(0)
                                                    dc_loc += aij
                                                    lin_slot = Ci + (slot - Int32(1)) * Int32(size(off_c, 1))
                                                    _cp_atomic_add_val!(off_c, lin_slot, aij)
                                                end
                                            else
                                                dc_loc += aij
                                            end
                                        end
                                    end
                                end
                            end
                            j += Int32(1)
                        end
                    end
                end
                if WallStart !== nothing
                    if WallRowMask !== nothing && periodicity === nothing
                        wmask = WallRowMask[c]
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
                                xij = SVector{D, T}(xq - Position[widx])
                                r2 = dot(xij, xij)
                                if r2 <= H² && r2 > zero(T)
                                    inv_d = _cp_inv_d(r2, Val(FastMath))
                                    d = r2 * inv_d
                                    q = d * h⁻¹
                                    Vw = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                                    dv = Velocity[widx] - vi
                                    g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xij) : ∇Wᵢⱼ(SimKernel, q, xij, d)
                                    Bi += -Vw * (xij * g')
                                    J_raw += Vw * (dv * g')
                                    div_sph += Vw * dot(dv, g)
                                end
                                widx += Int32(1)
                            end
                        end
                    else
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
                                        Vw = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                                        dv = Velocity[widx] - vi
                                        g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xij) : ∇Wᵢⱼ(SimKernel, q, xij, d)
                                        Bi += -Vw * (xij * g')
                                        J_raw += Vw * (dv * g')
                                        div_sph += Vw * dot(dv, g)
                                    end
                                    widx += Int32(1)
                                end
                            end
                        end
                    end
                end
                end
                d_min = T(0.05) * Vi * (h⁻¹ * h⁻¹)
                if Di > d_min
                    okB, Binv = _safe_B_inv(Bi)
                    div_v = if okB
                        sum(Binv .* transpose(J_raw))
                    else
                        div_sph
                    end
                    qi = -(m₀ * inv_dt) * div_v
                    m_diag = Vi * inv_ell2
                    reg_sc = inv_ell2 > zero(T) ? zero(T) : (T === Float32 ? T(1e-5) : T(1e-8))
                    active[i] = UInt8(1)
                    dp_out[i] = zero(T)
                    r_out[i] = qi
                    d_out[i] = Di * (one(T) + reg_sc) + m_diag
                    q_local = Float64(qi)
                    cnt_local = 1.0
                    if CoarseGrid
                        _cp_atomic_add_val!(r_c, Ci, qi)
                        _cp_atomic_add_val!(cnt_c, Ci, one(T))
                        dc_tot = dc_loc + m_diag
                        if dc_tot > zero(T)
                            _cp_atomic_add_val!(d_c, Ci, dc_tot)
                        end
                    end
                else
                    active[i] = UInt8(0)
                    dp_out[i] = zero(T)
                    r_out[i] = zero(T)
                    d_out[i] = zero(T)
                end
            end
        end
    end
    _block_atomic_add2_f64!(scalars, Int32(5), q_local, Int32(6), cnt_local)
    return nothing
end

function _cp_ppe_coarse_init_kernel!(r_c, z_c, p_c, d_c, cnt_c, scalars_c, fine_scalars, nc::Int32, step,
                                     ::Val{T}, ::Val{PureNeumann}) where {T, PureNeumann}
    _cp_step_active(step) || return nothing
    i = thread_index()
    rz_local = 0.0
    if i <= nc
        @inbounds begin
            di = d_c[i]
            if di > zero(T)
                reg = T === Float32 ? T(1e-5) : T(1e-8)
                d_reg = di * (one(T) + reg)
                d_c[i] = d_reg
                ri = r_c[i]
                if PureNeumann
                    cnt_tot = fine_scalars[6]
                    q_mean = cnt_tot > 0.0 ? T(fine_scalars[5] / cnt_tot) : zero(T)
                    ri = ri - q_mean * cnt_c[i]
                    r_c[i] = ri
                end
                zi = ri / d_reg
                z_c[i] = zi
                p_c[i] = zi
                rz_local = Float64(ri * zi)
            else
                d_c[i] = zero(T)
                z_c[i] = zero(T)
                p_c[i] = zero(T)
            end
        end
    end
    _block_atomic_add_f64!(scalars_c, Int32(1), rz_local, Val(8))
    return nothing
end

function _cp_ppe_coarse_spmv_kernel!(Ap_c, p_c, d_c, off_c, scalars_c, cdims::NTuple{D, Int32}, nc::Int32,
                                     cur::Int32, nxt::Int32, step, ::Val{T}) where {D, T}
    _cp_step_active(step) || return nothing
    i = thread_index()
    if i == Int32(1)
        @inbounds scalars_c[Int32(1) + nxt] = 0.0
    end
    pAp_local = 0.0
    if i <= nc
        @inbounds begin
            di = d_c[i]
            if di > zero(T)
                pi = p_c[i]
                acc = di * pi
                idx0 = i - Int32(1)
                if D == 2
                    nx_c = cdims[1]; ny_c = cdims[2]
                    cx = idx0 % nx_c; cy = idx0 ÷ nx_c
                    slot = Int32(0)
                    for oy in Int32(-1):Int32(1), ox in Int32(-1):Int32(1)
                        (ox == Int32(0) && oy == Int32(0)) && continue
                        slot += Int32(1)
                        tx = cx + ox; ty = cy + oy
                        if tx >= Int32(0) && tx < nx_c && ty >= Int32(0) && ty < ny_c
                            w = off_c[i, slot]
                            if w > zero(T)
                                j = Int32(1) + tx + nx_c * ty
                                acc -= w * p_c[j]
                            end
                        end
                    end
                else
                    nx_c = cdims[1]; ny_c = cdims[2]; nz_c = cdims[3]
                    cx = idx0 % nx_c; tmp = idx0 ÷ nx_c; cy = tmp % ny_c; cz = tmp ÷ ny_c
                    slot = Int32(0)
                    for oz in Int32(-1):Int32(1), oy in Int32(-1):Int32(1), ox in Int32(-1):Int32(1)
                        (ox == Int32(0) && oy == Int32(0) && oz == Int32(0)) && continue
                        slot += Int32(1)
                        tx = cx + ox; ty = cy + oy; tz = cz + oz
                        if tx >= Int32(0) && tx < nx_c && ty >= Int32(0) && ty < ny_c && tz >= Int32(0) && tz < nz_c
                            w = off_c[i, slot]
                            if w > zero(T)
                                j = Int32(1) + tx + nx_c * (ty + ny_c * tz)
                                acc -= w * p_c[j]
                            end
                        end
                    end
                end
                Ap_c[i] = acc
                pAp_local = Float64(pi * acc)
            else
                Ap_c[i] = zero(T)
            end
        end
    end
    _block_atomic_add_f64!(scalars_c, Int32(3) + cur, pAp_local, Val(8))
    return nothing
end

function _cp_ppe_coarse_update_kernel!(dp_c, r_c, z_c, p_c, Ap_c, d_c, scalars_c, nc::Int32,
                                       cur::Int32, nxt::Int32, step, ::Val{T}, ::Val{IsLast} = Val(false)) where {T, IsLast}
    _cp_step_active(step) || return nothing
    i = thread_index()
    if IsLast
        if i <= nc
            @inbounds if d_c[i] > zero(T)
                rz_cur = scalars_c[Int32(1) + cur]
                pAp_cur = scalars_c[Int32(3) + cur]
                alpha = (pAp_cur > 1e-30 && rz_cur > 1e-30) ? T(rz_cur / pAp_cur) : zero(T)
                dp_c[i] = dp_c[i] + alpha * p_c[i]
            end
        end
        return nothing
    end
    if i == Int32(1)
        @inbounds scalars_c[Int32(3) + nxt] = 0.0
    end
    rz_local = 0.0
    if i <= nc
        @inbounds begin
            di = d_c[i]
            if di > zero(T)
                rz_cur = scalars_c[Int32(1) + cur]
                pAp_cur = scalars_c[Int32(3) + cur]
                alpha = (pAp_cur > 1e-30 && rz_cur > 1e-30) ? T(rz_cur / pAp_cur) : zero(T)
                dp_c[i] = dp_c[i] + alpha * p_c[i]
                ri = r_c[i] - alpha * Ap_c[i]
                zi = ri / di
                r_c[i] = ri
                z_c[i] = zi
                rz_local = Float64(ri * zi)
            end
        end
    end
    _block_atomic_add_f64!(scalars_c, Int32(1) + nxt, rz_local, Val(8))
    return nothing
end

function _cp_ppe_coarse_p_update_kernel!(p_c, z_c, d_c, scalars_c, nc::Int32,
                                         cur::Int32, nxt::Int32, step, ::Val{T}) where {T}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > nc && return nothing
    @inbounds if d_c[i] > zero(T)
        rz_cur = scalars_c[Int32(1) + cur]
        rz_nxt = scalars_c[Int32(1) + nxt]
        beta_cg = (rz_cur > 1e-30 && rz_nxt > 1e-30) ? T(rz_nxt / rz_cur) : zero(T)
        p_c[i] = z_c[i] + beta_cg * p_c[i]
    end
    return nothing
end

# Multi-block cooperative coarse-grid PPE PCG solver: runs init + all coarse PCG
# iterations in ONE kernel launch across all SMs using hardware grid synchronization
# (CUDA.CG.sync). Eliminates ~84 tiny kernel launches per step (including on skipped
# ppe_every steps) and exits early once coarse residual drops below tol_sq * rz0.
function _cp_ppe_coarse_coop_solve_kernel!(dp_c, r_c, z_c, p_c, Ap_c, d_c, cnt_c, off_c,
                                           scalars_c, fine_scalars, cdims::NTuple{D, Int32}, nc::Int32,
                                           coarse_iters::Int32, step, ::Val{T}, ::Val{PureNeumann}) where {D, T, PureNeumann}
    _cp_step_active(step) || return nothing
    g = CUDA.CG.this_grid()
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x

    # Register-resident 2D fast path when every coarse cell maps to its own resident thread (nc <= stride):
    # keeps off_c[i, 1..8], di, inv_di, ri, zi, dpi, pi, qi, wi in registers across all iterations and
    # uses Chronopoulos-Gear PCG (2 grid syncs/iter instead of 3) with early exit at 1e-6 * gamma0.
    if D == 2 && nc <= stride
        nx_c = cdims[1]; ny_c = cdims[2]
        reg = T === Float32 ? T(1e-5) : T(1e-8)
        active_i = false
        di = zero(T); inv_di = zero(T); ri = zero(T); zi = zero(T); dpi = zero(T)
        w1 = zero(T); w2 = zero(T); w3 = zero(T); w4 = zero(T)
        w5 = zero(T); w6 = zero(T); w7 = zero(T); w8 = zero(T)
        @inbounds if tid <= nc
            di_raw = d_c[tid]
            if di_raw > zero(T)
                active_i = true
                di = di_raw * (one(T) + reg)
                inv_di = inv(di)
                ri = r_c[tid]
                if PureNeumann
                    cnt_tot = fine_scalars[6]
                    q_mean = cnt_tot > 0.0 ? T(fine_scalars[5] / cnt_tot) : zero(T)
                    ri = ri - q_mean * cnt_c[tid]
                end
                zi = ri * inv_di
                dpi = dp_c[tid]
                p_c[tid] = zi
                idx0 = tid - Int32(1)
                cx = idx0 % nx_c; cy = idx0 ÷ nx_c
                has_xm = cx > Int32(0); has_xp = cx + Int32(1) < nx_c
                has_ym = cy > Int32(0); has_yp = cy + Int32(1) < ny_c
                w1 = (has_xm & has_ym) ? off_c[tid, Int32(1)] : zero(T)
                w2 = has_ym            ? off_c[tid, Int32(2)] : zero(T)
                w3 = (has_xp & has_ym) ? off_c[tid, Int32(3)] : zero(T)
                w4 = has_xm            ? off_c[tid, Int32(4)] : zero(T)
                w5 = has_xp            ? off_c[tid, Int32(5)] : zero(T)
                w6 = (has_xm & has_yp) ? off_c[tid, Int32(6)] : zero(T)
                w7 = has_yp            ? off_c[tid, Int32(7)] : zero(T)
                w8 = (has_xp & has_yp) ? off_c[tid, Int32(8)] : zero(T)
            else
                p_c[tid] = zero(T)
            end
        end
        CUDA.CG.sync(g)

        wi = zero(T)
        gamma_local = 0.0
        delta_local = 0.0
        @inbounds if active_i
            wi = di * zi
            w1 > zero(T) && (wi -= w1 * p_c[tid - nx_c - Int32(1)])
            w2 > zero(T) && (wi -= w2 * p_c[tid - nx_c])
            w3 > zero(T) && (wi -= w3 * p_c[tid - nx_c + Int32(1)])
            w4 > zero(T) && (wi -= w4 * p_c[tid - Int32(1)])
            w5 > zero(T) && (wi -= w5 * p_c[tid + Int32(1)])
            w6 > zero(T) && (wi -= w6 * p_c[tid + nx_c - Int32(1)])
            w7 > zero(T) && (wi -= w7 * p_c[tid + nx_c])
            w8 > zero(T) && (wi -= w8 * p_c[tid + nx_c + Int32(1)])
            gamma_local = Float64(ri * zi)
            delta_local = Float64(zi * wi)
        end
        _block_atomic_add2_f64!(scalars_c, Int32(1), gamma_local, Int32(3), delta_local, Val(4))
        CUDA.CG.sync(g)

        gamma0 = @inbounds scalars_c[Int32(1)]
        delta_cur = @inbounds scalars_c[Int32(3)]
        (gamma0 > 1e-30 && delta_cur > 1e-30) || return nothing

        gamma_cur = gamma0
        gamma_prev = 0.0
        alpha_prev = 0.0
        pi = zero(T)
        qi = zero(T)
        tol_gamma = 1e-6 * gamma0

        for ck in Int32(1):coarse_iters
            nxt = ck & Int32(1)
            if ck == Int32(1)
                beta = zero(T)
                denom = delta_cur
            else
                beta_f = gamma_cur / gamma_prev
                beta = T(beta_f)
                denom = delta_cur - (beta_f * gamma_cur) / alpha_prev
            end
            denom > 1e-30 || break
            alpha_f = gamma_cur / denom
            alpha = T(alpha_f)
            if active_i
                pi = zi + beta * pi
                dpi = dpi + alpha * pi
            end
            ck == coarse_iters && break
            if tid == Int32(1)
                @inbounds scalars_c[Int32(1) + nxt] = 0.0
                @inbounds scalars_c[Int32(3) + nxt] = 0.0
            end
            if active_i
                qi = wi + beta * qi
                ri = ri - alpha * qi
                zi = ri * inv_di
                @inbounds p_c[tid] = zi
            end
            CUDA.CG.sync(g)

            gamma_local = 0.0
            delta_local = 0.0
            @inbounds if active_i
                wi = di * zi
                w1 > zero(T) && (wi -= w1 * p_c[tid - nx_c - Int32(1)])
                w2 > zero(T) && (wi -= w2 * p_c[tid - nx_c])
                w3 > zero(T) && (wi -= w3 * p_c[tid - nx_c + Int32(1)])
                w4 > zero(T) && (wi -= w4 * p_c[tid - Int32(1)])
                w5 > zero(T) && (wi -= w5 * p_c[tid + Int32(1)])
                w6 > zero(T) && (wi -= w6 * p_c[tid + nx_c - Int32(1)])
                w7 > zero(T) && (wi -= w7 * p_c[tid + nx_c])
                w8 > zero(T) && (wi -= w8 * p_c[tid + nx_c + Int32(1)])
                gamma_local = Float64(ri * zi)
                delta_local = Float64(zi * wi)
            end
            _block_atomic_add2_f64!(scalars_c, Int32(1) + nxt, gamma_local, Int32(3) + nxt, delta_local, Val(4))
            CUDA.CG.sync(g)

            gamma_prev = gamma_cur
            alpha_prev = alpha_f
            gamma_cur = @inbounds scalars_c[Int32(1) + nxt]
            delta_cur = @inbounds scalars_c[Int32(3) + nxt]
            (gamma_cur > tol_gamma && delta_cur > 1e-30) || break
        end
        if active_i
            @inbounds dp_c[tid] = dpi
        end
        return nothing
    end

    # 1) Coarse init: regularize diagonal, subtract Neumann mean if needed, build z_c = p_c = r_c / d_c.
    rz_local = 0.0
    i = tid
    @inbounds while i <= nc
        di = d_c[i]
        if di > zero(T)
            reg = T === Float32 ? T(1e-5) : T(1e-8)
            d_reg = di * (one(T) + reg)
            d_c[i] = d_reg
            ri = r_c[i]
            if PureNeumann
                cnt_tot = fine_scalars[6]
                q_mean = cnt_tot > 0.0 ? T(fine_scalars[5] / cnt_tot) : zero(T)
                ri = ri - q_mean * cnt_c[i]
                r_c[i] = ri
            end
            zi = ri / d_reg
            z_c[i] = zi
            p_c[i] = zi
            rz_local += Float64(ri * zi)
        else
            d_c[i] = zero(T)
            z_c[i] = zero(T)
            p_c[i] = zero(T)
        end
        i += stride
    end
    _block_atomic_add_f64!(scalars_c, Int32(1), rz_local, Val(4))
    CUDA.CG.sync(g)

    rz0 = @inbounds scalars_c[Int32(1)]
    rz0 > 1e-30 || return nothing
    tol_rz = 1e-6 * rz0

    # 2) Coarse PCG loop across all SMs with on-chip grid barriers (exact match to multi-kernel solve).
    for ck in Int32(1):coarse_iters
        cur = (ck - Int32(1)) & Int32(1)
        nxt = ck & Int32(1)
        rz_cur = @inbounds scalars_c[Int32(1) + cur]
        rz_cur > 1e-30 || break
        if tid == Int32(1)
            @inbounds scalars_c[Int32(1) + nxt] = 0.0
        end
        pAp_local = 0.0
        i = tid
        @inbounds while i <= nc
            di = d_c[i]
            if di > zero(T)
                pi = p_c[i]
                acc = di * pi
                idx0 = i - Int32(1)
                if D == 2
                    nx_c = cdims[1]; ny_c = cdims[2]
                    cx = idx0 % nx_c; cy = idx0 ÷ nx_c
                    slot = Int32(0)
                    for oy in Int32(-1):Int32(1), ox in Int32(-1):Int32(1)
                        (ox == Int32(0) && oy == Int32(0)) && continue
                        slot += Int32(1)
                        tx = cx + ox; ty = cy + oy
                        if tx >= Int32(0) && tx < nx_c && ty >= Int32(0) && ty < ny_c
                            w = off_c[i, slot]
                            if w > zero(T)
                                j = Int32(1) + tx + nx_c * ty
                                acc -= w * p_c[j]
                            end
                        end
                    end
                else
                    nx_c = cdims[1]; ny_c = cdims[2]; nz_c = cdims[3]
                    cx = idx0 % nx_c; tmp = idx0 ÷ nx_c; cy = tmp % ny_c; cz = tmp ÷ ny_c
                    slot = Int32(0)
                    for oz in Int32(-1):Int32(1), oy in Int32(-1):Int32(1), ox in Int32(-1):Int32(1)
                        (ox == Int32(0) && oy == Int32(0) && oz == Int32(0)) && continue
                        slot += Int32(1)
                        tx = cx + ox; ty = cy + oy; tz = cz + oz
                        if tx >= Int32(0) && tx < nx_c && ty >= Int32(0) && ty < ny_c && tz >= Int32(0) && tz < nz_c
                            w = off_c[i, slot]
                            if w > zero(T)
                                j = Int32(1) + tx + nx_c * (ty + ny_c * tz)
                                acc -= w * p_c[j]
                            end
                        end
                    end
                end
                Ap_c[i] = acc
                pAp_local += Float64(pi * acc)
            else
                Ap_c[i] = zero(T)
            end
            i += stride
        end
        _block_atomic_add_f64!(scalars_c, Int32(3) + cur, pAp_local, Val(4))
        CUDA.CG.sync(g)

        pAp_cur = @inbounds scalars_c[Int32(3) + cur]
        alpha = pAp_cur > 1e-30 ? T(rz_cur / pAp_cur) : zero(T)
        if ck == coarse_iters
            i = tid
            @inbounds while i <= nc
                if d_c[i] > zero(T)
                    dp_c[i] = dp_c[i] + alpha * p_c[i]
                end
                i += stride
            end
            break
        end
        if tid == Int32(1)
            @inbounds scalars_c[Int32(3) + nxt] = 0.0
        end
        rz_next_local = 0.0
        i = tid
        @inbounds while i <= nc
            di = d_c[i]
            if di > zero(T)
                dp_c[i] = dp_c[i] + alpha * p_c[i]
                ri = r_c[i] - alpha * Ap_c[i]
                zi = ri / di
                r_c[i] = ri
                z_c[i] = zi
                rz_next_local += Float64(ri * zi)
            end
            i += stride
        end
        _block_atomic_add_f64!(scalars_c, Int32(1) + nxt, rz_next_local, Val(4))
        CUDA.CG.sync(g)

        rz_nxt = @inbounds scalars_c[Int32(1) + nxt]
        rz_nxt > tol_rz || break
        beta_cg = T(rz_nxt / rz_cur)
        i = tid
        @inbounds while i <= nc
            if d_c[i] > zero(T)
                p_c[i] = z_c[i] + beta_cg * p_c[i]
            end
            i += stride
        end
        CUDA.CG.sync(g)
    end
    return nothing
end

function _cp_ppe_coarse_prolong_kernel!(dp_fine, p_fine, r_fine, dp_c, active, fine_scalars,
                                        Position, Density, InvDensity, CellID, gridarg, SimKernel, cdims, shifts, n_active::Int32, step,
                                        ::Val{T}, ::Val{PureNeumann}) where {T, PureNeumann}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if active[i] != UInt8(0)
        grid = load_grid(gridarg)
        TP = eltype(eltype(Position))
        inv_s = bin_scale(grid, TP(SimKernel.H⁻¹))
        c = _cp_stencil_cell(CellID, i, Int32(1), grid, Position[i], inv_s)
        Ci = _cp_coarse_lin(_cp_coarse_coords(grid, c, shifts, cdims), cdims)
        val = dp_c[Ci]
        dp_fine[i] = val
        # Pre-scale p_fine[i] = inv_rho[i] * val so _cp_ppe_spmv_kernel! never loads InvDensity[j] or active[j].
        p_fine[i] = val * _cp_inv_rho(InvDensity, Density, i, T)
        if PureNeumann
            cnt_tot = fine_scalars[6]
            q_mean = cnt_tot > 0.0 ? T(fine_scalars[5] / cnt_tot) : zero(T)
            r_fine[i] = r_fine[i] - q_mean
        end
    else
        dp_fine[i] = zero(T)
        p_fine[i] = zero(T)
    end
    return nothing
end

function _cp_ppe_fine_init_kernel!(r_io, p_out, Ap_in, d_in, active, scalars,
                                   Density, InvDensity, n_active::Int32, step,
                                   ::Val{T}, ::Val{PureNeumann}, ::Val{FromCoarse}) where {T, PureNeumann, FromCoarse}
    _cp_step_active(step) || return nothing
    i = thread_index()
    rz_local = 0.0
    if i <= n_active
        @inbounds if active[i] != UInt8(0) && d_in[i] > zero(T)
            ri = if FromCoarse
                r_io[i] - Ap_in[i]
            elseif PureNeumann
                cnt_tot = scalars[6]
                q_mean = cnt_tot > 0.0 ? T(scalars[5] / cnt_tot) : zero(T)
                r_io[i] - q_mean
            else
                r_io[i]
            end
            r_io[i] = ri
            zi = ri / d_in[i]
            p_out[i] = zi * _cp_inv_rho(InvDensity, Density, i, T)
            rz_local = Float64(ri * zi)
        else
            p_out[i] = zero(T)
        end
    end
    _block_atomic_add_f64!(scalars, Int32(1), rz_local, Val(8))
    return nothing
end

function _cp_ppe_spmv_kernel!(Ap_out, p_in, d_in, active, scalars,
                              Position, Density, InvDensity, ParticleType,
                              CellStart, CellID, gridarg, cell_overflow, SimKernel,
                              m₀::T, n_active::Int32, cur::Int32, nxt::Int32, step, periodicity,
                              ::Val{Partitioned}, ::Val{SphClip}, ::Val{FastMath}) where {T, Partitioned, SphClip, FastMath}
    _cp_step_active(step) || return nothing
    i = thread_index()
    if i == Int32(1)
        @inbounds scalars[Int32(1) + nxt] = 0.0
    end
    D = length(eltype(Position))
    pAp_local = 0.0
    if i <= n_active
        @inbounds if active[i] == UInt8(0)
            Ap_out[i] = zero(T)
        else
            grid = load_grid(gridarg)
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
            xi = Position[i]
            Vi_m0 = (m₀ * _cp_inv_rho(InvDensity, Density, i, T)) * m₀
            # p_in stores pre-scaled inv_rho[j] * p[j] (zero for inactive j); recover unscaled pi once.
            pi = p_in[i] * Density[i]
            hoist_wend_ppe = SimKernel isa SPHKernelInstance{<:WendlandC2}
            acc = hoist_wend_ppe ? zero(T) : (d_in[i] * pi)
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
                        if use_clip
                            dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                            dx_lo > dx_hi && continue
                            jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                        else
                            jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                        end
                        j = jlo
                        while j <= jhi
                            if j != i && (Partitioned || Int32(ParticleType[j]) == Int32(Fluid))
                                xij = SVector{D, T}(xq - Position[j])
                                r2 = dot(xij, xij)
                                if r2 <= H² && r2 > zero(T)
                                    if hoist_wend_ppe
                                        u = T(2) - CUDA.sqrt(r2) * h⁻¹
                                        acc += (u * u * u) * p_in[j]
                                    else
                                        inv_d = _cp_inv_d(r2, Val(FastMath))
                                        d = r2 * inv_d
                                        aij = _cp_ppe_weight(SimKernel, d * h⁻¹, xij, d, inv_d, Vi_m0)
                                        acc -= aij * p_in[j]
                                    end
                                end
                            end
                            j += Int32(1)
                        end
                    end
                end
            end
            if hoist_wend_ppe
                acc = d_in[i] * pi - (T(2) * Vi_m0 * abs(SimKernel.αD_grad)) * acc
            end
            Ap_out[i] = acc
            pAp_local = Float64(pi * acc)
        end
    end
    _block_atomic_add_f64!(scalars, Int32(3) + cur, pAp_local)
    return nothing
end

function _cp_ppe_update_kernel!(dp, r, p, Ap_z, d_in, active, scalars,
                                Density, InvDensity, n_active::Int32,
                                cur::Int32, nxt::Int32, step, ::Val{T}, ::Val{IsLast} = Val(false),
                                ::Val{PureNeumann} = Val(false)) where {T, IsLast, PureNeumann}
    _cp_step_active(step) || return nothing
    i = thread_index()
    if IsLast
        sum_w_dp = 0.0
        sum_w = 0.0
        if i <= n_active
            @inbounds if active[i] != UInt8(0)
                dp_new = dp[i]
                if d_in[i] > zero(T)
                    rz_cur = scalars[Int32(1) + cur]
                    pAp_cur = scalars[Int32(3) + cur]
                    alpha = (pAp_cur > 1e-30 && rz_cur > 1e-30) ? T(rz_cur / pAp_cur) : zero(T)
                    dp_new = dp_new + alpha * (p[i] * Density[i])
                    dp[i] = dp_new
                end
                if PureNeumann
                    inv_ρ = Float64(_cp_inv_rho(InvDensity, Density, i, T))
                    w = inv_ρ * inv_ρ
                    sum_w_dp = w * Float64(dp_new)
                    sum_w = w
                end
            end
        end
        if PureNeumann
            _block_atomic_add2_f64!(scalars, Int32(7), sum_w_dp, Int32(8), sum_w, Val(8))
        end
        return nothing
    end
    if i == Int32(1)
        @inbounds scalars[Int32(3) + nxt] = 0.0
    end
    rz_local = 0.0
    if i <= n_active
        @inbounds if active[i] != UInt8(0) && d_in[i] > zero(T)
            rz_cur = scalars[Int32(1) + cur]
            pAp_cur = scalars[Int32(3) + cur]
            alpha = (pAp_cur > 1e-30 && rz_cur > 1e-30) ? T(rz_cur / pAp_cur) : zero(T)
            dp[i] = dp[i] + alpha * (p[i] * Density[i])
            ri = r[i] - alpha * Ap_z[i]
            zi = ri / d_in[i]
            r[i] = ri
            Ap_z[i] = zi
            rz_local = Float64(ri * zi)
        end
    end
    _block_atomic_add_f64!(scalars, Int32(1) + nxt, rz_local, Val(8))
    return nothing
end

function _cp_ppe_p_update_kernel!(p, z, active, scalars, Density, InvDensity, n_active::Int32,
                                  cur::Int32, nxt::Int32, step, ::Val{T}) where {T}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if active[i] != UInt8(0)
        rz_cur = scalars[Int32(1) + cur]
        rz_nxt = scalars[Int32(1) + nxt]
        beta_cg = (rz_cur > 1e-30 && rz_nxt > 1e-30) ? T(rz_nxt / rz_cur) : zero(T)
        p[i] = z[i] * _cp_inv_rho(InvDensity, Density, i, T) + beta_cg * p[i]
    end
    return nothing
end

@inline function _cp_ppe_spmv_row(i::Int32, p_in, d_in, Position, Density, InvDensity, ParticleType,
                                  CellStart, CellID, grid, cell_overflow, SimKernel,
                                  m₀::T, periodicity, ::Val{Partitioned}, ::Val{SphClip}, ::Val{FastMath}) where {T, Partitioned, SphClip, FastMath}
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
        Vi_m0 = (m₀ * _cp_inv_rho(InvDensity, Density, i, T)) * m₀
        pi = p_in[i] * Density[i]
        hoist_wend_ppe = SimKernel isa SPHKernelInstance{<:WendlandC2}
        acc = hoist_wend_ppe ? zero(T) : (d_in[i] * pi)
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
                    if use_clip
                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    end
                    j = jlo
                    while j <= jhi
                        if j != i && (Partitioned || Int32(ParticleType[j]) == Int32(Fluid))
                            xij = SVector{D, T}(xq - Position[j])
                            r2 = dot(xij, xij)
                            if r2 <= H² && r2 > zero(T)
                                if hoist_wend_ppe
                                    u = T(2) - CUDA.sqrt(r2) * h⁻¹
                                    acc += (u * u * u) * p_in[j]
                                else
                                    inv_d = _cp_inv_d(r2, Val(FastMath))
                                    d = r2 * inv_d
                                    aij = _cp_ppe_weight(SimKernel, d * h⁻¹, xij, d, inv_d, Vi_m0)
                                    acc -= aij * p_in[j]
                                end
                            end
                        end
                        j += Int32(1)
                    end
                end
            end
        end
        if hoist_wend_ppe
            acc = d_in[i] * pi - (T(2) * Vi_m0 * abs(SimKernel.αD_grad)) * acc
        end
        return pi, acc
    end
end

# Cooperative persistent fine-grid Helmholtz PPE PCG solver:
# fuses coarse prolongation + residual refresh + fine_init + all fine_iters PCG sweeps +
# PureNeumann mean reduction into ONE cooperative kernel launch across all SMs.
function _cp_ppe_fine_coop_solve_kernel!(dp, r, p, Ap, d_in, active, scalars,
                                         dp_c, cdims, shifts,
                                         Position, Density, InvDensity, ParticleType,
                                         CellStart, CellID, gridarg, cell_overflow, SimKernel,
                                         m₀::T, n_active::Int32, fine_iters::Int32, step, periodicity,
                                         ::Val{Partitioned}, ::Val{SphClip}, ::Val{FastMath},
                                         ::Val{FromCoarse}, ::Val{SolveNeumann}, ::Val{PureNeumann}) where {T, Partitioned, SphClip, FastMath, FromCoarse, SolveNeumann, PureNeumann}
    _cp_step_active(step) || return nothing
    g = CUDA.CG.this_grid()
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    grid = load_grid(gridarg)
    TP = eltype(eltype(Position))

    # 1) Prolongation + residual refresh + fine init
    if FromCoarse
        inv_s = bin_scale(grid, TP(SimKernel.H⁻¹))
        q_mean = zero(T)
        if SolveNeumann
            cnt_tot = @inbounds scalars[6]
            q_mean = cnt_tot > 0.0 ? T(@inbounds(scalars[5]) / cnt_tot) : zero(T)
        end
        i = tid
        @inbounds while i <= n_active
            if active[i] != UInt8(0)
                c = _cp_stencil_cell(CellID, i, Int32(1), grid, Position[i], inv_s)
                Ci = _cp_coarse_lin(_cp_coarse_coords(grid, c, shifts, cdims), cdims)
                val = dp_c[Ci]
                dp[i] = val
                p[i] = val * _cp_inv_rho(InvDensity, Density, i, T)
                if SolveNeumann
                    r[i] = r[i] - q_mean
                end
            else
                dp[i] = zero(T)
                p[i] = zero(T)
            end
            i += stride
        end
        if fine_iters == Int32(0)
            if PureNeumann
                sum_w_dp = 0.0
                sum_w = 0.0
                i = tid
                @inbounds while i <= n_active
                    if active[i] != UInt8(0)
                        inv_ρ = Float64(_cp_inv_rho(InvDensity, Density, i, T))
                        w = inv_ρ * inv_ρ
                        sum_w_dp += w * Float64(dp[i])
                        sum_w += w
                    end
                    i += stride
                end
                _block_atomic_add2_f64!(scalars, Int32(7), sum_w_dp, Int32(8), sum_w, Val(4))
            end
            return nothing
        end
        if tid == Int32(1)
            @inbounds scalars[Int32(1)] = 0.0
            @inbounds scalars[Int32(3)] = 0.0
        end
        CUDA.CG.sync(g)

        # Refresh fine residual r <- r - L(P dp_c) and build scaled initial search direction in Ap.
        rz_local = 0.0
        i = tid
        @inbounds while i <= n_active
            if active[i] != UInt8(0) && d_in[i] > zero(T)
                _, acc = _cp_ppe_spmv_row(i, p, d_in, Position, Density, InvDensity, ParticleType,
                    CellStart, CellID, grid, cell_overflow, SimKernel, m₀, periodicity,
                    Val(Partitioned), Val(SphClip), Val(FastMath))
                ri = r[i] - acc
                r[i] = ri
                zi = ri / d_in[i]
                Ap[i] = zi * _cp_inv_rho(InvDensity, Density, i, T)
                rz_local += Float64(ri * zi)
            else
                Ap[i] = zero(T)
            end
            i += stride
        end
        _block_atomic_add_f64!(scalars, Int32(1), rz_local, Val(4))
        CUDA.CG.sync(g)

        i = tid
        @inbounds while i <= n_active
            p[i] = Ap[i]
            i += stride
        end
        CUDA.CG.sync(g)
    else
        if tid == Int32(1)
            @inbounds scalars[Int32(1)] = 0.0
            @inbounds scalars[Int32(3)] = 0.0
        end
        q_mean = zero(T)
        if SolveNeumann
            cnt_tot = @inbounds scalars[6]
            q_mean = cnt_tot > 0.0 ? T(@inbounds(scalars[5]) / cnt_tot) : zero(T)
        end
        rz_local = 0.0
        i = tid
        @inbounds while i <= n_active
            if active[i] != UInt8(0) && d_in[i] > zero(T)
                ri = SolveNeumann ? (r[i] - q_mean) : r[i]
                r[i] = ri
                zi = ri / d_in[i]
                p[i] = zi * _cp_inv_rho(InvDensity, Density, i, T)
                rz_local += Float64(ri * zi)
            else
                p[i] = zero(T)
            end
            i += stride
        end
        _block_atomic_add_f64!(scalars, Int32(1), rz_local, Val(4))
        CUDA.CG.sync(g)
    end

    # 2) Fine PCG loop
    for k in Int32(1):fine_iters
        cur = (k - Int32(1)) & Int32(1)
        nxt = k & Int32(1)
        if tid == Int32(1)
            @inbounds scalars[Int32(1) + nxt] = 0.0
        end
        pAp_local = 0.0
        i = tid
        @inbounds while i <= n_active
            if active[i] != UInt8(0)
                pi, acc = _cp_ppe_spmv_row(i, p, d_in, Position, Density, InvDensity, ParticleType,
                    CellStart, CellID, grid, cell_overflow, SimKernel, m₀, periodicity,
                    Val(Partitioned), Val(SphClip), Val(FastMath))
                if k < fine_iters
                    Ap[i] = acc
                end
                pAp_local += Float64(pi * acc)
            elseif k < fine_iters
                Ap[i] = zero(T)
            end
            i += stride
        end
        _block_atomic_add_f64!(scalars, Int32(3) + cur, pAp_local, Val(4))
        CUDA.CG.sync(g)

        rz_cur = @inbounds scalars[Int32(1) + cur]
        pAp_cur = @inbounds scalars[Int32(3) + cur]
        alpha = (pAp_cur > 1e-30 && rz_cur > 1e-30) ? T(rz_cur / pAp_cur) : zero(T)

        if k == fine_iters
            sum_w_dp = 0.0
            sum_w = 0.0
            i = tid
            @inbounds while i <= n_active
                if active[i] != UInt8(0)
                    dp_new = dp[i]
                    if d_in[i] > zero(T)
                        dp_new = dp_new + alpha * (p[i] * Density[i])
                        dp[i] = dp_new
                    end
                    if PureNeumann
                        inv_ρ = Float64(_cp_inv_rho(InvDensity, Density, i, T))
                        w = inv_ρ * inv_ρ
                        sum_w_dp += w * Float64(dp_new)
                        sum_w += w
                    end
                end
                i += stride
            end
            if PureNeumann
                _block_atomic_add2_f64!(scalars, Int32(7), sum_w_dp, Int32(8), sum_w, Val(4))
            end
            break
        end

        if tid == Int32(1)
            @inbounds scalars[Int32(3) + nxt] = 0.0
        end
        rz_local = 0.0
        i = tid
        @inbounds while i <= n_active
            if active[i] != UInt8(0) && d_in[i] > zero(T)
                dp[i] = dp[i] + alpha * (p[i] * Density[i])
                ri = r[i] - alpha * Ap[i]
                zi = ri / d_in[i]
                r[i] = ri
                Ap[i] = zi
                rz_local += Float64(ri * zi)
            end
            i += stride
        end
        _block_atomic_add_f64!(scalars, Int32(1) + nxt, rz_local, Val(4))
        CUDA.CG.sync(g)

        rz_nxt = @inbounds scalars[Int32(1) + nxt]
        beta_cg = (rz_cur > 1e-30 && rz_nxt > 1e-30) ? T(rz_nxt / rz_cur) : zero(T)
        i = tid
        @inbounds while i <= n_active
            if active[i] != UInt8(0)
                p[i] = Ap[i] * _cp_inv_rho(InvDensity, Density, i, T) + beta_cg * p[i]
            end
            i += stride
        end
        CUDA.CG.sync(g)
    end
    return nothing
end

function _cp_ppe_mean_kernel!(dp, Density, InvDensity, active, scalars, n_active::Int32, step, ::Val{T}) where {T}
    _cp_step_active(step) || return nothing
    i = thread_index()
    sum_w_dp = 0.0
    sum_w = 0.0
    if i <= n_active
        @inbounds if active[i] != UInt8(0)
            inv_ρ = Float64(_cp_inv_rho(InvDensity, Density, i, T))
            w = inv_ρ * inv_ρ
            sum_w_dp = w * Float64(dp[i])
            sum_w = w
        end
    end
    _block_atomic_add2_f64!(scalars, Int32(7), sum_w_dp, Int32(8), sum_w, Val(8))
    return nothing
end

@inline function _cp_helmholtz_gains(omega::T, step_ratio::T, ::Val{Critical}) where {T, Critical}
    density_gain = min(one(T), omega * step_ratio)
    if Critical
        # In the linearized acoustic equations at k*ell = 1, the density
        # feedback raises the squared frequency by (1 + omega/2). Normalize
        # the velocity damping so the modal damping ratio is omega/2.
        velocity_gain = min(one(T), T(2) * omega * sqrt(one(T) + omega / T(2)) * step_ratio)
        return density_gain, velocity_gain
    end
    return density_gain, density_gain
end

# Exact ISPH 1st-order renormalized difference velocity projection:
#   Δv_i = -ω (Δt / ρ_i) B_i^{-1} ∑_{j ∈ Fluid} V_j (δp_j - δp_i) ∇_i W_ij
# Homogeneous Neumann δp_w = δp_i at solid/moving walls removes wall terms from
# the pressure-difference gradient. With consistent SalihBC, complete the corresponding
# normal moment so an affine tangential pressure correction remains consistent.
function _cp_ppe_apply_kernel!(Velocity, drho_out, dp, active, scalars,
                               Position, Density, InvDensity, ParticleType,
                               CellStart, WallCellStart, CellID, boundary_data, gridarg, cell_overflow, SimKernel,
                               m₀::T, c₀::T, ρ₀::T, omega::T, tau_fixed::T, dt_scale::T, dt_fb::T, n_active::Int32, step, periodicity,
                               ::Val{Partitioned}, ::Val{PureNeumann}, ::Val{SphClip}, ::Val{FastMath},
                               ::Val{ConsistentWall}, WallRowMask = nothing) where {T, Partitioned, PureNeumann, SphClip, FastMath, ConsistentWall}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if active[i] == UInt8(0)
        drho_out[i] = zero(T)
        return nothing
    end
    grid = load_grid(gridarg)
    D = length(eltype(Position))
    L = D * D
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
        dt_step = dt_scale * _cp_step_dt(step, dt_fb)
        use_helm = tau_fixed > zero(T)
        dt = use_helm ? tau_fixed : dt_step
        # Retain the existing density feedback and use the normalized
        # velocity gain for SalihBC. Unscreened Poisson uses the same gain
        # for both fields as before.
        density_gain, velocity_gain = if use_helm
            _cp_helmholtz_gains(omega, dt_step / tau_fixed, Val(ConsistentWall))
        else
            gain = min(one(T), omega)
            gain, gain
        end
        dp_mean = (PureNeumann && scalars[8] > 0.0) ? T(scalars[7] / scalars[8]) : zero(T)
        dpi = dp[i] - dp_mean
        xi = Position[i]
        inv_ρi = _cp_inv_rho(InvDensity, Density, i, T)
        gp_diff = zero(SVector{D, T})
        Bi = zero(SMatrix{D, D, T, L})
        WallStart = (Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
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
                            xij = SVector{D, T}(xq - Position[j])
                            r2 = dot(xij, xij)
                            if r2 <= H² && r2 > zero(T)
                                inv_d = _cp_inv_d(r2, Val(FastMath))
                                d = r2 * inv_d
                                q = d * h⁻¹
                                Vj = m₀ * _cp_inv_rho(InvDensity, Density, j, T)
                                g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xij) : ∇Wᵢⱼ(SimKernel, q, xij, d)
                                is_fluid_j = Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                                if is_fluid_j
                                    Bi += -Vj * (xij * g')
                                    dpj = active[j] != UInt8(0) ? (dp[j] - dp_mean) : zero(T)
                                    gp_diff += (Vj * (dpj - dpi)) * g
                                elseif ConsistentWall
                                    Bi += _cp_neumann_wall_moment(boundary_data, j, xij, g, Vj)
                                else
                                    Bi += -Vj * (xij * g')
                                end
                            end
                        end
                        j += Int32(1)
                    end
                end
            end
            if WallStart !== nothing
                if WallRowMask !== nothing && periodicity === nothing
                    wmask = WallRowMask[c]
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
                            xij = SVector{D, T}(xq - Position[widx])
                            r2 = dot(xij, xij)
                            if r2 <= H² && r2 > zero(T)
                                inv_d = _cp_inv_d(r2, Val(FastMath))
                                d = r2 * inv_d
                                q = d * h⁻¹
                                Vw = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                                g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xij) : ∇Wᵢⱼ(SimKernel, q, xij, d)
                                Bi += ConsistentWall ? _cp_neumann_wall_moment(boundary_data, widx, xij, g, Vw) :
                                    -Vw * (xij * g')
                            end
                            widx += Int32(1)
                        end
                    end
                else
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
                                    Vw = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                                    g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xij) : ∇Wᵢⱼ(SimKernel, q, xij, d)
                                    Bi += ConsistentWall ? _cp_neumann_wall_moment(boundary_data, widx, xij, g, Vw) :
                                        -Vw * (xij * g')
                                end
                                widx += Int32(1)
                            end
                        end
                    end
                end
            end
        end
        okB, Binv = _safe_B_inv(Bi)
        grad_dp = okB ? (Binv * gp_diff) : gp_diff
        dv = -(velocity_gain * dt * inv_ρi) * grad_dp
        dv_max = T(0.05) * c₀
        dv2 = dot(dv, dv)
        if dv2 > dv_max * dv_max
            dv = dv * (dv_max * CUDA.rsqrt(dv2))
        end
        Velocity[i] = Velocity[i] + dv
        max_drho = T(0.05) * ρ₀
        drho_out[i] = clamp(density_gain * dpi / (c₀ * c₀), -max_drho, max_drho)
    end
    return nothing
end

function _cp_ppe_commit_density_kernel!(Density, InvDensity, Pressure, vel_rho, Velocity, drho_in, active,
                                        c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, n_active::Int32, step) where {T}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if active[i] != UInt8(0)
        ρ_new = Density[i] + drho_in[i]
        Density[i] = ρ_new
        if InvDensity !== nothing
            InvDensity[i] = inv(ρ_new)
        end
        p_new = (Pressure !== nothing || vel_rho isa AbstractVector{<:VelRhoP}) ?
            EquationOfStateGamma7(ρ_new, c₀, ρ₀, ρ₀⁻¹, p_bg) : zero(T)
        if Pressure !== nothing
            Pressure[i] = p_new
        end
        if vel_rho !== nothing
            store_vel_rho_p!(vel_rho, i, Velocity[i], ρ_new, p_new)
        end
    end
    return nothing
end

"""
    launch_conservative_pressure_projection!(state, Position, Velocity, Density, ParticleType,
                                             CellStart, WallCellStart, grid, SimKernel, SimConstants, n_fluid;
                                             free_surface_mask = nothing, boundary_data = nothing,
                                             InvDensity = nothing, Pressure = nothing,
                                             vel_rho = nothing, cell_overflow = nothing,
                                             spherical_row_clip = Val(false), GroupMarker = nothing,
                                             floating = nothing, step = nothing, dt = 0.0)

Run the optional ISPH-style weakly-compressible post-step scalar pressure projection
(`pressure_projection > 0`). Solves the Morris–Cummins scalar PPE for `δp` from
`tr(B_i^{-1} ∇v_i)` with optional 2-level cell-aggregate Galerkin coarse grid to damp
tank-scale acoustic waves. It updates fluid velocities with a renormalized
pressure-difference gradient and updates densities using the mean-subtracted
pressure correction in closed domains. With `salih_consistent_operators = true`, the normal part of the
wall moment completes the homogeneous-Neumann pressure gradient, and the
Helmholtz velocity gain accounts for the density feedback.
"""
# ---------------------------------------------------------------------------
# Shared Helmholtz PPE Kernel Launch Wrappers (Single-GPU & Dual-GPU)
# ---------------------------------------------------------------------------

@inline function _cp_launch_ppe_mark_fs!(
        active_out, fs_mask, Position, Density, InvDensity, ParticleType,
        CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
        m₀::T, fs_thresh::T, n_active::Int32, proj_step, periodicity,
        part_val, sph_clip; fastmath::Bool = (T === Float32)) where {T}
    blocks = cld(Int(n_active), _CP_THREADS)
    @cuda threads=_CP_THREADS blocks=blocks fastmath=fastmath _cp_ppe_mark_fs_kernel!(
        active_out, fs_mask, Position, Density, InvDensity, ParticleType,
        CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
        m₀, fs_thresh, n_active, proj_step, periodicity, part_val, sph_clip, Val(fastmath))
    return nothing
end

@inline function _cp_launch_ppe_rhs_diag!(
        ppe, r_c, d_c, cnt_c, off_c, cdims, shifts,
        Position, Density, InvDensity, Velocity, ParticleType,
        CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
        m₀::T, tau_fixed::T, inv_ell2::T, dt_scale::T, dt_fb::T,
        n_active::Int32, proj_step, periodicity, part_val, has_fs, sph_clip, use_coarse,
        WallRowMask = nothing; fastmath::Bool = (T === Float32)) where {T}
    blocks = cld(Int(n_active), _CP_THREADS)
    @cuda threads=_CP_THREADS blocks=blocks fastmath=fastmath _cp_ppe_rhs_diag_kernel!(
        ppe.dp, ppe.r, ppe.d, ppe.active, ppe.scalars,
        r_c, d_c, cnt_c, off_c, cdims, shifts,
        Position, Density, InvDensity, Velocity, ParticleType,
        CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
        m₀, tau_fixed, inv_ell2, dt_scale, dt_fb, n_active, proj_step, periodicity,
        part_val, has_fs, sph_clip, Val(fastmath), use_coarse, WallRowMask)
    return nothing
end

@inline function _cp_launch_ppe_fine_init!(
        ppe, Density, InvDensity, n_active::Int32, proj_step, ::Type{T},
        solve_neumann, use_coarse) where {T}
    vec_blocks = cld(Int(n_active), _CP_VEC_THREADS)
    @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_ppe_fine_init_kernel!(
        ppe.r, ppe.p, ppe.Ap, ppe.d, ppe.active, ppe.scalars, Density, InvDensity,
        n_active, proj_step, Val(T), solve_neumann, use_coarse)
    return nothing
end

@inline function _cp_launch_ppe_spmv!(
        ppe, Position, Density, InvDensity, ParticleType, CellStart, CellID, grid, cell_overflow, SimKernel,
        m₀::T, n_active::Int32, cur::Int32, nxt::Int32, proj_step, periodicity,
        part_val, sph_clip; fastmath::Bool = (T === Float32)) where {T}
    blocks = cld(Int(n_active), _CP_THREADS)
    @cuda threads=_CP_THREADS blocks=blocks fastmath=fastmath _cp_ppe_spmv_kernel!(
        ppe.Ap, ppe.p, ppe.d, ppe.active, ppe.scalars,
        Position, Density, InvDensity, ParticleType, CellStart, CellID, grid, cell_overflow, SimKernel,
        m₀, n_active, cur, nxt, proj_step, periodicity, part_val, sph_clip, Val(fastmath))
    return nothing
end

@inline function _cp_launch_ppe_update!(
        ppe, Density, InvDensity, n_active::Int32, cur::Int32, nxt::Int32, proj_step, ::Type{T},
        is_last, pure_neumann; fastmath::Bool = (T === Float32)) where {T}
    vec_blocks = cld(Int(n_active), _CP_VEC_THREADS)
    @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=fastmath _cp_ppe_update_kernel!(
        ppe.dp, ppe.r, ppe.p, ppe.Ap, ppe.d, ppe.active, ppe.scalars, Density, InvDensity,
        n_active, cur, nxt, proj_step, Val(T), is_last, pure_neumann)
    return nothing
end

@inline function _cp_launch_ppe_p_update!(
        ppe, Density, InvDensity, n_active::Int32, cur::Int32, nxt::Int32, proj_step, ::Type{T};
        fastmath::Bool = (T === Float32)) where {T}
    vec_blocks = cld(Int(n_active), _CP_VEC_THREADS)
    @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=fastmath _cp_ppe_p_update_kernel!(
        ppe.p, ppe.Ap, ppe.active, ppe.scalars, Density, InvDensity, n_active, cur, nxt, proj_step, Val(T))
    return nothing
end

@inline function _cp_launch_ppe_apply!(
        Velocity, ppe, Position, Density, InvDensity, ParticleType,
        CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
        m₀::T, c₀::T, ρ₀::T, omega::T, tau_fixed::T, dt_scale::T, dt_fb::T,
        n_active::Int32, proj_step, periodicity, part_val, pure_neumann, sph_clip, consistent_wall,
        WallRowMask = nothing; fastmath::Bool = (T === Float32)) where {T}
    blocks = cld(Int(n_active), _CP_THREADS)
    @cuda threads=_CP_THREADS blocks=blocks fastmath=fastmath _cp_ppe_apply_kernel!(
        Velocity, ppe.Ap, ppe.dp, ppe.active, ppe.scalars,
        Position, Density, InvDensity, ParticleType, CellStart, WallCellStart, CellID, boundary_data,
        grid, cell_overflow, SimKernel, m₀, c₀, ρ₀, omega, tau_fixed, dt_scale, dt_fb,
        n_active, proj_step, periodicity, part_val, pure_neumann, sph_clip, Val(fastmath), consistent_wall, WallRowMask)
    return nothing
end

@inline function _cp_launch_ppe_commit_density!(
        Density, InvDensity, Pressure, vel_rho, Velocity, ppe,
        c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, n_active::Int32, proj_step) where {T}
    vec_blocks = cld(Int(n_active), _CP_VEC_THREADS)
    @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_ppe_commit_density_kernel!(
        Density, InvDensity, Pressure, vel_rho, Velocity, ppe.Ap, ppe.active,
        c₀, ρ₀, ρ₀⁻¹, p_bg, n_active, proj_step)
    return nothing
end

const _CP_DEV_COOP_CAPS = Dict{Int32, Tuple{Bool, Int}}()
const _CP_COOP_MAX_BLOCKS = Dict{Tuple{Int32, UInt, Int}, Int}()

@inline function _cp_device_coop_caps()
    dev = CUDA.device()
    did = Int32(CUDA.deviceid(dev))
    return get!(_CP_DEV_COOP_CAPS, did) do
        coop = CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH) == 1
        sms = Int(CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT))
        (coop, sms)
    end
end

@inline function _cp_coop_max_blocks(k_fun, threads::Int, sms::Int)
    did = Int32(CUDA.deviceid(CUDA.device()))
    key = (did, objectid(k_fun), threads)
    return get!(_CP_COOP_MAX_BLOCKS, key) do
        sms * Int(CUDA.active_blocks(k_fun, threads))
    end
end

function launch_conservative_pressure_projection!(state::ConservativePressureState{D, T},
                                                  Position, Velocity, Density, ParticleType,
                                                  CellStart, WallCellStart, grid, SimKernel, SimConstants, n_fluid;
                                                  free_surface_mask = nothing,
                                                  boundary_data = nothing,
                                                  InvDensity = nothing,
                                                  Pressure = nothing,
                                                  vel_rho = nothing,
                                                  CellID = nothing,
                                                  WallRowMask = nothing,
                                                  cell_overflow = nothing,
                                                  spherical_row_clip::Val = Val(false),
                                                  GroupMarker = nothing,
                                                  floating = nothing,
                                                  step = nothing,
                                                  dt::Real = 0.0,
                                                  periodicity = nothing) where {D, T}
    (; cfg, ws) = state
    consistent_wall = Val(cfg.salih_consistent_operators && hasproperty(boundary_data, :wall_normals))
    omega = cfg.pressure_projection
    (omega <= zero(T) || ws.ppe === nothing) && return nothing
    ppe = ws.ppe
    partitioned = WallCellStart !== nothing && n_fluid !== nothing
    n_active = Int32(partitioned ? n_fluid : length(Position))
    n_active <= Int32(0) && return nothing
    part_val = Val(partitioned)
    has_fs = cfg.free_surface_threshold > zero(T) || free_surface_mask !== nothing
    pure_neumann = !has_fs
    proj_step = (step !== nothing && cfg.pressure_projection_every > 1) ?
        _SolveStep(step, Int32(cfg.pressure_projection_every)) : step
    m₀ = T(SimConstants.m₀)
    c₀ = T(SimConstants.c₀)
    ρ₀ = T(SimConstants.ρ₀)
    ρ₀⁻¹ = inv(ρ₀)
    p_bg = T(SimConstants.BackgroundPressure)
    dt_fb = T(dt)
    fm_val = Val(T === Float32)
    blocks = cld(Int(n_active), _CP_THREADS)
    vec_blocks = cld(Int(n_active), _CP_VEC_THREADS)

    if has_fs
        use_self_fs = free_surface_mask === nothing && cfg.free_surface_threshold > zero(T) && !isempty(ws.fs_skin)
        eff_fs_mask = use_self_fs ? ws.fs_skin : free_surface_mask
        if use_self_fs
            _cp_launch_detect_fs_skin!(ws.fs_skin, Position, Density, InvDensity, ParticleType,
                CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
                m₀, cfg.free_surface_threshold, n_active, proj_step, periodicity, part_val, spherical_row_clip)
        end
        _cp_launch_ppe_mark_fs!(ppe.active, eff_fs_mask, Position, Density, InvDensity, ParticleType,
            CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
            m₀, cfg.free_surface_threshold, n_active, proj_step, periodicity, part_val, spherical_row_clip)
    end

    use_coarse = cfg.pressure_projection_coarse && periodicity === nothing && _cp_is_dense_cellgrid(grid)
    cws = use_coarse ? _ensure_coarse_ppe_workspace!(ppe, grid) : nothing
    r_c_arg = cws === nothing ? nothing : cws.r_c
    d_c_arg = cws === nothing ? nothing : cws.d_c
    cnt_c_arg = cws === nothing ? nothing : cws.cnt_c
    off_c_arg = cws === nothing ? nothing : cws.off_c
    cdims_arg = cws === nothing ? nothing : cws.dims
    shifts_arg = cws === nothing ? nothing : cws.shifts

    dt_scale = T(cfg.pressure_projection_every)
    use_screen = isfinite(cfg.pressure_projection_screen) && c₀ > zero(T)
    ell_screen = use_screen ? (cfg.pressure_projection_screen * T(SimKernel.h)) : zero(T)
    tau_fixed = use_screen ? (ell_screen / c₀) : zero(T)
    inv_ell2 = use_screen ? inv(ell_screen * ell_screen) : zero(T)
    # Helmholtz screening removes the constant nullspace from the linear solve, while
    # volume-neutral mean subtraction on δρ still preserves exact global fluid volume.
    solve_neumann = pure_neumann && !use_screen
    if use_coarse
        nc = cws.n_coarse
        cblocks = cld(Int(nc), _CP_VEC_THREADS)
        @cuda threads=_CP_VEC_THREADS blocks=cblocks _cp_ppe_coarse_zero_kernel!(
            cws.r_c, cws.dp_c, cws.d_c, cws.cnt_c, cws.off_c, cws.scalars_c, ppe.scalars, nc, proj_step, Val(D), Val(T))
    else
        @cuda threads=1 blocks=1 _cp_ppe_zero_scalars_kernel!(ppe.scalars, proj_step)
    end

    _cp_launch_ppe_rhs_diag!(ppe, r_c_arg, d_c_arg, cnt_c_arg, off_c_arg, cdims_arg, shifts_arg,
        Position, Density, InvDensity, Velocity, ParticleType,
        CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
        m₀, tau_fixed, inv_ell2, dt_scale, dt_fb, n_active, proj_step, periodicity, part_val,
        Val(has_fs), spherical_row_clip, Val(use_coarse), WallRowMask)

    coop_ok, dev_sms = _cp_device_coop_caps()
    if use_coarse
        nc = cws.n_coarse
        cblocks = cld(Int(nc), _CP_VEC_THREADS)
        coarse_iters = 28
        if coop_ok
            coop_threads = _CP_THREADS
            k_coop = @cuda launch=false fastmath=(T === Float32) _cp_ppe_coarse_coop_solve_kernel!(
                cws.dp_c, cws.r_c, cws.z_c, cws.p_c, cws.Ap_c, cws.d_c, cws.cnt_c, cws.off_c,
                cws.scalars_c, ppe.scalars, cws.dims, nc, Int32(coarse_iters), proj_step, Val(T), Val(solve_neumann))
            max_coop_blocks = _cp_coop_max_blocks(k_coop.fun, coop_threads, dev_sms)
            if max_coop_blocks >= 1
                coop_blocks = max(1, min(max_coop_blocks, cld(Int(nc), coop_threads)))
                k_coop(cws.dp_c, cws.r_c, cws.z_c, cws.p_c, cws.Ap_c, cws.d_c, cws.cnt_c, cws.off_c,
                    cws.scalars_c, ppe.scalars, cws.dims, nc, Int32(coarse_iters), proj_step, Val(T), Val(solve_neumann);
                    threads = coop_threads, blocks = coop_blocks, cooperative = true)
            else
                @cuda threads=_CP_VEC_THREADS blocks=cblocks _cp_ppe_coarse_init_kernel!(
                    cws.r_c, cws.z_c, cws.p_c, cws.d_c, cws.cnt_c, cws.scalars_c, ppe.scalars, nc, proj_step, Val(T), Val(solve_neumann))
                for ck in 1:coarse_iters
                    ccur = Int32((ck - 1) & 1)
                    cnxt = Int32(ck & 1)
                    @cuda threads=_CP_VEC_THREADS blocks=cblocks fastmath=(T === Float32) _cp_ppe_coarse_spmv_kernel!(
                        cws.Ap_c, cws.p_c, cws.d_c, cws.off_c, cws.scalars_c, cws.dims, nc, ccur, cnxt, proj_step, Val(T))
                    @cuda threads=_CP_VEC_THREADS blocks=cblocks fastmath=(T === Float32) _cp_ppe_coarse_update_kernel!(
                        cws.dp_c, cws.r_c, cws.z_c, cws.p_c, cws.Ap_c, cws.d_c, cws.scalars_c, nc, ccur, cnxt, proj_step, Val(T), Val(ck == coarse_iters))
                    if ck < coarse_iters
                        @cuda threads=_CP_VEC_THREADS blocks=cblocks fastmath=(T === Float32) _cp_ppe_coarse_p_update_kernel!(
                            cws.p_c, cws.z_c, cws.d_c, cws.scalars_c, nc, ccur, cnxt, proj_step, Val(T))
                    end
                end
            end
        else
            @cuda threads=_CP_VEC_THREADS blocks=cblocks _cp_ppe_coarse_init_kernel!(
                cws.r_c, cws.z_c, cws.p_c, cws.d_c, cws.cnt_c, cws.scalars_c, ppe.scalars, nc, proj_step, Val(T), Val(solve_neumann))
            for ck in 1:coarse_iters
                ccur = Int32((ck - 1) & 1)
                cnxt = Int32(ck & 1)
                @cuda threads=_CP_VEC_THREADS blocks=cblocks fastmath=(T === Float32) _cp_ppe_coarse_spmv_kernel!(
                    cws.Ap_c, cws.p_c, cws.d_c, cws.off_c, cws.scalars_c, cws.dims, nc, ccur, cnxt, proj_step, Val(T))
                @cuda threads=_CP_VEC_THREADS blocks=cblocks fastmath=(T === Float32) _cp_ppe_coarse_update_kernel!(
                    cws.dp_c, cws.r_c, cws.z_c, cws.p_c, cws.Ap_c, cws.d_c, cws.scalars_c, nc, ccur, cnxt, proj_step, Val(T), Val(ck == coarse_iters))
                if ck < coarse_iters
                    @cuda threads=_CP_VEC_THREADS blocks=cblocks fastmath=(T === Float32) _cp_ppe_coarse_p_update_kernel!(
                        cws.p_c, cws.z_c, cws.d_c, cws.scalars_c, nc, ccur, cnxt, proj_step, Val(T))
                end
            end
        end
    end

    fine_iters = cfg.pressure_projection_iterations
    used_fine_coop = false
    if coop_ok
        dp_c_arg = cws === nothing ? nothing : cws.dp_c
        k_pcoop = @cuda launch=false fastmath=(T === Float32) _cp_ppe_fine_coop_solve_kernel!(
            ppe.dp, ppe.r, ppe.p, ppe.Ap, ppe.d, ppe.active, ppe.scalars,
            dp_c_arg, cdims_arg, shifts_arg,
            Position, Density, InvDensity, ParticleType,
            CellStart, CellID, grid, cell_overflow, SimKernel,
            m₀, n_active, Int32(fine_iters), proj_step, periodicity,
            part_val, spherical_row_clip, fm_val, Val(use_coarse), Val(solve_neumann), Val(pure_neumann))
        max_pblocks = _cp_coop_max_blocks(k_pcoop.fun, _CP_THREADS, dev_sms)
        if max_pblocks >= 1
            pblocks = max(1, min(max_pblocks, blocks))
            k_pcoop(ppe.dp, ppe.r, ppe.p, ppe.Ap, ppe.d, ppe.active, ppe.scalars,
                dp_c_arg, cdims_arg, shifts_arg,
                Position, Density, InvDensity, ParticleType,
                CellStart, CellID, grid, cell_overflow, SimKernel,
                m₀, n_active, Int32(fine_iters), proj_step, periodicity,
                part_val, spherical_row_clip, fm_val, Val(use_coarse), Val(solve_neumann), Val(pure_neumann);
                threads = _CP_THREADS, blocks = pblocks, cooperative = true)
            used_fine_coop = true
        end
    end
    if !used_fine_coop
        if use_coarse
            @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_ppe_coarse_prolong_kernel!(
                ppe.dp, ppe.p, ppe.r, cws.dp_c, ppe.active, ppe.scalars,
                Position, Density, InvDensity, CellID, grid, SimKernel, cws.dims, cws.shifts, n_active, proj_step, Val(T), Val(solve_neumann))
            if fine_iters > 0
                # Refresh fine residual r <- r - L (P dp_c); cur=1, nxt=0 zeroes scalars[1] before init!
                _cp_launch_ppe_spmv!(ppe, Position, Density, InvDensity, ParticleType, CellStart, CellID, grid, cell_overflow, SimKernel,
                    m₀, n_active, Int32(1), Int32(0), proj_step, periodicity, part_val, spherical_row_clip)
                _cp_launch_ppe_fine_init!(ppe, Density, InvDensity, n_active, proj_step, T, Val(solve_neumann), Val(true))
            end
        else
            _cp_launch_ppe_fine_init!(ppe, Density, InvDensity, n_active, proj_step, T, Val(solve_neumann), Val(false))
        end

        for k in 1:fine_iters
            cur = Int32((k - 1) & 1)
            nxt = Int32(k & 1)
            _cp_launch_ppe_spmv!(ppe, Position, Density, InvDensity, ParticleType, CellStart, CellID, grid, cell_overflow, SimKernel,
                m₀, n_active, cur, nxt, proj_step, periodicity, part_val, spherical_row_clip)
            _cp_launch_ppe_update!(ppe, Density, InvDensity, n_active, cur, nxt, proj_step, T, Val(k == fine_iters), Val(pure_neumann))
            if k < fine_iters
                _cp_launch_ppe_p_update!(ppe, Density, InvDensity, n_active, cur, nxt, proj_step, T)
            end
        end

        if pure_neumann && fine_iters == 0
            @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_ppe_mean_kernel!(
                ppe.dp, Density, InvDensity, ppe.active, ppe.scalars, n_active, proj_step, Val(T))
        end
    end

    _cp_launch_ppe_apply!(Velocity, ppe, Position, Density, InvDensity, ParticleType,
        CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
        m₀, c₀, ρ₀, omega, tau_fixed, dt_scale, dt_fb, n_active, proj_step, periodicity, part_val,
        Val(pure_neumann), spherical_row_clip, consistent_wall, WallRowMask)

    _cp_launch_ppe_commit_density!(Density, InvDensity, Pressure, vel_rho, Velocity, ppe,
        c₀, ρ₀, ρ₀⁻¹, p_bg, n_active, proj_step)
    return nothing
end

"""
    conservative_pressure_reference(positions, densities, pressures, kernel, m₀, cfg;
                                    velocities = nothing, c₀ = 0.0)

Pure-CPU O(N²) reference implementation of the strictly-central 1st-order
conservative force projection (plus optional `K = 1` pairwise-conservative
continuity projection and zero-shear bulk divergence damping) for unit testing
and GPU parity verification.
Returns `(acc, lam, r)` (or `(acc, drho, lam, r)` when `velocities !== nothing`).
"""
function conservative_pressure_reference(positions::AbstractVector{SVector{D, T}},
                                         densities::AbstractVector{T},
                                         pressures::AbstractVector{T},
                                         kernel, m₀::T, cfg::ConservativePressure;
                                         velocities = nothing, c₀::Real = zero(T)) where {D, T}
    n = length(positions)
    L = D * D
    S = (D * (D + 1)) ÷ 2
    (; h, h⁻¹, H²) = kernel
    r = zeros(SVector{D, T}, n)
    z = zeros(SVector{D, T}, n)
    p = zeros(SVector{D, T}, n)
    lam = zeros(SVector{D, T}, n)
    Ap = zeros(SVector{D, T}, n)
    dmat = zeros(SVector{S, T}, n)
    dinv = zeros(SVector{S, T}, n)
    F_sph = zeros(SVector{D, T}, n)
    drho_sph = velocities === nothing ? nothing : zeros(T, n)
    apply_rho = velocities !== nothing && cfg.apply_to_density
    use_bulk = velocities !== nothing && cfg.bulk_viscosity > zero(cfg.bulk_viscosity) && c₀ > 0
    mu = zeros(T, apply_rho ? n : 0)
    r_mu = zeros(T, apply_rho ? n : 0)
    z_mu = zeros(T, apply_rho ? n : 0)
    p_mu = zeros(T, apply_rho ? n : 0)
    Ap_mu = zeros(T, apply_rho ? n : 0)
    d_mu = zeros(T, apply_rho ? n : 0)
    p_bulk = zeros(T, use_bulk ? n : 0)
    binv_arr = zeros(SMatrix{D, D, T, L}, use_bulk ? n : 0)
    active = falses(n)
    fs_thresh = T(cfg.free_surface_threshold)
    beta = T(cfg.max_correction_ratio)
    bulk_visc = T(cfg.bulk_viscosity)
    c0_t = T(c₀)
    w0 = Wᵢⱼ(kernel, zero(T))

    for i in 1:n
        Vi = m₀ / densities[i]
        pi = pressures[i]
        w_sum = Vi * w0
        fsph = zero(SVector{D, T})
        gp_diff = zero(SVector{D, T})
        Bi = zero(SMatrix{D, D, T, L})
        Di = zero(SMatrix{D, D, T, L})
        J_raw = zero(SMatrix{D, D, T, L})
        dri_sph = zero(T)
        for j in 1:n
            i == j && continue
            xij = positions[i] - positions[j]
            r2 = dot(xij, xij)
            if r2 <= H² && r2 > zero(T)
                d = sqrt(r2)
                q = d * h⁻¹
                Vj = m₀ / densities[j]
                pj = pressures[j]
                g = ∇Wᵢⱼ(kernel, q, xij, d)
                Asph = (Vi * Vj) * g
                e = xij / d
                fsph -= (pi + pj) * Asph
                gp_diff += (Vj * (pj - pi)) * g
                Bi += -Vj * (xij * g')
                Di += abs(dot(Asph, e)) * (e * e')
                if velocities !== nothing
                    dri_sph += Vj * dot(velocities[i] - velocities[j], g)
                    J_raw += Vj * ((velocities[j] - velocities[i]) * g')
                end
                if fs_thresh > zero(T)
                    w_sum += Vj * Wᵢⱼ(kernel, q)
                end
            end
        end
        F_sph[i] = fsph
        if drho_sph !== nothing
            drho_sph[i] = densities[i] * dri_sph
        end
        si = if fs_thresh <= zero(T)
            one(T)
        elseif w_sum <= fs_thresh
            zero(T)
        else
            t = clamp((w_sum - fs_thresh) / T(0.10), zero(T), one(T))
            t * t * (T(3) - T(2) * t)
        end
        okB, Binv = si > zero(T) ? _safe_B_inv(Bi) : (false, zero(SMatrix{D, D, T, L}))
        okD, Dreg, Dinv_i = okB ? _reg_sym_inv(Di) : (false, zero(SVector{S, T}), zero(SVector{S, T}))
        if okD
            F_corr = -Vi * (Binv * gp_diff)
            r[i] = si * (F_corr - fsph)
            active[i] = true
            dmat[i] = Dreg
            dinv[i] = Dinv_i
            if apply_rho || use_bulk
                div_corr = zero(T)
                for d_idx in 1:D, k_idx in 1:D
                    div_corr += Binv[d_idx, k_idx] * J_raw[k_idx, d_idx]
                end
                if apply_rho
                    r_mu[i] = si * Vi * (-div_corr - dri_sph)
                end
                if use_bulk
                    p_bulk[i] = -(si * bulk_visc * densities[i] * c0_t * h) * div_corr
                    binv_arr[i] = si * Binv
                end
            end
        end
    end

    # Pass 2: scalar K=1 diagonal setup + PCG initialization (Stokes bulk force is applied directly as pair pressure)
    rz = 0.0
    rz_mu = 0.0
    for i in 1:n
        active[i] || continue
        Vi = m₀ / densities[i]
        zi = _sym_mul(dinv[i], r[i])
        z[i] = zi
        p[i] = zi
        rz += Float64(dot(r[i], zi))
        if apply_rho
            D_sc = zero(T)
            for j in 1:n
                (i == j || !active[j]) && continue
                xij = positions[i] - positions[j]
                r2 = dot(xij, xij)
                if r2 <= H² && r2 > zero(T)
                    d = sqrt(r2)
                    e = xij / d
                    D_sc += abs((Vi * (m₀ / densities[j])) * dot(∇Wᵢⱼ(kernel, d * h⁻¹, xij, d), e))
                end
            end
            if D_sc > zero(T)
                reg_sc = T === Float32 ? T(1e-5) : T(1e-7)
                d_mu[i] = D_sc * (one(T) + reg_sc)
                z_mu[i] = r_mu[i] / d_mu[i]
                p_mu[i] = z_mu[i]
                rz_mu += Float64(r_mu[i] * z_mu[i])
            end
        end
    end

    for k in 1:cfg.iterations
        pAp = 0.0
        pAp_mu = 0.0
        for i in 1:n
            if !active[i]
                Ap[i] = zero(SVector{D, T})
                apply_rho && (Ap_mu[i] = zero(T))
                continue
            end
            Vi = m₀ / densities[i]
            accL = _sym_mul(dmat[i], p[i])
            acc_mu = apply_rho ? d_mu[i] * p_mu[i] : zero(T)
            for j in 1:n
                (i == j || !active[j]) && continue
                xij = positions[i] - positions[j]
                r2 = dot(xij, xij)
                if r2 <= H² && r2 > zero(T)
                    d = sqrt(r2)
                    q = d * h⁻¹
                    Vj = m₀ / densities[j]
                    e = xij / d
                    wij = abs((Vi * Vj) * dot(∇Wᵢⱼ(kernel, q, xij, d), e))
                    accL -= (wij * dot(e, p[j])) * e
                    if apply_rho
                        acc_mu -= wij * p_mu[j]
                    end
                end
            end
            Ap[i] = accL
            pAp += Float64(dot(p[i], accL))
            if apply_rho
                Ap_mu[i] = acc_mu
                pAp_mu += Float64(p_mu[i] * acc_mu)
            end
        end
        alpha = (pAp > 1e-30 && rz > 1e-30) ? T(rz / pAp) : zero(T)
        alpha_m = (apply_rho && pAp_mu > 1e-30 && rz_mu > 1e-30) ? T(rz_mu / pAp_mu) : zero(T)
        rz_nxt = 0.0
        rz_mu_nxt = 0.0
        for i in 1:n
            active[i] || continue
            lam[i] = lam[i] + alpha * p[i]
            ri_new = r[i] - alpha * Ap[i]
            zi_new = _sym_mul(dinv[i], ri_new)
            r[i] = ri_new
            z[i] = zi_new
            rz_nxt += Float64(dot(ri_new, zi_new))
            if apply_rho && d_mu[i] > zero(T)
                mu[i] = mu[i] + alpha_m * p_mu[i]
                rm_new = r_mu[i] - alpha_m * Ap_mu[i]
                zm_new = rm_new / d_mu[i]
                r_mu[i] = rm_new
                z_mu[i] = zm_new
                rz_mu_nxt += Float64(rm_new * zm_new)
            end
        end
        if k < cfg.iterations
            beta_cg = (rz > 1e-30 && rz_nxt > 1e-30) ? T(rz_nxt / rz) : zero(T)
            beta_m = (apply_rho && rz_mu > 1e-30 && rz_mu_nxt > 1e-30) ? T(rz_mu_nxt / rz_mu) : zero(T)
            for i in 1:n
                active[i] || continue
                p[i] = z[i] + beta_cg * p[i]
                if apply_rho && d_mu[i] > zero(T)
                    p_mu[i] = z_mu[i] + beta_m * p_mu[i]
                end
            end
        end
        rz = rz_nxt
        rz_mu = rz_mu_nxt
    end

    acc = zeros(SVector{D, T}, n)
    drho = drho_sph === nothing ? nothing : copy(drho_sph)
    for i in 1:n
        Vi = m₀ / densities[i]
        pi = pressures[i]
        li = lam[i]
        mui = apply_rho ? mu[i] : zero(T)
        df = zero(SVector{D, T})
        dQ = zero(T)
        for j in 1:n
            i == j && continue
            (active[i] || active[j]) || continue
            xij = positions[i] - positions[j]
            r2 = dot(xij, xij)
            if r2 <= H² && r2 > zero(T)
                d = sqrt(r2)
                q = d * h⁻¹
                Vj = m₀ / densities[j]
                e = xij / d
                wij = abs((Vi * Vj) * dot(∇Wᵢⱼ(kernel, q, xij, d), e))
                df_mag = wij * dot(li - lam[j], e)
                if isfinite(beta)
                    lim = beta * abs(pi + pressures[j]) * wij
                    df_mag = clamp(df_mag, -lim, lim)
                end
                df += df_mag * e
                if use_bulk
                    df -= (Vi * Vj * (p_bulk[i] + p_bulk[j])) * ∇Wᵢⱼ(kernel, q, xij, d)
                end
                if apply_rho && active[i] && active[j]
                    dQ += wij * (mui - mu[j])
                end
            end
        end
        acc[i] = (F_sph[i] + df) / m₀
        if apply_rho
            drho[i] += (densities[i] / Vi) * dQ
        end
    end
    return drho === nothing ? (acc, lam, r) : (acc, drho, lam, r)
end

