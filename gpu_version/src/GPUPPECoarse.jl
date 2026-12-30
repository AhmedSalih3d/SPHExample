# Included in GPUPPE.jl

# -----------------------------------------------------------------------------
# 4c. Matrix-Free 2-Level Cell-Grid Exact Galerkin Multigrid Preconditioner
#     A_c = Pᵀ A P on coarsened GPUCellGrid (exact 3^D stencil, SPD coarse Cheb)
# -----------------------------------------------------------------------------

function mg_zero_matrix_kernel!(
    diag::CuDeviceVector{T},
    off::CuDeviceVector{T},
    r_c::CuDeviceVector{T},
    meta_dev::CuDeviceVector{CoarseGridMeta{D}},
    off_stride::Int32,
    dirty = nothing,
    coarse_diag_sum = nothing,
) where {D, T}
    c = _thread_id()
    nc = @inbounds meta_dev[1].ncoarse
    c <= nc || return nothing
    nst = D == 2 ? Int32(8) : Int32(26)
    @inbounds begin
        r_c[c] = zero(T)
        coarse_diag_sum === nothing || (coarse_diag_sum[c] = zero(T))
        dirty !== nothing && !dirty[c] && return nothing
        diag[c] = zero(T)
        for s in Int32(1):nst
            off[(s - Int32(1)) * off_stride + c] = zero(T)
        end
    end
    return nothing
end

function mg_zero_rc_kernel!(
    r_c::CuDeviceVector{T},
    meta_dev::CuDeviceVector{CoarseGridMeta{D}},
    flags::CuDeviceVector{Int32},
    coarse_diag_sum = nothing,
) where {D, T}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    c = _thread_id()
    nc = @inbounds meta_dev[1].ncoarse
    c <= nc || return nothing
    @inbounds begin
        r_c[c] = zero(T)
        coarse_diag_sum === nothing || (coarse_diag_sum[c] = zero(T))
    end
    return nothing
end

# Pre-pass assigning every active fluid particle's coarse cell ID (0 = Dirichlet
# or non-interior) so `ppe_coarse_assemble_kernel!` can skip same-coarse-cell
# pairs (`Cj == Ci`) BEFORE loading `Position[j]` or computing `sqrt`/kernel weights.
function mg_assign_coarse_id_kernel!(
    coarse_id::CuDeviceVector{Int32},
    meta_dev::CuDeviceVector{CoarseGridMeta{D}},
    free_surface::CuDeviceVector{UInt8},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellID,
    n_fluid_dev,
    gridarg,
    Hinv_p::TP,
    open_cfg,
    flags::CuDeviceVector{Int32},
    ::Val{Partitioned},
) where {D, TP, Partitioned}
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, length(Position) % Int32)
    i <= n_lim || return nothing
    @inbounds begin
        use_dir = flags[FL_N_DIR] > Int32(0)
        if use_dir && free_surface[i] != UInt8(0)
            coarse_id[i] = Int32(0)
            return nothing
        end
        pti = Partitioned ? Int32(Fluid) : Int32(ParticleType[i])
        grpi = _group_at(GroupMarker, i)
        if !_is_interior_fluid(open_cfg, pti, grpi)
            coarse_id[i] = Int32(0)
            return nothing
        end
        grid = load_grid(gridarg)
        meta = meta_dev[1]
        ci_fine = CellID !== nothing ? CellID[i] : linear_cell(grid, cell_coords(Position[i], bin_scale(grid, Hinv_p)))
        _, Ci = _coarse_coords_and_id(grid, meta, ci_fine)
        coarse_id[i] = Ci
    end
    return nothing
end

function ppe_coarse_assemble_kernel!(
    coarse_id::CuDeviceVector{Int32},
    coarse_diag::CuDeviceVector{T},
    coarse_off::CuDeviceVector{T},
    meta_dev::CuDeviceVector{CoarseGridMeta{D}},
    off_stride::Int32,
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
    dirty = nothing,
) where {D, T, TP, Partitioned, SphClip}
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, length(Position) % Int32)
    i <= n_lim || return nothing
    @inbounds begin
        Ci = coarse_id[i]
        Ci > Int32(0) || return nothing
        dirty !== nothing && !dirty[Ci] && return nothing
        use_dir = flags[FL_N_DIR] > Int32(0)
        grid = load_grid(gridarg)
        meta = meta_dev[1]
        R = typeof(grid).parameters[2]
        xi = Position[i]
        Hinv_p = TP(SimKernel.H⁻¹)
        inv_s = bin_scale(grid, Hinv_p)
        use_clip = SphClip && (D == 3) && (per === nothing)
        clip_δ = use_clip ? clip_overflow(gridarg, T) : zero(T)
        s = use_clip ? cell_size(grid, SimKernel.H) : zero(T)
        if CellID !== nothing
            ci_fine = CellID[i]
            rel = use_clip ? SVector{D, T}(xi - cell_anchor(global_coords(grid, ci_fine), s, TP)) : zero(SVector{D, T})
        else
            cgi = cell_coords(xi, inv_s)
            ci_fine = linear_cell(grid, cgi)
            rel = use_clip ? SVector{D, T}(xi - cell_anchor(cgi, s, TP)) : zero(SVector{D, T})
        end
        rel_ok = use_clip ? _rel_finite(rel) : false
        ccoord_i = _coarse_coords_from_id(meta, Ci)

        fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
        nx = grid.dims[1]
        ny = D == 3 ? grid.dims[2] : Int32(1)
        dz_lo = D == 3 ? Int32(-R) : Int32(0)
        dz_hi = D == 3 ? Int32(R) : Int32(0)
        g_reg = T(scalars[SC_GAUGE])
        d_loc = g_reg
        last_slot = Int32(0)
        last_w = zero(T)

        # Include periodic image pairs (img = 1:nimg) and wrap coarse deltas across
        # periodic seams (including transverse shift for PeriodicBoundary) so the
        # coarse Galerkin operator A_c = Pᵀ A P remains exact SPD and couples smooth
        # modes across the periodic boundary. Same-coarse-cell pairs (Cj == Ci) cancel
        # identically in Pᵀ A P and are skipped before loading Position[j].
        H_p = TP(SimKernel.H)
        nimg = _periodic_shift_count(per)
        for img in Int32(1):nimg
            ok, sh = _periodic_shift(xi, H_p, per, img)
            ok || continue
            xq = xi + sh
            if img == Int32(1)
                ci_q = ci_fine
                rel_q = rel
                rel_q_ok = rel_ok
            else
                cg_q = cell_coords(xq, inv_s)
                ci_q = linear_cell(grid, cg_q)
                rel_q = zero(SVector{D, T})
                rel_q_ok = false
            end
            for dz in dz_lo:dz_hi
                r_z², ok_dz = use_clip ? _ppe_sph_clip_dz_r2(rel_q, rel_q_ok, s, SimKernel, dz, clip_δ) : (zero(T), false)
                zoff = dz * ny
                for dy in Int32(-R):Int32(R)
                    rowoff = (dy + zoff) * nx
                    if use_clip
                        dx_lo, dx_hi = _ppe_sph_clip_row_xbounds(grid, rel_q, rel_q_ok, s, SimKernel, dy, r_z², ok_dz, clip_δ)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, ci_q + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = row_range(grid, CellStart, ci_q, rowoff)
                    end
                    Partitioned || (jlo = max(jlo, fz_start))
                    for j in jlo:jhi
                        Cj = coarse_id[j]
                        Cj == Ci && continue
                        if Cj == Int32(0)
                            (use_dir && free_surface[j] != UInt8(0)) || continue
                            if !Partitioned
                                Int32(ParticleType[j]) == Int32(Fluid) || continue
                            end
                            if open_cfg !== nothing && _is_inlet_buffer(open_cfg, _group_at(GroupMarker, j))
                                continue
                            end
                            xij = SVector{D, T}(xq - Position[j])
                            d2 = sum(abs2, xij)
                            (zero(T) < d2 < SimKernel.H²) || continue
                            d_loc += _ppe_pair_weight(SimKernel, xij, d2, neg2_vol0)
                        else
                            xij = SVector{D, T}(xq - Position[j])
                            d2 = sum(abs2, xij)
                            (zero(T) < d2 < SimKernel.H²) || continue
                            w = _ppe_pair_weight(SimKernel, xij, d2, neg2_vol0)
                            ccoord_j = _coarse_coords_from_id(meta, Cj)
                            if D == 2
                                dcx = ccoord_j[1] - ccoord_i[1]
                                dcy = ccoord_j[2] - ccoord_i[2]
                                if meta.periodic[1]
                                    m1 = meta.dims[1] - Int32(1)
                                    if dcx == m1
                                        dcx = Int32(-1)
                                        dcy += meta.seam_shift[2]
                                    elseif dcx == -m1
                                        dcx = Int32(1)
                                        dcy -= meta.seam_shift[2]
                                    end
                                end
                                if meta.periodic[2]
                                    m2 = meta.dims[2] - Int32(1)
                                    if dcy == m2
                                        dcy = Int32(-1)
                                        dcx += meta.seam_shift[1]
                                    elseif dcy == -m2
                                        dcy = Int32(1)
                                        dcx -= meta.seam_shift[1]
                                    end
                                end
                                if abs(dcx) <= Int32(1) && abs(dcy) <= Int32(1)
                                    d_loc += w
                                    slot = _coarse_slot(dcx, dcy)
                                    if slot == last_slot
                                        last_w += w
                                    else
                                        if last_slot != Int32(0)
                                            _mg_atomic_add!(coarse_off, (last_slot - Int32(1)) * off_stride + Ci, last_w)
                                        end
                                        last_slot = slot
                                        last_w = w
                                    end
                                end
                            else
                                dcx = ccoord_j[1] - ccoord_i[1]
                                dcy = ccoord_j[2] - ccoord_i[2]
                                dcz = ccoord_j[3] - ccoord_i[3]
                                if meta.periodic[1]
                                    m1 = meta.dims[1] - Int32(1)
                                    if dcx == m1
                                        dcx = Int32(-1)
                                        dcy += meta.seam_shift[2]
                                        dcz += meta.seam_shift[3]
                                    elseif dcx == -m1
                                        dcx = Int32(1)
                                        dcy -= meta.seam_shift[2]
                                        dcz -= meta.seam_shift[3]
                                    end
                                end
                                if meta.periodic[2]
                                    m2 = meta.dims[2] - Int32(1)
                                    if dcy == m2
                                        dcy = Int32(-1)
                                        dcx += meta.seam_shift[1]
                                        dcz += meta.seam_shift[3]
                                    elseif dcy == -m2
                                        dcy = Int32(1)
                                        dcx -= meta.seam_shift[1]
                                        dcz -= meta.seam_shift[3]
                                    end
                                end
                                if meta.periodic[3]
                                    m3 = meta.dims[3] - Int32(1)
                                    if dcz == m3
                                        dcz = Int32(-1)
                                        dcx += meta.seam_shift[1]
                                        dcy += meta.seam_shift[2]
                                    elseif dcz == -m3
                                        dcz = Int32(1)
                                        dcx -= meta.seam_shift[1]
                                        dcy -= meta.seam_shift[2]
                                    end
                                end
                                if abs(dcx) <= Int32(1) && abs(dcy) <= Int32(1) && abs(dcz) <= Int32(1)
                                    d_loc += w
                                    slot = _coarse_slot(dcx, dcy, dcz)
                                    if slot == last_slot
                                        last_w += w
                                    else
                                        if last_slot != Int32(0)
                                            _mg_atomic_add!(coarse_off, (last_slot - Int32(1)) * off_stride + Ci, last_w)
                                        end
                                        last_slot = slot
                                        last_w = w
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        if last_slot != Int32(0)
            _mg_atomic_add!(coarse_off, (last_slot - Int32(1)) * off_stride + Ci, last_w)
        end
        if d_loc > zero(T)
            _mg_atomic_add!(coarse_diag, Ci, d_loc)
        end
    end
    return nothing
end

function mg_coarse_finalize_kernel!(
    inv_diag_c::CuDeviceVector{T},
    r_c::CuDeviceVector{T},
    u_c::CuDeviceVector{T},
    diag_c::CuDeviceVector{T},
    meta_dev::CuDeviceVector{CoarseGridMeta{D}},
) where {D, T}
    c = _thread_id()
    nc = @inbounds meta_dev[1].ncoarse
    c <= nc || return nothing
    @inbounds begin
        d = diag_c[c]
        inv_diag_c[c] = d > T(1e-12) ? inv(d) : zero(T)
        r_c[c] = zero(T)
        u_c[c] = zero(T)
    end
    return nothing
end

@inline function _coarse_neighbor_id(meta::CoarseGridMeta{2}, cx::Int32, cy::Int32, dx::Int32, dy::Int32)
    nx, ny = meta.dims[1], meta.dims[2]
    nx_c = cx + dx
    ny_c = cy + dy
    if nx_c < Int32(0)
        meta.periodic[1] || return Int32(0)
        nx_c = nx - Int32(1)
        ny_c -= meta.seam_shift[2]
    elseif nx_c >= nx
        meta.periodic[1] || return Int32(0)
        nx_c = Int32(0)
        ny_c += meta.seam_shift[2]
    end
    if ny_c < Int32(0)
        meta.periodic[2] || return Int32(0)
        ny_c = ny - Int32(1)
        nx_c -= meta.seam_shift[1]
        (Int32(0) <= nx_c < nx) || return Int32(0)
    elseif ny_c >= ny
        meta.periodic[2] || return Int32(0)
        ny_c = Int32(0)
        nx_c += meta.seam_shift[1]
        (Int32(0) <= nx_c < nx) || return Int32(0)
    end
    return Int32(1) + nx_c + ny_c * nx
end

@inline function _coarse_neighbor_id(meta::CoarseGridMeta{3}, cx::Int32, cy::Int32, cz::Int32, dx::Int32, dy::Int32, dz::Int32)
    nx, ny, nz = meta.dims[1], meta.dims[2], meta.dims[3]
    nx_c = cx + dx
    ny_c = cy + dy
    nz_c = cz + dz
    if nx_c < Int32(0)
        meta.periodic[1] || return Int32(0)
        nx_c = nx - Int32(1)
        ny_c -= meta.seam_shift[2]
        nz_c -= meta.seam_shift[3]
    elseif nx_c >= nx
        meta.periodic[1] || return Int32(0)
        nx_c = Int32(0)
        ny_c += meta.seam_shift[2]
        nz_c += meta.seam_shift[3]
    end
    if ny_c < Int32(0)
        meta.periodic[2] || return Int32(0)
        ny_c = ny - Int32(1)
        nx_c -= meta.seam_shift[1]
        nz_c -= meta.seam_shift[3]
        (Int32(0) <= nx_c < nx) || return Int32(0)
    elseif ny_c >= ny
        meta.periodic[2] || return Int32(0)
        ny_c = Int32(0)
        nx_c += meta.seam_shift[1]
        nz_c += meta.seam_shift[3]
        (Int32(0) <= nx_c < nx) || return Int32(0)
    end
    if nz_c < Int32(0)
        meta.periodic[3] || return Int32(0)
        nz_c = nz - Int32(1)
        nx_c -= meta.seam_shift[1]
        ny_c -= meta.seam_shift[2]
        (Int32(0) <= nx_c < nx && Int32(0) <= ny_c < ny) || return Int32(0)
    elseif nz_c >= nz
        meta.periodic[3] || return Int32(0)
        nz_c = Int32(0)
        nx_c += meta.seam_shift[1]
        ny_c += meta.seam_shift[2]
        (Int32(0) <= nx_c < nx && Int32(0) <= ny_c < ny) || return Int32(0)
    end
    return Int32(1) + nx_c + (ny_c + nz_c * ny) * nx
end

# Assembly leaves every out-of-domain slot zero on a nonperiodic grid.
# Use linear stencil offsets even on edge cells; clamp only to keep reads in bounds.
@inline function _coarse_apply_linear(u, c, meta::CoarseGridMeta{D}, diag_c, off_c, off_stride) where {D}
    nx, ny = meta.dims[1], meta.dims[2]
    @inbounds begin
        acc = diag_c[c] * u[c]
        radius_z = D == 2 ? Int32(0) : Int32(1)
        for dz in -radius_z:radius_z
            for dy in Int32(-1):Int32(1), dx in Int32(-1):Int32(1)
                (dx == 0 && dy == 0 && dz == 0) && continue
                nb = clamp(c + dx + nx * (dy + ny * dz), Int32(1), meta.ncoarse)
                slot = D == 2 ? _coarse_slot(dx, dy) : _coarse_slot(dx, dy, dz)
                acc -= off_c[(slot - Int32(1)) * off_stride + c] * u[nb]
            end
        end
        return acc
    end
end

@inline function _coarse_apply_at(
    u, c::Int32, meta::CoarseGridMeta{2}, diag_c, off_c, off_stride::Int32, ::Val{2},
)
    !any(meta.periodic) && return _coarse_apply_linear(u, c, meta, diag_c, off_c, off_stride)
    @inbounds begin
        nx, ny = meta.dims[1], meta.dims[2]
        cx, cy = _coarse_coords_from_id(meta, c)
        acc = diag_c[c] * u[c]
        if all(iszero, meta.seam_shift)
            # Wrap each axis once, then reuse the four offsets at all corners.
            left = cx == 0 ? (meta.periodic[1] ? nx - Int32(1) : Int32(0)) : Int32(-1)
            right = cx == nx - Int32(1) ? (meta.periodic[1] ? Int32(1) - nx : Int32(0)) : Int32(1)
            down = cy == 0 ? (meta.periodic[2] ? meta.ncoarse - nx : Int32(0)) : -nx
            up = cy == ny - Int32(1) ? (meta.periodic[2] ? nx - meta.ncoarse : Int32(0)) : nx
            acc -= off_c[Int32(0) * off_stride + c] * u[c + down + left]
            acc -= off_c[Int32(1) * off_stride + c] * u[c + down]
            acc -= off_c[Int32(2) * off_stride + c] * u[c + down + right]
            acc -= off_c[Int32(3) * off_stride + c] * u[c + left]
            acc -= off_c[Int32(4) * off_stride + c] * u[c + right]
            acc -= off_c[Int32(5) * off_stride + c] * u[c + up + left]
            acc -= off_c[Int32(6) * off_stride + c] * u[c + up]
            acc -= off_c[Int32(7) * off_stride + c] * u[c + up + right]
            return acc
        end
        for dy in Int32(-1):Int32(1)
            for dx in Int32(-1):Int32(1)
                (dx == Int32(0) && dy == Int32(0)) && continue
                nb = _coarse_neighbor_id(meta, cx, cy, dx, dy)
                nb > Int32(0) || continue
                slot = _coarse_slot(dx, dy)
                acc -= off_c[(slot - Int32(1)) * off_stride + c] * u[nb]
            end
        end
        return acc
    end
end

@inline function _coarse_apply_at(
    u, c::Int32, meta::CoarseGridMeta{3}, diag_c, off_c, off_stride::Int32, ::Val{3},
)
    !any(meta.periodic) && return _coarse_apply_linear(u, c, meta, diag_c, off_c, off_stride)
    @inbounds begin
        cx, cy, cz = _coarse_coords_from_id(meta, c)
        acc = diag_c[c] * u[c]
        for dz in Int32(-1):Int32(1)
            for dy in Int32(-1):Int32(1)
                for dx in Int32(-1):Int32(1)
                    (dx == Int32(0) && dy == Int32(0) && dz == Int32(0)) && continue
                    nb = _coarse_neighbor_id(meta, cx, cy, cz, dx, dy, dz)
                    nb > Int32(0) || continue
                    slot = _coarse_slot(dx, dy, dz)
                    acc -= off_c[(slot - Int32(1)) * off_stride + c] * u[nb]
                end
            end
        end
        return acc
    end
end

# Single-block shared-memory SPD Chebyshev coarse solver (runs all K_c sweeps in
# ONE kernel launch when ncoarse <= CAP, auto-zeroing r_c on load).
function mg_coarse_solve_singleblock_kernel!(
    u_c::CuDeviceVector{T},
    r_c::CuDeviceVector{T},
    diag_c::CuDeviceVector{T},
    inv_diag_c::CuDeviceVector{T},
    off_c::CuDeviceVector{T},
    meta_dev::CuDeviceVector{CoarseGridMeta{D}},
    off_stride::Int32,
    alpha_c::T,
    beta_c::T,
    n_sweeps::Int32,
    flags::CuDeviceVector{Int32},
    ::Val{CAP},
) where {D, T, CAP}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    @inbounds meta = meta_dev[1]
    nc = meta.ncoarse
    tid = threadIdx().x
    bdim = blockDim().x

    sh_u = CuStaticSharedArray(T, CAP)
    sh_p = CuStaticSharedArray(T, CAP)
    sh_act = CuStaticSharedArray(Int32, CAP)
    sh_nact = CuStaticSharedArray(Int32, 1)

    if tid == Int32(1)
        @inbounds sh_nact[1] = Int32(0)
    end
    sync_threads()

    theta = T(0.5) * (beta_c + alpha_c)
    delta = T(0.5) * (beta_c - alpha_c)
    inv_theta = inv(theta)
    sigma1 = theta / delta
    rho_prev = inv(sigma1)

    c = tid
    @inbounds while c <= nc
        rc = r_c[c]
        invd = inv_diag_c[c]
        if invd != zero(T)
            pos = CUDA.atomic_add!(pointer(sh_nact, 1), Int32(1)) + Int32(1)
            sh_act[pos] = c
            u1 = inv_theta * invd * rc
            sh_u[c] = u1
            sh_p[c] = u1
        else
            sh_u[c] = zero(T)
            sh_p[c] = zero(T)
            u_c[c] = zero(T)
            r_c[c] = zero(T)
        end
        c += bdim
    end
    sync_threads()

    @inbounds nact = sh_nact[1]

    if D == 2 && nact <= bdim
        # Register-cached 2D fast path: each active thread holds its cell's diag, invd, r, p,
        # and all 8 off-diagonal weights in registers across all Chebyshev sweeps (0 global reads per sweep).
        active = tid <= nact
        c = Int32(1)
        invd = zero(T)
        rc = zero(T)
        dc = zero(T)
        p_reg = zero(T)
        u_reg = zero(T)
        w1 = zero(T); w2 = zero(T); w3 = zero(T); w4 = zero(T)
        w5 = zero(T); w6 = zero(T); w7 = zero(T); w8 = zero(T)
        n1 = Int32(1); n2 = Int32(1); n3 = Int32(1); n4 = Int32(1)
        n5 = Int32(1); n6 = Int32(1); n7 = Int32(1); n8 = Int32(1)
        @inbounds if active
            c = sh_act[tid]
            invd = inv_diag_c[c]
            rc = r_c[c]
            dc = diag_c[c]
            p_reg = sh_p[c]
            u_reg = sh_u[c]
            cx0, cy0 = _coarse_coords_from_id(meta, c)
            nb1 = _coarse_neighbor_id(meta, cx0, cy0, Int32(-1), Int32(-1))
            nb2 = _coarse_neighbor_id(meta, cx0, cy0, Int32(0),  Int32(-1))
            nb3 = _coarse_neighbor_id(meta, cx0, cy0, Int32(1),  Int32(-1))
            nb4 = _coarse_neighbor_id(meta, cx0, cy0, Int32(-1), Int32(0))
            nb5 = _coarse_neighbor_id(meta, cx0, cy0, Int32(1),  Int32(0))
            nb6 = _coarse_neighbor_id(meta, cx0, cy0, Int32(-1), Int32(1))
            nb7 = _coarse_neighbor_id(meta, cx0, cy0, Int32(0),  Int32(1))
            nb8 = _coarse_neighbor_id(meta, cx0, cy0, Int32(1),  Int32(1))
            w1 = nb1 > Int32(0) ? off_c[Int32(0) * off_stride + c] : zero(T)
            w2 = nb2 > Int32(0) ? off_c[Int32(1) * off_stride + c] : zero(T)
            w3 = nb3 > Int32(0) ? off_c[Int32(2) * off_stride + c] : zero(T)
            w4 = nb4 > Int32(0) ? off_c[Int32(3) * off_stride + c] : zero(T)
            w5 = nb5 > Int32(0) ? off_c[Int32(4) * off_stride + c] : zero(T)
            w6 = nb6 > Int32(0) ? off_c[Int32(5) * off_stride + c] : zero(T)
            w7 = nb7 > Int32(0) ? off_c[Int32(6) * off_stride + c] : zero(T)
            w8 = nb8 > Int32(0) ? off_c[Int32(7) * off_stride + c] : zero(T)
            n1 = nb1 > Int32(0) ? nb1 : Int32(1)
            n2 = nb2 > Int32(0) ? nb2 : Int32(1)
            n3 = nb3 > Int32(0) ? nb3 : Int32(1)
            n4 = nb4 > Int32(0) ? nb4 : Int32(1)
            n5 = nb5 > Int32(0) ? nb5 : Int32(1)
            n6 = nb6 > Int32(0) ? nb6 : Int32(1)
            n7 = nb7 > Int32(0) ? nb7 : Int32(1)
            n8 = nb8 > Int32(0) ? nb8 : Int32(1)
        end
        for _ in Int32(1):(n_sweeps - Int32(1))
            rho_k = inv(T(2) * sigma1 - rho_prev)
            γ = rho_k * rho_prev
            ω = T(2) * rho_k / delta
            rho_prev = rho_k
            @inbounds if active
                Au = dc * u_reg -
                    w1 * sh_u[n1] - w2 * sh_u[n2] - w3 * sh_u[n3] - w4 * sh_u[n4] -
                    w5 * sh_u[n5] - w6 * sh_u[n6] - w7 * sh_u[n7] - w8 * sh_u[n8]
                p_reg = γ * p_reg + ω * invd * (rc - Au)
                u_reg += p_reg
            end
            sync_threads()
            @inbounds if active
                sh_u[c] = u_reg
            end
            sync_threads()
        end
        @inbounds if active
            u_c[c] = u_reg
            r_c[c] = zero(T)
        end
        return nothing
    end

    for _ in Int32(1):(n_sweeps - Int32(1))
        rho_k = inv(T(2) * sigma1 - rho_prev)
        γ = rho_k * rho_prev
        ω = T(2) * rho_k / delta
        rho_prev = rho_k

        idx = tid
        @inbounds while idx <= nact
            c = sh_act[idx]
            invd = inv_diag_c[c]
            Au = _coarse_apply_at(sh_u, c, meta, diag_c, off_c, off_stride, Val(D))
            sh_p[c] = γ * sh_p[c] + ω * invd * (r_c[c] - Au)
            idx += bdim
        end
        sync_threads()

        idx = tid
        @inbounds while idx <= nact
            c = sh_act[idx]
            sh_u[c] += sh_p[c]
            idx += bdim
        end
        sync_threads()
    end

    idx = tid
    @inbounds while idx <= nact
        c = sh_act[idx]
        u_c[c] = sh_u[c]
        r_c[c] = zero(T)
        idx += bdim
    end
    return nothing
end

# Multi-block fallback coarse Chebyshev kernels (for ncoarse > _mg_sb_cap(T))
function mg_cheb_init_kernel!(
    u_c::CuDeviceVector{T},
    p_c::CuDeviceVector{T},
    r_c::CuDeviceVector{T},
    inv_diag_c::CuDeviceVector{T},
    meta_dev::CuDeviceVector{CoarseGridMeta{D}},
    inv_theta::T,
    flags::CuDeviceVector{Int32},
) where {D, T}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    c = _thread_id()
    nc = @inbounds meta_dev[1].ncoarse
    c <= nc || return nothing
    @inbounds begin
        u1 = inv_theta * inv_diag_c[c] * r_c[c]
        u_c[c] = u1
        p_c[c] = u1
    end
    return nothing
end

function mg_cheb_step_p_kernel!(
    p_c::CuDeviceVector{T},
    u_c::CuDeviceVector{T},
    r_c::CuDeviceVector{T},
    diag_c::CuDeviceVector{T},
    inv_diag_c::CuDeviceVector{T},
    off_c::CuDeviceVector{T},
    meta_dev::CuDeviceVector{CoarseGridMeta{D}},
    off_stride::Int32,
    γ::T,
    ω::T,
    flags::CuDeviceVector{Int32},
) where {D, T}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    c = _thread_id()
    @inbounds meta = meta_dev[1]
    c <= meta.ncoarse || return nothing
    @inbounds begin
        invd = inv_diag_c[c]
        if invd != zero(T)
            Au = _coarse_apply_at(u_c, c, meta, diag_c, off_c, off_stride, Val(D))
            p_c[c] = γ * p_c[c] + ω * invd * (r_c[c] - Au)
        else
            p_c[c] = zero(T)
        end
    end
    return nothing
end

function mg_cheb_step_fused_kernel!(
    u_out::CuDeviceVector{T},
    p_c::CuDeviceVector{T},
    u_in::CuDeviceVector{T},
    r_c::CuDeviceVector{T},
    diag_c::CuDeviceVector{T},
    inv_diag_c::CuDeviceVector{T},
    off_c::CuDeviceVector{T},
    meta_dev::CuDeviceVector{CoarseGridMeta{D}},
    off_stride::Int32,
    γ::T,
    ω::T,
    flags::CuDeviceVector{Int32},
) where {D, T}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    c = _thread_id()
    @inbounds meta = meta_dev[1]
    c <= meta.ncoarse || return nothing
    @inbounds begin
        invd = inv_diag_c[c]
        if invd != zero(T)
            Au = _coarse_apply_at(u_in, c, meta, diag_c, off_c, off_stride, Val(D))
            p_new = γ * p_c[c] + ω * invd * (r_c[c] - Au)
            p_c[c] = p_new
            u_out[c] = u_in[c] + p_new
        else
            p_c[c] = zero(T)
            u_out[c] = zero(T)
        end
    end
    return nothing
end

function mg_cheb_step_u_kernel!(
    u_c::CuDeviceVector{T},
    p_c::CuDeviceVector{T},
    meta_dev::CuDeviceVector{CoarseGridMeta{D}},
    flags::CuDeviceVector{Int32},
) where {D, T}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    c = _thread_id()
    nc = @inbounds meta_dev[1].ncoarse
    c <= nc || return nothing
    @inbounds u_c[c] += p_c[c]
    return nothing
end

# Symmetric multiplicative V-cycle kernels (SPD for any fixed symmetric coarse Cheb):
# 1. Restrict updated residual r_c = Pᵀ (r - A z_1) with warp-level aggregation
function mg_vcycle_restrict_kernel!(
    r_c::CuDeviceVector{T},
    r::CuDeviceVector{T},
    Az::CuDeviceVector{T},
    coarse_id::CuDeviceVector{Int32},
    n_fluid_dev,
    flags::CuDeviceVector{Int32},
) where {T}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, length(r) % Int32)
    res = zero(T)
    ci_val = Int32(0)
    if i <= n_lim
        @inbounds begin
            ci_val = coarse_id[i]
            if ci_val > Int32(0)
                res = r[i] - Az[i]
            end
        end
    end
    _warp_add_coarse!(r_c, ci_val, res)
    return nothing
end

# 2. Prolongate coarse correction: z_2 = z_1 + P u_c
function mg_vcycle_prolong_kernel!(
    z::CuDeviceVector{T},
    coarse_id::CuDeviceVector{Int32},
    u_c::CuDeviceVector{T},
    n_fluid_dev,
    flags::CuDeviceVector{Int32},
) where {T}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, length(z) % Int32)
    i <= n_lim || return nothing
    @inbounds begin
        ci = coarse_id[i]
        if ci > Int32(0)
            z[i] += u_c[ci]
        end
    end
    return nothing
end

# 3. Damped Jacobi post-smooth + ⟨r, z⟩ reduction:
# z = z_2 + ω * inv_diag * (r - A z_2)
function mg_vcycle_postsmooth_dot_kernel!(
    z::CuDeviceVector{T},
    d::CuDeviceVector{T},
    r::CuDeviceVector{T},
    Az::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    omega::T,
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
            zi = z[i] + omega * inv_diag[i] * (ri - Az[i])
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

# Additive 2-level prolongation + Jacobi smoother + ⟨r, z⟩ reduction:
# z_i = inv_diag_i * r_i + u_c[coarse_id[i]]
function pcg_mg_prolong_dot_kernel!(
    z,
    d::CuDeviceVector{T},
    r::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    coarse_id::CuDeviceVector{Int32},
    u_c::CuDeviceVector{T},
    n_fluid_dev,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    ::Val{TargetBank},
    ::Val{InitD},
) where {T, TargetBank, InitD}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, length(r) % Int32)
    rz_c = zero(T)
    if i <= n_lim
        @inbounds begin
            ri = r[i]
            ci = coarse_id[i]
            uc = ci > Int32(0) ? u_c[ci] : zero(T)
            zi = inv_diag[i] * ri + uc
            z === nothing || (z[i] = zi)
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

function ppe_mask_pressure_kernel!(
    Pressure::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    ParticleType::CuDeviceVector,
    GroupMarker,
    open_cfg,
    use_dirichlet::Bool,
) where {T}
    i = _thread_id()
    i <= length(Pressure) || return nothing
    @inbounds begin
        pti = Int32(ParticleType[i])
        grpi = _group_at(GroupMarker, i)
        keep = _is_interior_fluid(open_cfg, pti, grpi) && (!use_dirichlet || free_surface[i] == UInt8(0))
        if !keep
            Pressure[i] = zero(T)
        end
    end
    return nothing
end

function ppe_set_dirichlet_pressure_kernel!(
    Pressure::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    n_fluid_dev,
    open_cfg,
    rho0::T,
    g_scalar::T,
    incremental::Bool = false,
    flags = nothing,
    guarded::Bool = false,
) where {D, T, TP}
    if guarded
        flags === nothing && return nothing
        @inbounds begin
            (_ppe_pipeline_finished(flags) && flags[FL_N_DIR] > Int32(0)) || return nothing
        end
    end
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, length(Pressure) % Int32)
    i <= n_lim || return nothing
    @inbounds begin
        pti = n_fluid_dev === nothing ? Int32(ParticleType[i]) : Int32(Fluid)
        grpi = _group_at(GroupMarker, i)
        fs = free_surface[i]
        if !incremental && fs == UInt8(2) && pti == Int32(Fluid) && _is_outlet_buffer(open_cfg, grpi)
            Pressure[i] = _outlet_pressure(open_cfg, Position[i], rho0, g_scalar)
        elseif !_is_interior_fluid(open_cfg, pti, grpi) || fs != UInt8(0)
            Pressure[i] = zero(T)
        end
    end
    return nothing
end

# -----------------------------------------------------------------------------
# 5. Open-Boundary Inlet Pressure Extrapolation, Outlet Velocity & Adami Walls
# -----------------------------------------------------------------------------

function isph_open_inlet_pressure_kernel!(
    Pressure::CuDeviceVector{T},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker::CuDeviceVector,
    CellStart::CuDeviceVector{Int32},
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    rho0::T,
    g_scalar::T,
    grav::SVector{D, T},
    clamp_negative::Bool,
    flow,
    ::Val{Partitioned} = Val(false),
) where {D, T, TP, Partitioned}
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, length(Position) % Int32)
    i <= n_lim || return nothing
    @inbounds begin
        pti = Int32(ParticleType[i])
        grpi = Int32(GroupMarker[i])
        if pti != Int32(Fluid) || !_is_inlet_buffer(flow, grpi)
            return nothing
        end
        xi = Position[i]
        fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
    end
    grid = load_grid(gridarg)
    R = reach(grid)
    Rx = x_reach(grid)
    # Sample right on the inlet plane for true zero-normal-gradient (∂p/∂n = 0)
    # extension across all buffer layers without a mirrored tent kink.
    ghost = flow isa OpenChannel ?
        channel_ghost(flow, xi, true, 1) :
        SVector{2, TP}(xi[1], TP(flow.inlet[3]))
    cg = cell_coords(ghost, bin_scale(grid, TP(SimKernel.H⁻¹)))
    lx = cg[1] - grid.origin[1]
    ly = cg[2] - grid.origin[2]
    lz = D == 3 ? cg[3] - grid.origin[3] : Int32(0)
    xlo = max(Int32(0), lx - Rx)
    xhi = min(grid.dims[1] - Int32(1), lx + Rx)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    num = zero(T)
    den = zero(T)
    @inbounds if xlo <= xhi
        for dz in dz_lo:dz_hi
            z = lz + dz
            (D == 2 || (Int32(0) <= z < grid.dims[3])) || continue
            zbase = D == 3 ? grid.dims[1] * grid.dims[2] * z : Int32(0)
            for dy in -R:R
                y = ly + dy
                (Int32(0) <= y < grid.dims[2]) || continue
                first_cell = Int32(1) + xlo + grid.dims[1] * y + zbase
                jlo = max(CellStart[first_cell] + Int32(1), fz_start)
                jhi = CellStart[first_cell + (xhi - xlo) + Int32(1)]
                for j in jlo:jhi
                    if _is_interior_fluid(flow, Int32(ParticleType[j]), Int32(GroupMarker[j]))
                        xj = Position[j]
                        delta = SVector{D, T}(xj - ghost)
                        d2 = sum(abs2, delta)
                        if d2 <= SimKernel.H²
                            w = Wᵢⱼ(SimKernel, CUDA.sqrt(d2) * SimKernel.h⁻¹)
                            p_ext = flow isa OpenChannel ? (Pressure[j] + rho0 * dot(grav, SVector{D, T}(xi - xj))) : Pressure[j]
                            num += p_ext * w
                            den += w
                        end
                    end
                end
            end
        end
    end
    p_in = den > T(1e-12) ? (num / den) : _outlet_pressure(flow, xi, rho0, g_scalar)
    if clamp_negative && flow.outlet_pressure >= zero(T) && p_in < zero(T)
        p_in = zero(T)
    end
    @inbounds Pressure[i] = p_in
    return nothing
end

function isph_open_boundary_values_kernel!(
    Velocity::AbstractVector{SVector{D, T}},
    Pressure::CuDeviceVector{T},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker::CuDeviceVector,
    CellStart::CuDeviceVector{Int32},
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    rho0::T,
    g_scalar::T,
    flow,
    ::Val{Partitioned} = Val(false),
) where {D, T, TP, Partitioned}
    i = _thread_id()
    i <= length(Position) || return nothing
    @inbounds begin
        pti = Int32(ParticleType[i])
        if pti == Int32(Frozen)
            Velocity[i] = zero(SVector{D, T})
            Pressure[i] = zero(T)
            return nothing
        end
        pti == Int32(Fluid) || return nothing
        grpi = Int32(GroupMarker[i])
        if _is_inlet_buffer(flow, grpi)
            Velocity[i] = _inlet_velocity(flow, Val(D), T)
            return nothing
        end
        _is_outlet_buffer(flow, grpi) || return nothing
        xi = Position[i]
        prev_v = Velocity[i]
        fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
    end
    grid = load_grid(gridarg)
    R = reach(grid)
    Rx = x_reach(grid)
    ghost = flow isa OpenChannel ? channel_ghost(flow, xi, false, 1) :
        setindex(xi, TP(grpi == Int32(3) ? flow.outlets[1] : flow.outlets[2]), 1)
    cg = cell_coords(ghost, bin_scale(grid, TP(SimKernel.H⁻¹)))
    lx = cg[1] - grid.origin[1]
    ly = cg[2] - grid.origin[2]
    lz = D == 3 ? cg[3] - grid.origin[3] : Int32(0)
    xlo = max(Int32(0), lx - Rx)
    xhi = min(grid.dims[1] - Int32(1), lx + Rx)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    v_num = zero(SVector{D, T})
    den = zero(T)
    @inbounds if xlo <= xhi
        for dz in dz_lo:dz_hi
            z = lz + dz
            (D == 2 || (Int32(0) <= z < grid.dims[3])) || continue
            zbase = D == 3 ? grid.dims[1] * grid.dims[2] * z : Int32(0)
            for dy in -R:R
                y = ly + dy
                (Int32(0) <= y < grid.dims[2]) || continue
                first_cell = Int32(1) + xlo + grid.dims[1] * y + zbase
                jlo = max(CellStart[first_cell] + Int32(1), fz_start)
                jhi = CellStart[first_cell + (xhi - xlo) + Int32(1)]
                for j in jlo:jhi
                    if _is_interior_fluid(flow, Int32(ParticleType[j]), Int32(GroupMarker[j]))
                        delta = SVector{D, T}(Position[j] - ghost)
                        d2 = sum(abs2, delta)
                        if d2 <= SimKernel.H²
                            w = Wᵢⱼ(SimKernel, CUDA.sqrt(d2) * SimKernel.h⁻¹)
                            v_num += w * Velocity[j]
                            den += w
                        end
                    end
                end
            end
        end
    end
    @inbounds begin
        Velocity[i] = den > T(1e-12) ? (v_num / den) : prev_v
        Pressure[i] = _outlet_pressure(flow, xi, rho0, g_scalar)
    end
    return nothing
end

@inline function _wall_particle_acceleration(
    pti::Int32,
    xi::SVector{D, TP},
    i::Int32,
    WallAcceleration,
    Velocity,
    GroupMarker,
    step,
    motion,
    prescribed_motion,
    coefficient_slot::Int32,
    floating_state,
    zero_acc::SVector{D, T},
) where {D, T, TP}
    if WallAcceleration !== nothing
        return @inbounds SVector{D, T}(WallAcceleration[i])
    elseif pti == Int32(Moving)
        a_m = (motion !== nothing && GroupMarker !== nothing && step !== nothing && Velocity !== nothing) ?
            @inbounds(wall_acceleration(motion, GroupMarker, i, step, Velocity[i])) : zero_acc
        a_p = (prescribed_motion !== nothing && GroupMarker !== nothing) ?
            prescribed_wall_acceleration(prescribed_motion, _group_at(GroupMarker, i), coefficient_slot, xi, zero_acc) : zero_acc
        return a_m + a_p
    elseif pti == Int32(Floating)
        if floating_state !== nothing && step !== nothing
            return SVector{D, T}(floating_wall_acceleration(floating_state, xi, i, step))
        end
        return zero_acc
    end
    return zero_acc
end

function adami_wall_pressure_kernel!(
    Pressure::CuDeviceVector{T},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    CellStart::CuDeviceVector{Int32},
    CellID,
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    rho0::T,
    grav::SVector{D, T},
    clamp_negative::Bool,
    WallAcceleration,
    Velocity,
    GroupMarker,
    step,
    motion,
    prescribed_motion,
    coefficient_slot::Int32,
    floating_state,
    per,
    ::Val{Partitioned} = Val(false),
    ::Val{SphClip} = Val(false),
    wall_stamp = nothing,
    stamp_val::Int32 = Int32(0),
    active_walls = nothing,
) where {D, T, TP, Partitioned, SphClip}
    tid = _thread_id()
    n_tot = length(Position) % Int32
    i = if active_walls !== nothing
        tid <= active_wall_count(active_walls) || return nothing
        active_wall_index(active_walls, tid)
    elseif Partitioned && n_fluid_dev !== nothing
        idx = (@inbounds n_fluid_dev[1]) + tid
        idx <= n_tot || return nothing
        idx
    else
        tid <= n_tot || return nothing
        tid
    end
    @inbounds begin
        if wall_stamp !== nothing && wall_stamp[i] != stamp_val
            Pressure[i] = zero(T)
            return nothing
        end
        pti = Int32(ParticleType[i])
        if !Partitioned && pti == Int32(Fluid)
            return nothing
        end
        if pti == Int32(Frozen)
            Pressure[i] = zero(T)
            return nothing
        end
        xi = Position[i]
        fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
    end
    grid = load_grid(gridarg)
    R = typeof(grid).parameters[2]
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
    num_p = zero(T)
    num_x = zero(SVector{D, T})
    den = zero(T)
    nimg = _periodic_shift_count(per)
    @inbounds for img in Int32(1):nimg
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
                    if !Partitioned
                        Int32(ParticleType[j]) == Int32(Fluid) || continue
                    end
                    xij = SVector{D, T}(xq - Position[j])
                    d2 = sum(abs2, xij)
                    (zero(T) < d2 < SimKernel.H²) || continue
                    q = CUDA.sqrt(d2) * SimKernel.h⁻¹
                    w = Wᵢⱼ(SimKernel, q)
                    # Adami et al. (2012) Eq. 27 (wall acceleration hoisted out of pair loop):
                    # p_w = (∑ p_f W_wf + ρ₀ ((g - a_w) ⋅ ∑ x_wf W_wf)) / ∑ W_wf
                    num_p += Pressure[j] * w
                    num_x += xij * w
                    den += w
                end
            end
        end
    end
    pw = if den > T(1e-12)
        aw = _wall_particle_acceleration(
            pti, xi, i, WallAcceleration, Velocity, GroupMarker, step,
            motion, prescribed_motion, coefficient_slot, floating_state, zero(grav),
        )
        (num_p + rho0 * dot(grav - aw, num_x)) / den
    else
        zero(T)
    end
    if clamp_negative && pw < zero(T)
        pw = zero(T)
    end
    @inbounds Pressure[i] = pw
    return nothing
end

# -----------------------------------------------------------------------------
# 6. Pressure-Gradient Projection + Pairwise Boundary/Floating Force Kernel
# -----------------------------------------------------------------------------

function ppe_project_kernel!(
    AccProj::CuDeviceVector{SVector{D, T}},
    AccTotal::AbstractVector{SVector{D, T}},
    Pressure::CuDeviceVector{T},
    Position::CuDeviceVector{SVector{D, TP}},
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
    use_difference::Bool,
    use_adami::Bool,
    boundary_forces::Bool,
    accumulate_total::Bool,
    open_cfg,
    per,
    ::Val{TargetMode} = Val(0), # 0=all, 1=fluid-only (partitioned), 2=wall-only (partitioned)
    ::Val{SphClip} = Val(false),
    ::Val{Renorm} = Val(false),
    renorm_min_eig::T = T(0.25),
    free_surface_mask = nothing,
    row_masks = nothing,
) where {D, T, TP, TargetMode, SphClip, Renorm}
    tid = _thread_id()
    Partitioned = WallCellStart !== nothing
    n_tot = length(Position) % Int32
    i = if Partitioned && TargetMode == 1
        nf = _target_fluid_count(n_fluid_dev, n_tot)
        tid <= nf || return nothing
        tid
    elseif Partitioned && TargetMode == 2
        nf = _target_fluid_count(n_fluid_dev, n_tot)
        idx = nf + tid
        idx <= n_tot || return nothing
        idx
    else
        tid <= n_tot || return nothing
        tid
    end
    @inbounds begin
        pti = (Partitioned && TargetMode == 1) ? Int32(Fluid) : Int32(ParticleType[i])
        grpi = _group_at(GroupMarker, i)
    end
    is_fluid = TargetMode == 2 ? false : _is_interior_fluid(open_cfg, pti, grpi)
    is_active_body = TargetMode == 1 ? false : ((pti == Int32(Moving) || pti == Int32(Floating)) || (boundary_forces && pti == Int32(Fixed)))
    if !is_fluid && !is_active_body
        @inbounds AccProj[i] = zero(SVector{D, T})
        return nothing
    end
    grid = load_grid(gridarg)
    R = typeof(grid).parameters[2]
    @inbounds begin
        xi = Position[i]
        pi = Pressure[i]
        fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
    end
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
    coeff = -m0 / (rho0 * rho0)
    ap = zero(SVector{D, T})
    B_renorm = _zero_sym_b(Val(D), T)
    do_fs_shepard = (free_surface_mask !== nothing) && is_fluid && !use_difference && !Renorm &&
                    (@inbounds free_surface_mask[i] == UInt8(1))
    w_sum = do_fs_shepard ? vol0 * Wᵢⱼ(SimKernel, zero(T)) : one(T)
    nimg = _periodic_shift_count(per)
    @inbounds for img in Int32(1):nimg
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

        # Pass 1: Fluid neighbors (or all neighbors if unpartitioned)
        for dz in dz_lo:dz_hi
            r_z², ok_dz = use_clip ? _ppe_sph_clip_dz_r2(rel, rel_ok, s, SimKernel, dz, clip_δ) : (zero(T), false)
            zoff = dz * ny
            for dy in Int32(-R):Int32(R)
                if row_masks !== nothing
                    r = D == 2 ? dy + Int32(2) : Int32(3) * (dz + Int32(1)) + dy + Int32(2)
                    jlo, jhi, bits, scan = _ppe_decode_mask(grid, CellStart, c, r, row_masks[i, r])
                else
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
                    scan = true
                end
                j = jlo - Int32(1)
                while scan ? j < jhi : !iszero(bits)
                    if scan
                        j += Int32(1)
                    else
                        j = jlo + Int32(trailing_zeros(bits))
                        bits &= bits - one(bits)
                    end
                    (img == Int32(1) && j == i) && continue
                    ptj = Partitioned ? Int32(Fluid) : Int32(ParticleType[j])
                    if !Partitioned
                        ptj == Int32(Frozen) && continue
                        (!is_fluid && ptj != Int32(Fluid)) && continue
                    end
                    xij = SVector{D, T}(xq - Position[j])
                    d2 = sum(abs2, xij)
                    scan && !(zero(T) < d2 < SimKernel.H²) && continue
                    dij = CUDA.sqrt(d2)
                    q = dij * SimKernel.h⁻¹
                    if do_fs_shepard
                        w_sum += vol0 * Wᵢⱼ(SimKernel, q)
                    end
                    p_term = if is_fluid
                        pj = (ptj == Int32(Fluid) || use_adami) ? Pressure[j] : pi
                        use_difference ? (pj - pi) : (pi + pj)
                    else
                        pj_f = Pressure[j]
                        pw_i = use_adami ? pi : pj_f
                        pw_i + pj_f
                    end
                    if has_radial_gradient(SimKernel)
                        rf = radial_gradient_factor(SimKernel, q, dij)
                        ap += (coeff * p_term * rf) * xij
                        if Renorm && is_fluid
                            B_renorm = _accum_sym_b_radial(B_renorm, xij, -vol0 * rf)
                        end
                    else
                        gW = ∇Wᵢⱼ(SimKernel, q, xij)
                        ap += (coeff * p_term) * gW
                        if Renorm && is_fluid
                            B_renorm = _accum_sym_b(B_renorm, xij, vol0 * gW)
                        end
                    end
                end
            end
        end

        # Pass 2: Fluid-Wall neighbors when partitioned
        if Partitioned && is_fluid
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
                        dij = CUDA.sqrt(d2)
                        q = dij * SimKernel.h⁻¹
                        if do_fs_shepard
                            w_sum += vol0 * Wᵢⱼ(SimKernel, q)
                        end
                        pj = use_adami ? Pressure[j] : pi
                        p_term = use_difference ? (pj - pi) : (pi + pj)
                        if has_radial_gradient(SimKernel)
                            rf = radial_gradient_factor(SimKernel, q, dij)
                            ap += (coeff * p_term * rf) * xij
                            if Renorm
                                B_renorm = _accum_sym_b_radial(B_renorm, xij, -vol0 * rf)
                            end
                        else
                            gW = ∇Wᵢⱼ(SimKernel, q, xij)
                            ap += (coeff * p_term) * gW
                            if Renorm
                                B_renorm = _accum_sym_b(B_renorm, xij, vol0 * gW)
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
                            dij = CUDA.sqrt(d2)
                            q = dij * SimKernel.h⁻¹
                            if do_fs_shepard
                                w_sum += vol0 * Wᵢⱼ(SimKernel, q)
                            end
                            pj = use_adami ? Pressure[j] : pi
                            p_term = use_difference ? (pj - pi) : (pi + pj)
                            if has_radial_gradient(SimKernel)
                                rf = radial_gradient_factor(SimKernel, q, dij)
                                ap += (coeff * p_term * rf) * xij
                                if Renorm
                                    B_renorm = _accum_sym_b_radial(B_renorm, xij, -vol0 * rf)
                                end
                            else
                                gW = ∇Wᵢⱼ(SimKernel, q, xij)
                                ap += (coeff * p_term) * gW
                                if Renorm
                                    B_renorm = _accum_sym_b(B_renorm, xij, vol0 * gW)
                                end
                            end
                        end
                    end
                end
            end
        end
    end
    if Renorm && is_fluid
        ap = _sym_solve_or_fallback(B_renorm, ap, renorm_min_eig)
    elseif do_fs_shepard
        ap = ap * inv(clamp(w_sum, T(0.5), one(T)))
    end
    @inbounds begin
        AccProj[i] = ap
        if accumulate_total
            AccTotal[i] = AccTotal[i] + ap
        end
    end
    return nothing
end

# -----------------------------------------------------------------------------
# 7. Free-Surface-Safe 2nd-Order Lind et al. (2012) Fickian Shifting Kernel
# -----------------------------------------------------------------------------

@inline _zero_sym_b(::Val{2}, ::Type{T}) where {T} = SVector{3, T}(zero(T), zero(T), zero(T))
@inline _zero_sym_b(::Val{3}, ::Type{T}) where {T} = SVector{6, T}(zero(T), zero(T), zero(T), zero(T), zero(T), zero(T))

@inline function _accum_sym_b(B::SVector{3, T}, x::SVector{2, T}, g_vol::SVector{2, T}) where {T}
    return SVector{3, T}(
        B[1] - x[1] * g_vol[1],
        B[2] - T(0.5) * (x[1] * g_vol[2] + x[2] * g_vol[1]),
        B[3] - x[2] * g_vol[2],
    )
end

@inline function _accum_sym_b(B::SVector{6, T}, x::SVector{3, T}, g_vol::SVector{3, T}) where {T}
    return SVector{6, T}(
        B[1] - x[1] * g_vol[1],
        B[2] - T(0.5) * (x[1] * g_vol[2] + x[2] * g_vol[1]),
        B[3] - T(0.5) * (x[1] * g_vol[3] + x[3] * g_vol[1]),
        B[4] - x[2] * g_vol[2],
        B[5] - T(0.5) * (x[2] * g_vol[3] + x[3] * g_vol[2]),
        B[6] - x[3] * g_vol[3],
    )
end

@inline function _accum_sym_b_radial(B::SVector{3, T}, x::SVector{2, T}, w_b::T) where {T}
    wx1 = w_b * x[1]
    return SVector{3, T}(
        B[1] + wx1 * x[1],
        B[2] + wx1 * x[2],
        B[3] + w_b * x[2] * x[2],
    )
end

@inline function _accum_sym_b_radial(B::SVector{6, T}, x::SVector{3, T}, w_b::T) where {T}
    wx1 = w_b * x[1]
    wx2 = w_b * x[2]
    return SVector{6, T}(
        B[1] + wx1 * x[1],
        B[2] + wx1 * x[2],
        B[3] + wx1 * x[3],
        B[4] + wx2 * x[2],
        B[5] + wx2 * x[3],
        B[6] + w_b * x[3] * x[3],
    )
end

# Accumulate symmetric off-diagonal sums of Gᵢ = ∑ⱼ Vⱼ (vⱼ - vᵢ) ⊗ ∇ᵢWᵢⱼ so that
# tr(Lᵢ Gᵢ) = L₁₁ G₁₁ + L₁₂ (G₁₂ + G₂₁) + ... recovers ∑ⱼ Vⱼ (vⱼ - vᵢ) ⋅ (Lᵢ ∇ᵢWᵢⱼ)
# in a single neighbor pass when Lᵢ = Bᵢ⁻¹ is symmetric.
@inline function _accum_sym_g(G::SVector{3, T}, dv::SVector{2, T}, g_vol::SVector{2, T}) where {T}
    return SVector{3, T}(
        G[1] + dv[1] * g_vol[1],
        G[2] + dv[1] * g_vol[2] + dv[2] * g_vol[1],
        G[3] + dv[2] * g_vol[2],
    )
end

@inline function _accum_sym_g(G::SVector{6, T}, dv::SVector{3, T}, g_vol::SVector{3, T}) where {T}
    return SVector{6, T}(
        G[1] + dv[1] * g_vol[1],
        G[2] + dv[1] * g_vol[2] + dv[2] * g_vol[1],
        G[3] + dv[1] * g_vol[3] + dv[3] * g_vol[1],
        G[4] + dv[2] * g_vol[2],
        G[5] + dv[2] * g_vol[3] + dv[3] * g_vol[2],
        G[6] + dv[3] * g_vol[3],
    )
end

@inline function _accum_sym_g_radial(G::SVector{3, T}, dv::SVector{2, T}, x::SVector{2, T}, w_g::T) where {T}
    wx1 = w_g * x[1]
    wx2 = w_g * x[2]
    return SVector{3, T}(
        G[1] + dv[1] * wx1,
        G[2] + dv[1] * wx2 + dv[2] * wx1,
        G[3] + dv[2] * wx2,
    )
end

@inline function _accum_sym_g_radial(G::SVector{6, T}, dv::SVector{3, T}, x::SVector{3, T}, w_g::T) where {T}
    wx1 = w_g * x[1]
    wx2 = w_g * x[2]
    wx3 = w_g * x[3]
    return SVector{6, T}(
        G[1] + dv[1] * wx1,
        G[2] + dv[1] * wx2 + dv[2] * wx1,
        G[3] + dv[1] * wx3 + dv[3] * wx1,
        G[4] + dv[2] * wx2,
        G[5] + dv[2] * wx3 + dv[3] * wx2,
        G[6] + dv[3] * wx3,
    )
end

@inline function _sym_renorm_div(B::SVector{3, T}, G::SVector{3, T}, min_eig::T) where {T}
    raw_div = G[1] + G[3]
    _sym_min_eigenvalue(B) >= min_eig || return raw_div
    detB = B[1] * B[3] - B[2] * B[2]
    abs(detB) > T(1e-6) || return raw_div
    inv_det = inv(detB)
    return (B[3] * G[1] - B[2] * G[2] + B[1] * G[3]) * inv_det
end

@inline function _sym_renorm_div(B::SVector{6, T}, G::SVector{6, T}, min_eig::T) where {T}
    raw_div = G[1] + G[4] + G[6]
    _sym_min_eigenvalue(B) >= min_eig || return raw_div
    b11, b12, b13, b22, b23, b33 = B[1], B[2], B[3], B[4], B[5], B[6]
    c11 = b22 * b33 - b23 * b23
    c12 = b13 * b23 - b12 * b33
    c13 = b12 * b23 - b13 * b22
    c22 = b11 * b33 - b13 * b13
    c23 = b12 * b13 - b11 * b23
    c33 = b11 * b22 - b12 * b12
    detB = b11 * c11 + b12 * c12 + b13 * c13
    abs(detB) > T(1e-6) || return raw_div
    inv_det = inv(detB)
    return (c11 * G[1] + c12 * G[2] + c13 * G[3] + c22 * G[4] + c23 * G[5] + c33 * G[6]) * inv_det
end

@inline function _sym_min_eigenvalue(B::SVector{3, T}) where {T}
    m = T(0.5) * (B[1] + B[3])
    d = T(0.5) * (B[1] - B[3])
    return m - CUDA.sqrt(d * d + B[2] * B[2])
end

@inline function _sym_min_eigenvalue(B::SVector{6, T}) where {T}
    b11, b12, b13, b22, b23, b33 = B[1], B[2], B[3], B[4], B[5], B[6]
    p1 = b12 * b12 + b13 * b13 + b23 * b23
    if p1 <= T(1e-12)
        return min(b11, min(b22, b33))
    end
    q = (b11 + b22 + b33) / T(3)
    d11 = b11 - q
    d22 = b22 - q
    d33 = b33 - q
    p2 = d11 * d11 + d22 * d22 + d33 * d33 + T(2) * p1
    p = CUDA.sqrt(p2 / T(6))
    inv_p = inv(p)
    k11 = d11 * inv_p
    k12 = b12 * inv_p
    k13 = b13 * inv_p
    k22 = d22 * inv_p
    k23 = b23 * inv_p
    k33 = d33 * inv_p
    detK = k11 * (k22 * k33 - k23 * k23) -
           k12 * (k12 * k33 - k23 * k13) +
           k13 * (k12 * k23 - k22 * k13)
    r = clamp(T(0.5) * detK, -one(T), one(T))
    phi = acos(r) / T(3)
    return q + T(2) * p * cos(phi + T(2 * pi / 3))
end

@inline function _sym_solve_or_fallback(B::SVector{3, T}, rhs::SVector{2, T}, min_eig::T) where {T}
    _sym_min_eigenvalue(B) >= min_eig || return rhs
    detB = B[1] * B[3] - B[2] * B[2]
    abs(detB) > T(1e-6) || return rhs
    inv_det = inv(detB)
    return SVector{2, T}(
        (B[3] * rhs[1] - B[2] * rhs[2]) * inv_det,
        (-B[2] * rhs[1] + B[1] * rhs[2]) * inv_det,
    )
end

@inline function _sym_solve_or_fallback(B::SVector{6, T}, rhs::SVector{3, T}, min_eig::T) where {T}
    _sym_min_eigenvalue(B) >= min_eig || return rhs
    b11, b12, b13, b22, b23, b33 = B[1], B[2], B[3], B[4], B[5], B[6]
    c11 = b22 * b33 - b23 * b23
    c12 = b13 * b23 - b12 * b33
    c13 = b12 * b23 - b13 * b22
    c22 = b11 * b33 - b13 * b13
    c23 = b12 * b13 - b11 * b23
    c33 = b11 * b22 - b12 * b12
    detB = b11 * c11 + b12 * c12 + b13 * c13
    abs(detB) > T(1e-6) || return rhs
    inv_det = inv(detB)
    return SVector{3, T}(
        (c11 * rhs[1] + c12 * rhs[2] + c13 * rhs[3]) * inv_det,
        (c12 * rhs[1] + c22 * rhs[2] + c23 * rhs[3]) * inv_det,
        (c13 * rhs[1] + c23 * rhs[2] + c33 * rhs[3]) * inv_det,
    )
end

function isph_shift_kernel!(
    Shift::CuDeviceVector{SVector{D, T}},
    VelShift,
    free_surface::CuDeviceVector{UInt8},
    Position::CuDeviceVector{SVector{D, TP}},
    Velocity,
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    WallCellStart,
    WallRowMask,
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    m0::T,
    rho0::T,
    dx_nom::T,
    shift_coeff::T,
    max_shift::T,
    use_fs::Bool,
    wall_normal_proj::Bool,
    open_cfg,
    per,
    ::Val{SphClip} = Val(false),
) where {D, T, TP, SphClip}
    i = _thread_id()
    Partitioned = WallCellStart !== nothing
    n_lim = _target_fluid_count(n_fluid_dev, length(Position) % Int32)
    i <= n_lim || return nothing
    do_vel = (Velocity !== nothing) && (VelShift !== nothing)
    @inbounds begin
        pti = Partitioned ? Int32(Fluid) : Int32(ParticleType[i])
        grpi = _group_at(GroupMarker, i)
        if !_is_interior_fluid(open_cfg, pti, grpi) || (use_fs && free_surface[i] == UInt8(1))
            Shift[i] = zero(SVector{D, T})
            if do_vel
                VelShift[i] = zero(SVector{D, T})
            end
            return nothing
        end
        xi = Position[i]
        fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
    end
    grid = load_grid(gridarg)
    R = typeof(grid).parameters[2]
    vi = do_vel ? (@inbounds Velocity[i]) : zero(SVector{D, T})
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
    gradC = zero(SVector{D, T})
    wall_dir = zero(SVector{D, T})
    d2_wall_min = SimKernel.H²
    xij_wall_min = zero(SVector{D, T})
    B = _zero_sym_b(Val(D), T)
    G = zero(SMatrix{D, D, T})
    nimg = _periodic_shift_count(per)
    @inbounds for img in Int32(1):nimg
        ok, sh = _periodic_shift(xi, H_p, per, img)
        ok || continue
        xq = xi + sh
        cg = cell_coords(xq, inv_s)
        c = linear_cell(grid, cg)
        rel = use_clip ? SVector{D, T}(xq - cell_anchor(cg, s, TP)) : zero(SVector{D, T})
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
                for j in jlo:jhi
                    (img == Int32(1) && j == i) && continue
                    ptj = Partitioned ? Int32(Fluid) : Int32(ParticleType[j])
                    (!Partitioned && ptj == Int32(Frozen)) && continue
                    xij = SVector{D, T}(xq - Position[j])
                    d2 = sum(abs2, xij)
                    (zero(T) < d2 < SimKernel.H²) || continue
                    dij = CUDA.sqrt(d2)
                    q = dij * SimKernel.h⁻¹
                    if has_radial_gradient(SimKernel)
                        w_g = vol0 * radial_gradient_factor(SimKernel, q, dij)
                        g_vol = w_g * xij
                        gradC += g_vol
                        if !Partitioned && wall_normal_proj && ptj != Int32(Fluid)
                            wall_dir += g_vol
                            if d2 < d2_wall_min
                                d2_wall_min = d2
                                xij_wall_min = xij
                            end
                        end
                        if do_vel || use_fs
                            B = _accum_sym_b_radial(B, xij, -w_g)
                        end
                        if do_vel
                            dv = Velocity[j] - vi
                            G += dv * g_vol'
                        end
                    else
                        g_vol = vol0 * ∇Wᵢⱼ(SimKernel, q, xij)
                        gradC += g_vol
                        if !Partitioned && wall_normal_proj && ptj != Int32(Fluid)
                            wall_dir += g_vol
                            if d2 < d2_wall_min
                                d2_wall_min = d2
                                xij_wall_min = xij
                            end
                        end
                        if do_vel || use_fs
                            B = _accum_sym_b(B, xij, g_vol)
                        end
                        if do_vel
                            dv = Velocity[j] - vi
                            G += dv * g_vol'
                        end
                    end
                end
            end
        end
        # Pass 2: Wall neighbors when partitioned (WallRowMask skips interior bulk fluid)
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
                        dij = CUDA.sqrt(d2)
                        q = dij * SimKernel.h⁻¹
                        if has_radial_gradient(SimKernel)
                            w_g = vol0 * radial_gradient_factor(SimKernel, q, dij)
                            g_vol = w_g * xij
                            gradC += g_vol
                            if wall_normal_proj
                                wall_dir += g_vol
                                if d2 < d2_wall_min
                                    d2_wall_min = d2
                                    xij_wall_min = xij
                                end
                            end
                            if do_vel || use_fs
                                B = _accum_sym_b_radial(B, xij, -w_g)
                            end
                            if do_vel
                                dv = Velocity[j] - vi
                                G += dv * g_vol'
                            end
                        else
                            g_vol = vol0 * ∇Wᵢⱼ(SimKernel, q, xij)
                            gradC += g_vol
                            if wall_normal_proj
                                wall_dir += g_vol
                                if d2 < d2_wall_min
                                    d2_wall_min = d2
                                    xij_wall_min = xij
                                end
                            end
                            if do_vel || use_fs
                                B = _accum_sym_b(B, xij, g_vol)
                            end
                            if do_vel
                                dv = Velocity[j] - vi
                                G += dv * g_vol'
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
                            dij = CUDA.sqrt(d2)
                            q = dij * SimKernel.h⁻¹
                            if has_radial_gradient(SimKernel)
                                w_g = vol0 * radial_gradient_factor(SimKernel, q, dij)
                                g_vol = w_g * xij
                                gradC += g_vol
                                if wall_normal_proj
                                    wall_dir += g_vol
                                    if d2 < d2_wall_min
                                        d2_wall_min = d2
                                        xij_wall_min = xij
                                    end
                                end
                                if do_vel || use_fs
                                    B = _accum_sym_b_radial(B, xij, -w_g)
                                end
                                if do_vel
                                    dv = Velocity[j] - vi
                                    G += dv * g_vol'
                                end
                            else
                                g_vol = vol0 * ∇Wᵢⱼ(SimKernel, q, xij)
                                gradC += g_vol
                                if wall_normal_proj
                                    wall_dir += g_vol
                                    if d2 < d2_wall_min
                                        d2_wall_min = d2
                                        xij_wall_min = xij
                                    end
                                end
                                if do_vel || use_fs
                                    B = _accum_sym_b(B, xij, g_vol)
                                end
                                if do_vel
                                    dv = Velocity[j] - vi
                                    G += dv * g_vol'
                                end
                            end
                        end
                    end
                end
            end
        end
    end
    # Lind et al. (2012) Eq. 24: suppress Fickian shifting throughout the
    # truncated-support free-surface vicinity (λ_min(Bᵢ) < 0.75), where ∇Cᵢ ≠ 0
    # reflects missing exterior kernel support rather than interior clustering.
    if use_fs && _ppe_sym_min_eigenvalue(B) < T(0.75)
        @inbounds begin
            Shift[i] = zero(SVector{D, T})
            if do_vel
                VelShift[i] = zero(SVector{D, T})
            end
        end
        return nothing
    end
    dx_s = -shift_coeff * gradC
    # Clearance-aware solid-wall normal projection: wall_dir = ∑_{j∈wall} Vⱼ ∇ᵢWᵢⱼ
    # points into the solid boundary and d_n = -dot(xᵢ - x_{j_min}, n̂_w) is the
    # perpendicular distance to the nearest solid wall-particle plane. Clamping
    # inward normal shifting to max(0, d_n - Δx) enforces exact tangential shifting
    # (δxᵢ ⋅ n̂_w = 0) for wall-adjacent particles (d_n ≤ Δx) without ratcheting
    # deeper fluid rows (d_n > Δx) or blocking restorative outward shifts when
    # fluid is compressed against an advancing Moving/Floating boundary.
    if wall_normal_proj
        w2 = dot(wall_dir, wall_dir)
        if w2 > T(1e-12) * (SimKernel.h⁻¹ * SimKernel.h⁻¹)
            nw = wall_dir * CUDA.rsqrt(w2)
            dn = dot(dx_s, nw)
            if dn > zero(T)
                d_n_wall = -dot(xij_wall_min, nw)
                dn_max = max(zero(T), d_n_wall - dx_nom)
                if dn > dn_max
                    dx_s = dx_s - (dn - dn_max) * nw
                end
            end
        end
    end
    n2 = sum(abs2, dx_s)
    if n2 > max_shift * max_shift
        dx_s = dx_s * (max_shift * CUDA.rsqrt(n2))
    end
    @inbounds Shift[i] = dx_s
    if do_vel
        # 2nd-order Taylor velocity remap (Xu et al. 2009 Eq. 31; Lind et al. 2012 Eq. 25):
        # vᵢ' = vᵢ + (∇vᵢ) ⋅ δxᵢ with Bonet-Lok renormalized gradient Gᵢ Bᵢ⁻¹ when Bᵢ is
        # well-conditioned (exact for linear velocity fields even on disordered particles).
        dv_s = n2 > zero(T) ? (G * _sym_solve_or_fallback(B, dx_s, T(0.25))) : zero(SVector{D, T})
        @inbounds VelShift[i] = dv_s
    end
    return nothing
end

@inline function _isph_overflow_at(i, Position, CellID, gridarg, H)
    c = @inbounds CellID[i]
    c > Int32(1) || return zero(H)
    grid = load_grid(gridarg)
    s = cell_size(grid, H)
    pc = pos_cell(@inbounds(Position[i]), c, grid, s)
    return cell_overflow_distance(pc.rel, s)
end

function isph_apply_shift_kernel!(
    Position::CuDeviceVector{SVector{D, TP}},
    Velocity,
    Shift::CuDeviceVector{SVector{D, T}},
    VelShift,
    ParticleType::CuDeviceVector,
    GroupMarker,
    n_fluid_dev,
    open_cfg,
    per,
    overflow = nothing,
) where {D, T, TP}
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, length(Position) % Int32)
    @inbounds if i <= n_lim
        pti = n_fluid_dev === nothing ? Int32(ParticleType[i]) : Int32(Fluid)
        if _is_interior_fluid(open_cfg, pti, _group_at(GroupMarker, i))
            Position[i] = wrap_periodic_position(Position[i] + SVector{D, TP}(Shift[i]), per)
            if Velocity !== nothing && VelShift !== nothing
                Velocity[i] = Velocity[i] + VelShift[i]
            end
        end
    end
    if overflow !== nothing
        # Moving walls participate in the bound, but never in the shift.
        ov = i <= overflow.n ? _isph_overflow_at(i, Position, overflow.ids, overflow.grid, overflow.H) : zero(T)
        block_update_cell_overflow!(overflow.out, ov, Int32(1))
    end
    return nothing
end

# -----------------------------------------------------------------------------
# 8. Adaptive ISPH CFL Timestep Helper (single-pass zero-alloc GPU reduction)
# -----------------------------------------------------------------------------

@inline function _cfl_norm_pair(i::Int32, Velocity, Acc, ParticleType)
    T = eltype(eltype(Velocity))
    @inbounds begin
        pt = Int32(ParticleType[i])
        if pt == Int32(Fluid)
            return SVector{2, T}(sum(abs2, Velocity[i]), sum(abs2, Acc[i]))
        elseif pt == Int32(Moving) || pt == Int32(Floating)
            return SVector{2, T}(sum(abs2, Velocity[i]), zero(T))
        end
        return SVector{2, T}(zero(T), zero(T))
    end
end

@inline _cfl_max_op(a::SVector{2, T}, b::SVector{2, T}) where {T} =
    SVector{2, T}(max(a[1], b[1]), max(a[2], b[2]))

struct ISPHTimestepLimit{T, I}
    speed2::T
    acc2::T
    speed_id::I
    acc_id::I
    speed_valid::Bool
    acc_valid::Bool
end

@inline _neutral_isph_limit(::Type{T}, ::Type{I}) where {T, I} =
    ISPHTimestepLimit(zero(T), zero(T), zero(I), zero(I), false, false)

@inline function _cfl_limit_map(i::Int32, Velocity, Acc, ParticleType, ids)
    T = eltype(eltype(Velocity))
    I = eltype(ids)
    @inbounds begin
        pt = Int32(ParticleType[i])
        if pt == Int32(Fluid)
            id = ids[i]
            return ISPHTimestepLimit(sum(abs2, Velocity[i]), sum(abs2, Acc[i]), id, id, true, true)
        elseif pt == Int32(Moving) || pt == Int32(Floating)
            id = ids[i]
            return ISPHTimestepLimit(sum(abs2, Velocity[i]), zero(T), id, zero(I), true, false)
        end
        return _neutral_isph_limit(T, I)
    end
end

@inline function _cfl_limit_reduce(a::ISPHTimestepLimit{T, I}, b::ISPHTimestepLimit{T, I}) where {T, I}
    use_b_speed = !a.speed_valid || (b.speed_valid && (b.speed2 > a.speed2 || (b.speed2 == a.speed2 && b.speed_id < a.speed_id)))
    use_b_acc   = !a.acc_valid   || (b.acc_valid   && (b.acc2 > a.acc2     || (b.acc2 == a.acc2     && b.acc_id < a.acc_id)))
    return ISPHTimestepLimit{T, I}(
        use_b_speed ? b.speed2 : a.speed2,
        use_b_acc ? b.acc2 : a.acc2,
        use_b_speed ? b.speed_id : a.speed_id,
        use_b_acc ? b.acc_id : a.acc_id,
        a.speed_valid || b.speed_valid,
        a.acc_valid || b.acc_valid,
    )
end

struct ISPHTimestepRecord{I}
    iteration::Int
    time::Float64
    dt::Float64
    criterion::Symbol
    particle_id::I
    has_particle::Bool
    convective_dt::Float64
    viscous_dt::Float64
    force_dt::Float64
    max_dt::Float64
    pcg_iterations::Int
    pcg_rel_residual::Float64
    free_surface_particles::Int
end

mutable struct ISPHTimestepDiagnostics{T, I}
    reduction::ReductionWorkspace{ISPHTimestepLimit{T, I}}
    record::ISPHTimestepRecord{I}
end

function ISPHTimestepDiagnostics{T, I}(n::Integer) where {T, I}
    initial = ISPHTimestepRecord{I}(0, 0.0, 0.0, :none, zero(I), false, Inf, Inf, Inf, Inf, 0, 0.0, 0)
    return ISPHTimestepDiagnostics{T, I}(ReductionWorkspace{ISPHTimestepLimit{T, I}}(max(1, Int(n))), initial)
end

@inline _effective_nu(::ZeroViscosity, ::Any, ::Any) = 0.0
@inline _effective_nu(v::Laminar, ::Any, ::Any) = Float64(v.ν₀)
@inline _effective_nu(v::MonaghanGingold, ::Any, ::Any) = Float64(v.ν₀)
@inline _effective_nu(v::LaminarSPS, ::Any, ::Any) = Float64(v.ν₀)
@inline _effective_nu(v::ArtificialViscosity, h, c0) = 0.125 * Float64(v.α) * Float64(h) * Float64(c0)

@inline function _use_implicit_viscous(scheme, visc)
    return hasproperty(scheme, :implicit_viscous) &&
        scheme.implicit_viscous &&
        visc isa Laminar &&
        Float64(visc.ν₀) > 0.0 &&
        Float64(scheme.implicit_viscous_theta) > 0.0 &&
        Int(scheme.implicit_viscous_iters) > 0
end

@inline function _viscous_cfl_nu(scheme, visc, h, c0)
    nu_eff = _effective_nu(visc, h, c0)
    if _use_implicit_viscous(scheme, visc)
        theta = clamp(Float64(scheme.implicit_viscous_theta), 0.0, 1.0)
        return theta >= 0.5 ? 0.0 : (1.0 - 2.0 * theta) * nu_eff
    end
    return nu_eff
end

function finish_isph_dt_kernel!(
    out::CuDeviceVector{Float64},
    partial::CuDeviceVector{SVector{2, T}},
    nblocks::Int32,
    dx::Float64,
    h::Float64,
    g::Float64,
    nu_eff::Float64,
    cfl_convective::Float64,
    cfl_viscous::Float64,
    cfl_force::Float64,
    max_dt::Float64,
    dt_limit::Float64,
    fixed_dt::Float64,
    controller,
) where {T}
    threadIdx().x == Int32(1) || return nothing
    dt = if fixed_dt > 0.0
        fixed_dt
    else
        mx = SVector{2, T}(zero(T), zero(T))
        @inbounds for b in Int32(1):nblocks
            mx = _cfl_max_op(mx, partial[b])
        end
        u_max = sqrt(Float64(mx[1]))
        a_max = sqrt(Float64(mx[2]))
        u_floor = max(u_max, g > 0.0 ? sqrt(g * h) : 1.0)
        dt_conv = cfl_convective * dx / max(u_floor, 1e-6)
        dt_visc = nu_eff > 0.0 ? cfl_viscous * h * h / nu_eff : Inf
        a_eff = max(a_max, g)
        dt_force = a_eff > 1e-12 ? cfl_force * sqrt(h / a_eff) : Inf
        min(dt_conv, dt_visc, dt_force, max_dt)
    end
    if !(isfinite(dt) && dt > 0.0)
        dt = 0.1 * dx
    end
    dt = min(dt, dt_limit)
    if controller !== nothing
        dt = Float64(controlled_timestep(controller, T(dt)))
    end
    @inbounds out[1] = dt
    return nothing
end

function compute_isph_dt_device!(
    ws::PPEWorkspace{T},
    out::CuVector{Float64},
    Velocity,
    Acc,
    ParticleType,
    SimKernel::SPHKernelInstance,
    SimConstants,
    visc::SPHViscosity,
    scheme;
    dt_limit::Real = Inf,
    timestep_controller = nothing,
) where {T}
    length(out) == 1 || throw(DimensionMismatch("ISPH device timestep output must have length 1"))
    n = length(Velocity)
    if scheme.fixed_dt === nothing
        launch_reduce!(
            ws.cfl_red, _cfl_norm_pair, _cfl_max_op, SVector{2, T}(zero(T), zero(T)), n,
            Velocity, Acc, ParticleType,
        )
    end
    fixed_dt = scheme.fixed_dt === nothing ? -1.0 : Float64(scheme.fixed_dt)
    nu_dt = _viscous_cfl_nu(scheme, visc, SimKernel.h, SimConstants.c₀)
    @cuda threads=1 blocks=1 finish_isph_dt_kernel!(
        out, ws.cfl_red.partial, Int32(ws.cfl_red.nblocks),
        Float64(SimConstants.dx), Float64(SimKernel.h), abs(Float64(SimConstants.g)),
        nu_dt,
        Float64(scheme.cfl_convective), Float64(scheme.cfl_viscous), Float64(scheme.cfl_force),
        Float64(scheme.max_dt), Float64(dt_limit), fixed_dt, timestep_controller,
    )
    return out
end

function compute_isph_dt(
    ws::PPEWorkspace{T},
    Velocity,
    Acc,
    ParticleType,
    SimKernel::SPHKernelInstance,
    SimConstants,
    visc::SPHViscosity,
    scheme;
    threads::Int = 128,
) where {T}
    if scheme.fixed_dt !== nothing
        return Float64(scheme.fixed_dt)
    end
    n = length(Velocity)
    mx = reduce_svector(
        ws.cfl_red, _cfl_norm_pair, _cfl_max_op, SVector{2, T}(zero(T), zero(T)), n,
        Velocity, Acc, ParticleType,
    )
    u_max = sqrt(Float64(mx[1]))
    a_max = sqrt(Float64(mx[2]))
    dx = Float64(SimConstants.dx)
    h = Float64(SimKernel.h)
    g = abs(Float64(SimConstants.g))
    u_floor = max(u_max, g > 0.0 ? sqrt(g * h) : 1.0)
    dt_conv = scheme.cfl_convective * dx / max(u_floor, 1e-6)
    nu_eff = _viscous_cfl_nu(scheme, visc, h, SimConstants.c₀)
    dt_visc = nu_eff > 0.0 ? (scheme.cfl_viscous * h * h / nu_eff) : Inf
    a_eff = max(a_max, g)
    dt_force = a_eff > 1e-12 ? (scheme.cfl_force * sqrt(h / a_eff)) : Inf
    dt = min(dt_conv, dt_visc, dt_force, Float64(scheme.max_dt))
    return isfinite(dt) && dt > 0.0 ? dt : (0.1 * dx)
end

function compute_isph_dt_with_diagnostics(
    ws::PPEWorkspace{T},
    diagnostics::ISPHTimestepDiagnostics{T, I},
    Velocity,
    Acc,
    ParticleType,
    ids,
    SimKernel::SPHKernelInstance,
    SimConstants,
    visc::SPHViscosity,
    scheme;
    threads::Int = 128,
) where {T, I}
    dt_max = Float64(scheme.max_dt)
    if scheme.fixed_dt !== nothing
        dt_fixed = Float64(scheme.fixed_dt)
        info = (;
            criterion = :fixed,
            particle_id = zero(I),
            has_particle = false,
            dt_conv = Inf,
            dt_visc = Inf,
            dt_force = Inf,
            dt_max,
        )
        return dt_fixed, info
    end
    n = length(Velocity)
    lim = reduce_svector(
        diagnostics.reduction, _cfl_limit_map, _cfl_limit_reduce, _neutral_isph_limit(T, I), n,
        Velocity, Acc, ParticleType, ids,
    )
    u_max = sqrt(Float64(lim.speed2))
    a_max = sqrt(Float64(lim.acc2))
    dx = Float64(SimConstants.dx)
    h = Float64(SimKernel.h)
    g = abs(Float64(SimConstants.g))
    u_floor_min = g > 0.0 ? sqrt(g * h) : 1.0
    u_floor = max(u_max, u_floor_min)
    dt_conv = scheme.cfl_convective * dx / max(u_floor, 1e-6)
    nu_eff = _viscous_cfl_nu(scheme, visc, h, SimConstants.c₀)
    dt_visc = nu_eff > 0.0 ? (scheme.cfl_viscous * h * h / nu_eff) : Inf
    a_eff = max(a_max, g)
    dt_force = a_eff > 1e-12 ? (scheme.cfl_force * sqrt(h / a_eff)) : Inf
    dt_raw = min(dt_conv, dt_visc, dt_force, dt_max)
    if !(isfinite(dt_raw) && dt_raw > 0.0)
        info = (;
            criterion = :fallback,
            particle_id = zero(I),
            has_particle = false,
            dt_conv,
            dt_visc,
            dt_force,
            dt_max,
        )
        return 0.1 * dx, info
    end
    if dt_conv <= dt_visc && dt_conv <= dt_force && dt_conv <= dt_max
        criterion = :convective
        has_particle = lim.speed_valid && u_max >= u_floor_min && u_max > 0.0
        particle_id = lim.speed_id
    elseif dt_visc <= dt_force && dt_visc <= dt_max
        criterion = :viscous
        has_particle = false
        particle_id = zero(I)
    elseif dt_force <= dt_max
        criterion = :force
        has_particle = lim.acc_valid && a_max >= g && a_max > 1e-12
        particle_id = lim.acc_id
    else
        criterion = :max_dt
        has_particle = false
        particle_id = zero(I)
    end
    info = (; criterion, particle_id, has_particle, dt_conv, dt_visc, dt_force, dt_max)
    return dt_raw, info
end

function record_isph_timestep_diagnostic!(
    diagnostics::ISPHTimestepDiagnostics{T, I},
    iteration::Int,
    time::Float64,
    dt::Float64,
    criterion::Symbol,
    particle_id::I,
    has_particle::Bool,
    convective_dt::Float64,
    viscous_dt::Float64,
    force_dt::Float64,
    max_dt::Float64,
    pcg_iterations::Int,
    pcg_rel_residual::Float64,
    free_surface_particles::Int,
) where {T, I}
    diagnostics.record = ISPHTimestepRecord{I}(
        iteration, time, dt, criterion, particle_id, has_particle,
        convective_dt, viscous_dt, force_dt, max_dt,
        pcg_iterations, pcg_rel_residual, free_surface_particles,
    )
    return nothing
end

function write_isph_timestep_diagnostic_header!(io::IO)
    println(io, "OutputTime,Iteration,Time,TimeStep,Criterion,ParticleID,ConvectiveTimeStep,ViscousTimeStep,ForceTimeStep,MaxTimeStep,PCGIterations,PCGRelResidual,FreeSurfaceParticles")
    return nothing
end

function write_isph_timestep_diagnostic!(io::IO, diagnostics::ISPHTimestepDiagnostics, output_time)
    rec = diagnostics.record
    rec.iteration == 0 && return nothing
    println(io, join((
        output_time,
        rec.iteration,
        rec.time,
        rec.dt,
        string(rec.criterion),
        rec.has_particle ? rec.particle_id : "",
        rec.convective_dt,
        rec.viscous_dt,
        rec.force_dt,
        rec.max_dt,
        rec.pcg_iterations,
        rec.pcg_rel_residual,
        rec.free_surface_particles,
    ), ","))
    flush(io)
    return nothing
end

# -----------------------------------------------------------------------------
# 8b. StoreKernelOutput Evaluation Kernel (Kernel & KernelGradient Sums)
# -----------------------------------------------------------------------------

function isph_kernel_output_kernel!(
    KernelOut::CuDeviceVector{T},
    KernelGradOut::CuDeviceVector{SVector{D, T}},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    CellStart::CuDeviceVector{Int32},
    WallCellStart,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    per,
) where {D, T, TP}
    i = _thread_id()
    i <= length(Position) || return nothing
    @inbounds pti = Int32(ParticleType[i])
    if pti == Int32(Frozen)
        @inbounds begin
            KernelOut[i] = zero(T)
            KernelGradOut[i] = zero(SVector{D, T})
        end
        return nothing
    end
    Partitioned = WallCellStart !== nothing
    grid = load_grid(gridarg)
    R = typeof(grid).parameters[2]
    Rx = typeof(grid).parameters[3]
    @inbounds begin
        xi = Position[i]
        fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
    end
    H_p = TP(SimKernel.H)
    Hinv_p = TP(SimKernel.H⁻¹)
    inv_s = bin_scale(grid, Hinv_p)
    nx = grid.dims[1]
    ny = grid.dims[2]
    nz = D == 3 ? grid.dims[3] : Int32(1)
    # Clamp a ±1 cell safety pad around (Rx, R) so post-step positions (after
    # corrector projection, shifting, or floating updates) capture every
    # neighbor in the Step-2 cell list without forcing an extra rebuild.
    x_pad = Int32(Rx + 1)
    yz_pad = Int32(R + 1)
    wsum = zero(T)
    gwsum = zero(SVector{D, T})
    nimg = _periodic_shift_count(per)
    @inbounds for img in Int32(1):nimg
        ok, sh = _periodic_shift(xi, H_p, per, img)
        ok || continue
        xq = xi + sh
        cg = cell_coords(xq, inv_s)
        l1 = cg[1] - grid.origin[1]
        l2 = cg[2] - grid.origin[2]
        l1_lo = max(Int32(0), l1 - x_pad)
        l1_hi = min(nx - Int32(1), l1 + x_pad)
        l2_lo = max(Int32(0), l2 - yz_pad)
        l2_hi = min(ny - Int32(1), l2 + yz_pad)
        l3_lo = D == 3 ? max(Int32(0), cg[3] - grid.origin[3] - yz_pad) : Int32(0)
        l3_hi = D == 3 ? min(nz - Int32(1), cg[3] - grid.origin[3] + yz_pad) : Int32(0)
        (l1_lo <= l1_hi && l2_lo <= l2_hi && l3_lo <= l3_hi) || continue

        for l3 in l3_lo:l3_hi
            zoff = l3 * ny
            for l2c in l2_lo:l2_hi
                base = Int32(1) + nx * (l2c + zoff)
                jlo = CellStart[base + l1_lo] + Int32(1)
                Partitioned || (jlo = max(jlo, fz_start))
                jhi = CellStart[base + l1_hi + Int32(1)]
                for j in jlo:jhi
                    (img == Int32(1) && j == i) && continue
                    Int32(ParticleType[j]) == Int32(Frozen) && continue
                    xij = SVector{D, T}(xq - Position[j])
                    d2 = sum(abs2, xij)
                    (zero(T) < d2 < SimKernel.H²) || continue
                    dij = CUDA.sqrt(d2)
                    q = dij * SimKernel.h⁻¹
                    w, gW = kernel_value_and_gradient(SimKernel, q, xij, dij)
                    wsum += w
                    gwsum += gW
                end
            end
        end

        if Partitioned
            WallStart = resolve_wall_cell_start(WallCellStart, grid)
            wfz = WallStart[Int32(2)] + Int32(1)
            for l3 in l3_lo:l3_hi
                zoff = l3 * ny
                for l2c in l2_lo:l2_hi
                    base = Int32(1) + nx * (l2c + zoff)
                    wlo = max(WallStart[base + l1_lo] + Int32(1), wfz)
                    whi = WallStart[base + l1_hi + Int32(1)]
                    for j in wlo:whi
                        (img == Int32(1) && j == i) && continue
                        Int32(ParticleType[j]) == Int32(Frozen) && continue
                        xij = SVector{D, T}(xq - Position[j])
                        d2 = sum(abs2, xij)
                        (zero(T) < d2 < SimKernel.H²) || continue
                        dij = CUDA.sqrt(d2)
                        q = dij * SimKernel.h⁻¹
                        w, gW = kernel_value_and_gradient(SimKernel, q, xij, dij)
                        wsum += w
                        gwsum += gW
                    end
                end
            end
        end
    end
    @inbounds begin
        KernelOut[i] = wsum
        KernelGradOut[i] = gwsum
    end
    return nothing
end

"""
    launch_isph_kernel_output!(KernelOut, KernelGradOut, Position, ParticleType,
                               CellStart, grid, SimKernel;
                               periodicity = nothing, WallCellStart = nothing,
                               always_inline = true, threads = 128)

Populate `KernelOut[i] = ∑_{j≠i} W(qᵢⱼ)` and `KernelGradOut[i] = ∑_{j≠i} ∇W(qᵢⱼ, xᵢ - xⱼ)`
for every active (non-frozen) particle when `StoreKernelOutput` is enabled under
`ISPHTimeStepping`. Frozen particles receive zero.
"""
function launch_isph_kernel_output!(
    KernelOut, KernelGradOut, Position, ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T};
    periodicity = nothing,
    WallCellStart = nothing,
    always_inline::Bool = true,
    threads::Int = 128,
) where {D, T}
    n = length(Position)
    n == 0 && return nothing
    @cuda always_inline=always_inline threads=threads blocks=cld(n, threads) isph_kernel_output_kernel!(
        KernelOut, KernelGradOut, Position, ParticleType, CellStart, WallCellStart,
        grid, SimKernel, periodicity,
    )
    return nothing
end

