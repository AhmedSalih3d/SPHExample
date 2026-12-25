# Sequential least-squares corrections: minimize ||b - A(p + a*v)|| along
# each stored vector using the current operator, never a stale A*v.
function _history_dots!(dots, slot, b, Ap, Av, nf)
    i = _thread_id()
    a = 0.0
    b2 = 0.0
    @inbounds if i <= nf[1]
        v = Float64(Av[i])
        a = v * Float64(b[i] - Ap[i])
        b2 = v * v
    end
    num, den = _block_sum_2f64(a, b2)
    if threadIdx().x == Int32(1)
        _red_add_f64!(dots, slot, num)
        _red_add_f64!(dots, slot + Int32(1), den)
    end
    return nothing
end

function _history_update!(p, Ap, v, Av, dots, slot, nf)
    i = _thread_id()
    @inbounds begin
        i <= nf[1] || return nothing
        den = dots[slot + Int32(1)]
        den > 0.0 || return nothing
        a = eltype(p)(dots[slot] / den)
        isfinite(a) || return nothing
        p[i] += a * v[i]
        Ap[i] += a * Av[i]
    end
    return nothing
end

function _project_history!(plan, rows)
    (; ws, Pressure, Position, ParticleType, CellStart, nf_dev, grid, SimKernel, neg2_vol0,
        thr, fblocks, fastmath, always_inline, clip_val) = plan
    h = ws.subspace
    fill!(h.dots, 0.0)
    for k in 1:(h.recycle ? 4 : 3)
        slot = Int32(2k - 1)
        v = h.basis[k]
        @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_kernel!(
            ws.z, v, ws.free_surface, Position, ParticleType, nothing, CellStart, rows,
            nf_dev, grid, SimKernel, neg2_vol0, zero(neg2_vol0), false, nothing, nothing,
            ws.pcg_scalars, ws.pcg_flags, Val(true), clip_val)
        @cuda threads=thr blocks=fblocks _history_dots!(h.dots, slot, ws.b, ws.Ad, ws.z, nf_dev)
        @cuda threads=thr blocks=fblocks _history_update!(Pressure, ws.Ad, v, ws.z, h.dots, slot, nf_dev)
    end
    # Start PCG from a freshly evaluated residual, not the projected recurrence.
    @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_kernel!(
        ws.Ad, Pressure, ws.free_surface, Position, ParticleType, nothing, CellStart, rows,
        nf_dev, grid, SimKernel, neg2_vol0, zero(neg2_vol0), false, nothing, nothing,
        ws.pcg_scalars, ws.pcg_flags, Val(true), clip_val)
    return nothing
end

function store_pressure_basis!(basis, p, d, nf, valid_direction)
    i = _thread_id()
    @inbounds if i <= nf[1]
        delta = p[i] - basis[1][i]
        basis[3][i] = delta - basis[2][i]
        basis[2][i] = delta
        basis[1][i] = p[i]
        basis[4][i] = valid_direction ? d[i] : zero(eltype(p))
    end
    return nothing
end
