# Sequential least-squares corrections: minimize ||b - A(p + a*v)|| along
# each stored vector using the current operator, never a stale A*v.

# K values per row, so one traversal of the current operator forms every A*v.
struct _PPEBatchVector{V}
    vectors::V
end

@inline Base.getindex(x::_PPEBatchVector, i) = SVector(map(v -> (@inbounds v[i]), x.vectors))

# `ppe_apply_kernel!` for K inputs at once (partitioned, closed, nonperiodic).
function ppe_apply_batch_kernel!(
    ys::NTuple{K, CuDeviceVector{T}}, xs::NTuple{K, CuDeviceVector{T}}, free_surface, Position,
    ParticleType, CellStart, CellID, n_fluid_dev, gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T}, neg2_vol0::T, scalars, flags, ::Val{SphClip},
) where {K, T, D, SphClip}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    i = _thread_id()
    i <= _target_fluid_count(n_fluid_dev, length(Position) % Int32) || return nothing
    use_dir = @inbounds flags[FL_N_DIR] > Int32(0)
    g_reg = T(@inbounds scalars[SC_GAUGE])
    q = _ppe_apply_at(
        i, _PPEBatchVector(xs), free_surface, Position, ParticleType, nothing, CellStart, CellID,
        gridarg, SimKernel, neg2_vol0, g_reg, use_dir, nothing, nothing, Val(true), Val(SphClip),
    )
    @inbounds for k in 1:K
        ys[k][i] = q[k]
    end
    return nothing
end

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
    K = h.recycle ? 4 : 3
    basis = h.basis[1:K]
    # The projections change only p and A*p, so every A*v stays valid. PCG setup
    # overwrites z, r and d, and d's last direction is already stored in the basis.
    products = (ws.z, ws.r, ws.d, h.scratch)[1:K]
    @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_batch_kernel!(
        products, basis, ws.free_surface, Position, ParticleType, CellStart, rows, nf_dev, grid,
        SimKernel, neg2_vol0, ws.pcg_scalars, ws.pcg_flags, clip_val)
    for (k, (v, Av)) in enumerate(zip(basis, products))
        slot = Int32(2k - 1)
        @cuda threads=thr blocks=fblocks _history_dots!(h.dots, slot, ws.b, ws.Ad, Av, nf_dev)
        @cuda threads=thr blocks=fblocks _history_update!(Pressure, ws.Ad, v, Av, h.dots, slot, nf_dev)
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
