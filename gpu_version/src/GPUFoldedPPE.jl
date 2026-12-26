@inline _folded_slot(dx, dy) = dx + Int32(5) * dy + Int32(13)

@inline function _coarse_signed_entry(diag, off, capacity, c, dx, dy)
    return @inbounds dx == 0 && dy == 0 ? diag[c] : -off[c + (_coarse_slot(dx, dy) - Int32(1)) * capacity]
end

# Store H * (spectral_sum * I - H), where H = D_c^-1 A_c. Each coefficient
# sums two-hop paths through the intersection of two in-domain 3x3 stencils.
@inline function _prepare_folded_row!(stencil, c, meta::CoarseGridMeta{2}, diag, inv_diag, off, capacity, spectral_sum)
    nx, ny = meta.dims
    cx, cy = _coarse_coords_from_id(meta, c)
    one_cell = Int32(1)
    radius = Int32(2)
    @inbounds dinv = inv_diag[c]
    @inbounds for dy in -radius:radius, dx in -radius:radius
        weight = zero(spectral_sum)
        if dinv > 0 && 0 <= cx + dx < nx && 0 <= cy + dy < ny
            for my in max(-one_cell, dy - one_cell, -cy):min(one_cell, dy + one_cell, ny - cy - one_cell),
                mx in max(-one_cell, dx - one_cell, -cx):min(one_cell, dx + one_cell, nx - cx - one_cell)
                j = c + mx + nx * my
                hij = dinv * _coarse_signed_entry(diag, off, capacity, c, mx, my)
                hjk = inv_diag[j] * _coarse_signed_entry(diag, off, capacity, j, dx - mx, dy - my)
                weight += hij * (mx == dx && my == dy ? spectral_sum - hjk : -hjk)
            end
        end
        stencil[c + (_folded_slot(dx, dy) - one_cell) * capacity] = weight
    end
    return nothing
end

function _prepare_folded_stencil_kernel!(stencil, diag, inv_diag, off, capacity, metadata, spectral_sum)
    c = _thread_id()
    @inbounds meta = metadata[1]
    c <= meta.ncoarse && _prepare_folded_row!(stencil, c, meta, diag, inv_diag, off, capacity, spectral_sum)
    return nothing
end

@inline function _folded_rhs_at(r, c, meta::CoarseGridMeta{2}, diag, inv_diag, off, capacity, spectral_sum)
    d = @inbounds inv_diag[c]
    d > 0 || return zero(d)
    nx, ny = meta.dims
    cx, cy = _coarse_coords_from_id(meta, c)
    one_cell = Int32(1)
    @inbounds begin
        rhs = (spectral_sum - d * diag[c]) * (d * r[c])
        for dy in -one_cell:one_cell, dx in -one_cell:one_cell
            dx == 0 && dy == 0 && continue
            0 <= cx + dx < nx && 0 <= cy + dy < ny || continue
            j = c + dx + nx * dy
            w = off[c + (_coarse_slot(dx, dy) - one_cell) * capacity]
            rhs += (d * w) * (inv_diag[j] * r[j])
        end
        return rhs
    end
end

@inline _folded_weights(stencil, c, capacity) =
    ntuple(k -> (@inbounds stencil[c + Int32(k - 1) * capacity]), Val(25))

@inline function _folded_apply_at(u, value, weights, c, nx, nc)
    acc = @inbounds weights[13] * value
    Base.Cartesian.@nexprs 25 k -> begin
        if k != 13
            dx, dy = Int32((k - 1) % 5 - 2), Int32((k - 1) ÷ 5 - 2)
            # Preparation zeros invalid slots; clamp only to keep loads in bounds.
            j = clamp(c + dx + nx * dy, Int32(1), nc)
            @inbounds acc += weights[k] * u[j]
        end
    end
    return acc
end

@inline function _folded_spectrum(alpha, beta)
    midpoint = (alpha + beta) / oftype(alpha, 2)
    return alpha * beta, midpoint * midpoint
end

@inline _folded_chebyshev_step(value, previous, Au, rhs, gamma, omega) =
    value + (gamma * (value - previous) + omega * (rhs - Au))

# For an even degree, T_m(x) = T_(m/2)(2x^2 - 1). The transformed
# Chebyshev residual polynomial therefore gives the same zero-start estimate.
@inline function _resident_folded_chebyshev!(group, tid, stride, mg, alpha, beta, sweeps)
    @inbounds meta = mg.meta[1]
    nc, nx = meta.ncoarse, meta.dims[1]
    spectral_sum = alpha + beta
    lo, hi = _folded_spectrum(alpha, beta)
    theta = 0.5f0 * (hi + lo)
    delta = 0.5f0 * (hi - lo)
    inv_theta = inv(theta)
    sigma = theta / delta
    rho = inv(sigma)
    steps = sweeps ÷ Int32(2)
    u, out = isodd(steps) ? (mg.u, mg.alt) : (mg.alt, mg.u)
    if nc <= stride
        active = tid <= nc
        rhs = active ? _folded_rhs_at(mg.r, tid, meta, mg.diag, mg.inv_diag, mg.off, mg.capacity, spectral_sum) : 0f0
        weights = active ? _folded_weights(mg.variant, tid, mg.capacity) : ntuple(_ -> 0f0, Val(25))
        value, previous = inv_theta * rhs, 0f0
        active && (@inbounds u[tid] = value)
        CUDA.CG.sync(group)
        for _ in Int32(2):steps
            next = inv(2f0 * sigma - rho)
            gamma, omega = next * rho, 2f0 * next / delta
            rho = next
            if active
                Au = _folded_apply_at(u, value, weights, tid, nx, nc)
                value, previous = _folded_chebyshev_step(value, previous, Au, rhs, gamma, omega), value
                @inbounds out[tid] = value
            end
            CUDA.CG.sync(group)
            u, out = out, u
        end
        return nothing
    end

    # Use p_c for the transformed RHS. The other solution bank already holds
    # the preceding iterate, and only each row's owner reads it before writing.
    @inbounds for c in tid:stride:nc
        rhs = _folded_rhs_at(mg.r, c, meta, mg.diag, mg.inv_diag, mg.off, mg.capacity, spectral_sum)
        mg.p[c] = rhs
        u[c] = inv_theta * rhs
        out[c] = 0f0
    end
    CUDA.CG.sync(group)
    for _ in Int32(2):steps
        next = inv(2f0 * sigma - rho)
        gamma, omega = next * rho, 2f0 * next / delta
        rho = next
        @inbounds for c in tid:stride:nc
            value = u[c]
            weights = _folded_weights(mg.variant, c, mg.capacity)
            Au = _folded_apply_at(u, value, weights, c, nx, nc)
            out[c] = _folded_chebyshev_step(value, out[c], Au, mg.p[c], gamma, omega)
        end
        CUDA.CG.sync(group)
        u, out = out, u
    end
    return nothing
end
