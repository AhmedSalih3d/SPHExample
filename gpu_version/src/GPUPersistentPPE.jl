# A single resident grid owns the entire PCG recurrence. The regular pipeline
# supplies r, d = M^-1 r and r'd, and still owns pressure finalization.
@inline function _resident_sum!(group, scalars, slot, value)
    s = _block_sum_T(value)
    if threadIdx().x == Int32(1)
        CUDA.atomic_add!(pointer(scalars, slot), s)
    end
    CUDA.CG.sync(group)
    return @inbounds scalars[slot]
end

@inline function _resident_chebyshev!(group, tid, stride, mg, alpha, beta, sweeps)
    @inbounds meta = mg.meta[1]
    theta = 0.5f0 * (beta + alpha)
    delta = 0.5f0 * (beta - alpha)
    sigma = theta / delta
    rho = inv(sigma)
    u, out = isodd(sweeps) ? (mg.u, mg.alt) : (mg.alt, mg.u)
    @inbounds for c in tid:stride:meta.ncoarse
        u[c] = mg.p[c] = inv(theta) * mg.inv_diag[c] * mg.r[c]
    end
    CUDA.CG.sync(group)
    for _ in Int32(2):sweeps
        next = inv(2f0 * sigma - rho)
        gamma = next * rho
        omega = 2f0 * next / delta
        rho = next
        @inbounds for c in tid:stride:meta.ncoarse
            Au = _coarse_apply_at(u, c, meta, mg.diag, mg.off, mg.capacity, Val(length(meta.dims)))
            p = gamma * mg.p[c] + omega * mg.inv_diag[c] * (mg.r[c] - Au)
            mg.p[c] = p
            out[c] = u[c] + p
        end
        CUDA.CG.sync(group)
        u, out = out, u
    end
    return nothing
end

function _persistent_pcg_kernel!(pressure, r, z, d, Ad, inv_diag, fs, pos, pt, starts, rows,
    nf_dev, grid, kernel, neg2_vol0, scalars, flags, mg, sweeps, alpha, beta)
    @inbounds flags[FL_STATUS] == Int32(0) || return nothing
    group = CUDA.CG.this_grid()
    tid = _thread_id()
    stride = gridDim().x * blockDim().x
    @inbounds begin
        n = nf_dev[1]
        nc = mg.meta[1].ncoarse
        limit = flags[FL_MAXITER]
        dir = flags[FL_N_DIR] > Int32(0)
        gauge = scalars[SC_GAUGE]
        threshold = scalars[SC_RTOL2] * scalars[SC_B2]
        r2 = scalars[SC_LAST_R2]
        rz = scalars[SC_B0_RZ]
        it = Int32(0)
        status = Int32(4)
        CUDA.CG.sync(group)
        while true
            if !_pcg_finite(r2) || r2 <= threshold
                status = _pcg_finite(r2) ? Int32(1) : Int32(2)
                break
            end
            it >= limit && break
            if !(rz > 0f0 && _pcg_finite(rz))
                status = Int32(2)
                break
            end
            for c in tid:stride:nc
                mg.r[c] = 0f0
            end
            dad = 0f0
            for i in tid:stride:n
                ai = _ppe_apply_at(i, d, fs, pos, pt, nothing, starts, rows, grid, kernel,
                    neg2_vol0, gauge, dir, nothing, nothing, Val(true), Val(false), Val(true))
                Ad[i] = ai
                dad += d[i] * ai
            end
            dad = _resident_sum!(group, scalars, SC_B0_DAD, dad)
            if !(dad > 0f0 && _pcg_finite(dad))
                status = Int32(2)
                break
            end
            step = rz / dad
            it += Int32(1)
            rr = 0f0
            # All lanes enter the warp reduction, including the final partial warp.
            padded = (n + Int32(31)) & ~Int32(31)
            for i in tid:stride:padded
                ci = Int32(0)
                ri = 0f0
                if i <= n
                    pressure[i] += step * d[i]
                    ri = r[i] - step * Ad[i]
                    r[i] = ri
                    rr += ri * ri
                    ci = mg.id[i]
                end
                _warp_add_coarse!(mg.r, ci, ri)
            end
            r2 = _resident_sum!(group, scalars, SC_B0_R2, rr)
            if !_pcg_finite(r2) || r2 <= threshold || it == limit
                continue
            end
            if tid == Int32(1)
                scalars[SC_B0_DAD] = 0f0
                scalars[SC_B1_RZ] = 0f0
            end
            _resident_chebyshev!(group, tid, stride, mg, alpha, beta, sweeps)
            dot_rz = 0f0
            for i in tid:stride:n
                ci = mg.id[i]
                zi = inv_diag[i] * r[i] + (ci > Int32(0) ? mg.u[ci] : 0f0)
                z[i] = zi
                dot_rz += r[i] * zi
            end
            rz_new = _resident_sum!(group, scalars, SC_B1_RZ, dot_rz)
            if tid == Int32(1)
                scalars[SC_B0_R2] = 0f0
            end
            factor = rz_new / rz
            rz = rz_new
            for i in tid:stride:n
                d[i] = z[i] + factor * d[i]
            end
            CUDA.CG.sync(group)
        end
        if tid == Int32(1)
            flags[FL_ITERS] = it
            flags[FL_STATUS] = status
            scalars[SC_LAST_R2] = r2
        end
    end
    return nothing
end

function _launch_persistent_pcg!(pressure, ws, pos, pt, starts, rows, nf_dev, grid, kernel, neg2_vol0,
    flags, mg, sweeps, alpha, beta, fastmath)
    coarse = (; id = mg.coarse_id, meta = mg.meta_dev, diag = mg.diag, inv_diag = mg.inv_diag,
        off = mg.off, capacity = Int32(mg.capacity), r = mg.r_c, u = mg.u_c, alt = mg.u_alt, p = mg.p_c)
    args = (pressure, ws.r, ws.z, ws.d, ws.Ad, ws.inv_diag, ws.free_surface, pos, pt, starts, rows,
        nf_dev, grid, kernel, neg2_vol0, ws.pcg_scalars, flags, coarse, Int32(sweeps), alpha, beta)
    launch = @cuda launch=false fastmath=fastmath _persistent_pcg_kernel!(args...)
    threads = 128
    sms = CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    blocks = min(cld(length(pressure), threads), sms * CUDA.active_blocks(launch.fun, threads))
    blocks > 0 || error("Persistent PCG cannot schedule a resident grid")
    launch(args...; threads, blocks, cooperative = true)
    return nothing
end
