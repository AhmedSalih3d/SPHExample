# A single resident grid owns the entire PCG recurrence. The regular pipeline
# supplies r and owns pressure finalization. The unsmoothed variants also
# receive the initial direction and its dot product from setup.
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
    if meta.ncoarse <= stride
        # One thread owns each row across all sweeps. Only the solution
        # needs to be visible to neighboring rows.
        active = tid <= meta.ncoarse
        @inbounds rhs = active ? mg.r[tid] : 0f0
        @inbounds dinv = active ? mg.inv_diag[tid] : 0f0
        @inbounds diagonal = active && length(meta.dims) == 2 ? mg.diag[tid] : 0f0
        weights = ntuple(k -> active ? (@inbounds mg.off[tid + Int32(k - 1) * mg.capacity]) : 0f0,
            Val(length(meta.dims) == 2 ? 8 : 0))
        p = inv(theta) * dinv * rhs
        value = p
        @inbounds if active
            u[tid] = value
        end
        CUDA.CG.sync(group)
        for _ in Int32(2):sweeps
            next = inv(2f0 * sigma - rho)
            gamma = next * rho
            omega = 2f0 * next / delta
            rho = next
            @inbounds if active
                if length(meta.dims) == 2
                    Au = diagonal * value
                    for dy in Int32(-1):Int32(1), dx in Int32(-1):Int32(1)
                        (dx == 0 && dy == 0) && continue
                        nb = clamp(tid + dx + meta.dims[1] * dy, Int32(1), meta.ncoarse)
                        Au -= weights[_coarse_slot(dx, dy)] * u[nb]
                    end
                else
                    Au = _coarse_apply_linear(u, tid, meta, mg.diag, mg.off, mg.capacity)
                end
                p = gamma * p + omega * dinv * (rhs - Au)
                value += p
                out[tid] = value
            end
            CUDA.CG.sync(group)
            u, out = out, u
        end
        return nothing
    end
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
            Au = _coarse_apply_linear(u, c, meta, mg.diag, mg.off, mg.capacity)
            p = gamma * mg.p[c] + omega * mg.inv_diag[c] * (mg.r[c] - Au)
            mg.p[c] = p
            out[c] = u[c] + p
        end
        CUDA.CG.sync(group)
        u, out = out, u
    end
    return nothing
end

@inline function _resident_coarse_apply!(group, tid, stride, mg, alpha, beta, sweeps, ::Val{Mode}) where {Mode}
    if Mode == PPE_MODE.multigrid_folded
        return _resident_folded_chebyshev!(group, tid, stride, mg, alpha, beta, sweeps)
    end
    return _resident_chebyshev!(group, tid, stride, mg, alpha, beta, sweeps)
end

@inline function _complement_coarse_value(u, r, diagonal_sum, coarse_invd)
    # A reused coarse operator may not support a newly occupied cell.
    # Keep Jacobi there instead of subtracting a mode the coarse solve cannot restore.
    return diagonal_sum > 0 && coarse_invd > 0 ? u - r / diagonal_sum : zero(u)
end

@inline _resident_complement_at(mg, c) =
    @inbounds _complement_coarse_value(mg.u[c], mg.r[c], mg.variant[c], mg.inv_diag[c])

function _resident_coarse_init_kernel!(mg, flags, sweeps, alpha, beta, mode::Val{Mode}) where {Mode}
    @inbounds flags[FL_STATUS] == Int32(0) || return nothing
    group = CUDA.CG.this_grid()
    tid = _thread_id()
    stride = gridDim().x * blockDim().x
    _resident_coarse_apply!(group, tid, stride, mg, alpha, beta, sweeps, mode)
    if Mode == PPE_MODE.multigrid_complement
        @inbounds for c in tid:stride:mg.meta[1].ncoarse
            mg.u[c] = _resident_complement_at(mg, c)
        end
    end
    return nothing
end

# Add Q diag(Q' A_c Q)^-1 Q' r_c. One owner per 2^D block handles
# restriction and prolongation, including incomplete edge aggregates.
@inline function _parent_correction!(u, r, diag, off, capacity, meta::CoarseGridMeta{D}, c) where {D}
    xyz = _coarse_coords_from_id(meta, c)
    any(isodd, xyz) && return nothing
    nx, ny = meta.dims[1], meta.dims[2]
    xmax = min(Int32(1), nx - xyz[1] - Int32(1))
    ymax = min(Int32(1), ny - xyz[2] - Int32(1))
    zmax = D == 2 ? Int32(0) : min(Int32(1), meta.dims[3] - xyz[3] - Int32(1))
    rhs = diagonal = scale = 0f0
    @inbounds for z in Int32(0):zmax, y in Int32(0):ymax, x in Int32(0):xmax
        i = c + x + nx * (y + ny * z)
        rhs += r[i]
        scale += diag[i]
        diagonal += diag[i]
        for dz in -z:(zmax-z), dy in -y:(ymax-y), dx in -x:(xmax-x)
            dx == dy == dz == 0 && continue
            slot = D == 2 ? _coarse_slot(dx, dy) : _coarse_slot(dx, dy, dz)
            diagonal -= off[i + (slot - Int32(1)) * capacity]
        end
    end
    # Skip empty and numerically singular Neumann aggregates.
    diagonal > 32f0 * eps(Float32) * scale || return nothing
    correction = rhs / diagonal
    @inbounds for z in Int32(0):zmax, y in Int32(0):ymax, x in Int32(0):xmax
        u[c + x + nx * (y + ny * z)] += correction
    end
    return nothing
end

function _parent_correction_kernel!(u, r, diag, off, capacity, metadata)
    c = _thread_id()
    @inbounds meta = metadata[1]
    c <= meta.ncoarse && _parent_correction!(u, r, diag, off, capacity, meta, c)
    return nothing
end

# With S = (I - omega D^-1 A)P, apply D^-1 + S B S' without storing
# a wider stencil. B remains the original aggregate Chebyshev correction.
@inline function _resident_smoothed!(group, tid, stride, n, mg, r, z, tmp, inv_diag,
    fs, pos, pt, starts, rows, grid, kernel, neg2_vol0, gauge, dir, sweeps, alpha, beta)
    omega = 2f0 / 3f0
    @inbounds for c in tid:stride:mg.meta[1].ncoarse
        mg.r[c] = 0f0
    end
    @inbounds for i in tid:stride:n
        tmp[i] = inv_diag[i] * r[i]
    end
    CUDA.CG.sync(group)
    padded = (n + Int32(31)) & ~Int32(31)
    @inbounds for i in tid:stride:padded
        ci = Int32(0)
        value = 0f0
        if i <= n
            ci = mg.id[i]
            ai = _ppe_apply_at(i, tmp, fs, pos, pt, nothing, starts, rows, grid, kernel,
                neg2_vol0, gauge, dir, nothing, nothing, Val(true), Val(false), Val(true))
            value = r[i] - omega * ai
        end
        _warp_add_coarse!(mg.r, ci, value)
    end
    CUDA.CG.sync(group)
    _resident_chebyshev!(group, tid, stride, mg, alpha, beta, sweeps)
    @inbounds for i in tid:stride:n
        ci = mg.id[i]
        tmp[i] = ci > Int32(0) ? mg.u[ci] : 0f0
    end
    CUDA.CG.sync(group)
    dot_rz = 0f0
    @inbounds for i in tid:stride:n
        ai = _ppe_apply_at(i, tmp, fs, pos, pt, nothing, starts, rows, grid, kernel,
            neg2_vol0, gauge, dir, nothing, nothing, Val(true), Val(false), Val(true))
        zi = tmp[i] + inv_diag[i] * (r[i] - omega * ai)
        z[i] = zi
        dot_rz += r[i] * zi
    end
    return dot_rz
end

function _persistent_pcg_kernel!(pressure, r, z, d, Ad, inv_diag, fs, pos, pt, starts, rows,
    nf_dev, grid, kernel, neg2_vol0, scalars, flags, mg, sweeps, alpha, beta, mode::Val{Mode}, ::Val{Stage}) where {Mode, Stage}
    @inbounds flags[FL_STATUS] == Int32(0) || return nothing
    group = CUDA.CG.this_grid()
    tid = _thread_id()
    stride = gridDim().x * blockDim().x
    smooth = Mode == PPE_MODE.multigrid_smoothed
    @inbounds begin
        n = nf_dev[1]
        # Only the owning thread accesses these entries. Directions still
        # need to be visible to neighbours in other blocks.
        if Stage > 0
            width = cld(length(pressure) % Int32, stride) * blockDim().x
            local_r = CUDA.CuDynamicSharedArray(Float32, width)
            local_Ad = Stage >= 2 ? CUDA.CuDynamicSharedArray(Float32, width, Int32(4) * width) : Ad
            local_p = Stage == 3 ? CUDA.CuDynamicSharedArray(Float32, width, Int32(8) * width) : pressure
            lane = threadIdx().x
            for i in tid:stride:n
                local_r[lane] = r[i]
                Stage == 3 && (local_p[lane] = pressure[i])
                lane += blockDim().x
            end
        else
            local_Ad, local_r, local_p = Ad, r, pressure
        end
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
            if smooth
                dot_rz = _resident_smoothed!(group, tid, stride, n, mg, r, z, Ad, inv_diag,
                    fs, pos, pt, starts, rows, grid, kernel, neg2_vol0, gauge, dir, sweeps, alpha, beta)
                rz_new = _resident_sum!(group, scalars, SC_B1_RZ, dot_rz)
                for i in tid:stride:n
                    d[i] = it == Int32(0) ? z[i] : z[i] + (rz_new / rz) * d[i]
                end
                rz = rz_new
                if tid == Int32(1)
                    scalars[SC_B0_R2] = 0f0
                end
                CUDA.CG.sync(group)
            end
            if !(rz > 0f0 && _pcg_finite(rz))
                status = Int32(2)
                break
            end
            if !smooth
                for c in tid:stride:nc
                    mg.r[c] = 0f0
                end
            end
            dad = 0f0
            lane = threadIdx().x
            for i in tid:stride:n
                ai = _ppe_apply_at(i, d, fs, pos, pt, nothing, starts, rows, grid, kernel,
                    neg2_vol0, gauge, dir, nothing, nothing, Val(true), Val(false), Val(true))
                local_Ad[Stage >= 2 ? lane : i] = ai
                lane += blockDim().x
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
            dot_rz = 0f0
            # All lanes enter the warp reduction, including the final partial warp.
            padded = (n + Int32(31)) & ~Int32(31)
            lane = threadIdx().x
            for i in tid:stride:padded
                ci = Int32(0)
                ri = 0f0
                if i <= n
                    idx = Stage > 0 ? lane : i
                    local_p[Stage == 3 ? lane : i] += step * d[i]
                    ri = local_r[idx] - step * local_Ad[Stage >= 2 ? lane : i]
                    local_r[idx] = ri
                    lane += blockDim().x
                    rr += ri * ri
                    if !smooth
                        dot_rz += ri * (inv_diag[i] * ri)
                    end
                    ci = mg.id[i]
                end
                if !smooth
                    # XOR pairs adjacent lanes; only the first (one-based odd) lane emits a shared sum.
                    same = CUDA.shfl_xor_sync(0xffffffff, ci, Int32(1)) == ci
                    other = CUDA.shfl_xor_sync(0xffffffff, ri, Int32(1))
                    if ci > 0 && (!same || isodd(tid))
                        _mg_atomic_add!(mg.r, ci, same ? ri + other : ri)
                    end
                end
            end
            r2 = _resident_sum!(group, scalars, SC_B0_R2, rr)
            if !_pcg_finite(r2) || r2 <= threshold || it == limit
                continue
            end
            if tid == Int32(1)
                scalars[SC_B0_DAD] = 0f0
                scalars[SC_B1_RZ] = 0f0
            end
            smooth && continue
            _resident_coarse_apply!(group, tid, stride, mg, alpha, beta, sweeps, mode)
            if Mode == PPE_MODE.multigrid_threelevel
                for c in tid:stride:nc
                    _parent_correction!(mg.u, mg.r, mg.diag, mg.off, mg.capacity, mg.meta[1], c)
                end
                CUDA.CG.sync(group)
            end
            # r'z = r'D^-1 r + (P'r)'u. Reduce both terms together, without
            # materializing z or adding a second grid-wide reduction.
            for c in tid:stride:nc
                if Mode == PPE_MODE.multigrid_complement
                    # The reduction's existing grid sync also publishes u to prolongation.
                    mg.u[c] = _resident_complement_at(mg, c)
                end
                dot_rz += mg.r[c] * mg.u[c]
            end
            rz_new = _resident_sum!(group, scalars, SC_B1_RZ, dot_rz)
            if tid == Int32(1)
                scalars[SC_B0_R2] = 0f0
            end
            factor = rz_new / rz
            rz = rz_new
            lane = threadIdx().x
            for i in tid:stride:n
                ci = mg.id[i]
                zi = inv_diag[i] * local_r[Stage > 0 ? lane : i] + (ci > Int32(0) ? mg.u[ci] : 0f0)
                d[i] = zi + factor * d[i]
                lane += blockDim().x
            end
            CUDA.CG.sync(group)
        end
        if Stage > 0
            lane = threadIdx().x
            for i in tid:stride:n
                r[i] = local_r[lane]
                Stage == 3 && (pressure[i] = local_p[lane])
                lane += blockDim().x
            end
        end
        if tid == Int32(1)
            flags[FL_ITERS] = it
            flags[FL_STATUS] = status
            scalars[SC_LAST_R2] = r2
        end
    end
    return nothing
end

function _persistent_stage_candidates(dim, vector_bytes, capacity)
    # Partial staging slowed down the 3D neighbour loop in paired solver runs.
    return min(3, capacity ÷ vector_bytes):-1:(dim == 2 ? 1 : 3)
end

@inline _resident_coarse_buffers(mg, variant) =
    (; id = mg.coarse_id, meta = mg.meta_dev, diag = mg.diag, inv_diag = mg.inv_diag,
        off = mg.off, capacity = Int32(mg.capacity), r = mg.r_c, u = mg.u_c, alt = mg.u_alt, p = mg.p_c, variant)

const _PPE_DEV_CAPS = Dict{Int32, NamedTuple{(:coop, :sms, :smem_per_sm, :smem_per_block), Tuple{Bool, Int, Int, Int}}}()
const _PPE_ACTIVE_BLOCKS = Dict{Tuple{Int32, UInt, Int, Int}, Int}()

@inline function _ppe_device_caps()
    dev = CUDA.device()
    did = Int32(CUDA.deviceid(dev))
    return get!(_PPE_DEV_CAPS, did) do
        (;
            coop = CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH) == 1,
            sms = Int(CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)),
            smem_per_sm = Int(CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR)),
            smem_per_block = Int(CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)),
        )
    end
end

@inline function _ppe_active_blocks(k_fun, threads::Int, shmem::Int = 0)
    did = Int32(CUDA.deviceid(CUDA.device()))
    key = (did, objectid(k_fun), threads, shmem)
    return get!(_PPE_ACTIVE_BLOCKS, key) do
        shmem == 0 ? Int(CUDA.active_blocks(k_fun, threads)) : Int(CUDA.active_blocks(k_fun, threads; shmem))
    end
end

function _launch_resident_coarse_init!(mg, flags, sweeps, alpha, beta, fastmath, mode, variant)
    coarse = _resident_coarse_buffers(mg, variant)
    args = (coarse, flags, Int32(sweeps), alpha, beta, mode)
    threads = 128
    sms = _ppe_device_caps().sms
    launch = @cuda launch=false fastmath=fastmath _resident_coarse_init_kernel!(args...)
    blocks = min(cld(mg.capacity, threads), sms * _ppe_active_blocks(launch.fun, threads))
    blocks > 0 || error("Persistent PCG cannot schedule a resident coarse grid")
    launch(args...; threads, blocks, cooperative = true)
    return nothing
end

function _launch_persistent_pcg!(pressure, ws, pos, pt, starts, rows, nf_dev, grid, kernel, neg2_vol0,
    flags, mg, sweeps, alpha, beta, fastmath, mode::Val{Mode}, variant) where {Mode}
    coarse = _resident_coarse_buffers(mg, variant)
    args = (pressure, ws.r, ws.z, ws.d, ws.Ad, ws.inv_diag, ws.free_surface, pos, pt, starts, rows,
        nf_dev, grid, kernel, neg2_vol0, ws.pcg_scalars, flags, coarse, Int32(sweeps), alpha, beta, mode)
    threads = 128
    caps = _ppe_device_caps()
    sms = caps.sms
    # Use the allocation length, not the current device fluid count: the same
    # cooperative launch can replay with a different fluid count.
    working_bytes = sizeof(pos) + 6 * sizeof(pressure) + (rows isa NamedTuple ? sizeof(rows.masks) : 0)
    if Mode != PPE_MODE.multigrid_smoothed && working_bytes > ws.l2_bytes
        capacity = sms * caps.smem_per_sm
        limit = caps.smem_per_block
        # The 25-weight folded stencil spills heavily at the usual five-block register budget.
        register_limit = Mode == PPE_MODE.multigrid_folded ? 160 : 96
        # r is read twice per iteration; Ad needs no copy in or out.
        for stage in _persistent_stage_candidates(length(eltype(pos)), sizeof(pressure), capacity)
            staged = @cuda launch=false maxregs=register_limit fastmath=fastmath _persistent_pcg_kernel!(args..., Val(stage))
            blocks = min(cld(length(pressure), threads), sms * _ppe_active_blocks(staged.fun, threads))
            blocks > 0 || continue
            bytes = stage * sizeof(Float32) * threads * cld(length(pressure), blocks * threads)
            if bytes + CUDA.memory(staged).shared <= limit && blocks <= sms * _ppe_active_blocks(staged.fun, threads, Int(bytes))
                staged(args..., Val(stage); threads, blocks, cooperative = true, shmem = bytes)
                return nothing
            end
        end
    end
    launch = @cuda launch=false fastmath=fastmath _persistent_pcg_kernel!(args..., Val(0))
    blocks = min(cld(length(pressure), threads), sms * _ppe_active_blocks(launch.fun, threads))
    blocks > 0 || error("Persistent PCG cannot schedule a resident grid")
    launch(args..., Val(0); threads, blocks, cooperative = true)
    return nothing
end
