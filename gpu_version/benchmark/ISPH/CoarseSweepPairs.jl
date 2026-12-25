using CUDA, SPHExampleGPU
using Statistics: median

const PPE = SPHExampleGPU.GPUPPE
const ALPHA = 0.15f0
const BETA = 2f0

# Skip publishing sweep one. Its value at any neighboring row depends
# only on the diagonal and the already-restricted residual.
@inline function first_pair!(group, tid, stride, mg, alpha, beta, sweeps)
    @inbounds meta = mg.meta[1]
    if sweeps < Int32(2) || meta.ncoarse > stride
        return PPE._resident_chebyshev!(group, tid, stride, mg, alpha, beta, sweeps)
    end
    theta = 0.5f0 * (beta + alpha)
    delta = 0.5f0 * (beta - alpha)
    sigma = theta / delta
    rho = inv(sigma)
    omega0 = inv(theta)
    active = tid <= meta.ncoarse
    @inbounds rhs = active ? mg.r[tid] : 0f0
    @inbounds dinv = active ? mg.inv_diag[tid] : 0f0
    @inbounds diagonal = active ? mg.diag[tid] : 0f0
    weights = ntuple(k -> active ? (@inbounds mg.off[tid + Int32(k - 1) * mg.capacity]) : 0f0, Val(8))
    p = omega0 * dinv * rhs
    value = p
    u, out = iseven(sweeps) ? (mg.u, mg.alt) : (mg.alt, mg.u)
    for sweep in Int32(2):sweeps
        next = inv(2f0 * sigma - rho)
        gamma = next * rho
        omega = 2f0 * next / delta
        rho = next
        @inbounds if active
            au = diagonal * value
            for dy in Int32(-1):Int32(1), dx in Int32(-1):Int32(1)
                (dx == dy == 0) && continue
                nb = clamp(tid + dx + meta.dims[1] * dy, Int32(1), meta.ncoarse)
                neighbor = sweep == Int32(2) ? omega0 * mg.inv_diag[nb] * mg.r[nb] : out[nb]
                au -= weights[PPE._coarse_slot(dx, dy)] * neighbor
            end
            p = gamma * p + omega * dinv * (rhs - au)
            value += p
            u[tid] = value
        end
        CUDA.CG.sync(group)
        u, out = out, u
    end
    return nothing
end

function coarse_sweeps!(mg, sweeps, repeats, ::Val{Pair}) where {Pair}
    grid = CUDA.CG.this_grid()
    tid = PPE._thread_id()
    stride = gridDim().x * blockDim().x
    for _ in Int32(1):repeats
        if Pair
            first_pair!(grid, tid, stride, mg, ALPHA, BETA, sweeps)
        else
            PPE._resident_chebyshev!(grid, tid, stride, mg, ALPHA, BETA, sweeps)
        end
    end
    return nothing
end

# A 16×8 block tile needs one extra first-sweep row on every side. The
# second sweep reads those values from shared memory, not from other blocks.
function tiled_sweeps!(mg, sweeps, repeats)
    grid = CUDA.CG.this_grid()
    tid = PPE._thread_id()
    stride = gridDim().x * blockDim().x
    lane = threadIdx().x - Int32(1)
    tx, ty = Int32(16), Int32(8)
    width, height = tx + Int32(2), ty + Int32(2)
    first_u = CUDA.CuStaticSharedArray(Float32, 180)
    @inbounds meta = mg.meta[1]
    nx, ny = meta.dims
    tiles_x = cld(nx, tx)
    tiles = tiles_x * cld(ny, ty)
    theta = 0.5f0 * (BETA + ALPHA)
    delta = 0.5f0 * (BETA - ALPHA)
    sigma = theta / delta
    for _ in Int32(1):repeats
        rho = inv(sigma)
        phases = cld(sweeps - Int32(1), Int32(2))
        u, out = iseven(phases) ? (mg.u, mg.alt) : (mg.alt, mg.u)
        p, pout = mg.p, mg.p_alt
        @inbounds for c in tid:stride:meta.ncoarse
            u[c] = p[c] = inv(theta) * mg.inv_diag[c] * mg.r[c]
        end
        CUDA.CG.sync(grid)
        for _ in Int32(2):Int32(2):sweeps-Int32(1)
            next = inv(2f0 * sigma - rho)
            gamma1, omega1 = next * rho, 2f0 * next / delta
            rho = inv(2f0 * sigma - next)
            gamma2, omega2 = rho * next, 2f0 * rho / delta
            for tile in blockIdx().x-Int32(1):gridDim().x:tiles-Int32(1)
                x0, y0 = (tile % tiles_x) * tx, (tile ÷ tiles_x) * ty
                lx, ly = lane % tx, lane ÷ tx
                center = Int32(2) + lx + width * (ly + Int32(1))
                x, y = x0 + lx, y0 + ly
                increment = 0f0
                @inbounds if x < nx && y < ny
                    c = Int32(1) + x + nx * y
                    au = PPE._coarse_apply_linear(u, c, meta, mg.diag, mg.off, mg.capacity)
                    increment = gamma1 * p[c] + omega1 * mg.inv_diag[c] * (mg.r[c] - au)
                    first_u[center] = u[c] + increment
                else
                    first_u[center] = 0f0
                end
                # Threads also fill the 52 perimeter slots, including corners.
                perimeter = Int32(2) * (width + ty)
                @inbounds if lane < perimeter
                    ex, ey = if lane < Int32(2) * width
                        lane % width, lane < width ? Int32(0) : height - Int32(1)
                    else
                        k = lane - Int32(2) * width
                        iseven(k) ? Int32(0) : width - Int32(1), Int32(1) + k ÷ Int32(2)
                    end
                    hx, hy = x0 + ex - Int32(1), y0 + ey - Int32(1)
                    value = 0f0
                    if Int32(0) <= hx < nx && Int32(0) <= hy < ny
                        c = Int32(1) + hx + nx * hy
                        au = PPE._coarse_apply_linear(u, c, meta, mg.diag, mg.off, mg.capacity)
                        value = u[c] + (gamma1 * p[c] + omega1 * mg.inv_diag[c] * (mg.r[c] - au))
                    end
                    first_u[Int32(1) + ex + width * ey] = value
                end
                CUDA.sync_threads()
                @inbounds if x < nx && y < ny
                    c = Int32(1) + x + nx * y
                    value = first_u[center]
                    au = mg.diag[c] * value
                    for dy in Int32(-1):Int32(1), dx in Int32(-1):Int32(1)
                        (dx == dy == 0) && continue
                        slot = PPE._coarse_slot(dx, dy)
                        au -= mg.off[c + (slot - Int32(1)) * mg.capacity] * first_u[center + dx + width * dy]
                    end
                    pc = gamma2 * increment + omega2 * mg.inv_diag[c] * (mg.r[c] - au)
                    pout[c] = pc
                    out[c] = value + pc
                end
                tile + gridDim().x < tiles && CUDA.sync_threads()
            end
            CUDA.CG.sync(grid)
            u, out = out, u
            p, pout = pout, p
        end
        if iseven(sweeps)
            next = inv(2f0 * sigma - rho)
            gamma, omega = next * rho, 2f0 * next / delta
            @inbounds for c in tid:stride:meta.ncoarse
                au = PPE._coarse_apply_linear(u, c, meta, mg.diag, mg.off, mg.capacity)
                out[c] = u[c] + (gamma * p[c] + omega * mg.inv_diag[c] * (mg.r[c] - au))
            end
            CUDA.CG.sync(grid)
        end
    end
    return nothing
end

function compare_sweeps(nx, ny)
    dims = Int32.((nx, ny))
    meta = PPE._make_coarse_meta((Int32(1), Int32(1)), (Int32(0), Int32(0)), dims)
    n = Int(meta.ncoarse)
    cap = n + 17
    off = zeros(Float32, cap, 8)
    diag = ones(Float32, n)
    for y in 1:ny, x in 1:nx, dy in Int32(-1):Int32(1), dx in Int32(-1):Int32(1)
        (dx == dy == 0 || !(1 <= x + dx <= nx && 1 <= y + dy <= ny)) && continue
        row = x + nx * (y - 1)
        weight = 0.125f0 + 0.0125f0 * (x + y + 0.5f0 * (dx + dy))
        off[row, PPE._coarse_slot(dx, dy)] = weight
        diag[row] += weight
    end
    mg = (; meta = CuArray([meta]), diag = CuArray(diag), inv_diag = CuArray(inv.(diag)),
        off = CuArray(vec(off)), capacity = Int32(cap), r = CuArray(sin.(0.1f0 .* (1:n))),
        u = CUDA.zeros(Float32, n), alt = CUDA.zeros(Float32, n), p = CUDA.zeros(Float32, n), p_alt = CUDA.zeros(Float32, n))
    threads = 128
    pair_modes = (Val(false), Val(true))
    kernels = map(pair_modes) do pair
        @cuda launch=false fastmath=true coarse_sweeps!(mg, Int32(16), Int32(1), pair)
    end
    tiled = @cuda launch=false fastmath=true tiled_sweeps!(mg, Int32(16), Int32(1))
    sms = CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    blocks = min(24, sms * minimum(k -> CUDA.active_blocks(k.fun, threads), (kernels..., tiled)))
    function run(i, sweeps, repeats)
        i == 3 && return tiled(mg, Int32(sweeps), Int32(repeats); threads, blocks, cooperative = true)
        kernels[i](mg, Int32(sweeps), Int32(repeats), pair_modes[i]; threads, blocks, cooperative = true)
    end
    for sweeps in (1, 2, 3, 9, 16)
        run(1, sweeps, 1)
        baseline = Array(mg.u)
        for i in 2:3
            foreach(a -> fill!(a, NaN32), (mg.u, mg.alt, mg.p, mg.p_alt))
            run(i, sweeps, 1)
            @assert isapprox(baseline, Array(mg.u); rtol = 1e-6) (dims, sweeps, i)
        end
    end
    repeats = 100
    for i in 1:3
        run(i, 16, repeats)
    end
    CUDA.synchronize()
    timings = zeros(3, 12)
    for k in axes(timings, 2), i in (isodd(k) ? (1, 2, 3) : (3, 2, 1))
        timings[i, k] = 1e6 * (CUDA.@elapsed run(i, 16, repeats)) / repeats
    end
    medians = vec(median(timings; dims = 2))
    println((; dims, rows = n, blocks, baseline_us = medians[1], first_pair_us = medians[2],
        tiled_us = medians[3], first_pair_speedup = median(timings[1, :] ./ timings[2, :]),
        tiled_speedup = median(timings[1, :] ./ timings[3, :])))
end

if abspath(PROGRAM_FILE) == @__FILE__
    foreach(dims -> compare_sweeps(dims...), ((1, 1), (24, 20), (57, 33), (60, 48), (65, 49)))
end
