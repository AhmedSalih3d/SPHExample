using CUDA, StaticArrays, SPHExampleGPU
using SPHExampleGPU.GPUCellGrid: CellListWorkspace, update_cell_list!
using LinearAlgebra: norm
using Statistics: median

function pressure_case(::Val{D}, side, preconditioner) where {D}
    dx = 0.002f0
    kernel = SPHKernelInstance{D, Float32}(WendlandC2(); h = 1.3f0 * dx)
    constants = (; ρ₀ = 1000f0, m₀ = 1000f0 * dx^D, g = 9.81f0)
    positions = [SVector{D, Float32}(Tuple(i)) * dx for i in vec(collect(CartesianIndices(ntuple(_ -> side, D))))]
    n = length(positions)
    src = (CuArray(positions), CuArray([0.1f0 * sin.(50f0 * x) for x in positions]), CUDA.fill(Fluid, n))
    pos, vel, pt = map(similar, src)
    cl = CellListWorkspace{D, Float32}(n; partitioned = true)
    update_cell_list!(cl, src[1], kernel.H⁻¹, src, (pos, vel, pt); particle_types = src[3])
    function variant(swap)
        ws = PPEWorkspace{Float32}(n)
        p = CUDA.zeros(Float32, n)
        other = similar(p)
        function run()
            if swap
                p, other = other, p
            end
            fill!(p, 0f0)
            it, residual = solve_ppe!(p, ws, pos, vel, pt, cl.CellStart, cl.grid_dev, kernel, constants, 1f-4;
                WallCellStart = cl.WallCellStart, WallRowMask = cl.WallRowMask,
                n_fluid_dev = cl.n_fluid_dev, n_fluid = n, host_grid = cl.grid,
                preconditioner, rtol = 1e-5, maxiter = 400, use_graph = true, cache_weights = false)
            CUDA.synchronize()
            @assert residual <= 1e-5 && ws.graph_capture_failures == 0
            return it
        end
        return run, () -> Array(p)
    end
    variants = map(variant, (false, true))
    times = zeros(2, 5)
    iters = zeros(Int, 2, 5)
    for (run, _) in variants
        for _ in 1:3
            run()
        end
    end
    for r in axes(times, 2)
        for i in (isodd(r) ? (1, 2) : (2, 1))
            run = variants[i][1]
            times[i, r] = @elapsed iters[i, r] = run()
        end
    end
    a, b = map(v -> v[2](), variants)
    err = norm(a - b) / norm(a)
    @assert err < 0.005 && maximum(iters) < 400
    println("$D-D n=$n $preconditioner fixed vs alternating pressure buffers ms=", median(times; dims=2) .* 1000,
        " iters=", iters, " relative pressure difference=", err)
end

for (d, side) in ((2, 150), (3, 28), (2, 300), (3, 45), (3, 16))
    pressure_case(Val(d), side, :multigrid)
end
