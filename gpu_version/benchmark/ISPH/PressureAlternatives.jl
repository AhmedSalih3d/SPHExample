using CUDA, LinearAlgebra, SparseArrays, StaticArrays, SPHExampleGPU
using SPHExampleGPU.GPUCellGrid: CellListWorkspace, update_cell_list!

# Closed, fluid-only snapshot. Extract the actual directed SELL rows rather
# than constructing a different Laplacian for the experimental solvers.
function snapshot(side, ::Val{D}) where {D}
    dx = 0.002f0
    kernel = SPHKernelInstance{D, Float32}(WendlandC2(); h = 1.3f0 * dx)
    constants = (; ρ₀ = 1000f0, m₀ = 1000f0 * dx^D, g = 9.81f0)
    cells = vec(collect(CartesianIndices(ntuple(_ -> side, D))))
    points = [SVector{D, Float32}(Tuple(i)) * dx for i in cells]
    n = length(points)
    src = (CuArray(points), CuArray([0.1f0 * sin.(50f0 * x) for x in points]), CUDA.fill(Fluid, n))
    pos, vel, pt = map(similar, src)
    cl = CellListWorkspace{D, Float32}(n; partitioned = true)
    update_cell_list!(cl, src[1], kernel.H⁻¹, src, (pos, vel, pt); particle_types = src[3])
    ws = PPEWorkspace{Float32}(n)
    gauge = 1f-6
    solve_ppe!(CUDA.zeros(Float32, n), ws, pos, vel, pt, cl.CellStart, cl.grid_dev, kernel, constants, 1f-4;
        WallCellStart = cl.WallCellStart, n_fluid_dev = cl.n_fluid_dev, n_fluid = n,
        host_grid = cl.grid, cache_weights = true, maxiter = 1, gauge = Float64(gauge))
    count, ptr, js, weights = map(Array, (ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w))
    minimum(count[1:n]) >= 0 || error("Snapshot requires complete interior SELL rows")
    rows, cols, vals = Int[], Int[], Float64[]
    for i in 1:n, k in 0:(count[i]-1)
        slot = ptr[cld(i, 32)] + mod1(i, 32) + 32k
        push!(rows, i)
        push!(cols, js[slot])
        push!(vals, weights[slot])
    end
    W = sparse(rows, cols, vals, n, n)
    @assert issymmetric(W) && minimum(vals) >= 0
    A = spdiagm(vec(sum(W; dims = 2)) .+ gauge) - W
    function exact!(y, x)
        SPHExampleGPU.GPUPPE.launch_ppe_apply!(y, x, ws, pos, pt, cl.CellStart, cl.grid_dev,
            kernel, constants.m₀, constants.ρ₀; gauge, n_fluid_dev = cl.n_fluid_dev, n_fluid = n)
        return y
    end
    return (; A, W, b = ws.b, exact!, gauge, h = kernel.h, coords = [round.(Int, x / dx) .- 1 for x in Array(pos)])
end

function transfer(A, coords, stride, smooth)
    keys = [x .÷ stride for x in coords]
    groups = unique(keys)
    ids = Dict(k => i for (i, k) in enumerate(groups))
    P = sparse(1:length(keys), [ids[k] for k in keys], ones(length(keys)))
    if smooth
        P -= (2/3) * spdiagm(inv.(diag(A))) * (A * P)
    end
    return P, groups
end

# Only changed fine rows contribute to the Galerkin difference. Retain
# both old and new transfers: a moved particle may leave an aggregate.
function update_coarse(C, A, B, P, Q)
    size(P) == size(Q) || return Q' * B * Q
    dA, dP = dropzeros!(B - A), dropzeros!(Q - P)
    changed = unique!(vcat(rowvals(dA), rowvals(dP)))
    isempty(changed) && return C
    length(changed) > size(A, 1) ÷ 4 && return Q' * B * Q
    # Q' B Q - P' A P = Q' dA Q + dP' A Q + P' A dP
    R = A[changed, :]
    H = dP[changed, :]
    return C + Q[changed, :]' * (dA[changed, :] * Q) + H' * (R * Q) + (R * P)' * H
end

function correction(C, P)
    d = diag(C)
    @assert all(>(0), d)
    # Bound the scaled spectral radius even for non-M-matrix coarse stencils.
    omega = 1.8 / maximum(vec(sum(abs, C; dims = 2)) ./ d)
    scale = CuArray(Float32.(collect(omega ./ d)))
    G, U = cu(C), cu(P)
    function apply(r)
        b = U' * r
        x = scale .* b
        for _ in 2:10
            x .+= scale .* (b .- G * x)
        end
        return U * x
    end
    return apply
end

function hierarchy(s, levels, smooth)
    P, groups = transfer(s.A, s.coords, 3, smooth)
    C = P' * s.A * P
    @assert isapprox(C, C'; rtol = 1e-12)
    mid = correction(C, P)
    invdiag = CuArray(Float32.(collect(inv.(diag(s.A)))))
    levels == 2 && return r -> invdiag .* r .+ mid(r)
    Q, _ = transfer(C, groups, 3, smooth)
    coarse = correction(Q' * C * Q, P * Q)
    return r -> invdiag .* r .+ mid(r) .+ coarse(r)
end

function check_updates(s, smooth)
    A = s.A
    P, _ = transfer(A, s.coords, 3, smooth)
    C = P' * A * P
    # Remove an old edge, introduce a new one, change aggregate membership.
    n = size(A, 1)
    j = first(rowvals(s.W)[nzrange(s.W, 1)])
    edge(a, b) = sparse([a,b,a,b], [a,b,b,a], [1.,1.,-1.,-1.], n, n)
    B = A + s.W[1, j] * (edge(1, n) - edge(1, j))
    coords = copy(s.coords)
    coords[1], coords[end] = coords[end], coords[1]
    Q, _ = transfer(B, coords, 3, smooth)
    # Keep aggregate numbering stable after crossing a cell boundary.
    old = unique([x .÷ 3 for x in s.coords])
    new = unique([x .÷ 3 for x in coords])
    ids = Dict(k => i for (i, k) in enumerate(new))
    Q = Q[:, [ids[k] for k in old]]
    @assert length(unique(vcat(rowvals(dropzeros!(B-A)), rowvals(dropzeros!(Q-P))))) <= n ÷ 4
    updated = update_coarse(C, A, B, P, Q)
    @assert isapprox(updated, Q' * B * Q; rtol = 1e-12)
    @assert isapprox(correction(updated, Q)(s.b), correction(Q' * B * Q, Q)(s.b); rtol = 1f-5)
    @assert isapprox(update_coarse(updated, B, A, Q, P), C; rtol = 1e-12)
end

function pcg!(x, b, apply!, precondition, tol)
    y = similar(x)
    r = b - apply!(y, x)
    limit = tol * norm(b)
    norm(r) <= limit && return 0
    d = precondition(r)
    rz = dot(r, d)
    for k in 1:500
        apply!(y, d)
        curvature = dot(d, y)
        curvature > 0 && rz > 0 || error("Non-positive PCG curvature")
        alpha = rz / curvature
        x .+= alpha .* d
        r .-= alpha .* y
        norm(r) <= limit && return k
        z = precondition(r)
        next = dot(r, z)
        d .= z .+ (next / rz) .* d
        rz = next
    end
    error("PCG iteration limit")
end

function solve(s, op, precondition)
    x = similar(s.b)
    fill!(x, 0f0)
    it = pcg!(x, s.b, op, precondition, 8f-4)
    residual() = norm(s.b - s.exact!(similar(x), x)) / norm(s.b)
    initial = residual()
    extra = initial > 1f-3 ? pcg!(x, s.b, s.exact!, precondition, 5f-4) : 0
    final = residual()
    @assert final <= 1f-3
    return (; it, extra, initial, final)
end

function screen(side, dim)
    s = snapshot(side, Val(dim))
    println("$dim-D n=$(length(s.b))")
    for smooth in (false, true)
        check_updates(s, smooth)
        for levels in (2, 3)
            pre = hierarchy(s, levels, smooth)
            @assert dot(s.b, pre(s.b)) > 0
            solve(s, s.exact!, pre)
            seconds = @elapsed result = solve(s, s.exact!, pre)
            println("levels=$levels smooth=$smooth ms=$(1000seconds) $result")
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    screen(72, 2)
    screen(15, 3)
end
