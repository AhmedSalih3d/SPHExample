using CUDA
using LinearAlgebra
using SPHExampleGPU
using Test

const CoarseVariantPPE = SPHExampleGPU.GPUPPE

struct SerialCoarseGrid end
CUDA.CG.sync(::SerialCoarseGrid) = nothing

function dense_chebyshev(H, g, a, b, degree)
    theta, delta = (b + a) / 2, (b - a) / 2
    sigma = theta / delta
    rho = inv(sigma)
    p = g / theta
    u = copy(p)
    for _ in 2:degree
        next = inv(2 * sigma - rho)
        p = (next * rho) .* p .+ (2 * next / delta) .* (g - H * u)
        u .+= p
        rho = next
    end
    return u
end

@testset "Folded coarse Chebyshev, including edges and empty rows" begin
    for (nx, ny) in ((1, 1), (1, 4), (4, 3))
        n = nx * ny
        dims = (Int32(nx), Int32(ny))
        meta = CoarseVariantPPE._make_coarse_meta((Int32(1), Int32(1)), (Int32(0), Int32(0)), dims)
        capacity = Int32(n + 3)
        coords = Tuple.(CartesianIndices((nx, ny)))
        A = zeros(Float32, n, n)
        empty = n > 1 ? 3 : 0
        for i in 1:n, j in (i+1):n
            (i == empty || j == empty) && continue
            dx, dy = coords[j] .- coords[i]
            max(abs(dx), abs(dy)) <= 1 || continue
            A[i, j] = A[j, i] = -0.1f0 * (i + j)
        end
        for i in 1:n
            i == empty || (A[i, i] = 0.25f0 - sum(@view A[i, :]))
        end
        diagonal = diag(A)
        inv_diag = [iszero(d) ? 0f0 : inv(d) for d in diagonal]
        off = fill(NaN32, 8 * capacity)
        for i in 1:n, j in 1:n
            i == j && continue
            dx, dy = coords[j] .- coords[i]
            max(abs(dx), abs(dy)) <= 1 || continue
            slot = CoarseVariantPPE._coarse_slot(Int32(dx), Int32(dy))
            off[i + (slot - 1) * capacity] = -A[i, j]
        end
        a, b = 0.02f0, 2f0
        stencil = fill(NaN32, 25 * capacity)
        r = sin.(Float32.(1:n))
        u = cos.(Float32.(1:n))
        for c in Int32(1):Int32(n)
            CoarseVariantPPE._prepare_folded_row!(stencil, c, meta, diagonal, inv_diag, off, capacity, a + b)
        end
        H = Diagonal(inv_diag) * A
        H2 = H * ((a + b) * I - H)
        applied = map(Int32(1):Int32(n)) do c
            weights = CoarseVariantPPE._folded_weights(stencil, c, capacity)
            CoarseVariantPPE._folded_apply_at(u, u[c], weights, c, dims[1], Int32(n))
        end
        @test applied ≈ H2 * u rtol = 2e-6
        mg = (; diag = diagonal, inv_diag, off, meta = [meta], capacity, r, u = similar(r),
            alt = similar(r), p = similar(r), variant = stencil)
        for degree in Int32[2, 6, 16]
            # One serial owner also exercises the resident strided scratch path.
            CoarseVariantPPE._resident_folded_chebyshev!(SerialCoarseGrid(), Int32(1), Int32(1), mg, a, b, degree)
            @test mg.u ≈ dense_chebyshev(H, inv_diag .* r, a, b, degree) rtol = 4e-6
        end
    end
end

@testset "Resident variants do not alias fast graph flags" begin
    fingerprints = [
        CoarseVariantPPE._fast_graph_flags(id, cache, ntuple(_ -> false, 15)...)
        for id in values(CoarseVariantPPE.PPE_MODE), cache in Int32(0):Int32(3)
    ]
    @test allunique(fingerprints)
end
