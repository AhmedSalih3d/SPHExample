using Test, SPHExampleGPU
include("square_drag.jl")

@testset "Moving square ghost offsets after translation and sorting" begin
    for n in (20, 40, 41)
        dx = 1.0 / n
        body_size = SVector(1.0, 1.0)
        origin = SVector(1.5, 2.5)
        points = [origin + dx * SVector(i - (n + 1) / 2, j - (n + 1) / 2) for i in 1:n, j in 1:n]
        # Reference the original wall construction before Float32 translation.
        offsets = map(points) do p
            rel = p - origin
            gap = body_size / 2 - abs.(rel)
            SVector{2, Float32}(ntuple(d -> isapprox(gap[d], minimum(gap); atol = 1e-12) ?
                2 * (rel[d] >= 0 ? 1 : -1) * gap[d] : 0.0, 2))
        end
        order = reverse(eachindex(vec(points)))
        moved = [SVector{2, Float64}(Float32.(points[i]) + SVector(6.12345f0, 0f0)) for i in order]
        center = sum(moved) / length(moved)
        for table in (offsets, nothing)
            recovered = [square_ghost_offset(x, center, body_size, dx, table) for x in moved]
            @test recovered == offsets[order]
            @test count(v -> all(!iszero, v), recovered) == 2n - isodd(n)
        end
    end
end
