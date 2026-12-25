using CUDA, SPHExampleGPU, StaticArrays
using SPHExampleGPU.GPUCellGrid: CellListWorkspace, update_cell_list!
using Statistics: median

const PPE = SPHExampleGPU.GPUPPE
const TILE = 128

struct BlockTile{A, B}
    source::A
    tile::B
    offset::Int32
end

@inline function Base.getindex(a::BlockTile, j)
    k = j - a.offset
    @inbounds return Int32(1) <= k <= Int32(TILE) ? a.tile[k] : a.source[j]
end

function apply_rows!(out, pos, direction, rows, grid, starts, kernel, scale, ::Val{Share}) where {Share}
    i = PPE._thread_id()
    if Share
        positions = CuStaticSharedArray(eltype(pos), TILE)
        directions = CuStaticSharedArray(eltype(direction), TILE)
        lane = threadIdx().x
        if i <= length(pos)
            @inbounds positions[lane] = pos[i]
            @inbounds directions[lane] = direction[i]
        end
        sync_threads()
        pos = BlockTile(pos, positions, i - lane)
        direction = BlockTile(direction, directions, i - lane)
    end
    i > length(out) && return nothing
    # Keep the production mask walk, overflow scans and arithmetic identical.
    @inbounds out[i] = PPE._ppe_apply_masked(i, direction, nothing, pos, rows, kernel,
        scale, 0f0, false, PPE.load_grid(grid), starts)
    return nothing
end

function neighbor_reads(::Val{D}, side) where {D}
    dx = 0.002f0
    kernel = SPHKernelInstance{D, Float32}(WendlandC2(); h = 1.3f0 * dx)
    points = [SVector{D, Float32}(Tuple(i)) * dx for i in vec(collect(CartesianIndices(ntuple(_ -> side, D))))]
    n = length(points)
    src = (CuArray(points), CUDA.fill(Fluid, n))
    pos, pt = map(similar, src)
    ids = CuVector{Int32}(undef, n)
    cl = CellListWorkspace{D, Float32}(n; partitioned = true)
    update_cell_list!(cl, src[1], kernel.H⁻¹, (src..., cl.CellIDScratch), (pos, pt, ids); particle_types = src[2])
    masks = CuMatrix{D == 2 ? Tuple{Int32, UInt32} : UInt64}(undef, n, D == 2 ? 3 : 9)
    blocks = cld(n, TILE)
    @cuda threads=TILE blocks=blocks PPE.ppe_build_row_masks_kernel!(masks, pos, cl.CellStart, ids,
        cl.n_fluid_dev, cl.grid_dev, kernel)
    rows = (; ids, masks)
    direction = CuArray(sin.(Float32.(1:n)))
    outputs = (similar(direction), similar(direction))
    function batch(out, share, count)
        for _ in 1:count
            @cuda threads=TILE blocks=blocks apply_rows!(out, pos, direction, rows, cl.grid_dev, cl.CellStart,
                kernel, -2f0 * dx^D, share)
        end
    end
    modes = (Val(false), Val(true))
    for i in 1:2
        batch(outputs[i], modes[i], 10)
    end
    a, b = map(Array, outputs)
    @assert all(isfinite, a) && !iszero(a)
    relative_max = maximum(abs, a .- b) / maximum(abs, a)
    @assert relative_max <= 8eps(Float32)
    times = zeros(2, 8)
    for r in axes(times, 2), i in (isodd(r) ? (1, 2) : (2, 1))
        times[i, r] = CUDA.@elapsed batch(outputs[i], modes[i], 100)
    end
    println((; D, n, relative_max, direct_us = median(times[1, :]) * 1e4, shared_us = median(times[2, :]) * 1e4,
        paired_speedup = median(times[1, :] ./ times[2, :])))
end

for (d, side) in ((2, 151), (2, 300), (3, 28), (3, 45))
    neighbor_reads(Val(d), side)
end
