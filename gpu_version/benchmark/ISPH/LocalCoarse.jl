using CUDA, HDF5, SPHExampleGPU, StaticArrays, Statistics
using SPHExampleGPU.GPUCellGrid: CellListWorkspace, update_cell_list!
const PPE = SPHExampleGPU.GPUPPE

# Compare sorted fluid ranges, not global particle indices. A cell losing
# its last particle must be marked even though it has no current owner.
function mark_changes!(changed, old_start, old_pos, starts, pos, grid, meta)
    c = PPE._thread_id()
    c <= grid.ncells || return nothing
    @inbounds begin
        a, b = old_start[c], starts[c]
        n = starts[c + Int32(1)] - b
        moved = n != old_start[c + Int32(1)] - a
        if !moved
            for k in Int32(1):n
                if old_pos[a+k] != pos[b+k]
                    moved = true
                    break
                end
            end
        end
        if moved
            _, id = PPE._coarse_coords_and_id(grid, meta, c)
            CUDA.atomic_max!(pointer(changed, id), Int32(1))
        end
    end
    return nothing
end

# A row depends on both endpoints of every edge in its 3x3 stencil.
function expand_changes!(dirty, changed, meta)
    c = PPE._thread_id()
    c <= meta.ncoarse || return nothing
    x, y = PPE._coarse_coords_from_id(meta, c)
    nx, ny = meta.dims
    flag = Int32(0)
    @inbounds for j in max(Int32(0), y-Int32(1)):min(ny-Int32(1), y+Int32(1))
        for i in max(Int32(0), x-Int32(1)):min(nx-Int32(1), x+Int32(1))
            flag |= changed[Int32(1) + i + nx*j]
        end
    end
    @inbounds dirty[c] = flag != Int32(0)
    return nothing
end

function snapshot(points, types, kernel)
    n = length(points)
    cl = CellListWorkspace{2, Float32}(n; partitioned = true, x_reach = 4)
    x, pt = CuArray(points), CuArray(types)
    pos, sorted_pt, ids = similar(x), similar(pt), similar(cl.CellIDScratch)
    update_cell_list!(cl, x, kernel.H⁻¹, (x, pt, cl.CellIDScratch), (pos, sorted_pt, ids); particle_types = pt)
    meta = PPE._compute_coarse_meta(cl.grid, Float32, 0)
    nf = count(==(Fluid), types)
    @assert only(Array(cl.n_fluid_dev)) == nf
    coarse = CUDA.zeros(Int32, nf)
    flags = CUDA.zeros(Int32, PPE.PCG_NUM_FLAGS)
    fs = CUDA.zeros(UInt8, nf)
    @cuda threads=128 blocks=cld(nf, 128) PPE.mg_assign_coarse_id_kernel!(
        coarse, CuArray([meta]), fs, pos, sorted_pt, nothing, ids, cl.n_fluid_dev,
        cl.grid_dev, kernel.H⁻¹, nothing, flags, Val(true))
    return (; cl, pos, sorted_pt, ids, coarse, meta, flags, fs, nf)
end

function assemble!(mg, s, kernel, scalars, dirty)
    (; cl, pos, sorted_pt, ids, coarse, meta, flags, fs, nf) = s
    cap = Int32(mg.capacity)
    blocks = cld(meta.ncoarse, 128)
    @cuda threads=128 blocks=blocks PPE.mg_zero_matrix_kernel!(mg.diag, mg.off, mg.r_c, mg.meta_dev, cap, dirty)
    @cuda threads=128 blocks=cld(nf, 128) always_inline=true fastmath=true PPE.ppe_coarse_assemble_kernel!(
        coarse, mg.diag, mg.off, mg.meta_dev, cap, fs, pos, sorted_pt, nothing, cl.CellStart, ids,
        cl.n_fluid_dev, cl.grid_dev, kernel, -2f0 * 0.025f0^2, nothing, nothing, scalars, flags,
        Val(true), Val(false), dirty)
    @cuda threads=128 blocks=blocks PPE.mg_coarse_finalize_kernel!(mg.inv_diag, mg.r_c, mg.u_c, mg.diag, mg.meta_dev)
end

function compare_updates(label, a, b, kernel)
    grid, meta = a.cl.grid, a.meta
    grid == b.cl.grid && meta == b.meta && a.nf == b.nf || error("Grid/population changed: full rebuild required")
    nc = Int(meta.ncoarse)
    function workspace()
        mg = PPE.CoarseGridWorkspace{2, Float32}(a.nf, nc)
        copyto!(mg.meta_dev, [meta])
        return mg
    end
    full, partial = workspace(), workspace()
    scalars = CUDA.zeros(Float32, PPE.PCG_NUM_SCALARS)
    CUDA.@allowscalar scalars[PPE.SC_GAUGE] = 1f-6
    changed, dirty = CUDA.zeros(Int32, nc), CUDA.zeros(Bool, nc)
    old_start = a.cl.CellStart[1:grid.ncells+1]
    old_pos = a.pos[1:a.nf]
    assemble!(partial, a, kernel, scalars, nothing)
    function update!(s)
        fill!(changed, Int32(0))
        @cuda threads=128 blocks=cld(grid.ncells, 128) mark_changes!(
            changed, old_start, old_pos, s.cl.CellStart, s.pos, grid, meta)
        @cuda threads=128 blocks=cld(nc, 128) expand_changes!(dirty, changed, meta)
        assemble!(partial, s, kernel, scalars, dirty)
        copyto!(old_start, 1, s.cl.CellStart, 1, length(old_start))
        copyto!(old_pos, 1, s.pos, 1, s.nf)
    end
    rebuild!(s) = assemble!(full, s, kernel, scalars, nothing)
    for s in (b, a)
        update!(s)
        rebuild!(s)
        for field in (:diag, :inv_diag, :off)
            x, y = Array(getfield(partial, field)), Array(getfield(full, field))
            @assert all(isapprox.(x, y; rtol = 1f-5)) (label, field, maximum(abs, x-y))
        end
    end
    # Each replay ends at a, so both transitions always see the correct history.
    graphs = map((rebuild!, update!)) do run
        graph = CUDA.capture() do
            for _ in 1:10
                run(b)
                run(a)
            end
        end
        exec = CUDA.instantiate(graph)
        CUDA.launch(exec)
        CUDA.synchronize()
        exec
    end
    for _ in 1:60, graph in graphs
        CUDA.launch(graph)
    end
    CUDA.synchronize()
    us = zeros(2, 10)
    for k in axes(us, 2), i in (isodd(k) ? (1, 2) : (2, 1))
        us[i, k] = 1e6 * (CUDA.@elapsed CUDA.launch(graphs[i])) / 20
    end
    @assert all(>(0), us)
    fraction = count(Array(dirty)) / nc
    println("$label: dirty=$(round(100fraction; digits=2))% full/local us=",
        round.(vec(median(us; dims=2)); digits=2), " paired speedup=", round(median(us[1,:] ./ us[2,:]); digits=3))
    return fraction
end

function replay(path)
    kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = 1.5f0 * 0.025f0)
    h5open(path, "r") do file
        root = file["VTKHDF"]
        counts = read(root["NumberOfPoints"])
        length(counts) >= 401 && all(==(86100), counts) || error("Expected the full Re100 dx=0.025 MovingSquare output")
        function frame(k)
            rows = (k*86100+1):((k+1)*86100)
            xy = Float32.(root["Points"][1:2, rows])
            return collect(reinterpret(SVector{2,Float32}, vec(xy))), ParticleType.(root["PointData/Type"][rows])
        end
        x, types = frame(25)
        a = snapshot(x, types, kernel)
        @assert compare_updates("stationary", a, a, kernel) == 0
        moved = copy(x)
        for i in eachindex(x)
            if types[i] == Fluid && 4f0 < x[i][1] < 4.3f0 && 2f0 < x[i][2] < 2.3f0
                moved[i] += SVector(0.35f0, 0f0)
            end
        end
        @assert 0 < compare_updates("local displacement", a, snapshot(moved, types, kernel), kernel) < 0.25
        for k in (25, 150, 275, 399)
            prev = k == 25 ? a : snapshot(frame(k)..., kernel)
            compare_updates("frames $k-$(k+1)", prev, snapshot(frame(k+1)..., kernel), kernel)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    replay(only(ARGS))
end
