module SparseBrickGridTests

using Test, SPHExampleGPU, CUDA, StaticArrays, LinearAlgebra

const G = SPHExampleGPU.GPUCellGrid

include(joinpath(@__DIR__, "..", "benchmark", "cases.jl"))

find_bench_case(name) = only(filter(c -> c.name == name, BENCH_CASES))

function reference_morton3d(x::Integer, y::Integer, z::Integer)
    out = UInt64(0)
    for b in 0:20
        out |= ((UInt64(x) >> b) & UInt64(1)) << (3b)
        out |= ((UInt64(y) >> b) & UInt64(1)) << (3b + 1)
        out |= ((UInt64(z) >> b) & UInt64(1)) << (3b + 2)
    end
    return out
end

function brick_neighbor_count_kernel!(counts_out, sum_dist_out, Positions, Pairs, CellStart, CellID,
                                      gridarg, H, H², H⁻¹, cell_overflow, ::Val{SphClip}, n::Int32) where {SphClip}
    i = G.thread_index()
    i > n && return nothing
    grid = G.load_grid(gridarg)
    s = G.cell_size(grid, H)
    use_clip = SphClip && cell_overflow !== nothing
    δ_ov = use_clip ? G.load_cell_overflow(cell_overflow, eltype(H)) : zero(eltype(H))
    @inbounds begin
        pᵢ = Pairs isa AbstractVector{<:G.PosCell} ? G.load_pos_cell(Pairs, i) : Pairs[i]
        c = pᵢ isa G.PosCell ? pᵢ.cell : CellID[i]
        relᵢ = use_clip ? (pᵢ isa G.PosCell ? pᵢ.rel :
            SVector{3, eltype(H)}(Positions[i] - G.cell_anchor(G.global_coords(grid, c), s, eltype(eltype(Positions))))) :
            zero(SVector{3, eltype(H)})
        nb = G.row_neighborhood(grid, c)
        cnt = Int32(0)
        dsum = Float64(0.0)
        for row in SPHExampleGPU.GPUKernels.interaction_rows(grid)
            b0, b1, row_local_off = G.row_active_bricks(grid, nb, row)
            (b0 | b1) == Int32(0) && continue
            dx_lo = -G.x_reach(grid)
            dx_hi = G.x_reach(grid)
            if use_clip
                dx_lo, dx_hi = G.spherical_row_xbounds(grid, row, relᵢ, s, H, H², H⁻¹, δ_ov)
                dx_lo > dx_hi && continue
            end
            for piece in Int32(0):G.max_row_piece(grid)
                jlo, jhi, rowcell = use_clip ?
                    G.row_piece_range(grid, CellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, piece, Val(true)) :
                    G.row_piece_range(grid, CellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, piece, Val(false))
                for j in jlo:jhi
                    j == i && continue
                    xᵢⱼ = G.pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                    r2 = dot(xᵢⱼ, xᵢⱼ)
                    if r2 <= H²
                        cnt += Int32(1)
                        dsum += Float64(sqrt(r2))
                    end
                end
            end
        end
        counts_out[i] = cnt
        sum_dist_out[i] = dsum
    end
    return nothing
end

function run_sparse_bench_case(build, ::Type{T}; R = 2, Rx = 4, sparse = true,
                               part = true, sph_clip = true, double_pos = false,
                               origin_shift = true, fuse = true, compact = true,
                               export_grid = false, sim_time = 0.008,
                               scheme = SymplecticTimeStepping(), workspace = nothing) where {T}
    return mktempdir() do save
        kw = build(T, save)
        meta = kw.SimMetaData
        meta.GPUCellSubdivision = R
        meta.GPUXCellSubdivision = Rx
        meta.GPUSparseGrid = sparse
        meta.GPUPartitionedCellList = part
        meta.GPUSphericalRowClip = sph_clip
        meta.GPUDoublePosition = double_pos
        meta.GPUOriginShift = origin_shift
        meta.GPUFusePredictor = fuse
        meta.GPUCompactBuffers = compact
        meta.ExportGridCells = export_grid
        meta.GPUUseGraph = true
        meta.GPUAsyncOutput = false
        meta.SimulationTime = sim_time
        meta.OutputTimes = sim_time
        host = AllocateDataStructures(kw.SimGeometry, meta)
        logger = SimulationLogger(save)
        res = try
            redirect_stdout(devnull) do
                RunSimulation(; merge(kw, (; SimTimeStepping = scheme))...,
                    SimParticles = host, SimLogger = logger)
            end
        finally
            close(logger.LoggerIo)
        end
        ord = sortperm(host.ID)
        cells = hasproperty(host, :Cells) ? copy(host.Cells[ord]) : nothing
        return (; pos = copy(host.Position[ord]), vel = copy(host.Velocity[ord]),
                  rho = copy(host.Density[ord]), cells, steps = meta.Iteration,
                  rebuilds = res.diagnostics.cell_list_rebuilds,
                  cfg = res.configuration.effective,
                  exec = res.configuration.execution,
                  save)
    end
end

function run_3d_mdbc_case(; boundary_mode = SimpleMDBC, moving = false,
                          R = 2, Rx = 4, sparse = true, sph_clip = true,
                          double_pos = false, sim_time = 0.006)
    return mktempdir() do save
        T = Float32
        dx = T(0.04)
        wall_pts = SVector{3, T}[]
        ghost_pts = SVector{3, T}[]
        normals = SVector{3, T}[]
        for i in 0:5, j in 0:5
            w = SVector{3, T}(i * dx, j * dx, zero(T))
            nrm = SVector{3, T}(zero(T), zero(T), dx)
            push!(wall_pts, w)
            push!(ghost_pts, w + nrm)
            push!(normals, nrm)
        end
        fluid_pts = [SVector{3, T}(i * dx, j * dx, k * dx) for i in 1:4 for j in 1:4 for k in 1:4]
        wall_geom = moving ?
            SPHGeometry{3, T}(Particles = particle_struct_array(wall_pts, T(1000);
                GhostPoints = ghost_pts, GhostNormals = normals),
                GroupMarker = 1, Type = Moving,
                Motion = MotionDetails{3, T}(Velocity = T(0.25), StartTime = zero(T), Duration = one(T),
                    Direction = SVector{3, T}(1, 0, 0))) :
            SPHGeometry{3, T}(Particles = particle_struct_array(wall_pts, T(1000);
                GhostPoints = ghost_pts, GhostNormals = normals),
                GroupMarker = 1, Type = Fixed)
        geom = [
            wall_geom,
            SPHGeometry{3, T}(fluid_pts; Density = 1002, GroupMarker = 2, Type = Fluid),
        ]
        consts = SimulationConstants{T}(dx = dx, c₀ = T(20), g = T(9.81), m₀ = T(1000) * dx^3)
        meta = SimulationMetaData{3, T, NoShifting, NoKernelOutput, boundary_mode}(
            SimulationName = "Sparse3DMDBC", SaveLocation = save,
            SimulationTime = sim_time, OutputTimes = sim_time,
            VisualizeInParaview = false, OpenLogFile = false,
            GPUCellSubdivision = R, GPUXCellSubdivision = Rx,
            GPUSparseGrid = sparse, GPUSphericalRowClip = sph_clip,
            GPUDoublePosition = double_pos, GPUOriginShift = !double_pos,
            GPUUseGraph = true, GPUAsyncOutput = false)
        host = AllocateDataStructures(geom, meta)
        logger = SimulationLogger(save)
        res = try
            redirect_stdout(devnull) do
                RunSimulation(SimGeometry = geom, SimMetaData = meta, SimConstants = consts,
                    SimKernel = SPHKernelInstance{3, T}(WendlandC2(); dx = dx),
                    SimLogger = logger, SimParticles = host,
                    SimViscosity = ArtificialViscosity(),
                    SimDensityDiffusion = LinearDensityDiffusion(),
                    SimTimeStepping = SymplecticTimeStepping())
            end
        finally
            close(logger.LoggerIo)
        end
        ord = sortperm(host.ID)
        return (; pos = copy(host.Position[ord]), vel = copy(host.Velocity[ord]),
                  rho = copy(host.Density[ord]), steps = meta.Iteration,
                  cfg = res.configuration.effective)
    end
end

function run_3d_floating_case(; R = 2, Rx = 4, sparse = true, sph_clip = true)
    return mktempdir() do save
        T = Float32
        dx = T(0.04)
        fluid_pts = [SVector{3, T}(i * dx, j * dx, k * dx) for i in 0:5 for j in 0:5 for k in 0:3]
        float_pts = [SVector{3, T}((2 + i) * dx, (2 + j) * dx, (4 + k) * dx) for i in 0:1 for j in 0:1 for k in 0:1]
        geom = [
            SPHGeometry{3, T}(fluid_pts; Density = 1000, GroupMarker = 1, Type = Fluid),
            SPHGeometry{3, T}(float_pts; Density = 1000, GroupMarker = 2, Type = Floating,
                Floating = FloatingDetails{T}(RelativeWeight = T(0.8))),
        ]
        consts = SimulationConstants{T}(dx = dx, c₀ = T(20), g = T(9.81), m₀ = T(1000) * dx^3)
        meta = SimulationMetaData{3, T}(
            SimulationName = "Sparse3DFloating", SaveLocation = save,
            SimulationTime = 0.006, OutputTimes = 0.006,
            VisualizeInParaview = false, OpenLogFile = false,
            GPUCellSubdivision = R, GPUXCellSubdivision = Rx,
            GPUSparseGrid = sparse, GPUSphericalRowClip = sph_clip,
            GPUUseGraph = true, GPUAsyncOutput = false)
        host = AllocateDataStructures(geom, meta)
        logger = SimulationLogger(save)
        res = try
            redirect_stdout(devnull) do
                RunSimulation(SimGeometry = geom, SimMetaData = meta, SimConstants = consts,
                    SimKernel = SPHKernelInstance{3, T}(WendlandC2(); dx = dx),
                    SimLogger = logger, SimParticles = host,
                    SimViscosity = ArtificialViscosity(),
                    SimDensityDiffusion = LinearDensityDiffusion(),
                    SimTimeStepping = SymplecticTimeStepping())
            end
        finally
            close(logger.LoggerIo)
        end
        ord = sortperm(host.ID)
        return (; pos = copy(host.Position[ord]), vel = copy(host.Velocity[ord]),
                  rho = copy(host.Density[ord]), steps = meta.Iteration,
                  cfg = res.configuration.effective)
    end
end

@testset "Sparse 2-Level Brick Grid" begin
    @testset "3D Morton encoding exactness across all 21 bit positions" begin
        for b in 0:20
            v = 1 << b
            @test G.morton3d_u64(v, 0, 0) == reference_morton3d(v, 0, 0)
            @test G.morton3d_u64(0, v, 0) == reference_morton3d(0, v, 0)
            @test G.morton3d_u64(0, 0, v) == reference_morton3d(0, 0, v)
            @test G.morton3d_u64(v, v, v) == reference_morton3d(v, v, v)
        end
        for (x, y, z) in ((0, 0, 0), (1, 2, 3), (17, 42, 99), (1023, 512, 777), (123456, 654321, 1048575), (2097151, 2097151, 2097151))
            @test G.morton3d_u64(x, y, z) == reference_morton3d(x, y, z)
        end
    end

    @testset "GPU 8-bit LSB Morton radix sort (stability, edge sizes, >1024 dims)" begin
        scan_ws = G.IntScanWorkspace(4096)
        for (n, max_dim) in ((0, 16), (1, 16), (17, 32), (255, 64), (256, 128), (257, 256), (1000, 512), (4097, 2048))
            keys_h = UInt64[G.morton3d_u64(mod(i * 37, max_dim), mod(i * 73 + 5, max_dim), mod(i * 19 + 11, max_dim)) for i in 1:n]
            # Inject duplicate keys to test stability explicitly.
            if n >= 10
                keys_h[3] = keys_h[1]
                keys_h[7] = keys_h[1]
                keys_h[n] = keys_h[2]
            end
            vals_h = Int32.(1:n)
            nb = max(1, cld(n, G.SORT_THREADS))
            ka = CuArray(keys_h); kb = similar(ka)
            va = CuArray(vals_h); vb = similar(va)
            rh = CuVector{Int32}(undef, 256 * nb)
            ro = CuVector{Int32}(undef, 256 * nb)
            k_out, v_out = G.morton_radix_sort!(ka, va, kb, vb, rh, ro, scan_ws, n, max_dim)
            kh = Array(k_out)
            vh = Array(v_out)
            perm = sortperm(keys_h; alg = MergeSort)
            @test kh == keys_h[perm]
            @test vh == vals_h[perm]
        end
    end

    @testset "Sparse brick exact neighbor equivalence (positive & negative coords, PosCell & plain, SphClip)" begin
        T = Float32
        H = T(0.1)
        H² = H * H
        H⁻¹ = inv(H)
        # Create two clusters separated in negative and positive coordinates.
        pts_h = SVector{3, T}[]
        for cx in (-1.25f0, 0.75f0)
            for ix in 0:5, iy in 0:5, iz in 0:5
                push!(pts_h, SVector{3, T}(cx + 0.03f0 * ix, -0.35f0 + 0.03f0 * iy, -0.22f0 + 0.03f0 * iz))
            end
        end
        n = length(pts_h)
        ids_h = Int32.(1:n)

        for (R, Rx) in ((1, 1), (1, 4), (2, 2), (2, 4)), use_pos_cell in (false, true), use_clip in (false, true)
            pos_d = CuArray(pts_h); pos_s = similar(pos_d)
            id_d = CuArray(ids_h); id_s = similar(id_d)
            cid_d = CuVector{Int32}(undef, n)
            cl_dense = CellListWorkspace{3, T}(n; reach = R, x_reach = Rx, partitioned = false, sparse = false)
            update_cell_list!(cl_dense, pos_d, H⁻¹, (pos_d, id_d, cl_dense.CellIDScratch), (pos_s, id_s, cid_d))
            pos_d, pos_s = pos_s, pos_d
            id_d, id_s = id_s, id_d

            pos_sp = CuArray(pts_h); pos_sp_s = similar(pos_sp)
            id_sp = CuArray(ids_h); id_sp_s = similar(id_sp)
            cid_sp = CuVector{Int32}(undef, n)
            cl_sparse = CellListWorkspace{3, T}(n; reach = R, x_reach = Rx, partitioned = false, sparse = true)
            update_cell_list!(cl_sparse, pos_sp, H⁻¹, (pos_sp, id_sp, cl_sparse.CellIDScratch), (pos_sp_s, id_sp_s, cid_sp))
            pos_sp, pos_sp_s = pos_sp_s, pos_sp
            id_sp, id_sp_s = id_sp_s, id_sp

            @test is_sparse(cl_sparse)
            @test active_brick_count(cl_sparse) > 0
            @test active_cell_count(cl_sparse) < Int(cl_dense.grid.ncells)

            # Verify active bricks are strictly ordered by 3D Morton code.
            sp = cl_sparse.sparse
            nb = Int(sp.meta.n_bricks)
            coords_h = Array(view(sp.coords, 1:nb))
            bo = sp.meta.brick_origin
            morton_seq = [G.morton3d_u64(c[1] - bo[1], c[2] - bo[2], c[3] - bo[3]) for c in coords_h]
            @test issorted(morton_seq; lt = <)

            # Verify host_cell_grid decodes identical global cell coordinates per particle ID.
            hg = G.host_cell_grid(cl_sparse)
            cid_d_h = Array(cid_d); id_d_h = Array(id_d)
            cid_sp_h = Array(cid_sp); id_sp_h = Array(id_sp)
            dense_cells = Dict(id_d_h[k] => G.global_coords(cl_dense.grid, cid_d_h[k]) for k in 1:n)
            sparse_cells = Dict(id_sp_h[k] => G.global_coords(hg, cid_sp_h[k]) for k in 1:n)
            @test dense_cells == sparse_cells
            @test unique_cells_host(cl_dense.grid, cid_d_h) == unique_cells_host(hg, cid_sp_h)

            # Compare exact neighbor counts & distance sums for every particle.
            pairs_d = if use_pos_cell
                pc = CuVector{G.PosCell{3, T}}(undef, n)
                launch_pos_cells!(pc, pos_d, cid_d, cl_dense.grid_dev, HostStep(zero(T), 0.0), SPHKernelInstance{3, T}(WendlandC2(); dx = T(0.03)))
                pc
            else
                pos_d
            end
            pairs_sp = if use_pos_cell
                pc = CuVector{G.PosCell{3, T}}(undef, n)
                launch_pos_cells!(pc, pos_sp, cid_sp, G.kernel_grid(cl_sparse), HostStep(zero(T), 0.0), SPHKernelInstance{3, T}(WendlandC2(); dx = T(0.03)))
                pc
            else
                pos_sp
            end
            cnt_d = CuVector{Int32}(undef, n); dsum_d = CuVector{Float64}(undef, n)
            cnt_sp = CuVector{Int32}(undef, n); dsum_sp = CuVector{Float64}(undef, n)
            @cuda threads=128 blocks=cld(n, 128) brick_neighbor_count_kernel!(
                cnt_d, dsum_d, pos_d, pairs_d, cl_dense.CellStart, cid_d, cl_dense.grid_dev,
                H, H², H⁻¹, cl_dense.cell_overflow, Val(use_clip), Int32(n))
            @cuda threads=128 blocks=cld(n, 128) brick_neighbor_count_kernel!(
                cnt_sp, dsum_sp, pos_sp, pairs_sp, cl_sparse.CellStart, cid_sp, G.kernel_grid(cl_sparse),
                H, H², H⁻¹, cl_sparse.cell_overflow, Val(use_clip), Int32(n))
            ord_d = sortperm(id_d_h)
            ord_sp = sortperm(id_sp_h)
            @test Array(cnt_d)[ord_d] == Array(cnt_sp)[ord_sp]
            @test maximum(abs.(Array(dsum_d)[ord_d] .- Array(dsum_sp)[ord_sp])) < 1e-5
        end
    end

    @testset "Splash-proof VRAM scaling when dense bounding box explodes" begin
        # Two small fluid clusters 10 m apart with H = 0.04 m at R=2, Rx=4:
        # Dense fine grid would require (10/0.01) * (2/0.02) * (2/0.02) = 10,000,000+ cells
        # (and with a 20 m rogue splash: > 80,000,000 cells, exceeding GPUMaxCells = 50M!).
        T = Float32
        H = T(0.04)
        H⁻¹ = inv(H)
        pts = vec(SVector{3, T}[
            SVector{3, T}(0.01f0 * ix, 0.01f0 * iy, 0.01f0 * iz)
            for ix in 0:5, iy in 0:5, iz in 0:5
        ])
        # Add one rogue splash particle at (12.0, 6.0, 6.0):
        # Dense fine box at R=2, Rx=4 is ~1210 x 305 x 305 = 112.5 MILLION fine cells (> 50M cap!).
        push!(pts, SVector{3, T}(12.0f0, 6.0f0, 6.0f0))
        n = length(pts)
        pos_dev = CuArray(pts)
        pos_s = similar(pos_dev)
        cid = CuVector{Int32}(undef, n)

        cl_dense = CellListWorkspace{3, T}(n; reach = 2, x_reach = 4, max_cells = 50_000_000, sparse = false)
        @test_throws ErrorException update_cell_list!(cl_dense, pos_dev, H⁻¹, (pos_dev, cl_dense.CellIDScratch), (pos_s, cid))

        cl_sparse = CellListWorkspace{3, T}(n; reach = 2, x_reach = 4, max_cells = 50_000_000, partitioned = true, sparse = true)
        types_dev = CuArray(fill(Fluid, n))
        types_s = similar(types_dev)
        update_cell_list!(cl_sparse, pos_dev, H⁻¹, (pos_dev, types_dev, cl_sparse.CellIDScratch), (pos_s, types_s, cid); particle_types = types_dev)
        @test active_brick_count(cl_sparse) <= 10
        @test active_cell_count(cl_sparse) <= 1 + 10 * 256
        grid_bytes = SPHExampleGPU.SimulationLoggerConfiguration.device_buffer_bytes(cl_sparse)
        # Level-1 directory (~152 * 77 * 77 * 8 bytes ~ 7 MiB) + tiny Level-2 (< 100 KiB) vs > 1.8 GiB dense!
        @test grid_bytes < 25 * 2^20
    end

    @testset "effective_configuration sparse_grid resolution" begin
        save = mktempdir()
        k2 = SPHKernelInstance{2, Float32}(WendlandC2(); dx = 0.02f0)
        k3 = SPHKernelInstance{3, Float32}(WendlandC2(); dx = 0.02f0)
        m2 = SimulationMetaData{2, Float32}(SimulationName = "S2D", SaveLocation = save, GPUSparseGrid = true)
        c2 = effective_configuration(m2, k2, LinearDensityDiffusion(), ArtificialViscosity(); particle_count = 100)
        @test c2.requested.sparse_grid == true
        @test c2.effective.sparse_grid == false

        m3 = SimulationMetaData{3, Float32}(SimulationName = "S3D", SaveLocation = save, GPUSparseGrid = true,
            GPUCellSubdivision = 2, GPUXCellSubdivision = 4)
        c3 = effective_configuration(m3, k3, LinearDensityDiffusion(), ArtificialViscosity(); particle_count = 1000)
        @test c3.requested.sparse_grid == true
        @test c3.effective.sparse_grid == true
        @test c3.effective.spherical_row_clip == true

        m3p = SimulationMetaData{3, Float32}(SimulationName = "S3DP", SaveLocation = save, GPUSparseGrid = true,
            Periodicity = PeriodicBoundary{3}(1; min = 0.0, max = 1.0))
        c3p = effective_configuration(m3p, k3, LinearDensityDiffusion(), ArtificialViscosity(); particle_count = 1000)
        @test c3p.effective.sparse_grid == false
    end

    @testset "Full 3D DamBreak DBC simulation: Sparse vs Dense parity (OriginShift, DoublePos, Partitioned/Unpartitioned, Cells download)" begin
        case = find_bench_case("DamBreak3D_dp0.02")
        # 1) Default OriginShift Float32, R=2, Rx=4, SphClip=true, Partitioned=true, FusePredictor=true
        ref = run_sparse_bench_case(case.build, Float32; R = 2, Rx = 4, sparse = false, sim_time = 0.008)
        sp  = run_sparse_bench_case(case.build, Float32; R = 2, Rx = 4, sparse = true, sim_time = 0.008)
        @test sp.cfg.sparse_grid == true
        @test sp.cfg.spherical_row_clip == true
        @test sp.exec.graph_batches > 0
        @test sp.exec.graph_capture_failures == 0
        @test sp.steps == ref.steps
        @test maximum(norm.(sp.pos .- ref.pos)) < 1e-5
        @test maximum(norm.(sp.vel .- ref.vel)) < 2e-3
        @test maximum(abs.(sp.rho .- ref.rho)) < 1e-2

        # 2) GPUDoublePosition=true (PosCell pair_vector path) + compact=false (verifies :Cells host decoding!)
        ref_dp = run_sparse_bench_case(case.build, Float32; R = 2, Rx = 4, sparse = false,
            double_pos = true, origin_shift = false, compact = false, sim_time = 0.006)
        sp_dp = run_sparse_bench_case(case.build, Float32; R = 2, Rx = 4, sparse = true,
            double_pos = true, origin_shift = false, compact = false, sim_time = 0.006)
        @test sp_dp.cfg.sparse_grid == true
        @test sp_dp.steps == ref_dp.steps
        @test sp_dp.cells == ref_dp.cells
        @test maximum(norm.(sp_dp.pos .- ref_dp.pos)) < 1e-5
        @test maximum(abs.(sp_dp.rho .- ref_dp.rho)) < 1e-2

        # 3) Unpartitioned path (interaction_kernel! with LoadedBrickGrid)
        ref_up = run_sparse_bench_case(case.build, Float32; R = 2, Rx = 4, sparse = false, part = false, sim_time = 0.006)
        sp_up  = run_sparse_bench_case(case.build, Float32; R = 2, Rx = 4, sparse = true, part = false, sim_time = 0.006)
        @test sp_up.cfg.sparse_grid == true
        @test sp_up.cfg.partitioned_cell_list == false
        @test maximum(norm.(sp_up.pos .- ref_up.pos)) < 1e-5
        @test maximum(abs.(sp_up.rho .- ref_up.rho)) < 1e-2
    end

    @testset "3D SimpleMDBC (stationary GhostQueryCache), UpdatedMDBC (moving), and Floating parity" begin
        # Stationary SimpleMDBC exercises GhostQueryCache + mdbc_rows_cached on LoadedBrickGrid
        ref_sm = run_3d_mdbc_case(; boundary_mode = SimpleMDBC, moving = false, sparse = false)
        sp_sm  = run_3d_mdbc_case(; boundary_mode = SimpleMDBC, moving = false, sparse = true)
        @test sp_sm.cfg.sparse_grid == true
        @test sp_sm.steps == ref_sm.steps
        @test maximum(norm.(sp_sm.pos .- ref_sm.pos)) < 1e-5
        @test maximum(abs.(sp_sm.rho .- ref_sm.rho)) < 5e-3

        # Moving UpdatedMDBC exercises mdbc_neighborhood + mdbc_rows on LoadedBrickGrid
        ref_um = run_3d_mdbc_case(; boundary_mode = UpdatedMDBC, moving = true, sparse = false)
        sp_um  = run_3d_mdbc_case(; boundary_mode = UpdatedMDBC, moving = true, sparse = true)
        @test sp_um.cfg.sparse_grid == true
        @test sp_um.steps == ref_um.steps
        @test maximum(norm.(sp_um.pos .- ref_um.pos)) < 1e-5
        @test maximum(abs.(sp_um.rho .- ref_um.rho)) < 5e-3

        # 3D Floating body with Sparse Brick Grid + SphClip
        ref_fl = run_3d_floating_case(; sparse = false)
        sp_fl  = run_3d_floating_case(; sparse = true)
        @test sp_fl.cfg.sparse_grid == true
        @test sp_fl.steps == ref_fl.steps
        @test maximum(norm.(sp_fl.pos .- ref_fl.pos)) < 1e-5
        @test maximum(abs.(sp_fl.rho .- ref_fl.rho)) < 5e-3
    end

    @testset "3D ExportGridCells and GPUFixedGrid compatibility" begin
        case = find_bench_case("DamBreak3D_dp0.02")
        r_export = run_sparse_bench_case(case.build, Float32; R = 2, Rx = 4, sparse = true, export_grid = true, sim_time = 0.004)
        @test r_export.cfg.sparse_grid == true

        # Fixed grid with freezing under sparse brick grid (initial downward velocity crosses locked -z face)
        mktempdir() do save
            T = Float32
            dx = T(0.04)
            fluid_pts = [SVector{3, T}(i * dx, j * dx, k * dx) for i in 0:3 for j in 0:3 for k in 0:3]
            geom = [SPHGeometry{3, T}(fluid_pts; Density = 1000, GroupMarker = 1, Type = Fluid)]
            consts = SimulationConstants{T}(dx = dx, c₀ = T(20), g = T(9.81), m₀ = T(1000) * dx^3)
            meta = SimulationMetaData{3, T}(
                SimulationName = "SparseFixedGrid", SaveLocation = save,
                SimulationTime = 0.03, OutputTimes = 0.03,
                VisualizeInParaview = false, OpenLogFile = false,
                GPUCellSubdivision = 2, GPUXCellSubdivision = 4,
                GPUSparseGrid = true, GPUFixedGrid = true,
                GPUUseGraph = true, GPUAsyncOutput = false)
            host = AllocateDataStructures(geom, meta)
            host.Velocity .= Ref(SVector{3, T}(0, 0, -5))
            logger = SimulationLogger(save)
            res = try
                redirect_stdout(devnull) do
                    RunSimulation(SimGeometry = geom, SimMetaData = meta, SimConstants = consts,
                        SimKernel = SPHKernelInstance{3, T}(WendlandC2(); dx = dx),
                        SimLogger = logger, SimParticles = host,
                        SimViscosity = ArtificialViscosity(),
                        SimDensityDiffusion = LinearDensityDiffusion(),
                        SimTimeStepping = SymplecticTimeStepping())
                end
            finally
                close(logger.LoggerIo)
            end
            @test res.configuration.effective.sparse_grid == true
            @test any(==(Frozen), host.Type)
        end
    end

    @testset "sparse rebuild kernels compile without traps, calls, signed divisions, or local spills" begin
        CG = SPHExampleGPU.GPUCellGrid
        for (x, y, z) in ((0, 0, 0), (1, 2, 3), (31, 63, 127), (1023, 511, 2047))
            @test CG.morton3d_u64(UInt32(x), UInt32(y), UInt32(z)) == CG.morton3d_u64(Int32(x), Int32(y), Int32(z))
        end
        n = 256
        keys_out = CUDA.zeros(UInt64, n)
        vals_out = CUDA.zeros(Int32, n)
        dir = CUDA.zeros(Int32, n)
        dir_ranks = CUDA.zeros(Int32, n)
        coords = CuVector{NTuple{3, Int32}}(undef, n)
        bh = CUDA.zeros(Int32, 256)
        bdims = (Int32(8), Int32(8), Int32(8))
        borig = (Int32(0), Int32(0), Int32(0))
        for k in (
            @cuda(launch=false, CG.compact_active_bricks_kernel!(keys_out, vals_out, dir, dir_ranks, bdims, Int32(n), (Int32(0), Int32(0), Int32(0)), nothing)),
            @cuda(launch=false, CG.assign_bricks_kernel!(dir, coords, vals_out, borig, bdims, Int32(64))),
            @cuda(launch=false, CG.radix_hist_kernel!(bh, keys_out, Int32(0), Int32(n), Int32(1))),
        )
            ptx = sprint(io -> CUDA.code_ptx(io, k.f, typeof(k).parameters[2]; kernel = true))
            @test CUDA.memory(k).local == 0
            @test !occursin("trap;", ptx)
            @test !occursin("div.s32", ptx)
            @test !occursin("rem.s32", ptx)
            @test !occursin(r"\bcall\b", ptx)
        end
    end
end

end
