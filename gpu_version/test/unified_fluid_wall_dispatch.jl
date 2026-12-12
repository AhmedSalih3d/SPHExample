using Test
using SPHExampleGPU
using CUDA
using StaticArrays
using StructArrays
using LinearAlgebra

@testset "Unified Fluid/Wall single-kernel dispatch (Option 4)" begin
    if !CUDA.functional()
        @info "Skipping CUDA unified Fluid/Wall dispatch tests (no functional GPU)."
        return
    end

    function make_tank_2d(; dx::Float32 = 0.04f0, with_ghosts::Bool = false)
        c = SimulationConstants{Float32}(; dx = dx, c₀ = 25.0f0, ρ₀ = 1000.0f0, δᵩ = 0.1f0, CFL = 0.5f0)
        wall_pos = SVector{2, Float32}[]
        ghost_pts = SVector{2, Float32}[]
        ghost_nrm = SVector{2, Float32}[]
        fluid_pos = SVector{2, Float32}[]
        # 2-layer bottom and side walls around a water column
        nx = 12
        ny = 10
        for ix in -1:(nx + 1), iy in -1:(ny - 1)
            x = SVector{2, Float32}(ix * dx, iy * dx)
            is_wall_pt = (iy < 0) || (ix < 0) || (ix >= nx)
            if is_wall_pt
                push!(wall_pos, x)
                if with_ghosts
                    # Simple inward mirror normal toward the interior
                    gx = ix < 0 ? Float32((-1 - 2 * ix) * dx) : (ix >= nx ? Float32((2 * (nx - 1) - 2 * ix + 1) * dx) : 0.0f0)
                    gy = iy < 0 ? Float32((-1 - 2 * iy) * dx) : 0.0f0
                    nvec = SVector{2, Float32}(gx, gy)
                    push!(ghost_nrm, nvec)
                    push!(ghost_pts, x + nvec)
                end
            elseif iy < 7
                push!(fluid_pos, x)
            end
        end
        fixed_geom = with_ghosts ?
            SPHGeometry{2, Float32}(;
                Particles = StructArray(;
                    Position = wall_pos,
                    Density = fill(c.ρ₀, length(wall_pos)),
                    GhostPoints = ghost_pts,
                    GhostNormals = ghost_nrm,
                ),
                GroupMarker = 1, Type = Fixed) :
            SPHGeometry{2, Float32}(wall_pos; Density = c.ρ₀, GroupMarker = 1, Type = Fixed)
        fluid_geom = SPHGeometry{2, Float32}(fluid_pos; Density = c.ρ₀, GroupMarker = 2, Type = Fluid)
        kern = SPHKernelInstance{2, Float32}(WendlandC2(); dx = dx)
        return (; c, geom = [fixed_geom, fluid_geom], kern, n_fluid = length(fluid_pos), n_wall = length(wall_pos))
    end

    @testset "WallRowMask matches WallCellStart row occupancy and skips interior fluid" begin
        cs = make_tank_2d(; dx = 0.04f0)
        meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "mask_test", SaveLocation = mktempdir(), SimulationTime = 0.001,
            OutputTimes = 1.0, VisualizeInParaview = false, OpenLogFile = false,
            GPUBoundaryForces = false, GPUXCellSubdivision = 2)
        p = AllocateDataStructures(cs.geom, meta)
        gpu = SPHExampleGPU.SPHCellList.upload_particles(p, meta)
        cl = SPHExampleGPU.GPUCellGrid.CellListWorkspace{2, Float32}(length(p); reach = 1, x_reach = 2, partitioned = true)
        SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cl, cs.kern.H⁻¹; constants = cs.c, kernel = cs.kern)

        @test !isempty(cl.WallRowMask)
        grid = cl.grid
        ncells = Int(grid.ncells)
        n1, n2 = Int(grid.dims[1]), Int(grid.dims[2])
        R, Rx = 1, 2
        wstart = Array(view(cl.WallCellStart, 1:(ncells + 1)))
        wmask = Array(view(cl.WallRowMask, 1:ncells))
        wfz = wstart[2]
        for c in 1:ncells
            cx = (c - 1) % n1
            cy = (c - 1) ÷ n1
            if cx < Rx || cx >= n1 - Rx || cy < R || cy >= n2 - R
                @test wmask[c] == 0x00
            else
                expected = UInt8(0)
                for (k, dy) in enumerate(-R:R)
                    row0 = c + dy * n1 - Rx
                    wlo = row0 == 1 ? wfz : wstart[row0]
                    whi = wstart[row0 + 2 * Rx + 1]
                    if whi > wlo
                        expected |= UInt8(1) << (k - 1)
                    end
                end
                @test wmask[c] == expected
            end
        end
        # Interior fluid cells must skip wall scans completely
        fluid_cids = Array(gpu.CellID)[1:cl.n_fluid]
        @test any(c -> wmask[c] == 0x00, fluid_cids)
        @test any(c -> wmask[c] != 0x00, fluid_cids)
    end

    function run_case(cs; bmode = NoMDBC, bf::Bool = false, partitioned::Bool = true,
                      fuse_corrector::Bool = true, fuse_predictor::Bool = true,
                      radial::Bool = true, single_neighbor::Bool = false,
                      sim_time::Float64 = 0.02, workspace = nothing)
        dir = mktempdir()
        logger = SimulationLogger(dir)
        try
            meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, bmode, NoLog}(
                SimulationName = "unified_test",
                SaveLocation = dir,
                SimulationTime = sim_time,
                OutputTimes = 1.0,
                VisualizeInParaview = false,
                OpenLogFile = false,
                GPUDoublePosition = false,
                GPULegacyTimestep = false,
                GPURadialInteractions = radial,
                GPUFusePredictor = fuse_predictor,
                GPUFuseCorrector = fuse_corrector,
                GPUBoundaryForces = bf,
                GPUPartitionedCellList = partitioned,
                GPUXCellSubdivision = 4,
            )
            p = AllocateDataStructures(cs.geom, meta)
            ts = single_neighbor ? SingleNeighborTimeStepping() : SymplecticTimeStepping()
            res = redirect_stdout(devnull) do
                RunSimulation(
                    SimGeometry = cs.geom, SimMetaData = meta, SimConstants = cs.c,
                    SimKernel = cs.kern, SimLogger = logger, SimParticles = p,
                    SimViscosity = ArtificialViscosity(), SimDensityDiffusion = LinearDensityDiffusion(),
                    SimTimeStepping = ts,
                )
            end
            return p, res
        finally
            close(logger.LoggerIo)
            rm(dir; recursive = true, force = true)
        end
    end

    function max_diffs(p_ref, p_test)
        idx = Dict(p_ref.ID[i] => i for i in eachindex(p_ref.ID))
        dx_f = 0.0f0; dv_f = 0.0f0; dr_f = 0.0f0; dr_w = 0.0f0
        for i in eachindex(p_test.ID)
            j = idx[p_test.ID[i]]
            if p_test.Type[i] == Fluid
                dx_f = max(dx_f, norm(p_test.Position[i] - p_ref.Position[j]))
                dv_f = max(dv_f, norm(p_test.Velocity[i] - p_ref.Velocity[j]))
                dr_f = max(dr_f, abs(p_test.Density[i] - p_ref.Density[j]))
            else
                dr_w = max(dr_w, abs(p_test.Density[i] - p_ref.Density[j]))
            end
        end
        return (; dx_f, dv_f, dr_f, dr_w)
    end

    @testset "Unified bf=false parity against unpartitioned bf=false and GPUBoundaryForces=true preservation" begin
        cs = make_tank_2d(; dx = 0.04f0)

        # Compare unified partitioned bf=false against unpartitioned bf=false across modes
        for (single_neighbor, fuse_corrector, radial) in (
            (false, true,  true),
            (false, false, true),
            (false, true,  false),
            (true,  true,  true),
            (true,  false, true),
        )
            p_unpart, r_unpart = run_case(cs; bf = false, partitioned = false, fuse_corrector, radial, single_neighbor)
            p_unif,   r_unif   = run_case(cs; bf = false, partitioned = true,  fuse_corrector, radial, single_neighbor)
            @test !r_unpart.configuration.effective.partitioned_cell_list
            @test r_unif.configuration.effective.partitioned_cell_list
            @test r_unif.performance.steps == r_unpart.performance.steps
            d = max_diffs(p_unpart, p_unif)
            @test d.dx_f < 1f-5
            @test d.dv_f < 1f-4
            @test d.dr_f < 2f-3
            @test d.dr_w < 2f-3
            # Stationary walls under bf=false have zero acceleration
            wall_acc_max = maximum(norm(p_unif.Acceleration[i]) for i in eachindex(p_unif.ID) if p_unif.Type[i] == Fixed)
            @test wall_acc_max == 0.0f0
        end

        # Verify GPUBoundaryForces = true still functions with non-zero wall accelerations
        p_bf_true, r_bf_true = run_case(cs; bf = true, partitioned = true, fuse_corrector = true, radial = true)
        @test r_bf_true.configuration.effective.boundary_forces
        wall_acc_bf_true = maximum(norm(p_bf_true.Acceleration[i]) for i in eachindex(p_bf_true.ID) if p_bf_true.Type[i] == Fixed)
        @test wall_acc_bf_true > 0.0f0

        # Fluid state under bf=false matches bf=true closely
        p_bf_false, r_bf_false = run_case(cs; bf = false, partitioned = true, fuse_corrector = true, radial = true)
        @test !r_bf_false.configuration.effective.boundary_forces
        d_bf = max_diffs(p_bf_true, p_bf_false)
        @test d_bf.dx_f < 1f-4
        @test d_bf.dv_f < 2f-3
        @test d_bf.dr_f < 5f-2
    end

    @testset "SimpleMDBC with unified dispatch" begin
        cs_mdbc = make_tank_2d(; dx = 0.04f0, with_ghosts = true)
        p_ref, r_ref = run_case(cs_mdbc; bmode = SimpleMDBC, bf = false, partitioned = false, fuse_corrector = true)
        p_uni, r_uni = run_case(cs_mdbc; bmode = SimpleMDBC, bf = false, partitioned = true,  fuse_corrector = true)
        @test r_uni.configuration.effective.partitioned_cell_list
        @test r_uni.performance.steps == r_ref.performance.steps
        d = max_diffs(p_ref, p_uni)
        @test d.dx_f < 1f-5
        @test d.dv_f < 1f-4
        @test d.dr_f < 2f-3

        # Also check SimpleMDBC with GPUBoundaryForces = true still works properly
        p_mdbc_bf, r_mdbc_bf = run_case(cs_mdbc; bmode = SimpleMDBC, bf = true, partitioned = true, fuse_corrector = true)
        @test r_mdbc_bf.configuration.effective.boundary_forces
        @test maximum(norm(p_mdbc_bf.Acceleration[i]) for i in eachindex(p_mdbc_bf.ID) if p_mdbc_bf.Type[i] == Fixed) > 0.0f0
    end

    @testset "3D WallRowMask (R=1 UInt16, R=2 UInt32), PTX cleanliness, and 3D parity" begin
        dx = 0.04f0
        c3 = SimulationConstants{Float32}(3; dx = dx, c₀ = 25.0f0, ρ₀ = 1000.0f0, δᵩ = 0.1f0, CFL = 0.2f0)
        kern3 = SPHKernelInstance{3, Float32}(WendlandC2(); dx = dx)
        wall_pos = SVector{3, Float32}[]
        ghost_pts = SVector{3, Float32}[]
        ghost_nrm = SVector{3, Float32}[]
        fluid_pos = SVector{3, Float32}[]
        origin3 = SVector{3, Float32}(0.2f0, 0.2f0, 0.2f0)
        nx, ny, nz = 10, 10, 8
        for ix in -1:nx, iy in -1:ny, iz in -1:(nz - 1)
            x = origin3 + SVector{3, Float32}(ix * dx, iy * dx, iz * dx)
            is_w = (iz < 0) || (ix < 0) || (ix >= nx) || (iy < 0) || (iy >= ny)
            if is_w
                push!(wall_pos, x)
                gx = ix < 0 ? Float32((-1 - 2 * ix) * dx) : (ix >= nx ? Float32((2 * (nx - 1) - 2 * ix + 1) * dx) : 0.0f0)
                gy = iy < 0 ? Float32((-1 - 2 * iy) * dx) : (iy >= ny ? Float32((2 * (ny - 1) - 2 * iy + 1) * dx) : 0.0f0)
                gz = iz < 0 ? Float32((-1 - 2 * iz) * dx) : 0.0f0
                nvec = SVector{3, Float32}(gx, gy, gz)
                push!(ghost_nrm, nvec)
                push!(ghost_pts, x + nvec)
            elseif iz < 6
                push!(fluid_pos, x)
            end
        end
        geom3_dbc = [
            SPHGeometry{3, Float32}(wall_pos; Density = c3.ρ₀, GroupMarker = 1, Type = Fixed),
            SPHGeometry{3, Float32}(fluid_pos; Density = c3.ρ₀, GroupMarker = 2, Type = Fluid),
        ]
        geom3_mdbc = [
            SPHGeometry{3, Float32}(;
                Particles = StructArray(;
                    Position = wall_pos,
                    Density = fill(c3.ρ₀, length(wall_pos)),
                    GhostPoints = ghost_pts,
                    GhostNormals = ghost_nrm,
                ),
                GroupMarker = 1, Type = Fixed),
            SPHGeometry{3, Float32}(fluid_pos; Density = c3.ρ₀, GroupMarker = 2, Type = Fluid),
        ]

        # Exact 3D WallRowMask bit verification for R=1 (UInt16, 9 rows) and R=2 (UInt32, 25 rows).
        # Use a wide/tall box (`> 3H` across) so interior fluid cells are strictly > H from all walls even at R=1.
        mask_wall_pos = SVector{3, Float32}[]
        mask_fluid_pos = SVector{3, Float32}[]
        for ix in -1:16, iy in -1:16, iz in -1:12
            x = origin3 + SVector{3, Float32}(ix * dx, iy * dx, iz * dx)
            if (iz < 0) || (ix < 0) || (ix >= 16) || (iy < 0) || (iy >= 16)
                push!(mask_wall_pos, x)
            elseif iz < 12
                push!(mask_fluid_pos, x)
            end
        end
        geom3_mask = [
            SPHGeometry{3, Float32}(mask_wall_pos; Density = c3.ρ₀, GroupMarker = 1, Type = Fixed),
            SPHGeometry{3, Float32}(mask_fluid_pos; Density = c3.ρ₀, GroupMarker = 2, Type = Fluid),
        ]
        for (R, Rx, ExpectedM) in ((1, 4, UInt16), (2, 4, UInt32), (3, 4, UInt64))
            meta = SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "mask3d", SaveLocation = mktempdir(), SimulationTime = 0.001,
                OutputTimes = 1.0, VisualizeInParaview = false, OpenLogFile = false,
                GPUCellSubdivision = R, GPUXCellSubdivision = Rx)
            p = AllocateDataStructures(geom3_mask, meta)
            gpu = SPHExampleGPU.SPHCellList.upload_particles(p, meta)
            cl = SPHExampleGPU.GPUCellGrid.CellListWorkspace{3, Float32}(length(p); reach = R, x_reach = Rx, partitioned = true)
            SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cl, kern3.H⁻¹; constants = c3, kernel = kern3)

            @test eltype(cl.WallRowMask) === ExpectedM
            @test !isempty(cl.WallRowMask)
            grid = cl.grid
            # Verify wall_mask_row matches cell_rows bit-for-bit in exact order
            expected_rows = collect(SPHExampleGPU.GPUCellGrid.cell_rows(grid))
            @test length(expected_rows) == (2 * R + 1)^2
            for bit in 0:(length(expected_rows) - 1)
                @test SPHExampleGPU.GPUCellGrid.wall_mask_row(grid, Int32(bit)) == expected_rows[bit + 1]
            end

            ncells = Int(grid.ncells)
            n1, n2, n3 = Int(grid.dims[1]), Int(grid.dims[2]), Int(grid.dims[3])
            n12 = n1 * n2
            wstart = Array(view(cl.WallCellStart, 1:(ncells + 1)))
            wmask = Array(view(cl.WallRowMask, 1:ncells))
            wfz = wstart[2]
            mismatches = 0
            for c in 1:ncells
                c0 = c - 1
                cx = c0 % n1
                t = c0 ÷ n1
                cy = t % n2
                cz = t ÷ n2
                expected = zero(ExpectedM)
                if !(cx < Rx || cx >= n1 - Rx || cy < R || cy >= n2 - R || cz < R || cz >= n3 - R)
                    bit = one(ExpectedM)
                    for dz in -R:R, dy in -R:R
                        row0 = c + dy * n1 + dz * n12 - Rx
                        wlo = row0 == 1 ? wfz : wstart[row0]
                        whi = wstart[row0 + 2 * Rx + 1]
                        if whi > wlo
                            expected |= bit
                        end
                        bit <<= 1
                    end
                end
                mismatches += (wmask[c] != expected)
            end
            @test mismatches == 0
            fluid_cids = Array(gpu.CellID)[1:cl.n_fluid]
            @test any(c -> wmask[c] == zero(ExpectedM), fluid_cids)
            @test any(c -> wmask[c] != zero(ExpectedM), fluid_cids)

            # PTX cleanliness of partitioned_fluid_interaction_kernel! with 3D WallRowMask
            CG = SPHExampleGPU.GPUCellGrid
            GK = SPHExampleGPU.GPUKernels
            SS = SPHExampleGPU.GPUStepState
            n = length(gpu)
            drho = CUDA.zeros(Float32, n)
            acc = CUDA.zeros(SVector{3, Float32}, n)
            kval = CUDA.zeros(Float32, 0)
            kgrad = CUDA.zeros(SVector{3, Float32}, 0)
            gC = CUDA.zeros(SVector{3, Float32}, 0)
            gr = CUDA.zeros(Float32, 0)
            sim_p = (Position = gpu.Position, Density = gpu.Density, Velocity = gpu.Velocity, Type = gpu.Type)
            step = SS.StepState{Float32}()
            k_pf = @cuda launch=false always_inline=true fastmath=true GK.partitioned_fluid_interaction_kernel!(
                drho, acc, kval, kgrad, gC, gr, gpu.Position, gpu.Position, gpu.Density, gpu.Velocity, gpu.Type, sim_p,
                cl.CellStart, CG.wall_cell_start(cl), cl.n_fluid_dev, gpu.CellID, CG.kernel_grid(cl), step,
                LinearDensityDiffusion(), ArtificialViscosity(), kern3, c3,
                Val(false), Val(false), Val(1), nothing, nothing, nothing,
                Val(true), Val(false), Val(false), Val(false), nothing, inv(c3.ρ₀), nothing, Val(true),
                nothing, nothing, Val(false), gpu.VelRho, cl.cell_overflow, Val(R >= 2), Val(false),
                nothing, nothing, nothing, nothing, 1.0f0, nothing, CG.wall_row_mask(cl))
            ptx = sprint(io -> CUDA.code_ptx(io, k_pf.f, typeof(k_pf).parameters[2]; kernel = true, always_inline = true, fastmath = true))
            @test CUDA.memory(k_pf).local == 0
            @test !occursin("trap;", ptx)
            @test !occursin("div.s32", ptx)
            @test !occursin(r"\bcall\b", ptx)
        end

        # Sparse 2-level brick grid per-cell WallRowMask (3D R=2, UInt32)
        let meta_sp = SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "mask3d_sparse", SaveLocation = mktempdir(), SimulationTime = 0.001,
                OutputTimes = 1.0, VisualizeInParaview = false, OpenLogFile = false,
                GPUCellSubdivision = 2, GPUXCellSubdivision = 4, GPUSparseGrid = true)
            p_sp = AllocateDataStructures(geom3_mask, meta_sp)
            gpu_sp = SPHExampleGPU.SPHCellList.upload_particles(p_sp, meta_sp)
            cl_sp = SPHExampleGPU.GPUCellGrid.CellListWorkspace{3, Float32}(length(p_sp); reach = 2, x_reach = 4, partitioned = true, sparse = true)
            SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu_sp, cl_sp, kern3.H⁻¹; constants = c3, kernel = kern3)
            @test eltype(cl_sp.WallRowMask) === UInt32
            @test !isempty(cl_sp.WallRowMask)
            nslots = Int(cl_sp.sparse.meta.ncells)
            wmask_sp = Array(view(cl_sp.WallRowMask, 1:nslots))
            fluid_cids_sp = Array(gpu_sp.CellID)[1:cl_sp.n_fluid]
            @test any(c -> wmask_sp[c] == UInt32(0), fluid_cids_sp)
            @test any(c -> wmask_sp[c] != UInt32(0), fluid_cids_sp)
        end

        # 3D end-to-end parity across NoMDBC, SimpleMDBC, UpdatedMDBC, bf=false/true, R=1/2
        function run_3d_case(geom; bmode, bf::Bool, partitioned::Bool, R::Int = 1, Rx::Int = 4, fc::Bool = true)
            dir = mktempdir()
            logger = SimulationLogger(dir)
            try
                meta = SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, bmode, NoLog}(
                    SimulationName = "mask3d_e2e", SaveLocation = dir,
                    SimulationTime = 0.008, OutputTimes = 1.0,
                    VisualizeInParaview = false, OpenLogFile = false,
                    GPUDoublePosition = false, GPUOriginShift = true,
                    GPURadialInteractions = true, GPUFusePredictor = true, GPUFuseCorrector = fc,
                    GPUBoundaryForces = bf, GPUPartitionedCellList = partitioned,
                    GPUCellSubdivision = R, GPUXCellSubdivision = Rx,
                    GPUSphericalRowClip = (R >= 2),
                )
                p = AllocateDataStructures(geom, meta)
                res = redirect_stdout(devnull) do
                    RunSimulation(
                        SimGeometry = geom, SimMetaData = meta, SimConstants = c3,
                        SimKernel = kern3, SimLogger = logger, SimParticles = p,
                        SimViscosity = ArtificialViscosity(), SimDensityDiffusion = LinearDensityDiffusion(),
                        SimTimeStepping = SymplecticTimeStepping(),
                    )
                end
                return p, res
            finally
                close(logger.LoggerIo)
                rm(dir; recursive = true, force = true)
            end
        end

        for (geom, bmode, bf, R) in (
            (geom3_dbc,  NoMDBC,      false, 1),
            (geom3_dbc,  NoMDBC,      true,  1),
            (geom3_dbc,  NoMDBC,      false, 2),
            (geom3_mdbc, SimpleMDBC,  false, 1),
            (geom3_mdbc, SimpleMDBC,  true,  2),
            (geom3_mdbc, UpdatedMDBC, false, 1),
            (geom3_mdbc, UpdatedMDBC, true,  2),
        )
            p_ref, r_ref = run_3d_case(geom; bmode, bf, partitioned = false, R)
            p_prt, r_prt = run_3d_case(geom; bmode, bf, partitioned = true,  R)
            @test !r_ref.configuration.effective.partitioned_cell_list
            @test r_prt.configuration.effective.partitioned_cell_list
            @test r_prt.performance.steps == r_ref.performance.steps
            d = max_diffs(p_ref, p_prt)
            @test d.dx_f < 2f-5
            @test d.dv_f < 5f-4
            @test d.dr_f < 5f-3
            @test d.dr_w < 5f-3
        end
    end

    @testset "FastU32Div exact unsigned cell-coordinate division" begin
        CG = SPHExampleGPU.GPUCellGrid
        divisors = UInt32[1, 2, 3, 4, 5, 7, 13, 123, 255, 256, 257, 1024, 65535, 65536, 1_000_003, typemax(Int32) % UInt32]
        dividends = UInt32[0, 1, 2, 3, 7, 122, 123, 124, 1598, 1599, 65535, 65536, 1_000_000, 50_000_000, (typemax(Int32) - 1) % UInt32, typemax(Int32) % UInt32]
        for d in divisors
            fd = CG.fast_u32_div(d)
            for n in dividends
                @test CG.fast_udiv(n, fd) == Base.udiv_int(n, d)
            end
        end
        g2 = CG.CellGrid{2, 1, 4}((Int32(-5), Int32(-2)), (Int32(123), Int32(13)), Int32(123 * 13))
        for c in Int32[1, 2, 123, 124, 700, 1599]
            lx, ly = CG.local_coords(g2, c)
            @test CG.linear_local(g2, (lx, ly)) == c
        end
        g3 = CG.CellGrid{3, 2, 4}((Int32(-3), Int32(-1), Int32(4)), (Int32(37), Int32(19), Int32(11)), Int32(37 * 19 * 11))
        for c in Int32[1, 37, 38, 37 * 19, 37 * 19 + 1, 37 * 19 * 11]
            lx, ly, lz = CG.local_coords(g3, c)
            @test CG.linear_local(g3, (lx, ly, lz)) == c
            @test CG.cell_local_z(g3, c) == lz
        end
    end
end
