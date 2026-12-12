using Test
using SPHExampleGPU
using CUDA
using StaticArrays
using StructArrays
using LinearAlgebra

@testset "2D 128-bit packed VelRhoP (Option 3)" begin
    if !CUDA.functional()
        @info "Skipping CUDA VelRhoP2D tests (no functional GPU)."
        return
    end

    @testset "VelRhoP layout, views, and effective_configuration gating" begin
        @test sizeof(SPHExampleGPU.GPUCellGrid.VelRhoP{2, Float32}) == 16
        @test SPHExampleGPU.GPUCellGrid.VelRhoP{2, Float32} <: SPHExampleGPU.GPUCellGrid.AbstractVelRho{2, Float32}

        # Effective configuration: enabled for nonperiodic 2D Float32 NoMDBC / SimpleMDBC, disabled otherwise
        k2 = SPHKernelInstance{2, Float32}(WendlandC2(); dx = 0.02f0)
        k3 = SPHKernelInstance{3, Float32}(WendlandC2(); dx = 0.02f0)
        k2d = SPHKernelInstance{2, Float64}(WendlandC2(); dx = 0.02)
        visc = ArtificialViscosity()
        diff = LinearDensityDiffusion()

        m_2d_ok = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "t", SaveLocation = mktempdir(), SimulationTime = 0.01, GPUPackVelRhoP = true)
        c_2d_ok = SPHExampleGPU.GPUConfiguration.effective_configuration(m_2d_ok, k2, diff, visc; particle_count = 64)
        @test c_2d_ok.requested.pack_vel_rho_p
        @test c_2d_ok.effective.pack_vel_rho_p
        @test !c_2d_ok.effective.pack_vel_rho

        m_2d_mdbc = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, SimpleMDBC, NoLog}(
            SimulationName = "t", SaveLocation = mktempdir(), SimulationTime = 0.01, GPUPackVelRhoP = true)
        c_2d_mdbc = SPHExampleGPU.GPUConfiguration.effective_configuration(m_2d_mdbc, k2, diff, visc; particle_count = 64)
        @test c_2d_mdbc.effective.pack_vel_rho_p

        m_2d_up = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, UpdatedMDBC, NoLog}(
            SimulationName = "t", SaveLocation = mktempdir(), SimulationTime = 0.01, GPUPackVelRhoP = true)
        c_2d_up = SPHExampleGPU.GPUConfiguration.effective_configuration(m_2d_up, k2, diff, visc; particle_count = 64)
        @test !c_2d_up.effective.pack_vel_rho_p

        m_3d = SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "t", SaveLocation = mktempdir(), SimulationTime = 0.01, GPUPackVelRhoP = true)
        c_3d = SPHExampleGPU.GPUConfiguration.effective_configuration(m_3d, k3, diff, visc; particle_count = 64)
        @test !c_3d.effective.pack_vel_rho_p
        @test c_3d.effective.pack_vel_rho

        m_f64 = SimulationMetaData{2, Float64, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "t", SaveLocation = mktempdir(), SimulationTime = 0.01, GPUPackVelRhoP = true)
        c_f64 = SPHExampleGPU.GPUConfiguration.effective_configuration(m_f64, k2d, diff, visc; particle_count = 64)
        @test !c_f64.effective.pack_vel_rho_p

        # Host & device VelRhoVelView / VelRhoRhoView preserve .p slot
        v_host = [SPHExampleGPU.GPUCellGrid.VelRhoP{2, Float32}(SVector(1f0, 2f0), 1000f0, 42f0),
                  SPHExampleGPU.GPUCellGrid.VelRhoP{2, Float32}(SVector(3f0, 4f0), 1001f0, 99f0)]
        vv_h = SPHExampleGPU.GPUCellGrid.VelRhoVelView(v_host)
        rv_h = SPHExampleGPU.GPUCellGrid.VelRhoRhoView(v_host)
        vv_h[1] = SVector(5f0, 6f0)
        @test v_host[1].vel == SVector(5f0, 6f0)
        @test v_host[1].rho == 1000f0
        @test v_host[1].p == 42f0
        rv_h[2] = 1005f0
        @test v_host[2].vel == SVector(3f0, 4f0)
        @test v_host[2].rho == 1005f0
        @test v_host[2].p == 99f0

        v_dev = CuArray(v_host)
        vv_d = SPHExampleGPU.GPUCellGrid.VelRhoVelView(v_dev)
        rv_d = SPHExampleGPU.GPUCellGrid.VelRhoRhoView(v_dev)
        @test SPHExampleGPU.GPUCellGrid.is_canonical_vel_rho(v_dev, vv_d, rv_d)
        @test SPHExampleGPU.GPUCellGrid.vel_rho_pair(vv_d, rv_d) === v_dev
        @test Array(vv_d) == [SVector(5f0, 6f0), SVector(3f0, 4f0)]
        @test Array(rv_d) == [1000f0, 1005f0]
    end

    function make_tank_2d(; dx::Float32 = 0.04f0, with_ghosts::Bool = false)
        c = SimulationConstants{Float32}(; dx = dx, c₀ = 25.0f0, ρ₀ = 1000.0f0, δᵩ = 0.1f0, CFL = 0.5f0)
        wall_pos = SVector{2, Float32}[]
        ghost_pts = SVector{2, Float32}[]
        ghost_nrm = SVector{2, Float32}[]
        fluid_pos = SVector{2, Float32}[]
        nx = 12; ny = 10
        for ix in -1:(nx + 1), iy in -1:(ny - 1)
            x = SVector{2, Float32}(ix * dx, iy * dx)
            if (iy < 0) || (ix < 0) || (ix >= nx)
                push!(wall_pos, x)
                if with_ghosts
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
                Particles = StructArray(; Position = wall_pos, Density = fill(c.ρ₀, length(wall_pos)),
                    GhostPoints = ghost_pts, GhostNormals = ghost_nrm),
                GroupMarker = 1, Type = Fixed) :
            SPHGeometry{2, Float32}(wall_pos; Density = c.ρ₀, GroupMarker = 1, Type = Fixed)
        fluid_geom = SPHGeometry{2, Float32}(fluid_pos; Density = c.ρ₀, GroupMarker = 2, Type = Fluid)
        kern = SPHKernelInstance{2, Float32}(WendlandC2(); dx = dx)
        return (; c, geom = [fixed_geom, fluid_geom], kern)
    end

    function run_case(cs; bmode = NoMDBC, bf::Bool = true, pack_vrp::Bool = false,
                      fuse_corrector::Bool = true, fuse_predictor::Bool = true,
                      symmetric::Bool = false, compact::Bool = true,
                      single_neighbor::Bool = false, sim_time::Float64 = 0.02, workspace = nothing)
        dir = mktempdir()
        logger = SimulationLogger(dir)
        try
            meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, bmode, NoLog}(
                SimulationName = "vrp_test",
                SaveLocation = dir,
                SimulationTime = sim_time,
                OutputTimes = 1.0,
                VisualizeInParaview = false,
                OpenLogFile = false,
                GPUDoublePosition = false,
                GPULegacyTimestep = false,
                GPUCompactBuffers = compact,
                GPURadialInteractions = true,
                GPUSymmetricInteractions = symmetric,
                GPUFusePredictor = fuse_predictor,
                GPUFuseCorrector = fuse_corrector && !symmetric,
                GPUBoundaryForces = bf,
                GPUPackVelRhoP = pack_vrp,
                GPUXCellSubdivision = symmetric ? 1 : 4,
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
        dx = 0.0f0; dv = 0.0f0; dr = 0.0f0
        for i in eachindex(p_test.ID)
            j = idx[p_test.ID[i]]
            dx = max(dx, norm(p_test.Position[i] - p_ref.Position[j]))
            dv = max(dv, norm(p_test.Velocity[i] - p_ref.Velocity[j]))
            dr = max(dr, abs(p_test.Density[i] - p_ref.Density[j]))
        end
        return (; dx, dv, dr)
    end

    @testset "VelRhoP2D parity across bf=true, bf=false (Option 4), fused/unfused, compact/non-compact, SingleNeighbor, and N3L" begin
        cs = make_tank_2d(; dx = 0.04f0)
        for (bf, fc, fp, compact, sn, sym) in (
            (true,  true,  true,  true,  false, false),  # GPUBoundaryForces=true + fused pred/corr
            (true,  false, true,  true,  false, false),  # GPUBoundaryForces=true + unfused corr
            (true,  true,  false, false, false, false),  # GPUBoundaryForces=true + non-compact
            (false, true,  true,  true,  false, false),  # Option 4 + Option 3 stacked
            (false, false, true,  true,  false, false),  # Option 4 + Option 3 unfused corr
            (false, true,  true,  true,  true,  false),  # Option 4 + Option 3 SingleNeighbor
            (true,  true,  true,  true,  true,  false),  # bf=true + Option 3 SingleNeighbor
            (true,  false, false, true,  false, true),   # Option 1 (N3L) + Option 3
        )
            p_ref, r_ref = run_case(cs; bf, pack_vrp = false, fuse_corrector = fc, fuse_predictor = fp,
                compact, single_neighbor = sn, symmetric = sym)
            p_vrp, r_vrp = run_case(cs; bf, pack_vrp = true,  fuse_corrector = fc, fuse_predictor = fp,
                compact, single_neighbor = sn, symmetric = sym)
            @test !r_ref.configuration.effective.pack_vel_rho_p
            @test r_vrp.configuration.effective.pack_vel_rho_p
            @test !r_vrp.configuration.effective.pack_vel_rho
            @test r_vrp.performance.steps == r_ref.performance.steps
            d = max_diffs(p_ref, p_vrp)
            @test d.dx < 5f-5
            @test d.dv < 5f-4
            @test d.dr < 5f-3
        end
    end

    @testset "SimpleMDBC with VelRhoP2D" begin
        cs_mdbc = make_tank_2d(; dx = 0.04f0, with_ghosts = true)
        for bf in (true, false)
            p_ref, r_ref = run_case(cs_mdbc; bmode = SimpleMDBC, bf, pack_vrp = false, fuse_corrector = true)
            p_vrp, r_vrp = run_case(cs_mdbc; bmode = SimpleMDBC, bf, pack_vrp = true,  fuse_corrector = true)
            @test r_vrp.configuration.effective.pack_vel_rho_p
            @test r_vrp.performance.steps == r_ref.performance.steps
            d = max_diffs(p_ref, p_vrp)
            @test d.dx < 5f-5
            @test d.dv < 5f-4
            @test d.dr < 5f-3
        end
    end
end
