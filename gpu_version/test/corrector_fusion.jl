using Test
using SPHExampleGPU
using CUDA
using StaticArrays
using StructArrays
using LinearAlgebra

@testset "Fused corrector integration via max ||a||^2" begin
    @testset "Effective configuration and fallbacks" begin
        consts = SimulationConstants{Float32}(dx = 0.02, c₀ = 42.48576250492629, δᵩ = 0.1, CFL = 0.5)
        kern = SPHKernelInstance{2, Float32}(WendlandC2(); dx = consts.dx)
        diff = LinearDensityDiffusion()
        visc = ArtificialViscosity()

        meta_ok = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "FCOK", SaveLocation = tempdir(),
            GPURadialInteractions = true, GPUFuseCorrector = true,
            TimeSteppingMode = SymplecticTimeStepping(),
        )
        cfg = effective_configuration(meta_ok, kern, diff, visc; particle_count = 3027)
        @test cfg.requested.fuse_corrector == true
        @test cfg.effective.fuse_corrector == true
        @test cfg.effective.fuse_predictor == true

        # SingleNeighbor also supports GPUFuseCorrector
        meta_sn = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, SimpleMDBC, NoLog}(
            SimulationName = "FCSN", SaveLocation = tempdir(),
            GPURadialInteractions = true, GPUFuseCorrector = true,
            TimeSteppingMode = SingleNeighborTimeStepping(),
        )
        cfg_sn = effective_configuration(meta_sn, kern, diff, visc; particle_count = 3027)
        @test cfg_sn.effective.fuse_corrector == true
        @test cfg_sn.effective.fuse_predictor == false

        # Fallback: legacy timestep
        meta_leg = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "FCLeg", SaveLocation = tempdir(),
            GPUFuseCorrector = true, GPULegacyTimestep = true,
        )
        cfg_leg = effective_configuration(meta_leg, kern, diff, visc; particle_count = 100)
        @test cfg_leg.effective.fuse_corrector == false
        @test any(f -> f.option === :GPUFuseCorrector && f.reason === :requires_pairwise_timestep, cfg_leg.fallbacks)

        # Fallback: fastmath disabled
        meta_strict = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "FCStrict", SaveLocation = tempdir(),
            GPUFuseCorrector = true, GPUInteractionFastMath = false,
        )
        cfg_strict = effective_configuration(meta_strict, kern, diff, visc; particle_count = 100)
        @test cfg_strict.effective.fuse_corrector == false
        @test any(f -> f.option === :GPUFuseCorrector && f.reason === :requires_interaction_fastmath, cfg_strict.fallbacks)

        # Fallback: symmetric interactions takes precedence
        meta_sym = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "FCSym", SaveLocation = tempdir(),
            GPURadialInteractions = true, GPUSymmetricInteractions = true, GPUFuseCorrector = true,
        )
        cfg_sym = effective_configuration(meta_sym, kern, diff, visc; particle_count = 100)
        @test cfg_sym.effective.symmetric_interactions == true
        @test cfg_sym.effective.fuse_corrector == false
        @test any(f -> f.option === :GPUFuseCorrector && f.reason === :symmetric_interactions_selected, cfg_sym.fallbacks)

        # Fallback: shifting / diagnostics; stationary UpdatedMDBC is now supported
        meta_shift = SimulationMetaData{2, Float32, PlanarShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "FCShift", SaveLocation = tempdir(), GPUFuseCorrector = true,
        )
        @test effective_configuration(meta_shift, kern, diff, visc; particle_count = 100).effective.fuse_corrector == false
        meta_umdbc = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, UpdatedMDBC, NoLog}(
            SimulationName = "FCU", SaveLocation = tempdir(), GPUFuseCorrector = true,
        )
        @test effective_configuration(meta_umdbc, kern, diff, visc; particle_count = 100).effective.fuse_corrector == true
        meta_diag = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "FCDiag", SaveLocation = tempdir(), GPUFuseCorrector = true, GPUTimestepDiagnosticsEvery = 1,
        )
        @test effective_configuration(meta_diag, kern, diff, visc; particle_count = 100).effective.fuse_corrector == false
    end

    if CUDA.functional()
        @testset "Zero-acceleration safety under fastmath (Float32 and Float64)" begin
            # Regression check: earlier fused-corrector attempts hit fastmath ninf UB / DomainError
            # when acceleration was zero (`dt1 = sqrt(h / norm(a)) == Inf`). Reducing `max ||a||^2`
            # keeps all values finite inside the fastmath kernel and recovers `Inf` in strict `finish_kernel!`.
            for T in (Float32, Float64)
                consts = SimulationConstants{T}(dx = T(0.02), c₀ = T(40.0), g = T(0.0), δᵩ = T(0.1), CFL = T(0.5))
                kern = SPHKernelInstance{2, T}(WendlandC2(); dx = consts.dx)
                pts = [SVector{2, Float64}(0.02 * i, 0.02 * j) for i in 1:6 for j in 1:6]
                geom = [SPHGeometry{2, T}(pts; Density = consts.ρ₀, GroupMarker = 1, Type = Fluid)]
                dir = mktempdir()
                meta = SimulationMetaData{2, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "ZeroAcc", SaveLocation = dir,
                    SimulationTime = 0.005, OutputTimes = 0.005,
                    VisualizeInParaview = false, ExportSingleVTKHDF = true, ExportGridCells = false,
                    OpenLogFile = false, GPURadialInteractions = true, GPUFuseCorrector = true,
                )
                parts = AllocateDataStructures(geom, meta)
                logger = SimulationLogger(dir)
                res = RunSimulation(;
                    SimGeometry = geom, SimMetaData = meta, SimConstants = consts, SimKernel = kern,
                    SimLogger = logger, SimParticles = parts,
                    SimViscosity = ArtificialViscosity(), SimDensityDiffusion = ZeroDensityDiffusion(),
                    SimTimeStepping = SymplecticTimeStepping(),
                )
                close(logger.LoggerIo)
                try; rm(dir; recursive = true, force = true); catch; end
                @test res.configuration.effective.fuse_corrector == true
                @test res.performance.steps > 0
                @test isfinite(res.final_state.timestep) && res.final_state.timestep > zero(T)
                @test all(isfinite, res.final_state.particles.Density)
                @test all(p -> all(isfinite, p), res.final_state.particles.Position)
            end
        end

        @testset "2D end-to-end parity (Symplectic, SingleNeighbor, DoublePos, CacheFields, Compact/Full, Workspace)" begin
            T = Float32
            consts = SimulationConstants{T}(dx = 0.02, c₀ = 42.48576250492629, δᵩ = 0.1, CFL = 0.5)
            kern = SPHKernelInstance{2, T}(WendlandC2(); dx = consts.dx)
            wall_pos = vcat(
                [SVector{2, Float64}(x, 0.0) for x in -0.02:0.02:0.42],
                [SVector{2, Float64}(x, -0.02) for x in -0.02:0.02:0.42],
                [SVector{2, Float64}(0.0, y) for y in 0.02:0.02:0.30],
                [SVector{2, Float64}(-0.02, y) for y in 0.02:0.02:0.30],
                [SVector{2, Float64}(0.40, y) for y in 0.02:0.02:0.30],
                [SVector{2, Float64}(0.42, y) for y in 0.02:0.02:0.30],
            )
            fluid_pos = [SVector{2, Float64}(x, y) for x in 0.02:0.02:0.38 for y in 0.02:0.02:0.20]
            fluid_rho = hydrostatic_density(fluid_pos, consts)
            geom = [
                SPHGeometry{2, T}(wall_pos; Density = consts.ρ₀, GroupMarker = 1, Type = Fixed),
                SPHGeometry{2, T}(fluid_pos; Density = fluid_rho, GroupMarker = 2, Type = Fluid),
            ]

            function run_2d(fc::Bool; scheme = SymplecticTimeStepping(), double_pos = false,
                            cache_fields = false, compact = true, bf = true, workspace = nothing, sim_time = 0.12)
                dir = mktempdir()
                meta = SimulationMetaData{2, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "FCE2E", SaveLocation = dir,
                    SimulationTime = sim_time, OutputTimes = sim_time / 2,
                    VisualizeInParaview = false, ExportSingleVTKHDF = true, ExportGridCells = false,
                    OpenLogFile = false, GPUDoublePosition = double_pos, GPUOriginShift = !double_pos,
                    GPURadialInteractions = true, GPUFuseCorrector = fc,
                    GPUCacheInteractionFields = cache_fields, GPUCompactBuffers = compact,
                    GPUBoundaryForces = bf,
                    OutputVariables = ["Velocity", "Density", "Pressure", "Acceleration", "ID", "Type", "GroupMarker"],
                )
                parts = AllocateDataStructures(geom, meta)
                logger = SimulationLogger(dir)
                res = RunSimulation(;
                    SimGeometry = geom, SimMetaData = meta, SimConstants = consts, SimKernel = kern,
                    SimLogger = logger, SimParticles = parts,
                    SimViscosity = ArtificialViscosity(), SimDensityDiffusion = LinearDensityDiffusion(),
                    SimTimeStepping = scheme,
                )
                close(logger.LoggerIo)
                try; rm(dir; recursive = true, force = true); catch; end
                return res
            end

            for (scheme, double_pos, cache_fields, compact, bf) in (
                (SymplecticTimeStepping(), false, false, true, true),
                (SingleNeighborTimeStepping(), false, false, true, true),
                (SymplecticTimeStepping(), true, true, true, true),
                (SymplecticTimeStepping(), false, true, false, false),
            )
                rb = run_2d(false; scheme, double_pos, cache_fields, compact, bf)
                rf = run_2d(true;  scheme, double_pos, cache_fields, compact, bf)
                @test rf.configuration.effective.fuse_corrector == true
                @test rf.configuration.execution.graph_batches > 0
                @test rf.configuration.execution.graph_capture_failures == 0
                @test abs(rf.performance.steps - rb.performance.steps) <= 1

                pb = rb.final_state.particles; pf = rf.final_state.particles
                ib = sortperm(pb.ID); if_ = sortperm(pf.ID)
                @test pb.ID[ib] == pf.ID[if_]
                @test all(isfinite, pf.Density) && all(>(0.0f0), pf.Density)
                @test all(a -> all(isfinite, a), pf.Acceleration)
                @test maximum(k -> norm(pb.Position[ib[k]] - pf.Position[if_[k]]), eachindex(ib)) < 5e-4
                @test maximum(k -> abs(pb.Density[ib[k]] - pf.Density[if_[k]]), eachindex(ib)) < 0.05f0
                @test maximum(k -> norm(pb.Velocity[ib[k]] - pf.Velocity[if_[k]]), eachindex(ib)) < 5e-3
            end
        end

        @testset "3D partitioned end-to-end parity (canonical VelRho4 + AccRate)" begin
            T = Float32
            consts = SimulationConstants{T}(3; dx = 0.02, c₀ = 33.14, CFL = 0.2)
            kern = SPHKernelInstance{3, T}(WendlandC2(); dx = consts.dx)
            wall_pos = [SVector{3, Float64}(x, y, 0.0) for x in 0.0:0.02:0.14 for y in 0.0:0.02:0.14]
            fluid_pos = [SVector{3, Float64}(x, y, z) for x in 0.02:0.02:0.12 for y in 0.02:0.02:0.12 for z in 0.02:0.02:0.10]
            fluid_rho = hydrostatic_density(fluid_pos, consts)
            geom = [
                SPHGeometry{3, T}(wall_pos; Density = consts.ρ₀, GroupMarker = 1, Type = Fixed),
                SPHGeometry{3, T}(fluid_pos; Density = fluid_rho, GroupMarker = 2, Type = Fluid),
            ]
            function run_3d(fc::Bool)
                dir = mktempdir()
                meta = SimulationMetaData{3, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "FC3D", SaveLocation = dir,
                    SimulationTime = 0.015, OutputTimes = 0.015,
                    VisualizeInParaview = false, ExportSingleVTKHDF = true, ExportGridCells = false,
                    OpenLogFile = false, GPUDoublePosition = false, GPUOriginShift = true,
                    GPURadialInteractions = true, GPUFuseCorrector = fc,
                )
                parts = AllocateDataStructures(geom, meta)
                logger = SimulationLogger(dir)
                res = RunSimulation(;
                    SimGeometry = geom, SimMetaData = meta, SimConstants = consts, SimKernel = kern,
                    SimLogger = logger, SimParticles = parts,
                    SimViscosity = ArtificialViscosity(), SimDensityDiffusion = LinearDensityDiffusion(),
                    SimTimeStepping = SymplecticTimeStepping(),
                )
                close(logger.LoggerIo)
                try; rm(dir; recursive = true, force = true); catch; end
                return res
            end
            rb = run_3d(false)
            rf = run_3d(true)
            @test rf.configuration.effective.fuse_corrector == true
            @test rf.configuration.effective.partitioned_cell_list == true
            @test rf.performance.steps == rb.performance.steps
            pb = rb.final_state.particles; pf = rf.final_state.particles
            ib = sortperm(pb.ID); if_ = sortperm(pf.ID)
            @test maximum(k -> norm(pb.Position[ib[k]] - pf.Position[if_[k]]), eachindex(ib)) < 1e-4
            @test maximum(k -> abs(pb.Density[ib[k]] - pf.Density[if_[k]]), eachindex(ib)) < 0.02f0
        end

        @testset "Stationary UpdatedMDBC fused corrector parity (2D/3D, bf=false/true, cache, Symplectic/SingleNeighbor)" begin
            for D in (2, 3)
                T = Float32
                dx = T(0.04)
                V = SVector{D, T}
                wall_pos = V[]
                ghost_pts = V[]
                ghost_nrm = V[]
                fluid_pos = V[]
                nrm = V(ntuple(d -> d == D ? T(2) * dx : zero(T), D))
                for idx in CartesianIndices(ntuple(d -> d == D ? (-1:0) : (0:4), D))
                    p = V(ntuple(d -> T(idx[d]) * dx, D))
                    push!(wall_pos, p)
                    push!(ghost_nrm, nrm)
                    push!(ghost_pts, p + nrm)
                end
                for idx in CartesianIndices(ntuple(d -> d == D ? (1:3) : (1:3), D))
                    push!(fluid_pos, V(ntuple(d -> T(idx[d]) * dx, D)))
                end
                consts = SimulationConstants{T}(D; dx, c₀ = T(25), CFL = T(0.2))
                kern = SPHKernelInstance{D, T}(WendlandC2(); dx)
                geom = [
                    SPHGeometry{D, T}(; Particles = StructArray(;
                        Position = wall_pos, Density = fill(consts.ρ₀, length(wall_pos)),
                        GhostPoints = ghost_pts, GhostNormals = ghost_nrm),
                        GroupMarker = 1, Type = Fixed),
                    SPHGeometry{D, T}(fluid_pos; Density = hydrostatic_density(fluid_pos, consts),
                        GroupMarker = 2, Type = Fluid),
                ]
                function run_umdbc(fc::Bool; scheme, bf::Bool, cache::Bool, partitioned::Bool = true)
                    dir = mktempdir()
                    logger = SimulationLogger(dir)
                    try
                        meta = SimulationMetaData{D, T, NoShifting, NoKernelOutput, UpdatedMDBC, NoLog}(
                            SimulationName = "FCUpdatedMDBC", SaveLocation = dir,
                            SimulationTime = 0.008, OutputTimes = 0.004,
                            VisualizeInParaview = false, ExportSingleVTKHDF = true, ExportGridCells = false,
                            OpenLogFile = false, GPUDoublePosition = false, GPUOriginShift = true,
                            GPURadialInteractions = true, GPUFuseCorrector = fc,
                            GPUCacheInteractionFields = cache, GPUBoundaryForces = bf,
                            GPUPartitionedCellList = partitioned,
                        )
                        parts = AllocateDataStructures(geom, meta)
                        res = redirect_stdout(devnull) do
                            RunSimulation(; SimGeometry = geom, SimMetaData = meta, SimConstants = consts,
                                SimKernel = kern, SimLogger = logger, SimParticles = parts,
                                SimViscosity = ArtificialViscosity(), SimDensityDiffusion = LinearDensityDiffusion(),
                                SimTimeStepping = scheme)
                        end
                        return parts, res
                    finally
                        close(logger.LoggerIo)
                        rm(dir; recursive = true, force = true)
                    end
                end

                cases = D == 2 ? (
                    (SymplecticTimeStepping(), false, false, true),
                    (SymplecticTimeStepping(), true,  true,  true),
                    (SingleNeighborTimeStepping(), false, true, true),
                    (SymplecticTimeStepping(), false, false, false),
                ) : (
                    (SymplecticTimeStepping(), false, false, true),
                    (SymplecticTimeStepping(), true,  true,  true),
                    (SingleNeighborTimeStepping(), false, false, true),
                )
                for (scheme, bf, cache, partitioned) in cases
                    pb, rb = run_umdbc(false; scheme, bf, cache, partitioned)
                    pf, rf = run_umdbc(true;  scheme, bf, cache, partitioned)
                    @test !rb.configuration.effective.fuse_corrector
                    @test rf.configuration.effective.fuse_corrector
                    @test rf.configuration.execution.graph_capture_failures == 0
                    @test rf.performance.steps == rb.performance.steps
                    ib = sortperm(pb.ID); if_ = sortperm(pf.ID)
                    @test pb.ID[ib] == pf.ID[if_]
                    @test maximum(k -> norm(pb.Position[ib[k]] - pf.Position[if_[k]]), eachindex(ib)) < 5f-5
                    @test maximum(k -> norm(pb.Velocity[ib[k]] - pf.Velocity[if_[k]]), eachindex(ib)) < 5f-4
                    @test maximum(k -> abs(pb.Density[ib[k]] - pf.Density[if_[k]]), eachindex(ib)) < 2f-2
                end
            end

            # Moving-wall UpdatedMDBC (MotionDetails + PrescribedMotion translation & rotation)
            # now supports GPUFuseCorrector with exact parity against unfused corrector.
            T = Float32
            dx = T(0.04)
            nrm = SVector{2, T}(0, 2dx)
            wpos = [SVector{2, T}(i * dx, 0) for i in 0:3]
            fpos = [SVector{2, T}(i * dx, j * dx) for i in 1:2 for j in 1:2]
            motion = MotionDetails{2, T}(Velocity = T(0.1), StartTime = T(0), Duration = T(1), Direction = SVector{2, T}(1, 0))
            geom_m = [
                SPHGeometry{2, T}(; Particles = StructArray(;
                    Position = wpos, Density = fill(T(1000), length(wpos)),
                    GhostPoints = [p + nrm for p in wpos], GhostNormals = fill(nrm, length(wpos))),
                    GroupMarker = 1, Type = Moving, Motion = motion),
                SPHGeometry{2, T}(fpos; Density = T(1000), GroupMarker = 2, Type = Fluid),
            ]
            function run_moving_umdbc(fc::Bool; scheme = SymplecticTimeStepping(), dbl_pos::Bool = false)
                dir = mktempdir()
                logger = SimulationLogger(dir)
                try
                    consts = SimulationConstants{T}(2; dx, c₀ = T(25), CFL = T(0.2))
                    kern = SPHKernelInstance{2, T}(WendlandC2(); dx)
                    meta = SimulationMetaData{2, T, NoShifting, NoKernelOutput, UpdatedMDBC, NoLog}(
                        SimulationName = "FCUpdatedMDBCMoving", SaveLocation = dir,
                        SimulationTime = 0.004, OutputTimes = 1.0,
                        VisualizeInParaview = false, OpenLogFile = false,
                        GPUDoublePosition = dbl_pos, GPURadialInteractions = true,
                        GPUFuseCorrector = fc, GPUBoundaryForces = false)
                    parts = AllocateDataStructures(geom_m, meta)
                    res = redirect_stdout(devnull) do
                        RunSimulation(; SimGeometry = geom_m, SimMetaData = meta, SimConstants = consts,
                            SimKernel = kern, SimLogger = logger, SimParticles = parts,
                            SimViscosity = ArtificialViscosity(), SimDensityDiffusion = LinearDensityDiffusion(),
                            SimTimeStepping = scheme)
                    end
                    return parts, res
                finally
                    close(logger.LoggerIo)
                    rm(dir; recursive = true, force = true)
                end
            end
            for (scheme, dbl_pos) in ((SymplecticTimeStepping(), false), (SingleNeighborTimeStepping(), true))
                pb, rb = run_moving_umdbc(false; scheme, dbl_pos)
                pf, rf = run_moving_umdbc(true;  scheme, dbl_pos)
                @test !rb.configuration.effective.fuse_corrector
                @test rf.configuration.effective.fuse_corrector
                @test rf.configuration.execution.graph_capture_failures == 0
                @test rf.performance.steps == rb.performance.steps
                ib = sortperm(pb.ID); if_ = sortperm(pf.ID)
                @test maximum(k -> norm(pb.Position[ib[k]] - pf.Position[if_[k]]), eachindex(ib)) < 5f-5
                @test maximum(k -> norm(pb.Velocity[ib[k]] - pf.Velocity[if_[k]]), eachindex(ib)) < 5f-4
                @test maximum(k -> abs(pb.Density[ib[k]] - pf.Density[if_[k]]), eachindex(ib)) < 2f-2
            end

            # PrescribedMotion rotation + ConsistentShifting + TIC with GPUFuseCorrector
            geom_rot = [
                SPHGeometry{2, T}(; Particles = StructArray(;
                    Position = wpos, Density = fill(T(1000), length(wpos)),
                    GhostPoints = [p + nrm for p in wpos], GhostNormals = fill(nrm, length(wpos))),
                    GroupMarker = 1, Type = Moving),
                SPHGeometry{2, T}(fpos; Density = T(1000), GroupMarker = 2, Type = Fluid),
            ]
            rot_mot = PrescribedMotion(1; rotation = SampledTrajectory([0.0, 0.1], [0.0, 0.02]), center = (0.06, 0.0))
            function run_rot_case(fc::Bool)
                dir = mktempdir()
                logger = SimulationLogger(dir)
                try
                    consts = SimulationConstants{T}(2; dx, c₀ = T(25), CFL = T(0.2))
                    kern = SPHKernelInstance{2, T}(WendlandC2(); dx)
                    meta = SimulationMetaData{2, T, ConsistentShifting, NoKernelOutput, UpdatedMDBC, NoLog}(
                        SimulationName = "FCRotMoving", SaveLocation = dir,
                        SimulationTime = 0.004, OutputTimes = 1.0,
                        VisualizeInParaview = false, OpenLogFile = false,
                        GPUDoublePosition = true, GPULanesPerParticle = 1,
                        GPUTensileInstabilityControl = true, GPUFuseCorrector = fc,
                        GPUBoundaryForces = false)
                    parts = AllocateDataStructures(geom_rot, meta)
                    res = redirect_stdout(devnull) do
                        RunSimulation(; SimGeometry = geom_rot, SimMetaData = meta, SimConstants = consts,
                            SimKernel = kern, SimLogger = logger, SimParticles = parts,
                            SimViscosity = Laminar(ν₀ = 0.01), SimDensityDiffusion = ZeroGravityLinearDensityDiffusion(),
                            SimTimeStepping = SingleNeighborTimeStepping(), SimMotion = rot_mot)
                    end
                    return parts, res
                finally
                    close(logger.LoggerIo)
                    rm(dir; recursive = true, force = true)
                end
            end
            pb_r, rb_r = run_rot_case(false)
            pf_r, rf_r = run_rot_case(true)
            @test !rb_r.configuration.effective.fuse_corrector
            @test rf_r.configuration.effective.fuse_corrector
            @test rf_r.configuration.execution.graph_capture_failures == 0
            @test rf_r.performance.steps == rb_r.performance.steps
            ib = sortperm(pb_r.ID); if_ = sortperm(pf_r.ID)
            @test maximum(k -> norm(pb_r.Position[ib[k]] - pf_r.Position[if_[k]]), eachindex(ib)) < 5f-5
            @test maximum(k -> abs(pb_r.Density[ib[k]] - pf_r.Density[if_[k]]), eachindex(ib)) < 5f-2

            # Moving-wall SalihBC + ConservativePressure with GPUBoundaryForces = false
            # skips partitioned_wall_interaction_kernel! on both predictor and corrector
            # via copy_cloned_wall_corrector_kernel!(..., Val(true)) and must match
            # GPUBoundaryForces = true bit-for-bit (and unfused corrector within FP32 tol).
            cp_mov = ConservativePressure(;
                iterations = 2, solve_every = 2, free_surface_threshold = 0.0,
                max_correction_ratio = 0.5, apply_to_density = false, bulk_viscosity = 0.15,
                shifting_pressure_coeff = 0.001, shifting_flow_coeff = 12.0,
                shifting_mode = :conservative_ale, regularization = 0.0,
                regularization_damping = 0.0, velocity_filter = 0.0,
                pressure_projection = 0.0, conservative_viscosity = 0.0,
                salih_consistent_operators = true)
            for (label, g_case, mot_case) in (
                ("MotionDetails", geom_m, nothing),
                ("PrescribedRotation", geom_rot, rot_mot),
            )
                function run_salih_moving(bf::Bool, fc::Bool)
                    dir = mktempdir()
                    logger = SimulationLogger(dir)
                    try
                        consts = SimulationConstants{T}(2; dx, c₀ = T(25), CFL = T(0.2))
                        kern = SPHKernelInstance{2, T}(WendlandC2(); dx)
                        meta = SimulationMetaData{2, T, NoShifting, NoKernelOutput, SalihBC, NoLog}(
                            SimulationName = "FCSalihMoving_" * label, SaveLocation = dir,
                            SimulationTime = 0.006, OutputTimes = 1.0,
                            VisualizeInParaview = false, OpenLogFile = false,
                            GPUDoublePosition = false, GPUCacheInteractionFields = true,
                            GPUFuseCorrector = fc, GPUBoundaryForces = bf,
                            GPURebuildSkin = 0.0)
                        parts = AllocateDataStructures(g_case, meta)
                        res = redirect_stdout(devnull) do
                            RunSimulation(; SimGeometry = g_case, SimMetaData = meta, SimConstants = consts,
                                SimKernel = kern, SimLogger = logger, SimParticles = parts,
                                SimViscosity = ArtificialViscosity(), SimDensityDiffusion = AntuonoDensityDiffusion(),
                                SimTimeStepping = SymplecticTimeStepping(), SimMotion = mot_case,
                                SimConservativePressure = cp_mov)
                        end
                        return parts, res
                    finally
                        close(logger.LoggerIo)
                        rm(dir; recursive = true, force = true)
                    end
                end
                p_tf, r_tf = run_salih_moving(true,  false)
                p_tt, r_tt = run_salih_moving(true,  true)
                p_ft, r_ft = run_salih_moving(false, true)
                @test !r_tf.configuration.effective.fuse_corrector
                @test r_tt.configuration.effective.fuse_corrector
                @test r_ft.configuration.effective.fuse_corrector
                @test r_ft.configuration.execution.graph_capture_failures == 0
                @test r_ft.performance.steps == r_tt.performance.steps
                i_tf = sortperm(p_tf.ID); i_tt = sortperm(p_tt.ID); i_ft = sortperm(p_ft.ID)
                @test p_ft.Position[i_ft] == p_tt.Position[i_tt]
                @test p_ft.Velocity[i_ft] == p_tt.Velocity[i_tt]
                @test p_ft.Density[i_ft] == p_tt.Density[i_tt]
                @test maximum(k -> norm(p_ft.Position[i_ft[k]] - p_tf.Position[i_tf[k]]), eachindex(i_ft)) < 5f-5
                @test maximum(k -> abs(p_ft.Density[i_ft[k]] - p_tf.Density[i_tf[k]]), eachindex(i_ft)) < 5f-2
            end
        end

        @testset "finish_squared_kernel! parity across SingleWarp and multi-warp grids" begin
            K = SPHExampleGPU.GPUKernels
            S = SPHExampleGPU.GPUStepState
            for T in (Float32, Float64), nb in (1, 32, 96, 256, 300), commit in (false, true),
                scenario in (:active, :zero_acc, :output, :rebuild, :stopped)
                consts = SimulationConstants{T}(dx = T(0.02), c₀ = T(25), CFL = T(0.5))
                kern = SPHKernelInstance{2, T}(WendlandC2(); dx = consts.dx)
                red = SPHExampleGPU.GPUReductions.ReductionWorkspace{SVector{3, T}}(256)
                host_partials = fill(SVector{4, T}(zero(T), zero(T), zero(T), zero(T)), nb)
                a2 = scenario === :zero_acc ? zero(T) : T(144.0)
                d2 = scenario === :rebuild ? T(0.25) : T(1e-6)
                host_partials[1] = SVector{4, T}(T(1.5), zero(T), T(1e-8), T(0.2))
                host_partials[end] = SVector{4, T}(T(9.0), a2, d2, T(3.5))
                sq = CuArray(host_partials)

                function make_state()
                    st = S.StepState{T}(dt = T(0.001), time = 0.25, iteration = 17)
                    S.set_output_time!(st, scenario === :output ? 0.2505 : 1.0)
                    st.ih[S.I_PHASE] = commit ? S.PHASE_DT_READY : S.PHASE_NEED_DT
                    scenario === :stopped && (st.ih[S.I_STOP] = S.STOP_OUTPUT)
                    copyto!(st.i, st.ih)
                    return st
                end

                st_ref = make_state()
                st_sq = make_state()
                ref_args = K.finish_arguments(red, kern, consts; commit_previous = commit,
                    squared_partials = sq, squared_nblocks = nb)
                @cuda threads=256 blocks=1 K.finish_kernel!(st_ref, ref_args...)
                K.launch_finish!(st_sq, red, kern, consts; commit_previous = commit,
                    squared_partials = sq, squared_nblocks = nb)

                @test isequal(Array(st_sq.f), Array(st_ref.f))
                @test Array(st_sq.i) == Array(st_ref.i)
            end
        end

        @testset "Floating UpdatedMDBC + Laminar + Damping fused corrector parity (3D, Symplectic & SingleNeighbor)" begin
            T = Float32
            dx = T(0.05)
            consts = SimulationConstants{T}(3; dx, ρ₀ = T(1000), g = T(9.81), c₀ = T(25), CFL = T(0.2), δᵩ = T(0.1))
            kern = SPHKernelInstance{3, T}(WendlandC2(); h = T(2.0 * dx))
            hw, depth = 0.30, 0.25
            nx, nz = round(Int, 2hw / dx), round(Int, depth / dx)
            wall, wall_ghost, water, body, body_ghost = SVector{3, Float64}[], SVector{3, Float64}[], SVector{3, Float64}[], SVector{3, Float64}[], SVector{3, Float64}[]
            for iz in -1:nz, iy in -1:nx, ix in -1:nx
                p = SVector((ix + 0.5 - nx / 2) * dx, (iy + 0.5 - nx / 2) * dx, (iz + 0.5) * dx - depth)
                if iz < 0 || !(0 <= ix < nx && 0 <= iy < nx)
                    surf = SVector(clamp(p[1], -hw, hw), clamp(p[2], -hw, hw), max(p[3], -depth))
                    push!(wall, p); push!(wall_ghost, 2surf - p)
                elseif hypot(p[1], p[2]) <= 0.08 && -0.10 <= p[3] <= 0.05
                    push!(body, p); push!(body_ghost, p + SVector(0.0, 0.0, -0.05))
                elseif iz < nz
                    push!(water, p)
                end
            end
            dens(pts) = hydrostatic_density(pts, consts; water_level = 0.0)
            geom = [
                SPHGeometry{3, T}(Particles = StructArray((; Position = wall, Density = T.(dens(wall)),
                    GhostPoints = wall_ghost, GhostNormals = wall_ghost .- wall)), GroupMarker = 1, Type = Fixed),
                SPHGeometry{3, T}(water; Density = dens(water), GroupMarker = 2, Type = Fluid),
                SPHGeometry{3, T}(Particles = StructArray((; Position = body, Density = T.(dens(body)),
                    GhostPoints = body_ghost, GhostNormals = body_ghost .- body)), GroupMarker = 3, Type = Floating,
                    Floating = FloatingDetails{T}(RelativeWeight = 0.5)),
            ]
            damp = DampingCylinder((0.0, 0.0, -depth), (0.0, 0.0, 0.1), 0.18, hw; rate = 12.0)

            function run_float(fc::Bool; scheme, bf::Bool, double_pos::Bool, damping_arg)
                dir = mktempdir()
                logger = SimulationLogger(dir)
                try
                    meta = SimulationMetaData{3, T, NoShifting, NoKernelOutput, UpdatedMDBC, NoLog}(
                        SimulationName = "FCFloat", SaveLocation = dir,
                        SimulationTime = 0.015, OutputTimes = 0.005,
                        VisualizeInParaview = false, ExportSingleVTKHDF = true, ExportGridCells = false,
                        OpenLogFile = false, GPUDoublePosition = double_pos, GPUOriginShift = !double_pos,
                        GPURadialInteractions = false, GPUFuseCorrector = fc,
                        GPUBoundaryForces = bf, GPUClipTimeStepToOutput = true, GPUAsyncOutput = false,
                    )
                    parts = AllocateDataStructures(geom, meta)
                    res = redirect_stdout(devnull) do
                        RunSimulation(; SimGeometry = geom, SimMetaData = meta, SimConstants = consts,
                            SimKernel = kern, SimLogger = logger, SimParticles = parts,
                            SimViscosity = Laminar(), SimDensityDiffusion = LinearDensityDiffusion(),
                            SimTimeStepping = scheme, SimDamping = damping_arg)
                    end
                    return parts, res
                finally
                    close(logger.LoggerIo)
                    rm(dir; recursive = true, force = true)
                end
            end

            for (scheme, bf, double_pos, damping_arg) in (
                (SingleNeighborTimeStepping(), false, true,  damp),
                (SingleNeighborTimeStepping(), true,  true,  damp),
                (SymplecticTimeStepping(),     false, false, ()),
                (SingleNeighborTimeStepping(), false, false, damp),
            )
                pb, rb = run_float(false; scheme, bf, double_pos, damping_arg)
                pf, rf = run_float(true;  scheme, bf, double_pos, damping_arg)
                @test !rb.configuration.effective.fuse_corrector
                @test rf.configuration.effective.fuse_corrector
                @test rf.configuration.effective.force_fusion
                @test rf.configuration.execution.graph_batches > 0
                @test rf.configuration.execution.graph_capture_failures == 0
                @test abs(rf.performance.steps - rb.performance.steps) <= 1
                ib = sortperm(pb.ID); if_ = sortperm(pf.ID)
                @test pb.ID[ib] == pf.ID[if_]
                @test maximum(k -> norm(pb.Position[ib[k]] - pf.Position[if_[k]]), eachindex(ib)) < 1e-4
                @test maximum(k -> norm(pb.Velocity[ib[k]] - pf.Velocity[if_[k]]), eachindex(ib)) < 1e-3
                @test maximum(k -> abs(pb.Density[ib[k]] - pf.Density[if_[k]]), eachindex(ib)) < 5f-2
                @test norm(rf.final_state.floating.center[1] - rb.final_state.floating.center[1]) < 1e-5
                @test norm(rf.final_state.floating.velocity[1] - rb.final_state.floating.velocity[1]) < 1e-3
            end
        end
    end
end
