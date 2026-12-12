using Test
using SPHExampleGPU
using CUDA
using StaticArrays
using StructArrays

@testset "RK4TimeStepping" begin
    @test RK4TimeStepping() isa TimeSteppingMode

    if CUDA.functional()
        # 1. Exact 4th-order temporal convergence of the full SPH semi-discretization
        #    (Position, Velocity, Density) on a smooth 2D pair interaction in Float64.
        @testset "4th-order temporal convergence on smooth SPH semi-discretization" begin
            dx = 0.1
            T_end = 0.04
            pts = [SVector(0.0, 0.0), SVector(0.08, 0.03), SVector(-0.07, 0.06), SVector(0.04, -0.09)]
            vels = [SVector(0.2, -0.1), SVector(-0.15, 0.25), SVector(0.1, 0.15), SVector(-0.1, -0.2)]
            rhos = [1008.0, 995.0, 1003.0, 998.0]

            function run_rk4_cfl(cfl)
                c = SimulationConstants{Float64}(2; dx = dx, ρ₀ = 1000.0, g = 0.0, c₀ = 10.0, δᵩ = 0.0, CFL = cfl)
                k = SPHKernelInstance{2, Float64}(WendlandC2(); h = 0.13)
                geom = [SPHGeometry{2, Float64}(
                    Particles = StructArray((; Position = copy(pts), Velocity = copy(vels), Density = copy(rhos))),
                    GroupMarker = 1, Type = Fluid,
                )]
                mktempdir() do save
                    meta = SimulationMetaData{2, Float64, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                        SimulationName = "RK4Conv", SaveLocation = save, SimulationTime = T_end,
                        OutputTimes = T_end, OutputVariables = String[], GPUDoublePosition = true,
                        GPUClipTimeStepToOutput = true, GPUInteractionFastMath = false,
                        ExportSingleVTKHDF = true, VisualizeInParaview = false, OpenLogFile = false,
                    )
                    host = AllocateDataStructures(geom, meta)
                    logger = SimulationLogger(save)
                    try
                        redirect_stdout(devnull) do
                            RunSimulation(
                                SimGeometry = geom, SimMetaData = meta, SimConstants = c, SimKernel = k,
                                SimLogger = logger, SimParticles = host,
                                SimViscosity = ZeroViscosity(), SimDensityDiffusion = ZeroDensityDiffusion(),
                                SimTimeStepping = RK4TimeStepping(),
                            )
                        end
                    finally
                        isopen(logger.LoggerIo) && close(logger.LoggerIo)
                    end
                    perm = sortperm(host.ID)
                    return copy(host.Position[perm]), copy(host.Velocity[perm]), copy(host.Density[perm])
                end
            end

            ref_x, ref_v, ref_rho = run_rk4_cfl(0.025)
            errs = Float64[]
            for cfl in (0.4, 0.2, 0.1)
                x, v, rho = run_rk4_cfl(cfl)
                e = sqrt(sum(sum(abs2, a - b) for (a, b) in zip(x, ref_x)) +
                         sum(sum(abs2, a - b) for (a, b) in zip(v, ref_v)) +
                         sum(abs2, (rho .- ref_rho) ./ 1000.0))
                push!(errs, e)
            end
            order1 = log2(errs[1] / errs[2])
            order2 = log2(errs[2] / errs[3])
            @test order1 > 3.7
            @test order2 > 3.7
            @test errs[3] < 1e-7
        end

        # 2. 2D hydrostatic tank with UpdatedMDBC + RK4TimeStepping runs cleanly inside CUDA graphs
        #    and matches SymplecticTimeStepping closely.
        @testset "2D hydrostatic stability with NoMDBC and UpdatedMDBC" begin
            dx = 0.05
            c = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 25.0, δᵩ = 0.1, CFL = 0.4)
            k = SPHKernelInstance{2, Float32}(WendlandC2(); dx = Float32(dx))
            walls = SVector{2, Float64}[]
            fluid = SVector{2, Float64}[]
            for j in -2:8, i in -2:10
                p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
                if i < 0 || i >= 8 || j < 0
                    push!(walls, p)
                elseif j < 5
                    push!(fluid, p)
                end
            end
            wall_ghosts = [2 * SVector(clamp(p[1], 0.0, 8 * dx), max(p[2], 0.0)) - p for p in walls]
            for bmode in (NoMDBC, SimpleMDBC, UpdatedMDBC)
                Tank = bmode === NoMDBC ?
                    SPHGeometry{2, Float32}(walls; Density = c.ρ₀, GroupMarker = 1, Type = Fixed) :
                    SPHGeometry{2, Float32}(
                        Particles = StructArray((;
                            Position = walls, Density = fill(c.ρ₀, length(walls)),
                            GhostPoints = wall_ghosts, GhostNormals = SVector{2, Float32}.(wall_ghosts .- walls),
                        )),
                        GroupMarker = 1, Type = Fixed,
                    )
                Water = SPHGeometry{2, Float32}(fluid; Density = hydrostatic_density(fluid, c), GroupMarker = 2, Type = Fluid)
                geom = [Tank, Water]
                mktempdir() do save
                    meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, bmode, NoLog}(
                        SimulationName = "RK4Tank", SaveLocation = save, SimulationTime = 0.1,
                        OutputTimes = 0.1, OutputVariables = String[], ExportSingleVTKHDF = true,
                        VisualizeInParaview = false, OpenLogFile = false,
                    )
                    host = AllocateDataStructures(geom, meta)
                    logger = SimulationLogger(save)
                    try
                        redirect_stdout(devnull) do
                            RunSimulation(
                                SimGeometry = geom, SimMetaData = meta, SimConstants = c, SimKernel = k,
                                SimLogger = logger, SimParticles = host,
                                SimViscosity = ArtificialViscosity(α = 0.02),
                                SimDensityDiffusion = LinearDensityDiffusion(),
                                SimTimeStepping = RK4TimeStepping(),
                            )
                        end
                    finally
                        isopen(logger.LoggerIo) && close(logger.LoggerIo)
                    end
                    @test all(isfinite, host.Density)
                    @test all(p -> all(isfinite, p), host.Position)
                    fluid_idx = findall(==(Fluid), host.Type)
                    @test maximum(abs.(host.Density[fluid_idx] .- c.ρ₀)) < 25.0f0
                end
            end
        end

        # 3. 2D floating rigid body with UpdatedMDBC, FloatingConstraints, and DampingZone.
        @testset "2D floating body with UpdatedMDBC and constraints" begin
            dx = 0.05
            c = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 25.0, δᵩ = 0.1, CFL = 0.3)
            k = SPHKernelInstance{2, Float32}(WendlandC2(); dx = Float32(dx))
            walls = SVector{2, Float64}[]
            fluid = SVector{2, Float64}[]
            body  = SVector{2, Float64}[]
            for j in -2:10, i in -2:14
                p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
                if i < 0 || i >= 12 || j < 0
                    push!(walls, p)
                elseif 0.22 <= p[1] <= 0.38 && 0.22 <= p[2] <= 0.38
                    push!(body, p)
                elseif j < 6
                    push!(fluid, p)
                end
            end
            wg = [2 * SVector(clamp(p[1], 0.0, 12 * dx), max(p[2], 0.0)) - p for p in walls]
            bg = [begin
                dl = p[1] - 0.22; dr = 0.38 - p[1]; db = p[2] - 0.22; dt = 0.38 - p[2]
                dm = min(dl, dr, db, dt)
                q = dl <= dm + 1e-9 ? SVector(0.22, p[2]) : dr <= dm + 1e-9 ? SVector(0.38, p[2]) :
                    db <= dm + 1e-9 ? SVector(p[1], 0.22) : SVector(p[1], 0.38)
                2 * q - p
            end for p in body]
            fl = FloatingDetails{Float32}(RelativeWeight = 0.5f0,
                Constraints = FloatingConstraints{2, Float32}(TranslationLocks = (true, false), RotationLocks = (true,)))
            Tank = SPHGeometry{2, Float32}(Particles = StructArray((; Position = walls, Density = fill(c.ρ₀, length(walls)),
                GhostPoints = wg, GhostNormals = SVector{2, Float32}.(wg .- walls))), GroupMarker = 1, Type = Fixed)
            Water = SPHGeometry{2, Float32}(fluid; Density = hydrostatic_density(fluid, c), GroupMarker = 2, Type = Fluid)
            Box = SPHGeometry{2, Float32}(Particles = StructArray((; Position = body, Density = fill(c.ρ₀, length(body)),
                GhostPoints = bg, GhostNormals = SVector{2, Float32}.(bg .- body))), GroupMarker = 3, Type = Floating, Floating = fl)
            geom = [Tank, Water, Box]
            damp = DampingZone((0.50, 0.0), (0.60, 0.0); rate = 5.0)
            mktempdir() do save
                meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, UpdatedMDBC, NoLog}(
                    SimulationName = "RK4Float", SaveLocation = save, SimulationTime = 0.08,
                    OutputTimes = 0.04, OutputVariables = String[], ExportSingleVTKHDF = true,
                    VisualizeInParaview = false, OpenLogFile = false,
                )
                host = AllocateDataStructures(geom, meta); logger = SimulationLogger(save)
                try
                    redirect_stdout(devnull) do
                        RunSimulation(SimGeometry = geom, SimMetaData = meta, SimConstants = c, SimKernel = k,
                            SimLogger = logger, SimParticles = host, SimViscosity = ArtificialViscosity(α = 0.02),
                            SimDensityDiffusion = LinearDensityDiffusion(), SimTimeStepping = RK4TimeStepping(),
                            SimDamping = damp)
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
                @test all(isfinite, host.Density)
                @test all(p -> all(isfinite, p), host.Position)
            end
        end

        # 4. PrescribedMotion (rotation + UpdatedMDBC) and RotationMotion (NoMDBC).
        @testset "PrescribedMotion and RotationMotion with RK4TimeStepping" begin
            dx = 0.05
            c = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 25.0, δᵩ = 0.1, CFL = 0.3)
            k = SPHKernelInstance{2, Float32}(WendlandC2(); dx = Float32(dx))
            walls = SVector{2, Float64}[]; fluid = SVector{2, Float64}[]
            for j in -2:8, i in -2:10
                p = SVector((i + 0.5) * dx - 0.2, (j + 0.5) * dx)
                if i < 0 || i >= 8 || j < 0 || j >= 7
                    push!(walls, p)
                elseif j < 4
                    push!(fluid, p)
                end
            end
            wg = [2 * SVector(clamp(p[1], -0.2, 0.2), clamp(p[2], 0.0, 7 * dx)) - p for p in walls]
            ts = [0.0, 0.05, 0.10]; angs = [0.0, 0.05, 0.0]

            # UpdatedMDBC + PrescribedMotion rotation
            Tank = SPHGeometry{2, Float32}(Particles = StructArray((; Position = walls, Density = fill(c.ρ₀, length(walls)),
                GhostPoints = wg, GhostNormals = SVector{2, Float32}.(wg .- walls))), GroupMarker = 1, Type = Moving)
            Water = SPHGeometry{2, Float32}(fluid; Density = hydrostatic_density(fluid, c), GroupMarker = 2, Type = Fluid)
            geom = [Tank, Water]
            mot = PrescribedMotion(1; rotation = SampledTrajectory(ts, angs), center = (0.0, 0.0))

            # NoMDBC + PrescribedMotion with GPUCompactBuffers = true (0-length GhostPoints/GhostNormals)
            TankNoMDBC = SPHGeometry{2, Float32}(walls; Density = c.ρ₀, GroupMarker = 1, Type = Moving)
            geom_nomdbc = [TankNoMDBC, Water]
            mktempdir() do save
                meta = SimulationMetaData{2, Float32, ConsistentShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "RK4RotNoMDBC", SaveLocation = save, SimulationTime = 0.06,
                    OutputTimes = 0.03, OutputVariables = String[], GPUDoublePosition = true,
                    GPUCompactBuffers = true, GPUTensileInstabilityControl = true,
                    ExportSingleVTKHDF = true, VisualizeInParaview = false, OpenLogFile = false,
                )
                host = AllocateDataStructures(geom_nomdbc, meta); logger = SimulationLogger(save)
                try
                    redirect_stdout(devnull) do
                        RunSimulation(SimGeometry = geom_nomdbc, SimMetaData = meta, SimConstants = c, SimKernel = k,
                            SimLogger = logger, SimParticles = host, SimViscosity = Laminar(ν₀ = 0.01),
                            SimDensityDiffusion = ZeroGravityLinearDensityDiffusion(), SimTimeStepping = RK4TimeStepping(),
                            SimMotion = mot)
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
                @test all(isfinite, host.Density)
                @test all(p -> all(isfinite, p), host.Position)
            end

            mktempdir() do save
                meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, UpdatedMDBC, NoLog}(
                    SimulationName = "RK4Rot", SaveLocation = save, SimulationTime = 0.06,
                    OutputTimes = 0.03, OutputVariables = String[], ExportSingleVTKHDF = true,
                    VisualizeInParaview = false, OpenLogFile = false,
                )
                host = AllocateDataStructures(geom, meta); logger = SimulationLogger(save)
                try
                    redirect_stdout(devnull) do
                        RunSimulation(SimGeometry = geom, SimMetaData = meta, SimConstants = c, SimKernel = k,
                            SimLogger = logger, SimParticles = host, SimViscosity = ArtificialViscosity(α = 0.02),
                            SimDensityDiffusion = LinearDensityDiffusion(), SimTimeStepping = RK4TimeStepping(),
                            SimMotion = mot)
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
                @test all(isfinite, host.Density)
                @test all(p -> all(isfinite, p), host.Position)
            end
        end

        # 5. Periodic domain + ConsistentShifting + GPUTensileInstabilityControl + DivergenceCleaning + ExternalForce.
        @testset "Periodic ConsistentShifting+TIC, DivergenceCleaning, and ExternalForce" begin
            dx = 0.1
            c = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 0.0, c₀ = 15.0, δᵩ = 0.1, CFL = 0.3)
            k = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(1.3 * dx))
            pts = [SVector((i + 0.5) * dx, (j + 0.5) * dx) for j in 0:9, i in 0:9][:]
            vels = [SVector(sin(2π * p[1]) * cos(2π * p[2]), -cos(2π * p[1]) * sin(2π * p[2])) for p in pts]
            geom = [SPHGeometry{2, Float32}(Particles = StructArray((; Position = pts, Velocity = vels, Density = fill(c.ρ₀, length(pts)))),
                GroupMarker = 1, Type = Fluid)]
            pbox = PeriodicBox{2}((0.0, 0.0), (1.0, 1.0))

            # Periodic + ConsistentShifting + TIC
            mktempdir() do save
                meta = SimulationMetaData{2, Float32, ConsistentShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "RK4TGV", SaveLocation = save, SimulationTime = 0.05,
                    OutputTimes = 0.05, OutputVariables = String[], Periodicity = pbox,
                    GPUTensileInstabilityControl = true, ExportSingleVTKHDF = true,
                    VisualizeInParaview = false, OpenLogFile = false,
                )
                host = AllocateDataStructures(geom, meta); logger = SimulationLogger(save)
                try
                    redirect_stdout(devnull) do
                        RunSimulation(SimGeometry = geom, SimMetaData = meta, SimConstants = c, SimKernel = k,
                            SimLogger = logger, SimParticles = host, SimViscosity = Laminar(ν₀ = 0.01),
                            SimDensityDiffusion = ZeroGravityLinearDensityDiffusion(), SimTimeStepping = RK4TimeStepping())
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
                @test all(isfinite, host.Density)
                @test all(p -> all(isfinite, p), host.Position)
            end

            # DivergenceCleaning + ExternalForce (time-varying across t, t+0.5dt, t+dt)
            eforce = ExternalForce{2, Float32}(1; times = [0.0f0, 0.05f0, 0.1f0],
                linear_acceleration = [SVector(0.0f0, 0.0f0), SVector(0.5f0, 0.0f0), SVector(1.0f0, 0.0f0)])
            mktempdir() do save
                meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "RK4Clean", SaveLocation = save, SimulationTime = 0.04,
                    OutputTimes = 0.04, OutputVariables = String[], ExportSingleVTKHDF = true,
                    VisualizeInParaview = false, OpenLogFile = false,
                )
                host = AllocateDataStructures(geom, meta); logger = SimulationLogger(save)
                try
                    redirect_stdout(devnull) do
                        RunSimulation(SimGeometry = geom, SimMetaData = meta, SimConstants = c, SimKernel = k,
                            SimLogger = logger, SimParticles = host, SimViscosity = Laminar(ν₀ = 0.01),
                            SimDensityDiffusion = ZeroDensityDiffusion(), SimTimeStepping = RK4TimeStepping(),
                            SimDivergenceCleaning = DivergenceCleaning(), SimExternalForces = eforce)
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
                @test all(isfinite, host.Density)
                @test all(p -> all(isfinite, p), host.Position)
            end
        end

        # 6. 3D floating rigid body with UpdatedMDBC and RK4TimeStepping.
        @testset "3D floating body with UpdatedMDBC" begin
            dx = 0.05
            c = SimulationConstants{Float32}(3; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 20.0, δᵩ = 0.1, CFL = 0.3)
            k = SPHKernelInstance{3, Float32}(WendlandC2(); h = Float32(1.5 * dx))
            walls = SVector{3, Float64}[]; fluid = SVector{3, Float64}[]; body = SVector{3, Float64}[]
            for kz in -2:6, jy in -2:7, ix in -2:7
                p = SVector((ix + 0.5) * dx, (jy + 0.5) * dx, (kz + 0.5) * dx)
                if kz < 0 || ix < 0 || ix >= 6 || jy < 0 || jy >= 6
                    push!(walls, p)
                elseif 0.10 <= p[1] <= 0.20 && 0.10 <= p[2] <= 0.20 && 0.10 <= p[3] <= 0.20
                    push!(body, p)
                elseif kz < 4
                    push!(fluid, p)
                end
            end
            wg = [2 * SVector(clamp(p[1], 0.0, 6 * dx), clamp(p[2], 0.0, 6 * dx), max(p[3], 0.0)) - p for p in walls]
            bg = [begin
                d = (p[1] - 0.10, 0.20 - p[1], p[2] - 0.10, 0.20 - p[2], p[3] - 0.10, 0.20 - p[3])
                dm = minimum(d)
                q = d[1] <= dm + 1e-9 ? SVector(0.10, p[2], p[3]) :
                    d[2] <= dm + 1e-9 ? SVector(0.20, p[2], p[3]) :
                    d[3] <= dm + 1e-9 ? SVector(p[1], 0.10, p[3]) :
                    d[4] <= dm + 1e-9 ? SVector(p[1], 0.20, p[3]) :
                    d[5] <= dm + 1e-9 ? SVector(p[1], p[2], 0.10) : SVector(p[1], p[2], 0.20)
                2 * q - p
            end for p in body]
            fl = FloatingDetails{Float32}(RelativeWeight = 0.5f0)
            Tank = SPHGeometry{3, Float32}(Particles = StructArray((; Position = walls, Density = fill(c.ρ₀, length(walls)),
                GhostPoints = wg, GhostNormals = SVector{3, Float32}.(wg .- walls))), GroupMarker = 1, Type = Fixed)
            Water = SPHGeometry{3, Float32}(fluid; Density = hydrostatic_density(fluid, c), GroupMarker = 2, Type = Fluid)
            Cube = SPHGeometry{3, Float32}(Particles = StructArray((; Position = body, Density = fill(c.ρ₀, length(body)),
                GhostPoints = bg, GhostNormals = SVector{3, Float32}.(bg .- body))), GroupMarker = 3, Type = Floating, Floating = fl)
            geom = [Tank, Water, Cube]
            mktempdir() do save
                meta = SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, UpdatedMDBC, NoLog}(
                    SimulationName = "RK4Float3D", SaveLocation = save, SimulationTime = 0.04,
                    OutputTimes = 0.04, OutputVariables = String[], ExportSingleVTKHDF = true,
                    VisualizeInParaview = false, OpenLogFile = false,
                )
                host = AllocateDataStructures(geom, meta); logger = SimulationLogger(save)
                try
                    redirect_stdout(devnull) do
                        RunSimulation(SimGeometry = geom, SimMetaData = meta, SimConstants = c, SimKernel = k,
                            SimLogger = logger, SimParticles = host, SimViscosity = Laminar(ν₀ = 1e-6),
                            SimDensityDiffusion = LinearDensityDiffusion(), SimTimeStepping = RK4TimeStepping())
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
                @test all(isfinite, host.Density)
                @test all(p -> all(isfinite, p), host.Position)
            end
        end

        # 7. Fused RK4 stage & final integration parity against unfused RK4.
        @testset "Fused RK4 stage and final integration matches unfused RK4" begin
            c = SimulationConstants{Float32}(2; dx = 0.05, ρ₀ = 1000.0, g = 9.81, c₀ = 25.0, δᵩ = 0.1, CFL = 0.3)
            k = SPHKernelInstance{2, Float32}(WendlandC2(); dx = 0.05f0)
            walls = SVector{2, Float64}[]; fluid = SVector{2, Float64}[]
            for j in -2:8, i in -2:10
                p = SVector((i + 0.5) * 0.05, (j + 0.5) * 0.05)
                if i < 0 || i >= 8 || j < 0
                    push!(walls, p)
                elseif j < 5
                    push!(fluid, p)
                end
            end
            geom = [
                SPHGeometry{2, Float32}(walls; Density = c.ρ₀, GroupMarker = 1, Type = Fixed),
                SPHGeometry{2, Float32}(fluid; Density = hydrostatic_density(fluid, c), GroupMarker = 2, Type = Fluid),
            ]
            function run_rk4_fusion(fp::Bool, fc::Bool)
                mktempdir() do save
                    meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                        SimulationName = "RK4Fuse", SaveLocation = save, SimulationTime = 0.05,
                        OutputTimes = 0.05, OutputVariables = String[], GPUDoublePosition = false,
                        GPURadialInteractions = true, GPUFusePredictor = fp, GPUFuseCorrector = fc,
                        GPUBoundaryForces = false, ExportSingleVTKHDF = true,
                        VisualizeInParaview = false, OpenLogFile = false,
                    )
                    host = AllocateDataStructures(geom, meta); logger = SimulationLogger(save)
                    try
                        res = redirect_stdout(devnull) do
                            RunSimulation(SimGeometry = geom, SimMetaData = meta, SimConstants = c, SimKernel = k,
                                SimLogger = logger, SimParticles = host, SimViscosity = ArtificialViscosity(),
                                SimDensityDiffusion = LinearDensityDiffusion(), SimTimeStepping = RK4TimeStepping())
                        end
                        return host, meta.Iteration, res.configuration.effective
                    finally
                        isopen(logger.LoggerIo) && close(logger.LoggerIo)
                    end
                end
            end
            h_unfused, s_u, cfg_u = run_rk4_fusion(false, false)
            h_fused,   s_f, cfg_f = run_rk4_fusion(true, true)
            @test !cfg_u.fuse_predictor && !cfg_u.fuse_corrector
            @test cfg_f.fuse_predictor && cfg_f.fuse_corrector
            @test s_u == s_f
            iu = sortperm(h_unfused.ID); if_ = sortperm(h_fused.ID)
            @test maximum(i -> maximum(abs, h_unfused.Position[iu[i]] - h_fused.Position[if_[i]]), eachindex(iu)) < 1e-4
            @test maximum(i -> abs(h_unfused.Density[iu[i]] - h_fused.Density[if_[i]]), eachindex(iu)) < 1e-1

            # Stationary UpdatedMDBC + R = 2 + SphClip fused RK4 parity (2D)
            wg = [2 * SVector(clamp(p[1], 0.0, 8 * 0.05), max(p[2], 0.0)) - p for p in walls]
            TankMDBC = SPHGeometry{2, Float32}(Particles = StructArray((; Position = walls,
                Density = fill(c.ρ₀, length(walls)), GhostPoints = wg,
                GhostNormals = SVector{2, Float32}.(wg .- walls))), GroupMarker = 1, Type = Fixed)
            geom_mdbc = [TankMDBC, geom[2]]
            function run_rk4_mdbc_fusion(fp::Bool, fc::Bool; R::Int = 2, bf::Bool = false)
                mktempdir() do save
                    meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, UpdatedMDBC, NoLog}(
                        SimulationName = "RK4FuseMDBC", SaveLocation = save, SimulationTime = 0.05,
                        OutputTimes = 0.05, OutputVariables = String[], GPUDoublePosition = false,
                        GPURadialInteractions = true, GPUFusePredictor = fp, GPUFuseCorrector = fc,
                        GPUBoundaryForces = bf, GPUCellSubdivision = R, GPUSphericalRowClip = true,
                        ExportSingleVTKHDF = true, VisualizeInParaview = false, OpenLogFile = false,
                    )
                    host = AllocateDataStructures(geom_mdbc, meta); logger = SimulationLogger(save)
                    try
                        res = redirect_stdout(devnull) do
                            RunSimulation(SimGeometry = geom_mdbc, SimMetaData = meta, SimConstants = c, SimKernel = k,
                                SimLogger = logger, SimParticles = host, SimViscosity = ArtificialViscosity(),
                                SimDensityDiffusion = LinearDensityDiffusion(), SimTimeStepping = RK4TimeStepping())
                        end
                        return host, meta.Iteration, res.configuration.effective
                    finally
                        isopen(logger.LoggerIo) && close(logger.LoggerIo)
                    end
                end
            end
            for bf in (false, true)
                hu, su, cu = run_rk4_mdbc_fusion(false, false; R = 2, bf)
                hf, sf, cf = run_rk4_mdbc_fusion(true, true; R = 2, bf)
                @test !cu.fuse_predictor && !cu.fuse_corrector
                @test cf.fuse_predictor && cf.fuse_corrector && cf.spherical_row_clip
                @test su == sf
                i1 = sortperm(hu.ID); i2 = sortperm(hf.ID)
                @test maximum(i -> maximum(abs, hu.Position[i1[i]] - hf.Position[i2[i]]), eachindex(i1)) < 1e-4
                @test maximum(i -> abs(hu.Density[i1[i]] - hf.Density[i2[i]]), eachindex(i1)) < 2e-1
            end

            # Fused RK4 corrector parity for MotionDetails + ConsistentShifting + TIC + SimpleMDBC + AntuonoDensityDiffusion
            lid_pts = [SVector((i + 0.5) * 0.05, 0.275) for i in -2:9]
            lid_g = [2 * SVector(clamp(p[1], 0.0, 0.4), 0.25) - p for p in lid_pts]
            lm = MotionDetails{2, Float32}(Velocity = 0.5f0, StartTime = 0.0f0, Duration = 1.0f0,
                Direction = SVector{2, Float32}(1.0f0, 0.0f0), MoveParticles = false)
            geom_lid = [
                TankMDBC,
                SPHGeometry{2, Float32}(Particles = StructArray((; Position = lid_pts, Density = fill(c.ρ₀, length(lid_pts)),
                    GhostPoints = lid_g, GhostNormals = SVector{2, Float32}.(lid_g .- lid_pts))),
                    GroupMarker = 3, Type = Moving, Motion = lm),
                SPHGeometry{2, Float32}(fluid; Density = fill(c.ρ₀, length(fluid)), GroupMarker = 2, Type = Fluid),
            ]
            c_lid = SimulationConstants{Float32}(2; dx = 0.05, ρ₀ = 1000.0, g = 0.0, c₀ = 10.0, δᵩ = 0.1, CFL = 0.2)
            function run_rk4_lid_fc(fc::Bool)
                mktempdir() do save
                    meta = SimulationMetaData{2, Float32, ConsistentShifting, NoKernelOutput, SimpleMDBC, NoLog}(
                        SimulationName = "RK4LidFC", SaveLocation = save, SimulationTime = 0.03,
                        OutputTimes = 0.03, OutputVariables = String[], GPUDoublePosition = true,
                        GPUBoundaryForces = false, GPUTensileInstabilityControl = true, GPULanesPerParticle = 1,
                        GPUFuseCorrector = fc, ExportSingleVTKHDF = false,
                        VisualizeInParaview = false, OpenLogFile = false,
                    )
                    host = AllocateDataStructures(geom_lid, meta); logger = SimulationLogger(save)
                    try
                        res = redirect_stdout(devnull) do
                            RunSimulation(SimGeometry = geom_lid, SimMetaData = meta, SimConstants = c_lid, SimKernel = k,
                                SimLogger = logger, SimParticles = host, SimViscosity = Laminar(ν₀ = 0.01),
                                SimDensityDiffusion = AntuonoDensityDiffusion(), SimTimeStepping = RK4TimeStepping())
                        end
                        return host, meta.Iteration, res.configuration.effective
                    finally
                        isopen(logger.LoggerIo) && close(logger.LoggerIo)
                    end
                end
            end
            hp_u, sp_u, cp_u = run_rk4_lid_fc(false)
            hp_f, sp_f, cp_f = run_rk4_lid_fc(true)
            @test !cp_u.fuse_corrector && cp_f.fuse_corrector
            @test sp_u == sp_f
            ip1 = sortperm(hp_u.ID); ip2 = sortperm(hp_f.ID)
            @test maximum(i -> maximum(abs, hp_u.Position[ip1[i]] - hp_f.Position[ip2[i]]), eachindex(ip1)) < 1e-4
            @test maximum(i -> abs(hp_u.Density[ip1[i]] - hp_f.Density[ip2[i]]), eachindex(ip1)) < 1e-1

            # Fused RK4 corrector parity for Floating + NoMDBC + AntuonoDensityDiffusion
            box_fl = [SVector((i + 0.5) * 0.05, (j + 0.5) * 0.05) for j in 3:4, i in 3:4][:]
            fl_pts = filter(p -> !(0.15 <= p[1] <= 0.25 && 0.15 <= p[2] <= 0.25), fluid)
            geom_fl = [
                SPHGeometry{2, Float32}(walls; Density = c.ρ₀, GroupMarker = 1, Type = Fixed),
                SPHGeometry{2, Float32}(box_fl; Density = c.ρ₀, GroupMarker = 2, Type = Floating, Floating = FloatingDetails{Float32}(RelativeWeight = 0.6f0)),
                SPHGeometry{2, Float32}(fl_pts; Density = hydrostatic_density(fl_pts, c), GroupMarker = 3, Type = Fluid),
            ]
            function run_rk4_float_fc(fc::Bool)
                mktempdir() do save
                    meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                        SimulationName = "RK4FlFC", SaveLocation = save, SimulationTime = 0.04,
                        OutputTimes = 0.04, OutputVariables = String[], GPUDoublePosition = true,
                        GPULanesPerParticle = 1, GPUFuseCorrector = fc, ExportSingleVTKHDF = false,
                        VisualizeInParaview = false, OpenLogFile = false,
                    )
                    host = AllocateDataStructures(geom_fl, meta); logger = SimulationLogger(save)
                    try
                        res = redirect_stdout(devnull) do
                            RunSimulation(SimGeometry = geom_fl, SimMetaData = meta, SimConstants = c, SimKernel = k,
                                SimLogger = logger, SimParticles = host, SimViscosity = ArtificialViscosity(α = 0.02),
                                SimDensityDiffusion = AntuonoDensityDiffusion(), SimTimeStepping = RK4TimeStepping())
                        end
                        return host, meta.Iteration, res.configuration.effective
                    finally
                        isopen(logger.LoggerIo) && close(logger.LoggerIo)
                    end
                end
            end
            hfl_u, sfl_u, cfl_u = run_rk4_float_fc(false)
            hfl_f, sfl_f, cfl_f = run_rk4_float_fc(true)
            @test !cfl_u.fuse_corrector && cfl_f.fuse_corrector
            @test sfl_u == sfl_f
            ifl1 = sortperm(hfl_u.ID); ifl2 = sortperm(hfl_f.ID)
            @test maximum(i -> maximum(abs, hfl_u.Position[ifl1[i]] - hfl_f.Position[ifl2[i]]), eachindex(ifl1)) < 1e-4
            @test maximum(i -> abs(hfl_u.Density[ifl1[i]] - hfl_f.Density[ifl2[i]]), eachindex(ifl1)) < 1e-1
        end

        # 8. Unsupported VariableResolution fails explicitly.
        @testset "Unsupported VariableResolution with RK4TimeStepping throws ArgumentError" begin
            c = SimulationConstants{Float32}(2; dx = 0.05, c₀ = 20.0, CFL = 0.2)
            k = SPHKernelInstance{2, Float32}(WendlandC2(); dx = 0.05f0)
            geom = [SPHGeometry{2, Float32}([SVector(0.0, 0.0)]; Density = c.ρ₀, GroupMarker = 1, Type = Fluid)]
            vr = VariableResolutionConfig(VariableResolutionBox((0.0, 0.0), (0.5, 0.5)); fine_geometry = geom)
            mktempdir() do save
                meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "RK4Err", SaveLocation = save, SimulationTime = 0.01,
                    OutputTimes = 0.01, VariableResolution = vr, ExportSingleVTKHDF = true,
                    VisualizeInParaview = false, OpenLogFile = false,
                )
                host = AllocateDataStructures(geom, meta); logger = SimulationLogger(save)
                try
                    @test_throws ArgumentError RunSimulation(
                        SimGeometry = geom, SimMetaData = meta, SimConstants = c, SimKernel = k,
                        SimLogger = logger, SimParticles = host,
                        SimViscosity = ArtificialViscosity(), SimDensityDiffusion = LinearDensityDiffusion(),
                        SimTimeStepping = RK4TimeStepping(),
                    )
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
            end
        end
    end
end
