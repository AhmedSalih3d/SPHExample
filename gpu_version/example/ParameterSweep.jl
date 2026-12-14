using SPHExampleGPU

function dam_break_case(alpha, save_dir)
    Dimensions = 2
    FloatType = Float32
    dx = 0.02

    SimConstants = SimulationConstants{FloatType}(
        dx = dx,
        c₀ = 42.48576250492629,
        δᵩ = 0.1,
        CFL = 0.5,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        dx = SimConstants.dx,
    )

    input_dir = joinpath(@__DIR__, "..", "input", "dam_break_2d")
    FixedBoundary = SPHGeometry{Dimensions, FloatType}(
        CSVFile = joinpath(input_dir, "DamBreak2d_Dp0.02_MDBC_Bound_ThreeLayers.csv"),
        GroupMarker = 1,
        Type = Fixed,
    )
    Water = SPHGeometry{Dimensions, FloatType}(
        CSVFile = joinpath(input_dir, "DamBreak2d_Dp0.02_MDBC_Fluid_ThreeLayers.csv"),
        GroupMarker = 2,
        Type = Fluid,
    )
    SimulationGeometry = [FixedBoundary, Water]

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        SimpleMDBC,
        StoreLog,
    }(
        SimulationName = "DamBreak2D_MDBC_Live",
        SaveLocation = save_dir,
        SimulationTime = 0.4,
        OutputTimes = 0.01,
        VisualizeInParaview = false,
        ExportSingleVTKHDF = true,
        ExportGridCells = true,
        OpenLogFile = false,
        GPUCellSubdivision = 1,
        GPUXCellSubdivision = 4,
        GPURadialInteractions = true,
        GPUFuseCorrector = true,
    )

    SimViscosity = ArtificialViscosity(α = alpha)
    SimDensityDiffusion = LinearDensityDiffusion()

    SimLogger = SimulationLogger(save_dir)
    SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)

    try
        RunSimulation(
            SimGeometry = SimulationGeometry,
            SimMetaData = SimMetaData,
            SimConstants = SimConstants,
            SimKernel = SimKernel,
            SimLogger = SimLogger,
            SimParticles = SimParticles,
            SimViscosity = SimViscosity,
            SimDensityDiffusion = SimDensityDiffusion,
            SimTimeStepping = SymplecticTimeStepping(),
            ParticleNormalsPath = joinpath(input_dir, "DamBreak2d_Dp0.02_MDBC_GhostNodes_ThreeLayers.csv"),
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
    end
    return SimMetaData
end

if abspath(PROGRAM_FILE) == @__FILE__
    sweep = run_parameter_sweep(dam_break_case, "α", [0.01, 0.02, 0.05])
    try
        println(sweep.url)
        println("Press Enter to close the sweep viewer.")
        readline()
    finally
        close(sweep.viewer)
    end
end
