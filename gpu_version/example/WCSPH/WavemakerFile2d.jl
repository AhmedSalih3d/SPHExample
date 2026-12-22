# 2D CIEMito piston wavemaker flume (DualSPHysics 07_WavemakerFile) using improved GPU WCSPH
# (`SalihBC` + `ConservativePressure`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/WCSPH/WavemakerFile2d.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))

function run_wcsph_wavemaker_file_2d(;
    dx = 0.005,
    duration = wcsph_duration(10.0),
    output_interval = 0.05,
    save_location = wcsph_save_location("wavemaker_file_2d"),
    open_paraview::Bool = wcsph_visualize(true),
    open_log_file::Bool = wcsph_open_log(true),
    open_live_viewer::Bool = wcsph_live_viewer(),
)
    Dimensions = 2
    FloatType = Float32

    water_depth = 0.31
    piston_x, piston_width, piston_height = 1.0, 0.03, 0.55
    bed_start = 0.8
    beach_toe = (4.0, 0.02)
    beach_crest = (6.045, 0.235)
    wall_top = 0.5

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        c₀ = 20 * sqrt(9.81 * water_depth),
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        dx = SimConstants.dx,
    )

    bed = [(bed_start, 0.0), (beach_toe[1], 0.0), beach_toe, beach_crest, (beach_crest[1], wall_top)]
    tank = polyline(bed; thickness = 3 * dx, side = :right)
    piston = rectangle((piston_x, dx), piston_width, piston_height - dx)
    water = polygon([
        (piston_x + piston_width, 0.0),
        bed[2:4]...,
        (beach_crest[1], water_depth),
        (piston_x + piston_width, water_depth),
    ])

    regions = [
        ParticleRegion("Tank", tank, Fixed; sampling = :conforming),
        ParticleRegion("Piston", piston, Moving),
        ParticleRegion("Water", water, Fluid),
    ]
    TankParticles, PistonParticles, WaterParticles = sample_particles(regions, dx)

    FixedBoundary = SPHGeometry{Dimensions, FloatType}(
        TankParticles.positions;
        Density = SimConstants.ρ₀,
        GroupMarker = 1,
        Type = Fixed,
    )
    Piston = SPHGeometry{Dimensions, FloatType}(
        PistonParticles.positions;
        Density = SimConstants.ρ₀,
        GroupMarker = 2,
        Type = Moving,
    )
    Water = SPHGeometry{Dimensions, FloatType}(
        WaterParticles.positions;
        Density = hydrostatic_density(WaterParticles.positions, SimConstants),
        GroupMarker = 3,
        Type = Fluid,
    )
    SimulationGeometry = [FixedBoundary, Piston, Water]

    data_dir = wcsph_data_dir("wavemaker_file")
    signal = [parse.(Float64, split(line)) for line in eachline(joinpath(data_dir, "CaseWavemaker2D_Piston_Movement.dat"))]
    PistonMotion = PrescribedMotion(Piston.GroupMarker;
        translation = SampledTrajectory(first.(signal), [(row[2], 0.0) for row in signal]),
        center = (0.0, 0.0),
    )

    WaveGauges = MeasurementConfig(
        water_column_probes = [
            WaterColumnProbe("WG$i", (x, 0.0); radius = dx)
            for (i, x) in enumerate((1.38, 2.83, 4.12))
        ],
    )

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        SalihBC,
        StoreLog,
    }(
        SimulationName = "WavemakerFile2D_WCSPH",
        SaveLocation = save_location,
        SimulationTime = duration,
        OutputTimes = min(output_interval, duration),
        VisualizeInParaview = open_paraview,
        ExportSingleVTKHDF = true,
        ExportGridCells = true,
        OpenLogFile = open_log_file,
        GPUDoublePosition = false,
        GPUCacheInteractionFields = true,
        GPUBoundaryForces = false,
        GPUFuseCorrector = true,
        GPUTensileInstabilityControl = false,
    )

    SimViscosity = ArtificialViscosity(α = 0.02)
    SimDensityDiffusion = LinearDensityDiffusion()
    SimTimeStepping = SymplecticTimeStepping()
    SimConservativePressure = wcsph_free_surface_cp()

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)
    SavePolygonVTKHDF(
        joinpath(SimMetaData.SaveLocation, "WavemakerFile2D_Geometry.vtkhdf"),
        (; tank, piston, water),
    )

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = SimMetaData.SimulationName) : nothing

    return try
        RunSimulation(
            SimGeometry = SimulationGeometry,
            SimMetaData = SimMetaData,
            SimConstants = SimConstants,
            SimLogger = SimLogger,
            SimParticles = SimParticles,
            SimKernel = SimKernel,
            SimViscosity = SimViscosity,
            SimDensityDiffusion = SimDensityDiffusion,
            SimTimeStepping = SimTimeStepping,
            SimConservativePressure = SimConservativePressure,
            SimMotion = PistonMotion,
            SimMeasurements = WaveGauges,
            SimLiveViewer = SimLiveViewer,
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
        if SimLiveViewer !== nothing && !isinteractive() && !(stdin isa Base.TTY)
            close(SimLiveViewer)
        end
    end
end

if !@isdefined(RUN_WCSPH_CASES_LOADER) || !RUN_WCSPH_CASES_LOADER
    run_wcsph_wavemaker_file_2d()
end
