# 2D floating box in flap-generated nonlinear waves (DualSPHysics 12_FloatingWaves)
# using improved GPU WCSPH (`SalihBC` + `ConservativePressure`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/WCSPH/FloatingWavesFlap2d.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))

function run_wcsph_floating_waves_flap_2d(;
    dx = 0.002,
    duration = wcsph_duration(15.0),
    output_interval = 0.05,
    save_location = wcsph_save_location("floating_waves_flap_2d"),
    open_paraview::Bool = wcsph_visualize(true),
    open_log_file::Bool = wcsph_open_log(true),
    open_live_viewer::Bool = wcsph_live_viewer(),
)
    Dimensions = 2
    FloatType = Float32

    water_depth = 0.4
    flap_height = 0.6
    bed_start = -0.5
    beach_toe = (4.0, 0.0)
    beach_end = (10.0, 0.6)
    box_corner, box_width, box_height = (2.06, 0.37), 0.1, 0.05
    box_relative_density = 0.68

    shoreline = beach_toe[1] + water_depth * (beach_end[1] - beach_toe[1]) / beach_end[2]

    tank = polyline([(bed_start, 0.0), beach_toe, beach_end]; thickness = 3 * dx, side = :right)
    flap = rectangle((-3 * dx, dx), 3 * dx, flap_height - dx)
    box = rectangle(box_corner, box_width, box_height)
    water = polygon([(0.0, 0.0), beach_toe, (shoreline, water_depth), (0.0, water_depth)])

    regions = [
        ParticleRegion("Tank", tank, Fixed; sampling = :conforming),
        ParticleRegion("Flap", flap, Moving),
        ParticleRegion("Box", box, Floating),
        ParticleRegion("Water", water, Fluid),
    ]
    TankParticles, FlapParticles, BoxParticles, WaterParticles = sample_particles(regions, dx)

    water_bottom, water_level = extrema(last, WaterParticles.positions)
    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        c₀ = 15 * sqrt(9.81 * (water_level - water_bottom)),
    )
    density(particles) = hydrostatic_density(particles.positions, SimConstants; water_level)

    Tank = SPHGeometry{Dimensions, FloatType}(TankParticles.positions; Density = density(TankParticles), GroupMarker = 1, Type = Fixed)
    Flap = SPHGeometry{Dimensions, FloatType}(FlapParticles.positions; Density = density(FlapParticles), GroupMarker = 2, Type = Moving)
    Box = SPHGeometry{Dimensions, FloatType}(BoxParticles.positions; Density = density(BoxParticles), GroupMarker = 3, Type = Floating,
        Floating = FloatingDetails{FloatType}(RelativeWeight = box_relative_density))
    Water = SPHGeometry{Dimensions, FloatType}(WaterParticles.positions; Density = density(WaterParticles), GroupMarker = 4, Type = Fluid)
    SimulationGeometry = [Tank, Flap, Box, Water]

    data_dir = wcsph_data_dir("floating_waves")
    FlapMotion = PrescribedMotion(Flap.GroupMarker;
        rotation = load_rotation_trajectory(joinpath(data_dir, "CaseFloatingWavesVal_Flap.dat"); angle_units = :degrees),
        center = (0.0, 0.0),
        axis = (0.0, 0.0, 1.0),
    )

    WaveGauges = MeasurementConfig(
        water_column_probes = [WaterColumnProbe("WG$i", (x, 0.0); radius = dx) for (i, x) in enumerate((1.16, 2.66))],
    )

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        SalihBC,
        StoreLog,
    }(
        SimulationName = "FloatingWavesFlap2D_WCSPH",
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

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(1.2 * sqrt(2) * dx),
    )
    SimViscosity = ArtificialViscosity(α = 0.02)
    SimDensityDiffusion = LinearDensityDiffusion()
    SimTimeStepping = SymplecticTimeStepping()
    SimConservativePressure = wcsph_free_surface_cp()

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)
    SavePolygonVTKHDF(
        joinpath(SimMetaData.SaveLocation, "FloatingWavesFlap2D_Geometry.vtkhdf"),
        (; tank, flap, box, water),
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
            SimMotion = FlapMotion,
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
    run_wcsph_floating_waves_flap_2d()
end
