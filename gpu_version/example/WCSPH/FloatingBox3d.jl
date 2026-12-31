# 3D floating box in a periodic wave tank (DualSPHysics 11_Floating) using improved GPU WCSPH
# (`SalihBC` + `ConservativePressure`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/WCSPH/FloatingBox3d.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))

function run_wcsph_floating_box_3d(;
    dx = 0.1,
    duration = wcsph_duration(10.0),
    output_interval = 0.1,
    save_location = wcsph_save_location("floating_box_3d"),
    open_paraview::Bool = wcsph_visualize(true),
    open_log_file::Bool = wcsph_open_log(true),
    open_live_viewer::Bool = wcsph_live_viewer(),
)
    Dimensions = 3
    FloatType = Float32

    tank_length, tank_width, tank_height = 16.0, 6.0, 6.0
    water_height = 4.0
    piston_x, piston_thickness, piston_height = 0.7, 0.3, 5.0
    # Under zero-gap SalihBC, the 2 m box displaces its true particle volume (~9.26 m^3 at dx=0.1);
    # 6_000 kg (RelativeWeight ≈ 0.65) floats physically, whereas DualSPHysics' 10_000 kg (RW ≈ 1.08)
    # only hung above the bed due to DBC's artificial boundary gap.
    box_corner, box_size, box_mass = (10.0, 2.0, 3.0), 2.0, 6_000.0

    y_min, y_max = -dx / 2, tank_width - dx / 2
    plan(x, extent) = rectangle((x, y_min), extent, tank_width)

    bed = prism(plan(0.0, tank_length + 3 * dx), -3 * dx, 0.0)
    wall = prism(plan(tank_length, 3 * dx), -3 * dx, tank_height)
    piston = prism(plan(piston_x, piston_thickness), dx, piston_height)
    box = prism(rectangle(box_corner[1:2], box_size, box_size), box_corner[3], box_corner[3] + box_size)
    water = prism(plan(piston_x + piston_thickness, tank_length - piston_x - piston_thickness), 0.0, water_height)

    regions = [
        ParticleRegion("Tank", (bed, wall), Fixed),
        ParticleRegion("Piston", piston, Moving),
        ParticleRegion("Box", box, Floating),
        ParticleRegion("Water", water, Fluid),
    ]
    TankParticles, PistonParticles, BoxParticles, WaterParticles = sample_particles(regions, dx)

    water_bottom, water_level = extrema(last, WaterParticles.positions)
    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        c₀ = 20 * sqrt(9.81 * (water_level - water_bottom)),
    )
    density(particles) = hydrostatic_density(particles.positions, SimConstants; water_level)

    Tank = SPHGeometry{Dimensions, FloatType}(TankParticles.positions;
        Density = density(TankParticles),
        GroupMarker = 1,
        Type = Fixed,
    )
    Piston = SPHGeometry{Dimensions, FloatType}(PistonParticles.positions;
        Density = density(PistonParticles),
        GroupMarker = 2,
        Type = Moving,
    )
    Box = SPHGeometry{Dimensions, FloatType}(BoxParticles.positions;
        Density = density(BoxParticles),
        GroupMarker = 3,
        Type = Floating,
        Floating = FloatingDetails{FloatType}(RelativeWeight = box_mass / (SimConstants.m₀ * length(BoxParticles.positions))),
    )
    Water = SPHGeometry{Dimensions, FloatType}(WaterParticles.positions;
        Density = density(WaterParticles),
        GroupMarker = 4,
        Type = Fluid,
    )
    SimulationGeometry = [Tank, Piston, Box, Water]

    PistonMotion = PrescribedMotion(Piston.GroupMarker;
        translation = MotionSequence([SinusoidalSegment(50.0; amplitude = (0.5, 0.0, 0.0), frequency = (0.3, 0.0, 0.0))]),
        center = (0.0, 0.0, 0.0),
    )

    WaveGauges = MeasurementConfig(
        water_column_probes = [WaterColumnProbe("WG$i", (x, 1.0, 0.0); radius = dx) for (i, x) in enumerate((6.0, 14.0))],
    )

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        SalihBC,
        StoreLog,
    }(
        SimulationName = "FloatingBox3D_WCSPH",
        SaveLocation = save_location,
        SimulationTime = duration,
        OutputTimes = min(output_interval, duration),
        VisualizeInParaview = open_paraview,
        ExportSingleVTKHDF = true,
        ExportGridCells = false,
        OpenLogFile = open_log_file,
        Periodicity = PeriodicBoundary{Dimensions}(2; min = y_min, max = y_max),
        GPUDoublePosition = false,
        GPUCacheInteractionFields = false,
        GPUBoundaryForces = false,
        GPUFuseCorrector = true,
        GPUTensileInstabilityControl = false,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(sqrt(3) * dx),
    )
    SimViscosity = ArtificialViscosity(α = 0.02)
    SimDensityDiffusion = LinearDensityDiffusion()
    SimTimeStepping = SymplecticTimeStepping()
    SimConservativePressure = wcsph_free_surface_cp()

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)
    SavePolygonVTKHDF(
        joinpath(SimMetaData.SaveLocation, "FloatingBox3D_Geometry.vtkhdf"),
        (; bed, wall, piston, box, water),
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
    run_wcsph_floating_box_3d()
end
