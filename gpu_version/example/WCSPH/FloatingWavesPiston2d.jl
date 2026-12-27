# 2D floating box in regular piston waves (Ren et al. 2015 benchmark; physical flume
# geometry aligned with Domínguez et al. 2019 & Roenby et al. 2024: 4 m piston-to-box
# spacing, flat tank with 2λ damping zone, 1-period ramp, Perspex-shell box inertia)
# using improved GPU WCSPH (`SalihBC` + `ConservativePressure`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/WCSPH/FloatingWavesPiston2d.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))

function run_wcsph_floating_waves_piston_2d(;
    dx = 0.005,
    simulation_time = wcsph_duration(15.0),
    output_interval = 0.05,
    save_location = wcsph_save_location("floating_waves_piston_2d"),
    open_paraview::Bool = wcsph_visualize(true),
    open_log_file::Bool = wcsph_open_log(true),
    open_live_viewer::Bool = wcsph_live_viewer(),
)
    Dimensions = 2
    FloatType = Float32

    water_depth = 0.4
    bed_start = -0.25
    piston_x = 0.0
    tank_length = 12.0
    tank_top = 0.8
    damping_start = 8.0
    box_width, box_height = 0.3, 0.2
    box_center = (piston_x + 4.0, water_depth)
    box_corner = (box_center[1] - 0.5 * box_width, box_center[2] - 0.5 * box_height)
    box_relative_density = 0.5
    wave_height, wave_period = 0.1, 1.2

    # 4 * dx thickness (5 layers) to fully contain H = 2h = 4.0 * dx.
    tank = polyline([(bed_start, 0.0), (tank_length, 0.0), (tank_length, tank_top)]; thickness = 4 * dx, side = :right)
    piston = rectangle((piston_x - 4 * dx, dx), 4 * dx, tank_top - dx)
    box = rectangle(box_corner, box_width, box_height)
    water = rectangle((piston_x, 0.0), tank_length - piston_x, water_depth)

    regions = [
        ParticleRegion("Tank", tank, Fixed; sampling = :conforming),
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

    # Match exact physical box line mass M = ρ_box * W * H and Roenby et al. (2024)
    # Perspex-shell (8 mm, 1180 kg/m³) + granular-core inertia I = 0.151 kg·m² / 0.40 m.
    exact_line_mass = box_relative_density * Float64(SimConstants.ρ₀) * box_width * box_height
    exact_line_inertia = 0.151 / 0.40

    Tank = SPHGeometry{Dimensions, FloatType}(TankParticles.positions; Density = density(TankParticles), GroupMarker = 1, Type = Fixed)
    Piston = SPHGeometry{Dimensions, FloatType}(PistonParticles.positions; Density = density(PistonParticles), GroupMarker = 2, Type = Moving)
    Box = SPHGeometry{Dimensions, FloatType}(BoxParticles.positions; Density = density(BoxParticles), GroupMarker = 3, Type = Floating,
        Floating = FloatingDetails{FloatType}(
            RelativeWeight = exact_line_mass / (Float64(SimConstants.m₀) * length(BoxParticles.positions)),
            Center = box_center,
            Inertia = exact_line_inertia,
        ))
    Water = SPHGeometry{Dimensions, FloatType}(WaterParticles.positions; Density = density(WaterParticles), GroupMarker = 4, Type = Fluid)
    SimulationGeometry = [Tank, Piston, Box, Water]

    # Second-order Madsen (1971) piston wavemaker with a 1-period smooth startup ramp.
    piston_traj = piston_wave_trajectory(;
        height = wave_height,
        period = wave_period,
        depth = water_depth,
        duration = simulation_time + 2 * wave_period,
        gravity = 9.81,
        start = 0.0,
        ramp = wave_period,
        order = 2,
        direction = (1.0, 0.0),
    )
    PistonMotion = PrescribedMotion(Piston.GroupMarker;
        translation = piston_traj,
        center = (0.0, 0.0),
    )
    Damping = DampingZone((damping_start, 0.0), (tank_length, 0.0); overlimit = 1.0, rate = 10.0)

    WaveGauges = MeasurementConfig(
        water_column_probes = [WaterColumnProbe("WG1", (piston_x + 2.0, 0.0); radius = 2 * dx)],
    )

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        SalihBC,
        StoreLog,
    }(
        SimulationName = "FloatingWavesPiston2D_WCSPH",
        SaveLocation = save_location,
        SimulationTime = simulation_time,
        OutputTimes = min(output_interval, simulation_time),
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
        h = FloatType(2.0 * dx),
    )
    SimViscosity = LaminarSPS(ν = 1e-6)
    SimDensityDiffusion = AntuonoDensityDiffusion()
    SimTimeStepping = SymplecticTimeStepping()
    SimConservativePressure = wcsph_free_surface_cp()

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)
    SavePolygonVTKHDF(
        joinpath(SimMetaData.SaveLocation, "FloatingWavesPiston2D_Geometry.vtkhdf"),
        (; tank, piston, box, water),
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
            SimDamping = Damping,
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
    run_wcsph_floating_waves_piston_2d()
end
