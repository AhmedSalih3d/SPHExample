# 2D floating box in regular piston waves (DualSPHysics CaseFloatingWavesVal2)
# using improved GPU WCSPH (`SalihBC` + `ConservativePressure`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/WCSPH/FloatingWavesPiston2d.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))

function run_wcsph_floating_waves_piston_2d(;
    dx = 0.005,
    simulation_time = wcsph_duration(13.5),
    output_interval = 0.05,
    save_location = wcsph_save_location("floating_waves_piston_2d"),
    open_paraview::Bool = wcsph_visualize(true),
    open_log_file::Bool = wcsph_open_log(true),
    open_live_viewer::Bool = wcsph_live_viewer(),
)
    Dimensions = 2
    FloatType = Float32

    water_depth = 0.4
    piston_x = 0.205
    beach_toe = (5.0, 0.0)
    beach_slope = 1.8 / 7.0
    tank_top = 0.75
    box_corner, box_width, box_height = (1.85, 0.3), 0.3, 0.2
    box_relative_density = 0.5
    wave_height, wave_period = 0.1, 1.2

    beach_end = (beach_toe[1] + tank_top / beach_slope, tank_top)
    shoreline = beach_toe[1] + water_depth / beach_slope

    # 4 * dx thickness (5 layers) to fully contain H = 2h = 4.0 * dx.
    tank = polyline([(0.0, 0.0), beach_toe, beach_end]; thickness = 4 * dx, side = :right)
    piston = rectangle((piston_x - 4 * dx, dx), 4 * dx, tank_top - dx)
    box = rectangle(box_corner, box_width, box_height)
    water = polygon([(piston_x, 0.0), beach_toe, (shoreline, water_depth), (piston_x, water_depth)])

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

    # Match exact physical box line mass M = ρ_box * W * H and solid-block inertia I = M (W² + H²) / 12
    # regardless of inclusive-endpoint particle count on the sampled lattice.
    exact_line_mass = box_relative_density * Float64(SimConstants.ρ₀) * box_width * box_height
    exact_line_inertia = exact_line_mass * (box_width^2 + box_height^2) / 12.0
    box_center = (box_corner[1] + 0.5 * box_width, box_corner[2] + 0.5 * box_height)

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

    g, d, H = 9.81, water_depth, wave_height
    ω = 2π / wave_period
    k = ω^2 / g
    for _ in 1:50
        k -= (g * k * tanh(k * d) - ω^2) / (g * tanh(k * d) + g * k * d * sech(k * d)^2)
    end
    m₁ = 2 * sinh(k * d)^2 / (sinh(k * d) * cosh(k * d) + k * d)
    a₁ = H / m₁ / 2
    a₂ = H^2 / (32 * d) * (3 * cosh(k * d) / sinh(k * d)^3 - 2 / m₁)

    times = range(0.0, simulation_time + wave_period; step = wave_period / 200)
    PistonMotion = PrescribedMotion(Piston.GroupMarker;
        translation = SampledTrajectory(
            times,
            [(a₁ * sin(ω * t) + a₂ * sin(2 * ω * t), 0.0) for t in times];
            velocities = [(a₁ * ω * cos(ω * t) + 2 * a₂ * ω * cos(2 * ω * t), 0.0) for t in times],
        ),
        center = (0.0, 0.0),
    )

    WaveGauges = MeasurementConfig(
        water_column_probes = [WaterColumnProbe("WG1", (1.0, 0.0); radius = dx)],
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
