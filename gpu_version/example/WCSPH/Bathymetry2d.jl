# 2D regular piston waves shoaling over surveyed bathymetry (DualSPHysics 18_Bathymetry)
# using improved GPU WCSPH (`SalihBC` + `ConservativePressure`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/WCSPH/Bathymetry2d.jl
using SPHExampleGPU
using Meshes: Point, PointSet, DelaunayTesselation, tesselate, elements, topology, indices
using Random: Xoshiro

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))

function run_wcsph_bathymetry_2d(;
    dx = 0.2,
    simulation_time = wcsph_duration(30.0),
    output_interval = 0.1,
    save_location = wcsph_save_location("bathymetry_2d"),
    open_paraview::Bool = wcsph_visualize(true),
    open_log_file::Bool = wcsph_open_log(true),
    open_live_viewer::Bool = wcsph_live_viewer(),
)
    Dimensions = 2
    FloatType = Float32

    survey = map(Iterators.filter(!isempty ∘ strip, eachline(wcsph_data_dir("bathymetry", "Bathymetry.xyz")))) do line
        x, y, z = parse.(Float64, split(line))
        (x - 439998.30, y - 1148505.00, 1.8 * z)
    end
    filter!(((x, y, _),) -> 170 <= x <= 280 && 20 <= y <= 90, survey)

    triangulation = tesselate(PointSet([Point(x, y) for (x, y, _) in survey]), DelaunayTesselation(Xoshiro(0)))
    triangles = [indices(c) for c in elements(topology(triangulation))]
    function survey_height(x, y)
        for (i₁, i₂, i₃) in triangles
            (x₁, y₁, z₁), (x₂, y₂, z₂), (x₃, y₃, z₃) = survey[i₁], survey[i₂], survey[i₃]
            area = (y₂ - y₃) * (x₁ - x₃) + (x₃ - x₂) * (y₁ - y₃)
            w₁ = ((y₂ - y₃) * (x - x₃) + (x₃ - x₂) * (y - y₃)) / area
            w₂ = ((y₃ - y₁) * (x - x₃) + (x₁ - x₃) * (y - y₃)) / area
            w₃ = 1 - w₁ - w₂
            min(w₁, w₂, w₃) >= -1e-12 && return w₁ * z₁ + w₂ * z₂ + w₃ * z₃
        end
        throw(ArgumentError("($x, $y) lies outside the survey"))
    end

    section_y = 32.0 + 30.0
    nodes = [(182.0, 15.0); (190.0, 15.0); [(x, survey_height(x, section_y)) for x in 200.0:2.0:260.0]; (280.0, 28.0)]
    bed = [(x - 185, z - 21) for (x, z) in nodes]
    function bed_height(x)
        i = clamp(findlast(node -> first(node) <= x, bed), 1, length(bed) - 1)
        (x₁, z₁), (x₂, z₂) = bed[i], bed[i + 1]
        return z₁ + (x - x₁) * (z₂ - z₁) / (x₂ - x₁)
    end

    still_water_level = 0.0
    piston_face = 0.8
    piston_top = 6.0
    shore_node = findfirst(node -> last(node) >= still_water_level, bed)
    (x_wet, z_wet), (x_dry, z_dry) = bed[shore_node - 1], bed[shore_node]
    shoreline = x_wet + (still_water_level - z_wet) * (x_dry - x_wet) / (z_dry - z_wet)

    tank = polyline(bed; thickness = 3 * dx, side = :right)
    piston = rectangle((piston_face - 3 * dx, bed_height(piston_face) + dx), 3 * dx, piston_top - bed_height(piston_face) - 2 * dx)
    water = polygon([(piston_face, bed_height(piston_face));
                     [node for node in bed if piston_face < first(node) < shoreline];
                     (shoreline, still_water_level);
                     (piston_face, still_water_level)])

    regions = [
        ParticleRegion("Tank", tank, Fixed; sampling = :conforming),
        ParticleRegion("Piston", piston, Moving),
        ParticleRegion("Water", water, Fluid),
    ]
    TankParticles, PistonParticles, WaterParticles = sample_particles(regions, dx)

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
    Water = SPHGeometry{Dimensions, FloatType}(WaterParticles.positions;
        Density = density(WaterParticles),
        GroupMarker = 3,
        Type = Fluid,
    )
    SimulationGeometry = [Tank, Piston, Water]

    g, d, H, T = 9.81, 5.5, 1.5, 4.0
    gain = 1.1
    ω = 2π / T
    k = ω^2 / g
    for _ in 1:50
        k -= (g * k * tanh(k * d) - ω^2) / (g * tanh(k * d) + g * k * d * sech(k * d)^2)
    end
    m₁ = 2 * sinh(k * d)^2 / (sinh(k * d) * cosh(k * d) + k * d)
    a₁ = gain * H / m₁ / 2
    a₂ = H^2 / (32 * d) * (3 * cosh(k * d) / sinh(k * d)^3 - 2 / m₁)

    ramp(t) = (s = min(t / T, 1.0); s^2 * (6 - 8 * s + 3 * s^2))
    ramp′(t) = (s = min(t / T, 1.0); 12 * s * (1 - s)^2 / T)
    stroke(t) = a₁ * sin(ω * t) + a₂ * sin(2 * ω * t)
    stroke′(t) = a₁ * ω * cos(ω * t) + 2 * a₂ * ω * cos(2 * ω * t)
    times = range(0.0, simulation_time + T; step = T / 200)
    PistonMotion = PrescribedMotion(Piston.GroupMarker;
        translation = SampledTrajectory(
            times,
            [(ramp(t) * stroke(t), 0.0) for t in times];
            velocities = [(ramp′(t) * stroke(t) + ramp(t) * stroke′(t), 0.0) for t in times],
        ),
        center = (0.0, 0.0),
    )

    WaveGauges = MeasurementConfig(
        water_column_probes = [
            WaterColumnProbe("WG" * lpad(round(Int, x), 2, '0'), (x, bed_height(x)); radius = dx)
            for x in [6.0; 10.0:5.0:75.0]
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
        SimulationName = "Bathymetry2D_WCSPH",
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
        h = FloatType(1.3 * sqrt(2) * dx),
    )
    SimViscosity = ArtificialViscosity(α = 0.02)
    SimDensityDiffusion = LinearDensityDiffusion()
    SimTimeStepping = SymplecticTimeStepping()
    SimConservativePressure = wcsph_free_surface_cp()

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)
    SavePolygonVTKHDF(
        joinpath(SimMetaData.SaveLocation, "Bathymetry2D_Geometry.vtkhdf"),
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
    run_wcsph_bathymetry_2d()
end
