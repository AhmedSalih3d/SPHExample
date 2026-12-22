# Four independent 2D floating cylinders with different relative densities using
# improved GPU WCSPH (`SalihBC` + `ConservativePressure`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/WCSPH/MultipleFloatingCylinders2d.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))

function run_wcsph_multiple_floating_cylinders(;
    dx = 0.05,
    simtime = wcsph_duration(2.0),
    output_interval = 0.04,
    save_location = wcsph_save_location("multiple_floating_cylinders_2d"),
    open_paraview::Bool = wcsph_visualize(true),
    open_log_file::Bool = wcsph_open_log(true),
    open_live_viewer::Bool = wcsph_live_viewer(),
)
    Dimensions = 2
    FloatType = Float32

    depth = 6.0
    radius = 0.6
    relative_weights = [0.7, 1.0, 1.2, 1.5]
    horizontal_positions = [-3.0, -1.0, 1.0, 3.0]

    SimConstants = SimulationConstants{FloatType}(
        dx = dx,
        g = 9.81,
        c₀ = 30 * sqrt(9.81 * 0.8),
        CFL = 0.2,
        δᵩ = 0.1,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(1.2 * sqrt(2) * dx),
    )

    regions = [
        ParticleRegion(
            "Cylinder_$b",
            circle((horizontal_positions[b], depth), radius; segments = 128),
            Floating;
            sampling = :conforming,
        )
        for b in eachindex(relative_weights)
    ]
    push!(
        regions,
        ParticleRegion(
            "Bound",
            polyline([(-5.0, 8.0), (-5.0, 0.0), (5.0, 0.0), (5.0, 8.0)]; thickness = 3 * dx, side = :right),
            Fixed,
        ),
    )
    push!(regions, ParticleRegion("Fluid", rectangle((-5.0, 0.0), 10.0, depth + dx / 2), Fluid))
    sampled = sample_particles(regions, SimConstants.dx)
    water_level = maximum(last, sampled[end].positions)

    SimulationGeometry = [
        SPHGeometry{Dimensions, FloatType}(
            region.positions;
            Density = hydrostatic_density(region.positions, SimConstants; water_level),
            GroupMarker = b,
            Type = regions[b].type,
            Floating = b <= length(relative_weights) ?
                FloatingDetails{FloatType}(RelativeWeight = relative_weights[b], PauseTime = 0.25) :
                nothing,
        )
        for (b, region) in enumerate(sampled)
    ]

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        SalihBC,
        StoreLog,
    }(
        SimulationName = "MultipleFloatingCylinders2D_WCSPH",
        SaveLocation = abspath(save_location),
        SimulationTime = simtime,
        OutputTimes = min(output_interval, simtime),
        ExportSingleVTKHDF = true,
        ExportGridCells = true,
        VisualizeInParaview = open_paraview,
        OpenLogFile = open_log_file,
        GPUDoublePosition = false,
        GPUCacheInteractionFields = true,
        GPUBoundaryForces = false,
        GPUFuseCorrector = true,
        GPUTensileInstabilityControl = false,
    )

    SimViscosity = LaminarSPS(ν₀ = 1e-6)
    SimDensityDiffusion = LinearDensityDiffusion()
    SimTimeStepping = SymplecticTimeStepping()
    SimConservativePressure = wcsph_free_surface_cp()

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = SimMetaData.SimulationName) : nothing

    return try
        RunSimulation(
            SimGeometry = SimulationGeometry,
            SimMetaData = SimMetaData,
            SimConstants = SimConstants,
            SimKernel = SimKernel,
            SimLogger = SimLogger,
            SimParticles = SimParticles,
            SimViscosity = SimViscosity,
            SimDensityDiffusion = SimDensityDiffusion,
            SimTimeStepping = SimTimeStepping,
            SimConservativePressure = SimConservativePressure,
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
    run_wcsph_multiple_floating_cylinders()
end
