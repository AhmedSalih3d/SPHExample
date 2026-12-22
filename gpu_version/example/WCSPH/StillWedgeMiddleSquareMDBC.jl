# 2D hydrostatic still-water tank with bottom wedge and central square obstacle using
# improved GPU WCSPH (`SalihBC` + `ConservativePressure`, zero GhostPoints/GhostNormals).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/WCSPH/StillWedgeMiddleSquareMDBC.jl
using SPHExampleGPU
using StructArrays
using Meshes

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))
isdefined(@__MODULE__, :still_wedge_2d_polygons) || include_example_definitions!(@__MODULE__, "StillWedgeMDBC.jl")
isdefined(@__MODULE__, :still_wedge_middle_square_polygons) || include_example_definitions!(@__MODULE__, "StillWedgeMiddleSquareMDBC.jl")

function run_wcsph_still_wedge_middle_square(;
    dx = 0.02,
    duration = wcsph_duration(4.0),
    output_interval = 0.01,
    save_location = wcsph_save_location("still_wedge_middle_square_2d"),
    open_paraview::Bool = wcsph_visualize(true),
    open_log_file::Bool = wcsph_open_log(true),
    open_live_viewer::Bool = wcsph_live_viewer(),
)
    Dimensions = 2
    FloatType = Float32

    SimConstants = SimulationConstants{FloatType}(
        dx = dx,
        c₀ = 42.48576250492629,
        δᵩ = 0.1,
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        dx = SimConstants.dx,
    )

    polygons = still_wedge_middle_square_polygons()
    regions = [
        ParticleRegion("Bound", Multi([polygons.tank, polygons.square]), Fixed),
        ParticleRegion("Fluid", polygons.water, Fluid),
    ]
    sampled = sample_particles(regions, SimConstants.dx)
    positions(name) = only(r.positions for r in sampled if r.name == name)
    water_level = maximum(last, positions("Fluid"))

    FixedBoundary = SPHGeometry{Dimensions, FloatType}(
        Particles = particle_struct_array(positions("Bound"), SimConstants.ρ₀),
        GroupMarker = 1,
        Type = Fixed,
    )
    Water = SPHGeometry{Dimensions, FloatType}(
        Particles = StructArray((
            Position = positions("Fluid"),
            Density = hydrostatic_density(positions("Fluid"), SimConstants; water_level),
        )),
        GroupMarker = 2,
        Type = Fluid,
    )
    SimulationGeometry = [FixedBoundary, Water]

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        SalihBC,
        StoreLog,
    }(
        SimulationName = "StillWedgeMiddleSquare_WCSPH",
        SaveLocation = save_location,
        SimulationTime = duration,
        OutputTimes = min(output_interval, duration),
        VisualizeInParaview = open_paraview,
        ExportSingleVTKHDF = true,
        ExportGridCells = true,
        OpenLogFile = open_log_file,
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
    run_wcsph_still_wedge_middle_square()
end
