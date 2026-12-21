# 3D towing-tank open-channel flow past a fixed STL hull using improved GPU WCSPH
# (`SalihBC` + `ConservativePressure`, geometry-free normals on the curved STL hull).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/WCSPH/Boat3d.jl
using SPHExampleGPU
using StaticArrays

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))
isdefined(@__MODULE__, :boat_setup) || include_example_definitions!(@__MODULE__, "Boat3d.jl")

function run_wcsph_boat_3d(;
    stl_path = wcsph_data_dir("current_hull", "principal_hull.stl"),
    dx = 0.01,
    duration = wcsph_duration(2.0),
    output_interval = 0.01,
    save_location = wcsph_save_location("boat_3d"),
    visualize::Bool = wcsph_visualize(false),
    open_log_file::Bool = wcsph_open_log(false),
    open_live_viewer::Bool = wcsph_live_viewer(),
    use_graph::Bool = true,
)
    setup = boat_setup(
        stl_path;
        dx = dx,
        duration = duration,
        output_interval = min(output_interval, duration),
        save_location = save_location,
        use_graph = use_graph,
    )
    (; geometry, flow, constants, kernel, metadata) = setup
    SimMetaData = with_salih_bc(metadata; simulation_name = "Boat3D_WCSPH")
    SimMetaData.VisualizeInParaview = visualize
    SimMetaData.OpenLogFile = open_log_file

    SimViscosity = ArtificialViscosity(α = 0.02; boundary_factor = 0)
    SimDensityDiffusion = LinearDensityDiffusion()
    SimTimeStepping = SymplecticTimeStepping()
    SimConservativePressure = wcsph_free_surface_cp()

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(geometry, SimMetaData)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = SimMetaData.SimulationName) : nothing

    return try
        RunSimulation(
            SimGeometry = geometry,
            SimMetaData = SimMetaData,
            SimParticles = SimParticles,
            SimConstants = constants,
            SimKernel = kernel,
            SimLogger = SimLogger,
            SimViscosity = SimViscosity,
            SimDensityDiffusion = SimDensityDiffusion,
            SimTimeStepping = SimTimeStepping,
            SimConservativePressure = SimConservativePressure,
            SimOpenBoundaries = flow,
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
    run_wcsph_boat_3d()
end
