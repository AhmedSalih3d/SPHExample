# 3D towing-tank open-channel flow past a fixed STL hull using GPU ISPH.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/ISPH/Boat3d.jl
using SPHExampleGPU
using StaticArrays

include(joinpath(@__DIR__, "_ISPHCommon.jl"))
isdefined(@__MODULE__, :boat_setup) || include_example_definitions!(@__MODULE__, "Boat3d.jl")

function run_isph_boat_3d(;
    stl_path = isph_data_dir("current_hull", "principal_hull.stl"),
    dx = 0.01,
    duration = isph_duration(2.0),
    output_interval = 0.01,
    save_location = isph_save_location("boat_3d"),
    visualize::Bool = isph_visualize(false),
    open_log_file::Bool = isph_open_log(false),
    open_live_viewer::Bool = isph_live_viewer(),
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
    metadata.VisualizeInParaview = visualize
    metadata.OpenLogFile = open_log_file

    SimViscosity = ArtificialViscosity(α = 0.02; boundary_factor = 0)
    SimDensityDiffusion = ZeroDensityDiffusion()
    SimTimeStepping = ISPHTimeStepping(
        rtol = 2e-3,
        maxiter = 150,
        free_surface = true,
        free_surface_detection = :kernel_sum,
        density_invariant = false,
        boundary_pressure_bc = :adami,
        preconditioner = :jacobi,
        shifting_strength = 0.2,
        max_shift_fraction = 0.05,
    )

    mkpath(metadata.SaveLocation)
    CleanUpSimulationFolder(metadata.SaveLocation)

    SimLogger = SimulationLogger(metadata.SaveLocation)
    SimParticles = AllocateDataStructures(geometry, metadata)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = metadata.SimulationName * "_ISPH") : nothing

    return try
        RunSimulation(
            SimGeometry = geometry,
            SimMetaData = metadata,
            SimParticles = SimParticles,
            SimConstants = constants,
            SimKernel = kernel,
            SimLogger = SimLogger,
            SimViscosity = SimViscosity,
            SimDensityDiffusion = SimDensityDiffusion,
            SimTimeStepping = SimTimeStepping,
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

if !@isdefined(RUN_ISPH_CASES_LOADER) || !RUN_ISPH_CASES_LOADER
    run_isph_boat_3d()
end
