# 2D open-boundary impinging jet with mDBC plate (DualSPHysics 08_ImpingingJet) using GPU ISPH.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/ISPH/ImpingingJet2d.jl
using SPHExampleGPU
using StaticArrays: SVector

include(joinpath(@__DIR__, "_ISPHCommon.jl"))
isdefined(@__MODULE__, :impinging_jet_setup) || include_example_definitions!(@__MODULE__, "ImpingingJet2d.jl")

function run_isph_impinging_jet(;
    spacing = 0.0005,
    duration = isph_duration(0.1),
    output_interval = 0.0002,
    save_location = isph_save_location("impinging_jet_2d"),
    visualize::Bool = isph_visualize(false),
    open_log_file::Bool = isph_open_log(false),
    open_live_viewer::Bool = isph_live_viewer(),
    use_graph::Bool = true,
)
    (; geometry, flow, metadata, constants, kernel) = impinging_jet_setup(;
        spacing = spacing,
        duration = duration,
        output_interval = min(output_interval, duration),
        save_location = save_location,
        use_graph = use_graph,
    )
    metadata.VisualizeInParaview = visualize
    metadata.OpenLogFile = open_log_file

    SimViscosity = LaminarSPS(ν₀ = 1e-6)
    SimDensityDiffusion = ZeroDensityDiffusion()
    SimTimeStepping = ISPHTimeStepping(
        rtol = 1e-3,
        maxiter = 200,
        free_surface = true,
        free_surface_detection = :kernel_sum,
        free_surface_threshold = 0.75,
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
    run_isph_impinging_jet()
end
