# 2D open-boundary impinging jet (DualSPHysics 08_ImpingingJet) using improved GPU WCSPH
# (`SalihBC` + `ConservativePressure`, zero GhostPoints/GhostNormals on the impingement plate).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/WCSPH/ImpingingJet2d.jl
using SPHExampleGPU
using StaticArrays: SVector

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))
isdefined(@__MODULE__, :impinging_jet_setup) || include_example_definitions!(@__MODULE__, "ImpingingJet2d.jl")

function run_wcsph_impinging_jet(;
    spacing = 0.0005,
    duration = wcsph_duration(0.1),
    output_interval = 0.0002,
    save_location = wcsph_save_location("impinging_jet_2d"),
    visualize::Bool = wcsph_visualize(false),
    open_log_file::Bool = wcsph_open_log(false),
    open_live_viewer::Bool = wcsph_live_viewer(),
    use_graph::Bool = true,
)
    (; geometry, flow, metadata, constants, kernel) = impinging_jet_setup(;
        spacing = spacing,
        duration = duration,
        output_interval = min(output_interval, duration),
        save_location = save_location,
        use_graph = use_graph,
    )
    SimMetaData = with_salih_bc(metadata; simulation_name = "ImpingingJet2D_WCSPH")
    SimMetaData.VisualizeInParaview = visualize
    SimMetaData.OpenLogFile = open_log_file

    SimViscosity = LaminarSPS(ν₀ = 1e-6)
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
    run_wcsph_impinging_jet()
end
