# 2D recirculating flow over an L-shaped barrier with UniformFlowZone relaxation
# using improved GPU WCSPH (`SalihBC` + `ConservativePressure`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/WCSPH/RZFlow2d.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))
isdefined(@__MODULE__, :rz_flow_case) || include(joinpath(WCSPH_EXAMPLE_DIR, "RZFlow2d", "FlowSetup.jl"))

function run_wcsph_rz_flow_2d(;
    dx = 0.005,
    duration = wcsph_duration(9.0),
    save_location = wcsph_save_location("rz_flow_2d"),
    visualize::Bool = wcsph_visualize(true),
    open_live_viewer::Bool = wcsph_live_viewer(),
)
    case = rz_flow_case(;
        dx = dx,
        duration = duration,
        visualize = visualize,
        save_location = save_location,
    )
    SimMetaData = with_salih_bc(case.metadata)
    SimMetaData.OutputTimes = min(Float64(SimMetaData.OutputTimes), duration)

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(case.geometry, SimMetaData)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = SimMetaData.SimulationName) : nothing
    SimTimeStepping = SymplecticTimeStepping()
    SimConservativePressure = wcsph_free_surface_cp()

    return try
        RunSimulation(
            SimGeometry = case.geometry,
            SimMetaData = SimMetaData,
            SimConstants = case.constants,
            SimKernel = case.kernel,
            SimLogger = SimLogger,
            SimParticles = SimParticles,
            SimViscosity = case.viscosity,
            SimDensityDiffusion = LinearDensityDiffusion(),
            SimTimeStepping = SimTimeStepping,
            SimConservativePressure = SimConservativePressure,
            SimDamping = case.relaxation,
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
    run_wcsph_rz_flow_2d()
end
