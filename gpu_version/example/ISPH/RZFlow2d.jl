# 2D recirculating flow over an L-shaped barrier with UniformFlowZone relaxation using GPU ISPH.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/ISPH/RZFlow2d.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_ISPHCommon.jl"))
isdefined(@__MODULE__, :rz_flow_case) || include(joinpath(ISPH_EXAMPLE_DIR, "RZFlow2d", "FlowSetup.jl"))

function run_isph_rz_flow_2d(;
    dx = 0.005,
    duration = isph_duration(9.0),
    save_location = isph_save_location("rz_flow_2d"),
    visualize::Bool = isph_visualize(true),
    open_live_viewer::Bool = isph_live_viewer(),
)
    case = rz_flow_case(;
        dx = dx,
        duration = duration,
        visualize = visualize,
        save_location = save_location,
    )
    SimMetaData = case.metadata
    SimMetaData.OutputTimes = min(Float64(SimMetaData.OutputTimes), duration)
    SimMetaData.GPURebuildSkin = 0.04

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(case.geometry, SimMetaData)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = SimMetaData.SimulationName * "_ISPH") : nothing
    SimTimeStepping = ISPHTimeStepping(
        rtol = 1.5e-3,
        maxiter = 120,
        free_surface = true,
        free_surface_detection = :geometric,
        density_invariant = true,
        boundary_pressure_bc = :adami,
        preconditioner = :jacobi,
        shifting_strength = 0.2,
        max_shift_fraction = 0.05,
    )

    return try
        RunSimulation(
            SimGeometry = case.geometry,
            SimMetaData = SimMetaData,
            SimConstants = case.constants,
            SimKernel = case.kernel,
            SimLogger = SimLogger,
            SimParticles = SimParticles,
            SimViscosity = case.viscosity,
            SimDensityDiffusion = ZeroDensityDiffusion(),
            SimTimeStepping = SimTimeStepping,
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

if !@isdefined(RUN_ISPH_CASES_LOADER) || !RUN_ISPH_CASES_LOADER
    run_isph_rz_flow_2d()
end
