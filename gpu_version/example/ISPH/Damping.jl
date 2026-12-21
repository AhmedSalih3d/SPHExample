# Planar, angled, box, and cylindrical wave damping (DualSPHysics 20_Damping) using GPU ISPH.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/ISPH/Damping.jl [plane_mdbc|plane|angle|box|cylinder]
using SPHExampleGPU

include(joinpath(@__DIR__, "_ISPHCommon.jl"))
isdefined(@__MODULE__, :damping_case20) || include(joinpath(ISPH_EXAMPLE_DIR, "Damping", "DampingSetup.jl"))

function run_isph_damping_case20(;
    variant::Symbol = :plane_mdbc,
    duration = nothing,
    save_location = isph_save_location("damping_$(variant)"),
    visualize::Bool = isph_visualize(true),
    open_live_viewer::Bool = isph_live_viewer(),
    kwargs...,
)
    default_dur = variant in (:plane_mdbc, :plane) ? 8.0 : 1.5
    eff_duration = duration === nothing ? isph_duration(default_dur) : Float64(duration)
    case = damping_case20(;
        variant = variant,
        duration = eff_duration,
        save_location = save_location,
        visualize = visualize,
        kwargs...,
    )
    (; metadata) = case
    metadata.OutputTimes = min(Float64(metadata.OutputTimes), eff_duration)
    metadata.GPURebuildSkin = 0.04

    mkpath(metadata.SaveLocation)
    CleanUpSimulationFolder(metadata.SaveLocation)
    SavePolygonVTKHDF(
        joinpath(metadata.SaveLocation, metadata.SimulationName * "_Geometry.vtkhdf"),
        case.shapes,
    )

    SimLogger = SimulationLogger(metadata.SaveLocation)
    SimParticles = AllocateDataStructures(case.geometry, metadata)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = metadata.SimulationName * "_ISPH") : nothing
    SimTimeStepping = ISPHTimeStepping(
        rtol = 2e-3,
        maxiter = 120,
        free_surface = true,
        free_surface_detection = :kernel_sum,
        density_invariant = true,
        boundary_pressure_bc = :adami,
        preconditioner = :jacobi,
        shifting_strength = 0.2,
        max_shift_fraction = 0.05,
    )

    return try
        RunSimulation(
            SimGeometry = case.geometry,
            SimMetaData = metadata,
            SimConstants = case.constants,
            SimKernel = case.kernel,
            SimLogger = SimLogger,
            SimParticles = SimParticles,
            SimViscosity = case.viscosity,
            SimDensityDiffusion = ZeroDensityDiffusion(),
            SimTimeStepping = SimTimeStepping,
            SimMotion = case.motion,
            SimDamping = case.damping,
            SimMeasurements = case.measurements,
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
    let args = abspath(PROGRAM_FILE) == abspath(@__FILE__) ? ARGS : String[]
        variant = isempty(args) ? :plane_mdbc : Symbol(args[1])
        run_isph_damping_case20(; variant)
    end
end
