# Planar, angled, box, and cylindrical wave damping (DualSPHysics 20_Damping)
# using improved GPU WCSPH (`SalihBC` + `ConservativePressure`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/WCSPH/Damping.jl [plane_mdbc|plane|angle|box|cylinder]
using SPHExampleGPU

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))
isdefined(@__MODULE__, :damping_case20) || include(joinpath(WCSPH_EXAMPLE_DIR, "Damping", "DampingSetup.jl"))

function run_wcsph_damping_case20(;
    variant::Symbol = :plane_mdbc,
    duration = nothing,
    save_location = wcsph_save_location("damping_$(variant)"),
    visualize::Bool = wcsph_visualize(true),
    open_live_viewer::Bool = wcsph_live_viewer(),
    kwargs...,
)
    default_dur = variant in (:plane_mdbc, :plane) ? 8.0 : 1.5
    eff_duration = duration === nothing ? wcsph_duration(default_dur) : Float64(duration)
    case = damping_case20(;
        variant = variant,
        duration = eff_duration,
        save_location = save_location,
        visualize = visualize,
        kwargs...,
    )
    SimMetaData = with_salih_bc(case.metadata)
    SimMetaData.OutputTimes = min(Float64(SimMetaData.OutputTimes), eff_duration)

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)
    SavePolygonVTKHDF(
        joinpath(SimMetaData.SaveLocation, SimMetaData.SimulationName * "_Geometry.vtkhdf"),
        case.shapes,
    )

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

if !@isdefined(RUN_WCSPH_CASES_LOADER) || !RUN_WCSPH_CASES_LOADER
    let args = abspath(PROGRAM_FILE) == abspath(@__FILE__) ? ARGS : String[]
        variant = isempty(args) ? :plane_mdbc : Symbol(args[1])
        run_wcsph_damping_case20(; variant)
    end
end
