# 2D second-order piston waves with beach or damping zone (DualSPHysics 09_WavesPiston)
# using improved GPU WCSPH (`SalihBC` + `ConservativePressure`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/WCSPH/WavesPiston2d.jl [beach|damping] [regular|irregular]
using SPHExampleGPU

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))
isdefined(@__MODULE__, :waves_piston_case) || include(joinpath(WCSPH_EXAMPLE_DIR, "WavesPiston", "WavesPistonSetup.jl"))

function run_wcsph_waves_piston(;
    termination = :damping,
    waves = :regular,
    dx = 0.02,
    duration = wcsph_duration(30.0),
    output_interval = 0.05,
    save_location = wcsph_save_location("waves_piston_$(termination)_$(waves)"),
    visualize::Bool = wcsph_visualize(true),
    open_live_viewer::Bool = wcsph_live_viewer(),
)
    case = waves_piston_case(;
        termination = termination,
        waves = waves,
        dx = dx,
        duration = duration,
        output_interval = min(output_interval, duration),
        visualize = visualize,
        save_location = save_location,
    )
    SimMetaData = with_salih_bc(case.metadata)
    SimMetaData.GPUUseGraph = true
    SimMetaData.GPUDoublePosition = false

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)
    SavePolygonVTKHDF(
        joinpath(SimMetaData.SaveLocation, SimMetaData.SimulationName * "_Geometry.vtkhdf"),
        case.shapes,
    )
    theory = joinpath(PISTON_WAVE_DATA, "$(titlecase(string(case.waves)))Theory.csv")
    cp(theory, joinpath(SimMetaData.SaveLocation, SimMetaData.SimulationName * "_Theory.csv"); force = true)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(case.geometry, SimMetaData)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = SimMetaData.SimulationName) : nothing
    SimTimeStepping = SymplecticTimeStepping()
    SimConservativePressure = wcsph_free_surface_cp()

    simulation = try
        RunSimulation(
            SimGeometry = case.geometry,
            SimMetaData = SimMetaData,
            SimConstants = case.constants,
            SimParticles = SimParticles,
            SimLogger = SimLogger,
            SimKernel = case.kernel,
            SimViscosity = ArtificialViscosity(boundary_factor = 0),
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

    comparison = write_piston_comparison((; case..., metadata = SimMetaData))
    return (; case, simulation, particles = SimParticles, comparison)
end

if !@isdefined(RUN_WCSPH_CASES_LOADER) || !RUN_WCSPH_CASES_LOADER
    let args = abspath(PROGRAM_FILE) == abspath(@__FILE__) ? ARGS : String[]
        termination = isempty(args) ? :damping : Symbol(args[1])
        waves = length(args) < 2 ? :regular : Symbol(args[2])
        run_wcsph_waves_piston(; termination, waves)
    end
end
