# 2D second-order piston waves with beach or damping zone (DualSPHysics 09_WavesPiston) using GPU ISPH.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/ISPH/WavesPiston2d.jl [beach|damping] [regular|irregular]
using SPHExampleGPU

include(joinpath(@__DIR__, "_ISPHCommon.jl"))
isdefined(@__MODULE__, :waves_piston_case) || include(joinpath(ISPH_EXAMPLE_DIR, "WavesPiston", "WavesPistonSetup.jl"))

function run_isph_waves_piston(;
    termination = :damping,
    waves = :regular,
    dx = 0.02,
    duration = isph_duration(30.0),
    output_interval = 0.05,
    save_location = isph_save_location("waves_piston_$(termination)_$(waves)"),
    visualize::Bool = isph_visualize(true),
    open_live_viewer::Bool = isph_live_viewer(),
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
    (; metadata) = case
    metadata.GPUUseGraph = true
    metadata.GPUDoublePosition = false
    metadata.GPURebuildSkin = 0.04

    mkpath(metadata.SaveLocation)
    CleanUpSimulationFolder(metadata.SaveLocation)
    SavePolygonVTKHDF(
        joinpath(metadata.SaveLocation, metadata.SimulationName * "_Geometry.vtkhdf"),
        case.shapes,
    )
    theory = joinpath(PISTON_WAVE_DATA, "$(titlecase(string(case.waves)))Theory.csv")
    cp(theory, joinpath(metadata.SaveLocation, metadata.SimulationName * "_Theory.csv"); force = true)

    SimLogger = SimulationLogger(metadata.SaveLocation)
    SimParticles = AllocateDataStructures(case.geometry, metadata)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = metadata.SimulationName * "_ISPH") : nothing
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

    simulation = try
        RunSimulation(
            SimGeometry = case.geometry,
            SimMetaData = metadata,
            SimConstants = case.constants,
            SimParticles = SimParticles,
            SimLogger = SimLogger,
            SimKernel = case.kernel,
            SimViscosity = ArtificialViscosity(boundary_factor = 0),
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

    comparison = write_piston_comparison(case)
    return (; case, simulation, particles = SimParticles, comparison)
end

if !@isdefined(RUN_ISPH_CASES_LOADER) || !RUN_ISPH_CASES_LOADER
    let args = abspath(PROGRAM_FILE) == abspath(@__FILE__) ? ARGS : String[]
        termination = isempty(args) ? :damping : Symbol(args[1])
        waves = length(args) < 2 ? :regular : Symbol(args[2])
        run_isph_waves_piston(; termination, waves)
    end
end
