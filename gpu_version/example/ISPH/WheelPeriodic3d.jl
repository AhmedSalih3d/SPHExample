# 3D motor-driven floating paddle wheel in a periodic trough using GPU ISPH.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/ISPH/WheelPeriodic3d.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_ISPHCommon.jl"))
if !isdefined(@__MODULE__, :PeriodicWheelCase)
    Base.include(@__MODULE__, joinpath(ISPH_EXAMPLE_DIR, "WheelPeriodic3d.jl")) do expr
        expr isa Expr && expr.head === :module ? expr : nothing
    end
end
using .PeriodicWheelCase

function run_isph_wheel_periodic_3d(;
    dx = 0.025,
    simulation_time = isph_duration(3.2),
    output_interval = 0.02,
    save_location = isph_save_location("wheel_periodic_3d"),
    visualize::Bool = isph_visualize(false),
    open_log_file::Bool = isph_open_log(false),
    open_live_viewer::Bool = isph_live_viewer(),
    use_graph::Bool = true,
)
    c = WheelPeriodicConfig(
        particle_spacing = dx,
        simulation_time = simulation_time,
        output_interval = min(output_interval, simulation_time),
    )
    save = abspath(save_location)
    mkpath(save)
    CleanUpSimulationFolder(save)

    setup = prepare_wheel_periodic_3d(
        c;
        save_location = save,
        visualize = visualize,
        open_log_file = open_log_file,
        use_graph = use_graph,
    )
    setup.meta.GPURebuildSkin = 0.04

    SimViscosity = ArtificialViscosity(α = c.artificial_viscosity)
    SimDensityDiffusion = ZeroDensityDiffusion()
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

    open(joinpath(save, "WheelPeriodic3D_ISPH_config.txt"), "w") do io
        for name in fieldnames(WheelPeriodicConfig)
            println(io, name, " = ", getproperty(c, name))
        end
    end

    SimLogger = SimulationLogger(save)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = "WheelPeriodic3D_ISPH") : nothing

    return try
        RunSimulation(
            SimGeometry = setup.case.geometry,
            SimMetaData = setup.meta,
            SimParticles = setup.particles,
            SimConstants = setup.case.constants,
            SimKernel = setup.case.kernel,
            SimLogger = SimLogger,
            SimTimeStepping = SimTimeStepping,
            SimViscosity = SimViscosity,
            SimDensityDiffusion = SimDensityDiffusion,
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
    run_isph_wheel_periodic_3d()
end
