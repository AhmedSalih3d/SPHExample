# 3D motor-driven floating paddle wheel in a periodic trough using improved GPU WCSPH
# (`SalihBC` + `ConservativePressure`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/WCSPH/WheelPeriodic3d.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))
if !isdefined(@__MODULE__, :PeriodicWheelCase)
    Base.include(@__MODULE__, joinpath(WCSPH_EXAMPLE_DIR, "WheelPeriodic3d.jl")) do expr
        expr isa Expr && expr.head === :module ? expr : nothing
    end
end
using .PeriodicWheelCase

function run_wcsph_wheel_periodic_3d(;
    dx = 0.025,
    simulation_time = wcsph_duration(3.2),
    output_interval = 0.02,
    save_location = wcsph_save_location("wheel_periodic_3d"),
    visualize::Bool = wcsph_visualize(false),
    open_log_file::Bool = wcsph_open_log(false),
    open_live_viewer::Bool = wcsph_live_viewer(),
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
    SimMetaData = with_salih_bc(setup.meta; simulation_name = "WheelPeriodic3D_WCSPH")
    SimParticles = AllocateDataStructures(setup.case.geometry, SimMetaData)

    SimViscosity = ArtificialViscosity(α = c.artificial_viscosity)
    SimDensityDiffusion = LinearDensityDiffusion()
    SimTimeStepping = SymplecticTimeStepping()
    SimConservativePressure = wcsph_free_surface_cp()

    open(joinpath(save, "WheelPeriodic3D_WCSPH_config.txt"), "w") do io
        for name in fieldnames(WheelPeriodicConfig)
            println(io, name, " = ", getproperty(c, name))
        end
    end

    SimLogger = SimulationLogger(save)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = SimMetaData.SimulationName) : nothing

    return try
        RunSimulation(
            SimGeometry = setup.case.geometry,
            SimMetaData = SimMetaData,
            SimParticles = SimParticles,
            SimConstants = setup.case.constants,
            SimKernel = setup.case.kernel,
            SimLogger = SimLogger,
            SimTimeStepping = SimTimeStepping,
            SimViscosity = SimViscosity,
            SimDensityDiffusion = SimDensityDiffusion,
            SimConservativePressure = SimConservativePressure,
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
    run_wcsph_wheel_periodic_3d()
end
