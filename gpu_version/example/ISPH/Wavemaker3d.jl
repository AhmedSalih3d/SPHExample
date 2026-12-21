# 3D sinusoidal piston wavemaker and sloping beach (DualSPHysics 06_Wavemaker) using GPU ISPH.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/ISPH/Wavemaker3d.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_ISPHCommon.jl"))
isdefined(@__MODULE__, :run_wavemaker) || include(joinpath(ISPH_EXAMPLE_DIR, "Wavemaker", "WavemakerSetup.jl"))

function run_isph_wavemaker_3d(;
    dx = 0.02,
    simulation_time = isph_duration(10.0),
    output_interval = 0.1,
    save_location = isph_save_location("wavemaker_3d"),
    visualize::Bool = isph_visualize(true),
    open_log_file::Bool = isph_open_log(true),
    open_live_viewer::Bool = isph_live_viewer(),
    use_graph::Bool = true,
)
    return run_wavemaker(;
        dx = dx,
        simulation_time = simulation_time,
        output_interval = min(output_interval, simulation_time),
        save_location = save_location,
        visualize = visualize,
        open_log_file = open_log_file,
        open_live_viewer = open_live_viewer,
        use_graph = use_graph,
        periodic_images = false,
        double_position = false,
        periodic_cell_coordinates = false,
        density_diffusion = ZeroDensityDiffusion(),
        time_stepping = ISPHTimeStepping(
            rtol = 2e-3,
            maxiter = 120,
            free_surface = true,
            free_surface_detection = :kernel_sum,
            density_invariant = true,
            boundary_pressure_bc = :adami,
            preconditioner = :jacobi,
            shifting_strength = 0.2,
            max_shift_fraction = 0.05,
        ),
    )
end

if !@isdefined(RUN_ISPH_CASES_LOADER) || !RUN_ISPH_CASES_LOADER
    run_isph_wavemaker_3d()
end
