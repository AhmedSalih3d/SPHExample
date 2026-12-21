# 2D rolling sloshing tank (DualSPHysics 05_SloshingTank) using GPU ISPH.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/ISPH/SloshingTank.jl
using SPHExampleGPU
using StaticArrays: SVector

include(joinpath(@__DIR__, "_ISPHCommon.jl"))
isdefined(@__MODULE__, :sloshing_tank_geometry) || include_example_definitions!(@__MODULE__, "SloshingTank.jl")

function run_isph_sloshing_tank(;
    driving_mode = :rotation,
    dx = 0.002,
    simulation_time = isph_duration(8.35),
    output_interval = 0.01,
    save_location = isph_save_location("sloshing_tank_$(driving_mode)"),
    visualize::Bool = isph_visualize(true),
    open_log_file::Bool = isph_open_log(true),
    open_live_viewer::Bool = isph_live_viewer(),
    use_graph::Bool = true,
)
    return run_sloshing_tank(;
        driving_mode = driving_mode,
        dx = dx,
        simulation_time = simulation_time,
        output_interval = min(output_interval, simulation_time),
        visualize = visualize,
        open_log_file = open_log_file,
        open_live_viewer = open_live_viewer,
        use_graph = use_graph,
        save_location = save_location,
        time_stepping = ISPHTimeStepping(
            rtol = 1e-3,
            maxiter = 120,
            free_surface = true,
            free_surface_detection = :geometric,
            density_invariant = true,
            boundary_pressure_bc = :adami,
            preconditioner = :jacobi,
            shifting_strength = 0.2,
            max_shift_fraction = 0.05,
        ),
    )
end

if !@isdefined(RUN_ISPH_CASES_LOADER) || !RUN_ISPH_CASES_LOADER
    run_isph_sloshing_tank()
end
