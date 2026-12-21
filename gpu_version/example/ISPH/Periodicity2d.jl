# 2D shifted-periodic dam break (DualSPHysics 02_Periodicity) using GPU ISPH.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/ISPH/Periodicity2d.jl
using SPHExampleGPU
using StaticArrays: SVector

include(joinpath(@__DIR__, "_ISPHCommon.jl"))
isdefined(@__MODULE__, :periodicity_2d_geometry) || include_example_definitions!(@__MODULE__, "Periodicity2d.jl")

function run_isph_periodicity_2d(;
    dx = 0.002,
    simulation_time = isph_duration(6.0),
    output_interval = 0.06,
    save_location = isph_save_location("periodicity_2d"),
    visualize::Bool = isph_visualize(true),
    open_log_file::Bool = isph_open_log(true),
    open_live_viewer::Bool = isph_live_viewer(),
    use_graph::Bool = true,
)
    return run_periodicity_2d(;
        dx = dx,
        simulation_time = simulation_time,
        output_interval = min(output_interval, simulation_time),
        visualize = visualize,
        open_log_file = open_log_file,
        open_live_viewer = open_live_viewer,
        use_graph = use_graph,
        save_location = save_location,
    )
end

if !@isdefined(RUN_ISPH_CASES_LOADER) || !RUN_ISPH_CASES_LOADER
    run_isph_periodicity_2d()
end
