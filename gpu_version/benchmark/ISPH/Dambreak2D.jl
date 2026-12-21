# DualSPHysics 00_GettingStarted: 2D dam break benchmark using GPU ISPH (`ISPHTimeStepping`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/benchmark/ISPH/Dambreak2D.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_ISPHCommon.jl"))

function run_bench_isph_dambreak_2d(;
    duration = bench_isph_duration(nothing),
    save_location = bench_isph_save_location("dualsphysics_dambreak_2d"),
    visualize::Bool = bench_isph_visualize(false),
    open_live_viewer::Bool = bench_isph_live_viewer(),
)
    return run_benchmark_isph_script(
        joinpath("dualsphysics_dambreak_2d", "Dambreak2D.jl"),
        "dualsphysics_dambreak_2d";
        duration, save_location, visualize, open_live_viewer,
    )
end

if !@isdefined(RUN_BENCH_ISPH_LOADER) || !RUN_BENCH_ISPH_LOADER
    run_bench_isph_dambreak_2d()
end
