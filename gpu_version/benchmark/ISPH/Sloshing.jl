# DualSPHysics 01_Sloshing: 3D rolling tank sloshing benchmark using GPU ISPH (`ISPHTimeStepping`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/benchmark/ISPH/Sloshing.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_ISPHCommon.jl"))

function run_bench_isph_sloshing(;
    duration = bench_isph_duration(nothing),
    save_location = bench_isph_save_location("dualsphysics_sloshing"),
    visualize::Bool = bench_isph_visualize(false),
    open_live_viewer::Bool = bench_isph_live_viewer(),
)
    return run_benchmark_isph_script(
        joinpath("dualsphysics_sloshing", "Sloshing.jl"),
        "dualsphysics_sloshing";
        duration, save_location, visualize, open_live_viewer,
    )
end

if !@isdefined(RUN_BENCH_ISPH_LOADER) || !RUN_BENCH_ISPH_LOADER
    run_bench_isph_sloshing()
end
