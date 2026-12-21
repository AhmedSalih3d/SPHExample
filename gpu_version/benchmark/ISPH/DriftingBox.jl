# DualSPHysics 05_DriftingBox: 2D drifting box benchmark using GPU ISPH (`ISPHTimeStepping`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/benchmark/ISPH/DriftingBox.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_ISPHCommon.jl"))

function run_bench_isph_drifting_box(;
    duration = bench_isph_duration(nothing),
    save_location = bench_isph_save_location("dualsphysics_drifting_box"),
    visualize::Bool = bench_isph_visualize(false),
    open_live_viewer::Bool = bench_isph_live_viewer(),
)
    return run_benchmark_isph_script(
        joinpath("dualsphysics_drifting_box", "DriftingBox.jl"),
        "dualsphysics_drifting_box";
        entry_call = :run_drifting_box,
        duration, save_location, visualize, open_live_viewer,
    )
end

if !@isdefined(RUN_BENCH_ISPH_LOADER) || !RUN_BENCH_ISPH_LOADER
    run_bench_isph_drifting_box()
end
