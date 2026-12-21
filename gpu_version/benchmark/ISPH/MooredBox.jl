# DualSPHysics 06_MooredBox: 3D moored floating box benchmark using GPU ISPH (`ISPHTimeStepping`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/benchmark/ISPH/MooredBox.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_ISPHCommon.jl"))

function run_bench_isph_moored_box(;
    duration = bench_isph_duration(nothing),
    save_location = bench_isph_save_location("dualsphysics_moored_box"),
    visualize::Bool = bench_isph_visualize(false),
    open_live_viewer::Bool = bench_isph_live_viewer(),
)
    return run_benchmark_isph_script(
        joinpath("dualsphysics_moored_box", "MooredBox.jl"),
        "dualsphysics_moored_box";
        entry_call = :run_moored_box,
        duration, save_location, visualize, open_live_viewer,
    )
end

if !@isdefined(RUN_BENCH_ISPH_LOADER) || !RUN_BENCH_ISPH_LOADER
    run_bench_isph_moored_box()
end
