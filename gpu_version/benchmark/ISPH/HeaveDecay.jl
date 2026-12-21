# DualSPHysics 07_HeaveDecay: 3D cylindrical buoy free heave decay using GPU ISPH (`ISPHTimeStepping`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/benchmark/ISPH/HeaveDecay.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_ISPHCommon.jl"))

function run_bench_isph_heave_decay(;
    duration = bench_isph_duration(nothing),
    save_location = bench_isph_save_location("dualsphysics_heave_decay"),
    visualize::Bool = bench_isph_visualize(false),
    open_live_viewer::Bool = bench_isph_live_viewer(),
)
    return run_benchmark_isph_script(
        joinpath("dualsphysics_heave_decay", "HeaveDecay.jl"),
        "dualsphysics_heave_decay";
        entry_call = :run_heave_decay,
        duration, save_location, visualize, open_live_viewer,
    )
end

if !@isdefined(RUN_BENCH_ISPH_LOADER) || !RUN_BENCH_ISPH_LOADER
    run_bench_isph_heave_decay()
end
