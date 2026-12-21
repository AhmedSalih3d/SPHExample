# DualSPHysics 04_WaveRunup: 3D wave run-up benchmark using GPU ISPH (`ISPHTimeStepping`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/benchmark/ISPH/WaveRunup.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_ISPHCommon.jl"))

function run_bench_isph_wave_runup(;
    duration = bench_isph_duration(nothing),
    save_location = bench_isph_save_location("dualsphysics_wave_runup"),
    visualize::Bool = bench_isph_visualize(false),
    open_live_viewer::Bool = bench_isph_live_viewer(),
)
    return run_benchmark_isph_script(
        joinpath("dualsphysics_wave_runup", "WaveRunup.jl"),
        "dualsphysics_wave_runup";
        entry_call = :run_wave_runup,
        duration, save_location, visualize, open_live_viewer,
    )
end

if !@isdefined(RUN_BENCH_ISPH_LOADER) || !RUN_BENCH_ISPH_LOADER
    run_bench_isph_wave_runup()
end
