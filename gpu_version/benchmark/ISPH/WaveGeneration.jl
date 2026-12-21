# DualSPHysics 03_WaveGeneration: 2D regular wave generation benchmark using GPU ISPH (`ISPHTimeStepping`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/benchmark/ISPH/WaveGeneration.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_ISPHCommon.jl"))

function run_bench_isph_wave_generation(;
    duration = bench_isph_duration(nothing),
    save_location = bench_isph_save_location("dualsphysics_wave_generation"),
    visualize::Bool = bench_isph_visualize(false),
    open_live_viewer::Bool = bench_isph_live_viewer(),
)
    return run_benchmark_isph_script(
        joinpath("dualsphysics_wave_generation", "WaveGeneration.jl"),
        "dualsphysics_wave_generation";
        entry_call = :run_wave_generation,
        entry_kwargs = (; visualize, open_live_viewer),
        duration, save_location, visualize, open_live_viewer,
    )
end

if !@isdefined(RUN_BENCH_ISPH_LOADER) || !RUN_BENCH_ISPH_LOADER
    run_bench_isph_wave_generation()
end
