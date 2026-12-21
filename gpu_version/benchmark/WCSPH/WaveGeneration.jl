# DualSPHysics 03_WaveGeneration: 2D regular wave generation benchmark using improved WCSPH (`SalihBC` + `ConservativePressure`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/benchmark/WCSPH/WaveGeneration.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))

function run_bench_wcsph_wave_generation(;
    duration = bench_wcsph_duration(nothing),
    save_location = bench_wcsph_save_location("dualsphysics_wave_generation"),
    visualize::Bool = bench_wcsph_visualize(false),
    open_live_viewer::Bool = bench_wcsph_live_viewer(),
)
    return run_benchmark_wcsph_script(
        joinpath("dualsphysics_wave_generation", "WaveGeneration.jl"),
        "dualsphysics_wave_generation";
        entry_call = :run_wave_generation,
        entry_kwargs = (; visualize, open_live_viewer),
        duration, save_location, visualize, open_live_viewer,
    )
end

if !@isdefined(RUN_BENCH_WCSPH_LOADER) || !RUN_BENCH_WCSPH_LOADER
    run_bench_wcsph_wave_generation()
end
