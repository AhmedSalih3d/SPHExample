# DualSPHysics 00_GettingStarted: 2D dam break benchmark using improved WCSPH (`SalihBC` + `ConservativePressure`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/benchmark/WCSPH/Dambreak2D.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))

function run_bench_wcsph_dambreak_2d(;
    duration = bench_wcsph_duration(nothing),
    save_location = bench_wcsph_save_location("dualsphysics_dambreak_2d"),
    visualize::Bool = bench_wcsph_visualize(false),
    open_live_viewer::Bool = bench_wcsph_live_viewer(),
)
    return run_benchmark_wcsph_script(
        joinpath("dualsphysics_dambreak_2d", "Dambreak2D.jl"),
        "dualsphysics_dambreak_2d";
        duration, save_location, visualize, open_live_viewer,
    )
end

if !@isdefined(RUN_BENCH_WCSPH_LOADER) || !RUN_BENCH_WCSPH_LOADER
    run_bench_wcsph_dambreak_2d()
end
