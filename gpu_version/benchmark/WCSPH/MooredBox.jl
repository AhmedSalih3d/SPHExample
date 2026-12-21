# DualSPHysics 06_MooredBox: 3D moored floating box benchmark using improved WCSPH (`SalihBC` + `ConservativePressure`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/benchmark/WCSPH/MooredBox.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))

function run_bench_wcsph_moored_box(;
    duration = bench_wcsph_duration(nothing),
    save_location = bench_wcsph_save_location("dualsphysics_moored_box"),
    visualize::Bool = bench_wcsph_visualize(false),
    open_live_viewer::Bool = bench_wcsph_live_viewer(),
)
    return run_benchmark_wcsph_script(
        joinpath("dualsphysics_moored_box", "MooredBox.jl"),
        "dualsphysics_moored_box";
        entry_call = :run_moored_box,
        duration, save_location, visualize, open_live_viewer,
    )
end

if !@isdefined(RUN_BENCH_WCSPH_LOADER) || !RUN_BENCH_WCSPH_LOADER
    run_bench_wcsph_moored_box()
end
