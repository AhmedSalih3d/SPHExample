# DualSPHysics 07_HeaveDecay: 3D cylindrical buoy free heave decay using improved WCSPH (`SalihBC` + `ConservativePressure`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/benchmark/WCSPH/HeaveDecay.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))

function run_bench_wcsph_heave_decay(;
    duration = bench_wcsph_duration(nothing),
    save_location = bench_wcsph_save_location("dualsphysics_heave_decay"),
    visualize::Bool = bench_wcsph_visualize(false),
    open_live_viewer::Bool = bench_wcsph_live_viewer(),
)
    return run_benchmark_wcsph_script(
        joinpath("dualsphysics_heave_decay", "HeaveDecay.jl"),
        "dualsphysics_heave_decay";
        entry_call = :run_heave_decay,
        duration, save_location, visualize, open_live_viewer,
    )
end

if !@isdefined(RUN_BENCH_WCSPH_LOADER) || !RUN_BENCH_WCSPH_LOADER
    run_bench_wcsph_heave_decay()
end
