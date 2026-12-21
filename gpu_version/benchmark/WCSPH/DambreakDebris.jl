# DualSPHysics 08_DambreakDebris: 3D dam break with 3 debris boxes using improved WCSPH (`SalihBC` + `ConservativePressure`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/benchmark/WCSPH/DambreakDebris.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))

function run_bench_wcsph_dambreak_debris(;
    duration = bench_wcsph_duration(nothing),
    save_location = bench_wcsph_save_location("dualsphysics_dambreak_debris"),
    visualize::Bool = bench_wcsph_visualize(false),
    open_live_viewer::Bool = bench_wcsph_live_viewer(),
)
    return run_benchmark_wcsph_script(
        joinpath("dualsphysics_dambreak_debris", "DambreakDebris.jl"),
        "dualsphysics_dambreak_debris";
        entry_call = :run_dambreak_debris,
        duration, save_location, visualize, open_live_viewer,
    )
end

if !@isdefined(RUN_BENCH_WCSPH_LOADER) || !RUN_BENCH_WCSPH_LOADER
    run_bench_wcsph_dambreak_debris()
end
