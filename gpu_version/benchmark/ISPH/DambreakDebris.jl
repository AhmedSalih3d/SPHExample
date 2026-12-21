# DualSPHysics 08_DambreakDebris: 3D dam break with 3 debris boxes using GPU ISPH (`ISPHTimeStepping`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/benchmark/ISPH/DambreakDebris.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_ISPHCommon.jl"))

function run_bench_isph_dambreak_debris(;
    duration = bench_isph_duration(nothing),
    save_location = bench_isph_save_location("dualsphysics_dambreak_debris"),
    visualize::Bool = bench_isph_visualize(false),
    open_live_viewer::Bool = bench_isph_live_viewer(),
)
    return run_benchmark_isph_script(
        joinpath("dualsphysics_dambreak_debris", "DambreakDebris.jl"),
        "dualsphysics_dambreak_debris";
        entry_call = :run_dambreak_debris,
        duration, save_location, visualize, open_live_viewer,
    )
end

if !@isdefined(RUN_BENCH_ISPH_LOADER) || !RUN_BENCH_ISPH_LOADER
    run_bench_isph_dambreak_debris()
end
