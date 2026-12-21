# SPHERIC Test 12: 2D floating box in nonlinear wave packet using GPU ISPH (`ISPHTimeStepping`).
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/ISPH/FloatingBodyWaves.jl"
using SPHExampleGPU

include(joinpath(@__DIR__, "_ISPHCommon.jl"))

function run_val_isph_floating_body_waves(;
    duration = val_isph_duration(nothing),
    save_location = val_isph_save_location("spheric_test_12"),
    visualize::Bool = val_isph_visualize(true),
    open_log_file::Bool = val_isph_open_log(visualize),
    open_live_viewer::Bool = val_isph_live_viewer(),
)
    return run_validation_isph_script(
        joinpath("spheric_test_12", "FloatingBodyWaves.jl"),
        "spheric_test_12";
        duration, save_location, visualize, open_log_file, open_live_viewer,
    )
end

if !@isdefined(RUN_VAL_ISPH_LOADER) || !RUN_VAL_ISPH_LOADER
    run_val_isph_floating_body_waves()
end
