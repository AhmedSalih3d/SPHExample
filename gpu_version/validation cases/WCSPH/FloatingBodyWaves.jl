# SPHERIC Test 12: 2D floating box in nonlinear wave packet using improved WCSPH (`SalihBC` + `ConservativePressure`).
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/WCSPH/FloatingBodyWaves.jl"
using SPHExampleGPU

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))

function run_val_wcsph_floating_body_waves(;
    duration = val_wcsph_duration(nothing),
    save_location = val_wcsph_save_location("spheric_test_12"),
    visualize::Bool = val_wcsph_visualize(true),
    open_log_file::Bool = val_wcsph_open_log(visualize),
    open_live_viewer::Bool = val_wcsph_live_viewer(),
)
    return run_validation_wcsph_script(
        joinpath("spheric_test_12", "FloatingBodyWaves.jl"),
        "spheric_test_12";
        duration, save_location, visualize, open_log_file, open_live_viewer,
    )
end

if !@isdefined(RUN_VAL_WCSPH_LOADER) || !RUN_VAL_WCSPH_LOADER
    run_val_wcsph_floating_body_waves()
end
