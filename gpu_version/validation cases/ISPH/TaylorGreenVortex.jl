# SPHERIC Test 22: 2D bi-periodic Taylor-Green vortex using GPU ISPH (`ISPHTimeStepping`).
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/ISPH/TaylorGreenVortex.jl"
using SPHExampleGPU

include(joinpath(@__DIR__, "_ISPHCommon.jl"))

function run_val_isph_taylor_green_vortex(;
    duration = val_isph_duration(nothing),
    save_location = val_isph_save_location("spheric_test_22"),
    visualize::Bool = val_isph_visualize(true),
    open_log_file::Bool = val_isph_open_log(visualize),
    open_live_viewer::Bool = val_isph_live_viewer(),
)
    return run_validation_isph_script(
        joinpath("spheric_test_22", "TaylorGreenVortex.jl"),
        "spheric_test_22";
        extra_env = (("SPH_ISPH", "true"),),
        duration, save_location, visualize, open_log_file, open_live_viewer,
    )
end

if !@isdefined(RUN_VAL_ISPH_LOADER) || !RUN_VAL_ISPH_LOADER
    run_val_isph_taylor_green_vortex()
end
