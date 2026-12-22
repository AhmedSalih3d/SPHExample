# SPHERIC Test 22: 2D bi-periodic Taylor-Green vortex using improved WCSPH (`ConservativePressure` with variable-mass ALE shifting).
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/WCSPH/TaylorGreenVortex.jl"
using SPHExampleGPU

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))

function run_val_wcsph_taylor_green_vortex(;
    duration = val_wcsph_duration(nothing),
    save_location = val_wcsph_save_location("spheric_test_22"),
    visualize::Bool = val_wcsph_visualize(true),
    open_log_file::Bool = val_wcsph_open_log(visualize),
    open_live_viewer::Bool = val_wcsph_live_viewer(),
)
    return run_validation_wcsph_script(
        joinpath("spheric_test_22", "TaylorGreenVortex.jl"),
        "spheric_test_22";
        extra_env = (
            ("SPH_ISPH", "false"),
            ("SPH_CONSERVATIVE_PRESSURE", "1"),
            ("SPH_NO_SHIFTING", "1"),
            ("SPH_CP_SHIFT_MODE", "conservative_ale"),
            ("SPH_CP_SHIFT_COEFF", "0.001"),
            ("SPH_CP_FLOW_COEFF", "16.0"),
            ("SPH_CP_REG", "0.0"),
            ("SPH_CP_REG_DAMP", "0.0"),
            ("SPH_CP_VEL_FILTER", "0.10"),
        ),
        duration, save_location, visualize, open_log_file, open_live_viewer,
    )
end

if !@isdefined(RUN_VAL_WCSPH_LOADER) || !RUN_VAL_WCSPH_LOADER
    run_val_wcsph_taylor_green_vortex()
end
