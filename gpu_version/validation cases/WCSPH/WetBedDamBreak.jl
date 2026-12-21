# SPHERIC Test 05: 2D dam break over a wet bed with rising gate using improved WCSPH (`SalihBC` + `ConservativePressure`).
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/WCSPH/WetBedDamBreak.jl"
using SPHExampleGPU

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))

function run_val_wcsph_wet_bed_dambreak(;
    duration = val_wcsph_duration(nothing),
    save_location = val_wcsph_save_location("spheric_test_05"),
    visualize::Bool = val_wcsph_visualize(true),
    open_log_file::Bool = val_wcsph_open_log(visualize),
    open_live_viewer::Bool = val_wcsph_live_viewer(),
)
    return run_validation_wcsph_script(
        joinpath("spheric_test_05", "WetBedDamBreak.jl"),
        "spheric_test_05";
        extra_env = (("SPH_ISPH", "false"),),
        duration, save_location, visualize, open_log_file, open_live_viewer,
    )
end

if !@isdefined(RUN_VAL_WCSPH_LOADER) || !RUN_VAL_WCSPH_LOADER
    run_val_wcsph_wet_bed_dambreak()
end
