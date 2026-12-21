# Shared path, environment-override, and isolated-runner helpers for SPHERIC validation cases
# running our improved WCSPH formulation (`SalihBC` + `ConservativePressure`).
const VAL_WCSPH_DIR = @__DIR__
const VAL_ROOT_DIR = dirname(VAL_WCSPH_DIR)
const VAL_GPU_ROOT = dirname(VAL_ROOT_DIR)

function val_wcsph_save_location(folder::AbstractString)
    override = strip(get(ENV, "SPH_WCSPH_SAVE_DIR", ""))
    isempty(override) || return abspath(override)
    return joinpath(VAL_GPU_ROOT, "output", "validation_wcsph", folder)
end

function val_wcsph_duration(default::Union{Nothing, Real} = nothing)
    override = strip(get(ENV, "SPH_WCSPH_DURATION", ""))
    isempty(override) && return default === nothing ? nothing : Float64(default)
    val = parse(Float64, override)
    (isfinite(val) && val > 0.0) || throw(ArgumentError("SPH_WCSPH_DURATION must be finite and positive, got $override"))
    return val
end

function _val_wcsph_env_bool(key::AbstractString, default::Bool)
    raw = lowercase(strip(get(ENV, key, "")))
    isempty(raw) && return default
    raw in ("1", "true", "yes", "on") && return true
    raw in ("0", "false", "no", "off") && return false
    throw(ArgumentError("$key must be a boolean value, got '$raw'"))
end

val_wcsph_visualize(default::Bool) = _val_wcsph_env_bool("SPH_WCSPH_VISUALIZE", default)
val_wcsph_open_log(default::Bool) = _val_wcsph_env_bool("SPH_WCSPH_OPEN_LOG", default)
val_wcsph_live_viewer() = _val_wcsph_env_bool("SPH_LIVE_VIEWER", false)

"""
    run_validation_wcsph_script(rel_path, folder; extra_env = (), duration = ..., save_location = ..., visualize = ..., open_log_file = ..., open_live_viewer = ...)

Execute an official SPHERIC validation script under `gpu_version/validation cases/`
in an isolated module with `SalihBC` + `ConservativePressure` (`SPH_SOLVER_PRESET=wcsph_salih`)
and isolated output under `gpu_version/output/validation_wcsph/<folder>/`.
Returns a named tuple `(; save_location, script)`.
"""
function run_validation_wcsph_script(
    rel_path::AbstractString,
    folder::AbstractString;
    extra_env::Tuple = (),
    duration::Union{Nothing, Real} = val_wcsph_duration(nothing),
    save_location::AbstractString = val_wcsph_save_location(folder),
    visualize::Bool = val_wcsph_visualize(true),
    open_log_file::Bool = val_wcsph_open_log(visualize),
    open_live_viewer::Bool = val_wcsph_live_viewer(),
)
    script_path = joinpath(VAL_ROOT_DIR, rel_path)
    isfile(script_path) || throw(ArgumentError("Validation script not found: $script_path"))
    out_dir = abspath(save_location)
    env_pairs = Pair{String, Union{String, Nothing}}[
        "SPH_SOLVER_PRESET" => "wcsph_salih",
        "SPH_OUTPUT_DIR" => out_dir,
        "SPH_OPEN_PARAVIEW" => string(visualize),
        "TGV_OPEN_PARAVIEW" => string(visualize),
        "SPH_OPEN_LOG" => string(open_log_file),
        "SPH_LIVE_VIEWER" => string(open_live_viewer),
    ]
    duration !== nothing && push!(env_pairs, "SPH_DURATION" => string(Float64(duration)))
    for (k, v) in extra_env
        push!(env_pairs, String(k) => v === nothing ? nothing : string(v))
    end
    withenv(env_pairs...) do
        mod = Module(Symbol("ValWCSPHRun_", replace(folder, r"[^A-Za-z0-9_]" => "_"), "_", time_ns()))
        Core.eval(mod, :(eval(x) = Core.eval($mod, x)))
        Core.eval(mod, :(include(x) = Base.include($mod, x)))
        Base.include(mod, script_path)
    end
    return (; save_location = out_dir, script = script_path)
end
