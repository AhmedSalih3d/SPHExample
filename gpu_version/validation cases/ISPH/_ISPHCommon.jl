# Shared path, environment-override, and isolated-runner helpers for SPHERIC validation cases
# running matrix-free GPU ISPH (`ISPHTimeStepping`).
const VAL_ISPH_DIR = @__DIR__
const VAL_ROOT_DIR = dirname(VAL_ISPH_DIR)
const VAL_GPU_ROOT = dirname(VAL_ROOT_DIR)

function val_isph_save_location(folder::AbstractString)
    override = strip(get(ENV, "SPH_ISPH_SAVE_DIR", ""))
    isempty(override) || return abspath(override)
    return joinpath(VAL_GPU_ROOT, "output", "validation_isph", folder)
end

function val_isph_duration(default::Union{Nothing, Real} = nothing)
    override = strip(get(ENV, "SPH_ISPH_DURATION", ""))
    isempty(override) && return default === nothing ? nothing : Float64(default)
    val = parse(Float64, override)
    (isfinite(val) && val > 0.0) || throw(ArgumentError("SPH_ISPH_DURATION must be finite and positive, got $override"))
    return val
end

function _val_isph_env_bool(key::AbstractString, default::Bool)
    raw = lowercase(strip(get(ENV, key, "")))
    isempty(raw) && return default
    raw in ("1", "true", "yes", "on") && return true
    raw in ("0", "false", "no", "off") && return false
    throw(ArgumentError("$key must be a boolean value, got '$raw'"))
end

val_isph_visualize(default::Bool) = _val_isph_env_bool("SPH_ISPH_VISUALIZE", default)
val_isph_open_log(default::Bool) = _val_isph_env_bool("SPH_ISPH_OPEN_LOG", default)
val_isph_live_viewer() = _val_isph_env_bool("SPH_LIVE_VIEWER", false)

function run_validation_isph_script(
    rel_path::AbstractString,
    folder::AbstractString;
    extra_env::Tuple = (),
    duration::Union{Nothing, Real} = val_isph_duration(nothing),
    save_location::AbstractString = val_isph_save_location(folder),
    visualize::Bool = val_isph_visualize(true),
    open_log_file::Bool = val_isph_open_log(visualize),
    open_live_viewer::Bool = val_isph_live_viewer(),
)
    script_path = joinpath(VAL_ROOT_DIR, rel_path)
    isfile(script_path) || throw(ArgumentError("Validation script not found: $script_path"))
    out_dir = abspath(save_location)
    env_pairs = Pair{String, Union{String, Nothing}}[
        "SPH_SOLVER_PRESET" => "isph",
        "SPH_ISPH" => "true",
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
        mod = Module(Symbol("ValISPHRun_", replace(folder, r"[^A-Za-z0-9_]" => "_"), "_", time_ns()))
        Core.eval(mod, :(eval(x) = Core.eval($mod, x)))
        Core.eval(mod, :(include(x) = Base.include($mod, x)))
        Base.include(mod, script_path)
    end
    return (; save_location = out_dir, script = script_path)
end
