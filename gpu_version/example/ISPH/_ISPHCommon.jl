# Shared path, environment-override, and definition-loading helpers for ISPH cases.
const ISPH_DIR = @__DIR__
const ISPH_EXAMPLE_DIR = dirname(ISPH_DIR)
const ISPH_GPU_ROOT = dirname(ISPH_EXAMPLE_DIR)
const ISPH_REPO_ROOT = dirname(ISPH_GPU_ROOT)

function isph_input_dir(subpath::AbstractString)
    gpu_candidate = joinpath(ISPH_GPU_ROOT, "input", subpath)
    isdir(gpu_candidate) && return gpu_candidate
    return joinpath(ISPH_REPO_ROOT, "input", subpath)
end

function isph_data_dir(subparts::AbstractString...)
    return joinpath(ISPH_EXAMPLE_DIR, "data", subparts...)
end

function isph_save_location(folder::AbstractString)
    override = strip(get(ENV, "SPH_ISPH_SAVE_DIR", ""))
    isempty(override) || return abspath(override)
    return joinpath(ISPH_GPU_ROOT, "output", "isph", folder)
end

function isph_duration(default::Real)
    override = strip(get(ENV, "SPH_ISPH_DURATION", ""))
    isempty(override) && return Float64(default)
    val = parse(Float64, override)
    (isfinite(val) && val > 0.0) || throw(ArgumentError("SPH_ISPH_DURATION must be finite and positive, got $override"))
    return val
end

function _isph_env_bool(key::AbstractString, default::Bool)
    raw = lowercase(strip(get(ENV, key, "")))
    isempty(raw) && return default
    raw in ("1", "true", "yes", "on") && return true
    raw in ("0", "false", "no", "off") && return false
    throw(ArgumentError("$key must be a boolean value, got '$raw'"))
end

isph_visualize(default::Bool) = _isph_env_bool("SPH_ISPH_VISUALIZE", default)
isph_open_log(default::Bool) = _isph_env_bool("SPH_ISPH_OPEN_LOG", default)
isph_live_viewer() = _isph_env_bool("SPH_LIVE_VIEWER", false)

"""
    include_example_definitions!(mod::Module, rel_path::AbstractString)

Include definitions (functions, structs, constants, modules, imports) from an
existing script under `gpu_version/example/` while skipping top-level `run_*`
invocations, `if` auto-run guards, and `let` simulation blocks.
"""
function include_example_definitions!(mod::Module, rel_path::AbstractString)
    full_path = joinpath(ISPH_EXAMPLE_DIR, rel_path)
    return Base.include(mod, full_path) do expr
        if expr isa Expr
            if expr.head === :call && !isempty(expr.args) && startswith(string(expr.args[1]), "run_")
                return nothing
            elseif expr.head === :if || expr.head === :let
                return nothing
            end
        end
        return expr
    end
end
