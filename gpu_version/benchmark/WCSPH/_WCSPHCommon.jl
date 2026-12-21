# Shared path, environment-override, and isolated-runner helpers for DualSPHysics
# benchmark cases running our improved WCSPH formulation (`SalihBC` + `ConservativePressure`).
const BENCH_WCSPH_DIR = @__DIR__
const BENCH_ROOT_DIR = dirname(BENCH_WCSPH_DIR)
const BENCH_GPU_ROOT = dirname(BENCH_ROOT_DIR)

function bench_wcsph_save_location(folder::AbstractString)
    override = strip(get(ENV, "SPH_WCSPH_SAVE_DIR", ""))
    isempty(override) || return abspath(override)
    return joinpath(BENCH_GPU_ROOT, "output", "benchmark_wcsph", folder)
end

function bench_wcsph_duration(default::Union{Nothing, Real} = nothing)
    override = strip(get(ENV, "SPH_WCSPH_DURATION", ""))
    isempty(override) && return default === nothing ? nothing : Float64(default)
    val = parse(Float64, override)
    (isfinite(val) && val > 0.0) || throw(ArgumentError("SPH_WCSPH_DURATION must be finite and positive, got $override"))
    return val
end

function _bench_wcsph_env_bool(key::AbstractString, default::Bool)
    raw = lowercase(strip(get(ENV, key, "")))
    isempty(raw) && return default
    raw in ("1", "true", "yes", "on") && return true
    raw in ("0", "false", "no", "off") && return false
    throw(ArgumentError("$key must be a boolean value, got '$raw'"))
end

bench_wcsph_visualize(default::Bool) = _bench_wcsph_env_bool("SPH_WCSPH_VISUALIZE", default)
bench_wcsph_live_viewer() = _bench_wcsph_env_bool("SPH_LIVE_VIEWER", false)

function run_benchmark_wcsph_script(
    rel_path::AbstractString,
    folder::AbstractString;
    entry_call::Union{Nothing, Symbol} = nothing,
    entry_kwargs::NamedTuple = (;),
    extra_env::Tuple = (),
    duration::Union{Nothing, Real} = bench_wcsph_duration(nothing),
    save_location::AbstractString = bench_wcsph_save_location(folder),
    visualize::Bool = bench_wcsph_visualize(false),
    open_live_viewer::Bool = bench_wcsph_live_viewer(),
)
    script_path = joinpath(BENCH_ROOT_DIR, rel_path)
    isfile(script_path) || throw(ArgumentError("Benchmark script not found: $script_path"))
    out_dir = abspath(save_location)
    env_pairs = Pair{String, Union{String, Nothing}}[
        "SPH_SOLVER_PRESET" => "wcsph_salih",
        "SPH_OUTPUT_DIR" => out_dir,
        "SPH_OPEN_PARAVIEW" => string(visualize),
        "SPH_SKIP_PARAVIEW" => visualize ? "0" : "1",
        "SPH_LIVE_VIEWER" => string(open_live_viewer),
    ]
    duration !== nothing && push!(env_pairs, "SPH_DURATION" => string(Float64(duration)))
    for (k, v) in extra_env
        push!(env_pairs, String(k) => v === nothing ? nothing : string(v))
    end
    withenv(env_pairs...) do
        mod = Module(Symbol("BenchWCSPHRun_", replace(folder, r"[^A-Za-z0-9_]" => "_"), "_", time_ns()))
        Core.eval(mod, :(eval(x) = Core.eval($mod, x)))
        Core.eval(mod, :(include(x) = Base.include($mod, x)))
        Base.include(mod, script_path)
        if entry_call !== nothing
            fn = Base.invokelatest(getfield, mod, entry_call)
            Base.invokelatest(fn; entry_kwargs...)
        end
    end
    return (; save_location = out_dir, script = script_path)
end
