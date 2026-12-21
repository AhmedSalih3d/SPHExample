# Interactive & CLI list-group selector for running up to 5 DualSPHysics benchmark cases
# using our improved WCSPH formulation (`SalihBC` + `ConservativePressure`).
#
# Interactive menu:
#     julia --project=gpu_version gpu_version/benchmark/WCSPH/RunWCSPH.jl
#
# List all 9 DualSPHysics benchmark cases:
#     julia --project=gpu_version gpu_version/benchmark/WCSPH/RunWCSPH.jl --list
#
# Run up to 5 selected cases by index or ID:
#     julia --project=gpu_version gpu_version/benchmark/WCSPH/RunWCSPH.jl --select Dambreak2D,Sloshing,WaveGeneration --duration 0.05 --no-visualize
#
# For core throughput benchmarks (StillWedge, DamBreak2D/3D, MovingSquare, Duckling):
#     julia --project=gpu_version gpu_version/benchmark/benchmark_gpu.jl --float32 --salih-wcsph

using SPHExampleGPU
using CUDA
using Printf
using REPL.TerminalMenus

const MAX_BENCH_WCSPH_CASES_AT_ONCE = 5

struct BenchWCSPHCaseEntry
    index::Int
    id::String
    group::String
    script::String
    entry_fn::Symbol
    dims::Int
    summary::String
end

const BENCH_WCSPH_CASE_GROUPS = (
    "Dam Breaks & Sloshing",
    "Waves & Coastal Run-up",
    "Floating Bodies & Debris",
)

const BENCH_WCSPH_CASE_CATALOG = BenchWCSPHCaseEntry[
    # Group 1: Dam Breaks & Sloshing
    BenchWCSPHCaseEntry(1, "Dambreak2D",     BENCH_WCSPH_CASE_GROUPS[1], "Dambreak2D.jl",     :run_bench_wcsph_dambreak_2d,     2, "DualSPHysics 00_GettingStarted: 2D dam break front tip (SalihBC + CP)"),
    BenchWCSPHCaseEntry(2, "Dambreak3D",     BENCH_WCSPH_CASE_GROUPS[1], "Dambreak3D.jl",     :run_bench_wcsph_dambreak_3d,     3, "DualSPHysics 02_Dambreak: 3D dam break & P1 pressure sensor (SalihBC + CP)"),
    BenchWCSPHCaseEntry(3, "Sloshing",       BENCH_WCSPH_CASE_GROUPS[1], "Sloshing.jl",       :run_bench_wcsph_sloshing,        3, "DualSPHysics 01_Sloshing: 3D rolling tank impact pressure (SalihBC + CP)"),

    # Group 2: Waves & Coastal Run-up
    BenchWCSPHCaseEntry(4, "WaveGeneration", BENCH_WCSPH_CASE_GROUPS[2], "WaveGeneration.jl", :run_bench_wcsph_wave_generation, 2, "DualSPHysics 03_WaveGeneration: 2D Stokes II regular waves (SalihBC + CP)"),
    BenchWCSPHCaseEntry(5, "WaveRunup",      BENCH_WCSPH_CASE_GROUPS[2], "WaveRunup.jl",      :run_bench_wcsph_wave_runup,      3, "DualSPHysics 04_WaveRunup: 3D wave run-up over armour slope (SalihBC + CP)"),

    # Group 3: Floating Bodies & Debris
    BenchWCSPHCaseEntry(6, "DriftingBox",    BENCH_WCSPH_CASE_GROUPS[3], "DriftingBox.jl",    :run_bench_wcsph_drifting_box,    2, "DualSPHysics 05_DriftingBox: 2D drifting box in regular waves (SalihBC + CP)"),
    BenchWCSPHCaseEntry(7, "MooredBox",      BENCH_WCSPH_CASE_GROUPS[3], "MooredBox.jl",      :run_bench_wcsph_moored_box,      3, "DualSPHysics 06_MooredBox: 3D moored floating box in waves (SalihBC + CP)"),
    BenchWCSPHCaseEntry(8, "HeaveDecay",     BENCH_WCSPH_CASE_GROUPS[3], "HeaveDecay.jl",     :run_bench_wcsph_heave_decay,     3, "DualSPHysics 07_HeaveDecay: 3D cylindrical buoy free heave decay (SalihBC + CP)"),
    BenchWCSPHCaseEntry(9, "DambreakDebris", BENCH_WCSPH_CASE_GROUPS[3], "DambreakDebris.jl", :run_bench_wcsph_dambreak_debris, 3, "DualSPHysics 08_DambreakDebris: 3D dam break advecting 3 debris boxes (SalihBC + CP)"),
]

function print_bench_wcsph_catalog(io::IO = stdout)
    println(io, "Available DualSPHysics Benchmarks — Improved WCSPH (SalihBC + ConservativePressure, $(length(BENCH_WCSPH_CASE_CATALOG)) cases — select up to $MAX_BENCH_WCSPH_CASES_AT_ONCE at a time):")
    for group in BENCH_WCSPH_CASE_GROUPS
        println(io, "\n  ■ ", group)
        for c in BENCH_WCSPH_CASE_CATALOG
            c.group == group || continue
            @printf(io, "    [%2d] %-18s (%dD) — %s\n", c.index, c.id, c.dims, c.summary)
        end
    end
    println(io)
    return nothing
end

function resolve_bench_wcsph_selection(tokens::AbstractVector{<:AbstractString}; max_cases::Int = MAX_BENCH_WCSPH_CASES_AT_ONCE)
    cleaned = filter(!isempty, strip.(tokens))
    isempty(cleaned) && throw(ArgumentError("Select at least 1 benchmark case (up to $max_cases at a time)."))
    by_id = Dict(lowercase(c.id) => c for c in BENCH_WCSPH_CASE_CATALOG)
    for c in BENCH_WCSPH_CASE_CATALOG
        by_id[lowercase(splitext(c.script)[1])] = c
    end
    selected = BenchWCSPHCaseEntry[]
    seen = Set{Int}()
    for tok in cleaned
        idx = tryparse(Int, tok)
        entry = if idx !== nothing
            (1 <= idx <= length(BENCH_WCSPH_CASE_CATALOG)) ||
                throw(ArgumentError("Case index $idx is out of range 1..$(length(BENCH_WCSPH_CASE_CATALOG))."))
            BENCH_WCSPH_CASE_CATALOG[idx]
        else
            key = lowercase(endswith(lowercase(tok), ".jl") ? tok[1:(end - 3)] : tok)
            haskey(by_id, key) || throw(ArgumentError("Unknown benchmark case '$tok'. Run with --list to see available cases."))
            by_id[key]
        end
        if !(entry.index in seen)
            push!(seen, entry.index)
            push!(selected, entry)
        end
    end
    length(selected) <= max_cases || throw(ArgumentError(
        "Selected $(length(selected)) benchmark cases; please select at most $max_cases at a time.",
    ))
    return selected
end

resolve_bench_wcsph_selection(spec::AbstractString; kwargs...) =
    resolve_bench_wcsph_selection(split(spec, ','); kwargs...)

function prompt_bench_wcsph_selection(; max_cases::Int = MAX_BENCH_WCSPH_CASES_AT_ONCE)
    group_labels = String[
        "All Groups ($(length(BENCH_WCSPH_CASE_CATALOG)) cases)",
        ["$g ($(count(c -> c.group == g, BENCH_WCSPH_CASE_CATALOG)) cases)" for g in BENCH_WCSPH_CASE_GROUPS]...,
    ]
    println("\nSelect a Benchmark (SalihBC WCSPH) list-group (↑/↓ and Enter, q to cancel):")
    grp_choice = request(RadioMenu(group_labels; pagesize = length(group_labels)))
    grp_choice <= 0 && return BenchWCSPHCaseEntry[]

    pool = grp_choice == 1 ? BENCH_WCSPH_CASE_CATALOG :
        filter(c -> c.group == BENCH_WCSPH_CASE_GROUPS[grp_choice - 1], BENCH_WCSPH_CASE_CATALOG)
    options = [
        @sprintf("[%2d] %-18s (%dD · %s) — %s", c.index, c.id, c.dims, c.group, c.summary)
        for c in pool
    ]

    while true
        println("\nToggle 1 to $max_cases benchmark cases (Space/Enter to toggle, d when done, q to cancel):")
        picked = sort!(collect(request(MultiSelectMenu(options; pagesize = min(12, length(options))))))
        isempty(picked) && return BenchWCSPHCaseEntry[]
        if length(picked) > max_cases
            println("  ⚠ You selected $(length(picked)) cases. Please select at most $max_cases at a time.")
            continue
        end
        return [pool[i] for i in picked]
    end
end

function make_bench_wcsph_module(tag::AbstractString)
    mod = Module(Symbol("BenchWCSPHBatch_", tag))
    Core.eval(mod, :(eval(x) = Core.eval($mod, x)))
    Core.eval(mod, :(include(x) = Base.include($mod, x)))
    Core.eval(mod, :(const RUN_BENCH_WCSPH_LOADER = true))
    return mod
end

function run_selected_bench_wcsph_cases(
    entries::AbstractVector{BenchWCSPHCaseEntry};
    duration::Union{Nothing, Real} = nothing,
    visualize::Union{Nothing, Bool} = nothing,
    live_viewer::Union{Nothing, Bool} = nothing,
    save_root::Union{Nothing, AbstractString} = nothing,
)
    1 <= length(entries) <= MAX_BENCH_WCSPH_CASES_AT_ONCE || throw(ArgumentError(
        "Expected 1 to $MAX_BENCH_WCSPH_CASES_AT_ONCE benchmark cases per batch, got $(length(entries)).",
    ))
    vis_flag = visualize === nothing ? false : visualize

    results = NamedTuple[]
    for (k, entry) in enumerate(entries)
        println("\n================================================================================")
        @printf("Running Benchmark Improved WCSPH [%d/%d]: [%d] %s (%s)\n", k, length(entries), entry.index, entry.id, entry.script)
        println("================================================================================")
        script_path = joinpath(@__DIR__, entry.script)
        env_overrides = Pair{String, Union{String, Nothing}}[]
        duration !== nothing && push!(env_overrides, "SPH_WCSPH_DURATION" => string(Float64(duration)))
        push!(env_overrides, "SPH_WCSPH_VISUALIZE" => string(vis_flag))
        live_viewer !== nothing && push!(env_overrides, "SPH_LIVE_VIEWER" => string(live_viewer))
        if save_root !== nothing
            push!(env_overrides, "SPH_WCSPH_SAVE_DIR" => joinpath(abspath(save_root), lowercase(entry.id)))
        end

        t0 = time()
        res = withenv(env_overrides...) do
            mod = make_bench_wcsph_module("$(entry.id)_$(k)")
            Base.include(mod, script_path)
            fn = Base.invokelatest(getfield, mod, entry.entry_fn)
            Base.invokelatest(fn)
        end
        elapsed = time() - t0
        CUDA.functional() && CUDA.reclaim()
        @printf("Finished [%d] %s in %.2f s\n", entry.index, entry.id, elapsed)
        push!(results, (; entry, result = res, elapsed_seconds = elapsed))
    end
    return results
end

function _parse_bench_wcsph_cli(args::AbstractVector{<:AbstractString})
    list_only = false; select_spec = nothing; duration = nothing
    visualize = nothing; live_viewer = nothing; save_root = nothing
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg in ("--list", "-l")
            list_only = true
        elseif arg in ("--select", "-s")
            i < length(args) || throw(ArgumentError("--select requires comma-separated case IDs or indices"))
            i += 1; select_spec = args[i]
        elseif startswith(arg, "--select=")
            select_spec = split(arg, '='; limit = 2)[2]
        elseif arg == "--duration"
            i < length(args) || throw(ArgumentError("--duration requires a positive number in seconds"))
            i += 1; duration = parse(Float64, args[i])
        elseif startswith(arg, "--duration=")
            duration = parse(Float64, split(arg, '='; limit = 2)[2])
        elseif arg == "--no-visualize"
            visualize = false
        elseif arg == "--visualize"
            visualize = true
        elseif arg == "--live-viewer"
            live_viewer = true
        elseif arg == "--save-root"
            i < length(args) || throw(ArgumentError("--save-root requires a directory path"))
            i += 1; save_root = args[i]
        elseif arg in ("--help", "-h")
            print_bench_wcsph_catalog()
            println("Usage: julia --project=gpu_version gpu_version/benchmark/WCSPH/RunWCSPH.jl [--list] [--select id1,id2,...] [--duration sec] [--no-visualize] [--live-viewer]")
            return (; help = true, list_only, select_spec, duration, visualize, live_viewer, save_root)
        else
            select_spec = select_spec === nothing ? arg : string(select_spec, ",", arg)
        end
        i += 1
    end
    return (; help = false, list_only, select_spec, duration, visualize, live_viewer, save_root)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    opts = _parse_bench_wcsph_cli(ARGS)
    if opts.help
        # Help already printed
    elseif opts.list_only
        print_bench_wcsph_catalog()
    elseif opts.select_spec !== nothing
        chosen = resolve_bench_wcsph_selection(opts.select_spec)
        run_selected_bench_wcsph_cases(chosen; duration = opts.duration, visualize = opts.visualize,
            live_viewer = opts.live_viewer, save_root = opts.save_root)
    elseif stdin isa Base.TTY
        chosen = prompt_bench_wcsph_selection()
        isempty(chosen) ? println("No benchmark cases selected.") :
            run_selected_bench_wcsph_cases(chosen; duration = opts.duration, visualize = opts.visualize,
                live_viewer = opts.live_viewer, save_root = opts.save_root)
    else
        print_bench_wcsph_catalog()
        println("Pass --select <case1,case2,...> (up to $MAX_BENCH_WCSPH_CASES_AT_ONCE cases) when stdin is non-interactive.")
    end
end
