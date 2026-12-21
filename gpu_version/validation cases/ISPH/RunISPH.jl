# Interactive & CLI list-group selector for running up to 5 SPHERIC validation cases
# using matrix-free GPU ISPH (`ISPHTimeStepping`).
#
# Interactive menu:
#     julia --project=gpu_version "gpu_version/validation cases/ISPH/RunISPH.jl"
#
# List all 11 SPHERIC validation cases:
#     julia --project=gpu_version "gpu_version/validation cases/ISPH/RunISPH.jl" --list
#
# Run up to 5 selected cases by index or ID:
#     julia --project=gpu_version "gpu_version/validation cases/ISPH/RunISPH.jl" --select LidDrivenCavity,MovingSquare,WetBedDamBreak --duration 0.2 --no-visualize

using SPHExampleGPU
using CUDA
using Printf
using REPL.TerminalMenus

const MAX_VAL_ISPH_CASES_AT_ONCE = 5

struct ValISPHCaseEntry
    index::Int
    id::String
    group::String
    script::String
    entry_fn::Symbol
    dims::Int
    summary::String
end

const VAL_ISPH_CASE_GROUPS = (
    "Internal & Periodic Shear Flows",
    "Dam Breaks & Violent Impacts",
    "Waves & Floating-Body Interactions",
)

const VAL_ISPH_CASE_CATALOG = ValISPHCaseEntry[
    # Group 1: Internal & Periodic Shear Flows
    ValISPHCaseEntry(1,  "LidDrivenCavity",     VAL_ISPH_CASE_GROUPS[1], "LidDrivenCavity.jl",     :run_val_isph_lid_driven_cavity,     2, "SPHERIC Test 03: 2D cavity (multigrid ISPH + implicit viscous)"),
    ValISPHCaseEntry(2,  "RippledBed",          VAL_ISPH_CASE_GROUPS[1], "RippledBed.jl",          :run_val_isph_rippled_bed,           2, "SPHERIC Test 04: 2D oscillatory flow over rippled bed (multigrid ISPH)"),
    ValISPHCaseEntry(3,  "MovingSquare",        VAL_ISPH_CASE_GROUPS[1], "MovingSquare.jl",        :run_val_isph_moving_square,         2, "SPHERIC Test 06: 2D moving square drag benchmark (multigrid ISPH)"),
    ValISPHCaseEntry(4,  "TaylorGreenVortex",   VAL_ISPH_CASE_GROUPS[1], "TaylorGreenVortex.jl",   :run_val_isph_taylor_green_vortex,   2, "SPHERIC Test 22: 2D bi-periodic Taylor-Green vortex (ISPH)"),

    # Group 2: Dam Breaks & Violent Impacts
    ValISPHCaseEntry(5,  "DamBreak3DObstacle",  VAL_ISPH_CASE_GROUPS[2], "DamBreak3DObstacle.jl",  :run_val_isph_dambreak_3d_obstacle,  3, "SPHERIC Test 02: 3D MARIN dam break impacting box obstacle (free-surface ISPH)"),
    ValISPHCaseEntry(6,  "WetBedDamBreak",      VAL_ISPH_CASE_GROUPS[2], "WetBedDamBreak.jl",      :run_val_isph_wet_bed_dambreak,      2, "SPHERIC Test 05: 2D wet-bed dam break with rising gate (free-surface ISPH)"),
    ValISPHCaseEntry(7,  "SloshingImpact",      VAL_ISPH_CASE_GROUPS[2], "SloshingImpact.jl",      :run_val_isph_sloshing_impact,       2, "SPHERIC Test 10: 2D rolling sloshing tank wave impact (free-surface ISPH)"),

    # Group 3: Waves & Floating-Body Interactions
    ValISPHCaseEntry(8,  "FloatingBodyWaves",   VAL_ISPH_CASE_GROUPS[3], "FloatingBodyWaves.jl",   :run_val_isph_floating_body_waves,   2, "SPHERIC Test 12: 2D floating box in nonlinear wave packet (free-surface ISPH)"),
    ValISPHCaseEntry(9,  "PerforatedBreakwater",VAL_ISPH_CASE_GROUPS[3], "PerforatedBreakwater.jl",:run_val_isph_perforated_breakwater, 2, "SPHERIC Test 13: 2D regular waves on perforated caisson breakwater (ISPH)"),
    ValISPHCaseEntry(10, "FreeHeave2D",         VAL_ISPH_CASE_GROUPS[3], "FreeHeave2D.jl",         :run_val_isph_free_heave_2d,         2, "SPHERIC Test 14 (2D): curved floating body free heave (free-surface ISPH)"),
    ValISPHCaseEntry(11, "FreeHeave3D",         VAL_ISPH_CASE_GROUPS[3], "FreeHeave3D.jl",         :run_val_isph_free_heave_3d,         3, "SPHERIC Test 14 (3D): 3D curved floating body free heave (free-surface ISPH)"),
]

function print_val_isph_catalog(io::IO = stdout)
    println(io, "Available SPHERIC Validation Cases — GPU ISPH ($(length(VAL_ISPH_CASE_CATALOG)) cases — select up to $MAX_VAL_ISPH_CASES_AT_ONCE at a time):")
    for group in VAL_ISPH_CASE_GROUPS
        println(io, "\n  ■ ", group)
        for c in VAL_ISPH_CASE_CATALOG
            c.group == group || continue
            @printf(io, "    [%2d] %-22s (%dD) — %s\n", c.index, c.id, c.dims, c.summary)
        end
    end
    println(io)
    return nothing
end

function resolve_val_isph_selection(tokens::AbstractVector{<:AbstractString}; max_cases::Int = MAX_VAL_ISPH_CASES_AT_ONCE)
    cleaned = filter(!isempty, strip.(tokens))
    isempty(cleaned) && throw(ArgumentError("Select at least 1 validation case (up to $max_cases at a time)."))
    by_id = Dict(lowercase(c.id) => c for c in VAL_ISPH_CASE_CATALOG)
    for c in VAL_ISPH_CASE_CATALOG
        by_id[lowercase(splitext(c.script)[1])] = c
    end
    selected = ValISPHCaseEntry[]
    seen = Set{Int}()
    for tok in cleaned
        idx = tryparse(Int, tok)
        entry = if idx !== nothing
            (1 <= idx <= length(VAL_ISPH_CASE_CATALOG)) ||
                throw(ArgumentError("Case index $idx is out of range 1..$(length(VAL_ISPH_CASE_CATALOG))."))
            VAL_ISPH_CASE_CATALOG[idx]
        else
            key = lowercase(endswith(lowercase(tok), ".jl") ? tok[1:(end - 3)] : tok)
            haskey(by_id, key) || throw(ArgumentError("Unknown validation case '$tok'. Run with --list to see available cases."))
            by_id[key]
        end
        if !(entry.index in seen)
            push!(seen, entry.index)
            push!(selected, entry)
        end
    end
    length(selected) <= max_cases || throw(ArgumentError(
        "Selected $(length(selected)) validation cases; please select at most $max_cases at a time.",
    ))
    return selected
end

resolve_val_isph_selection(spec::AbstractString; kwargs...) =
    resolve_val_isph_selection(split(spec, ','); kwargs...)

function prompt_val_isph_selection(; max_cases::Int = MAX_VAL_ISPH_CASES_AT_ONCE)
    group_labels = String[
        "All Groups ($(length(VAL_ISPH_CASE_CATALOG)) cases)",
        ["$g ($(count(c -> c.group == g, VAL_ISPH_CASE_CATALOG)) cases)" for g in VAL_ISPH_CASE_GROUPS]...,
    ]
    println("\nSelect a SPHERIC Validation (ISPH) list-group (↑/↓ and Enter, q to cancel):")
    grp_choice = request(RadioMenu(group_labels; pagesize = length(group_labels)))
    grp_choice <= 0 && return ValISPHCaseEntry[]

    pool = grp_choice == 1 ? VAL_ISPH_CASE_CATALOG :
        filter(c -> c.group == VAL_ISPH_CASE_GROUPS[grp_choice - 1], VAL_ISPH_CASE_CATALOG)
    options = [
        @sprintf("[%2d] %-22s (%dD · %s) — %s", c.index, c.id, c.dims, c.group, c.summary)
        for c in pool
    ]

    while true
        println("\nToggle 1 to $max_cases validation cases (Space/Enter to toggle, d when done, q to cancel):")
        picked = sort!(collect(request(MultiSelectMenu(options; pagesize = min(14, length(options))))))
        isempty(picked) && return ValISPHCaseEntry[]
        if length(picked) > max_cases
            println("  ⚠ You selected $(length(picked)) cases. Please select at most $max_cases at a time.")
            continue
        end
        return [pool[i] for i in picked]
    end
end

function make_val_isph_module(tag::AbstractString)
    mod = Module(Symbol("ValISPHBatch_", tag))
    Core.eval(mod, :(eval(x) = Core.eval($mod, x)))
    Core.eval(mod, :(include(x) = Base.include($mod, x)))
    Core.eval(mod, :(const RUN_VAL_ISPH_LOADER = true))
    return mod
end

function run_selected_val_isph_cases(
    entries::AbstractVector{ValISPHCaseEntry};
    duration::Union{Nothing, Real} = nothing,
    visualize::Union{Nothing, Bool} = nothing,
    open_log_file::Union{Nothing, Bool} = nothing,
    live_viewer::Union{Nothing, Bool} = nothing,
    save_root::Union{Nothing, AbstractString} = nothing,
)
    1 <= length(entries) <= MAX_VAL_ISPH_CASES_AT_ONCE || throw(ArgumentError(
        "Expected 1 to $MAX_VAL_ISPH_CASES_AT_ONCE validation cases per batch, got $(length(entries)).",
    ))
    vis_flag = visualize === nothing ? (length(entries) == 1 ? nothing : false) : visualize
    log_flag = open_log_file === nothing ? (length(entries) == 1 ? nothing : false) : open_log_file

    results = NamedTuple[]
    for (k, entry) in enumerate(entries)
        println("\n================================================================================")
        @printf("Running Validation ISPH [%d/%d]: [%d] %s (%s)\n", k, length(entries), entry.index, entry.id, entry.script)
        println("================================================================================")
        script_path = joinpath(@__DIR__, entry.script)
        env_overrides = Pair{String, Union{String, Nothing}}[]
        duration !== nothing && push!(env_overrides, "SPH_ISPH_DURATION" => string(Float64(duration)))
        vis_flag !== nothing && push!(env_overrides, "SPH_ISPH_VISUALIZE" => string(vis_flag))
        log_flag !== nothing && push!(env_overrides, "SPH_ISPH_OPEN_LOG" => string(log_flag))
        live_viewer !== nothing && push!(env_overrides, "SPH_LIVE_VIEWER" => string(live_viewer))
        if save_root !== nothing
            push!(env_overrides, "SPH_ISPH_SAVE_DIR" => joinpath(abspath(save_root), lowercase(entry.id)))
        end

        t0 = time()
        res = withenv(env_overrides...) do
            mod = make_val_isph_module("$(entry.id)_$(k)")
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

function _parse_val_isph_cli(args::AbstractVector{<:AbstractString})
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
            print_val_isph_catalog()
            println("Usage: julia --project=gpu_version \"gpu_version/validation cases/ISPH/RunISPH.jl\" [--list] [--select id1,id2,...] [--duration sec] [--no-visualize] [--live-viewer]")
            return (; help = true, list_only, select_spec, duration, visualize, live_viewer, save_root)
        else
            select_spec = select_spec === nothing ? arg : string(select_spec, ",", arg)
        end
        i += 1
    end
    return (; help = false, list_only, select_spec, duration, visualize, live_viewer, save_root)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    opts = _parse_val_isph_cli(ARGS)
    if opts.help
        # Help already printed
    elseif opts.list_only
        print_val_isph_catalog()
    elseif opts.select_spec !== nothing
        chosen = resolve_val_isph_selection(opts.select_spec)
        run_selected_val_isph_cases(chosen; duration = opts.duration, visualize = opts.visualize,
            open_log_file = opts.visualize, live_viewer = opts.live_viewer, save_root = opts.save_root)
    elseif stdin isa Base.TTY
        chosen = prompt_val_isph_selection()
        isempty(chosen) ? println("No validation cases selected.") :
            run_selected_val_isph_cases(chosen; duration = opts.duration, visualize = opts.visualize,
                open_log_file = opts.visualize, live_viewer = opts.live_viewer, save_root = opts.save_root)
    else
        print_val_isph_catalog()
        println("Pass --select <case1,case2,...> (up to $MAX_VAL_ISPH_CASES_AT_ONCE cases) when stdin is non-interactive.")
    end
end
