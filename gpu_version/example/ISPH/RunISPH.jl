# Interactive & CLI list-group selector for running up to 5 ISPH cases at a time.
#
# Interactive menu (select a group or view all, then toggle up to 5 cases):
#     julia --project=gpu_version gpu_version/example/ISPH/RunISPH.jl
#
# List all available ISPH cases grouped by category:
#     julia --project=gpu_version gpu_version/example/ISPH/RunISPH.jl --list
#
# Run up to 5 selected cases by index or case ID (in one warmed CUDA session):
#     julia --project=gpu_version gpu_version/example/ISPH/RunISPH.jl --select 1,8,9
#     julia --project=gpu_version gpu_version/example/ISPH/RunISPH.jl --select Dambreak2dMDBC,MovingSquare2d,LidDrivenCavity2d
#
# Optional flags:
#     --duration <seconds>   Override simulation duration for every selected case
#     --no-visualize         Skip auto-opening ParaView / log windows between batch runs
#     --live-viewer          Stream runs into LiveViewer

using SPHExampleGPU
using CUDA
using Printf
using REPL.TerminalMenus

const MAX_ISPH_CASES_AT_ONCE = 5

struct ISPHCaseEntry
    index::Int
    id::String
    group::String
    script::String
    entry_fn::Symbol
    dims::Int
    summary::String
end

const ISPH_CASE_GROUPS = (
    "Dam Breaks & Hydrostatics",
    "Enclosed, Periodic & Open-Boundary Flows",
    "Waves, Damping & Variable Resolution",
    "Floating Bodies, Motors & Multibody FSI",
)

const ISPH_CASE_CATALOG = ISPHCaseEntry[
    # Group 1: Dam Breaks & Hydrostatics
    ISPHCaseEntry(1,  "Dambreak2dMDBC",             ISPH_CASE_GROUPS[1], "Dambreak2dMDBC.jl",             :run_isph_dambreak_2d,                 2, "2D dam break with SimpleMDBC ghost nodes"),
    ISPHCaseEntry(2,  "Dambreak3d",                 ISPH_CASE_GROUPS[1], "Dambreak3d.jl",                 :run_isph_dambreak_3d,                 3, "3D dam break in rectangular tank"),
    ISPHCaseEntry(3,  "DualGPUDamBreak3D",          ISPH_CASE_GROUPS[1], "DualGPUDamBreak3D.jl",          :run_isph_dual_gpu_dambreak_3d,        3, "3D distributed Dual-GPU dam break (GPUDualISPH)"),
    ISPHCaseEntry(4,  "StillWedgeMDBC",             ISPH_CASE_GROUPS[1], "StillWedgeMDBC.jl",             :run_isph_still_wedge,                 2, "2D hydrostatic tank with bottom wedge"),
    ISPHCaseEntry(5,  "StillWedgeMiddleSquareMDBC", ISPH_CASE_GROUPS[1], "StillWedgeMiddleSquareMDBC.jl", :run_isph_still_wedge_middle_square,   2, "2D hydrostatic wedge with central block"),
    ISPHCaseEntry(6,  "DucklingMDBC",               ISPH_CASE_GROUPS[1], "DucklingMDBC.jl",               :run_isph_duckling_mdbc,               3, "3D duckling tank with SimpleMDBC normals"),
    ISPHCaseEntry(7,  "DucklingMeasurements",       ISPH_CASE_GROUPS[1], "DucklingMeasurements.jl",       :run_isph_duckling_measurements,       3, "3D duckling tank with pressure/velocity/wave probes"),

    # Group 2: Enclosed, Periodic & Open-Boundary Flows
    ISPHCaseEntry(8,  "MovingSquare2d",             ISPH_CASE_GROUPS[2], "MovingSquare2d.jl",             :run_isph_moving_square_2d,            2, "2D moving square in closed tank (multigrid PPE)"),
    ISPHCaseEntry(9,  "LidDrivenCavity2d",          ISPH_CASE_GROUPS[2], "LidDrivenCavity2d.jl",          :run_isph_lid_driven_cavity_2d,        2, "2D Re=100 lid-driven cavity (implicit viscous + MG)"),
    ISPHCaseEntry(10, "Poiseuille2d",               ISPH_CASE_GROUPS[2], "Poiseuille2d.jl",               :run_isph_poiseuille_2d,               2, "2D periodic plane Poiseuille channel flow"),
    ISPHCaseEntry(11, "Periodicity2d",              ISPH_CASE_GROUPS[2], "Periodicity2d.jl",              :run_isph_periodicity_2d,              2, "2D shifted-periodic dam break over step & baffle"),
    ISPHCaseEntry(12, "SloshingTank",               ISPH_CASE_GROUPS[2], "SloshingTank.jl",               :run_isph_sloshing_tank,               2, "2D prescribed-rotation rolling sloshing tank"),
    ISPHCaseEntry(13, "ImpingingJet2d",             ISPH_CASE_GROUPS[2], "ImpingingJet2d.jl",             :run_isph_impinging_jet,               2, "2D open-boundary impinging jet on mDBC plate"),
    ISPHCaseEntry(14, "Boat3d",                     ISPH_CASE_GROUPS[2], "Boat3d.jl",                     :run_isph_boat_3d,                     3, "3D open-channel flow past fixed STL boat hull"),

    # Group 3: Waves, Damping & Variable Resolution
    ISPHCaseEntry(15, "WavesPiston2d",              ISPH_CASE_GROUPS[3], "WavesPiston2d.jl",              :run_isph_waves_piston,                2, "2D second-order regular/irregular piston wave flume"),
    ISPHCaseEntry(16, "WavemakerFile2d",            ISPH_CASE_GROUPS[3], "WavemakerFile2d.jl",            :run_isph_wavemaker_file_2d,           2, "2D CIEMito file-driven piston wavemaker & beach"),
    ISPHCaseEntry(17, "Wavemaker3d",                ISPH_CASE_GROUPS[3], "Wavemaker3d.jl",                :run_isph_wavemaker_3d,                3, "3D sinusoidal piston wavemaker & sloping beach"),
    ISPHCaseEntry(18, "WaveRunup3d",                ISPH_CASE_GROUPS[3], "WaveRunup3d.jl",                :run_isph_wave_runup_3d,               3, "3D wave run-up on slope & 98 STL armour blocks"),
    ISPHCaseEntry(19, "Bathymetry2d",               ISPH_CASE_GROUPS[3], "Bathymetry2d.jl",               :run_isph_bathymetry_2d,               2, "2D regular waves shoaling over surveyed bathymetry"),
    ISPHCaseEntry(20, "Damping",                    ISPH_CASE_GROUPS[3], "Damping.jl",                    :run_isph_damping_case20,              3, "3D planar/angled/box/cylindrical wave damping"),
    ISPHCaseEntry(21, "RZFlow2d",                   ISPH_CASE_GROUPS[3], "RZFlow2d.jl",                   :run_isph_rz_flow_2d,                  2, "2D recirculating barrier flow with UniformFlowZone"),
    ISPHCaseEntry(22, "VResolutionDamBreak2d",      ISPH_CASE_GROUPS[3], "VResolutionDamBreak2d.jl",      :run_isph_vresolution_dambreak_2d,     2, "2D coupled coarse/fine variable-resolution ISPH"),

    # Group 4: Floating Bodies, Motors & Multibody FSI
    ISPHCaseEntry(23, "FloatingCylinder2d",         ISPH_CASE_GROUPS[4], "FloatingCylinder2d.jl",         :run_isph_floating_cylinder_2d,        2, "2D sinking floating cylinder (RelativeWeight = 1.2)"),
    ISPHCaseEntry(24, "MultipleFloatingCylinders2d",ISPH_CASE_GROUPS[4], "MultipleFloatingCylinders2d.jl",:run_isph_multiple_floating_cylinders, 2, "2D four floating cylinders with varying densities"),
    ISPHCaseEntry(25, "FloatingBox3d",              ISPH_CASE_GROUPS[4], "FloatingBox3d.jl",              :run_isph_floating_box_3d,             3, "3D floating box in periodic piston wave tank"),
    ISPHCaseEntry(26, "FloatingWavesFlap2d",        ISPH_CASE_GROUPS[4], "FloatingWavesFlap2d.jl",        :run_isph_floating_waves_flap_2d,      2, "2D floating box in flap-generated nonlinear waves"),
    ISPHCaseEntry(27, "FloatingWavesPiston2d",      ISPH_CASE_GROUPS[4], "FloatingWavesPiston2d.jl",      :run_isph_floating_waves_piston_2d,    2, "2D floating box in regular piston waves"),
    ISPHCaseEntry(28, "ExternalForces",             ISPH_CASE_GROUPS[4], "ExternalForces.jl",             :run_isph_external_forces_3d,          3, "3D container & sphere under linear/angular forces"),
    ISPHCaseEntry(29, "WheelPeriodic3d",            ISPH_CASE_GROUPS[4], "WheelPeriodic3d.jl",            :run_isph_wheel_periodic_3d,           3, "3D motor-driven paddle wheel in periodic trough"),
    ISPHCaseEntry(30, "PointAbsorber2d",            ISPH_CASE_GROUPS[4], "PointAbsorber2d.jl",            :run_isph_point_absorber_2d,           2, "2D heaving point absorber with spring / PTO"),
    ISPHCaseEntry(31, "Pelamis2d",                  ISPH_CASE_GROUPS[4], "Pelamis2d.jl",                  :run_isph_pelamis_2d,                  2, "2D 4-segment hinged Pelamis wave energy converter"),
    ISPHCaseEntry(32, "FlexibleGate2d",             ISPH_CASE_GROUPS[4], "FlexibleGate2d.jl",             :run_isph_flexible_gate_2d,            2, "2D 5-link elastic-hinge gate under hydrostatics"),
    ISPHCaseEntry(33, "CurrentWheelPulley2d",       ISPH_CASE_GROUPS[4], "CurrentWheelPulley2d.jl",       :run_isph_current_wheel_2d,            2, "2D open-channel current wheel & pulley"),
    ISPHCaseEntry(34, "DamBreakCubes3d",            ISPH_CASE_GROUPS[4], "DamBreakCubes3d.jl",            :run_isph_dambreak_cubes_3d,           3, "3D dam break impacting rigid cubes with contacts"),
    ISPHCaseEntry(35, "OWSC3d",                     ISPH_CASE_GROUPS[4], "OWSC3d.jl",                     :run_isph_owsc_3d,                     3, "3D oscillating wave surge converter flap"),
    ISPHCaseEntry(36, "WaterMill3d",                ISPH_CASE_GROUPS[4], "WaterMill3d.jl",                :run_isph_water_mill_3d,               3, "3D water-driven mill wheel with 5 damped hinges"),
    ISPHCaseEntry(37, "ExternalVelocityShip2d",     ISPH_CASE_GROUPS[4], "ExternalVelocityShip2d.jl",     :run_isph_external_velocity_ship_2d,   2, "2D paddle-propelled ship hull with motor & hinge"),
]

"""Print all available ISPH cases organized by list-group."""
function print_isph_catalog(io::IO = stdout)
    println(io, "Available GPU ISPH Cases ($(length(ISPH_CASE_CATALOG)) cases across $(length(ISPH_CASE_GROUPS)) groups — select up to $MAX_ISPH_CASES_AT_ONCE at a time):")
    for group in ISPH_CASE_GROUPS
        println(io, "\n  ■ ", group)
        for c in ISPH_CASE_CATALOG
            c.group == group || continue
            @printf(io, "    [%2d] %-28s (%dD) — %s\n", c.index, c.id, c.dims, c.summary)
        end
    end
    println(io)
    return nothing
end

"""Resolve a comma-separated selection string or vector of tokens (1-based indices or case IDs), enforcing 1..5 cases."""
function resolve_isph_selection(tokens::AbstractVector{<:AbstractString}; max_cases::Int = MAX_ISPH_CASES_AT_ONCE)
    cleaned = filter(!isempty, strip.(tokens))
    isempty(cleaned) && throw(ArgumentError("Select at least 1 ISPH case (up to $max_cases at a time)."))
    by_id = Dict(lowercase(c.id) => c for c in ISPH_CASE_CATALOG)
    for c in ISPH_CASE_CATALOG
        by_id[lowercase(splitext(c.script)[1])] = c
    end
    selected = ISPHCaseEntry[]
    seen = Set{Int}()
    for tok in cleaned
        idx = tryparse(Int, tok)
        entry = if idx !== nothing
            (1 <= idx <= length(ISPH_CASE_CATALOG)) ||
                throw(ArgumentError("Case index $idx is out of range 1..$(length(ISPH_CASE_CATALOG))."))
            ISPH_CASE_CATALOG[idx]
        else
            key = lowercase(endswith(lowercase(tok), ".jl") ? tok[1:(end - 3)] : tok)
            haskey(by_id, key) || throw(ArgumentError("Unknown ISPH case '$tok'. Run with --list to see available cases."))
            by_id[key]
        end
        if !(entry.index in seen)
            push!(seen, entry.index)
            push!(selected, entry)
        end
    end
    length(selected) <= max_cases || throw(ArgumentError(
        "Selected $(length(selected)) ISPH cases; please select at most $max_cases at a time.",
    ))
    return selected
end

resolve_isph_selection(spec::AbstractString; kwargs...) =
    resolve_isph_selection(split(spec, ','); kwargs...)

"""Interactively choose a list-group and select up to `MAX_ISPH_CASES_AT_ONCE` (5) ISPH cases."""
function prompt_isph_selection(; max_cases::Int = MAX_ISPH_CASES_AT_ONCE)
    group_labels = String[
        "All Groups ($(length(ISPH_CASE_CATALOG)) cases)",
        ["$g ($(count(c -> c.group == g, ISPH_CASE_CATALOG)) cases)" for g in ISPH_CASE_GROUPS]...,
    ]
    println("\nSelect an ISPH case list-group (↑/↓ and Enter, q to cancel):")
    grp_choice = request(RadioMenu(group_labels; pagesize = length(group_labels)))
    grp_choice <= 0 && return ISPHCaseEntry[]

    pool = grp_choice == 1 ? ISPH_CASE_CATALOG :
        filter(c -> c.group == ISPH_CASE_GROUPS[grp_choice - 1], ISPH_CASE_CATALOG)
    options = [
        @sprintf("[%2d] %-28s (%dD · %s) — %s", c.index, c.id, c.dims, c.group, c.summary)
        for c in pool
    ]

    while true
        println("\nToggle 1 to $max_cases ISPH cases (Space/Enter to toggle, d when done, q to cancel):")
        picked = sort!(collect(request(MultiSelectMenu(options; pagesize = min(18, length(options))))))
        isempty(picked) && return ISPHCaseEntry[]
        if length(picked) > max_cases
            println("  ⚠ You selected $(length(picked)) cases. Please select at most $max_cases at a time.")
            continue
        end
        return [pool[i] for i in picked]
    end
end

function make_isph_case_module(tag::AbstractString)
    mod = Module(Symbol("ISPHBatch_", tag))
    Core.eval(mod, :(eval(x) = Core.eval($mod, x)))
    Core.eval(mod, :(include(x) = Base.include($mod, x)))
    Core.eval(mod, :(const RUN_ISPH_CASES_LOADER = true))
    return mod
end

"""Load and run a batch of 1..5 `ISPHCaseEntry` items sequentially in isolated modules within the current Julia process."""
function run_selected_isph_cases(
    entries::AbstractVector{ISPHCaseEntry};
    duration::Union{Nothing, Real} = nothing,
    visualize::Union{Nothing, Bool} = nothing,
    open_log_file::Union{Nothing, Bool} = nothing,
    live_viewer::Union{Nothing, Bool} = nothing,
    save_root::Union{Nothing, AbstractString} = nothing,
)
    1 <= length(entries) <= MAX_ISPH_CASES_AT_ONCE || throw(ArgumentError(
        "Expected 1 to $MAX_ISPH_CASES_AT_ONCE ISPH cases per batch, got $(length(entries)).",
    ))

    # Default to non-blocking batch mode (no ParaView/log popups) when running multiple cases unless overridden.
    vis_flag = visualize === nothing ? (length(entries) == 1 ? nothing : false) : visualize
    log_flag = open_log_file === nothing ? (length(entries) == 1 ? nothing : false) : open_log_file

    results = NamedTuple[]
    for (k, entry) in enumerate(entries)
        println("\n================================================================================")
        @printf("Running ISPH batch [%d/%d]: [%d] %s (%s)\n", k, length(entries), entry.index, entry.id, entry.script)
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
            mod = make_isph_case_module("$(entry.id)_$(k)")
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

function _parse_isph_cli(args::AbstractVector{<:AbstractString})
    list_only = false
    select_spec = nothing
    duration = nothing
    visualize = nothing
    live_viewer = nothing
    save_root = nothing
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg in ("--list", "-l")
            list_only = true
        elseif arg in ("--select", "-s")
            i < length(args) || throw(ArgumentError("--select requires comma-separated case IDs or indices"))
            i += 1
            select_spec = args[i]
        elseif startswith(arg, "--select=")
            select_spec = split(arg, '='; limit = 2)[2]
        elseif arg == "--duration"
            i < length(args) || throw(ArgumentError("--duration requires a positive number in seconds"))
            i += 1
            duration = parse(Float64, args[i])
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
            i += 1
            save_root = args[i]
        elseif arg in ("--help", "-h")
            print_isph_catalog()
            println("Usage: julia --project=gpu_version gpu_version/example/ISPH/RunISPH.jl [--list] [--select id1,id2,...] [--duration sec] [--no-visualize] [--live-viewer]")
            return (; help = true, list_only, select_spec, duration, visualize, live_viewer, save_root)
        else
            # Allow bare positional comma-separated or space-separated case IDs/indices (up to 5)
            select_spec = select_spec === nothing ? arg : string(select_spec, ",", arg)
        end
        i += 1
    end
    return (; help = false, list_only, select_spec, duration, visualize, live_viewer, save_root)
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    opts = _parse_isph_cli(ARGS)
    if opts.help
        # Help already printed
    elseif opts.list_only
        print_isph_catalog()
    elseif opts.select_spec !== nothing
        chosen = resolve_isph_selection(opts.select_spec)
        run_selected_isph_cases(
            chosen;
            duration = opts.duration,
            visualize = opts.visualize,
            open_log_file = opts.visualize,
            live_viewer = opts.live_viewer,
            save_root = opts.save_root,
        )
    elseif stdin isa Base.TTY
        chosen = prompt_isph_selection()
        if isempty(chosen)
            println("No ISPH cases selected.")
        else
            run_selected_isph_cases(
                chosen;
                duration = opts.duration,
                visualize = opts.visualize,
                open_log_file = opts.visualize,
                live_viewer = opts.live_viewer,
                save_root = opts.save_root,
            )
        end
    else
        print_isph_catalog()
        println("Pass --select <case1,case2,...> (up to $MAX_ISPH_CASES_AT_ONCE cases) when stdin is non-interactive.")
    end
end
