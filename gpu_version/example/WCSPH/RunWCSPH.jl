# Interactive & CLI list-group selector for running up to 5 improved WCSPH
# (`SalihBC` + `ConservativePressure`) cases at a time.
#
# Interactive menu (select a group or view all, then toggle up to 5 cases):
#     julia --project=gpu_version gpu_version/example/WCSPH/RunWCSPH.jl
#
# List all available improved WCSPH cases grouped by category:
#     julia --project=gpu_version gpu_version/example/WCSPH/RunWCSPH.jl --list
#
# Run up to 5 selected cases by index or case ID (in one warmed CUDA session):
#     julia --project=gpu_version gpu_version/example/WCSPH/RunWCSPH.jl --select 1,8,9
#     julia --project=gpu_version gpu_version/example/WCSPH/RunWCSPH.jl --select Dambreak2dMDBC,MovingSquare2d,LidDrivenCavity2d
#
# Optional flags:
#     --duration <seconds>   Override simulation duration for every selected case
#     --no-visualize         Skip auto-opening ParaView / log windows between batch runs
#     --live-viewer          Stream runs into LiveViewer

using SPHExampleGPU
using CUDA
using Printf
using REPL.TerminalMenus

const MAX_WCSPH_CASES_AT_ONCE = 5

struct WCSPHCaseEntry
    index::Int
    id::String
    group::String
    script::String
    entry_fn::Symbol
    dims::Int
    summary::String
end

const WCSPH_CASE_GROUPS = (
    "Dam Breaks & Hydrostatics",
    "Enclosed, Periodic & Open-Boundary Flows",
    "Waves, Damping & Variable Resolution",
    "Floating Bodies, Motors & Multibody FSI",
)

const WCSPH_CASE_CATALOG = WCSPHCaseEntry[
    # Group 1: Dam Breaks & Hydrostatics
    WCSPHCaseEntry(1,  "Dambreak2dMDBC",             WCSPH_CASE_GROUPS[1], "Dambreak2dMDBC.jl",             :run_wcsph_dambreak_2d,                 2, "2D dam break with SalihBC (zero ghosts) + ConservativePressure"),
    WCSPHCaseEntry(2,  "Dambreak3d",                 WCSPH_CASE_GROUPS[1], "Dambreak3d.jl",                 :run_wcsph_dambreak_3d,                 3, "3D dam break in rectangular tank with SalihBC + CP"),
    WCSPHCaseEntry(3,  "DualGPUDamBreak3D",          WCSPH_CASE_GROUPS[1], "DualGPUDamBreak3D.jl",          :run_wcsph_dual_gpu_dambreak_3d,        3, "3D distributed Dual-GPU dam break with SalihBC + CP"),
    WCSPHCaseEntry(4,  "StillWedgeMDBC",             WCSPH_CASE_GROUPS[1], "StillWedgeMDBC.jl",             :run_wcsph_still_wedge,                 2, "2D hydrostatic tank with bottom wedge (SalihBC + CP)"),
    WCSPHCaseEntry(5,  "StillWedgeMiddleSquareMDBC", WCSPH_CASE_GROUPS[1], "StillWedgeMiddleSquareMDBC.jl", :run_wcsph_still_wedge_middle_square,   2, "2D hydrostatic wedge with central block (SalihBC + CP)"),
    WCSPHCaseEntry(6,  "DucklingMDBC",               WCSPH_CASE_GROUPS[1], "DucklingMDBC.jl",               :run_wcsph_duckling_mdbc,               3, "3D duckling tank with geometry-free SalihBC + CP"),
    WCSPHCaseEntry(7,  "DucklingMeasurements",       WCSPH_CASE_GROUPS[1], "DucklingMeasurements.jl",       :run_wcsph_duckling_measurements,       3, "3D duckling tank with probes using SalihBC + CP"),

    # Group 2: Enclosed, Periodic & Open-Boundary Flows
    WCSPHCaseEntry(8,  "MovingSquare2d",             WCSPH_CASE_GROUPS[2], "MovingSquare2d.jl",             :run_wcsph_moving_square_2d,            2, "2D moving square (SalihBC + CP + wall-tangential + Helmholtz PPE)"),
    WCSPHCaseEntry(9,  "LidDrivenCavity2d",          WCSPH_CASE_GROUPS[2], "LidDrivenCavity2d.jl",          :run_wcsph_lid_driven_cavity_2d,        2, "2D Re=100 lid-driven cavity (SalihBC + CP + TVF + Helmholtz PPE)"),
    WCSPHCaseEntry(10, "Poiseuille2d",               WCSPH_CASE_GROUPS[2], "Poiseuille2d.jl",               :run_wcsph_poiseuille_2d,               2, "2D periodic plane Poiseuille flow (SalihBC + CP)"),
    WCSPHCaseEntry(11, "Periodicity2d",              WCSPH_CASE_GROUPS[2], "Periodicity2d.jl",              :run_wcsph_periodicity_2d,              2, "2D shifted-periodic dam break over step & baffle (SalihBC + CP)"),
    WCSPHCaseEntry(12, "SloshingTank",               WCSPH_CASE_GROUPS[2], "SloshingTank.jl",               :run_wcsph_sloshing_tank,               2, "2D rolling sloshing tank via PrescribedMotion (SalihBC + CP)"),
    WCSPHCaseEntry(13, "ImpingingJet2d",             WCSPH_CASE_GROUPS[2], "ImpingingJet2d.jl",             :run_wcsph_impinging_jet,               2, "2D open-boundary impinging jet on SalihBC plate + CP"),
    WCSPHCaseEntry(14, "Boat3d",                     WCSPH_CASE_GROUPS[2], "Boat3d.jl",                     :run_wcsph_boat_3d,                     3, "3D open-channel flow past fixed STL boat hull (SalihBC + CP)"),

    # Group 3: Waves, Damping & Variable Resolution
    WCSPHCaseEntry(15, "WavesPiston2d",              WCSPH_CASE_GROUPS[3], "WavesPiston2d.jl",              :run_wcsph_waves_piston,                2, "2D second-order regular/irregular piston wave flume (SalihBC + CP)"),
    WCSPHCaseEntry(16, "WavemakerFile2d",            WCSPH_CASE_GROUPS[3], "WavemakerFile2d.jl",            :run_wcsph_wavemaker_file_2d,           2, "2D CIEMito file-driven piston wavemaker & beach (SalihBC + CP)"),
    WCSPHCaseEntry(17, "Wavemaker3d",                WCSPH_CASE_GROUPS[3], "Wavemaker3d.jl",                :run_wcsph_wavemaker_3d,                3, "3D sinusoidal piston wavemaker & sloping beach (SalihBC + CP)"),
    WCSPHCaseEntry(18, "WaveRunup3d",                WCSPH_CASE_GROUPS[3], "WaveRunup3d.jl",                :run_wcsph_wave_runup_3d,               3, "3D wave run-up on slope & 98 STL armour blocks (SalihBC + CP)"),
    WCSPHCaseEntry(19, "Bathymetry2d",               WCSPH_CASE_GROUPS[3], "Bathymetry2d.jl",               :run_wcsph_bathymetry_2d,               2, "2D regular waves shoaling over surveyed bathymetry (SalihBC + CP)"),
    WCSPHCaseEntry(20, "Damping",                    WCSPH_CASE_GROUPS[3], "Damping.jl",                    :run_wcsph_damping_case20,              3, "3D planar/angled/box/cylindrical wave damping (SalihBC + CP)"),
    WCSPHCaseEntry(21, "RZFlow2d",                   WCSPH_CASE_GROUPS[3], "RZFlow2d.jl",                   :run_wcsph_rz_flow_2d,                  2, "2D recirculating barrier flow with UniformFlowZone (SalihBC + CP)"),
    WCSPHCaseEntry(22, "VResolutionDamBreak2d",      WCSPH_CASE_GROUPS[3], "VResolutionDamBreak2d.jl",      :run_wcsph_vresolution_dambreak_2d,     2, "2D coupled coarse/fine variable-resolution WCSPH with SalihBC"),

    # Group 4: Floating Bodies, Motors & Multibody FSI
    WCSPHCaseEntry(23, "FloatingCylinder2d",         WCSPH_CASE_GROUPS[4], "FloatingCylinder2d.jl",         :run_wcsph_floating_cylinder_2d,        2, "2D sinking floating cylinder with geometry-free SalihBC + CP"),
    WCSPHCaseEntry(24, "MultipleFloatingCylinders2d",WCSPH_CASE_GROUPS[4], "MultipleFloatingCylinders2d.jl",:run_wcsph_multiple_floating_cylinders, 2, "2D four floating cylinders with varying densities (SalihBC + CP)"),
    WCSPHCaseEntry(25, "FloatingBox3d",              WCSPH_CASE_GROUPS[4], "FloatingBox3d.jl",              :run_wcsph_floating_box_3d,             3, "3D floating box in periodic piston wave tank (SalihBC + CP)"),
    WCSPHCaseEntry(26, "FloatingWavesFlap2d",        WCSPH_CASE_GROUPS[4], "FloatingWavesFlap2d.jl",        :run_wcsph_floating_waves_flap_2d,      2, "2D floating box in flap-generated nonlinear waves (SalihBC + CP)"),
    WCSPHCaseEntry(27, "FloatingWavesPiston2d",      WCSPH_CASE_GROUPS[4], "FloatingWavesPiston2d.jl",      :run_wcsph_floating_waves_piston_2d,    2, "2D floating box in regular piston waves (SalihBC + CP)"),
    WCSPHCaseEntry(28, "ExternalForces",             WCSPH_CASE_GROUPS[4], "ExternalForces.jl",             :run_wcsph_external_forces_3d,          3, "3D container & sphere under linear/angular forces (SalihBC + CP)"),
    WCSPHCaseEntry(29, "WheelPeriodic3d",            WCSPH_CASE_GROUPS[4], "WheelPeriodic3d.jl",            :run_wcsph_wheel_periodic_3d,           3, "3D motor-driven paddle wheel in periodic trough (SalihBC + CP)"),
    WCSPHCaseEntry(30, "PointAbsorber2d",            WCSPH_CASE_GROUPS[4], "PointAbsorber2d.jl",            :run_wcsph_point_absorber_2d,           2, "2D heaving point absorber with spring / PTO (SalihBC + CP)"),
    WCSPHCaseEntry(31, "Pelamis2d",                  WCSPH_CASE_GROUPS[4], "Pelamis2d.jl",                  :run_wcsph_pelamis_2d,                  2, "2D 4-segment hinged Pelamis WEC (SalihBC + CP)"),
    WCSPHCaseEntry(32, "FlexibleGate2d",             WCSPH_CASE_GROUPS[4], "FlexibleGate2d.jl",             :run_wcsph_flexible_gate_2d,            2, "2D 5-link elastic-hinge gate under hydrostatics (SalihBC + CP)"),
    WCSPHCaseEntry(33, "CurrentWheelPulley2d",       WCSPH_CASE_GROUPS[4], "CurrentWheelPulley2d.jl",       :run_wcsph_current_wheel_2d,            2, "2D open-channel current wheel & pulley (SalihBC + CP)"),
    WCSPHCaseEntry(34, "DamBreakCubes3d",            WCSPH_CASE_GROUPS[4], "DamBreakCubes3d.jl",            :run_wcsph_dambreak_cubes_3d,           3, "3D dam break impacting rigid cubes with contacts (SalihBC + CP)"),
    WCSPHCaseEntry(35, "OWSC3d",                     WCSPH_CASE_GROUPS[4], "OWSC3d.jl",                     :run_wcsph_owsc_3d,                     3, "3D oscillating wave surge converter flap (SalihBC + CP)"),
    WCSPHCaseEntry(36, "WaterMill3d",                WCSPH_CASE_GROUPS[4], "WaterMill3d.jl",                :run_wcsph_water_mill_3d,               3, "3D water-driven mill wheel with 5 damped hinges (SalihBC + CP)"),
    WCSPHCaseEntry(37, "ExternalVelocityShip2d",     WCSPH_CASE_GROUPS[4], "ExternalVelocityShip2d.jl",     :run_wcsph_external_velocity_ship_2d,   2, "2D paddle-propelled ship hull with motor & hinge (SalihBC + CP)"),
]

"""Print all available improved WCSPH (`SalihBC` + `ConservativePressure`) cases organized by list-group."""
function print_wcsph_catalog(io::IO = stdout)
    println(io, "Available GPU Improved WCSPH Cases — SalihBC + ConservativePressure ($(length(WCSPH_CASE_CATALOG)) cases across $(length(WCSPH_CASE_GROUPS)) groups — select up to $MAX_WCSPH_CASES_AT_ONCE at a time):")
    for group in WCSPH_CASE_GROUPS
        println(io, "\n  ■ ", group)
        for c in WCSPH_CASE_CATALOG
            c.group == group || continue
            @printf(io, "    [%2d] %-28s (%dD) — %s\n", c.index, c.id, c.dims, c.summary)
        end
    end
    println(io)
    return nothing
end

"""Resolve a comma-separated selection string or vector of tokens (1-based indices or case IDs), enforcing 1..5 cases."""
function resolve_wcsph_selection(tokens::AbstractVector{<:AbstractString}; max_cases::Int = MAX_WCSPH_CASES_AT_ONCE)
    cleaned = filter(!isempty, strip.(tokens))
    isempty(cleaned) && throw(ArgumentError("Select at least 1 WCSPH case (up to $max_cases at a time)."))
    by_id = Dict(lowercase(c.id) => c for c in WCSPH_CASE_CATALOG)
    for c in WCSPH_CASE_CATALOG
        by_id[lowercase(splitext(c.script)[1])] = c
    end
    selected = WCSPHCaseEntry[]
    seen = Set{Int}()
    for tok in cleaned
        idx = tryparse(Int, tok)
        entry = if idx !== nothing
            (1 <= idx <= length(WCSPH_CASE_CATALOG)) ||
                throw(ArgumentError("Case index $idx is out of range 1..$(length(WCSPH_CASE_CATALOG))."))
            WCSPH_CASE_CATALOG[idx]
        else
            key = lowercase(endswith(lowercase(tok), ".jl") ? tok[1:(end - 3)] : tok)
            haskey(by_id, key) || throw(ArgumentError("Unknown WCSPH case '$tok'. Run with --list to see available cases."))
            by_id[key]
        end
        if !(entry.index in seen)
            push!(seen, entry.index)
            push!(selected, entry)
        end
    end
    length(selected) <= max_cases || throw(ArgumentError(
        "Selected $(length(selected)) WCSPH cases; please select at most $max_cases at a time.",
    ))
    return selected
end

resolve_wcsph_selection(spec::AbstractString; kwargs...) =
    resolve_wcsph_selection(split(spec, ','); kwargs...)

"""Interactively choose a list-group and select up to `MAX_WCSPH_CASES_AT_ONCE` (5) improved WCSPH cases."""
function prompt_wcsph_selection(; max_cases::Int = MAX_WCSPH_CASES_AT_ONCE)
    group_labels = String[
        "All Groups ($(length(WCSPH_CASE_CATALOG)) cases)",
        ["$g ($(count(c -> c.group == g, WCSPH_CASE_CATALOG)) cases)" for g in WCSPH_CASE_GROUPS]...,
    ]
    println("\nSelect an improved WCSPH (SalihBC + ConservativePressure) list-group (↑/↓ and Enter, q to cancel):")
    grp_choice = request(RadioMenu(group_labels; pagesize = length(group_labels)))
    grp_choice <= 0 && return WCSPHCaseEntry[]

    pool = grp_choice == 1 ? WCSPH_CASE_CATALOG :
        filter(c -> c.group == WCSPH_CASE_GROUPS[grp_choice - 1], WCSPH_CASE_CATALOG)
    options = [
        @sprintf("[%2d] %-28s (%dD · %s) — %s", c.index, c.id, c.dims, c.group, c.summary)
        for c in pool
    ]

    while true
        println("\nToggle 1 to $max_cases WCSPH cases (Space/Enter to toggle, d when done, q to cancel):")
        picked = sort!(collect(request(MultiSelectMenu(options; pagesize = min(18, length(options))))))
        isempty(picked) && return WCSPHCaseEntry[]
        if length(picked) > max_cases
            println("  ⚠ You selected $(length(picked)) cases. Please select at most $max_cases at a time.")
            continue
        end
        return [pool[i] for i in picked]
    end
end

function make_wcsph_case_module(tag::AbstractString)
    mod = Module(Symbol("WCSPHBatch_", tag))
    Core.eval(mod, :(eval(x) = Core.eval($mod, x)))
    Core.eval(mod, :(include(x) = Base.include($mod, x)))
    Core.eval(mod, :(const RUN_WCSPH_CASES_LOADER = true))
    return mod
end

"""Load and run a batch of 1..5 `WCSPHCaseEntry` items sequentially in isolated modules within the current Julia process."""
function run_selected_wcsph_cases(
    entries::AbstractVector{WCSPHCaseEntry};
    duration::Union{Nothing, Real} = nothing,
    visualize::Union{Nothing, Bool} = nothing,
    open_log_file::Union{Nothing, Bool} = nothing,
    live_viewer::Union{Nothing, Bool} = nothing,
    save_root::Union{Nothing, AbstractString} = nothing,
)
    1 <= length(entries) <= MAX_WCSPH_CASES_AT_ONCE || throw(ArgumentError(
        "Expected 1 to $MAX_WCSPH_CASES_AT_ONCE WCSPH cases per batch, got $(length(entries)).",
    ))

    # Default to non-blocking batch mode (no ParaView/log popups) when running multiple cases unless overridden.
    vis_flag = visualize === nothing ? (length(entries) == 1 ? nothing : false) : visualize
    log_flag = open_log_file === nothing ? (length(entries) == 1 ? nothing : false) : open_log_file

    results = NamedTuple[]
    for (k, entry) in enumerate(entries)
        println("\n================================================================================")
        @printf("Running Improved WCSPH batch [%d/%d]: [%d] %s (%s)\n", k, length(entries), entry.index, entry.id, entry.script)
        println("================================================================================")
        script_path = joinpath(@__DIR__, entry.script)
        env_overrides = Pair{String, Union{String, Nothing}}[]
        duration !== nothing && push!(env_overrides, "SPH_WCSPH_DURATION" => string(Float64(duration)))
        vis_flag !== nothing && push!(env_overrides, "SPH_WCSPH_VISUALIZE" => string(vis_flag))
        log_flag !== nothing && push!(env_overrides, "SPH_WCSPH_OPEN_LOG" => string(log_flag))
        live_viewer !== nothing && push!(env_overrides, "SPH_LIVE_VIEWER" => string(live_viewer))
        if save_root !== nothing
            push!(env_overrides, "SPH_WCSPH_SAVE_DIR" => joinpath(abspath(save_root), lowercase(entry.id)))
        end

        t0 = time()
        res = withenv(env_overrides...) do
            mod = make_wcsph_case_module("$(entry.id)_$(k)")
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

function _parse_wcsph_cli(args::AbstractVector{<:AbstractString})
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
            print_wcsph_catalog()
            println("Usage: julia --project=gpu_version gpu_version/example/WCSPH/RunWCSPH.jl [--list] [--select id1,id2,...] [--duration sec] [--no-visualize] [--live-viewer]")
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
    opts = _parse_wcsph_cli(ARGS)
    if opts.help
        # Help already printed
    elseif opts.list_only
        print_wcsph_catalog()
    elseif opts.select_spec !== nothing
        chosen = resolve_wcsph_selection(opts.select_spec)
        run_selected_wcsph_cases(
            chosen;
            duration = opts.duration,
            visualize = opts.visualize,
            open_log_file = opts.visualize,
            live_viewer = opts.live_viewer,
            save_root = opts.save_root,
        )
    elseif stdin isa Base.TTY
        chosen = prompt_wcsph_selection()
        if isempty(chosen)
            println("No WCSPH cases selected.")
        else
            run_selected_wcsph_cases(
                chosen;
                duration = opts.duration,
                visualize = opts.visualize,
                open_log_file = opts.visualize,
                live_viewer = opts.live_viewer,
                save_root = opts.save_root,
            )
        end
    else
        print_wcsph_catalog()
        println("Pass --select <case1,case2,...> (up to $MAX_WCSPH_CASES_AT_ONCE cases) when stdin is non-interactive.")
    end
end
