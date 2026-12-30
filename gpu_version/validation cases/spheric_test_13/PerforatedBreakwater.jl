# SPHERIC Test 13: 2D regular wave interaction with a perforated wall-caisson breakwater.
# Benchmark data: Chen et al. (2007) experiments & Aristodemo et al. (2015) SPH reference.
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/spheric_test_13/PerforatedBreakwater.jl"
using SPHExampleGPU

let
    SVector = SPHExampleGPU.SVector
    StructArray = SPHExampleGPU.StructArray
    AutoOpenParaview = SPHExampleGPU.AutoOpenParaview
    h5open = SPHExampleGPU.ProduceHDFVTK.HDF5.h5open
    CSV = SPHExampleGPU.SimulationGeometry.CSV

    Dimensions = 2
    FloatType = Float32

    breakwater = 1              # 1 (2 holes, B=0.20 m, H=0.08 m, T=1.2 s) or 2 (3 holes, B=0.15 m, H=0.10 m, T=1.0 s)
    dx = 0.005                  # Particle spacing [m] (official paper uses 0.0035; 0.005 is faster and resolves all slots)
    solver_preset = lowercase(strip(get(ENV, "SPH_SOLVER_PRESET", "")))
    use_isph = solver_preset == "isph"
    use_salih_cp = solver_preset == "wcsph_salih"
    boundary_mode = use_salih_cp ? SalihBC : UpdatedMDBC # NoMDBC, SimpleMDBC, UpdatedMDBC, or SalihBC
    open_paraview = lowercase(strip(get(ENV, "SPH_OPEN_PARAVIEW", "true"))) in ("1", "true", "yes") # Open animated breakwater + 3-wall pressure comparison in ParaView
    open_log_file = lowercase(strip(get(ENV, "SPH_OPEN_LOG", string(open_paraview)))) in ("1", "true", "yes")
    open_live_viewer = get(ENV, "SPH_LIVE_VIEWER", "false") == "true"

    cases = Dict(
        1 => (tag = "n1", holes = 2, B = 0.20, b_prime = 0.08, H_wave = 0.08, T_wave = 1.2, sim_time = 7.5),
        2 => (tag = "n2", holes = 3, B = 0.15, b_prime = 0.16, H_wave = 0.10, T_wave = 1.0, sim_time = 8.0),
    )
    cfg = cases[breakwater]

    # Official SPHERIC Test 13 geometry (all dimensions in metres).
    L = 4.00                  # Distance from resting piston face (x = 0) to breakwater front face
    d = 0.40                  # Still water depth (SWL)
    d_prime = 0.20            # Chamber floor elevation
    s = 0.038                 # Perforated front-wall thickness
    h_slot = 0.024            # Slot opening height
    b_bar = 0.096             # Solid bar height between slots
    z_cover = d + cfg.b_prime # Chamber ceiling elevation (0.48 m for n1, 0.56 m for n2)
    z_wall_top = z_cover + 0.15
    x_front_inner = L + s
    x_rear_inner = x_front_inner + cfg.B
    slots = [(d_prime + (k - 1) * (h_slot + b_bar), d_prime + (k - 1) * (h_slot + b_bar) + h_slot) for k in 1:cfg.holes]
    in_slot(z) = any(lo <= z <= hi for (lo, hi) in slots)

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        ρ₀ = 1000.0,
        g = 9.81,
        c₀ = 25.0,
        δᵩ = 0.1,
        CFL = 0.2,
    )

    coefh = FloatType(1.3)
    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(coefh * sqrt(2) * dx),
    )

    wall_layers = ceil(Int, Float64(SimKernel.H) / dx) + 1
    wall_thick = wall_layers * dx
    x_bed_min = -0.25

    # Sample tank bed, piston wavemaker, perforated caisson, and fluid on one Cartesian lattice.
    ix_min = floor(Int, x_bed_min / dx)
    ix_max = ceil(Int, (x_rear_inner + wall_thick) / dx)
    iz_min = -wall_layers
    iz_max = ceil(Int, z_wall_top / dx)

    fixed_pts = SVector{2, Float64}[]
    piston_pts = SVector{2, Float64}[]
    fluid_pts = SVector{2, Float64}[]
    for iz in iz_min:iz_max, ix in ix_min:ix_max
        x = (ix + 0.5) * dx
        z = (iz + 0.5) * dx
        if z < 0.0
            push!(fixed_pts, SVector(x, z))
        elseif -wall_thick <= x <= 0.0 && z >= 0.0 && z <= z_wall_top
            push!(piston_pts, SVector(x, z))
        elseif 0.0 < x < L && z <= d
            push!(fluid_pts, SVector(x, z))
        elseif L <= x <= x_front_inner && z <= z_wall_top
            if in_slot(z)
                z <= d && push!(fluid_pts, SVector(x, z))
            else
                push!(fixed_pts, SVector(x, z))
            end
        elseif x_front_inner < x < x_rear_inner
            if z <= d_prime || (z_cover <= z <= z_cover + wall_thick)
                push!(fixed_pts, SVector(x, z))
            elseif d_prime < z <= d
                push!(fluid_pts, SVector(x, z))
            end
        elseif x_rear_inner <= x <= x_rear_inner + wall_thick && z <= z_cover + wall_thick
            push!(fixed_pts, SVector(x, z))
        end
    end

    hydro(pts) = hydrostatic_density(pts, SimConstants; water_level = d)

    if boundary_mode !== NoMDBC && boundary_mode !== SalihBC
        # Fluid domain boxes used to project solid particles onto their nearest physical fluid surface.
        fluid_boxes = Tuple{SVector{2, Float64}, SVector{2, Float64}}[
            (SVector(0.0, 0.0), SVector(L, z_wall_top)),                # Flume channel
            (SVector(x_front_inner, d_prime), SVector(x_rear_inner, z_cover)), # Internal chamber
        ]
        for (lo, hi) in slots
            push!(fluid_boxes, (SVector(L, lo), SVector(x_front_inner, hi)))
        end

        function fixed_ghost(p)
            best_q = SVector(0.0, 0.0)
            best_d2 = Inf
            best_box = 1
            for (bi, (bmin, bmax)) in enumerate(fluid_boxes)
                q = SVector(clamp(p[1], bmin[1], bmax[1]), clamp(p[2], bmin[2], bmax[2]))
                d2 = sum(abs2, p - q)
                if d2 < best_d2
                    best_d2 = d2
                    best_q = q
                    best_box = bi
                end
            end
            g = 2 * best_q - p
            # Guard against a lattice site landing exactly on a box face at arbitrary dx.
            if sum(abs2, g - p) < 1e-12
                center = 0.5 * (fluid_boxes[best_box][1] + fluid_boxes[best_box][2])
                dir = center - p
                g = p + (0.5 * dx / sqrt(sum(abs2, dir))) * dir
            end
            # Keep ghost points reflected across a narrow slot inside the slot fluid rather than overshooting.
            if best_box >= 3
                lo, hi = fluid_boxes[best_box][1][2], fluid_boxes[best_box][2][2]
                g = SVector(g[1], clamp(g[2], lo + 0.25 * h_slot, hi - 0.25 * h_slot))
            end
            return g
        end

        # Keep only fixed particles within wall_thick of the fluid domain so every ghost is well-supported.
        near_fluid(p) = any(begin
            q = SVector(clamp(p[1], bmin[1], bmax[1]), clamp(p[2], bmin[2], bmax[2]))
            sum(abs2, p - q) <= (wall_thick + 0.5 * dx)^2
        end for (bmin, bmax) in fluid_boxes)
        filter!(p -> p[1] <= 0.0 ? abs(p[2]) <= wall_thick + 0.5 * dx : near_fluid(p), fixed_pts)

        fixed_ghosts = [p[1] <= 0.0 ? SVector(p[1], -p[2]) : fixed_ghost(p) for p in fixed_pts]
        piston_ghosts = [SVector(-p[1], p[2]) for p in piston_pts]

        FixedWalls = SPHGeometry{Dimensions, FloatType}(
            Particles = StructArray((;
                Position = fixed_pts,
                Density = FloatType.(hydro(fixed_pts)),
                GhostPoints = fixed_ghosts,
                GhostNormals = SVector{Dimensions, FloatType}.(fixed_ghosts .- fixed_pts),
            )),
            GroupMarker = 1, Type = Fixed,
        )
        Piston = SPHGeometry{Dimensions, FloatType}(
            Particles = StructArray((;
                Position = piston_pts,
                Density = FloatType.(hydro(piston_pts)),
                GhostPoints = piston_ghosts,
                GhostNormals = SVector{Dimensions, FloatType}.(piston_ghosts .- piston_pts),
            )),
            GroupMarker = 2, Type = Moving,
        )
    else
        FixedWalls = SPHGeometry{Dimensions, FloatType}(fixed_pts; Density = hydro(fixed_pts), GroupMarker = 1, Type = Fixed)
        Piston = SPHGeometry{Dimensions, FloatType}(piston_pts; Density = hydro(piston_pts), GroupMarker = 2, Type = Moving)
    end
    Water = SPHGeometry{Dimensions, FloatType}(fluid_pts; Density = hydro(fluid_pts), GroupMarker = 3, Type = Fluid)
    SimulationGeometry = [FixedWalls, Piston, Water]

    # Second-order Biesel regular piston wavemaker with smooth one-period startup ramp.
    ω = 2π / cfg.T_wave
    k = ω^2 / 9.81
    for _ in 1:50
        k -= (9.81 * k * tanh(k * d) - ω^2) / (9.81 * tanh(k * d) + 9.81 * k * d * sech(k * d)^2)
    end
    transfer = 2 * sinh(k * d)^2 / (sinh(k * d) * cosh(k * d) + k * d)
    a1 = cfg.H_wave / (2 * transfer)
    a2 = cfg.H_wave^2 / (32 * d) * (3 * cosh(k * d) / sinh(k * d)^3 - 2 / transfer)
    c_group = 0.5 * (ω / k) * (1.0 + 2 * k * d / sinh(2 * k * d))

    motion_times = collect(0.0:0.005:(cfg.sim_time + 0.01))
    motion_pos = SVector{2, Float64}[]
    motion_vel = SVector{2, Float64}[]
    for t in motion_times
        u = clamp(t / cfg.T_wave, 0.0, 1.0)
        ramp = u^2 * (6.0 - 8.0 * u + 3.0 * u^2)
        dramp = 0.0 < t < cfg.T_wave ? 12.0 * u * (1.0 - u)^2 / cfg.T_wave : 0.0
        stroke = a1 * sin(ω * t) + a2 * sin(2 * ω * t)
        dstroke = a1 * ω * cos(ω * t) + 2 * a2 * ω * cos(2 * ω * t)
        push!(motion_pos, SVector(ramp * stroke, 0.0))
        push!(motion_vel, SVector(dramp * stroke + ramp * dstroke, 0.0))
    end
    PistonMotion = PrescribedMotion(Piston.GroupMarker;
        translation = SampledTrajectory(motion_times, motion_pos; velocities = motion_vel),
    )

    # Parse official experimental & SPH reference pressure distributions for the selected breakwater.
    function parse_pressure_sections(path; scale = 1.0)
        sections = Dict{String, Vector{Tuple{Float64, Float64}}}()
        current = ""
        for line in eachline(path)
            str = strip(line)
            isempty(str) && continue
            if str in ("FRONT FACE", "FRONT INNER WALL", "REAR INNER WALL")
                current = str
                sections[current] = Tuple{Float64, Float64}[]
            elseif !isempty(current) && occursin(r"^[+-]?[0-9.]", str)
                cols = parse.(Float64, split(str))
                push!(sections[current], (cols[1], scale * cols[2]))
            end
        end
        return sections
    end
    exp_ref = parse_pressure_sections(joinpath(@__DIR__, "reference", "Delta_P_EXPERIMENTAL_breakwater_$(cfg.tag).dat"); scale = 1.0)
    sph_ref = parse_pressure_sections(joinpath(@__DIR__, "reference", "Delta_P_SPH_breakwater_$(cfg.tag).txt"); scale = 10.0)

    # Place Shepard pressure probes along the three official breakwater walls.
    probe_meta = NamedTuple[]
    probes = MeasurementProbe[]
    function add_wall_probes(wall_key, prefix, x_wall, z_grid, exp_zs; skip_slots = false)
        zs = sort(unique(round.(vcat(collect(z_grid), exp_zs); digits = 4)))
        for z in zs
            skip_slots && in_slot(z) && continue
            name = "$(prefix)_$(round(Int, 1000 * z))"
            push!(probes, MeasurementProbe(name, (x_wall, z)))
            push!(probe_meta, (; wall = wall_key, z = z, name = name))
        end
    end
    add_wall_probes("FRONT FACE", "FF", L - 0.5 * dx, 0.01:0.01:z_cover, first.(exp_ref["FRONT FACE"]); skip_slots = true)
    add_wall_probes("FRONT INNER WALL", "FI", x_front_inner + 0.5 * dx, d_prime:0.01:z_cover, first.(exp_ref["FRONT INNER WALL"]); skip_slots = true)
    add_wall_probes("REAR INNER WALL", "RI", x_rear_inner - 0.5 * dx, d_prime:0.01:z_cover, first.(exp_ref["REAR INNER WALL"]); skip_slots = false)

    sim_duration = let raw = strip(get(ENV, "SPH_DURATION", ""))
        isempty(raw) ? cfg.sim_time : parse(Float64, raw)
    end
    save_location = let custom = strip(get(ENV, "SPH_OUTPUT_DIR", ""))
        isempty(custom) ? joinpath(@__DIR__, "runs", "breakwater_$(cfg.tag)_$(nameof(boundary_mode))_dx$(dx)") : abspath(custom)
    end

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        boundary_mode,
        StoreLog,
    }(
        SimulationName = "PerforatedBreakwater",
        SaveLocation = save_location,
        SimulationTime = sim_duration,
        OutputTimes = min(0.02, sim_duration),
        OutputVariables = ["Pressure", "Velocity", "Density", "Type"],
        GPUDoublePosition = false,
        GPUCacheInteractionFields = use_salih_cp,
        GPUBoundaryForces = !use_salih_cp,
        GPUFuseCorrector = use_salih_cp,
        GPUTensileInstabilityControl = false,
        GPURebuildSkin = use_isph ? 0.04 : 0.0,
        ExportSingleVTKHDF = true,
        VisualizeInParaview = false,
        OpenLogFile = open_log_file,
    )

    SimViscosity = ArtificialViscosity(α = 0.02)
    dd_zero = lowercase(strip(get(ENV, "SPH_DENSITY_DIFFUSION", ""))) in ("zero", "none", "off", "0")
    SimDensityDiffusion = (use_isph || dd_zero) ? ZeroDensityDiffusion() : LinearDensityDiffusion()
    SimMeasurements = MeasurementConfig(pressure_probes = probes)
    SimTimeStepping = use_isph ?
        isph_case_time_stepping(
            rtol = 1.5e-3, maxiter = 120,
            free_surface = true, free_surface_detection = :geometric,
            density_invariant = true,
            boundary_pressure_bc = :adami,
            shifting_strength = 0.2, max_shift_fraction = 0.05,
        ) :
        SymplecticTimeStepping()
    SimMetaData.TimeSteppingMode = SimTimeStepping
    SimConservativePressure = use_salih_cp ? ConservativePressure(;
        iterations = 2, solve_every = 2, free_surface_threshold = 0.85, max_correction_ratio = 0.5,
        apply_to_density = false, bulk_viscosity = 0.15,
        shifting_pressure_coeff = parse(Float64, get(ENV, "SPH_CP_SHIFT_COEFF", "0.0005")), shifting_flow_coeff = 8.0, shifting_mode = :conservative_ale,
        conservative_viscosity = 0.0, salih_consistent_operators = true,
    ) : nothing

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = SimMetaData.SimulationName) : nothing

    try
        RunSimulation(
            SimGeometry = SimulationGeometry,
            SimMetaData = SimMetaData,
            SimConstants = SimConstants,
            SimLogger = SimLogger,
            SimParticles = SimParticles,
            SimKernel = SimKernel,
            SimViscosity = SimViscosity,
            SimDensityDiffusion = SimDensityDiffusion,
            SimTimeStepping = SimTimeStepping,
            SimConservativePressure = SimConservativePressure,
            SimMotion = PistonMotion,
            SimMeasurements = SimMeasurements,
            SimLiveViewer = SimLiveViewer,
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
        if SimLiveViewer !== nothing && !isinteractive() && !(stdin isa Base.TTY)
            close(SimLiveViewer)
        end
    end

    # Extract spatial dynamic pressure profiles at each wall's SWL wave-crest peak (after initial transient).
    AutoOpenParaview(SimMetaData, SimConstants, SimMetaData.OutputVariables;
        color_variable = "Pressure", run_annotation = "SPHERIC Test 13 | Breakwater $(cfg.tag) | $(nameof(boundary_mode)) | dx = $(1000 * dx) mm")

    n_probes = length(probes)
    probe_times, probe_pressures = h5open(joinpath(SimMetaData.SaveLocation, "PerforatedBreakwater.vtkhdf"), "r") do file
        grp = file["VTKHDF/PressureProbes"]
        read(grp["Steps/Values"]), reshape(Float64.(read(grp["PointData/Pressure"])), n_probes, :)
    end

    # Skip the initial ramp wave; search the full regular wave train arriving at the breakwater
    # (before piston re-reflection) with a 3-frame (60 ms) moving average to damp single-frame splash spikes.
    t_window_start = cfg.T_wave + L / c_group
    t_window_end = min(last(probe_times), t_window_start + 2.0 * cfg.T_wave)
    window_frames = findall(t -> t_window_start <= t <= t_window_end, probe_times)
    isempty(window_frames) && (window_frames = collect(eachindex(probe_times)))

    nt_probes = length(probe_times)
    dp_smooth = zeros(Float64, n_probes, nt_probes)
    for i in 1:n_probes
        p_h = max(0.0, Float64(SimConstants.ρ₀) * Float64(SimConstants.g) * (d - probe_meta[i].z))
        raw = [isnan(probe_pressures[i, f]) ? 0.0 : (probe_pressures[i, f] - p_h) / 1000.0 for f in 1:nt_probes]
        for f in 1:nt_probes
            lo, hi = max(1, f - 1), min(nt_probes, f + 1)
            dp_smooth[i, f] = sum(raw[lo:hi]) / (hi - lo + 1)
        end
    end

    wall_specs = (
        ("FRONT FACE", "front_face"),
        ("FRONT INNER WALL", "front_inner"),
        ("REAR INNER WALL", "rear_inner"),
    )
    front_peak_time = last(probe_times)
    println("\n=== SPHERIC Test 13 (Breakwater $(cfg.tag), $(nameof(boundary_mode)), dx = $(dx) m): Dynamic Pressure Comparison ===")
    for (wall_key, slug) in wall_specs
        idx = findall(m -> m.wall == wall_key, probe_meta)
        zs = [probe_meta[i].z for i in idx]
        swl_local = argmin(abs.(zs .- d))
        swl_idx = idx[swl_local]
        swl_dp = [dp_smooth[swl_idx, f] for f in window_frames]
        best_frame = window_frames[argmax(swl_dp)]
        t_peak = probe_times[best_frame]
        wall_key == "FRONT FACE" && (front_peak_time = t_peak)

        sim_dp = [dp_smooth[i, best_frame] for i in idx]

        CSV.write(joinpath(SimMetaData.SaveLocation, "$(slug)_sim.csv"), (; z_m = zs, delta_p_kpa = sim_dp))
        CSV.write(joinpath(SimMetaData.SaveLocation, "$(slug)_exp.csv"), (; z_m = first.(exp_ref[wall_key]), delta_p_kpa = last.(exp_ref[wall_key])))
        CSV.write(joinpath(SimMetaData.SaveLocation, "$(slug)_sph_ref.csv"), (; z_m = first.(sph_ref[wall_key]), delta_p_kpa = last.(sph_ref[wall_key])))

        sq_err = 0.0
        println("\n  $wall_key (peak at SWL: t = $(round(t_peak; digits = 3)) s):")
        println("    z [m]   | SPHExampleGPU [kPa] | Exp Chen07 [kPa] | Ref SPH [kPa]")
        for (ze, pe) in exp_ref[wall_key]
            j_sim = argmin(abs.(zs .- ze))
            ps = sim_dp[j_sim]
            ref_pts = sph_ref[wall_key]
            pr = ref_pts[argmin(abs.(first.(ref_pts) .- ze))][2]
            sq_err += (ps - pe)^2
            println("    $(rpad(round(ze; digits=3), 7)) | $(rpad(round(ps; digits=4), 19)) | $(rpad(round(pe; digits=4), 16)) | $(round(pr; digits=4))")
        end
        rmse = sqrt(sq_err / length(exp_ref[wall_key]))
        println("    RMSE vs Experiment = $(round(rmse; digits = 4)) kPa")
    end

    # Write ParaView comparison launcher (animated breakwater + 3 wall ΔP(z) charts).
    py_path(p) = repr(replace(abspath(p), '\\' => '/'))
    state_file = joinpath(SimMetaData.SaveLocation, "BreakwaterComparison_$(cfg.tag).py")
    write(state_file, """
from pathlib import Path
from types import SimpleNamespace
import runpy

args = SimpleNamespace(
    results=Path($(py_path(SimMetaData.SaveLocation))),
    output=Path($(py_path(SimMetaData.SaveLocation))),
    simulation_state=Path($(py_path(joinpath(SimMetaData.SaveLocation, "PerforatedBreakwater_SingleVTKHDFStateFile.py")))),
    tag=$(repr(cfg.tag)),
    x_center=$(L + 0.5 * (s + cfg.B)),
    z_center=$(0.5 * z_cover),
    z_max=$(z_cover + 0.05),
    t_peak=$front_peak_time,
)
runpy.run_path($(py_path(joinpath(@__DIR__, "paraview_pressure_plot.py"))))["make_pressure_plot"](args)
""")

    if open_paraview
        paraview = Sys.which("paraview")
        if paraview === nothing
            @warn "paraview not found on PATH; load $state_file in ParaView."
        else
            run(`$paraview --state=$state_file`; wait = false)
        end
    else
        pvpython = Sys.which("pvpython")
        pvpython !== nothing && run(`$pvpython --force-offscreen-rendering $state_file`)
    end

    return SimParticles
end
