# DualSPHysics 01_Sloshing (SPHERIC Test 10) 3D Benchmark
# Reference: https://dualsphysics.github.io/docs/benchmarks/sloshing/
#
# Self-contained and runnable on any PC with a CUDA-capable NVIDIA GPU (uses the
# SPHERIC Test 10 excitation and experimental pressure datasets bundled in this
# repository; no local DualSPHysics or ParaView installation is required).
#
# Usage:
#   julia --project=gpu_version gpu_version/benchmark/dualsphysics_sloshing/Sloshing.jl
#   (or directly: julia gpu_version/benchmark/dualsphysics_sloshing/Sloshing.jl)
#
# Optional environment variables:
#   SPH_DP=0.010                   Particle spacing in meters (default: 0.010; full SPHERIC res: 0.002)
#   SPH_DURATION=8.30              Simulation duration in seconds (default: 8.30)
#   SPH_CONSERVATIVE_PRESSURE=1    Enable 1st-order strictly-central ConservativePressure (default: 1)
#   SPH_CP_ITERS=4                 ConservativePressure Block-PCG iterations (default: 4)
#   SPH_CP_DENSITY=0               Apply 1st-order B^-1 velocity divergence to dρ/dt (default: 0)
#   SPH_DIVCLEAN=1                 Enable symmetric DivergenceCleaning (default: 1)
#   SPH_ALPHA=...                  Artificial viscosity α (default: 1e-6 * 10 / (h * c0))
#   SPH_OUTPUT_DIR=...             Custom output directory (default: runs/dp_<dp>[_cp[_rho]])
#   SPH_ACC_CSV=...                Optional custom 7-column semicolon-separated acceleration CSV
#   SPH_EXP_DATA=...               Optional custom experimental Sensor 1 pressure file (.csv or .txt)
#   SPH_DUALSPHYSICS_DIR=...       Optional DualSPHysics output directory for side-by-side comparison
#   SPH_SKIP_PARAVIEW=1            Skip pvpython .pvsm/.png generation
#   SPH_PVPYTHON=...               Optional explicit path to pvpython executable

if Base.find_package("SPHExampleGPU") === nothing
    _gpu_project = normpath(joinpath(@__DIR__, "..", "..", "Project.toml"))
    if isdefined(Base, :set_active_project)
        Base.set_active_project(_gpu_project)
    else
        import Pkg
        Pkg.activate(dirname(_gpu_project); io = devnull)
    end
end

using CSV
using CUDA
using HDF5
using Printf
using SPHExampleGPU
using StaticArrays
using StructArrays

const BENCHMARK_DIR = @__DIR__
const GPU_VERSION_DIR = normpath(joinpath(BENCHMARK_DIR, "..", ".."))
const REFERENCE_DIR = joinpath(BENCHMARK_DIR, "reference")
const BUNDLED_SLOSHING_DIR = joinpath(GPU_VERSION_DIR, "example", "data", "sloshing_tank")
const BUNDLED_MOTION_DAT = joinpath(BUNDLED_SLOSHING_DIR, "CaseSloshingMotionData.dat")
const BUNDLED_ACC_CSV = joinpath(BUNDLED_SLOSHING_DIR, "CaseSloshingAccData.csv")
const BUNDLED_EXP_CSV = joinpath(GPU_VERSION_DIR, "validation cases", "spheric_test_10", "reference", "lateral_water.csv")
const PARAVIEW_SCRIPT = joinpath(BENCHMARK_DIR, "paraview_sloshing.py")

# Exact SloshingAcc_Def.xml interior tank dimensions [m]
const TANK_XMIN = -0.450
const TANK_XMAX =  0.450
const TANK_YMIN = -0.031
const TANK_YMAX =  0.031
const TANK_ZMIN =  0.000
const TANK_ZMAX =  0.508
const WATER_HEIGHT = 0.093
const SENSOR_POS = SVector{3, Float64}(-0.450, 0.0, 0.093)

function _env_bool(key::String, default::Bool)
    raw = strip(get(ENV, key, ""))
    isempty(raw) && return default
    val = lowercase(raw)
    val in ("1", "true", "yes", "on") && return true
    val in ("0", "false", "no", "off") && return false
    throw(ArgumentError("Invalid boolean for $key: $(repr(raw)) (use 1/0 or true/false)"))
end

function build_sloshing_particles(dp::Float64; n_layers::Int = 4)
    wall_positions = SVector{3, Float64}[]
    fluid_positions = SVector{3, Float64}[]

    # Lattice aligned with DualSPHysics GenCase (half-dp offset inside interior walls)
    ix_min = -n_layers
    ix_max = round(Int, (TANK_XMAX - TANK_XMIN) / dp) + n_layers - 1
    iy_min = -n_layers
    iy_max = round(Int, (TANK_YMAX - TANK_YMIN) / dp) + n_layers - 1
    iz_min = -n_layers
    iz_max = round(Int, (TANK_ZMAX - TANK_ZMIN) / dp) + n_layers - 1

    nx_in = round(Int, (TANK_XMAX - TANK_XMIN) / dp)
    ny_in = round(Int, (TANK_YMAX - TANK_YMIN) / dp)
    nz_in = round(Int, (TANK_ZMAX - TANK_ZMIN) / dp)
    nz_water = floor(Int, (WATER_HEIGHT - 0.5 * dp) / dp)

    for iz in iz_min:iz_max
        z = TANK_ZMIN + (iz + 0.5) * dp
        in_z = 0 <= iz < nz_in
        for iy in iy_min:iy_max
            y = TANK_YMIN + (iy + 0.5) * dp
            in_y = 0 <= iy < ny_in
            for ix in ix_min:ix_max
                x = TANK_XMIN + (ix + 0.5) * dp
                in_x = 0 <= ix < nx_in

                if in_x && in_y && in_z
                    if iz < nz_water
                        push!(fluid_positions, SVector(x, y, z))
                    end
                else
                    push!(wall_positions, SVector(x, y, z))
                end
            end
        end
    end

    wall_ghosts = [
        2.0 * SVector(
            clamp(p[1], TANK_XMIN, TANK_XMAX),
            clamp(p[2], TANK_YMIN, TANK_YMAX),
            clamp(p[3], TANK_ZMIN, TANK_ZMAX),
        ) - p
        for p in wall_positions
    ]
    wall_normals = wall_ghosts .- wall_positions

    @printf("Generated %d particles (%d fluid, %d boundary) at dp = %.4f m\n",
            length(fluid_positions) + length(wall_positions), length(fluid_positions), length(wall_positions), dp)
    return fluid_positions, wall_positions, wall_ghosts, wall_normals
end

function load_sloshing_external_force(::Type{T}, g::Float64) where {T <: AbstractFloat}
    env_acc = strip(get(ENV, "SPH_ACC_CSV", ""))
    if !isempty(env_acc)
        isfile(env_acc) || error("SPH_ACC_CSV file not found: $env_acc")
        return ExternalForce{3, T}(2, env_acc; center = (0.0, 0.0, 0.0), global_gravity = false)
    end

    local_acc = joinpath(REFERENCE_DIR, "SloshingAccData.csv")
    if isfile(local_acc)
        return ExternalForce{3, T}(2, local_acc; center = (0.0, 0.0, 0.0), global_gravity = false)
    end

    # Reconstruct DualSPHysics v6.0 SloshingAccData to Float32 machine precision from the
    # repository-bundled SPHERIC Test 10 roll angle and angular acceleration tables.
    if isfile(BUNDLED_MOTION_DAT) && isfile(BUNDLED_ACC_CSV)
        motion = CSV.File(
            BUNDLED_MOTION_DAT;
            header = [:t, :deg],
            delim = '\t',
            ignorerepeated = true,
            comment = "#",
            types = Float64,
            strict = true,
        )
        acc = CSV.File(
            BUNDLED_ACC_CSV;
            header = [:t, :ax, :ay, :az, :alx, :aly, :alz],
            delim = ';',
            comment = "#",
            types = Float64,
            strict = true,
        )
        times = motion.t
        degs = motion.deg
        aly = acc.aly
        length(times) == length(aly) || error("Mismatched sample counts between $(BUNDLED_MOTION_DAT) and $(BUNDLED_ACC_CSV)")
        linear = [SVector{3, Float64}(-g * sind(degs[k]), 0.0, -g * cosd(degs[k])) for k in eachindex(times)]
        angular = [SVector{3, Float64}(0.0, aly[k], 0.0) for k in eachindex(times)]
        return ExternalForce{3, T}(
            2;
            times = times,
            linear_acceleration = linear,
            angular_acceleration = angular,
            center = (0.0, 0.0, 0.0),
            global_gravity = false,
        )
    end

    dsph_root = strip(get(ENV, "DUALSPHYSICS_ROOT", ""))
    if !isempty(dsph_root)
        cand = joinpath(dsph_root, "examples", "benchmarks", "01_Sloshing", "SloshingAccData.csv")
        if isfile(cand)
            return ExternalForce{3, T}(2, cand; center = (0.0, 0.0, 0.0), global_gravity = false)
        end
    end

    error("Could not locate sloshing excitation data (checked SPH_ACC_CSV, $(local_acc), and bundled $(BUNDLED_SLOSHING_DIR)).")
end

@inline function wendland_c2_3d(r::Float64, h::Float64)
    q = r / h
    q >= 2.0 && return 0.0
    t = 1.0 - 0.5 * q
    return (21.0 / (16.0 * pi * h^3)) * (t^4) * (2.0 * q + 1.0)
end

function extract_sensor_pressure(vtkhdf_path::String, h::Float64, dp::Float64, rho0::Float64, c0::Float64; kclimit::Float64 = 0.01)
    gamma = 7.0
    B = rho0 * c0^2 / gamma
    vol = dp^3
    h2 = (2.0 * h)^2

    times = Float64[]
    pressures = Float64[]

    h5open(vtkhdf_path, "r") do f
        vtk_root = f["VTKHDF"]
        g = haskey(vtk_root, "Particles") ? vtk_root["Particles"] : vtk_root
        step_values = read(g["Steps"]["Values"])
        pt_offsets = read(g["Steps"]["PointOffsets"])
        npts_per_step = haskey(g, "NumberOfPoints") ? read(g["NumberOfPoints"]) : nothing
        pts_ds = g["Points"]
        rho_ds = g["PointData"]["Density"]
        grp_ds = g["PointData"]["GroupMarker"]

        n_steps = length(step_values)
        n_total = size(pts_ds, 2)
        sizehint!(times, n_steps)
        sizehint!(pressures, n_steps)

        for s in 1:n_steps
            i0 = Int(pt_offsets[s]) + 1
            i1 = if npts_per_step !== nothing
                i0 + Int(npts_per_step[s]) - 1
            else
                s < n_steps ? Int(pt_offsets[s + 1]) : n_total
            end

            pts = pts_ds[:, i0:i1]
            rhos = rho_ds[i0:i1]
            grps = grp_ds[i0:i1]

            w_sum = 0.0
            p_sum = 0.0
            @inbounds for i in eachindex(rhos)
                grps[i] == 2 || continue
                dx = Float64(pts[1, i]) - SENSOR_POS[1]
                dy = Float64(pts[2, i]) - SENSOR_POS[2]
                dz = Float64(pts[3, i]) - SENSOR_POS[3]
                r2 = dx * dx + dy * dy + dz * dz
                r2 >= h2 && continue
                w = wendland_c2_3d(sqrt(r2), h) * vol
                rho = Float64(rhos[i])
                p = B * ((rho / rho0)^gamma - 1.0)
                w_sum += w
                p_sum += p * w
            end

            push!(times, Float64(step_values[s]))
            push!(pressures, w_sum >= kclimit ? p_sum / w_sum : 0.0)
        end
    end

    return (time = times, pressure_pa = pressures)
end

function _find_experiment_source()
    env_exp = strip(get(ENV, "SPH_EXP_DATA", ""))
    if !isempty(env_exp)
        isfile(env_exp) || error("SPH_EXP_DATA file not found: $env_exp")
        return env_exp
    end
    for cand in (
        joinpath(REFERENCE_DIR, "lateral_water_1x.txt"),
        BUNDLED_EXP_CSV,
    )
        isfile(cand) && return cand
    end
    dsph_root = strip(get(ENV, "DUALSPHYSICS_ROOT", ""))
    if !isempty(dsph_root)
        cand = joinpath(dsph_root, "examples", "benchmarks", "01_Sloshing", "reference",
                        "SPHERIC_TestCase10", "data_files", "lateral_water_1x.txt")
        isfile(cand) && return cand
    end
    return nothing
end

function load_experiment_csv(out_path::String; dt_sample::Float64 = 0.005, t_max::Float64 = 8.30)
    src = _find_experiment_source()
    if src === nothing
        @warn "SPHERIC Test 10 experimental pressure data not found; skipping experimental comparison."
        return nothing
    end

    times = Float64[]
    pressures = Float64[]
    next_t = 0.0
    is_csv = endswith(lowercase(src), ".csv")

    open(src, "r") do io
        for line in eachline(io)
            s = strip(line)
            (isempty(s) || startswith(s, "#") || startswith(s, "Time") || startswith(s, "time")) && continue
            parts = is_csv ? split(s, ',') : split(s)
            length(parts) >= 2 || continue
            t = tryparse(Float64, strip(parts[1]))
            p_raw = tryparse(Float64, strip(parts[2]))
            (t === nothing || p_raw === nothing) && continue
            t > t_max + 1e-6 && break
            if t >= next_t - 1e-9
                push!(times, t)
                push!(pressures, is_csv ? p_raw : p_raw * 100.0)
                next_t = t + dt_sample
            end
        end
    end
    isempty(times) && return nothing

    tbl = (time = times, pressure_pa = pressures)
    CSV.write(out_path, tbl)
    return tbl
end

function load_dualsphysics_pressure(dsph_dir::String, out_path::String)
    candidates = [
        joinpath(dsph_dir, "measure", "Pressure_Press.csv"),
        joinpath(dsph_dir, "measure", "Pressure.csv"),
    ]
    src = findfirst(isfile, candidates)
    src === nothing && return nothing
    path = candidates[src]

    times = Float64[]
    pressures = Float64[]
    open(path, "r") do io
        for line in eachline(io)
            s = strip(line)
            (isempty(s) || startswith(s, "Part") || startswith(s, "Points") || startswith(s, "Pos")) && continue
            parts = split(s, ';')
            length(parts) >= 3 || continue
            t = tryparse(Float64, strip(parts[2]))
            p = tryparse(Float64, strip(parts[3]))
            (t === nothing || p === nothing) && continue
            push!(times, t)
            push!(pressures, p)
        end
    end
    isempty(times) && return nothing
    tbl = (time = times, pressure_pa = pressures)
    CSV.write(out_path, tbl)
    return tbl
end

function find_default_dsph_dir(dp::Float64)
    env_dir = strip(get(ENV, "SPH_DUALSPHYSICS_DIR", ""))
    !isempty(env_dir) && isdir(env_dir) && return env_dir
    dsph_root = strip(get(ENV, "DUALSPHYSICS_ROOT", ""))
    isempty(dsph_root) && return ""
    slosh_root = joinpath(dsph_root, "examples", "benchmarks", "01_Sloshing")
    dp_tag4 = replace(@sprintf("%.4f", dp), "." => "")
    dp_tag3 = replace(@sprintf("%.3f", dp), "." => "")
    for candidate in (
        joinpath(slosh_root, "SloshingAcc_dp$(dp_tag3)_out"),
        joinpath(slosh_root, "SloshingAcc_dp$(dp_tag4)_out"),
        joinpath(slosh_root, "SloshingAcc_out"),
    )
        isdir(candidate) && return candidate
    end
    return ""
end

function find_pvpython()
    env_pv = strip(get(ENV, "SPH_PVPYTHON", ""))
    if !isempty(env_pv)
        isfile(env_pv) && return env_pv
        @warn "SPH_PVPYTHON points to a missing file: $env_pv"
    end
    found = Sys.which("pvpython")
    found !== nothing && return found
    if Sys.iswindows()
        bases = unique(filter(!isempty, [get(ENV, "ProgramFiles", ""), "C:\\Program Files"]))
        for base in bases
            isdir(base) || continue
            entries = sort(filter(e -> startswith(e, "ParaView"), readdir(base)); rev = true)
            for entry in entries
                cand = joinpath(base, entry, "bin", "pvpython.exe")
                isfile(cand) && return cand
            end
        end
    elseif Sys.isapple()
        if isdir("/Applications")
            entries = sort(filter(e -> startswith(e, "ParaView") && endswith(e, ".app"), readdir("/Applications")); rev = true)
            for entry in entries
                cand = joinpath("/Applications", entry, "Contents", "bin", "pvpython")
                isfile(cand) && return cand
            end
        end
    else
        for cand in ("/usr/bin/pvpython", "/usr/local/bin/pvpython")
            isfile(cand) && return cand
        end
    end
    return nothing
end

function series_rmse(t_a::AbstractVector{Float64}, y_a::AbstractVector{Float64},
                     t_b::AbstractVector{Float64}, y_b::AbstractVector{Float64})
    (isempty(t_a) || isempty(t_b)) && return (NaN, 0)
    t_min = max(first(t_a), first(t_b))
    t_max = min(last(t_a), last(t_b))
    sq_sum = 0.0
    n = 0
    j = 1
    nb = length(t_b)
    @inbounds for i in eachindex(t_a, y_a)
        t = t_a[i]
        (t < t_min - 1e-9 || t > t_max + 1e-9) && continue
        while j < nb && t_b[j + 1] < t
            j += 1
        end
        yb = if j >= nb || t <= t_b[1]
            y_b[clamp(j, 1, nb)]
        else
            dt = t_b[j + 1] - t_b[j]
            frac = dt > 0.0 ? clamp((t - t_b[j]) / dt, 0.0, 1.0) : 0.0
            y_b[j] + frac * (y_b[j + 1] - y_b[j])
        end
        d = y_a[i] - yb
        sq_sum += d * d
        n += 1
    end
    return n > 0 ? (sqrt(sq_sum / n), n) : (NaN, 0)
end

function main()
    CUDA.functional() || error("Sloshing.jl requires a functional CUDA-capable NVIDIA GPU.")

    dp = parse(Float64, get(ENV, "SPH_DP", "0.010"))
    duration = parse(Float64, get(ENV, "SPH_DURATION", "8.30"))
    dt_out = 0.01

    rho0 = 998.0
    g = 9.81
    h_swl = floor(Int, (WATER_HEIGHT - 0.5 * dp) / dp) * dp
    c0 = 20.0 * sqrt(g * h_swl)
    h = 1.30 * sqrt(3.0) * dp
    solver_preset = lowercase(strip(get(ENV, "SPH_SOLVER_PRESET", "")))
    use_isph = solver_preset == "isph"
    use_salih_cp = solver_preset == "wcsph_salih"
    alpha_default = use_salih_cp ? 0.01 : (1e-6 * 10.0 / (h * c0))
    alpha = parse(Float64, get(ENV, "SPH_ALPHA", string(alpha_default)))

    use_cp = _env_bool("SPH_CONSERVATIVE_PRESSURE", true)
    cp_iters = parse(Int, get(ENV, "SPH_CP_ITERS", "4"))
    cp_density = _env_bool("SPH_CP_DENSITY", true)
    cp_bulk = parse(Float64, get(ENV, "SPH_CP_BULK", "0.0"))
    use_divclean = _env_bool("SPH_DIVCLEAN", true)
    skip_paraview = _env_bool("SPH_SKIP_PARAVIEW", false)

    dp_tag = replace(@sprintf("%.4f", dp), "." => "")
    run_suffix = use_cp ? string(cp_density ? "_cp_rho" : "_cp", cp_bulk > 0 ? "_b$(replace(string(cp_bulk), "." => ""))" : "") : ""
    custom_out = strip(get(ENV, "SPH_OUTPUT_DIR", ""))
    run_dir = isempty(custom_out) ? joinpath(BENCHMARK_DIR, "runs", "dp_$(dp_tag)$(run_suffix)") : abspath(custom_out)
    mkpath(run_dir)

    Dimensions = 3
    FloatType = Float32

    fluid_positions, wall_positions, wall_ghosts, wall_normals = build_sloshing_particles(dp)

    SimConstants = SimulationConstants{FloatType}(
        Dimensions;
        dx = dp,
        ρ₀ = rho0,
        c₀ = c0,
        γ = 7.0,
        g = g,
        CFL = 0.2,
        δᵩ = 0.1,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(h),
    )

    BMode = use_salih_cp ? SalihBC : UpdatedMDBCNoPenetration

    FixedBoundary = if BMode === SalihBC
        SPHGeometry{Dimensions, FloatType}(
            Particles = particle_struct_array(wall_positions, SimConstants.ρ₀),
            GroupMarker = 1,
            Type = Fixed,
            Motion = nothing,
        )
    else
        SPHGeometry{Dimensions, FloatType}(
            Particles = particle_struct_array(
                wall_positions,
                SimConstants.ρ₀;
                GhostPoints = wall_ghosts,
                GhostNormals = wall_normals,
            ),
            GroupMarker = 1,
            Type = Fixed,
            Motion = nothing,
        )
    end

    water_level = maximum(last, fluid_positions)
    fluid_density = hydrostatic_density(fluid_positions, SimConstants; water_level)

    Water = SPHGeometry{Dimensions, FloatType}(
        Particles = StructArray((
            Position = [SVector{3, FloatType}(p) for p in fluid_positions],
            Density = fluid_density,
        )),
        GroupMarker = 2,
        Type = Fluid,
        Motion = nothing,
    )

    SimulationGeometry = [FixedBoundary, Water]
    ext_force = load_sloshing_external_force(FloatType, g)

    output_times = collect(dt_out:dt_out:duration)
    isempty(output_times) && push!(output_times, duration)

    shift_mode = (use_isph || use_salih_cp) ? NoShifting :
        typeof(ConsistentShifting(0.5; strength = 0.75, repulsion = 0.0, free_surface = true, corrected_pressure = false, ale = :ricci))

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        shift_mode,
        NoKernelOutput,
        BMode,
        StoreLog,
    }(
        SimulationName = "Sloshing",
        SaveLocation = run_dir,
        SimulationTime = duration,
        OutputTimes = output_times,
        VisualizeInParaview = false,
        ExportSingleVTKHDF = true,
        ExportGridCells = false,
        OpenLogFile = false,
        GPUCacheInteractionFields = false,
        GPUBoundaryForces = !(use_salih_cp || (!use_isph && use_cp)),
        GPUFuseCorrector = use_salih_cp || (!use_isph && use_cp),
        GPUTensileInstabilityControl = false,
        GPURebuildSkin = use_isph ? 0.04 : 0.0,
    )

    SimViscosity = ArtificialViscosity(α = use_isph ? 0.02 : alpha; boundary_factor = 1)
    SimDensityDiffusion = use_isph ? ZeroDensityDiffusion() : FourtakasDensityDiffusion(; full = true)
    SimTimeStepping = use_isph ?
        isph_case_time_stepping(
            rtol = 2e-3, maxiter = 120,
            free_surface = true, free_surface_detection = :geometric,
            density_invariant = true,
            boundary_pressure_bc = :adami,
            shifting_strength = 0.2, max_shift_fraction = 0.05,
        ) :
        lowercase(strip(get(ENV, "SPH_TIME_STEPPING", ""))) == "single_neighbor" ? SingleNeighborTimeStepping() : SymplecticTimeStepping()
    SimMetaData.TimeSteppingMode = SimTimeStepping
    cp_cfg = if use_isph
        nothing
    elseif use_salih_cp
        ConservativePressure(;
            iterations = 2, solve_every = 2, free_surface_threshold = 0.85, max_correction_ratio = 0.5,
            apply_to_density = false, bulk_viscosity = 0.15,
            shifting_pressure_coeff = 0.0005, shifting_flow_coeff = 8.0, shifting_mode = :conservative_ale,
            conservative_viscosity = 0.0, salih_consistent_operators = true,
        )
    elseif use_cp
        ConservativePressure(; iterations = cp_iters, free_surface_threshold = 0.85, max_correction_ratio = 0.5, apply_to_density = cp_density, bulk_viscosity = cp_bulk)
    else
        nothing
    end

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)

    cp_desc = cp_cfg !== nothing ? @sprintf("on (iters=%d, apply_to_density=%s, bulk_viscosity=%.3f)", cp_cfg.iterations, cp_cfg.apply_to_density, cp_cfg.bulk_viscosity) : "off"
    @printf("Running SPHExampleGPU 3D Sloshing (dp=%.4f m, h=%.5f m, c0=%.2f m/s, alpha=%.5f, T=%.2f s, ConservativePressure=%s, DivClean=%s)\n",
            dp, h, c0, alpha, duration, cp_desc, (!use_isph && !use_salih_cp && use_divclean) ? "on" : "off")
    t_start = time()
    RunSimulation(
        SimGeometry = SimulationGeometry,
        SimMetaData = SimMetaData,
        SimConstants = SimConstants,
        SimKernel = SimKernel,
        SimLogger = SimLogger,
        SimParticles = SimParticles,
        SimViscosity = SimViscosity,
        SimDensityDiffusion = SimDensityDiffusion,
        SimTimeStepping = SimTimeStepping,
        SimExternalForces = ext_force,
        SimDivergenceCleaning = (!use_isph && !use_salih_cp && use_divclean) ? DivergenceCleaning(; kappa = 20.0, courant = 0.2, gradient = :symmetric) : nothing,
        SimConservativePressure = cp_cfg,
    )
    elapsed = time() - t_start
    @printf("Simulation finished in %.2f s\n", elapsed)

    vtkhdf_path = joinpath(run_dir, "Sloshing.vtkhdf")
    df_sph = extract_sensor_pressure(vtkhdf_path, h, dp, rho0, c0)
    sph_csv = joinpath(run_dir, "pressure_sph.csv")
    CSV.write(sph_csv, df_sph)

    exp_csv = joinpath(run_dir, "pressure_exp.csv")
    t_exp_max = isempty(df_sph.time) ? duration : max(duration, last(df_sph.time) + 0.01)
    df_exp = load_experiment_csv(exp_csv; t_max = t_exp_max)
    df_exp === nothing && isfile(exp_csv) && rm(exp_csv)

    dsph_dir = find_default_dsph_dir(dp)
    dsph_csv = joinpath(run_dir, "pressure_dualsphysics.csv")
    df_dsph = isempty(dsph_dir) ? nothing : load_dualsphysics_pressure(dsph_dir, dsph_csv)
    df_dsph === nothing && isfile(dsph_csv) && rm(dsph_csv)

    if !isempty(df_sph.pressure_pa)
        i_peak = argmax(df_sph.pressure_pa)
        @printf("SPHExampleGPU Sensor 1 peak pressure: %.1f Pa (at t = %.2f s)\n",
                df_sph.pressure_pa[i_peak], df_sph.time[i_peak])
    end
    if df_exp !== nothing && !isempty(df_exp.pressure_pa)
        i_exp = argmax(df_exp.pressure_pa)
        @printf("SPHERIC Test 10 Exp peak pressure:    %.1f Pa (at t = %.2f s)\n",
                df_exp.pressure_pa[i_exp], df_exp.time[i_exp])
        rmse_exp, n_exp = series_rmse(df_sph.time, df_sph.pressure_pa, df_exp.time, df_exp.pressure_pa)
        if n_exp > 0
            @printf("Sensor 1 RMSE (SPHExampleGPU vs SPHERIC Test 10 Exp, %d frames): %.1f Pa\n", n_exp, rmse_exp)
        end
    end
    if df_dsph !== nothing && !isempty(df_dsph.pressure_pa)
        i_dsph = argmax(df_dsph.pressure_pa)
        @printf("DualSPHysics v6.0 peak pressure:      %.1f Pa (at t = %.2f s)\n",
                df_dsph.pressure_pa[i_dsph], df_dsph.time[i_dsph])
        rmse_dsph, n_cmp = series_rmse(df_sph.time, df_sph.pressure_pa, df_dsph.time, df_dsph.pressure_pa)
        if n_cmp > 0
            @printf("Sensor 1 RMSE (SPHExampleGPU vs DualSPHysics v6.0, %d frames): %.1f Pa\n", n_cmp, rmse_dsph)
        end
    end

    if !skip_paraview
        pvpython = find_pvpython()
        if pvpython !== nothing
            cmd_args = [pvpython, "--force-offscreen-rendering", PARAVIEW_SCRIPT, run_dir]
            !isempty(dsph_dir) && push!(cmd_args, dsph_dir)
            try
                run(Cmd(cmd_args))
            catch e
                @warn "pvpython failed; skipping SloshingComparison.pvsm generation." exception = (e, catch_backtrace())
            end
        else
            @warn "pvpython not found; skipping SloshingComparison.pvsm generation."
        end
    end
end

main()
