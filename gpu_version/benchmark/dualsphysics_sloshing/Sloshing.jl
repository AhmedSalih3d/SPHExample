# DualSPHysics 01_Sloshing (SPHERIC Test 10) 3D Benchmark
# Reference: https://dualsphysics.github.io/docs/benchmarks/sloshing/
#
# Usage:
#   julia --project=gpu_version gpu_version/benchmark/dualsphysics_sloshing/Sloshing.jl
#
# Optional environment variables:
#   SPH_DP=0.005              Particle spacing in meters (default: 0.005; DualSPHysics full res: 0.002)
#   SPH_DURATION=8.30         Simulation duration in seconds (default: 8.30)
#   SPH_DUALSPHYSICS_DIR=...  Optional DualSPHysics output directory for side-by-side comparison
#   SPH_SKIP_PARAVIEW=1       Skip pvpython .pvsm/.png generation

using CSV
using CUDA
using DataFrames
using HDF5
using LinearAlgebra: norm
using Printf
using SPHExampleGPU
using StaticArrays
using StructArrays

const BENCHMARK_DIR = @__DIR__
const REFERENCE_DIR = joinpath(BENCHMARK_DIR, "reference")
function _find_sloshing_file(rel_candidates...)
    for p in rel_candidates
        isfile(p) && return p
    end
    return first(rel_candidates)
end
const _DSPH_SLOSH_DIR = "C:\\DualSPHysics_v6.0.0\\DualSPHysics_v6.0\\examples\\benchmarks\\01_Sloshing"
const ACC_CSV = _find_sloshing_file(
    joinpath(REFERENCE_DIR, "SloshingAccData.csv"),
    joinpath(_DSPH_SLOSH_DIR, "SloshingAccData.csv"),
)
const EXP_TXT = _find_sloshing_file(
    joinpath(REFERENCE_DIR, "lateral_water_1x.txt"),
    joinpath(_DSPH_SLOSH_DIR, "reference", "SPHERIC_TestCase10", "data_files", "lateral_water_1x.txt"),
)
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
        g = f["VTKHDF"]
        step_values = read(g["Steps"]["Values"])
        pt_offsets = read(g["Steps"]["PointOffsets"])
        all_pts = read(g["Points"])
        all_rho = read(g["PointData"]["Density"])
        all_grp = read(g["PointData"]["GroupMarker"])

        n_steps = length(step_values)
        n_total = size(all_pts, 2)

        for s in 1:n_steps
            i0 = Int(pt_offsets[s]) + 1
            i1 = s < n_steps ? Int(pt_offsets[s + 1]) : n_total

            w_sum = 0.0
            p_sum = 0.0
            @inbounds for i in i0:i1
                all_grp[i] == 2 || continue
                dx = Float64(all_pts[1, i]) - SENSOR_POS[1]
                dy = Float64(all_pts[2, i]) - SENSOR_POS[2]
                dz = Float64(all_pts[3, i]) - SENSOR_POS[3]
                r2 = dx * dx + dy * dy + dz * dz
                r2 >= h2 && continue
                w = wendland_c2_3d(sqrt(r2), h) * vol
                rho = Float64(all_rho[i])
                p = B * ((rho / rho0)^gamma - 1.0)
                w_sum += w
                p_sum += p * w
            end

            push!(times, Float64(step_values[s]))
            push!(pressures, w_sum >= kclimit ? p_sum / w_sum : 0.0)
        end
    end

    return DataFrame(time = times, pressure_pa = pressures)
end

function load_experiment_csv(out_path::String; dt_sample::Float64 = 0.005, t_max::Float64 = 8.30)
    times = Float64[]
    pressures = Float64[]
    next_t = 0.0
    open(EXP_TXT, "r") do io
        for line in eachline(io)
            s = strip(line)
            (isempty(s) || startswith(s, "#") || startswith(s, "Time")) && continue
            parts = split(s)
            length(parts) >= 2 || continue
            t = tryparse(Float64, parts[1])
            p_mbar = tryparse(Float64, parts[2])
            (t === nothing || p_mbar === nothing) && continue
            t > t_max + 1e-6 && break
            if t >= next_t - 1e-9
                push!(times, t)
                push!(pressures, p_mbar * 100.0)
                next_t = t + dt_sample
            end
        end
    end
    df = DataFrame(time = times, pressure_pa = pressures)
    CSV.write(out_path, df)
    return df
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
    df = DataFrame(time = times, pressure_pa = pressures)
    CSV.write(out_path, df)
    return df
end

function find_default_dsph_dir(dp::Float64)
    env_dir = get(ENV, "SPH_DUALSPHYSICS_DIR", "")
    !isempty(env_dir) && isdir(env_dir) && return env_dir
    dp_tag4 = replace(@sprintf("%.4f", dp), "." => "")
    dp_tag3 = replace(@sprintf("%.3f", dp), "." => "")
    for candidate in (
        joinpath("C:\\DualSPHysics_v6.0.0\\DualSPHysics_v6.0\\examples\\benchmarks\\01_Sloshing", "SloshingAcc_dp$(dp_tag3)_out"),
        joinpath("C:\\DualSPHysics_v6.0.0\\DualSPHysics_v6.0\\examples\\benchmarks\\01_Sloshing", "SloshingAcc_dp$(dp_tag4)_out"),
        "C:\\DualSPHysics_v6.0.0\\DualSPHysics_v6.0\\examples\\benchmarks\\01_Sloshing\\SloshingAcc_out",
    )
        isdir(candidate) && return candidate
    end
    return ""
end

function main()
    dp = parse(Float64, get(ENV, "SPH_DP", "0.010"))
    duration = parse(Float64, get(ENV, "SPH_DURATION", "8.30"))
    dt_out = 0.01

    rho0 = 998.0
    g = 9.81
    h_swl = floor(Int, (WATER_HEIGHT - 0.5 * dp) / dp) * dp
    c0 = 20.0 * sqrt(g * h_swl)
    h = 1.30 * sqrt(3.0) * dp
    alpha = parse(Float64, get(ENV, "SPH_ALPHA", string(1e-6 * 10.0 / (h * c0))))

    use_cp = get(ENV, "SPH_CONSERVATIVE_PRESSURE", "0") == "1"
    cp_iters = parse(Int, get(ENV, "SPH_CP_ITERS", "4"))
    cp_density = get(ENV, "SPH_CP_DENSITY", "0") == "1"
    dp_tag = replace(@sprintf("%.4f", dp), "." => "")
    run_suffix = use_cp ? (cp_density ? "_cp_rho" : "_cp") : ""
    run_dir = joinpath(BENCHMARK_DIR, "runs", "dp_$(dp_tag)$(run_suffix)")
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

    FixedBoundary = SPHGeometry{Dimensions, FloatType}(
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

    ext_force = ExternalForce{Dimensions, FloatType}(
        2,
        ACC_CSV;
        center = (0.0, 0.0, 0.0),
        global_gravity = false,
    )

    output_times = collect(dt_out:dt_out:duration)

    shift_mode = typeof(ConsistentShifting(0.5; strength = 0.75, repulsion = 0.0, free_surface = true, corrected_pressure = false, ale = :ricci))
    use_divclean = get(ENV, "SPH_DIVCLEAN", "1") != "0"

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        shift_mode,
        NoKernelOutput,
        UpdatedMDBCNoPenetration,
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
    )

    SimViscosity = ArtificialViscosity(α = alpha; boundary_factor = 1)
    SimDensityDiffusion = FourtakasDensityDiffusion(; full = true)
    SimTimeStepping = SymplecticTimeStepping()
    SimMetaData.TimeSteppingMode = SimTimeStepping

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)

    @printf("Running SPHExampleGPU 3D Sloshing (dp=%.4f m, h=%.5f m, c0=%.2f m/s, alpha=%.5f, T=%.2f s)\n",
            dp, h, c0, alpha, duration)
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
        SimDivergenceCleaning = use_divclean ? DivergenceCleaning(; kappa = 20.0, courant = 0.2, gradient = :symmetric) : nothing,
        SimConservativePressure = use_cp ? ConservativePressure(; iterations = cp_iters, free_surface_threshold = 0.85, max_correction_ratio = 0.5, apply_to_density = cp_density) : nothing,
    )
    elapsed = time() - t_start
    @printf("Simulation finished in %.2f s\n", elapsed)

    vtkhdf_path = joinpath(run_dir, "Sloshing.vtkhdf")
    df_sph = extract_sensor_pressure(vtkhdf_path, h, dp, rho0, c0)
    sph_csv = joinpath(run_dir, "pressure_sph.csv")
    CSV.write(sph_csv, df_sph)

    exp_csv = joinpath(run_dir, "pressure_exp.csv")
    df_exp = load_experiment_csv(exp_csv; t_max = duration)

    dsph_dir = find_default_dsph_dir(dp)
    dsph_csv = joinpath(run_dir, "pressure_dualsphysics.csv")
    df_dsph = isempty(dsph_dir) ? nothing : load_dualsphysics_pressure(dsph_dir, dsph_csv)

    @printf("SPHExampleGPU Sensor 1 peak pressure: %.1f Pa (at t = %.2f s)\n",
            maximum(df_sph.pressure_pa), df_sph.time[argmax(df_sph.pressure_pa)])
    @printf("SPHERIC Test 10 Exp peak pressure:    %.1f Pa (at t = %.2f s)\n",
            maximum(df_exp.pressure_pa), df_exp.time[argmax(df_exp.pressure_pa)])
    if df_dsph !== nothing
        @printf("DualSPHysics v6.0 peak pressure:      %.1f Pa (at t = %.2f s)\n",
                maximum(df_dsph.pressure_pa), df_dsph.time[argmax(df_dsph.pressure_pa)])
        n_cmp = min(nrow(df_sph), nrow(df_dsph))
        rmse = sqrt(sum((df_sph.pressure_pa[1:n_cmp] .- df_dsph.pressure_pa[1:n_cmp]).^2) / n_cmp)
        @printf("Sensor 1 RMSE (SPHExampleGPU vs DualSPHysics v6.0, %d frames): %.1f Pa\n", n_cmp, rmse)
    end

    if get(ENV, "SPH_SKIP_PARAVIEW", "0") != "1"
        pvpython = Sys.which("pvpython")
        if pvpython === nothing
            for p in (
                "C:\\Program Files\\ParaView 6.0.0\\bin\\pvpython.exe",
                "C:\\Program Files\\ParaView 5.13.3\\bin\\pvpython.exe",
            )
                isfile(p) && (pvpython = p; break)
            end
        end
        if pvpython !== nothing
            cmd_args = [pvpython, "--force-offscreen-rendering", PARAVIEW_SCRIPT, run_dir]
            !isempty(dsph_dir) && push!(cmd_args, dsph_dir)
            run(Cmd(cmd_args))
        else
            @warn "pvpython not found; skipping SloshingComparison.pvsm generation."
        end
    end
end

main()
