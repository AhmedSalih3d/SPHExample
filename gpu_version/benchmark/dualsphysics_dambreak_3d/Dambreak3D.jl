# DualSPHysics 02_Dambreak (3D Kleefsman / SPHERIC Test 2) Benchmark
# Reference: https://dualsphysics.github.io/docs/benchmarks/dambreak_3d/
#
# Usage:
#   julia --project=gpu_version gpu_version/benchmark/dualsphysics_dambreak_3d/Dambreak3D.jl
#
# Optional environment variables:
#   SPH_DP=0.0322             Particle spacing [m] (default: BoxLength/5 = 0.0322; full res: 0.00805)
#   SPH_DURATION=3.0          Simulation duration [s] (default: 3.0; full res: 7.4)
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
const PARAVIEW_SCRIPT = joinpath(BENCHMARK_DIR, "paraview_dambreak_3d.py")

# Exact Dambreak_Def.xml interior dimensions [m]
const TANK_XMIN = 0.0
const TANK_XMAX = 3.220
const TANK_YMIN = -0.500
const TANK_YMAX = 0.500
const TANK_ZMIN = 0.0
const TANK_ZMAX = 1.000
const WATER_LENGTH = 1.228
const WATER_HEIGHT = 0.550

# Obstacle box [m]
const BOX_XMIN = 2.476 - 0.161 / 2
const BOX_XMAX = 2.476 + 0.161 / 2
const BOX_YMIN = -0.403 / 2
const BOX_YMAX =  0.403 / 2
const BOX_ZMIN = 0.0
const BOX_ZMAX = 0.161

# Pressure sensor P1 on front face of obstacle
const SENSOR_P1 = SVector{3, Float64}(2.3955, -0.0255, 0.026367)

function build_dambreak3d_particles(dp::Float64; n_layers::Int = 4)
    wall_positions = SVector{3, Float64}[]
    wall_ghosts = SVector{3, Float64}[]
    fluid_positions = SVector{3, Float64}[]

    nx_in = round(Int, (TANK_XMAX - TANK_XMIN) / dp)
    ny_in = round(Int, (TANK_YMAX - TANK_YMIN) / dp)
    nz_in = round(Int, (TANK_ZMAX - TANK_ZMIN) / dp)

    for iz in -n_layers:(nz_in - 1)
        z = TANK_ZMIN + (iz + 0.5) * dp
        in_z = iz >= 0
        for iy in -n_layers:(ny_in + n_layers - 1)
            y = TANK_YMIN + (iy + 0.5) * dp
            in_y = 0 <= iy < ny_in
            for ix in -n_layers:(nx_in + n_layers - 1)
                x = TANK_XMIN + (ix + 0.5) * dp
                in_x = 0 <= ix < nx_in

                if in_x && in_y && in_z
                    in_box = (BOX_XMIN <= x <= BOX_XMAX) && (BOX_YMIN <= y <= BOX_YMAX) && (z <= BOX_ZMAX)
                    if in_box
                        p = SVector(x, y, z)
                        # Project outward to nearest face of the obstacle box
                        dx_l = x - BOX_XMIN
                        dx_r = BOX_XMAX - x
                        dy_l = y - BOX_YMIN
                        dy_r = BOX_YMAX - y
                        dz_t = BOX_ZMAX - z
                        m = min(dx_l, dx_r, dy_l, dy_r, dz_t)
                        q = if m == dx_l
                            SVector(BOX_XMIN, y, z)
                        elseif m == dx_r
                            SVector(BOX_XMAX, y, z)
                        elseif m == dy_l
                            SVector(x, BOX_YMIN, z)
                        elseif m == dy_r
                            SVector(x, BOX_YMAX, z)
                        else
                            SVector(x, y, BOX_ZMAX)
                        end
                        push!(wall_positions, p)
                        push!(wall_ghosts, 2.0 * q - p)
                    elseif x <= WATER_LENGTH && z <= WATER_HEIGHT
                        push!(fluid_positions, SVector(x, y, z))
                    end
                else
                    p = SVector(x, y, z)
                    q = SVector(
                        clamp(x, TANK_XMIN, TANK_XMAX),
                        clamp(y, TANK_YMIN, TANK_YMAX),
                        max(z, TANK_ZMIN),
                    )
                    push!(wall_positions, p)
                    push!(wall_ghosts, 2.0 * q - p)
                end
            end
        end
    end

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
                dx = Float64(all_pts[1, i]) - SENSOR_P1[1]
                dy = Float64(all_pts[2, i]) - SENSOR_P1[2]
                dz = Float64(all_pts[3, i]) - SENSOR_P1[3]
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

function load_dualsphysics_pressure(dsph_dir::String, out_path::String)
    src = joinpath(dsph_dir, "measure", "Pressure_Press.csv")
    isfile(src) || return nothing
    times = Float64[]
    pressures = Float64[]
    open(src, "r") do io
        for line in eachline(io)
            parts = split(line, ';')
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

function main()
    dp = parse(Float64, get(ENV, "SPH_DP", "0.020125"))
    duration = parse(Float64, get(ENV, "SPH_DURATION", "3.0"))
    dt_out = 0.01

    Dimensions = 3
    FloatType = Float32
    rho0 = 999.0
    g = 9.81
    c0 = 20.0 * sqrt(g * WATER_HEIGHT)
    h = 1.30 * sqrt(3.0) * dp
    alpha = 0.01

    dp_tag = replace(@sprintf("%.4f", dp), "." => "")
    run_dir = joinpath(BENCHMARK_DIR, "runs", "dp_$(dp_tag)")
    mkpath(run_dir)

    fluid_positions, wall_positions, wall_ghosts, wall_normals = build_dambreak3d_particles(dp)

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

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(WendlandC2(); h = FloatType(h))

    solver_preset = lowercase(strip(get(ENV, "SPH_SOLVER_PRESET", "")))
    use_isph = solver_preset == "isph"
    use_salih_cp = solver_preset == "wcsph_salih"
    BMode = use_salih_cp ? SalihBC : UpdatedMDBCNoPenetration
    custom_out = strip(get(ENV, "SPH_OUTPUT_DIR", ""))
    isempty(custom_out) || (run_dir = abspath(custom_out))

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
    output_times = collect(dt_out:dt_out:duration)
    isempty(output_times) && push!(output_times, duration)

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        BMode,
        StoreLog,
    }(
        SimulationName = "Dambreak3D",
        SaveLocation = run_dir,
        SimulationTime = duration,
        OutputTimes = output_times,
        VisualizeInParaview = false,
        ExportSingleVTKHDF = true,
        ExportGridCells = false,
        OpenLogFile = false,
        GPUCacheInteractionFields = false,
        GPUBoundaryForces = !use_salih_cp,
        GPUFuseCorrector = use_salih_cp,
        GPUTensileInstabilityControl = false,
        GPURebuildSkin = use_isph ? 0.04 : 0.0,
    )

    SimViscosity = ArtificialViscosity(α = use_isph ? 0.02 : alpha; boundary_factor = 1)
    SimDensityDiffusion = use_isph ? ZeroDensityDiffusion() : FourtakasDensityDiffusion(; full = true)
    SimTimeStepping = use_isph ?
        ISPHTimeStepping(
            rtol = 2e-3, maxiter = 120,
            free_surface = true, free_surface_detection = :geometric,
            density_invariant = true,
            boundary_pressure_bc = :adami,
            preconditioner = :jacobi,
            shifting_strength = 0.2, max_shift_fraction = 0.05,
        ) :
        SymplecticTimeStepping()
    SimMetaData.TimeSteppingMode = SimTimeStepping
    SimConservativePressure = use_salih_cp ? ConservativePressure(;
        iterations = 2, solve_every = 2, free_surface_threshold = 0.85, max_correction_ratio = 0.5,
        apply_to_density = false, bulk_viscosity = 0.15,
        regularization = 0.005, regularization_radius = 0.85, regularization_damping = 0.25,
        conservative_viscosity = 0.0, salih_consistent_operators = true,
        velocity_filter = 0.05, edge_weight = :linear2,
    ) : nothing

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)

    @printf("Running SPHExampleGPU 3D Dambreak (dp=%.4f m, h=%.5f m, c0=%.2f m/s, T=%.2f s)\n", dp, h, c0, duration)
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
        SimConservativePressure = SimConservativePressure,
    )
    elapsed = time() - t_start
    @printf("Simulation finished in %.2f s\n", elapsed)

    vtkhdf_path = joinpath(run_dir, "Dambreak3D.vtkhdf")
    df_sph = extract_sensor_pressure(vtkhdf_path, h, dp, rho0, c0)
    CSV.write(joinpath(run_dir, "pressure_p1_sph.csv"), df_sph)

    dsph_dir = get(ENV, "SPH_DUALSPHYSICS_DIR", "C:\\DualSPHysics_v6.0.0\\DualSPHysics_v6.0\\examples\\benchmarks\\02_Dambreak\\Dambreak_dp0020_out")
    df_dsph = isdir(dsph_dir) ? load_dualsphysics_pressure(dsph_dir, joinpath(run_dir, "pressure_p1_dualsphysics.csv")) : nothing

    @printf("SPHExampleGPU P1 peak pressure: %.1f Pa (at t = %.2f s)\n",
            maximum(df_sph.pressure_pa), df_sph.time[argmax(df_sph.pressure_pa)])
    if df_dsph !== nothing
        @printf("DualSPHysics v6.0 P1 peak:      %.1f Pa (at t = %.2f s)\n",
                maximum(df_dsph.pressure_pa), df_dsph.time[argmax(df_dsph.pressure_pa)])
        n_cmp = min(nrow(df_sph), nrow(df_dsph))
        rmse = sqrt(sum((df_sph.pressure_pa[1:n_cmp] .- df_dsph.pressure_pa[1:n_cmp]).^2) / n_cmp)
        @printf("Sensor P1 RMSE (SPHExampleGPU vs DualSPHysics v6.0, %d frames): %.1f Pa\n", n_cmp, rmse)
    end

    if get(ENV, "SPH_SKIP_PARAVIEW", "0") != "1"
        pvpython = Sys.which("pvpython")
        if pvpython !== nothing
            cmd_args = [pvpython, "--force-offscreen-rendering", PARAVIEW_SCRIPT, run_dir]
            isdir(dsph_dir) && push!(cmd_args, dsph_dir)
            run(Cmd(cmd_args))
        end
    end
end

main()
