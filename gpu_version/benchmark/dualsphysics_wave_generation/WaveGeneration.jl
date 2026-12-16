using Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))

using SPHExampleGPU
using StaticArrays
using StructArrays
using HDF5
using CSV
using DataFrames
using Printf
using Statistics

const CASE_DIR = @__DIR__
const OUTPUT_DIR = joinpath(CASE_DIR, "output")
const DSPH_OUT_DIR = raw"C:\DualSPHysics_v6.0.0\DualSPHysics_v6.0\examples\benchmarks\03_WaveGeneration\WaveGen_dp06_out"

function solve_wavelength(g::Float64, depth::Float64, period::Float64)
    omega = 2pi / period
    target = omega^2 * depth / g
    q = max(target, sqrt(target))
    for _ in 1:30
        t = tanh(q)
        delta = (q * t - target) / (t + q * sech(q)^2)
        q -= delta
        abs(delta) <= 1e-13 && break
    end
    return 2pi * depth / q
end

function build_wave_generation_case(;
    depth::Float64 = 40.0,
    wave_period::Float64 = 7.60,
    wave_height::Float64 = 3.00,
    regular_waves::Int = 8,
    dp_target::Float64 = 0.60,
)
    g = 9.81
    rho0 = 1000.0
    gamma = 7.0
    dp = depth / floor(depth / dp_target + 0.5)
    dpm = dp / 2.0
    h = 1.3 * sqrt(2.0) * dp
    c0 = 20.0 * sqrt(g * depth)

    wavelength = solve_wavelength(g, depth, wave_period)
    domain_up = 0.1 * wavelength
    domain_beach = domain_up + 1.5 * wavelength
    piston_x = domain_beach - floor((domain_beach + 2.0 * wavelength) / dp + 0.5) * dp
    domain_down = piston_x - 4.0 * wave_height
    tank_top = 3.0 * wave_height

    n_layers = 6
    x_bot_min = piston_x - dpm - (floor((piston_x - domain_down) / dp + 0.5)) * dp
    x_bot_max = domain_beach + dpm + (n_layers - 1) * dp
    z_bot_min = -depth - dpm - (n_layers - 1) * dp
    z_bot_max = -depth - dpm

    xs_bot = collect(x_bot_min:dp:x_bot_max)
    zs_bot = collect(z_bot_max:-dp:z_bot_min)
    xs_right = collect((domain_beach + dpm):dp:(domain_beach + dpm + (n_layers - 1) * dp))
    zs_right = collect((-depth + dpm):dp:tank_top)

    xs_piston = collect((piston_x - dpm - 4 * dp):dp:(piston_x - dpm))
    zs_piston = collect((-depth + dpm):dp:tank_top)

    xs_fluid = collect((piston_x + dpm):dp:(domain_beach - dpm))
    zs_fluid = collect((-depth + dpm):dp:(-dpm))

    fluid_pos = SVector{2, Float64}[]
    for x in xs_fluid, z in zs_fluid
        push!(fluid_pos, SVector(x, z))
    end

    fixed_pos = SVector{2, Float64}[]
    fixed_ghosts = SVector{2, Float64}[]
    fixed_normals = SVector{2, Float64}[]

    for x in xs_bot, z in zs_bot
        push!(fixed_pos, SVector(x, z))
        if x <= domain_beach
            dz = -depth - z
            push!(fixed_normals, SVector(0.0, 1.0))
            push!(fixed_ghosts, SVector(x, z + 2.0 * dz))
        else
            dx = domain_beach - x
            dz = -depth - z
            nrm = hypot(dx, dz)
            push!(fixed_normals, SVector(dx / nrm, dz / nrm))
            push!(fixed_ghosts, SVector(x + 2.0 * dx, z + 2.0 * dz))
        end
    end

    for x in xs_right, z in zs_right
        push!(fixed_pos, SVector(x, z))
        dx = domain_beach - x
        push!(fixed_normals, SVector(-1.0, 0.0))
        push!(fixed_ghosts, SVector(x + 2.0 * dx, z))
    end

    piston_pos = SVector{2, Float64}[]
    piston_ghosts = SVector{2, Float64}[]
    piston_normals = SVector{2, Float64}[]
    for x in xs_piston, z in zs_piston
        push!(piston_pos, SVector(x, z))
        dx = piston_x - x
        push!(piston_normals, SVector(1.0, 0.0))
        push!(piston_ghosts, SVector(x + 2.0 * dx, z))
    end

    return (;
        fluid_pos, fixed_pos, fixed_ghosts, fixed_normals,
        piston_pos, piston_ghosts, piston_normals,
        dp, h, c0, rho0, gamma, g, depth, wave_period, wave_height,
        regular_waves, wavelength, domain_up, domain_beach, piston_x, tank_top,
    )
end

function extract_sph_elevation(vtkhdf_path::String, x_probe::Float64, half_width::Float64)
    times = Float64[]
    etas = Float64[]
    h5open(vtkhdf_path, "r") do f
        root = haskey(f["VTKHDF"], "Particles") ? f["VTKHDF"]["Particles"] : f["VTKHDF"]
        step_values = read(root["Steps"]["Values"])
        point_offsets = read(root["Steps"]["PointOffsets"])
        n_pts = read(root["NumberOfPoints"])
        all_pts = read(root["Points"])
        all_type = read(root["PointData"]["Type"])
        for s in eachindex(step_values)
            i0 = Int(point_offsets[s]) + 1
            i1 = i0 + Int(n_pts[s]) - 1
            zmax = -Inf
            for i in i0:i1
                all_type[i] == 1 || continue
                x = Float64(all_pts[1, i])
                abs(x - x_probe) <= half_width || continue
                z = Float64(all_pts[2, i])
                if z > zmax
                    zmax = z
                end
            end
            push!(times, Float64(step_values[s]))
            push!(etas, isfinite(zmax) ? zmax : 0.0)
        end
    end
    return DataFrame(time = times, elevation_m = etas)
end

function run_wave_generation()
    mkpath(OUTPUT_DIR)
    case = build_wave_generation_case()
    T_end = case.regular_waves * case.wave_period
    dt_out = case.wave_period / 40.0
    Dimensions = 2
    FloatType = Float32

    @printf("2D Wave Generation benchmark (DualSPHysics 03_WaveGeneration):\n")
    @printf("  dp = %.6f m, h = %.6f m, c0 = %.2f m/s\n", case.dp, case.h, case.c0)
    @printf("  wavelength = %.4f m, piston_x = %.3f m, beach_x = %.3f m\n", case.wavelength, case.piston_x, case.domain_beach)
    @printf("  particles: %d fluid + %d fixed + %d piston = %d total\n",
        length(case.fluid_pos), length(case.fixed_pos), length(case.piston_pos),
        length(case.fluid_pos) + length(case.fixed_pos) + length(case.piston_pos))
    @printf("  T_end = %.2f s (%d periods), dt_out = %.4f s\n", T_end, case.regular_waves, dt_out)

    traj = piston_wave_trajectory(;
        height = case.wave_height,
        period = case.wave_period,
        depth = case.depth,
        duration = T_end + 10.0 * case.wave_period,
        gravity = case.g,
        start = 0.0,
        ramp = 2.0 * case.wave_period,
        order = 2,
        direction = (1.0, 0.0),
    )
    motion = PrescribedMotion(10; group_marker = 10, translation = traj)

    damping = DampingZone(
        SVector(case.domain_up, 0.0),
        SVector(case.domain_beach, 0.0);
        overlimit = 0.0,
        rate = 3.0,
    )

    SimConstants = SimulationConstants{FloatType}(
        Dimensions;
        dx = case.dp,
        ρ₀ = case.rho0,
        c₀ = case.c0,
        γ = case.gamma,
        g = case.g,
        CFL = 0.2,
        δᵩ = 0.1,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(WendlandC2(); h = FloatType(case.h))

    FixedBoundary = SPHGeometry{Dimensions, FloatType}(
        Particles = particle_struct_array(
            case.fixed_pos,
            SimConstants.ρ₀;
            GhostPoints = case.fixed_ghosts,
            GhostNormals = case.fixed_normals,
        ),
        GroupMarker = 1,
        Type = Fixed,
        Motion = nothing,
    )

    PistonBoundary = SPHGeometry{Dimensions, FloatType}(
        Particles = particle_struct_array(
            case.piston_pos,
            SimConstants.ρ₀;
            GhostPoints = case.piston_ghosts,
            GhostNormals = case.piston_normals,
        ),
        GroupMarker = 10,
        Type = Moving,
        Motion = nothing,
    )

    water_level = maximum(last, case.fluid_pos)
    fluid_density = hydrostatic_density(case.fluid_pos, SimConstants; water_level)

    Water = SPHGeometry{Dimensions, FloatType}(
        Particles = StructArray((
            Position = [SVector{2, FloatType}(p) for p in case.fluid_pos],
            Density = fluid_density,
        )),
        GroupMarker = 2,
        Type = Fluid,
        Motion = nothing,
    )

    SimulationGeometry = [FixedBoundary, PistonBoundary, Water]
    output_times = collect(dt_out:dt_out:T_end)

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        ConsistentShifting,
        NoKernelOutput,
        UpdatedMDBCNoPenetration,
        StoreLog,
    }(
        SimulationName = "WaveGeneration2D",
        SaveLocation = OUTPUT_DIR,
        SimulationTime = T_end,
        OutputTimes = output_times,
        VisualizeInParaview = false,
        ExportSingleVTKHDF = true,
        ExportGridCells = false,
        OpenLogFile = false,
    )

    SimViscosity = Laminar(1e-6)
    SimDensityDiffusion = FourtakasDensityDiffusion(; full = true)
    SimTimeStepping = SymplecticTimeStepping()
    SimMetaData.TimeSteppingMode = SimTimeStepping

    CleanUpSimulationFolder(SimMetaData.SaveLocation)
    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)

    t0 = time()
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
        SimMotion = MotionSystem((motion,)),
        SimDamping = damping,
    )
    elapsed = time() - t0
    @printf("SPHExampleGPU WaveGeneration2D finished in %.2f s\n", elapsed)

    vtkhdf = joinpath(OUTPUT_DIR, "WaveGeneration2D.vtkhdf")
    df = extract_sph_elevation(vtkhdf, 0.0, 1.5 * case.dp)
    CSV.write(joinpath(OUTPUT_DIR, "sph_elevation_x0.csv"), df)
    @printf("Saved free-surface elevation at x=0 to %s (%d frames, max=%.3f m, min=%.3f m)\n",
        joinpath(OUTPUT_DIR, "sph_elevation_x0.csv"), nrow(df), maximum(df.elevation_m), minimum(df.elevation_m))
    return elapsed
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_wave_generation()
end
