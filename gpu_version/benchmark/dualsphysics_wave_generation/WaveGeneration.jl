using Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))

using SPHExampleGPU
using StaticArrays
using StructArrays
using HDF5
using CSV
using DataFrames
using Printf
include("DualReference.jl")
include("GaugeTarget.jl")

const CASE_DIR = @__DIR__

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
    regular_waves::Int = QUICK ? 8 : 25,
    dp_target::Float64 = QUICK ? 0.60 : 0.30,
)
    g = 9.81
    rho0 = 1000.0
    gamma = 7.0
    dp = depth / floor(depth / dp_target + 0.5)
    dpm = dp / 2.0
    h = 1.3 * sqrt(2.0) * dp
    c0 = 20.0 * sqrt(g * (depth - dp))  # GenCase uses the vertical span of fluid centres

    wavelength = solve_wavelength(g, depth, wave_period)
    domain_up = 0.1 * wavelength
    domain_beach = domain_up + 1.5 * wavelength
    piston_x = domain_beach - floor((domain_beach + 2.0 * wavelength) / dp + 0.5) * dp
    domain_down = piston_x - 4.0 * wave_height
    tank_top = -depth - dpm + round((depth + dpm + 3wave_height) / dp) * dp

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

    for x in xs_bot, z in zs_bot
        push!(fixed_pos, SVector(x, z))
        if x <= domain_beach
            dz = -depth - z
            push!(fixed_ghosts, SVector(x, z + 2.0 * dz))
        else
            dx = domain_beach - x
            dz = -depth - z
            push!(fixed_ghosts, SVector(x + 2.0 * dx, z + 2.0 * dz))
        end
    end

    for x in xs_right, z in zs_right
        push!(fixed_pos, SVector(x, z))
        dx = domain_beach - x
        push!(fixed_ghosts, SVector(x + 2.0 * dx, z))
    end

    piston_pos = SVector{2, Float64}[]
    piston_ghosts = SVector{2, Float64}[]
    for x in xs_piston, z in zs_piston
        push!(piston_pos, SVector(x, z))
        dx = piston_x - x
        push!(piston_ghosts, SVector(x + 2.0 * dx, z))
    end

    return (;
        fluid_pos, fixed_pos, fixed_ghosts,
        piston_pos, piston_ghosts,
        dp, h, c0, rho0, gamma, g, depth, wave_period, wave_height,
        regular_waves, wavelength, domain_up, domain_beach, piston_x, tank_top,
    )
end

include("GaugeSampling.jl")

# Follow MeasureTool's vertical line and 0.4 Wendland kernel-sum threshold.
function extract_sph_elevation(path, case)
    h = case.h
    mass = case.rho0 * case.dp^2
    levels = -6.0:0.01:5.99
    weights = zeros(length(levels))
    h5open(path, "r") do f
        root = f["VTKHDF/Particles"]
        times = vec(read(root["Steps/Values"]))
        offsets = vec(read(root["Steps/PointOffsets"]))
        counts = vec(read(root["NumberOfPoints"]))
        point_data = root["Points"]
        type_data = root["PointData/Type"]
        density_data = root["PointData/Density"]
        elevation = map(eachindex(times)) do step
            indices = (offsets[step] + 1):(offsets[step] + counts[step])
            gauge_height!(weights, levels, point_data[:, indices], type_data[indices],
                          density_data[indices], h, mass, 0.0, step)
        end
        return DataFrame(time = times, elevation_m = elevation .- first(elevation))
    end
end

function analytical_piston(case, T_end; ramp_periods = 2, dt_sample = 0.05)
    k = 2pi / case.wavelength
    kh = k * case.depth
    omega = 2pi / case.wave_period
    bisel = (4 * sinh(kh)) / (sinh(2kh) + 2kh) * sinh(kh)
    amp = 0.5 * case.wave_height / bisel
    cte2 = (case.wave_height^2) / (32 * case.depth) * (3 * cosh(kh) / sinh(kh)^3 - 2 / bisel)
    tramp = ramp_periods * case.wave_period
    times = collect(0.0:dt_sample:(T_end + dt_sample))
    positions = Vector{SVector{2, Float64}}(undef, length(times))
    velocities = Vector{SVector{2, Float64}}(undef, length(times))
    for (i, t) in enumerate(times)
        s = amp * sin(omega * t) + cte2 * sin(2 * omega * t)
        ds = amp * omega * cos(omega * t) + 2 * cte2 * omega * cos(2 * omega * t)
        if t < tramp
            u = t / tramp
            r = (3 * u^2 - 8 * u + 6) * u^2
            dr = (12 * u^3 - 24 * u^2 + 12 * u) / tramp
        else
            r, dr = 1.0, 0.0
        end
        positions[i] = SVector(s * r, 0.0)
        velocities[i] = SVector(ds * r + s * dr, 0.0)
    end
    return SampledTrajectory(times, positions; velocities = velocities)
end

function reference_piston()
    rows = readlines(joinpath(DSPH_OUT_DIR, "WavePaddle_mkb0010.csv"))
    header = findfirst(line -> startswith(line, "Time [s];"), rows)
    samples = [split(line, ';') for line in rows[header+1:end] if !isempty(strip(line))]
    times = [parse(Float64, row[1]) for row in samples]
    positions = [SVector(parse(Float64, row[2]), 0.0) for row in samples]
    n = length(times)
    velocities = Vector{SVector{2, Float64}}(undef, n)
    velocities[1] = zero(first(positions))
    velocities[n] = zero(last(positions))
    if n >= 3
        velocities[2] = (positions[3] - positions[1]) / (times[3] - times[1])
        velocities[n-1] = (positions[n] - positions[n-2]) / (times[n] - times[n-2])
    end
    for i in 3:n-2
        dt = (times[i+1] - times[i-1]) / 2
        velocities[i] = (-positions[i+2] + 8 * positions[i+1] - 8 * positions[i-1] + positions[i-2]) / (12 * dt)
    end
    return SampledTrajectory(times, positions; velocities = velocities)
end

function wave_shifting_mode()
    if SYMMETRIC_PRESSURE
        return ConsistentShifting
    end
    strength = parse(Float64, get(ENV, "SPH_WAVE_SHIFT_STRENGTH", "0.75"))
    isfinite(strength) || throw(ArgumentError("SPH_WAVE_SHIFT_STRENGTH must be finite"))
    return typeof(ConsistentShifting(0.5; strength, repulsion = 0.0, free_surface = true,
                                     corrected_pressure = CORRECTED_PRESSURE, ale = :ricci))
end

function run_wave_generation(; visualize = true, reuse_reference = false, theory_only = THEORY_ONLY, open_live_viewer = "--live" in ARGS)
    theory_only || reuse_reference || run_dual_reference()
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

    if theory_only
        traj = analytical_piston(case, T_end)
    else
        verify_reference(case, T_end, dt_out)
        traj = reference_piston()
    end
    if TRIM_PISTON
        traj = trim_piston(traj, case; fundamental = TRIM_BOTH ? 0.015 : 0.0,
                           second_sine = 0.017, second_cosine = 0.007)
    end
    if TARGET_STOKES_GAUGE
        traj = target_stokes_gauge(traj, case)
    end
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

    solver_preset = lowercase(strip(get(ENV, "SPH_SOLVER_PRESET", "")))
    use_isph = solver_preset == "isph"
    use_salih_cp = solver_preset == "wcsph_salih"
    out_dir = let raw = strip(get(ENV, "SPH_OUTPUT_DIR", ""))
        isempty(raw) ? OUTPUT_DIR : abspath(raw)
    end
    t_end = let raw = strip(get(ENV, "SPH_DURATION", ""))
        isempty(raw) ? T_end : parse(Float64, raw)
    end
    BMode = use_salih_cp ? SalihBC :
        (use_isph ? SimpleMDBC : ((CORRECTED_PRESSURE || CONSERVATIVE_PRESSURE) ? FreeSlipMDBCNoPenetration : FreeSlipMDBC))
    SMode = (use_isph || use_salih_cp) ? NoShifting : wave_shifting_mode()

    FixedBoundary = if BMode === SalihBC
        SPHGeometry{Dimensions, FloatType}(
            Particles = particle_struct_array(case.fixed_pos, SimConstants.ρ₀),
            GroupMarker = 1,
            Type = Fixed,
            Motion = nothing,
        )
    else
        SPHGeometry{Dimensions, FloatType}(
            Particles = particle_struct_array(
                case.fixed_pos,
                SimConstants.ρ₀;
                GhostPoints = case.fixed_ghosts,
                GhostNormals = case.fixed_ghosts .- case.fixed_pos,
            ),
            GroupMarker = 1,
            Type = Fixed,
            Motion = nothing,
        )
    end

    PistonBoundary = if BMode === SalihBC
        SPHGeometry{Dimensions, FloatType}(
            Particles = particle_struct_array(case.piston_pos, SimConstants.ρ₀),
            GroupMarker = 10,
            Type = Moving,
            Motion = nothing,
        )
    else
        SPHGeometry{Dimensions, FloatType}(
            Particles = particle_struct_array(
                case.piston_pos,
                SimConstants.ρ₀;
                GhostPoints = case.piston_ghosts,
                # The moving-wall kernel reconstructs the ghost from this offset.
                GhostNormals = case.piston_ghosts .- case.piston_pos,
            ),
            GroupMarker = 10,
            Type = Moving,
            Motion = nothing,
        )
    end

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
    output_times = collect(dt_out:dt_out:t_end)
    isempty(output_times) && push!(output_times, t_end)

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        SMode,
        NoKernelOutput,
        BMode,
        StoreLog,
    }(
        SimulationName = "WaveGeneration2D",
        SaveLocation = out_dir,
        SimulationTime = t_end,
        OutputTimes = output_times,
        VisualizeInParaview = false,
        ExportSingleVTKHDF = true,
        ExportGridCells = false,
        OpenLogFile = false,
        GPUCacheInteractionFields = use_salih_cp || (!use_isph && CONSERVATIVE_PRESSURE),
        GPUBoundaryForces = !(use_salih_cp || (!use_isph && CONSERVATIVE_PRESSURE)),
        GPUFuseCorrector = use_salih_cp || (!use_isph && CONSERVATIVE_PRESSURE),
        GPUTensileInstabilityControl = false,
        GPURebuildSkin = use_isph ? 0.04 : 0.0,
    )

    SimViscosity = Laminar(1e-6)
    SimDensityDiffusion = use_isph ? ZeroDensityDiffusion() : FourtakasDensityDiffusion(; full = true)
    SimTimeStepping = use_isph ?
        ISPHTimeStepping(
            rtol = 1.5e-3, maxiter = 120,
            free_surface = true, free_surface_detection = :geometric,
            density_invariant = true,
            boundary_pressure_bc = :adami,
            preconditioner = :jacobi,
            shifting_strength = 0.2, max_shift_fraction = 0.05,
        ) :
        SymplecticTimeStepping()
    SimMetaData.TimeSteppingMode = SimTimeStepping
    cp_cfg = if use_isph
        nothing
    elseif use_salih_cp
        ConservativePressure(;
            iterations = 2, solve_every = 2, free_surface_threshold = 0.85, max_correction_ratio = 0.5,
            apply_to_density = false, bulk_viscosity = 0.15,
            regularization = 0.005, regularization_radius = 0.85, regularization_damping = 0.25,
            conservative_viscosity = 0.0, salih_consistent_operators = true,
            velocity_filter = 0.05, edge_weight = :linear2,
        )
    elseif CONSERVATIVE_PRESSURE
        ConservativePressure(;
            iterations = parse(Int, get(ENV, "SPH_CP_ITERS", "4")),
            omega = 2 / 3,
            free_surface_threshold = 0.85,
            max_correction_ratio = 0.5,
            apply_to_density = get(ENV, "SPH_CP_DENSITY", "1") != "0",
            bulk_viscosity = parse(Float64, get(ENV, "SPH_CP_BULK", "0.0")),
        )
    else
        nothing
    end

    mkpath(SimMetaData.SaveLocation)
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
        SimDivergenceCleaning = (!use_isph && !use_salih_cp && (CORRECTED_PRESSURE || CONSERVATIVE_PRESSURE) && get(ENV, "SPH_DIVCLEAN", "1") != "0") ? DivergenceCleaning(; kappa = 20.0, courant = 0.2, gradient = :symmetric) : nothing,
        SimConservativePressure = cp_cfg,
        SimLiveViewer = open_live_viewer ? LiveViewer(; title = SimMetaData.SimulationName * (cp_cfg !== nothing ? " (ConservativePressure)" : ""), open_browser = true) : nothing,
    )
    elapsed = time() - t0
    @printf("SPHExampleGPU WaveGeneration2D finished in %.2f s\n", elapsed)

    vtkhdf = joinpath(out_dir, "WaveGeneration2D.vtkhdf")
    df = extract_sph_elevation(vtkhdf, case)
    CSV.write(joinpath(out_dir, "sph_elevation_x0.csv"), df)
    @printf("Saved free-surface elevation at x=0 to %s (%d frames, max=%.3f m, min=%.3f m)\n",
        joinpath(out_dir, "sph_elevation_x0.csv"), nrow(df), maximum(df.elevation_m), minimum(df.elevation_m))
    if visualize
        script = joinpath(CASE_DIR, "paraview_wave_generation.py")
        options = QUICK ? ["--quick"] : String[]
        SYMMETRIC_PRESSURE && push!(options, "--symmetric-pressure")
        CONSERVATIVE_PRESSURE && push!(options, "--conservative-pressure")
        theory_only && push!(options, "--theory-only")
        TARGET_STOKES_GAUGE && push!(options, "--target-stokes-gauge")
        TRIM_PISTON && push!(options, TRIM_BOTH ? "--trim-both" : "--trim-harmonic")
        run(`pvpython --disable-registry $script $options`)
        state = joinpath(OUTPUT_DIR, "WaveGenerationComparison.pvsm")
        run(`paraview --state=$state`; wait = false)
    end
    return elapsed
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_wave_generation(; visualize = !("--no-view" in ARGS), reuse_reference = "--reuse-reference" in ARGS, theory_only = THEORY_ONLY)
end
