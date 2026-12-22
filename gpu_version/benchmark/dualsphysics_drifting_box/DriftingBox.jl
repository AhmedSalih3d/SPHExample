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
const DSPH_OUT_DIR = raw"C:\DualSPHysics_v6.0.0\DualSPHysics_v6.0\examples\benchmarks\05_DriftingBox\DriftingBox_dp01_out"

function extract_box_motion(vtkhdf_path::String)
    times = Float64[]
    cx = Float64[]
    cz = Float64[]
    h5open(vtkhdf_path, "r") do f
        root = haskey(f["VTKHDF"], "Particles") ? f["VTKHDF"]["Particles"] : f["VTKHDF"]
        step_values = read(root["Steps"]["Values"])
        point_offsets = read(root["Steps"]["PointOffsets"])
        n_pts = read(root["NumberOfPoints"])
        all_pts = read(root["Points"])
        all_gm = read(root["PointData"]["GroupMarker"])
        for s in eachindex(step_values)
            i0 = Int(point_offsets[s]) + 1
            i1 = i0 + Int(n_pts[s]) - 1
            sx = 0.0; sz = 0.0; cnt = 0
            for i in i0:i1
                all_gm[i] == 3 || continue
                sx += Float64(all_pts[1, i])
                sz += Float64(all_pts[2, i])
                cnt += 1
            end
            push!(times, Float64(step_values[s]))
            push!(cx, cnt > 0 ? sx / cnt : 2.0)
            push!(cz, cnt > 0 ? sz / cnt : 0.0)
        end
    end
    return DataFrame(time = times, center_x = cx, center_z = cz)
end

function run_drifting_box()
    mkpath(OUTPUT_DIR)
    Dimensions = 2
    FloatType = Float32

    dp = 0.01
    depth = 0.40
    wave_height = 0.10
    wave_period = 1.20
    T_end = 10.0 * wave_period
    dt_out = wave_period / 20.0
    h = 1.3 * sqrt(2.0) * dp
    g = 9.81
    rho0 = 1000.0
    c0 = 20.0 * sqrt(g * depth)

    tank_len = 10.0
    tank_top = depth
    piston_x = 0.20
    box_cx, box_cz = 2.0, 0.0
    box_w, box_h = 0.30, 0.20

    # Tank: bottom at z = -depth, right wall at x = tank_len (5 layers)
    tank = polyline([(0.0, -depth), (tank_len, -depth), (tank_len, tank_top)]; thickness = 4dp, side = :right)
    piston = rectangle((piston_x - 5dp, -depth + dp), 5dp, 2depth - dp)
    box = rectangle((box_cx - box_w / 2, box_cz - box_h / 2), box_w, box_h)
    water = rectangle((piston_x, -depth), tank_len - piston_x, depth)

    regions = [
        ParticleRegion("Tank", tank, Fixed; sampling = :conforming),
        ParticleRegion("Piston", piston, Moving),
        ParticleRegion("Box", box, Floating),
        ParticleRegion("Water", water, Fluid),
    ]
    TankParticles, PistonParticles, BoxParticles, WaterParticles = sample_particles(regions, dp)

    @printf("2D Drifting Box benchmark (DualSPHysics 05_DriftingBox, dp=%.3f m):\n", dp)
    @printf("  h = %.5f m, c0 = %.2f m/s, T_end = %.2f s\n", h, c0, T_end)
    @printf("  particles: %d fluid + %d fixed + %d piston + %d floating = %d total\n",
        length(WaterParticles.positions), length(TankParticles.positions),
        length(PistonParticles.positions), length(BoxParticles.positions),
        length(WaterParticles.positions) + length(TankParticles.positions) +
        length(PistonParticles.positions) + length(BoxParticles.positions))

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

    water_level = maximum(last, WaterParticles.positions)
    density(particles) = hydrostatic_density(particles.positions, SimConstants; water_level)

    Tank = SPHGeometry{Dimensions, FloatType}(TankParticles.positions;
        Density = density(TankParticles),
        GroupMarker = 1,
        Type = Fixed,
    )
    Piston = SPHGeometry{Dimensions, FloatType}(PistonParticles.positions;
        Density = density(PistonParticles),
        GroupMarker = 2,
        Type = Moving,
    )
    Box = SPHGeometry{Dimensions, FloatType}(BoxParticles.positions;
        Density = density(BoxParticles),
        GroupMarker = 3,
        Type = Floating,
        Floating = FloatingDetails{FloatType}(RelativeWeight = 0.50),
    )
    Water = SPHGeometry{Dimensions, FloatType}(WaterParticles.positions;
        Density = density(WaterParticles),
        GroupMarker = 4,
        Type = Fluid,
    )

    solver_preset = lowercase(strip(get(ENV, "SPH_SOLVER_PRESET", "")))
    use_isph = solver_preset == "isph"
    use_salih_cp = solver_preset == "wcsph_salih"
    out_dir = let raw = strip(get(ENV, "SPH_OUTPUT_DIR", ""))
        isempty(raw) ? OUTPUT_DIR : abspath(raw)
    end
    t_end = let raw = strip(get(ENV, "SPH_DURATION", ""))
        isempty(raw) ? T_end : parse(Float64, raw)
    end
    SimulationGeometry = [Tank, Piston, Box, Water]
    output_times = collect(dt_out:dt_out:t_end)
    isempty(output_times) && push!(output_times, t_end)

    traj = piston_wave_trajectory(;
        height = wave_height,
        period = wave_period,
        depth = depth,
        duration = t_end + 10.0 * wave_period,
        gravity = g,
        start = 0.0,
        ramp = 0.0,
        order = 2,
        direction = (1.0, 0.0),
    )
    motion = PrescribedMotion(2; group_marker = 2, translation = traj)
    damping = DampingZone(SVector(4.0, 0.0), SVector(10.0, 0.0); overlimit = 0.0, rate = 10.0)
    BMode = use_salih_cp ? SalihBC : NoMDBC

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        BMode,
        StoreLog,
    }(
        SimulationName = "DriftingBox2D",
        SaveLocation = out_dir,
        SimulationTime = t_end,
        OutputTimes = output_times,
        VisualizeInParaview = false,
        ExportSingleVTKHDF = true,
        ExportGridCells = false,
        OpenLogFile = false,
        GPUCacheInteractionFields = use_salih_cp,
        GPUBoundaryForces = !use_salih_cp,
        GPUFuseCorrector = use_salih_cp,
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
        SimConservativePressure = SimConservativePressure,
        SimMotion = MotionSystem((motion,)),
        SimDamping = damping,
    )
    elapsed = time() - t0
    @printf("SPHExampleGPU DriftingBox2D finished in %.2f s\n", elapsed)

    vtkhdf = joinpath(out_dir, "DriftingBox2D.vtkhdf")
    df = extract_box_motion(vtkhdf)
    CSV.write(joinpath(out_dir, "sph_box_motion.csv"), df)
    @printf("Box final center: (%.3f, %.3f) m (surge = %+.3f m)\n",
        df.center_x[end], df.center_z[end], df.center_x[end] - df.center_x[1])
    return elapsed
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_drifting_box()
end
