# SPHERIC Test 12: 2D nonlinear wave packet interaction with a floating rectangular box
# (Hadzic et al., Appl. Math. Modelling 29, 2005; Bouscasse et al., JFS 42, 2013).
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/spheric_test_12/FloatingBodyWaves.jl"
using SPHExampleGPU

let
    SVector = SPHExampleGPU.SVector
    StructArray = SPHExampleGPU.StructArray
    AutoOpenParaview = SPHExampleGPU.AutoOpenParaview
    h5open = SPHExampleGPU.ProduceHDFVTK.HDF5.h5open
    CSV = SPHExampleGPU.SimulationGeometry.CSV

    Dimensions = 2
    FloatType = Float32

    dx = 0.004                 # Particle spacing [m] (4 mm default; 2 mm for fine resolution)
    solver_preset = lowercase(strip(get(ENV, "SPH_SOLVER_PRESET", "")))
    use_isph = solver_preset == "isph"
    use_salih_cp = solver_preset == "wcsph_salih"
    boundary_mode = use_salih_cp ? SalihBC : NoMDBC # NoMDBC (fast DBC default), UpdatedMDBC, or SalihBC
    duration = let raw = strip(get(ENV, "SPH_DURATION", ""))
        isempty(raw) ? 10.0 : parse(Float64, raw)
    end
    open_paraview = lowercase(strip(get(ENV, "SPH_OPEN_PARAVIEW", "true"))) in ("1", "true", "yes") # Open animated floating box + Hadzic (2005) comparison charts in ParaView
    open_log_file = lowercase(strip(get(ENV, "SPH_OPEN_LOG", string(open_paraview)))) in ("1", "true", "yes")
    open_live_viewer = get(ENV, "SPH_LIVE_VIEWER", "false") == "true"

    # Flume & floating box geometry (Hadzic et al., 2005; SPHERIC Test 12).
    # Official 3D aluminum box: 0.10 m long x 0.05 m high x 0.29 m wide,
    # mass = 0.986 kg, moment of inertia = 14 kg*cm^2 (0.0014 kg*m^2).
    water_depth = 0.40
    flap_height = 0.60
    bed_start = -0.50
    beach_toe = (4.0, 0.0)
    beach_end = (10.0, 0.60)
    box_width = 0.10
    box_height = 0.05
    box_span = 0.29
    box_relative_density = 0.68
    exact_line_mass = 0.986 / box_span          # 3.400 kg/m
    exact_line_inertia = 0.0014 / box_span      # 0.0048276 kg*m^2/m (+36% over a homogeneous solid block)
    # Exact hydrostatic equilibrium draft d_eq = 0.68 * 0.05 = 0.034 m -> y_bottom = 0.366 m.
    box_y0 = water_depth - box_relative_density * box_height
    box_corner = (2.06, box_y0)                 # Box center at x = 2.11 m
    box_center = SVector(box_corner[1] + 0.5 * box_width, box_corner[2] + 0.5 * box_height)

    shoreline = beach_toe[1] + water_depth * (beach_end[1] - beach_toe[1]) / beach_end[2]

    if boundary_mode === NoMDBC || boundary_mode === SalihBC
        tank = polyline([(bed_start, 0.0), beach_toe, beach_end]; thickness = 3 * dx, side = :right)
        flap = rectangle((-3 * dx, dx), 3 * dx, flap_height - dx)
        box = rectangle(box_corner, box_width, box_height)
        water = polygon([(0.0, 0.0), beach_toe, (shoreline, water_depth), (0.0, water_depth)])

        regions = [
            ParticleRegion("Tank", tank, Fixed; sampling = :conforming),
            ParticleRegion("Flap", flap, Moving),
            ParticleRegion("Box", box, Floating),
            ParticleRegion("Water", water, Fluid),
        ]
        TankPts, FlapPts, BoxPts, WaterPts = sample_particles(regions, dx)
        tank_pts, flap_pts, box_pts, water_pts = TankPts.positions, FlapPts.positions, BoxPts.positions, WaterPts.positions
        water_bottom, water_level = extrema(last, water_pts)
    else
        layers = 4
        tank_pts = SVector{2, Float64}[]; tank_ghosts = SVector{2, Float64}[]
        for j in -layers:-1, i in floor(Int, bed_start / dx):floor(Int, beach_toe[1] / dx)-1
            x = (i + 0.5) * dx; y = (j + 0.5) * dx
            push!(tank_pts, SVector(x, y)); push!(tank_ghosts, SVector(x, -y))
        end
        slope = beach_end[2] / (beach_end[1] - beach_toe[1])
        n_b = SVector(-slope, 1.0) / hypot(slope, 1.0)
        t_b = SVector(1.0, slope) / hypot(slope, 1.0)
        beach_len = hypot(beach_end[1] - beach_toe[1], beach_end[2])
        for j in 0:layers-1, i in 0:ceil(Int, beach_len / dx)
            s_along = (i + 0.5) * dx; d_in = (j + 0.5) * dx
            p = SVector(beach_toe[1], beach_toe[2]) + s_along * t_b - d_in * n_b
            push!(tank_pts, p); push!(tank_ghosts, p + 2 * d_in * n_b)
        end
        # Extend flap one layer below y = 0 so the rotating hinge arc stays sealed under UpdatedMDBC.
        flap_pts = SVector{2, Float64}[]; flap_ghosts = SVector{2, Float64}[]
        for j in -1:round(Int, flap_height / dx)-1, i in -layers:-1
            x = (i + 0.5) * dx; y = (j + 0.5) * dx
            push!(flap_pts, SVector(x, y)); push!(flap_ghosts, SVector(-x, y))
        end
        nx_b = round(Int, box_width / dx); ny_b = round(Int, box_height / dx)
        box_pts = SVector{2, Float64}[]; box_ghosts = SVector{2, Float64}[]
        for j in 0:ny_b-1, i in 0:nx_b-1
            x = box_corner[1] + (i + 0.5) * (box_width / nx_b)
            y = box_corner[2] + (j + 0.5) * (box_height / ny_b)
            p = SVector(x, y)
            rel = p - box_center
            gap = SVector(0.5 * box_width, 0.5 * box_height) - abs.(rel)
            off = SVector(ntuple(d -> isapprox(gap[d], minimum(gap); atol = 1e-12) ?
                2 * (rel[d] >= 0 ? 1 : -1) * gap[d] : 0.0, 2))
            push!(box_pts, p); push!(box_ghosts, p + off)
        end
        water_pts = SVector{2, Float64}[]
        for j in 0:round(Int, water_depth / dx)-1, i in 0:ceil(Int, shoreline / dx)
            x = (i + 0.5) * dx; y = (j + 0.5) * dx
            y_bed = x <= beach_toe[1] ? 0.0 : slope * (x - beach_toe[1])
            y > y_bed || continue
            (box_corner[1] - 0.1 * dx <= x <= box_corner[1] + box_width + 0.1 * dx &&
             box_corner[2] - 0.1 * dx <= y <= box_corner[2] + box_height + 0.1 * dx) && continue
            push!(water_pts, SVector(x, y))
        end
        water_bottom, water_level = 0.0, water_depth
    end

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        ρ₀ = 1000.0,
        g = 9.81,
        c₀ = 15.0 * sqrt(9.81 * (water_level - water_bottom)),
        δᵩ = 0.1,
        CFL = 0.2,
    )
    hydro(pts) = hydrostatic_density(pts, SimConstants; water_level = water_level)

    box_floating = FloatingDetails{FloatType}(
        RelativeWeight = exact_line_mass / (Float64(SimConstants.m₀) * length(box_pts)),
        Center = (box_center[1], box_center[2]),
        Inertia = exact_line_inertia,
    )

    if boundary_mode !== NoMDBC && boundary_mode !== SalihBC
        Tank = SPHGeometry{Dimensions, FloatType}(
            Particles = StructArray((; Position = tank_pts, Density = FloatType.(hydro(tank_pts)),
                GhostPoints = tank_ghosts, GhostNormals = SVector{2, FloatType}.(tank_ghosts .- tank_pts))),
            GroupMarker = 1, Type = Fixed,
        )
        Flap = SPHGeometry{Dimensions, FloatType}(
            Particles = StructArray((; Position = flap_pts, Density = FloatType.(hydro(flap_pts)),
                GhostPoints = flap_ghosts, GhostNormals = SVector{2, FloatType}.(flap_ghosts .- flap_pts))),
            GroupMarker = 2, Type = Moving,
        )
        Box = SPHGeometry{Dimensions, FloatType}(
            Particles = StructArray((; Position = box_pts, Density = FloatType.(hydro(box_pts)),
                GhostPoints = box_ghosts, GhostNormals = SVector{2, FloatType}.(box_ghosts .- box_pts))),
            GroupMarker = 3, Type = Floating, Floating = box_floating,
        )
    else
        Tank = SPHGeometry{Dimensions, FloatType}(tank_pts; Density = hydro(tank_pts), GroupMarker = 1, Type = Fixed)
        Flap = SPHGeometry{Dimensions, FloatType}(flap_pts; Density = hydro(flap_pts), GroupMarker = 2, Type = Moving)
        Box = SPHGeometry{Dimensions, FloatType}(box_pts; Density = hydro(box_pts), GroupMarker = 3, Type = Floating, Floating = box_floating)
    end
    Water = SPHGeometry{Dimensions, FloatType}(water_pts; Density = hydro(water_pts), GroupMarker = 4, Type = Fluid)
    SimulationGeometry = [Tank, Flap, Box, Water]

    # Load measured flap wavemaker rotation history (Flap.dat) relative to initial angle.
    flap_times, flap_deg = Float64[], Float64[]
    for line in eachline(joinpath(@__DIR__, "reference", "Flap.dat"))
        s = strip(line)
        (isempty(s) || !occursin(r"^[+-]?[0-9.]", s)) && continue
        cols = parse.(Float64, split(s))
        push!(flap_times, cols[1])
        push!(flap_deg, cols[2])
    end
    flap_rad = deg2rad.(flap_deg .- flap_deg[1])
    FlapMotion = PrescribedMotion(Flap.GroupMarker;
        rotation = SampledTrajectory(flap_times, flap_rad),
        center = (0.0, 0.0),
        axis = (0.0, 0.0, 1.0),
    )

    WaveGauges = MeasurementConfig(
        water_column_probes = [
            WaterColumnProbe("Probe_N1", (1.16, 0.0); radius = dx),
            WaterColumnProbe("Probe_N2", (2.66, 0.0); radius = dx),
        ],
    )

    save_location = let custom = strip(get(ENV, "SPH_OUTPUT_DIR", ""))
        isempty(custom) ? joinpath(@__DIR__, "runs", "hadzic2005_$(nameof(boundary_mode))_dx$(dx)") : abspath(custom)
    end

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        boundary_mode,
        StoreLog,
    }(
        SimulationName = "FloatingBodyWaves",
        SaveLocation = save_location,
        SimulationTime = duration,
        OutputTimes = min(0.02, duration),
        OutputVariables = ["Velocity", "Pressure", "Density", "Type"],
        GPUDoublePosition = !use_salih_cp,
        GPUCacheInteractionFields = use_salih_cp,
        GPUBoundaryForces = !use_salih_cp,
        GPUFuseCorrector = use_salih_cp,
        GPUTensileInstabilityControl = false,
        GPURebuildSkin = use_isph ? 0.04 : 0.0,
        ExportSingleVTKHDF = true,
        VisualizeInParaview = false,
        OpenLogFile = open_log_file,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(WendlandC2(); h = FloatType(1.2 * sqrt(2) * dx))
    SimViscosity = ArtificialViscosity(α = 0.01)
    dd_zero = lowercase(strip(get(ENV, "SPH_DENSITY_DIFFUSION", ""))) in ("zero", "none", "off", "0")
    SimDensityDiffusion = (use_isph || dd_zero) ? ZeroDensityDiffusion() : LinearDensityDiffusion()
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
        shifting_pressure_coeff = 0.0005, shifting_flow_coeff = 8.0, shifting_mode = :conservative_ale,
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
            SimMotion = FlapMotion,
            SimMeasurements = WaveGauges,
            SimLiveViewer = SimLiveViewer,
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
        if SimLiveViewer !== nothing && !isinteractive() && !(stdin isa Base.TTY)
            close(SimLiveViewer)
        end
    end

    # Extract wave elevations and rigid-body heave/sway/roll histories and compare with Hadzic et al. (2005).
    AutoOpenParaview(SimMetaData, SimConstants, SimMetaData.OutputVariables;
        color_variable = "Velocity", velocity_range = (0.0, 0.6),
        run_annotation = "SPHERIC Test 12 | Floating Box in Wave Packet | dx = $(1000 * dx) mm")

    wg_times, wg_heights = h5open(joinpath(SimMetaData.SaveLocation, "FloatingBodyWaves.vtkhdf"), "r") do file
        grp = file["VTKHDF/WaterColumnProbes"]
        Float64.(read(grp["Steps/Values"])), reshape(Float64.(read(grp["PointData/WaterColumnHeight"])), 2, :)
    end
    eta1_sim = wg_heights[1, :] .- wg_heights[1, 1]
    eta2_sim = wg_heights[2, :] .- wg_heights[2, 1]
    CSV.write(joinpath(SimMetaData.SaveLocation, "probe_n1_sim.csv"), (; time_s = wg_times, value = eta1_sim))
    CSV.write(joinpath(SimMetaData.SaveLocation, "probe_n2_sim.csv"), (; time_s = wg_times, value = eta2_sim))

    body_rec = CSV.File(joinpath(SimMetaData.SaveLocation, "FloatingBodyWaves_Floating.csv"))
    b_times = collect(Float64.(body_rec.Time))
    cx = collect(Float64.(getproperty(body_rec, Symbol("Center:0"))))
    cy = collect(Float64.(getproperty(body_rec, Symbol("Center:1"))))
    sway_sim = cx .- cx[1]
    heave_sim = cy .- cy[1]
    roll_sim = rad2deg.(collect(Float64.(body_rec.Angle)))
    CSV.write(joinpath(SimMetaData.SaveLocation, "heave_sim.csv"), (; time_s = b_times, value = heave_sim))
    CSV.write(joinpath(SimMetaData.SaveLocation, "sway_sim.csv"), (; time_s = b_times, value = sway_sim))
    CSV.write(joinpath(SimMetaData.SaveLocation, "roll_sim.csv"), (; time_s = b_times, value = roll_sim))

    function parse_pair_table(path)
        t1, v1, t2, v2 = Float64[], Float64[], Float64[], Float64[]
        for line in eachline(path)
            s = strip(line)
            (isempty(s) || !occursin(r"^[+-]?[0-9.]", s)) && continue
            cols = parse.(Float64, split(s))
            if length(cols) >= 2
                push!(t1, cols[1]); push!(v1, cols[2])
            end
            if length(cols) >= 4
                push!(t2, cols[3]); push!(v2, cols[4])
            end
        end
        return (t1, v1), (t2, v2)
    end

    ref_dir = joinpath(@__DIR__, "reference")
    (t_e1, v_e1), (t_e2, v_e2) = parse_pair_table(joinpath(ref_dir, "Elevation.dat"))
    (t_he, v_he), (t_sw, v_sw) = parse_pair_table(joinpath(ref_dir, "Motions.dat"))
    (t_ro, v_ro), _ = parse_pair_table(joinpath(ref_dir, "Rotation.dat"))

    CSV.write(joinpath(SimMetaData.SaveLocation, "probe_n1_exp.csv"), (; time_s = t_e1, value = v_e1))
    CSV.write(joinpath(SimMetaData.SaveLocation, "probe_n2_exp.csv"), (; time_s = t_e2, value = v_e2))
    CSV.write(joinpath(SimMetaData.SaveLocation, "heave_exp.csv"), (; time_s = t_he, value = v_he))
    CSV.write(joinpath(SimMetaData.SaveLocation, "sway_exp.csv"), (; time_s = t_sw, value = v_sw))
    CSV.write(joinpath(SimMetaData.SaveLocation, "roll_exp.csv"), (; time_s = t_ro, value = v_ro))

    function series_rmse(ts_sim, vs_sim, ts_exp, vs_exp)
        errs = Float64[]
        for (te, ve) in zip(ts_exp, vs_exp)
            first(ts_sim) <= te <= last(ts_sim) || continue
            i = clamp(searchsortedlast(ts_sim, te), 1, length(ts_sim) - 1)
            f = (te - ts_sim[i]) / max(1e-12, ts_sim[i + 1] - ts_sim[i])
            vs = (1 - f) * vs_sim[i] + f * vs_sim[i + 1]
            push!(errs, (vs - ve)^2)
        end
        return isempty(errs) ? NaN : sqrt(sum(errs) / length(errs))
    end

    println("\n=== SPHERIC Test 12 (Floating Box in Wave Packet, dx = $(dx) m) ===")
    println("  Probe N1 (x=1.16 m) RMSE vs Exp = $(round(1000 * series_rmse(wg_times, eta1_sim, t_e1, v_e1); digits = 2)) mm")
    println("  Probe N2 (x=2.66 m) RMSE vs Exp = $(round(1000 * series_rmse(wg_times, eta2_sim, t_e2, v_e2); digits = 2)) mm")
    println("  Heave RMSE vs Exp               = $(round(1000 * series_rmse(b_times, heave_sim, t_he, v_he); digits = 2)) mm")
    println("  Sway  RMSE vs Exp               = $(round(1000 * series_rmse(b_times, sway_sim, t_sw, v_sw); digits = 2)) mm")
    println("  Roll  RMSE vs Exp               = $(round(series_rmse(b_times, roll_sim, t_ro, v_ro); digits = 2)) deg")

    py_path(p) = repr(replace(abspath(p), '\\' => '/'))
    state_file = joinpath(SimMetaData.SaveLocation, "FloatingWavesComparison.py")
    write(state_file, """
from pathlib import Path
from types import SimpleNamespace
import runpy

args = SimpleNamespace(
    results=Path($(py_path(SimMetaData.SaveLocation))),
    output=Path($(py_path(SimMetaData.SaveLocation))),
    simulation_state=Path($(py_path(joinpath(SimMetaData.SaveLocation, "FloatingBodyWaves_SingleVTKHDFStateFile.py")))),
    t_snap=$(min(7.1, duration)),
)
runpy.run_path($(py_path(joinpath(@__DIR__, "paraview_floating_waves.py"))))["make_floating_waves_plot"](args)
""")

    pvpython = Sys.which("pvpython")
    if pvpython !== nothing
        run(`$pvpython --force-offscreen-rendering $state_file`)
        pvsm_file = joinpath(SimMetaData.SaveLocation, "FloatingWavesComparison.pvsm")
        isfile(pvsm_file) && (state_file = pvsm_file)
    end

    if open_paraview
        paraview = Sys.which("paraview")
        if paraview === nothing
            @warn "paraview not found on PATH; load $state_file in ParaView."
        else
            run(`$paraview --state=$state_file`; wait = false)
        end
    end

    return SimParticles
end
