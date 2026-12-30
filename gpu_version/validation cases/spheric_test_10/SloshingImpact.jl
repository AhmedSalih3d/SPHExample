# SPHERIC Test 10: 2D sloshing wave impact in a rolling rectangular tank
# (Souto-Iglesias & Botia-Vera, CEHINAV-UPM; Delorme et al., Ocean Eng. 36, 2009).
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/spheric_test_10/SloshingImpact.jl"
using SPHExampleGPU

let
    SVector = SPHExampleGPU.SVector
    StructArray = SPHExampleGPU.StructArray
    AutoOpenParaview = SPHExampleGPU.AutoOpenParaview
    h5open = SPHExampleGPU.ProduceHDFVTK.HDF5.h5open
    CSV = SPHExampleGPU.SimulationGeometry.CSV

    Dimensions = 2
    FloatType = Float32

    # Choose "lateral_water", "lateral_oil", "roof_water", or "roof_oil".
    case_name = "lateral_water"
    dx = 0.002                  # Particle spacing [m] (2 mm default; 1.5 mm or 1 mm for fine resolution)
    solver_preset = lowercase(strip(get(ENV, "SPH_SOLVER_PRESET", "")))
    use_isph = solver_preset == "isph" || get(ENV, "SPH_ISPH", "false") == "true" # Matrix-free GPU ISPH (free_surface = true) vs WCSPH
    use_salih_cp = !use_isph && solver_preset == "wcsph_salih"
    fs_detection = Symbol(get(ENV, "SPH_FS_DETECTION", "geometric")) # :geometric or :kernel_sum (ISPH only)
    boundary_mode = use_salih_cp ? SalihBC : UpdatedMDBC # NoMDBC, SimpleMDBC, UpdatedMDBC, or SalihBC (rotating walls via PrescribedMotion)
    open_paraview = lowercase(strip(get(ENV, "SPH_OPEN_PARAVIEW", "true"))) in ("1", "true", "yes") # Open animated sloshing tank + experimental sensor pressure chart in ParaView
    open_log_file = lowercase(strip(get(ENV, "SPH_OPEN_LOG", string(open_paraview)))) in ("1", "true", "yes")
    open_live_viewer = get(ENV, "SPH_LIVE_VIEWER", "false") == "true"

    is_roof = startswith(case_name, "roof")
    is_oil = endswith(case_name, "oil")
    probe_offset_dx = boundary_mode === NoMDBC ? 1.5 : 1.0
    configs = Dict(
        "lateral_water" => (depth = 0.093,  rho = 998.0, nu = 1.03e-6, sensor = "Sensor 1", probe = (-0.45 + probe_offset_dx * dx, 0.093),  duration = 6.5),
        "lateral_oil"   => (depth = 0.093,  rho = 900.0, nu = 5.0e-5,  sensor = "Sensor 1", probe = (-0.45 + probe_offset_dx * dx, 0.093),  duration = 6.5),
        "roof_water"    => (depth = 0.3556, rho = 998.0, nu = 1.03e-6, sensor = "Sensor 3", probe = (-0.425, 0.508 - probe_offset_dx * dx), duration = 6.0),
        "roof_oil"      => (depth = 0.3556, rho = 900.0, nu = 5.0e-5,  sensor = "Sensor 3", probe = (-0.425, 0.508 - probe_offset_dx * dx), duration = 6.5),
    )
    cfg = configs[case_name]

    # Tank interior: 900 mm wide (x in [-0.45, +0.45]) x 508 mm high (y in [0, 0.508]), hinged at (0, 0).
    tank_length = 0.900
    tank_height = 0.508
    half_len = 0.5 * tank_length

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        ρ₀ = cfg.rho,
        g = 9.81,
        c₀ = 20.0 * sqrt(9.81 * cfg.depth),
        δᵩ = 0.1,
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(1.3 * sqrt(2) * dx),
    )

    wall_layers = ceil(Int, Float64(SimKernel.H) / dx) + 1
    nx = round(Int, tank_length / dx)
    ny = round(Int, tank_height / dx)

    walls = SVector{2, Float64}[]
    fluid = SVector{2, Float64}[]
    for j in -wall_layers:ny+wall_layers-1, i in -wall_layers:nx+wall_layers-1
        x = (i + 0.5) * dx - half_len
        y = (j + 0.5) * dx
        if i < 0 || i >= nx || j < 0 || j >= ny
            push!(walls, SVector(x, y))
        elseif y <= cfg.depth
            push!(fluid, SVector(x, y))
        end
    end

    if boundary_mode !== NoMDBC && boundary_mode !== SalihBC
        wall_ghosts = [2 * SVector(clamp(p[1], -half_len, half_len), clamp(p[2], 0.0, tank_height)) - p for p in walls]
        Tank = SPHGeometry{Dimensions, FloatType}(
            Particles = StructArray((;
                Position = walls,
                Density = fill(SimConstants.ρ₀, length(walls)),
                GhostPoints = wall_ghosts,
                GhostNormals = SVector{2, FloatType}.(wall_ghosts .- walls),
            )),
            GroupMarker = 1, Type = Moving,
        )
    else
        Tank = SPHGeometry{Dimensions, FloatType}(walls; Density = SimConstants.ρ₀, GroupMarker = 1, Type = Moving)
    end
    Water = SPHGeometry{Dimensions, FloatType}(fluid;
        Density = hydrostatic_density(fluid, SimConstants; water_level = cfg.depth),
        GroupMarker = 2, Type = Fluid,
    )
    SimulationGeometry = [Tank, Water]

    # Load official CEHINAV-UPM roll angle and experimental pressure history.
    ref_table = CSV.File(joinpath(@__DIR__, "reference", "$(case_name).csv"))
    ref_times = collect(Float64.(ref_table.time_s))
    ref_pressure = collect(Float64.(ref_table.pressure_pa))
    # Positive roll angle tilts the left wall (Sensor 1 / Sensor 3) downward (counter-clockwise in x-y).
    ref_angles = deg2rad.(Float64.(ref_table.angle_deg))
    sim_duration = let raw = strip(get(ENV, "SPH_DURATION", ""))
        min(isempty(raw) ? cfg.duration : parse(Float64, raw), last(ref_times))
    end

    TankMotion = PrescribedMotion(Tank.GroupMarker;
        rotation = SampledTrajectory(ref_times, ref_angles),
        center = (0.0, 0.0),
    )
    TankRotation = RotationMotion(Tank.GroupMarker;
        times = ref_times,
        angles = ref_angles,
        center = (0.0, 0.0),
    )

    sensor_trajectory = t -> rotation_position(TankRotation, cfg.probe, t)
    SimMeasurements = MeasurementConfig(
        pressure_probes = [MeasurementProbe(cfg.sensor, cfg.probe; trajectory = sensor_trajectory)],
    )

    save_location = let custom = strip(get(ENV, "SPH_OUTPUT_DIR", ""))
        isempty(custom) ? joinpath(@__DIR__, "runs", "$(case_name)_$(nameof(boundary_mode))_dx$(dx)") : abspath(custom)
    end

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        boundary_mode,
        StoreLog,
    }(
        SimulationName = "SloshingImpact",
        SaveLocation = save_location,
        SimulationTime = sim_duration,
        OutputTimes = min(0.005, sim_duration),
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

    # Water sloshing (Re ≈ 9.8e4) uses low-dissipation artificial viscosity; oil (Re ≈ 1748) uses physical LaminarSPS.
    SimViscosity = is_oil ? LaminarSPS(ν₀ = cfg.nu) : ArtificialViscosity(α = 0.02)
    dd_zero = lowercase(strip(get(ENV, "SPH_DENSITY_DIFFUSION", ""))) in ("zero", "none", "off", "0")
    SimDensityDiffusion = (use_isph || dd_zero) ? ZeroDensityDiffusion() : ComplexDensityDiffusion()
    SimTimeStepping = use_isph ?
        isph_case_time_stepping(
            rtol = 1e-3, maxiter = 150, max_dt = 5e-4,
            free_surface = true, free_surface_detection = fs_detection,
            density_invariant = false,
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
            SimMotion = TankMotion,
            SimMeasurements = SimMeasurements,
            SimLiveViewer = SimLiveViewer,
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
        if SimLiveViewer !== nothing && !isinteractive() && !(stdin isa Base.TTY)
            close(SimLiveViewer)
        end
    end

    solver_tag = use_isph ? "ISPH($(fs_detection))" : "WCSPH"
    # Extract simulated sensor pressure history and compare against CEHINAV-UPM experiment.
    AutoOpenParaview(SimMetaData, SimConstants, SimMetaData.OutputVariables;
        color_variable = "Pressure",
        run_annotation = "SPHERIC Test 10 | $(case_name) | $(cfg.sensor) | $(solver_tag) | $(nameof(boundary_mode)) | dx = $(1000 * dx) mm")

    function interp1(xs, ys, x)
        x <= xs[1] && return ys[1]
        x >= xs[end] && return ys[end]
        idx = searchsortedlast(xs, x)
        idx == length(xs) && return ys[end]
        w = (x - xs[idx]) / (xs[idx + 1] - xs[idx])
        return (1.0 - w) * ys[idx] + w * ys[idx + 1]
    end

    sim_times, sim_p_probe, sim_p_wall = h5open(joinpath(SimMetaData.SaveLocation, "SloshingImpact.vtkhdf"), "r") do file
        grp = file["VTKHDF/PressureProbes"]
        ts = Float64.(read(grp["Steps/Values"]))
        ps = [isnan(v) ? 0.0 : v for v in vec(Float64.(read(grp["PointData/Pressure"])))]
        p_wall = copy(ps)
        if boundary_mode !== NoMDBC || use_isph
            # Average the 1st-layer mDBC/Adami wall pressure over the physical 19 mm circular transducer span.
            root = file["VTKHDF/Particles"]
            offs = read(root["Steps/PointOffsets"])
            cnts = read(root["NumberOfPoints"])
            half_span = 0.0095
            for ki in eachindex(ts)
                ang = interp1(ref_times, ref_angles, ts[ki])
                ca, sa = cos(ang), sin(ang)
                cols = offs[ki] + 1 : offs[ki] + cnts[ki]
                pts = root["Points"][:, cols]
                prs = root["PointData/Pressure"][cols]
                tys = root["PointData/Type"][cols]
                s_p = 0.0
                n_p = 0
                for j in eachindex(tys)
                    tys[j] == Int(Moving) || continue
                    wx, wy = Float64(pts[1, j]), Float64(pts[2, j])
                    lx =  ca * wx + sa * wy
                    ly = -sa * wx + ca * wy
                    if is_roof
                        if (tank_height <= ly <= tank_height + 1.1 * dx) && abs(lx - (-0.425)) <= half_span
                            s_p += max(0.0, Float64(prs[j]))
                            n_p += 1
                        end
                    else
                        if (-half_len - 1.1 * dx <= lx <= -half_len) && abs(ly - 0.093) <= half_span
                            s_p += max(0.0, Float64(prs[j]))
                            n_p += 1
                        end
                    end
                end
                p_wall[ki] = n_p > 0 ? s_p / n_p : 0.0
            end
        end
        ts, ps, p_wall
    end

    # Apply a 3-sample (15 ms at 200 Hz) moving average to suppress single-frame WCSPH acoustic spikes.
    nt = length(sim_times)
    sim_p_raw = (boundary_mode !== NoMDBC || use_isph) ? sim_p_wall : sim_p_probe
    sim_p = [sum(sim_p_raw[max(1, i - 1):min(nt, i + 1)]) / length(max(1, i - 1):min(nt, i + 1)) for i in 1:nt]

    CSV.write(joinpath(SimMetaData.SaveLocation, "pressure_sim.csv"), (; time_s = sim_times, pressure_pa = sim_p))
    CSV.write(joinpath(SimMetaData.SaveLocation, "pressure_sim_raw.csv"), (; time_s = sim_times, pressure_pa = sim_p_raw))
    keep = ref_times .<= sim_duration + 1e-6
    CSV.write(joinpath(SimMetaData.SaveLocation, "pressure_exp.csv"), (; time_s = ref_times[keep], pressure_pa = ref_pressure[keep]))

    p_exp_at_sim = [interp1(ref_times, ref_pressure, t) for t in sim_times]
    rmse = sqrt(sum(abs2, sim_p .- p_exp_at_sim) / max(1, nt))
    mae = sum(abs, sim_p .- p_exp_at_sim) / max(1, nt)
    i_sim_peak = argmax(sim_p)
    i_exp_peak = argmax(ref_pressure[keep])
    println("\n=== SPHERIC Test 10 ($(case_name), $(cfg.sensor), $(nameof(boundary_mode)), dx = $(dx) m) ===")
    println("  Max simulated pressure:    $(round(sim_p[i_sim_peak]; digits = 1)) Pa at t = $(round(sim_times[i_sim_peak]; digits = 3)) s")
    println("  Max experimental pressure: $(round(ref_pressure[keep][i_exp_peak]; digits = 1)) Pa at t = $(round(ref_times[keep][i_exp_peak]; digits = 3)) s")
    println("  Whole-trace RMSE = $(round(rmse; digits = 1)) Pa, MAE = $(round(mae; digits = 1)) Pa")

    py_path(p) = repr(replace(abspath(p), '\\' => '/'))
    state_file = joinpath(SimMetaData.SaveLocation, "SloshingComparison_$(case_name).py")
    write(state_file, """
from pathlib import Path
from types import SimpleNamespace
import runpy

args = SimpleNamespace(
    results=Path($(py_path(SimMetaData.SaveLocation))),
    output=Path($(py_path(SimMetaData.SaveLocation))),
    simulation_state=Path($(py_path(joinpath(SimMetaData.SaveLocation, "SloshingImpact_SingleVTKHDFStateFile.py")))),
    case_name=$(repr(case_name)),
    sensor=$(repr(cfg.sensor)),
    t_peak=$(sim_times[i_sim_peak]),
)
runpy.run_path($(py_path(joinpath(@__DIR__, "paraview_sloshing.py"))))["make_sloshing_plot"](args)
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
