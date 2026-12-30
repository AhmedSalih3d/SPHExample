# SPHERIC Test 02: 3D dam break impacting a box obstacle (Kleefsman et al., 2005; MARIN).
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/spheric_test_02/DamBreak3DObstacle.jl"
using SPHExampleGPU

let
    SVector = SPHExampleGPU.SVector
    StructArray = SPHExampleGPU.StructArray
    AutoOpenParaview = SPHExampleGPU.AutoOpenParaview
    h5open = SPHExampleGPU.ProduceHDFVTK.HDF5.h5open
    CSV = SPHExampleGPU.SimulationGeometry.CSV

    Dimensions = 3
    FloatType = Float32

    dx = 0.02                   # Particle spacing [m] (0.02 default; 0.01833 matches SPHERIC Table 1; 0.01 fine)
    solver_preset = lowercase(strip(get(ENV, "SPH_SOLVER_PRESET", "")))
    use_isph = solver_preset == "isph"
    use_salih_cp = solver_preset == "wcsph_salih"
    boundary_mode = use_salih_cp ? SalihBC : UpdatedMDBC # NoMDBC, SimpleMDBC, UpdatedMDBC, or SalihBC
    open_paraview = lowercase(strip(get(ENV, "SPH_OPEN_PARAVIEW", "true"))) in ("1", "true", "yes") # Open 3D dam break + MARIN H2/H4/P1/P3 comparison in ParaView
    open_log_file = lowercase(strip(get(ENV, "SPH_OPEN_LOG", string(open_paraview)))) in ("1", "true", "yes")
    open_live_viewer = get(ENV, "SPH_LIVE_VIEWER", "false") == "true"

    # Official SPHERIC Test 02 / MARIN geometry (all dimensions in metres).
    tank_x = 3.22
    tank_y = 1.00
    tank_z = 1.00
    dam_x = 1.228
    dam_z = 0.550

    # Box obstacle: 0.161 m (x) x 0.403 m (y) x 0.161 m (z), centered 0.744 m from the far wall (x = 3.22).
    box_lx = 0.161
    box_ly = 0.403
    box_lz = 0.161
    box_x0 = tank_x - 0.744 - 0.5 * box_lx  # 2.3955 m (impact front face)
    box_x1 = box_x0 + box_lx                 # 2.5565 m (rear face)
    box_y0 = 0.5 * (tank_y - box_ly)         # 0.2985 m
    box_y1 = box_y0 + box_ly                 # 0.7015 m
    duration = let raw = strip(get(ENV, "SPH_DURATION", ""))
        isempty(raw) ? 6.0 : parse(Float64, raw)
    end

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        ρ₀ = 1000.0,
        g = 9.81,
        c₀ = 16.0 * sqrt(9.81 * dam_z),
        δᵩ = 0.1,
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(1.3 * sqrt(3) * dx),
    )

    wall_layers = ceil(Int, Float64(SimKernel.H) / dx) + 1
    nx = round(Int, tank_x / dx)
    ny = round(Int, tank_y / dx)
    nz = round(Int, tank_z / dx)

    walls = SVector{3, Float64}[]
    box_pts = SVector{3, Float64}[]
    fluid = SVector{3, Float64}[]
    for k_i in -wall_layers:nz-1, j_i in -wall_layers:ny+wall_layers-1, i_i in -wall_layers:nx+wall_layers-1
        x = (i_i + 0.5) * dx
        y = (j_i + 0.5) * dx
        z = (k_i + 0.5) * dx
        if k_i < 0 || i_i < 0 || i_i >= nx || j_i < 0 || j_i >= ny
            push!(walls, SVector(x, y, z))
        elseif box_x0 <= x <= box_x1 && box_y0 <= y <= box_y1 && z <= box_lz
            push!(box_pts, SVector(x, y, z))
        elseif x <= dam_x && z <= dam_z
            push!(fluid, SVector(x, y, z))
        end
    end

    if boundary_mode !== NoMDBC && boundary_mode !== SalihBC
        wall_x_hi = nx * dx
        wall_y_hi = ny * dx
        wall_ghosts = [2 * SVector(clamp(p[1], 0.0, wall_x_hi), clamp(p[2], 0.0, wall_y_hi), max(p[3], 0.0)) - p for p in walls]
        # Reflect box obstacle particles strictly across its five exposed fluid-facing surfaces (never into the floor).
        box_ghosts = [begin
            d_xm = p[1] - box_x0
            d_xp = box_x1 - p[1]
            d_ym = p[2] - box_y0
            d_yp = box_y1 - p[2]
            d_zp = box_lz - p[3]
            d_min = min(d_xm, d_xp, d_ym, d_yp, d_zp)
            q, n_out = if d_xm <= d_min + 1e-9
                SVector(box_x0, p[2], p[3]), SVector(-1.0, 0.0, 0.0)
            elseif d_zp <= d_min + 1e-9
                SVector(p[1], p[2], box_lz), SVector(0.0, 0.0, 1.0)
            elseif d_xp <= d_min + 1e-9
                SVector(box_x1, p[2], p[3]), SVector(1.0, 0.0, 0.0)
            elseif d_ym <= d_min + 1e-9
                SVector(p[1], box_y0, p[3]), SVector(0.0, -1.0, 0.0)
            else
                SVector(p[1], box_y1, p[3]), SVector(0.0, 1.0, 0.0)
            end
            g = 2 * q - p
            sum(abs2, g - p) < 1e-12 ? p + (0.5 * dx) * n_out : g
        end for p in box_pts]
        all_fixed = vcat(walls, box_pts)
        all_ghosts = vcat(wall_ghosts, box_ghosts)
        TankAndBox = SPHGeometry{Dimensions, FloatType}(
            Particles = StructArray((;
                Position = all_fixed,
                Density = fill(SimConstants.ρ₀, length(all_fixed)),
                GhostPoints = all_ghosts,
                GhostNormals = SVector{3, FloatType}.(all_ghosts .- all_fixed),
            )),
            GroupMarker = 1, Type = Fixed,
        )
    else
        all_fixed = vcat(walls, box_pts)
        TankAndBox = SPHGeometry{Dimensions, FloatType}(all_fixed; Density = SimConstants.ρ₀, GroupMarker = 1, Type = Fixed)
    end

    Water = SPHGeometry{Dimensions, FloatType}(fluid;
        Density = hydrostatic_density(fluid, SimConstants; water_level = dam_z),
        GroupMarker = 2, Type = Fluid,
    )
    SimulationGeometry = [TankAndBox, Water]

    # Official MARIN water-height probes (H1..H4 on y = 0.50 m) and box pressure sensors (P1..P8).
    y_sensor = box_y0 + 0.176
    p_off = 1.5 * dx
    SimMeasurements = MeasurementConfig(
        water_column_probes = [
            WaterColumnProbe("H1", (tank_x - 3 * 0.496, 0.50, 0.0)),            # x = 1.732 m
            WaterColumnProbe("H2", (tank_x - 2 * 0.496, 0.50, 0.0)),            # x = 2.228 m
            WaterColumnProbe("H3", (tank_x - 1 * 0.496, 0.50, 0.0)),            # x = 2.724 m
            WaterColumnProbe("H4", (tank_x - 3 * 0.496 - 1.150, 0.50, 0.0)),    # x = 0.582 m (reservoir)
        ],
        pressure_probes = [
            MeasurementProbe("P1", (box_x0 - p_off, y_sensor, 0.021)),
            MeasurementProbe("P2", (box_x0 - p_off, y_sensor, 0.061)),
            MeasurementProbe("P3", (box_x0 - p_off, y_sensor, 0.101)),
            MeasurementProbe("P4", (box_x0 - p_off, y_sensor, 0.141)),
            MeasurementProbe("P5", (box_x0 + 0.021, y_sensor, box_lz + p_off)),
            MeasurementProbe("P6", (box_x0 + 0.061, y_sensor, box_lz + p_off)),
            MeasurementProbe("P7", (box_x0 + 0.101, y_sensor, box_lz + p_off)),
            MeasurementProbe("P8", (box_x0 + 0.141, y_sensor, box_lz + p_off)),
        ],
    )

    save_location = let custom = strip(get(ENV, "SPH_OUTPUT_DIR", ""))
        isempty(custom) ? joinpath(@__DIR__, "runs", "marin_$(nameof(boundary_mode))_dx$(dx)") : abspath(custom)
    end

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        boundary_mode,
        StoreLog,
    }(
        SimulationName = "DamBreak3DObstacle",
        SaveLocation = save_location,
        SimulationTime = duration,
        OutputTimes = min(0.01, duration),
        OutputVariables = ["Velocity", "Pressure", "Type"],
        GPUDoublePosition = false,
        GPUCacheInteractionFields = false,
        GPUBoundaryForces = !use_salih_cp,
        GPUFuseCorrector = use_salih_cp,
        GPUTensileInstabilityControl = false,
        GPURebuildSkin = use_isph ? 0.04 : 0.0,
        ExportSingleVTKHDF = true,
        VisualizeInParaview = false,
        OpenLogFile = open_log_file,
    )

    SimViscosity = ArtificialViscosity(α = 0.01; boundary_factor = 0.0)
    dd_zero = lowercase(strip(get(ENV, "SPH_DENSITY_DIFFUSION", ""))) in ("zero", "none", "off", "0")
    SimDensityDiffusion = (use_isph || dd_zero) ? ZeroDensityDiffusion() : LinearDensityDiffusion()
    SimTimeStepping = use_isph ?
        isph_case_time_stepping(
            rtol = 2e-3, maxiter = 120,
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
            SimMeasurements = SimMeasurements,
            SimLiveViewer = SimLiveViewer,
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
        if SimLiveViewer !== nothing && !isinteractive() && !(stdin isa Base.TTY)
            close(SimLiveViewer)
        end
    end

    AutoOpenParaview(SimMetaData, SimConstants, SimMetaData.OutputVariables;
        color_variable = "Velocity", velocity_range = (0.0, 4.5),
        run_annotation = "SPHERIC Test 02 | 3D Dam Break | $(nameof(boundary_mode)) | dx = $(round(1000 * dx; digits = 1)) mm")

    ts, heights, pressures = h5open(joinpath(SimMetaData.SaveLocation, "DamBreak3DObstacle.vtkhdf"), "r") do file
        wc = file["VTKHDF/WaterColumnProbes"]
        pr = file["VTKHDF/PressureProbes"]
        t = Float64.(read(wc["Steps/Values"]))
        h_mat = reshape(Float64.(read(wc["PointData/WaterColumnHeight"])), 4, :)
        p_mat = reshape(Float64.(read(pr["PointData/Pressure"])), 8, :)
        t, h_mat, p_mat
    end

    clean_h(row) = [isnan(v) || v <= 0.0 ? 0.0 : v + 0.5 * dx for v in row]
    function clean_p(row)
        raw = [isnan(v) ? 0.0 : v for v in row]
        n = length(raw)
        return [sum(raw[max(1, i - 1):min(n, i + 1)]) / (min(n, i + 1) - max(1, i - 1) + 1) for i in 1:n]
    end
    sim_table = (;
        time_s = ts,
        H1_m = clean_h(heights[1, :]),
        H2_m = clean_h(heights[2, :]),
        H3_m = clean_h(heights[3, :]),
        H4_m = clean_h(heights[4, :]),
        P1_pa = clean_p(pressures[1, :]),
        P2_pa = clean_p(pressures[2, :]),
        P3_pa = clean_p(pressures[3, :]),
        P4_pa = clean_p(pressures[4, :]),
        P5_pa = clean_p(pressures[5, :]),
        P6_pa = clean_p(pressures[6, :]),
        P7_pa = clean_p(pressures[7, :]),
        P8_pa = clean_p(pressures[8, :]),
    )
    CSV.write(joinpath(SimMetaData.SaveLocation, "marin_sim.csv"), sim_table)

    ref_path = joinpath(@__DIR__, "reference", "marin_exp_200hz.csv")
    if isfile(ref_path)
        ref = CSV.File(ref_path)
        ref_t = Float64.(ref.time_s)
        function interp1(xs, ys, x)
            x <= xs[1] && return ys[1]
            x >= xs[end] && return ys[end]
            idx = searchsortedlast(xs, x)
            idx == length(xs) && return ys[end]
            w = (x - xs[idx]) / (xs[idx + 1] - xs[idx])
            return (1.0 - w) * ys[idx] + w * ys[idx + 1]
        end
        keep = ref_t .<= last(ts) + 1e-6
        CSV.write(joinpath(SimMetaData.SaveLocation, "marin_exp.csv"), (;
            time_s = ref_t[keep],
            H1_m = Float64.(ref.H1_m)[keep], H2_m = Float64.(ref.H2_m)[keep],
            H3_m = Float64.(ref.H3_m)[keep], H4_m = Float64.(ref.H4_m)[keep],
            P1_pa = Float64.(ref.P1_pa)[keep], P2_pa = Float64.(ref.P2_pa)[keep],
            P3_pa = Float64.(ref.P3_pa)[keep], P4_pa = Float64.(ref.P4_pa)[keep],
            P5_pa = Float64.(ref.P5_pa)[keep], P6_pa = Float64.(ref.P6_pa)[keep],
            P7_pa = Float64.(ref.P7_pa)[keep], P8_pa = Float64.(ref.P8_pa)[keep],
        ))

        println("\n=== SPHERIC Test 02 (3D Dam Break, $(nameof(boundary_mode)), dx = $(dx) m) ===")
        for col in (:H4_m, :H2_m, :H1_m, :H3_m)
            ys = getproperty(sim_table, col)
            ye_raw = Float64.(getproperty(ref, col))
            ye = [interp1(ref_t, ye_raw, t) for t in ts]
            rmse_mm = 1000.0 * sqrt(sum(abs2, ys .- ye) / max(1, length(ts)))
            println("  $(col): RMSE = $(round(rmse_mm; digits = 1)) mm ($(round(rmse_mm / (10.0 * dam_z); digits = 1))% of d0)")
        end
        for col in (:P1_pa, :P2_pa, :P3_pa, :P5_pa, :P7_pa)
            ys = getproperty(sim_table, col)
            ye_raw = Float64.(getproperty(ref, col))
            ye = [interp1(ref_t, ye_raw, t) for t in ts]
            rmse = sqrt(sum(abs2, ys .- ye) / max(1, length(ts)))
            println("  $(col): peak = $(round(maximum(ys); digits = 0)) Pa vs Exp $(round(maximum(ye); digits = 0)) Pa, RMSE = $(round(rmse; digits = 0)) Pa")
        end

        py_path(p) = repr(replace(abspath(p), '\\' => '/'))
        state_file = joinpath(SimMetaData.SaveLocation, "DamBreak3DComparison.py")
        write(state_file, """
from pathlib import Path
from types import SimpleNamespace
import runpy

args = SimpleNamespace(
    results=Path($(py_path(SimMetaData.SaveLocation))),
    output=Path($(py_path(SimMetaData.SaveLocation))),
    simulation_state=Path($(py_path(joinpath(SimMetaData.SaveLocation, "DamBreak3DObstacle_SingleVTKHDFStateFile.py")))),
    t_impact=0.45,
)
runpy.run_path($(py_path(joinpath(@__DIR__, "paraview_dambreak3d.py"))))["make_dambreak3d_plot"](args)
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
    end

    return SimParticles
end
