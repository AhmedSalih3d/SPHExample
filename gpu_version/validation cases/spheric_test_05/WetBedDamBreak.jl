# SPHERIC Test 05: 2D dam break over a wet bed (Janosi et al., 2004; Crespo et al., 2008).
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/spheric_test_05/WetBedDamBreak.jl"
using SPHExampleGPU

let
    SVector = SPHExampleGPU.SVector
    StructArray = SPHExampleGPU.StructArray
    AutoOpenParaview = SPHExampleGPU.AutoOpenParaview
    h5open = SPHExampleGPU.ProduceHDFVTK.HDF5.h5open
    CSV = SPHExampleGPU.SimulationGeometry.CSV

    Dimensions = 2
    FloatType = Float32

    wet_depth_mm = 18          # Wet bed depth [mm]: 18, 38, or 0 (dry bed)
    dx = 0.002                 # Particle spacing [m] (2 mm default; 1 mm for fine resolution)
    solver_preset = lowercase(strip(get(ENV, "SPH_SOLVER_PRESET", "")))
    use_isph = solver_preset == "isph" || get(ENV, "SPH_ISPH", "false") == "true" # Matrix-free GPU ISPH (free_surface = true) vs WCSPH
    use_salih_cp = !use_isph && solver_preset == "wcsph_salih"
    fs_detection = Symbol(get(ENV, "SPH_FS_DETECTION", "geometric")) # :geometric or :kernel_sum (ISPH only)
    boundary_mode = use_salih_cp ? SalihBC : NoMDBC # NoMDBC (default), SimpleMDBC, UpdatedMDBC, or SalihBC
    open_paraview = lowercase(strip(get(ENV, "SPH_OPEN_PARAVIEW", "true"))) in ("1", "true", "yes") # Open animated dam break + Janosi experimental overlay in ParaView
    open_log_file = lowercase(strip(get(ENV, "SPH_OPEN_LOG", string(open_paraview)))) in ("1", "true", "yes")
    open_live_viewer = get(ENV, "SPH_LIVE_VIEWER", "false") == "true"

    tank_length = 2.0          # Flume length [m]
    tank_height = 0.30         # Flume wall height [m]
    dam_length = 0.38          # Reservoir length behind gate [m]
    dam_height = 0.15          # Initial reservoir depth d₀ [m]
    wet_depth = wet_depth_mm / 1000.0
    gate_speed = 1.5           # Terminal upward gate velocity [m/s]
    gate_ramp_time = 0.08      # Constant-acceleration startup from rest to 1.5 m/s (Janosi et al. 2004 pulley lift)
    gate_thick = max(3 * dx, 0.006)
    duration = let raw = strip(get(ENV, "SPH_DURATION", ""))
        isempty(raw) ? (wet_depth_mm == 38 ? 0.62 : 0.56) : parse(Float64, raw)
    end

    snapshot_times = wet_depth_mm == 38 ?
        [0.156, 0.219, 0.281, 0.343, 0.406, 0.468, 0.531, 0.593] :
        [0.156, 0.219, 0.281, 0.343, 0.406, 0.468, 0.531]

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        ρ₀ = 1000.0,
        g = 9.81,
        c₀ = 20.0 * sqrt(9.81 * dam_height),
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
    x_gate_hi = dam_length + gate_thick

    walls = SVector{2, Float64}[]
    gate = SVector{2, Float64}[]
    fluid = SVector{2, Float64}[]
    fluid_rho = FloatType[]
    for j in -wall_layers:ny, i in -wall_layers:nx+wall_layers-1
        x = (i + 0.5) * dx
        y = (j + 0.5) * dx
        if j < 0 || i < 0 || i >= nx
            push!(walls, SVector(x, y))
        elseif dam_length <= x < x_gate_hi && y <= dam_height + 0.05
            push!(gate, SVector(x, y))
        elseif x < dam_length && y <= dam_height
            push!(fluid, SVector(x, y))
            push!(fluid_rho, hydrostatic_density([SVector(x, y)], SimConstants; water_level = dam_height)[1])
        elseif x >= x_gate_hi && wet_depth > 0.0 && y <= wet_depth
            push!(fluid, SVector(x, y))
            push!(fluid_rho, hydrostatic_density([SVector(x, y)], SimConstants; water_level = wet_depth)[1])
        end
    end

    if boundary_mode !== NoMDBC && boundary_mode !== SalihBC
        wall_ghosts = [2 * SVector(clamp(p[1], 0.0, tank_length), max(p[2], 0.0)) - p for p in walls]
        # Reflect gate particles across the vertical gate faces only (never downward into the floor at t = 0),
        # and break exact center-layer ties toward the deeper reservoir side so the reservoir face keeps at least
        # two active boundary layers above the wet-bed depth.
        gate_ghosts = [begin
            d_left = p[1] - dam_length
            d_right = x_gate_hi - p[1]
            q = SVector(d_left <= d_right + 1e-9 ? dam_length : x_gate_hi, p[2])
            2 * q - p
        end for p in gate]
        Tank = SPHGeometry{Dimensions, FloatType}(
            Particles = StructArray((;
                Position = walls,
                Density = fill(SimConstants.ρ₀, length(walls)),
                GhostPoints = wall_ghosts,
                GhostNormals = SVector{2, FloatType}.(wall_ghosts .- walls),
            )),
            GroupMarker = 1, Type = Fixed,
        )
        Gate = SPHGeometry{Dimensions, FloatType}(
            Particles = StructArray((;
                Position = gate,
                Density = fill(SimConstants.ρ₀, length(gate)),
                GhostPoints = gate_ghosts,
                GhostNormals = SVector{2, FloatType}.(gate_ghosts .- gate),
            )),
            GroupMarker = 2, Type = Moving,
        )
    else
        Tank = SPHGeometry{Dimensions, FloatType}(walls; Density = SimConstants.ρ₀, GroupMarker = 1, Type = Fixed)
        Gate = SPHGeometry{Dimensions, FloatType}(gate; Density = SimConstants.ρ₀, GroupMarker = 2, Type = Moving)
    end
    Water = SPHGeometry{Dimensions, FloatType}(
        Particles = particle_struct_array(fluid, SimConstants.ρ₀; Density = fluid_rho),
        GroupMarker = 3, Type = Fluid,
    )
    SimulationGeometry = [Tank, Gate, Water]

    # Smooth constant-acceleration gate lift from rest to 1.5 m/s over gate_ramp_time,
    # then constant 1.5 m/s until well clear of the water surface.
    gate_lift_time = 0.25
    gate_times = collect(0.0:0.002:(duration + 0.02))
    gate_pos = SVector{2, Float64}[]
    gate_vel = SVector{2, Float64}[]
    for t in gate_times
        if gate_ramp_time > 0.0 && t <= gate_ramp_time
            acc = gate_speed / gate_ramp_time
            y = 0.5 * acc * t^2
            v = acc * t
        else
            dt_lin = t - gate_ramp_time
            y0 = 0.5 * gate_speed * gate_ramp_time
            if dt_lin <= gate_lift_time
                y = y0 + gate_speed * dt_lin
                v = gate_speed
            else
                y = y0 + gate_speed * gate_lift_time
                v = 0.0
            end
        end
        push!(gate_pos, SVector(0.0, y))
        push!(gate_vel, SVector(0.0, v))
    end
    GateMotion = PrescribedMotion(Gate.GroupMarker;
        translation = SampledTrajectory(gate_times, gate_pos; velocities = gate_vel),
    )

    # Combine uniform animation frames with exact experimental snapshot times.
    out_times = sort(unique(round.(vcat(collect(0.01:0.01:duration), snapshot_times); digits = 4)))
    out_times = filter(t -> 0.0 < t <= duration, out_times)
    (isempty(out_times) || out_times[end] < duration) && push!(out_times, duration)

    save_location = let custom = strip(get(ENV, "SPH_OUTPUT_DIR", ""))
        isempty(custom) ? joinpath(@__DIR__, "runs", "d$(wet_depth_mm)mm_$(nameof(boundary_mode))_dx$(dx)") : abspath(custom)
    end

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        boundary_mode,
        StoreLog,
    }(
        SimulationName = "WetBedDamBreak",
        SaveLocation = save_location,
        SimulationTime = duration,
        OutputTimes = out_times,
        OutputVariables = ["Velocity", "Pressure", "Density", "Type"],
        GPUDoublePosition = !use_salih_cp,
        GPUCacheInteractionFields = use_salih_cp,
        GPUBoundaryForces = !use_salih_cp,
        GPUFuseCorrector = use_salih_cp,
        GPUTensileInstabilityControl = false,
        GPURebuildSkin = use_isph ? 0.04 : 0.0,
        GPUClipTimeStepToOutput = true,
        ExportSingleVTKHDF = true,
        VisualizeInParaview = false,
        OpenLogFile = open_log_file,
    )

    SimViscosity = ArtificialViscosity(α = use_isph ? 0.02 : 0.04)
    SimDensityDiffusion = use_isph ? ZeroDensityDiffusion() : LinearDensityDiffusion()
    SimTimeStepping = use_isph ?
        ISPHTimeStepping(
            rtol = 1e-3, maxiter = 150,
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
        regularization = 0.005, regularization_radius = 0.85, regularization_damping = 0.25,
        conservative_viscosity = 0.0, salih_consistent_operators = true,
        velocity_filter = 0.05, edge_weight = :linear2,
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
            SimMotion = GateMotion,
            SimLiveViewer = SimLiveViewer,
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
        if SimLiveViewer !== nothing && !isinteractive() && !(stdin isa Base.TTY)
            close(SimLiveViewer)
        end
    end

    solver_tag = use_isph ? "ISPH($(fs_detection))" : "WCSPH"
    # Extract simulated free-surface profiles at the experimental snapshot times and compare with Janosi et al. (2004).
    AutoOpenParaview(SimMetaData, SimConstants, SimMetaData.OutputVariables;
        color_variable = "Velocity", velocity_range = (0.0, 2.0),
        run_annotation = "SPHERIC Test 05 | d = $(wet_depth_mm) mm | $(solver_tag) | $(nameof(boundary_mode)) | dx = $(1000 * dx) mm")

    ref_dir = joinpath(@__DIR__, "reference")
    has_profiles = wet_depth_mm in (18, 38) && isfile(joinpath(ref_dir, "d$(wet_depth_mm)_1"))
    if has_profiles
        h5open(joinpath(SimMetaData.SaveLocation, "WetBedDamBreak.vtkhdf"), "r") do file
            root = haskey(file, "VTKHDF/Particles") ? file["VTKHDF/Particles"] : file["VTKHDF"]
            ts = Float64.(read(root["Steps/Values"]))
            offs = read(root["Steps/PointOffsets"])
            cnts = read(root["NumberOfPoints"])
            dx_bin = max(0.006, 2.5 * dx)
            xs_grid = collect(0.38:dx_bin:1.04)

            println("\n=== SPHERIC Test 05 (d = $(wet_depth_mm) mm, $(nameof(boundary_mode)), dx = $(dx) m): Free-Surface Comparison ===")
            all_err = Float64[]
            for (snap_idx, t_snap) in enumerate(snapshot_times)
                ref_file = joinpath(ref_dir, "d$(wet_depth_mm)_$(snap_idx)")
                isfile(ref_file) || continue
                exp_x, exp_y = Float64[], Float64[]
                for line in eachline(ref_file)
                    s = strip(line)
                    isempty(s) && continue
                    cols = parse.(Float64, split(s))
                    push!(exp_x, cols[1] / 100.0) # cm -> m
                    push!(exp_y, cols[2] / 100.0)
                end
                CSV.write(joinpath(SimMetaData.SaveLocation, "snap$(snap_idx)_exp.csv"), (; x_m = exp_x, y_m = exp_y))

                fi = argmin(abs.(ts .- t_snap))
                cols = offs[fi] + 1 : offs[fi] + cnts[fi]
                pts = root["Points"][:, cols]
                types = root["PointData/Type"][cols]

                # Physical upper free-surface envelope y_sim(x) (+0.5 dx above particle centers) in [0.38, 1.04] m.
                y_sim = fill(0.0, length(xs_grid))
                for p_i in eachindex(types)
                    types[p_i] == Int(Fluid) || continue
                    px, py = Float64(pts[1, p_i]), Float64(pts[2, p_i]) + 0.5 * dx
                    (0.38 <= px <= 1.04 && py >= 0.0) || continue
                    b = clamp(round(Int, (px - 0.38) / dx_bin) + 1, 1, length(xs_grid))
                    py > y_sim[b] && (y_sim[b] = py)
                end
                CSV.write(joinpath(SimMetaData.SaveLocation, "snap$(snap_idx)_sim.csv"), (; x_m = xs_grid, y_m = y_sim))

                # Compare upper free-surface envelopes (excluding overhanging jet undersides and entrapped air-pocket loops).
                y_exp_bin = fill(-1.0, length(xs_grid))
                for (xe, ye) in zip(exp_x, exp_y)
                    0.38 <= xe <= 1.04 || continue
                    b = clamp(round(Int, (xe - 0.38) / dx_bin) + 1, 1, length(xs_grid))
                    ye > y_exp_bin[b] && (y_exp_bin[b] = ye)
                end
                keep_bins = findall(>=(0.0), y_exp_bin)
                CSV.write(joinpath(SimMetaData.SaveLocation, "snap$(snap_idx)_exp_env.csv"),
                    (; x_m = xs_grid[keep_bins], y_m = y_exp_bin[keep_bins]))
                errs = [abs(y_sim[b] - y_exp_bin[b]) for b in keep_bins]
                mae_mm = 1000.0 * sum(errs) / max(1, length(errs))
                push!(all_err, mae_mm)
                println("  Snapshot $snap_idx (t = $(t_snap) s): mean |Δy| = $(round(mae_mm; digits = 2)) mm")
            end
            !isempty(all_err) && println("  Overall mean free-surface error = $(round(sum(all_err) / length(all_err); digits = 2)) mm")
        end

        py_path(p) = repr(replace(abspath(p), '\\' => '/'))
        state_file = joinpath(SimMetaData.SaveLocation, "WetBedComparison_d$(wet_depth_mm).py")
        write(state_file, """
from pathlib import Path
from types import SimpleNamespace
import runpy

args = SimpleNamespace(
    results=Path($(py_path(SimMetaData.SaveLocation))),
    output=Path($(py_path(SimMetaData.SaveLocation))),
    simulation_state=Path($(py_path(joinpath(SimMetaData.SaveLocation, "WetBedDamBreak_SingleVTKHDFStateFile.py")))),
    wet_depth_mm=$wet_depth_mm,
    snapshot_times=$(repr(snapshot_times)),
)
runpy.run_path($(py_path(joinpath(@__DIR__, "paraview_wet_bed.py"))))["make_wet_bed_plot"](args)
""")
        pvpython = Sys.which("pvpython")
        if pvpython !== nothing
            run(`$pvpython --force-offscreen-rendering $state_file`)
            pvsm_file = joinpath(SimMetaData.SaveLocation, "WetBedComparison_d$(wet_depth_mm).pvsm")
            isfile(pvsm_file) && (state_file = pvsm_file)
        end
    else
        state_file = joinpath(SimMetaData.SaveLocation, "WetBedDamBreak_SingleVTKHDFStateFile.py")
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
