# SPHERIC Test 03: 2D lid-driven square cavity without gravity
# (Ghia, Ghia & Shin, J. Comput. Phys. 48, 387-411, 1982).
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/spheric_test_03/LidDrivenCavity.jl"
using SPHExampleGPU

let
    SVector = SPHExampleGPU.SVector
    StructArray = SPHExampleGPU.StructArray
    AutoOpenParaview = SPHExampleGPU.AutoOpenParaview
    h5open = SPHExampleGPU.ProduceHDFVTK.HDF5.h5open
    CSV = SPHExampleGPU.SimulationGeometry.CSV

    Dimensions = 2
    FloatType = Float32

    Re = 1000                  # Reynolds number: 100, 400, 1000, or 10000
    N = 100                    # Fluid particles per side (SPHERIC Test 03 uses 50, 70, or 100)
    solver_preset = lowercase(strip(get(ENV, "SPH_SOLVER_PRESET", "")))
    use_isph = solver_preset == "isph"
    use_salih_cp = solver_preset == "wcsph_salih"
    boundary_mode = use_salih_cp ? SalihBC : SimpleMDBC # NoMDBC, SimpleMDBC, UpdatedMDBC, or SalihBC
    open_paraview = lowercase(strip(get(ENV, "SPH_OPEN_PARAVIEW", "true"))) in ("1", "true", "yes") # Open animated cavity + Ghia (1982) centerline charts in ParaView
    open_log_file = lowercase(strip(get(ENV, "SPH_OPEN_LOG", string(open_paraview)))) in ("1", "true", "yes")
    open_live_viewer = get(ENV, "SPH_LIVE_VIEWER", "false") == "true"

    L = 1.0
    U_lid = 1.0
    dx = L / N
    default_duration = Re <= 100 ? 15.0 : Re <= 400 ? 25.0 : 35.0
    duration = let raw = strip(get(ENV, "SPH_DURATION", ""))
        isempty(raw) ? default_duration : parse(Float64, raw)
    end

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        ρ₀ = 1000.0,
        g = 0.0,
        c₀ = 10.0 * U_lid,
        δᵩ = 0.1,
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(1.3 * sqrt(2) * dx),
    )

    layers = ceil(Int, Float64(SimKernel.H) / dx) + 1
    walls = SVector{2, Float64}[]
    lid = SVector{2, Float64}[]
    fluid = SVector{2, Float64}[]
    for j in -layers:N+layers-1, i in -layers:N+layers-1
        p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
        if j >= N
            push!(lid, p)
        elseif i < 0 || i >= N || j < 0
            push!(walls, p)
        else
            push!(fluid, p)
        end
    end

    function make_wall(points, marker, type; motion = nothing)
        (boundary_mode === NoMDBC || boundary_mode === SalihBC) && return SPHGeometry{Dimensions, FloatType}(points;
            Density = SimConstants.ρ₀, GroupMarker = marker, Type = type, Motion = motion)
        ghosts = [2 * SVector(clamp(p[1], 0.0, L), clamp(p[2], 0.0, L)) - p for p in points]
        particles = StructArray((;
            Position = points,
            Density = fill(SimConstants.ρ₀, length(points)),
            GhostPoints = ghosts,
            GhostNormals = SVector{2, FloatType}.(ghosts .- points),
        ))
        return SPHGeometry{Dimensions, FloatType}(Particles = particles, GroupMarker = marker, Type = type, Motion = motion)
    end

    LidMotion = MotionDetails{Dimensions, FloatType}(
        Velocity = FloatType(U_lid),
        StartTime = zero(FloatType),
        Duration = FloatType(duration),
        Direction = SVector{2, FloatType}(one(FloatType), zero(FloatType)),
        MoveParticles = false,
    )
    FixedWalls = make_wall(walls, 1, Fixed)
    MovingLid = make_wall(lid, 2, Moving; motion = LidMotion)
    Water = SPHGeometry{Dimensions, FloatType}(fluid; Density = SimConstants.ρ₀, GroupMarker = 3, Type = Fluid)
    SimulationGeometry = [FixedWalls, MovingLid, Water]

    # Velocity probes along vertical centerline x = 0.5 and horizontal centerline y = 0.5.
    u_ref = CSV.File(joinpath(@__DIR__, "reference", "ghia1982_u.csv"))
    v_ref = CSV.File(joinpath(@__DIR__, "reference", "ghia1982_v.csv"))
    y_probes = sort(unique(round.(vcat(collect(0.02:0.02:0.98), filter(y -> 0.0 < y < 1.0, collect(u_ref.y))); digits = 4)))
    x_probes = sort(unique(round.(vcat(collect(0.02:0.02:0.98), filter(x -> 0.0 < x < 1.0, collect(v_ref.x))); digits = 4)))
    vel_probes = vcat(
        [MeasurementProbe("U_$(round(Int, 10000 * y))", (0.5 * L, y * L)) for y in y_probes],
        [MeasurementProbe("V_$(round(Int, 10000 * x))", (x * L, 0.5 * L)) for x in x_probes],
    )

    save_location = let custom = strip(get(ENV, "SPH_OUTPUT_DIR", ""))
        isempty(custom) ? joinpath(@__DIR__, "runs", "Re$(Re)_N$(N)_$(nameof(boundary_mode))") : abspath(custom)
    end
    ShiftingMode = (use_isph || use_salih_cp) ? NoShifting : ConsistentShifting

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        ShiftingMode,
        NoKernelOutput,
        boundary_mode,
        StoreLog,
    }(
        SimulationName = "LidDrivenCavity",
        SaveLocation = save_location,
        SimulationTime = duration,
        OutputTimes = min(0.5, duration),
        OutputVariables = ["Velocity", "Pressure", "Density", "Type"],
        GPUDoublePosition = !(use_isph || use_salih_cp),
        GPUBoundaryForces = false,
        GPUMaxStepsPerSync = 128,
        GPUTensileInstabilityControl = !(use_isph || use_salih_cp),
        GPUCacheInteractionFields = use_salih_cp,
        GPUFuseCorrector = use_salih_cp,
        GPURebuildSkin = use_isph ? 0.04 : 0.0,
        ExportSingleVTKHDF = true,
        VisualizeInParaview = false,
        OpenLogFile = open_log_file,
    )

    SimViscosity = Laminar(ν₀ = U_lid * L / Re)
    dd_zero = lowercase(strip(get(ENV, "SPH_DENSITY_DIFFUSION", ""))) in ("zero", "none", "off", "0")
    SimDensityDiffusion = (use_isph || dd_zero) ? ZeroDensityDiffusion() : AntuonoDensityDiffusion()
    SimMeasurements = MeasurementConfig(velocity_probes = vel_probes)
    SimTimeStepping = if use_isph
        isph_case_time_stepping(
            rtol = 1e-3, maxiter = 100,
            free_surface = false, density_invariant = false,
            boundary_pressure_bc = :neumann,
            shifting_strength = 0.5, max_shift_fraction = 0.05,
            pressure_incremental = true, implicit_viscous = true,
        )
    elseif use_salih_cp
        lowercase(strip(get(ENV, "SPH_TIME_STEPPING", ""))) == "single_neighbor" ? SingleNeighborTimeStepping() : SymplecticTimeStepping()
    else
        RK4TimeStepping()
    end
    SimMetaData.TimeSteppingMode = SimTimeStepping
    SimConservativePressure = use_salih_cp ? ConservativePressure(;
        iterations = 2, solve_every = 2, free_surface_threshold = 0.0, max_correction_ratio = 0.5,
        apply_to_density = false, bulk_viscosity = 0.15,
        shifting_pressure_coeff = parse(Float64, get(ENV, "SPH_CP_SHIFT_COEFF", "0.001")), shifting_flow_coeff = 12.0, shifting_mode = :conservative_ale,
        regularization = 0.0, regularization_radius = 0.85, regularization_damping = 0.0,
        pressure_projection = 2.0, pressure_projection_every = 8,
        pressure_projection_iterations = 4, pressure_projection_coarse = true,
        pressure_projection_screen = 20.0,
        conservative_viscosity = parse(Float64, get(ENV, "SPH_CP_VISC", "0.0")), salih_consistent_operators = true,
        velocity_filter = 0.0, volume_conservation = 1.0,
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

    # Extract steady-state centerline velocity profiles and kinetic energy history.
    AutoOpenParaview(SimMetaData, SimConstants, SimMetaData.OutputVariables;
        color_variable = "Velocity", velocity_range = (0.0, U_lid),
        run_annotation = "SPHERIC Test 03 | Re = $(Re) | $(N)x$(N) | $(nameof(boundary_mode))")

    n_u = length(y_probes)
    n_v = length(x_probes)
    times, ke_hist, u_final, v_final = h5open(joinpath(SimMetaData.SaveLocation, "LidDrivenCavity.vtkhdf"), "r") do file
        pgrp = file["VTKHDF/Particles"]
        ts = Float64.(read(pgrp["Steps/Values"]))
        offs = read(pgrp["Steps/PointOffsets"])
        cnts = read(pgrp["NumberOfPoints"])
        kes = Float64[]
        for f in eachindex(ts)
            cols = offs[f] + 1 : offs[f] + cnts[f]
            vel = pgrp["PointData/Velocity"][:, cols]
            typ = pgrp["PointData/Type"][cols]
            ek_sum = 0.0
            n_fl = 0
            for k in eachindex(typ)
                typ[k] == Int(Fluid) || continue
                ek_sum += 0.5 * (Float64(vel[1, k])^2 + Float64(vel[2, k])^2)
                n_fl += 1
            end
            push!(kes, ek_sum / max(1, n_fl))
        end
        vgrp = file["VTKHDF/VelocityProbes"]
        vdata = reshape(Float64.(read(vgrp["PointData/Velocity"])), 3, n_u + n_v, :)
        u_end = vdata[1, 1:n_u, end] ./ U_lid
        v_end = vdata[2, (n_u + 1):(n_u + n_v), end] ./ U_lid
        ts, kes, u_end, v_end
    end

    CSV.write(joinpath(SimMetaData.SaveLocation, "centerline_u_sim.csv"), (; y = [0.0; y_probes; 1.0], u = [0.0; u_final; 1.0]))
    CSV.write(joinpath(SimMetaData.SaveLocation, "centerline_v_sim.csv"), (; x = [0.0; x_probes; 1.0], v = [0.0; v_final; 0.0]))
    CSV.write(joinpath(SimMetaData.SaveLocation, "kinetic_energy.csv"), (; time = times, ke = ke_hist))

    re_col = Symbol("Re$(Re)")
    u_ref_vals = collect(Float64.(getproperty(u_ref, re_col)))
    v_ref_vals = collect(Float64.(getproperty(v_ref, re_col)))
    CSV.write(joinpath(SimMetaData.SaveLocation, "centerline_u_ghia.csv"), (; y = collect(Float64.(u_ref.y)), u = u_ref_vals))
    CSV.write(joinpath(SimMetaData.SaveLocation, "centerline_v_ghia.csv"), (; x = collect(Float64.(v_ref.x)), v = v_ref_vals))

    y_all = [0.0; y_probes; 1.0]; u_all = [0.0; u_final; 1.0]
    x_all = [0.0; x_probes; 1.0]; v_all = [0.0; v_final; 0.0]
    u_rmse = sqrt(sum((u_all[argmin(abs.(y_all .- yr))] - ur)^2 for (yr, ur) in zip(u_ref.y, u_ref_vals)) / length(u_ref_vals))
    v_rmse = sqrt(sum((v_all[argmin(abs.(x_all .- xr))] - vr)^2 for (xr, vr) in zip(v_ref.x, v_ref_vals)) / length(v_ref_vals))
    println("\n=== SPHERIC Test 03 (Re = $(Re), $(N)x$(N), $(nameof(boundary_mode))) ===")
    println("  Vertical centerline u(0.5, y) RMSE vs Ghia (1982) = $(round(u_rmse; digits = 4))")
    println("  Horizontal centerline v(x, 0.5) RMSE vs Ghia (1982) = $(round(v_rmse; digits = 4))")
    println("  Final mean KE = $(round(ke_hist[end]; digits = 5)) m²/s²")

    py_path(p) = repr(replace(abspath(p), '\\' => '/'))
    state_file = joinpath(SimMetaData.SaveLocation, "CavityComparison_Re$(Re).py")
    write(state_file, """
from pathlib import Path
from types import SimpleNamespace
import runpy

args = SimpleNamespace(
    results=Path($(py_path(SimMetaData.SaveLocation))),
    output=Path($(py_path(SimMetaData.SaveLocation))),
    simulation_state=Path($(py_path(joinpath(SimMetaData.SaveLocation, "LidDrivenCavity_SingleVTKHDFStateFile.py")))),
    reynolds=$Re,
    title=$(repr("SPHERIC Test 03 | Re = $(Re), $(N)x$(N), $(nameof(boundary_mode))")),
    t_end=$duration,
)
runpy.run_path($(py_path(joinpath(@__DIR__, "paraview_cavity.py"))))["make_cavity_plot"](args)
""")

    pvpython = Sys.which("pvpython")
    if pvpython !== nothing
        run(`$pvpython --force-offscreen-rendering $state_file`)
        pvsm_file = joinpath(SimMetaData.SaveLocation, "CavityComparison_Re$(Re).pvsm")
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
