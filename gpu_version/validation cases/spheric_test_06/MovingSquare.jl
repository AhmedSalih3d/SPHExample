# SPHERIC Test 06: 2D moving square in a closed tank (Re = 50, 100, or 150).
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/spheric_test_06/MovingSquare.jl"
using SPHExampleGPU
import CUDA

let
    # Load inside the block so it can also run independently in the Julia editor.
    drag_history = Base.include(@__MODULE__, joinpath(@__DIR__, "square_drag.jl"))
    SVector = SPHExampleGPU.SVector
    AutoOpenParaview = SPHExampleGPU.AutoOpenParaview
    CSV = SPHExampleGPU.SimulationGeometry.CSV

    Dimensions = 2
    FloatType = Float32

    reynolds = parse(Int, get(ENV, "SPH_RE", "100"))           # Benchmark Reynolds number: 50, 100, or 150
    dx = parse(Float64, get(ENV, "SPH_DX", "0.025"))           # Particle spacing [m] (must divide 10 m, 5 m, and 1 m)
    duration = parse(Float64, get(ENV, "SPH_DURATION", "8.0")) # Simulation duration [s]
    use_isph = get(ENV, "SPH_ISPH", "true") == "true"           # Matrix-free GPU ISPH (PPE) vs WCSPH
    isph_preconditioner = let raw = lowercase(strip(get(ENV, "SPH_ISPH_PRECONDITIONER", "auto")))
        raw == "auto" ? (use_isph && CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH) == 1 ?
            :multigrid_persistent : :multigrid_additive) :
        raw == "multigrid" ? :multigrid :
        raw == "multigrid_additive" ? :multigrid_additive :
        raw == "multigrid_persistent" ? :multigrid_persistent :
        raw == "multigrid_smoothed" ? :multigrid_smoothed :
        raw == "multigrid_threelevel" ? :multigrid_threelevel :
        raw == "multigrid_complement" ? :multigrid_complement :
        raw == "multigrid_folded" ? :multigrid_folded :
        throw(ArgumentError("Unsupported SPH_ISPH_PRECONDITIONER=$(raw); use auto, multigrid, multigrid_additive, multigrid_persistent, multigrid_threelevel, multigrid_smoothed, multigrid_complement or multigrid_folded"))
    end
    isph_projection = let raw = lowercase(strip(get(ENV, "SPH_ISPH_PROJECTION", "balanced")))
        raw == "chorin" ? (;) :
        raw == "balanced" ? (; pressure_incremental = true, incremental_pressure_weight = 0.5, trapezoidal_predictor = true) :
        throw(ArgumentError("Unsupported SPH_ISPH_PROJECTION=$(raw); use \"chorin\" or \"balanced\""))
    end
    warm_start = Symbol(lowercase(strip(get(ENV, "SPH_ISPH_WARM_START", isempty(isph_projection) ? "value" : "extrapolate"))))
    warm_start in (:value, :extrapolate, :balanced_extrapolate, :residual_history, :recycle) ||
        throw(ArgumentError("Unsupported SPH_ISPH_WARM_START=$warm_start"))
    if warm_start === :balanced_extrapolate && (!use_isph || isempty(isph_projection))
        throw(ArgumentError("SPH_ISPH_WARM_START=balanced_extrapolate requires SPH_ISPH=true and SPH_ISPH_PROJECTION=balanced"))
    end
    # The layer of slow fluid on the square is only a few particles thick; a compact kernel resolves it (README.md).
    h_over_dx = parse(Float64, get(ENV, "SPH_H_OVER_DX", "1.5"))
    use_cp = !use_isph && get(ENV, "SPH_CONSERVATIVE_PRESSURE", "1") in ("1", "true")
    no_shifting = !use_isph && let raw = lowercase(strip(get(ENV, "SPH_NO_SHIFTING", "")))
        isempty(raw) ? use_cp : (raw in ("1", "true"))
    end
    cp_iters = parse(Int, get(ENV, "SPH_CP_ITERS", "2"))
    cp_solve_every = parse(Int, get(ENV, "SPH_CP_SOLVE_EVERY", "2"))
    cp_density = get(ENV, "SPH_CP_DENSITY", "0") in ("1", "true")
    cp_bulk = parse(Float64, get(ENV, "SPH_CP_BULK", "0.15"))
    tank_size = SVector(10.0, 5.0)
    body_center = SVector(1.5, 2.5)
    body_size = SVector(1.0, 1.0)

    cp_shift_pressure_raw = strip(get(ENV, "SPH_CP_SHIFT_PRESSURE", ""))
    cp_shift_pressure = isempty(cp_shift_pressure_raw) ? 0.0 : parse(Float64, cp_shift_pressure_raw)
    cp_shift_mode = Symbol(strip(get(ENV, "SPH_CP_SHIFT_MODE", "conservative_ale")))
    cp_advect = cp_shift_mode in (:conservative_ale, :transport_velocity)
    cp_shift_coeff = parse(Float64, get(ENV, "SPH_CP_SHIFT_COEFF", (no_shifting && isempty(cp_shift_pressure_raw)) ? (cp_advect ? "0.001" : "0.001875") : "0.0"))
    cp_flow_coeff = parse(Float64, get(ENV, "SPH_CP_FLOW_COEFF", (no_shifting && cp_advect) ? "12.0" : "0.0"))
    cp_shift_damping = parse(Float64, get(ENV, "SPH_CP_SHIFT_DAMPING", "0.0"))
    cp_reg = parse(Float64, get(ENV, "SPH_CP_REG", "0.0"))
    cp_reg_radius = parse(Float64, get(ENV, "SPH_CP_REG_RADIUS", "0.85"))
    cp_reg_damping = parse(Float64, get(ENV, "SPH_CP_REG_DAMP", "0.0"))
    cp_ppe = parse(Float64, get(ENV, "SPH_CP_PPE", "2.0"))
    cp_ppe_every = parse(Int, get(ENV, "SPH_CP_PPE_EVERY", "4"))
    cp_ppe_iters = parse(Int, get(ENV, "SPH_CP_PPE_ITERS", "4"))
    cp_ppe_coarse = get(ENV, "SPH_CP_PPE_COARSE", "1") in ("1", "true")
    cp_ppe_screen = parse(Float64, get(ENV, "SPH_CP_PPE_SCREEN", "20.0"))
    c0_override = strip(get(ENV, "SPH_C0", ""))
    c0_val = isempty(c0_override) ? (use_isph ? 10.0 : 40.0) : parse(Float64, c0_override)
    cfl_override = strip(get(ENV, "SPH_CFL", ""))
    cfl_val = isempty(cfl_override) ? 0.2 : parse(Float64, cfl_override)
    wcsph_time_stepping = let raw = lowercase(strip(get(ENV, "SPH_TIME_STEPPING", "symplectic")))
        raw == "symplectic" ? SymplecticTimeStepping() :
        raw == "single_neighbor" ? SingleNeighborTimeStepping() :
        throw(ArgumentError("Unsupported SPH_TIME_STEPPING=$(raw); use \"symplectic\" or \"single_neighbor\""))
    end
    use_divclean = !use_isph && get(ENV, "SPH_DIVCLEAN", "0") in ("1", "true")
    bg_pressure = parse(Float64, get(ENV, "SPH_BG_PRESSURE", "0.0"))
    use_tic = let raw = lowercase(strip(get(ENV, "SPH_TIC", "")))
        isempty(raw) ? (bg_pressure == 0.0 && !(use_cp && no_shifting)) : (raw in ("1", "true"))
    end
    boundary_mode = let raw = strip(get(ENV, "SPH_BOUNDARY_MODE", ""))
        if isempty(raw)
            use_isph ? NoMDBC : SalihBC
        elseif raw == "SalihBC"
            SalihBC
        elseif raw == "UpdatedMDBC"
            UpdatedMDBC
        elseif raw == "NoMDBC"
            NoMDBC
        elseif raw == "DBCPlus"
            DBCPlus
        elseif raw == "SimpleMDBC"
            SimpleMDBC
        else
            throw(ArgumentError("Unsupported SPH_BOUNDARY_MODE=$(raw)"))
        end
    end
    salih_consistent_operators = boundary_mode === SalihBC &&
        get(ENV, "SPH_CP_SALIH_CONSISTENCY", "1") in ("1", "true")
    cp_visc = parse(Float64, get(ENV, "SPH_CP_VISC", salih_consistent_operators ? "0.0" : "0.25"))
    cp_vel_filter = parse(Float64, get(ENV, "SPH_CP_VEL_FILTER", "0.0"))
    open_paraview = get(ENV, "SPH_OPEN_PARAVIEW", "true") == "true" # Open particles + drag comparison charts in ParaView
    open_live_viewer = get(ENV, "SPH_LIVE_VIEWER", "false") == "true"

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        ρ₀ = 1000.0,
        g = 0.0,
        c₀ = c0_val,
        δᵩ = 0.1,
        CFL = cfl_val,
        BackgroundPressure = bg_pressure,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(h_over_dx * dx),
    )

    nx, ny = round.(Int, tank_size ./ dx)
    body_cells = round.(Int, body_size ./ dx)
    body_start = round.(Int, (body_center - body_size / 2) ./ dx)
    layers = ceil(Int, Float64(SimKernel.H) / dx) + 1

    walls = SVector{2, Float64}[]
    fluid = SVector{2, Float64}[]
    body = SVector{2, Float64}[]
    for j in -layers:ny+layers-1, i in -layers:nx+layers-1
        p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
        if !(0 <= i < nx && 0 <= j < ny)
            push!(walls, p)
        elseif body_start[1] <= i < body_start[1] + body_cells[1] &&
                body_start[2] <= j < body_start[2] + body_cells[2]
            push!(body, p)
        else
            push!(fluid, p)
        end
    end

    function make_wall(points, marker, type)
        (boundary_mode === NoMDBC || boundary_mode === SalihBC) && return SPHGeometry{Dimensions, FloatType}(points;
            Density = SimConstants.ρ₀, GroupMarker = marker, Type = type)
        offsets = map(points) do p
            if type == Fixed
                return SVector(
                    p[1] < 0.0 ? -2 * p[1] : p[1] > tank_size[1] ? 2 * (tank_size[1] - p[1]) : 0.0,
                    p[2] < 0.0 ? -2 * p[2] : p[2] > tank_size[2] ? 2 * (tank_size[2] - p[2]) : 0.0,
                )
            end
            rel = p - body_center
            gap = body_size / 2 - abs.(rel)
            return SVector(ntuple(d -> isapprox(gap[d], minimum(gap); atol = 1e-12) ?
                2 * (rel[d] >= 0 ? 1 : -1) * gap[d] : 0.0, 2))
        end
        particles = particle_struct_array(points, SimConstants.ρ₀;
            GhostPoints = points .+ offsets,
            GhostNormals = SVector{Dimensions, FloatType}.(offsets),
        )
        return SPHGeometry{Dimensions, FloatType}(Particles = particles, GroupMarker = marker, Type = type)
    end

    Tank = make_wall(walls, 1, Fixed)
    Water = SPHGeometry{Dimensions, FloatType}(fluid; Density = SimConstants.ρ₀, GroupMarker = 2, Type = Fluid)
    Square = make_wall(body, 3, Moving)
    # The square translates without rotating. Keep its original x-fastest lattice before sorting.
    square_offsets = (boundary_mode === NoMDBC || boundary_mode === SalihBC) ? nothing :
        reshape(copy(Square.Particles.GhostNormals), Tuple(body_cells))
    SimulationGeometry = [Tank, Water, Square]

    # Load the official SPHERIC Test 06 motion history and integrate velocity smoothly.
    motion_times = Float64[]
    motion_speeds = Float64[]
    for line in eachline(joinpath(@__DIR__, "reference", "Motion_Body.dat"))
        stripped = strip(line)
        (isempty(stripped) || !occursin(r"^[+-]?[0-9.]", stripped)) && continue
        cols = parse.(Float64, split(stripped))
        push!(motion_times, cols[1])
        push!(motion_speeds, cols[3])
    end
    motion_offsets = [SVector(0.0, 0.0)]
    for i in 2:length(motion_times)
        dx_step = 0.5 * (motion_speeds[i - 1] + motion_speeds[i]) * (motion_times[i] - motion_times[i - 1])
        push!(motion_offsets, motion_offsets[end] + SVector(dx_step, 0.0))
    end
    SquareMotion = PrescribedMotion(Square.GroupMarker;
        translation = SampledTrajectory(motion_times, motion_offsets;
            velocities = [SVector(u, 0.0) for u in motion_speeds]),
    )

    cp_tag = cp_density ? "_wcsph_cp_rho" : "_wcsph_cp"
    shift_tag = no_shifting ? "_noshift_$(cp_shift_mode)" : ""
    bc_tag = boundary_mode === SalihBC ? (salih_consistent_operators ? "_salihbc_wall_consistency" : "_salihbc") : ""
    ppe_tag = cp_ppe > 0.0 ? "_ppe" : ""
    visc_tag = cp_visc > 0.0 ? "_cvisc" : ""
    c0_tag = isempty(c0_override) ? "" : "_c$(round(Int, c0_val))"
    ts_tag = (!use_isph && wcsph_time_stepping isa SingleNeighborTimeStepping) ? "_sn" : ""
    cfl_tag = isempty(cfl_override) ? "" : "_cfl$(replace(cfl_override, '.' => 'p'))"
    default_run_name = use_isph ? "Re$(reynolds)_dx$(dx)_isph" :
        "Re$(reynolds)_dx$(dx)" * (use_cp ? cp_tag * shift_tag * bc_tag * ppe_tag * visc_tag * c0_tag * ts_tag * cfl_tag : "_wcsph" * bc_tag * c0_tag * ts_tag * cfl_tag)
    save_location = let custom = strip(get(ENV, "SPH_OUTPUT_DIR", ""))
        isempty(custom) ? joinpath(@__DIR__, "runs", default_run_name) : abspath(custom)
    end

    shifting_mode = no_shifting ? NoShifting : typeof(ConsistentShifting(0.5; strength = 2.0, repulsion = 0.2, free_surface = false))

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        shifting_mode,
        NoKernelOutput,
        boundary_mode,
        StoreLog,
    }(
        SimulationName = "MovingSquare",
        SaveLocation = save_location,
        SimulationTime = duration,
        OutputTimes = 0.02,
        OutputVariables = ["Density", "Pressure", "Velocity", "Type", "GroupMarker"],
        # Origin-shifted Float32 positions (GPUOriginShift = true default) resolve motion across the tank.
        GPUDoublePosition = false,
        GPUTensileInstabilityControl = use_tic,
        GPUCacheInteractionFields = use_cp,
        GPUBoundaryForces = false,
        GPUFuseCorrector = use_cp,
        GPURebuildSkin = use_isph ? 0.04 : 0.0,
        ExportSingleVTKHDF = true,
        VisualizeInParaview = false,
        OpenLogFile = open_paraview,
    )

    SimViscosity = Laminar(ν₀ = 1.0 / reynolds)
    dd_zero = lowercase(strip(get(ENV, "SPH_DENSITY_DIFFUSION", ""))) in ("zero", "none", "off", "0")
    SimDensityDiffusion = dd_zero ? ZeroDensityDiffusion() : AntuonoDensityDiffusion(; frozen = use_cp)

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = SimMetaData.SimulationName) : nothing

    SimTimeStepping = use_isph ? ISPHTimeStepping(;
        batch_steps = parse(Bool, get(ENV, "SPH_ISPH_BATCH_STEPS", "false")),
        predictor_ab2 = parse(Bool, get(ENV, "SPH_ISPH_PREDICTOR_AB2", "false")),
        fixed_dt = haskey(ENV, "SPH_ISPH_FIXED_DT") ? parse(Float64, ENV["SPH_ISPH_FIXED_DT"]) : nothing,
        rtol = 1e-3,
        maxiter = 150,
        shifting_strength = 0.5,
        max_shift_fraction = 0.05,
        preconditioner = isph_preconditioner,
        pressure_warm_start = warm_start,
        isph_projection...,
    ) : wcsph_time_stepping

    try
        RunSimulation(
            SimGeometry = SimulationGeometry,
            SimMetaData = SimMetaData,
            SimConstants = SimConstants,
            SimLogger = SimLogger,
            SimParticles = SimParticles,
            SimKernel = SimKernel,
            SimViscosity = SimViscosity,
            SimDensityDiffusion = use_isph ? ZeroDensityDiffusion() : SimDensityDiffusion,
            SimTimeStepping = SimTimeStepping,
            SimMotion = SquareMotion,
            SimDivergenceCleaning = use_divclean ? DivergenceCleaning(; kappa = 20.0, courant = 0.2, gradient = :symmetric) : nothing,
            SimConservativePressure = use_cp ? ConservativePressure(;
                iterations = cp_iters,
                solve_every = cp_solve_every,
                free_surface_threshold = 0.0,
                max_correction_ratio = 0.5,
                apply_to_density = cp_density,
                bulk_viscosity = cp_bulk,
                shifting_pressure = cp_shift_pressure,
                shifting_pressure_coeff = cp_shift_coeff,
                shifting_flow_coeff = cp_flow_coeff,
                shifting_mode = cp_shift_mode,
                shifting_damping = cp_shift_damping,
                regularization = cp_reg,
                regularization_radius = cp_reg_radius,
                regularization_damping = cp_reg_damping,
                pressure_projection = cp_ppe,
                pressure_projection_every = cp_ppe_every,
                pressure_projection_iterations = cp_ppe_iters,
                pressure_projection_coarse = cp_ppe_coarse,
                pressure_projection_screen = cp_ppe_screen,
                conservative_viscosity = cp_visc,
                salih_consistent_operators,
                velocity_filter = cp_vel_filter,
                volume_conservation = 1.0,
            ) : nothing,
            SimLiveViewer = SimLiveViewer,
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
        if SimLiveViewer !== nothing && !isinteractive() && !(stdin isa Base.TTY)
            close(SimLiveViewer)
        end
    end

    # Compute pressure & viscous drag histories from MovingSquare.vtkhdf for ParaView comparison.
    AutoOpenParaview(SimMetaData, SimConstants, SimMetaData.OutputVariables)
    c64 = SimulationConstants{Float64}(Dimensions; dx = dx, ρ₀ = Float64(SimConstants.ρ₀),
        g = Float64(SimConstants.g), c₀ = Float64(SimConstants.c₀), δᵩ = Float64(SimConstants.δᵩ),
        BackgroundPressure = Float64(SimConstants.BackgroundPressure))
    k64 = SPHKernelInstance{Dimensions, Float64}(WendlandC2(); h = Float64(SimKernel.h))
    drag_rows = Base.invokelatest(drag_history, joinpath(SimMetaData.SaveLocation, "MovingSquare.vtkhdf"),
        c64, k64, SimViscosity, Square.GroupMarker, body_size, dx, use_isph, boundary_mode;
        square_offsets, conservative_viscosity = use_cp ? cp_visc : 0.0,
        salih_consistent_operators = use_cp && salih_consistent_operators)
    n = round(Int, body_size[1] / dx)
    re_tag = lpad(string(reynolds), 3, '0')
    CSV.write(joinpath(SimMetaData.SaveLocation, "Re$(re_tag)_n$(lpad(string(n), 3, '0')).csv"), drag_rows)

    py_path(p) = repr(replace(abspath(p), '\\' => '/'))
    state_file = joinpath(SimMetaData.SaveLocation, "ForceComparison_Re$(re_tag).py")
    write(state_file, """
from pathlib import Path
from types import SimpleNamespace
import runpy

args = SimpleNamespace(
    results=Path($(py_path(SimMetaData.SaveLocation))),
    output=Path($(py_path(SimMetaData.SaveLocation))),
    n=$n,
    component="both",
    simulation_state=Path($(py_path(joinpath(SimMetaData.SaveLocation, "MovingSquare_SingleVTKHDFStateFile.py")))),
)
runpy.run_path($(py_path(joinpath(@__DIR__, "paraview_force_plot.py"))))["make_force_plot"]($reynolds, args)
""")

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
