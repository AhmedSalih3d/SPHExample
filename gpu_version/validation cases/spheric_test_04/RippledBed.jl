# SPHERIC Test 04: 2D oscillatory flow over a rippled bed.
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/spheric_test_04/RippledBed.jl"
using SPHExampleGPU

let
    SVector = SPHExampleGPU.SVector
    AutoOpenParaview = SPHExampleGPU.AutoOpenParaview
    norm(v) = sqrt(sum(abs2, v))

    Dimensions = 2
    FloatType = Float32

    oscillation = 1            # Benchmark forcing preset: 1, 2, or 3
    dx = 0.0025                # Particle spacing [m] (must divide 1.6 m and 0.5 m)
    solver_preset = lowercase(strip(get(ENV, "SPH_SOLVER_PRESET", "")))
    use_isph = solver_preset == "isph"
    use_salih_cp = solver_preset == "wcsph_salih"
    boundary_mode = use_salih_cp ? SalihBC : SimpleMDBC # SimpleMDBC, NoMDBC, or SalihBC
    open_paraview = lowercase(strip(get(ENV, "SPH_OPEN_PARAVIEW", "true"))) in ("1", "true", "yes") # Open the combined particle + circulation comparison in ParaView
    open_log_file = lowercase(strip(get(ENV, "SPH_OPEN_LOG", string(open_paraview)))) in ("1", "true", "yes")
    open_live_viewer = get(ENV, "SPH_LIVE_VIEWER", "false") == "true"

    length_x = 1.6
    height = 0.5
    wavelength = 0.22
    radius = 0.19
    period = 8.46
    amplitude = (0.131, 0.196, 0.294)[oscillation]

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        ρ₀ = 1000,
        g = 0,
        c₀ = 10.0,
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(2.0 * sqrt(2) * dx),
    )

    nx = round(Int, length_x / dx)
    ny = round(Int, height / dx)
    layers = ceil(Int, SimKernel.H / dx) + 1

    # Build the three circular-arc ripples, top wall, and water column.
    fluid = SVector{2, Float64}[]
    walls = SVector{2, Float64}[]
    offsets = SVector{2, Float64}[]
    for i in 0:nx-1
        x = (i + 0.5) * dx
        from_center = x - length_x / 2
        from_crest = mod(from_center + wavelength / 2, wavelength) - wavelength / 2
        u = abs(from_center) < 1.5 * wavelength ? wavelength / 2 - abs(from_crest) : 0.0
        arc = sqrt(radius^2 - u^2)
        bed = radius - arc
        slope = iszero(from_crest) ? 0.0 : -sign(from_crest) * u / arc
        normal = SVector(-slope, 1.0)
        normal /= norm(normal)
        for j in 0:layers-1
            distance = (j + 0.5) * dx
            push!(walls, SVector(x, bed - distance), SVector(x, height + distance))
            push!(offsets, 2 * distance * normal[2] * normal, SVector(0.0, -2 * distance))
        end
        for j in 0:ny-1
            y = bed + (j + 0.5) * dx
            y < height && push!(fluid, SVector(x, y))
        end
    end

    FixedBoundary = if boundary_mode === SimpleMDBC
        ghosts = [SVector(mod(p[1] + o[1], length_x), p[2] + o[2]) for (p, o) in zip(walls, offsets)]
        wall_particles = particle_struct_array(walls, SimConstants.ρ₀;
            GhostPoints = ghosts,
            GhostNormals = SVector{Dimensions, FloatType}.(offsets),
        )
        SPHGeometry{Dimensions, FloatType}(Particles = wall_particles, GroupMarker = 1, Type = Fixed)
    else
        SPHGeometry{Dimensions, FloatType}(walls; Density = SimConstants.ρ₀, GroupMarker = 1, Type = Fixed)
    end

    Water = SPHGeometry{Dimensions, FloatType}(fluid; Density = SimConstants.ρ₀, GroupMarker = 2, Type = Fluid)
    SimulationGeometry = [FixedBoundary, Water]

    duration = let raw = strip(get(ENV, "SPH_DURATION", ""))
        isempty(raw) ? period : parse(Float64, raw)
    end
    save_location = let custom = strip(get(ENV, "SPH_OUTPUT_DIR", ""))
        isempty(custom) ? joinpath(@__DIR__, "runs", "osc$(oscillation)") : abspath(custom)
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
        SimulationName = "RippledBed",
        SaveLocation = save_location,
        SimulationTime = duration,
        OutputTimes = min(period / 850, duration),
        OutputVariables = ["Velocity", "Density", "Pressure", "Type"],
        Periodicity = PeriodicBoundary{Dimensions}(1; min = 0, max = length_x),
        GPUDoublePosition = !(use_isph || use_salih_cp),
        GPUTensileInstabilityControl = !(use_isph || use_salih_cp),
        GPUCacheInteractionFields = use_salih_cp,
        GPUBoundaryForces = !use_salih_cp,
        GPUFuseCorrector = use_salih_cp,
        GPURebuildSkin = use_isph ? 0.04 : 0.0,
        ExportSingleVTKHDF = true,
        VisualizeInParaview = false,
        OpenLogFile = open_log_file,
    )

    ω = 2π / period
    force_times = collect(range(0.0, max(period, SimMetaData.SimulationTime); length = 401))
    SimExternalForces = ExternalForce{Dimensions, FloatType}(Water.GroupMarker;
        times = force_times,
        linear_acceleration = [SVector(amplitude * ω * cos(ω * t), 0.0) for t in force_times],
    )

    SimViscosity = Laminar(ν₀ = 1e-6)
    dd_zero = lowercase(strip(get(ENV, "SPH_DENSITY_DIFFUSION", ""))) in ("zero", "none", "off", "0")
    SimDensityDiffusion = (use_isph || dd_zero) ? ZeroDensityDiffusion() : ZeroGravityLinearDensityDiffusion()
    SimTimeStepping = use_isph ?
        isph_case_time_stepping(
            rtol = 1e-3, maxiter = 100,
            free_surface = false, density_invariant = false,
            boundary_pressure_bc = :neumann,
            shifting_strength = 0.5, max_shift_fraction = 0.05,
        ) :
        SymplecticTimeStepping()
    SimMetaData.TimeSteppingMode = SimTimeStepping
    SimConservativePressure = use_salih_cp ? ConservativePressure(;
        iterations = 2, solve_every = 2, free_surface_threshold = 0.0, max_correction_ratio = 0.5,
        apply_to_density = false, bulk_viscosity = 0.15,
        shifting_pressure_coeff = 0.001, shifting_flow_coeff = 12.0, shifting_mode = :conservative_ale,
        regularization = 0.0, regularization_radius = 0.85, regularization_damping = 0.0,
        pressure_projection = 2.0, pressure_projection_every = 8,
        pressure_projection_iterations = 4, pressure_projection_coarse = true,
        pressure_projection_screen = 20.0,
        conservative_viscosity = 0.0, salih_consistent_operators = true,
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
            SimExternalForces = SimExternalForces,
            SimLiveViewer = SimLiveViewer,
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
        if SimLiveViewer !== nothing && !isinteractive() && !(stdin isa Base.TTY)
            close(SimLiveViewer)
        end
    end

    # Build the ParaView particle + vortex circulation comparison state.
    speed_max = ceil(1.25 * amplitude; digits = 2)
    run_summary = join([
        "RippledBed | SPHERIC Test 04 | osc$(oscillation)",
        "dx = $(1000 * dx) mm | $(length(fluid)) fluid, $(length(walls)) wall | $(boundary_mode)",
        "Forcing: U = $(amplitude) m/s, T = $(period) s, c0 = $(SimConstants.c₀) m/s",
    ], "\n")
    AutoOpenParaview(SimMetaData, SimConstants, SimMetaData.OutputVariables;
        color_variable = "Velocity", velocity_range = (0.0, speed_max), run_annotation = run_summary)
    state_file = joinpath(SimMetaData.SaveLocation, "RippledBed_SingleVTKHDFStateFile.py")

    python = Sys.which("python")
    pvpython = Sys.which("pvpython")
    has_python_deps = python !== nothing && success(pipeline(
        `$python -c "import h5py, numpy, scipy.spatial, scipy.ndimage"`;
        stdout = devnull, stderr = devnull,
    ))
    if has_python_deps && pvpython !== nothing
        run(`$python $(joinpath(@__DIR__, "compare_circulation.py")) $(SimMetaData.SaveLocation) $oscillation $dx`)
        open(state_file, "a") do io
            println(io)
            write(io, read(joinpath(@__DIR__, "paraview_circulation.py"), String))
            println(io, "add_circulation_chart(directory, layout1, renderView1, $oscillation, ", repr(string(boundary_mode)), ")")
        end
        run(`$pvpython --force-offscreen-rendering $state_file`)
        state_file = joinpath(SimMetaData.SaveLocation, "circulation_paraview.pvsm")
    else
        @info "Skipping circulation chart overlay (requires python with h5py, numpy, scipy and pvpython); using $state_file."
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
