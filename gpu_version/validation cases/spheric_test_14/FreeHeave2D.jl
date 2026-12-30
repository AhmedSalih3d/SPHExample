# SPHERIC Test 14: 2D planar vertical section of free heave of rounded floats.
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/spheric_test_14/FreeHeave2D.jl"
using SPHExampleGPU

let
    SVector = SPHExampleGPU.SVector
    StructArray = SPHExampleGPU.StructArray
    AutoOpenParaview = SPHExampleGPU.AutoOpenParaview
    CSV = SPHExampleGPU.SimulationGeometry.CSV
    norm(v) = sqrt(sum(abs2, v))

    Dimensions = 2
    FloatType = Float32

    # Choose "float1_down", "float1_up", or "float2_down".
    release_name = "float1_down"
    dx = 0.0125
    solver_preset = lowercase(strip(get(ENV, "SPH_SOLVER_PRESET", "")))
    use_isph = solver_preset == "isph"
    use_salih_cp = solver_preset == "wcsph_salih"
    boundary_mode = use_salih_cp ? SalihBC : UpdatedMDBC # NoMDBC, SimpleMDBC, UpdatedMDBC, UpdatedMDBCNoPenetration, or SalihBC
    open_paraview = lowercase(strip(get(ENV, "SPH_OPEN_PARAVIEW", "true"))) in ("1", "true", "yes") # Open 2D section + synchronized heave chart in ParaView
    open_log_file = lowercase(strip(get(ENV, "SPH_OPEN_LOG", string(open_paraview)))) in ("1", "true", "yes")
    open_live_viewer = get(ENV, "SPH_LIVE_VIEWER", "false") == "true"

    releases = Dict(
        "float1_down" => (title = "Float 1, -74 mm release", file = "Fl1-0p074.txt", radius = 0.15, corner = 0.15, height = 0.29, draft = 0.187, cog = 0.090, offset = -0.074),
        "float1_up"   => (title = "Float 1, +76 mm release", file = "Fl1+0p76.txt",  radius = 0.15, corner = 0.15, height = 0.29, draft = 0.187, cog = 0.090, offset =  0.076),
        "float2_down" => (title = "Float 2, -88 mm release", file = "Fl2-0p088.txt", radius = 0.20, corner = 0.15, height = 0.33, draft = 0.230, cog = 0.100, offset = -0.088),
    )
    release = releases[release_name]

    depth = 0.8
    half_width = 8.0
    wall_top_z = 0.25
    sponge_width = 1.0
    sponge_rate = 12.0
    pause_time = 0.5

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        ρ₀ = 1000.0,
        g = 9.81,
        c₀ = 25.0,
        δᵩ = 0.1,
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType((use_salih_cp ? 2.0 : 1.3) * dx),
    )

    base = release.offset - release.draft
    equilibrium_center_z = release.cog - release.draft
    core = release.radius - release.corner

    function in_section(p)
        z = p[2] - base
        return 0.0 <= z <= release.height && hypot(max(abs(p[1]) - core, 0.0), max(release.corner - z, 0.0)) <= release.corner
    end

    function project_section(p)
        side = p[1] >= 0.0 ? 1.0 : -1.0
        cz, top = base + release.corner, base + release.height
        candidates = [SVector(p[1], top), SVector(side * release.radius, clamp(p[2], cz, top))]
        if abs(p[1]) <= core
            push!(candidates, SVector(p[1], base))
        else
            off = SVector(abs(p[1]) - core, min(p[2] - cz, 0.0))
            dir = iszero(off) ? SVector(1.0, 0.0) : off / norm(off)
            push!(candidates, SVector(side * (core + release.corner * dir[1]), cz + release.corner * dir[2]))
        end
        out = candidates[argmin(norm.(candidates .- Ref(p)))]
        if norm(out - p) < 1e-6
            out = p + (0.25 * dx) * SVector(side, p[2] <= base + 1e-5 ? -1.0 : 0.0)
        end
        return out
    end

    nx = round(Int, 2 * half_width / dx)
    nz = round(Int, depth / dx)
    layers = ceil(Int, SimKernel.H / dx)
    wall_top_idx = ceil(Int, (depth + wall_top_z) / dx)

    body = SVector{2, Float64}[]
    nx_b = ceil(Int, release.radius / dx)
    nz_b = floor(Int, release.height / dx)
    for kb in 0:nz_b, ib in -nx_b:nx_b-1
        p = SVector((ib + 0.5) * dx, base + (kb + 0.5) * dx)
        in_section(p) && push!(body, p)
    end

    wall = SVector{2, Float64}[]
    water = SVector{2, Float64}[]
    for iz in -layers:wall_top_idx, ix in -layers:nx+layers-1
        p = SVector((ix + 0.5 - nx / 2) * dx, (iz + 0.5) * dx - depth)
        if iz < 0 || !(0 <= ix < nx)
            push!(wall, p)
        elseif iz < nz && !in_section(p)
            push!(water, p)
        end
    end

    submerged_area = 2 * core * release.corner + π * release.corner^2 / 2 + 2 * release.radius * (release.draft - release.corner)
    line_mass = SimConstants.ρ₀ * submerged_area
    floating = FloatingDetails{FloatType}(
        RelativeWeight = line_mass / (SimConstants.m₀ * length(body)),
        PauseTime = FloatType(pause_time, RoundDown),
        Center = (0.0, equilibrium_center_z + release.offset),
        Constraints = FloatingConstraints{Dimensions, FloatType}(
            TranslationLocks = (true, false),
            RotationLocks = (true,),
        ),
    )
    hydro(points) = hydrostatic_density(points, SimConstants; water_level = 0.0)

    if boundary_mode !== NoMDBC && boundary_mode !== SalihBC
        wall_half = 0.5 * nx * dx
        wall_ghosts = [2 * SVector(clamp(p[1], -wall_half, wall_half), max(p[2], -depth)) - p for p in wall]
        body_ghosts = [2 * project_section(p) - p for p in body]
        Tank = SPHGeometry{Dimensions, FloatType}(
            Particles = StructArray((; Position = wall, Density = FloatType.(hydro(wall)), GhostPoints = wall_ghosts, GhostNormals = wall_ghosts .- wall)),
            GroupMarker = 1, Type = Fixed,
        )
        FloatBody = SPHGeometry{Dimensions, FloatType}(
            Particles = StructArray((; Position = body, Density = FloatType.(hydro(body)), GhostPoints = body_ghosts, GhostNormals = body_ghosts .- body)),
            GroupMarker = 3, Type = Floating, Floating = floating,
        )
    else
        Tank = SPHGeometry{Dimensions, FloatType}(wall; Density = hydro(wall), GroupMarker = 1, Type = Fixed)
        FloatBody = SPHGeometry{Dimensions, FloatType}(body; Density = hydro(body), GroupMarker = 3, Type = Floating, Floating = floating)
    end
    Water = SPHGeometry{Dimensions, FloatType}(water; Density = hydro(water), GroupMarker = 2, Type = Fluid)
    SimulationGeometry = [Tank, Water, FloatBody]

    SimDamping = (
        DampingZone(( half_width - sponge_width, 0.0), ( half_width, 0.0); rate = sponge_rate),
        DampingZone((-half_width + sponge_width, 0.0), (-half_width, 0.0); rate = sponge_rate),
    )

    sim_duration = let raw = strip(get(ENV, "SPH_DURATION", ""))
        isempty(raw) ? (pause_time + 4.5) : parse(Float64, raw)
    end
    save_location = let custom = strip(get(ENV, "SPH_OUTPUT_DIR", ""))
        isempty(custom) ? joinpath(@__DIR__, "runs", "2d_$(release_name)") : abspath(custom)
    end

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        boundary_mode,
        StoreLog,
    }(
        SimulationName = "FreeHeave2D",
        SaveLocation = save_location,
        SimulationTime = sim_duration,
        OutputTimes = min(0.005, sim_duration),
        OutputVariables = ["Type", "Velocity", "Pressure"],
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

    SimViscosity = Laminar(ν₀ = 1e-6)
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
    # Keep curved floating-hull Archimedes integration on exact symmetric SalihBC SPH (iterations = 0)
    # while retaining zero-lag Stokes bulk viscosity (0.15) and conservative ALE transport.
    SimConservativePressure = use_salih_cp ? ConservativePressure(;
        free_surface = true,
        iterations = 0,
        shifting_pressure_coeff = parse(Float64, get(ENV, "SPH_CP_SHIFT_COEFF", "0.0005")),
        shifting_flow_coeff = 8.0,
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
            SimDamping = SimDamping,
            SimLiveViewer = SimLiveViewer,
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
        if SimLiveViewer !== nothing && !isinteractive() && !(stdin isa Base.TTY)
            close(SimLiveViewer)
        end
    end

    # Write the synchronized ParaView heave comparison state (or particle-only state if reference data is absent).
    AutoOpenParaview(SimMetaData, SimConstants, SimMetaData.OutputVariables)
    state_file = joinpath(SimMetaData.SaveLocation, "FreeHeave2D_SingleVTKHDFStateFile.py")
    reference_path = joinpath(@__DIR__, "reference", release.file)
    if isfile(reference_path)
        records = CSV.File(joinpath(SimMetaData.SaveLocation, "FreeHeave2D_Floating.csv"))
        history_csv = joinpath(SimMetaData.SaveLocation, "$(release_name).csv")
        CSV.write(history_csv, (;
            time = records.Time,
            heave_mm = 1000 .* (getproperty(records, Symbol("Center:1")) .- equilibrium_center_z),
            surge_mm = 1000 .* getproperty(records, Symbol("Center:0")),
            sway_mm = zeros(length(records.Time)),
        ))
        write(joinpath(SimMetaData.SaveLocation, "$(release_name).toml"), "dx = $dx\nrelease_time = $pause_time\n")

        py_path(p) = repr(replace(abspath(p), '\\' => '/'))
        state_file = joinpath(SimMetaData.SaveLocation, "FreeHeave_Comparison.py")
        write(state_file, """
from pathlib import Path
from types import SimpleNamespace
import runpy

args = SimpleNamespace(
    particles=Path($(py_path(joinpath(SimMetaData.SaveLocation, "FreeHeave2D.vtkhdf")))),
    history=Path($(py_path(history_csv))),
    reference=Path($(py_path(reference_path))),
    state=Path($(py_path(joinpath(SimMetaData.SaveLocation, "FreeHeave_Comparison.pvsm")))),
    screenshot=Path($(py_path(joinpath(SimMetaData.SaveLocation, "FreeHeave_Comparison.png")))),
    title=$(repr("$(release.title) | Cartesian 2D | $(nameof(boundary_mode))")),
    layout="stacked",
    planar=True,
)
runpy.run_path($(py_path(joinpath(@__DIR__, "paraview_heave.py"))))["build_view"](args)
""")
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
