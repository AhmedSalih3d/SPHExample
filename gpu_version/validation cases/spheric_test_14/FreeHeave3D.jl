# SPHERIC Test 14: 3D free heave of rounded floats.
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/spheric_test_14/FreeHeave3D.jl"
using SPHExampleGPU

let
    SVector = SPHExampleGPU.SVector
    StructArray = SPHExampleGPU.StructArray
    AutoOpenParaview = SPHExampleGPU.AutoOpenParaview
    CSV = SPHExampleGPU.SimulationGeometry.CSV
    norm(v) = sqrt(sum(abs2, v))

    Dimensions = 3
    FloatType = Float32

    # Choose "float1_down", "float1_up", or "float2_down".
    release_name = "float1_down"
    dx = 0.020
    solver_preset = lowercase(strip(get(ENV, "SPH_SOLVER_PRESET", "")))
    use_isph = solver_preset == "isph"
    use_salih_cp = solver_preset == "wcsph_salih"
    boundary_mode = use_salih_cp ? SalihBC : UpdatedMDBC # NoMDBC, SimpleMDBC, UpdatedMDBC, UpdatedMDBCNoPenetration, or SalihBC
    open_paraview = lowercase(strip(get(ENV, "SPH_OPEN_PARAVIEW", "true"))) in ("1", "true", "yes") # Open cutaway fluid + synchronized heave chart in ParaView
    open_log_file = lowercase(strip(get(ENV, "SPH_OPEN_LOG", string(open_paraview)))) in ("1", "true", "yes")
    open_live_viewer = get(ENV, "SPH_LIVE_VIEWER", "false") == "true"

    releases = Dict(
        "float1_down" => (title = "Float 1, -74 mm release", file = "Fl1-0p074.txt", mass = 9.75,  cog = 0.090, radius = 0.15, corner = 0.15, height = 0.29, draft = 0.187, offset = -0.074, exp_delay = 0.065),
        "float1_up"   => (title = "Float 1, +76 mm release", file = "Fl1+0p76.txt",  mass = 9.75,  cog = 0.090, radius = 0.15, corner = 0.15, height = 0.29, draft = 0.187, offset =  0.076, exp_delay = 0.005),
        "float2_down" => (title = "Float 2, -88 mm release", file = "Fl2-0p088.txt", mass = 23.42, cog = 0.100, radius = 0.20, corner = 0.15, height = 0.33, draft = 0.230, offset = -0.088, exp_delay = 0.000),
    )
    release = releases[release_name]

    depth = 0.8
    half_width = 1.5
    wall_top_z = 0.25
    sponge_width = 0.6
    sponge_rate = 12.0
    # Match each official experimental file's pre-release hold (e.g. Fl1-0p074.txt releases at t ≈ 0.065 s).
    pause_time = release.exp_delay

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
        h = FloatType(2.0 * dx),
    )

    # Compute exact Archimedes equilibrium draft for the rounded-bottom cylinder so static buoyancy matches mass.
    core = release.radius - release.corner
    submerged_corner_volume = let n_int = 10_000, dz = release.corner / 10_000, v = 0.0
        for k_i in 0:n_int-1
            z_i = (k_i + 0.5) * dz
            r_i = core + sqrt(max(0.0, release.corner^2 - (release.corner - z_i)^2))
            v += π * r_i^2 * dz
        end
        v
    end
    exact_draft = release.corner + (release.mass / Float64(SimConstants.ρ₀) - submerged_corner_volume) / (π * release.radius^2)

    base = release.offset - exact_draft
    equilibrium_center_z = release.cog - exact_draft

    function in_float(p)
        z = p[3] - base
        r = hypot(p[1], p[2])
        return 0.0 <= z <= release.height && hypot(max(r - core, 0.0), max(release.corner - z, 0.0)) <= release.corner
    end

    function project_float(p)
        r = hypot(p[1], p[2])
        cz, top = base + release.corner, base + release.height
        candidates = [SVector(r, top), SVector(release.radius, clamp(p[3], cz, top))]
        if r <= core
            push!(candidates, SVector(r, base))
        else
            off = SVector(r - core, min(p[3] - cz, 0.0))
            dir = iszero(off) ? SVector(1.0, 0.0) : off / norm(off)
            push!(candidates, SVector(core + release.corner * dir[1], cz + release.corner * dir[2]))
        end
        q = candidates[argmin(norm.(candidates .- Ref(SVector(r, p[3]))))]
        dir = iszero(r) ? SVector(1.0, 0.0) : SVector(p[1], p[2]) / r
        out = SVector(q[1] * dir[1], q[1] * dir[2], q[2])
        if norm(out - p) < 1e-6
            out = p + (0.25 * dx) * SVector(dir[1], dir[2], p[3] <= base + 1e-5 ? -1.0 : 0.0)
        end
        return out
    end

    nx = round(Int, 2 * half_width / dx)
    nz = round(Int, depth / dx)
    layers = ceil(Int, SimKernel.H / dx)
    wall_top_idx = ceil(Int, (depth + wall_top_z) / dx)

    # Discretize the float in its own body-local frame (always 0.5 dx inside base) so discrete buoyancy is
    # invariant to release offset and never places a boundary particle directly on the analytical surface.
    body = SVector{3, Float64}[]
    nxy_b = ceil(Int, release.radius / dx)
    nz_b = floor(Int, release.height / dx)
    for kb in 0:nz_b, jb in -nxy_b:nxy_b-1, ib in -nxy_b:nxy_b-1
        p = SVector((ib + 0.5) * dx, (jb + 0.5) * dx, base + (kb + 0.5) * dx)
        in_float(p) && push!(body, p)
    end

    wall = SVector{3, Float64}[]
    water = SVector{3, Float64}[]
    for iz in -layers:wall_top_idx, iy in -layers:nx+layers-1, ix in -layers:nx+layers-1
        p = SVector((ix + 0.5 - nx / 2) * dx, (iy + 0.5 - nx / 2) * dx, (iz + 0.5) * dx - depth)
        if iz < 0 || !(0 <= ix < nx && 0 <= iy < nx)
            push!(wall, p)
        elseif iz < nz && !in_float(p)
            push!(water, p)
        end
    end

    floating = FloatingDetails{FloatType}(
        RelativeWeight = release.mass / (SimConstants.m₀ * length(body)),
        PauseTime = pause_time,
        Center = (0.0, 0.0, equilibrium_center_z + release.offset),
    )
    hydro(points) = hydrostatic_density(points, SimConstants; water_level = 0.0)

    if boundary_mode !== NoMDBC && boundary_mode !== SalihBC
        wall_half = 0.5 * nx * dx
        wall_ghosts = [2 * SVector(clamp(p[1], -wall_half, wall_half), clamp(p[2], -wall_half, wall_half), max(p[3], -depth)) - p for p in wall]
        body_ghosts = [2 * project_float(p) - p for p in body]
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

    SimDamping = DampingCylinder(
        (0.0, 0.0, -depth), (0.0, 0.0, wall_top_z),
        half_width - sponge_width, half_width;
        rate = sponge_rate,
    )

    sim_duration = let raw = strip(get(ENV, "SPH_DURATION", ""))
        isempty(raw) ? 4.5 : parse(Float64, raw)
    end
    save_location = let custom = strip(get(ENV, "SPH_OUTPUT_DIR", ""))
        isempty(custom) ? joinpath(@__DIR__, "runs", "3d_$(release_name)") : abspath(custom)
    end

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        boundary_mode,
        StoreLog,
    }(
        SimulationName = "FreeHeave3D",
        SaveLocation = save_location,
        SimulationTime = sim_duration,
        OutputTimes = min(0.01, sim_duration),
        OutputVariables = ["Type", "Velocity", "Pressure"],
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

    SimViscosity = Laminar(ν₀ = 1e-6)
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
    state_file = joinpath(SimMetaData.SaveLocation, "FreeHeave3D_SingleVTKHDFStateFile.py")
    reference_path = joinpath(@__DIR__, "reference", release.file)
    if isfile(reference_path)
        records = CSV.File(joinpath(SimMetaData.SaveLocation, "FreeHeave3D_Floating.csv"))
        sim_t = Float64.(records.Time)
        sim_h = 1000.0 .* (Float64.(getproperty(records, Symbol("Center:2"))) .- equilibrium_center_z)
        history_csv = joinpath(SimMetaData.SaveLocation, "$(release_name).csv")
        CSV.write(history_csv, (;
            time = sim_t,
            heave_mm = sim_h,
            surge_mm = 1000 .* getproperty(records, Symbol("Center:0")),
            sway_mm = 1000 .* getproperty(records, Symbol("Center:1")),
        ))
        # pause_time matches the reference file's own pre-release delay, so keep release_time = 0.0 in the plot metadata.
        write(joinpath(SimMetaData.SaveLocation, "$(release_name).toml"), "dx = $dx\nrelease_time = 0.0\n")

        ref_t, ref_h = Float64[], Float64[]
        for line in eachline(reference_path)
            s = strip(line)
            isempty(s) && continue
            cols = parse.(Float64, split(s))
            push!(ref_t, cols[1])
            push!(ref_h, cols[2])
        end
        keep = findall(t -> ref_t[1] <= t <= ref_t[end], sim_t)
        if !isempty(keep)
            sq = 0.0
            for idx in keep
                t = sim_t[idx]
                j = clamp(searchsortedlast(ref_t, t), 1, length(ref_t) - 1)
                w = (t - ref_t[j]) / (ref_t[j + 1] - ref_t[j])
                h_exp = (1.0 - w) * ref_h[j] + w * ref_h[j + 1]
                sq += (sim_h[idx] - h_exp)^2
            end
            rmse_mm = sqrt(sq / length(keep))
            println("\n=== SPHERIC Test 14 3D ($(release_name), $(nameof(boundary_mode)), dx = $(dx) m) ===")
            println("  Heave RMSE vs experiment = $(round(rmse_mm; digits = 2)) mm")
        end

        py_path(p) = repr(replace(abspath(p), '\\' => '/'))
        state_file = joinpath(SimMetaData.SaveLocation, "FreeHeave_Comparison.py")
        write(state_file, """
from pathlib import Path
from types import SimpleNamespace
import runpy

args = SimpleNamespace(
    particles=Path($(py_path(joinpath(SimMetaData.SaveLocation, "FreeHeave3D.vtkhdf")))),
    history=Path($(py_path(history_csv))),
    reference=Path($(py_path(reference_path))),
    state=Path($(py_path(joinpath(SimMetaData.SaveLocation, "FreeHeave_Comparison.pvsm")))),
    screenshot=Path($(py_path(joinpath(SimMetaData.SaveLocation, "FreeHeave_Comparison.png")))),
    title=$(repr("$(release.title) | full 3D | $(nameof(boundary_mode))")),
    layout="stacked",
    planar=False,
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
    elseif isfile(reference_path)
        pvpython = Sys.which("pvpython")
        pvpython !== nothing && run(`$pvpython --force-offscreen-rendering $state_file`)
    end

    return SimParticles
end
