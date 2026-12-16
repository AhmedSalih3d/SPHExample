# DualSPHysics 2D Dam Break benchmark (Koshizuka & Oka, 1996).
# Mirrors https://dualsphysics.github.io/docs/benchmarks/dambreak_2d/
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/benchmark/dualsphysics_dambreak_2d/Dambreak2D.jl
#
# Optional environment variables:
#     SPH_DP=0.01                   Particle spacing [m] (default 0.01)
#     SPH_DURATION=1.5              Simulation duration [s] (default 1.5)
#     SPH_OPEN_PARAVIEW=false       Open ParaView after run (default false)
#     DUALSPHYSICS_CSV=...          Path to DualSPHysics GaugesSWL_Swl_z003.csv for comparison
using SPHExampleGPU
using Printf
using Statistics: mean

# ==============================================================================
# Physics / Experimental-Match Toggle
#   :dualsphysics_xml -> Matches DualSPHysics v6.0 Dambreak2D_Def.xml
#                        (ArtVisco alpha = 1e-6*8/(h*c0) ~ 4.92e-6, SimpleMDBC).
#                        Agrees with DualSPHysics v6.0 to ~1 Dp (RMSE = 0.0106 m);
#                        EXP RMSE = 0.2558 m.
#   :laminar_sps      -> Physical water viscosity + SPS eddy viscosity
#                        (LaminarSPS(ν₀ = 1e-6), SimpleMDBC).
#                        EXP RMSE = 0.2480 m.
#   :standard_visco   -> Standard WCSPH violent-flow viscosity + no-slip mDBC
#                        (ArtificialViscosity(α = 0.01), UpdatedMDBCNoPenetration).
#                        Adds realistic floor shear drag; EXP RMSE = 0.2144 m.
#   :isph             -> Matrix-free GPU ISPH (free_surface = true, Adami wall BC,
#                        Laminar(ν₀ = 1e-6), ZeroDensityDiffusion, NoMDBC).
# Override via environment variable SPH_PHYSICS_PRESET.
# ==============================================================================
const PHYSICS_PRESET = Symbol(get(ENV, "SPH_PHYSICS_PRESET", "isph")) #dualsphysics_xml"))

function _wendland_c2_2d(r::Float64, h::Float64)
    q = r / h
    q >= 2.0 && return 0.0
    α = 7.0 / (4.0 * pi * h^2)
    t = 1.0 - 0.5 * q
    return α * (t * t * t * t) * (2.0 * q + 1.0)
end

function _compute_swl_x(
    fluid_x::AbstractVector{<:Real},
    fluid_z::AbstractVector{<:Real},
    xs::AbstractVector{Float64},
    z_gauge::Float64,
    h::Float64,
    dp::Float64;
    threshold::Float64 = 0.5,
)
    H = 2.0 * h
    H2 = H * H
    vol = dp * dp

    # Filter fluid particles within vertical support of the gauge line
    near_x = Float64[]
    near_dz2 = Float64[]
    @inbounds for i in eachindex(fluid_x, fluid_z)
        dz = Float64(fluid_z[i]) - z_gauge
        if abs(dz) < H
            push!(near_x, Float64(fluid_x[i]))
            push!(near_dz2, dz * dz)
        end
    end
    isempty(near_x) && return NaN

    npts = length(xs)
    vals = Vector{Float64}(undef, npts)
    @inbounds for k in 1:npts
        xk = xs[k]
        s = 0.0
        for i in eachindex(near_x)
            dx = xk - near_x[i]
            r2 = dx * dx + near_dz2[i]
            if r2 < H2
                s += vol * _wendland_c2_2d(sqrt(r2), h)
            end
        end
        vals[k] = s
    end

    # Find the rightmost crossing where fluid volume fraction drops below threshold
    for k in (npts - 1):-1:1
        if vals[k] >= threshold && vals[k + 1] < threshold
            denom = vals[k] - vals[k + 1]
            frac = denom > 0.0 ? (vals[k] - threshold) / denom : 0.0
            return xs[k] + frac * (xs[k + 1] - xs[k])
        end
    end
    # Fallback: if fluid reaches the end of the line
    idx = findlast(>=(threshold), vals)
    return idx === nothing ? NaN : xs[idx]
end

function _load_exp_data(path::AbstractString)
    times = Float64[]
    xs = Float64[]
    open(path, "r") do io
        for line in eachline(io)
            s = strip(line)
            isempty(s) && continue
            parts = split(s)
            length(parts) >= 2 || continue
            t = tryparse(Float64, parts[1])
            x = tryparse(Float64, parts[2])
            if t !== nothing && x !== nothing
                push!(times, t)
                push!(xs, x)
            end
        end
    end
    return times, xs
end

function _load_dualsphysics_swl_csv(path::AbstractString)
    times = Float64[]
    swlx = Float64[]
    open(path, "r") do io
        for line in eachline(io)
            s = strip(line)
            (isempty(s) || startswith(s, "#")) && continue
            parts = split(s, ';')
            if length(parts) < 2
                parts = split(s, ',')
            end
            length(parts) >= 2 || continue
            t = tryparse(Float64, strip(parts[1]))
            x = tryparse(Float64, strip(parts[2]))
            if t !== nothing && x !== nothing
                push!(times, t)
                push!(swlx, x)
            end
        end
    end
    return times, swlx
end

function _interp1(xs::AbstractVector{Float64}, ys::AbstractVector{Float64}, xq::Float64)
    (isempty(xs) || xq < xs[1] || xq > xs[end]) && return NaN
    idx = searchsortedlast(xs, xq)
    idx == length(xs) && return ys[end]
    x0, x1 = xs[idx], xs[idx + 1]
    y0, y1 = ys[idx], ys[idx + 1]
    x1 == x0 && return y0
    return y0 + (y1 - y0) * ((xq - x0) / (x1 - x0))
end

function run_dualsphysics_dambreak_2d(;
    dp::Float64 = parse(Float64, get(ENV, "SPH_DP", "0.01")),
    duration::Float64 = parse(Float64, get(ENV, "SPH_DURATION", "1.5")),
    physics_preset::Symbol = PHYSICS_PRESET,
    mdbc_mode::AbstractString = get(
        ENV,
        "SPH_MDBC",
        physics_preset == :standard_visco ? "UpdatedMDBCNoPenetration" :
        physics_preset == :isph ? "UpdatedMDBCNoPenetration" : "SimpleMDBC",
    ),
    open_paraview::Bool = get(ENV, "SPH_OPEN_PARAVIEW", "true") == "true",
    dualsphysics_csv::AbstractString = get(
        ENV,
        "DUALSPHYSICS_CSV",
        joinpath(@__DIR__, "reference", "DualSPHysics_GaugesSWL_Swl_z003.csv"),
    ),
)
    SVector = SPHExampleGPU.SVector
    StructArray = SPHExampleGPU.StructArray
    h5open = SPHExampleGPU.ProduceHDFVTK.HDF5.h5open

    Dimensions = 2
    FloatType = Float32

    # Physical constants matching DualSPHysics Dambreak2D_Def.xml
    tank_length = 4.0
    tank_height = 3.0
    fluid_length = 1.0
    fluid_height = 2.0 * fluid_length
    ρ₀ = 999.0
    g = 9.81
    γ = 7.0
    coefsound = 20.0
    coefh = 1.3
    cfl = 0.2
    ddt_val = 0.1

    h = coefh * sqrt(2.0) * dp
    speed_system = sqrt(g * fluid_height)
    c₀ = coefsound * speed_system
    α_visco = 1e-6 * 8.0 / (h * c₀)

    SimConstants = SimulationConstants{FloatType}(
        Dimensions;
        dx = dp,
        ρ₀ = ρ₀,
        g = g,
        c₀ = c₀,
        γ = γ,
        δᵩ = ddt_val,
        CFL = cfl,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        physics_preset == :wcsph_w6_rk4_antuono ? WendlandC6() : WendlandC2();
        h = FloatType(h),
    )

    # GenCase lattice: nodes at (i * dp, j * dp).
    # Water drawn first: [0, fluid_length] x [0, fluid_height].
    # Tank drawn second: bottom | left | right with layers vdp="0,1,2,3" outwards,
    # overwriting shared nodes at x = 0 and z = 0.
    nx_tank = round(Int, tank_length / dp)
    nz_tank = round(Int, tank_height / dp)
    nx_fluid = round(Int, fluid_length / dp)
    nz_fluid = round(Int, fluid_height / dp)
    n_layers = 4

    wall_positions = SVector{2, Float64}[]
    fluid_positions = SVector{2, Float64}[]

    for j in -(n_layers - 1):nz_tank
        z = j * dp
        for i in -(n_layers - 1):(nx_tank + n_layers - 1)
            x = i * dp
            is_wall = (j <= 0) || (i <= 0) || (i >= nx_tank)
            if is_wall
                push!(wall_positions, SVector(x, z))
            elseif 1 <= i <= nx_fluid && 1 <= j <= nz_fluid
                push!(fluid_positions, SVector(x, z))
            end
        end
    end

    # mDBC hdp surface: 0.5 * dp inwards from the first boundary layer (x = 0, z = 0, x = 4.0)
    x_left_hdp = 0.5 * dp
    x_right_hdp = tank_length - 0.5 * dp
    z_floor_hdp = 0.5 * dp

    wall_ghosts = [
        2.0 * SVector(clamp(p[1], x_left_hdp, x_right_hdp), max(p[2], z_floor_hdp)) - p
        for p in wall_positions
    ]
    wall_normals = wall_ghosts .- wall_positions

    water_level = maximum(last, fluid_positions)
    fluid_density = hydrostatic_density(fluid_positions, SimConstants; water_level)

    FixedBoundary = SPHGeometry{Dimensions, FloatType}(
        Particles = particle_struct_array(
            wall_positions,
            SimConstants.ρ₀;
            GhostPoints = wall_ghosts,
            GhostNormals = wall_normals,
        ),
        GroupMarker = 1,
        Type = Fixed,
        Motion = nothing,
    )

    Water = SPHGeometry{Dimensions, FloatType}(
        Particles = StructArray((
            Position = [SVector{2, FloatType}(p) for p in fluid_positions],
            Density = fluid_density,
        )),
        GroupMarker = 2,
        Type = Fluid,
        Motion = nothing,
    )

    SimulationGeometry = [FixedBoundary, Water]

    save_dir = joinpath(@__DIR__, "runs", "dambreak2d_dp$(dp)_$(mdbc_mode)")
    output_times = collect(0.01:0.01:duration)

    BMode = if mdbc_mode == "SimpleMDBC"
        SimpleMDBC
    elseif mdbc_mode == "UpdatedMDBC"
        UpdatedMDBC
    elseif mdbc_mode == "UpdatedMDBCNoPenetration"
        UpdatedMDBCNoPenetration
    elseif mdbc_mode == "NoMDBC"
        NoMDBC
    else
        throw(ArgumentError("Unsupported SPH_MDBC=$mdbc_mode (expected SimpleMDBC, UpdatedMDBC, UpdatedMDBCNoPenetration, or NoMDBC)"))
    end

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        BMode,
        StoreLog,
    }(
        SimulationName = "Dambreak2D",
        SaveLocation = save_dir,
        SimulationTime = duration,
        OutputTimes = output_times,
        VisualizeInParaview = false,
        ExportSingleVTKHDF = true,
        ExportGridCells = false,
        OpenLogFile = false,
    )

    SimViscosity = if physics_preset == :dualsphysics_xml
        ArtificialViscosity(α = α_visco; boundary_factor = 1)
    elseif physics_preset == :laminar_sps
        LaminarSPS(ν₀ = 1e-6)
    elseif physics_preset == :standard_visco || physics_preset == :wcsph_w6_rk4_antuono
        ArtificialViscosity(α = 0.01; boundary_factor = 1)
    elseif physics_preset == :isph
        ArtificialViscosity(α = 0.02; boundary_factor = 1)
    else
        throw(ArgumentError("Unsupported physics_preset=$physics_preset (expected :dualsphysics_xml, :laminar_sps, :standard_visco, :isph, or :wcsph_w6_rk4_antuono)"))
    end
    SimDensityDiffusion = if physics_preset == :isph
        ZeroDensityDiffusion()
    elseif physics_preset == :wcsph_w6_rk4_antuono
        AntuonoDensityDiffusion()
    else
        FourtakasDensityDiffusion()
    end
    SimTimeStepping = if physics_preset == :isph
        ISPHTimeStepping(
            rtol = 1e-3,
            maxiter = 150,
            free_surface = true,
            free_surface_detection = :kernel_sum,
            free_surface_threshold = 0.90,
            density_invariant = false,
            pressure_gradient = :symmetric,
            boundary_pressure_bc = :neumann,
            shifting_strength = 0.2,
            max_shift_fraction = 0.05,
        )
    elseif physics_preset == :wcsph_w6_rk4_antuono
        RK4TimeStepping()
    else
        SymplecticTimeStepping()
    end
    SimMetaData.TimeSteppingMode = SimTimeStepping

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)

    @printf("DualSPHysics 2D Dam Break benchmark (SPHExampleGPU)\n")
    @printf("  dp = %.4f m, h = %.6f m, c0 = %.4f m/s, alpha = %.3e\n", dp, h, c₀, α_visco)
    @printf("  Fluid particles: %d, Boundary particles: %d\n", length(fluid_positions), length(wall_positions))

    t_start = time()
    try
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
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
    end
    elapsed = time() - t_start
    @printf("  Simulation completed in %.2f s\n", elapsed)

    # Extract horizontal SWL gauge at z = 0.03 m, x in [-0.05, 4.05], step 0.5 * dp
    z_gauge = 0.03
    xs_gauge = collect(-0.05:(0.5 * dp):4.05)
    vtkhdf_path = joinpath(save_dir, "Dambreak2D.vtkhdf")

    times = Float64[]
    swlx = Float64[]
    h5open(vtkhdf_path, "r") do file
        root = haskey(file, "VTKHDF/Particles") ? file["VTKHDF/Particles"] : file["VTKHDF"]
        ts = Float64.(read(root["Steps/Values"]))
        offs = read(root["Steps/PointOffsets"])
        cnts = read(root["NumberOfPoints"])
        group_ds = root["PointData/GroupMarker"]
        pts_ds = root["Points"]
        for k in eachindex(ts)
            i0 = Int(offs[k]) + 1
            i1 = i0 + Int(cnts[k]) - 1
            cols = i0:i1
            pts = pts_ds[:, cols]
            grp = group_ds[cols]
            fluid_mask = grp .== 2
            fx = @view pts[1, fluid_mask]
            fz = @view pts[2, fluid_mask]
            x_front = _compute_swl_x(fx, fz, xs_gauge, z_gauge, h, dp)
            push!(times, ts[k])
            push!(swlx, x_front)
        end
    end

    swl_csv_path = joinpath(save_dir, "GaugesSWL_Swl_z003.csv")
    open(swl_csv_path, "w") do io
        println(io, "time [s];swlx [m];swly [m];swlz [m];front_from_wall [m]")
        for i in eachindex(times)
            @printf(io, "%.6f;%.6f;0.000000;%.6f;%.6f\n", times[i], swlx[i], z_gauge, swlx[i] - x_left_hdp)
        end
    end
    @printf("  Wrote SWL gauge to %s\n", swl_csv_path)

    # Write clean CSVs for ParaView XYChartView comparison
    open(joinpath(save_dir, "front_sph.csv"), "w") do io
        println(io, "time_s,x_front_m")
        for i in eachindex(times)
            isnan(swlx[i]) && continue
            @printf(io, "%.6f,%.6f\n", times[i], swlx[i] - x_left_hdp)
        end
    end

    # Compare with Koshizuka & Oka (1996) experimental data (before right wall at x = 3.99 m)
    exp_path = joinpath(@__DIR__, "reference", "EXP_DamTipPosition.txt")
    if isfile(exp_path)
        exp_t, exp_x = _load_exp_data(exp_path)
        open(joinpath(save_dir, "front_exp.csv"), "w") do io
            println(io, "time_s,x_front_m")
            for i in eachindex(exp_t)
                @printf(io, "%.6f,%.6f\n", exp_t[i], exp_x[i])
            end
        end
        front_from_wall = swlx .- x_left_hdp
        errs = Float64[]
        println("\nComparison with Koshizuka & Oka (1996) experiment (front position from left wall):")
        @printf("  %8s  %10s  %10s  %10s\n", "time [s]", "EXP [m]", "SPH [m]", "diff [m]")
        for i in eachindex(exp_t)
            exp_x[i] <= (tank_length - dp) || continue
            sph_x = _interp1(times, front_from_wall, exp_t[i])
            diff = sph_x - exp_x[i]
            isnan(diff) || push!(errs, diff)
            @printf("  %8.4f  %10.4f  %10.4f  %+10.4f\n", exp_t[i], exp_x[i], sph_x, diff)
        end
        if !isempty(errs)
            rmse = sqrt(mean(abs2, errs))
            mae = mean(abs, errs)
            max_err = maximum(abs, errs)
            @printf("  Summary (%d points before right wall): RMSE = %.4f m, MAE = %.4f m, Max |err| = %.4f m\n",
                length(errs), rmse, mae, max_err)
        end
    end

    # Optional direct comparison with DualSPHysics GaugesSWL_Swl_z003.csv
    if isfile(dualsphysics_csv)
        ds_t, ds_swlx = _load_dualsphysics_swl_csv(dualsphysics_csv)
        if !isempty(ds_t)
            open(joinpath(save_dir, "front_dualsphysics.csv"), "w") do io
                println(io, "time_s,x_front_m")
                for i in eachindex(ds_t)
                    @printf(io, "%.6f,%.6f\n", ds_t[i], ds_swlx[i] - x_left_hdp)
                end
            end
            diffs = Float64[]
            for i in eachindex(times)
                times[i] <= 0.75 || continue
                ds_val = _interp1(ds_t, ds_swlx, times[i])
                if !isnan(ds_val) && !isnan(swlx[i])
                    push!(diffs, swlx[i] - ds_val)
                end
            end
            if !isempty(diffs)
                @printf("\nComparison with DualSPHysics (%s, t <= 0.75 s):\n", dualsphysics_csv)
                @printf("  RMSE = %.4f m, MAE = %.4f m, Max |err| = %.4f m (%d frames)\n",
                    sqrt(mean(abs2, diffs)), mean(abs, diffs), maximum(abs, diffs), length(diffs))
            end
        end
    else
        @printf("\nDualSPHysics CSV not found at %s (set DUALSPHYSICS_CSV to compare directly).\n", dualsphysics_csv)
    end

    # Generate ParaView single-VTKHDF state + configurable comparison *.pvsm and *.png
    AutoOpenParaview = SPHExampleGPU.AutoOpenParaview
    AutoOpenParaview(
        SimMetaData,
        SimConstants,
        SimMetaData.OutputVariables;
        color_variable = "Velocity",
        velocity_range = (0.0, 6.0),
        run_annotation = "DualSPHysics 2D Dam Break | $(mdbc_mode) | dp = $(dp) m",
    )

    py_path(p) = repr(replace(abspath(p), '\\' => '/'))
    default_ds_particles = "C:/DualSPHysics_v6.0.0/DualSPHysics_v6.0/examples/benchmarks/00_GettingStarted/Dambreak2D_out/particles"
    ds_particles_dir = get(ENV, "DUALSPHYSICS_PARTICLES_DIR", isdir(default_ds_particles) ? default_ds_particles : "")
    sim_state_py = joinpath(save_dir, "Dambreak2D_SingleVTKHDFStateFile.py")
    state_file = joinpath(save_dir, "Dambreak2DComparison.py")
    write(state_file, """
from pathlib import Path
from types import SimpleNamespace
import runpy

args = SimpleNamespace(
    results=Path($(py_path(save_dir))),
    output=Path($(py_path(save_dir))),
    simulation_state=Path($(py_path(sim_state_py))),
    dualsphysics_particles_dir=$(repr(replace(ds_particles_dir, '\\' => '/'))),
    z_gauge=$z_gauge,
    tank_length=$tank_length,
    tank_height=$tank_height,
    chart_t_max=0.80,
    animation_time=0.50,
)
runpy.run_path($(py_path(joinpath(@__DIR__, "paraview_dambreak_2d.py"))))["make_dambreak_2d_comparison"](args)
""")

    pvpython = Sys.which("pvpython")
    pvsm_file = joinpath(save_dir, "Dambreak2DComparison.pvsm")
    if pvpython !== nothing
        run(`$pvpython --force-offscreen-rendering $state_file`)
        isfile(pvsm_file) && (state_file = pvsm_file)
    else
        @warn "pvpython not found on PATH; run $state_file in ParaView Python shell to generate $pvsm_file."
    end

    if open_paraview
        paraview = Sys.which("paraview")
        if paraview === nothing
            @warn "paraview not found on PATH; load $state_file in ParaView."
        else
            run(`$paraview --state=$state_file`; wait = false)
        end
    end

    return (; save_dir, swl_csv_path, pvsm_file, times, swlx, elapsed)
end

# if abspath(PROGRAM_FILE) == @__FILE__
    run_dualsphysics_dambreak_2d()
# end
