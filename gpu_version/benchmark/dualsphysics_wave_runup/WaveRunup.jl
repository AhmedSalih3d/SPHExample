using Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))

using SPHExampleGPU
using StaticArrays
using StructArrays
using HDF5
using CSV
using DataFrames
using Printf
using Statistics

const CASE_DIR = @__DIR__
const OUTPUT_DIR = joinpath(CASE_DIR, "output")
const DSPH_CASE_DIR = raw"C:\DualSPHysics_v6.0.0\DualSPHysics_v6.0\examples\benchmarks\04_WaveRunup"
const DSPH_OUT_DIR = joinpath(DSPH_CASE_DIR, "WaveRunup_nY12_out")

function read_dsph_vtk(path::String)
    data = read(path)
    pos = 1
    function nextline()
        nl = findnext(==(UInt8('\n')), data, pos)
        nl === nothing && (nl = length(data) + 1)
        s = strip(String(data[pos:(nl - 1)]))
        pos = nl + 1
        return s
    end
    _header = nextline()
    _title = nextline()
    fmt = uppercase(nextline())
    _dataset = nextline()
    is_binary = (fmt == "BINARY")

    points = SVector{3, Float64}[]
    mk = Int32[]
    rhop = Float64[]

    while pos <= length(data)
        line = nextline()
        isempty(line) && continue
        toks = split(line)
        key = uppercase(toks[1])
        if key == "POINTS"
            n = parse(Int, toks[2])
            dtype = lowercase(toks[3])
            if is_binary
                T = dtype == "double" ? Float64 : Float32
                nb = 3 * n * sizeof(T)
                raw = reinterpret(T, data[pos:(pos + nb - 1)])
                pos += nb
                points = [SVector{3, Float64}(ntoh(raw[3i - 2]), ntoh(raw[3i - 1]), ntoh(raw[3i])) for i in 1:n]
            else
                vals = Float64[]
                while length(vals) < 3n
                    append!(vals, parse.(Float64, split(nextline())))
                end
                points = [SVector{3, Float64}(vals[3i - 2], vals[3i - 1], vals[3i]) for i in 1:n]
            end
        elseif key == "VERTICES" || key == "LINES" || key == "POLYGONS"
            n_cells = parse(Int, toks[2])
            n_vals = parse(Int, toks[3])
            if is_binary
                pos += n_vals * 4
            else
                for _ in 1:n_cells
                    nextline()
                end
            end
        elseif key == "SCALARS"
            name = toks[2]
            dtype = lowercase(toks[3])
            _lookup = nextline()
            n = length(points)
            if is_binary
                if dtype == "float"
                    nb = n * 4
                    raw = reinterpret(Float32, data[pos:(pos + nb - 1)])
                    pos += nb
                    vals = [Float64(ntoh(v)) for v in raw]
                elseif dtype == "double"
                    nb = n * 8
                    raw = reinterpret(Float64, data[pos:(pos + nb - 1)])
                    pos += nb
                    vals = [ntoh(v) for v in raw]
                elseif dtype == "unsigned_short"
                    nb = n * 2
                    raw = reinterpret(UInt16, data[pos:(pos + nb - 1)])
                    pos += nb
                    vals = [Int32(ntoh(v)) for v in raw]
                elseif dtype == "int" || dtype == "unsigned_int"
                    nb = n * 4
                    raw = reinterpret(Int32, data[pos:(pos + nb - 1)])
                    pos += nb
                    vals = [Int32(ntoh(v)) for v in raw]
                elseif dtype == "unsigned_char" || dtype == "char"
                    nb = n
                    vals = [Int32(data[pos + i - 1]) for i in 1:n]
                    pos += nb
                else
                    error("Unsupported VTK scalar type: $dtype")
                end
                if name == "Mk"
                    mk = Int32.(vals)
                elseif name == "Rhop"
                    rhop = Float64.(vals)
                end
            end
        elseif key == "FIELD"
            n_arrays = parse(Int, toks[3])
            for _ in 1:n_arrays
                arr_line = ""
                while isempty(arr_line) && pos <= length(data)
                    arr_line = nextline()
                end
                atoks = split(arr_line)
                aname = atoks[1]
                ncomp = parse(Int, atoks[2])
                ntuples = parse(Int, atoks[3])
                dtype = lowercase(atoks[4])
                total = ncomp * ntuples
                if is_binary
                    if dtype == "float"
                        nb = total * 4
                        raw = reinterpret(Float32, data[pos:(pos + nb - 1)])
                        pos += nb
                        if aname == "Rhop"
                            rhop = [Float64(ntoh(v)) for v in raw]
                        end
                    elseif dtype == "double"
                        nb = total * 8
                        raw = reinterpret(Float64, data[pos:(pos + nb - 1)])
                        pos += nb
                        if aname == "Rhop"
                            rhop = [ntoh(v) for v in raw]
                        end
                    elseif dtype == "unsigned_short" || dtype == "short"
                        nb = total * 2
                        raw = reinterpret(UInt16, data[pos:(pos + nb - 1)])
                        pos += nb
                        if aname == "Mk"
                            mk = [Int32(ntoh(v)) for v in raw]
                        end
                    elseif dtype == "int" || dtype == "unsigned_int"
                        nb = total * 4
                        raw = reinterpret(Int32, data[pos:(pos + nb - 1)])
                        pos += nb
                        if aname == "Mk"
                            mk = [Int32(ntoh(v)) for v in raw]
                        end
                    elseif dtype == "unsigned_char" || dtype == "char"
                        nb = total
                        if aname == "Mk"
                            mk = [Int32(data[pos + i - 1]) for i in 1:total]
                        end
                        pos += nb
                    end
                end
            end
        elseif key == "VECTORS" || key == "NORMALS"
            dtype = lowercase(toks[3])
            n = length(points)
            if is_binary
                T = dtype == "double" ? Float64 : Float32
                pos += 3 * n * sizeof(T)
            end
        end
    end
    return (; points, mk, rhop)
end

function load_piston_trajectory(path::String)
    times = Float64[]
    xs = Float64[]
    for line in eachline(path)
        s = strip(line)
        isempty(s) && continue
        parts = split(s)
        length(parts) >= 2 || continue
        t = tryparse(Float64, parts[1])
        x = tryparse(Float64, parts[2])
        (t === nothing || x === nothing) && continue
        if !isempty(times) && t <= times[end]
            continue
        end
        push!(times, t)
        push!(xs, x)
    end
    x0 = xs[1]
    disps = [SVector{3, Float64}(x - x0, 0.0, 0.0) for x in xs]
    return SampledTrajectory(times, disps)
end

function extract_wg_elevation(vtkhdf_path::String, x_probe::Float64, half_width::Float64, dp::Float64)
    times = Float64[]
    etas = Float64[]
    h5open(vtkhdf_path, "r") do f
        root = haskey(f["VTKHDF"], "Particles") ? f["VTKHDF"]["Particles"] : f["VTKHDF"]
        step_values = read(root["Steps"]["Values"])
        point_offsets = read(root["Steps"]["PointOffsets"])
        n_pts = read(root["NumberOfPoints"])
        all_pts = read(root["Points"])
        all_type = read(root["PointData"]["Type"])
        for s in eachindex(step_values)
            i0 = Int(point_offsets[s]) + 1
            i1 = i0 + Int(n_pts[s]) - 1
            zmax = -Inf
            for i in i0:i1
                all_type[i] == 1 || continue
                x = Float64(all_pts[1, i])
                abs(x - x_probe) <= half_width || continue
                z = Float64(all_pts[3, i])
                if z > zmax
                    zmax = z
                end
            end
            push!(times, Float64(step_values[s]))
            push!(etas, isfinite(zmax) ? zmax + 0.5 * dp : 0.0)
        end
    end
    return DataFrame(time = times, elevation_m = etas)
end

function run_wave_runup()
    mkpath(OUTPUT_DIR)
    Dimensions = 3
    FloatType = Float32
    domain_width_y = 0.37
    nY = 12
    dp = domain_width_y / nY
    h = 1.3 * sqrt(3.0) * dp
    rho0 = 999.0
    g = 9.81
    depth = round(0.25 / dp) * dp
    c0 = 20.0 * sqrt(g * depth)
    T_end = 10.0
    dt_out = 0.05

    fluid_vtk = read_dsph_vtk(joinpath(DSPH_OUT_DIR, "WaveRunup_Fluid.vtk"))
    bound_vtk = read_dsph_vtk(joinpath(DSPH_OUT_DIR, "WaveRunup_Bound.vtk"))

    fixed_pos = SVector{3, Float64}[]
    piston_pos = SVector{3, Float64}[]
    for i in eachindex(bound_vtk.points)
        if bound_vtk.mk[i] == 20
            push!(piston_pos, bound_vtk.points[i])
        else
            push!(fixed_pos, bound_vtk.points[i])
        end
    end

    @printf("3D Wave Run-up benchmark (DualSPHysics 04_WaveRunup, nY=%d):\n", nY)
    @printf("  dp = %.6f m, h = %.6f m, c0 = %.2f m/s, T_end = %.2f s\n", dp, h, c0, T_end)
    @printf("  particles: %d fluid + %d fixed + %d piston = %d total\n",
        length(fluid_vtk.points), length(fixed_pos), length(piston_pos),
        length(fluid_vtk.points) + length(fixed_pos) + length(piston_pos))

    traj = load_piston_trajectory(joinpath(DSPH_CASE_DIR, "mov_piston.dat"))
    motion = PrescribedMotion(20; group_marker = 20, translation = traj, center = (0.0, 0.0, 0.0))

    SimConstants = SimulationConstants{FloatType}(
        Dimensions;
        dx = dp,
        ρ₀ = rho0,
        c₀ = c0,
        γ = 7.0,
        g = g,
        CFL = 0.2,
        δᵩ = 0.1,
    )
    SimKernel = SPHKernelInstance{Dimensions, FloatType}(WendlandC2(); h = FloatType(h))

    FixedBoundary = SPHGeometry{Dimensions, FloatType}(
        Particles = particle_struct_array(fixed_pos, SimConstants.ρ₀),
        GroupMarker = 1,
        Type = Fixed,
        Motion = nothing,
    )

    PistonBoundary = SPHGeometry{Dimensions, FloatType}(
        Particles = particle_struct_array(piston_pos, SimConstants.ρ₀),
        GroupMarker = 20,
        Type = Moving,
        Motion = nothing,
    )

    fluid_density = isempty(fluid_vtk.rhop) ?
        hydrostatic_density(fluid_vtk.points, SimConstants; water_level = maximum(last, fluid_vtk.points)) :
        FloatType.(fluid_vtk.rhop)

    Water = SPHGeometry{Dimensions, FloatType}(
        Particles = StructArray((
            Position = [SVector{3, FloatType}(p) for p in fluid_vtk.points],
            Density = fluid_density,
        )),
        GroupMarker = 2,
        Type = Fluid,
        Motion = nothing,
    )

    solver_preset = lowercase(strip(get(ENV, "SPH_SOLVER_PRESET", "")))
    use_isph = solver_preset == "isph"
    use_salih_cp = solver_preset == "wcsph_salih"
    out_dir = let raw = strip(get(ENV, "SPH_OUTPUT_DIR", ""))
        isempty(raw) ? OUTPUT_DIR : abspath(raw)
    end
    t_end = let raw = strip(get(ENV, "SPH_DURATION", ""))
        isempty(raw) ? T_end : parse(Float64, raw)
    end
    SimulationGeometry = [FixedBoundary, PistonBoundary, Water]
    output_times = collect(dt_out:dt_out:t_end)
    isempty(output_times) && push!(output_times, t_end)

    shift_mode = (use_isph || use_salih_cp) ? NoShifting :
        typeof(ConsistentShifting(0.5; strength = 0.75, repulsion = 0.0, free_surface = true, corrected_pressure = false, ale = :ricci))
    BMode = use_salih_cp ? SalihBC : NoMDBC
    use_divclean = !use_isph && !use_salih_cp && get(ENV, "SPH_DIVCLEAN", "1") != "0"

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        shift_mode,
        NoKernelOutput,
        BMode,
        StoreLog,
    }(
        SimulationName = "WaveRunup3D",
        SaveLocation = out_dir,
        SimulationTime = t_end,
        OutputTimes = output_times,
        VisualizeInParaview = false,
        ExportSingleVTKHDF = true,
        ExportGridCells = false,
        OpenLogFile = false,
        Periodicity = PeriodicBoundary{3, FloatType}(2; min = -domain_width_y / 2, max = domain_width_y / 2),
        GPUPeriodicImages = false,
        GPUCacheInteractionFields = false,
        GPUBoundaryForces = !use_salih_cp,
        GPUFuseCorrector = use_salih_cp,
        GPUTensileInstabilityControl = false,
        GPURebuildSkin = use_isph ? 0.04 : 0.0,
    )

    SimViscosity = LaminarSPS(ν = 1e-6)
    SimDensityDiffusion = use_isph ? ZeroDensityDiffusion() : FourtakasDensityDiffusion(; full = true)
    SimTimeStepping = use_isph ?
        ISPHTimeStepping(
            rtol = 2e-3, maxiter = 120,
            free_surface = true, free_surface_detection = :geometric,
            density_invariant = true,
            boundary_pressure_bc = :adami,
            preconditioner = :jacobi,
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

    t0 = time()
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
        SimConservativePressure = SimConservativePressure,
        SimMotion = MotionSystem((motion,)),
        SimDivergenceCleaning = use_divclean ? DivergenceCleaning(; kappa = 20.0, courant = 0.2, gradient = :symmetric) : nothing,
    )
    elapsed = time() - t0
    @printf("SPHExampleGPU WaveRunup3D finished in %.2f s\n", elapsed)

    vtkhdf = joinpath(out_dir, "WaveRunup3D.vtkhdf")
    df = extract_wg_elevation(vtkhdf, -2.75, 1.5 * dp, dp)
    CSV.write(joinpath(out_dir, "sph_wg2_elevation.csv"), df)
    return elapsed
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_wave_runup()
end
