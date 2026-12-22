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
const DSPH_OUT_DIR = raw"C:\DualSPHysics_v6.0.0\DualSPHysics_v6.0\examples\benchmarks\06_MooredBox\MooredBox_dp06_out"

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
    _h = nextline(); _t = nextline(); fmt = uppercase(nextline()); _d = nextline()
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
            n = parse(Int, toks[2]); dtype = lowercase(toks[3])
            T = dtype == "double" ? Float64 : Float32
            nb = 3 * n * sizeof(T)
            raw = reinterpret(T, data[pos:(pos + nb - 1)]); pos += nb
            points = [SVector{3, Float64}(ntoh(raw[3i - 2]), ntoh(raw[3i - 1]), ntoh(raw[3i])) for i in 1:n]
        elseif key == "VERTICES" || key == "LINES" || key == "POLYGONS"
            pos += parse(Int, toks[3]) * 4
        elseif key == "SCALARS"
            name = toks[2]; dtype = lowercase(toks[3]); _ = nextline(); n = length(points)
            if dtype == "float"
                raw = reinterpret(Float32, data[pos:(pos + 4n - 1)]); pos += 4n
                vals = [Float64(ntoh(v)) for v in raw]
            elseif dtype == "double"
                raw = reinterpret(Float64, data[pos:(pos + 8n - 1)]); pos += 8n
                vals = [ntoh(v) for v in raw]
            elseif dtype == "unsigned_short"
                raw = reinterpret(UInt16, data[pos:(pos + 2n - 1)]); pos += 2n
                vals = [Int32(ntoh(v)) for v in raw]
            elseif dtype == "int" || dtype == "unsigned_int"
                raw = reinterpret(Int32, data[pos:(pos + 4n - 1)]); pos += 4n
                vals = [Int32(ntoh(v)) for v in raw]
            else
                vals = [Int32(data[pos + i - 1]) for i in 1:n]; pos += n
            end
            name == "Mk" && (mk = Int32.(vals))
            name == "Rhop" && (rhop = Float64.(vals))
        elseif key == "FIELD"
            n_arrays = parse(Int, toks[3])
            for _ in 1:n_arrays
                arr_line = ""
                while isempty(arr_line) && pos <= length(data)
                    arr_line = nextline()
                end
                atoks = split(arr_line)
                aname = atoks[1]; total = parse(Int, atoks[2]) * parse(Int, atoks[3]); dtype = lowercase(atoks[4])
                if dtype == "float"
                    raw = reinterpret(Float32, data[pos:(pos + 4total - 1)]); pos += 4total
                    aname == "Rhop" && (rhop = [Float64(ntoh(v)) for v in raw])
                elseif dtype == "double"
                    raw = reinterpret(Float64, data[pos:(pos + 8total - 1)]); pos += 8total
                    aname == "Rhop" && (rhop = [ntoh(v) for v in raw])
                elseif dtype == "unsigned_short" || dtype == "short"
                    raw = reinterpret(UInt16, data[pos:(pos + 2total - 1)]); pos += 2total
                    aname == "Mk" && (mk = [Int32(ntoh(v)) for v in raw])
                elseif dtype == "int" || dtype == "unsigned_int"
                    raw = reinterpret(Int32, data[pos:(pos + 4total - 1)]); pos += 4total
                    aname == "Mk" && (mk = [Int32(ntoh(v)) for v in raw])
                else
                    aname == "Mk" && (mk = [Int32(data[pos + i - 1]) for i in 1:total])
                    pos += total
                end
            end
        elseif key == "VECTORS" || key == "NORMALS"
            T = lowercase(toks[3]) == "double" ? Float64 : Float32
            pos += 3 * length(points) * sizeof(T)
        end
    end
    return (; points, mk, rhop)
end

function extract_box_motion(vtkhdf_path::String)
    times = Float64[]; cx = Float64[]; cz = Float64[]
    h5open(vtkhdf_path, "r") do f
        root = haskey(f["VTKHDF"], "Particles") ? f["VTKHDF"]["Particles"] : f["VTKHDF"]
        step_values = read(root["Steps"]["Values"])
        point_offsets = read(root["Steps"]["PointOffsets"])
        n_pts = read(root["NumberOfPoints"])
        all_pts = read(root["Points"])
        all_gm = read(root["PointData"]["GroupMarker"])
        for s in eachindex(step_values)
            i0 = Int(point_offsets[s]) + 1
            i1 = i0 + Int(n_pts[s]) - 1
            sx = 0.0; sz = 0.0; cnt = 0
            for i in i0:i1
                all_gm[i] == 3 || continue
                sx += Float64(all_pts[1, i])
                sz += Float64(all_pts[3, i])
                cnt += 1
            end
            push!(times, Float64(step_values[s]))
            push!(cx, cnt > 0 ? sx / cnt : 0.0)
            push!(cz, cnt > 0 ? sz / cnt : 0.0)
        end
    end
    return DataFrame(time = times, center_x = cx, center_z = cz)
end

function run_moored_box()
    mkpath(OUTPUT_DIR)
    Dimensions = 3
    FloatType = Float32

    dp = 0.0625
    h = 1.3 * sqrt(3.0) * dp
    depth = 0.50
    wave_height = 0.12
    wave_period = 1.60
    T_end = 4.0 * wave_period
    dt_out = wave_period / 20.0
    g = 9.81
    rho0 = 999.0
    c0 = 38.360136

    fluid_vtk = read_dsph_vtk(joinpath(DSPH_OUT_DIR, "MooredBox_Fluid.vtk"))
    bound_vtk = read_dsph_vtk(joinpath(DSPH_OUT_DIR, "MooredBox_Bound.vtk"))

    fixed_pos = SVector{3, Float64}[]
    piston_pos = SVector{3, Float64}[]
    float_pos = SVector{3, Float64}[]
    for i in eachindex(bound_vtk.points)
        m = bound_vtk.mk[i]
        if m == 20
            push!(piston_pos, bound_vtk.points[i])
        elseif m == 60
            push!(float_pos, bound_vtk.points[i])
        else
            push!(fixed_pos, bound_vtk.points[i])
        end
    end

    @printf("3D Moored Box benchmark (DualSPHysics 06_MooredBox, dp=%.4f m):\n", dp)
    @printf("  h = %.5f m, c0 = %.2f m/s, T_end = %.2f s\n", h, c0, T_end)
    @printf("  particles: %d fluid + %d fixed + %d piston + %d floating = %d total\n",
        length(fluid_vtk.points), length(fixed_pos), length(piston_pos), length(float_pos),
        length(fluid_vtk.points) + length(fixed_pos) + length(piston_pos) + length(float_pos))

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
        GroupMarker = 2,
        Type = Moving,
        Motion = nothing,
    )

    # 4 mooring lines modeled with LinearSpring from fairleads to seabed anchors
    springs = (
        LinearSpring{3, FloatType}(Anchor = (-1.385, -0.423, -0.50), Attachment = (-0.10, -0.10, -0.073), Stiffness = 20.0, Damping = 0.5, RestLength = 1.45),
        LinearSpring{3, FloatType}(Anchor = (-1.385,  0.423, -0.50), Attachment = (-0.10,  0.10, -0.073), Stiffness = 20.0, Damping = 0.5, RestLength = 1.45),
        LinearSpring{3, FloatType}(Anchor = ( 1.385, -0.423, -0.50), Attachment = ( 0.10, -0.10, -0.073), Stiffness = 20.0, Damping = 0.5, RestLength = 1.45),
        LinearSpring{3, FloatType}(Anchor = ( 1.385,  0.423, -0.50), Attachment = ( 0.10,  0.10, -0.073), Stiffness = 20.0, Damping = 0.5, RestLength = 1.45),
    )

    MooredFloater = SPHGeometry{Dimensions, FloatType}(
        Particles = particle_struct_array(float_pos, SimConstants.ρ₀),
        GroupMarker = 3,
        Type = Floating,
        Motion = nothing,
        Floating = FloatingDetails{FloatType}(RelativeWeight = 0.5985, Springs = springs),
    )

    fluid_density = isempty(fluid_vtk.rhop) ?
        hydrostatic_density(fluid_vtk.points, SimConstants; water_level = maximum(last, fluid_vtk.points)) :
        FloatType.(fluid_vtk.rhop)

    Water = SPHGeometry{Dimensions, FloatType}(
        Particles = StructArray((
            Position = [SVector{3, FloatType}(p) for p in fluid_vtk.points],
            Density = fluid_density,
        )),
        GroupMarker = 4,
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

    SimulationGeometry = [FixedBoundary, PistonBoundary, MooredFloater, Water]
    output_times = collect(dt_out:dt_out:t_end)
    isempty(output_times) && push!(output_times, t_end)

    traj = piston_wave_trajectory(;
        height = wave_height,
        period = wave_period,
        depth = depth,
        duration = t_end + 10.0 * wave_period,
        gravity = g,
        start = 0.0,
        ramp = 0.0,
        order = 2,
        direction = (1.0, 0.0, 0.0),
    )
    motion = PrescribedMotion(2; group_marker = 2, translation = traj, center = (0.0, 0.0, 0.0))
    damping = DampingZone(SVector(0.307813, 0.0, 0.0), SVector(5.25, 0.0, 0.0); overlimit = 0.0, rate = 10.0)

    BMode = use_salih_cp ? SalihBC : NoMDBC

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        BMode,
        StoreLog,
    }(
        SimulationName = "MooredBox3D",
        SaveLocation = out_dir,
        SimulationTime = t_end,
        OutputTimes = output_times,
        VisualizeInParaview = false,
        ExportSingleVTKHDF = true,
        ExportGridCells = false,
        OpenLogFile = false,
        GPUCacheInteractionFields = false,
        GPUBoundaryForces = !use_salih_cp,
        GPUFuseCorrector = use_salih_cp,
        GPUTensileInstabilityControl = false,
        GPURebuildSkin = use_isph ? 0.04 : 0.0,
    )

    SimViscosity = Laminar(1e-6)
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
        SimDamping = damping,
    )
    elapsed = time() - t0
    @printf("SPHExampleGPU MooredBox3D finished in %.2f s\n", elapsed)

    vtkhdf = joinpath(out_dir, "MooredBox3D.vtkhdf")
    df = extract_box_motion(vtkhdf)
    CSV.write(joinpath(out_dir, "sph_moored_box_motion.csv"), df)
    return elapsed
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_moored_box()
end
