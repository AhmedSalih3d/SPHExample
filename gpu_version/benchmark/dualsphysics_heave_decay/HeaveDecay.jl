using SPHExampleGPU
using StaticArrays
using StructArrays
using Printf

# DualSPHysics v6.0 benchmark 07_HeaveDecay:
# 3D free heave decay of a cylindrical floating buoy (radius = 0.15 m,
# mass = 9.75 kg, initial vertical offset = +0.076 m, expected period = 0.90 s)
# in a 2.4 m x 2.4 m x 0.975 m tank with a perimeter DampingBox.
#
# Coarse resolution dp = radius / 4 = 0.0375 m (181,818 particles, T = 1.1475 s)
# matching DualSPHysics v6.0 particle-for-particle from GenCase VTKs.

const DSPH_DIR = get(ENV, "DSPH_HEAVE_DECAY_DIR",
    raw"C:\DualSPHysics_v6.0.0\DualSPHysics_v6.0\examples\benchmarks\07_HeaveDecay\HeaveDecay_dp0375_out")
const OUT_DIR = joinpath(@__DIR__, "HeaveDecay_Results")

const DP = 0.0375
const RHO0 = 999.0
const H_VAL = 1.5 * sqrt(3.0) * DP
const C0 = 90.97904875471227
const T_END = 1.1475
const T_OUT = 0.0225

function read_dsph_vtk(path::AbstractString)
    open(path, "r") do io
        n_pts = 0
        while !eof(io)
            line = strip(readline(io))
            if startswith(line, "POINTS ")
                n_pts = parse(Int, split(line)[2])
                break
            end
        end
        n_pts > 0 || error("No POINTS found in $path")
        raw = Vector{Float32}(undef, 3 * n_pts)
        read!(io, raw)
        @. raw = ntoh(raw)
        pts = [SVector{3, Float64}(raw[3i - 2], raw[3i - 1], raw[3i]) for i in 1:n_pts]

        mk = zeros(Int, n_pts)
        while !eof(io)
            line = strip(readline(io))
            if startswith(line, "FIELD FieldData")
                n_fields = parse(Int, split(line)[3])
                for _ in 1:n_fields
                    hdr = ""
                    while !eof(io) && isempty(hdr)
                        hdr = strip(readline(io))
                    end
                    parts = split(hdr)
                    fname = parts[1]
                    ncomp = parse(Int, parts[2])
                    ntup = parse(Int, parts[3])
                    dtype = parts[4]
                    count = ncomp * ntup
                    if dtype == "float"
                        buf = Vector{Float32}(undef, count)
                        read!(io, buf)
                    elseif dtype == "unsigned_int"
                        buf = Vector{UInt32}(undef, count)
                        read!(io, buf)
                    elseif dtype == "int"
                        buf = Vector{Int32}(undef, count)
                        read!(io, buf)
                    elseif dtype == "unsigned_char"
                        buf = Vector{UInt8}(undef, count)
                        read!(io, buf)
                        if fname == "Mk"
                            mk = Int.(buf)
                        end
                    elseif dtype == "short"
                        buf = Vector{Int16}(undef, count)
                        read!(io, buf)
                        if fname == "Mk"
                            mk = Int.(ntoh.(buf))
                        end
                    elseif dtype == "unsigned_short"
                        buf = Vector{UInt16}(undef, count)
                        read!(io, buf)
                        if fname == "Mk"
                            mk = Int.(ntoh.(buf))
                        end
                    else
                        error("Unsupported VTK FIELD dtype: $dtype ($fname)")
                    end
                end
                break
            end
        end
        return pts, mk
    end
end

function particle_struct_array(pts::Vector{SVector{3, Float64}}, rho0::Float32)
    return StructArray((
        Position = [SVector{3, Float32}(p) for p in pts],
        Density = fill(rho0, length(pts)),
    ))
end

function run_heave_decay()
    fluid_pts, _ = read_dsph_vtk(joinpath(DSPH_DIR, "HeaveDecay_Fluid.vtk"))
    bound_pts, bound_mk = read_dsph_vtk(joinpath(DSPH_DIR, "HeaveDecay_Bound.vtk"))

    fixed_pts = [bound_pts[i] for i in eachindex(bound_pts) if bound_mk[i] == 10]
    float_pts = [bound_pts[i] for i in eachindex(bound_pts) if bound_mk[i] == 60]

    @printf("3D Heave Decay (DualSPHysics 07_HeaveDecay, dp=%.4f m):\n", DP)
    @printf("  particles: %d fluid + %d fixed + %d floating = %d total\n",
        length(fluid_pts), length(fixed_pts), length(float_pts),
        length(fluid_pts) + length(fixed_pts) + length(float_pts))

    SimConstants = SimulationConstants{Float32}(
        3;
        dx = DP,
        ρ₀ = RHO0,
        c₀ = C0,
        γ = 7.0,
        g = 9.81,
        CFL = 0.2,
        δᵩ = 0.1,
    )
    SimKernel = SPHKernelInstance{3, Float32}(WendlandC2(); h = Float32(H_VAL))

    # Floating buoy: massbody = 9.75 kg, center = (0, 0, 0.09), pure Z heave
    mass_bound = RHO0 * DP^3
    rel_weight = Float32(9.75 / (length(float_pts) * mass_bound))
    constraints = FloatingConstraints{3, Float32}(;
        TranslationLocks = (true, true, false),
        RotationLocks = (true, true, true),
    )

    geoms = [
        SPHGeometry{3, Float32}(
            Particles = particle_struct_array(fixed_pts, SimConstants.ρ₀),
            GroupMarker = 1,
            Type = Fixed,
            Motion = nothing,
        ),
        SPHGeometry{3, Float32}(
            Particles = particle_struct_array(float_pts, SimConstants.ρ₀),
            GroupMarker = 2,
            Type = Floating,
            Motion = nothing,
            Floating = FloatingDetails{Float32}(;
                RelativeWeight = rel_weight,
                Center = SVector{3, Float32}(0.0f0, 0.0f0, 0.09f0),
                Constraints = constraints,
            ),
        ),
        SPHGeometry{3, Float32}(
            Particles = particle_struct_array(fluid_pts, SimConstants.ρ₀),
            GroupMarker = 3,
            Type = Fluid,
            Motion = nothing,
        ),
    ]

    damping = DampingBox(
        (SVector(-0.8, -0.8, -0.6), SVector(0.8, 0.8, 0.5)),
        (SVector(-1.2, -1.2, -0.975), SVector(1.2, 1.2, 0.5));
        overlimit = 0.1,
        rate = 10.0,
        directions = (:bottom, :left, :right, :front, :back),
    )

    solver_preset = lowercase(strip(get(ENV, "SPH_SOLVER_PRESET", "")))
    use_isph = solver_preset == "isph"
    use_salih_cp = solver_preset == "wcsph_salih"
    out_dir = let raw = strip(get(ENV, "SPH_OUTPUT_DIR", ""))
        isempty(raw) ? OUT_DIR : abspath(raw)
    end
    t_end = let raw = strip(get(ENV, "SPH_DURATION", ""))
        isempty(raw) ? T_END : parse(Float64, raw)
    end
    output_times = collect(T_OUT:T_OUT:t_end)
    isempty(output_times) && push!(output_times, t_end)

    rm(out_dir; force = true, recursive = true)
    mkpath(out_dir)

    SMode = (use_isph || use_salih_cp) ? NoShifting : ConsistentShifting
    BMode = use_salih_cp ? SalihBC : NoMDBC

    meta = SimulationMetaData{3, Float32, SMode, NoKernelOutput, BMode, NoLog}(
        SimulationName = "HeaveDecay",
        SaveLocation = out_dir,
        OutputTimes = output_times,
        SimulationTime = t_end,
        VisualizeInParaview = false,
        ExportSingleVTKHDF = true,
        ExportGridCells = false,
        OpenLogFile = false,
        GPUCompactBuffers = true,
        GPUCacheInteractionFields = false,
        GPUBoundaryForces = !use_salih_cp,
        GPUFuseCorrector = use_salih_cp,
        GPUTensileInstabilityControl = false,
        GPURebuildSkin = use_isph ? 0.04 : 0.0,
    )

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
    meta.TimeSteppingMode = SimTimeStepping
    SimConservativePressure = use_salih_cp ? ConservativePressure(;
        iterations = 2, solve_every = 2, free_surface_threshold = 0.85, max_correction_ratio = 0.5,
        apply_to_density = false, bulk_viscosity = 0.15,
        regularization = 0.005, regularization_radius = 0.85, regularization_damping = 0.25,
        conservative_viscosity = 0.0, salih_consistent_operators = true,
        velocity_filter = 0.05, edge_weight = :linear2,
    ) : nothing
    SimParticles = AllocateDataStructures(geoms, meta)
    SimLogger = SimulationLogger(out_dir)

    t0 = time()
    RunSimulation(
        SimGeometry = geoms,
        SimMetaData = meta,
        SimConstants = SimConstants,
        SimKernel = SimKernel,
        SimParticles = SimParticles,
        SimLogger = SimLogger,
        SimViscosity = LaminarSPS(ν = 1.0e-6),
        SimDensityDiffusion = use_isph ? ZeroDensityDiffusion() : FourtakasDensityDiffusion(; full = true),
        SimTimeStepping = SimTimeStepping,
        SimConservativePressure = SimConservativePressure,
        SimDamping = damping,
    )
    elapsed = time() - t0
    @printf("SPHExampleGPU HeaveDecay elapsed: %.2f s\n", elapsed)
    return elapsed
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_heave_decay()
end
