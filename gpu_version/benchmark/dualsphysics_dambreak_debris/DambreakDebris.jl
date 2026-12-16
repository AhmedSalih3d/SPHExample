using SPHExampleGPU
using StaticArrays
using StructArrays
using Printf

# DualSPHysics v6.0 benchmark 08_DambreakDebris:
# 3D dam-break flow released by a vertical lifting gate (vz = 0.11 m/s for 1.5 s)
# sweeping 3 floating PVC debris boxes (mass = 0.025 kg each, FtPause = 0.6 s)
# past a building obstacle.
#
# Coarse resolution dp = 0.015 m (78,455 particles, T = 1.11 s)
# matching DualSPHysics v6.0 particle-for-particle from GenCase VTKs.

const DSPH_DIR = get(ENV, "DSPH_DAMBREAK_DEBRIS_DIR",
    raw"C:\DualSPHysics_v6.0.0\DualSPHysics_v6.0\examples\benchmarks\08_DambreakDebris\DambreakDebris_dp015_out")
const OUT_DIR = joinpath(@__DIR__, "DambreakDebris_Results")

const DP = 0.015
const RHO0 = 998.0
const H_VAL = 1.3 * sqrt(3.0) * DP
const C0 = 37.5851
const T_END = 1.11
const T_OUT = 0.01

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

function run_dambreak_debris()
    fluid_pts, _ = read_dsph_vtk(joinpath(DSPH_DIR, "DambreakDebris_Fluid.vtk"))
    bound_pts, bound_mk = read_dsph_vtk(joinpath(DSPH_DIR, "DambreakDebris_Bound.vtk"))

    gate_pts = [bound_pts[i] for i in eachindex(bound_pts) if bound_mk[i] == 11]
    box1_pts = [bound_pts[i] for i in eachindex(bound_pts) if bound_mk[i] == 71]
    box2_pts = [bound_pts[i] for i in eachindex(bound_pts) if bound_mk[i] == 72]
    box3_pts = [bound_pts[i] for i in eachindex(bound_pts) if bound_mk[i] == 73]
    fixed_pts = [bound_pts[i] for i in eachindex(bound_pts) if !(bound_mk[i] in (11, 71, 72, 73))]

    @printf("3D Dam-Break Debris (DualSPHysics 08_DambreakDebris, dp=%.4f m):\n", DP)
    @printf("  particles: %d fluid + %d fixed + %d gate + (%d+%d+%d) floating = %d total\n",
        length(fluid_pts), length(fixed_pts), length(gate_pts),
        length(box1_pts), length(box2_pts), length(box3_pts),
        length(fluid_pts) + length(bound_pts))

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

    mass_bound = RHO0 * DP^3
    rel_weight = Float32(0.025 / (length(box1_pts) * mass_bound))

    gate_motion = MotionDetails{3, Float32}(
        Velocity = 0.11f0,
        StartTime = 0.0f0,
        Duration = 1.5f0,
        Direction = SVector{3, Float32}(0.0f0, 0.0f0, 1.0f0),
    )

    geoms = [
        SPHGeometry{3, Float32}(
            Particles = particle_struct_array(fixed_pts, SimConstants.ρ₀),
            GroupMarker = 1,
            Type = Fixed,
            Motion = nothing,
        ),
        SPHGeometry{3, Float32}(
            Particles = particle_struct_array(gate_pts, SimConstants.ρ₀),
            GroupMarker = 2,
            Type = Moving,
            Motion = gate_motion,
        ),
        SPHGeometry{3, Float32}(
            Particles = particle_struct_array(box1_pts, SimConstants.ρ₀),
            GroupMarker = 3,
            Type = Floating,
            Motion = nothing,
            Floating = FloatingDetails{Float32}(; RelativeWeight = rel_weight, PauseTime = 0.6f0),
        ),
        SPHGeometry{3, Float32}(
            Particles = particle_struct_array(box2_pts, SimConstants.ρ₀),
            GroupMarker = 4,
            Type = Floating,
            Motion = nothing,
            Floating = FloatingDetails{Float32}(; RelativeWeight = rel_weight, PauseTime = 0.6f0),
        ),
        SPHGeometry{3, Float32}(
            Particles = particle_struct_array(box3_pts, SimConstants.ρ₀),
            GroupMarker = 5,
            Type = Floating,
            Motion = nothing,
            Floating = FloatingDetails{Float32}(; RelativeWeight = rel_weight, PauseTime = 0.6f0),
        ),
        SPHGeometry{3, Float32}(
            Particles = particle_struct_array(fluid_pts, SimConstants.ρ₀),
            GroupMarker = 6,
            Type = Fluid,
            Motion = nothing,
        ),
    ]

    rm(OUT_DIR; force = true, recursive = true)
    mkpath(OUT_DIR)

    meta = SimulationMetaData{3, Float32, ConsistentShifting, NoKernelOutput, NoMDBC, NoLog}(
        SimulationName = "DambreakDebris",
        SaveLocation = OUT_DIR,
        OutputTimes = collect(T_OUT:T_OUT:T_END),
        SimulationTime = T_END,
        VisualizeInParaview = false,
        ExportSingleVTKHDF = true,
        ExportGridCells = false,
        OpenLogFile = false,
        GPUCompactBuffers = true,
    )

    SimTimeStepping = SymplecticTimeStepping()
    meta.TimeSteppingMode = SimTimeStepping
    SimParticles = AllocateDataStructures(geoms, meta)
    SimLogger = SimulationLogger(OUT_DIR)

    t0 = time()
    RunSimulation(
        SimGeometry = geoms,
        SimMetaData = meta,
        SimConstants = SimConstants,
        SimKernel = SimKernel,
        SimParticles = SimParticles,
        SimLogger = SimLogger,
        SimViscosity = LaminarSPS(ν = 1.0e-6),
        SimDensityDiffusion = FourtakasDensityDiffusion(; full = true),
        SimTimeStepping = SimTimeStepping,
    )
    elapsed = time() - t0
    @printf("SPHExampleGPU DambreakDebris elapsed: %.2f s\n", elapsed)
    return elapsed
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_dambreak_debris()
end
