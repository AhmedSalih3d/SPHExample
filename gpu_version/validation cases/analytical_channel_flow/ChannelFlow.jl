# Start-up of plane Poiseuille and Couette flow against the exact solution.
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/analytical_channel_flow/ChannelFlow.jl"
#
# Settings (environment variables; comma-separated lists run every combination):
#     SPH_FLOW=poiseuille,couette   SPH_SOLVER=wcsph,isph   SPH_RE=10   SPH_DX=0.04,0.02
#     SPH_BOUNDARY_MODE, SPH_H_OVER_DX=1.5, SPH_DISORDER=0.0, SPH_OUTPUT_DIR
using SPHExampleGPU
using Random: Xoshiro

include(joinpath(@__DIR__, "exact_solution.jl"))

"""
Shear stress at mid-channel and momentum of the two half-channels, in units of rho nu U / H and rho U H.
The friction follows from the force balance of each half: no assumption about the velocity next to the wall is needed.
"""
function half_channel(eta, u, dx)
    near = findall(y -> abs(y - 0.5) < 3dx, eta)
    y, v = eta[near] .- 0.5, u[near]
    my, mv = sum(y) / length(y), sum(v) / length(v)
    slope = sum((y .- my) .* (v .- mv)) / sum(abs2, y .- my)
    above = clamp.((eta .- 0.5) ./ dx .+ 0.5, 0, 1)
    return (; slope, lower = sum((1 .- above) .* u) * dx^2, upper = sum(above .* u) * dx^2)
end

function run_channel(; flow::Symbol, solver::Symbol, reynolds::Real, dx::Real, h_over_dx::Real = 1.5,
        boundary_mode = solver === :isph ? UpdatedMDBC : SalihBC, disorder::Real = 0.0, output_dir::AbstractString)
    flow in (:poiseuille, :couette) || throw(ArgumentError("SPH_FLOW must be poiseuille or couette"))
    solver in (:wcsph, :isph) || throw(ArgumentError("SPH_SOLVER must be wcsph or isph"))
    SVector, StructArray = SPHExampleGPU.SVector, SPHExampleGPU.StructArray
    h5open, CSV = SPHExampleGPU.ProduceHDFVTK.HDF5.h5open, SPHExampleGPU.SimulationGeometry.CSV
    D, T = 2, Float32
    # H = U = 1. The Poiseuille case at Re = 10 is DualSPHysics examples/mdbc/02_Poiseuille.
    n = round(Int, 1 / dx)
    isapprox(n * dx, 1; atol = 1e-9) || throw(ArgumentError("dx must divide 1 m"))
    nu = 1 / reynolds
    duration = 0.5 / nu
    use_isph = solver === :isph

    SimConstants = SimulationConstants{T}(D; dx, ρ₀ = 1000.0, g = 0.0, c₀ = 10.0, δᵩ = 0.1, CFL = 0.2)
    SimKernel = SPHKernelInstance{D, T}(WendlandC2(); h = T(h_over_dx * dx))
    layers = ceil(Int, Float64(SimKernel.H) / dx) + 1
    row(j) = [SVector((i + 0.5) * dx, (j + 0.5) * dx - 0.5) for i in 0:n-1]
    rng = Xoshiro(1)
    fluid = [p + disorder * dx * SVector(rand(rng) - 0.5, rand(rng) - 0.5) for j in 0:n-1 for p in row(j)]
    fluid = [SVector(mod(p[1], 1.0), p[2]) for p in fluid]

    function wall(rows, marker, type; motion = nothing)
        points = reduce(vcat, row.(rows))
        boundary_mode in (NoMDBC, SalihBC) && return SPHGeometry{D, T}(points;
            Density = SimConstants.ρ₀, GroupMarker = marker, Type = type, Motion = motion)
        ghosts = [SVector(p[1], copysign(1.0, p[2]) - p[2]) for p in points]
        particles = StructArray((; Position = points, Density = fill(SimConstants.ρ₀, length(points)),
            GhostPoints = ghosts, GhostNormals = SVector{2, T}.(ghosts .- points)))
        return SPHGeometry{D, T}(Particles = particles, GroupMarker = marker, Type = type, Motion = motion)
    end
    motion = flow === :couette ? MotionDetails{D, T}(Velocity = one(T), StartTime = zero(T), Duration = T(2duration),
        Direction = SVector{2, T}(1, 0), MoveParticles = false) : nothing
    SimulationGeometry = [
        wall(-layers:-1, 1, Fixed),
        wall(n:n+layers-1, 2, motion === nothing ? Fixed : Moving; motion),
        SPHGeometry{D, T}(fluid; Density = SimConstants.ρ₀, GroupMarker = 3, Type = Fluid),
    ]
    force = SVector(8nu, 0.0)
    SimExternalForces = flow === :couette ? nothing : ExternalForce{D, T}(3; times = [0.0, 2duration], linear_acceleration = [force, force])

    name = "$(flow)_$(solver)_$(nameof(boundary_mode))_Re$(reynolds)_dx$(dx)" * (disorder == 0 ? "" : "_disorder$(disorder)") *
        (h_over_dx == 1.5 ? "" : "_h$(h_over_dx)")
    folder = joinpath(output_dir, name)
    SimMetaData = SimulationMetaData{D, T, NoShifting, NoKernelOutput, boundary_mode, StoreLog}(
        SimulationName = "ChannelFlow", SaveLocation = folder, SimulationTime = duration, OutputTimes = duration / 200,
        OutputVariables = ["Velocity", "Pressure", "Density", "Type"], ExportSingleVTKHDF = true,
        VisualizeInParaview = false, OpenLogFile = false, Periodicity = PeriodicBoundary{D}(1; min = 0, max = 1),
        GPUFixedGrid = true, GPUGridExpansion = ((false, false), (true, true)), GPUBoundaryForces = false,
        GPUCacheInteractionFields = !use_isph)
    # Both solvers use the settings of the lid-driven cavity (SPHERIC Test 03), except for explicit
    # viscosity in ISPH and linear density diffusion in WCSPH. No setting depends on the Reynolds number.
    SimTimeStepping = use_isph ? ISPHTimeStepping(rtol = 1e-3, maxiter = 100, free_surface = false, density_invariant = false,
        boundary_pressure_bc = :neumann, preconditioner = :multigrid, shifting_strength = 0.5,
        max_shift_fraction = 0.05, pressure_incremental = true) : SymplecticTimeStepping()
    SimMetaData.TimeSteppingMode = SimTimeStepping
    SimConservativePressure = use_isph || boundary_mode !== SalihBC ? nothing : ConservativePressure(;
        iterations = 2, solve_every = 2, free_surface_threshold = 0.0, max_correction_ratio = 0.5, apply_to_density = false,
        bulk_viscosity = 0.15, shifting_pressure_coeff = 0.001, shifting_flow_coeff = 12.0, shifting_mode = :conservative_ale,
        regularization = 0.0, regularization_radius = 0.85, regularization_damping = 0.0, pressure_projection = 2.0,
        pressure_projection_every = 8, pressure_projection_iterations = 4, pressure_projection_coarse = true,
        pressure_projection_screen = 20.0, conservative_viscosity = 0.0, salih_consistent_operators = true,
        velocity_filter = 0.10, volume_conservation = 1.0)

    mkpath(folder)
    CleanUpSimulationFolder(folder)
    SimLogger = SimulationLogger(folder)
    elapsed = try
        @elapsed RunSimulation(; SimGeometry = SimulationGeometry, SimMetaData, SimConstants, SimLogger,
            SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData), SimKernel, SimViscosity = Laminar(ν₀ = nu),
            SimDensityDiffusion = use_isph ? ZeroDensityDiffusion() : LinearDensityDiffusion(), SimTimeStepping,
            SimConservativePressure, SimExternalForces)
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
    end

    history, profiles = NamedTuple[], NamedTuple[]
    halves = NamedTuple[]
    snapshots = [0.01, 0.05, 0.1, 0.2, 0.5]
    h5open(joinpath(folder, "ChannelFlow.vtkhdf"), "r") do file
        group = file["VTKHDF"]
        times, offsets, counts = Float64.(read(group["Steps/Values"])), read(group["Steps/PointOffsets"]), read(group["NumberOfPoints"])
        for f in eachindex(times)
            times[f] > 0 || continue
            range = offsets[f]+1:offsets[f]+counts[f]
            is_fluid = findall(==(Int(Fluid)), group["PointData/Type"][range])
            eta = Float64.(group["Points"][2, range][is_fluid]) .+ 0.5
            velocity = Float64.(group["PointData/Velocity"][:, range])[:, is_fluid]
            u, t = velocity[1, :], nu * times[f]
            exact = [exact_velocity(flow, clamp(y, 0, 1), t) for y in eta]
            push!(halves, half_channel(eta, u, dx))
            push!(history, (; t, velocity_error = sqrt(sum(abs2, u - exact) / length(u)), max_error = maximum(abs, u - exact),
                cross_flow = maximum(abs, velocity[2, :])))
            if !isempty(snapshots) && t >= first(snapshots) - 1e-6
                popfirst!(snapshots)
                append!(profiles, sort([(; t, eta = eta[i], u = u[i], exact = exact[i]) for i in eachindex(u)]; by = r -> r.eta))
            end
        end
    end
    drive = flow === :poiseuille ? 4.0 : 0.0 # half of the body force 8 rho nu U / H^2
    friction = map(2:length(history)-1) do k
        dt, t = history[k+1].t - history[k-1].t, history[k].t
        exact = exact_friction(flow, t)
        lower = drive + halves[k].slope - (halves[k+1].lower - halves[k-1].lower) / dt
        upper = (halves[k+1].upper - halves[k-1].upper) / dt + halves[k].slope - drive
        (; t, lower, exact_lower = exact.lower, upper = flow === :poiseuille ? -upper : upper, exact_upper = exact.upper)
    end
    CSV.write(joinpath(folder, "history.csv"), history)
    CSV.write(joinpath(folder, "friction.csv"), friction)
    CSV.write(joinpath(folder, "profiles.csv"), profiles)
    rms(values) = sqrt(sum(abs2, values) / length(values))
    late = filter(r -> r.t >= 0.02, friction)
    summary = (; flow, solver, boundary = nameof(boundary_mode), reynolds, dx, h_over_dx, disorder,
        velocity_rms = rms([r.velocity_error for r in history]), velocity_rms_final = last(history).velocity_error,
        friction_rms = rms([r.upper / r.exact_upper - 1 for r in late]),
        friction_final = last(friction).upper / last(friction).exact_upper - 1,
        cross_flow = maximum(r.cross_flow for r in history), seconds = elapsed)
    println(summary)
    return summary
end

let
    list(key, default) = strip.(split(get(ENV, key, default), ','))
    output_dir = abspath(get(ENV, "SPH_OUTPUT_DIR", joinpath(@__DIR__, "runs")))
    options = Dict{Symbol, Any}(:h_over_dx => parse(Float64, get(ENV, "SPH_H_OVER_DX", "1.5")), :disorder => parse(Float64, get(ENV, "SPH_DISORDER", "0.0")))
    mode = strip(get(ENV, "SPH_BOUNDARY_MODE", ""))
    isempty(mode) || (options[:boundary_mode] = getproperty(SPHExampleGPU, Symbol(mode)))
    summaries = [run_channel(; flow = Symbol(flow), solver = Symbol(solver), reynolds = parse(Int, re), dx = parse(Float64, dx), output_dir, options...)
        for flow in list("SPH_FLOW", "poiseuille,couette") for solver in list("SPH_SOLVER", "wcsph,isph")
        for re in list("SPH_RE", "10") for dx in list("SPH_DX", "0.04,0.02")]
    path = joinpath(output_dir, "summary.csv")
    SPHExampleGPU.SimulationGeometry.CSV.write(path, summaries; append = isfile(path))
end