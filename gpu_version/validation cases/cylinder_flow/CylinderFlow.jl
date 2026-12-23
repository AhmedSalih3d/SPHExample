# Uniform flow past a circular cylinder at Re = 20 (steady) and Re = 100 (vortex shedding).
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/cylinder_flow/CylinderFlow.jl"
#
# Settings (environment variables; comma-separated lists run every combination):
#     SPH_SOLVER=wcsph,isph   SPH_RE=20   SPH_N=20 (particles per diameter)   SPH_DURATION (in D/U)
#     SPH_BOUNDARY_MODE, SPH_CONSERVATIVE_PRESSURE (WCSPH), SPH_H_OVER_DX=1.5, SPH_TANK=1, SPH_SIDES=moving|periodic, SPH_OUTPUT_DIR, SPH_KEEP_FIELDS=false
using SPHExampleGPU
using SPHExampleGPU: SVector, StructArray

const CSV = SPHExampleGPU.SimulationGeometry.CSV
const D = 0.2                      # Diameter [m], stream U = 1 m/s and sound speed 15 m/s as in DualSPHysics
const TANK = ((-8D, 17D), (-10D, 10D)) # Multiplied by SPH_TANK
include(joinpath(@__DIR__, "..", "spheric_test_06", "square_drag.jl")) # Pair forces on a body

"Even out the lattice around the cylinder: move each water particle against the local density gradient."
function relax!(water, solid, dx)
    near = findall(p -> hypot(p...) < D / 2 + 6dx, water)
    around = findall(p -> hypot(p...) < D / 2 + 10dx, water)
    h = 1.5dx
    for _ in 1:80
        moves = map(near) do i
            push = zero(SVector{2, Float64})
            for q in Iterators.flatten(((water[j] for j in around), solid))
                r = water[i] - q
                d = hypot(r...)
                0 < d < 2h && (push += (1 - d / 2h)^3 * r / h)
            end
            step = 0.1dx * push
            step * min(1, 0.1dx / max(hypot(step...), eps()))
        end
        for (i, move) in zip(near, moves)
            p = water[i] + move
            r = hypot(p...)
            water[i] = r < D / 2 + 0.4dx ? p * (D / 2 + 0.4dx) / r : p
        end
    end
end

function run_cylinder(; solver::Symbol, reynolds::Real, n::Int, output_dir::AbstractString, h_over_dx::Real = 1.5, tank::Real = 1,
        duration::Real = reynolds < 47 ? 30 : 120, boundary_mode = solver === :isph ? UpdatedMDBC : SalihBC, keep_fields::Bool = false,
        conservative_pressure::Bool = boundary_mode === SalihBC, sides::Symbol = :moving)
    solver in (:wcsph, :isph) || throw(ArgumentError("SPH_SOLVER must be wcsph or isph"))
    sides in (:moving, :periodic) || throw(ArgumentError("SPH_SIDES must be moving or periodic"))
    solver === :wcsph && sides === :periodic && throw(ArgumentError("WCSPH with SalihBC or UpdatedMDBC cannot be periodic in both directions; use SPH_SOLVER=isph"))
    iseven(n) || throw(ArgumentError("SPH_N must be even"))
    T = Float32
    use_isph = solver === :isph
    dx = D / n
    nu = D / reynolds
    SimConstants = SimulationConstants{T}(2; dx, ρ₀ = 1000.0, g = 0.0, c₀ = 15.0, δᵩ = 0.1, CFL = 0.2)
    SimKernel = SPHKernelInstance{2, T}(WendlandC2(); h = T(h_over_dx * dx))
    layers = ceil(Int, Float64(SimKernel.H) / dx) + 1

    # The cylinder is made of rings, the first one half a spacing inside the surface.
    solid = [r * SVector(cospi(2k / m), sinpi(2k / m)) for r in D / 2 .- dx .* ((1:layers) .- 0.5) if r > 0
        for m in (max(1, round(Int, 2pi * r / dx)),) for k in 0:m-1]
    ((x0, x1), (y0, y1)) = map(range -> tank .* range, TANK)
    row(j) = [SVector(x0 + (i + 0.5) * dx, y0 + (j + 0.5) * dx) for i in 0:round(Int, (x1 - x0) / dx)-1]
    rows = round(Int, (y1 - y0) / dx)
    water = filter(p -> hypot(p...) > D / 2, reduce(vcat, row.(0:rows-1)))
    relax!(water, solid, dx)

    function wall(points, ghosts, marker, type; motion = nothing)
        boundary_mode in (NoMDBC, SalihBC) && return SPHGeometry{2, T}(points; Density = SimConstants.ρ₀, GroupMarker = marker, Type = type, Motion = motion)
        return SPHGeometry{2, T}(Particles = StructArray((; Position = points, Density = fill(SimConstants.ρ₀, length(points)),
            GhostPoints = ghosts, GhostNormals = SVector{2, T}.(ghosts .- points))), GroupMarker = marker, Type = type, Motion = motion)
    end
    # The side walls move with the stream; periodic sides need none.
    side_points = reduce(vcat, row.([-layers:-1; rows:rows+layers-1]))
    motion = MotionDetails{2, T}(Velocity = one(T), StartTime = zero(T), Duration = T(2duration * D), Direction = SVector{2, T}(1, 0), MoveParticles = false)
    # Above the critical Reynolds number a short transverse push behind the cylinder starts the shedding.
    push(p) = reynolds < 47 ? 0.0 : 0.3exp(-sum(abs2, p - SVector(1.5D, 0.0)) / D^2)
    # Start from ideal flow around the cylinder, which is divergence-free and does not cross the surface.
    ideal(p) = (r2 = sum(abs2, p); k = (D / 2)^2 / r2^2; SVector(1 - k * (p[1]^2 - p[2]^2), -2k * p[1] * p[2]))
    ideal_density(p) = SimConstants.ρ₀ * (1 + 7 * (1 - sum(abs2, ideal(p))) / 2 / 15.0^2)^(1 / 7)
    SimGeometry = [
        wall(solid, [(D / hypot(p...) - 1) * p for p in solid], 1, Fixed),
        wall(side_points, [SVector(p[1], (p[2] < 0 ? 2y0 : 2y1) - p[2]) for p in side_points], 2, Moving; motion),
        SPHGeometry{2, T}(Particles = StructArray((; Position = water, Density = T.(ideal_density.(water)),
            Velocity = [SVector{2, T}(ideal(p) + SVector(0.0, push(p))) for p in water])), GroupMarker = 3, Type = Fluid),
    ]
    sides === :periodic && deleteat!(SimGeometry, 2)

    name = "$(solver)_$(nameof(boundary_mode))_Re$(reynolds)_n$(n)" * (h_over_dx == 1.5 ? "" : "_h$(h_over_dx)") * (tank == 1 ? "" : "_tank$(tank)") *
        (use_isph || conservative_pressure == (boundary_mode === SalihBC) ? "" : conservative_pressure ? "_cp" : "_nocp") *
        (sides === :periodic ? "_periodic" : "")
    folder = joinpath(output_dir, name)
    SimMetaData = SimulationMetaData{2, T, NoShifting, NoKernelOutput, boundary_mode, StoreLog}(
        SimulationName = "CylinderFlow", SaveLocation = folder, SimulationTime = duration * D, OutputTimes = 0.5D,
        OutputVariables = ["Velocity", "Pressure", "Density", "Type", "GroupMarker"], ExportSingleVTKHDF = true,
        VisualizeInParaview = false, OpenLogFile = false, Periodicity = sides === :periodic ? PeriodicBox{2}((x0, y0), (x1, y1)) : PeriodicBoundary{2}(1; min = x0, max = x1),
        GPUFixedGrid = true, GPUGridExpansion = ((false, false), sides === :periodic ? (false, false) : (true, true)), GPUBoundaryForces = false,
        GPUCacheInteractionFields = !use_isph)
    # ISPH: settings of the channel-flow case. WCSPH: settings of the moving square (SPHERIC Test 06). No setting depends on the Reynolds number.
    SimTimeStepping = use_isph ? ISPHTimeStepping(rtol = 1e-3, maxiter = 100, free_surface = false, density_invariant = false,
        boundary_pressure_bc = :neumann, preconditioner = :multigrid, shifting_strength = 0.5,
        max_shift_fraction = 0.05, pressure_incremental = true) : SymplecticTimeStepping()
    SimMetaData.TimeSteppingMode = SimTimeStepping
    SimConservativePressure = use_isph || !conservative_pressure ? nothing : ConservativePressure(;
        iterations = 2, solve_every = 2, free_surface_threshold = 0.0, max_correction_ratio = 0.5, apply_to_density = false,
        bulk_viscosity = 0.15, shifting_pressure_coeff = 0.001, shifting_flow_coeff = 12.0, shifting_mode = :conservative_ale,
        regularization = 0.0, regularization_radius = 0.85, regularization_damping = 0.0, pressure_projection = 2.0,
        pressure_projection_every = 4, pressure_projection_iterations = 4, pressure_projection_coarse = true,
        pressure_projection_screen = round((x1 - x0) / pi / Float64(SimKernel.h); digits = 1), conservative_viscosity = 0.0, salih_consistent_operators = boundary_mode === SalihBC,
        velocity_filter = 0.10, volume_conservation = 1.0)
    # The last four diameters restore the uniform stream before the water re-enters upstream.
    SimDamping = UniformFlowZone((x1 - 4D, 2y0), (x1, 2y1); direction = (1.0, 0.0), times = (0.0, 1.0), speeds = (1.0, 1.0))
    SimViscosity = Laminar(ν₀ = nu)

    mkpath(folder)
    CleanUpSimulationFolder(folder)
    SimLogger = SimulationLogger(folder)
    local result
    seconds = try
        @elapsed result = RunSimulation(; SimGeometry, SimMetaData, SimConstants, SimLogger,
            SimParticles = AllocateDataStructures(SimGeometry, SimMetaData), SimKernel, SimViscosity,
            SimDensityDiffusion = use_isph ? ZeroDensityDiffusion() : AntuonoDensityDiffusion(), SimTimeStepping,
            SimConservativePressure, SimDamping)
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
    end

    path = joinpath(folder, "CylinderFlow.vtkhdf")
    history, profile, field = Base.invokelatest(evaluate, path, SimConstants, SimKernel, SimViscosity, dx, duration, use_isph, boundary_mode)
    keep_fields || rm(path)
    CSV.write(joinpath(folder, "history.csv"), history)
    CSV.write(joinpath(folder, "centreline.csv"), profile)
    CSV.write(joinpath(folder, "field.csv"), field)
    summary = (; solver, boundary = nameof(boundary_mode), conservative_pressure = !use_isph && conservative_pressure, reynolds, n, h_over_dx, tank, sides, particles = sum(length(group.Particles) for group in SimGeometry),
        steps = Int(result.final_state.iteration), seconds, flow_measures(history, profile, duration, reynolds)...)
    println(summary)
    csv = joinpath(output_dir, "summary.csv")
    CSV.write(csv, [summary]; append = isfile(csv))
    return summary
end

"Forces of every frame, velocity on the centreline averaged over the last third of the run, and the last velocity field."
function evaluate(path, constants, kernel, viscosity, dx, duration, use_isph, boundary_mode)
    c64 = SimulationConstants{Float64}(2; dx, ρ₀ = 1000.0, g = 0.0, c₀ = 15.0, δᵩ = 0.1, CFL = 0.2)
    k64 = SPHKernelInstance{2, Float64}(WendlandC2(); h = Float64(kernel.h))
    salih = boundary_mode === SalihBC
    mirror = SPHExampleGPU.SimulationMetaDataConfiguration.mirror_wall_viscosity(boundary_mode())
    surface_offset(x) = 2 * (D / 2 / hypot(x...) - 1) * x
    bins = range(D / 2, 6D; step = dx)
    total, count = zeros(length(bins)), zeros(length(bins))
    SPHExampleGPU.ProduceHDFVTK.HDF5.h5open(path, "r") do file
        root = haskey(file, "VTKHDF/Particles") ? file["VTKHDF/Particles"] : file["VTKHDF"]
        data = root["PointData"]
        times, offsets, counts = Float64.(read(root["Steps/Values"])), read(root["Steps/PointOffsets"]), read(root["NumberOfPoints"])
        local field
        history = map(2:length(times)) do frame
            range = offsets[frame]+1:offsets[frame]+counts[frame]
            x, v, types, markers = root["Points"][:, range], data["Velocity"][:, range], data["Type"][range], data["GroupMarker"][range]
            density, pressure = data["Density"][range], data["Pressure"][range]
            near = findall(k -> hypot(x[1, k], x[2, k]) < D / 2 + 6dx, axes(x, 2))
            body_types = [markers[k] == 1 ? Int(Moving) : Int(types[k]) for k in near]
            force = square_drag_frame(times[frame], x[:, near], v[:, near], density[near], pressure[near], body_types, markers[near],
                c64, k64, viscosity, 1, SVector(D, D), dx, use_isph, mirror; salih_bc = salih, salih_consistent_operators = salih,
                surface_offset, lift = true)
            if times[frame] / D > 2duration / 3
                for k in axes(x, 2)
                    types[k] == Int(Fluid) && abs(x[2, k]) < dx && D / 2 < x[1, k] < last(bins) || continue
                    b = searchsortedlast(bins, x[1, k])
                    total[b] += v[1, k]
                    count[b] += 1
                end
            end
            if frame == length(times)
                near = findall(k -> types[k] == Int(Fluid) && -3D < x[1, k] < 10D && abs(x[2, k]) < 4D, axes(x, 2))
                field = [(; x = x[1, k] / D, y = x[2, k] / D, u = v[1, k], v = v[2, k], pressure = pressure[k] / 500) for k in near]
            end
            # The drag code reports the resistance of a moving body; here the stream moves.
            merge(map(-, force), (; time = times[frame] / D))
        end
        filled = findall(>(0), count)
        profile = [(; x = (bins[b] + dx / 2) / D, u = total[b] / count[b]) for b in filled]
        return history, profile, field
    end
end

"Mean values over the last third of the run; amplitude and frequency of the lift; length of the wake behind the cylinder."
function flow_measures(history, profile, duration, reynolds)
    late = filter(row -> row.time > 2duration / 3, history)
    mean(name) = sum(row -> getproperty(row, name), late) / length(late)
    lift = [row.cl_pressure + row.cl_viscous for row in late]
    lift .-= sum(lift) / length(lift)
    # Upward zero crossings, located by linear interpolation.
    crossings = [late[k].time - lift[k] * (late[k+1].time - late[k].time) / (lift[k+1] - lift[k]) for k in 1:length(lift)-1 if lift[k] < 0 <= lift[k+1]]
    strouhal = reynolds > 47 && length(crossings) > 2 ? (length(crossings) - 1) / (last(crossings) - first(crossings)) : NaN
    k = findfirst(i -> profile[i].u < 0 <= profile[i+1].u, 1:length(profile)-1)
    wake = k === nothing ? NaN : profile[k].x - profile[k].u * (profile[k+1].x - profile[k].x) / (profile[k+1].u - profile[k].u) - 0.5
    return (; cd = mean(:cd_pressure) + mean(:cd_viscous), cd_pressure = mean(:cd_pressure), cd_viscous = mean(:cd_viscous),
        lift_rms = sqrt(sum(abs2, lift) / length(lift)), strouhal, wake_length = wake)
end

if abspath(PROGRAM_FILE) == @__FILE__
    list(key, default) = strip.(split(get(ENV, key, default), ','))
    options = Dict{Symbol, Any}(:h_over_dx => parse(Float64, get(ENV, "SPH_H_OVER_DX", "1.5")), :tank => parse(Float64, get(ENV, "SPH_TANK", "1")),
        :sides => Symbol(get(ENV, "SPH_SIDES", "moving")), :keep_fields => get(ENV, "SPH_KEEP_FIELDS", "false") == "true",
        :output_dir => abspath(get(ENV, "SPH_OUTPUT_DIR", joinpath(@__DIR__, "runs"))))
    haskey(ENV, "SPH_BOUNDARY_MODE") && (options[:boundary_mode] = getproperty(SPHExampleGPU, Symbol(ENV["SPH_BOUNDARY_MODE"])))
    haskey(ENV, "SPH_CONSERVATIVE_PRESSURE") && (options[:conservative_pressure] = ENV["SPH_CONSERVATIVE_PRESSURE"] in ("1", "true"))
    haskey(ENV, "SPH_DURATION") && (options[:duration] = parse(Float64, ENV["SPH_DURATION"]))
    for solver in list("SPH_SOLVER", "wcsph,isph"), re in list("SPH_RE", "20"), n in list("SPH_N", "20")
        run_cylinder(; solver = Symbol(solver), reynolds = parse(Int, re), n = parse(Int, n), options...)
    end
end
