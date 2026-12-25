using CUDA, SPHExampleGPU, StaticArrays
using LinearAlgebra: norm
using Statistics: median

const CL = SPHExampleGPU.SPHCellList

function vortex_velocity(p)
    x, y = p
    return SVector(sinpi(2x) * cospi(2y), -cospi(2x) * sinpi(2y))
end

function interval_geometry(::Val{2}, side, dx)
    points = [SVector((i + 0.5f0) * dx, (j + 0.5f0) * dx) for i in 0:side-1 for j in 0:side-1]
    fluid = particle_struct_array(points, 1000f0; Velocity = vortex_velocity.(points))
    return [SPHGeometry{2, Float32}(Particles = fluid, GroupMarker = 1, Type = Fluid)]
end

function interval_geometry(::Val{3}, side, dx)
    fluid = SVector{3, Float32}[]
    walls = similar(fluid)
    for k in -3:side-1, j in -3:side+2, i in -3:side+2
        inside = k >= 0 && 0 <= j < side && 0 <= i < side
        push!(inside ? fluid : walls, (SVector(i, j, k) .+ 0.5f0) * dx)
    end
    return [
        SPHGeometry{3, Float32}(fluid; Density = 1000f0, GroupMarker = 1, Type = Fluid),
        SPHGeometry{3, Float32}(walls; Density = 1000f0, GroupMarker = 2, Type = Fixed),
    ]
end

function solver_interval(dim::Val{D}, side, preconditioner; steps_per_frame = 16, nu = 0f0, implicit = false) where {D}
    steps_per_frame > 0 || throw(ArgumentError("steps_per_frame must be positive"))
    nu >= 0 && (D == 2 || iszero(nu)) && (!implicit || nu > 0) ||
        throw(ArgumentError("Viscous comparisons require a 2D vortex and positive viscosity"))
    dx = 1f0 / side
    frame_time = 1 / 128
    dt = frame_time / steps_per_frame
    geometry = interval_geometry(dim, side, dx)
    kernel = SPHKernelInstance{D, Float32}(WendlandC2(); h = 1.3f0 * dx)
    constants = SimulationConstants{Float32}(D; dx, ρ₀ = 1000f0, g = D == 2 ? 0f0 : 9.81f0, c₀ = 10f0)
    periodicity = D == 2 ? PeriodicBox{2}((0.0, 0.0), (1.0, 1.0)) : nothing
    scheme = ISPHTimeStepping(; fixed_dt = dt, pressure_gradient = :difference, preconditioner, implicit_viscous = implicit,
        pressure_incremental = D == 2, incremental_pressure_weight = D == 2 ? 0.5 : 1.0,
        trapezoidal_predictor = D == 2, free_surface = D == 3,
        boundary_pressure_bc = D == 3 ? :adami : :neumann, maxiter = 300, rtol = 1e-4)
    meta = SimulationMetaData{D, Float32}(SimulationName = "ISPHInterval", SaveLocation = tempdir(),
        SimulationTime = 3frame_time, OutputTimes = frame_time, Periodicity = periodicity, GPUOriginShift = false,
        GPURebuildSkin = 0.04, GPUUseGraph = true, GPUClipTimeStepToOutput = false, TimeSteppingMode = scheme)
    particles = AllocateDataStructures(geometry, meta)
    if D == 2
        particles.Pressure .= [250f0 * (cospi(4p[1]) + cospi(4p[2])) for p in particles.Position]
    end
    gpu = upload_particles(particles, meta)
    cl = SPHExampleGPU.GPUCellGrid.CellListWorkspace{D, Float32}(length(gpu); partitioned = true, periodicity)
    support = CL.GPUSupportArrays{D, Float32}(gpu, meta; kernel)
    motion = CL.MotionArrays(geometry, particles)
    state = SPHExampleGPU.GPUStepState.StepState{Float32}(; dx = 1f0 + kernel.h)
    viscosity = iszero(nu) ? ZeroViscosity() : Laminar(ν₀ = nu)
    st = CL.allocate_isph_state(gpu, viscosity; initial_pressure = particles.Pressure)
    function advance(frame)
        meta.OutputIterationCounter = frame
        CL.isph_simulation_loop!(viscosity, kernel, meta, constants, gpu, cl, support, motion,
            nothing, nothing, nothing, nothing, state, st)
        CUDA.synchronize()
    end
    advance(1)
    @assert meta.Iteration == steps_per_frame
    elapsed = @elapsed begin
        advance(2)
        advance(3)
    end
    order = sortperm(Array(gpu.ID))
    position = Array(gpu.Position)[order]
    velocity = Array(gpu.Velocity)[order]
    pressure = Array(st.pressure)[order]
    @assert meta.Iteration == 3steps_per_frame && st.ppe.graph_capture_failures == 0
    @assert isapprox(meta.TotalTime, 3frame_time; rtol = 1e-6)
    @assert all(isfinite, pressure) && all(v -> all(isfinite, v), velocity) && all(x -> all(isfinite, x), position)
    error = if D == 2
        exact = vortex_velocity.(position)
        if !iszero(nu)
            exact .*= exp(-8pi^2 * nu * meta.TotalTime)
        end
        norm(velocity - exact) / norm(exact)
    else
        fluid = Array(gpu.Type)[order] .== Fluid
        norm(velocity[fluid]) / sqrt(count(fluid))
    end
    stats = (; ms = 1000 * elapsed / (2steps_per_frame), error, steps = meta.Iteration, rebuilds = cl.nrebuilds,
        readbacks = state.readbacks, iterations = st.ppe.total_pcg_iters, max_residual = st.ppe.max_rel_res)
    return (; stats, position, velocity, pressure)
end

function viscous_intervals()
    nu = 0.1f0
    variants = ((false, 16), (true, 8), (true, 4))
    function sample((implicit, steps_per_frame))
        stats = solver_interval(Val(2), 64, :multigrid; steps_per_frame, nu, implicit).stats
        return (; interval_ms = stats.ms * 2steps_per_frame, stats)
    end
    foreach(sample, variants)
    samples = [Float64[] for _ in variants]
    errors = [Float64[] for _ in variants]
    for round in 1:4, i in (isodd(round) ? eachindex(variants) : reverse(eachindex(variants)))
        result = sample(variants[i])
        push!(samples[i], result.interval_ms)
        push!(errors[i], result.stats.error)
    end
    for (i, (implicit, steps)) in enumerate(variants)
        println((; implicit, dt = 1 / (128steps), median_ms = median(samples[i]),
            paired_speedup = median(samples[1] ./ samples[i]), velocity_error = median(errors[i])))
    end
end

const INTERVAL_CASES = ((2, 144, :multigrid), (2, 96, :multigrid), (2, 64, :jacobi), (3, 20, :multigrid))

if ARGS == ["--viscous"] && abspath(PROGRAM_FILE) == @__FILE__
    viscous_intervals()
elseif abspath(PROGRAM_FILE) == @__FILE__
    for (d, side, preconditioner) in INTERVAL_CASES
        run_case() = solver_interval(Val(d), side, preconditioner).stats
        run_case()
        samples = [run_case() for _ in 1:4]
        println((; d, side, preconditioner, median_ms = median(getproperty.(samples, :ms)), samples))
    end
end
