# GPU benchmark. Run from the repository root with, for example
#
#     julia --project=gpu_version gpu_version/benchmark/benchmark_gpu.jl [--float32] [--double-position] [--salih-wcsph | --isph] [--repeat N] [--timers] [case substrings...]
#
# Every case is first run for a single output interval of negligible length to
# compile all kernels, then timed `N` times (default 3); the best time is
# reported (laptop GPUs throttle, the minimum is the least noisy statistic).
# Prints the wall time spent in the time stepping loop and the time per step.
# `--double-position` sets `GPUDoublePosition` (Float64 positions, cell
# relative pair vectors; only meaningful with `--float32`).
# `--salih-wcsph` switches every case to `SalihBC` + `ConservativePressure`
# (zero GhostPoints/GhostNormals, cached interaction fields).
# `--isph` switches every case to matrix-free GPU `ISPHTimeStepping`.
# Case definitions are shared with the CPU benchmark, see `cases.jl`.

using SPHExampleGPU
using CUDA
using TimerOutputs
using Printf

include(joinpath(@__DIR__, "cases.jl"))

function _convert_bench_case(kw, ::Val{:default}, case_name)
    return kw
end

function _convert_bench_case(kw, ::Val{:salih_wcsph}, case_name)
    m = kw.SimMetaData
    D, T, _, K, _, L = typeof(m).parameters
    fnames = fieldnames(typeof(m))
    base = NamedTuple{fnames}(Tuple(getfield(m, f) for f in fnames))
    meta = SimulationMetaData{D, T, NoShifting, K, SalihBC, L}(;
        merge(base, (;
            GPUCacheInteractionFields = true,
            GPUTensileInstabilityControl = false,
            GPURebuildSkin = 0.0,
        ))...,
    )
    enclosed = occursin("MovingSquare", case_name)
    cp = if enclosed
        ConservativePressure(;
            iterations = 3, free_surface_threshold = 0.0, max_correction_ratio = 0.5,
            apply_to_density = true, bulk_viscosity = 0.15,
            shifting_pressure_coeff = 0.001875, shifting_mode = :wall_tangential,
            regularization = 0.005, regularization_radius = 0.85, regularization_damping = 0.25,
            pressure_projection = 2.0, pressure_projection_every = 4,
            pressure_projection_iterations = 4, pressure_projection_coarse = true,
            pressure_projection_screen = 20.0,
            conservative_viscosity = 0.0, salih_consistent_operators = true,
            velocity_filter = 0.10,
        )
    else
        ConservativePressure(;
            iterations = 3, free_surface_threshold = 0.85, max_correction_ratio = 0.5,
            apply_to_density = true, bulk_viscosity = 0.15,
            regularization = 0.005, regularization_radius = 0.85, regularization_damping = 0.25,
            conservative_viscosity = 0.0, salih_consistent_operators = true,
            velocity_filter = 0.05, edge_weight = :linear2,
        )
    end
    return merge(kw, (;
        SimMetaData = meta,
        ParticleNormalsPath = nothing,
        SimConservativePressure = cp,
    ))
end

function _convert_bench_case(kw, ::Val{:isph}, case_name)
    m = kw.SimMetaData
    D, T, _, K, B, L = typeof(m).parameters
    fnames = fieldnames(typeof(m))
    base = NamedTuple{fnames}(Tuple(getfield(m, f) for f in fnames))
    meta = SimulationMetaData{D, T, NoShifting, K, B, L}(;
        merge(base, (;
            GPUCacheInteractionFields = false,
            GPUTensileInstabilityControl = false,
            GPURebuildSkin = 0.04,
        ))...,
    )
    enclosed = occursin("MovingSquare", case_name)
    ts = if enclosed
        ISPHTimeStepping(
            rtol = 1e-2, maxiter = 150,
            free_surface = false, density_invariant = false,
            boundary_pressure_bc = :neumann, preconditioner = :multigrid,
            shifting_strength = 0.5, max_shift_fraction = 0.05,
        )
    else
        ISPHTimeStepping(
            rtol = D == 2 ? 1.5e-3 : 2e-3, maxiter = 120,
            free_surface = true, free_surface_detection = :geometric,
            density_invariant = true, boundary_pressure_bc = :adami,
            preconditioner = :jacobi,
            shifting_strength = 0.2, max_shift_fraction = 0.05,
        )
    end
    meta.TimeSteppingMode = ts
    return merge(kw, (;
        SimMetaData = meta,
        SimDensityDiffusion = ZeroDensityDiffusion(),
        SimTimeStepping = ts,
    ))
end

function run_case(case::BenchCase, ::Type{T}; sync = false, warmup = false, double_position = false, solver_mode::Symbol = :default) where {T}
    save = mktempdir()
    kw   = _convert_bench_case(case.build(T, save), Val(solver_mode), case.name)
    if warmup
        kw.SimMetaData.SimulationTime = T(1e-7)
        kw.SimMetaData.OutputTimes    = T(1e-7)
    end
    kw.SimMetaData.GPUSyncTimers     = sync
    kw.SimMetaData.GPUDoublePosition = double_position
    particles = AllocateDataStructures(kw.SimGeometry, kw.SimMetaData)
    logger    = SimulationLogger(save)
    RunSimulation(; kw..., SimLogger = logger, SimParticles = particles)
    hg    = kw.SimMetaData.HourGlass
    loop  = loop_time(hg)
    total = TimerOutputs.tottime(hg) / 1e9
    iters = kw.SimMetaData.Iteration
    return (n = length(particles), iters = iters, loop = loop, total = total, hg = hg)
end

function getopt(args, name, default)
    i = findfirst(==(name), args)
    i === nothing && return default, args
    val = parse(Int, args[i + 1])
    return val, [args[1:i-1]; args[i+2:end]]
end

function main(args)
    T     = "--float32" in args ? Float32 : Float64
    sync  = "--sync" in args
    dpos  = "--double-position" in args
    show_timers = "--timers" in args
    solver_mode = "--salih-wcsph" in args ? :salih_wcsph : ("--isph" in args ? :isph : :default)
    repeat, args = getopt(args, "--repeat", 3)
    names = filter(a -> !startswith(a, "--"), args)
    cases = select_cases(names)

    dev = CUDA.device()
    mode_tag = solver_mode == :salih_wcsph ? ", SalihBC+CP" : (solver_mode == :isph ? ", ISPH" : "")
    header = "case (GPU $(CUDA.name(dev)), $T$(dpos ? ", Float64 positions" : "")$(mode_tag), best of $repeat)"
    @printf("%-60s %8s %6s %10s %10s %10s\n", header, "N", "steps", "loop [s]", "ms/step", "total [s]")
    for c in cases
        run_case(c, T; sync = sync, warmup = true, double_position = dpos, solver_mode = solver_mode)   # compile
        GC.gc(); CUDA.reclaim()
        best = nothing
        for _ in 1:repeat
            r = run_case(c, T; sync = sync, double_position = dpos, solver_mode = solver_mode)
            if best === nothing || r.loop / r.iters < best.loop / best.iters
                best = r
            end
            GC.gc(); CUDA.reclaim()
        end
        r = best
        @printf("%-60s %8d %6d %10.3f %10.3f %10.3f\n", c.name, r.n, r.iters, r.loop,
                1e3 * r.loop / r.iters, r.total)
        show_timers && (show(r.hg; sortby = :name); println())
        flush(stdout)
    end
end

main(ARGS)
