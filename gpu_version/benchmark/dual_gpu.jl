# Paired Single-GPU vs Dual-GPU benchmark and link-bandwidth diagnostic.
#
# Run on a Dual-GPU PC (e.g. Dual RTX 5080):
#     julia --project=gpu_version gpu_version/benchmark/dual_gpu.jl
#     julia --project=gpu_version gpu_version/benchmark/dual_gpu.jl --preset=5080
#
# Optional arguments:
#     --preset=5080          scaling sweep up to 2M-5M+ particles (dx=0.0085,0.005,0.0035,0.0028)
#     --dx=0.0085,0.005      explicit particle spacings for synthetic 3D DamBreak scaling
#     --simtime=0.04         physical simulation time per timed run
#     --rounds=3             paired alternating A/B rounds
#     --devices=0,1          explicit 0-based CUDA device pair (use 0,0 on 1-GPU machines)
#     --split-axis=auto      domain split axis (:auto, :x, :y, :z)
#     --halo-skin=1.5        halo_skin_factor in multiples of h (default 1.5)
#     --dt-sync=1            dt_sync_every cadence inside K-step batches (default 1)
#     --dt-margin=0.95       dt_sync_margin safety factor when --dt-sync > 1 (default 0.95)
#     --no-zero-copy-stats   disable zero-copy mapped pinned stats (for A/B comparison)
#     --sparse               enable 3D GPUSparseGrid (zone-sorted Morton bricks)
#     --no-boundary-forces   set GPUBoundaryForces=false (enables unified Fluid+Wall kernel)
#     --compare-overlap      also compare overlap_communication=false vs true
#     --compare-dt-sync      also compare dt_sync_every=4 (margin=0.95) vs exact dt_sync_every=1
using SPHExampleGPU
using CUDA
using StaticArrays
using LinearAlgebra
using Printf
using TimerOutputs

include(joinpath(@__DIR__, "..", "example", "DualGPUDamBreak3D.jl"))

function _parse_args(args)
    dxs = [0.015, 0.0085]
    simtime = 0.04
    rounds = 3
    devices = nothing
    split_axis = :auto
    halo_skin = 1.5
    dt_sync = 1
    dt_margin = 0.95
    zero_copy_stats = true
    sparse = false
    boundary_forces = false
    compare_overlap = false
    compare_dt_sync = false
    for a in args
        if a == "--preset=5080" || a == "--large"
            # ~171k, ~820k, ~2.38M, ~4.64M particles (32 GiB Dual-5080 scaling sweep)
            dxs = [0.0085, 0.005, 0.0035, 0.0028]
        elseif startswith(a, "--dx=")
            dxs = [parse(Float64, strip(s)) for s in split(a[6:end], ",") if !isempty(strip(s))]
        elseif startswith(a, "--simtime=")
            simtime = parse(Float64, a[11:end])
        elseif startswith(a, "--rounds=")
            rounds = parse(Int, a[10:end])
        elseif startswith(a, "--devices=")
            parts = split(a[11:end], ",")
            devices = (parse(Int, strip(parts[1])), parse(Int, strip(parts[2])))
        elseif startswith(a, "--split-axis=")
            split_axis = Symbol(strip(a[14:end]))
        elseif startswith(a, "--halo-skin=")
            halo_skin = parse(Float64, a[13:end])
        elseif startswith(a, "--dt-sync=")
            dt_sync = parse(Int, a[11:end])
        elseif startswith(a, "--dt-margin=")
            dt_margin = parse(Float64, a[13:end])
        elseif a == "--no-zero-copy-stats"
            zero_copy_stats = false
        elseif a == "--sparse"
            sparse = true
        elseif a == "--boundary-forces"
            boundary_forces = true
        elseif a == "--no-boundary-forces"
            boundary_forces = false
        elseif a == "--compare-overlap"
            compare_overlap = true
        elseif a == "--compare-dt-sync"
            compare_dt_sync = true
        end
    end
    return (; dxs, simtime, rounds, devices, split_axis, halo_skin, dt_sync, dt_margin,
              zero_copy_stats, sparse, boundary_forces, compare_overlap, compare_dt_sync)
end

function _bench_run(dx::Float64, simtime::Float64, sim_dual; sparse::Bool = false, boundary_forces::Bool = false)
    save = mktempdir()
    T = Float32
    consts = SimulationConstants{T}(dx = dx, c₀ = 33.14, δᵩ = 0.1, CFL = 0.2, m₀ = 1000 * dx^3)
    kernel = SPHKernelInstance{3, T}(WendlandC2(); h = T(sqrt(3 * dx^2)))
    geom = build_3d_dambreak_geometry(T, dx, consts)
    meta = SimulationMetaData{3, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
        SimulationName = "BenchDual3D",
        SaveLocation = save,
        SimulationTime = simtime,
        OutputTimes = simtime,
        VisualizeInParaview = false,
        ExportSingleVTKHDF = true,
        ExportGridCells = false,
        OpenLogFile = false,
        GPURadialInteractions = true,
        GPUFusePredictor = true,
        GPUFuseCorrector = true,
        GPUUseGraph = true,
        GPUBoundaryForces = boundary_forces,
        GPUCellSubdivision = 2,
        GPUXCellSubdivision = 4,
        GPUSphericalRowClip = true,
        GPUPackVelRho = true,
        GPUSparseGrid = sparse,
    )
    particles = AllocateDataStructures(geom, meta)
    logger = SimulationLogger(save)
    res = try
        RunSimulation(
            SimGeometry = geom, SimMetaData = meta, SimConstants = consts,
            SimKernel = kernel, SimLogger = logger, SimParticles = particles,
            SimViscosity = ArtificialViscosity(α = 0.1),
            SimDensityDiffusion = LinearDensityDiffusion(),
            SimTimeStepping = SymplecticTimeStepping(),
            SimDualGPU = sim_dual,
        )
    finally
        isopen(logger.LoggerIo) && close(logger.LoggerIo)
        rm(save; recursive = true, force = true)
    end
    hg = res.performance.phase_timings
    loop_key = haskey(hg.inner_timers, "00 Dual-GPU SimulationLoop") ? "00 Dual-GPU SimulationLoop" : "00 SimulationLoop"
    loop_s = haskey(hg.inner_timers, loop_key) ? TimerOutputs.time(hg[loop_key]) / 1e9 : res.performance.wall_time_seconds
    return (; res, loop_s)
end

function main()
    opts = _parse_args(ARGS)
    info = dual_gpu_devices()
    println("=== SPHExampleGPU Dual-GPU Benchmark ===")
    println("Detected $(info.count) CUDA device(s):")
    for d in info.devices
        @printf("  GPU %d: %s (sm_%d%d, %.2f GiB VRAM)\n",
            d.index, d.name, d.capability.major, d.capability.minor, d.total_memory_bytes / 1024^3)
    end
    devices = opts.devices === nothing ? (info.count >= 2 ? (0, 1) : (0, 0)) : opts.devices
    if devices[1] == devices[2]
        println("Note: running virtual dual-partition mode devices=$(devices) (single physical GPU).")
    end

    println("\n--- Link Bandwidth & Zero-Copy Stats Diagnostic (16 MiB bidirectional) ---")
    link = benchmark_dual_gpu_link(; devices, bytes = 16 * 1024^2, rounds = 5)
    @printf("  Devices: %s | peer_access=%s | can_map_host_memory=%s | recommended=%s\n",
        string(link.devices), string(link.peer_access), string(link.can_map_host_memory), string(link.recommended_mode))
    @printf("  GPU %d PCIe unidirectional: H2D = %6.2f GB/s | D2H = %6.2f GB/s\n",
        devices[1], link.unidirectional_h2d_gb_s[1], link.unidirectional_d2h_gb_s[1])
    @printf("  GPU %d PCIe unidirectional: H2D = %6.2f GB/s | D2H = %6.2f GB/s\n",
        devices[2], link.unidirectional_h2d_gb_s[2], link.unidirectional_d2h_gb_s[2])
    @printf("  Bidirectional P2P/D2D:      %7.2f GB/s\n", link.bidirectional_p2p_gb_s)
    @printf("  Bidirectional Host-Staged:  %7.2f GB/s\n", link.bidirectional_host_staged_gb_s)
    @printf("  24B Stats round-trip:       mapped = %6.1f us | host-staged DMA = %6.1f us (%.2fx faster)\n",
        link.mapped_stats_latency_us, link.host_staged_stats_latency_us,
        link.host_staged_stats_latency_us / link.mapped_stats_latency_us)

    for dx in opts.dxs
        println("\n--- 3D DamBreak dx=$(dx), simtime=$(opts.simtime)s (sparse=$(opts.sparse), bforces=$(opts.boundary_forces)) ---")
        dual_cfg = DualGPUConfig(;
            devices, split_axis = opts.split_axis, transfer_mode = :auto,
            overlap_communication = true, rebalance_every = 8,
            halo_skin_factor = opts.halo_skin,
            dt_sync_every = opts.dt_sync, dt_sync_margin = opts.dt_margin,
            zero_copy_stats = opts.zero_copy_stats)
        # Warmup both variants before alternating paired timings.
        w1 = _bench_run(dx, min(opts.simtime, 0.005), nothing; sparse = opts.sparse, boundary_forces = opts.boundary_forces)
        w2 = _bench_run(dx, min(opts.simtime, 0.005), dual_cfg; sparse = opts.sparse, boundary_forces = opts.boundary_forces)
        npts = w1.res.diagnostics.particle_count
        p1 = w1.res.final_state.particles[sortperm(w1.res.final_state.particles.ID)]
        p2 = w2.res.final_state.particles[sortperm(w2.res.final_state.particles.ID)]
        pos_err = maximum(norm.(p1.Position .- p2.Position))
        rho_err = maximum(abs.(p1.Density .- p2.Density))
        @printf("  Particles: %d | Warmup parity: max|Δx|=%.2e, max|Δρ|=%.2e\n", npts, pos_err, rho_err)

        t_single = Float64[]
        t_dual = Float64[]
        last_dual = nothing
        last_single = nothing
        for round in 1:opts.rounds
            if isodd(round)
                r1 = _bench_run(dx, opts.simtime, nothing; sparse = opts.sparse, boundary_forces = opts.boundary_forces)
                r2 = _bench_run(dx, opts.simtime, dual_cfg; sparse = opts.sparse, boundary_forces = opts.boundary_forces)
            else
                r2 = _bench_run(dx, opts.simtime, dual_cfg; sparse = opts.sparse, boundary_forces = opts.boundary_forces)
                r1 = _bench_run(dx, opts.simtime, nothing; sparse = opts.sparse, boundary_forces = opts.boundary_forces)
            end
            push!(t_single, r1.loop_s)
            push!(t_dual, r2.loop_s)
            last_single = r1.res
            last_dual = r2.res
        end
        sort!(t_single); sort!(t_dual)
        med_s = t_single[cld(length(t_single), 2)]
        med_d = t_dual[cld(length(t_dual), 2)]
        speedup = med_s / med_d
        dg = last_dual.diagnostics.dual_gpu
        @printf("  Single-GPU median loop: %8.3f s (%d steps, %d rebuilds, %.3f ms/step, %.2f Mp·s⁻¹)\n",
            med_s, last_single.performance.steps, last_single.diagnostics.cell_list_rebuilds,
            1e3 * med_s / max(1, last_single.performance.steps),
            (last_single.performance.steps * npts / 1e6) / med_s)
        @printf("  Dual-GPU   median loop: %8.3f s (%d steps, %d rebuilds, %.3f ms/step, %.2f Mp·s⁻¹) | speedup = %.2fx\n",
            med_d, last_dual.performance.steps, last_dual.diagnostics.cell_list_rebuilds,
            1e3 * med_d / max(1, last_dual.performance.steps),
            (last_dual.performance.steps * npts / 1e6) / med_d, speedup)
        @printf("  Mode=%s | zero_copy_stats=%s | dt_sync=%d | halo_skin=%.2f | contig_int=%s (%.1f%%, %.1f%%)\n",
            string(dg.transfer_mode), string(dg.zero_copy_stats), dg.dt_sync_every, dg.halo_skin_factor,
            string(dg.contiguous_interior), 100 * dg.interior_fraction[1], 100 * dg.interior_fraction[2])
        @printf("  fuse=(P:%s,C:%s) graph=%s (batches=%d, updates=%d, inst=%d, readbacks=%d) | owned=%s | halo=%s | migrated=%d | rebalances=%d\n",
            string(last_dual.configuration.effective.fuse_predictor),
            string(last_dual.configuration.effective.fuse_corrector),
            string(last_dual.configuration.effective.use_graph),
            last_dual.configuration.execution.graph_batches,
            dg.graph_updates, dg.graph_instantiations,
            last_dual.diagnostics.step_state_readbacks,
            string(dg.final_owned_counts), string(dg.final_halo_counts),
            dg.total_migrated_particles, dg.rebalances)
        @printf("  Halo traffic=%.2f MiB (%d exchanges) | VRAM/GPU=(%.1f, %.1f) MiB | Host staging=%.2f MiB\n",
            dg.total_halo_bytes / 1024^2, dg.halo_exchanges,
            dg.device_memory_bytes[1] / 1024^2, dg.device_memory_bytes[2] / 1024^2,
            dg.host_staging_bytes / 1024^2)

        if opts.compare_overlap
            dual_no_ov = DualGPUConfig(; devices, split_axis = opts.split_axis, transfer_mode = :auto,
                overlap_communication = false, rebalance_every = 8,
                halo_skin_factor = opts.halo_skin, dt_sync_every = opts.dt_sync,
                dt_sync_margin = opts.dt_margin, zero_copy_stats = opts.zero_copy_stats)
            _bench_run(dx, min(opts.simtime, 0.005), dual_no_ov; sparse = opts.sparse, boundary_forces = opts.boundary_forces)
            r_no = _bench_run(dx, opts.simtime, dual_no_ov; sparse = opts.sparse, boundary_forces = opts.boundary_forces)
            @printf("  Dual-GPU (overlap=false): %8.3f s (overlap gain = %.2fx)\n", r_no.loop_s, r_no.loop_s / med_d)
        end

        if opts.compare_dt_sync && opts.dt_sync == 1
            dual_rel = DualGPUConfig(; devices, split_axis = opts.split_axis, transfer_mode = :auto,
                overlap_communication = true, rebalance_every = 8,
                halo_skin_factor = opts.halo_skin, dt_sync_every = 4,
                dt_sync_margin = opts.dt_margin, zero_copy_stats = opts.zero_copy_stats)
            _bench_run(dx, min(opts.simtime, 0.01), dual_rel; sparse = opts.sparse, boundary_forces = opts.boundary_forces)
            t_rel = Float64[]
            last_rel = nothing
            for _ in 1:opts.rounds
                r_rel = _bench_run(dx, opts.simtime, dual_rel; sparse = opts.sparse, boundary_forces = opts.boundary_forces)
                push!(t_rel, r_rel.loop_s)
                last_rel = r_rel.res
            end
            sort!(t_rel)
            med_rel = t_rel[cld(length(t_rel), 2)]
            @printf("  Dual-GPU (dt_sync=4):     %8.3f s (%d steps, %.3f ms/step, %.2f Mp·s⁻¹) | speedup vs 1-GPU = %.2fx\n",
                med_rel, last_rel.performance.steps,
                1e3 * med_rel / max(1, last_rel.performance.steps),
                (last_rel.performance.steps * npts / 1e6) / med_rel, med_s / med_rel)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
