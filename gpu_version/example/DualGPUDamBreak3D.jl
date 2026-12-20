# 3D Dam Break across two NVIDIA GPUs (Dual-GPU domain decomposition).
#
# Run from the repository root on a dual-GPU PC (e.g. Dual RTX 5080):
#     julia --project=gpu_version gpu_version/example/DualGPUDamBreak3D.jl
#
# To validate the Dual-GPU pipeline on a single-GPU machine, pass:
#     SPH_DUAL_GPU_DEVICES=0,0 julia --project=gpu_version gpu_version/example/DualGPUDamBreak3D.jl
#
# Adjust `dx` (smaller `dx` = more particles; e.g., dx = 0.0085 -> ~171k,
# dx = 0.005 -> ~820k, dx = 0.0035 -> ~2.4M, dx = 0.0025 -> ~6.5M particles)
# to scale up for high-VRAM / dual-GPU throughput testing.
using SPHExampleGPU
using StaticArrays: SVector

function _parse_env_devices()
    raw = strip(get(ENV, "SPH_DUAL_GPU_DEVICES", ""))
    isempty(raw) && return nothing
    parts = split(raw, ",")
    length(parts) == 2 || error("SPH_DUAL_GPU_DEVICES must be two comma-separated 0-based GPU indices, e.g. '0,1'")
    return (parse(Int, strip(parts[1])), parse(Int, strip(parts[2])))
end

function build_3d_dambreak_geometry(::Type{T}, dx::Real, constants::SimulationConstants{T};
                                    tank = (1.6, 0.67, 0.6), water = (0.4, 0.67, 0.3)) where {T}
    Lx, Ly, Lz = tank
    Wx, Wy, Wz = water
    nx_t = round(Int, Lx / dx)
    ny_t = round(Int, Ly / dx)
    nz_t = round(Int, Lz / dx)
    w_pos = SVector{3, Float64}[]
    for ix in -2:(nx_t + 2), iy in -2:(ny_t + 2), iz in -2:nz_t
        if iz < 0 || ix < 0 || ix > nx_t || iy < 0 || iy > ny_t
            push!(w_pos, SVector(ix * dx, iy * dx, iz * dx))
        end
    end
    nx_f = round(Int, Wx / dx)
    ny_f = round(Int, Wy / dx)
    nz_f = round(Int, Wz / dx)
    f_pos = SVector{3, Float64}[]
    sizehint!(f_pos, (nx_f + 1) * (ny_f + 1) * (nz_f + 1))
    for ix in 0:nx_f, iy in 0:ny_f, iz in 0:nz_f
        x = (ix + 0.5) * dx
        y = (iy + 0.5) * dx
        z = (iz + 0.5) * dx
        (x <= Wx && y <= Wy && z <= Wz) || continue
        push!(f_pos, SVector(x, y, z))
    end
    return [
        SPHGeometry{3, T}(w_pos; Density = constants.ρ₀, GroupMarker = 1, Type = Fixed),
        SPHGeometry{3, T}(f_pos; Density = hydrostatic_density(f_pos, constants), GroupMarker = 2, Type = Fluid),
    ]
end

function run_dual_gpu_dambreak_3d(;
        dx = 0.015,
        simulation_time = 0.5,
        output_times = 0.02,
        save_location = joinpath(tempdir(), "DualGPU_DamBreak3D"),
        devices = _parse_env_devices(),
        split_axis = :auto,
        transfer_mode::Symbol = :auto,
        overlap_communication::Bool = true,
        rebalance_every::Int = 8,
        halo_skin_factor::Real = 1.5,
        dt_sync_every::Int = 1,
        dt_sync_margin::Real = 0.95,
        zero_copy_stats::Bool = true,
        visualize::Bool = false,
        open_log_file::Bool = false)

    info = dual_gpu_devices()
    @info "Detected CUDA devices" count = info.count devices = [(d.index, d.name, round(d.total_memory_bytes / 1024^3; digits = 2)) for d in info.devices] peer_access = info.peer_access_matrix
    if devices === nothing && info.count < 2
        @warn "Only 1 CUDA device detected; falling back to virtual dual-partition mode devices=(0, 0)."
        devices = (0, 0)
    end

    Dimensions = 3
    FloatType = Float32
    SimConstants = SimulationConstants{FloatType}(
        dx = dx,
        c₀ = 33.14,
        δᵩ = 0.1,
        CFL = 0.2,
        m₀ = 1000 * dx^3,
    )
    SimKernel = SPHKernelInstance{Dimensions, FloatType}(WendlandC2(); h = FloatType(sqrt(3 * dx^2)))
    SimGeometry = build_3d_dambreak_geometry(FloatType, dx, SimConstants)
    SimMetaData = SimulationMetaData{Dimensions, FloatType, NoShifting, NoKernelOutput, NoMDBC, StoreLog}(
        SimulationName = "DualGPU_DamBreak3D",
        SaveLocation = save_location,
        SimulationTime = simulation_time,
        OutputTimes = output_times,
        VisualizeInParaview = visualize,
        ExportSingleVTKHDF = true,
        ExportGridCells = false,
        OpenLogFile = open_log_file,
        GPURadialInteractions = true,
        GPUFusePredictor = true,
        GPUFuseCorrector = true,
        GPUUseGraph = true,
        GPUCellSubdivision = 2,
        GPUXCellSubdivision = 4,
        GPUSphericalRowClip = true,
        GPUPackVelRho = true,
    )

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(SimGeometry, SimMetaData)
    dual_cfg = devices === nothing ?
        DualGPU(:auto; split_axis, transfer_mode, overlap_communication, rebalance_every,
            halo_skin_factor, dt_sync_every, dt_sync_margin, zero_copy_stats) :
        DualGPU(devices...; split_axis, transfer_mode, overlap_communication, rebalance_every,
            halo_skin_factor, dt_sync_every, dt_sync_margin, zero_copy_stats)

    result = try
        RunSimulation(
            SimGeometry = SimGeometry,
            SimMetaData = SimMetaData,
            SimConstants = SimConstants,
            SimKernel = SimKernel,
            SimLogger = SimLogger,
            SimParticles = SimParticles,
            SimViscosity = ArtificialViscosity(α = 0.1),
            SimDensityDiffusion = LinearDensityDiffusion(),
            SimTimeStepping = SymplecticTimeStepping(),
            SimDualGPU = dual_cfg,
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
    end

    dg = result.diagnostics.dual_gpu
    @info "Dual-GPU 3D DamBreak completed" steps = result.performance.steps wall_s = round(result.performance.wall_time_seconds; digits = 3) ms_per_step = round(result.performance.milliseconds_per_step; digits = 3) mp_steps_per_s = round(result.performance.mparticle_steps_per_second; digits = 2) transfer_mode = dg.transfer_mode zero_copy_stats = dg.zero_copy_stats contiguous_interior = dg.contiguous_interior graph_updates = dg.graph_updates graph_instantiations = dg.graph_instantiations owned = dg.final_owned_counts halo = dg.final_halo_counts migrated = dg.total_migrated_particles rebalances = dg.rebalances halo_MB = round(dg.total_halo_bytes / 1024^2; digits = 2) vram_per_gpu_MB = map(b -> round(b / 1024^2; digits = 2), dg.device_memory_bytes)
    return result
end

if abspath(PROGRAM_FILE) == @__FILE__
    run_dual_gpu_dambreak_3d()
end
