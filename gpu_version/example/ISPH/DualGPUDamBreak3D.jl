# 3D Dam Break across two NVIDIA GPUs using distributed Dual-GPU ISPH (GPUDualISPH).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/ISPH/DualGPUDamBreak3D.jl
using SPHExampleGPU
using StaticArrays: SVector

include(joinpath(@__DIR__, "_ISPHCommon.jl"))
isdefined(@__MODULE__, :build_3d_dambreak_geometry) || include_example_definitions!(@__MODULE__, "DualGPUDamBreak3D.jl")

function run_isph_dual_gpu_dambreak_3d(;
    dx = 0.015,
    simulation_time = isph_duration(0.5),
    output_times = 0.02,
    save_location = isph_save_location("dual_gpu_dambreak_3d"),
    devices = _parse_env_devices(),
    split_axis = :auto,
    transfer_mode::Symbol = :auto,
    overlap_communication::Bool = true,
    rebalance_every::Int = 8,
    halo_skin_factor::Real = 1.5,
    dt_sync_every::Int = 1,
    dt_sync_margin::Real = 0.95,
    zero_copy_stats::Bool = true,
    visualize::Bool = isph_visualize(false),
    open_log_file::Bool = isph_open_log(false),
    open_live_viewer::Bool = isph_live_viewer(),
)
    info = dual_gpu_devices()
    if devices === nothing && info.count < 2
        @info "Single CUDA device detected; running Dual-GPU ISPH in virtual dual-partition mode devices=(0, 0)."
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
        SimulationName = "DualGPU_DamBreak3D_ISPH",
        SaveLocation = save_location,
        SimulationTime = simulation_time,
        OutputTimes = min(output_times, simulation_time),
        VisualizeInParaview = visualize,
        ExportSingleVTKHDF = true,
        ExportGridCells = false,
        OpenLogFile = open_log_file,
        GPUUseGraph = true,
        GPUCellSubdivision = 2,
        GPUXCellSubdivision = 4,
        GPUSphericalRowClip = true,
    )

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(SimGeometry, SimMetaData)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = SimMetaData.SimulationName) : nothing
    dual_cfg = devices === nothing ?
        DualGPU(:auto; split_axis, transfer_mode, overlap_communication, rebalance_every,
            halo_skin_factor, dt_sync_every, dt_sync_margin, zero_copy_stats) :
        DualGPU(devices...; split_axis, transfer_mode, overlap_communication, rebalance_every,
            halo_skin_factor, dt_sync_every, dt_sync_margin, zero_copy_stats)

    return try
        RunSimulation(
            SimGeometry = SimGeometry,
            SimMetaData = SimMetaData,
            SimConstants = SimConstants,
            SimKernel = SimKernel,
            SimLogger = SimLogger,
            SimParticles = SimParticles,
            SimViscosity = ArtificialViscosity(α = 0.02),
            SimDensityDiffusion = ZeroDensityDiffusion(),
            SimTimeStepping = ISPHTimeStepping(
                rtol = 2e-3,
                maxiter = 120,
                free_surface = true,
                density_invariant = true,
                boundary_pressure_bc = :adami,
                preconditioner = :jacobi,
                shifting_strength = 0.2,
                max_shift_fraction = 0.05,
            ),
            SimDualGPU = dual_cfg,
            SimLiveViewer = SimLiveViewer,
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
        if SimLiveViewer !== nothing && !isinteractive() && !(stdin isa Base.TTY)
            close(SimLiveViewer)
        end
    end
end

if !@isdefined(RUN_ISPH_CASES_LOADER) || !RUN_ISPH_CASES_LOADER
    run_isph_dual_gpu_dambreak_3d()
end
