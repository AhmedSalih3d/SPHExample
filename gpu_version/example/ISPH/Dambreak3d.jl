# 3D dam break simulation on the GPU using matrix-free ISPH.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/ISPH/Dambreak3d.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_ISPHCommon.jl"))

function run_isph_dambreak_3d(;
    dx = 0.0085,
    duration = isph_duration(1.6),
    output_interval = 0.01,
    save_location = isph_save_location("dambreak_3d"),
    open_paraview::Bool = isph_visualize(true),
    open_log_file::Bool = isph_open_log(true),
    open_live_viewer::Bool = isph_live_viewer(),
)
    Dimensions = 3
    FloatType = Float32

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        c₀ = 33.14,
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(sqrt(3 * dx^2)),
    )

    input_dir = isph_input_dir("dam_break_3d")
    FixedBoundary = SPHGeometry{Dimensions, FloatType}(
        CSVFile = joinpath(input_dir, "DamBreak3d_Dp$(dx)_Bound.csv"),
        GroupMarker = 1,
        Type = Fixed,
    )
    Water = SPHGeometry{Dimensions, FloatType}(
        CSVFile = joinpath(input_dir, "DamBreak3d_Dp$(dx)_Fluid.csv"),
        GroupMarker = 2,
        Type = Fluid,
    )
    SimulationGeometry = [FixedBoundary, Water]

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        NoMDBC,
        StoreLog,
    }(
        SimulationName = "DamBreak3D_ISPH",
        SaveLocation = save_location,
        SimulationTime = duration,
        OutputTimes = min(output_interval, duration),
        VisualizeInParaview = open_paraview,
        ExportSingleVTKHDF = true,
        ExportGridCells = true,
        OpenLogFile = open_log_file,
        GPUCellSubdivision = 2,
        GPUXCellSubdivision = 4,
        GPUSphericalRowClip = true,
        GPURebuildSkin = 0.04,
        GPUDoublePosition = false,
    )

    SimViscosity = ArtificialViscosity(α = 0.1)
    SimDensityDiffusion = ZeroDensityDiffusion()
    SimTimeStepping = ISPHTimeStepping(
        rtol = 2e-3,
        maxiter = 120,
        free_surface = true,
        free_surface_detection = :kernel_sum,
        density_invariant = true,
        boundary_pressure_bc = :adami,
        preconditioner = :jacobi,
        shifting_strength = 0.2,
        max_shift_fraction = 0.05,
    )

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = SimMetaData.SimulationName) : nothing

    return try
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
    run_isph_dambreak_3d()
end
