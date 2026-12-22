# 2D shifted-periodic dam break (DualSPHysics 02_Periodicity) using improved GPU WCSPH
# (`SalihBC` + `ConservativePressure`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/WCSPH/Periodicity2d.jl
using SPHExampleGPU
using StaticArrays: SVector

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))
isdefined(@__MODULE__, :periodicity_2d_geometry) || include_example_definitions!(@__MODULE__, "Periodicity2d.jl")

function run_wcsph_periodicity_2d(;
    FloatType = Float32,
    dx = 0.002,
    simulation_time = wcsph_duration(6.0),
    output_interval = 0.06,
    save_location = wcsph_save_location("periodicity_2d"),
    visualize::Bool = wcsph_visualize(true),
    open_log_file::Bool = wcsph_open_log(true),
    open_live_viewer::Bool = wcsph_live_viewer(),
    use_graph::Bool = true,
    fixed_grid::Bool = true,
)
    Dimensions = 2
    T = FloatType
    case = periodicity_2d_geometry(; dx, FloatType)

    SimKernel = SPHKernelInstance{Dimensions, T}(
        WendlandC2();
        h = T(0.866025 * sqrt(2) * dx),
    )

    SimMetaData = SimulationMetaData{
        Dimensions,
        T,
        NoShifting,
        NoKernelOutput,
        SalihBC,
        StoreLog,
    }(
        SimulationName = "Periodicity2D_WCSPH",
        SaveLocation = save_location,
        SimulationTime = simulation_time,
        OutputTimes = min(output_interval, simulation_time),
        VisualizeInParaview = visualize,
        ExportSingleVTKHDF = true,
        OpenLogFile = open_log_file,
        Periodicity = case.periodicity,
        GPUFixedGrid = fixed_grid,
        GPUGridExpansion = fixed_grid ? ((false, false), (true, true)) : ((false, false), (false, false)),
        GPUUseGraph = use_graph,
        GPUDoublePosition = false,
        GPUCellSubdivision = 1,
        GPUCacheInteractionFields = true,
        GPUBoundaryForces = false,
        GPUFuseCorrector = true,
        GPUTensileInstabilityControl = false,
        ExportGridCells = true,
    )

    SimViscosity = case.viscosity
    SimDensityDiffusion = LinearDensityDiffusion()
    SimTimeStepping = SymplecticTimeStepping()
    SimConservativePressure = wcsph_free_surface_cp()

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(case.geometry, SimMetaData)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = SimMetaData.SimulationName) : nothing

    return try
        RunSimulation(
            SimGeometry = case.geometry,
            SimMetaData = SimMetaData,
            SimParticles = SimParticles,
            SimConstants = case.constants,
            SimKernel = SimKernel,
            SimLogger = SimLogger,
            SimTimeStepping = SimTimeStepping,
            SimViscosity = SimViscosity,
            SimDensityDiffusion = SimDensityDiffusion,
            SimConservativePressure = SimConservativePressure,
            SimLiveViewer = SimLiveViewer,
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
        if SimLiveViewer !== nothing && !isinteractive() && !(stdin isa Base.TTY)
            close(SimLiveViewer)
        end
    end
end

if !@isdefined(RUN_WCSPH_CASES_LOADER) || !RUN_WCSPH_CASES_LOADER
    run_wcsph_periodicity_2d()
end
