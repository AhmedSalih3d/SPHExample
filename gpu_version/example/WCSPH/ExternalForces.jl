# 3D container with central sphere under external linear & angular body forces (04_ExternalForces)
# using improved GPU WCSPH (`SalihBC` + `ConservativePressure`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/WCSPH/ExternalForces.jl
using SPHExampleGPU
using StaticArrays: SVector

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))
isdefined(@__MODULE__, :external_forces_3d_geometry) || include_example_definitions!(@__MODULE__, "ExternalForces.jl")

function run_wcsph_external_forces_3d(;
    FloatType = Float32,
    dx = 0.02,
    simulation_time = wcsph_duration(5.0),
    output_interval = 0.02,
    visualize::Bool = wcsph_visualize(true),
    open_log_file::Bool = wcsph_open_log(true),
    open_live_viewer::Bool = wcsph_live_viewer(),
    use_graph::Bool = true,
    save_location = wcsph_save_location("external_forces_3d"),
)
    Dimensions = 3
    T = FloatType
    case = external_forces_3d_geometry(; dx, FloatType)

    SimKernel = SPHKernelInstance{Dimensions, T}(
        WendlandC2();
        h = T(sqrt(3) * dx),
    )

    SimMetaData = SimulationMetaData{
        Dimensions,
        T,
        NoShifting,
        NoKernelOutput,
        SalihBC,
        StoreLog,
    }(
        SimulationName = "ExternalForces3D_WCSPH",
        SaveLocation = save_location,
        SimulationTime = simulation_time,
        OutputTimes = min(output_interval, simulation_time),
        VisualizeInParaview = visualize,
        OpenLogFile = open_log_file,
        GPUUseGraph = use_graph,
        GPUCellSubdivision = 2,
        GPUSphericalRowClip = true,
        GPUCacheInteractionFields = false,
        GPUBoundaryForces = false,
        GPUFuseCorrector = true,
        GPUTensileInstabilityControl = false,
        ExportSingleVTKHDF = true,
    )

    SimViscosity = ArtificialViscosity(α = 0.1)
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
            SimViscosity = SimViscosity,
            SimDensityDiffusion = SimDensityDiffusion,
            SimTimeStepping = SimTimeStepping,
            SimConservativePressure = SimConservativePressure,
            SimExternalForces = case.forces,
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
    run_wcsph_external_forces_3d()
end
