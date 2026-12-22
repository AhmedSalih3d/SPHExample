# 3D water-driven mill wheel with five damped hinges (chrono/08_WaterMill)
# using improved GPU WCSPH (`SalihBC` + `ConservativePressure`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/WCSPH/WaterMill3d.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))
isdefined(@__MODULE__, :reference_geometry) || include(wcsph_data_dir("chrono_reference.jl"))

function run_wcsph_water_mill_3d(;
    simulation_time = wcsph_duration(5.0),
    output_interval = 0.01,
    save_location = wcsph_save_location("water_mill_3d"),
    visualize::Bool = wcsph_visualize(false),
    open_log_file::Bool = wcsph_open_log(false),
    open_live_viewer::Bool = wcsph_live_viewer(),
    use_graph::Bool = true,
    iterations::Int = 32,
)
    Dimensions = 3
    FloatType = Float32
    dx = 0.025

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        g = 9.81,
        c₀ = sqrt(7 * 3363821.7332 / 1000),
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(1.5 * sqrt(3) * dx),
        η² = FloatType((0.1 * 1.5 * sqrt(3) * dx)^2),
    )

    fixture = wcsph_data_dir("water_mill")
    SimulationGeometry = reference_geometry(
        fixture,
        Val(Dimensions),
        FloatType;
        dx = dx,
        origin = (0.0, 0.0, -0.3),
        weights = Dict(g => 0.04 for g in 11:15),
    )

    joints = (
        HingeJoint(11; Anchor = (5.5, 0, 3.0), Axis = (0, 1, 0), Damping = 500),
        HingeJoint(11, 12; Anchor = (5.5, 0, 1.1), Axis = (0, 1, 0), Damping = 100),
        HingeJoint(11, 13; Anchor = (5.5, 0, 4.8), Axis = (0, 1, 0), Damping = 100),
        HingeJoint(11, 14; Anchor = (7.35, 0, 3.0), Axis = (0, 1, 0), Damping = 100),
        HingeJoint(11, 15; Anchor = (3.65, 0, 3.0), Axis = (0, 1, 0), Damping = 100),
    )
    SimRigidBodyDynamics = RigidBodyDynamics(Joints = joints, Iterations = iterations)

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        SalihBC,
        StoreLog,
    }(
        SimulationName = "WaterMill3D",
        SaveLocation = save_location,
        SimulationTime = simulation_time,
        OutputTimes = min(output_interval, simulation_time),
        VisualizeInParaview = visualize,
        OpenLogFile = open_log_file,
        ExportSingleVTKHDF = true,
        GPUDoublePosition = false,
        GPUBoundaryForces = false,
        GPUFuseCorrector = true,
        GPUUseGraph = use_graph,
        GPUCellSubdivision = 2,
        GPUSphericalRowClip = true,
        GPUCacheInteractionFields = false,
        GPUTensileInstabilityControl = false,
        GPUClipTimeStepToOutput = true,
    )

    SimViscosity = ArtificialViscosity(α = 0.01; boundary_factor = 1)
    SimDensityDiffusion = LinearDensityDiffusion()
    SimTimeStepping = SymplecticTimeStepping()
    SimConservativePressure = wcsph_free_surface_cp()

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = "WaterMill3D_WCSPH") : nothing

    return try
        result = RunSimulation(
            SimGeometry = SimulationGeometry,
            SimMetaData = SimMetaData,
            SimConstants = SimConstants,
            SimParticles = SimParticles,
            SimKernel = SimKernel,
            SimLogger = SimLogger,
            SimViscosity = SimViscosity,
            SimDensityDiffusion = SimDensityDiffusion,
            SimTimeStepping = SimTimeStepping,
            SimConservativePressure = SimConservativePressure,
            SimRigidBodyDynamics = SimRigidBodyDynamics,
            SimLiveViewer = SimLiveViewer,
        )
        save_reference_surfaces(
            SimMetaData.SaveLocation,
            fixture,
            SimulationGeometry,
            "WaterMill3D";
            force_offset = 0.6,
            force_offset_vector = (0, 0, 1.0),
            speed_limit = 8.0,
        )
        result
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
        if SimLiveViewer !== nothing && !isinteractive() && !(stdin isa Base.TTY)
            close(SimLiveViewer)
        end
    end
end

if !@isdefined(RUN_WCSPH_CASES_LOADER) || !RUN_WCSPH_CASES_LOADER
    run_wcsph_water_mill_3d()
end
