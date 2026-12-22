# 2D open-channel current wheel and pulley (chrono/11_CurrentWheelPulley)
# using improved GPU WCSPH (`SalihBC` + `ConservativePressure`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/WCSPH/CurrentWheelPulley2d.jl [wheel|pulley]
using SPHExampleGPU

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))
isdefined(@__MODULE__, :reference_geometry) || include(wcsph_data_dir("chrono_reference.jl"))
isdefined(@__MODULE__, :save_current_wheel_surfaces) || include(wcsph_data_dir("current_wheel", "output.jl"))

function run_wcsph_current_wheel_2d(;
    variant::Symbol = :wheel,
    simulation_time = wcsph_duration(4.0),
    output_interval = 0.01,
    save_location = nothing,
    visualize::Bool = wcsph_visualize(false),
    open_log_file::Bool = wcsph_open_log(false),
    open_live_viewer::Bool = wcsph_live_viewer(),
    use_graph::Bool = true,
    iterations::Int = 32,
)
    Dimensions = 2
    FloatType = Float32
    variant in (:wheel, :pulley) || throw(ArgumentError("choose :wheel or :pulley"))
    name = variant == :wheel ? "CurrentWheel2D" : "CurrentWheelPulley2D"
    dx = 0.0075
    eff_save = save_location === nothing ? wcsph_save_location(lowercase(name)) : save_location

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        g = 9.81,
        c₀ = sqrt(7 * 560571.42857 / 1000),
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(sqrt(2) * dx),
        η² = FloatType((0.1 * sqrt(2) * dx)^2),
    )

    fixture = wcsph_data_dir("current_wheel", string(variant))
    weights = variant == :wheel ? Dict(60 => 1.5) : Dict(60 => 0.5, 61 => 0.5)
    reference_geometry_data = reference_geometry(
        fixture,
        Val(Dimensions),
        FloatType;
        dx = dx,
        origin = (-0.1, 0.0, -0.5),
        weights = weights,
    )

    SimOpenBoundaries = OpenChannel{FloatType}(
        Inlet = -0.0025,
        Outlet = 2.0,
        WaterLevel = 0.3,
        Velocity = 1.0,
        Spacing = dx,
        Duration = simulation_time,
        InletLayers = 5,
        OutletLayers = 8,
    )
    SimulationGeometry = open_channel_geometry(reference_geometry_data, SimOpenBoundaries)

    joints = variant == :wheel ?
        (HingeJoint(60; Anchor = (1, 0, 0.6), Axis = (0, 1, 0)),) :
        (
            HingeJoint(60; Anchor = (1, 0, 0.6), Axis = (0, 1, 0)),
            HingeJoint(61; Anchor = (1.0025, 0, 1.2025), Axis = (0, 1, 0)),
            PulleyJoint(60, 61; Ratio = 0.3 / 0.05),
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
        SimulationName = name,
        SaveLocation = eff_save,
        SimulationTime = simulation_time,
        OutputTimes = min(output_interval, simulation_time),
        VisualizeInParaview = visualize,
        OpenLogFile = open_log_file,
        ExportSingleVTKHDF = true,
        GPUDoublePosition = false,
        GPUBoundaryForces = false,
        GPUFuseCorrector = true,
        GPUUseGraph = use_graph,
        GPUCacheInteractionFields = true,
        GPUTensileInstabilityControl = false,
        GPUClipTimeStepToOutput = true,
    )

    SimViscosity = ArtificialViscosity(α = 0.05; boundary_factor = 0)
    SimDensityDiffusion = LinearDensityDiffusion()
    SimTimeStepping = SymplecticTimeStepping()
    SimConservativePressure = wcsph_free_surface_cp()

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = name * "_WCSPH") : nothing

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
            SimOpenBoundaries = SimOpenBoundaries,
            SimLiveViewer = SimLiveViewer,
        )
        save_current_wheel_surfaces(
            SimMetaData.SaveLocation,
            fixture,
            SimulationGeometry,
            name,
            variant;
            dx = dx,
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
    let args = abspath(PROGRAM_FILE) == abspath(@__FILE__) ? ARGS : String[]
        variant = isempty(args) ? :wheel : Symbol(args[1])
        run_wcsph_current_wheel_2d(; variant)
    end
end
