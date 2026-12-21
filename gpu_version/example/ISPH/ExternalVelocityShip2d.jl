# 2D paddle-propelled ship hull with native motor & hinge (chrono/12_ExternalVelocity :ship) using GPU ISPH.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/ISPH/ExternalVelocityShip2d.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_ISPHCommon.jl"))
isdefined(@__MODULE__, :reference_geometry) || include(isph_data_dir("chrono_reference.jl"))
isdefined(@__MODULE__, :save_external_velocity_surfaces) || include(isph_data_dir("external_velocity", "output.jl"))

function run_isph_external_velocity_ship_2d(;
    simulation_time = isph_duration(10.0),
    output_interval = 0.01,
    save_location = isph_save_location("ship_2d"),
    visualize::Bool = isph_visualize(false),
    open_log_file::Bool = isph_open_log(false),
    open_live_viewer::Bool = isph_live_viewer(),
    use_graph::Bool = true,
    iterations::Int = 64,
)
    Dimensions = 2
    FloatType = Float32
    dx = 0.005
    name = "Ship2D"

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        g = 9.81,
        c₀ = 20 * sqrt(2 * 9.81 * 0.3),
        CFL = 0.2,
    )

    smoothing_length = sqrt(Dimensions) * dx
    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(smoothing_length),
        η² = FloatType((0.1 * smoothing_length)^2),
    )

    fixture = isph_data_dir("external_velocity", "ship")
    SimulationGeometry = reference_geometry(
        fixture,
        Val(Dimensions),
        FloatType;
        dx = dx,
        origin = (-1.0, 0.0, -1.0),
        weights = Dict(23 => 0.5, 24 => 0.5),
    )

    SimRigidBodyDynamics = RigidBodyDynamics(
        Joints = (HingeJoint(23, 24; Anchor = (1.755, 0, 0.145), Axis = (0, 1, 0)),),
        Velocities = (RigidVelocity(24; Angular = VelocitySeries([0, 2.0], [0.0, 4.0])),),
        Iterations = iterations,
    )

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        NoMDBC,
        StoreLog,
    }(
        SimulationName = name,
        SaveLocation = save_location,
        SimulationTime = simulation_time,
        OutputTimes = min(output_interval, simulation_time),
        VisualizeInParaview = visualize,
        OpenLogFile = open_log_file,
        ExportSingleVTKHDF = true,
        GPUDoublePosition = false,
        GPUBoundaryForces = false,
        GPUUseGraph = use_graph,
        GPURebuildSkin = 0.04,
        GPUClipTimeStepToOutput = true,
    )

    SimViscosity = ArtificialViscosity(α = 0.05; boundary_factor = 1)
    SimDensityDiffusion = ZeroDensityDiffusion()
    SimTimeStepping = ISPHTimeStepping(
        rtol = 1.5e-3,
        maxiter = 120,
        free_surface = true,
        free_surface_detection = :geometric,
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
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = "Ship2D_ISPH") : nothing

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
            SimRigidBodyDynamics = SimRigidBodyDynamics,
            SimLiveViewer = SimLiveViewer,
        )
        save_external_velocity_surfaces(
            SimMetaData.SaveLocation,
            fixture,
            SimulationGeometry,
            name,
            :ship,
        )
        result
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
        if SimLiveViewer !== nothing && !isinteractive() && !(stdin isa Base.TTY)
            close(SimLiveViewer)
        end
    end
end

if !@isdefined(RUN_ISPH_CASES_LOADER) || !RUN_ISPH_CASES_LOADER
    run_isph_external_velocity_ship_2d()
end
