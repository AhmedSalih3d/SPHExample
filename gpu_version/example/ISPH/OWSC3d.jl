# 3D wave-driven oscillating flap with elastic damped hinge (chrono/05_OWSC) using GPU ISPH.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/ISPH/OWSC3d.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_ISPHCommon.jl"))
isdefined(@__MODULE__, :reference_geometry) || include(isph_data_dir("chrono_reference.jl"))
isdefined(@__MODULE__, :regular_piston_motion) || include(isph_data_dir("regular_piston.jl"))

function run_isph_owsc_3d(;
    simulation_time = isph_duration(10.0),
    output_interval = 0.02,
    save_location = isph_save_location("owsc_3d"),
    visualize::Bool = isph_visualize(false),
    open_log_file::Bool = isph_open_log(false),
    open_live_viewer::Bool = isph_live_viewer(),
    use_graph::Bool = true,
    iterations::Int = 32,
)
    Dimensions = 3
    FloatType = Float32
    dx = 0.05

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        g = 9.81,
        c₀ = sqrt(7 * 378385.71429 / 1000),
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(1.2 * sqrt(3) * dx),
        η² = FloatType((0.1 * 1.2 * sqrt(3) * dx)^2),
    )

    fixture = isph_data_dir("owsc")
    flap = FloatingDetails{FloatType}(
        RelativeWeight = 0.461,
        Center = (0.0, 0.0, 0.33),
        Inertia = (27.6, 14.8, 13.1),
    )
    SimulationGeometry = reference_geometry(
        fixture,
        Val(Dimensions),
        FloatType;
        dx = dx,
        origin = (-10.0, -1.0, -0.2),
        weights = Dict(15 => 0.461),
        details = Dict(15 => flap),
    )

    SimRigidBodyDynamics = RigidBodyDynamics(
        Joints = (
            HingeJoint(15; Anchor = (0, 0, 0), Axis = (0, 1, 0), Stiffness = 15, Damping = 100),
        ),
        Iterations = iterations,
    )
    SimMotion, piston_state = regular_piston_motion(
        20,
        Val(Dimensions);
        height = 0.15,
        period = 2.0,
        depth = 1.3,
        duration = simulation_time,
        ramp_periods = 1,
    )

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        NoMDBC,
        StoreLog,
    }(
        SimulationName = "OWSC3D",
        SaveLocation = save_location,
        SimulationTime = simulation_time,
        OutputTimes = min(output_interval, simulation_time),
        VisualizeInParaview = visualize,
        OpenLogFile = open_log_file,
        ExportSingleVTKHDF = true,
        GPUDoublePosition = false,
        GPUBoundaryForces = false,
        GPUUseGraph = use_graph,
        GPUCellSubdivision = 2,
        GPUSphericalRowClip = true,
        GPURebuildSkin = 0.04,
        GPUClipTimeStepToOutput = true,
    )

    SimViscosity = ArtificialViscosity(α = 0.01; boundary_factor = 0)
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
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = "OWSC3D_ISPH") : nothing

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
            SimMotion = SimMotion,
            SimLiveViewer = SimLiveViewer,
        )
        save_reference_surfaces(
            SimMetaData.SaveLocation,
            fixture,
            SimulationGeometry,
            "OWSC3D";
            moving = Dict(20 => (point, time) -> point + SVector(piston_state(time)[1], 0, 0)),
            force_offset = 0.5,
            force_offset_vector = (0, 0, 1.6),
            speed_limit = 0.5,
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
    run_isph_owsc_3d()
end
