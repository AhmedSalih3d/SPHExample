# 2D heaving point absorber with spring / Coulomb PTO (chrono/10_PointAbsorber) using GPU ISPH.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/ISPH/PointAbsorber2d.jl [direct|point_line|spring|coulomb]
using SPHExampleGPU

include(joinpath(@__DIR__, "_ISPHCommon.jl"))
isdefined(@__MODULE__, :reference_geometry) || include(isph_data_dir("chrono_reference.jl"))
isdefined(@__MODULE__, :regular_piston_motion) || include(isph_data_dir("regular_piston.jl"))

function run_isph_point_absorber_2d(;
    variant::Symbol = :direct,
    simulation_time = isph_duration(10.0),
    output_interval = 0.05,
    save_location = nothing,
    visualize::Bool = isph_visualize(false),
    open_log_file::Bool = isph_open_log(false),
    open_live_viewer::Bool = isph_live_viewer(),
    use_graph::Bool = true,
    iterations::Int = 32,
)
    Dimensions = 2
    FloatType = Float32

    variant in (:direct, :point_line, :spring, :coulomb) ||
        throw(ArgumentError("unknown point absorber variant: $variant"))
    names = (;
        direct = "PointAbsorber2D",
        point_line = "PointAbsorberLine2D",
        spring = "PointAbsorberSpring2D",
        coulomb = "PointAbsorberCoulomb2D",
    )
    name = getproperty(names, variant)
    dx = 0.01
    eff_save = save_location === nothing ? isph_save_location(lowercase(name)) : save_location

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        g = 9.81,
        c₀ = sqrt(7 * 213017.14286 / 1000),
        CFL = 0.2,
    )
    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(1.2 * sqrt(2) * dx),
        η² = FloatType((0.1 * 1.2 * sqrt(2) * dx)^2),
    )

    fixture = isph_data_dir("point_absorber")
    constraints = variant == :point_line ?
        nothing :
        FloatingConstraints{Dimensions, FloatType}(
            TranslationLocks = (true, false),
            RotationLocks = (true,),
        )
    links = if variant == :spring
        (
            LinearSpring{Dimensions, FloatType}(
                Anchor = (2, 0),
                Attachment = (2, 0.325),
                Stiffness = 100,
                Damping = 500,
                RestLength = 0.325,
            ),
        )
    elseif variant == :coulomb
        (
            CoulombDamper{Dimensions, FloatType}(
                Anchor = (2, 0),
                Attachment = (2, 0.325),
                Force = 10,
                RestLength = 0.325,
            ),
        )
    else
        ()
    end
    body = FloatingDetails{FloatType}(
        RelativeWeight = 0.5,
        Constraints = constraints,
        Springs = links,
    )
    SimulationGeometry = reference_geometry(
        fixture,
        Val(Dimensions),
        FloatType;
        dx = dx,
        origin = (-0.2, 0.0, -0.05),
        weights = Dict(60 => 0.5),
        details = Dict(60 => body),
    )

    SimRigidBodyDynamics = variant == :point_line ?
        RigidBodyDynamics(
            Joints = (
                PointLineJoint(60; Point = (2, 0, 0.4), Direction = (0, 0, 1), LockRotation = true),
            ),
            Iterations = iterations,
        ) :
        nothing
    SimMotion, piston_state = regular_piston_motion(
        20,
        Val(Dimensions);
        height = 0.1,
        period = 1.2,
        depth = 0.4,
        duration = simulation_time,
        ramp_periods = 1,
    )
    SimMeasurements = MeasurementConfig(
        water_column_probes = [WaterColumnProbe("WG1", (1.0, 0.0); radius = 2 * dx)],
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
        SaveLocation = eff_save,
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

    SimViscosity = ArtificialViscosity(α = 0.01; boundary_factor = 0)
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
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = name * "_ISPH") : nothing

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
            SimMeasurements = SimMeasurements,
            SimLiveViewer = SimLiveViewer,
        )
        save_reference_surfaces(
            SimMetaData.SaveLocation,
            fixture,
            SimulationGeometry,
            name;
            moving = Dict(20 => (point, time) -> point + SVector(piston_state(time)[1], 0, 0)),
            force_offset = 0.3,
            fluid_alpha = 2 * dx,
            speed_limit = 1.0,
            detail_view = true,
            direct_heave_weight = variant == :point_line ?
                nothing :
                Float64(FloatType(0.5) * SimConstants.m₀ * FloatType(527) * SimConstants.g),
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
    let args = abspath(PROGRAM_FILE) == abspath(@__FILE__) ? ARGS : String[]
        variant = isempty(args) ? :direct : Symbol(args[1])
        run_isph_point_absorber_2d(; variant)
    end
end
