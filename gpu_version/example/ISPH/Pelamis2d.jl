# 2D articulated 4-segment Pelamis wave energy converter (chrono/04_Pelamis) using GPU ISPH.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/ISPH/Pelamis2d.jl
using SPHExampleGPU
using StaticArrays: SVector
using CSV

include(joinpath(@__DIR__, "_ISPHCommon.jl"))
isdefined(@__MODULE__, :save_pelamis_surfaces) || include(isph_data_dir("pelamis", "output.jl"))

function run_isph_pelamis_2d(;
    simulation_time = isph_duration(10.0),
    output_interval = 0.05,
    save_location = isph_save_location("pelamis_2d"),
    visualize::Bool = isph_visualize(false),
    open_log_file::Bool = isph_open_log(true),
    open_live_viewer::Bool = isph_live_viewer(),
    use_graph::Bool = true,
    iterations::Int = 32,
)
    Dimensions = 2
    FloatType = Float32
    dx = 0.025
    wave_height = 0.2
    wave_period = 1.5
    water_depth = 1.5

    sound_speed = 20 * sqrt(9.81 * 1.45)
    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        ρ₀ = 1000,
        g = 9.81,
        c₀ = sound_speed,
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(1.1 * sqrt(2) * dx),
        η² = FloatType((0.1 * 1.1 * sqrt(2) * dx)^2),
    )

    groups = (1, 10, 11, 12, 13, 20, 21)
    points = Dict(g => SVector{2, Float64}[] for g in groups)
    densities = Dict(g => FloatType[] for g in groups)
    for row in CSV.File(isph_data_dir("pelamis", "lattice.csv"))
        push!(points[row.group], SVector(2.8 + dx * row.i, -0.1 + dx * row.k))
        push!(densities[row.group], FloatType(row.density))
    end

    Beach = SPHGeometry{Dimensions, FloatType}(points[21]; Density = densities[21], GroupMarker = 21, Type = Fixed)
    Piston = SPHGeometry{Dimensions, FloatType}(points[20]; Density = densities[20], GroupMarker = 20, Type = Moving)
    segments = [
        SPHGeometry{Dimensions, FloatType}(
            points[g];
            Density = densities[g],
            GroupMarker = g,
            Type = Floating,
            Floating = FloatingDetails{FloatType}(RelativeWeight = 0.5),
        )
        for g in 10:13
    ]
    Segment1, Segment2, Segment3, Segment4 = segments
    Water = SPHGeometry{Dimensions, FloatType}(points[1]; Density = densities[1], GroupMarker = 1, Type = Fluid)
    SimulationGeometry = [Beach, Piston, segments..., Water]

    joints = (
        PointLineJoint(Segment1.GroupMarker; Point = (5.8, 0, 1.5), Direction = (0, 0, 1)),
        HingeJoint(Segment1.GroupMarker, Segment2.GroupMarker; Anchor = (7.15, 0, 1.5), Axis = (0, 1, 0)),
        HingeJoint(Segment2.GroupMarker, Segment3.GroupMarker; Anchor = (8.45, 0, 1.5), Axis = (0, 1, 0)),
        HingeJoint(Segment3.GroupMarker, Segment4.GroupMarker; Anchor = (9.75, 0, 1.5), Axis = (0, 1, 0)),
    )
    SimRigidBodyDynamics = RigidBodyDynamics(Joints = joints, Contacts = nothing, Iterations = iterations)

    omega = 2 * pi / wave_period
    wave_number = omega^2 / 9.81
    for _ in 1:50
        kd = wave_number * water_depth
        wave_number -= (9.81 * wave_number * tanh(kd) - omega^2) /
            (9.81 * tanh(kd) + 9.81 * wave_number * water_depth * sech(kd)^2)
    end
    kd = wave_number * water_depth
    transfer = 2 * sinh(kd)^2 / (sinh(kd) * cosh(kd) + kd)
    a1 = wave_height / (2 * transfer)
    a2 = wave_height^2 / (32 * water_depth) * (3 * cosh(kd) / sinh(kd)^3 - 2 / transfer)
    piston_state(t) = (
        a1 * sin(omega * t) + a2 * sin(2 * omega * t),
        a1 * omega * cos(omega * t) + 2 * a2 * omega * cos(2 * omega * t),
    )
    motion_times = collect(0.0:(wave_period / 200):(simulation_time + wave_period))
    motion_states = piston_state.(motion_times)
    PistonMotion = PrescribedMotion(Piston.GroupMarker;
        translation = SampledTrajectory(
            motion_times,
            [(s[1], 0.0) for s in motion_states];
            velocities = [(s[2], 0.0) for s in motion_states],
        ),
        center = (0.0, 0.0),
    )
    WaveGauges = MeasurementConfig(
        water_column_probes = [
            WaterColumnProbe("WG4", (4.0, 0.0); radius = 2 * dx),
            WaterColumnProbe("WG12", (12.0, 0.3); radius = 2 * dx),
        ],
    )

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        NoMDBC,
        StoreLog,
    }(
        SimulationName = "Pelamis2D",
        SaveLocation = save_location,
        SimulationTime = simulation_time,
        OutputTimes = min(output_interval, simulation_time),
        VisualizeInParaview = false,
        OpenLogFile = open_log_file,
        ExportSingleVTKHDF = true,
        GPUDoublePosition = false,
        GPUBoundaryForces = false,
        GPUUseGraph = use_graph,
        GPURebuildSkin = 0.04,
        GPUCellSubdivision = 1,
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
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = "Pelamis2D_ISPH") : nothing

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
            SimMotion = PistonMotion,
            SimMeasurements = WaveGauges,
            SimLiveViewer = SimLiveViewer,
        )
        save_pelamis_surfaces(SimMetaData.SaveLocation, SimulationGeometry; piston_state)
        if visualize
            SimMetaData.VisualizeInParaview = true
            open_pelamis_output(SimMetaData)
        end
        result
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
        if SimLiveViewer !== nothing && !isinteractive() && !(stdin isa Base.TTY)
            close(SimLiveViewer)
        end
    end
end

if !@isdefined(RUN_ISPH_CASES_LOADER) || !RUN_ISPH_CASES_LOADER
    run_isph_pelamis_2d()
end
