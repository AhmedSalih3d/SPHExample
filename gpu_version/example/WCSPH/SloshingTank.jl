# 2D rolling sloshing tank (DualSPHysics 05_SloshingTank) using improved GPU WCSPH
# (`SalihBC` + `ConservativePressure`, driven via `PrescribedMotion` rotation).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/WCSPH/SloshingTank.jl
using SPHExampleGPU
using StaticArrays: SVector

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))
isdefined(@__MODULE__, :sloshing_tank_geometry) || include_example_definitions!(@__MODULE__, "SloshingTank.jl")

function run_wcsph_sloshing_tank(;
    driving_mode = :rotation,
    FloatType = Float32,
    dx = 0.002,
    simulation_time = wcsph_duration(8.35),
    output_interval = 0.01,
    save_location = wcsph_save_location("sloshing_tank_$(driving_mode)"),
    visualize::Bool = wcsph_visualize(true),
    open_log_file::Bool = wcsph_open_log(true),
    open_live_viewer::Bool = wcsph_live_viewer(),
    use_graph::Bool = true,
    measurements::Bool = true,
)
    driving_mode in (:rotation, :acceleration) ||
        throw(ArgumentError("driving_mode must be :rotation or :acceleration"))

    Dimensions = 2
    T = FloatType
    motion_path = wcsph_data_dir("sloshing_tank", "CaseSloshingMotionData.dat")
    acceleration_path = wcsph_data_dir("sloshing_tank", "CaseSloshingAccData.csv")
    rotation = driving_mode == :rotation ? sloshing_tank_rotation(; motion_path) : nothing
    prescribed_motion = rotation === nothing ? nothing :
        PrescribedMotion(1; rotation = SampledTrajectory(rotation.times, rotation.angles), center = Tuple(rotation.center))
    force = driving_mode == :acceleration ? sloshing_tank_force(T; acceleration_path) : nothing

    case = sloshing_tank_geometry(; dx, FloatType, driving_mode)
    trajectory = rotation === nothing ? nothing : t -> rotation_position(rotation, (-0.4461, 0.093), t)
    SimMeasurements = measurements ?
        MeasurementConfig(
            pressure_probes = [MeasurementProbe("left_wall_pressure", (-0.4461, 0.093); trajectory)],
            water_column_probes = rotation === nothing ?
                [
                    WaterColumnProbe(name, (x, 0.0); radius = 2 * dx)
                    for (name, x) in (("left_level", -0.44), ("center_level", 0.0), ("right_level", 0.44))
                ] :
                WaterColumnProbe[],
        ) :
        nothing

    SimMetaData = SimulationMetaData{
        Dimensions,
        T,
        NoShifting,
        NoKernelOutput,
        SalihBC,
        StoreLog,
    }(
        SimulationName = "SloshingTank_WCSPH",
        SaveLocation = save_location,
        SimulationTime = simulation_time,
        OutputTimes = min(output_interval, simulation_time),
        VisualizeInParaview = visualize,
        ExportSingleVTKHDF = true,
        OpenLogFile = open_log_file,
        GPUUseGraph = use_graph,
        GPUDoublePosition = false,
        GPUCellSubdivision = 1,
        GPUCacheInteractionFields = true,
        GPUBoundaryForces = false,
        GPUFuseCorrector = true,
        GPUTensileInstabilityControl = false,
        ExportGridCells = true,
    )

    SimViscosity = ArtificialViscosity(α = 0.05)
    SimDensityDiffusion = ComplexDensityDiffusion()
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
            SimKernel = case.kernel,
            SimLogger = SimLogger,
            SimTimeStepping = SimTimeStepping,
            SimViscosity = SimViscosity,
            SimDensityDiffusion = SimDensityDiffusion,
            SimConservativePressure = SimConservativePressure,
            SimMotion = prescribed_motion,
            SimExternalForces = force,
            SimMeasurements = SimMeasurements,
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
    run_wcsph_sloshing_tank()
end
