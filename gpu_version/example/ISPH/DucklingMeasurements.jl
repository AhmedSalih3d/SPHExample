# 3D duckling tank with pressure, velocity, water-column, and free-surface probes using GPU ISPH.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/ISPH/DucklingMeasurements.jl
using SPHExampleGPU

include(joinpath(@__DIR__, "_ISPHCommon.jl"))

function run_isph_duckling_measurements(;
    dx = 0.01,
    duration = isph_duration(1.0),
    output_interval = 0.02,
    save_location = isph_save_location("duckling_measurements"),
    open_paraview::Bool = isph_visualize(true),
    open_log_file::Bool = isph_open_log(false),
    open_live_viewer::Bool = isph_live_viewer(),
)
    Dimensions = 3
    FloatType = Float32

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        c₀ = 23.43842998154953,
        δᵩ = 0.1,
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(1.5 * SimConstants.dx),
    )

    input_dir = isph_input_dir("case_duckling_mdbc")
    FixedBoundary = SPHGeometry{Dimensions, FloatType}(
        CSVFile = joinpath(input_dir, "CaseDuckling_Dp$(SimConstants.dx)_Bound_MDBC.csv"),
        GroupMarker = 1,
        Type = Fixed,
    )
    Water = SPHGeometry{Dimensions, FloatType}(
        CSVFile = joinpath(input_dir, "CaseDuckling_Dp$(SimConstants.dx)_Fluid_MDBC.csv"),
        GroupMarker = 2,
        Type = Fluid,
    )
    SimulationGeometry = [FixedBoundary, Water]

    SimMeasurements = MeasurementConfig(
        pressure_probes = [
            MeasurementProbe("front_pressure", (0.15, 0.25, 0.10)),
            MeasurementProbe("wake_pressure", (0.35, 0.25, 0.10)),
        ],
        velocity_probes = [
            MeasurementProbe("front_velocity", (0.15, 0.25, 0.10)),
            MeasurementProbe("wake_velocity", (0.35, 0.25, 0.10)),
        ],
        water_column_probes = [
            WaterColumnProbe("left_column", (0.10, 0.25, 0.0); radius = 0.05),
            WaterColumnProbe("center_column", (0.25, 0.25, 0.0)),
            WaterColumnProbe("right_column", (0.40, 0.25, 0.0); radius = 0.05),
        ],
        free_surface = FreeSurfaceDomain(
            (0.0, 0.0, 0.0),
            (0.5, 0.5, 0.0),
            0.05,
        ),
        vertical_axis = 3,
        sample_every = 5,
    )

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        SimpleMDBC,
        StoreLog,
    }(
        SimulationName = "DucklingMeasurements_ISPH",
        SaveLocation = save_location,
        SimulationTime = duration,
        OutputTimes = min(output_interval, duration),
        VisualizeInParaview = open_paraview,
        ExportSingleVTKHDF = true,
        ExportGridCells = false,
        OpenLogFile = open_log_file,
        GPUCellSubdivision = 2,
        GPUSphericalRowClip = true,
        GPURebuildSkin = 0.04,
    )

    SimViscosity = ArtificialViscosity(α = 0.02)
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
            SimLogger = SimLogger,
            SimParticles = SimParticles,
            SimKernel = SimKernel,
            SimViscosity = SimViscosity,
            SimDensityDiffusion = SimDensityDiffusion,
            SimTimeStepping = SimTimeStepping,
            ParticleNormalsPath = joinpath(input_dir, "CaseDuckling_Dp$(SimConstants.dx)_GhostNodes.csv"),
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

if !@isdefined(RUN_ISPH_CASES_LOADER) || !RUN_ISPH_CASES_LOADER
    run_isph_duckling_measurements()
end
