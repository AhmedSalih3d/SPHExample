# 3D sinusoidal piston wavemaker and sloping beach (DualSPHysics 06_Wavemaker)
# using improved GPU WCSPH (`SalihBC` + `ConservativePressure`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/WCSPH/Wavemaker3d.jl
using SPHExampleGPU
using StaticArrays: SVector

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))
isdefined(@__MODULE__, :wavemaker_geometry) || include(joinpath(WCSPH_EXAMPLE_DIR, "Wavemaker", "WavemakerSetup.jl"))

function run_wcsph_wavemaker_3d(;
    FloatType = Float32,
    dx = 0.02,
    simulation_time = wcsph_duration(10.0),
    output_interval = 0.1,
    save_location = wcsph_save_location("wavemaker_3d"),
    visualize::Bool = wcsph_visualize(true),
    open_log_file::Bool = wcsph_open_log(true),
    open_live_viewer::Bool = wcsph_live_viewer(),
    use_graph::Bool = true,
)
    Dimensions = 3
    T = FloatType

    case = wavemaker_geometry(; dx)
    piston_motion = wavemaker_motion()
    sampled_depth = case.water_level - minimum(last, case.positions.water)

    SimConstants = SimulationConstants{T}(Dimensions;
        dx = dx,
        ρ₀ = 1000.0,
        g = 9.81,
        c₀ = 20 * sqrt(9.81 * sampled_depth),
        CFL = 0.2,
        δᵩ = 0.1,
    )

    h = 1.5 * sqrt(3) * dx
    SimKernel = SPHKernelInstance{Dimensions, T}(
        WendlandC2();
        h = T(h),
        η² = T((0.1 * h)^2),
    )

    FixedBoundary = SPHGeometry{Dimensions, T}(;
        Particles = particle_struct_array(case.positions.fixed, SimConstants.ρ₀),
        GroupMarker = 1,
        Type = Fixed,
    )
    Piston = SPHGeometry{Dimensions, T}(;
        Particles = particle_struct_array(case.positions.piston, SimConstants.ρ₀),
        GroupMarker = 2,
        Type = Moving,
    )
    Water = SPHGeometry{Dimensions, T}(
        case.positions.water;
        Density = hydrostatic_density(case.positions.water, SimConstants; water_level = case.water_level),
        GroupMarker = 3,
        Type = Fluid,
    )
    SimulationGeometry = [FixedBoundary, Piston, Water]

    SimMetaData = SimulationMetaData{
        Dimensions,
        T,
        NoShifting,
        NoKernelOutput,
        SalihBC,
        StoreLog,
    }(
        SimulationName = "Wavemaker3D_WCSPH",
        SaveLocation = save_location,
        SimulationTime = simulation_time,
        OutputTimes = min(output_interval, simulation_time),
        VisualizeInParaview = visualize,
        ExportSingleVTKHDF = true,
        ExportGridCells = false,
        OpenLogFile = open_log_file,
        Periodicity = case.periodicity,
        GPUUseGraph = use_graph,
        GPUDoublePosition = false,
        GPUPeriodicCellCoordinates = false,
        GPUPeriodicImages = false,
        GPUCellSubdivision = 1,
        GPUCacheInteractionFields = false,
        GPUTensileInstabilityControl = false,
        GPUBoundaryForces = false,
        GPUFuseCorrector = true,
    )

    SimViscosity = ArtificialViscosity(α = 0.02)
    SimDensityDiffusion = FourtakasDensityDiffusion()
    SimTimeStepping = SymplecticTimeStepping()
    SimConservativePressure = wcsph_free_surface_cp()

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)
    save_wavemaker_geometry(SimMetaData.SaveLocation, case, SimulationGeometry)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = SimMetaData.SimulationName) : nothing

    return try
        RunSimulation(
            SimGeometry = SimulationGeometry,
            SimMetaData = SimMetaData,
            SimConstants = SimConstants,
            SimKernel = SimKernel,
            SimLogger = SimLogger,
            SimParticles = SimParticles,
            SimViscosity = SimViscosity,
            SimDensityDiffusion = SimDensityDiffusion,
            SimTimeStepping = SimTimeStepping,
            SimConservativePressure = SimConservativePressure,
            SimMotion = piston_motion,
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
    run_wcsph_wavemaker_3d()
end
