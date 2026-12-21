# 2D hydrostatic still-water tank with bottom wedge and central square obstacle using GPU ISPH.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/ISPH/StillWedgeMiddleSquareMDBC.jl
using SPHExampleGPU
using StructArrays
using Meshes

include(joinpath(@__DIR__, "_ISPHCommon.jl"))
isdefined(@__MODULE__, :still_wedge_2d_polygons) || include_example_definitions!(@__MODULE__, "StillWedgeMDBC.jl")
isdefined(@__MODULE__, :still_wedge_middle_square_polygons) || include_example_definitions!(@__MODULE__, "StillWedgeMiddleSquareMDBC.jl")

function run_isph_still_wedge_middle_square(;
    dx = 0.02,
    duration = isph_duration(4.0),
    output_interval = 0.01,
    save_location = isph_save_location("still_wedge_middle_square_2d"),
    open_paraview::Bool = isph_visualize(true),
    open_log_file::Bool = isph_open_log(true),
    open_live_viewer::Bool = isph_live_viewer(),
)
    Dimensions = 2
    FloatType = Float32

    SimConstants = SimulationConstants{FloatType}(
        dx = dx,
        c₀ = 42.48576250492629,
        δᵩ = 0.1,
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        dx = SimConstants.dx,
    )

    polygons = still_wedge_middle_square_polygons()
    regions = [
        ParticleRegion("Bound", Multi([polygons.tank, polygons.square]), Fixed),
        ParticleRegion("Fluid", polygons.water, Fluid),
    ]
    sampled = sample_particles(regions, SimConstants.dx)
    positions(name) = only(r.positions for r in sampled if r.name == name)
    water_level = maximum(last, positions("Fluid"))

    FixedBoundary = SPHGeometry{Dimensions, FloatType}(
        Particles = particle_struct_array(positions("Bound"), SimConstants.ρ₀),
        GroupMarker = 1,
        Type = Fixed,
    )
    Water = SPHGeometry{Dimensions, FloatType}(
        Particles = StructArray((
            Position = positions("Fluid"),
            Density = hydrostatic_density(positions("Fluid"), SimConstants; water_level),
        )),
        GroupMarker = 2,
        Type = Fluid,
    )
    SimulationGeometry = [FixedBoundary, Water]

    normals_dir = isph_input_dir("still_wedge_middle_square_mdbc")
    normals_file = joinpath(normals_dir, "StillWedge_MiddleSquare_Dp$(SimConstants.dx)_GhostNodes.csv")
    use_mdbc = isfile(normals_file)
    BMode = use_mdbc ? SimpleMDBC : NoMDBC

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        BMode,
        StoreLog,
    }(
        SimulationName = "StillWedgeMiddleSquare_ISPH",
        SaveLocation = save_location,
        SimulationTime = duration,
        OutputTimes = min(output_interval, duration),
        VisualizeInParaview = open_paraview,
        ExportSingleVTKHDF = true,
        ExportGridCells = true,
        OpenLogFile = open_log_file,
        GPURebuildSkin = 0.04,
    )

    SimViscosity = ArtificialViscosity(α = 0.02)
    SimDensityDiffusion = ZeroDensityDiffusion()
    SimTimeStepping = ISPHTimeStepping(
        rtol = 1e-3,
        maxiter = 150,
        free_surface = true,
        free_surface_detection = :geometric,
        density_invariant = true,
        boundary_pressure_bc = :adami,
        preconditioner = :jacobi,
        shifting_strength = 0.2,
        max_shift_fraction = 0.05,
        pressure_incremental = true,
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
            SimKernel = SimKernel,
            SimLogger = SimLogger,
            SimParticles = SimParticles,
            SimViscosity = SimViscosity,
            SimDensityDiffusion = SimDensityDiffusion,
            SimTimeStepping = SimTimeStepping,
            ParticleNormalsPath = use_mdbc ? normals_file : nothing,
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
    run_isph_still_wedge_middle_square()
end
