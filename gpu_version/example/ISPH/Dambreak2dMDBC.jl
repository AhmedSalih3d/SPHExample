# 2D dam break with generated particles and mDBC ghost nodes using GPU ISPH.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/ISPH/Dambreak2dMDBC.jl
using SPHExampleGPU
using Meshes
using StructArrays
using StaticArrays: SVector

include(joinpath(@__DIR__, "_ISPHCommon.jl"))
isdefined(@__MODULE__, :dam_break_2d_polygons) || include_example_definitions!(@__MODULE__, "Dambreak2dMDBC.jl")

function run_isph_dambreak_2d(;
    dx = 0.01,
    duration = isph_duration(2.0),
    output_interval = 0.01,
    save_location = isph_save_location("dambreak_2d_mdbc"),
    open_paraview::Bool = isph_visualize(true),
    open_log_file::Bool = isph_open_log(true),
    open_live_viewer::Bool = isph_live_viewer(),
)
    Dimensions = 2
    FloatType = Float32

    SimConstants = SimulationConstants{FloatType}(
        dx = dx,
        c₀ = 88.14487860902641,
        δᵩ = 0.1,
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        dx = SimConstants.dx,
    )

    polygons = dam_break_2d_polygons()
    regions = [
        ParticleRegion("Bound", polygons.tank, Fixed),
        ParticleRegion("Fluid", polygons.water, Fluid),
    ]
    sampled = sample_particles(regions, SimConstants.dx)
    positions(name) = only(r.positions for r in sampled if r.name == name)
    water_level = maximum(last, positions("Fluid"))

    wall_positions = positions("Bound")
    spacing = SimConstants.dx
    mirror_x(x) = x < spacing / 2 ? spacing - x : x > 4 - spacing / 2 ? 8 - spacing - x : x
    ghosts = [
        SVector(mirror_x(x[1]), x[2] < spacing / 2 ? spacing - x[2] : x[2])
        for x in wall_positions
    ]

    FixedBoundary = SPHGeometry{Dimensions, FloatType}(
        Particles = particle_struct_array(
            wall_positions,
            SimConstants.ρ₀;
            GhostPoints = ghosts,
            GhostNormals = ghosts .- wall_positions,
        ),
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

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        SimpleMDBC,
        StoreLog,
    }(
        SimulationName = "DamBreak2D_ISPH",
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
        pressure_incremental = false,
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
    run_isph_dambreak_2d()
end
