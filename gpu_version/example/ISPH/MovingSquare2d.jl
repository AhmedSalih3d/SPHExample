# 2D moving square in a closed fluid domain using matrix-free multigrid GPU ISPH.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/ISPH/MovingSquare2d.jl
import StaticArrays: SVector
using SPHExampleGPU
using Meshes
using StructArrays

include(joinpath(@__DIR__, "_ISPHCommon.jl"))
isdefined(@__MODULE__, :moving_square_2d_polygons) || include_example_definitions!(@__MODULE__, "MovingSquare2d.jl")

function run_isph_moving_square_2d(;
    dx = 0.02,
    duration = isph_duration(2.5),
    output_interval = 0.01,
    save_location = isph_save_location("moving_square_2d"),
    open_paraview::Bool = isph_visualize(true),
    open_log_file::Bool = isph_open_log(true),
    open_live_viewer::Bool = isph_live_viewer(),
)
    Dimensions = 2
    FloatType = Float32

    SimConstants = SimulationConstants{FloatType}(
        dx = dx,
        c₀ = 10,
        δᵩ = 0.1,
        g = 0,
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(1.3 * sqrt(2) * SimConstants.dx),
    )

    polygons = moving_square_2d_polygons(; wall_thickness = 4 * dx)
    regions = [
        ParticleRegion("Fixed", polygons.tank, Fixed),
        ParticleRegion("Square", polygons.square, Moving),
        ParticleRegion("Fluid", polygons.water, Fluid),
    ]
    sampled = sample_particles(regions, SimConstants.dx)
    positions(name) = only(r.positions for r in sampled if r.name == name)

    FixedBoundary = SPHGeometry{Dimensions, FloatType}(
        Particles = particle_struct_array(positions("Fixed"), SimConstants.ρ₀),
        GroupMarker = 1,
        Type = Fixed,
    )
    Water = SPHGeometry{Dimensions, FloatType}(
        Particles = particle_struct_array(positions("Fluid"), SimConstants.ρ₀),
        GroupMarker = 2,
        Type = Fluid,
    )
    MovingSquare = SPHGeometry{Dimensions, FloatType}(
        Particles = particle_struct_array(positions("Square"), SimConstants.ρ₀),
        GroupMarker = 3,
        Type = Moving,
        Motion = MotionDetails{Dimensions, FloatType}(
            Velocity = 2.8,
            StartTime = 0.0,
            Duration = 3.0,
            Direction = SVector{Dimensions, FloatType}(1.0, 0.0),
        ),
    )
    SimulationGeometry = [FixedBoundary, Water, MovingSquare]

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        NoMDBC,
        StoreLog,
    }(
        SimulationName = "MovingSquare2D_ISPH",
        SaveLocation = save_location,
        SimulationTime = duration,
        OutputTimes = min(output_interval, duration),
        VisualizeInParaview = open_paraview,
        ExportSingleVTKHDF = true,
        OpenLogFile = open_log_file,
        GPURebuildSkin = 0.04,
        GPUBoundaryForces = true,
    )

    SimViscosity = LaminarSPS(ν₀ = 1e-6)
    SimDensityDiffusion = ZeroDensityDiffusion()
    SimTimeStepping = ISPHTimeStepping(
        rtol = 1e-2,
        maxiter = 150,
        free_surface = false,
        density_invariant = false,
        boundary_pressure_bc = :neumann,
        preconditioner = :multigrid,
        shifting_strength = 0.5,
        max_shift_fraction = 0.05,
    )

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    motion_preview = joinpath(SimMetaData.SaveLocation, "MovingSquare2D_Motion.vtkhdf")
    SavePolygonMotionSequence(
        motion_preview,
        (; polygons.tank, polygons.square);
        motions = (; square = MovingSquare.Motion),
        times = 0.0:0.1:max(0.1, duration),
    )
    open_paraview && OpenParaviewFile(motion_preview)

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
    run_isph_moving_square_2d()
end
