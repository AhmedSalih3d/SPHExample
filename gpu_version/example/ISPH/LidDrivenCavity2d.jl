# 2D lid-driven cavity (Re = 100) using matrix-free multigrid GPU ISPH.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/ISPH/LidDrivenCavity2d.jl
using SPHExampleGPU
using Meshes
using StaticArrays: SVector
using StructArrays

include(joinpath(@__DIR__, "_ISPHCommon.jl"))
isdefined(@__MODULE__, :lid_driven_cavity_2d_shapes) || include_example_definitions!(@__MODULE__, "LidDrivenCavity2d.jl")

function run_isph_lid_driven_cavity_2d(;
    FloatType = Float32,
    dx = 0.01,
    simulation_time = isph_duration(60.0),
    output_interval = 0.5,
    visualize::Bool = isph_visualize(true),
    open_log_file::Bool = isph_open_log(true),
    open_live_viewer::Bool = isph_live_viewer(),
    mdbc::Bool = true,
    save_location = isph_save_location("lid_driven_cavity_2d"),
)
    Dimensions = 2
    T = FloatType

    SimConstants = lid_driven_cavity_2d_constants(T; dx)
    SimKernel = SPHKernelInstance{Dimensions, T}(
        WendlandC2();
        h = T(1.2 * sqrt(2) * dx),
    )

    shapes = lid_driven_cavity_2d_shapes()
    regions = [
        ParticleRegion("Fixed", shapes.walls, Fixed),
        ParticleRegion("Lid", shapes.lid, Moving),
        ParticleRegion("Fluid", shapes.fluid, Fluid),
    ]
    sampled = sample_particles(regions, dx)
    SimulationGeometry = map(enumerate(sampled)) do (marker, region)
        positions = region.positions
        particles = if region.type != Fluid
            ghosts = [
                SVector{2, Float64}(lid_driven_cavity_ghost_node(x, dx))
                for x in positions
            ]
            particle_struct_array(
                positions,
                SimConstants.ρ₀;
                GhostPoints = ghosts,
                GhostNormals = ghosts .- positions,
            )
        else
            particle_struct_array(positions, SimConstants.ρ₀)
        end
        motion = region.type == Moving ?
            MotionDetails{Dimensions, T}(
                Velocity = T(LID_CAVITY_LID_SPEED),
                StartTime = zero(T),
                Duration = T(simulation_time),
                Direction = SVector{Dimensions, T}(one(T), zero(T)),
                MoveParticles = false,
            ) : nothing
        SPHGeometry{Dimensions, T}(
            Particles = particles,
            GroupMarker = marker,
            Type = region.type,
            Motion = motion,
        )
    end

    BMode = mdbc ? SimpleMDBC : NoMDBC
    SimMetaData = SimulationMetaData{
        Dimensions,
        T,
        NoShifting,
        NoKernelOutput,
        BMode,
        StoreLog,
    }(
        SimulationName = "LidDrivenCavity2D_ISPH",
        SaveLocation = save_location,
        SimulationTime = simulation_time,
        OutputTimes = min(output_interval, simulation_time),
        VisualizeInParaview = visualize,
        ExportSingleVTKHDF = true,
        OpenLogFile = open_log_file,
        GPUBoundaryForces = false,
        GPURebuildSkin = 0.04,
    )

    SimViscosity = lid_driven_cavity_2d_viscosity()
    SimDensityDiffusion = ZeroDensityDiffusion()
    SimTimeStepping = ISPHTimeStepping(
        rtol = 1e-3,
        maxiter = 100,
        free_surface = false,
        density_invariant = false,
        boundary_pressure_bc = :neumann,
        preconditioner = :multigrid,
        shifting_strength = 0.5,
        max_shift_fraction = 0.05,
        pressure_incremental = true,
        implicit_viscous = true,
        implicit_viscous_theta = 0.5,
        implicit_viscous_iters = 4,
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
    run_isph_lid_driven_cavity_2d()
end
