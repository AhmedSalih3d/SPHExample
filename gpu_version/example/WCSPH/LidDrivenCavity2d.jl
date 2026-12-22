# 2D lid-driven cavity (Re = 100) using improved GPU WCSPH
# (`SalihBC` + `ConservativePressure` with `:wall_tangential` shifting and
# zero GhostPoints/GhostNormals).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/WCSPH/LidDrivenCavity2d.jl
using SPHExampleGPU
using Meshes
using StaticArrays: SVector
using StructArrays

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))
isdefined(@__MODULE__, :lid_driven_cavity_2d_shapes) || include_example_definitions!(@__MODULE__, "LidDrivenCavity2d.jl")

function run_wcsph_lid_driven_cavity_2d(;
    FloatType = Float32,
    dx = 0.01,
    simulation_time = wcsph_duration(60.0),
    output_interval = 0.5,
    visualize::Bool = wcsph_visualize(true),
    open_log_file::Bool = wcsph_open_log(true),
    open_live_viewer::Bool = wcsph_live_viewer(),
    save_location = wcsph_save_location("lid_driven_cavity_2d"),
)
    Dimensions = 2
    T = FloatType

    SimConstants = lid_driven_cavity_2d_constants(T; dx)
    SimKernel = SPHKernelInstance{Dimensions, T}(
        WendlandC2();
        h = T(1.3 * sqrt(2) * dx),
    )

    shapes = lid_driven_cavity_2d_shapes()
    # Sample the lid before the stationary walls so the entire top lid row y = L
    # (including corner extensions) belongs to the moving lid, matching SPHERIC Test 03.
    regions = [
        ParticleRegion("Lid", shapes.lid, Moving),
        ParticleRegion("Fixed", shapes.walls, Fixed),
        ParticleRegion("Fluid", shapes.fluid, Fluid),
    ]
    sampled = sample_particles(regions, dx)
    SimulationGeometry = map(enumerate(sampled)) do (marker, region)
        positions = region.positions
        particles = particle_struct_array(positions, SimConstants.ρ₀)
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

    SimMetaData = SimulationMetaData{
        Dimensions,
        T,
        NoShifting,
        NoKernelOutput,
        SalihBC,
        StoreLog,
    }(
        SimulationName = "LidDrivenCavity2D_WCSPH",
        SaveLocation = save_location,
        SimulationTime = simulation_time,
        OutputTimes = min(output_interval, simulation_time),
        VisualizeInParaview = visualize,
        ExportSingleVTKHDF = true,
        OpenLogFile = open_log_file,
        GPUBoundaryForces = false,
        GPUFuseCorrector = true,
        GPUCacheInteractionFields = true,
        GPUTensileInstabilityControl = false,
    )

    SimViscosity = lid_driven_cavity_2d_viscosity()
    SimDensityDiffusion = AntuonoDensityDiffusion()
    SimTimeStepping = SymplecticTimeStepping()
    SimConservativePressure = wcsph_enclosed_cp(;
        shifting_mode = :wall_tangential,
        shifting_pressure_coeff = 0.001875,
        pressure_projection = 2.0,
        pressure_projection_every = 8,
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
            SimConservativePressure = SimConservativePressure,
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
    run_wcsph_lid_driven_cavity_2d()
end
