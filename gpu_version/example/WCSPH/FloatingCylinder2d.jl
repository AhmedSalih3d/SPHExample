# 2D falling floating cylinder (DualSPHysics CaseFloatingSphereVal2D) using improved GPU WCSPH
# (`SalihBC` + `ConservativePressure`, geometry-free normals on the curved floating cylinder).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/WCSPH/FloatingCylinder2d.jl
using SPHExampleGPU
using StaticArrays: SVector
using Meshes
using StructArrays

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))
isdefined(@__MODULE__, :floating_cylinder_2d_shapes) || include_example_definitions!(@__MODULE__, "FloatingCylinder2d.jl")

function run_wcsph_floating_cylinder_2d(;
    dx = 0.025,
    duration = wcsph_duration(8.5),
    output_interval = 0.02,
    save_location = wcsph_save_location("floating_cylinder_2d"),
    open_paraview::Bool = wcsph_visualize(true),
    open_log_file::Bool = wcsph_open_log(true),
    open_live_viewer::Bool = wcsph_live_viewer(),
)
    Dimensions = 2
    FloatType = Float32

    SimConstants = SimulationConstants{FloatType}(
        dx = dx,
        ρ₀ = 1000,
        g = 9.81,
        c₀ = 30 * sqrt(9.81 * 0.8),
        δᵩ = 0.1,
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(1.2 * sqrt(2) * dx),
    )

    polygons = floating_cylinder_2d_shapes(; dx)
    regions = [
        ParticleRegion("Cylinder", polygons.cylinder, Floating; sampling = :conforming),
        ParticleRegion("Bound", polygons.tank, Fixed),
        ParticleRegion("Fluid", polygons.water, Fluid),
    ]
    sampled = sample_particles(regions, SimConstants.dx)
    positions(name) = only(r.positions for r in sampled if r.name == name)
    water_level = maximum(last, positions("Fluid"))

    FixedBoundary = SPHGeometry{Dimensions, FloatType}(
        Particles = StructArray((
            Position = positions("Bound"),
            Density = hydrostatic_density(positions("Bound"), SimConstants; water_level),
        )),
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
    Cylinder = SPHGeometry{Dimensions, FloatType}(
        Particles = StructArray((
            Position = positions("Cylinder"),
            Density = hydrostatic_density(positions("Cylinder"), SimConstants; water_level),
        )),
        GroupMarker = 3,
        Type = Floating,
        Floating = FloatingDetails{FloatType}(RelativeWeight = 1.2, PauseTime = 1.0),
    )
    SimulationGeometry = [FixedBoundary, Water, Cylinder]

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        SalihBC,
        StoreLog,
    }(
        SimulationName = "FloatingCylinder2D_WCSPH",
        SaveLocation = save_location,
        SimulationTime = duration,
        OutputTimes = min(output_interval, duration),
        VisualizeInParaview = open_paraview,
        ExportSingleVTKHDF = true,
        ExportGridCells = true,
        OpenLogFile = open_log_file,
        GPUDoublePosition = false,
        GPUCacheInteractionFields = true,
        GPUBoundaryForces = false,
        GPUFuseCorrector = true,
        GPUTensileInstabilityControl = false,
    )

    SimViscosity = LaminarSPS(ν₀ = 1e-6)
    SimDensityDiffusion = LinearDensityDiffusion()
    SimTimeStepping = SymplecticTimeStepping()
    SimConservativePressure = wcsph_free_surface_cp()
    SimRigidBodyDynamics = RigidBodyDynamics(
        Contacts = RigidContacts(
            ParticleDiameter = dx,
            Margin = 0.5 * dx,
            Friction = 0.2,
            Restitution = 0.0,
            FixedGroups = (1,),
        ),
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
            SimRigidBodyDynamics = SimRigidBodyDynamics,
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
    run_wcsph_floating_cylinder_2d()
end
