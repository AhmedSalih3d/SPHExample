# 3D dam break impacting one cube, three cubes, or eighteen blocks (chrono/07_DamBreakCubes)
# using improved GPU WCSPH (`SalihBC` + `ConservativePressure`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/WCSPH/DamBreakCubes3d.jl [one_cube|three_cubes|blocks]
using SPHExampleGPU

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))
isdefined(@__MODULE__, :reference_geometry) || include(wcsph_data_dir("chrono_reference.jl"))

function run_wcsph_dambreak_cubes_3d(;
    variant::Symbol = :one_cube,
    simulation_time = nothing,
    output_interval = 0.01,
    save_location = nothing,
    visualize::Bool = wcsph_visualize(false),
    open_log_file::Bool = wcsph_open_log(false),
    open_live_viewer::Bool = wcsph_live_viewer(),
    use_graph::Bool = true,
    iterations::Int = 32,
)
    Dimensions = 3
    FloatType = Float32

    configurations = (
        one_cube = (;
            fixture = "one_cube",
            name = "DamBreak1Cube3D",
            dx = 0.0125,
            origin = (-2.05, -0.05, -0.05),
            duration = 2.0,
            B = 217221.42857,
        ),
        three_cubes = (;
            fixture = "three_cubes",
            name = "DamBreak3Cubes3D",
            dx = 0.0125,
            origin = (-2.05, -0.05, -0.05),
            duration = 2.0,
            B = 266271.42857,
        ),
        blocks = (;
            fixture = "blocks",
            name = "DamBreakBlocks3D",
            dx = 0.01,
            origin = (-0.05, -0.05, -0.05),
            duration = 1.5,
            B = 560571.42857,
        ),
    )
    hasproperty(configurations, variant) ||
        throw(ArgumentError("choose :one_cube, :three_cubes or :blocks"))
    configuration = getproperty(configurations, variant)

    dx = configuration.dx
    eff_time = simulation_time === nothing ? wcsph_duration(configuration.duration) : Float64(simulation_time)
    eff_save = save_location === nothing ? wcsph_save_location(lowercase(configuration.name)) : save_location

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        g = 9.81,
        c₀ = sqrt(7 * configuration.B / 1000),
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(sqrt(3) * dx),
        η² = FloatType((0.1 * sqrt(3) * dx)^2),
    )

    fixture = wcsph_data_dir("dam_break_cubes", configuration.fixture)
    groups = variant == :blocks ? (61:78) : variant == :three_cubes ? (61:63) : (61:61)
    weight = variant == :blocks ? 1.25 : 2.7 / (2197 * 1000 * dx^3)
    details = variant == :blocks ?
        Dict(
            g => FloatingDetails{FloatType}(
                RelativeWeight = weight,
                InteractionMass = 1.25 * 1000 * dx^3,
            )
            for g in groups
        ) :
        Dict()
    SimulationGeometry = reference_geometry(
        fixture,
        Val(Dimensions),
        FloatType;
        dx = dx,
        origin = configuration.origin,
        weights = Dict(g => weight for g in groups),
        details = details,
    )

    SimRigidBodyDynamics = RigidBodyDynamics(
        Contacts = RigidContacts(
            ParticleDiameter = dx,
            Margin = 0.5 * dx,
            Friction = variant == :blocks ? 0.7 : 0.15,
            FixedFriction = 0.35,
            Restitution = 0.6,
            FixedRestitution = variant == :blocks ? 0.65 : 0.8,
            FixedGroups = (10,),
        ),
        Iterations = iterations,
    )

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        SalihBC,
        StoreLog,
    }(
        SimulationName = configuration.name,
        SaveLocation = eff_save,
        SimulationTime = eff_time,
        OutputTimes = min(output_interval, eff_time),
        VisualizeInParaview = visualize,
        OpenLogFile = open_log_file,
        ExportSingleVTKHDF = true,
        GPUDoublePosition = false,
        GPUBoundaryForces = false,
        GPUFuseCorrector = true,
        GPUUseGraph = use_graph,
        GPUCellSubdivision = 2,
        GPUSphericalRowClip = true,
        GPUCacheInteractionFields = false,
        GPUTensileInstabilityControl = false,
        GPUClipTimeStepToOutput = true,
    )

    SimViscosity = ArtificialViscosity(α = 0.05; boundary_factor = variant == :blocks ? 1 : 0)
    SimDensityDiffusion = variant == :blocks ? FourtakasDensityDiffusion() : LinearDensityDiffusion()
    SimTimeStepping = SymplecticTimeStepping()
    SimConservativePressure = wcsph_free_surface_cp()

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = configuration.name * "_WCSPH") : nothing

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
            SimConservativePressure = SimConservativePressure,
            SimRigidBodyDynamics = SimRigidBodyDynamics,
            SimLiveViewer = SimLiveViewer,
        )
        save_reference_surfaces(
            SimMetaData.SaveLocation,
            fixture,
            SimulationGeometry,
            configuration.name;
            force_offset = variant == :blocks ? 0.08 : 0.2,
            force_offset_vector = (0, 0, variant == :blocks ? 0.25 : 0.4),
        )
        result
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
        if SimLiveViewer !== nothing && !isinteractive() && !(stdin isa Base.TTY)
            close(SimLiveViewer)
        end
    end
end

if !@isdefined(RUN_WCSPH_CASES_LOADER) || !RUN_WCSPH_CASES_LOADER
    let args = abspath(PROGRAM_FILE) == abspath(@__FILE__) ? ARGS : String[]
        variant = isempty(args) ? :one_cube : Symbol(args[1])
        run_wcsph_dambreak_cubes_3d(; variant)
    end
end
