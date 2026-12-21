# 2D variable-resolution dam break with coupled coarse/fine matrix-free GPU ISPH (VRISPH).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/ISPH/VResolutionDamBreak2d.jl
using SPHExampleGPU
using StaticArrays: SVector

include(joinpath(@__DIR__, "_ISPHCommon.jl"))

function run_isph_vresolution_dambreak_2d(;
    dx = 0.01,
    simulation_time = isph_duration(1.0),
    output_interval = 0.005,
    save_location = isph_save_location("vresolution_dambreak_2d"),
    visualize::Bool = isph_visualize(true),
    open_log_file::Bool = isph_open_log(true),
    open_live_viewer::Bool = isph_live_viewer(),
)
    Dimensions = 2
    FloatType = Float32

    tank_width = 4.0
    tank_height = 3.0
    water_width = 1.0
    water_height = 2.0
    wall_layers = 5
    refinement = VariableResolutionBox((2.5, -0.2), (4.1, 0.6); ratio = 2)
    fine_dx = dx / refinement.ratio

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        c₀ = 10 * sqrt(water_height * 9.81),
        γ = 7,
        δᵩ = 0.1,
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(1.5 * dx),
        η² = FloatType((0.1 * 1.5 * dx)^2),
    )
    FineKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(1.5 * fine_dx),
        η² = FloatType((0.1 * 1.5 * fine_dx)^2),
    )

    function domain_geometry(spacing, constants, kernel; fine = false)
        nx, ny = round(Int, tank_width / spacing), round(Int, tank_height / spacing)
        wall = [
            SVector((i + 0.5) * spacing, (j + 0.5) * spacing)
            for j in -wall_layers:(ny - 1) for i in -wall_layers:(nx + wall_layers - 1)
            if j < 0 || i < 0 || i >= nx
        ]
        water = [
            SVector((i + 0.5) * spacing, (j + 0.5) * spacing)
            for j in 0:(round(Int, water_height / spacing) - 1)
            for i in 0:(round(Int, water_width / spacing) - 1)
        ]

        if fine
            margin = refinement.buffer_h * kernel.h
            lower, upper = refinement.lower .- margin, refinement.upper .+ margin
            filter!(x -> all(lower .- kernel.H .<= x) && all(x .<= upper .+ kernel.H), wall)
            filter!(x -> all(lower .<= x) && all(x .<= upper), water)
        end

        ghosts = [
            SVector(
                x[1] < 0 ? -x[1] : x[1] > tank_width ? 2 * tank_width - x[1] : x[1],
                x[2] < 0 ? -x[2] : x[2],
            )
            for x in wall
        ]

        Tank = SPHGeometry{Dimensions, FloatType}(;
            Particles = particle_struct_array(
                wall,
                constants.ρ₀;
                GhostPoints = ghosts,
                GhostNormals = ghosts .- wall,
            ),
            GroupMarker = 1,
            Type = Fixed,
        )
        Water = SPHGeometry{Dimensions, FloatType}(
            water;
            Density = hydrostatic_density(water, constants; water_level = water_height),
            GroupMarker = 2,
            Type = Fluid,
        )

        return [Tank, Water]
    end

    SimulationGeometry = domain_geometry(dx, SimConstants, SimKernel)
    FineGeometry = domain_geometry(fine_dx, SimConstants, FineKernel; fine = true)

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        SimpleMDBC,
        StoreLog,
    }(
        SimulationName = "DamBreak2D_VRes_ISPH",
        SaveLocation = save_location,
        SimulationTime = simulation_time,
        OutputTimes = min(output_interval, simulation_time),
        VisualizeInParaview = visualize,
        ExportSingleVTKHDF = true,
        ExportGridCells = true,
        OpenLogFile = open_log_file,
        GPUDoublePosition = false,
        GPUClipTimeStepToOutput = true,
        VariableResolution = VariableResolutionConfig(
            refinement;
            fine_geometry = FineGeometry,
            fine_kernel = FineKernel,
        ),
        OutputVariables = ["Velocity", "Density", "Pressure", "Type", "ID", "Resolution", "Spacing", "Mass", "Owned", "IsBuffer"],
    )

    SimViscosity = ArtificialViscosity(α = 0.05)
    SimDensityDiffusion = ZeroDensityDiffusion()
    SimTimeStepping = ISPHTimeStepping(
        rtol = 1.5e-3,
        maxiter = 120,
        free_surface = true,
        density_invariant = true,
        boundary_pressure_bc = :adami,
        preconditioner = :jacobi,
        shifting_strength = 0.2,
        max_shift_fraction = 0.05,
    )

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)
    tank = polyline([(0.0, tank_height), (0.0, 0.0), (tank_width, 0.0), (tank_width, tank_height)]; thickness = wall_layers * dx, side = :right)
    water = rectangle((0.0, 0.0), water_width, water_height)
    patch = rectangle(Tuple(refinement.lower), refinement.upper[1] - refinement.lower[1], refinement.upper[2] - refinement.lower[2])
    SavePolygonVTKHDF(
        joinpath(SimMetaData.SaveLocation, "DamBreak2D_VRes_ISPH_Geometry.vtkhdf"),
        (; tank, water, refinement = patch),
    )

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
    run_isph_vresolution_dambreak_2d()
end
