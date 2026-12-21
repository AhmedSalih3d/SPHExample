# 2D periodic plane Poiseuille flow using GPU ISPH.
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/ISPH/Poiseuille2d.jl
using SPHExampleGPU
using StaticArrays: SVector

include(joinpath(@__DIR__, "_ISPHCommon.jl"))
isdefined(@__MODULE__, :poiseuille_profile) || include(isph_data_dir("poiseuille", "validation.jl"))

function run_isph_poiseuille_2d(;
    channel_length = 0.005,
    channel_height = 0.001,
    dx = 0.00002,
    simulation_time = isph_duration(0.5),
    output_interval = 0.002,
    save_location = isph_save_location("poiseuille_2d"),
    visualize::Bool = isph_visualize(true),
    open_log_file::Bool = isph_open_log(true),
    open_live_viewer::Bool = isph_live_viewer(),
    use_graph::Bool = true,
)
    Dimensions = 2
    FloatType = Float32

    nx, ny = round(Int, channel_length / dx), round(Int, channel_height / dx)
    isapprox(nx * dx, channel_length; atol = 1e-10, rtol = 0) &&
        isapprox(ny * dx, channel_height; atol = 1e-10, rtol = 0) && iseven(ny) ||
        throw(ArgumentError("dx must divide the channel length and half-height exactly"))

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        ρ₀ = 1000,
        g = 0,
        c₀ = 1,
        CFL = 0.2,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(sqrt(2) * dx),
    )

    # Three fixed wall rows per plate provide full Wendland C2 support (2h = 2.83 dx)
    # for all 49 fluid rows between y = -channel_height/2 and +channel_height/2.
    WallPoints = [
        SVector((i + 0.5) * dx, j * dx)
        for j in vcat((-ny ÷ 2 - 2):(-ny ÷ 2), (ny ÷ 2):(ny ÷ 2 + 2)) for i in 0:(nx - 1)
    ]
    FluidPoints = [
        SVector((i + 0.5) * dx, j * dx)
        for j in (-ny ÷ 2 + 1):(ny ÷ 2 - 1) for i in 0:(nx - 1)
    ]

    Walls = SPHGeometry{Dimensions, FloatType}(
        WallPoints;
        Density = SimConstants.ρ₀,
        GroupMarker = 1,
        Type = Fixed,
    )
    Water = SPHGeometry{Dimensions, FloatType}(
        FluidPoints;
        Density = SimConstants.ρ₀,
        GroupMarker = 2,
        Type = Fluid,
    )
    SimulationGeometry = [Walls, Water]

    Periodicity = PeriodicBoundary{Dimensions}(1;
        min = 0,
        max = channel_length,
    )

    SimExternalForces = ExternalForce{Dimensions, FloatType}(Water.GroupMarker;
        times = [0.0, max(1.0, simulation_time)],
        linear_acceleration = [SVector(0.0001, 0.0), SVector(0.0001, 0.0)],
    )

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        NoMDBC,
        StoreLog,
    }(
        SimulationName = "Poiseuille2D_ISPH",
        SaveLocation = save_location,
        SimulationTime = simulation_time,
        OutputTimes = min(output_interval, simulation_time),
        VisualizeInParaview = visualize,
        ExportSingleVTKHDF = true,
        OpenLogFile = open_log_file,
        Periodicity = Periodicity,
        GPUUseGraph = use_graph,
        GPUCellSubdivision = 1,
        GPUBoundaryForces = false,
        GPUFixedGrid = true,
        GPUGridExpansion = ((false, false), (true, true)),
        GPURebuildSkin = 0.04,
        GPUDoublePosition = false,
    )

    visc_nu = 1e-6
    visc_dt = 0.125 * (2.0 * dx^2) / visc_nu
    SimViscosity = Laminar(ν₀ = visc_nu)
    SimDensityDiffusion = ZeroDensityDiffusion()
    SimTimeStepping = ISPHTimeStepping(
        rtol = 1e-3,
        maxiter = 80,
        free_surface = false,
        density_invariant = false,
        pressure_gradient = :difference,
        boundary_pressure_bc = :neumann,
        preconditioner = :multigrid,
        shifting_strength = 0.0,
        fixed_dt = min(visc_dt, simulation_time),
    )

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = SimMetaData.SimulationName) : nothing

    result = try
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
            SimExternalForces = SimExternalForces,
            SimLiveViewer = SimLiveViewer,
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
        if SimLiveViewer !== nothing && !isinteractive() && !(stdin isa Base.TTY)
            close(SimLiveViewer)
        end
    end

    println(
        poiseuille_profile(
            result;
            path = joinpath(SimMetaData.SaveLocation, "Poiseuille2D_ISPH_Profile.csv"),
        ),
    )
    return result
end

if !@isdefined(RUN_ISPH_CASES_LOADER) || !RUN_ISPH_CASES_LOADER
    run_isph_poiseuille_2d()
end
