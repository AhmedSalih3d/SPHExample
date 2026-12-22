# 3D wave run-up on armour blocks (DualSPHysics 17_WaveRunup) using improved GPU WCSPH
# (`SalihBC` + `ConservativePressure`).
#
# Run from the repository root with:
#     julia --project=gpu_version gpu_version/example/WCSPH/WaveRunup3d.jl
using SPHExampleGPU
using StaticArrays: SVector
using LinearAlgebra: cross, dot, norm

include(joinpath(@__DIR__, "_WCSPHCommon.jl"))

function run_wcsph_wave_runup_3d(;
    dx = 0.008,
    simulation_time = wcsph_duration(20.0),
    output_interval = 0.02,
    save_location = wcsph_save_location("wave_runup_3d"),
    visualize::Bool = wcsph_visualize(true),
    open_log_file::Bool = wcsph_open_log(true),
    open_live_viewer::Bool = wcsph_live_viewer(),
)
    Dimensions = 3
    FloatType = Float32

    still_water_level = 0.25
    piston_face = 0.0
    piston_top = 0.55
    bed_start = -0.5
    bed_end = 7.0
    data_dir = wcsph_data_dir("wave_runup")

    transverse_rows = 0:(floor(Int, 0.37 / dx) - 1)
    y_min = -dx / 2
    y_max = (last(transverse_rows) + 0.5) * dx
    flume_width = y_max - y_min

    function read_solids(path, triangles_per_solid)
        open(path, "r") do io
            skip(io, 80)
            count = Int(ltoh(read(io, UInt32)))
            filesize(path) == 84 + 50 * count && count % triangles_per_solid == 0 ||
                throw(ArgumentError("unexpected CaseWaveRunup STL layout: $path"))
            solids = PolygonSurface[]
            for _ in 1:(count ÷ triangles_per_solid)
                points = SVector{3, Float64}[]
                for _ in 1:triangles_per_solid
                    skip(io, 12)
                    for _ in 1:3
                        x, y, z = ntuple(_ -> Float64(reinterpret(Float32, ltoh(read(io, UInt32)))), 3)
                        push!(points, SVector(5.95 + y, 0.37 - x, z))
                    end
                    skip(io, 2)
                end
                push!(solids, PolygonSurface(points, [(i, i + 1, i + 2) for i in 1:3:length(points)]))
            end
            return solids
        end
    end
    slope = only(read_solids(joinpath(data_dir, "Slope.stl"), 8))
    blocks = read_solids(joinpath(data_dir, "Blocks_3D_scaled.stl"), 12)

    function solid_indices(solids)
        occupied = Set{NTuple{3, Int}}()
        for solid in solids
            center = sum(solid.points) / length(solid.points)
            planes = map(solid.faces) do face
                a, b, c = solid.points[face]
                normal = cross(b - a, c - a)
                normal /= norm(normal)
                dot(normal, center - a) > 0 && (normal = -normal)
                (normal, dot(normal, a))
            end
            lower = reduce((a, b) -> min.(a, b), solid.points)
            upper = reduce((a, b) -> max.(a, b), solid.points)
            ranges = ntuple(d -> ceil(Int, (lower[d] - 1e-7) / dx):floor(Int, (upper[d] + 1e-7) / dx), 3)
            for iz in ranges[3], iy in intersect(ranges[2], transverse_rows), ix in ranges[1]
                point = SVector(ix * dx, iy * dx, iz * dx)
                all(((normal, distance),) -> dot(normal, point) <= distance + 1e-7, planes) &&
                    push!(occupied, (ix, iy, iz))
            end
        end
        return occupied
    end
    slope_indices = solid_indices([slope])
    block_indices = setdiff(solid_indices(blocks), slope_indices)
    boundary_indices = union(slope_indices, block_indices)
    positions(indices) = [SVector(ix * dx, iy * dx, iz * dx) for (ix, iy, iz) in sort!(collect(indices))]
    lattice_index(point) = Tuple(round.(Int, point ./ dx))

    thickness = 5 * dx
    tank = prism(rectangle((bed_start, y_min), bed_end - bed_start, flume_width), -thickness, 0.0)
    piston = prism(rectangle((piston_face - thickness, y_min), thickness, flume_width), dx, floor(piston_top / dx) * dx)
    fill_top = floor(still_water_level / dx) * dx
    slope_end = maximum(first, slope.points)
    water_box = prism(rectangle((piston_face, y_min), slope_end - piston_face, flume_width), 0.0, fill_top)

    slope_toe = minimum(first, slope.points)
    slope_bottom, slope_top = extrema(last, slope.points)
    shoreline = slope_toe + (fill_top - slope_bottom) * (slope_end - slope_toe) / (slope_top - slope_bottom)
    water_section = [(piston_face, 0.0), (slope_toe, 0.0), (shoreline, fill_top), (piston_face, fill_top)]
    water = PolygonSurface([SVector(x, y, z) for y in (y_min, y_max) for (x, z) in water_section],
        [[1, 2, 3, 4], [8, 7, 6, 5], [[i, i + 4, mod1(i + 1, 4) + 4, mod1(i + 1, 4)] for i in 1:4]...])

    regions = [
        ParticleRegion("Tank", tank, Fixed),
        ParticleRegion("Piston", piston, Moving),
        ParticleRegion("Water", water_box, Fluid),
    ]
    TankParticles, PistonParticles, WaterParticles = sample_particles(regions, dx)
    filter!(point -> lattice_index(point) ∉ boundary_indices, WaterParticles.positions)
    SlopeParticles = positions(slope_indices)
    BlockParticles = positions(block_indices)

    water_bottom, water_level = extrema(last, WaterParticles.positions)
    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        c₀ = 20 * sqrt(9.81 * (water_level - water_bottom)),
    )
    density(points) = hydrostatic_density(points, SimConstants; water_level)

    SimulationGeometry = [
        SPHGeometry{Dimensions, FloatType}(TankParticles.positions; Density = density(TankParticles.positions), GroupMarker = 1, Type = Fixed),
        SPHGeometry{Dimensions, FloatType}(SlopeParticles; Density = density(SlopeParticles), GroupMarker = 2, Type = Fixed),
        SPHGeometry{Dimensions, FloatType}(BlockParticles; Density = density(BlockParticles), GroupMarker = 3, Type = Fixed),
        SPHGeometry{Dimensions, FloatType}(PistonParticles.positions; Density = density(PistonParticles.positions), GroupMarker = 4, Type = Moving),
        SPHGeometry{Dimensions, FloatType}(WaterParticles.positions; Density = density(WaterParticles.positions), GroupMarker = 5, Type = Fluid),
    ]

    signal = unique([Tuple(parse.(Float64, split(line))) for line in eachline(joinpath(data_dir, "Mov_piston.dat"))])
    filter!(row -> first(row) <= 15.0, signal)
    PistonMotion = PrescribedMotion(4;
        translation = SampledTrajectory(first.(signal), [(row[2], 0.0, 0.0) for row in signal]),
        center = (0.0, 0.0, 0.0),
    )

    WaveGauges = MeasurementConfig(
        water_column_probes = [WaterColumnProbe("WG$i", (x, 0.18, 0.0); radius = dx)
                               for (i, x) in enumerate((3.10, 3.20, 3.34, 3.63))],
        free_surface = FreeSurfaceDomain((5.72, y_min, 0.0), (6.81, y_max, 0.62), dx),
    )

    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        NoShifting,
        NoKernelOutput,
        SalihBC,
        StoreLog,
    }(
        SimulationName = "WaveRunup3D_WCSPH",
        SaveLocation = save_location,
        SimulationTime = simulation_time,
        OutputTimes = min(output_interval, simulation_time),
        VisualizeInParaview = visualize,
        ExportSingleVTKHDF = true,
        ExportGridCells = true,
        OpenLogFile = open_log_file,
        Periodicity = PeriodicBoundary{Dimensions}(2; min = y_min, max = y_max),
        GPUDoublePosition = false,
        GPUCacheInteractionFields = false,
        GPUBoundaryForces = false,
        GPUFuseCorrector = true,
        GPUTensileInstabilityControl = false,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(1.5 * sqrt(3) * dx),
    )
    SimViscosity = ArtificialViscosity(boundary_factor = 0)
    SimDensityDiffusion = LinearDensityDiffusion()
    SimTimeStepping = SymplecticTimeStepping()
    SimConservativePressure = wcsph_free_surface_cp()

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)
    SavePolygonVTKHDF(
        joinpath(SimMetaData.SaveLocation, "WaveRunup3D_Geometry.vtkhdf"),
        (; tank, slope, blocks, piston, water),
    )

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
            SimConservativePressure = SimConservativePressure,
            SimMotion = PistonMotion,
            SimMeasurements = WaveGauges,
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
    run_wcsph_wave_runup_3d()
end
