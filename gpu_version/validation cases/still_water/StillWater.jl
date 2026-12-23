# Still water over a wedge (DualSPHysics examples/mdbc/01_StillWedge) against the hydrostatic solution.
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/still_water/StillWater.jl"
#
# Settings (environment variables; comma-separated lists run every combination):
#     SPH_SOLVER=wcsph,isph,dbc   SPH_DX=0.02,0.01   SPH_REPEATS=1   SPH_OUTPUT_DIR
# `dbc` is plain WCSPH with the formulation DualSPHysics uses for its DBC run.
include(joinpath(@__DIR__, "tank.jl"))
include(joinpath(EXAMPLES, "WCSPH", "_WCSPHCommon.jl"))

function run_still_water(; solver::Symbol, dx::Real, duration = DURATION, folder::AbstractString)
    solver in (:wcsph, :isph, :dbc) || throw(ArgumentError("SPH_SOLVER must be wcsph, isph or dbc"))
    D, T = 2, Float32
    walls, water = tank_particles(dx)
    # Smoothing length, sound speed, viscosity, CFL and initial density of the DualSPHysics case.
    SimConstants = SimulationConstants{T}(; dx, ρ₀ = DENSITY, g = GRAVITY, δᵩ = 0.1, CFL = 0.2,
        c₀ = 20 * sqrt(GRAVITY * (maximum(last, water) - minimum(last, water))))
    SimKernel = SPHKernelInstance{D, T}(WendlandC2(); h = T(2dx))
    SimGeometry = [SPHGeometry{D, T}(walls; Density = SimConstants.ρ₀, GroupMarker = 1, Type = Fixed),
        SPHGeometry{D, T}(water; Density = hydrostatic_density(water, SimConstants), GroupMarker = 2, Type = Fluid)]

    boundary = solver === :wcsph ? SalihBC : NoMDBC
    SimMetaData = SimulationMetaData{D, T, NoShifting, NoKernelOutput, boundary, StoreLog}(
        SimulationName = "StillWater", SaveLocation = folder, SimulationTime = duration, OutputTimes = 0.01,
        OutputVariables = ["Velocity", "Pressure", "Density", "Type"], ExportSingleVTKHDF = true, VisualizeInParaview = false,
        OpenLogFile = false, GPUBoundaryForces = false, GPUCacheInteractionFields = solver === :wcsph,
        GPURebuildSkin = solver === :isph ? 0.04 : 0.0)
    # The free-surface settings of example/WCSPH/StillWedgeMDBC.jl and example/ISPH/StillWedgeMDBC.jl.
    SimTimeStepping = solver === :isph ? ISPHTimeStepping(rtol = 1e-3, maxiter = 150, free_surface = true,
        free_surface_detection = :geometric, density_invariant = true, boundary_pressure_bc = :adami, preconditioner = :jacobi,
        shifting_strength = 0.2, max_shift_fraction = 0.05, pressure_incremental = true, kernel_gradient_renormalization = true) : SymplecticTimeStepping()

    mkpath(folder)
    CleanUpSimulationFolder(folder)
    SimLogger = SimulationLogger(folder)
    local result
    seconds = try
        @elapsed result = RunSimulation(; SimGeometry, SimMetaData, SimConstants, SimKernel, SimLogger,
            SimParticles = AllocateDataStructures(SimGeometry, SimMetaData), SimViscosity = ArtificialViscosity(α = 0.01),
            SimDensityDiffusion = solver === :wcsph ? LinearDensityDiffusion() : ZeroDensityDiffusion(), SimTimeStepping,
            SimConservativePressure = solver === :wcsph ? wcsph_free_surface_cp() : nothing)
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
    end
    return (; seconds, steps = Int(result.final_state.iteration), particles = length(walls) + length(water))
end

"Every tenth frame of the water particles."
function read_frames(path)
    SPHExampleGPU.ProduceHDFVTK.HDF5.h5open(path, "r") do file
        group = file["VTKHDF"]
        times, offsets, counts = Float64.(read(group["Steps/Values"])), read(group["Steps/PointOffsets"]), read(group["NumberOfPoints"])
        map(1:10:length(times)) do f
            range = offsets[f]+1:offsets[f]+counts[f]
            water = findall(==(Int(Fluid)), group["PointData/Type"][range])
            position, velocity = Float64.(group["Points"][:, range][:, water]), Float64.(group["PointData/Velocity"][:, range][:, water])
            (; t = times[f], x = position[1, :], z = position[2, :], pressure = Float64.(group["PointData/Pressure"][range][water]),
                speed = vec(sqrt.(sum(abs2, velocity; dims = 1))))
        end
    end
end

let
    list(key, default) = strip.(split(get(ENV, key, default), ','))
    output_dir = abspath(get(ENV, "SPH_OUTPUT_DIR", joinpath(@__DIR__, "runs")))
    repeats = parse(Int, get(ENV, "SPH_REPEATS", "1"))
    for solver in Symbol.(list("SPH_SOLVER", "wcsph,isph,dbc"))
        # A short run first, so that the timings exclude compilation.
        run_still_water(; solver, dx = 0.02, duration = 0.05, folder = joinpath(output_dir, "warmup"))
        for dx in parse.(Float64, list("SPH_DX", "0.02,0.01"))
            folder = joinpath(output_dir, "$(solver)_dx$(dx)")
            runs = [run_still_water(; solver, dx, folder) for _ in 1:repeats]
            frames = read_frames(joinpath(folder, "StillWater.vtkhdf"))
            history, errors = summarize(frames, dx)
            save_results(folder, history, last(frames))
            seconds = sort([run.seconds for run in runs])
            append_summary((; code = "SPHExampleGPU", solver, dx, last(runs).particles, last(runs).steps,
                seconds = seconds[(repeats + 1) ÷ 2], seconds_min = first(seconds), seconds_max = last(seconds), repeats, errors...),
                joinpath(output_dir, "summary.csv"))
        end
    end
end
