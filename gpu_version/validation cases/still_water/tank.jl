# Shared by StillWater.jl and dualsphysics_benchmark.jl: tank, exact solution and error measures.
using SPHExampleGPU
using SPHExampleGPU: SVector
using Meshes: PolyArea

const CSV = SPHExampleGPU.SimulationGeometry.CSV
const GRAVITY = 9.81
const DENSITY = 1000.0
const DURATION = 4.0
const EXAMPLES = joinpath(@__DIR__, "..", "..", "example")

# `still_wedge_2d_polygons` without the simulation at the end of the example.
Base.include(@__MODULE__, joinpath(EXAMPLES, "StillWedgeMDBC.jl")) do expression
    expression isa Expr && expression.head === :call && startswith(string(expression.args[1]), "run_") ? nothing : expression
end

"Particles of DualSPHysics examples/mdbc/01_StillWedge: two extra wall layers, and a wedge tip at 0.26 m for dx = 0.02 m."
function tank_particles(dx)
    polygons = still_wedge_2d_polygons(; wall_thickness = 2dx, wedge_apex = (1.1, dx == 0.02 ? 0.26 : 0.25), wedge_shell = 3dx)
    walls, water = sample_particles([ParticleRegion("Bound", polygons.tank, Fixed), ParticleRegion("Fluid", polygons.water, Fluid)], dx)
    return walls.positions, water.positions
end

"""
Errors of one frame. Pressure is divided by rho g D and velocity by sqrt(g D), with D the water depth.
`slope` is the relative error of the pressure gradient, `scatter` what remains around the fitted straight line.
"""
function frame_errors(z, pressure, speed, level, depth)
    scale = DENSITY * GRAVITY * depth
    exact = DENSITY * GRAVITY .* (level .- z)
    n = length(z)
    mz, mp = sum(z) / n, sum(pressure) / n
    gradient = sum((z .- mz) .* (pressure .- mp)) / sum(abs2, z .- mz)
    return (; pressure_rms = sqrt(sum(abs2, pressure - exact) / n) / scale, pressure_offset = sum(pressure - exact) / n / scale,
        pressure_slope = -gradient / (DENSITY * GRAVITY) - 1,
        pressure_scatter = sqrt(sum(abs2, pressure .- mp .- gradient .* (z .- mz)) / n) / scale,
        velocity_rms = sqrt(sum(abs2, speed) / n) / sqrt(GRAVITY * depth), velocity_max = maximum(speed) / sqrt(GRAVITY * depth),
        mean_height = mz)
end

"Summarize the second half of the run. The water surface lies half a spacing above the highest row of particles.
 `frames` holds (; t, z, pressure, speed) of the water particles."
function summarize(frames, dx)
    level = maximum(first(frames).z) + dx / 2
    depth = level - (minimum(first(frames).z) - dx / 2)
    history = [(; frame.t, frame_errors(frame.z, frame.pressure, frame.speed, level, depth)...) for frame in frames]
    late = filter(row -> row.t >= DURATION / 2 - 1e-6, history)
    rms(name) = sqrt(sum(row -> getproperty(row, name)^2, late) / length(late))
    average(name) = sum(row -> getproperty(row, name), late) / length(late)
    return history, (; pressure_rms = rms(:pressure_rms), pressure_offset = average(:pressure_offset), pressure_slope = average(:pressure_slope),
        pressure_scatter = rms(:pressure_scatter), velocity_rms = rms(:velocity_rms), velocity_max = maximum(row -> row.velocity_max, late),
        sinking = (first(history).mean_height - last(history).mean_height) / depth, lost = length(first(frames).z) - length(last(frames).z))
end

function save_results(folder, history, frame)
    CSV.write(joinpath(folder, "history.csv"), history)
    CSV.write(joinpath(folder, "final.csv"), (; frame.x, frame.z, frame.pressure, frame.speed))
end

function append_summary(row, path)
    println(row)
    CSV.write(path, [row]; append = isfile(path))
end
