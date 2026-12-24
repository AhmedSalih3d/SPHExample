# Shared by Comparison.jl, dualsphysics_benchmark.jl and score.jl: the case of WetBedDamBreak.jl and the files in
# which both codes store their particles at the times of the photographs.
using SPHExampleGPU
using SPHExampleGPU: SVector

include(joinpath(@__DIR__, "free_surface.jl"))

const CSV = SPHExampleGPU.SimulationGeometry.CSV
const TANK_LENGTH = 2.0
const TANK_HEIGHT = 0.30
const DAM_LENGTH = 0.38
const DAM_HEIGHT = 0.15
const GATE_HEIGHT = 0.20
const GATE_SPEED = 1.5
const GATE_LIFT_TIME = 0.25       # time at full speed, after the ramp
const SOUND_SPEED = 20.0 * sqrt(9.81 * DAM_HEIGHT)
const WALL_LAYERS = ceil(Int, 2 * SMOOTHING) + 1
const MARGIN = 0.02               # particles this far outside X_RANGE are stored as well

snapshot_times(depth_mm) = depth_mm == 38 ? [0.156, 0.219, 0.281, 0.343, 0.406, 0.468, 0.531, 0.593] : [0.156, 0.219, 0.281, 0.343, 0.406, 0.468, 0.531]
duration(depth_mm) = depth_mm == 38 ? 0.62 : 0.56
gate_thickness(dx) = max(3dx, 0.006)
run_folder(output_dir, name, depth_mm, dx, ramp) = joinpath(output_dir, "$(name)_d$(depth_mm)_dx$(dx)" * (ramp == 0.08 ? "" : "_ramp$(ramp)"))

"Output times of WetBedDamBreak.jl: every 0.01 s and the times of the photographs."
function output_times(depth_mm)
    times = sort(unique(round.(vcat(collect(0.01:0.01:duration(depth_mm)), snapshot_times(depth_mm)); digits = 4)))
    times = filter(t -> 0.0 < t <= duration(depth_mm), times)
    last(times) < duration(depth_mm) && push!(times, duration(depth_mm))
    return times
end

"Particle centres of WetBedDamBreak.jl."
function lattice(depth_mm, dx)
    nx, ny = round(Int, TANK_LENGTH / dx), round(Int, TANK_HEIGHT / dx)
    gate_end = DAM_LENGTH + gate_thickness(dx)
    walls, gate, water = (SVector{2, Float64}[] for _ in 1:3)
    for j in -WALL_LAYERS:ny, i in -WALL_LAYERS:nx+WALL_LAYERS-1
        x, y = (i + 0.5) * dx, (j + 0.5) * dx
        if j < 0 || i < 0 || i >= nx
            push!(walls, SVector(x, y))
        elseif DAM_LENGTH <= x < gate_end && y <= GATE_HEIGHT
            push!(gate, SVector(x, y))
        elseif (x < DAM_LENGTH && y <= DAM_HEIGHT) || (x >= gate_end && y <= depth_mm / 1000)
            push!(water, SVector(x, y))
        end
    end
    return (; walls, gate, water)
end

rounded(x, y) = sort([(round(a; digits = 6), round(b; digits = 6)) for (a, b) in zip(x, y)])
rounded(points) = rounded(first.(points), last.(points))

"Store `frames[k] = (; t, x, y, water)`, all particles at photograph `k` with `water` true for water, as frames/snapshot_k.csv.
 A frame may also hold `speed`, which is stored for the particle pictures."
function save_frames(folder, frames)
    mkpath(joinpath(folder, "frames"))
    for (k, frame) in enumerate(frames)
        near = findall(x -> X_RANGE[1] - MARGIN <= x <= X_RANGE[2] + MARGIN, frame.x)
        speed = haskey(frame, :speed) ? (; speed = frame.speed[near]) : (;)
        CSV.write(joinpath(folder, "frames", "snapshot_$k.csv"), (; time = fill(frame.t, length(near)), x = frame.x[near], y = frame.y[near], water = frame.water[near], speed...))
    end
end

function load_frames(folder, depth_mm)
    return map(eachindex(snapshot_times(depth_mm))) do k
        table = CSV.File(joinpath(folder, "frames", "snapshot_$k.csv"))
        (; t = first(table.time), x = collect(table.x), y = collect(table.y), water = collect(Bool, table.water))
    end
end

function append_timing(row, output_dir)
    println(row)
    path = joinpath(output_dir, "timings.csv")
    CSV.write(path, [row]; append = isfile(path))
end

median(values) = sort(values)[(length(values) + 1) ÷ 2]
