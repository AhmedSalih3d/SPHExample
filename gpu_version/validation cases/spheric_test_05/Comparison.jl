# Run WetBedDamBreak.jl for the comparison with DualSPHysics. score.jl measures the result.
# Requires an NVIDIA GPU.
#
#     julia --project=gpu_version "gpu_version/validation cases/spheric_test_05/Comparison.jl"
#
# SPH_DEPTH=18,38   SPH_DX=0.002,0.001   SPH_SOLVER=dbc,wcsph   SPH_GATE_RAMP=0.08   SPH_REPEATS=1   SPH_RERUN=true   SPH_OUTPUT_DIR
# The script is run unchanged apart from the bed depth, the spacing and the gate ramp. A run of 0.02 s in the
# same process compiles the solver before every measured run. SPH_RERUN=false only reads the saved output again.
include(joinpath(@__DIR__, "case.jl"))

const h5open = SPHExampleGPU.ProduceHDFVTK.HDF5.h5open
const SCRIPT = joinpath(@__DIR__, "WetBedDamBreak.jl")
const PRESETS = Dict("dbc" => "", "wcsph" => "wcsph_salih")

function run_script(folder, preset, depth_mm, dx, ramp, time)
    source = read(SCRIPT, String)
    for change in ("wet_depth_mm = 18 " => "wet_depth_mm = $depth_mm ", "dx = 0.002 " => "dx = $dx ", "gate_ramp_time = 0.08 " => "gate_ramp_time = $ramp ")
        occursin(first(change), source) || error("WetBedDamBreak.jl no longer contains `$(first(change))`")
        source = replace(source, change)
    end
    withenv("SPH_SOLVER_PRESET" => preset, "SPH_ISPH" => "false", "SPH_OUTPUT_DIR" => folder, "SPH_DURATION" => string(time),
        "SPH_OPEN_PARAVIEW" => "false", "SPH_OPEN_LOG" => "false", "SPH_LIVE_VIEWER" => "false") do
        Base.include_string(Module(), source, SCRIPT)
    end
end

"All particles at the photographs, and the first frame."
function read_frames(folder, depth_mm)
    h5open(joinpath(folder, "WetBedDamBreak.vtkhdf"), "r") do file
        root = haskey(file, "VTKHDF/Particles") ? file["VTKHDF/Particles"] : file["VTKHDF"]
        times, offsets, counts = Float64.(read(root["Steps/Values"])), read(root["Steps/PointOffsets"]), read(root["NumberOfPoints"])
        function frame(k)
            range = offsets[k]+1:offsets[k]+counts[k]
            points, types = root["Points"][:, range], root["PointData/Type"][range]
            velocity = root["PointData/Velocity"][:, range]
            (; t = times[k], x = Float64.(points[1, :]), y = Float64.(points[2, :]), water = types .== Int(Fluid), fixed = types .== Int(Fixed),
                speed = Float64.(hypot.(velocity[1, :], velocity[2, :])))
        end
        return [frame(argmin(abs.(times .- t))) for t in snapshot_times(depth_mm)], frame(1)
    end
end

function read_log(folder)
    log = read(joinpath(folder, "SimulationOutput.log"), String)
    number(pattern) = parse(Float64, match(pattern, log)[1])
    loop = match(r"00 SimulationLoop\s+\d+\s+([0-9.]+)(ms|s|m)", log)
    return (; steps = Int(number(r"\((\d+) steps\)")), seconds = number(r"Simulation took ([0-9.]+)\[s\]"),
        loop_seconds = parse(Float64, loop[1]) * Dict("ms" => 1e-3, "s" => 1.0, "m" => 60.0)[loop[2]])
end

let
    output_dir = abspath(get(ENV, "SPH_OUTPUT_DIR", joinpath(@__DIR__, "runs")))
    repeats = parse(Int, get(ENV, "SPH_REPEATS", "1"))
    ramp = parse(Float64, get(ENV, "SPH_GATE_RAMP", "0.08"))
    rerun = parse(Bool, get(ENV, "SPH_RERUN", "true"))
    for depth_mm in parse.(Int, split(get(ENV, "SPH_DEPTH", "18,38"), ',')), dx in parse.(Float64, split(get(ENV, "SPH_DX", "0.002,0.001"), ',')),
            solver in split(get(ENV, "SPH_SOLVER", "dbc,wcsph"), ',')
        folder = run_folder(output_dir, "julia_$solver", depth_mm, dx, ramp)
        timings = map(1:(rerun ? repeats : 0)) do _
            run_script(joinpath(output_dir, "warmup"), PRESETS[solver], depth_mm, dx, ramp, 0.02)
            run_script(folder, PRESETS[solver], depth_mm, dx, ramp, duration(depth_mm))
            read_log(folder)
        end
        rm(joinpath(output_dir, "warmup"); force = true, recursive = true)
        frames, start = read_frames(folder, depth_mm)
        expected = lattice(depth_mm, dx)
        rounded(start.x[start.fixed], start.y[start.fixed]) == rounded(expected.walls) && count(start.water) == length(expected.water) &&
            length(start.x) == sum(length, expected) || error("case.jl does not describe the particles of WetBedDamBreak.jl")
        save_frames(folder, frames)
        rerun || continue
        seconds, loop = [t.seconds for t in timings], [t.loop_seconds for t in timings]
        append_timing((; code = "SPHExampleGPU", solver, depth_mm, dx, gate_ramp = ramp, folder = basename(folder), particles = length(start.x),
            water = count(start.water), lost = count(start.water) - count(last(frames).water), steps = first(timings).steps, seconds = median(seconds),
            seconds_min = minimum(seconds), seconds_max = maximum(seconds), loop_seconds = median(loop), repeats), output_dir)
    end
end
