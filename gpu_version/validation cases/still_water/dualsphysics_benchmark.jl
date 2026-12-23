# Run DualSPHysics examples/mdbc/01_StillWedge and measure it like StillWater.jl.
# Requires Windows, DualSPHysics 6.0 and an NVIDIA GPU.
#
#     julia --project=gpu_version "gpu_version/validation cases/still_water/dualsphysics_benchmark.jl" C:/DualSPHysics_v6.0
#
# SPH_DX=0.02,0.01   SPH_REPEATS=1   SPH_OUTPUT_DIR
# The case files for 0.02 m and 0.01 m are used unchanged. For 0.005 m the 0.01 m file is refined.
include(joinpath(@__DIR__, "tank.jl"))

const MODES = ("DBC" => "-dbc", "mDBC 2022" => "-mdbc22", "mDBC no-slip" => "-mdbc_ns")

function refined_case(source, path)
    text = read(joinpath(source, "CaseStillWedgeHR_Def.xml"), String)
    # The wetted surface lies half a spacing inside the first wall particles.
    for change in ("dp=\"0.01\"" => "dp=\"0.005\"", "x=\"0.005\"" => "x=\"0.0025\"", "z=\"0.005\"" => "z=\"0.0025\"",
            "z=\"0.255\"" => "z=\"0.2525\"", "x=\"2.195\"" => "x=\"2.1975\"")
        text = replace(text, change)
    end
    write(path * ".xml", text)
    return path
end

runtime(log, label) = parse(Float64, match(Regex(label * raw"\.*: ([0-9.,]+)"), log)[1])

function read_frame(path)
    lines = readlines(path)
    rows = [split(line, ';') for line in lines[5:end] if count(';', line) > 5]
    names = first.(split.(strip.(split(lines[4], ';')), ' '))
    column(name) = (k = findfirst(==(name), names); [parse(Float64, row[k]) for row in rows])
    return (; t = parse(Float64, first(split(lines[2], ';'))), x = column("Pos.x"), z = column("Pos.z"), pressure = column("Press"),
        speed = hypot.(column("Vel.x"), column("Vel.z")))
end

let
    root = abspath(ARGS[1])
    tools, source = joinpath(root, "bin", "windows"), joinpath(root, "examples", "mdbc", "01_StillWedge")
    output_dir = abspath(get(ENV, "SPH_OUTPUT_DIR", joinpath(@__DIR__, "runs")))
    repeats = parse(Int, get(ENV, "SPH_REPEATS", "1"))
    mkpath(output_dir)
    for dx in parse.(Float64, split(get(ENV, "SPH_DX", "0.02,0.01"), ',')), (mode, option) in MODES
        folder = joinpath(output_dir, "dualsphysics_$(replace(mode, ' ' => '_'))_dx$(dx)")
        definition = dx == 0.02 ? joinpath(source, "CaseStillWedgeLR_Def") : dx == 0.01 ? joinpath(source, "CaseStillWedgeHR_Def") :
            dx == 0.005 ? refined_case(source, joinpath(output_dir, "CaseStillWedge_dp0.005_Def")) :
            throw(ArgumentError("SPH_DX must be 0.02, 0.01 or 0.005"))
        local log
        seconds = map(1:repeats) do _
            rm(folder; force = true, recursive = true)
            run(pipeline(`$(joinpath(tools, "GenCase_win64.exe")) $definition $(joinpath(folder, "case")) -save:all`; stdout = devnull))
            run(pipeline(`$(joinpath(tools, "DualSPHysics6.0_win64.exe")) -gpu $option $(joinpath(folder, "case")) $folder`; stdout = devnull))
            log = read(joinpath(folder, "Run.out"), String)
            runtime(log, "Total Runtime")
        end
        frames = map(0:10:400) do k
            run(pipeline(`$(joinpath(tools, "PartVTK_win64.exe")) -dirdata $(joinpath(folder, "data")) -savecsv $(joinpath(folder, "csv", "f"))
                -onlytype:-all,+fluid -vars:-all,+vel,+press -first:$k -last:$k`; stdout = devnull))
            read_frame(joinpath(folder, "csv", "f_$(lpad(k, 4, '0')).csv"))
        end
        history, errors = summarize(frames, dx)
        save_results(folder, history, last(frames))
        walls, water = tank_particles(dx)
        sort!(seconds)
        steps = Int(runtime(replace(log, "," => ""), "Steps of simulation"))
        append_summary((; code = "DualSPHysics 6.0", solver = mode, dx, particles = length(walls) + length(water), steps,
            seconds = seconds[(repeats + 1) ÷ 2], seconds_min = first(seconds), seconds_max = last(seconds), repeats, errors...),
            joinpath(output_dir, "summary.csv"))
    end
end
