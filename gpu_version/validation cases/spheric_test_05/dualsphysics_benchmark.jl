# Run the DualSPHysics twin of WetBedDamBreak.jl. score.jl measures the result.
# Requires Windows, DualSPHysics 6.0 and an NVIDIA GPU.
#
#     julia --project=gpu_version "gpu_version/validation cases/spheric_test_05/dualsphysics_benchmark.jl" C:/DualSPHysics_v6.0
#
# SPH_DEPTH=18,38   SPH_DX=0.002,0.001   SPH_GATE_RAMP=0.08   SPH_REPEATS=1   SPH_RERUN=true   SPH_OUTPUT_DIR
# The case file is written here: the same particles, sound speed, smoothing length, viscosity, density diffusion,
# gate motion and output times as the Julia run with `SPH_SOLVER=dbc`.
include(joinpath(@__DIR__, "case.jl"))

# GenCase fills a box up to and including its faces, so the faces pass through the outermost particle centres.
box(x, z, width, height, dx) = """
                    <drawbox>
                        <boxfill>solid</boxfill>
                        <point x="$(x + dx / 2)" y="-1" z="$(z + dx / 2)" />
                        <size x="$(width - dx)" y="2" z="$(height - dx)" />
                    </drawbox>"""

"Rest to 1.5 m/s over `ramp` seconds, 0.25 s at 1.5 m/s, then at rest."
gate_motion(ramp) = (ramp > 0 ? """
                <mvrectace id="1" duration="$ramp" next="2">
                    <velini x="0" y="0" z="0" />
                    <ace x="0" y="0" z="$(GATE_SPEED / ramp)" />
                </mvrectace>""" : "") * """
                <mvrect id="$(ramp > 0 ? 2 : 1)" duration="$GATE_LIFT_TIME">
                    <vel x="0" y="0" z="$GATE_SPEED" />
                </mvrect>"""

function case_file(path, depth_mm, dx, ramp)
    wall, top, gate = WALL_LAYERS * dx, (round(Int, TANK_HEIGHT / dx) + 1) * dx, gate_thickness(dx)
    times = vcat(0.0, output_times(depth_mm))
    # Particles lie on pointmin + k dp, which puts them at the cell centres used by WetBedDamBreak.jl.
    origin = 0.5dx - (WALL_LAYERS + 3) * dx
    write(path * ".xml", """
<?xml version="1.0" encoding="UTF-8" ?>
<case>
    <casedef>
        <constantsdef>
            <gravity x="0" y="0" z="-9.81" />
            <rhop0 value="1000" />
            <rhopgradient value="2" />
            <hswl value="$DAM_HEIGHT" auto="false" />
            <gamma value="7" />
            <speedsystem value="0" auto="true" />
            <coefsound value="20" />
            <speedsound value="$SOUND_SPEED" auto="false" />
            <coefh value="1.3" />
            <cflnumber value="0.2" />
        </constantsdef>
        <mkconfig boundcount="240" fluidcount="10" />
        <geometry>
            <definition dp="$dx">
                <pointref x="$origin" y="0" z="$origin" />
                <pointmin x="$origin" y="0" z="$origin" />
                <pointmax x="$(TANK_LENGTH + wall + 3dx)" y="0" z="0.7" />
            </definition>
            <commands>
                <mainlist>
                    <setshapemode>actual | bound</setshapemode>
                    <setdrawmode mode="full" />
                    <setmkbound mk="0" />
$(box(-wall, -wall, TANK_LENGTH + 2wall, wall, dx))
$(box(-wall, 0, wall, top, dx))
$(box(TANK_LENGTH, 0, wall, top, dx))
                    <setmkbound mk="1" />
$(box(DAM_LENGTH, 0, gate, GATE_HEIGHT, dx))
                    <setmkfluid mk="0" />
$(box(0, 0, DAM_LENGTH, DAM_HEIGHT, dx))
$(box(DAM_LENGTH + gate, 0, TANK_LENGTH - DAM_LENGTH - gate, depth_mm / 1000, dx))
                </mainlist>
            </commands>
        </geometry>
        <motion>
            <objreal ref="1">
                <begin mov="1" start="0" />$(gate_motion(ramp))
            </objreal>
        </motion>
    </casedef>
    <execution>
        <special>
            <timeout>
$(join(["                <tout time=\"$a\" timeout=\"$(round(b - a; digits = 4))\" />" for (a, b) in zip(times, vcat(times[2:end], last(times) + 1))], "\n"))
            </timeout>
        </special>
        <parameters>
            <parameter key="SavePosDouble" value="N" />
            <parameter key="Boundary" value="DBC" />
            <parameter key="StepAlgorithm" value="SYM" />
            <parameter key="Kernel" value="WC2" />
            <parameter key="ViscoTreatment" value="ART" />
            <parameter key="Visco" value="0.04" />
            <parameter key="ViscoBoundFactor" value="1" />
            <parameter key="Turbulence" value="NO" />
            <parameter key="DensityDT" value="FO" />
            <parameter key="DensityDTvalue" value="0.1" />
            <parameter key="Shifting" value="NO" />
            <parameter key="RigidAlgorithm" value="SPH" />
            <parameter key="CoefDtMin" value="0.05" />
            <parameter key="DtAllParticles" value="N" />
            <parameter key="TimeMax" value="$(duration(depth_mm))" />
            <parameter key="TimeOut" value="0.01" />
            <parameter key="RhopOutMin" value="700" />
            <parameter key="RhopOutMax" value="1300" />
            <simulationdomain>
                <posmin x="default" y="default" z="default" />
                <posmax x="default" y="default" z="0.7" />
            </simulationdomain>
        </parameters>
    </execution>
</case>
""")
    return path
end

function read_frame(path)
    lines = readlines(path)
    names = first.(split.(strip.(split(lines[4], ';')), ' '))
    rows = [split(line, ';') for line in lines[5:end] if count(';', line) >= length(names) - 1]
    column(name) = (k = findfirst(==(name), names); [parse(Float64, row[k]) for row in rows])
    return (; t = parse(Float64, first(split(lines[2], ';'))), x = column("Pos.x"), y = column("Pos.z"), density = column("Rhop"))
end

function frame(tools, folder, part, type)
    run(pipeline(`$(joinpath(tools, "PartVTK_win64.exe")) -dirdata $(joinpath(folder, "data")) -savecsv $(joinpath(folder, "csv", type))
        -onlytype:-all,+$type -vars:-all,+rhop -first:$part -last:$part`; stdout = devnull))
    path = joinpath(folder, "csv", "$(type)_$(lpad(part, 4, '0')).csv")
    result = read_frame(path)
    rm(path)
    return result
end

runtime(log, label) = parse(Float64, replace(match(Regex(label * raw"\.*: ([0-9.,]+)"), log)[1], "," => ""))

let
    tools = joinpath(abspath(ARGS[1]), "bin", "windows")
    output_dir = abspath(get(ENV, "SPH_OUTPUT_DIR", joinpath(@__DIR__, "runs")))
    repeats = parse(Int, get(ENV, "SPH_REPEATS", "1"))
    ramp = parse(Float64, get(ENV, "SPH_GATE_RAMP", "0.08"))
    rerun = parse(Bool, get(ENV, "SPH_RERUN", "true"))
    constants = SimulationConstants{Float64}(2; dx = 0.002, ρ₀ = 1000.0, g = 9.81, c₀ = SOUND_SPEED)
    mkpath(output_dir)
    for depth_mm in parse.(Int, split(get(ENV, "SPH_DEPTH", "18,38"), ',')), dx in parse.(Float64, split(get(ENV, "SPH_DX", "0.002,0.001"), ','))
        folder = run_folder(output_dir, "dualsphysics_DBC", depth_mm, dx, ramp)
        timings = map(1:(rerun ? repeats : 0)) do _
            rm(folder; force = true, recursive = true)
            mkpath(folder)
            definition = case_file(joinpath(folder, "WetBed_Def"), depth_mm, dx, ramp)
            run(pipeline(`$(joinpath(tools, "GenCase_win64.exe")) $definition $(joinpath(folder, "case")) -save:all`; stdout = devnull))
            run(pipeline(`$(joinpath(tools, "DualSPHysics6.0_win64.exe")) -gpu -dbc $(joinpath(folder, "case")) $folder`; stdout = devnull))
            log = read(joinpath(folder, "Run.out"), String)
            (; seconds = runtime(log, "Total Runtime"), loop_seconds = runtime(log, "Simulation Runtime"), steps = Int(runtime(log, "Steps of simulation")))
        end

        # The start must be the start of WetBedDamBreak.jl: the same particles and the same density.
        expected = lattice(depth_mm, dx)
        water, bound = frame(tools, folder, 0, "fluid"), frame(tools, folder, 0, "bound")
        rounded(water.x, water.y) == rounded(expected.water) && rounded(bound.x, bound.y) == rounded(vcat(expected.walls, expected.gate)) ||
            error("GenCase did not produce the particles of WetBedDamBreak.jl")
        level = [x < DAM_LENGTH ? DAM_HEIGHT : depth_mm / 1000 for x in water.x]
        density = [hydrostatic_density([SVector(0.0, y)], constants; water_level)[1] for (y, water_level) in zip(water.y, level)]
        println("largest difference of the initial density: $(maximum(abs, water.density - density)) kg/m3")

        parts = [findfirst(==(t), vcat(0.0, output_times(depth_mm))) - 1 for t in snapshot_times(depth_mm)]
        frames = map(parts) do part
            wet, wall = frame(tools, folder, part, "fluid"), frame(tools, folder, part, "bound")
            (; wet.t, x = vcat(wet.x, wall.x), y = vcat(wet.y, wall.y), water = vcat(trues(length(wet.x)), falses(length(wall.x))))
        end
        save_frames(folder, frames)
        rerun || continue
        seconds, loop = [t.seconds for t in timings], [t.loop_seconds for t in timings]
        append_timing((; code = "DualSPHysics 6.0", solver = "DBC", depth_mm, dx, gate_ramp = ramp, folder = basename(folder),
            particles = length(water.x) + length(bound.x), water = length(water.x), lost = length(water.x) - count(last(frames).water),
            steps = first(timings).steps, seconds = median(seconds), seconds_min = minimum(seconds), seconds_max = maximum(seconds),
            loop_seconds = median(loop), repeats), output_dir)
    end
end
