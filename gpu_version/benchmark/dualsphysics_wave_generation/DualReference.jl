function dual_root()
    haskey(ENV, "DUALSPHYSICS_ROOT") && return ENV["DUALSPHYSICS_ROOT"]
    for drive in ("G:", "C:", "W:"), parent in ("", "DualSPHysics_v6.0.0")
        root = joinpath(drive * "/", parent, "DualSPHysics_v6.0")
        isdir(root) && return root
    end
    error("Set DUALSPHYSICS_ROOT to the DualSPHysics v6.0 folder containing bin and examples")
end

const QUICK = "--quick" in ARGS
const THEORY_ONLY = "--theory-only" in ARGS
const RUN_DIR = QUICK ? (@__DIR__) : joinpath(@__DIR__, "full")
const DSPH_OUT_DIR = joinpath(RUN_DIR, "reference")
const SYMMETRIC_PRESSURE = "--symmetric-pressure" in ARGS
const CONSERVATIVE_PRESSURE = "--conservative-pressure" in ARGS
if count(identity, (SYMMETRIC_PRESSURE, CONSERVATIVE_PRESSURE, "--corrected-pressure" in ARGS)) > 1
    error("Pass at most one of --symmetric-pressure, --conservative-pressure, or --corrected-pressure")
end
const CORRECTED_PRESSURE = !SYMMETRIC_PRESSURE && !CONSERVATIVE_PRESSURE
const TRIM_BOTH = "--trim-both" in ARGS
const TRIM_PISTON = TRIM_BOTH || "--trim-harmonic" in ARGS
TRIM_BOTH && "--trim-harmonic" in ARGS && error("Select a single piston trim")
TRIM_PISTON && (QUICK || THEORY_ONLY || !CORRECTED_PRESSURE) &&
    error("Piston trims are calibrated for the full corrected-pressure case with the recorded piston")
const TARGET_STOKES_GAUGE = TRIM_PISTON || "--target-stokes-gauge" in ARGS
const TARGET_FOLDER = TRIM_BOTH ? "harmonic_and_gain" : TRIM_PISTON ? "harmonic_only" : "target_stokes"
const OUTPUT_DIR = joinpath(TARGET_STOKES_GAUGE ? joinpath(RUN_DIR, TARGET_FOLDER) : RUN_DIR,
    SYMMETRIC_PRESSURE ? "output_symmetric" :
    (CONSERVATIVE_PRESSURE ? "output_conservative" : "output"))

function run_dual_reference()
    root = dual_root()
    bin = joinpath(root, "bin", "windows")
    definition = read(joinpath(root, "examples", "benchmarks", "03_WaveGeneration", "WaveGeneration_Def.xml"), String)
    for (old, new) in ("regularWaves=\"25\"" => "regularWaves=\"8\"", "Dp=\"waveH/10\"" => "Dp=\"waveH/5\"")
        occursin(old, definition) || error("Unexpected benchmark definition, missing $old")
        QUICK && (definition = replace(definition, old => new))
    end
    out = DSPH_OUT_DIR
    mkpath(out)
    cd(out) do
        write("WaveGen_Def.xml", definition)
        tool(name) = joinpath(bin, name * "_win64.exe")
        run(`$(tool("GenCase")) WaveGen_Def WaveGen -save:all`)
        run(`$(tool("DualSPHysics6.0")) -gpu:0 WaveGen .`)
        run(`$(tool("MeasureTool")) -dirdata data "-pointsdef:ptls[x=0.0:0:1,y=0:0:1,z=-6.00:0.01:1200]" -onlytype:-all,+fluid -elevation:0.4 -savecsv measure/WaveGauge`)
        for (prefix, types) in (("PartFluid", "+fluid"), ("PartBound", "+fixed,+moving"))
            run(`$(tool("PartVTK")) -dirdata data -savevtk particles/$prefix -onlytype:-all,$types`)
        end
    end
end

# Reject stale or incomplete reference runs before replacing Julia output.
function verify_reference(case, duration, interval)
    log = read(joinpath(DSPH_OUT_DIR, "Run.out"), String)
    occursin("Finished execution (code=0)", log) || error("Incomplete DualSPHysics run")
    for (key, target) in (("CaseNfluid", length(case.fluid_pos)), ("CaseNfixed", length(case.fixed_pos)),
                          ("CaseNmoving", length(case.piston_pos)), ("TimeMax", duration), ("TimePart", interval),
                          ("Dp", case.dp), ("KernelH", case.h), ("Cs0", case.c0))
        field = match(Regex("^" * key * "=([0-9.,]+)", "m"), log)
        isnothing(field) && error("DualSPHysics log is missing $key")
        value = parse(Float64, replace(field[1], "," => ""))
        # GenCase prints dp and h to six decimals and computes Cs0 from rounded inputs.
        isapprox(value, target; atol = 1e-6, rtol = 1e-7) || error("DualSPHysics $key = $value, expected $target")
    end
end
