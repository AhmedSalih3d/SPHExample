function dual_root()
    haskey(ENV, "DUALSPHYSICS_ROOT") && return ENV["DUALSPHYSICS_ROOT"]
    for drive in ("G:", "C:", "W:"), parent in ("", "DualSPHysics_v6.0.0")
        root = joinpath(drive * "/", parent, "DualSPHysics_v6.0")
        isdir(root) && return root
    end
    error("Set DUALSPHYSICS_ROOT to the DualSPHysics v6.0 folder containing bin and examples")
end

function run_dual_reference()
    root = dual_root()
    bin = joinpath(root, "bin", "windows")
    definition = read(joinpath(root, "examples", "benchmarks", "03_WaveGeneration", "WaveGeneration_Def.xml"), String)
    for (old, new) in ("regularWaves=\"25\"" => "regularWaves=\"8\"", "Dp=\"waveH/10\"" => "Dp=\"waveH/5\"")
        occursin(old, definition) || error("Unexpected benchmark definition, missing $old")
        definition = replace(definition, old => new)
    end
    out = joinpath(@__DIR__, "reference")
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
