using Test
using CUDA
using SPHExampleGPU

@testset "Case Builder periodic boundaries" begin
    builder = SPHExampleGPU.LiveViewerModule.CaseBuilder
    spec = first(builder.builder_templates())["spec"]
    spec["dx"] = 0.04
    @test builder._build_simulation_objects(spec).sim_meta.Periodicity === nothing
    @test !occursin("Periodicity =", builder.generate_case_script(spec))
    cfg = spec["periodicity"] = builder.parse_json("""{
        "mode":"x", "x":{"min":-0.1,"max":1.7},
        "y":{"min":-0.1,"max":1.1,"shift":0.3}, "z":{"min":0,"max":1,"shift":-0.1}
    }""")
    p = builder._build_simulation_objects(spec).sim_meta.Periodicity
    @test p isa PeriodicBoundary{2}
    @test p.axis == 1 && p.translation[2] == 0.3
    @test occursin("Periodicity = PeriodicBoundary{2}(1; min = -0.1, max = 1.7, shift = (0.0, 0.3))", builder.generate_case_script(spec))
    @test builder._builder_periodicity(spec, 3).translation[3] == -0.1
    cfg["mode"] = "z"
    @test_throws ArgumentError builder.generate_case_script(spec)
    @test builder._builder_periodicity(spec, 3).axis == 3
    three = deepcopy(spec)
    three["dimensions"] = 3
    @test builder._build_simulation_objects(three).sim_meta.Periodicity.axis == 3
    @test occursin("PeriodicBoundary{3}(3;", builder.generate_case_script(three))
    cfg["mode"] = "box"
    @test_throws ArgumentError builder.generate_case_script(spec)
    spec["boundaryMode"] = "NoMDBC"
    @test builder._builder_periodicity(spec, 3) isa PeriodicBox{3}
    box = builder._build_simulation_objects(spec).sim_meta.Periodicity
    @test Tuple(box.upper) == (1.7, 1.1)
    @test occursin("Periodicity = PeriodicBox{2}((-0.1, -0.1), (1.7, 1.1))", builder.generate_case_script(spec))
    spec["gpu"]["dualGPU"] = true
    @test occursin("SimDualGPU = DualGPU(),", builder.generate_case_script(spec))
    spec["gpu"]["dualGPU"] = false
    for hi in (nothing, -0.1, 0.0, Inf)
        cfg["x"]["max"] = hi
        @test_throws ArgumentError builder.generate_case_script(spec)
    end
    cfg["x"]["max"] = 1.7
    if CUDA.functional()
        spec["simulationTime"] = spec["outputTimes"] = 0.002
        for mode in ("x", "box")
            cfg["mode"] = mode
            mktempdir() do dir
                spec["saveLocation"] = dir
                viewer = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
                try
                    builder.run_builder_case!(viewer, spec)
                    wait(builder.BUILDER_RUN_STATE.task)
                    @test builder.builder_run_status()["lastError"] === nothing
                    @test live_viewer_stats(viewer).status == "completed"
                finally
                    close(viewer)
                end
            end
            mktempdir() do dir
                spec["saveLocation"] = dir
                script = replace(builder.generate_case_script(spec), "open_live_viewer = true" => "open_live_viewer = false")
                particles = Base.include_string(Module(:PeriodicBuilderTest), script, "PeriodicBuilder.jl")
                @test !isempty(particles)
            end
        end
    end
end
