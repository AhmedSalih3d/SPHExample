using Test
using SPHExampleGPU
using CUDA

@testset "Case Builder inlet boundaries" begin
    builder = SPHExampleGPU.LiveViewerModule.CaseBuilder
    cases = Dict(t["id"] => t["spec"] for t in builder.builder_templates())
    @test builder._build_simulation_objects(cases["dam_break_2d"]).sim_open === nothing
    for (id, model) in (("inlet_channel_2d", OpenChannel), ("inlet_jet_2d", ImpingingJet))
        spec = deepcopy(cases[id])
        spec["simulationTime"] = 0.045
        spec["outputTimes"] = 0.015
        built = builder._build_simulation_objects(spec)
        @test built.sim_open isa model
        @test built.total_n == sum(length(g.Particles.Position) for g in built.sim_geometries)
        reserve = only(filter(g -> g.Type == Frozen, built.sim_geometries))
        @test length(reserve.Particles.Position) == (model === OpenChannel ? 10 : 9) * 3
        @test occursin("SimOpenBoundaries = SimOpenBoundaries", builder.generate_case_script(spec))
        for (key, value) in (("velocity", 0), ("inletLayers", 2), ("right", -1))
            invalid = deepcopy(spec)
            invalid["inlet"][key] = value
            @test_throws ArgumentError builder.generate_case_script(invalid)
        end
        if CUDA.functional()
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
                particles = Base.include_string(Module(:InletBuilderTest), script, "InletBuilder.jl")
                @test length(particles) == built.total_n
                # Retired outlet particles also become Frozen. Only unspent
                # inlet particles retain the reserve marker after emission.
                @test count(==(built.sim_open.reserve_marker), particles.GroupMarker) == (model === OpenChannel ? 20 : 18)
            end
        end
    end
    spec = deepcopy(cases["inlet_channel_2d"])
    spec["dimensions"] = 3
    merge!(spec["inlet"], Dict("yMin" => 0.02, "yMax" => 0.18))
    floor, water = spec["shapes"]
    merge!(floor, Dict("kind" => "rectangle", "x" => -0.16, "y" => 0.0, "width" => 1.32,
        "height" => 0.2, "zMin" => -0.08, "zMax" => 0.0))
    merge!(water, Dict("height" => 0.16, "zMin" => 0.02, "zMax" => 0.2))
    spec["simulationTime"] = spec["outputTimes"] = 0.002
    spec["timeStepping"] = "ISPHTimeStepping"
    spec["inlet"]["outletPressure"] = 15.0
    @test builder._build_simulation_objects(spec).sim_open.outlet_pressure == 15
    if CUDA.functional()
        mktempdir() do dir
            spec["saveLocation"] = dir
            script = replace(builder.generate_case_script(spec), "open_live_viewer = true" => "open_live_viewer = false")
            particles = Base.include_string(Module(:Inlet3DTest), script, "Inlet3D.jl")
            @test all(isfinite, particles.Density)
        end
    end
    spec["gpu"]["dualGPU"] = true
    @test_throws ArgumentError builder.generate_case_script(spec)
    spec["gpu"]["dualGPU"] = false
    spec["periodicity"] = Dict("mode" => "x", "x" => Dict("min" => 0, "max" => 1))
    @test_throws ArgumentError builder.generate_case_script(spec)
end
