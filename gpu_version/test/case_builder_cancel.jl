using Test
using SPHExampleGPU
using CUDA

@testset "Case Builder cancellation and line measurements" begin
    builder = SPHExampleGPU.LiveViewerModule.CaseBuilder
    spec = first(t["spec"] for t in builder.builder_templates() if t["id"] == "dam_break_2d")
    spec["probes"] = [Dict("name" => "Line_$i", "probeType" => "velocity", "x" => 0.2, "y" => y)
                      for (i, y) in enumerate((0.1, 0.2, 0.3))]
    probes = builder._build_simulation_objects(spec).sim_meas.velocity_probes
    @test [p.location for p in probes] == [(0.2, 0.1), (0.2, 0.2), (0.2, 0.3)]
    script = builder.generate_case_script(spec)
    @test all(p -> occursin(repr(p.name), script), probes)
    @test_throws ArgumentError builder.cancel_builder_case!(nothing, 0)
    if CUDA.functional()
        mktempdir() do dir
            viewer = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
            try
                spec["dx"] = 0.04
                spec["simulationTime"] = 1.0
                spec["outputTimes"] = 0.01
                spec["saveLocation"] = dir
                pause_simulation!(viewer)
                id = builder.run_builder_case!(viewer, spec)["runId"]
                task = builder.BUILDER_RUN_STATE.task
                @test timedwait(() -> viewer.frames_published[] > 0 || istaskdone(task), 120) == :ok
                @test live_viewer_stats(viewer).status == "paused"
                @test_throws ArgumentError builder.cancel_builder_case!(viewer, id - 1)
                io = IOBuffer()
                body = Vector{UInt8}(codeunits("{\"runId\":$id}"))
                @test builder.handle_builder_request!(viewer, "POST", "/api/builder/cancel",
                    Dict{String, String}(), body, io)
                @test occursin("200 OK", String(take!(io)))
                @test timedwait(() -> istaskdone(task), 60) == :ok
                istaskdone(task) || resume_simulation!(viewer)
                wait(task)
                status = builder.builder_run_status()
                @test !status["running"] && status["cancelled"] && !status["cancelling"]
                @test status["lastError"] === nothing
                @test live_viewer_stats(viewer).status == "cancelled"
                @test !is_simulation_paused(viewer)
                @test_throws ArgumentError builder.cancel_builder_case!(viewer, id)
            finally
                close(viewer)
            end
        end
    end
end
