using Test
using SPHExampleGPU

@testset "Browser sweep" begin
    cb = SPHExampleGPU.LiveViewerModule.CaseBuilder
    spec = first(cb.builder_templates())["spec"]
    spec["simulationTime"] = 0.035
    spec["dx"] = 0.04
    spec["sweep"] = Dict("parameter" => "alpha", "values" => [0.01, 0.03])
    mktempdir() do root
        @test_throws ArgumentError cb._sweep_plan(spec, Dict("parameter" => "dx", "values" => [0, 1]); root)
        @test_throws ArgumentError cb._sweep_plan(spec, Dict("parameter" => "nu0", "values" => [1, 2]); root)
        plan = cb._sweep_plan(spec, spec["sweep"]; root)
        @test cb._sweep_case(spec, plan, 2)["viscosity"]["alpha"] == 0.03
        @test spec["viscosity"]["alpha"] == 0.02
        viewer = LiveViewer(; port = 0, open_browser = false)
        try
            cb.run_builder_case!(viewer, spec; sweep_root = root)
            wait(cb.BUILDER_RUN_STATE.task)
            @test cb.builder_run_status()["lastError"] === nothing
            folder = only(cb._saved_sweeps(root))
            ids = cb._open_saved_sweep(viewer, folder; root)
            @test [viewer.vtkhdf_sessions[id].filename for id in ids] == ["alpha = 0.01", "alpha = 0.03"]
            @test ids == cb._open_saved_sweep(viewer, folder; root)
            @test_throws ArgumentError cb._open_saved_sweep(viewer, ".."; root)
        finally
            close(viewer)
        end
    end
end
