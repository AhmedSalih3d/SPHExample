using Test
using SPHExampleGPU
using CUDA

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
        function variant(key, values)
            settings = Dict("parameter" => key, "values" => values)
            return cb._sweep_case(spec, cb._sweep_plan(spec, settings; root), 2)
        end
        @test variant("shapes.0.points.1.0", [0.1, -0.5])["shapes"][1]["points"][2][1] == -0.5
        @test spec["shapes"][1]["points"][2][1] == 0.0
        @test variant("probes.0.radius", [0.01, 0.02])["probes"][1]["radius"] == 0.02
        @test variant("gpu.useGraph", [true, false])["gpu"]["useGraph"] === false
        @test variant("kernel.type", ["WendlandC2", "CubicSpline"])["kernel"]["type"] == "CubicSpline"
        @test variant("constants.gamma", [6, 7.5])["constants"]["gamma"] == 7.5
        @test_throws ArgumentError variant("gpu.useGraph", [1, 0])
        @test_throws ArgumentError variant("gpu.cellSubdivision", [1, 1.5])
        @test_throws ArgumentError variant("shapes.99.width", [1, 2])
        @test_throws ArgumentError variant("saveLocation", ["one", "two"])
        @test_throws ArgumentError variant("gpu.exportSingleVTKHDF", [true, false])
        @test_throws ArgumentError variant("sweep.parameter", ["alpha", "dx"])
        width = Dict("parameter" => "shapes.1.width", "values" => [0.3, 0.6])
        viscosity = Dict("parameter" => "viscosity.alpha", "values" => [0.01, 0.02, 0.03])
        combo = Dict("parameters" => [width, viscosity], "allGPUs" => true)
        grid = cb._sweep_plan(spec, combo; root)
        @test grid.count == 6
        @test [cb._sweep_values(grid, i) for i in 1:6] == [[w, a] for w in [0.3, 0.6] for a in [0.01, 0.02, 0.03]]
        @test_throws ArgumentError cb._sweep_plan(spec, Dict("parameters" => [viscosity, spec["sweep"]]); root)
        @test_throws ArgumentError cb._sweep_plan(spec, Dict("parameters" => []); root)
        viewer = LiveViewer(; port = 0, open_browser = false)
        try
            @test_throws ArgumentError cb._delete_saved_sweep!(viewer, ".."; root)
            @test_throws ArgumentError cb._delete_saved_sweep!(viewer, basename(plan.dir); root)
            @test isdir(plan.dir)
            cb.run_builder_case!(viewer, spec; sweep_root = root)
            wait(cb.BUILDER_RUN_STATE.task)
            @test cb.builder_run_status()["lastError"] === nothing
            folder = only(cb._saved_sweeps(root))
            ids = cb._open_saved_sweep(viewer, folder; root)
            @test [viewer.vtkhdf_sessions[id].filename for id in ids] == ["alpha = 0.01", "alpha = 0.03"]
            @test ids == cb._open_saved_sweep(viewer, folder; root)
            @test_throws ArgumentError cb._open_saved_sweep(viewer, ".."; root)
            spec["sweep"]["allGPUs"] = true
            spec["sweep"]["values"] = [0.01, 0.03, 0.05]
            cb.run_builder_case!(viewer, spec; sweep_root = root)
            wait(cb.BUILDER_RUN_STATE.task)
            status = cb.builder_run_status()
            @test status["lastError"] === nothing
            @test !status["cancelled"]
            entries = cb.parse_json(read(joinpath(status["saveLocation"], "sweep.json"), String))
            @test [e["gpu"] for e in entries[1:min(3, length(CUDA.devices()))]] == collect(0:min(3, length(CUDA.devices()))-1)
            @test [e["label"] for e in entries] == ["alpha = 0.01", "alpha = 0.03", "alpha = 0.05"]
            parallel = cb._open_saved_sweep(viewer, basename(status["saveLocation"]); root)
            for (a, b) in zip(ids, parallel)
                first_run = viewer.vtkhdf_sessions[a]
                second_run = viewer.vtkhdf_sessions[b]
                @test first_run.times ≈ second_run.times
                @test first_run.point_counts == second_run.point_counts
                points(s) = SPHExampleGPU.LiveViewerModule._h5_read_points_slice(
                    s.file[s.particle_group_path], last(s.point_offsets), last(s.point_counts))
                @test points(first_run) ≈ points(second_run) rtol = 1e-5
            end
            if length(CUDA.devices()) > 1
                pause_simulation!(viewer)
                run = cb.run_builder_case!(viewer, spec; sweep_root = root)
                task = cb.BUILDER_RUN_STATE.task
                # The second GPU can finish while the live preview worker is paused.
                @test timedwait(() -> occursin("2/3 complete", cb.builder_run_status()["simulationName"]) ||
                                    istaskdone(task), 60) == :ok
                cb.cancel_builder_case!(viewer, run["runId"])
                wait(task)
                status = cb.builder_run_status()
                @test status["cancelled"] && status["lastError"] === nothing
                saved = cb.parse_json(read(joinpath(status["saveLocation"], "sweep.json"), String))
                @test [e["label"] for e in saved] == ["alpha = 0.03", "alpha = 0.05"]
            end
            spec["sweep"] = combo
            cb.run_builder_case!(viewer, spec; sweep_root = root)
            wait(cb.BUILDER_RUN_STATE.task)
            status = cb.builder_run_status()
            @test status["lastError"] === nothing
            runs = cb._open_saved_sweep(viewer, basename(status["saveLocation"]); root)
            @test length(runs) == 6
            @test [viewer.vtkhdf_sessions[id].filename for id in runs] ==
                ["shapes.1.width = $w · viscosity.alpha = $a" for w in width["values"] for a in viscosity["values"]]
            small, large = runs[1], runs[4]
            @test first(viewer.vtkhdf_sessions[small].point_counts) < first(viewer.vtkhdf_sessions[large].point_counts)
            cb._delete_saved_sweep!(viewer, folder; root)
            @test !ispath(joinpath(root, folder))
            @test all(id -> !haskey(viewer.vtkhdf_sessions, id), ids)
            @test all(id -> haskey(viewer.vtkhdf_sessions, id), runs)
            @test_throws ArgumentError cb._delete_saved_sweep!(viewer, folder; root)
        finally
            close(viewer)
        end
    end
end
