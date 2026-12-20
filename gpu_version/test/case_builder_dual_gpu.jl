using Test
using SPHExampleGPU
using CUDA

@testset "Case Builder Dual-GPU execution and export" begin
    builder = SPHExampleGPU.LiveViewerModule.CaseBuilder
    spec = first(builder.builder_templates())["spec"]
    gpu = spec["gpu"]
    delete!(gpu, "dualGPU") # Older saved case
    @test builder._build_simulation_objects(spec).sim_dual_gpu === nothing
    @test !occursin("SimDualGPU", builder.generate_case_script(spec))

    gpu["dualGPU"] = true
    built = builder._build_simulation_objects(spec)
    @test built.sim_dual_gpu isa DualGPU
    @test built.sim_dual_gpu.devices === nothing
    @test occursin("SimDualGPU = DualGPU(),", builder.generate_case_script(spec))

    # Ergonomic string modes ("auto", "virtual")
    gpu["dualGPU"] = "auto"
    @test builder._builder_dual_gpu(spec).fallback_single_gpu
    @test occursin("SimDualGPU = DualGPU(:auto),", builder.generate_case_script(spec))
    gpu["dualGPU"] = "virtual"
    @test builder._builder_dual_gpu(spec).virtual_single_gpu
    @test occursin("SimDualGPU = DualGPU(:virtual),", builder.generate_case_script(spec))
    gpu["dualGPU"] = true

    # All time-stepping schemes, diagnostics, floating bodies, and prescribed motion are now supported!
    for scheme in ("SymplecticTimeStepping", "SingleNeighborTimeStepping", "ISPHTimeStepping", "RK4TimeStepping", "DualSPHysicsSymplectic")
        spec["timeStepping"] = scheme
        @test builder._builder_dual_gpu(spec) isa DualGPU
    end
    spec["timeStepping"] = "RK4TimeStepping"
    @test builder._build_simulation_objects(spec).sim_dual_gpu isa DualGPU
    @test occursin("SimDualGPU = DualGPU(),", builder.generate_case_script(spec))

    spec["timeStepping"] = "SingleNeighborTimeStepping"
    gpu["timestepDiagnosticsEvery"] = 1
    @test occursin("SimDualGPU = DualGPU(),", builder.generate_case_script(spec))
    gpu["timestepDiagnosticsEvery"] = 0

    shape = first(spec["shapes"])
    shape["type"] = "Floating"
    @test occursin("SimDualGPU = DualGPU(),", builder.generate_case_script(spec))
    shape["type"] = "Moving"
    shape["motion"] = Dict("mode" => "prescribed")
    @test builder._builder_dual_gpu(spec) isa DualGPU
    shape["motion"]["mode"] = "linear"
    @test builder._builder_dual_gpu(spec) isa DualGPU
end

if CUDA.functional() && length(CUDA.devices()) >= 2
    @testset "Dual-GPU live builder $scheme" for scheme in ("SymplecticTimeStepping", "ISPHTimeStepping")
        builder = SPHExampleGPU.LiveViewerModule.CaseBuilder
        spec = first(builder.builder_templates())["spec"]
        spec["gpu"]["dualGPU"] = true
        spec["timeStepping"] = scheme
        spec["dx"] = 0.05
        spec["simulationTime"] = 0.005
        spec["outputTimes"] = 0.005
        if scheme == "ISPHTimeStepping"
            spec["boundaryMode"] = "NoMDBC"
            spec["viscosity"] = Dict("type" => "Laminar", "nu0" => 0.01)
            spec["isph"] = Dict("free_surface" => true, "boundary_pressure_bc" => "adami")
        end
        mktempdir() do output
            spec["saveLocation"] = output
            viewer = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
            try
                @test builder.run_builder_case!(viewer, spec)["started"]
                wait(builder.BUILDER_RUN_STATE.task)
                @test builder.builder_run_status()["lastError"] === nothing
                stats = live_viewer_stats(viewer)
                @test stats.frames_published >= 2
                @test stats.status == "completed"
            finally
                close(viewer)
            end
        end
    end
end
