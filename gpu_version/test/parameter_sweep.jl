using Test
include("../example/ParameterSweep.jl")

@testset "Parameter sweep" begin
    mktempdir() do root
        @test_throws ArgumentError run_parameter_sweep(identity, :alpha, []; output_dir = root)
        result = run_parameter_sweep(dam_break_case, :alpha, [0.01, 0.02, 0.05];
                                     output_dir = root, port = 0, open_browser = false)
        try
            @test first.(result.runs) == ["alpha = 0.01", "alpha = 0.02", "alpha = 0.05"]
            @test length(unique(last.(result.runs))) == 3
            @test length(result.viewer.vtkhdf_sessions) == 3
            for id in split(last(split(result.url, "=")), ",")
                session = result.viewer.vtkhdf_sessions[id]
                @test session.frame_count > 1
                @test !isempty(SPHExampleGPU.LiveViewerModule._pack_vtkhdf_frame_binary(session, 1, 100))
            end
        finally
            close(result.viewer)
        end
        @test all(isfile, last.(result.runs))
        replay = open_sweep_viewer(only(readdir(root; join = true)); open_browser = false, port = 0)
        try
            @test replay.runs == result.runs
        finally
            close(replay.viewer)
        end
    end
end
