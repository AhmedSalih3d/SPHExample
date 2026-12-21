module ISPHExamplesTests

using Test
using SPHExampleGPU
using CUDA

const ISPH_FOLDER = normpath(joinpath(@__DIR__, "..", "example", "ISPH"))
const RUN_ISPH_SCRIPT = joinpath(ISPH_FOLDER, "RunISPH.jl")

module RunnerMod
    using SPHExampleGPU
end
Base.include(RunnerMod, RUN_ISPH_SCRIPT) do expr
    expr isa Expr && expr.head === :if ? nothing : expr
end

@testset "ISPH folder catalog & list-group selector (max 5 at a time)" begin
    @test isdir(ISPH_FOLDER)
    @test RunnerMod.MAX_ISPH_CASES_AT_ONCE == 5
    @test length(RunnerMod.ISPH_CASE_CATALOG) == 37

    buf = IOBuffer()
    RunnerMod.print_isph_catalog(buf)
    catalog_txt = String(take!(buf))
    for grp in RunnerMod.ISPH_CASE_GROUPS
        @test occursin(grp, catalog_txt)
    end

    # Selection validation: 1..5 allowed, 0 or >5 rejected
    sel3 = RunnerMod.resolve_isph_selection("1, MovingSquare2d, LidDrivenCavity2d.jl")
    @test [c.id for c in sel3] == ["Dambreak2dMDBC", "MovingSquare2d", "LidDrivenCavity2d"]

    sel5 = RunnerMod.resolve_isph_selection("1,2,3,4,5")
    @test length(sel5) == 5

    # Duplicate entries collapse before max-5 check
    sel_dup = RunnerMod.resolve_isph_selection("1, Dambreak2dMDBC, 2, 3, 4, 5")
    @test length(sel_dup) == 5

    @test_throws ArgumentError RunnerMod.resolve_isph_selection("")
    @test_throws ArgumentError RunnerMod.resolve_isph_selection("1,2,3,4,5,6")
    @test_throws ArgumentError RunnerMod.resolve_isph_selection("0")
    @test_throws ArgumentError RunnerMod.resolve_isph_selection("999")
    @test_throws ArgumentError RunnerMod.resolve_isph_selection("NonExistentCase")

    # Every script in ISPH_CASE_CATALOG exists, parses cleanly, and defines its entry function
    for entry in RunnerMod.ISPH_CASE_CATALOG
        path = joinpath(ISPH_FOLDER, entry.script)
        @test isfile(path)
        mod = RunnerMod.make_isph_case_module("LoadCheck_$(entry.id)")
        Base.include(mod, path)
        @test Base.invokelatest(isdefined, mod, entry.entry_fn)
        @test Base.invokelatest(getfield, mod, entry.entry_fn) isa Function
    end
end

@testset "Case Builder ISPH presets & batch limit" begin
    CB = SPHExampleGPU.LiveViewerModule.CaseBuilder
    @test CB.MAX_BUILDER_ISPH_BATCH == 5
    all_tpls = CB.builder_templates()
    isph_tpls = [t for t in all_tpls if get(t, "category", "") == "isph"]
    @test length(isph_tpls) >= 18

    groups = Set(t["group"] for t in isph_tpls)
    @test "2D Free-Surface & Waves" in groups
    @test "2D Enclosed & Open-Boundary" in groups
    @test "3D Free-Surface & Hulls" in groups
    @test "SPHERIC Validation (ISPH)" in groups

    for t in isph_tpls
        spec = t["spec"]
        @test spec["timeStepping"] == "ISPHTimeStepping"
        @test spec["densityDiffusion"]["type"] == "ZeroDensityDiffusion"
        @test spec["shiftingMode"] == "NoShifting"
        @test haskey(spec, "isph")
    end

    @test_throws ArgumentError CB.run_builder_batch!(nothing, Any[])
    six_specs = [isph_tpls[1]["spec"] for _ in 1:6]
    @test_throws ArgumentError CB.run_builder_batch!(nothing, six_specs)
end

if CUDA.functional()
    @testset "ISPH 5-case batch GPU smoke run across all 4 groups" begin
        mktempdir() do tmp_out
            batch = RunnerMod.resolve_isph_selection(
                "Dambreak2dMDBC,LidDrivenCavity2d,Poiseuille2d,VResolutionDamBreak2d,FlexibleGate2d",
            )
            @test length(batch) == 5
            runs = redirect_stdout(devnull) do
                RunnerMod.run_selected_isph_cases(
                    batch;
                    duration = 0.015,
                    visualize = false,
                    open_log_file = false,
                    live_viewer = false,
                    save_root = tmp_out,
                )
            end
            @test length(runs) == 5
            for item in runs
                res = item.result
                @test res isa SPHExampleGPU.SimulationResult
                @test res.final_state.complete
                @test res.configuration.effective.time_stepping === ISPHTimeStepping
                @test all(isfinite, res.final_state.particles.Density)
                @test all(p -> all(isfinite, p), res.final_state.particles.Position)
            end
        end
    end
end

end # module ISPHExamplesTests
