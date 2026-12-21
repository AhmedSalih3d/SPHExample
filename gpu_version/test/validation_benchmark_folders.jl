module ValidationBenchmarkFoldersTests

using Test
using SPHExampleGPU
using CUDA

const VAL_WCSPH_DIR = normpath(joinpath(@__DIR__, "..", "validation cases", "WCSPH"))
const VAL_ISPH_DIR = normpath(joinpath(@__DIR__, "..", "validation cases", "ISPH"))
const BENCH_WCSPH_DIR = normpath(joinpath(@__DIR__, "..", "benchmark", "WCSPH"))
const BENCH_ISPH_DIR = normpath(joinpath(@__DIR__, "..", "benchmark", "ISPH"))

function _load_runner(name::Symbol, script::AbstractString)
    mod = Module(name)
    Core.eval(mod, :(using SPHExampleGPU))
    Base.include(mod, script) do expr
        expr isa Expr && expr.head === :if ? nothing : expr
    end
    return mod
end

const ValWCSPHRunner = _load_runner(:ValWCSPHRunner, joinpath(VAL_WCSPH_DIR, "RunWCSPH.jl"))
const ValISPHRunner = _load_runner(:ValISPHRunner, joinpath(VAL_ISPH_DIR, "RunISPH.jl"))
const BenchWCSPHRunner = _load_runner(:BenchWCSPHRunner, joinpath(BENCH_WCSPH_DIR, "RunWCSPH.jl"))
const BenchISPHRunner = _load_runner(:BenchISPHRunner, joinpath(BENCH_ISPH_DIR, "RunISPH.jl"))

@testset "Validation cases WCSPH & ISPH catalogs and script loading (11 cases each)" begin
    for (dir, runner, catalog, groups, resolve_fn, print_fn, mod_fn, max_const) in (
        (VAL_WCSPH_DIR, ValWCSPHRunner, ValWCSPHRunner.VAL_WCSPH_CASE_CATALOG, ValWCSPHRunner.VAL_WCSPH_CASE_GROUPS,
         ValWCSPHRunner.resolve_val_wcsph_selection, ValWCSPHRunner.print_val_wcsph_catalog,
         ValWCSPHRunner.make_val_wcsph_module, ValWCSPHRunner.MAX_VAL_WCSPH_CASES_AT_ONCE),
        (VAL_ISPH_DIR, ValISPHRunner, ValISPHRunner.VAL_ISPH_CASE_CATALOG, ValISPHRunner.VAL_ISPH_CASE_GROUPS,
         ValISPHRunner.resolve_val_isph_selection, ValISPHRunner.print_val_isph_catalog,
         ValISPHRunner.make_val_isph_module, ValISPHRunner.MAX_VAL_ISPH_CASES_AT_ONCE),
    )
        @test isdir(dir)
        @test max_const == 5
        @test length(catalog) == 11

        buf = IOBuffer()
        print_fn(buf)
        txt = String(take!(buf))
        for g in groups
            @test occursin(g, txt)
        end

        @test length(resolve_fn("1,3,6")) == 3
        @test length(resolve_fn("LidDrivenCavity,MovingSquare,WetBedDamBreak,SloshingImpact,FreeHeave2D")) == 5
        @test_throws ArgumentError resolve_fn("")
        @test_throws ArgumentError resolve_fn("1,2,3,4,5,6")
        @test_throws ArgumentError resolve_fn("NonExistentValidation")

        for entry in catalog
            path = joinpath(dir, entry.script)
            @test isfile(path)
            m = mod_fn("Check_$(entry.id)")
            Base.include(m, path)
            @test Base.invokelatest(isdefined, m, entry.entry_fn)
            @test Base.invokelatest(getfield, m, entry.entry_fn) isa Function
        end
    end
end

@testset "Benchmark WCSPH & ISPH catalogs and script loading (9 cases each)" begin
    for (dir, runner, catalog, groups, resolve_fn, print_fn, mod_fn, max_const) in (
        (BENCH_WCSPH_DIR, BenchWCSPHRunner, BenchWCSPHRunner.BENCH_WCSPH_CASE_CATALOG, BenchWCSPHRunner.BENCH_WCSPH_CASE_GROUPS,
         BenchWCSPHRunner.resolve_bench_wcsph_selection, BenchWCSPHRunner.print_bench_wcsph_catalog,
         BenchWCSPHRunner.make_bench_wcsph_module, BenchWCSPHRunner.MAX_BENCH_WCSPH_CASES_AT_ONCE),
        (BENCH_ISPH_DIR, BenchISPHRunner, BenchISPHRunner.BENCH_ISPH_CASE_CATALOG, BenchISPHRunner.BENCH_ISPH_CASE_GROUPS,
         BenchISPHRunner.resolve_bench_isph_selection, BenchISPHRunner.print_bench_isph_catalog,
         BenchISPHRunner.make_bench_isph_module, BenchISPHRunner.MAX_BENCH_ISPH_CASES_AT_ONCE),
    )
        @test isdir(dir)
        @test max_const == 5
        @test length(catalog) == 9

        buf = IOBuffer()
        print_fn(buf)
        txt = String(take!(buf))
        for g in groups
            @test occursin(g, txt)
        end

        @test length(resolve_fn("Dambreak2D,Sloshing,WaveGeneration")) == 3
        @test length(resolve_fn("1,2,3,4,5")) == 5
        @test_throws ArgumentError resolve_fn("")
        @test_throws ArgumentError resolve_fn("1,2,3,4,5,6")
        @test_throws ArgumentError resolve_fn("NonExistentBench")

        for entry in catalog
            path = joinpath(dir, entry.script)
            @test isfile(path)
            m = mod_fn("Check_$(entry.id)")
            Base.include(m, path)
            @test Base.invokelatest(isdefined, m, entry.entry_fn)
            @test Base.invokelatest(getfield, m, entry.entry_fn) isa Function
        end
    end
end

if CUDA.functional()
    @testset "Validation cases GPU smoke run (WCSPH SalihBC + ISPH)" begin
        mktempdir() do tmp_out
            wcsph_batch = ValWCSPHRunner.resolve_val_wcsph_selection("WetBedDamBreak,FreeHeave2D")
            wruns = redirect_stdout(devnull) do
                ValWCSPHRunner.run_selected_val_wcsph_cases(
                    wcsph_batch;
                    duration = 0.01,
                    visualize = false,
                    open_log_file = false,
                    live_viewer = false,
                    save_root = joinpath(tmp_out, "val_wcsph"),
                )
            end
            @test length(wruns) == 2
            for item in wruns
                @test isdir(item.result.save_location)
                @test any(endswith(".vtkhdf"), readdir(item.result.save_location))
            end

            isph_batch = ValISPHRunner.resolve_val_isph_selection("WetBedDamBreak,TaylorGreenVortex")
            iruns = redirect_stdout(devnull) do
                ValISPHRunner.run_selected_val_isph_cases(
                    isph_batch;
                    duration = 0.005,
                    visualize = false,
                    open_log_file = false,
                    live_viewer = false,
                    save_root = joinpath(tmp_out, "val_isph"),
                )
            end
            @test length(iruns) == 2
            for item in iruns
                @test isdir(item.result.save_location)
                @test any(endswith(".vtkhdf"), readdir(item.result.save_location))
            end
        end
    end

    @testset "Benchmark GPU smoke run (WCSPH SalihBC + ISPH + benchmark_gpu.jl modes)" begin
        mktempdir() do tmp_out
            wbench = BenchWCSPHRunner.resolve_bench_wcsph_selection("Dambreak2D")
            wruns = redirect_stdout(devnull) do
                BenchWCSPHRunner.run_selected_bench_wcsph_cases(
                    wbench;
                    duration = 0.02,
                    visualize = false,
                    live_viewer = false,
                    save_root = joinpath(tmp_out, "bench_wcsph"),
                )
            end
            @test length(wruns) == 1
            @test isfile(joinpath(wruns[1].result.save_location, "Dambreak2D.vtkhdf"))

            ibench = BenchISPHRunner.resolve_bench_isph_selection("Dambreak2D")
            iruns = redirect_stdout(devnull) do
                BenchISPHRunner.run_selected_bench_isph_cases(
                    ibench;
                    duration = 0.02,
                    visualize = false,
                    live_viewer = false,
                    save_root = joinpath(tmp_out, "bench_isph"),
                )
            end
            @test length(iruns) == 1
            @test isfile(joinpath(iruns[1].result.save_location, "Dambreak2D.vtkhdf"))
        end

        # Verify benchmark_gpu.jl converter for --salih-wcsph and --isph on StillWedgeMDBC
        bmod = Module(:BenchGpuModeCheck)
        Core.eval(bmod, :(eval(x) = Core.eval($bmod, x)))
        Core.eval(bmod, :(include(x) = Base.include($bmod, x)))
        Core.eval(bmod, :(using SPHExampleGPU))
        Base.include(bmod, normpath(joinpath(@__DIR__, "..", "benchmark", "benchmark_gpu.jl"))) do expr
            expr isa Expr && expr.head === :call && expr.args[1] === :main ? nothing : expr
        end
        sw = only(Base.invokelatest(bmod.select_cases, ["StillWedge2D_MDBC_dp0.02"]))
        r_wc = redirect_stdout(devnull) do
            Base.invokelatest(bmod.run_case, sw, Float32; warmup = true, solver_mode = :salih_wcsph)
        end
        @test r_wc.n > 0 && r_wc.iters >= 1
        r_is = redirect_stdout(devnull) do
            Base.invokelatest(bmod.run_case, sw, Float32; warmup = true, solver_mode = :isph)
        end
        @test r_is.n > 0 && r_is.iters >= 1
    end
end

end # module ValidationBenchmarkFoldersTests
