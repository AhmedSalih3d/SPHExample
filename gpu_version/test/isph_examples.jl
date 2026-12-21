module ISPHExamplesTests

using Test
using Statistics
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

    @testset "ISPH vs WCSPH physical accuracy (StillWedge hydrostatics & DamBreak2D)" begin
        dir = mktempdir(; cleanup = false)
        try
            sw_mod = RunnerMod.make_isph_case_module("VerifyStillWedge")
            Base.include(sw_mod, joinpath(ISPH_FOLDER, "StillWedgeMDBC.jl"))

            res_sw_wc = redirect_stdout(devnull) do
                Base.invokelatest(
                    sw_mod.run_still_wedge;
                    time_stepping = SymplecticTimeStepping(),
                    simulation_time = 0.5,
                    save_location = joinpath(dir, "sw_wc"),
                    visualize = false,
                    open_log_file = false,
                    generate_pdf_report = false,
                )
            end
            res_sw_is = redirect_stdout(devnull) do
                Base.invokelatest(
                    sw_mod.run_isph_still_wedge;
                    simulation_time = 0.5,
                    save_location = joinpath(dir, "sw_is"),
                    visualize = false,
                    open_log_file = false,
                )
            end

            p_wc = res_sw_wc.final_state.particles
            p_is = res_sw_is.final_state.particles
            fl_wc = findall(==(Fluid), p_wc.Type)
            fl_is = findall(==(Fluid), p_is.Type)

            @test res_sw_is.diagnostics.frozen_particles == 0
            ys_wc = [p_wc.Position[i][2] for i in fl_wc]
            ys_is = [p_is.Position[i][2] for i in fl_is]
            xs_is = [p_is.Position[i][1] for i in fl_is]
            vs_is = [hypot(p_is.Velocity[i][1], p_is.Velocity[i][2]) for i in fl_is]
            prs_is = [Float64(p_is.Pressure[i]) for i in fl_is]

            # No wall/floor leakage and accurate hydrostatic pressure & center of mass
            @test minimum(ys_is) > 0.012
            @test minimum(xs_is) > 0.010
            @test maximum(xs_is) < 2.190
            @test abs(mean(ys_is) - mean(ys_wc)) < 0.005
            @test mean(vs_is) < 0.04
            p_hydro_exact = 1000.0 * 9.81 * (0.48 - 0.01)
            @test isapprox(maximum(prs_is), p_hydro_exact; rtol = 0.06)

            # DamBreak2D surge & right-wall impact agreement vs WCSPH
            db_mod = RunnerMod.make_isph_case_module("VerifyDamBreak2D")
            Base.include(db_mod, joinpath(ISPH_FOLDER, "Dambreak2dMDBC.jl"))
            res_db_is = redirect_stdout(devnull) do
                Base.invokelatest(
                    db_mod.run_isph_dambreak_2d;
                    dx = 0.02,
                    duration = 0.8,
                    output_interval = 0.4,
                    save_location = joinpath(dir, "db_is"),
                    open_paraview = false,
                    open_log_file = false,
                )
            end
            db_poly = Base.invokelatest(db_mod.dam_break_2d_polygons)
            sampled_db = sample_particles(
                [ParticleRegion("Bound", db_poly.tank, Fixed), ParticleRegion("Fluid", db_poly.water, Fluid)],
                0.02,
            )
            consts_db = SimulationConstants{Float32}(2; dx = 0.02)
            kern_db = SPHKernelInstance{2, Float32}(WendlandC2(); dx = consts_db.dx)
            wl_db = maximum(last, sampled_db[2].positions)
            geom_db_wc = [
                SPHGeometry{2, Float32}(sampled_db[1].positions; Density = 1000.0f0, GroupMarker = 1, Type = Fixed),
                SPHGeometry{2, Float32}(
                    sampled_db[2].positions;
                    Density = hydrostatic_density(sampled_db[2].positions, consts_db; water_level = wl_db),
                    GroupMarker = 2,
                    Type = Fluid,
                ),
            ]
            meta_db_wc = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "DB_WC",
                SaveLocation = joinpath(dir, "db_wc"),
                SimulationTime = 0.8,
                OutputTimes = 0.4,
                VisualizeInParaview = false,
                OpenLogFile = false,
            )
            mkpath(meta_db_wc.SaveLocation)
            sp_db_wc = AllocateDataStructures(geom_db_wc, meta_db_wc)
            lg_db_wc = SimulationLogger(meta_db_wc.SaveLocation)
            res_db_wc = try
                redirect_stdout(devnull) do
                    RunSimulation(
                        SimGeometry = geom_db_wc,
                        SimMetaData = meta_db_wc,
                        SimConstants = consts_db,
                        SimKernel = kern_db,
                        SimLogger = lg_db_wc,
                        SimParticles = sp_db_wc,
                        SimViscosity = ArtificialViscosity(),
                        SimDensityDiffusion = LinearDensityDiffusion(),
                        SimTimeStepping = SymplecticTimeStepping(),
                    )
                end
            finally
                isopen(lg_db_wc.LoggerIo) && close(lg_db_wc.LoggerIo)
            end

            p_db = res_db_is.final_state.particles
            p_db_wc = res_db_wc.final_state.particles
            fl_db = findall(==(Fluid), p_db.Type)
            fl_db_wc = findall(==(Fluid), p_db_wc.Type)
            xs_db = [p_db.Position[i][1] for i in fl_db]
            ys_db = [p_db.Position[i][2] for i in fl_db]
            xs_db_wc = [p_db_wc.Position[i][1] for i in fl_db_wc]
            ys_db_wc = [p_db_wc.Position[i][2] for i in fl_db_wc]
            @test res_db_is.diagnostics.frozen_particles == 0
            @test minimum(ys_db) > 0.005
            @test maximum(xs_db) < 4.00
            @test abs(mean(xs_db) - mean(xs_db_wc)) < 0.08
            @test abs(mean(ys_db) - mean(ys_db_wc)) < 0.04
        finally
            try
                rm(dir; recursive = true, force = true)
            catch
            end
        end
    end
end

end # module ISPHExamplesTests
