module WCSPHExamplesTests

using Test
using Statistics
using SPHExampleGPU
using CUDA

const WCSPH_FOLDER = normpath(joinpath(@__DIR__, "..", "example", "WCSPH"))
const RUN_WCSPH_SCRIPT = joinpath(WCSPH_FOLDER, "RunWCSPH.jl")

module RunnerMod
    using SPHExampleGPU
end
Base.include(RunnerMod, RUN_WCSPH_SCRIPT) do expr
    expr isa Expr && expr.head === :if ? nothing : expr
end

@testset "Improved WCSPH (SalihBC) folder catalog & list-group selector (max 5 at a time)" begin
    @test isdir(WCSPH_FOLDER)
    @test RunnerMod.MAX_WCSPH_CASES_AT_ONCE == 5
    @test length(RunnerMod.WCSPH_CASE_CATALOG) == 37

    buf = IOBuffer()
    RunnerMod.print_wcsph_catalog(buf)
    catalog_txt = String(take!(buf))
    for grp in RunnerMod.WCSPH_CASE_GROUPS
        @test occursin(grp, catalog_txt)
    end

    # Selection validation: 1..5 allowed, 0 or >5 rejected
    sel3 = RunnerMod.resolve_wcsph_selection("1, MovingSquare2d, LidDrivenCavity2d.jl")
    @test [c.id for c in sel3] == ["Dambreak2dMDBC", "MovingSquare2d", "LidDrivenCavity2d"]

    sel5 = RunnerMod.resolve_wcsph_selection("1,2,3,4,5")
    @test length(sel5) == 5

    # Duplicate entries collapse before max-5 check
    sel_dup = RunnerMod.resolve_wcsph_selection("1, Dambreak2dMDBC, 2, 3, 4, 5")
    @test length(sel_dup) == 5

    @test_throws ArgumentError RunnerMod.resolve_wcsph_selection("")
    @test_throws ArgumentError RunnerMod.resolve_wcsph_selection("1,2,3,4,5,6")
    @test_throws ArgumentError RunnerMod.resolve_wcsph_selection("0")
    @test_throws ArgumentError RunnerMod.resolve_wcsph_selection("999")
    @test_throws ArgumentError RunnerMod.resolve_wcsph_selection("NonExistentCase")

    # Every script in WCSPH_CASE_CATALOG exists, parses cleanly, and defines its entry function
    for entry in RunnerMod.WCSPH_CASE_CATALOG
        path = joinpath(WCSPH_FOLDER, entry.script)
        @test isfile(path)
        mod = RunnerMod.make_wcsph_case_module("LoadCheck_$(entry.id)")
        Base.include(mod, path)
        @test Base.invokelatest(isdefined, mod, entry.entry_fn)
        @test Base.invokelatest(getfield, mod, entry.entry_fn) isa Function
    end
end

@testset "Case Builder Improved WCSPH (SalihBC) presets, script export & batch limit" begin
    CB = SPHExampleGPU.LiveViewerModule.CaseBuilder
    @test CB.MAX_BUILDER_WCSPH_BATCH == 5
    all_tpls = CB.builder_templates()
    wcsph_tpls = [t for t in all_tpls if get(t, "category", "") == "wcsph_salih"]
    @test length(wcsph_tpls) >= 18

    groups = Set(t["group"] for t in wcsph_tpls)
    @test "2D Free-Surface & Waves" in groups
    @test "2D Enclosed & Open-Boundary" in groups
    @test "3D Free-Surface & Hulls" in groups
    @test "SPHERIC Validation (SalihBC WCSPH)" in groups

    for t in wcsph_tpls
        spec = t["spec"]
        @test spec["timeStepping"] == "SymplecticTimeStepping"
        @test spec["shiftingMode"] == "NoShifting"
        periodic = get(spec, "periodicity", nothing)
        is_box = periodic isa AbstractDict && lowercase(string(get(periodic, "mode", "off"))) == "box"
        @test spec["boundaryMode"] == (is_box ? "NoMDBC" : "SalihBC")
        has_ref = haskey(spec, "refinement") && spec["refinement"] !== nothing
        if !has_ref
            @test haskey(spec, "conservativePressure")
            @test spec["conservativePressure"]["enabled"] == true
            if !is_box
                @test spec["conservativePressure"]["salihConsistentOperators"] == true
            end
        end
    end

    # Script export & object building for SalihBC + ConservativePressure (zero ghosts)
    db_tpl = only([t for t in wcsph_tpls if t["id"] == "wcsph_salih_dam_break_2d"])
    code = CB.generate_case_script(db_tpl["spec"])
    @test occursin("boundary_mode = SalihBC", code)
    @test occursin("ConservativePressure(", code)
    @test occursin("salih_consistent_operators = true", code)
    @test occursin("GPUCacheInteractionFields = true", code)
    @test !occursin("generate_mdbc_ghosts", code)

    built_db = CB._build_simulation_objects(db_tpl["spec"])
    @test typeof(built_db.sim_meta).parameters[5] === SalihBC
    @test built_db.sim_meta.GPUCacheInteractionFields == true
    @test built_db.sim_conservative_pressure isa ConservativePressure
    @test built_db.sim_conservative_pressure.salih_consistent_operators == true

    cav_tpl = only([t for t in wcsph_tpls if t["id"] == "wcsph_salih_lid_driven_cavity_2d"])
    built_cav = CB._build_simulation_objects(cav_tpl["spec"])
    @test typeof(built_cav.sim_meta).parameters[5] === SalihBC
    @test built_cav.sim_conservative_pressure.shifting_mode === :conservative_ale
    @test built_cav.sim_conservative_pressure.shifting_flow_coeff > 0.0
    @test built_cav.sim_conservative_pressure.pressure_projection > 0.0

    @test_throws ArgumentError CB.run_builder_batch!(nothing, Any[])
    six_specs = [wcsph_tpls[1]["spec"] for _ in 1:6]
    @test_throws ArgumentError CB.run_builder_batch!(nothing, six_specs)
end

if CUDA.functional()
    @testset "Improved WCSPH (SalihBC) 5-case batch GPU smoke run across all 4 groups" begin
        mktempdir() do tmp_out
            batch = RunnerMod.resolve_wcsph_selection(
                "Dambreak2dMDBC,LidDrivenCavity2d,Poiseuille2d,VResolutionDamBreak2d,FlexibleGate2d",
            )
            @test length(batch) == 5
            runs = redirect_stdout(devnull) do
                RunnerMod.run_selected_wcsph_cases(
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
                @test res.configuration.effective.boundary_mode === SalihBC
                @test res.configuration.effective.time_stepping === SymplecticTimeStepping
                @test all(isfinite, res.final_state.particles.Density)
                @test all(p -> all(isfinite, p), res.final_state.particles.Position)
            end
        end
    end

    @testset "Improved WCSPH (SalihBC) special-physics smoke run (MovingSquare, Sloshing, ImpingingJet, Periodicity, DualGPU)" begin
        mktempdir() do tmp_out
            batch = RunnerMod.resolve_wcsph_selection(
                "MovingSquare2d,SloshingTank,ImpingingJet2d,Periodicity2d,DualGPUDamBreak3D",
            )
            @test length(batch) == 5
            runs = redirect_stdout(devnull) do
                RunnerMod.run_selected_wcsph_cases(
                    batch;
                    duration = 0.005,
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
                @test all(isfinite, res.final_state.particles.Density)
                @test all(p -> all(isfinite, p), res.final_state.particles.Position)
            end
        end
    end

    @testset "Improved WCSPH (SalihBC + ConservativePressure) physical accuracy (StillWedge & DamBreak2D)" begin
        dir = mktempdir(; cleanup = false)
        try
            sw_mod = RunnerMod.make_wcsph_case_module("VerifyStillWedge")
            Base.include(sw_mod, joinpath(WCSPH_FOLDER, "StillWedgeMDBC.jl"))

            res_sw = redirect_stdout(devnull) do
                Base.invokelatest(
                    sw_mod.run_wcsph_still_wedge;
                    simulation_time = 0.5,
                    save_location = joinpath(dir, "sw_salih"),
                    visualize = false,
                    open_log_file = false,
                )
            end

            p_sw = res_sw.final_state.particles
            fl_sw = findall(==(Fluid), p_sw.Type)
            @test res_sw.diagnostics.frozen_particles == 0
            ys_sw = [p_sw.Position[i][2] for i in fl_sw]
            xs_sw = [p_sw.Position[i][1] for i in fl_sw]
            vs_sw = [hypot(p_sw.Velocity[i][1], p_sw.Velocity[i][2]) for i in fl_sw]
            c0_sw = Float32(42.48576250492629)
            prs_sw = [Float64(SPHExampleGPU.SimulationEquations.EquationOfStateGamma7(p_sw.Density[i], c0_sw, 1000.0f0)) for i in fl_sw]

            # Zero wall/floor leakage, quiescent hydrostatic field (no free-surface swimming), accurate hydrostatic pressure
            @test minimum(ys_sw) > 0.012
            @test maximum(ys_sw) < 0.485
            @test minimum(xs_sw) > 0.010
            @test maximum(xs_sw) < 2.190
            @test mean(vs_sw) < 0.005
            @test maximum(vs_sw) < 0.01
            p_hydro_exact = 1000.0 * 9.81 * (0.48 - 0.01)
            @test isapprox(maximum(prs_sw), p_hydro_exact; rtol = 0.06)

            # DamBreak2D surge & stability with SalihBC + ConservativePressure
            db_mod = RunnerMod.make_wcsph_case_module("VerifyDamBreak2D")
            Base.include(db_mod, joinpath(WCSPH_FOLDER, "Dambreak2dMDBC.jl"))
            res_db = redirect_stdout(devnull) do
                Base.invokelatest(
                    db_mod.run_wcsph_dambreak_2d;
                    dx = 0.02,
                    duration = 0.8,
                    output_interval = 0.4,
                    save_location = joinpath(dir, "db_salih"),
                    open_paraview = false,
                    open_log_file = false,
                )
            end

            p_db = res_db.final_state.particles
            fl_db = findall(==(Fluid), p_db.Type)
            xs_db = [p_db.Position[i][1] for i in fl_db]
            ys_db = [p_db.Position[i][2] for i in fl_db]
            @test res_db.diagnostics.frozen_particles == 0
            @test minimum(ys_db) > 0.005
            @test maximum(xs_db) < 4.00
            @test maximum(xs_db) > 3.20
            @test all(isfinite, p_db.Density)
        finally
            try
                rm(dir; recursive = true, force = true)
            catch
            end
        end
    end
end

end # module WCSPHExamplesTests
