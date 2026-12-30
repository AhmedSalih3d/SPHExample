using Test
using Base64
using SPHExampleGPU
using CUDA

const CB = if isdefined(SPHExampleGPU.LiveViewerModule, :CaseBuilder)
    SPHExampleGPU.LiveViewerModule.CaseBuilder
else
    _harness = Module(:_CaseBuilderTestHarness)
    Core.include(_harness, normpath(joinpath(@__DIR__, "..", "src", "LiveViewerCaseBuilder.jl")))
    Base.invokelatest(getfield, _harness, :CaseBuilder)
end

function _http_call(method::String, target::String, body::String = ""; viewer = nothing, headers = Dict{String, String}())
    io = IOBuffer()
    handled = CB.handle_builder_request!(
        viewer, method, target, headers,
        Vector{UInt8}(codeunits(body)), io,
    )
    raw = String(take!(io))
    if !handled
        return (; handled, status = "", body = "")
    end
    sep = findfirst("\r\n\r\n", raw)
    sep === nothing && error("Malformed HTTP response: $raw")
    head = raw[1:(first(sep) - 1)]
    resp_body = raw[(last(sep) + 1):end]
    first_line = first(split(head, "\r\n"))
    return (; handled, status = String(first_line), body = resp_body)
end

@testset "LiveViewer Case Builder" begin
    @testset "Restore viewer setup" begin
        url = "/api/builder/setup"
        headers = Dict("x-builder-restore" => "1")
        viewer = LiveViewer(; auto_start = false)
        @test occursin("403", _http_call("GET", url; viewer).status)
        @test _http_call("GET", url; viewer, headers).body == "null"
        spec = first(CB.builder_templates())["spec"]
        viewer.builder_setup_json = CB._encode_json(spec)
        @test CB.parse_json(_http_call("GET", url; viewer, headers).body) == CB.parse_json(CB._encode_json(spec))
    end

    @testset "Geometry sampling cache hit and invalidation" begin
        spec = Dict{String, Any}(
            "simulationName" => "CacheTest",
            "dimensions" => 2,
            "floatType" => "Float32",
            "dx" => 0.1,
            "boundaryMode" => "NoMDBC",
            "constants" => Dict{String, Any}("rho0" => 1000.0, "c0" => 25.0, "g" => 9.81),
            "shapes" => Any[
                Dict{String, Any}("id" => "s1", "name" => "Wall", "type" => "Fixed", "groupMarker" => 1,
                    "kind" => "rectangle", "x" => 0.0, "y" => 0.0, "width" => 0.4, "height" => 0.2),
                Dict{String, Any}("id" => "s2", "name" => "Water", "type" => "Fluid", "groupMarker" => 2,
                    "kind" => "rectangle", "x" => 0.1, "y" => 0.1, "width" => 0.4, "height" => 0.3),
            ],
        )
        d1 = CB.discretize_builder_case(spec)

        # Physics/boundary/name change reuses sampled geometry while recomputing derived fields & ghosts
        spec_phys = deepcopy(spec)
        spec_phys["boundaryMode"] = "SimpleMDBC"
        spec_phys["constants"]["c0"] = 45.0
        spec_phys["shapes"][2]["name"] = "WaterRenamed"
        d2 = CB.discretize_builder_case(spec_phys)
        @test d2["totalParticles"] == d1["totalParticles"]
        @test d2["particles"]["x"] == d1["particles"]["x"]
        @test d2["particles"]["y"] == d1["particles"]["y"]
        @test d2["regionSummaries"][2]["name"] == "WaterRenamed"
        @test length(d2["ghosts"]["px"]) > 0 && isempty(d1["ghosts"]["px"])

        # Reordering overlapping regions changes particle ownership -> must invalidate cache
        spec_reordered = deepcopy(spec)
        spec_reordered["shapes"] = Any[spec_reordered["shapes"][2], spec_reordered["shapes"][1]]
        d3 = CB.discretize_builder_case(spec_reordered)
        @test d3["typeCounts"]["Fluid"] != d1["typeCounts"]["Fluid"]

        # Changing type alters default includeSurface (Fluid=false vs Fixed=true) -> must invalidate cache
        spec_type = deepcopy(spec)
        spec_type["shapes"][2]["type"] = "Fixed"
        d4 = CB.discretize_builder_case(spec_type)
        @test d4["totalParticles"] != d1["totalParticles"]

        # Replacing STL content at the same path must invalidate cache
        stl_a = """
solid unit_box
  facet normal 0 0 -1
    outer loop
      vertex 0 0 0
      vertex 0 0.2 0
      vertex 0.2 0.2 0
    endloop
  endfacet
  facet normal 0 0 -1
    outer loop
      vertex 0 0 0
      vertex 0.2 0.2 0
      vertex 0.2 0 0
    endloop
  endfacet
  facet normal 0 0 1
    outer loop
      vertex 0 0 0.2
      vertex 0.2 0.2 0.2
      vertex 0 0.2 0.2
    endloop
  endfacet
  facet normal 0 0 1
    outer loop
      vertex 0 0 0.2
      vertex 0.2 0 0.2
      vertex 0.2 0.2 0.2
    endloop
  endfacet
  facet normal 0 -1 0
    outer loop
      vertex 0 0 0
      vertex 0.2 0 0
      vertex 0.2 0 0.2
    endloop
  endfacet
  facet normal 0 -1 0
    outer loop
      vertex 0 0 0
      vertex 0.2 0 0.2
      vertex 0 0 0.2
    endloop
  endfacet
  facet normal 0 1 0
    outer loop
      vertex 0 0.2 0
      vertex 0.2 0.2 0.2
      vertex 0.2 0.2 0
    endloop
  endfacet
  facet normal 0 1 0
    outer loop
      vertex 0 0.2 0
      vertex 0 0.2 0.2
      vertex 0.2 0.2 0.2
    endloop
  endfacet
  facet normal -1 0 0
    outer loop
      vertex 0 0 0
      vertex 0 0 0.2
      vertex 0 0.2 0.2
    endloop
  endfacet
  facet normal -1 0 0
    outer loop
      vertex 0 0 0
      vertex 0 0.2 0.2
      vertex 0 0.2 0
    endloop
  endfacet
  facet normal 1 0 0
    outer loop
      vertex 0.2 0 0
      vertex 0.2 0.2 0.2
      vertex 0.2 0 0.2
    endloop
  endfacet
  facet normal 1 0 0
    outer loop
      vertex 0.2 0 0
      vertex 0.2 0.2 0
      vertex 0.2 0.2 0.2
    endloop
  endfacet
endsolid unit_box
"""
        stl_tmp = tempname() * ".stl"
        try
            write(stl_tmp, stl_a)
            stl_spec = Dict{String, Any}(
                "dimensions" => 3, "dx" => 0.1, "boundaryMode" => "NoMDBC",
                "shapes" => Any[Dict{String, Any}(
                    "id" => "st1", "name" => "Box", "type" => "Fixed", "kind" => "stl",
                    "path" => stl_tmp, "checkClosed" => true,
                )],
            )
            r1 = CB.discretize_builder_case(stl_spec)
            # Same byte length, different geometry (0.2 -> 0.4) at identical path
            write(stl_tmp, replace(stl_a, "0.2" => "0.4"))
            r2 = CB.discretize_builder_case(stl_spec)
            @test r2["totalParticles"] > r1["totalParticles"]
        finally
            isfile(stl_tmp) && rm(stl_tmp; force = true)
        end
    end
    @testset "Reynolds number viscosity option" begin
        base_spec = deepcopy(first(CB.builder_templates())["spec"])
        base_spec["viscosity"] = Dict{String, Any}(
            "type" => "Laminar",
            "nu0Mode" => "reynolds",
            "reynolds" => 250.0,
            "characteristicVelocity" => 2.0,
            "characteristicLength" => 0.5,
            "nu0" => 1e-6,
        )
        visc = CB._build_viscosity(SPHExampleGPU, base_spec)
        @test visc isa SPHExampleGPU.SPHViscosityModels.Laminar
        @test visc.ν₀ ≈ (2.0 * 0.5) / 250.0

        sps_spec = deepcopy(base_spec)
        sps_spec["viscosity"]["type"] = "LaminarSPS"
        visc_sps = CB._build_viscosity(SPHExampleGPU, sps_spec)
        @test visc_sps isa SPHExampleGPU.SPHViscosityModels.LaminarSPS
        @test visc_sps.ν₀ ≈ (2.0 * 0.5) / 250.0

        code = CB.generate_case_script(base_spec)
        @test occursin("Laminar(ν₀ = (2.0 * 0.5) / 250.0)", code)

        bad_spec = deepcopy(base_spec)
        bad_spec["viscosity"]["reynolds"] = 0.0
        @test_throws ArgumentError CB._build_viscosity(SPHExampleGPU, bad_spec)

        plan = CB._sweep_plan(base_spec, Dict("parameter" => "reynolds", "values" => [100.0, 200.0]))
        @test plan.count == 2
        @test_throws ArgumentError CB._sweep_plan(base_spec, Dict("parameter" => "nu0", "values" => [1e-4, 1e-3]))

        direct_spec = deepcopy(base_spec)
        direct_spec["viscosity"]["nu0Mode"] = "nu0"
        @test_throws ArgumentError CB._sweep_plan(direct_spec, Dict("parameter" => "reynolds", "values" => [100.0, 200.0]))
    end
    @testset "Zero-dependency JSON parser (parse_json)" begin
        @test CB.parse_json("null") === nothing
        @test CB.parse_json("true") === true
        @test CB.parse_json("false") === false
        @test CB.parse_json("0") === Int64(0)
        @test CB.parse_json("-42") === Int64(-42)
        @test CB.parse_json("3.14159") ≈ 3.14159
        @test CB.parse_json("-1.25e-4") ≈ -1.25e-4
        @test CB.parse_json("2E+3") ≈ 2000.0
        @test CB.parse_json("\"hello\\n\\t\\\"\\\\\\/\\b\\f\\r\"") == "hello\n\t\"\\/\b\f\r"
        @test CB.parse_json("\"caf\\u00e9\"") == "café"
        @test CB.parse_json("\"\\uD83D\\uDE00\"") == "😀"
        @test CB.parse_json("[]") == Any[]
        @test CB.parse_json("{}") == Dict{String, Any}()

        obj = CB.parse_json("""
            {
              "name": "DamBreak",
              "dims": 2,
              "dx": 0.02,
              "active": true,
              "meta": null,
              "pts": [[0, 1.5], [-2.5, 3e-1]]
            }
        """)
        @test obj isa Dict{String, Any}
        @test obj["name"] == "DamBreak"
        @test obj["dims"] === Int64(2)
        @test obj["dx"] ≈ 0.02
        @test obj["active"] === true
        @test obj["meta"] === nothing
        @test length(obj["pts"]) == 2
        @test obj["pts"][1] == Any[Int64(0), 1.5]
        @test obj["pts"][2][1] ≈ -2.5
        @test obj["pts"][2][2] ≈ 0.3

        @test_throws ArgumentError CB.parse_json("")
        @test_throws ArgumentError CB.parse_json("{bad: 1}")
        @test_throws ArgumentError CB.parse_json("[1, 2,]")
        @test_throws ArgumentError CB.parse_json("01")
        @test_throws ArgumentError CB.parse_json("\"ok\" 123")
        @test_throws ArgumentError CB.parse_json("tru")
    end

    @testset "Shape Builder (2D & 3D)" begin
        r2 = CB.build_shape_from_spec(Dict("kind" => "rectangle", "x" => 0.0, "y" => 0.0, "width" => 1.0, "height" => 0.5), 2)
        @test r2 isa SPHExampleGPU.PolygonDrawing.PolyArea

        c2 = CB.build_shape_from_spec(Dict("kind" => "circle", "cx" => 0.5, "cy" => 0.5, "radius" => 0.2, "n" => 32), 2)
        @test c2 isa SPHExampleGPU.PolygonDrawing.PolyArea

        rp2 = CB.build_shape_from_spec(Dict("kind" => "regular_polygon", "cx" => 0.0, "cy" => 0.0, "radius" => 0.3, "sides" => 6), 2)
        @test rp2 isa SPHExampleGPU.PolygonDrawing.PolyArea

        pg2 = CB.build_shape_from_spec(Dict("kind" => "polygon", "vertices" => Any[[0, 0], [1, 0], [0.5, 1]]), 2)
        @test pg2 isa SPHExampleGPU.PolygonDrawing.PolyArea

        pl_open = CB.build_shape_from_spec(Dict(
            "kind" => "polyline", "points" => Any[[0, 1], [0, 0], [1, 0], [1, 1]],
            "thickness" => 0.06, "side" => "right", "closed" => false,
        ), 2)
        @test pl_open isa SPHExampleGPU.PolygonDrawing.PolyArea

        pl_both = CB.build_shape_from_spec(Dict(
            "kind" => "polyline", "points" => Any[[0, 0], [1, 0]],
            "thickness" => 0.04, "side" => "both", "closed" => false,
        ), 2)
        @test pl_both isa SPHExampleGPU.PolygonDrawing.PolyArea

        pl_closed = CB.build_shape_from_spec(Dict(
            "kind" => "polyline", "points" => Any[[0, 0], [1, 0], [1, 1], [0, 1]],
            "thickness" => 0.06, "side" => "outward", "closed" => true,
        ), 2)
        @test pl_closed isa SPHExampleGPU.PolygonDrawing.PolyArea

        r3 = CB.build_shape_from_spec(Dict(
            "kind" => "rectangle", "x" => 0.0, "y" => 0.0, "width" => 1.0, "height" => 0.5,
            "zMin" => -0.1, "zMax" => 0.4,
        ), 3)
        @test r3 isa SPHExampleGPU.PolygonDrawing.ExtrudedPolygon
        @test r3.bottom ≈ -0.1 && r3.top ≈ 0.4

        @test_throws ArgumentError CB.build_shape_from_spec(Dict(
            "kind" => "rectangle", "x" => 0.0, "y" => 0.0, "width" => 1.0, "height" => 0.5,
            "zMin" => 0.4, "zMax" => 0.4,
        ), 3)
        @test_throws ArgumentError CB.build_shape_from_spec(Dict(
            "kind" => "polygon", "vertices" => Any[[0, 0], [1, 1], [1, 0], [0, 1]],
        ), 2)
        @test_throws ArgumentError CB.build_shape_from_spec(Dict("kind" => "unknown_shape"), 2)

        # Polygon with cut-out hole: fewer discretized particles than solid polygon & valid Julia script export
        solid_poly = Dict(
            "id" => "p_solid", "name" => "Solid", "type" => "Fluid", "groupMarker" => 1,
            "kind" => "polygon",
            "vertices" => Any[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        )
        hole_poly = Dict(
            "id" => "p_hole", "name" => "WithHole", "type" => "Fluid", "groupMarker" => 1,
            "kind" => "polygon",
            "vertices" => Any[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            "holes" => Any[Any[[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]],
        )
        sh_hole = CB.build_shape_from_spec(hole_poly, 2)
        @test sh_hole isa SPHExampleGPU.PolygonDrawing.PolyArea
        d_solid = CB.discretize_builder_case(Dict("dimensions" => 2, "dx" => 0.05, "shapes" => Any[solid_poly]))
        d_hole  = CB.discretize_builder_case(Dict("dimensions" => 2, "dx" => 0.05, "shapes" => Any[hole_poly]))
        @test d_hole["totalParticles"] < d_solid["totalParticles"]
        script_hole = CB.generate_case_script(Dict("dimensions" => 2, "dx" => 0.05, "shapes" => Any[hole_poly]))
        @test occursin("holes = [", script_hole)
    end

    @testset "Starter Templates Discretization & mDBC Ghosts" begin
        templates = CB.builder_templates()
        ids = [t["id"] for t in templates]
        for expected in ("dam_break_2d", "still_wedge_2d", "wave_tank_2d",
                         "floating_cylinder_2d", "lid_driven_cavity_2d", "dam_break_3d",
                         "stl_hull_3d", "blank_2d")
            @test expected in ids
        end

        by_id = Dict(t["id"] => t["spec"] for t in templates)

        for id in ("dam_break_2d", "still_wedge_2d", "wave_tank_2d",
                   "floating_cylinder_2d", "lid_driven_cavity_2d", "dam_break_3d",
                   "stl_hull_3d")
            spec = by_id[id]
            res = CB.discretize_builder_case(spec)
            @test res["totalParticles"] > 0
            @test res["typeCounts"]["Fluid"] > 0
            @test res["typeCounts"]["Fixed"] > 0
            @test res["estimatedVramBytes"] > 0
            @test res["recommendedC0"] > 0

            pts = res["particles"]
            n_prev = length(pts["x"])
            @test n_prev == res["previewCount"]
            @test n_prev > 0
            @test all(isfinite, pts["x"])
            @test all(isfinite, pts["y"])
            @test all(isfinite, pts["z"])
            @test all(isfinite, pts["rho"])
            @test all(isfinite, pts["pressure"])

            if spec["boundaryMode"] != "NoMDBC"
                ghosts = res["ghosts"]
                ng = length(ghosts["px"])
                @test ng > 0
                @test all(isfinite, ghosts["gx"])
                @test all(isfinite, ghosts["gy"])
                @test all(isfinite, ghosts["gz"])
                dx = Float64(spec["dx"])
                for k in 1:ng
                    d = sqrt((ghosts["gx"][k] - ghosts["px"][k])^2 +
                             (ghosts["gy"][k] - ghosts["py"][k])^2 +
                             (ghosts["gz"][k] - ghosts["pz"][k])^2)
                    @test d >= 0.25 * dx
                end
            end
        end

        # Specific template properties
        db2 = CB.discretize_builder_case(by_id["dam_break_2d"])
        pts = db2["particles"]
        fluid_idxs = findall(==(1), pts["type"])
        @test maximum(pts["pressure"][fluid_idxs]) > minimum(pts["pressure"][fluid_idxs])

        fc2 = CB.discretize_builder_case(by_id["floating_cylinder_2d"])
        @test fc2["typeCounts"]["Floating"] > 0

        wt2 = CB.discretize_builder_case(by_id["wave_tank_2d"])
        @test wt2["typeCounts"]["Moving"] > 0

        ldc = CB.discretize_builder_case(by_id["lid_driven_cavity_2d"])
        @test ldc["typeCounts"]["Moving"] > 0

        db3 = CB.discretize_builder_case(by_id["dam_break_3d"])
        @test db3["dimensions"] == 3
        @test db3["bounds"]["max"][3] > db3["bounds"]["min"][3] + 0.3

        blank = CB.discretize_builder_case(by_id["blank_2d"])
        @test blank["totalParticles"] == 0
        @test isempty(blank["particles"]["x"])
    end

    @testset "Validation of Invalid Inputs" begin
        by_id = Dict(t["id"] => t["spec"] for t in CB.builder_templates())

        bad_dx = deepcopy(by_id["dam_break_2d"])
        bad_dx["dx"] = -0.01
        @test_throws ArgumentError CB.discretize_builder_case(bad_dx)

        zero_dx = deepcopy(by_id["dam_break_2d"])
        zero_dx["dx"] = 0.0
        @test_throws ArgumentError CB.discretize_builder_case(zero_dx)

        huge_lattice = deepcopy(by_id["dam_break_2d"])
        huge_lattice["dx"] = 1e-5
        huge_res = CB.discretize_builder_case(huge_lattice)
        @test huge_res["previewSkipped"] == true
        @test huge_res["dx"] ≈ 1e-5
        @test huge_res["latticeEstimate"] > CB.MAX_PREVIEW_LATTICE_NODES
        @test isempty(huge_res["particles"]["x"])
        @test !isempty(huge_res["warnings"])
        @test huge_res["h"] > 0
        @test huge_res["recommendedC0"] > 0
        huge_script = CB.generate_case_script(huge_lattice)
        @test occursin("1.0e-5", huge_script) || occursin("1e-5", huge_script)

        self_intersect = deepcopy(by_id["blank_2d"])
        self_intersect["shapes"] = Any[Dict(
            "id" => "bad", "name" => "Bowtie", "type" => "Fluid", "groupMarker" => 1,
            "kind" => "polygon", "vertices" => Any[[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]],
        )]
        @test_throws ArgumentError CB.discretize_builder_case(self_intersect)
    end

    @testset "Validation-Case Script Generator (generate_case_script)" begin
        templates = CB.builder_templates()
        for tpl in templates
            script = CB.generate_case_script(tpl["spec"])
            @test occursin("using SPHExampleGPU", script)
            @test occursin("SimulationConstants{FloatType}", script)
            @test occursin("SPHKernelInstance{Dimensions, FloatType}", script)
            @test occursin("SimulationMetaData{", script)
            @test occursin("RunSimulation(", script)
            @test occursin("SimLiveViewer = SimLiveViewer", script)
            parsed = Meta.parseall(script)
            @test parsed.head == :toplevel
            @test !any(ex -> ex isa Expr && (ex.head == :error || ex.head == :incomplete), parsed.args)
        end

        # Verify extra model combinations parse cleanly too
        custom = deepcopy(templates[1]["spec"])
        custom["kernel"] = Dict("type" => "CubicSpline", "hMode" => "dx", "hFactor" => 1.2, "h" => nothing)
        custom["viscosity"] = Dict("type" => "LaminarSPS", "nu0" => 1e-6, "smagorinsky" => 0.12, "blin" => 0.0066)
        custom["densityDiffusion"] = Dict("type" => "AntuonoDensityDiffusion")
        custom["boundaryMode"] = "DBCPlus"
        custom["shiftingMode"] = "PlanarShifting"
        custom["timeStepping"] = "DualSPHysicsSymplectic"
        s_custom = CB.generate_case_script(custom)
        @test occursin("CubicSpline{FloatType}()", s_custom)
        @test occursin("LaminarSPS(", s_custom)
        @test occursin("AntuonoDensityDiffusion()", s_custom)
        @test occursin("DBCPlus", s_custom)
        @test occursin("PlanarShifting", s_custom)
        @test occursin("DualSPHysicsSymplectic()", s_custom)
        parsed = Meta.parseall(s_custom)
        @test parsed.head == :toplevel
        @test !any(ex -> ex isa Expr && (ex.head == :error || ex.head == :incomplete), parsed.args)

        # Verify Kernel/KernelGradient output enables StoreKernelOutput, and diagnostics options emit cleanly
        res_spec = deepcopy(templates[1]["spec"])
        res_spec["gpu"]["outputVariables"] = Any["Velocity", "Pressure", "Kernel", "KernelGradient"]
        res_spec["gpu"]["boundaryForces"] = true
        res_spec["gpu"]["timestepDiagnosticsEvery"] = 5
        s_res = CB.generate_case_script(res_spec)
        @test occursin("StoreKernelOutput,", s_res)
        @test occursin("\"Kernel\"", s_res)
        @test occursin("\"KernelGradient\"", s_res)
        @test occursin("GPUBoundaryForces = true,", s_res)
        @test occursin("GPUTimestepDiagnosticsEvery = 5,", s_res)
        parsed_res = Meta.parseall(s_res)
        @test parsed_res.head == :toplevel
        @test !any(ex -> ex isa Expr && (ex.head == :error || ex.head == :incomplete), parsed_res.args)
    end

    @testset "ISPHTimeStepping Controls, Validation & Script Export" begin
        by_id = Dict(t["id"] => t["spec"] for t in CB.builder_templates())

        # Default ISPH parameters when `isph` sub-object is omitted
        spec_def = deepcopy(by_id["dam_break_2d"])
        spec_def["timeStepping"] = "ISPHTimeStepping"
        built_def = CB._build_simulation_objects(spec_def)
        @test built_def.sim_ts isa SPHExampleGPU.ISPHTimeStepping
        @test built_def.sim_meta.TimeSteppingMode === built_def.sim_ts
        @test built_def.sim_ts.rtol ≈ 1e-3
        @test built_def.sim_ts.maxiter == 150
        @test built_def.sim_ts.free_surface === false
        @test built_def.sim_ts.density_invariant === false
        @test built_def.sim_ts.boundary_pressure_bc === :neumann
        @test built_def.sim_ts.pressure_gradient === :symmetric
        @test built_def.sim_ts.preconditioner === :auto
        @test built_def.sim_ts.pressure_incremental === true
        @test built_def.sim_ts.incremental_pressure_weight == 0.5
        @test built_def.sim_ts.trapezoidal_predictor === true
        @test built_def.sim_ts.pressure_warm_start === :extrapolate
        @test built_def.sim_ts.mixed_precision === false
        @test built_def.sim_ts.pcg_check_every == 8
        @test built_def.sim_ts.kernel_gradient_renormalization === false
        @test built_def.sim_ts.renormalization_min_eigenvalue ≈ 0.25
        sp_def = SPHExampleGPU.AllocateDataStructures(built_def.sim_geometries, built_def.sim_meta)
        @test hasproperty(sp_def, :Pressure)

        # Custom snake_case ISPH parameters (as emitted by builder.js)
        spec_isph = deepcopy(by_id["dam_break_2d"])
        spec_isph["timeStepping"] = "ISPHTimeStepping"
        spec_isph["isph"] = Dict{String, Any}(
            "rtol" => 1e-4,
            "maxiter" => 200,
            "free_surface" => true,
            "free_surface_threshold" => 0.8,
            "density_invariant" => true,
            "density_relaxation" => 0.02,
            "boundary_pressure_bc" => "adami",
            "pressure_gradient" => "difference",
            "preconditioner" => "multigrid",
            "mixed_precision" => true,
            "pcg_check_every" => 4,
            "kernel_gradient_renormalization" => true,
            "renormalization_min_eigenvalue" => 0.2,
            "shifting_strength" => 0.25,
            "max_shift_fraction" => 0.03,
        )
        built_isph = CB._build_simulation_objects(spec_isph)
        ts = built_isph.sim_ts
        @test ts isa SPHExampleGPU.ISPHTimeStepping
        @test ts.rtol ≈ 1e-4
        @test ts.maxiter == 200
        @test ts.free_surface === true
        @test ts.free_surface_threshold ≈ 0.8
        @test ts.density_invariant === true
        @test ts.density_relaxation ≈ 0.02
        @test ts.boundary_pressure_bc === :adami
        @test ts.pressure_gradient === :difference
        @test ts.preconditioner === :multigrid
        @test ts.mixed_precision === true
        @test ts.pcg_check_every == 4
        @test ts.kernel_gradient_renormalization === true
        @test ts.renormalization_min_eigenvalue ≈ 0.2
        @test ts.shifting_strength ≈ 0.25
        @test ts.max_shift_fraction ≈ 0.03

        dual_spec = deepcopy(by_id["dam_break_2d"])
        dual_spec["timeStepping"] = "ISPHTimeStepping"
        dual_spec["gpu"]["dualGPU"] = true
        dual_ts = CB._build_time_stepping(SPHExampleGPU, dual_spec)
        @test dual_ts.preconditioner === :multigrid
        @test !dual_ts.pressure_incremental
        @test dual_ts.incremental_pressure_weight == 1.0
        @test !dual_ts.trapezoidal_predictor

        refined_spec = deepcopy(by_id["refined_dam_break_2d"])
        refined_spec["timeStepping"] = "ISPHTimeStepping"
        refined_ts = CB._build_time_stepping(SPHExampleGPU, refined_spec)
        @test refined_ts.preconditioner === :multigrid
        @test !refined_ts.pressure_incremental
        @test refined_ts.incremental_pressure_weight == 1.0
        @test !refined_ts.trapezoidal_predictor

        # CamelCase aliases & dict-form timeStepping also accepted
        spec_camel = deepcopy(by_id["dam_break_2d"])
        spec_camel["timeStepping"] = Dict{String, Any}(
            "type" => "ISPHTimeStepping",
            "rtol" => 5e-4,
            "freeSurface" => true,
            "densityInvariant" => true,
            "boundaryPressureBC" => ":adami",
            "kernelGradientRenormalization" => true,
            "renormalizationMinEigenvalue" => 0.3,
        )
        ts_camel = CB._build_time_stepping(SPHExampleGPU, spec_camel)
        @test ts_camel.rtol ≈ 5e-4
        @test ts_camel.free_surface === true
        @test ts_camel.density_invariant === true
        @test ts_camel.boundary_pressure_bc === :adami
        @test ts_camel.kernel_gradient_renormalization === true
        @test ts_camel.renormalization_min_eigenvalue ≈ 0.3

        # Discretize accounts for ISPH VRAM and validates parameters
        disc_wcsph = CB.discretize_builder_case(by_id["dam_break_2d"])
        disc_isph = CB.discretize_builder_case(spec_isph)
        @test disc_isph["estimatedVramBytes"] > disc_wcsph["estimatedVramBytes"]

        # Generated Julia script emits the shared ISPH case preset with configured knobs
        s_isph = CB.generate_case_script(spec_isph)
        @test occursin("SimTimeStepping = isph_case_time_stepping(", s_isph)
        @test occursin("backend = :single_gpu", s_isph)
        @test occursin("rtol = 0.0001", s_isph)
        @test occursin("maxiter = 200", s_isph)
        @test occursin("free_surface = true", s_isph)
        @test occursin("free_surface_threshold = 0.8", s_isph)
        @test occursin("density_invariant = true", s_isph)
        @test occursin("density_relaxation = 0.02", s_isph)
        @test occursin("boundary_pressure_bc = :adami", s_isph)
        @test occursin("pressure_gradient = :difference", s_isph)
        @test occursin("preconditioner = :multigrid", s_isph)
        @test occursin("mixed_precision = true", s_isph)
        @test occursin("pcg_check_every = 4", s_isph)
        @test occursin("kernel_gradient_renormalization = true", s_isph)
        @test occursin("renormalization_min_eigenvalue = 0.2", s_isph)
        @test occursin("shifting_strength = 0.25", s_isph)
        @test occursin("max_shift_fraction = 0.03", s_isph)
        @test occursin("SimMetaData.TimeSteppingMode = SimTimeStepping", s_isph)
        parsed_isph = Meta.parseall(s_isph)
        @test parsed_isph.head == :toplevel
        @test !any(ex -> ex isa Expr && (ex.head == :error || ex.head == :incomplete), parsed_isph.args)

        # HTTP export_script and discretize routes handle ISPH specs and reject invalid params
        r_exp = _http_call("POST", "/api/builder/export_script", CB._encode_json(spec_isph))
        @test r_exp.handled && occursin("200 OK", r_exp.status)
        @test occursin("boundary_pressure_bc = :adami", CB.parse_json(r_exp.body)["script"])

        for (field, bad_val) in (
            ("rtol", 0.0),
            ("rtol", -1e-3),
            ("maxiter", 0),
            ("boundary_pressure_bc", "invalid_bc"),
            ("pressure_gradient", "invalid_grad"),
            ("preconditioner", "invalid_prec"),
            ("pcg_check_every", 0),
            ("free_surface_threshold", 0.0),
            ("density_relaxation", -0.1),
            ("renormalization_min_eigenvalue", 0.0),
            ("renormalization_min_eigenvalue", -0.1),
            ("shifting_strength", -0.5),
            ("max_shift_fraction", -0.01),
        )
            bad = deepcopy(spec_isph)
            bad["isph"][field] = bad_val
            @test_throws ArgumentError CB._build_time_stepping(SPHExampleGPU, bad)
            @test_throws ArgumentError CB.discretize_builder_case(bad)
            r_bad = _http_call("POST", "/api/builder/export_script", CB._encode_json(bad))
            @test r_bad.handled && occursin("400 Bad Request", r_bad.status)
        end

        # Verify web UI assets expose ISPHTimeStepping dropdown option and knobs
        html_src = read(normpath(joinpath(@__DIR__, "..", "web", "builder.html")), String)
        js_src   = read(normpath(joinpath(@__DIR__, "..", "web", "builder.js")), String)
        @test occursin("value=\"ISPHTimeStepping\"", html_src)
        @test occursin("<option value=\"auto\" selected>Automatic (recommended)</option>", html_src)
        @test occursin("preconditioner: \"auto\"", js_src)
        for id in ("isphFields", "selIsphBoundaryBC", "selIsphPressureGrad",
                   "selIsphPreconditioner", "inpIsphCheckEvery",
                   "inpIsphRtol", "inpIsphMaxiter", "chkIsphFreeSurface",
                   "inpIsphFsThreshold", "chkIsphDensityInvariant",
                   "inpIsphDensityRelax", "chkIsphKernelGradRenorm",
                   "inpIsphRenormMinEig", "inpIsphShiftStrength", "inpIsphMaxShift")
            @test occursin("id=\"$(id)\"", html_src)
            @test occursin("\"$(id)\"", js_src)
        end
    end

    @testset "Per-shape mDBC normalMode (both / inward / outward / left / right)" begin
        dx = 0.02
        base_spec = Dict{String, Any}(
            "name" => "BaffleNormals",
            "dimensions" => 2,
            "dx" => dx,
            "floatType" => "Float32",
            "boundaryMode" => "UpdatedMDBC",
            "shapes" => Any[
                Dict{String, Any}(
                    "id" => "baffle", "name" => "Baffle", "type" => "Fixed", "groupMarker" => 1,
                    "kind" => "polyline",
                    "points" => Any[Any[0.50, 0.0], Any[0.50, 0.40]],
                    "thickness" => dx, "side" => "right", "closed" => false,
                    "includeSurface" => true, "normalMode" => "both",
                ),
                Dict{String, Any}(
                    "id" => "water", "name" => "Water", "type" => "Fluid", "groupMarker" => 2,
                    "kind" => "rectangle", "x" => 0.10, "y" => 0.0, "width" => 0.30, "height" => 0.30,
                    "includeSurface" => false,
                ),
            ],
        )

        # normalMode = "both" produces normals pointing both -x and +x across the baffle
        res_both = CB.discretize_builder_case(base_spec)
        gb = res_both["ghosts"]
        mid_b = [k for k in eachindex(gb["px"]) if 0.06 <= gb["py"][k] <= 0.34]
        @test !isempty(mid_b)
        nx_b = [gb["gx"][k] - gb["px"][k] for k in mid_b]
        @test any(<(-0.5dx), nx_b) && any(>(0.5dx), nx_b)

        # normalMode = "right" makes all baffle layers point +x; "left" makes all point -x
        spec_right = deepcopy(base_spec)
        spec_right["shapes"][1]["normalMode"] = "right"
        gr = CB.discretize_builder_case(spec_right)["ghosts"]
        mid_r = [k for k in eachindex(gr["px"]) if 0.06 <= gr["py"][k] <= 0.34]
        @test all(k -> gr["gx"][k] - gr["px"][k] > 0.5dx, mid_r)

        spec_left = deepcopy(base_spec)
        spec_left["shapes"][1]["normalMode"] = "left"
        gl = CB.discretize_builder_case(spec_left)["ghosts"]
        mid_l = [k for k in eachindex(gl["px"]) if 0.06 <= gl["py"][k] <= 0.34]
        @test all(k -> gl["gx"][k] - gl["px"][k] < -0.5dx, mid_l)

        # Simulation object builder and exported script both honor normalMode
        built = CB._build_simulation_objects(base_spec)
        baffle_geom = first(g for g in built.sim_geometries if g.Type == SPHExampleGPU.Fixed)
        b_mid = [i for (i, p) in enumerate(baffle_geom.Particles.Position) if 0.06 <= p[2] <= 0.34]
        @test any(i -> baffle_geom.Particles.GhostNormals[i][1] < -0.5f0 * Float32(dx), b_mid)
        @test any(i -> baffle_geom.Particles.GhostNormals[i][1] >  0.5f0 * Float32(dx), b_mid)

        script_both = CB.generate_case_script(base_spec)
        @test occursin("normal_mode = :both", script_both)
        @test occursin("generate_mdbc_ghosts(", script_both)
        @test !occursin("_builder_ghost_nodes", script_both)
        parsed = Meta.parseall(script_both)
        @test parsed.head == :toplevel
        @test !any(ex -> ex isa Expr && (ex.head == :error || ex.head == :incomplete), parsed.args)

        # Invalid normalMode fails explicitly
        spec_bad = deepcopy(base_spec)
        spec_bad["shapes"][1]["normalMode"] = "diagonal_invalid"
        @test_throws ArgumentError CB.discretize_builder_case(spec_bad)
    end

    @testset "Floating DOF Constraints & Prescribed Moving Bodies" begin
        by_id = Dict(t["id"] => t["spec"] for t in CB.builder_templates())

        # 2D Floating with DOF locks, prescribed velocity, initial velocity, center, inertia, interactionMass
        fspec = deepcopy(by_id["floating_cylinder_2d"])
        fshape = first(s for s in fspec["shapes"] if s["type"] == "Floating")
        fshape["floating"] = Dict{String, Any}(
            "relativeWeight" => 0.65,
            "pauseTime" => 0.25,
            "interactionMass" => 0.12,
            "initialVelocity" => Any[0.0, -0.4],
            "center" => Any[0.6, 0.35],
            "inertia" => 0.05,
            "constraintMode" => "components",
            "translationLocks" => Any[true, false],
            "rotationLocks" => Any[false],
            "prescribedVelocity" => Any[nothing, nothing],
            "prescribedOmega" => Any[0.8],
        )
        fbuilt = CB._build_simulation_objects(fspec)
        fgeom = first(g for g in fbuilt.sim_geometries if g.Type == SPHExampleGPU.Floating)
        @test fgeom.Floating.RelativeWeight ≈ Float32(0.65)
        @test fgeom.Floating.InteractionMass ≈ 0.12
        @test fgeom.Floating.InitialVelocity == (0.0, -0.4)
        @test fgeom.Floating.Center == (0.6, 0.35)
        @test fgeom.Floating.Inertia ≈ 0.05
        @test fgeom.Floating.Constraints !== nothing
        @test Tuple(fgeom.Floating.Constraints.translation_free) == (false, true)
        @test Tuple(fgeom.Floating.Constraints.rotation_free) == (false,)
        @test fgeom.Floating.Constraints.omega[1] ≈ Float32(0.8)
        fscript = CB.generate_case_script(fspec)
        @test occursin("FloatingConstraints{Dimensions, FloatType}", fscript)
        @test occursin("TranslationLocks = (true, false)", fscript)
        @test occursin("PrescribedOmega = (0.8,)", fscript)
        @test occursin("InitialVelocity = (0.0, -0.4)", fscript)
        @test occursin("Inertia = FloatType(0.05)", fscript)
        @test occursin("InteractionMass = FloatType(0.12)", fscript)
        @test Meta.parseall(fscript).head == :toplevel

        # 2D Floating with Hinge constraint
        hspec = deepcopy(by_id["floating_cylinder_2d"])
        hshape = first(s for s in hspec["shapes"] if s["type"] == "Floating")
        hshape["floating"] = Dict{String, Any}(
            "relativeWeight" => 0.7,
            "pauseTime" => 0.0,
            "constraintMode" => "hinge",
            "hingePoint" => Any[0.6, 0.5],
            "hingeVelocity" => 1.2,
        )
        hbuilt = CB._build_simulation_objects(hspec)
        hgeom = first(g for g in hbuilt.sim_geometries if g.Type == SPHExampleGPU.Floating)
        @test hgeom.Floating.Constraints.hinge === true
        @test Tuple(hgeom.Floating.Constraints.point) == (0.6, 0.5)
        @test hgeom.Floating.Constraints.hinge_prescribed === true
        @test hgeom.Floating.Constraints.hinge_velocity ≈ Float32(1.2)
        hscript = CB.generate_case_script(hspec)
        @test occursin("HingePoint = (0.6, 0.5)", hscript)
        @test occursin("HingeVelocity = 1.2", hscript)
        @test Meta.parseall(hscript).head == :toplevel

        # Moving with PrescribedMotion (sinusoidal translation + linear rotation)
        mspec = deepcopy(by_id["wave_tank_2d"])
        mshape = first(s for s in mspec["shapes"] if s["type"] == "Moving")
        mshape["motion"] = Dict{String, Any}(
            "mode" => "prescribed",
            "startTime" => 0.1,
            "duration" => 1.5,
            "center" => Any[0.15, 0.25],
            "translationMode" => "sinusoidal",
            "transAmplitude" => Any[0.08, 0.0],
            "transFrequency" => 0.75,
            "transPhase" => 0.0,
            "rotationMode" => "linear",
            "rotOmega" => 0.5,
            "rotAlpha" => 0.0,
        )
        mbuilt = CB._build_simulation_objects(mspec)
        mgeom = first(g for g in mbuilt.sim_geometries if g.Type == SPHExampleGPU.Moving)
        @test mgeom.Motion === nothing
        @test mbuilt.sim_motion isa SPHExampleGPU.MotionSystem
        mscript = CB.generate_case_script(mspec)
        @test occursin("SimMotion = MotionSystem([", mscript)
        @test occursin("PrescribedMotion(", mscript)
        @test occursin("SinusoidalSegment(", mscript)
        @test occursin("KinematicSegment(", mscript)
        @test occursin("SimMotion = SimMotion,", mscript)
        @test Meta.parseall(mscript).head == :toplevel
    end

    @testset "HTTP Handler Routes (/api/builder/*)" begin
        # Non-builder route ignored
        r_other = _http_call("GET", "/api/status")
        @test r_other.handled == false

        # GET /api/builder/templates
        r_tpl = _http_call("GET", "/api/builder/templates")
        @test r_tpl.handled == true
        @test occursin("200 OK", r_tpl.status)
        tpl_json = CB.parse_json(r_tpl.body)
        @test [t["id"] for t in tpl_json["templates"]] == [t["id"] for t in CB.builder_templates()]

        # GET /api/builder/status
        r_st = _http_call("GET", "/api/builder/status")
        @test r_st.handled == true
        @test occursin("200 OK", r_st.status)
        st_json = CB.parse_json(r_st.body)
        @test st_json["running"] === false

        # POST /api/builder/discretize
        spec_json = CB._encode_json(tpl_json["templates"][1]["spec"])
        r_disc = _http_call("POST", "/api/builder/discretize", spec_json)
        @test r_disc.handled == true
        @test occursin("200 OK", r_disc.status)
        disc_obj = CB.parse_json(r_disc.body)
        @test disc_obj["totalParticles"] > 0

        # POST /api/builder/export_script
        r_exp = _http_call("POST", "/api/builder/export_script", spec_json)
        @test r_exp.handled == true
        @test occursin("200 OK", r_exp.status)
        exp_obj = CB.parse_json(r_exp.body)
        @test endswith(exp_obj["filename"], ".jl")
        @test occursin("RunSimulation(", exp_obj["script"])

        # Bad requests return clean 400 Bad Request JSON
        r_bad_json = _http_call("POST", "/api/builder/discretize", "{not valid json")
        @test r_bad_json.handled == true
        @test occursin("400 Bad Request", r_bad_json.status)
        @test haskey(CB.parse_json(r_bad_json.body), "error")

        bad_spec = deepcopy(tpl_json["templates"][1]["spec"])
        bad_spec["dx"] = -0.5
        r_bad_dx = _http_call("POST", "/api/builder/discretize", CB._encode_json(bad_spec))
        @test r_bad_dx.handled == true
        @test occursin("400 Bad Request", r_bad_dx.status)
        @test haskey(CB.parse_json(r_bad_dx.body), "error")
    end

    @testset "STL Geometry Loading & Discretization" begin
        # Minimal closed ASCII STL box [0, 0.2]^3 (12 outward-oriented triangles)
        stl_text = """
solid unit_box
  facet normal 0 0 -1
    outer loop
      vertex 0 0 0
      vertex 0 0.2 0
      vertex 0.2 0.2 0
    endloop
  endfacet
  facet normal 0 0 -1
    outer loop
      vertex 0 0 0
      vertex 0.2 0.2 0
      vertex 0.2 0 0
    endloop
  endfacet
  facet normal 0 0 1
    outer loop
      vertex 0 0 0.2
      vertex 0.2 0.2 0.2
      vertex 0 0.2 0.2
    endloop
  endfacet
  facet normal 0 0 1
    outer loop
      vertex 0 0 0.2
      vertex 0.2 0 0.2
      vertex 0.2 0.2 0.2
    endloop
  endfacet
  facet normal 0 -1 0
    outer loop
      vertex 0 0 0
      vertex 0.2 0 0
      vertex 0.2 0 0.2
    endloop
  endfacet
  facet normal 0 -1 0
    outer loop
      vertex 0 0 0
      vertex 0.2 0 0.2
      vertex 0 0 0.2
    endloop
  endfacet
  facet normal 0 1 0
    outer loop
      vertex 0 0.2 0
      vertex 0.2 0.2 0.2
      vertex 0.2 0.2 0
    endloop
  endfacet
  facet normal 0 1 0
    outer loop
      vertex 0 0.2 0
      vertex 0 0.2 0.2
      vertex 0.2 0.2 0.2
    endloop
  endfacet
  facet normal -1 0 0
    outer loop
      vertex 0 0 0
      vertex 0 0 0.2
      vertex 0 0.2 0.2
    endloop
  endfacet
  facet normal -1 0 0
    outer loop
      vertex 0 0 0
      vertex 0 0.2 0.2
      vertex 0 0.2 0
    endloop
  endfacet
  facet normal 1 0 0
    outer loop
      vertex 0.2 0 0
      vertex 0.2 0.2 0.2
      vertex 0.2 0 0.2
    endloop
  endfacet
  facet normal 1 0 0
    outer loop
      vertex 0.2 0 0
      vertex 0.2 0.2 0
      vertex 0.2 0.2 0.2
    endloop
  endfacet
endsolid unit_box
"""
        stl_path = tempname() * ".stl"
        write(stl_path, stl_text)
        try
            # 1. Direct ParticleGenerator integration
            mesh = SPHExampleGPU.load_stl(stl_path)
            @test SPHExampleGPU.ParticleGenerator.geometry_dim(mesh) == 3
            lo, hi = SPHExampleGPU.ParticleGenerator.geometry_bounds(mesh)
            @test all(isapprox.(lo, (0.0, 0.0, 0.0); atol = 1e-12))
            @test all(isapprox.(hi, (0.2, 0.2, 0.2); atol = 1e-12))
            regs = [SPHExampleGPU.ParticleRegion("BoxSTL", mesh, SPHExampleGPU.Fixed)]
            sampled = SPHExampleGPU.sample_particles(regs, 0.05)
            @test length(sampled) == 1
            @test length(sampled[1].positions) > 0
            ghosts = SPHExampleGPU.generate_mdbc_ghosts(mesh, sampled[1].positions, 0.05)
            @test length(ghosts.ghost_points) == length(sampled[1].positions)

            # 2. CaseBuilder build_shape_from_spec (2D rejected, 3D succeeds with transforms)
            stl_sd = Dict{String, Any}(
                "id" => "stl_box", "name" => "STLBox", "type" => "Fixed", "groupMarker" => 1,
                "kind" => "stl", "path" => stl_path,
                "scale" => 1.0, "tx" => 0.1, "ty" => 0.0, "tz" => 0.0,
                "rx" => 0.0, "ry" => 0.0, "rz" => 0.0,
                "checkClosed" => true, "sampling" => "lattice",
            )
            @test_throws ArgumentError CB.build_shape_from_spec(stl_sd, 2)
            m3 = CB.build_shape_from_spec(stl_sd, 3)
            @test m3 isa SPHExampleGPU.TriangleSurface

            # 3. CaseBuilder discretize (lattice + packed) & script export
            spec_stl = Dict{String, Any}(
                "simulationName" => "STLBoxCase",
                "dimensions" => 3,
                "floatType" => "Float32",
                "dx" => 0.05,
                "boundaryMode" => "UpdatedMDBC",
                "shapes" => Any[stl_sd],
            )
            res_lat = CB.discretize_builder_case(spec_stl)
            @test res_lat["totalParticles"] > 0
            @test length(res_lat["ghosts"]["px"]) > 0

            spec_packed = deepcopy(spec_stl)
            spec_packed["shapes"][1]["sampling"] = "packed"
            spec_packed["shapes"][1]["iterations"] = 5
            res_pk = CB.discretize_builder_case(spec_packed)
            @test res_pk["totalParticles"] > 0

            script = CB.generate_case_script(spec_stl)
            @test occursin("load_stl(", script)

            # 4. HTTP upload endpoint (base64 + local path)
            b64 = Base64.base64encode(stl_text)
            r_up = _http_call("POST", "/api/builder/upload_stl",
                              CB._encode_json(Dict("filename" => "unit_box.stl", "contentBase64" => b64)))
            @test r_up.handled == true
            @test occursin("200 OK", r_up.status)
            up_obj = CB.parse_json(r_up.body)
            @test up_obj["triangleCount"] == 12
            preview = reinterpret(Float32, Base64.base64decode(up_obj["trianglesF32LE"]))
            @test length(preview) == 12 * 9
            @test extrema(preview) == (0f0, 0.2f0)
            @test all(isfinite, preview)
            @test up_obj["closed"] === true
            @test isfile(up_obj["path"])

            # 5. Uppercase ASCII STL keywords (*.STL) + degenerate triangle fallback
            upper_degen = replace(stl_text, "vertex" => "VERTEX")
            upper_degen = replace(upper_degen, "endsolid unit_box" => """
              facet normal 0 0 0
                outer loop
                  VERTEX 0.0 0.0 0.0
                  VERTEX 0.0 0.0 0.0
                  VERTEX 0.1 0.0 0.0
                endloop
              endfacet
            endsolid unit_box""")
            r_up2 = _http_call("POST", "/api/builder/upload_stl",
                               CB._encode_json(Dict("filename" => "UPPER_BOX.STL",
                                                    "contentBase64" => Base64.base64encode(upper_degen))))
            @test r_up2.handled == true
            @test occursin("200 OK", r_up2.status)
            up_obj2 = CB.parse_json(r_up2.body)
            @test up_obj2["triangleCount"] == 12
            @test length(Base64.base64decode(up_obj2["trianglesF32LE"])) == 12 * 36
            @test up_obj2["closed"] === false
            @test !isempty(up_obj2["warning"])
            @test isfile(up_obj2["path"])

            # 6. Binary STL with trailing padding bytes
            bin_buf = IOBuffer()
            write(bin_buf, zeros(UInt8, 80))
            write(bin_buf, htol(UInt32(length(mesh.faces))))
            for f in mesh.faces
                write(bin_buf, zeros(UInt8, 12))
                for v in f
                    for c in v
                        write(bin_buf, htol(Float32(c)))
                    end
                end
                write(bin_buf, UInt16(0))
            end
            write(bin_buf, UInt8[0x00, 0x0a]) # trailing padding
            r_up3 = _http_call("POST", "/api/builder/upload_stl",
                               CB._encode_json(Dict("filename" => "padded_box.STL",
                                                    "contentBase64" => Base64.base64encode(take!(bin_buf)))))
            @test r_up3.handled == true
            @test occursin("200 OK", r_up3.status)
            up_obj3 = CB.parse_json(r_up3.body)
            @test up_obj3["triangleCount"] == 12
            @test length(Base64.base64decode(up_obj3["trianglesF32LE"])) == 12 * 36
            from_path = CB._handle_upload_stl(Dict("path" => up_obj3["path"]))
            @test from_path["trianglesF32LE"] == up_obj3["trianglesF32LE"]
            @test up_obj3["closed"] === true
        finally
            isfile(stl_path) && rm(stl_path; force = true)
        end
    end

    @testset "In-Memory Simulation Object Assembly & GPU Smoke Run" begin
        by_id = Dict(t["id"] => t["spec"] for t in CB.builder_templates())
        for id in ("dam_break_2d", "still_wedge_2d", "wave_tank_2d",
                   "floating_cylinder_2d", "lid_driven_cavity_2d", "dam_break_3d")
            spec = deepcopy(by_id[id])
            spec["saveLocation"] = joinpath(@__DIR__, "_case_builder_smoke_noop")
            built = CB._build_simulation_objects(spec)
            @test built.total_n > 0
            @test !isempty(built.sim_geometries)
            sp = SPHExampleGPU.AllocateDataStructures(built.sim_geometries, built.sim_meta)
            @test length(sp) == built.total_n
        end

        if CUDA.functional()
            out_dir = joinpath(@__DIR__, "_case_builder_gpu_smoke")
            viewer = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
            try
                spec = deepcopy(by_id["dam_break_2d"])
                spec["dx"] = 0.04
                spec["simulationTime"] = 0.02
                spec["outputTimes"] = 0.01
                spec["saveLocation"] = out_dir
                res = CB.run_builder_case!(viewer, spec)
                @test res["started"] === true
                @test res["particleCount"] > 0
                task = lock(CB.BUILDER_RUN_STATE.lock) do
                    CB.BUILDER_RUN_STATE.task
                end
                task !== nothing && wait(task)
                st = CB.builder_run_status()
                @test st["running"] === false
                @test st["lastError"] === nothing
                restored = _http_call("GET", "/api/builder/setup"; viewer, headers = Dict("x-builder-restore" => "1"))
                @test CB.parse_json(restored.body) == CB.parse_json(CB._encode_json(spec))
                vstats = live_viewer_stats(viewer)
                @test vstats.frames_published >= 2
                @test vstats.status == "completed"
            finally
                close(viewer)
                isdir(out_dir) && rm(out_dir; recursive = true, force = true)
            end

            # Verify generated Julia script executes cleanly end-to-end on the GPU
            script_out_dir = joinpath(@__DIR__, "_case_builder_script_smoke")
            try
                spec = deepcopy(by_id["dam_break_2d"])
                spec["dx"] = 0.04
                spec["simulationTime"] = 0.01
                spec["outputTimes"] = 0.01
                spec["saveLocation"] = script_out_dir
                script = replace(CB.generate_case_script(spec), "open_live_viewer = true" => "open_live_viewer = false")
                exec_mod = Module(:_GeneratedScriptExecTest)
                res_particles = Base.include_string(exec_mod, script, "GeneratedDamBreak2D.jl")
                @test length(res_particles) > 0
            finally
                isdir(script_out_dir) && rm(script_out_dir; recursive = true, force = true)
            end

            # Verify ISPHTimeStepping Case Builder live run & generated script on GPU
            isph_live_dir = joinpath(@__DIR__, "_case_builder_isph_gpu_smoke")
            isph_viewer = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
            try
                isph_spec = deepcopy(by_id["dam_break_2d"])
                isph_spec["dx"] = 0.05
                isph_spec["simulationTime"] = 0.01
                isph_spec["outputTimes"] = 0.005
                isph_spec["boundaryMode"] = "NoMDBC"
                isph_spec["viscosity"] = Dict{String, Any}("type" => "Laminar", "nu0" => 0.01)
                isph_spec["timeStepping"] = "ISPHTimeStepping"
                isph_spec["isph"] = Dict{String, Any}(
                    "rtol" => 1e-3,
                    "maxiter" => 80,
                    "free_surface" => true,
                    "density_invariant" => true,
                    "boundary_pressure_bc" => "adami",
                )
                isph_spec["saveLocation"] = isph_live_dir
                res_isph = CB.run_builder_case!(isph_viewer, isph_spec)
                @test res_isph["started"] === true
                task = lock(CB.BUILDER_RUN_STATE.lock) do
                    CB.BUILDER_RUN_STATE.task
                end
                task !== nothing && wait(task)
                st = CB.builder_run_status()
                @test st["running"] === false
                @test st["lastError"] === nothing
                vstats = live_viewer_stats(isph_viewer)
                @test vstats.frames_published >= 2
                @test vstats.status == "completed"
            finally
                close(isph_viewer)
                isdir(isph_live_dir) && rm(isph_live_dir; recursive = true, force = true)
            end

            isph_script_dir = joinpath(@__DIR__, "_case_builder_isph_script_smoke")
            try
                isph_spec = deepcopy(by_id["dam_break_2d"])
                isph_spec["dx"] = 0.05
                isph_spec["simulationTime"] = 0.005
                isph_spec["outputTimes"] = 0.005
                isph_spec["boundaryMode"] = "NoMDBC"
                isph_spec["viscosity"] = Dict{String, Any}("type" => "Laminar", "nu0" => 0.01)
                isph_spec["timeStepping"] = "ISPHTimeStepping"
                isph_spec["isph"] = Dict{String, Any}(
                    "rtol" => 1e-3,
                    "maxiter" => 80,
                    "free_surface" => true,
                    "density_invariant" => true,
                    "boundary_pressure_bc" => "adami",
                )
                isph_spec["saveLocation"] = isph_script_dir
                isph_script = replace(CB.generate_case_script(isph_spec), "open_live_viewer = true" => "open_live_viewer = false")
                exec_mod = Module(:_GeneratedISPHScriptExecTest)
                res_particles = Base.include_string(exec_mod, isph_script, "GeneratedISPHDamBreak2D.jl")
                @test length(res_particles) > 0
                @test hasproperty(res_particles, :Pressure)
                @test all(isfinite, res_particles.Pressure)
            finally
                isdir(isph_script_dir) && rm(isph_script_dir; recursive = true, force = true)
            end
        end
    end

    @testset "SPHERIC Validation Templates" begin
        tpls = CB.builder_templates()
        val_tpls = [t for t in tpls if get(t, "category", "starter") == "validation"]
        val_ids = Set(t["id"] for t in val_tpls)
        for expected in ("spheric_test_02", "spheric_test_03", "spheric_test_05", "spheric_test_06",
                         "spheric_test_10", "spheric_test_12", "spheric_test_14", "spheric_test_22")
            @test expected in val_ids
        end
        for t in val_tpls
            disc = CB.discretize_builder_case(t["spec"])
            @test disc["totalParticles"] > 0 || disc["previewSkipped"] === true
            if !disc["previewSkipped"]
                @test disc["typeCounts"]["Fluid"] > 0
            end
            script = CB.generate_case_script(t["spec"])
            parsed = Meta.parseall(script)
            @test parsed.head == :toplevel
            @test !any(ex -> ex isa Expr && (ex.head == :error || ex.head == :incomplete), parsed.args)
        end

        # Verify SPHERIC 22 Taylor-Green Vortex superimposes non-zero initial velocity & pressure/density
        tg_tpl = only(t for t in val_tpls if t["id"] == "spheric_test_22")
        tg_spec = deepcopy(tg_tpl["spec"])
        tg_spec["dx"] = 0.05
        tg_disc = CB.discretize_builder_case(tg_spec)
        @test maximum(tg_disc["particles"]["pressure"]) > 0.0
        @test minimum(tg_disc["particles"]["pressure"]) < 0.0
        tg_objs = CB._build_simulation_objects(tg_spec)
        @test any(v -> abs(v[1]) > 0.1 || abs(v[2]) > 0.1, tg_objs.sim_geometries[1].Particles.Velocity)
        tg_script = CB.generate_case_script(tg_spec)
        @test occursin("Velocity =", tg_script)
        @test occursin("Taylor-Green", tg_script)
        @test occursin("Periodicity = PeriodicBox{2}((0.0, 0.0), (1.0, 1.0))", tg_script)
        @test occursin("P_Center", tg_script)

        # Verify SPHERIC validation reference catalog & loader for Live Viewer comparison
        refs = CB._validation_ref_catalog()
        @test !isempty(refs)
        tg_ref = CB._load_validation_ref("spheric_22_tgv_re100")
        @test length(tg_ref["x"]) == 151
        @test tg_ref["y"][1] ≈ 1.0
        @test tg_ref["y"][end] < tg_ref["y"][1]
        tg_pc = CB._load_validation_ref("spheric_22_tgv_pcenter_re100")
        tg_ke = CB._load_validation_ref("spheric_22_tgv_ke_re100")
        @test tg_pc["y"][1] ≈ 500.0 && tg_pc["y"][end] < tg_pc["y"][1]
        @test tg_ke["y"][1] ≈ 0.25 && tg_ke["y"][end] < tg_ke["y"][1]

        # Verify configurable probe math & radius in _build_measurements + script generation
        pm_spec = deepcopy(tg_spec)
        pm_spec["probes"] = Any[
            Dict{String, Any}("id" => "p1", "name" => "P_Near", "probeType" => "pressure", "x" => 0.5, "y" => 0.5, "method" => "nearest", "radius" => 0.12),
            Dict{String, Any}("id" => "v1", "name" => "V_Mean", "probeType" => "velocity", "x" => 0.5, "y" => 0.5, "method" => "mean"),
            Dict{String, Any}("id" => "w1", "name" => "H_Mean", "probeType" => "water_column", "x" => 0.5, "y" => 0.0, "method" => "mean", "radius" => 0.08),
        ]
        pm_meas = CB._build_measurements(SPHExampleGPU, pm_spec, 2)
        @test pm_meas.pressure_probes[1].method === :nearest
        @test pm_meas.pressure_probes[1].radius == 0.12
        @test pm_meas.velocity_probes[1].method === :mean
        @test pm_meas.water_column_probes[1].method === :mean
        pm_script = CB.generate_case_script(pm_spec)
        @test occursin("method = :nearest", pm_script)
        @test occursin("radius = 0.12", pm_script)
        @test occursin("method = :mean", pm_script)
    end

    @testset "Saved Cases Persistence (Save / List / Reopen / Delete)" begin
        mktempdir() do tmp_cases
            @test isempty(CB._saved_cases(tmp_cases))
            tpl = first(CB.builder_templates())
            saved = CB._save_builder_case!(tpl["spec"]; name = "My Test Case", root = tmp_cases)
            @test saved["id"] == "My_Test_Case"
            @test saved["name"] == "My Test Case"
            @test saved["dimensions"] == tpl["spec"]["dimensions"]
            listed = CB._saved_cases(tmp_cases)
            @test length(listed) == 1
            @test listed[1]["id"] == "My_Test_Case"

            opened = CB._open_builder_case("My_Test_Case"; root = tmp_cases)
            @test opened["name"] == "My Test Case"
            @test opened["spec"]["simulationName"] == tpl["spec"]["simulationName"]
            @test length(opened["spec"]["shapes"]) == length(tpl["spec"]["shapes"])

            @test_throws ArgumentError CB._open_builder_case("../escape"; root = tmp_cases)
            @test_throws ArgumentError CB._delete_builder_case!("../escape"; root = tmp_cases)

            del = CB._delete_builder_case!("My_Test_Case"; root = tmp_cases)
            @test del["deleted"] === true
            @test isempty(CB._saved_cases(tmp_cases))
        end
    end

    @testset "Coordinator Hook Auto-Registration" begin
        mock_mod = Module(:_MockLiveViewerModule)
        Core.eval(mock_mod, :(const BUILDER_REQUEST_HANDLER = Ref{Any}(nothing)))
        Core.include(mock_mod, normpath(joinpath(@__DIR__, "..", "src", "LiveViewerCaseBuilder.jl")))
        handler = Base.invokelatest(getfield, mock_mod, :BUILDER_REQUEST_HANDLER)[]
        @test handler === Base.invokelatest(getfield, mock_mod, :handle_builder_request!)
    end
end

using StaticArrays: SVector

@testset "Builder kernel completeness" begin
    weight = SPHExampleGPU.SPHKernels.Wᵢⱼ
    wrap = SPHExampleGPU.PeriodicBoundaries.wrap_periodic_position
    for dims in (2, 3), kind in ("CubicSpline", "WendlandC2")
        spec = Dict("kernel" => Dict("type" => kind, "hMode" => "explicit", "h" => 0.08))
        kernel = CB._build_kernel(SPHExampleGPU, spec, dims, Float64, 0.05)
        points = vec([SVector(Tuple(i)) * 0.05 for i in CartesianIndices(ntuple(_ -> -3:3, dims))])
        volumes = [0.05^dims * (1 + i/1000) for i in eachindex(points)]
        values = CB._kernel_completeness(points, volumes, kernel, 2, nothing, weight, wrap)
        for (k, i) in enumerate(1:2:length(points))
            expected = 0.0
            for j in eachindex(points)
                r = sqrt(sum(abs2, points[i] - points[j]))
                r < kernel.H && (expected += volumes[j] * weight(kernel, r * kernel.h⁻¹))
            end
            @test values[k] ≈ expected
        end
        if dims == 2
            box = PeriodicBox{2}((0.0, 0.0), (1.0, 1.0))
            axis = PeriodicBoundary{2}(1; min = 0.0, max = 1.0, shift = (0.0, 0.2))
            for (p, pair, r) in ((box, [SVector(0.98, 0.98), SVector(0.02, 0.02)], hypot(0.04, 0.04)),
                                 (axis, [SVector(0.98, 0.3), SVector(0.02, 0.5)], 0.04))
                result = CB._kernel_completeness(pair, ones(2), kernel, 1, p, weight, wrap)
                @test result ≈ fill(weight(kernel, 0.0) + weight(kernel, r * kernel.h⁻¹), 2)
            end
        end
    end
    spec = only(t["spec"] for t in CB.builder_templates() if t["id"] == "dam_break_2d")
    pts = CB.discretize_builder_case(spec)["particles"]
    @test !haskey(pts, "completeness")
    spec["previewCompleteness"] = true
    result = CB.discretize_builder_case(spec)["particles"]
    @test pop!(result, "completeness") |> length == length(pts["x"])
    @test result == pts
end

@testset "Builder native joints" begin
    heave = only(t["spec"] for t in CB.builder_templates() if t["id"] == "spheric_test_14")
    cylinder = only(s for s in heave["shapes"] if s["type"] == "Floating")
    constraints = CB._parse_floating_spec(cylinder["floating"], 2).constraints_spec
    @test constraints.tlocks == (true, false)
    @test constraints.rlocks == (true,)
    spec = only(t["spec"] for t in CB.builder_templates() if t["id"] == "floating_cylinder_2d")
    body = only(s for s in spec["shapes"] if s["type"] == "Floating")
    a = body["groupMarker"]
    @test CB._builder_joints(spec, 2) === nothing
    row = Dict{String,Any}("kind"=>"hinge", "a"=>a, "b"=>0, "anchor"=>[0.2,0.6],
        "axis"=>[1,2], "stiffness"=>2.5, "damping"=>0.1, "restAngle"=>0.2)
    spec["joints"] = [row]
    spec["jointIterations"] = 17
    obj = CB._build_simulation_objects(spec).sim_rigid
    @test obj.iterations == 17
    @test Tuple(only(obj.joints).anchor) == (0.2,0.0,0.6)
    @test Tuple(only(obj.joints).axis) == (0.0,1.0,0.0)
    script = CB.generate_case_script(spec)
    @test occursin("SimRigidBodyDynamics = RigidBodyDynamics", script)
    @test occursin("Stiffness = 2.5", script)
    @test Meta.parseall(script) isa Expr
    row["kind"] = "line"
    row["lockRotation"] = true
    row["attachment"] = [0.1,0.3]
    line = only(CB._builder_joints(spec, 2).dynamics.joints)
    @test line.kind == 3
    @test Tuple(line.attachment) == (0.1,0.0,0.3)
    if CUDA.functional()
        mktempdir() do folder
            smoke = deepcopy(spec)
            smoke["saveLocation"] = folder
            smoke["simulationTime"] = 0.003
            smoke["outputTimes"] = 0.001
            smoke["joints"] = [Dict("kind"=>"line", "a"=>a, "anchor"=>[1.35,0.95],
                "axis"=>[0,1], "lockRotation"=>true)]
            @test !CB._run_one_case(nothing, CB._build_simulation_objects(smoke))
        end
    end
    row["axis"] = [0,0]
    @test_throws ArgumentError CB.generate_case_script(spec)
    row["kind"] = "ball"
    row["b"] = a
    @test_throws ArgumentError CB._builder_joints(spec, 2)
    row["b"] = 99
    @test_throws ArgumentError CB._builder_joints(spec, 2)
    push!(spec["shapes"], merge(body, Dict("groupMarker"=>99)))
    @test only(CB._builder_joints(spec, 2).dynamics.joints).body_b == 99
    row["kind"] = "pulley"
    row["ratio"] = -2.0
    @test only(CB._builder_joints(spec, 2).dynamics.joints).ratio == -2
    @test_throws ArgumentError CB._builder_joints(spec, 3)
    row["kind"] = "hinge"
    row["axis"] = [0,0,2]
    row["anchor"] = [1,2,3]
    @test Tuple(only(CB._builder_joints(spec, 3).dynamics.joints).axis) == (0,0,1)
    body["floating"] = Dict("constraintMode"=>"hinge")
    @test_throws ArgumentError CB._builder_joints(spec, 3)
end

@testset "Wave paddle generator" begin
    MT = SPHExampleGPU.MotionTrajectories
    spec = only(t["spec"] for t in CB.builder_templates() if t["id"] == "wave_paddle_2d")
    md = only(s["motion"] for s in spec["shapes"] if s["type"] == "Moving")
    p = MT.piston_parameters(; CB._paddle_settings(md, 2, 8.0, 9.81)...)
    k = 2pi / p.wavelength
    q = 0.4k
    @test 9.81k*tanh(q) ≈ (2pi/1.2)^2
    transfer = 2sinh(q)^2 / (sinh(q)*cosh(q)+q)
    @test p.a1 ≈ 0.06/(2transfer)
    @test p.a2 ≈ 0.06^2/(32*0.4)*(3cosh(q)/sinh(q)^3 - 2/transfer)
    tr = only(CB._build_simulation_objects(spec).sim_motion.motions).translation
    @test tr isa SampledTrajectory
    @test first(tr.values) == last(tr.values) == zero(first(tr.values))
    @test iszero(first(tr.velocities)) && iszero(last(tr.velocities))
    @test first(MT.trajectory_state(tr, 1.5))[1] ≈ p.a1 atol=1e-8
    for t in (0.32, 1.65, 7.61)
        d, v = MT.piston_state(p,t)
        @test v ≈ (first(MT.piston_state(p,t+1e-6))-first(MT.piston_state(p,t-1e-6)))/2e-6 atol=1e-8
    end
    @test occursin("piston_wave_trajectory", CB.generate_case_script(spec))
    args = (; height=0.06, period=1.2, depth=0.4, duration=2.4, direction=(0,-1,0), start=0.5)
    first_order = piston_wave_trajectory(; args...)
    @test iszero(first(MT.trajectory_state(first_order,0.2)))
    @test first(MT.trajectory_state(first_order,0.8)) ≈ SVector(0,-p.a1,0)
    @test_throws ArgumentError piston_wave_trajectory(; args..., depth=0)
    @test_throws ArgumentError piston_wave_trajectory(; args..., ramp=1.3)
    @test_throws ArgumentError piston_wave_trajectory(; args..., direction=(0,0,1))
    @test_throws ArgumentError piston_wave_trajectory(; args..., order=3)
    if CUDA.functional()
        mktempdir() do folder
            spec["saveLocation"] = folder
            spec["simulationTime"] = 0.003
            spec["outputTimes"] = 0.001
            @test !CB._run_one_case(nothing, CB._build_simulation_objects(spec))
        end
    end
end

@testset "Scene zones and prescribed motion preview" begin
    templates = Dict(t["id"] => t["spec"] for t in CB.builder_templates())
    linear = templates["wave_tank_2d"]
    @test last(CB._motion_preview(linear)["piston"])[1] ≈ 0.54
    only(s for s in linear["shapes"] if s["type"] == "Moving")["motion"]["moveParticles"] = false
    @test isempty(CB._motion_preview(linear))
    @test CB._builder_refinement(templates["refined_dam_break_2d"]).region.ratio == 2
    sp_isph = deepcopy(templates["refined_dam_break_2d"])
    sp_isph["timeStepping"] = "ISPHTimeStepping"
    sp_isph["isph"] = Dict{String, Any}(
        "free_surface" => true,
        "free_surface_detection" => "geometric",
        "density_invariant" => true,
        "boundary_pressure_bc" => "adami",
        "shifting_strength" => 0.2,
    )
    @test CB._builder_refinement(sp_isph).region.ratio == 2
    sp_isph_multi = deepcopy(sp_isph)
    push!(sp_isph_multi["refinement"], Dict("lower" => [0.20, 0.10], "upper" => [0.45, 0.35], "ratio" => 2))
    @test_throws ArgumentError CB._builder_refinement(sp_isph_multi)
    sp = templates["dam_break_2d"]
    empty!(sp["probes"])
    sp["boundaryMode"] = "NoMDBC"
    sp["shiftingMode"] = "NoShifting"
    sp["timeStepping"] = "SymplecticTimeStepping"
    sp["gpu"]["tensileInstabilityControl"] = false
    sp["gpu"]["cellSubdivision"] = 1
    sp["refinement"] = [Dict("lower"=>[0.15,0.05],"upper"=>[0.52,0.45],"ratio"=>2)]
    sp["dampingZones"] = [Dict("from"=>[1.0,0.1],"to"=>[1.5,0.1],"rate"=>20.0,"overlimit"=>0.1)]
    built = CB._build_simulation_objects(sp)
    @test built.sim_meta.VariableResolution.region.ratio == 2
    @test only(built.sim_damping).rate == 20
    script = CB.generate_case_script(sp)
    @test occursin("VariableResolution = SPHExampleGPU",script)
    @test occursin("SimDamping = (DampingZone",script)
    @test !occursin("Expr(:error",string(Meta.parseall(script)))
    if CUDA.functional()
        mktempdir() do folder
            sp["saveLocation"] = folder
            sp["simulationTime"] = 0.002
            sp["outputTimes"] = 0.001
            @test !CB._run_one_case(nothing, CB._build_simulation_objects(sp))
        end
    end
    push!(sp["probes"],Dict("name"=>"gauge"))
    @test_throws ArgumentError CB._builder_refinement(sp)
    wave = templates["wave_paddle_2d"]
    tracks = CB._motion_preview(wave)
    @test length(tracks["piston"]) == 601
    @test tracks["piston"][1] == [0,0,1,0,0,1]
    @test maximum(abs(t[1]) for t in tracks["piston"]) > 0.02
    d = CB.discretize_builder_case(wave)
    @test length(d["particles"]["owner"]) == d["previewCount"]
    @test length(d["ghosts"]["owner"]) == length(d["ghosts"]["px"])

    @testset "FreeSlipMDBC, Ricci ALE shifting, and DivergenceCleaning in CaseBuilder" begin
        root = SPHExampleGPU
        SM = root.SimulationMetaDataConfiguration
        @test CB._resolve_boundary_mode(root, "FreeSlipMDBC") === SM.FreeSlipMDBC
        @test CB._resolve_boundary_mode(root, "FreeSlipMDBCNoPenetration") === SM.FreeSlipMDBCNoPenetration
        s_ricci_ale = CB._resolve_shifting_mode(root, "ConsistentShiftingRicciALE")
        @test SM.shifting_ale(s_ricci_ale) && SM.shifting_ricci(s_ricci_ale) && SM.corrected_pressure_enabled(Val(s_ricci_ale))
        s_ricci = CB._resolve_shifting_mode(root, "ConsistentShiftingRicci")
        @test !SM.shifting_ale(s_ricci) && SM.shifting_ricci(s_ricci) && SM.corrected_pressure_enabled(Val(s_ricci))

        wspec = deepcopy(wave)
        wspec["boundaryMode"] = "FreeSlipMDBCNoPenetration"
        wspec["shiftingMode"] = "ConsistentShiftingRicciALE"
        wspec["divergenceCleaning"] = Dict{String, Any}("enabled" => true, "kappa" => 20.0, "courant" => 0.2, "gradient" => "symmetric")
        wspec["conservativePressure"] = Dict{String, Any}("enabled" => true, "iterations" => 4, "freeSurfaceThreshold" => 0.85, "maxCorrectionRatio" => 0.5, "applyToDensity" => true, "bulkViscosity" => 0.1)
        dc = CB._build_divergence_cleaning(root, wspec)
        @test dc isa root.GPUDivergenceCleaning.DivergenceCleaning
        @test dc.kappa == 20.0 && dc.courant == 0.2 && dc.symmetric_gradient
        cp = CB._build_conservative_pressure(root, wspec)
        @test cp isa root.GPUConservativePressure.ConservativePressure
        @test cp.iterations == 4 && cp.solve_every == 2 && cp.free_surface_threshold == 0.85 && cp.max_correction_ratio == 0.5 && cp.apply_to_density && cp.bulk_viscosity == 0.1 && cp.salih_consistent_operators
        script_w = CB.generate_case_script(wspec)
        @test occursin("FreeSlipMDBCNoPenetration", script_w)
        @test occursin("ale = :ricci", script_w)
        @test occursin("DivergenceCleaning(; kappa = 20.0, courant = 0.2, gradient = :symmetric)", script_w)
        @test occursin("ConservativePressure(; iterations = 4, free_surface_threshold = 0.85, apply_to_density = true, bulk_viscosity = 0.1)", script_w)
        @test !occursin("Expr(:error", string(Meta.parseall(script_w)))

        # Physical-first ConservativePressure default, MonaghanGingold, Riemann shock pressure, and modern ISPH options
        cp_def_spec = deepcopy(wave)
        cp_def_spec["conservativePressure"] = Dict{String, Any}("enabled" => true)
        cp_def = CB._build_conservative_pressure(root, cp_def_spec)
        @test cp_def.iterations == 2 && cp_def.solve_every == 2 && cp_def.bulk_viscosity ≈ 0.15 && !cp_def.apply_to_density && cp_def.salih_consistent_operators && cp_def.auto_domain
        @test CB._conservative_pressure_code(cp_def_spec) == "ConservativePressure()"

        mg_spec = deepcopy(wave)
        mg_spec["viscosity"] = Dict{String, Any}("type" => "MonaghanGingold", "nu0" => 1e-4)
        @test CB._build_viscosity(root, mg_spec) isa root.SPHViscosityModels.MonaghanGingold
        @test occursin("MonaghanGingold(ν₀ = 0.0001)", CB.generate_case_script(mg_spec))

        rm_spec = deepcopy(wave)
        rm_spec["viscosity"] = Dict{String, Any}("type" => "Laminar", "nu0" => 1e-6, "riemannDissipation" => 0.25)
        v_rm = CB._build_viscosity(root, rm_spec)
        @test v_rm isa root.SPHViscosityModels.Laminar && v_rm.riemann_dissipation ≈ 0.25
        @test occursin("riemann_dissipation = 0.25", CB.generate_case_script(rm_spec))

        isph_adv = deepcopy(wave)
        isph_adv["timeStepping"] = "ISPHTimeStepping"
        isph_adv["isph"] = Dict{String, Any}(
            "pressure_incremental" => false,
            "trapezoidal_predictor" => false,
            "pressure_warm_start" => "value",
            "predictor_ab2" => true,
            "implicit_viscous" => true,
            "implicit_viscous_theta" => 0.75,
            "implicit_viscous_iters" => 6,
        )
        ts_adv = CB._build_time_stepping(root, isph_adv)
        @test !ts_adv.pressure_incremental && !ts_adv.trapezoidal_predictor && ts_adv.pressure_warm_start === :value && ts_adv.predictor_ab2
        @test ts_adv.implicit_viscous && ts_adv.implicit_viscous_theta ≈ 0.75 && ts_adv.implicit_viscous_iters == 6
        code_adv = CB._format_time_stepping_code(isph_adv)
        @test occursin("pressure_incremental = false", code_adv)
        @test occursin("trapezoidal_predictor = false", code_adv)
        @test occursin("predictor_ab2 = true", code_adv)
        @test occursin("implicit_viscous = true", code_adv)

        # Compatibility warnings when combining WCSPH-only options with ISPH
        isph_adv["conservativePressure"] = Dict{String, Any}("enabled" => true)
        isph_adv["viscosity"] = Dict{String, Any}("type" => "Laminar", "nu0" => 1e-6, "riemannDissipation" => 0.2)
        d_warn = CB.discretize_builder_case(isph_adv)
        @test any(w -> occursin("ConservativePressure", w), d_warn["warnings"])
        @test any(w -> occursin("Riemann", w), d_warn["warnings"])
    end
end
