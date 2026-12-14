using Test
using SPHExampleGPU

@testset "Initial density from sampled fluid elevations" begin
    builder = SPHExampleGPU.LiveViewerModule.CaseBuilder
    for dims in (2, 3)
        spec = first(builder.builder_templates())["spec"]
        spec["dx"] = 0.05
        spec["dimensions"] = dims
        spec["boundaryMode"] = "NoMDBC"
        wall, low = spec["shapes"]
        wall["zMax"] = 1.2
        low["height"] = low["zMax"] = 0.22
        high = deepcopy(low)
        high["id"] = high["name"] = "Upper"
        high["groupMarker"] = 3
        high["x"] = 0.8
        high["height"] = high["zMax"] = 0.48
        push!(spec["shapes"], high)
        preview = builder.discretize_builder_case(spec)
        particles = preview["particles"]
        elevation = particles[dims == 2 ? "y" : "z"]
        fluid = particles["group"] .!= 1
        top = maximum(elevation[fluid])
        @test top < 0.48 < maximum(elevation)
        @test preview["highestFluidElevation"] == top
        constants = builder._build_constants(SPHExampleGPU, spec, dims, Float64)
        expected = hydrostatic_density([(z,) for z in elevation[fluid]], constants; water_level = top)
        @test particles["rho"][fluid] ≈ expected
        @test preview["maxInitialDensity"] == maximum(expected)
        @test minimum(particles["rho"][particles["group"] .== 2]) > 1000
        built = builder._build_simulation_objects(spec)
        rho = vcat([g.Particles.Density for g in built.sim_geometries if g.Type == Fluid]...)
        @test rho == Float32.(expected)
        @test occursin("water_level = highest_fluid", builder.generate_case_script(spec))
        spec["densityReference"] = "region"
        local_p = builder.discretize_builder_case(spec)["particles"]
        @test minimum(local_p["rho"][local_p["group"] .== 2]) == 1000
        spec["densityReference"] = "highest"
        low["waterLevel"] = 0.0
        manual = builder.discretize_builder_case(spec)["particles"]
        @test all(==(1000), manual["rho"][manual["group"] .== 2])
        low["waterLevel"] = nothing
        spec["maxInitialDensity"] = 1000.5
        @test builder.discretize_builder_case(spec)["maxInitialDensity"] == 1000.5
        built = builder._build_simulation_objects(spec)
        @test maximum(maximum(g.Particles.Density) for g in built.sim_geometries) == 1000.5
        # Execute the generated geometry section before any integration steps.
        setup = first(split(builder.generate_case_script(spec), "    SimMetaData ="))
        geoms = Base.include_string(Module(:DensityTest), setup * "\n    SimulationGeometry\nend")
        @test maximum(maximum(g.Particles.Density) for g in geoms) == 1000.5
        spec["constants"]["g"] = 0.0
        @test builder.discretize_builder_case(spec)["maxInitialDensity"] == 1000
        spec["maxInitialDensity"] = 990
        @test_throws ArgumentError builder.generate_case_script(spec)
    end
end
