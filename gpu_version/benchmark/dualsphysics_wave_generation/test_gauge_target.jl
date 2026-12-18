using Test, Printf, StaticArrays, SPHExampleGPU
include("GaugeTarget.jl")

@testset "Closed-tank carrier targeting" begin
    case = (; depth = 40.0, g = 9.81, wave_height = 3.0, wave_period = 7.6,
             wavelength = 89.52636329195636, piston_x = -179.1638337704638)
    # Independent Newton roots from wave_metrics.py, which uses the same coefficients.
    @test closed_tank_wavenumber(case) ≈ 0.06969956612188995 rtol=1e-12
    @test closed_tank_wavenumber(merge(case, (; wave_height = 1.5))) ≈ 0.07006041369377702 rtol=1e-12
    longer = merge(case, (; wave_height = 2.0, wave_period = 8.5, wavelength = 110.44797838566855))
    @test closed_tank_wavenumber(longer) ≈ 0.056788301403495264 rtol=1e-12

    p = SVector(1.0, 0.0)
    rest = zero(p)
    input = SampledTrajectory([0.0, 0.38, 0.76], [rest, p, rest]; velocities = [rest, 0.2p, -p])
    output = target_stokes_gauge(input, case)
    delay = output.times[2]
    @test delay ≈ 0.10466101848482032 atol=1e-11
    @test 2pi * delay / case.wave_period - closed_tank_wavenumber(case) * case.piston_x ≈
          -2pi * case.piston_x / case.wavelength
    moving = SampledTrajectory(input.times, input.values; velocities = [p, p, rest])
    @test_throws ErrorException target_stokes_gauge(moving, case)
    linear = SampledTrajectory(input.times, input.values)
    @test !target_stokes_gauge(linear, case).cubic
    @test trajectory_state(output, delay / 2) == (rest, rest, rest)
    @test target_stokes_gauge(input, merge(case, (; wave_height = 0.0))) === input
    @test target_stokes_gauge(input, merge(case, (; piston_x = 0.0))) === input
    for t in (0.0, 0.12, 0.38, 0.60, 0.90)
        for (a, b) in zip(trajectory_state(output, t + delay), trajectory_state(input, t))
            @test a ≈ b atol=1e-12
        end
    end
end
