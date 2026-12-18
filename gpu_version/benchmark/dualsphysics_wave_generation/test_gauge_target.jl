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
    @testset "Piston harmonic ramp" begin
        times = [0.0, 3.8, 15.2, 16.15, 17.1, 19.0]
        base = SampledTrajectory(times, fill(rest, length(times)); velocities = fill(rest, length(times)))
        cmd = trim_piston(base, case; fundamental = 0.015, second_sine = 0.017, second_cosine = 0.007)
        @test iszero(cmd.values[1]) && iszero(cmd.velocities[1])
        @test cmd.values[3][1] ≈ 0.007
        @test cmd.values[4][1] ≈ 0.017 + 0.015 / sqrt(2)
        @test cmd.values[5][1] ≈ 0.015 - 0.007
        @test all(iszero, last.(cmd.values))
        @test all(iszero, base.values) && all(iszero, base.velocities)
        function displacement(t)
            u = min(t / 15.2, 1.0)
            phase = 2pi * t / 7.6
            return (3u^4 - 8u^3 + 6u^2) * (0.015sin(phase) + 0.017sin(2phase) + 0.007cos(2phase))
        end
        for (i, t) in enumerate(times)
            fd = (displacement(t + 1e-5) - displacement(t - 1e-5)) / 2e-5
            @test cmd.velocities[i][1] ≈ fd atol=1e-10
        end
    end
    @test trajectory_state(output, delay / 2) == (rest, rest, rest)
    @test target_stokes_gauge(input, merge(case, (; wave_height = 0.0))) === input
    @test target_stokes_gauge(input, merge(case, (; piston_x = 0.0))) === input
    for t in (0.0, 0.12, 0.38, 0.60, 0.90)
        for (a, b) in zip(trajectory_state(output, t + delay), trajectory_state(input, t))
            @test a ≈ b atol=1e-12
        end
    end
end
