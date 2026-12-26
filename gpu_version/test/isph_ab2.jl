using Test
using SPHExampleGPU
using StaticArrays

const isph_ab2_acceleration = SPHExampleGPU.SPHCellList._isph_ab2_acceleration

# Manufactured problems dv/dt = a(t) with known v(t). Every component has a
# non-zero da/dt at t = 0, so the startup Euler step contributes a visible error.
ab2_acceleration_3d(t) = SVector(cos(t + 0.3), -2.0 * sin(2.0 * t + 0.7), exp(-t))
ab2_velocity_3d(t) = SVector(sin(t + 0.3), cos(2.0 * t + 0.7), -exp(-t))

ab2_acceleration_2d(t) = SVector(3.0 * t^2 - 1.5 * exp(0.5 * t), 1.0 / (1.0 + t)^2)
ab2_velocity_2d(t) = SVector(t^3 - 3.0 * exp(0.5 * t), -1.0 / (1.0 + t))

# Cyclic unequal step weights with unit mean; adjacent ratios range from 0.4 to 2.5.
const AB2_STEP_WEIGHTS = (1.3, 0.6, 1.5, 0.8, 0.5, 1.25, 1.45, 0.6)

function ab2_time_steps(final_time, step_count)
    @assert step_count % length(AB2_STEP_WEIGHTS) == 0
    mean_step = final_time / step_count
    return [mean_step * AB2_STEP_WEIGHTS[mod1(step, length(AB2_STEP_WEIGHTS))] for step in 1:step_count]
end

function ab2_integration_error(acceleration, velocity, final_time, step_count)
    time = 0.0
    numerical_velocity = velocity(time)
    previous_acceleration = zero(numerical_velocity)
    previous_dt = 0.0
    for dt in ab2_time_steps(final_time, step_count)
        current_acceleration = acceleration(time)
        effective_acceleration = isph_ab2_acceleration(current_acceleration, previous_acceleration, dt, previous_dt)
        numerical_velocity += dt * effective_acceleration
        previous_acceleration = current_acceleration
        previous_dt = dt
        time += dt
    end
    @test time ≈ final_time
    return maximum(abs, numerical_velocity - velocity(final_time))
end

observed_orders(errors) = [log2(errors[level] / errors[level + 1]) for level in 1:(length(errors) - 1)]

@testset "ISPH variable-step AB2 acceleration" begin
    @testset "startup falls back to Euler" begin
        current = SVector(1.25, -2.5, 0.75)
        previous = SVector(-4.0, 3.0, 9.0)
        @test isph_ab2_acceleration(current, previous, 0.01, 0.0) ≈ current
    end

    @testset "equal steps recover classical AB2" begin
        current = SVector(1.25, -2.5, 0.75)
        previous = SVector(-4.0, 3.0, 9.0)
        @test isph_ab2_acceleration(current, previous, 0.02, 0.02) ≈ 1.5 * current - 0.5 * previous
    end

    @testset "unequal steps extrapolate to the step midpoint" begin
        # AB2 is exact for accelerations that are linear in time.
        intercept = SVector(0.4, -1.1, 2.3)
        slope = SVector(-3.0, 0.7, 1.9)
        linear_acceleration(t) = intercept + slope * t
        time = 0.37
        for (dt, previous_dt) in ((0.01, 0.025), (0.03, 0.012), (0.02, 0.02), (0.005, 0.0125))
            effective = isph_ab2_acceleration(linear_acceleration(time), linear_acceleration(time - previous_dt), dt, previous_dt)
            @test effective ≈ linear_acceleration(time + 0.5 * dt) rtol = 1e-12
        end
    end

    @testset "second-order convergence including startup" begin
        step_counts = (64, 128, 256, 512, 1024)
        for (acceleration, velocity, final_time) in (
            (ab2_acceleration_3d, ab2_velocity_3d, 1.5),
            (ab2_acceleration_2d, ab2_velocity_2d, 1.0),
        )
            errors = [ab2_integration_error(acceleration, velocity, final_time, step_count) for step_count in step_counts]
            orders = observed_orders(errors)
            @test all(error -> isfinite(error) && error > 0, errors)
            @test issorted(errors; rev = true)
            @test all(order -> 1.8 < order < 2.2, orders)
            @test isapprox(orders[end], 2.0; atol = 0.1)
        end
    end

    @testset "startup-only integration is first order" begin
        # Guards the convergence test: plain Euler on the same grid must not look second order.
        function euler_error(step_count)
            time = 0.0
            numerical_velocity = ab2_velocity_3d(time)
            for dt in ab2_time_steps(1.5, step_count)
                numerical_velocity += dt * isph_ab2_acceleration(ab2_acceleration_3d(time), ab2_acceleration_3d(time), dt, 0.0)
                time += dt
            end
            return maximum(abs, numerical_velocity - ab2_velocity_3d(1.5))
        end
        orders = observed_orders([euler_error(step_count) for step_count in (256, 512, 1024)])
        @test all(order -> 0.8 < order < 1.2, orders)
    end
end
