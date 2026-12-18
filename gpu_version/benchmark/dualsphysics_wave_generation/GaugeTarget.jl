# Fixed-period, zero-discharge dispersion from the Fenton coefficients in wave_metrics.py.
function closed_tank_wavenumber(case)
    omega = 2pi / case.wave_period
    k = 2pi / case.wavelength
    for _ in 1:30
        kd = k * case.depth
        s = sech(2kd)
        c0 = sqrt(tanh(kd))
        c2 = c0 * (2 + 7s^2) / (4 * (1 - s)^2)
        c4 = c0 * (4 + 32s - 116s^2 - 400s^3 - 71s^4 + 146s^5) / (32 * (1 - s)^5)
        d2 = -1 / (2kd * c0)
        d4 = (2 + 4s + s^2 + 2s^3) / (8kd * c0 * (1 - s)^3)
        epsilon = k * case.wave_height / 2
        speed = c0 + epsilon^2 * (c2 + d2) + epsilon^4 * (c4 + d4)
        next_k = omega^2 / (case.g * speed^2)
        abs(next_k - k) <= 1e-13 * k && return next_k
        k = next_k
    end
    error("Closed-tank dispersion did not converge")
end

function target_stokes_gauge(traj::SampledTrajectory, case)
    # Match the carrier at x = 0 by delaying the entire ramped command.
    distance = -case.piston_x
    delay = (2pi / case.wavelength - closed_tank_wavenumber(case)) * distance * case.wave_period / (2pi)
    abs(delay) < 1e-12 && return traj
    delay > 0 || error("Gauge targeting requires a positive piston delay")
    iszero(first(traj.times)) && iszero(first(traj.velocities)) ||
        error("Gauge targeting requires a piston starting at rest at t = 0")
    @printf("Stokes II target at x = 0 m, piston delay %.8f s\n", delay)
    times = [0.0; traj.times .+ delay]
    values = vcat([first(traj.values)], traj.values)
    velocities = traj.cubic ? vcat([zero(first(traj.velocities))], traj.velocities) : nothing
    return SampledTrajectory(times, values; velocities)
end

# Full recorded-piston case only. Coefficients are displacement increments in metres.
function trim_piston(traj::SampledTrajectory, case; fundamental, second_sine, second_cosine)
    omega = 2pi / case.wave_period
    ramp_time = 2 * case.wave_period
    positions = copy(traj.values)
    velocities = copy(traj.velocities)
    for (i, t) in enumerate(traj.times)
        u = min(1.0, t / ramp_time)
        ramp = (3u^2 - 8u + 6) * u^2
        dr = 12u * (u - 1)^2 / ramp_time
        s, c = sincos(omega * t)
        s2, c2 = sincos(2omega * t)
        x = fundamental * s + second_sine * s2 + second_cosine * c2
        v = omega * (fundamental * c + 2 * second_sine * c2 - 2 * second_cosine * s2)
        positions[i] += SVector(ramp * x, 0.0)
        velocities[i] += SVector(ramp * v + dr * x, 0.0)
    end
    return SampledTrajectory(traj.times, positions; velocities)
end
