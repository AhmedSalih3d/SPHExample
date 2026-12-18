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
