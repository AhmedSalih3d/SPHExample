module TimeStepping

export Δt

using LinearAlgebra

"""
    Δt(Position, Velocity, Acceleration, SimulationConstants, SPHKernel)

Calculates the adaptive time step for the simulation based on Courant-Friedrichs-Lewy (CFL),
viscous, and force-based criteria.

# Arguments
- `Position`: Vector of position vectors for each particle.
- `Velocity`: Vector of velocity vectors for each particle.
- `Acceleration`: Vector of acceleration vectors for each particle.
- `SimulationConstants`: Struct containing simulation parameters like `c₀` (speed of sound) and `CFL` number.
- `SPHKernel`: Struct containing kernel parameters like `h` (smoothing length) and `η²`.

# Returns
- The calculated time step `dt`.
"""
function Δt(Position, Velocity, Acceleration, SimulationConstants, SPHKernel)
    (; c₀, CFL) = SimulationConstants
    (; h, η²) = SPHKernel

    T = typeof(float(h))
    visc = zero(T)
    max_a2 = zero(T)
    @inbounds for i in eachindex(Position, Velocity, Acceleration)
        r = Position[i]
        v = Velocity[i]
        a = Acceleration[i]
        v_term = abs(h * dot(v, r) / (dot(r, r) + η²))
        v_term > visc && (visc = v_term)
        a2 = dot(a, a)
        a2 > max_a2 && (max_a2 = a2)
    end

    # Force-based timestep constraint
    dt1 = max_a2 > zero(T) ? sqrt(h / sqrt(max_a2)) : T(Inf)

    # Courant-like speed of sound condition
    dt2 = h / (c₀ + visc)

    # Final timestep is the minimum of the two, scaled by the CFL number
    dt = CFL * min(dt1, dt2)

    return dt
end

end