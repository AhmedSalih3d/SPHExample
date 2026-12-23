# Exact start-up flow between two plates at y = -H/2 and y = H/2, for fluid initially at rest.
# Times are t* = nu t / H^2, velocities are divided by U, and friction is the wall shear stress divided by rho nu U / H.
#   :poiseuille  body acceleration 8 nu U / H^2, so U is the final speed on the centreline
#   :couette     the upper plate moves with speed U
# In these units neither solution depends on the Reynolds number.
const CHANNEL_TERMS = 400

function exact_velocity(flow::Symbol, eta, t)
    0 <= eta <= 1 || throw(ArgumentError("eta = y / H + 1/2 must lie between 0 and 1"))
    t >= 0 || throw(ArgumentError("time must be nonnegative"))
    t == 0 && return flow === :couette && eta == 1 ? 1.0 : 0.0
    flow === :poiseuille && return 4eta * (1 - eta) - 32 / pi^3 * sum(sinpi(n * eta) * exp(-(n * pi)^2 * t) / n^3 for n in 1:2:2CHANNEL_TERMS)
    flow === :couette && return eta + 2 / pi * sum((-1)^n * sinpi(n * eta) * exp(-(n * pi)^2 * t) / n for n in 1:CHANNEL_TERMS)
    throw(ArgumentError("flow must be :poiseuille or :couette"))
end

"Friction on the lower plate and the drag resisting the flow or the moving plate at the upper one."
function exact_friction(flow::Symbol, t)
    t > 0 || throw(ArgumentError("friction needs t > 0"))
    if flow === :poiseuille
        f = 4 - 32 / pi^2 * sum(exp(-(n * pi)^2 * t) / n^2 for n in 1:2:2CHANNEL_TERMS)
        return (; lower = f, upper = f)
    end
    flow === :couette || throw(ArgumentError("flow must be :poiseuille or :couette"))
    decay(n) = exp(-(n * pi)^2 * t)
    return (; lower = 1 + 2sum((-1)^n * decay(n) for n in 1:CHANNEL_TERMS), upper = 1 + 2sum(decay, 1:CHANNEL_TERMS))
end
