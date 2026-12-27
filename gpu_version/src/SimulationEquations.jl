module SimulationEquations

export EquationOfState, EquationOfStateGamma7, InverseEquationOfStateGamma7, Pressure!, particle_pressure, DensityEpsi!, LimitDensityAtBoundary!, ConstructGravitySVector, InverseHydrostaticEquationOfState, TaylorInverseHydrostaticEquationOfState, Estimate7thRoot, taylor_root7_minus_one

using StaticArrays
using FastPow
using ..SimulationGeometry: is_wall, is_pressure_boundary
using ..SimulationMetaDataConfiguration: NoMDBC, ClonedPressureBoundary

@inline function EquationOfStateGamma7(ρ,c₀,ρ₀,ρ₀⁻¹=inv(ρ₀),p_bg=zero(ρ))
    p = @fastpow ((c₀^2*ρ₀)/7) * ((ρ*ρ₀⁻¹)^7 - 1)
    return iszero(p_bg) ? p : p + p_bg
end

@inline function particle_pressure(ρ, type, c₀, ρ₀, boundary_mode = NoMDBC(), ρ₀⁻¹ = inv(ρ₀), p_bg = zero(ρ))
    return EquationOfStateGamma7(ρ, c₀, ρ₀, ρ₀⁻¹, p_bg)
end

# Equation of State in Weakly-Compressible SPH
function EquationOfState(ρ,c₀,γ,ρ₀,p_bg=zero(ρ))
    p = ((c₀^2*ρ₀)/γ) * ((ρ/ρ₀)^γ - 1)
    return iszero(p_bg) ? p : p + p_bg
end

@inline function Pressure!(Press, Density, SimulationConstants)
    (; c₀, γ, ρ₀, BackgroundPressure) = SimulationConstants
    ρ₀⁻¹ = inv(ρ₀)
    @inbounds for i ∈ eachindex(Press,Density)
        # Press[i] = EquationOfState(Density[i],c₀,γ,ρ₀)
        Press[i] = EquationOfStateGamma7(Density[i],c₀,ρ₀,ρ₀⁻¹,BackgroundPressure)
    end
end

# This is to handle the special factor multiplied on density in the time stepping procedure, when
# using symplectic time stepping
@inline function DensityEpsi!(Density, dρdtIₙ⁺,ρₙ⁺,Δt)
    @inbounds for i in eachindex(Density)
        epsi = - (dρdtIₙ⁺[i] / ρₙ⁺[i]) * Δt
        Density[i] *= (2 - epsi) / (2 + epsi)
    end
end

# This version of the function using !Bool(MotionLimiter) instead of BoundaryBool
@inline function LimitDensityAtBoundary!(Density,ρ₀, MotionLimiter)
    @inbounds for i in eachindex(Density)
        if (Density[i] < ρ₀) * !Bool(MotionLimiter[i])
            Density[i] = ρ₀
        end
    end
end

@inline function ConstructGravitySVector(_::SVector{N, T}, value) where {N, T}
    return SVector{N, T}(ntuple(i -> i == N ? value : 0, N))
end

#https://discourse.julialang.org/t/can-this-be-written-even-faster-cpu/109924/28
# Magic constants for the initial guess of x^(1/7): roughly (6/7) of the
# exponent bias expressed in the bit pattern of the float type.
@inline _root7_magic(::Type{Float64}) = 0x36cd000000000000
@inline _root7_magic(::Type{Float32}) = 0x36680000

@inline function Estimate7thRoot(x::Float32)
    # initial guess based on fast inverse sqrt trick but adjusted to compute x^(1/7)
    t = copysign(reinterpret(Float32, _root7_magic(Float32) + reinterpret(UInt32, abs(x)) ÷ UInt32(7)), x)
    @fastmath for _ in 1:2
        # newton's method for t^3 - x/t^4 = 0
        t2 = t*t
        t3 = t2*t
        t4 = t2*t2
        xot4 = x/t4
        t = t - t*(t3 - xot4)/(4*t3 + 3*xot4)
    end
    t
end
@inline function Estimate7thRoot(x::Float64)
    t = copysign(reinterpret(Float64, _root7_magic(Float64) + reinterpret(UInt64, abs(x)) ÷ UInt64(7)), x)
    for _ in 1:2
        t2 = t*t
        t3 = t2*t
        t4 = t2*t2
        xot4 = x/t4
        t = t - t*(t3 - xot4)/(4*t3 + 3*xot4)
    end
    t
end
@inline InverseHydrostaticEquationOfState(ρ₀, P, invCb) = ρ₀ * ( Estimate7thRoot( 1 + (P * invCb)) - 1)

# Estimate7thRoot reaches Float32 machine precision in 2 Newton steps; Float64
# needs one refinement step so EOS inversion round-trips to full precision.
@inline _exact_7th_root(x::Float32) = Estimate7thRoot(x)
@inline function _exact_7th_root(x::Float64)
    t = Estimate7thRoot(x)
    t2 = t * t
    t3 = t2 * t
    t4 = t2 * t2
    xot4 = x / t4
    return t - t * (t3 - xot4) / (4 * t3 + 3 * xot4)
end

# Invert Tait γ=7 EOS P = Cb * ((ρ/ρ₀)^7 - 1) to `(ρ, P_clamped)`, guarding
# P > -Cb so 1 + P/Cb stays strictly positive before taking the 7th root.
# Floor x_min = 1e-7 keeps ρ >= 0.1*ρ₀ and P >= -0.9999999*Cb (finite 1/ρ² and
# representable in Float32 and Float64) while keeping ρ and P consistent.
@inline function inverse_equation_of_state_gamma7_clamped(P, c₀, ρ₀)
    T = promote_type(typeof(P), typeof(c₀), typeof(ρ₀))
    p = T(P)
    c = T(c₀)
    r0 = T(ρ₀)
    Cb = (c^2 * r0) / T(7)
    invCb = inv(Cb)
    x_min = T(1e-7)
    x = one(T) + p * invCb
    if !(x > x_min)
        x = x_min
        p = -Cb * (one(T) - x_min)
    end
    return r0 * _exact_7th_root(x), p
end

@inline function InverseEquationOfStateGamma7(P, c₀, ρ₀, p_bg = zero(P))
    gauge = iszero(p_bg) ? P : P - p_bg
    return first(inverse_equation_of_state_gamma7_clamped(gauge, c₀, ρ₀))
end

# Horner degree-3 Taylor expansion of (1 + u)^(1/7) - 1 around u = 0:
# u * (1/7 + u * (-3/49 + u * (13/343))).
# 4th-order remainder is -(65/2401)*u^4 (~0.0271*u^4): < 3e-10 for |u| <= 0.01
# and ~1.7e-7 at |u| = 0.05, using 3 FMAs, 0 SFUs, and 0 divisions.
@inline function taylor_root7_minus_one(u::T) where {T <: AbstractFloat}
    return u * muladd(u, muladd(u, T(13 / 343), T(-3 / 49)), T(1 / 7))
end

@inline function TaylorInverseHydrostaticEquationOfState(ρ₀, P, invCb)
    u = P * invCb
    T = typeof(u)
    if abs(u) <= T(0.05)
        return ρ₀ * taylor_root7_minus_one(u)
    end
    return ρ₀ * (Estimate7thRoot(one(T) + u) - one(T))
end

end
