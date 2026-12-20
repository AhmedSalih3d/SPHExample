module SPHDensityDiffusionModels

using StaticArrays, LinearAlgebra
using ..SimulationEquations
#---------------------------------------------------------------
# Exported
#---------------------------------------------------------------
export  SPHDensityDiffusion, 
        ZeroDensityDiffusion, 
        ZeroGravityLinearDensityDiffusion,
        LinearDensityDiffusion,
        ComplexDensityDiffusion,
        TaylorComplexDensityDiffusion,
        compute_density_diffusion


#---------------------------------------------------------------
# Abstract supertype
#---------------------------------------------------------------
abstract type SPHDensityDiffusion end

@inline compute_density_diffusion(
        model::SPHDensityDiffusion, SimKernel, SimConstants, SimParticles,
        xᵢⱼ, ∇ᵢWᵢⱼ, d², i, j, MotionLimiter, invdᵢⱼ²η²) =
    compute_density_diffusion(model, SimKernel, SimConstants, SimParticles,
                              xᵢⱼ, ∇ᵢWᵢⱼ, d², i, j, MotionLimiter)

#---------------------------------------------------------------
# 1) ZeroDensityDiffusion(): ignore all diffusion
#---------------------------------------------------------------
"""
        ZeroDensityDiffusion()
A model that always returns zero(). No extra density diffusion
and ignores all other parameters.
"""
struct ZeroDensityDiffusion <: SPHDensityDiffusion end

@inline function compute_density_diffusion(
        ::ZeroDensityDiffusion,
        SimKernel,
        SimConstants,
        SimParticles,
        xᵢⱼ,
        ∇ᵢWᵢⱼ,
        d²,
        i,
        j,
        MotionLimiter,
        invdᵢⱼ²η² = one(eltype(xᵢⱼ)) / (d² + SimKernel.η²)
)
        return zero(xᵢⱼ), zero(xᵢⱼ)
end

#---------------------------------------------------------------
# 2) ZeroGravityLinearDensityDiffusion(): 
#---------------------------------------------------------------
"""
A linear density diffusion approach, but there is no hydrostatic 
term, and we skip ρᵢⱼᴴ enitrely.
"""
struct ZeroGravityLinearDensityDiffusion <: SPHDensityDiffusion end

@inline function compute_density_diffusion(
        ::ZeroGravityLinearDensityDiffusion,
        SimKernel,
        SimConstants,
        SimParticles,
        xᵢⱼ,
        ∇ᵢWᵢⱼ,
        d²,
        i,
        j,
        MotionLimiter,
        invdᵢⱼ²η² = one(eltype(SimParticles.Density)) / (d² + SimKernel.η²)
)

        (; ρ₀, m₀, c₀, δᵩ, Cb, Cb⁻¹, γ) = SimConstants
        (; h) = SimKernel

        ρᵢ  = SimParticles.Density[i]
        ρⱼ  = SimParticles.Density[j]

        # g == 0 => skip any hydrostatic parts

        ρⱼᵢ = ρⱼ - ρᵢ
        ψᵢⱼ = 2 * ρⱼᵢ * (-xᵢⱼ) * invdᵢⱼ²η²

        Dᵢ  = δᵩ * h * c₀ * (m₀/ρⱼ) * dot(ψᵢⱼ, ∇ᵢWᵢⱼ)
        Dⱼ  = -Dᵢ


        return Dᵢ, Dⱼ
end

#---------------------------------------------------------------
# 3) LinearDensityDiffusion(): Linear approach, uses gravity from
# SimConstants.g
#---------------------------------------------------------------
"""
        LinearDensityDiffusion()

Uses a linear relationship for the hydrostatic correction.
"""
struct LinearDensityDiffusion <: SPHDensityDiffusion end

@inline function compute_density_diffusion(
        ::LinearDensityDiffusion,
        SimKernel,
        SimConstants,
        SimParticles,
        xᵢⱼ,
        ∇ᵢWᵢⱼ,
        d²,
        i,
        j,
        MotionLimiter,
        invdᵢⱼ²η² = one(eltype(SimParticles.Density)) / (d² + SimKernel.η²)
)

        (; ρ₀, m₀, c₀, δᵩ, Cb, Cb⁻¹, γ, g) = SimConstants
        (; h) = SimKernel

        Linear_ρ_factor = (1/(Cb*γ))*ρ₀

        ρᵢ  = SimParticles.Density[i]
        ρⱼ  = SimParticles.Density[j]

        Pᵢⱼᴴ  = ρ₀ * (-g) * -xᵢⱼ[end]
        ρᵢⱼᴴ  = Pᵢⱼᴴ * Linear_ρ_factor

        ρⱼᵢ = ρⱼ - ρᵢ
        ψᵢⱼ = 2 * (ρⱼᵢ - ρᵢⱼᴴ)  * (-xᵢⱼ) * invdᵢⱼ²η²

        MLcond = MotionLimiter[i] * MotionLimiter[j]

        Dᵢ  = δᵩ * h * c₀ * (m₀/ρⱼ) * dot(ψᵢⱼ, ∇ᵢWᵢⱼ) * MLcond
        Dⱼ  = -Dᵢ

        return Dᵢ, Dⱼ
end

#---------------------------------------------------------------
# 3) LinearDensityDiffusion(): Linear approach, uses gravity from
# SimConstants.g
#---------------------------------------------------------------
"""
        ComplexDensityDiffusion()

Uses a 'complex' relationship for the hydrostatic correction. In essence the inverse
hydrostatic equation of state.
"""
struct ComplexDensityDiffusion <: SPHDensityDiffusion end

"""
        TaylorComplexDensityDiffusion()

Fast 7th-root polynomial variant of `ComplexDensityDiffusion` using the
Horner degree-3 Taylor expansion of `(1 + u)^(1/7) - 1` for `|u| <= 0.05`,
falling back to `Estimate7thRoot` outside that range.
"""
struct TaylorComplexDensityDiffusion <: SPHDensityDiffusion end

@inline function compute_density_diffusion(
        model::Union{ComplexDensityDiffusion, TaylorComplexDensityDiffusion},
        SimKernel,
        SimConstants,
        SimParticles,
        xᵢⱼ,
        ∇ᵢWᵢⱼ,
        d²,
        i,
        j,
        MotionLimiter,
        invdᵢⱼ²η² = one(eltype(SimParticles.Density)) / (d² + SimKernel.η²)
)

        (; ρ₀, m₀, c₀, δᵩ, Cb, Cb⁻¹, γ, g) = SimConstants
        (; h) = SimKernel

        ρᵢ  = SimParticles.Density[i]
        ρⱼ  = SimParticles.Density[j]

        # In theory these two equations are not completely symmetric.
        # In practice it is 'good' enough and saves a lot of time to
        # not do it the mathematically correct way.
        Pᵢⱼᴴ  = ρ₀ * (-g) * -xᵢⱼ[end]
        ρᵢⱼᴴ  = model isa TaylorComplexDensityDiffusion ?
            TaylorInverseHydrostaticEquationOfState(ρ₀, Pᵢⱼᴴ, Cb⁻¹) :
            InverseHydrostaticEquationOfState(ρ₀, Pᵢⱼᴴ, Cb⁻¹)
        # ρᵢⱼᴴ = ρ₀ * ( Estimate7thRoot( 1 + (Pᵢⱼᴴ * Cb⁻¹)) - 1)
        # ρⱼᵢᴴ  = InverseHydrostaticEquationOfState(ρ₀, Pⱼᵢᴴ, Cb⁻¹)

        ρⱼᵢ = ρⱼ - ρᵢ
        ψᵢⱼ = 2 * (ρⱼᵢ - ρᵢⱼᴴ)  * (-xᵢⱼ) * invdᵢⱼ²η²

        MLcond = MotionLimiter[i] * MotionLimiter[j]

        Dᵢ  = δᵩ * h * c₀ * (m₀/ρⱼ) * dot(ψᵢⱼ, ∇ᵢWᵢⱼ) * MLcond
        Dⱼ  = -Dᵢ

        return Dᵢ, Dⱼ
end

end #module SPHDensityDiffusionModels