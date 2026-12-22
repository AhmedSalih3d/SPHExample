module SPHDensityDiffusionModels

using StaticArrays, LinearAlgebra
using ..SimulationEquations
using ..SimulationGeometry: Fluid
#---------------------------------------------------------------
# Exported
#---------------------------------------------------------------
export  SPHDensityDiffusion, 
        ZeroDensityDiffusion, 
        ZeroGravityLinearDensityDiffusion,
        LinearDensityDiffusion,
        ComplexDensityDiffusion,
        TaylorComplexDensityDiffusion,
        FourtakasDensityDiffusion,
        TaylorFourtakasDensityDiffusion,
        AntuonoDensityDiffusion,
        AbstractFourtakasDiffusion,
        AbstractComplexDiffusion,
        compute_density_diffusion


#---------------------------------------------------------------
# Abstract supertype
#---------------------------------------------------------------
abstract type SPHDensityDiffusion end

"""
    compute_density_diffusion(model, SimKernel, SimConstants, SimParticles,
                              xᵢⱼ, ∇ᵢWᵢⱼ, d², ρᵢ, ρⱼ, ρᵢ⁻¹, ρⱼ⁻¹, i, j, ParticleType)

Density diffusion contribution of the pair `(i, j)` for the selected `model`.
Returns `(Dᵢ, Dⱼ)`.

The interaction kernel supplies the densities of the state being evaluated
(the predictor density during the corrector loop) and their precomputed
reciprocals, so models neither reload nor divide by density. Same signature
as the CPU package. `SimParticles` is a NamedTuple of the evaluated state's
device arrays for custom models; the built in models only read
`ParticleType`.
"""
function compute_density_diffusion end

Base.@propagate_inbounds compute_density_diffusion(
        model::SPHDensityDiffusion, SimKernel, SimConstants, SimParticles,
        xᵢⱼ, ∇ᵢWᵢⱼ, d², ρᵢ, ρⱼ, ρᵢ⁻¹, ρⱼ⁻¹, i, j, ParticleType, invdᵢⱼ²η²) =
    compute_density_diffusion(model, SimKernel, SimConstants, SimParticles,
                              xᵢⱼ, ∇ᵢWᵢⱼ, d², ρᵢ, ρⱼ, ρᵢ⁻¹, ρⱼ⁻¹, i, j, ParticleType)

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
        ρᵢ,
        ρⱼ,
        ρᵢ⁻¹,
        ρⱼ⁻¹,
        i,
        j,
        ParticleType,
        invdᵢⱼ²η² = one(eltype(ρᵢ)) / (d² + SimKernel.η²)
)
        return zero(d²), zero(d²)
end

#---------------------------------------------------------------
# 2) ZeroGravityLinearDensityDiffusion(): 
#---------------------------------------------------------------
"""
A linear density diffusion approach, but there is no hydrostatic 
term, and we skip ρᵢⱼᴴ enitrely.
"""
struct ZeroGravityLinearDensityDiffusion <: SPHDensityDiffusion end

@inline linear_density_difference(::ZeroGravityLinearDensityDiffusion, constants, x, ρᵢ, ρⱼ) = ρⱼ - ρᵢ

@inline function compute_density_diffusion(
        ::ZeroGravityLinearDensityDiffusion,
        SimKernel,
        SimConstants,
        SimParticles,
        xᵢⱼ,
        ∇ᵢWᵢⱼ,
        d²,
        ρᵢ,
        ρⱼ,
        ρᵢ⁻¹,
        ρⱼ⁻¹,
        i,
        j,
        ParticleType,
        invdᵢⱼ²η² = one(eltype(ρᵢ)) / (d² + SimKernel.η²)
)

        (; ρ₀, m₀, c₀, δᵩ, Cb, Cb⁻¹, γ) = SimConstants
        (; h) = SimKernel

        # g == 0 => skip any hydrostatic parts

        difference = linear_density_difference(ZeroGravityLinearDensityDiffusion(), SimConstants, xᵢⱼ, ρᵢ, ρⱼ)
        ψᵢⱼ = (-2 * difference) * xᵢⱼ * invdᵢⱼ²η²

        Dᵢ  = δᵩ * h * c₀ * (m₀ * ρⱼ⁻¹) * dot(ψᵢⱼ, ∇ᵢWᵢⱼ)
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

@inline function linear_density_difference(::LinearDensityDiffusion, constants, x, ρᵢ, ρⱼ)
    (; Cb, γ, ρ₀, g) = constants
    factor = (1 / (Cb * γ)) * ρ₀
    pressure = ρ₀ * (-g) * -x[end]
    hydrostatic = pressure * factor
    return (ρⱼ - ρᵢ) - hydrostatic
end

Base.@propagate_inbounds linear_diffusion_fluid_pair(types, i, j) =
    (types[i] == Fluid) & (types[j] == Fluid)
@inline linear_diffusion_fluid_pair(both_fluid::Bool, i, j) = both_fluid

# Propagate the gather loop's checked index range without disabling standalone bounds checks.
Base.@propagate_inbounds function compute_density_diffusion(
        ::LinearDensityDiffusion,
        SimKernel,
        SimConstants,
        SimParticles,
        xᵢⱼ,
        ∇ᵢWᵢⱼ,
        d²,
        ρᵢ,
        ρⱼ,
        ρᵢ⁻¹,
        ρⱼ⁻¹,
        i,
        j,
        ParticleType,
        invdᵢⱼ²η² = one(eltype(ρᵢ)) / (d² + SimKernel.η²)
)

        (; ρ₀, m₀, c₀, δᵩ, Cb, Cb⁻¹, γ, g) = SimConstants
        (; h) = SimKernel

        difference = linear_density_difference(LinearDensityDiffusion(), SimConstants, xᵢⱼ, ρᵢ, ρⱼ)
        ψᵢⱼ = (-2 * difference) * xᵢⱼ * invdᵢⱼ²η²

        # The term only acts between two fluid particles. Gate it with a select
        # rather than an early `return` at the top of the function: measured on an
        # RTX A1000 (Float32, 9 interleaved rounds) the CPU style early exit was
        # within +-2% of the old MotionLimiter multiply on every case, because the
        # branch diverges inside the pair loop for fluid particles with boundary
        # neighbours, while the select made the pair kernel 4-10% faster in 3D and
        # was neutral in 2D. See gpu_version/README.md.
        both_fluid = linear_diffusion_fluid_pair(ParticleType, i, j)

        Dᵢ  = both_fluid ? δᵩ * h * c₀ * (m₀ * ρⱼ⁻¹) * dot(ψᵢⱼ, ∇ᵢWᵢⱼ) : zero(d²)
        Dⱼ  = -Dᵢ

        return Dᵢ, Dⱼ
end

"""
    radial_density_diffusion(model, kernel, constants, x, d², ρᵢ, ρⱼ, ρᵢ⁻¹, ρⱼ⁻¹, i, j, types, factor, inverse_distance)

Scalar diffusion using the symmetric reciprocal-density weight
`(ρᵢ⁻¹ + ρⱼ⁻¹) / 2`. Swapping particle roles reverses the returned pair
contributions. This symmetrizes the reference linear diffusion operator;
it is not only a reassociation of its floating-point arithmetic.
"""
@inline function radial_density_diffusion(::ZeroDensityDiffusion, kernel, constants,
                                         x, d², ρᵢ, ρⱼ, ρᵢ⁻¹, ρⱼ⁻¹, i, j, types, factor, inverse_distance)
    return zero(d²), zero(d²)
end

@inline _neg_radial_linear_diff(::ZeroGravityLinearDensityDiffusion, constants, x, ρᵢ, ρⱼ) = ρᵢ - ρⱼ

@inline function _neg_radial_linear_diff(::LinearDensityDiffusion, constants, x, ρᵢ, ρⱼ)
    hydro_coeff = ((constants.ρ₀ * constants.ρ₀) * constants.g) * (constants.Cb⁻¹ * constants.γ⁻¹)
    return muladd(hydro_coeff, x[end], ρᵢ) - ρⱼ
end

# The gather loop checks pair indices; carry that guarantee through the type reads.
# Standalone calls retain their normal bounds checks.
Base.@propagate_inbounds function radial_density_diffusion(model::Union{LinearDensityDiffusion, ZeroGravityLinearDensityDiffusion},
                                         kernel, constants, x, d²::T, ρᵢ, ρⱼ, ρᵢ⁻¹, ρⱼ⁻¹, i, j,
                                         types, factor, inverse_distance, ::Val{UnitMass} = Val(false)) where {T, UnitMass}
    neg_diff = _neg_radial_linear_diff(model, constants, x, ρᵢ, ρⱼ)
    # Both vectors are multiples of x: psi dot grad(W) = -2 * difference * inv_d2 * factor * |x|^2,
    # and the symmetric 1/2 * (ρᵢ⁻¹ + ρⱼ⁻¹) factor cancels the factor of 2. Using
    # `-difference = (ρᵢ + hydro_coeff * x[end]) - ρⱼ` with positive `coeff` eliminates
    # inner-loop `neg.ftz.f32` instructions.
    coeff = UnitMass ? (constants.δᵩ * (kernel.h * constants.c₀)) :
                       ((constants.δᵩ * (kernel.h * constants.c₀)) * constants.m₀)
    value = coeff * ((neg_diff * inverse_distance) * (factor * d²) * (ρᵢ⁻¹ + ρⱼ⁻¹))
    enabled = !(model isa LinearDensityDiffusion) || linear_diffusion_fluid_pair(types, i, j)
    Dᵢ = enabled ? value : zero(T)
    return Dᵢ, -Dᵢ
end

@inline function radial_density_diffusion(::ZeroDensityDiffusion, kernel, constants,
                                         x, d², ρᵢ, ρⱼ, ρᵢ⁻¹, ρⱼ⁻¹, i, j, types, factor, inverse_distance, ::Val{UnitMass}) where {UnitMass}
    return zero(d²), zero(d²)
end

@inline function _reference_radial_linear_diff(::ZeroGravityLinearDensityDiffusion, constants, x, ρᵢ, ρⱼ)
    return ρⱼ - ρᵢ
end

@inline function _reference_radial_linear_diff(::LinearDensityDiffusion, constants, x, ρᵢ, ρⱼ)
    hydro_coeff = ((constants.ρ₀ * constants.ρ₀) * constants.g) * (constants.Cb⁻¹ * constants.γ⁻¹)
    return (ρⱼ - ρᵢ) - hydro_coeff * x[end]
end

@inline function reference_radial_density_diffusion(
        model::Union{LinearDensityDiffusion, ZeroGravityLinearDensityDiffusion},
        kernel, constants, x, d²::T, ρᵢ, ρⱼ, ρb⁻¹, radial_factor, inverse_distance,
        both_fluid::Bool, ::Val{UnitMass} = Val(false)) where {T, UnitMass}
    neg_diff = _neg_radial_linear_diff(model, constants, x, ρᵢ, ρⱼ)
    # Keep `T(2) * δᵩ` grouped so LLVM does not rewrite `2 * (a * b)` into
    # `fma(a, b, a * b)` inconsistently across `SphClip` specializations.
    coeff = UnitMass ? ((T(2) * constants.δᵩ) * (kernel.h * constants.c₀)) :
                       (((T(2) * constants.δᵩ) * (kernel.h * constants.c₀)) * constants.m₀)
    value = coeff * ((neg_diff * inverse_distance) * (radial_factor * d²) * ρb⁻¹)
    enabled = !(model isa LinearDensityDiffusion) || both_fluid
    return enabled ? value : zero(T)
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

Fast 7th-root polynomial variant of `ComplexDensityDiffusion`. Evaluates
`(1 + u)^(1/7) - 1` via Horner degree-3 Taylor expansion
`u * (1/7 + u * (-3/49 + u * (13/343)))` for `|u| <= 0.05` (3 FMAs, 0 SFUs,
0 divisions) and falls back to `Estimate7thRoot` for larger `|u|`.
"""
struct TaylorComplexDensityDiffusion <: SPHDensityDiffusion end

"""
    FourtakasDensityDiffusion(; full = false)

Target-oriented Fourtakas inner density diffusion (DualSPHysics DDT2).
The default GPU interaction pass suppresses the complete contribution when the target's support
contains a prescribed wall. `full = true` selects DDT3: fluid-fluid diffusion
remains active near walls, while wall pairs contribute no diffusion.
This differs from `ComplexDensityDiffusion`,
which retains the CPU reference's pair orientation and fluid-fluid terms
near walls. Existing diffusion models are unchanged.
"""
struct FourtakasDensityDiffusion <: SPHDensityDiffusion
    full::Bool
end
FourtakasDensityDiffusion(; full = false) = FourtakasDensityDiffusion(full)

"""
    TaylorFourtakasDensityDiffusion(; full = false)

Fast 7th-root polynomial variant of `FourtakasDensityDiffusion` (DualSPHysics
DDT2 when `full = false`, DDT3 when `full = true`). For `γ == 7` and
`|u| <= 0.05` (where `u = (ρ₀ * g * Cb⁻¹) * x[end]`), replaces
`pow(1 + u, 1/7) - 1` with the degree-3 Horner Taylor polynomial
`u * (1/7 + u * (-3/49 + u * (13/343)))` (3 FMAs, 0 SFUs, 0 divisions, and no
catastrophic cancellation near `u = 0`), falling back to `pow` / `pow_fast`
outside that range or for `γ != 7`.
"""
struct TaylorFourtakasDensityDiffusion <: SPHDensityDiffusion
    full::Bool
end
TaylorFourtakasDensityDiffusion(; full = false) = TaylorFourtakasDensityDiffusion(full)

const AbstractFourtakasDiffusion = Union{FourtakasDensityDiffusion, TaylorFourtakasDensityDiffusion}
const AbstractComplexDiffusion = Union{ComplexDensityDiffusion, TaylorComplexDensityDiffusion}

@inline function fourtakas_diffusion(kernel, constants, x, gradient, distance_squared, density_i, density_j, inverse_j, ::Val{Fast}=Val(false), inv_distance = one(density_i) / (distance_squared + kernel.η²)) where {Fast}
    base = muladd((constants.ρ₀ * constants.g) * constants.Cb⁻¹, x[end], one(density_i))
    root = Fast ? Base.FastMath.pow_fast(base, constants.γ⁻¹) : base^constants.γ⁻¹
    hydrostatic = constants.ρ₀ * root - constants.ρ₀
    coefficient = constants.δᵩ * kernel.H * constants.c₀ *
        ((density_j - density_i) - hydrostatic) * inv_distance
    return -coefficient * dot(x, gradient) * (constants.m₀ * inverse_j)
end

@inline function fourtakas_diffusion(::FourtakasDensityDiffusion, kernel, constants, x, gradient, distance_squared, density_i, density_j, inverse_j, ::Val{Fast}=Val(false), inv_distance = one(density_i) / (distance_squared + kernel.η²)) where {Fast}
    return fourtakas_diffusion(kernel, constants, x, gradient, distance_squared, density_i, density_j, inverse_j, Val(Fast), inv_distance)
end

@inline function fourtakas_diffusion(::FourtakasDensityDiffusion, kernel, constants, z::T, radial_factor::T, distance_squared::T, density_i::T, density_j::T, inverse_j::T, ::Val{Fast}=Val(false), inv_distance::T = one(T) / (distance_squared + kernel.η²)) where {T <: Real, Fast}
    base = muladd((constants.ρ₀ * constants.g) * constants.Cb⁻¹, z, one(T))
    root = Fast ? Base.FastMath.pow_fast(base, constants.γ⁻¹) : base^constants.γ⁻¹
    hydrostatic = constants.ρ₀ * root - constants.ρ₀
    coefficient = constants.δᵩ * kernel.H * constants.c₀ *
        ((density_j - density_i) - hydrostatic) * inv_distance
    return -coefficient * (radial_factor * distance_squared) * (constants.m₀ * inverse_j)
end

@inline function fourtakas_diffusion(::TaylorFourtakasDensityDiffusion, kernel, constants, x, gradient, distance_squared, density_i, density_j, inverse_j, ::Val{Fast}=Val(false), inv_distance = one(density_i) / (distance_squared + kernel.η²)) where {Fast}
    T = typeof(density_i)
    u = ((constants.ρ₀ * constants.g) * constants.Cb⁻¹) * x[end]
    hydrostatic = if constants.γ == T(7) && abs(u) <= T(0.05)
        constants.ρ₀ * taylor_root7_minus_one(u)
    else
        base = one(T) + u
        root = Fast ? Base.FastMath.pow_fast(base, constants.γ⁻¹) : base^constants.γ⁻¹
        constants.ρ₀ * root - constants.ρ₀
    end
    coefficient = constants.δᵩ * kernel.H * constants.c₀ *
        ((density_j - density_i) - hydrostatic) * inv_distance
    return -coefficient * dot(x, gradient) * (constants.m₀ * inverse_j)
end

@inline function fourtakas_diffusion(::TaylorFourtakasDensityDiffusion, kernel, constants, z::T, radial_factor::T, distance_squared::T, density_i::T, density_j::T, inverse_j::T, ::Val{Fast}=Val(false), inv_distance::T = one(T) / (distance_squared + kernel.η²)) where {T <: Real, Fast}
    u = ((constants.ρ₀ * constants.g) * constants.Cb⁻¹) * z
    hydrostatic = if constants.γ == T(7) && abs(u) <= T(0.05)
        constants.ρ₀ * taylor_root7_minus_one(u)
    else
        base = one(T) + u
        root = Fast ? Base.FastMath.pow_fast(base, constants.γ⁻¹) : base^constants.γ⁻¹
        constants.ρ₀ * root - constants.ρ₀
    end
    coefficient = constants.δᵩ * kernel.H * constants.c₀ *
        ((density_j - density_i) - hydrostatic) * inv_distance
    return -coefficient * (radial_factor * distance_squared) * (constants.m₀ * inverse_j)
end

Base.@propagate_inbounds function compute_density_diffusion(model::AbstractFourtakasDiffusion, kernel, constants, particles,
        x, gradient, distance_squared, density_i, density_j, inverse_i, inverse_j, i, j, types,
        inv_distance = one(density_i) / (distance_squared + kernel.η²))
    (types[i] == Fluid && types[j] == Fluid) || return zero(density_i), zero(density_j)
    first = fourtakas_diffusion(model, kernel, constants, x, gradient, distance_squared, density_i, density_j, inverse_j, Val(false), inv_distance)
    second = fourtakas_diffusion(model, kernel, constants, -x, -gradient, distance_squared, density_j, density_i, inverse_i, Val(false), inv_distance)
    return first, second
end

Base.@propagate_inbounds function compute_density_diffusion(
        model::AbstractComplexDiffusion,
        SimKernel,
        SimConstants,
        SimParticles,
        xᵢⱼ,
        ∇ᵢWᵢⱼ,
        d²,
        ρᵢ,
        ρⱼ,
        ρᵢ⁻¹,
        ρⱼ⁻¹,
        i,
        j,
        ParticleType,
        z = xᵢⱼ[end],
        invdᵢⱼ²η² = one(eltype(ρᵢ)) / (d² + SimKernel.η²)
)

        (; ρ₀, m₀, c₀, δᵩ, Cb, Cb⁻¹, γ, g) = SimConstants
        (; h) = SimKernel

        # In theory these two equations are not completely symmetric.
        # In practice it is 'good' enough and saves a lot of time to
        # not do it the mathematically correct way.
        Pᵢⱼᴴ  = ρ₀ * (-g) * -z
        ρᵢⱼᴴ  = model isa TaylorComplexDensityDiffusion ?
            TaylorInverseHydrostaticEquationOfState(ρ₀, Pᵢⱼᴴ, Cb⁻¹) :
            InverseHydrostaticEquationOfState(ρ₀, Pᵢⱼᴴ, Cb⁻¹)
        # ρᵢⱼᴴ = ρ₀ * ( Estimate7thRoot( 1 + (Pᵢⱼᴴ * Cb⁻¹)) - 1)
        # ρⱼᵢᴴ  = InverseHydrostaticEquationOfState(ρ₀, Pⱼᵢᴴ, Cb⁻¹)

        ρⱼᵢ = ρⱼ - ρᵢ
        ψᵢⱼ = 2 * (ρⱼᵢ - ρᵢⱼᴴ)  * (-xᵢⱼ) * invdᵢⱼ²η²

        # Same fluid-fluid select gate as `LinearDensityDiffusion`, see there.
        both_fluid = linear_diffusion_fluid_pair(ParticleType, i, j)

        Dᵢ  = both_fluid ? δᵩ * h * c₀ * (m₀ * ρⱼ⁻¹) * dot(ψᵢⱼ, ∇ᵢWᵢⱼ) : zero(d²)
        Dⱼ  = -Dᵢ

        return Dᵢ, Dⱼ
end

@inline function reference_radial_complex_diffusion(
        model::AbstractComplexDiffusion, kernel, constants, z::T, d²::T,
        ρa::T, ρb::T, ρb⁻¹::T, radial_factor::T, inverse_distance::T, both_fluid::Bool) where {T}
    (; ρ₀, m₀, c₀, δᵩ, Cb⁻¹, g) = constants
    Pᵢⱼᴴ = ρ₀ * (-g) * -z
    ρᵢⱼᴴ = model isa TaylorComplexDensityDiffusion ?
        TaylorInverseHydrostaticEquationOfState(ρ₀, Pᵢⱼᴴ, Cb⁻¹) :
        InverseHydrostaticEquationOfState(ρ₀, Pᵢⱼᴴ, Cb⁻¹)
    contraction = -(T(2) * ((ρb - ρa) - ρᵢⱼᴴ) * inverse_distance) * (radial_factor * d²)
    value = δᵩ * kernel.h * c₀ * (m₀ * ρb⁻¹) * contraction
    Dᵢ = both_fluid ? value : zero(T)
    return Dᵢ, -Dᵢ
end

#---------------------------------------------------------------
# Antuono et al. (2010, 2012) renormalized-gradient δ-SPH diffusion
#---------------------------------------------------------------
"""
    AntuonoDensityDiffusion(; frozen = false)

Antuono et al. (2010, 2012) renormalized-gradient δ-SPH density diffusion.
Uses the MLS-renormalized density gradient `⟨∇ρ⟩ᵢᴸ = Bᵢ⁻¹ ∑ⱼ (ρⱼ - ρᵢ) ∇ᵢWᵢⱼ Vⱼ`
(computed in a fluid-only pre-pass before each interaction evaluation) in the
diffusive flux

    ψᵢⱼ = 2 [(ρⱼ - ρᵢ) - ½ (⟨∇ρ⟩ᵢᴸ + ⟨∇ρ⟩ⱼᴸ) · (xⱼ - xᵢ)] (xⱼ - xᵢ) / (|xⱼ - xᵢ|² + η²)

Because linear and smooth quadratic density profiles cancel identically in the
bracketed term, `AntuonoDensityDiffusion()` damps high-frequency acoustic noise
at fourth order (`O(h² ∇⁴ρ)`) without diffusing smooth physical pressure fields
or hydrostatic stratification. Acts on fluid–fluid pairs and falls back to
`⟨∇ρ⟩ᵢᴸ = 0` for isolated/under-resolved particles where `Bᵢ` is ill-conditioned
(`λ_min(Bᵢ) < 0.1`).

`frozen = true` evaluates `⟨∇ρ⟩ᴸ` once per symplectic step, at the corrector state, and
reuses it in the next predictor. The flux stays antisymmetric, so mass is still conserved
exactly. In closed domains with a fused `ConservativePressure` correction the gradient then
follows from the pressure gradient of its setup pass, `⟨∇p⟩ᴸ / c²`, without any pre-pass.
RK4 stages and dual-GPU runs always evaluate the current gradient.

References:
- Antuono, Colagrossi, Marrone & Molteni (2010), *Comput. Phys. Commun.* 181(3): 532–549.
- Antuono, Colagrossi & Marrone (2012), *Comput. Phys. Commun.* 183(12): 2570–2580.
"""
struct AntuonoDensityDiffusion <: SPHDensityDiffusion
    frozen::Bool
end
AntuonoDensityDiffusion(; frozen::Bool = false) = AntuonoDensityDiffusion(frozen)

@inline function antuono_density_diffusion(
        ::AntuonoDensityDiffusion, kernel, constants, xᵢⱼ, ∇ᵢWᵢⱼ, d²,
        ρᵢ, ρⱼ, ρⱼ⁻¹, grad_ρᵢ, grad_ρⱼ,
        inverse_distance = one(eltype(ρᵢ)) / (d² + kernel.η²),
        ::Val{UnitMass} = Val(false)) where {UnitMass}
    T = typeof(ρᵢ)
    # xᵢⱼ = xᵢ - xⱼ = -(xⱼ - xᵢ), so -(1/2)(⟨∇ρ⟩ᵢᴸ + ⟨∇ρ⟩ⱼᴸ)·(xⱼ - xᵢ) = +(1/2)(⟨∇ρ⟩ᵢᴸ + ⟨∇ρ⟩ⱼᴸ)·xᵢⱼ.
    corr_diff = (ρⱼ - ρᵢ) + T(0.5) * dot(grad_ρᵢ + grad_ρⱼ, xᵢⱼ)
    ψᵢⱼ = (T(-2) * corr_diff) * xᵢⱼ * inverse_distance
    vol_j = UnitMass ? ρⱼ⁻¹ : (constants.m₀ * ρⱼ⁻¹)
    return (constants.δᵩ * (kernel.h * constants.c₀)) * vol_j * dot(ψᵢⱼ, ∇ᵢWᵢⱼ)
end

@inline function antuono_radial_density_diffusion(
        ::AntuonoDensityDiffusion, kernel, constants, xᵢⱼ, d²,
        ρᵢ, ρⱼ, ρⱼ⁻¹, grad_ρᵢ, grad_ρⱼ, radial_factor,
        inverse_distance = one(eltype(ρᵢ)) / (d² + kernel.η²),
        ::Val{UnitMass} = Val(false)) where {UnitMass}
    T = typeof(ρᵢ)
    neg_corr_diff = (ρᵢ - ρⱼ) - T(0.5) * dot(grad_ρᵢ + grad_ρⱼ, xᵢⱼ)
    coeff = UnitMass ? ((T(2) * constants.δᵩ) * (kernel.h * constants.c₀)) :
                       (((T(2) * constants.δᵩ) * (kernel.h * constants.c₀)) * constants.m₀)
    return coeff * ((neg_corr_diff * inverse_distance) * (radial_factor * d²) * ρⱼ⁻¹)
end

Base.@propagate_inbounds function compute_density_diffusion(
        model::AntuonoDensityDiffusion, SimKernel, SimConstants, SimParticles,
        xᵢⱼ, ∇ᵢWᵢⱼ, d², ρᵢ, ρⱼ, ρᵢ⁻¹, ρⱼ⁻¹, i, j, ParticleType,
        invdᵢⱼ²η² = one(eltype(ρᵢ)) / (d² + SimKernel.η²))
    both_fluid = linear_diffusion_fluid_pair(ParticleType, i, j)
    both_fluid || return zero(d²), zero(d²)
    if hasproperty(SimParticles, :DensityGradient) && SimParticles.DensityGradient !== nothing
        gᵢ = SimParticles.DensityGradient[i]
        gⱼ = SimParticles.DensityGradient[j]
    else
        gᵢ = zero(xᵢⱼ)
        gⱼ = zero(xᵢⱼ)
    end
    Dᵢ = antuono_density_diffusion(model, SimKernel, SimConstants, xᵢⱼ, ∇ᵢWᵢⱼ, d², ρᵢ, ρⱼ, ρⱼ⁻¹, gᵢ, gⱼ, invdᵢⱼ²η²)
    return Dᵢ, -Dᵢ
end

end #module SPHDensityDiffusionModels
