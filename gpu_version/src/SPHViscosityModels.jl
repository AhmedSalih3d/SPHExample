module SPHViscosityModels

using StaticArrays, LinearAlgebra
using ..AuxiliaryFunctions: llvm_assume

export SPHViscosity, ZeroViscosity, ArtificialViscosity, Laminar, MonaghanGingold, LaminarSPS, compute_viscosity, viscous_time_step_limit

"""
    abstract type SPHViscosity end

Abstract supertype for all SPH viscosity models. Concrete models implement
`compute_viscosity` for their formulation.
"""
abstract type SPHViscosity end

"Represents a simulation with no viscous forces."
struct ZeroViscosity <: SPHViscosity end

"""
    ArtificialViscosity(α = 0.01; boundary_factor = 1)
    ArtificialViscosity(; α = 0.01, boundary_factor = 1)
    ArtificialViscosity(; alpha = 0.01, boundary_factor = 1)

Monaghan style artificial viscosity for shock capturing and preventing
particle interpenetration, parameterized by the dimensionless coefficient `α`.
`boundary_factor` multiplies wall-pair viscosity in the GPU interaction loop;
zero selects the inviscid walls used by the DualSPHysics piston-wave examples.
The defaults (`α = 0.01`, `boundary_factor = 1`) preserve existing behavior.
"""
struct ArtificialViscosity <: SPHViscosity
    α::Float64
    boundary_factor::Float64
    function ArtificialViscosity(α::Real; boundary_factor::Real = 1)
        isfinite(α) && α >= 0 || throw(ArgumentError("α must be finite and nonnegative"))
        isfinite(boundary_factor) && boundary_factor >= 0 || throw(ArgumentError("boundary_factor must be finite and nonnegative"))
        return new(Float64(α), Float64(boundary_factor))
    end
end

function ArtificialViscosity(; α = nothing, alpha = nothing, boundary_factor::Real = 1)
    α !== nothing && alpha !== nothing && throw(ArgumentError("Specify only one of `α` or `alpha`"))
    val = α !== nothing ? α : alpha !== nothing ? alpha : 0.01
    return ArtificialViscosity(val; boundary_factor)
end

"""
    Laminar(ν₀ = 1e-6)
    Laminar(; ν₀ = 1e-6)
    Laminar(; ν = 1e-6)
    Laminar(; nu = 1e-6)

Standard laminar viscosity governed by the kinematic viscosity `ν₀`.
"""
struct Laminar <: SPHViscosity
    ν₀::Float64
    riemann_dissipation::Float64
    function Laminar(ν₀::Real; riemann_dissipation::Real = 0.0)
        isfinite(ν₀) && ν₀ >= 0 || throw(ArgumentError("ν₀ must be finite and nonnegative"))
        isfinite(riemann_dissipation) && riemann_dissipation >= 0 ||
            throw(ArgumentError("riemann_dissipation must be finite and nonnegative"))
        return new(Float64(ν₀), Float64(riemann_dissipation))
    end
end

function Laminar(; ν₀ = nothing, ν = nothing, nu = nothing, riemann_dissipation::Real = 0.0)
    count(!isnothing, (ν₀, ν, nu)) <= 1 || throw(ArgumentError("Specify only one of `ν₀`, `ν`, or `nu`"))
    val = ν₀ !== nothing ? ν₀ : ν !== nothing ? ν : nu !== nothing ? nu : 1e-6
    return Laminar(val; riemann_dissipation)
end

"""
    MonaghanGingold(ν₀ = 1e-6)
    MonaghanGingold(; ν₀ = 1e-6)
    MonaghanGingold(; ν = 1e-6)
    MonaghanGingold(; nu = 1e-6)

Monaghan & Gingold (1983) / Marrone et al. (2013) pairwise laminar viscosity
with radial velocity projection and dimensional factor `K = 2(D + 2)` (`8` in
2D, `10` in 3D), preserving exact linear and angular momentum.
"""
struct MonaghanGingold <: SPHViscosity
    ν₀::Float64
    function MonaghanGingold(ν₀::Real)
        isfinite(ν₀) && ν₀ >= 0 || throw(ArgumentError("ν₀ must be finite and nonnegative"))
        return new(Float64(ν₀))
    end
end

function MonaghanGingold(; ν₀ = nothing, ν = nothing, nu = nothing)
    count(!isnothing, (ν₀, ν, nu)) <= 1 || throw(ArgumentError("Specify only one of `ν₀`, `ν`, or `nu`"))
    val = ν₀ !== nothing ? ν₀ : ν !== nothing ? ν : nu !== nothing ? nu : 1e-6
    return MonaghanGingold(val)
end

"""
    LaminarSPS(ν₀ = 1e-6; SmagorinskyConstant = 0.12, BlinConstant = 0.0066)
    LaminarSPS(; ν₀ = 1e-6, SmagorinskyConstant = 0.12, BlinConstant = 0.0066)
    LaminarSPS(; ν = 1e-6, SmagorinskyConstant = 0.12, BlinConstant = 0.0066)
    LaminarSPS(; nu = 1e-6, SmagorinskyConstant = 0.12, BlinConstant = 0.0066)

Hybrid model combining `Laminar` viscosity (`ν₀`) with a Smagorinsky type
sub-particle scale turbulence closure.
"""
struct LaminarSPS <: SPHViscosity
    ν₀::Float64
    SmagorinskyConstant::Float64
    BlinConstant::Float64
    riemann_dissipation::Float64
    function LaminarSPS(ν₀::Real, SmagorinskyConstant::Real, BlinConstant::Real, riemann_dissipation::Real = 0.0)
        isfinite(ν₀) && ν₀ >= 0 || throw(ArgumentError("ν₀ must be finite and nonnegative"))
        isfinite(SmagorinskyConstant) && SmagorinskyConstant >= 0 || throw(ArgumentError("SmagorinskyConstant must be finite and nonnegative"))
        isfinite(BlinConstant) && BlinConstant >= 0 || throw(ArgumentError("BlinConstant must be finite and nonnegative"))
        isfinite(riemann_dissipation) && riemann_dissipation >= 0 ||
            throw(ArgumentError("riemann_dissipation must be finite and nonnegative"))
        return new(Float64(ν₀), Float64(SmagorinskyConstant), Float64(BlinConstant), Float64(riemann_dissipation))
    end
end

LaminarSPS(ν₀::Real; SmagorinskyConstant::Real = 0.12, BlinConstant::Real = 0.0066, riemann_dissipation::Real = 0.0) =
    LaminarSPS(ν₀, SmagorinskyConstant, BlinConstant, riemann_dissipation)

function LaminarSPS(; ν₀ = nothing, ν = nothing, nu = nothing,
                    SmagorinskyConstant::Real = 0.12, BlinConstant::Real = 0.0066,
                    riemann_dissipation::Real = 0.0)
    count(!isnothing, (ν₀, ν, nu)) <= 1 || throw(ArgumentError("Specify only one of `ν₀`, `ν`, or `nu`"))
    val = ν₀ !== nothing ? ν₀ : ν !== nothing ? ν : nu !== nothing ? nu : 1e-6
    return LaminarSPS(val, SmagorinskyConstant, BlinConstant, riemann_dissipation)
end

"""
    viscous_time_step_limit(viscosity, kernel)

Explicit time-step limit for laminar viscosity, `h^2 / (8 nu)`. It is smaller than the acoustic limit
`CFL h / c0` only when `c0 h / nu < 1 / (8 CFL)`, i.e. for very viscous or very finely resolved flows.
"""
viscous_time_step_limit(::SPHViscosity, kernel) = Inf
viscous_time_step_limit(viscosity::Union{Laminar, LaminarSPS}, kernel) =
    viscosity.ν₀ > 0 ? Float64(kernel.h)^2 / (8 * Float64(viscosity.ν₀)) : Inf

# Working-precision device representations constructed on the host at launch so
# Float32 CUDA kernels receive pure Float32 scalars with zero FP64 instructions.
struct _DeviceArtificialViscosity{T<:AbstractFloat} <: SPHViscosity
    α::T
    boundary_factor::T
end

struct _DeviceLaminar{T<:AbstractFloat} <: SPHViscosity
    ν₀::T
    riemann_dissipation::T
end
_DeviceLaminar{T}(ν₀::T) where {T<:AbstractFloat} = _DeviceLaminar{T}(ν₀, zero(T))

struct _DeviceMonaghanGingold{T<:AbstractFloat} <: SPHViscosity
    ν₀::T
end

struct _DeviceLaminarSPS{T<:AbstractFloat} <: SPHViscosity
    ν₀::T
    SmagorinskyConstant::T
    BlinConstant::T
    riemann_dissipation::T
end

const ArtificialViscosityLike = Union{ArtificialViscosity, _DeviceArtificialViscosity}
const LaminarLike = Union{Laminar, _DeviceLaminar}
const MonaghanGingoldLike = Union{MonaghanGingold, _DeviceMonaghanGingold}
const LaminarSPSLike = Union{LaminarSPS, _DeviceLaminarSPS}

@inline device_viscosity(::Type{T}, v::ArtificialViscosity) where {T<:AbstractFloat} =
    _DeviceArtificialViscosity{T}(T(v.α), T(v.boundary_factor))
@inline device_viscosity(::Type{T}, v::Laminar) where {T<:AbstractFloat} =
    _DeviceLaminar{T}(T(v.ν₀), T(v.riemann_dissipation))
@inline device_viscosity(::Type{T}, v::MonaghanGingold) where {T<:AbstractFloat} =
    _DeviceMonaghanGingold{T}(T(v.ν₀))
@inline device_viscosity(::Type{T}, v::LaminarSPS) where {T<:AbstractFloat} =
    _DeviceLaminarSPS{T}(T(v.ν₀), T(v.SmagorinskyConstant), T(v.BlinConstant), T(v.riemann_dissipation))
@inline device_viscosity(::Type{T}, v::SPHViscosity) where {T<:AbstractFloat} = v

# Low-dissipation Zhang-Hu-Adams (2017) compressive-only Riemann excess pressure 2*Δp*_ij:
#   2*Δp*_ij = 0.5 * (ρᵢ + ρⱼ) * min(η * u_in, c₀) * u_in,  u_in = max(0, -vᵢⱼ·xᵢⱼ / d)
# Strictly central, pairwise-symmetric (exact linear & angular momentum), strictly
# dissipative, identically zero on separating/shear/hydrostatic pairs, and independent
# of artificial sound speed c₀ for all subsonic impacts (η * u_in <= c₀).
@inline riemann_eta(::Any) = 0.0
@inline riemann_eta(m::Union{Laminar, _DeviceLaminar, LaminarSPS, _DeviceLaminarSPS}) = m.riemann_dissipation

@inline function riemann_shock_pressure(model, v_dot_x::T, d::T, ρᵢ::T, ρⱼ::T, c₀::T) where {T<:AbstractFloat}
    η = T(riemann_eta(model))
    (η > zero(T) && v_dot_x < zero(T) && d > zero(T)) || return zero(T)
    u_in = -v_dot_x / d
    return T(0.5) * (ρᵢ + ρⱼ) * min(η * u_in, c₀) * u_in
end


"""
    compute_viscosity(model, SimKernel, SimConstants, SimParticles,
                      xᵢⱼ, vᵢⱼ, ∇ᵢWᵢⱼ, d², ρᵢ, ρⱼ, ρᵢ⁻¹, ρⱼ⁻¹, i, j)

Compute the viscous acceleration between particles `i` and `j` for the
selected viscosity `model`. Returns `(Πᵢ, Πⱼ)`.

The interaction kernel supplies the densities of the state being evaluated
(the predictor density during the corrector loop) together with their
precomputed reciprocals, so models neither reload nor divide by density.
Same signature as the CPU package. `SimParticles` is a NamedTuple of the
evaluated state's device arrays (`Position`, `Density`, `Velocity`,
`Pressure`, `Type`) for custom models that need additional fields; the
built in models never touch it.
"""

@inline compute_viscosity(model::SPHViscosity, SimKernel, SimConstants, SimParticles,
                          xᵢⱼ, vᵢⱼ, ∇ᵢWᵢⱼ, d², ρᵢ, ρⱼ, ρᵢ⁻¹, ρⱼ⁻¹, i, j, invdᵢⱼ²η²) =
    compute_viscosity(model, SimKernel, SimConstants, SimParticles,
                      xᵢⱼ, vᵢⱼ, ∇ᵢWᵢⱼ, d², ρᵢ, ρⱼ, ρᵢ⁻¹, ρⱼ⁻¹, i, j)

# No viscosity: return zero contributions.
@inline function compute_viscosity(::ZeroViscosity, SimKernel, SimConstants, SimParticles,
                                   xᵢⱼ, vᵢⱼ, ∇ᵢWᵢⱼ, d², ρᵢ, ρⱼ, ρᵢ⁻¹, ρⱼ⁻¹, i, j,
                                   invdᵢⱼ²η² = one(eltype(ρᵢ)) / (d² + SimKernel.η²))
    return zero(xᵢⱼ), zero(xᵢⱼ)
end

# Artificial viscosity formulation.
@inline function compute_viscosity(model::ArtificialViscosityLike, SimKernel, SimConstants, SimParticles,
                                   xᵢⱼ, vᵢⱼ, ∇ᵢWᵢⱼ, d², ρᵢ, ρⱼ, ρᵢ⁻¹, ρⱼ⁻¹, i, j,
                                   invdᵢⱼ²η² = one(eltype(ρᵢ)) / (d² + SimKernel.η²))
    (; m₀, c₀) = SimConstants
    (; h) = SimKernel
    T = typeof(m₀)
    α = T(model.α)

    v_dot_x = dot(vᵢⱼ, xᵢⱼ)
    if v_dot_x < 0
        ρ̄ = (ρᵢ + ρⱼ) / 2
        μᵢⱼ = h * v_dot_x * invdᵢⱼ²η²

        Π = -m₀ * (-α * c₀ * μᵢⱼ) / ρ̄ * ∇ᵢWᵢⱼ
        return Π, -Π
    end

    return zero(xᵢⱼ), zero(xᵢⱼ)
end

# Laminar viscosity formulation (Morris et al. 1997).
@inline function compute_viscosity(model::LaminarLike, SimKernel, SimConstants, SimParticles,
                                   xᵢⱼ, vᵢⱼ, ∇ᵢWᵢⱼ, d², ρᵢ, ρⱼ, ρᵢ⁻¹, ρⱼ⁻¹, i, j,
                                   invdᵢⱼ²η² = one(eltype(ρᵢ)) / (d² + SimKernel.η²))
    (; m₀) = SimConstants
    T = typeof(m₀)
    ν₀ = T(model.ν₀)

    term = (4 * m₀ * ν₀ * dot(xᵢⱼ, ∇ᵢWᵢⱼ)) * invdᵢⱼ²η² / (ρᵢ + ρⱼ)
    return term * vᵢⱼ, -term * vᵢⱼ
end

# Monaghan & Gingold (1983) / Marrone et al. (2013) laminar viscosity:
# Π_ij = (2 * K * m₀ * ν₀ / (ρᵢ + ρⱼ)) * ((vᵢⱼ ⋅ xᵢⱼ) / (d² + η²)) * ∇ᵢWᵢⱼ, K = 2(D + 2).
@inline function compute_viscosity(model::MonaghanGingoldLike, SimKernel, SimConstants, SimParticles,
                                   xᵢⱼ, vᵢⱼ, ∇ᵢWᵢⱼ, d², ρᵢ, ρⱼ, ρᵢ⁻¹, ρⱼ⁻¹, i, j,
                                   invdᵢⱼ²η² = one(eltype(ρᵢ)) / (d² + SimKernel.η²))
    (; m₀) = SimConstants
    T = typeof(m₀)
    ν₀ = T(model.ν₀)
    K = T(2 * (length(xᵢⱼ) + 2))

    coeff = (T(2) * K * m₀ * ν₀) * (dot(vᵢⱼ, xᵢⱼ) * invdᵢⱼ²η²) / (ρᵢ + ρⱼ)
    Π = coeff * ∇ᵢWᵢⱼ
    return Π, -Π
end

@inline radial_viscosity(::ZeroViscosity, kernel, constants, x, v, gradient, ρᵢ, ρⱼ, inverse_distance) = zero(x)

@inline function radial_viscosity(model::ArtificialViscosityLike, kernel, constants, v_dot_x::Real, ρᵢ, ρⱼ, inverse_distance, ::Val{UnitMass} = Val(false)) where {UnitMass}
    T = typeof(v_dot_x)
    α = T(model.α)
    if v_dot_x < zero(T)
        coeff = UnitMass ? ((T(2) * (α * constants.c₀)) * kernel.h) :
                           (((T(2) * constants.m₀) * (α * constants.c₀)) * kernel.h)
        return (coeff * (v_dot_x * inverse_distance)) / (ρᵢ + ρⱼ)
    end
    return zero(T)
end

@inline function radial_viscosity(model::ArtificialViscosityLike, kernel, constants, x, v, gradient, ρᵢ, ρⱼ, inverse_distance)
    return radial_viscosity(model, kernel, constants, dot(v, x), ρᵢ, ρⱼ, inverse_distance) * gradient
end

@inline function radial_viscosity(model::LaminarLike, kernel, constants, x, v, gradient, ρᵢ, ρⱼ, inverse_distance)
    T = typeof(constants.m₀)
    ν₀ = T(model.ν₀)
    term = (4 * constants.m₀ * ν₀ * dot(x, gradient)) * inverse_distance / (ρᵢ + ρⱼ)
    return term * v
end

@inline function radial_viscosity(model::LaminarLike, kernel, constants, d²::Real, v, radial_factor::Real, ρᵢ, ρⱼ, inverse_distance, ::Val{UnitMass} = Val(false)) where {UnitMass}
    T = typeof(d²)
    ν₀ = T(model.ν₀)
    coeff = UnitMass ? (T(4) * ν₀) : (T(4) * constants.m₀ * ν₀)
    term = (coeff * (radial_factor * d²)) * inverse_distance / (ρᵢ + ρⱼ)
    return term * v
end

# LaminarSPS: with sub-grid scale stresses.
@inline function compute_viscosity(model::LaminarSPSLike, SimKernel, SimConstants, SimParticles,
                                   xᵢⱼ, vᵢⱼ, ∇ᵢWᵢⱼ, d², ρᵢ, ρⱼ, ρᵢ⁻¹, ρⱼ⁻¹, i, j,
                                   invdᵢⱼ²η² = one(eltype(ρᵢ)) / (d² + SimKernel.η²))
    (; m₀, dx) = SimConstants
    T = eltype(xᵢⱼ)
    ν₀ = T(model.ν₀)
    SmagorinskyConstant = T(model.SmagorinskyConstant)
    BlinConstant = T(model.BlinConstant)

    t1, t2 = compute_viscosity(_DeviceLaminar{T}(ν₀), SimKernel, SimConstants, SimParticles,
                               xᵢⱼ, vᵢⱼ, ∇ᵢWᵢⱼ, d², ρᵢ, ρⱼ, ρᵢ⁻¹, ρⱼ⁻¹, i, j, invdᵢⱼ²η²)

    Iᴹ       = diagm(one.(xᵢⱼ))
    third    = T(1)/3
    twothird = T(2)/3
    #julia> a .- a'
    # 3×3 SMatrix{3, 3, Float64, 9} with indices SOneTo(3)×SOneTo(3):
    # 0.0  0.0  0.0
    # 0.0  0.0  0.0
    # 0.0  0.0  0.0
    # Strain *rate* tensor is the gradient of velocity. The kernel's vᵢⱼ is the
    # velocity difference of the evaluated state, so vⱼ - vᵢ == -vᵢⱼ.
    Sᵢ = ∇vᵢ =  (m₀ * ρⱼ⁻¹) * (-vᵢⱼ) * ∇ᵢWᵢⱼ'
    s2ᵢ      = 2 * sum(Sᵢ .^ 2)
    llvm_assume(!(s2ᵢ < zero(T)))
    norm_Sᵢ  = sqrt(s2ᵢ)
    νtᵢ      = (SmagorinskyConstant * dx)^2 * norm_Sᵢ
    trace_Sᵢ = sum(diag(Sᵢ))
    τᶿᵢ      = 2*νtᵢ*ρᵢ * (Sᵢ - third * trace_Sᵢ * Iᴹ) - twothird * ρᵢ * BlinConstant * dx^2 * norm_Sᵢ^2 * Iᴹ
    Sⱼ = ∇vⱼ =  (m₀ * ρᵢ⁻¹) * vᵢⱼ * -∇ᵢWᵢⱼ'
    s2ⱼ      = 2 * sum(Sⱼ .^ 2)
    llvm_assume(!(s2ⱼ < zero(T)))
    norm_Sⱼ  = sqrt(s2ⱼ)
    νtⱼ      = (SmagorinskyConstant * dx)^2 * norm_Sⱼ
    trace_Sⱼ = sum(diag(Sⱼ))
    τᶿⱼ      = 2*νtⱼ*ρⱼ * (Sⱼ - third * trace_Sⱼ * Iᴹ) - twothird * ρⱼ * BlinConstant * dx^2 * norm_Sⱼ^2 * Iᴹ

    # MATHEMATICALLY THIS IS DOT PRODUCT TO GO FROM TENSOR TO VECTOR, BUT USE * IN JULIA TO REPRESENT IT
    dτdtᵢ = (m₀ * ρᵢ⁻¹ * ρⱼ⁻¹) * (τᶿᵢ + τᶿⱼ) *  ∇ᵢWᵢⱼ
    dτdtⱼ = -dτdtᵢ

    return t1 + dτdtᵢ, t2 + dτdtⱼ
end

@inline function scalar_sps_viscosity(model::LaminarSPSLike, kernel, constants, x, v, gradient, d², ρᵢ, ρⱼ, ρᵢ⁻¹, ρⱼ⁻¹,
                                      invdᵢⱼ²η² = one(eltype(ρᵢ)) / (d² + kernel.η²))
    T = eltype(x)
    laminar, _ = compute_viscosity(_DeviceLaminar{T}(T(model.ν₀)), kernel, constants, nothing,
        x, v, gradient, d², ρᵢ, ρⱼ, ρᵢ⁻¹, ρⱼ⁻¹, 1, 2, invdᵢⱼ²η²)
    ci = constants.m₀ * ρⱼ⁻¹
    cj = constants.m₀ * ρᵢ⁻¹
    vv = dot(v, v)
    gg = dot(gradient, gradient)
    vg = dot(v, gradient)
    # S_i = -ci * v * gradient': factor out the shared sqrt(2 * |v|^2 * |grad|^2).
    s2 = T(2) * vv * gg
    llvm_assume(!(s2 < zero(T)))
    base_norm = sqrt(s2)
    norm_i = abs(ci) * base_norm
    norm_j = abs(cj) * base_norm
    smagorinsky = (T(model.SmagorinskyConstant) * constants.dx)^2
    νti = smagorinsky * norm_i
    νtj = smagorinsky * norm_j
    shear = T(2) * (νti * ρᵢ * ci + νtj * ρⱼ * cj)
    isotropic = (T(1) / T(3)) * shear * vg -
        (T(2) / T(3)) * T(model.BlinConstant) * constants.dx^2 * (ρᵢ * norm_i^2 + ρⱼ * norm_j^2)
    stress_gradient = (-shear * gg) * v + isotropic * gradient
    return laminar + (constants.m₀ * ρᵢ⁻¹ * ρⱼ⁻¹) * stress_gradient
end

end  # module SPHViscosityModels
