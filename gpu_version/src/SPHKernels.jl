module SPHKernels

using LinearAlgebra
using Base: @kwdef

export SPHKernel, AbstractWendlandKernel, SPHKernelInstance, WendlandC0, WendlandC2, WendlandC4, WendlandC6, WendlandCM05, WendlandCM04, CubicSpline, Wᵢⱼ, ∇Wᵢⱼ, tensile_correction

# Abstract type for SPH Kernels
abstract type SPHKernel end
abstract type AbstractWendlandKernel <: SPHKernel end

# Specific kernel types
struct WendlandC0   <: AbstractWendlandKernel end
struct WendlandC2   <: AbstractWendlandKernel end
struct WendlandC4   <: AbstractWendlandKernel end
struct WendlandC6   <: AbstractWendlandKernel end
struct WendlandCM05 <: AbstractWendlandKernel end
struct WendlandCM04 <: AbstractWendlandKernel end

struct CubicSpline{T<:AbstractFloat} <: SPHKernel 
    eps::T
end
CubicSpline{T}() where {T} = CubicSpline{T}(one(T))

# Internal normalization constant functions
# Classic and missing/generalized Wendland kernels (Wissing et al. 2026, A&A)
@inline _αD(::Type{WendlandC0},   ::Val{2}, h) = 3 / (2 * π * h^2)
@inline _αD(::Type{WendlandC0},   ::Val{3}, h) = 15 / (16 * π * h^3)
@inline _αD(::Type{WendlandC2},   ::Val{2}, h) = 7 / (4 * π * h^2)
@inline _αD(::Type{WendlandC2},   ::Val{3}, h) = 21 / (16 * π * h^3)
@inline _αD(::Type{WendlandC4},   ::Val{2}, h) = 9 / (4 * π * h^2)
@inline _αD(::Type{WendlandC4},   ::Val{3}, h) = 495 / (256 * π * h^3)
@inline _αD(::Type{WendlandC6},   ::Val{2}, h) = 39 / (14 * π * h^2)
@inline _αD(::Type{WendlandC6},   ::Val{3}, h) = 1365 / (512 * π * h^3)
@inline _αD(::Type{WendlandCM05}, ::Val{2}, h) = 15 / (8 * π * h^2)
@inline _αD(::Type{WendlandCM05}, ::Val{3}, h) = 35 / (8 * π^2 * h^3)
@inline _αD(::Type{WendlandCM04}, ::Val{2}, h) = 1.267309034853346 / (π * h^2)
@inline _αD(::Type{WendlandCM04}, ::Val{3}, h) = 0.803418635821051 / (π * h^3)

@inline _αD(::Type{CubicSpline{T}}, ::Val{1}, h) where {T} = 2 / (3 * h)
@inline _αD(::Type{CubicSpline{T}}, ::Val{2}, h) where {T} = 10 / (7 * π * h^2)
@inline _αD(::Type{CubicSpline{T}}, ::Val{3}, h) where {T} = 1 / (π * h^3)

# General SPH Kernel Type
@kwdef struct SPHKernelInstance{KernelType, Dimensions, FloatType}
    kernel::KernelType
    k::FloatType   = 2.0
    h::FloatType
    h⁻¹::FloatType = 1 / h
    H::FloatType   = k * h
    H⁻¹::FloatType = 1 / H
    H²::FloatType  = H * H
    αD::FloatType
    η²::FloatType  = (0.01 * h)^2
    αD_grad::FloatType = αD * FloatType(5//8) * (h⁻¹ * h⁻¹)
    αD_grad_fused::FloatType = αD * FloatType(-5) * (h⁻¹ * h⁻¹)
    sph_clip_H::FloatType = H
    sph_clip_H²::FloatType = H²
end

function SPHKernelInstance{D,T}(
    kernel::KernelType;
    dx::Union{T,Nothing}=nothing,
    h::Union{T,Nothing}=nothing,
    k::T = T(2.0),
    αD::Union{T,Nothing} = nothing,
    η²::Union{T,Nothing} = nothing,
    sph_clip_padding::T = zero(T),
) where {KernelType<:SPHKernel, D, T}

    # pick h
    h₀ = if dx !== nothing && h === nothing
        k * dx
    elseif h !== nothing && dx === nothing
        h
    else
        error("Must provide exactly one of `dx` or `h`")
    end

    # precompute
    h₀⁻¹ = inv(h₀)
    H    = k * h₀
    H⁻¹  = inv(H)
    H²   = H * H
    alpha_d = αD === nothing ? _αD(KernelType, Val(D), h₀) : αD
    eta_squared = η² === nothing ? (0.01*h₀)^2 : η²
    isfinite(alpha_d) && alpha_d > 0 || throw(ArgumentError("Kernel normalization must be finite and positive"))
    isfinite(eta_squared) && eta_squared >= 0 || throw(ArgumentError("Kernel regularization must be finite and nonnegative"))
    isfinite(sph_clip_padding) && sph_clip_padding >= zero(T) ||
        throw(ArgumentError("Spherical clip padding must be finite and nonnegative, got $sph_clip_padding"))

    return SPHKernelInstance{KernelType,D,T}(
        kernel=kernel, k=k,
        h=h₀, h⁻¹=h₀⁻¹,
        H=H, H⁻¹=H⁻¹, H²=H²,
        αD=alpha_d, η²=eta_squared,
        sph_clip_H=H + sph_clip_padding,
        sph_clip_H²=(H + sph_clip_padding) * (H + sph_clip_padding),
    )
end

# Kernel Evaluation Functions
@inline function Wᵢⱼ(kernel::SPHKernelInstance{<:WendlandC0}, q::T) where {T}
    (; αD) = kernel
    s = muladd(-q, T(1//2), one(T))
    return αD * (s * s)
end

@inline function radial_gradient_factor(kernel::SPHKernelInstance{<:WendlandC0}, q::T, dᵢⱼ::T) where {T}
    (; h⁻¹, αD, η²) = kernel
    s = muladd(-q, T(1//2), one(T))
    return -αD * s * h⁻¹ / (dᵢⱼ + η²)
end

@inline ∇Wᵢⱼ(kernel::SPHKernelInstance{<:WendlandC0}, q::T, xᵢⱼ, dᵢⱼ) where {T} =
    radial_gradient_factor(kernel, q, dᵢⱼ) * xᵢⱼ

@inline ∇Wᵢⱼ(kernel::SPHKernelInstance{<:WendlandC0}, q::T, xᵢⱼ) where {T} =
    ∇Wᵢⱼ(kernel, q, xᵢⱼ, norm(xᵢⱼ))

@inline function kernel_value_and_radial_factor(kernel::SPHKernelInstance{<:WendlandC0}, q::T, dᵢⱼ::T) where {T}
    (; h⁻¹, αD, η²) = kernel
    s = muladd(-q, T(1//2), one(T))
    value = αD * (s * s)
    factor = -αD * s * h⁻¹ / (dᵢⱼ + η²)
    return value, factor
end

@inline function kernel_value_and_gradient(kernel::SPHKernelInstance{<:WendlandC0}, q::T, xᵢⱼ, dᵢⱼ) where {T}
    value, factor = kernel_value_and_radial_factor(kernel, q, dᵢⱼ)
    return value, factor * xᵢⱼ
end

@inline kernel_value_and_gradient(kernel::SPHKernelInstance{<:WendlandC0}, q::T, xᵢⱼ) where {T} =
    kernel_value_and_gradient(kernel, q, xᵢⱼ, norm(xᵢⱼ))

@inline function Wᵢⱼ(kernel::SPHKernelInstance{<:WendlandC2}, q::T) where {T}
    (; αD) = kernel
    # (1 - q/2)^4 * (2q + 1) with two squarings and two fused multiply-adds
    s  = muladd(-q, T(1//2), one(T))
    s² = s * s
    return αD * s² * s² * muladd(T(2), q, one(T))
end

@inline has_radial_gradient(::SPHKernelInstance{<:Union{AbstractWendlandKernel, CubicSpline}}) = true
@inline has_radial_gradient(::Any) = false

@inline function radial_gradient_factor(kernel::SPHKernelInstance{<:WendlandC2}, q::T) where {T}
    # Subhan Allah, if this math is correct, then η² can be avoided
    # denom = (q * h + η²)
    # factor = αD * 5 * (q - 2)^3 * q / (8 * h * denom)
    # αD * 5 * (q - 2)^3 / (8 h²) with precomputed `αD_grad = αD * (5/8) * h⁻²`.
    qₘ₂ = q - T(2)
    return kernel.αD_grad * (qₘ₂ * qₘ₂ * qₘ₂)
end
@inline radial_gradient_factor(kernel::SPHKernelInstance{<:WendlandC2}, q, dᵢⱼ) =
    radial_gradient_factor(kernel, q)

@inline ∇Wᵢⱼ(kernel::SPHKernelInstance{<:WendlandC2}, q, xᵢⱼ) = radial_gradient_factor(kernel, q) * xᵢⱼ

@inline function Wᵢⱼ(kernel::SPHKernelInstance{<:WendlandC4}, q::T) where {T}
    (; αD) = kernel
    u = q * T(1//2)
    s = one(T) - u
    s² = s * s
    s⁶ = s² * s² * s²
    return αD * s⁶ * muladd(muladd(T(35//3), u, T(6)), u, one(T))
end

@inline function radial_gradient_factor(kernel::SPHKernelInstance{<:WendlandC4}, q::T) where {T}
    (; h⁻¹, αD) = kernel
    u = q * T(1//2)
    s = one(T) - u
    s² = s * s
    s⁵ = s² * s² * s
    return -αD * T(14//3) * (h⁻¹ * h⁻¹) * s⁵ * muladd(T(5), u, one(T))
end
@inline radial_gradient_factor(kernel::SPHKernelInstance{<:WendlandC4}, q, dᵢⱼ) =
    radial_gradient_factor(kernel, q)

@inline ∇Wᵢⱼ(kernel::SPHKernelInstance{<:WendlandC4}, q, xᵢⱼ) = radial_gradient_factor(kernel, q) * xᵢⱼ

@inline function kernel_value_and_radial_factor(kernel::SPHKernelInstance{<:WendlandC4}, q::T) where {T}
    (; h⁻¹, αD) = kernel
    u = q * T(1//2)
    s = one(T) - u
    s² = s * s
    s⁵ = s² * s² * s
    value = αD * (s⁵ * s) * muladd(muladd(T(35//3), u, T(6)), u, one(T))
    factor = -αD * T(14//3) * (h⁻¹ * h⁻¹) * s⁵ * muladd(T(5), u, one(T))
    return value, factor
end
@inline kernel_value_and_radial_factor(kernel::SPHKernelInstance{<:WendlandC4}, q, dᵢⱼ) =
    kernel_value_and_radial_factor(kernel, q)

@inline function kernel_value_and_gradient(kernel::SPHKernelInstance{<:WendlandC4}, q, xᵢⱼ)
    value, factor = kernel_value_and_radial_factor(kernel, q)
    return value, factor * xᵢⱼ
end

@inline function Wᵢⱼ(kernel::SPHKernelInstance{<:WendlandC6}, q::T) where {T}
    (; αD) = kernel
    u = q * T(1//2)
    s = one(T) - u
    s² = s * s
    s⁴ = s² * s²
    s⁸ = s⁴ * s⁴
    poly = muladd(muladd(muladd(T(32), u, T(25)), u, T(8)), u, one(T))
    return αD * s⁸ * poly
end

@inline function radial_gradient_factor(kernel::SPHKernelInstance{<:WendlandC6}, q::T) where {T}
    (; h⁻¹, αD) = kernel
    u = q * T(1//2)
    s = one(T) - u
    s² = s * s
    s⁷ = s² * s² * s² * s
    return -αD * T(11//2) * (h⁻¹ * h⁻¹) * s⁷ * muladd(muladd(T(16), u, T(7)), u, one(T))
end
@inline radial_gradient_factor(kernel::SPHKernelInstance{<:WendlandC6}, q, dᵢⱼ) =
    radial_gradient_factor(kernel, q)

@inline ∇Wᵢⱼ(kernel::SPHKernelInstance{<:WendlandC6}, q, xᵢⱼ) = radial_gradient_factor(kernel, q) * xᵢⱼ

@inline function kernel_value_and_radial_factor(kernel::SPHKernelInstance{<:WendlandC6}, q::T) where {T}
    (; h⁻¹, αD) = kernel
    u = q * T(1//2)
    s = one(T) - u
    s² = s * s
    s⁷ = s² * s² * s² * s
    poly = muladd(muladd(muladd(T(32), u, T(25)), u, T(8)), u, one(T))
    value = αD * (s⁷ * s) * poly
    factor = -αD * T(11//2) * (h⁻¹ * h⁻¹) * s⁷ * muladd(muladd(T(16), u, T(7)), u, one(T))
    return value, factor
end
@inline kernel_value_and_radial_factor(kernel::SPHKernelInstance{<:WendlandC6}, q, dᵢⱼ) =
    kernel_value_and_radial_factor(kernel, q)

@inline function kernel_value_and_gradient(kernel::SPHKernelInstance{<:WendlandC6}, q, xᵢⱼ)
    value, factor = kernel_value_and_radial_factor(kernel, q)
    return value, factor * xᵢⱼ
end

@inline function Wᵢⱼ(kernel::SPHKernelInstance{<:WendlandCM05}, q::T) where {T}
    (; αD) = kernel
    u = q * T(1//2)
    valid = (u > zero(T)) & (u < one(T))
    u_safe = ifelse(valid, u, T(1//2))
    u² = u_safe * u_safe
    rt = sqrt(one(T) - u²)
    val = muladd(T(6.5), u², one(T)) * rt + T(1.5) * u² * (T(4) + u²) * log(u_safe / (one(T) + rt))
    return αD * ifelse(u <= zero(T), one(T), ifelse(u >= one(T), zero(T), val))
end

@inline function radial_gradient_factor(kernel::SPHKernelInstance{<:WendlandCM05}, q::T) where {T}
    (; h⁻¹, αD) = kernel
    u = q * T(1//2)
    valid = (u > zero(T)) & (u < one(T))
    u_safe = ifelse(valid, u, T(1//2))
    u² = u_safe * u_safe
    rt = sqrt(one(T) - u²)
    raw = αD * T(1//4) * (h⁻¹ * h⁻¹) * (T(18) * rt + T(6) * (T(2) + u²) * log(u_safe / (one(T) + rt)))
    return ifelse(valid, raw, zero(T))
end
@inline radial_gradient_factor(kernel::SPHKernelInstance{<:WendlandCM05}, q, dᵢⱼ) =
    radial_gradient_factor(kernel, q)

@inline ∇Wᵢⱼ(kernel::SPHKernelInstance{<:WendlandCM05}, q, xᵢⱼ) = radial_gradient_factor(kernel, q) * xᵢⱼ

@inline function kernel_value_and_radial_factor(kernel::SPHKernelInstance{<:WendlandCM05}, q::T) where {T}
    (; h⁻¹, αD) = kernel
    u = q * T(1//2)
    valid = (u > zero(T)) & (u < one(T))
    u_safe = ifelse(valid, u, T(1//2))
    u² = u_safe * u_safe
    rt = sqrt(one(T) - u²)
    lg = log(u_safe / (one(T) + rt))
    val = muladd(T(6.5), u², one(T)) * rt + T(1.5) * u² * (T(4) + u²) * lg
    value = αD * ifelse(u <= zero(T), one(T), ifelse(u >= one(T), zero(T), val))
    raw_factor = αD * T(1//4) * (h⁻¹ * h⁻¹) * (T(18) * rt + T(6) * (T(2) + u²) * lg)
    return value, ifelse(valid, raw_factor, zero(T))
end
@inline kernel_value_and_radial_factor(kernel::SPHKernelInstance{<:WendlandCM05}, q, dᵢⱼ) =
    kernel_value_and_radial_factor(kernel, q)

@inline function kernel_value_and_gradient(kernel::SPHKernelInstance{<:WendlandCM05}, q, xᵢⱼ)
    value, factor = kernel_value_and_radial_factor(kernel, q)
    return value, factor * xᵢⱼ
end

# Polynomial fit to the generalized Wendland CM04 (k = 0.4) kernel (Wissing et al. 2026)
const _CM04_C2 = -9.773733989502986
const _CM04_C3 =  36.472298906510574
const _CM04_C4 = -80.827902870567655
const _CM04_C5 =  87.165353870914714
const _CM04_C6 = -36.216454758730606

const _CM04_D0 = 2 * _CM04_C2 - 6.0
const _CM04_D1 = 3 * _CM04_C3 - 4 * _CM04_C2
const _CM04_D2 = 4 * _CM04_C4 - 5 * _CM04_C3
const _CM04_D3 = 5 * _CM04_C5 - 6 * _CM04_C4
const _CM04_D4 = 6 * _CM04_C6 - 7 * _CM04_C5
const _CM04_D5 = -8 * _CM04_C6

@inline function Wᵢⱼ(kernel::SPHKernelInstance{<:WendlandCM04}, q::T) where {T}
    (; αD) = kernel
    u = q * T(1//2)
    s = one(T) - u
    poly = muladd(u, muladd(u, muladd(u, muladd(u, muladd(u, muladd(u, T(_CM04_C6), T(_CM04_C5)), T(_CM04_C4)), T(_CM04_C3)), T(_CM04_C2)), T(2)), one(T))
    return αD * (s * s) * poly
end

@inline function radial_gradient_factor(kernel::SPHKernelInstance{<:WendlandCM04}, q::T) where {T}
    (; h⁻¹, αD) = kernel
    u = q * T(1//2)
    s = one(T) - u
    dpoly = muladd(u, muladd(u, muladd(u, muladd(u, muladd(u, T(_CM04_D5), T(_CM04_D4)), T(_CM04_D3)), T(_CM04_D2)), T(_CM04_D1)), T(_CM04_D0))
    return αD * T(1//4) * (h⁻¹ * h⁻¹) * s * dpoly
end
@inline radial_gradient_factor(kernel::SPHKernelInstance{<:WendlandCM04}, q, dᵢⱼ) =
    radial_gradient_factor(kernel, q)

@inline ∇Wᵢⱼ(kernel::SPHKernelInstance{<:WendlandCM04}, q, xᵢⱼ) = radial_gradient_factor(kernel, q) * xᵢⱼ

@inline function kernel_value_and_radial_factor(kernel::SPHKernelInstance{<:WendlandCM04}, q::T) where {T}
    (; h⁻¹, αD) = kernel
    u = q * T(1//2)
    s = one(T) - u
    poly = muladd(u, muladd(u, muladd(u, muladd(u, muladd(u, muladd(u, T(_CM04_C6), T(_CM04_C5)), T(_CM04_C4)), T(_CM04_C3)), T(_CM04_C2)), T(2)), one(T))
    dpoly = muladd(u, muladd(u, muladd(u, muladd(u, muladd(u, T(_CM04_D5), T(_CM04_D4)), T(_CM04_D3)), T(_CM04_D2)), T(_CM04_D1)), T(_CM04_D0))
    return αD * (s * s) * poly, αD * T(1//4) * (h⁻¹ * h⁻¹) * s * dpoly
end
@inline kernel_value_and_radial_factor(kernel::SPHKernelInstance{<:WendlandCM04}, q, dᵢⱼ) =
    kernel_value_and_radial_factor(kernel, q)

@inline function kernel_value_and_gradient(kernel::SPHKernelInstance{<:WendlandCM04}, q, xᵢⱼ)
    value, factor = kernel_value_and_radial_factor(kernel, q)
    return value, factor * xᵢⱼ
end

@inline function Wᵢⱼ(kernel::SPHKernelInstance{<:CubicSpline}, q::T) where {T}
    (; αD) = kernel
    q² = q * q
    w_in = αD * muladd(muladd(T(3//4), q, T(-3//2)), q², one(T))
    q₂ = T(2) - q
    w_out = αD * T(1//4) * q₂ * q₂ * q₂
    in_inner = (zero(T) <= q) & (q <= one(T))
    in_outer = (one(T) < q) & (q <= T(2))
    return ifelse(in_inner, w_in, ifelse(in_outer, w_out, zero(T)))
end

@inline function radial_gradient_factor(kernel::SPHKernelInstance{<:CubicSpline}, q::T, dᵢⱼ::T) where {T}
    (; h⁻¹, αD, η²) = kernel
    dWdq_in = αD * q * muladd(T(9//4), q, T(-3))
    q₂ = T(2) - q
    dWdq_out = αD * T(-3//4) * (q₂ * q₂)
    in_inner = (zero(T) <= q) & (q <= one(T))
    in_outer = (one(T) < q) & (q <= T(2))
    dWdq = ifelse(in_inner, dWdq_in, ifelse(in_outer, dWdq_out, zero(T)))
    # Chain rule: ∇W = (dW/dq) * (∇q), where ∇q = xᵢⱼ / ((r + η²) * h).
    # Divide once in scalar form before scaling the displacement vector.
    return dWdq * h⁻¹ / (dᵢⱼ + η²)
end

@inline ∇Wᵢⱼ(kernel::SPHKernelInstance{<:CubicSpline}, q::T, xᵢⱼ, dᵢⱼ) where {T} =
    radial_gradient_factor(kernel, q, dᵢⱼ) * xᵢⱼ

@inline ∇Wᵢⱼ(kernel::SPHKernelInstance{<:CubicSpline}, q::T, xᵢⱼ) where {T} =
    ∇Wᵢⱼ(kernel, q, xᵢⱼ, norm(xᵢⱼ))

@inline ∇Wᵢⱼ(kernel, q, xᵢⱼ, dᵢⱼ) = ∇Wᵢⱼ(kernel, q, xᵢⱼ)

@inline function kernel_value_and_radial_factor(kernel::SPHKernelInstance{<:WendlandC2}, q::T) where {T}
    s = muladd(-q, T(1//2), one(T))
    s² = s * s
    value = kernel.αD * s² * s² * muladd(T(2), q, one(T))
    factor = kernel.αD_grad_fused * (s² * s)
    return value, factor
end
@inline kernel_value_and_radial_factor(kernel::SPHKernelInstance{<:WendlandC2}, q, dᵢⱼ) =
    kernel_value_and_radial_factor(kernel, q)

@inline function kernel_value_and_gradient(kernel::SPHKernelInstance{<:WendlandC2}, q, xᵢⱼ)
    value, factor = kernel_value_and_radial_factor(kernel, q)
    return value, factor * xᵢⱼ
end

@inline function kernel_value_and_radial_factor(kernel::SPHKernelInstance{<:CubicSpline}, q::T, dᵢⱼ::T) where {T}
    (; h⁻¹, αD, η²) = kernel
    q² = q * q
    w_in = αD * muladd(muladd(T(3//4), q, T(-3//2)), q², one(T))
    dWdq_in = αD * q * muladd(T(9//4), q, T(-3))
    q₂ = T(2) - q
    q₂² = q₂ * q₂
    w_out = αD * T(1//4) * q₂² * q₂
    dWdq_out = αD * T(-3//4) * q₂²
    in_inner = (zero(T) <= q) & (q <= one(T))
    in_outer = (one(T) < q) & (q <= T(2))
    value = ifelse(in_inner, w_in, ifelse(in_outer, w_out, zero(T)))
    dWdq = ifelse(in_inner, dWdq_in, ifelse(in_outer, dWdq_out, zero(T)))
    return value, dWdq * h⁻¹ / (dᵢⱼ + η²)
end

@inline function kernel_value_and_gradient(kernel::SPHKernelInstance{<:CubicSpline}, q::T, xᵢⱼ, dᵢⱼ) where {T}
    value, factor = kernel_value_and_radial_factor(kernel, q, dᵢⱼ)
    return value, factor * xᵢⱼ
end

@inline kernel_value_and_gradient(kernel::SPHKernelInstance{<:CubicSpline}, q::T, xᵢⱼ) where {T} =
    kernel_value_and_gradient(kernel, q, xᵢⱼ, norm(xᵢⱼ))

@inline kernel_value_and_gradient(kernel, q, xᵢⱼ) = (Wᵢⱼ(kernel, q), ∇Wᵢⱼ(kernel, q, xᵢⱼ))
@inline kernel_value_and_gradient(kernel, q, xᵢⱼ, dᵢⱼ) = kernel_value_and_gradient(kernel, q, xᵢⱼ)

#---------------------------------------------------------------
# Tensile Corrections for specific kernels
#---------------------------------------------------------------
@inline function tensile_correction(instance::SPHKernelInstance{<:AbstractWendlandKernel}, Pᵢ, ρᵢ, Pⱼ, ρⱼ, q, dx)
     return zero(eltype(q))
end

@inline function tensile_correction(instance::SPHKernelInstance{<:CubicSpline}, Pᵢ, ρᵢ, Pⱼ, ρⱼ, q, q_dx; n = 4)
    eps_val = instance.kernel.eps

    Wij_q  = Wᵢⱼ(instance, q)
    Wij_dx = Wᵢⱼ(instance, q_dx)

    return eps_val * ( ((Pᵢ/ρᵢ^2) + (Pⱼ/ρⱼ^2)) * (Wij_q / Wij_dx)^n )
end

# Keep custom kernels on their established API; built-in cubic splines can
# reuse the reciprocals already loaded by the cached interaction path.
@inline tensile_correction(instance, Pᵢ, ρᵢ, Pⱼ, ρⱼ, q, dx, ρᵢ⁻¹, ρⱼ⁻¹) =
    tensile_correction(instance, Pᵢ, ρᵢ, Pⱼ, ρⱼ, q, dx)

@inline function tensile_correction(instance::SPHKernelInstance{<:CubicSpline}, Pᵢ, ρᵢ, Pⱼ, ρⱼ, q, q_dx, ρᵢ⁻¹, ρⱼ⁻¹; n = 4)
    Wij_q = Wᵢⱼ(instance, q)
    Wij_dx = Wᵢⱼ(instance, q_dx)
    return instance.kernel.eps * ((Pᵢ * ρᵢ⁻¹^2 + Pⱼ * ρⱼ⁻¹^2) * (Wij_q / Wij_dx)^n)
end


end # module
