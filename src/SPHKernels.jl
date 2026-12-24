module SPHKernels

using LinearAlgebra
using FastPow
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
end

function SPHKernelInstance{D,T}(
    kernel::KernelType;
    dx::Union{T,Nothing}=nothing,
    h::Union{T,Nothing}=nothing,
    k::T = T(2.0)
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
    αD   = _αD(KernelType, Val(D), h₀)
    η²   = (0.01*h₀)^2

    return SPHKernelInstance{KernelType,D,T}(
        kernel=kernel, k=k,
        h=h₀, h⁻¹=h₀⁻¹,
        H=H, H⁻¹=H⁻¹, H²=H²,
        αD=αD, η²=η²
    )
end

# Kernel Evaluation Functions
@inline function Wᵢⱼ(kernel::SPHKernelInstance{<:WendlandC0}, q::T) where {T}
    (; αD) = kernel
    s = one(T) - q * T(1//2)
    return αD * s * s
end

@inline function ∇Wᵢⱼ(kernel::SPHKernelInstance{<:WendlandC0}, q::T, xᵢⱼ) where {T}
    (; h⁻¹, αD, η²) = kernel
    s = one(T) - q * T(1//2)
    dWdr = -αD * s * h⁻¹
    return dWdr * xᵢⱼ / (norm(xᵢⱼ) + η²)
end

@inline function Wᵢⱼ(kernel::SPHKernelInstance{<:WendlandC2}, q::T) where {T}
    (; αD) = kernel
    return αD * (1 - q/2)^4 * (2q + 1)
end

@inline function ∇Wᵢⱼ(kernel::SPHKernelInstance{<:WendlandC2}, q::T, xᵢⱼ) where {T}
    (; h, αD, η²) = kernel
    # Subhan Allah, if this math is correct, then η² can be avoided
    # denom = (q * h + η²)
    # factor = αD * 5 * (q - 2)^3 * q / (8 * h * denom)
    factor = αD * 5 * (q - 2)^3 / (8 * h * h)
    return factor * xᵢⱼ
end

@inline function Wᵢⱼ(kernel::SPHKernelInstance{<:WendlandC4}, q::T) where {T}
    (; αD) = kernel
    u = q * T(1//2)
    s = one(T) - u
    s² = s * s
    s⁶ = s² * s² * s²
    return αD * s⁶ * muladd(muladd(T(35//3), u, T(6)), u, one(T))
end

@inline function ∇Wᵢⱼ(kernel::SPHKernelInstance{<:WendlandC4}, q::T, xᵢⱼ) where {T}
    (; h⁻¹, αD) = kernel
    u = q * T(1//2)
    s = one(T) - u
    s² = s * s
    s⁵ = s² * s² * s
    factor = -αD * T(14//3) * (h⁻¹ * h⁻¹) * s⁵ * muladd(T(5), u, one(T))
    return factor * xᵢⱼ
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

@inline function ∇Wᵢⱼ(kernel::SPHKernelInstance{<:WendlandC6}, q::T, xᵢⱼ) where {T}
    (; h⁻¹, αD) = kernel
    u = q * T(1//2)
    s = one(T) - u
    s² = s * s
    s⁷ = s² * s² * s² * s
    factor = -αD * T(11//2) * (h⁻¹ * h⁻¹) * s⁷ * muladd(muladd(T(16), u, T(7)), u, one(T))
    return factor * xᵢⱼ
end

@inline function Wᵢⱼ(kernel::SPHKernelInstance{<:WendlandCM05}, q::T) where {T}
    (; αD) = kernel
    u = q * T(1//2)
    if u <= zero(T)
        return αD
    elseif u >= one(T)
        return zero(T)
    end
    u² = u * u
    rt = sqrt(one(T) - u²)
    val = muladd(T(6.5), u², one(T)) * rt + T(1.5) * u² * (T(4) + u²) * log(u / (one(T) + rt))
    return αD * val
end

@inline function ∇Wᵢⱼ(kernel::SPHKernelInstance{<:WendlandCM05}, q::T, xᵢⱼ) where {T}
    (; h⁻¹, αD) = kernel
    u = q * T(1//2)
    if u <= zero(T) || u >= one(T)
        return zero(xᵢⱼ)
    end
    u² = u * u
    rt = sqrt(one(T) - u²)
    factor = αD * T(1//4) * (h⁻¹ * h⁻¹) * (T(18) * rt + T(6) * (T(2) + u²) * log(u / (one(T) + rt)))
    return factor * xᵢⱼ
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

@inline function ∇Wᵢⱼ(kernel::SPHKernelInstance{<:WendlandCM04}, q::T, xᵢⱼ) where {T}
    (; h⁻¹, αD) = kernel
    u = q * T(1//2)
    s = one(T) - u
    dpoly = muladd(u, muladd(u, muladd(u, muladd(u, muladd(u, T(_CM04_D5), T(_CM04_D4)), T(_CM04_D3)), T(_CM04_D2)), T(_CM04_D1)), T(_CM04_D0))
    factor = αD * T(1//4) * (h⁻¹ * h⁻¹) * s * dpoly
    return factor * xᵢⱼ
end

@inline function Wᵢⱼ(kernel::SPHKernelInstance{<:CubicSpline}, q::T) where {T}
    (; αD) = kernel
    if q <= 1
        return αD * (1 - (3/2) * q^2 + (3/4) * q^3)
    elseif q <= 2
        return αD * (1/4) * (2 - q)^3
    else
        return zero(T)
    end
end

@inline function ∇Wᵢⱼ(kernel::SPHKernelInstance{<:CubicSpline}, q::T, xᵢⱼ) where {T}
    (; h, h⁻¹, αD, η²) = kernel
    # r = norm(xᵢⱼ)
    # inv_r_h = 1/(r + η²)  # η² is a small regularization to avoid division by zero
    
    if 0 <= q <= 1
        dWdq = αD * (-3*q + (9/4)*q^2)
    elseif 1 < q <= 2
        dWdq = αD * (-3/4)*(2 - q)^2
    else
        dWdq = zero(T)
    end
    
    # Chain rule: ∇W = (dW/dq) * (∇q)
    # Where ∇q = xᵢⱼ/(r*h)
    return dWdq * h⁻¹ * xᵢⱼ / (norm(xᵢⱼ) + η²)
end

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


end # module
