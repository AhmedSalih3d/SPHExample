#---------------------------------------------------------------
# Newton's 3rd Law Half-Stencil Warp-Subgroup Interactions
#---------------------------------------------------------------

"""
    symmetric_interactions_supported(kernel, diffusion, viscosity) -> Bool

Whether the opt-in Newton's-3rd-law half-stencil interaction kernel
(`symmetric_interaction_kernel!`) is implemented for this combination:
2D/3D `Float32` `WendlandC2`, zero/linear density diffusion, and
zero/artificial/laminar viscosity.
"""
symmetric_interactions_supported(kernel, diffusion, viscosity) = false
function symmetric_interactions_supported(::SPHKernelInstance{<:WendlandC2, D, Float32},
                                          ::Union{ZeroDensityDiffusion, LinearDensityDiffusion, ZeroGravityLinearDensityDiffusion},
                                          ::Union{ZeroViscosity, ArtificialViscosity, Laminar}) where {D}
    return D in (2, 3)
end

const SYMMETRIC_GROUP_SIZE = 4
const SYMMETRIC_LANES_PER_PARTICLE = 8
const SYMMETRIC_DEFAULT_THREADS = 128

"""
    symmetric_interaction_blocks(n, threads = SYMMETRIC_DEFAULT_THREADS, group_size = Val(SYMMETRIC_GROUP_SIZE)) -> Int

Grid block count for `launch_symmetric_interactions!` on `n` particles.
Each 32-thread warp processes `P` (`4` or `8`) consecutive cell-sorted
particles across `32 ÷ P` neighbor lanes.
"""
@inline function symmetric_interaction_blocks(n::Integer, threads::Integer = SYMMETRIC_DEFAULT_THREADS,
                                              ::Val{P} = Val(SYMMETRIC_GROUP_SIZE)) where {P}
    n <= 0 && return 0
    warps_per_block = max(1, Int(threads) ÷ 32)
    return cld(cld(Int(n), P), warps_per_block)
end

@inline _shfl_down_vec(v::SVector{D, Float32}, delta::Int32) where {D} =
    SVector{D, Float32}(ntuple(k -> CUDA.shfl_down_sync(FULL_MASK, @inbounds(v[k]), delta), Val(D)))

@inline function _red_add_global_f32_ptr!(ptr::UInt64, val::Float32)
    Base.llvmcall(
        ("""
         define void @entry(i64 %p, float %v) alwaysinline {
             call void asm sideeffect "red.relaxed.gpu.global.add.f32 [\$0], \$1;", "l,f"(i64 %p, float %v)
             ret void
         }
         """, "entry"),
        Nothing, Tuple{UInt64, Float32}, ptr, val)
    return nothing
end

@inline function _red_add_acc!(acc::CuDeviceVector{SVector{2, Float32}, 1}, idx::Int32, v::SVector{2, Float32})
    base = UInt64(reinterpret(UInt, pointer(acc, idx)))
    _red_add_global_f32_ptr!(base, v[1])
    _red_add_global_f32_ptr!(base + UInt64(4), v[2])
    return nothing
end

@inline function _red_add_acc!(acc::CuDeviceVector{SVector{3, Float32}, 1}, idx::Int32, v::SVector{3, Float32})
    base = UInt64(reinterpret(UInt, pointer(acc, idx)))
    _red_add_global_f32_ptr!(base, v[1])
    _red_add_global_f32_ptr!(base + UInt64(4), v[2])
    _red_add_global_f32_ptr!(base + UInt64(8), v[3])
    return nothing
end

@inline function _red_add_acc!(acc::CuDeviceVector{AccRate{3, Float32}, 1}, idx::Int32, v::SVector{3, Float32})
    base = UInt64(reinterpret(UInt, pointer(acc, idx)))
    _red_add_global_f32_ptr!(base, v[1])
    _red_add_global_f32_ptr!(base + UInt64(4), v[2])
    _red_add_global_f32_ptr!(base + UInt64(8), v[3])
    return nothing
end

@inline function _red_add_rate!(dr::CuDeviceVector{Float32, 1}, idx::Int32, val::Float32)
    _red_add_global_f32_ptr!(UInt64(reinterpret(UInt, pointer(dr, idx))), val)
    return nothing
end

@inline function _red_add_rate!(dr::AccRateRateView{3, Float32}, idx::Int32, val::Float32)
    base = UInt64(reinterpret(UInt, pointer(dr.data, idx)))
    _red_add_global_f32_ptr!(base + UInt64(12), val)
    return nothing
end

# Unified 16-byte AccRate{3, Float32} scatter hits a single aligned cache sector
# for (ax, ay, az, dρdt), halving L2 writeback lines compared to split arrays.
@inline function _red_add_both!(acc::CuDeviceVector{AccRate{3, Float32}, 1}, dr, idx::Int32,
                                v::SVector{3, Float32}, val::Float32)
    base = UInt64(reinterpret(UInt, pointer(acc, idx)))
    _red_add_global_f32_ptr!(base, v[1])
    _red_add_global_f32_ptr!(base + UInt64(4), v[2])
    _red_add_global_f32_ptr!(base + UInt64(8), v[3])
    _red_add_global_f32_ptr!(base + UInt64(12), val)
    return nothing
end

@inline function _red_add_both!(acc, dr, idx::Int32, v::SVector{D, Float32}, val::Float32) where {D}
    _red_add_acc!(acc, idx, v)
    _red_add_rate!(dr, idx, val)
    return nothing
end

@inline function _red_add_rate_only!(acc::CuDeviceVector{AccRate{3, Float32}, 1}, dr, idx::Int32, val::Float32)
    base = UInt64(reinterpret(UInt, pointer(acc, idx)))
    _red_add_global_f32_ptr!(base + UInt64(12), val)
    return nothing
end

@inline function _red_add_rate_only!(acc, dr, idx::Int32, val::Float32)
    _red_add_rate!(dr, idx, val)
    return nothing
end

#---------------------------------------------------------------
# Parameterized warp-subgroup shuffle helpers (P = 4 or P = 8)
#---------------------------------------------------------------

@inline function _sym_sub_reduce_both(f_j::SVector{D, Float32}, d_j::Float32, ::Val{4}) where {D}
    f_j = f_j + _shfl_down_vec(f_j, Int32(2))
    d_j = d_j + CUDA.shfl_down_sync(FULL_MASK, d_j, Int32(2))
    f_j = f_j + _shfl_down_vec(f_j, Int32(1))
    d_j = d_j + CUDA.shfl_down_sync(FULL_MASK, d_j, Int32(1))
    return f_j, d_j
end

@inline function _sym_sub_reduce_both(f_j::SVector{D, Float32}, d_j::Float32, ::Val{8}) where {D}
    f_j = f_j + _shfl_down_vec(f_j, Int32(4))
    d_j = d_j + CUDA.shfl_down_sync(FULL_MASK, d_j, Int32(4))
    f_j = f_j + _shfl_down_vec(f_j, Int32(2))
    d_j = d_j + CUDA.shfl_down_sync(FULL_MASK, d_j, Int32(2))
    f_j = f_j + _shfl_down_vec(f_j, Int32(1))
    d_j = d_j + CUDA.shfl_down_sync(FULL_MASK, d_j, Int32(1))
    return f_j, d_j
end

@inline function _sym_sub_reduce_acc(f_j::SVector{D, Float32}, ::Val{4}) where {D}
    f_j = f_j + _shfl_down_vec(f_j, Int32(2))
    f_j = f_j + _shfl_down_vec(f_j, Int32(1))
    return f_j
end

@inline function _sym_sub_reduce_acc(f_j::SVector{D, Float32}, ::Val{8}) where {D}
    f_j = f_j + _shfl_down_vec(f_j, Int32(4))
    f_j = f_j + _shfl_down_vec(f_j, Int32(2))
    f_j = f_j + _shfl_down_vec(f_j, Int32(1))
    return f_j
end

@inline function _sym_sub_reduce_dr(d_j::Float32, ::Val{4})
    d_j = d_j + CUDA.shfl_down_sync(FULL_MASK, d_j, Int32(2))
    d_j = d_j + CUDA.shfl_down_sync(FULL_MASK, d_j, Int32(1))
    return d_j
end

@inline function _sym_sub_reduce_dr(d_j::Float32, ::Val{8})
    d_j = d_j + CUDA.shfl_down_sync(FULL_MASK, d_j, Int32(4))
    d_j = d_j + CUDA.shfl_down_sync(FULL_MASK, d_j, Int32(2))
    d_j = d_j + CUDA.shfl_down_sync(FULL_MASK, d_j, Int32(1))
    return d_j
end

@inline function _sym_lane_reduce_both(acc_i::SVector{D, Float32}, dr_i::Float32, ::Val{4}) where {D}
    acc_i = acc_i + _shfl_down_vec(acc_i, Int32(4))
    dr_i  = dr_i  + CUDA.shfl_down_sync(FULL_MASK, dr_i,  Int32(4))
    acc_i = acc_i + _shfl_down_vec(acc_i, Int32(8))
    dr_i  = dr_i  + CUDA.shfl_down_sync(FULL_MASK, dr_i,  Int32(8))
    acc_i = acc_i + _shfl_down_vec(acc_i, Int32(16))
    dr_i  = dr_i  + CUDA.shfl_down_sync(FULL_MASK, dr_i,  Int32(16))
    return acc_i, dr_i
end

@inline function _sym_lane_reduce_both(acc_i::SVector{D, Float32}, dr_i::Float32, ::Val{8}) where {D}
    acc_i = acc_i + _shfl_down_vec(acc_i, Int32(8))
    dr_i  = dr_i  + CUDA.shfl_down_sync(FULL_MASK, dr_i,  Int32(8))
    acc_i = acc_i + _shfl_down_vec(acc_i, Int32(16))
    dr_i  = dr_i  + CUDA.shfl_down_sync(FULL_MASK, dr_i,  Int32(16))
    return acc_i, dr_i
end

@inline function _sym_lane_reduce_acc(acc_i::SVector{D, Float32}, ::Val{4}) where {D}
    acc_i = acc_i + _shfl_down_vec(acc_i, Int32(4))
    acc_i = acc_i + _shfl_down_vec(acc_i, Int32(8))
    acc_i = acc_i + _shfl_down_vec(acc_i, Int32(16))
    return acc_i
end

@inline function _sym_lane_reduce_acc(acc_i::SVector{D, Float32}, ::Val{8}) where {D}
    acc_i = acc_i + _shfl_down_vec(acc_i, Int32(8))
    acc_i = acc_i + _shfl_down_vec(acc_i, Int32(16))
    return acc_i
end

@inline function _sym_sub_or(m::UInt32, ::Val{4})
    m |= CUDA.shfl_xor_sync(FULL_MASK, m, Int32(2))
    m |= CUDA.shfl_xor_sync(FULL_MASK, m, Int32(1))
    return m
end

@inline function _sym_sub_or(m::UInt32, ::Val{8})
    m |= CUDA.shfl_xor_sync(FULL_MASK, m, Int32(4))
    m |= CUDA.shfl_xor_sync(FULL_MASK, m, Int32(2))
    m |= CUDA.shfl_xor_sync(FULL_MASK, m, Int32(1))
    return m
end

@inline function _sym_sub_or(m::UInt64, ::Val{P}) where {P}
    lo = _sym_sub_or(unsafe_trunc(UInt32, m), Val(P))
    hi = _sym_sub_or(unsafe_trunc(UInt32, m >> 32), Val(P))
    return UInt64(lo) | (UInt64(hi) << 32)
end

@inline function _sym_sub_minmax(lo::Int32, hi::Int32, ::Val{4})
    lo = min(lo, CUDA.shfl_xor_sync(FULL_MASK, lo, Int32(2)))
    hi = max(hi, CUDA.shfl_xor_sync(FULL_MASK, hi, Int32(2)))
    lo = min(lo, CUDA.shfl_xor_sync(FULL_MASK, lo, Int32(1)))
    hi = max(hi, CUDA.shfl_xor_sync(FULL_MASK, hi, Int32(1)))
    return lo, hi
end

@inline function _sym_sub_minmax(lo::Int32, hi::Int32, ::Val{8})
    lo = min(lo, CUDA.shfl_xor_sync(FULL_MASK, lo, Int32(4)))
    hi = max(hi, CUDA.shfl_xor_sync(FULL_MASK, hi, Int32(4)))
    lo = min(lo, CUDA.shfl_xor_sync(FULL_MASK, lo, Int32(2)))
    hi = max(hi, CUDA.shfl_xor_sync(FULL_MASK, hi, Int32(2)))
    lo = min(lo, CUDA.shfl_xor_sync(FULL_MASK, lo, Int32(1)))
    hi = max(hi, CUDA.shfl_xor_sync(FULL_MASK, hi, Int32(1)))
    return lo, hi
end

@inline _sym_sub_mask(l::Int32, ::Val{4}) = UInt32(0xf) << (l << Int32(2))
@inline _sym_sub_mask(l::Int32, ::Val{8}) = UInt32(0xff) << (l << Int32(3))
@inline _sym_p_lane(lane::Int32, ::Val{4}) = (lane & Int32(3), lane >> Int32(2))
@inline _sym_p_lane(lane::Int32, ::Val{8}) = (lane & Int32(7), lane >> Int32(3))

@inline function _sym_warp_cell_range(c::Int32, valid_i::Bool, p_lo::Int32, hi_bound::Int32,
                                      ::Val{P}, ::Val{FrozenParticles}) where {P, FrozenParticles}
    if FrozenParticles
        active = valid_i & (c > Int32(1))
        return _sym_sub_minmax(active ? c : typemax(Int32), active ? c : Int32(0), Val(P))
    elseif p_lo <= hi_bound
        cmn = CUDA.shfl_sync(FULL_MASK, c, Int32(1))
        last_p = min(Int32(P - 1), hi_bound - p_lo)
        cmx = CUDA.shfl_sync(FULL_MASK, c, last_p + Int32(1))
        return cmn, cmx
    else
        return Int32(2), Int32(0)
    end
end

#---------------------------------------------------------------
# Hoisted SphClip helpers (finiteness & dz-plane hoisted out of row loop)
#---------------------------------------------------------------

@inline _sym_finite_rel(rel::SVector{2, Float32}) =
    GPUCellGrid._is_finite_bits(rel[1]) & GPUCellGrid._is_finite_bits(rel[2])
@inline _sym_finite_rel(rel::SVector{3, Float32}) =
    GPUCellGrid._is_finite_bits(rel[1]) & GPUCellGrid._is_finite_bits(rel[2]) & GPUCellGrid._is_finite_bits(rel[3])

@inline function _sym_row_xbounds_from_ryz2(rel_x::Float32, r_yz2::Float32, H²::Float32,
                                            mx::Float32, inv_sx::Float32, Rx::Int32, rel_ok::Bool)
    rel_ok || return -Rx, Rx
    r_yz2 > H² && return Int32(1), Int32(0)
    rx_max = CUDA.sqrt(max(0.0f0, H² - r_yz2)) + mx
    rx_f = Float32(Rx)
    lo_f = clamp((rel_x - rx_max) * inv_sx, -rx_f, rx_f + 1.0f0)
    hi_f = clamp((rel_x + rx_max) * inv_sx, -rx_f - 1.0f0, rx_f)
    (GPUCellGrid._is_finite_bits(lo_f) & GPUCellGrid._is_finite_bits(hi_f)) || return -Rx, Rx
    dx_lo = clamp(unsafe_trunc(Int32, ceil(lo_f)), -Rx, Rx + Int32(1))
    dx_hi = clamp(unsafe_trunc(Int32, floor(hi_f)), -Rx - Int32(1), Rx)
    return dx_lo, dx_hi
end

@inline function _sym_sub_clip_xbounds(valid_i::Bool, dx_lo_p::Int32, dx_hi_p::Int32, Rx::Int32, ::Val{P}) where {P}
    ok = valid_i & (dx_lo_p <= dx_hi_p)
    return _sym_sub_minmax(ok ? dx_lo_p : (Rx + Int32(1)), ok ? dx_hi_p : (-Rx - Int32(1)), Val(P))
end

#---------------------------------------------------------------
# Pair evaluation kernels (general, Fluid-Fluid, Fluid-Wall, Wall-Wall)
#---------------------------------------------------------------

@inline function _symmetric_eos(rho::Float32, inv_rho0::Float32, Cb::Float32, p_bg::Float32, ::Val{HasBg}) where {HasBg}
    r = rho * inv_rho0
    r2 = r * r
    r4 = r2 * r2
    p = Cb * (r4 * r2 * r - 1.0f0)
    return HasBg ? (p + p_bg) : p
end

@inline _symmetric_pressure(::Nothing, j::Int32, rho::Float32, inv_rho0::Float32, Cb::Float32, p_bg::Float32, has_bg::Val) =
    _symmetric_eos(rho, inv_rho0, Cb, p_bg, has_bg)
@inline _symmetric_pressure(cache, j::Int32, rho::Float32, inv_rho0::Float32, Cb::Float32, p_bg::Float32, has_bg::Val) =
    @inbounds cache[j]

@inline function _symmetric_pair_eval(
    xᵢⱼ::SVector{D, Float32}, r2::Float32,
    vᵢ::SVector{D, Float32}, ρᵢ::Float32, ρᵢ⁻¹::Float32, Pᵢ::Float32, wallᵢ::Bool, forceᵢ::Bool,
    vⱼ::SVector{D, Float32}, ρⱼ::Float32, ρⱼ⁻¹::Float32, Pⱼ::Float32, wallⱼ::Bool, forceⱼ::Bool,
    SimDensityDiffusion, SimViscosity,
    h::Float32, h⁻¹::Float32, η²::Float32, αD_grad::Float32,
    m₀::Float32, c₀::Float32, visc_coeff::Float32,
    diff_coeff::Float32, hydro_coeff::Float32,
    boundary_visc_factor::Float32, ::Val{UnitBoundaryVisc}, ::Val{TrackSignal}
) where {D, UnitBoundaryVisc, TrackSignal}
    d = CUDA.sqrt(r2)
    q = d * h⁻¹
    qm2 = q - 2.0f0
    rf = αD_grad * (qm2 * qm2 * qm2)
    inv_d2 = 1.0f0 / (r2 + η²)

    vᵢⱼ = vᵢ - vⱼ
    v_dot_x = dot(vᵢⱼ, xᵢⱼ)
    pr = TrackSignal ? (v_dot_x * inv_d2) : 0.0f0

    sym = rf * v_dot_x
    wall_pair = wallᵢ & wallⱼ
    c_scale = wall_pair ? 0.0f0 : (m₀ * sym)
    dᵢ = c_scale * (ρᵢ * ρⱼ⁻¹)
    dⱼ = c_scale * (ρⱼ * ρᵢ⁻¹)

    if SimDensityDiffusion isa LinearDensityDiffusion
        if (!wallᵢ) & (!wallⱼ)
            diff_rho = (ρⱼ - ρᵢ) - hydro_coeff * xᵢⱼ[D]
            contr = -(2.0f0 * diff_rho * inv_d2) * rf * r2
            D_ij = diff_coeff * (0.5f0 * (ρᵢ⁻¹ + ρⱼ⁻¹)) * contr
            dᵢ += D_ij
            dⱼ -= D_ij
        end
    elseif SimDensityDiffusion isa ZeroGravityLinearDensityDiffusion
        diff_rho = ρⱼ - ρᵢ
        contr = -(2.0f0 * diff_rho * inv_d2) * rf * r2
        D_ij = diff_coeff * (0.5f0 * (ρᵢ⁻¹ + ρⱼ⁻¹)) * contr
        dᵢ += D_ij
        dⱼ -= D_ij
    end

    if forceᵢ | forceⱼ
        Pfac = (Pᵢ + Pⱼ) * (ρᵢ⁻¹ * ρⱼ⁻¹)
        if SimViscosity isa Val{ArtificialViscosity}
            visc = 0.0f0
            if v_dot_x < 0.0f0
                mean_rho = 0.5f0 * (ρᵢ + ρⱼ)
                mu = h * v_dot_x * inv_d2
                visc = -m₀ * (-visc_coeff * c₀ * mu) / mean_rho
                if !UnitBoundaryVisc && (wallᵢ | wallⱼ)
                    visc *= boundary_visc_factor
                end
            end
            f_vec = ((-m₀ * Pfac + visc) * rf) * xᵢⱼ
        elseif SimViscosity isa Val{Laminar}
            ∇W = rf * xᵢⱼ
            term = (4.0f0 * m₀ * visc_coeff * (rf * r2)) * inv_d2 / (ρᵢ + ρⱼ)
            f_vec = (-m₀ * Pfac) * ∇W + term * vᵢⱼ
        else
            f_vec = (-m₀ * Pfac * rf) * xᵢⱼ
        end
    else
        f_vec = zero(SVector{D, Float32})
    end
    return f_vec, dᵢ, dⱼ, pr
end

# Pure Fluid-Fluid pair: zero type/wall/boundary-force branches.
@inline function _symmetric_ff_pair(
    xᵢⱼ::SVector{D, Float32}, r2::Float32,
    vᵢ::SVector{D, Float32}, ρᵢ::Float32, ρᵢ⁻¹::Float32, Pᵢ::Float32,
    vⱼ::SVector{D, Float32}, ρⱼ::Float32, ρⱼ⁻¹::Float32, Pⱼ::Float32,
    SimDensityDiffusion, SimViscosity,
    h::Float32, h⁻¹::Float32, η²::Float32, αD_grad::Float32,
    m₀::Float32, c₀::Float32, visc_coeff::Float32,
    diff_coeff::Float32, hydro_coeff::Float32, ::Val{TrackSignal}
) where {D, TrackSignal}
    d = CUDA.sqrt(r2)
    q = d * h⁻¹
    qm2 = q - 2.0f0
    rf = αD_grad * (qm2 * qm2 * qm2)
    inv_d2 = 1.0f0 / (r2 + η²)

    vᵢⱼ = vᵢ - vⱼ
    v_dot_x = dot(vᵢⱼ, xᵢⱼ)
    pr = TrackSignal ? (v_dot_x * inv_d2) : 0.0f0

    c_scale = m₀ * (rf * v_dot_x)
    dᵢ = c_scale * (ρᵢ * ρⱼ⁻¹)
    dⱼ = c_scale * (ρⱼ * ρᵢ⁻¹)

    if SimDensityDiffusion isa LinearDensityDiffusion
        diff_rho = (ρⱼ - ρᵢ) - hydro_coeff * xᵢⱼ[D]
        contr = -(2.0f0 * diff_rho * inv_d2) * rf * r2
        D_ij = diff_coeff * (0.5f0 * (ρᵢ⁻¹ + ρⱼ⁻¹)) * contr
        dᵢ += D_ij
        dⱼ -= D_ij
    elseif SimDensityDiffusion isa ZeroGravityLinearDensityDiffusion
        diff_rho = ρⱼ - ρᵢ
        contr = -(2.0f0 * diff_rho * inv_d2) * rf * r2
        D_ij = diff_coeff * (0.5f0 * (ρᵢ⁻¹ + ρⱼ⁻¹)) * contr
        dᵢ += D_ij
        dⱼ -= D_ij
    end

    Pfac = (Pᵢ + Pⱼ) * (ρᵢ⁻¹ * ρⱼ⁻¹)
    if SimViscosity isa Val{ArtificialViscosity}
        visc = 0.0f0
        if v_dot_x < 0.0f0
            mean_rho = 0.5f0 * (ρᵢ + ρⱼ)
            mu = h * v_dot_x * inv_d2
            visc = -m₀ * (-visc_coeff * c₀ * mu) / mean_rho
        end
        f_vec = ((-m₀ * Pfac + visc) * rf) * xᵢⱼ
    elseif SimViscosity isa Val{Laminar}
        ∇W = rf * xᵢⱼ
        term = (4.0f0 * m₀ * visc_coeff * (rf * r2)) * inv_d2 / (ρᵢ + ρⱼ)
        f_vec = (-m₀ * Pfac) * ∇W + term * vᵢⱼ
    else
        f_vec = (-m₀ * Pfac * rf) * xᵢⱼ
    end
    return f_vec, dᵢ, dⱼ, pr
end

# Pure Fluid(i)-Wall(j) pair: no LinearDensityDiffusion, boundary_visc_factor always applies.
@inline function _symmetric_fw_pair(
    xᵢⱼ::SVector{D, Float32}, r2::Float32,
    vᵢ::SVector{D, Float32}, ρᵢ::Float32, ρᵢ⁻¹::Float32, Pᵢ::Float32,
    vⱼ::SVector{D, Float32}, ρⱼ::Float32, ρⱼ⁻¹::Float32, Pⱼ::Float32,
    SimDensityDiffusion, SimViscosity,
    h::Float32, h⁻¹::Float32, η²::Float32, αD_grad::Float32,
    m₀::Float32, c₀::Float32, visc_coeff::Float32,
    diff_coeff::Float32, boundary_visc_factor::Float32,
    ::Val{UnitBoundaryVisc}, ::Val{TrackSignal}
) where {D, UnitBoundaryVisc, TrackSignal}
    d = CUDA.sqrt(r2)
    q = d * h⁻¹
    qm2 = q - 2.0f0
    rf = αD_grad * (qm2 * qm2 * qm2)
    inv_d2 = 1.0f0 / (r2 + η²)

    vᵢⱼ = vᵢ - vⱼ
    v_dot_x = dot(vᵢⱼ, xᵢⱼ)
    pr = TrackSignal ? (v_dot_x * inv_d2) : 0.0f0

    c_scale = m₀ * (rf * v_dot_x)
    dᵢ = c_scale * (ρᵢ * ρⱼ⁻¹)
    dⱼ = c_scale * (ρⱼ * ρᵢ⁻¹)

    if SimDensityDiffusion isa ZeroGravityLinearDensityDiffusion
        diff_rho = ρⱼ - ρᵢ
        contr = -(2.0f0 * diff_rho * inv_d2) * rf * r2
        D_ij = diff_coeff * (0.5f0 * (ρᵢ⁻¹ + ρⱼ⁻¹)) * contr
        dᵢ += D_ij
        dⱼ -= D_ij
    end

    Pfac = (Pᵢ + Pⱼ) * (ρᵢ⁻¹ * ρⱼ⁻¹)
    if SimViscosity isa Val{ArtificialViscosity}
        visc = 0.0f0
        if v_dot_x < 0.0f0
            mean_rho = 0.5f0 * (ρᵢ + ρⱼ)
            mu = h * v_dot_x * inv_d2
            visc = -m₀ * (-visc_coeff * c₀ * mu) / mean_rho
            if !UnitBoundaryVisc
                visc *= boundary_visc_factor
            end
        end
        f_vec = ((-m₀ * Pfac + visc) * rf) * xᵢⱼ
    elseif SimViscosity isa Val{Laminar}
        ∇W = rf * xᵢⱼ
        term = (4.0f0 * m₀ * visc_coeff * (rf * r2)) * inv_d2 / (ρᵢ + ρⱼ)
        f_vec = (-m₀ * Pfac) * ∇W + term * vᵢⱼ
    else
        f_vec = (-m₀ * Pfac * rf) * xᵢⱼ
    end
    return f_vec, dᵢ, dⱼ, pr
end

# Pure Wall-Wall pair (only when BoundaryForces = true): pressure + viscosity only,
# zero continuity, zero LinearDensityDiffusion (ZeroGravityLinearDensityDiffusion handled too).
@inline function _symmetric_ww_pair(
    xᵢⱼ::SVector{D, Float32}, r2::Float32,
    vᵢ::SVector{D, Float32}, ρᵢ::Float32, ρᵢ⁻¹::Float32, Pᵢ::Float32,
    vⱼ::SVector{D, Float32}, ρⱼ::Float32, ρⱼ⁻¹::Float32, Pⱼ::Float32,
    SimDensityDiffusion, SimViscosity,
    h::Float32, h⁻¹::Float32, η²::Float32, αD_grad::Float32,
    m₀::Float32, c₀::Float32, visc_coeff::Float32,
    diff_coeff::Float32, boundary_visc_factor::Float32,
    ::Val{UnitBoundaryVisc}, ::Val{TrackSignal}
) where {D, UnitBoundaryVisc, TrackSignal}
    d = CUDA.sqrt(r2)
    q = d * h⁻¹
    qm2 = q - 2.0f0
    rf = αD_grad * (qm2 * qm2 * qm2)
    inv_d2 = 1.0f0 / (r2 + η²)

    vᵢⱼ = vᵢ - vⱼ
    v_dot_x = dot(vᵢⱼ, xᵢⱼ)
    pr = TrackSignal ? (v_dot_x * inv_d2) : 0.0f0

    dᵢ = 0.0f0
    if SimDensityDiffusion isa ZeroGravityLinearDensityDiffusion
        diff_rho = ρⱼ - ρᵢ
        contr = -(2.0f0 * diff_rho * inv_d2) * rf * r2
        dᵢ = diff_coeff * (0.5f0 * (ρᵢ⁻¹ + ρⱼ⁻¹)) * contr
    end

    Pfac = (Pᵢ + Pⱼ) * (ρᵢ⁻¹ * ρⱼ⁻¹)
    if SimViscosity isa Val{ArtificialViscosity}
        visc = 0.0f0
        if v_dot_x < 0.0f0
            mean_rho = 0.5f0 * (ρᵢ + ρⱼ)
            mu = h * v_dot_x * inv_d2
            visc = -m₀ * (-visc_coeff * c₀ * mu) / mean_rho
            if !UnitBoundaryVisc
                visc *= boundary_visc_factor
            end
        end
        f_vec = ((-m₀ * Pfac + visc) * rf) * xᵢⱼ
    elseif SimViscosity isa Val{Laminar}
        ∇W = rf * xᵢⱼ
        term = (4.0f0 * m₀ * visc_coeff * (rf * r2)) * inv_d2 / (ρᵢ + ρⱼ)
        f_vec = (-m₀ * Pfac) * ∇W + term * vᵢⱼ
    else
        f_vec = (-m₀ * Pfac * rf) * xᵢⱼ
    end
    return f_vec, dᵢ, pr
end

#---------------------------------------------------------------
# Row scan loops
#---------------------------------------------------------------

@inline function _symmetric_row_scan!(
    acc_i::SVector{D, Float32}, dr_i::Float32, pr_i::Float32,
    jlo::Int32, jhi::Int32, i::Int32, valid_i::Bool,
    xᵢ::SVector{D, Float32}, vᵢ::SVector{D, Float32}, ρᵢ::Float32, ρᵢ⁻¹::Float32, Pᵢ::Float32,
    wallᵢ::Bool, forceᵢ::Bool,
    p::Int32, l::Int32, sub_mask::UInt32,
    AccOut, dρdtI, Position, Velocity, Density, ParticleType, vel_rho, InvDensity, Pressure,
    SimDensityDiffusion, SimViscosity,
    H²::Float32, h::Float32, h⁻¹::Float32, η²::Float32, αD_grad::Float32,
    m₀::Float32, c₀::Float32, visc_coeff::Float32,
    ρ₀⁻¹::Float32, Cb::Float32, p_bg::Float32, diff_coeff::Float32, hydro_coeff::Float32,
    boundary_visc_factor::Float32, ::Val{UnitBoundaryVisc}, ::Val{HasBg},
    ::Val{BoundaryForces}, ::Val{FrozenParticles}, ::Val{CheckGt}, ::Val{TrackSignal}, ::Val{P}
) where {D, UnitBoundaryVisc, HasBg, BoundaryForces, FrozenParticles, CheckGt, TrackSignal, P}
    K = Int32(32 ÷ P)
    j_base = jlo
    while j_base <= jhi
        j = j_base + l
        in_bounds = j <= jhi
        hit = false
        xᵢⱼ = zero(SVector{D, Float32})
        r2 = 0.0f0
        if in_bounds
            xⱼ = load_vec(Position, j)
            xᵢⱼ = xᵢ - xⱼ
            r2 = dot(xᵢⱼ, xᵢⱼ)
            hit = CheckGt ? (valid_i & (j > i) & (r2 <= H²)) : (valid_i & (r2 <= H²))
        end
        ballot = CUDA.vote_ballot_sync(FULL_MASK, hit)
        if ballot != UInt32(0)
            f_j = zero(SVector{D, Float32})
            d_j = 0.0f0
            if hit
                @inbounds typeⱼ = ParticleType[j]
                if !FrozenParticles || typeⱼ != Frozen
                    wallⱼ = is_wall(typeⱼ)
                    forceⱼ = BoundaryForces | (typeⱼ == Fluid) | (typeⱼ == Floating)
                    if !(wallᵢ & wallⱼ & !BoundaryForces & !(SimDensityDiffusion isa ZeroGravityLinearDensityDiffusion))
                        if vel_rho isa AbstractVector{VelRhoP{2, Float32}}
                            vrⱼ = load_vel_rho(vel_rho, j)
                            vⱼ, ρⱼ, Pⱼ = vrⱼ.vel, vrⱼ.rho, vrⱼ.p
                        else
                            vⱼ, ρⱼ = load_neighbor_vel_rho(vel_rho, Velocity, Density, j)
                            Pⱼ = _symmetric_pressure(Pressure, j, ρⱼ, ρ₀⁻¹, Cb, p_bg, Val(HasBg))
                        end
                        ρⱼ⁻¹ = interaction_inverse_density(InvDensity, j, ρⱼ)
                        f_vec, dᵢ, dⱼ_val, pr = _symmetric_pair_eval(
                            xᵢⱼ, r2, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ, wallᵢ, forceᵢ,
                            vⱼ, ρⱼ, ρⱼ⁻¹, Pⱼ, wallⱼ, forceⱼ,
                            SimDensityDiffusion, SimViscosity,
                            h, h⁻¹, η², αD_grad, m₀, c₀, visc_coeff, diff_coeff, hydro_coeff,
                            boundary_visc_factor, Val(UnitBoundaryVisc), Val(TrackSignal))
                        if TrackSignal
                            pr_i = max(pr_i, pr)
                        end
                        if forceᵢ
                            acc_i += f_vec
                        end
                        dr_i += dᵢ
                        if forceⱼ
                            f_j = -f_vec
                        end
                        d_j = dⱼ_val
                    end
                end
            end
            f_j, d_j = _sym_sub_reduce_both(f_j, d_j, Val(P))
            if p == Int32(0) && ((ballot & sub_mask) != UInt32(0))
                if BoundaryForces
                    _red_add_both!(AccOut, dρdtI, j, f_j, d_j)
                else
                    if !iszero(f_j)
                        _red_add_acc!(AccOut, j, f_j)
                    end
                    if d_j != 0.0f0
                        _red_add_rate_only!(AccOut, dρdtI, j, d_j)
                    end
                end
            end
        end
        j_base += K
    end
    return acc_i, dr_i, pr_i
end

@inline function _symmetric_ff_row_scan!(
    acc_i::SVector{D, Float32}, dr_i::Float32, pr_i::Float32,
    jlo::Int32, jhi::Int32, i::Int32, valid_i::Bool, check_gt::Bool,
    xᵢ::SVector{D, Float32}, vᵢ::SVector{D, Float32}, ρᵢ::Float32, ρᵢ⁻¹::Float32, Pᵢ::Float32,
    p::Int32, l::Int32, sub_mask::UInt32,
    AccOut, dρdtI, Position, Velocity, Density, vel_rho, InvDensity, Pressure,
    SimDensityDiffusion, SimViscosity,
    H²::Float32, h::Float32, h⁻¹::Float32, η²::Float32, αD_grad::Float32,
    m₀::Float32, c₀::Float32, visc_coeff::Float32,
    ρ₀⁻¹::Float32, Cb::Float32, p_bg::Float32, diff_coeff::Float32, hydro_coeff::Float32,
    ::Val{HasBg}, ::Val{TrackSignal}, ::Val{P}
) where {D, HasBg, TrackSignal, P}
    K = Int32(32 ÷ P)
    j_base = jlo
    while j_base <= jhi
        j = j_base + l
        in_bounds = j <= jhi
        hit = false
        xᵢⱼ = zero(SVector{D, Float32})
        r2 = 0.0f0
        if in_bounds
            xⱼ = load_vec(Position, j)
            xᵢⱼ = xᵢ - xⱼ
            r2 = dot(xᵢⱼ, xᵢⱼ)
            hit = valid_i & (r2 <= H²) & ((!check_gt) | (j > i))
        end
        ballot = CUDA.vote_ballot_sync(FULL_MASK, hit)
        if ballot != UInt32(0)
            f_j = zero(SVector{D, Float32})
            d_j = 0.0f0
            if hit
                if vel_rho isa AbstractVector{VelRhoP{2, Float32}}
                    vrⱼ = load_vel_rho(vel_rho, j)
                    vⱼ, ρⱼ, Pⱼ = vrⱼ.vel, vrⱼ.rho, vrⱼ.p
                else
                    vⱼ, ρⱼ = load_neighbor_vel_rho(vel_rho, Velocity, Density, j)
                    Pⱼ = _symmetric_pressure(Pressure, j, ρⱼ, ρ₀⁻¹, Cb, p_bg, Val(HasBg))
                end
                ρⱼ⁻¹ = interaction_inverse_density(InvDensity, j, ρⱼ)
                f_vec, dᵢ, dⱼ_val, pr = _symmetric_ff_pair(
                    xᵢⱼ, r2, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ,
                    vⱼ, ρⱼ, ρⱼ⁻¹, Pⱼ,
                    SimDensityDiffusion, SimViscosity,
                    h, h⁻¹, η², αD_grad, m₀, c₀, visc_coeff, diff_coeff, hydro_coeff, Val(TrackSignal))
                if TrackSignal
                    pr_i = max(pr_i, pr)
                end
                acc_i += f_vec
                dr_i += dᵢ
                f_j = -f_vec
                d_j = dⱼ_val
            end
            f_j, d_j = _sym_sub_reduce_both(f_j, d_j, Val(P))
            if p == Int32(0) && ((ballot & sub_mask) != UInt32(0))
                _red_add_both!(AccOut, dρdtI, j, f_j, d_j)
            end
        end
        j_base += K
    end
    return acc_i, dr_i, pr_i
end

@inline function _symmetric_fw_row_scan!(
    acc_i::SVector{D, Float32}, dr_i::Float32, pr_i::Float32,
    jlo::Int32, jhi::Int32, valid_i::Bool,
    xᵢ::SVector{D, Float32}, vᵢ::SVector{D, Float32}, ρᵢ::Float32, ρᵢ⁻¹::Float32, Pᵢ::Float32,
    p::Int32, l::Int32, sub_mask::UInt32,
    AccOut, dρdtI, Position, Velocity, Density, vel_rho, InvDensity, Pressure,
    SimDensityDiffusion, SimViscosity,
    H²::Float32, h::Float32, h⁻¹::Float32, η²::Float32, αD_grad::Float32,
    m₀::Float32, c₀::Float32, visc_coeff::Float32,
    ρ₀⁻¹::Float32, Cb::Float32, p_bg::Float32, diff_coeff::Float32,
    boundary_visc_factor::Float32, ::Val{UnitBoundaryVisc}, ::Val{HasBg},
    ::Val{BoundaryForces}, ::Val{TrackSignal}, ::Val{P}
) where {D, UnitBoundaryVisc, HasBg, BoundaryForces, TrackSignal, P}
    K = Int32(32 ÷ P)
    j_base = jlo
    while j_base <= jhi
        j = j_base + l
        in_bounds = j <= jhi
        hit = false
        xᵢⱼ = zero(SVector{D, Float32})
        r2 = 0.0f0
        if in_bounds
            xⱼ = load_vec(Position, j)
            xᵢⱼ = xᵢ - xⱼ
            r2 = dot(xᵢⱼ, xᵢⱼ)
            hit = valid_i & (r2 <= H²)
        end
        ballot = CUDA.vote_ballot_sync(FULL_MASK, hit)
        if ballot != UInt32(0)
            f_j = zero(SVector{D, Float32})
            d_j = 0.0f0
            if hit
                if vel_rho isa AbstractVector{VelRhoP{2, Float32}}
                    vrⱼ = load_vel_rho(vel_rho, j)
                    vⱼ, ρⱼ, Pⱼ = vrⱼ.vel, vrⱼ.rho, vrⱼ.p
                else
                    vⱼ, ρⱼ = load_neighbor_vel_rho(vel_rho, Velocity, Density, j)
                    Pⱼ = _symmetric_pressure(Pressure, j, ρⱼ, ρ₀⁻¹, Cb, p_bg, Val(HasBg))
                end
                ρⱼ⁻¹ = interaction_inverse_density(InvDensity, j, ρⱼ)
                f_vec, dᵢ, dⱼ_val, pr = _symmetric_fw_pair(
                    xᵢⱼ, r2, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ,
                    vⱼ, ρⱼ, ρⱼ⁻¹, Pⱼ,
                    SimDensityDiffusion, SimViscosity,
                    h, h⁻¹, η², αD_grad, m₀, c₀, visc_coeff, diff_coeff,
                    boundary_visc_factor, Val(UnitBoundaryVisc), Val(TrackSignal))
                if TrackSignal
                    pr_i = max(pr_i, pr)
                end
                acc_i += f_vec
                dr_i += dᵢ
                if BoundaryForces
                    f_j = -f_vec
                end
                d_j = dⱼ_val
            end
            if BoundaryForces
                f_j, d_j = _sym_sub_reduce_both(f_j, d_j, Val(P))
                if p == Int32(0) && ((ballot & sub_mask) != UInt32(0))
                    _red_add_both!(AccOut, dρdtI, j, f_j, d_j)
                end
            else
                d_j = _sym_sub_reduce_dr(d_j, Val(P))
                if p == Int32(0) && ((ballot & sub_mask) != UInt32(0))
                    _red_add_rate_only!(AccOut, dρdtI, j, d_j)
                end
            end
        end
        j_base += K
    end
    return acc_i, dr_i, pr_i
end

@inline function _symmetric_ww_row_scan!(
    acc_i::SVector{D, Float32}, dr_i::Float32, pr_i::Float32,
    jlo::Int32, jhi::Int32, i::Int32, valid_i::Bool, check_gt::Bool,
    xᵢ::SVector{D, Float32}, vᵢ::SVector{D, Float32}, ρᵢ::Float32, ρᵢ⁻¹::Float32, Pᵢ::Float32,
    p::Int32, l::Int32, sub_mask::UInt32,
    AccOut, dρdtI, Position, Velocity, Density, vel_rho, InvDensity, Pressure,
    SimDensityDiffusion, SimViscosity,
    H²::Float32, h::Float32, h⁻¹::Float32, η²::Float32, αD_grad::Float32,
    m₀::Float32, c₀::Float32, visc_coeff::Float32,
    ρ₀⁻¹::Float32, Cb::Float32, p_bg::Float32, diff_coeff::Float32,
    boundary_visc_factor::Float32, ::Val{UnitBoundaryVisc}, ::Val{HasBg},
    ::Val{TrackSignal}, ::Val{P}
) where {D, UnitBoundaryVisc, HasBg, TrackSignal, P}
    has_ww_diff = SimDensityDiffusion isa ZeroGravityLinearDensityDiffusion
    K = Int32(32 ÷ P)
    j_base = jlo
    while j_base <= jhi
        j = j_base + l
        in_bounds = j <= jhi
        hit = false
        xᵢⱼ = zero(SVector{D, Float32})
        r2 = 0.0f0
        if in_bounds
            xⱼ = load_vec(Position, j)
            xᵢⱼ = xᵢ - xⱼ
            r2 = dot(xᵢⱼ, xᵢⱼ)
            hit = valid_i & (r2 <= H²) & ((!check_gt) | (j > i))
        end
        ballot = CUDA.vote_ballot_sync(FULL_MASK, hit)
        if ballot != UInt32(0)
            f_j = zero(SVector{D, Float32})
            d_j = 0.0f0
            if hit
                if vel_rho isa AbstractVector{VelRhoP{2, Float32}}
                    vrⱼ = load_vel_rho(vel_rho, j)
                    vⱼ, ρⱼ, Pⱼ = vrⱼ.vel, vrⱼ.rho, vrⱼ.p
                else
                    vⱼ, ρⱼ = load_neighbor_vel_rho(vel_rho, Velocity, Density, j)
                    Pⱼ = _symmetric_pressure(Pressure, j, ρⱼ, ρ₀⁻¹, Cb, p_bg, Val(HasBg))
                end
                ρⱼ⁻¹ = interaction_inverse_density(InvDensity, j, ρⱼ)
                f_vec, d_ij, pr = _symmetric_ww_pair(
                    xᵢⱼ, r2, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ,
                    vⱼ, ρⱼ, ρⱼ⁻¹, Pⱼ,
                    SimDensityDiffusion, SimViscosity,
                    h, h⁻¹, η², αD_grad, m₀, c₀, visc_coeff, diff_coeff,
                    boundary_visc_factor, Val(UnitBoundaryVisc), Val(TrackSignal))
                if TrackSignal
                    pr_i = max(pr_i, pr)
                end
                acc_i += f_vec
                f_j = -f_vec
                if has_ww_diff
                    dr_i += d_ij
                    d_j = -d_ij
                end
            end
            if has_ww_diff
                f_j, d_j = _sym_sub_reduce_both(f_j, d_j, Val(P))
                if p == Int32(0) && ((ballot & sub_mask) != UInt32(0))
                    _red_add_both!(AccOut, dρdtI, j, f_j, d_j)
                end
            else
                f_j = _sym_sub_reduce_acc(f_j, Val(P))
                if p == Int32(0) && ((ballot & sub_mask) != UInt32(0))
                    _red_add_acc!(AccOut, j, f_j)
                end
            end
        end
        j_base += K
    end
    return acc_i, dr_i, pr_i
end

#---------------------------------------------------------------
# Unpartitioned symmetric kernel (supports arbitrary R >= 1, P in (4, 8))
#---------------------------------------------------------------

function symmetric_interaction_kernel!(
    AccOut, dρdtI, Position::AbstractVector{SVector{D, Float32}},
    Density::AbstractVector{Float32}, Velocity::AbstractVector{SVector{D, Float32}},
    ParticleType, CellStart, CellID, gridarg, step,
    SimDensityDiffusion, SimViscosity,
    H²::Float32, h::Float32, h⁻¹::Float32, η²::Float32, αD_grad::Float32,
    m₀::Float32, c₀::Float32, visc_coeff::Float32,
    ρ₀::Float32, ρ₀⁻¹::Float32, Cb::Float32, p_bg::Float32,
    diff_coeff::Float32, hydro_coeff::Float32,
    InvDensity, Pressure, vel_rho, n::Int32,
    ::Val{BoundaryForces}, ::Val{FrozenParticles},
    pair_signal, boundary_visc_factor::Float32,
    ::Val{UnitBoundaryVisc}, ::Val{HasBg}, ::Val{P}
) where {D, BoundaryForces, FrozenParticles, UnitBoundaryVisc, HasBg, P}
    step_active(step) || return nothing
    grid = load_grid(gridarg)
    n = step_particle_count(step, n)

    tid = threadIdx().x - Int32(1)
    warp_in_blk = tid >> Int32(5)
    lane = tid & Int32(31)
    p, l = _sym_p_lane(lane, Val(P))

    chunk = (blockIdx().x - Int32(1)) * (blockDim().x >> Int32(5)) + warp_in_blk
    p_lo = chunk * Int32(P) + Int32(1)
    i = p_lo + p
    valid_i = i <= n

    xᵢ = zero(SVector{D, Float32})
    vᵢ = zero(SVector{D, Float32})
    ρᵢ = ρ₀
    ρᵢ⁻¹ = ρ₀⁻¹
    Pᵢ = 0.0f0
    wallᵢ = true
    forceᵢ = false
    c = Int32(1)
    if valid_i
        @inbounds typeᵢ = ParticleType[i]
        if !FrozenParticles || typeᵢ != Frozen
            xᵢ = load_vec(Position, i)
            wallᵢ = is_wall(typeᵢ)
            forceᵢ = BoundaryForces | (typeᵢ == Fluid) | (typeᵢ == Floating)
            # Always evaluate Pᵢ from ρᵢ even when forceᵢ == false: wall particle i
            # contributes its pressure Pᵢ to every fluid neighbor j > i.
            if vel_rho isa AbstractVector{VelRhoP{2, Float32}}
                vrᵢ = load_vel_rho(vel_rho, i)
                vᵢ, ρᵢ, Pᵢ = vrᵢ.vel, vrᵢ.rho, vrᵢ.p
            else
                vᵢ, ρᵢ = load_neighbor_vel_rho(vel_rho, Velocity, Density, i)
                Pᵢ = _symmetric_pressure(Pressure, i, ρᵢ, ρ₀⁻¹, Cb, p_bg, Val(HasBg))
            end
            ρᵢ⁻¹ = interaction_inverse_density(InvDensity, i, ρᵢ)
            @inbounds c = CellID[i]
        else
            valid_i = false
        end
    end

    c_min, c_max = _sym_warp_cell_range(c, valid_i, p_lo, n, Val(P), Val(FrozenParticles))

    acc_i = zero(SVector{D, Float32})
    dr_i = 0.0f0
    pr_i = 0.0f0
    track_signal = Val(pair_signal !== nothing)

    if c_max > Int32(1)
        R = reach(grid)
        Rx = x_reach(grid)
        n1 = grid.dims[1]
        sub_mask = _sym_sub_mask(l, Val(P))
        @inbounds fz_start = FrozenParticles ? (CellStart[Int32(2)] + Int32(1)) : Int32(1)

        @inbounds begin
            r0_lo = FrozenParticles ? max(p_lo + Int32(1), fz_start) : (p_lo + Int32(1))
            r0_hi = CellStart[c_max + Rx + Int32(1)]
        end
        running_hi = max(r0_hi, p_lo + Int32(P - 1))
        acc_i, dr_i, pr_i = _symmetric_row_scan!(
            acc_i, dr_i, pr_i, r0_lo, r0_hi, i, valid_i,
            xᵢ, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ, wallᵢ, forceᵢ, p, l, sub_mask,
            AccOut, dρdtI, Position, Velocity, Density, ParticleType, vel_rho, InvDensity, Pressure,
            SimDensityDiffusion, SimViscosity,
            H², h, h⁻¹, η², αD_grad, m₀, c₀, visc_coeff, ρ₀⁻¹, Cb, p_bg, diff_coeff, hydro_coeff,
            boundary_visc_factor, Val(UnitBoundaryVisc), Val(HasBg),
            Val(BoundaryForces), Val(FrozenParticles), Val(true), track_signal, Val(P))

        if D == 2
            for dy in Int32(1):R
                off = dy * n1
                @inbounds begin
                    jlo = max(CellStart[c_min + off - Rx] + Int32(1), running_hi + Int32(1))
                    jhi = CellStart[c_max + off + Rx + Int32(1)]
                end
                running_hi = max(running_hi, jhi)
                acc_i, dr_i, pr_i = _symmetric_row_scan!(
                    acc_i, dr_i, pr_i, jlo, jhi, i, valid_i,
                    xᵢ, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ, wallᵢ, forceᵢ, p, l, sub_mask,
                    AccOut, dρdtI, Position, Velocity, Density, ParticleType, vel_rho, InvDensity, Pressure,
                    SimDensityDiffusion, SimViscosity,
                    H², h, h⁻¹, η², αD_grad, m₀, c₀, visc_coeff, ρ₀⁻¹, Cb, p_bg, diff_coeff, hydro_coeff,
                    boundary_visc_factor, Val(UnitBoundaryVisc), Val(HasBg),
                    Val(BoundaryForces), Val(FrozenParticles), Val(false), track_signal, Val(P))
            end
        else
            n12 = n1 * grid.dims[2]
            for dz in Int32(0):R
                dy_lo = dz == Int32(0) ? Int32(1) : -R
                for dy in dy_lo:R
                    off = dy * n1 + dz * n12
                    @inbounds begin
                        jlo = max(CellStart[c_min + off - Rx] + Int32(1), running_hi + Int32(1))
                        jhi = CellStart[c_max + off + Rx + Int32(1)]
                    end
                    running_hi = max(running_hi, jhi)
                    acc_i, dr_i, pr_i = _symmetric_row_scan!(
                        acc_i, dr_i, pr_i, jlo, jhi, i, valid_i,
                        xᵢ, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ, wallᵢ, forceᵢ, p, l, sub_mask,
                        AccOut, dρdtI, Position, Velocity, Density, ParticleType, vel_rho, InvDensity, Pressure,
                        SimDensityDiffusion, SimViscosity,
                        H², h, h⁻¹, η², αD_grad, m₀, c₀, visc_coeff, ρ₀⁻¹, Cb, p_bg, diff_coeff, hydro_coeff,
                        boundary_visc_factor, Val(UnitBoundaryVisc), Val(HasBg),
                        Val(BoundaryForces), Val(FrozenParticles), Val(false), track_signal, Val(P))
                end
            end
        end

        acc_i, dr_i = _sym_lane_reduce_both(acc_i, dr_i, Val(P))
        if valid_i && l == Int32(0)
            if forceᵢ
                _red_add_both!(AccOut, dρdtI, i, acc_i, dr_i)
            else
                _red_add_rate_only!(AccOut, dρdtI, i, dr_i)
            end
        end
    end

    store_pair_signal!(pair_signal, pr_i)
    return nothing
end

#---------------------------------------------------------------
# Partitioned Fluid-Fluid half-stencil N3L kernel (Pass 1, stream 1):
#   Pure Fluid-Fluid over FluidCellStart (zero wall args, zero type loads, <= 60 regs).
#   Cluster-splits warps straddling y/z row boundaries to avoid empty-cell gap scans.
#---------------------------------------------------------------

function symmetric_partitioned_ff_kernel!(
    AccOut, dρdtI, Position::AbstractVector{SVector{D, Float32}},
    Density::AbstractVector{Float32}, Velocity::AbstractVector{SVector{D, Float32}},
    FluidCellStart, n_fluid_dev, CellID, gridarg, step,
    SimDensityDiffusion, SimViscosity,
    H²::Float32, h::Float32, h⁻¹::Float32, η²::Float32, αD_grad::Float32,
    m₀::Float32, c₀::Float32, visc_coeff::Float32,
    ρ₀::Float32, ρ₀⁻¹::Float32, Cb::Float32, p_bg::Float32,
    diff_coeff::Float32, hydro_coeff::Float32,
    InvDensity, Pressure, vel_rho,
    ::Val{FrozenParticles}, pair_signal, ::Val{HasBg}, ::Val{P}
) where {D, FrozenParticles, HasBg, P}
    step_active(step) || return nothing
    grid = load_grid(gridarg)
    nf = @inbounds n_fluid_dev[1]

    tid = threadIdx().x - Int32(1)
    warp_in_blk = tid >> Int32(5)
    lane = tid & Int32(31)
    p, l = _sym_p_lane(lane, Val(P))

    chunk = (blockIdx().x - Int32(1)) * (blockDim().x >> Int32(5)) + warp_in_blk
    p_lo = chunk * Int32(P) + Int32(1)
    i = p_lo + p
    valid_i = i <= nf

    xᵢ = zero(SVector{D, Float32})
    vᵢ = zero(SVector{D, Float32})
    ρᵢ = ρ₀
    ρᵢ⁻¹ = ρ₀⁻¹
    Pᵢ = 0.0f0
    c = Int32(1)
    if valid_i
        xᵢ = load_vec(Position, i)
        if vel_rho isa AbstractVector{VelRhoP{2, Float32}}
            vrᵢ = load_vel_rho(vel_rho, i)
            vᵢ, ρᵢ, Pᵢ = vrᵢ.vel, vrᵢ.rho, vrᵢ.p
        else
            vᵢ, ρᵢ = load_neighbor_vel_rho(vel_rho, Velocity, Density, i)
            Pᵢ = _symmetric_pressure(Pressure, i, ρᵢ, ρ₀⁻¹, Cb, p_bg, Val(HasBg))
        end
        ρᵢ⁻¹ = interaction_inverse_density(InvDensity, i, ρᵢ)
        @inbounds c = CellID[i]
        if FrozenParticles && c <= Int32(1)
            valid_i = false
        end
    end

    acc_i = zero(SVector{D, Float32})
    dr_i = 0.0f0
    pr_i = 0.0f0
    track_signal = Val(pair_signal !== nothing)

    rem_mask = _sym_sub_or((valid_i & (c > Int32(1))) ? (UInt32(1) << p) : UInt32(0), Val(P))

    if rem_mask != UInt32(0)
        R = reach(grid)
        Rx = x_reach(grid)
        n1 = grid.dims[1]
        sub_mask = _sym_sub_mask(l, Val(P))
        @inbounds fz_fluid = FrozenParticles ? (FluidCellStart[Int32(2)] + Int32(1)) : Int32(1)

        while rem_mask != UInt32(0)
            first_p = Int32(trailing_zeros(rem_mask))
            c_min = CUDA.shfl_sync(FULL_MASK, c, first_p + Int32(1))
            in_cluster = valid_i & (((rem_mask >> p) & UInt32(1)) != UInt32(0)) & ((c - c_min) <= Int32(2) * Rx)
            cl_mask = _sym_sub_or(in_cluster ? (UInt32(1) << p) : UInt32(0), Val(P))
            last_p = Int32(31) - Int32(leading_zeros(cl_mask))
            c_max = CUDA.shfl_sync(FULL_MASK, c, last_p + Int32(1))
            rem_mask &= ~cl_mask

            running_hi = p_lo + last_p
            if D == 2
                for dy in Int32(0):R
                    is_self = dy == Int32(0)
                    off = dy * n1
                    @inbounds begin
                        jlo = is_self ? (FrozenParticles ? max(p_lo + first_p + Int32(1), fz_fluid) : (p_lo + first_p + Int32(1))) :
                                        max(FluidCellStart[c_min + off - Rx] + Int32(1), running_hi + Int32(1))
                        jhi = FluidCellStart[c_max + off + Rx + Int32(1)]
                    end
                    running_hi = max(running_hi, jhi)
                    jlo > jhi && continue
                    acc_i, dr_i, pr_i = _symmetric_ff_row_scan!(
                        acc_i, dr_i, pr_i, jlo, jhi, i, in_cluster, is_self,
                        xᵢ, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ, p, l, sub_mask,
                        AccOut, dρdtI, Position, Velocity, Density, vel_rho, InvDensity, Pressure,
                        SimDensityDiffusion, SimViscosity,
                        H², h, h⁻¹, η², αD_grad, m₀, c₀, visc_coeff, ρ₀⁻¹, Cb, p_bg, diff_coeff, hydro_coeff,
                        Val(HasBg), track_signal, Val(P))
                end
            else
                n12 = n1 * grid.dims[2]
                for dz in Int32(0):R
                    dy_lo = dz == Int32(0) ? Int32(0) : -R
                    for dy in dy_lo:R
                        is_self = (dz == Int32(0)) & (dy == Int32(0))
                        off = dy * n1 + dz * n12
                        @inbounds begin
                            jlo = is_self ? (FrozenParticles ? max(p_lo + first_p + Int32(1), fz_fluid) : (p_lo + first_p + Int32(1))) :
                                            max(FluidCellStart[c_min + off - Rx] + Int32(1), running_hi + Int32(1))
                            jhi = FluidCellStart[c_max + off + Rx + Int32(1)]
                        end
                        running_hi = max(running_hi, jhi)
                        jlo > jhi && continue
                        acc_i, dr_i, pr_i = _symmetric_ff_row_scan!(
                            acc_i, dr_i, pr_i, jlo, jhi, i, in_cluster, is_self,
                            xᵢ, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ, p, l, sub_mask,
                            AccOut, dρdtI, Position, Velocity, Density, vel_rho, InvDensity, Pressure,
                            SimDensityDiffusion, SimViscosity,
                            H², h, h⁻¹, η², αD_grad, m₀, c₀, visc_coeff, ρ₀⁻¹, Cb, p_bg, diff_coeff, hydro_coeff,
                            Val(HasBg), track_signal, Val(P))
                    end
                end
            end
        end

        acc_i, dr_i = _sym_lane_reduce_both(acc_i, dr_i, Val(P))
        if valid_i && l == Int32(0)
            _red_add_both!(AccOut, dρdtI, i, acc_i, dr_i)
        end
    end

    store_pair_signal!(pair_signal, pr_i)
    return nothing
end

#---------------------------------------------------------------
# Partitioned Fluid-Wall N3L kernel (Pass 2, concurrent stream 2):
#   Skips ~70-75% of fluid warps in 1 instruction via WallRowMask[c] == 0.
#   Scatters fluid-wall force+continuity to fluid i and continuity (and force
#   when BoundaryForces = true) to wall j via relaxed GPU-scope reductions.
#---------------------------------------------------------------

function symmetric_partitioned_fw_kernel!(
    AccOut, dρdtI, Position::AbstractVector{SVector{D, Float32}},
    Density::AbstractVector{Float32}, Velocity::AbstractVector{SVector{D, Float32}},
    WallCellStart, WallRowMask, n_fluid_dev, CellID, gridarg, step,
    SimDensityDiffusion, SimViscosity,
    H²::Float32, h::Float32, h⁻¹::Float32, η²::Float32, αD_grad::Float32,
    m₀::Float32, c₀::Float32, visc_coeff::Float32,
    ρ₀::Float32, ρ₀⁻¹::Float32, Cb::Float32, p_bg::Float32,
    diff_coeff::Float32,
    InvDensity, Pressure, vel_rho,
    ::Val{BoundaryForces}, ::Val{FrozenParticles},
    pair_signal, pair_offset, boundary_visc_factor::Float32,
    ::Val{UnitBoundaryVisc}, ::Val{HasBg}, ::Val{P}
) where {D, BoundaryForces, FrozenParticles, UnitBoundaryVisc, HasBg, P}
    step_active(step) || return nothing
    grid = load_grid(gridarg)
    nf = @inbounds n_fluid_dev[1]

    tid = threadIdx().x - Int32(1)
    warp_in_blk = tid >> Int32(5)
    lane = tid & Int32(31)
    p, l = _sym_p_lane(lane, Val(P))

    chunk = (blockIdx().x - Int32(1)) * (blockDim().x >> Int32(5)) + warp_in_blk
    p_lo = chunk * Int32(P) + Int32(1)
    i = p_lo + p
    valid_i = i <= nf

    c = Int32(1)
    M_wm = WallRowMask === nothing ? UInt32 : (eltype(WallRowMask) === UInt64 ? UInt64 : UInt32)
    wmask_p = zero(M_wm)
    if valid_i
        @inbounds c = CellID[i]
        if FrozenParticles && c <= Int32(1)
            valid_i = false
        elseif WallRowMask !== nothing
            @inbounds wmask_p = M_wm(WallRowMask[c])
        end
    end

    pr_i = 0.0f0
    # Fast warp exit for bulk interior fluid (~70-75% of warps touch no wall rows)
    wmask_any = WallRowMask === nothing ? one(M_wm) : _sym_sub_or(wmask_p, Val(P))
    if wmask_any != zero(M_wm)
        rem_mask = _sym_sub_or((valid_i & (c > Int32(1)) & (WallRowMask === nothing || wmask_p != zero(M_wm))) ? (UInt32(1) << p) : UInt32(0), Val(P))
        if rem_mask != UInt32(0)
            xᵢ = zero(SVector{D, Float32})
            vᵢ = zero(SVector{D, Float32})
            ρᵢ = ρ₀; ρᵢ⁻¹ = ρ₀⁻¹; Pᵢ = 0.0f0
            if valid_i && (WallRowMask === nothing || wmask_p != zero(M_wm))
                xᵢ = load_vec(Position, i)
                if vel_rho isa AbstractVector{VelRhoP{2, Float32}}
                    vrᵢ = load_vel_rho(vel_rho, i)
                    vᵢ, ρᵢ, Pᵢ = vrᵢ.vel, vrᵢ.rho, vrᵢ.p
                else
                    vᵢ, ρᵢ = load_neighbor_vel_rho(vel_rho, Velocity, Density, i)
                    Pᵢ = _symmetric_pressure(Pressure, i, ρᵢ, ρ₀⁻¹, Cb, p_bg, Val(HasBg))
                end
                ρᵢ⁻¹ = interaction_inverse_density(InvDensity, i, ρᵢ)
            end

            Rx = x_reach(grid)
            sub_mask = _sym_sub_mask(l, Val(P))
            WallStart = resolve_wall_cell_start(WallCellStart, grid)
            @inbounds wfz = FrozenParticles ? (WallStart[Int32(2)] + Int32(1)) : Int32(1)
            acc_i = zero(SVector{D, Float32})
            dr_i = 0.0f0
            track_signal = Val(pair_signal !== nothing)

            while rem_mask != UInt32(0)
                first_p = Int32(trailing_zeros(rem_mask))
                c_min = CUDA.shfl_sync(FULL_MASK, c, first_p + Int32(1))
                in_cluster = valid_i & (((rem_mask >> p) & UInt32(1)) != UInt32(0)) & ((c - c_min) <= Int32(2) * Rx)
                cl_mask = _sym_sub_or(in_cluster ? (UInt32(1) << p) : UInt32(0), Val(P))
                last_p = Int32(31) - Int32(leading_zeros(cl_mask))
                c_max = CUDA.shfl_sync(FULL_MASK, c, last_p + Int32(1))
                rem_mask &= ~cl_mask

                running_w_hi = wfz - Int32(1)
                if WallRowMask !== nothing
                    wmask_u = _sym_sub_or(in_cluster ? wmask_p : zero(M_wm), Val(P))
                    while wmask_u != zero(M_wm)
                        bit = Int32(trailing_zeros(wmask_u))
                        wmask_u &= wmask_u - one(M_wm)
                        row = wall_mask_row(grid, bit)
                        @inbounds begin
                            wlo = max(WallStart[c_min + row.off - Rx] + Int32(1), running_w_hi + Int32(1))
                            whi = WallStart[c_max + row.off + Rx + Int32(1)]
                        end
                        running_w_hi = max(running_w_hi, whi)
                        wlo > whi && continue
                        acc_i, dr_i, pr_i = _symmetric_fw_row_scan!(
                            acc_i, dr_i, pr_i, wlo, whi, in_cluster,
                            xᵢ, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ, p, l, sub_mask,
                            AccOut, dρdtI, Position, Velocity, Density, vel_rho, InvDensity, Pressure,
                            SimDensityDiffusion, SimViscosity,
                            H², h, h⁻¹, η², αD_grad, m₀, c₀, visc_coeff, ρ₀⁻¹, Cb, p_bg, diff_coeff,
                            boundary_visc_factor, Val(UnitBoundaryVisc), Val(HasBg),
                            Val(BoundaryForces), track_signal, Val(P))
                    end
                else
                    for row in interaction_rows(grid)
                        @inbounds begin
                            wlo = max(WallStart[c_min + row.off - Rx] + Int32(1), running_w_hi + Int32(1))
                            whi = WallStart[c_max + row.off + Rx + Int32(1)]
                        end
                        running_w_hi = max(running_w_hi, whi)
                        wlo > whi && continue
                        acc_i, dr_i, pr_i = _symmetric_fw_row_scan!(
                            acc_i, dr_i, pr_i, wlo, whi, in_cluster,
                            xᵢ, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ, p, l, sub_mask,
                            AccOut, dρdtI, Position, Velocity, Density, vel_rho, InvDensity, Pressure,
                            SimDensityDiffusion, SimViscosity,
                            H², h, h⁻¹, η², αD_grad, m₀, c₀, visc_coeff, ρ₀⁻¹, Cb, p_bg, diff_coeff,
                            boundary_visc_factor, Val(UnitBoundaryVisc), Val(HasBg),
                            Val(BoundaryForces), track_signal, Val(P))
                    end
                end
            end

            acc_i, dr_i = _sym_lane_reduce_both(acc_i, dr_i, Val(P))
            if valid_i && l == Int32(0) && (!iszero(acc_i) || dr_i != 0.0f0)
                _red_add_both!(AccOut, dρdtI, i, acc_i, dr_i)
            end
        end
    end

    store_pair_signal!(pair_signal, pr_i, pair_offset)
    return nothing
end

#---------------------------------------------------------------
# Partitioned Wall-Wall half-stencil N3L kernel (launched only when BoundaryForces = true)
#---------------------------------------------------------------

function symmetric_partitioned_wall_wall_kernel!(
    AccOut, dρdtI, Position::AbstractVector{SVector{D, Float32}},
    Density::AbstractVector{Float32}, Velocity::AbstractVector{SVector{D, Float32}},
    WallCellStart, n_fluid_dev, CellID, gridarg, step,
    SimDensityDiffusion, SimViscosity,
    H::Float32, H⁻¹::Float32, H²::Float32, h::Float32, h⁻¹::Float32, η²::Float32, αD_grad::Float32,
    m₀::Float32, c₀::Float32, visc_coeff::Float32,
    ρ₀::Float32, ρ₀⁻¹::Float32, Cb::Float32, p_bg::Float32,
    diff_coeff::Float32,
    InvDensity, Pressure, vel_rho, cell_overflow, n::Int32,
    ::Val{FrozenParticles}, ::Val{SphClip},
    pair_signal, pair_offset, boundary_visc_factor::Float32,
    ::Val{UnitBoundaryVisc}, ::Val{HasBg}, ::Val{P}
) where {D, FrozenParticles, SphClip, UnitBoundaryVisc, HasBg, P}
    step_active(step) || return nothing
    grid = load_grid(gridarg)
    n = step_particle_count(step, n)
    nf = @inbounds n_fluid_dev[1]

    tid = threadIdx().x - Int32(1)
    warp_in_blk = tid >> Int32(5)
    lane = tid & Int32(31)
    p, l = _sym_p_lane(lane, Val(P))

    chunk = (blockIdx().x - Int32(1)) * (blockDim().x >> Int32(5)) + warp_in_blk
    p_lo = nf + chunk * Int32(P) + Int32(1)
    i = p_lo + p
    valid_i = i <= n

    xᵢ = zero(SVector{D, Float32})
    vᵢ = zero(SVector{D, Float32})
    ρᵢ = ρ₀
    ρᵢ⁻¹ = ρ₀⁻¹
    Pᵢ = 0.0f0
    c = Int32(1)
    if valid_i
        @inbounds c = CellID[i]
        if FrozenParticles && c <= Int32(1)
            valid_i = false
        else
            xᵢ = load_vec(Position, i)
            if vel_rho isa AbstractVector{VelRhoP{2, Float32}}
                vrᵢ = load_vel_rho(vel_rho, i)
                vᵢ, ρᵢ, Pᵢ = vrᵢ.vel, vrᵢ.rho, vrᵢ.p
            else
                vᵢ, ρᵢ = load_neighbor_vel_rho(vel_rho, Velocity, Density, i)
                Pᵢ = _symmetric_pressure(Pressure, i, ρᵢ, ρ₀⁻¹, Cb, p_bg, Val(HasBg))
            end
            ρᵢ⁻¹ = interaction_inverse_density(InvDensity, i, ρᵢ)
        end
    end

    acc_i = zero(SVector{D, Float32})
    dr_i = 0.0f0
    pr_i = 0.0f0
    track_signal = Val(pair_signal !== nothing)
    has_ww_diff = SimDensityDiffusion isa ZeroGravityLinearDensityDiffusion

    rem_mask = _sym_sub_or((valid_i & (c > Int32(1))) ? (UInt32(1) << p) : UInt32(0), Val(P))

    if rem_mask != UInt32(0)
        WallStart = resolve_wall_cell_start(WallCellStart, grid)
        R = reach(grid)
        Rx = x_reach(grid)
        n1 = grid.dims[1]
        sub_mask = _sym_sub_mask(l, Val(P))
        @inbounds wfz = FrozenParticles ? (WallStart[Int32(2)] + Int32(1)) : Int32(1)

        while rem_mask != UInt32(0)
            first_p = Int32(trailing_zeros(rem_mask))
            c_min = CUDA.shfl_sync(FULL_MASK, c, first_p + Int32(1))
            in_cluster = valid_i & (((rem_mask >> p) & UInt32(1)) != UInt32(0)) & ((c - c_min) <= Int32(2) * Rx)
            cl_mask = _sym_sub_or(in_cluster ? (UInt32(1) << p) : UInt32(0), Val(P))
            last_p = Int32(31) - Int32(leading_zeros(cl_mask))
            c_max = CUDA.shfl_sync(FULL_MASK, c, last_p + Int32(1))
            rem_mask &= ~cl_mask

            running_hi = max(p_lo + last_p, wfz - Int32(1))
            if D == 2
                for dy in Int32(0):R
                    is_self = dy == Int32(0)
                    off = dy * n1
                    @inbounds begin
                        jlo = is_self ? (FrozenParticles ? max(p_lo + first_p + Int32(1), wfz) : (p_lo + first_p + Int32(1))) :
                                        max(WallStart[c_min + off - Rx] + Int32(1), running_hi + Int32(1))
                        jhi = WallStart[c_max + off + Rx + Int32(1)]
                    end
                    running_hi = max(running_hi, jhi)
                    jlo > jhi && continue
                    acc_i, dr_i, pr_i = _symmetric_ww_row_scan!(
                        acc_i, dr_i, pr_i, jlo, jhi, i, in_cluster, is_self,
                        xᵢ, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ, p, l, sub_mask,
                        AccOut, dρdtI, Position, Velocity, Density, vel_rho, InvDensity, Pressure,
                        SimDensityDiffusion, SimViscosity,
                        H², h, h⁻¹, η², αD_grad, m₀, c₀, visc_coeff, ρ₀⁻¹, Cb, p_bg, diff_coeff,
                        boundary_visc_factor, Val(UnitBoundaryVisc), Val(HasBg),
                        track_signal, Val(P))
                end
            else
                n12 = n1 * grid.dims[2]
                for dz in Int32(0):R
                    dy_lo = dz == Int32(0) ? Int32(0) : -R
                    for dy in dy_lo:R
                        is_self = (dz == Int32(0)) & (dy == Int32(0))
                        off = dy * n1 + dz * n12
                        @inbounds begin
                            jlo = is_self ? (FrozenParticles ? max(p_lo + first_p + Int32(1), wfz) : (p_lo + first_p + Int32(1))) :
                                            max(WallStart[c_min + off - Rx] + Int32(1), running_hi + Int32(1))
                            jhi = WallStart[c_max + off + Rx + Int32(1)]
                        end
                        running_hi = max(running_hi, jhi)
                        jlo > jhi && continue
                        acc_i, dr_i, pr_i = _symmetric_ww_row_scan!(
                            acc_i, dr_i, pr_i, jlo, jhi, i, in_cluster, is_self,
                            xᵢ, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ, p, l, sub_mask,
                            AccOut, dρdtI, Position, Velocity, Density, vel_rho, InvDensity, Pressure,
                            SimDensityDiffusion, SimViscosity,
                            H², h, h⁻¹, η², αD_grad, m₀, c₀, visc_coeff, ρ₀⁻¹, Cb, p_bg, diff_coeff,
                            boundary_visc_factor, Val(UnitBoundaryVisc), Val(HasBg),
                            track_signal, Val(P))
                    end
                end
            end
        end

        if has_ww_diff
            acc_i, dr_i = _sym_lane_reduce_both(acc_i, dr_i, Val(P))
            if valid_i && l == Int32(0)
                _red_add_both!(AccOut, dρdtI, i, acc_i, dr_i)
            end
        else
            acc_i = _sym_lane_reduce_acc(acc_i, Val(P))
            if valid_i && l == Int32(0)
                _red_add_acc!(AccOut, i, acc_i)
            end
        end
    end

    store_pair_signal!(pair_signal, pr_i, pair_offset)
    return nothing
end

"""
    launch_symmetric_interactions!(AccOut, dρdtI, Position, Density, Velocity, ParticleType,
                                   CellStart, CellID, grid, step, SimDensityDiffusion, SimViscosity,
                                   SimKernel, SimConstants; ...)

Launch the Newton's-3rd-law half-stencil interaction kernel(s). When
`wall_cell_start !== nothing` (partitioned cell list), runs pure Fluid-Fluid
half-stencil + `WallRowMask`-gated Fluid-Wall N3L (`symmetric_partitioned_fluid_kernel!`),
and launches `symmetric_partitioned_wall_wall_kernel!` only when
`boundary_forces = Val(true)`. `AccOut` (and `dρdtI` when `AccOut` is not a
packed `AccRate{3, Float32}`) must be zeroed prior to launch.
"""
function launch_symmetric_interactions!(
    AccOut, dρdtI, Position, Density, Velocity, ParticleType,
    CellStart, CellID, grid, step,
    SimDensityDiffusion, SimViscosity, SimKernel, SimConstants;
    threads::Integer = SYMMETRIC_DEFAULT_THREADS,
    boundary_forces::Val = Val(true),
    inverse_density = nothing, pressure = nothing,
    frozen_particles::Val = Val(false),
    always_inline::Bool = true, fastmath::Bool = true,
    pair_signal = nothing, vel_rho = nothing, l2_policy = nothing,
    wall_cell_start = nothing, wall_row_mask = nothing,
    n_fluid_dev = nothing, n_fluid = nothing,
    wall_dispatch = nothing, stationary_walls::Val = Val(false),
    cell_overflow = nothing, spherical_row_clip::Val = Val(false),
    group_size::Val = Val(SYMMETRIC_GROUP_SIZE),
)
    n = length(Position)
    n == 0 && return nothing
    thr = threads >= 32 && threads % 32 == 0 ? Int(threads) : SYMMETRIC_DEFAULT_THREADS
    boundary_visc_factor = SimViscosity isa ArtificialViscosity ? Float32(SimViscosity.boundary_factor) : 1.0f0
    unit_bvisc = Val(boundary_visc_factor == 1.0f0)
    visc_tag = Val(typeof(SimViscosity))
    visc_coeff = SimViscosity isa ArtificialViscosity ? Float32(SimViscosity.α) :
                 SimViscosity isa Laminar ? Float32(SimViscosity.ν₀) : 0.0f0
    ρ₀ = Float32(SimConstants.ρ₀)
    ρ₀⁻¹ = inv(ρ₀)
    c₀ = Float32(SimConstants.c₀)
    Cb = Float32((Float64(SimConstants.c₀)^2 * Float64(SimConstants.ρ₀)) / 7.0)
    p_bg = Float32(SimConstants.BackgroundPressure)
    has_bg = Val(!iszero(p_bg))
    diff_coeff = Float32(SimConstants.δᵩ * SimKernel.h * SimConstants.c₀ * SimConstants.m₀)
    hydro_coeff = Float32(SimConstants.ρ₀ * SimConstants.g * (SimConstants.ρ₀ / (SimConstants.Cb * SimConstants.γ)))

    # Partitioned fast path: when stationary walls or BoundaryForces = true (for
    # moving walls with BoundaryForces = false and pair_signal != nothing, fall
    # back to unpartitioned so moving wall-wall pairs still feed pair_signal).
    use_partitioned = wall_cell_start !== nothing && n_fluid_dev !== nothing &&
        (boundary_forces isa Val{true} || stationary_walls isa Val{true} || pair_signal === nothing) &&
        !(boundary_forces isa Val{false} && SimDensityDiffusion isa ZeroGravityLinearDensityDiffusion)

    if use_partitioned
        nf_launch = n_fluid === nothing ? n : min(n, max(0, Int(n_fluid)))
        nw_launch = n_fluid === nothing ? n : max(0, n - nf_launch)
        fluid_blocks = symmetric_interaction_blocks(nf_launch, thr, group_size)
        run_fw = fluid_blocks > 0 && nw_launch > 0
        run_walls = boundary_forces isa Val{true} && nw_launch > 0
        wall_blocks = run_walls ? symmetric_interaction_blocks(nw_launch, thr, group_size) : 0
        fw_pair_signal = run_fw ? pair_signal : nothing
        fw_pair_offset = fw_pair_signal === nothing ? nothing : DisjointPairOffset(Int32(fluid_blocks))
        wall_pair_signal = (run_walls && !(stationary_walls isa Val{true})) ? pair_signal : nothing
        wall_pair_offset = wall_pair_signal === nothing ? nothing : DisjointPairOffset(Int32(fluid_blocks + (run_fw ? fluid_blocks : 0)))
        req_slots = fluid_blocks + (fw_pair_signal === nothing ? 0 : fluid_blocks) + (wall_pair_signal === nothing ? 0 : wall_blocks)
        if pair_signal isa PairSignalPartials && length(pair_signal.values) < req_slots
            throw(ArgumentError("Pair signal partials require at least $req_slots slots for partitioned symmetric interactions"))
        end
        H_f = Float32(SimKernel.H)
        Hinv_f = Float32(SimKernel.H⁻¹)
        H2_f = Float32(SimKernel.H²)
        h_f = Float32(SimKernel.h)
        hinv_f = Float32(SimKernel.h⁻¹)
        eta2_f = Float32(SimKernel.η²)
        aD_f = Float32(SimKernel.αD_grad)
        m0_f = Float32(SimConstants.m₀)
        l2_win = resolve_l2_window(l2_policy, Position, Velocity, vel_rho, CellStart, AccOut, dρdtI)

        use_concurrent = wall_dispatch !== nothing && fluid_blocks > 0 && (run_fw || run_walls)
        if use_concurrent
            s1 = CUDA.stream()
            s2 = wall_dispatch.stream
            CUDA.record(wall_dispatch.fork, s1)
            CUDA.wait(wall_dispatch.fork, s2)
            l2_win === nothing || set_stream_access_policy!(s1, l2_win)
            try
                @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fluid_blocks symmetric_partitioned_ff_kernel!(
                    AccOut, dρdtI, Position, Density, Velocity,
                    CellStart, n_fluid_dev, CellID, grid, step,
                    SimDensityDiffusion, visc_tag,
                    H2_f, h_f, hinv_f, eta2_f, aD_f,
                    m0_f, c₀, visc_coeff,
                    ρ₀, ρ₀⁻¹, Cb, p_bg, diff_coeff, hydro_coeff,
                    inverse_density, pressure, vel_rho,
                    frozen_particles, pair_signal, has_bg, group_size)
            finally
                l2_win === nothing || reset_stream_access_policy!(s1)
            end
            l2_win === nothing || set_stream_access_policy!(s2, l2_win)
            try
                if run_fw
                    fw_raw_args = (AccOut, dρdtI, Position, Density, Velocity,
                        wall_cell_start, wall_row_mask, n_fluid_dev, CellID, grid, step,
                        SimDensityDiffusion, visc_tag,
                        H2_f, h_f, hinv_f, eta2_f, aD_f,
                        m0_f, c₀, visc_coeff,
                        ρ₀, ρ₀⁻¹, Cb, p_bg, diff_coeff,
                        inverse_density, pressure, vel_rho,
                        boundary_forces, frozen_particles,
                        fw_pair_signal, fw_pair_offset, boundary_visc_factor, unit_bvisc, has_bg, group_size)
                    fw_dev_args = map(CUDA.cudaconvert, fw_raw_args)
                    k_fw = @cuda launch=false always_inline=always_inline fastmath=fastmath symmetric_partitioned_fw_kernel!(fw_dev_args...)
                    GC.@preserve fw_raw_args k_fw(fw_dev_args...; threads = thr, blocks = fluid_blocks, stream = s2)
                end
                if run_walls
                    wall_raw_args = (AccOut, dρdtI, Position, Density, Velocity,
                        wall_cell_start, n_fluid_dev, CellID, grid, step,
                        SimDensityDiffusion, visc_tag,
                        H_f, Hinv_f, H2_f, h_f, hinv_f, eta2_f, aD_f,
                        m0_f, c₀, visc_coeff,
                        ρ₀, ρ₀⁻¹, Cb, p_bg, diff_coeff,
                        inverse_density, pressure, vel_rho, cell_overflow, Int32(n),
                        frozen_particles, spherical_row_clip,
                        wall_pair_signal, wall_pair_offset, boundary_visc_factor, unit_bvisc, has_bg, group_size)
                    wall_dev_args = map(CUDA.cudaconvert, wall_raw_args)
                    k_wall = @cuda launch=false always_inline=always_inline fastmath=fastmath symmetric_partitioned_wall_wall_kernel!(wall_dev_args...)
                    GC.@preserve wall_raw_args k_wall(wall_dev_args...; threads = thr, blocks = wall_blocks, stream = s2)
                end
            finally
                l2_win === nothing || reset_stream_access_policy!(s2)
            end
            CUDA.record(wall_dispatch.join, s2)
            CUDA.wait(wall_dispatch.join, s1)
            return nothing
        end

        if fluid_blocks > 0
            s1 = CUDA.stream()
            l2_win === nothing || set_stream_access_policy!(s1, l2_win)
            try
                @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fluid_blocks symmetric_partitioned_ff_kernel!(
                    AccOut, dρdtI, Position, Density, Velocity,
                    CellStart, n_fluid_dev, CellID, grid, step,
                    SimDensityDiffusion, visc_tag,
                    H2_f, h_f, hinv_f, eta2_f, aD_f,
                    m0_f, c₀, visc_coeff,
                    ρ₀, ρ₀⁻¹, Cb, p_bg, diff_coeff, hydro_coeff,
                    inverse_density, pressure, vel_rho,
                    frozen_particles, pair_signal, has_bg, group_size)
            finally
                l2_win === nothing || reset_stream_access_policy!(s1)
            end
        end
        if run_fw
            s1 = CUDA.stream()
            l2_win === nothing || set_stream_access_policy!(s1, l2_win)
            try
                @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fluid_blocks symmetric_partitioned_fw_kernel!(
                    AccOut, dρdtI, Position, Density, Velocity,
                    wall_cell_start, wall_row_mask, n_fluid_dev, CellID, grid, step,
                    SimDensityDiffusion, visc_tag,
                    H2_f, h_f, hinv_f, eta2_f, aD_f,
                    m0_f, c₀, visc_coeff,
                    ρ₀, ρ₀⁻¹, Cb, p_bg, diff_coeff,
                    inverse_density, pressure, vel_rho,
                    boundary_forces, frozen_particles,
                    fw_pair_signal, fw_pair_offset, boundary_visc_factor, unit_bvisc, has_bg, group_size)
            finally
                l2_win === nothing || reset_stream_access_policy!(s1)
            end
        end
        if run_walls
            s1 = CUDA.stream()
            l2_win === nothing || set_stream_access_policy!(s1, l2_win)
            try
                @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=wall_blocks symmetric_partitioned_wall_wall_kernel!(
                    AccOut, dρdtI, Position, Density, Velocity,
                    wall_cell_start, n_fluid_dev, CellID, grid, step,
                    SimDensityDiffusion, visc_tag,
                    H_f, Hinv_f, H2_f, h_f, hinv_f, eta2_f, aD_f,
                    m0_f, c₀, visc_coeff,
                    ρ₀, ρ₀⁻¹, Cb, p_bg, diff_coeff,
                    inverse_density, pressure, vel_rho, cell_overflow, Int32(n),
                    frozen_particles, spherical_row_clip,
                    wall_pair_signal, wall_pair_offset, boundary_visc_factor, unit_bvisc, has_bg, group_size)
            finally
                l2_win === nothing || reset_stream_access_policy!(s1)
            end
        end
        return nothing
    end

    blocks = symmetric_interaction_blocks(n, thr, group_size)
    if pair_signal isa PairSignalPartials && length(pair_signal.values) < blocks
        throw(ArgumentError("Pair signal partials require at least $blocks slots for symmetric interactions"))
    end
    l2_win = resolve_l2_window(l2_policy, Position, Velocity, vel_rho, CellStart, AccOut, dρdtI)
    s1 = CUDA.stream()
    l2_win === nothing || set_stream_access_policy!(s1, l2_win)
    try
        @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=blocks symmetric_interaction_kernel!(
            AccOut, dρdtI, Position, Density, Velocity, ParticleType,
            CellStart, CellID, grid, step,
            SimDensityDiffusion, visc_tag,
            Float32(SimKernel.H²), Float32(SimKernel.h), Float32(SimKernel.h⁻¹), Float32(SimKernel.η²), Float32(SimKernel.αD_grad),
            Float32(SimConstants.m₀), c₀, visc_coeff,
            ρ₀, ρ₀⁻¹, Cb, p_bg, diff_coeff, hydro_coeff,
            inverse_density, pressure, vel_rho, Int32(n),
            boundary_forces, frozen_particles, pair_signal, boundary_visc_factor, unit_bvisc, has_bg, group_size)
    finally
        l2_win === nothing || reset_stream_access_policy!(s1)
    end
    return nothing
end
