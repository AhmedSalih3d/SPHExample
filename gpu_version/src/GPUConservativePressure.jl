"""
    GPUConservativePressure

Strictly-central, 1st-order conservative force projection via matrix-free
Block-PCG on the `D`-component tensor Graph-Laplacian (`K = 2` in 2D, `K = 3`
in 3D). Simultaneously preserves:
1. Exact pairwise linear momentum conservation (`F_ij = -F_ji` to machine precision),
2. Exact pairwise angular momentum conservation (`x_ij × F_ij = 0`, strictly central),
3. Strict radial repulsion (`|ΔF_ij| <= β |(p_i + p_j) A_ij^SPH|`) for positive
   pressure without modifying hydrostatic stiffness (zero anti-restoring buckling),
4. Exact 0th-order constant-pressure cancellation (`p = P_0 => F_i -> 0`), and
5. Exact 1st-order linear-gradient consistency (`p = P_0 + G·x => F_i -> -V_i G`)
   by projecting the 1st-order renormalized pressure force
   `F_i^corr = -V_i B_i^{-1} ∑_j V_j (p_j - p_i) ∇_i W_ij` onto the nearest
   strictly-central pairwise-conservative force field:

    ∑_j w_ij (e_ij e_ij^T) (λ_i - λ_j) = s_i (F_i^corr - F_i^SPH)
    ΔF_ij = clamp(w_ij ((λ_i - λ_j) · e_ij), -lim_ij, +lim_ij) e_ij

where `w_ij = |V_i V_j ∇_i W_ij · e_ij|`, `lim_ij = β |p_i + p_j| w_ij`, and
`λ_i = 0` outside the interior (2h free-surface and 2h near-wall zones).
"""
module GPUConservativePressure

using CUDA
using LinearAlgebra: dot
using StaticArrays
using ..SPHKernels: Wᵢⱼ, ∇Wᵢⱼ, radial_gradient_factor, kernel_value_and_radial_factor, has_radial_gradient
using ..SimulationEquations: EquationOfStateGamma7
using ..SimulationGeometry: Fluid, Frozen, Floating
using ..GPUStepState: step_active
using ..GPUCellGrid: CellGrid, LoadedBrickGrid, load_grid, cell_coords, linear_cell,
                     row_range, bin_scale, reach, thread_index, resolve_wall_cell_start

export ConservativePressure, ConservativePressureWorkspace, ConservativePressureState,
       solve_conservative_pressure_lambda!, launch_conservative_pressure_acceleration!,
       launch_conservative_pressure_delta!, reorder_conservative_pressure!,
       conservative_pressure_reference

"""
    ConservativePressure(; iterations = 8, omega = 2/3, free_surface_threshold = 0.0,
                           max_correction_ratio = 0.5, apply_to_density = false,
                           bulk_viscosity = 0.0)

Configuration for strictly-central 1st-order conservative force projection.
- `iterations`: Number of matrix-free Block-PCG sweeps on the `D`-component
  tensor Graph-Laplacian (`4` warm-started sweeps match `B_i^{-1}` interior
  smoothness while preserving exact linear and angular momentum).
- `omega`: Retained for backward-compatible API signatures.
- `free_surface_threshold`: Normalized kernel-sum threshold `∑_j V_j W_ij` below
  which `λ_i = 0` is enforced, with a smooth C¹ Hermite ramp over
  `[threshold, threshold + 0.10]` (`0.0` for closed/periodic domains).
- `max_correction_ratio`: Pairwise-symmetric limiter `β > 0` (default `0.5`,
  `Inf` to disable) capping `|ΔF_ij| <= β |p_i + p_j| w_ij` so positive pressure
  never flips attractive while preserving exact linear and angular momentum.
- `apply_to_density`: When `true`, projects the 1st-order continuity residual
  `q_i = s_i V_i (-tr(B_i^{-1} ∇v_i) - (∇·v)_i^SPH)` onto pairwise-antisymmetric
  volume-rate fluxes `ΔQ_ij = w_ij (μ_i - μ_j)` via a fused `K = 1` pure-Neumann
  scalar Graph-Laplacian (exact global volume conservation `∑ ΔQ_i = 0` + 1st-order
  incompressible shear accuracy).
- `bulk_viscosity`: Optional dimensionless coefficient `α_bulk >= 0` (default `0.0`)
  adding zero-shear 1st-order acoustic divergence damping via
  `p_bulk,i = -α_bulk ρ_i c_0 h tr(B_i^{-1} ∇v_i)` (homogeneous Neumann at solid
  walls, `0` on free surfaces) projected through the strictly-central force solver.
"""
struct ConservativePressure{T <: AbstractFloat}
    iterations::Int
    omega::T
    free_surface_threshold::T
    max_correction_ratio::T
    apply_to_density::Bool
    bulk_viscosity::T
    function ConservativePressure{T}(iterations::Integer, omega::Real,
                                     free_surface_threshold::Real,
                                     max_correction_ratio::Real = T(0.5),
                                     apply_to_density::Bool = false,
                                     bulk_viscosity::Real = zero(T)) where {T <: AbstractFloat}
        iterations >= 0 || throw(ArgumentError("ConservativePressure iterations must be nonnegative"))
        0 < omega <= 1 || throw(ArgumentError("ConservativePressure omega must lie in (0, 1]"))
        free_surface_threshold >= 0 || throw(ArgumentError("ConservativePressure free_surface_threshold must be nonnegative"))
        max_correction_ratio > 0 || throw(ArgumentError("ConservativePressure max_correction_ratio must be positive"))
        bulk_viscosity >= 0 || throw(ArgumentError("ConservativePressure bulk_viscosity must be nonnegative"))
        new{T}(Int(iterations), T(omega), T(free_surface_threshold), T(max_correction_ratio),
               apply_to_density, T(bulk_viscosity))
    end
end

ConservativePressure(; iterations::Integer = 8, omega::Real = 2 / 3,
                       free_surface_threshold::Real = 0.0,
                       max_correction_ratio::Real = 0.5,
                       apply_to_density::Bool = false,
                       bulk_viscosity::Real = 0.0) =
    ConservativePressure{Float64}(iterations, omega, free_surface_threshold,
                                  max_correction_ratio, apply_to_density, bulk_viscosity)

mutable struct ConservativePressureWorkspace{D, T, S, L}
    lambda::CuVector{SVector{D, T}}
    r::CuVector{SVector{D, T}}
    z::CuVector{SVector{D, T}}
    p::CuVector{SVector{D, T}}
    Ap::CuVector{SVector{D, T}}
    dmat::CuVector{SVector{S, T}}
    dinv::CuVector{SVector{S, T}}
    active::CuVector{UInt8}
    scalars::CuVector{Float64} # [rz_0, rz_1, pAp_0, pAp_1, rz_mu_0, rz_mu_1, pAp_mu_0, pAp_mu_1]
    # Optional K = 1 pairwise-conservative continuity buffers (empty when apply_to_density = false)
    mu::CuVector{T}
    r_mu::CuVector{T}
    z_mu::CuVector{T}
    p_mu::CuVector{T}
    Ap_mu::CuVector{T}
    d_mu::CuVector{T}
    # Optional zero-shear 1st-order bulk divergence damping buffers (empty when bulk_viscosity == 0)
    p_bulk::CuVector{T}
    binv::CuVector{SMatrix{D, D, T, L}}
end

function ConservativePressureWorkspace{D, T}(n::Integer;
                                             apply_to_density::Bool = false,
                                             bulk_viscosity::Bool = false) where {D, T}
    S = (D * (D + 1)) ÷ 2
    L = D * D
    n_mu = apply_to_density ? n : 0
    n_bk = bulk_viscosity ? n : 0
    return ConservativePressureWorkspace{D, T, S, L}(
        CUDA.zeros(SVector{D, T}, n),
        CUDA.zeros(SVector{D, T}, n),
        CUDA.zeros(SVector{D, T}, n),
        CUDA.zeros(SVector{D, T}, n),
        CUDA.zeros(SVector{D, T}, n),
        CUDA.zeros(SVector{S, T}, n),
        CUDA.zeros(SVector{S, T}, n),
        CUDA.zeros(UInt8, n),
        CUDA.zeros(Float64, 8),
        CUDA.zeros(T, n_mu),
        CUDA.zeros(T, n_mu),
        CUDA.zeros(T, n_mu),
        CUDA.zeros(T, n_mu),
        CUDA.zeros(T, n_mu),
        CUDA.zeros(T, n_mu),
        CUDA.zeros(T, n_bk),
        CUDA.zeros(SMatrix{D, D, T, L}, n_bk),
    )
end

struct ConservativePressureState{D, T, S, L}
    cfg::ConservativePressure{T}
    ws::ConservativePressureWorkspace{D, T, S, L}
end

ConservativePressureState(::Nothing, ::Val{D}, ::Type{T}, n::Integer) where {D, T} = nothing
function ConservativePressureState(cfg::ConservativePressure, ::Val{D}, ::Type{T}, n::Integer) where {D, T}
    cfg_t = ConservativePressure{T}(cfg.iterations, cfg.omega, cfg.free_surface_threshold,
                                    cfg.max_correction_ratio, cfg.apply_to_density, cfg.bulk_viscosity)
    ws = ConservativePressureWorkspace{D, T}(n;
        apply_to_density = cfg.apply_to_density,
        bulk_viscosity = cfg.bulk_viscosity > zero(cfg.bulk_viscosity))
    S = (D * (D + 1)) ÷ 2
    L = D * D
    return ConservativePressureState{D, T, S, L}(cfg_t, ws)
end

const _CP_THREADS = 128
const _CP_VEC_THREADS = 256

@inline _sym_mul(m::SVector{3, T}, v::SVector{2, T}) where {T} =
    SVector{2, T}(m[1] * v[1] + m[2] * v[2], m[2] * v[1] + m[3] * v[2])

@inline _sym_mul(m::SVector{6, T}, v::SVector{3, T}) where {T} =
    SVector{3, T}(
        m[1] * v[1] + m[2] * v[2] + m[3] * v[3],
        m[2] * v[1] + m[4] * v[2] + m[5] * v[3],
        m[3] * v[1] + m[5] * v[2] + m[6] * v[3],
    )

@inline function _cp_radial_w(SimKernel, q::T, xij::SVector{D, T}, d::T, inv_d::T) where {D, T}
    if has_radial_gradient(SimKernel)
        return abs(radial_gradient_factor(SimKernel, q, d)) * d
    end
    return abs(dot(∇Wᵢⱼ(SimKernel, q, xij, d), xij * inv_d))
end

# Closed-form regularized symmetric 2x2 / 3x3 inverse for D_i (compact upper-triangular storage)
@inline function _reg_sym_inv(M::SMatrix{2, 2, T, 4}) where {T}
    trM = M[1, 1] + M[2, 2]
    if !(trM > zero(T))
        return false, zero(SVector{3, T}), zero(SVector{3, T})
    end
    reg = (T === Float32 ? T(1e-5) : T(1e-7)) * (trM * T(0.5))
    a11 = M[1, 1] + reg
    a22 = M[2, 2] + reg
    a12 = T(0.5) * (M[1, 2] + M[2, 1])
    detM = a11 * a22 - a12 * a12
    tol = (T === Float32 ? T(1e-5) : T(1e-11)) * trM * trM
    if !(detM > tol)
        return false, zero(SVector{3, T}), zero(SVector{3, T})
    end
    invdet = one(T) / detM
    Dreg = SVector{3, T}(a11, a12, a22)
    Dinv = SVector{3, T}(a22 * invdet, -a12 * invdet, a11 * invdet)
    return true, Dreg, Dinv
end

@inline function _reg_sym_inv(M::SMatrix{3, 3, T, 9}) where {T}
    trM = M[1, 1] + M[2, 2] + M[3, 3]
    if !(trM > zero(T))
        return false, zero(SVector{6, T}), zero(SVector{6, T})
    end
    reg = (T === Float32 ? T(1e-5) : T(1e-7)) * (trM * T(1 / 3))
    a11 = M[1, 1] + reg; a22 = M[2, 2] + reg; a33 = M[3, 3] + reg
    a12 = T(0.5) * (M[1, 2] + M[2, 1])
    a13 = T(0.5) * (M[1, 3] + M[3, 1])
    a23 = T(0.5) * (M[2, 3] + M[3, 2])
    c11 = a22 * a33 - a23 * a23
    c22 = a11 * a33 - a13 * a13
    c33 = a11 * a22 - a12 * a12
    c12 = a13 * a23 - a12 * a33
    c13 = a12 * a23 - a13 * a22
    c23 = a12 * a13 - a11 * a23
    detM = a11 * c11 + a12 * c12 + a13 * c13
    tol = (T === Float32 ? T(1e-5) : T(1e-11)) * trM * trM * trM
    if !(detM > tol)
        return false, zero(SVector{6, T}), zero(SVector{6, T})
    end
    invdet = one(T) / detM
    Dreg = SVector{6, T}(a11, a12, a13, a22, a23, a33)
    Dinv = SVector{6, T}(c11 * invdet, c12 * invdet, c13 * invdet,
                         c22 * invdet, c23 * invdet, c33 * invdet)
    return true, Dreg, Dinv
end

# Well-conditioned 2x2 / 3x3 renormalization matrix inverse B_i^{-1}
@inline function _safe_B_inv(B::SMatrix{2, 2, T, 4}) where {T}
    trB = B[1, 1] + B[2, 2]
    detB = B[1, 1] * B[2, 2] - B[1, 2] * B[2, 1]
    if trB > T(1.0) && detB > T(0.25)
        invdet = one(T) / detB
        return true, SMatrix{2, 2, T, 4}(B[2, 2] * invdet, -B[2, 1] * invdet, -B[1, 2] * invdet, B[1, 1] * invdet)
    end
    return false, zero(SMatrix{2, 2, T, 4})
end

@inline function _safe_B_inv(B::SMatrix{3, 3, T, 9}) where {T}
    trB = B[1, 1] + B[2, 2] + B[3, 3]
    c11 = B[2, 2] * B[3, 3] - B[2, 3] * B[3, 2]
    c12 = B[2, 3] * B[3, 1] - B[2, 1] * B[3, 3]
    c13 = B[2, 1] * B[3, 2] - B[2, 2] * B[3, 1]
    detB = B[1, 1] * c11 + B[1, 2] * c12 + B[1, 3] * c13
    if trB > T(1.5) && detB > T(0.15)
        return true, inv(B)
    end
    return false, zero(SMatrix{3, 3, T, 9})
end

@inline function _block_atomic_add_f64!(buf, idx::Int32, val::Float64, ::Val{NWarps} = Val(4)) where {NWarps}
    v = val
    v += CUDA.shfl_down_sync(0xffffffff, v, Int32(16))
    v += CUDA.shfl_down_sync(0xffffffff, v, Int32(8))
    v += CUDA.shfl_down_sync(0xffffffff, v, Int32(4))
    v += CUDA.shfl_down_sync(0xffffffff, v, Int32(2))
    v += CUDA.shfl_down_sync(0xffffffff, v, Int32(1))
    smem = CUDA.CuStaticSharedArray(Float64, NWarps)
    tid = threadIdx().x
    lane = (tid - Int32(1)) & Int32(31)
    warp = ((tid - Int32(1)) >> Int32(5)) + Int32(1)
    if lane == Int32(0)
        @inbounds smem[warp] = v
    end
    CUDA.sync_threads()
    if tid == Int32(1)
        tot = 0.0
        for w in 1:NWarps
            tot += @inbounds smem[w]
        end
        if tot != 0.0
            CUDA.atomic_add!(pointer(buf, idx), tot)
        end
    end
    return nothing
end

@inline _cp_step_active(::Nothing) = true
@inline _cp_step_active(step) = step_active(step)

# ---------------------------------------------------------------------------
# Unified Setup, Block-PCG SpMV/Update, and Apply Kernels (K = D)
# ---------------------------------------------------------------------------

function _cp_reorder_lambda_kernel!(dst, src, perm, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds dst[i] = src[perm[i]]
    return nothing
end

reorder_conservative_pressure!(::Nothing, perm) = nothing
function reorder_conservative_pressure!(st::ConservativePressureState, perm)
    n = Int32(length(st.ws.lambda))
    n <= Int32(0) && return nothing
    blocks = cld(Int(n), _CP_VEC_THREADS)
    @cuda threads=_CP_VEC_THREADS blocks=blocks _cp_reorder_lambda_kernel!(
        st.ws.p, st.ws.lambda, perm, n)
    st.ws.lambda, st.ws.p = st.ws.p, st.ws.lambda
    if !isempty(st.ws.mu)
        @cuda threads=_CP_VEC_THREADS blocks=blocks _cp_reorder_lambda_kernel!(
            st.ws.p_mu, st.ws.mu, perm, n)
        st.ws.mu, st.ws.p_mu = st.ws.p_mu, st.ws.mu
    end
    return nothing
end

@inline _cp_contact_offsets(::Nothing) = nothing
@inline _cp_contact_offsets(data) = hasproperty(data, :contact_offsets) ? data.contact_offsets : nothing
@inline _cp_boundary_slots(::Nothing) = nothing
@inline _cp_boundary_slots(data) = hasproperty(data, :slots) ? data.slots : nothing

# Wall-normal filter: ε (M_w + ε I)^{-1} v — preserves symmetric SPH normal repulsion at walls
# and corners while retaining 100% 1st-order accuracy tangentially and in the interior.
@inline function _wall_normal_filter(Mw::SMatrix{2, 2, T, 4}, v::SVector{2, T}, eps::T) where {T}
    a11 = Mw[1, 1] + eps
    a22 = Mw[2, 2] + eps
    a12 = T(0.5) * (Mw[1, 2] + Mw[2, 1])
    invdet = eps / (a11 * a22 - a12 * a12)
    return SVector{2, T}((a22 * v[1] - a12 * v[2]) * invdet, (-a12 * v[1] + a11 * v[2]) * invdet)
end

@inline function _wall_normal_filter(Mw::SMatrix{3, 3, T, 9}, v::SVector{3, T}, eps::T) where {T}
    a11 = Mw[1, 1] + eps; a22 = Mw[2, 2] + eps; a33 = Mw[3, 3] + eps
    a12 = T(0.5) * (Mw[1, 2] + Mw[2, 1])
    a13 = T(0.5) * (Mw[1, 3] + Mw[3, 1])
    a23 = T(0.5) * (Mw[2, 3] + Mw[3, 2])
    c11 = a22 * a33 - a23 * a23
    c22 = a11 * a33 - a13 * a13
    c33 = a11 * a22 - a12 * a12
    c12 = a13 * a23 - a12 * a33
    c13 = a12 * a23 - a13 * a22
    c23 = a12 * a13 - a11 * a23
    invdet = eps / (a11 * c11 + a12 * c12 + a13 * c13)
    return SVector{3, T}(
        (c11 * v[1] + c12 * v[2] + c13 * v[3]) * invdet,
        (c12 * v[1] + c22 * v[2] + c23 * v[3]) * invdet,
        (c13 * v[1] + c23 * v[2] + c33 * v[3]) * invdet,
    )
end

# Pass 1: Compute active interior mask, r_i = s_i ε (M_w + ε I)^{-1} (F_i^corr - F_i^SPH),
# optional K=1 continuity residual r_mu[i], and optional zero-shear bulk pressure p_bulk[i] & si*B_i^{-1}.
function _cp_rhs_mask_kernel!(lam_out, r_out, mu_out, r_mu_out, p_bulk_out, binv_out,
                              active, scalars, free_surface_mask,
                              Position, Density, Velocity, Pressure, ParticleType,
                              CellStart, WallCellStart, boundary_data, gridarg, SimKernel,
                              m₀::T, c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, fs_thresh::T, bulk_visc::T,
                              n_active::Int32, step,
                              ::Val{Partitioned}, ::Val{CheckTypes}, ::Val{HasPressure},
                              ::Val{ApplyDensity}, ::Val{UseBulk}, ::Val{WarmStart}) where {T, Partitioned, CheckTypes, HasPressure, ApplyDensity, UseBulk, WarmStart}
    _cp_step_active(step) || return nothing
    i = thread_index()
    if i == Int32(1)
        @inbounds begin
            scalars[1] = 0.0
            scalars[2] = 0.0
            scalars[3] = 0.0
            scalars[4] = 0.0
            if ApplyDensity
                scalars[5] = 0.0
                scalars[6] = 0.0
                scalars[7] = 0.0
                scalars[8] = 0.0
            end
        end
    end
    i > n_active && return nothing
    D = length(eltype(Position))
    L = D * D
    if !WarmStart
        @inbounds lam_out[i] = zero(SVector{D, T})
        if ApplyDensity
            @inbounds mu_out[i] = zero(T)
        end
    end
    skip = (CheckTypes && !Partitioned && (@inbounds Int32(ParticleType[i]) != Int32(Fluid))) ||
           (free_surface_mask !== nothing && (@inbounds free_surface_mask[i] != UInt8(0)))
    if skip
        @inbounds begin
            active[i] = UInt8(0)
            r_out[i] = zero(SVector{D, T})
            lam_out[i] = zero(SVector{D, T})
            if ApplyDensity
                r_mu_out[i] = zero(T)
                mu_out[i] = zero(T)
            end
            if UseBulk
                p_bulk_out[i] = zero(T)
                binv_out[i] = zero(SMatrix{D, D, T, L})
            end
        end
        return nothing
    end
    grid = load_grid(gridarg)
    TP = eltype(eltype(Position))
    (; h, h⁻¹, H⁻¹, H²) = SimKernel
    R = Int32(reach(grid))
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    need_vel = ApplyDensity || UseBulk
    @inbounds begin
        xi = Position[i]
        ρi = Density[i]
        Vi = m₀ / ρi
        pi = HasPressure ? Pressure[i] : EquationOfStateGamma7(ρi, c₀, ρ₀, ρ₀⁻¹, p_bg)
        vi = need_vel ? Velocity[i] : zero(SVector{D, T})
        fsph = zero(SVector{D, T})
        gp_diff = zero(SVector{D, T})
        Bi = zero(SMatrix{D, D, T, L})
        Mw = zero(SMatrix{D, D, T, L})
        wall_dir = zero(SVector{D, T})
        w_wall_sum = zero(T)
        J_raw = zero(SMatrix{D, D, T, L})
        dri_sph = zero(T)
        w_sum = Vi * Wᵢⱼ(SimKernel, zero(T))
        c = linear_cell(grid, cell_coords(xi, inv_s))
        WallStart = (CheckTypes && Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
        offsets = CheckTypes ? _cp_contact_offsets(boundary_data) : nothing
        slots = CheckTypes ? _cp_boundary_slots(boundary_data) : nothing
        near_fs = false
        has_wall = false
        for dz in dz_lo:dz_hi
            zoff = dz * ny
            for dy in -R:R
                rowoff = (dy + zoff) * nx
                jlo, jhi = row_range(grid, CellStart, c, rowoff)
                j = jlo
                while j <= jhi
                    if j != i && (!CheckTypes || Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                        xij = SVector{D, T}(xi - Position[j])
                        r2 = dot(xij, xij)
                        if r2 <= H² && r2 > zero(T)
                            is_fluid_j = !CheckTypes || Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                            if is_fluid_j && free_surface_mask !== nothing && free_surface_mask[j] != UInt8(0)
                                near_fs = true
                            end
                            d = sqrt(r2)
                            q = d * h⁻¹
                            ρj = Density[j]
                            Vj = m₀ / ρj
                            pj = HasPressure ? Pressure[j] : EquationOfStateGamma7(ρj, c₀, ρ₀, ρ₀⁻¹, p_bg)
                            need_w = (fs_thresh > zero(T)) || !is_fluid_j
                            if need_w && has_radial_gradient(SimKernel)
                                wj, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                g = rf * xij
                            else
                                g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                wj = need_w ? Wᵢⱼ(SimKernel, q) : zero(T)
                            end
                            fsph -= (pi + pj) * ((Vi * Vj) * g)
                            gp_diff += (Vj * (pj - pi)) * g
                            Bi += -Vj * (xij * g')
                            if need_vel
                                vj = Velocity[j]
                                if ApplyDensity
                                    dri_sph += Vj * dot(vi - vj, g)
                                end
                                J_raw += Vj * ((vj - vi) * g')
                            end
                            if fs_thresh > zero(T)
                                w_sum += Vj * wj
                            end
                            if !is_fluid_j
                                has_wall = true
                                if offsets !== nothing
                                    slot_j = slots === nothing ? j : slots[j]
                                    if slot_j != Int32(0)
                                        off_j = offsets[slot_j]
                                        off_sq = dot(off_j, off_j)
                                        if off_sq > zero(T)
                                            nw = off_j * (one(T) / sqrt(off_sq))
                                            Mw += (Vj * wj) * (nw * nw')
                                        end
                                    end
                                else
                                    wall_dir += Vj * g
                                    w_wall_sum += Vj * wj
                                end
                            end
                        end
                    end
                    j += Int32(1)
                end
                if WallStart !== nothing
                    wlo, whi = row_range(grid, WallStart, c, rowoff)
                    widx = wlo
                    while widx <= whi
                        xij = SVector{D, T}(xi - Position[widx])
                        r2 = dot(xij, xij)
                        if r2 <= H² && r2 > zero(T)
                            has_wall = true
                            d = sqrt(r2)
                            q = d * h⁻¹
                            ρw = Density[widx]
                            Vw = m₀ / ρw
                            pw = EquationOfStateGamma7(ρw, c₀, ρ₀, ρ₀⁻¹, p_bg)
                            if has_radial_gradient(SimKernel)
                                ww, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                g = rf * xij
                            else
                                g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                ww = Wᵢⱼ(SimKernel, q)
                            end
                            fsph -= (pi + pw) * ((Vi * Vw) * g)
                            gp_diff += (Vw * (pw - pi)) * g
                            Bi += -Vw * (xij * g')
                            if need_vel
                                vw = Velocity[widx]
                                if ApplyDensity
                                    dri_sph += Vw * dot(vi - vw, g)
                                end
                                J_raw += Vw * ((vw - vi) * g')
                            end
                            if fs_thresh > zero(T)
                                w_sum += Vw * ww
                            end
                            if offsets !== nothing
                                slot_w = slots === nothing ? widx : slots[widx]
                                if slot_w != Int32(0)
                                    off_w = offsets[slot_w]
                                    off_sq = dot(off_w, off_w)
                                    if off_sq > zero(T)
                                        nw = off_w * (one(T) / sqrt(off_sq))
                                        Mw += (Vw * ww) * (nw * nw')
                                    end
                                end
                            else
                                wall_dir += Vw * g
                                w_wall_sum += Vw * ww
                            end
                        end
                        widx += Int32(1)
                    end
                end
            end
        end
        si = zero(T)
        if !near_fs
            if fs_thresh <= zero(T)
                si = one(T)
            elseif w_sum > fs_thresh
                t = clamp((w_sum - fs_thresh) / T(0.10), zero(T), one(T))
                si = t * t * (T(3) - T(2) * t)
            end
        end
        okB, Binv = si > zero(T) ? _safe_B_inv(Bi) : (false, zero(SMatrix{D, D, T, L}))
        if okB
            F_corr = -Vi * (Binv * gp_diff)
            dF = F_corr - fsph
            if has_wall
                if offsets === nothing
                    wd2 = dot(wall_dir, wall_dir)
                    if wd2 > zero(T) && w_wall_sum > zero(T)
                        nw = wall_dir * (one(T) / sqrt(wd2))
                        Mw = w_wall_sum * (nw * nw')
                    end
                end
                dF = _wall_normal_filter(Mw, dF, T(0.03))
            end
            active[i] = UInt8(1)
            r_out[i] = si * dF
            if need_vel
                div_corr = zero(T)
                for d_idx in 1:D, k_idx in 1:D
                    div_corr += Binv[d_idx, k_idx] * J_raw[k_idx, d_idx]
                end
                if ApplyDensity
                    r_mu_out[i] = si * Vi * (-div_corr - dri_sph)
                end
                if UseBulk
                    p_bulk_out[i] = -(si * bulk_visc * ρi * c₀ * h) * div_corr
                    binv_out[i] = si * Binv
                end
            end
        else
            active[i] = UInt8(0)
            r_out[i] = zero(SVector{D, T})
            lam_out[i] = zero(SVector{D, T})
            if ApplyDensity
                r_mu_out[i] = zero(T)
                mu_out[i] = zero(T)
            end
            if UseBulk
                p_bulk_out[i] = zero(T)
                binv_out[i] = zero(SMatrix{D, D, T, L})
            end
        end
    end
    return nothing
end

# Pass 2: Assemble compact symmetric block diagonal D_i, warm-started momentum residual r_0,
# optional zero-shear bulk force F_bulk (homogeneous Neumann at walls), and optional K=1 scalar continuity setup.
function _cp_diag_init_kernel!(lam_io, r_io, z_out, p_out, dmat_out, dinv_out,
                               mu_io, r_mu_io, z_mu_out, p_mu_out, d_mu_out,
                               p_bulk, binv, active, scalars,
                               Position, Density, ParticleType, CellStart, WallCellStart, gridarg,
                               SimKernel, m₀::T, n_active::Int32, step,
                               ::Val{Partitioned}, ::Val{CheckTypes}, ::Val{NeumannFS},
                               ::Val{ApplyDensity}, ::Val{UseBulk}, ::Val{WarmStart}) where {T, Partitioned, CheckTypes, NeumannFS, ApplyDensity, UseBulk, WarmStart}
    _cp_step_active(step) || return nothing
    i = thread_index()
    D = length(eltype(Position))
    L = D * D
    S = (D * (D + 1)) ÷ 2
    rz_local = 0.0
    rz_mu_local = 0.0
    if i <= n_active
        @inbounds if active[i] == UInt8(0)
            dmat_out[i] = zero(SVector{S, T})
            dinv_out[i] = zero(SVector{S, T})
            z_out[i] = zero(SVector{D, T})
            p_out[i] = zero(SVector{D, T})
            if WarmStart
                lam_io[i] = zero(SVector{D, T})
            end
            if ApplyDensity
                d_mu_out[i] = zero(T)
                z_mu_out[i] = zero(T)
                p_mu_out[i] = zero(T)
                if WarmStart
                    mu_io[i] = zero(T)
                end
            end
        else
            grid = load_grid(gridarg)
            TP = eltype(eltype(Position))
            (; h⁻¹, H⁻¹, H²) = SimKernel
            R = Int32(reach(grid))
            nx = grid.dims[1]
            ny = D == 3 ? grid.dims[2] : Int32(1)
            dz_lo = D == 3 ? -R : Int32(0)
            dz_hi = D == 3 ? R : Int32(0)
            inv_s = bin_scale(grid, TP(H⁻¹))
            @inbounds begin
                xi = Position[i]
                Vi = m₀ / Density[i]
                Vi_m0 = Vi * m₀
                Di = zero(SMatrix{D, D, T, L})
                off_lam = zero(SVector{D, T})
                D_sc = zero(T)
                off_mu = zero(T)
                p_bi = UseBulk ? p_bulk[i] : zero(T)
                gb = zero(SVector{D, T})
                c = linear_cell(grid, cell_coords(xi, inv_s))
                WallStart = (CheckTypes && Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
                for dz in dz_lo:dz_hi
                    zoff = dz * ny
                    for dy in -R:R
                        rowoff = (dy + zoff) * nx
                        jlo, jhi = row_range(grid, CellStart, c, rowoff)
                        j = jlo
                        while j <= jhi
                            if j != i && (!CheckTypes || Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                                is_fluid_j = !CheckTypes || Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                                act_j = is_fluid_j && active[j] != UInt8(0)
                                include_j = !NeumannFS || !is_fluid_j || act_j
                                need_bulk_j = UseBulk && is_fluid_j
                                if include_j || need_bulk_j
                                    xij = SVector{D, T}(xi - Position[j])
                                    r2 = dot(xij, xij)
                                    if r2 <= H² && r2 > zero(T)
                                        d = sqrt(r2)
                                        inv_d = one(T) / d
                                        q = d * h⁻¹
                                        ρj = Density[j]
                                        if has_radial_gradient(SimKernel)
                                            rf = radial_gradient_factor(SimKernel, q, d)
                                            w_rad = abs(rf) * d
                                            if need_bulk_j
                                                Vj = m₀ / ρj
                                                gb += (Vj * (p_bulk[j] - p_bi)) * (rf * xij)
                                            end
                                        else
                                            g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                            w_rad = abs(dot(g, xij * inv_d))
                                            if need_bulk_j
                                                Vj = m₀ / ρj
                                                gb += (Vj * (p_bulk[j] - p_bi)) * g
                                            end
                                        end
                                        if include_j
                                            wij = (Vi_m0 / ρj) * w_rad
                                            cij = wij * (inv_d * inv_d)
                                            Di += cij * (xij * xij')
                                            if WarmStart && act_j
                                                off_lam += (cij * dot(xij, lam_io[j])) * xij
                                            end
                                            if ApplyDensity && act_j
                                                D_sc += wij
                                                if WarmStart
                                                    off_mu += wij * mu_io[j]
                                                end
                                            end
                                        end
                                    end
                                end
                            end
                            j += Int32(1)
                        end
                        if WallStart !== nothing
                            wlo, whi = row_range(grid, WallStart, c, rowoff)
                            widx = wlo
                            while widx <= whi
                                xij = SVector{D, T}(xi - Position[widx])
                                r2 = dot(xij, xij)
                                if r2 <= H² && r2 > zero(T)
                                    d = sqrt(r2)
                                    inv_d = one(T) / d
                                    q = d * h⁻¹
                                    cij = (Vi_m0 / Density[widx]) * _cp_radial_w(SimKernel, q, xij, d, inv_d) * (inv_d * inv_d)
                                    Di += cij * (xij * xij')
                                end
                                widx += Int32(1)
                            end
                        end
                    end
                end
                okD, Dreg, Dinv = _reg_sym_inv(Di)
                if okD
                    r_target = r_io[i]
                    if UseBulk
                        F_bulk = -Vi * (binv[i] * gb)
                        r_target = r_target + F_bulk
                    end
                    ri = if WarmStart
                        r_new = r_target - (_sym_mul(Dreg, lam_io[i]) - off_lam)
                        r_io[i] = r_new
                        r_new
                    else
                        if UseBulk
                            r_io[i] = r_target
                        end
                        r_target
                    end
                    zi = _sym_mul(Dinv, ri)
                    dmat_out[i] = Dreg
                    dinv_out[i] = Dinv
                    z_out[i] = zi
                    p_out[i] = zi
                    rz_local = Float64(dot(ri, zi))
                    if ApplyDensity
                        if D_sc > zero(T)
                            reg_sc = T === Float32 ? T(1e-5) : T(1e-7)
                            d_sc_reg = D_sc * (one(T) + reg_sc)
                            inv_d_sc = one(T) / d_sc_reg
                            r_mi = if WarmStart
                                rm_new = r_mu_io[i] - (d_sc_reg * mu_io[i] - off_mu)
                                r_mu_io[i] = rm_new
                                rm_new
                            else
                                r_mu_io[i]
                            end
                            z_mi = r_mi * inv_d_sc
                            d_mu_out[i] = d_sc_reg
                            z_mu_out[i] = z_mi
                            p_mu_out[i] = z_mi
                            rz_mu_local = Float64(r_mi * z_mi)
                        else
                            d_mu_out[i] = zero(T)
                            z_mu_out[i] = zero(T)
                            p_mu_out[i] = zero(T)
                            if WarmStart
                                mu_io[i] = zero(T)
                            end
                        end
                    end
                else
                    active[i] = UInt8(0)
                    dmat_out[i] = zero(SVector{S, T})
                    dinv_out[i] = zero(SVector{S, T})
                    z_out[i] = zero(SVector{D, T})
                    p_out[i] = zero(SVector{D, T})
                    if WarmStart
                        lam_io[i] = zero(SVector{D, T})
                    end
                    if ApplyDensity
                        d_mu_out[i] = zero(T)
                        z_mu_out[i] = zero(T)
                        p_mu_out[i] = zero(T)
                        if WarmStart
                            mu_io[i] = zero(T)
                        end
                    end
                end
            end
        end
    end
    _block_atomic_add_f64!(scalars, Int32(1), rz_local)
    if ApplyDensity
        _block_atomic_add_f64!(scalars, Int32(5), rz_mu_local)
    end
    return nothing
end

# Matrix-free Block-PCG SpMV (L2-resident):
#   Ap_i = D_i p_i - ∑_{j active} c_ij (x_ij · p_j) x_ij
#   and (when ApplyDensity=true) fused K=1 scalar SpMV: Ap_mu_i = D_sc_i p_mu_i - ∑_{j active} w_ij p_mu_j
function _cp_spmv_kernel!(Ap_out, p_in, dmat, Ap_mu_out, p_mu_in, d_mu, active, scalars,
                          Position, Density, ParticleType, CellStart, gridarg, SimKernel,
                          m₀::T, n_active::Int32, cur::Int32, nxt::Int32, step,
                          ::Val{Partitioned}, ::Val{CheckTypes}, ::Val{ApplyDensity}) where {T, Partitioned, CheckTypes, ApplyDensity}
    _cp_step_active(step) || return nothing
    i = thread_index()
    if i == Int32(1)
        @inbounds scalars[Int32(1) + nxt] = 0.0
        if ApplyDensity
            @inbounds scalars[Int32(5) + nxt] = 0.0
        end
    end
    D = length(eltype(Position))
    pAp_local = 0.0
    pAp_mu_local = 0.0
    if i <= n_active
        @inbounds if active[i] == UInt8(0)
            Ap_out[i] = zero(SVector{D, T})
            if ApplyDensity
                Ap_mu_out[i] = zero(T)
            end
        else
            grid = load_grid(gridarg)
            TP = eltype(eltype(Position))
            (; h⁻¹, H⁻¹, H²) = SimKernel
            R = Int32(reach(grid))
            nx = grid.dims[1]
            ny = D == 3 ? grid.dims[2] : Int32(1)
            dz_lo = D == 3 ? -R : Int32(0)
            dz_hi = D == 3 ? R : Int32(0)
            inv_s = bin_scale(grid, TP(H⁻¹))
            xi = Position[i]
            Vi_m0 = (m₀ / Density[i]) * m₀
            pi_vec = p_in[i]
            accL = _sym_mul(dmat[i], pi_vec)
            pmi = ApplyDensity ? p_mu_in[i] : zero(T)
            acc_mu = ApplyDensity ? d_mu[i] * pmi : zero(T)
            c = linear_cell(grid, cell_coords(xi, inv_s))
            for dz in dz_lo:dz_hi
                zoff = dz * ny
                for dy in -R:R
                    jlo, jhi = row_range(grid, CellStart, c, (dy + zoff) * nx)
                    j = jlo
                    while j <= jhi
                        if j != i && (!CheckTypes || Partitioned || Int32(ParticleType[j]) == Int32(Fluid))
                            if active[j] != UInt8(0)
                                xij = SVector{D, T}(xi - Position[j])
                                r2 = dot(xij, xij)
                                if r2 <= H² && r2 > zero(T)
                                    d = sqrt(r2)
                                    inv_d = one(T) / d
                                    q = d * h⁻¹
                                    wij = (Vi_m0 / Density[j]) * _cp_radial_w(SimKernel, q, xij, d, inv_d)
                                    cij = wij * (inv_d * inv_d)
                                    accL -= (cij * dot(xij, p_in[j])) * xij
                                    if ApplyDensity
                                        acc_mu -= wij * p_mu_in[j]
                                    end
                                end
                            end
                        end
                        j += Int32(1)
                    end
                end
            end
            Ap_out[i] = accL
            pAp_local = Float64(dot(pi_vec, accL))
            if ApplyDensity
                Ap_mu_out[i] = acc_mu
                pAp_mu_local = Float64(pmi * acc_mu)
            end
        end
    end
    _block_atomic_add_f64!(scalars, Int32(3) + cur, pAp_local)
    if ApplyDensity
        _block_atomic_add_f64!(scalars, Int32(7) + cur, pAp_mu_local)
    end
    return nothing
end

function _cp_update_kernel!(lam, r, z, p, Ap, dinv,
                            mu, r_mu, z_mu, p_mu, Ap_mu, d_mu,
                            active, scalars, n_active::Int32,
                            cur::Int32, nxt::Int32, step, ::Val{T}, ::Val{ApplyDensity}) where {T, ApplyDensity}
    _cp_step_active(step) || return nothing
    i = thread_index()
    if i == Int32(1)
        @inbounds scalars[Int32(3) + nxt] = 0.0
        if ApplyDensity
            @inbounds scalars[Int32(7) + nxt] = 0.0
        end
    end
    rz_local = 0.0
    rz_mu_local = 0.0
    if i <= n_active
        @inbounds if active[i] != UInt8(0)
            rz_cur = scalars[Int32(1) + cur]
            pAp_cur = scalars[Int32(3) + cur]
            alpha = (pAp_cur > 1e-30 && rz_cur > 1e-30) ? T(rz_cur / pAp_cur) : zero(T)
            lam[i] = lam[i] + alpha * p[i]
            ri_new = r[i] - alpha * Ap[i]
            zi_new = _sym_mul(dinv[i], ri_new)
            r[i] = ri_new
            z[i] = zi_new
            rz_local = Float64(dot(ri_new, zi_new))
            if ApplyDensity
                d_sc = d_mu[i]
                if d_sc > zero(T)
                    rz_m = scalars[Int32(5) + cur]
                    pAp_m = scalars[Int32(7) + cur]
                    alpha_m = (pAp_m > 1e-30 && rz_m > 1e-30) ? T(rz_m / pAp_m) : zero(T)
                    mu[i] = mu[i] + alpha_m * p_mu[i]
                    rm_new = r_mu[i] - alpha_m * Ap_mu[i]
                    zm_new = rm_new / d_sc
                    r_mu[i] = rm_new
                    z_mu[i] = zm_new
                    rz_mu_local = Float64(rm_new * zm_new)
                end
            end
        end
    end
    _block_atomic_add_f64!(scalars, Int32(1) + nxt, rz_local, Val(8))
    if ApplyDensity
        _block_atomic_add_f64!(scalars, Int32(5) + nxt, rz_mu_local, Val(8))
    end
    return nothing
end

function _cp_p_update_kernel!(p, z, p_mu, z_mu, active, scalars, n_active::Int32,
                              cur::Int32, nxt::Int32, step, ::Val{T}, ::Val{ApplyDensity}) where {T, ApplyDensity}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if active[i] != UInt8(0)
        rz_cur = scalars[Int32(1) + cur]
        rz_nxt = scalars[Int32(1) + nxt]
        beta_cg = (rz_cur > 1e-30 && rz_nxt > 1e-30) ? T(rz_nxt / rz_cur) : zero(T)
        p[i] = z[i] + beta_cg * p[i]
        if ApplyDensity
            rz_m_cur = scalars[Int32(5) + cur]
            rz_m_nxt = scalars[Int32(5) + nxt]
            beta_m = (rz_m_cur > 1e-30 && rz_m_nxt > 1e-30) ? T(rz_m_nxt / rz_m_cur) : zero(T)
            p_mu[i] = z_mu[i] + beta_m * p_mu[i]
        end
    end
    return nothing
end

# Standalone full acceleration kernel: a_i = (F_i^SPH + ∑_j ΔF_ij) / m_0
function _cp_accel_kernel!(Acceleration, lam, active, Position, Density, Pressure, CellStart, gridarg,
                           SimKernel, m₀::T, beta::T, n::Int32) where {T}
    i = thread_index()
    i > n && return nothing
    grid = load_grid(gridarg)
    D = length(eltype(Position))
    (; h⁻¹, H⁻¹, H²) = SimKernel
    R = Int32(reach(grid))
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, H⁻¹)
    @inbounds begin
        xi = Position[i]
        Vi = m₀ / Density[i]
        pi = Pressure[i]
        li = lam[i]
        act_i = active[i] != UInt8(0)
        f_acc = zero(SVector{D, T})
        c = linear_cell(grid, cell_coords(xi, inv_s))
        for dz in dz_lo:dz_hi
            zoff = dz * ny
            for dy in -R:R
                jlo, jhi = row_range(grid, CellStart, c, (dy + zoff) * nx)
                j = jlo
                while j <= jhi
                    if j != i
                        xij = xi - Position[j]
                        r2 = dot(xij, xij)
                        if r2 <= H² && r2 > zero(T)
                            d = sqrt(r2)
                            q = d * h⁻¹
                            Vj = m₀ / Density[j]
                            pj = Pressure[j]
                            g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                            Asph = (Vi * Vj) * g
                            f_acc -= (pi + pj) * Asph
                            if act_i || active[j] != UInt8(0)
                                e = xij / d
                                wij = abs(dot(Asph, e))
                                df_mag = wij * dot(li - lam[j], e)
                                if isfinite(beta)
                                    lim = beta * abs(pi + pj) * wij
                                    df_mag = clamp(df_mag, -lim, lim)
                                end
                                f_acc += df_mag * e
                            end
                        end
                    end
                    j += Int32(1)
                end
            end
        end
        Acceleration[i] = f_acc / m₀
    end
    return nothing
end

# Solver additive delta kernel on top of standard symmetric SPH:
#   Acceleration[i] += (1 / m_0) ∑_j clamp(w_ij ((λ_i - λ_j)·e_ij), -lim, lim) e_ij
#   and (when ApplyDensity=true) fused K=1 pairwise-conservative continuity correction:
#   dρdtI[i]        += (ρ_i / V_i) ∑_{j active fluid} w_ij (μ_i - μ_j)
# Free-surface fluid edges (!active[i] || !active[j]) carry zero flux (Neumann), while solid walls
# carry λ_wall = 0 (Dirichlet) for momentum and zero flux (Neumann) for continuity.
function _cp_solver_apply_delta_kernel!(Acceleration, dρdtI, lam, mu, active, Position, Density, ParticleType,
                                        CellStart, WallCellStart, gridarg, SimKernel,
                                        m₀::T, c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, beta::T,
                                        n_active::Int32, step, ::Val{Partitioned}, ::Val{ApplyDensity}) where {T, Partitioned, ApplyDensity}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if active[i] == UInt8(0) || (!Partitioned && Int32(ParticleType[i]) != Int32(Fluid))
        return nothing
    end
    grid = load_grid(gridarg)
    D = length(eltype(Position))
    TP = eltype(eltype(Position))
    (; h⁻¹, H⁻¹, H²) = SimKernel
    R = Int32(reach(grid))
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    @inbounds begin
        xi = Position[i]
        ρi = Density[i]
        Vi = m₀ / ρi
        pi = EquationOfStateGamma7(ρi, c₀, ρ₀, ρ₀⁻¹, p_bg)
        li = lam[i]
        mui = ApplyDensity ? mu[i] : zero(T)
        df_acc = zero(SVector{D, T})
        dQ_acc = zero(T)
        c = linear_cell(grid, cell_coords(xi, inv_s))
        WallStart = (Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
        for dz in dz_lo:dz_hi
            zoff = dz * ny
            for dy in -R:R
                rowoff = (dy + zoff) * nx
                jlo, jhi = row_range(grid, CellStart, c, rowoff)
                j = jlo
                while j <= jhi
                    if j != i && (Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                        is_fluid_j = Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                        act_j = is_fluid_j && active[j] != UInt8(0)
                        if !is_fluid_j || act_j
                            xij = SVector{D, T}(xi - Position[j])
                            r2 = dot(xij, xij)
                            if r2 <= H² && r2 > zero(T)
                                d = sqrt(r2)
                                inv_d = one(T) / d
                                q = d * h⁻¹
                                ρj = Density[j]
                                e = xij * inv_d
                                wij = ((Vi * m₀) / ρj) * _cp_radial_w(SimKernel, q, xij, d, inv_d)
                                lj = is_fluid_j ? lam[j] : zero(SVector{D, T})
                                df_mag = wij * dot(li - lj, e)
                                if isfinite(beta)
                                    pj = EquationOfStateGamma7(ρj, c₀, ρ₀, ρ₀⁻¹, p_bg)
                                    lim = beta * abs(pi + pj) * wij
                                    df_mag = clamp(df_mag, -lim, lim)
                                end
                                df_acc += df_mag * e
                                if ApplyDensity && act_j
                                    dQ_acc += wij * (mui - mu[j])
                                end
                            end
                        end
                    end
                    j += Int32(1)
                end
                if WallStart !== nothing
                    wlo, whi = row_range(grid, WallStart, c, rowoff)
                    widx = wlo
                    while widx <= whi
                        xij = SVector{D, T}(xi - Position[widx])
                        r2 = dot(xij, xij)
                        if r2 <= H² && r2 > zero(T)
                            d = sqrt(r2)
                            inv_d = one(T) / d
                            q = d * h⁻¹
                            ρw = Density[widx]
                            e = xij * inv_d
                            wij = ((Vi * m₀) / ρw) * _cp_radial_w(SimKernel, q, xij, d, inv_d)
                            df_mag = wij * dot(li, e)
                            if isfinite(beta)
                                pw = EquationOfStateGamma7(ρw, c₀, ρ₀, ρ₀⁻¹, p_bg)
                                lim = beta * abs(pi + pw) * wij
                                df_mag = clamp(df_mag, -lim, lim)
                            end
                            df_acc += df_mag * e
                        end
                        widx += Int32(1)
                    end
                end
            end
        end
        Acceleration[i] += df_acc / m₀
        if ApplyDensity
            dρdtI[i] += (ρi / Vi) * dQ_acc
        end
    end
    return nothing
end

# Pure-gather opposite reaction onto Floating particles so fluid + floating linear AND angular
# momentum are conserved to machine precision (even with custom floating interaction_mass).
function _cp_solver_floating_reaction_kernel!(Acceleration, lam, active, Position, Density, ParticleType,
                                              GroupMarker, floating_indices, floating_masses,
                                              CellStart, gridarg, SimKernel,
                                              m₀::T, c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, beta::T,
                                              n_floating::Int32, step, ::Val{Partitioned}) where {T, Partitioned}
    _cp_step_active(step) || return nothing
    k = thread_index()
    k > n_floating && return nothing
    @inbounds w = floating_indices[k]
    @inbounds if Int32(ParticleType[w]) == Int32(Frozen)
        return nothing
    end
    grid = load_grid(gridarg)
    D = length(eltype(Position))
    TP = eltype(eltype(Position))
    (; h⁻¹, H⁻¹, H²) = SimKernel
    R = Int32(reach(grid))
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    @inbounds begin
        xw = Position[w]
        ρw = Density[w]
        Vw = m₀ / ρw
        pw = isfinite(beta) ? EquationOfStateGamma7(ρw, c₀, ρ₀, ρ₀⁻¹, p_bg) : zero(T)
        df_w = zero(SVector{D, T})
        c = linear_cell(grid, cell_coords(xw, inv_s))
        for dz in dz_lo:dz_hi
            zoff = dz * ny
            for dy in -R:R
                jlo, jhi = row_range(grid, CellStart, c, (dy + zoff) * nx)
                j = jlo
                while j <= jhi
                    if j != w && (Partitioned || Int32(ParticleType[j]) == Int32(Fluid))
                        if active[j] != UInt8(0)
                            # Exact opposite of fluid j's fluid-wall term: x_jw = x_j - x_w
                            xjw = SVector{D, T}(Position[j] - xw)
                            r2 = dot(xjw, xjw)
                            if r2 <= H² && r2 > zero(T)
                                d = sqrt(r2)
                                inv_d = one(T) / d
                                q = d * h⁻¹
                                ρj = Density[j]
                                e = xjw * inv_d
                                wij = ((Vw * m₀) / ρj) * _cp_radial_w(SimKernel, q, xjw, d, inv_d)
                                df_mag = wij * dot(lam[j], e)
                                if isfinite(beta)
                                    pj = EquationOfStateGamma7(ρj, c₀, ρ₀, ρ₀⁻¹, p_bg)
                                    lim = beta * abs(pj + pw) * wij
                                    df_mag = clamp(df_mag, -lim, lim)
                                end
                                df_w -= df_mag * e
                            end
                        end
                    end
                    j += Int32(1)
                end
            end
        end
        mw = floating_masses === nothing ? m₀ : floating_masses[GroupMarker[w]]
        Acceleration[w] += df_w / mw
    end
    return nothing
end

function _run_force_pcg!(ws::ConservativePressureWorkspace{D, T}, Position, Density, Velocity, Pressure,
                         ParticleType, CellStart, WallCellStart, boundary_data, grid, SimKernel,
                         m₀::T, c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, fs_thresh::T, bulk_visc::T,
                         iterations::Int, n_active::Int32, free_surface_mask, step,
                         part_val::Val{Partitioned}, check_types::Val{CheckTypes},
                         has_pressure::Val{HasPressure}, apply_density::Val{ApplyDensity},
                         use_bulk::Val{UseBulk}, neumann_fs::Val{NeumannFS}, warm_start::Val{WarmStart};
                         fastmath::Bool = false) where {D, T, Partitioned, CheckTypes, HasPressure, ApplyDensity, UseBulk, NeumannFS, WarmStart}
    blocks = cld(Int(n_active), _CP_THREADS)
    vec_blocks = cld(Int(n_active), _CP_VEC_THREADS)
    if fastmath
        @cuda threads=_CP_THREADS blocks=blocks fastmath=true _cp_rhs_mask_kernel!(
            ws.lambda, ws.r, ws.mu, ws.r_mu, ws.p_bulk, ws.binv,
            ws.active, ws.scalars, free_surface_mask,
            Position, Density, Velocity, Pressure, ParticleType,
            CellStart, WallCellStart, boundary_data, grid, SimKernel,
            m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, fs_thresh, bulk_visc, n_active, step,
            part_val, check_types, has_pressure, apply_density, use_bulk, warm_start)
        @cuda threads=_CP_THREADS blocks=blocks fastmath=true _cp_diag_init_kernel!(
            ws.lambda, ws.r, ws.z, ws.p, ws.dmat, ws.dinv,
            ws.mu, ws.r_mu, ws.z_mu, ws.p_mu, ws.d_mu,
            ws.p_bulk, ws.binv, ws.active, ws.scalars,
            Position, Density, ParticleType, CellStart, WallCellStart, grid, SimKernel,
            m₀, n_active, step, part_val, check_types, neumann_fs, apply_density, use_bulk, warm_start)
    else
        @cuda threads=_CP_THREADS blocks=blocks _cp_rhs_mask_kernel!(
            ws.lambda, ws.r, ws.mu, ws.r_mu, ws.p_bulk, ws.binv,
            ws.active, ws.scalars, free_surface_mask,
            Position, Density, Velocity, Pressure, ParticleType,
            CellStart, WallCellStart, boundary_data, grid, SimKernel,
            m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, fs_thresh, bulk_visc, n_active, step,
            part_val, check_types, has_pressure, apply_density, use_bulk, warm_start)
        @cuda threads=_CP_THREADS blocks=blocks _cp_diag_init_kernel!(
            ws.lambda, ws.r, ws.z, ws.p, ws.dmat, ws.dinv,
            ws.mu, ws.r_mu, ws.z_mu, ws.p_mu, ws.d_mu,
            ws.p_bulk, ws.binv, ws.active, ws.scalars,
            Position, Density, ParticleType, CellStart, WallCellStart, grid, SimKernel,
            m₀, n_active, step, part_val, check_types, neumann_fs, apply_density, use_bulk, warm_start)
    end
    for k in 1:iterations
        cur = Int32((k - 1) & 1)
        nxt = Int32(k & 1)
        if fastmath
            @cuda threads=_CP_THREADS blocks=blocks fastmath=true _cp_spmv_kernel!(
                ws.Ap, ws.p, ws.dmat, ws.Ap_mu, ws.p_mu, ws.d_mu, ws.active, ws.scalars,
                Position, Density, ParticleType, CellStart, grid, SimKernel,
                m₀, n_active, cur, nxt, step, part_val, check_types, apply_density)
            @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=true _cp_update_kernel!(
                ws.lambda, ws.r, ws.z, ws.p, ws.Ap, ws.dinv,
                ws.mu, ws.r_mu, ws.z_mu, ws.p_mu, ws.Ap_mu, ws.d_mu,
                ws.active, ws.scalars, n_active, cur, nxt, step, Val(T), apply_density)
            if k < iterations
                @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=true _cp_p_update_kernel!(
                    ws.p, ws.z, ws.p_mu, ws.z_mu, ws.active, ws.scalars, n_active, cur, nxt, step, Val(T), apply_density)
            end
        else
            @cuda threads=_CP_THREADS blocks=blocks _cp_spmv_kernel!(
                ws.Ap, ws.p, ws.dmat, ws.Ap_mu, ws.p_mu, ws.d_mu, ws.active, ws.scalars,
                Position, Density, ParticleType, CellStart, grid, SimKernel,
                m₀, n_active, cur, nxt, step, part_val, check_types, apply_density)
            @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_update_kernel!(
                ws.lambda, ws.r, ws.z, ws.p, ws.Ap, ws.dinv,
                ws.mu, ws.r_mu, ws.z_mu, ws.p_mu, ws.Ap_mu, ws.d_mu,
                ws.active, ws.scalars, n_active, cur, nxt, step, Val(T), apply_density)
            if k < iterations
                @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_p_update_kernel!(
                    ws.p, ws.z, ws.p_mu, ws.z_mu, ws.active, ws.scalars, n_active, cur, nxt, step, Val(T), apply_density)
            end
        end
    end
    return ws.lambda
end

"""
    solve_conservative_pressure_lambda!(ws, Position, Density, Pressure, CellStart, grid, SimKernel, m₀, cfg)

Compute the 1st-order strictly-central force projection multipliers `λ ∈ R^D`
in `ws` using `cfg.iterations` Block-PCG sweeps. Returns `ws.lambda`.
"""
function solve_conservative_pressure_lambda!(ws::ConservativePressureWorkspace{D, T}, Position, Density, Pressure,
                                             CellStart, grid, SimKernel, m₀, cfg::ConservativePressure) where {D, T}
    n = Int32(length(Position))
    n == 0 && return ws.lambda
    return _run_force_pcg!(ws, Position, Density, nothing, Pressure, nothing, CellStart, nothing, nothing, grid, SimKernel,
                           T(m₀), zero(T), one(T), one(T), zero(T), T(cfg.free_surface_threshold), zero(T),
                           cfg.iterations, n, nothing, nothing,
                           Val(false), Val(false), Val(true), Val(false), Val(false), Val(false), Val(false); fastmath = false)
end

"""
    launch_conservative_pressure_acceleration!(Acceleration, ws, Position, Density, Pressure,
                                               CellStart, grid, SimKernel, m₀, cfg)

Solve for the 1st-order force-projection multipliers `λ` and write the
strictly-central, 1st-order conservative pressure acceleration into `Acceleration`.
"""
function launch_conservative_pressure_acceleration!(Acceleration, ws::ConservativePressureWorkspace{D, T},
                                                    Position, Density, Pressure, CellStart, grid,
                                                    SimKernel, m₀, cfg::ConservativePressure) where {D, T}
    n = Int32(length(Position))
    n == 0 && return nothing
    lam = solve_conservative_pressure_lambda!(ws, Position, Density, Pressure, CellStart, grid, SimKernel, m₀, cfg)
    blocks = cld(Int(n), _CP_THREADS)
    @cuda threads=_CP_THREADS blocks=blocks _cp_accel_kernel!(
        Acceleration, lam, ws.active, Position, Density, Pressure, CellStart, grid, SimKernel,
        T(m₀), T(cfg.max_correction_ratio), n)
    return nothing
end

"""
    launch_conservative_pressure_delta!(state, Acceleration, Position, Density, ParticleType,
                                        CellStart, WallCellStart, grid, SimKernel, SimConstants, n_fluid;
                                        free_surface_mask = nothing, dρdtI = nothing, Velocity = nothing, step = nothing)

Solve for the 1st-order force-projection multipliers `λ ∈ R^D` (and optional `K = 1`
pairwise-conservative continuity multipliers `μ` and zero-shear bulk divergence damping)
and accumulate the additive strictly-central conservative corrections directly into
`Acceleration` (and `dρdtI` when `apply_to_density = true`) on top of standard symmetric SPH.
"""
function launch_conservative_pressure_delta!(state::ConservativePressureState{D, T}, Acceleration,
                                             Position, Density, ParticleType, CellStart, WallCellStart,
                                             grid, SimKernel, SimConstants, n_fluid;
                                             free_surface_mask = nothing,
                                             boundary_data = nothing,
                                             dρdtI = nothing, Velocity = nothing,
                                             GroupMarker = nothing, floating = nothing,
                                             step = nothing) where {D, T}
    (; cfg, ws) = state
    cfg.iterations == 0 && return nothing
    partitioned = WallCellStart !== nothing && n_fluid !== nothing
    n_active = Int32(partitioned ? n_fluid : length(Position))
    n_active <= Int32(0) && return nothing
    part_val = Val(partitioned)
    m₀ = T(SimConstants.m₀)
    c₀ = T(SimConstants.c₀)
    ρ₀ = T(SimConstants.ρ₀)
    ρ₀⁻¹ = inv(ρ₀)
    p_bg = T(SimConstants.BackgroundPressure)
    apply_rho = cfg.apply_to_density && dρdtI !== nothing && Velocity !== nothing && !isempty(ws.mu)
    use_bulk = cfg.bulk_viscosity > zero(T) && Velocity !== nothing && !isempty(ws.p_bulk)
    lam = _run_force_pcg!(ws, Position, Density, Velocity, nothing, ParticleType, CellStart, WallCellStart, boundary_data, grid, SimKernel,
                          m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, cfg.free_surface_threshold, cfg.bulk_viscosity,
                          cfg.iterations, n_active, free_surface_mask, step,
                          part_val, Val(true), Val(false), Val(apply_rho), Val(use_bulk), Val(true), Val(true); fastmath = true)
    blocks = cld(Int(n_active), _CP_THREADS)
    @cuda threads=_CP_THREADS blocks=blocks fastmath=true _cp_solver_apply_delta_kernel!(
        Acceleration, dρdtI, lam, ws.mu, ws.active, Position, Density, ParticleType,
        CellStart, WallCellStart, grid, SimKernel, m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, cfg.max_correction_ratio,
        n_active, step, part_val, Val(apply_rho))
    if floating !== nothing && floating.active && GroupMarker !== nothing
        n_fl = Int32(length(floating.indices))
        if n_fl > Int32(0)
            fl_blocks = cld(Int(n_fl), _CP_THREADS)
            @cuda threads=_CP_THREADS blocks=fl_blocks fastmath=true _cp_solver_floating_reaction_kernel!(
                Acceleration, lam, ws.active, Position, Density, ParticleType,
                GroupMarker, floating.indices, floating.interaction_mass,
                CellStart, grid, SimKernel, m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, cfg.max_correction_ratio,
                n_fl, step, part_val)
        end
    end
    return nothing
end

"""
    conservative_pressure_reference(positions, densities, pressures, kernel, m₀, cfg;
                                    velocities = nothing, c₀ = 0.0)

Pure-CPU O(N²) reference implementation of the strictly-central 1st-order
conservative force projection (plus optional `K = 1` pairwise-conservative
continuity projection and zero-shear bulk divergence damping) for unit testing
and GPU parity verification.
Returns `(acc, lam, r)` (or `(acc, drho, lam, r)` when `velocities !== nothing`).
"""
function conservative_pressure_reference(positions::AbstractVector{SVector{D, T}},
                                         densities::AbstractVector{T},
                                         pressures::AbstractVector{T},
                                         kernel, m₀::T, cfg::ConservativePressure;
                                         velocities = nothing, c₀::Real = zero(T)) where {D, T}
    n = length(positions)
    L = D * D
    S = (D * (D + 1)) ÷ 2
    (; h, h⁻¹, H²) = kernel
    r = zeros(SVector{D, T}, n)
    z = zeros(SVector{D, T}, n)
    p = zeros(SVector{D, T}, n)
    lam = zeros(SVector{D, T}, n)
    Ap = zeros(SVector{D, T}, n)
    dmat = zeros(SVector{S, T}, n)
    dinv = zeros(SVector{S, T}, n)
    F_sph = zeros(SVector{D, T}, n)
    drho_sph = velocities === nothing ? nothing : zeros(T, n)
    apply_rho = velocities !== nothing && cfg.apply_to_density
    use_bulk = velocities !== nothing && cfg.bulk_viscosity > zero(cfg.bulk_viscosity) && c₀ > 0
    mu = zeros(T, apply_rho ? n : 0)
    r_mu = zeros(T, apply_rho ? n : 0)
    z_mu = zeros(T, apply_rho ? n : 0)
    p_mu = zeros(T, apply_rho ? n : 0)
    Ap_mu = zeros(T, apply_rho ? n : 0)
    d_mu = zeros(T, apply_rho ? n : 0)
    p_bulk = zeros(T, use_bulk ? n : 0)
    binv_arr = zeros(SMatrix{D, D, T, L}, use_bulk ? n : 0)
    active = falses(n)
    fs_thresh = T(cfg.free_surface_threshold)
    beta = T(cfg.max_correction_ratio)
    bulk_visc = T(cfg.bulk_viscosity)
    c0_t = T(c₀)
    w0 = Wᵢⱼ(kernel, zero(T))

    for i in 1:n
        Vi = m₀ / densities[i]
        pi = pressures[i]
        w_sum = Vi * w0
        fsph = zero(SVector{D, T})
        gp_diff = zero(SVector{D, T})
        Bi = zero(SMatrix{D, D, T, L})
        Di = zero(SMatrix{D, D, T, L})
        J_raw = zero(SMatrix{D, D, T, L})
        dri_sph = zero(T)
        for j in 1:n
            i == j && continue
            xij = positions[i] - positions[j]
            r2 = dot(xij, xij)
            if r2 <= H² && r2 > zero(T)
                d = sqrt(r2)
                q = d * h⁻¹
                Vj = m₀ / densities[j]
                pj = pressures[j]
                g = ∇Wᵢⱼ(kernel, q, xij, d)
                Asph = (Vi * Vj) * g
                e = xij / d
                fsph -= (pi + pj) * Asph
                gp_diff += (Vj * (pj - pi)) * g
                Bi += -Vj * (xij * g')
                Di += abs(dot(Asph, e)) * (e * e')
                if velocities !== nothing
                    dri_sph += Vj * dot(velocities[i] - velocities[j], g)
                    J_raw += Vj * ((velocities[j] - velocities[i]) * g')
                end
                if fs_thresh > zero(T)
                    w_sum += Vj * Wᵢⱼ(kernel, q)
                end
            end
        end
        F_sph[i] = fsph
        if drho_sph !== nothing
            drho_sph[i] = densities[i] * dri_sph
        end
        si = if fs_thresh <= zero(T)
            one(T)
        elseif w_sum <= fs_thresh
            zero(T)
        else
            t = clamp((w_sum - fs_thresh) / T(0.10), zero(T), one(T))
            t * t * (T(3) - T(2) * t)
        end
        okB, Binv = si > zero(T) ? _safe_B_inv(Bi) : (false, zero(SMatrix{D, D, T, L}))
        okD, Dreg, Dinv_i = okB ? _reg_sym_inv(Di) : (false, zero(SVector{S, T}), zero(SVector{S, T}))
        if okD
            F_corr = -Vi * (Binv * gp_diff)
            r[i] = si * (F_corr - fsph)
            active[i] = true
            dmat[i] = Dreg
            dinv[i] = Dinv_i
            if apply_rho || use_bulk
                div_corr = zero(T)
                for d_idx in 1:D, k_idx in 1:D
                    div_corr += Binv[d_idx, k_idx] * J_raw[k_idx, d_idx]
                end
                if apply_rho
                    r_mu[i] = si * Vi * (-div_corr - dri_sph)
                end
                if use_bulk
                    p_bulk[i] = -(si * bulk_visc * densities[i] * c0_t * h) * div_corr
                    binv_arr[i] = si * Binv
                end
            end
        end
    end

    # Pass 2: bulk gradient force + scalar K=1 diagonal setup + PCG initialization
    rz = 0.0
    rz_mu = 0.0
    for i in 1:n
        active[i] || continue
        Vi = m₀ / densities[i]
        if use_bulk
            gb = zero(SVector{D, T})
            for j in 1:n
                i == j && continue
                xij = positions[i] - positions[j]
                r2 = dot(xij, xij)
                if r2 <= H² && r2 > zero(T)
                    d = sqrt(r2)
                    Vj = m₀ / densities[j]
                    gb += (Vj * (p_bulk[j] - p_bulk[i])) * ∇Wᵢⱼ(kernel, d * h⁻¹, xij, d)
                end
            end
            r[i] = r[i] - Vi * (binv_arr[i] * gb)
        end
        zi = _sym_mul(dinv[i], r[i])
        z[i] = zi
        p[i] = zi
        rz += Float64(dot(r[i], zi))
        if apply_rho
            D_sc = zero(T)
            for j in 1:n
                (i == j || !active[j]) && continue
                xij = positions[i] - positions[j]
                r2 = dot(xij, xij)
                if r2 <= H² && r2 > zero(T)
                    d = sqrt(r2)
                    e = xij / d
                    D_sc += abs((Vi * (m₀ / densities[j])) * dot(∇Wᵢⱼ(kernel, d * h⁻¹, xij, d), e))
                end
            end
            if D_sc > zero(T)
                reg_sc = T === Float32 ? T(1e-5) : T(1e-7)
                d_mu[i] = D_sc * (one(T) + reg_sc)
                z_mu[i] = r_mu[i] / d_mu[i]
                p_mu[i] = z_mu[i]
                rz_mu += Float64(r_mu[i] * z_mu[i])
            end
        end
    end

    for k in 1:cfg.iterations
        pAp = 0.0
        pAp_mu = 0.0
        for i in 1:n
            if !active[i]
                Ap[i] = zero(SVector{D, T})
                apply_rho && (Ap_mu[i] = zero(T))
                continue
            end
            Vi = m₀ / densities[i]
            accL = _sym_mul(dmat[i], p[i])
            acc_mu = apply_rho ? d_mu[i] * p_mu[i] : zero(T)
            for j in 1:n
                (i == j || !active[j]) && continue
                xij = positions[i] - positions[j]
                r2 = dot(xij, xij)
                if r2 <= H² && r2 > zero(T)
                    d = sqrt(r2)
                    q = d * h⁻¹
                    Vj = m₀ / densities[j]
                    e = xij / d
                    wij = abs((Vi * Vj) * dot(∇Wᵢⱼ(kernel, q, xij, d), e))
                    accL -= (wij * dot(e, p[j])) * e
                    if apply_rho
                        acc_mu -= wij * p_mu[j]
                    end
                end
            end
            Ap[i] = accL
            pAp += Float64(dot(p[i], accL))
            if apply_rho
                Ap_mu[i] = acc_mu
                pAp_mu += Float64(p_mu[i] * acc_mu)
            end
        end
        alpha = (pAp > 1e-30 && rz > 1e-30) ? T(rz / pAp) : zero(T)
        alpha_m = (apply_rho && pAp_mu > 1e-30 && rz_mu > 1e-30) ? T(rz_mu / pAp_mu) : zero(T)
        rz_nxt = 0.0
        rz_mu_nxt = 0.0
        for i in 1:n
            active[i] || continue
            lam[i] = lam[i] + alpha * p[i]
            ri_new = r[i] - alpha * Ap[i]
            zi_new = _sym_mul(dinv[i], ri_new)
            r[i] = ri_new
            z[i] = zi_new
            rz_nxt += Float64(dot(ri_new, zi_new))
            if apply_rho && d_mu[i] > zero(T)
                mu[i] = mu[i] + alpha_m * p_mu[i]
                rm_new = r_mu[i] - alpha_m * Ap_mu[i]
                zm_new = rm_new / d_mu[i]
                r_mu[i] = rm_new
                z_mu[i] = zm_new
                rz_mu_nxt += Float64(rm_new * zm_new)
            end
        end
        if k < cfg.iterations
            beta_cg = (rz > 1e-30 && rz_nxt > 1e-30) ? T(rz_nxt / rz) : zero(T)
            beta_m = (apply_rho && rz_mu > 1e-30 && rz_mu_nxt > 1e-30) ? T(rz_mu_nxt / rz_mu) : zero(T)
            for i in 1:n
                active[i] || continue
                p[i] = z[i] + beta_cg * p[i]
                if apply_rho && d_mu[i] > zero(T)
                    p_mu[i] = z_mu[i] + beta_m * p_mu[i]
                end
            end
        end
        rz = rz_nxt
        rz_mu = rz_mu_nxt
    end

    acc = zeros(SVector{D, T}, n)
    drho = drho_sph === nothing ? nothing : copy(drho_sph)
    for i in 1:n
        Vi = m₀ / densities[i]
        pi = pressures[i]
        li = lam[i]
        mui = apply_rho ? mu[i] : zero(T)
        df = zero(SVector{D, T})
        dQ = zero(T)
        for j in 1:n
            i == j && continue
            (active[i] || active[j]) || continue
            xij = positions[i] - positions[j]
            r2 = dot(xij, xij)
            if r2 <= H² && r2 > zero(T)
                d = sqrt(r2)
                q = d * h⁻¹
                Vj = m₀ / densities[j]
                e = xij / d
                wij = abs((Vi * Vj) * dot(∇Wᵢⱼ(kernel, q, xij, d), e))
                df_mag = wij * dot(li - lam[j], e)
                if isfinite(beta)
                    lim = beta * abs(pi + pressures[j]) * wij
                    df_mag = clamp(df_mag, -lim, lim)
                end
                df += df_mag * e
                if apply_rho && active[i] && active[j]
                    dQ += wij * (mui - mu[j])
                end
            end
        end
        acc[i] = (F_sph[i] + df) / m₀
        if apply_rho
            drho[i] += (densities[i] / Vi) * dQ
        end
    end
    return drho === nothing ? (acc, lam, r) : (acc, drho, lam, r)
end

end
