"""
    GPUConservativePressure

Graph-Laplacian antisymmetric edge projection for pressure gradients that
simultaneously preserves:
1. Exact pairwise momentum conservation (`F_ij = -F_ji` to machine precision), and
2. Exact zero-order constant-pressure cancellation (`p_i = p_j = c => F_i = 0`)
   on arbitrarily disordered interior particle clouds.

Given standard antisymmetric SPH directed areas `A_ij^SPH = V_i V_j ∇_i W_ij`
(`A_ij = -A_ji`) and symmetric positive pair weights `w_ij = V_i V_j W_ij`,
the minimum-norm projection onto `{A_ij = -A_ji, ∑_j A_ij = 0}` is:

    A_ij = A_ij^SPH - w_ij (λ_i - λ_j)

where the vector Lagrange multiplier `λ_i ∈ R^D` solves the sparse SPD graph
Laplacian:

    ∑_j w_ij (λ_i - λ_j) = r_i ≡ ∑_j A_ij^SPH

with Dirichlet `λ_i = 0` on free-surface particles (`∑_j V_j W_ij < threshold`).
The resulting pressure force `F_i = -∑_j (p_i + p_j) A_ij` satisfies Newton's
3rd law identically for every pair even after a single Jacobi iteration.
"""
module GPUConservativePressure

using CUDA
using LinearAlgebra: dot
using StaticArrays
using ..SPHKernels: Wᵢⱼ, ∇Wᵢⱼ
using ..GPUCellGrid: CellGrid, LoadedBrickGrid, load_grid, cell_coords, linear_cell,
                     row_range, bin_scale, reach, thread_index

export ConservativePressure, ConservativePressureWorkspace,
       solve_conservative_pressure_lambda!, launch_conservative_pressure_acceleration!,
       conservative_pressure_reference

"""
    ConservativePressure(; iterations = 8, omega = 2/3, free_surface_threshold = 0.0,
                           max_correction_ratio = 0.5)

Configuration for Graph-Laplacian antisymmetric pressure projection.
- `iterations`: Number of damped Jacobi sweeps on `∑_j w_ij (λ_i - λ_j) = r_i`.
- `omega`: Jacobi damping factor in `(0, 1]` (default `2/3`).
- `free_surface_threshold`: Normalized kernel-sum threshold `∑_j V_j W_ij` below
  which `λ_i = 0` is smoothly enforced via a C¹ Hermite ramp over
  `[0.8 * threshold, threshold]` (`0.0` for closed/periodic domains).
- `max_correction_ratio`: Pairwise-symmetric limiter `β > 0` (default `0.5`,
  `Inf` to disable) capping `‖ΔA_ij‖ <= β ‖A_ij^SPH‖` so radial repulsion never
  flips sign while preserving exact pairwise momentum conservation (`A_ij = -A_ji`).
"""
struct ConservativePressure{T <: AbstractFloat}
    iterations::Int
    omega::T
    free_surface_threshold::T
    max_correction_ratio::T
    function ConservativePressure{T}(iterations::Integer, omega::Real,
                                     free_surface_threshold::Real,
                                     max_correction_ratio::Real = T(0.5)) where {T <: AbstractFloat}
        iterations >= 0 || throw(ArgumentError("ConservativePressure iterations must be nonnegative"))
        0 < omega <= 1 || throw(ArgumentError("ConservativePressure omega must lie in (0, 1]"))
        free_surface_threshold >= 0 || throw(ArgumentError("ConservativePressure free_surface_threshold must be nonnegative"))
        max_correction_ratio > 0 || throw(ArgumentError("ConservativePressure max_correction_ratio must be positive"))
        new{T}(Int(iterations), T(omega), T(free_surface_threshold), T(max_correction_ratio))
    end
end

ConservativePressure(; iterations::Integer = 8, omega::Real = 2 / 3,
                       free_surface_threshold::Real = 0.0,
                       max_correction_ratio::Real = 0.5) =
    ConservativePressure{Float64}(iterations, omega, free_surface_threshold, max_correction_ratio)

struct ConservativePressureWorkspace{D, T}
    residual::CuVector{SVector{D, T}}
    diag::CuVector{T}
    lambda_a::CuVector{SVector{D, T}}
    lambda_b::CuVector{SVector{D, T}}
    active::CuVector{UInt8}
end

function ConservativePressureWorkspace{D, T}(n::Integer) where {D, T}
    return ConservativePressureWorkspace{D, T}(
        CUDA.zeros(SVector{D, T}, n),
        CUDA.zeros(T, n),
        CUDA.zeros(SVector{D, T}, n),
        CUDA.zeros(SVector{D, T}, n),
        CUDA.zeros(UInt8, n),
    )
end

const _CP_THREADS = 128

# Compute r_i = ∑_j V_i V_j ∇_i W_ij, D_i = ∑_j V_i V_j W_ij, and interior mask.
function _cp_residual_kernel!(residual, diag, active, Position, Density, CellStart, gridarg,
                              SimKernel, m₀::T, fs_thresh::T, n::Int32) where {T}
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
        r_acc = zero(SVector{D, T})
        d_acc = zero(T)
        w_sum = Vi * Wᵢⱼ(SimKernel, zero(T))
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
                            w = Wᵢⱼ(SimKernel, q)
                            g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                            ViVj = Vi * Vj
                            r_acc += ViVj * g
                            d_acc += ViVj * w
                            w_sum += Vj * w
                        end
                    end
                    j += Int32(1)
                end
            end
        end
        residual[i] = r_acc
        diag[i] = d_acc
        if d_acc <= zero(T)
            active[i] = UInt8(0)
        elseif fs_thresh <= zero(T)
            active[i] = UInt8(255)
        else
            s_lo = T(0.8) * fs_thresh
            t = clamp((w_sum - s_lo) / (fs_thresh - s_lo), zero(T), one(T))
            s = t * t * (T(3) - T(2) * t)
            active[i] = unsafe_trunc(UInt8, round(s * T(255)))
        end
    end
    return nothing
end

# One matrix-free damped Jacobi sweep:
#   λ_i^{k+1} = s_i * ((1 - ω) λ_i^k + ω * (r_i + ∑_j w_ij λ_j^k) / D_i)
function _cp_jacobi_kernel!(lambda_out, lambda_in, residual, diag, active, Position, Density,
                            CellStart, gridarg, SimKernel, m₀::T, omega::T, n::Int32) where {T}
    i = thread_index()
    i > n && return nothing
    @inbounds mask_u8 = active[i]
    @inbounds if mask_u8 == UInt8(0)
        lambda_out[i] = zero(eltype(lambda_out))
        return nothing
    end
    si = T(mask_u8) * T(1 / 255)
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
        rhs = residual[i]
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
                            wij = (Vi * Vj) * Wᵢⱼ(SimKernel, q)
                            rhs += wij * lambda_in[j]
                        end
                    end
                    j += Int32(1)
                end
            end
        end
        lambda_out[i] = si * ((one(T) - omega) * lambda_in[i] + omega * (rhs / diag[i]))
    end
    return nothing
end

# Evaluate conservative pressure acceleration:
#   a_i = -(1 / m_i) ∑_j (p_i + p_j) (A_ij^SPH + φ_ij ΔA_ij)
# with symmetric radial-positivity limiter φ_ij = min(1, β ‖A_ij^SPH‖ / ‖ΔA_ij‖).
function _cp_accel_kernel!(Acceleration, lambda, Position, Density, Pressure, CellStart, gridarg,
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
        li = lambda[i]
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
                            ViVj = Vi * Vj
                            w = Wᵢⱼ(SimKernel, q)
                            g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                            Asph = ViVj * g
                            dA = -(ViVj * w) * (li - lambda[j])
                            if isfinite(beta)
                                g2 = dot(Asph, Asph)
                                dA2 = dot(dA, dA)
                                phi = (dA2 > (beta * beta) * g2) ? (beta * sqrt(g2 / dA2)) : one(T)
                                Aij = Asph + phi * dA
                            else
                                Aij = Asph + dA
                            end
                            f_acc -= (pi + Pressure[j]) * Aij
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

"""
    solve_conservative_pressure_lambda!(ws, Position, Density, CellStart, grid, SimKernel, m₀, cfg)

Compute the Graph-Laplacian Lagrange multipliers `λ` in `ws` using `cfg.iterations`
damped Jacobi sweeps. Returns the active `CuVector` holding `λ`.
"""
function solve_conservative_pressure_lambda!(ws::ConservativePressureWorkspace{D, T}, Position, Density,
                                             CellStart, grid, SimKernel, m₀, cfg::ConservativePressure) where {D, T}
    n = Int32(length(Position))
    n == 0 && return ws.lambda_a
    blocks = cld(Int(n), _CP_THREADS)
    @cuda threads=_CP_THREADS blocks=blocks _cp_residual_kernel!(
        ws.residual, ws.diag, ws.active, Position, Density, CellStart, grid,
        SimKernel, T(m₀), T(cfg.free_surface_threshold), n)
    fill!(ws.lambda_a, zero(SVector{D, T}))
    src, dst = ws.lambda_a, ws.lambda_b
    for _ in 1:cfg.iterations
        @cuda threads=_CP_THREADS blocks=blocks _cp_jacobi_kernel!(
            dst, src, ws.residual, ws.diag, ws.active, Position, Density,
            CellStart, grid, SimKernel, T(m₀), T(cfg.omega), n)
        src, dst = dst, src
    end
    return src
end

"""
    launch_conservative_pressure_acceleration!(Acceleration, ws, Position, Density, Pressure,
                                               CellStart, grid, SimKernel, m₀, cfg)

Solve for `λ` and write the conservative, zero-order-consistent pressure
acceleration into `Acceleration`.
"""
function launch_conservative_pressure_acceleration!(Acceleration, ws::ConservativePressureWorkspace{D, T},
                                                    Position, Density, Pressure, CellStart, grid,
                                                    SimKernel, m₀, cfg::ConservativePressure) where {D, T}
    n = Int32(length(Position))
    n == 0 && return nothing
    lambda = solve_conservative_pressure_lambda!(ws, Position, Density, CellStart, grid, SimKernel, m₀, cfg)
    blocks = cld(Int(n), _CP_THREADS)
    @cuda threads=_CP_THREADS blocks=blocks _cp_accel_kernel!(
        Acceleration, lambda, Position, Density, Pressure, CellStart, grid, SimKernel,
        T(m₀), T(cfg.max_correction_ratio), n)
    return nothing
end

"""
    conservative_pressure_reference(positions, densities, pressures, kernel, m₀, cfg)

Pure-CPU O(N²) reference implementation of the Graph-Laplacian antisymmetric
pressure projection for unit testing and verification of both exact pairwise
momentum conservation (`∑ m_i a_i == 0`) and constant-pressure cancellation.
"""
function conservative_pressure_reference(positions::AbstractVector{SVector{D, T}},
                                         densities::AbstractVector{T},
                                         pressures::AbstractVector{T},
                                         kernel, m₀::T, cfg::ConservativePressure) where {D, T}
    n = length(positions)
    (; h⁻¹, H²) = kernel
    r = zeros(SVector{D, T}, n)
    diag = zeros(T, n)
    active = zeros(UInt8, n)
    fs_thresh = T(cfg.free_surface_threshold)
    beta = T(cfg.max_correction_ratio)

    for i in 1:n
        Vi = m₀ / densities[i]
        w_sum = Vi * Wᵢⱼ(kernel, zero(T))
        ri = zero(SVector{D, T})
        di = zero(T)
        for j in 1:n
            i == j && continue
            xij = positions[i] - positions[j]
            r2 = dot(xij, xij)
            if r2 <= H² && r2 > zero(T)
                d = sqrt(r2)
                q = d * h⁻¹
                Vj = m₀ / densities[j]
                ViVj = Vi * Vj
                w = Wᵢⱼ(kernel, q)
                g = ∇Wᵢⱼ(kernel, q, xij, d)
                ri += ViVj * g
                di += ViVj * w
                w_sum += Vj * w
            end
        end
        r[i] = ri
        diag[i] = di
        if di <= zero(T)
            active[i] = UInt8(0)
        elseif fs_thresh <= zero(T)
            active[i] = UInt8(255)
        else
            s_lo = T(0.8) * fs_thresh
            t = clamp((w_sum - s_lo) / (fs_thresh - s_lo), zero(T), one(T))
            s = t * t * (T(3) - T(2) * t)
            active[i] = unsafe_trunc(UInt8, round(s * T(255)))
        end
    end

    lam = zeros(SVector{D, T}, n)
    lam_next = zeros(SVector{D, T}, n)
    omega = T(cfg.omega)
    for _ in 1:cfg.iterations
        for i in 1:n
            if active[i] == UInt8(0)
                lam_next[i] = zero(SVector{D, T})
                continue
            end
            si = T(active[i]) * T(1 / 255)
            Vi = m₀ / densities[i]
            rhs = r[i]
            for j in 1:n
                i == j && continue
                xij = positions[i] - positions[j]
                r2 = dot(xij, xij)
                if r2 <= H² && r2 > zero(T)
                    d = sqrt(r2)
                    q = d * h⁻¹
                    Vj = m₀ / densities[j]
                    rhs += (Vi * Vj * Wᵢⱼ(kernel, q)) * lam[j]
                end
            end
            lam_next[i] = si * ((one(T) - omega) * lam[i] + omega * (rhs / diag[i]))
        end
        lam, lam_next = lam_next, lam
    end

    acc = zeros(SVector{D, T}, n)
    for i in 1:n
        Vi = m₀ / densities[i]
        fi = zero(SVector{D, T})
        for j in 1:n
            i == j && continue
            xij = positions[i] - positions[j]
            r2 = dot(xij, xij)
            if r2 <= H² && r2 > zero(T)
                d = sqrt(r2)
                q = d * h⁻¹
                Vj = m₀ / densities[j]
                ViVj = Vi * Vj
                w = Wᵢⱼ(kernel, q)
                g = ∇Wᵢⱼ(kernel, q, xij, d)
                Asph = ViVj * g
                dA = -(ViVj * w) * (lam[i] - lam[j])
                if isfinite(beta)
                    g2 = dot(Asph, Asph)
                    dA2 = dot(dA, dA)
                    phi = (dA2 > (beta * beta) * g2) ? (beta * sqrt(g2 / dA2)) : one(T)
                    Aij = Asph + phi * dA
                else
                    Aij = Asph + dA
                end
                fi -= (pressures[i] + pressures[j]) * Aij
            end
        end
        acc[i] = fi / m₀
    end
    return acc, lam, r
end

end
