"""
CUDA kernels for the SPH time step.

All kernels use a *gather* formulation: the thread(s) of particle `i` loop
over the particles of the neighbouring cells and sum the contributions into
registers, then write the totals once. There are no atomics, no per thread
accumulation arrays and no reduction step.

Small cases do not have enough particles to fill the GPU with one thread per
particle, so the neighbour loop of a particle can be split over `K` lanes of
a warp (`K` a power of two up to 32): lane `k` visits every `K`-th candidate
of each cell row and the partial sums are combined with warp shuffles.

The CPU code evaluates every pair once and assigns the two halves of a pair
to `i` and `j`. Reference density diffusion assigns equal-and-opposite terms,
but its neighbor reciprocal-density weight makes their magnitude depend on
which particle is chosen first. A user supplied model may also depend on that
choice. To reproduce the CPU results exactly the gather kernel reconstructs which particle of a pair
was the CPU's `i`: for pairs inside one cell the lower index, for pairs in
different cells the particle in the cell that is processed (the higher index,
because the CPU stencil only visits cells with a lower linear index). Both
particles of a pair reach the same decision, so the rule stays consistent for
any grid; it only reproduces the CPU's choice with the CPU's cells of edge
`H` (`GPUCellSubdivision = 1` and `GPUXCellSubdivision = 1`). Opt-in radial linear diffusion instead
averages the two reciprocal-density weights and evaluates from the target
particle's viewpoint, removing that diffusion term's orientation dependence.
The separate Fourtakas inner model also evaluates from the target viewpoint;
it suppresses the whole diffusion sum when the support contains a wall.
Radial artificial viscosity and pressure share one final gradient multiplication;
this reassociation changes rounding relative to separate vector forces.
Reference artificial viscosity uses the same force fusion with interaction fast
math, independently of the selected density-diffusion formula and pair ordering.

Every kernel of a time step takes the device resident step state (`step`, see
`GPUStepState`) and reads the step size and the simulated time from it; the
first thing each kernel does is to return when the stop flag is set. The grid
description is read from a one element device vector (`load_grid`), so none
of the launch arguments of a step change between steps.

Positions may be stored in a higher precision than the working precision
(`GPUDoublePosition`). The pair loops then read cell relative positions
(`PosCell`, see `GPUCellGrid`) instead of the positions: the interaction and
mDBC kernels take a *pair source* argument, which is either the position
array itself or the `PosCell` array, and form every pair vector with
`pair_vector`. The element-wise kernels update the positions in their own
precision (the increments are promoted) and write the cell relative form of
the positions they produce: the half step kernel for the half step positions,
the final step kernel for the start-of-step positions of the next step. The
kernels that move particles between two final steps (prescribed motion,
floating body placement) refresh the form of the particles they move, and a
cell list rebuild refreshes it for every particle (`launch_pos_cells!`).
"""
module GPUKernels

using CUDA
using Adapt
using StaticArrays
using LinearAlgebra

using ..SPHKernels
using ..AuxiliaryFunctions: llvm_assume
using ..GPUL2Policy: resolve_l2_window, with_l2_window, set_stream_access_policy!, reset_stream_access_policy!
using ..SPHViscosityModels
using ..SPHViscosityModels: ArtificialViscosityLike, LaminarLike, LaminarSPSLike, device_viscosity
using ..SPHDensityDiffusionModels
using ..SimulationEquations
using ..SimulationEquations: inverse_equation_of_state_gamma7_clamped
using ..SimulationGeometry
using ..PeriodicBoundaries: PeriodicBoundary, PeriodicBox
using ..GPUCellGrid
using ..GPUReductions
using ..GPUStepState
using ..DampingZones: damped_velocity
using ..GPUPairwiseTimesteps: reset_pair_signal!, store_pair_signal!, acoustic_denominator, clear_pair_signal_partials!, DisjointPairOffset
using ..GPUPairwiseTimesteps: PairSignalPartials, pair_signal_accumulator, reduced_pair_signal
using ..GPUPairwiseTimesteps: integration_pair_maximum, compact_pair_signal!
using ..GPUDivergenceCleaning: cleaning_psi, cleaning_acceleration, cleaning_derivative!, cleaning_predict!, cleaning_commit!,
    cleaning_rk4_stage!, cleaning_rk4_final!,
    signal_value, store_signal!, cleaning_timestep, initialize_signal!
using ..SimulationMetaDataConfiguration: NoMDBC, SimpleMDBC, UpdatedMDBC, DBCPlus, SalihBC, ClonedPressureBoundary, DualSPHysicsSymplectic,
    is_planar_shifting, is_consistent_shifting, is_concentration_shifting, shifting_fraction, shifting_strength, shifting_repulsion, shifting_free_surface,
    shifting_ale, shifting_ricci, corrected_pressure_enabled

export launch_interactions!, launch_symmetric_interactions!, launch_renormalized_density_gradient!, launch_mdbc!, launch_motion!, launch_half_step!, launch_final_step!,
       launch_rk4_stage!, launch_rk4_final!,
       launch_prepare_interactions!, launch_refresh_vel_rho_p!, launch_finish!, launch_commit!, launch_step_reduction!, launch_squared_step_reduction!, launch_pos_cells!,
       step_map, step_reduce, choose_lanes, radial_interactions_supported, symmetric_interactions_supported,
       symmetric_interaction_blocks, SYMMETRIC_DEFAULT_THREADS, scalar_sps_supported, ELEMENTWISE_THREADS,
       ContiguousTargets

"""
    ContiguousTargets(offset::Int32, count::Int32)

Zero-indirection target descriptor representing the contiguous particle range
`(offset + 1) : (offset + count)`. Passed by value in kernel arguments so
`targets[idx]` compiles to `offset + idx` with zero global memory loads.
"""
struct ContiguousTargets
    offset::Int32
    count::Int32
end
Base.length(t::ContiguousTargets) = Int(t.count)
Base.isempty(t::ContiguousTargets) = t.count <= Int32(0)
@inline Base.getindex(t::ContiguousTargets, k::Integer) = t.offset + Int32(k)

const ELEMENTWISE_THREADS = REDUCE_THREADS
const FULL_MASK = 0xffffffff

include("GPUTimestepDiagnostics.jl")

# Use counter-based row iteration even for the 3/9-row stencil at reach one.
# It preserves the same neighbor order as the tuple returned by cell_rows.
@inline interaction_rows(grid::CellGrid{D, R}) where {D, R} =
    GPUCellGrid.CellRows{D, R}(grid.dims[1], grid.dims[1] * grid.dims[2])
@inline interaction_rows(grid::YMajorCellGrid{R}) where {R} =
    GPUCellGrid.CellRows{3, R}(grid.dims[1] * grid.dims[3], grid.dims[1])
@inline interaction_rows(::SplitXCellGrid{D, R}) where {D, R} =
    GPUCellGrid.CellRows{D, R}(Int32(0), Int32(0))
@inline interaction_rows(::LoadedBrickGrid{3, R}) where {R} =
    GPUCellGrid.CellRows{3, R}(Int32(0), Int32(0))

include("GPUPeriodicSearch.jl")

"""
    radial_interactions_supported(kernel, diffusion, viscosity) -> Bool

Whether the opt-in radial specialization is implemented for this combination:
2D/3D Float32/Float64 Wendland C2, zero/linear density diffusion, and
zero/artificial/laminar/SPS viscosity. SPS retains its original tensor
calculation and CPU pair orientation. Linear diffusion uses a symmetric
reciprocal-density average, changing the reference diffusion operator in
addition to rounding. This is a capability check, not an accuracy or
performance guarantee. Unsupported combinations use reference interactions.
"""
radial_interactions_supported(kernel, diffusion, viscosity) = false
function radial_interactions_supported(::SPHKernelInstance{<:WendlandC2, D, T},
                                       ::Union{ZeroDensityDiffusion, LinearDensityDiffusion, ZeroGravityLinearDensityDiffusion},
                                       ::Union{ZeroViscosity, ArtificialViscosity, Laminar, LaminarSPS}) where {D, T}
    return D in (2, 3) && T in (Float32, Float64)
end

"""
    scalar_sps_supported(kernel, viscosity) -> Bool

Whether the separate opt-in rank-one SPS stress contraction is implemented:
2D/3D Float32/Float64 with `LaminarSPS`. The original pair orientation and
closure are retained, but reassociated arithmetic can change rounding.
"""
scalar_sps_supported(kernel, viscosity) = false
function scalar_sps_supported(::SPHKernelInstance{K, D, T}, ::LaminarSPS) where {K, D, T}
    return D in (2, 3) && T in (Float32, Float64)
end

# Keep previews, the driver and standalone launches on the same capability checks.
function interaction_options(kernel, diffusion, viscosity; radial::Bool = false, scalar_sps::Bool = false,
                             preload_types::Bool = false)
    radial_supported = radial_interactions_supported(kernel, diffusion, viscosity)
    sps_supported = scalar_sps_supported(kernel, viscosity)
    use_radial = radial && radial_supported
    preload_supported = diffusion isa LinearDensityDiffusion
    return (; radial = use_radial, scalar_sps = scalar_sps && sps_supported,
        preload_types = preload_types && preload_supported && !use_radial,
        radial_supported, scalar_sps_supported = sps_supported, preload_types_supported = preload_supported)
end

#---------------------------------------------------------------
# Helpers shared by the kernels
#---------------------------------------------------------------

"""
    choose_lanes(n; target = 4 * resident threads of the device) -> K

Number of warp lanes per particle for the gather kernels: 1 for large particle
counts, more for small ones so that at least `target` threads are launched.
Always a power of two between 1 and 32.
"""
function choose_lanes(n::Integer; target::Integer = 4 * CUDA.attribute(CUDA.device(),
                                                          CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT) * 2048)
    n <= 0 && return 1
    k = nextpow(2, cld(target, n))
    return clamp(k, 1, 32)
end

"""
    choose_lanes(n, ::Val{D}; target = 4 * resident threads of the device) -> K

Choose gather lanes using a smaller occupancy target than the legacy
dimension-independent selector. Three-dimensional neighborhoods use one
resident thread's worth of particle-lanes; two-dimensional neighborhoods use
one quarter, reflecting their lower candidate count.
"""
function choose_lanes(n::Integer, ::Val{D}; target::Integer = 4 * CUDA.attribute(CUDA.device(),
                                                                       CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT) * 2048) where {D}
    D in (2, 3) || throw(ArgumentError("automatic GPU lane selection supports 2D and 3D, got $D"))
    scale = D == 2 ? 16 : 4
    return choose_lanes(n; target = cld(target, scale))
end

@inline _flag_bool(x::Bool) = x
@inline _flag_bool(::Val{B}) where {B} = Bool(B)

# Warp shuffle reduction of the `K` consecutive lanes of a particle. All
# lanes of the warp must execute this (no early return before it).
@inline function lanes_sum(x::T, ::Val{K}) where {T <: Real, K}
    K == 1 && return x
    s = K ÷ 2
    while s >= 1
        x += CUDA.shfl_down_sync(FULL_MASK, x, s, K)
        s ÷= 2
    end
    return x
end

@inline function lanes_min(x::T, ::Val{K}) where {T <: Real, K}
    K == 1 && return x
    s = K ÷ 2
    while s >= 1
        x = min(x, CUDA.shfl_down_sync(FULL_MASK, x, s, K))
        s ÷= 2
    end
    return x
end

@inline function lanes_sum(x::SVector{N, T}, ::Val{K}) where {N, T, K}
    K == 1 && return x
    return SVector{N, T}(ntuple(k -> lanes_sum(x[k], Val(K)), Val(N)))
end

@inline function lanes_sum(x::SMatrix{N, M, T, L}, ::Val{K}) where {N, M, T, L, K}
    K == 1 && return x
    return SMatrix{N, M, T, L}(ntuple(k -> lanes_sum(x[k], Val(K)), Val(L)))
end

@inline function lanes_allreduce(x::T, ::Val{K}) where {T <: Real, K}
    K == 1 && return x
    s = K ÷ 2
    while s >= 1
        x += CUDA.shfl_xor_sync(FULL_MASK, x, s, K)
        s ÷= 2
    end
    return x
end

@inline function lanes_allreduce(x::SVector{N, T}, ::Val{K}) where {N, T, K}
    K == 1 && return x
    return SVector{N, T}(ntuple(k -> lanes_allreduce(x[k], Val(K)), Val(N)))
end

#---------------------------------------------------------------
# Free-surface detection and normal projection for ConsistentShifting
# (Marrone et al. 2010; Sun et al. 2019, Eq. 20–21).
#---------------------------------------------------------------

struct _FreeSurfaceShiftAcc{D, T, M, P, WM}
    grad::SVector{D, T}
    grad_plain::SVector{D, T}
    wall_dir::SVector{D, T}
    B::SVector{M, T}
    pressure_diff::P
    wall_M::WM
end
@inline _FreeSurfaceShiftAcc(grad::SVector{D, T}, grad_plain::SVector{D, T}, wall_dir::SVector{D, T}, B::SVector{M, T}, pressure_diff::P) where {D, T, M, P} =
    _FreeSurfaceShiftAcc(grad, grad_plain, wall_dir, B, pressure_diff, nothing)

@inline _zero_sym_tensor(::Val{2}, ::Type{T}) where {T} = SVector{3, T}(zero(T), zero(T), zero(T))
@inline _zero_sym_tensor(::Val{3}, ::Type{T}) where {T} = SVector{6, T}(zero(T), zero(T), zero(T), zero(T), zero(T), zero(T))

@inline function _init_shift_acc(::Val{D}, ::Type{T}, ::Val{FlagShift}, ::Val{TIC} = Val(false)) where {D, T, FlagShift, TIC}
    if (is_consistent_shifting(Val(FlagShift)) && shifting_free_surface(FlagShift)) || TIC
        z = zero(SVector{D, T})
        cp = corrected_pressure_enabled(Val(FlagShift))
        zm = _zero_sym_tensor(Val(D), T)
        return _FreeSurfaceShiftAcc(z, z, z, zm, cp ? z : nothing, cp ? zm : nothing)
    end
    return zero(SVector{D, T})
end

@inline _accum_wall_normal_tensor(::Nothing, n, w) = nothing
@inline function _accum_wall_normal_tensor(M::SVector{3, T}, n::SVector{2, T}, w::T) where {T}
    return SVector{3, T}(M[1] + w * n[1] * n[1], M[2] + w * n[1] * n[2], M[3] + w * n[2] * n[2])
end
@inline function _accum_wall_normal_tensor(M::SVector{6, T}, n::SVector{3, T}, w::T) where {T}
    return SVector{6, T}(
        M[1] + w * n[1] * n[1], M[2] + w * n[1] * n[2], M[3] + w * n[1] * n[3],
        M[4] + w * n[2] * n[2], M[5] + w * n[2] * n[3], M[6] + w * n[3] * n[3],
    )
end
@inline _add_sym_diag(M::SVector{3, T}, ε::T) where {T} = SVector{3, T}(M[1] + ε, M[2], M[3] + ε)
@inline _add_sym_diag(M::SVector{6, T}, ε::T) where {T} = SVector{6, T}(M[1] + ε, M[2], M[3], M[4] + ε, M[5], M[6] + ε)

@inline function _accum_sym_tensor(B::SVector{3, T}, x::SVector{2, T}, g::SVector{2, T}, vol::T) where {T}
    return SVector{3, T}(
        B[1] - x[1] * g[1] * vol,
        B[2] - T(0.5) * (x[1] * g[2] + x[2] * g[1]) * vol,
        B[3] - x[2] * g[2] * vol,
    )
end

@inline function _accum_sym_tensor(B::SVector{6, T}, x::SVector{3, T}, g::SVector{3, T}, vol::T) where {T}
    return SVector{6, T}(
        B[1] - x[1] * g[1] * vol,
        B[2] - T(0.5) * (x[1] * g[2] + x[2] * g[1]) * vol,
        B[3] - T(0.5) * (x[1] * g[3] + x[3] * g[1]) * vol,
        B[4] - x[2] * g[2] * vol,
        B[5] - T(0.5) * (x[2] * g[3] + x[3] * g[2]) * vol,
        B[6] - x[3] * g[3] * vol,
    )
end

# For radial kernels (`∇W = radial_factor * x`), `-x ⊗ (g * vol)` is already
# symmetric, eliminating redundant cross-term products and `0.5` averaging.
@inline function _accum_sym_tensor_radial(B::SVector{3, T}, x::SVector{2, T}, g_vol::SVector{2, T}) where {T}
    return SVector{3, T}(
        B[1] - x[1] * g_vol[1],
        B[2] - x[1] * g_vol[2],
        B[3] - x[2] * g_vol[2],
    )
end

@inline function _accum_sym_tensor_radial(B::SVector{6, T}, x::SVector{3, T}, g_vol::SVector{3, T}) where {T}
    return SVector{6, T}(
        B[1] - x[1] * g_vol[1],
        B[2] - x[1] * g_vol[2],
        B[3] - x[1] * g_vol[3],
        B[4] - x[2] * g_vol[2],
        B[5] - x[2] * g_vol[3],
        B[6] - x[3] * g_vol[3],
    )
end

@inline _accum_shift_grad(acc::SVector{D, T}, x::SVector{D, T}, g::SVector{D, T}, vol::T, weight::T, wall_j::Bool = false, wall_n::SVector{D, T} = zero(x), w_wall::T = zero(T)) where {D, T} =
    acc + (weight * vol) * g

@inline function _accum_shift_grad(acc::_FreeSurfaceShiftAcc{D, T, M}, x::SVector{D, T}, g::SVector{D, T}, vol::T, weight::T, wall_j::Bool = false, wall_n::SVector{D, T} = zero(x), w_wall::T = zero(T)) where {D, T, M}
    g_vol = vol * g
    wm = (wall_j && acc.wall_M !== nothing && w_wall > zero(T)) ? _accum_wall_normal_tensor(acc.wall_M, wall_n, vol * w_wall) : acc.wall_M
    return _FreeSurfaceShiftAcc(
        acc.grad + weight * g_vol,
        acc.grad_plain + g_vol,
        wall_j ? (acc.wall_dir + g_vol) : acc.wall_dir,
        _accum_sym_tensor(acc.B, x, g, vol),
        acc.pressure_diff,
        wm,
    )
end

@inline _accum_shift_grad_radial(acc::SVector{D, T}, x::SVector{D, T}, radial_factor::T, vol::T, weight::T, wall_j::Bool = false, wall_n::SVector{D, T} = zero(x), w_wall::T = zero(T)) where {D, T} =
    acc + ((weight * vol) * radial_factor) * x

@inline function _accum_shift_grad_radial(acc::_FreeSurfaceShiftAcc{D, T, M}, x::SVector{D, T}, radial_factor::T, vol::T, weight::T, wall_j::Bool = false, wall_n::SVector{D, T} = zero(x), w_wall::T = zero(T)) where {D, T, M}
    g_vol = (vol * radial_factor) * x
    wm = (wall_j && acc.wall_M !== nothing && w_wall > zero(T)) ? _accum_wall_normal_tensor(acc.wall_M, wall_n, vol * w_wall) : acc.wall_M
    return _FreeSurfaceShiftAcc(
        acc.grad + weight * g_vol,
        acc.grad_plain + g_vol,
        wall_j ? (acc.wall_dir + g_vol) : acc.wall_dir,
        _accum_sym_tensor_radial(acc.B, x, g_vol),
        acc.pressure_diff,
        wm,
    )
end

@inline function lanes_sum(acc::_FreeSurfaceShiftAcc{D, T, M}, ::Val{K}) where {D, T, M, K}
    K == 1 && return acc
    return _FreeSurfaceShiftAcc(
        lanes_sum(acc.grad, Val(K)),
        lanes_sum(acc.grad_plain, Val(K)),
        lanes_sum(acc.wall_dir, Val(K)),
        lanes_sum(acc.B, Val(K)),
        acc.pressure_diff === nothing ? nothing : lanes_sum(acc.pressure_diff, Val(K)),
        acc.wall_M === nothing ? nothing : lanes_sum(acc.wall_M, Val(K)),
    )
end

# Accumulate pressure separately so the inverse moment matrix never rotates
# viscosity, ALE transport, cleaning or other contributions to acceleration.
@inline function _pressure_pair(acc, mode, fluid, pi, pj, volume, grad)
    if corrected_pressure_enabled(mode) && acc isa _FreeSurfaceShiftAcc && fluid
        diff = acc.pressure_diff + ((pj - pi) * volume) * grad
        return _FreeSurfaceShiftAcc(acc.grad, acc.grad_plain, acc.wall_dir, acc.B, diff, acc.wall_M), zero(pi)
    end
    return acc, pi + pj
end

@inline _sym_trace(B::SVector{3, T}) where {T} = B[1] + B[3]
@inline _sym_trace(B::SVector{6, T}) where {T} = B[1] + B[4] + B[6]

@inline function _finish_pressure(a, acc, fluid, p, inv_rho, mode, ::Val{TIC}, boundary_data = nothing, h = one(p), in_fs_zone::Bool = false) where {TIC}
    if fluid && (corrected_pressure_enabled(mode) || TIC)
        λ = _sym_min_eigenvalue(acc.B)
        if corrected_pressure_enabled(mode)
            # Recover the symmetric sum using (pj - pi) + 2pi = pj + pi.
            symmetric = acc.pressure_diff + (2 * p) * acc.grad_plain
            if !in_fs_zone
                wall_gradient = acc.wall_dir
                wall_squared = dot(wall_gradient, wall_gradient)
                if free_slip_contact_enabled(boundary_data)
                    if acc.wall_M !== nothing
                        # Smooth free-surface ramp and multi-wall normal tensor M_w = ∑ V_j W_ij (n_j ⊗ n_j):
                        # grad_p = symmetric + β * ε * (M_w + ε I)^(-1) * (corrected - symmetric).
                        # Orthogonal corners decouple into diagonal entries (no 45° cross-coupling).
                        β = clamp((λ - oftype(p, 0.80)) / oftype(p, 0.10), zero(p), one(p))
                        if β > zero(p)
                            corrected = _sym_solve_normal(acc.B, acc.pressure_diff)
                            ε = oftype(p, 0.03)
                            grad_p = symmetric + (β * ε) * _sym_solve_normal(_add_sym_diag(acc.wall_M, ε), corrected - symmetric)
                            return a - inv_rho * grad_p
                        end
                    elseif λ >= oftype(p, 0.90)
                        corrected = _sym_solve_normal(acc.B, acc.pressure_diff)
                        scale = wall_squared + oftype(p, 0.01) / h^2
                        normal_reaction = wall_gradient * (dot(wall_gradient, symmetric - corrected) / scale)
                        return a - inv_rho * (corrected + normal_reaction)
                    end
                elseif λ >= oftype(p, 0.90) && wall_squared <= oftype(p, 1e-20)
                    return a - inv_rho * _sym_solve_normal(acc.B, acc.pressure_diff)
                end
            end
            a -= inv_rho * symmetric
        end
        if TIC && p < zero(p) && λ >= oftype(p, 0.75)
            a += (2 * p * inv_rho) * acc.grad_plain
        end
    end
    return a
end

@inline function _sym_min_eigenvalue(B::SVector{3, T}) where {T}
    m = T(0.5) * (B[1] + B[3])
    d = T(0.5) * (B[1] - B[3])
    return m - sqrt(d * d + B[2] * B[2])
end

@inline function _sym_min_eigenvalue(B::SVector{6, T}) where {T}
    b11, b12, b13, b22, b23, b33 = B[1], B[2], B[3], B[4], B[5], B[6]
    p1 = b12 * b12 + b13 * b13 + b23 * b23
    if p1 <= T(1e-12)
        return min(b11, min(b22, b33))
    end
    q = (b11 + b22 + b33) / T(3)
    d11 = b11 - q; d22 = b22 - q; d33 = b33 - q
    p2 = d11 * d11 + d22 * d22 + d33 * d33 + T(2) * p1
    p = sqrt(p2 / T(6))
    inv_p = inv(p)
    k11 = d11 * inv_p; k12 = b12 * inv_p; k13 = b13 * inv_p
    k22 = d22 * inv_p; k23 = b23 * inv_p; k33 = d33 * inv_p
    detK = k11 * (k22 * k33 - k23 * k23) -
           k12 * (k12 * k33 - k23 * k13) +
           k13 * (k12 * k23 - k22 * k13)
    r = clamp(T(0.5) * detK, -one(T), one(T))
    phi = acos(r) / T(3)
    return q + T(2) * p * cos(phi + T(2 * pi / 3))
end

@inline function _sym_solve_normal(B::SVector{3, T}, rhs::SVector{2, T}) where {T}
    detB = B[1] * B[3] - B[2] * B[2]
    if abs(detB) > T(1e-6)
        inv_det = inv(detB)
        return SVector{2, T}(
            (B[3] * rhs[1] - B[2] * rhs[2]) * inv_det,
            (-B[2] * rhs[1] + B[1] * rhs[2]) * inv_det,
        )
    end
    return rhs
end

@inline function _sym_solve_normal(B::SVector{6, T}, rhs::SVector{3, T}) where {T}
    b11, b12, b13, b22, b23, b33 = B[1], B[2], B[3], B[4], B[5], B[6]
    c11 = b22 * b33 - b23 * b23
    c12 = b13 * b23 - b12 * b33
    c13 = b12 * b23 - b13 * b22
    c22 = b11 * b33 - b13 * b13
    c23 = b12 * b13 - b11 * b23
    c33 = b11 * b22 - b12 * b12
    detB = b11 * c11 + b12 * c12 + b13 * c13
    if abs(detB) > T(1e-6)
        inv_det = inv(detB)
        return SVector{3, T}(
            (c11 * rhs[1] + c12 * rhs[2] + c13 * rhs[3]) * inv_det,
            (c12 * rhs[1] + c22 * rhs[2] + c23 * rhs[3]) * inv_det,
            (c13 * rhs[1] + c23 * rhs[2] + c33 * rhs[3]) * inv_det,
        )
    end
    return rhs
end

@inline function _sym_solve_renorm(B::SVector{3, T}, rhs::SVector{2, T}) where {T}
    _sym_min_eigenvalue(B) >= T(0.1) || return zero(rhs)
    detB = B[1] * B[3] - B[2] * B[2]
    abs(detB) > T(1e-6) || return zero(rhs)
    inv_det = inv(detB)
    return SVector{2, T}(
        (B[3] * rhs[1] - B[2] * rhs[2]) * inv_det,
        (-B[2] * rhs[1] + B[1] * rhs[2]) * inv_det,
    )
end

@inline function _sym_solve_renorm(B::SVector{6, T}, rhs::SVector{3, T}) where {T}
    _sym_min_eigenvalue(B) >= T(0.1) || return zero(rhs)
    b11, b12, b13, b22, b23, b33 = B[1], B[2], B[3], B[4], B[5], B[6]
    c11 = b22 * b33 - b23 * b23
    c12 = b13 * b23 - b12 * b33
    c13 = b12 * b23 - b13 * b22
    c22 = b11 * b33 - b13 * b13
    c23 = b12 * b13 - b11 * b23
    c33 = b11 * b22 - b12 * b12
    detB = b11 * c11 + b12 * c12 + b13 * c13
    abs(detB) > T(1e-6) || return zero(rhs)
    inv_det = inv(detB)
    return SVector{3, T}(
        (c11 * rhs[1] + c12 * rhs[2] + c13 * rhs[3]) * inv_det,
        (c12 * rhs[1] + c22 * rhs[2] + c23 * rhs[3]) * inv_det,
        (c13 * rhs[1] + c23 * rhs[2] + c33 * rhs[3]) * inv_det,
    )
end

@inline function project_free_surface_gradient(∇C::SVector{D, T}, ∇C_plain::SVector{D, T}, wall_dir::SVector{D, T}, B, wall_M = nothing, ale::Bool = true) where {D, T}
    λmin = _sym_min_eigenvalue(B)
    g_out = if λmin >= T(0.90)
        ∇C
    elseif !ale || λmin <= T(0.20)
        zero(SVector{D, T})
    else
        n_raw = _sym_solve_normal(B, -∇C_plain)
        n2 = dot(n_raw, n_raw)
        wt = clamp((λmin - T(0.20)) / T(0.15), zero(T), one(T))
        wn = clamp((λmin - T(0.75)) / T(0.15), zero(T), one(T))
        if n2 > T(1e-20)
            n_hat = n_raw * (one(T) / sqrt(n2))
            wt * (∇C - (one(T) - wn) * dot(∇C, n_hat) * n_hat)
        else
            wt * wn * ∇C
        end
    end
    # Enforce the Sun et al. (2019) Eq. 22 wall no-normal-shifting condition
    # (δu · n_w = 0) on wall-adjacent fluid particles. When the multi-wall
    # normal tensor M_w = ∑ V_j W_ij (n_j ⊗ n_j) is available, suppress every
    # active wall-normal direction independently (preventing corner shifting
    # into orthogonal walls); otherwise fall back to rank-1 wall_dir projection.
    if wall_M !== nothing && !iszero(wall_M)
        ε = T(0.005)
        g_out = ε * _sym_solve_normal(_add_sym_diag(wall_M, ε), g_out)
    else
        w2 = dot(wall_dir, wall_dir)
        if w2 > T(1e-20)
            nw = wall_dir * (one(T) / sqrt(w2))
            g_out = g_out - dot(g_out, nw) * nw
        end
    end
    return g_out
end

@inline _finalize_shift_grad(∇C::SVector, ::Val, in_fs_zone::Bool = false) = ∇C
@inline function _finalize_shift_grad(acc::_FreeSurfaceShiftAcc, ::Val{FlagShift}, in_fs_zone::Bool = false) where {FlagShift}
    if is_consistent_shifting(Val(FlagShift)) && shifting_free_surface(FlagShift)
        if shifting_ricci(Val(FlagShift)) && in_fs_zone
            return zero(acc.grad)
        end
        return project_free_surface_gradient(acc.grad, acc.grad_plain, acc.wall_dir, acc.B, acc.wall_M, !shifting_ricci(Val(FlagShift)))
    end
    return acc.grad
end

@inline function lanes_max(x, ::Val{K}) where {K}
    offset = K ÷ 2
    while offset >= 1
        x = max(x, CUDA.shfl_down_sync(FULL_MASK, x, offset, K))
        offset ÷= 2
    end
    return x
end

"""
Prescribed motion of `Moving` particles (mirrors `ProgressMotion` of the CPU
code). `motion` is a NamedTuple of device arrays indexed by group marker.
"""
@inline apply_motion!(i, Position, Velocity, ParticleType, GroupMarker, ::Nothing, dt₂, TotalTime) = nothing

@inline function apply_motion!(i, Position, Velocity, ParticleType, GroupMarker, motion, dt₂, TotalTime)
    @inbounds if ParticleType[i] == Moving
        g = Int(GroupMarker[i])
        if motion.has[g]
            start    = motion.start[g]
            duration = motion.duration[g]
            ShouldMove = (start <= TotalTime) & (TotalTime <= start + duration)
            v = motion.velocity[g] * motion.direction[g] * ShouldMove
            Velocity[i] = v
            motion.move_particles[g] && (Position[i] += v * dt₂)
        end
    end
    return nothing
end

@inline function limit_density(ρ, ρ₀, MotionLimiter)
    return ((ρ < ρ₀) & !Bool(MotionLimiter)) ? ρ₀ : ρ
end

#---------------------------------------------------------------
# Prescribed motion of moving bodies (only launched when a case has them)
#---------------------------------------------------------------

# Only `Moving` particles change position; the cell relative form of every
# other particle is kept current by the final step and the cell list rebuild.
@inline function store_moved_pos_cell!(PosCells, i, Position, ParticleType, CellID, gridarg, H,
                                       cell_overflow = nothing)
    T = H === nothing ? Float32 : typeof(H)
    PosCells === nothing && cell_overflow === nothing && return zero(T)
    @inbounds if ParticleType[i] == Moving
        return store_pos_cell_overflow!(PosCells, cell_overflow, i, Position[i], CellID, gridarg, H)
    end
    return zero(T)
end

function motion_kernel!(Position, Velocity, ParticleType, GroupMarker, motion, step,
                        PosCells, CellID, gridarg, H, n::Int32,
                        vel_rho = nothing, Density = nothing, cell_overflow = nothing,
                        target_indices = nothing)
    step_active(step) || return nothing
    idx = thread_index()
    T = eltype(eltype(Velocity))
    ov = zero(T)
    if idx <= n
        i = target_indices === nothing ? idx : (@inbounds target_indices[idx])
        dt₂       = step_dt(step) / 2
        TotalTime = step_time(step)
        apply_motion!(i, Position, Velocity, ParticleType, GroupMarker, motion, dt₂, TotalTime)
        @inbounds if vel_rho !== nothing && !(Velocity isa VelRhoVelView) && ParticleType[i] == Moving
            store_vel_rho!(vel_rho, i, Velocity[i], Density[i])
        end
        ov = store_moved_pos_cell!(PosCells, i, Position, ParticleType, CellID, gridarg, H, cell_overflow)
    end
    block_update_cell_overflow!(cell_overflow, ov, Int32(1))
    return nothing
end

"""
    launch_motion!(Position, Velocity, ParticleType, GroupMarker, motion, step; pos_cells, CellID, grid, H)

Apply the first prescribed-motion half increment. With `pos_cells` the cell
relative form of the `Moving` particles is refreshed as well.
"""
function launch_motion!(Position, Velocity, ParticleType, GroupMarker, motion, step;
                        pos_cells = nothing, CellID = nothing, grid = nothing, H = nothing,
                        vel_rho = nothing, Density = nothing, cell_overflow = nothing,
                        target_indices = nothing)
    n = target_indices === nothing ? length(Position) : length(target_indices)
    n == 0 && return nothing
    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n, ELEMENTWISE_THREADS) motion_kernel!(
        Position, Velocity, ParticleType, GroupMarker, motion, step, pos_cells, CellID, grid, H, Int32(n),
        vel_rho, Density, cell_overflow, target_indices)
    return nothing
end

#---------------------------------------------------------------
# Fused prescribed motion and cell relative positions before DBC interactions
#---------------------------------------------------------------

@inline store_inverse_density!(::Nothing, i, density) = nothing
@inline function store_inverse_density!(cache, i, density)
    @inbounds cache[i] = inv(density)
    return nothing
end

@inline store_pressure!(::Nothing, i, pressure) = nothing
@inline function store_pressure!(cache, i, pressure)
    @inbounds cache[i] = pressure
    return nothing
end

@inline interaction_inverse_density(::Nothing, i, density) = inv(density)
@inline interaction_inverse_density(cache, i, density) = @inbounds cache[i]

@inline divide_by_density(value, ::Nothing, i, density) = value / density
@inline divide_by_density(value, cache, i, density) = value * interaction_inverse_density(cache, i, density)

function prepare_interactions_kernel!(Position, step, n::Int32,
                                      PosCells, CellID, grid, H, Velocity, ParticleType, GroupMarker, motion,
                                      InvDensity, Pressure, Density, SimConstants, boundary_mode,
                                      vel_rho = nothing, cell_overflow = nothing)
    step_active(step) || return nothing
    i = thread_index()
    T = eltype(Density)
    ov = zero(T)
    @inbounds if i <= n
        if InvDensity !== nothing || Pressure !== nothing
            ρ = Density[i]
            store_inverse_density!(InvDensity, i, ρ)
            if Pressure !== nothing
                store_pressure!(Pressure, i, EquationOfStateGamma7(ρ, SimConstants.c₀, SimConstants.ρ₀, inv(SimConstants.ρ₀), SimConstants.BackgroundPressure))
            end
        end
        if motion !== nothing
            apply_motion!(i, Position, Velocity, ParticleType, GroupMarker, motion, step_dt(step) / 2, step_time(step))
            if vel_rho !== nothing && !(Velocity isa VelRhoVelView) && ParticleType[i] == Moving
                store_vel_rho!(vel_rho, i, Velocity[i], Density[i])
            end
            ov = store_moved_pos_cell!(PosCells, i, Position, ParticleType, CellID, grid, H, cell_overflow)
        elseif PosCells !== nothing
            store_pos_cell!(PosCells, i, load_vec(Position, i), CellID, grid, H)
        end
    end
    motion !== nothing && block_update_cell_overflow!(cell_overflow, ov, Int32(1))
    return nothing
end

"""
    launch_prepare_interactions!(Position, step; pos_cells, CellID, grid, H,
                                 Velocity, ParticleType, GroupMarker, motion,
                                 inverse_density, pressure, Density, SimConstants, boundary_mode)

Prepare cell relative positions and optionally apply prescribed motion in one
pass before DBC interactions. With `motion`, only the cell relative positions
of the `Moving` particles are refreshed (the final step and the cell list
rebuild keep the others current); without, those of every particle. No kernel
is launched when no preparation is needed. With `inverse_density` and/or
`pressure` and `Density`, refresh the interaction caches from the evaluated
state in the same pass.
"""
function launch_prepare_interactions!(Position, step;
                                      pos_cells = nothing, CellID = nothing, grid = nothing, H = nothing,
                                      Velocity = nothing, ParticleType = nothing, GroupMarker = nothing, motion = nothing,
                                      inverse_density = nothing, pressure = nothing, Density = nothing,
                                      SimConstants = nothing, boundary_mode = NoMDBC(),
                                      vel_rho = nothing, cell_overflow = nothing)
    inverse_density === nothing || (Density !== nothing && length(inverse_density) == length(Density) == length(Position)) ||
        throw(DimensionMismatch("Reciprocal cache and evaluated density must have one entry per particle"))
    pressure === nothing || (Density !== nothing && SimConstants !== nothing && length(pressure) == length(Density) == length(Position)) ||
        throw(DimensionMismatch("Pressure cache, evaluated density and constants must match particle count"))
    pos_cells === nothing && motion === nothing && inverse_density === nothing && pressure === nothing && return nothing
    n = length(Position)
    n == 0 && return nothing
    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n, ELEMENTWISE_THREADS) prepare_interactions_kernel!(
        Position, step, Int32(n), pos_cells, CellID, grid, H, Velocity, ParticleType, GroupMarker, motion,
        inverse_density, pressure, Density, SimConstants, boundary_mode, vel_rho, cell_overflow)
    return nothing
end

#---------------------------------------------------------------
# Cell relative positions of every particle after a cell list rebuild (only
# with positions of a higher precision than the working precision)
#---------------------------------------------------------------

# Cell relative form of position `x` of particle `i`, for the cell the
# particle was binned into. A `nothing` destination (positions in the working
# precision, no cell relative form needed) compiles to nothing.
@inline store_pos_cell!(::Nothing, i, x, CellID, gridarg, H) = nothing
@inline function store_pos_cell!(PosCells, i, x, CellID, gridarg, H)
    grid = load_grid(gridarg)
    @inbounds begin
        c = CellID[i]
        PosCells[i] = c == Int32(1) ? eltype(PosCells)(zero(x), c) : pos_cell(x, c, grid, cell_size(grid, H))
    end
    return nothing
end

@inline store_pos_cell_overflow!(::Nothing, ::Nothing, i, x::SVector{D, TP}, CellID, gridarg, H::Nothing, ov_slot::Int32 = Int32(1), known_cell = nothing, known_grid = nothing) where {D, TP} = 0.0f0
@inline store_pos_cell_overflow!(::Nothing, ::Nothing, i, x::SVector{D, TP}, CellID, gridarg, H::T, ov_slot::Int32 = Int32(1), known_cell = nothing, known_grid = nothing) where {D, TP, T <: Real} = zero(T)
@inline function store_pos_cell_overflow!(PosCells, cell_overflow, i, x::SVector{D, TP},
                                          CellID, gridarg, H::T, ov_slot::Int32 = Int32(1),
                                          known_cell = nothing, known_grid = nothing) where {D, TP, T <: Real}
    if PosCells === nothing && cell_overflow === nothing
        return zero(T)
    end
    grid = known_grid === nothing ? load_grid(gridarg) : known_grid
    c = known_cell === nothing ? (@inbounds CellID[i]) : known_cell
    if c == Int32(1)
        PosCells === nothing || (@inbounds PosCells[i] = eltype(PosCells)(zero(x), c))
        return zero(T)
    end
    s = cell_size(grid, H)
    pc = pos_cell(x, c, grid, s)
    PosCells === nothing || (@inbounds PosCells[i] = pc)
    if cell_overflow === nothing
        return zero(T)
    end
    ov = cell_overflow_distance(pc.rel, s)
    if D == 3 && ov > zero(T) && length(cell_overflow) >= CELL_OVERFLOW_SLAB_LEN
        update_slab_overflow!(cell_overflow, ov, cell_local_z(grid, c), ov_slot)
    end
    return ov
end

@inline function load_neighbor_vel_rho(::Nothing, Velocity, Density, j::Int32)
    @inbounds return load_vec(Velocity, j), Density[j]
end
@inline function load_neighbor_vel_rho(vr::AbstractVector{<:AbstractVelRho{D, T}}, Velocity, Density, j::Int32) where {D, T}
    x = load_vel_rho(vr, j)
    return x.vel, x.rho
end

@inline function load_neighbor_vel_rho_p(vr::AbstractVector{VelRhoP{2, Float32}}, Velocity, Density, Pressure, j::Int32,
                                         type, c₀, ρ₀, boundary_data, ρ₀⁻¹, p_bg)
    x = load_vel_rho(vr, j)
    return x.vel, x.rho, x.p
end
@inline function load_neighbor_vel_rho_p(vr, Velocity, Density, Pressure, j::Int32,
                                         type, c₀, ρ₀, boundary_data, ρ₀⁻¹, p_bg)
    v, ρ = load_neighbor_vel_rho(vr, Velocity, Density, j)
    P = interaction_pressure(Pressure, j, ρ, type, c₀, ρ₀, boundary_data, ρ₀⁻¹, p_bg)
    return v, ρ, P
end

@inline store_vel_rho_state!(::Nothing, i, v, ρ, c₀, ρ₀, ρ₀⁻¹, p_bg) = nothing
@inline store_vel_rho_state!(vr::AbstractVector{VelRho{D, T}}, i, v, ρ, c₀, ρ₀, ρ₀⁻¹, p_bg) where {D, T} =
    store_vel_rho!(vr, i, v, ρ)
@inline function store_vel_rho_state!(vr::AbstractVector{VelRhoP{2, Float32}}, i, v, ρ, c₀, ρ₀, ρ₀⁻¹, p_bg)
    p = EquationOfStateGamma7(ρ, c₀, ρ₀, ρ₀⁻¹, p_bg)
    store_vel_rho_p!(vr, i, v, ρ, p)
    return nothing
end

function refresh_vel_rho_p_kernel!(vr::CuDeviceVector{VelRhoP{2, Float32}, 1}, c₀::Float32, ρ₀::Float32, ρ₀⁻¹::Float32, p_bg::Float32, n::Int32)
    i = thread_index()
    i > n && return nothing
    x = load_vel_rho(vr, i)
    p = EquationOfStateGamma7(x.rho, c₀, ρ₀, ρ₀⁻¹, p_bg)
    store_vel_rho_p!(vr, i, x.vel, x.rho, p)
    return nothing
end

launch_refresh_vel_rho_p!(vr, SimConstants) = nothing
function launch_refresh_vel_rho_p!(vr::CuVector{VelRhoP{2, Float32}}, SimConstants)
    n = length(vr)
    n == 0 && return nothing
    ρ₀ = Float32(SimConstants.ρ₀)
    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n, ELEMENTWISE_THREADS) refresh_vel_rho_p_kernel!(
        vr, Float32(SimConstants.c₀), ρ₀, inv(ρ₀), Float32(SimConstants.BackgroundPressure), Int32(n))
    return nothing
end

@inline pair_rel(p::PosCell, c::Int32, grid, s) = p.rel
@inline function pair_rel(x::SVector{D, T}, c::Int32, grid::AbstractCellGrid{D}, s) where {D, T}
    return SVector{D, T}(x - cell_anchor(global_coords(grid, c), s, T))
end

@inline pair_rel_and_lz(p::PosCell{2, T}, c::Int32, grid, s) where {T} = (p.rel, Int32(0))
@inline pair_rel_and_lz(p::PosCell{3, T}, c::Int32, grid, s) where {T} = (p.rel, cell_local_z(grid, c))
@inline pair_rel_and_lz(x::SVector{2, T}, c::Int32, grid::AbstractCellGrid{2}, s) where {T} = (pair_rel(x, c, grid, s), Int32(0))
@inline function pair_rel_and_lz(x::SVector{3, T}, c::Int32, grid::Union{CellGrid{3}, YMajorCellGrid, SplitXCellGrid{3}}, s) where {T}
    l = GPUCellGrid.local_coords(grid, c)
    cg = (grid.origin[1] + l[1], grid.origin[2] + l[2], grid.origin[3] + l[3])
    return SVector{3, T}(x - cell_anchor(cg, s, T)), l[3]
end
@inline function pair_rel_and_lz(x::SVector{3, T}, c::Int32, grid::LoadedBrickGrid{3}, s) where {T}
    cg = global_coords(grid, c)
    return SVector{3, T}(x - cell_anchor(cg, s, T)), cg[3] - grid.meta.origin[3]
end
@inline pair_rel_and_lz(p, c::Int32, grid, s) = (pair_rel(p, c, grid, s), Int32(0))

# Reuse the linear cell index already loaded inside `PosCell` (and `PeriodicCellPoint`)
# instead of issuing a second global load from `CellID`.
@inline pair_cell(p::PosCell, CellID, i) = p.cell
@inline pair_cell(p::PeriodicCellPoint, CellID, i) = p.cell.cell
@inline pair_cell(p, CellID, i) = @inbounds CellID[i]

function pos_cells_kernel!(PosCells, Position, CellID, gridarg, H, step, n::Int32)
    step_active(step) || return nothing
    n = step_particle_count(step, n)
    i = thread_index()
    i > n && return nothing
    @inbounds store_pos_cell!(PosCells, i, Position[i], CellID, gridarg, H)
    return nothing
end

"""
    launch_pos_cells!(PosCells, Position, CellID, grid, step, SimKernel)

Write the cell relative form (`PosCell`) of every position for the cell list
whose sorted cell ids are `CellID`. Needed when the positions are stored in a
higher precision than the working precision and the particles were reordered
or binned anew (`rebuild_cell_list!` with `support`). Within the time step the
final step kernel writes the form of the start-of-step positions of the next
step and the half step kernel that of the half step positions.
"""
function launch_pos_cells!(PosCells, Position, CellID, grid, step, SimKernel)
    n = length(Position)
    n == 0 && return nothing
    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n, ELEMENTWISE_THREADS) pos_cells_kernel!(
        PosCells, Position, CellID, grid, SimKernel.H, step, Int32(n))
    return nothing
end

#---------------------------------------------------------------
# Particle interactions (gather)
#---------------------------------------------------------------

struct FluidFloatingMass{P, F}
    pmass::P
    floating::F
    n_fluid::Int32
end
Adapt.@adapt_structure FluidFloatingMass

struct FluidOnlyMass{P}
    pmass::P
    n_fluid::Int32
end
Adapt.@adapt_structure FluidOnlyMass

@inline interaction_pressure(::Nothing, i, ρ, type, c₀, ρ₀, boundary_data, ρ₀⁻¹ = inv(ρ₀), p_bg = zero(ρ)) =
    EquationOfStateGamma7(ρ, c₀, ρ₀, ρ₀⁻¹, p_bg)
@inline interaction_pressure(cache, i, ρ, type, c₀, ρ₀, boundary_data, ρ₀⁻¹ = inv(ρ₀), p_bg = zero(ρ)) = @inbounds cache[i]
@inline interaction_particle_mass(::Nothing, i, default) = default
@inline interaction_particle_mass(masses::AbstractVector, i, default) = @inbounds masses[i]
@inline interaction_particle_mass(masses::FluidOnlyMass, i, default) =
    i <= masses.n_fluid ? (@inbounds masses.pmass[i]) : default
@inline interaction_particle_mass(masses::FluidFloatingMass, i, default) =
    i <= masses.n_fluid ? (@inbounds masses.pmass[i]) : (@inbounds masses.floating.values[masses.floating.groups[i]])
@inline interaction_particle_mass(masses, i, default) = @inbounds masses.values[masses.groups[i]]

@inline function _ale_mass_limit_factors(m::T, m0::T) where {T}
    r = m / m0
    t_lo = clamp((r - T(0.5)) * (one(T) / T(0.15)), zero(T), one(T))
    t_hi = clamp((T(1.5) - r) * (one(T) / T(0.15)), zero(T), one(T))
    am = t_lo * t_lo * (T(3) - T(2) * t_lo)
    ap = t_hi * t_hi * (T(3) - T(2) * t_hi)
    return ap, am
end

@inline function _ale_limit_mass_flux(q_raw::T, mi::T, mj::T, m0::T) where {T}
    ap_i, am_i = _ale_mass_limit_factors(mi, m0)
    ap_j, am_j = _ale_mass_limit_factors(mj, m0)
    phi = q_raw >= zero(T) ? min(ap_i, am_j) : min(ap_j, am_i)
    return phi * q_raw
end

# Corrector density of a variable-mass ALE particle. Mass and volume advance
# separately and ρ = m/V, so exchanging mass cannot create volume. Integrating the
# total density rate instead loses ½(Δt ṁ/m)² of volume on every step. The
# increment form rounds only once at the magnitude of ρ.
@inline function ale_final_density(ρ_old::T, epsi::T, m_old::T, m_half::T, m_new::T) where {T}
    θ = epsi + (m_new - m_old) / m_half
    growth = (m_new - m_old) / m_old
    dilution = -T(2) * θ / (T(2) + θ)
    return muladd(ρ_old, growth + dilution + growth * dilution, ρ_old)
end

@inline load_pair_point(Pairs, i) = @inbounds Pairs[i]
@inline load_pair_point(Pairs::AbstractVector{<:PosCell}, i) = load_pos_cell(Pairs, i)

function interaction_kernel!(dρdtI, Acceleration, Kernel, KernelGradient, ∇Cᵢ, ∇◌rᵢ,
                             Pairs, Position, Density,
                             Velocity::AbstractVector{SVector{D, T}}, ParticleType, SimParticles,
                             CellStart, CellID, gridarg, step,
                             SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                             ::Val{FlagKernel}, ::Val{FlagShift}, ::Val{BoundaryForces}, ::Val{K},
                             boundary_data, InvDensity, Pressure, n::Int32, ::Val{Radial} = Val(false), ::Val{ScalarSPS} = Val(false),
                             ::Val{FrozenParticles} = Val(true), include_gravity = false, periodicity = nothing,
                             periodic_bounds = nothing, viscous_dt = nothing, ::Val{FastMath}=Val(false), target_indices=nothing, pair_order=nothing,
                             ::Val{NativeRigid}=Val(false), interaction_mass=nothing,
                             ::Val{PreloadTypes}=Val(false), ρ₀⁻¹ = inv(SimConstants.ρ₀), predictor_output = nothing,
                             ::Val{FuseReferenceForces} = Val(false), cleaning = nothing, pair_signal = nothing, density_budget = nothing,
                             ::Val{ShortRowBitWalk} = Val(false), ::Val{SkipDBCWallPairs} = Val(false),
                             vel_rho = nothing, cell_overflow = nothing, ::Val{SphClip} = Val(false),
                             boundary_visc_factor::T = SimViscosity isa ArtificialViscosityLike ? T(SimViscosity.boundary_factor) : one(T),
                             corrector_output = nothing,
                             ::Val{TIC} = Val(false),
                             ShiftVelocity = nothing,
                             DensityGradient = nothing,
                             ::Val{InplaceTargets} = Val(false),
                             FreeSurfaceMasks = nothing) where {D, T, FlagKernel, FlagShift, BoundaryForces, K, Radial, ScalarSPS, FrozenParticles, FastMath, NativeRigid, PreloadTypes, FuseReferenceForces, ShortRowBitWalk, SkipDBCWallPairs, SphClip, TIC, InplaceTargets}
    step_active(step) || return nothing
    grid = load_grid(gridarg)
    t    = thread_index()
    # The corrector runs after this entire predictor kernel on the same stream.
    if predictor_output !== nothing && t == Int32(1)
        signal = get(predictor_output, :reset_signal, nothing)
        signal === nothing || (@inbounds signal[1] = zero(eltype(signal)))
    end
    i    = (t - Int32(1)) ÷ Int32(K) + Int32(1)
    lane = (t - Int32(1)) % Int32(K)
    n = step_particle_count(step, n)
    valid = i <= n
    source_i = valid && target_indices !== nothing ? (@inbounds target_indices[i]) : i

    (; m₀, dx, c₀, ρ₀, BackgroundPressure) = SimConstants
    (; h⁻¹, H²) = SimKernel
    s = cell_size(grid, SimKernel.H)

    dρdt  = zero(T)
    continuity_budget = zero(T)
    diffusion_budget = zero(T)
    absolute_budget = zero(T)
    divergence_sum = zero(T)
    inner_diffusion = zero(T)
    diffusion_blocked = false
    pair_rate = zero(T)
    acc   = zero(SVector{D, T})
    Wsum  = zero(T)
    ∇Wsum = zero(SVector{D, T})
    ∇C    = _init_shift_acc(Val(D), T, Val(FlagShift), Val(TIC))
    ∇r    = zero(T)
    tic_type = Frozen
    tic_P = zero(T)
    tic_inv_rho = zero(T)
    use_salih_as = salih_anti_stick_enabled(boundary_data) && !TIC
    as_type = Frozen
    a_tot_p_as = zero(SVector{D, T})
    a_wl_p_as = zero(SVector{D, T})
    g_fl_as = zero(SVector{D, T})
    g_wl_as = zero(SVector{D, T})
    fs_in = FreeSurfaceMasks === nothing ? nothing : FreeSurfaceMasks[1]
    fs_out = FreeSurfaceMasks === nothing ? nothing : FreeSurfaceMasks[2]
    near_fs = false

    slotᵢ = valid ? boundary_slot(boundary_data, ParticleType, source_i) : Int32(0)
    @inbounds if valid && (!FrozenParticles || ParticleType[source_i] != Frozen) && boundary_enabled(boundary_data, slotᵢ)
        pᵢ  = load_pair_point(Pairs, source_i)
        typeᵢ = ParticleType[source_i]
        psi_i = cleaning_psi(cleaning,source_i,typeᵢ,T)
        MLᵢ = MotionLimiterValue(T, typeᵢ)
        forces = BoundaryForces | (MLᵢ != zero(T)) | (typeᵢ == Floating)
        if vel_rho isa AbstractVector{VelRhoP{2, Float32}} && boundary_data === nothing && viscous_dt === nothing
            vrᵢ = load_vel_rho(vel_rho, source_i)
            vᵢ = vrᵢ.vel
            viscous_vᵢ = vᵢ
            ρᵢ = vrᵢ.rho
            Pᵢ = forces ? vrᵢ.p : zero(T)
        elseif vel_rho !== nothing && boundary_data === nothing
            vᵢ, ρᵢ = load_neighbor_vel_rho(vel_rho, Velocity, Density, source_i)
            viscous_vᵢ = vᵢ
            Pᵢ = forces ? (viscous_dt === nothing ? interaction_pressure(Pressure,source_i,ρᵢ,typeᵢ,c₀,ρ₀,boundary_data,ρ₀⁻¹,BackgroundPressure) :
                dual_pressure(ρᵢ,SimConstants,Val(FastMath),ρ₀⁻¹)) : zero(T)
        else
            vᵢ  = boundary_velocity(boundary_data, Velocity, ParticleType, source_i, slotᵢ)
            viscous_vᵢ = boundary_viscous_velocity(boundary_data, Velocity, ParticleType, source_i, slotᵢ)
            ρᵢ  = Density[source_i]
            Pᵢ = forces ? (viscous_dt === nothing ? interaction_pressure(Pressure,source_i,ρᵢ,typeᵢ,c₀,ρ₀,boundary_data,ρ₀⁻¹,BackgroundPressure) :
                dual_pressure(ρᵢ,SimConstants,Val(FastMath),ρ₀⁻¹)) : zero(T)
        end
        # Sun et al. (2018) Eq. 14 TIC is applied after the neighbor loop only on
        # interior fluid targets (λ_min(Bᵢ) >= 0.75) so free surfaces never blow apart.
        δvᵢ = (ShiftVelocity !== nothing && typeᵢ == Fluid) ? ShiftVelocity[source_i] : zero(SVector{D, T})
        grad_ρᵢ = (DensityGradient !== nothing && typeᵢ == Fluid) ? DensityGradient[source_i] : zero(SVector{D, T})
        inv_W_dx = (is_consistent_shifting(Val(FlagShift)) && shifting_repulsion(FlagShift) > 0.0 && typeᵢ == Fluid) ?
            inv(Wᵢⱼ(SimKernel, dx * h⁻¹)) : zero(T)
        ρᵢ⁻¹ = interaction_inverse_density(InvDensity, source_i, ρᵢ)
        if use_salih_as
            as_type = typeᵢ
        end
        if TIC || corrected_pressure_enabled(Val(FlagShift))
            tic_type = typeᵢ
            tic_P = Pᵢ
            tic_inv_rho = ρᵢ⁻¹
        end
        wallᵢ = is_wall(typeᵢ)
        offsets = contact_offsets(boundary_data)

        c      = pair_cell(pᵢ, CellID, source_i)
        own_lo = CellStart[c] + Int32(1)
        own_hi = CellStart[c + Int32(1)]
        owner_i = pair_order === nothing ? source_i : pair_order.owners[source_i]
        anchor_i = pair_order === nothing ? c : pair_order.cells[source_i]
        use_clip = SphClip && periodicity === nothing && cell_overflow !== nothing
        relᵢ = use_clip ? pair_rel(pᵢ, c, grid, s) : zero(SVector{D, T})
        δ_ov = use_clip ? (is_accepted_gather_overflow(predictor_output) ?
            load_cell_overflow_accepted(cell_overflow, T) :
            load_cell_overflow(cell_overflow, T)) : zero(T)
        nb = row_neighborhood(grid, c)

        for row in neighbor_rows(periodicity, grid, c, s, pair_position(pᵢ), periodic_bounds, source_i)
            b0, b1, row_local_off = row_active_bricks(grid, nb, row)
            (b0 | b1) == Int32(0) && continue
            dx_lo = -x_reach(grid)
            dx_hi = x_reach(grid)
            if use_clip
                dx_lo, dx_hi = spherical_row_xbounds(grid, row, relᵢ, s, SimKernel.H, H², SimKernel.H⁻¹, δ_ov)
                dx_lo > dx_hi && continue
            end
            jlo0, jhi0, rc0 = use_clip ?
                row_piece_range(grid, CellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(true)) :
                row_piece_range(grid, CellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false))
            jlo1, jhi1, rc1 = max_row_piece(grid) > Int32(0) ?
                (use_clip ?
                    row_piece_range(grid, CellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(true)) :
                    row_piece_range(grid, CellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false))) :
                (Int32(1), Int32(0), Int32(0))
            # Cell one contains only inactive particles. Skip its whole range
            # when a corner stencil reaches a large dormant inlet reserve.
            if FrozenParticles
                fz_start = CellStart[Int32(2)] + Int32(1)
                jlo0 = max(jlo0, fz_start)
                jlo1 = max(jlo1, fz_start)
            end
            has0 = jlo0 <= jhi0
            has1 = jlo1 <= jhi1
            (has0 | has1) || continue
            jlo = has0 ? jlo0 : jlo1
            jhi = has0 ? jhi0 : jhi1
            rowcell = has0 ? rc0 : rc1
            rem_lo = (has0 & has1) ? jlo1 : Int32(1)
            rem_hi = (has0 & has1) ? jhi1 : Int32(0)
            walk_bits = ShortRowBitWalk && (max_row_piece(grid) == Int32(0)) && K <= 32 && 32 % K == 0 && jhi - jlo < 32
            pending = UInt32(0)
            j = jlo + lane
            if walk_bits
                # Set every Kth bit for this lane. A zero mask yields offset 32,
                # beyond the end of a short row. Wider rows use the index stride.
                pending = (typemax(UInt32) ÷ ((UInt32(1) << K) - UInt32(1))) << lane
                j = jlo + Int32(trailing_zeros(pending))
            elseif j > jhi && rem_lo <= rem_hi
                j = rem_lo + lane
                jhi = rem_hi
                rowcell = rc1
                rem_hi = Int32(0)
            end
            while j <= jhi
                if j != source_i && (!FrozenParticles || ParticleType[j] != Frozen) &&
                        !(SkipDBCWallPairs && wallᵢ && is_wall(ParticleType[j]))
                    xᵢⱼ  = pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                    xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                    slotⱼ = xᵢⱼ² <= H² ? boundary_slot(boundary_data, ParticleType, j) : Int32(0)
                    if SimDensityDiffusion isa AbstractFourtakasDiffusion
                        diffusion_blocked |= !SimDensityDiffusion.full && xᵢⱼ² <= H² && is_wall(ParticleType[j])
                    end
                    skip_wall_pair = viscous_dt !== nothing && wallᵢ && is_wall(ParticleType[j])
                    skip_salih_wall = !(FlagKernel || FlagShift === true) && salih_anti_stick_enabled(boundary_data)
                    skip_solid_pair = (NativeRigid || skip_salih_wall || (boundary_data !== nothing &&
                        (typeᵢ == Floating || ParticleType[j] == Floating))) && typeᵢ != Fluid && ParticleType[j] != Fluid
                    if xᵢⱼ² <= H² && boundary_enabled(boundary_data, slotⱼ) && !skip_wall_pair && !skip_solid_pair
                        if fs_in !== nothing && typeᵢ == Fluid && ParticleType[j] == Fluid
                            near_fs |= (@inbounds fs_in[j]) != 0x00
                        end
                        dᵢⱼ   = sqrt(xᵢⱼ²)
                        q     = dᵢⱼ * h⁻¹ # in [0, 2]: the guard above enforces xᵢⱼ² <= H² = (2h)²
                        radial_grad = viscous_dt === nothing &&
                            (Radial || (FuseReferenceForces && !(SimViscosity isa ZeroViscosity))) &&
                            SPHKernels.has_radial_gradient(SimKernel)
                        laminar_radial = radial_grad && SimViscosity isa LaminarLike
                        defer_grad = radial_grad && !FlagKernel && FlagShift === false && !TIC && cleaning === nothing &&
                            SimViscosity isa Union{ZeroViscosity, ArtificialViscosityLike, LaminarLike} &&
                            SimDensityDiffusion isa Union{ZeroDensityDiffusion, ZeroGravityLinearDensityDiffusion, LinearDensityDiffusion, AbstractFourtakasDiffusion, AbstractComplexDiffusion, AntuonoDensityDiffusion}
                        if radial_grad || viscous_dt !== nothing
                            if FlagKernel
                                kernel_value, radial_factor = SPHKernels.kernel_value_and_radial_factor(SimKernel, q, dᵢⱼ)
                            else
                                radial_factor = SPHKernels.radial_gradient_factor(SimKernel, q, dᵢⱼ)
                            end
                            ∇ᵢWᵢⱼ = defer_grad ? zero(xᵢⱼ) : radial_factor * xᵢⱼ
                        elseif FlagKernel
                            kernel_value, ∇ᵢWᵢⱼ = SPHKernels.kernel_value_and_gradient(SimKernel, q, xᵢⱼ, dᵢⱼ)
                        else
                            ∇ᵢWᵢⱼ = ∇Wᵢⱼ(SimKernel, q, xᵢⱼ, dᵢⱼ)
                        end

                        Pⱼ_packed = zero(T)
                        if vel_rho isa AbstractVector{VelRhoP{2, Float32}} && boundary_data === nothing && viscous_dt === nothing
                            vrⱼ = load_vel_rho(vel_rho, j)
                            vⱼ, ρⱼ, Pⱼ_packed = vrⱼ.vel, vrⱼ.rho, vrⱼ.p
                        elseif vel_rho !== nothing && boundary_data === nothing
                            vⱼ, ρⱼ = load_neighbor_vel_rho(vel_rho, Velocity, Density, j)
                        else
                            ρⱼ = Density[j]
                            vⱼ = boundary_velocity(boundary_data, Velocity, ParticleType, j, slotⱼ)
                        end
                        mass_j = interaction_particle_mass(interaction_mass,j,m₀)
                        ρⱼ⁻¹ = interaction_inverse_density(InvDensity, j, ρⱼ)
                        volume_j = mass_j * ρⱼ⁻¹
                        vᵢⱼ  = vᵢ - vⱼ
                        need_v_dot_x = (viscous_dt !== nothing) || (pair_signal !== nothing) || (corrector_output !== nothing) ||
                            radial_grad || ((boundary_data === nothing || salih_anti_stick_enabled(boundary_data)) && SimViscosity isa ArtificialViscosityLike)
                        v_dot_x = need_v_dot_x ? dot(vᵢⱼ, xᵢⱼ) : zero(T)
                        need_inv_d2 = (viscous_dt !== nothing) || (pair_signal !== nothing) || (corrector_output !== nothing) ||
                            !(SimDensityDiffusion isa ZeroDensityDiffusion) || !(SimViscosity isa ZeroViscosity)
                        inverse_distance = need_inv_d2 ? one(T) / (xᵢⱼ² + SimKernel.η²) : zero(T)
                        if viscous_dt !== nothing || pair_signal !== nothing || corrector_output !== nothing
                            pair_rate = max(pair_rate, v_dot_x * inverse_distance)
                        end
                        density_symmetric_term = radial_grad ? radial_factor * v_dot_x : dot(vᵢⱼ, ∇ᵢWᵢⱼ)
                        if cleaning !== nothing && typeᵢ == Fluid
                            # Keep this divergence separate from density diffusion.
                            divergence_sum += volume_j * density_symmetric_term
                            acc += cleaning_acceleration(cleaning, psi_i, j, ParticleType[j], volume_j, ∇ᵢWᵢⱼ)
                        end
                        # DBC walls take density from the fluid, not other walls.
                        wall_pair = wallᵢ && is_wall(ParticleType[j])
                        if !wall_pair
                            contribution = ρᵢ * volume_j * density_symmetric_term
                            dρdt += viscous_dt === nothing ? contribution :
                                mass_j * density_symmetric_term * (ρᵢ / ρⱼ)
                            if density_budget !== nothing
                                continuity_budget += contribution
                                absolute_budget += abs(contribution)
                            end
                        end
                        if ShiftVelocity !== nothing && shifting_ale(Val(FlagShift)) && typeᵢ == Fluid
                            δvⱼ = ParticleType[j] == Fluid ? ShiftVelocity[j] : zero(SVector{D, T})
                            if shifting_ricci(Val(FlagShift))
                                # Exact difference-form ALE advection δvᵢ · ∇(ρ, v, ψ) avoids the
                                # spurious -2 ρᵢ α h² ‖∇Cᵢ‖² sink from symmetric (ρᵢδvᵢ + ρⱼδvⱼ) sums.
                                dρdt += dot(δvᵢ, ∇ᵢWᵢⱼ) * (ρⱼ - ρᵢ) * volume_j
                                if forces
                                    acc -= (mass_j * ρᵢ⁻¹) * dot(δvⱼ, ∇ᵢWᵢⱼ) * vᵢⱼ
                                end
                                if cleaning !== nothing
                                    psi_j = ParticleType[j] == Fluid ? cleaning_psi(cleaning, j, Fluid, T) : (cleaning.model.symmetric_gradient ? psi_i : zero(T))
                                    divergence_sum += dot(δvᵢ, ∇ᵢWᵢⱼ) * (psi_j - psi_i) * volume_j * inv(c₀ * c₀)
                                end
                            else
                                # Sun et al. (2019) Eq. 14–15 consistent ALE shifting transport fluxes.
                                dρdt += (ρᵢ * dot(δvᵢ - δvⱼ, ∇ᵢWᵢⱼ) + dot(ρⱼ * δvⱼ + ρᵢ * δvᵢ, ∇ᵢWᵢⱼ)) * volume_j
                                if forces
                                    acc -= (mass_j * ρᵢ⁻¹) * dot(δvⱼ, ∇ᵢWᵢⱼ) * vᵢⱼ
                                end
                                if cleaning !== nothing
                                    psi_j = ParticleType[j] == Fluid ? cleaning_psi(cleaning, j, Fluid, T) : (cleaning.model.symmetric_gradient ? psi_i : zero(T))
                                    divergence_sum += ((psi_i * dot(δvᵢ - δvⱼ, ∇ᵢWᵢⱼ) + dot(psi_j * δvⱼ + psi_i * δvᵢ, ∇ᵢWᵢⱼ)) * volume_j) * inv(c₀ * c₀)
                                end
                            end
                        end

                        # Reference diffusion and ordered/SPS viscosity use the CPU
                        # pair orientation. The sign flip and swaps are selects.
                        # The densities handed to the models are those of the arrays
                        # being evaluated (the predictor state in the corrector loop).
                        same_cell = pair_order === nothing ? (j >= own_lo) & (j <= own_hi) : anchor_i == pair_order.cells[j]
                        owner_j = pair_order === nothing ? j : pair_order.owners[j]
                        # Non-self direct pairs make the strict index comparisons complements.
                        i_first   = pair_order === nothing ? xor(source_i > j, same_cell) :
                            (same_cell ? owner_i < owner_j : owner_i > owner_j)
                        sgn  = i_first ? one(T) : -one(T)
                        ia   = i_first ? source_i : j
                        ja   = i_first ? j : source_i
                        ρa   = i_first ? ρᵢ : ρⱼ
                        ρb   = i_first ? ρⱼ : ρᵢ
                        ρa⁻¹ = i_first ? ρᵢ⁻¹ : ρⱼ⁻¹
                        ρb⁻¹ = i_first ? ρⱼ⁻¹ : ρᵢ⁻¹
                        dd_mass_scale = interaction_mass === nothing ? one(T) : (mass_j / m₀)
                        if SimDensityDiffusion isa AbstractFourtakasDiffusion
                            if typeᵢ == Fluid && ParticleType[j] == Fluid
                                if radial_grad
                                    inner_diffusion += dd_mass_scale * SPHDensityDiffusionModels.fourtakas_diffusion(
                                        SimDensityDiffusion, SimKernel, SimConstants, xᵢⱼ[end], radial_factor, xᵢⱼ², ρᵢ, ρⱼ, ρⱼ⁻¹, Val(FastMath), inverse_distance)
                                else
                                    inner_diffusion += dd_mass_scale * SPHDensityDiffusionModels.fourtakas_diffusion(
                                        SimDensityDiffusion, SimKernel, SimConstants, xᵢⱼ, ∇ᵢWᵢⱼ, xᵢⱼ², ρᵢ, ρⱼ, ρⱼ⁻¹, Val(FastMath), inverse_distance)
                                end
                            end
                        elseif Radial
                            D1, _ = SPHDensityDiffusionModels.radial_density_diffusion(SimDensityDiffusion,
                                SimKernel, SimConstants, xᵢⱼ, xᵢⱼ², ρᵢ, ρⱼ, ρᵢ⁻¹, ρⱼ⁻¹,
                                source_i, j, ParticleType, radial_factor, inverse_distance)
                            dρdt += dd_mass_scale * D1
                        elseif SimDensityDiffusion isa Union{ZeroDensityDiffusion, ZeroGravityLinearDensityDiffusion, LinearDensityDiffusion}
                            if radial_grad && !(SimDensityDiffusion isa ZeroDensityDiffusion) && density_budget === nothing
                                both_fluid = SimDensityDiffusion isa LinearDensityDiffusion ?
                                    ((typeᵢ == Fluid) & (ParticleType[j] == Fluid)) : true
                                dρdt += dd_mass_scale * SPHDensityDiffusionModels.reference_radial_density_diffusion(
                                    SimDensityDiffusion, SimKernel, SimConstants, xᵢⱼ, xᵢⱼ², ρᵢ, ρⱼ, ρb⁻¹,
                                    radial_factor, inverse_distance, both_fluid)
                            elseif !(SimDensityDiffusion isa ZeroDensityDiffusion)
                                diffusion_types = PreloadTypes && SimDensityDiffusion isa LinearDensityDiffusion ?
                                    (typeᵢ == Fluid) & (ParticleType[j] == Fluid) : ParticleType
                                D1, _ = compute_density_diffusion(SimDensityDiffusion, SimKernel, SimConstants,
                                                                  SimParticles, xᵢⱼ, ∇ᵢWᵢⱼ, xᵢⱼ²,
                                                                  ρᵢ, ρⱼ, ρᵢ⁻¹, ρb⁻¹, ia, ja, diffusion_types, inverse_distance)
                                D1 *= dd_mass_scale
                                dρdt += D1
                                if density_budget !== nothing
                                    diffusion_budget += D1
                                    absolute_budget += abs(D1)
                                end
                            end
                        elseif SimDensityDiffusion isa AbstractComplexDiffusion
                            if radial_grad
                                both_fluid = (typeᵢ == Fluid) & (ParticleType[j] == Fluid)
                                D1, D2 = SPHDensityDiffusionModels.reference_radial_complex_diffusion(
                                    SimDensityDiffusion, SimKernel, SimConstants, sgn * xᵢⱼ[end], xᵢⱼ²,
                                    ρa, ρb, ρb⁻¹, radial_factor, inverse_distance, both_fluid)
                                dρdt += dd_mass_scale * (i_first ? D1 : D2)
                            else
                                D1, D2 = compute_density_diffusion(SimDensityDiffusion, SimKernel, SimConstants,
                                                                   SimParticles, xᵢⱼ, ∇ᵢWᵢⱼ, xᵢⱼ²,
                                                                   ρa, ρb, ρa⁻¹, ρb⁻¹, ia, ja, ParticleType, sgn * xᵢⱼ[end], inverse_distance)
                                dρdt += dd_mass_scale * (i_first ? D1 : D2)
                            end
                        elseif SimDensityDiffusion isa AntuonoDensityDiffusion
                            if typeᵢ == Fluid && ParticleType[j] == Fluid
                                grad_ρⱼ = DensityGradient !== nothing ? DensityGradient[j] : zero(SVector{D, T})
                                if radial_grad
                                    dρdt += dd_mass_scale * SPHDensityDiffusionModels.antuono_radial_density_diffusion(
                                        SimDensityDiffusion, SimKernel, SimConstants, xᵢⱼ, xᵢⱼ²,
                                        ρᵢ, ρⱼ, ρⱼ⁻¹, grad_ρᵢ, grad_ρⱼ, radial_factor, inverse_distance)
                                else
                                    dρdt += dd_mass_scale * SPHDensityDiffusionModels.antuono_density_diffusion(
                                        SimDensityDiffusion, SimKernel, SimConstants, xᵢⱼ, ∇ᵢWᵢⱼ, xᵢⱼ²,
                                        ρᵢ, ρⱼ, ρⱼ⁻¹, grad_ρᵢ, grad_ρⱼ, inverse_distance)
                                end
                            end
                        else
                            D1, D2 = compute_density_diffusion(SimDensityDiffusion, SimKernel, SimConstants,
                                                               SimParticles, sgn * xᵢⱼ, sgn * ∇ᵢWᵢⱼ, xᵢⱼ²,
                                                               ρa, ρb, ρa⁻¹, ρb⁻¹, ia, ja, ParticleType, inverse_distance)
                            dρdt += dd_mass_scale * (i_first ? D1 : D2)
                        end

                        if forces
                            if offsets !== nothing
                                if typeᵢ == Fluid && slotⱼ != 0
                                    contact = normal_contact_rate(boundary_data, offsets[slotⱼ], xᵢⱼ, vᵢⱼ, dx, c₀)
                                    weight = FlagKernel ? kernel_value : SPHKernels.Wᵢⱼ(SimKernel, q)
                                    acc += (mass_j / ρ₀ * weight) * contact
                                elseif typeᵢ == Floating && slotᵢ != 0 && ParticleType[j] == Fluid
                                    contact = normal_contact_rate(boundary_data, offsets[slotᵢ], -xᵢⱼ, -vᵢⱼ, dx, c₀)
                                    weight = FlagKernel ? kernel_value : SPHKernels.Wᵢⱼ(SimKernel, q)
                                    acc -= (mass_j / ρ₀ * weight) * contact
                                end
                            end
                            use_mirrored_visc = boundary_data !== nothing &&
                                !(SimViscosity isa ArtificialViscosityLike && salih_anti_stick_enabled(boundary_data))
                            viscous_velocity = !use_mirrored_visc ? vᵢⱼ :
                                viscous_vᵢ - boundary_viscous_velocity(boundary_data, Velocity, ParticleType, j, slotⱼ)
                            if boundary_data !== nothing && (SimViscosity isa Union{LaminarLike, LaminarSPSLike})
                                viscous_velocity = project_wall_viscous_velocity(boundary_data, viscous_velocity,
                                    is_pressure_boundary(typeᵢ), slotᵢ, is_pressure_boundary(ParticleType[j]), slotⱼ, source_i, j)
                            end
                            if viscous_dt !== nothing && SimViscosity isa ArtificialViscosityLike
                                dot_velocity = !use_mirrored_visc ? v_dot_x : dot(viscous_velocity, xᵢⱼ)
                                mu = SimKernel.h * dot_velocity * inverse_distance
                                coefficient = dot_velocity < zero(T) ?
                                    (-T(SimViscosity.α) * c₀ * mu / ((ρᵢ + ρⱼ) / 2)) * m₀ : zero(T)
                                visc = -coefficient * ∇ᵢWᵢⱼ
                            elseif (Radial || FuseReferenceForces) && SimViscosity isa ArtificialViscosityLike
                                visc_v_dot_x = !use_mirrored_visc ? v_dot_x : dot(viscous_velocity, xᵢⱼ)
                                visc = SPHViscosityModels.radial_viscosity(SimViscosity, SimKernel, SimConstants,
                                    visc_v_dot_x, ρᵢ, ρⱼ, inverse_distance)
                            elseif laminar_radial
                                visc = SPHViscosityModels.radial_viscosity(SimViscosity, SimKernel, SimConstants,
                                    xᵢⱼ², viscous_velocity, radial_factor, ρᵢ, ρⱼ, inverse_distance)
                            elseif ScalarSPS
                                v1 = SPHViscosityModels.scalar_sps_viscosity(SimViscosity, SimKernel, SimConstants,
                                    sgn * xᵢⱼ, sgn * viscous_velocity, sgn * ∇ᵢWᵢⱼ, xᵢⱼ²,
                                    ρa, ρb, ρa⁻¹, ρb⁻¹, inverse_distance)
                                visc = sgn * v1
                            elseif Radial && !(SimViscosity isa LaminarSPSLike)
                                visc = SPHViscosityModels.radial_viscosity(SimViscosity, SimKernel, SimConstants,
                                    xᵢⱼ, viscous_velocity, ∇ᵢWᵢⱼ, ρᵢ, ρⱼ, inverse_distance)
                            elseif SimViscosity isa Union{ZeroViscosity, ArtificialViscosityLike, LaminarLike}
                                visc, _ = compute_viscosity(SimViscosity, SimKernel, SimConstants, SimParticles,
                                                            xᵢⱼ, viscous_velocity, ∇ᵢWᵢⱼ, xᵢⱼ²,
                                                            ρa, ρb, ρa⁻¹, ρb⁻¹, ia, ja, inverse_distance)
                            else
                                v1, _ = compute_viscosity(SimViscosity, SimKernel, SimConstants, SimParticles,
                                                          sgn * xᵢⱼ, sgn * viscous_velocity, sgn * ∇ᵢWᵢⱼ, xᵢⱼ²,
                                                          ρa, ρb, ρa⁻¹, ρb⁻¹, ia, ja, inverse_distance)
                                visc  = sgn * v1
                            end

                            if SimViscosity isa ArtificialViscosityLike && (is_wall(typeᵢ) || is_wall(ParticleType[j]))
                                visc *= boundary_visc_factor
                            end
                            interaction_mass === nothing || (visc *= mass_j/m₀)
                            Pⱼ = (vel_rho isa AbstractVector{VelRhoP{2, Float32}} && boundary_data === nothing && viscous_dt === nothing) ? Pⱼ_packed :
                                (viscous_dt === nothing ? interaction_pressure(Pressure,j,ρⱼ,ParticleType[j],c₀,ρ₀,boundary_data,ρ₀⁻¹,BackgroundPressure) :
                                dual_pressure(ρⱼ,SimConstants,Val(FastMath),ρ₀⁻¹))
                            ∇C, pressure_sum = _pressure_pair(∇C, Val(FlagShift), typeᵢ == Fluid, Pᵢ, Pⱼ, volume_j, ∇ᵢWᵢⱼ)
                            Pfac = viscous_dt === nothing ? pressure_sum * (ρᵢ⁻¹ * ρⱼ⁻¹) : pressure_sum / (ρᵢ * ρⱼ)
                            f_ab = InvDensity === nothing ? tensile_correction(SimKernel, Pᵢ, ρᵢ, Pⱼ, ρⱼ, q, dx * h⁻¹) :
                                tensile_correction(SimKernel, Pᵢ, ρᵢ, Pⱼ, ρⱼ, q, dx * h⁻¹, ρᵢ⁻¹, ρⱼ⁻¹)
                            if (Radial || FuseReferenceForces) && SimViscosity isa ArtificialViscosityLike && viscous_dt === nothing
                                if defer_grad
                                    acc += ((-mass_j * (Pfac + f_ab) + visc) * radial_factor) * xᵢⱼ
                                else
                                    acc += (-mass_j * (Pfac + f_ab) + visc) * ∇ᵢWᵢⱼ
                                end
                            elseif defer_grad
                                acc += ((-mass_j * (Pfac + f_ab)) * radial_factor) * xᵢⱼ + visc
                            else
                                dvdt = -mass_j * (Pfac + f_ab) * ∇ᵢWᵢⱼ
                                acc += dvdt + visc
                            end
                            if use_salih_as && typeᵢ == Fluid
                                vol_j_as = m₀ * ρⱼ⁻¹
                                g_as = defer_grad ? ((vol_j_as * radial_factor) * xᵢⱼ) : (vol_j_as * ∇ᵢWᵢⱼ)
                                ap_as = (-(pressure_sum * ρᵢ⁻¹)) * g_as
                                a_tot_p_as += ap_as
                                if is_wall(ParticleType[j]) && ParticleType[j] != Floating
                                    g_wl_as += g_as
                                    a_wl_p_as += ap_as
                                else
                                    g_fl_as += g_as
                                end
                            end
                        end

                        if FlagKernel
                            Wsum  += kernel_value
                            ∇Wsum += ∇ᵢWᵢⱼ
                        end

                        if is_concentration_shifting(Val(FlagShift)) || TIC
                            if typeᵢ == Fluid
                                wall_j_flag = is_wall(ParticleType[j])
                                w_rep = one(T)
                                wall_n = zero(xᵢⱼ)
                                w_wall = zero(T)
                                want_wall_M = wall_j_flag && corrected_pressure_enabled(Val(FlagShift)) && offsets !== nothing && slotⱼ != Int32(0)
                                if (is_consistent_shifting(Val(FlagShift)) && shifting_repulsion(FlagShift) > 0.0) || want_wall_M
                                    w_shift = FlagKernel ? kernel_value : Wᵢⱼ(SimKernel, q)
                                    if want_wall_M
                                        off_j = @inbounds offsets[slotⱼ]
                                        off_sq = dot(off_j, off_j)
                                        if off_sq > zero(T)
                                            wall_n = off_j * (one(T) / sqrt(off_sq))
                                            w_wall = w_shift
                                        end
                                    end
                                    if is_consistent_shifting(Val(FlagShift)) && shifting_repulsion(FlagShift) > 0.0
                                        wr = w_shift * inv_W_dx
                                        wr2 = wr * wr
                                        w_rep = one(T) + T(shifting_repulsion(FlagShift)) * (wr2 * wr2)
                                    end
                                end
                                ∇C = radial_grad ?
                                    _accum_shift_grad_radial(∇C, xᵢⱼ, radial_factor, volume_j, w_rep, wall_j_flag, wall_n, w_wall) :
                                    _accum_shift_grad(∇C, xᵢⱼ, ∇ᵢWᵢⱼ, volume_j, w_rep, wall_j_flag, wall_n, w_wall)
                            end
                        elseif FlagShift === true
                            MLcond = MLᵢ * MotionLimiterValue(T, ParticleType[j])
                            ∇C += (mass_j * ρᵢ⁻¹) * ∇ᵢWᵢⱼ
                            # Sign convention follows the CPU code, see
                            # https://arxiv.org/abs/2110.10076
                            ∇r += volume_j * dot(-xᵢⱼ, ∇ᵢWᵢⱼ) * MLcond
                        end
                    end
                end
                if walk_bits
                    pending &= pending - UInt32(1)
                    j = jlo + Int32(trailing_zeros(pending))
                else
                    j += Int32(K)
                    if j > jhi && rem_lo <= rem_hi
                        j = rem_lo + lane
                        jhi = rem_hi
                        rowcell = rc1
                        rem_hi = Int32(0)
                    end
                end
            end
        end
    end

    if K > 1
        if cleaning !== nothing
            divergence_sum = lanes_sum(divergence_sum,Val(K))
        end
        # Only per-particle output needs a subgroup maximum. The global
        # signal already reduces every lane together at the end of the block.
        if viscous_dt !== nothing
            pair_rate = lanes_max(pair_rate, Val(K))
        end
        if SimDensityDiffusion isa AbstractFourtakasDiffusion
            inner_diffusion = lanes_sum(inner_diffusion, Val(K))
            diffusion_blocked = lanes_sum(diffusion_blocked ? one(T) : zero(T), Val(K)) > zero(T)
        end
        dρdt = lanes_sum(dρdt, Val(K))
        acc  = lanes_sum(acc, Val(K))
        if FlagKernel
            Wsum  = lanes_sum(Wsum, Val(K))
            ∇Wsum = lanes_sum(∇Wsum, Val(K))
        end
        if FlagShift !== false || TIC
            ∇C = lanes_sum(∇C, Val(K))
        end
        if FlagShift === true
            ∇r = lanes_sum(∇r, Val(K))
        end
        if fs_in !== nothing
            near_fs = lanes_sum(near_fs ? Int32(1) : Int32(0), Val(K)) > Int32(0)
        end
        if use_salih_as
            a_tot_p_as = lanes_sum(a_tot_p_as, Val(K))
            a_wl_p_as = lanes_sum(a_wl_p_as, Val(K))
            g_fl_as = lanes_sum(g_fl_as, Val(K))
            g_wl_as = lanes_sum(g_wl_as, Val(K))
        end
    end

    pred_ov = zero(T)
    corr_v2 = zero(T)
    corr_a2 = zero(T)
    corr_d2 = zero(T)
    corr_ov = zero(T)
    @inbounds if valid & (lane == Int32(0))
        out_i = InplaceTargets ? source_i : i
        in_fs_zone = false
        if fs_out !== nothing && tic_type == Fluid && (∇C isa _FreeSurfaceShiftAcc)
            is_fs = _sym_trace(∇C.B) < (D == 2 ? T(1.7) : T(2.75))
            fs_out[out_i] = UInt8(is_fs)
            in_fs_zone = is_fs | near_fs
        end
        if use_salih_as && as_type == Fluid
            acc += salih_anti_stick_accel(a_tot_p_as, a_wl_p_as, g_fl_as, g_wl_as)
        end
        acc = _finish_pressure(acc, ∇C, tic_type == Fluid, tic_P, tic_inv_rho, Val(FlagShift), Val(TIC), boundary_data, SimKernel.h, in_fs_zone)
        if density_budget !== nothing
            density_budget.continuity[i] = continuity_budget
            density_budget.diffusion[i] = diffusion_budget
            density_budget.absolute[i] = absolute_budget
        end
        if cleaning !== nothing
            density_i = Density[source_i]
            pressure_i = EquationOfStateGamma7(density_i,c₀,ρ₀,ρ₀⁻¹,BackgroundPressure)
            cleaning_derivative!(cleaning,out_i,ParticleType[source_i],divergence_sum,pressure_i,density_i,c₀,SimKernel.h)
            predictor_output === nothing || cleaning_predict!(cleaning,out_i,ParticleType[source_i],step_dt(step))
        end
        if SimDensityDiffusion isa AbstractFourtakasDiffusion && !diffusion_blocked
            dρdt += inner_diffusion
        end
        if _flag_bool(include_gravity)
            # Gravity belongs to the particle, not to each neighbor-gather lane.
            acc += ConstructGravitySVector(acc, SimConstants.g * GravityFactorValue(T, ParticleType[source_i]))
        end
        grad_c = (FlagShift !== false) ? _finalize_shift_grad(∇C, Val(FlagShift), in_fs_zone) : nothing
        acc, pred_ov = predict_after_gather_overflow!(predictor_output, out_i, acc, dρdt, step, SimConstants, nothing, nothing, nothing, nothing, grad_c)
        if corrector_output !== nothing
            acc, corr_v2, corr_a2, corr_d2, corr_ov = correct_after_gather!(
                corrector_output, out_i, acc, dρdt, step, SimKernel, SimConstants, nothing, nothing, nothing, nothing, grad_c)
            store_corrector_acc_rate!(Acceleration, dρdtI, out_i, acc, dρdt, corrector_output.store_rate)
        elseif predictor_stores_acc(predictor_output)
            store_acc_rate!(Acceleration, dρdtI, out_i, acc, dρdt)
        end
        viscous_dt === nothing || (viscous_dt[out_i] = pair_rate)
        if FlagKernel
            Kernel[out_i]         = Wsum
            KernelGradient[out_i] = ∇Wsum
        end
        if FlagShift !== false && !(is_consistent_shifting(Val(FlagShift)) && (predictor_output !== nothing || corrector_output !== nothing))
            ∇Cᵢ[out_i]  = grad_c
        end
        if FlagShift === true
            ∇◌rᵢ[out_i] = ∇r
        end
    end
    block_update_cell_overflow!(predictor_cell_overflow(predictor_output), pred_ov, Int32(2))
    store_corrector_block_stats!(corrector_output, corr_v2, corr_a2, corr_d2, pair_rate, corr_ov, nothing)
    store_pair_signal!(pair_signal,pair_rate)
    return nothing
end

"""
    launch_interactions!(...; threads, lanes, boundary_forces, pos_cells, radial, scalar_sps,
                         always_inline = true, fastmath = true, fuse_reference_forces = fastmath)

Launch the gather interaction kernel. `Position`, `Density` and
`Velocity` are the arrays of the state being evaluated (the half step arrays
for the second neighbour loop). Pressure and reciprocal densities are computed
on demand from that state, once per target and once per accepted neighbor, unless
`inverse_density` supplies a cache refreshed from exactly that state. The viscosity and diffusion models
receive the densities and reciprocals of this state as arguments, like the
CPU code. Custom models additionally get the same arrays as the NamedTuple
`SimParticles`, so nothing in the kernel can read a stale state. `grid` is a
`CellGrid` or the device vector holding it, `step` the step state (see
`GPUStepState`). `lanes` is the number of warp lanes per particle (`Val`).
With `boundary_forces = Val(false)` the momentum terms are skipped for
particles with `MotionLimiter == 0`. `pos_cells` is the `PosCell` array of
`Position` when the positions are stored in a higher precision than the
working precision (the pair vectors are then formed from it, see
`GPUCellGrid`); `nothing` forms them from `Position` directly.
`radial = Val(true)` opts into scalar Wendland contractions, direct symmetric
viscosity, and linear diffusion weighted by `(inv(Density[i]) + inv(Density[j])) / 2`.
Diffusion is evaluated directly from the target particle's viewpoint. This
changes the reference diffusion operator as well as floating-point rounding.
SPS viscosity retains the original tensor arithmetic and pair ordering.
Unsupported kernel/model combinations use the reference specialization;
the default is `Val(false)`. Standalone unsupported requests warn once per
option with the effective specialization; the driver exposes its full resolved
settings in `SimulationResult.configuration`.
`scalar_sps = Val(true)` separately opts into the rank-one SPS stress
contraction while retaining its pair orientation and closure. It can be
selected without radial continuity/diffusion, and changes rounding.
`preload_types = Val(true)` reuses the already-loaded fluid predicate for
reference `LinearDensityDiffusion`, retaining its pair ordering and formula.
It can change compiler fusion/rounding. Other diffusion models and effective
radial interactions warn and leave this optimization disabled.
`include_gravity = Val(true)` writes total acceleration for startup/rebuild
evaluations carried into a single-neighbor predictor. The default writes only
interaction acceleration; the predictor or corrector then adds gravity.
`always_inline = true` forces helper-function inlining. Independently,
`fastmath = true` enables relaxed floating-point semantics throughout the
interaction kernel and its callees, including custom models. It may change
rounding and NaN/Inf checks, flush Float32 subnormals, and use approximate
arithmetic. Both default to `true` and can be disabled independently. Other kernels,
including mDBC corrections and pressure/reciprocal cache preparation, are not
recompiled with these options.
`fuse_reference_forces = fastmath` combines reference pressure and artificial-viscosity
coefficients before their shared gradient multiplication. It retains the selected
density-diffusion formula and pair ordering, but changes force rounding. The driver
enables it with interaction fast math; `fastmath = false` retains separate reference
forces by default. Existing radial force fusion remains enabled independently.
`target_indices` optionally maps the `target_count` outputs to source indices.
Sources and their cell IDs must share dense cell order; outputs remain in target
order. This permits periodic copies as neighbors without integrating them.
`predictor_output` is an internal stationary-DBC destination bundle. It predicts
each target after the gather-lane reduction, including gravity, density limiting,
and predictor caches. All destinations must be disjoint from gather inputs.
Prediction then inherits this kernel's compiler options, including fast math.
`pair_order` optionally supplies dense original owner indices and cell IDs,
preserving reference pair orientation after sorting periodic sources.
"""
#---------------------------------------------------------------
# Partitioned particle interactions (Fluid in 1:n_fluid, Boundary in n_fluid+1:n)
#---------------------------------------------------------------

@inline function _cp_fused_edge_c(SimKernel, q::T, d::T, inv_d::T, ViVj_over_m0::T,
                                  radial_grad::Bool, radial_factor::T, ∇W, xij, ::Val{EW}) where {T, EW}
    if EW === :kernel
        if radial_grad
            return ViVj_over_m0 * abs(radial_factor) * inv_d
        elseif SPHKernels.has_radial_gradient(SimKernel)
            return ViVj_over_m0 * abs(SPHKernels.radial_gradient_factor(SimKernel, q, d)) * inv_d
        else
            return ViVj_over_m0 * abs(dot(∇W, xij)) * (inv_d * inv_d * inv_d)
        end
    end
    s = max(one(T) - d * SimKernel.H⁻¹, zero(T))
    scale = T(8) * SimKernel.αD_grad
    if EW === :linear2
        return ViVj_over_m0 * scale * (s * s) * inv_d
    elseif EW === :linear25
        return ViVj_over_m0 * scale * (s * s * sqrt(s)) * inv_d
    elseif EW === :linear1
        return ViVj_over_m0 * scale * s * inv_d
    elseif EW === :flat2
        return ViVj_over_m0 * (scale * SimKernel.H) * (s * s) * (inv_d * inv_d)
    elseif EW === :flat1
        return ViVj_over_m0 * (scale * SimKernel.H) * s * (inv_d * inv_d)
    end
    if radial_grad
        return ViVj_over_m0 * abs(radial_factor) * inv_d
    elseif SPHKernels.has_radial_gradient(SimKernel)
        return ViVj_over_m0 * abs(SPHKernels.radial_gradient_factor(SimKernel, q, d)) * inv_d
    else
        return ViVj_over_m0 * abs(dot(∇W, xij)) * (inv_d * inv_d * inv_d)
    end
end

@inline function _cp_fused_radial_c_times_d(SimKernel, q::T, d::T, inv_d::T, ViVj_over_m0::T,
                                            radial_grad::Bool, radial_factor::T, ∇W, xij) where {T}
    if radial_grad
        return ViVj_over_m0 * abs(radial_factor)
    elseif SPHKernels.has_radial_gradient(SimKernel)
        return ViVj_over_m0 * abs(SPHKernels.radial_gradient_factor(SimKernel, q, d))
    else
        return ViVj_over_m0 * abs(dot(∇W, xij)) * (inv_d * inv_d)
    end
end

@inline function partitioned_fluid_fluid_pair(
        dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, inner_diffusion, pair_rate,
        i, j, xᵢⱼ, xᵢⱼ², ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, psi_i,
        Density, Velocity, ParticleType, SimParticles, own_lo, own_hi,
        SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
        ::Val{FlagKernel}, ::Val{FlagShift}, ::Val{Radial}, ::Val{ScalarSPS},
        ::Val{FuseReferenceForces}, ::Val{FastMath}, InvDensity, Pressure, ρ₀⁻¹, cleaning, pair_signal,
        vel_rho = nothing, owner_i::Int32 = i, anchor_i::Int32 = Int32(0), pair_order = nothing,
        ::Val{UnitRadialScale} = Val(false), ::Val{UnitMass} = Val(false),
        δvᵢ = nothing, ShiftVelocity = nothing, inv_W_dx = zero(typeof(ρᵢ)),
        grad_ρᵢ = nothing, DensityGradient = nothing,
        cp_apply = nothing, cp_act_i::Bool = false, cp_li = zero(vᵢ),
        has_wall_as::Bool = false, g_wl_as = zero(vᵢ), g_fl_dot_gw = zero(ρᵢ), a_fl_dot_gw = zero(ρᵢ),
        interaction_mass = nothing, cp_dvi = zero(vᵢ), cp_mi = SimConstants.m₀, dm_dt = zero(ρᵢ)) where {FlagKernel, FlagShift, Radial, ScalarSPS, FuseReferenceForces, FastMath, UnitRadialScale, UnitMass}
    T = typeof(ρᵢ)
    (; m₀, dx, c₀, ρ₀, BackgroundPressure) = SimConstants
    (; h⁻¹) = SimKernel
    dᵢⱼ = sqrt(xᵢⱼ²)
    q   = dᵢⱼ * h⁻¹
    radial_grad = (Radial || (FuseReferenceForces && !(SimViscosity isa ZeroViscosity))) &&
        SPHKernels.has_radial_gradient(SimKernel)
    laminar_radial = radial_grad && SimViscosity isa LaminarLike
    defer_grad = radial_grad && !FlagKernel && FlagShift === false && !(∇C isa _FreeSurfaceShiftAcc) && cleaning === nothing &&
        SimViscosity isa Union{ZeroViscosity, ArtificialViscosityLike, LaminarLike} &&
        SimDensityDiffusion isa Union{ZeroDensityDiffusion, ZeroGravityLinearDensityDiffusion, LinearDensityDiffusion, AbstractFourtakasDiffusion, AbstractComplexDiffusion, AntuonoDensityDiffusion}
    if radial_grad
        if FlagKernel
            kernel_value, radial_factor = SPHKernels.kernel_value_and_radial_factor(SimKernel, q, dᵢⱼ)
        elseif UnitRadialScale && SimKernel isa SPHKernelInstance{<:WendlandC2}
            qₘ₂ = q - T(2)
            radial_factor = qₘ₂ * qₘ₂ * qₘ₂
        else
            radial_factor = SPHKernels.radial_gradient_factor(SimKernel, q, dᵢⱼ)
        end
        ∇ᵢWᵢⱼ = defer_grad ? zero(xᵢⱼ) : radial_factor * xᵢⱼ
    elseif FlagKernel
        kernel_value, ∇ᵢWᵢⱼ = SPHKernels.kernel_value_and_gradient(SimKernel, q, xᵢⱼ, dᵢⱼ)
    else
        ∇ᵢWᵢⱼ = ∇Wᵢⱼ(SimKernel, q, xᵢⱼ, dᵢⱼ)
    end

    @inbounds begin
        vⱼ, ρⱼ, Pⱼ = load_neighbor_vel_rho_p(vel_rho, Velocity, Density, Pressure, j,
            Fluid, c₀, ρ₀, nothing, ρ₀⁻¹, BackgroundPressure)
        ρⱼ⁻¹ = interaction_inverse_density(InvDensity, j, ρⱼ)
        mass_eff = if UnitMass
            one(T)
        elseif cp_apply !== nothing && cp_apply.pmass !== nothing
            cp_apply.pmass[j]
        else
            interaction_particle_mass(interaction_mass, j, m₀)
        end
        volume_j = mass_eff * ρⱼ⁻¹
    end
    vᵢⱼ = vᵢ - vⱼ
    need_v_dot_x = (pair_signal !== nothing) || radial_grad || (SimViscosity isa ArtificialViscosityLike)
    v_dot_x = need_v_dot_x ? dot(vᵢⱼ, xᵢⱼ) : zero(T)
    need_inv_d2 = (pair_signal !== nothing) || !(SimDensityDiffusion isa ZeroDensityDiffusion) || !(SimViscosity isa ZeroViscosity)
    inverse_distance = need_inv_d2 ? one(T) / (xᵢⱼ² + SimKernel.η²) : zero(T)
    if pair_signal !== nothing
        pair_rate = max(pair_rate, v_dot_x * inverse_distance)
    end
    density_symmetric_term = radial_grad ? radial_factor * v_dot_x : dot(vᵢⱼ, ∇ᵢWᵢⱼ)
    if cleaning !== nothing
        divergence_sum += volume_j * density_symmetric_term
        acc += cleaning_acceleration(cleaning, psi_i, j, Fluid, volume_j, ∇ᵢWᵢⱼ)
    end
    dρdt += ρᵢ * volume_j * density_symmetric_term
    if ShiftVelocity !== nothing && shifting_ale(Val(FlagShift)) && δvᵢ !== nothing
        δvⱼ = @inbounds ShiftVelocity[j]
        # Sun et al. (2019) Eq. 14–15 consistent ALE shifting transport fluxes.
        dρdt += (ρᵢ * dot(δvᵢ - δvⱼ, ∇ᵢWᵢⱼ) + dot(ρⱼ * δvⱼ + ρᵢ * δvᵢ, ∇ᵢWᵢⱼ)) * volume_j
        acc -= (mass_eff * ρᵢ⁻¹) * dot(δvⱼ, ∇ᵢWᵢⱼ) * vᵢⱼ
        if cleaning !== nothing
            psi_j = cleaning_psi(cleaning, j, Fluid, T)
            divergence_sum += ((psi_i * dot(δvᵢ - δvⱼ, ∇ᵢWᵢⱼ) + dot(psi_j * δvⱼ + psi_i * δvᵢ, ∇ᵢWᵢⱼ)) * volume_j) * inv(c₀ * c₀)
        end
    end

    same_cell = pair_order === nothing ? ((j >= own_lo) & (j <= own_hi)) : (anchor_i == @inbounds(pair_order.cells[j]))
    owner_j = pair_order === nothing ? j : @inbounds(pair_order.owners[j])
    i_first = pair_order === nothing ? xor(i > j, same_cell) : (same_cell ? (owner_i < owner_j) : (owner_i > owner_j))
    sgn  = i_first ? one(T) : -one(T)
    ia   = i_first ? i : j
    ja   = i_first ? j : i
    ρa   = i_first ? ρᵢ : ρⱼ
    ρb   = i_first ? ρⱼ : ρᵢ
    ρa⁻¹ = i_first ? ρᵢ⁻¹ : ρⱼ⁻¹
    ρb⁻¹ = i_first ? ρⱼ⁻¹ : ρᵢ⁻¹
    has_var_mass_j = !UnitMass && (interaction_mass !== nothing || (cp_apply !== nothing && cp_apply.pmass !== nothing))
    dd_mass_scale = has_var_mass_j ? (mass_eff / m₀) : one(T)
    if SimDensityDiffusion isa AbstractFourtakasDiffusion
        if radial_grad
            inner_diffusion += dd_mass_scale * SPHDensityDiffusionModels.fourtakas_diffusion(
                SimDensityDiffusion, SimKernel, SimConstants, xᵢⱼ[end], radial_factor, xᵢⱼ², ρᵢ, ρⱼ, ρⱼ⁻¹, Val(FastMath), inverse_distance)
        else
            inner_diffusion += dd_mass_scale * SPHDensityDiffusionModels.fourtakas_diffusion(
                SimDensityDiffusion, SimKernel, SimConstants, xᵢⱼ, ∇ᵢWᵢⱼ, xᵢⱼ², ρᵢ, ρⱼ, ρⱼ⁻¹, Val(FastMath), inverse_distance)
        end
    elseif Radial
        # Both endpoints are statically Fluid; bypass ParticleType reads.
        D1, _ = SPHDensityDiffusionModels.radial_density_diffusion(SimDensityDiffusion,
            SimKernel, SimConstants, xᵢⱼ, xᵢⱼ², ρᵢ, ρⱼ, ρᵢ⁻¹, ρⱼ⁻¹,
            i, j, true, radial_factor, inverse_distance, Val(UnitMass))
        dρdt += dd_mass_scale * D1
    elseif SimDensityDiffusion isa Union{ZeroDensityDiffusion, ZeroGravityLinearDensityDiffusion, LinearDensityDiffusion}
        if radial_grad && !(SimDensityDiffusion isa ZeroDensityDiffusion)
            dρdt += dd_mass_scale * SPHDensityDiffusionModels.reference_radial_density_diffusion(
                SimDensityDiffusion, SimKernel, SimConstants, xᵢⱼ, xᵢⱼ², ρᵢ, ρⱼ, ρb⁻¹,
                radial_factor, inverse_distance, true, Val(UnitMass))
        elseif !(SimDensityDiffusion isa ZeroDensityDiffusion)
            D1, _ = compute_density_diffusion(SimDensityDiffusion, SimKernel, SimConstants,
                SimParticles, xᵢⱼ, ∇ᵢWᵢⱼ, xᵢⱼ², ρᵢ, ρⱼ, ρᵢ⁻¹, ρb⁻¹, ia, ja, true, inverse_distance)
            dρdt += dd_mass_scale * D1
        end
    elseif SimDensityDiffusion isa AbstractComplexDiffusion
        if radial_grad
            D1, D2 = SPHDensityDiffusionModels.reference_radial_complex_diffusion(
                SimDensityDiffusion, SimKernel, SimConstants, sgn * xᵢⱼ[end], xᵢⱼ²,
                ρa, ρb, ρb⁻¹, radial_factor, inverse_distance, true)
            dρdt += dd_mass_scale * (i_first ? D1 : D2)
        else
            D1, D2 = compute_density_diffusion(SimDensityDiffusion, SimKernel, SimConstants,
                SimParticles, xᵢⱼ, ∇ᵢWᵢⱼ, xᵢⱼ², ρa, ρb, ρa⁻¹, ρb⁻¹, ia, ja, true, sgn * xᵢⱼ[end], inverse_distance)
            dρdt += dd_mass_scale * (i_first ? D1 : D2)
        end
    elseif SimDensityDiffusion isa AntuonoDensityDiffusion
        grad_ρⱼ = DensityGradient !== nothing ? @inbounds(DensityGradient[j]) : zero(xᵢⱼ)
        g_i = grad_ρᵢ !== nothing ? grad_ρᵢ : zero(xᵢⱼ)
        if radial_grad
            dρdt += dd_mass_scale * SPHDensityDiffusionModels.antuono_radial_density_diffusion(
                SimDensityDiffusion, SimKernel, SimConstants, xᵢⱼ, xᵢⱼ²,
                ρᵢ, ρⱼ, ρⱼ⁻¹, g_i, grad_ρⱼ, radial_factor, inverse_distance, Val(UnitMass))
        else
            dρdt += dd_mass_scale * SPHDensityDiffusionModels.antuono_density_diffusion(
                SimDensityDiffusion, SimKernel, SimConstants, xᵢⱼ, ∇ᵢWᵢⱼ, xᵢⱼ²,
                ρᵢ, ρⱼ, ρⱼ⁻¹, g_i, grad_ρⱼ, inverse_distance, Val(UnitMass))
        end
    else
        D1, D2 = compute_density_diffusion(SimDensityDiffusion, SimKernel, SimConstants,
            SimParticles, sgn * xᵢⱼ, sgn * ∇ᵢWᵢⱼ, xᵢⱼ², ρa, ρb, ρa⁻¹, ρb⁻¹, ia, ja, ParticleType, inverse_distance)
        dρdt += dd_mass_scale * (i_first ? D1 : D2)
    end

    if (Radial || FuseReferenceForces) && SimViscosity isa ArtificialViscosityLike
        visc = SPHViscosityModels.radial_viscosity(SimViscosity, SimKernel, SimConstants,
            v_dot_x, ρᵢ, ρⱼ, inverse_distance, Val(UnitMass))
    elseif laminar_radial
        visc = SPHViscosityModels.radial_viscosity(SimViscosity, SimKernel, SimConstants,
            xᵢⱼ², vᵢⱼ, radial_factor, ρᵢ, ρⱼ, inverse_distance, Val(UnitMass))
    elseif ScalarSPS
        v1 = SPHViscosityModels.scalar_sps_viscosity(SimViscosity, SimKernel, SimConstants,
            sgn * xᵢⱼ, sgn * vᵢⱼ, sgn * ∇ᵢWᵢⱼ, xᵢⱼ², ρa, ρb, ρa⁻¹, ρb⁻¹, inverse_distance)
        visc = sgn * v1
    elseif Radial && !(SimViscosity isa LaminarSPSLike)
        visc = SPHViscosityModels.radial_viscosity(SimViscosity, SimKernel, SimConstants,
            xᵢⱼ, vᵢⱼ, ∇ᵢWᵢⱼ, ρᵢ, ρⱼ, inverse_distance)
    elseif SimViscosity isa Union{ZeroViscosity, ArtificialViscosityLike, LaminarLike}
        visc, _ = compute_viscosity(SimViscosity, SimKernel, SimConstants, SimParticles,
            xᵢⱼ, vᵢⱼ, ∇ᵢWᵢⱼ, xᵢⱼ², ρa, ρb, ρa⁻¹, ρb⁻¹, ia, ja, inverse_distance)
    else
        v1, _ = compute_viscosity(SimViscosity, SimKernel, SimConstants, SimParticles,
            sgn * xᵢⱼ, sgn * vᵢⱼ, sgn * ∇ᵢWᵢⱼ, xᵢⱼ², ρa, ρb, ρa⁻¹, ρb⁻¹, ia, ja, inverse_distance)
        visc = sgn * v1
    end

    has_var_mass_j && (visc *= dd_mass_scale)
    neg_p_scale = -(mass_eff * ρᵢ⁻¹)
    f_ab = InvDensity === nothing ? tensile_correction(SimKernel, Pᵢ, ρᵢ, Pⱼ, ρⱼ, q, dx * h⁻¹) :
        tensile_correction(SimKernel, Pᵢ, ρᵢ, Pⱼ, ρⱼ, q, dx * h⁻¹, ρᵢ⁻¹, ρⱼ⁻¹)
    ∇C, pressure_sum = _pressure_pair(∇C, Val(FlagShift), true, Pᵢ, Pⱼ, volume_j, ∇ᵢWᵢⱼ)
    direct_sum = (cp_apply === nothing || cp_apply.p_bulk === nothing) ? pressure_sum :
        pressure_sum + (@inbounds cp_apply.p_bulk[i] + cp_apply.p_bulk[j])
    neg_p_term = direct_sum * (neg_p_scale * ρⱼ⁻¹) - mass_eff * f_ab
    if (Radial || FuseReferenceForces) && SimViscosity isa ArtificialViscosityLike
        if defer_grad
            acc += ((neg_p_term + visc) * radial_factor) * xᵢⱼ
        else
            acc += (neg_p_term + visc) * ∇ᵢWᵢⱼ
        end
    elseif defer_grad
        acc += (neg_p_term * radial_factor) * xᵢⱼ + visc
    else
        acc += neg_p_term * ∇ᵢWᵢⱼ + visc
    end

    if cp_apply !== nothing && xᵢⱼ² > zero(T)
        act_j = cp_apply.all_active isa Val{true} ? true : (@inbounds cp_apply.active[j] != UInt8(0))
        do_cp = cp_act_i && act_j
        has_ls = cp_apply.lam_shift !== nothing
        ls_j = has_ls ? (@inbounds cp_apply.lam_shift[j]) : zero(SVector{4, Float32})
        if do_cp || (cp_apply.use_reg isa Val{true} && xᵢⱼ² < cp_apply.r0_sq)
            inv_d = FastMath ? CUDA.rsqrt(xᵢⱼ²) : inv(dᵢⱼ)
            df_over_d = zero(T)
            if do_cp
                ViVj_m0 = (mass_eff * ρⱼ⁻¹) * ρᵢ⁻¹
                rf_cp = radial_grad ? radial_factor : zero(T)
                lj = has_ls ? SVector{2, T}(T(ls_j[1]), T(ls_j[2])) : (@inbounds cp_apply.lam[j])
                if cp_apply.edge_weight isa Val{:kernel} && radial_grad
                    w_lim = ViVj_m0 * abs(rf_cp)
                    s_cp = inv_d * dot(cp_li - lj, xᵢⱼ)
                    if cp_apply.beta_finite isa Val{true}
                        p_mag = abs(Pᵢ + Pⱼ)
                        lim_s = cp_apply.beta * (cp_apply.two_p_shift_lim === nothing ? p_mag : (p_mag + cp_apply.two_p_shift_lim))
                        s_cp = clamp(s_cp, -lim_s, lim_s)
                    end
                    if cp_apply.two_p_shift_pot !== nothing
                        s_cp += cp_apply.two_p_shift_pot
                    end
                    df_over_d = w_lim * s_cp
                elseif cp_apply.edge_weight isa Val{:linear2} && radial_grad
                    s_ew = max(one(T) - dᵢⱼ * SimKernel.H⁻¹, zero(T))
                    s_cp = ((T(8) * SimKernel.αD_grad) * (s_ew * s_ew) * inv_d) * dot(cp_li - lj, xᵢⱼ)
                    if cp_apply.beta_finite isa Val{true}
                        p_mag = abs(Pᵢ + Pⱼ)
                        lim_s = cp_apply.beta * (cp_apply.two_p_shift_lim === nothing ? p_mag : (p_mag + cp_apply.two_p_shift_lim)) * abs(rf_cp)
                        s_cp = clamp(s_cp, -lim_s, lim_s)
                    end
                    if cp_apply.two_p_shift_pot !== nothing
                        s_cp += cp_apply.two_p_shift_pot * abs(rf_cp)
                    end
                    df_over_d = ViVj_m0 * s_cp
                else
                    cij_a = _cp_fused_edge_c(SimKernel, q, dᵢⱼ, inv_d, ViVj_m0, radial_grad, rf_cp, ∇ᵢWᵢⱼ, xᵢⱼ, cp_apply.edge_weight)
                    df_over_d = cij_a * dot(cp_li - lj, xᵢⱼ)
                    if cp_apply.beta_finite isa Val{true}
                        w_lim = cp_apply.edge_weight isa Val{:kernel} ? (cij_a * dᵢⱼ) :
                            _cp_fused_radial_c_times_d(SimKernel, q, dᵢⱼ, inv_d, ViVj_m0, radial_grad, rf_cp, ∇ᵢWᵢⱼ, xᵢⱼ)
                        p_mag = abs(Pᵢ + Pⱼ)
                        lim_over_d = cp_apply.beta * (cp_apply.two_p_shift_lim === nothing ? p_mag : (p_mag + cp_apply.two_p_shift_lim)) * w_lim
                        df_over_d = clamp(df_over_d, -lim_over_d, lim_over_d)
                    end
                    if cp_apply.two_p_shift_pot !== nothing
                        w_pot = cp_apply.edge_weight isa Val{:kernel} ? (cij_a * dᵢⱼ) :
                            _cp_fused_radial_c_times_d(SimKernel, q, dᵢⱼ, inv_d, ViVj_m0, radial_grad, rf_cp, ∇ᵢWᵢⱼ, xᵢⱼ)
                        df_over_d += cp_apply.two_p_shift_pot * w_pot
                    end
                end
                if cp_apply.use_vfilt isa Val{true}
                    u_hp = dᵢⱼ * cp_apply.r_hp_inv
                    if u_hp < one(T)
                        w_hp = one(T) - u_hp
                        x_dot_g = radial_grad ? (radial_factor * xᵢⱼ²) : dot(xᵢⱼ, ∇ᵢWᵢⱼ)
                        vf_scale = cp_apply.pmass === nothing ? cp_apply.vfilt_coeff : (cp_apply.vfilt_coeff * dd_mass_scale)
                        c_hp = ((vf_scale * x_dot_g * inverse_distance) * inv(ρᵢ + ρⱼ)) * (w_hp * w_hp)
                        Gi = @inbounds cp_apply.vel_grad[i]
                        Gj = @inbounds cp_apply.vel_grad[j]
                        eij = vᵢⱼ - T(0.5) * (Gi * xᵢⱼ + Gj * xᵢⱼ)
                        acc += c_hp * eij
                    end
                end
            end
            if cp_apply.use_reg isa Val{true} && xᵢⱼ² < cp_apply.r0_sq
                xi_r = one(T) - dᵢⱼ * cp_apply.r0_inv
                f_mag_a = cp_apply.k_el * (xi_r * xi_r)
                if cp_apply.k_damp !== nothing
                    vn = (need_v_dot_x ? v_dot_x : dot(vᵢⱼ, xᵢⱼ)) * inv_d
                    if vn < zero(T)
                        f_mag_a -= cp_apply.k_damp * xi_r * vn
                    end
                end
                if cp_apply.pmass !== nothing
                    f_mag_a *= (m₀ / cp_mi)
                end
                df_over_d += f_mag_a * inv_d
            end
            acc += df_over_d * xᵢⱼ
        end
        if !(cp_apply.use_ale isa Val{:none})
            dvj = has_ls ? SVector{2, T}(T(ls_j[3]), T(ls_j[4])) : (@inbounds cp_apply.shift_vel[j])
            g_ale = radial_grad ? (radial_factor * xᵢⱼ) : ∇ᵢWᵢⱼ
            Vi_ale = cp_mi * ρᵢ⁻¹
            Vj_ale = volume_j
            if cp_apply.use_ale isa Val{:conservative_ale}
                q_raw = T(0.5) * (ρᵢ + ρⱼ) * (Vi_ale * Vj_ale) * dot(cp_dvi + dvj, g_ale)
                q_ij = _ale_limit_mass_flux(q_raw, cp_mi, mass_eff, m₀)
                dm_dt += q_ij
                acc += (T(0.5) * q_ij / cp_mi) * (vⱼ - vᵢ)
                # The density gains the same limited mass flux, so V = m/ρ changes only
                # through the divergence of the transport velocity.
                dρdt += Vj_ale * (ρᵢ * dot(cp_dvi - dvj, g_ale)) + q_ij * (ρᵢ / cp_mi)
            else
                acc += ((Vi_ale * Vj_ale) / cp_mi) * (ρᵢ * vᵢ * dot(cp_dvi, g_ale) + ρⱼ * vⱼ * dot(dvj, g_ale))
                dρdt += Vj_ale * (ρᵢ * dot(cp_dvi - dvj, g_ale) + dot(ρᵢ * cp_dvi + ρⱼ * dvj, g_ale))
            end
        end
    end

    if has_wall_as
        gf_dot_gw = defer_grad ? ((volume_j * radial_factor) * dot(xᵢⱼ, g_wl_as)) : (volume_j * dot(∇ᵢWᵢⱼ, g_wl_as))
        g_fl_dot_gw += gf_dot_gw
        a_fl_dot_gw += (-(pressure_sum * ρᵢ⁻¹)) * gf_dot_gw
    end

    if FlagKernel
        Wsum  += kernel_value
        ∇Wsum += ∇ᵢWᵢⱼ
    end
    if is_concentration_shifting(Val(FlagShift)) || (∇C isa _FreeSurfaceShiftAcc)
        w_rep = one(T)
        if is_consistent_shifting(Val(FlagShift)) && shifting_repulsion(FlagShift) > 0.0
            w_shift = FlagKernel ? kernel_value : Wᵢⱼ(SimKernel, q)
            wr = w_shift * inv_W_dx
            wr2 = wr * wr
            w_rep = one(T) + T(shifting_repulsion(FlagShift)) * (wr2 * wr2)
        end
        ∇C = radial_grad ?
            _accum_shift_grad_radial(∇C, xᵢⱼ, radial_factor, volume_j, w_rep) :
            _accum_shift_grad(∇C, xᵢⱼ, ∇ᵢWᵢⱼ, volume_j, w_rep)
    elseif FlagShift === true
        ∇C += (m₀ * ρᵢ⁻¹) * ∇ᵢWᵢⱼ
        ∇r += volume_j * dot(-xᵢⱼ, ∇ᵢWᵢⱼ)
    end
    return dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, inner_diffusion, pair_rate, g_fl_dot_gw, a_fl_dot_gw, dm_dt
end

@inline function partitioned_general_pair(
        dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate,
        i, j, typeᵢ, wallᵢ, MLᵢ, slotᵢ, forces, typeⱼ, wallⱼ, slotⱼ, xᵢⱼ, xᵢⱼ²,
        ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, viscous_vᵢ, psi_i, c, CellID, own_lo, own_hi, same_partition::Bool,
        Density, Velocity, ParticleType, SimParticles,
        SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
        ::Val{FlagKernel}, ::Val{FlagShift}, ::Val{Radial}, ::Val{ScalarSPS},
        ::Val{FuseReferenceForces}, boundary_data, offsets, InvDensity, Pressure,
        interaction_mass, ρ₀⁻¹, cleaning, pair_signal, vel_rho = nothing,
        owner_i::Int32 = i, anchor_i::Int32 = Int32(0), pair_order = nothing,
        boundary_visc_factor = SimViscosity isa ArtificialViscosityLike ? typeof(ρᵢ)(SimViscosity.boundary_factor) : one(typeof(ρᵢ)),
        ::Val{StationaryFixedJ} = Val(false),
        ::Val{UnitRadialScale} = Val(false),
        ::Val{UnitMass} = Val(false),
        δvᵢ = nothing,
        inv_W_dx = zero(typeof(ρᵢ)),
        cp_apply = nothing, cp_act_i::Bool = false, cp_li = zero(vᵢ),
        use_salih_as::Bool = false, g_wl_as = zero(vᵢ), a_wl_p_as = zero(vᵢ),
        cp_dvi = zero(vᵢ), cp_mi = SimConstants.m₀) where {FlagKernel, FlagShift, Radial, ScalarSPS, FuseReferenceForces, StationaryFixedJ, UnitRadialScale, UnitMass}
    T = typeof(ρᵢ)
    (; m₀, dx, c₀, ρ₀, BackgroundPressure) = SimConstants
    (; h⁻¹) = SimKernel
    dᵢⱼ = sqrt(xᵢⱼ²)
    q   = dᵢⱼ * h⁻¹
    radial_grad = (Radial || (FuseReferenceForces && !(SimViscosity isa ZeroViscosity))) &&
        SPHKernels.has_radial_gradient(SimKernel)
    laminar_radial = radial_grad && SimViscosity isa LaminarLike
    defer_grad = radial_grad && !FlagKernel && FlagShift === false && !(∇C isa _FreeSurfaceShiftAcc) && cleaning === nothing &&
        SimViscosity isa Union{ZeroViscosity, ArtificialViscosityLike, LaminarLike} &&
        SimDensityDiffusion isa Union{ZeroDensityDiffusion, ZeroGravityLinearDensityDiffusion, LinearDensityDiffusion, AbstractFourtakasDiffusion, AbstractComplexDiffusion}
    if radial_grad
        if FlagKernel
            kernel_value, radial_factor = SPHKernels.kernel_value_and_radial_factor(SimKernel, q, dᵢⱼ)
        elseif UnitRadialScale && SimKernel isa SPHKernelInstance{<:WendlandC2}
            qₘ₂ = q - T(2)
            radial_factor = qₘ₂ * qₘ₂ * qₘ₂
        else
            radial_factor = SPHKernels.radial_gradient_factor(SimKernel, q, dᵢⱼ)
        end
        ∇ᵢWᵢⱼ = defer_grad ? zero(xᵢⱼ) : radial_factor * xᵢⱼ
    elseif FlagKernel
        kernel_value, ∇ᵢWᵢⱼ = SPHKernels.kernel_value_and_gradient(SimKernel, q, xᵢⱼ, dᵢⱼ)
    else
        ∇ᵢWᵢⱼ = ∇Wᵢⱼ(SimKernel, q, xᵢⱼ, dᵢⱼ)
    end

    Pⱼ_packed = zero(T)
    @inbounds begin
        if StationaryFixedJ && boundary_data === nothing
            if vel_rho isa AbstractVector{VelRhoP{2, Float32}}
                vrⱼ = load_vel_rho(vel_rho, j)
                ρⱼ, Pⱼ_packed = vrⱼ.rho, vrⱼ.p
            else
                ρⱼ = Density[j]
            end
            vⱼ = zero(vᵢ)
        elseif vel_rho isa AbstractVector{VelRhoP{2, Float32}} && (boundary_data === nothing || typeⱼ == Fluid || salih_anti_stick_enabled(boundary_data))
            vrⱼ = load_vel_rho(vel_rho, j)
            vⱼ, ρⱼ, Pⱼ_packed = vrⱼ.vel, vrⱼ.rho, vrⱼ.p
        elseif vel_rho !== nothing && (boundary_data === nothing || typeⱼ == Fluid || salih_anti_stick_enabled(boundary_data))
            vⱼ, ρⱼ = load_neighbor_vel_rho(vel_rho, Velocity, Density, j)
        else
            ρⱼ = Density[j]
            vⱼ = boundary_velocity(boundary_data, Velocity, ParticleType, j, slotⱼ)
        end
        mass_j = UnitMass ? one(T) : interaction_particle_mass(interaction_mass, j, m₀)
        ρⱼ⁻¹   = interaction_inverse_density(InvDensity, j, ρⱼ)
        volume_j = mass_j * ρⱼ⁻¹
    end
    vᵢⱼ = (StationaryFixedJ && boundary_data === nothing) ? vᵢ : (vᵢ - vⱼ)
    need_v_dot_x = (pair_signal !== nothing) || radial_grad || ((boundary_data === nothing || salih_anti_stick_enabled(boundary_data)) && SimViscosity isa ArtificialViscosityLike)
    v_dot_x = need_v_dot_x ? dot(vᵢⱼ, xᵢⱼ) : zero(T)
    need_inv_d2 = (pair_signal !== nothing) ||
        !(SimDensityDiffusion isa Union{ZeroDensityDiffusion, LinearDensityDiffusion, AbstractComplexDiffusion, AbstractFourtakasDiffusion, AntuonoDensityDiffusion}) ||
        !(SimViscosity isa ZeroViscosity)
    inverse_distance = need_inv_d2 ? one(T) / (xᵢⱼ² + SimKernel.η²) : zero(T)
    if pair_signal !== nothing
        pair_rate = max(pair_rate, v_dot_x * inverse_distance)
    end
    density_symmetric_term = radial_grad ? radial_factor * v_dot_x : dot(vᵢⱼ, ∇ᵢWᵢⱼ)
    if cleaning !== nothing && typeᵢ == Fluid
        divergence_sum += volume_j * density_symmetric_term
        acc += cleaning_acceleration(cleaning, psi_i, j, typeⱼ, volume_j, ∇ᵢWᵢⱼ)
    end
    wall_pair = wallᵢ && wallⱼ
    if !wall_pair
        dρdt += ρᵢ * volume_j * density_symmetric_term
    end
    if δvᵢ !== nothing && shifting_ale(Val(FlagShift)) && typeᵢ == Fluid
        # Wall neighbor j has δvⱼ = 0, so Eq. 14 reduces to 2 ρᵢ (δvᵢ · ∇Wᵢⱼ) Vⱼ and Eq. 15 vanishes.
        dρdt += (T(2) * ρᵢ * dot(δvᵢ, ∇ᵢWᵢⱼ)) * volume_j
        if cleaning !== nothing
            divergence_sum += ((T(2) * psi_i * dot(δvᵢ, ∇ᵢWᵢⱼ)) * volume_j) * inv(c₀ * c₀)
        end
    end

    # Fluid-Wall and Wall-Wall pairs never contribute to Linear/Complex/Fourtakas/Antuono
    # density diffusion; only models that act across boundaries need `i_first`.
    need_order = !(SimDensityDiffusion isa Union{ZeroDensityDiffusion, LinearDensityDiffusion, AbstractComplexDiffusion, AbstractFourtakasDiffusion, AntuonoDensityDiffusion}) ||
                 !(SimViscosity isa Union{ZeroViscosity, ArtificialViscosityLike, LaminarLike})
    i_first = if need_order
        if pair_order !== nothing
            same_cell = anchor_i == @inbounds(pair_order.cells[j])
            owner_j = @inbounds pair_order.owners[j]
            same_cell ? (owner_i < owner_j) : (owner_i > owner_j)
        elseif same_partition
            same_cell = (j >= own_lo) & (j <= own_hi)
            xor(i > j, same_cell)
        else
            cⱼ = @inbounds CellID[j]
            c == cⱼ ? (typeᵢ == Fluid) : (c > cⱼ)
        end
    else
        true
    end
    sgn  = i_first ? one(T) : -one(T)
    ia   = i_first ? i : j
    ja   = i_first ? j : i
    ρa   = i_first ? ρᵢ : ρⱼ
    ρb   = i_first ? ρⱼ : ρᵢ
    ρa⁻¹ = i_first ? ρᵢ⁻¹ : ρⱼ⁻¹
    ρb⁻¹ = i_first ? ρⱼ⁻¹ : ρᵢ⁻¹
    dd_mass_scale = (UnitMass || interaction_mass === nothing) ? one(T) : (mass_j / m₀)
    if SimDensityDiffusion isa AbstractFourtakasDiffusion
        diffusion_blocked |= !SimDensityDiffusion.full && wallⱼ
    elseif SimDensityDiffusion isa Union{ZeroDensityDiffusion, LinearDensityDiffusion, AbstractComplexDiffusion, AntuonoDensityDiffusion}
        # Zero for every pair where at least one particle is non-Fluid.
    elseif Radial
        D1, _ = SPHDensityDiffusionModels.radial_density_diffusion(SimDensityDiffusion,
            SimKernel, SimConstants, xᵢⱼ, xᵢⱼ², ρᵢ, ρⱼ, ρᵢ⁻¹, ρⱼ⁻¹,
            i, j, ParticleType, radial_factor, inverse_distance, Val(UnitMass))
        dρdt += dd_mass_scale * D1
    elseif SimDensityDiffusion isa ZeroGravityLinearDensityDiffusion
        if radial_grad
            dρdt += dd_mass_scale * SPHDensityDiffusionModels.reference_radial_density_diffusion(
                SimDensityDiffusion, SimKernel, SimConstants, xᵢⱼ, xᵢⱼ², ρᵢ, ρⱼ, ρb⁻¹,
                radial_factor, inverse_distance, true, Val(UnitMass))
        else
            D1, _ = compute_density_diffusion(SimDensityDiffusion, SimKernel, SimConstants,
                SimParticles, xᵢⱼ, ∇ᵢWᵢⱼ, xᵢⱼ², ρᵢ, ρⱼ, ρᵢ⁻¹, ρb⁻¹, ia, ja, ParticleType, inverse_distance)
            dρdt += D1
        end
    else
        D1, D2 = compute_density_diffusion(SimDensityDiffusion, SimKernel, SimConstants,
            SimParticles, sgn * xᵢⱼ, sgn * ∇ᵢWᵢⱼ, xᵢⱼ², ρa, ρb, ρa⁻¹, ρb⁻¹, ia, ja, ParticleType, inverse_distance)
        dρdt += i_first ? D1 : D2
    end

    if forces
        if offsets !== nothing
            if typeᵢ == Fluid && slotⱼ != Int32(0)
                contact = normal_contact_rate(boundary_data, @inbounds(offsets[slotⱼ]), xᵢⱼ, vᵢⱼ, dx, c₀)
                weight = FlagKernel ? kernel_value : SPHKernels.Wᵢⱼ(SimKernel, q)
                acc += (mass_j / ρ₀ * weight) * contact
            elseif typeᵢ == Floating && slotᵢ != Int32(0) && typeⱼ == Fluid
                contact = normal_contact_rate(boundary_data, @inbounds(offsets[slotᵢ]), -xᵢⱼ, -vᵢⱼ, dx, c₀)
                weight = FlagKernel ? kernel_value : SPHKernels.Wᵢⱼ(SimKernel, q)
                acc -= (mass_j / ρ₀ * weight) * contact
            end
        end
        use_mirrored_visc = boundary_data !== nothing &&
            !(SimViscosity isa ArtificialViscosityLike && salih_anti_stick_enabled(boundary_data))
        viscous_velocity = !use_mirrored_visc ? vᵢⱼ :
            viscous_vᵢ - boundary_viscous_velocity(boundary_data, Velocity, ParticleType, j, slotⱼ)
        if boundary_data !== nothing && (SimViscosity isa Union{LaminarLike, LaminarSPSLike})
            viscous_velocity = project_wall_viscous_velocity(boundary_data, viscous_velocity,
                is_pressure_boundary(typeᵢ), slotᵢ, is_pressure_boundary(typeⱼ), slotⱼ, i, j)
        end
        if (Radial || FuseReferenceForces) && SimViscosity isa ArtificialViscosityLike
            visc_v_dot_x = !use_mirrored_visc ? v_dot_x : dot(viscous_velocity, xᵢⱼ)
            visc = SPHViscosityModels.radial_viscosity(SimViscosity, SimKernel, SimConstants,
                visc_v_dot_x, ρᵢ, ρⱼ, inverse_distance, Val(UnitMass))
        elseif laminar_radial
            visc = SPHViscosityModels.radial_viscosity(SimViscosity, SimKernel, SimConstants,
                xᵢⱼ², viscous_velocity, radial_factor, ρᵢ, ρⱼ, inverse_distance, Val(UnitMass))
        elseif ScalarSPS
            v1 = SPHViscosityModels.scalar_sps_viscosity(SimViscosity, SimKernel, SimConstants,
                sgn * xᵢⱼ, sgn * viscous_velocity, sgn * ∇ᵢWᵢⱼ, xᵢⱼ², ρa, ρb, ρa⁻¹, ρb⁻¹, inverse_distance)
            visc = sgn * v1
        elseif Radial && !(SimViscosity isa LaminarSPSLike)
            visc = SPHViscosityModels.radial_viscosity(SimViscosity, SimKernel, SimConstants,
                xᵢⱼ, viscous_velocity, ∇ᵢWᵢⱼ, ρᵢ, ρⱼ, inverse_distance)
        elseif SimViscosity isa Union{ZeroViscosity, ArtificialViscosityLike, LaminarLike}
            visc, _ = compute_viscosity(SimViscosity, SimKernel, SimConstants, SimParticles,
                xᵢⱼ, viscous_velocity, ∇ᵢWᵢⱼ, xᵢⱼ², ρa, ρb, ρa⁻¹, ρb⁻¹, ia, ja, inverse_distance)
        else
            v1, _ = compute_viscosity(SimViscosity, SimKernel, SimConstants, SimParticles,
                sgn * xᵢⱼ, sgn * viscous_velocity, sgn * ∇ᵢWᵢⱼ, xᵢⱼ², ρa, ρb, ρa⁻¹, ρb⁻¹, ia, ja, inverse_distance)
            visc = sgn * v1
        end

        if SimViscosity isa ArtificialViscosityLike && (wallᵢ || wallⱼ)
            visc *= boundary_visc_factor
        end
        (UnitMass || interaction_mass === nothing) || (visc *= mass_j / m₀)
        Pⱼ = (vel_rho isa AbstractVector{VelRhoP{2, Float32}} && (boundary_data === nothing || typeⱼ == Fluid || salih_anti_stick_enabled(boundary_data))) ?
            Pⱼ_packed : interaction_pressure(Pressure, j, ρⱼ, typeⱼ, c₀, ρ₀, boundary_data, ρ₀⁻¹, BackgroundPressure)
        neg_p_scale = -(mass_j * ρᵢ⁻¹)
        f_ab = InvDensity === nothing ? tensile_correction(SimKernel, Pᵢ, ρᵢ, Pⱼ, ρⱼ, q, dx * h⁻¹) :
            tensile_correction(SimKernel, Pᵢ, ρᵢ, Pⱼ, ρⱼ, q, dx * h⁻¹, ρᵢ⁻¹, ρⱼ⁻¹)
        ∇C, pressure_sum = _pressure_pair(∇C, Val(FlagShift), typeᵢ == Fluid, Pᵢ, Pⱼ, volume_j, ∇ᵢWᵢⱼ)
        # Walls mirror the bulk pressure of the fluid particle.
        direct_sum = (cp_apply === nothing || cp_apply.p_bulk === nothing || typeᵢ != Fluid) ? pressure_sum :
            pressure_sum + T(2) * @inbounds(cp_apply.p_bulk[i])
        neg_p_term = direct_sum * (neg_p_scale * ρⱼ⁻¹) - mass_j * f_ab
        if (Radial || FuseReferenceForces) && SimViscosity isa ArtificialViscosityLike
            if defer_grad
                acc += ((neg_p_term + visc) * radial_factor) * xᵢⱼ
            else
                acc += (neg_p_term + visc) * ∇ᵢWᵢⱼ
            end
        elseif defer_grad
            acc += (neg_p_term * radial_factor) * xᵢⱼ + visc
        else
            acc += neg_p_term * ∇ᵢWᵢⱼ + visc
        end

        if cp_apply !== nothing && typeᵢ == Fluid && xᵢⱼ² > zero(T)
            if cp_act_i || (cp_apply.use_reg isa Val{true} && xᵢⱼ² < cp_apply.r0_sq)
                inv_d = inv(dᵢⱼ)
                df_over_d = zero(T)
                if cp_act_i
                    ViVw_m0 = (mass_j * ρⱼ⁻¹) * ρᵢ⁻¹
                    rf_cp = radial_grad ? radial_factor : zero(T)
                    if cp_apply.edge_weight isa Val{:kernel} && radial_grad
                        w_lim = ViVw_m0 * abs(rf_cp)
                        s_cp = inv_d * dot(cp_li, xᵢⱼ)
                        if cp_apply.beta_finite isa Val{true}
                            p_mag = abs(pressure_sum)
                            lim_s = cp_apply.beta * (cp_apply.two_p_shift_lim === nothing ? p_mag : (p_mag + cp_apply.two_p_shift_lim))
                            s_cp = clamp(s_cp, -lim_s, lim_s)
                        end
                        if cp_apply.two_p_shift_pot !== nothing
                            s_cp += cp_apply.two_p_shift_pot
                        end
                        df_over_d = w_lim * s_cp
                    elseif cp_apply.edge_weight isa Val{:linear2} && radial_grad
                        s_ew = max(one(T) - dᵢⱼ * SimKernel.H⁻¹, zero(T))
                        s_cp = ((T(8) * SimKernel.αD_grad) * (s_ew * s_ew) * inv_d) * dot(cp_li, xᵢⱼ)
                        if cp_apply.beta_finite isa Val{true}
                            p_mag = abs(pressure_sum)
                            lim_s = cp_apply.beta * (cp_apply.two_p_shift_lim === nothing ? p_mag : (p_mag + cp_apply.two_p_shift_lim)) * abs(rf_cp)
                            s_cp = clamp(s_cp, -lim_s, lim_s)
                        end
                        if cp_apply.two_p_shift_pot !== nothing
                            s_cp += cp_apply.two_p_shift_pot * abs(rf_cp)
                        end
                        df_over_d = ViVw_m0 * s_cp
                    else
                        cij_a = _cp_fused_edge_c(SimKernel, q, dᵢⱼ, inv_d, ViVw_m0, radial_grad, rf_cp, ∇ᵢWᵢⱼ, xᵢⱼ, cp_apply.edge_weight)
                        df_over_d = cij_a * dot(cp_li, xᵢⱼ)
                        if cp_apply.beta_finite isa Val{true}
                            w_lim = cp_apply.edge_weight isa Val{:kernel} ? (cij_a * dᵢⱼ) :
                                _cp_fused_radial_c_times_d(SimKernel, q, dᵢⱼ, inv_d, ViVw_m0, radial_grad, rf_cp, ∇ᵢWᵢⱼ, xᵢⱼ)
                            p_mag = abs(pressure_sum)
                            lim_over_d = cp_apply.beta * (cp_apply.two_p_shift_lim === nothing ? p_mag : (p_mag + cp_apply.two_p_shift_lim)) * w_lim
                            df_over_d = clamp(df_over_d, -lim_over_d, lim_over_d)
                        end
                        if cp_apply.two_p_shift_pot !== nothing
                            w_pot = cp_apply.edge_weight isa Val{:kernel} ? (cij_a * dᵢⱼ) :
                                _cp_fused_radial_c_times_d(SimKernel, q, dᵢⱼ, inv_d, ViVw_m0, radial_grad, rf_cp, ∇ᵢWᵢⱼ, xᵢⱼ)
                            df_over_d += cp_apply.two_p_shift_pot * w_pot
                        end
                    end
                end
                if cp_apply.use_reg isa Val{true} && xᵢⱼ² < cp_apply.r0_sq
                    xi_r = one(T) - dᵢⱼ * cp_apply.r0_inv
                    f_mag_a = cp_apply.k_el * (xi_r * xi_r)
                    if cp_apply.k_damp !== nothing
                        vn = dot(vᵢⱼ, xᵢⱼ) * inv_d
                        if vn < zero(T)
                            f_mag_a -= cp_apply.k_damp * xi_r * vn
                        end
                    end
                    if cp_apply.pmass !== nothing
                        f_mag_a *= (m₀ / cp_mi)
                    end
                    df_over_d += f_mag_a * inv_d
                end
                acc += df_over_d * xᵢⱼ
            end
            if !(cp_apply.use_ale isa Val{:none})
                g_ale = radial_grad ? (radial_factor * xᵢⱼ) : ∇ᵢWᵢⱼ
                # Walls exchange no mass, so a variable-mass particle only dilates here.
                ρ_ale = cp_apply.use_ale isa Val{:conservative_ale} ? ρᵢ : T(0.5) * (ρᵢ + ρⱼ)
                dρdt += ρ_ale * volume_j * dot(cp_dvi, g_ale)
            end
        end
        if use_salih_as && typeᵢ == Fluid && typeⱼ != Floating
            vol_w = volume_j
            g_w = defer_grad ? ((vol_w * radial_factor) * xᵢⱼ) : (vol_w * ∇ᵢWᵢⱼ)
            g_wl_as += g_w
            a_wl_p_as += (-(pressure_sum * ρᵢ⁻¹)) * g_w
        end
    end

    if FlagKernel
        Wsum  += kernel_value
        ∇Wsum += ∇ᵢWᵢⱼ
    end
    if is_concentration_shifting(Val(FlagShift)) || (∇C isa _FreeSurfaceShiftAcc)
        if typeᵢ == Fluid
            w_rep = one(T)
            wall_n = zero(xᵢⱼ)
            w_wall = zero(T)
            want_wall_M = wallⱼ && corrected_pressure_enabled(Val(FlagShift)) && offsets !== nothing && slotⱼ != Int32(0)
            if (is_consistent_shifting(Val(FlagShift)) && shifting_repulsion(FlagShift) > 0.0) || want_wall_M
                w_shift = FlagKernel ? kernel_value : Wᵢⱼ(SimKernel, q)
                if want_wall_M
                    off_j = @inbounds offsets[slotⱼ]
                    off_sq = dot(off_j, off_j)
                    if off_sq > zero(T)
                        wall_n = off_j * (one(T) / sqrt(off_sq))
                        w_wall = w_shift
                    end
                end
                if is_consistent_shifting(Val(FlagShift)) && shifting_repulsion(FlagShift) > 0.0
                    wr = w_shift * inv_W_dx
                    wr2 = wr * wr
                    w_rep = one(T) + T(shifting_repulsion(FlagShift)) * (wr2 * wr2)
                end
            end
            ∇C = radial_grad ?
                _accum_shift_grad_radial(∇C, xᵢⱼ, radial_factor, volume_j, w_rep, wallⱼ, wall_n, w_wall) :
                _accum_shift_grad(∇C, xᵢⱼ, ∇ᵢWᵢⱼ, volume_j, w_rep, wallⱼ, wall_n, w_wall)
        end
    elseif FlagShift === true
        MLcond = MLᵢ * MotionLimiterValue(T, typeⱼ)
        ∇C += (mass_j * ρᵢ⁻¹) * ∇ᵢWᵢⱼ
        ∇r += volume_j * dot(-xᵢⱼ, ∇ᵢWᵢⱼ) * MLcond
    end
    return dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate, g_wl_as, a_wl_p_as
end

@inline function _partitioned_fluid_wall_pass(
        dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate, g_wl_as, a_wl_p_as,
        source_i, pᵢ, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ, psi_i, c, own_lo, own_hi, owner_i, anchor_i,
        relᵢ, lzᵢ, rel_ok, nb, lane, s, H², δ_ov, use_clip,
        Pairs, Density, Velocity, ParticleType, SimParticles, WallCellStart, WallRowMask, CellID, grid,
        SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
        ::Val{FlagKernel}, ::Val{FlagShift}, ::Val{K}, ::Val{Radial}, ::Val{ScalarSPS}, ::Val{FrozenParticles},
        ::Val{FuseReferenceForces}, ::Val{ShortRowBitWalk},
        boundary_data, InvDensity, Pressure, interaction_mass, ρ₀⁻¹, cleaning, pair_signal, corrector_output,
        vel_rho, cell_overflow, periodicity, periodic_bounds, pair_order, boundary_visc_factor,
        predictor_output, δvᵢ, inv_W_dx, cp_apply, cp_act_i, cp_li, use_salih_as,
        cp_dvi = zero(vᵢ), cp_mi = SimConstants.m₀) where {FlagKernel, FlagShift, K, Radial, ScalarSPS, FrozenParticles, FuseReferenceForces, ShortRowBitWalk}
    WallCellStart isa NoWallCells &&
        return dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate, g_wl_as, a_wl_p_as
    T = typeof(ρᵢ)
    D = length(vᵢ)
    @inbounds if WallRowMask !== nothing && periodicity === nothing
        wmask = WallRowMask[c]
        if wmask != zero(wmask)
            WallStart = resolve_wall_cell_start(WallCellStart, grid)
            offsets = contact_offsets(boundary_data)
            wfz = FrozenParticles ? (WallStart[Int32(2)] + Int32(1)) : Int32(1)
            while wmask != zero(wmask)
                bit = Int32(trailing_zeros(wmask))
                wmask &= wmask - one(wmask)
                row = wall_mask_row(grid, bit)
                dx_lo = -x_reach(grid)
                dx_hi = x_reach(grid)
                if use_clip
                    δ_row = D == 3 ? load_slab_overflow(cell_overflow, lzᵢ + row.dz, T, Val(is_accepted_gather_overflow(predictor_output))) : δ_ov
                    dx_lo, dx_hi = spherical_row_xbounds(grid, row, relᵢ, s, SimKernel.H, H², SimKernel.H⁻¹, δ_row)
                    dx_lo > dx_hi && continue
                end
                b0, b1, row_local_off = row_active_bricks(grid, nb, row, dx_lo, dx_hi)
                row_has_wall_bricks(b0, b1) || continue
                wlo0, whi0, wrc0 = use_clip ?
                    row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(true), Val(2)) :
                    row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false), Val(2))
                wlo1, whi1, wrc1 = (max_row_piece(grid) > Int32(0) && b1 != Int32(0)) ?
                    (use_clip ?
                        row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(true), Val(2)) :
                        row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false), Val(2))) :
                    (Int32(1), Int32(0), Int32(0))
                if FrozenParticles
                    wlo0 = max(wlo0, wfz)
                    wlo1 = max(wlo1, wfz)
                end
                whas0 = wlo0 <= whi0
                whas1 = wlo1 <= whi1
                if whas0 | whas1
                    wlo = whas0 ? wlo0 : wlo1
                    whi = whas0 ? whi0 : whi1
                    rowcell = whas0 ? wrc0 : wrc1
                    wrem_lo = (whas0 & whas1) ? wlo1 : Int32(1)
                    wrem_hi = (whas0 & whas1) ? whi1 : Int32(0)
                    walk_bits_w = ShortRowBitWalk && (max_row_piece(grid) == Int32(0)) && K <= 32 && 32 % K == 0 && whi - wlo < 32
                    pending_w = UInt32(0)
                    j = wlo + lane
                    if walk_bits_w
                        pending_w = (typemax(UInt32) ÷ ((UInt32(1) << K) - UInt32(1))) << lane
                        j = wlo + Int32(trailing_zeros(pending_w))
                    elseif j > whi && wrem_lo <= wrem_hi
                        j = wrem_lo + lane
                        whi = wrem_hi
                        rowcell = wrc1
                        wrem_hi = Int32(0)
                    end
                    while j <= whi
                        typeⱼ = ParticleType[j]
                        if !FrozenParticles || typeⱼ != Frozen
                            xᵢⱼ  = pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                            xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                            if xᵢⱼ² <= H²
                                slotⱼ = boundary_slot(boundary_data, ParticleType, j)
                                wallⱼ = is_wall(typeⱼ)
                                if SimDensityDiffusion isa AbstractFourtakasDiffusion
                                    diffusion_blocked |= !SimDensityDiffusion.full && wallⱼ
                                end
                                if boundary_enabled(boundary_data, slotⱼ)
                                    dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate, g_wl_as, a_wl_p_as =
                                        partitioned_general_pair(
                                            dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate,
                                            source_i, j, Fluid, false, one(T), Int32(0), true, typeⱼ, wallⱼ, slotⱼ, xᵢⱼ, xᵢⱼ²,
                                            ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, vᵢ, psi_i, c, CellID, own_lo, own_hi, false,
                                            Density, Velocity, ParticleType, SimParticles,
                                            SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                            Val(FlagKernel), Val(FlagShift), Val(Radial), Val(ScalarSPS),
                                            Val(FuseReferenceForces), boundary_data, offsets, InvDensity, Pressure,
                                            interaction_mass, ρ₀⁻¹, cleaning,
                                            pair_signal === nothing ? corrector_output : pair_signal, vel_rho,
                                            owner_i, anchor_i, pair_order, boundary_visc_factor,
                                            Val(false), Val(false), Val(false), δvᵢ, inv_W_dx,
                                            cp_apply, cp_act_i, cp_li, use_salih_as, g_wl_as, a_wl_p_as, cp_dvi, cp_mi)
                                end
                            end
                        end
                        if walk_bits_w
                            pending_w &= pending_w - UInt32(1)
                            j = wlo + Int32(trailing_zeros(pending_w))
                        else
                            j += Int32(K)
                            if j > whi && wrem_lo <= wrem_hi
                                j = wrem_lo + lane
                                whi = wrem_hi
                                rowcell = wrc1
                                wrem_hi = Int32(0)
                            end
                        end
                    end
                end
            end
        end
    else
        @inbounds begin
            WallStart = resolve_wall_cell_start(WallCellStart, grid)
            offsets = contact_offsets(boundary_data)
            for row in neighbor_rows(periodicity, grid, c, s, pair_position(pᵢ), periodic_bounds, source_i)
                b0, b1, row_local_off = row_active_bricks(grid, nb, row)
                row_has_wall_bricks(b0, b1) || continue
                dx_lo = -x_reach(grid)
                dx_hi = x_reach(grid)
                if use_clip
                    δ_row = (D == 3 && periodicity === nothing) ? load_slab_overflow(cell_overflow, lzᵢ + row.dz, T, Val(is_accepted_gather_overflow(predictor_output))) : δ_ov
                    dx_lo, dx_hi = spherical_row_xbounds(grid, row, relᵢ, s, SimKernel.H, H², SimKernel.H⁻¹, δ_row)
                    dx_lo > dx_hi && continue
                end
                wlo0, whi0, wrc0 = use_clip ?
                    row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(true), Val(2)) :
                    row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false), Val(2))
                wlo1, whi1, wrc1 = max_row_piece(grid) > Int32(0) ?
                    (use_clip ?
                        row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(true), Val(2)) :
                        row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false), Val(2))) :
                    (Int32(1), Int32(0), Int32(0))
                if FrozenParticles
                    wfz = WallStart[Int32(2)] + Int32(1)
                    wlo0 = max(wlo0, wfz)
                    wlo1 = max(wlo1, wfz)
                end
                whas0 = wlo0 <= whi0
                whas1 = wlo1 <= whi1
                if whas0 | whas1
                    wlo = whas0 ? wlo0 : wlo1
                    whi = whas0 ? whi0 : whi1
                    rowcell = whas0 ? wrc0 : wrc1
                    wrem_lo = (whas0 & whas1) ? wlo1 : Int32(1)
                    wrem_hi = (whas0 & whas1) ? whi1 : Int32(0)
                    walk_bits_w = ShortRowBitWalk && (max_row_piece(grid) == Int32(0)) && K <= 32 && 32 % K == 0 && whi - wlo < 32
                    pending_w = UInt32(0)
                    j = wlo + lane
                    if walk_bits_w
                        pending_w = (typemax(UInt32) ÷ ((UInt32(1) << K) - UInt32(1))) << lane
                        j = wlo + Int32(trailing_zeros(pending_w))
                    elseif j > whi && wrem_lo <= wrem_hi
                        j = wrem_lo + lane
                        whi = wrem_hi
                        rowcell = wrc1
                        wrem_hi = Int32(0)
                    end
                    while j <= whi
                        typeⱼ = ParticleType[j]
                        if !FrozenParticles || typeⱼ != Frozen
                            xᵢⱼ  = pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                            xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                            if xᵢⱼ² <= H²
                                slotⱼ = boundary_slot(boundary_data, ParticleType, j)
                                wallⱼ = is_wall(typeⱼ)
                                if SimDensityDiffusion isa AbstractFourtakasDiffusion
                                    diffusion_blocked |= !SimDensityDiffusion.full && wallⱼ
                                end
                                if boundary_enabled(boundary_data, slotⱼ)
                                    dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate, g_wl_as, a_wl_p_as =
                                        partitioned_general_pair(
                                            dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate,
                                            source_i, j, Fluid, false, one(T), Int32(0), true, typeⱼ, wallⱼ, slotⱼ, xᵢⱼ, xᵢⱼ²,
                                            ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, vᵢ, psi_i, c, CellID, own_lo, own_hi, false,
                                            Density, Velocity, ParticleType, SimParticles,
                                            SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                            Val(FlagKernel), Val(FlagShift), Val(Radial), Val(ScalarSPS),
                                            Val(FuseReferenceForces), boundary_data, offsets, InvDensity, Pressure,
                                            interaction_mass, ρ₀⁻¹, cleaning,
                                            pair_signal === nothing ? corrector_output : pair_signal, vel_rho,
                                            owner_i, anchor_i, pair_order, boundary_visc_factor,
                                            Val(false), Val(false), Val(false), δvᵢ, inv_W_dx,
                                            cp_apply, cp_act_i, cp_li, use_salih_as, g_wl_as, a_wl_p_as, cp_dvi, cp_mi)
                                end
                            end
                        end
                        if walk_bits_w
                            pending_w &= pending_w - UInt32(1)
                            j = wlo + Int32(trailing_zeros(pending_w))
                        else
                            j += Int32(K)
                            if j > whi && wrem_lo <= wrem_hi
                                j = wrem_lo + lane
                                whi = wrem_hi
                                rowcell = wrc1
                                wrem_hi = Int32(0)
                            end
                        end
                    end
                end
            end
        end
    end
    return dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate, g_wl_as, a_wl_p_as
end

function partitioned_fluid_interaction_kernel!(dρdtI, Acceleration, Kernel, KernelGradient, ∇Cᵢ, ∇◌rᵢ,
                                               Pairs, Position, Density,
                                               Velocity::AbstractVector{SVector{D, T}}, ParticleType, SimParticles,
                                               FluidCellStart, WallCellStart, n_fluid_dev, CellID, gridarg, step,
                                               SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                               ::Val{FlagKernel}, ::Val{FlagShift}, ::Val{K},
                                               boundary_data, InvDensity, Pressure,
                                               ::Val{Radial}, ::Val{ScalarSPS}, ::Val{FrozenParticles}, include_gravity,
                                               interaction_mass, ρ₀⁻¹, predictor_output, ::Val{FuseReferenceForces},
                                               cleaning, pair_signal, ::Val{ShortRowBitWalk},
                                               vel_rho = nothing, cell_overflow = nothing,
                                               ::Val{SphClip} = Val(false),
                                               ::Val{FastMath} = Val(false),
                                               periodicity = nothing, periodic_bounds = nothing,
                                               target_indices = nothing, pair_order = nothing,
                                               boundary_visc_factor::T = SimViscosity isa ArtificialViscosityLike ? T(SimViscosity.boundary_factor) : one(T),
                                               corrector_output = nothing,
                                               WallRowMask = nothing,
                                               ::Val{TIC} = Val(false),
                                               ShiftVelocity = nothing,
                                               DensityGradient = nothing,
                                               ::Val{InplaceTargets} = Val(false),
                                               FreeSurfaceMasks = nothing,
                                               cp_apply = nothing) where {D, T, FlagKernel, FlagShift, K, Radial, ScalarSPS, FrozenParticles, FuseReferenceForces, ShortRowBitWalk, SphClip, FastMath, TIC, InplaceTargets}
    step_active(step) || return nothing
    grid = load_grid(gridarg)
    t    = thread_index()
    if predictor_output !== nothing && t == Int32(1)
        signal = get(predictor_output, :reset_signal, nothing)
        signal === nothing || (@inbounds signal[1] = zero(eltype(signal)))
    end
    i    = (t - Int32(1)) ÷ Int32(K) + Int32(1)
    lane = (t - Int32(1)) % Int32(K)
    nf   = (InplaceTargets && target_indices !== nothing) ? Int32(length(target_indices)) : (@inbounds n_fluid_dev[1])
    valid = i <= nf

    (; m₀, c₀, ρ₀, BackgroundPressure) = SimConstants
    (; H²) = SimKernel
    s = cell_size(grid, SimKernel.H)
    use_clip = SphClip && periodicity === nothing && cell_overflow !== nothing
    δ_ov = (use_clip && (D != 3 || periodicity !== nothing)) ? (is_accepted_gather_overflow(predictor_output) ?
        load_cell_overflow_accepted(cell_overflow, T) :
        load_cell_overflow(cell_overflow, T)) : zero(T)

    dρdt = zero(T)
    dm_dt = zero(T)
    divergence_sum = zero(T)
    inner_diffusion = zero(T)
    diffusion_blocked = false
    pair_rate = zero(T)
    acc   = zero(SVector{D, T})
    Wsum  = zero(T)
    ∇Wsum = zero(SVector{D, T})
    ∇C    = _init_shift_acc(Val(D), T, Val(FlagShift), Val(TIC))
    ∇r    = zero(T)
    tic_active = false
    tic_P = zero(T)
    tic_inv_rho = zero(T)
    use_salih_as = salih_anti_stick_enabled(boundary_data) && !TIC
    g_wl_as = zero(SVector{D, T})
    a_wl_p_as = zero(SVector{D, T})
    gw2_as = zero(T)
    aw_g_as = zero(T)
    has_wall_as = false
    g_fl_dot_gw = zero(T)
    a_fl_dot_gw = zero(T)
    fs_in = FreeSurfaceMasks === nothing ? nothing : FreeSurfaceMasks[1]
    fs_out = FreeSurfaceMasks === nothing ? nothing : FreeSurfaceMasks[2]
    near_fs = false

    source_i = i

    # For SalihBC with multi-lane K > 1, run the wall pass first in a separate block so
    # all warp lanes reach `lanes_allreduce` unconditionally before entering the fluid pass.
    if use_salih_as && K > 1
        @inbounds if valid
            source_i = target_indices === nothing ? i : target_indices[i]
            if !FrozenParticles || ParticleType[source_i] != Frozen
                pᵢ = load_pair_point(Pairs, source_i)
                c = pair_cell(pᵢ, CellID, source_i)
                if WallRowMask === nothing || periodicity !== nothing || WallRowMask[c] != zero(eltype(WallRowMask))
                    vᵢ, ρᵢ, Pᵢ = load_neighbor_vel_rho_p(vel_rho, Velocity, Density, Pressure, source_i,
                        Fluid, c₀, ρ₀, nothing, ρ₀⁻¹, BackgroundPressure)
                    δvᵢ = ShiftVelocity !== nothing ? ShiftVelocity[source_i] : nothing
                    inv_W_dx = (is_consistent_shifting(Val(FlagShift)) && shifting_repulsion(FlagShift) > 0.0) ?
                        inv(Wᵢⱼ(SimKernel, SimConstants.dx * SimKernel.h⁻¹)) : zero(T)
                    ρᵢ⁻¹ = interaction_inverse_density(InvDensity, source_i, ρᵢ)
                    cp_act_i = cp_apply !== nothing ? (cp_apply.all_active isa Val{true} ? true : (cp_apply.active[source_i] != UInt8(0))) : false
                    if cp_apply !== nothing && cp_apply.lam_shift !== nothing
                        cp_ls_i = cp_apply.lam_shift[source_i]
                        cp_li = cp_act_i ? SVector{2, T}(T(cp_ls_i[1]), T(cp_ls_i[2])) : zero(vᵢ)
                        cp_dvi = SVector{2, T}(T(cp_ls_i[3]), T(cp_ls_i[4]))
                    else
                        cp_li = (cp_apply !== nothing && cp_act_i) ? cp_apply.lam[source_i] : zero(vᵢ)
                        cp_dvi = (cp_apply !== nothing && cp_apply.shift_vel !== nothing) ? cp_apply.shift_vel[source_i] : zero(vᵢ)
                    end
                    cp_mi = (cp_apply !== nothing && cp_apply.pmass !== nothing) ? cp_apply.pmass[source_i] : m₀
                    psi_i = cleaning_psi(cleaning, source_i, Fluid, T)
                    own_lo = FluidCellStart[c] + Int32(1)
                    own_hi = FluidCellStart[c + Int32(1)]
                    owner_i = pair_order === nothing ? source_i : pair_order.owners[source_i]
                    anchor_i = pair_order === nothing ? c : pair_order.cells[source_i]
                    relᵢ, lzᵢ = use_clip ? pair_rel_and_lz(pᵢ, c, grid, s) : (zero(SVector{D, T}), Int32(0))
                    rel_ok = use_clip ? GPUCellGrid._rel_finite(relᵢ) : false
                    nb = row_neighborhood(grid, c)
                    dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate, g_wl_as, a_wl_p_as =
                        _partitioned_fluid_wall_pass(
                            dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate, g_wl_as, a_wl_p_as,
                            source_i, pᵢ, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ, psi_i, c, own_lo, own_hi, owner_i, anchor_i,
                            relᵢ, lzᵢ, rel_ok, nb, lane, s, H², δ_ov, use_clip,
                            Pairs, Density, Velocity, ParticleType, SimParticles, WallCellStart, WallRowMask, CellID, grid,
                            SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                            Val(FlagKernel), Val(FlagShift), Val(K), Val(Radial), Val(ScalarSPS), Val(FrozenParticles),
                            Val(FuseReferenceForces), Val(ShortRowBitWalk),
                            boundary_data, InvDensity, Pressure, interaction_mass, ρ₀⁻¹, cleaning, pair_signal, corrector_output,
                            vel_rho, cell_overflow, periodicity, periodic_bounds, pair_order, boundary_visc_factor,
                            predictor_output, δvᵢ, inv_W_dx, cp_apply, cp_act_i, cp_li, true, cp_dvi, cp_mi)
                end
            end
        end
        g_wl_as = lanes_allreduce(g_wl_as, Val(K))
        a_wl_p_as = lanes_allreduce(a_wl_p_as, Val(K))
        gw2_as = dot(g_wl_as, g_wl_as)
        aw_g_as = dot(a_wl_p_as, g_wl_as)
        has_wall_as = (gw2_as > zero(T)) && (aw_g_as > zero(T))
    end

    @inbounds if valid
        source_i = target_indices === nothing ? i : target_indices[i]
        if !FrozenParticles || ParticleType[source_i] != Frozen
            # Pure Fluid target: `typeᵢ == Fluid`, `MLᵢ == 1`, `forces == true`, `slotᵢ == 0`.
            pᵢ   = load_pair_point(Pairs, source_i)
            vᵢ, ρᵢ, Pᵢ = load_neighbor_vel_rho_p(vel_rho, Velocity, Density, Pressure, source_i,
                Fluid, c₀, ρ₀, nothing, ρ₀⁻¹, BackgroundPressure)
            δvᵢ = ShiftVelocity !== nothing ? ShiftVelocity[source_i] : nothing
            grad_ρᵢ = DensityGradient !== nothing ? DensityGradient[source_i] : nothing
            inv_W_dx = (is_consistent_shifting(Val(FlagShift)) && shifting_repulsion(FlagShift) > 0.0) ?
                inv(Wᵢⱼ(SimKernel, SimConstants.dx * SimKernel.h⁻¹)) : zero(T)
            ρᵢ⁻¹ = interaction_inverse_density(InvDensity, source_i, ρᵢ)
            cp_act_i = cp_apply !== nothing ? (cp_apply.all_active isa Val{true} ? true : (cp_apply.active[source_i] != UInt8(0))) : false
            if cp_apply !== nothing && cp_apply.lam_shift !== nothing
                cp_ls_i = cp_apply.lam_shift[source_i]
                cp_li = cp_act_i ? SVector{2, T}(T(cp_ls_i[1]), T(cp_ls_i[2])) : zero(vᵢ)
                cp_dvi = SVector{2, T}(T(cp_ls_i[3]), T(cp_ls_i[4]))
            else
                cp_li = (cp_apply !== nothing && cp_act_i) ? cp_apply.lam[source_i] : zero(vᵢ)
                cp_dvi = (cp_apply !== nothing && cp_apply.shift_vel !== nothing) ? cp_apply.shift_vel[source_i] : zero(vᵢ)
            end
            cp_mi = (cp_apply !== nothing && cp_apply.pmass !== nothing) ? cp_apply.pmass[source_i] : m₀
            if TIC || corrected_pressure_enabled(Val(FlagShift))
                tic_active = true
                tic_P = Pᵢ
                tic_inv_rho = ρᵢ⁻¹
            end
            psi_i = cleaning_psi(cleaning, source_i, Fluid, T)
            c      = pair_cell(pᵢ, CellID, source_i)
            own_lo = FluidCellStart[c] + Int32(1)
            own_hi = FluidCellStart[c + Int32(1)]
            owner_i = pair_order === nothing ? source_i : pair_order.owners[source_i]
            anchor_i = pair_order === nothing ? c : pair_order.cells[source_i]
            relᵢ, lzᵢ = use_clip ? pair_rel_and_lz(pᵢ, c, grid, s) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? GPUCellGrid._rel_finite(relᵢ) : false
            nb = row_neighborhood(grid, c)

            # For SalihBC with K == 1, run the wall pass first (skipped in 1 cycle when
            # WallRowMask[c] == 0) so `has_wall_as` is false for >99% of fluid particles and
            # `a_wl_p_as` dies before entering the Fluid–Fluid loop.
            if use_salih_as && K == 1
                dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate, g_wl_as, a_wl_p_as =
                    _partitioned_fluid_wall_pass(
                        dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate, g_wl_as, a_wl_p_as,
                        source_i, pᵢ, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ, psi_i, c, own_lo, own_hi, owner_i, anchor_i,
                        relᵢ, lzᵢ, rel_ok, nb, lane, s, H², δ_ov, use_clip,
                        Pairs, Density, Velocity, ParticleType, SimParticles, WallCellStart, WallRowMask, CellID, grid,
                        SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                        Val(FlagKernel), Val(FlagShift), Val(K), Val(Radial), Val(ScalarSPS), Val(FrozenParticles),
                        Val(FuseReferenceForces), Val(ShortRowBitWalk),
                        boundary_data, InvDensity, Pressure, interaction_mass, ρ₀⁻¹, cleaning, pair_signal, corrector_output,
                        vel_rho, cell_overflow, periodicity, periodic_bounds, pair_order, boundary_visc_factor,
                        predictor_output, δvᵢ, inv_W_dx, cp_apply, cp_act_i, cp_li, true, cp_dvi, cp_mi)
                gw2_as = dot(g_wl_as, g_wl_as)
                aw_g_as = dot(a_wl_p_as, g_wl_as)
                has_wall_as = (gw2_as > zero(T)) && (aw_g_as > zero(T))
            end

            # Pass 1: Fluid–Fluid pairs only (keeps wall pointers/boundary_data out of live registers).
            if periodicity === nothing
                R_g = reach(grid)
                Rx_g = x_reach(grid)
                n1_g = row_stride_y(grid)
                n12_g = row_stride_z(grid)
                dz_lo_g = D == 3 ? -R_g : Int32(0)
                dz_hi_g = D == 3 ? R_g : Int32(0)
                for dz in dz_lo_g:dz_hi_g
                    δ_dz = δ_ov
                    r_z² = zero(T)
                    ok_dz = rel_ok
                    if use_clip && D == 3
                        δ_dz = load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(is_accepted_gather_overflow(predictor_output)))
                        r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s, SimKernel.H, δ_dz, dz)
                        if ok_dz && r_z² > H²
                            continue
                        end
                    end
                    for dy in -R_g:R_g
                        dx_lo = -Rx_g
                        dx_hi = Rx_g
                        if use_clip
                            dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s, SimKernel.H, H², SimKernel.H⁻¹, δ_dz, dy, r_z², ok_dz)
                            dx_lo > dx_hi && continue
                        end
                        row = CellRow(dy * n1_g + dz * n12_g, dy, dz)
                        b0, b1, row_local_off = row_active_bricks(grid, nb, row, dx_lo, dx_hi)
                        row_has_fluid_bricks(b0, b1) || continue
                        jlo0, jhi0, rc0 = use_clip ?
                            row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(true), Val(1)) :
                            row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false), Val(1))
                        jlo1, jhi1, rc1 = (max_row_piece(grid) > Int32(0) && b1 != Int32(0)) ?
                            (use_clip ?
                                row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(true), Val(1)) :
                                row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false), Val(1))) :
                            (Int32(1), Int32(0), Int32(0))
                        has0 = jlo0 <= jhi0
                        has1 = jlo1 <= jhi1
                        if has0 | has1
                            jlo = has0 ? jlo0 : jlo1
                            jhi = has0 ? jhi0 : jhi1
                            rowcell = has0 ? rc0 : rc1
                            rem_lo = (has0 & has1) ? jlo1 : Int32(1)
                            rem_hi = (has0 & has1) ? jhi1 : Int32(0)
                            walk_bits = ShortRowBitWalk && (max_row_piece(grid) == Int32(0)) && K <= 32 && 32 % K == 0 && jhi - jlo < 32
                            pending = UInt32(0)
                            j = jlo + lane
                            if walk_bits
                                pending = (typemax(UInt32) ÷ ((UInt32(1) << K) - UInt32(1))) << lane
                                j = jlo + Int32(trailing_zeros(pending))
                            elseif j > jhi && rem_lo <= rem_hi
                                j = rem_lo + lane
                                jhi = rem_hi
                                rowcell = rc1
                                rem_hi = Int32(0)
                            end
                            while j <= jhi
                                if j != source_i && (!FrozenParticles || ParticleType[j] != Frozen)
                                    xᵢⱼ  = pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                                    xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                                    if xᵢⱼ² <= H²
                                        if fs_in !== nothing
                                            near_fs |= (@inbounds fs_in[j]) != 0x00
                                        end
                                        dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, inner_diffusion, pair_rate, g_fl_dot_gw, a_fl_dot_gw, dm_dt =
                                            partitioned_fluid_fluid_pair(
                                                dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, inner_diffusion, pair_rate,
                                                source_i, j, xᵢⱼ, xᵢⱼ², ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, psi_i,
                                                Density, Velocity, ParticleType, SimParticles, own_lo, own_hi,
                                                SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                                Val(FlagKernel), Val(FlagShift), Val(Radial), Val(ScalarSPS),
                                                Val(FuseReferenceForces), Val(FastMath), InvDensity, Pressure, ρ₀⁻¹, cleaning,
                                                pair_signal === nothing ? corrector_output : pair_signal,
                                                vel_rho, owner_i, anchor_i, pair_order,
                                                Val(false), Val(false), δvᵢ, ShiftVelocity, inv_W_dx, grad_ρᵢ, DensityGradient,
                                                cp_apply, cp_act_i, cp_li, has_wall_as, g_wl_as, g_fl_dot_gw, a_fl_dot_gw,
                                                interaction_mass, cp_dvi, cp_mi, dm_dt)
                                    end
                                end
                                if walk_bits
                                    pending &= pending - UInt32(1)
                                    j = jlo + Int32(trailing_zeros(pending))
                                else
                                    j += Int32(K)
                                    if j > jhi && rem_lo <= rem_hi
                                        j = rem_lo + lane
                                        jhi = rem_hi
                                        rowcell = rc1
                                        rem_hi = Int32(0)
                                    end
                                end
                            end
                        end
                    end
                end
            else
                for row in neighbor_rows(periodicity, grid, c, s, pair_position(pᵢ), periodic_bounds, source_i)
                    b0, b1, row_local_off = row_active_bricks(grid, nb, row)
                    row_has_fluid_bricks(b0, b1) || continue
                    dx_lo = -x_reach(grid)
                    dx_hi = x_reach(grid)
                    if use_clip
                        dx_lo, dx_hi = spherical_row_xbounds(grid, row, relᵢ, s, SimKernel.H, H², SimKernel.H⁻¹, δ_ov)
                        dx_lo > dx_hi && continue
                    end
                    jlo0, jhi0, rc0 = use_clip ?
                        row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(true), Val(1)) :
                        row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false), Val(1))
                    jlo1, jhi1, rc1 = max_row_piece(grid) > Int32(0) ?
                        (use_clip ?
                            row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(true), Val(1)) :
                            row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false), Val(1))) :
                        (Int32(1), Int32(0), Int32(0))
                    has0 = jlo0 <= jhi0
                    has1 = jlo1 <= jhi1
                    if has0 | has1
                        jlo = has0 ? jlo0 : jlo1
                        jhi = has0 ? jhi0 : jhi1
                        rowcell = has0 ? rc0 : rc1
                        rem_lo = (has0 & has1) ? jlo1 : Int32(1)
                        rem_hi = (has0 & has1) ? jhi1 : Int32(0)
                        walk_bits = ShortRowBitWalk && (max_row_piece(grid) == Int32(0)) && K <= 32 && 32 % K == 0 && jhi - jlo < 32
                        pending = UInt32(0)
                        j = jlo + lane
                        if walk_bits
                            pending = (typemax(UInt32) ÷ ((UInt32(1) << K) - UInt32(1))) << lane
                            j = jlo + Int32(trailing_zeros(pending))
                        elseif j > jhi && rem_lo <= rem_hi
                            j = rem_lo + lane
                            jhi = rem_hi
                            rowcell = rc1
                            rem_hi = Int32(0)
                        end
                        while j <= jhi
                            if j != source_i && (!FrozenParticles || ParticleType[j] != Frozen)
                                xᵢⱼ  = pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                                xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                                if xᵢⱼ² <= H²
                                    if fs_in !== nothing
                                        near_fs |= (@inbounds fs_in[j]) != 0x00
                                    end
                                    dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, inner_diffusion, pair_rate, g_fl_dot_gw, a_fl_dot_gw, dm_dt =
                                        partitioned_fluid_fluid_pair(
                                            dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, inner_diffusion, pair_rate,
                                            source_i, j, xᵢⱼ, xᵢⱼ², ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, psi_i,
                                            Density, Velocity, ParticleType, SimParticles, own_lo, own_hi,
                                            SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                            Val(FlagKernel), Val(FlagShift), Val(Radial), Val(ScalarSPS),
                                            Val(FuseReferenceForces), Val(FastMath), InvDensity, Pressure, ρ₀⁻¹, cleaning,
                                            pair_signal === nothing ? corrector_output : pair_signal,
                                            vel_rho, owner_i, anchor_i, pair_order,
                                            Val(false), Val(false), δvᵢ, ShiftVelocity, inv_W_dx, grad_ρᵢ, DensityGradient,
                                            cp_apply, cp_act_i, cp_li, has_wall_as, g_wl_as, g_fl_dot_gw, a_fl_dot_gw,
                                            interaction_mass, cp_dvi, cp_mi, dm_dt)
                                end
                            end
                            if walk_bits
                                pending &= pending - UInt32(1)
                                j = jlo + Int32(trailing_zeros(pending))
                            else
                                j += Int32(K)
                                if j > jhi && rem_lo <= rem_hi
                                    j = rem_lo + lane
                                    jhi = rem_hi
                                    rowcell = rc1
                                    rem_hi = Int32(0)
                                end
                            end
                        end
                    end
                end
            end

            # Pass 2: Fluid–Wall pairs (skipped here if already executed wall-first for SalihBC).
            if !use_salih_as
                dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate, g_wl_as, a_wl_p_as =
                    _partitioned_fluid_wall_pass(
                        dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate, g_wl_as, a_wl_p_as,
                        source_i, pᵢ, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ, psi_i, c, own_lo, own_hi, owner_i, anchor_i,
                        relᵢ, lzᵢ, rel_ok, nb, lane, s, H², δ_ov, use_clip,
                        Pairs, Density, Velocity, ParticleType, SimParticles, WallCellStart, WallRowMask, CellID, grid,
                        SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                        Val(FlagKernel), Val(FlagShift), Val(K), Val(Radial), Val(ScalarSPS), Val(FrozenParticles),
                        Val(FuseReferenceForces), Val(ShortRowBitWalk),
                        boundary_data, InvDensity, Pressure, interaction_mass, ρ₀⁻¹, cleaning, pair_signal, corrector_output,
                        vel_rho, cell_overflow, periodicity, periodic_bounds, pair_order, boundary_visc_factor,
                        predictor_output, δvᵢ, inv_W_dx, cp_apply, cp_act_i, cp_li, false, cp_dvi, cp_mi)
            end
        end
    end

    if K > 1
        if cleaning !== nothing
            divergence_sum = lanes_sum(divergence_sum, Val(K))
        end
        if SimDensityDiffusion isa AbstractFourtakasDiffusion
            inner_diffusion = lanes_sum(inner_diffusion, Val(K))
            diffusion_blocked = lanes_sum(diffusion_blocked ? one(T) : zero(T), Val(K)) > zero(T)
        end
        dρdt = lanes_sum(dρdt, Val(K))
        acc  = lanes_sum(acc, Val(K))
        if cp_apply !== nothing && cp_apply.use_ale isa Val{:conservative_ale}
            dm_dt = lanes_sum(dm_dt, Val(K))
        end
        if FlagKernel
            Wsum  = lanes_sum(Wsum, Val(K))
            ∇Wsum = lanes_sum(∇Wsum, Val(K))
        end
        if FlagShift !== false || TIC
            ∇C = lanes_sum(∇C, Val(K))
        end
        if FlagShift === true
            ∇r = lanes_sum(∇r, Val(K))
        end
        if fs_in !== nothing
            near_fs = lanes_sum(near_fs ? Int32(1) : Int32(0), Val(K)) > Int32(0)
        end
        if use_salih_as
            g_fl_dot_gw = lanes_sum(g_fl_dot_gw, Val(K))
            a_fl_dot_gw = lanes_sum(a_fl_dot_gw, Val(K))
        end
    end

    pred_ov = zero(T)
    corr_v2 = zero(T)
    corr_a2 = zero(T)
    corr_d2 = zero(T)
    corr_ov = zero(T)
    @inbounds if valid & (lane == Int32(0))
        out_i = InplaceTargets ? source_i : i
        type_out = FrozenParticles ? ParticleType[source_i] : Fluid
        in_fs_zone = false
        if fs_out !== nothing && type_out == Fluid && (∇C isa _FreeSurfaceShiftAcc)
            is_fs = _sym_trace(∇C.B) < (D == 2 ? T(1.7) : T(2.75))
            fs_out[out_i] = UInt8(is_fs)
            in_fs_zone = is_fs | near_fs
        end
        if use_salih_as && has_wall_as && type_out == Fluid
            acc += salih_anti_stick_accel_proj(aw_g_as, a_fl_dot_gw, g_fl_dot_gw, gw2_as, g_wl_as)
        end
        acc = _finish_pressure(acc, ∇C, tic_active, tic_P, tic_inv_rho, Val(FlagShift), Val(TIC), boundary_data, SimKernel.h, in_fs_zone)
        if cleaning !== nothing
            density_i = Density[source_i]
            pressure_i = EquationOfStateGamma7(density_i, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            cleaning_derivative!(cleaning, out_i, type_out, divergence_sum, pressure_i, density_i, c₀, SimKernel.h)
            predictor_output === nothing || cleaning_predict!(cleaning, out_i, type_out, step_dt(step))
        end
        if SimDensityDiffusion isa AbstractFourtakasDiffusion && !diffusion_blocked
            dρdt += inner_diffusion
        end
        if _flag_bool(include_gravity)
            acc += ConstructGravitySVector(acc, SimConstants.g * GravityFactorValue(T, type_out))
        end
        if cp_apply !== nothing && cp_apply.dm_dt !== nothing
            cp_apply.dm_dt[out_i] = dm_dt
        end
        if cp_apply !== nothing && cp_apply.volume_rate !== nothing
            dρdt += cp_apply.volume_rate[1]
        end
        known_dm = (cp_apply !== nothing && cp_apply.use_ale isa Val{:conservative_ale}) ? dm_dt : nothing
        grad_c = (FlagShift !== false) ? _finalize_shift_grad(∇C, Val(FlagShift), in_fs_zone) : nothing
        acc, pred_ov = predict_after_gather_overflow!(predictor_output, out_i, acc, dρdt, step, SimConstants, FrozenParticles ? nothing : Val(Fluid), nothing, nothing, nothing, grad_c, known_dm)
        if corrector_output !== nothing
            acc, corr_v2, corr_a2, corr_d2, corr_ov = correct_after_gather!(
                corrector_output, out_i, acc, dρdt, step, SimKernel, SimConstants, FrozenParticles ? nothing : Val(Fluid), nothing, nothing, nothing, grad_c, known_dm)
            store_corrector_acc_rate!(Acceleration, dρdtI, out_i, acc, dρdt, corrector_output.store_rate)
        elseif predictor_stores_acc(predictor_output)
            store_acc_rate!(Acceleration, dρdtI, out_i, acc, dρdt)
        end
        if FlagKernel
            Kernel[out_i]         = Wsum
            KernelGradient[out_i] = ∇Wsum
        end
        if FlagShift !== false && !(is_consistent_shifting(Val(FlagShift)) && (predictor_output !== nothing || corrector_output !== nothing))
            ∇Cᵢ[out_i] = grad_c
        end
        if FlagShift === true
            ∇◌rᵢ[out_i] = ∇r
        end
    end
    block_update_cell_overflow!(predictor_cell_overflow(predictor_output), pred_ov, Int32(2))
    store_corrector_block_stats!(corrector_output, corr_v2, corr_a2, corr_d2, pair_rate, corr_ov, nothing)
    store_pair_signal!(pair_signal, pair_rate)
    return nothing
end

function partitioned_wall_interaction_kernel!(dρdtI, Acceleration, Kernel, KernelGradient, ∇Cᵢ, ∇◌rᵢ,
                                              Pairs, Position, Density,
                                              Velocity::AbstractVector{SVector{D, T}}, ParticleType, SimParticles,
                                              FluidCellStart, WallCellStart, n_fluid_dev, CellID, gridarg, step,
                                              SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                              ::Val{FlagKernel}, ::Val{FlagShift}, ::Val{BoundaryForces}, ::Val{K},
                                              boundary_data, InvDensity, Pressure, n::Int32,
                                              ::Val{Radial}, ::Val{ScalarSPS}, ::Val{FrozenParticles}, include_gravity,
                                              interaction_mass, ρ₀⁻¹, predictor_output, ::Val{FuseReferenceForces},
                                              cleaning, pair_signal, pair_block_offset,
                                              ::Val{SkipWallWall},
                                              vel_rho = nothing, cell_overflow = nothing,
                                              ::Val{SphClip} = Val(false),
                                              periodicity = nothing, periodic_bounds = nothing,
                                              target_indices = nothing, pair_order = nothing,
                                              boundary_visc_factor::T = SimViscosity isa ArtificialViscosityLike ? T(SimViscosity.boundary_factor) : one(T),
                                              ::Val{NativeRigid} = Val(false),
                                              corrector_output = nothing,
                                              ::Val{InplaceTargets} = Val(false)) where {D, T, FlagKernel, FlagShift, BoundaryForces, K, Radial, ScalarSPS, FrozenParticles, FuseReferenceForces, SkipWallWall, SphClip, NativeRigid, InplaceTargets}
    step_active(step) || return nothing
    grid = load_grid(gridarg)
    t    = thread_index()
    if predictor_output !== nothing && t == Int32(1)
        signal = get(predictor_output, :reset_signal, nothing)
        signal === nothing || (@inbounds signal[1] = zero(eltype(signal)))
    end
    w    = (t - Int32(1)) ÷ Int32(K) + Int32(1)
    lane = (t - Int32(1)) % Int32(K)
    if InplaceTargets && target_indices !== nothing
        i = w
        valid = w <= Int32(length(target_indices))
    else
        n    = step_particle_count(step, n)
        nf   = @inbounds n_fluid_dev[1]
        i    = nf + w
        valid = i <= n
    end

    (; m₀, c₀, ρ₀, BackgroundPressure) = SimConstants
    (; h⁻¹, H²) = SimKernel
    s = cell_size(grid, SimKernel.H)
    use_clip = SphClip && periodicity === nothing && cell_overflow !== nothing
    δ_ov = use_clip ? (is_accepted_gather_overflow(predictor_output) ?
        load_cell_overflow_accepted(cell_overflow, T) :
        load_cell_overflow(cell_overflow, T)) : zero(T)

    dρdt = zero(T)
    divergence_sum = zero(T)
    diffusion_blocked = false
    pair_rate = zero(T)
    acc   = zero(SVector{D, T})
    Wsum  = zero(T)
    ∇Wsum = zero(SVector{D, T})
    ∇C    = zero(SVector{D, T})
    ∇r    = zero(T)
    source_i = i

    @inbounds if valid
        source_i = target_indices === nothing ? i : target_indices[i]
        typeᵢ = ParticleType[source_i]
        slotᵢ = boundary_slot(boundary_data, ParticleType, source_i)
        # Under ClonedPressureBoundary (UpdatedMDBC / DBCPlus) with
        # BoundaryForces = false, Fixed wall densities are overwritten before
        # every gather, Fixed walls do not move, and Fixed–Fluid pair signals
        # are already accumulated symmetrically by the fluid kernel.
        skip_cloned_fixed = boundary_data !== nothing && !BoundaryForces &&
            !FlagKernel && (FlagShift === false || is_concentration_shifting(Val(FlagShift))) &&
            cleaning === nothing && typeᵢ == Fixed
        if (!FrozenParticles || typeᵢ != Frozen) && !skip_cloned_fixed && boundary_enabled(boundary_data, slotᵢ)
            pᵢ = load_pair_point(Pairs, source_i)
            Pᵢ_packed = zero(T)
            if vel_rho isa AbstractVector{VelRhoP{2, Float32}} && boundary_data === nothing
                vrᵢ = load_vel_rho(vel_rho, source_i)
                vᵢ, ρᵢ, Pᵢ_packed = vrᵢ.vel, vrᵢ.rho, vrᵢ.p
                viscous_vᵢ = vᵢ
            elseif vel_rho !== nothing && boundary_data === nothing
                vᵢ, ρᵢ = load_neighbor_vel_rho(vel_rho, Velocity, Density, source_i)
                viscous_vᵢ = vᵢ
            else
                vᵢ = boundary_velocity(boundary_data, Velocity, ParticleType, source_i, slotᵢ)
                viscous_vᵢ = boundary_viscous_velocity(boundary_data, Velocity, ParticleType, source_i, slotᵢ)
                ρᵢ = Density[source_i]
            end
            c = pair_cell(pᵢ, CellID, source_i)
            relᵢ = use_clip ? pair_rel(pᵢ, c, grid, s) : zero(SVector{D, T})
            nb = row_neighborhood(grid, c)

            if SkipWallWall
                # Fast wall-fluid-only continuity path (zero wall-wall visits).
                for row in neighbor_rows(periodicity, grid, c, s, pair_position(pᵢ), periodic_bounds, source_i)
                    b0, b1, row_local_off = row_active_bricks(grid, nb, row)
                    row_has_fluid_bricks(b0, b1) || continue
                    dx_lo = -x_reach(grid)
                    dx_hi = x_reach(grid)
                    if use_clip
                        dx_lo, dx_hi = spherical_row_xbounds(grid, row, relᵢ, s, SimKernel.H, H², SimKernel.H⁻¹, δ_ov)
                        dx_lo > dx_hi && continue
                    end
                    jlo0, jhi0, rc0 = use_clip ?
                        row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(true), Val(1)) :
                        row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false), Val(1))
                    jlo1, jhi1, rc1 = max_row_piece(grid) > Int32(0) ?
                        (use_clip ?
                            row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(true), Val(1)) :
                            row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false), Val(1))) :
                        (Int32(1), Int32(0), Int32(0))
                    has0 = jlo0 <= jhi0
                    has1 = jlo1 <= jhi1
                    if has0 | has1
                        j = (has0 ? jlo0 : jlo1) + lane
                        jhi = has0 ? jhi0 : jhi1
                        rowcell = has0 ? rc0 : rc1
                        rem_lo = (has0 & has1) ? jlo1 : Int32(1)
                        rem_hi = (has0 & has1) ? jhi1 : Int32(0)
                        if j > jhi && rem_lo <= rem_hi
                            j = rem_lo + lane
                            jhi = rem_hi
                            rowcell = rc1
                            rem_hi = Int32(0)
                        end
                        while j <= jhi
                            if !FrozenParticles || ParticleType[j] != Frozen
                                xᵢⱼ  = pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                                xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                                if xᵢⱼ² <= H²
                                    dᵢⱼ = sqrt(xᵢⱼ²)
                                    q   = dᵢⱼ * h⁻¹
                                    vⱼ, ρⱼ = load_neighbor_vel_rho(vel_rho, Velocity, Density, j)
                                    ρⱼ⁻¹ = interaction_inverse_density(InvDensity, j, ρⱼ)
                                    vᵢⱼ = vᵢ - vⱼ
                                    radial_grad_w = (Radial || FuseReferenceForces) && SPHKernels.has_radial_gradient(SimKernel)
                                    v_dot_x_w = (pair_signal !== nothing || corrector_output !== nothing || radial_grad_w) ? dot(vᵢⱼ, xᵢⱼ) : zero(T)
                                    if pair_signal !== nothing || corrector_output !== nothing
                                        pair_rate = max(pair_rate, v_dot_x_w / (xᵢⱼ² + SimKernel.η²))
                                    end
                                    if radial_grad_w
                                        radial_factor = SPHKernels.radial_gradient_factor(SimKernel, q, dᵢⱼ)
                                        dρdt += ρᵢ * (m₀ * ρⱼ⁻¹) * (radial_factor * v_dot_x_w)
                                    else
                                        ∇ᵢWᵢⱼ = ∇Wᵢⱼ(SimKernel, q, xᵢⱼ, dᵢⱼ)
                                        dρdt += ρᵢ * (m₀ * ρⱼ⁻¹) * dot(vᵢⱼ, ∇ᵢWᵢⱼ)
                                    end
                                end
                            end
                            j += Int32(K)
                            if j > jhi && rem_lo <= rem_hi
                                j = rem_lo + lane
                                jhi = rem_hi
                                rowcell = rc1
                                rem_hi = Int32(0)
                            end
                        end
                    end
                end
            else
                # Full wall target (BoundaryForces, Floating, FlagKernel, FlagShift, or moving walls):
                # pass 0 scans FluidCellStart, pass 1 scans WallStart (one shared loop body).
                WallStart = resolve_wall_cell_start(WallCellStart, grid)
                offsets = contact_offsets(boundary_data)
                ρᵢ⁻¹ = interaction_inverse_density(InvDensity, source_i, ρᵢ)
                wallᵢ = is_wall(typeᵢ)
                MLᵢ = MotionLimiterValue(T, typeᵢ)
                forces = BoundaryForces | (MLᵢ != zero(T)) | (typeᵢ == Floating)
                Pᵢ = forces ? ((vel_rho isa AbstractVector{VelRhoP{2, Float32}} && boundary_data === nothing) ?
                    Pᵢ_packed : interaction_pressure(Pressure, source_i, ρᵢ, typeᵢ, c₀, ρ₀, boundary_data, ρ₀⁻¹, BackgroundPressure)) : zero(T)
                psi_i = cleaning_psi(cleaning, source_i, typeᵢ, T)
                own_lo = WallStart[c] + Int32(1)
                own_hi = WallStart[c + Int32(1)]
                owner_i = pair_order === nothing ? source_i : pair_order.owners[source_i]
                anchor_i = pair_order === nothing ? c : pair_order.cells[source_i]

                for row in neighbor_rows(periodicity, grid, c, s, pair_position(pᵢ), periodic_bounds, source_i)
                    b0, b1, row_local_off = row_active_bricks(grid, nb, row)
                    (b0 | b1) == Int32(0) && continue
                    dx_lo = -x_reach(grid)
                    dx_hi = x_reach(grid)
                    if use_clip
                        dx_lo, dx_hi = spherical_row_xbounds(grid, row, relᵢ, s, SimKernel.H, H², SimKernel.H⁻¹, δ_ov)
                        dx_lo > dx_hi && continue
                    end
                    skip_salih_wall_pass = !(FlagKernel || FlagShift === true) && salih_anti_stick_enabled(boundary_data)
                    for pass in Int32(0):Int32(1)
                        is_fluid_pass = pass == Int32(0)
                        (NativeRigid || skip_salih_wall_pass) && !is_fluid_pass && continue
                        (is_fluid_pass ? row_has_fluid_bricks(b0, b1) : row_has_wall_bricks(b0, b1)) || continue
                        jlo0, jhi0, rc0 = if use_clip
                            is_fluid_pass ?
                                row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(true), Val(1)) :
                                row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(true), Val(2))
                        else
                            is_fluid_pass ?
                                row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false), Val(1)) :
                                row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false), Val(2))
                        end
                        jlo1, jhi1, rc1 = if max_row_piece(grid) > Int32(0)
                            if use_clip
                                is_fluid_pass ?
                                    row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(true), Val(1)) :
                                    row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(true), Val(2))
                            else
                                is_fluid_pass ?
                                    row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false), Val(1)) :
                                    row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false), Val(2))
                            end
                        else
                            (Int32(1), Int32(0), Int32(0))
                        end
                        if !is_fluid_pass && FrozenParticles
                            wfz = WallStart[Int32(2)] + Int32(1)
                            jlo0 = max(jlo0, wfz)
                            jlo1 = max(jlo1, wfz)
                        end
                        has0 = jlo0 <= jhi0
                        has1 = jlo1 <= jhi1
                        (has0 | has1) || continue
                        j = (has0 ? jlo0 : jlo1) + lane
                        jhi = has0 ? jhi0 : jhi1
                        rowcell = has0 ? rc0 : rc1
                        rem_lo = (has0 & has1) ? jlo1 : Int32(1)
                        rem_hi = (has0 & has1) ? jhi1 : Int32(0)
                        if j > jhi && rem_lo <= rem_hi
                            j = rem_lo + lane
                            jhi = rem_hi
                            rowcell = rc1
                            rem_hi = Int32(0)
                        end
                        while j <= jhi
                            if is_fluid_pass || j != source_i
                                typeⱼ = is_fluid_pass ? (FrozenParticles ? ParticleType[j] : Fluid) : ParticleType[j]
                                if !FrozenParticles || typeⱼ != Frozen
                                    xᵢⱼ  = pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                                    xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                                    if xᵢⱼ² <= H²
                                        slotⱼ = is_fluid_pass ? Int32(0) : boundary_slot(boundary_data, ParticleType, j)
                                        wallⱼ = is_fluid_pass ? false : is_wall(typeⱼ)
                                        skip_solid_pair = !is_fluid_pass && boundary_data !== nothing &&
                                            (typeᵢ == Floating || typeⱼ == Floating)
                                        if boundary_enabled(boundary_data, slotⱼ) && !skip_solid_pair
                                            dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate =
                                                partitioned_general_pair(
                                                    dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate,
                                                    source_i, j, typeᵢ, wallᵢ, MLᵢ, slotᵢ, forces, typeⱼ, wallⱼ, slotⱼ, xᵢⱼ, xᵢⱼ²,
                                                    ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, viscous_vᵢ, psi_i, c, CellID, own_lo, own_hi, !is_fluid_pass,
                                                    Density, Velocity, ParticleType, SimParticles,
                                                    SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                                    Val(FlagKernel), Val(FlagShift), Val(Radial), Val(ScalarSPS),
                                                    Val(FuseReferenceForces), boundary_data, offsets, InvDensity, Pressure,
                                                    interaction_mass, ρ₀⁻¹, cleaning,
                                                    pair_signal === nothing ? corrector_output : pair_signal, vel_rho,
                                                    owner_i, anchor_i, pair_order, boundary_visc_factor)
                                        end
                                    end
                                end
                            end
                            j += Int32(K)
                            if j > jhi && rem_lo <= rem_hi
                                j = rem_lo + lane
                                jhi = rem_hi
                                rowcell = rc1
                                rem_hi = Int32(0)
                            end
                        end
                    end
                end
            end
        end
    end

    if K > 1
        dρdt = lanes_sum(dρdt, Val(K))
        if !SkipWallWall
            acc = lanes_sum(acc, Val(K))
            if FlagKernel
                Wsum  = lanes_sum(Wsum, Val(K))
                ∇Wsum = lanes_sum(∇Wsum, Val(K))
            end
            if FlagShift !== false
                ∇C = lanes_sum(∇C, Val(K))
            end
            if FlagShift === true
                ∇r = lanes_sum(∇r, Val(K))
            end
        end
    end

    pred_ov = zero(T)
    corr_v2 = zero(T)
    corr_a2 = zero(T)
    corr_d2 = zero(T)
    corr_ov = zero(T)
    @inbounds if valid & (lane == Int32(0))
        out_i = InplaceTargets ? source_i : i
        if cleaning !== nothing
            density_i = Density[source_i]
            pressure_i = EquationOfStateGamma7(density_i, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            cleaning_derivative!(cleaning, out_i, ParticleType[source_i], zero(T), pressure_i, density_i, c₀, SimKernel.h)
            predictor_output === nothing || cleaning_predict!(cleaning, out_i, ParticleType[source_i], step_dt(step))
        end
        if _flag_bool(include_gravity)
            acc += ConstructGravitySVector(acc, SimConstants.g * GravityFactorValue(T, ParticleType[source_i]))
        end
        acc, pred_ov = predict_after_gather_overflow!(predictor_output, out_i, acc, dρdt, step, SimConstants)
        if corrector_output !== nothing
            acc, corr_v2, corr_a2, corr_d2, corr_ov = correct_after_gather!(
                corrector_output, out_i, acc, dρdt, step, SimKernel, SimConstants)
            store_corrector_acc_rate!(Acceleration, dρdtI, out_i, acc, dρdt, corrector_output.store_rate)
        elseif predictor_stores_acc(predictor_output)
            store_acc_rate!(Acceleration, dρdtI, out_i, acc, dρdt)
        end
        if FlagKernel
            Kernel[out_i]         = Wsum
            KernelGradient[out_i] = ∇Wsum
        end
        if FlagShift !== false
            ∇Cᵢ[out_i] = ∇C
        end
        if FlagShift === true
            ∇◌rᵢ[out_i] = ∇r
        end
    end
    block_update_cell_overflow!(predictor_cell_overflow(predictor_output), pred_ov, Int32(2))
    store_corrector_block_stats!(corrector_output, corr_v2, corr_a2, corr_d2, pair_rate, corr_ov, pair_block_offset)
    store_pair_signal!(pair_signal, pair_rate, pair_block_offset)
    return nothing
end

@inline stationary_wall_predict!(::Nothing, i, rate, step, constants, ::Val{FrozenParticles}) where {FrozenParticles} = nothing
@inline predictor_stores_acc(::Nothing) = true
@inline predictor_stores_acc(out) = !(get(out, :store_acc, Val(true)) isa Val{false})
@inline is_accepted_gather_overflow(::Nothing) = false
@inline is_accepted_gather_overflow(out) = !(get(out, :rk4_stage, nothing) isa Union{Val{2}, Val{3}})

@inline function stationary_wall_predict!(out, i, rate_in, step, constants, ::Val{FrozenParticles}) where {FrozenParticles}
    T = eltype(out.source_density)
    rate = convert(T, rate_in)
    (; ρ₀, c₀, BackgroundPressure) = constants
    ρ₀⁻¹ = inv(ρ₀)
    rk4_stage = get(out, :rk4_stage, nothing)
    @inbounds begin
        if FrozenParticles && out.types[i] == Frozen
            if rk4_stage isa Val{1}
                out.rho_sum[i] = zero(T)
            end
            ρ = out.source_vel_rho !== nothing ? load_vel_rho(out.source_vel_rho, i).rho : out.source_density[i]
            if out.vel_rho isa AbstractVector{VelRhoP{2, Float32}}
                store_vel_rho_state!(out.vel_rho, i, zero(eltype(out.velocity)), ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            else
                out.density[i] = ρ
            end
            store_inverse_density!(out.inverse_density, i, ρ)
            store_pressure!(out.pressure, i, EquationOfStateGamma7(ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure))
            return nothing
        end
        ρ_old = out.source_vel_rho !== nothing ? load_vel_rho(out.source_vel_rho, i).rho : out.source_density[i]
        dt = step_dt(step)
        if rk4_stage isa Val{1}
            out.rho_sum[i] = (one(T) / T(6)) * rate
            α_dt = dt / T(2)
        elseif rk4_stage isa Val{2}
            out.rho_sum[i] += (one(T) / T(3)) * rate
            α_dt = dt / T(2)
        elseif rk4_stage isa Val{3}
            out.rho_sum[i] += (one(T) / T(3)) * rate
            α_dt = dt
        else
            α_dt = dt / T(2)
        end
        ρ = limit_density(ρ_old + rate * α_dt, ρ₀, zero(T))
        if out.vel_rho isa AbstractVector{VelRhoP{2, Float32}}
            store_vel_rho_state!(out.vel_rho, i, zero(eltype(out.velocity)), ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
        else
            out.density[i] = ρ
        end
        if !(out.reuse_predictors isa Val{true})
            store_vec!(out.position, i, load_vec(out.source_position, i))
            if !(out.vel_rho isa AbstractVector{VelRhoP{2, Float32}})
                store_vec!(out.velocity, i, zero(eltype(out.velocity)))
            end
        end
        if out.pos_cells !== nothing
            store_pos_cell!(out.pos_cells, i, load_vec(out.source_position, i), out.cell_ids, out.grid, out.H)
        end
        store_inverse_density!(out.inverse_density, i, ρ)
        store_pressure!(out.pressure, i, EquationOfStateGamma7(ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure))
    end
    return nothing
end

@inline stationary_wall_correct!(::Nothing, i, rate, step, constants, ::Val{FrozenParticles}) where {FrozenParticles} = nothing
@inline function stationary_wall_correct!(out, i, rate_in, step, constants, ::Val{FrozenParticles}) where {FrozenParticles}
    T = eltype(out.density)
    rate = convert(T, rate_in)
    dt = step_dt(step)
    (; ρ₀, c₀, BackgroundPressure) = constants
    ρ₀⁻¹ = inv(ρ₀)
    @inbounds begin
        if FrozenParticles && out.types[i] == Frozen
            ρ = out.vel_rho !== nothing ? load_vel_rho(out.vel_rho, i).rho : out.density[i]
            store_inverse_density!(out.next_inverse_density, i, ρ)
            if out.next_pressure !== nothing
                store_pressure!(out.next_pressure, i, EquationOfStateGamma7(ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure))
            end
            return nothing
        end
        ρ_old = out.vel_rho !== nothing ? load_vel_rho(out.vel_rho, i).rho : out.density[i]
        if get(out, :rk4_final, Val(false)) isa Val{true}
            r_avg = out.rho_sum[i] + (one(T) / T(6)) * rate
            ρ = limit_density(ρ_old + dt * r_avg, ρ₀, zero(T))
        else
            ρ_half = out.vel_rho_half !== nothing ? load_vel_rho(out.vel_rho_half, i).rho : out.density_half[i]
            epsi = -divide_by_density(rate, out.inverse_density, i, ρ_half) * dt
            ρ = limit_density(ρ_old * ((T(2) - epsi) / (T(2) + epsi)), ρ₀, zero(T))
        end
        if out.vel_rho isa AbstractVector{VelRhoP{2, Float32}}
            store_vel_rho_state!(out.vel_rho, i, zero(eltype(out.velocity)), ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
        else
            out.density[i] = ρ
        end
        store_inverse_density!(out.next_inverse_density, i, ρ)
        if out.next_pressure !== nothing
            store_pressure!(out.next_pressure, i, EquationOfStateGamma7(ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure))
        end
    end
    return nothing
end

# Single-kernel Fluid/Wall specialized dispatch for partitioned stationary walls
# with `GPUBoundaryForces = false`: blocks `1:fluid_blocks` execute pure-Fluid
# targets (compile-time `forces = true`, skipping wall-empty cells/rows via the
# per-cell `WallRowMask` on dense 2D/3D grids or brick bits on sparse 3D grids),
# while blocks `fluid_blocks+1 : fluid_blocks+wall_blocks` execute stationary
# wall targets scanning only `FluidCellStart` (zero Wall–Wall pairs, zero
# momentum ALU, zero wall block reduction). Eliminates dual-stream fork/join
# overhead while keeping homogeneous Fluid and Wall warps.
function unified_partitioned_interaction_kernel!(
        dρdtI, Acceleration, ∇Cᵢ,
        Pairs, Position, Density,
        Velocity::AbstractVector{SVector{D, T}}, ParticleType, SimParticles,
        FluidCellStart, WallCellStart, WallRowMask, n_fluid_dev, CellID, gridarg, step,
        SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
        ::Val{FlagShift}, ::Val{K}, InvDensity, Pressure, n::Int32, fluid_blocks::Int32,
        ::Val{Radial}, ::Val{ScalarSPS}, ::Val{FrozenParticles}, include_gravity,
        interaction_mass, ρ₀⁻¹, predictor_output, ::Val{FuseReferenceForces},
        pair_signal, ::Val{ShortRowBitWalk},
        vel_rho = nothing, cell_overflow = nothing,
        ::Val{SphClip} = Val(false), ::Val{FastMath} = Val(false),
        boundary_visc_factor::T = SimViscosity isa ArtificialViscosityLike ? T(SimViscosity.boundary_factor) : one(T),
        corrector_output = nothing,
        ::Val{TIC} = Val(false),
        ShiftVelocity = nothing,
        DensityGradient = nothing,
        FreeSurfaceMasks = nothing,
        fluid_targets = nothing,
        wall_targets = nothing) where {D, T, FlagShift, K, Radial, ScalarSPS, FrozenParticles, FuseReferenceForces, ShortRowBitWalk, SphClip, FastMath, TIC}
    step_active(step) || return nothing
    grid = load_grid(gridarg)
    bid = blockIdx().x
    tid = threadIdx().x
    nf = (fluid_targets === nothing || wall_targets === nothing) ? (@inbounds n_fluid_dev[1]) : Int32(0)

    (; m₀, c₀, ρ₀, BackgroundPressure) = SimConstants
    (; H², h⁻¹) = SimKernel
    s = cell_size(grid, SimKernel.H)
    use_clip = SphClip && cell_overflow !== nothing
    δ_ov = (use_clip && D != 3) ? (is_accepted_gather_overflow(predictor_output) ?
        load_cell_overflow_accepted(cell_overflow, T) :
        load_cell_overflow(cell_overflow, T)) : zero(T)

    if bid <= fluid_blocks
        if predictor_output !== nothing && bid == Int32(1) && tid == Int32(1)
            signal = get(predictor_output, :reset_signal, nothing)
            signal === nothing || (@inbounds signal[1] = zero(eltype(signal)))
        end
        t = (bid - Int32(1)) * blockDim().x + tid
        idx = (t - Int32(1)) ÷ Int32(K) + Int32(1)
        lane = (t - Int32(1)) % Int32(K)
        if fluid_targets === nothing
            i = idx
            valid = i <= nf
        else
            valid = idx <= Int32(length(fluid_targets))
            i = valid ? (@inbounds fluid_targets[idx]) : Int32(1)
        end

        dρdt = zero(T)
        inner_diffusion = zero(T)
        diffusion_blocked = false
        pair_rate = zero(T)
        # In 2D, carry `acc` as two scalar floats instead of an 8-byte `SVector{2, Float32}`
        # PHI so LLVM keeps them in native f32 registers without i64 pack/unpack per pair.
        acc_x = zero(T)
        acc_y = zero(T)
        acc = zero(SVector{D, T})
        ∇C = _init_shift_acc(Val(D), T, Val(FlagShift), Val(TIC))
        tic_active = false
        tic_P = zero(T)
        tic_inv_rho = zero(T)
        fs_in = FreeSurfaceMasks === nothing ? nothing : FreeSurfaceMasks[1]
        fs_out = FreeSurfaceMasks === nothing ? nothing : FreeSurfaceMasks[2]
        near_fs = false
        hoist_alpha_grad = (FlagShift === false) && !TIC && (SimKernel isa SPHKernelInstance{<:WendlandC2}) &&
            (Radial || (FuseReferenceForces && !(SimViscosity isa ZeroViscosity))) &&
            (SimViscosity isa Union{ZeroViscosity, ArtificialViscosityLike, LaminarLike}) &&
            (SimDensityDiffusion isa Union{ZeroDensityDiffusion, ZeroGravityLinearDensityDiffusion, LinearDensityDiffusion, AbstractFourtakasDiffusion, AbstractComplexDiffusion, AntuonoDensityDiffusion})
        hoist_m0 = (D == 2) && hoist_alpha_grad && interaction_mass === nothing &&
            (SimDensityDiffusion isa Union{ZeroDensityDiffusion, ZeroGravityLinearDensityDiffusion, LinearDensityDiffusion, AntuonoDensityDiffusion})
        # In 2D, `unified_partitioned_interaction_kernel!` sits well below the
        # 48-register Ampere bucket, so keeping the already-loaded target state
        # alive across `lanes_sum` avoids reloading (Position, Velocity, Density,
        # CellID, grid) in the fused predictor/corrector epilogue. In 3D, keep
        # live ranges tight so `R=2 + SphClip` stays below the 64-register cliff.
        # Keep target state alive across `lanes_sum` only for lean 2D no-shift/no-TIC
        # gathers; `_FreeSurfaceShiftAcc` (ConsistentShifting / TIC) already carries
        # its own B-matrix and gradient accumulators and must keep live ranges tight.
        reuse_epilogue_state = (D == 2) && (FlagShift === false) && !TIC
        pᵢ_pos = zero(SVector{D, T})
        vᵢ_saved = zero(SVector{D, T})
        ρᵢ_saved = zero(T)
        c_saved = Int32(1)

        @inbounds if valid && (!FrozenParticles || ParticleType[i] != Frozen)
            pᵢ = load_pair_point(Pairs, i)
            vᵢ, ρᵢ, Pᵢ = load_neighbor_vel_rho_p(vel_rho, Velocity, Density, Pressure, i,
                Fluid, c₀, ρ₀, nothing, ρ₀⁻¹, BackgroundPressure)
            δvᵢ = ShiftVelocity !== nothing ? ShiftVelocity[i] : nothing
            grad_ρᵢ = DensityGradient !== nothing ? DensityGradient[i] : nothing
            inv_W_dx = (is_consistent_shifting(Val(FlagShift)) && shifting_repulsion(FlagShift) > 0.0) ?
                inv(Wᵢⱼ(SimKernel, SimConstants.dx * SimKernel.h⁻¹)) : zero(T)
            ρᵢ⁻¹ = interaction_inverse_density(InvDensity, i, ρᵢ)
            if TIC || corrected_pressure_enabled(Val(FlagShift))
                tic_active = true
                tic_P = Pᵢ
                tic_inv_rho = ρᵢ⁻¹
            end
            c = pair_cell(pᵢ, CellID, i)
            if reuse_epilogue_state
                if Pairs === Position
                    pᵢ_pos = pᵢ
                end
                vᵢ_saved = vᵢ
                ρᵢ_saved = ρᵢ
                c_saved = c
            end
            own_lo = FluidCellStart[c] + Int32(1)
            own_hi = FluidCellStart[c + Int32(1)]
            relᵢ, lzᵢ = use_clip ? pair_rel_and_lz(pᵢ, c, grid, s) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? GPUCellGrid._rel_finite(relᵢ) : false
            nb = row_neighborhood(grid, c)

            # Pass 1: Fluid–Fluid pairs only (hoisted dz-plane pruning + localized z-slab overflow in 3D).
            R_g = reach(grid)
            Rx_g = x_reach(grid)
            n1_g = row_stride_y(grid)
            n12_g = row_stride_z(grid)
            dz_lo_g = D == 3 ? -R_g : Int32(0)
            dz_hi_g = D == 3 ? R_g : Int32(0)
            for dz in dz_lo_g:dz_hi_g
                δ_dz = δ_ov
                r_z² = zero(T)
                ok_dz = rel_ok
                if use_clip && D == 3
                    δ_dz = load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(is_accepted_gather_overflow(predictor_output)))
                    r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s, SimKernel.H, δ_dz, dz)
                    if ok_dz && r_z² > H²
                        continue
                    end
                end
                for dy in -R_g:R_g
                    dx_lo = -Rx_g
                    dx_hi = Rx_g
                    if use_clip
                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s, SimKernel.H, H², SimKernel.H⁻¹, δ_dz, dy, r_z², ok_dz)
                        dx_lo > dx_hi && continue
                    end
                    row = CellRow(dy * n1_g + dz * n12_g, dy, dz)
                    b0, b1, row_local_off = row_active_bricks(grid, nb, row, dx_lo, dx_hi)
                    row_has_fluid_bricks(b0, b1) || continue
                    jlo0, jhi0, rc0 = use_clip ?
                        row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(true), Val(1)) :
                        row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false), Val(1))
                    jlo1, jhi1, rc1 = (max_row_piece(grid) > Int32(0) && b1 != Int32(0)) ?
                        (use_clip ?
                            row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(true), Val(1)) :
                            row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false), Val(1))) :
                        (Int32(1), Int32(0), Int32(0))
                    has0 = jlo0 <= jhi0
                    has1 = jlo1 <= jhi1
                    if has0 | has1
                        jlo = has0 ? jlo0 : jlo1
                        jhi = has0 ? jhi0 : jhi1
                        rowcell = has0 ? rc0 : rc1
                        rem_lo = (has0 & has1) ? jlo1 : Int32(1)
                        rem_hi = (has0 & has1) ? jhi1 : Int32(0)
                        walk_bits = ShortRowBitWalk && (max_row_piece(grid) == Int32(0)) && K <= 32 && 32 % K == 0 && jhi - jlo < 32
                        pending = UInt32(0)
                        j = jlo + lane
                        if walk_bits
                            pending = (typemax(UInt32) ÷ ((UInt32(1) << K) - UInt32(1))) << lane
                            j = jlo + Int32(trailing_zeros(pending))
                        elseif j > jhi && rem_lo <= rem_hi
                            j = rem_lo + lane
                            jhi = rem_hi
                            rowcell = rc1
                            rem_hi = Int32(0)
                        end
                        prefetch2 = (D == 2) && !ShortRowBitWalk && !FrozenParticles &&
                            (max_row_piece(grid) == Int32(0)) && (FlagShift === false) && !TIC
                        if prefetch2
                            while j + Int32(K) <= jhi
                                j1 = j
                                j2 = j + Int32(K)
                                x1 = pair_vector(Pairs, pᵢ, j1, rowcell, row, s)
                                x2 = pair_vector(Pairs, pᵢ, j2, rowcell, row, s)
                                r2_1 = dot(x1, x1)
                                r2_2 = dot(x2, x2)
                                if j1 != i && r2_1 <= H²
                                    if fs_in !== nothing
                                        near_fs |= (@inbounds fs_in[j1]) != 0x00
                                    end
                                    dρdt, Δacc, _, _, ∇C, _, _, inner_diffusion, pair_rate =
                                        partitioned_fluid_fluid_pair(
                                            dρdt, zero(SVector{D, T}), zero(T), zero(SVector{D, T}), ∇C, zero(T), zero(T), inner_diffusion, pair_rate,
                                            i, j1, x1, r2_1, ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, zero(T),
                                            Density, Velocity, ParticleType, SimParticles, own_lo, own_hi,
                                            SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                            Val(false), Val(FlagShift), Val(Radial), Val(ScalarSPS),
                                            Val(FuseReferenceForces), Val(FastMath), InvDensity, Pressure, ρ₀⁻¹, nothing,
                                            pair_signal === nothing ? corrector_output : pair_signal,
                                            vel_rho, i, c, nothing, Val(hoist_alpha_grad), Val(hoist_m0),
                                            δvᵢ, ShiftVelocity, inv_W_dx, grad_ρᵢ, DensityGradient)
                                    acc_x += Δacc[1]
                                    acc_y += Δacc[2]
                                end
                                if j2 != i && r2_2 <= H²
                                    if fs_in !== nothing
                                        near_fs |= (@inbounds fs_in[j2]) != 0x00
                                    end
                                    dρdt, Δacc, _, _, ∇C, _, _, inner_diffusion, pair_rate =
                                        partitioned_fluid_fluid_pair(
                                            dρdt, zero(SVector{D, T}), zero(T), zero(SVector{D, T}), ∇C, zero(T), zero(T), inner_diffusion, pair_rate,
                                            i, j2, x2, r2_2, ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, zero(T),
                                            Density, Velocity, ParticleType, SimParticles, own_lo, own_hi,
                                            SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                            Val(false), Val(FlagShift), Val(Radial), Val(ScalarSPS),
                                            Val(FuseReferenceForces), Val(FastMath), InvDensity, Pressure, ρ₀⁻¹, nothing,
                                            pair_signal === nothing ? corrector_output : pair_signal,
                                            vel_rho, i, c, nothing, Val(hoist_alpha_grad), Val(hoist_m0),
                                            δvᵢ, ShiftVelocity, inv_W_dx, grad_ρᵢ, DensityGradient)
                                    acc_x += Δacc[1]
                                    acc_y += Δacc[2]
                                end
                                j += Int32(2 * K)
                            end
                        end
                        while j <= jhi
                            if j != i && (!FrozenParticles || ParticleType[j] != Frozen)
                                xᵢⱼ = pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                                xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                                if xᵢⱼ² <= H²
                                    if fs_in !== nothing
                                        near_fs |= (@inbounds fs_in[j]) != 0x00
                                    end
                                    dρdt, Δacc, _, _, ∇C, _, _, inner_diffusion, pair_rate =
                                        partitioned_fluid_fluid_pair(
                                            dρdt, zero(SVector{D, T}), zero(T), zero(SVector{D, T}), ∇C, zero(T), zero(T), inner_diffusion, pair_rate,
                                            i, j, xᵢⱼ, xᵢⱼ², ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, zero(T),
                                            Density, Velocity, ParticleType, SimParticles, own_lo, own_hi,
                                            SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                            Val(false), Val(FlagShift), Val(Radial), Val(ScalarSPS),
                                            Val(FuseReferenceForces), Val(FastMath), InvDensity, Pressure, ρ₀⁻¹, nothing,
                                            pair_signal === nothing ? corrector_output : pair_signal,
                                            vel_rho, i, c, nothing, Val(hoist_alpha_grad), Val(hoist_m0),
                                            δvᵢ, ShiftVelocity, inv_W_dx, grad_ρᵢ, DensityGradient)
                                    if D == 2
                                        acc_x += Δacc[1]
                                        acc_y += Δacc[2]
                                    else
                                        acc += Δacc
                                    end
                                end
                            end
                            if walk_bits
                                pending &= pending - UInt32(1)
                                j = jlo + Int32(trailing_zeros(pending))
                            else
                                j += Int32(K)
                                if j > jhi && rem_lo <= rem_hi
                                    j = rem_lo + lane
                                    jhi = rem_hi
                                    rowcell = rc1
                                    rem_hi = Int32(0)
                                end
                            end
                        end
                    end
                end
            end

            # Pass 2: Fluid–Wall pairs, skipped completely when WallRowMask[c] == 0.
            if WallRowMask !== nothing
                wmask = WallRowMask[c]
                if wmask != zero(wmask)
                    WallStart = resolve_wall_cell_start(WallCellStart, grid)
                    wfz = FrozenParticles ? (WallStart[Int32(2)] + Int32(1)) : Int32(1)
                    while wmask != zero(wmask)
                        bit = Int32(trailing_zeros(wmask))
                        wmask &= wmask - one(wmask)
                        row = wall_mask_row(grid, bit)
                        dx_lo = -x_reach(grid)
                        dx_hi = x_reach(grid)
                        if use_clip
                            δ_row = D == 3 ? load_slab_overflow(cell_overflow, lzᵢ + row.dz, T, Val(is_accepted_gather_overflow(predictor_output))) : δ_ov
                            dx_lo, dx_hi = spherical_row_xbounds(grid, row, relᵢ, s, SimKernel.H, H², SimKernel.H⁻¹, δ_row)
                            dx_lo > dx_hi && continue
                        end
                        b0, b1, row_local_off = row_active_bricks(grid, nb, row, dx_lo, dx_hi)
                        row_has_wall_bricks(b0, b1) || continue
                        wlo0, whi0, wrc0 = use_clip ?
                            row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(true), Val(2)) :
                            row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false), Val(2))
                        wlo1, whi1, wrc1 = (max_row_piece(grid) > Int32(0) && b1 != Int32(0)) ?
                            (use_clip ?
                                row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(true), Val(2)) :
                                row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false), Val(2))) :
                            (Int32(1), Int32(0), Int32(0))
                        if FrozenParticles
                            wlo0 = max(wlo0, wfz)
                            wlo1 = max(wlo1, wfz)
                        end
                        whas0 = wlo0 <= whi0
                        whas1 = wlo1 <= whi1
                        if whas0 | whas1
                            wlo = whas0 ? wlo0 : wlo1
                            whi = whas0 ? whi0 : whi1
                            rowcell = whas0 ? wrc0 : wrc1
                            wrem_lo = (whas0 & whas1) ? wlo1 : Int32(1)
                            wrem_hi = (whas0 & whas1) ? whi1 : Int32(0)
                            j = wlo + lane
                            if j > whi && wrem_lo <= wrem_hi
                                j = wrem_lo + lane
                                whi = wrem_hi
                                rowcell = wrc1
                                wrem_hi = Int32(0)
                            end
                            while j <= whi
                                typeⱼ = FrozenParticles ? ParticleType[j] : Fixed
                                if !FrozenParticles || typeⱼ != Frozen
                                    xᵢⱼ = pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                                    xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                                    if xᵢⱼ² <= H²
                                        wallⱼ = true
                                        if SimDensityDiffusion isa AbstractFourtakasDiffusion
                                            diffusion_blocked |= !SimDensityDiffusion.full
                                        end
                                        dρdt, Δacc, _, _, ∇C, _, _, diffusion_blocked, pair_rate =
                                            partitioned_general_pair(
                                                dρdt, zero(SVector{D, T}), zero(T), zero(SVector{D, T}), ∇C, zero(T), zero(T), diffusion_blocked, pair_rate,
                                                i, j, Fluid, false, one(T), Int32(0), true, typeⱼ, wallⱼ, Int32(0), xᵢⱼ, xᵢⱼ²,
                                                ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, vᵢ, zero(T), c, CellID, own_lo, own_hi, false,
                                                Density, Velocity, ParticleType, SimParticles,
                                                SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                                Val(false), Val(FlagShift), Val(Radial), Val(ScalarSPS),
                                                Val(FuseReferenceForces), nothing, nothing, InvDensity, Pressure,
                                                interaction_mass, ρ₀⁻¹, nothing,
                                                pair_signal === nothing ? corrector_output : pair_signal, vel_rho,
                                                i, c, nothing, boundary_visc_factor, Val(true), Val(hoist_alpha_grad), Val(hoist_m0),
                                                δvᵢ, inv_W_dx)
                                        if D == 2
                                            acc_x += Δacc[1]
                                            acc_y += Δacc[2]
                                        else
                                            acc += Δacc
                                        end
                                    end
                                end
                                j += Int32(K)
                                if j > whi && wrem_lo <= wrem_hi
                                    j = wrem_lo + lane
                                    whi = wrem_hi
                                    rowcell = wrc1
                                    wrem_hi = Int32(0)
                                end
                            end
                        end
                    end
                end
            else
                WallStart = resolve_wall_cell_start(WallCellStart, grid)
                for row in neighbor_rows(nothing, grid, c, s, pair_position(pᵢ), nothing, i)
                    b0, b1, row_local_off = row_active_bricks(grid, nb, row)
                    row_has_wall_bricks(b0, b1) || continue
                    dx_lo = -x_reach(grid)
                    dx_hi = x_reach(grid)
                    if use_clip
                        δ_row = D == 3 ? load_slab_overflow(cell_overflow, lzᵢ + row.dz, T, Val(is_accepted_gather_overflow(predictor_output))) : δ_ov
                        dx_lo, dx_hi = spherical_row_xbounds(grid, row, relᵢ, s, SimKernel.H, H², SimKernel.H⁻¹, δ_row)
                        dx_lo > dx_hi && continue
                    end
                    wlo0, whi0, wrc0 = use_clip ?
                        row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(true), Val(2)) :
                        row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false), Val(2))
                    wlo1, whi1, wrc1 = max_row_piece(grid) > Int32(0) ?
                        (use_clip ?
                            row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(true), Val(2)) :
                            row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false), Val(2))) :
                        (Int32(1), Int32(0), Int32(0))
                    if FrozenParticles
                        wfz = WallStart[Int32(2)] + Int32(1)
                        wlo0 = max(wlo0, wfz)
                        wlo1 = max(wlo1, wfz)
                    end
                    whas0 = wlo0 <= whi0
                    whas1 = wlo1 <= whi1
                    if whas0 | whas1
                        wlo = whas0 ? wlo0 : wlo1
                        whi = whas0 ? whi0 : whi1
                        rowcell = whas0 ? wrc0 : wrc1
                        wrem_lo = (whas0 & whas1) ? wlo1 : Int32(1)
                        wrem_hi = (whas0 & whas1) ? whi1 : Int32(0)
                        j = wlo + lane
                        if j > whi && wrem_lo <= wrem_hi
                            j = wrem_lo + lane
                            whi = wrem_hi
                            rowcell = wrc1
                            wrem_hi = Int32(0)
                        end
                        while j <= whi
                            typeⱼ = FrozenParticles ? ParticleType[j] : Fixed
                            if !FrozenParticles || typeⱼ != Frozen
                                xᵢⱼ = pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                                xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                                if xᵢⱼ² <= H²
                                    wallⱼ = true
                                    if SimDensityDiffusion isa AbstractFourtakasDiffusion
                                        diffusion_blocked |= !SimDensityDiffusion.full
                                    end
                                    dρdt, Δacc, _, _, ∇C, _, _, diffusion_blocked, pair_rate =
                                        partitioned_general_pair(
                                            dρdt, zero(SVector{D, T}), zero(T), zero(SVector{D, T}), ∇C, zero(T), zero(T), diffusion_blocked, pair_rate,
                                            i, j, Fluid, false, one(T), Int32(0), true, typeⱼ, wallⱼ, Int32(0), xᵢⱼ, xᵢⱼ²,
                                            ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, vᵢ, zero(T), c, CellID, own_lo, own_hi, false,
                                            Density, Velocity, ParticleType, SimParticles,
                                            SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                            Val(false), Val(FlagShift), Val(Radial), Val(ScalarSPS),
                                            Val(FuseReferenceForces), nothing, nothing, InvDensity, Pressure,
                                            interaction_mass, ρ₀⁻¹, nothing,
                                            pair_signal === nothing ? corrector_output : pair_signal, vel_rho,
                                            i, c, nothing, boundary_visc_factor, Val(true), Val(hoist_alpha_grad), Val(hoist_m0),
                                            δvᵢ, inv_W_dx)
                                    if D == 2
                                        acc_x += Δacc[1]
                                        acc_y += Δacc[2]
                                    else
                                        acc += Δacc
                                    end
                                end
                            end
                            j += Int32(K)
                            if j > whi && wrem_lo <= wrem_hi
                                j = wrem_lo + lane
                                whi = wrem_hi
                                rowcell = wrc1
                                wrem_hi = Int32(0)
                            end
                        end
                    end
                end
            end
        end

        if D == 2
            acc = SVector{D, T}(acc_x, acc_y)
        end

        if K > 1
            if SimDensityDiffusion isa AbstractFourtakasDiffusion
                inner_diffusion = lanes_sum(inner_diffusion, Val(K))
                diffusion_blocked = lanes_sum(diffusion_blocked ? one(T) : zero(T), Val(K)) > zero(T)
            end
            dρdt = lanes_sum(dρdt, Val(K))
            acc = lanes_sum(acc, Val(K))
            if FlagShift !== false || TIC
                ∇C = lanes_sum(∇C, Val(K))
            end
            if corrector_output !== nothing
                pair_rate = lanes_max(pair_rate, Val(K))
            end
            if fs_in !== nothing
                near_fs = lanes_sum(near_fs ? Int32(1) : Int32(0), Val(K)) > Int32(0)
            end
        end

        pred_ov = zero(T)
        corr_v2 = zero(T)
        corr_a2 = zero(T)
        corr_d2 = zero(T)
        corr_ov = zero(T)
        @inbounds if valid & (lane == Int32(0))
            type_out = FrozenParticles ? ParticleType[i] : Fluid
            in_fs_zone = false
            if fs_out !== nothing && type_out == Fluid && (∇C isa _FreeSurfaceShiftAcc)
                is_fs = _sym_trace(∇C.B) < (D == 2 ? T(1.7) : T(2.75))
                fs_out[i] = UInt8(is_fs)
                in_fs_zone = is_fs | near_fs
            end
            acc = _finish_pressure(acc, ∇C, tic_active, tic_P, tic_inv_rho, Val(FlagShift), Val(TIC), nothing, SimKernel.h, in_fs_zone)
            if SimDensityDiffusion isa AbstractFourtakasDiffusion && !diffusion_blocked
                dρdt += inner_diffusion
            end
            if hoist_alpha_grad
                scale = hoist_m0 ? (m₀ * SimKernel.αD_grad) : SimKernel.αD_grad
                dρdt *= scale
                acc *= scale
            end
            if _flag_bool(include_gravity)
                acc += ConstructGravitySVector(acc, SimConstants.g * GravityFactorValue(T, type_out))
            end
            known_state = reuse_epilogue_state ? (Pairs === Position ? pᵢ_pos : nothing, vᵢ_saved, ρᵢ_saved) : nothing
            known_cell = reuse_epilogue_state ? c_saved : nothing
            known_grid = reuse_epilogue_state ? grid : nothing
            grad_c = (FlagShift !== false) ? _finalize_shift_grad(∇C, Val(FlagShift), in_fs_zone) : nothing
            acc, pred_ov = predict_after_gather_overflow!(predictor_output, i, acc, dρdt, step, SimConstants,
                FrozenParticles ? nothing : Val(Fluid), known_state, known_cell, known_grid, grad_c)
            if corrector_output !== nothing
                acc, corr_v2, corr_a2, corr_d2, corr_ov = correct_after_gather!(
                    corrector_output, i, acc, dρdt, step, SimKernel, SimConstants,
                    FrozenParticles ? nothing : Val(Fluid), known_state, known_cell, known_grid, grad_c)
                store_corrector_acc_rate!(Acceleration, dρdtI, i, acc, dρdt, corrector_output.store_rate)
            elseif predictor_stores_acc(predictor_output)
                store_acc_rate!(Acceleration, dρdtI, i, acc, dρdt)
            end
            if FlagShift !== false && !(is_consistent_shifting(Val(FlagShift)) && (predictor_output !== nothing || corrector_output !== nothing))
                ∇Cᵢ[i] = grad_c
            end
        end
        block_update_cell_overflow!(predictor_cell_overflow(predictor_output), pred_ov, Int32(2), Val(K))
        store_corrector_block_stats!(corrector_output, corr_v2, corr_a2, corr_d2, pair_rate, corr_ov, nothing, Val(K))
        store_pair_signal!(pair_signal, pair_rate)
    else
        # Stationary wall block: scan ONLY FluidCellStart for continuity rate.
        # Zero Wall–Wall pairs, zero momentum ALU, zero wall block reduction,
        # and stationary wall velocity vᵢ = 0 (skipping Velocity[i] loads and
        # hoisting `-(ρᵢ * m₀)` out of the inner neighbor loop).
        wbid = bid - fluid_blocks
        wt = (wbid - Int32(1)) * blockDim().x + tid
        w = (wt - Int32(1)) ÷ Int32(K) + Int32(1)
        lane = (wt - Int32(1)) % Int32(K)
        if wall_targets === nothing
            n_cur = step_particle_count(step, n)
            i = nf + w
            valid = i <= n_cur
        else
            valid = w <= Int32(length(wall_targets))
            i = valid ? (@inbounds wall_targets[w]) : Int32(1)
        end
        wall_radial_wendland = (Radial || FuseReferenceForces) && SimKernel isa SPHKernelInstance{<:WendlandC2}
        wall_radial = (Radial || FuseReferenceForces) && SPHKernels.has_radial_gradient(SimKernel)

        dρdt = zero(T)
        wall_active = valid && (!FrozenParticles || (@inbounds ParticleType[i] != Frozen))
        @inbounds if wall_active
            pᵢ = load_pair_point(Pairs, i)
            c = pair_cell(pᵢ, CellID, i)
            relᵢ, lzᵢ = use_clip ? pair_rel_and_lz(pᵢ, c, grid, s) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? GPUCellGrid._rel_finite(relᵢ) : false
            nb = row_neighborhood(grid, c)

            R_w = reach(grid)
            Rx_w = x_reach(grid)
            n1_w = row_stride_y(grid)
            n12_w = row_stride_z(grid)
            dz_lo_w = D == 3 ? -R_w : Int32(0)
            dz_hi_w = D == 3 ? R_w : Int32(0)
            for dz in dz_lo_w:dz_hi_w
                δ_dz = δ_ov
                r_z² = zero(T)
                ok_dz = rel_ok
                if use_clip && D == 3
                    δ_dz = load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(is_accepted_gather_overflow(predictor_output)))
                    r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s, SimKernel.H, δ_dz, dz)
                    if ok_dz && r_z² > H²
                        continue
                    end
                end
                for dy in -R_w:R_w
                    dx_lo = -Rx_w
                    dx_hi = Rx_w
                    if use_clip
                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s, SimKernel.H, H², SimKernel.H⁻¹, δ_dz, dy, r_z², ok_dz)
                        dx_lo > dx_hi && continue
                    end
                    row = CellRow(dy * n1_w + dz * n12_w, dy, dz)
                    b0, b1, row_local_off = row_active_bricks(grid, nb, row, dx_lo, dx_hi)
                    row_has_fluid_bricks(b0, b1) || continue
                    jlo0, jhi0, rc0 = use_clip ?
                        row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(true), Val(1)) :
                        row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false), Val(1))
                    jlo1, jhi1, rc1 = (max_row_piece(grid) > Int32(0) && b1 != Int32(0)) ?
                        (use_clip ?
                            row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(true), Val(1)) :
                            row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false), Val(1))) :
                        (Int32(1), Int32(0), Int32(0))
                    has0 = jlo0 <= jhi0
                    has1 = jlo1 <= jhi1
                    if has0 | has1
                        j = (has0 ? jlo0 : jlo1) + lane
                        jhi = has0 ? jhi0 : jhi1
                        rowcell = has0 ? rc0 : rc1
                        rem_lo = (has0 & has1) ? jlo1 : Int32(1)
                        rem_hi = (has0 & has1) ? jhi1 : Int32(0)
                        if j > jhi && rem_lo <= rem_hi
                            j = rem_lo + lane
                            jhi = rem_hi
                            rowcell = rc1
                            rem_hi = Int32(0)
                        end
                        while j <= jhi
                            if !FrozenParticles || ParticleType[j] != Frozen
                                xᵢⱼ = pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                                xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                                if xᵢⱼ² <= H²
                                    dᵢⱼ = sqrt(xᵢⱼ²)
                                    q = dᵢⱼ * h⁻¹
                                    vⱼ, ρⱼ = load_neighbor_vel_rho(vel_rho, Velocity, Density, j)
                                    ρⱼ⁻¹ = interaction_inverse_density(InvDensity, j, ρⱼ)
                                    if wall_radial_wendland
                                        qₘ₂ = q - T(2)
                                        dρdt += ρⱼ⁻¹ * ((qₘ₂ * qₘ₂ * qₘ₂) * dot(vⱼ, xᵢⱼ))
                                    elseif wall_radial
                                        radial_factor = SPHKernels.radial_gradient_factor(SimKernel, q, dᵢⱼ)
                                        dρdt += ρⱼ⁻¹ * (radial_factor * dot(vⱼ, xᵢⱼ))
                                    else
                                        ∇ᵢWᵢⱼ = ∇Wᵢⱼ(SimKernel, q, xᵢⱼ, dᵢⱼ)
                                        dρdt += ρⱼ⁻¹ * dot(vⱼ, ∇ᵢWᵢⱼ)
                                    end
                                end
                            end
                            j += Int32(K)
                            if j > jhi && rem_lo <= rem_hi
                                j = rem_lo + lane
                                jhi = rem_hi
                                rowcell = rc1
                                rem_hi = Int32(0)
                            end
                        end
                    end
                end
            end
        end

        if K > 1
            dρdt = lanes_sum(dρdt, Val(K))
        end

        @inbounds if valid & (lane == Int32(0))
            if wall_active
                ρᵢ = vel_rho !== nothing ? load_vel_rho(vel_rho, i).rho : Density[i]
                scale = wall_radial_wendland ? -(ρᵢ * (m₀ * SimKernel.αD_grad)) : -(ρᵢ * m₀)
                dρdt *= scale
            end
            stationary_wall_predict!(predictor_output, i, dρdt, step, SimConstants, Val(FrozenParticles))
            if corrector_output !== nothing
                stationary_wall_correct!(corrector_output, i, dρdt, step, SimConstants, Val(FrozenParticles))
                store_corrector_acc_rate!(Acceleration, dρdtI, i, zero(SVector{D, T}), dρdt, corrector_output.store_rate)
            elseif predictor_stores_acc(predictor_output)
                store_acc_rate!(Acceleration, dρdtI, i, zero(SVector{D, T}), dρdt)
            end
        end
        if tid == Int32(1)
            if corrector_output !== nothing && !(get(corrector_output, :zero_wall_partials, Val(true)) isa Val{false})
                @inbounds corrector_output.partials[bid] = zero(SVector{4, T})
                if bid == gridDim().x
                    n_part = length(corrector_output.partials) % Int32
                    s_idx = bid + Int32(1)
                    while s_idx <= n_part
                        @inbounds corrector_output.partials[s_idx] = zero(SVector{4, T})
                        s_idx += Int32(1)
                    end
                end
            end
            if pair_signal isa PairSignalPartials
                n_ps = length(pair_signal.values) % Int32
                if bid <= n_ps
                    @inbounds pair_signal.values[bid] = zero(T)
                end
                if bid == gridDim().x
                    s_idx = bid + Int32(1)
                    while s_idx <= n_ps
                        @inbounds pair_signal.values[s_idx] = zero(T)
                        s_idx += Int32(1)
                    end
                end
            end
        end
    end
    return nothing
end

#---------------------------------------------------------------
# Antuono et al. (2010, 2012) MLS-renormalized density gradient
#---------------------------------------------------------------

@inline function _accum_renorm_radial(B::SVector{3, T}, raw_grad::SVector{2, T},
                                      x::SVector{2, T}, w::T, dr::T) where {T}
    wx1 = w * x[1]
    wx2 = w * x[2]
    B_new = SVector{3, T}(
        B[1] + wx1 * x[1],
        B[2] + wx1 * x[2],
        B[3] + wx2 * x[2],
    )
    rg_new = SVector{2, T}(
        raw_grad[1] + dr * wx1,
        raw_grad[2] + dr * wx2,
    )
    return B_new, rg_new
end

@inline function _accum_renorm_radial(B::SVector{6, T}, raw_grad::SVector{3, T},
                                      x::SVector{3, T}, w::T, dr::T) where {T}
    wx1 = w * x[1]
    wx2 = w * x[2]
    wx3 = w * x[3]
    B_new = SVector{6, T}(
        B[1] + wx1 * x[1],
        B[2] + wx1 * x[2],
        B[3] + wx1 * x[3],
        B[4] + wx2 * x[2],
        B[5] + wx2 * x[3],
        B[6] + wx3 * x[3],
    )
    rg_new = SVector{3, T}(
        raw_grad[1] + dr * wx1,
        raw_grad[2] + dr * wx2,
        raw_grad[3] + dr * wx3,
    )
    return B_new, rg_new
end

function renormalized_density_gradient_kernel!(DensityGradient, Pairs, Density, ParticleType,
                                               CellStart, CellID, gridarg, step,
                                               SimKernel::SPHKernelInstance{<:Any, D, T}, SimConstants,
                                               InvDensity, n::Int32, ::Val{FrozenParticles},
                                               periodicity, periodic_bounds, target_indices, vel_rho,
                                               ::Val{K} = Val(1), ::Val{FluidOnly} = Val(false),
                                               n_fluid_dev = nothing, cell_overflow = nothing,
                                               ::Val{SphClip} = Val(false), ::Val{ShortRowBitWalk} = Val(false),
                                               ::Val{AcceptedOverflow} = Val(false),
                                               ::Val{InplaceTargets} = Val(false)) where {D, T, FrozenParticles, K, FluidOnly, SphClip, ShortRowBitWalk, AcceptedOverflow, InplaceTargets}
    step_active(step) || return nothing
    t = thread_index()
    i = (t - Int32(1)) ÷ Int32(K) + Int32(1)
    lane = (t - Int32(1)) % Int32(K)
    n_limit = (n_fluid_dev !== nothing && target_indices === nothing) ? (@inbounds n_fluid_dev[1]) : n
    valid = i <= n_limit
    if K == 1 && !valid
        return nothing
    end
    grid = load_grid(gridarg)
    (; m₀) = SimConstants
    (; H², h⁻¹) = SimKernel
    s = cell_size(grid, SimKernel.H)
    use_clip = SphClip && cell_overflow !== nothing && periodicity === nothing
    δ_ov = (use_clip && D != 3) ? (AcceptedOverflow ?
        load_cell_overflow_accepted(cell_overflow, T) :
        load_cell_overflow(cell_overflow, T)) : zero(T)
    B = _zero_sym_tensor(Val(D), T)
    raw_grad = zero(SVector{D, T})
    radial_grad = SPHKernels.has_radial_gradient(SimKernel)
    is_wendland = SimKernel isa SPHKernelInstance{<:WendlandC2}
    is_fluid = false
    source_i = i
    @inbounds if valid
        source_i = target_indices === nothing ? i : target_indices[i]
        is_fluid = FluidOnly ? (!FrozenParticles || ParticleType[source_i] != Frozen) : (ParticleType[source_i] == Fluid)
        if is_fluid
            pᵢ = load_pair_point(Pairs, source_i)
            ρᵢ = vel_rho !== nothing ? load_vel_rho(vel_rho, source_i).rho : Density[source_i]
            c = pair_cell(pᵢ, CellID, source_i)
            nb = row_neighborhood(grid, c)
            if periodicity === nothing
                relᵢ, lzᵢ = use_clip ? pair_rel_and_lz(pᵢ, c, grid, s) : (zero(SVector{D, T}), Int32(0))
                rel_ok = use_clip ? GPUCellGrid._rel_finite(relᵢ) : false
                R_g = reach(grid)
                Rx_g = x_reach(grid)
                n1_g = row_stride_y(grid)
                n12_g = row_stride_z(grid)
                dz_lo_g = D == 3 ? -R_g : Int32(0)
                dz_hi_g = D == 3 ? R_g : Int32(0)
                fz_start = FrozenParticles ? (CellStart[Int32(2)] + Int32(1)) : Int32(1)
                for dz in dz_lo_g:dz_hi_g
                    δ_dz = δ_ov
                    r_z² = zero(T)
                    ok_dz = rel_ok
                    if use_clip && D == 3
                        δ_dz = load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(AcceptedOverflow))
                        r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s, SimKernel.H, δ_dz, dz)
                        if ok_dz && r_z² > H²
                            continue
                        end
                    end
                    for dy in -R_g:R_g
                        dx_lo = -Rx_g
                        dx_hi = Rx_g
                        if use_clip
                            dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s, SimKernel.H, H², SimKernel.H⁻¹, δ_dz, dy, r_z², ok_dz)
                            dx_lo > dx_hi && continue
                        end
                        row = CellRow(dy * n1_g + dz * n12_g, dy, dz)
                        b0, b1, row_local_off = row_active_bricks(grid, nb, row, dx_lo, dx_hi)
                        (FluidOnly ? row_has_fluid_bricks(b0, b1) : ((b0 | b1) != Int32(0))) || continue
                        jlo0, jhi0, rc0 = use_clip ?
                            row_piece_range(grid, CellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(true), Val(1)) :
                            row_piece_range(grid, CellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false), Val(1))
                        jlo1, jhi1, rc1 = (max_row_piece(grid) > Int32(0) && b1 != Int32(0)) ?
                            (use_clip ?
                                row_piece_range(grid, CellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(true), Val(1)) :
                                row_piece_range(grid, CellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false), Val(1))) :
                            (Int32(1), Int32(0), Int32(0))
                        if FrozenParticles
                            jlo0 = max(jlo0, fz_start)
                            jlo1 = max(jlo1, fz_start)
                        end
                        has0 = jlo0 <= jhi0
                        has1 = jlo1 <= jhi1
                        (has0 | has1) || continue
                        jlo = has0 ? jlo0 : jlo1
                        jhi = has0 ? jhi0 : jhi1
                        rowcell = has0 ? rc0 : rc1
                        rem_lo = (has0 & has1) ? jlo1 : Int32(1)
                        rem_hi = (has0 & has1) ? jhi1 : Int32(0)
                        walk_bits = ShortRowBitWalk && (max_row_piece(grid) == Int32(0)) && K <= 32 && 32 % K == 0 && jhi - jlo < 32
                        pending = UInt32(0)
                        j = jlo + lane
                        if walk_bits
                            pending = (typemax(UInt32) ÷ ((UInt32(1) << K) - UInt32(1))) << lane
                            j = jlo + Int32(trailing_zeros(pending))
                        elseif j > jhi && rem_lo <= rem_hi
                            j = rem_lo + lane
                            jhi = rem_hi
                            rowcell = rc1
                            rem_hi = Int32(0)
                        end
                        while j <= jhi
                            if j != source_i && (FluidOnly ? (!FrozenParticles || ParticleType[j] != Frozen) : (ParticleType[j] == Fluid))
                                xᵢⱼ = pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                                xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                                if xᵢⱼ² <= H²
                                    dᵢⱼ = sqrt(xᵢⱼ²)
                                    ρⱼ = vel_rho !== nothing ? load_vel_rho(vel_rho, j).rho : Density[j]
                                    ρⱼ⁻¹ = interaction_inverse_density(InvDensity, j, ρⱼ)
                                    if is_wendland
                                        u = T(2) - dᵢⱼ * h⁻¹
                                        w = (u * u * u) * ρⱼ⁻¹
                                        B, raw_grad = _accum_renorm_radial(B, raw_grad, xᵢⱼ, w, ρᵢ - ρⱼ)
                                    elseif radial_grad
                                        q = dᵢⱼ * h⁻¹
                                        w = (-SPHKernels.radial_gradient_factor(SimKernel, q, dᵢⱼ)) * ρⱼ⁻¹
                                        B, raw_grad = _accum_renorm_radial(B, raw_grad, xᵢⱼ, w, ρᵢ - ρⱼ)
                                    else
                                        q = dᵢⱼ * h⁻¹
                                        ∇ᵢWᵢⱼ = ∇Wᵢⱼ(SimKernel, q, xᵢⱼ, dᵢⱼ)
                                        volⱼ = m₀ * ρⱼ⁻¹
                                        B = _accum_sym_tensor(B, xᵢⱼ, ∇ᵢWᵢⱼ, volⱼ)
                                        raw_grad += ((ρⱼ - ρᵢ) * volⱼ) * ∇ᵢWᵢⱼ
                                    end
                                end
                            end
                            if walk_bits
                                pending &= pending - UInt32(1)
                                j = jlo + Int32(trailing_zeros(pending))
                            else
                                j += Int32(K)
                                if j > jhi && rem_lo <= rem_hi
                                    j = rem_lo + lane
                                    jhi = rem_hi
                                    rowcell = rc1
                                    rem_hi = Int32(0)
                                end
                            end
                        end
                    end
                end
            else
                fz_start = FrozenParticles ? (CellStart[Int32(2)] + Int32(1)) : Int32(1)
                for row in neighbor_rows(periodicity, grid, c, s, pair_position(pᵢ), periodic_bounds, source_i)
                    b0, b1, row_local_off = row_active_bricks(grid, nb, row)
                    (b0 | b1) == Int32(0) && continue
                    dx_lo = -x_reach(grid)
                    dx_hi = x_reach(grid)
                    jlo0, jhi0, rc0 = row_piece_range(grid, CellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false))
                    jlo1, jhi1, rc1 = max_row_piece(grid) > Int32(0) ?
                        row_piece_range(grid, CellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false)) :
                        (Int32(1), Int32(0), Int32(0))
                    if FrozenParticles
                        jlo0 = max(jlo0, fz_start)
                        jlo1 = max(jlo1, fz_start)
                    end
                    has0 = jlo0 <= jhi0
                    has1 = jlo1 <= jhi1
                    (has0 | has1) || continue
                    jlo = has0 ? jlo0 : jlo1
                    jhi = has0 ? jhi0 : jhi1
                    rowcell = has0 ? rc0 : rc1
                    rem_lo = (has0 & has1) ? jlo1 : Int32(1)
                    rem_hi = (has0 & has1) ? jhi1 : Int32(0)
                    j = jlo + lane
                    if j > jhi && rem_lo <= rem_hi
                        j = rem_lo + lane
                        jhi = rem_hi
                        rowcell = rc1
                        rem_hi = Int32(0)
                    end
                    while j <= jhi
                        if j != source_i && (FluidOnly ? (!FrozenParticles || ParticleType[j] != Frozen) : (ParticleType[j] == Fluid))
                            xᵢⱼ = pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                            xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                            if xᵢⱼ² <= H²
                                dᵢⱼ = sqrt(xᵢⱼ²)
                                ρⱼ = vel_rho !== nothing ? load_vel_rho(vel_rho, j).rho : Density[j]
                                ρⱼ⁻¹ = interaction_inverse_density(InvDensity, j, ρⱼ)
                                if is_wendland
                                    u = T(2) - dᵢⱼ * h⁻¹
                                    w = (u * u * u) * ρⱼ⁻¹
                                    B, raw_grad = _accum_renorm_radial(B, raw_grad, xᵢⱼ, w, ρᵢ - ρⱼ)
                                elseif radial_grad
                                    q = dᵢⱼ * h⁻¹
                                    w = (-SPHKernels.radial_gradient_factor(SimKernel, q, dᵢⱼ)) * ρⱼ⁻¹
                                    B, raw_grad = _accum_renorm_radial(B, raw_grad, xᵢⱼ, w, ρᵢ - ρⱼ)
                                else
                                    q = dᵢⱼ * h⁻¹
                                    ∇ᵢWᵢⱼ = ∇Wᵢⱼ(SimKernel, q, xᵢⱼ, dᵢⱼ)
                                    volⱼ = m₀ * ρⱼ⁻¹
                                    B = _accum_sym_tensor(B, xᵢⱼ, ∇ᵢWᵢⱼ, volⱼ)
                                    raw_grad += ((ρⱼ - ρᵢ) * volⱼ) * ∇ᵢWᵢⱼ
                                end
                            end
                        end
                        j += Int32(K)
                        if j > jhi && rem_lo <= rem_hi
                            j = rem_lo + lane
                            jhi = rem_hi
                            rowcell = rc1
                            rem_hi = Int32(0)
                        end
                    end
                end
            end
        end
    end
    if K > 1
        B = lanes_sum(B, Val(K))
        raw_grad = lanes_sum(raw_grad, Val(K))
    end
    @inbounds if valid && lane == Int32(0)
        out_i = InplaceTargets ? source_i : i
        if is_fluid
            if is_wendland
                scale = m₀ * SimKernel.αD_grad
                B = scale * B
                raw_grad = scale * raw_grad
            elseif radial_grad
                B = m₀ * B
                raw_grad = m₀ * raw_grad
            end
            DensityGradient[out_i] = _sym_solve_renorm(B, raw_grad)
        else
            DensityGradient[out_i] = zero(SVector{D, T})
        end
    end
    return nothing
end

function launch_renormalized_density_gradient!(DensityGradient, Position, Density, ParticleType,
                                               CellStart, CellID, grid, step, SimKernel, SimConstants;
                                               threads::Integer = 128, lanes::Val = Val(1),
                                               pos_cells = nothing,
                                               inverse_density = nothing,
                                               frozen_particles::Val = Val(true),
                                               periodicity = nothing, periodic_bounds = nothing,
                                               periodic_cell_coordinates::Bool = false,
                                               target_indices = nothing, target_count::Integer = target_indices === nothing ? length(Position) : length(target_indices),
                                               vel_rho = nothing,
                                               fluid_only::Val = Val(false),
                                               n_fluid_dev = nothing, n_fluid = nothing,
                                               cell_overflow = nothing,
                                               spherical_row_clip::Val = Val(false),
                                               short_row_bit_walk::Val = Val(false),
                                               accepted_overflow::Val = Val(false),
                                               inplace_targets::Val = Val(false),
                                               always_inline::Bool = true, fastmath::Bool = true)
    n = Int(target_count)
    n == 0 && return nothing
    expected_len = inplace_targets isa Val{true} ? length(Position) : n
    length(DensityGradient) == expected_len ||
        throw(DimensionMismatch("DensityGradient buffer must match target count ($expected_len)"))
    K = typeof(lanes).parameters[1]
    launch_n = (target_indices === nothing && n_fluid !== nothing && n_fluid > 0) ? Int(n_fluid) : n
    Pairs = periodicity === nothing ? (pos_cells === nothing ? Position : pos_cells) :
        periodic_cell_coordinates ? PeriodicCellPairSource(eltype(Density), Position, pos_cells, grid) :
        PeriodicPairSource(eltype(Density), Position)
    @cuda always_inline=always_inline fastmath=fastmath threads=Int(threads) blocks=cld(launch_n * K, Int(threads)) renormalized_density_gradient_kernel!(
        DensityGradient, Pairs, Density, ParticleType, CellStart, CellID, grid, step,
        SimKernel, SimConstants, inverse_density, Int32(n), frozen_particles,
        periodicity, periodic_bounds, target_indices, vel_rho,
        lanes, fluid_only, target_indices === nothing ? n_fluid_dev : nothing,
        cell_overflow, spherical_row_clip, short_row_bit_walk, accepted_overflow, inplace_targets)
    return nothing
end

mutable struct _InteractionLaunchCfg
    dρdtI::Any; Acceleration::Any; Kernel::Any; KernelGradient::Any; ∇Cᵢ::Any; ∇◌rᵢ::Any
    Position::Any; Density::Any; Velocity::Any; ParticleType::Any
    CellStart::Any; CellID::Any; grid::Any; step::Any
    SimDensityDiffusion::Any; SimViscosity::Any; SimKernel::Any; SimConstants::Any
    FlagKernel::Any; FlagShift::Any
    threads::Int; lanes::Any; boundary_forces::Any; pos_cells::Any; boundary_data::Any
    radial::Any; scalar_sps::Any; inverse_density::Any; preload_types::Any
    pressure::Any; frozen_particles::Any; include_gravity::Any; periodicity::Any
    periodic_bounds::Any; periodic_cell_coordinates::Bool; viscous_dt::Any
    fast_math::Bool; always_inline::Bool; fastmath::Bool; fuse_reference_forces::Bool
    target_indices::Any; target_count::Int; pair_order::Any
    wall_target_indices::Any; inplace_targets::Any
    native_rigid::Any; interaction_mass::Any; predictor_output::Any; corrector_output::Any
    cleaning::Any; pair_signal::Any; density_budget::Any
    pair_signal_precleared::Bool; pair_signal_trailing_zeroed::Bool
    short_row_bit_walk::Any; boundary_mode::Any
    wall_cell_start::Any; wall_row_mask::Any; n_fluid_dev::Any; n_fluid::Any
    wall_dispatch::Any; stationary_walls::Any; has_floating::Any
    vel_rho::Any; cell_overflow::Any; spherical_row_clip::Any; l2_policy::Any
    tensile_instability_control::Any; shift_velocity::Any; density_gradient::Any; free_surface_masks::Any
    cp_apply::Any
    function _InteractionLaunchCfg()
        cfg = new()
        cfg.wall_target_indices = nothing
        cfg.inplace_targets = Val(false)
        cfg.free_surface_masks = nothing
        cfg.cp_apply = nothing
        return cfg
    end
end

function launch_interactions!(dρdtI, Acceleration, Kernel, KernelGradient, ∇Cᵢ, ∇◌rᵢ,
                              Position, Density, Velocity, ParticleType,
                              CellStart, CellID, grid, step,
                              SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                              FlagKernel::Val, FlagShift::Val; threads::Integer = 128, lanes::Val = Val(1),
                              boundary_forces::Val = Val(true), pos_cells = nothing, boundary_data = nothing,
                              radial::Val = Val(false), scalar_sps::Val = Val(false), inverse_density = nothing,
                              preload_types::Val = Val(false),
                              pressure = nothing, frozen_particles::Val = Val(true), include_gravity::Val = Val(false), periodicity = nothing,
                              periodic_bounds = nothing, periodic_cell_coordinates::Bool = false, viscous_dt = nothing,
                              fast_math::Bool = false,
                              always_inline::Bool = true, fastmath::Bool = true, fuse_reference_forces::Bool = fastmath,
                              target_indices = nothing, target_count::Integer = target_indices === nothing ? length(Position) : length(target_indices), pair_order = nothing,
                              wall_target_indices = nothing, inplace_targets::Val = Val(false),
                              native_rigid::Val = Val(false), interaction_mass = nothing, predictor_output = nothing,
                              corrector_output = nothing,
                              cleaning = nothing, pair_signal = nothing, density_budget = nothing,
                              pair_signal_precleared::Bool = false, pair_signal_trailing_zeroed::Bool = false,
                              short_row_bit_walk::Val = Val(false),
                              boundary_mode = nothing,
                              wall_cell_start = nothing, wall_row_mask = nothing, n_fluid_dev = nothing, n_fluid = nothing,
                              wall_dispatch = nothing,
                              stationary_walls::Val = Val(false), has_floating::Val = Val(false),
                              vel_rho = nothing, cell_overflow = nothing,
                              spherical_row_clip::Val = Val(false),
                              l2_policy = nothing,
                              tensile_instability_control::Val = Val(false),
                              shift_velocity = nothing,
                              density_gradient = nothing,
                              free_surface_masks = nothing,
                              cp_apply = nothing)
    cfg = _InteractionLaunchCfg()
    cfg.dρdtI = dρdtI; cfg.Acceleration = Acceleration; cfg.Kernel = Kernel; cfg.KernelGradient = KernelGradient
    cfg.∇Cᵢ = ∇Cᵢ; cfg.∇◌rᵢ = ∇◌rᵢ; cfg.Position = Position; cfg.Density = Density
    cfg.Velocity = Velocity; cfg.ParticleType = ParticleType; cfg.CellStart = CellStart; cfg.CellID = CellID
    cfg.grid = grid; cfg.step = step; cfg.SimDensityDiffusion = SimDensityDiffusion; cfg.SimViscosity = SimViscosity
    cfg.SimKernel = SimKernel; cfg.SimConstants = SimConstants; cfg.FlagKernel = FlagKernel; cfg.FlagShift = FlagShift
    cfg.threads = Int(threads); cfg.lanes = lanes; cfg.boundary_forces = boundary_forces; cfg.pos_cells = pos_cells
    cfg.boundary_data = boundary_data; cfg.radial = radial; cfg.scalar_sps = scalar_sps
    cfg.inverse_density = inverse_density; cfg.preload_types = preload_types; cfg.pressure = pressure
    cfg.frozen_particles = frozen_particles; cfg.include_gravity = include_gravity; cfg.periodicity = periodicity
    cfg.periodic_bounds = periodic_bounds; cfg.periodic_cell_coordinates = periodic_cell_coordinates
    cfg.viscous_dt = viscous_dt; cfg.fast_math = fast_math; cfg.always_inline = always_inline
    cfg.fastmath = fastmath; cfg.fuse_reference_forces = fuse_reference_forces; cfg.target_indices = target_indices
    cfg.target_count = Int(target_count); cfg.pair_order = pair_order
    cfg.wall_target_indices = wall_target_indices; cfg.inplace_targets = inplace_targets
    cfg.native_rigid = native_rigid
    cfg.interaction_mass = interaction_mass; cfg.predictor_output = predictor_output
    cfg.corrector_output = corrector_output; cfg.cleaning = cleaning; cfg.pair_signal = pair_signal
    cfg.density_budget = density_budget; cfg.pair_signal_precleared = pair_signal_precleared
    cfg.pair_signal_trailing_zeroed = pair_signal_trailing_zeroed; cfg.short_row_bit_walk = short_row_bit_walk
    cfg.boundary_mode = boundary_mode; cfg.wall_cell_start = wall_cell_start; cfg.wall_row_mask = wall_row_mask
    cfg.n_fluid_dev = n_fluid_dev; cfg.n_fluid = n_fluid; cfg.wall_dispatch = wall_dispatch
    cfg.stationary_walls = stationary_walls; cfg.has_floating = has_floating; cfg.vel_rho = vel_rho
    cfg.cell_overflow = cell_overflow; cfg.spherical_row_clip = spherical_row_clip; cfg.l2_policy = l2_policy
    cfg.tensile_instability_control = tensile_instability_control
    cfg.shift_velocity = shift_velocity
    cfg.density_gradient = density_gradient
    cfg.free_surface_masks = free_surface_masks
    cfg.cp_apply = cp_apply
    return _launch_interactions_impl!(cfg)
end

@noinline function _launch_interactions_impl!(cfg::_InteractionLaunchCfg)
    (; dρdtI, Acceleration, Kernel, KernelGradient, ∇Cᵢ, ∇◌rᵢ, Position, Density, Velocity, ParticleType,
       CellStart, CellID, grid, step, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
       FlagKernel, FlagShift, threads, lanes, boundary_forces, pos_cells, boundary_data,
       radial, scalar_sps, inverse_density, preload_types, pressure, frozen_particles, include_gravity,
       periodicity, periodic_bounds, periodic_cell_coordinates, viscous_dt, fast_math, always_inline,
       fastmath, fuse_reference_forces, target_indices, target_count, pair_order, wall_target_indices, inplace_targets, native_rigid,
       interaction_mass, predictor_output, corrector_output, cleaning, pair_signal, density_budget,
       pair_signal_precleared, pair_signal_trailing_zeroed, short_row_bit_walk, boundary_mode,
       wall_cell_start, wall_row_mask, n_fluid_dev, n_fluid, wall_dispatch, stationary_walls,
       has_floating, vel_rho, cell_overflow, spherical_row_clip, l2_policy, tensile_instability_control,
       shift_velocity, density_gradient, free_surface_masks, cp_apply) = cfg
    density_budget === nothing || (
        lanes isa Val{1} && radial isa Val{false} && viscous_dt === nothing &&
        SimDensityDiffusion isa Union{ZeroDensityDiffusion, ZeroGravityLinearDensityDiffusion, LinearDensityDiffusion} &&
        target_indices === nothing && predictor_output === nothing) ||
        throw(ArgumentError("Density budgets require one-lane unfused reference linear/zero diffusion"))
    density_budget === nothing || all(length(getproperty(density_budget, name)) == length(Density)
        for name in (:continuity, :diffusion, :absolute)) ||
        throw(DimensionMismatch("Density budget arrays must match the evaluated particle count"))
    cleaning === nothing || ((target_indices === nothing || inplace_targets isa Val{true}) && length(cleaning.psi) == length(Density) &&
        length(cleaning.derivative) == length(Density)) ||
        throw(ArgumentError("Divergence cleaning requires dense, unmapped particle fields"))
    inverse_density === nothing || length(inverse_density) == length(Density) ||
        throw(DimensionMismatch("Reciprocal cache must have one entry per evaluated density"))
    pressure === nothing || length(pressure) == length(Density) ||
        throw(DimensionMismatch("Pressure cache must have one entry per evaluated density"))
    canonical_vr = vel_rho_pair(Velocity, Density)
    if vel_rho === nothing
        vel_rho = canonical_vr
    elseif canonical_vr !== nothing && vel_rho !== canonical_vr
        throw(ArgumentError("Packed VelRho argument must match canonical Velocity/Density views"))
    end
    vel_rho === nothing || length(vel_rho) == length(Density) ||
        throw(DimensionMismatch("Packed VelRho buffer must have one entry per evaluated particle"))
    if interaction_mass !== nothing
        if interaction_mass isa AbstractVector
            length(interaction_mass) == length(Density) ||
                throw(DimensionMismatch("Per-particle interaction mass buffer must match evaluated density length"))
        elseif interaction_mass isa FluidOnlyMass
            length(interaction_mass.pmass) >= Int(interaction_mass.n_fluid) ||
                throw(DimensionMismatch("Fluid-only interaction mass buffer must cover all fluid particles"))
        elseif interaction_mass isa FluidFloatingMass
            (length(interaction_mass.pmass) >= Int(interaction_mass.n_fluid) && length(interaction_mass.floating.groups) == length(Density)) ||
                throw(DimensionMismatch("Combined fluid/floating interaction mass buffers must cover all fluid and floating particles"))
        else
            (length(interaction_mass.groups) == length(Density) &&
                (SimDensityDiffusion isa ZeroDensityDiffusion || SimDensityDiffusion isa AbstractFourtakasDiffusion)) ||
                throw(ArgumentError("custom floating interaction masses require dense source group markers and zero/Fourtakas diffusion"))
        end
    end
    n = target_count
    if inplace_targets isa Val{true}
        target_indices === nothing || length(target_indices) == n ||
            throw(DimensionMismatch("Target map and target count differ"))
        (n == 0 && (wall_target_indices === nothing || isempty(wall_target_indices))) && return nothing
    else
        target_indices === nothing ? (n == length(Position) || throw(DimensionMismatch("Unmapped targets must cover all sources"))) :
            (length(target_indices) == n || throw(DimensionMismatch("Target map and target count differ")))
        n == 0 && return nothing
    end
    K = typeof(lanes).parameters[1]
    include_gravity_flag = _flag_bool(include_gravity)
    direct_search = periodicity === nothing || periodicity isa TorusSearch
    if predictor_output !== nothing
        direct_search &&
            !include_gravity_flag || throw(ArgumentError("Fused prediction requires nonperiodic, torus-search or periodic-image targets without included gravity"))
        vr_out = get(predictor_output, :vel_rho, nothing)
        canonical_out = vel_rho_pair(predictor_output.velocity, predictor_output.density)
        if vr_out === nothing
            vr_out = canonical_out
        elseif canonical_out !== nothing && vr_out !== canonical_out
            throw(ArgumentError("Fused predictor vel_rho must match canonical predictor Velocity/Density views"))
        end
        vr_src = get(predictor_output, :source_vel_rho, nothing)
        if vr_src === nothing
            vr_src = vel_rho_pair(predictor_output.source_velocity, predictor_output.source_density)
        end
        if vr_out !== get(predictor_output, :vel_rho, nothing) || vr_src !== get(predictor_output, :source_vel_rho, nothing)
            predictor_output = merge(predictor_output, (; vel_rho = vr_out, source_vel_rho = vr_src))
        end
        expected_out_n = inplace_targets isa Val{true} ? length(Position) : n
        inputs = (Position, Velocity, Density, pos_cells, inverse_density, pressure, vel_rho, shift_velocity)
        for output in (predictor_output.position, predictor_output.velocity, predictor_output.density,
                       predictor_output.pos_cells, predictor_output.inverse_density, predictor_output.pressure,
                       get(predictor_output, :vel_rho, nothing),
                       get(predictor_output, :shift_velocity_out, nothing))
            output === nothing && continue
            length(output) == expected_out_n || throw(DimensionMismatch("Fused predictor destinations must cover every target"))
            any(input -> input !== nothing && Base.mightalias(input, output), inputs) &&
                throw(ArgumentError("Fused predictor destinations must not alias gather inputs"))
        end
        pred_ov_buf = predictor_cell_overflow(predictor_output)
        pred_ov_buf === nothing || length(pred_ov_buf) >= 2 ||
            throw(DimensionMismatch("Fused predictor cell_overflow requires at least 2 slots to avoid read/write races"))
    end
    if corrector_output !== nothing
        predictor_output === nothing || throw(ArgumentError("Fused predictor and fused corrector are mutually exclusive"))
        direct_search &&
            !include_gravity_flag && (FlagShift isa Val{false} || is_consistent_shifting(FlagShift)) && cleaning === nothing ||
            throw(ArgumentError("Fused corrector requires nonperiodic, torus-search or periodic-image targets without classic/planar shifting, cleaning, or included gravity"))
        expected_out_n = inplace_targets isa Val{true} ? length(Position) : n
        inputs = (Position, Velocity, Density, pos_cells, inverse_density, pressure, vel_rho, shift_velocity)
        for output in (corrector_output.position, corrector_output.velocity, corrector_output.density,
                       corrector_output.pos_cells, corrector_output.next_inverse_density, corrector_output.next_pressure,
                       corrector_output.vel_rho, get(corrector_output, :shift_velocity_out, nothing))
            output === nothing && continue
            length(output) == expected_out_n || throw(DimensionMismatch("Fused corrector destinations must cover every target"))
            any(input -> input !== nothing && Base.mightalias(input, output), inputs) &&
                throw(ArgumentError("Fused corrector destinations must not alias gather inputs"))
        end
        corr_blocks = if wall_cell_start === nothing
            cld(n * K, threads)
        elseif inplace_targets isa Val{true}
            (target_indices === nothing ? 0 : cld(length(target_indices) * K, threads)) +
            (wall_target_indices === nothing ? 0 : cld(length(wall_target_indices) * K, threads))
        else
            cld(n * K, threads) + 1
        end
        (threads % 32 == 0 && threads <= REDUCE_THREADS) ||
            throw(ArgumentError("Fused corrector requires a whole-warp thread block size <= $REDUCE_THREADS, got $threads"))
        length(corrector_output.partials) >= corr_blocks ||
            throw(DimensionMismatch("Fused corrector partials require at least $corr_blocks slots"))
        pair_signal = nothing
    end
    periodic_cell_coordinates && (periodicity === nothing || pos_cells === nothing) &&
        throw(ArgumentError("Periodic cell coordinates require periodicity and mixed-precision PosCell buffers"))
    Pairs = periodicity === nothing ? (pos_cells === nothing ? Position : pos_cells) :
        periodic_cell_coordinates ? PeriodicCellPairSource(eltype(Density), Position, pos_cells, grid) :
        PeriodicPairSource(eltype(Density), Position)
    SimParticles = (Position = Position, Density = Density, Velocity = Velocity,
                    Type = ParticleType)
    options = interaction_options(SimKernel, SimDensityDiffusion, SimViscosity;
        radial = typeof(radial).parameters[1], scalar_sps = typeof(scalar_sps).parameters[1],
        preload_types = typeof(preload_types).parameters[1])
    if typeof(radial).parameters[1] && !options.radial
        @warn "Unsupported radial interaction request; interaction_kernel! uses radial=false (reference pair arithmetic)." kernel = typeof(SimKernel) diffusion = typeof(SimDensityDiffusion) viscosity = typeof(SimViscosity) scalar_sps = options.scalar_sps maxlog = 1
    end
    if typeof(scalar_sps).parameters[1] && !options.scalar_sps
        @warn "Unsupported scalar SPS request; interaction_kernel! uses scalar_sps=false with the selected model's viscosity arithmetic." kernel = typeof(SimKernel) viscosity = typeof(SimViscosity) radial = options.radial maxlog = 1
    end
    if typeof(preload_types).parameters[1] && !options.preload_types
        @warn "GPU preloaded types require reference LinearDensityDiffusion; preload_types=false retains the selected diffusion path." diffusion = typeof(SimDensityDiffusion) radial = options.radial maxlog = 1
    end
    use_radial = Val(options.radial)
    use_scalar_sps = Val(options.scalar_sps)
    T_work = typeof(SimConstants.ρ₀)
    boundary_visc_factor = SimViscosity isa ArtificialViscosityLike ? T_work(SimViscosity.boundary_factor) : one(T_work)
    SimViscosity = device_viscosity(T_work, SimViscosity)
    if pair_signal isa PairSignalPartials
        base_blocks = cld(n * K, threads)
        valid_len = wall_cell_start === nothing ?
            length(pair_signal.values) == base_blocks :
            (length(pair_signal.values) == base_blocks ||
             length(pair_signal.values) == base_blocks + 1 ||
             length(pair_signal.values) == 2 * base_blocks)
        valid_len ||
            throw(ArgumentError("Pair signal partials require one slot per interaction block"))
    end
    pair_signal_precleared || reset_pair_signal!(pair_signal,step)
    l2_win = resolve_l2_window(l2_policy, Pairs, Velocity, vel_rho, CellStart, Acceleration, dρdtI;
        n_fluid = n_fluid === nothing ? nothing : Int(n_fluid))
    if wall_cell_start !== nothing
        n_fluid_dev !== nothing || throw(ArgumentError("Partitioned interactions require n_fluid_dev"))
        viscous_dt === nothing && density_budget === nothing ||
            throw(ArgumentError("Partitioned interactions do not support viscous_dt or density_budget"))
        if inplace_targets isa Val{true}
            nf_launch = target_indices === nothing ? 0 : length(target_indices)
            nw_launch = wall_target_indices === nothing ? 0 : length(wall_target_indices)
        elseif n_fluid === nothing
            nf_launch = n
            nw_launch = n
        else
            nf_host = Int(n_fluid)
            0 <= nf_host <= n || throw(ArgumentError("Partitioned n_fluid ($nf_host) must lie in 0:$n"))
            nf_launch = nf_host
            nw_launch = n - nf_host
        end
        fluid_blocks = nf_launch == 0 ? 0 : cld(nf_launch * K, threads)
        wall_copy_blocks = corrector_output === nothing ? 0 :
            max(1, cld(max(nw_launch, max(0, length(corrector_output.partials) - fluid_blocks)), ELEMENTWISE_THREADS))
        # ClonedPressureBoundary (UpdatedMDBC / DBCPlus / SalihBC) overwrites wall densities
        # before both gathers and never reads dρdtI[wall]; with stationary walls
        # (Fixed/Frozen only, zero gravity factor), or SalihBC moving walls without
        # predictor fusion or RK4 final stage, no wall forces, floating bodies,
        # or extra wall outputs, wall targets perform zero useful work and the wall
        # kernel is skipped completely. Callers must keep wall Acceleration/dρdtI
        # zeroed across startup and freeze rebuilds.
        salih_moving_skip_ok = boundary_mode isa SalihBC &&
            (corrector_output === nothing ||
             (!(get(corrector_output, :rk4_final, Val(false)) isa Val{true}) &&
              fluid_blocks + wall_copy_blocks <= length(corrector_output.partials)))
        skip_wall_targets = boundary_mode isa ClonedPressureBoundary &&
            boundary_forces isa Val{false} && FlagKernel isa Val{false} &&
            (FlagShift isa Val{false} || is_concentration_shifting(FlagShift)) &&
            has_floating isa Val{false} &&
            (stationary_walls isa Val{true} || salih_moving_skip_ok) &&
            cleaning === nothing
        # When wall targets still need continuity (DBC / SimpleMDBC) with no wall
        # forces, floating bodies or wall-wall diffusion/signals, skip WallCellStart.
        skip_wall_wall = !skip_wall_targets && boundary_data === nothing &&
            boundary_forces isa Val{false} && FlagKernel isa Val{false} &&
            (FlagShift isa Val{false} || is_concentration_shifting(FlagShift)) &&
            has_floating isa Val{false} &&
            ((pair_signal === nothing && corrector_output === nothing) || stationary_walls isa Val{true}) &&
            cleaning === nothing &&
            SimDensityDiffusion isa Union{ZeroDensityDiffusion, LinearDensityDiffusion, AbstractFourtakasDiffusion, AbstractComplexDiffusion, AntuonoDensityDiffusion}
        run_walls = !skip_wall_targets && nw_launch > 0
        wall_blocks = run_walls ? cld(nw_launch * K, threads) : 0
        wall_predictor_output = (predictor_output !== nothing && fluid_blocks > 0 && hasproperty(predictor_output, :reset_signal)) ?
            merge(predictor_output, (; reset_signal = nothing)) : predictor_output
        # Stationary wall–fluid pairs are symmetric with the fluid–wall pairs already
        # accumulated by the fluid kernel, so the fast wall kernel needs no pair signal.
        wall_pair_signal = (skip_wall_wall && stationary_walls isa Val{true}) ? nothing : pair_signal
        need_trailing_clear = pair_signal isa PairSignalPartials &&
            (!run_walls || wall_pair_signal === nothing) &&
            !pair_signal_trailing_zeroed && fluid_blocks < length(pair_signal.values)
        disjoint_pair_signal = (!(wall_pair_signal isa PairSignalPartials) ||
            fluid_blocks + wall_blocks <= length(wall_pair_signal.values)) &&
            (corrector_output === nothing || fluid_blocks + wall_blocks <= length(corrector_output.partials))
        wall_pair_offset = disjoint_pair_signal ? DisjointPairOffset(Int32(fluid_blocks)) : Int32(fluid_blocks)
        wall_targets_arg = inplace_targets isa Val{true} ? wall_target_indices : target_indices
        use_unified_dispatch = cp_apply === nothing && skip_wall_wall && stationary_walls isa Val{true} &&
            (FlagShift isa Val{false} || is_consistent_shifting(FlagShift)) &&
            periodicity === nothing && pair_order === nothing &&
            disjoint_pair_signal &&
            ((!(inplace_targets isa Val{true}) && target_indices === nothing && n_fluid !== nothing && fluid_blocks > 0 && run_walls) ||
             (inplace_targets isa Val{true} && (fluid_blocks > 0 || run_walls)))
        if use_unified_dispatch
            u_fluid_targets = inplace_targets isa Val{true} ?
                (target_indices === nothing ? ContiguousTargets(Int32(0), Int32(0)) : target_indices) : nothing
            u_wall_targets = inplace_targets isa Val{true} ?
                (wall_target_indices === nothing ? ContiguousTargets(Int32(0), Int32(0)) : wall_target_indices) : nothing
            s1 = CUDA.stream()
            l2_win === nothing || set_stream_access_policy!(s1, l2_win)
            try
                @cuda always_inline=always_inline fastmath=fastmath threads=threads blocks=(fluid_blocks + wall_blocks) unified_partitioned_interaction_kernel!(
                    dρdtI, Acceleration, ∇Cᵢ,
                    Pairs, Position, Density, Velocity, ParticleType, SimParticles,
                    CellStart, wall_cell_start, wall_row_mask, n_fluid_dev, CellID, grid, step,
                    SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                    FlagShift, lanes, inverse_density, pressure, Int32(n), Int32(fluid_blocks),
                    use_radial, use_scalar_sps, frozen_particles, include_gravity_flag,
                    interaction_mass, inv(SimConstants.ρ₀), predictor_output, Val(fuse_reference_forces),
                    pair_signal, short_row_bit_walk,
                    vel_rho, cell_overflow, spherical_row_clip, Val(fast_math),
                    boundary_visc_factor, corrector_output, tensile_instability_control, shift_velocity, density_gradient, free_surface_masks,
                    u_fluid_targets, u_wall_targets)
            finally
                l2_win === nothing || reset_stream_access_policy!(s1)
            end
            return nothing
        end

        use_concurrent_wall = !(inplace_targets isa Val{true}) && wall_dispatch !== nothing && fluid_blocks > 0 && run_walls &&
            disjoint_pair_signal && !need_trailing_clear

        if use_concurrent_wall
            s1 = CUDA.stream()
            s2 = wall_dispatch.stream
            CUDA.record(wall_dispatch.fork, s1)
            CUDA.wait(wall_dispatch.fork, s2)
            l2_win === nothing || set_stream_access_policy!(s1, l2_win)
            try
                @cuda always_inline=always_inline fastmath=fastmath threads=threads blocks=fluid_blocks partitioned_fluid_interaction_kernel!(
                    dρdtI, Acceleration, Kernel, KernelGradient, ∇Cᵢ, ∇◌rᵢ,
                    Pairs, Position, Density, Velocity, ParticleType, SimParticles,
                    CellStart, wall_cell_start, n_fluid_dev, CellID, grid, step,
                    SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                    FlagKernel, FlagShift, lanes, boundary_data, inverse_density, pressure,
                    use_radial, use_scalar_sps, frozen_particles, include_gravity_flag,
                    interaction_mass, inv(SimConstants.ρ₀), predictor_output, Val(fuse_reference_forces),
                    cleaning, pair_signal, short_row_bit_walk,
                    vel_rho, cell_overflow, spherical_row_clip, Val(fast_math),
                    periodicity, periodic_bounds, target_indices, pair_order, boundary_visc_factor, corrector_output, wall_row_mask, tensile_instability_control, shift_velocity, density_gradient, Val(false), free_surface_masks, cp_apply)
            finally
                l2_win === nothing || reset_stream_access_policy!(s1)
            end
            # Convert on s1 (current owner) so launching on s2 never triggers
            # CUDA.jl's stream-ownership synchronization during graph capture.
            wall_raw_args = (dρdtI, Acceleration, Kernel, KernelGradient, ∇Cᵢ, ∇◌rᵢ,
                Pairs, Position, Density, Velocity, ParticleType, SimParticles,
                CellStart, wall_cell_start, n_fluid_dev, CellID, grid, step,
                SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                FlagKernel, FlagShift, boundary_forces, lanes, boundary_data, inverse_density, pressure, Int32(n),
                use_radial, use_scalar_sps, frozen_particles, include_gravity_flag,
                interaction_mass, inv(SimConstants.ρ₀), wall_predictor_output, Val(fuse_reference_forces),
                cleaning, wall_pair_signal, wall_pair_offset, Val(skip_wall_wall),
                vel_rho, cell_overflow, spherical_row_clip,
                periodicity, periodic_bounds, target_indices, pair_order, boundary_visc_factor, native_rigid, corrector_output)
            wall_dev_args = map(CUDA.cudaconvert, wall_raw_args)
            k_wall = @cuda launch=false always_inline=always_inline fastmath=fastmath partitioned_wall_interaction_kernel!(wall_dev_args...)
            l2_win === nothing || set_stream_access_policy!(s2, l2_win)
            try
                GC.@preserve wall_raw_args k_wall(wall_dev_args...; threads = threads, blocks = wall_blocks, stream = s2)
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
                @cuda always_inline=always_inline fastmath=fastmath threads=threads blocks=fluid_blocks partitioned_fluid_interaction_kernel!(
                    dρdtI, Acceleration, Kernel, KernelGradient, ∇Cᵢ, ∇◌rᵢ,
                    Pairs, Position, Density, Velocity, ParticleType, SimParticles,
                    CellStart, wall_cell_start, n_fluid_dev, CellID, grid, step,
                    SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                    FlagKernel, FlagShift, lanes, boundary_data, inverse_density, pressure,
                    use_radial, use_scalar_sps, frozen_particles, include_gravity_flag,
                    interaction_mass, inv(SimConstants.ρ₀), predictor_output, Val(fuse_reference_forces),
                    cleaning, pair_signal, short_row_bit_walk,
                    vel_rho, cell_overflow, spherical_row_clip, Val(fast_math),
                    periodicity, periodic_bounds, target_indices, pair_order, boundary_visc_factor, corrector_output, wall_row_mask, tensile_instability_control, shift_velocity, density_gradient, inplace_targets, free_surface_masks, cp_apply)
            finally
                l2_win === nothing || reset_stream_access_policy!(s1)
            end
        end
        if need_trailing_clear
            clear_pair_signal_partials!(pair_signal, step, fluid_blocks)
        end

        if skip_wall_targets && corrector_output !== nothing
            if nw_launch > 0 || length(corrector_output.partials) > fluid_blocks
                @cuda threads=ELEMENTWISE_THREADS blocks=wall_copy_blocks copy_cloned_wall_corrector_kernel!(
                    corrector_output, n_fluid_dev, step, SimConstants, SimKernel, boundary_mode,
                    Int32(n), Int32(fluid_blocks), frozen_particles, Val(!(stationary_walls isa Val{true})),
                    inplace_targets isa Val{true} ? wall_target_indices : nothing)
            end
        elseif skip_wall_targets && predictor_output !== nothing &&
                !(predictor_output.reuse_predictors isa Val{true} && predictor_output.pos_cells === nothing && frozen_particles isa Val{false})
            if nw_launch > 0
                wall_copy_blocks = max(1, cld(nw_launch, ELEMENTWISE_THREADS))
                @cuda threads=ELEMENTWISE_THREADS blocks=wall_copy_blocks copy_cloned_wall_predictor_kernel!(
                    predictor_output, n_fluid_dev, step, SimConstants, boundary_mode,
                    Int32(n), frozen_particles,
                    inplace_targets isa Val{true} ? wall_target_indices : nothing)
            end
        elseif run_walls
            s1 = CUDA.stream()
            l2_win === nothing || set_stream_access_policy!(s1, l2_win)
            try
                @cuda always_inline=always_inline fastmath=fastmath threads=threads blocks=wall_blocks partitioned_wall_interaction_kernel!(
                    dρdtI, Acceleration, Kernel, KernelGradient, ∇Cᵢ, ∇◌rᵢ,
                    Pairs, Position, Density, Velocity, ParticleType, SimParticles,
                    CellStart, wall_cell_start, n_fluid_dev, CellID, grid, step,
                    SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                    FlagKernel, FlagShift, boundary_forces, lanes, boundary_data, inverse_density, pressure, Int32(n),
                    use_radial, use_scalar_sps, frozen_particles, include_gravity_flag,
                    interaction_mass, inv(SimConstants.ρ₀), wall_predictor_output, Val(fuse_reference_forces),
                    cleaning, wall_pair_signal, wall_pair_offset, Val(skip_wall_wall),
                    vel_rho, cell_overflow, spherical_row_clip,
                    periodicity, periodic_bounds, wall_targets_arg, pair_order, boundary_visc_factor, native_rigid, corrector_output, inplace_targets)
            finally
                l2_win === nothing || reset_stream_access_policy!(s1)
            end
        end
        return nothing
    end
    # These diffusion models contribute zero for wall targets on wall-wall pairs.
    skip_dbc_wall_pairs = boundary_mode isa NoMDBC && boundary_data === nothing &&
        boundary_forces isa Val{false} && FlagKernel isa Val{false} && FlagShift isa Val{false} &&
        viscous_dt === nothing && pair_signal === nothing && corrector_output === nothing && cleaning === nothing && density_budget === nothing &&
        SimDensityDiffusion isa Union{ZeroDensityDiffusion, LinearDensityDiffusion}
    s1 = CUDA.stream()
    l2_win === nothing || set_stream_access_policy!(s1, l2_win)
    try
        @cuda always_inline=always_inline fastmath=fastmath threads=threads blocks=cld(n * K, threads) interaction_kernel!(
            dρdtI, Acceleration, Kernel, KernelGradient, ∇Cᵢ, ∇◌rᵢ,
            Pairs, Position, Density, Velocity, ParticleType, SimParticles,
            CellStart, CellID, grid, step,
            SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
            FlagKernel, FlagShift, boundary_forces, lanes, boundary_data, inverse_density, pressure, Int32(n), use_radial, use_scalar_sps, frozen_particles, include_gravity_flag, periodicity, periodic_bounds, viscous_dt, Val(fast_math), target_indices, pair_order, native_rigid, interaction_mass, Val(options.preload_types), inv(SimConstants.ρ₀), predictor_output, Val(fuse_reference_forces), cleaning, pair_signal, density_budget, short_row_bit_walk, Val(skip_dbc_wall_pairs),
            vel_rho, cell_overflow, spherical_row_clip, boundary_visc_factor, corrector_output, tensile_instability_control, shift_velocity, density_gradient, inplace_targets, free_surface_masks)
    finally
        l2_win === nothing || reset_stream_access_policy!(s1)
    end
    return nothing
end

#---------------------------------------------------------------
# mDBC: ghost node interpolation and density correction
#---------------------------------------------------------------

# Reference of a ghost node for `pair_vector`: the node itself in the working
# precision, or its cell relative form for the cell with global coordinates
# `cg` when the pair source holds `PosCell`s.
@inline mdbc_reference(::AbstractVector{<:SVector}, gp::SVector{D, TP}, cg, s) where {D, TP} = SVector{D, eltype(s)}(gp)
@inline mdbc_reference(::AbstractVector{<:PosCell}, gp::SVector{D, TP}, cg::NTuple{D, Int32}, s) where {D, TP} =
    pos_cell(gp, cg, s)

struct MDBCSymMatrix{D, S, T}
    a11::T
    row1::SVector{D, T}
    col1::SVector{D, T}
    sym::SVector{S, T}
end

@inline Base.zero(::Type{MDBCSymMatrix{D, S, T}}) where {D, S, T} =
    MDBCSymMatrix{D, S, T}(zero(T), zero(SVector{D, T}), zero(SVector{D, T}), zero(SVector{S, T}))

@inline function lanes_sum(A::MDBCSymMatrix{D, S, T}, ::Val{K}) where {D, S, T, K}
    K == 1 && return A
    return MDBCSymMatrix{D, S, T}(
        lanes_sum(A.a11, Val(K)),
        lanes_sum(A.row1, Val(K)),
        lanes_sum(A.col1, Val(K)),
        lanes_sum(A.sym, Val(K)),
    )
end

@inline _mdbc_init_matrix(::Val{2}, ::Type{T}, ::Val{true}) where {T} = zero(MDBCSymMatrix{2, 3, T})
@inline _mdbc_init_matrix(::Val{3}, ::Type{T}, ::Val{true}) where {T} = zero(MDBCSymMatrix{3, 6, T})
@inline _mdbc_init_matrix(::Val{D}, ::Type{T}, ::Val{false}) where {D, T} = zero(SMatrix{D + 1, D + 1, T, (D + 1) * (D + 1)})

@inline _mdbc_to_smatrix(A::SMatrix) = A
@inline function _mdbc_to_smatrix(A::MDBCSymMatrix{2, 3, T}) where {T}
    @inbounds return SMatrix{3, 3, T, 9}(
        A.a11, A.col1[1], A.col1[2],
        A.row1[1], A.sym[1], A.sym[2],
        A.row1[2], A.sym[2], A.sym[3],
    )
end
@inline function _mdbc_to_smatrix(A::MDBCSymMatrix{3, 6, T}) where {T}
    @inbounds return SMatrix{4, 4, T, 16}(
        A.a11, A.col1[1], A.col1[2], A.col1[3],
        A.row1[1], A.sym[1], A.sym[2], A.sym[3],
        A.row1[2], A.sym[2], A.sym[4], A.sym[5],
        A.row1[3], A.sym[3], A.sym[5], A.sym[6],
    )
end

@inline function _mdbc_accum_sym(A::MDBCSymMatrix{2, 3, T}, VⱼWᵢⱼ, Vⱼf, x::SVector{2}) where {T}
    xT = SVector{2, T}(x)
    vw = T(VⱼWᵢⱼ)
    g = T(Vⱼf) * xT
    @inbounds return MDBCSymMatrix{2, 3, T}(
        A.a11 + vw,
        A.row1 - vw * xT,
        A.col1 + g,
        SVector{3, T}(
            A.sym[1] - g[1] * xT[1],
            A.sym[2] - g[1] * xT[2],
            A.sym[3] - g[2] * xT[2],
        ),
    )
end

@inline function _mdbc_accum_sym(A::MDBCSymMatrix{3, 6, T}, VⱼWᵢⱼ, Vⱼf, x::SVector{3}) where {T}
    xT = SVector{3, T}(x)
    vw = T(VⱼWᵢⱼ)
    g = T(Vⱼf) * xT
    @inbounds return MDBCSymMatrix{3, 6, T}(
        A.a11 + vw,
        A.row1 - vw * xT,
        A.col1 + g,
        SVector{6, T}(
            A.sym[1] - g[1] * xT[1],
            A.sym[2] - g[1] * xT[2],
            A.sym[3] - g[1] * xT[3],
            A.sym[4] - g[2] * xT[2],
            A.sym[5] - g[2] * xT[3],
            A.sym[6] - g[3] * xT[3],
        ),
    )
end

# Accumulate the contributions of the fluid particles in the (1-based) index
# range `jlo:jhi` (every `K`-th starting at `lane`) to the ghost node `ref`,
# which lies in the stencil row `row` with `rowcell` the linear index of the
# cell of that row with the node's first coordinate (see `pair_vector`).
# Testing the fluid type before the support predicate lets the compiler
# schedule the type load independently of the distance calculation.
@inline function mdbc_range(b, A::MDBCSymMatrix{D, S, T}, jlo::Int32, jhi::Int32, lane::Int32, ::Val{K}, ref,
                            Pairs, rowcell::Int32, row, s, Density, ParticleType, SimKernel,
                            m₀, Velocity = nothing, InvDensity = nothing, ::Val{FluidOnly} = Val(false),
                            vel_rho = nothing) where {D, S, T, K, FluidOnly}
    (; h⁻¹, H²) = SimKernel
    j = jlo + lane
    @inbounds while j <= jhi
        xᵢⱼ  = pair_vector(Pairs, ref, j, rowcell, row, s)
        xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
        if FluidOnly || ParticleType[j] == Fluid
            if xᵢⱼ² <= H²
                dᵢⱼ = sqrt(xᵢⱼ²)
                q   = dᵢⱼ * h⁻¹ # in [0, 2]: the guard above enforces xᵢⱼ² <= H² = (2h)²
                if Velocity !== nothing && vel_rho !== nothing
                    vⱼ, ρⱼ = load_neighbor_vel_rho(vel_rho, Velocity, Density, j)
                else
                    ρⱼ = Density[j]
                end

                Wᵢⱼ, radial_factor = SPHKernels.kernel_value_and_radial_factor(SimKernel, q, dᵢⱼ)
                ∇ᵢWᵢⱼ = radial_factor * xᵢⱼ

                Vⱼ    = divide_by_density(m₀, InvDensity, j, ρⱼ)
                VⱼWᵢⱼ = Vⱼ * Wᵢⱼ

                if Velocity !== nothing && vel_rho !== nothing
                    b = mdbc_accumulate_vel(b, m₀, Wᵢⱼ, ∇ᵢWᵢⱼ, VⱼWᵢⱼ, Vⱼ, vⱼ)
                else
                    b = mdbc_accumulate(b, m₀, Wᵢⱼ, ∇ᵢWᵢⱼ, VⱼWᵢⱼ, Vⱼ, Velocity, j)
                end

                A = _mdbc_accum_sym(A, VⱼWᵢⱼ, Vⱼ * radial_factor, xᵢⱼ)
            end
        end
        j += Int32(K)
    end
    return b, A
end

@inline function mdbc_range(b, A::SMatrix{DP, DP, T}, jlo::Int32, jhi::Int32, lane::Int32, ::Val{K}, ref,
                            Pairs, rowcell::Int32, row, s, Density, ParticleType, SimKernel,
                            m₀, Velocity = nothing, InvDensity = nothing, ::Val{FluidOnly} = Val(false),
                            vel_rho = nothing) where {K, DP, T, FluidOnly}
    (; h⁻¹, H²) = SimKernel
    j = jlo + lane
    @inbounds while j <= jhi
        xᵢⱼ  = pair_vector(Pairs, ref, j, rowcell, row, s)
        xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
        if FluidOnly || ParticleType[j] == Fluid
            if xᵢⱼ² <= H²
                dᵢⱼ = sqrt(xᵢⱼ²)
                q   = dᵢⱼ * h⁻¹ # in [0, 2]: the guard above enforces xᵢⱼ² <= H² = (2h)²
                if Velocity !== nothing && vel_rho !== nothing
                    vⱼ, ρⱼ = load_neighbor_vel_rho(vel_rho, Velocity, Density, j)
                else
                    ρⱼ = Density[j]
                end

                Wᵢⱼ, ∇ᵢWᵢⱼ = SPHKernels.kernel_value_and_gradient(SimKernel, q, xᵢⱼ, dᵢⱼ)

                Vⱼ    = divide_by_density(m₀, InvDensity, j, ρⱼ)
                VⱼWᵢⱼ = Vⱼ * Wᵢⱼ

                xⱼᵢ          = -xᵢⱼ
                first_column = SVector{DP, T}(VⱼWᵢⱼ, (Vⱼ * ∇ᵢWᵢⱼ)...)
                if Velocity !== nothing && vel_rho !== nothing
                    b = mdbc_accumulate_vel(b, m₀, Wᵢⱼ, ∇ᵢWᵢⱼ, VⱼWᵢⱼ, Vⱼ, vⱼ)
                else
                    b = mdbc_accumulate(b, m₀, Wᵢⱼ, ∇ᵢWᵢⱼ, VⱼWᵢⱼ, Vⱼ, Velocity, j)
                end
                A += first_column * SVector{DP, T}(one(T), xⱼᵢ...)'
            end
        end
        j += Int32(K)
    end
    return b, A
end

@inline mdbc_ghost_rel(ref::PosCell, gp, cg, s, ::Type{T}) where {T} = ref.rel
@inline mdbc_ghost_rel(ref::SVector{D, T}, gp::SVector{D, TP}, cg::NTuple{D, Int32}, s, ::Type{T}) where {D, TP, T} =
    SVector{D, T}(gp - cell_anchor(cg, s, TP))

# Visit the (2Rx+1)*(2R+1)^(D-1) cells around the ghost node (Rx the x-reach and
# R the reach of axes 2..D of the grid).
# Ghost nodes may lie outside the particle grid, so every row is range
# checked. `lg` are the local cell coordinates of the node; the row's
# `rowcell` for `pair_vector` is the (possibly virtual, never dereferenced)
# linear index of the cell of the row with the node's first coordinate.
@inline function mdbc_rows(b, A, ref, gp, cg, lg, grid::CellGrid{2}, CellStart, Pairs, s,
                           Density, ParticleType, SimKernel, m₀, lane, lanes::Val, Velocity = nothing, InvDensity = nothing,
                           fluid_only::Val = Val(false), vel_rho = nothing,
                           cell_overflow = nothing, ::Val{SphClip} = Val(false)) where {SphClip}
    T = eltype(Density)
    n1, n2 = grid.dims
    R   = reach(grid)
    Rx  = x_reach(grid)
    use_clip = SphClip && cell_overflow !== nothing
    rel = use_clip ? mdbc_ghost_rel(ref, gp, cg, s, T) : zero(SVector{2, T})
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    xlo_box = max(lg[1] - Rx, Int32(0))
    xhi_box = min(lg[1] + Rx, n1 - Int32(1))
    @inbounds if xlo_box <= xhi_box
        for dy in -R:R
            ly = lg[2] + dy
            if (ly >= Int32(0)) & (ly < n2)
                xlo = xlo_box
                xhi = xhi_box
                if use_clip
                    dx_lo, dx_hi = spherical_row_xbounds(grid, CellRow(Int32(0), dy, Int32(0)), rel, s, SimKernel.H, SimKernel.H², SimKernel.H⁻¹, δ_ov)
                    dx_lo > dx_hi && continue
                    xlo = max(lg[1] + dx_lo, Int32(0))
                    xhi = min(lg[1] + dx_hi, n1 - Int32(1))
                    xlo <= xhi || continue
                end
                row0    = Int32(1) + xlo + n1 * ly
                jlo     = CellStart[row0] + Int32(1)
                jhi     = CellStart[row0 + (xhi - xlo) + Int32(1)]
                if jlo <= jhi
                    rowcell = row0 + (lg[1] - xlo)
                    b, A = mdbc_range(b, A, jlo, jhi, lane, lanes, ref, Pairs, rowcell, CellRow(Int32(0), dy, Int32(0)),
                                      s, Density, ParticleType, SimKernel, m₀, Velocity, InvDensity, fluid_only, vel_rho)
                end
            end
        end
    end
    return b, A
end

@inline function mdbc_rows(b, A, ref, gp, cg, lg, grid::CellGrid{3}, CellStart, Pairs, s,
                           Density, ParticleType, SimKernel, m₀, lane, lanes::Val, Velocity = nothing, InvDensity = nothing,
                           fluid_only::Val = Val(false), vel_rho = nothing,
                           cell_overflow = nothing, ::Val{SphClip} = Val(false)) where {SphClip}
    T = eltype(Density)
    n1, n2, n3 = grid.dims
    R   = reach(grid)
    Rx  = x_reach(grid)
    use_clip = SphClip && cell_overflow !== nothing
    rel = use_clip ? mdbc_ghost_rel(ref, gp, cg, s, T) : zero(SVector{3, T})
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    xlo_box = max(lg[1] - Rx, Int32(0))
    xhi_box = min(lg[1] + Rx, n1 - Int32(1))
    @inbounds if xlo_box <= xhi_box
        for dz in -R:R
            lz = lg[3] + dz
            if (lz >= Int32(0)) & (lz < n3)
                for dy in -R:R
                    ly = lg[2] + dy
                    if (ly >= Int32(0)) & (ly < n2)
                        xlo = xlo_box
                        xhi = xhi_box
                        if use_clip
                            dx_lo, dx_hi = spherical_row_xbounds(grid, CellRow(Int32(0), dy, dz), rel, s, SimKernel.H, SimKernel.H², SimKernel.H⁻¹, δ_ov)
                            dx_lo > dx_hi && continue
                            xlo = max(lg[1] + dx_lo, Int32(0))
                            xhi = min(lg[1] + dx_hi, n1 - Int32(1))
                            xlo <= xhi || continue
                        end
                        row0    = Int32(1) + xlo + n1 * (ly + n2 * lz)
                        jlo     = CellStart[row0] + Int32(1)
                        jhi     = CellStart[row0 + (xhi - xlo) + Int32(1)]
                        if jlo <= jhi
                            rowcell = row0 + (lg[1] - xlo)
                            b, A = mdbc_range(b, A, jlo, jhi, lane, lanes, ref, Pairs, rowcell, CellRow(Int32(0), dy, dz),
                                              s, Density, ParticleType, SimKernel, m₀, Velocity, InvDensity, fluid_only, vel_rho)
                        end
                    end
                end
            end
        end
    end
    return b, A
end

@inline function mdbc_rows(b, A, ref, gp, cg, lg, grid::YMajorCellGrid{R, Rx}, CellStart, Pairs, s,
                           Density, ParticleType, SimKernel, m₀, lane, lanes::Val, Velocity = nothing, InvDensity = nothing,
                           fluid_only::Val = Val(false), vel_rho = nothing,
                           cell_overflow = nothing, ::Val{SphClip} = Val(false)) where {R, Rx, SphClip}
    T = eltype(Density)
    n1, n2, n3 = grid.dims
    use_clip = SphClip && cell_overflow !== nothing
    rel = use_clip ? mdbc_ghost_rel(ref, gp, cg, s, T) : zero(SVector{3, T})
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    xlo_box = max(lg[1] - Int32(Rx), Int32(0))
    xhi_box = min(lg[1] + Int32(Rx), n1 - Int32(1))
    @inbounds if xlo_box <= xhi_box
        for dz in -Int32(R):Int32(R)
            lz = lg[3] + dz
            if (lz >= Int32(0)) & (lz < n3)
                for dy in -Int32(R):Int32(R)
                    ly = lg[2] + dy
                    if (ly >= Int32(0)) & (ly < n2)
                        xlo = xlo_box
                        xhi = xhi_box
                        if use_clip
                            dx_lo, dx_hi = spherical_row_xbounds(grid, CellRow(Int32(0), dy, dz), rel, s, SimKernel.H, SimKernel.H², SimKernel.H⁻¹, δ_ov)
                            dx_lo > dx_hi && continue
                            xlo = max(lg[1] + dx_lo, Int32(0))
                            xhi = min(lg[1] + dx_hi, n1 - Int32(1))
                            xlo <= xhi || continue
                        end
                        row0    = Int32(1) + xlo + n1 * (lz + n3 * ly)
                        jlo     = CellStart[row0] + Int32(1)
                        jhi     = CellStart[row0 + (xhi - xlo) + Int32(1)]
                        if jlo <= jhi
                            rowcell = row0 + (lg[1] - xlo)
                            b, A = mdbc_range(b, A, jlo, jhi, lane, lanes, ref, Pairs, rowcell, CellRow(Int32(0), dy, dz),
                                              s, Density, ParticleType, SimKernel, m₀, Velocity, InvDensity, fluid_only, vel_rho)
                        end
                    end
                end
            end
        end
    end
    return b, A
end

@inline function mdbc_rows(b, A, ref, gp, cg, lg, grid::SplitXCellGrid{D, R, Rx}, CellStart, Pairs, s,
                           Density, ParticleType, SimKernel, m₀, lane, lanes::Val, Velocity = nothing, InvDensity = nothing,
                           fluid_only::Val = Val(false), vel_rho = nothing,
                           cell_overflow = nothing, ::Val{SphClip} = Val(false)) where {D, R, Rx, SphClip}
    T = eltype(Density)
    n1 = grid.dims[1]
    n2 = grid.dims[2]
    n3 = D == 3 ? grid.dims[3] : Int32(1)
    use_clip = SphClip && cell_overflow !== nothing
    rel = use_clip ? mdbc_ghost_rel(ref, gp, cg, s, T) : zero(SVector{D, T})
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    xlo_box = max(lg[1] - Int32(Rx), Int32(0))
    xhi_box = min(lg[1] + Int32(Rx), n1 - Int32(1))
    z0_lo = grid.is_left ? Int32(0) : grid.split_lx
    z0_hi = grid.is_left ? (grid.split_lx - Int32(1)) : (n1 - Int32(1))
    z1_lo = grid.is_left ? grid.split_lx : Int32(0)
    z1_hi = grid.is_left ? (n1 - Int32(1)) : (grid.split_lx - Int32(1))
    dz_lo = D == 3 ? -Int32(R) : Int32(0)
    dz_hi = D == 3 ? Int32(R) : Int32(0)
    @inbounds if xlo_box <= xhi_box
        for dz in dz_lo:dz_hi
            lz = D == 3 ? (lg[3] + dz) : Int32(0)
            if D == 2 || ((lz >= Int32(0)) & (lz < n3))
                for dy in -Int32(R):Int32(R)
                    ly = lg[2] + dy
                    if (ly >= Int32(0)) & (ly < n2)
                        xlo = xlo_box
                        xhi = xhi_box
                        if use_clip
                            dx_lo, dx_hi = spherical_row_xbounds(grid, CellRow(Int32(0), dy, dz), rel, s, SimKernel.H, SimKernel.H², SimKernel.H⁻¹, δ_ov)
                            dx_lo > dx_hi && continue
                            xlo = max(lg[1] + dx_lo, Int32(0))
                            xhi = min(lg[1] + dx_hi, n1 - Int32(1))
                            xlo <= xhi || continue
                        end
                        row_idx = D == 3 ? (ly + n2 * lz) : ly
                        a0 = max(xlo, z0_lo); e0 = min(xhi, z0_hi)
                        if a0 <= e0
                            base0 = Int32(1) + grid.w0 * row_idx
                            jlo = CellStart[base0 + (a0 - z0_lo)] + Int32(1)
                            jhi = CellStart[base0 + (e0 - z0_lo) + Int32(1)]
                            if jlo <= jhi
                                rowcell = base0 + (lg[1] - z0_lo)
                                b, A = mdbc_range(b, A, jlo, jhi, lane, lanes, ref, Pairs, rowcell, CellRow(Int32(0), dy, dz),
                                                  s, Density, ParticleType, SimKernel, m₀, Velocity, InvDensity, fluid_only, vel_rho)
                            end
                        end
                        a1 = max(xlo, z1_lo); e1 = min(xhi, z1_hi)
                        if a1 <= e1
                            base1 = grid.ncells0 + Int32(1) + grid.w1 * row_idx
                            jlo = CellStart[base1 + (a1 - z1_lo)] + Int32(1)
                            jhi = CellStart[base1 + (e1 - z1_lo) + Int32(1)]
                            if jlo <= jhi
                                rowcell = base1 + (lg[1] - z1_lo)
                                b, A = mdbc_range(b, A, jlo, jhi, lane, lanes, ref, Pairs, rowcell, CellRow(Int32(0), dy, dz),
                                                  s, Density, ParticleType, SimKernel, m₀, Velocity, InvDensity, fluid_only, vel_rho)
                            end
                        end
                    end
                end
            end
        end
    end
    return b, A
end

@inline function mdbc_rows(b, A, ref, gp, cg::NTuple{3, Int32}, lg, grid::LoadedBrickGrid{3, R, Rx}, CellStart, Pairs, s,
                           Density, ParticleType, SimKernel, m₀, lane, lanes::Val, Velocity = nothing, InvDensity = nothing,
                           fluid_only::Val = Val(false), vel_rho = nothing,
                           cell_overflow = nothing, ::Val{SphClip} = Val(false)) where {R, Rx, SphClip}
    T = eltype(Density)
    use_clip = SphClip && cell_overflow !== nothing
    rel = use_clip ? mdbc_ghost_rel(ref, gp, cg, s, T) : zero(SVector{3, T})
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    nb = ghost_brick_neighborhood(grid, cg)
    @inbounds for dz in -Int32(R):Int32(R)
        for dy in -Int32(R):Int32(R)
            b0, b1, row_local_off = brick_row_bricks(grid, nb, dy, dz)
            row_has_fluid_bricks(b0, b1) || continue
            dx_lo = -Int32(Rx)
            dx_hi = Int32(Rx)
            row = CellRow(Int32(0), dy, dz)
            if use_clip
                dx_lo, dx_hi = spherical_row_xbounds(grid, row, rel, s, SimKernel.H, SimKernel.H², SimKernel.H⁻¹, δ_ov)
                dx_lo > dx_hi && continue
            end
            for piece in Int32(0):Int32(1)
                jlo, jhi, rowcell = brick_piece_range(grid, CellStart, nb, b0, b1, row_local_off, dx_lo, dx_hi, piece, Val(1))
                if jlo <= jhi
                    b, A = mdbc_range(b, A, jlo, jhi, lane, lanes, ref, Pairs, rowcell, row,
                                      s, Density, ParticleType, SimKernel, m₀, Velocity, InvDensity, fluid_only, vel_rho)
                end
            end
        end
    end
    return b, A
end

# GhostNormals remains in the initial body frame, including across reordering.
@inline floating_ghost_offset(::Nothing, offset, i) = offset
@inline function floating_ghost_offset(pose::NamedTuple, offset::SVector{2,T}, i) where T
    @inbounds b = pose.body[pose.groups[i]]
    @inbounds angle = pose.angle[b] + (pose.turn === nothing ? zero(T) : pose.turn[b])
    s, c = sincos(angle)
    return SVector(c * offset[1] - s * offset[2], s * offset[1] + c * offset[2])
end
@inline function floating_ghost_offset(pose::NamedTuple, offset::SVector{3,T}, i) where T
    @inbounds q = pose.orientation[pose.body[pose.groups[i]]]
    axis = SVector(q[2], q[3], q[4])
    turn = 2cross(axis, offset)
    return offset + q[1] * turn + cross(axis, turn)
end

#---------------------------------------------------------------
# Cached stationary mDBC ghost query geometry (refreshed on rebuild)
#---------------------------------------------------------------

# Sentinel bit (bit 31) marking Moving/Floating ghost entries in a hybrid
# GhostQueryCache. Valid row masks occupy bits 0..30 (up to 31 rows, covering
# 2D R <= 15 and 3D R <= 2 / 25 rows).
const GHOST_CACHE_DYNAMIC_MASK = UInt32(0x80000000)

struct GhostQueryMeta{D}
    lg::NTuple{D, Int32}
    row_mask::UInt32
end

struct GhostQueryCache{D, T, RefV, DiffV, MetaV, DynV}
    ref::RefV
    diff::DiffV
    meta::MetaV
    dynamic_owners::DynV
end
GhostQueryCache{D, T}(ref::RefV, diff::DiffV, meta::MetaV, dynamic_owners::DynV = nothing) where {D, T, RefV, DiffV, MetaV, DynV} =
    GhostQueryCache{D, T, RefV, DiffV, MetaV, DynV}(ref, diff, meta, dynamic_owners)
Adapt.adapt_structure(to, c::GhostQueryCache{D, T}) where {D, T} =
    GhostQueryCache{D, T}(Adapt.adapt(to, c.ref), Adapt.adapt(to, c.diff), Adapt.adapt(to, c.meta), Adapt.adapt(to, c.dynamic_owners))

function GhostQueryCache{D, T}(nghost::Integer; pos_cells::Bool = false,
                               dynamic_owners::Union{Nothing, AbstractVector{Int32}} = nothing) where {D, T}
    RefT = pos_cells ? PosCell{D, T} : SVector{D, T}
    dyn_dev = dynamic_owners === nothing ? nothing : CuVector{Int32}(dynamic_owners)
    return GhostQueryCache{D, T}(
        CuVector{RefT}(undef, nghost),
        CuVector{SVector{D, T}}(undef, nghost),
        CuVector{GhostQueryMeta{D}}(undef, nghost),
        dyn_dev,
    )
end

@inline _ghost_owner_index(::Nothing, idx::Int32) = idx
@inline _ghost_owner_index(owners::AbstractVector{Int32}, idx::Int32) = @inbounds owners[idx]

@inline load_cached_ghost_ref(refs::AbstractVector{<:PosCell}, g::Integer) = load_pos_cell(refs, g)
@inline load_cached_ghost_ref(refs::AbstractVector, g::Integer) = @inbounds refs[g]

@inline cached_ghost_rel(ref::PosCell, lg, grid, s, ::Type{T}) where {T} = ref.rel
@inline function cached_ghost_rel(ref::SVector{D, T}, lg::NTuple{D, Int32}, grid::AbstractCellGrid{D}, s, ::Type{T}) where {D, T}
    orig = _grid_origin(grid)
    cg = ntuple(d -> lg[d] + orig[d], Val(D))
    return SVector{D, T}(ref - cell_anchor(cg, s, T))
end

@inline function range_has_fluid(ParticleType, jlo::Int32, jhi::Int32, ::Val{FluidOnly}) where {FluidOnly}
    jlo <= jhi || return false
    FluidOnly && return true
    @inbounds for j in jlo:jhi
        ParticleType[j] == Fluid && return true
    end
    return false
end

@inline function row_has_fluid(CellStart, ParticleType, row0::Int32, span::Int32, ::Val{FluidOnly}) where {FluidOnly}
    @inbounds begin
        jlo = CellStart[row0] + Int32(1)
        jhi = CellStart[row0 + span + Int32(1)]
        return range_has_fluid(ParticleType, jlo, jhi, Val(FluidOnly))
    end
end

function refresh_ghost_query_cache_kernel!(cache::GhostQueryCache{D, T}, Position, Pairs,
                                           GhostPoints, GhostIndex, ParticleType, CellStart, gridarg,
                                           SimKernel, ::Val{Compact}, ::Val{FluidOnly}, nghost::Int32) where {D, T, Compact, FluidOnly}
    g = thread_index()
    g > nghost && return nothing
    grid = load_grid(gridarg)
    @inbounds begin
        i = GhostIndex[g]
        type_i = ParticleType[i]
        if type_i == Frozen
            cache.meta[g] = GhostQueryMeta{D}(ntuple(_ -> Int32(0), Val(D)), UInt32(0))
            cache.diff[g] = zero(SVector{D, T})
            return nothing
        elseif type_i != Fixed
            # Moving and Floating ghosts update their position every stage and use
            # the dynamic neighborhood path while Fixed tank walls stay cached.
            cache.meta[g] = GhostQueryMeta{D}(ntuple(_ -> Int32(0), Val(D)), GHOST_CACHE_DYNAMIC_MASK)
            cache.diff[g] = zero(SVector{D, T})
            return nothing
        end
        slot = Compact ? g : i
        gp = GhostPoints[slot]
        s = cell_size(grid, SimKernel.H)
        cg = cell_coords(gp, bin_scale(grid, SimKernel.H⁻¹))
        orig = _grid_origin(grid)
        lg = ntuple(d -> cg[d] - orig[d], Val(D))
        cache.ref[g] = mdbc_reference(Pairs, gp, cg, s)
        cache.diff[g] = SVector{D, T}(Position[i] - gp)

        mask = UInt32(0)
        R = reach(grid)
        Rx = x_reach(grid)
        W = Int32(2) * R + Int32(1)
        if grid isa LoadedBrickGrid{3}
            nb = ghost_brick_neighborhood(grid, cg)
            for dz in -R:R
                for dy in -R:R
                    b0, b1, row_local_off = brick_row_bricks(grid, nb, dy, dz)
                    row_has_fluid_bricks(b0, b1) || continue
                    has_f = false
                    for piece in Int32(0):Int32(1)
                        jlo, jhi, _ = brick_piece_range(grid, CellStart, nb, b0, b1, row_local_off, -Rx, Rx, piece, Val(1))
                        if range_has_fluid(ParticleType, jlo, jhi, Val(FluidOnly))
                            has_f = true
                            break
                        end
                    end
                    if has_f
                        mask |= UInt32(1) << ((dy + R) + W * (dz + R))
                    end
                end
            end
        else
            n1 = grid.dims[1]
            xlo = max(lg[1] - Rx, Int32(0))
            xhi = min(lg[1] + Rx, n1 - Int32(1))
            if xlo <= xhi
                span = xhi - xlo
                if D == 2
                    n2 = grid.dims[2]
                    for dy in -R:R
                        ly = lg[2] + dy
                        if (ly >= Int32(0)) & (ly < n2)
                            row0 = Int32(1) + xlo + n1 * ly
                            if row_has_fluid(CellStart, ParticleType, row0, span, Val(FluidOnly))
                                mask |= UInt32(1) << (dy + R)
                            end
                        end
                    end
                else
                    n2, n3 = grid.dims[2], grid.dims[3]
                    for dz in -R:R
                        lz = lg[3] + dz
                        if (lz >= Int32(0)) & (lz < n3)
                            for dy in -R:R
                                ly = lg[2] + dy
                                if (ly >= Int32(0)) & (ly < n2)
                                    row0 = Int32(1) + xlo + n1 * (ly + n2 * lz)
                                    if row_has_fluid(CellStart, ParticleType, row0, span, Val(FluidOnly))
                                        mask |= UInt32(1) << ((dy + R) + W * (dz + R))
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        cache.meta[g] = GhostQueryMeta{D}(lg, mask)
    end
    return nothing
end

function launch_refresh_ghost_query_cache!(cache::GhostQueryCache{D, T}, Position, GhostPoints, GhostIndex,
                                           ParticleType, CellStart, grid, SimKernel;
                                           pos_cells = nothing, compact_ghosts::Val = Val(false),
                                           fluid_only::Val = Val(false)) where {D, T}
    n = length(GhostIndex)
    n == 0 && return nothing
    length(cache.meta) == n || throw(DimensionMismatch("GhostQueryCache length does not match GhostIndex"))
    Pairs = pos_cells === nothing ? Position : pos_cells
    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n, ELEMENTWISE_THREADS) refresh_ghost_query_cache_kernel!(
        cache, Position, Pairs, GhostPoints, GhostIndex, ParticleType, CellStart, grid,
        SimKernel, compact_ghosts, fluid_only, Int32(n))
    return nothing
end

@inline function mdbc_rows_cached(b, A, ref, lg::NTuple{2, Int32}, row_mask::UInt32,
                                  grid::CellGrid{2, R, Rx}, CellStart, Pairs, s,
                                  Density, ParticleType, SimKernel, m₀, lane, lanes::Val,
                                  Velocity = nothing, InvDensity = nothing,
                                  fluid_only::Val = Val(false), vel_rho = nothing,
                                  cell_overflow = nothing, ::Val{SphClip} = Val(false)) where {R, Rx, SphClip}
    T = eltype(Density)
    n1 = grid.dims[1]
    use_clip = SphClip && cell_overflow !== nothing
    rel = use_clip ? cached_ghost_rel(ref, lg, grid, s, T) : zero(SVector{2, T})
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    xlo_box = max(lg[1] - Int32(Rx), Int32(0))
    xhi_box = min(lg[1] + Int32(Rx), n1 - Int32(1))
    mask = row_mask
    @inbounds while mask != UInt32(0)
        bit = Int32(trailing_zeros(mask))
        mask &= mask - UInt32(1)
        dy = bit - Int32(R)
        ly = lg[2] + dy
        xlo = xlo_box
        xhi = xhi_box
        if use_clip
            dx_lo, dx_hi = spherical_row_xbounds(grid, CellRow(Int32(0), dy, Int32(0)), rel, s, SimKernel.H, SimKernel.H², SimKernel.H⁻¹, δ_ov)
            dx_lo > dx_hi && continue
            xlo = max(lg[1] + dx_lo, Int32(0))
            xhi = min(lg[1] + dx_hi, n1 - Int32(1))
            xlo <= xhi || continue
        end
        row0 = Int32(1) + xlo + n1 * ly
        jlo = CellStart[row0] + Int32(1)
        jhi = CellStart[row0 + (xhi - xlo) + Int32(1)]
        if jlo <= jhi
            rowcell = row0 + (lg[1] - xlo)
            b, A = mdbc_range(b, A, jlo, jhi, lane, lanes, ref, Pairs, rowcell, CellRow(Int32(0), dy, Int32(0)),
                              s, Density, ParticleType, SimKernel, m₀, Velocity, InvDensity, fluid_only, vel_rho)
        end
    end
    return b, A
end

@inline function _warp_or_u32(m::UInt32)
    m |= CUDA.shfl_xor_sync(FULL_MASK, m, Int32(16))
    m |= CUDA.shfl_xor_sync(FULL_MASK, m, Int32(8))
    m |= CUDA.shfl_xor_sync(FULL_MASK, m, Int32(4))
    m |= CUDA.shfl_xor_sync(FULL_MASK, m, Int32(2))
    m |= CUDA.shfl_xor_sync(FULL_MASK, m, Int32(1))
    return m
end

@inline function mdbc_rows_cached(b, A, ref, lg::NTuple{3, Int32}, row_mask::UInt32,
                                  grid::CellGrid{3, R, Rx}, CellStart, Pairs, s,
                                  Density, ParticleType, SimKernel, m₀, lane, lanes::Val,
                                  Velocity = nothing, InvDensity = nothing,
                                  fluid_only::Val = Val(false), vel_rho = nothing,
                                  cell_overflow = nothing, ::Val{SphClip} = Val(false)) where {R, Rx, SphClip}
    T = eltype(Density)
    n1, n2 = grid.dims[1], grid.dims[2]
    W_u = UInt32(2 * R + 1)
    use_clip = SphClip && cell_overflow !== nothing
    rel = use_clip ? cached_ghost_rel(ref, lg, grid, s, T) : zero(SVector{3, T})
    # Walk the union mask across the warp so all 32 lanes evaluate the same
    # (dy, dz) plane in lockstep (preserving L1/L2 spatial locality), while
    # each lane still skips rows absent from its own `row_mask`.
    wmask = _warp_or_u32(row_mask)
    @inbounds while wmask != UInt32(0)
        bit_u = UInt32(trailing_zeros(wmask))
        wmask &= wmask - UInt32(1)
        if (row_mask & (UInt32(1) << bit_u)) != UInt32(0)
            dz_u = Base.udiv_int(bit_u, W_u)
            dy_u = bit_u - dz_u * W_u
            dz = reinterpret(Int32, dz_u) - Int32(R)
            dy = reinterpret(Int32, dy_u) - Int32(R)
            ly = lg[2] + dy
            lz = lg[3] + dz
            if use_clip
                δ_row = load_slab_overflow(cell_overflow, lz, T, Val(false))
                dx_lo, dx_hi = spherical_row_xbounds(grid, CellRow(Int32(0), dy, dz), rel, s, SimKernel.H, SimKernel.H², SimKernel.H⁻¹, δ_row)
                dx_lo > dx_hi && continue
                xlo = max(lg[1] + dx_lo, Int32(0))
                xhi = min(lg[1] + dx_hi, n1 - Int32(1))
            else
                xlo = max(lg[1] - Int32(Rx), Int32(0))
                xhi = min(lg[1] + Int32(Rx), n1 - Int32(1))
            end
            xlo <= xhi || continue
            row0 = Int32(1) + xlo + n1 * (ly + n2 * lz)
            jlo = CellStart[row0] + Int32(1)
            jhi = CellStart[row0 + (xhi - xlo) + Int32(1)]
            if jlo <= jhi
                rowcell = row0 + (lg[1] - xlo)
                b, A = mdbc_range(b, A, jlo, jhi, lane, lanes, ref, Pairs, rowcell, CellRow(Int32(0), dy, dz),
                                  s, Density, ParticleType, SimKernel, m₀, Velocity, InvDensity, fluid_only, vel_rho)
            end
        end
    end
    return b, A
end

@inline function mdbc_rows_cached(b, A, ref, lg::NTuple{3, Int32}, row_mask::UInt32,
                                  grid::LoadedBrickGrid{3, R, Rx}, CellStart, Pairs, s,
                                  Density, ParticleType, SimKernel, m₀, lane, lanes::Val,
                                  Velocity = nothing, InvDensity = nothing,
                                  fluid_only::Val = Val(false), vel_rho = nothing,
                                  cell_overflow = nothing, ::Val{SphClip} = Val(false)) where {R, Rx, SphClip}
    T = eltype(Density)
    W_u = UInt32(2 * R + 1)
    use_clip = SphClip && cell_overflow !== nothing
    rel = use_clip ? cached_ghost_rel(ref, lg, grid, s, T) : zero(SVector{3, T})
    orig = grid.meta.origin
    cg = (lg[1] + orig[1], lg[2] + orig[2], lg[3] + orig[3])
    nb = ghost_brick_neighborhood(grid, cg)
    wmask = _warp_or_u32(row_mask)
    @inbounds while wmask != UInt32(0)
        bit_u = UInt32(trailing_zeros(wmask))
        wmask &= wmask - UInt32(1)
        if (row_mask & (UInt32(1) << bit_u)) != UInt32(0)
            dz_u = Base.udiv_int(bit_u, W_u)
            dy_u = bit_u - dz_u * W_u
            dz = reinterpret(Int32, dz_u) - Int32(R)
            dy = reinterpret(Int32, dy_u) - Int32(R)
            dx_lo = -Int32(Rx)
            dx_hi = Int32(Rx)
            row = CellRow(Int32(0), dy, dz)
            if use_clip
                δ_row = load_slab_overflow(cell_overflow, lg[3] + dz, T, Val(false))
                dx_lo, dx_hi = spherical_row_xbounds(grid, row, rel, s, SimKernel.H, SimKernel.H², SimKernel.H⁻¹, δ_row)
                dx_lo > dx_hi && continue
            end
            b0, b1, row_local_off = brick_row_bricks(grid, nb, dy, dz, dx_lo, dx_hi)
            row_has_fluid_bricks(b0, b1) || continue
            jlo0, jhi0, rowcell0 = brick_piece_range(grid, CellStart, nb, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(1))
            if jlo0 <= jhi0
                b, A = mdbc_range(b, A, jlo0, jhi0, lane, lanes, ref, Pairs, rowcell0, row,
                                  s, Density, ParticleType, SimKernel, m₀, Velocity, InvDensity, fluid_only, vel_rho)
            end
            if b1 != Int32(0)
                jlo1, jhi1, rowcell1 = brick_piece_range(grid, CellStart, nb, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(1))
                if jlo1 <= jhi1
                    b, A = mdbc_range(b, A, jlo1, jhi1, lane, lanes, ref, Pairs, rowcell1, row,
                                      s, Density, ParticleType, SimKernel, m₀, Velocity, InvDensity, fluid_only, vel_rho)
                end
            end
        end
    end
    return b, A
end

# Thread group `g` (its `K` lanes) handles the `g`-th ghost node owner of
# `GhostIndex`, so the launch covers only boundary particles with a ghost
# node, contiguously: no half empty warps from the fluid particles that are
# interleaved with them in cell order. `Position` and `GhostPoints` are in the
# position precision `TP`, `Pairs` is the pair source (see `pair_vector`).
function mdbc_kernel!(Density::AbstractVector{T}, Position::AbstractVector{SVector{D, TP}}, Pairs,
                      GhostPoints, GhostIndex, ParticleType, CellStart, gridarg, step,
                      SimKernel, SimConstants, InvDensity, Pressure, ::Val{K}, ::Val{Compact}, nghost::Int32, periodicity, GhostNormals, periodic_bounds, ::Val{ResetDry}, floating_pose = nothing,
                      fluid_only::Val = Val(false), vel_rho = nothing, Velocity = nothing,
                      cell_overflow = nothing, sph_clip::Val = Val(false), ghost_cache = nothing,
                      owner_subset = nothing) where {D, T, TP, K, Compact, ResetDry}
    step_active(step) || return nothing
    grid = load_grid(gridarg)
    t    = thread_index()
    idx  = (t - Int32(1)) ÷ Int32(K) + Int32(1)
    lane = (t - Int32(1)) % Int32(K)

    DP = D + 1
    (; m₀, ρ₀, c₀) = SimConstants
    s = cell_size(grid, SimKernel.H)

    b = zero(SVector{DP, T})
    A = _mdbc_init_matrix(Val(D), T, Val(SPHKernels.has_radial_gradient(SimKernel)))

    g     = Int32(1)
    i     = Int32(1)
    gp    = zero(SVector{D, TP})
    valid = idx <= nghost
    @inbounds if valid
        g = _ghost_owner_index(owner_subset, idx)
        i = GhostIndex[g]
        valid = ParticleType[i] != Frozen
        if valid
            if ghost_cache !== nothing
                meta = ghost_cache.meta[g]
                if meta.row_mask == GHOST_CACHE_DYNAMIC_MASK
                    valid = false
                end
            else
                gp = GhostPoints[Compact ? g : i]
                # A translating mDBC wall keeps its ghost offset in the wall frame.
                if GhostNormals !== nothing && ParticleType[i] == Moving
                    gp = Position[i] + SVector{D, TP}(GhostNormals[Compact ? g : i])
                elseif GhostNormals !== nothing && ParticleType[i] == Floating
                    gp = Position[i] + SVector{D,TP}(floating_ghost_offset(floating_pose,GhostNormals[Compact ? g : i],i))
                end
                b, A = mdbc_neighborhood(b, A, gp, Pairs, Position, grid, CellStart, s,
                    Density, ParticleType, SimKernel, m₀, lane, Val(K), nothing, InvDensity, periodicity, periodic_bounds, fluid_only, nothing, cell_overflow, sph_clip)
            end
        end
    end
    if ghost_cache !== nothing
        # All 32 warp lanes enter `mdbc_rows_cached` uniformly so `_warp_or_u32`
        # never executes on a divergent warp mask.
        row_mask_i = valid ? (@inbounds ghost_cache.meta[g].row_mask) : UInt32(0)
        if _warp_or_u32(row_mask_i) != UInt32(0)
            ref = valid ? load_cached_ghost_ref(ghost_cache.ref, g) : zero(eltype(ghost_cache.ref))
            lg = valid ? (@inbounds ghost_cache.meta[g].lg) : ntuple(_ -> Int32(0), Val(D))
            b, A = mdbc_rows_cached(b, A, ref, lg, row_mask_i, grid, CellStart, Pairs, s,
                Density, ParticleType, SimKernel, m₀, lane, Val(K), nothing, InvDensity, fluid_only, nothing, cell_overflow, sph_clip)
        end
    end

    if K > 1
        b = lanes_sum(b, Val(K))
        A = lanes_sum(A, Val(K))
    end

    # Density correction (mirrors ApplyMDBCCorrection of the CPU code)
    # https://github.com/DualSPHysics/DualSPHysics/blob/f4fa76ad5083873fa1c6dd3b26cdce89c55a9aeb/src/source/JSphCpu_mdbc.cpp#L347
    @inbounds if valid & (lane == Int32(0))
        A_mat = _mdbc_to_smatrix(A)
        ρ = ResetDry ? ρ₀ : Density[i]
        solved, sol = _mdbc_solve(A_mat, b)
        if solved
            # in the position precision, then rounded: the two points are close
            diff = ghost_cache !== nothing ? ghost_cache.diff[g] : SVector{D, T}(Position[i] - gp)
            grad = SVector{D, T}(ntuple(k -> sol[k + 1], Val(D)))
            v1   = sol[1] + dot(grad, diff)
            ρ    = isnan(v1) ? ρ₀ : v1
        elseif A_mat[1, 1] > zero(T)
            v = b[1] / A_mat[1, 1]
            ρ = isnan(v) ? ρ₀ : v
        end
        ρ₀⁻¹ = inv(ρ₀)
        p_new = EquationOfStateGamma7(ρ, c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
        if vel_rho isa AbstractVector{VelRhoP{2, Float32}}
            v_cur = load_vel_rho(vel_rho, i).vel
            store_vel_rho_p!(vel_rho, i, v_cur, ρ, p_new)
        elseif Density isa VelRhoRhoView && Density.data isa AbstractVector{VelRhoP{2, Float32}}
            v_cur = load_vel_rho(Density.data, i).vel
            store_vel_rho_p!(Density.data, i, v_cur, ρ, p_new)
        else
            Density[i]  = ρ
            if vel_rho !== nothing && !(Density isa VelRhoRhoView)
                store_vel_rho!(vel_rho, i, Velocity[i], ρ)
            end
        end
        if ghost_cache === nothing && GhostNormals !== nothing && (ParticleType[i] == Moving || ParticleType[i] == Floating)
            GhostPoints[Compact ? g : i] = gp
        end
        store_inverse_density!(InvDensity, i, ρ)
        store_pressure!(Pressure, i, p_new)
    end
    return nothing
end

"""
    launch_mdbc!(Density, Position, GhostPoints, GhostIndex, ParticleType, CellStart, grid,
                 step, SimKernel, SimConstants; threads, lanes, pos_cells)

mDBC correction of the density of the boundary particles that own a ghost
node. The launch covers the particles listed in `GhostIndex` (the ghost node
owners, see `GPUParticles`), `K` lanes each. `step` gates the kernel (see
`GPUStepState`). `pos_cells` is the `PosCell` array of `Position` when the
positions are stored in a higher precision than the working precision (the
fluid neighbours of a node are then found through it, see `GPUCellGrid`).

With `compact_ghosts = Val(true)`, `GhostPoints` is indexed by owner slot
rather than particle index; otherwise the full-particle layout is retained.
`inverse_density` must contain the current fluid reciprocals before launch;
corrected boundary entries (and `pressure` when cached) are refreshed by this kernel.
`reset_dry = Val(true)` resets unsupported ghosts to reference density, as in
the original DualSPHysics mDBC. The default preserves the CPU reference fallback.

When `ghost_normals` is supplied, floating ghosts are reconstructed from the
evaluated `Position` and their initial body-frame boundary-to-ghost displacement.
The uniform simulation driver supplies `floating_pose` for the accepted or
predictor rigid orientation; without a pose the displacement is unrotated.
This keeps translation and rotation on the GPU, including graph replay.
"""
mutable struct _MdbcLaunchCfg
    Density::Any; Position::Any; GhostPoints::Any; GhostIndex::Any; ParticleType::Any
    CellStart::Any; grid::Any; step::Any; SimKernel::Any; SimConstants::Any
    threads::Int; lanes::Any; pos_cells::Any; compact_ghosts::Any
    inverse_density::Any; pressure::Any; periodicity::Any; ghost_normals::Any
    periodic_bounds::Any; reset_dry::Any; floating_pose::Any; fluid_only::Any
    vel_rho::Any; Velocity::Any; cell_overflow::Any; spherical_row_clip::Any
    ghost_cache::Any; hybrid_ghost_cache::Any; l2_policy::Any; wall_dispatch::Any
    _MdbcLaunchCfg() = new()
end

function launch_mdbc!(Density, Position, GhostPoints, GhostIndex, ParticleType, CellStart, grid, step,
                      SimKernel, SimConstants; threads::Integer = 128, lanes::Val = Val(1), pos_cells = nothing,
                      compact_ghosts::Val = Val(false), inverse_density = nothing, pressure = nothing, periodicity = nothing,
                      ghost_normals = nothing, periodic_bounds = nothing, reset_dry::Val = Val(false), floating_pose = nothing,
                      fluid_only::Val = Val(false), vel_rho = nothing, Velocity = nothing,
                      cell_overflow = nothing, spherical_row_clip::Val = Val(false), ghost_cache = nothing,
                      hybrid_ghost_cache::Val = Val(false), l2_policy = nothing,
                      wall_dispatch = nothing)
    cfg = _MdbcLaunchCfg()
    cfg.Density = Density; cfg.Position = Position; cfg.GhostPoints = GhostPoints; cfg.GhostIndex = GhostIndex
    cfg.ParticleType = ParticleType; cfg.CellStart = CellStart; cfg.grid = grid; cfg.step = step
    cfg.SimKernel = SimKernel; cfg.SimConstants = SimConstants; cfg.threads = Int(threads); cfg.lanes = lanes
    cfg.pos_cells = pos_cells; cfg.compact_ghosts = compact_ghosts; cfg.inverse_density = inverse_density
    cfg.pressure = pressure; cfg.periodicity = periodicity; cfg.ghost_normals = ghost_normals
    cfg.periodic_bounds = periodic_bounds; cfg.reset_dry = reset_dry; cfg.floating_pose = floating_pose
    cfg.fluid_only = fluid_only; cfg.vel_rho = vel_rho; cfg.Velocity = Velocity
    cfg.cell_overflow = cell_overflow; cfg.spherical_row_clip = spherical_row_clip
    cfg.ghost_cache = ghost_cache; cfg.hybrid_ghost_cache = hybrid_ghost_cache
    cfg.l2_policy = l2_policy; cfg.wall_dispatch = wall_dispatch
    return _launch_mdbc_impl!(cfg)
end

@noinline function _launch_mdbc_impl!(cfg::_MdbcLaunchCfg)
    (; Density, Position, GhostPoints, GhostIndex, ParticleType, CellStart, grid, step,
       SimKernel, SimConstants, threads, lanes, pos_cells, compact_ghosts,
       inverse_density, pressure, periodicity, ghost_normals, periodic_bounds, reset_dry,
       floating_pose, fluid_only, vel_rho, Velocity, cell_overflow, spherical_row_clip,
       ghost_cache, hybrid_ghost_cache, l2_policy, wall_dispatch) = cfg
    n = length(GhostIndex)
    n == 0 && return nothing
    vel_rho === nothing || Density isa VelRhoRhoView || Velocity !== nothing ||
        throw(ArgumentError("Packed VelRho updates in launch_mdbc! require Velocity"))
    K = typeof(lanes).parameters[1]
    Pairs = pos_cells === nothing ? Position : pos_cells
    l2_win = resolve_l2_window(l2_policy, Pairs, Velocity, vel_rho, CellStart, nothing, nothing; mdbc = true)
    has_dyn = ghost_cache !== nothing && ghost_cache.dynamic_owners !== nothing && !isempty(ghost_cache.dynamic_owners)
    s1 = CUDA.stream()
    if has_dyn && wall_dispatch !== nothing
        s2 = wall_dispatch.stream
        ndyn = length(ghost_cache.dynamic_owners)
        CUDA.record(wall_dispatch.fork, s1)
        CUDA.wait(wall_dispatch.fork, s2)
        l2_win === nothing || set_stream_access_policy!(s1, l2_win)
        try
            @cuda threads=threads blocks=cld(n * K, threads) mdbc_kernel!(
                Density, Position, Pairs, GhostPoints, GhostIndex, ParticleType, CellStart, grid, step,
                SimKernel, SimConstants, inverse_density, pressure, lanes, compact_ghosts, Int32(n), periodicity, ghost_normals, periodic_bounds, reset_dry, floating_pose, fluid_only, vel_rho, Velocity, cell_overflow, spherical_row_clip, ghost_cache, nothing)
        finally
            l2_win === nothing || reset_stream_access_policy!(s1)
        end
        dyn_raw_args = (Density, Position, Pairs, GhostPoints, GhostIndex, ParticleType, CellStart, grid, step,
            SimKernel, SimConstants, inverse_density, pressure, lanes, compact_ghosts, Int32(ndyn), periodicity, ghost_normals, periodic_bounds, reset_dry, floating_pose, fluid_only, vel_rho, Velocity, cell_overflow, spherical_row_clip, nothing, ghost_cache.dynamic_owners)
        dyn_dev_args = map(CUDA.cudaconvert, dyn_raw_args)
        k_dyn = @cuda launch=false mdbc_kernel!(dyn_dev_args...)
        l2_win === nothing || set_stream_access_policy!(s2, l2_win)
        try
            GC.@preserve dyn_raw_args k_dyn(dyn_dev_args...; threads = threads, blocks = cld(ndyn * K, threads), stream = s2)
        finally
            l2_win === nothing || reset_stream_access_policy!(s2)
        end
        CUDA.record(wall_dispatch.join, s2)
        CUDA.wait(wall_dispatch.join, s1)
        return nothing
    end
    l2_win === nothing || set_stream_access_policy!(s1, l2_win)
    try
        @cuda threads=threads blocks=cld(n * K, threads) mdbc_kernel!(
            Density, Position, Pairs, GhostPoints, GhostIndex, ParticleType, CellStart, grid, step,
            SimKernel, SimConstants, inverse_density, pressure, lanes, compact_ghosts, Int32(n), periodicity, ghost_normals, periodic_bounds, reset_dry, floating_pose, fluid_only, vel_rho, Velocity, cell_overflow, spherical_row_clip, ghost_cache, nothing)
        if has_dyn
            ndyn = length(ghost_cache.dynamic_owners)
            @cuda threads=threads blocks=cld(ndyn * K, threads) mdbc_kernel!(
                Density, Position, Pairs, GhostPoints, GhostIndex, ParticleType, CellStart, grid, step,
                SimKernel, SimConstants, inverse_density, pressure, lanes, compact_ghosts, Int32(ndyn), periodicity, ghost_normals, periodic_bounds, reset_dry, floating_pose, fluid_only, vel_rho, Velocity, cell_overflow, spherical_row_clip, nothing, ghost_cache.dynamic_owners)
        end
    finally
        l2_win === nothing || reset_stream_access_policy!(s1)
    end
    return nothing
end

function refresh_floating_ghosts_kernel!(ghosts,normals,owners,types,position,pose,step,::Val{Compact}) where Compact
    step_active(step) || return nothing
    owner = thread_index()
    owner > length(owners) && return nothing
    @inbounds begin
        i = owners[owner]
        if types[i] == Floating
            slot = Compact ? owner : i
            ghosts[slot] = position[i] + floating_ghost_offset(pose,normals[slot],i)
        end
    end
    return nothing
end

function launch_refresh_floating_ghosts!(gpu,pose,step)
    (isempty(gpu.GhostIndex) || isempty(gpu.GhostPoints) || isempty(gpu.GhostNormals)) && return nothing
    @cuda threads=128 blocks=cld(length(gpu.GhostIndex),128) refresh_floating_ghosts_kernel!(
        gpu.GhostPoints,gpu.GhostNormals,gpu.GhostIndex,gpu.Type,gpu.Position,pose,step,Val(gpu.BoundarySlot !== nothing))
    return nothing
end

#---------------------------------------------------------------
include("UpdatedMDBC.jl")
include("SalihBC.jl")

# Half step (symplectic predictor) fused with density limiting, motion, and the
# cell relative form of the half step position when the positions are of a
# higher precision
#---------------------------------------------------------------

@inline function planar_shifting_displacement(gradient::SVector{D,T}, velocity, dt, h, dx, fraction) where {D,T}
    scale = -2.0 * Float64(dt) * Float64(h) * norm(SVector{D,Float64}(velocity))
    displacement = SVector{D,T}(scale * SVector{D,Float64}(gradient))
    isinf(fraction) && return displacement
    limit = T(fraction * Float64(dx))
    return clamp.(displacement, -limit, limit)
end

@inline function consistent_shifting_velocity(gradient::SVector{D, T}, velocity, u_global, c₀, dt, h, dx,
                                              fraction::Float64, strength::Float64, ale::Bool = true) where {D, T}
    if !ale
        # Ricci et al. (2024) non-ALE interior Fickian shifting:
        # δr = -(0.005 * strength) * h^2 * ∇C (0.01 * h^2 * ∇C at default strength = 2.0),
        # capped at min(0.1 dx, 0.01 / |∇C|) so it stays independent of u_global and
        # prevents free-surface/density drift without ALE continuity fluxes.
        dt_f = Float64(dt)
        dt_f > 0.0 || return zero(SVector{D, T})
        g_f = SVector{D, Float64}(gradient)
        gnorm = norm(g_f)
        gnorm == 0.0 && return zero(SVector{D, T})
        h_f = Float64(h)
        dr = (-(0.005 * strength) * h_f * h_f) * g_f
        drnorm = norm(dr)
        max_dr = min(0.1 * Float64(dx), 0.01 / gnorm)
        if drnorm > max_dr
            dr = dr * (max_dr / drnorm)
        end
        return SVector{D, T}(dr / dt_f)
    end
    # Sun et al. (2019) Eq. 19 uses the global flow speed scale U_max (capped at
    # Ma = 0.1 * c₀ so an isolated jet/splash cannot trigger runaway shifting) so
    # shifting stays active at hyperbolic stagnation points where local velocity vanishes.
    u_cap = 0.1 * Float64(c₀)
    u_scale = min(max(norm(SVector{D, Float64}(velocity)), Float64(u_global)), u_cap)
    u_scale == 0.0 && return zero(SVector{D, T})
    du = (-strength * Float64(h) * u_scale) * SVector{D, Float64}(gradient)
    dunorm = norm(du)
    dunorm == 0.0 && return zero(SVector{D, T})
    cap_v = isinf(fraction) ? (0.05 * Float64(c₀)) : min(fraction * u_scale, 0.05 * Float64(c₀))
    cap_x = Float64(dt) > 0.0 ? (0.2 * Float64(dx) / Float64(dt)) : Inf
    cap = min(cap_v, cap_x)
    if dunorm > cap
        du = du * (cap / dunorm)
    end
    return SVector{D, T}(du)
end

@inline resolve_particle_type(::Nothing, ParticleType, i) = @inbounds ParticleType[i]
@inline resolve_particle_type(::Val{KT}, ParticleType, i) where {KT} = KT

@inline function predict_particle!(i, Positionₙ⁺, Velocityₙ⁺, ρₙ⁺, Position, Velocity, Density,
                                   ParticleType, acc, rate, step, SimConstants,
                                   PosCellsₙ⁺, CellID, gridarg, H, boundary_mode, InvDensity, Pressure,
                                   ::Val{ReusePredictors}, ::Val{Carried},
                                   vel_rho_half = nothing, cell_overflow = nothing,
                                   vel_rho_src = nothing, known_type = nothing,
                                   ov_slot::Int32 = Int32(1),
                                   known_source = nothing, known_cell = nothing, known_grid = nothing,
                                   shift_velocity = nothing, ∇Cᵢ = nothing, h = zero(eltype(Density)),
                                   ::Val{FlagShift} = Val(false), shift_velocity_out = nothing,
                                   known_grad_c = nothing, cp_ale = nothing, known_dm_dt = nothing) where {ReusePredictors, Carried, FlagShift}
    dt₂       = step_dt(step) / 2
    (; g, ρ₀, c₀) = SimConstants
    T = eltype(Density)
    canonical_dst = is_canonical_vel_rho(vel_rho_half, Velocityₙ⁺, ρₙ⁺)
    @inbounds begin
        type = resolve_particle_type(known_type, ParticleType, i)
        if type == Frozen
            ρ = vel_rho_src !== nothing ? load_vel_rho(vel_rho_src, i).rho : Density[i]
            v_zero = zero(eltype(Velocity))
            x_frozen = load_vec(Position, i)
            store_vec!(Positionₙ⁺, i, x_frozen)
            if canonical_dst
                store_vel_rho_state!(vel_rho_half, i, v_zero, ρ, c₀, ρ₀, inv(ρ₀), SimConstants.BackgroundPressure)
            else
                store_vec!(Velocityₙ⁺, i, v_zero)
                ρₙ⁺[i] = ρ
                store_vel_rho_state!(vel_rho_half, i, v_zero, ρ, c₀, ρ₀, inv(ρ₀), SimConstants.BackgroundPressure)
            end
            store_inverse_density!(InvDensity, i, ρ)
            store_pressure!(Pressure, i, EquationOfStateGamma7(ρ, c₀, ρ₀, inv(ρ₀), SimConstants.BackgroundPressure))
            store_pos_cell!(PosCellsₙ⁺, i, x_frozen, CellID, gridarg, H)
            return acc, zero(T)
        end
        ML  = MotionLimiterValue(T, type)
        if !Carried
            acc += ConstructGravitySVector(acc, g * GravityFactorValue(T, type))
        end
        # the increment is promoted to the precision of the position
        xₙ⁺ = (known_source !== nothing && known_source[1] !== nothing) ? known_source[1] : load_vec(Position, i)
        vₙ⁺, ρ_old = if known_source !== nothing
            known_source[2], known_source[3]
        elseif vel_rho_src !== nothing
            vr = load_vel_rho(vel_rho_src, i)
            vr.vel, vr.rho
        else
            load_vec(Velocity, i), Density[i]
        end
        ρ = ρ_old + rate * dt₂
        ρ = boundary_mode isa ClonedPressureBoundary && is_pressure_boundary(type) ? ρ_old : limit_density(ρ, ρ₀, ML)
        ρ₀⁻¹ = inv(ρ₀)
        if !ReusePredictors || type != Fixed
            if cp_ale !== nothing && type == Fluid
                δv_cp = cp_ale.shift_vel[i]
                xₙ⁺ += (vₙ⁺ + δv_cp) * dt₂ * ML
                if cp_ale.pmass !== nothing
                    m_old = cp_ale.pmass[i]
                    dm_i = known_dm_dt !== nothing ? known_dm_dt : cp_ale.dm_dt[i]
                    m_half = max(m_old + dm_i * dt₂, T(0.25) * SimConstants.m₀)
                    cp_ale.pmass_half[i] = m_half
                    vₙ⁺ = vₙ⁺ + (dt₂ * (m_old / m_half) * ML) * acc
                else
                    vₙ⁺ = vₙ⁺ + acc * dt₂ * ML
                end
            elseif is_consistent_shifting(Val(FlagShift)) && shifting_ale(Val(FlagShift)) && shift_velocity !== nothing && type == Fluid
                δv = shift_velocity[i]
                xₙ⁺ += (vₙ⁺ + δv) * dt₂ * ML
                if Carried && shift_velocity_out !== nothing
                    shift_velocity_out[i] = δv
                end
                vₙ⁺ = vₙ⁺ + acc * dt₂ * ML
            else
                xₙ⁺ += vₙ⁺ * dt₂ * ML
                vₙ⁺ = vₙ⁺ + acc * dt₂ * ML
            end
            if is_consistent_shifting(Val(FlagShift)) && shifting_ale(Val(FlagShift)) && !Carried && type == Fluid &&
                    (known_grad_c !== nothing || ∇Cᵢ !== nothing)
                dst_sv = shift_velocity_out !== nothing ? shift_velocity_out : shift_velocity
                if dst_sv !== nothing
                    grad_c = known_grad_c !== nothing ? known_grad_c : ∇Cᵢ[i]
                    dst_sv[i] = consistent_shifting_velocity(
                        grad_c, vₙ⁺, step_umax(step), c₀, step_dt(step), h, SimConstants.dx,
                        shifting_fraction(FlagShift), shifting_strength(FlagShift), !shifting_ricci(Val(FlagShift)))
                end
            end
            store_vec!(Positionₙ⁺, i, xₙ⁺)
            if canonical_dst
                store_vel_rho_state!(vel_rho_half, i, vₙ⁺, ρ, c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
            else
                store_vec!(Velocityₙ⁺, i, vₙ⁺)
                ρₙ⁺[i] = ρ
                store_vel_rho_state!(vel_rho_half, i, vₙ⁺, ρ, c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
            end
        else
            # Fixed particles with reused predictor scratch keep their initialized
            # position and velocity untouched and update only the density (and
            # packed pressure when using VelRhoP) slot.
            if vel_rho_half isa AbstractVector{VelRhoP{2, Float32}}
                store_vel_rho_state!(vel_rho_half, i, vₙ⁺, ρ, c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
            else
                ρₙ⁺[i] = ρ
                if !canonical_dst
                    store_vel_rho!(vel_rho_half, i, vₙ⁺, ρ)
                end
            end
        end
        store_inverse_density!(InvDensity, i, ρ)
        store_pressure!(Pressure, i, particle_pressure(ρ, type, c₀, ρ₀, boundary_mode, ρ₀⁻¹, SimConstants.BackgroundPressure))

        ov = store_pos_cell_overflow!(PosCellsₙ⁺, cell_overflow, i, xₙ⁺, CellID, gridarg, H, ov_slot, known_cell, known_grid)
    end
    return acc, ov
end

@inline predictor_cell_overflow(::Nothing) = nothing
@inline predictor_cell_overflow(out) = get(out, :cell_overflow, nothing)

@inline function predict_rk4_stage!(out, i, acc_in, rate_in, step, SimConstants, ::Val{Stage},
                                    known_type = nothing, known_source = nothing,
                                    known_cell = nothing, known_grid = nothing,
                                    known_grad_c = nothing) where {Stage}
    T = eltype(out.source_density)
    dt = step_dt(step)
    w = Stage == 1 ? (one(T) / T(6)) : (one(T) / T(3))
    α_dt = Stage == 3 ? dt : (dt / T(2))
    (; g, ρ₀, c₀, BackgroundPressure) = SimConstants
    ρ₀⁻¹ = inv(ρ₀)
    boundary_mode = get(out, :boundary_mode, NoMDBC())
    vr_src = get(out, :source_vel_rho, nothing)
    vr_dst = get(out, :vel_rho, nothing)
    canonical_src = is_canonical_vel_rho(vr_src, out.source_velocity, out.source_density)
    canonical_dst = is_canonical_vel_rho(vr_dst, out.velocity, out.density)
    cell_overflow = predictor_cell_overflow(out)
    flag_shift = get(out, :flag_shift, Val(false))
    sv_in = get(out, :shift_velocity, nothing)
    sv_out = get(out, :shift_velocity_out, nothing)
    @inbounds begin
        type = resolve_particle_type(known_type, out.types, i)
        if type == Frozen
            if Stage == 1
                out.pos_sum[i] = zero(eltype(out.pos_sum))
                out.vel_sum[i] = zero(eltype(out.vel_sum))
                out.rho_sum[i] = zero(T)
            end
            x = load_vec(out.source_position, i)
            v, ρ = if canonical_src
                vr = load_vel_rho(vr_src, i)
                vr.vel, vr.rho
            else
                load_vec(out.source_velocity, i), out.source_density[i]
            end
            store_vec!(out.position, i, x)
            if canonical_dst
                store_vel_rho_state!(vr_dst, i, v, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            else
                store_vec!(out.velocity, i, v)
                out.density[i] = ρ
                store_vel_rho_state!(vr_dst, i, v, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            end
            store_inverse_density!(out.inverse_density, i, ρ)
            if out.pressure !== nothing
                store_pressure!(out.pressure, i, particle_pressure(ρ, type, c₀, ρ₀, boundary_mode, ρ₀⁻¹, BackgroundPressure))
            end
            ov = store_pos_cell_overflow!(out.pos_cells, cell_overflow, i, x, out.cell_ids, out.grid, out.H, Int32(2), known_cell, known_grid)
            return acc_in, ov
        end
        ML = MotionLimiterValue(T, type)
        x₀ = (Stage == 1 && known_source !== nothing && known_source[1] !== nothing) ?
            known_source[1] : load_vec(out.source_position, i)
        v₀, ρ₀_i = if Stage == 1 && known_source !== nothing
            known_source[2], known_source[3]
        elseif canonical_src
            vr = load_vel_rho(vr_src, i)
            vr.vel, vr.rho
        else
            load_vec(out.source_velocity, i), out.source_density[i]
        end
        v_cur = if Stage == 1
            v₀
        elseif known_source !== nothing
            known_source[2]
        else
            vr_stg = get(out, :stage_vel_rho, nothing)
            vr_stg !== nothing ? load_vel_rho(vr_stg, i).vel : load_vec(out.stage_velocity, i)
        end
        δv = (is_consistent_shifting(flag_shift) && sv_in !== nothing && type == Fluid) ? sv_in[i] : zero(v_cur)
        v_adv = v_cur + δv
        acc = acc_in + ConstructGravitySVector(acc_in, g * GravityFactorValue(T, type))
        if Stage == 1
            out.pos_sum[i] = w * v_adv
            out.vel_sum[i] = w * acc
            out.rho_sum[i] = w * rate_in
        else
            out.pos_sum[i] += w * v_adv
            out.vel_sum[i] += w * acc
            out.rho_sum[i] += w * rate_in
        end
        ρ_next = boundary_mode isa ClonedPressureBoundary && is_pressure_boundary(type) ? ρ₀_i : limit_density(ρ₀_i + α_dt * rate_in, ρ₀, ML)
        x_next = x₀
        if !(out.reuse_predictors isa Val{true}) || type != Fixed
            x_next = x₀ + (α_dt * ML) * v_adv
            v_next = v₀ + (α_dt * ML) * acc
            if is_consistent_shifting(flag_shift) && sv_out !== nothing && type == Fluid && known_grad_c !== nothing
                sv_out[i] = consistent_shifting_velocity(
                    known_grad_c, v_next, step_umax(step), c₀, dt, get(out, :h, zero(T)), SimConstants.dx,
                    _shifting_fraction(flag_shift), _shifting_strength(flag_shift), shifting_ale(flag_shift))
            end
            store_vec!(out.position, i, x_next)
            if canonical_dst
                store_vel_rho_state!(vr_dst, i, v_next, ρ_next, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            else
                store_vec!(out.velocity, i, v_next)
                out.density[i] = ρ_next
                store_vel_rho_state!(vr_dst, i, v_next, ρ_next, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            end
        elseif vr_dst isa AbstractVector{VelRhoP{2, Float32}}
            store_vel_rho_state!(vr_dst, i, zero(v₀), ρ_next, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
        else
            out.density[i] = ρ_next
            if !canonical_dst
                store_vel_rho_state!(vr_dst, i, zero(v₀), ρ_next, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            end
        end
        store_inverse_density!(out.inverse_density, i, ρ_next)
        if out.pressure !== nothing
            store_pressure!(out.pressure, i, particle_pressure(ρ_next, type, c₀, ρ₀, boundary_mode, ρ₀⁻¹, BackgroundPressure))
        end
        ov = store_pos_cell_overflow!(out.pos_cells, cell_overflow, i, x_next, out.cell_ids, out.grid, out.H, Int32(2), known_cell, known_grid)
        return acc, ov
    end
end

@inline predict_after_gather_overflow!(::Nothing, i, acc, rate, step, constants, known_type = nothing, known_source = nothing, known_cell = nothing, known_grid = nothing, known_grad_c = nothing, known_dm_dt = nothing) = (acc, zero(eltype(acc)))
@inline function predict_after_gather_overflow!(out, i, acc, rate, step, constants, known_type = nothing, known_source = nothing, known_cell = nothing, known_grid = nothing, known_grad_c = nothing, known_dm_dt = nothing)
    # Preserve the derivative storage conversion for custom models returning wider types.
    acc = convert(eltype(out.source_velocity), acc)
    rate = convert(eltype(out.source_density), rate)
    rk4_stage = get(out, :rk4_stage, nothing)
    if rk4_stage !== nothing
        return predict_rk4_stage!(out, i, acc, rate, step, constants, rk4_stage, known_type, known_source, known_cell, known_grid, known_grad_c)
    end
    cell_overflow = predictor_cell_overflow(out)
    return predict_particle!(i, out.position, out.velocity, out.density,
        out.source_position, out.source_velocity, out.source_density, out.types, acc, rate, step, constants,
        out.pos_cells, out.cell_ids, out.grid, out.H, get(out, :boundary_mode, NoMDBC()), out.inverse_density, out.pressure,
        out.reuse_predictors, Val(false), get(out, :vel_rho, nothing), cell_overflow,
        get(out, :source_vel_rho, nothing), known_type, Int32(2), known_source, known_cell, known_grid,
        get(out, :shift_velocity, nothing), nothing, get(out, :h, zero(eltype(out.source_density))),
        get(out, :flag_shift, Val(false)), get(out, :shift_velocity_out, nothing), known_grad_c,
        get(out, :cp_ale, nothing), known_dm_dt)
end

# Lightweight wall predictor sync for stationary ClonedPressureBoundary when
# `skip_wall_targets = true` and `ReusePredictors = false`, `GPUDoublePosition = true`,
# or `FrozenParticles = true`. (With `ReusePredictors = true`, `pos_cells === nothing`,
# and no Frozen particles, Fixed predictors are already initialized on rebuild and
# `07 Updated mDBC corrector` overwrites every wall density before the corrector gather.)
function copy_cloned_wall_predictor_kernel!(out, n_fluid_dev, step, SimConstants, boundary_mode,
                                            n::Int32, ::Val{FrozenParticles},
                                            wall_targets = nothing) where {FrozenParticles}
    step_active(step) || return nothing
    t = thread_index()
    if wall_targets !== nothing
        t > Int32(length(wall_targets)) && return nothing
        i = @inbounds wall_targets[t]
    else
        n_cur = step_particle_count(step, n)
        nf = @inbounds n_fluid_dev[1]
        i = nf + t
        i > n_cur && return nothing
    end
    T = eltype(out.source_density)
    (; ρ₀, c₀, BackgroundPressure) = SimConstants
    ρ₀⁻¹ = inv(ρ₀)
    canonical_dst = is_canonical_vel_rho(get(out, :vel_rho, nothing), out.velocity, out.density)
    vr_src = get(out, :source_vel_rho, nothing)
    vr_dst = get(out, :vel_rho, nothing)
    @inbounds begin
        type = out.types[i]
        x = load_vec(out.source_position, i)
        v, ρ = if vr_src !== nothing
            vr = load_vel_rho(vr_src, i)
            vr.vel, vr.rho
        else
            load_vec(out.source_velocity, i), out.source_density[i]
        end
        if FrozenParticles && type == Frozen
            v = zero(v)
        end
        if !(out.reuse_predictors isa Val{true}) || type != Fixed
            store_vec!(out.position, i, x)
            if canonical_dst
                store_vel_rho_state!(vr_dst, i, v, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            else
                store_vec!(out.velocity, i, v)
                out.density[i] = ρ
                store_vel_rho_state!(vr_dst, i, v, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            end
        elseif vr_dst isa AbstractVector{VelRhoP{2, Float32}}
            store_vel_rho_state!(vr_dst, i, v, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
        else
            out.density[i] = ρ
            if !canonical_dst
                store_vel_rho!(vr_dst, i, v, ρ)
            end
        end
        store_pos_cell!(out.pos_cells, i, x, out.cell_ids, out.grid, out.H)
        if FrozenParticles && type == Frozen
            store_inverse_density!(out.inverse_density, i, ρ)
            if out.pressure !== nothing
                store_pressure!(out.pressure, i, particle_pressure(ρ, type, c₀, ρ₀, boundary_mode, ρ₀⁻¹, BackgroundPressure))
            end
        end
    end
    return nothing
end

@inline predict_after_gather!(::Nothing, i, acc, rate, step, constants) = acc
@inline function predict_after_gather!(out, i, acc, rate, step, constants)
    acc_out, _ = predict_after_gather_overflow!(out, i, acc, rate, step, constants)
    return acc_out
end

#---------------------------------------------------------------
# Fused corrector integration & squared-norm block reduction
#---------------------------------------------------------------

@inline step_reduce_max4(a::SVector{4, T}, b::SVector{4, T}) where {T} =
    SVector{4, T}(max(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]), max(a[4], b[4]))
@inline step_reduce_max5(a::SVector{5, T}, b::SVector{5, T}) where {T} =
    SVector{5, T}(max(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]), max(a[4], b[4]), max(a[5], b[5]))

@inline function store_corrector_acc_rate!(Acceleration, dρdtI, i, acc, dρdt, ::Val{StoreRate}) where {StoreRate}
    if StoreRate || Acceleration isa AccRateAccView
        store_acc_rate!(Acceleration, dρdtI, i, acc, dρdt)
    else
        store_vec!(Acceleration, i, acc)
    end
    return nothing
end

@inline _shifting_fraction(::Val{FS}) where {FS} = shifting_fraction(FS)
@inline _shifting_strength(::Val{FS}) where {FS} = shifting_strength(FS)

@inline function correct_after_gather!(out, i, acc_in, rate_in, step, SimKernel, SimConstants, known_type = nothing,
                                       known_half = nothing, known_cell = nothing, known_grid = nothing,
                                       known_grad_c = nothing, known_dm_dt = nothing)
    T = eltype(out.density)
    acc_in = convert(eltype(out.velocity), acc_in)
    rate_in = convert(T, rate_in)
    dt = step_dt(step)
    (; g, ρ₀, c₀, BackgroundPressure) = SimConstants
    ρ₀⁻¹ = inv(ρ₀)
    boundary_mode = get(out, :boundary_mode, NoMDBC())
    canonical_dst = is_canonical_vel_rho(out.vel_rho, out.velocity, out.density)
    @inbounds begin
        type = resolve_particle_type(known_type, out.types, i)
        if type == Frozen
            ρ = canonical_dst ? load_vel_rho(out.vel_rho, i).rho : out.density[i]
            store_inverse_density!(out.next_inverse_density, i, ρ)
            if out.next_pressure !== nothing
                store_pressure!(out.next_pressure, i, particle_pressure(ρ, type, c₀, ρ₀, boundary_mode, ρ₀⁻¹, BackgroundPressure))
            end
            return acc_in, zero(T), zero(T), zero(T), zero(T)
        end
        ML = MotionLimiterValue(T, type)
        v_old, ρ_old = if canonical_dst
            vr = load_vel_rho(out.vel_rho, i)
            vr.vel, vr.rho
        else
            load_vec(out.velocity, i), out.density[i]
        end
        vₙ⁺, ρ_half = if known_half !== nothing
            known_half[2], known_half[3]
        elseif out.vel_rho_half !== nothing
            vr_h = load_vel_rho(out.vel_rho_half, i)
            vr_h.vel, vr_h.rho
        else
            load_vec(out.velocity_half, i), out.density_half[i]
        end

        if get(out, :rk4_final, Val(false)) isa Val{true}
            w6 = one(T) / T(6)
            acc4 = acc_in + ConstructGravitySVector(acc_in, g * GravityFactorValue(T, type))
            flag_shift = get(out, :flag_shift, Val(false))
            sv_in = get(out, :shift_velocity, nothing)
            δv = (is_consistent_shifting(flag_shift) && sv_in !== nothing && type == Fluid) ? sv_in[i] : zero(vₙ⁺)
            v_avg = out.pos_sum[i] + w6 * (vₙ⁺ + δv)
            acc = out.vel_sum[i] + w6 * acc4
            r_avg = out.rho_sum[i] + w6 * rate_in
            ρ = boundary_mode isa ClonedPressureBoundary && is_pressure_boundary(type) ? ρ_half : limit_density(ρ_old + dt * r_avg, ρ₀, ML)
            store_inverse_density!(out.next_inverse_density, i, ρ)
            if out.next_pressure !== nothing
                store_pressure!(out.next_pressure, i, particle_pressure(ρ, type, c₀, ρ₀, boundary_mode, ρ₀⁻¹, BackgroundPressure))
            end
            a2 = dot(acc, acc)
            if ML != zero(T)
                v = v_old + acc * dt
                old_x = load_vec(out.position, i)
                x = old_x + v_avg * dt
                store_vec!(out.position, i, x)
                v = damped_velocity(get(out, :damping, ()), x, v, type, dt, step_time(step) + dt)
                sv_out = get(out, :shift_velocity_out, nothing)
                if is_consistent_shifting(flag_shift) && sv_out !== nothing && type == Fluid && known_grad_c !== nothing
                    sv_out[i] = consistent_shifting_velocity(
                        known_grad_c, v, step_umax(step), c₀, dt, SimKernel.h, SimConstants.dx,
                        _shifting_fraction(flag_shift), _shifting_strength(flag_shift), shifting_ale(flag_shift))
                end
                if canonical_dst
                    store_vel_rho_state!(out.vel_rho, i, v, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
                else
                    store_vec!(out.velocity, i, v)
                    out.density[i] = ρ
                end
                v2 = dot(v, v)
                diff_x = SVector{length(v), T}(x - old_x)
                d2 = dot(diff_x, diff_x)
                if is_concentration_shifting(flag_shift) && type == Fluid
                    x_half = (known_half !== nothing && known_half[1] !== nothing) ? known_half[1] : load_vec(out.position_half, i)
                    diff_half = SVector{length(v), T}(x_half - old_x)
                    d2 = max(d2, dot(diff_half, diff_half))
                end
                ov = store_pos_cell_overflow!(out.pos_cells, out.cell_overflow, i, x, out.cell_ids, out.grid, SimKernel.H, Int32(1), known_cell, known_grid)
                return acc, v2, a2, d2, ov
            else
                motion_opt = get(out, :motion, nothing)
                if motion_opt !== nothing && motion_opt.active && type == Moving
                    grp = out.groups[i]
                    v_m = v_old
                    old_x = load_vec(out.position, i)
                    x_acc = old_x
                    if motion_opt.has[grp]
                        t_end = step_time(step) + dt
                        active_m = (t_end >= motion_opt.start[grp]) & (t_end <= motion_opt.start[grp] + motion_opt.duration[grp])
                        v_m = active_m ? motion_opt.velocity[grp] * motion_opt.direction[grp] : zero(v_old)
                        if motion_opt.move_particles[grp]
                            x_acc = old_x + dt * v_m
                            store_vec!(out.position, i, x_acc)
                        end
                    end
                    if canonical_dst
                        store_vel_rho_state!(out.vel_rho, i, v_m, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
                    else
                        store_vec!(out.velocity, i, v_m)
                        out.density[i] = ρ
                    end
                    if (boundary_mode isa SimpleMDBC || boundary_mode isa ClonedPressureBoundary)
                        gp = get(out, :ghost_points, nothing)
                        gn = get(out, :ghost_normals, nothing)
                        if gp !== nothing && gn !== nothing && !isempty(gp)
                            bs = get(out, :boundary_slots, nothing)
                            slot = bs === nothing ? i : bs[i]
                            slot == 0 || (gp[slot] = x_acc + gn[slot])
                        end
                    end
                    v2 = dot(v_m, v_m)
                    diff_x = SVector{length(v_m), T}(x_acc - old_x)
                    d2 = dot(diff_x, diff_x)
                    ov = store_pos_cell_overflow!(out.pos_cells, out.cell_overflow, i, x_acc, out.cell_ids, out.grid, SimKernel.H, Int32(1), known_cell, known_grid)
                    return acc, v2, a2, d2, ov
                end
                if canonical_dst
                    store_vel_rho_state!(out.vel_rho, i, v_old, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
                else
                    out.density[i] = ρ
                end
                if get(out, :has_moving, Val(false)) isa Val{true} && type == Moving
                    x_acc = load_vec(out.position, i)
                    if boundary_mode isa SimpleMDBC
                        gp = get(out, :ghost_points, nothing)
                        gn = get(out, :ghost_normals, nothing)
                        if gp !== nothing && gn !== nothing && !isempty(gp)
                            bs = get(out, :boundary_slots, nothing)
                            slot = bs === nothing ? i : bs[i]
                            slot == 0 || (gp[slot] = x_acc + gn[slot])
                        end
                    end
                    v2 = dot(v_old, v_old)
                    d2 = (v2 * dt) * dt
                    ov = store_pos_cell_overflow!(out.pos_cells, out.cell_overflow, i, x_acc, out.cell_ids, out.grid, SimKernel.H, Int32(1), known_cell, known_grid)
                    return acc, v2, a2, d2, ov
                elseif get(out, :has_floating, Val(false)) isa Val{true} && type == Floating
                    # Return Stage 4 interaction acceleration `acc_in` so `launch_floating_forces!`
                    # receives k_4 for `floating_rk4_final_kernel!`, while `a2` uses `a_avg`.
                    v2 = dot(vₙ⁺, vₙ⁺)
                    d2 = (v2 * dt) * dt
                    return acc_in, v2, a2, d2, zero(T)
                end
                return acc, zero(T), a2, zero(T), zero(T)
            end
        end

        cp_ale = get(out, :cp_ale, nothing)
        ale_mass = cp_ale !== nothing && cp_ale.pmass !== nothing && type == Fluid
        dm_i = zero(T)
        m_old = m_half = m_new = SimConstants.m₀
        if ale_mass
            m_old = cp_ale.pmass[i]
            m_half = cp_ale.pmass_half[i]
            dm_i = known_dm_dt !== nothing ? known_dm_dt : cp_ale.dm_dt[i]
            m_new = max(m_old + dm_i * dt, T(0.25) * SimConstants.m₀)
        end
        if boundary_mode isa ClonedPressureBoundary && is_pressure_boundary(type)
            ρ = ρ_half
        else
            epsi = -divide_by_density(rate_in, out.inverse_density, i, ρ_half) * dt
            ρ = ale_mass ? ale_final_density(ρ_old, epsi, m_old, m_half, m_new) :
                ρ_old * ((T(2) - epsi) / (T(2) + epsi))
            ρ = limit_density(ρ, ρ₀, ML)
        end
        store_inverse_density!(out.next_inverse_density, i, ρ)
        if out.next_pressure !== nothing
            store_pressure!(out.next_pressure, i, particle_pressure(ρ, type, c₀, ρ₀, boundary_mode, ρ₀⁻¹, BackgroundPressure))
        end

        acc = acc_in + ConstructGravitySVector(acc_in, g * GravityFactorValue(T, type))
        a2 = dot(acc, acc)
        if ML != zero(T)
            old_x = load_vec(out.position, i)
            flag_shift = get(out, :flag_shift, Val(false))
            sv_in = get(out, :shift_velocity, nothing)
            if cp_ale !== nothing && type == Fluid
                δv_cp = cp_ale.shift_vel[i]
                x = old_x + (vₙ⁺ + δv_cp) * dt
                if cp_ale.pmass !== nothing
                    cp_ale.pmass[i] = m_new
                    v = (m_old * v_old + dt * (m_half * acc + dm_i * vₙ⁺)) / m_new
                else
                    v = v_old + acc * dt
                end
            elseif is_consistent_shifting(flag_shift) && type == Fluid &&
                    (shifting_ale(flag_shift) ? (sv_in !== nothing) : (known_grad_c !== nothing))
                v = v_old + acc * dt
                δv = if shifting_ale(flag_shift)
                    sv_in[i]
                else
                    consistent_shifting_velocity(
                        known_grad_c, v, step_umax(step), c₀, dt, SimKernel.h, SimConstants.dx,
                        _shifting_fraction(flag_shift), _shifting_strength(flag_shift), false)
                end
                x = old_x + (vₙ⁺ + δv) * dt
            else
                v = v_old + acc * dt
                x = old_x + vₙ⁺ * dt
            end
            store_vec!(out.position, i, x)
            v = damped_velocity(get(out, :damping, ()), x, v, type, dt, step_time(step) + dt)
            sv_out = get(out, :shift_velocity_out, nothing)
            if is_consistent_shifting(flag_shift) && shifting_ale(flag_shift) && sv_out !== nothing && type == Fluid && known_grad_c !== nothing
                sv_out[i] = consistent_shifting_velocity(
                    known_grad_c, v, step_umax(step), c₀, dt, SimKernel.h, SimConstants.dx,
                    _shifting_fraction(flag_shift), _shifting_strength(flag_shift), !shifting_ricci(flag_shift))
            end
            if canonical_dst
                store_vel_rho_state!(out.vel_rho, i, v, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            else
                store_vec!(out.velocity, i, v)
                out.density[i] = ρ
            end
            v2 = dot(v, v)
            x_half = (known_half !== nothing && known_half[1] !== nothing) ? known_half[1] : load_vec(out.position_half, i)
            diff_x = SVector{length(v), T}(x_half - x)
            d2 = dot(diff_x, diff_x)
            if (is_concentration_shifting(flag_shift) || cp_ale !== nothing) && type == Fluid
                diff_half = SVector{length(v), T}(x_half - old_x)
                d2 = max(d2, dot(diff_half, diff_half))
            end
            ov = store_pos_cell_overflow!(out.pos_cells, out.cell_overflow, i, x, out.cell_ids, out.grid, SimKernel.H, Int32(1), known_cell, known_grid)
            return acc, v2, a2, d2, ov
        else
            if canonical_dst
                store_vel_rho_state!(out.vel_rho, i, v_old, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            else
                out.density[i] = ρ
            end
            if get(out, :has_moving, Val(false)) isa Val{true} && type == Moving
                x_acc = load_vec(out.position, i)
                if (boundary_mode isa SimpleMDBC || boundary_mode isa ClonedPressureBoundary)
                    gp = get(out, :ghost_points, nothing)
                    gn = get(out, :ghost_normals, nothing)
                    if gp !== nothing && gn !== nothing && !isempty(gp)
                        bs = get(out, :boundary_slots, nothing)
                        slot = bs === nothing ? i : bs[i]
                        slot == 0 || (gp[slot] = x_acc + gn[slot])
                    end
                end
                v2 = dot(v_old, v_old)
                diff_x = SVector{length(v_old), T}(load_vec(out.position_half, i) - x_acc)
                d2 = dot(diff_x, diff_x)
                ov = store_pos_cell_overflow!(out.pos_cells, out.cell_overflow, i, x_acc, out.cell_ids, out.grid, SimKernel.H, Int32(1), known_cell, known_grid)
                return acc, v2, a2, d2, ov
            elseif get(out, :has_floating, Val(false)) isa Val{true} && type == Floating
                v2 = dot(v_old, v_old)
                diff_x = SVector{length(v_old), T}(load_vec(out.position_half, i) - load_vec(out.position, i))
                d2 = dot(diff_x, diff_x)
                return acc, v2, a2, d2, zero(T)
            end
            return acc, zero(T), a2, zero(T), zero(T)
        end
    end
end

# ClonedPressureBoundary corrector completion when wall neighbor targets are
# skipped (`GPUBoundaryForces = false`): copies half-step cloned wall densities
# to the accepted state (matching `final_step_kernel!`), zeroes unused trailing
# slots of `out.partials`, and when `HasMoving` is true reduces Moving-wall
# velocity/displacement/overflow stats identically to `correct_after_gather!`.
function copy_cloned_wall_corrector_kernel!(out, n_fluid_dev, step, SimConstants, SimKernel, boundary_mode,
                                            n::Int32, fluid_blocks::Int32, ::Val{FrozenParticles},
                                            ::Val{HasMoving} = Val(false),
                                            wall_targets = nothing) where {FrozenParticles, HasMoving}
    step_active(step) || return nothing
    t = thread_index()
    T = eltype(out.density)
    n_part = Int32(length(out.partials))
    stride = blockDim().x * gridDim().x
    clear_base = HasMoving ? (fluid_blocks + gridDim().x) : fluid_blocks
    s_idx = clear_base + t
    while s_idx <= n_part
        @inbounds out.partials[s_idx] = zero(SVector{4, T})
        s_idx += stride
    end
    active = false
    i = Int32(0)
    if wall_targets !== nothing
        if t <= Int32(length(wall_targets))
            i = @inbounds wall_targets[t]
            active = true
        end
    else
        n_cur = step_particle_count(step, n)
        nf = @inbounds n_fluid_dev[1]
        i = nf + t
        active = i <= n_cur
    end
    v2 = zero(T)
    d2 = zero(T)
    ov = zero(T)
    if active
        canonical_dst = is_canonical_vel_rho(out.vel_rho, out.velocity, out.density)
        @inbounds begin
            type = out.types[i]
            if FrozenParticles && type == Frozen
                ρ = canonical_dst ? load_vel_rho(out.vel_rho, i).rho : out.density[i]
            else
                if out.vel_rho isa AbstractVector{VelRhoP{2, Float32}} && out.vel_rho_half isa AbstractVector{VelRhoP{2, Float32}}
                    vr_h = load_vel_rho(out.vel_rho_half, i)
                    ρ = vr_h.rho
                    v_old = load_vel_rho(out.vel_rho, i).vel
                    store_vel_rho_p!(out.vel_rho, i, v_old, ρ, vr_h.p)
                else
                    ρ = out.vel_rho_half !== nothing ? load_vel_rho(out.vel_rho_half, i).rho : out.density_half[i]
                    if canonical_dst
                        v_old = load_vel_rho(out.vel_rho, i).vel
                        store_vel_rho!(out.vel_rho, i, v_old, ρ)
                    else
                        out.density[i] = ρ
                    end
                end
                if HasMoving && type == Moving
                    v_mov = canonical_dst ? load_vel_rho(out.vel_rho, i).vel : load_vec(out.velocity, i)
                    x_acc = load_vec(out.position, i)
                    v2 = dot(v_mov, v_mov)
                    diff_x = SVector{length(v_mov), T}(load_vec(out.position_half, i) - x_acc)
                    d2 = dot(diff_x, diff_x)
                    ov = store_pos_cell_overflow!(out.pos_cells, out.cell_overflow, i, x_acc, out.cell_ids, out.grid, SimKernel.H, Int32(1))
                end
            end
            store_inverse_density!(out.next_inverse_density, i, ρ)
            if out.next_pressure !== nothing
                (; c₀, ρ₀, BackgroundPressure) = SimConstants
                store_pressure!(out.next_pressure, i, particle_pressure(ρ, type, c₀, ρ₀, boundary_mode, inv(ρ₀), BackgroundPressure))
            end
        end
    end
    if HasMoving
        store_corrector_block_stats!(out, v2, zero(T), d2, zero(T), ov, DisjointPairOffset(fluid_blocks))
    end
    return nothing
end

# 16-byte aligned vector load/store for `CuDeviceVector{SVector{4, Float32}}`
# block partials, turning 4 scalar `LDG.E.32`/`STG.E.32` ops into 1 `LDG.E.128`/`STG.E.128`.
@inline function _load_partial4(partials::CuDeviceVector{SVector{4, Float32}, AS}, idx::Integer) where {AS}
    V = NTuple{4, VecElement{Float32}}
    ptr = reinterpret(Core.LLVMPtr{V, AS}, pointer(partials))
    v = unsafe_load(ptr, idx, Val(16))
    return SVector{4, Float32}(v[1].value, v[2].value, v[3].value, v[4].value)
end
@inline _load_partial4(partials, idx::Integer) = @inbounds partials[idx]

@inline function _store_partial4!(partials::CuDeviceVector{SVector{4, Float32}, AS}, idx::Integer, val::SVector{4, Float32}) where {AS}
    V = NTuple{4, VecElement{Float32}}
    ptr = reinterpret(Core.LLVMPtr{V, AS}, pointer(partials))
    unsafe_store!(ptr, (VecElement(val[1]), VecElement(val[2]), VecElement(val[3]), VecElement(val[4])), idx, Val(16))
    return nothing
end
@inline _store_partial4!(partials, idx::Integer, val) = (@inbounds partials[idx] = val; nothing)

@inline function _write_corrector_partial!(partials, val::SVector{4, T}, ::Nothing) where {T}
    _store_partial4!(partials, blockIdx().x, val)
    return nothing
end
@inline function _write_corrector_partial!(partials, val::SVector{4, T}, off::DisjointPairOffset) where {T}
    _store_partial4!(partials, off.offset + blockIdx().x, val)
    return nothing
end
@inline function _write_corrector_partial!(partials, val::SVector{4, T}, offset::Int32) where {T}
    n = length(partials) % Int32
    slot = offset + blockIdx().x
    if slot <= n
        _store_partial4!(partials, slot, val)
    else
        wrap = slot - n
        _store_partial4!(partials, wrap, step_reduce_max4(_load_partial4(partials, wrap), val))
    end
    return nothing
end

@inline _shfl_down_svec(v::SVector{N, T}, offset::Int32) where {N, T} =
    SVector{N, T}(ntuple(j -> CUDA.shfl_down_sync(FULL_MASK, v[j], offset), Val(N)))

# Whole-warp block reduction delivering the final reduced value to thread 1 in
# registers with 1 barrier and 128-256 B of static shared memory (avoiding the
# 4 KiB partial-warp fallback buffer in generic `block_reduce`).
# When `K > 1` divides 32 and only every `K`-th lane holds a nonzero value,
# the first warp reduction stops at `offset >= K`.
@inline function block_reduce_to_thread1(acc::SVector{N, T}, op::O, ::Val{K} = Val(1)) where {N, T <: Union{Float32, Float64}, O, K}
    tid = threadIdx().x
    lane = (tid - Int32(1)) & Int32(31)
    warp = (tid - Int32(1)) >>> Int32(5) + Int32(1)
    nwarps = blockDim().x >>> Int32(5)
    shmem = CuStaticSharedArray(SVector{N, T}, REDUCE_THREADS ÷ 32)

    if K > 1 && K <= 32 && 32 % K == 0
        offset = Int32(16)
        while offset >= Int32(K)
            acc = op(acc, _shfl_down_svec(acc, offset))
            offset ÷= Int32(2)
        end
    else
        acc = GPUReductions.warp_reduce(acc, op, lane + Int32(1), Int32(32))
    end
    if lane == Int32(0)
        @inbounds shmem[warp] = acc
    end
    sync_threads()

    if warp == Int32(1)
        if lane < nwarps
            @inbounds acc = shmem[lane + Int32(1)]
        end
        acc = GPUReductions.warp_reduce(acc, op, lane + Int32(1), nwarps)
    end
    return acc
end

@inline store_corrector_block_stats!(::Nothing, v2, a2, d2, pair_rate, ov, block_offset, ::Val{K} = Val(1)) where {K} = nothing
@inline function store_corrector_block_stats!(out::NamedTuple, v2::T, a2::T, d2::T, pair_rate::T, ov::T, block_offset, ::Val{K} = Val(1)) where {T, K}
    if out.cell_overflow !== nothing
        r5 = block_reduce_to_thread1(SVector{5, T}(v2, a2, d2, pair_rate, ov), step_reduce_max5, Val(K))
        if threadIdx().x == Int32(1)
            _write_corrector_partial!(out.partials, SVector{4, T}(r5[1], r5[2], r5[3], r5[4]), block_offset)
            update_cell_overflow!(out.cell_overflow, r5[5], Int32(1))
        end
    else
        r4 = block_reduce_to_thread1(SVector{4, T}(v2, a2, d2, pair_rate), step_reduce_max4, Val(K))
        if threadIdx().x == Int32(1)
            _write_corrector_partial!(out.partials, r4, block_offset)
        end
    end
    return nothing
end

@inline function consume_n3l_acc_rate!(acc_source::CuDeviceArray{AccRate{3, Float32}, N, AS}, dρdtI, i::Integer,
                                       ::Val{ClearRate}) where {N, AS, ClearRate}
    V = NTuple{4, VecElement{UInt32}}
    ptr = reinterpret(Core.LLVMPtr{V, AS}, pointer(acc_source))
    v = unsafe_load(ptr, i, Val(16))
    z = (VecElement(UInt32(0)), VecElement(UInt32(0)), VecElement(UInt32(0)), VecElement(UInt32(0)))
    unsafe_store!(ptr, z, i, Val(16))
    acc = SVector{3, Float32}(
        reinterpret(Float32, v[1].value),
        reinterpret(Float32, v[2].value),
        reinterpret(Float32, v[3].value),
    )
    return (acc, reinterpret(Float32, v[4].value))
end

@inline function consume_n3l_acc_rate!(acc_source, dρdtI, i::Integer, ::Val{ClearRate}) where {ClearRate}
    @inbounds begin
        acc_in = load_vec(acc_source, i)
        rate_in = dρdtI[i]
        store_vec!(acc_source, i, zero(acc_in))
        ClearRate && (dρdtI[i] = zero(rate_in))
        return (acc_in, rate_in)
    end
end

@inline function zero_n3l_acc_rate!(acc_source::CuDeviceArray{AccRate{3, Float32}, N, AS}, dρdtI, i::Integer,
                                    ::Val{ClearRate}) where {N, AS, ClearRate}
    V = NTuple{4, VecElement{UInt32}}
    ptr = reinterpret(Core.LLVMPtr{V, AS}, pointer(acc_source))
    z = (VecElement(UInt32(0)), VecElement(UInt32(0)), VecElement(UInt32(0)), VecElement(UInt32(0)))
    unsafe_store!(ptr, z, i, Val(16))
    return nothing
end

@inline function zero_n3l_acc_rate!(acc_source, dρdtI, i::Integer, ::Val{ClearRate}) where {ClearRate}
    @inbounds begin
        store_vec!(acc_source, i, zero(eltype(acc_source)))
        ClearRate && (dρdtI[i] = zero(eltype(dρdtI)))
    end
    return nothing
end

function half_step_kernel!(Positionₙ⁺, Velocityₙ⁺, ρₙ⁺,
                           Position, Velocity, Acceleration, Density, dρdtI,
                           ParticleType, GroupMarker, motion, step, SimConstants,
                           PosCellsₙ⁺, CellID, gridarg, H, boundary_mode, InvDensity, Pressure,
                           reuse_predictors::Val, ::Val{FirstMotion}, carried::Val, n::Int32, cleaning = nothing,
                           vel_rho_half = nothing, cell_overflow = nothing, vel_rho_src = nothing,
                           acc_source = nothing, ::Val{ClearRate} = Val(false),
                           shift_velocity = nothing, ∇Cᵢ = nothing, h = zero(eltype(Density)),
                           flag_shift::Val = Val(false), shift_velocity_out = nothing,
                           target_indices = nothing, cp_ale = nothing) where {FirstMotion, ClearRate}
    step_active(step) || return nothing
    idx = thread_index()
    T = eltype(Density)
    ov = zero(T)
    if idx <= n
        i = target_indices === nothing ? idx : (@inbounds target_indices[idx])
        dt₂ = step_dt(step) / 2
        TotalTime = step_time(step)
        FirstMotion && apply_motion!(i, Position, Velocity, ParticleType, GroupMarker, motion, dt₂, TotalTime)
        @inbounds begin
            type = ParticleType[i]
            cleaning_predict!(cleaning,i,type,step_dt(step))
            if acc_source !== nothing
                if carried isa Val{false}
                    acc_in, rate_in = consume_n3l_acc_rate!(acc_source, dρdtI, i, Val(ClearRate))
                else
                    acc_in, rate_in = load_acc_rate(Acceleration, dρdtI, i)
                    # Packed 3D `AccRate` N3L buffers are already zeroed by `final_step_kernel!`;
                    # legacy split buffers clear `acc_source` and `dρdtI` here.
                    if !(acc_source isa CuDeviceArray{AccRate{3, Float32}})
                        zero_n3l_acc_rate!(acc_source, dρdtI, i, Val(ClearRate))
                    end
                end
            else
                acc_in, rate_in = load_acc_rate(Acceleration, dρdtI, i)
            end
            acc, ov = predict_particle!(i, Positionₙ⁺, Velocityₙ⁺, ρₙ⁺, Position, Velocity, Density,
                ParticleType, acc_in, rate_in, step, SimConstants,
                PosCellsₙ⁺, CellID, gridarg, H, boundary_mode, InvDensity, Pressure, reuse_predictors, carried,
                vel_rho_half, cell_overflow, FirstMotion ? nothing : vel_rho_src,
                nothing, Int32(1), nothing, nothing, nothing, shift_velocity, ∇Cᵢ, h, flag_shift, shift_velocity_out,
                nothing, cp_ale)
            if type != Frozen
                carried isa Val{false} && acc_source === nothing && store_acc!(Acceleration, dρdtI, i, acc, rate_in)
                if motion !== nothing && type == Moving
                    apply_motion!(i, Position, Velocity, ParticleType, GroupMarker, motion, dt₂, TotalTime)
                    if cell_overflow !== nothing
                        ov = max(ov, store_pos_cell_overflow!(nothing, cell_overflow, i, Position[i], CellID, gridarg, H))
                    end
                end
            end
        end
    end
    block_update_cell_overflow!(cell_overflow, ov, Int32(1))
    return nothing
end

"""
    launch_half_step!(...; pos_cells, CellID, grid, SimKernel)

Symplectic predictor. With `pos_cells` (the `PosCell` array of the half step
positions, for positions stored in a higher precision than the working
precision) the kernel also writes the cell relative form of every half step
position; `CellID`, `grid` and `SimKernel` are then required.
`first_motion = true` also applies the first prescribed-motion half increment
before constructing the predictor, for single-neighbor DBC steps.
`reuse_predictors = true` uses the reorder scratch as dense predictor outputs.
Fixed position/velocity entries must be initialized after every rebuild; this
kernel leaves them untouched. Density and cell-relative preparation still cover
every particle.
With `inverse_density` and/or `pressure`, prediction also writes each predictor
reciprocal and pressure.
`carried = true` reuses total acceleration, including gravity, from the previous
corrector or a startup/rebuild interaction with `include_gravity = Val(true)`.
The default expects interaction acceleration and adds gravity once.
"""
mutable struct _HalfStepLaunchCfg
    Positionₙ⁺::Any; Velocityₙ⁺::Any; ρₙ⁺::Any
    Position::Any; Velocity::Any; Acceleration::Any; Density::Any; dρdtI::Any
    ParticleType::Any; GroupMarker::Any; motion::Any; step::Any; SimConstants::Any
    pos_cells::Any; CellID::Any; grid::Any; SimKernel::Any; boundary_mode::Any
    first_motion::Bool; reuse_predictors::Bool; inverse_density::Any; pressure::Any
    carried::Bool; cleaning::Any; vel_rho_half::Any; cell_overflow::Any
    acc_source::Any; clear_rate::Bool; shift_velocity::Any; ∇Cᵢ::Any
    flag_shift::Any; shift_velocity_out::Any; target_indices::Any; cp_ale::Any
    _HalfStepLaunchCfg() = new()
end

function launch_half_step!(Positionₙ⁺, Velocityₙ⁺, ρₙ⁺,
                           Position, Velocity, Acceleration, Density, dρdtI,
                           ParticleType, GroupMarker, motion, step, SimConstants;
                           pos_cells = nothing, CellID = nothing, grid = nothing, SimKernel = nothing,
                           boundary_mode = SimpleMDBC(), first_motion::Bool = false, reuse_predictors::Bool = false,
                           inverse_density = nothing, pressure = nothing, carried::Bool = false, cleaning = nothing,
                           vel_rho_half = nothing, cell_overflow = nothing,
                           acc_source = nothing, clear_rate::Bool = false,
                           shift_velocity = nothing, ∇Cᵢ = nothing,
                           flag_shift::Val = Val(false),
                           shift_velocity_out = nothing,
                           target_indices = nothing,
                           cp_ale = nothing)
    cfg = _HalfStepLaunchCfg()
    cfg.Positionₙ⁺ = Positionₙ⁺; cfg.Velocityₙ⁺ = Velocityₙ⁺; cfg.ρₙ⁺ = ρₙ⁺
    cfg.Position = Position; cfg.Velocity = Velocity; cfg.Acceleration = Acceleration
    cfg.Density = Density; cfg.dρdtI = dρdtI; cfg.ParticleType = ParticleType
    cfg.GroupMarker = GroupMarker; cfg.motion = motion; cfg.step = step; cfg.SimConstants = SimConstants
    cfg.pos_cells = pos_cells; cfg.CellID = CellID; cfg.grid = grid; cfg.SimKernel = SimKernel
    cfg.boundary_mode = boundary_mode; cfg.first_motion = first_motion; cfg.reuse_predictors = reuse_predictors
    cfg.inverse_density = inverse_density; cfg.pressure = pressure; cfg.carried = carried
    cfg.cleaning = cleaning; cfg.vel_rho_half = vel_rho_half; cfg.cell_overflow = cell_overflow
    cfg.acc_source = acc_source; cfg.clear_rate = clear_rate; cfg.shift_velocity = shift_velocity
    cfg.∇Cᵢ = ∇Cᵢ; cfg.flag_shift = flag_shift; cfg.shift_velocity_out = shift_velocity_out
    cfg.target_indices = target_indices; cfg.cp_ale = cp_ale
    return _launch_half_step_impl!(cfg)
end

@noinline function _launch_half_step_impl!(cfg::_HalfStepLaunchCfg)
    (; Positionₙ⁺, Velocityₙ⁺, ρₙ⁺, Position, Velocity, Acceleration, Density, dρdtI,
       ParticleType, GroupMarker, motion, step, SimConstants, pos_cells, CellID, grid,
       SimKernel, boundary_mode, first_motion, reuse_predictors, inverse_density, pressure,
       carried, cleaning, vel_rho_half, cell_overflow, acc_source, clear_rate,
       shift_velocity, ∇Cᵢ, flag_shift, shift_velocity_out, target_indices, cp_ale) = cfg
    n = target_indices === nothing ? length(Position) : length(target_indices)
    n == 0 && return nothing
    canonical_dst = vel_rho_pair(Velocityₙ⁺, ρₙ⁺)
    if vel_rho_half === nothing
        vel_rho_half = canonical_dst
    elseif canonical_dst !== nothing && vel_rho_half !== canonical_dst
        throw(ArgumentError("Packed vel_rho_half must match canonical predictor Velocity/Density views"))
    end
    vel_rho_src = first_motion ? nothing : vel_rho_pair(Velocity, Density)
    H = SimKernel === nothing ? zero(eltype(Density)) : SimKernel.H
    h = SimKernel === nothing ? zero(eltype(Density)) : SimKernel.h
    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n, ELEMENTWISE_THREADS) half_step_kernel!(
        Positionₙ⁺, Velocityₙ⁺, ρₙ⁺,
        Position, Velocity, Acceleration, Density, dρdtI,
        ParticleType, GroupMarker, motion, step, SimConstants,
        pos_cells, CellID, grid, H, boundary_mode, inverse_density, pressure, Val(reuse_predictors), Val(first_motion), Val(carried), Int32(n), cleaning,
        vel_rho_half, cell_overflow, vel_rho_src, acc_source, Val(clear_rate),
        shift_velocity, ∇Cᵢ, h, flag_shift, shift_velocity_out, target_indices, cp_ale)
    return nothing
end

#---------------------------------------------------------------
# Final step: density update, density limiting, symplectic corrector, the
# pressure for the next step and the per step reduction (time step limits and
# displacement) for the next step.
#
# The corrector advances the position with the half step velocity `Velocityₙ⁺`
# (the velocity the second neighbour loop was evaluated at) times `dt`, which
# is the scheme of the CPU `FullTimeStep`.
#---------------------------------------------------------------

"""
Per particle quantities reduced once per step: the viscous time step term,
the force based time step term and the displacement since the last half step
(used to decide when the cell list must be rebuilt). `r` and `posn` may be
of a higher precision than the rest; the result is in the working precision
of `h`.
"""
@inline function step_map(i, Position, Velocity, Acceleration, Positionₙ⁺, h, η², pair_signal = nothing)
    @inbounds begin
        r = Position[i]
        v = Velocity[i]
        a = Acceleration[i]
        posn = Positionₙ⁺[i]
    end
    return step_values(r, v, a, posn, h, η²,pair_signal)
end

@inline function step_values(r::SVector{D, TP}, v::SVector{D, T}, a, posn::SVector{D, TP}, h::T,
                             η²::T,pair_signal = nothing) where {D, TP, T}
    rT   = SVector{D, T}(r)
    visc = pair_signal === nothing ? abs(h * dot(v, rT) / (dot(rT, rT) + η²)) : norm(v)
    dt1  = sqrt(h / norm(a))
    disp = T(norm(posn - r))   # the difference in the position precision
    return SVector{3, T}(visc, dt1, disp)
end

@inline step_reduce(a::SVector{3, T}, b::SVector{3, T}) where {T} =
    SVector{3, T}(max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]))
@inline step_reduce(a::SVector{4, T}, b::SVector{4, T}) where {T} =
    SVector{4, T}(max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]), max(a[4], b[4]))

@inline store_step_statistics!(partial, acc, signal) = block_reduce_store!(partial, acc, step_reduce)
@inline function store_step_statistics!(partial, acc, signal::PairSignalPartials)
    r = block_reduce(SVector(acc[1], acc[2], acc[3], integration_pair_maximum(signal)), step_reduce)
    if threadIdx().x == Int32(1)
        @inbounds begin
            partial[blockIdx().x] = SVector(r[1], r[2], r[3])
            signal.reduced[blockIdx().x] = r[4]
        end
    end
    return nothing
end

function final_step_kernel!(Position, Velocity, Acceleration, Density, dρdtI, ρₙ⁺, Positionₙ⁺,
                            Velocityₙ⁺, ParticleType, ∇Cᵢ, ∇◌rᵢ, step, SimKernel, SimConstants,
                            partial, ::Val{FlagShift}, boundary_mode, GhostPoints, GhostNormals, BoundarySlots,
                            PosCells, CellID, gridarg, InvDensity, NextInvDensity, NextPressure,
                            diagnostic_partial, particle_ids, damping, ::Val{CommitStep}, n::Int32, cleaning = nothing, pair_signal = nothing,
                            batch_end = nothing, vel_rho = nothing, cell_overflow = nothing,
                            vel_rho_half = nothing, acc_source = nothing, ::Val{ClearRate} = Val(false),
                            shift_velocity = nothing, shift_velocity_in = nothing,
                            target_indices = nothing, cp_ale = nothing) where {FlagShift, CommitStep, ClearRate}
    step_active(step) || return nothing
    dt = step_dt(step)
    (; g, ρ₀) = SimConstants
    ρ₀⁻¹ = inv(ρ₀)
    T = eltype(Density)
    canonical_dst = is_canonical_vel_rho(vel_rho, Velocity, Density)
    acc_red = SVector{3, T}(zero(T), T(Inf), zero(T))
    acc_ov = zero(T)
    cleaning_speed = zero(T)
    acc_diagnostic = diagnostic_init(diagnostic_partial)

    idx = thread_index()
    stride = blockDim().x * gridDim().x
    @inbounds while idx <= n
        i = target_indices === nothing ? idx : target_indices[idx]
        type = ParticleType[i]
        cleaning_commit!(cleaning,i,type,dt)
        if type == Frozen
            if acc_source !== nothing
                zero_n3l_acc_rate!(acc_source, dρdtI, i, Val(ClearRate))
            end
            ρ = canonical_dst ? load_vel_rho(vel_rho, i).rho : Density[i]
            if !canonical_dst
                store_vel_rho!(vel_rho, i, Velocity[i], ρ)
            end
            store_inverse_density!(NextInvDensity, i, ρ)
            if NextPressure !== nothing
                store_pressure!(NextPressure, i, particle_pressure(ρ, type, SimConstants.c₀, ρ₀, boundary_mode, ρ₀⁻¹, SimConstants.BackgroundPressure))
            end
            idx += stride
            continue
        end
        ML = MotionLimiterValue(T, type)

        v_old, ρ = if canonical_dst
            vr = load_vel_rho(vel_rho, i)
            vr.vel, vr.rho
        else
            Velocity[i], Density[i]
        end
        vₙ⁺, ρ_half = if vel_rho_half !== nothing
            vr_h = load_vel_rho(vel_rho_half, i)
            vr_h.vel, vr_h.rho
        else
            Velocityₙ⁺[i], ρₙ⁺[i]
        end

        # DensityEpsi! followed by LimitDensityAtBoundary! (CPU order: "07
        # Final Density", "08 Final LimitDensityAtBoundary")
        if acc_source !== nothing
            acc_in, rate_in = consume_n3l_acc_rate!(acc_source, dρdtI, i, Val(false))
        else
            acc_in, rate_in = load_acc_rate(Acceleration, dρdtI, i)
        end
        epsi = -divide_by_density(rate_in, InvDensity, i, ρ_half) * dt
        ale_mass = cp_ale !== nothing && cp_ale.pmass !== nothing && type == Fluid
        dm_i = zero(T)
        m_old = m_half = m_new = SimConstants.m₀
        if ale_mass
            m_old = cp_ale.pmass[i]
            m_half = cp_ale.pmass_half[i]
            dm_i = cp_ale.dm_dt[i]
            m_new = max(m_old + dm_i * dt, T(0.25) * SimConstants.m₀)
            ρ = ale_final_density(ρ, epsi, m_old, m_half, m_new)
        else
            ρ *= (2 - epsi) / (2 + epsi)
        end
        ρ    = boundary_mode isa ClonedPressureBoundary && is_pressure_boundary(type) ? ρ_half : limit_density(ρ, ρ₀, ML)
        if !canonical_dst
            Density[i] = ρ
        end
        cleaning_speed = max(cleaning_speed,signal_value(cleaning,type,ρ,SimConstants))
        # The predictor reciprocal must be consumed before an aliased cache is overwritten.
        store_inverse_density!(NextInvDensity, i, ρ)
        if NextPressure !== nothing
            store_pressure!(NextPressure, i, particle_pressure(ρ, type, SimConstants.c₀, ρ₀, boundary_mode, ρ₀⁻¹, SimConstants.BackgroundPressure))
        end

        # FullTimeStep
        acc = acc_in + ConstructGravitySVector(acc_in, g * GravityFactorValue(T, type))
        packed_n3l = acc_source isa CuDeviceArray{AccRate{3, Float32}}
        stored_rate = (acc_source !== nothing && ClearRate && !packed_n3l) ? zero(rate_in) : rate_in
        store_acc!(Acceleration, dρdtI, i, acc, stored_rate)
        if acc_source !== nothing && ClearRate && !packed_n3l && !(Acceleration isa AccRateAccView)
            dρdtI[i] = zero(rate_in)
        end

        # Symplectic corrector: the position moves with the half step velocity
        old_x = load_vec(Position, i)
        x = old_x
        if cp_ale !== nothing && type == Fluid
            δv_cp = cp_ale.shift_vel[i]
            x += (vₙ⁺ + δv_cp) * dt * ML
            if cp_ale.pmass !== nothing
                cp_ale.pmass[i] = m_new
                v = (m_old * v_old + (dt * ML) * (m_half * acc + dm_i * vₙ⁺)) / m_new
            else
                v = v_old + acc * dt * ML
            end
        else
            v = v_old + acc * dt * ML
            if FlagShift === true
                D     = length(v)
                A     = 2      # Value between 1 to 6 advised
                A_FST = 0      # zero for internal flows
                A_FSM = D      # 2d, 3d val different
                A_FSC = (∇◌rᵢ[i] - A_FST) / (A_FSM - A_FST)
                δxᵢ = A_FSC < 0 ? zero(v) : -A_FSC * A * SimKernel.h * norm(vₙ⁺) * dt * ∇Cᵢ[i]
                x += (vₙ⁺ * dt + δxᵢ) * ML
            elseif is_consistent_shifting(Val(FlagShift)) && (shift_velocity_in !== nothing || shift_velocity !== nothing || !shifting_ale(Val(FlagShift))) && type == Fluid
                δv = if shifting_ale(Val(FlagShift))
                    sv_src = shift_velocity_in !== nothing ? shift_velocity_in : shift_velocity
                    sv_src[i]
                else
                    consistent_shifting_velocity(
                        ∇Cᵢ[i], v, step_umax(step), SimConstants.c₀, dt, SimKernel.h, SimConstants.dx,
                        shifting_fraction(FlagShift), shifting_strength(FlagShift), false)
                end
                x += (vₙ⁺ + δv) * dt * ML
            else
                x += (vₙ⁺ * dt) * ML
                if is_planar_shifting(Val(FlagShift)) && type == Fluid
                    x += planar_shifting_displacement(∇Cᵢ[i], vₙ⁺, dt, SimKernel.h, SimConstants.dx, shifting_fraction(FlagShift))
                end
            end
        end
        store_vec!(Position, i, x)
        v = damped_velocity(damping, x, v, type, dt, step_time(step) + dt)
        if is_consistent_shifting(Val(FlagShift)) && shifting_ale(Val(FlagShift)) && shift_velocity !== nothing && type == Fluid
            shift_velocity[i] = consistent_shifting_velocity(
                ∇Cᵢ[i], v, step_umax(step), SimConstants.c₀, dt, SimKernel.h, SimConstants.dx,
                shifting_fraction(FlagShift), shifting_strength(FlagShift), !shifting_ricci(Val(FlagShift)))
        end
        if canonical_dst
            store_vel_rho_state!(vel_rho, i, v, ρ, SimConstants.c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
        else
            store_vec!(Velocity, i, v)
            store_vel_rho_state!(vel_rho, i, v, ρ, SimConstants.c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
        end
        acc_ov = max(acc_ov, store_pos_cell_overflow!(PosCells, cell_overflow, i, x, CellID, gridarg, SimKernel.H))
        # Keep SimpleMDBC output and the next step's correction at the accepted pose.
        if (boundary_mode isa SimpleMDBC || boundary_mode isa ClonedPressureBoundary) &&
            type == Moving && GhostPoints !== nothing && GhostNormals !== nothing
            slot = BoundarySlots === nothing ? i : BoundarySlots[i]
            slot == 0 || (GhostPoints[slot] = x + GhostNormals[slot])
        end

        # Values for the time step and cell list update decision of the next step
        values = step_values(x, v, acc, Positionₙ⁺[i], SimKernel.h, SimKernel.η²,pair_signal)
        if (is_concentration_shifting(Val(FlagShift)) || cp_ale !== nothing) && type == Fluid
            # A shift can partly cancel the corrector's advective displacement.
            # Include the excursion to the predictor in the rebuild bound.
            values = setindex(values, max(values[3], T(norm(Positionₙ⁺[i] - old_x))), 3)
        end
        acc_red = step_reduce(acc_red, values)
        acc_diagnostic = diagnostic_accumulate(acc_diagnostic, values, particle_ids, i)

        idx += stride
    end

    store_step_statistics!(partial, acc_red, pair_signal)
    block_update_cell_overflow!(cell_overflow, acc_ov, Int32(1))
    store_signal!(cleaning,cleaning_speed)
    diagnostic_store!(diagnostic_partial, acc_diagnostic)
    # A single block has completed every particle write at the reduction barrier.
    CommitStep && threadIdx().x == 1 && commit_kernel!(step)
    complete_final_step!(batch_end, step)
    return nothing
end

"""
    complete_final_step!(batch_end, step)

Let the last block of a multi-block final integration complete the step in
the same launch, instead of a following single-block kernel. Every block
publishes its particle writes and partial reductions, then counts itself in
`batch_end.done`. The last block commits the step (`batch_end.finish ===
nothing`) or runs `finish_kernel!` with `commit_previous` on those partials,
selecting the next timestep exactly like the separate launch, and resets the
counter for the next step.
"""
@inline complete_final_step!(::Nothing, step) = nothing
# Inlined with `finish_kernel!`: passing the argument bundle to an out-of-line
# call makes every thread copy the kernel parameters to local memory.
@inline function complete_final_step!(batch_end, step)
    # Thread 1 wrote this block's partial reductions; publish them, count the
    # block, and order the last block's reads after every counted write.
    sync_threads()
    last = CuStaticSharedArray(Int32, 1)
    if threadIdx().x == Int32(1)
        CUDA.threadfence()
        ticket = CUDA.atomic_add!(pointer(batch_end.done), Int32(1))
        is_last = ticket == gridDim().x - Int32(1)
        is_last && CUDA.threadfence()
        @inbounds last[1] = Int32(is_last)
    end
    sync_threads()
    @inbounds (last[1] == Int32(0)) && return nothing
    if batch_end.finish === nothing
        threadIdx().x == Int32(1) && @inline commit_kernel!(step)
    else
        @inline finish_kernel!(step, batch_end.finish...)
    end
    threadIdx().x == Int32(1) && (@inbounds batch_end.done[1] = Int32(0))
    return nothing
end

"""
Launch the final step. Uses `red.nblocks` blocks in a grid stride loop so the
per block reduction results fit the reduction workspace; they are consumed by
`launch_finish!` (device) or `finish_reduction(red, step_reduce, init)` (host).
`step` is a `StepState` or a `HostStep` with a fixed `dt`.
`commit_step = true` commits the device step after the reduction barrier and
requires a single reduction block; multiple blocks need a separate commit launch
or `batch_end`. With `batch_end = (; done, finish)` (a zeroed `Int32` counter and
`nothing` or `finish_arguments(...; commit_previous = true)`), the last block to
finish commits the step, or commits it and selects the next timestep, in this
launch (see `complete_final_step!`). Use it only when nothing else of the step
runs after final integration.
With `pos_cells` (the `PosCell` array of the start-of-step positions) the
kernel also writes the cell relative form of the new positions for the cell
list whose sorted cell ids are `CellID`, so the next step needs no separate
pass; `CellID` and `grid` are then required.
`inverse_density` must hold the evaluated predictor reciprocals, including any
boundary corrections, for reuse in the final density update.
With `next_inverse_density` and/or `next_pressure`, also cache the accepted
density's reciprocal and pressure for the next step. `next_inverse_density`
may alias `inverse_density`: each predictor reciprocal is read before being
overwritten. Frozen entries cache their unchanged accepted density.
Without these destinations, the predictor caches are left unchanged.
With `diagnostics`, retain the stable `particle_ids` of both timestep limits
alongside the numerical reduction, excluding the same frozen entries.
"""
mutable struct _FinalStepLaunchCfg
    Position::Any; Velocity::Any; Acceleration::Any; Density::Any; dρdtI::Any; ρₙ⁺::Any
    Positionₙ⁺::Any; Velocityₙ⁺::Any; ParticleType::Any; ∇Cᵢ::Any; ∇◌rᵢ::Any
    step::Any; SimKernel::Any; SimConstants::Any; red::Any; FlagShift::Any
    boundary_mode::Any; ghost_points::Any; ghost_normals::Any; boundary_slots::Any
    pos_cells::Any; CellID::Any; grid::Any; commit_step::Bool
    inverse_density::Any; next_inverse_density::Any; next_pressure::Any
    diagnostics::Any; particle_ids::Any; damping::Any; cleaning::Any; pair_signal::Any
    batch_end::Any; vel_rho::Any; cell_overflow::Any; vel_rho_half::Any
    acc_source::Any; clear_rate::Bool; shift_velocity::Any; shift_velocity_in::Any; target_indices::Any; cp_ale::Any
    function _FinalStepLaunchCfg()
        cfg = new()
        cfg.target_indices = nothing
        cfg.cp_ale = nothing
        return cfg
    end
end

function launch_final_step!(Position, Velocity, Acceleration, Density, dρdtI, ρₙ⁺, Positionₙ⁺,
                            Velocityₙ⁺, ParticleType, ∇Cᵢ, ∇◌rᵢ, step, SimKernel, SimConstants,
                            red::ReductionWorkspace, FlagShift::Val; boundary_mode = SimpleMDBC(),
                            ghost_points = nothing, ghost_normals = nothing, boundary_slots = nothing,
                            pos_cells = nothing, CellID = nothing, grid = nothing, commit_step::Bool = false,
                            inverse_density = nothing, next_inverse_density = nothing, next_pressure = nothing,
                            diagnostics = nothing, particle_ids = nothing, damping = (), cleaning = nothing, pair_signal = nothing,
                            batch_end = nothing, vel_rho = nothing, cell_overflow = nothing, vel_rho_half = nothing,
                            acc_source = nothing, clear_rate::Bool = false, shift_velocity = nothing,
                            shift_velocity_in = nothing, target_indices = nothing, cp_ale = nothing)
    cfg = _FinalStepLaunchCfg()
    cfg.Position = Position; cfg.Velocity = Velocity; cfg.Acceleration = Acceleration; cfg.Density = Density
    cfg.dρdtI = dρdtI; cfg.ρₙ⁺ = ρₙ⁺; cfg.Positionₙ⁺ = Positionₙ⁺; cfg.Velocityₙ⁺ = Velocityₙ⁺
    cfg.ParticleType = ParticleType; cfg.∇Cᵢ = ∇Cᵢ; cfg.∇◌rᵢ = ∇◌rᵢ; cfg.step = step
    cfg.SimKernel = SimKernel; cfg.SimConstants = SimConstants; cfg.red = red; cfg.FlagShift = FlagShift
    cfg.boundary_mode = boundary_mode; cfg.ghost_points = ghost_points; cfg.ghost_normals = ghost_normals
    cfg.boundary_slots = boundary_slots; cfg.pos_cells = pos_cells; cfg.CellID = CellID; cfg.grid = grid
    cfg.commit_step = commit_step; cfg.inverse_density = inverse_density
    cfg.next_inverse_density = next_inverse_density; cfg.next_pressure = next_pressure
    cfg.diagnostics = diagnostics; cfg.particle_ids = particle_ids; cfg.damping = damping
    cfg.cleaning = cleaning; cfg.pair_signal = pair_signal; cfg.batch_end = batch_end
    cfg.vel_rho = vel_rho; cfg.cell_overflow = cell_overflow; cfg.vel_rho_half = vel_rho_half
    cfg.acc_source = acc_source; cfg.clear_rate = clear_rate; cfg.shift_velocity = shift_velocity
    cfg.shift_velocity_in = shift_velocity_in; cfg.target_indices = target_indices; cfg.cp_ale = cp_ale
    return _launch_final_step_impl!(cfg)
end

@noinline function _launch_final_step_impl!(cfg::_FinalStepLaunchCfg)
    (; Position, Velocity, Acceleration, Density, dρdtI, ρₙ⁺, Positionₙ⁺, Velocityₙ⁺,
       ParticleType, ∇Cᵢ, ∇◌rᵢ, step, SimKernel, SimConstants, red, FlagShift,
       boundary_mode, ghost_points, ghost_normals, boundary_slots, pos_cells, CellID, grid,
       commit_step, inverse_density, next_inverse_density, next_pressure, diagnostics,
       particle_ids, damping, cleaning, pair_signal, batch_end, vel_rho, cell_overflow,
       vel_rho_half, acc_source, clear_rate, shift_velocity, shift_velocity_in, target_indices, cp_ale) = cfg
    commit_step && red.nblocks != 1 && throw(ArgumentError("fused commit requires one reduction block"))
    commit_step && batch_end !== nothing && throw(ArgumentError("a single-block commit and a batch-end completion are exclusive"))
    batch_end === nothing || step isa StepState ||
        throw(ArgumentError("batch-end completion requires the device step state"))
    next_inverse_density === nothing || length(next_inverse_density) == length(Density) ||
        throw(DimensionMismatch("Next-state reciprocal cache must have one entry per density"))
    next_pressure === nothing || length(next_pressure) == length(Density) ||
        throw(DimensionMismatch("Next-state pressure cache must have one entry per density"))
    n = target_indices === nothing ? length(Position) : length(target_indices)
    if n == 0
        T = eltype(Density)
        fill!(red.partial, SVector{3, T}(zero(T), T(Inf), zero(T)))
        return nothing
    end
    canonical_dst = vel_rho_pair(Velocity, Density)
    if vel_rho === nothing
        vel_rho = canonical_dst
    elseif canonical_dst !== nothing && vel_rho !== canonical_dst
        throw(ArgumentError("Packed vel_rho must match canonical Velocity/Density views"))
    end
    canonical_half = vel_rho_pair(Velocityₙ⁺, ρₙ⁺)
    if vel_rho_half === nothing
        vel_rho_half = canonical_half
    elseif canonical_half !== nothing && vel_rho_half !== canonical_half
        throw(ArgumentError("Packed vel_rho_half must match canonical predictor Velocity/Density views"))
    end
    if diagnostics !== nothing
        diagnostics.reduction.nblocks == red.nblocks || throw(DimensionMismatch("Timestep diagnostic reduction must match the step reduction"))
        particle_ids !== nothing && length(particle_ids) == length(Position) || throw(DimensionMismatch("Timestep diagnostics require one stable ID per particle"))
    end
    diagnostic_partial = diagnostics === nothing ? nothing : diagnostics.reduction.partial
    # Full inlining keeps the batch-end path from taking kernel parameters by
    # reference, which would copy them to local memory in every thread.
    @cuda always_inline=(batch_end !== nothing) threads=ELEMENTWISE_THREADS blocks=red.nblocks final_step_kernel!(
        Position, Velocity, Acceleration, Density, dρdtI, ρₙ⁺, Positionₙ⁺,
        Velocityₙ⁺, ParticleType, ∇Cᵢ, ∇◌rᵢ, step, SimKernel, SimConstants,
        red.partial, FlagShift, boundary_mode, ghost_points, ghost_normals, boundary_slots,
        pos_cells, CellID, grid, inverse_density, next_inverse_density, next_pressure,
        diagnostic_partial, particle_ids, damping, Val(commit_step), Int32(n), cleaning, pair_signal, batch_end,
        vel_rho, cell_overflow, vel_rho_half, acc_source, Val(clear_rate), shift_velocity, shift_velocity_in,
        target_indices, cp_ale)
    return nothing
end

#---------------------------------------------------------------
# Classical 4-stage, 4th-order Runge–Kutta (RK4) stage and final kernels.
# Uses running weighted-sum accumulators (pos_sum, vel_sum, rho_sum) so only
# one extra accumulator set is allocated alongside the stage state arrays.
#---------------------------------------------------------------

function rk4_stage_kernel!(pos_sum, vel_sum, rho_sum,
                           Positionₛ, Velocityₛ, ρₛ,
                           Position, Velocity, Acceleration, Density, dρdtI,
                           ParticleType, GroupMarker, motion, step, SimConstants,
                           PosCellsₛ, CellID, gridarg, H, boundary_mode,
                           InvDensityₛ, Pressureₛ, ::Val{Stage}, n::Int32,
                           cleaning = nothing, psi_sum = nothing,
                           vel_rho_stage = nothing, cell_overflow = nothing, vel_rho_src = nothing,
                           shift_velocity = nothing, ∇Cᵢ = nothing, h = zero(eltype(Density)),
                           ::Val{FlagShift} = Val(false), shift_velocity_out = nothing,
                           target_indices = nothing) where {Stage, FlagShift}
    step_active(step) || return nothing
    idx = thread_index()
    T = eltype(Density)
    ov = zero(T)
    if idx <= n
        i = target_indices === nothing ? idx : (@inbounds target_indices[idx])
        dt = step_dt(step)
        w = Stage == 1 ? (one(T) / T(6)) : (one(T) / T(3))
        α_dt = Stage == 3 ? dt : (dt / T(2))
        (; g, ρ₀) = SimConstants
        ρ₀⁻¹ = inv(ρ₀)
        canonical_src = is_canonical_vel_rho(vel_rho_src, Velocity, Density)
        canonical_stg = is_canonical_vel_rho(vel_rho_stage, Velocityₛ, ρₛ)
        @inbounds begin
            type = ParticleType[i]
            cleaning_rk4_stage!(cleaning, psi_sum, i, type, dt, Val(Stage))
            if type == Frozen
                if Stage == 1
                    pos_sum[i] = zero(eltype(pos_sum))
                    vel_sum[i] = zero(eltype(vel_sum))
                    rho_sum[i] = zero(T)
                end
                x = load_vec(Position, i)
                v, ρ = if canonical_src
                    vr = load_vel_rho(vel_rho_src, i)
                    vr.vel, vr.rho
                else
                    Velocity[i], Density[i]
                end
                store_vec!(Positionₛ, i, x)
                if canonical_stg
                    store_vel_rho_state!(vel_rho_stage, i, v, ρ, SimConstants.c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
                else
                    Velocityₛ[i] = v
                    ρₛ[i] = ρ
                    store_vel_rho_state!(vel_rho_stage, i, v, ρ, SimConstants.c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
                end
                store_inverse_density!(InvDensityₛ, i, ρ)
                if Pressureₛ !== nothing
                    store_pressure!(Pressureₛ, i, particle_pressure(ρ, type, SimConstants.c₀, ρ₀, boundary_mode, ρ₀⁻¹, SimConstants.BackgroundPressure))
                end
                ov = store_pos_cell_overflow!(PosCellsₛ, cell_overflow, i, x, CellID, gridarg, H, Int32(2))
            else
                ML = MotionLimiterValue(T, type)
                x₀ = load_vec(Position, i)
                v₀, ρ₀_i = if canonical_src
                    vr = load_vel_rho(vel_rho_src, i)
                    vr.vel, vr.rho
                else
                    Velocity[i], Density[i]
                end
                v_cur = if Stage == 1
                    v₀
                elseif canonical_stg
                    load_vel_rho(vel_rho_stage, i).vel
                else
                    Velocityₛ[i]
                end
                δv = (is_consistent_shifting(Val(FlagShift)) && shift_velocity !== nothing && type == Fluid) ?
                    shift_velocity[i] : zero(v_cur)
                v_adv = v_cur + δv
                acc_in, rate_in = load_acc_rate(Acceleration, dρdtI, i)
                acc = acc_in + ConstructGravitySVector(acc_in, g * GravityFactorValue(T, type))

                if Stage == 1
                    pos_sum[i] = w * v_adv
                    vel_sum[i] = w * acc
                    rho_sum[i] = w * rate_in
                else
                    pos_sum[i] += w * v_adv
                    vel_sum[i] += w * acc
                    rho_sum[i] += w * rate_in
                end

                x_next = x₀ + (α_dt * ML) * v_adv
                v_next = v₀ + (α_dt * ML) * acc
                if motion.active && type == Moving
                    grp = GroupMarker[i]
                    if motion.has[grp]
                        t_stage = step_time(step) + (Stage == 3 ? dt : (dt / T(2)))
                        active_m = (t_stage >= motion.start[grp]) & (t_stage <= motion.start[grp] + motion.duration[grp])
                        v_m = active_m ? motion.velocity[grp] * motion.direction[grp] : zero(v_next)
                        v_next = v_m
                        if motion.move_particles[grp]
                            x_next = x₀ + α_dt * v_m
                        end
                    end
                end
                ρ_next = limit_density(ρ₀_i + α_dt * rate_in, ρ₀, ML)
                if is_consistent_shifting(Val(FlagShift)) && type == Fluid && ∇Cᵢ !== nothing
                    dst_sv = shift_velocity_out !== nothing ? shift_velocity_out : shift_velocity
                    if dst_sv !== nothing
                        dst_sv[i] = consistent_shifting_velocity(
                            ∇Cᵢ[i], v_next, step_umax(step), SimConstants.c₀, dt, h, SimConstants.dx,
                            shifting_fraction(FlagShift), shifting_strength(FlagShift), shifting_ale(Val(FlagShift)))
                    end
                end

                store_vec!(Positionₛ, i, x_next)
                if canonical_stg
                    store_vel_rho_state!(vel_rho_stage, i, v_next, ρ_next, SimConstants.c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
                else
                    Velocityₛ[i] = v_next
                    ρₛ[i] = ρ_next
                    store_vel_rho_state!(vel_rho_stage, i, v_next, ρ_next, SimConstants.c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
                end
                store_inverse_density!(InvDensityₛ, i, ρ_next)
                if Pressureₛ !== nothing
                    store_pressure!(Pressureₛ, i, particle_pressure(ρ_next, type, SimConstants.c₀, ρ₀, boundary_mode, ρ₀⁻¹, SimConstants.BackgroundPressure))
                end
                ov = store_pos_cell_overflow!(PosCellsₛ, cell_overflow, i, x_next, CellID, gridarg, H, Int32(2))
            end
        end
    end
    block_update_cell_overflow!(cell_overflow, ov, Int32(2))
    return nothing
end

function launch_rk4_stage!(pos_sum, vel_sum, rho_sum,
                           Positionₛ, Velocityₛ, ρₛ,
                           Position, Velocity, Acceleration, Density, dρdtI,
                           ParticleType, GroupMarker, motion, step, SimConstants, stage::Val;
                           pos_cells = nothing, CellID = nothing, grid = nothing, SimKernel = nothing,
                           boundary_mode = SimpleMDBC(), inverse_density = nothing, pressure = nothing,
                           cleaning = nothing, psi_sum = nothing,
                           vel_rho_stage = nothing, cell_overflow = nothing,
                           shift_velocity = nothing, ∇Cᵢ = nothing, flag_shift::Val = Val(false),
                           shift_velocity_out = nothing, target_indices = nothing)
    n = target_indices === nothing ? length(Position) : length(target_indices)
    n == 0 && return nothing
    canonical_stg = vel_rho_pair(Velocityₛ, ρₛ)
    vel_rho_stage = vel_rho_stage === nothing ? canonical_stg : vel_rho_stage
    vel_rho_src = vel_rho_pair(Velocity, Density)
    H = SimKernel === nothing ? zero(eltype(Density)) : SimKernel.H
    h = SimKernel === nothing ? zero(eltype(Density)) : SimKernel.h
    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n, ELEMENTWISE_THREADS) rk4_stage_kernel!(
        pos_sum, vel_sum, rho_sum,
        Positionₛ, Velocityₛ, ρₛ,
        Position, Velocity, Acceleration, Density, dρdtI,
        ParticleType, GroupMarker, motion, step, SimConstants,
        pos_cells, CellID, grid, H, boundary_mode,
        inverse_density, pressure, stage, Int32(n),
        cleaning, psi_sum,
        vel_rho_stage, cell_overflow, vel_rho_src,
        shift_velocity, ∇Cᵢ, h, flag_shift, shift_velocity_out, target_indices)
    return nothing
end

function rk4_final_kernel!(pos_sum, vel_sum, rho_sum,
                           Position, Velocity, Acceleration, Density, dρdtI,
                           Positionₛ, Velocityₛ, ρₛ,
                           ParticleType, GroupMarker, motion, ∇Cᵢ, ∇◌rᵢ, step, SimKernel, SimConstants,
                           partial, ::Val{FlagShift}, boundary_mode,
                           GhostPoints, GhostNormals, BoundarySlots,
                           PosCells, CellID, gridarg, NextInvDensity, NextPressure,
                           diagnostic_partial, particle_ids, damping, ::Val{CommitStep}, n::Int32,
                           cleaning = nothing, psi_sum = nothing,
                           pair_signal = nothing, batch_end = nothing,
                           vel_rho = nothing, cell_overflow = nothing, vel_rho_stage = nothing,
                           shift_velocity = nothing, shift_velocity_in = nothing,
                           target_indices = nothing) where {FlagShift, CommitStep}
    step_active(step) || return nothing
    dt = step_dt(step)
    (; g, ρ₀) = SimConstants
    ρ₀⁻¹ = inv(ρ₀)
    T = eltype(Density)
    w6 = one(T) / T(6)
    canonical_dst = is_canonical_vel_rho(vel_rho, Velocity, Density)
    canonical_stg = is_canonical_vel_rho(vel_rho_stage, Velocityₛ, ρₛ)
    acc_red = SVector{3, T}(zero(T), T(Inf), zero(T))
    acc_ov = zero(T)
    cleaning_speed = zero(T)
    acc_diagnostic = diagnostic_init(diagnostic_partial)

    idx = thread_index()
    stride = blockDim().x * gridDim().x
    @inbounds while idx <= n
        i = target_indices === nothing ? idx : target_indices[idx]
        type = ParticleType[i]
        cleaning_rk4_final!(cleaning, psi_sum, i, type, dt)
        if type == Frozen
            ρ = canonical_dst ? load_vel_rho(vel_rho, i).rho : Density[i]
            if !canonical_dst
                store_vel_rho_state!(vel_rho, i, Velocity[i], ρ, SimConstants.c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
            end
            store_inverse_density!(NextInvDensity, i, ρ)
            if NextPressure !== nothing
                store_pressure!(NextPressure, i, particle_pressure(ρ, type, SimConstants.c₀, ρ₀, boundary_mode, ρ₀⁻¹, SimConstants.BackgroundPressure))
            end
            idx += stride
            continue
        end
        ML = MotionLimiterValue(T, type)
        v_old, ρ_old = if canonical_dst
            vr = load_vel_rho(vel_rho, i)
            vr.vel, vr.rho
        else
            Velocity[i], Density[i]
        end
        v_s4, ρ_s4 = if canonical_stg
            vr_s = load_vel_rho(vel_rho_stage, i)
            vr_s.vel, vr_s.rho
        else
            Velocityₛ[i], ρₛ[i]
        end
        acc_in, rate_in = load_acc_rate(Acceleration, dρdtI, i)
        acc4 = acc_in + ConstructGravitySVector(acc_in, g * GravityFactorValue(T, type))
        sv_src = shift_velocity_in !== nothing ? shift_velocity_in : shift_velocity
        δv = (is_consistent_shifting(Val(FlagShift)) && sv_src !== nothing && type == Fluid) ?
            sv_src[i] : zero(v_s4)

        v_avg = pos_sum[i] + w6 * (v_s4 + δv)
        a_avg = vel_sum[i] + w6 * acc4
        r_avg = rho_sum[i] + w6 * rate_in

        ρ = boundary_mode isa ClonedPressureBoundary && is_pressure_boundary(type) ? ρ_s4 :
            limit_density(ρ_old + dt * r_avg, ρ₀, ML)
        if !canonical_dst
            Density[i] = ρ
        end
        cleaning_speed = max(cleaning_speed, signal_value(cleaning, type, ρ, SimConstants))
        store_inverse_density!(NextInvDensity, i, ρ)
        if NextPressure !== nothing
            store_pressure!(NextPressure, i, particle_pressure(ρ, type, SimConstants.c₀, ρ₀, boundary_mode, ρ₀⁻¹, SimConstants.BackgroundPressure))
        end

        store_acc!(Acceleration, dρdtI, i, a_avg, r_avg)
        v = v_old + (dt * ML) * a_avg
        old_x = load_vec(Position, i)
        x = old_x + (dt * ML) * v_avg
        if motion.active && type == Moving
            grp = GroupMarker[i]
            if motion.has[grp]
                t_end = step_time(step) + dt
                active_m = (t_end >= motion.start[grp]) & (t_end <= motion.start[grp] + motion.duration[grp])
                v_m = active_m ? motion.velocity[grp] * motion.direction[grp] : zero(v)
                v = v_m
                if motion.move_particles[grp]
                    x = old_x + dt * v_m
                end
            end
        end
        if FlagShift === true
            D = length(v)
            A = 2; A_FST = 0; A_FSM = D
            A_FSC = (∇◌rᵢ[i] - A_FST) / (A_FSM - A_FST)
            δxᵢ = A_FSC < 0 ? zero(v) : -A_FSC * A * SimKernel.h * norm(v_avg) * dt * ∇Cᵢ[i]
            x += δxᵢ * ML
        elseif is_planar_shifting(Val(FlagShift)) && type == Fluid
            x += planar_shifting_displacement(∇Cᵢ[i], v_avg, dt, SimKernel.h, SimConstants.dx, shifting_fraction(FlagShift))
        end
        store_vec!(Position, i, x)
        v = damped_velocity(damping, x, v, type, dt, step_time(step) + dt)
        if is_consistent_shifting(Val(FlagShift)) && shift_velocity !== nothing && type == Fluid
            shift_velocity[i] = consistent_shifting_velocity(
                ∇Cᵢ[i], v, step_umax(step), SimConstants.c₀, dt, SimKernel.h, SimConstants.dx,
                shifting_fraction(FlagShift), shifting_strength(FlagShift), shifting_ale(Val(FlagShift)))
        end
        if canonical_dst
            store_vel_rho_state!(vel_rho, i, v, ρ, SimConstants.c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
        else
            Velocity[i] = v
            store_vel_rho_state!(vel_rho, i, v, ρ, SimConstants.c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
        end
        acc_ov = max(acc_ov, store_pos_cell_overflow!(PosCells, cell_overflow, i, x, CellID, gridarg, SimKernel.H))
        if (boundary_mode isa SimpleMDBC || (boundary_mode isa ClonedPressureBoundary && motion.active)) &&
                type == Moving && GhostPoints !== nothing && GhostNormals !== nothing
            slot = BoundarySlots === nothing ? i : BoundarySlots[i]
            slot == 0 || (GhostPoints[slot] = x + GhostNormals[slot])
        end

        values = step_values(x, v, a_avg, old_x, SimKernel.h, SimKernel.η², pair_signal)
        if is_concentration_shifting(Val(FlagShift)) && type == Fluid
            values = setindex(values, max(values[3], T(norm(Positionₛ[i] - old_x))), 3)
        elseif type == Moving && !motion.active
            values = setindex(values, max(values[3], norm(v) * dt), 3)
        elseif type == Floating
            values = setindex(values, max(values[3], norm(v_s4) * dt), 3)
        end
        acc_red = step_reduce(acc_red, values)
        acc_diagnostic = diagnostic_accumulate(acc_diagnostic, values, particle_ids, i)
        idx += stride
    end

    store_step_statistics!(partial, acc_red, pair_signal)
    block_update_cell_overflow!(cell_overflow, acc_ov, Int32(1))
    store_signal!(cleaning, cleaning_speed)
    diagnostic_store!(diagnostic_partial, acc_diagnostic)
    CommitStep && threadIdx().x == 1 && commit_kernel!(step)
    complete_final_step!(batch_end, step)
    return nothing
end

function launch_rk4_final!(pos_sum, vel_sum, rho_sum,
                           Position, Velocity, Acceleration, Density, dρdtI,
                           Positionₛ, Velocityₛ, ρₛ,
                           ParticleType, GroupMarker, motion, ∇Cᵢ, ∇◌rᵢ, step, SimKernel, SimConstants,
                           red::ReductionWorkspace, FlagShift::Val;
                           boundary_mode = SimpleMDBC(),
                           ghost_points = nothing, ghost_normals = nothing, boundary_slots = nothing,
                           pos_cells = nothing, CellID = nothing, grid = nothing, commit_step::Bool = false,
                           next_inverse_density = nothing, next_pressure = nothing,
                           diagnostics = nothing, particle_ids = nothing, damping = (),
                           cleaning = nothing, psi_sum = nothing,
                           pair_signal = nothing, batch_end = nothing,
                           vel_rho = nothing, cell_overflow = nothing, vel_rho_stage = nothing,
                           shift_velocity = nothing, shift_velocity_in = nothing,
                           target_indices = nothing)
    n = target_indices === nothing ? length(Position) : length(target_indices)
    n == 0 && return nothing
    canonical_dst = vel_rho_pair(Velocity, Density)
    vel_rho = vel_rho === nothing ? canonical_dst : vel_rho
    canonical_stg = vel_rho_pair(Velocityₛ, ρₛ)
    vel_rho_stage = vel_rho_stage === nothing ? canonical_stg : vel_rho_stage
    diagnostic_partial = diagnostics === nothing ? nothing : diagnostics.reduction.partial
    @cuda always_inline=(batch_end !== nothing) threads=ELEMENTWISE_THREADS blocks=red.nblocks rk4_final_kernel!(
        pos_sum, vel_sum, rho_sum,
        Position, Velocity, Acceleration, Density, dρdtI,
        Positionₛ, Velocityₛ, ρₛ,
        ParticleType, GroupMarker, motion, ∇Cᵢ, ∇◌rᵢ, step, SimKernel, SimConstants,
        red.partial, FlagShift, boundary_mode,
        ghost_points, ghost_normals, boundary_slots,
        pos_cells, CellID, grid, next_inverse_density, next_pressure,
        diagnostic_partial, particle_ids, damping, Val(commit_step), Int32(n),
        cleaning, psi_sum,
        pair_signal, batch_end, vel_rho, cell_overflow, vel_rho_stage, shift_velocity, shift_velocity_in, target_indices)
    return nothing
end

"""
    launch_step_reduction!(red, Position, Velocity, Acceleration, Positionₙ⁺, SimKernel)

Per block partial results of the step reduction for a state that was not
produced by `launch_final_step!` (the initial state). Consumed by
`launch_finish!`.
Pass the same optional `diagnostics` workspace and stable `particle_ids` used
by final integration to initialize the limiter provenance too.
"""
@inline function step_map_indexed(idx, target_indices, Position, Velocity, Acceleration, Positionₙ⁺, h, η², pair_signal = nothing)
    i = @inbounds target_indices[idx]
    return step_map(i, Position, Velocity, Acceleration, Positionₙ⁺, h, η², pair_signal)
end

function launch_step_reduction!(red::ReductionWorkspace{SVector{3, T}}, Position, Velocity, Acceleration,
                                Positionₙ⁺, SimKernel; diagnostics = nothing, particle_ids = nothing,
                                cleaning_state = nothing, density = nothing, types = nothing, constants = nothing, pair_signal = nothing,
                                target_indices = nothing) where {T}
    init = SVector{3, T}(zero(T), T(Inf), zero(T))
    if target_indices === nothing
        launch_reduce!(red, step_map, step_reduce, init, length(Position), Position, Velocity, Acceleration,
                       Positionₙ⁺, T(SimKernel.h), T(SimKernel.η²), pair_signal)
    else
        launch_reduce!(red, step_map_indexed, step_reduce, init, length(target_indices), target_indices, Position, Velocity, Acceleration,
                       Positionₙ⁺, T(SimKernel.h), T(SimKernel.η²), pair_signal)
    end
    compact_pair_signal!(pair_signal)
    initialize_signal!(cleaning_state,density,types,constants)
    if diagnostics !== nothing
        launch_timestep_diagnostic_reduction!(diagnostics, Position, Velocity, Acceleration, Positionₙ⁺, particle_ids, SimKernel)
    end
    return nothing
end

function squared_step_reduction_kernel!(partials::CuDeviceVector{SVector{4, T}, 1},
                                        Position, Velocity, Acceleration, Positionₙ⁺,
                                        pair_signal, n::Int32) where {T}
    i = thread_index()
    stride = blockDim().x * gridDim().x
    acc = SVector{4, T}(zero(T), zero(T), zero(T), zero(T))
    @inbounds while i <= n
        v = Velocity[i]
        a = Acceleration[i]
        dx = SVector{length(v), T}(Positionₙ⁺[i] - Position[i])
        acc = step_reduce_max4(acc, SVector{4, T}(dot(v, v), dot(a, a), dot(dx, dx), zero(T)))
        i += stride
    end
    ps = pair_signal === nothing ? zero(T) :
        (pair_signal isa PairSignalPartials ? integration_pair_maximum(pair_signal) :
         (blockIdx().x == Int32(1) && threadIdx().x == Int32(1) ? (@inbounds pair_signal[1]) : zero(T)))
    r = block_reduce_to_thread1(SVector{4, T}(acc[1], acc[2], acc[3], max(acc[4], ps)), step_reduce_max4)
    if threadIdx().x == Int32(1)
        _store_partial4!(partials, blockIdx().x, r)
    end
    return nothing
end

"""
    launch_squared_step_reduction!(partials, Position, Velocity, Acceleration, Positionₙ⁺; pair_signal = nothing)

Populate `partials` (`CuVector{SVector{4, T}}`) with squared-norm initial step
statistics `(max ‖v‖², max ‖a‖², max ‖xₙ⁺ - x‖², max pair_signal)` for
`finish_kernel!` with `squared_partials`. Zeroes unused trailing slots so
`finish_kernel!` can reduce the full `partials` length uniformly across startup,
rebuilds, and fused-corrector steps.
"""
function launch_squared_step_reduction!(partials::CuVector{SVector{4, T}}, Position, Velocity, Acceleration,
                                        Positionₙ⁺; pair_signal = nothing,
                                        max_blocks::Integer = length(partials)) where {T}
    n = length(Position)
    fill!(partials, zero(SVector{4, T}))
    n == 0 && return nothing
    cap = clamp(Int(max_blocks), 1, length(partials))
    nb = min(cap, max(1, cld(n, ELEMENTWISE_THREADS)))
    @cuda threads=ELEMENTWISE_THREADS blocks=nb squared_step_reduction_kernel!(
        partials, Position, Velocity, Acceleration, Positionₙ⁺, pair_signal, Int32(n))
    return nothing
end

#---------------------------------------------------------------
# Device side loop control: time step from the reduction of the previous
# step (with the cell list rebuild and output time decisions) and the commit
# of a completed step. Both replace host work that needed a synchronization.
#---------------------------------------------------------------

# One block of REDUCE_THREADS threads. Combines the per block partial results
# into the time step of the next step, exactly like the host used to:
# `dt = CFL * min(dt1, h / (c₀ + visc))`, `Δx += 4 * maxdisp`. Sets the stop
# flag when the output time is reached (before computing anything) or when
# the accumulated displacement bound requires a cell list rebuild.
@inline function _nonneg_sqrt(x::T) where {T <: AbstractFloat}
    llvm_assume(!(x < zero(T)))
    return sqrt(x)
end

@inline function _commit_step!(step::DeviceStep)
    f = step.f
    s = step.i
    @inbounds if s[I_STOP] == STOP_NONE
        # Assign the deadline exactly on a clipped step, including when this
        # commit is fused into the final particle kernel. Do not relabel an
        # overshooting state: every integrator has already used the clipped dt.
        time = f[F_TIME]
        dt = f[F_DT]
        f[F_TIME] = s[I_CLIP_OUTPUT] != 0 && dt >= f[F_TCLIP] - time ? f[F_TCLIP] : time + dt
        s[I_ITER] += Int32(1)
        s[I_PHASE] = PHASE_NEED_DT
    end
    return nothing
end

function finish_kernel!(step::DeviceStep{T}, partial, nblocks::Int32, CFL::T, c₀::T, h::T,
                        diagnostic_partial, diagnostic_result, stage_sampler,dt_limit, timestep_controller = nothing,
                        ::Val{CommitPrevious} = Val(false), cleaning = nothing, pair_signal = nothing,
                        rebuild_limit::T = h, cell_overflow = nothing, rebuild_skin::T = zero(T),
                        ::Val{NetDispRebuild} = Val(false),
                        squared_partials = nothing) where {T, CommitPrevious, NetDispRebuild}
    if CommitPrevious
        threadIdx().x == Int32(1) && _commit_step!(step)
        # The preceding step's particle writes completed in earlier kernels.
        # Publish its clock/phase update before any lane tests the next step.
        sync_threads()
    end
    f = step.f
    s = step.i
    @inbounds begin
        s[I_STOP] == STOP_NONE || return nothing
        phase = s[I_PHASE]
        if phase == PHASE_NEED_DT && GPUStepState.output_time_reached(f[F_TIME], f[F_TOUT], s[I_CLIP_OUTPUT] != 0)
            if threadIdx().x == Int32(1)
                s[I_STOP] = STOP_OUTPUT
            end
            return nothing
        end
        # `dt` was computed before a rebuild interrupted the step: keep it.
        if phase == PHASE_DT_READY
            threadIdx().x == Int32(1) && GPUStepState.prepare_stage_samples!(stage_sampler, step)
            return nothing
        end
    end

    if squared_partials !== nothing
        acc4 = SVector{4, T}(zero(T), zero(T), zero(T), zero(T))
        b = threadIdx().x
        @inbounds while b <= nblocks
            acc4 = step_reduce_max4(acc4, _load_partial4(squared_partials, b))
            b += blockDim().x
        end
        r4 = block_reduce(acc4, step_reduce_max4)
        if threadIdx().x == Int32(1)
            @inbounds begin
                visc = _nonneg_sqrt(r4[1])
                dt1 = r4[2] > zero(T) ? _nonneg_sqrt(h / _nonneg_sqrt(r4[2])) : T(Inf)
                maxdisp = _nonneg_sqrt(r4[3])
                acoustic = h / acoustic_denominator(r4[4], visc, c₀, h)
                dt = min(Float64(GPUStepState.controlled_timestep(timestep_controller, CFL * min(dt1, acoustic))), dt_limit)
                if s[I_CLIP_OUTPUT] != 0
                    dt = min(dt, f[F_TCLIP] - f[F_TIME])
                end
                d4 = 4 * maxdisp
                ov = cell_overflow !== nothing ? load_cell_overflow(cell_overflow, T) : zero(T)
                prev_dx = T(f[F_DX])
                if NetDispRebuild && cell_overflow !== nothing
                    dx = prev_dx >= rebuild_limit ? prev_dx : T(2) * ov
                    step_disp = prev_dx >= rebuild_limit ? d4 : max(dx - prev_dx, maxdisp)
                else
                    dx = prev_dx + d4
                    step_disp = d4
                end
                f[F_DT] = dt
                f[F_DISP] = step_disp
                f[F_DX] = dx
                f[F_UMAX] = Float64(visc)
                s[I_PHASE] = PHASE_DT_READY
                skin_exceeded = cell_overflow !== nothing && rebuild_skin > zero(T) && ov >= rebuild_skin
                if dx >= rebuild_limit || skin_exceeded
                    s[I_STOP] = STOP_REBUILD
                else
                    GPUStepState.prepare_stage_samples!(stage_sampler, step)
                end
            end
        end
        return nothing
    end

    acc = SVector{3, T}(zero(T), T(Inf), zero(T))
    b = threadIdx().x
    @inbounds while b <= nblocks
        acc = step_reduce(acc, partial[b])
        b += blockDim().x
    end
    r = block_reduce(pair_signal_accumulator(pair_signal, acc, threadIdx().x, blockDim().x), step_reduce)
    limit = finish_diagnostic(diagnostic_partial, nblocks)
    cleaning_limit = cleaning_timestep(cleaning,nblocks,h,c₀)

    if threadIdx().x == Int32(1)
        @inbounds begin
            visc = r[1]
            dt1  = r[2]
            acoustic = h / acoustic_denominator(reduced_pair_signal(pair_signal,r),visc,c₀,h)
            dt   = min(Float64(GPUStepState.controlled_timestep(timestep_controller, CFL * min(dt1, acoustic))),dt_limit,cleaning_limit)
            if s[I_CLIP_OUTPUT] != 0
                dt = min(dt, f[F_TCLIP] - f[F_TIME])
            end
            d4   = 4 * r[3]
            ov   = cell_overflow !== nothing ? load_cell_overflow(cell_overflow, T) : zero(T)
            prev_dx = T(f[F_DX])
            if NetDispRebuild && cell_overflow !== nothing
                dx = prev_dx >= rebuild_limit ? prev_dx : T(2) * ov
                step_disp = prev_dx >= rebuild_limit ? d4 : max(dx - prev_dx, r[3])
            else
                dx = prev_dx + d4
                step_disp = d4
            end
            f[F_DT]   = dt
            record_diagnostic!(diagnostic_result, limit, step, dt, CFL * dt1, CFL * acoustic, dt1 <= acoustic)
            f[F_DISP] = step_disp
            f[F_DX]   = dx
            f[F_UMAX] = pair_signal !== nothing ? Float64(visc) : 0.0
            s[I_PHASE] = PHASE_DT_READY
            skin_exceeded = cell_overflow !== nothing && rebuild_skin > zero(T) && ov >= rebuild_skin
            if dx >= rebuild_limit || skin_exceeded
                s[I_STOP] = STOP_REBUILD
            else
                GPUStepState.prepare_stage_samples!(stage_sampler, step)
            end
        end
    end
    return nothing
end

# Dedicated 1-block strict-math squared-norm timestep completion kernel for
# `GPUFuseCorrector`. Uses a single 32-thread warp (`SingleWarp = Val(true)`,
# 0 B shared memory, 0 CTA barriers) for up to 256 partial blocks and
# `block_reduce_to_thread1` (128-256 B shared memory, 1 CTA barrier) for larger
# grids, avoiding generic `block_reduce`'s 4 KiB partial-warp fallback buffer
# while keeping interaction kernels at 48 registers.
function finish_squared_kernel!(step::DeviceStep{T}, squared_partials, nblocks::Int32,
                                CFL::T, c₀::T, h::T, stage_sampler, dt_limit::Float64,
                                timestep_controller, ::Val{CommitPrevious},
                                rebuild_limit::T, cell_overflow, rebuild_skin::T,
                                ::Val{NetDispRebuild}, ::Val{SingleWarp}) where {T, CommitPrevious, NetDispRebuild, SingleWarp}
    tid = threadIdx().x
    if CommitPrevious
        tid == Int32(1) && _commit_step!(step)
        SingleWarp ? CUDA.sync_warp() : sync_threads()
    end
    f = step.f
    s = step.i
    @inbounds begin
        s[I_STOP] == STOP_NONE || return nothing
        phase = s[I_PHASE]
        if phase == PHASE_NEED_DT && GPUStepState.output_time_reached(f[F_TIME], f[F_TOUT], s[I_CLIP_OUTPUT] != 0)
            tid == Int32(1) && (s[I_STOP] = STOP_OUTPUT)
            return nothing
        end
        if phase == PHASE_DT_READY
            tid == Int32(1) && GPUStepState.prepare_stage_samples!(stage_sampler, step)
            return nothing
        end
    end

    acc4 = SVector{4, T}(zero(T), zero(T), zero(T), zero(T))
    b = tid
    stride = SingleWarp ? Int32(32) : blockDim().x
    @inbounds while b <= nblocks
        acc4 = step_reduce_max4(acc4, _load_partial4(squared_partials, b))
        b += stride
    end
    r4 = SingleWarp ? GPUReductions.warp_reduce(acc4, step_reduce_max4, tid, Int32(32)) :
                      block_reduce_to_thread1(acc4, step_reduce_max4)
    if tid == Int32(1)
        @inbounds begin
            visc = _nonneg_sqrt(r4[1])
            dt1 = r4[2] > zero(T) ? _nonneg_sqrt(h / _nonneg_sqrt(r4[2])) : T(Inf)
            maxdisp = _nonneg_sqrt(r4[3])
            acoustic = h / acoustic_denominator(r4[4], visc, c₀, h)
            dt = min(Float64(GPUStepState.controlled_timestep(timestep_controller, CFL * min(dt1, acoustic))), dt_limit)
            if s[I_CLIP_OUTPUT] != 0
                dt = min(dt, f[F_TCLIP] - f[F_TIME])
            end
            d4 = 4 * maxdisp
            ov = cell_overflow !== nothing ? load_cell_overflow(cell_overflow, T) : zero(T)
            prev_dx = T(f[F_DX])
            if NetDispRebuild && cell_overflow !== nothing
                dx = prev_dx >= rebuild_limit ? prev_dx : T(2) * ov
                step_disp = prev_dx >= rebuild_limit ? d4 : max(dx - prev_dx, maxdisp)
            else
                dx = prev_dx + d4
                step_disp = d4
            end
            f[F_DT] = dt
            f[F_DISP] = step_disp
            f[F_DX] = dx
            f[F_UMAX] = Float64(visc)
            s[I_PHASE] = PHASE_DT_READY
            skin_exceeded = cell_overflow !== nothing && rebuild_skin > zero(T) && ov >= rebuild_skin
            if dx >= rebuild_limit || skin_exceeded
                s[I_STOP] = STOP_REBUILD
            else
                GPUStepState.prepare_stage_samples!(stage_sampler, step)
            end
        end
    end
    return nothing
end

"""
    launch_finish!(state, red, SimKernel, SimConstants)

Compute the time step of the next step on the device from the reduction in
`red` (see `finish_kernel!`).
With `diagnostics`, retain the selected criterion and its particle ID for
the step being started; a pending step interrupted by a rebuild keeps them.
An optional `stage_sampler` prepares motion coefficients in the same launch,
after an active timestep is ready, including the resumed rebuild path.
`dt_limit` caps the timestep before motion sampling; floating springs supply
their stability limit here. The default `Inf` retains the usual criterion.
With `commit_previous = true`, commit the preceding completed step before
selecting the next timestep. Only use this after all of that step's particle,
body and open-boundary updates have completed, in place of `launch_commit!`.
"""
@noinline function launch_finish!(@nospecialize(state::StepState), @nospecialize(red::ReductionWorkspace), @nospecialize(SimKernel),
                        @nospecialize(SimConstants); @nospecialize(diagnostics = nothing), @nospecialize(stage_sampler = nothing), dt_limit = Inf, @nospecialize(timestep_controller = nothing),
                        commit_previous::Bool = false, @nospecialize(cleaning = nothing), @nospecialize(pair_signal = nothing),
                        rebuild_limit = SimKernel.h, @nospecialize(cell_overflow = nothing), rebuild_skin = zero(typeof(state).parameters[1]),
                        net_disp_rebuild::Bool = false,
                        @nospecialize(squared_partials = nothing), squared_nblocks::Integer = 0)
    T = typeof(state).parameters[1]
    if squared_partials !== nothing
        single_warp = squared_nblocks <= 256
        thr = single_warp ? 32 : REDUCE_THREADS
        @cuda threads=thr blocks=1 finish_squared_kernel!(
            state, squared_partials, Int32(squared_nblocks),
            T(SimConstants.CFL), T(SimConstants.c₀), T(SimKernel.h),
            stage_sampler, Float64(dt_limit), timestep_controller, Val(commit_previous),
            T(rebuild_limit), cell_overflow, T(rebuild_skin),
            Val(net_disp_rebuild), Val(single_warp))
        return nothing
    end
    args = finish_arguments(red, SimKernel, SimConstants;
        diagnostics, stage_sampler, dt_limit, timestep_controller, commit_previous, cleaning, pair_signal,
        rebuild_limit, cell_overflow, rebuild_skin, net_disp_rebuild, squared_partials, squared_nblocks)
    @cuda threads=REDUCE_THREADS blocks=1 finish_kernel!(state, args...)
    return nothing
end

"""
    finish_arguments(red, SimKernel, SimConstants; commit_previous = false, ...) -> Tuple

Arguments of `finish_kernel!` after the step state, shared by `launch_finish!`
and the batch-end completion of `launch_final_step!`.
"""
function finish_arguments(red::ReductionWorkspace{SVector{3, T}}, SimKernel, SimConstants;
                          diagnostics = nothing, stage_sampler = nothing, dt_limit = Inf, timestep_controller = nothing,
                          commit_previous::Bool = false, cleaning = nothing, pair_signal = nothing,
                          rebuild_limit = SimKernel.h, cell_overflow = nothing, rebuild_skin = zero(T),
                          net_disp_rebuild::Bool = false,
                          squared_partials = nothing, squared_nblocks::Integer = 0) where {T}
    diagnostic_partial = diagnostics === nothing ? nothing : diagnostics.reduction.partial
    diagnostic_result = diagnostics === nothing ? nothing : diagnostics.result
    nb = squared_partials === nothing ? Int32(red.nblocks) : Int32(squared_nblocks)
    return (red.partial, nb, T(SimConstants.CFL), T(SimConstants.c₀), T(SimKernel.h),
            diagnostic_partial, diagnostic_result, stage_sampler, Float64(dt_limit), timestep_controller,
            Val(commit_previous), cleaning, pair_signal, T(rebuild_limit), cell_overflow, T(rebuild_skin),
            Val(net_disp_rebuild), squared_partials)
end

# Single thread. Advances the time and the iteration counter after a step ran.
function commit_kernel!(step::DeviceStep)
    return _commit_step!(step)
end

"""
    launch_commit!(state)

Commit the step that was just launched: `TotalTime += dt`, `Iteration += 1`.
"""
function launch_commit!(state::StepState)
    @cuda threads=1 blocks=1 commit_kernel!(state)
    return nothing
end

include("GPUDualSymplectic.jl")
include("GPUSymmetricInteractions.jl")

end # module
