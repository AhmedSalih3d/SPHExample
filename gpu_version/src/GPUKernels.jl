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
using ..ExternalForces: external_acceleration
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
       step_map, step_reduce, choose_lanes, choose_interaction_threads, radial_interactions_supported, symmetric_interactions_supported,
       symmetric_interaction_blocks, SYMMETRIC_DEFAULT_THREADS, scalar_sps_supported, ELEMENTWISE_THREADS,
       ContiguousTargets, ActiveWallWorkspace, active_wall_subset, active_ghost_subset, refresh_active_walls!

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
                                                                       CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT) * 2048,
                      conservative_pressure::Bool = false) where {D}
    D in (2, 3) || throw(ArgumentError("automatic GPU lane selection supports 2D and 3D, got $D"))
    scale = D == 2 ? 16 : 4
    k = choose_lanes(n; target = cld(target, scale))
    if D == 3 && conservative_pressure && n > 0 && Int(n) <= Int(target)
        return max(k, 2)
    end
    return k
end

"""
    choose_interaction_threads(n, requested = 0; conservative_pressure = false) -> Int

Resolve the interaction kernel block size. When `requested <= 0` (automatic),
selects `128` threads/block for small particle counts (`n < 24_000`) or when
`ConservativePressure` is active (matching `_CP_THREADS = 128` to avoid
register-occupancy cliffs on high-register fused interaction kernels), and
`256` threads/block once `n >= 24_000` for standard WCSPH.
"""
@inline choose_interaction_threads(n::Integer, requested::Integer = 0; conservative_pressure::Bool = false) =
    requested > 0 ? Int(requested) : ((conservative_pressure || Int(n) < 24_000) ? 128 : 256)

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
    return m - CUDA.sqrt(d * d + B[2] * B[2])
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
    p = CUDA.sqrt(p2 / T(6))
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
            n_hat = n_raw * CUDA.rsqrt(n2)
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
            nw = wall_dir * CUDA.rsqrt(w2)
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

@inline function _ale_mass_limit_factors_ratio(r::T) where {T}
    t_lo = clamp((r - T(0.5)) * (one(T) / T(0.15)), zero(T), one(T))
    t_hi = clamp((T(1.5) - r) * (one(T) / T(0.15)), zero(T), one(T))
    am = t_lo * t_lo * (T(3) - T(2) * t_lo)
    ap = t_hi * t_hi * (T(3) - T(2) * t_hi)
    return ap, am
end

@inline _ale_mass_limit_factors(m::T, m0::T) where {T} = _ale_mass_limit_factors_ratio(m / m0)

@inline function _ale_limit_mass_flux_fast(q_raw::T, ap_i::T, am_i::T, r_j::T) where {T}
    ap_j, am_j = _ale_mass_limit_factors_ratio(r_j)
    phi = q_raw >= zero(T) ? min(ap_i, am_j) : min(ap_j, am_i)
    return phi * q_raw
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
                        dᵢⱼ   = CUDA.sqrt(xᵢⱼ²)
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
                            (SPHViscosityModels.riemann_eta(SimViscosity) > 0) ||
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
                            pressure_sum += SPHViscosityModels.riemann_shock_pressure(SimViscosity, v_dot_x, dᵢⱼ, ρᵢ, ρⱼ, c₀)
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
                                            wall_n = off_j * CUDA.rsqrt(off_sq)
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

include("GPUKernelsPartitioned.jl")
include("GPUKernelsMDBC.jl")
include("GPUKernelsTimeStep.jl")
include("GPUActiveWalls.jl")

include("GPUDualSymplectic.jl")
include("GPUSymmetricInteractions.jl")

end # module
