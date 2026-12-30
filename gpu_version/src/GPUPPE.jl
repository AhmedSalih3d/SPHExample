module GPUPPE

using CUDA
using StaticArrays
using LinearAlgebra: dot
using ..SPHKernels: SPHKernelInstance, CubicSpline, Wᵢⱼ, ∇Wᵢⱼ, kernel_value_and_gradient,
    has_radial_gradient, radial_gradient_factor
using ..SPHViscosityModels: SPHViscosity, ZeroViscosity, ArtificialViscosity, Laminar, MonaghanGingold, LaminarSPS
using ..SimulationGeometry: ParticleType, Fluid, Fixed, Moving, Floating, Frozen
using ..SimulationMetaDataConfiguration: MDBCMode, NoMDBC, FreeSlipMDBC, mirror_wall_viscosity, free_slip_wall_viscosity
using ..OpenBoundaries: OpenChannel, ImpingingJet, channel_velocity, channel_ghost
using ..PeriodicBoundaries: AbstractPeriodicBoundary, PeriodicBoundary, PeriodicBox, wrap_periodic_position
using ..GPUStepState: HostStep, controlled_timestep
using ..GPUReductions: ReductionWorkspace, reduce_svector, launch_reduce!
using ..GPUCellGrid: CellGrid, cell_coords, linear_cell, local_coords, global_coords,
    cell_size, cell_anchor, row_range, clipped_row_range, load_grid, bin_scale, reach, x_reach,
    resolve_wall_cell_start, WallCellStartView, wall_mask_row, sph_clip_dz_r2, sph_clip_row_xbounds, _rel_finite,
    clip_overflow, ClipOverflowGrid, pos_cell, cell_overflow_distance, block_update_cell_overflow!,
    FastU32Div, fast_u32_div, fast_udiv,
    ActiveWallSubset, active_wall_count, active_wall_index
using ..GPUKernels: updated_ghost_velocity, wall_acceleration, prescribed_wall_acceleration,
    floating_wall_acceleration, prescribed_ghost_offset, floating_ghost_offset,
    prescribed_surface_velocity, floating_surface_velocity, prepare_prescribed_mdbc!,
    contact_offsets, normal_contact_rate, free_slip_contact_enabled

@inline function _ppe_sph_clip_dz_r2(rel, rel_ok::Bool, s, kernel::SPHKernelInstance{K, D, T}, dz::Int32, δ::T) where {K, D, T}
    return sph_clip_dz_r2(rel, rel_ok, s, kernel.sph_clip_H, δ, dz)
end

@inline function _ppe_sph_clip_row_xbounds(grid, rel, rel_ok::Bool, s,
                                           kernel::SPHKernelInstance{K, D, T},
                                           dy::Int32, r_z²::T, ok_dz::Bool, δ::T) where {K, D, T}
    return sph_clip_row_xbounds(
        grid, rel, rel_ok, s, kernel.sph_clip_H, kernel.sph_clip_H²,
        kernel.H⁻¹, δ, dy, r_z², ok_dz,
    )
end

export PPEWorkspace, solve_ppe!, launch_ppe_rhs!, launch_ppe_apply!, launch_ppe_project!,
       launch_isph_viscous!, launch_isph_wall_velocity!, launch_adami_wall_pressure!, launch_isph_shift!,
       launch_isph_predictor_update!, launch_isph_corrector_update!, compute_isph_dt,
       launch_isph_open_inlet_pressure!, launch_isph_open_boundary_values!,
       launch_isph_kernel_output!,
       ISPHTimestepDiagnostics, compute_isph_dt_with_diagnostics, record_isph_timestep_diagnostic!,
       write_isph_timestep_diagnostic_header!, write_isph_timestep_diagnostic!,
       consume_pcg_interval_telemetry!, pcg_telemetry_summary

# Device-resident PCG scalar/flag bank slots (double-buffered parity banks 0 & 1
# allow fixed even-length chunks to execute with zero host syncs and replay as a
# single cached CUDA graph).
const SC_B2      = Int32(1)
const SC_LAST_R2 = Int32(2)
const SC_RTOL2   = Int32(3)
const SC_SUM     = Int32(4)
const SC_GAUGE   = Int32(5)
const SC_B0_DAD  = Int32(6)
const SC_B0_R2   = Int32(7)
const SC_B0_RZ   = Int32(8)
const SC_B1_DAD  = Int32(9)
const SC_B1_R2   = Int32(10)
const SC_B1_RZ   = Int32(11)
const SC_B2_DAD  = Int32(12)
const SC_B2_R2   = Int32(13)
const SC_B2_RZ   = Int32(14)
const PCG_NUM_SCALARS = 14

const FL_STATUS  = Int32(1)   # 0=active, 1=converged, 2=breakdown, 3=zero_rhs, 4=maxiter
const FL_ITERS   = Int32(2)
const FL_MAXITER = Int32(3)
const FL_N_DIR   = Int32(4)
const FL_N_FLUID = Int32(5)
const FL_N_FS    = Int32(6)   # free-surface (p=0) fluid particles only (excludes outlet buffers)
const PCG_NUM_FLAGS = 6

const PCG_SCALAR_BYTES = PCG_NUM_SCALARS * sizeof(Float64)
const PCG_FLAG_BYTES   = PCG_NUM_FLAGS * sizeof(Int32)
const PCG_RAW_BYTES    = PCG_SCALAR_BYTES + PCG_FLAG_BYTES

mutable struct MixedPPEWorkspace{W}
    solver::W
    correction::CuVector{Float32}
end

@inline _bank_dad(::Val{0}) = SC_B0_DAD
@inline _bank_dad(::Val{1}) = SC_B1_DAD
@inline _bank_dad(::Val{2}) = SC_B2_DAD
@inline _bank_r2(::Val{0})  = SC_B0_R2
@inline _bank_r2(::Val{1})  = SC_B1_R2
@inline _bank_r2(::Val{2})  = SC_B2_R2
@inline _bank_rz(::Val{0})  = SC_B0_RZ
@inline _bank_rz(::Val{1})  = SC_B1_RZ
@inline _bank_rz(::Val{2})  = SC_B2_RZ
@inline _bank_next(::Val{0}) = Val(1)
@inline _bank_next(::Val{1}) = Val(2)
@inline _bank_next(::Val{2}) = Val(0)
@inline _bank_prev(::Val{0}) = Val(2)
@inline _bank_prev(::Val{1}) = Val(0)
@inline _bank_prev(::Val{2}) = Val(1)

struct _BetaVec{T, V}
    z::V
    d_prev::V
    beta::T
end
@inline Base.getindex(bv::_BetaVec, idx::Integer) = @inbounds bv.z[idx] + bv.beta * bv.d_prev[idx]

# 2-level cell-grid exact Galerkin coarse-grid metadata & scratch buffers
struct CoarseGridMeta{D}
    step::NTuple{D, Int32}
    step_shift::NTuple{D, Int32}
    dims::NTuple{D, Int32}
    inv_dims::NTuple{2, FastU32Div}   # inv_dims[1] = 1/nx, inv_dims[2] = 1/ny (or 1/(nx*ny))
    ncoarse::Int32
    periodic::NTuple{D, Bool}
    seam_shift::NTuple{D, Int32}
end

@inline function _make_coarse_meta(
    step::NTuple{2, Int32}, sh::NTuple{2, Int32}, dims::NTuple{2, Int32},
    periodic::NTuple{2, Bool} = (false, false), seam_shift::NTuple{2, Int32} = (Int32(0), Int32(0)),
)
    inv_d = (fast_u32_div(UInt32(max(Int32(1), dims[1]))), fast_u32_div(UInt32(1)))
    return CoarseGridMeta{2}(step, sh, dims, inv_d, dims[1] * dims[2], periodic, seam_shift)
end

@inline function _make_coarse_meta(
    step::NTuple{3, Int32}, sh::NTuple{3, Int32}, dims::NTuple{3, Int32},
    periodic::NTuple{3, Bool} = (false, false, false), seam_shift::NTuple{3, Int32} = (Int32(0), Int32(0), Int32(0)),
)
    nx = UInt32(max(Int32(1), dims[1]))
    ny = UInt32(max(Int32(1), dims[2]))
    inv_d = (fast_u32_div(nx), fast_u32_div(ny))
    return CoarseGridMeta{3}(step, sh, dims, inv_d, dims[1] * dims[2] * dims[3], periodic, seam_shift)
end

@inline function _coarse_coords_from_id(meta::CoarseGridMeta{2}, c::Int32)
    c0 = reinterpret(UInt32, c - Int32(1))
    nx = reinterpret(UInt32, meta.dims[1])
    cy = fast_udiv(c0, meta.inv_dims[1])
    cx = c0 - cy * nx
    return (reinterpret(Int32, cx), reinterpret(Int32, cy))
end

@inline function _coarse_coords_from_id(meta::CoarseGridMeta{3}, c::Int32)
    c0 = reinterpret(UInt32, c - Int32(1))
    nx = reinterpret(UInt32, meta.dims[1])
    ny = reinterpret(UInt32, meta.dims[2])
    t = fast_udiv(c0, meta.inv_dims[1])
    cx = c0 - t * nx
    cz = fast_udiv(t, meta.inv_dims[2])
    cy = t - cz * ny
    return (reinterpret(Int32, cx), reinterpret(Int32, cy), reinterpret(Int32, cz))
end

@inline function _red_add_f32_ptr!(ptr::UInt64, val::Float32)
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

@inline function _red_add_f64_ptr!(ptr::UInt64, val::Float64)
    Base.llvmcall(
        ("""
         define void @entry(i64 %p, double %v) alwaysinline {
             call void asm sideeffect "red.relaxed.gpu.global.add.f64 [\$0], \$1;", "l,d"(i64 %p, double %v)
             ret void
         }
         """, "entry"),
        Nothing, Tuple{UInt64, Float64}, ptr, val)
    return nothing
end

@inline function _red_add_i32_ptr!(ptr::UInt64, val::Int32)
    Base.llvmcall(
        ("""
         define void @entry(i64 %p, i32 %v) alwaysinline {
             call void asm sideeffect "red.relaxed.gpu.global.add.s32 [\$0], \$1;", "l,r"(i64 %p, i32 %v)
             ret void
         }
         """, "entry"),
        Nothing, Tuple{UInt64, Int32}, ptr, val)
    return nothing
end

@inline function _red_add_f64!(arr::CuDeviceVector{Float64}, idx::Int32, val::Float64)
    _red_add_f64_ptr!(UInt64(reinterpret(UInt, pointer(arr, idx))), val)
    return nothing
end

@inline function _red_add_pcg!(arr::CuDeviceVector{Float32}, idx::Int32, val::Float32)
    _red_add_f32_ptr!(UInt64(reinterpret(UInt, pointer(arr, idx))), val)
    return nothing
end
@inline function _red_add_pcg!(arr::CuDeviceVector{Float64}, idx::Int32, val::Float64)
    _red_add_f64_ptr!(UInt64(reinterpret(UInt, pointer(arr, idx))), val)
    return nothing
end

@inline function _red_add_i32!(arr::CuDeviceVector{Int32}, idx::Int32, val::Int32)
    _red_add_i32_ptr!(UInt64(reinterpret(UInt, pointer(arr, idx))), val)
    return nothing
end

@inline function _mg_atomic_add!(arr::CuDeviceVector{Float32}, idx::Int32, val::Float32)
    _red_add_f32_ptr!(UInt64(reinterpret(UInt, pointer(arr, idx))), val)
    return nothing
end
@inline function _mg_atomic_add!(arr::CuDeviceVector{Float64}, idx::Int32, val::Float64)
    _red_add_f64_ptr!(UInt64(reinterpret(UInt, pointer(arr, idx))), val)
    return nothing
end

@inline _pow2_shift(s::Int32) = (s > Int32(0) && (s & (s - Int32(1))) == Int32(0)) ? Int32(trailing_zeros(s)) : Int32(-1)
@inline _mg_sb_cap(::Type{Float32}) = Int32(3840)
@inline _mg_sb_cap(::Type{Float64}) = Int32(1920)
@inline _mg_sb_cap(::Type{T}) where {T} = Int32(1920)

const CoarseAssembleKey = Tuple{Int, Int, Int, Bool, Bool, Float64, Float64}
const PPE_MODE = (jacobi = 1, chebyshev = 2, multigrid = 3, multigrid_additive = 4,
    multigrid_persistent = 5, multigrid_smoothed = 6, multigrid_threelevel = 7,
    multigrid_complement = 8, multigrid_folded = 9)

@inline function _ppe_preconditioner_id(name::Symbol)
    id = get(PPE_MODE, name, 0)
    id != 0 || throw(ArgumentError("Unsupported ISPH PPE preconditioner :$name; expected :$(join(keys(PPE_MODE), ", :"))"))
    return id
end

@inline _resident_ppe_preconditioner(id) = id >= PPE_MODE.multigrid_persistent
@inline _unsmoothed_resident_ppe_preconditioner(id) = _resident_ppe_preconditioner(id) && id != PPE_MODE.multigrid_smoothed

mutable struct CoarseGridWorkspace{D, T<:AbstractFloat}
    capacity::Int
    nstencil::Int
    coarse_id::CuVector{Int32}
    diag::CuVector{T}
    inv_diag::CuVector{T}
    off::CuVector{T}             # SoA: off[(slot - 1) * capacity + c], slot in 1:nstencil
    r_c::CuVector{T}
    u_c::CuVector{T}
    u_alt::CuVector{T}
    p_c::CuVector{T}
    complement_diag::Union{Nothing, CuVector{T}}
    folded_stencil::Union{Nothing, CuVector{T}}
    folded_operator::Union{Nothing, Tuple{SPHKernelInstance, CellGrid, Bool}}
    meta::CoarseGridMeta{D}
    meta_dev::CuVector{CoarseGridMeta{D}}
    generation::Int
    meta_loaded::Bool
    assembled::Bool
    assembled_key::CoarseAssembleKey
    assembled_meta::CoarseGridMeta{D}
    steps_since_assemble::Int
end

function CoarseGridWorkspace{D, T}(n_particles::Int, initial_cap::Int = 512) where {D, T<:AbstractFloat}
    cap = max(64, Int(initial_cap))
    nst = D == 2 ? 8 : 26
    z = ntuple(_ -> Int32(1), Val(D))
    s = ntuple(_ -> Int32(0), Val(D))
    m = _make_coarse_meta(z, s, z)
    return CoarseGridWorkspace{D, T}(
        cap,
        nst,
        CUDA.zeros(Int32, n_particles),
        CUDA.zeros(T, cap),
        CUDA.zeros(T, cap),
        CUDA.zeros(T, nst * cap),
        CUDA.zeros(T, cap),
        CUDA.zeros(T, cap),
        CUDA.zeros(T, cap),
        CUDA.zeros(T, cap),
        nothing,
        nothing,
        nothing,
        m,
        CuArray([m]),
        0,
        false,
        false,
        (-1, -1, -1, false, false, 0.0, 0.0),
        m,
        0,
    )
end

function _ensure_mg_capacity!(mg::CoarseGridWorkspace{D, T}, ncoarse::Int) where {D, T}
    ncoarse <= mg.capacity && return nothing
    new_cap = max(ncoarse, (3 * mg.capacity) ÷ 2 + 64)
    old_diag, old_inv, old_off = mg.diag, mg.inv_diag, mg.off
    old_r, old_u, old_u_alt, old_p = mg.r_c, mg.u_c, mg.u_alt, mg.p_c
    old_complement, old_folded = mg.complement_diag, mg.folded_stencil
    mg.diag = CUDA.zeros(T, new_cap)
    mg.inv_diag = CUDA.zeros(T, new_cap)
    mg.off = CUDA.zeros(T, mg.nstencil * new_cap)
    mg.r_c = CUDA.zeros(T, new_cap)
    mg.u_c = CUDA.zeros(T, new_cap)
    mg.u_alt = CUDA.zeros(T, new_cap)
    mg.p_c = CUDA.zeros(T, new_cap)
    mg.complement_diag = nothing
    mg.folded_stencil = nothing
    mg.folded_operator = nothing
    mg.capacity = new_cap
    mg.generation += 1
    mg.assembled = false
    CUDA.unsafe_free!(old_diag); CUDA.unsafe_free!(old_inv); CUDA.unsafe_free!(old_off)
    CUDA.unsafe_free!(old_r); CUDA.unsafe_free!(old_u); CUDA.unsafe_free!(old_u_alt); CUDA.unsafe_free!(old_p)
    old_complement === nothing || CUDA.unsafe_free!(old_complement)
    old_folded === nothing || CUDA.unsafe_free!(old_folded)
    return nothing
end

function _ensure_mg_variant!(mg::CoarseGridWorkspace{D, T}, precond_id) where {D, T}
    if precond_id == PPE_MODE.multigrid_complement
        if mg.complement_diag === nothing
            mg.complement_diag = CuVector{T}(undef, mg.capacity)
        end
        return mg.complement_diag
    elseif precond_id == PPE_MODE.multigrid_folded
        if mg.folded_stencil === nothing
            mg.folded_stencil = CuVector{T}(undef, 25 * mg.capacity)
        end
        return mg.folded_stencil
    end
    return nothing
end

# Keys describe graph topology; pointer and launch-value fingerprints are stored separately for in-place updates.
const PCGGraphKey = NamedTuple
const PCGGraphAlternate = Tuple{CUDA.CuGraphExec, Tuple}

"""
    PPEWorkspace{T}(n; sps=false, lazy_pcg=false)

Reusable GPU scratch buffers for matrix-free Preconditioned Conjugate Gradient
(PCG) solution of the Incompressible SPH (ISPH) Pressure Poisson Equation
(Cummins & Rudman 1999; Lind et al. 2012; Asai et al. 2012), including
device-resident double-buffered working-precision PCG scalar/flag banks,
pinned host readback mirror, lazy Chebyshev/2-level cell-grid multigrid scratch,
pointer-updatable CUDA graph cache, and optional Float32 defect-correction workspace for
Float64 solves. With `lazy_pcg=true`, allocate the preconditioned residual and
alternate direction only when the selected solver needs them.
"""
struct PPEFastGraphEntry
    exec::CUDA.CuGraphExec
    flags::UInt64
    ints::NTuple{10, Int64}
    floats::NTuple{18, Float64}
    ptrs::NTuple{25, UInt}
    kernel_type::DataType
    pos_type::DataType
    vel_type::DataType
    type_type::DataType
    gm_type::DataType
end

struct PressureSubspace{T}
    basis::NTuple{4, CuVector{T}}
    scratch::CuVector{T}
    dots::CuVector{Float64}
    recycle::Bool
end

PressureSubspace{T}(n, recycle) where {T} = PressureSubspace(
    ntuple(_ -> CUDA.zeros(T, n), 4), CuVector{T}(undef, n), CUDA.zeros(Float64, 8), recycle)

struct ISPHStepRecord
    dt::Float64
    residual::Float64
    iterations::Int32
    status::Int32
    free_surface::Int32
end

struct ISPHStepBatch
    device::CuVector{ISPHStepRecord}
    host::Vector{ISPHStepRecord}
end

mutable struct PPEWorkspace{T<:AbstractFloat}
    b::CuVector{T}                # PPE RHS
    diag::CuVector{T}             # Jacobi diagonal D_i > 0
    inv_diag::CuVector{T}         # Precomputed (D_i + g_reg)^{-1} (0 on non-interior/Dirichlet)
    r::CuVector{T}                # PCG residual
    z::CuVector{T}                # Preconditioned residual M^{-1} r
    d::CuVector{T}                # PCG search direction (even parity)
    d_alt::CuVector{T}            # PCG search direction (odd parity, for fused d = z + β d)
    Ad::CuVector{T}               # Matrix-free operator output (-L) d
    cheb_aux::CuVector{T}         # Lazy scratch for :chebyshev preconditioner
    free_surface::CuVector{UInt8} # 1 = free-surface p=0, 2 = outlet Dirichlet p=p_out
    lambda_min::CuVector{T}       # Lazy scratch: renormalization matrix λ_min (:geometric FS)
    fs_normal::CuVector{T}        # Lazy scratch: flat D*n candidate outward unit normals (:geometric FS)
    strain_rate::CuVector{T}      # |S| buffer for LaminarSPS (empty unless needed)
    raw_dev::CuVector{UInt8}      # Combined device scalar + flag bank
    raw_host::Vector{UInt8}       # Pinned host mirror for single-DMA chunk readbacks
    step_params_raw_dev::CuVector{UInt8}
    step_params_raw_host::Vector{UInt8}
    step_params_f64::CuVector{Float64} # [rtol2, dt]
    step_params_i32::CuVector{Int32}   # [stamp_val]
    step_params_f64_host::Vector{Float64}
    step_params_i32_host::Vector{Int32}
    pcg_scalars::CuVector{T}
    pcg_flags::CuVector{Int32}
    pcg_scalars_host::Vector{T}
    pcg_flags_host::Vector{Int32}
    cfl_red::ReductionWorkspace{SVector{2, T}}
    mg::Union{Nothing, CoarseGridWorkspace{2, T}, CoarseGridWorkspace{3, T}}
    row_masks::Union{CuMatrix{Tuple{Int32, UInt32}}, CuMatrix{UInt64}}
    row_masks_active::Bool
    nbr_count::CuVector{Int32}
    nbr_slice_width::CuVector{Int32}
    nbr_slice_ptr::CuVector{Int32}
    nbr_j::Union{CuVector{UInt16}, CuVector{Int32}}
    nbr_w::CuVector{T}
    nbr_w16::CuVector{Float16}
    nbr_kmax::Int
    nbr_total_entries::Int
    graphs::Dict{PCGGraphKey, CUDA.CuGraphExec}
    graph_signatures::Dict{PCGGraphKey, Tuple}
    graph_alternates::Dict{PCGGraphKey, Vector{PCGGraphAlternate}}
    fast_graphs::Vector{PPEFastGraphEntry}
    fast_graph_next::Int
    l2_bytes::Int
    graph_generation::Int
    graph_prepared::Set{Tuple{Int, Int, Int, Bool, Bool, Bool, Bool, Int}}
    pipeline_prepared::Set{PCGGraphKey}
    graph_batches::Int
    direct_batches::Int
    graph_capture_failures::Int
    graph_capture_error::Union{Nothing, String}
    readbacks::Int
    total_pcg_iters::Int
    total_steps::Int
    max_rel_res::Float64
    last_pcg_iters::Int
    last_rel_res::Float64
    last_free_surface_count::Int
    total_free_surface_count::Int
    max_free_surface_count::Int
    interval_pcg_iters::Int
    interval_steps::Int
    interval_max_rel_res::Float64
    wall_fluid_stamp::CuVector{Int32}
    wall_fluid_stamp_val::Int32
    coarse_assemblies::Int
    coarse_reuses::Int
    mixed::Union{Nothing, MixedPPEWorkspace}
    subspace::Union{Nothing, PressureSubspace{T}}
    step_batch::Union{Nothing, ISPHStepBatch}
end

const STEP_PARAMS_RAW_BYTES = 2 * sizeof(Float64) + sizeof(Int32)

function _upload_step_params!(ws::PPEWorkspace, rtol2::Float64, dt::Float64, stamp_val::Int32)
    @inbounds begin
        ws.step_params_f64_host[1] = rtol2
        ws.step_params_f64_host[2] = dt
        ws.step_params_i32_host[1] = stamp_val
    end
    stream = CUDA.stream()
    GC.@preserve ws begin
        unsafe_copyto!(pointer(ws.step_params_raw_dev), pointer(ws.step_params_raw_host), STEP_PARAMS_RAW_BYTES; stream, async = true)
    end
    return nothing
end

function _carve_ppe_scratch_vectors(::Type{T}, n::Int, scratch_pools::Tuple, lazy_pcg::Bool) where {T<:AbstractFloat}
    # Priority order: Ad first (so Ad aliases acc_proj, never cl.ReorderScratch, keeping
    # _reorder_isph_pressure!(..., cl.Perm) safe while reading Perm).
    slots = Vector{Union{Nothing, CuVector{T}}}(nothing, 8)
    if n > 0 && !isempty(scratch_pools)
        need_bytes = n * sizeof(T)
        idx = 1
        for pool in scratch_pools
            idx > 8 && break
            pool isa CuArray || continue
            pool_bytes = length(pool) * sizeof(eltype(pool))
            off = 0
            base_ptr = UInt(pointer(pool))
            while idx <= 8 && off + need_bytes <= pool_bytes
                slots[idx] = unsafe_wrap(CuArray, CuPtr{T}(base_ptr + UInt(off)), n; own = false)
                off += need_bytes
                idx += 1
            end
        end
    end
    alloc_or(s, len) = s !== nothing ? s : CUDA.zeros(T, len)
    Ad_v       = alloc_or(slots[1], n)
    b_v        = alloc_or(slots[2], n)
    diag_v     = alloc_or(slots[3], n)
    inv_diag_v = alloc_or(slots[4], n)
    r_v        = alloc_or(slots[5], n)
    d_v        = alloc_or(slots[6], n)
    z_v        = alloc_or(slots[7], lazy_pcg ? 0 : n)
    d_alt_v    = alloc_or(slots[8], lazy_pcg ? 0 : n)
    return (b_v, diag_v, inv_diag_v, r_v, z_v, d_v, d_alt_v, Ad_v)
end

function PPEWorkspace{T}(n::Integer; sps::Bool = false, lazy_pcg::Bool = false, scratch_pools::Tuple = ()) where {T<:AbstractFloat}
    n_int = Int(n)
    raw_host = zeros(UInt8, PCG_RAW_BYTES)
    try
        CUDA.pin(raw_host)
    catch
    end
    raw_dev = CuArray(raw_host)
    step_params_raw_host = zeros(UInt8, STEP_PARAMS_RAW_BYTES)
    try
        CUDA.pin(step_params_raw_host)
    catch
    end
    step_params_raw_dev = CuArray(step_params_raw_host)
    step_params_f64 = unsafe_wrap(CuArray, CuPtr{Float64}(pointer(step_params_raw_dev)), 2; own = false)
    step_params_i32 = unsafe_wrap(CuArray, CuPtr{Int32}(pointer(step_params_raw_dev, 2 * sizeof(Float64) + 1)), 1; own = false)
    step_params_f64_host = unsafe_wrap(Vector{Float64}, Ptr{Float64}(pointer(step_params_raw_host)), 2; own = false)
    step_params_i32_host = unsafe_wrap(Vector{Int32}, Ptr{Int32}(pointer(step_params_raw_host, 2 * sizeof(Float64) + 1)), 1; own = false)
    pcg_scalars = unsafe_wrap(CuArray, CuPtr{T}(pointer(raw_dev)), PCG_NUM_SCALARS; own = false)
    pcg_flags = unsafe_wrap(CuArray, CuPtr{Int32}(pointer(raw_dev, PCG_SCALAR_BYTES + 1)), PCG_NUM_FLAGS; own = false)
    pcg_scalars_host = unsafe_wrap(Vector{T}, Ptr{T}(pointer(raw_host)), PCG_NUM_SCALARS; own = false)
    pcg_flags_host = unsafe_wrap(Vector{Int32}, Ptr{Int32}(pointer(raw_host, PCG_SCALAR_BYTES + 1)), PCG_NUM_FLAGS; own = false)
    b_v, diag_v, inv_diag_v, r_v, z_v, d_v, d_alt_v, Ad_v = _carve_ppe_scratch_vectors(T, n_int, scratch_pools, lazy_pcg)
    return PPEWorkspace{T}(
        b_v,
        diag_v,
        inv_diag_v,
        r_v,
        z_v,
        d_v,
        d_alt_v,
        Ad_v,
        CuVector{T}(undef, 0),
        CUDA.zeros(UInt8, n_int),
        CuVector{T}(undef, 0),
        CuVector{T}(undef, 0),
        sps ? CUDA.zeros(T, n_int) : CuVector{T}(undef, 0),
        raw_dev,
        raw_host,
        step_params_raw_dev,
        step_params_raw_host,
        step_params_f64,
        step_params_i32,
        step_params_f64_host,
        step_params_i32_host,
        pcg_scalars,
        pcg_flags,
        pcg_scalars_host,
        pcg_flags_host,
        ReductionWorkspace{SVector{2, T}}(max(1, n_int)),
        nothing,
        CuMatrix{Tuple{Int32, UInt32}}(undef, 0, 3),
        false,
        CuVector{Int32}(undef, 0),
        CuVector{Int32}(undef, 0),
        CuVector{Int32}(undef, 0),
        n_int <= typemax(UInt16) ? CuVector{UInt16}(undef, 0) : CuVector{Int32}(undef, 0),
        CuVector{T}(undef, 0),
        CuVector{Float16}(undef, 0),
        0,
        0,
        Dict{PCGGraphKey, CUDA.CuGraphExec}(),
        Dict{PCGGraphKey, Tuple}(),
        Dict{PCGGraphKey, Vector{PCGGraphAlternate}}(),
        PPEFastGraphEntry[],
        1,
        Int(CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_L2_CACHE_SIZE)),
        -1,
        Set{Tuple{Int, Int, Int, Bool, Bool, Bool, Bool, Int}}(),
        Set{PCGGraphKey}(),
        0,
        0,
        0,
        nothing,
        0,
        0,
        0,
        0.0,
        0,
        0.0,
        0,
        0,
        0,
        0,
        0,
        0.0,
        CuVector{Int32}(undef, 0),
        Int32(0),
        0,
        0,
        nothing,
        nothing,
        nothing,
    )
end

function _ensure_mixed_ppe_workspace!(ws::PPEWorkspace{Float64}, n::Int)
    mixed = ws.mixed
    if !(mixed isa MixedPPEWorkspace{PPEWorkspace{Float32}}) ||
       length(mixed.correction) != n || length(mixed.solver.b) != n
        solver = PPEWorkspace{Float32}(n)
        mixed = MixedPPEWorkspace{typeof(solver)}(solver, CUDA.zeros(Float32, n))
        ws.mixed = mixed
    end
    return mixed::MixedPPEWorkspace{PPEWorkspace{Float32}}
end

@inline _captured_graph_count(ws::PPEWorkspace) = length(ws.graphs) + sum(length, values(ws.graph_alternates); init = 0)
@inline _pcg_graph_pointer(::Nothing) = zero(UInt)
@inline _pcg_graph_pointer(x::WallCellStartView) = UInt(pointer(x.data))
@inline _pcg_graph_pointer(x::AbstractArray) = (p = parent(x); p === x ? (x isa CuArray ? UInt(pointer(x)) : zero(UInt)) : _pcg_graph_pointer(p))
@inline _pcg_graph_pointer(x::ClipOverflowGrid) = hash(_pcg_graph_pointer(x.cell_overflow), hash(_pcg_graph_pointer(x.grid)))
@inline _pcg_graph_pointer(x) = zero(UInt)

function _pcg_graph_pointer_signature(ws::PPEWorkspace, input_arrays::Tuple, mg, coarse_variant = nothing)
    workspace_arrays = (
        ws.b, ws.diag, ws.inv_diag, ws.r, ws.z, ws.d, ws.d_alt, ws.Ad,
        ws.cheb_aux, ws.free_surface, ws.lambda_min, ws.fs_normal, ws.strain_rate,
        ws.raw_dev, ws.step_params_raw_dev, ws.pcg_scalars, ws.pcg_flags,
        ws.nbr_count, ws.nbr_slice_width, ws.nbr_slice_ptr, ws.nbr_j,
        ws.nbr_w, ws.nbr_w16, ws.wall_fluid_stamp, ws.row_masks,
    )
    mg_arrays = mg === nothing ? () : (
        mg.coarse_id, mg.meta_dev, mg.diag, mg.inv_diag, mg.off,
        mg.r_c, mg.u_c, mg.u_alt, mg.p_c, coarse_variant,
    )
    return (
        map(_pcg_graph_pointer, input_arrays)...,
        map(_pcg_graph_pointer, workspace_arrays)...,
        map(_pcg_graph_pointer, mg_arrays)...,
        ws.subspace === nothing ? () : (map(_pcg_graph_pointer, ws.subspace.basis), _pcg_graph_pointer(ws.subspace.dots), _pcg_graph_pointer(ws.subspace.scratch), ws.subspace.recycle),
    )
end

@noinline function _launch_or_update_pcg_graph!(
    ws::PPEWorkspace, key::PCGGraphKey, signature::Tuple, enqueue,
)
    exec = get(ws.graphs, key, nothing)
    old_signature = get(ws.graph_signatures, key, nothing)
    if exec !== nothing && old_signature == signature
        CUDA.launch(exec)
        ws.graph_batches += 1
        return true
    end

    alternates = get(ws.graph_alternates, key, nothing)
    if alternates !== nothing
        for (i, (candidate, saved)) in pairs(alternates)
            saved == signature || continue
            alternates[i] = (exec, old_signature)
            ws.graphs[key] = candidate
            ws.graph_signatures[key] = signature
            CUDA.launch(candidate)
            ws.graph_batches += 1
            return true
        end
    end
    capture_error = Ref{Union{Nothing, String}}(nothing)
    graph = CUDA.capture(; flags = CUDA.STREAM_CAPTURE_MODE_RELAXED, throw_error = false) do
        try
            enqueue()
        catch err
            capture_error[] = sprint(showerror, err)
            rethrow()
        end
    end
    if graph === nothing
        if ws.graph_capture_error === nothing
            ws.graph_capture_error = something(
                capture_error[],
                "CUDA invalidated capture without exposing an underlying exception.",
            )
            @warn "PPE CUDA graph capture failed; this batch will use direct kernel launches." cause = ws.graph_capture_error graph_kind = key.kind
        end
        return false
    end

    # Both pressure phases see independent pressure and particle-sort swaps (2 x 2).
    max_alternates = key.kind in (:solve_pipeline, :isph_project_shift) ? 3 : 1
    replacement = alternates !== nothing && length(alternates) == max_alternates ? popfirst!(alternates)[1] : nothing
    if replacement !== nothing
        filter!(e -> e.exec !== replacement, ws.fast_graphs)
    end
    if replacement === nothing || !CUDA.update(replacement, graph; throw_error = false)
        replacement = CUDA.instantiate(graph)
    end
    if exec !== nothing
        if alternates === nothing
            alternates = ws.graph_alternates[key] = PCGGraphAlternate[]
        end
        push!(alternates, (exec, old_signature))
    end
    ws.graphs[key] = replacement
    ws.graph_signatures[key] = signature
    CUDA.launch(replacement)
    ws.graph_batches += 1
    return true
end

@inline function _advance_wall_stamp!(ws::PPEWorkspace, n::Int)
    if length(ws.wall_fluid_stamp) < n
        ws.wall_fluid_stamp = CUDA.zeros(Int32, n)
        ws.wall_fluid_stamp_val = Int32(1)
    elseif ws.wall_fluid_stamp_val == typemax(Int32)
        CUDA.fill!(ws.wall_fluid_stamp, Int32(0))
        ws.wall_fluid_stamp_val = Int32(1)
    else
        ws.wall_fluid_stamp_val += Int32(1)
    end
    return ws.wall_fluid_stamp_val
end

function consume_pcg_interval_telemetry!(ws::PPEWorkspace)
    steps = ws.interval_steps
    mean_iterations = steps > 0 ? ws.interval_pcg_iters / steps : NaN
    max_residual = steps > 0 ? ws.interval_max_rel_res : 0.0
    free_surface_particles = ws.last_free_surface_count
    ws.interval_pcg_iters = 0
    ws.interval_steps = 0
    ws.interval_max_rel_res = 0.0
    return (; steps, mean_iterations, max_residual, free_surface_particles)
end

function pcg_telemetry_summary(ws::PPEWorkspace)
    solves = ws.total_steps
    return (;
        solves,
        total_iterations = ws.total_pcg_iters,
        mean_iterations = solves > 0 ? ws.total_pcg_iters / solves : NaN,
        max_residual = solves > 0 ? ws.max_rel_res : 0.0,
        last_iterations = ws.last_pcg_iters,
        last_residual = ws.last_rel_res,
        free_surface_particles = ws.last_free_surface_count,
        mean_free_surface_particles = solves > 0 ? ws.total_free_surface_count / solves : 0.0,
        max_free_surface_particles = ws.max_free_surface_count,
    )
end

include("GPUISPHBatch.jl")

function _readback_pcg_state!(ws::PPEWorkspace, dt_device = nothing, dt_host = nothing)
    if (dt_device === nothing) != (dt_host === nothing)
        throw(ArgumentError("ISPH timestep readback requires both device and host buffers"))
    end
    if dt_device !== nothing && (length(dt_device) != 1 || length(dt_host) != 1)
        throw(DimensionMismatch("ISPH timestep readback buffers must both have length 1"))
    end
    GC.@preserve ws dt_device dt_host begin
        stream = CUDA.stream()
        try
            unsafe_copyto!(pointer(ws.raw_host), pointer(ws.raw_dev), PCG_RAW_BYTES; stream, async = true)
            if dt_device !== nothing
                unsafe_copyto!(pointer(dt_host), pointer(dt_device), 1; stream, async = true)
            end
        finally
            CUDA.synchronize(stream)
        end
    end
    ws.readbacks += 1
    return nothing
end

@inline function _ensure_cheb_aux!(ws::PPEWorkspace{T}, n::Int) where {T}
    if length(ws.cheb_aux) != n
        ws.cheb_aux = CUDA.zeros(T, n)
    end
    return ws.cheb_aux
end

@inline function _ensure_mg_workspace!(ws::PPEWorkspace{T}, ::Val{D}, n::Int, ncoarse::Int) where {D, T}
    mg = ws.mg
    if !(mg isa CoarseGridWorkspace{D, T}) || length(mg.coarse_id) != n
        mg = CoarseGridWorkspace{D, T}(n, max(512, ncoarse))
        ws.mg = mg
    else
        _ensure_mg_capacity!(mg, ncoarse)
    end
    return mg::CoarseGridWorkspace{D, T}
end

@inline function _thread_id()
    return (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
end

@inline _target_fluid_count(::Nothing, n::Int32) = n
@inline _target_fluid_count(n_fluid_dev, ::Int32) = @inbounds n_fluid_dev[1]

@inline function _warp_sum_f64(v::Float64)
    mask = UInt32(0xffffffff)
    v += CUDA.shfl_down_sync(mask, v, Int32(16))
    v += CUDA.shfl_down_sync(mask, v, Int32(8))
    v += CUDA.shfl_down_sync(mask, v, Int32(4))
    v += CUDA.shfl_down_sync(mask, v, Int32(2))
    v += CUDA.shfl_down_sync(mask, v, Int32(1))
    return v
end

@inline function _warp_sum_i32(v::Int32)
    mask = UInt32(0xffffffff)
    v += CUDA.shfl_down_sync(mask, v, Int32(16))
    v += CUDA.shfl_down_sync(mask, v, Int32(8))
    v += CUDA.shfl_down_sync(mask, v, Int32(4))
    v += CUDA.shfl_down_sync(mask, v, Int32(2))
    v += CUDA.shfl_down_sync(mask, v, Int32(1))
    return v
end

@inline function _block_sum_f64(val::Float64)
    tid = threadIdx().x
    lane = (tid - Int32(1)) & Int32(31)
    warp = ((tid - Int32(1)) >> Int32(5)) + Int32(1)
    nwarps = (blockDim().x + Int32(31)) >> Int32(5)
    shmem = CuStaticSharedArray(Float64, 32)
    v = _warp_sum_f64(val)
    if lane == Int32(0)
        @inbounds shmem[warp] = v
    end
    sync_threads()
    if warp == Int32(1)
        v = lane < nwarps ? (@inbounds shmem[lane + Int32(1)]) : 0.0
        v = _warp_sum_f64(v)
    end
    return v
end

@inline function _block_sum_T(val::T) where {T<:Union{Float32, Float64}}
    tid = threadIdx().x
    lane = (tid - Int32(1)) & Int32(31)
    warp = ((tid - Int32(1)) >> Int32(5)) + Int32(1)
    nwarps = (blockDim().x + Int32(31)) >> Int32(5)
    shmem = CuStaticSharedArray(T, 32)
    v = _warp_sum_T(val)
    if lane == Int32(0)
        @inbounds shmem[warp] = v
    end
    sync_threads()
    if warp == Int32(1)
        v = lane < nwarps ? (@inbounds shmem[lane + Int32(1)]) : zero(T)
        v = _warp_sum_T(v)
    end
    return v
end

@inline function _block_sum_2f64(v1::Float64, v2::Float64)
    tid = threadIdx().x
    lane = (tid - Int32(1)) & Int32(31)
    warp = ((tid - Int32(1)) >> Int32(5)) + Int32(1)
    nwarps = (blockDim().x + Int32(31)) >> Int32(5)
    sh1 = CuStaticSharedArray(Float64, 32)
    sh2 = CuStaticSharedArray(Float64, 32)
    s1 = _warp_sum_f64(v1)
    s2 = _warp_sum_f64(v2)
    if lane == Int32(0)
        @inbounds sh1[warp] = s1
        @inbounds sh2[warp] = s2
    end
    sync_threads()
    if warp == Int32(1)
        s1 = lane < nwarps ? (@inbounds sh1[lane + Int32(1)]) : 0.0
        s2 = lane < nwarps ? (@inbounds sh2[lane + Int32(1)]) : 0.0
        s1 = _warp_sum_f64(s1)
        s2 = _warp_sum_f64(s2)
    end
    return s1, s2
end

@inline function _block_sum_2T(v1::T, v2::T) where {T<:Union{Float32, Float64}}
    tid = threadIdx().x
    lane = (tid - Int32(1)) & Int32(31)
    warp = ((tid - Int32(1)) >> Int32(5)) + Int32(1)
    nwarps = (blockDim().x + Int32(31)) >> Int32(5)
    sh1 = CuStaticSharedArray(T, 32)
    sh2 = CuStaticSharedArray(T, 32)
    s1 = _warp_sum_T(v1)
    s2 = _warp_sum_T(v2)
    if lane == Int32(0)
        @inbounds sh1[warp] = s1
        @inbounds sh2[warp] = s2
    end
    sync_threads()
    if warp == Int32(1)
        s1 = lane < nwarps ? (@inbounds sh1[lane + Int32(1)]) : zero(T)
        s2 = lane < nwarps ? (@inbounds sh2[lane + Int32(1)]) : zero(T)
        s1 = _warp_sum_T(s1)
        s2 = _warp_sum_T(s2)
    end
    return s1, s2
end

@inline function _block_sum_rhs_stats(bsum::T, ndir::Int32, nfl::Int32, nfs::Int32) where {T<:Union{Float32, Float64}}
    tid = threadIdx().x
    lane = (tid - Int32(1)) & Int32(31)
    warp = ((tid - Int32(1)) >> Int32(5)) + Int32(1)
    nwarps = (blockDim().x + Int32(31)) >> Int32(5)
    shb = CuStaticSharedArray(T, 32)
    shd = CuStaticSharedArray(Int32, 32)
    shf = CuStaticSharedArray(Int32, 32)
    shs = CuStaticSharedArray(Int32, 32)
    sb = _warp_sum_T(bsum)
    sd = _warp_sum_i32(ndir)
    sf = _warp_sum_i32(nfl)
    ss = _warp_sum_i32(nfs)
    if lane == Int32(0)
        @inbounds shb[warp] = sb
        @inbounds shd[warp] = sd
        @inbounds shf[warp] = sf
        @inbounds shs[warp] = ss
    end
    sync_threads()
    if warp == Int32(1)
        sb = lane < nwarps ? (@inbounds shb[lane + Int32(1)]) : zero(T)
        sd = lane < nwarps ? (@inbounds shd[lane + Int32(1)]) : Int32(0)
        sf = lane < nwarps ? (@inbounds shf[lane + Int32(1)]) : Int32(0)
        ss = lane < nwarps ? (@inbounds shs[lane + Int32(1)]) : Int32(0)
        sb = _warp_sum_T(sb)
        sd = _warp_sum_i32(sd)
        sf = _warp_sum_i32(sf)
        ss = _warp_sum_i32(ss)
    end
    return sb, sd, sf, ss
end

@inline function _warp_sum_T(v::T) where {T<:Union{Float32, Float64}}
    mask = UInt32(0xffffffff)
    v += CUDA.shfl_down_sync(mask, v, Int32(16))
    v += CUDA.shfl_down_sync(mask, v, Int32(8))
    v += CUDA.shfl_down_sync(mask, v, Int32(4))
    v += CUDA.shfl_down_sync(mask, v, Int32(2))
    v += CUDA.shfl_down_sync(mask, v, Int32(1))
    return v
end

# Warp-aggregated atomic addition to coarse cell `ci` (`ci == 0` is skipped).
# Cell-sorted fluid particles nearly always share the same coarse cell across
# all 32 warp lanes, collapsing 32 global atomics into 1.
@inline function _warp_add_coarse!(r_c::CuDeviceVector{T}, ci::Int32, val::T) where {T}
    mask = UInt32(0xffffffff)
    c0 = CUDA.shfl_sync(mask, ci, Int32(1))
    if CUDA.vote_all_sync(mask, ci == c0)
        if c0 > Int32(0)
            s = _warp_sum_T(val)
            if ((threadIdx().x - Int32(1)) & Int32(31)) == Int32(0)
                _mg_atomic_add!(r_c, c0, s)
            end
        end
    elseif ci > Int32(0)
        _mg_atomic_add!(r_c, ci, val)
    end
    return nothing
end

# Scalar radial PPE Laplacian pair weight: -2 V₀ (xᵢⱼ ⋅ ∇ᵢWᵢⱼ) / (d² + η²)
@inline function _ppe_pair_weight(
    SimKernel::SPHKernelInstance{<:Any, D, T}, xij::SVector{D, T}, d2::T, neg2_vol0::T,
) where {D, T}
    d = CUDA.sqrt(d2)
    q = d * SimKernel.h⁻¹
    if has_radial_gradient(SimKernel)
        rf = radial_gradient_factor(SimKernel, q, d)
        return neg2_vol0 * rf * (d2 / (d2 + SimKernel.η²))
    else
        gW = ∇Wᵢⱼ(SimKernel, q, xij)
        return neg2_vol0 * dot(xij, gW) / (d2 + SimKernel.η²)
    end
end

@inline function _coarse_div(a::Int32, step::Int32, sh::Int32)
    return sh >= Int32(0) ? (a >> sh) : reinterpret(Int32, Base.udiv_int(reinterpret(UInt32, a), reinterpret(UInt32, step)))
end

@inline function _coarse_coords_and_id(
    grid::CellGrid{2, R, Rx}, meta::CoarseGridMeta{2}, c::Int32,
) where {R, Rx}
    lx, ly = local_coords(grid, c)
    ax = clamp(lx - Int32(Rx), Int32(0), max(Int32(0), grid.dims[1] - Int32(2 * Rx + 1)))
    ay = clamp(ly - Int32(R),  Int32(0), max(Int32(0), grid.dims[2] - Int32(2 * R  + 1)))
    cx = min(_coarse_div(ax, meta.step[1], meta.step_shift[1]), meta.dims[1] - Int32(1))
    cy = min(_coarse_div(ay, meta.step[2], meta.step_shift[2]), meta.dims[2] - Int32(1))
    cid = Int32(1) + cx + meta.dims[1] * cy
    return (cx, cy), cid
end

@inline function _coarse_coords_and_id(
    grid::CellGrid{3, R, Rx}, meta::CoarseGridMeta{3}, c::Int32,
) where {R, Rx}
    lx, ly, lz = local_coords(grid, c)
    ax = clamp(lx - Int32(Rx), Int32(0), max(Int32(0), grid.dims[1] - Int32(2 * Rx + 1)))
    ay = clamp(ly - Int32(R),  Int32(0), max(Int32(0), grid.dims[2] - Int32(2 * R  + 1)))
    az = clamp(lz - Int32(R),  Int32(0), max(Int32(0), grid.dims[3] - Int32(2 * R  + 1)))
    cx = min(_coarse_div(ax, meta.step[1], meta.step_shift[1]), meta.dims[1] - Int32(1))
    cy = min(_coarse_div(ay, meta.step[2], meta.step_shift[2]), meta.dims[2] - Int32(1))
    cz = min(_coarse_div(az, meta.step[3], meta.step_shift[3]), meta.dims[3] - Int32(1))
    cid = Int32(1) + cx + meta.dims[1] * (cy + meta.dims[2] * cz)
    return (cx, cy, cz), cid
end

@inline function _coarse_slot(dx::Int32, dy::Int32)
    idx = (dx + Int32(1)) + Int32(3) * (dy + Int32(1))
    return idx < Int32(4) ? (idx + Int32(1)) : idx
end

@inline function _coarse_slot(dx::Int32, dy::Int32, dz::Int32)
    idx = (dx + Int32(1)) + Int32(3) * ((dy + Int32(1)) + Int32(3) * (dz + Int32(1)))
    return idx < Int32(13) ? (idx + Int32(1)) : idx
end

# Bitwise finiteness check immune to fastmath nnan/ninf folding.
@inline _f64_finite(x::Float64) = (reinterpret(UInt64, x) & UInt64(0x7ff0000000000000)) != UInt64(0x7ff0000000000000)
@inline _f32_finite(x::Float32) = (reinterpret(UInt32, x) & UInt32(0x7f800000)) != UInt32(0x7f800000)
@inline _pcg_finite(x::Float32) = _f32_finite(x)
@inline _pcg_finite(x::Float64) = _f64_finite(x)

@inline _warp_threads(threads::Int) = max(32, (threads ÷ 32) * 32)
@inline _use_fastmath(fastmath::Bool, ::Type{T}) where {T} = fastmath && (T === Float32)

@inline function _gravity_vec(::Val{2}, ::Type{T}, g::T) where {T}
    return SVector{2, T}(zero(T), -g)
end
@inline function _gravity_vec(::Val{3}, ::Type{T}, g::T) where {T}
    return SVector{3, T}(zero(T), zero(T), -g)
end

# Number of periodic image shifts to test for a particle at `xi`.
@inline _periodic_shift_count(::Nothing) = Int32(1)
@inline _periodic_shift_count(::PeriodicBoundary) = Int32(3)
@inline _periodic_shift_count(::PeriodicBox{2}) = Int32(9)
@inline _periodic_shift_count(::PeriodicBox{3}) = Int32(27)

# Return `(active, shift_vec)` for periodic image index `img` (1-based).
@inline function _periodic_shift(xi::SVector{D, T}, H::T, ::Nothing, img::Int32) where {D, T}
    return (img == Int32(1), zero(SVector{D, T}))
end

@inline function _periodic_shift(xi::SVector{D, T}, H::T, per::PeriodicBoundary{D}, img::Int32) where {D, T}
    img == Int32(1) && return (true, zero(SVector{D, T}))
    ax = per.axis
    lo = T(per.lower)
    hi = T(per.upper)
    tr = SVector{D, T}(per.translation)
    if img == Int32(2)
        if xi[ax] - lo <= H
            return (true, -tr)
        end
        return (false, zero(SVector{D, T}))
    else
        if hi - xi[ax] <= H
            return (true, tr)
        end
        return (false, zero(SVector{D, T}))
    end
end

@inline function _periodic_shift(xi::SVector{2, T}, H::T, per::PeriodicBox{2}, img::Int32) where {T}
    img == Int32(1) && return (true, zero(SVector{2, T}))
    k = img - Int32(1)
    # Map k in 1..8 to (ox, oy) in {-1, 0, 1}^2 \ {(0,0)}
    idx = k >= Int32(5) ? k : k - Int32(1)
    ox = (idx % Int32(3)) - Int32(1)
    oy = (idx ÷ Int32(3)) - Int32(1)
    ok_x = ox == Int32(0) || (ox == Int32(1) && xi[1] - T(per.lower[1]) <= H) || (ox == Int32(-1) && T(per.upper[1]) - xi[1] <= H)
    ok_y = oy == Int32(0) || (oy == Int32(1) && xi[2] - T(per.lower[2]) <= H) || (oy == Int32(-1) && T(per.upper[2]) - xi[2] <= H)
    (ok_x && ok_y) || return (false, zero(SVector{2, T}))
    return (true, SVector{2, T}(T(ox) * T(per.lengths[1]), T(oy) * T(per.lengths[2])))
end

@inline function _periodic_shift(xi::SVector{3, T}, H::T, per::PeriodicBox{3}, img::Int32) where {T}
    img == Int32(1) && return (true, zero(SVector{3, T}))
    k = img - Int32(1)
    idx = k >= Int32(14) ? k : k - Int32(1)
    ox = (idx % Int32(3)) - Int32(1)
    rem1 = idx ÷ Int32(3)
    oy = (rem1 % Int32(3)) - Int32(1)
    oz = (rem1 ÷ Int32(3)) - Int32(1)
    ok_x = ox == Int32(0) || (ox == Int32(1) && xi[1] - T(per.lower[1]) <= H) || (ox == Int32(-1) && T(per.upper[1]) - xi[1] <= H)
    ok_y = oy == Int32(0) || (oy == Int32(1) && xi[2] - T(per.lower[2]) <= H) || (oy == Int32(-1) && T(per.upper[2]) - xi[2] <= H)
    ok_z = oz == Int32(0) || (oz == Int32(1) && xi[3] - T(per.lower[3]) <= H) || (oz == Int32(-1) && T(per.upper[3]) - xi[3] <= H)
    (ok_x && ok_y && ok_z) || return (false, zero(SVector{3, T}))
    return (true, SVector{3, T}(T(ox) * T(per.lengths[1]), T(oy) * T(per.lengths[2]), T(oz) * T(per.lengths[3])))
end

@inline function _cell_index_for(xq::SVector{D, T}, grid::CellGrid{D, R, Rx}, Hinv::T) where {D, T, R, Rx}
    inv_s = D == 2 ? (Hinv * T(Rx), Hinv * T(R)) :
                     (Hinv * T(Rx), Hinv * T(R), Hinv * T(R))
    return linear_cell(grid, cell_coords(xq, inv_s))
end

# Zero-overhead open-boundary role helpers (compile away when `open_cfg === nothing`)
@inline _group_at(::Nothing, i) = Int32(0)
@inline _group_at(groups, i) = @inbounds Int32(groups[i])

@inline _is_inlet_buffer(::Nothing, grp::Int32) = false
@inline _is_inlet_buffer(flow::OpenChannel, grp::Int32) = grp == flow.inlet_marker
@inline _is_inlet_buffer(::ImpingingJet, grp::Int32) = grp == Int32(2)

@inline _is_outlet_buffer(::Nothing, grp::Int32) = false
@inline _is_outlet_buffer(flow::OpenChannel, grp::Int32) = grp == flow.outlet_marker
@inline _is_outlet_buffer(::ImpingingJet, grp::Int32) = (grp == Int32(3)) | (grp == Int32(4))

@inline _is_interior_fluid(::Nothing, pti::Int32, grp::Int32) = pti == Int32(Fluid)
@inline _is_interior_fluid(flow::OpenChannel, pti::Int32, grp::Int32) = (pti == Int32(Fluid)) & (grp == flow.fluid_marker)
@inline _is_interior_fluid(::ImpingingJet, pti::Int32, grp::Int32) = (pti == Int32(Fluid)) & (grp == Int32(1))

@inline _inlet_velocity(::Nothing, ::Val{D}, ::Type{T}) where {D, T} = zero(SVector{D, T})
@inline _inlet_velocity(flow::OpenChannel, dim::Val{D}, ::Type{T}) where {D,T} = SVector{D,T}(channel_velocity(flow,dim,true))
@inline _inlet_velocity(flow::ImpingingJet, ::Val{2}, ::Type{T}) where {T} = SVector{2, T}(zero(T), -T(flow.velocity))

@inline _outlet_pressure(::Nothing, x::SVector{D, TP}, rho0::T, g::T) where {D, T, TP} = zero(T)
@inline _outlet_pressure(flow::OpenChannel, x::SVector{D, TP}, rho0::T, g::T) where {D, T, TP} =
    T(flow.outlet_pressure) + rho0 * g * max(zero(T), T(TP(flow.water_level) - x[D]))
@inline _outlet_pressure(flow::ImpingingJet, x::SVector{2, TP}, rho0::T, g::T) where {T, TP} = T(flow.outlet_pressure)

@inline _inlet_tangential_grav(::Nothing, grav::SVector{D, T}) where {D, T} = zero(SVector{D, T})
@inline _inlet_tangential_grav(::OpenChannel, grav::SVector{D, T}) where {D, T} = grav
@inline _inlet_tangential_grav(::ImpingingJet, grav::SVector{2, T}) where {T} = zero(SVector{2, T})

@inline _outlet_tangential_grav(::Nothing, grav::SVector{D, T}) where {D, T} = zero(SVector{D, T})
@inline _outlet_tangential_grav(::OpenChannel, grav::SVector{D, T}) where {D, T} = grav
@inline _outlet_tangential_grav(::ImpingingJet, grav::SVector{2, T}) where {T} = grav

# -----------------------------------------------------------------------------
# 1. Viscous + Gravity Predictor Kernel (all viscosity models + boundary forces)
# -----------------------------------------------------------------------------

@inline function _visc_pair_accel(
    ::ZeroViscosity, xij::SVector{D, T}, vij::SVector{D, T}, d2::T, gW::SVector{D, T},
    vol0::T, eta2::T, h::T, c0::T, nu_sps_i::T, nu_sps_j::T, is_wall_pair::Bool,
) where {D, T}
    return zero(SVector{D, T})
end

@inline function _visc_pair_accel(
    visc::Laminar, xij::SVector{D, T}, vij::SVector{D, T}, d2::T, gW::SVector{D, T},
    vol0::T, eta2::T, h::T, c0::T, nu_sps_i::T, nu_sps_j::T, is_wall_pair::Bool,
) where {D, T}
    # Morris (1997): 2 ν₀ Vⱼ (xᵢⱼ ⋅ ∇ᵢWᵢⱼ) / (d² + η²) vᵢⱼ
    w = T(2) * T(visc.ν₀) * vol0 * dot(xij, gW) / (d2 + eta2)
    return w * vij
end

@inline function _visc_pair_accel(
    visc::MonaghanGingold, xij::SVector{D, T}, vij::SVector{D, T}, d2::T, gW::SVector{D, T},
    vol0::T, eta2::T, h::T, c0::T, nu_sps_i::T, nu_sps_j::T, is_wall_pair::Bool,
) where {D, T}
    # Monaghan & Gingold (1983): 2(D+2) ν₀ Vⱼ (vᵢⱼ ⋅ xᵢⱼ) / (d² + η²) ∇ᵢWᵢⱼ
    K = T(2 * (D + 2))
    return (K * T(visc.ν₀) * vol0 * dot(vij, xij) / (d2 + eta2)) * gW
end

@inline function _visc_pair_accel(
    visc::ArtificialViscosity, xij::SVector{D, T}, vij::SVector{D, T}, d2::T, gW::SVector{D, T},
    vol0::T, eta2::T, h::T, c0::T, nu_sps_i::T, nu_sps_j::T, is_wall_pair::Bool,
) where {D, T}
    vx = dot(vij, xij)
    vx < zero(T) || return zero(SVector{D, T})
    factor = is_wall_pair ? T(visc.boundary_factor) : one(T)
    mu = h * vx / (d2 + eta2)
    pi_ij = (-T(visc.α) * c0 * mu) * factor
    return (-vol0 * pi_ij) * gW
end

@inline function _visc_pair_accel(
    visc::LaminarSPS, xij::SVector{D, T}, vij::SVector{D, T}, d2::T, gW::SVector{D, T},
    vol0::T, eta2::T, h::T, c0::T, nu_sps_i::T, nu_sps_j::T, is_wall_pair::Bool,
) where {D, T}
    nu_eff = T(visc.ν₀) + T(0.5) * (nu_sps_i + nu_sps_j)
    w = T(2) * nu_eff * vol0 * dot(xij, gW) / (d2 + eta2)
    return w * vij
end

@inline _is_wall_boundary(pt::Int32) = (pt == Int32(Fixed)) | (pt == Int32(Moving)) | (pt == Int32(Floating))

@inline _viscous_velocity(::Nothing, Velocity, pt::Int32, k::Int32) = @inbounds Velocity[k]
@inline function _viscous_velocity(data, Velocity, pt::Int32, k::Int32)
    @inbounds begin
        if _is_wall_boundary(pt)
            slot = data.slots === nothing ? k : data.slots[k]
            return slot == Int32(0) ? Velocity[k] : data.tangent_velocity[slot]
        end
        return Velocity[k]
    end
end

@inline _zero_mls_matrix(::Val{2}, ::Type{T}) where {T} = zero(SMatrix{3, 3, T})
@inline _zero_mls_matrix(::Val{3}, ::Type{T}) where {T} = zero(SMatrix{4, 4, T})

@inline _zero_b_vel(::Val{2}, ::Type{T}) where {T} =
    SVector{2, SVector{3, T}}(zero(SVector{3, T}), zero(SVector{3, T}))
@inline _zero_b_vel(::Val{3}, ::Type{T}) where {T} =
    SVector{3, SVector{4, T}}(zero(SVector{4, T}), zero(SVector{4, T}), zero(SVector{4, T}))

@inline _mls_col(vw::T, vgW::SVector{2, T}) where {T} = @inbounds SVector{3, T}(vw, vgW[1], vgW[2])
@inline _mls_col(vw::T, vgW::SVector{3, T}) where {T} = @inbounds SVector{4, T}(vw, vgW[1], vgW[2], vgW[3])

@inline _mls_row(xij::SVector{2, T}) where {T} = @inbounds SVector{3, T}(one(T), -xij[1], -xij[2])
@inline _mls_row(xij::SVector{3, T}) where {T} = @inbounds SVector{4, T}(one(T), -xij[1], -xij[2], -xij[3])

@inline function _accum_b_vel(b_vel::SVector{2, SVector{3, T}}, first_col::SVector{3, T}, vj::SVector{2, T}) where {T}
    @inbounds return SVector{2, SVector{3, T}}(b_vel[1] + first_col * vj[1], b_vel[2] + first_col * vj[2])
end
@inline function _accum_b_vel(b_vel::SVector{3, SVector{4, T}}, first_col::SVector{4, T}, vj::SVector{3, T}) where {T}
    @inbounds return SVector{3, SVector{4, T}}(b_vel[1] + first_col * vj[1], b_vel[2] + first_col * vj[2], b_vel[3] + first_col * vj[3])
end

@inline _mls_divergence(A::SMatrix{3, 3, T}) where {T} = @inbounds A[2, 2] + A[3, 3]
@inline _mls_divergence(A::SMatrix{4, 4, T}) where {T} = @inbounds A[2, 2] + A[3, 3] + A[4, 4]

# 1st-order MLS ghost-point velocity interpolation for ISPH UpdatedMDBC (mirrored
# no-slip) and FreeSlipMDBC (zero tangential shear) viscous wall conditions,
# matching UpdatedMDBC.jl without touching WCSPH Density/Pressure buffers.
function isph_mdbc_wall_velocity_kernel!(
    data,
    Position::CuDeviceVector{SVector{D, TP}},
    Velocity::AbstractVector{SVector{D, T}},
    GhostPoints::CuDeviceVector,
    GhostNormals::CuDeviceVector,
    GhostIndex::CuDeviceVector{Int32},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    m0::T,
    rho0::T,
    dx::T,
    prescribed_motion,
    coefficient_slot::Int32,
    floating_state,
    ::Val{Compact},
    ::Val{MirrorViscosity},
    ::Val{FreeSlip},
    ::Val{Partitioned},
    per,
    active_owners = nothing,
) where {D, T, TP, Compact, MirrorViscosity, FreeSlip, Partitioned}
    tid = _thread_id()
    owner = if active_owners !== nothing
        tid <= active_wall_count(active_owners) || return nothing
        active_wall_index(active_owners, tid)
    else
        tid <= length(GhostIndex) || return nothing
        tid
    end
    @inbounds begin
        i = GhostIndex[owner]
        pti = Int32(ParticleType[i])
        pti == Int32(Frozen) && return nothing
        slot = Compact ? owner : i
        state_slot = data.slots === nothing ? i : owner
        xi = Position[i]
        wall_velocity = Velocity[i]
        n0 = SVector{D, T}(GhostNormals[slot])
        gp = SVector{D, TP}(GhostPoints[slot])
        if pti == Int32(Moving)
            group_i = _group_at(GroupMarker, i)
            gp = xi + SVector{D, TP}(prescribed_ghost_offset(prescribed_motion, group_i, coefficient_slot, n0))
        elseif pti == Int32(Floating)
            pose = floating_state === nothing ? nothing : floating_state.pose
            gp = xi + SVector{D, TP}(floating_ghost_offset(pose, n0, i))
        end
        fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
    end
    gp_q = wrap_periodic_position(gp, per)
    grid = load_grid(gridarg)
    R = reach(grid)
    Rx = x_reach(grid)
    H_p = TP(SimKernel.H)
    inv_s = bin_scale(grid, TP(SimKernel.H⁻¹))
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    vol0 = m0 / rho0
    A = _zero_mls_matrix(Val(D), T)
    b_vel = _zero_b_vel(Val(D), T)
    nimg = _periodic_shift_count(per)
    @inbounds for img in Int32(1):nimg
        ok, sh = _periodic_shift(gp_q, H_p, per, img)
        ok || continue
        xq = gp_q + sh
        cg = cell_coords(xq, inv_s)
        lx = cg[1] - grid.origin[1]
        ly = cg[2] - grid.origin[2]
        lz = D == 3 ? cg[3] - grid.origin[3] : Int32(0)
        xlo = max(Int32(0), lx - Rx)
        xhi = min(grid.dims[1] - Int32(1), lx + Rx)
        xlo <= xhi || continue
        for dz in dz_lo:dz_hi
            z = lz + dz
            (D == 2 || (Int32(0) <= z < grid.dims[3])) || continue
            zbase = D == 3 ? grid.dims[1] * grid.dims[2] * z : Int32(0)
            for dy in -R:R
                y = ly + dy
                (Int32(0) <= y < grid.dims[2]) || continue
                first_cell = Int32(1) + xlo + grid.dims[1] * y + zbase
                jlo = max(CellStart[first_cell] + Int32(1), fz_start)
                jhi = CellStart[first_cell + (xhi - xlo) + Int32(1)]
                for j in jlo:jhi
                    if !Partitioned
                        Int32(ParticleType[j]) == Int32(Fluid) || continue
                    end
                    xij = SVector{D, T}(xq - Position[j])
                    d2 = sum(abs2, xij)
                    d2 <= SimKernel.H² || continue
                    dij = CUDA.sqrt(d2)
                    q = dij * SimKernel.h⁻¹
                    w, gW = kernel_value_and_gradient(SimKernel, q, xij, dij)
                    first_col = _mls_col(vol0 * w, vol0 * gW)
                    A += first_col * _mls_row(xij)'
                    b_vel = _accum_b_vel(b_vel, first_col, Velocity[j])
                end
            end
        end
    end
    @inbounds begin
        divergence = _mls_divergence(A)
        active = isfinite(divergence) && divergence > zero(T) && A[1, 1] > zero(T)
        data.active[state_slot] = active
        raw_normal = (pti == Int32(Floating) || pti == Int32(Moving)) ? SVector{D, T}(gp - xi) : n0
        offsets = contact_offsets(data)
        offsets === nothing || (offsets[state_slot] = raw_normal)
        nlen = CUDA.sqrt(sum(abs2, raw_normal))
        normal = nlen > zero(T) ? (raw_normal / nlen) : zero(raw_normal)
        ghost_vel = active ? updated_ghost_velocity(A, b_vel, dx) : zero(normal)
        surface_vel = if pti == Int32(Floating)
            floating_surface_velocity(floating_state, SVector{D, T}(gp - xi), wall_velocity, i)
        elseif pti == Int32(Moving)
            prescribed_surface_velocity(prescribed_motion, _group_at(GroupMarker, i), coefficient_slot, n0, wall_velocity)
        else
            wall_velocity
        end
        mirrored = active ? (T(2) * surface_vel - ghost_vel) : wall_velocity
        data.velocity[state_slot] = wall_velocity
        data.tangent_velocity[state_slot] = if active && MirrorViscosity
            mirrored - dot(mirrored - wall_velocity, normal) * normal
        elseif active && FreeSlip
            dv_g = ghost_vel - wall_velocity
            wall_velocity + (dv_g - dot(dv_g, normal) * normal)
        else
            wall_velocity
        end
        if pti == Int32(Moving) || pti == Int32(Floating)
            GhostPoints[slot] = eltype(GhostPoints)(gp)
        end
    end
    return nothing
end

function isph_refresh_moving_ghosts_kernel!(
    GhostPoints::CuDeviceVector,
    GhostNormals::CuDeviceVector,
    GhostIndex::CuDeviceVector{Int32},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    prescribed_motion,
    coefficient_slot::Int32,
    ::Val{Compact},
) where {D, TP, Compact}
    owner = _thread_id()
    owner <= length(GhostIndex) || return nothing
    @inbounds begin
        i = GhostIndex[owner]
        if Int32(ParticleType[i]) == Int32(Moving)
            slot = Compact ? owner : i
            off = prescribed_ghost_offset(prescribed_motion, _group_at(GroupMarker, i), coefficient_slot, GhostNormals[slot])
            GhostPoints[slot] = eltype(GhostPoints)(Position[i] + SVector{D, TP}(off))
        end
    end
    return nothing
end

# Compute Smagorinsky eddy viscosity ν_t = (C_s Δ)² |S| for LaminarSPS
function isph_sps_strain_kernel!(
    nu_t::CuDeviceVector{T},
    Position::CuDeviceVector{SVector{D, TP}},
    Velocity::AbstractVector{SVector{D, T}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    WallCellStart,
    WallRowMask,
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    m0::T,
    rho0::T,
    cs_dx2::T,
    boundary_data,
    open_cfg,
    per,
) where {D, T, TP}
    i = _thread_id()
    Partitioned = WallCellStart !== nothing
    n_lim = _target_fluid_count(n_fluid_dev, (length(Position) % Int32))
    i <= n_lim || return nothing
    @inbounds begin
        pti = (Partitioned && open_cfg === nothing) ? Int32(Fluid) : Int32(ParticleType[i])
        grpi = _group_at(GroupMarker, i)
        if !_is_interior_fluid(open_cfg, pti, grpi)
            nu_t[i] = zero(T)
            return nothing
        end
    end
    grid = load_grid(gridarg)
    R = typeof(grid).parameters[2]
    @inbounds begin
        xi = Position[i]
        vi = Velocity[i]
        fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
    end
    H_p = TP(SimKernel.H)
    Hinv_p = TP(SimKernel.H⁻¹)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? Int32(-R) : Int32(0)
    dz_hi = D == 3 ? Int32(R) : Int32(0)
    vol0 = m0 / rho0
    g = zero(SMatrix{D, D, T})
    nimg = _periodic_shift_count(per)
    @inbounds for img in Int32(1):nimg
        ok, sh = _periodic_shift(xi, H_p, per, img)
        ok || continue
        xq = xi + sh
        c = _cell_index_for(xq, grid, Hinv_p)
        for dz in dz_lo:dz_hi
            zoff = dz * ny
            for dy in Int32(-R):Int32(R)
                jlo, jhi = row_range(grid, CellStart, c, (dy + zoff) * nx)
                Partitioned || (jlo = max(jlo, fz_start))
                for j in jlo:jhi
                    (img == Int32(1) && j == i) && continue
                    ptj = (Partitioned && open_cfg === nothing) ? Int32(Fluid) : Int32(ParticleType[j])
                    ((!Partitioned || open_cfg !== nothing) && ptj == Int32(Frozen)) && continue
                    xij = SVector{D, T}(xq - Position[j])
                    d2 = sum(abs2, xij)
                    (zero(T) < d2 < SimKernel.H²) || continue
                    dij = CUDA.sqrt(d2)
                    q = dij * SimKernel.h⁻¹
                    gW = ∇Wᵢⱼ(SimKernel, q, xij)
                    dv = (Partitioned ? Velocity[j] : _viscous_velocity(boundary_data, Velocity, ptj, j)) - vi
                    g += vol0 * (dv * gW')
                end
            end
        end
        if Partitioned
            WallStart = resolve_wall_cell_start(WallCellStart, grid)
            wfz = WallStart[Int32(2)] + Int32(1)
            if WallRowMask !== nothing && per === nothing
                wmask = WallRowMask[c]
                while wmask != zero(wmask)
                    bit = Int32(trailing_zeros(wmask))
                    wmask &= wmask - one(wmask)
                    row = wall_mask_row(grid, bit)
                    wlo, whi = row_range(grid, WallStart, c, row)
                    wlo = max(wlo, wfz)
                    for j in wlo:whi
                        ptj = Int32(ParticleType[j])
                        ptj == Int32(Frozen) && continue
                        xij = SVector{D, T}(xq - Position[j])
                        d2 = sum(abs2, xij)
                        (zero(T) < d2 < SimKernel.H²) || continue
                        q = CUDA.sqrt(d2) * SimKernel.h⁻¹
                        gW = ∇Wᵢⱼ(SimKernel, q, xij)
                        dv = _viscous_velocity(boundary_data, Velocity, ptj, j) - vi
                        g += vol0 * (dv * gW')
                    end
                end
            else
                for dz in dz_lo:dz_hi
                    zoff = dz * ny
                    for dy in Int32(-R):Int32(R)
                        wlo, whi = row_range(grid, WallStart, c, (dy + zoff) * nx)
                        wlo = max(wlo, wfz)
                        for j in wlo:whi
                            ptj = Int32(ParticleType[j])
                            ptj == Int32(Frozen) && continue
                            xij = SVector{D, T}(xq - Position[j])
                            d2 = sum(abs2, xij)
                            (zero(T) < d2 < SimKernel.H²) || continue
                            q = CUDA.sqrt(d2) * SimKernel.h⁻¹
                            gW = ∇Wᵢⱼ(SimKernel, q, xij)
                            dv = _viscous_velocity(boundary_data, Velocity, ptj, j) - vi
                            g += vol0 * (dv * gW')
                        end
                    end
                end
            end
        end
    end
    sym = T(0.5) * (g + g')
    s2 = T(2) * sum(abs2, sym)
    @inbounds nu_t[i] = cs_dx2 * CUDA.sqrt(s2)
    return nothing
end

function isph_viscous_kernel!(
    Acc::AbstractVector{SVector{D, T}},
    Position::CuDeviceVector{SVector{D, TP}},
    Velocity::AbstractVector{SVector{D, T}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    WallCellStart,
    WallRowMask,
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    visc::SPHViscosity,
    nu_sps::CuDeviceVector{T},
    m0::T,
    rho0::T,
    c0::T,
    dx::T,
    grav::SVector{D, T},
    boundary_forces::Bool,
    boundary_data,
    open_cfg,
    per,
    viscous_scale::T = one(T),
    ::Val{TargetMode} = Val(0), # 0=all (unpartitioned), 1=fluid-only (partitioned), 2=wall-only (partitioned)
    ::Val{SphClip} = Val(false),
) where {D, T, TP, TargetMode, SphClip}
    tid = _thread_id()
    Partitioned = WallCellStart !== nothing
    n_tot = (length(Position) % Int32)
    i = if TargetMode == 1
        nf = _target_fluid_count(n_fluid_dev, n_tot)
        tid <= nf || return nothing
        tid
    elseif TargetMode == 2
        nf = _target_fluid_count(n_fluid_dev, n_tot)
        idx = nf + tid
        idx <= n_tot || return nothing
        idx
    else
        tid <= n_tot || return nothing
        tid
    end
    @inbounds begin
        pti = (TargetMode == 1 && open_cfg === nothing) ? Int32(Fluid) : Int32(ParticleType[i])
        grpi = _group_at(GroupMarker, i)
    end
    is_fluid = TargetMode == 2 ? false : _is_interior_fluid(open_cfg, pti, grpi)
    is_active_body = TargetMode == 1 ? false : ((pti == Int32(Moving) || pti == Int32(Floating)) || (boundary_forces && pti == Int32(Fixed)))
    if !is_fluid && !is_active_body
        @inbounds Acc[i] = zero(SVector{D, T})
        return nothing
    end
    grid = load_grid(gridarg)
    R = typeof(grid).parameters[2]
    @inbounds begin
        xi = Position[i]
        vi = is_fluid ? Velocity[i] : _viscous_velocity(boundary_data, Velocity, pti, i)
        fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
    end
    H_p = TP(SimKernel.H)
    Hinv_p = TP(SimKernel.H⁻¹)
    inv_s = bin_scale(grid, Hinv_p)
    use_clip = SphClip && (D == 3) && (per === nothing)
    clip_δ = use_clip ? clip_overflow(gridarg, T) : zero(T)
    s = use_clip ? cell_size(grid, SimKernel.H) : zero(T)
    use_sps = visc isa LaminarSPS && length(nu_sps) == length(Position)
    nu_i = (use_sps && is_fluid) ? (@inbounds nu_sps[i]) : zero(T)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? Int32(-R) : Int32(0)
    dz_hi = D == 3 ? Int32(R) : Int32(0)
    vol0 = m0 / rho0
    c_contact = free_slip_contact_enabled(boundary_data) ? c0 : T(0.15) * c0
    offsets = contact_offsets(boundary_data)
    bslots = (offsets !== nothing && hasproperty(boundary_data, :slots)) ? boundary_data.slots : nothing
    vscale = is_fluid ? viscous_scale : one(T)
    if is_fluid && vscale == zero(T) && offsets === nothing
        @inbounds Acc[i] = grav
        return nothing
    end
    av_other = is_fluid ? grav : zero(SVector{D, T})
    av_visc = zero(SVector{D, T})
    nimg = _periodic_shift_count(per)
    @inbounds for img in Int32(1):nimg
        ok, sh = _periodic_shift(xi, H_p, per, img)
        ok || continue
        xq = xi + sh
        cg = cell_coords(xq, inv_s)
        c = linear_cell(grid, cg)
        rel = use_clip ? SVector{D, T}(xq - cell_anchor(cg, s, TP)) : zero(SVector{D, T})
        rel_ok = use_clip ? _rel_finite(rel) : false
        # Pass 1: Fluid neighbors (or all neighbors if unpartitioned)
        for dz in dz_lo:dz_hi
            r_z², ok_dz = use_clip ? _ppe_sph_clip_dz_r2(rel, rel_ok, s, SimKernel, dz, clip_δ) : (zero(T), false)
            zoff = dz * ny
            for dy in Int32(-R):Int32(R)
                rowoff = (dy + zoff) * nx
                if use_clip
                    dx_lo, dx_hi = _ppe_sph_clip_row_xbounds(grid, rel, rel_ok, s, SimKernel, dy, r_z², ok_dz, clip_δ)
                    dx_lo > dx_hi && continue
                    jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                else
                    jlo, jhi = row_range(grid, CellStart, c, rowoff)
                end
                Partitioned || (jlo = max(jlo, fz_start))
                for j in jlo:jhi
                    (img == Int32(1) && j == i) && continue
                    ptj = (Partitioned && open_cfg === nothing) ? Int32(Fluid) : Int32(ParticleType[j])
                    if !Partitioned || open_cfg !== nothing
                        ptj == Int32(Frozen) && continue
                        (!is_fluid && ptj != Int32(Fluid)) && continue
                    end
                    xij = SVector{D, T}(xq - Position[j])
                    d2 = sum(abs2, xij)
                    (zero(T) < d2 < SimKernel.H²) || continue
                    if vscale != zero(T)
                        q = CUDA.sqrt(d2) * SimKernel.h⁻¹
                        gW = ∇Wᵢⱼ(SimKernel, q, xij)
                        vij = vi - (Partitioned ? Velocity[j] : _viscous_velocity(boundary_data, Velocity, ptj, j))
                        nu_j = use_sps ? nu_sps[j] : zero(T)
                        av_visc += _visc_pair_accel(visc, xij, vij, d2, gW, vol0, SimKernel.η²,
                            SimKernel.h, c0, nu_i, nu_j, !is_fluid || (!Partitioned && ptj != Int32(Fluid)))
                    end
                    if offsets !== nothing
                        if is_fluid && !Partitioned && ptj != Int32(Fluid)
                            slot_j = bslots === nothing ? j : bslots[j]
                            av_other += normal_contact_rate(boundary_data, offsets[slot_j], xij, Velocity[i] - Velocity[j], dx, c_contact)
                        elseif !is_fluid && ptj == Int32(Fluid)
                            slot_i = bslots === nothing ? i : bslots[i]
                            av_other -= normal_contact_rate(boundary_data, offsets[slot_i], -xij, Velocity[j] - Velocity[i], dx, c_contact)
                        end
                    end
                end
            end
        end
        # Pass 2: Fluid-Wall neighbors when partitioned (walls never need wall-wall viscous pairs)
        if Partitioned && is_fluid
            WallStart = resolve_wall_cell_start(WallCellStart, grid)
            wfz = WallStart[Int32(2)] + Int32(1)
            if WallRowMask !== nothing && per === nothing
                wmask = WallRowMask[c]
                while wmask != zero(wmask)
                    bit = Int32(trailing_zeros(wmask))
                    wmask &= wmask - one(wmask)
                    row = wall_mask_row(grid, bit)
                    if use_clip
                        r_z², ok_dz = _ppe_sph_clip_dz_r2(rel, rel_ok, s, SimKernel, row.dz, clip_δ)
                        dx_lo, dx_hi = _ppe_sph_clip_row_xbounds(grid, rel, rel_ok, s, SimKernel, row.dy, r_z², ok_dz, clip_δ)
                        dx_lo > dx_hi && continue
                        wlo, whi = clipped_row_range(WallStart, c + row.off, dx_lo, dx_hi)
                    else
                        wlo, whi = row_range(grid, WallStart, c, row)
                    end
                    wlo = max(wlo, wfz)
                    for j in wlo:whi
                        ptj = Int32(ParticleType[j])
                        ptj == Int32(Frozen) && continue
                        xij = SVector{D, T}(xq - Position[j])
                        d2 = sum(abs2, xij)
                        (zero(T) < d2 < SimKernel.H²) || continue
                        if vscale != zero(T)
                            q = CUDA.sqrt(d2) * SimKernel.h⁻¹
                            gW = ∇Wᵢⱼ(SimKernel, q, xij)
                            vij = vi - _viscous_velocity(boundary_data, Velocity, ptj, j)
                            if boundary_data !== nothing && hasproperty(boundary_data, :fluid_wall_normals) && visc isa Union{Laminar, LaminarSPS}
                                n̂ = @inbounds boundary_data.fluid_wall_normals[i]
                                vij = vij - dot(vij, n̂) * n̂
                            end
                            av_visc += _visc_pair_accel(visc, xij, vij, d2, gW, vol0, SimKernel.η²,
                                SimKernel.h, c0, nu_i, zero(T), true)
                        end
                        if offsets !== nothing
                            slot_j = bslots === nothing ? j : bslots[j]
                            av_other += normal_contact_rate(boundary_data, offsets[slot_j], xij, Velocity[i] - Velocity[j], dx, c_contact)
                        end
                    end
                end
            else
                for dz in dz_lo:dz_hi
                    r_z², ok_dz = use_clip ? _ppe_sph_clip_dz_r2(rel, rel_ok, s, SimKernel, dz, clip_δ) : (zero(T), false)
                    zoff = dz * ny
                    for dy in Int32(-R):Int32(R)
                        rowoff = (dy + zoff) * nx
                        if use_clip
                            dx_lo, dx_hi = _ppe_sph_clip_row_xbounds(grid, rel, rel_ok, s, SimKernel, dy, r_z², ok_dz, clip_δ)
                            dx_lo > dx_hi && continue
                            wlo, whi = clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi)
                        else
                            wlo, whi = row_range(grid, WallStart, c, rowoff)
                        end
                        wlo = max(wlo, wfz)
                        for j in wlo:whi
                            ptj = Int32(ParticleType[j])
                            ptj == Int32(Frozen) && continue
                            xij = SVector{D, T}(xq - Position[j])
                            d2 = sum(abs2, xij)
                            (zero(T) < d2 < SimKernel.H²) || continue
                            if vscale != zero(T)
                                q = CUDA.sqrt(d2) * SimKernel.h⁻¹
                                gW = ∇Wᵢⱼ(SimKernel, q, xij)
                                vij = vi - _viscous_velocity(boundary_data, Velocity, ptj, j)
                                if boundary_data !== nothing && hasproperty(boundary_data, :fluid_wall_normals) && visc isa Union{Laminar, LaminarSPS}
                                    n̂ = @inbounds boundary_data.fluid_wall_normals[i]
                                    vij = vij - dot(vij, n̂) * n̂
                                end
                                av_visc += _visc_pair_accel(visc, xij, vij, d2, gW, vol0, SimKernel.η²,
                                    SimKernel.h, c0, nu_i, zero(T), true)
                            end
                            if offsets !== nothing
                                slot_j = bslots === nothing ? j : bslots[j]
                                av_other += normal_contact_rate(boundary_data, offsets[slot_j], xij, Velocity[i] - Velocity[j], dx, c_contact)
                            end
                        end
                    end
                end
            end
        end
    end
    @inbounds Acc[i] = av_other + (vscale == one(T) ? av_visc : vscale * av_visc)
    return nothing
end

# -----------------------------------------------------------------------------
# 2. Predictor & Corrector Position / Velocity Update Kernels
# -----------------------------------------------------------------------------

function isph_predictor_update_kernel!(
    Position::CuDeviceVector{SVector{D, TP}},
    Velocity::AbstractVector{SVector{D, T}},
    Acc::AbstractVector{SVector{D, T}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    n_fluid_dev,
    dt::T,
    device_dt,
    open_cfg,
    per,
    trapezoidal::Bool,
) where {D, T, TP}
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, (length(Position) % Int32))
    i <= n_lim || return nothing
    dt_step = dt
    if device_dt !== nothing
        @inbounds dt_step = T(device_dt[1])
    end
    @inbounds begin
        if n_fluid_dev === nothing || open_cfg !== nothing
            Int32(ParticleType[i]) == Int32(Fluid) || return nothing
        end
        grpi = _group_at(GroupMarker, i)
        if _is_inlet_buffer(open_cfg, grpi)
            v_in = _inlet_velocity(open_cfg, Val(D), T)
            Velocity[i] = v_in
            Position[i] = wrap_periodic_position(Position[i] + SVector{D, TP}(dt_step * v_in), per)
        elseif _is_outlet_buffer(open_cfg, grpi)
            v_out = Velocity[i]
            Position[i] = wrap_periodic_position(Position[i] + SVector{D, TP}(dt_step * v_out), per)
        else
            v_old = Velocity[i]
            v_star = v_old + dt_step * Acc[i]
            Velocity[i] = v_star
            # Trapezoidal xⁿ + Δt (vⁿ + v*) / 2 keeps the predictor displacement second order.
            v_move = trapezoidal ? T(0.5) * (v_old + v_star) : v_star
            x_new = Position[i] + SVector{D, TP}(dt_step * v_move)
            Position[i] = wrap_periodic_position(x_new, per)
        end
    end
    return nothing
end

function isph_corrector_update_kernel!(
    Position::CuDeviceVector{SVector{D, TP}},
    Velocity::AbstractVector{SVector{D, T}},
    AccProj::CuDeviceVector{SVector{D, T}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    n_fluid_dev,
    dt::T,
    device_dt,
    open_cfg,
    per,
) where {D, T, TP}
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, (length(Position) % Int32))
    i <= n_lim || return nothing
    dt_step = dt
    if device_dt !== nothing
        @inbounds dt_step = T(device_dt[1])
    end
    @inbounds begin
        pti = n_fluid_dev === nothing ? Int32(ParticleType[i]) : Int32(Fluid)
        grpi = _group_at(GroupMarker, i)
        if _is_interior_fluid(open_cfg, pti, grpi)
            ap = AccProj[i]
            Velocity[i] = Velocity[i] + dt_step * ap
            x_new = Position[i] + SVector{D, TP}((T(0.5) * dt_step * dt_step) * ap)
            Position[i] = wrap_periodic_position(x_new, per)
        end
    end
    return nothing
end

# -----------------------------------------------------------------------------
# 2b. Two-Step Geometric Free-Surface Detection (Marrone et al. 2010 / Lind et al. 2012)
# -----------------------------------------------------------------------------

@inline function _ppe_sym_zero(::Val{2}, ::Type{T}) where {T}
    return SVector{3, T}(zero(T), zero(T), zero(T))
end

@inline function _ppe_sym_zero(::Val{3}, ::Type{T}) where {T}
    return SVector{6, T}(zero(T), zero(T), zero(T), zero(T), zero(T), zero(T))
end

@inline function _ppe_accum_renorm(B::SVector{3, T}, xij::SVector{2, T}, gW::SVector{2, T}, vol::T) where {T}
    # B_i = ∑ V_j (r_j - r_i) ⊗ ∇_i W_ij = ∑ V_j (-x_ij) ⊗ ∇_i W_ij
    return SVector{3, T}(
        B[1] - vol * xij[1] * gW[1],
        B[2] - vol * T(0.5) * (xij[1] * gW[2] + xij[2] * gW[1]),
        B[3] - vol * xij[2] * gW[2],
    )
end

@inline function _ppe_accum_renorm(B::SVector{6, T}, xij::SVector{3, T}, gW::SVector{3, T}, vol::T) where {T}
    return SVector{6, T}(
        B[1] - vol * xij[1] * gW[1],
        B[2] - vol * T(0.5) * (xij[1] * gW[2] + xij[2] * gW[1]),
        B[3] - vol * T(0.5) * (xij[1] * gW[3] + xij[3] * gW[1]),
        B[4] - vol * xij[2] * gW[2],
        B[5] - vol * T(0.5) * (xij[2] * gW[3] + xij[3] * gW[2]),
        B[6] - vol * xij[3] * gW[3],
    )
end

@inline function _ppe_sym_min_eigenvalue(B::SVector{3, T}) where {T}
    m = T(0.5) * (B[1] + B[3])
    d = T(0.5) * (B[1] - B[3])
    return m - CUDA.sqrt(d * d + B[2] * B[2])
end

@inline function _ppe_sym_min_eigenvalue(B::SVector{6, T}) where {T}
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

@inline function _ppe_sym_solve_normal(B::SVector{3, T}, rhs::SVector{2, T}) where {T}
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

@inline function _ppe_sym_solve_normal(B::SVector{6, T}, rhs::SVector{3, T}) where {T}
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

@inline function _ppe_store_normal!(fs_normal::CuDeviceVector{T}, i::Int32, n::SVector{2, T}) where {T}
    base = (i - Int32(1)) * Int32(2)
    @inbounds begin
        fs_normal[base + Int32(1)] = n[1]
        fs_normal[base + Int32(2)] = n[2]
    end
    return nothing
end

@inline function _ppe_store_normal!(fs_normal::CuDeviceVector{T}, i::Int32, n::SVector{3, T}) where {T}
    base = (i - Int32(1)) * Int32(3)
    @inbounds begin
        fs_normal[base + Int32(1)] = n[1]
        fs_normal[base + Int32(2)] = n[2]
        fs_normal[base + Int32(3)] = n[3]
    end
    return nothing
end

@inline function _ppe_load_normal(fs_normal::CuDeviceVector{T}, i::Int32, ::Val{2}) where {T}
    base = (i - Int32(1)) * Int32(2)
    @inbounds return SVector{2, T}(fs_normal[base + Int32(1)], fs_normal[base + Int32(2)])
end

@inline function _ppe_load_normal(fs_normal::CuDeviceVector{T}, i::Int32, ::Val{3}) where {T}
    base = (i - Int32(1)) * Int32(3)
    @inbounds return SVector{3, T}(
        fs_normal[base + Int32(1)],
        fs_normal[base + Int32(2)],
        fs_normal[base + Int32(3)],
    )
end

@inline function _ppe_in_cone_umbrella(dx::SVector{D, T}, n_hat::SVector{D, T}, d2::T, h::T, h2::T, two_h2::T) where {D, T}
    # Marrone et al. (2010) Fig. 3: 45-deg cone for |dx| < sqrt(2)*h, radius-h umbrella centered at r_i + h*n_hat for |dx| >= sqrt(2)*h
    if d2 < two_h2
        proj = dot(dx, n_hat)
        return (proj > zero(T)) && (proj * proj > T(0.5) * d2)
    else
        dt = dx - h * n_hat
        return sum(abs2, dt) < h2
    end
end

function ppe_geometric_fs_step1_kernel!(
    free_surface::CuDeviceVector{UInt8},
    lambda_min::CuDeviceVector{T},
    fs_normal::CuDeviceVector{T},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    WallCellStart,
    WallRowMask,
    CellID,
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    vol0::T,
    lambda_low::T,
    lambda_high::T,
    open_cfg,
    per,
    ::Val{SphClip} = Val(false),
) where {D, T, TP, SphClip}
    i = _thread_id()
    Partitioned = WallCellStart !== nothing
    n_lim = _target_fluid_count(n_fluid_dev, (length(Position) % Int32))
    i <= n_lim || return nothing

    @inbounds begin
        pti = Partitioned ? Int32(Fluid) : Int32(ParticleType[i])
        grpi = _group_at(GroupMarker, i)
        if !_is_interior_fluid(open_cfg, pti, grpi)
            is_out = (pti == Int32(Fluid)) && _is_outlet_buffer(open_cfg, grpi)
            free_surface[i] = is_out ? UInt8(2) : UInt8(0)
            lambda_min[i] = one(T)
            return nothing
        end

        grid = load_grid(gridarg)
        R = typeof(grid).parameters[2]
        xi = Position[i]
        fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
        H_p = TP(SimKernel.H)
        Hinv_p = TP(SimKernel.H⁻¹)
        inv_s = bin_scale(grid, Hinv_p)
        use_clip = SphClip && (D == 3) && (per === nothing)
        clip_δ = use_clip ? clip_overflow(gridarg, T) : zero(T)
        s = use_clip ? cell_size(grid, SimKernel.H) : zero(T)
        nx = grid.dims[1]
        ny = grid.dims[2]
        nimg = _periodic_shift_count(per)

        B = _ppe_sym_zero(Val(D), T)
        grad_w = zero(SVector{D, T})

        for img_k in Int32(1):nimg
            ok_sh, sh = _periodic_shift(xi, H_p, per, img_k)
            ok_sh || continue
            xq = xi + sh
            if CellID !== nothing && img_k == Int32(1)
                c = CellID[i]
                c <= Int32(1) && continue
                rel = use_clip ? SVector{D, T}(xi - cell_anchor(global_coords(grid, c), s, TP)) : zero(SVector{D, T})
            else
                cg = cell_coords(xq, inv_s)
                c = linear_cell(grid, cg)
                c <= Int32(1) && continue
                rel = use_clip ? SVector{D, T}(xq - cell_anchor(cg, s, TP)) : zero(SVector{D, T})
            end
            rel_ok = use_clip ? _rel_finite(rel) : false
            dz_lo, dz_hi = D == 3 ? (Int32(-R), Int32(R)) : (Int32(0), Int32(0))
            for dz in dz_lo:dz_hi
                r_z², ok_dz = use_clip ? _ppe_sph_clip_dz_r2(rel, rel_ok, s, SimKernel, dz, clip_δ) : (zero(T), false)
                zoff = dz * ny
                for dy in Int32(-R):Int32(R)
                    rowoff = (dy + zoff) * nx
                    if use_clip
                        dx_lo, dx_hi = _ppe_sph_clip_row_xbounds(grid, rel, rel_ok, s, SimKernel, dy, r_z², ok_dz, clip_δ)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = row_range(grid, CellStart, c, rowoff)
                    end
                    jlo = max(jlo, fz_start)
                    for j in jlo:jhi
                        (img_k == Int32(1) && j == i) && continue
                        ptj = Partitioned ? Int32(Fluid) : Int32(ParticleType[j])
                        ptj == Int32(Frozen) && continue
                        xij = SVector{D, T}(xq - Position[j])
                        d2 = sum(abs2, xij)
                        (zero(T) < d2 < SimKernel.H²) || continue
                        dij = CUDA.sqrt(d2)
                        q = dij * SimKernel.h⁻¹
                        gW = has_radial_gradient(SimKernel) ? radial_gradient_factor(SimKernel, q, dij) * xij : ∇Wᵢⱼ(SimKernel, q, xij)
                        grad_w += vol0 * gW
                        B = _ppe_accum_renorm(B, xij, gW, vol0)
                    end
                end
            end

            if Partitioned
                WallStart = resolve_wall_cell_start(WallCellStart, grid)
                if WallRowMask === nothing || per !== nothing || WallRowMask[c] != zero(WallRowMask[c])
                    wfz = WallStart[Int32(2)] + Int32(1)
                    for dz in dz_lo:dz_hi
                        r_z², ok_dz = use_clip ? _ppe_sph_clip_dz_r2(rel, rel_ok, s, SimKernel, dz, clip_δ) : (zero(T), false)
                        zoff = dz * ny
                        for dy in Int32(-R):Int32(R)
                            rowoff = (dy + zoff) * nx
                            if use_clip
                                dx_lo, dx_hi = _ppe_sph_clip_row_xbounds(grid, rel, rel_ok, s, SimKernel, dy, r_z², ok_dz, clip_δ)
                                dx_lo > dx_hi && continue
                                wlo, whi = clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi)
                            else
                                wlo, whi = row_range(grid, WallStart, c, rowoff)
                            end
                            wlo = max(wlo, wfz)
                            for j in wlo:whi
                                Int32(ParticleType[j]) == Int32(Frozen) && continue
                                xij = SVector{D, T}(xq - Position[j])
                                d2 = sum(abs2, xij)
                                (zero(T) < d2 < SimKernel.H²) || continue
                                dij = CUDA.sqrt(d2)
                                q = dij * SimKernel.h⁻¹
                                gW = has_radial_gradient(SimKernel) ? radial_gradient_factor(SimKernel, q, dij) * xij : ∇Wᵢⱼ(SimKernel, q, xij)
                                grad_w += vol0 * gW
                                B = _ppe_accum_renorm(B, xij, gW, vol0)
                            end
                        end
                    end
                end
            end
        end

        lmin = _ppe_sym_min_eigenvalue(B)
        lambda_min[i] = lmin
        if lmin <= lambda_low
            free_surface[i] = UInt8(1)
        elseif lmin >= lambda_high
            free_surface[i] = UInt8(0)
        else
            n_raw = _ppe_sym_solve_normal(B, -grad_w)
            n2 = sum(abs2, n_raw)
            if n2 <= T(1e-24)
                n_raw = -grad_w
                n2 = sum(abs2, n_raw)
            end
            if n2 <= T(1e-24)
                free_surface[i] = UInt8(1)
            else
                n_hat = n_raw * CUDA.rsqrt(n2)
                _ppe_store_normal!(fs_normal, i, n_hat)
                free_surface[i] = UInt8(3) # candidate for Step 2 cone-umbrella scan
            end
        end
    end
    return nothing
end

function ppe_geometric_fs_step2_kernel!(
    free_surface::CuDeviceVector{UInt8},
    fs_normal::CuDeviceVector{T},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    CellStart::CuDeviceVector{Int32},
    WallCellStart,
    WallRowMask,
    CellID,
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    per,
    ::Val{SphClip} = Val(false),
    b = nothing,
    diag = nothing,
    stats_scalars = nothing,
    stats_flags = nothing,
) where {D, T, TP, SphClip}
    i = _thread_id()
    Partitioned = WallCellStart !== nothing
    n_lim = _target_fluid_count(n_fluid_dev, (length(Position) % Int32))
    finalize_rhs = b !== nothing
    if !finalize_rhs
        i <= n_lim || return nothing
        @inbounds free_surface[i] == UInt8(3) || return nothing
    end
    b_contrib = zero(T)
    ndir_contrib = Int32(0)
    nfl_contrib = Int32(0)
    nfs_contrib = Int32(0)

    if i <= n_lim && (@inbounds free_surface[i] == UInt8(3))
        @inbounds begin
            grid = load_grid(gridarg)
            R = typeof(grid).parameters[2]
            xi = Position[i]
            n_hat = _ppe_load_normal(fs_normal, i, Val(D))
            h = SimKernel.h
            h2 = h * h
            two_h2 = T(2) * h2
            fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
            H_p = TP(SimKernel.H)
            Hinv_p = TP(SimKernel.H⁻¹)
            inv_s = bin_scale(grid, Hinv_p)
            use_clip = SphClip && (D == 3) && (per === nothing)
            clip_δ = use_clip ? clip_overflow(gridarg, T) : zero(T)
            s = use_clip ? cell_size(grid, SimKernel.H) : zero(T)
            nx = grid.dims[1]
            ny = grid.dims[2]
            nimg = _periodic_shift_count(per)

            blocked = false
            for img_k in Int32(1):nimg
                blocked && break
                ok_sh, sh = _periodic_shift(xi, H_p, per, img_k)
                ok_sh || continue
                xq = xi + sh
                if CellID !== nothing && img_k == Int32(1)
                    c = CellID[i]
                    c <= Int32(1) && continue
                    rel = use_clip ? SVector{D, T}(xi - cell_anchor(global_coords(grid, c), s, TP)) : zero(SVector{D, T})
                else
                    cg = cell_coords(xq, inv_s)
                    c = linear_cell(grid, cg)
                    c <= Int32(1) && continue
                    rel = use_clip ? SVector{D, T}(xq - cell_anchor(cg, s, TP)) : zero(SVector{D, T})
                end
                rel_ok = use_clip ? _rel_finite(rel) : false
                dz_lo, dz_hi = D == 3 ? (Int32(-R), Int32(R)) : (Int32(0), Int32(0))
                for dz in dz_lo:dz_hi
                    blocked && break
                    r_z², ok_dz = use_clip ? _ppe_sph_clip_dz_r2(rel, rel_ok, s, SimKernel, dz, clip_δ) : (zero(T), false)
                    zoff = dz * ny
                    for dy in Int32(-R):Int32(R)
                        blocked && break
                        rowoff = (dy + zoff) * nx
                        if use_clip
                            dx_lo, dx_hi = _ppe_sph_clip_row_xbounds(grid, rel, rel_ok, s, SimKernel, dy, r_z², ok_dz, clip_δ)
                            dx_lo > dx_hi && continue
                            jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                        else
                            jlo, jhi = row_range(grid, CellStart, c, rowoff)
                        end
                        jlo = max(jlo, fz_start)
                        for j in jlo:jhi
                            (img_k == Int32(1) && j == i) && continue
                            ptj = Partitioned ? Int32(Fluid) : Int32(ParticleType[j])
                            ptj == Int32(Frozen) && continue
                            dx = SVector{D, T}(Position[j] - xq)
                            d2 = sum(abs2, dx)
                            (zero(T) < d2 < SimKernel.H²) || continue
                            if _ppe_in_cone_umbrella(dx, n_hat, d2, h, h2, two_h2)
                                blocked = true
                                break
                            end
                        end
                    end
                end

                if !blocked && Partitioned
                    WallStart = resolve_wall_cell_start(WallCellStart, grid)
                    if WallRowMask === nothing || per !== nothing || WallRowMask[c] != zero(WallRowMask[c])
                        wfz = WallStart[Int32(2)] + Int32(1)
                        for dz in dz_lo:dz_hi
                            blocked && break
                            r_z², ok_dz = use_clip ? _ppe_sph_clip_dz_r2(rel, rel_ok, s, SimKernel, dz, clip_δ) : (zero(T), false)
                            zoff = dz * ny
                            for dy in Int32(-R):Int32(R)
                                blocked && break
                                rowoff = (dy + zoff) * nx
                                if use_clip
                                    dx_lo, dx_hi = _ppe_sph_clip_row_xbounds(grid, rel, rel_ok, s, SimKernel, dy, r_z², ok_dz, clip_δ)
                                    dx_lo > dx_hi && continue
                                    wlo, whi = clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi)
                                else
                                    wlo, whi = row_range(grid, WallStart, c, rowoff)
                                end
                                wlo = max(wlo, wfz)
                                for j in wlo:whi
                                    Int32(ParticleType[j]) == Int32(Frozen) && continue
                                    dx = SVector{D, T}(Position[j] - xq)
                                    d2 = sum(abs2, dx)
                                    (zero(T) < d2 < SimKernel.H²) || continue
                                    if _ppe_in_cone_umbrella(dx, n_hat, d2, h, h2, two_h2)
                                        blocked = true
                                        break
                                    end
                                end
                            end
                        end
                    end
                end
            end

            if blocked
                free_surface[i] = UInt8(0)
                if finalize_rhs
                    b_contrib = b[i]
                    nfl_contrib = Int32(1)
                end
            else
                free_surface[i] = UInt8(1)
                if finalize_rhs
                    b[i] = zero(T)
                    diag[i] = one(T)
                    ndir_contrib = Int32(1)
                    nfs_contrib = Int32(1)
                end
            end
        end
    end

    if finalize_rhs && stats_scalars !== nothing && stats_flags !== nothing
        sb, sd, sf, ss = _block_sum_rhs_stats(b_contrib, ndir_contrib, nfl_contrib, nfs_contrib)
        if threadIdx().x == Int32(1)
            sb != zero(T) && _red_add_pcg!(stats_scalars, SC_SUM, sb)
            sd != Int32(0) && _red_add_i32!(stats_flags, FL_N_DIR, sd)
            sf != Int32(0) && _red_add_i32!(stats_flags, FL_N_FLUID, sf)
            ss != Int32(0) && _red_add_i32!(stats_flags, FL_N_FS, ss)
        end
    end
    return nothing
end

include("GPUPPEKernels.jl")
include("GPUPPECoarse.jl")
include("GPUPPELaunch.jl")

end

