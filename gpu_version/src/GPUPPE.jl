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
    FastU32Div, fast_u32_div, fast_udiv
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

function PPEWorkspace{T}(n::Integer; sps::Bool = false, lazy_pcg::Bool = false) where {T<:AbstractFloat}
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
    return PPEWorkspace{T}(
        CUDA.zeros(T, n_int),
        CUDA.zeros(T, n_int),
        CUDA.zeros(T, n_int),
        CUDA.zeros(T, n_int),
        CUDA.zeros(T, lazy_pcg ? 0 : n_int),
        CUDA.zeros(T, n_int),
        CUDA.zeros(T, lazy_pcg ? 0 : n_int),
        CUDA.zeros(T, n_int),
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
@inline _pcg_graph_pointer(x::AbstractArray) = UInt(pointer(x))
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
    d = sqrt(d2)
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
    return sh >= Int32(0) ? (a >> sh) : (a ÷ step)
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
    Velocity::CuDeviceVector{SVector{D, T}},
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
) where {D, T, TP, Compact, MirrorViscosity, FreeSlip, Partitioned}
    owner = _thread_id()
    owner <= length(GhostIndex) || return nothing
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
                    dij = sqrt(d2)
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
        nlen = sqrt(sum(abs2, raw_normal))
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
    Velocity::CuDeviceVector{SVector{D, T}},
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
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Position)))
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
                    dij = sqrt(d2)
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
                        q = sqrt(d2) * SimKernel.h⁻¹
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
                            q = sqrt(d2) * SimKernel.h⁻¹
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
    @inbounds nu_t[i] = cs_dx2 * sqrt(s2)
    return nothing
end

function isph_viscous_kernel!(
    Acc::CuDeviceVector{SVector{D, T}},
    Position::CuDeviceVector{SVector{D, TP}},
    Velocity::CuDeviceVector{SVector{D, T}},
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
    n_tot = Int32(length(Position))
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
                        q = sqrt(d2) * SimKernel.h⁻¹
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
                            q = sqrt(d2) * SimKernel.h⁻¹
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
                                q = sqrt(d2) * SimKernel.h⁻¹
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
    Velocity::CuDeviceVector{SVector{D, T}},
    Acc::CuDeviceVector{SVector{D, T}},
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
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Position)))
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
    Velocity::CuDeviceVector{SVector{D, T}},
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
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Position)))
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
    return m - sqrt(d * d + B[2] * B[2])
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
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Position)))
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
                        dij = sqrt(d2)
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
                                dij = sqrt(d2)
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
                n_hat = n_raw * inv(sqrt(n2))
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
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Position)))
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

# -----------------------------------------------------------------------------
# 3. PPE RHS, Free-Surface Detection, Outlet Dirichlet & Density-Invariant Kernel
# -----------------------------------------------------------------------------

function ppe_rhs_kernel!(
    b::CuDeviceVector{T},
    diag::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    Density::CuDeviceVector{T},
    Position::CuDeviceVector{SVector{D, TP}},
    Velocity::CuDeviceVector{SVector{D, T}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    WallCellStart,
    WallRowMask,
    CellID,
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    m0::T,
    rho0::T,
    dt::T,
    inv_dt::T,
    g_scalar::T,
    grav::SVector{D, T},
    detect_fs::Bool,
    precomputed_fs::Bool,
    fs_thresh::T,
    density_inv::Bool,
    alpha_rho::T,
    update_density::Bool,
    open_cfg,
    per,
    stats_scalars,
    stats_flags,
    ::Val{SphClip} = Val(false),
    ::Val{Renorm} = Val(false),
    renorm_min_eig::T = T(0.25),
    incremental::Bool = false,
    ::Val{GeoFS} = Val(false),
    lambda_min = nothing,
    fs_normal = nothing,
    lambda_low::T = zero(T),
    lambda_high::T = zero(T),
    wall_stamp = nothing,
    stamp_val::Int32 = Int32(0),
    dt_device = nothing,
    step_f64 = nothing,
    step_i32 = nothing,
    mirror_wall_velocity::Bool = false,
    row_masks = nothing,
    initial_apply = nothing,
) where {D, T, TP, SphClip, Renorm, GeoFS}
    i = _thread_id()
    Partitioned = WallCellStart !== nothing
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Position)))
    b_contrib = zero(T)
    ndir_contrib = Int32(0)
    nfl_contrib = Int32(0)
    nfs_contrib = Int32(0)
    dt_step = dt
    inv_dt_step = inv_dt
    if dt_device !== nothing
        @inbounds dt_step = T(dt_device[1])
        inv_dt_step = inv(dt_step)
    elseif step_f64 !== nothing
        @inbounds dt_step = T(step_f64[2])
        inv_dt_step = inv(dt_step)
    end
    sv = step_i32 === nothing ? stamp_val : (@inbounds step_i32[1])

    if i <= n_lim
        @inbounds begin
            pti = Partitioned ? Int32(Fluid) : Int32(ParticleType[i])
            grpi = _group_at(GroupMarker, i)
            if !_is_interior_fluid(open_cfg, pti, grpi)
                b[i] = zero(T)
                diag[i] = one(T)
                is_out = (pti == Int32(Fluid)) && _is_outlet_buffer(open_cfg, grpi)
                free_surface[i] = is_out ? UInt8(2) : UInt8(0)
                if GeoFS
                    lambda_min[i] = one(T)
                end
                ndir_contrib = is_out ? Int32(1) : Int32(0)
            else
                grid = load_grid(gridarg)
                R = typeof(grid).parameters[2]
                xi = Position[i]
                vi = Velocity[i]
                fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
                H_p = TP(SimKernel.H)
                Hinv_p = TP(SimKernel.H⁻¹)
                inv_s = bin_scale(grid, Hinv_p)
                use_clip = SphClip && (D == 3) && (per === nothing)
                clip_δ = use_clip ? clip_overflow(gridarg, T) : zero(T)
                s = use_clip ? cell_size(grid, SimKernel.H) : zero(T)
                nx = grid.dims[1]
                ny = D == 3 ? grid.dims[2] : Int32(1)
                dz_lo = D == 3 ? Int32(-R) : Int32(0)
                dz_hi = D == 3 ? Int32(R) : Int32(0)
                vol0 = m0 / rho0
                neg2_vol0 = -T(2) * vol0
                p_i = initial_apply === nothing ? zero(T) : initial_apply.p[i]
                ap = initial_apply === nothing ? zero(T) : initial_apply.gauge * p_i
                div_v = zero(T)
                B_renorm = _zero_sym_b(Val(D), T)
                G_renorm = _zero_sym_b(Val(D), T)
                grad_w = zero(SVector{D, T})
                d_ii = zero(T)
                dirichlet_rhs = zero(T)
                need_w = (detect_fs && !precomputed_fs && !GeoFS) || density_inv || update_density
                w_sum = need_w ? vol0 * Wᵢⱼ(SimKernel, zero(T)) : one(T)
                nimg = _periodic_shift_count(per)
                for img in Int32(1):nimg
                    ok, sh = _periodic_shift(xi, H_p, per, img)
                    ok || continue
                    xq = xi + sh
                    if CellID !== nothing && img == Int32(1)
                        c = CellID[i]
                        (GeoFS && c <= Int32(1)) && continue
                        rel = use_clip ? SVector{D, T}(xi - cell_anchor(global_coords(grid, c), s, TP)) : zero(SVector{D, T})
                    else
                        cg = cell_coords(xq, inv_s)
                        c = linear_cell(grid, cg)
                        (GeoFS && c <= Int32(1)) && continue
                        rel = use_clip ? SVector{D, T}(xq - cell_anchor(cg, s, TP)) : zero(SVector{D, T})
                    end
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
                            bits = D == 2 ? UInt32(0) : UInt64(0)
                            for j in jlo:jhi
                                (img == Int32(1) && j == i) && continue
                                ptj = Partitioned ? Int32(Fluid) : Int32(ParticleType[j])
                                (!Partitioned && ptj == Int32(Frozen)) && continue
                                xj = Position[j]
                                xij = SVector{D, T}(xq - xj)
                                d2 = sum(abs2, xij)
                                (zero(T) < d2 < SimKernel.H²) || continue
                                if row_masks !== nothing
                                    bits |= one(bits) << (j - jlo)
                                end
                                dij = sqrt(d2)
                                q = dij * SimKernel.h⁻¹
                                if need_w
                                    w_sum += vol0 * Wᵢⱼ(SimKernel, q)
                                end
                                vj = Velocity[j]
                                is_in_j = false
                                is_out_j = false
                                if open_cfg !== nothing && ptj == Int32(Fluid)
                                    grpj = _group_at(GroupMarker, j)
                                    is_in_j = _is_inlet_buffer(open_cfg, grpj)
                                    is_out_j = _is_outlet_buffer(open_cfg, grpj)
                                    if is_in_j
                                        vj = vj + dt_step * _inlet_tangential_grav(open_cfg, grav)
                                    elseif is_out_j
                                        vj = vj + dt_step * _outlet_tangential_grav(open_cfg, grav)
                                    end
                                end
                                dv = (mirror_wall_velocity && ptj != Int32(Fluid)) ? (T(2) * (vj - vi)) : (vj - vi)
                                if has_radial_gradient(SimKernel)
                                    rf = radial_gradient_factor(SimKernel, q, dij)
                                    w_g = vol0 * rf
                                    if Renorm || GeoFS
                                        B_renorm = _accum_sym_b_radial(B_renorm, xij, -w_g)
                                    end
                                    if GeoFS
                                        grad_w += w_g * xij
                                    end
                                    if Renorm
                                        G_renorm = _accum_sym_g_radial(G_renorm, dv, xij, w_g)
                                    else
                                        div_v += w_g * dot(dv, xij)
                                    end
                                    if ptj == Int32(Fluid) && !is_in_j
                                        w = neg2_vol0 * rf * (d2 / (d2 + SimKernel.η²))
                                        d_ii += w
                                        if initial_apply !== nothing
                                            ap += w * (p_i - initial_apply.p[j])
                                        end
                                        if is_out_j && !incremental
                                            dirichlet_rhs += w * _outlet_pressure(open_cfg, xj, rho0, g_scalar)
                                        end
                                    end
                                else
                                    gW = ∇Wᵢⱼ(SimKernel, q, xij)
                                    if Renorm || GeoFS
                                        g_vol = vol0 * gW
                                        B_renorm = _accum_sym_b(B_renorm, xij, g_vol)
                                        if GeoFS
                                            grad_w += g_vol
                                        end
                                        if Renorm
                                            G_renorm = _accum_sym_g(G_renorm, dv, g_vol)
                                        else
                                            div_v += dot(dv, g_vol)
                                        end
                                    else
                                        div_v += vol0 * dot(dv, gW)
                                    end
                                    if ptj == Int32(Fluid) && !is_in_j
                                        w = neg2_vol0 * dot(xij, gW) / (d2 + SimKernel.η²)
                                        d_ii += w
                                        if initial_apply !== nothing
                                            ap += w * (p_i - initial_apply.p[j])
                                        end
                                        if is_out_j && !incremental
                                            dirichlet_rhs += w * _outlet_pressure(open_cfg, xj, rho0, g_scalar)
                                        end
                                    end
                                end
                            end
                            if row_masks !== nothing
                                row = (dz - dz_lo) * Int32(3) + dy + Int32(2)
                                row_masks[i, row] = _ppe_mask_entry(jlo, jhi, bits)
                            end
                        end
                    end

                    if initial_apply !== nothing
                        initial_apply.out[i] = ap
                    end
                    # Pass 2: Fluid-Wall neighbors when partitioned (only div_v & w_sum; walls don't contribute to d_ii)
                    if Partitioned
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
                                    Int32(ParticleType[j]) == Int32(Frozen) && continue
                                    xij = SVector{D, T}(xq - Position[j])
                                    d2 = sum(abs2, xij)
                                    (zero(T) < d2 < SimKernel.H²) || continue
                                    if wall_stamp !== nothing && wall_stamp[j] != sv
                                        wall_stamp[j] = sv
                                    end
                                    dij = sqrt(d2)
                                    q = dij * SimKernel.h⁻¹
                                    if need_w
                                        w_sum += vol0 * Wᵢⱼ(SimKernel, q)
                                    end
                                    dv = mirror_wall_velocity ? (T(2) * (Velocity[j] - vi)) : (Velocity[j] - vi)
                                    if has_radial_gradient(SimKernel)
                                        rf = radial_gradient_factor(SimKernel, q, dij)
                                        w_g = vol0 * rf
                                        if Renorm || GeoFS
                                            B_renorm = _accum_sym_b_radial(B_renorm, xij, -w_g)
                                        end
                                        if GeoFS
                                            grad_w += w_g * xij
                                        end
                                        if Renorm
                                            G_renorm = _accum_sym_g_radial(G_renorm, dv, xij, w_g)
                                        else
                                            div_v += w_g * dot(dv, xij)
                                        end
                                    else
                                        gW = ∇Wᵢⱼ(SimKernel, q, xij)
                                        if Renorm || GeoFS
                                            g_vol = vol0 * gW
                                            B_renorm = _accum_sym_b(B_renorm, xij, g_vol)
                                            if GeoFS
                                                grad_w += g_vol
                                            end
                                            if Renorm
                                                G_renorm = _accum_sym_g(G_renorm, dv, g_vol)
                                            else
                                                div_v += dot(dv, g_vol)
                                            end
                                        else
                                            div_v += vol0 * dot(dv, gW)
                                        end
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
                                        Int32(ParticleType[j]) == Int32(Frozen) && continue
                                        xij = SVector{D, T}(xq - Position[j])
                                        d2 = sum(abs2, xij)
                                        (zero(T) < d2 < SimKernel.H²) || continue
                                        if wall_stamp !== nothing && wall_stamp[j] != sv
                                            wall_stamp[j] = sv
                                        end
                                        dij = sqrt(d2)
                                        q = dij * SimKernel.h⁻¹
                                        if need_w
                                            w_sum += vol0 * Wᵢⱼ(SimKernel, q)
                                        end
                                        dv = mirror_wall_velocity ? (T(2) * (Velocity[j] - vi)) : (Velocity[j] - vi)
                                        if has_radial_gradient(SimKernel)
                                            rf = radial_gradient_factor(SimKernel, q, dij)
                                            w_g = vol0 * rf
                                            if Renorm || GeoFS
                                                B_renorm = _accum_sym_b_radial(B_renorm, xij, -w_g)
                                            end
                                            if GeoFS
                                                grad_w += w_g * xij
                                            end
                                            if Renorm
                                                G_renorm = _accum_sym_g_radial(G_renorm, dv, xij, w_g)
                                            else
                                                div_v += w_g * dot(dv, xij)
                                            end
                                        else
                                            gW = ∇Wᵢⱼ(SimKernel, q, xij)
                                            if Renorm || GeoFS
                                                g_vol = vol0 * gW
                                                B_renorm = _accum_sym_b(B_renorm, xij, g_vol)
                                                if GeoFS
                                                    grad_w += g_vol
                                                end
                                                if Renorm
                                                    G_renorm = _accum_sym_g(G_renorm, dv, g_vol)
                                                else
                                                    div_v += dot(dv, g_vol)
                                                end
                                            else
                                                div_v += vol0 * dot(dv, gW)
                                            end
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
                if update_density
                    Density[i] = rho0 * w_sum
                end
                min_fs_diag = detect_fs ? max(T(1e-12), T(0.05) * (SimKernel.h⁻¹ * SimKernel.h⁻¹)) : T(1e-12)
                if GeoFS
                    lmin = _ppe_sym_min_eigenvalue(B_renorm)
                    lambda_min[i] = lmin
                    if (d_ii <= min_fs_diag) || (lmin <= lambda_low)
                        free_surface[i] = UInt8(1)
                        b[i] = zero(T)
                        diag[i] = one(T)
                        ndir_contrib = Int32(1)
                        nfs_contrib = Int32(1)
                    else
                        if Renorm
                            div_v = _sym_renorm_div(B_renorm, G_renorm, renorm_min_eig)
                        end
                        rhs = -(rho0 * inv_dt_step) * div_v + dirichlet_rhs
                        if density_inv
                            rho_star = rho0 * w_sum
                            rho_err = detect_fs ? min(zero(T), rho0 - rho_star) : (rho0 - rho_star)
                            rhs -= alpha_rho * rho_err * (inv_dt_step * inv_dt_step)
                        end
                        if lmin >= lambda_high
                            free_surface[i] = UInt8(0)
                            b[i] = rhs
                            diag[i] = d_ii > T(1e-12) ? d_ii : one(T)
                            b_contrib = rhs
                            nfl_contrib = Int32(1)
                        else
                            n_raw = _ppe_sym_solve_normal(B_renorm, -grad_w)
                            n2 = sum(abs2, n_raw)
                            if n2 <= T(1e-24)
                                n_raw = -grad_w
                                n2 = sum(abs2, n_raw)
                            end
                            if n2 <= T(1e-24)
                                free_surface[i] = UInt8(1)
                                b[i] = zero(T)
                                diag[i] = one(T)
                                ndir_contrib = Int32(1)
                                nfs_contrib = Int32(1)
                            else
                                n_hat = n_raw * inv(sqrt(n2))
                                _ppe_store_normal!(fs_normal, i, n_hat)
                                free_surface[i] = UInt8(3) # candidate finalized by Step 2 cone-umbrella scan
                                b[i] = rhs
                                diag[i] = d_ii > T(1e-12) ? d_ii : one(T)
                            end
                        end
                    end
                else
                    is_fs = if detect_fs
                        (precomputed_fs ? (free_surface[i] == UInt8(1)) : (w_sum < fs_thresh)) || (d_ii <= min_fs_diag)
                    else
                        false
                    end
                    free_surface[i] = is_fs ? UInt8(1) : UInt8(0)
                    if is_fs
                        b[i] = zero(T)
                        diag[i] = one(T)
                        ndir_contrib = Int32(1)
                        nfs_contrib = Int32(1)
                    else
                        if Renorm
                            div_v = _sym_renorm_div(B_renorm, G_renorm, renorm_min_eig)
                        end
                        rhs = -(rho0 * inv_dt_step) * div_v + dirichlet_rhs
                        if density_inv
                            rho_star = rho0 * w_sum
                            rho_err = detect_fs ? min(zero(T), rho0 - rho_star) : (rho0 - rho_star)
                            rhs -= alpha_rho * rho_err * (inv_dt_step * inv_dt_step)
                        end
                        b[i] = rhs
                        diag[i] = d_ii > T(1e-12) ? d_ii : one(T)
                        b_contrib = rhs
                        nfl_contrib = Int32(1)
                    end
                end
            end
        end
    end

    if stats_scalars !== nothing && stats_flags !== nothing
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

# -----------------------------------------------------------------------------
# 4. Matrix-Free SPD PPE Operator (-L + gauge * I) + Fused PCG & Preconditioners
# -----------------------------------------------------------------------------

# A reach-one row covers (2 + 1/Rx) support lengths along x. Avoid paying
# for nine masks if even a uniform 3D packing would overflow them on average.
@inline _ppe_mask_fits(::Type{<:CellGrid{2, 1}}, H, volume) = true
@inline _ppe_mask_fits(::Type{<:CellGrid{3, 1, Rx}}, H, volume) where {Rx} =
    (2 * Rx + 1) * H^3 <= 64 * Rx * volume

@inline function _ppe_mask_range(grid::CellGrid{D}, starts, c, r) where {D}
    dy = D == 2 ? r - Int32(2) : (r - Int32(1)) % Int32(3) - Int32(1)
    dz = D == 2 ? Int32(0) : (r - Int32(1)) ÷ Int32(3) - Int32(1)
    return row_range(grid, starts, c, (dy + dz * grid.dims[2]) * grid.dims[1])
end

# Each row uses eight bytes. In 2D store its start (negative for overflow)
# and 32 bits. In 3D recover the range from the unchanged bins to fit 64 bits.
@inline _ppe_mask_entry(lo, hi, bits::UInt32) = hi - lo >= Int32(32) ? (-lo, UInt32(hi)) : (lo, bits)
@inline _ppe_mask_entry(lo, hi, bits::UInt64) = hi - lo >= Int32(64) ? typemax(UInt64) : bits

function ppe_build_row_masks_kernel!(rows, Position, CellStart, CellID, nf_dev, gridarg, kernel::SPHKernelInstance{<:Any, D}) where {D}
    i = _thread_id()
    i <= _target_fluid_count(nf_dev, Int32(length(Position))) || return nothing
    grid = load_grid(gridarg)
    @inbounds begin
        xi = Position[i]
        c = CellID[i]
        for r in Int32(1):Int32(D == 2 ? 3 : 9)
            lo, hi = _ppe_mask_range(grid, CellStart, c, r)
            bits = D == 2 ? UInt32(0) : UInt64(0)
            if hi - lo < Int32(D == 2 ? 32 : 64)
                for j in lo:hi
                    d2 = sum(abs2, xi - Position[j])
                    if zero(d2) < d2 < kernel.H²
                        bits |= one(bits) << (j - lo)
                    end
                end
            end
            rows[i, r] = _ppe_mask_entry(lo, hi, bits)
        end
    end
    return nothing
end

@inline function _ppe_decode_mask(grid::CellGrid{2}, starts, c, r, entry)
    lo, bits = entry
    overflow = lo < Int32(0)
    hi = overflow ? Int32(bits) : Int32(0)
    return abs(lo), hi, bits, overflow
end

@inline function _ppe_decode_mask(grid::CellGrid{3}, starts, c, r, bits)
    lo, hi = _ppe_mask_range(grid, starts, c, r)
    return lo, hi, bits, hi - lo >= Int32(64)
end

@inline function _ppe_apply_masked(i, x, free_surface, Position, rows, kernel::SPHKernelInstance{<:Any, D}, neg2_vol0, g_reg, mask_dir, grid, CellStart) where {D}
    @inbounds begin
        xi = Position[i]
        pi = x[i]
        acc = g_reg * pi
        for r in Int32(1):Int32(D == 2 ? 3 : 9)
            c = D == 2 ? Int32(0) : rows.ids[i]
            lo, hi, bits, overflow = _ppe_decode_mask(grid, CellStart, c, r, rows.masks[i, r])
            if overflow
                for j in lo:hi
                    xij = xi - Position[j]
                    d2 = sum(abs2, xij)
                    zero(d2) < d2 < kernel.H² || continue
                    pj = mask_dir && free_surface[j] != UInt8(0) ? zero(pi) : x[j]
                    acc += _ppe_pair_weight(kernel, xij, d2, neg2_vol0) * (pi - pj)
                end
            else
                if D == 2
                    # Issue two independent gathers before evaluating either weight.
                    while !iszero(bits & (bits - one(bits)))
                        j = lo + Int32(trailing_zeros(bits))
                        bits &= bits - one(bits)
                        k = lo + Int32(trailing_zeros(bits))
                        bits &= bits - one(bits)
                        xij = xi - Position[j]
                        xik = xi - Position[k]
                        pj = mask_dir && free_surface[j] != UInt8(0) ? zero(pi) : x[j]
                        pk = mask_dir && free_surface[k] != UInt8(0) ? zero(pi) : x[k]
                        acc += _ppe_pair_weight(kernel, xij, sum(abs2, xij), neg2_vol0) * (pi - pj)
                        acc += _ppe_pair_weight(kernel, xik, sum(abs2, xik), neg2_vol0) * (pi - pk)
                    end
                end
                while !iszero(bits)
                    j = lo + Int32(trailing_zeros(bits))
                    bits &= bits - one(bits)
                    xij = xi - Position[j]
                    pj = mask_dir && free_surface[j] != UInt8(0) ? zero(pi) : x[j]
                    acc += _ppe_pair_weight(kernel, xij, sum(abs2, xij), neg2_vol0) * (pi - pj)
                end
            end
        end
        return acc
    end
end

@inline function _ppe_apply_at(
    i::Int32,
    x,
    free_surface::CuDeviceVector{UInt8},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    CellID,
    gridarg::GridOV,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    neg2_vol0::T,
    g_reg::T,
    use_dir::Bool,
    open_cfg,
    per,
    ::Val{Partitioned},
    ::Val{SphClip},
    ::Val{SkipDirNeighbor} = Val(false),
) where {D, T, TP, GridOV, Partitioned, SphClip, SkipDirNeighbor}
    grid = load_grid(gridarg)
    R = typeof(grid).parameters[2]
    @inbounds begin
        if use_dir && free_surface[i] != UInt8(0)
            return x[i]
        end
        if CellID isa NamedTuple{(:ids, :masks)}
            return _ppe_apply_masked(i, x, free_surface, Position, CellID, SimKernel, neg2_vol0, g_reg, use_dir && !SkipDirNeighbor, grid, CellStart)
        end
        if !Partitioned
            pti = Int32(ParticleType[i])
            grpi = _group_at(GroupMarker, i)
            if !_is_interior_fluid(open_cfg, pti, grpi)
                return zero(T)
            end
        elseif open_cfg !== nothing
            grpi = _group_at(GroupMarker, i)
            if !_is_interior_fluid(open_cfg, Int32(Fluid), grpi)
                return zero(T)
            end
        end
        xi = Position[i]
        pi = x[i]
        fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
        H_p = TP(SimKernel.H)
        Hinv_p = TP(SimKernel.H⁻¹)
        inv_s = bin_scale(grid, Hinv_p)
        use_clip = SphClip && (D == 3) && (per === nothing)
        clip_δ = use_clip ? clip_overflow(gridarg, T) : zero(T)
        s = use_clip ? cell_size(grid, SimKernel.H) : zero(T)
        nx = grid.dims[1]
        ny = D == 3 ? grid.dims[2] : Int32(1)
        dz_lo = D == 3 ? Int32(-R) : Int32(0)
        dz_hi = D == 3 ? Int32(R) : Int32(0)
        acc = g_reg * pi
        nimg = _periodic_shift_count(per)
        for img in Int32(1):nimg
            ok, sh = _periodic_shift(xi, H_p, per, img)
            ok || continue
            xq = xi + sh
            if CellID !== nothing && img == Int32(1)
                c = CellID[i]
                rel = use_clip ? SVector{D, T}(xi - cell_anchor(global_coords(grid, c), s, TP)) : zero(SVector{D, T})
            else
                cg = cell_coords(xq, inv_s)
                c = linear_cell(grid, cg)
                rel = use_clip ? SVector{D, T}(xq - cell_anchor(cg, s, TP)) : zero(SVector{D, T})
            end
            rel_ok = use_clip ? _rel_finite(rel) : false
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
                        if !Partitioned
                            Int32(ParticleType[j]) == Int32(Fluid) || continue
                        end
                        if open_cfg !== nothing && _is_inlet_buffer(open_cfg, _group_at(GroupMarker, j))
                            continue
                        end
                        xij = SVector{D, T}(xq - Position[j])
                        d2 = sum(abs2, xij)
                        (zero(T) < d2 < SimKernel.H²) || continue
                        w = _ppe_pair_weight(SimKernel, xij, d2, neg2_vol0)
                        pj = (!SkipDirNeighbor && use_dir && free_surface[j] != UInt8(0)) ? zero(pi) : x[j]
                        acc += w * (pi - pj)
                    end
                end
            end
        end
        return acc
    end
end

function ppe_apply_kernel!(
    y::CuDeviceVector{T},
    x::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    CellID,
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    neg2_vol0::T,
    gauge::T,
    use_dirichlet::Bool,
    open_cfg,
    per,
    scalars,
    flags,
    ::Val{Partitioned},
    ::Val{SphClip},
) where {D, T, TP, Partitioned, SphClip}
    if flags !== nothing
        @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    end
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Position)))
    i <= n_lim || return nothing
    use_dir = flags !== nothing ? (@inbounds flags[FL_N_DIR] > Int32(0)) : use_dirichlet
    g_reg = scalars !== nothing ? T(@inbounds scalars[SC_GAUGE]) : gauge
    grid = load_grid(gridarg)
    @inbounds y[i] = _ppe_apply_at(
        i, x, free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
        gridarg, SimKernel, neg2_vol0, g_reg, use_dir, open_cfg, per,
        Val(Partitioned), Val(SphClip),
    )
    return nothing
end

# Fused SpMV + ⟨d, Ad⟩ dot product + parity next-bank zeroing + exact device-side
# stop checks (status, maxiter, and iter-0 warm-start convergence).
function ppe_apply_dot_kernel!(
    y::CuDeviceVector{T},
    d_cur::CuDeviceVector{T},
    d_prev::CuDeviceVector{T},
    z::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    CellID,
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    neg2_vol0::T,
    open_cfg,
    per,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    ::Val{CurBank},
    ::Val{Partitioned},
    ::Val{SphClip},
) where {D, T, TP, CurBank, Partitioned, SphClip}
    beta = zero(T)
    @inbounds begin
        flags[FL_STATUS] != Int32(0) && return nothing
        iters = flags[FL_ITERS]
        if iters == Int32(0)
            if scalars[SC_LAST_R2] <= scalars[SC_RTOL2] * scalars[SC_B2]
                if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                    flags[FL_STATUS] = Int32(1)
                end
                return nothing
            end
        else
            prev = _bank_prev(Val(CurBank))
            r2 = scalars[_bank_r2(Val(CurBank))]
            rz_new = scalars[_bank_rz(Val(CurBank))]
            rz_old = scalars[_bank_rz(prev)]
            if !_pcg_finite(r2) || r2 <= scalars[SC_RTOL2] * scalars[SC_B2]
                if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                    scalars[SC_LAST_R2] = r2
                    flags[FL_STATUS] = _pcg_finite(r2) ? Int32(1) : Int32(2)
                end
                return nothing
            end
            if !(rz_new > zero(T) && _pcg_finite(rz_new) && rz_old > zero(T) && _pcg_finite(rz_old))
                if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                    scalars[SC_LAST_R2] = r2
                    flags[FL_STATUS] = Int32(2)
                end
                return nothing
            end
            if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                scalars[SC_LAST_R2] = r2
            end
            beta = T(rz_new / rz_old)
        end
        if iters >= flags[FL_MAXITER]
            if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                flags[FL_STATUS] = Int32(4)
            end
            return nothing
        end
        if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
            nxt = _bank_next(Val(CurBank))
            scalars[_bank_dad(nxt)] = 0.0
            scalars[_bank_r2(nxt)]  = 0.0
            scalars[_bank_rz(nxt)]  = 0.0
        end
    end
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Position)))
    contrib = zero(T)
    if i <= n_lim
        @inbounds begin
            di = z[i] + beta * d_prev[i]
            d_cur[i] = di
            bv = _BetaVec(z, d_prev, beta)
            use_dir = flags[FL_N_DIR] > Int32(0)
            g_reg = T(scalars[SC_GAUGE])
            grid = load_grid(gridarg)
            yi = _ppe_apply_at(
                i, bv, free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                gridarg, SimKernel, neg2_vol0, g_reg, use_dir, open_cfg, per,
                Val(Partitioned), Val(SphClip), Val(true),
            )
            y[i] = yi
            contrib = di * yi
        end
    end
    blk_sum = _block_sum_T(contrib)
    if threadIdx().x == Int32(1) && blk_sum != zero(T)
        _red_add_pcg!(scalars, _bank_dad(Val(CurBank)), blk_sum)
    end
    return nothing
end

@inline function _ensure_ppe_cache_meta!(ws::PPEWorkspace{T}, n_rows::Int, kmax::Int) where {T}
    n_slices = cld(n_rows, 32)
    if length(ws.nbr_count) < n_rows
        ws.nbr_count = CuVector{Int32}(undef, n_rows)
    end
    if length(ws.nbr_slice_width) < n_slices
        ws.nbr_slice_width = CuVector{Int32}(undef, n_slices)
    end
    if length(ws.nbr_slice_ptr) < n_slices + 1
        ws.nbr_slice_ptr = CuVector{Int32}(undef, n_slices + 1)
    end
    ws.nbr_kmax = kmax
    return n_slices
end

@inline function _ensure_ppe_cache_entries!(ws::PPEWorkspace{T}, max_entries::Int, use_fp16::Bool) where {T}
    req = max(1, max_entries)
    if length(ws.nbr_j) < req
        cap = max(req, (5 * length(ws.nbr_j)) ÷ 4)
        ws.nbr_j = CUDA.zeros(eltype(ws.nbr_j), cap)
    end
    if use_fp16
        if length(ws.nbr_w16) < req
            cap = max(req, (5 * length(ws.nbr_w16)) ÷ 4)
            ws.nbr_w16 = CUDA.zeros(Float16, cap)
        end
    else
        if length(ws.nbr_w) < req
            cap = max(req, (5 * length(ws.nbr_w)) ÷ 4)
            ws.nbr_w = CUDA.zeros(T, cap)
        end
    end
    ws.nbr_total_entries = max_entries
    return nothing
end

# Single-block, zero-allocation, sync-free exclusive prefix sum for SELL-32 slice offsets:
# sets slice_ptr[1] = 0 and slice_ptr[k + 1] = sum(slice_width[1:k]) for k = 1:n_slices.
function ppe_sell32_prefix_sum_kernel!(
    slice_ptr::CuDeviceVector{Int32},
    slice_width::CuDeviceVector{Int32},
    n_slices::Int32,
)
    tid = threadIdx().x
    lane = (tid - Int32(1)) & Int32(31)
    warp = ((tid - Int32(1)) >> Int32(5)) + Int32(1)
    sh_warp = CuStaticSharedArray(Int32, 8)
    carry = Int32(0)
    if tid == Int32(1)
        @inbounds slice_ptr[Int32(1)] = Int32(0)
    end
    base = Int32(0)
    while base < n_slices
        idx = base + tid
        val = idx <= n_slices ? (@inbounds slice_width[idx]) : Int32(0)
        inc = val
        for offset in (Int32(1), Int32(2), Int32(4), Int32(8), Int32(16))
            up = CUDA.shfl_up_sync(0xffffffff, inc, offset)
            if lane >= offset
                inc += up
            end
        end
        if lane == Int32(31)
            @inbounds sh_warp[warp] = inc
        end
        sync_threads()
        if warp == Int32(1)
            wval = lane < Int32(8) ? (@inbounds sh_warp[lane + Int32(1)]) : Int32(0)
            winc = wval
            for offset in (Int32(1), Int32(2), Int32(4))
                up = CUDA.shfl_up_sync(0xffffffff, winc, offset)
                if lane >= offset
                    winc += up
                end
            end
            if lane < Int32(8)
                @inbounds sh_warp[lane + Int32(1)] = winc
            end
        end
        sync_threads()
        warp_off = warp > Int32(1) ? (@inbounds sh_warp[warp - Int32(1)]) : Int32(0)
        if idx <= n_slices
            @inbounds slice_ptr[idx + Int32(1)] = carry + warp_off + inc
        end
        carry += @inbounds sh_warp[Int32(8)]
        sync_threads()
        base += Int32(256)
    end
    return nothing
end

# Pass 1 of fluid-only Sliced-ELLPACK (SELL-32) pair-weight cache:
# Count valid fluid-fluid PPE neighbors per row and record per-warp slice element count (32 * max_cnt).
# Sentinels in nbr_count[i]: -2 = Dirichlet ((Ax)_i = x_i), -3 = non-interior (0), -1 = overflow fallback.
function ppe_count_sell32_kernel!(
    nbr_count::CuDeviceVector{Int32},
    slice_width::CuDeviceVector{Int32},
    n_slices::Int32,
    kmax::Int32,
    free_surface::CuDeviceVector{UInt8},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    CellID,
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    open_cfg,
    per,
    flags::CuDeviceVector{Int32},
    ::Val{Partitioned},
    ::Val{SphClip},
) where {D, T, TP, Partitioned, SphClip}
    i = _thread_id()
    s_idx = ((i - Int32(1)) >> Int32(5)) + Int32(1)
    lane = (i - Int32(1)) & Int32(31)
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Position)))
    slot_cnt = Int32(0)
    if i <= n_lim
        @inbounds begin
            use_dir = flags[FL_N_DIR] > Int32(0)
            if use_dir && free_surface[i] != UInt8(0)
                nbr_count[i] = Int32(-2)
            else
                is_int = true
                if !Partitioned
                    pti = Int32(ParticleType[i])
                    grpi = _group_at(GroupMarker, i)
                    is_int = _is_interior_fluid(open_cfg, pti, grpi)
                elseif open_cfg !== nothing
                    grpi = _group_at(GroupMarker, i)
                    is_int = _is_interior_fluid(open_cfg, Int32(Fluid), grpi)
                end
                if !is_int
                    nbr_count[i] = Int32(-3)
                else
                    xi = Position[i]
                    grid = load_grid(gridarg)
                    R = typeof(grid).parameters[2]
                    fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
                    H_p = TP(SimKernel.H)
                    Hinv_p = TP(SimKernel.H⁻¹)
                    inv_s = bin_scale(grid, Hinv_p)
                    use_clip = SphClip && (D == 3) && (per === nothing)
                    clip_δ = use_clip ? clip_overflow(gridarg, T) : zero(T)
                    s = use_clip ? cell_size(grid, SimKernel.H) : zero(T)
                    nx = grid.dims[1]
                    ny = D == 3 ? grid.dims[2] : Int32(1)
                    dz_lo = D == 3 ? Int32(-R) : Int32(0)
                    dz_hi = D == 3 ? Int32(R) : Int32(0)
                    cnt = Int32(0)
                    overflow = false
                    nimg = _periodic_shift_count(per)
                    for img in Int32(1):nimg
                        ok, sh = _periodic_shift(xi, H_p, per, img)
                        ok || continue
                        xq = xi + sh
                        if CellID !== nothing && img == Int32(1)
                            c = CellID[i]
                            rel = use_clip ? SVector{D, T}(xi - cell_anchor(global_coords(grid, c), s, TP)) : zero(SVector{D, T})
                        else
                            cg = cell_coords(xq, inv_s)
                            c = linear_cell(grid, cg)
                            rel = use_clip ? SVector{D, T}(xq - cell_anchor(cg, s, TP)) : zero(SVector{D, T})
                        end
                        rel_ok = use_clip ? _rel_finite(rel) : false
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
                                    if !Partitioned
                                        Int32(ParticleType[j]) == Int32(Fluid) || continue
                                    end
                                    if open_cfg !== nothing && _is_inlet_buffer(open_cfg, _group_at(GroupMarker, j))
                                        continue
                                    end
                                    if use_dir && free_surface[j] != UInt8(0)
                                        continue
                                    end
                                    xij = SVector{D, T}(xq - Position[j])
                                    d2 = sum(abs2, xij)
                                    (zero(T) < d2 < SimKernel.H²) || continue
                                    if cnt < kmax
                                        cnt += Int32(1)
                                    else
                                        overflow = true
                                    end
                                end
                            end
                        end
                    end
                    if overflow
                        nbr_count[i] = Int32(-1)
                    else
                        nbr_count[i] = cnt
                        slot_cnt = cnt
                    end
                end
            end
        end
    end
    w_max = slot_cnt
    w_max = max(w_max, CUDA.shfl_down_sync(0xffffffff, w_max, Int32(16)))
    w_max = max(w_max, CUDA.shfl_down_sync(0xffffffff, w_max, Int32(8)))
    w_max = max(w_max, CUDA.shfl_down_sync(0xffffffff, w_max, Int32(4)))
    w_max = max(w_max, CUDA.shfl_down_sync(0xffffffff, w_max, Int32(2)))
    w_max = max(w_max, CUDA.shfl_down_sync(0xffffffff, w_max, Int32(1)))
    if lane == Int32(0) && s_idx <= n_slices
        @inbounds slice_width[s_idx] = w_max << Int32(5)
    end
    return nothing
end

# Pass 2 of fluid-only Sliced-ELLPACK (SELL-32) pair-weight cache:
# Populate coalesced per-warp neighbor indices and weights (optional h^2-normalized Float16).
function ppe_fill_sell32_kernel!(
    nbr_count::CuDeviceVector{Int32},
    slice_ptr::CuDeviceVector{Int32},
    nbr_j::CuDeviceVector{<:Union{UInt16, Int32}},
    nbr_w::CuDeviceVector{TW},
    inv_w_scale::T,
    free_surface::CuDeviceVector{UInt8},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    CellID,
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    neg2_vol0::T,
    open_cfg,
    per,
    flags::CuDeviceVector{Int32},
    ::Val{Partitioned},
    ::Val{SphClip},
) where {D, T, TP, TW, Partitioned, SphClip}
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Position)))
    i <= n_lim || return nothing
    @inbounds begin
        cnt_expected = nbr_count[i]
        cnt_expected > Int32(0) || return nothing
        s_idx = ((i - Int32(1)) >> Int32(5)) + Int32(1)
        lane = (i - Int32(1)) & Int32(31)
        base = slice_ptr[s_idx] + lane + Int32(1)
        use_dir = flags[FL_N_DIR] > Int32(0)
        xi = Position[i]
        grid = load_grid(gridarg)
        R = typeof(grid).parameters[2]
        fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
        H_p = TP(SimKernel.H)
        Hinv_p = TP(SimKernel.H⁻¹)
        inv_s = bin_scale(grid, Hinv_p)
        use_clip = SphClip && (D == 3) && (per === nothing)
        clip_δ = use_clip ? clip_overflow(gridarg, T) : zero(T)
        s = use_clip ? cell_size(grid, SimKernel.H) : zero(T)
        nx = grid.dims[1]
        ny = D == 3 ? grid.dims[2] : Int32(1)
        dz_lo = D == 3 ? Int32(-R) : Int32(0)
        dz_hi = D == 3 ? Int32(R) : Int32(0)
        k = Int32(0)
        nimg = _periodic_shift_count(per)
        for img in Int32(1):nimg
            ok, sh = _periodic_shift(xi, H_p, per, img)
            ok || continue
            xq = xi + sh
            if CellID !== nothing && img == Int32(1)
                c = CellID[i]
                rel = use_clip ? SVector{D, T}(xi - cell_anchor(global_coords(grid, c), s, TP)) : zero(SVector{D, T})
            else
                cg = cell_coords(xq, inv_s)
                c = linear_cell(grid, cg)
                rel = use_clip ? SVector{D, T}(xq - cell_anchor(cg, s, TP)) : zero(SVector{D, T})
            end
            rel_ok = use_clip ? _rel_finite(rel) : false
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
                        if !Partitioned
                            Int32(ParticleType[j]) == Int32(Fluid) || continue
                        end
                        if open_cfg !== nothing && _is_inlet_buffer(open_cfg, _group_at(GroupMarker, j))
                            continue
                        end
                        if use_dir && free_surface[j] != UInt8(0)
                            continue
                        end
                        xij = SVector{D, T}(xq - Position[j])
                        d2 = sum(abs2, xij)
                        (zero(T) < d2 < SimKernel.H²) || continue
                        w = _ppe_pair_weight(SimKernel, xij, d2, neg2_vol0)
                        idx = base + (k << Int32(5))
                        # Width is chosen for all particle indices, including
                        # nonpartitioned rows. Only the stored index is narrowed.
                        nbr_j[idx] = j % eltype(nbr_j)
                        nbr_w[idx] = TW === Float16 ? Float16(w * inv_w_scale) : TW(w)
                        k += Int32(1)
                    end
                end
            end
        end
    end
    return nothing
end

function ppe_apply_cached_kernel!(
    y::CuDeviceVector{T},
    x::CuDeviceVector{T},
    diag::CuDeviceVector{T},
    nbr_count::CuDeviceVector{Int32},
    slice_ptr::CuDeviceVector{Int32},
    nbr_j::CuDeviceVector{<:Union{UInt16, Int32}},
    nbr_w::CuDeviceVector{TW},
    w_scale::T,
    free_surface::CuDeviceVector{UInt8},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    CellID,
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    neg2_vol0::T,
    open_cfg,
    per,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    ::Val{Partitioned},
    ::Val{SphClip},
) where {D, T, TP, TW, Partitioned, SphClip}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Position)))
    i <= n_lim || return nothing
    @inbounds begin
        cnt = nbr_count[i]
        if cnt >= Int32(0)
            g_reg = T(scalars[SC_GAUGE])
            use_dir = flags[FL_N_DIR] > Int32(0)
            s_idx = ((i - Int32(1)) >> Int32(5)) + Int32(1)
            lane = (i - Int32(1)) & Int32(31)
            base = slice_ptr[s_idx] + lane + Int32(1)
            xi = x[i]
            acc_nbr = zero(T)
            if use_dir
                for k in Int32(0):(cnt - Int32(1))
                    idx = base + (k << Int32(5))
                    acc_nbr += T(nbr_w[idx]) * x[Int32(nbr_j[idx])]
                end
                y[i] = diag[i] * xi - (TW === Float16 ? w_scale * acc_nbr : acc_nbr)
            else
                for k in Int32(0):(cnt - Int32(1))
                    idx = base + (k << Int32(5))
                    acc_nbr += T(nbr_w[idx]) * (xi - x[Int32(nbr_j[idx])])
                end
                y[i] = (TW === Float16 ? w_scale * acc_nbr : acc_nbr) + g_reg * xi
            end
        else
            grid = load_grid(gridarg)
            use_dir = flags[FL_N_DIR] > Int32(0)
            g_reg = T(scalars[SC_GAUGE])
            y[i] = _ppe_apply_at(
                i, x, free_surface, Position, ParticleType, GroupMarker,
                CellStart, CellID, gridarg, SimKernel, neg2_vol0, g_reg, use_dir, open_cfg, per,
                Val(Partitioned), Val(SphClip),
            )
        end
    end
    return nothing
end

function ppe_apply_dot_cached_kernel!(
    y::CuDeviceVector{T},
    d_cur::CuDeviceVector{T},
    d_prev::CuDeviceVector{T},
    z::CuDeviceVector{T},
    diag::CuDeviceVector{T},
    nbr_count::CuDeviceVector{Int32},
    slice_ptr::CuDeviceVector{Int32},
    nbr_j::CuDeviceVector{<:Union{UInt16, Int32}},
    nbr_w::CuDeviceVector{TW},
    w_scale::T,
    free_surface::CuDeviceVector{UInt8},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    CellID,
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    neg2_vol0::T,
    open_cfg,
    per,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    ::Val{CurBank},
    ::Val{Partitioned},
    ::Val{SphClip},
) where {D, T, TP, TW, CurBank, Partitioned, SphClip}
    beta = zero(T)
    @inbounds begin
        flags[FL_STATUS] != Int32(0) && return nothing
        iters = flags[FL_ITERS]
        if iters == Int32(0)
            if scalars[SC_LAST_R2] <= scalars[SC_RTOL2] * scalars[SC_B2]
                if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                    flags[FL_STATUS] = Int32(1)
                end
                return nothing
            end
        else
            prev = _bank_prev(Val(CurBank))
            r2 = scalars[_bank_r2(Val(CurBank))]
            rz_new = scalars[_bank_rz(Val(CurBank))]
            rz_old = scalars[_bank_rz(prev)]
            if !_pcg_finite(r2) || r2 <= scalars[SC_RTOL2] * scalars[SC_B2]
                if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                    scalars[SC_LAST_R2] = r2
                    flags[FL_STATUS] = _pcg_finite(r2) ? Int32(1) : Int32(2)
                end
                return nothing
            end
            if !(rz_new > zero(T) && _pcg_finite(rz_new) && rz_old > zero(T) && _pcg_finite(rz_old))
                if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                    scalars[SC_LAST_R2] = r2
                    flags[FL_STATUS] = Int32(2)
                end
                return nothing
            end
            if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                scalars[SC_LAST_R2] = r2
            end
            beta = T(rz_new / rz_old)
        end
        if iters >= flags[FL_MAXITER]
            if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                flags[FL_STATUS] = Int32(4)
            end
            return nothing
        end
        if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
            nxt = _bank_next(Val(CurBank))
            scalars[_bank_dad(nxt)] = 0.0
            scalars[_bank_r2(nxt)]  = 0.0
            scalars[_bank_rz(nxt)]  = 0.0
        end
    end
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Position)))
    contrib = zero(T)
    if i <= n_lim
        @inbounds begin
            xi_val = z[i] + beta * d_prev[i]
            d_cur[i] = xi_val
            cnt = nbr_count[i]
            if cnt >= Int32(0)
                g_reg = T(scalars[SC_GAUGE])
                use_dir = flags[FL_N_DIR] > Int32(0)
                s_idx = ((i - Int32(1)) >> Int32(5)) + Int32(1)
                lane = (i - Int32(1)) & Int32(31)
                base = slice_ptr[s_idx] + lane + Int32(1)
                acc_nbr = zero(T)
                if use_dir
                    for k in Int32(0):(cnt - Int32(1))
                        idx = base + (k << Int32(5))
                        jj = Int32(nbr_j[idx])
                        acc_nbr += T(nbr_w[idx]) * (z[jj] + beta * d_prev[jj])
                    end
                    yi = diag[i] * xi_val - (TW === Float16 ? w_scale * acc_nbr : acc_nbr)
                else
                    for k in Int32(0):(cnt - Int32(1))
                        idx = base + (k << Int32(5))
                        jj = Int32(nbr_j[idx])
                        acc_nbr += T(nbr_w[idx]) * (xi_val - (z[jj] + beta * d_prev[jj]))
                    end
                    yi = (TW === Float16 ? w_scale * acc_nbr : acc_nbr) + g_reg * xi_val
                end
            elseif cnt == Int32(-2)
                yi = xi_val
            elseif cnt == Int32(-3)
                yi = zero(T)
            else
                bv = _BetaVec(z, d_prev, beta)
                use_dir = flags[FL_N_DIR] > Int32(0)
                g_reg = T(scalars[SC_GAUGE])
                grid = load_grid(gridarg)
                yi = _ppe_apply_at(
                    i, bv, free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                    gridarg, SimKernel, neg2_vol0, g_reg, use_dir, open_cfg, per,
                    Val(Partitioned), Val(SphClip), Val(true),
                )
            end
            y[i] = yi
            contrib = xi_val * yi
        end
    end
    blk_sum = _block_sum_T(contrib)
    if threadIdx().x == Int32(1) && blk_sum != zero(T)
        _red_add_pcg!(scalars, _bank_dad(Val(CurBank)), blk_sum)
    end
    return nothing
end

# -----------------------------------------------------------------------------
# 4b. Fused Zero-Allocation PCG Vector / Dot / Prepare / Mean-Shift Kernels
#     (always launched with strict IEEE math so finiteness checks are preserved)
# -----------------------------------------------------------------------------

function ppe_reset_state_kernel!(
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    rtol2::Float64,
    gauge::Float64,
    maxiter::Int32,
    step_f64 = nothing,
) where {T<:Union{Float32, Float64}}
    @inbounds begin
        scalars[SC_B2]      = 0.0
        scalars[SC_LAST_R2] = 0.0
        scalars[SC_RTOL2]   = step_f64 === nothing ? rtol2 : step_f64[1]
        scalars[SC_SUM]     = 0.0
        scalars[SC_GAUGE]   = gauge
        scalars[SC_B0_DAD]  = 0.0
        scalars[SC_B0_R2]   = 0.0
        scalars[SC_B0_RZ]   = 0.0
        scalars[SC_B1_DAD]  = 0.0
        scalars[SC_B1_R2]   = 0.0
        scalars[SC_B1_RZ]   = 0.0
        scalars[SC_B2_DAD]  = 0.0
        scalars[SC_B2_R2]   = 0.0
        scalars[SC_B2_RZ]   = 0.0
        flags[FL_STATUS]    = Int32(0)
        flags[FL_ITERS]     = Int32(0)
        flags[FL_MAXITER]   = maxiter
        flags[FL_N_DIR]     = Int32(0)
        flags[FL_N_FLUID]   = Int32(0)
        flags[FL_N_FS]      = Int32(0)
    end
    return nothing
end

# Runs over 1:n once before PCG: shifts b to zero-mean on closed Neumann domains,
# computes exact post-shift SC_B2 = ‖b‖², masks Pressure, precomputes inv_diag,
# and optionally assigns multigrid coarse cell IDs when `mg_coarse_id !== nothing`.
function ppe_prepare_kernel!(
    Pressure::CuDeviceVector{T},
    b::CuDeviceVector{T},
    diag::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    ParticleType::CuDeviceVector,
    GroupMarker,
    n_fluid_dev,
    open_cfg,
    gauge::T,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    mg_coarse_id = nothing,
    mg_meta_dev = nothing,
    Position = nothing,
    CellID = nothing,
    gridarg = nothing,
    Hinv_p = zero(T),
    coarse_diag_sum = nothing,
) where {T}
    i = _thread_id()
    n = Int32(length(Pressure))
    nf = _target_fluid_count(n_fluid_dev, n)
    @inbounds begin
        has_dir = flags[FL_N_DIR] > Int32(0)
        g_reg = has_dir ? zero(T) : gauge
        if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
            scalars[SC_GAUGE] = T(g_reg)
        end
        nfl = flags[FL_N_FLUID]
        b_mean = (!has_dir && nfl > Int32(0)) ? T(scalars[SC_SUM] / T(nfl)) : zero(T)
    end
    b2_contrib = zero(T)
    coarse_cell = Int32(0)
    active_diagonal = zero(T)
    if i <= n
        @inbounds begin
            if n_fluid_dev !== nothing && i > nf
                Pressure[i] = zero(T)
                b[i] = zero(T)
                diag[i] = one(T)
                inv_diag[i] = zero(T)
                free_surface[i] = UInt8(0)
            else
                pti = n_fluid_dev === nothing ? Int32(ParticleType[i]) : Int32(Fluid)
                grpi = _group_at(GroupMarker, i)
                is_int = _is_interior_fluid(open_cfg, pti, grpi)
                is_dir = has_dir && free_surface[i] != UInt8(0)
                if is_int && !is_dir
                    bi = has_dir ? b[i] : (b[i] - b_mean)
                    b[i] = bi
                    b2_contrib = bi * bi
                    di = diag[i] + g_reg
                    inv_diag[i] = inv(di)
                    if mg_coarse_id !== nothing
                        grid = load_grid(gridarg)
                        meta = mg_meta_dev[1]
                        ci_fine = CellID !== nothing ? CellID[i] : linear_cell(grid, cell_coords(Position[i], bin_scale(grid, Hinv_p)))
                        _, coarse_cell = _coarse_coords_and_id(grid, meta, ci_fine)
                        mg_coarse_id[i] = coarse_cell
                        active_diagonal = di
                    end
                else
                    Pressure[i] = zero(T)
                    b[i] = zero(T)
                    inv_diag[i] = zero(T)
                    if mg_coarse_id !== nothing
                        mg_coarse_id[i] = Int32(0)
                    end
                end
            end
        end
    end
    if coarse_diag_sum !== nothing
        _warp_add_coarse!(coarse_diag_sum, coarse_cell, active_diagonal)
    end
    blk_b2 = _block_sum_T(b2_contrib)
    if threadIdx().x == Int32(1) && blk_b2 != zero(T)
        _red_add_pcg!(scalars, SC_B2, blk_b2)
    end
    return nothing
end

function ppe_load_rhs_override_kernel!(
    b::CuDeviceVector{T},
    diag::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    rhs::CuDeviceVector{TR},
    diag_src::CuDeviceVector{TD},
    free_surface_src::CuDeviceVector{UInt8},
    flags_src::CuDeviceVector{Int32},
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
) where {T<:Union{Float32, Float64}, TR<:Union{Float32, Float64}, TD<:Union{Float32, Float64}}
    i = _thread_id()
    n = Int32(length(b))
    if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
        @inbounds begin
            flags[FL_N_DIR] = flags_src[FL_N_DIR]
            flags[FL_N_FLUID] = flags_src[FL_N_FLUID]
            flags[FL_N_FS] = flags_src[FL_N_FS]
        end
    end
    contrib = zero(T)
    if i <= n
        @inbounds begin
            bi = T(rhs[i])
            b[i] = bi
            diag[i] = T(diag_src[i])
            free_surface[i] = free_surface_src[i]
            contrib = bi
        end
    end
    block_sum = _block_sum_T(contrib)
    if threadIdx().x == Int32(1) && block_sum != zero(T)
        _red_add_pcg!(scalars, SC_SUM, block_sum)
    end
    return nothing
end

function ppe_add_correction_kernel!(
    Pressure::CuDeviceVector{Float64},
    correction::CuDeviceVector{Float32},
    n_fluid_dev,
)
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Pressure)))
    i <= n_lim || return nothing
    @inbounds Pressure[i] += Float64(correction[i])
    return nothing
end

function ppe_zero_last_r2_kernel!(scalars::CuDeviceVector{Float64})
    @inbounds scalars[SC_LAST_R2] = 0.0
    return nothing
end

function ppe_true_residual_dot_kernel!(
    r::CuDeviceVector{T},
    b::CuDeviceVector{T},
    Ad::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    n_fluid_dev,
    scalars::CuDeviceVector{T},
) where {T<:Union{Float32, Float64}}
    i = _thread_id()
    n = Int32(length(r))
    n_lim = _target_fluid_count(n_fluid_dev, n)
    contrib = zero(T)
    if i <= n_lim
        @inbounds begin
            ri = free_surface[i] == UInt8(0) ? (b[i] - Ad[i]) : zero(T)
            r[i] = ri
            contrib = ri * ri
        end
    elseif i <= n
        @inbounds r[i] = zero(T)
    end
    block_sum = _block_sum_T(contrib)
    if threadIdx().x == Int32(1) && block_sum != zero(T)
        _red_add_pcg!(scalars, SC_LAST_R2, block_sum)
    end
    return nothing
end

# Jacobi PCG init: checks b2 == 0, else r = b - Ad (or r = b if ZeroAd), z = inv_diag * r, d = z,
# and accumulates SC_LAST_R2 = ‖r‖² and SC_B0_RZ = ⟨r, z⟩.
function pcg_init_rz_kernel!(
    Pressure::CuDeviceVector{T},
    b::CuDeviceVector{T},
    Ad::CuDeviceVector{T},
    r::CuDeviceVector{T},
    z::CuDeviceVector{T},
    d::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    n_fluid_dev,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    ::Val{ZeroAd} = Val(false),
) where {T, ZeroAd}
    @inbounds b2 = scalars[SC_B2]
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Pressure)))
    if !(b2 > zero(T) && _pcg_finite(b2))
        if i <= n_lim
            @inbounds Pressure[i] = zero(T)
        end
        if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
            flags[FL_STATUS] = Int32(3)
        end
        return nothing
    end
    r2_c = zero(T)
    rz_c = zero(T)
    if i <= n_lim
        @inbounds begin
            ri = ZeroAd ? b[i] : (b[i] - Ad[i])
            zi = ri * inv_diag[i]
            r[i] = ri
            z[i] = zi
            d[i] = zi
            r2_c = ri * ri
            rz_c = ri * zi
        end
    end
    s_r2, s_rz = _block_sum_2T(r2_c, rz_c)
    if threadIdx().x == Int32(1)
        s_r2 != zero(T) && _red_add_pcg!(scalars, SC_LAST_R2, s_r2)
        s_rz != zero(T) && _red_add_pcg!(scalars, SC_B0_RZ, s_rz)
    end
    return nothing
end

# Non-Jacobi PCG init (Mode 1 = :chebyshev step 0, Mode 2 = :multigrid restriction,
# Mode 3 = :multigrid V-cycle damped Jacobi pre-smooth z = ω * inv_diag * r)
function pcg_init_r_kernel!(
    Pressure::CuDeviceVector{T},
    b::CuDeviceVector{T},
    Ad::CuDeviceVector{T},
    r::CuDeviceVector{T},
    z::CuDeviceVector{T},
    cheb_aux,
    inv_diag::CuDeviceVector{T},
    coarse_id,
    r_c,
    inv_theta::T,
    n_fluid_dev,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    ::Val{Mode},
    ::Val{ZeroAd} = Val(false),
) where {T, Mode, ZeroAd}
    @inbounds b2 = scalars[SC_B2]
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Pressure)))
    if !(b2 > zero(T) && _pcg_finite(b2))
        if i <= n_lim
            @inbounds Pressure[i] = zero(T)
        end
        if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
            flags[FL_STATUS] = Int32(3)
        end
        return nothing
    end
    r2_c = zero(T)
    ri_val = zero(T)
    ci_val = Int32(0)
    if i <= n_lim
        @inbounds begin
            ri = ZeroAd ? b[i] : (b[i] - Ad[i])
            r[i] = ri
            ri_val = ri
            r2_c = ri * ri
            if Mode == 1
                z1 = inv_theta * inv_diag[i] * ri
                z[i] = z1
                cheb_aux[i] = z1
            elseif Mode == 2
                ci_val = coarse_id[i]
            elseif Mode == 3
                z[i] = inv_theta * inv_diag[i] * ri
            end
        end
    end
    if Mode == 2
        _warp_add_coarse!(r_c, ci_val, ri_val)
    end
    s_r2 = _block_sum_T(r2_c)
    if threadIdx().x == Int32(1) && s_r2 != zero(T)
        _red_add_pcg!(scalars, SC_LAST_R2, s_r2)
    end
    return nothing
end

# Fused Jacobi PCG update: p += α d, r -= α Ad, z = inv_diag * r,
# and simultaneous reduction of bank[nxt].r2 and bank[nxt].rz.
function pcg_update_pr_z_kernel!(
    Pressure::CuDeviceVector{T},
    r::CuDeviceVector{T},
    z::CuDeviceVector{T},
    d::CuDeviceVector{T},
    Ad::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    n_fluid_dev,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    ::Val{CurBank},
) where {T, CurBank}
    @inbounds begin
        flags[FL_STATUS] != Int32(0) && return nothing
        dAd = scalars[_bank_dad(Val(CurBank))]
        rz_old = scalars[_bank_rz(Val(CurBank))]
        if !(dAd > zero(T) && _pcg_finite(dAd) && rz_old > zero(T) && _pcg_finite(rz_old))
            if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                flags[FL_STATUS] = Int32(2)
            end
            return nothing
        end
        if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
            flags[FL_ITERS] += Int32(1)
        end
    end
    α = T(rz_old / dAd)
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Pressure)))
    r2_c = zero(T)
    rz_c = zero(T)
    if i <= n_lim
        @inbounds begin
            Pressure[i] += α * d[i]
            rn = r[i] - α * Ad[i]
            r[i] = rn
            zn = rn * inv_diag[i]
            z[i] = zn
            r2_c = rn * rn
            rz_c = rn * zn
        end
    end
    s_r2, s_rz = _block_sum_2T(r2_c, rz_c)
    if threadIdx().x == Int32(1)
        nxt = _bank_next(Val(CurBank))
        s_r2 != zero(T) && _red_add_pcg!(scalars, _bank_r2(nxt), s_r2)
        s_rz != zero(T) && _red_add_pcg!(scalars, _bank_rz(nxt), s_rz)
    end
    return nothing
end

# Fused non-Jacobi PCG update: p += α d, r -= α Ad, bank[nxt].r2,
# plus Chebyshev step 0 (Mode=1) OR warp-aggregated coarse restriction (Mode=2).
function pcg_update_pr_only_kernel!(
    Pressure::CuDeviceVector{T},
    r::CuDeviceVector{T},
    z::CuDeviceVector{T},
    cheb_aux,
    d::CuDeviceVector{T},
    Ad::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    coarse_id,
    r_c,
    inv_theta::T,
    n_fluid_dev,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    ::Val{CurBank},
    ::Val{Mode},
) where {T, CurBank, Mode}
    @inbounds begin
        flags[FL_STATUS] != Int32(0) && return nothing
        dAd = scalars[_bank_dad(Val(CurBank))]
        rz_old = scalars[_bank_rz(Val(CurBank))]
        if !(dAd > zero(T) && _pcg_finite(dAd) && rz_old > zero(T) && _pcg_finite(rz_old))
            if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                flags[FL_STATUS] = Int32(2)
            end
            return nothing
        end
        if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
            flags[FL_ITERS] += Int32(1)
        end
    end
    α = T(rz_old / dAd)
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Pressure)))
    r2_c = zero(T)
    rn_val = zero(T)
    ci_val = Int32(0)
    if i <= n_lim
        @inbounds begin
            Pressure[i] += α * d[i]
            rn = r[i] - α * Ad[i]
            r[i] = rn
            rn_val = rn
            r2_c = rn * rn
            if Mode == 1
                z1 = inv_theta * inv_diag[i] * rn
                z[i] = z1
                cheb_aux[i] = z1
            elseif Mode == 2
                ci_val = coarse_id[i]
            elseif Mode == 3
                z[i] = inv_theta * inv_diag[i] * rn
            end
        end
    end
    if Mode == 2
        _warp_add_coarse!(r_c, ci_val, rn_val)
    end
    s_r2 = _block_sum_T(r2_c)
    if threadIdx().x == Int32(1) && s_r2 != zero(T)
        _red_add_pcg!(scalars, _bank_r2(_bank_next(Val(CurBank))), s_r2)
    end
    return nothing
end

# The residual reduction is complete only after the pressure update kernel.
# A converged step needs neither a new preconditioned residual nor a direction.
function pcg_check_residual_kernel!(scalars, flags, bank)
    @inbounds begin
        flags[FL_STATUS] == Int32(0) || return nothing
        r2 = scalars[_bank_r2(bank)]
        if !_pcg_finite(r2) || r2 <= scalars[SC_RTOL2] * scalars[SC_B2]
            scalars[SC_LAST_R2] = r2
            flags[FL_STATUS] = _pcg_finite(r2) ? Int32(1) : Int32(2)
        end
    end
    return nothing
end

# SPD Chebyshev polynomial preconditioner inner step (reusing Ad as A*z scratch)
function cheb_step_kernel!(
    z::CuDeviceVector{T},
    cheb_aux::CuDeviceVector{T},
    r::CuDeviceVector{T},
    Az::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    γ::T,
    ω::T,
    n_fluid_dev,
    flags::CuDeviceVector{Int32},
) where {T}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(z)))
    i <= n_lim || return nothing
    @inbounds begin
        pk = γ * cheb_aux[i] + ω * inv_diag[i] * (r[i] - Az[i])
        cheb_aux[i] = pk
        z[i] += pk
    end
    return nothing
end

function cheb_step_final_dot_kernel!(
    z::CuDeviceVector{T},
    d::CuDeviceVector{T},
    cheb_aux::CuDeviceVector{T},
    r::CuDeviceVector{T},
    Az::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    γ::T,
    ω::T,
    n_fluid_dev,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    ::Val{TargetBank},
    ::Val{InitD},
) where {T, TargetBank, InitD}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(z)))
    rz_c = zero(T)
    if i <= n_lim
        @inbounds begin
            ri = r[i]
            pk = γ * cheb_aux[i] + ω * inv_diag[i] * (ri - Az[i])
            zi = z[i] + pk
            z[i] = zi
            if InitD
                d[i] = zi
            end
            rz_c = ri * zi
        end
    end
    s_rz = _block_sum_T(rz_c)
    if threadIdx().x == Int32(1) && s_rz != zero(T)
        _red_add_pcg!(scalars, _bank_rz(Val(TargetBank)), s_rz)
    end
    return nothing
end

# Fused PCG convergence check + search direction update: d = z + β d
function pcg_update_d_kernel!(
    d::CuDeviceVector{T},
    z::CuDeviceVector{T},
    n_fluid_dev,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    ::Val{CurBank},
) where {T, CurBank}
    @inbounds begin
        flags[FL_STATUS] != Int32(0) && return nothing
        nxt = Val(1 - CurBank)
        r2 = scalars[_bank_r2(nxt)]
        rz_new = scalars[_bank_rz(nxt)]
        rz_old = scalars[_bank_rz(Val(CurBank))]
        b2 = scalars[SC_B2]
        rtol2 = scalars[SC_RTOL2]
        if !_pcg_finite(r2) || r2 <= rtol2 * b2
            if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                scalars[SC_LAST_R2] = r2
                flags[FL_STATUS] = _pcg_finite(r2) ? Int32(1) : Int32(2)
            end
            return nothing
        end
        if !(rz_new > zero(T) && _pcg_finite(rz_new) && rz_old > zero(T) && _pcg_finite(rz_old))
            if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
                scalars[SC_LAST_R2] = r2
                flags[FL_STATUS] = Int32(2)
            end
            return nothing
        end
        if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
            scalars[SC_LAST_R2] = r2
        end
    end
    β = T(rz_new / rz_old)
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(d)))
    i <= n_lim || return nothing
    @inbounds d[i] = z[i] + β * d[i]
    return nothing
end

# Zero-sync closed-Neumann pressure mean removal (replaces allocating sum/broadcast)
@inline function _ppe_pipeline_finished(flags::CuDeviceVector{Int32})
    @inbounds begin
        return flags[FL_STATUS] != Int32(0) || flags[FL_ITERS] >= flags[FL_MAXITER]
    end
end

@inline function _ppe_pipeline_needs_mean_shift(flags::CuDeviceVector{Int32})
    @inbounds begin
        status = flags[FL_STATUS]
        return _ppe_pipeline_finished(flags) &&
               status != Int32(3) && flags[FL_N_DIR] == Int32(0)
    end
end

function ppe_sum_fluid_kernel!(
    Pressure::CuDeviceVector{T},
    ParticleType::CuDeviceVector,
    GroupMarker,
    n_fluid_dev,
    open_cfg,
    scalars::CuDeviceVector{T},
    flags = nothing,
    guarded::Bool = false,
) where {T}
    if guarded
        flags === nothing && return nothing
        _ppe_pipeline_needs_mean_shift(flags) || return nothing
    end
    if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
        # Note: SC_SUM was zeroed before launch by caller or ppe_zero_sum_kernel!
    end
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Pressure)))
    contrib = zero(T)
    if i <= n_lim
        @inbounds begin
            pti = n_fluid_dev === nothing ? Int32(ParticleType[i]) : Int32(Fluid)
            grpi = _group_at(GroupMarker, i)
            if _is_interior_fluid(open_cfg, pti, grpi)
                contrib = Pressure[i]
            end
        end
    end
    s = _block_sum_T(contrib)
    if threadIdx().x == Int32(1) && s != zero(T)
        _red_add_pcg!(scalars, SC_SUM, s)
    end
    return nothing
end

function ppe_zero_sum_kernel!(
    scalars::CuDeviceVector{T},
    flags = nothing,
    guarded::Bool = false,
) where {T<:Union{Float32, Float64}}
    if guarded
        flags === nothing && return nothing
        _ppe_pipeline_needs_mean_shift(flags) || return nothing
    end
    @inbounds scalars[SC_SUM] = zero(T)
    return nothing
end

function ppe_subtract_mean_kernel!(
    Pressure::CuDeviceVector{T},
    ParticleType::CuDeviceVector,
    GroupMarker,
    n_fluid_dev,
    open_cfg,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    guarded::Bool = false,
) where {T}
    if guarded
        _ppe_pipeline_needs_mean_shift(flags) || return nothing
    end
    @inbounds nfl = flags[FL_N_FLUID]
    nfl > Int32(0) || return nothing
    @inbounds p_mean = T(scalars[SC_SUM] / T(nfl))
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Pressure)))
    i <= n_lim || return nothing
    @inbounds begin
        pti = n_fluid_dev === nothing ? Int32(ParticleType[i]) : Int32(Fluid)
        grpi = _group_at(GroupMarker, i)
        if _is_interior_fluid(open_cfg, pti, grpi)
            Pressure[i] -= p_mean
        else
            Pressure[i] = zero(T)
        end
    end
    return nothing
end

# -----------------------------------------------------------------------------
# 4c. Matrix-Free 2-Level Cell-Grid Exact Galerkin Multigrid Preconditioner
#     A_c = Pᵀ A P on coarsened GPUCellGrid (exact 3^D stencil, SPD coarse Cheb)
# -----------------------------------------------------------------------------

function mg_zero_matrix_kernel!(
    diag::CuDeviceVector{T},
    off::CuDeviceVector{T},
    r_c::CuDeviceVector{T},
    meta_dev::CuDeviceVector{CoarseGridMeta{D}},
    off_stride::Int32,
    dirty = nothing,
    coarse_diag_sum = nothing,
) where {D, T}
    c = _thread_id()
    nc = @inbounds meta_dev[1].ncoarse
    c <= nc || return nothing
    nst = D == 2 ? Int32(8) : Int32(26)
    @inbounds begin
        r_c[c] = zero(T)
        coarse_diag_sum === nothing || (coarse_diag_sum[c] = zero(T))
        dirty !== nothing && !dirty[c] && return nothing
        diag[c] = zero(T)
        for s in Int32(1):nst
            off[(s - Int32(1)) * off_stride + c] = zero(T)
        end
    end
    return nothing
end

function mg_zero_rc_kernel!(
    r_c::CuDeviceVector{T},
    meta_dev::CuDeviceVector{CoarseGridMeta{D}},
    flags::CuDeviceVector{Int32},
    coarse_diag_sum = nothing,
) where {D, T}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    c = _thread_id()
    nc = @inbounds meta_dev[1].ncoarse
    c <= nc || return nothing
    @inbounds begin
        r_c[c] = zero(T)
        coarse_diag_sum === nothing || (coarse_diag_sum[c] = zero(T))
    end
    return nothing
end

# Pre-pass assigning every active fluid particle's coarse cell ID (0 = Dirichlet
# or non-interior) so `ppe_coarse_assemble_kernel!` can skip same-coarse-cell
# pairs (`Cj == Ci`) BEFORE loading `Position[j]` or computing `sqrt`/kernel weights.
function mg_assign_coarse_id_kernel!(
    coarse_id::CuDeviceVector{Int32},
    meta_dev::CuDeviceVector{CoarseGridMeta{D}},
    free_surface::CuDeviceVector{UInt8},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellID,
    n_fluid_dev,
    gridarg,
    Hinv_p::TP,
    open_cfg,
    flags::CuDeviceVector{Int32},
    ::Val{Partitioned},
) where {D, TP, Partitioned}
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Position)))
    i <= n_lim || return nothing
    @inbounds begin
        use_dir = flags[FL_N_DIR] > Int32(0)
        if use_dir && free_surface[i] != UInt8(0)
            coarse_id[i] = Int32(0)
            return nothing
        end
        pti = Partitioned ? Int32(Fluid) : Int32(ParticleType[i])
        grpi = _group_at(GroupMarker, i)
        if !_is_interior_fluid(open_cfg, pti, grpi)
            coarse_id[i] = Int32(0)
            return nothing
        end
        grid = load_grid(gridarg)
        meta = meta_dev[1]
        ci_fine = CellID !== nothing ? CellID[i] : linear_cell(grid, cell_coords(Position[i], bin_scale(grid, Hinv_p)))
        _, Ci = _coarse_coords_and_id(grid, meta, ci_fine)
        coarse_id[i] = Ci
    end
    return nothing
end

function ppe_coarse_assemble_kernel!(
    coarse_id::CuDeviceVector{Int32},
    coarse_diag::CuDeviceVector{T},
    coarse_off::CuDeviceVector{T},
    meta_dev::CuDeviceVector{CoarseGridMeta{D}},
    off_stride::Int32,
    free_surface::CuDeviceVector{UInt8},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    CellID,
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    neg2_vol0::T,
    open_cfg,
    per,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    ::Val{Partitioned},
    ::Val{SphClip},
    dirty = nothing,
) where {D, T, TP, Partitioned, SphClip}
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Position)))
    i <= n_lim || return nothing
    @inbounds begin
        Ci = coarse_id[i]
        Ci > Int32(0) || return nothing
        dirty !== nothing && !dirty[Ci] && return nothing
        use_dir = flags[FL_N_DIR] > Int32(0)
        grid = load_grid(gridarg)
        meta = meta_dev[1]
        R = typeof(grid).parameters[2]
        xi = Position[i]
        Hinv_p = TP(SimKernel.H⁻¹)
        inv_s = bin_scale(grid, Hinv_p)
        use_clip = SphClip && (D == 3) && (per === nothing)
        clip_δ = use_clip ? clip_overflow(gridarg, T) : zero(T)
        s = use_clip ? cell_size(grid, SimKernel.H) : zero(T)
        if CellID !== nothing
            ci_fine = CellID[i]
            rel = use_clip ? SVector{D, T}(xi - cell_anchor(global_coords(grid, ci_fine), s, TP)) : zero(SVector{D, T})
        else
            cgi = cell_coords(xi, inv_s)
            ci_fine = linear_cell(grid, cgi)
            rel = use_clip ? SVector{D, T}(xi - cell_anchor(cgi, s, TP)) : zero(SVector{D, T})
        end
        rel_ok = use_clip ? _rel_finite(rel) : false
        ccoord_i = _coarse_coords_from_id(meta, Ci)

        fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
        nx = grid.dims[1]
        ny = D == 3 ? grid.dims[2] : Int32(1)
        dz_lo = D == 3 ? Int32(-R) : Int32(0)
        dz_hi = D == 3 ? Int32(R) : Int32(0)
        g_reg = T(scalars[SC_GAUGE])
        d_loc = g_reg
        last_slot = Int32(0)
        last_w = zero(T)

        # Include periodic image pairs (img = 1:nimg) and wrap coarse deltas across
        # periodic seams (including transverse shift for PeriodicBoundary) so the
        # coarse Galerkin operator A_c = Pᵀ A P remains exact SPD and couples smooth
        # modes across the periodic boundary. Same-coarse-cell pairs (Cj == Ci) cancel
        # identically in Pᵀ A P and are skipped before loading Position[j].
        H_p = TP(SimKernel.H)
        nimg = _periodic_shift_count(per)
        for img in Int32(1):nimg
            ok, sh = _periodic_shift(xi, H_p, per, img)
            ok || continue
            xq = xi + sh
            if img == Int32(1)
                ci_q = ci_fine
                rel_q = rel
                rel_q_ok = rel_ok
            else
                cg_q = cell_coords(xq, inv_s)
                ci_q = linear_cell(grid, cg_q)
                rel_q = zero(SVector{D, T})
                rel_q_ok = false
            end
            for dz in dz_lo:dz_hi
                r_z², ok_dz = use_clip ? _ppe_sph_clip_dz_r2(rel_q, rel_q_ok, s, SimKernel, dz, clip_δ) : (zero(T), false)
                zoff = dz * ny
                for dy in Int32(-R):Int32(R)
                    rowoff = (dy + zoff) * nx
                    if use_clip
                        dx_lo, dx_hi = _ppe_sph_clip_row_xbounds(grid, rel_q, rel_q_ok, s, SimKernel, dy, r_z², ok_dz, clip_δ)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, ci_q + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = row_range(grid, CellStart, ci_q, rowoff)
                    end
                    Partitioned || (jlo = max(jlo, fz_start))
                    for j in jlo:jhi
                        Cj = coarse_id[j]
                        Cj == Ci && continue
                        if Cj == Int32(0)
                            (use_dir && free_surface[j] != UInt8(0)) || continue
                            if !Partitioned
                                Int32(ParticleType[j]) == Int32(Fluid) || continue
                            end
                            if open_cfg !== nothing && _is_inlet_buffer(open_cfg, _group_at(GroupMarker, j))
                                continue
                            end
                            xij = SVector{D, T}(xq - Position[j])
                            d2 = sum(abs2, xij)
                            (zero(T) < d2 < SimKernel.H²) || continue
                            d_loc += _ppe_pair_weight(SimKernel, xij, d2, neg2_vol0)
                        else
                            xij = SVector{D, T}(xq - Position[j])
                            d2 = sum(abs2, xij)
                            (zero(T) < d2 < SimKernel.H²) || continue
                            w = _ppe_pair_weight(SimKernel, xij, d2, neg2_vol0)
                            ccoord_j = _coarse_coords_from_id(meta, Cj)
                            if D == 2
                                dcx = ccoord_j[1] - ccoord_i[1]
                                dcy = ccoord_j[2] - ccoord_i[2]
                                if meta.periodic[1]
                                    m1 = meta.dims[1] - Int32(1)
                                    if dcx == m1
                                        dcx = Int32(-1)
                                        dcy += meta.seam_shift[2]
                                    elseif dcx == -m1
                                        dcx = Int32(1)
                                        dcy -= meta.seam_shift[2]
                                    end
                                end
                                if meta.periodic[2]
                                    m2 = meta.dims[2] - Int32(1)
                                    if dcy == m2
                                        dcy = Int32(-1)
                                        dcx += meta.seam_shift[1]
                                    elseif dcy == -m2
                                        dcy = Int32(1)
                                        dcx -= meta.seam_shift[1]
                                    end
                                end
                                if abs(dcx) <= Int32(1) && abs(dcy) <= Int32(1)
                                    d_loc += w
                                    slot = _coarse_slot(dcx, dcy)
                                    if slot == last_slot
                                        last_w += w
                                    else
                                        if last_slot != Int32(0)
                                            _mg_atomic_add!(coarse_off, (last_slot - Int32(1)) * off_stride + Ci, last_w)
                                        end
                                        last_slot = slot
                                        last_w = w
                                    end
                                end
                            else
                                dcx = ccoord_j[1] - ccoord_i[1]
                                dcy = ccoord_j[2] - ccoord_i[2]
                                dcz = ccoord_j[3] - ccoord_i[3]
                                if meta.periodic[1]
                                    m1 = meta.dims[1] - Int32(1)
                                    if dcx == m1
                                        dcx = Int32(-1)
                                        dcy += meta.seam_shift[2]
                                        dcz += meta.seam_shift[3]
                                    elseif dcx == -m1
                                        dcx = Int32(1)
                                        dcy -= meta.seam_shift[2]
                                        dcz -= meta.seam_shift[3]
                                    end
                                end
                                if meta.periodic[2]
                                    m2 = meta.dims[2] - Int32(1)
                                    if dcy == m2
                                        dcy = Int32(-1)
                                        dcx += meta.seam_shift[1]
                                        dcz += meta.seam_shift[3]
                                    elseif dcy == -m2
                                        dcy = Int32(1)
                                        dcx -= meta.seam_shift[1]
                                        dcz -= meta.seam_shift[3]
                                    end
                                end
                                if meta.periodic[3]
                                    m3 = meta.dims[3] - Int32(1)
                                    if dcz == m3
                                        dcz = Int32(-1)
                                        dcx += meta.seam_shift[1]
                                        dcy += meta.seam_shift[2]
                                    elseif dcz == -m3
                                        dcz = Int32(1)
                                        dcx -= meta.seam_shift[1]
                                        dcy -= meta.seam_shift[2]
                                    end
                                end
                                if abs(dcx) <= Int32(1) && abs(dcy) <= Int32(1) && abs(dcz) <= Int32(1)
                                    d_loc += w
                                    slot = _coarse_slot(dcx, dcy, dcz)
                                    if slot == last_slot
                                        last_w += w
                                    else
                                        if last_slot != Int32(0)
                                            _mg_atomic_add!(coarse_off, (last_slot - Int32(1)) * off_stride + Ci, last_w)
                                        end
                                        last_slot = slot
                                        last_w = w
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        if last_slot != Int32(0)
            _mg_atomic_add!(coarse_off, (last_slot - Int32(1)) * off_stride + Ci, last_w)
        end
        if d_loc > zero(T)
            _mg_atomic_add!(coarse_diag, Ci, d_loc)
        end
    end
    return nothing
end

function mg_coarse_finalize_kernel!(
    inv_diag_c::CuDeviceVector{T},
    r_c::CuDeviceVector{T},
    u_c::CuDeviceVector{T},
    diag_c::CuDeviceVector{T},
    meta_dev::CuDeviceVector{CoarseGridMeta{D}},
) where {D, T}
    c = _thread_id()
    nc = @inbounds meta_dev[1].ncoarse
    c <= nc || return nothing
    @inbounds begin
        d = diag_c[c]
        inv_diag_c[c] = d > T(1e-12) ? inv(d) : zero(T)
        r_c[c] = zero(T)
        u_c[c] = zero(T)
    end
    return nothing
end

@inline function _coarse_neighbor_id(meta::CoarseGridMeta{2}, cx::Int32, cy::Int32, dx::Int32, dy::Int32)
    nx, ny = meta.dims[1], meta.dims[2]
    nx_c = cx + dx
    ny_c = cy + dy
    if nx_c < Int32(0)
        meta.periodic[1] || return Int32(0)
        nx_c = nx - Int32(1)
        ny_c -= meta.seam_shift[2]
    elseif nx_c >= nx
        meta.periodic[1] || return Int32(0)
        nx_c = Int32(0)
        ny_c += meta.seam_shift[2]
    end
    if ny_c < Int32(0)
        meta.periodic[2] || return Int32(0)
        ny_c = ny - Int32(1)
        nx_c -= meta.seam_shift[1]
        (Int32(0) <= nx_c < nx) || return Int32(0)
    elseif ny_c >= ny
        meta.periodic[2] || return Int32(0)
        ny_c = Int32(0)
        nx_c += meta.seam_shift[1]
        (Int32(0) <= nx_c < nx) || return Int32(0)
    end
    return Int32(1) + nx_c + ny_c * nx
end

@inline function _coarse_neighbor_id(meta::CoarseGridMeta{3}, cx::Int32, cy::Int32, cz::Int32, dx::Int32, dy::Int32, dz::Int32)
    nx, ny, nz = meta.dims[1], meta.dims[2], meta.dims[3]
    nx_c = cx + dx
    ny_c = cy + dy
    nz_c = cz + dz
    if nx_c < Int32(0)
        meta.periodic[1] || return Int32(0)
        nx_c = nx - Int32(1)
        ny_c -= meta.seam_shift[2]
        nz_c -= meta.seam_shift[3]
    elseif nx_c >= nx
        meta.periodic[1] || return Int32(0)
        nx_c = Int32(0)
        ny_c += meta.seam_shift[2]
        nz_c += meta.seam_shift[3]
    end
    if ny_c < Int32(0)
        meta.periodic[2] || return Int32(0)
        ny_c = ny - Int32(1)
        nx_c -= meta.seam_shift[1]
        nz_c -= meta.seam_shift[3]
        (Int32(0) <= nx_c < nx) || return Int32(0)
    elseif ny_c >= ny
        meta.periodic[2] || return Int32(0)
        ny_c = Int32(0)
        nx_c += meta.seam_shift[1]
        nz_c += meta.seam_shift[3]
        (Int32(0) <= nx_c < nx) || return Int32(0)
    end
    if nz_c < Int32(0)
        meta.periodic[3] || return Int32(0)
        nz_c = nz - Int32(1)
        nx_c -= meta.seam_shift[1]
        ny_c -= meta.seam_shift[2]
        (Int32(0) <= nx_c < nx && Int32(0) <= ny_c < ny) || return Int32(0)
    elseif nz_c >= nz
        meta.periodic[3] || return Int32(0)
        nz_c = Int32(0)
        nx_c += meta.seam_shift[1]
        ny_c += meta.seam_shift[2]
        (Int32(0) <= nx_c < nx && Int32(0) <= ny_c < ny) || return Int32(0)
    end
    return Int32(1) + nx_c + (ny_c + nz_c * ny) * nx
end

# Assembly leaves every out-of-domain slot zero on a nonperiodic grid.
# Use linear stencil offsets even on edge cells; clamp only to keep reads in bounds.
@inline function _coarse_apply_linear(u, c, meta::CoarseGridMeta{D}, diag_c, off_c, off_stride) where {D}
    nx, ny = meta.dims[1], meta.dims[2]
    @inbounds begin
        acc = diag_c[c] * u[c]
        radius_z = D == 2 ? Int32(0) : Int32(1)
        for dz in -radius_z:radius_z
            for dy in Int32(-1):Int32(1), dx in Int32(-1):Int32(1)
                (dx == 0 && dy == 0 && dz == 0) && continue
                nb = clamp(c + dx + nx * (dy + ny * dz), Int32(1), meta.ncoarse)
                slot = D == 2 ? _coarse_slot(dx, dy) : _coarse_slot(dx, dy, dz)
                acc -= off_c[(slot - Int32(1)) * off_stride + c] * u[nb]
            end
        end
        return acc
    end
end

@inline function _coarse_apply_at(
    u, c::Int32, meta::CoarseGridMeta{2}, diag_c, off_c, off_stride::Int32, ::Val{2},
)
    !any(meta.periodic) && return _coarse_apply_linear(u, c, meta, diag_c, off_c, off_stride)
    @inbounds begin
        nx, ny = meta.dims[1], meta.dims[2]
        cx, cy = _coarse_coords_from_id(meta, c)
        acc = diag_c[c] * u[c]
        if all(iszero, meta.seam_shift)
            # Wrap each axis once, then reuse the four offsets at all corners.
            left = cx == 0 ? (meta.periodic[1] ? nx - Int32(1) : Int32(0)) : Int32(-1)
            right = cx == nx - Int32(1) ? (meta.periodic[1] ? Int32(1) - nx : Int32(0)) : Int32(1)
            down = cy == 0 ? (meta.periodic[2] ? meta.ncoarse - nx : Int32(0)) : -nx
            up = cy == ny - Int32(1) ? (meta.periodic[2] ? nx - meta.ncoarse : Int32(0)) : nx
            acc -= off_c[Int32(0) * off_stride + c] * u[c + down + left]
            acc -= off_c[Int32(1) * off_stride + c] * u[c + down]
            acc -= off_c[Int32(2) * off_stride + c] * u[c + down + right]
            acc -= off_c[Int32(3) * off_stride + c] * u[c + left]
            acc -= off_c[Int32(4) * off_stride + c] * u[c + right]
            acc -= off_c[Int32(5) * off_stride + c] * u[c + up + left]
            acc -= off_c[Int32(6) * off_stride + c] * u[c + up]
            acc -= off_c[Int32(7) * off_stride + c] * u[c + up + right]
            return acc
        end
        for dy in Int32(-1):Int32(1)
            for dx in Int32(-1):Int32(1)
                (dx == Int32(0) && dy == Int32(0)) && continue
                nb = _coarse_neighbor_id(meta, cx, cy, dx, dy)
                nb > Int32(0) || continue
                slot = _coarse_slot(dx, dy)
                acc -= off_c[(slot - Int32(1)) * off_stride + c] * u[nb]
            end
        end
        return acc
    end
end

@inline function _coarse_apply_at(
    u, c::Int32, meta::CoarseGridMeta{3}, diag_c, off_c, off_stride::Int32, ::Val{3},
)
    !any(meta.periodic) && return _coarse_apply_linear(u, c, meta, diag_c, off_c, off_stride)
    @inbounds begin
        cx, cy, cz = _coarse_coords_from_id(meta, c)
        acc = diag_c[c] * u[c]
        for dz in Int32(-1):Int32(1)
            for dy in Int32(-1):Int32(1)
                for dx in Int32(-1):Int32(1)
                    (dx == Int32(0) && dy == Int32(0) && dz == Int32(0)) && continue
                    nb = _coarse_neighbor_id(meta, cx, cy, cz, dx, dy, dz)
                    nb > Int32(0) || continue
                    slot = _coarse_slot(dx, dy, dz)
                    acc -= off_c[(slot - Int32(1)) * off_stride + c] * u[nb]
                end
            end
        end
        return acc
    end
end

# Single-block shared-memory SPD Chebyshev coarse solver (runs all K_c sweeps in
# ONE kernel launch when ncoarse <= CAP, auto-zeroing r_c on load).
function mg_coarse_solve_singleblock_kernel!(
    u_c::CuDeviceVector{T},
    r_c::CuDeviceVector{T},
    diag_c::CuDeviceVector{T},
    inv_diag_c::CuDeviceVector{T},
    off_c::CuDeviceVector{T},
    meta_dev::CuDeviceVector{CoarseGridMeta{D}},
    off_stride::Int32,
    alpha_c::T,
    beta_c::T,
    n_sweeps::Int32,
    flags::CuDeviceVector{Int32},
    ::Val{CAP},
) where {D, T, CAP}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    @inbounds meta = meta_dev[1]
    nc = meta.ncoarse
    tid = threadIdx().x
    bdim = blockDim().x

    sh_u = CuStaticSharedArray(T, CAP)
    sh_p = CuStaticSharedArray(T, CAP)
    sh_act = CuStaticSharedArray(Int32, CAP)
    sh_nact = CuStaticSharedArray(Int32, 1)

    if tid == Int32(1)
        @inbounds sh_nact[1] = Int32(0)
    end
    sync_threads()

    theta = T(0.5) * (beta_c + alpha_c)
    delta = T(0.5) * (beta_c - alpha_c)
    inv_theta = inv(theta)
    sigma1 = theta / delta
    rho_prev = inv(sigma1)

    c = tid
    @inbounds while c <= nc
        rc = r_c[c]
        invd = inv_diag_c[c]
        if invd != zero(T)
            pos = CUDA.atomic_add!(pointer(sh_nact, 1), Int32(1)) + Int32(1)
            sh_act[pos] = c
            u1 = inv_theta * invd * rc
            sh_u[c] = u1
            sh_p[c] = u1
        else
            sh_u[c] = zero(T)
            sh_p[c] = zero(T)
            u_c[c] = zero(T)
            r_c[c] = zero(T)
        end
        c += bdim
    end
    sync_threads()

    @inbounds nact = sh_nact[1]

    if D == 2 && nact <= bdim
        # Register-cached 2D fast path: each active thread holds its cell's diag, invd, r, p,
        # and all 8 off-diagonal weights in registers across all Chebyshev sweeps (0 global reads per sweep).
        active = tid <= nact
        c = Int32(1)
        invd = zero(T)
        rc = zero(T)
        dc = zero(T)
        p_reg = zero(T)
        u_reg = zero(T)
        w1 = zero(T); w2 = zero(T); w3 = zero(T); w4 = zero(T)
        w5 = zero(T); w6 = zero(T); w7 = zero(T); w8 = zero(T)
        n1 = Int32(1); n2 = Int32(1); n3 = Int32(1); n4 = Int32(1)
        n5 = Int32(1); n6 = Int32(1); n7 = Int32(1); n8 = Int32(1)
        @inbounds if active
            c = sh_act[tid]
            invd = inv_diag_c[c]
            rc = r_c[c]
            dc = diag_c[c]
            p_reg = sh_p[c]
            u_reg = sh_u[c]
            cx0, cy0 = _coarse_coords_from_id(meta, c)
            nb1 = _coarse_neighbor_id(meta, cx0, cy0, Int32(-1), Int32(-1))
            nb2 = _coarse_neighbor_id(meta, cx0, cy0, Int32(0),  Int32(-1))
            nb3 = _coarse_neighbor_id(meta, cx0, cy0, Int32(1),  Int32(-1))
            nb4 = _coarse_neighbor_id(meta, cx0, cy0, Int32(-1), Int32(0))
            nb5 = _coarse_neighbor_id(meta, cx0, cy0, Int32(1),  Int32(0))
            nb6 = _coarse_neighbor_id(meta, cx0, cy0, Int32(-1), Int32(1))
            nb7 = _coarse_neighbor_id(meta, cx0, cy0, Int32(0),  Int32(1))
            nb8 = _coarse_neighbor_id(meta, cx0, cy0, Int32(1),  Int32(1))
            w1 = nb1 > Int32(0) ? off_c[Int32(0) * off_stride + c] : zero(T)
            w2 = nb2 > Int32(0) ? off_c[Int32(1) * off_stride + c] : zero(T)
            w3 = nb3 > Int32(0) ? off_c[Int32(2) * off_stride + c] : zero(T)
            w4 = nb4 > Int32(0) ? off_c[Int32(3) * off_stride + c] : zero(T)
            w5 = nb5 > Int32(0) ? off_c[Int32(4) * off_stride + c] : zero(T)
            w6 = nb6 > Int32(0) ? off_c[Int32(5) * off_stride + c] : zero(T)
            w7 = nb7 > Int32(0) ? off_c[Int32(6) * off_stride + c] : zero(T)
            w8 = nb8 > Int32(0) ? off_c[Int32(7) * off_stride + c] : zero(T)
            n1 = nb1 > Int32(0) ? nb1 : Int32(1)
            n2 = nb2 > Int32(0) ? nb2 : Int32(1)
            n3 = nb3 > Int32(0) ? nb3 : Int32(1)
            n4 = nb4 > Int32(0) ? nb4 : Int32(1)
            n5 = nb5 > Int32(0) ? nb5 : Int32(1)
            n6 = nb6 > Int32(0) ? nb6 : Int32(1)
            n7 = nb7 > Int32(0) ? nb7 : Int32(1)
            n8 = nb8 > Int32(0) ? nb8 : Int32(1)
        end
        for _ in Int32(1):(n_sweeps - Int32(1))
            rho_k = inv(T(2) * sigma1 - rho_prev)
            γ = rho_k * rho_prev
            ω = T(2) * rho_k / delta
            rho_prev = rho_k
            @inbounds if active
                Au = dc * u_reg -
                    w1 * sh_u[n1] - w2 * sh_u[n2] - w3 * sh_u[n3] - w4 * sh_u[n4] -
                    w5 * sh_u[n5] - w6 * sh_u[n6] - w7 * sh_u[n7] - w8 * sh_u[n8]
                p_reg = γ * p_reg + ω * invd * (rc - Au)
                u_reg += p_reg
            end
            sync_threads()
            @inbounds if active
                sh_u[c] = u_reg
            end
            sync_threads()
        end
        @inbounds if active
            u_c[c] = u_reg
            r_c[c] = zero(T)
        end
        return nothing
    end

    for _ in Int32(1):(n_sweeps - Int32(1))
        rho_k = inv(T(2) * sigma1 - rho_prev)
        γ = rho_k * rho_prev
        ω = T(2) * rho_k / delta
        rho_prev = rho_k

        idx = tid
        @inbounds while idx <= nact
            c = sh_act[idx]
            invd = inv_diag_c[c]
            Au = _coarse_apply_at(sh_u, c, meta, diag_c, off_c, off_stride, Val(D))
            sh_p[c] = γ * sh_p[c] + ω * invd * (r_c[c] - Au)
            idx += bdim
        end
        sync_threads()

        idx = tid
        @inbounds while idx <= nact
            c = sh_act[idx]
            sh_u[c] += sh_p[c]
            idx += bdim
        end
        sync_threads()
    end

    idx = tid
    @inbounds while idx <= nact
        c = sh_act[idx]
        u_c[c] = sh_u[c]
        r_c[c] = zero(T)
        idx += bdim
    end
    return nothing
end

# Multi-block fallback coarse Chebyshev kernels (for ncoarse > _mg_sb_cap(T))
function mg_cheb_init_kernel!(
    u_c::CuDeviceVector{T},
    p_c::CuDeviceVector{T},
    r_c::CuDeviceVector{T},
    inv_diag_c::CuDeviceVector{T},
    meta_dev::CuDeviceVector{CoarseGridMeta{D}},
    inv_theta::T,
    flags::CuDeviceVector{Int32},
) where {D, T}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    c = _thread_id()
    nc = @inbounds meta_dev[1].ncoarse
    c <= nc || return nothing
    @inbounds begin
        u1 = inv_theta * inv_diag_c[c] * r_c[c]
        u_c[c] = u1
        p_c[c] = u1
    end
    return nothing
end

function mg_cheb_step_p_kernel!(
    p_c::CuDeviceVector{T},
    u_c::CuDeviceVector{T},
    r_c::CuDeviceVector{T},
    diag_c::CuDeviceVector{T},
    inv_diag_c::CuDeviceVector{T},
    off_c::CuDeviceVector{T},
    meta_dev::CuDeviceVector{CoarseGridMeta{D}},
    off_stride::Int32,
    γ::T,
    ω::T,
    flags::CuDeviceVector{Int32},
) where {D, T}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    c = _thread_id()
    @inbounds meta = meta_dev[1]
    c <= meta.ncoarse || return nothing
    @inbounds begin
        invd = inv_diag_c[c]
        if invd != zero(T)
            Au = _coarse_apply_at(u_c, c, meta, diag_c, off_c, off_stride, Val(D))
            p_c[c] = γ * p_c[c] + ω * invd * (r_c[c] - Au)
        else
            p_c[c] = zero(T)
        end
    end
    return nothing
end

function mg_cheb_step_fused_kernel!(
    u_out::CuDeviceVector{T},
    p_c::CuDeviceVector{T},
    u_in::CuDeviceVector{T},
    r_c::CuDeviceVector{T},
    diag_c::CuDeviceVector{T},
    inv_diag_c::CuDeviceVector{T},
    off_c::CuDeviceVector{T},
    meta_dev::CuDeviceVector{CoarseGridMeta{D}},
    off_stride::Int32,
    γ::T,
    ω::T,
    flags::CuDeviceVector{Int32},
) where {D, T}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    c = _thread_id()
    @inbounds meta = meta_dev[1]
    c <= meta.ncoarse || return nothing
    @inbounds begin
        invd = inv_diag_c[c]
        if invd != zero(T)
            Au = _coarse_apply_at(u_in, c, meta, diag_c, off_c, off_stride, Val(D))
            p_new = γ * p_c[c] + ω * invd * (r_c[c] - Au)
            p_c[c] = p_new
            u_out[c] = u_in[c] + p_new
        else
            p_c[c] = zero(T)
            u_out[c] = zero(T)
        end
    end
    return nothing
end

function mg_cheb_step_u_kernel!(
    u_c::CuDeviceVector{T},
    p_c::CuDeviceVector{T},
    meta_dev::CuDeviceVector{CoarseGridMeta{D}},
    flags::CuDeviceVector{Int32},
) where {D, T}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    c = _thread_id()
    nc = @inbounds meta_dev[1].ncoarse
    c <= nc || return nothing
    @inbounds u_c[c] += p_c[c]
    return nothing
end

# Symmetric multiplicative V-cycle kernels (SPD for any fixed symmetric coarse Cheb):
# 1. Restrict updated residual r_c = Pᵀ (r - A z_1) with warp-level aggregation
function mg_vcycle_restrict_kernel!(
    r_c::CuDeviceVector{T},
    r::CuDeviceVector{T},
    Az::CuDeviceVector{T},
    coarse_id::CuDeviceVector{Int32},
    n_fluid_dev,
    flags::CuDeviceVector{Int32},
) where {T}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(r)))
    res = zero(T)
    ci_val = Int32(0)
    if i <= n_lim
        @inbounds begin
            ci_val = coarse_id[i]
            if ci_val > Int32(0)
                res = r[i] - Az[i]
            end
        end
    end
    _warp_add_coarse!(r_c, ci_val, res)
    return nothing
end

# 2. Prolongate coarse correction: z_2 = z_1 + P u_c
function mg_vcycle_prolong_kernel!(
    z::CuDeviceVector{T},
    coarse_id::CuDeviceVector{Int32},
    u_c::CuDeviceVector{T},
    n_fluid_dev,
    flags::CuDeviceVector{Int32},
) where {T}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(z)))
    i <= n_lim || return nothing
    @inbounds begin
        ci = coarse_id[i]
        if ci > Int32(0)
            z[i] += u_c[ci]
        end
    end
    return nothing
end

# 3. Damped Jacobi post-smooth + ⟨r, z⟩ reduction:
# z = z_2 + ω * inv_diag * (r - A z_2)
function mg_vcycle_postsmooth_dot_kernel!(
    z::CuDeviceVector{T},
    d::CuDeviceVector{T},
    r::CuDeviceVector{T},
    Az::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    omega::T,
    n_fluid_dev,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    ::Val{TargetBank},
    ::Val{InitD},
) where {T, TargetBank, InitD}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(z)))
    rz_c = zero(T)
    if i <= n_lim
        @inbounds begin
            ri = r[i]
            zi = z[i] + omega * inv_diag[i] * (ri - Az[i])
            z[i] = zi
            if InitD
                d[i] = zi
            end
            rz_c = ri * zi
        end
    end
    s_rz = _block_sum_T(rz_c)
    if threadIdx().x == Int32(1) && s_rz != zero(T)
        _red_add_pcg!(scalars, _bank_rz(Val(TargetBank)), s_rz)
    end
    return nothing
end

# Additive 2-level prolongation + Jacobi smoother + ⟨r, z⟩ reduction:
# z_i = inv_diag_i * r_i + u_c[coarse_id[i]]
function pcg_mg_prolong_dot_kernel!(
    z,
    d::CuDeviceVector{T},
    r::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    coarse_id::CuDeviceVector{Int32},
    u_c::CuDeviceVector{T},
    n_fluid_dev,
    scalars::CuDeviceVector{T},
    flags::CuDeviceVector{Int32},
    ::Val{TargetBank},
    ::Val{InitD},
) where {T, TargetBank, InitD}
    @inbounds flags[FL_STATUS] != Int32(0) && return nothing
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(r)))
    rz_c = zero(T)
    if i <= n_lim
        @inbounds begin
            ri = r[i]
            ci = coarse_id[i]
            uc = ci > Int32(0) ? u_c[ci] : zero(T)
            zi = inv_diag[i] * ri + uc
            z === nothing || (z[i] = zi)
            if InitD
                d[i] = zi
            end
            rz_c = ri * zi
        end
    end
    s_rz = _block_sum_T(rz_c)
    if threadIdx().x == Int32(1) && s_rz != zero(T)
        _red_add_pcg!(scalars, _bank_rz(Val(TargetBank)), s_rz)
    end
    return nothing
end

function ppe_mask_pressure_kernel!(
    Pressure::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    ParticleType::CuDeviceVector,
    GroupMarker,
    open_cfg,
    use_dirichlet::Bool,
) where {T}
    i = _thread_id()
    i <= length(Pressure) || return nothing
    @inbounds begin
        pti = Int32(ParticleType[i])
        grpi = _group_at(GroupMarker, i)
        keep = _is_interior_fluid(open_cfg, pti, grpi) && (!use_dirichlet || free_surface[i] == UInt8(0))
        if !keep
            Pressure[i] = zero(T)
        end
    end
    return nothing
end

function ppe_set_dirichlet_pressure_kernel!(
    Pressure::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    n_fluid_dev,
    open_cfg,
    rho0::T,
    g_scalar::T,
    incremental::Bool = false,
    flags = nothing,
    guarded::Bool = false,
) where {D, T, TP}
    if guarded
        flags === nothing && return nothing
        @inbounds begin
            (_ppe_pipeline_finished(flags) && flags[FL_N_DIR] > Int32(0)) || return nothing
        end
    end
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Pressure)))
    i <= n_lim || return nothing
    @inbounds begin
        pti = n_fluid_dev === nothing ? Int32(ParticleType[i]) : Int32(Fluid)
        grpi = _group_at(GroupMarker, i)
        fs = free_surface[i]
        if !incremental && fs == UInt8(2) && pti == Int32(Fluid) && _is_outlet_buffer(open_cfg, grpi)
            Pressure[i] = _outlet_pressure(open_cfg, Position[i], rho0, g_scalar)
        elseif !_is_interior_fluid(open_cfg, pti, grpi) || fs != UInt8(0)
            Pressure[i] = zero(T)
        end
    end
    return nothing
end

# -----------------------------------------------------------------------------
# 5. Open-Boundary Inlet Pressure Extrapolation, Outlet Velocity & Adami Walls
# -----------------------------------------------------------------------------

function isph_open_inlet_pressure_kernel!(
    Pressure::CuDeviceVector{T},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker::CuDeviceVector,
    CellStart::CuDeviceVector{Int32},
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    rho0::T,
    g_scalar::T,
    grav::SVector{D, T},
    clamp_negative::Bool,
    flow,
    ::Val{Partitioned} = Val(false),
) where {D, T, TP, Partitioned}
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Position)))
    i <= n_lim || return nothing
    @inbounds begin
        pti = Int32(ParticleType[i])
        grpi = Int32(GroupMarker[i])
        if pti != Int32(Fluid) || !_is_inlet_buffer(flow, grpi)
            return nothing
        end
        xi = Position[i]
        fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
    end
    grid = load_grid(gridarg)
    R = reach(grid)
    Rx = x_reach(grid)
    # Sample right on the inlet plane for true zero-normal-gradient (∂p/∂n = 0)
    # extension across all buffer layers without a mirrored tent kink.
    ghost = flow isa OpenChannel ?
        channel_ghost(flow, xi, true, 1) :
        SVector{2, TP}(xi[1], TP(flow.inlet[3]))
    cg = cell_coords(ghost, bin_scale(grid, TP(SimKernel.H⁻¹)))
    lx = cg[1] - grid.origin[1]
    ly = cg[2] - grid.origin[2]
    lz = D == 3 ? cg[3] - grid.origin[3] : Int32(0)
    xlo = max(Int32(0), lx - Rx)
    xhi = min(grid.dims[1] - Int32(1), lx + Rx)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    num = zero(T)
    den = zero(T)
    @inbounds if xlo <= xhi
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
                    if _is_interior_fluid(flow, Int32(ParticleType[j]), Int32(GroupMarker[j]))
                        xj = Position[j]
                        delta = SVector{D, T}(xj - ghost)
                        d2 = sum(abs2, delta)
                        if d2 <= SimKernel.H²
                            w = Wᵢⱼ(SimKernel, sqrt(d2) * SimKernel.h⁻¹)
                            p_ext = flow isa OpenChannel ? (Pressure[j] + rho0 * dot(grav, SVector{D, T}(xi - xj))) : Pressure[j]
                            num += p_ext * w
                            den += w
                        end
                    end
                end
            end
        end
    end
    p_in = den > T(1e-12) ? (num / den) : _outlet_pressure(flow, xi, rho0, g_scalar)
    if clamp_negative && flow.outlet_pressure >= zero(T) && p_in < zero(T)
        p_in = zero(T)
    end
    @inbounds Pressure[i] = p_in
    return nothing
end

function isph_open_boundary_values_kernel!(
    Velocity::CuDeviceVector{SVector{D, T}},
    Pressure::CuDeviceVector{T},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker::CuDeviceVector,
    CellStart::CuDeviceVector{Int32},
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    rho0::T,
    g_scalar::T,
    flow,
    ::Val{Partitioned} = Val(false),
) where {D, T, TP, Partitioned}
    i = _thread_id()
    i <= length(Position) || return nothing
    @inbounds begin
        pti = Int32(ParticleType[i])
        if pti == Int32(Frozen)
            Velocity[i] = zero(SVector{D, T})
            Pressure[i] = zero(T)
            return nothing
        end
        pti == Int32(Fluid) || return nothing
        grpi = Int32(GroupMarker[i])
        if _is_inlet_buffer(flow, grpi)
            Velocity[i] = _inlet_velocity(flow, Val(D), T)
            return nothing
        end
        _is_outlet_buffer(flow, grpi) || return nothing
        xi = Position[i]
        prev_v = Velocity[i]
        fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
    end
    grid = load_grid(gridarg)
    R = reach(grid)
    Rx = x_reach(grid)
    ghost = flow isa OpenChannel ? channel_ghost(flow, xi, false, 1) :
        setindex(xi, TP(grpi == Int32(3) ? flow.outlets[1] : flow.outlets[2]), 1)
    cg = cell_coords(ghost, bin_scale(grid, TP(SimKernel.H⁻¹)))
    lx = cg[1] - grid.origin[1]
    ly = cg[2] - grid.origin[2]
    lz = D == 3 ? cg[3] - grid.origin[3] : Int32(0)
    xlo = max(Int32(0), lx - Rx)
    xhi = min(grid.dims[1] - Int32(1), lx + Rx)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    v_num = zero(SVector{D, T})
    den = zero(T)
    @inbounds if xlo <= xhi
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
                    if _is_interior_fluid(flow, Int32(ParticleType[j]), Int32(GroupMarker[j]))
                        delta = SVector{D, T}(Position[j] - ghost)
                        d2 = sum(abs2, delta)
                        if d2 <= SimKernel.H²
                            w = Wᵢⱼ(SimKernel, sqrt(d2) * SimKernel.h⁻¹)
                            v_num += w * Velocity[j]
                            den += w
                        end
                    end
                end
            end
        end
    end
    @inbounds begin
        Velocity[i] = den > T(1e-12) ? (v_num / den) : prev_v
        Pressure[i] = _outlet_pressure(flow, xi, rho0, g_scalar)
    end
    return nothing
end

@inline function _wall_particle_acceleration(
    pti::Int32,
    xi::SVector{D, TP},
    i::Int32,
    WallAcceleration,
    Velocity,
    GroupMarker,
    step,
    motion,
    prescribed_motion,
    coefficient_slot::Int32,
    floating_state,
    zero_acc::SVector{D, T},
) where {D, T, TP}
    if WallAcceleration !== nothing
        return @inbounds SVector{D, T}(WallAcceleration[i])
    elseif pti == Int32(Moving)
        a_m = (motion !== nothing && GroupMarker !== nothing && step !== nothing && Velocity !== nothing) ?
            @inbounds(wall_acceleration(motion, GroupMarker, i, step, Velocity[i])) : zero_acc
        a_p = (prescribed_motion !== nothing && GroupMarker !== nothing) ?
            prescribed_wall_acceleration(prescribed_motion, _group_at(GroupMarker, i), coefficient_slot, xi, zero_acc) : zero_acc
        return a_m + a_p
    elseif pti == Int32(Floating)
        if floating_state !== nothing && step !== nothing
            return SVector{D, T}(floating_wall_acceleration(floating_state, xi, i, step))
        end
        return zero_acc
    end
    return zero_acc
end

function adami_wall_pressure_kernel!(
    Pressure::CuDeviceVector{T},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    CellStart::CuDeviceVector{Int32},
    CellID,
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    rho0::T,
    grav::SVector{D, T},
    clamp_negative::Bool,
    WallAcceleration,
    Velocity,
    GroupMarker,
    step,
    motion,
    prescribed_motion,
    coefficient_slot::Int32,
    floating_state,
    per,
    ::Val{Partitioned} = Val(false),
    ::Val{SphClip} = Val(false),
    wall_stamp = nothing,
    stamp_val::Int32 = Int32(0),
) where {D, T, TP, Partitioned, SphClip}
    tid = _thread_id()
    n_tot = Int32(length(Position))
    i = if Partitioned && n_fluid_dev !== nothing
        idx = (@inbounds n_fluid_dev[1]) + tid
        idx <= n_tot || return nothing
        idx
    else
        tid <= n_tot || return nothing
        tid
    end
    @inbounds begin
        if wall_stamp !== nothing && wall_stamp[i] != stamp_val
            Pressure[i] = zero(T)
            return nothing
        end
        pti = Int32(ParticleType[i])
        if !Partitioned && pti == Int32(Fluid)
            return nothing
        end
        if pti == Int32(Frozen)
            Pressure[i] = zero(T)
            return nothing
        end
        xi = Position[i]
        fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
    end
    grid = load_grid(gridarg)
    R = typeof(grid).parameters[2]
    H_p = TP(SimKernel.H)
    Hinv_p = TP(SimKernel.H⁻¹)
    inv_s = bin_scale(grid, Hinv_p)
    use_clip = SphClip && (D == 3) && (per === nothing)
    clip_δ = use_clip ? clip_overflow(gridarg, T) : zero(T)
    s = use_clip ? cell_size(grid, SimKernel.H) : zero(T)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? Int32(-R) : Int32(0)
    dz_hi = D == 3 ? Int32(R) : Int32(0)
    num_p = zero(T)
    num_x = zero(SVector{D, T})
    den = zero(T)
    nimg = _periodic_shift_count(per)
    @inbounds for img in Int32(1):nimg
        ok, sh = _periodic_shift(xi, H_p, per, img)
        ok || continue
        xq = xi + sh
        if CellID !== nothing && img == Int32(1)
            c = CellID[i]
            rel = use_clip ? SVector{D, T}(xi - cell_anchor(global_coords(grid, c), s, TP)) : zero(SVector{D, T})
        else
            cg = cell_coords(xq, inv_s)
            c = linear_cell(grid, cg)
            rel = use_clip ? SVector{D, T}(xq - cell_anchor(cg, s, TP)) : zero(SVector{D, T})
        end
        rel_ok = use_clip ? _rel_finite(rel) : false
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
                    if !Partitioned
                        Int32(ParticleType[j]) == Int32(Fluid) || continue
                    end
                    xij = SVector{D, T}(xq - Position[j])
                    d2 = sum(abs2, xij)
                    (zero(T) < d2 < SimKernel.H²) || continue
                    q = sqrt(d2) * SimKernel.h⁻¹
                    w = Wᵢⱼ(SimKernel, q)
                    # Adami et al. (2012) Eq. 27 (wall acceleration hoisted out of pair loop):
                    # p_w = (∑ p_f W_wf + ρ₀ ((g - a_w) ⋅ ∑ x_wf W_wf)) / ∑ W_wf
                    num_p += Pressure[j] * w
                    num_x += xij * w
                    den += w
                end
            end
        end
    end
    pw = if den > T(1e-12)
        aw = _wall_particle_acceleration(
            pti, xi, i, WallAcceleration, Velocity, GroupMarker, step,
            motion, prescribed_motion, coefficient_slot, floating_state, zero(grav),
        )
        (num_p + rho0 * dot(grav - aw, num_x)) / den
    else
        zero(T)
    end
    if clamp_negative && pw < zero(T)
        pw = zero(T)
    end
    @inbounds Pressure[i] = pw
    return nothing
end

# -----------------------------------------------------------------------------
# 6. Pressure-Gradient Projection + Pairwise Boundary/Floating Force Kernel
# -----------------------------------------------------------------------------

function ppe_project_kernel!(
    AccProj::CuDeviceVector{SVector{D, T}},
    AccTotal::CuDeviceVector{SVector{D, T}},
    Pressure::CuDeviceVector{T},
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
    m0::T,
    rho0::T,
    use_difference::Bool,
    use_adami::Bool,
    boundary_forces::Bool,
    accumulate_total::Bool,
    open_cfg,
    per,
    ::Val{TargetMode} = Val(0), # 0=all, 1=fluid-only (partitioned), 2=wall-only (partitioned)
    ::Val{SphClip} = Val(false),
    ::Val{Renorm} = Val(false),
    renorm_min_eig::T = T(0.25),
    free_surface_mask = nothing,
    row_masks = nothing,
) where {D, T, TP, TargetMode, SphClip, Renorm}
    tid = _thread_id()
    Partitioned = WallCellStart !== nothing
    n_tot = Int32(length(Position))
    i = if Partitioned && TargetMode == 1
        nf = _target_fluid_count(n_fluid_dev, n_tot)
        tid <= nf || return nothing
        tid
    elseif Partitioned && TargetMode == 2
        nf = _target_fluid_count(n_fluid_dev, n_tot)
        idx = nf + tid
        idx <= n_tot || return nothing
        idx
    else
        tid <= n_tot || return nothing
        tid
    end
    @inbounds begin
        pti = (Partitioned && TargetMode == 1) ? Int32(Fluid) : Int32(ParticleType[i])
        grpi = _group_at(GroupMarker, i)
    end
    is_fluid = TargetMode == 2 ? false : _is_interior_fluid(open_cfg, pti, grpi)
    is_active_body = TargetMode == 1 ? false : ((pti == Int32(Moving) || pti == Int32(Floating)) || (boundary_forces && pti == Int32(Fixed)))
    if !is_fluid && !is_active_body
        @inbounds AccProj[i] = zero(SVector{D, T})
        return nothing
    end
    grid = load_grid(gridarg)
    R = typeof(grid).parameters[2]
    @inbounds begin
        xi = Position[i]
        pi = Pressure[i]
        fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
    end
    H_p = TP(SimKernel.H)
    Hinv_p = TP(SimKernel.H⁻¹)
    inv_s = bin_scale(grid, Hinv_p)
    use_clip = SphClip && (D == 3) && (per === nothing)
    clip_δ = use_clip ? clip_overflow(gridarg, T) : zero(T)
    s = use_clip ? cell_size(grid, SimKernel.H) : zero(T)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? Int32(-R) : Int32(0)
    dz_hi = D == 3 ? Int32(R) : Int32(0)
    vol0 = m0 / rho0
    coeff = -m0 / (rho0 * rho0)
    ap = zero(SVector{D, T})
    B_renorm = _zero_sym_b(Val(D), T)
    do_fs_shepard = (free_surface_mask !== nothing) && is_fluid && !use_difference && !Renorm &&
                    (@inbounds free_surface_mask[i] == UInt8(1))
    w_sum = do_fs_shepard ? vol0 * Wᵢⱼ(SimKernel, zero(T)) : one(T)
    nimg = _periodic_shift_count(per)
    @inbounds for img in Int32(1):nimg
        ok, sh = _periodic_shift(xi, H_p, per, img)
        ok || continue
        xq = xi + sh
        if CellID !== nothing && img == Int32(1)
            c = CellID[i]
            rel = use_clip ? SVector{D, T}(xi - cell_anchor(global_coords(grid, c), s, TP)) : zero(SVector{D, T})
        else
            cg = cell_coords(xq, inv_s)
            c = linear_cell(grid, cg)
            rel = use_clip ? SVector{D, T}(xq - cell_anchor(cg, s, TP)) : zero(SVector{D, T})
        end
        rel_ok = use_clip ? _rel_finite(rel) : false

        # Pass 1: Fluid neighbors (or all neighbors if unpartitioned)
        for dz in dz_lo:dz_hi
            r_z², ok_dz = use_clip ? _ppe_sph_clip_dz_r2(rel, rel_ok, s, SimKernel, dz, clip_δ) : (zero(T), false)
            zoff = dz * ny
            for dy in Int32(-R):Int32(R)
                if row_masks !== nothing
                    r = D == 2 ? dy + Int32(2) : Int32(3) * (dz + Int32(1)) + dy + Int32(2)
                    jlo, jhi, bits, scan = _ppe_decode_mask(grid, CellStart, c, r, row_masks[i, r])
                else
                    rowoff = (dy + zoff) * nx
                    if use_clip
                        dx_lo, dx_hi = _ppe_sph_clip_row_xbounds(grid, rel, rel_ok, s, SimKernel, dy, r_z², ok_dz, clip_δ)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = row_range(grid, CellStart, c, rowoff)
                    end
                    Partitioned || (jlo = max(jlo, fz_start))
                    bits = D == 2 ? UInt32(0) : UInt64(0)
                    scan = true
                end
                j = jlo - Int32(1)
                while scan ? j < jhi : !iszero(bits)
                    if scan
                        j += Int32(1)
                    else
                        j = jlo + Int32(trailing_zeros(bits))
                        bits &= bits - one(bits)
                    end
                    (img == Int32(1) && j == i) && continue
                    ptj = Partitioned ? Int32(Fluid) : Int32(ParticleType[j])
                    if !Partitioned
                        ptj == Int32(Frozen) && continue
                        (!is_fluid && ptj != Int32(Fluid)) && continue
                    end
                    xij = SVector{D, T}(xq - Position[j])
                    d2 = sum(abs2, xij)
                    scan && !(zero(T) < d2 < SimKernel.H²) && continue
                    dij = sqrt(d2)
                    q = dij * SimKernel.h⁻¹
                    if do_fs_shepard
                        w_sum += vol0 * Wᵢⱼ(SimKernel, q)
                    end
                    p_term = if is_fluid
                        pj = (ptj == Int32(Fluid) || use_adami) ? Pressure[j] : pi
                        use_difference ? (pj - pi) : (pi + pj)
                    else
                        pj_f = Pressure[j]
                        pw_i = use_adami ? pi : pj_f
                        pw_i + pj_f
                    end
                    if has_radial_gradient(SimKernel)
                        rf = radial_gradient_factor(SimKernel, q, dij)
                        ap += (coeff * p_term * rf) * xij
                        if Renorm && is_fluid
                            B_renorm = _accum_sym_b_radial(B_renorm, xij, -vol0 * rf)
                        end
                    else
                        gW = ∇Wᵢⱼ(SimKernel, q, xij)
                        ap += (coeff * p_term) * gW
                        if Renorm && is_fluid
                            B_renorm = _accum_sym_b(B_renorm, xij, vol0 * gW)
                        end
                    end
                end
            end
        end

        # Pass 2: Fluid-Wall neighbors when partitioned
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
                        Int32(ParticleType[j]) == Int32(Frozen) && continue
                        xij = SVector{D, T}(xq - Position[j])
                        d2 = sum(abs2, xij)
                        (zero(T) < d2 < SimKernel.H²) || continue
                        dij = sqrt(d2)
                        q = dij * SimKernel.h⁻¹
                        if do_fs_shepard
                            w_sum += vol0 * Wᵢⱼ(SimKernel, q)
                        end
                        pj = use_adami ? Pressure[j] : pi
                        p_term = use_difference ? (pj - pi) : (pi + pj)
                        if has_radial_gradient(SimKernel)
                            rf = radial_gradient_factor(SimKernel, q, dij)
                            ap += (coeff * p_term * rf) * xij
                            if Renorm
                                B_renorm = _accum_sym_b_radial(B_renorm, xij, -vol0 * rf)
                            end
                        else
                            gW = ∇Wᵢⱼ(SimKernel, q, xij)
                            ap += (coeff * p_term) * gW
                            if Renorm
                                B_renorm = _accum_sym_b(B_renorm, xij, vol0 * gW)
                            end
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
                            Int32(ParticleType[j]) == Int32(Frozen) && continue
                            xij = SVector{D, T}(xq - Position[j])
                            d2 = sum(abs2, xij)
                            (zero(T) < d2 < SimKernel.H²) || continue
                            dij = sqrt(d2)
                            q = dij * SimKernel.h⁻¹
                            if do_fs_shepard
                                w_sum += vol0 * Wᵢⱼ(SimKernel, q)
                            end
                            pj = use_adami ? Pressure[j] : pi
                            p_term = use_difference ? (pj - pi) : (pi + pj)
                            if has_radial_gradient(SimKernel)
                                rf = radial_gradient_factor(SimKernel, q, dij)
                                ap += (coeff * p_term * rf) * xij
                                if Renorm
                                    B_renorm = _accum_sym_b_radial(B_renorm, xij, -vol0 * rf)
                                end
                            else
                                gW = ∇Wᵢⱼ(SimKernel, q, xij)
                                ap += (coeff * p_term) * gW
                                if Renorm
                                    B_renorm = _accum_sym_b(B_renorm, xij, vol0 * gW)
                                end
                            end
                        end
                    end
                end
            end
        end
    end
    if Renorm && is_fluid
        ap = _sym_solve_or_fallback(B_renorm, ap, renorm_min_eig)
    elseif do_fs_shepard
        ap = ap * inv(clamp(w_sum, T(0.5), one(T)))
    end
    @inbounds begin
        AccProj[i] = ap
        if accumulate_total
            AccTotal[i] = AccTotal[i] + ap
        end
    end
    return nothing
end

# -----------------------------------------------------------------------------
# 7. Free-Surface-Safe 2nd-Order Lind et al. (2012) Fickian Shifting Kernel
# -----------------------------------------------------------------------------

@inline _zero_sym_b(::Val{2}, ::Type{T}) where {T} = SVector{3, T}(zero(T), zero(T), zero(T))
@inline _zero_sym_b(::Val{3}, ::Type{T}) where {T} = SVector{6, T}(zero(T), zero(T), zero(T), zero(T), zero(T), zero(T))

@inline function _accum_sym_b(B::SVector{3, T}, x::SVector{2, T}, g_vol::SVector{2, T}) where {T}
    return SVector{3, T}(
        B[1] - x[1] * g_vol[1],
        B[2] - T(0.5) * (x[1] * g_vol[2] + x[2] * g_vol[1]),
        B[3] - x[2] * g_vol[2],
    )
end

@inline function _accum_sym_b(B::SVector{6, T}, x::SVector{3, T}, g_vol::SVector{3, T}) where {T}
    return SVector{6, T}(
        B[1] - x[1] * g_vol[1],
        B[2] - T(0.5) * (x[1] * g_vol[2] + x[2] * g_vol[1]),
        B[3] - T(0.5) * (x[1] * g_vol[3] + x[3] * g_vol[1]),
        B[4] - x[2] * g_vol[2],
        B[5] - T(0.5) * (x[2] * g_vol[3] + x[3] * g_vol[2]),
        B[6] - x[3] * g_vol[3],
    )
end

@inline function _accum_sym_b_radial(B::SVector{3, T}, x::SVector{2, T}, w_b::T) where {T}
    wx1 = w_b * x[1]
    return SVector{3, T}(
        B[1] + wx1 * x[1],
        B[2] + wx1 * x[2],
        B[3] + w_b * x[2] * x[2],
    )
end

@inline function _accum_sym_b_radial(B::SVector{6, T}, x::SVector{3, T}, w_b::T) where {T}
    wx1 = w_b * x[1]
    wx2 = w_b * x[2]
    return SVector{6, T}(
        B[1] + wx1 * x[1],
        B[2] + wx1 * x[2],
        B[3] + wx1 * x[3],
        B[4] + wx2 * x[2],
        B[5] + wx2 * x[3],
        B[6] + w_b * x[3] * x[3],
    )
end

# Accumulate symmetric off-diagonal sums of Gᵢ = ∑ⱼ Vⱼ (vⱼ - vᵢ) ⊗ ∇ᵢWᵢⱼ so that
# tr(Lᵢ Gᵢ) = L₁₁ G₁₁ + L₁₂ (G₁₂ + G₂₁) + ... recovers ∑ⱼ Vⱼ (vⱼ - vᵢ) ⋅ (Lᵢ ∇ᵢWᵢⱼ)
# in a single neighbor pass when Lᵢ = Bᵢ⁻¹ is symmetric.
@inline function _accum_sym_g(G::SVector{3, T}, dv::SVector{2, T}, g_vol::SVector{2, T}) where {T}
    return SVector{3, T}(
        G[1] + dv[1] * g_vol[1],
        G[2] + dv[1] * g_vol[2] + dv[2] * g_vol[1],
        G[3] + dv[2] * g_vol[2],
    )
end

@inline function _accum_sym_g(G::SVector{6, T}, dv::SVector{3, T}, g_vol::SVector{3, T}) where {T}
    return SVector{6, T}(
        G[1] + dv[1] * g_vol[1],
        G[2] + dv[1] * g_vol[2] + dv[2] * g_vol[1],
        G[3] + dv[1] * g_vol[3] + dv[3] * g_vol[1],
        G[4] + dv[2] * g_vol[2],
        G[5] + dv[2] * g_vol[3] + dv[3] * g_vol[2],
        G[6] + dv[3] * g_vol[3],
    )
end

@inline function _accum_sym_g_radial(G::SVector{3, T}, dv::SVector{2, T}, x::SVector{2, T}, w_g::T) where {T}
    wx1 = w_g * x[1]
    wx2 = w_g * x[2]
    return SVector{3, T}(
        G[1] + dv[1] * wx1,
        G[2] + dv[1] * wx2 + dv[2] * wx1,
        G[3] + dv[2] * wx2,
    )
end

@inline function _accum_sym_g_radial(G::SVector{6, T}, dv::SVector{3, T}, x::SVector{3, T}, w_g::T) where {T}
    wx1 = w_g * x[1]
    wx2 = w_g * x[2]
    wx3 = w_g * x[3]
    return SVector{6, T}(
        G[1] + dv[1] * wx1,
        G[2] + dv[1] * wx2 + dv[2] * wx1,
        G[3] + dv[1] * wx3 + dv[3] * wx1,
        G[4] + dv[2] * wx2,
        G[5] + dv[2] * wx3 + dv[3] * wx2,
        G[6] + dv[3] * wx3,
    )
end

@inline function _sym_renorm_div(B::SVector{3, T}, G::SVector{3, T}, min_eig::T) where {T}
    raw_div = G[1] + G[3]
    _sym_min_eigenvalue(B) >= min_eig || return raw_div
    detB = B[1] * B[3] - B[2] * B[2]
    abs(detB) > T(1e-6) || return raw_div
    inv_det = inv(detB)
    return (B[3] * G[1] - B[2] * G[2] + B[1] * G[3]) * inv_det
end

@inline function _sym_renorm_div(B::SVector{6, T}, G::SVector{6, T}, min_eig::T) where {T}
    raw_div = G[1] + G[4] + G[6]
    _sym_min_eigenvalue(B) >= min_eig || return raw_div
    b11, b12, b13, b22, b23, b33 = B[1], B[2], B[3], B[4], B[5], B[6]
    c11 = b22 * b33 - b23 * b23
    c12 = b13 * b23 - b12 * b33
    c13 = b12 * b23 - b13 * b22
    c22 = b11 * b33 - b13 * b13
    c23 = b12 * b13 - b11 * b23
    c33 = b11 * b22 - b12 * b12
    detB = b11 * c11 + b12 * c12 + b13 * c13
    abs(detB) > T(1e-6) || return raw_div
    inv_det = inv(detB)
    return (c11 * G[1] + c12 * G[2] + c13 * G[3] + c22 * G[4] + c23 * G[5] + c33 * G[6]) * inv_det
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
    d11 = b11 - q
    d22 = b22 - q
    d33 = b33 - q
    p2 = d11 * d11 + d22 * d22 + d33 * d33 + T(2) * p1
    p = sqrt(p2 / T(6))
    inv_p = inv(p)
    k11 = d11 * inv_p
    k12 = b12 * inv_p
    k13 = b13 * inv_p
    k22 = d22 * inv_p
    k23 = b23 * inv_p
    k33 = d33 * inv_p
    detK = k11 * (k22 * k33 - k23 * k23) -
           k12 * (k12 * k33 - k23 * k13) +
           k13 * (k12 * k23 - k22 * k13)
    r = clamp(T(0.5) * detK, -one(T), one(T))
    phi = acos(r) / T(3)
    return q + T(2) * p * cos(phi + T(2 * pi / 3))
end

@inline function _sym_solve_or_fallback(B::SVector{3, T}, rhs::SVector{2, T}, min_eig::T) where {T}
    _sym_min_eigenvalue(B) >= min_eig || return rhs
    detB = B[1] * B[3] - B[2] * B[2]
    abs(detB) > T(1e-6) || return rhs
    inv_det = inv(detB)
    return SVector{2, T}(
        (B[3] * rhs[1] - B[2] * rhs[2]) * inv_det,
        (-B[2] * rhs[1] + B[1] * rhs[2]) * inv_det,
    )
end

@inline function _sym_solve_or_fallback(B::SVector{6, T}, rhs::SVector{3, T}, min_eig::T) where {T}
    _sym_min_eigenvalue(B) >= min_eig || return rhs
    b11, b12, b13, b22, b23, b33 = B[1], B[2], B[3], B[4], B[5], B[6]
    c11 = b22 * b33 - b23 * b23
    c12 = b13 * b23 - b12 * b33
    c13 = b12 * b23 - b13 * b22
    c22 = b11 * b33 - b13 * b13
    c23 = b12 * b13 - b11 * b23
    c33 = b11 * b22 - b12 * b12
    detB = b11 * c11 + b12 * c12 + b13 * c13
    abs(detB) > T(1e-6) || return rhs
    inv_det = inv(detB)
    return SVector{3, T}(
        (c11 * rhs[1] + c12 * rhs[2] + c13 * rhs[3]) * inv_det,
        (c12 * rhs[1] + c22 * rhs[2] + c23 * rhs[3]) * inv_det,
        (c13 * rhs[1] + c23 * rhs[2] + c33 * rhs[3]) * inv_det,
    )
end

function isph_shift_kernel!(
    Shift::CuDeviceVector{SVector{D, T}},
    VelShift,
    free_surface::CuDeviceVector{UInt8},
    Position::CuDeviceVector{SVector{D, TP}},
    Velocity,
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
    dx_nom::T,
    shift_coeff::T,
    max_shift::T,
    use_fs::Bool,
    wall_normal_proj::Bool,
    open_cfg,
    per,
    ::Val{SphClip} = Val(false),
) where {D, T, TP, SphClip}
    i = _thread_id()
    Partitioned = WallCellStart !== nothing
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Position)))
    i <= n_lim || return nothing
    do_vel = (Velocity !== nothing) && (VelShift !== nothing)
    @inbounds begin
        pti = Partitioned ? Int32(Fluid) : Int32(ParticleType[i])
        grpi = _group_at(GroupMarker, i)
        if !_is_interior_fluid(open_cfg, pti, grpi) || (use_fs && free_surface[i] == UInt8(1))
            Shift[i] = zero(SVector{D, T})
            if do_vel
                VelShift[i] = zero(SVector{D, T})
            end
            return nothing
        end
        xi = Position[i]
        fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
    end
    grid = load_grid(gridarg)
    R = typeof(grid).parameters[2]
    vi = do_vel ? (@inbounds Velocity[i]) : zero(SVector{D, T})
    H_p = TP(SimKernel.H)
    Hinv_p = TP(SimKernel.H⁻¹)
    inv_s = bin_scale(grid, Hinv_p)
    use_clip = SphClip && (D == 3) && (per === nothing)
    clip_δ = use_clip ? clip_overflow(gridarg, T) : zero(T)
    s = use_clip ? cell_size(grid, SimKernel.H) : zero(T)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? Int32(-R) : Int32(0)
    dz_hi = D == 3 ? Int32(R) : Int32(0)
    vol0 = m0 / rho0
    gradC = zero(SVector{D, T})
    wall_dir = zero(SVector{D, T})
    d2_wall_min = SimKernel.H²
    xij_wall_min = zero(SVector{D, T})
    B = _zero_sym_b(Val(D), T)
    G = zero(SMatrix{D, D, T})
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
                    ptj = Partitioned ? Int32(Fluid) : Int32(ParticleType[j])
                    (!Partitioned && ptj == Int32(Frozen)) && continue
                    xij = SVector{D, T}(xq - Position[j])
                    d2 = sum(abs2, xij)
                    (zero(T) < d2 < SimKernel.H²) || continue
                    dij = sqrt(d2)
                    q = dij * SimKernel.h⁻¹
                    if has_radial_gradient(SimKernel)
                        w_g = vol0 * radial_gradient_factor(SimKernel, q, dij)
                        g_vol = w_g * xij
                        gradC += g_vol
                        if !Partitioned && wall_normal_proj && ptj != Int32(Fluid)
                            wall_dir += g_vol
                            if d2 < d2_wall_min
                                d2_wall_min = d2
                                xij_wall_min = xij
                            end
                        end
                        if do_vel || use_fs
                            B = _accum_sym_b_radial(B, xij, -w_g)
                        end
                        if do_vel
                            dv = Velocity[j] - vi
                            G += dv * g_vol'
                        end
                    else
                        g_vol = vol0 * ∇Wᵢⱼ(SimKernel, q, xij)
                        gradC += g_vol
                        if !Partitioned && wall_normal_proj && ptj != Int32(Fluid)
                            wall_dir += g_vol
                            if d2 < d2_wall_min
                                d2_wall_min = d2
                                xij_wall_min = xij
                            end
                        end
                        if do_vel || use_fs
                            B = _accum_sym_b(B, xij, g_vol)
                        end
                        if do_vel
                            dv = Velocity[j] - vi
                            G += dv * g_vol'
                        end
                    end
                end
            end
        end
        # Pass 2: Wall neighbors when partitioned (WallRowMask skips interior bulk fluid)
        if Partitioned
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
                        Int32(ParticleType[j]) == Int32(Frozen) && continue
                        xij = SVector{D, T}(xq - Position[j])
                        d2 = sum(abs2, xij)
                        (zero(T) < d2 < SimKernel.H²) || continue
                        dij = sqrt(d2)
                        q = dij * SimKernel.h⁻¹
                        if has_radial_gradient(SimKernel)
                            w_g = vol0 * radial_gradient_factor(SimKernel, q, dij)
                            g_vol = w_g * xij
                            gradC += g_vol
                            if wall_normal_proj
                                wall_dir += g_vol
                                if d2 < d2_wall_min
                                    d2_wall_min = d2
                                    xij_wall_min = xij
                                end
                            end
                            if do_vel || use_fs
                                B = _accum_sym_b_radial(B, xij, -w_g)
                            end
                            if do_vel
                                dv = Velocity[j] - vi
                                G += dv * g_vol'
                            end
                        else
                            g_vol = vol0 * ∇Wᵢⱼ(SimKernel, q, xij)
                            gradC += g_vol
                            if wall_normal_proj
                                wall_dir += g_vol
                                if d2 < d2_wall_min
                                    d2_wall_min = d2
                                    xij_wall_min = xij
                                end
                            end
                            if do_vel || use_fs
                                B = _accum_sym_b(B, xij, g_vol)
                            end
                            if do_vel
                                dv = Velocity[j] - vi
                                G += dv * g_vol'
                            end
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
                            Int32(ParticleType[j]) == Int32(Frozen) && continue
                            xij = SVector{D, T}(xq - Position[j])
                            d2 = sum(abs2, xij)
                            (zero(T) < d2 < SimKernel.H²) || continue
                            dij = sqrt(d2)
                            q = dij * SimKernel.h⁻¹
                            if has_radial_gradient(SimKernel)
                                w_g = vol0 * radial_gradient_factor(SimKernel, q, dij)
                                g_vol = w_g * xij
                                gradC += g_vol
                                if wall_normal_proj
                                    wall_dir += g_vol
                                    if d2 < d2_wall_min
                                        d2_wall_min = d2
                                        xij_wall_min = xij
                                    end
                                end
                                if do_vel || use_fs
                                    B = _accum_sym_b_radial(B, xij, -w_g)
                                end
                                if do_vel
                                    dv = Velocity[j] - vi
                                    G += dv * g_vol'
                                end
                            else
                                g_vol = vol0 * ∇Wᵢⱼ(SimKernel, q, xij)
                                gradC += g_vol
                                if wall_normal_proj
                                    wall_dir += g_vol
                                    if d2 < d2_wall_min
                                        d2_wall_min = d2
                                        xij_wall_min = xij
                                    end
                                end
                                if do_vel || use_fs
                                    B = _accum_sym_b(B, xij, g_vol)
                                end
                                if do_vel
                                    dv = Velocity[j] - vi
                                    G += dv * g_vol'
                                end
                            end
                        end
                    end
                end
            end
        end
    end
    # Lind et al. (2012) Eq. 24: suppress Fickian shifting throughout the
    # truncated-support free-surface vicinity (λ_min(Bᵢ) < 0.75), where ∇Cᵢ ≠ 0
    # reflects missing exterior kernel support rather than interior clustering.
    if use_fs && _ppe_sym_min_eigenvalue(B) < T(0.75)
        @inbounds begin
            Shift[i] = zero(SVector{D, T})
            if do_vel
                VelShift[i] = zero(SVector{D, T})
            end
        end
        return nothing
    end
    dx_s = -shift_coeff * gradC
    # Clearance-aware solid-wall normal projection: wall_dir = ∑_{j∈wall} Vⱼ ∇ᵢWᵢⱼ
    # points into the solid boundary and d_n = -dot(xᵢ - x_{j_min}, n̂_w) is the
    # perpendicular distance to the nearest solid wall-particle plane. Clamping
    # inward normal shifting to max(0, d_n - Δx) enforces exact tangential shifting
    # (δxᵢ ⋅ n̂_w = 0) for wall-adjacent particles (d_n ≤ Δx) without ratcheting
    # deeper fluid rows (d_n > Δx) or blocking restorative outward shifts when
    # fluid is compressed against an advancing Moving/Floating boundary.
    if wall_normal_proj
        w2 = dot(wall_dir, wall_dir)
        if w2 > T(1e-12) * (SimKernel.h⁻¹ * SimKernel.h⁻¹)
            nw = wall_dir * (one(T) / sqrt(w2))
            dn = dot(dx_s, nw)
            if dn > zero(T)
                d_n_wall = -dot(xij_wall_min, nw)
                dn_max = max(zero(T), d_n_wall - dx_nom)
                if dn > dn_max
                    dx_s = dx_s - (dn - dn_max) * nw
                end
            end
        end
    end
    n2 = sum(abs2, dx_s)
    if n2 > max_shift * max_shift
        dx_s = dx_s * (max_shift / sqrt(n2))
    end
    @inbounds Shift[i] = dx_s
    if do_vel
        # 2nd-order Taylor velocity remap (Xu et al. 2009 Eq. 31; Lind et al. 2012 Eq. 25):
        # vᵢ' = vᵢ + (∇vᵢ) ⋅ δxᵢ with Bonet-Lok renormalized gradient Gᵢ Bᵢ⁻¹ when Bᵢ is
        # well-conditioned (exact for linear velocity fields even on disordered particles).
        dv_s = n2 > zero(T) ? (G * _sym_solve_or_fallback(B, dx_s, T(0.25))) : zero(SVector{D, T})
        @inbounds VelShift[i] = dv_s
    end
    return nothing
end

@inline function _isph_overflow_at(i, Position, CellID, gridarg, H)
    c = @inbounds CellID[i]
    c > Int32(1) || return zero(H)
    grid = load_grid(gridarg)
    s = cell_size(grid, H)
    pc = pos_cell(@inbounds(Position[i]), c, grid, s)
    return cell_overflow_distance(pc.rel, s)
end

function isph_apply_shift_kernel!(
    Position::CuDeviceVector{SVector{D, TP}},
    Velocity,
    Shift::CuDeviceVector{SVector{D, T}},
    VelShift,
    ParticleType::CuDeviceVector,
    GroupMarker,
    n_fluid_dev,
    open_cfg,
    per,
    overflow = nothing,
) where {D, T, TP}
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Position)))
    @inbounds if i <= n_lim
        pti = n_fluid_dev === nothing ? Int32(ParticleType[i]) : Int32(Fluid)
        if _is_interior_fluid(open_cfg, pti, _group_at(GroupMarker, i))
            Position[i] = wrap_periodic_position(Position[i] + SVector{D, TP}(Shift[i]), per)
            if Velocity !== nothing && VelShift !== nothing
                Velocity[i] = Velocity[i] + VelShift[i]
            end
        end
    end
    if overflow !== nothing
        # Moving walls participate in the bound, but never in the shift.
        ov = i <= overflow.n ? _isph_overflow_at(i, Position, overflow.ids, overflow.grid, overflow.H) : zero(T)
        block_update_cell_overflow!(overflow.out, ov, Int32(1))
    end
    return nothing
end

# -----------------------------------------------------------------------------
# 8. Adaptive ISPH CFL Timestep Helper (single-pass zero-alloc GPU reduction)
# -----------------------------------------------------------------------------

@inline function _cfl_norm_pair(i::Int32, Velocity, Acc, ParticleType)
    T = eltype(eltype(Velocity))
    @inbounds begin
        pt = Int32(ParticleType[i])
        if pt == Int32(Fluid)
            return SVector{2, T}(sum(abs2, Velocity[i]), sum(abs2, Acc[i]))
        elseif pt == Int32(Moving) || pt == Int32(Floating)
            return SVector{2, T}(sum(abs2, Velocity[i]), zero(T))
        end
        return SVector{2, T}(zero(T), zero(T))
    end
end

@inline _cfl_max_op(a::SVector{2, T}, b::SVector{2, T}) where {T} =
    SVector{2, T}(max(a[1], b[1]), max(a[2], b[2]))

struct ISPHTimestepLimit{T, I}
    speed2::T
    acc2::T
    speed_id::I
    acc_id::I
    speed_valid::Bool
    acc_valid::Bool
end

@inline _neutral_isph_limit(::Type{T}, ::Type{I}) where {T, I} =
    ISPHTimestepLimit(zero(T), zero(T), zero(I), zero(I), false, false)

@inline function _cfl_limit_map(i::Int32, Velocity, Acc, ParticleType, ids)
    T = eltype(eltype(Velocity))
    I = eltype(ids)
    @inbounds begin
        pt = Int32(ParticleType[i])
        if pt == Int32(Fluid)
            id = ids[i]
            return ISPHTimestepLimit(sum(abs2, Velocity[i]), sum(abs2, Acc[i]), id, id, true, true)
        elseif pt == Int32(Moving) || pt == Int32(Floating)
            id = ids[i]
            return ISPHTimestepLimit(sum(abs2, Velocity[i]), zero(T), id, zero(I), true, false)
        end
        return _neutral_isph_limit(T, I)
    end
end

@inline function _cfl_limit_reduce(a::ISPHTimestepLimit{T, I}, b::ISPHTimestepLimit{T, I}) where {T, I}
    use_b_speed = !a.speed_valid || (b.speed_valid && (b.speed2 > a.speed2 || (b.speed2 == a.speed2 && b.speed_id < a.speed_id)))
    use_b_acc   = !a.acc_valid   || (b.acc_valid   && (b.acc2 > a.acc2     || (b.acc2 == a.acc2     && b.acc_id < a.acc_id)))
    return ISPHTimestepLimit{T, I}(
        use_b_speed ? b.speed2 : a.speed2,
        use_b_acc ? b.acc2 : a.acc2,
        use_b_speed ? b.speed_id : a.speed_id,
        use_b_acc ? b.acc_id : a.acc_id,
        a.speed_valid || b.speed_valid,
        a.acc_valid || b.acc_valid,
    )
end

struct ISPHTimestepRecord{I}
    iteration::Int
    time::Float64
    dt::Float64
    criterion::Symbol
    particle_id::I
    has_particle::Bool
    convective_dt::Float64
    viscous_dt::Float64
    force_dt::Float64
    max_dt::Float64
    pcg_iterations::Int
    pcg_rel_residual::Float64
    free_surface_particles::Int
end

mutable struct ISPHTimestepDiagnostics{T, I}
    reduction::ReductionWorkspace{ISPHTimestepLimit{T, I}}
    record::ISPHTimestepRecord{I}
end

function ISPHTimestepDiagnostics{T, I}(n::Integer) where {T, I}
    initial = ISPHTimestepRecord{I}(0, 0.0, 0.0, :none, zero(I), false, Inf, Inf, Inf, Inf, 0, 0.0, 0)
    return ISPHTimestepDiagnostics{T, I}(ReductionWorkspace{ISPHTimestepLimit{T, I}}(max(1, Int(n))), initial)
end

@inline _effective_nu(::ZeroViscosity, ::Any, ::Any) = 0.0
@inline _effective_nu(v::Laminar, ::Any, ::Any) = Float64(v.ν₀)
@inline _effective_nu(v::MonaghanGingold, ::Any, ::Any) = Float64(v.ν₀)
@inline _effective_nu(v::LaminarSPS, ::Any, ::Any) = Float64(v.ν₀)
@inline _effective_nu(v::ArtificialViscosity, h, c0) = 0.125 * Float64(v.α) * Float64(h) * Float64(c0)

@inline function _use_implicit_viscous(scheme, visc)
    return hasproperty(scheme, :implicit_viscous) &&
        scheme.implicit_viscous &&
        visc isa Laminar &&
        Float64(visc.ν₀) > 0.0 &&
        Float64(scheme.implicit_viscous_theta) > 0.0 &&
        Int(scheme.implicit_viscous_iters) > 0
end

@inline function _viscous_cfl_nu(scheme, visc, h, c0)
    nu_eff = _effective_nu(visc, h, c0)
    if _use_implicit_viscous(scheme, visc)
        theta = clamp(Float64(scheme.implicit_viscous_theta), 0.0, 1.0)
        return theta >= 0.5 ? 0.0 : (1.0 - 2.0 * theta) * nu_eff
    end
    return nu_eff
end

function finish_isph_dt_kernel!(
    out::CuDeviceVector{Float64},
    partial::CuDeviceVector{SVector{2, T}},
    nblocks::Int32,
    dx::Float64,
    h::Float64,
    g::Float64,
    nu_eff::Float64,
    cfl_convective::Float64,
    cfl_viscous::Float64,
    cfl_force::Float64,
    max_dt::Float64,
    dt_limit::Float64,
    fixed_dt::Float64,
    controller,
) where {T}
    threadIdx().x == Int32(1) || return nothing
    dt = if fixed_dt > 0.0
        fixed_dt
    else
        mx = SVector{2, T}(zero(T), zero(T))
        @inbounds for b in Int32(1):nblocks
            mx = _cfl_max_op(mx, partial[b])
        end
        u_max = sqrt(Float64(mx[1]))
        a_max = sqrt(Float64(mx[2]))
        u_floor = max(u_max, g > 0.0 ? sqrt(g * h) : 1.0)
        dt_conv = cfl_convective * dx / max(u_floor, 1e-6)
        dt_visc = nu_eff > 0.0 ? cfl_viscous * h * h / nu_eff : Inf
        a_eff = max(a_max, g)
        dt_force = a_eff > 1e-12 ? cfl_force * sqrt(h / a_eff) : Inf
        min(dt_conv, dt_visc, dt_force, max_dt)
    end
    if !(isfinite(dt) && dt > 0.0)
        dt = 0.1 * dx
    end
    dt = min(dt, dt_limit)
    if controller !== nothing
        dt = Float64(controlled_timestep(controller, T(dt)))
    end
    @inbounds out[1] = dt
    return nothing
end

function compute_isph_dt_device!(
    ws::PPEWorkspace{T},
    out::CuVector{Float64},
    Velocity,
    Acc,
    ParticleType,
    SimKernel::SPHKernelInstance,
    SimConstants,
    visc::SPHViscosity,
    scheme;
    dt_limit::Real = Inf,
    timestep_controller = nothing,
) where {T}
    length(out) == 1 || throw(DimensionMismatch("ISPH device timestep output must have length 1"))
    n = length(Velocity)
    if scheme.fixed_dt === nothing
        launch_reduce!(
            ws.cfl_red, _cfl_norm_pair, _cfl_max_op, SVector{2, T}(zero(T), zero(T)), n,
            Velocity, Acc, ParticleType,
        )
    end
    fixed_dt = scheme.fixed_dt === nothing ? -1.0 : Float64(scheme.fixed_dt)
    nu_dt = _viscous_cfl_nu(scheme, visc, SimKernel.h, SimConstants.c₀)
    @cuda threads=1 blocks=1 finish_isph_dt_kernel!(
        out, ws.cfl_red.partial, Int32(ws.cfl_red.nblocks),
        Float64(SimConstants.dx), Float64(SimKernel.h), abs(Float64(SimConstants.g)),
        nu_dt,
        Float64(scheme.cfl_convective), Float64(scheme.cfl_viscous), Float64(scheme.cfl_force),
        Float64(scheme.max_dt), Float64(dt_limit), fixed_dt, timestep_controller,
    )
    return out
end

function compute_isph_dt(
    ws::PPEWorkspace{T},
    Velocity,
    Acc,
    ParticleType,
    SimKernel::SPHKernelInstance,
    SimConstants,
    visc::SPHViscosity,
    scheme;
    threads::Int = 128,
) where {T}
    if scheme.fixed_dt !== nothing
        return Float64(scheme.fixed_dt)
    end
    n = length(Velocity)
    mx = reduce_svector(
        ws.cfl_red, _cfl_norm_pair, _cfl_max_op, SVector{2, T}(zero(T), zero(T)), n,
        Velocity, Acc, ParticleType,
    )
    u_max = sqrt(Float64(mx[1]))
    a_max = sqrt(Float64(mx[2]))
    dx = Float64(SimConstants.dx)
    h = Float64(SimKernel.h)
    g = abs(Float64(SimConstants.g))
    u_floor = max(u_max, g > 0.0 ? sqrt(g * h) : 1.0)
    dt_conv = scheme.cfl_convective * dx / max(u_floor, 1e-6)
    nu_eff = _viscous_cfl_nu(scheme, visc, h, SimConstants.c₀)
    dt_visc = nu_eff > 0.0 ? (scheme.cfl_viscous * h * h / nu_eff) : Inf
    a_eff = max(a_max, g)
    dt_force = a_eff > 1e-12 ? (scheme.cfl_force * sqrt(h / a_eff)) : Inf
    dt = min(dt_conv, dt_visc, dt_force, Float64(scheme.max_dt))
    return isfinite(dt) && dt > 0.0 ? dt : (0.1 * dx)
end

function compute_isph_dt_with_diagnostics(
    ws::PPEWorkspace{T},
    diagnostics::ISPHTimestepDiagnostics{T, I},
    Velocity,
    Acc,
    ParticleType,
    ids,
    SimKernel::SPHKernelInstance,
    SimConstants,
    visc::SPHViscosity,
    scheme;
    threads::Int = 128,
) where {T, I}
    dt_max = Float64(scheme.max_dt)
    if scheme.fixed_dt !== nothing
        dt_fixed = Float64(scheme.fixed_dt)
        info = (;
            criterion = :fixed,
            particle_id = zero(I),
            has_particle = false,
            dt_conv = Inf,
            dt_visc = Inf,
            dt_force = Inf,
            dt_max,
        )
        return dt_fixed, info
    end
    n = length(Velocity)
    lim = reduce_svector(
        diagnostics.reduction, _cfl_limit_map, _cfl_limit_reduce, _neutral_isph_limit(T, I), n,
        Velocity, Acc, ParticleType, ids,
    )
    u_max = sqrt(Float64(lim.speed2))
    a_max = sqrt(Float64(lim.acc2))
    dx = Float64(SimConstants.dx)
    h = Float64(SimKernel.h)
    g = abs(Float64(SimConstants.g))
    u_floor_min = g > 0.0 ? sqrt(g * h) : 1.0
    u_floor = max(u_max, u_floor_min)
    dt_conv = scheme.cfl_convective * dx / max(u_floor, 1e-6)
    nu_eff = _viscous_cfl_nu(scheme, visc, h, SimConstants.c₀)
    dt_visc = nu_eff > 0.0 ? (scheme.cfl_viscous * h * h / nu_eff) : Inf
    a_eff = max(a_max, g)
    dt_force = a_eff > 1e-12 ? (scheme.cfl_force * sqrt(h / a_eff)) : Inf
    dt_raw = min(dt_conv, dt_visc, dt_force, dt_max)
    if !(isfinite(dt_raw) && dt_raw > 0.0)
        info = (;
            criterion = :fallback,
            particle_id = zero(I),
            has_particle = false,
            dt_conv,
            dt_visc,
            dt_force,
            dt_max,
        )
        return 0.1 * dx, info
    end
    if dt_conv <= dt_visc && dt_conv <= dt_force && dt_conv <= dt_max
        criterion = :convective
        has_particle = lim.speed_valid && u_max >= u_floor_min && u_max > 0.0
        particle_id = lim.speed_id
    elseif dt_visc <= dt_force && dt_visc <= dt_max
        criterion = :viscous
        has_particle = false
        particle_id = zero(I)
    elseif dt_force <= dt_max
        criterion = :force
        has_particle = lim.acc_valid && a_max >= g && a_max > 1e-12
        particle_id = lim.acc_id
    else
        criterion = :max_dt
        has_particle = false
        particle_id = zero(I)
    end
    info = (; criterion, particle_id, has_particle, dt_conv, dt_visc, dt_force, dt_max)
    return dt_raw, info
end

function record_isph_timestep_diagnostic!(
    diagnostics::ISPHTimestepDiagnostics{T, I},
    iteration::Int,
    time::Float64,
    dt::Float64,
    criterion::Symbol,
    particle_id::I,
    has_particle::Bool,
    convective_dt::Float64,
    viscous_dt::Float64,
    force_dt::Float64,
    max_dt::Float64,
    pcg_iterations::Int,
    pcg_rel_residual::Float64,
    free_surface_particles::Int,
) where {T, I}
    diagnostics.record = ISPHTimestepRecord{I}(
        iteration, time, dt, criterion, particle_id, has_particle,
        convective_dt, viscous_dt, force_dt, max_dt,
        pcg_iterations, pcg_rel_residual, free_surface_particles,
    )
    return nothing
end

function write_isph_timestep_diagnostic_header!(io::IO)
    println(io, "OutputTime,Iteration,Time,TimeStep,Criterion,ParticleID,ConvectiveTimeStep,ViscousTimeStep,ForceTimeStep,MaxTimeStep,PCGIterations,PCGRelResidual,FreeSurfaceParticles")
    return nothing
end

function write_isph_timestep_diagnostic!(io::IO, diagnostics::ISPHTimestepDiagnostics, output_time)
    rec = diagnostics.record
    rec.iteration == 0 && return nothing
    println(io, join((
        output_time,
        rec.iteration,
        rec.time,
        rec.dt,
        string(rec.criterion),
        rec.has_particle ? rec.particle_id : "",
        rec.convective_dt,
        rec.viscous_dt,
        rec.force_dt,
        rec.max_dt,
        rec.pcg_iterations,
        rec.pcg_rel_residual,
        rec.free_surface_particles,
    ), ","))
    flush(io)
    return nothing
end

# -----------------------------------------------------------------------------
# 8b. StoreKernelOutput Evaluation Kernel (Kernel & KernelGradient Sums)
# -----------------------------------------------------------------------------

function isph_kernel_output_kernel!(
    KernelOut::CuDeviceVector{T},
    KernelGradOut::CuDeviceVector{SVector{D, T}},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    CellStart::CuDeviceVector{Int32},
    WallCellStart,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    per,
) where {D, T, TP}
    i = _thread_id()
    i <= length(Position) || return nothing
    @inbounds pti = Int32(ParticleType[i])
    if pti == Int32(Frozen)
        @inbounds begin
            KernelOut[i] = zero(T)
            KernelGradOut[i] = zero(SVector{D, T})
        end
        return nothing
    end
    Partitioned = WallCellStart !== nothing
    grid = load_grid(gridarg)
    R = typeof(grid).parameters[2]
    Rx = typeof(grid).parameters[3]
    @inbounds begin
        xi = Position[i]
        fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
    end
    H_p = TP(SimKernel.H)
    Hinv_p = TP(SimKernel.H⁻¹)
    inv_s = bin_scale(grid, Hinv_p)
    nx = grid.dims[1]
    ny = grid.dims[2]
    nz = D == 3 ? grid.dims[3] : Int32(1)
    # Clamp a ±1 cell safety pad around (Rx, R) so post-step positions (after
    # corrector projection, shifting, or floating updates) capture every
    # neighbor in the Step-2 cell list without forcing an extra rebuild.
    x_pad = Int32(Rx + 1)
    yz_pad = Int32(R + 1)
    wsum = zero(T)
    gwsum = zero(SVector{D, T})
    nimg = _periodic_shift_count(per)
    @inbounds for img in Int32(1):nimg
        ok, sh = _periodic_shift(xi, H_p, per, img)
        ok || continue
        xq = xi + sh
        cg = cell_coords(xq, inv_s)
        l1 = cg[1] - grid.origin[1]
        l2 = cg[2] - grid.origin[2]
        l1_lo = max(Int32(0), l1 - x_pad)
        l1_hi = min(nx - Int32(1), l1 + x_pad)
        l2_lo = max(Int32(0), l2 - yz_pad)
        l2_hi = min(ny - Int32(1), l2 + yz_pad)
        l3_lo = D == 3 ? max(Int32(0), cg[3] - grid.origin[3] - yz_pad) : Int32(0)
        l3_hi = D == 3 ? min(nz - Int32(1), cg[3] - grid.origin[3] + yz_pad) : Int32(0)
        (l1_lo <= l1_hi && l2_lo <= l2_hi && l3_lo <= l3_hi) || continue

        for l3 in l3_lo:l3_hi
            zoff = l3 * ny
            for l2c in l2_lo:l2_hi
                base = Int32(1) + nx * (l2c + zoff)
                jlo = CellStart[base + l1_lo] + Int32(1)
                Partitioned || (jlo = max(jlo, fz_start))
                jhi = CellStart[base + l1_hi + Int32(1)]
                for j in jlo:jhi
                    (img == Int32(1) && j == i) && continue
                    Int32(ParticleType[j]) == Int32(Frozen) && continue
                    xij = SVector{D, T}(xq - Position[j])
                    d2 = sum(abs2, xij)
                    (zero(T) < d2 < SimKernel.H²) || continue
                    dij = sqrt(d2)
                    q = dij * SimKernel.h⁻¹
                    w, gW = kernel_value_and_gradient(SimKernel, q, xij, dij)
                    wsum += w
                    gwsum += gW
                end
            end
        end

        if Partitioned
            WallStart = resolve_wall_cell_start(WallCellStart, grid)
            wfz = WallStart[Int32(2)] + Int32(1)
            for l3 in l3_lo:l3_hi
                zoff = l3 * ny
                for l2c in l2_lo:l2_hi
                    base = Int32(1) + nx * (l2c + zoff)
                    wlo = max(WallStart[base + l1_lo] + Int32(1), wfz)
                    whi = WallStart[base + l1_hi + Int32(1)]
                    for j in wlo:whi
                        (img == Int32(1) && j == i) && continue
                        Int32(ParticleType[j]) == Int32(Frozen) && continue
                        xij = SVector{D, T}(xq - Position[j])
                        d2 = sum(abs2, xij)
                        (zero(T) < d2 < SimKernel.H²) || continue
                        dij = sqrt(d2)
                        q = dij * SimKernel.h⁻¹
                        w, gW = kernel_value_and_gradient(SimKernel, q, xij, dij)
                        wsum += w
                        gwsum += gW
                    end
                end
            end
        end
    end
    @inbounds begin
        KernelOut[i] = wsum
        KernelGradOut[i] = gwsum
    end
    return nothing
end

"""
    launch_isph_kernel_output!(KernelOut, KernelGradOut, Position, ParticleType,
                               CellStart, grid, SimKernel;
                               periodicity = nothing, WallCellStart = nothing,
                               always_inline = true, threads = 128)

Populate `KernelOut[i] = ∑_{j≠i} W(qᵢⱼ)` and `KernelGradOut[i] = ∑_{j≠i} ∇W(qᵢⱼ, xᵢ - xⱼ)`
for every active (non-frozen) particle when `StoreKernelOutput` is enabled under
`ISPHTimeStepping`. Frozen particles receive zero.
"""
function launch_isph_kernel_output!(
    KernelOut, KernelGradOut, Position, ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T};
    periodicity = nothing,
    WallCellStart = nothing,
    always_inline::Bool = true,
    threads::Int = 128,
) where {D, T}
    n = length(Position)
    n == 0 && return nothing
    @cuda always_inline=always_inline threads=threads blocks=cld(n, threads) isph_kernel_output_kernel!(
        KernelOut, KernelGradOut, Position, ParticleType, CellStart, WallCellStart,
        grid, SimKernel, periodicity,
    )
    return nothing
end

# -----------------------------------------------------------------------------
# 9. Public Launch Wrappers & Matrix-Free PCG Solver
# -----------------------------------------------------------------------------

"""
    launch_isph_wall_velocity!(boundary_data, Position, Velocity, GhostPoints,
                               GhostNormals, GhostIndex, ParticleType, CellStart,
                               grid, SimKernel, SimConstants;
                               boundary_mode = NoMDBC(), compact_ghosts = Val(false),
                               GroupMarker = nothing, prescribed_motion = nothing,
                               prepared = false, coefficient_slot = 1, fraction = 0.0,
                               step = nothing, floating_state = nothing,
                               periodicity = nothing, threads = 128)

Compute 1st-order MLS fluid ghost velocities at mDBC ghost points and populate
`boundary_data.tangent_velocity` for ISPH viscous interactions:
- `UpdatedMDBC` (and `UpdatedMDBCWithImpedance` / `UpdatedMDBCNoPenetration`):
  mirrored no-slip tangential velocity `2 v_surface - v_ghost` projected so the
  normal component remains the physical wall velocity `v_wall ⋅ n`.
- `FreeSlipMDBC`: free-slip tangential velocity `v_t,b = v_t,ghost` with
  physical normal wall velocity `v_wall ⋅ n` for zero tangential viscous shear.
- Other modes: physical wall velocity `v_wall`.

Unlike WCSPH `launch_updated_mdbc!`, this kernel never modifies particle
`Density` or `Pressure` buffers.
"""
function launch_isph_wall_velocity!(
    boundary_data, Position, Velocity, GhostPoints, GhostNormals, GhostIndex,
    ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, SimConstants;
    boundary_mode::MDBCMode = NoMDBC(),
    compact_ghosts::Val = Val(false),
    GroupMarker = nothing,
    prescribed_motion = nothing,
    prepared::Bool = false,
    coefficient_slot::Integer = 1,
    fraction::Real = 0.0,
    step = nothing,
    floating_state = nothing,
    periodicity = nothing,
    partitioned::Bool = false,
    fastmath::Bool = true,
    always_inline::Bool = true,
    threads::Int = 128,
) where {D, T}
    nghost = length(GhostIndex)
    nghost == 0 && return nothing
    if !prepared && prescribed_motion !== nothing
        step === nothing && throw(ArgumentError("Unprepared prescribed_motion in launch_isph_wall_velocity! requires `step`"))
        prepare_prescribed_mdbc!(prescribed_motion, step, Float64(fraction))
    end
    slot = Int32(prepared ? coefficient_slot : 1)
    mirror = mirror_wall_viscosity(boundary_mode)
    free_slip = free_slip_wall_viscosity(boundary_mode)
    @cuda always_inline=always_inline threads=threads blocks=cld(nghost, threads) isph_mdbc_wall_velocity_kernel!(
        boundary_data, Position, Velocity, GhostPoints, GhostNormals, GhostIndex, ParticleType,
        GroupMarker, CellStart, grid, SimKernel, T(SimConstants.m₀), T(SimConstants.ρ₀),
        T(SimConstants.dx), prescribed_motion, slot, floating_state,
        compact_ghosts, Val(mirror), Val(free_slip), Val(partitioned), periodicity,
    )
    return nothing
end

function launch_isph_refresh_moving_ghosts!(
    GhostPoints, GhostNormals, GhostIndex, Position, ParticleType, GroupMarker;
    prescribed_motion = nothing, coefficient_slot::Integer = 1,
    compact_ghosts::Val = Val(false), threads::Int = 128,
)
    nghost = length(GhostIndex)
    nghost == 0 && return nothing
    @cuda threads=threads blocks=cld(nghost, threads) isph_refresh_moving_ghosts_kernel!(
        GhostPoints, GhostNormals, GhostIndex, Position, ParticleType, GroupMarker,
        prescribed_motion, Int32(coefficient_slot), compact_ghosts,
    )
    return nothing
end

function launch_isph_viscous!(
    Acc, ws::PPEWorkspace{T}, Position, Velocity, ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, SimConstants, visc::SPHViscosity;
    boundary_forces::Bool = false, GroupMarker = nothing, open_boundary = nothing,
    periodicity = nothing,
    WallCellStart = nothing, WallRowMask = nothing, n_fluid_dev = nothing, n_fluid::Int = -1,
    has_active_walls::Bool = true,
    sph_clip::Bool = false,
    fastmath::Bool = true, always_inline::Bool = true,
    boundary_mode::MDBCMode = NoMDBC(),
    boundary_data = nothing,
    GhostPoints = nothing, GhostNormals = nothing, GhostIndex = nothing,
    BoundarySlot = nothing,
    compact_ghosts::Val = Val(false),
    prescribed_motion = nothing, prepared::Bool = false, coefficient_slot::Integer = 1,
    fraction::Real = 0.0, step = nothing, floating_state = nothing,
    viscous_scale::Real = 1.0,
    threads::Int = 128,
) where {D, T}
    n = length(Position)
    partitioned = WallCellStart !== nothing && n_fluid_dev !== nothing
    launch_nf = (partitioned && 0 <= n_fluid <= n) ? n_fluid : n
    fluid_blocks = cld(launch_nf, threads)
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    use_ghost_vel = mirror_wall_viscosity(boundary_mode) || free_slip_wall_viscosity(boundary_mode)
    active_bdata = nothing
    if use_ghost_vel
        if !(visc isa ZeroViscosity)
            has_ghosts = GhostPoints !== nothing && GhostNormals !== nothing && GhostIndex !== nothing
            if has_ghosts
                bdata = boundary_data
                if bdata === nothing
                    if compact_ghosts isa Val{true} && BoundarySlot === nothing
                        throw(ArgumentError("Compact ghost velocity mirroring requires BoundarySlot or boundary_data"))
                    end
                    nb = compact_ghosts isa Val{true} ? length(GhostIndex) : n
                    bdata = (;
                        active = CUDA.ones(Bool, nb),
                        velocity = CUDA.zeros(SVector{D, T}, nb),
                        tangent_velocity = CUDA.zeros(SVector{D, T}, nb),
                        slots = compact_ghosts isa Val{true} ? BoundarySlot : nothing,
                    )
                end
                launch_isph_wall_velocity!(
                    bdata, Position, Velocity, GhostPoints, GhostNormals, GhostIndex,
                    ParticleType, CellStart, grid, SimKernel, SimConstants;
                    boundary_mode, compact_ghosts, GroupMarker, prescribed_motion,
                    prepared, coefficient_slot, fraction, step, floating_state, periodicity,
                    partitioned, fastmath, always_inline, threads,
                )
                active_bdata = bdata
            elseif boundary_data !== nothing
                active_bdata = boundary_data
            else
                throw(ArgumentError("$(typeof(boundary_mode)) viscous ghost-velocity mirroring requires either precomputed boundary_data or GhostPoints, GhostNormals, and GhostIndex."))
            end
        end
    elseif boundary_mode isa NoMDBC && boundary_data !== nothing
        active_bdata = boundary_data
    end
    fm = _use_fastmath(fastmath, T)
    if visc isa LaminarSPS && length(ws.strain_rate) == n && fluid_blocks > 0
        cs_dx2 = T((Float64(visc.SmagorinskyConstant) * Float64(SimConstants.dx))^2)
        @cuda always_inline=always_inline fastmath=fm threads=threads blocks=fluid_blocks isph_sps_strain_kernel!(
            ws.strain_rate, Position, Velocity, ParticleType, GroupMarker, CellStart,
            WallCellStart, WallRowMask, partitioned ? n_fluid_dev : nothing, grid,
            SimKernel, T(SimConstants.m₀), T(SimConstants.ρ₀), cs_dx2, active_bdata, open_cfg, periodicity,
        )
    end
    grav = _gravity_vec(Val(D), T, T(SimConstants.g))
    vscale = T(viscous_scale)
    clip_val = Val(sph_clip && D == 3 && periodicity === nothing)
    if partitioned
        if fluid_blocks > 0
            @cuda always_inline=always_inline fastmath=fm threads=threads blocks=fluid_blocks isph_viscous_kernel!(
                Acc, Position, Velocity, ParticleType, GroupMarker, CellStart,
                WallCellStart, WallRowMask, n_fluid_dev, grid, SimKernel, visc,
                ws.strain_rate, T(SimConstants.m₀), T(SimConstants.ρ₀), T(SimConstants.c₀), T(SimConstants.dx),
                grav, boundary_forces, active_bdata, open_cfg, periodicity, vscale, Val(1), clip_val,
            )
        end
        if has_active_walls || boundary_forces
            launch_nw = (0 <= n_fluid <= n) ? (n - n_fluid) : n
            if launch_nw > 0
                @cuda always_inline=always_inline fastmath=fm threads=threads blocks=cld(launch_nw, threads) isph_viscous_kernel!(
                    Acc, Position, Velocity, ParticleType, GroupMarker, CellStart,
                    WallCellStart, WallRowMask, n_fluid_dev, grid, SimKernel, visc,
                    ws.strain_rate, T(SimConstants.m₀), T(SimConstants.ρ₀), T(SimConstants.c₀), T(SimConstants.dx),
                    grav, boundary_forces, active_bdata, open_cfg, periodicity, one(T), Val(2), clip_val,
                )
            end
        end
    else
        @cuda always_inline=always_inline fastmath=fm threads=threads blocks=cld(n, threads) isph_viscous_kernel!(
            Acc, Position, Velocity, ParticleType, GroupMarker, CellStart,
            nothing, nothing, nothing, grid, SimKernel, visc,
            ws.strain_rate, T(SimConstants.m₀), T(SimConstants.ρ₀), T(SimConstants.c₀), T(SimConstants.dx),
            grav, boundary_forces, active_bdata, open_cfg, periodicity, vscale, Val(0), clip_val,
        )
    end
    return active_bdata
end

# Implicit viscous predictor (θ-method): solves the diagonally dominant SPD system
# (I + θ ν Δt (-L)) v* = vⁿ + Δt (a_nonvisc + (1 - θ) ν L vⁿ) at xⁿ with fixed Jacobi sweeps,
# then updates fluid Acceleration = (v* - vⁿ)/Δt and Position = wrap(xⁿ + Δt v*).
function isph_implicit_viscous_rhs_kernel!(
    VelRHS::CuDeviceVector{SVector{D, T}},
    Velocity::CuDeviceVector{SVector{D, T}},
    Acc::CuDeviceVector{SVector{D, T}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    n_fluid_dev,
    dt::T,
    open_cfg,
) where {D, T}
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Velocity)))
    i <= n_lim || return nothing
    @inbounds begin
        if n_fluid_dev === nothing || open_cfg !== nothing
            Int32(ParticleType[i]) == Int32(Fluid) || return nothing
        end
        grpi = _group_at(GroupMarker, i)
        if _is_inlet_buffer(open_cfg, grpi)
            VelRHS[i] = _inlet_velocity(open_cfg, Val(D), T)
        elseif _is_outlet_buffer(open_cfg, grpi)
            VelRHS[i] = Velocity[i]
        else
            VelRHS[i] = Velocity[i] + dt * Acc[i]
        end
    end
    return nothing
end

function isph_implicit_viscous_jacobi_kernel!(
    VelOut::CuDeviceVector{SVector{D, T}},
    VelIn::CuDeviceVector{SVector{D, T}},
    WallVel::CuDeviceVector{SVector{D, T}},
    VelRHS::CuDeviceVector{SVector{D, T}},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    WallCellStart,
    WallRowMask,
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    theta_nu_dt_neg2_vol0::T,
    boundary_data,
    open_cfg,
    per,
    ::Val{Partitioned},
    ::Val{SphClip},
) where {D, T, TP, Partitioned, SphClip}
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Position)))
    i <= n_lim || return nothing
    @inbounds begin
        if !Partitioned
            Int32(ParticleType[i]) == Int32(Fluid) || return nothing
        end
        if open_cfg !== nothing && !_is_interior_fluid(open_cfg, Int32(Fluid), _group_at(GroupMarker, i))
            VelOut[i] = VelRHS[i]
            return nothing
        end
        xi = Position[i]
        grid = load_grid(gridarg)
        R = typeof(grid).parameters[2]
        fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
        H_p = TP(SimKernel.H)
        Hinv_p = TP(SimKernel.H⁻¹)
        inv_s = bin_scale(grid, Hinv_p)
        use_clip = SphClip && (D == 3) && (per === nothing)
        clip_δ = use_clip ? clip_overflow(gridarg, T) : zero(T)
        s = use_clip ? cell_size(grid, SimKernel.H) : zero(T)
        nx = grid.dims[1]
        ny = D == 3 ? grid.dims[2] : Int32(1)
        dz_lo = D == 3 ? Int32(-R) : Int32(0)
        dz_hi = D == 3 ? Int32(R) : Int32(0)
        w_sum = zero(T)
        wv_sum = zero(SVector{D, T})
        nimg = _periodic_shift_count(per)
        for img in Int32(1):nimg
            ok, sh = _periodic_shift(xi, H_p, per, img)
            ok || continue
            xq = xi + sh
            cg = cell_coords(xq, inv_s)
            c = linear_cell(grid, cg)
            rel = use_clip ? SVector{D, T}(xq - cell_anchor(cg, s, TP)) : zero(SVector{D, T})
            rel_ok = use_clip ? _rel_finite(rel) : false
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
                        end
                        xij = SVector{D, T}(xq - Position[j])
                        d2 = sum(abs2, xij)
                        (zero(T) < d2 < SimKernel.H²) || continue
                        w = _ppe_pair_weight(SimKernel, xij, d2, theta_nu_dt_neg2_vol0)
                        vj = (Partitioned || ptj == Int32(Fluid)) ? VelIn[j] : _viscous_velocity(boundary_data, WallVel, ptj, j)
                        w_sum += w
                        wv_sum += w * vj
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
                            w = _ppe_pair_weight(SimKernel, xij, d2, theta_nu_dt_neg2_vol0)
                            w_sum += w
                            wv_sum += w * _viscous_velocity(boundary_data, WallVel, ptj, j)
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
                                w = _ppe_pair_weight(SimKernel, xij, d2, theta_nu_dt_neg2_vol0)
                                w_sum += w
                                wv_sum += w * _viscous_velocity(boundary_data, WallVel, ptj, j)
                            end
                        end
                    end
                end
            end
        end
        VelOut[i] = (VelRHS[i] + wv_sum) * inv(one(T) + w_sum)
    end
    return nothing
end

function isph_implicit_viscous_finalize_kernel!(
    Position::CuDeviceVector{SVector{D, TP}},
    Velocity::CuDeviceVector{SVector{D, T}},
    Acc::CuDeviceVector{SVector{D, T}},
    VelRHS::CuDeviceVector{SVector{D, T}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    n_fluid_dev,
    dt::T,
    inv_dt::T,
    open_cfg,
    per,
) where {D, T, TP}
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, Int32(length(Position)))
    i <= n_lim || return nothing
    @inbounds begin
        if n_fluid_dev === nothing || open_cfg !== nothing
            Int32(ParticleType[i]) == Int32(Fluid) || return nothing
        end
        grpi = _group_at(GroupMarker, i)
        if _is_inlet_buffer(open_cfg, grpi)
            v_in = _inlet_velocity(open_cfg, Val(D), T)
            Velocity[i] = v_in
            Position[i] = wrap_periodic_position(Position[i] + SVector{D, TP}(dt * v_in), per)
        elseif _is_outlet_buffer(open_cfg, grpi)
            v_out = Velocity[i]
            Position[i] = wrap_periodic_position(Position[i] + SVector{D, TP}(dt * v_out), per)
        else
            v_star = Velocity[i]
            Acc[i] = Acc[i] + (v_star - VelRHS[i]) * inv_dt
            Position[i] = wrap_periodic_position(Position[i] + SVector{D, TP}(dt * v_star), per)
        end
    end
    return nothing
end

function launch_isph_implicit_viscous!(
    Position,
    Velocity::CuVector{SVector{D, T}},
    Acc::CuVector{SVector{D, T}},
    VelTmp::CuVector{SVector{D, T}},
    VelRHS::CuVector{SVector{D, T}},
    ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, SimConstants, nu::Real,
    theta::Real, dt::T, n_iters::Int;
    GroupMarker = nothing, open_boundary = nothing, periodicity = nothing,
    WallCellStart = nothing, WallRowMask = nothing,
    n_fluid_dev = nothing, n_fluid::Int = -1,
    boundary_data = nothing,
    sph_clip::Bool = false, fastmath::Bool = true, always_inline::Bool = true,
    threads::Int = 128,
) where {D, T}
    theta_clamped = clamp(Float64(theta), 0.0, 1.0)
    if n_iters <= 0 || nu <= 0 || theta_clamped <= 0.0 || dt <= zero(T)
        return launch_isph_predictor_update!(
            Position, Velocity, Acc, ParticleType, dt;
            GroupMarker, open_boundary, periodicity, n_fluid_dev, n_fluid, threads,
        )
    end
    n = length(Position)
    partitioned = WallCellStart !== nothing && n_fluid_dev !== nothing
    launch_nf = (partitioned && 0 <= n_fluid <= n) ? n_fluid : n
    launch_nf == 0 && return nothing
    thr = _warp_threads(threads)
    fblocks = max(1, cld(launch_nf, thr))
    m0 = T(SimConstants.m₀)
    rho0 = T(SimConstants.ρ₀)
    coeff = -T(2) * T(theta_clamped) * T(nu) * dt * (m0 / rho0)
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    fm = _use_fastmath(fastmath, T)
    clip_val = Val(sph_clip && D == 3 && periodicity === nothing)
    part_val = Val(partitioned)
    @cuda threads=thr blocks=fblocks isph_implicit_viscous_rhs_kernel!(
        VelRHS, Velocity, Acc, ParticleType, GroupMarker,
        partitioned ? n_fluid_dev : nothing, dt, open_cfg,
    )
    # Ping-pong fluid entries between Velocity and VelTmp so the final iterate always lands in Velocity.
    # Wall indices of Velocity are never written and serve as read-only WallVel on every sweep.
    v_in = VelRHS
    v_out = isodd(n_iters) ? Velocity : VelTmp
    for k in 1:n_iters
        if k > 1
            v_in = v_out
            v_out = (v_out === Velocity) ? VelTmp : Velocity
        end
        @cuda always_inline=always_inline fastmath=fm threads=thr blocks=fblocks isph_implicit_viscous_jacobi_kernel!(
            v_out, v_in, Velocity, VelRHS, Position, ParticleType, GroupMarker, CellStart,
            partitioned ? WallCellStart : nothing, partitioned ? WallRowMask : nothing,
            partitioned ? n_fluid_dev : nothing,
            grid, SimKernel, coeff, boundary_data, open_cfg, periodicity, part_val, clip_val,
        )
    end
    @cuda threads=thr blocks=fblocks isph_implicit_viscous_finalize_kernel!(
        Position, Velocity, Acc, VelRHS, ParticleType, GroupMarker,
        partitioned ? n_fluid_dev : nothing, dt, inv(dt), open_cfg, periodicity,
    )
    return nothing
end

function launch_isph_predictor_update!(
    Position, Velocity, Acc, ParticleType, dt::T;
    GroupMarker = nothing, open_boundary = nothing, periodicity = nothing,
    n_fluid_dev = nothing, n_fluid::Int = -1, device_dt = nothing, trapezoidal::Bool = false, threads::Int = 128,
) where {T}
    n = length(Position)
    launch_n = (n_fluid_dev !== nothing && 0 <= n_fluid <= n) ? n_fluid : n
    launch_n == 0 && return nothing
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    @cuda threads=threads blocks=cld(launch_n, threads) isph_predictor_update_kernel!(
        Position, Velocity, Acc, ParticleType, GroupMarker, n_fluid_dev, dt, device_dt, open_cfg, periodicity, trapezoidal,
    )
    return nothing
end

function launch_isph_corrector_update!(
    Position, Velocity, AccProj, ParticleType, dt::T;
    GroupMarker = nothing, open_boundary = nothing, periodicity = nothing,
    n_fluid_dev = nothing, n_fluid::Int = -1, device_dt = nothing, threads::Int = 128,
) where {T}
    n = length(Position)
    launch_n = (n_fluid_dev !== nothing && 0 <= n_fluid <= n) ? n_fluid : n
    launch_n == 0 && return nothing
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    @cuda threads=threads blocks=cld(launch_n, threads) isph_corrector_update_kernel!(
        Position, Velocity, AccProj, ParticleType, GroupMarker, n_fluid_dev, dt, device_dt, open_cfg, periodicity,
    )
    return nothing
end

function launch_ppe_geometric_free_surface!(
    ws::PPEWorkspace{T}, Position, ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, m0::T, rho0::T;
    lambda_low::Real = 0.20, lambda_high::Real = 0.75,
    GroupMarker = nothing, open_boundary = nothing,
    periodicity = nothing,
    WallCellStart = nothing, WallRowMask = nothing, CellID = nothing,
    n_fluid_dev = nothing, n_fluid::Int = -1,
    sph_clip::Bool = false, fastmath::Bool = true, always_inline::Bool = true,
    threads::Int = 128,
) where {D, T}
    n = length(Position)
    n == 0 && return nothing
    if length(ws.lambda_min) < n
        ws.lambda_min = CUDA.ones(T, n)
    end
    if length(ws.fs_normal) < D * n
        ws.fs_normal = CUDA.zeros(T, D * n)
    end
    partitioned = WallCellStart !== nothing && n_fluid_dev !== nothing
    launch_n = (partitioned && 0 <= n_fluid <= n) ? n_fluid : n
    launch_n == 0 && return nothing
    thr = _warp_threads(threads)
    vol0 = m0 / rho0
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    clip_val = Val(sph_clip && D == 3 && periodicity === nothing)
    ws_part = partitioned ? WallCellStart : nothing
    wm_part = partitioned ? WallRowMask : nothing
    nf_part = partitioned ? n_fluid_dev : nothing
    blocks = cld(launch_n, thr)
    fm = _use_fastmath(fastmath, T)
    @cuda always_inline=always_inline fastmath=fm threads=thr blocks=blocks ppe_geometric_fs_step1_kernel!(
        ws.free_surface, ws.lambda_min, ws.fs_normal, Position, ParticleType, GroupMarker,
        CellStart, ws_part, wm_part, CellID, nf_part, grid, SimKernel, vol0,
        T(lambda_low), T(lambda_high), open_cfg, periodicity, clip_val,
    )
    @cuda always_inline=always_inline fastmath=fm threads=thr blocks=blocks ppe_geometric_fs_step2_kernel!(
        ws.free_surface, ws.fs_normal, Position, ParticleType,
        CellStart, ws_part, wm_part, CellID, nf_part, grid, SimKernel, periodicity, clip_val,
    )
    return nothing
end

function launch_ppe_rhs!(
    ws::PPEWorkspace{T}, Position, Velocity, ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, m0::T, rho0::T, dt::T;
    Density = ws.b, free_surface::Bool = false, precomputed_fs::Bool = false,
    free_surface_threshold::Real = 0.75,
    density_invariant::Bool = false, density_relaxation::Real = 0.01,
    kernel_gradient_renormalization::Bool = false,
    renormalization_min_eigenvalue::Real = 0.25,
    update_density::Bool = false, g::Real = zero(T),
    GroupMarker = nothing, open_boundary = nothing,
    periodicity = nothing,
    WallCellStart = nothing, WallRowMask = nothing, CellID = nothing,
    n_fluid_dev = nothing, n_fluid::Int = -1,
    sph_clip::Bool = false, fastmath::Bool = true, always_inline::Bool = true,
    accumulate_stats::Bool = false,
    incremental::Bool = false,
    geo_fs::Bool = false,
    lambda_low::Real = 0.20,
    lambda_high::Real = 0.75,
    wall_stamp = nothing,
    stamp_val::Int32 = Int32(0),
    device_dt = nothing,
    step_f64 = nothing,
    step_i32 = nothing,
    mirror_wall_velocity::Bool = false,
    _row_masks = nothing,
    _initial_apply = nothing,
    threads::Int = 128,
) where {D, T}
    (isfinite(renormalization_min_eigenvalue) && renormalization_min_eigenvalue > 0) ||
        throw(ArgumentError("ISPH renormalization_min_eigenvalue must be finite and positive, got $renormalization_min_eigenvalue"))
    n = length(Position)
    partitioned = WallCellStart !== nothing && n_fluid_dev !== nothing
    launch_n = (partitioned && 0 <= n_fluid <= n) ? n_fluid : n
    launch_n == 0 && return nothing
    thr = _warp_threads(threads)
    g_T = T(g)
    grav = _gravity_vec(Val(D), T, g_T)
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    fm = _use_fastmath(fastmath, T)
    clip_val = Val(sph_clip && D == 3 && periodicity === nothing)
    renorm_val = Val(kernel_gradient_renormalization)
    min_eig_T = T(renormalization_min_eigenvalue)
    dt_arg = device_dt === nothing ? dt : zero(T)
    inv_dt_arg = device_dt === nothing ? inv(dt) : one(T)
    if geo_fs
        if length(ws.lambda_min) < n
            ws.lambda_min = CUDA.ones(T, n)
        end
        if length(ws.fs_normal) < D * n
            ws.fs_normal = CUDA.zeros(T, D * n)
        end
    end
    @cuda always_inline=always_inline fastmath=fm threads=thr blocks=cld(launch_n, thr) ppe_rhs_kernel!(
        ws.b, ws.diag, ws.free_surface, Density, Position, Velocity, ParticleType, GroupMarker,
        CellStart, partitioned ? WallCellStart : nothing, partitioned ? WallRowMask : nothing,
        CellID, partitioned ? n_fluid_dev : nothing, grid, SimKernel, m0, rho0, dt_arg, inv_dt_arg,
        g_T, grav, free_surface, precomputed_fs, T(free_surface_threshold), density_invariant,
        T(density_relaxation), update_density, open_cfg, periodicity,
        accumulate_stats ? ws.pcg_scalars : nothing,
        accumulate_stats ? ws.pcg_flags : nothing,
        clip_val, renorm_val, min_eig_T, incremental,
        geo_fs ? Val(true) : Val(false),
        geo_fs ? ws.lambda_min : nothing,
        geo_fs ? ws.fs_normal : nothing,
        geo_fs ? T(lambda_low) : zero(T),
        geo_fs ? T(lambda_high) : zero(T),
        wall_stamp, stamp_val,
        device_dt,
        step_f64,
        step_i32,
        mirror_wall_velocity,
        _row_masks,
        _initial_apply,
    )
    return nothing
end

function launch_ppe_apply!(
    y, x, ws::PPEWorkspace{T}, Position, ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, m0::T, rho0::T;
    gauge::T = T(1e-6), free_surface::Bool = false,
    GroupMarker = nothing, open_boundary = nothing,
    periodicity = nothing,
    CellID = nothing, n_fluid_dev = nothing, n_fluid::Int = -1,
    partitioned::Bool = (n_fluid_dev !== nothing),
    sph_clip::Bool = false, fastmath::Bool = true, always_inline::Bool = true,
    use_device_state::Bool = false,
    threads::Int = 128,
) where {D, T}
    n = length(Position)
    launch_n = (partitioned && 0 <= n_fluid <= n) ? n_fluid : n
    launch_n == 0 && return nothing
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    neg2_vol0 = -T(2) * (m0 / rho0)
    fm = _use_fastmath(fastmath, T)
    clip_val = Val(sph_clip && D == 3 && periodicity === nothing)
    @cuda always_inline=always_inline fastmath=fm threads=threads blocks=cld(launch_n, threads) ppe_apply_kernel!(
        y, x, ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
        partitioned ? n_fluid_dev : nothing, grid, SimKernel, neg2_vol0, gauge, free_surface,
        open_cfg, periodicity,
        use_device_state ? ws.pcg_scalars : nothing,
        use_device_state ? ws.pcg_flags : nothing,
        Val(partitioned), clip_val,
    )
    return nothing
end

# Backward-compatible 9-arg signature without `ws` (used by standalone callers)
function launch_ppe_apply!(
    y, x, Position, ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, m0::T, rho0::T;
    gauge::T = T(1e-6), GroupMarker = nothing, open_boundary = nothing,
    periodicity = nothing, fastmath::Bool = true, always_inline::Bool = true,
    threads::Int = 128,
) where {D, T}
    n = length(Position)
    dummy_fs = CUDA.zeros(UInt8, n)
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    neg2_vol0 = -T(2) * (m0 / rho0)
    fm = _use_fastmath(fastmath, T)
    @cuda always_inline=always_inline fastmath=fm threads=threads blocks=cld(n, threads) ppe_apply_kernel!(
        y, x, dummy_fs, Position, ParticleType, GroupMarker, CellStart, nothing, nothing, grid,
        SimKernel, neg2_vol0, gauge, false, open_cfg, periodicity, nothing, nothing,
        Val(false), Val(false),
    )
    return nothing
end

function launch_isph_open_inlet_pressure!(
    Pressure, Position, ParticleType, GroupMarker, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, SimConstants, open_boundary;
    clamp_negative::Bool = false, n_fluid_dev = nothing, n_fluid::Int = -1,
    partitioned::Bool = (n_fluid_dev !== nothing),
    fastmath::Bool = true, always_inline::Bool = true, threads::Int = 128,
) where {D, T}
    open_boundary === nothing && return nothing
    flow = hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary
    n = length(Position)
    launch_n = (partitioned && 0 <= n_fluid <= n) ? n_fluid : n
    launch_n == 0 && return nothing
    g_T = T(SimConstants.g)
    grav = _gravity_vec(Val(D), T, g_T)
    fm = _use_fastmath(fastmath, T)
    @cuda always_inline=always_inline fastmath=fm threads=threads blocks=cld(launch_n, threads) isph_open_inlet_pressure_kernel!(
        Pressure, Position, ParticleType, GroupMarker, CellStart,
        partitioned ? n_fluid_dev : nothing, grid, SimKernel,
        T(SimConstants.ρ₀), g_T, grav, clamp_negative, flow, Val(partitioned),
    )
    return nothing
end

function launch_isph_open_boundary_values!(
    Velocity, Pressure, Position, ParticleType, GroupMarker, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, SimConstants, open_boundary;
    partitioned::Bool = false, fastmath::Bool = true, always_inline::Bool = true,
    threads::Int = 128,
) where {D, T}
    open_boundary === nothing && return nothing
    flow = hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary
    n = length(Position)
    fm = _use_fastmath(fastmath, T)
    @cuda always_inline=always_inline fastmath=fm threads=threads blocks=cld(n, threads) isph_open_boundary_values_kernel!(
        Velocity, Pressure, Position, ParticleType, GroupMarker, CellStart, grid, SimKernel,
        T(SimConstants.ρ₀), T(SimConstants.g), flow, Val(partitioned),
    )
    return nothing
end

function launch_adami_wall_pressure!(
    Pressure, Position, ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, SimConstants;
    clamp_negative::Bool = false, periodicity = nothing,
    WallAcceleration = nothing,
    Velocity = nothing, GroupMarker = nothing, step = nothing,
    motion = nothing, prescribed_motion = nothing,
    prepared::Bool = false, coefficient_slot::Integer = 1, fraction::Real = 0.0,
    floating_state = nothing,
    CellID = nothing, n_fluid_dev = nothing, n_fluid::Int = -1,
    partitioned::Bool = (n_fluid_dev !== nothing),
    sph_clip::Bool = false, fastmath::Bool = true, always_inline::Bool = true,
    wall_stamp = nothing, stamp_val::Int32 = Int32(0),
    threads::Int = 128,
) where {D, T}
    n = length(Position)
    if WallAcceleration !== nothing && length(WallAcceleration) != n
        throw(DimensionMismatch("WallAcceleration length ($(length(WallAcceleration))) must match particle count ($n)"))
    end
    active_motion = (motion !== nothing && (!hasproperty(motion, :active) || motion.active)) ? motion : nothing
    if active_motion !== nothing && (step === nothing || Velocity === nothing || GroupMarker === nothing)
        throw(ArgumentError("motion wall acceleration in launch_adami_wall_pressure! requires `step`, `Velocity`, and `GroupMarker`"))
    end
    if !prepared && prescribed_motion !== nothing
        step === nothing && throw(ArgumentError("Unprepared prescribed_motion in launch_adami_wall_pressure! requires `step`"))
        prepare_prescribed_mdbc!(prescribed_motion, step, Float64(fraction))
    end
    launch_n = (partitioned && 0 <= n_fluid <= n) ? (n - n_fluid) : n
    launch_n == 0 && return nothing
    slot = Int32(prepared ? coefficient_slot : 1)
    eff_step = (step === nothing && floating_state !== nothing) ? HostStep(zero(T), 0.0) : step
    grav = _gravity_vec(Val(D), T, T(SimConstants.g))
    clip_val = Val(sph_clip && D == 3 && periodicity === nothing)
    fm = _use_fastmath(fastmath, T)
    @cuda always_inline=always_inline fastmath=fm threads=threads blocks=cld(launch_n, threads) adami_wall_pressure_kernel!(
        Pressure, Position, ParticleType, CellStart, CellID,
        partitioned ? n_fluid_dev : nothing, grid, SimKernel,
        T(SimConstants.ρ₀), grav, clamp_negative,
        WallAcceleration, Velocity, GroupMarker, eff_step,
        active_motion, prescribed_motion, slot, floating_state, periodicity,
        Val(partitioned), clip_val, wall_stamp, stamp_val,
    )
    return nothing
end

function launch_ppe_project!(
    AccProj, Pressure, Position, ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, m0::T, rho0::T;
    AccTotal = AccProj, pressure_gradient::Symbol = :symmetric,
    boundary_pressure_bc::Symbol = :neumann,
    kernel_gradient_renormalization::Bool = false,
    renormalization_min_eigenvalue::Real = 0.25,
    boundary_forces::Bool = false,
    accumulate_total::Bool = false, GroupMarker = nothing, open_boundary = nothing,
    periodicity = nothing,
    WallCellStart = nothing, WallRowMask = nothing, CellID = nothing,
    n_fluid_dev = nothing, n_fluid::Int = -1,
    has_active_walls::Bool = true,
    fluid_only::Bool = false,
    wall_only::Bool = false,
    free_surface_mask = nothing,
    _row_masks = nothing,
    sph_clip::Bool = false, fastmath::Bool = true, always_inline::Bool = true,
    threads::Int = 128,
) where {D, T}
    (isfinite(renormalization_min_eigenvalue) && renormalization_min_eigenvalue > 0) ||
        throw(ArgumentError("ISPH renormalization_min_eigenvalue must be finite and positive, got $renormalization_min_eigenvalue"))
    n = length(Position)
    partitioned = WallCellStart !== nothing && n_fluid_dev !== nothing
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    fm = _use_fastmath(fastmath, T)
    clip_val = Val(sph_clip && D == 3 && periodicity === nothing)
    renorm_val = Val(kernel_gradient_renormalization)
    min_eig_T = T(renormalization_min_eigenvalue)
    if partitioned
        if !wall_only
            launch_nf = (0 <= n_fluid <= n) ? n_fluid : n
            if launch_nf > 0
                @cuda always_inline=always_inline fastmath=fm threads=threads blocks=cld(launch_nf, threads) ppe_project_kernel!(
                    AccProj, AccTotal, Pressure, Position, ParticleType, GroupMarker, CellStart,
                    WallCellStart, WallRowMask, CellID, n_fluid_dev, grid,
                    SimKernel, m0, rho0, pressure_gradient === :difference,
                    boundary_pressure_bc === :adami, boundary_forces, accumulate_total, open_cfg, periodicity,
                    Val(1), clip_val, renorm_val, min_eig_T, free_surface_mask, _row_masks,
                )
            end
        end
        if !fluid_only && (has_active_walls || boundary_forces)
            launch_nw = (0 <= n_fluid <= n) ? (n - n_fluid) : n
            if launch_nw > 0
                @cuda always_inline=always_inline fastmath=fm threads=threads blocks=cld(launch_nw, threads) ppe_project_kernel!(
                    AccProj, AccTotal, Pressure, Position, ParticleType, GroupMarker, CellStart,
                    WallCellStart, WallRowMask, CellID, n_fluid_dev, grid,
                    SimKernel, m0, rho0, pressure_gradient === :difference,
                    boundary_pressure_bc === :adami, boundary_forces, accumulate_total, open_cfg, periodicity,
                    Val(2), clip_val, Val(false), min_eig_T, nothing,
                )
            end
        end
    else
        mode_val = fluid_only ? Val(1) : (wall_only ? Val(2) : Val(0))
        r_val = wall_only ? Val(false) : renorm_val
        fs_arg = wall_only ? nothing : free_surface_mask
        @cuda always_inline=always_inline fastmath=fm threads=threads blocks=cld(n, threads) ppe_project_kernel!(
            AccProj, AccTotal, Pressure, Position, ParticleType, GroupMarker, CellStart,
            nothing, nothing, CellID, nothing, grid,
            SimKernel, m0, rho0, pressure_gradient === :difference,
            boundary_pressure_bc === :adami, boundary_forces, accumulate_total, open_cfg, periodicity,
            mode_val, clip_val, r_val, min_eig_T, fs_arg,
        )
    end
    return nothing
end

"""
    launch_isph_shift!(Shift, VelShift, ws, Position, Velocity, ParticleType,
                       CellStart, grid, SimKernel, m0, rho0, shift_coeff, max_shift;
                       free_surface = false, velocity_correction = true,
                       wall_normal_projection = true, GroupMarker = nothing,
                       open_boundary = nothing, periodicity = nothing,
                       WallCellStart = nothing, WallRowMask = nothing,
                       n_fluid_dev = nothing, n_fluid = -1,
                       fastmath = true, always_inline = true, threads = 128)

Compute and apply 2nd-order accurate Lind et al. (2012) Fickian particle
shifting for ISPH fluid particles: shifts `Position` by `δxᵢ = -shift_coeff ∇Cᵢ`
(zeroed on free-surface particles when `free_surface = true`, with
clearance-aware solid wall-normal projection near boundary particles when
`wall_normal_projection = true` so inward normal shifting cannot cross inside
nominal wall clearance `Δx = (m₀/ρ₀)^(1/D)`, and magnitude clamping
`‖δxᵢ‖ ≤ max_shift`) and remaps `Velocity` via the 1st-order Taylor expansion
`vᵢ ← vᵢ + (∇vᵢ) ⋅ δxᵢ` using the Bonet-Lok renormalized gradient `Gᵢ Bᵢ⁻¹`
when well-conditioned (2nd-order `O(‖δxᵢ‖²)` accurate).
"""
function launch_isph_shift!(
    Shift, VelShift, ws::PPEWorkspace{T}, Position, Velocity, ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, m0::T, rho0::T, shift_coeff::T, max_shift::T;
    free_surface::Bool = false,
    velocity_correction::Bool = true,
    wall_normal_projection::Bool = true,
    _overflow = nothing,
    GroupMarker = nothing,
    open_boundary = nothing,
    periodicity = nothing,
    WallCellStart = nothing,
    WallRowMask = nothing,
    n_fluid_dev = nothing,
    n_fluid::Int = -1,
    sph_clip::Bool = false,
    fastmath::Bool = true,
    always_inline::Bool = true,
    threads::Int = 128,
) where {D, T}
    n = length(Position)
    partitioned = WallCellStart !== nothing && n_fluid_dev !== nothing
    launch_n = (partitioned && 0 <= n_fluid <= n) ? n_fluid : n
    launch_n == 0 && return nothing
    blocks = cld(launch_n, threads)
    vol0_f64 = Float64(m0) / Float64(rho0)
    dx_nom = T(D == 2 ? sqrt(vol0_f64) : cbrt(vol0_f64))
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    vel_arg = (velocity_correction && Velocity !== nothing) ? Velocity : nothing
    vshift_arg = vel_arg === nothing ? nothing : (VelShift === nothing ? similar(Velocity) : VelShift)
    fm = _use_fastmath(fastmath, T)
    clip_val = Val(sph_clip && D == 3 && periodicity === nothing)
    @cuda always_inline=always_inline fastmath=fm threads=threads blocks=blocks isph_shift_kernel!(
        Shift, vshift_arg, ws.free_surface, Position, vel_arg, ParticleType, GroupMarker, CellStart,
        partitioned ? WallCellStart : nothing, partitioned ? WallRowMask : nothing,
        partitioned ? n_fluid_dev : nothing, grid,
        SimKernel, m0, rho0, dx_nom, shift_coeff, max_shift, free_surface, wall_normal_projection,
        open_cfg, periodicity, clip_val,
    )
    apply_blocks = _overflow === nothing ? blocks : cld(max(launch_n, _overflow.n), threads)
    @cuda threads=threads blocks=apply_blocks isph_apply_shift_kernel!(
        Position, vel_arg, Shift, vshift_arg, ParticleType, GroupMarker,
        partitioned ? n_fluid_dev : nothing, open_cfg, periodicity, _overflow,
    )
    return nothing
end

# Backward-compatible 11-arg signature without positional `VelShift`/`Velocity`.
function launch_isph_shift!(
    Shift, ws::PPEWorkspace{T}, Position, ParticleType, CellStart, grid,
    SimKernel, m0::T, rho0::T, shift_coeff::T, max_shift::T;
    Velocity = nothing,
    VelShift = nothing,
    free_surface::Bool = false,
    velocity_correction::Bool = Velocity !== nothing,
    wall_normal_projection::Bool = true,
    GroupMarker = nothing,
    open_boundary = nothing,
    periodicity = nothing,
    WallCellStart = nothing,
    WallRowMask = nothing,
    n_fluid_dev = nothing,
    n_fluid::Int = -1,
    sph_clip::Bool = false,
    fastmath::Bool = true,
    always_inline::Bool = true,
    threads::Int = 128,
) where {T}
    return launch_isph_shift!(
        Shift, VelShift, ws, Position, Velocity, ParticleType, CellStart, grid,
        SimKernel, m0, rho0, shift_coeff, max_shift;
        free_surface, velocity_correction, wall_normal_projection, GroupMarker, open_boundary,
        periodicity, WallCellStart, WallRowMask, n_fluid_dev, n_fluid, sph_clip, fastmath, always_inline, threads,
    )
end

function _store_mg_meta_kernel!(meta_dev::CuDeviceVector{CoarseGridMeta{D}}, meta::CoarseGridMeta{D}) where {D}
    @inbounds meta_dev[1] = meta
    return nothing
end

function _compute_coarse_periodic(
    g::CellGrid{D, R, Rx}, dims::NTuple{D, Int32}, step::NTuple{D, Int32}, per, H::Real,
) where {D, R, Rx}
    if per === nothing
        return ntuple(_ -> false, Val(D)), ntuple(_ -> Int32(0), Val(D))
    elseif per isa PeriodicBox{D}
        p = ntuple(d -> dims[d] >= Int32(3), Val(D))
        return p, ntuple(_ -> Int32(0), Val(D))
    elseif per isa PeriodicBoundary{D}
        ax = Int(per.axis)
        p = ntuple(d -> d == ax && dims[d] >= Int32(3), Val(D))
        # Fine cell sizes: H/Rx along x (d == 1), H/R along y,z (d >= 2).
        coarse_h = ntuple(d -> Float64(H) * Float64(step[d]) / Float64(d == 1 ? Rx : R), Val(D))
        sh = ntuple(d -> (d == ax || !p[ax]) ? Int32(0) : round(Int32, Float64(per.translation[d]) / coarse_h[d]), Val(D))
        return p, sh
    else
        return ntuple(_ -> false, Val(D)), ntuple(_ -> Int32(0), Val(D))
    end
end

function _compute_coarse_meta(g::CellGrid{D, R, Rx}, ::Type{T}, mg_stride::Int, per = nothing, H::Real = one(T)) where {D, R, Rx, T}
    ad1 = max(1, Int(g.dims[1]) - 2 * Rx)
    ad2 = max(1, Int(g.dims[2]) - 2 * R)
    if D == 2
        cap = Int(_mg_sb_cap(T))
        nc1 = cld(ad1, Rx) * cld(ad2, R)
        S = if mg_stride > 0
            mg_stride
        elseif nc1 <= cap
            1
        elseif cld(ad1, 2 * Rx) * cld(ad2, 2 * R) <= cap
            2
        else
            4
        end
        step = (Int32(S * Rx), Int32(S * R))
        sh = (_pow2_shift(step[1]), _pow2_shift(step[2]))
        dims = (Int32(cld(ad1, Int(step[1]))), Int32(cld(ad2, Int(step[2]))))
        p_flags, s_shift = _compute_coarse_periodic(g, dims, step, per, H)
        return _make_coarse_meta(step, sh, dims, p_flags, s_shift)
    else
        ad3 = max(1, Int(g.dims[3]) - 2 * R)
        nc1 = cld(ad1, Rx) * cld(ad2, R) * cld(ad3, R)
        # In 3D, S = 1 already aggregates ~27-64 particles/cell; keep S = 1 up to 8192
        # coarse cells (covering ~250k-500k fluid particles) before switching to S = 2.
        S = mg_stride > 0 ? mg_stride : (nc1 <= 8192 ? 1 : 2)
        step = (Int32(S * Rx), Int32(S * R), Int32(S * R))
        sh = (_pow2_shift(step[1]), _pow2_shift(step[2]), _pow2_shift(step[3]))
        dims = (Int32(cld(ad1, Int(step[1]))), Int32(cld(ad2, Int(step[2]))), Int32(cld(ad3, Int(step[3]))))
        p_flags, s_shift = _compute_coarse_periodic(g, dims, step, per, H)
        return _make_coarse_meta(step, sh, dims, p_flags, s_shift)
    end
end

function _enqueue_chebyshev_apply!(
    ws::PPEWorkspace{T}, Position, ParticleType, GroupMarker, CellStart, CellID,
    nf_dev, grid, SimKernel, neg2_vol0::T, open_cfg, periodicity,
    scalars, flags, ::Val{TargetBank}, ::Val{InitD},
    ::Val{Partitioned}, ::Val{SphClip},
    fastmath::Bool, always_inline::Bool, thr::Int, fblocks::Int,
    cheb_degree::Int, cheb_alpha::T, cheb_beta::T,
) where {T, TargetBank, InitD, Partitioned, SphClip}
    theta = T(0.5) * (cheb_beta + cheb_alpha)
    delta = T(0.5) * (cheb_beta - cheb_alpha)
    sigma1 = theta / delta
    rho_prev = inv(sigma1)
    nsteps = max(2, cheb_degree)
    for s in 1:(nsteps - 1)
        rho_k = inv(T(2) * sigma1 - rho_prev)
        γ = rho_k * rho_prev
        ω = T(2) * rho_k / delta
        rho_prev = rho_k
        @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_kernel!(
            ws.Ad, ws.z, ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
            nf_dev, grid, SimKernel, neg2_vol0, zero(T), false, open_cfg, periodicity,
            scalars, flags, Val(Partitioned), Val(SphClip),
        )
        if s < nsteps - 1
            @cuda threads=thr blocks=fblocks cheb_step_kernel!(
                ws.z, ws.cheb_aux, ws.r, ws.Ad, ws.inv_diag, γ, ω, nf_dev, flags,
            )
        else
            @cuda threads=thr blocks=fblocks cheb_step_final_dot_kernel!(
                ws.z, ws.d, ws.cheb_aux, ws.r, ws.Ad, ws.inv_diag, γ, ω,
                nf_dev, scalars, flags, Val(TargetBank), Val(InitD),
            )
        end
    end
    return nothing
end

function _enqueue_mg_coarse_solve!(
    mg::CoarseGridWorkspace{D, T}, flags,
    mg_single_block::Bool, mg_blocks::Int,
    mg_coarse_iters::Int, alpha_c::T, beta_c::T,
    fastmath::Bool = false,
) where {D, T}
    off_stride = Int32(mg.capacity)
    fm = _use_fastmath(fastmath, T)
    if mg_single_block
        cap_val = Val(Int(_mg_sb_cap(T)))
        @cuda always_inline=true fastmath=fm threads=512 blocks=1 mg_coarse_solve_singleblock_kernel!(
            mg.u_c, mg.r_c, mg.diag, mg.inv_diag, mg.off, mg.meta_dev, off_stride,
            alpha_c, beta_c, Int32(mg_coarse_iters), flags, cap_val,
        )
    else
        theta = T(0.5) * (beta_c + alpha_c)
        delta = T(0.5) * (beta_c - alpha_c)
        inv_theta = inv(theta)
        sigma1 = theta / delta
        rho_prev = inv(sigma1)
        steps = max(0, mg_coarse_iters - 1)
        start_alt = isodd(steps)
        u_cur = start_alt ? mg.u_alt : mg.u_c
        u_nxt = start_alt ? mg.u_c : mg.u_alt
        @cuda threads=128 blocks=mg_blocks mg_cheb_init_kernel!(
            u_cur, mg.p_c, mg.r_c, mg.inv_diag, mg.meta_dev, inv_theta, flags,
        )
        for _ in 1:steps
            rho_k = inv(T(2) * sigma1 - rho_prev)
            γ = rho_k * rho_prev
            ω = T(2) * rho_k / delta
            rho_prev = rho_k
            @cuda always_inline=true fastmath=fm threads=128 blocks=mg_blocks mg_cheb_step_fused_kernel!(
                u_nxt, mg.p_c, u_cur, mg.r_c, mg.diag, mg.inv_diag, mg.off, mg.meta_dev, off_stride,
                γ, ω, flags,
            )
            u_cur, u_nxt = u_nxt, u_cur
        end
    end
    return nothing
end

function _enqueue_pcg_iter!(
    Pressure::CuVector{T}, ws::PPEWorkspace{T}, Position, ParticleType, GroupMarker,
    CellStart, CellID, nf_dev, grid, SimKernel, neg2_vol0::T, open_cfg, periodicity,
    scalars, flags, ::Val{CurBank}, ::Val{DParity}, ::Val{Partitioned}, ::Val{SphClip},
    fastmath::Bool, always_inline::Bool, thr::Int, fblocks::Int,
    precond_id::Int, cheb_degree::Int, cheb_alpha::T, cheb_beta::T,
    mg, mg_single_block::Bool, mg_blocks::Int, mg_coarse_iters::Int,
    mg_alpha::T, mg_beta::T, cache_mode::Int32, w_scale::T,
) where {T, CurBank, DParity, Partitioned, SphClip}
    nxt = _bank_next(Val(CurBank))
    d_cur  = DParity == 0 ? ws.d     : ws.d_alt
    d_prev = DParity == 0 ? ws.d_alt : ws.d
    if cache_mode == Int32(3)
        CellID = (; ids = CellID, masks = ws.row_masks)
    end
    # 1. Fused convergence check + d = z + β d_prev + SpMV + ⟨d, Ad⟩ + bank[nxt] zeroing
    if cache_mode == Int32(1)
        @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_dot_cached_kernel!(
            ws.Ad, d_cur, d_prev, ws.z, ws.diag, ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w, w_scale,
            ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
            nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
            scalars, flags, Val(CurBank), Val(Partitioned), Val(SphClip),
        )
    elseif cache_mode == Int32(2)
        @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_dot_cached_kernel!(
            ws.Ad, d_cur, d_prev, ws.z, ws.diag, ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w16, w_scale,
            ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
            nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
            scalars, flags, Val(CurBank), Val(Partitioned), Val(SphClip),
        )
    else
        @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_dot_kernel!(
            ws.Ad, d_cur, d_prev, ws.z, ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
            nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
            scalars, flags, Val(CurBank), Val(Partitioned), Val(SphClip),
        )
    end
    if precond_id == 1
        # :jacobi — fused p/r/z update + r2 & rz reductions
        @cuda threads=thr blocks=fblocks pcg_update_pr_z_kernel!(
            Pressure, ws.r, ws.z, d_cur, ws.Ad, ws.inv_diag, nf_dev, scalars, flags, Val(CurBank),
        )
    elseif precond_id == 2
        # :chebyshev — fused p/r/z0 update + Chebyshev recurrence reusing ws.Ad
        inv_theta = inv(T(0.5) * (cheb_beta + cheb_alpha))
        @cuda threads=thr blocks=fblocks pcg_update_pr_only_kernel!(
            Pressure, ws.r, ws.z, ws.cheb_aux, d_cur, ws.Ad, ws.inv_diag,
            nothing, nothing, inv_theta, nf_dev, scalars, flags, Val(CurBank), Val(1),
        )
        @cuda threads=1 blocks=1 pcg_check_residual_kernel!(scalars, flags, nxt)
        _enqueue_chebyshev_apply!(
            ws, Position, ParticleType, GroupMarker, CellStart, CellID,
            nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
            scalars, flags, nxt, Val(false), Val(Partitioned), Val(SphClip),
            fastmath, always_inline, thr, fblocks, cheb_degree, cheb_alpha, cheb_beta,
        )
    elseif precond_id == 4
        # :multigrid_additive — 1-SpMV SPD additive 2-level Schwarz (M^-1 = D^-1 + P A_c^-1 P^T)
        if !mg_single_block
            @cuda threads=128 blocks=mg_blocks mg_zero_rc_kernel!(mg.r_c, mg.meta_dev, flags)
        end
        @cuda threads=thr blocks=fblocks pcg_update_pr_only_kernel!(
            Pressure, ws.r, ws.z, nothing, d_cur, ws.Ad, ws.inv_diag,
            mg.coarse_id, mg.r_c, one(T), nf_dev, scalars, flags, Val(CurBank), Val(2),
        )
        @cuda threads=1 blocks=1 pcg_check_residual_kernel!(scalars, flags, nxt)
        _enqueue_mg_coarse_solve!(mg, flags, mg_single_block, mg_blocks, mg_coarse_iters, mg_alpha, mg_beta, fastmath)
        @cuda threads=thr blocks=fblocks pcg_mg_prolong_dot_kernel!(
            ws.z, d_cur, ws.r, ws.inv_diag, mg.coarse_id, mg.u_c,
            nf_dev, scalars, flags, nxt, Val(false),
        )
    else
        # :multigrid — symmetric multiplicative V-cycle (pre-smooth -> restrict -> coarse -> prolong -> post-smooth)
        omega = T(2) / T(3)
        if !mg_single_block
            @cuda threads=128 blocks=mg_blocks mg_zero_rc_kernel!(mg.r_c, mg.meta_dev, flags)
        end
        @cuda threads=thr blocks=fblocks pcg_update_pr_only_kernel!(
            Pressure, ws.r, ws.z, nothing, d_cur, ws.Ad, ws.inv_diag,
            nothing, nothing, omega, nf_dev, scalars, flags, Val(CurBank), Val(3),
        )
        @cuda threads=1 blocks=1 pcg_check_residual_kernel!(scalars, flags, nxt)
        if cache_mode == Int32(1)
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_cached_kernel!(
                ws.Ad, ws.z, ws.diag, ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w, w_scale,
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                scalars, flags, Val(Partitioned), Val(SphClip),
            )
        elseif cache_mode == Int32(2)
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_cached_kernel!(
                ws.Ad, ws.z, ws.diag, ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w16, w_scale,
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                scalars, flags, Val(Partitioned), Val(SphClip),
            )
        else
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_kernel!(
                ws.Ad, ws.z, ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, zero(T), false, open_cfg, periodicity,
                scalars, flags, Val(Partitioned), Val(SphClip),
            )
        end
        @cuda threads=thr blocks=fblocks mg_vcycle_restrict_kernel!(
            mg.r_c, ws.r, ws.Ad, mg.coarse_id, nf_dev, flags,
        )
        _enqueue_mg_coarse_solve!(mg, flags, mg_single_block, mg_blocks, mg_coarse_iters, mg_alpha, mg_beta, fastmath)
        @cuda threads=thr blocks=fblocks mg_vcycle_prolong_kernel!(
            ws.z, mg.coarse_id, mg.u_c, nf_dev, flags,
        )
        if cache_mode == Int32(1)
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_cached_kernel!(
                ws.Ad, ws.z, ws.diag, ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w, w_scale,
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                scalars, flags, Val(Partitioned), Val(SphClip),
            )
        elseif cache_mode == Int32(2)
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_cached_kernel!(
                ws.Ad, ws.z, ws.diag, ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w16, w_scale,
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                scalars, flags, Val(Partitioned), Val(SphClip),
            )
        else
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_kernel!(
                ws.Ad, ws.z, ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, zero(T), false, open_cfg, periodicity,
                scalars, flags, Val(Partitioned), Val(SphClip),
            )
        end
        @cuda threads=thr blocks=fblocks mg_vcycle_postsmooth_dot_kernel!(
            ws.z, d_cur, ws.r, ws.Ad, ws.inv_diag, omega,
            nf_dev, scalars, flags, nxt, Val(false),
        )
    end
    return nothing
end

include("GPUFoldedPPE.jl")
include("GPUPersistentPPE.jl")
include("GPUPressureHistory.jl")

function _enqueue_pcg_chunk!(
    Pressure::CuVector{T}, ws::PPEWorkspace{T}, Position, ParticleType, GroupMarker,
    CellStart, CellID, nf_dev, grid, SimKernel, neg2_vol0::T, open_cfg, periodicity,
    scalars, flags, chunk_size::Int, start_phase::Int,
    ::Val{Partitioned}, ::Val{SphClip},
    fastmath::Bool, always_inline::Bool, thr::Int, fblocks::Int,
    precond_id::Int, cheb_degree::Int, cheb_alpha::T, cheb_beta::T,
    mg, mg_single_block::Bool, mg_blocks::Int, mg_coarse_iters::Int,
    mg_alpha::T, mg_beta::T, cache_mode::Int32, w_scale::T,
) where {T, Partitioned, SphClip}
    if _resident_ppe_preconditioner(precond_id)
        rows = cache_mode == Int32(3) ? (; ids = CellID, masks = ws.row_masks) : CellID
        variant = precond_id == PPE_MODE.multigrid_complement ? mg.complement_diag :
            precond_id == PPE_MODE.multigrid_folded ? mg.folded_stencil : nothing
        return _launch_persistent_pcg!(Pressure, ws, Position, ParticleType, CellStart, rows, nf_dev,
            grid, SimKernel, neg2_vol0, flags, mg, mg_coarse_iters, mg_alpha, mg_beta, fastmath, Val(precond_id), variant)
    end
    for s in 0:(chunk_size - 1)
        ph = mod(start_phase + s, 6)
        if ph == 0
            _enqueue_pcg_iter!(
                Pressure, ws, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                scalars, flags, Val(0), Val(0), Val(Partitioned), Val(SphClip),
                fastmath, always_inline, thr, fblocks,
                precond_id, cheb_degree, cheb_alpha, cheb_beta,
                mg, mg_single_block, mg_blocks, mg_coarse_iters, mg_alpha, mg_beta, cache_mode, w_scale,
            )
        elseif ph == 1
            _enqueue_pcg_iter!(
                Pressure, ws, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                scalars, flags, Val(1), Val(1), Val(Partitioned), Val(SphClip),
                fastmath, always_inline, thr, fblocks,
                precond_id, cheb_degree, cheb_alpha, cheb_beta,
                mg, mg_single_block, mg_blocks, mg_coarse_iters, mg_alpha, mg_beta, cache_mode, w_scale,
            )
        elseif ph == 2
            _enqueue_pcg_iter!(
                Pressure, ws, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                scalars, flags, Val(2), Val(0), Val(Partitioned), Val(SphClip),
                fastmath, always_inline, thr, fblocks,
                precond_id, cheb_degree, cheb_alpha, cheb_beta,
                mg, mg_single_block, mg_blocks, mg_coarse_iters, mg_alpha, mg_beta, cache_mode, w_scale,
            )
        elseif ph == 3
            _enqueue_pcg_iter!(
                Pressure, ws, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                scalars, flags, Val(0), Val(1), Val(Partitioned), Val(SphClip),
                fastmath, always_inline, thr, fblocks,
                precond_id, cheb_degree, cheb_alpha, cheb_beta,
                mg, mg_single_block, mg_blocks, mg_coarse_iters, mg_alpha, mg_beta, cache_mode, w_scale,
            )
        elseif ph == 4
            _enqueue_pcg_iter!(
                Pressure, ws, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                scalars, flags, Val(1), Val(0), Val(Partitioned), Val(SphClip),
                fastmath, always_inline, thr, fblocks,
                precond_id, cheb_degree, cheb_alpha, cheb_beta,
                mg, mg_single_block, mg_blocks, mg_coarse_iters, mg_alpha, mg_beta, cache_mode, w_scale,
            )
        else
            _enqueue_pcg_iter!(
                Pressure, ws, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                scalars, flags, Val(2), Val(1), Val(Partitioned), Val(SphClip),
                fastmath, always_inline, thr, fblocks,
                precond_id, cheb_degree, cheb_alpha, cheb_beta,
                mg, mg_single_block, mg_blocks, mg_coarse_iters, mg_alpha, mg_beta, cache_mode, w_scale,
            )
        end
    end
    return nothing
end

@noinline function _enqueue_ppe_initial_pipeline!(plan)
    (;
        Pressure, ws, Position, Velocity, ParticleType, GroupMarker, CellStart, CellID,
        grid, SimKernel, m0, rho0, g_T, dt_T, device_dt, Density, open_cfg, periodicity,
        partitioned, WallCellStart, WallRowMask, nf_dev, launch_nf, free_surface,
        use_geo_fs, free_surface_threshold, density_invariant, density_relaxation,
        kernel_gradient_renormalization, renormalization_min_eigenvalue, update_density,
        incremental, use_clip, fastmath, always_inline, use_wall_stamp, stamp_arr,
        stamp_val, thr, fblocks, all_blocks, precond_id, gauge_T, mg,
        mg_single_block, mg_blocks, c_init_blocks, cmeta, store_mg_meta, need_assemble, coarse_variant,
        cache_mode, n_slices, kmax, w_scale, inv_w_scale, neg2_vol0, part_val,
        clip_val, cheb_degree, cheb_alpha, cheb_beta, eff_mg_iters, mg_alpha, mg_beta,
        zero_ad_val, _rhs_override, _diag_override, _free_surface_override, _flags_override,
        step_f64, step_i32,
    ) = plan

    @cuda threads=1 blocks=1 ppe_reset_state_kernel!(
        ws.pcg_scalars, ws.pcg_flags, Float64(plan.rtol)^2, Float64(plan.gauge), Int32(max(0, plan.maxiter)),
        step_f64,
    )
    if store_mg_meta
        @cuda threads=1 blocks=1 _store_mg_meta_kernel!(mg.meta_dev, cmeta)
    end

    # The unclipped RHS visits exactly the mask rows. Only closed Neumann
    # solves also know the gauge and all fluid pressures before preparation.
    zero_incremental_guess = incremental && plan.incremental_guess_is_zero
    build_masks = cache_mode == Int32(3) && _rhs_override === nothing && !use_geo_fs && !use_clip
    fuse_apply = build_masks && !free_surface && !zero_incremental_guess
    if _rhs_override !== nothing
        @cuda threads=thr blocks=all_blocks ppe_load_rhs_override_kernel!(
            ws.b, ws.diag, ws.free_surface,
            _rhs_override, _diag_override, _free_surface_override, _flags_override,
            ws.pcg_scalars, ws.pcg_flags,
        )
    elseif use_geo_fs
        launch_ppe_rhs!(
            ws, Position, Velocity, ParticleType, CellStart, grid, SimKernel, m0, rho0, dt_T;
            Density, free_surface = true, precomputed_fs = false,
            free_surface_threshold, density_invariant, density_relaxation,
            kernel_gradient_renormalization, renormalization_min_eigenvalue,
            update_density, g = g_T, GroupMarker, open_boundary = open_cfg, periodicity,
            WallCellStart = partitioned ? WallCellStart : nothing,
            WallRowMask = partitioned ? WallRowMask : nothing,
            CellID, n_fluid_dev = nf_dev, n_fluid = launch_nf,
            sph_clip = use_clip, fastmath, always_inline, accumulate_stats = true,
            incremental, geo_fs = true,
            lambda_low = plan.free_surface_lambda_low, lambda_high = plan.free_surface_lambda_high,
            wall_stamp = stamp_arr, stamp_val, threads = thr,
            device_dt, step_f64, step_i32, mirror_wall_velocity = true,
        )
        @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_geometric_fs_step2_kernel!(
            ws.free_surface, ws.fs_normal, Position, ParticleType,
            CellStart, partitioned ? WallCellStart : nothing,
            partitioned ? WallRowMask : nothing, CellID, nf_dev, grid,
            SimKernel, periodicity, clip_val,
            ws.b, ws.diag, ws.pcg_scalars, ws.pcg_flags,
        )
    else
        launch_ppe_rhs!(
            ws, Position, Velocity, ParticleType, CellStart, grid, SimKernel, m0, rho0, dt_T;
            Density, free_surface, precomputed_fs = false,
            free_surface_threshold, density_invariant, density_relaxation,
            kernel_gradient_renormalization, renormalization_min_eigenvalue,
            update_density, g = g_T, GroupMarker, open_boundary = open_cfg, periodicity,
            WallCellStart = partitioned ? WallCellStart : nothing,
            WallRowMask = partitioned ? WallRowMask : nothing,
            CellID, n_fluid_dev = nf_dev, n_fluid = launch_nf,
            sph_clip = use_clip, fastmath, always_inline, accumulate_stats = true,
            incremental, wall_stamp = stamp_arr, stamp_val, threads = thr,
            device_dt, step_f64, step_i32, mirror_wall_velocity = true,
            _row_masks = build_masks ? ws.row_masks : nothing,
            _initial_apply = fuse_apply ? (; p = Pressure, out = ws.Ad, gauge = gauge_T) : nothing,
        )
    end

    if mg !== nothing
        # Reset S_c before the fine preparation pass, regardless of A_c reuse.
        diagonal_sum = precond_id == PPE_MODE.multigrid_complement ? coarse_variant : nothing
        if need_assemble
            @cuda threads=128 blocks=c_init_blocks mg_zero_matrix_kernel!(
                mg.diag, mg.off, mg.r_c, mg.meta_dev, Int32(mg.capacity), nothing, diagonal_sum,
            )
        else
            @cuda threads=128 blocks=c_init_blocks mg_zero_rc_kernel!(mg.r_c, mg.meta_dev, ws.pcg_flags, diagonal_sum)
        end
        TP = eltype(eltype(Position))
        @cuda threads=thr blocks=all_blocks ppe_prepare_kernel!(
            Pressure, ws.b, ws.diag, ws.inv_diag, ws.free_surface, ParticleType, GroupMarker,
            nf_dev, open_cfg, gauge_T, ws.pcg_scalars, ws.pcg_flags,
            mg.coarse_id, mg.meta_dev, Position, CellID, grid, TP(SimKernel.H⁻¹), diagonal_sum,
        )
        if need_assemble
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_coarse_assemble_kernel!(
                mg.coarse_id, mg.diag, mg.off, mg.meta_dev, Int32(mg.capacity),
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                ws.pcg_scalars, ws.pcg_flags, part_val, clip_val,
            )
            @cuda threads=128 blocks=c_init_blocks mg_coarse_finalize_kernel!(
                mg.inv_diag, mg.r_c, mg.u_c, mg.diag, mg.meta_dev,
            )
            if precond_id == PPE_MODE.multigrid_folded
                @cuda threads=128 blocks=c_init_blocks _prepare_folded_stencil_kernel!(
                    coarse_variant, mg.diag, mg.inv_diag, mg.off, Int32(mg.capacity), mg.meta_dev, mg_alpha + mg_beta,
                )
            end
        end
    else
        @cuda threads=thr blocks=all_blocks ppe_prepare_kernel!(
            Pressure, ws.b, ws.diag, ws.inv_diag, ws.free_surface, ParticleType, GroupMarker,
            nf_dev, open_cfg, gauge_T, ws.pcg_scalars, ws.pcg_flags,
        )
    end

    if cache_mode == Int32(3)
        if !build_masks
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_build_row_masks_kernel!(
                ws.row_masks, Position, CellStart, CellID, nf_dev, grid, SimKernel,
            )
        end
        CellID = (; ids = CellID, masks = ws.row_masks)
    elseif cache_mode != Int32(0) && launch_nf > 0
        @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_count_sell32_kernel!(
            ws.nbr_count, ws.nbr_slice_width, Int32(n_slices), Int32(kmax),
            ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
            nf_dev, grid, SimKernel, open_cfg, periodicity, ws.pcg_flags,
            part_val, clip_val,
        )
        @cuda threads=256 blocks=1 ppe_sell32_prefix_sum_kernel!(
            ws.nbr_slice_ptr, ws.nbr_slice_width, Int32(n_slices),
        )
        if cache_mode == Int32(2)
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_fill_sell32_kernel!(
                ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w16, inv_w_scale,
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity, ws.pcg_flags,
                part_val, clip_val,
            )
        else
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_fill_sell32_kernel!(
                ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w, inv_w_scale,
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity, ws.pcg_flags,
                part_val, clip_val,
            )
        end
    end

    if !zero_incremental_guess && !fuse_apply
        if cache_mode == Int32(1)
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_cached_kernel!(
                ws.Ad, Pressure, ws.diag, ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w, w_scale,
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                ws.pcg_scalars, ws.pcg_flags, part_val, clip_val,
            )
        elseif cache_mode == Int32(2)
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_cached_kernel!(
                ws.Ad, Pressure, ws.diag, ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w16, w_scale,
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                ws.pcg_scalars, ws.pcg_flags, part_val, clip_val,
            )
        else
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_kernel!(
                ws.Ad, Pressure, ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, zero(typeof(m0)), false, open_cfg, periodicity,
                ws.pcg_scalars, ws.pcg_flags, part_val, clip_val,
            )
        end
    end
    if ws.subspace !== nothing && !zero_incremental_guess
        _project_history!(plan, CellID)
    end
    if precond_id == 1
        @cuda threads=thr blocks=fblocks pcg_init_rz_kernel!(
            Pressure, ws.b, ws.Ad, ws.r, ws.z, ws.d, ws.inv_diag, nf_dev,
            ws.pcg_scalars, ws.pcg_flags, zero_ad_val,
        )
    elseif precond_id == 2
        inv_theta = inv(typeof(m0)(0.5) * (cheb_beta + cheb_alpha))
        @cuda threads=thr blocks=fblocks pcg_init_r_kernel!(
            Pressure, ws.b, ws.Ad, ws.r, ws.z, ws.cheb_aux, ws.inv_diag,
            nothing, nothing, inv_theta, nf_dev, ws.pcg_scalars, ws.pcg_flags, Val(1), zero_ad_val,
        )
        _enqueue_chebyshev_apply!(
            ws, Position, ParticleType, GroupMarker, CellStart, CellID,
            nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
            ws.pcg_scalars, ws.pcg_flags, Val(0), Val(true), part_val, clip_val,
            fastmath, always_inline, thr, fblocks, cheb_degree, cheb_alpha, cheb_beta,
        )
    elseif precond_id == 6
        @cuda threads=thr blocks=fblocks pcg_init_r_kernel!(
            Pressure, ws.b, ws.Ad, ws.r, ws.z, nothing, ws.inv_diag,
            nothing, nothing, one(typeof(m0)), nf_dev, ws.pcg_scalars, ws.pcg_flags, Val(0), zero_ad_val,
        )
    elseif precond_id == 4 || _unsmoothed_resident_ppe_preconditioner(precond_id)
        @cuda threads=thr blocks=fblocks pcg_init_r_kernel!(
            Pressure, ws.b, ws.Ad, ws.r, ws.z, nothing, ws.inv_diag,
            mg.coarse_id, mg.r_c, one(typeof(m0)), nf_dev, ws.pcg_scalars, ws.pcg_flags, Val(2), zero_ad_val,
        )
        if precond_id in (PPE_MODE.multigrid_complement, PPE_MODE.multigrid_folded)
            _launch_resident_coarse_init!(mg, ws.pcg_flags, eff_mg_iters, mg_alpha, mg_beta, fastmath, Val(precond_id), coarse_variant)
        else
            _enqueue_mg_coarse_solve!(mg, ws.pcg_flags, mg_single_block, mg_blocks, eff_mg_iters, mg_alpha, mg_beta, fastmath)
        end
        if precond_id == 7
            @cuda threads=128 blocks=cld(mg.capacity, 128) _parent_correction_kernel!(
                mg.u_c, mg.r_c, mg.diag, mg.off, Int32(mg.capacity), mg.meta_dev)
        end
        @cuda threads=thr blocks=fblocks pcg_mg_prolong_dot_kernel!(
            precond_id == 4 ? ws.z : nothing, ws.d, ws.r, ws.inv_diag, mg.coarse_id, mg.u_c,
            nf_dev, ws.pcg_scalars, ws.pcg_flags, Val(0), Val(true),
        )
    else
        omega = typeof(m0)(2) / typeof(m0)(3)
        @cuda threads=thr blocks=fblocks pcg_init_r_kernel!(
            Pressure, ws.b, ws.Ad, ws.r, ws.z, nothing, ws.inv_diag,
            nothing, nothing, omega, nf_dev, ws.pcg_scalars, ws.pcg_flags, Val(3), zero_ad_val,
        )
        if cache_mode == Int32(1)
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_cached_kernel!(
                ws.Ad, ws.z, ws.diag, ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w, w_scale,
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                ws.pcg_scalars, ws.pcg_flags, part_val, clip_val,
            )
        elseif cache_mode == Int32(2)
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_cached_kernel!(
                ws.Ad, ws.z, ws.diag, ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w16, w_scale,
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                ws.pcg_scalars, ws.pcg_flags, part_val, clip_val,
            )
        else
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_kernel!(
                ws.Ad, ws.z, ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, zero(typeof(m0)), false, open_cfg, periodicity,
                ws.pcg_scalars, ws.pcg_flags, part_val, clip_val,
            )
        end
        @cuda threads=thr blocks=fblocks mg_vcycle_restrict_kernel!(
            mg.r_c, ws.r, ws.Ad, mg.coarse_id, nf_dev, ws.pcg_flags,
        )
        _enqueue_mg_coarse_solve!(mg, ws.pcg_flags, mg_single_block, mg_blocks, eff_mg_iters, mg_alpha, mg_beta, fastmath)
        @cuda threads=thr blocks=fblocks mg_vcycle_prolong_kernel!(
            ws.z, mg.coarse_id, mg.u_c, nf_dev, ws.pcg_flags,
        )
        if cache_mode == Int32(1)
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_cached_kernel!(
                ws.Ad, ws.z, ws.diag, ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w, w_scale,
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                ws.pcg_scalars, ws.pcg_flags, part_val, clip_val,
            )
        elseif cache_mode == Int32(2)
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_cached_kernel!(
                ws.Ad, ws.z, ws.diag, ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w16, w_scale,
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                ws.pcg_scalars, ws.pcg_flags, part_val, clip_val,
            )
        else
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_kernel!(
                ws.Ad, ws.z, ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, zero(typeof(m0)), false, open_cfg, periodicity,
                ws.pcg_scalars, ws.pcg_flags, part_val, clip_val,
            )
        end
        @cuda threads=thr blocks=fblocks mg_vcycle_postsmooth_dot_kernel!(
            ws.z, ws.d, ws.r, ws.Ad, ws.inv_diag, omega,
            nf_dev, ws.pcg_scalars, ws.pcg_flags, Val(0), Val(true),
        )
    end
    return nothing
end

function _enqueue_ppe_graph_finalization!(
    Pressure::CuVector{T}, ws::PPEWorkspace{T}, Position, ParticleType, GroupMarker,
    nf_dev, open_cfg, rho0::T, g_scalar::T, incremental::Bool, thr::Int, fblocks::Int,
) where {T}
    # Device guards defer final pressure handling until the captured PCG chunk completes.
    @cuda threads=1 blocks=1 ppe_zero_sum_kernel!(ws.pcg_scalars, ws.pcg_flags, true)
    @cuda threads=thr blocks=fblocks ppe_sum_fluid_kernel!(
        Pressure, ParticleType, GroupMarker, nf_dev, open_cfg, ws.pcg_scalars, ws.pcg_flags, true,
    )
    @cuda threads=thr blocks=fblocks ppe_subtract_mean_kernel!(
        Pressure, ParticleType, GroupMarker, nf_dev, open_cfg, ws.pcg_scalars, ws.pcg_flags, true,
    )
    @cuda threads=thr blocks=fblocks ppe_set_dirichlet_pressure_kernel!(
        Pressure, ws.free_surface, Position, ParticleType, GroupMarker, nf_dev,
        open_cfg, rho0, g_scalar, incremental, ws.pcg_flags, true,
    )
    return nothing
end

function _prewarm_ppe_graph_pipeline!(plan, Pressure::CuVector)
    # Compile setup/finalization kernels outside capture without changing the caller's pressure or aliased RHS input.
    warm_pressure = copy(Pressure)
    restore_density = plan.Density === plan.ws.b ? copy(plan.ws.b) : nothing
    warm_density = copy(plan.Density)
    warm_stamp = plan.stamp_arr === nothing ? nothing : copy(plan.stamp_arr)
    warm_plan = merge(
        plan,
        (; Pressure = warm_pressure, Density = warm_density, stamp_arr = warm_stamp),
    )
    _enqueue_ppe_initial_pipeline!(warm_plan)
    _enqueue_ppe_graph_finalization!(
        warm_pressure, plan.ws, plan.Position, plan.ParticleType, plan.GroupMarker,
        plan.nf_dev, plan.open_cfg, plan.rho0, plan.g_T, plan.incremental,
        plan.thr, plan.fblocks,
    )
    CUDA.synchronize()
    if restore_density !== nothing
        copyto!(plan.ws.b, restore_density)
        CUDA.synchronize()
    end
    return nothing
end

@inline function _first_pcg_chunk(use_graph::Bool, last_iters::Int, base_chunk::Int, maxiter::Int)
    maxiter <= 0 && return 0
    if use_graph && last_iters > 0
        target = min(last_iters, maxiter)
        target += min(2, maxiter - target)
        target < maxiter && isodd(target) && (target += 1)
        return max(base_chunk, target)
    end
    return base_chunk
end

@inline function _fast_graph_flags(
    precond_id::Int, cache_mode::Int32, partitioned::Bool, use_clip::Bool,
    fastmath::Bool, always_inline::Bool, use_geo_fs::Bool, use_wall_stamp::Bool,
    incremental::Bool, zero_incremental_guess::Bool, need_assemble::Bool, store_mg_meta::Bool,
    renorm::Bool, free_surface::Bool, density_invariant::Bool, update_density::Bool,
    cache_fp16::Bool,
)::UInt64
    # Bits 0:4 identify the preconditioner, 5:19 are booleans, 20:21 the cache.
    f = UInt64(precond_id)
    f |= UInt64(cache_mode) << 20
    partitioned && (f |= UInt64(1) << 5)
    use_clip && (f |= UInt64(1) << 6)
    fastmath && (f |= UInt64(1) << 7)
    always_inline && (f |= UInt64(1) << 8)
    use_geo_fs && (f |= UInt64(1) << 9)
    use_wall_stamp && (f |= UInt64(1) << 10)
    incremental && (f |= UInt64(1) << 11)
    zero_incremental_guess && (f |= UInt64(1) << 12)
    need_assemble && (f |= UInt64(1) << 13)
    store_mg_meta && (f |= UInt64(1) << 14)
    renorm && (f |= UInt64(1) << 15)
    free_surface && (f |= UInt64(1) << 16)
    density_invariant && (f |= UInt64(1) << 17)
    update_density && (f |= UInt64(1) << 18)
    cache_fp16 && (f |= UInt64(1) << 19)
    return f
end

@inline function _lookup_fast_graph(
    ws::PPEWorkspace, flags::UInt64, ints::NTuple{10, Int64},
    floats::NTuple{18, Float64}, ptrs::NTuple{25, UInt},
    kt::DataType, pt::DataType, vt::DataType, tt::DataType, gt::DataType,
)
    entries = ws.fast_graphs
    @inbounds for idx in eachindex(entries)
        e = entries[idx]
        if e.flags == flags && e.ints == ints && e.floats == floats && e.ptrs == ptrs &&
           e.kernel_type === kt && e.pos_type === pt && e.vel_type === vt &&
           e.type_type === tt && e.gm_type === gt
            return e.exec
        end
    end
    return nothing
end

const MAX_FAST_PPE_GRAPHS = 8

function _store_fast_graph!(ws::PPEWorkspace, entry::PPEFastGraphEntry)
    entries = ws.fast_graphs
    @inbounds for idx in eachindex(entries)
        if entries[idx].exec === entry.exec
            entries[idx] = entry
            return nothing
        end
    end
    if length(entries) < MAX_FAST_PPE_GRAPHS
        push!(entries, entry)
    else
        idx = ws.fast_graph_next
        entries[idx] = entry
        ws.fast_graph_next = idx == MAX_FAST_PPE_GRAPHS ? 1 : idx + 1
    end
    return nothing
end

function _update_pcg_host_status!(ws::PPEWorkspace)
    device_status = ws.pcg_flags_host[FL_STATUS]
    status = device_status
    iters_done = Int(ws.pcg_flags_host[FL_ITERS])
    if status == Int32(0) && iters_done > 0
        end_bank = mod(iters_done, 3)
        r2_end = end_bank == 0 ? ws.pcg_scalars_host[SC_B0_R2] :
                 end_bank == 1 ? ws.pcg_scalars_host[SC_B1_R2] :
                                 ws.pcg_scalars_host[SC_B2_R2]
        b2_h = ws.pcg_scalars_host[SC_B2]
        rtol2_h = ws.pcg_scalars_host[SC_RTOL2]
        if !isfinite(r2_end) || r2_end <= rtol2_h * b2_h
            ws.pcg_scalars_host[SC_LAST_R2] = r2_end
            status = isfinite(r2_end) ? Int32(1) : Int32(2)
            ws.pcg_flags_host[FL_STATUS] = status
        end
    end
    return status, iters_done, device_status
end

"""
    solve_ppe!(Pressure, ws, Position, Velocity, ParticleType, CellStart, grid,
               SimKernel, SimConstants, dt;
               rtol = 1e-4, maxiter = 150, gauge = 1e-6,
               free_surface = false, free_surface_threshold = 0.75,
               density_invariant = false, density_relaxation = 0.01,
               kernel_gradient_renormalization = false,
               renormalization_min_eigenvalue = 0.25,
               Density = ws.b, update_density = false,
               GroupMarker = nothing, open_boundary = nothing,
               periodicity = nothing,
               WallCellStart = nothing, WallRowMask = nothing, CellID = nothing,
               n_fluid_dev = nothing, n_fluid = -1, host_grid = nothing,
               sph_clip = false, fastmath = true, always_inline = true,
               use_graph = false, graph_generation = 0,
               preconditioner = :jacobi, check_every = 8,
               cheb_degree = 4, mg_stride = 0, mg_coarse_iters = 0,
               incremental_guess_is_zero = true,
               mixed_precision = false,
               threads = 128)

Solve the ISPH Pressure Poisson Equation on the GPU using warm-started
matrix-free Preconditioned Conjugate Gradient (PCG) with fused zero-allocation
device-scalar kernels, pipelined chunked convergence checks (`check_every`),
optional CUDA graph replay (`use_graph`), fluid-only partitioned cell-list
launches, 3D exact spherical row clipping (`sph_clip`), and selectable SPD
preconditioners (`:jacobi`, `:chebyshev`, `:multigrid`, `:multigrid_additive`,
experimental `:multigrid_persistent`, `:multigrid_threelevel`, `:multigrid_smoothed`,
`:multigrid_complement` or `:multigrid_folded`). The complementary resident solver removes the
aggregate part of Jacobi using the current fine diagonal, even on coarse reuse.
Folded Chebyshev is a 2D resident experiment requiring an even number of
coarse sweeps (`mg_coarse_iters = 0` selects 16). It is not selected automatically.
With `use_graph = true`, the adaptive first PCG batch reuses six-iteration
cycles after setup, with pressure finalization only at the readback boundary.
Later PCG batches use cached graphs until convergence is read back.
Automatic caching can store neighbour masks instead of pair weights;
`cache_weights = false` disables both caches for direct comparisons.
For incremental solves, `incremental_guess_is_zero = false` applies the PPE
operator to a supplied nonzero initial increment; the default preserves the
zero-increment fast path.
For Float64 solves, `mixed_precision = true` enables up to two Float32
defect-correction solves with Float64 residual checks and a strict Float64
fallback if the requested tolerance is not reached.
Returns `(iterations, rel_residual)`.
"""
function solve_ppe!(
    Pressure::CuVector{T},
    ws::PPEWorkspace{T},
    Position,
    Velocity,
    ParticleType,
    CellStart,
    grid,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    SimConstants,
    dt::Real;
    rtol::Real = 1e-4,
    maxiter::Int = 150,
    gauge::Real = 1e-6,
    free_surface::Bool = false,
    free_surface_detection::Symbol = :kernel_sum,
    free_surface_threshold::Real = 0.75,
    free_surface_lambda_low::Real = 0.20,
    free_surface_lambda_high::Real = 0.75,
    density_invariant::Bool = false,
    density_relaxation::Real = 0.01,
    kernel_gradient_renormalization::Bool = false,
    renormalization_min_eigenvalue::Real = 0.25,
    Density = ws.b,
    update_density::Bool = false,
    GroupMarker = nothing,
    open_boundary = nothing,
    periodicity = nothing,
    WallCellStart = nothing,
    WallRowMask = nothing,
    CellID = nothing,
    n_fluid_dev = nothing,
    n_fluid::Int = -1,
    host_grid = nothing,
    sph_clip::Bool = false,
    fastmath::Bool = true,
    always_inline::Bool = true,
    use_graph::Bool = false,
    graph_generation::Int = 0,
    preconditioner::Symbol = :jacobi,
    check_every::Int = 8,
    cheb_degree::Int = 4,
    mg_stride::Int = 0,
    mg_coarse_iters::Int = 0,
    incremental::Bool = false,
    incremental_guess_is_zero::Bool = true,
    cache_weights::Union{Nothing, Bool} = nothing,
    cache_weights_fp16::Bool = false,
    stamp_walls::Bool = true,
    mixed_precision::Bool = false,
    device_dt = nothing,
    dt_readback_host = nothing,
    _batch_slot::Int = 0,
    _rhs_override = nothing,
    _diag_override = nothing,
    _free_surface_override = nothing,
    _flags_override = nothing,
    reassemble_coarse::Bool = true,
    threads::Int = 128,
) where {D, T<:AbstractFloat}
    ws.row_masks_active = false
    precond_id = _ppe_preconditioner_id(preconditioner)
    resident = _resident_ppe_preconditioner(precond_id)
    unsmoothed_resident = _unsmoothed_resident_ppe_preconditioner(precond_id)
    if precond_id == PPE_MODE.multigrid_folded
        D == 2 || throw(ArgumentError("Folded multigrid PCG requires a 2D grid"))
        mg_coarse_iters >= 0 && iseven(mg_coarse_iters) ||
            throw(ArgumentError("Folded multigrid PCG requires an even positive mg_coarse_iters or 0 for the default"))
    end
    if resident
        T === Float32 && n_fluid_dev !== nothing && WallCellStart !== nothing &&
            open_boundary === nothing && periodicity === nothing && !sph_clip &&
            cache_weights !== true || throw(ArgumentError("Persistent PCG requires partitioned Float32, nonperiodic closed boundaries, no spherical clipping and no SELL cache"))
        CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH) == 1 ||
            throw(ArgumentError("Persistent PCG requires CUDA cooperative launch support"))
    end
    check_every >= 1 || throw(ArgumentError("ISPH pcg_check_every must be >= 1, got $check_every"))
    if _batch_slot != 0
        use_graph && unsmoothed_resident && maxiter > 0 &&
            ws.step_batch !== nothing && 1 <= _batch_slot <= length(ws.step_batch.device) ||
            throw(ArgumentError("ISPH step batching requires a prepared persistent PCG graph batch"))
    end
    (device_dt === nothing) == (dt_readback_host === nothing) ||
        throw(ArgumentError("ISPH device timestep requires a paired host readback buffer"))
    device_dt === nothing || length(device_dt) == 1 ||
        throw(DimensionMismatch("ISPH device timestep buffer must have length 1"))
    dt_readback_host === nothing || length(dt_readback_host) == 1 ||
        throw(DimensionMismatch("ISPH timestep readback buffer must have length 1"))

    has_rhs_override = _rhs_override !== nothing
    has_diag_override = _diag_override !== nothing
    has_fs_override = _free_surface_override !== nothing
    has_flags_override = _flags_override !== nothing
    if any((has_rhs_override, has_diag_override, has_fs_override, has_flags_override)) &&
       !all((has_rhs_override, has_diag_override, has_fs_override, has_flags_override))
        throw(ArgumentError("PPE RHS override requires RHS, diagonal, free-surface, and PCG-flag buffers"))
    end

    n = length(Position)
    n == 0 && return (0, 0.0)
    if mixed_precision && T === Float64 && maxiter > 0 && _rhs_override === nothing
        options = (;
            rtol, maxiter, gauge, free_surface, free_surface_detection, free_surface_threshold,
            free_surface_lambda_low, free_surface_lambda_high, density_invariant,
            density_relaxation, kernel_gradient_renormalization, renormalization_min_eigenvalue,
            Density, update_density, GroupMarker, open_boundary, periodicity, WallCellStart,
            WallRowMask, CellID, n_fluid_dev, n_fluid, host_grid, sph_clip, fastmath,
            always_inline, use_graph, graph_generation, preconditioner, check_every,
            cheb_degree, mg_stride, mg_coarse_iters, incremental, incremental_guess_is_zero,
            cache_weights, cache_weights_fp16, stamp_walls, reassemble_coarse, threads,
        )
        return _solve_ppe_mixed!(
            Pressure, ws, Position, Velocity, ParticleType, CellStart, grid, SimKernel,
            SimConstants, dt, options,
        )
    end

    if has_rhs_override
        n == length(_rhs_override) ||
            throw(DimensionMismatch("PPE RHS override length ($(length(_rhs_override))) must match particle count ($n)"))
        n == length(_diag_override) ||
            throw(DimensionMismatch("PPE diagonal override length ($(length(_diag_override))) must match particle count ($n)"))
        n == length(_free_surface_override) ||
            throw(DimensionMismatch("PPE free-surface override length ($(length(_free_surface_override))) must match particle count ($n)"))
        length(_flags_override) >= PCG_NUM_FLAGS ||
            throw(DimensionMismatch("PPE PCG flags override must contain at least $PCG_NUM_FLAGS entries"))
    end

    m0 = T(SimConstants.m₀)
    rho0 = T(SimConstants.ρ₀)
    g_T = T(SimConstants.g)
    dt_T = T(dt)
    thr = _warp_threads(threads)
    partitioned = WallCellStart !== nothing && n_fluid_dev !== nothing
    nf_dev = partitioned ? n_fluid_dev : nothing
    launch_nf = (partitioned && 0 <= n_fluid <= n) ? n_fluid : n
    fblocks = max(1, cld(launch_nf, thr))
    all_blocks = cld(n, thr)
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    neg2_vol0 = -T(2) * (m0 / rho0)
    use_clip = sph_clip && (D == 3) && (periodicity === nothing)
    fastmath = _use_fastmath(fastmath, T)
    part_val = Val(partitioned)
    clip_val = Val(use_clip)

    ws.graph_generation = graph_generation
    use_geo_fs = free_surface && (free_surface_detection === :geometric)
    if free_surface && !use_geo_fs && free_surface_detection !== :kernel_sum
        throw(ArgumentError("Unsupported free_surface_detection :$free_surface_detection; expected :kernel_sum or :geometric"))
    end
    use_wall_stamp = stamp_walls && partitioned && (open_cfg === nothing) && (periodicity === nothing)
    stamp_val = use_wall_stamp ? _advance_wall_stamp!(ws, n) : Int32(0)
    stamp_arr = use_wall_stamp ? ws.wall_fluid_stamp : nothing
    if use_geo_fs
        length(ws.lambda_min) < n && (ws.lambda_min = CUDA.ones(T, n))
        length(ws.fs_normal) < D * n && (ws.fs_normal = CUDA.zeros(T, D * n))
    end

    # Preconditioner metadata setup (before prepare so :multigrid coarse IDs fuse into ppe_prepare_kernel!)
    # Resident PCG updates d in place. Only smoothing and history need a separate z.
    if isempty(ws.z) && (!unsmoothed_resident || ws.subspace !== nothing)
        ws.z = CUDA.zeros(T, n)
    end
    if isempty(ws.d_alt) && !resident
        ws.d_alt = CUDA.zeros(T, n)
    end
    cheb_alpha = T(0.05)
    cheb_beta = T(2.0)
    mg = nothing
    cmeta = nothing
    store_mg_meta = false
    mg_single_block = false
    mg_blocks = 0
    c_init_blocks = 0
    coarse_variant = nothing
    folded_operator = nothing
    eff_mg_iters = mg_coarse_iters > 0 ? mg_coarse_iters : (D == 2 ? 16 : 10)
    mg_alpha = D == 2 ? T(0.02) : T(0.04)
    mg_beta = T(2.0)
    if precond_id == 2
        _ensure_cheb_aux!(ws, n)
    elseif precond_id >= PPE_MODE.multigrid
        g_host = host_grid === nothing ? only(Array(grid)) : host_grid
        cmeta = _compute_coarse_meta(g_host, T, mg_stride, periodicity, SimKernel.H)
        ncoarse = Int(cmeta.ncoarse)
        mg = _ensure_mg_workspace!(ws, Val(D), n, ncoarse)
        coarse_variant = _ensure_mg_variant!(mg, precond_id)
        if precond_id == PPE_MODE.multigrid_folded
            folded_operator = (SimKernel, g_host, fastmath)
        end
        if !mg.meta_loaded || mg.meta != cmeta
            mg.meta = cmeta
            store_mg_meta = true
        end
        # Spread sweeps across SMs once a block cannot hold one thread per cell.
        mg_single_block = ncoarse <= 512
        mg_blocks = mg_single_block ? 1 : cld(mg.capacity, 128)
        # Use mg.capacity (not live ncoarse) so splashing grids don't re-capture graphs on every +1 cell growth.
        c_init_blocks = cld(mg.capacity, 128)
    end

    # 3. Multigrid coarse operator assembly (reassembled on rebuilds or metadata changes;
    #    reused as a preconditioner between cell-list rebuilds while keeping the fine solve exact)
    mg_akey = nothing
    need_assemble = false
    if mg !== nothing
        mg_akey = (graph_generation, mg.generation, launch_nf, free_surface, open_cfg !== nothing, Float64(gauge), Float64(neg2_vol0))
        need_assemble = reassemble_coarse || !mg.assembled || mg.assembled_key != mg_akey || mg.assembled_meta != cmeta
        # Capture folding with assembly so the two stencils always describe the same operator.
        need_assemble |= folded_operator !== nothing && mg.folded_operator != folded_operator
    end

    # 3b. L2-size-gated per-step fluid-only Sliced-ELLPACK (SELL-32) pair-weight cache
    # for zero-kernel-math, warp-coalesced SpMV on large-L2 GPUs (e.g. RTX 5080 sm_120).
    # Automatically disabled on small-L2 GPUs (e.g. RTX A1000 sm_86, 1.5 MiB L2) where
    # matrix-free L2-resident Position reads win.
    kmax = D == 2 ? 40 : 96
    w_sizeof = cache_weights_fp16 ? sizeof(Float16) : sizeof(T)
    est_avg_width = D == 2 ? 28 : 56
    cache_bytes = launch_nf * (est_avg_width * (sizeof(Int32) + w_sizeof) + sizeof(Int32))
    use_cache = if resident || ws.subspace !== nothing
        false
    elseif cache_weights !== nothing
        cache_weights && maxiter >= 1
    else
        maxiter >= 4 && ws.l2_bytes >= 8 * 1024 * 1024 && cache_bytes <= (ws.l2_bytes ÷ 2)
    end
    cache_mode = Int32(0)
    w_scale = cache_weights_fp16 ? (SimKernel.h⁻¹ * SimKernel.h⁻¹) : one(T)
    inv_w_scale = cache_weights_fp16 ? (SimKernel.h * SimKernel.h) : one(T)
    n_slices = 0
    if use_cache && launch_nf > 0
        n <= length(ws.b) || throw(DimensionMismatch("PPE cache workspace is smaller than the particle array"))
        n_slices = _ensure_ppe_cache_meta!(ws, launch_nf, kmax)
        # Preallocate to the guaranteed upper bound so count -> scan -> fill runs
        # completely sync-free on-device (SpMV still reads only compacted slice_ptr ranges).
        max_entries = n_slices * 32 * kmax
        _ensure_ppe_cache_entries!(ws, max_entries, cache_weights_fp16)
        cache_mode = cache_weights_fp16 ? Int32(2) : Int32(1)
    elseif cache_weights === nothing && maxiter >= 4 && launch_nf > 0 && partitioned &&
           T === Float32 && eltype(Position) === SVector{D, Float32} &&
           grid isa CuVector{<:CellGrid{D, 1}} && CellID !== nothing &&
           open_cfg === nothing && periodicity === nothing && _ppe_mask_fits(eltype(grid), SimKernel.H, m0 / rho0)
        nrows = D == 2 ? 3 : 9
        if size(ws.row_masks, 1) < launch_nf || size(ws.row_masks, 2) != nrows
            ws.row_masks = CuMatrix{D == 2 ? Tuple{Int32, UInt32} : UInt64}(undef, launch_nf, nrows)
        end
        cache_mode = Int32(3)
    end
    ws.row_masks_active = cache_mode == Int32(3)

    # 4. Initial residual r_0 = b - A p_0 (or b directly for a zero incremental guess)
    #    and initial preconditioned direction d_0 = M^{-1} r_0
    zero_incremental_guess = incremental && incremental_guess_is_zero
    zero_ad_val = Val(zero_incremental_guess)
    step_f64 = use_graph ? ws.step_params_f64 : nothing
    step_i32 = (use_graph && use_wall_stamp) ? ws.step_params_i32 : nothing
    if use_graph
        if _batch_slot == 0
            _upload_step_params!(ws, Float64(rtol)^2, Float64(dt), Int32(stamp_val))
        else
            @cuda threads=1 blocks=1 _batch_step_params!(ws.step_params_f64, ws.step_params_i32,
                ws.step_batch.device, _batch_slot, Float64(rtol), Float64(dt), Int32(stamp_val))
        end
        # Update coarse metadata eagerly outside the graph so cmeta growth never triggers a graph re-capture.
        if store_mg_meta && mg !== nothing
            @cuda threads=1 blocks=1 _store_mg_meta_kernel!(mg.meta_dev, cmeta)
            mg.meta_loaded = true
            store_mg_meta = false
        end
    end

    # 5. Pipelined chunked PCG loop (with optional CUDA graph replay)
    base_chunk = maxiter > 0 ? min(check_every, maxiter) : 0
    first_chunk = _first_pcg_chunk(use_graph, ws.last_pcg_iters, base_chunk, maxiter)
    # Three scalar banks and two direction buffers return to their initial
    # phase after six iterations. Share that graph across adaptive batch sizes
    # without moving the convergence readback or finalizing pressure twice.
    first_span = resident ? maxiter : (use_graph ? min(first_chunk, 6) : first_chunk)
    first_finalizes = resident || first_span == first_chunk
    mg_key_blocks = mg === nothing ? 0 : (mg_single_block ? -1 : mg_blocks)
    precond_param = precond_id == 2 ? cheb_degree : (mg === nothing ? 0 : eff_mg_iters)
    pipeline_finalized = false
    pcg_done = false
    enqueued = 0

    # Zero-allocation fast-path lookup before constructing NamedTuples, closures, or Dict keys.
    can_fast_graph = use_graph && ws.subspace === nothing && maxiter > 0 && open_cfg === nothing &&
                     periodicity === nothing && _rhs_override === nothing && cache_mode in (Int32(0), Int32(3))
    fg_flags = UInt64(0)
    fg_ints = ntuple(_ -> Int64(0), Val(10))
    fg_floats = ntuple(_ -> 0.0, Val(18))
    fg_ptrs = ntuple(_ -> zero(UInt), Val(25))
    fast_hit = false
    if can_fast_graph
        fg_flags = _fast_graph_flags(
            precond_id, cache_mode, partitioned, use_clip, fastmath, always_inline,
            use_geo_fs, use_wall_stamp, incremental, zero_incremental_guess,
            need_assemble, store_mg_meta, kernel_gradient_renormalization,
            free_surface, density_invariant, update_density, cache_weights_fp16,
        )
        mg_cap = mg === nothing ? 0 : mg.capacity
        mg_gen = mg === nothing ? Int64(0) : Int64(mg.generation)
        fg_ints = (
            Int64(n), Int64(launch_nf), Int64(first_span), Int64(mg_key_blocks),
            Int64(precond_param), Int64(thr), Int64(maxiter), Int64(mg_cap),
            mg_gen, Int64(first_finalizes),
        )
        fg_floats = (
            Float64(m0), Float64(rho0), Float64(g_T), Float64(gauge),
            Float64(free_surface_threshold), Float64(free_surface_lambda_low),
            Float64(free_surface_lambda_high), Float64(density_relaxation),
            Float64(renormalization_min_eigenvalue), Float64(SimKernel.h),
            Float64(SimKernel.k), Float64(SimKernel.sph_clip_H),
            Float64(SimKernel.αD), Float64(SimKernel.η²),
            Float64(cheb_alpha), Float64(cheb_beta), Float64(mg_alpha), Float64(mg_beta),
        )
        fg_ptrs = (
            _pcg_graph_pointer(Pressure), _pcg_graph_pointer(Position),
            _pcg_graph_pointer(Velocity), _pcg_graph_pointer(ParticleType),
            _pcg_graph_pointer(GroupMarker), _pcg_graph_pointer(CellStart),
            _pcg_graph_pointer(CellID), _pcg_graph_pointer(nf_dev),
            _pcg_graph_pointer(grid), _pcg_graph_pointer(Density),
            _pcg_graph_pointer(partitioned ? WallCellStart : nothing),
            _pcg_graph_pointer(partitioned ? WallRowMask : nothing),
            _pcg_graph_pointer(stamp_arr), _pcg_graph_pointer(device_dt),
            _pcg_graph_pointer(ws.raw_dev), _pcg_graph_pointer(ws.step_params_raw_dev),
            mg === nothing ? zero(UInt) : _pcg_graph_pointer(mg.coarse_id),
            mg === nothing ? zero(UInt) : _pcg_graph_pointer(mg.diag),
            mg === nothing ? zero(UInt) : _pcg_graph_pointer(mg.off),
            mg === nothing ? zero(UInt) : _pcg_graph_pointer(mg.u_c),
            mg === nothing ? zero(UInt) : _pcg_graph_pointer(mg.u_alt),
            mg === nothing ? zero(UInt) : _pcg_graph_pointer(mg.p_c),
            mg === nothing ? zero(UInt) : _pcg_graph_pointer(mg.r_c),
            _pcg_graph_pointer(ws.row_masks),
            _pcg_graph_pointer(coarse_variant),
        )
        fast_exec = _lookup_fast_graph(
            ws, fg_flags, fg_ints, fg_floats, fg_ptrs,
            typeof(SimKernel), typeof(Position), typeof(Velocity),
            typeof(ParticleType), typeof(GroupMarker),
        )
        if fast_exec !== nothing
            CUDA.launch(fast_exec)
            ws.graph_batches += 1
            fast_hit = true
        end
    end

    pipeline_plan = nothing
    if !fast_hit
        pipeline_plan = (;
            Pressure, ws, Position, Velocity, ParticleType, GroupMarker, CellStart, CellID, grid, SimKernel,
            m0, rho0, g_T, dt_T, device_dt, Density, open_cfg, periodicity,
            partitioned, WallCellStart, WallRowMask, nf_dev, launch_nf, free_surface, use_geo_fs,
            free_surface_threshold, free_surface_lambda_low, free_surface_lambda_high,
            density_invariant, density_relaxation, kernel_gradient_renormalization,
            renormalization_min_eigenvalue, update_density, incremental, incremental_guess_is_zero,
            use_clip, fastmath, always_inline, use_wall_stamp, stamp_arr, stamp_val,
            thr, fblocks, all_blocks, precond_id, rtol, gauge_T = T(gauge), gauge, maxiter,
            mg, mg_single_block, mg_blocks, c_init_blocks, cmeta, store_mg_meta, need_assemble, coarse_variant,
            cache_mode, n_slices, kmax, w_scale, inv_w_scale, neg2_vol0, part_val, clip_val,
            cheb_degree, cheb_alpha, cheb_beta, eff_mg_iters, mg_alpha, mg_beta, zero_ad_val,
            _rhs_override, _diag_override, _free_surface_override, _flags_override,
            step_f64, step_i32,
        )
    end

    if fast_hit
        # Setup and the first span already launched via the fast slot.
    elseif maxiter <= 0
        _enqueue_ppe_initial_pipeline!(pipeline_plan)
        ws.direct_batches += 1
        _readback_pcg_state!(ws, device_dt, dt_readback_host)
    elseif use_graph
        # Reset and initial preconditioning in this graph establish bank and direction parity 0.
        start_phase = 0
        prep_key = (precond_id, first_span, start_phase, partitioned, use_clip, fastmath, mg_single_block, Int(cache_mode))
        if !(prep_key in ws.graph_prepared)
            stopped_flags = CUDA.fill(Int32(1), PCG_NUM_FLAGS)
            try
                _enqueue_pcg_chunk!(
                    Pressure, ws, Position, ParticleType, GroupMarker, CellStart, CellID,
                    nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                    ws.pcg_scalars, stopped_flags, first_span, start_phase,
                    part_val, clip_val, fastmath, always_inline, thr, fblocks,
                    precond_id, cheb_degree, cheb_alpha, cheb_beta,
                    mg, mg_single_block, mg_blocks, eff_mg_iters, mg_alpha, mg_beta, cache_mode, w_scale,
                )
            finally
                CUDA.synchronize()
                CUDA.unsafe_free!(stopped_flags)
            end
            push!(ws.graph_prepared, prep_key)
        end

        pipeline_key = (
            kind = :solve_pipeline,
            n, launch_nf, chunk_size = first_span, precond_id, start_phase, finalizes = first_finalizes,
            mg_key_blocks, precond_param, cache_mode, partitioned, use_clip,
            fastmath, always_inline, threads = thr, free_surface, use_geo_fs, use_wall_stamp,
            incremental, zero_incremental_guess, has_rhs_override,
            need_assemble, store_mg_meta,
            kernel_gradient_renormalization,
            type_signature = (
                D, typeof(Pressure), typeof(Position), typeof(Velocity), typeof(ParticleType),
                typeof(GroupMarker), typeof(CellStart), typeof(CellID), typeof(grid), typeof(nf_dev),
                typeof(Density), typeof(WallCellStart), typeof(WallRowMask), typeof(stamp_arr),
                typeof(_rhs_override), typeof(_diag_override), typeof(_free_surface_override),
                typeof(_flags_override), typeof(device_dt), typeof(SimKernel), typeof(open_cfg), typeof(periodicity),
            ),
        )
        pipeline_prep_key = (
            kind = :pipeline_warmup,
            n, launch_nf, precond_id, mg_key_blocks, precond_param, cache_mode,
            partitioned, use_clip, fastmath, always_inline, threads = thr,
            free_surface, use_geo_fs, use_wall_stamp, incremental, zero_incremental_guess,
            has_rhs_override, need_assemble, store_mg_meta, kernel_gradient_renormalization,
            type_signature = pipeline_key.type_signature,
        )
        if !(pipeline_prep_key in ws.pipeline_prepared)
            _prewarm_ppe_graph_pipeline!(pipeline_plan, Pressure)
            push!(ws.pipeline_prepared, pipeline_prep_key)
        end
        pipeline_pointers = _pcg_graph_pointer_signature(
            ws,
            (
                Pressure, Position, Velocity, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, Density, partitioned ? WallCellStart : nothing,
                partitioned ? WallRowMask : nothing, stamp_arr,
                _rhs_override, _diag_override, _free_surface_override, _flags_override, device_dt,
            ),
            mg, coarse_variant,
        )
        pipeline_signature = (
            pipeline_pointers,
            (
                SimKernel, m0, rho0, g_T, gauge, maxiter,
                free_surface, free_surface_detection, free_surface_threshold,
                free_surface_lambda_low, free_surface_lambda_high, density_invariant,
                density_relaxation, kernel_gradient_renormalization,
                renormalization_min_eigenvalue, update_density, incremental,
                incremental_guess_is_zero, has_rhs_override, open_cfg, periodicity,
                need_assemble, mg === nothing ? 0 : mg.capacity,
                mg === nothing ? 0 : mg.generation,
                cache_weights_fp16, kmax, n_slices, w_scale, inv_w_scale,
                cheb_degree, cheb_alpha, cheb_beta, eff_mg_iters, mg_alpha, mg_beta,
            ),
        )
        enqueue_first_pipeline = () -> begin
            _enqueue_ppe_initial_pipeline!(pipeline_plan)
            _enqueue_pcg_chunk!(
                Pressure, ws, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                ws.pcg_scalars, ws.pcg_flags, first_span, start_phase,
                part_val, clip_val, fastmath, always_inline, thr, fblocks,
                precond_id, cheb_degree, cheb_alpha, cheb_beta,
                mg, mg_single_block, mg_blocks, eff_mg_iters, mg_alpha, mg_beta, cache_mode, w_scale,
            )
            first_finalizes && _enqueue_ppe_graph_finalization!(
                Pressure, ws, Position, ParticleType, GroupMarker,
                nf_dev, open_cfg, rho0, g_T, incremental, thr, fblocks,
            )
        end
        if !_launch_or_update_pcg_graph!(ws, pipeline_key, pipeline_signature, enqueue_first_pipeline)
            ws.graph_capture_failures += 1
            ws.direct_batches += 1
            enqueue_first_pipeline()
        elseif can_fast_graph
            captured_exec = get(ws.graphs, pipeline_key, nothing)
            if captured_exec !== nothing
                _store_fast_graph!(ws, PPEFastGraphEntry(
                    captured_exec, fg_flags, fg_ints, fg_floats, fg_ptrs,
                    typeof(SimKernel), typeof(Position), typeof(Velocity),
                    typeof(ParticleType), typeof(GroupMarker),
                ))
            end
        end
    else
        _enqueue_ppe_initial_pipeline!(pipeline_plan)
        ws.direct_batches += 1
    end

    if use_graph && maxiter > 0
        enqueued = first_span
        if first_finalizes && _batch_slot == 0
            _readback_pcg_state!(ws, device_dt, dt_readback_host)
            status, iters_done, device_status = _update_pcg_host_status!(ws)
            pipeline_finalized = device_status != Int32(0) || iters_done >= maxiter
            pcg_done = status != Int32(0) || iters_done >= maxiter
        end
    end

    if mg !== nothing
        if store_mg_meta
            mg.meta_loaded = true
        end
        if need_assemble
            mg.assembled = true
            mg.assembled_key = mg_akey
            mg.assembled_meta = cmeta
            mg.folded_operator = folded_operator
            mg.steps_since_assemble = 0
            ws.coarse_assemblies += 1
        else
            mg.steps_since_assemble += 1
            ws.coarse_reuses += 1
        end
    end

    if _batch_slot != 0
        @cuda threads=1 blocks=1 _save_step_record!(ws.step_batch.device, _batch_slot, ws.pcg_scalars,
            ws.pcg_flags, device_dt, Float64(dt))
        return nothing
    end

    while enqueued < maxiter && !pcg_done
        remaining = first_chunk - enqueued
        chunk_size = use_graph && remaining > 0 ? min(6, remaining) : min(base_chunk, maxiter - enqueued)
        finalizes = chunk_size >= remaining
        repeats = 1
        start_phase = mod(enqueued, 6)
        if use_graph
            prep_key = (precond_id, chunk_size, start_phase, partitioned, use_clip, fastmath, mg_single_block, Int(cache_mode))
            if !(prep_key in ws.graph_prepared)
                stopped_flags = CUDA.fill(Int32(1), PCG_NUM_FLAGS)
                try
                    _enqueue_pcg_chunk!(
                        Pressure, ws, Position, ParticleType, GroupMarker, CellStart, CellID,
                        nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                        ws.pcg_scalars, stopped_flags, chunk_size, start_phase,
                        part_val, clip_val, fastmath, always_inline, thr, fblocks,
                        precond_id, cheb_degree, cheb_alpha, cheb_beta,
                        mg, mg_single_block, mg_blocks, eff_mg_iters, mg_alpha, mg_beta, cache_mode, w_scale,
                    )
                finally
                    CUDA.synchronize()
                    CUDA.unsafe_free!(stopped_flags)
                end
                push!(ws.graph_prepared, prep_key)
            end
            chunk_key = (
                kind = :pcg_chunk,
                n, launch_nf, chunk_size, precond_id, start_phase,
                mg_key_blocks, precond_param, cache_mode, partitioned, use_clip,
                fastmath, always_inline, threads = thr, finalizes,
                type_signature = (
                    typeof(Pressure), typeof(Position), typeof(ParticleType), typeof(GroupMarker),
                    typeof(CellStart), typeof(CellID), typeof(nf_dev), typeof(grid),
                    typeof(SimKernel), typeof(open_cfg), typeof(periodicity),
                ),
            )
            chunk_pointers = _pcg_graph_pointer_signature(
                ws,
                (Pressure, Position, ParticleType, GroupMarker, CellStart, CellID, nf_dev, grid),
                mg, coarse_variant,
            )
            chunk_signature = (
                chunk_pointers,
                (
                    SimKernel, neg2_vol0, open_cfg, periodicity, precond_id,
                    cheb_degree, cheb_alpha, cheb_beta, eff_mg_iters,
                    mg_alpha, mg_beta, mg_blocks, cache_mode, w_scale,
                    mg === nothing ? 0 : mg.capacity, rho0, g_T, incremental,
                ),
            )
            enqueue_chunk = () -> begin
                _enqueue_pcg_chunk!(
                    Pressure, ws, Position, ParticleType, GroupMarker, CellStart, CellID,
                    nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                    ws.pcg_scalars, ws.pcg_flags, chunk_size, start_phase,
                    part_val, clip_val, fastmath, always_inline, thr, fblocks,
                    precond_id, cheb_degree, cheb_alpha, cheb_beta,
                    mg, mg_single_block, mg_blocks, eff_mg_iters, mg_alpha, mg_beta, cache_mode, w_scale,
                )
                finalizes && _enqueue_ppe_graph_finalization!(
                    Pressure, ws, Position, ParticleType, GroupMarker,
                    nf_dev, open_cfg, rho0, g_T, incremental, thr, fblocks,
                )
            end
            if !_launch_or_update_pcg_graph!(ws, chunk_key, chunk_signature, enqueue_chunk)
                ws.graph_capture_failures += 1
                ws.direct_batches += 1
                enqueue_chunk()
            elseif !finalizes
                # Leave 1:6 iterations for the graph carrying finalization.
                repeats = (remaining - 1) ÷ 6
                exec = ws.graphs[chunk_key]
                for _ in 2:repeats
                    CUDA.launch(exec)
                end
                ws.graph_batches += repeats - 1
            end
        else
            ws.direct_batches += 1
            _enqueue_pcg_chunk!(
                Pressure, ws, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                ws.pcg_scalars, ws.pcg_flags, chunk_size, start_phase,
                part_val, clip_val, fastmath, always_inline, thr, fblocks,
                precond_id, cheb_degree, cheb_alpha, cheb_beta,
                mg, mg_single_block, mg_blocks, eff_mg_iters, mg_alpha, mg_beta, cache_mode, w_scale,
            )
        end
        enqueued += repeats * chunk_size
        finalizes || continue
        _readback_pcg_state!(ws, device_dt, dt_readback_host)
        status, iters_done, device_status = _update_pcg_host_status!(ws)
        if use_graph
            pipeline_finalized = device_status != Int32(0) || iters_done >= maxiter
        end
        pcg_done = status != Int32(0) || iters_done >= maxiter
    end

    status = ws.pcg_flags_host[FL_STATUS]
    iter = Int(ws.pcg_flags_host[FL_ITERS])
    has_dirichlet = ws.pcg_flags_host[FL_N_DIR] > Int32(0)
    n_fs = Int(ws.pcg_flags_host[FL_N_FS])
    b2 = ws.pcg_scalars_host[SC_B2]
    r2 = ws.pcg_scalars_host[SC_LAST_R2]

    if status == Int32(3)
        if has_dirichlet && !pipeline_finalized
            @cuda threads=thr blocks=fblocks ppe_set_dirichlet_pressure_kernel!(
                Pressure, ws.free_surface, Position, ParticleType, GroupMarker, nf_dev,
                open_cfg, rho0, g_T, incremental,
            )
        end
        ws.last_pcg_iters = 0
        ws.last_rel_res = 0.0
        ws.last_free_surface_count = n_fs
        ws.total_steps += 1
        ws.total_free_surface_count += n_fs
        ws.max_free_surface_count = max(ws.max_free_surface_count, n_fs)
        ws.interval_steps += 1
        return (0, 0.0)
    end

    if !pipeline_finalized
        if has_dirichlet
            # Preserve Dirichlet p = 0 on free surface and p = p_out on outlet buffers
            @cuda threads=thr blocks=fblocks ppe_set_dirichlet_pressure_kernel!(
                Pressure, ws.free_surface, Position, ParticleType, GroupMarker, nf_dev,
                open_cfg, rho0, g_T, incremental,
            )
        else
            # Zero-sync closed-Neumann pressure mean removal
            @cuda threads=1 blocks=1 ppe_zero_sum_kernel!(ws.pcg_scalars)
            @cuda threads=thr blocks=fblocks ppe_sum_fluid_kernel!(
                Pressure, ParticleType, GroupMarker, nf_dev, open_cfg, ws.pcg_scalars,
            )
            @cuda threads=thr blocks=fblocks ppe_subtract_mean_kernel!(
                Pressure, ParticleType, GroupMarker, nf_dev, open_cfg, ws.pcg_scalars, ws.pcg_flags,
            )
        end
    end

    rel = (b2 > 0.0 && isfinite(b2) && isfinite(r2)) ? sqrt(max(0.0, r2) / b2) : 0.0
    return _record_pcg_result!(ws, iter, rel, n_fs)
end

function _record_pcg_result!(ws, iter, rel, n_fs)
    ws.last_pcg_iters = iter
    ws.last_rel_res = rel
    ws.last_free_surface_count = n_fs
    ws.total_pcg_iters += iter
    ws.total_steps += 1
    ws.max_rel_res = max(ws.max_rel_res, rel)
    ws.total_free_surface_count += n_fs
    ws.max_free_surface_count = max(ws.max_free_surface_count, n_fs)
    ws.interval_pcg_iters += iter
    ws.interval_steps += 1
    ws.interval_max_rel_res = max(ws.interval_max_rel_res, rel)
    return (iter, rel)
end

@inline _mixed_sph_kernel(kernel::CubicSpline) =
    CubicSpline{Float32}(Float32(kernel.eps))
@inline _mixed_sph_kernel(kernel) = kernel

@inline function _ppe_true_residual_relative(ws::PPEWorkspace{Float64})
    b2 = ws.pcg_scalars_host[SC_B2]
    r2 = ws.pcg_scalars_host[SC_LAST_R2]
    return (b2 > 0.0 && isfinite(b2) && isfinite(r2)) ? sqrt(max(0.0, r2) / b2) : 0.0
end

@inline function _ppe_true_residual_converged(ws::PPEWorkspace{Float64}, rtol::Real)
    ws.pcg_flags_host[FL_STATUS] == Int32(3) && return true
    b2 = ws.pcg_scalars_host[SC_B2]
    r2 = ws.pcg_scalars_host[SC_LAST_R2]
    return b2 > 0.0 && isfinite(b2) && isfinite(r2) &&
           sqrt(max(0.0, r2) / b2) <= abs(Float64(rtol))
end

function _ppe_update_true_residual!(
    Pressure::CuVector{Float64},
    ws::PPEWorkspace{Float64},
    Position,
    ParticleType,
    CellStart,
    grid,
    SimKernel::SPHKernelInstance{<:Any, D, Float64},
    SimConstants,
    options::NamedTuple,
) where {D}
    n = length(Position)
    m0 = Float64(SimConstants.m₀)
    rho0 = Float64(SimConstants.ρ₀)
    partitioned = options.WallCellStart !== nothing && options.n_fluid_dev !== nothing
    nf_dev = partitioned ? options.n_fluid_dev : nothing
    launch_nf = (partitioned && 0 <= options.n_fluid <= n) ? options.n_fluid : n
    threads = _warp_threads(options.threads)
    blocks = max(1, cld(launch_nf, threads))
    open_cfg = options.open_boundary === nothing ? nothing :
        (hasproperty(options.open_boundary, :configuration) ? options.open_boundary.configuration : options.open_boundary)

    @cuda threads=1 blocks=1 ppe_zero_last_r2_kernel!(ws.pcg_scalars)
    launch_ppe_apply!(
        ws.Ad, Pressure, ws, Position, ParticleType, CellStart, grid, SimKernel, m0, rho0;
        gauge = Float64(options.gauge),
        free_surface = options.free_surface,
        GroupMarker = options.GroupMarker,
        open_boundary = open_cfg,
        periodicity = options.periodicity,
        CellID = options.CellID,
        n_fluid_dev = nf_dev,
        n_fluid = launch_nf,
        partitioned,
        sph_clip = options.sph_clip,
        fastmath = options.fastmath,
        always_inline = options.always_inline,
        use_device_state = true,
        threads,
    )
    @cuda threads=threads blocks=blocks ppe_true_residual_dot_kernel!(
        ws.r, ws.b, ws.Ad, ws.free_surface, nf_dev, ws.pcg_scalars,
    )
    _readback_pcg_state!(ws)
    return _ppe_true_residual_relative(ws)
end

function _solve_ppe_mixed!(
    Pressure::CuVector{Float64},
    ws::PPEWorkspace{Float64},
    Position,
    Velocity,
    ParticleType,
    CellStart,
    grid,
    SimKernel::SPHKernelInstance{<:Any, D, Float64},
    SimConstants,
    dt::Real,
    options::NamedTuple,
) where {D}
    n = length(Position)
    base_total_iters = ws.total_pcg_iters
    base_total_steps = ws.total_steps
    base_max_rel_res = ws.max_rel_res
    base_total_fs = ws.total_free_surface_count
    base_max_fs = ws.max_free_surface_count
    base_interval_iters = ws.interval_pcg_iters
    base_interval_steps = ws.interval_steps
    base_interval_max_rel = ws.interval_max_rel_res
    mixed = nothing
    inner = nothing
    inner_graph_batches = 0
    inner_direct_batches = 0
    inner_graph_failures = 0
    inner_readbacks = 0
    inner_coarse_assemblies = 0
    inner_coarse_reuses = 0

    prep_options = merge(options, (;
        maxiter = 0,
        preconditioner = :jacobi,
        use_graph = false,
        cache_weights = false,
        cache_weights_fp16 = false,
    ))
    solve_ppe!(
        Pressure, ws, Position, Velocity, ParticleType, CellStart, grid, SimKernel,
        SimConstants, dt; prep_options..., mixed_precision = false,
    )
    rel = if ws.pcg_flags_host[FL_STATUS] == Int32(3)
        0.0
    else
        _ppe_update_true_residual!(
            Pressure, ws, Position, ParticleType, CellStart, grid, SimKernel,
            SimConstants, options,
        )
    end
    total_iters = 0
    strict_fallback = false

    if !_ppe_true_residual_converged(ws, options.rtol)
        mixed = _ensure_mixed_ppe_workspace!(ws, n)
        inner = mixed.solver
        inner_graph_batches = inner.graph_batches
        inner_direct_batches = inner.direct_batches
        inner_graph_failures = inner.graph_capture_failures
        inner_readbacks = inner.readbacks
        inner_coarse_assemblies = inner.coarse_assemblies
        inner_coarse_reuses = inner.coarse_reuses
        kernel32 = SPHKernelInstance{D, Float32}(
            _mixed_sph_kernel(SimKernel.kernel);
            h = Float32(SimKernel.h),
            k = Float32(SimKernel.k),
            sph_clip_padding = Float32(SimKernel.sph_clip_H - SimKernel.H),
        )
        inner_rtol = max(abs(Float64(options.rtol)), Float64(sqrt(eps(Float32))))
        inner_options = merge(options, (;
            rtol = inner_rtol,
            incremental = true,
            incremental_guess_is_zero = true,
            _rhs_override = ws.r,
            _diag_override = ws.diag,
            _free_surface_override = ws.free_surface,
            _flags_override = ws.pcg_flags,
        ))
        threads = _warp_threads(options.threads)
        blocks = max(1, cld(n, threads))
        nf_dev = options.WallCellStart !== nothing && options.n_fluid_dev !== nothing ?
                 options.n_fluid_dev : nothing

        for pass in 1:2
            _ppe_true_residual_converged(ws, options.rtol) && break
            fill!(mixed.correction, zero(Float32))
            pass_options = pass == 1 ? inner_options :
                          merge(inner_options, (; reassemble_coarse = false))
            iter, _ = solve_ppe!(
                mixed.correction, inner, Position, Velocity, ParticleType, CellStart, grid,
                kernel32, SimConstants, dt; pass_options...,
            )
            total_iters += iter
            @cuda threads=threads blocks=blocks ppe_add_correction_kernel!(
                Pressure, mixed.correction, nf_dev,
            )
            rel = _ppe_update_true_residual!(
                Pressure, ws, Position, ParticleType, CellStart, grid, SimKernel,
                SimConstants, options,
            )
        end
    end

    if !_ppe_true_residual_converged(ws, options.rtol) && options.maxiter > 0
        strict_fallback = true
        exact_options = merge(options, (; mixed_precision = false))
        iter, rel = solve_ppe!(
            Pressure, ws, Position, Velocity, ParticleType, CellStart, grid, SimKernel,
            SimConstants, dt; exact_options...,
        )
        total_iters += iter
    end

    n_fs = ws.last_free_surface_count
    if !strict_fallback && ws.pcg_flags_host[FL_STATUS] != Int32(3)
        ws.pcg_flags_host[FL_STATUS] = Int32(1)
    end
    ws.pcg_flags_host[FL_ITERS] = Int32(total_iters)
    ws.pcg_flags_host[FL_MAXITER] = Int32(options.maxiter)
    ws.last_pcg_iters = total_iters
    ws.last_rel_res = rel
    ws.total_pcg_iters = base_total_iters + total_iters
    ws.total_steps = base_total_steps + 1
    ws.max_rel_res = max(base_max_rel_res, rel)
    ws.last_free_surface_count = n_fs
    ws.total_free_surface_count = base_total_fs + n_fs
    ws.max_free_surface_count = max(base_max_fs, n_fs)
    ws.interval_pcg_iters = base_interval_iters + total_iters
    ws.interval_steps = base_interval_steps + 1
    ws.interval_max_rel_res = max(base_interval_max_rel, rel)
    if inner !== nothing
        ws.graph_batches += inner.graph_batches - inner_graph_batches
        ws.direct_batches += inner.direct_batches - inner_direct_batches
        ws.graph_capture_failures += inner.graph_capture_failures - inner_graph_failures
        ws.graph_capture_error === nothing && (ws.graph_capture_error = inner.graph_capture_error)
        ws.readbacks += inner.readbacks - inner_readbacks
        ws.coarse_assemblies += inner.coarse_assemblies - inner_coarse_assemblies
        ws.coarse_reuses += inner.coarse_reuses - inner_coarse_reuses
    end
    return (total_iters, rel)
end

end

