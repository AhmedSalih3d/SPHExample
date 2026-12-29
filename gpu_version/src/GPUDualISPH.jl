# Included in GPUDualDevice. Distributed Dual-GPU matrix-free ISPH (Pressure Poisson Equation)
# backend supporting 2D/3D, Float32/Float64, P2P / host-staged / virtual (0, 0) execution,
# overlapped PCG search-direction halo exchange, distributed 2-scalar PCG dot products,
# free-surface (:kernel_sum and :geometric), density-invariant RHS, Adami/Neumann wall BCs,
# dynamic cut rebalancing, probes, damping, external forces, moving walls, VTKHDF & LiveViewer.

const _DUAL_ISPH_FORCE_SEGMENTED_GRAPH = Ref(false)

struct DualISPHSegmentedPCG
    pack::Tuple{Union{Nothing, CUDA.CuGraphExec}, Union{Nothing, CUDA.CuGraphExec}}
    spmv::Tuple{CUDA.CuGraphExec, CUDA.CuGraphExec}
    prz::Tuple{CUDA.CuGraphExec, CUDA.CuGraphExec}
    beta_pack::Tuple{CUDA.CuGraphExec, CUDA.CuGraphExec}
    beta_last::Tuple{CUDA.CuGraphExec, CUDA.CuGraphExec}
end

mutable struct DualISPHRankState{D, T <: AbstractFloat}
    ppe::GPUPPE.PPEWorkspace{T}
    acc_proj::CuVector{SVector{D, T}}
    shift::CuVector{SVector{D, T}}
    # Halo exchange buffers (scalar T, UInt8 free-surface, vector SVector{D, T})
    send_scalar::CuVector{T}
    recv_scalar::CuVector{T}
    host_scalar::PortableHostBuffer{T}
    send_u8::CuVector{UInt8}
    recv_u8::CuVector{UInt8}
    host_u8::PortableHostBuffer{UInt8}
    send_vec::CuVector{SVector{D, T}}
    recv_vec::CuVector{SVector{D, T}}
    host_vec::PortableHostBuffer{SVector{D, T}}
    # Device & zero-copy mapped / pinned host reduction scratch (CUDA.allowscalar(false) safe)
    red_dev::CuVector{T}
    red_mapped::MappedHostStats{T}
    red_mapped_dev::Union{Nothing, CuVector{T}}
    red_mapped_peer_dev::Union{Nothing, CuVector{T}}
    red_host::PortableHostBuffer{T}
    # Device-side PCG scalar state: [1]=rz, [2]=rr, [3]=alpha, [4]=beta, [5]=active, [6]=tol2, [7]=iters_done
    pcg_scalars::CuVector{T}
    dot_ready_ev::CuEvent
    pcg_chunk_cache::Vector{Pair{Any, CUDA.CuGraphExec}}
    pcg_seg_cache::Vector{Pair{Any, DualISPHSegmentedPCG}}
    dt_dev::CuVector{Float64}
    dt_mapped::MappedHostStats{Float64}
    dt_mapped_dev::Union{Nothing, CuVector{Float64}}
    dt_host::PortableHostBuffer{Float64}
    total_pcg_iters::Int
    total_ppe_solves::Int
    max_rel_res::Float64
    mg_assemble_step::Int
    mg_assemble_key::Any
end

function _alloc_dual_isph_rank(r::DualRankState{D, T}, viscosity) where {D, T}
    CUDA.device!(r.dev) do
        cap = max(64, r.backing.capacity)
        use_zc = r.use_zero_copy_stats
        # 9 slots: 1:3 = bank 0 (dAd / setup), 4:6 = bank 1 (rr, rz), 7:9 = host convergence check (rr, active, iters)
        red_mapped = use_zc ? MappedHostStats{T}(9) : MappedHostStats{T}(0)
        red_mapped_dev = red_mapped.capacity > 0 ? mapped_device_view(red_mapped) : nothing
        red_host = red_mapped_dev === nothing ? PortableHostBuffer{T}(6) : PortableHostBuffer{T}(0)
        dt_mapped = use_zc ? MappedHostStats{Float64}(2) : MappedHostStats{Float64}(0)
        dt_mapped_dev = dt_mapped.capacity > 0 ? mapped_device_view(dt_mapped) : nothing
        dt_host = dt_mapped_dev === nothing ? PortableHostBuffer{Float64}(2) : PortableHostBuffer{Float64}(0)
        dot_ready_ev = CuEvent(CUDA.EVENT_DISABLE_TIMING)
        acc_proj = CUDA.zeros(SVector{D, T}, cap)
        shift = CUDA.zeros(SVector{D, T}, cap)
        return DualISPHRankState{D, T}(
            GPUPPE.PPEWorkspace{T}(cap; sps = viscosity isa LaminarSPS, scratch_pools = (acc_proj, shift)),
            acc_proj,
            shift,
            CuVector{T}(undef, 1),
            CuVector{T}(undef, 1),
            PortableHostBuffer{T}(0),
            CuVector{UInt8}(undef, 1),
            CuVector{UInt8}(undef, 1),
            PortableHostBuffer{UInt8}(0),
            CuVector{SVector{D, T}}(undef, 1),
            CuVector{SVector{D, T}}(undef, 1),
            PortableHostBuffer{SVector{D, T}}(0),
            CUDA.zeros(T, 6),
            red_mapped, red_mapped_dev, nothing, red_host,
            CUDA.zeros(T, 8), dot_ready_ev, Pair{Any, CUDA.CuGraphExec}[], Pair{Any, DualISPHSegmentedPCG}[],
            CUDA.zeros(Float64, 2),
            dt_mapped, dt_mapped_dev, dt_host,
            0, 0, 0.0, -1, nothing,
        )
    end
end

function _link_dual_isph_peers!(ranks::Tuple{DualRankState, DualRankState},
                                istates::Tuple{DualISPHRankState, DualISPHRankState})
    for r_idx in 1:2
        r = ranks[r_idx]
        is = istates[r_idx]
        peer_is = istates[3 - r_idx]
        if peer_is.red_mapped.capacity > 0
            is.red_mapped_peer_dev = CUDA.device!(r.dev) do
                mapped_device_view(peer_is.red_mapped)
            end
        end
    end
    return nothing
end

function _ensure_dual_isph_capacity!(r::DualRankState{D, T}, is::DualISPHRankState{D, T}, viscosity) where {D, T}
    need = max(1, r.n_total)
    if length(is.ppe.b) < need
        CUDA.device!(r.dev) do
            new_cap = max(need, r.backing.capacity)
            is.acc_proj = CUDA.zeros(SVector{D, T}, new_cap)
            is.shift = CUDA.zeros(SVector{D, T}, new_cap)
            is.ppe = GPUPPE.PPEWorkspace{T}(new_cap; sps = viscosity isa LaminarSPS, scratch_pools = (is.acc_proj, is.shift))
        end
    end
    CUDA.device!(r.dev) do
        if r.n_send > 0
            is.send_scalar = _ensure_cuvec!(is.send_scalar, r.n_send)
            is.send_u8 = _ensure_cuvec!(is.send_u8, r.n_send)
            is.send_vec = _ensure_cuvec!(is.send_vec, r.n_send)
        end
        if r.n_recv > 0
            is.recv_scalar = _ensure_cuvec!(is.recv_scalar, r.n_recv)
            is.recv_u8 = _ensure_cuvec!(is.recv_u8, r.n_recv)
            is.recv_vec = _ensure_cuvec!(is.recv_vec, r.n_recv)
        end
    end
    return nothing
end

function _free_dual_isph_rank!(is::DualISPHRankState)
    free_portable!(is.host_scalar)
    free_portable!(is.host_u8)
    free_portable!(is.host_vec)
    free_mapped!(is.red_mapped)
    free_portable!(is.red_host)
    free_mapped!(is.dt_mapped)
    free_portable!(is.dt_host)
    return nothing
end

# -----------------------------------------------------------------------------
# Device Kernels for Distributed Dual-GPU ISPH
# -----------------------------------------------------------------------------

function dual_isph_dt_reduce_kernel!(
    out::CuDeviceVector{Float64},
    Velocity::CuDeviceVector{SVector{D, T}},
    Acc::CuDeviceVector{SVector{D, T}},
    ParticleType::CuDeviceVector,
    owned_indices::CuDeviceVector{Int32},
    n_owned::Int32,
) where {D, T}
    tid = threadIdx().x
    idx = (blockIdx().x - Int32(1)) * blockDim().x + tid
    v2_max = 0.0
    a2_max = 0.0
    stride = blockDim().x * gridDim().x
    @inbounds while idx <= n_owned
        i = owned_indices[idx]
        if ParticleType[i] == Fluid
            v = Velocity[i]
            a = Acc[i]
            v2 = Float64(dot(v, v))
            a2 = Float64(dot(a, a))
            v2 > v2_max && (v2_max = v2)
            a2 > a2_max && (a2_max = a2)
        end
        idx += stride
    end
    # Warp & block max reduction via shared memory
    shv = CuStaticSharedArray(Float64, 256)
    sha = CuStaticSharedArray(Float64, 256)
    @inbounds shv[tid] = v2_max
    @inbounds sha[tid] = a2_max
    sync_threads()
    off = blockDim().x >> 1
    while off > Int32(0)
        if tid <= off
            @inbounds begin
                v_other = shv[tid + off]
                a_other = sha[tid + off]
                v_other > shv[tid] && (shv[tid] = v_other)
                a_other > sha[tid] && (sha[tid] = a_other)
            end
        end
        sync_threads()
        off >>= 1
    end
    if tid == Int32(1)
        @inbounds begin
            out[1] = shv[1]
            out[2] = sha[1]
        end
    end
    return nothing
end

function dual_isph_predictor_update_owned_kernel!(
    Position::CuDeviceVector{SVector{D, TP}},
    Velocity::CuDeviceVector{SVector{D, T}},
    Acc::CuDeviceVector{SVector{D, T}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    owned_indices::CuDeviceVector{Int32},
    dt::T,
    n_owned::Int32,
    open_cfg,
) where {D, T, TP}
    k = thread_index()
    k <= n_owned || return nothing
    @inbounds begin
        i = owned_indices[k]
        pti = Int32(ParticleType[i])
        pti == Int32(Fluid) || return nothing
        grpi = open_cfg === nothing ? Int32(0) : Int32(GroupMarker[i])
        if GPUPPE._is_inlet_buffer(open_cfg, grpi)
            v_in = GPUPPE._inlet_velocity(open_cfg, Val(D), T)
            Velocity[i] = v_in
            Position[i] = Position[i] + SVector{D, TP}(dt * v_in)
        elseif GPUPPE._is_outlet_buffer(open_cfg, grpi)
            v_out = Velocity[i]
            Position[i] = Position[i] + SVector{D, TP}(dt * v_out)
        else
            vi = Velocity[i] + dt * Acc[i]
            Velocity[i] = vi
            Position[i] = Position[i] + SVector{D, TP}(dt * vi)
        end
    end
    return nothing
end

function dual_isph_corrector_update_owned_kernel!(
    Position::CuDeviceVector{SVector{D, TP}},
    Velocity::CuDeviceVector{SVector{D, T}},
    AccProj::CuDeviceVector{SVector{D, T}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    owned_indices::CuDeviceVector{Int32},
    dt::T,
    n_owned::Int32,
    open_cfg,
) where {D, T, TP}
    k = thread_index()
    k <= n_owned || return nothing
    @inbounds begin
        i = owned_indices[k]
        pti = Int32(ParticleType[i])
        grpi = open_cfg === nothing ? Int32(0) : Int32(GroupMarker[i])
        if GPUPPE._is_interior_fluid(open_cfg, pti, grpi)
            ap = AccProj[i]
            Velocity[i] = Velocity[i] + dt * ap
            Position[i] = Position[i] + SVector{D, TP}((T(0.5) * dt * dt) * ap)
        end
    end
    return nothing
end

function dual_isph_apply_shift_owned_kernel!(
    Position::CuDeviceVector{SVector{D, TP}},
    Velocity::CuDeviceVector{SVector{D, T}},
    Shift::CuDeviceVector{SVector{D, T}},
    VelShift::CuDeviceVector{SVector{D, T}},
    ParticleType::CuDeviceVector,
    owned_indices::CuDeviceVector{Int32},
    n_owned::Int32,
) where {D, T, TP}
    k = thread_index()
    k <= n_owned || return nothing
    @inbounds begin
        i = owned_indices[k]
        if ParticleType[i] == Fluid
            Position[i] = Position[i] + SVector{D, TP}(Shift[i])
            Velocity[i] = Velocity[i] + VelShift[i]
        end
    end
    return nothing
end

function dual_isph_rhs_stats_kernel!(
    red::CuDeviceVector{T},
    b::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    ParticleType::CuDeviceVector,
    GroupMarker,
    owned_indices::CuDeviceVector{Int32},
    n_owned::Int32,
    open_cfg,
) where {T}
    k = thread_index()
    sb = zero(T)
    nact = Int32(0)
    nfs = Int32(0)
    if k <= n_owned
        @inbounds begin
            i = owned_indices[k]
            pti = Int32(ParticleType[i])
            grpi = open_cfg === nothing ? Int32(0) : Int32(GroupMarker[i])
            if pti == Int32(Fluid)
                if free_surface[i] != UInt8(0)
                    nfs = Int32(1)
                elseif GPUPPE._is_interior_fluid(open_cfg, pti, grpi)
                    sb = b[i]
                    nact = Int32(1)
                end
            end
        end
    end
    bs, ds, fs, _ = GPUPPE._block_sum_rhs_stats(sb, nfs, nact, Int32(0))
    if threadIdx().x == Int32(1)
        bs != zero(T) && GPUPPE._red_add_pcg!(red, Int32(1), bs)
        fs != Int32(0) && GPUPPE._red_add_pcg!(red, Int32(2), T(fs))
        ds != Int32(0) && GPUPPE._red_add_pcg!(red, Int32(3), T(ds))
    end
    return nothing
end

function dual_isph_prepare_kernel!(
    red::CuDeviceVector{T},
    Pressure::CuDeviceVector{T},
    b::CuDeviceVector{T},
    diag::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    ParticleType::CuDeviceVector,
    GroupMarker,
    is_owned_sorted::CuDeviceVector{UInt8},
    has_dir::Bool,
    b_mean::T,
    g_reg::T,
    n_total::Int32,
    open_cfg,
) where {T}
    i = thread_index()
    b2_c = zero(T)
    if i <= n_total
        @inbounds begin
            pti = Int32(ParticleType[i])
            grpi = open_cfg === nothing ? Int32(0) : Int32(GroupMarker[i])
            is_dir = has_dir && free_surface[i] != UInt8(0)
            if GPUPPE._is_interior_fluid(open_cfg, pti, grpi) && !is_dir
                if is_owned_sorted[i] != UInt8(0)
                    bi = has_dir ? b[i] : (b[i] - b_mean)
                    b[i] = bi
                    b2_c = bi * bi
                    inv_diag[i] = inv(diag[i] + g_reg)
                else
                    b[i] = zero(T)
                    inv_diag[i] = zero(T)
                end
            else
                Pressure[i] = zero(T)
                b[i] = zero(T)
                inv_diag[i] = zero(T)
            end
        end
    end
    blk_b2 = GPUPPE._block_sum_T(b2_c)
    if threadIdx().x == Int32(1) && blk_b2 != zero(T)
        GPUPPE._red_add_pcg!(red, Int32(1), blk_b2)
    end
    return nothing
end

# Fused prepare + PCG init for zero initial guess (p₀ = 0, e.g. pressure_incremental = true):
# skips the redundant Ad = A * 0 SpMV, halo exchange, pcg_init kernel, and extra host sync.
function dual_isph_prepare_zero_init_kernel!(
    red::CuDeviceVector{T},
    Pressure::CuDeviceVector{T},
    b::CuDeviceVector{T},
    r::CuDeviceVector{T},
    z::CuDeviceVector{T},
    d::CuDeviceVector{T},
    diag::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    ParticleType::CuDeviceVector,
    GroupMarker,
    is_owned_sorted::CuDeviceVector{UInt8},
    has_dir::Bool,
    b_mean::T,
    g_reg::T,
    n_total::Int32,
    open_cfg,
) where {T}
    i = thread_index()
    b2_c = zero(T)
    rz_c = zero(T)
    if i <= n_total
        @inbounds begin
            Pressure[i] = zero(T)
            pti = Int32(ParticleType[i])
            grpi = open_cfg === nothing ? Int32(0) : Int32(GroupMarker[i])
            is_dir = has_dir && free_surface[i] != UInt8(0)
            if GPUPPE._is_interior_fluid(open_cfg, pti, grpi) && !is_dir && is_owned_sorted[i] != UInt8(0)
                bi = has_dir ? b[i] : (b[i] - b_mean)
                idi = inv(diag[i] + g_reg)
                zi = bi * idi
                b[i] = bi
                inv_diag[i] = idi
                r[i] = bi
                z[i] = zi
                d[i] = zi
                b2_c = bi * bi
                rz_c = bi * zi
            else
                b[i] = zero(T)
                inv_diag[i] = zero(T)
                r[i] = zero(T)
                z[i] = zero(T)
                d[i] = zero(T)
            end
        end
    end
    s_b2, s_rz = GPUPPE._block_sum_2T(b2_c, rz_c)
    if threadIdx().x == Int32(1)
        s_b2 != zero(T) && GPUPPE._red_add_pcg!(red, Int32(1), s_b2)
        s_rz != zero(T) && GPUPPE._red_add_pcg!(red, Int32(2), s_rz)
    end
    return nothing
end

# Matrix-free PPE SpMV over an explicit owned-fluid index subset (`interior` or `interface`),
# optionally accumulating `<x, y>` into `red[1]` in the same kernel pass.
function dual_isph_ppe_apply_subset_kernel!(
    y::CuDeviceVector{T},
    red,
    x::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    CellStart::CuDeviceVector{Int32},
    CellID,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    neg2_vol0::T,
    g_reg::T,
    has_dir::Bool,
    target_indices::CuDeviceVector{Int32},
    n_targets::Int32,
    pcg_scalars,
    ::Val{Partitioned},
    ::Val{SphClip},
    ::Val{AccumDot},
) where {D, T, TP, Partitioned, SphClip, AccumDot}
    if pcg_scalars !== nothing && (@inbounds pcg_scalars[5] == zero(T))
        return nothing
    end
    k = thread_index()
    contrib = zero(T)
    if k <= n_targets
        @inbounds begin
            i = target_indices[k]
            if ParticleType[i] == Fluid
                grid = load_grid(gridarg)
                yi = GPUPPE._ppe_apply_at(
                    i, x, free_surface, Position, ParticleType, nothing, CellStart, CellID,
                    grid, SimKernel, neg2_vol0, g_reg, has_dir, nothing, nothing,
                    Val(Partitioned), Val(SphClip),
                )
                y[i] = yi
                if AccumDot
                    contrib = x[i] * yi
                end
            else
                y[i] = zero(T)
            end
        end
    end
    if AccumDot
        blk = GPUPPE._block_sum_T(contrib)
        if threadIdx().x == Int32(1) && blk != zero(T)
            GPUPPE._red_add_pcg!(red, Int32(1), blk)
        end
    end
    return nothing
end

function dual_isph_pcg_init_kernel!(
    red::CuDeviceVector{T},
    b::CuDeviceVector{T},
    Ad::CuDeviceVector{T},
    r::CuDeviceVector{T},
    z::CuDeviceVector{T},
    d::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    is_owned_sorted::CuDeviceVector{UInt8},
    n_total::Int32,
) where {T}
    i = thread_index()
    r2_c = zero(T)
    rz_c = zero(T)
    if i <= n_total
        @inbounds begin
            if is_owned_sorted[i] != UInt8(0) && inv_diag[i] != zero(T)
                ri = b[i] - Ad[i]
                zi = ri * inv_diag[i]
                r[i] = ri
                z[i] = zi
                d[i] = zi
                r2_c = ri * ri
                rz_c = ri * zi
            else
                r[i] = zero(T)
                z[i] = zero(T)
                d[i] = zero(T)
            end
        end
    end
    s_r2, s_rz = GPUPPE._block_sum_2T(r2_c, rz_c)
    if threadIdx().x == Int32(1)
        s_r2 != zero(T) && GPUPPE._red_add_pcg!(red, Int32(1), s_r2)
        s_rz != zero(T) && GPUPPE._red_add_pcg!(red, Int32(2), s_rz)
    end
    return nothing
end

function dual_isph_pcg_update_pr_z_kernel!(
    red::CuDeviceVector{T},
    Pressure::CuDeviceVector{T},
    r::CuDeviceVector{T},
    z::CuDeviceVector{T},
    d::CuDeviceVector{T},
    Ad::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    owned_indices::CuDeviceVector{Int32},
    alpha::T,
    n_owned::Int32,
) where {T}
    k = thread_index()
    r2_c = zero(T)
    rz_c = zero(T)
    if k <= n_owned
        @inbounds begin
            i = owned_indices[k]
            idi = inv_diag[i]
            if idi != zero(T)
                Pressure[i] += alpha * d[i]
                ri = r[i] - alpha * Ad[i]
                zi = ri * idi
                r[i] = ri
                z[i] = zi
                r2_c = ri * ri
                rz_c = ri * zi
            end
        end
    end
    s_r2, s_rz = GPUPPE._block_sum_2T(r2_c, rz_c)
    if threadIdx().x == Int32(1)
        s_r2 != zero(T) && GPUPPE._red_add_pcg!(red, Int32(1), s_r2)
        s_rz != zero(T) && GPUPPE._red_add_pcg!(red, Int32(2), s_rz)
    end
    return nothing
end

function dual_isph_pcg_update_d_kernel!(
    d::CuDeviceVector{T},
    z::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    owned_indices::CuDeviceVector{Int32},
    beta::T,
    n_owned::Int32,
) where {T}
    k = thread_index()
    k <= n_owned || return nothing
    @inbounds begin
        i = owned_indices[k]
        if inv_diag[i] != zero(T)
            d[i] = z[i] + beta * d[i]
        end
    end
    return nothing
end

function dual_isph_pcg_init_scalars_kernel!(
    sc::CuDeviceVector{T},
    red::CuDeviceVector{T},
    rz::T,
    rr::T,
    tol2::T,
) where {T}
    @inbounds begin
        sc[1] = rz
        sc[2] = rr
        sc[3] = zero(T)
        sc[4] = zero(T)
        sc[5] = one(T)
        sc[6] = tol2
        sc[7] = zero(T)
        red[1] = zero(T)
        red[2] = zero(T)
    end
    return nothing
end

function dual_isph_pcg_init_scalars_mg_kernel!(
    sc::CuDeviceVector{T},
    red::CuDeviceVector{T},
    loc::CuDeviceVector{T},
    peer::CuDeviceVector{T},
    rr::T,
    tol2::T,
) where {T}
    @inbounds begin
        rz = loc[1] + peer[1]
        sc[1] = rz
        sc[2] = rr
        sc[3] = zero(T)
        sc[4] = zero(T)
        sc[5] = (rz > zero(T) && isfinite(rz)) ? one(T) : zero(T)
        sc[6] = tol2
        sc[7] = zero(T)
        red[1] = zero(T)
        red[2] = zero(T)
    end
    return nothing
end

function dual_isph_copy_red_and_zero_kernel!(
    dst::CuDeviceVector{T},
    dst_off::Int32,
    src::CuDeviceVector{T},
    k::Int32,
    zero_n::Int32,
) where {T}
    @inbounds for j in Int32(1):k
        dst[dst_off + j] = src[j]
    end
    @inbounds for j in Int32(1):zero_n
        src[j] = zero(T)
    end
    return nothing
end

function dual_isph_pcg_alpha_kernel!(
    sc::CuDeviceVector{T},
    loc::CuDeviceVector{T},
    peer::CuDeviceVector{T},
) where {T}
    @inbounds if sc[5] != zero(T)
        dAd = loc[1] + peer[1]
        if dAd > zero(T) && isfinite(dAd)
            sc[3] = sc[1] / dAd
        else
            sc[3] = zero(T)
            sc[5] = zero(T)
        end
    end
    return nothing
end

function dual_isph_pcg_update_pr_z_dev_kernel!(
    red::CuDeviceVector{T},
    Pressure::CuDeviceVector{T},
    r::CuDeviceVector{T},
    z::CuDeviceVector{T},
    d::CuDeviceVector{T},
    Ad::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    owned_indices::CuDeviceVector{Int32},
    sc::CuDeviceVector{T},
    loc::CuDeviceVector{T},
    peer::CuDeviceVector{T},
    n_owned::Int32,
) where {T}
    @inbounds sc[5] == zero(T) && return nothing
    dAd = @inbounds (loc[1] + peer[1])
    if !(dAd > zero(T) && isfinite(dAd))
        if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
            @inbounds begin
                sc[3] = zero(T)
                sc[5] = zero(T)
            end
        end
        return nothing
    end
    alpha = @inbounds (sc[1] / dAd)
    k = thread_index()
    r2_c = zero(T)
    rz_c = zero(T)
    if k <= n_owned
        @inbounds begin
            i = owned_indices[k]
            idi = inv_diag[i]
            if idi != zero(T)
                Pressure[i] += alpha * d[i]
                ri = r[i] - alpha * Ad[i]
                zi = ri * idi
                r[i] = ri
                z[i] = zi
                r2_c = ri * ri
                rz_c = ri * zi
            end
        end
    end
    s_r2, s_rz = GPUPPE._block_sum_2T(r2_c, rz_c)
    if threadIdx().x == Int32(1)
        s_r2 != zero(T) && GPUPPE._red_add_pcg!(red, Int32(1), s_r2)
        s_rz != zero(T) && GPUPPE._red_add_pcg!(red, Int32(2), s_rz)
    end
    return nothing
end

function dual_isph_pcg_beta_kernel!(
    sc::CuDeviceVector{T},
    loc::CuDeviceVector{T},
    peer::CuDeviceVector{T},
    write_check::Bool,
    ppe_flags,
) where {T}
    @inbounds begin
        if sc[5] != zero(T)
            rr = loc[4] + peer[4]
            rz_new = loc[5] + peer[5]
            sc[2] = rr
            sc[7] += one(T)
            if rr <= sc[6] || !(rz_new > zero(T) && isfinite(rz_new))
                sc[4] = zero(T)
                sc[5] = zero(T)
                if ppe_flags !== nothing
                    ppe_flags[GPUPPE.FL_STATUS] = Int32(1)
                end
            else
                sc[4] = rz_new / sc[1]
                sc[1] = rz_new
            end
        end
        if write_check
            loc[7] = sc[2]
            loc[8] = sc[5]
            loc[9] = sc[7]
        end
    end
    return nothing
end

function dual_isph_mg_assign_ids_kernel!(
    coarse_id::CuDeviceVector{Int32},
    inv_diag::CuDeviceVector{T},
    is_owned_sorted::CuDeviceVector{UInt8},
    CellID::CuDeviceVector{Int32},
    gridarg,
    meta_dev,
    ppe_scalars::CuDeviceVector{T},
    ppe_flags::CuDeviceVector{Int32},
    g_reg::T,
    has_dir::Bool,
    n_total::Int32,
) where {T}
    i = thread_index()
    if i == Int32(1)
        @inbounds begin
            ppe_scalars[GPUPPE.SC_GAUGE] = g_reg
            ppe_flags[GPUPPE.FL_STATUS] = Int32(0)
            ppe_flags[GPUPPE.FL_N_DIR] = has_dir ? Int32(1) : Int32(0)
        end
    end
    i <= n_total || return nothing
    @inbounds begin
        if is_owned_sorted[i] != UInt8(0) && inv_diag[i] != zero(T)
            grid = load_grid(gridarg)
            meta = meta_dev[1]
            _, cc = GPUPPE._coarse_coords_and_id(grid, meta, CellID[i])
            coarse_id[i] = cc
        else
            coarse_id[i] = Int32(0)
        end
    end
    return nothing
end

function dual_isph_mg_restrict_init_kernel!(
    r_c::CuDeviceVector{T},
    r::CuDeviceVector{T},
    coarse_id::CuDeviceVector{Int32},
    owned_indices::CuDeviceVector{Int32},
    n_owned::Int32,
) where {T}
    k = thread_index()
    k <= n_owned || return nothing
    @inbounds begin
        i = owned_indices[k]
        ci = coarse_id[i]
        if ci != Int32(0)
            ri = r[i]
            ri != zero(T) && GPUPPE._mg_atomic_add!(r_c, ci, ri)
        end
    end
    return nothing
end

function dual_isph_mg_prolong_init_kernel!(
    red::CuDeviceVector{T},
    z::CuDeviceVector{T},
    d::CuDeviceVector{T},
    r::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    coarse_id::CuDeviceVector{Int32},
    u_c::CuDeviceVector{T},
    owned_indices::CuDeviceVector{Int32},
    n_owned::Int32,
) where {T}
    k = thread_index()
    r2_c = zero(T)
    rz_c = zero(T)
    if k <= n_owned
        @inbounds begin
            i = owned_indices[k]
            idi = inv_diag[i]
            if idi != zero(T)
                ri = r[i]
                ci = coarse_id[i]
                zi = ri * idi + (ci != Int32(0) ? u_c[ci] : zero(T))
                z[i] = zi
                d[i] = zi
                r2_c = ri * ri
                rz_c = ri * zi
            end
        end
    end
    s_r2, s_rz = GPUPPE._block_sum_2T(r2_c, rz_c)
    if threadIdx().x == Int32(1)
        s_r2 != zero(T) && GPUPPE._red_add_pcg!(red, Int32(1), s_r2)
        s_rz != zero(T) && GPUPPE._red_add_pcg!(red, Int32(2), s_rz)
    end
    return nothing
end

function dual_isph_pcg_update_pr_mg_restrict_dev_kernel!(
    red::CuDeviceVector{T},
    Pressure::CuDeviceVector{T},
    r::CuDeviceVector{T},
    d::CuDeviceVector{T},
    Ad::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    coarse_id::CuDeviceVector{Int32},
    r_c::CuDeviceVector{T},
    owned_indices::CuDeviceVector{Int32},
    sc::CuDeviceVector{T},
    loc::CuDeviceVector{T},
    peer::CuDeviceVector{T},
    ppe_flags::CuDeviceVector{Int32},
    n_owned::Int32,
) where {T}
    @inbounds sc[5] == zero(T) && return nothing
    dAd = @inbounds (loc[1] + peer[1])
    if !(dAd > zero(T) && isfinite(dAd))
        if blockIdx().x == Int32(1) && threadIdx().x == Int32(1)
            @inbounds begin
                sc[3] = zero(T)
                sc[5] = zero(T)
                ppe_flags[GPUPPE.FL_STATUS] = Int32(1)
            end
        end
        return nothing
    end
    alpha = @inbounds (sc[1] / dAd)
    k = thread_index()
    r2_c = zero(T)
    if k <= n_owned
        @inbounds begin
            i = owned_indices[k]
            idi = inv_diag[i]
            if idi != zero(T)
                Pressure[i] += alpha * d[i]
                ri = r[i] - alpha * Ad[i]
                r[i] = ri
                r2_c = ri * ri
                ci = coarse_id[i]
                if ci != Int32(0) && ri != zero(T)
                    GPUPPE._mg_atomic_add!(r_c, ci, ri)
                end
            end
        end
    end
    blk_r2 = GPUPPE._block_sum_T(r2_c)
    if threadIdx().x == Int32(1) && blk_r2 != zero(T)
        GPUPPE._red_add_pcg!(red, Int32(1), blk_r2)
    end
    return nothing
end

function dual_isph_pcg_mg_prolong_dot_dev_kernel!(
    red::CuDeviceVector{T},
    z::CuDeviceVector{T},
    r::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    coarse_id::CuDeviceVector{Int32},
    u_c::CuDeviceVector{T},
    owned_indices::CuDeviceVector{Int32},
    sc::CuDeviceVector{T},
    n_owned::Int32,
) where {T}
    @inbounds sc[5] == zero(T) && return nothing
    k = thread_index()
    rz_c = zero(T)
    if k <= n_owned
        @inbounds begin
            i = owned_indices[k]
            idi = inv_diag[i]
            if idi != zero(T)
                ri = r[i]
                ci = coarse_id[i]
                zi = ri * idi + (ci != Int32(0) ? u_c[ci] : zero(T))
                z[i] = zi
                rz_c = ri * zi
            end
        end
    end
    blk_rz = GPUPPE._block_sum_T(rz_c)
    if threadIdx().x == Int32(1) && blk_rz != zero(T)
        GPUPPE._red_add_pcg!(red, Int32(2), blk_rz)
    end
    return nothing
end

function dual_isph_pcg_update_d_dev_kernel!(
    d::CuDeviceVector{T},
    z::CuDeviceVector{T},
    inv_diag::CuDeviceVector{T},
    owned_indices::CuDeviceVector{Int32},
    sc::CuDeviceVector{T},
    n_owned::Int32,
) where {T}
    @inbounds sc[5] == zero(T) && return nothing
    beta = @inbounds sc[4]
    k = thread_index()
    k <= n_owned || return nothing
    @inbounds begin
        i = owned_indices[k]
        if inv_diag[i] != zero(T)
            d[i] = z[i] + beta * d[i]
        end
    end
    return nothing
end

function dual_isph_sum_owned_pressure_kernel!(
    red::CuDeviceVector{T},
    Pressure::CuDeviceVector{T},
    ParticleType::CuDeviceVector,
    owned_indices::CuDeviceVector{Int32},
    n_owned::Int32,
) where {T}
    k = thread_index()
    ps = zero(T)
    cnt = zero(T)
    if k <= n_owned
        @inbounds begin
            i = owned_indices[k]
            if ParticleType[i] == Fluid
                ps = Pressure[i]
                cnt = one(T)
            end
        end
    end
    s_p, s_c = GPUPPE._block_sum_2T(ps, cnt)
    if threadIdx().x == Int32(1)
        s_p != zero(T) && GPUPPE._red_add_pcg!(red, Int32(1), s_p)
        s_c != zero(T) && GPUPPE._red_add_pcg!(red, Int32(2), s_c)
    end
    return nothing
end

function dual_isph_subtract_mean_pressure_kernel!(
    Pressure::CuDeviceVector{T},
    ParticleType::CuDeviceVector,
    mean_p::T,
    n_total::Int32,
) where {T}
    i = thread_index()
    i <= n_total || return nothing
    @inbounds if ParticleType[i] == Fluid
        Pressure[i] -= mean_p
    end
    return nothing
end

function dual_isph_clamp_negative_pressure_kernel!(Pressure::CuDeviceVector{T}, owned_indices, n_owned::Int32) where {T}
    k = thread_index()
    k <= n_owned || return nothing
    @inbounds begin
        i = Int(owned_indices[k])
        if Pressure[i] < zero(T)
            Pressure[i] = zero(T)
        end
    end
    return nothing
end

# -----------------------------------------------------------------------------
# Distributed Halo Exchange Helpers for ISPH Fields
# -----------------------------------------------------------------------------

function _dual_isph_enqueue_halo_field!(
    ranks::Tuple{DualRankState, DualRankState},
    istates::Tuple{DualISPHRankState, DualISPHRankState},
    get_field,
    get_send_buf,
    get_recv_buf,
    get_host_stage,
    transfer_mode::Symbol,
    telemetry::DualSimTelemetry;
    wait_on_compute::Bool = true,
    record_telemetry::Bool = true,
)
    counts = (ranks[1].n_send, ranks[2].n_send)
    (counts[1] == 0 && counts[2] == 0) && return nothing
    for r_idx in 1:2
        r = ranks[r_idx]
        is = istates[r_idx]
        CUDA.device!(r.dev) do
            CUDA.record(r.pack_ready_ev, r.compute_stream)
            CUDA.stream!(r.copy_stream) do
                CUDA.wait(r.pack_ready_ev, r.copy_stream)
                if r.n_send > 0
                    @cuda threads=256 blocks=cld(r.n_send, 256) dual_pack_vec_kernel!(
                        get_send_buf(is), get_field(r, is), r.send_indices, Int32(r.n_send), nothing)
                end
            end
        end
    end
    bytes = _bidirectional_transfer!(
        ranks,
        (get_send_buf(istates[1]), get_send_buf(istates[2])),
        (get_recv_buf(istates[1]), get_recv_buf(istates[2])),
        (get_host_stage(istates[1]), get_host_stage(istates[2])),
        counts, transfer_mode; wait_pack_ready = false,
    )
    if record_telemetry
        telemetry.halo_exchanges += 1
        telemetry.total_halo_bytes += bytes
    end
    for r_idx in 1:2
        r = ranks[r_idx]
        is = istates[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.copy_stream) do
                if r.n_recv > 0
                    @cuda threads=256 blocks=cld(r.n_recv, 256) dual_unpack_vec_kernel!(
                        get_field(r, is), get_recv_buf(is), r.recv_indices, Int32(r.n_recv), nothing)
                end
                CUDA.record(r.halo_ready_ev, r.copy_stream)
                CUDA.record(r.unpack_done_ev, r.copy_stream)
            end
            wait_on_compute && CUDA.wait(r.halo_ready_ev, r.compute_stream)
        end
    end
    if wait_on_compute && (ranks[1].n_box_imgs > 0 || ranks[2].n_box_imgs > 0)
        for r_idx in 1:2
            r = ranks[r_idx]
            is = istates[r_idx]
            r.n_box_imgs == 0 && continue
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    @cuda threads=256 blocks=cld(r.n_box_imgs, 256) _dual_refresh_box_field_kernel!(
                        get_field(r, is), r.box_img_src, r.box_img_dst, Int32(r.n_box_imgs), nothing)
                end
            end
        end
    end
    return nothing
end

_dual_isph_exchange_scalar!(ranks, istates, get_field, transfer_mode, telemetry; wait_on_compute = true, record_telemetry = true) =
    _dual_isph_enqueue_halo_field!(ranks, istates, get_field, is -> is.send_scalar, is -> is.recv_scalar, is -> is.host_scalar, transfer_mode, telemetry; wait_on_compute, record_telemetry)

_dual_isph_exchange_u8!(ranks, istates, get_field, transfer_mode, telemetry; wait_on_compute = true) =
    _dual_isph_enqueue_halo_field!(ranks, istates, get_field, is -> is.send_u8, is -> is.recv_u8, is -> is.host_u8, transfer_mode, telemetry; wait_on_compute)

_dual_isph_exchange_vec!(ranks, istates, get_field, transfer_mode, telemetry; wait_on_compute = true) =
    _dual_isph_enqueue_halo_field!(ranks, istates, get_field, is -> is.send_vec, is -> is.recv_vec, is -> is.host_vec, transfer_mode, telemetry; wait_on_compute)

function _dual_isph_copy_red_kernel!(dst::CuDeviceVector{E}, src::CuDeviceVector{E}, k::Int32) where {E}
    @inbounds for j in Int32(1):k
        dst[j] = src[j]
    end
    return nothing
end

function _dual_isph_read_red!(ranks, istates, k::Int)
    for r_idx in 1:2
        r = ranks[r_idx]
        is = istates[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                if is.red_mapped_dev !== nothing
                    @cuda threads=1 blocks=1 _dual_isph_copy_red_kernel!(is.red_mapped_dev, is.red_dev, Int32(k))
                else
                    GC.@preserve is unsafe_copyto!(pointer(is.red_host.arr), pointer(is.red_dev), k;
                        stream = r.compute_stream, async = true)
                end
            end
        end
    end
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.synchronize(r.compute_stream)
        end
    end
    a1 = istates[1].red_mapped_dev !== nothing ? istates[1].red_mapped.arr : istates[1].red_host.arr
    a2 = istates[2].red_mapped_dev !== nothing ? istates[2].red_mapped.arr : istates[2].red_host.arr
    return ntuple(j -> @inbounds(a1[j] + a2[j]), k)
end

# -----------------------------------------------------------------------------
# Distributed Adaptive ISPH Timestep
# -----------------------------------------------------------------------------

function _dual_isph_compute_dt(
    ranks::Tuple{DualRankState{D, T}, DualRankState{D, T}},
    istates::Tuple{DualISPHRankState{D, T}, DualISPHRankState{D, T}},
    SimKernel::SPHKernelInstance,
    SimConstants,
    viscosity::SPHViscosity,
    scheme::ISPHTimeStepping,
) where {D, T}
    if scheme.fixed_dt !== nothing
        return Float64(scheme.fixed_dt)
    end
    for r_idx in 1:2
        r = ranks[r_idx]
        is = istates[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                if is.dt_mapped_dev !== nothing
                    if r.n_owned > 0
                        @cuda threads=256 blocks=1 dual_isph_dt_reduce_kernel!(
                            is.dt_mapped_dev::CuVector{Float64}, r.gpu.Velocity, r.gpu.Acceleration, r.gpu.Type,
                            r.owned_indices, Int32(r.n_owned),
                        )
                    else
                        fill!(is.dt_mapped_dev::CuVector{Float64}, 0.0)
                    end
                else
                    fill!(is.dt_dev, 0.0)
                    if r.n_owned > 0
                        @cuda threads=256 blocks=1 dual_isph_dt_reduce_kernel!(
                            is.dt_dev, r.gpu.Velocity, r.gpu.Acceleration, r.gpu.Type,
                            r.owned_indices, Int32(r.n_owned),
                        )
                    end
                    GC.@preserve is unsafe_copyto!(pointer(is.dt_host.arr), pointer(is.dt_dev), 2;
                        stream = r.compute_stream, async = true)
                end
            end
        end
    end
    v2_max = 0.0
    a2_max = 0.0
    for r_idx in 1:2
        r = ranks[r_idx]
        is = istates[r_idx]
        CUDA.device!(r.dev) do
            CUDA.synchronize(r.compute_stream)
        end
        arr = is.dt_mapped_dev !== nothing ? is.dt_mapped.arr : is.dt_host.arr
        @inbounds begin
            v2_max = max(v2_max, arr[1])
            a2_max = max(a2_max, arr[2])
        end
    end
    u_max = sqrt(max(0.0, v2_max))
    a_max = sqrt(max(0.0, a2_max))
    dx = Float64(SimConstants.dx)
    h = Float64(SimKernel.h)
    g = abs(Float64(SimConstants.g))
    u_floor = max(u_max, g > 0.0 ? sqrt(g * h) : 1.0)
    dt_conv = scheme.cfl_convective * dx / max(u_floor, 1e-6)
    nu_eff = GPUPPE._effective_nu(viscosity, h, SimConstants.c₀)
    dt_visc = nu_eff > 0.0 ? (scheme.cfl_viscous * h * h / nu_eff) : Inf
    a_eff = max(a_max, g)
    dt_force = a_eff > 1e-12 ? (scheme.cfl_force * sqrt(h / a_eff)) : Inf
    dt = min(dt_conv, dt_visc, dt_force, Float64(scheme.max_dt))
    return isfinite(dt) && dt > 0.0 ? dt : (0.1 * dx)
end

# -----------------------------------------------------------------------------
# Distributed Matrix-Free GPU PCG PPE Solve across 2 GPUs
# -----------------------------------------------------------------------------

function dual_isph_dot_owned_kernel!(
    out::CuDeviceVector{T},
    x::CuDeviceVector{T},
    y::CuDeviceVector{T},
    owned_indices::CuDeviceVector{Int32},
    n_owned::Int32,
) where {T<:Union{Float32, Float64}}
    tid = threadIdx().x
    idx = (blockIdx().x - Int32(1)) * blockDim().x + tid
    stride = blockDim().x * gridDim().x
    s = zero(T)
    @inbounds while idx <= n_owned
        i = owned_indices[idx]
        s += x[i] * y[i]
        idx += stride
    end
    sh = CuStaticSharedArray(T, 256)
    @inbounds sh[tid] = s
    sync_threads()
    st = Int32(128)
    while st >= Int32(1)
        if tid <= st
            @inbounds sh[tid] += sh[tid + st]
        end
        sync_threads()
        st >>= Int32(1)
    end
    if tid == Int32(1)
        GPUPPE._red_add_pcg!(out, Int32(1), @inbounds sh[1])
    end
    return nothing
end

function dual_isph_add_p_inc_kernel!(p_new, p_old, fs_mask, owned_indices, clamp_fs::Bool, n_owned::Int32)
    k = thread_index()
    k > n_owned && return nothing
    @inbounds begin
        i = Int(owned_indices[k])
        if clamp_fs && fs_mask[i] == UInt8(1)
            p_new[i] = zero(eltype(p_new))
        else
            v = p_old[i] + p_new[i]
            p_new[i] = (clamp_fs && v < zero(v)) ? zero(v) : v
        end
    end
    return nothing
end

function dual_isph_pressure_diff_kernel!(dp_out, p_new, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds dp_out[i] = p_new[i] - dp_out[i]
    return nothing
end

function _dual_isph_apply_operator!(
    ranks::Tuple{DualRankState{D, T, TP}, DualRankState{D, T, TP}},
    istates::Tuple{DualISPHRankState{D, T}, DualISPHRankState{D, T}},
    get_x,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    neg2_vol0::T,
    g_reg::T,
    has_dir::Bool,
    use_sph_clip::Bool,
    fastmath::Bool,
    always_inline::Bool,
    threads::Int,
    overlap::Bool,
    transfer_mode::Symbol,
    telemetry::DualSimTelemetry,
    ::Val{AccumDot};
    zero_red::Bool = true,
    use_pcg_scalars::Bool = false,
    record_telemetry::Bool = true,
) where {D, T, TP, AccumDot}
    fm = GPUPPE._use_fastmath(fastmath, T)
    has_local_per = ranks[1].local_periodicity !== nothing
    clip_val = Val(use_sph_clip && D == 3 && !has_local_per)
    # Zero local dot accumulators if requested
    if AccumDot && zero_red
        for r_idx in 1:2
            r = ranks[r_idx]
            is = istates[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    fill!(view(is.red_dev, 1:1), 0.0)
                end
            end
        end
    end

    if has_local_per || ranks[1].open_boundary !== nothing
        # Rank-local periodic axis or open boundaries: reuse GPUPPE.launch_ppe_apply! and accumulate owned dot.
        _dual_isph_exchange_scalar!(ranks, istates, get_x, transfer_mode, telemetry; wait_on_compute = true, record_telemetry)
        m0_fake = -neg2_vol0 / T(2)
        for r_idx in 1:2
            r = ranks[r_idx]
            is = istates[r_idx]
            r.n_total == 0 && continue
            per_tp = r.local_periodicity === nothing ? nothing : convert(AbstractPeriodicBoundary{D, TP}, r.local_periodicity)
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    nf_dev = r.cl.partitioned ? r.cl.n_fluid_dev : nothing
                    nf_host = (r.cl.partitioned && r.open_boundary === nothing && 0 <= r.cl.n_fluid <= r.n_total) ? r.cl.n_fluid : -1
                    GPUPPE.launch_ppe_apply!(
                        is.ppe.Ad, get_x(r, is), is.ppe,
                        r.gpu.Position, r.gpu.Type, r.cl.CellStart, kernel_grid(r.cl),
                        SimKernel, m0_fake, one(T);
                        gauge = g_reg, free_surface = has_dir,
                        GroupMarker = r.gpu.GroupMarker, open_boundary = r.open_boundary,
                        periodicity = per_tp,
                        CellID = r.gpu.CellID, n_fluid_dev = nf_dev, n_fluid = nf_host,
                        partitioned = r.cl.partitioned, sph_clip = false,
                        fastmath, always_inline, threads,
                    )
                    if AccumDot && r.n_owned > 0
                        @cuda threads=256 blocks=min(256, cld(r.n_owned, 256)) dual_isph_dot_owned_kernel!(
                            is.red_dev, get_x(r, is), is.ppe.Ad, r.owned_indices, Int32(r.n_owned))
                    end
                end
            end
        end
        return nothing
    end

    if overlap && ranks[1].n_box_imgs == 0 && ranks[2].n_box_imgs == 0 && ranks[1].backing.slot_tag2 === nothing
        # Start async scalar halo exchange of `x` on copy_stream (without waiting on compute_stream yet!)
        _dual_isph_exchange_scalar!(ranks, istates, get_x, transfer_mode, telemetry; wait_on_compute = false, record_telemetry)
        # Concurrently evaluate strictly interior owned fluid particles on compute_stream!
        for r_idx in 1:2
            r = ranks[r_idx]
            is = istates[r_idx]
            n_int = length(r.interior_fluid_indices)
            n_int == 0 && continue
            sc_arg = use_pcg_scalars ? is.pcg_scalars : nothing
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    @cuda always_inline=always_inline fastmath=fm threads=threads blocks=cld(n_int, threads) dual_isph_ppe_apply_subset_kernel!(
                        is.ppe.Ad, AccumDot ? is.red_dev : nothing, get_x(r, is), is.ppe.free_surface,
                        r.gpu.Position, r.gpu.Type, r.cl.CellStart, r.gpu.CellID, kernel_grid(r.cl),
                        SimKernel, neg2_vol0, g_reg, has_dir, r.interior_fluid_indices, Int32(n_int),
                        sc_arg, Val(r.cl.partitioned), clip_val, Val(AccumDot),
                    )
                end
            end
        end
        # Wait for halo arrival, then evaluate interface owned fluid particles!
        for r_idx in 1:2
            r = ranks[r_idx]
            is = istates[r_idx]
            sc_arg = use_pcg_scalars ? is.pcg_scalars : nothing
            CUDA.device!(r.dev) do
                if r.n_send > 0 || r.n_recv > 0
                    CUDA.wait(r.halo_ready_ev, r.compute_stream)
                end
                n_ifc = length(r.interface_fluid_indices)
                n_ifc == 0 && return
                CUDA.stream!(r.compute_stream) do
                    @cuda always_inline=always_inline fastmath=fm threads=threads blocks=cld(n_ifc, threads) dual_isph_ppe_apply_subset_kernel!(
                        is.ppe.Ad, AccumDot ? is.red_dev : nothing, get_x(r, is), is.ppe.free_surface,
                        r.gpu.Position, r.gpu.Type, r.cl.CellStart, r.gpu.CellID, kernel_grid(r.cl),
                        SimKernel, neg2_vol0, g_reg, has_dir, r.interface_fluid_indices, Int32(n_ifc),
                        sc_arg, Val(r.cl.partitioned), clip_val, Val(AccumDot),
                    )
                end
            end
        end
    else
        _dual_isph_exchange_scalar!(ranks, istates, get_x, transfer_mode, telemetry; wait_on_compute = true, record_telemetry)
        for r_idx in 1:2
            r = ranks[r_idx]
            is = istates[r_idx]
            nt = r.n_owned
            nt == 0 && continue
            sc_arg = use_pcg_scalars ? is.pcg_scalars : nothing
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    @cuda always_inline=always_inline fastmath=fm threads=threads blocks=cld(nt, threads) dual_isph_ppe_apply_subset_kernel!(
                        is.ppe.Ad, AccumDot ? is.red_dev : nothing, get_x(r, is), is.ppe.free_surface,
                        r.gpu.Position, r.gpu.Type, r.cl.CellStart, r.gpu.CellID, kernel_grid(r.cl),
                        SimKernel, neg2_vol0, g_reg, has_dir, r.owned_indices, Int32(nt),
                        sc_arg, Val(r.cl.partitioned), clip_val, Val(AccumDot),
                    )
                end
            end
        end
    end
    return nothing
end

function _dual_isph_enqueue_pcg_iter!(
    ranks::Tuple{DualRankState{D, T, TP}, DualRankState{D, T, TP}},
    istates::Tuple{DualISPHRankState{D, T}, DualISPHRankState{D, T}},
    SimKernel::SPHKernelInstance{<:Any, D, T},
    neg2_vol0::T,
    g_reg::T,
    has_dir::Bool,
    use_sph_clip::Bool,
    fastmath::Bool,
    always_inline::Bool,
    threads::Int,
    overlap::Bool,
    transfer_mode::Symbol,
    telemetry::DualSimTelemetry,
    write_check_rank1::Bool,
    update_d::Bool;
    record_telemetry::Bool = true,
    mg_cfg = nothing,
) where {D, T, TP}
    single_stream = (ranks[1].compute_stream === ranks[2].compute_stream)
    _dual_isph_apply_operator!(
        ranks, istates, (r, is) -> is.ppe.d, SimKernel, neg2_vol0, g_reg, has_dir,
        use_sph_clip, fastmath, always_inline, threads, single_stream ? false : overlap,
        transfer_mode, telemetry, Val(true);
        zero_red = false, use_pcg_scalars = true, record_telemetry,
    )
    # Bank 0: publish local dAd to portable mapped host memory & zero red_dev[1:2] for next reduction
    for r_idx in 1:2
        r = ranks[r_idx]
        is = istates[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                @cuda threads=1 blocks=1 dual_isph_copy_red_and_zero_kernel!(
                    is.red_mapped_dev::CuVector{T}, Int32(0), is.red_dev, Int32(1), Int32(2),
                )
                single_stream || CUDA.record(is.dot_ready_ev, r.compute_stream)
            end
        end
    end
    # Wait on peer's Bank 0 event, compute alpha + update (p, r, z) + local (rr, rz), then publish Bank 1
    for r_idx in 1:2
        r = ranks[r_idx]
        is = istates[r_idx]
        peer_is = istates[3 - r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                single_stream || CUDA.wait(peer_is.dot_ready_ev, r.compute_stream)
                if mg_cfg !== nothing
                    mc = mg_cfg[r_idx]
                    mg = mc.mg
                    if !mc.single_block
                        @cuda threads=128 blocks=mc.mg_blocks GPUPPE.mg_zero_rc_kernel!(mg.r_c, mg.meta_dev, is.ppe.pcg_flags, nothing)
                    end
                    if r.n_owned > 0
                        @cuda threads=threads blocks=cld(r.n_owned, threads) dual_isph_pcg_update_pr_mg_restrict_dev_kernel!(
                            is.red_dev, r.sup.dρdtI, is.ppe.r, is.ppe.d, is.ppe.Ad,
                            is.ppe.inv_diag, mg.coarse_id, mg.r_c, r.owned_indices, is.pcg_scalars,
                            is.red_mapped_dev::CuVector{T}, is.red_mapped_peer_dev::CuVector{T},
                            is.ppe.pcg_flags, Int32(r.n_owned),
                        )
                    else
                        @cuda threads=1 blocks=1 dual_isph_pcg_alpha_kernel!(
                            is.pcg_scalars, is.red_mapped_dev::CuVector{T}, is.red_mapped_peer_dev::CuVector{T},
                        )
                    end
                    GPUPPE._enqueue_mg_coarse_solve!(
                        mg, is.ppe.pcg_flags, mc.single_block, mc.mg_blocks,
                        mc.eff_mg_iters, mc.mg_alpha, mc.mg_beta, fastmath,
                    )
                    if r.n_owned > 0
                        @cuda threads=threads blocks=cld(r.n_owned, threads) dual_isph_pcg_mg_prolong_dot_dev_kernel!(
                            is.red_dev, is.ppe.z, is.ppe.r, is.ppe.inv_diag,
                            mg.coarse_id, mg.u_c, r.owned_indices, is.pcg_scalars, Int32(r.n_owned),
                        )
                    end
                elseif r.n_owned > 0
                    @cuda threads=threads blocks=cld(r.n_owned, threads) dual_isph_pcg_update_pr_z_dev_kernel!(
                        is.red_dev, r.sup.dρdtI, is.ppe.r, is.ppe.z, is.ppe.d, is.ppe.Ad,
                        is.ppe.inv_diag, r.owned_indices, is.pcg_scalars,
                        is.red_mapped_dev::CuVector{T}, is.red_mapped_peer_dev::CuVector{T}, Int32(r.n_owned),
                    )
                else
                    @cuda threads=1 blocks=1 dual_isph_pcg_alpha_kernel!(
                        is.pcg_scalars, is.red_mapped_dev::CuVector{T}, is.red_mapped_peer_dev::CuVector{T},
                    )
                end
                @cuda threads=1 blocks=1 dual_isph_copy_red_and_zero_kernel!(
                    is.red_mapped_dev::CuVector{T}, Int32(3), is.red_dev, Int32(2), Int32(1),
                )
                single_stream || CUDA.record(is.dot_ready_ev, r.compute_stream)
            end
        end
    end
    # Wait on peer's Bank 1 event, compute beta/convergence on-device, and update d
    for r_idx in 1:2
        r = ranks[r_idx]
        is = istates[r_idx]
        peer_is = istates[3 - r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                single_stream || CUDA.wait(peer_is.dot_ready_ev, r.compute_stream)
                @cuda threads=1 blocks=1 dual_isph_pcg_beta_kernel!(
                    is.pcg_scalars, is.red_mapped_dev::CuVector{T}, is.red_mapped_peer_dev::CuVector{T},
                    write_check_rank1 && r_idx == 1, mg_cfg !== nothing ? is.ppe.pcg_flags : nothing,
                )
                if update_d && r.n_owned > 0
                    @cuda threads=threads blocks=cld(r.n_owned, threads) dual_isph_pcg_update_d_dev_kernel!(
                        is.ppe.d, is.ppe.z, is.ppe.inv_diag, r.owned_indices, is.pcg_scalars, Int32(r.n_owned),
                    )
                end
            end
        end
    end
    return nothing
end

@inline function _dual_isph_pcg_rank_sig(r::DualRankState, is::DualISPHRankState, transfer_mode::Symbol)
    kg = kernel_grid(r.cl)
    kg_key = kg isa CuArray ? UInt(pointer(kg)) : kg
    return (
        UInt(pointer(is.ppe.d)), UInt(pointer(is.ppe.Ad)), UInt(pointer(is.ppe.r)),
        UInt(pointer(is.ppe.z)), UInt(pointer(is.ppe.inv_diag)), UInt(pointer(is.ppe.free_surface)),
        UInt(pointer(r.sup.dρdtI)), UInt(pointer(r.gpu.Position)), UInt(pointer(r.gpu.Type)),
        UInt(pointer(r.gpu.CellID)), UInt(pointer(r.cl.CellStart)), kg_key,
        UInt(pointer(r.owned_indices)), r.n_owned,
        UInt(pointer(r.send_indices)), r.n_send, UInt(pointer(r.recv_indices)), r.n_recv,
        UInt(pointer(is.send_scalar)), UInt(pointer(is.recv_scalar)),
        transfer_mode === :host_staged ? UInt(pointer(is.host_scalar.arr)) : UInt(0),
        r.n_box_imgs,
        r.n_box_imgs > 0 ? UInt(pointer(r.box_img_src)) : UInt(0),
        r.n_box_imgs > 0 ? UInt(pointer(r.box_img_dst)) : UInt(0),
        r.cl.partitioned, r.cl.n_fluid, r.n_total,
    )
end

@inline function _dual_isph_mg_rank_sig(mc)
    mc === nothing && return nothing
    mg = mc.mg
    return (
        mg.capacity, mc.single_block, mc.mg_blocks, mc.eff_mg_iters,
        UInt(pointer(mg.u_c)), UInt(pointer(mg.r_c)), UInt(pointer(mg.coarse_id)),
        UInt(pointer(mg.diag)), UInt(pointer(mg.off)), UInt(pointer(mg.meta_dev)),
    )
end

function _dual_isph_capture_pcg_chunk_graph!(
    ranks::Tuple{DualRankState{D, T, TP}, DualRankState{D, T, TP}},
    istates::Tuple{DualISPHRankState{D, T}, DualISPHRankState{D, T}},
    SimKernel::SPHKernelInstance{<:Any, D, T},
    neg2_vol0::T,
    g_reg::T,
    has_dir::Bool,
    use_sph_clip::Bool,
    fastmath::Bool,
    always_inline::Bool,
    threads::Int,
    transfer_mode::Symbol,
    telemetry::DualSimTelemetry,
    chunk_len::Int;
    mg_cfg = nothing,
) where {D, T, TP}
    r1, r2 = ranks[1], ranks[2]
    is1 = istates[1]
    if transfer_mode === :host_staged
        for r_idx in 1:2
            n_s = ranks[r_idx].n_send
            n_s > istates[r_idx].host_scalar.capacity && ensure_capacity!(istates[r_idx].host_scalar, n_s)
        end
    end
    sig = (
        chunk_len, has_dir, g_reg, neg2_vol0, use_sph_clip, fastmath, always_inline, threads, transfer_mode,
        _dual_isph_pcg_rank_sig(r1, istates[1], transfer_mode),
        _dual_isph_pcg_rank_sig(r2, istates[2], transfer_mode),
        mg_cfg === nothing ? nothing : (_dual_isph_mg_rank_sig(mg_cfg[1]), _dual_isph_mg_rank_sig(mg_cfg[2])),
    )
    cache = is1.pcg_chunk_cache
    for entry in cache
        entry.first == sig && return entry.second
    end
    s1 = r1.compute_stream
    old_s2 = r2.compute_stream
    old_c1 = r1.copy_stream
    old_c2 = r2.copy_stream
    try
        CUDA.device!(r1.dev) do
            CUDA.synchronize(s1)
            CUDA.synchronize(old_s2)
            CUDA.synchronize(old_c1)
            CUDA.synchronize(old_c2)
            r2.compute_stream = s1
            r1.copy_stream = s1
            r2.copy_stream = s1
            graph = try
                CUDA.stream!(s1) do
                    CUDA.capture(; flags = CUDA.STREAM_CAPTURE_MODE_RELAXED, throw_error = true) do
                        CUDA.record(r1.unpack_done_ev, s1)
                        CUDA.record(r2.unpack_done_ev, s1)
                        CUDA.record(r1.host_buf_free_ev, s1)
                        CUDA.record(r2.host_buf_free_ev, s1)
                        for k in 1:chunk_len
                            _dual_isph_enqueue_pcg_iter!(
                                ranks, istates, SimKernel, neg2_vol0, g_reg, has_dir,
                                use_sph_clip, fastmath, always_inline, threads, false,
                                transfer_mode, telemetry, k == chunk_len, true;
                                record_telemetry = false, mg_cfg,
                            )
                        end
                    end
                end
            finally
                r2.compute_stream = old_s2
                r1.copy_stream = old_c1
                r2.copy_stream = old_c2
                CUDA.record(r1.unpack_done_ev, s1)
                CUDA.record(r2.unpack_done_ev, old_s2)
                CUDA.record(r1.host_buf_free_ev, s1)
                CUDA.record(r2.host_buf_free_ev, old_s2)
            end
            if length(cache) >= 8
                # Reuse the oldest slot in-place via CUDA.update when the cache is full.
                old_exec = cache[1].second
                if CUDA.update(old_exec, graph; throw_error = false)
                    popfirst!(cache)
                    push!(cache, sig => old_exec)
                    telemetry.graph_updates += 1
                    return old_exec
                end
                popfirst!(cache)
            end
            exec = CUDA.instantiate(graph)
            push!(cache, sig => exec)
            telemetry.graph_instantiations += 1
            telemetry.total_captured_graphs = max(telemetry.total_captured_graphs, length(cache))
            return exec
        end
    catch err
        r2.compute_stream = old_s2
        r1.copy_stream = old_c1
        r2.copy_stream = old_c2
        telemetry.graph_capture_failures += 1
        if telemetry.graph_capture_error === nothing
            telemetry.graph_capture_error = sprint(showerror, err)
        end
        return nothing
    end
end

function _dual_isph_capture_rank_graph(dev::CuDevice, stream::CuStream, fn)
    return CUDA.device!(dev) do
        CUDA.stream!(stream) do
            g = CUDA.capture(; flags = CUDA.STREAM_CAPTURE_MODE_RELAXED, throw_error = true) do
                fn()
            end
            CUDA.instantiate(g)
        end
    end
end

function _dual_isph_capture_pcg_seg_graph!(
    ranks::Tuple{DualRankState{D, T, TP}, DualRankState{D, T, TP}},
    istates::Tuple{DualISPHRankState{D, T}, DualISPHRankState{D, T}},
    SimKernel::SPHKernelInstance{<:Any, D, T},
    neg2_vol0::T,
    g_reg::T,
    has_dir::Bool,
    use_sph_clip::Bool,
    fastmath::Bool,
    always_inline::Bool,
    threads::Int,
    transfer_mode::Symbol,
    telemetry::DualSimTelemetry,
    chunk_len::Int;
    mg_cfg = nothing,
) where {D, T, TP}
    r1, r2 = ranks[1], ranks[2]
    is1 = istates[1]
    if transfer_mode === :host_staged
        for r_idx in 1:2
            n_s = ranks[r_idx].n_send
            n_s > istates[r_idx].host_scalar.capacity && ensure_capacity!(istates[r_idx].host_scalar, n_s)
        end
    end
    sig = (
        :seg, chunk_len, has_dir, g_reg, neg2_vol0, use_sph_clip, fastmath, always_inline, threads, transfer_mode,
        _dual_isph_pcg_rank_sig(r1, istates[1], transfer_mode),
        _dual_isph_pcg_rank_sig(r2, istates[2], transfer_mode),
        mg_cfg === nothing ? nothing : (_dual_isph_mg_rank_sig(mg_cfg[1]), _dual_isph_mg_rank_sig(mg_cfg[2])),
    )
    cache = is1.pcg_seg_cache
    for entry in cache
        entry.first == sig && return entry.second
    end
    fm = GPUPPE._use_fastmath(fastmath, T)
    has_local_per = r1.local_periodicity !== nothing
    clip_val = Val(use_sph_clip && D == 3 && !has_local_per)
    m0_fake = -neg2_vol0 / T(2)
    try
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.synchronize(r.compute_stream)
                CUDA.synchronize(r.copy_stream)
            end
        end
        pack_t = ntuple(2) do r_idx
            r = ranks[r_idx]; is = istates[r_idx]
            r.n_send == 0 && return nothing
            _dual_isph_capture_rank_graph(r.dev, r.compute_stream, () -> begin
                @cuda threads=256 blocks=cld(r.n_send, 256) dual_pack_vec_kernel!(
                    is.send_scalar, is.ppe.d, r.send_indices, Int32(r.n_send), nothing)
            end)
        end
        spmv_t = ntuple(2) do r_idx
            r = ranks[r_idx]; is = istates[r_idx]
            per_tp = r.local_periodicity === nothing ? nothing : convert(AbstractPeriodicBoundary{D, TP}, r.local_periodicity)
            _dual_isph_capture_rank_graph(r.dev, r.compute_stream, () -> begin
                if r.n_recv > 0
                    @cuda threads=256 blocks=cld(r.n_recv, 256) dual_unpack_vec_kernel!(
                        is.ppe.d, is.recv_scalar, r.recv_indices, Int32(r.n_recv), nothing)
                end
                if r.n_box_imgs > 0
                    @cuda threads=256 blocks=cld(r.n_box_imgs, 256) _dual_refresh_box_field_kernel!(
                        is.ppe.d, r.box_img_src, r.box_img_dst, Int32(r.n_box_imgs), nothing)
                end
                if has_local_per || r.open_boundary !== nothing
                    if r.n_total > 0
                        nf_dev = r.cl.partitioned ? r.cl.n_fluid_dev : nothing
                        nf_host = (r.cl.partitioned && r.open_boundary === nothing && 0 <= r.cl.n_fluid <= r.n_total) ? r.cl.n_fluid : -1
                        GPUPPE.launch_ppe_apply!(
                            is.ppe.Ad, is.ppe.d, is.ppe,
                            r.gpu.Position, r.gpu.Type, r.cl.CellStart, kernel_grid(r.cl),
                            SimKernel, m0_fake, one(T);
                            gauge = g_reg, free_surface = has_dir,
                            GroupMarker = r.gpu.GroupMarker, open_boundary = r.open_boundary,
                            periodicity = per_tp,
                            CellID = r.gpu.CellID, n_fluid_dev = nf_dev, n_fluid = nf_host,
                            partitioned = r.cl.partitioned, sph_clip = false,
                            fastmath, always_inline, threads,
                        )
                        if r.n_owned > 0
                            @cuda threads=256 blocks=min(256, cld(r.n_owned, 256)) dual_isph_dot_owned_kernel!(
                                is.red_dev, is.ppe.d, is.ppe.Ad, r.owned_indices, Int32(r.n_owned))
                        end
                    end
                elseif r.n_owned > 0
                    @cuda always_inline=always_inline fastmath=fm threads=threads blocks=cld(r.n_owned, threads) dual_isph_ppe_apply_subset_kernel!(
                        is.ppe.Ad, is.red_dev, is.ppe.d, is.ppe.free_surface,
                        r.gpu.Position, r.gpu.Type, r.cl.CellStart, r.gpu.CellID, kernel_grid(r.cl),
                        SimKernel, neg2_vol0, g_reg, has_dir, r.owned_indices, Int32(r.n_owned),
                        is.pcg_scalars, Val(r.cl.partitioned), clip_val, Val(true),
                    )
                end
                @cuda threads=1 blocks=1 dual_isph_copy_red_and_zero_kernel!(
                    is.red_mapped_dev::CuVector{T}, Int32(0), is.red_dev, Int32(1), Int32(2),
                )
            end)
        end
        prz_t = ntuple(2) do r_idx
            r = ranks[r_idx]; is = istates[r_idx]
            _dual_isph_capture_rank_graph(r.dev, r.compute_stream, () -> begin
                if mg_cfg !== nothing
                    mc = mg_cfg[r_idx]
                    mg = mc.mg
                    if !mc.single_block
                        @cuda threads=128 blocks=mc.mg_blocks GPUPPE.mg_zero_rc_kernel!(mg.r_c, mg.meta_dev, is.ppe.pcg_flags, nothing)
                    end
                    if r.n_owned > 0
                        @cuda threads=threads blocks=cld(r.n_owned, threads) dual_isph_pcg_update_pr_mg_restrict_dev_kernel!(
                            is.red_dev, r.sup.dρdtI, is.ppe.r, is.ppe.d, is.ppe.Ad,
                            is.ppe.inv_diag, mg.coarse_id, mg.r_c, r.owned_indices, is.pcg_scalars,
                            is.red_mapped_dev::CuVector{T}, is.red_mapped_peer_dev::CuVector{T},
                            is.ppe.pcg_flags, Int32(r.n_owned),
                        )
                    else
                        @cuda threads=1 blocks=1 dual_isph_pcg_alpha_kernel!(
                            is.pcg_scalars, is.red_mapped_dev::CuVector{T}, is.red_mapped_peer_dev::CuVector{T},
                        )
                    end
                    GPUPPE._enqueue_mg_coarse_solve!(
                        mg, is.ppe.pcg_flags, mc.single_block, mc.mg_blocks,
                        mc.eff_mg_iters, mc.mg_alpha, mc.mg_beta, fastmath,
                    )
                    if r.n_owned > 0
                        @cuda threads=threads blocks=cld(r.n_owned, threads) dual_isph_pcg_mg_prolong_dot_dev_kernel!(
                            is.red_dev, is.ppe.z, is.ppe.r, is.ppe.inv_diag,
                            mg.coarse_id, mg.u_c, r.owned_indices, is.pcg_scalars, Int32(r.n_owned),
                        )
                    end
                elseif r.n_owned > 0
                    @cuda threads=threads blocks=cld(r.n_owned, threads) dual_isph_pcg_update_pr_z_dev_kernel!(
                        is.red_dev, r.sup.dρdtI, is.ppe.r, is.ppe.z, is.ppe.d, is.ppe.Ad,
                        is.ppe.inv_diag, r.owned_indices, is.pcg_scalars,
                        is.red_mapped_dev::CuVector{T}, is.red_mapped_peer_dev::CuVector{T}, Int32(r.n_owned),
                    )
                else
                    @cuda threads=1 blocks=1 dual_isph_pcg_alpha_kernel!(
                        is.pcg_scalars, is.red_mapped_dev::CuVector{T}, is.red_mapped_peer_dev::CuVector{T},
                    )
                end
                @cuda threads=1 blocks=1 dual_isph_copy_red_and_zero_kernel!(
                    is.red_mapped_dev::CuVector{T}, Int32(3), is.red_dev, Int32(2), Int32(1),
                )
            end)
        end
        beta_pack_t = ntuple(2) do r_idx
            r = ranks[r_idx]; is = istates[r_idx]
            _dual_isph_capture_rank_graph(r.dev, r.compute_stream, () -> begin
                @cuda threads=1 blocks=1 dual_isph_pcg_beta_kernel!(
                    is.pcg_scalars, is.red_mapped_dev::CuVector{T}, is.red_mapped_peer_dev::CuVector{T}, false,
                    mg_cfg !== nothing ? is.ppe.pcg_flags : nothing,
                )
                if r.n_owned > 0
                    @cuda threads=threads blocks=cld(r.n_owned, threads) dual_isph_pcg_update_d_dev_kernel!(
                        is.ppe.d, is.ppe.z, is.ppe.inv_diag, r.owned_indices, is.pcg_scalars, Int32(r.n_owned),
                    )
                end
                if r.n_send > 0
                    @cuda threads=256 blocks=cld(r.n_send, 256) dual_pack_vec_kernel!(
                        is.send_scalar, is.ppe.d, r.send_indices, Int32(r.n_send), nothing)
                end
            end)
        end
        beta_last_t = ntuple(2) do r_idx
            r = ranks[r_idx]; is = istates[r_idx]
            _dual_isph_capture_rank_graph(r.dev, r.compute_stream, () -> begin
                @cuda threads=1 blocks=1 dual_isph_pcg_beta_kernel!(
                    is.pcg_scalars, is.red_mapped_dev::CuVector{T}, is.red_mapped_peer_dev::CuVector{T}, r_idx == 1,
                    mg_cfg !== nothing ? is.ppe.pcg_flags : nothing,
                )
                if r.n_owned > 0
                    @cuda threads=threads blocks=cld(r.n_owned, threads) dual_isph_pcg_update_d_dev_kernel!(
                        is.ppe.d, is.ppe.z, is.ppe.inv_diag, r.owned_indices, is.pcg_scalars, Int32(r.n_owned),
                    )
                end
            end)
        end
        seg = DualISPHSegmentedPCG(pack_t, spmv_t, prz_t, beta_pack_t, beta_last_t)
        length(cache) >= 8 && popfirst!(cache)
        push!(cache, sig => seg)
        telemetry.graph_instantiations += 1
        telemetry.total_captured_graphs = max(telemetry.total_captured_graphs, length(cache))
        return seg
    catch err
        telemetry.graph_capture_failures += 1
        if telemetry.graph_capture_error === nothing
            telemetry.graph_capture_error = sprint(showerror, err)
        end
        return nothing
    end
end

function _dual_isph_launch_pcg_seg_chunk!(
    ranks::Tuple{DualRankState, DualRankState},
    istates::Tuple{DualISPHRankState, DualISPHRankState},
    seg::DualISPHSegmentedPCG,
    transfer_mode::Symbol,
    telemetry::DualSimTelemetry,
    chunk_len::Int,
)
    r1, r2 = ranks[1], ranks[2]
    is1, is2 = istates[1], istates[2]
    counts = (r1.n_send, r2.n_send)
    has_halo = (counts[1] > 0 || counts[2] > 0)
    # Initial pack of d before iteration 1 of the chunk
    if has_halo
        for r_idx in 1:2
            g = seg.pack[r_idx]
            g === nothing && continue
            r = ranks[r_idx]
            CUDA.device!(r.dev) do; CUDA.launch(g, r.compute_stream); end
        end
    end
    for k in 1:chunk_len
        if has_halo
            bytes = _bidirectional_transfer!(
                ranks,
                (is1.send_scalar, is2.send_scalar),
                (is1.recv_scalar, is2.recv_scalar),
                (is1.host_scalar, is2.host_scalar),
                counts, transfer_mode; wait_pack_ready = false, use_compute_stream = true,
            )
            telemetry.halo_exchanges += 1
            telemetry.total_halo_bytes += bytes
        end
        # Segment B: unpack + SpMV + Bank 0 copy/zero + dot_ready_ev
        for r_idx in 1:2
            r = ranks[r_idx]; is = istates[r_idx]
            CUDA.device!(r.dev) do
                CUDA.launch(seg.spmv[r_idx], r.compute_stream)
                has_halo && CUDA.record(r.unpack_done_ev, r.compute_stream)
                CUDA.record(is.dot_ready_ev, r.compute_stream)
            end
        end
        # Barrier 2 + Segment C: wait peer Bank 0 + update (p, r, z) + Bank 1 copy/zero + dot_ready_ev
        for r_idx in 1:2
            r = ranks[r_idx]; is = istates[r_idx]; peer_is = istates[3 - r_idx]
            CUDA.device!(r.dev) do
                CUDA.wait(peer_is.dot_ready_ev, r.compute_stream)
                CUDA.launch(seg.prz[r_idx], r.compute_stream)
                CUDA.record(is.dot_ready_ev, r.compute_stream)
            end
        end
        # Barrier 3 + Segment D: wait peer Bank 1 + beta + update d (+ fused pack for k < chunk_len)
        g_beta = (k < chunk_len) ? seg.beta_pack : seg.beta_last
        for r_idx in 1:2
            r = ranks[r_idx]; peer_is = istates[3 - r_idx]
            CUDA.device!(r.dev) do
                CUDA.wait(peer_is.dot_ready_ev, r.compute_stream)
                CUDA.launch(g_beta[r_idx], r.compute_stream)
            end
        end
    end
    return nothing
end

function _dual_isph_solve_ppe!(
    ranks::Tuple{DualRankState{D, T, TP}, DualRankState{D, T, TP}},
    istates::Tuple{DualISPHRankState{D, T}, DualISPHRankState{D, T}},
    SimKernel::SPHKernelInstance{<:Any, D, T},
    SimConstants,
    dt_T::T,
    scheme::ISPHTimeStepping,
    inter_opts::NamedTuple,
    transfer_mode::Symbol,
    telemetry::DualSimTelemetry;
    open_cfg = nothing,
    zero_initial_guess::Bool = false,
) where {D, T, TP}
    if scheme.mixed_precision && T === Float64
        throw(ArgumentError("ISPH mixed_precision is not supported by the DualGPU PPE solver"))
    end
    scheme.preconditioner in (:multigrid_threelevel, :multigrid_complement, :multigrid_folded) &&
        throw(ArgumentError("ISPH :$(scheme.preconditioner) requires a single uniform GPU"))
    scheme.predictor_ab2 && throw(ArgumentError("ISPH predictor_ab2 requires a single uniform GPU"))
    if scheme.batch_steps
        throw(ArgumentError("ISPH batch_steps requires a single uniform GPU"))
    end
    if scheme.incremental_pressure_weight != 1.0 || scheme.trapezoidal_predictor
        throw(ArgumentError("ISPH incremental_pressure_weight and trapezoidal_predictor are not supported by the DualGPU solver"))
    end
    m0 = T(SimConstants.m₀)
    rho0 = T(SimConstants.ρ₀)
    g_T = T(SimConstants.g)
    neg2_vol0 = -T(2) * (m0 / rho0)
    threads = GPUPPE._warp_threads(inter_opts.threads)
    fastmath = inter_opts.fastmath
    always_inline = inter_opts.always_inline
    has_local_per = ranks[1].local_periodicity !== nothing
    use_sph_clip = (inter_opts.sph_clip === Val(true)) && D == 3 && !has_local_per
    overlap = inter_opts.overlap_communication && !has_local_per && ranks[1].backing.slot_tag2 === nothing && ranks[1].n_box_imgs == 0
    use_geo_fs = scheme.free_surface && (scheme.free_surface_detection === :geometric)

    # 3a. Optional two-step geometric free-surface detection with inter-GPU normal & flag halo exchange
    if use_geo_fs
        fm = GPUPPE._use_fastmath(fastmath, T)
        clip_val = Val(use_sph_clip)
        vol0 = m0 / rho0
        for r_idx in 1:2
            r = ranks[r_idx]
            is = istates[r_idx]
            r.n_total == 0 && continue
            per_tp = r.local_periodicity === nothing ? nothing : convert(AbstractPeriodicBoundary{D, TP}, r.local_periodicity)
            CUDA.device!(r.dev) do
                if length(is.ppe.lambda_min) < r.n_total
                    is.ppe.lambda_min = CUDA.ones(T, r.n_total)
                end
                if length(is.ppe.fs_normal) < D * r.n_total
                    is.ppe.fs_normal = CUDA.zeros(T, D * r.n_total)
                end
                CUDA.stream!(r.compute_stream) do
                    wcs = r.cl.partitioned ? r.cl.WallCellStart : nothing
                    wrm = (r.cl.partitioned && !isempty(r.cl.WallRowMask)) ? r.cl.WallRowMask : nothing
                    nf_dev = r.cl.partitioned ? r.cl.n_fluid_dev : nothing
                    launch_n = (r.cl.partitioned && 0 <= r.cl.n_fluid <= r.n_total) ? r.cl.n_fluid : r.n_total
                    blocks = max(1, cld(launch_n, threads))
                    @cuda always_inline=always_inline fastmath=fm threads=threads blocks=blocks GPUPPE.ppe_geometric_fs_step1_kernel!(
                        is.ppe.free_surface, is.ppe.lambda_min, is.ppe.fs_normal,
                        r.gpu.Position, r.gpu.Type, r.gpu.GroupMarker, r.cl.CellStart, wcs, wrm, r.gpu.CellID,
                        nf_dev, kernel_grid(r.cl), SimKernel, vol0,
                        T(scheme.free_surface_lambda_low), T(scheme.free_surface_lambda_high),
                        per_tp, open_cfg, clip_val,
                    )
                end
            end
        end
        _dual_isph_exchange_u8!(ranks, istates, (r, is) -> is.ppe.free_surface, transfer_mode, telemetry)
        _dual_isph_exchange_vec!(ranks, istates, (r, is) -> reinterpret(SVector{D, T}, view(is.ppe.fs_normal, 1:(D * r.n_total))), transfer_mode, telemetry)
        for r_idx in 1:2
            r = ranks[r_idx]
            is = istates[r_idx]
            r.n_total == 0 && continue
            per_tp = r.local_periodicity === nothing ? nothing : convert(AbstractPeriodicBoundary{D, TP}, r.local_periodicity)
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    wcs = r.cl.partitioned ? r.cl.WallCellStart : nothing
                    wrm = (r.cl.partitioned && !isempty(r.cl.WallRowMask)) ? r.cl.WallRowMask : nothing
                    nf_dev = r.cl.partitioned ? r.cl.n_fluid_dev : nothing
                    launch_n = (r.cl.partitioned && 0 <= r.cl.n_fluid <= r.n_total) ? r.cl.n_fluid : r.n_total
                    blocks = max(1, cld(launch_n, threads))
                    @cuda always_inline=always_inline fastmath=fm threads=threads blocks=blocks GPUPPE.ppe_geometric_fs_step2_kernel!(
                        is.ppe.free_surface, is.ppe.fs_normal,
                        r.gpu.Position, r.gpu.Type, r.cl.CellStart, wcs, wrm, r.gpu.CellID,
                        nf_dev, kernel_grid(r.cl), SimKernel, per_tp, clip_val,
                    )
                end
            end
        end
        _dual_isph_exchange_u8!(ranks, istates, (r, is) -> is.ppe.free_surface, transfer_mode, telemetry)
    end

    # 3b. Assemble PPE RHS & Jacobi diagonal on both ranks
    for r_idx in 1:2
        r = ranks[r_idx]
        is = istates[r_idx]
        r.n_total == 0 && continue
        per_tp = r.local_periodicity === nothing ? nothing : convert(AbstractPeriodicBoundary{D, TP}, r.local_periodicity)
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                wcs = r.cl.partitioned ? r.cl.WallCellStart : nothing
                wrm = (r.cl.partitioned && !isempty(r.cl.WallRowMask)) ? r.cl.WallRowMask : nothing
                nf_dev = r.cl.partitioned ? r.cl.n_fluid_dev : nothing
                nf_host = (r.cl.partitioned && 0 <= r.cl.n_fluid <= r.n_total) ? r.cl.n_fluid : -1
                GPUPPE.launch_ppe_rhs!(
                    is.ppe, r.gpu.Position, r.gpu.Velocity, r.gpu.Type, r.cl.CellStart, kernel_grid(r.cl),
                    SimKernel, m0, rho0, dt_T;
                    Density = r.gpu.Density,
                    GroupMarker = r.gpu.GroupMarker,
                    open_boundary = open_cfg,
                    periodicity = per_tp,
                    free_surface = scheme.free_surface,
                    precomputed_fs = use_geo_fs,
                    free_surface_threshold = scheme.free_surface_threshold,
                    density_invariant = scheme.density_invariant,
                    density_relaxation = scheme.density_relaxation,
                    update_density = scheme.density_invariant || scheme.free_surface,
                    g = g_T,
                    kernel_gradient_renormalization = scheme.kernel_gradient_renormalization,
                    renormalization_min_eigenvalue = scheme.renormalization_min_eigenvalue,
                    WallCellStart = wcs, WallRowMask = wrm, CellID = r.gpu.CellID,
                    n_fluid_dev = nf_dev, n_fluid = nf_host,
                    sph_clip = use_sph_clip, fastmath, always_inline,
                    accumulate_stats = false, incremental = zero_initial_guess,
                    mirror_wall_velocity = true, threads,
                )
            end
        end
    end
    if scheme.free_surface || open_cfg !== nothing
        _dual_isph_exchange_u8!(ranks, istates, (r, is) -> is.ppe.free_surface, transfer_mode, telemetry)
    end

    # Global owned RHS stats: (sum_b, n_active, n_fs)
    for r_idx in 1:2
        r = ranks[r_idx]
        is = istates[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                fill!(view(is.red_dev, 1:3), 0.0)
                if r.n_owned > 0
                    @cuda threads=threads blocks=cld(r.n_owned, threads) dual_isph_rhs_stats_kernel!(
                        is.red_dev, is.ppe.b, is.ppe.free_surface, r.gpu.Type, r.gpu.GroupMarker,
                        r.owned_indices, Int32(r.n_owned), open_cfg,
                    )
                end
            end
        end
    end
    global_sum_b, global_n_act_f, global_n_fs_f = _dual_isph_read_red!(ranks, istates, 3)
    has_dir = global_n_fs_f > 0.5
    b_mean = (!has_dir && global_n_act_f > 0.5) ? T(global_sum_b / global_n_act_f) : zero(T)
    g_reg = has_dir ? zero(T) : T(scheme.gauge)

    # Prepare owned active RHS (mean-shift if closed Neumann), mask Pressure, compute inv_diag & PCG init
    if zero_initial_guess
        for r_idx in 1:2
            r = ranks[r_idx]
            is = istates[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    fill!(view(is.red_dev, 1:2), 0.0)
                    if r.n_total > 0
                        is_own = _subcu(r.backing.is_owned_sorted, r.n_total)
                        @cuda threads=threads blocks=cld(r.n_total, threads) dual_isph_prepare_zero_init_kernel!(
                            is.red_dev, r.sup.dρdtI, is.ppe.b, is.ppe.r, is.ppe.z, is.ppe.d,
                            is.ppe.diag, is.ppe.inv_diag, is.ppe.free_surface, r.gpu.Type, r.gpu.GroupMarker,
                            is_own, has_dir, b_mean, g_reg, Int32(r.n_total), open_cfg,
                        )
                    end
                end
            end
        end
        global_b2, global_rz = _dual_isph_read_red!(ranks, istates, 2)
        if !(global_b2 > 0.0 && isfinite(global_b2))
            for r_idx in 1:2
                istates[r_idx].total_ppe_solves += 1
            end
            return (0, 0.0)
        end
        global_rr = global_b2
    else
        for r_idx in 1:2
            r = ranks[r_idx]
            is = istates[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    fill!(view(is.red_dev, 1:1), 0.0)
                    if r.n_total > 0
                        is_own = _subcu(r.backing.is_owned_sorted, r.n_total)
                        @cuda threads=threads blocks=cld(r.n_total, threads) dual_isph_prepare_kernel!(
                            is.red_dev, r.sup.dρdtI, is.ppe.b, is.ppe.diag, is.ppe.inv_diag,
                            is.ppe.free_surface, r.gpu.Type, r.gpu.GroupMarker, is_own, has_dir, b_mean, g_reg,
                            Int32(r.n_total), open_cfg,
                        )
                    end
                end
            end
        end
        (global_b2,) = _dual_isph_read_red!(ranks, istates, 1)
        if !(global_b2 > 0.0 && isfinite(global_b2))
            for r_idx in 1:2
                r = ranks[r_idx]
                CUDA.device!(r.dev) do
                    CUDA.stream!(r.compute_stream) do
                        fill!(r.sup.dρdtI, zero(T))
                    end
                end
                istates[r_idx].total_ppe_solves += 1
            end
            return (0, 0.0)
        end

        # 3c. Distributed PCG init: Ad = A * p₀, r = b - Ad, z = M⁻¹ r, d = z, global (‖r‖², ⟨r, z⟩)
        _dual_isph_apply_operator!(
            ranks, istates, (r, is) -> r.sup.dρdtI, SimKernel, neg2_vol0, g_reg, has_dir,
            use_sph_clip, fastmath, always_inline, threads, overlap, transfer_mode, telemetry, Val(false),
        )
        for r_idx in 1:2
            r = ranks[r_idx]
            is = istates[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    fill!(view(is.red_dev, 1:2), 0.0)
                    if r.n_total > 0
                        is_own = _subcu(r.backing.is_owned_sorted, r.n_total)
                        @cuda threads=threads blocks=cld(r.n_total, threads) dual_isph_pcg_init_kernel!(
                            is.red_dev, is.ppe.b, is.ppe.Ad, is.ppe.r, is.ppe.z, is.ppe.d,
                            is.ppe.inv_diag, is_own, Int32(r.n_total),
                        )
                    end
                end
            end
        end
        global_rr, global_rz = _dual_isph_read_red!(ranks, istates, 2)
    end
    tol2 = Float64(scheme.rtol)^2 * global_b2
    iters_done = 0

    # 3d. Distributed PCG loop with scalar halo exchange of `d` + distributed 2-scalar dot products
    use_dev_pcg = istates[1].red_mapped_dev !== nothing && istates[1].red_mapped_peer_dev !== nothing &&
                  istates[2].red_mapped_dev !== nothing && istates[2].red_mapped_peer_dev !== nothing
    use_mg = use_dev_pcg &&
             (scheme.preconditioner in (:auto, :multigrid, :multigrid_additive)) &&
             open_cfg === nothing && !has_local_per &&
             ranks[1].n_total > 0 && ranks[2].n_total > 0 &&
             ranks[1].n_box_imgs == 0 && ranks[2].n_box_imgs == 0
    mg_cfg = nothing
    if use_mg && global_rr > tol2 && global_rz > 0.0 && isfinite(global_rz)
        fm = GPUPPE._use_fastmath(fastmath, T)
        clip_val = Val(use_sph_clip && D == 3)
        eff_mg_iters = D == 2 ? 16 : 10
        mg_alpha = D == 2 ? T(0.02) : T(0.04)
        mg_beta = T(2.0)
        mg_cfg = ntuple(2) do r_idx
            r = ranks[r_idx]
            is = istates[r_idx]
            CUDA.device!(r.dev) do
                cmeta = GPUPPE._compute_coarse_meta(r.cl.grid, T, 2, nothing, SimKernel.H)
                ncoarse = Int(cmeta.ncoarse)
                mg = GPUPPE._ensure_mg_workspace!(is.ppe, Val(D), r.n_total, ncoarse)
                need_meta = !mg.meta_loaded || mg.meta != cmeta
                if need_meta
                    mg.meta = cmeta
                end
                akey = (cmeta, mg.generation, has_dir, g_reg, neg2_vol0)
                need_assemble = need_meta || is.mg_assemble_key != akey ||
                                is.mg_assemble_step < 0 || (is.total_ppe_solves - is.mg_assemble_step) >= 4
                single_block = ncoarse <= 512
                mg_blocks = single_block ? 1 : cld(mg.capacity, 128)
                c_init_blocks = cld(mg.capacity, 128)
                nf_dev = r.cl.partitioned ? r.cl.n_fluid_dev : nothing
                launch_nf = (r.cl.partitioned && 0 <= r.cl.n_fluid <= r.n_total) ? r.cl.n_fluid : r.n_total
                fblocks = max(1, cld(launch_nf, threads))
                is_own = _subcu(r.backing.is_owned_sorted, r.n_total)
                CUDA.stream!(r.compute_stream) do
                    if need_meta
                        @cuda threads=1 blocks=1 GPUPPE._store_mg_meta_kernel!(mg.meta_dev, cmeta)
                        mg.meta_loaded = true
                    end
                    if need_assemble
                        @cuda threads=128 blocks=c_init_blocks GPUPPE.mg_zero_matrix_kernel!(
                            mg.diag, mg.off, mg.r_c, mg.meta_dev, Int32(mg.capacity), nothing, nothing,
                        )
                    else
                        @cuda threads=128 blocks=c_init_blocks GPUPPE.mg_zero_rc_kernel!(
                            mg.r_c, mg.meta_dev, is.ppe.pcg_flags, nothing,
                        )
                    end
                    @cuda threads=threads blocks=cld(r.n_total, threads) dual_isph_mg_assign_ids_kernel!(
                        mg.coarse_id, is.ppe.inv_diag, is_own, r.gpu.CellID, kernel_grid(r.cl),
                        mg.meta_dev, is.ppe.pcg_scalars, is.ppe.pcg_flags, g_reg, has_dir, Int32(r.n_total),
                    )
                    if need_assemble
                        @cuda always_inline=always_inline fastmath=fm threads=threads blocks=fblocks GPUPPE.ppe_coarse_assemble_kernel!(
                            mg.coarse_id, mg.diag, mg.off, mg.meta_dev, Int32(mg.capacity),
                            is.ppe.free_surface, r.gpu.Position, r.gpu.Type, r.gpu.GroupMarker,
                            r.cl.CellStart, r.gpu.CellID, nf_dev, kernel_grid(r.cl), SimKernel, neg2_vol0,
                            nothing, nothing, is.ppe.pcg_scalars, is.ppe.pcg_flags, Val(r.cl.partitioned), clip_val,
                        )
                        @cuda threads=128 blocks=c_init_blocks GPUPPE.mg_coarse_finalize_kernel!(
                            mg.inv_diag, mg.r_c, mg.u_c, mg.diag, mg.meta_dev,
                        )
                        is.mg_assemble_step = is.total_ppe_solves
                        is.mg_assemble_key = akey
                    end
                    # Apply M⁻¹ = D⁻¹ + P A_c⁻¹ Pᵀ to initial residual r₀ -> z₀, d₀
                    if r.n_owned > 0
                        @cuda threads=threads blocks=cld(r.n_owned, threads) dual_isph_mg_restrict_init_kernel!(
                            mg.r_c, is.ppe.r, mg.coarse_id, r.owned_indices, Int32(r.n_owned),
                        )
                    end
                    GPUPPE._enqueue_mg_coarse_solve!(
                        mg, is.ppe.pcg_flags, single_block, mg_blocks, eff_mg_iters, mg_alpha, mg_beta, fastmath,
                    )
                    fill!(view(is.red_dev, 1:2), 0.0)
                    if r.n_owned > 0
                        @cuda threads=threads blocks=cld(r.n_owned, threads) dual_isph_mg_prolong_init_kernel!(
                            is.red_dev, is.ppe.z, is.ppe.d, is.ppe.r, is.ppe.inv_diag,
                            mg.coarse_id, mg.u_c, r.owned_indices, Int32(r.n_owned),
                        )
                    end
                    # Publish local rz (red_dev[2]) to Bank 0 slot 1 for device-side init without host sync
                    @cuda threads=1 blocks=1 dual_isph_copy_red_and_zero_kernel!(
                        is.red_mapped_dev::CuVector{T}, Int32(0), view(is.red_dev, 2:2), Int32(1), Int32(1),
                    )
                    CUDA.record(is.dot_ready_ev, r.compute_stream)
                end
                (; mg, single_block, mg_blocks, eff_mg_iters, mg_alpha, mg_beta)
            end
        end
    end
    if global_rr > tol2 && global_rz > 0.0 && isfinite(global_rz)
        if use_dev_pcg
            check_every = max(1, Int(scheme.pcg_check_every))
            use_unified_graph = (ranks[1].dev == ranks[2].dev) && !_DUAL_ISPH_FORCE_SEGMENTED_GRAPH[] &&
                                (scheme.maxiter >= check_every) && (check_every >= 2)
            use_seg_graph = !use_unified_graph && (scheme.maxiter >= check_every) && (check_every >= 2)
            chunk_exec = use_unified_graph ? _dual_isph_capture_pcg_chunk_graph!(
                ranks, istates, SimKernel, neg2_vol0, g_reg, has_dir,
                use_sph_clip, fastmath, always_inline, threads, transfer_mode, telemetry, check_every;
                mg_cfg,
            ) : nothing
            seg_exec = (chunk_exec === nothing && use_seg_graph) ? _dual_isph_capture_pcg_seg_graph!(
                ranks, istates, SimKernel, neg2_vol0, g_reg, has_dir,
                use_sph_clip, fastmath, always_inline, threads, transfer_mode, telemetry, check_every;
                mg_cfg,
            ) : nothing
            if chunk_exec !== nothing
                s1 = ranks[1].compute_stream
                CUDA.device!(ranks[1].dev) do
                    CUDA.stream!(s1) do
                        if mg_cfg !== nothing
                            CUDA.wait(istates[2].dot_ready_ev, s1)
                            for r_idx in 1:2
                                is = istates[r_idx]
                                @cuda threads=1 blocks=1 dual_isph_pcg_init_scalars_mg_kernel!(
                                    is.pcg_scalars, is.red_dev, is.red_mapped_dev::CuVector{T},
                                    is.red_mapped_peer_dev::CuVector{T}, T(global_rr), T(tol2),
                                )
                            end
                        else
                            for r_idx in 1:2
                                is = istates[r_idx]
                                @cuda threads=1 blocks=1 dual_isph_pcg_init_scalars_kernel!(
                                    is.pcg_scalars, is.red_dev, T(global_rz), T(global_rr), T(tol2),
                                )
                            end
                        end
                    end
                end
                halo_bytes_per_iter = (ranks[1].n_send + ranks[2].n_send) * sizeof(T)
                chunk_start = 1
                while chunk_start <= scheme.maxiter
                    if chunk_start + check_every - 1 <= scheme.maxiter
                        CUDA.device!(ranks[1].dev) do
                            CUDA.launch(chunk_exec, s1)
                            CUDA.synchronize(s1)
                        end
                        if halo_bytes_per_iter > 0
                            telemetry.halo_exchanges += check_every
                            telemetry.total_halo_bytes += check_every * halo_bytes_per_iter
                        end
                        chk = istates[1].red_mapped.arr
                        global_rr = Float64(@inbounds chk[7])
                        act = @inbounds chk[8]
                        iters_done = Int(round(Float64(@inbounds chk[9])))
                        act == zero(T) && break
                        chunk_start += check_every
                    else
                        for iter in chunk_start:scheme.maxiter
                            is_last = (iter == scheme.maxiter)
                            _dual_isph_enqueue_pcg_iter!(
                                ranks, istates, SimKernel, neg2_vol0, g_reg, has_dir,
                                use_sph_clip, fastmath, always_inline, threads, overlap,
                                transfer_mode, telemetry, is_last, !is_last; mg_cfg,
                            )
                        end
                        CUDA.device!(ranks[1].dev) do
                            CUDA.synchronize(ranks[1].compute_stream)
                        end
                        chk = istates[1].red_mapped.arr
                        global_rr = Float64(@inbounds chk[7])
                        iters_done = Int(round(Float64(@inbounds chk[9])))
                        break
                    end
                end
            elseif seg_exec !== nothing
                for r_idx in 1:2
                    r = ranks[r_idx]; is = istates[r_idx]; peer_is = istates[3 - r_idx]
                    CUDA.device!(r.dev) do
                        CUDA.stream!(r.compute_stream) do
                            if mg_cfg !== nothing
                                CUDA.wait(peer_is.dot_ready_ev, r.compute_stream)
                                @cuda threads=1 blocks=1 dual_isph_pcg_init_scalars_mg_kernel!(
                                    is.pcg_scalars, is.red_dev, is.red_mapped_dev::CuVector{T},
                                    is.red_mapped_peer_dev::CuVector{T}, T(global_rr), T(tol2),
                                )
                            else
                                @cuda threads=1 blocks=1 dual_isph_pcg_init_scalars_kernel!(
                                    is.pcg_scalars, is.red_dev, T(global_rz), T(global_rr), T(tol2),
                                )
                            end
                        end
                    end
                end
                chunk_start = 1
                while chunk_start <= scheme.maxiter
                    if chunk_start + check_every - 1 <= scheme.maxiter
                        _dual_isph_launch_pcg_seg_chunk!(ranks, istates, seg_exec, transfer_mode, telemetry, check_every)
                        CUDA.device!(ranks[1].dev) do
                            CUDA.synchronize(ranks[1].compute_stream)
                        end
                        chk = istates[1].red_mapped.arr
                        global_rr = Float64(@inbounds chk[7])
                        act = @inbounds chk[8]
                        iters_done = Int(round(Float64(@inbounds chk[9])))
                        act == zero(T) && break
                        chunk_start += check_every
                    else
                        for iter in chunk_start:scheme.maxiter
                            is_last = (iter == scheme.maxiter)
                            _dual_isph_enqueue_pcg_iter!(
                                ranks, istates, SimKernel, neg2_vol0, g_reg, has_dir,
                                use_sph_clip, fastmath, always_inline, threads, overlap,
                                transfer_mode, telemetry, is_last, !is_last; mg_cfg,
                            )
                        end
                        CUDA.device!(ranks[1].dev) do
                            CUDA.synchronize(ranks[1].compute_stream)
                        end
                        chk = istates[1].red_mapped.arr
                        global_rr = Float64(@inbounds chk[7])
                        iters_done = Int(round(Float64(@inbounds chk[9])))
                        break
                    end
                end
            else
                for r_idx in 1:2
                    r = ranks[r_idx]; is = istates[r_idx]; peer_is = istates[3 - r_idx]
                    CUDA.device!(r.dev) do
                        CUDA.stream!(r.compute_stream) do
                            if mg_cfg !== nothing
                                CUDA.wait(peer_is.dot_ready_ev, r.compute_stream)
                                @cuda threads=1 blocks=1 dual_isph_pcg_init_scalars_mg_kernel!(
                                    is.pcg_scalars, is.red_dev, is.red_mapped_dev::CuVector{T},
                                    is.red_mapped_peer_dev::CuVector{T}, T(global_rr), T(tol2),
                                )
                            else
                                @cuda threads=1 blocks=1 dual_isph_pcg_init_scalars_kernel!(
                                    is.pcg_scalars, is.red_dev, T(global_rz), T(global_rr), T(tol2),
                                )
                            end
                        end
                    end
                end
                for iter in 1:scheme.maxiter
                    is_check = (iter % check_every == 0) || (iter == scheme.maxiter)
                    _dual_isph_enqueue_pcg_iter!(
                        ranks, istates, SimKernel, neg2_vol0, g_reg, has_dir,
                        use_sph_clip, fastmath, always_inline, threads, overlap,
                        transfer_mode, telemetry, is_check, iter < scheme.maxiter; mg_cfg,
                    )
                    if is_check
                        CUDA.device!(ranks[1].dev) do
                            CUDA.synchronize(ranks[1].compute_stream)
                        end
                        chk = istates[1].red_mapped.arr
                        global_rr = Float64(@inbounds chk[7])
                        act = @inbounds chk[8]
                        iters_done = Int(round(Float64(@inbounds chk[9])))
                        act == zero(T) && break
                    end
                end
            end
        else
            for iter in 1:scheme.maxiter
                _dual_isph_apply_operator!(
                    ranks, istates, (r, is) -> is.ppe.d, SimKernel, neg2_vol0, g_reg, has_dir,
                    use_sph_clip, fastmath, always_inline, threads, overlap, transfer_mode, telemetry, Val(true),
                )
                (global_dAd,) = _dual_isph_read_red!(ranks, istates, 1)
                (global_dAd > 0.0 && isfinite(global_dAd)) || break
                alpha = T(global_rz / global_dAd)

                for r_idx in 1:2
                    r = ranks[r_idx]
                    is = istates[r_idx]
                    CUDA.device!(r.dev) do
                        CUDA.stream!(r.compute_stream) do
                            fill!(view(is.red_dev, 1:2), 0.0)
                            if r.n_owned > 0
                                @cuda threads=threads blocks=cld(r.n_owned, threads) dual_isph_pcg_update_pr_z_kernel!(
                                    is.red_dev, r.sup.dρdtI, is.ppe.r, is.ppe.z, is.ppe.d, is.ppe.Ad,
                                    is.ppe.inv_diag, r.owned_indices, alpha, Int32(r.n_owned),
                                )
                            end
                        end
                    end
                end
                global_rr, global_rz_new = _dual_isph_read_red!(ranks, istates, 2)
                iters_done = iter
                if global_rr <= tol2 || !(global_rz_new > 0.0 && isfinite(global_rz_new))
                    break
                end
                beta = T(global_rz_new / global_rz)
                global_rz = global_rz_new

                for r_idx in 1:2
                    r = ranks[r_idx]
                    is = istates[r_idx]
                    r.n_owned == 0 && continue
                    CUDA.device!(r.dev) do
                        CUDA.stream!(r.compute_stream) do
                            @cuda threads=threads blocks=cld(r.n_owned, threads) dual_isph_pcg_update_d_kernel!(
                                is.ppe.d, is.ppe.z, is.ppe.inv_diag, r.owned_indices, beta, Int32(r.n_owned),
                            )
                        end
                    end
                end
            end
        end
    end

    # 3e. Global Neumann zero-mean pressure gauge subtraction (closed domains)
    if !has_dir
        for r_idx in 1:2
            r = ranks[r_idx]
            is = istates[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    fill!(view(is.red_dev, 1:2), 0.0)
                    if r.n_owned > 0
                        @cuda threads=threads blocks=cld(r.n_owned, threads) dual_isph_sum_owned_pressure_kernel!(
                            is.red_dev, r.sup.dρdtI, r.gpu.Type, r.owned_indices, Int32(r.n_owned),
                        )
                    end
                end
            end
        end
        g_sum_p, g_cnt_p = _dual_isph_read_red!(ranks, istates, 2)
        if g_cnt_p > 0.5
            mean_p = T(g_sum_p / g_cnt_p)
            for r_idx in 1:2
                r = ranks[r_idx]
                r.n_total == 0 && continue
                CUDA.device!(r.dev) do
                    CUDA.stream!(r.compute_stream) do
                        @cuda threads=threads blocks=cld(r.n_total, threads) dual_isph_subtract_mean_pressure_kernel!(
                            r.sup.dρdtI, r.gpu.Type, mean_p, Int32(r.n_total),
                        )
                    end
                end
            end
        end
    end

    relres = (global_b2 > 0.0 && isfinite(global_rr)) ? sqrt(max(global_rr, 0.0) / global_b2) : 0.0
    for r_idx in 1:2
        is = istates[r_idx]
        is.total_pcg_iters += iters_done
        is.total_ppe_solves += 1
        relres > is.max_rel_res && (is.max_rel_res = relres)
    end
    return (iters_done, relres)
end

# -----------------------------------------------------------------------------
# Full Dual-GPU ISPH Simulation Loop (called from `SPHCellList.run_dual_gpu`)
# -----------------------------------------------------------------------------

function _run_dual_gpu_isph_loop!(
    ranks::Tuple{DualRankState{D, T, TP, I, G}, DualRankState{D, T, TP, I, G}},
    SimDualGPU::DualGPUConfig,
    SimMetaData, SimConstants, SimKernel, SimLogger, SimParticles,
    SimViscosity, SimTimeStepping::ISPHTimeStepping,
    boundary_mode, inter_opts::NamedTuple, alloc_opts::NamedTuple,
    transfer_mode::Symbol, origin::SVector{D, Float64},
    split_axis::Int, cut_dev::Float64, halo_skin_actual::Float64,
    per_plan, fixed_grid_cfg, floating_io, spring_io, floating_markers::Vector{Int},
    diagnostic_path::String, has_diagnostics::Bool,
    output, grid_schedule, export_scale, grid_cells_scratch, grid_cells_seen,
    download_fields::Tuple, all_final_fields::Tuple,
    telemetry::DualSimTelemetry, StoreLogOutput::Bool, SimLiveViewer,
    SimStateSampling, builder_cancel,
) where {D, T, TP, I, G}
    HourGlass = SimMetaData.HourGlass
    scheme = SimTimeStepping
    threads = GPUPPE._warp_threads(inter_opts.threads)
    fastmath = inter_opts.fastmath
    always_inline = inter_opts.always_inline
    has_local_per = ranks[1].local_periodicity !== nothing
    use_sph_clip = (inter_opts.sph_clip === Val(true)) && D == 3 && !has_local_per
    boundary_forces = SimMetaData.GPUBoundaryForces
    store_kernel = typeof(SimMetaData).parameters[4] === StoreKernelOutput
    use_visc_mirror = mirror_wall_viscosity(boundary_mode) || free_slip_wall_viscosity(boundary_mode)
    use_adami = scheme.boundary_pressure_bc === :adami
    use_inc = scheme.pressure_incremental
    shift_coeff = T(scheme.shifting_strength * Float64(SimKernel.h)^2)
    max_shift = T(scheme.max_shift_fraction * Float64(SimConstants.dx))
    do_shift = scheme.shifting_strength > 0.0 && scheme.max_shift_fraction > 0.0
    has_ext = ranks[1].external_forces !== nothing && !isempty(ranks[1].external_forces)
    has_damp = ranks[1].damping !== nothing && !isempty(ranks[1].damping)
    has_motion = ranks[1].motion.active
    has_rot = ranks[1].rotation !== nothing
    has_floats = ranks[1].floating !== nothing && ranks[1].floating.active
    has_open = ranks[1].open_boundary !== nothing
    open_cfg = has_open ? ranks[1].open_boundary.configuration : nothing
    has_frozen_support = fixed_grid_cfg !== nothing || has_open
    has_active_walls = boundary_forces || has_motion || has_rot || has_floats
    sample_floating = SimStateSampling !== nothing && get(SimStateSampling, :floating_history, false)
    sample_times = SimStateSampling === nothing ? Float64[] : Float64.(SimStateSampling.times)
    sample_index = 1

    istates = (_alloc_dual_isph_rank(ranks[1], SimViscosity),
               _alloc_dual_isph_rank(ranks[2], SimViscosity))
    _link_dual_isph_peers!(ranks, istates)
    for r_idx in 1:2
        _ensure_dual_isph_capacity!(ranks[r_idx], istates[r_idx], SimViscosity)
    end
    p_old_bufs = use_inc ? (CUDA.zeros(T, max(1, ranks[1].n_total)), CUDA.zeros(T, max(1, ranks[2].n_total))) : (nothing, nothing)

    if has_open
        for r_idx in 1:2
            r = ranks[r_idx]
            r.n_total == 0 && continue
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    GPUPPE.launch_isph_open_boundary_values!(
                        r.gpu.Velocity, r.sup.dρdtI, r.gpu.Position, r.gpu.Type, r.gpu.GroupMarker,
                        r.cl.CellStart, kernel_grid(r.cl), SimKernel, SimConstants, open_cfg;
                        partitioned = r.cl.partitioned, fastmath, always_inline, threads,
                    )
                end
            end
        end
    end

    sim_time = Float64(SimMetaData.TotalTime)
    iteration = Int(SimMetaData.Iteration)
    rebuild_count = 1
    output_frames = 1
    frame_counter = 1
    write_time = 0.0
    run_status = "finished"
    last_pcg_iters = 0
    last_pcg_relres = 0.0

    spring_dt_lim = (has_floats && isfinite(ranks[1].floating.spring_dt)) ? Float64(ranks[1].floating.spring_dt) : Inf
    rigid_ctrl = has_floats ? rigid_timestep_controller(ranks[1].floating, SimConstants) : nothing

    function _isph_step_dt()
        dt0 = _dual_isph_compute_dt(ranks, istates, SimKernel, SimConstants, SimViscosity, scheme)
        dt0 = min(dt0, spring_dt_lim)
        if rigid_ctrl !== nothing
            r1 = ranks[1]
            is1 = istates[1]
            rdt = CUDA.device!(r1.dev) do
                CUDA.stream!(r1.compute_stream) do
                    if is1.dt_mapped_dev !== nothing
                        @cuda threads=1 blocks=1 _dual_rigid_dt_init_kernel!(is1.dt_mapped_dev::CuVector{Float64}, rigid_ctrl, T(dt0))
                    else
                        @cuda threads=1 blocks=1 _dual_rigid_dt_init_kernel!(is1.dt_dev, rigid_ctrl, T(dt0))
                        GC.@preserve is1 unsafe_copyto!(pointer(is1.dt_host.arr), pointer(is1.dt_dev), 1;
                            stream = r1.compute_stream, async = true)
                    end
                end
                CUDA.synchronize(r1.compute_stream)
                @inbounds (is1.dt_mapped_dev !== nothing ? is1.dt_mapped.arr[1] : is1.dt_host.arr[1])
            end
            (isfinite(rdt) && rdt > 0.0) && (dt0 = min(dt0, rdt))
        end
        return dt0
    end

    current_dt = _isph_step_dt()
    SimMetaData.CurrentTimeStep = T(current_dt)
    halo_fresh = true

    try
        while sim_time < Float64(SimMetaData.SimulationTime)
            if (builder_cancel !== nothing && builder_cancel[]) ||
               (SimLiveViewer !== nothing && !wait_for_live_step!(SimLiveViewer))
                run_status = "cancelled"
                break
            end
            frame_deadline = Float64(next_output_time(SimMetaData))
            sample_deadline = sample_index <= length(sample_times) ? sample_times[sample_index] : Inf
            t_out = min(frame_deadline, sample_deadline)
            clip_out = SimMetaData.GPUClipTimeStepToOutput || (sample_deadline < frame_deadline)

            @timeit HourGlass "00 Dual-GPU ISPH Loop" while sim_time < t_out
                dt_base = _isph_step_dt()
                rem = t_out - sim_time
                dt = clip_out ? min(dt_base, rem) : dt_base
                dt <= 0.0 && break
                dt_T = T(dt)
                step = HostStep(dt_T, sim_time)

                # 1. Viscous + gravity + external-force (+ optional incremental -∇p^n/ρ₀) predictor on both GPUs
                @timeit HourGlass "01 Dual-GPU ISPH Predictor" begin
                    if !halo_fresh
                        _enqueue_halo_state_exchange!(ranks, false, SimKernel, SimConstants, boundary_mode,
                            transfer_mode, telemetry; use_cell_overflow = inter_opts.use_cell_overflow)
                        for r_idx in 1:2
                            r = ranks[r_idx]
                            CUDA.device!(r.dev) do
                                (r.n_send > 0 || r.n_recv > 0) && CUDA.wait(r.halo_ready_ev, r.compute_stream)
                            end
                        end
                    end

                    for r_idx in 1:2
                        r = ranks[r_idx]
                        is = istates[r_idx]
                        r.n_total == 0 && continue
                        per_tp = r.local_periodicity === nothing ? nothing : convert(AbstractPeriodicBoundary{D, TP}, r.local_periodicity)
                        CUDA.device!(r.dev) do
                            CUDA.stream!(r.compute_stream) do
                                wcs = r.cl.partitioned ? r.cl.WallCellStart : nothing
                                wrm = (r.cl.partitioned && !isempty(r.cl.WallRowMask)) ? r.cl.WallRowMask : nothing
                                nf_dev = r.cl.partitioned ? r.cl.n_fluid_dev : nothing
                                nf_host = (r.cl.partitioned && !has_open && 0 <= r.cl.n_fluid <= r.n_total) ? r.cl.n_fluid : -1
                                has_g = !isempty(r.gpu.GhostIndex)
                                GPUPPE.launch_isph_viscous!(
                                    r.gpu.Acceleration, is.ppe, r.gpu.Position, r.gpu.Velocity, r.gpu.Type,
                                    r.cl.CellStart, kernel_grid(r.cl), SimKernel, SimConstants, SimViscosity;
                                    boundary_forces, GroupMarker = r.gpu.GroupMarker,
                                    open_boundary = open_cfg, periodicity = per_tp,
                                    WallCellStart = wcs, WallRowMask = wrm,
                                    n_fluid_dev = nf_dev, n_fluid = nf_host,
                                    # Positions drifted since the last x* rebuild, so the δ = 0 clip could drop pairs.
                                    has_active_walls, sph_clip = false, fastmath, always_inline,
                                    boundary_mode,
                                    boundary_data = use_visc_mirror ? r.sup.boundary_data : nothing,
                                    GhostPoints = has_g ? r.gpu.GhostPoints : nothing,
                                    GhostNormals = has_g ? r.gpu.GhostNormals : nothing,
                                    GhostIndex = has_g ? r.gpu.GhostIndex : nothing,
                                    BoundarySlot = r.gpu.BoundarySlot,
                                    floating_state = _dual_floating_mdbc_state(r, false; fraction = 0.0),
                                    compact_ghosts = Val(r.gpu.BoundarySlot !== nothing),
                                    step, threads,
                                )
                                if has_ext
                                    launch_external_forces!(
                                        r.external_forces, r.gpu.Acceleration, r.gpu.Position, r.gpu.Velocity,
                                        r.gpu.Type, r.gpu.GroupMarker, step, SimConstants.g,
                                    )
                                end
                                if use_inc
                                    # Add -∇p^n / ρ₀ into predictor fluid acceleration (Van Kan 1986)
                                    GPUPPE.launch_ppe_project!(
                                        is.acc_proj, r.sup.dρdtI, r.gpu.Position, r.gpu.Type,
                                        r.cl.CellStart, kernel_grid(r.cl), SimKernel, T(SimConstants.m₀), T(SimConstants.ρ₀);
                                        AccTotal = r.gpu.Acceleration,
                                        pressure_gradient = scheme.pressure_gradient,
                                        boundary_pressure_bc = scheme.boundary_pressure_bc,
                                        boundary_forces = false, accumulate_total = true, fluid_only = true,
                                        open_boundary = open_cfg, periodicity = per_tp,
                                        kernel_gradient_renormalization = scheme.kernel_gradient_renormalization,
                                        renormalization_min_eigenvalue = scheme.renormalization_min_eigenvalue,
                                        GroupMarker = r.gpu.GroupMarker,
                                        WallCellStart = wcs, WallRowMask = wrm, CellID = r.gpu.CellID,
                                        n_fluid_dev = nf_dev, n_fluid = nf_host,
                                        free_surface_mask = (scheme.free_surface && is.ppe.total_steps > 0) ? is.ppe.free_surface : nothing,
                                        has_active_walls = false, sph_clip = false,
                                        fastmath, always_inline, threads,
                                    )
                                end
                                if r.n_owned > 0
                                    @cuda threads=threads blocks=cld(r.n_owned, threads) dual_isph_predictor_update_owned_kernel!(
                                        r.gpu.Position, r.gpu.Velocity, r.gpu.Acceleration, r.gpu.Type,
                                        r.gpu.GroupMarker, r.owned_indices, dt_T, Int32(r.n_owned), open_cfg,
                                    )
                                end
                                if has_motion
                                    launch_motion!(
                                        r.gpu.Position, r.gpu.Velocity, r.gpu.Type, r.gpu.GroupMarker,
                                        r.motion, HostStep(T(2.0 * dt), sim_time + 0.5 * dt),
                                    )
                                end
                            end
                        end
                    end
                    if has_rot
                        _dual_launch_rotation!(ranks, false, step, SimKernel;
                            fraction = 1.0, coeff_slot = 1, use_cell_overflow = false)
                    end
                    if per_plan.active
                        _dual_wrap_periodic_owned!(ranks, per_plan)
                    end
                    if fixed_grid_cfg !== nothing
                        for r_idx in 1:2
                            CUDA.device!(ranks[r_idx].dev) do; CUDA.synchronize(ranks[r_idx].compute_stream); end
                        end
                        _dual_apply_fixed_grid_freeze!(ranks, fixed_grid_cfg, SimLogger, sim_time + dt, iteration + 1)
                    end
                end

                # 2. Rebuild cell lists & migrate particles at x* (preserving Pressure in r.sup.dρdtI!)
                @timeit HourGlass "02 Dual-GPU ISPH Rebuild & Migrate" begin
                    for r_idx in 1:2
                        r = ranks[r_idx]
                        CUDA.device!(r.dev) do
                            CUDA.synchronize(r.compute_stream)
                            CUDA.synchronize(r.copy_stream)
                        end
                    end
                    if SimDualGPU.rebalance_every > 0 && rebuild_count % SimDualGPU.rebalance_every == 0
                        cut_dev = _maybe_rebalance_cut!(ranks, cut_dev, split_axis, Float64(SimKernel.H),
                            SimDualGPU, telemetry; per_plan)
                    end
                    _dual_rebuild_and_migrate!(
                        ranks, cut_dev, split_axis, SimKernel, SimConstants, boundary_mode,
                        halo_skin_actual, transfer_mode, origin, alloc_opts, telemetry;
                        threads_i = threads, K_i = 1, fuse_corrector = false,
                        per_plan, has_frozen_support,
                    )
                    rebuild_count += 1
                    for r_idx in 1:2
                        _ensure_dual_isph_capacity!(ranks[r_idx], istates[r_idx], SimViscosity)
                    end
                    if has_open
                        for r_idx in 1:2
                            r = ranks[r_idx]
                            r.n_total == 0 && continue
                            CUDA.device!(r.dev) do
                                CUDA.stream!(r.compute_stream) do
                                    GPUPPE.launch_isph_open_boundary_values!(
                                        r.gpu.Velocity, r.sup.dρdtI, r.gpu.Position, r.gpu.Type, r.gpu.GroupMarker,
                                        r.cl.CellStart, kernel_grid(r.cl), SimKernel, SimConstants, open_cfg;
                                        partitioned = r.cl.partitioned, fastmath, always_inline, threads,
                                    )
                                end
                            end
                        end
                        _enqueue_halo_state_exchange!(ranks, false, SimKernel, SimConstants, boundary_mode,
                            transfer_mode, telemetry; use_cell_overflow = false)
                        for r_idx in 1:2
                            CUDA.device!(ranks[r_idx].dev) do
                                (ranks[1].n_send > 0 || ranks[2].n_send > 0) && CUDA.wait(ranks[r_idx].halo_ready_ev, ranks[r_idx].compute_stream)
                            end
                        end
                    end
                    halo_fresh = true
                end

                # 3. Distributed matrix-free GPU PPE solve + Adami/open wall pressure extrapolation
                @timeit HourGlass "03 Dual-GPU ISPH PPE Solve" begin
                    if use_inc
                        p_old_bufs = ntuple(2) do r_idx
                            r = ranks[r_idx]
                            CUDA.device!(r.dev) do
                                buf = p_old_bufs[r_idx]
                                buf = _ensure_cuvec!(buf, max(1, r.n_total))
                                r.n_total > 0 && copyto!(buf, 1, r.sup.dρdtI, 1, r.n_total)
                                buf
                            end
                        end
                    end
                    last_pcg_iters, last_pcg_relres = _dual_isph_solve_ppe!(
                        ranks, istates, SimKernel, SimConstants, dt_T, scheme,
                        inter_opts, transfer_mode, telemetry;
                        open_cfg, zero_initial_guess = use_inc,
                    )
                    if has_open
                        for r_idx in 1:2
                            r = ranks[r_idx]
                            r.n_total == 0 && continue
                            CUDA.device!(r.dev) do
                                CUDA.stream!(r.compute_stream) do
                                    nf_dev = r.cl.partitioned ? r.cl.n_fluid_dev : nothing
                                    @cuda threads=threads blocks=cld(r.n_total, threads) GPUPPE.ppe_set_dirichlet_pressure_kernel!(
                                        r.sup.dρdtI, istates[r_idx].ppe.free_surface, r.gpu.Position, r.gpu.Type,
                                        r.gpu.GroupMarker, nf_dev, open_cfg, T(SimConstants.ρ₀), T(SimConstants.g), use_inc,
                                    )
                                end
                            end
                        end
                    end
                    if use_inc
                        # Accumulate p^{n+1} = p^n + δp into r.sup.dρdtI before inlet/wall BCs (Van Kan 1986)
                        for r_idx in 1:2
                            r = ranks[r_idx]
                            r.n_owned == 0 && continue
                            CUDA.device!(r.dev) do
                                CUDA.stream!(r.compute_stream) do
                                    @cuda threads=threads blocks=cld(r.n_owned, threads) dual_isph_add_p_inc_kernel!(
                                        r.sup.dρdtI, p_old_bufs[r_idx], istates[r_idx].ppe.free_surface, r.owned_indices, scheme.free_surface, Int32(r.n_owned))
                                end
                            end
                        end
                    elseif scheme.free_surface
                        for r_idx in 1:2
                            r = ranks[r_idx]
                            r.n_owned == 0 && continue
                            CUDA.device!(r.dev) do
                                CUDA.stream!(r.compute_stream) do
                                    @cuda threads=threads blocks=cld(r.n_owned, threads) dual_isph_clamp_negative_pressure_kernel!(
                                        r.sup.dρdtI, r.owned_indices, Int32(r.n_owned),
                                    )
                                end
                            end
                        end
                    end
                    _dual_isph_exchange_scalar!(ranks, istates, (r, is) -> r.sup.dρdtI, transfer_mode, telemetry)

                    if has_open
                        for r_idx in 1:2
                            r = ranks[r_idx]
                            r.n_total == 0 && continue
                            CUDA.device!(r.dev) do
                                CUDA.stream!(r.compute_stream) do
                                    GPUPPE.launch_isph_open_inlet_pressure!(
                                        r.sup.dρdtI, r.gpu.Position, r.gpu.Type, r.gpu.GroupMarker,
                                        r.cl.CellStart, kernel_grid(r.cl), SimKernel, SimConstants, open_cfg;
                                        clamp_negative = scheme.free_surface,
                                        partitioned = r.cl.partitioned, fastmath, always_inline, threads,
                                    )
                                end
                            end
                        end
                        _dual_isph_exchange_scalar!(ranks, istates, (r, is) -> r.sup.dρdtI, transfer_mode, telemetry)
                    end

                    if use_adami
                        for r_idx in 1:2
                            r = ranks[r_idx]
                            r.n_total == 0 && continue
                            per_tp = r.local_periodicity === nothing ? nothing : convert(AbstractPeriodicBoundary{D, TP}, r.local_periodicity)
                            CUDA.device!(r.dev) do
                                CUDA.stream!(r.compute_stream) do
                                    nf_dev = r.cl.partitioned ? r.cl.n_fluid_dev : nothing
                                    nf_host = (r.cl.partitioned && !has_open && 0 <= r.cl.n_fluid <= r.n_total) ? r.cl.n_fluid : -1
                                    GPUPPE.launch_adami_wall_pressure!(
                                        r.sup.dρdtI, r.gpu.Position, r.gpu.Type, r.cl.CellStart, kernel_grid(r.cl),
                                        SimKernel, SimConstants;
                                        clamp_negative = scheme.free_surface,
                                        Velocity = r.gpu.Velocity, GroupMarker = r.gpu.GroupMarker,
                                        step, motion = has_motion ? r.motion : nothing,
                                        prescribed_motion = r.rotation,
                                        floating_state = _dual_floating_mdbc_state(r, false; fraction = 0.0),
                                        periodicity = per_tp,
                                        CellID = r.gpu.CellID, n_fluid_dev = nf_dev, n_fluid = nf_host,
                                        partitioned = r.cl.partitioned, sph_clip = use_sph_clip,
                                        fastmath, always_inline, threads,
                                    )
                                end
                            end
                        end
                        _dual_isph_exchange_scalar!(ranks, istates, (r, is) -> r.sup.dρdtI, transfer_mode, telemetry)
                    end
                    if use_inc
                        # Form exact increment δp = p^{n+1} - p^n into p_old_bufs (keeping p^{n+1} in r.sup.dρdtI)
                        for r_idx in 1:2
                            r = ranks[r_idx]
                            r.n_total == 0 && continue
                            CUDA.device!(r.dev) do
                                CUDA.stream!(r.compute_stream) do
                                    @cuda threads=threads blocks=cld(r.n_total, threads) dual_isph_pressure_diff_kernel!(
                                        p_old_bufs[r_idx], r.sup.dρdtI, Int32(r.n_total))
                                end
                            end
                        end
                    end
                end

                # 4. Pressure-gradient projection, corrector, floating corrector, damping, and optional shifting
                @timeit HourGlass "04 Dual-GPU ISPH Project & Shift" begin
                    for r_idx in 1:2
                        r = ranks[r_idx]
                        is = istates[r_idx]
                        r.n_total == 0 && continue
                        per_tp = r.local_periodicity === nothing ? nothing : convert(AbstractPeriodicBoundary{D, TP}, r.local_periodicity)
                        CUDA.device!(r.dev) do
                            CUDA.stream!(r.compute_stream) do
                                wcs = r.cl.partitioned ? r.cl.WallCellStart : nothing
                                wrm = (r.cl.partitioned && !isempty(r.cl.WallRowMask)) ? r.cl.WallRowMask : nothing
                                nf_dev = r.cl.partitioned ? r.cl.n_fluid_dev : nothing
                                nf_host = (r.cl.partitioned && !has_open && 0 <= r.cl.n_fluid <= r.n_total) ? r.cl.n_fluid : -1
                                if use_inc
                                    GPUPPE.launch_ppe_project!(
                                        is.acc_proj, p_old_bufs[r_idx], r.gpu.Position, r.gpu.Type,
                                        r.cl.CellStart, kernel_grid(r.cl), SimKernel, T(SimConstants.m₀), T(SimConstants.ρ₀);
                                        AccTotal = r.gpu.Acceleration,
                                        pressure_gradient = scheme.pressure_gradient,
                                        boundary_pressure_bc = scheme.boundary_pressure_bc,
                                        boundary_forces = false, accumulate_total = true, fluid_only = true,
                                        open_boundary = open_cfg, periodicity = per_tp,
                                        kernel_gradient_renormalization = scheme.kernel_gradient_renormalization,
                                        renormalization_min_eigenvalue = scheme.renormalization_min_eigenvalue,
                                        GroupMarker = r.gpu.GroupMarker,
                                        WallCellStart = wcs, WallRowMask = wrm, CellID = r.gpu.CellID,
                                        n_fluid_dev = nf_dev, n_fluid = nf_host,
                                        free_surface_mask = scheme.free_surface ? is.ppe.free_surface : nothing,
                                        has_active_walls = false, sph_clip = use_sph_clip,
                                        fastmath, always_inline, threads,
                                    )
                                    if has_active_walls || boundary_forces
                                        GPUPPE.launch_ppe_project!(
                                            is.acc_proj, r.sup.dρdtI, r.gpu.Position, r.gpu.Type,
                                            r.cl.CellStart, kernel_grid(r.cl), SimKernel, T(SimConstants.m₀), T(SimConstants.ρ₀);
                                            AccTotal = r.gpu.Acceleration,
                                            pressure_gradient = scheme.pressure_gradient,
                                            boundary_pressure_bc = scheme.boundary_pressure_bc,
                                            boundary_forces = boundary_forces || has_floats,
                                            accumulate_total = true, wall_only = true,
                                            open_boundary = open_cfg, periodicity = per_tp,
                                            kernel_gradient_renormalization = false,
                                            renormalization_min_eigenvalue = scheme.renormalization_min_eigenvalue,
                                            GroupMarker = r.gpu.GroupMarker,
                                            WallCellStart = wcs, WallRowMask = wrm, CellID = r.gpu.CellID,
                                            n_fluid_dev = nf_dev, n_fluid = nf_host,
                                            has_active_walls, sph_clip = use_sph_clip,
                                            fastmath, always_inline, threads,
                                        )
                                    end
                                else
                                    GPUPPE.launch_ppe_project!(
                                        is.acc_proj, r.sup.dρdtI, r.gpu.Position, r.gpu.Type,
                                        r.cl.CellStart, kernel_grid(r.cl), SimKernel, T(SimConstants.m₀), T(SimConstants.ρ₀);
                                        AccTotal = r.gpu.Acceleration,
                                        pressure_gradient = scheme.pressure_gradient,
                                        boundary_pressure_bc = scheme.boundary_pressure_bc,
                                        boundary_forces = boundary_forces || has_floats,
                                        accumulate_total = true,
                                        open_boundary = open_cfg, periodicity = per_tp,
                                        kernel_gradient_renormalization = scheme.kernel_gradient_renormalization,
                                        renormalization_min_eigenvalue = scheme.renormalization_min_eigenvalue,
                                        GroupMarker = r.gpu.GroupMarker,
                                        WallCellStart = wcs, WallRowMask = wrm, CellID = r.gpu.CellID,
                                        n_fluid_dev = nf_dev, n_fluid = nf_host,
                                        free_surface_mask = scheme.free_surface ? is.ppe.free_surface : nothing,
                                        has_active_walls, sph_clip = use_sph_clip,
                                        fastmath, always_inline, threads,
                                    )
                                end
                                if r.n_owned > 0
                                    @cuda threads=threads blocks=cld(r.n_owned, threads) dual_isph_corrector_update_owned_kernel!(
                                        r.gpu.Position, r.gpu.Velocity, is.acc_proj, r.gpu.Type,
                                        r.gpu.GroupMarker, r.owned_indices, dt_T, Int32(r.n_owned), open_cfg,
                                    )
                                end
                                if has_damp
                                    launch_damping!(r.damping, r.gpu.Position, r.gpu.Velocity, r.gpu.Type, step)
                                end
                            end
                        end
                    end

                    if has_floats
                        # Match single-GPU GPUISPHDriver.jl: both half and final floating updates run in Step 4
                        # from the total fluid-on-floating acceleration (viscous + full p^{n+1} pressure) at accepted pos/center.
                        _dual_floating_update_and_place!(ranks, SimKernel, SimConstants, step, false, transfer_mode;
                            SingleNeighbor = false, cloned_boundary = false, use_mdbc = !(boundary_mode isa NoMDBC),
                            is_salih = boundary_mode isa SalihBC, use_cell_overflow = false,
                            place_particles = false, do_forces = true, use_predictor_pos = false, cache_derivative = true)
                        _dual_floating_update_and_place!(ranks, SimKernel, SimConstants, step, true, transfer_mode;
                            SingleNeighbor = false, cloned_boundary = false, use_mdbc = !(boundary_mode isa NoMDBC),
                            is_salih = boundary_mode isa SalihBC, use_cell_overflow = false,
                            place_particles = true, do_forces = true, use_predictor_pos = false, cache_derivative = false)
                    end

                    if do_shift
                        _enqueue_halo_state_exchange!(ranks, false, SimKernel, SimConstants, boundary_mode,
                            transfer_mode, telemetry; use_cell_overflow = inter_opts.use_cell_overflow)
                        fm = GPUPPE._use_fastmath(fastmath, T)
                        vol0_f64 = Float64(SimConstants.m₀) / Float64(SimConstants.ρ₀)
                        dx_nom = T(D == 2 ? sqrt(vol0_f64) : cbrt(vol0_f64))
                        for r_idx in 1:2
                            r = ranks[r_idx]
                            is = istates[r_idx]
                            per_tp = r.local_periodicity === nothing ? nothing : convert(AbstractPeriodicBoundary{D, TP}, r.local_periodicity)
                            CUDA.device!(r.dev) do
                                (r.n_send > 0 || r.n_recv > 0) && CUDA.wait(r.halo_ready_ev, r.compute_stream)
                                r.n_total == 0 && return
                                CUDA.stream!(r.compute_stream) do
                                    wcs = r.cl.partitioned ? r.cl.WallCellStart : nothing
                                    wrm = (r.cl.partitioned && !isempty(r.cl.WallRowMask)) ? r.cl.WallRowMask : nothing
                                    nf_dev = r.cl.partitioned ? r.cl.n_fluid_dev : nothing
                                    launch_n = (r.cl.partitioned && !has_open && 0 <= r.cl.n_fluid <= r.n_total) ? r.cl.n_fluid : r.n_total
                                    blocks = max(1, cld(launch_n, threads))
                                    @cuda always_inline=always_inline fastmath=fm threads=threads blocks=blocks GPUPPE.isph_shift_kernel!(
                                        is.shift, is.acc_proj, is.ppe.free_surface,
                                        r.gpu.Position, r.gpu.Velocity, r.gpu.Type, r.gpu.GroupMarker,
                                        r.cl.CellStart, wcs, wrm, nf_dev, kernel_grid(r.cl),
                                        SimKernel, T(SimConstants.m₀), T(SimConstants.ρ₀),
                                        dx_nom, shift_coeff, max_shift, scheme.free_surface, true, per_tp, open_cfg,
                                    )
                                    if r.n_owned > 0
                                        @cuda threads=threads blocks=cld(r.n_owned, threads) dual_isph_apply_shift_owned_kernel!(
                                            r.gpu.Position, r.gpu.Velocity, is.shift, is.acc_proj,
                                            r.gpu.Type, r.owned_indices, Int32(r.n_owned),
                                        )
                                    end
                                end
                            end
                        end
                    end
                    if per_plan.active
                        _dual_wrap_periodic_owned!(ranks, per_plan)
                    end
                    if has_open
                        _dual_open_boundary_events!(ranks, SimKernel, SimConstants, step)
                        for r_idx in 1:2
                            r = ranks[r_idx]
                            r.n_total == 0 && continue
                            CUDA.device!(r.dev) do
                                CUDA.stream!(r.compute_stream) do
                                    GPUPPE.launch_isph_open_boundary_values!(
                                        r.gpu.Velocity, r.sup.dρdtI, r.gpu.Position, r.gpu.Type, r.gpu.GroupMarker,
                                        r.cl.CellStart, kernel_grid(r.cl), SimKernel, SimConstants, open_cfg;
                                        partitioned = r.cl.partitioned, fastmath, always_inline, threads,
                                    )
                                end
                            end
                        end
                    end
                    halo_fresh = false
                end

                sim_time += dt
                if clip_out && abs(t_out - sim_time) <= 1e-12 * max(1.0, abs(t_out))
                    sim_time = t_out
                end
                iteration += 1
                SimMetaData.TotalTime = sim_time
                SimMetaData.Iteration = iteration
                SimMetaData.CurrentTimeStep = dt_T
                telemetry.direct_batches += 1
            end

            # Optional StoreKernelOutput refresh on both ranks before output!
            if store_kernel
                if !halo_fresh
                    _enqueue_halo_state_exchange!(ranks, false, SimKernel, SimConstants, boundary_mode,
                        transfer_mode, telemetry; use_cell_overflow = false)
                    for r_idx in 1:2
                        CUDA.device!(ranks[r_idx].dev) do
                            (ranks[1].n_send > 0 || ranks[2].n_send > 0) && CUDA.wait(ranks[r_idx].halo_ready_ev, ranks[r_idx].compute_stream)
                        end
                    end
                end
                for r_idx in 1:2
                    r = ranks[r_idx]
                    r.n_total == 0 && continue
                    per_tp = r.local_periodicity === nothing ? nothing : convert(AbstractPeriodicBoundary{D, TP}, r.local_periodicity)
                    CUDA.device!(r.dev) do
                        CUDA.stream!(r.compute_stream) do
                            GPUPPE.launch_isph_kernel_output!(
                                r.gpu.Kernel, r.gpu.KernelGradient, r.gpu.Position, r.gpu.Type,
                                r.cl.CellStart, kernel_grid(r.cl), SimKernel;
                                WallCellStart = r.cl.partitioned ? r.cl.WallCellStart : nothing,
                                periodicity = per_tp, always_inline, threads,
                            )
                        end
                    end
                end
            end

            # Drain both GPUs before stitching output frame
            for r_idx in 1:2
                r = ranks[r_idx]
                CUDA.device!(r.dev) do
                    CUDA.synchronize(r.compute_stream)
                    CUDA.synchronize(r.copy_stream)
                end
            end

            if sample_index <= length(sample_times) && sim_time >= sample_deadline
                if sample_floating
                    has_floats && _dual_log_floating_state!(floating_io, spring_io, floating_markers, ranks[1].floating, sim_time, Val(D))
                else
                    _dual_gather_owned_to_host!(SimParticles, ranks, download_fields, origin)
                    SimStateSampling.sample(sim_time, SimParticles)
                end
                while sample_index <= length(sample_times) && sample_times[sample_index] <= sim_time
                    sample_index += 1
                end
                if sample_deadline < frame_deadline && sim_time < frame_deadline
                    continue
                end
            end

            if StoreLogOutput
                LogStep(SimLogger, SimMetaData, HourGlass)
                SimMetaData.StepsTakenForLastOutput = SimMetaData.Iteration
            end
            SimMetaData.OutputIterationCounter += 1
            frame_counter += 1
            output_frames += 1

            if has_diagnostics && (frame_counter - 1) % SimMetaData.GPUTimestepDiagnosticsEvery == 0
                n_fs_now = 0
                if scheme.free_surface
                    for r_idx in 1:2
                        r = ranks[r_idx]
                        r.n_owned == 0 && continue
                        n_fs_now += CUDA.device!(r.dev) do
                            fs = istates[r_idx].ppe.free_surface
                            Int(mapreduce(idx -> Int(@inbounds(fs[idx]) == UInt8(1)), +, r.owned_indices; init = 0))
                        end
                    end
                end
                open(diagnostic_path, "a") do io
                    println(io, join((sim_time, iteration, sim_time, Float64(SimMetaData.CurrentTimeStep),
                        "isph_dual_gpu", "", NaN, NaN, NaN, Float64(scheme.max_dt),
                        last_pcg_iters, last_pcg_relres, n_fs_now), ","))
                end
            end

            @timeit HourGlass "13 Dual-GPU Output Stitch & Write" begin
                _dual_gather_owned_to_host!(SimParticles, ranks, download_fields, origin)
                body_now = has_floats ? _dual_log_floating_state!(floating_io, spring_io, floating_markers, ranks[1].floating, sim_time, Val(D)) : nothing
                t_w0 = time()
                output.save_particles(frame_counter, sim_time; body_state = body_now)
                frame_grid_cells = nothing
                if SimMetaData.ExportGridCells && grid_export_due(grid_schedule, sim_time)
                    cells = occupied_cells_host(SimParticles.Position, export_scale, grid_cells_scratch, grid_cells_seen)
                    SimMetaData.IndexCounter = length(cells)
                    output.save_grid(frame_counter, cells, SimParticles, sim_time)
                    advance_grid_export!(grid_schedule, sim_time)
                    frame_grid_cells = cells
                end
                write_time += time() - t_w0
                if SimLiveViewer !== nothing
                    wall_t = SimulationLoggerConfiguration.elapsed_wall_time(SimLogger)
                    publish_host_frame!(SimLiveViewer, SimParticles;
                        frame_index = frame_counter, iteration = iteration,
                        sim_time = sim_time, dt = Float64(SimMetaData.CurrentTimeStep),
                        wall_time = wall_t, grid_cells = frame_grid_cells)
                    publish_telemetry!(SimLiveViewer;
                        frame = frame_counter, iteration = iteration,
                        sim_time = sim_time, dt = Float64(SimMetaData.CurrentTimeStep),
                        wall_time = wall_t,
                        cell_list_rebuilds = ranks[1].cl.nrebuilds + ranks[2].cl.nrebuilds,
                        grid_dims = Tuple(_dual_grid_origin_dims(ranks[1].cl)[2]),
                        frozen_particles = ranks[1].frozen_total + ranks[2].frozen_total,
                        readbacks = telemetry.step_readbacks,
                        captured_graphs = 0,
                        execution_path = :dual_gpu_isph,
                        floating_state = body_now, floating_markers)
                end
            end
        end
    catch e
        if e isa InterruptException
            @warn "Dual-GPU ISPH simulation interrupted; closing output files and returning latest state."
            run_status = "interrupted"
        else
            run_status = "failed"
            rethrow()
        end
    finally
        foreach(_free_dual_isph_rank!, istates)
    end

    isph_diag = (;
        solves = istates[1].total_ppe_solves,
        total_iterations = istates[1].total_pcg_iters,
        total_pcg_iters = istates[1].total_pcg_iters,
        total_ppe_solves = istates[1].total_ppe_solves,
        mean_iterations = istates[1].total_ppe_solves > 0 ? (istates[1].total_pcg_iters / istates[1].total_ppe_solves) : 0.0,
        mean_pcg_iters = istates[1].total_ppe_solves > 0 ? (istates[1].total_pcg_iters / istates[1].total_ppe_solves) : 0.0,
        max_rel_res = max(istates[1].max_rel_res, istates[2].max_rel_res),
    )
    return (; sim_time, iteration, cut_dev, output_frames, write_time, run_status, isph_diag)
end
