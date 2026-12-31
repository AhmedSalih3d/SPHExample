# Included in GPUConservativePressure.jl

# ---------------------------------------------------------------------------
# Unified Setup, Block-PCG SpMV/Update, and Apply Kernels (K = D)
# ---------------------------------------------------------------------------

function _cp_reorder_state_kernel!(dst_lam, src_lam, dst_act, src_act, perm, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        p = perm[i]
        dst_lam[i] = src_lam[p]
        dst_act[i] = src_act[p]
    end
    return nothing
end

function _cp_reorder_lambda_kernel!(dst, src, perm, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds dst[i] = src[perm[i]]
    return nothing
end

# Permute a D×D matrix field column-wise through SVector{D} scratch buffers so the
# persistent field keeps its device pointer (CUDA-graph safe) without extra memory.
function _cp_reorder_mat_gather_kernel!(c1, c2, c3, src, perm, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        G = src[perm[i]]
        D = size(G, 1)
        c1[i] = G[:, 1]
        c2[i] = G[:, 2]
        D == 3 && (c3[i] = G[:, 3])
    end
    return nothing
end

function _cp_reorder_mat_scatter_kernel!(dst, c1, c2, c3, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        D = length(eltype(c1))
        dst[i] = D == 2 ? hcat(c1[i], c2[i]) : hcat(c1[i], c2[i], c3[i])
    end
    return nothing
end

reorder_conservative_pressure!(::Nothing, perm, grid_host = nothing, n_active = nothing; p_scratch = nothing) = nothing
function _cp_pack_lam_shift_kernel!(lam_shift, lam, shift_vel, active, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        if active[i] != UInt8(0)
            li = lam[i]
            sv = shift_vel[i]
            lam_shift[i] = SVector{4, Float32}(Float32(li[1]), Float32(li[2]), Float32(sv[1]), Float32(sv[2]))
        else
            lam_shift[i] = zero(SVector{4, Float32})
        end
    end
    return nothing
end

function _cp_pack3d_kernel!(pack3d, lam, p_bulk, shift_vel, pmass, active, m₀::Float32, n::Int32, step, ::Val{AllActive}) where {AllActive}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        act = AllActive || (active[i] != UInt8(0))
        li = act ? lam[i] : zero(SVector{3, Float32})
        pb = p_bulk === nothing ? 0.0f0 : Float32(p_bulk[i])
        sv = shift_vel === nothing ? zero(SVector{3, Float32}) : shift_vel[i]
        mi = pmass === nothing ? m₀ : Float32(pmass[i])
        pack3d[i] = SVector{8, Float32}(
            Float32(li[1]), Float32(li[2]), Float32(li[3]), pb,
            Float32(sv[1]), Float32(sv[2]), Float32(sv[3]), act ? mi : -mi)
    end
    return nothing
end

@inline function _cp_load_pos4(arr::CuDeviceArray{SVector{4, Float32}, N, AS}, j::Integer) where {N, AS}
    V = NTuple{4, VecElement{UInt32}}
    v = unsafe_load(reinterpret(Core.LLVMPtr{V, AS}, pointer(arr)), j, Val(16))
    return (SVector{3, Float32}(
        reinterpret(Float32, v[1].value),
        reinterpret(Float32, v[2].value),
        reinterpret(Float32, v[3].value),
    ), reinterpret(Float32, v[4].value))
end
@inline function _cp_load_pos4(arr::CuDeviceArray{Pos4{3, Float32}, N, AS}, j::Integer) where {N, AS}
    V = NTuple{4, VecElement{UInt32}}
    v = unsafe_load(reinterpret(Core.LLVMPtr{V, AS}, pointer(arr)), j, Val(16))
    return (SVector{3, Float32}(
        reinterpret(Float32, v[1].value),
        reinterpret(Float32, v[2].value),
        reinterpret(Float32, v[3].value),
    ), reinterpret(Float32, v[4].value))
end
@inline function _cp_load_pos4(arr::AbstractVector{Pos4{3, Float32}}, j::Integer)
    p = @inbounds arr[j]
    return (SVector{3, Float32}(p.x, p.y, p.z), p.w)
end
@inline function _cp_load_pos4(arr::AbstractVector{SVector{4, Float32}}, j::Integer)
    p = @inbounds arr[j]
    return (SVector{3, Float32}(p[1], p[2], p[3]), p[4])
end

@inline function _cp_store_pos4!(arr::CuDeviceArray{SVector{4, Float32}, N, AS}, i::Integer,
                                 x::Float32, y::Float32, z::Float32, w::Float32) where {N, AS}
    V = NTuple{4, VecElement{UInt32}}
    packed = (VecElement(reinterpret(UInt32, x)),
              VecElement(reinterpret(UInt32, y)),
              VecElement(reinterpret(UInt32, z)),
              VecElement(reinterpret(UInt32, w)))
    unsafe_store!(reinterpret(Core.LLVMPtr{V, AS}, pointer(arr)), packed, i, Val(16))
    return nothing
end
@inline function _cp_store_pos4!(arr::AbstractVector{SVector{4, Float32}}, i::Integer,
                                 x::Float32, y::Float32, z::Float32, w::Float32)
    @inbounds arr[i] = SVector{4, Float32}(x, y, z, w)
    return nothing
end

function _cp_pack_pos4_kernel!(pos4, Position, pmass, fs_skin, m₀::Float32, n::Int32, step)
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        xi = Position[i]
        mi = pmass === nothing ? m₀ : Float32(pmass[i])
        w = (fs_skin !== nothing && fs_skin[i] != UInt8(0)) ? -mi : mi
        _cp_store_pos4!(pos4, i, Float32(xi[1]), Float32(xi[2]), Float32(xi[3]), w)
    end
    return nothing
end

function reorder_conservative_pressure!(st::ConservativePressureState{D, T}, perm, grid_host = nothing,
                                        n_active = nothing; p_scratch = nothing) where {D, T}
    ws = st.ws
    cap = length(ws.lambda)
    if ws.p_aliases_pos_scratch && p_scratch !== nothing && cap > 0
        ws.p = unsafe_wrap(CuArray, CuPtr{SVector{D, T}}(pointer(p_scratch)), cap; own = false)
    end
    cap <= 0 && return nothing
    # On fluid-only partitioned workspaces (cap < length(perm)), the very first
    # cell-list rebuild converts initial geometry order into [1:n_fluid | n_fluid+1:N]
    # before prepare_conservative_pressure! has run; all fluid arrays are still zero
    # or uniform m₀, and old indices in perm[1:n_fluid] can exceed cap.
    if cap < length(perm) && !ws.partitioned_order_ready
        ws.partitioned_order_ready = true
        if st.cfg.coarse_grid && grid_host isa CellGrid
            _ensure_coarse_workspace!(ws, grid_host)
        end
        if ws.ppe !== nothing && st.cfg.pressure_projection_coarse && grid_host isa CellGrid
            _ensure_coarse_ppe_workspace!(ws.ppe, grid_host)
        end
        return nothing
    end
    n_re = n_active === nothing ? cap : min(cap, Int(n_active))
    n_re <= 0 && return nothing
    n = Int32(n_re)
    blocks = cld(n_re, _CP_VEC_THREADS)
    # Use ONLY ws.Ap and ws.dmat as reorder scratch (never ws.r, ws.p,
    # ws.active_scratch, or ws.fs_skin_next, which may alias cl.Perm/cl.CellIDScratch
    # or gpu.Acceleration during steps). Keep persistent workspace device pointers
    # invariant across rebuilds so captured CUDA step graphs never observe rotated pointers.
    @cuda threads=_CP_VEC_THREADS blocks=blocks _cp_reorder_lambda_kernel!(ws.Ap, ws.lambda, perm, n)
    copyto!(ws.lambda, 1, ws.Ap, 1, n_re)
    u8_tmp = view(reinterpret(UInt8, ws.Ap), 1:n_re)
    @cuda threads=_CP_VEC_THREADS blocks=blocks _cp_reorder_lambda_kernel!(u8_tmp, ws.active, perm, n)
    copyto!(ws.active, 1, u8_tmp, 1, n_re)
    if !isempty(ws.fs_skin)
        @cuda threads=_CP_VEC_THREADS blocks=blocks _cp_reorder_lambda_kernel!(u8_tmp, ws.fs_skin, perm, n)
        copyto!(ws.fs_skin, 1, u8_tmp, 1, n_re)
    end
    t_tmp = view(reinterpret(T, ws.Ap), 1:n_re)
    if !isempty(ws.p_bulk)
        @cuda threads=_CP_VEC_THREADS blocks=blocks _cp_reorder_lambda_kernel!(t_tmp, ws.p_bulk, perm, n)
        copyto!(ws.p_bulk, 1, t_tmp, 1, n_re)
    end
    if !isempty(ws.mu)
        @cuda threads=_CP_VEC_THREADS blocks=blocks _cp_reorder_lambda_kernel!(t_tmp, ws.mu, perm, n)
        copyto!(ws.mu, 1, t_tmp, 1, n_re)
    end
    if !isempty(ws.shift_vel)
        @cuda threads=_CP_VEC_THREADS blocks=blocks _cp_reorder_lambda_kernel!(ws.Ap, ws.shift_vel, perm, n)
        copyto!(ws.shift_vel, 1, ws.Ap, 1, n_re)
    end
    if !isempty(ws.lam_shift)
        @cuda threads=_CP_VEC_THREADS blocks=blocks _cp_pack_lam_shift_kernel!(ws.lam_shift, ws.lambda, ws.shift_vel, ws.active, n)
    end
    if !isempty(ws.vel_grad)
        dmat_f = reinterpret(T, ws.dmat)
        c1 = reinterpret(SVector{D, T}, view(dmat_f, 1:(D * n_re)))
        c2 = D == 3 ? reinterpret(SVector{D, T}, view(dmat_f, (D * n_re + 1):(2 * D * n_re))) : ws.Ap
        c3 = ws.Ap
        @cuda threads=_CP_VEC_THREADS blocks=blocks _cp_reorder_mat_gather_kernel!(
            c1, c2, c3, ws.vel_grad, perm, n)
        @cuda threads=_CP_VEC_THREADS blocks=blocks _cp_reorder_mat_scatter_kernel!(
            ws.vel_grad, c1, c2, c3, n)
    end
    if !isempty(ws.pmass) && ws.pmass_ready
        @cuda threads=_CP_VEC_THREADS blocks=blocks _cp_reorder_lambda_kernel!(t_tmp, ws.pmass, perm, n)
        copyto!(ws.pmass, 1, t_tmp, 1, n_re)
    end
    # Pre-allocate coarse-grid workspace on host outside CUDA graph capture when coarse_grid = true.
    if st.cfg.coarse_grid && grid_host isa CellGrid
        _ensure_coarse_workspace!(ws, grid_host)
    end
    if ws.ppe !== nothing && st.cfg.pressure_projection_coarse && grid_host isa CellGrid
        _ensure_coarse_ppe_workspace!(ws.ppe, grid_host)
    end
    return nothing
end

@inline _cp_wall_directions(data, ::Val{true}) = data.wall_normals
@inline _cp_wall_directions(data, ::Val{false}) = hasproperty(data, :contact_offsets) ? data.contact_offsets : nothing
@inline _cp_boundary_slots(::Nothing) = nothing
@inline _cp_boundary_slots(data) = hasproperty(data, :slots) ? data.slots : nothing

# Variational 1st-order viscous stress tensor, with an optional deviatoric
# strain for SalihBC. Both forms use the adjoint of the corrected gradient.
@inline function _cp_var_tau_from_G(G::SMatrix{D, D, T, L}, Binv::SMatrix{D, D, T, L}, mu_s::T,
                                    ::Val{Deviatoric} = Val(false)) where {D, T, L, Deviatoric}
    strain = G + G'
    if Deviatoric
        # SalihBC separates shear stresses from the acoustic bulk pressure.
        div = zero(T)
        for d in 1:D
            div += G[d, d]
        end
        strain -= ((T(2) / T(D)) * div) * one(G)
    end
    return (mu_s * strain) * Binv'
end
@inline function _cp_var_tau(Jv::SMatrix{D, D, T, L}, Binv::SMatrix{D, D, T, L}, mu_s::T,
                             dev::Val{Deviatoric} = Val(false)) where {D, T, L, Deviatoric}
    return _cp_var_tau_from_G(Jv * Binv, Binv, mu_s, dev)
end
@inline _cp_wall_visc_vel(::Nothing, Velocity, j::Int32) = @inbounds Velocity[j]
@inline function _cp_wall_visc_vel(boundary_data, Velocity, j::Int32)
    @inbounds begin
        slots = boundary_data.slots
        slot = slots === nothing ? j : slots[j]
        return slot == Int32(0) ? Velocity[j] : boundary_data.tangent_velocity[slot]
    end
end
@inline _cp_wall_tang_dv(::Nothing, dv, w::Int32, fluid::Int32) = dv
@inline _cp_wall_pressure_sum(::Any, pf::T, pw::T) where {T} = pf + pw

# Pairwise-symmetric force limiter preserving exact Newton's 3rd law (F_ij = -F_ji)
# and angular momentum without clamping pressure.
@inline function _cp_clamp_pair_force(df_over_d::T, p_pair::T, beta::T, p_shift_lim::T, w_lim::T) where {T}
    lim = beta * (abs(p_pair) + T(2) * p_shift_lim) * w_lim
    return clamp(df_over_d, -lim, lim)
end

@inline function _cp_wall_tang_dv(boundary_data, dv, w::Int32, fluid::Int32)
    hasproperty(boundary_data, :wall_normals) || return dv
    @inbounds begin
        slots = boundary_data.slots
        slot = slots === nothing ? w : slots[w]
        slot == Int32(0) && return dv
        n̂ = wall_friction_normal(boundary_data, slot, fluid)
        return dv - dot(dv, n̂) * n̂
    end
end

# Homogeneous-Neumann pressure corrections have zero normal derivative at solid walls.
# Only complete the normal moment with wall particles; the tangential gradient is
# reconstructed from the fluid part of the support.
@inline function _cp_neumann_wall_moment(boundary_data, w, xij, g, Vw)
    if hasproperty(boundary_data, :wall_normals)
        @inbounds begin
            slots = boundary_data.slots
            slot = slots === nothing ? w : slots[w]
            if slot != Int32(0)
                n = boundary_data.wall_normals[slot]
                if dot(n, n) > zero(Vw)
                    return -(Vw * dot(n, xij) * dot(n, g)) * (n * n')
                end
            end
        end
    end
    return -Vw * (xij * g')
end

# Wall-normal filter: ε (M_w + ε I)^{-1} v projects kinematic shifting vectors
# tangentially to solid walls (at corners, multiple wall normals constrain motion).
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
@inline _cp_periodic_shift_count(::Nothing) = Int32(1)
@inline _cp_periodic_shift_count(::PeriodicBoundary) = Int32(3)
@inline _cp_periodic_shift_count(::PeriodicBox{2}) = Int32(9)
@inline _cp_periodic_shift_count(::PeriodicBox{3}) = Int32(27)
@inline _cp_periodic_shift_count(p::TorusSearch) = torus_image_count(p)

# Periodic queries visit one more cell per side and derive each row from the translated query
# position. Binned cells would miss pairs across a face between rebuilds, and only from one side,
# which breaks momentum conservation. Nonperiodic searches keep the symmetric binned stencil.
const _PositionSearch = Union{TorusSearch, PeriodicBox, PeriodicBoundary}
@inline _cp_stencil_reach(grid, periodicity) = Int32(reach(grid))
@inline _cp_stencil_reach(grid::CellGrid, ::_PositionSearch) = Int32(reach(grid)) + Int32(1)
@inline _cp_row_range(periodicity, grid, starts, c, rowoff, xq, dy, dz, cell_overflow, H) =
    row_range(grid, starts, c, rowoff)
@inline _cp_row_range(::_PositionSearch, grid::CellGrid, starts, c, rowoff, xq, dy, dz, cell_overflow, H) =
    torus_row_range(grid, starts, xq, dy, dz, cell_overflow, H)
@inline _cp_periodic_shift(xi::SVector{D, TP}, H::TP, p::TorusSearch{D, TP}, img::Int32) where {D, TP} =
    torus_image(p, xi, img - Int32(1))

@inline _cp_periodic_shift(xi::SVector{D, TP}, H::TP, ::Nothing, img::Int32) where {D, TP} =
    (img == Int32(1), zero(SVector{D, TP}))

# An image is needed within 2.3 H of a face: the support radius, the part of the outermost cell
# past that face (up to one cell of size H) and the drift allowed before a rebuild.
@inline function _cp_periodic_shift(xi::SVector{D, TP}, H::TP, per::PeriodicBoundary{D}, img::Int32) where {D, TP}
    img == Int32(1) && return (true, zero(SVector{D, TP}))
    ax = per.axis
    lo = TP(per.lower)
    hi = TP(per.upper)
    margin = TP(2.3) * H
    tr = SVector{D, TP}(per.translation)
    if img == Int32(2)
        return xi[ax] - lo <= margin ? (true, -tr) : (false, zero(SVector{D, TP}))
    else
        return hi - xi[ax] <= margin ? (true, tr) : (false, zero(SVector{D, TP}))
    end
end

@inline function _cp_periodic_shift(xi::SVector{2, TP}, H::TP, per::PeriodicBox{2}, img::Int32) where {TP}
    img == Int32(1) && return (true, zero(SVector{2, TP}))
    k = img - Int32(1)
    idx = k >= Int32(5) ? k : k - Int32(1)
    ox = (idx % Int32(3)) - Int32(1)
    oy = (idx ÷ Int32(3)) - Int32(1)
    margin = TP(2.3) * H
    ok_x = ox == Int32(0) || (ox == Int32(1) && xi[1] - TP(per.lower[1]) <= margin) || (ox == Int32(-1) && TP(per.upper[1]) - xi[1] <= margin)
    ok_y = oy == Int32(0) || (oy == Int32(1) && xi[2] - TP(per.lower[2]) <= margin) || (oy == Int32(-1) && TP(per.upper[2]) - xi[2] <= margin)
    (ok_x && ok_y) || return (false, zero(SVector{2, TP}))
    return (true, SVector{2, TP}(TP(ox) * TP(per.lengths[1]), TP(oy) * TP(per.lengths[2])))
end

@inline function _cp_periodic_shift(xi::SVector{3, TP}, H::TP, per::PeriodicBox{3}, img::Int32) where {TP}
    img == Int32(1) && return (true, zero(SVector{3, TP}))
    k = img - Int32(1)
    idx = k >= Int32(14) ? k : k - Int32(1)
    ox = (idx % Int32(3)) - Int32(1)
    rem1 = idx ÷ Int32(3)
    oy = (rem1 % Int32(3)) - Int32(1)
    oz = (rem1 ÷ Int32(3)) - Int32(1)
    margin = TP(2.3) * H
    ok_x = ox == Int32(0) || (ox == Int32(1) && xi[1] - TP(per.lower[1]) <= margin) || (ox == Int32(-1) && TP(per.upper[1]) - xi[1] <= margin)
    ok_y = oy == Int32(0) || (oy == Int32(1) && xi[2] - TP(per.lower[2]) <= margin) || (oy == Int32(-1) && TP(per.upper[2]) - xi[2] <= margin)
    ok_z = oz == Int32(0) || (oz == Int32(1) && xi[3] - TP(per.lower[3]) <= margin) || (oz == Int32(-1) && TP(per.upper[3]) - xi[3] <= margin)
    (ok_x && ok_y && ok_z) || return (false, zero(SVector{3, TP}))
    return (true, SVector{3, TP}(TP(ox) * TP(per.lengths[1]), TP(oy) * TP(per.lengths[2]), TP(oz) * TP(per.lengths[3])))
end

@inline function _cp_sym_min_eigenvalue(B::SVector{3, T}) where {T}
    m = T(0.5) * (B[1] + B[3])
    d = T(0.5) * (B[1] - B[3])
    return m - CUDA.sqrt(d * d + B[2] * B[2])
end

@inline function _cp_sym_min_eigenvalue(B::SVector{6, T}) where {T}
    b11, b12, b13, b22, b23, b33 = B[1], B[2], B[3], B[4], B[5], B[6]
    p1 = b12 * b12 + b13 * b13 + b23 * b23
    if p1 <= T(1e-12)
        return min(b11, min(b22, b33))
    end
    q = (b11 + b22 + b33) / T(3)
    d11 = b11 - q; d22 = b22 - q; d33 = b33 - q
    p2 = d11 * d11 + d22 * d22 + d33 * d33 + T(2) * p1
    p = CUDA.sqrt(p2 / T(6))
    p > zero(T) || return q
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

@inline _cp_sym_b_accum(B::SVector{3, T}, x::SVector{2, T}, g::SVector{2, T}, Vj::T) where {T} =
    SVector{3, T}(
        B[1] - Vj * x[1] * g[1],
        B[2] - T(0.5) * Vj * (x[1] * g[2] + x[2] * g[1]),
        B[3] - Vj * x[2] * g[2],
    )

@inline _cp_sym_b_accum(B::SVector{6, T}, x::SVector{3, T}, g::SVector{3, T}, Vj::T) where {T} =
    SVector{6, T}(
        B[1] - Vj * x[1] * g[1],
        B[2] - T(0.5) * Vj * (x[1] * g[2] + x[2] * g[1]),
        B[3] - T(0.5) * Vj * (x[1] * g[3] + x[3] * g[1]),
        B[4] - Vj * x[2] * g[2],
        B[5] - T(0.5) * Vj * (x[2] * g[3] + x[3] * g[2]),
        B[6] - Vj * x[3] * g[3],
    )

@inline function _cp_sym_j_accum(J::SVector{3, T}, dv::SVector{2, T}, vg::SVector{2, T}) where {T}
    return SVector{3, T}(
        J[1] + dv[1] * vg[1],
        J[2] + dv[1] * vg[2] + dv[2] * vg[1],
        J[3] + dv[2] * vg[2],
    )
end
@inline function _cp_sym_j_accum(J::SVector{6, T}, dv::SVector{3, T}, vg::SVector{3, T}) where {T}
    return SVector{6, T}(
        J[1] + dv[1] * vg[1],
        J[2] + dv[1] * vg[2] + dv[2] * vg[1],
        J[3] + dv[1] * vg[3] + dv[3] * vg[1],
        J[4] + dv[2] * vg[2],
        J[5] + dv[2] * vg[3] + dv[3] * vg[2],
        J[6] + dv[3] * vg[3],
    )
end
@inline _cp_sym_trace_prod(Binv::SMatrix{2, 2, T, 4}, J::SVector{3, T}) where {T} =
    Binv[1, 1] * J[1] + Binv[1, 2] * J[2] + Binv[2, 2] * J[3]
@inline _cp_sym_trace_prod(Binv::SMatrix{3, 3, T, 9}, J::SVector{6, T}) where {T} =
    Binv[1, 1] * J[1] + Binv[1, 2] * J[2] + Binv[1, 3] * J[3] +
    Binv[2, 2] * J[4] + Binv[2, 3] * J[5] + Binv[3, 3] * J[6]

# C1 Hermite ramp over [0.80 H, H] from the nearest outer free-surface skin particle:
# strictly 0 inside d <= 0.80 H (keeping every air-truncated layer on standard symmetric SPH
# without anti-restoring B_i^{-1} inward pull) and C1-continuous across r = H.
@inline function _cp_fs_ramp(min_d2_fs::T, H::T, H²::T) where {T}
    min_d2_fs >= H² && return one(T)
    r_lo = T(0.80) * H
    r_lo2 = r_lo * r_lo
    min_d2_fs <= r_lo2 && return zero(T)
    t = (CUDA.sqrt(min_d2_fs) - r_lo) / (H - r_lo)
    return t * t * (T(3) - T(2) * t)
end

# Use the binned cell CellID[i] for non-periodic / primary-image lookups so neighbor
# stencils stay strictly symmetric between cell-list rebuilds (exact Newton's 3rd law
# F_ij = -F_ji and exact PCG operator symmetry even when particles cross cell faces).
@inline _cp_stencil_cell(::Nothing, i::Int32, img::Int32, grid, xq, inv_s) =
    linear_cell(grid, cell_coords(xq, inv_s))
@inline function _cp_stencil_cell(CellID, i::Int32, img::Int32, grid, xq, inv_s)
    if img == Int32(1)
        cid = @inbounds CellID[i]
        if cid > Int32(1)
            return cid
        end
    end
    return linear_cell(grid, cell_coords(xq, inv_s))
end

# Detect outer free-surface skin particles using both Shepard kernel sum and the
# continuum-invariant minimum eigenvalue of B_i = -∑ V_j (x_ij ⊗ ∇W_ij):
# λ_min(B_i) ≈ 0.50 on flat 2D/3D free surfaces (0.58-0.67 even at 2D/3D dry-wall menisci)
# vs >= 0.70 one layer below and >= 0.82 in disordered interiors.
function _cp_detect_fs_skin_kernel!(fs_skin_out, Position, Density, InvDensity, ParticleType,
                                    CellStart, WallCellStart, CellID, gridarg, cell_overflow, SimKernel,
                                    m₀::T, fs_thresh::T, n_active::Int32, step, periodicity,
                                    ::Val{Partitioned}, ::Val{SphClip}, ::Val{FastMath}) where {T, Partitioned, SphClip, FastMath}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if (!Partitioned && Int32(ParticleType[i]) != Int32(Fluid))
        fs_skin_out[i] = UInt8(0)
        return nothing
    end
    grid = load_grid(gridarg)
    D = length(eltype(Position))
    S = (D * (D + 1)) ÷ 2
    TP = eltype(eltype(Position))
    (; h⁻¹, H, H⁻¹, H²) = SimKernel
    R = _cp_stencil_reach(grid, periodicity)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    use_clip = SphClip && periodicity === nothing && grid isa CellGrid
    s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
    s_clip = use_clip ? cell_size(grid, H) : zero(T)
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    n_img = _cp_periodic_shift_count(periodicity)
    @inbounds begin
        xi = Position[i]
        Vi = m₀ * _cp_inv_rho(InvDensity, Density, i, T)
        w_sum = Vi * Wᵢⱼ(SimKernel, zero(T))
        B_sym = zero(SVector{S, T})
        WallStart = (Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
        for img in Int32(1):n_img
            active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
            active_img || continue
            xq = xi + shift
            c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
            relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? _rel_finite(relᵢ) : false
            for dz in dz_lo:dz_hi
                δ_dz = δ_ov; r_z² = zero(T); ok_dz = rel_ok
                if use_clip && D == 3
                    δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                    r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                    ok_dz && r_z² > H² && continue
                end
                zoff = dz * ny
                for dy in -R:R
                    rowoff = (dy + zoff) * nx
                    dx_lo = Int32(0); dx_hi = Int32(-1)
                    if use_clip
                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    end
                    j = jlo
                    while j <= jhi
                        if j != i && (Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                            xij = SVector{D, T}(xq - Position[j])
                            r2 = dot(xij, xij)
                            if r2 <= H² && r2 > zero(T)
                                d = r2 * _cp_inv_d(r2, Val(FastMath))
                                q = d * h⁻¹
                                Vj = m₀ * _cp_inv_rho(InvDensity, Density, j, T)
                                if has_radial_gradient(SimKernel)
                                    wj, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                    w_sum += Vj * wj
                                    B_sym += _cp_sym_outer(-Vj * rf, xij)
                                else
                                    w_sum += Vj * Wᵢⱼ(SimKernel, q)
                                    B_sym = _cp_sym_b_accum(B_sym, xij, ∇Wᵢⱼ(SimKernel, q, xij, d), Vj)
                                end
                            end
                        end
                        j += Int32(1)
                    end
                    if WallStart !== nothing
                        wlo, whi = use_clip ? clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi) : _cp_row_range(periodicity, grid, WallStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                        widx = wlo
                        while widx <= whi
                            xij = SVector{D, T}(xq - Position[widx])
                            r2 = dot(xij, xij)
                            if r2 <= H² && r2 > zero(T)
                                d = r2 * _cp_inv_d(r2, Val(FastMath))
                                q = d * h⁻¹
                                Vw = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                                if has_radial_gradient(SimKernel)
                                    ww, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                    w_sum += Vw * ww
                                    B_sym += _cp_sym_outer(-Vw * rf, xij)
                                else
                                    w_sum += Vw * Wᵢⱼ(SimKernel, q)
                                    B_sym = _cp_sym_b_accum(B_sym, xij, ∇Wᵢⱼ(SimKernel, q, xij, d), Vw)
                                end
                            end
                            widx += Int32(1)
                        end
                    end
                end
            end
        end
        lmin = _cp_sym_min_eigenvalue(B_sym)
        fs_skin_out[i] = UInt8((w_sum < fs_thresh) || (lmin < T(0.69)))
    end
    return nothing
end

function _cp_rhs_mask_kernel!(lam_out, r_out, mu_out, r_mu_out, p_bulk_out,
                              active, scalars, free_surface_mask,
                              Position, Density, InvDensity, Velocity, Pressure, ParticleType,
                              CellStart, WallCellStart, CellID, boundary_data, gridarg, cell_overflow, SimKernel,
                              m₀::T, c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, fs_thresh::T, bulk_visc::T, p_shift::T, shift_damp::T,
                              n_active::Int32, step, periodicity,
                              ::Val{Partitioned}, ::Val{CheckTypes}, ::Val{ApplyDensity},
                              ::Val{UseBulk}, ::Val{WarmStart}, ::Val{HasDirections}, ::Val{ConsistentWall},
                              ::Val{SphClip}, ::Val{FastMath}, ::Val{ShiftMode},
                              pmass = nothing) where {T, Partitioned, CheckTypes, ApplyDensity, UseBulk, WarmStart, HasDirections, ConsistentWall, SphClip, FastMath, ShiftMode}
    _cp_step_active(step) || return nothing
    i = thread_index()
    if i == Int32(1)
        @inbounds for s in Int32(1):Int32(16)
            scalars[s] = 0.0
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
            end
        end
        return nothing
    end
    grid = load_grid(gridarg)
    TP = eltype(eltype(Position))
    (; h, h⁻¹, H, H⁻¹, H²) = SimKernel
    R = _cp_stencil_reach(grid, periodicity)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    use_clip = SphClip && periodicity === nothing && grid isa CellGrid
    s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
    s_clip = use_clip ? cell_size(grid, H) : zero(T)
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    use_proj_shift = ShiftMode !== :none && ShiftMode !== :kernel_potential
    use_sdamp = use_proj_shift && (shift_damp > zero(T)) && (Velocity !== nothing)
    need_vel = ApplyDensity || UseBulk || use_sdamp
    n_img = _cp_periodic_shift_count(periodicity)
    @inbounds begin
        xi = Position[i]
        mi = _cp_mass(pmass, i, m₀)
        Vi = mi * _cp_inv_rho(InvDensity, Density, i, T)
        V0 = m₀ * ρ₀⁻¹
        pi = _cp_pressure(Pressure, Density, i, c₀, ρ₀, ρ₀⁻¹, p_bg)
        vi = (need_vel || (ShiftMode === :zero_work && Velocity !== nothing)) ? Velocity[i] : zero(SVector{D, T})
        fsph = zero(SVector{D, T})
        gp_diff = zero(SVector{D, T})
        grad_C = zero(SVector{D, T})
        v_diff_sum = zero(SVector{D, T})
        Bi = zero(SMatrix{D, D, T, L})
        Mw_acc = HasDirections ? zero(SMatrix{D, D, T, L}) : nothing
        wall_dir = HasDirections ? nothing : zero(SVector{D, T})
        w_wall_sum = HasDirections ? nothing : zero(T)
        J_raw = (ApplyDensity || UseBulk) ? zero(SMatrix{D, D, T, L}) : nothing
        dri_sph = zero(T)
        w_sum = Vi * Wᵢⱼ(SimKernel, zero(T))
        WallStart = (CheckTypes && Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
        wall_directions = (CheckTypes && HasDirections) ? _cp_wall_directions(boundary_data, Val(ConsistentWall)) : nothing
        slots = (CheckTypes && HasDirections) ? _cp_boundary_slots(boundary_data) : nothing
        min_d2_fs = H²
        has_wall = false
        for img in Int32(1):n_img
            active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
            active_img || continue
            xq = xi + shift
            c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
            relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? _rel_finite(relᵢ) : false
            for dz in dz_lo:dz_hi
                δ_dz = δ_ov
                r_z² = zero(T)
                ok_dz = rel_ok
                if use_clip && D == 3
                    δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                    r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                    if ok_dz && r_z² > H²
                        continue
                    end
                end
                zoff = dz * ny
                for dy in -R:R
                    rowoff = (dy + zoff) * nx
                    dx_lo = Int32(0); dx_hi = Int32(-1)
                    if use_clip
                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    end
                    j = jlo
                    while j <= jhi
                        if j != i && (!CheckTypes || Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                            xij = SVector{D, T}(xq - Position[j])
                        r2 = dot(xij, xij)
                        if r2 <= H² && r2 > zero(T)
                            is_fluid_j = !CheckTypes || Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                            if is_fluid_j && free_surface_mask !== nothing && free_surface_mask[j] != UInt8(0)
                                min_d2_fs = min(min_d2_fs, r2)
                            end
                            inv_d = _cp_inv_d(r2, Val(FastMath))
                            d = r2 * inv_d
                            q = d * h⁻¹
                            mj = is_fluid_j ? _cp_mass(pmass, j, m₀) : m₀
                            Vj = mj * _cp_inv_rho(InvDensity, Density, j, T)
                            pj = _cp_pressure(Pressure, Density, j, c₀, ρ₀, ρ₀⁻¹, p_bg)
                            need_w = (fs_thresh > zero(T)) || !is_fluid_j || use_sdamp
                            if need_w && has_radial_gradient(SimKernel)
                                wj, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                g = rf * xij
                            elseif has_radial_gradient(SimKernel)
                                g = radial_gradient_factor(SimKernel, q, d) * xij
                                wj = zero(T)
                            else
                                g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                wj = need_w ? Wᵢⱼ(SimKernel, q) : zero(T)
                            end
                            p_sph_j = is_fluid_j ? (pi + pj) : _cp_wall_pressure_sum(boundary_data, pi, pj)
                            fsph -= p_sph_j * ((Vi * Vj) * g)
                            gp_diff += (Vj * (pj - pi)) * g
                            if use_proj_shift
                                grad_C += V0 * g
                            end
                            Bi += -Vj * (xij * g')
                            if need_vel
                                vj = Velocity[j]
                                if ApplyDensity
                                    dri_sph += Vj * dot(vi - vj, g)
                                end
                                if ApplyDensity || UseBulk
                                    J_raw += Vj * ((vj - vi) * g')
                                end
                                if use_sdamp
                                    v_diff_sum += (Vj * wj) * (vj - vi)
                                end
                            end
                            if fs_thresh > zero(T) || use_sdamp
                                w_sum += Vj * wj
                            end
                            if !is_fluid_j
                                has_wall = true
                                if HasDirections
                                    slot_j = slots === nothing ? j : slots[j]
                                    direction_j = slot_j == Int32(0) ? zero(xij) : wall_directions[slot_j]
                                    direction_sq = dot(direction_j, direction_j)
                                    if direction_sq > zero(T)
                                        nw = direction_j * _cp_inv_d(direction_sq, Val(FastMath))
                                        Mw_acc += (Vj * wj) * (nw * nw')
                                    elseif ConsistentWall
                                        # A symmetric or dry wall neighborhood may not
                                        # provide a centroid normal. Use the pair direction.
                                        nw = xij * inv_d
                                        Mw_acc += (Vj * wj) * (nw * nw')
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
                    wlo, whi = use_clip ? clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi) : _cp_row_range(periodicity, grid, WallStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    widx = wlo
                    while widx <= whi
                        xij = SVector{D, T}(xq - Position[widx])
                        r2 = dot(xij, xij)
                        if r2 <= H² && r2 > zero(T)
                            has_wall = true
                            inv_d = _cp_inv_d(r2, Val(FastMath))
                            d = r2 * inv_d
                            q = d * h⁻¹
                            Vw = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                            pw = _cp_pressure(Pressure, Density, widx, c₀, ρ₀, ρ₀⁻¹, p_bg)
                            if has_radial_gradient(SimKernel)
                                ww, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                g = rf * xij
                            else
                                g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                ww = Wᵢⱼ(SimKernel, q)
                            end
                            fsph -= _cp_wall_pressure_sum(boundary_data, pi, pw) * ((Vi * Vw) * g)
                            gp_diff += (Vw * (pw - pi)) * g
                            if use_proj_shift
                                grad_C += V0 * g
                            end
                            Bi += -Vw * (xij * g')
                            if need_vel
                                vw = Velocity[widx]
                                if ApplyDensity
                                    dri_sph += Vw * dot(vi - vw, g)
                                end
                                if ApplyDensity || UseBulk
                                    J_raw += Vw * ((vw - vi) * g')
                                end
                                if use_sdamp
                                    v_diff_sum += (Vw * ww) * (vw - vi)
                                end
                            end
                            if fs_thresh > zero(T) || use_sdamp
                                w_sum += Vw * ww
                            end
                            if HasDirections
                                slot_w = slots === nothing ? widx : slots[widx]
                                direction_w = slot_w == Int32(0) ? zero(xij) : wall_directions[slot_w]
                                direction_sq = dot(direction_w, direction_w)
                                if direction_sq > zero(T)
                                    nw = direction_w * _cp_inv_d(direction_sq, Val(FastMath))
                                    Mw_acc += (Vw * ww) * (nw * nw')
                                elseif ConsistentWall
                                    nw = xij * inv_d
                                    Mw_acc += (Vw * ww) * (nw * nw')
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
        end
        s_fs = free_surface_mask === nothing ? one(T) : _cp_fs_ramp(min_d2_fs, H, H²)
        si = zero(T)
        if s_fs > zero(T)
            if fs_thresh <= zero(T)
                si = s_fs
            elseif w_sum > fs_thresh
                t = clamp((w_sum - fs_thresh) / T(0.10), zero(T), one(T))
                si = s_fs * t * t * (T(3) - T(2) * t)
            end
        end
        okB, Binv = si > zero(T) ? _safe_B_inv(Bi) : (false, zero(SMatrix{D, D, T, L}))
        if okB
            F_corr = -Vi * (Binv * gp_diff)
            dF = F_corr - fsph
            wall_scale_mu = one(T)
            Mw = zero(SMatrix{D, D, T, L})
            if has_wall
                Mw = if HasDirections
                    Mw_acc
                else
                    wd2 = dot(wall_dir, wall_dir)
                    if wd2 > zero(T) && w_wall_sum > zero(T)
                        nw = wall_dir * _cp_inv_d(wd2, Val(FastMath))
                        w_wall_sum * (nw * nw')
                    else
                        zero(SMatrix{D, D, T, L})
                    end
                end
                if ApplyDensity
                    tr_Mw = D == 2 ? (Mw[1, 1] + Mw[2, 2]) : (Mw[1, 1] + Mw[2, 2] + Mw[3, 3])
                    wall_scale_mu = T(0.03) / (tr_Mw + T(0.03))
                end
            end
            if use_proj_shift
                F_sh = -(T(2) * p_shift * Vi) * grad_C
                # Note: do NOT combine _wall_normal_filter (⊥ n_w) with :zero_work (⊥ v_i),
                # since n_w and tangential v_i span R^2 at solid walls and would annihilate F_sh!
                if ShiftMode !== :isotropic && ShiftMode !== :zero_work && has_wall
                    F_sh = _wall_normal_filter(Mw, F_sh, T(0.03))
                end
                if ShiftMode === :isobar_tangential
                    gp_corr = -(F_corr / Vi)
                    eps_p = T(0.05) * p_shift * h⁻¹
                    denom_p = dot(gp_corr, gp_corr) + eps_p * eps_p
                    F_sh = F_sh - (dot(F_sh, gp_corr) / denom_p) * gp_corr
                elseif ShiftMode === :zero_work
                    v_ref2 = T(2.5e-3) * (p_shift * ρ₀⁻¹)
                    denom_v = dot(vi, vi) + v_ref2
                    F_sh = F_sh - (dot(F_sh, vi) / denom_v) * vi
                end
                if use_sdamp && w_sum > zero(T)
                    gamma_s = T(2) * shift_damp * CUDA.sqrt(T(2) * p_shift * ρ₀⁻¹) * h⁻¹
                    F_sh = F_sh + (gamma_s * m₀ / w_sum) * v_diff_sum
                end
                dF = dF + F_sh
            end
            active[i] = UInt8(1)
            r_out[i] = si * dF
            if ApplyDensity || UseBulk
                div_corr = zero(T)
                for d_idx in 1:D, k_idx in 1:D
                    div_corr += Binv[d_idx, k_idx] * J_raw[k_idx, d_idx]
                end
                if ApplyDensity
                    r_mu_out[i] = (si * wall_scale_mu) * Vi * (-div_corr - dri_sph)
                end
                if UseBulk
                    p_bulk_out[i] = -(si * bulk_visc * Density[i] * c₀ * h) * div_corr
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
            end
        end
    end
    return nothing
end

@inline _cp_kernel_gradient(SimKernel, q, xij, d) = has_radial_gradient(SimKernel) ?
    radial_gradient_factor(SimKernel, q, d) * xij : ∇Wᵢⱼ(SimKernel, q, xij, d)

# Pass 2: Assemble compact symmetric block diagonal D_i, warm-started momentum residual r_0,
# optional K=1 continuity setup, and (when CoarseGrid=true)
# fused 2-level Galerkin coarse operator A_c = P^T A P + r_c = P^T r_0 in the same traversal!
function _cp_diag_init_kernel!(lam_io, r_io, p_out, dmat_out,
                               mu_io, r_mu_io, p_mu_out, d_mu_out,
                               active, scalars,
                               r_c, dmat_c, off_c, cdims, shifts,
                               Position, Density, InvDensity, ParticleType, CellStart, WallCellStart, CellID, gridarg, cell_overflow,
                               SimKernel, m₀::T, n_active::Int32, step, periodicity,
                               ::Val{Partitioned}, ::Val{CheckTypes}, ::Val{NeumannFS},
                               ::Val{ApplyDensity}, ::Val{WarmStart},
                               ::Val{SphClip}, ::Val{FastMath}, ::Val{TrackRef}, ::Val{CoarseGrid},
                               ::Val{EdgeWeight}, pmass = nothing) where {T, Partitioned, CheckTypes, NeumannFS, ApplyDensity, WarmStart, SphClip, FastMath, TrackRef, CoarseGrid, EdgeWeight}
    _cp_step_active(step) || return nothing
    i = thread_index()
    D = length(eltype(Position))
    L = D * D
    S = (D * (D + 1)) ÷ 2
    rz_local = 0.0
    rz_mu_local = 0.0
    rz_ref_local = 0.0
    rz_mu_ref_local = 0.0
    if i <= n_active
        @inbounds if active[i] == UInt8(0)
            dmat_out[i] = zero(SVector{S, T})
            p_out[i] = zero(SVector{D, T})
            if WarmStart
                lam_io[i] = zero(SVector{D, T})
            end
            if ApplyDensity
                d_mu_out[i] = zero(T)
                p_mu_out[i] = zero(T)
                if WarmStart
                    mu_io[i] = zero(T)
                end
            end
        else
            grid = load_grid(gridarg)
            TP = eltype(eltype(Position))
            (; h⁻¹, H, H⁻¹, H²) = SimKernel
            R = _cp_stencil_reach(grid, periodicity)
            nx = grid.dims[1]
            ny = D == 3 ? grid.dims[2] : Int32(1)
            dz_lo = D == 3 ? -R : Int32(0)
            dz_hi = D == 3 ? R : Int32(0)
            inv_s = bin_scale(grid, TP(H⁻¹))
            use_clip = SphClip && periodicity === nothing && grid isa CellGrid
            s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
            s_clip = use_clip ? cell_size(grid, H) : zero(T)
            δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
            n_img = _cp_periodic_shift_count(periodicity)
            @inbounds begin
                xi = Position[i]
                mi = _cp_mass(pmass, i, m₀)
                Vi = mi * _cp_inv_rho(InvDensity, Density, i, T)
                Vi_m0 = Vi * m₀
                Di = zero(SMatrix{D, D, T, L})
                off_lam = zero(SVector{D, T})
                D_sc = zero(T)
                off_mu = zero(T)
                c0 = CoarseGrid ? _cp_stencil_cell(CellID, i, Int32(1), grid, xi, inv_s) : Int32(0)
                cci = CoarseGrid ? _cp_coarse_coords(grid, c0, shifts, cdims) : nothing
                Ci = CoarseGrid ? _cp_coarse_lin(cci, cdims) : Int32(0)
                Dc_loc = CoarseGrid ? zero(SVector{S, T}) : nothing
                WallStart = (CheckTypes && Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
                for img in Int32(1):n_img
                    active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
                    active_img || continue
                    xq = xi + shift
                    c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
                    relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
                    rel_ok = use_clip ? _rel_finite(relᵢ) : false
                    for dz in dz_lo:dz_hi
                        δ_dz = δ_ov
                        r_z² = zero(T)
                        ok_dz = rel_ok
                        if use_clip && D == 3
                            δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                            r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                            if ok_dz && r_z² > H²
                                continue
                            end
                        end
                        zoff = dz * ny
                        for dy in -R:R
                            rowoff = (dy + zoff) * nx
                            dx_lo = Int32(0); dx_hi = Int32(-1)
                            if use_clip
                                dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                                dx_lo > dx_hi && continue
                                jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                            else
                                jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                            end
                            j = jlo
                            while j <= jhi
                                if j != i && (!CheckTypes || Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                                    is_fluid_j = !CheckTypes || Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                                    act_j = is_fluid_j && active[j] != UInt8(0)
                                    include_j = !NeumannFS || !is_fluid_j || act_j
                                    if include_j
                                        xij = SVector{D, T}(xq - Position[j])
                                        r2 = dot(xij, xij)
                                        if r2 <= H² && r2 > zero(T)
                                            inv_d = _cp_inv_d(r2, Val(FastMath))
                                            d = r2 * inv_d
                                            q = d * h⁻¹
                                            inv_ρj = _cp_inv_rho(InvDensity, Density, j, T)
                                            mj = is_fluid_j ? _cp_mass(pmass, j, m₀) : m₀
                                            Vj = mj * inv_ρj
                                            ViVj = Vi * Vj
                                            cij, wij = _cp_gl_c_and_w(SimKernel, q, xij, d, inv_d, ViVj, Val(EdgeWeight))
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
                                            if CoarseGrid
                                                if act_j
                                                    cj = _cp_stencil_cell(CellID, j, Int32(1), grid, Position[j], inv_s)
                                                    slot = _cp_coarse_slot(cci, _cp_coarse_coords(grid, cj, shifts, cdims))
                                                    if slot != Int32(0) # Cj == Ci intra-cell skip
                                                        blk = _cp_sym_outer(cij, xij)
                                                        Dc_loc += blk
                                                        lin_slot = Ci + (slot - Int32(1)) * Int32(size(off_c, 1))
                                                        _cp_atomic_add_svec!(off_c, lin_slot, blk)
                                                    end
                                                else
                                                    Dc_loc += _cp_sym_outer(cij, xij)
                                                end
                                            end
                                        end
                                    end
                                end
                            j += Int32(1)
                        end
                        if WallStart !== nothing
                            wlo, whi = use_clip ? clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi) : _cp_row_range(periodicity, grid, WallStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                            widx = wlo
                            while widx <= whi
                                xij = SVector{D, T}(xq - Position[widx])
                                r2 = dot(xij, xij)
                                if r2 <= H² && r2 > zero(T)
                                    inv_d = _cp_inv_d(r2, Val(FastMath))
                                    d = r2 * inv_d
                                    q = d * h⁻¹
                                    cij = _cp_gl_c(SimKernel, q, xij, d, inv_d, Vi_m0 * _cp_inv_rho(InvDensity, Density, widx, T), Val(EdgeWeight))
                                    Di += cij * (xij * xij')
                                    if CoarseGrid
                                        Dc_loc += _cp_sym_outer(cij, xij)
                                    end
                                end
                                widx += Int32(1)
                            end
                        end
                    end
                end
                end
                okD, Dreg, Dinv = _reg_sym_inv(Di)
                if okD
                    r_target = r_io[i]
                    ri = if WarmStart
                        r_new = r_target - (_sym_mul(Dreg, lam_io[i]) - off_lam)
                        r_io[i] = r_new
                        r_new
                    else
                        r_target
                    end
                    if CoarseGrid
                        _cp_atomic_add_svec!(r_c, Ci, ri)
                        if !iszero(Dc_loc)
                            _cp_atomic_add_svec!(dmat_c, Ci, Dc_loc)
                        end
                    end
                    zi = _sym_mul(Dinv, ri)
                    dmat_out[i] = Dreg
                    p_out[i] = zi
                    rz_local = Float64(dot(ri, zi))
                    if TrackRef
                        rz_ref_local = WarmStart ? Float64(dot(r_target, _sym_mul(Dinv, r_target))) : rz_local
                    end
                    if ApplyDensity
                        if D_sc > zero(T)
                            reg_sc = T === Float32 ? T(1e-5) : T(1e-7)
                            d_sc_reg = D_sc * (one(T) + reg_sc)
                            inv_d_sc = one(T) / d_sc_reg
                            r_mu_target = r_mu_io[i]
                            r_mi = if WarmStart
                                rm_new = r_mu_target - (d_sc_reg * mu_io[i] - off_mu)
                                r_mu_io[i] = rm_new
                                rm_new
                            else
                                r_mu_target
                            end
                            z_mi = r_mi * inv_d_sc
                            d_mu_out[i] = d_sc_reg
                            p_mu_out[i] = z_mi
                            rz_mu_local = Float64(r_mi * z_mi)
                            if TrackRef
                                rz_mu_ref_local = WarmStart ? Float64(r_mu_target * r_mu_target * inv_d_sc) : rz_mu_local
                            end
                        else
                            d_mu_out[i] = zero(T)
                            p_mu_out[i] = zero(T)
                            if WarmStart
                                mu_io[i] = zero(T)
                            end
                        end
                    end
                else
                    active[i] = UInt8(0)
                    dmat_out[i] = zero(SVector{S, T})
                    p_out[i] = zero(SVector{D, T})
                    if WarmStart
                        lam_io[i] = zero(SVector{D, T})
                    end
                    if ApplyDensity
                        d_mu_out[i] = zero(T)
                        p_mu_out[i] = zero(T)
                        if WarmStart
                            mu_io[i] = zero(T)
                        end
                    end
                end
            end
        end
    end
    if TrackRef
        if ApplyDensity
            _block_atomic_add4_f64!(scalars, Int32(1), rz_local, Int32(13), rz_ref_local,
                                     Int32(7), rz_mu_local, Int32(14), rz_mu_ref_local)
        else
            _block_atomic_add2_f64!(scalars, Int32(1), rz_local, Int32(13), rz_ref_local)
        end
    else
        if ApplyDensity
            _block_atomic_add2_f64!(scalars, Int32(1), rz_local, Int32(7), rz_mu_local)
        else
            _block_atomic_add_f64!(scalars, Int32(1), rz_local)
        end
    end
    return nothing
end

@inline _cp_sym_b_from_mat(B::SMatrix{2, 2, T, 4}) where {T} =
    SVector{3, T}(B[1, 1], T(0.5) * (B[1, 2] + B[2, 1]), B[2, 2])
@inline _cp_sym_b_from_mat(B::SMatrix{3, 3, T, 9}) where {T} =
    SVector{6, T}(B[1, 1], T(0.5) * (B[1, 2] + B[2, 1]), T(0.5) * (B[1, 3] + B[3, 1]),
                  B[2, 2], T(0.5) * (B[2, 3] + B[3, 2]), B[3, 3])
@inline _cp_sym_to_mat(m::SVector{3, T}) where {T} =
    SMatrix{2, 2, T, 4}(m[1], m[2], m[2], m[3])
@inline _cp_sym_to_mat(m::SVector{6, T}) where {T} =
    SMatrix{3, 3, T, 9}(m[1], m[2], m[3], m[2], m[4], m[5], m[3], m[5], m[6])

# Startup one-shot initialization of ws.active (and ws.fs_skin when free_surface_threshold > 0)
# before entering the CUDA-graph time-stepping loop so every subsequent step runs the
# single-pass fused RHS + DiagInit + VelFilter + FS-skin update kernel.
function _cp_init_active_kernel!(active_out, fs_skin_in, Position, Density, InvDensity, ParticleType,
                                 CellStart, WallCellStart, CellID, gridarg, SimKernel,
                                 m₀::T, fs_thresh::T, n_active::Int32, periodicity,
                                 ::Val{Partitioned}, ::Val{SphClip}, ::Val{FastMath}) where {T, Partitioned, SphClip, FastMath}
    i = thread_index()
    i > n_active && return nothing
    D = length(eltype(Position))
    L = D * D
    @inbounds if (!Partitioned && Int32(ParticleType[i]) != Int32(Fluid)) ||
                 (fs_skin_in !== nothing && fs_skin_in[i] != UInt8(0))
        active_out[i] = UInt8(0)
        return nothing
    end
    grid = load_grid(gridarg)
    TP = eltype(eltype(Position))
    (; h⁻¹, H, H⁻¹, H²) = SimKernel
    R = _cp_stencil_reach(grid, periodicity)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    use_clip = SphClip && periodicity === nothing && grid isa CellGrid
    s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
    s_clip = use_clip ? cell_size(grid, H) : zero(T)
    n_img = _cp_periodic_shift_count(periodicity)
    @inbounds begin
        xi = Position[i]
        Vi = m₀ * _cp_inv_rho(InvDensity, Density, i, T)
        Bi = zero(SMatrix{D, D, T, L})
        w_sum = fs_thresh > zero(T) ? (Vi * Wᵢⱼ(SimKernel, zero(T))) : zero(T)
        min_d2_fs = H²
        WallStart = (Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
        for img in Int32(1):n_img
            active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
            active_img || continue
            xq = xi + shift
            c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
            relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? _rel_finite(relᵢ) : false
            for dz in dz_lo:dz_hi
                r_z² = zero(T); ok_dz = rel_ok
                if use_clip && D == 3
                    r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, zero(T), dz)
                    ok_dz && r_z² > H² && continue
                end
                zoff = dz * ny
                for dy in -R:R
                    rowoff = (dy + zoff) * nx
                    dx_lo = Int32(0); dx_hi = Int32(-1)
                    if use_clip
                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, zero(T), dy, r_z², ok_dz)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, nothing, H)
                    end
                    j = jlo
                    while j <= jhi
                        if j != i && (Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                            xij = SVector{D, T}(xq - Position[j])
                            r2 = dot(xij, xij)
                            if r2 <= H² && r2 > zero(T)
                                is_fluid_j = Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                                if is_fluid_j && fs_skin_in !== nothing && fs_skin_in[j] != UInt8(0)
                                    min_d2_fs = min(min_d2_fs, r2)
                                end
                                inv_d = _cp_inv_d(r2, Val(FastMath))
                                d = r2 * inv_d
                                q = d * h⁻¹
                                Vj = m₀ * _cp_inv_rho(InvDensity, Density, j, T)
                                if fs_thresh > zero(T) && has_radial_gradient(SimKernel)
                                    wj, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                    g = rf * xij
                                    w_sum += Vj * wj
                                elseif has_radial_gradient(SimKernel)
                                    g = radial_gradient_factor(SimKernel, q, d) * xij
                                else
                                    g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                    fs_thresh > zero(T) && (w_sum += Vj * Wᵢⱼ(SimKernel, q))
                                end
                                Bi += -Vj * (xij * g')
                            end
                        end
                        j += Int32(1)
                    end
                    if WallStart !== nothing
                        wlo, whi = use_clip ? clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi) : _cp_row_range(periodicity, grid, WallStart, c, rowoff, xq, dy, dz, nothing, H)
                        widx = wlo
                        while widx <= whi
                            xij = SVector{D, T}(xq - Position[widx])
                            r2 = dot(xij, xij)
                            if r2 <= H² && r2 > zero(T)
                                inv_d = _cp_inv_d(r2, Val(FastMath))
                                d = r2 * inv_d
                                q = d * h⁻¹
                                Vw = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                                if fs_thresh > zero(T) && has_radial_gradient(SimKernel)
                                    ww, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                    g = rf * xij
                                    w_sum += Vw * ww
                                elseif has_radial_gradient(SimKernel)
                                    g = radial_gradient_factor(SimKernel, q, d) * xij
                                else
                                    g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                    fs_thresh > zero(T) && (w_sum += Vw * Wᵢⱼ(SimKernel, q))
                                end
                                Bi += -Vw * (xij * g')
                            end
                            widx += Int32(1)
                        end
                    end
                end
            end
        end
        s_fs = fs_skin_in === nothing ? one(T) : _cp_fs_ramp(min_d2_fs, H, H²)
        si = zero(T)
        if s_fs > zero(T)
            if fs_thresh <= zero(T)
                si = s_fs
            elseif w_sum > fs_thresh
                t = clamp((w_sum - fs_thresh) / T(0.10), zero(T), one(T))
                si = s_fs * t * t * (T(3) - T(2) * t)
            end
        end
        okB, _ = si > zero(T) ? _safe_B_inv(Bi) : (false, zero(SMatrix{D, D, T, L}))
        active_out[i] = okB ? UInt8(1) : UInt8(0)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Closed-domain volume constraint
# ---------------------------------------------------------------------------

# Σ m/ρ per block. Overwriting the partials keeps repeated launches within one
# iteration (RK4 stages, rebuild derivatives) and graph replays correct.
function _cp_volume_partial_kernel!(partials, pmass, Density, InvDensity, ParticleType, m₀::T,
                                    n_active::Int32, step, ::Val{Partitioned}) where {T, Partitioned}
    _cp_step_active(step) || return nothing
    i = thread_index()
    volume = 0.0
    @inbounds if i <= n_active && (Partitioned || Int32(ParticleType[i]) == Int32(Fluid))
        volume = Float64(_cp_mass(pmass, i, m₀) * _cp_inv_rho(InvDensity, Density, i, T))
    end
    total = block_reduce(SVector(volume), +)
    threadIdx().x == Int32(1) && (@inbounds partials[blockIdx().x] = total[1])
    return nothing
end

function _cp_volume_rate_kernel!(rate_out::AbstractVector{T}, partials, nblocks::Int32,
                                 inv_reference::Float64, gain::Float64, step) where {T}
    _cp_step_active(step) || return nothing
    b = threadIdx().x
    volume = 0.0
    @inbounds while b <= nblocks
        volume += partials[b]
        b += blockDim().x
    end
    total = block_reduce(SVector(volume), +)
    threadIdx().x == Int32(1) && (@inbounds rate_out[1] = T(gain * (total[1] * inv_reference - 1.0)))
    return nothing
end

function _cp_apply_volume_rate_kernel!(dρdtI, volume_rate, ParticleType, n_active::Int32, step,
                                       ::Val{Partitioned}) where {Partitioned}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if Partitioned || Int32(ParticleType[i]) == Int32(Fluid)
        dρdtI[i] += volume_rate[1]
    end
    return nothing
end

"""
Measure the fluid volume of the evaluated state and return the device buffer holding the
uniform density rate that restores the initial volume, or `nothing` when disabled.
"""
function launch_closed_volume_rate!(state::ConservativePressureState{D, T}, Density, InvDensity, ParticleType,
                                    SimKernel, SimConstants, n_active::Int32, partitioned::Val, pmass, step) where {D, T}
    (; cfg, ws) = state
    (cfg.volume_conservation > zero(T) && ws.volume_reference > 0.0) || return nothing
    nblocks = cld(Int(n_active), _CP_VEC_THREADS)
    gain = Float64(cfg.volume_conservation) * Float64(SimConstants.ρ₀) * Float64(SimConstants.c₀) / Float64(SimKernel.h)
    @cuda threads=_CP_VEC_THREADS blocks=nblocks _cp_volume_partial_kernel!(
        ws.volume_partials, pmass, Density, InvDensity, ParticleType, T(SimConstants.m₀), n_active, step, partitioned)
    @cuda threads=_CP_VEC_THREADS blocks=1 _cp_volume_rate_kernel!(
        ws.volume_rate, ws.volume_partials, Int32(nblocks), inv(ws.volume_reference), gain, step)
    return ws.volume_rate
end

function _cp_equal_volume_mass_kernel!(pmass, pmass_half, Density, ParticleType, V₀::T, n_active::Int32, ::Val{Partitioned}) where {T, Partitioned}
    i = thread_index()
    i > n_active && return nothing
    @inbounds if Partitioned || Int32(ParticleType[i]) == Int32(Fluid)
        pmass[i] = pmass_half[i] = Density[i] * V₀
    end
    return nothing
end

"""
Give the fluid particles of a sorted initial state equal volumes `m₀ / ρ₀`, i.e. masses `ρᵢ m₀ / ρ₀`.
"""
function equalize_particle_volumes!(ws::ConservativePressureWorkspace{D, T}, Density, ParticleType, m₀::T, ρ₀::T,
                                    n_active::Int32, partitioned::Val) where {D, T}
    @cuda threads=_CP_VEC_THREADS blocks=cld(Int(n_active), _CP_VEC_THREADS) _cp_equal_volume_mass_kernel!(
        ws.pmass, ws.pmass_half, Density, ParticleType, m₀ / ρ₀, n_active, partitioned)
    return nothing
end

prepare_conservative_pressure!(::Nothing, args...; kwargs...) = nothing
function prepare_conservative_pressure!(state::ConservativePressureState{D, T}, Position, Density, ParticleType,
                                        CellStart, WallCellStart, grid, SimKernel, SimConstants, n_fluid;
                                        InvDensity = nothing, CellID = nothing,
                                        Velocity = nothing, boundary_data = nothing,
                                        spherical_row_clip::Val = Val(false), periodicity = nothing) where {D, T}
    (; cfg, ws) = state
    partitioned = WallCellStart !== nothing && n_fluid !== nothing
    n_active = Int32(partitioned ? n_fluid : length(Position))
    n_active <= Int32(0) && return nothing
    part_val = Val(partitioned)
    m₀ = T(SimConstants.m₀)
    c₀ = T(SimConstants.c₀)
    ρ₀ = T(SimConstants.ρ₀)
    ρ₀⁻¹ = inv(ρ₀)
    blocks = cld(Int(n_active), _CP_THREADS)
    use_vmas = _cp_uses_var_mass(cfg) && !isempty(ws.pmass)
    if use_vmas && !ws.pmass_ready
        fill!(ws.pmass, m₀)
        fill!(ws.pmass_half, m₀)
        ws.pmass_ready = true
    end
    use_vmas && cfg.uniform_initial_volume && equalize_particle_volumes!(ws, Density, ParticleType, m₀, ρ₀, n_active, part_val)
    fm = (T === Float32)
    fm_val = Val(fm)
    use_self_fs = (cfg.free_surface_threshold > zero(T) || cfg.auto_domain) && !isempty(ws.fs_skin)
    if use_self_fs
        @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_detect_fs_skin_kernel!(
            ws.fs_skin, Position, Density, InvDensity, ParticleType,
            CellStart, WallCellStart, CellID, grid, nothing, SimKernel,
            m₀, cfg.free_surface_threshold, n_active, nothing, periodicity,
            part_val, spherical_row_clip, fm_val)
    end
    if cfg.auto_domain
        has_fs = use_self_fs && maximum(view(ws.fs_skin, 1:Int(n_active))) > UInt8(0)
        new_fs_thr = has_fs ? cfg.free_surface_threshold : zero(T)
        new_vol = has_fs ? zero(T) : one(T)
        new_s_coeff = (!has_fs && cfg.auto_shifting) ? T(0.001) : cfg.shifting_pressure_coeff
        new_s_flow = (!has_fs && cfg.auto_shifting) ? T(12.0) : cfg.shifting_flow_coeff
        state.cfg = ConservativePressure{T}(
            cfg.iterations, cfg.omega, new_fs_thr, cfg.max_correction_ratio,
            cfg.apply_to_density, cfg.bulk_viscosity, cfg.tolerance,
            cfg.predictor_iterations, cfg.solve_every, cfg.mu_iterations,
            cfg.coarse_grid, cfg.mixed_precision, cfg.regularization,
            cfg.regularization_radius, cfg.regularization_damping, cfg.edge_weight,
            cfg.shifting_pressure, cfg.shifting_mode, cfg.shifting_damping,
            cfg.pressure_projection, cfg.pressure_projection_every,
            cfg.pressure_projection_iterations, cfg.pressure_projection_coarse,
            cfg.pressure_projection_screen, cfg.conservative_viscosity,
            cfg.salih_consistent_operators, cfg.velocity_filter,
            new_s_coeff, new_s_flow, new_vol, cfg.uniform_initial_volume,
            false, false)
        cfg = state.cfg
        use_self_fs = cfg.free_surface_threshold > zero(T) && !isempty(ws.fs_skin)
    end
    if cfg.volume_conservation > zero(T) && !isempty(ws.volume_partials)
        nblocks = cld(Int(n_active), _CP_VEC_THREADS)
        @cuda threads=_CP_VEC_THREADS blocks=nblocks _cp_volume_partial_kernel!(
            ws.volume_partials, use_vmas ? ws.pmass : nothing, Density, InvDensity, ParticleType,
            m₀, n_active, nothing, part_val)
        ws.volume_reference = sum(Array(view(ws.volume_partials, 1:nblocks)))
    end
    fs_in = use_self_fs ? ws.fs_skin : nothing
    @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_init_active_kernel!(
        ws.active, fs_in, Position, Density, InvDensity, ParticleType,
        CellStart, WallCellStart, CellID, grid, SimKernel,
        m₀, cfg.free_surface_threshold, n_active, periodicity,
        part_val, spherical_row_clip, fm_val)
    !isempty(ws.p_bulk) && fill!(ws.p_bulk, zero(T))
    fill!(ws.lambda, zero(SVector{D, T}))
    if _cp_uses_advect_shift(cfg) && !isempty(ws.shift_vel)
        p_shift = cfg.shifting_pressure + cfg.shifting_pressure_coeff * ρ₀ * (c₀ * c₀)
        alpha_tv = T(2) * p_shift * ρ₀⁻¹ / (c₀ * c₀)
        consistent_wall = Val(cfg.salih_consistent_operators && hasproperty(boundary_data, :wall_normals))
        @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_compute_shift_vel_kernel!(
            ws.shift_vel, fs_in, ws.pmass,
            Position, Density, InvDensity, ParticleType,
            CellStart, WallCellStart, CellID, boundary_data, grid, nothing, SimKernel,
            m₀, c₀, ρ₀, ρ₀⁻¹, T(SimConstants.dx), alpha_tv,
            n_active, nothing, periodicity, part_val, spherical_row_clip, fm_val, consistent_wall, Val(use_vmas),
            Velocity, cfg.shifting_flow_coeff)
        if !isempty(ws.lam_shift)
            vec_blocks = cld(Int(n_active), _CP_VEC_THREADS)
            @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_pack_lam_shift_kernel!(ws.lam_shift, ws.lambda, ws.shift_vel, ws.active, n_active)
        end
    end
    ws.fused_ready = true
    return nothing
end

# Single-pass fused setup kernel collapsing up to 4 neighbor passes into 1:
#   1. Outer free-surface skin detection (fs_skin_out from w_sum & B_sym)
#   2. RHS assembly (F_corr - F_SPH, wall-normal filter, shifting, bulk pressure update)
#   3. Block-PCG diagonal D_i, inverse D_i^{-1}, warm-start residual r_0 = r_target - A * lam_0
#   4. Compact 1st-order velocity gradient G_c for the 4th-order high-pass velocity filter
# Reads active_in (fixed across this fused pass, SpMV, and apply_delta for exact SPD A = A^T
# and exact Newton's 3rd law F_ij = -F_ji), writes zero-lag Stokes p_bulk_out directly, and
# stages active_out / fs_skin_out committed after apply_delta via _cp_commit_fused_state_kernel!
# (pointer-invariant for CUDA graphs).
@inline function _cp_load_state(vel_rho, ::Nothing, Density, InvDensity, Pressure, j::Int32,
                                c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, ::Bool, ::Val{NeedRho} = Val(false)) where {T, NeedRho}
    @inbounds begin
        ρ = NeedRho ? Density[j] : zero(T)
        inv_ρ = _cp_inv_rho(InvDensity, Density, j, T)
        p = _cp_pressure(Pressure, Density, j, c₀, ρ₀, ρ₀⁻¹, p_bg)
        return nothing, inv_ρ, p, ρ
    end
end
@inline function _cp_load_state(vel_rho, Velocity, Density, InvDensity, Pressure, j::Int32,
                                c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, need_vel::Bool, ::Val{NeedRho} = Val(false)) where {T, NeedRho}
    @inbounds if vel_rho isa AbstractVector{VelRhoP{2, Float32}}
        vr = load_vel_rho(vel_rho, j)
        ρ = T(vr.rho)
        inv_ρ = inv(ρ)
        p = T(vr.p)
        return vr.vel, inv_ρ, p, ρ
    elseif vel_rho !== nothing
        vr = load_vel_rho(vel_rho, j)
        ρ = T(vr.rho)
        inv_ρ = InvDensity === nothing ? inv(ρ) : InvDensity[j]
        p = Pressure === nothing ? EquationOfStateGamma7(ρ, c₀, ρ₀, ρ₀⁻¹, p_bg) : Pressure[j]
        return vr.vel, inv_ρ, p, ρ
    else
        v = need_vel ? Velocity[j] : zero(eltype(Velocity))
        ρ = NeedRho ? Density[j] : zero(T)
        inv_ρ = _cp_inv_rho(InvDensity, Density, j, T)
        p = _cp_pressure(Pressure, Density, j, c₀, ρ₀, ρ₀⁻¹, p_bg)
        return v, inv_ρ, p, ρ
    end
end

function _cp_fused_rhs_diag_kernel!(lam_io, r_out, p_out, dmat_out,
                                    vel_grad_out, p_bulk_out,
                                    active_in, active_out, fs_skin_in, fs_skin_out, scalars,
                                    Position, Density, InvDensity, Velocity, Pressure, ParticleType,
                                    CellStart, WallCellStart, WallRowMask, vel_rho, CellID, boundary_data, gridarg, cell_overflow, SimKernel,
                                    m₀::T, c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, fs_thresh::T, bulk_visc::T,
                                    p_shift::T, shift_damp::T, r_g_inv::T,
                                    n_active::Int32, step, periodicity,
                                    ::Val{Partitioned}, ::Val{UseBulk}, ::Val{UseVelFilter}, ::Val{SelfFS},
                                    ::Val{HasDirections}, ::Val{ConsistentWall}, ::Val{SphClip}, ::Val{FastMath},
                                    ::Val{TrackRef}, ::Val{EdgeWeight}, ::Val{ShiftMode},
                                    pmass = nothing, shift_vel_out = nothing,
                                    alpha_tv::T = zero(T), flow_coeff::T = zero(T), dx_shift::T = zero(T),
                                    ::Val{AdvectShift} = Val(false),
                                    density_gradient_out = nothing,
                                    ::Val{ScaledP} = Val(false),
                                    fluid_wall_normals_out = nothing,
                                    pos4 = nothing,
                                    row_masks = nothing) where {T, Partitioned, UseBulk, UseVelFilter, SelfFS, HasDirections, ConsistentWall, SphClip, FastMath, TrackRef, EdgeWeight, ShiftMode, AdvectShift, ScaledP}
    _cp_step_active(step) || return nothing
    i = thread_index()
    if i == Int32(1)
        @inbounds for s in Int32(1):Int32(16)
            scalars[s] = 0.0
        end
    end
    D = length(eltype(Position))
    L = D * D
    S = (D * (D + 1)) ÷ 2
    rz_local = 0.0
    rz_ref_local = 0.0
    if i <= n_active
        @inbounds begin
            skip_type = !Partitioned && Int32(ParticleType[i]) != Int32(Fluid)
            if skip_type
                active_out[i] = UInt8(0)
                r_out[i] = zero(SVector{D, T})
                p_out[i] = zero(SVector{D, T})
                dmat_out[i] = zero(SVector{S, T})
                lam_io[i] = zero(SVector{D, T})
                UseBulk && (p_bulk_out[i] = zero(T))
                UseVelFilter && (vel_grad_out[i] = zero(SMatrix{D, D, T, L}))
                SelfFS && (fs_skin_out[i] = UInt8(0))
                AdvectShift && (shift_vel_out[i] = zero(SVector{D, T}))
                density_gradient_out === nothing || (density_gradient_out[i] = zero(SVector{D, T}))
            else
                act_i = active_in[i] != UInt8(0)
                grid = load_grid(gridarg)
                TP = eltype(eltype(Position))
                if pos4 !== nothing
                    xi_p4, wi_p4 = _cp_load_pos4(pos4, i)
                    xi = SVector{D, TP}(xi_p4)
                    mi = pmass === nothing ? m₀ : abs(T(wi_p4))
                    is_skin_i = fs_skin_in !== nothing && wi_p4 < 0.0f0
                else
                    xi = Position[i]
                    mi = _cp_mass(pmass, i, m₀)
                    is_skin_i = fs_skin_in !== nothing && fs_skin_in[i] != UInt8(0)
                end
                ext_fs_i = !SelfFS && is_skin_i
                skin_i = SelfFS && is_skin_i
                (; h, h⁻¹, H, H⁻¹, H²) = SimKernel
                R = _cp_stencil_reach(grid, periodicity)
                nx = grid.dims[1]
                ny = D == 3 ? grid.dims[2] : Int32(1)
                dz_lo = D == 3 ? -R : Int32(0)
                dz_hi = D == 3 ? R : Int32(0)
                inv_s = bin_scale(grid, TP(H⁻¹))
                use_clip = SphClip && periodicity === nothing && grid isa CellGrid
                s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
                s_clip = use_clip ? cell_size(grid, H) : zero(T)
                δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
                use_proj_shift = ShiftMode !== :none && ShiftMode !== :kernel_potential
                need_grad_c = use_proj_shift || AdvectShift
                use_sdamp = use_proj_shift && (shift_damp > zero(T)) && (Velocity !== nothing)
                need_flow_vel = AdvectShift && (flow_coeff > zero(T)) && (Velocity !== nothing)
                need_vel = UseBulk || use_sdamp || UseVelFilter || need_flow_vel
                n_img = _cp_periodic_shift_count(periodicity)
                Vi = mi * _cp_inv_rho(InvDensity, Density, i, T)
                WallStart = (Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing

                if !act_i
                    r_out[i] = zero(SVector{D, T})
                    p_out[i] = zero(SVector{D, T})
                    dmat_out[i] = zero(SVector{S, T})
                    lam_io[i] = zero(SVector{D, T})
                    UseBulk && (p_bulk_out[i] = zero(T))
                    density_gradient_out === nothing || (density_gradient_out[i] = zero(SVector{D, T}))
                    UseVelFilter && (vel_grad_out[i] = zero(SMatrix{D, D, T, L}))
                    AdvectShift && (shift_vel_out[i] = zero(SVector{D, T}))
                    if ext_fs_i
                        active_out[i] = UInt8(0)
                    else
                        # Lightweight geometric check to update fs_skin_out and re-admit newly submerged particles.
                        Bi = zero(SVector{S, T})
                        grho_inact = density_gradient_out === nothing ? nothing : zero(SVector{D, T})
                        ρi_inact = density_gradient_out === nothing ? zero(T) : Density[i]
                        fwn_inact = fluid_wall_normals_out === nothing ? nothing : zero(SVector{D, T})
                        need_w_inact = SelfFS || (fs_thresh > zero(T))
                        w_sum = need_w_inact ? (Vi * Wᵢⱼ(SimKernel, zero(T))) : zero(T)
                        min_d2_fs = H²
                        row_stride_in = Int32(2) * R + Int32(1)
                        for img in Int32(1):n_img
                            active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
                            active_img || continue
                            xq = xi + shift
                            c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
                            relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
                            rel_ok = use_clip ? _rel_finite(relᵢ) : false
                            for dz in dz_lo:dz_hi
                                dz_base_in = (dz - dz_lo) * row_stride_in
                                δ_dz = δ_ov; r_z² = zero(T); ok_dz = rel_ok
                                if use_clip && D == 3
                                    δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                                    r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                                    if ok_dz && r_z² > H²
                                        if row_masks !== nothing
                                            for dy_z in -R:R
                                                row_masks[i, dz_base_in + (dy_z + R) + Int32(1)] = (Int32(0), UInt32(0))
                                            end
                                        end
                                        continue
                                    end
                                end
                                zoff = dz * ny
                                for dy in -R:R
                                    row_idx_in = dz_base_in + (dy + R) + Int32(1)
                                    rowoff = (dy + zoff) * nx
                                    if use_clip
                                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                                        if dx_lo > dx_hi
                                            row_masks !== nothing && (row_masks[i, row_idx_in] = (Int32(0), UInt32(0)))
                                            continue
                                        end
                                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                                    else
                                        jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                                    end
                                    rm_lo_in = Int32(0); rm_bits_in = UInt32(0); rm_ovf_in = false
                                    j = jlo
                                    while j <= jhi
                                        if j != i && (Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                                            if pos4 !== nothing
                                                xj_p4, wj_p4 = _cp_load_pos4(pos4, j)
                                                xij = SVector{D, T}(xq - SVector{D, TP}(xj_p4))
                                            else
                                                xij = SVector{D, T}(xq - Position[j])
                                                wj_p4 = 0.0f0
                                            end
                                            r2 = dot(xij, xij)
                                            if r2 <= H² && r2 > zero(T)
                                                is_fluid_j = Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                                                if row_masks !== nothing && is_fluid_j && !rm_ovf_in
                                                    if rm_lo_in == Int32(0)
                                                        rm_lo_in = j
                                                        rm_bits_in = UInt32(1)
                                                    else
                                                        rm_off_in = j - rm_lo_in
                                                        if rm_off_in < Int32(32)
                                                            rm_bits_in |= UInt32(1) << rm_off_in
                                                        else
                                                            rm_ovf_in = true
                                                        end
                                                    end
                                                end
                                                if is_fluid_j && fs_skin_in !== nothing &&
                                                   (pos4 !== nothing ? (wj_p4 < 0.0f0) : (fs_skin_in[j] != UInt8(0)))
                                                    min_d2_fs = min(min_d2_fs, r2)
                                                end
                                                inv_d = _cp_inv_d(r2, Val(FastMath))
                                                d = r2 * inv_d
                                                q = d * h⁻¹
                                                mj_in = is_fluid_j ? (pos4 !== nothing ? (pmass === nothing ? m₀ : abs(T(wj_p4))) : _cp_mass(pmass, j, m₀)) : m₀
                                                Vj = mj_in * _cp_inv_rho(InvDensity, Density, j, T)
                                                if need_w_inact && has_radial_gradient(SimKernel)
                                                    wj, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                                    w_sum += Vj * wj
                                                    Bi += _cp_sym_outer(-Vj * rf, xij)
                                                    if density_gradient_out !== nothing
                                                        grho_inact += ((Density[j] - ρi_inact) * (Vj * rf)) * xij
                                                    end
                                                elseif has_radial_gradient(SimKernel)
                                                    rf = radial_gradient_factor(SimKernel, q, d)
                                                    Bi += _cp_sym_outer(-Vj * rf, xij)
                                                    if density_gradient_out !== nothing
                                                        grho_inact += ((Density[j] - ρi_inact) * (Vj * rf)) * xij
                                                    end
                                                else
                                                    g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                                    need_w_inact && (w_sum += Vj * Wᵢⱼ(SimKernel, q))
                                                    Bi = _cp_sym_b_accum(Bi, xij, g, Vj)
                                                    if density_gradient_out !== nothing
                                                        grho_inact += (Vj * (Density[j] - ρi_inact)) * g
                                                    end
                                                end
                                            end
                                        end
                                        j += Int32(1)
                                    end
                                    if row_masks !== nothing
                                        row_masks[i, row_idx_in] = rm_ovf_in ? (-jlo, UInt32(jhi)) : (rm_lo_in, rm_bits_in)
                                    end
                                end
                            end
                        end
                        if density_gradient_out !== nothing
                            density_gradient_out[i] = _sym_solve_renorm(Bi, grho_inact)
                        end
                        if WallStart !== nothing
                            need_ww_inact = need_w_inact || (fluid_wall_normals_out !== nothing)
                            if WallRowMask !== nothing && periodicity === nothing
                                c = _cp_stencil_cell(CellID, i, Int32(1), grid, xi, inv_s)
                                wmask = WallRowMask[c]
                                if wmask != zero(wmask)
                                    relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xi, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
                                    rel_ok = use_clip ? _rel_finite(relᵢ) : false
                                    while wmask != zero(wmask)
                                        bit = Int32(trailing_zeros(wmask))
                                        wmask &= wmask - one(wmask)
                                        row = wall_mask_row(grid, bit)
                                        wlo, whi = if use_clip
                                            δ_row = (D == 3 && cell_overflow !== nothing) ? load_slab_overflow(cell_overflow, lzᵢ + row.dz, T, Val(false)) : δ_ov
                                            r_z², ok_dz = D == 3 ? sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_row, row.dz) : (zero(T), rel_ok)
                                            (ok_dz && r_z² > H²) && continue
                                            dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_row, row.dy, r_z², ok_dz)
                                            dx_lo > dx_hi && continue
                                            clipped_row_range(WallStart, c + row.off, dx_lo, dx_hi)
                                        else
                                            row_range(grid, WallStart, c, row.off)
                                        end
                                        widx = wlo
                                        while widx <= whi
                                            xij = SVector{D, T}(xi - Position[widx])
                                            r2 = dot(xij, xij)
                                            if r2 <= H² && r2 > zero(T)
                                                inv_d = _cp_inv_d(r2, Val(FastMath))
                                                d = r2 * inv_d
                                                q = d * h⁻¹
                                                Vw = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                                                if need_ww_inact && has_radial_gradient(SimKernel)
                                                    ww, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                                    need_w_inact && (w_sum += Vw * ww)
                                                    fluid_wall_normals_out !== nothing && (fwn_inact += ww * xij)
                                                    Bi += _cp_sym_outer(-Vw * rf, xij)
                                                elseif has_radial_gradient(SimKernel)
                                                    rf = radial_gradient_factor(SimKernel, q, d)
                                                    Bi += _cp_sym_outer(-Vw * rf, xij)
                                                else
                                                    g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                                    if need_ww_inact
                                                        ww = Wᵢⱼ(SimKernel, q)
                                                        need_w_inact && (w_sum += Vw * ww)
                                                        fluid_wall_normals_out !== nothing && (fwn_inact += ww * xij)
                                                    end
                                                    Bi = _cp_sym_b_accum(Bi, xij, g, Vw)
                                                end
                                            end
                                            widx += Int32(1)
                                        end
                                    end
                                    if fluid_wall_normals_out !== nothing
                                        fwn2 = dot(fwn_inact, fwn_inact)
                                        fluid_wall_normals_out[i] = fwn2 > zero(T) ? fwn_inact * CUDA.rsqrt(fwn2) : zero(fwn_inact)
                                    end
                                end
                            else
                                for img in Int32(1):n_img
                                    active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
                                    active_img || continue
                                    xq = xi + shift
                                    c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
                                    relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
                                    rel_ok = use_clip ? _rel_finite(relᵢ) : false
                                    for dz in dz_lo:dz_hi
                                        δ_dz = δ_ov; r_z² = zero(T); ok_dz = rel_ok
                                        if use_clip && D == 3
                                            δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                                            r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                                            ok_dz && r_z² > H² && continue
                                        end
                                        zoff = dz * ny
                                        for dy in -R:R
                                            rowoff = (dy + zoff) * nx
                                            wlo, whi = if use_clip
                                                dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                                                dx_lo > dx_hi && continue
                                                clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi)
                                            else
                                                _cp_row_range(periodicity, grid, WallStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                                            end
                                            widx = wlo
                                            while widx <= whi
                                                xij = SVector{D, T}(xq - Position[widx])
                                                r2 = dot(xij, xij)
                                                if r2 <= H² && r2 > zero(T)
                                                    inv_d = _cp_inv_d(r2, Val(FastMath))
                                                    d = r2 * inv_d
                                                    q = d * h⁻¹
                                                    Vw = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                                                    if need_ww_inact && has_radial_gradient(SimKernel)
                                                        ww, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                                        need_w_inact && (w_sum += Vw * ww)
                                                        fluid_wall_normals_out !== nothing && (fwn_inact += ww * xij)
                                                        Bi += _cp_sym_outer(-Vw * rf, xij)
                                                    elseif has_radial_gradient(SimKernel)
                                                        rf = radial_gradient_factor(SimKernel, q, d)
                                                        Bi += _cp_sym_outer(-Vw * rf, xij)
                                                    else
                                                        g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                                        if need_ww_inact
                                                            ww = Wᵢⱼ(SimKernel, q)
                                                            need_w_inact && (w_sum += Vw * ww)
                                                            fluid_wall_normals_out !== nothing && (fwn_inact += ww * xij)
                                                        end
                                                        Bi = _cp_sym_b_accum(Bi, xij, g, Vw)
                                                    end
                                                end
                                                widx += Int32(1)
                                            end
                                        end
                                    end
                                end
                                if fluid_wall_normals_out !== nothing
                                    fwn2 = dot(fwn_inact, fwn_inact)
                                    fluid_wall_normals_out[i] = fwn2 > zero(T) ? fwn_inact * CUDA.rsqrt(fwn2) : zero(fwn_inact)
                                end
                            end
                        end
                        if SelfFS
                            is_skin = (w_sum < fs_thresh) || (_cp_sym_min_eigenvalue(Bi) < T(0.69))
                            fs_skin_out[i] = is_skin ? UInt8(1) : UInt8(0)
                        end
                        s_fs = fs_skin_in === nothing ? one(T) : _cp_fs_ramp(min_d2_fs, H, H²)
                        si = zero(T)
                        if s_fs > zero(T) && !skin_i
                            if fs_thresh <= zero(T)
                                si = s_fs
                            elseif w_sum > fs_thresh
                                t = clamp((w_sum - fs_thresh) / T(0.10), zero(T), one(T))
                                si = s_fs * t * t * (T(3) - T(2) * t)
                            end
                        end
                        okB, _ = si > zero(T) ? _safe_B_inv(_cp_sym_to_mat(Bi)) : (false, zero(SMatrix{D, D, T, L}))
                        active_out[i] = okB ? UInt8(1) : UInt8(0)
                    end
                else
                    Vi_m0 = Vi * m₀
                    V0 = m₀ * ρ₀⁻¹
                    vi_s, _, pi, ρi = _cp_load_state(vel_rho, Velocity, Density, InvDensity, Pressure, i, c₀, ρ₀, ρ₀⁻¹, p_bg, need_vel || (ShiftMode === :zero_work && Velocity !== nothing), Val(density_gradient_out !== nothing))
                    vi = vi_s
                    fsph = zero(SVector{D, T})
                    gp_diff = zero(SVector{D, T})
                    grho_diff = density_gradient_out !== nothing ? zero(SVector{D, T}) : nothing
                    grad_C = zero(SVector{D, T})
                    v_diff_sum = zero(SVector{D, T})
                    u_rel_num = zero(T)
                    u_rel_den = zero(T)
                    Di = zero(SVector{S, T})
                    off_lam = zero(SVector{D, T})
                    Bi = zero(SVector{S, T})
                    J_sym = UseBulk ? zero(SVector{S, T}) : nothing
                    Bi_c = UseVelFilter ? zero(SVector{S, T}) : nothing
                    Jv_c = UseVelFilter ? zero(SMatrix{D, D, T, L}) : nothing
                    use_adv_rep = AdvectShift && (dx_shift > zero(T))
                    inv_W_dx = use_adv_rep ? inv(Wᵢⱼ(SimKernel, dx_shift * h⁻¹)) : zero(T)
                    need_w_all = SelfFS || (fs_thresh > zero(T)) || use_sdamp || need_flow_vel || use_adv_rep
                    w_sum = need_w_all ? (Vi * Wᵢⱼ(SimKernel, zero(T))) : zero(T)
                    min_d2_fs = H²
                    has_wall = false
                    # When Partitioned == true, Pass 1 scans CellStart (Fluid-only) with zero wall
                    # accumulators live in registers; Pass 2 scans WallStart gated by WallRowMask.
                    Mw_acc = (HasDirections && !Partitioned) ? zero(SVector{S, T}) : nothing
                    wall_dir = (!HasDirections && !Partitioned) ? zero(SVector{D, T}) : nothing
                    w_wall_sum = (!HasDirections && !Partitioned) ? zero(T) : nothing

                    row_stride = Int32(2) * R + Int32(1)
                    for img in Int32(1):n_img
                        active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
                        active_img || continue
                        xq = xi + shift
                        c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
                        relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
                        rel_ok = use_clip ? _rel_finite(relᵢ) : false
                        for dz in dz_lo:dz_hi
                            dz_base = (dz - dz_lo) * row_stride
                            δ_dz = δ_ov; r_z² = zero(T); ok_dz = rel_ok
                            if use_clip && D == 3
                                δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                                r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                                if ok_dz && r_z² > H²
                                    if row_masks !== nothing
                                        for dy_z in -R:R
                                            row_masks[i, dz_base + (dy_z + R) + Int32(1)] = (Int32(0), UInt32(0))
                                        end
                                    end
                                    continue
                                end
                            end
                            zoff = dz * ny
                            for dy in -R:R
                                row_idx = dz_base + (dy + R) + Int32(1)
                                rowoff = (dy + zoff) * nx
                                if use_clip
                                    dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                                    if dx_lo > dx_hi
                                        row_masks !== nothing && (row_masks[i, row_idx] = (Int32(0), UInt32(0)))
                                        continue
                                    end
                                    jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                                else
                                    jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                                end
                                rm_lo = Int32(0)
                                rm_bits = UInt32(0)
                                rm_ovf = false
                                j = jlo
                                while j <= jhi
                                    if j != i && (Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                                        if pos4 !== nothing
                                            xj_p4, wj_p4 = _cp_load_pos4(pos4, j)
                                            xij = SVector{D, T}(xq - SVector{D, TP}(xj_p4))
                                        else
                                            xij = SVector{D, T}(xq - Position[j])
                                            wj_p4 = 0.0f0
                                        end
                                        r2 = dot(xij, xij)
                                        if r2 <= H² && r2 > zero(T)
                                            is_fluid_j = Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                                            act_j = is_fluid_j && active_in[j] != UInt8(0)
                                            if is_fluid_j && fs_skin_in !== nothing &&
                                               (pos4 !== nothing ? (wj_p4 < 0.0f0) : (fs_skin_in[j] != UInt8(0)))
                                                min_d2_fs = min(min_d2_fs, r2)
                                            end
                                            inv_d = _cp_inv_d(r2, Val(FastMath))
                                            d = r2 * inv_d
                                            q = d * h⁻¹
                                            vj_s, inv_ρj, pj, ρj = _cp_load_state(vel_rho, Velocity, Density, InvDensity, Pressure, j, c₀, ρ₀, ρ₀⁻¹, p_bg, need_vel, Val(density_gradient_out !== nothing))
                                            mj = is_fluid_j ? (pos4 !== nothing ? (pmass === nothing ? m₀ : abs(T(wj_p4))) : _cp_mass(pmass, j, m₀)) : m₀
                                            Vj = mj * inv_ρj
                                            need_w = need_w_all || !is_fluid_j
                                            rf = zero(T)
                                            if need_w && has_radial_gradient(SimKernel)
                                                wj, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                                g = rf * xij
                                            elseif has_radial_gradient(SimKernel)
                                                rf = radial_gradient_factor(SimKernel, q, d)
                                                g = rf * xij
                                                wj = zero(T)
                                            else
                                                g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                                wj = need_w ? Wᵢⱼ(SimKernel, q) : zero(T)
                                            end
                                            p_sph_j = is_fluid_j ? (pi + pj) : _cp_wall_pressure_sum(boundary_data, pi, pj)
                                            Vj_g = Vj * g
                                            fsph -= p_sph_j * Vj_g
                                            gp_diff += (pj - pi) * Vj_g
                                            if density_gradient_out !== nothing
                                                grho_diff += (ρj - ρi) * Vj_g
                                            end
                                            if need_grad_c
                                                if use_adv_rep
                                                    wr_j = wj * inv_W_dx
                                                    wr_j2 = wr_j * wr_j
                                                    grad_C += (V0 * (one(T) + T(0.2) * (wr_j2 * wr_j2))) * g
                                                else
                                                    grad_C += V0 * g
                                                end
                                            end
                                            if has_radial_gradient(SimKernel)
                                                Bi += _cp_sym_outer(-Vj * rf, xij)
                                            else
                                                Bi = _cp_sym_b_accum(Bi, xij, g, Vj)
                                            end
                                            if need_vel
                                                vj = vj_s
                                                if UseBulk
                                                    J_sym = _cp_sym_j_accum(J_sym, vj - vi, Vj_g)
                                                end
                                                if use_sdamp
                                                    v_diff_sum += (Vj * wj) * (vj - vi)
                                                end
                                                if need_flow_vel
                                                    dv_fl = vi - vj
                                                    vw_j = Vj * wj
                                                    u_rel_num += vw_j * dot(dv_fl, dv_fl)
                                                    u_rel_den += vw_j
                                                end
                                                if UseVelFilter
                                                    u_g = d * r_g_inv
                                                    if u_g < one(T)
                                                        w_g = one(T) - u_g
                                                        w_g2 = w_g * w_g
                                                        gc = w_g2 * g
                                                        vj_f = is_fluid_j ? vj : _cp_wall_visc_vel(boundary_data, Velocity, j)
                                                        if has_radial_gradient(SimKernel)
                                                            Bi_c += _cp_sym_outer(-Vj * w_g2 * rf, xij)
                                                        else
                                                            Bi_c = _cp_sym_b_accum(Bi_c, xij, gc, Vj)
                                                        end
                                                        Jv_c += Vj * ((vj_f - vi) * gc')
                                                    end
                                                end
                                            end
                                            if need_w_all
                                                w_sum += Vj * wj
                                            end
                                            if !is_fluid_j
                                                has_wall = true
                                                if HasDirections
                                                    wall_directions = _cp_wall_directions(boundary_data, Val(ConsistentWall))
                                                    slots = _cp_boundary_slots(boundary_data)
                                                    slot_j = slots === nothing ? j : slots[j]
                                                    direction_j = slot_j == Int32(0) ? zero(xij) : wall_directions[slot_j]
                                                    direction_sq = dot(direction_j, direction_j)
                                                    if direction_sq > zero(T)
                                                        nw = direction_j * _cp_inv_d(direction_sq, Val(FastMath))
                                                        Mw_acc += _cp_sym_outer(Vj * wj, nw)
                                                    elseif ConsistentWall
                                                        nw = xij * inv_d
                                                        Mw_acc += _cp_sym_outer(Vj * wj, nw)
                                                    end
                                                else
                                                    wall_dir += Vj * g
                                                    w_wall_sum += Vj * wj
                                                end
                                            end
                                            # Record all fluid neighbors (0 < r² <= H²) so both _cp_spmv_kernel!
                                            # (which has p[j]==0 for inactive j under ScaledP) and
                                            # partitioned_fluid_interaction_kernel! can reuse row_masks.
                                            if row_masks !== nothing && is_fluid_j && !rm_ovf
                                                if rm_lo == Int32(0)
                                                    rm_lo = j
                                                    rm_bits = UInt32(1)
                                                else
                                                    rm_off = j - rm_lo
                                                    if rm_off < Int32(32)
                                                        rm_bits |= UInt32(1) << rm_off
                                                    else
                                                        rm_ovf = true
                                                    end
                                                end
                                            end
                                            # Fused diag_init (NeumannFS = true: include active fluid + all walls)
                                            if !is_fluid_j || act_j
                                                ViVj = Vi * Vj
                                                cij = if EdgeWeight === :kernel && has_radial_gradient(SimKernel)
                                                    ViVj * abs(rf) * inv_d
                                                else
                                                    _cp_gl_c(SimKernel, q, xij, d, inv_d, ViVj, Val(EdgeWeight))
                                                end
                                                Di += _cp_sym_outer(cij, xij)
                                                if act_j
                                                    off_lam += (cij * dot(xij, lam_io[j])) * xij
                                                end
                                            end
                                        end
                                    end
                                    j += Int32(1)
                                end
                                if row_masks !== nothing
                                    row_masks[i, row_idx] = rm_ovf ? (-jlo, UInt32(jhi)) : (rm_lo, rm_bits)
                                end
                            end
                        end
                    end

                    if density_gradient_out !== nothing
                        # Only fluid pairs are summed so far (Partitioned): exact renormalized ∇ρ.
                        density_gradient_out[i] = _sym_solve_renorm(Bi, grho_diff)
                    end

                    # Pass 2 (Partitioned WallStart): skipped in 1 instruction when WallRowMask[c] == 0.
                    Mw_acc_p2 = HasDirections ? (Partitioned ? zero(SVector{S, T}) : Mw_acc) : nothing
                    wall_dir_p2 = !HasDirections ? (Partitioned ? zero(SVector{D, T}) : wall_dir) : nothing
                    w_wall_sum_p2 = !HasDirections ? (Partitioned ? zero(T) : w_wall_sum) : nothing
                    if WallStart !== nothing
                        wall_directions = HasDirections ? _cp_wall_directions(boundary_data, Val(ConsistentWall)) : nothing
                        slots = HasDirections ? _cp_boundary_slots(boundary_data) : nothing
                        fwn_act = fluid_wall_normals_out === nothing ? nothing : zero(SVector{D, T})
                        if WallRowMask !== nothing && periodicity === nothing
                            c = _cp_stencil_cell(CellID, i, Int32(1), grid, xi, inv_s)
                            wmask = WallRowMask[c]
                            if wmask != zero(wmask)
                                relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xi, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
                                rel_ok = use_clip ? _rel_finite(relᵢ) : false
                                while wmask != zero(wmask)
                                    bit = Int32(trailing_zeros(wmask))
                                    wmask &= wmask - one(wmask)
                                    row = wall_mask_row(grid, bit)
                                    wlo, whi = if use_clip
                                        δ_row = (D == 3 && cell_overflow !== nothing) ? load_slab_overflow(cell_overflow, lzᵢ + row.dz, T, Val(false)) : δ_ov
                                        r_z², ok_dz = D == 3 ? sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_row, row.dz) : (zero(T), rel_ok)
                                        (ok_dz && r_z² > H²) && continue
                                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_row, row.dy, r_z², ok_dz)
                                        dx_lo > dx_hi && continue
                                        clipped_row_range(WallStart, c + row.off, dx_lo, dx_hi)
                                    else
                                        row_range(grid, WallStart, c, row.off)
                                    end
                                    widx = wlo
                                    while widx <= whi
                                        xij = SVector{D, T}(xi - Position[widx])
                                        r2 = dot(xij, xij)
                                        if r2 <= H² && r2 > zero(T)
                                            has_wall = true
                                            inv_d = _cp_inv_d(r2, Val(FastMath))
                                            d = r2 * inv_d
                                            q = d * h⁻¹
                                            vw_s, inv_ρw, pw = _cp_load_state(vel_rho, Velocity, Density, InvDensity, Pressure, widx, c₀, ρ₀, ρ₀⁻¹, p_bg, UseBulk || use_sdamp || need_flow_vel)
                                            Vw = m₀ * inv_ρw
                                            rf = zero(T)
                                            if has_radial_gradient(SimKernel)
                                                ww, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                                g = rf * xij
                                            else
                                                g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                                ww = Wᵢⱼ(SimKernel, q)
                                            end
                                            fluid_wall_normals_out !== nothing && (fwn_act += ww * xij)
                                            Vw_g = Vw * g
                                            fsph -= _cp_wall_pressure_sum(boundary_data, pi, pw) * Vw_g
                                            gp_diff += (pw - pi) * Vw_g
                                            if need_grad_c
                                                if use_adv_rep
                                                    wr_w = ww * inv_W_dx
                                                    wr_w2 = wr_w * wr_w
                                                    grad_C += (V0 * (one(T) + T(0.2) * (wr_w2 * wr_w2))) * g
                                                else
                                                    grad_C += V0 * g
                                                end
                                            end
                                            if has_radial_gradient(SimKernel)
                                                Bi += _cp_sym_outer(-Vw * rf, xij)
                                            else
                                                Bi = _cp_sym_b_accum(Bi, xij, g, Vw)
                                            end
                                            if need_vel
                                                if UseBulk
                                                    J_sym = _cp_sym_j_accum(J_sym, vw_s - vi, Vw_g)
                                                end
                                                if use_sdamp
                                                    v_diff_sum += (Vw * ww) * (vw_s - vi)
                                                end
                                                if need_flow_vel
                                                    dv_wl = vi - vw_s
                                                    vw_w = Vw * ww
                                                    u_rel_num += vw_w * dot(dv_wl, dv_wl)
                                                    u_rel_den += vw_w
                                                end
                                                if UseVelFilter
                                                    u_g = d * r_g_inv
                                                    if u_g < one(T)
                                                        w_g = one(T) - u_g
                                                        w_g2 = w_g * w_g
                                                        gc = w_g2 * g
                                                        vw_f = _cp_wall_visc_vel(boundary_data, Velocity, widx)
                                                        if has_radial_gradient(SimKernel)
                                                            Bi_c += _cp_sym_outer(-Vw * w_g2 * rf, xij)
                                                        else
                                                            Bi_c = _cp_sym_b_accum(Bi_c, xij, gc, Vw)
                                                        end
                                                        Jv_c += Vw * ((vw_f - vi) * gc')
                                                    end
                                                end
                                            end
                                            if need_w_all
                                                w_sum += Vw * ww
                                            end
                                            if HasDirections
                                                slot_w = slots === nothing ? widx : slots[widx]
                                                direction_w = slot_w == Int32(0) ? zero(xij) : wall_directions[slot_w]
                                                direction_sq = dot(direction_w, direction_w)
                                                if direction_sq > zero(T)
                                                    nw = direction_w * _cp_inv_d(direction_sq, Val(FastMath))
                                                    Mw_acc_p2 += _cp_sym_outer(Vw * ww, nw)
                                                elseif ConsistentWall
                                                    nw = xij * inv_d
                                                    Mw_acc_p2 += _cp_sym_outer(Vw * ww, nw)
                                                end
                                            else
                                                wall_dir_p2 += Vw * g
                                                w_wall_sum_p2 += Vw * ww
                                            end
                                            cij = if EdgeWeight === :kernel && has_radial_gradient(SimKernel)
                                                (Vi_m0 * inv_ρw) * abs(rf) * inv_d
                                            else
                                                _cp_gl_c(SimKernel, q, xij, d, inv_d, Vi_m0 * inv_ρw, Val(EdgeWeight))
                                            end
                                            Di += _cp_sym_outer(cij, xij)
                                        end
                                        widx += Int32(1)
                                    end
                                end
                                if fluid_wall_normals_out !== nothing
                                    fwn2 = dot(fwn_act, fwn_act)
                                    fluid_wall_normals_out[i] = fwn2 > zero(T) ? fwn_act * CUDA.rsqrt(fwn2) : zero(fwn_act)
                                end
                            end
                        else
                            for img in Int32(1):n_img
                                active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
                                active_img || continue
                                xq = xi + shift
                                c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
                                relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
                                rel_ok = use_clip ? _rel_finite(relᵢ) : false
                                for dz in dz_lo:dz_hi
                                    δ_dz = δ_ov; r_z² = zero(T); ok_dz = rel_ok
                                    if use_clip && D == 3
                                        δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                                        r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                                        ok_dz && r_z² > H² && continue
                                    end
                                    zoff = dz * ny
                                    for dy in -R:R
                                        rowoff = (dy + zoff) * nx
                                        wlo, whi = if use_clip
                                            dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                                            dx_lo > dx_hi && continue
                                            clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi)
                                        else
                                            _cp_row_range(periodicity, grid, WallStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                                        end
                                        widx = wlo
                                        while widx <= whi
                                            xij = SVector{D, T}(xq - Position[widx])
                                            r2 = dot(xij, xij)
                                            if r2 <= H² && r2 > zero(T)
                                                has_wall = true
                                                inv_d = _cp_inv_d(r2, Val(FastMath))
                                                d = r2 * inv_d
                                                q = d * h⁻¹
                                                vw_s, inv_ρw, pw = _cp_load_state(vel_rho, Velocity, Density, InvDensity, Pressure, widx, c₀, ρ₀, ρ₀⁻¹, p_bg, UseBulk || use_sdamp || need_flow_vel)
                                                Vw = m₀ * inv_ρw
                                                rf = zero(T)
                                                if has_radial_gradient(SimKernel)
                                                    ww, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                                    g = rf * xij
                                                else
                                                    g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                                    ww = Wᵢⱼ(SimKernel, q)
                                                end
                                                fluid_wall_normals_out !== nothing && (fwn_act += ww * xij)
                                                Vw_g = Vw * g
                                                fsph -= _cp_wall_pressure_sum(boundary_data, pi, pw) * Vw_g
                                                gp_diff += (pw - pi) * Vw_g
                                                if need_grad_c
                                                    if use_adv_rep
                                                        wr_w = ww * inv_W_dx
                                                        wr_w2 = wr_w * wr_w
                                                        grad_C += (V0 * (one(T) + T(0.2) * (wr_w2 * wr_w2))) * g
                                                    else
                                                        grad_C += V0 * g
                                                    end
                                                end
                                                if has_radial_gradient(SimKernel)
                                                    Bi += _cp_sym_outer(-Vw * rf, xij)
                                                else
                                                    Bi = _cp_sym_b_accum(Bi, xij, g, Vw)
                                                end
                                                if need_vel
                                                    if UseBulk
                                                        J_sym = _cp_sym_j_accum(J_sym, vw_s - vi, Vw_g)
                                                    end
                                                    if use_sdamp
                                                        v_diff_sum += (Vw * ww) * (vw_s - vi)
                                                    end
                                                    if need_flow_vel
                                                        dv_wl = vi - vw_s
                                                        vw_w = Vw * ww
                                                        u_rel_num += vw_w * dot(dv_wl, dv_wl)
                                                        u_rel_den += vw_w
                                                    end
                                                    if UseVelFilter
                                                        u_g = d * r_g_inv
                                                        if u_g < one(T)
                                                            w_g = one(T) - u_g
                                                            w_g2 = w_g * w_g
                                                            gc = w_g2 * g
                                                            vw_f = _cp_wall_visc_vel(boundary_data, Velocity, widx)
                                                            if has_radial_gradient(SimKernel)
                                                                Bi_c += _cp_sym_outer(-Vw * w_g2 * rf, xij)
                                                            else
                                                                Bi_c = _cp_sym_b_accum(Bi_c, xij, gc, Vw)
                                                            end
                                                            Jv_c += Vw * ((vw_f - vi) * gc')
                                                        end
                                                    end
                                                end
                                                if need_w_all
                                                    w_sum += Vw * ww
                                                end
                                                if HasDirections
                                                    slot_w = slots === nothing ? widx : slots[widx]
                                                    direction_w = slot_w == Int32(0) ? zero(xij) : wall_directions[slot_w]
                                                    direction_sq = dot(direction_w, direction_w)
                                                    if direction_sq > zero(T)
                                                        nw = direction_w * _cp_inv_d(direction_sq, Val(FastMath))
                                                        Mw_acc_p2 += _cp_sym_outer(Vw * ww, nw)
                                                    elseif ConsistentWall
                                                        nw = xij * inv_d
                                                        Mw_acc_p2 += _cp_sym_outer(Vw * ww, nw)
                                                    end
                                                else
                                                    wall_dir_p2 += Vw * g
                                                    w_wall_sum_p2 += Vw * ww
                                                end
                                                cij = if EdgeWeight === :kernel && has_radial_gradient(SimKernel)
                                                    (Vi_m0 * inv_ρw) * abs(rf) * inv_d
                                                else
                                                    _cp_gl_c(SimKernel, q, xij, d, inv_d, Vi_m0 * inv_ρw, Val(EdgeWeight))
                                                end
                                                Di += _cp_sym_outer(cij, xij)
                                            end
                                            widx += Int32(1)
                                        end
                                    end
                                end
                            end
                            if fluid_wall_normals_out !== nothing
                                fwn2 = dot(fwn_act, fwn_act)
                                fluid_wall_normals_out[i] = fwn2 > zero(T) ? fwn_act * CUDA.rsqrt(fwn2) : zero(fwn_act)
                            end
                        end
                    end

                    if SelfFS
                        is_skin = (w_sum < fs_thresh) || (_cp_sym_min_eigenvalue(Bi) < T(0.69))
                        fs_skin_out[i] = is_skin ? UInt8(1) : UInt8(0)
                    end
                    s_fs = fs_skin_in === nothing ? one(T) : _cp_fs_ramp(min_d2_fs, H, H²)
                    si = zero(T)
                    if s_fs > zero(T) && !skin_i && !ext_fs_i
                        if fs_thresh <= zero(T)
                            si = s_fs
                        elseif w_sum > fs_thresh
                            t = clamp((w_sum - fs_thresh) / T(0.10), zero(T), one(T))
                            si = s_fs * t * t * (T(3) - T(2) * t)
                        end
                    end
                    okB, Binv = si > zero(T) ? _safe_B_inv(_cp_sym_to_mat(Bi)) : (false, zero(SMatrix{D, D, T, L}))
                    Mw = zero(SMatrix{D, D, T, L})
                    if has_wall && (okB || AdvectShift)
                        Mw = if HasDirections
                            _cp_sym_to_mat(Mw_acc_p2)
                        else
                            wd2 = dot(wall_dir_p2, wall_dir_p2)
                            if wd2 > zero(T) && w_wall_sum_p2 > zero(T)
                                nw = wall_dir_p2 * _cp_inv_d(wd2, Val(FastMath))
                                w_wall_sum_p2 * (nw * nw')
                            else
                                zero(SMatrix{D, D, T, L})
                            end
                        end
                    end
                    if AdvectShift
                        if skin_i || ext_fs_i
                            shift_vel_out[i] = zero(SVector{D, T})
                        else
                            g_tan = has_wall ? _wall_normal_filter(Mw, grad_C, T(0.03)) : grad_C
                            u_rms = (need_flow_vel && u_rel_den > zero(T)) ? CUDA.sqrt(u_rel_num / u_rel_den) : zero(T)
                            u_shift = min(alpha_tv * c₀ + flow_coeff * u_rms, T(0.1) * c₀)
                            dv_sh = -(s_fs * h * u_shift) * g_tan
                            dv_sh2 = dot(dv_sh, dv_sh)
                            dt_sh = _cp_step_dt(step, zero(T))
                            v_cap = dt_sh > zero(T) ? min(T(0.05) * c₀, T(0.2) * dx_shift / dt_sh) : T(0.05) * c₀
                            if dv_sh2 > v_cap * v_cap
                                dv_sh = dv_sh * (v_cap * _cp_inv_d(dv_sh2, Val(FastMath)))
                            end
                            shift_vel_out[i] = dv_sh
                        end
                    end
                    okD, Dreg, Dinv = _reg_sym_inv_vec(Di)
                    if okD
                        r_target = zero(SVector{D, T})
                        if okB
                            F_corr = -Vi * (Binv * gp_diff)
                            dF = F_corr - Vi * fsph
                            if use_proj_shift
                                F_sh = -(T(2) * p_shift * Vi) * grad_C
                                if ShiftMode !== :isotropic && ShiftMode !== :zero_work && has_wall
                                    F_sh = _wall_normal_filter(Mw, F_sh, T(0.03))
                                end
                                if ShiftMode === :isobar_tangential
                                    gp_corr = -(F_corr / Vi)
                                    eps_p = T(0.05) * p_shift * h⁻¹
                                    denom_p = dot(gp_corr, gp_corr) + eps_p * eps_p
                                    F_sh = F_sh - (dot(F_sh, gp_corr) / denom_p) * gp_corr
                                elseif ShiftMode === :zero_work
                                    v_ref2 = T(2.5e-3) * (p_shift * ρ₀⁻¹)
                                    denom_v = dot(vi, vi) + v_ref2
                                    F_sh = F_sh - (dot(F_sh, vi) / denom_v) * vi
                                end
                                if use_sdamp && w_sum > zero(T)
                                    gamma_s = T(2) * shift_damp * CUDA.sqrt(T(2) * p_shift * ρ₀⁻¹) * h⁻¹
                                    F_sh = F_sh + (gamma_s * m₀ / w_sum) * v_diff_sum
                                end
                                dF = dF + F_sh
                            end
                            r_target = si * dF
                            if UseBulk
                                div_corr = _cp_sym_trace_prod(Binv, J_sym)
                                p_bulk_out[i] = -(si * bulk_visc * Density[i] * c₀ * h) * div_corr
                            end
                            if UseVelFilter
                                okBc, Binv_c = _safe_B_inv_scaled(_cp_sym_to_mat(Bi_c))
                                vel_grad_out[i] = okBc ? (Jv_c * Binv_c) : zero(SMatrix{D, D, T, L})
                            end
                        else
                            UseBulk && (p_bulk_out[i] = zero(T))
                            UseVelFilter && (vel_grad_out[i] = zero(SMatrix{D, D, T, L}))
                        end
                        ri = r_target - (_sym_mul(Dreg, lam_io[i]) - off_lam)
                        zi = _sym_mul(Dinv, ri)
                        r_out[i] = ri
                        dmat_out[i] = Dreg
                        if ScaledP
                            w_i = pmass === nothing ? _cp_inv_rho(InvDensity, Density, i, T) : Vi
                            p_out[i] = w_i * zi
                        else
                            p_out[i] = zi
                        end
                        rz_local = Float64(dot(ri, zi))
                        if TrackRef
                            rz_ref_local = Float64(dot(r_target, _sym_mul(Dinv, r_target)))
                        end
                        active_out[i] = okB ? UInt8(1) : UInt8(0)
                    else
                        r_out[i] = zero(SVector{D, T})
                        dmat_out[i] = zero(SVector{S, T})
                        p_out[i] = zero(SVector{D, T})
                        lam_io[i] = zero(SVector{D, T})
                        UseBulk && (p_bulk_out[i] = zero(T))
                        UseVelFilter && (vel_grad_out[i] = zero(SMatrix{D, D, T, L}))
                        active_out[i] = UInt8(0)
                    end
                end
            end
        end
    end
    if TrackRef
        _block_atomic_add2_f64!(scalars, Int32(1), rz_local, Int32(13), rz_ref_local)
    else
        _block_atomic_add_f64!(scalars, Int32(1), rz_local)
    end
    return nothing
end

function _cp_commit_fused_state_kernel!(active, active_next, lam, fs_skin, fs_skin_next,
                                        n_active::Int32, step,
                                        ::Val{SelfFS}) where {SelfFS}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds begin
        a = active_next[i]
        active[i] = a
        if a == UInt8(0)
            lam[i] = zero(eltype(lam))
        end
        if SelfFS
            fs_skin[i] = fs_skin_next[i]
        end
    end
    return nothing
end

# Device-side adaptive convergence check (compile-time gated via Val(UseTol) for zero overhead when tol==0).
@inline _cp_std_converged(scalars, cur::Int32, tol_sq::Float64, ::Val{SolveMu}, ::Val{false}) where {SolveMu} = false
@inline function _cp_std_converged(scalars, cur::Int32, tol_sq::Float64, ::Val{SolveMu}, ::Val{true}) where {SolveMu}
    @inbounds begin
        lam_done = scalars[Int32(1) + cur] <= tol_sq * scalars[Int32(13)]
        if !SolveMu
            return lam_done
        end
        return lam_done && (scalars[Int32(7) + cur] <= tol_sq * scalars[Int32(14)])
    end
end

@inline function _cp_spmv_eval_pair(xij::SVector{D, T}, pj_vec::SVector{D, T}, SimKernel, h⁻¹::T, H⁻¹::T, v_sc::T,
                                    ::Val{HoistWend}, ::Val{FastMath}, ::Val{EdgeWeight}) where {D, T, HoistWend, FastMath, EdgeWeight}
    r2 = dot(xij, xij)
    inv_d = _cp_inv_d(r2, Val(FastMath))
    d = r2 * inv_d
    if HoistWend
        if EdgeWeight === :kernel
            u = T(2) - d * h⁻¹
            c_part = (u * u * u) * inv_d
        else
            s = max(one(T) - d * H⁻¹, zero(T))
            c_part = (s * s) * inv_d
        end
        return (c_part * dot(xij, pj_vec)) * xij
    else
        q = d * h⁻¹
        cij = _cp_gl_c(SimKernel, q, xij, d, inv_d, v_sc, Val(EdgeWeight))
        return -(cij * dot(xij, pj_vec)) * xij
    end
end

@inline function _cp_spmv_walk_masked_row(accL::SVector{D, T}, rm_lo::Int32, rm_bits::UInt32, i::Int32, xi,
                                          p_in, Position, ParticleType, pos4, SimKernel, h⁻¹::T, H⁻¹::T, H²::T, v_sc::T,
                                          ::Val{HoistWend}, ::Val{FastMath}, ::Val{EdgeWeight},
                                          ::Val{CheckTypes}, ::Val{Partitioned}) where {D, T, HoistWend, FastMath, EdgeWeight, CheckTypes, Partitioned}
    TP = eltype(xi)
    @inbounds if rm_lo > Int32(0)
        bits = rm_bits
        if D == 2
            # 2-way unrolled gather in 2D: overlap two neighbor loads with rsqrt/FMA
            while !iszero(bits & (bits - UInt32(1)))
                j1 = rm_lo + Int32(trailing_zeros(bits))
                bits &= bits - UInt32(1)
                j2 = rm_lo + Int32(trailing_zeros(bits))
                bits &= bits - UInt32(1)
                xj1 = pos4 !== nothing ? SVector{D, TP}(_cp_load_pos4(pos4, j1)[1]) : Position[j1]
                xj2 = pos4 !== nothing ? SVector{D, TP}(_cp_load_pos4(pos4, j2)[1]) : Position[j2]
                pj1 = p_in[j1]
                pj2 = p_in[j2]
                accL += _cp_spmv_eval_pair(SVector{D, T}(xi - xj1), pj1, SimKernel, h⁻¹, H⁻¹, v_sc, Val(HoistWend), Val(FastMath), Val(EdgeWeight))
                accL += _cp_spmv_eval_pair(SVector{D, T}(xi - xj2), pj2, SimKernel, h⁻¹, H⁻¹, v_sc, Val(HoistWend), Val(FastMath), Val(EdgeWeight))
            end
            if !iszero(bits)
                j = rm_lo + Int32(trailing_zeros(bits))
                xj = pos4 !== nothing ? SVector{D, TP}(_cp_load_pos4(pos4, j)[1]) : Position[j]
                pj = p_in[j]
                accL += _cp_spmv_eval_pair(SVector{D, T}(xi - xj), pj, SimKernel, h⁻¹, H⁻¹, v_sc, Val(HoistWend), Val(FastMath), Val(EdgeWeight))
            end
        else
            while bits != UInt32(0)
                j = rm_lo + Int32(trailing_zeros(bits))
                bits &= bits - UInt32(1)
                xj = pos4 !== nothing ? SVector{D, TP}(_cp_load_pos4(pos4, j)[1]) : Position[j]
                pj = p_in[j]
                accL += _cp_spmv_eval_pair(SVector{D, T}(xi - xj), pj, SimKernel, h⁻¹, H⁻¹, v_sc, Val(HoistWend), Val(FastMath), Val(EdgeWeight))
            end
        end
    else
        j = -rm_lo
        jhi = Int32(rm_bits)
        while j <= jhi
            if j != i && (!CheckTypes || Partitioned || Int32(ParticleType[j]) == Int32(Fluid))
                xj = pos4 !== nothing ? SVector{D, TP}(_cp_load_pos4(pos4, j)[1]) : Position[j]
                xij = SVector{D, T}(xi - xj)
                r2 = dot(xij, xij)
                if r2 <= H² && r2 > zero(T)
                    accL += _cp_spmv_eval_pair(xij, p_in[j], SimKernel, h⁻¹, H⁻¹, v_sc, Val(HoistWend), Val(FastMath), Val(EdgeWeight))
                end
            end
            j += Int32(1)
        end
    end
    return accL
end

# Matrix-free Block-PCG SpMV (lean register footprint, direct Position[j] + cached InvDensity + SphClip):
#   Ap_i = D_i p_i - ∑_{j active} c_ij (x_ij · p_j) x_ij
#   and (when SolveMu=true) fused K=1 scalar SpMV: Ap_mu_i = D_sc_i p_mu_i - ∑_{j active} w_ij p_mu_j
function _cp_spmv_kernel!(Ap_out, p_in, dmat, Ap_mu_out, p_mu_in, d_mu,
                          active, scalars,
                          Position, GridPosition, Density, InvDensity, ParticleType,
                          CellStart, CellID, gridarg, cell_overflow, SimKernel,
                          m₀::T, n_active::Int32, cur::Int32, nxt::Int32, tol_sq::Float64, step, periodicity,
                          ::Val{Partitioned}, ::Val{CheckTypes}, ::Val{SolveMu},
                          ::Val{SphClip}, ::Val{FastMath}, ::Val{UseTol}, ::Val{EdgeWeight},
                          pmass = nothing, ::Val{ScaledP} = Val(false), ::Val{WriteAp} = Val(true),
                          pos4 = nothing, row_masks = nothing) where {T, Partitioned, CheckTypes, SolveMu, SphClip, FastMath, UseTol, EdgeWeight, ScaledP, WriteAp}
    _cp_step_active(step) || return nothing
    i = thread_index()
    if _cp_std_converged(scalars, cur, tol_sq, Val(SolveMu), Val(UseTol))
        # The next sweep reads the other bank, which still holds an older residual.
        if i == Int32(1)
            @inbounds scalars[Int32(1) + nxt] = scalars[Int32(1) + cur]
            SolveMu && (@inbounds scalars[Int32(7) + nxt] = scalars[Int32(7) + cur])
        end
        return nothing
    end
    if i == Int32(1)
        @inbounds scalars[Int32(1) + nxt] = 0.0
        if SolveMu
            @inbounds scalars[Int32(7) + nxt] = 0.0
        end
    end
    D = length(eltype(Position))
    pAp_local = 0.0
    pAp_mu_local = 0.0
    if i <= n_active
        @inbounds if active[i] == UInt8(0)
            Ap_out[i] = zero(SVector{D, T})
            if SolveMu
                Ap_mu_out[i] = zero(T)
            end
        else
            grid = load_grid(gridarg)
            TP = GridPosition === nothing ? eltype(eltype(Position)) : eltype(eltype(GridPosition))
            (; h⁻¹, H, H⁻¹, H²) = SimKernel
            R = _cp_stencil_reach(grid, periodicity)
            nx = grid.dims[1]
            ny = D == 3 ? grid.dims[2] : Int32(1)
            dz_lo = D == 3 ? -R : Int32(0)
            dz_hi = D == 3 ? R : Int32(0)
            inv_s = bin_scale(grid, TP(H⁻¹))
            use_clip = SphClip && periodicity === nothing && grid isa CellGrid
            s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
            s_clip = use_clip ? cell_size(grid, H) : zero(T)
            δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
            n_img = _cp_periodic_shift_count(periodicity)
            if pos4 !== nothing
                xi_p4, wi_p4 = _cp_load_pos4(pos4, i)
                xi = SVector{D, TP}(xi_p4)
                mi = pmass === nothing ? m₀ : abs(T(wi_p4))
            else
                xi = Position[i]
                mi = _cp_mass(pmass, i, m₀)
            end
            inv_ρi = _cp_inv_rho(InvDensity, Density, i, T)
            Vi = mi * inv_ρi
            Vi_m0 = Vi * m₀
            pi_vec = if ScaledP
                inv_wi = pmass === nothing ? Density[i] : (Density[i] / mi)
                inv_wi * p_in[i]
            else
                p_in[i]
            end
            hoist_wend_k = !SolveMu && (SimKernel isa SPHKernelInstance{<:WendlandC2}) && (EdgeWeight === :kernel || EdgeWeight === :linear2)
            accL = hoist_wend_k ? zero(SVector{D, T}) : _sym_mul(dmat[i], pi_vec)
            pmi = SolveMu ? p_mu_in[i] : zero(T)
            acc_mu = SolveMu ? d_mu[i] * pmi : zero(T)
            if row_masks !== nothing && ScaledP && !SolveMu && periodicity === nothing
                v_sc = pmass === nothing ? Vi_m0 : Vi
                nrows = Int32(size(row_masks, 2))
                for r_idx in Int32(1):nrows
                    rm_lo, rm_bits = row_masks[i, r_idx]
                    rm_lo == Int32(0) && continue
                    accL = _cp_spmv_walk_masked_row(accL, rm_lo, rm_bits, i, xi, p_in, Position, ParticleType, pos4,
                        SimKernel, h⁻¹, H⁻¹, H², v_sc, Val(hoist_wend_k), Val(FastMath), Val(EdgeWeight),
                        Val(CheckTypes), Val(Partitioned))
                end
            else
            xi_grid = GridPosition === nothing ? xi : GridPosition[i]
            for img in Int32(1):n_img
                active_img, shift_g = _cp_periodic_shift(xi_grid, TP(H), periodicity, img)
                active_img || continue
                xq_grid = xi_grid + shift_g
                xq = xi + SVector{D, eltype(xi)}(shift_g)
                c = _cp_stencil_cell(CellID, i, img, grid, xq_grid, inv_s)
                relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq_grid, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
                rel_ok = use_clip ? _rel_finite(relᵢ) : false
                for dz in dz_lo:dz_hi
                    δ_dz = δ_ov
                    r_z² = zero(T)
                    ok_dz = rel_ok
                    if use_clip && D == 3
                        δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                        r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                        if ok_dz && r_z² > H²
                            continue
                        end
                    end
                    zoff = dz * ny
                    for dy in -R:R
                        rowoff = (dy + zoff) * nx
                        if use_clip
                            dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                            dx_lo > dx_hi && continue
                            jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                        else
                            jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq_grid, dy, dz, cell_overflow, H)
                        end
                        j = jlo
                        while j <= jhi
                            if j != i && (!CheckTypes || Partitioned || Int32(ParticleType[j]) == Int32(Fluid))
                                if ScaledP && !SolveMu
                                    # p_in[j] already stores active[j] ? w_j * p[j] : 0, eliminating
                                    # active[j], InvDensity[j], and pmass[j] loads from the inner loop.
                                    xj = pos4 !== nothing ? SVector{D, TP}(_cp_load_pos4(pos4, j)[1]) : Position[j]
                                    xij = SVector{D, T}(xq - xj)
                                    r2 = dot(xij, xij)
                                    if r2 <= H² && r2 > zero(T)
                                        inv_d = _cp_inv_d(r2, Val(FastMath))
                                        d = r2 * inv_d
                                        pj_vec = p_in[j]
                                        if hoist_wend_k
                                            if EdgeWeight === :kernel
                                                u = T(2) - d * h⁻¹
                                                c_part = (u * u * u) * inv_d
                                            else
                                                s = max(one(T) - d * H⁻¹, zero(T))
                                                c_part = (s * s) * inv_d
                                            end
                                            accL += (c_part * dot(xij, pj_vec)) * xij
                                        else
                                            q = d * h⁻¹
                                            v_sc = pmass === nothing ? Vi_m0 : Vi
                                            cij = _cp_gl_c(SimKernel, q, xij, d, inv_d, v_sc, Val(EdgeWeight))
                                            accL -= (cij * dot(xij, pj_vec)) * xij
                                        end
                                    end
                                elseif active[j] != UInt8(0)
                                    if pos4 !== nothing
                                        xj_p4, wj_p4 = _cp_load_pos4(pos4, j)
                                        xij = SVector{D, T}(xq - SVector{D, TP}(xj_p4))
                                    else
                                        xij = SVector{D, T}(xq - Position[j])
                                        wj_p4 = 0.0f0
                                    end
                                    r2 = dot(xij, xij)
                                    if r2 <= H² && r2 > zero(T)
                                        inv_d = _cp_inv_d(r2, Val(FastMath))
                                        d = r2 * inv_d
                                        inv_ρj = _cp_inv_rho(InvDensity, Density, j, T)
                                        mj = pos4 !== nothing ? (pmass === nothing ? m₀ : abs(T(wj_p4))) : _cp_mass(pmass, j, m₀)
                                        if hoist_wend_k
                                            w_j = pmass === nothing ? inv_ρj : (mj * inv_ρj)
                                            if EdgeWeight === :kernel
                                                u = T(2) - d * h⁻¹
                                                c_part = (w_j * (u * u * u)) * inv_d
                                            else
                                                s = max(one(T) - d * H⁻¹, zero(T))
                                                c_part = (w_j * (s * s)) * inv_d
                                            end
                                            accL += (c_part * dot(xij, p_in[j])) * xij
                                        else
                                            q = d * h⁻¹
                                            ViVj = Vi * (mj * inv_ρj)
                                            if SolveMu
                                                cij, wij = _cp_gl_c_and_w(SimKernel, q, xij, d, inv_d, ViVj, Val(EdgeWeight))
                                                accL -= (cij * dot(xij, p_in[j])) * xij
                                                acc_mu -= wij * p_mu_in[j]
                                            else
                                                cij = _cp_gl_c(SimKernel, q, xij, d, inv_d, ViVj, Val(EdgeWeight))
                                                accL -= (cij * dot(xij, p_in[j])) * xij
                                            end
                                        end
                                    end
                                end
                            end
                            j += Int32(1)
                        end
                    end
                end
            end
            end
            if hoist_wend_k
                v_sc = pmass === nothing ? Vi_m0 : Vi
                scale_i = EdgeWeight === :kernel ? (v_sc * abs(SimKernel.αD_grad)) : (v_sc * (T(8) * SimKernel.αD_grad))
                accL = _sym_mul(dmat[i], pi_vec) - scale_i * accL
            end
            WriteAp && (Ap_out[i] = accL)
            pAp_local = Float64(dot(pi_vec, accL))
            if SolveMu
                Ap_mu_out[i] = acc_mu
                pAp_mu_local = Float64(pmi * acc_mu)
            end
        end
    end
    if SolveMu
        _block_atomic_add2_f64!(scalars, Int32(4) + cur, pAp_local, Int32(10) + cur, pAp_mu_local)
    else
        _block_atomic_add_f64!(scalars, Int32(4) + cur, pAp_local)
    end
    return nothing
end

function _cp_update_kernel!(lam, r, p, Ap_z, dmat,
                            mu, r_mu, p_mu, Ap_z_mu, d_mu,
                            active, scalars, n_active::Int32,
                            cur::Int32, nxt::Int32, tol_sq::Float64, step,
                            ::Val{T}, ::Val{SolveMu}, ::Val{UseTol},
                            ::Val{IsLast} = Val(false),
                            Density = nothing, pmass = nothing,
                            ::Val{ScaledP} = Val(false),
                            lam_shift = nothing, shift_vel = nothing,
                            pack3d = nothing, p_bulk = nothing, m₀::Float32 = 1.0f0,
                            ::Val{AllActive} = Val(false)) where {T, SolveMu, UseTol, IsLast, ScaledP, AllActive}
    _cp_step_active(step) || return nothing
    if !(IsLast && (lam_shift !== nothing || pack3d !== nothing))
        _cp_std_converged(scalars, cur, tol_sq, Val(SolveMu), Val(UseTol)) && return nothing
    end
    i = thread_index()
    if IsLast
        if i <= n_active
            @inbounds if active[i] != UInt8(0)
                conv = _cp_std_converged(scalars, cur, tol_sq, Val(SolveMu), Val(UseTol))
                lam_new = lam[i]
                if !conv
                    rz_cur = scalars[Int32(1) + cur]
                    pAp_cur = scalars[Int32(4) + cur]
                    lam_conv = UseTol && (rz_cur <= tol_sq * scalars[Int32(13)])
                    alpha = (pAp_cur > 1e-30 && rz_cur > 1e-30 && !lam_conv) ? T(rz_cur / pAp_cur) : zero(T)
                    pi_vec = ScaledP ? ((pmass === nothing ? Density[i] : (Density[i] / pmass[i])) * p[i]) : p[i]
                    lam_new = lam_new + alpha * pi_vec
                    lam[i] = lam_new
                    if SolveMu
                        d_sc = d_mu[i]
                        if d_sc > zero(T)
                            rz_m = scalars[Int32(7) + cur]
                            pAp_m = scalars[Int32(10) + cur]
                            mu_conv = UseTol && (rz_m <= tol_sq * scalars[Int32(14)])
                            alpha_m = (pAp_m > 1e-30 && rz_m > 1e-30 && !mu_conv) ? T(rz_m / pAp_m) : zero(T)
                            mu[i] = mu[i] + alpha_m * p_mu[i]
                        end
                    end
                end
                if lam_shift !== nothing
                    sv = shift_vel[i]
                    lam_shift[i] = SVector{4, Float32}(Float32(lam_new[1]), Float32(lam_new[2]), Float32(sv[1]), Float32(sv[2]))
                end
                if pack3d !== nothing
                    pb = p_bulk === nothing ? 0.0f0 : Float32(p_bulk[i])
                    sv = shift_vel === nothing ? zero(SVector{3, Float32}) : shift_vel[i]
                    mi = pmass === nothing ? m₀ : Float32(pmass[i])
                    pack3d[i] = SVector{8, Float32}(
                        Float32(lam_new[1]), Float32(lam_new[2]), Float32(lam_new[3]), pb,
                        Float32(sv[1]), Float32(sv[2]), Float32(sv[3]), mi)
                end
            else
                if lam_shift !== nothing
                    lam_shift[i] = zero(SVector{4, Float32})
                end
                if pack3d !== nothing
                    pb = p_bulk === nothing ? 0.0f0 : Float32(p_bulk[i])
                    sv = shift_vel === nothing ? zero(SVector{3, Float32}) : shift_vel[i]
                    mi = pmass === nothing ? m₀ : Float32(pmass[i])
                    pack3d[i] = SVector{8, Float32}(
                        0.0f0, 0.0f0, 0.0f0, pb,
                        Float32(sv[1]), Float32(sv[2]), Float32(sv[3]), AllActive ? mi : -mi)
                end
            end
        end
        return nothing
    end
    if i == Int32(1)
        @inbounds scalars[Int32(4) + nxt] = 0.0
        if SolveMu
            @inbounds scalars[Int32(10) + nxt] = 0.0
        end
    end
    rz_local = 0.0
    rz_mu_local = 0.0
    if i <= n_active
        @inbounds if active[i] != UInt8(0)
            rz_cur = scalars[Int32(1) + cur]
            pAp_cur = scalars[Int32(4) + cur]
            lam_conv = UseTol && (rz_cur <= tol_sq * scalars[Int32(13)])
            alpha = (pAp_cur > 1e-30 && rz_cur > 1e-30 && !lam_conv) ? T(rz_cur / pAp_cur) : zero(T)
            pi_vec = ScaledP ? ((pmass === nothing ? Density[i] : (Density[i] / pmass[i])) * p[i]) : p[i]
            lam[i] = lam[i] + alpha * pi_vec
            ri_new = r[i] - alpha * Ap_z[i]
            zi_new = _sym_mul(_sym_inv(dmat[i]), ri_new)
            r[i] = ri_new
            Ap_z[i] = zi_new
            rz_local = Float64(dot(ri_new, zi_new))
            if SolveMu
                d_sc = d_mu[i]
                if d_sc > zero(T)
                    rz_m = scalars[Int32(7) + cur]
                    pAp_m = scalars[Int32(10) + cur]
                    mu_conv = UseTol && (rz_m <= tol_sq * scalars[Int32(14)])
                    alpha_m = (pAp_m > 1e-30 && rz_m > 1e-30 && !mu_conv) ? T(rz_m / pAp_m) : zero(T)
                    mu[i] = mu[i] + alpha_m * p_mu[i]
                    rm_new = r_mu[i] - alpha_m * Ap_z_mu[i]
                    zm_new = rm_new / d_sc
                    r_mu[i] = rm_new
                    Ap_z_mu[i] = zm_new
                    rz_mu_local = Float64(rm_new * zm_new)
                end
            end
        end
    end
    if SolveMu
        _block_atomic_add2_f64!(scalars, Int32(1) + nxt, rz_local, Int32(7) + nxt, rz_mu_local, Val(8))
    else
        _block_atomic_add_f64!(scalars, Int32(1) + nxt, rz_local, Val(8))
    end
    return nothing
end

function _cp_p_update_kernel!(p, z, p_mu, z_mu, active, scalars, n_active::Int32,
                              cur::Int32, nxt::Int32, tol_sq::Float64, step,
                              ::Val{T}, ::Val{SolveMu}, ::Val{UseTol},
                              Density = nothing, InvDensity = nothing, pmass = nothing,
                              ::Val{ScaledP} = Val(false)) where {T, SolveMu, UseTol, ScaledP}
    _cp_step_active(step) || return nothing
    _cp_std_converged(scalars, nxt, tol_sq, Val(SolveMu), Val(UseTol)) && return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if active[i] != UInt8(0)
        rz_cur = scalars[Int32(1) + cur]
        rz_nxt = scalars[Int32(1) + nxt]
        beta_cg = (rz_cur > 1e-30 && rz_nxt > 1e-30) ? T(rz_nxt / rz_cur) : zero(T)
        if ScaledP
            inv_ρi = _cp_inv_rho(InvDensity, Density, i, T)
            w_i = pmass === nothing ? inv_ρi : (pmass[i] * inv_ρi)
            p[i] = w_i * z[i] + beta_cg * p[i]
        else
            p[i] = z[i] + beta_cg * p[i]
        end
        if SolveMu
            rz_m_cur = scalars[Int32(7) + cur]
            rz_m_nxt = scalars[Int32(7) + nxt]
            beta_m = (rz_m_cur > 1e-30 && rz_m_nxt > 1e-30) ? T(rz_m_nxt / rz_m_cur) : zero(T)
            p_mu[i] = z_mu[i] + beta_m * p_mu[i]
        end
    end
    return nothing
end

@inline function _cp_spmv_row_scaled(i::Int32, p_in, dmat_i, Position, Density, InvDensity, ParticleType,
                                     CellStart, CellID, grid, cell_overflow, SimKernel,
                                     m₀::T, periodicity, ::Val{Partitioned}, ::Val{CheckTypes},
                                     ::Val{SphClip}, ::Val{FastMath}, ::Val{EdgeWeight},
                                     pmass, pos4, row_masks) where {T, Partitioned, CheckTypes, SphClip, FastMath, EdgeWeight}
    D = length(eltype(Position))
    TP = eltype(eltype(Position))
    (; h⁻¹, H, H⁻¹, H²) = SimKernel
    @inbounds begin
        if pos4 !== nothing
            xi_p4, wi_p4 = _cp_load_pos4(pos4, i)
            xi = SVector{D, TP}(xi_p4)
            mi = pmass === nothing ? m₀ : abs(T(wi_p4))
        else
            xi = Position[i]
            mi = _cp_mass(pmass, i, m₀)
        end
        inv_ρi = _cp_inv_rho(InvDensity, Density, i, T)
        Vi = mi * inv_ρi
        Vi_m0 = Vi * m₀
        pi_raw = p_in[i]
        inv_wi = pmass === nothing ? Density[i] : (Density[i] / mi)
        pi_vec = inv_wi * pi_raw
        hoist_wend_k = (SimKernel isa SPHKernelInstance{<:WendlandC2}) && (EdgeWeight === :kernel || EdgeWeight === :linear2)
        accL = hoist_wend_k ? zero(SVector{D, T}) : _sym_mul(dmat_i, pi_vec)
        if row_masks !== nothing && periodicity === nothing
            v_sc = pmass === nothing ? Vi_m0 : Vi
            nrows = Int32(size(row_masks, 2))
            for r_idx in Int32(1):nrows
                rm_lo, rm_bits = row_masks[i, r_idx]
                rm_lo == Int32(0) && continue
                accL = _cp_spmv_walk_masked_row(accL, rm_lo, rm_bits, i, xi, p_in, Position, ParticleType, pos4,
                    SimKernel, h⁻¹, H⁻¹, H², v_sc, Val(hoist_wend_k), Val(FastMath), Val(EdgeWeight),
                    Val(CheckTypes), Val(Partitioned))
            end
        else
            R = _cp_stencil_reach(grid, periodicity)
            nx = grid.dims[1]
            ny = D == 3 ? grid.dims[2] : Int32(1)
            dz_lo = D == 3 ? -R : Int32(0)
            dz_hi = D == 3 ? R : Int32(0)
            inv_s = bin_scale(grid, TP(H⁻¹))
            use_clip = SphClip && periodicity === nothing && grid isa CellGrid
            s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
            s_clip = use_clip ? cell_size(grid, H) : zero(T)
            δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
            n_img = _cp_periodic_shift_count(periodicity)
            for img in Int32(1):n_img
                active_img, shift_g = _cp_periodic_shift(xi, TP(H), periodicity, img)
                active_img || continue
                xq = xi + SVector{D, eltype(xi)}(shift_g)
                c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
                relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
                rel_ok = use_clip ? _rel_finite(relᵢ) : false
                for dz in dz_lo:dz_hi
                    δ_dz = δ_ov
                    r_z² = zero(T)
                    ok_dz = rel_ok
                    if use_clip && D == 3
                        δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                        r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                        if ok_dz && r_z² > H²
                            continue
                        end
                    end
                    zoff = dz * ny
                    for dy in -R:R
                        rowoff = (dy + zoff) * nx
                        if use_clip
                            dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                            dx_lo > dx_hi && continue
                            jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                        else
                            jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                        end
                        j = jlo
                        while j <= jhi
                            if j != i && (!CheckTypes || Partitioned || Int32(ParticleType[j]) == Int32(Fluid))
                                xj = pos4 !== nothing ? SVector{D, TP}(_cp_load_pos4(pos4, j)[1]) : Position[j]
                                xij = SVector{D, T}(xq - xj)
                                r2 = dot(xij, xij)
                                if r2 <= H² && r2 > zero(T)
                                    inv_d = _cp_inv_d(r2, Val(FastMath))
                                    d = r2 * inv_d
                                    pj_vec = p_in[j]
                                    if hoist_wend_k
                                        if EdgeWeight === :kernel
                                            u = T(2) - d * h⁻¹
                                            c_part = (u * u * u) * inv_d
                                        else
                                            s = max(one(T) - d * H⁻¹, zero(T))
                                            c_part = (s * s) * inv_d
                                        end
                                        accL += (c_part * dot(xij, pj_vec)) * xij
                                    else
                                        q = d * h⁻¹
                                        v_sc = pmass === nothing ? Vi_m0 : Vi
                                        cij = _cp_gl_c(SimKernel, q, xij, d, inv_d, v_sc, Val(EdgeWeight))
                                        accL -= (cij * dot(xij, pj_vec)) * xij
                                    end
                                end
                            end
                            j += Int32(1)
                        end
                    end
                end
            end
        end
        if hoist_wend_k
            v_sc = pmass === nothing ? Vi_m0 : Vi
            scale_i = EdgeWeight === :kernel ? (v_sc * abs(SimKernel.αD_grad)) : (v_sc * (T(8) * SimKernel.αD_grad))
            accL = _sym_mul(dmat_i, pi_vec) - scale_i * accL
        end
        return accL, pi_raw, pi_vec, inv_wi
    end
end

function _cp_coop_pcg_kernel!(lam, r, p_buf, Ap_z, dmat, active, scalars,
                              Position, Density, InvDensity, ParticleType,
                              CellStart, CellID, gridarg, cell_overflow, SimKernel,
                              m₀::T, n_active::Int32, eff_iters::Int32, tol_sq::Float64,
                              step, periodicity,
                              ::Val{Partitioned}, ::Val{SphClip}, ::Val{FastMath},
                              ::Val{UseTol}, ::Val{EdgeWeight},
                              pmass, pos4, row_masks,
                              lam_shift, shift_vel, pack3d, p_bulk, m₀_f32::Float32,
                              ::Val{AllActive}) where {T, Partitioned, SphClip, FastMath, UseTol, EdgeWeight, AllActive}
    _cp_step_active(step) || return nothing
    g = CUDA.CG.this_grid()
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    grid = load_grid(gridarg)
    D = length(eltype(Position))
    S = (D * (D + 1)) ÷ 2
    resident = (n_active <= stride)

    if resident
        # 1 particle per thread: keep lam_i, r_i, dmat_i, dinv_i, w_i in registers across ALL iterations!
        act_i = tid <= n_active && (@inbounds active[tid] != UInt8(0))
        lam_i = act_i ? (@inbounds lam[tid]) : zero(SVector{D, T})
        r_i = act_i ? (@inbounds r[tid]) : zero(SVector{D, T})
        dmat_i = act_i ? (@inbounds dmat[tid]) : zero(SVector{S, T})
        dinv_i = act_i ? _sym_inv(dmat_i) : zero(SVector{S, T})
        w_i_reg = if act_i
            inv_ρi = _cp_inv_rho(InvDensity, Density, tid, T)
            pmass === nothing ? inv_ρi : (@inbounds(pmass[tid]) * inv_ρi)
        else
            zero(T)
        end
        for k in Int32(1):eff_iters
            cur = (k - Int32(1)) & Int32(1)
            nxt = k & Int32(1)
            is_last = (k == eff_iters)
            conv = _cp_std_converged(scalars, cur, tol_sq, Val(false), Val(UseTol))
            if conv
                if !is_last
                    break
                end
            else
                if tid == Int32(1)
                    @inbounds scalars[Int32(1) + nxt] = 0.0
                end
                pAp_local = 0.0
                accL = zero(SVector{D, T})
                pi_raw = zero(SVector{D, T})
                pi_vec = zero(SVector{D, T})
                if act_i
                    accL, pi_raw, pi_vec, _ = _cp_spmv_row_scaled(
                        tid, p_buf, dmat_i, Position, Density, InvDensity, ParticleType,
                        CellStart, CellID, grid, cell_overflow, SimKernel,
                        m₀, periodicity, Val(Partitioned), Val(true),
                        Val(SphClip), Val(FastMath), Val(EdgeWeight),
                        pmass, pos4, row_masks)
                    pAp_local = Float64(dot(pi_vec, accL))
                end
                _block_atomic_add_f64!(scalars, Int32(4) + cur, pAp_local, Val(4))
                CUDA.CG.sync(g)

                if !is_last && tid == Int32(1)
                    @inbounds scalars[Int32(4) + nxt] = 0.0
                end
                @inbounds rz_cur = scalars[Int32(1) + cur]
                @inbounds pAp_cur = scalars[Int32(4) + cur]
                lam_conv = UseTol && (rz_cur <= tol_sq * (@inbounds scalars[Int32(13)]))
                alpha = (pAp_cur > 1e-30 && rz_cur > 1e-30 && !lam_conv) ? T(rz_cur / pAp_cur) : zero(T)

                if is_last
                    if tid <= n_active
                        @inbounds if act_i
                            lam_new = lam_i + alpha * pi_vec
                            lam[tid] = lam_new
                            if lam_shift !== nothing
                                sv = shift_vel[tid]
                                lam_shift[tid] = SVector{4, Float32}(Float32(lam_new[1]), Float32(lam_new[2]), Float32(sv[1]), Float32(sv[2]))
                            end
                            if pack3d !== nothing
                                pb = p_bulk === nothing ? 0.0f0 : Float32(p_bulk[tid])
                                sv = shift_vel === nothing ? zero(SVector{3, Float32}) : shift_vel[tid]
                                mi = pmass === nothing ? m₀_f32 : Float32(pmass[tid])
                                pack3d[tid] = SVector{8, Float32}(
                                    Float32(lam_new[1]), Float32(lam_new[2]), Float32(lam_new[3]), pb,
                                    Float32(sv[1]), Float32(sv[2]), Float32(sv[3]), mi)
                            end
                        else
                            if lam_shift !== nothing
                                lam_shift[tid] = zero(SVector{4, Float32})
                            end
                            if pack3d !== nothing
                                pb = p_bulk === nothing ? 0.0f0 : Float32(p_bulk[tid])
                                sv = shift_vel === nothing ? zero(SVector{3, Float32}) : shift_vel[tid]
                                mi = pmass === nothing ? m₀_f32 : Float32(pmass[tid])
                                pack3d[tid] = SVector{8, Float32}(
                                    0.0f0, 0.0f0, 0.0f0, pb,
                                    Float32(sv[1]), Float32(sv[2]), Float32(sv[3]), AllActive ? mi : -mi)
                            end
                        end
                    end
                    return nothing
                end

                rz_local = 0.0
                zi_new = zero(SVector{D, T})
                if act_i
                    lam_i = lam_i + alpha * pi_vec
                    r_i = r_i - alpha * accL
                    zi_new = _sym_mul(dinv_i, r_i)
                    rz_local = Float64(dot(r_i, zi_new))
                end
                _block_atomic_add_f64!(scalars, Int32(1) + nxt, rz_local, Val(4))
                CUDA.CG.sync(g)

                if act_i
                    @inbounds rz_nxt = scalars[Int32(1) + nxt]
                    beta_cg = (rz_cur > 1e-30 && rz_nxt > 1e-30) ? T(rz_nxt / rz_cur) : zero(T)
                    @inbounds p_buf[tid] = w_i_reg * zi_new + beta_cg * pi_raw
                end
                CUDA.CG.sync(g)
            end
        end
        # Early-exit path (UseTol=true): flush register-staged lam_i and pack3d / lam_shift writes
        if tid <= n_active
            @inbounds if act_i
                lam[tid] = lam_i
                if lam_shift !== nothing
                    sv = shift_vel[tid]
                    lam_shift[tid] = SVector{4, Float32}(Float32(lam_i[1]), Float32(lam_i[2]), Float32(sv[1]), Float32(sv[2]))
                end
                if pack3d !== nothing
                    pb = p_bulk === nothing ? 0.0f0 : Float32(p_bulk[tid])
                    sv = shift_vel === nothing ? zero(SVector{3, Float32}) : shift_vel[tid]
                    mi = pmass === nothing ? m₀_f32 : Float32(pmass[tid])
                    pack3d[tid] = SVector{8, Float32}(
                        Float32(lam_i[1]), Float32(lam_i[2]), Float32(lam_i[3]), pb,
                        Float32(sv[1]), Float32(sv[2]), Float32(sv[3]), mi)
                end
            else
                if lam_shift !== nothing
                    lam_shift[tid] = zero(SVector{4, Float32})
                end
                if pack3d !== nothing
                    pb = p_bulk === nothing ? 0.0f0 : Float32(p_bulk[tid])
                    sv = shift_vel === nothing ? zero(SVector{3, Float32}) : shift_vel[tid]
                    mi = pmass === nothing ? m₀_f32 : Float32(pmass[tid])
                    pack3d[tid] = SVector{8, Float32}(
                        0.0f0, 0.0f0, 0.0f0, pb,
                        Float32(sv[1]), Float32(sv[2]), Float32(sv[3]), AllActive ? mi : -mi)
                end
            end
        end
        return nothing
    end

    # Grid-stride cooperative path (n_active > stride): eliminates all inter-iteration kernel launches
    for k in Int32(1):eff_iters
        cur = (k - Int32(1)) & Int32(1)
        nxt = k & Int32(1)
        is_last = (k == eff_iters)
        conv = _cp_std_converged(scalars, cur, tol_sq, Val(false), Val(UseTol))
        if conv
            break
        end
        if tid == Int32(1)
            @inbounds scalars[Int32(1) + nxt] = 0.0
        end
        pAp_local = 0.0
        i = tid
        while i <= n_active
            @inbounds if active[i] != UInt8(0)
                accL, _, pi_vec, _ = _cp_spmv_row_scaled(
                    i, p_buf, dmat[i], Position, Density, InvDensity, ParticleType,
                    CellStart, CellID, grid, cell_overflow, SimKernel,
                    m₀, periodicity, Val(Partitioned), Val(true),
                    Val(SphClip), Val(FastMath), Val(EdgeWeight),
                    pmass, pos4, row_masks)
                !is_last && (Ap_z[i] = accL)
                pAp_local += Float64(dot(pi_vec, accL))
            elseif !is_last
                Ap_z[i] = zero(SVector{D, T})
            end
            i += stride
        end
        _block_atomic_add_f64!(scalars, Int32(4) + cur, pAp_local, Val(4))
        CUDA.CG.sync(g)

        if !is_last && tid == Int32(1)
            @inbounds scalars[Int32(4) + nxt] = 0.0
        end
        @inbounds rz_cur = scalars[Int32(1) + cur]
        @inbounds pAp_cur = scalars[Int32(4) + cur]
        lam_conv = UseTol && (rz_cur <= tol_sq * (@inbounds scalars[Int32(13)]))
        alpha = (pAp_cur > 1e-30 && rz_cur > 1e-30 && !lam_conv) ? T(rz_cur / pAp_cur) : zero(T)

        if is_last
            i = tid
            while i <= n_active
                @inbounds if active[i] != UInt8(0)
                    inv_wi = pmass === nothing ? Density[i] : (Density[i] / pmass[i])
                    lam_new = lam[i] + alpha * (inv_wi * p_buf[i])
                    lam[i] = lam_new
                    if lam_shift !== nothing
                        sv = shift_vel[i]
                        lam_shift[i] = SVector{4, Float32}(Float32(lam_new[1]), Float32(lam_new[2]), Float32(sv[1]), Float32(sv[2]))
                    end
                    if pack3d !== nothing
                        pb = p_bulk === nothing ? 0.0f0 : Float32(p_bulk[i])
                        sv = shift_vel === nothing ? zero(SVector{3, Float32}) : shift_vel[i]
                        mi = pmass === nothing ? m₀_f32 : Float32(pmass[i])
                        pack3d[i] = SVector{8, Float32}(
                            Float32(lam_new[1]), Float32(lam_new[2]), Float32(lam_new[3]), pb,
                            Float32(sv[1]), Float32(sv[2]), Float32(sv[3]), mi)
                    end
                else
                    if lam_shift !== nothing
                        lam_shift[i] = zero(SVector{4, Float32})
                    end
                    if pack3d !== nothing
                        pb = p_bulk === nothing ? 0.0f0 : Float32(p_bulk[i])
                        sv = shift_vel === nothing ? zero(SVector{3, Float32}) : shift_vel[i]
                        mi = pmass === nothing ? m₀_f32 : Float32(pmass[i])
                        pack3d[i] = SVector{8, Float32}(
                            0.0f0, 0.0f0, 0.0f0, pb,
                            Float32(sv[1]), Float32(sv[2]), Float32(sv[3]), AllActive ? mi : -mi)
                    end
                end
                i += stride
            end
            return nothing
        end

        rz_local = 0.0
        i = tid
        while i <= n_active
            @inbounds if active[i] != UInt8(0)
                inv_wi = pmass === nothing ? Density[i] : (Density[i] / pmass[i])
                lam[i] = lam[i] + alpha * (inv_wi * p_buf[i])
                ri_new = r[i] - alpha * Ap_z[i]
                zi_new = _sym_mul(_sym_inv(dmat[i]), ri_new)
                r[i] = ri_new
                Ap_z[i] = zi_new
                rz_local += Float64(dot(ri_new, zi_new))
            end
            i += stride
        end
        _block_atomic_add_f64!(scalars, Int32(1) + nxt, rz_local, Val(4))
        CUDA.CG.sync(g)

        @inbounds rz_nxt = scalars[Int32(1) + nxt]
        beta_cg = (rz_cur > 1e-30 && rz_nxt > 1e-30) ? T(rz_nxt / rz_cur) : zero(T)
        i = tid
        while i <= n_active
            @inbounds if active[i] != UInt8(0)
                inv_ρi = _cp_inv_rho(InvDensity, Density, i, T)
                w_i = pmass === nothing ? inv_ρi : (pmass[i] * inv_ρi)
                p_buf[i] = w_i * Ap_z[i] + beta_cg * p_buf[i]
            end
            i += stride
        end
        CUDA.CG.sync(g)
    end

    if lam_shift !== nothing || pack3d !== nothing
        i = tid
        while i <= n_active
            @inbounds if active[i] != UInt8(0)
                lam_new = lam[i]
                if lam_shift !== nothing
                    sv = shift_vel[i]
                    lam_shift[i] = SVector{4, Float32}(Float32(lam_new[1]), Float32(lam_new[2]), Float32(sv[1]), Float32(sv[2]))
                end
                if pack3d !== nothing
                    pb = p_bulk === nothing ? 0.0f0 : Float32(p_bulk[i])
                    sv = shift_vel === nothing ? zero(SVector{3, Float32}) : shift_vel[i]
                    mi = pmass === nothing ? m₀_f32 : Float32(pmass[i])
                    pack3d[i] = SVector{8, Float32}(
                        Float32(lam_new[1]), Float32(lam_new[2]), Float32(lam_new[3]), pb,
                        Float32(sv[1]), Float32(sv[2]), Float32(sv[3]), mi)
                end
            else
                if lam_shift !== nothing
                    lam_shift[i] = zero(SVector{4, Float32})
                end
                if pack3d !== nothing
                    pb = p_bulk === nothing ? 0.0f0 : Float32(p_bulk[i])
                    sv = shift_vel === nothing ? zero(SVector{3, Float32}) : shift_vel[i]
                    mi = pmass === nothing ? m₀_f32 : Float32(pmass[i])
                    pack3d[i] = SVector{8, Float32}(
                        0.0f0, 0.0f0, 0.0f0, pb,
                        Float32(sv[1]), Float32(sv[2]), Float32(sv[3]), AllActive ? mi : -mi)
                end
            end
            i += stride
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# 2-Level Cell-Aggregate Galerkin Coarse-Grid Warm-Start (A_c = P^T A P)
# ---------------------------------------------------------------------------

function _cp_coarse_zero_kernel!(r_c, lam_c, dmat_c, off_c, scalars_c, nc::Int32, step, ::Val{D}, ::Val{T}, ::Val{S}) where {D, T, S}
    _cp_step_active(step) || return nothing
    i = thread_index()
    if i == Int32(1)
        @inbounds for s in Int32(1):Int32(4)
            scalars_c[s] = 0.0
        end
    end
    i > nc && return nothing
    nslots = D == 2 ? Int32(8) : Int32(26)
    @inbounds begin
        r_c[i] = zero(SVector{D, T})
        lam_c[i] = zero(SVector{D, T})
        dmat_c[i] = zero(SVector{S, T})
        for s in Int32(1):nslots
            off_c[i, s] = zero(SVector{S, T})
        end
    end
    return nothing
end

@inline function _reg_sym_inv_vec(m::SVector{3, T}) where {T}
    return _reg_sym_inv(SMatrix{2, 2, T, 4}(m[1], m[2], m[2], m[3]))
end
@inline function _reg_sym_inv_vec(m::SVector{6, T}) where {T}
    return _reg_sym_inv(SMatrix{3, 3, T, 9}(m[1], m[2], m[3], m[2], m[4], m[5], m[3], m[5], m[6]))
end

function _cp_coarse_diag_inv_kernel!(r_c, z_c, p_c, dmat_c, dinv_c, scalars_c, nc::Int32, step, ::Val{D}, ::Val{T}, ::Val{S}) where {D, T, S}
    _cp_step_active(step) || return nothing
    i = thread_index()
    rz_loc = 0.0
    if i <= nc
        @inbounds begin
            ok, Dreg, Dinv = _reg_sym_inv_vec(dmat_c[i])
            if ok
                ri = r_c[i]
                zi = _sym_mul(Dinv, ri)
                dmat_c[i] = Dreg
                dinv_c[i] = Dinv
                z_c[i] = zi
                p_c[i] = zi
                rz_loc = Float64(dot(ri, zi))
            else
                dmat_c[i] = zero(SVector{S, T})
                dinv_c[i] = zero(SVector{S, T})
                z_c[i] = zero(SVector{D, T})
                p_c[i] = zero(SVector{D, T})
            end
        end
    end
    _block_atomic_add_f64!(scalars_c, Int32(1), rz_loc, Val(8))
    return nothing
end

function _cp_coarse_spmv_kernel!(Ap_c, p_c, dmat_c, off_c, scalars_c, cdims::NTuple{D, Int32}, nc::Int32,
                                 cur::Int32, nxt::Int32, step, ::Val{T}) where {D, T}
    _cp_step_active(step) || return nothing
    i = thread_index()
    if i == Int32(1)
        @inbounds scalars_c[Int32(1) + nxt] = 0.0
    end
    pAp_loc = 0.0
    if i <= nc
        @inbounds begin
            dm = dmat_c[i]
            if dm[1] > zero(T)
                pi_v = p_c[i]
                acc = _sym_mul(dm, pi_v)
                idx0 = i - Int32(1)
                ncx = cdims[1]
                cx = idx0 % ncx
                if D == 2
                    cy = idx0 ÷ ncx
                    ncy = cdims[2]
                    slot = Int32(0)
                    for dy in Int32(-1):Int32(1)
                        ny_c = cy + dy
                        for dx in Int32(-1):Int32(1)
                            (dx == Int32(0) && dy == Int32(0)) && continue
                            slot += Int32(1)
                            nx_c = cx + dx
                            if nx_c >= Int32(0) && nx_c < ncx && ny_c >= Int32(0) && ny_c < ncy
                                nb = Int32(1) + nx_c + ncx * ny_c
                                acc -= _sym_mul(off_c[i, slot], p_c[nb])
                            end
                        end
                    end
                else
                    ncy = cdims[2]; ncz = cdims[3]
                    rem_yz = idx0 ÷ ncx
                    cy = rem_yz % ncy
                    cz = rem_yz ÷ ncy
                    slot = Int32(0)
                    for dz in Int32(-1):Int32(1)
                        nz_c = cz + dz
                        for dy in Int32(-1):Int32(1)
                            ny_c = cy + dy
                            for dx in Int32(-1):Int32(1)
                                (dx == Int32(0) && dy == Int32(0) && dz == Int32(0)) && continue
                                slot += Int32(1)
                                nx_c = cx + dx
                                if nx_c >= Int32(0) && nx_c < ncx && ny_c >= Int32(0) && ny_c < ncy && nz_c >= Int32(0) && nz_c < ncz
                                    nb = Int32(1) + nx_c + ncx * (ny_c + ncy * nz_c)
                                    acc -= _sym_mul(off_c[i, slot], p_c[nb])
                                end
                            end
                        end
                    end
                end
                Ap_c[i] = acc
                pAp_loc = Float64(dot(pi_v, acc))
            else
                Ap_c[i] = zero(SVector{D, T})
            end
        end
    end
    _block_atomic_add_f64!(scalars_c, Int32(3) + cur, pAp_loc, Val(8))
    return nothing
end

function _cp_coarse_update_kernel!(lam_c, r_c, z_c, p_c, Ap_c, dinv_c, scalars_c, nc::Int32,
                                   cur::Int32, nxt::Int32, step, ::Val{T}) where {T}
    _cp_step_active(step) || return nothing
    i = thread_index()
    if i == Int32(1)
        @inbounds scalars_c[Int32(3) + nxt] = 0.0
    end
    rz_loc = 0.0
    if i <= nc
        @inbounds if dinv_c[i][1] > zero(T)
            rz_cur = scalars_c[Int32(1) + cur]
            pAp_cur = scalars_c[Int32(3) + cur]
            alpha = (pAp_cur > 1e-30 && rz_cur > 1e-30) ? T(rz_cur / pAp_cur) : zero(T)
            lam_c[i] = lam_c[i] + alpha * p_c[i]
            ri_new = r_c[i] - alpha * Ap_c[i]
            zi_new = _sym_mul(dinv_c[i], ri_new)
            r_c[i] = ri_new
            z_c[i] = zi_new
            rz_loc = Float64(dot(ri_new, zi_new))
        end
    end
    _block_atomic_add_f64!(scalars_c, Int32(1) + nxt, rz_loc, Val(8))
    return nothing
end

function _cp_coarse_p_update_kernel!(p_c, z_c, dinv_c, scalars_c, nc::Int32,
                                     cur::Int32, nxt::Int32, step, ::Val{T}) where {T}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > nc && return nothing
    @inbounds if dinv_c[i][1] > zero(T)
        rz_cur = scalars_c[Int32(1) + cur]
        rz_nxt = scalars_c[Int32(1) + nxt]
        beta = (rz_cur > 1e-30 && rz_nxt > 1e-30) ? T(rz_nxt / rz_cur) : zero(T)
        p_c[i] = z_c[i] + beta * p_c[i]
    end
    return nothing
end

function _cp_coarse_prolong_kernel!(lam_fine, p_fine, lam_c, active,
                                    Position, CellID, gridarg, SimKernel, cdims::NTuple{D, Int32}, shifts::NTuple{D, Int32},
                                    n_active::Int32, step) where {D}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds active[i] == UInt8(0) && return nothing
    grid = load_grid(gridarg)
    TP = eltype(eltype(Position))
    inv_s = bin_scale(grid, TP(SimKernel.H⁻¹))
    @inbounds begin
        c = _cp_stencil_cell(CellID, i, Int32(1), grid, Position[i], inv_s)
        Ci = _cp_coarse_lin(_cp_coarse_coords(grid, c, shifts, cdims), cdims)
        dl = lam_c[Ci]
        lam_fine[i] = lam_fine[i] + dl
        p_fine[i] = dl
    end
    return nothing
end

function _cp_coarse_refresh_r_kernel!(r_fine, p_fine, Ap_fine, dmat_fine,
                                      active, scalars, n_active::Int32, step)
    _cp_step_active(step) || return nothing
    i = thread_index()
    if i == Int32(1)
        @inbounds scalars[Int32(4)] = 0.0
    end
    rz_loc = 0.0
    if i <= n_active
        @inbounds if active[i] != UInt8(0)
            ri_new = r_fine[i] - Ap_fine[i]
            zi_new = _sym_mul(_sym_inv(dmat_fine[i]), ri_new)
            r_fine[i] = ri_new
            p_fine[i] = zi_new
            rz_loc = Float64(dot(ri_new, zi_new))
        end
    end
    _block_atomic_add_f64!(scalars, Int32(1), rz_loc, Val(8))
    return nothing
end

function _ensure_coarse_workspace!(ws::ConservativePressureWorkspace{D, T, S}, grid) where {D, T, S}
    # If already pre-allocated on host (e.g., via reorder_conservative_pressure! outside CUDA graph capture),
    # avoid any device-to-host Array(grid)[1] read during graph capture!
    if !(grid isa CellGrid) && ws.coarse !== nothing
        return ws.coarse
    end
    g = grid isa CellGrid ? grid : Array(grid)[1]
    R = Int32(reach(g))
    Rx = Int32(x_reach(g))
    shifts = D == 2 ? (_cp_coarse_shift(Rx), _cp_coarse_shift(R)) :
                      (_cp_coarse_shift(Rx), _cp_coarse_shift(R), _cp_coarse_shift(R))
    cdims = ntuple(d -> ((g.dims[d] - Int32(1)) >> shifts[d]) + Int32(1), Val(D))
    if ws.coarse === nothing || ws.coarse.dims != cdims || ws.coarse.shifts != shifts
        ws.coarse = CoarseCPWorkspace{D, T, S}(cdims, shifts)
    end
    return ws.coarse
end

# ---------------------------------------------------------------------------
# Mixed-Precision Float32 Defect-Correction Inner PCG (for Float64 Runs)
# ---------------------------------------------------------------------------

function _cp_cast_to_f32_kernel!(pos32, inv_rho32, lam32, r32, p32, dmat32,
                                 mu32, r_mu32, p_mu32, d_mu32,
                                 Position, Density, InvDensity, r64, p64, dmat64,
                                 r_mu64, p_mu64, d_mu64,
                                 n_total::Int32, n_active::Int32, step,
                                 ::Val{D}, ::Val{S}, ::Val{ApplyDensity}) where {D, S, ApplyDensity}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_total && return nothing
    @inbounds begin
        x0 = Position[1]
        pos32[i] = SVector{D, Float32}(Position[i] - x0)
        inv_rho32[i] = Float32(_cp_inv_rho(InvDensity, Density, i, Float64))
        if i <= n_active
            lam32[i] = zero(SVector{D, Float32})
            r32[i] = SVector{D, Float32}(r64[i])
            p32[i] = SVector{D, Float32}(p64[i])
            dmat32[i] = SVector{S, Float32}(dmat64[i])
            if ApplyDensity
                mu32[i] = 0.0f0
                r_mu32[i] = Float32(r_mu64[i])
                p_mu32[i] = Float32(p_mu64[i])
                d_mu32[i] = Float32(d_mu64[i])
            end
        end
    end
    return nothing
end

function _cp_accum_from_f32_kernel!(lam64, lam32, mu64, mu32, active, n_active::Int32, step,
                                    ::Val{D}, ::Val{ApplyDensity}) where {D, ApplyDensity}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if active[i] != UInt8(0)
        lam64[i] = lam64[i] + SVector{D, Float64}(lam32[i])
        if ApplyDensity
            mu64[i] = mu64[i] + Float64(mu32[i])
        end
    end
    return nothing
end

# Standalone full acceleration kernel: a_i = (F_i^SPH + ∑_j ΔF_ij) / m_0
function _cp_accel_kernel!(Acceleration, lam, active, Position, Density, Pressure, CellStart, gridarg,
                           SimKernel, m₀::T, beta::T, n::Int32, periodicity, ::Val{EdgeWeight}) where {T, EdgeWeight}
    i = thread_index()
    i > n && return nothing
    grid = load_grid(gridarg)
    D = length(eltype(Position))
    TP = eltype(eltype(Position))
    (; h⁻¹, H, H⁻¹, H²) = SimKernel
    R = _cp_stencil_reach(grid, periodicity)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    n_img = _cp_periodic_shift_count(periodicity)
    @inbounds begin
        xi = Position[i]
        Vi = m₀ / Density[i]
        pi = Pressure[i]
        li = lam[i]
        act_i = active[i] != UInt8(0)
        f_acc = zero(SVector{D, T})
        for img in Int32(1):n_img
            active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
            active_img || continue
            xq = xi + shift
            c = linear_cell(grid, cell_coords(xq, inv_s))
            for dz in dz_lo:dz_hi
                zoff = dz * ny
                for dy in -R:R
                    jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, (dy + zoff) * nx, xq, dy, dz, nothing, H)
                    j = jlo
                    while j <= jhi
                        if j != i
                            xij = SVector{D, T}(xq - Position[j])
                            r2 = dot(xij, xij)
                            if r2 <= H² && r2 > zero(T)
                                d = CUDA.sqrt(r2)
                                inv_d = inv(d)
                                q = d * h⁻¹
                                Vj = m₀ / Density[j]
                                pj = Pressure[j]
                                g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                Asph = (Vi * Vj) * g
                                f_acc -= (pi + pj) * Asph
                                if act_i || active[j] != UInt8(0)
                                    e = xij * inv_d
                                    wij_sph = abs(dot(Asph, e))
                                    wij_gl = EdgeWeight === :kernel ? wij_sph : (_cp_gl_c(SimKernel, q, xij, d, inv_d, Vi * Vj, Val(EdgeWeight)) * r2)
                                    df_mag = wij_gl * dot(li - lam[j], e)
                                    if isfinite(beta)
                                        lim = beta * abs(pi + pj) * wij_sph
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
        end
        Acceleration[i] = f_acc / m₀
    end
    return nothing
end

@inline function _cp_reg_force_over_d(xij::SVector{D, T}, d::T, inv_d::T,
                                      vi, vj, r0_inv::T, k_el::T, k_damp::T) where {D, T}
    xi = one(T) - d * r0_inv
    f_mag = k_el * (xi * xi)
    if k_damp > zero(T) && vi !== nothing && vj !== nothing
        vn = dot(vi - vj, xij) * inv_d
        if vn < zero(T)
            f_mag -= k_damp * xi * vn
        end
    end
    return f_mag * inv_d
end

# Solver additive delta kernel on top of standard symmetric SPH:
#   Acceleration[i] += (1 / m_0) ∑_j [clamp(w_ij ((λ_i - λ_j)·e_ij), -lim, lim) e_ij + F_ij^reg]
#   and (when ApplyDensity=true) fused K=1 pairwise-conservative continuity correction:
#   dρdtI[i]        += (ρ_i / V_i) ∑_{j active fluid} w_ij (μ_i - μ_j)
# Free-surface fluid edges (!active[i] || !active[j]) carry zero flux (Neumann), while solid walls
# carry λ_wall = 0 (Dirichlet) for momentum and zero flux (Neumann) for continuity.
# Variational adjoint stress on fluid and wall particles. Consistent SalihBC uses the
# tangential part of the fluid-wall velocity differences and a trace-free
# strain. Its force kernel applies the same tangent projection to the pair
# traction. The adjoint identity holds for the extended velocity field at
# fixed geometry, and the pair forces are antisymmetric.
function _cp_visc_tau_kernel!(tau_out, vel_grad_out, free_surface_mask, Position, Density, InvDensity, Velocity, ParticleType,
                              CellStart, WallCellStart, CellID, boundary_data, gridarg, cell_overflow, SimKernel,
                              m₀::T, nu0::T, fs_thresh::T, r_g_inv::T, n_total::Int32, step, periodicity,
                              ::Val{Partitioned}, ::Val{SphClip}, ::Val{FastMath},
                              ::Val{ConsistentWall}, ::Val{UseVisc} = Val(true),
                              ::Val{UseVelFilter} = Val(false), pmass = nothing) where {T, Partitioned, SphClip, FastMath, ConsistentWall, UseVisc, UseVelFilter}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_total && return nothing
    D = length(eltype(Position))
    L = D * D
    @inbounds pti = Int32(ParticleType[i])
    if pti == Int32(Frozen)
        @inbounds begin
            UseVisc && (tau_out[i] = zero(SMatrix{D, D, T, L}))
            UseVelFilter && i <= (length(vel_grad_out) % Int32) && (vel_grad_out[i] = zero(SMatrix{D, D, T, L}))
        end
        return nothing
    end
    is_fluid_i = pti == Int32(Fluid)
    if is_fluid_i && free_surface_mask !== nothing && (@inbounds free_surface_mask[i] != UInt8(0))
        @inbounds begin
            UseVisc && (tau_out[i] = zero(SMatrix{D, D, T, L}))
            UseVelFilter && (vel_grad_out[i] = zero(SMatrix{D, D, T, L}))
        end
        return nothing
    end
    # Deep inactive wall layers (> H from any fluid) never interact with fluid pairs;
    # skip their neighbor traversal immediately for exact bit-for-bit output at lower cost.
    if !is_fluid_i && boundary_data !== nothing
        @inbounds begin
            slots = boundary_data.slots
            slot_i = slots === nothing ? i : slots[i]
            if slot_i != Int32(0) && !boundary_data.active[slot_i]
                UseVisc && (tau_out[i] = zero(SMatrix{D, D, T, L}))
                return nothing
            end
        end
    end
    grid = load_grid(gridarg)
    TP = eltype(eltype(Position))
    (; h⁻¹, H, H⁻¹, H²) = SimKernel
    R = _cp_stencil_reach(grid, periodicity)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    use_clip = SphClip && periodicity === nothing && grid isa CellGrid
    s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
    s_clip = use_clip ? cell_size(grid, H) : zero(T)
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    need_w = is_fluid_i && (fs_thresh > zero(T))
    n_img = _cp_periodic_shift_count(periodicity)
    @inbounds begin
        xi = Position[i]
        mi = is_fluid_i ? _cp_mass(pmass, i, m₀) : m₀
        Vi = mi * _cp_inv_rho(InvDensity, Density, i, T)
        vi = is_fluid_i ? Velocity[i] : _cp_wall_visc_vel(boundary_data, Velocity, i)
        Bi = zero(SMatrix{D, D, T, L})
        Jv = zero(SMatrix{D, D, T, L})
        # Compactly weighted unprojected velocity gradient (radius r_g = min(H, 2.85*dx))
        # for the 4th-order high-pass filter so thin shear layers and separation bubbles
        # (lambda ~ 0.25m) are resolved accurately even when H >> 3*dx.
        Bi_c = UseVelFilter ? zero(SMatrix{D, D, T, L}) : nothing
        Jv_c = UseVelFilter ? zero(SMatrix{D, D, T, L}) : nothing
        w_sum = need_w ? (Vi * Wᵢⱼ(SimKernel, zero(T))) : zero(T)
        min_d2_fs = H²
        WallStart = (Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
        for img in Int32(1):n_img
            active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
            active_img || continue
            xq = xi + shift
            c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
            relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? _rel_finite(relᵢ) : false
            for dz in dz_lo:dz_hi
                δ_dz = δ_ov; r_z² = zero(T); ok_dz = rel_ok
                if use_clip && D == 3
                    δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                    r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                    ok_dz && r_z² > H² && continue
                end
                zoff = dz * ny
                for dy in -R:R
                    rowoff = (dy + zoff) * nx
                    dx_lo = Int32(0); dx_hi = Int32(-1)
                    if use_clip
                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    end
                    j = jlo
                    while j <= jhi
                        if j != i && (Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                            xij = SVector{D, T}(xq - Position[j])
                        r2 = dot(xij, xij)
                        if r2 <= H² && r2 > zero(T)
                            is_fluid_j = Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                            if is_fluid_i && is_fluid_j && free_surface_mask !== nothing && free_surface_mask[j] != UInt8(0)
                                min_d2_fs = min(min_d2_fs, r2)
                            end
                            inv_d = _cp_inv_d(r2, Val(FastMath))
                            d = r2 * inv_d
                            q = d * h⁻¹
                            mj = is_fluid_j ? _cp_mass(pmass, j, m₀) : m₀
                            Vj = mj * _cp_inv_rho(InvDensity, Density, j, T)
                            if need_w && has_radial_gradient(SimKernel)
                                wj, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                g = rf * xij
                                w_sum += Vj * wj
                            elseif has_radial_gradient(SimKernel)
                                g = radial_gradient_factor(SimKernel, q, d) * xij
                            else
                                g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                if need_w
                                    w_sum += Vj * Wᵢⱼ(SimKernel, q)
                                end
                            end
                            vj = is_fluid_j ? Velocity[j] : _cp_wall_visc_vel(boundary_data, Velocity, j)
                            dv_full = vj - vi
                            if UseVelFilter && is_fluid_i
                                u_g = d * r_g_inv
                                if u_g < one(T)
                                    w_g = one(T) - u_g
                                    gc = (w_g * w_g) * g
                                    Bi_c += -Vj * (xij * gc')
                                    Jv_c += Vj * (dv_full * gc')
                                end
                            end
                            if UseVisc
                                Bi += -Vj * (xij * g')
                                dv = (ConsistentWall && is_fluid_i != is_fluid_j) ?
                                    _cp_wall_tang_dv(boundary_data, dv_full, is_fluid_i ? j : i, is_fluid_i ? i : j) : dv_full
                                Jv += Vj * (dv * g')
                            end
                        end
                    end
                    j += Int32(1)
                end
                if WallStart !== nothing
                    wlo, whi = use_clip ? clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi) : _cp_row_range(periodicity, grid, WallStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    widx = wlo
                    while widx <= whi
                        if widx != i
                            xij = SVector{D, T}(xq - Position[widx])
                            r2 = dot(xij, xij)
                            if r2 <= H² && r2 > zero(T)
                                inv_d = _cp_inv_d(r2, Val(FastMath))
                                d = r2 * inv_d
                                q = d * h⁻¹
                                Vw = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                                if need_w && has_radial_gradient(SimKernel)
                                    ww, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                    g = rf * xij
                                    w_sum += Vw * ww
                                elseif has_radial_gradient(SimKernel)
                                    g = radial_gradient_factor(SimKernel, q, d) * xij
                                else
                                    g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                    if need_w
                                        w_sum += Vw * Wᵢⱼ(SimKernel, q)
                                    end
                                end
                                vw = _cp_wall_visc_vel(boundary_data, Velocity, widx)
                                dv_full = vw - vi
                                if UseVelFilter && is_fluid_i
                                    u_g = d * r_g_inv
                                    if u_g < one(T)
                                        w_g = one(T) - u_g
                                        gc = (w_g * w_g) * g
                                        Bi_c += -Vw * (xij * gc')
                                        Jv_c += Vw * (dv_full * gc')
                                    end
                                end
                                if UseVisc
                                    Bi += -Vw * (xij * g')
                                    dv = (ConsistentWall && is_fluid_i) ?
                                        _cp_wall_tang_dv(boundary_data, dv_full, widx, i) : dv_full
                                    Jv += Vw * (dv * g')
                                end
                            end
                        end
                        widx += Int32(1)
                    end
                end
            end
        end
        end
        si = one(T)
        if is_fluid_i
            s_fs = free_surface_mask === nothing ? one(T) : _cp_fs_ramp(min_d2_fs, H, H²)
            if s_fs <= zero(T)
                si = zero(T)
            elseif fs_thresh > zero(T)
                if w_sum > fs_thresh
                    t = clamp((w_sum - fs_thresh) / T(0.10), zero(T), one(T))
                    si = s_fs * t * t * (T(3) - T(2) * t)
                else
                    si = zero(T)
                end
            else
                si = s_fs
            end
        end
        # Velocity-filter-only passes skip the full-support B/J moments; a singular
        # compact moment then leaves the filter on its plain velocity differences.
        okB, Binv = (UseVisc && si > zero(T)) ? _safe_B_inv(Bi) : (false, zero(SMatrix{D, D, T, L}))
        if UseVisc
            tau_out[i] = okB ? _cp_var_tau(Jv, Binv, si * Density[i] * nu0, Val(ConsistentWall)) :
                zero(SMatrix{D, D, T, L})
        end
        if UseVelFilter && is_fluid_i
            if si > zero(T)
                okBc, Binv_c = _safe_B_inv_scaled(Bi_c)
                vel_grad_out[i] = okBc ? (Jv_c * Binv_c) : (okB ? (Jv * Binv) : zero(SMatrix{D, D, T, L}))
            else
                vel_grad_out[i] = zero(SMatrix{D, D, T, L})
            end
        end
    end
    return nothing
end

# When UseReg=true, the strictly-central short-range regularizer F_ij^reg (r_ij < r_0) acts on all
# fluid-fluid and fluid-wall pairs (including free-surface particles) while conserving exact momentum.
function _cp_solver_apply_delta_kernel!(Acceleration, dρdtI, lam, mu, tau, vel_grad, active,
                                        Position, Density, InvDensity, Velocity, Pressure, ParticleType,
                                        CellStart, WallCellStart, CellID, boundary_data, gridarg, cell_overflow, SimKernel,
                                        m₀::T, c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, beta::T, p_shift_lim::T, p_shift_pot::T,
                                        r0_sq::T, r0_inv::T, k_el::T, k_damp::T, alpha_v::T, nu0::T, nu_hp::T, r_hp_inv::T,
                                        n_active::Int32, step, periodicity, ::Val{Partitioned}, ::Val{ApplyDensity},
                                        ::Val{SphClip}, ::Val{FastMath}, ::Val{UseReg}, ::Val{EdgeWeight},
                                        ::Val{UsePot}, ::Val{UseVisc}, ::Val{ConsistentWall},
                                        ::Val{UseVelFilter} = Val(false), pmass = nothing, p_bulk = nothing) where {T, Partitioned, ApplyDensity, SphClip, FastMath, UseReg, EdgeWeight, UsePot, UseVisc, ConsistentWall, UseVelFilter}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if (!Partitioned && Int32(ParticleType[i]) != Int32(Fluid))
        return nothing
    end
    @inbounds act_i = active[i] != UInt8(0)
    if !UseReg && !act_i && p_bulk === nothing
        return nothing
    end
    grid = load_grid(gridarg)
    D = length(eltype(Position))
    TP = eltype(eltype(Position))
    (; h⁻¹, H, H⁻¹, H², η²) = SimKernel
    R = _cp_stencil_reach(grid, periodicity)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    use_clip = SphClip && periodicity === nothing && grid isa CellGrid
    s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
    s_clip = use_clip ? cell_size(grid, H) : zero(T)
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    n_img = _cp_periodic_shift_count(periodicity)
    @inbounds begin
        xi = Position[i]
        ρi = (ApplyDensity || UseVisc || UseVelFilter) ? Density[i] : zero(T)
        mi = _cp_mass(pmass, i, m₀)
        Vi = mi * _cp_inv_rho(InvDensity, Density, i, T)
        Vi_m0 = Vi * m₀
        pi = (act_i && isfinite(beta)) ? _cp_pressure(Pressure, Density, i, c₀, ρ₀, ρ₀⁻¹, p_bg) : zero(T)
        vi = ((UseReg || UseVisc || UseVelFilter) && Velocity !== nothing) ? Velocity[i] : zero(SVector{D, T})
        li = act_i ? lam[i] : zero(SVector{D, T})
        mui = (ApplyDensity && act_i) ? mu[i] : zero(T)
        tau_i = (UseVisc && act_i) ? tau[i] : zero(eltype(tau))
        G_i = (UseVelFilter && act_i) ? vel_grad[i] : zero(eltype(vel_grad))
        qb_i = p_bulk === nothing ? zero(T) : p_bulk[i]
        df_acc = zero(SVector{D, T})
        dQ_acc = zero(T)
        WallStart = (Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
        for img in Int32(1):n_img
            active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
            active_img || continue
            xq = xi + shift
            c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
            relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? _rel_finite(relᵢ) : false
            for dz in dz_lo:dz_hi
                δ_dz = δ_ov
                r_z² = zero(T)
                ok_dz = rel_ok
                if use_clip && D == 3
                    δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                    r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                    if ok_dz && r_z² > H²
                        continue
                    end
                end
                zoff = dz * ny
                for dy in -R:R
                    rowoff = (dy + zoff) * nx
                    dx_lo = Int32(0); dx_hi = Int32(-1)
                    if use_clip
                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    end
                    j = jlo
                    while j <= jhi
                        if j != i && (Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                            is_fluid_j = Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                            act_j = is_fluid_j && active[j] != UInt8(0)
                            do_cp = act_i && (!is_fluid_j || act_j)
                            if do_cp || UseReg || p_bulk !== nothing
                                xij = SVector{D, T}(xq - Position[j])
                            r2 = dot(xij, xij)
                            if r2 > zero(T) && (((do_cp || p_bulk !== nothing) && r2 <= H²) || (UseReg && r2 < r0_sq))
                                inv_d = _cp_inv_d(r2, Val(FastMath))
                                d = r2 * inv_d
                                df_over_d = zero(T)
                                if do_cp && r2 <= H²
                                    q = d * h⁻¹
                                    mj = is_fluid_j ? _cp_mass(pmass, j, m₀) : m₀
                                    ViVj = Vi * (mj * _cp_inv_rho(InvDensity, Density, j, T))
                                    cij = _cp_gl_c(SimKernel, q, xij, d, inv_d, ViVj, Val(EdgeWeight))
                                    lj = is_fluid_j ? lam[j] : zero(SVector{D, T})
                                    df_over_d = cij * dot(li - lj, xij)
                                    if isfinite(beta)
                                        pj = _cp_pressure(Pressure, Density, j, c₀, ρ₀, ρ₀⁻¹, p_bg)
                                        cij_lim = EdgeWeight === :kernel ? cij : _cp_radial_c(SimKernel, q, xij, d, inv_d, ViVj)
                                        p_pair = is_fluid_j ? (pi + pj) : _cp_wall_pressure_sum(boundary_data, pi, pj)
                                        df_over_d = _cp_clamp_pair_force(df_over_d, p_pair, beta, p_shift_lim, cij_lim * d)
                                    end
                                    if UsePot
                                        cij_pot = EdgeWeight === :kernel ? cij : _cp_radial_c(SimKernel, q, xij, d, inv_d, ViVj)
                                        df_over_d += (T(2) * p_shift_pot) * (cij_pot * d)
                                    end
                                    if ApplyDensity && act_j
                                        dQ_acc += (cij * r2) * (mui - mu[j])
                                    end
                                    u_hp = UseVelFilter ? (d * r_hp_inv) : one(T)
                                    if UseVisc || (UseVelFilter && is_fluid_j && u_hp < one(T))
                                        g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xij) : ∇Wᵢⱼ(SimKernel, q, xij, d)
                                        m_base = (T(4) * mi * mj * dot(xij, g)) / ((r2 + η²) * (ρi + Density[j]))
                                        if UseVisc
                                            f_stress = ViVj * ((tau_i + tau[j]) * g)
                                            # Apply the same tangent projector as in the
                                            # strain assembly to keep the discrete adjoint.
                                            if ConsistentWall && !is_fluid_j
                                                f_stress = _cp_wall_tang_dv(boundary_data, f_stress, j, i)
                                            end
                                            vj_v = is_fluid_j ? Velocity[j] : _cp_wall_visc_vel(boundary_data, Velocity, j)
                                            dv_mor = is_fluid_j ? (vi - vj_v) : _cp_wall_tang_dv(boundary_data, vi - vj_v, j, i)
                                            df_acc += alpha_v * (f_stress - (m_base * nu0) * dv_mor)
                                        end
                                        if UseVelFilter && is_fluid_j && u_hp < one(T)
                                            w_hp = one(T) - u_hp
                                            eij = (vi - Velocity[j]) - T(0.5) * ((G_i + vel_grad[j]) * xij)
                                            df_acc += (m_base * nu_hp * (w_hp * w_hp)) * eij
                                        end
                                    end
                                end
                                if p_bulk !== nothing && r2 <= H²
                                    Vj_b = (is_fluid_j ? _cp_mass(pmass, j, m₀) : m₀) * _cp_inv_rho(InvDensity, Density, j, T)
                                    qb_j = is_fluid_j ? p_bulk[j] : qb_i
                                    df_acc -= (Vi * Vj_b * (qb_i + qb_j)) * _cp_kernel_gradient(SimKernel, d * h⁻¹, xij, d)
                                end
                                if UseReg && r2 < r0_sq
                                    vj = Velocity !== nothing ? Velocity[j] : nothing
                                    df_over_d += _cp_reg_force_over_d(xij, d, inv_d, vi, vj, r0_inv, k_el, k_damp)
                                end
                                df_acc += df_over_d * xij
                            end
                        end
                    end
                    j += Int32(1)
                end
                if WallStart !== nothing
                    wlo, whi = use_clip ? clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi) : _cp_row_range(periodicity, grid, WallStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    widx = wlo
                    while widx <= whi
                        xij = SVector{D, T}(xq - Position[widx])
                        r2 = dot(xij, xij)
                        if r2 > zero(T) && (((act_i || p_bulk !== nothing) && r2 <= H²) || (UseReg && r2 < r0_sq))
                            inv_d = _cp_inv_d(r2, Val(FastMath))
                            d = r2 * inv_d
                            df_over_d = zero(T)
                            if act_i && r2 <= H²
                                q = d * h⁻¹
                                ViVw = Vi_m0 * _cp_inv_rho(InvDensity, Density, widx, T)
                                cij = _cp_gl_c(SimKernel, q, xij, d, inv_d, ViVw, Val(EdgeWeight))
                                df_over_d = cij * dot(li, xij)
                                if isfinite(beta)
                                    pw = _cp_pressure(Pressure, Density, widx, c₀, ρ₀, ρ₀⁻¹, p_bg)
                                    cij_lim = EdgeWeight === :kernel ? cij : _cp_radial_c(SimKernel, q, xij, d, inv_d, ViVw)
                                    p_pair = _cp_wall_pressure_sum(boundary_data, pi, pw)
                                    df_over_d = _cp_clamp_pair_force(df_over_d, p_pair, beta, p_shift_lim, cij_lim * d)
                                end
                                if UsePot
                                    cij_pot = EdgeWeight === :kernel ? cij : _cp_radial_c(SimKernel, q, xij, d, inv_d, ViVw)
                                    df_over_d += (T(2) * p_shift_pot) * (cij_pot * d)
                                end
                                if UseVisc
                                    g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xij) : ∇Wᵢⱼ(SimKernel, q, xij, d)
                                    f_stress = ViVw * ((tau_i + tau[widx]) * g)
                                    if ConsistentWall
                                        f_stress = _cp_wall_tang_dv(boundary_data, f_stress, widx, i)
                                    end
                                    vw_v = _cp_wall_visc_vel(boundary_data, Velocity, widx)
                                    dv_mor = _cp_wall_tang_dv(boundary_data, vi - vw_v, widx, i)
                                    mor_fac = (T(4) * mi * m₀ * nu0 * dot(xij, g)) / ((r2 + η²) * (ρi + Density[widx]))
                                    df_acc += alpha_v * (f_stress - mor_fac * dv_mor)
                                end
                            end
                            if p_bulk !== nothing && r2 <= H²
                                Vw_b = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                                df_acc -= (Vi * Vw_b * (T(2) * qb_i)) * _cp_kernel_gradient(SimKernel, d * h⁻¹, xij, d)
                            end
                            if UseReg && r2 < r0_sq
                                vw = Velocity !== nothing ? Velocity[widx] : nothing
                                df_over_d += _cp_reg_force_over_d(xij, d, inv_d, vi, vw, r0_inv, k_el, k_damp)
                            end
                            df_acc += df_over_d * xij
                        end
                        widx += Int32(1)
                    end
                end
            end
        end
        end
        Acceleration[i] += df_acc / mi
        if ApplyDensity && act_i
            dρdtI[i] += (ρi / Vi) * dQ_acc
        end
    end
    return nothing
end

# Pure-gather opposite reaction onto Floating particles so fluid + floating linear AND angular
# momentum are conserved to machine precision (even with custom floating interaction_mass).
function _cp_solver_floating_reaction_kernel!(Acceleration, lam, tau, active,
                                              Position, Density, InvDensity, Velocity, Pressure, ParticleType,
                                              GroupMarker, floating_indices, floating_masses,
                                              CellStart, CellID, boundary_data, gridarg, cell_overflow, SimKernel,
                                              m₀::T, c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, beta::T, p_shift_lim::T, p_shift_pot::T,
                                              r0_sq::T, r0_inv::T, k_el::T, k_damp::T, alpha_v::T, nu0::T,
                                              n_floating::Int32, step, periodicity, ::Val{Partitioned},
                                              ::Val{SphClip}, ::Val{FastMath}, ::Val{UseReg}, ::Val{EdgeWeight},
                                              ::Val{UsePot}, ::Val{UseVisc}, ::Val{ConsistentWall},
                                              pmass = nothing, p_bulk = nothing) where {T, Partitioned, SphClip, FastMath, UseReg, EdgeWeight, UsePot, UseVisc, ConsistentWall}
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
    (; h⁻¹, H, H⁻¹, H², η²) = SimKernel
    R = _cp_stencil_reach(grid, periodicity)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    use_clip = SphClip && periodicity === nothing && grid isa CellGrid
    s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
    s_clip = use_clip ? cell_size(grid, H) : zero(T)
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    n_img = _cp_periodic_shift_count(periodicity)
    @inbounds begin
        xw = Position[w]
        ρw = UseVisc ? Density[w] : zero(T)
        Vw_m0 = (m₀ * _cp_inv_rho(InvDensity, Density, w, T)) * m₀
        pw = isfinite(beta) ? _cp_pressure(Pressure, Density, w, c₀, ρ₀, ρ₀⁻¹, p_bg) : zero(T)
        vw = (UseReg && Velocity !== nothing) ? Velocity[w] : nothing
        vw_v = (UseVisc && Velocity !== nothing) ? _cp_wall_visc_vel(boundary_data, Velocity, w) : zero(SVector{D, T})
        tau_w = UseVisc ? tau[w] : zero(eltype(tau))
        df_w = zero(SVector{D, T})
        for img in Int32(1):n_img
            active_img, shift = _cp_periodic_shift(xw, TP(H), periodicity, img)
            active_img || continue
            xqw = xw + shift
            c = _cp_stencil_cell(CellID, w, img, grid, xqw, inv_s)
            relw, lzw = use_clip ? _cp_pair_rel_and_lz(xqw, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? _rel_finite(relw) : false
            for dz in dz_lo:dz_hi
                δ_dz = δ_ov
                r_z² = zero(T)
                ok_dz = rel_ok
                if use_clip && D == 3
                    δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzw + dz, T, Val(false))
                    r_z², ok_dz = sph_clip_dz_r2(relw, rel_ok, s_clip, H, δ_dz, dz)
                    if ok_dz && r_z² > H²
                        continue
                    end
                end
                zoff = dz * ny
                for dy in -R:R
                    rowoff = (dy + zoff) * nx
                    if use_clip
                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relw, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xqw, dy, dz, cell_overflow, H)
                    end
                    j = jlo
                    while j <= jhi
                        if j != w && (Partitioned || Int32(ParticleType[j]) == Int32(Fluid))
                            act_j = active[j] != UInt8(0)
                            if act_j || UseReg || p_bulk !== nothing
                                # Exact opposite of fluid j's fluid-wall term: x_jw = x_j - x_w
                                xjw = SVector{D, T}(Position[j] - xqw)
                            r2 = dot(xjw, xjw)
                            if r2 > zero(T) && (((act_j || p_bulk !== nothing) && r2 <= H²) || (UseReg && r2 < r0_sq))
                                inv_d = _cp_inv_d(r2, Val(FastMath))
                                d = r2 * inv_d
                                df_over_d = zero(T)
                                if act_j && r2 <= H²
                                    q = d * h⁻¹
                                    mj = _cp_mass(pmass, j, m₀)
                                    VwVj = (m₀ * _cp_inv_rho(InvDensity, Density, w, T)) * (mj * _cp_inv_rho(InvDensity, Density, j, T))
                                    cij = _cp_gl_c(SimKernel, q, xjw, d, inv_d, VwVj, Val(EdgeWeight))
                                    df_over_d = cij * dot(lam[j], xjw)
                                    if isfinite(beta)
                                        pj = _cp_pressure(Pressure, Density, j, c₀, ρ₀, ρ₀⁻¹, p_bg)
                                        cij_lim = EdgeWeight === :kernel ? cij : _cp_radial_c(SimKernel, q, xjw, d, inv_d, VwVj)
                                        p_pair = _cp_wall_pressure_sum(boundary_data, pj, pw)
                                        df_over_d = _cp_clamp_pair_force(df_over_d, p_pair, beta, p_shift_lim, cij_lim * d)
                                    end
                                    if UsePot
                                        cij_pot = EdgeWeight === :kernel ? cij : _cp_radial_c(SimKernel, q, xjw, d, inv_d, VwVj)
                                        df_over_d += (T(2) * p_shift_pot) * (cij_pot * d)
                                    end
                                    if UseVisc
                                        g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xjw) : ∇Wᵢⱼ(SimKernel, q, xjw, d)
                                        f_stress = VwVj * ((tau[j] + tau_w) * g)
                                        if ConsistentWall
                                            f_stress = _cp_wall_tang_dv(boundary_data, f_stress, w, j)
                                        end
                                        dv_mor = _cp_wall_tang_dv(boundary_data, Velocity[j] - vw_v, w, j)
                                        mor_fac = (T(4) * mj * m₀ * nu0 * dot(xjw, g)) / ((r2 + η²) * (Density[j] + ρw))
                                        df_w -= alpha_v * (f_stress - mor_fac * dv_mor)
                                    end
                                end
                                if p_bulk !== nothing && r2 <= H²
                                    mj_b = _cp_mass(pmass, j, m₀)
                                    VwVj_b = (m₀ * _cp_inv_rho(InvDensity, Density, w, T)) * (mj_b * _cp_inv_rho(InvDensity, Density, j, T))
                                    df_w += (T(2) * p_bulk[j] * VwVj_b) * _cp_kernel_gradient(SimKernel, d * h⁻¹, xjw, d)
                                end
                                if UseReg && r2 < r0_sq
                                    vj = Velocity !== nothing ? Velocity[j] : nothing
                                    df_over_d += _cp_reg_force_over_d(xjw, d, inv_d, vj, vw, r0_inv, k_el, k_damp)
                                end
                                df_w -= df_over_d * xjw
                            end
                            end
                        end
                    j += Int32(1)
                end
            end
        end
        end
        mw = floating_masses === nothing ? m₀ : floating_masses[GroupMarker[w]]
        Acceleration[w] += df_w / mw
    end
    return nothing
end

@inline _cp_is_dense_cellgrid(::CellGrid) = true
@inline _cp_is_dense_cellgrid(::CuVector{<:CellGrid}) = true
@inline _cp_is_dense_cellgrid(::Any) = false

@inline function _cp_ew_val(ew::Symbol)
    ew === :kernel   && return Val(:kernel)
    ew === :flat1    && return Val(:flat1)
    ew === :flat2    && return Val(:flat2)
    ew === :linear1  && return Val(:linear1)
    ew === :linear2  && return Val(:linear2)
    ew === :linear25 && return Val(:linear25)
    return Val(:kernel)
end

@inline function _cp_shift_val(p_shift::T, mode::Symbol) where {T}
    p_shift <= zero(T) && return Val(:none)
    mode === :wall_tangential   && return Val(:wall_tangential)
    mode === :isobar_tangential && return Val(:isobar_tangential)
    mode === :zero_work         && return Val(:zero_work)
    mode === :isotropic         && return Val(:isotropic)
    mode === :kernel_potential  && return Val(:kernel_potential)
    return Val(:none)
end

