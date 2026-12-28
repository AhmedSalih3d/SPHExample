# Included in GPUDualDevice. Distributed Dual-GPU physics extensions:
# - SalihBC geometry-free boundary normal & state sync
# - GPUFixedGrid + GPUGridExpansion global freezing across ranks
# - SimRotation & SimMotion (RotationMotion, PrescribedMotion, MotionSystem) via carried DualMotionRef
# - Floating bodies & native 2D/3D RigidBodyDynamics (joints, contacts, springs, constraints, motors, torsions)
# - SimDivergenceCleaning (halo psi exchange + global decay speed + final psi gather)
# - Periodicity (PeriodicBoundary on any axis with optional shift, and 2D/3D PeriodicBox)
# - SimOpenBoundaries (OpenChannel 2D/3D + Ports, ImpingingJet, SpinningInlet)
# - SimConservativePressure (distributed Block-PCG, tau/vel_grad, TVF/ALE, floating reactions, Helmholtz PPE)
# - GPUTimestepDiagnosticsEvery, SimOutputClipTimes, SimStateSampling, SimDensityObserver, floating CSV logs

#---------------------------------------------------------------
# Sparse / dense grid coordinate & metadata helpers
#---------------------------------------------------------------

@inline function _dual_grid_origin_dims(cl::CellListWorkspace)
    if is_sparse(cl)
        m = cl.sparse.meta
        return m.origin, m.dims
    end
    return cl.grid.origin, cl.grid.dims
end

#---------------------------------------------------------------
# Generic scalar / UInt8 / matrix halo exchange helpers
#---------------------------------------------------------------

function _exchange_halo_buffered!(ranks::Tuple{DualRankState, DualRankState},
                                  get_arr, send_field::Symbol, recv_field::Symbol, host_field::Symbol,
                                  transfer_mode::Symbol, telemetry::DualSimTelemetry;
                                  steps = (nothing, nothing), record_telemetry::Bool = true)
    counts = (ranks[1].n_send, ranks[2].n_send)
    (counts[1] == 0 && counts[2] == 0) && return nothing
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                if r.n_send > 0
                    sbuf = _ensure_cuvec!(getfield(r, send_field), r.n_send)
                    setfield!(r, send_field, sbuf)
                    @cuda threads=256 blocks=cld(r.n_send, 256) dual_pack_vec_kernel!(
                        sbuf, get_arr(r), r.send_indices, Int32(r.n_send), steps[r_idx])
                end
                if r.n_recv > 0
                    setfield!(r, recv_field, _ensure_cuvec!(getfield(r, recv_field), r.n_recv))
                end
            end
        end
    end
    bytes = _bidirectional_transfer!(
        ranks,
        (getfield(ranks[1], send_field), getfield(ranks[2], send_field)),
        (getfield(ranks[1], recv_field), getfield(ranks[2], recv_field)),
        (getfield(ranks[1], host_field), getfield(ranks[2], host_field)),
        counts, transfer_mode; wait_pack_ready = false, use_compute_stream = true)
    record_telemetry && (telemetry.total_halo_bytes += bytes)
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                if r.n_recv > 0
                    @cuda threads=256 blocks=cld(r.n_recv, 256) dual_unpack_vec_kernel!(
                        get_arr(r), getfield(r, recv_field), r.recv_indices, Int32(r.n_recv), steps[r_idx])
                end
                _dual_cp_seg_active(ranks) || CUDA.record(r.unpack_done_ev, r.compute_stream)
            end
        end
    end
    _dual_refresh_box_images_field!(ranks, get_arr; steps)
    return nothing
end

function _exchange_halo_scalar!(ranks::Tuple{DualRankState, DualRankState},
                                get_arr, transfer_mode::Symbol, telemetry::DualSimTelemetry;
                                steps = (nothing, nothing), record_telemetry::Bool = true)
    return _exchange_halo_buffered!(ranks, get_arr, :send_scalar_buf, :recv_scalar_buf, :host_scalar_stage,
        transfer_mode, telemetry; steps, record_telemetry)
end

function _exchange_halo_u8!(ranks::Tuple{DualRankState, DualRankState},
                            get_arr, transfer_mode::Symbol, telemetry::DualSimTelemetry;
                            steps = (nothing, nothing), record_telemetry::Bool = true)
    return _exchange_halo_buffered!(ranks, get_arr, :send_u8_buf, :recv_u8_buf, :host_u8_stage,
        transfer_mode, telemetry; steps, record_telemetry)
end

# Persistent P2P / portable-pinned halo exchange for arbitrary isbitstype tensor/matrix buffers
# (e.g. ConservativePressure tau / vel_grad) with zero per-stage device or host allocations.
function _exchange_halo_generic!(ranks::Tuple{DualRankState, DualRankState},
                                 get_arr, transfer_mode::Symbol, telemetry::DualSimTelemetry;
                                 steps = (nothing, nothing), record_telemetry::Bool = true)
    counts = (ranks[1].n_send, ranks[2].n_send)
    (counts[1] == 0 && counts[2] == 0) && return nothing
    E = eltype(get_arr(ranks[1]))
    elem_bytes = sizeof(E)
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                if r.n_send > 0
                    need_s = r.n_send * elem_bytes
                    r.send_gen_buf = _ensure_cuvec!(r.send_gen_buf, need_s)
                    sview = unsafe_wrap(CuArray, convert(CuPtr{E}, pointer(r.send_gen_buf)), r.n_send; own = false)
                    @cuda threads=256 blocks=cld(r.n_send, 256) dual_pack_vec_kernel!(
                        sview, get_arr(r), r.send_indices, Int32(r.n_send), steps[r_idx])
                end
                if r.n_recv > 0
                    r.recv_gen_buf = _ensure_cuvec!(r.recv_gen_buf, r.n_recv * elem_bytes)
                end
            end
        end
    end
    byte_counts = (counts[1] * elem_bytes, counts[2] * elem_bytes)
    bytes = _bidirectional_transfer!(
        ranks,
        (ranks[1].send_gen_buf, ranks[2].send_gen_buf),
        (ranks[1].recv_gen_buf, ranks[2].recv_gen_buf),
        (ranks[1].host_gen_stage, ranks[2].host_gen_stage),
        byte_counts, transfer_mode; wait_pack_ready = false, use_compute_stream = true)
    record_telemetry && (telemetry.total_halo_bytes += bytes)
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                if r.n_recv > 0
                    rview = unsafe_wrap(CuArray, convert(CuPtr{E}, pointer(r.recv_gen_buf)), r.n_recv; own = false)
                    @cuda threads=256 blocks=cld(r.n_recv, 256) dual_unpack_vec_kernel!(
                        get_arr(r), rview, r.recv_indices, Int32(r.n_recv), steps[r_idx])
                end
                _dual_cp_seg_active(ranks) || CUDA.record(r.unpack_done_ev, r.compute_stream)
            end
        end
    end
    _dual_refresh_box_images_field!(ranks, get_arr; steps)
    return nothing
end

function dual_pack_pair_kernel!(dst::CuDeviceVector{Tuple{E1, E2}}, src1, src2,
                                send_indices, n::Int32, step = nothing) where {E1, E2}
    _dual_step_active(step) || return nothing
    idx = thread_index()
    idx > n && return nothing
    @inbounds begin
        s = send_indices[idx]
        dst[idx] = (src1[s], src2[s])
    end
    return nothing
end

function dual_unpack_pair_kernel!(dst1, dst2, src::CuDeviceVector{Tuple{E1, E2}},
                                  recv_indices, n::Int32, step = nothing) where {E1, E2}
    _dual_step_active(step) || return nothing
    idx = thread_index()
    idx > n && return nothing
    @inbounds begin
        r = recv_indices[idx]
        v1, v2 = src[idx]
        dst1[r] = v1
        dst2[r] = v2
    end
    return nothing
end

# Fused single-round-trip halo exchange for paired CP fields (e.g. (p, p_mu), (lambda, mu), (tau, vel_grad)).
function _exchange_halo_pair!(ranks::Tuple{DualRankState, DualRankState},
                              get_a, get_b, transfer_mode::Symbol, telemetry::DualSimTelemetry;
                              steps = (nothing, nothing), record_telemetry::Bool = true)
    counts = (ranks[1].n_send, ranks[2].n_send)
    (counts[1] == 0 && counts[2] == 0) && return nothing
    E1 = eltype(get_a(ranks[1]))
    E2 = eltype(get_b(ranks[1]))
    PairT = Tuple{E1, E2}
    elem_bytes = sizeof(PairT)
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                if r.n_send > 0
                    need_s = r.n_send * elem_bytes
                    r.send_gen_buf = _ensure_cuvec!(r.send_gen_buf, need_s)
                    sview = unsafe_wrap(CuArray, convert(CuPtr{PairT}, pointer(r.send_gen_buf)), r.n_send; own = false)
                    @cuda threads=256 blocks=cld(r.n_send, 256) dual_pack_pair_kernel!(
                        sview, get_a(r), get_b(r), r.send_indices, Int32(r.n_send), steps[r_idx])
                end
                if r.n_recv > 0
                    r.recv_gen_buf = _ensure_cuvec!(r.recv_gen_buf, r.n_recv * elem_bytes)
                end
            end
        end
    end
    byte_counts = (counts[1] * elem_bytes, counts[2] * elem_bytes)
    bytes = _bidirectional_transfer!(
        ranks,
        (ranks[1].send_gen_buf, ranks[2].send_gen_buf),
        (ranks[1].recv_gen_buf, ranks[2].recv_gen_buf),
        (ranks[1].host_gen_stage, ranks[2].host_gen_stage),
        byte_counts, transfer_mode; wait_pack_ready = false, use_compute_stream = true)
    record_telemetry && (telemetry.total_halo_bytes += bytes)
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                if r.n_recv > 0
                    rview = unsafe_wrap(CuArray, convert(CuPtr{PairT}, pointer(r.recv_gen_buf)), r.n_recv; own = false)
                    @cuda threads=256 blocks=cld(r.n_recv, 256) dual_unpack_pair_kernel!(
                        get_a(r), get_b(r), rview, r.recv_indices, Int32(r.n_recv), steps[r_idx])
                end
                _dual_cp_seg_active(ranks) || CUDA.record(r.unpack_done_ev, r.compute_stream)
            end
        end
    end
    _dual_refresh_box_images_field!(ranks, get_a; steps)
    _dual_refresh_box_images_field!(ranks, get_b; steps)
    return nothing
end

#---------------------------------------------------------------
# Global GPUFixedGrid + GPUGridExpansion across both ranks
#---------------------------------------------------------------

function _build_global_fixed_grid(SimParticles, origin::SVector{D, Float64},
                                  ::Type{TP}, inv_H::TP, R::Int, Rx::Int,
                                  expansion::NTuple{D, Tuple{Bool, Bool}}) where {D, TP}
    proto = CellGrid{D, R, Rx}(ntuple(_ -> Int32(0), Val(D)), ntuple(_ -> Int32(1), Val(D)), Int32(1))
    inv_cell = bin_scale(proto, inv_H)
    lo = MVector{D, Int32}(ntuple(_ -> typemax(Int32), Val(D)))
    hi = MVector{D, Int32}(ntuple(_ -> typemin(Int32), Val(D)))
    any_live = false
    @inbounds for i in eachindex(SimParticles.Position)
        SimParticles.Type[i] == Frozen && continue
        x = SVector{D, TP}(SVector{D, Float64}(SimParticles.Position[i]) - origin)
        cc = cell_coords(x, inv_cell)
        for d in 1:D
            lo[d] = min(lo[d], cc[d])
            hi[d] = max(hi[d], cc[d])
        end
        any_live = true
    end
    if !any_live
        return (; grid = proto, expansion, inv_cell)
    end
    r_axes = ntuple(d -> Int32(d == 1 ? Rx : R), Val(D))
    grid_origin = ntuple(d -> lo[d] - r_axes[d], Val(D))
    grid_dims = ntuple(d -> (hi[d] - lo[d]) + Int32(1) + Int32(2) * r_axes[d], Val(D))
    ncells = Int32(prod(Int64.(grid_dims)))
    fixed_grid = CellGrid{D, R, Rx}(grid_origin, grid_dims, ncells)
    return (; grid = fixed_grid, expansion, inv_cell)
end

function dual_mark_frozen_bodies_owned_kernel!(Position, types, groups, body, frozen_bodies,
                                               owned_indices, grid, inv_cell, expansion, n_owned::Int32)
    idx = thread_index()
    idx > n_owned && return nothing
    @inbounds begin
        i = owned_indices[idx]
        if types[i] == Floating && GPUCellGrid.locked_grid_sides(load_vec(Position, i), grid, inv_cell, expansion) != UInt32(0)
            CUDA.atomic_or!(pointer(frozen_bodies, body[groups[i]]), Int32(1))
        end
    end
    return nothing
end

function dual_freeze_owned_kernel!(Position, Velocity, Acceleration, vel_rho, types, groups,
                                   body, frozen_bodies, owned_indices,
                                   events, count::CuDeviceVector{Int32},
                                   grid, inv_cell, expansion, n_owned::Int32)
    idx = thread_index()
    idx > n_owned && return nothing
    @inbounds begin
        i = owned_indices[idx]
        t = types[i]
        t == Frozen && return nothing
        b = (body !== nothing && t == Floating) ? body[groups[i]] : Int32(0)
        body_frozen = b != Int32(0) && frozen_bodies[b] != Int32(0)
        x = load_vec(Position, i)
        if body_frozen || GPUCellGrid.locked_grid_sides(x, grid, inv_cell, expansion) != UInt32(0)
            types[i] = Frozen
            z = zero(eltype(Velocity))
            if vel_rho !== nothing && Velocity isa VelRhoVelView
                vr = load_vel_rho(vel_rho, i)
                store_vel_rho!(vel_rho, i, z, vr.rho)
            else
                Velocity[i] = z
                if vel_rho !== nothing
                    vr = load_vel_rho(vel_rho, i)
                    store_vel_rho!(vel_rho, i, z, vr.rho)
                end
            end
            Acceleration[i] = z
            slot = CUDA.atomic_add!(pointer(count, 1), Int32(1)) + Int32(1)
            events[slot] = i
        end
    end
    return nothing
end

function _dual_apply_fixed_grid_freeze!(ranks::Tuple{DualRankState, DualRankState},
                                        fixed_cfg, logger, sim_time::Float64, iteration::Int)
    fixed_cfg === nothing && return 0
    grid = fixed_cfg.grid
    exp_flags = fixed_cfg.expansion
    inv_cell = fixed_cfg.inv_cell
    has_floats = ranks[1].floating !== nothing && ranks[1].floating.active

    # 1. Mark and synchronize frozen floating bodies across both ranks.
    if has_floats
        for r_idx in 1:2
            r = ranks[r_idx]
            r.n_owned == 0 && continue
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    @cuda threads=256 blocks=cld(r.n_owned, 256) dual_mark_frozen_bodies_owned_kernel!(
                        r.gpu.Position, r.gpu.Type, r.gpu.GroupMarker, r.floating.body, r.floating.frozen,
                        r.owned_indices, grid, inv_cell, exp_flags, Int32(r.n_owned))
                end
            end
        end
        nb = length(ranks[1].floating.frozen)
        for r_idx in 1:2
            r = ranks[r_idx]
            ensure_capacity!(r.small_counts_host, nb)
            CUDA.device!(r.dev) do
                GC.@preserve r unsafe_copyto!(pointer(r.small_counts_host.arr), pointer(r.floating.frozen), nb;
                    stream = r.compute_stream, async = true)
            end
        end
        for r_idx in 1:2
            CUDA.device!(ranks[r_idx].dev) do
                CUDA.synchronize(ranks[r_idx].compute_stream)
            end
        end
        any_frozen = false
        h1 = ranks[1].small_counts_host.arr
        h2 = ranks[2].small_counts_host.arr
        @inbounds for b in 1:nb
            v = max(h1[b], h2[b])
            h1[b] = v
            h2[b] = v
            any_frozen |= (v != Int32(0))
        end
        if any_frozen
            for r_idx in 1:2
                r = ranks[r_idx]
                CUDA.device!(r.dev) do
                    GC.@preserve r unsafe_copyto!(pointer(r.floating.frozen), pointer(r.small_counts_host.arr), nb; async = false)
                    freeze_body_state!(r.floating)
                end
            end
        end
    end

    # 2. Freeze escaped owned particles on each rank and log events.
    newly_frozen_total = 0
    for r_idx in 1:2
        r = ranks[r_idx]
        r.n_owned == 0 && continue
        n_frz = CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                fill!(r.small_counts, Int32(0))
                ev_buf = _subcu(r.backing.scan_tmp, r.n_total)
                fbody = has_floats ? r.floating.body : nothing
                ffrz = has_floats ? r.floating.frozen : nothing
                @cuda threads=256 blocks=cld(r.n_owned, 256) dual_freeze_owned_kernel!(
                    r.gpu.Position, r.gpu.Velocity, r.gpu.Acceleration, accepted_vel_rho(r.gpu),
                    r.gpu.Type, r.gpu.GroupMarker, fbody, ffrz, r.owned_indices,
                    ev_buf, r.small_counts, grid, inv_cell, exp_flags, Int32(r.n_owned))
                GC.@preserve r unsafe_copyto!(pointer(r.small_counts_host.arr), pointer(r.small_counts), 1;
                    stream = r.compute_stream, async = true)
                CUDA.synchronize(r.compute_stream)
                Int(r.small_counts_host.arr[1])
            end
        end
        if n_frz > 0
            r.frozen_total += n_frz
            newly_frozen_total += n_frz
            CUDA.device!(r.dev) do
                ev_idx = CuArray(Array(view(r.backing.scan_tmp, 1:n_frz)))
                ids = Array(r.gpu.ID[ev_idx])
                positions = Array(r.gpu.Position[ev_idx])
                groups = Array(r.gpu.GroupMarker[ev_idx])
                target = logger === nothing ? current_logger() : logger.Logger
                with_logger(target) do
                    @warn "Fixed grid (DualGPU rank $r_idx): froze $n_frz particle(s) at time=$sim_time s, step=$iteration; rank frozen=$(r.frozen_total)."
                    for k in sortperm(ids)
                        sides = GPUCellGrid.locked_grid_sides(positions[k], grid, inv_cell, exp_flags)
                        names = String[]
                        for d in eachindex(exp_flags), side in 1:2
                            (sides & (UInt32(1) << (2d + side - 3))) == 0 && continue
                            push!(names, (side == 1 ? "-" : "+") * ("x", "y", "z")[d])
                        end
                        reason = isempty(names) ? "floating body crossed a locked limit" : "locked limits=" * join(names, ",")
                        @warn "Frozen particle ID=$(ids[k]), group=$(groups[k]), position=$(Tuple(positions[k])); $reason."
                    end
                end
                logger === nothing || flush(logger.LoggerIo)
            end
        end
    end
    return newly_frozen_total
end

#---------------------------------------------------------------
# Prescribed Motion (SimRotation & SimMotion) across both ranks
#---------------------------------------------------------------

function _dual_build_rotation_refs(SimRotation, SimMotion, SimGeometry, SimParticles,
                                   origin::SVector{D, Float64}) where {D}
    n = length(SimParticles)
    refs = fill(DualMotionRef{D}(), n)
    if SimRotation !== nothing
        D == 2 || throw(ArgumentError("SimRotation requires 2D particles"))
        selected = findall(==(SimRotation.group_marker), SimParticles.GroupMarker)
        isempty(selected) && throw(ArgumentError("rotation GroupMarker $(SimRotation.group_marker) is absent"))
        all(==(Moving), SimParticles.Type[selected]) || throw(ArgumentError("rotation requires an exclusively Moving group"))
        all(g -> g.GroupMarker != SimRotation.group_marker || g.Motion === nothing, SimGeometry) ||
            throw(ArgumentError("rotation and MotionDetails cannot prescribe the same group"))
        for k in selected
            refs[k] = DualMotionRef{D}(SVector{D, Float64}(SimParticles.Position[k]) - origin, Int32(1), UInt8(1))
        end
    end
    if SimMotion !== nothing
        sys = SimMotion isa PrescribedMotion ? MotionSystem(SimMotion) : SimMotion
        for (slot, node) in enumerate(sys.motions)
            marker = node.group_marker
            marker === nothing && continue
            selected = findall(==(marker), SimParticles.GroupMarker)
            isempty(selected) && throw(ArgumentError("motion GroupMarker $marker is absent"))
            all(==(Moving), SimParticles.Type[selected]) || throw(ArgumentError("prescribed motion requires exclusively Moving groups"))
            all(g -> g.GroupMarker != marker || g.Motion === nothing, SimGeometry) ||
                throw(ArgumentError("prescribed motion and MotionDetails cannot prescribe the same group"))
            for k in selected
                refs[k].kind == UInt8(0) || throw(ArgumentError("GroupMarker $marker prescribed by both SimRotation and SimMotion"))
                refs[k] = DualMotionRef{D}(SVector{D, Float64}(SimParticles.Position[k]) - origin, Int32(slot), UInt8(2))
            end
        end
    end
    return refs
end

function _dual_prepare_rank_rotation(SimRotation, SimMotion, SimGeometry, SimParticles,
                                     origin::SVector{D, Float64}, dev::CuDevice) where {D}
    (SimRotation === nothing && SimMotion === nothing) && return nothing
    return CUDA.device!(dev) do
        combine_motions(SimRotation, SimMotion, SimGeometry, SimParticles; origin)
    end
end

@inline function _dual_apply_single_rotation(rot::PrescribedRotation._PreparedRotation,
                                             mref::DualMotionRef{2}, coeff_slot::Int)
    mref.kind == UInt8(1) || return (false, zero(SVector{2, Float64}), zero(SVector{2, Float64}))
    @inbounds c = rot.coefficients[coeff_slot]
    s, cs, omega = c[1], c[2], c[3]
    r = mref.ref - rot.center
    arm = SVector(cs * r[1] - s * r[2], s * r[1] + cs * r[2])
    pos = rot.center + arm
    vel = SVector(-omega * arm[2], omega * arm[1])
    return (true, pos, vel)
end

@inline function _dual_apply_single_rotation(sys::PrescribedMotions.PreparedMotionSystem,
                                             mref::DualMotionRef{D}, coeff_slot::Int) where {D}
    mref.kind == UInt8(2) || return (false, zero(SVector{D, Float64}), zero(SVector{D, Float64}))
    @inbounds pose = sys.poses[(coeff_slot - 1) * length(sys.nodes) + Int(mref.owner)]
    pos = motion_position(pose, mref.ref)
    vel = motion_velocity(pose, mref.ref)
    return (true, pos, vel)
end

@inline function _dual_apply_single_rotation(rots::Tuple, mref::DualMotionRef{D}, coeff_slot::Int) where {D}
    ok1, p1, v1 = _dual_apply_single_rotation(rots[1], mref, coeff_slot)
    ok1 && return (true, p1, v1)
    return _dual_apply_single_rotation(rots[2], mref, coeff_slot)
end

function dual_sample_rotation_kernel!(rotation, step, fraction::Float64, slot::Int32)
    step_active(step) || return nothing
    PrescribedRotation.sample_rotation!(rotation, step, fraction, Int(slot))
    return nothing
end

function dual_apply_rotation_kernel!(Position, Velocity, Density, vel_rho, ParticleType,
                                     ref_pos, owned_indices, rotation, step,
                                     PosCells, CellID, gridarg, H, cell_overflow,
                                     coeff_slot::Int32, ov_slot::Int32, n_owned::Int32)
    step_active(step) || return nothing
    idx = thread_index()
    T = eltype(Density)
    TP = eltype(eltype(Position))
    ov = zero(T)
    if idx <= n_owned
        @inbounds begin
            i = owned_indices[idx]
            if ParticleType[i] == Moving
                mref = ref_pos[i]
                if mref.kind != UInt8(0)
                    ok, x64, v64 = _dual_apply_single_rotation(rotation, mref, Int(coeff_slot))
                    if ok
                        x = SVector{length(x64), TP}(x64)
                        v = SVector{length(v64), T}(v64)
                        store_vec!(Position, i, x)
                        if vel_rho !== nothing && Velocity isa VelRhoVelView
                            ρ = load_vel_rho(vel_rho, i).rho
                            store_vel_rho!(vel_rho, i, v, ρ)
                        else
                            store_vec!(Velocity, i, v)
                            if vel_rho !== nothing
                                store_vel_rho!(vel_rho, i, v, Density[i])
                            end
                        end
                        ov = store_pos_cell_overflow!(PosCells, cell_overflow, i, x, CellID, gridarg, H, ov_slot)
                    end
                end
            end
        end
    end
    block_update_cell_overflow!(cell_overflow, ov, ov_slot)
    return nothing
end

function _dual_launch_rotation!(ranks::Tuple{DualRankState, DualRankState},
                                half::Bool, steps, SimKernel;
                                fraction::Float64 = 0.0, coeff_slot::Int = 1,
                                use_cell_overflow::Bool = false)
    ranks[1].rotation === nothing && return nothing
    step_pair = steps isa Tuple ? steps : (steps, steps)
    ov_slot = Int32(half ? 2 : 1)
    for r_idx in 1:2
        r = ranks[r_idx]
        r.rotation === nothing && continue
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                @cuda threads=1 blocks=1 dual_sample_rotation_kernel!(
                    r.rotation, step_pair[r_idx], fraction, Int32(coeff_slot))
                r.n_owned == 0 && return
                pos, vel, rho, vr, pc = if half
                    ph, vh = predictor_arrays(r.sup, r.gpu)
                    (ph, vh, predictor_density(r.sup, r.gpu), predictor_vel_rho(r.sup, r.gpu), r.sup.PosCellsₙ⁺)
                else
                    (r.gpu.Position, r.gpu.Velocity, r.gpu.Density, accepted_vel_rho(r.gpu), r.sup.PosCells)
                end
                cell_ov = use_cell_overflow ? r.cl.cell_overflow : nothing
                @cuda threads=256 blocks=cld(r.n_owned, 256) dual_apply_rotation_kernel!(
                    pos, vel, rho, vr, r.gpu.Type, r.ref_pos, r.owned_indices, r.rotation,
                    step_pair[r_idx], pc, r.gpu.CellID, _rank_kernel_grid(r), SimKernel.H, cell_ov,
                    Int32(coeff_slot), ov_slot, Int32(r.n_owned))
            end
        end
    end
    return nothing
end

#---------------------------------------------------------------
# Floating Bodies & Native RigidBodyDynamics across both ranks
#---------------------------------------------------------------

function dual_flag_owned_floating_kernel!(flags, ParticleType, owned_indices, n_owned::Int32)
    idx = thread_index()
    idx > n_owned && return nothing
    @inbounds flags[idx] = ParticleType[owned_indices[idx]] == Floating ? Int32(1) : Int32(0)
    return nothing
end

function _dual_update_owned_floating_indices!(r::DualRankState)
    (r.floating === nothing || !r.floating.active) && return nothing
    CUDA.device!(r.dev) do
        CUDA.stream!(r.compute_stream) do
            if r.n_owned == 0
                r.floating = merge(r.floating, (; indices = CuVector{Int32}(undef, 0)))
                return
            end
            wf = _subcu(r.backing.flags_int_w, r.n_owned)
            ws = _subcu(r.backing.scan_tmp, r.n_owned)
            @cuda threads=256 blocks=cld(r.n_owned, 256) dual_flag_owned_floating_kernel!(
                wf, r.gpu.Type, r.owned_indices, Int32(r.n_owned))
            nf = _gpu_inclusive_scan!(r.cl, ws, wf, r.n_owned)
            out = CuVector{Int32}(undef, nf)
            if nf > 0
                @cuda threads=256 blocks=cld(r.n_owned, 256) dual_scatter_wall_slots_kernel!(
                    out, wf, ws, r.owned_indices, Int32(r.n_owned))
            end
            r.floating = merge(r.floating, (; indices = out))
        end
    end
    return nothing
end

function dual_add_vec_kernel!(dst, peer, n::Int32, step = nothing)
    _dual_step_active(step) || return nothing
    i = thread_index()
    i > n && return nothing
    @inbounds dst[i] += peer[i]
    return nothing
end

function _dual_exchange_and_sum_floating_forces!(ranks::Tuple{DualRankState, DualRankState},
                                                 transfer_mode::Symbol; steps = (nothing, nothing))
    (ranks[1].floating === nothing || !ranks[1].floating.active) && return nothing
    nf = length(ranks[1].floating.force)
    nf == 0 && return nothing
    _bidirectional_transfer!(
        ranks,
        (ranks[1].floating.force, ranks[2].floating.force),
        (ranks[1].floating_force_peer, ranks[2].floating_force_peer),
        (ranks[1].floating_force_host, ranks[2].floating_force_host),
        (nf, nf), transfer_mode; wait_pack_ready = false, use_compute_stream = true)
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                @cuda threads=128 blocks=cld(nf, 128) dual_add_vec_kernel!(
                    r.floating.force, r.floating_force_peer, Int32(nf), steps[r_idx])
                _dual_cp_seg_active(ranks) || CUDA.record(r.unpack_done_ev, r.compute_stream)
            end
        end
    end
    return nothing
end

@inline function _dual_floating_mdbc_pose(r::DualRankState{D}, half::Bool) where {D}
    f = r.floating
    (f === nothing || !f.active) && return nothing
    if D == 2
        return (; groups = r.gpu.GroupMarker, body = f.body, angle = f.angle, turn = half ? f.turn : nothing)
    end
    return (; groups = r.gpu.GroupMarker, body = f.body, orientation = half ? f.orientation_half : f.orientation)
end

@inline function _dual_floating_mdbc_state(r::DualRankState, half::Bool; fraction::Float64 = half ? 0.5 : 0.0)
    f = r.floating
    (f === nothing || !f.active) && return nothing
    return (; pose = _dual_floating_mdbc_pose(r, half), center = half ? f.center_half : f.center,
        omega = half ? f.omega_half : f.omega, f.acceleration, f.angular_acceleration,
        f.pause, fraction)
end

# Distributed native 2D/3D RigidBodyDynamics solver stage.
# Joints, motors, torsions, and body springs operate solely on replicated body arrays.
# When `has_contacts == true`, both ranks scan their owned floating particles against
# `[owned + halo]` solids, deterministically merge the `<= 24 * npairs` winning contact
# slots onto compact synthetic arrays on both GPUs, and run the exact native projection!
function _dual_solve_rigid_stage!(ranks::Tuple{DualRankState{D, T, TP}, DualRankState{D, T, TP}},
                                  SimKernel, steps, final::Bool) where {D, T, TP}
    f1 = ranks[1].floating
    (f1 === nothing || !f1.active || !hasproperty(f1, :mechanics)) && return nothing
    step_pair = steps isa Tuple ? steps : (steps, steps)
    d1 = f1.mechanics
    has_contacts = hasproperty(d1, :has_contacts) && d1.has_contacts
    if !has_contacts
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    solve_rigid_stage!(r.floating, r.gpu, r.cl, SimKernel, step_pair[r_idx], final)
                end
            end
        end
        return nothing
    end

    # With RigidContacts: run candidate + partner scan on each rank's owned floating particles,
    # merge winning contact slots deterministically across both ranks, and project identically!
    S = length(d1.winners)
    is_2d = (D == 2)
    rank_contacts = Vector{Any}(undef, 2)
    for r_idx in 1:2
        r = ranks[r_idx]
        f = r.floating
        d = f.mechanics
        st = step_pair[r_idx]
        rank_contacts[r_idx] = CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                GPUFloating.sample_rigid_velocities!(f, st, final ? 1.0 : 0.5)
                center = final ? f.center : f.center_half
                if is_2d
                    @cuda threads=128 blocks=cld(Int(f.nbodies), 128) GPUFloating.planar_contact_pose_kernel!(
                        d.angle, f.angle, f.turn, st, final, f.nbodies)
                end
                q = is_2d ? d.angle : (final ? f.orientation : f.orientation_half)
                velocity = final ? f.velocity : f.velocity_half
                omega = final ? f.omega : f.omega_half
                dev_f = is_2d ? GPUFloating.planar_device(f) : GPUFloating.rigid_device(f)
                solid_starts = r.cl.partitioned ? wall_cell_start(r.cl) : r.cl.CellStart
                if !isempty(f.indices)
                    @cuda threads=128 blocks=cld(length(f.indices), 128) GPUFloating.rigid_candidates_kernel!(
                        dev_f, d, r.gpu.Position, r.gpu.ID, r.gpu.GroupMarker, r.gpu.Type, f.indices,
                        r.gpu.CellID, solid_starts, r.cl.grid_dev, center, q, st)
                end
                @cuda threads=128 blocks=cld(S, 128) GPUFloating.rigid_partners_kernel!(
                    dev_f, d, r.gpu.Position, r.gpu.ID, r.gpu.GroupMarker, r.gpu.Type,
                    r.gpu.CellID, solid_starts, r.cl.grid_dev, center, q, velocity, omega, st)
                CUDA.synchronize(r.compute_stream)
                winners_h = Array(d.winners)
                partner_h = Array(d.partner)
                bounce_h = Array(d.bounce)
                active_slots = findall(s -> partner_h[s] != Int32(0) && winners_h[s] != typemax(UInt64), 1:S)
                if isempty(active_slots)
                    return (; slots = Int[], dist_u32 = UInt32[], id_i = Int32[], grp_i = Int32[], pos_i = SVector{D, TP}[],
                              id_j = Int32[], grp_j = Int32[], pos_j = SVector{D, TP}[], bounce = T[])
                end
                idx_i = Int32[Int32(winners_h[s] & UInt64(0xffffffff)) for s in active_slots]
                idx_j = Int32[partner_h[s] for s in active_slots]
                all_idx = CuArray(vcat(idx_i, idx_j))
                na = length(active_slots)
                pos_h = Array(r.gpu.Position[all_idx])
                id_h = Int32.(Array(r.gpu.ID[all_idx]))
                grp_h = Int32.(Array(r.gpu.GroupMarker[all_idx]))
                return (;
                    slots = active_slots,
                    dist_u32 = UInt32[UInt32(winners_h[s] >> 32) for s in active_slots],
                    id_i = id_h[1:na], grp_i = grp_h[1:na], pos_i = pos_h[1:na],
                    id_j = id_h[na+1:2na], grp_j = grp_h[na+1:2na], pos_j = pos_h[na+1:2na],
                    bounce = T[bounce_h[s] for s in active_slots],
                )
            end
        end
    end

    # Deterministically merge winning contact slots from Rank 1 and Rank 2!
    merged_winners = fill(typemax(UInt64), S)
    merged_partner = zeros(Int32, S)
    merged_bounce = zeros(T, S)
    best_dist = fill(typemax(UInt32), S)
    best_idi = fill(typemax(Int32), S)
    synth_pos = zeros(SVector{D, TP}, 2 * S)
    synth_id = ones(Int32, 2 * S)
    synth_grp = ones(Int32, 2 * S)

    for rc in rank_contacts
        for (k, s) in enumerate(rc.slots)
            du = rc.dist_u32[k]
            idi = rc.id_i[k]
            if du < best_dist[s] || (du == best_dist[s] && idi < best_idi[s])
                best_dist[s] = du
                best_idi[s] = idi
                si = Int32(2 * s - 1)
                sj = Int32(2 * s)
                merged_winners[s] = (UInt64(du) << 32) | UInt64(si)
                merged_partner[s] = sj
                merged_bounce[s] = rc.bounce[k]
                synth_pos[si] = rc.pos_i[k]
                synth_id[si] = idi
                synth_grp[si] = rc.grp_i[k]
                synth_pos[sj] = rc.pos_j[k]
                synth_id[sj] = rc.id_j[k]
                synth_grp[sj] = rc.grp_j[k]
            end
        end
    end

    # Run identical contact packing + iterative joint/contact projection + rotation on BOTH ranks!
    for r_idx in 1:2
        r = ranks[r_idx]
        f = r.floating
        d = f.mechanics
        st = step_pair[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                copyto!(d.winners, merged_winners)
                copyto!(d.partner, merged_partner)
                copyto!(d.bounce, merged_bounce)
                cpos = CuArray(synth_pos)
                cid = CuArray(synth_id)
                cgrp = CuArray(synth_grp)
                @cuda threads=128 blocks=cld(length(d.pairs), 128) GPUFloating.rigid_pack_contacts_kernel!(d, st)
                center = final ? f.center : f.center_half
                velocity = final ? f.velocity : f.velocity_half
                omega = final ? f.omega : f.omega_half
                if is_2d
                    dev_f = GPUFloating.planar_device(f)
                    @cuda threads=128 blocks=1 GPUFloating.planar_project_kernel!(
                        dev_f, d, center, velocity, omega, cpos, cid, cgrp, st, Val(final), Val(false))
                else
                    q = final ? f.orientation : f.orientation_half
                    dev_f = GPUFloating.rigid_device(f)
                    shared_bytes = GPUFloating.rigid_shared_bytes(f)
                    shared = shared_bytes <= 32 * 1024
                    @cuda threads=128 blocks=1 shmem=(shared ? shared_bytes : 0) GPUFloating.rigid_project_kernel!(
                        dev_f, d, cpos, cid, cgrp, center, q, velocity, omega, st, final, Val(shared))
                    @cuda threads=128 blocks=cld(Int(f.nbodies), 128) GPUFloating.rigid_rotation_kernel!(
                        dev_f, d, q, st)
                end
            end
        end
    end
    return nothing
end

function _dual_floating_update_and_place!(ranks::Tuple{DualRankState, DualRankState},
                                          SimKernel, SimConstants, steps, final::Bool,
                                          transfer_mode::Symbol;
                                          SingleNeighbor::Bool = false,
                                          cloned_boundary::Bool = false,
                                          use_mdbc::Bool = false, is_salih::Bool = false,
                                          use_cell_overflow::Bool = false,
                                          place_particles::Bool = true,
                                          do_forces::Bool = true,
                                          use_predictor_pos::Bool = final,
                                          cache_derivative::Bool = (!final && cloned_boundary))
    (ranks[1].floating === nothing || !ranks[1].floating.active) && return nothing
    step_pair = steps isa Tuple ? steps : (steps, steps)
    if do_forces
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    pos_eval = use_predictor_pos ? predictor_arrays(r.sup, r.gpu)[1] : r.gpu.Position
                    ctr_eval = use_predictor_pos ? r.floating.center_half : r.floating.center
                    launch_floating_forces!(r.floating, r.gpu.Acceleration, pos_eval,
                        r.gpu.Type, r.gpu.GroupMarker, ctr_eval, SimConstants.m₀, step_pair[r_idx])
                end
            end
        end
        _dual_exchange_and_sum_floating_forces!(ranks, transfer_mode; steps = step_pair)
    end
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                prepare_rigid_stage!(r.floating, step_pair[r_idx])
                launch_floating_update!(r.floating, step_pair[r_idx], SimConstants.g, final;
                    carried = (!final && SingleNeighbor),
                    cache_derivative)
            end
        end
    end
    _dual_solve_rigid_stage!(ranks, SimKernel, step_pair, final)
    if place_particles
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    cell_ov = use_cell_overflow ? r.cl.cell_overflow : nothing
                    if final
                        launch_floating_particles!(r.floating, r.gpu.Position, r.gpu.Velocity, r.gpu.Position,
                            r.gpu.Type, r.gpu.GroupMarker, step_pair[r_idx], true;
                            pos_cells = r.sup.PosCells, CellID = r.gpu.CellID, grid = _rank_kernel_grid(r),
                            H = SimKernel.H, particle_ids = r.gpu.ID,
                            vel_rho = accepted_vel_rho(r.gpu), Density = r.gpu.Density, cell_overflow = cell_ov)
                        if use_mdbc && !is_salih
                            launch_refresh_floating_ghosts!(r.gpu, _dual_floating_mdbc_pose(r, false), step_pair[r_idx])
                        end
                    else
                        pos_h, vel_h = predictor_arrays(r.sup, r.gpu)
                        rho_h = predictor_density(r.sup, r.gpu)
                        vr_h = predictor_vel_rho(r.sup, r.gpu)
                        launch_floating_particles!(r.floating, pos_h, vel_h, r.gpu.Position,
                            r.gpu.Type, r.gpu.GroupMarker, step_pair[r_idx], false;
                            pos_cells = r.sup.PosCellsₙ⁺, CellID = r.gpu.CellID, grid = _rank_kernel_grid(r),
                            H = SimKernel.H, particle_ids = r.gpu.ID,
                            vel_rho = vr_h, Density = rho_h, cell_overflow = cell_ov)
                    end
                end
            end
        end
    end
    return nothing
end

#---------------------------------------------------------------
# Periodicity (PeriodicBoundary & PeriodicBox) across both ranks
#---------------------------------------------------------------

function _dual_periodic_plan(device_periodicity, split_axis::Int, ::Val{D}) where {D}
    if device_periodicity === nothing
        return (; active = false, split_wraps = false, local_periodicity = nothing,
                  full_periodicity = nothing, split_lo = 0.0, split_hi = 0.0,
                  split_translation = zero(SVector{D, Float64}), box_3d_local_axes = ())
    elseif device_periodicity isa PeriodicBoundary{D}
        if device_periodicity.axis == split_axis
            return (; active = true, split_wraps = true, local_periodicity = nothing,
                      full_periodicity = device_periodicity,
                      split_lo = Float64(device_periodicity.lower),
                      split_hi = Float64(device_periodicity.upper),
                      split_translation = SVector{D, Float64}(device_periodicity.translation),
                      box_3d_local_axes = ())
        else
            return (; active = true, split_wraps = false, local_periodicity = device_periodicity,
                      full_periodicity = device_periodicity,
                      split_lo = 0.0, split_hi = 0.0,
                      split_translation = zero(SVector{D, Float64}), box_3d_local_axes = ())
        end
    elseif device_periodicity isa PeriodicBox{D}
        lo = Float64(device_periodicity.lower[split_axis])
        hi = Float64(device_periodicity.upper[split_axis])
        trans = setindex(zero(SVector{D, Float64}), -(hi - lo), split_axis)
        if D == 2
            other = 3 - split_axis
            local_p = PeriodicBoundary{2}(other;
                min = Float64(device_periodicity.lower[other]),
                max = Float64(device_periodicity.upper[other]))
            return (; active = true, split_wraps = true, local_periodicity = local_p,
                      full_periodicity = device_periodicity,
                      split_lo = lo, split_hi = hi, split_translation = trans, box_3d_local_axes = ())
        else
            # 3D PeriodicBox: wrap split_axis via cut+seam peer halo, and keep the two
            # remaining axes periodic locally via self-images on each rank!
            others = Tuple(d for d in 1:3 if d != split_axis)
            return (; active = true, split_wraps = true, local_periodicity = nothing,
                      full_periodicity = device_periodicity,
                      split_lo = lo, split_hi = hi, split_translation = trans,
                      box_3d_local_axes = others)
        end
    else
        throw(ArgumentError("Unsupported Periodicity type $(typeof(device_periodicity))"))
    end
end

# Two-interface halo selection for periodic split_axis:
# - pass 1 (cut): owned particles within `reach_dist` of `cut` (shift = 0)
# - pass 2 (seam): Rank 1 particles within `reach_dist` of `split_lo` exported to Rank 2 shifted by `-translation`,
#                  Rank 2 particles within `reach_dist` of `split_hi` exported to Rank 1 shifted by `+translation`!
function dual_flag_periodic_halo_kernel!(f_cut::CuDeviceVector{Int32}, f_seam::CuDeviceVector{Int32},
                                         owned_records, cut::TP, split_lo::TP, split_hi::TP,
                                         reach_dist::TP, wall_extra::TP, axis::Int32, is_left::Bool, n_owned::Int32) where {TP}
    idx = thread_index()
    idx > n_owned && return nothing
    @inbounds begin
        rec = owned_records[idx]
        if rec.ptype == Frozen
            f_cut[idx] = Int32(0)
            f_seam[idx] = Int32(0)
            return nothing
        end
        x_a = rec.pos[axis]
        reach = is_pressure_boundary(rec.ptype) ? reach_dist + wall_extra : reach_dist
        in_cut = is_left ? (x_a >= cut - reach) : (x_a <= cut + reach)
        in_seam = is_left ? (x_a <= split_lo + reach) : (x_a >= split_hi - reach)
        f_cut[idx] = in_cut ? Int32(1) : Int32(0)
        f_seam[idx] = in_seam ? Int32(1) : Int32(0)
    end
    return nothing
end

function dual_scatter_periodic_halo_kernel!(send_buf, send_shifts, send_tags1, send_tags2,
                                            f_cut, s_cut, f_seam, s_seam, n_cut::Int32,
                                            owned_records, seam_shift::SVector{D, TP},
                                            n_owned::Int32) where {D, TP}
    idx = thread_index()
    idx > n_owned && return nothing
    @inbounds begin
        rec = owned_records[idx]
        if f_cut[idx] != Int32(0)
            m1 = s_cut[idx]
            send_buf[m1] = rec
            send_shifts[m1] = zero(SVector{D, TP})
            send_tags1[idx] = m1
        else
            send_tags1[idx] = Int32(0)
        end
        if f_seam[idx] != Int32(0)
            m2 = n_cut + s_seam[idx]
            gp_s = rec.ghost_point === nothing ? nothing :
                (iszero(rec.ghost_point) ? rec.ghost_point : rec.ghost_point + seam_shift)
            rec_s = typeof(rec)(rec.pos + seam_shift, rec.vel, rec.rho, rec.acc, rec.drhodt,
                rec.id, rec.ptype, rec.group, gp_s, rec.ghost_normal, rec.shift_vel,
                rec.motion_ref, rec.psi, rec.cp_carry)
            send_buf[m2] = rec_s
            send_shifts[m2] = seam_shift
            send_tags2[idx] = m2
        else
            send_tags2[idx] = Int32(0)
        end
    end
    return nothing
end

function dual_wrap_owned_periodic_kernel!(Position, GhostPoints, BoundarySlot, ParticleType,
                                          owned_indices, wrapped_flag::CuDeviceVector{Int32},
                                          periodicity, n_owned::Int32)
    idx = thread_index()
    idx > n_owned && return nothing
    @inbounds begin
        i = owned_indices[idx]
        t = ParticleType[i]
        (t == Fixed || t == Floating || t == Frozen) && return nothing
        x = load_vec(Position, i)
        w = wrap_periodic_position(x, periodicity)
        if w != x
            store_vec!(Position, i, w)
            if GhostPoints !== nothing && !isempty(GhostPoints)
                slot = BoundarySlot === nothing ? i : BoundarySlot[i]
                if slot != Int32(0) && !iszero(GhostPoints[slot])
                    GhostPoints[slot] = GhostPoints[slot] + (w - x)
                end
            end
            CUDA.atomic_or!(pointer(wrapped_flag, 1), Int32(1))
        end
    end
    return nothing
end

function _dual_wrap_periodic_owned!(ranks::Tuple{DualRankState{D, T, TP}, DualRankState{D, T, TP}},
                                    per_plan) where {D, T, TP}
    !per_plan.active && return false
    per_tp = convert(AbstractPeriodicBoundary{D, TP}, per_plan.full_periodicity)
    any_wrapped = false
    for r_idx in 1:2
        r = ranks[r_idx]
        r.n_owned == 0 && continue
        w = CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                fill!(r.small_counts, Int32(0))
                @cuda threads=256 blocks=cld(r.n_owned, 256) dual_wrap_owned_periodic_kernel!(
                    r.gpu.Position, r.gpu.GhostPoints, r.gpu.BoundarySlot, r.gpu.Type,
                    r.owned_indices, r.small_counts, per_tp, Int32(r.n_owned))
                GC.@preserve r unsafe_copyto!(pointer(r.small_counts_host.arr), pointer(r.small_counts), 1;
                    stream = r.compute_stream, async = true)
                CUDA.synchronize(r.compute_stream)
                r.small_counts_host.arr[1] != Int32(0)
            end
        end
        any_wrapped |= w
    end
    # Wrap whole floating bodies identically on both ranks if any center crossed a periodic seam.
    if ranks[1].floating !== nothing && ranks[1].floating.active
        f1 = ranks[1].floating
        centers = CUDA.device!(ranks[1].dev) do; Array(f1.center); end
        nb = Int(f1.nbodies)
        body_wrapped = false
        deltas = zeros(SVector{D, TP}, nb)
        for b in 1:nb
            c = centers[b]
            cw = wrap_periodic_position(c, per_tp)
            if cw != c
                deltas[b] = cw - c
                centers[b] = cw
                body_wrapped = true
            end
        end
        if body_wrapped
            any_wrapped = true
            for r_idx in 1:2
                r = ranks[r_idx]
                CUDA.device!(r.dev) do
                    copyto!(r.floating.center, centers)
                    copyto!(r.floating.center_n, centers)
                    copyto!(r.floating.center_half, centers)
                    d_dev = CuArray(deltas)
                    if r.n_owned > 0
                        @cuda threads=256 blocks=cld(r.n_owned, 256) _dual_shift_floating_body_kernel!(
                            r.gpu.Position, r.gpu.GhostPoints, r.gpu.BoundarySlot,
                            r.gpu.Type, r.gpu.GroupMarker, r.floating.body, d_dev,
                            r.owned_indices, Int32(r.n_owned))
                    end
                end
            end
        end
    end
    return any_wrapped
end

function _dual_shift_floating_body_kernel!(Position, GhostPoints, BoundarySlot, ParticleType,
                                           GroupMarker, body, deltas, owned_indices, n_owned::Int32)
    idx = thread_index()
    idx > n_owned && return nothing
    @inbounds begin
        i = owned_indices[idx]
        ParticleType[i] == Floating || return nothing
        b = body[GroupMarker[i]]
        b == Int32(0) && return nothing
        delta = deltas[b]
        iszero(delta) && return nothing
        store_vec!(Position, i, load_vec(Position, i) + delta)
        if GhostPoints !== nothing && !isempty(GhostPoints)
            slot = BoundarySlot === nothing ? i : BoundarySlot[i]
            if slot != Int32(0) && !iszero(GhostPoints[slot])
                GhostPoints[slot] = GhostPoints[slot] + delta
            end
        end
    end
    return nothing
end

#---------------------------------------------------------------
# Open Boundaries (OpenChannel, ImpingingJet, SpinningInlet)
#---------------------------------------------------------------

function _dual_prepare_open_boundary(SimOpenBoundaries, SimParticles, SimConstants, SimKernel,
                                     SimMetaData, origin::SVector{D, Float64}, dev::CuDevice) where {D}
    SimOpenBoundaries === nothing && return nothing
    return CUDA.device!(dev) do
        prepare_open_boundary(SimOpenBoundaries, SimParticles, SimConstants, SimKernel, SimMetaData; origin)
    end
end

function _dual_open_boundary_values!(ranks::Tuple{DualRankState, DualRankState},
                                     half::Bool, steps, SimKernel, SimConstants, boundary_mode,
                                     transfer_mode::Symbol, telemetry::DualSimTelemetry;
                                     use_cell_overflow::Bool = false)
    ranks[1].open_boundary === nothing && return nothing
    ranks[1].open_boundary.configuration isa SpinningInlet && return nothing
    step_pair = steps isa Tuple ? steps : (steps, steps)
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                pos, vel, rho = if half
                    ph, vh = predictor_arrays(r.sup, r.gpu)
                    (ph, vh, predictor_density(r.sup, r.gpu))
                else
                    (r.gpu.Position, r.gpu.Velocity, r.gpu.Density)
                end
                launch_open_boundary_values!(r.open_boundary, pos, vel, rho,
                    r.gpu.Type, r.gpu.GroupMarker, r.cl.CellStart, kernel_grid(r.cl),
                    SimKernel, SimConstants, step_pair[r_idx]; target_indices = r.owned_indices)
                if r.sup.InvDensity !== nothing || r.sup.Pressure !== nothing
                    inv_d = half ? r.sup.InvDensityₙ⁺ : r.sup.InvDensity
                    p_c = half ? r.sup.Pressureₙ⁺ : r.sup.Pressure
                    launch_prepare_interactions!(pos, step_pair[r_idx];
                        inverse_density = inv_d, pressure = p_c,
                        Density = rho, SimConstants, ParticleType = r.gpu.Type, boundary_mode)
                end
            end
        end
    end
    # Propagate updated buffer velocities/densities to peer halos.
    _enqueue_halo_state_exchange!(ranks, half, SimKernel, SimConstants, boundary_mode,
        transfer_mode, telemetry; use_cell_overflow, steps = step_pair, record_telemetry = false)
    if !_dual_cp_seg_active(ranks)
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                (ranks[1].n_send > 0 || ranks[2].n_send > 0) && CUDA.wait(r.halo_ready_ev, r.compute_stream)
            end
        end
    end
    return nothing
end

function _dual_open_boundary_events!(ranks::Tuple{DualRankState, DualRankState},
                                     SimKernel, SimConstants, steps)
    ranks[1].open_boundary === nothing && return false
    step_pair = steps isa Tuple ? steps : (steps, steps)
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                launch_open_boundary_events!(r.open_boundary, r.gpu, r.sup, r.cl,
                    SimKernel, SimConstants, step_pair[r_idx]; target_indices = r.owned_indices)
                GC.@preserve r unsafe_copyto!(pointer(r.small_counts_host.arr), pointer(r.open_boundary.counters), 1;
                    stream = r.compute_stream, async = true)
            end
        end
    end
    emitted = false
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.synchronize(r.compute_stream)
        end
        cur = Int(r.small_counts_host.arr[1])
        if cur > r.open_emitted_prev
            emitted = true
        end
        r.open_emitted_prev = cur
    end
    return emitted
end

function _dual_open_boundary_state(ranks::Tuple{DualRankState, DualRankState}, SimParticles)
    ranks[1].open_boundary === nothing && return nothing
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            GC.@preserve r unsafe_copyto!(pointer(r.small_counts_host.arr), pointer(r.open_boundary.counters), 2; async = false)
        end
    end
    c1 = ranks[1].small_counts_host.arr
    c2 = ranks[2].small_counts_host.arr
    st = ranks[1].open_boundary
    return (;
        emitted_particles = Int32(c1[1] + c2[1]),
        retired_particles = Int32(c1[2] + c2[2]),
        active_fluid = count(==(Fluid), SimParticles.Type),
        reserve_particles = st.reserve_particles,
        initial_active_fluid = st.initial_active_fluid,
        remaining_reserve = count(i -> SimParticles.Type[i] == Frozen &&
            SimParticles.GroupMarker[i] == st.configuration.reserve_marker, eachindex(SimParticles.ID)),
    )
end

#---------------------------------------------------------------
# Divergence Cleaning across both ranks
#---------------------------------------------------------------

function _dual_exchange_cleaning_psi!(ranks::Tuple{DualRankState, DualRankState},
                                      half::Bool, transfer_mode::Symbol, telemetry::DualSimTelemetry;
                                      steps = (nothing, nothing), record_telemetry::Bool = true)
    ranks[1].cleaning === nothing && return nothing
    _exchange_halo_scalar!(ranks, r -> half ? r.cleaning.half : r.cleaning.psi,
        transfer_mode, telemetry; steps, record_telemetry)
    return nothing
end

function dual_max_scalar_kernel!(out::CuDeviceVector{T}, partial::CuDeviceVector{SVector{1, T}},
                                 nblocks::Int32) where {T}
    tid = threadIdx().x
    v = zero(T)
    b = tid
    @inbounds while b <= nblocks
        v = max(v, partial[b][1])
        b += blockDim().x
    end
    sh = CuStaticSharedArray(T, 256)
    @inbounds sh[tid] = v
    sync_threads()
    s = Int32(128)
    while s >= Int32(1)
        if tid <= s
            @inbounds sh[tid] = max(sh[tid], sh[tid + s])
        end
        sync_threads()
        s >>= Int32(1)
    end
    tid == Int32(1) && (@inbounds out[1] = sh[1])
    return nothing
end

function _dual_cleaning_max_speed(ranks::Tuple{DualRankState{D, T}, DualRankState{D, T}}) where {D, T}
    ranks[1].cleaning === nothing && return 0.0
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                sig = r.cleaning.signal
                out = _subcu(r.local_stats_dev, 1)
                @cuda threads=256 blocks=1 dual_max_scalar_kernel!(out, sig.partial, Int32(sig.nblocks))
                GC.@preserve r unsafe_copyto!(pointer(r.local_stats_host.arr), pointer(out), 1;
                    stream = r.compute_stream, async = true)
            end
        end
    end
    vmax = 0.0
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.synchronize(r.compute_stream)
        end
        vmax = max(vmax, Float64(r.local_stats_host.arr[1]))
    end
    return vmax
end

function _dual_gather_cleaning_psi(ranks::Tuple{DualRankState{D, T}, DualRankState{D, T}}, N::Int) where {D, T}
    ranks[1].cleaning === nothing && return nothing
    psi_out = Vector{T}(undef, N)
    off = 0
    for r_idx in 1:2
        r = ranks[r_idx]
        n = r.n_owned
        n == 0 && continue
        CUDA.device!(r.dev) do
            r.out_scalar = _ensure_cuvec!(r.out_scalar, n)
            CUDA.stream!(r.compute_stream) do
                @cuda threads=256 blocks=cld(n, 256) dual_pack_vec_kernel!(
                    r.out_scalar, r.cleaning.psi, r.owned_indices, Int32(n))
            end
            CUDA.synchronize(r.compute_stream)
            copyto!(psi_out, off + 1, Array(view(r.out_scalar, 1:n)), 1, n)
        end
        off += n
    end
    return psi_out
end

#---------------------------------------------------------------
# ConservativePressure distributed Block-PCG & Helmholtz PPE
#---------------------------------------------------------------

const _DUAL_CP_DIRECT_REDUCE_MAX = 32_768

function _dual_cp_dot_force_kernel!(out::CuDeviceVector{Float64}, a, b, a_mu, b_mu, active,
                                    owned_indices, n_owned::Int32, ::Val{DoMu},
                                    ::Val{Direct} = Val(false)) where {DoMu, Direct}
    tid = threadIdx().x
    idx = (blockIdx().x - Int32(1)) * blockDim().x + tid
    stride = blockDim().x * gridDim().x
    s1 = 0.0
    s2 = 0.0
    @inbounds while idx <= n_owned
        i = owned_indices[idx]
        if active[i] != UInt8(0)
            s1 += Float64(dot(a[i], b[i]))
            if DoMu
                s2 += Float64(a_mu[i]) * Float64(b_mu[i])
            end
        end
        idx += stride
    end
    sh1 = CuStaticSharedArray(Float64, 256)
    sh2 = CuStaticSharedArray(Float64, 256)
    @inbounds sh1[tid] = s1
    @inbounds sh2[tid] = s2
    sync_threads()
    s = Int32(128)
    while s >= Int32(1)
        if tid <= s
            @inbounds sh1[tid] += sh1[tid + s]
            @inbounds sh2[tid] += sh2[tid + s]
        end
        sync_threads()
        s >>= Int32(1)
    end
    if tid == Int32(1)
        if Direct
            @inbounds begin
                out[1] = sh1[1]
                out[2] = DoMu ? sh2[1] : 0.0
            end
        else
            CUDA.@atomic out[1] += sh1[1]
            DoMu && (CUDA.@atomic out[2] += sh2[1])
        end
    end
    return nothing
end

function _dual_cp_dot_ppe_kernel!(out::CuDeviceVector{Float64}, a, b, active,
                                  owned_indices, n_owned::Int32, scale_vec = nothing,
                                  ::Val{Direct} = Val(false)) where {Direct}
    tid = threadIdx().x
    idx = (blockIdx().x - Int32(1)) * blockDim().x + tid
    stride = blockDim().x * gridDim().x
    s1 = 0.0
    @inbounds while idx <= n_owned
        i = owned_indices[idx]
        if active[i] != UInt8(0)
            s1 += scale_vec === nothing ? (Float64(a[i]) * Float64(b[i])) :
                                          (Float64(a[i]) * Float64(b[i]) * Float64(scale_vec[i]))
        end
        idx += stride
    end
    sh = CuStaticSharedArray(Float64, 256)
    @inbounds sh[tid] = s1
    sync_threads()
    s = Int32(128)
    while s >= Int32(1)
        if tid <= s
            @inbounds sh[tid] += sh[tid + s]
        end
        sync_threads()
        s >>= Int32(1)
    end
    if tid == Int32(1)
        if Direct
            @inbounds out[1] = sh[1]
        else
            CUDA.@atomic out[1] += sh[1]
        end
    end
    return nothing
end

function _dual_cp_ppe_mean_owned_kernel!(out::CuDeviceVector{Float64}, dp, Density, InvDensity,
                                         active, owned_indices, n_owned::Int32,
                                         ::Val{Direct} = Val(false)) where {Direct}
    tid = threadIdx().x
    idx = (blockIdx().x - Int32(1)) * blockDim().x + tid
    stride = blockDim().x * gridDim().x
    s1 = 0.0
    s2 = 0.0
    T = eltype(Density)
    @inbounds while idx <= n_owned
        i = owned_indices[idx]
        if active[i] != UInt8(0)
            inv_r = InvDensity !== nothing ? Float64(InvDensity[i]) : (1.0 / Float64(Density[i]))
            w = inv_r * inv_r
            s1 += w * Float64(dp[i])
            s2 += w
        end
        idx += stride
    end
    sh1 = CuStaticSharedArray(Float64, 256)
    sh2 = CuStaticSharedArray(Float64, 256)
    @inbounds sh1[tid] = s1
    @inbounds sh2[tid] = s2
    sync_threads()
    s = Int32(128)
    while s >= Int32(1)
        if tid <= s
            @inbounds sh1[tid] += sh1[tid + s]
            @inbounds sh2[tid] += sh2[tid + s]
        end
        sync_threads()
        s >>= Int32(1)
    end
    if tid == Int32(1)
        if Direct
            @inbounds begin
                out[1] = sh1[1]
                out[2] = sh2[1]
            end
        else
            CUDA.@atomic out[1] += sh1[1]
            CUDA.@atomic out[2] += sh2[1]
        end
    end
    return nothing
end

function _dual_cp_ppe_rhs_sum_owned_kernel!(out::CuDeviceVector{Float64}, r_vec, active,
                                            owned_indices, n_owned::Int32,
                                            ::Val{Direct} = Val(false)) where {Direct}
    tid = threadIdx().x
    idx = (blockIdx().x - Int32(1)) * blockDim().x + tid
    stride = blockDim().x * gridDim().x
    s1 = 0.0
    s2 = 0.0
    @inbounds while idx <= n_owned
        i = owned_indices[idx]
        if active[i] != UInt8(0)
            s1 += Float64(r_vec[i])
            s2 += 1.0
        end
        idx += stride
    end
    sh1 = CuStaticSharedArray(Float64, 256)
    sh2 = CuStaticSharedArray(Float64, 256)
    @inbounds sh1[tid] = s1
    @inbounds sh2[tid] = s2
    sync_threads()
    s = Int32(128)
    while s >= Int32(1)
        if tid <= s
            @inbounds sh1[tid] += sh1[tid + s]
            @inbounds sh2[tid] += sh2[tid + s]
        end
        sync_threads()
        s >>= Int32(1)
    end
    if tid == Int32(1)
        if Direct
            @inbounds begin
                out[1] = sh1[1]
                out[2] = sh2[1]
            end
        else
            CUDA.@atomic out[1] += sh1[1]
            CUDA.@atomic out[2] += sh2[1]
        end
    end
    return nothing
end

function _dual_cp_copy_dot2_kernel!(dst::CuDeviceVector{Float64}, src::CuDeviceVector{Float64})
    @inbounds begin
        dst[1] = src[1]
        dst[2] = src[2]
    end
    return nothing
end

function _dual_cp_zero_dot2_kernel!(dst::CuDeviceVector{Float64})
    @inbounds begin
        dst[1] = 0.0
        dst[2] = 0.0
    end
    return nothing
end

function _dual_cp_sum_mapped_1_kernel!(sc::CuDeviceVector{Float64}, idx1::Int32,
                                       loc::CuDeviceVector{Float64}, peer::CuDeviceVector{Float64})
    @inbounds sc[idx1] = loc[1] + peer[1]
    return nothing
end

function _dual_cp_sum_mapped_2_kernel!(sc::CuDeviceVector{Float64}, idx1::Int32, idx2::Int32,
                                       loc::CuDeviceVector{Float64}, peer::CuDeviceVector{Float64})
    @inbounds begin
        sc[idx1] = loc[1] + peer[1]
        sc[idx2] = loc[2] + peer[2]
    end
    return nothing
end

@inline _dual_cp_can_device_reduce(ranks::Tuple{DualRankState, DualRankState}) =
    (ranks[1].capturing_cp_graph || _dual_cp_seg_active(ranks)) &&
    ranks[1].cp_dot_mapped_dev !== nothing && ranks[1].cp_dot_mapped_peer_dev !== nothing &&
    ranks[2].cp_dot_mapped_dev !== nothing && ranks[2].cp_dot_mapped_peer_dev !== nothing

@inline _dual_cp_mapped_slot(buf::CuVector{Float64}, bank::Int) =
    bank == 0 ? buf : _subcu_offset(buf, 2, 2)

@inline function _dual_cp_next_bank!(ranks::Tuple{DualRankState, DualRankState})
    if _dual_cp_seg_active(ranks)
        b = ranks[1].cp_dot_bank
        ranks[1].cp_dot_bank = 1 - b
        return b
    end
    return 0
end

function _dual_cp_device_sum_to_scalars!(ranks::Tuple{DualRankState, DualRankState}, get_sc,
                                         idx1::Int, idx2::Int = 0; bank::Int = 0)
    seg = _dual_cp_seg_active(ranks)
    if seg
        _dual_seg_barrier!(ranks, () -> begin
            r1, r2 = ranks[1], ranks[2]
            CUDA.device!(r1.dev) do; CUDA.record(r1.cp_dot_ready_ev, r1.compute_stream); end
            CUDA.device!(r2.dev) do; CUDA.record(r2.cp_dot_ready_ev, r2.compute_stream); end
            CUDA.device!(r1.dev) do; CUDA.wait(r2.cp_dot_ready_ev, r1.compute_stream); end
            CUDA.device!(r2.dev) do; CUDA.wait(r1.cp_dot_ready_ev, r2.compute_stream); end
            nothing
        end)
    end
    for r_idx in 1:2
        r = ranks[r_idx]
        p = ranks[3 - r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                seg || CUDA.wait(p.cp_dot_ready_ev, r.compute_stream)
                loc = _dual_cp_mapped_slot(r.cp_dot_mapped_dev::CuVector{Float64}, bank)
                peer = _dual_cp_mapped_slot(r.cp_dot_mapped_peer_dev::CuVector{Float64}, bank)
                if idx2 > 0
                    @cuda threads=1 blocks=1 _dual_cp_sum_mapped_2_kernel!(get_sc(r), Int32(idx1), Int32(idx2), loc, peer)
                else
                    @cuda threads=1 blocks=1 _dual_cp_sum_mapped_1_kernel!(get_sc(r), Int32(idx1), loc, peer)
                end
                seg || CUDA.record(p.cp_dot_free_ev, r.compute_stream)
            end
        end
    end
    return nothing
end

function _dual_cp_sum_pair_dots_to_scalars!(ranks::Tuple{DualRankState, DualRankState},
                                            get_a, get_b, get_amu, get_bmu, get_act, do_mu::Bool,
                                            get_sc, idx1::Int, idx2::Int)
    if _dual_cp_can_device_reduce(ranks)
        seg = _dual_cp_seg_active(ranks)
        bank = _dual_cp_next_bank!(ranks)
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    seg || CUDA.wait(r.cp_dot_free_ev, r.compute_stream)
                    dst = _dual_cp_mapped_slot(r.cp_dot_mapped_dev::CuVector{Float64}, bank)
                    if r.n_owned > 0
                        if r.n_owned <= _DUAL_CP_DIRECT_REDUCE_MAX
                            @cuda threads=256 blocks=1 _dual_cp_dot_force_kernel!(
                                dst, get_a(r), get_b(r), get_amu(r), get_bmu(r), get_act(r),
                                r.owned_indices, Int32(r.n_owned), Val(do_mu), Val(true))
                        else
                            buf = r.cp_dot_dev
                            fill!(buf, 0.0)
                            blocks = min(256, cld(r.n_owned, 256))
                            @cuda threads=256 blocks=blocks _dual_cp_dot_force_kernel!(
                                buf, get_a(r), get_b(r), get_amu(r), get_bmu(r), get_act(r),
                                r.owned_indices, Int32(r.n_owned), Val(do_mu), Val(false))
                            @cuda threads=1 blocks=1 _dual_cp_copy_dot2_kernel!(dst, buf)
                        end
                    else
                        @cuda threads=1 blocks=1 _dual_cp_zero_dot2_kernel!(dst)
                    end
                    seg || CUDA.record(r.cp_dot_ready_ev, r.compute_stream)
                end
            end
        end
        _dual_cp_device_sum_to_scalars!(ranks, get_sc, idx1, do_mu ? idx2 : 0; bank)
        return nothing
    end
    v1, v2 = _dual_cp_sum_pair_dots(ranks, get_a, get_b, get_amu, get_bmu, get_act, do_mu)
    if do_mu
        _dual_cp_write_two_scalars!(ranks, get_sc, idx1, v1, idx2, v2)
    else
        _dual_cp_write_scalar!(ranks, get_sc, idx1, v1)
    end
    return nothing
end

function _dual_cp_set_scalar_kernel!(sc::CuDeviceVector{Float64}, idx::Int32, val::Float64)
    @inbounds sc[idx] = val
    return nothing
end

function _dual_cp_set_two_scalars_kernel!(sc::CuDeviceVector{Float64},
                                          idx1::Int32, val1::Float64,
                                          idx2::Int32, val2::Float64)
    @inbounds begin
        sc[idx1] = val1
        sc[idx2] = val2
    end
    return nothing
end

@inline function _dual_cp_enqueue_dot_readback!(r::DualRankState)
    if r.cp_dot_mapped_dev !== nothing
        @cuda threads=1 blocks=1 _dual_cp_copy_dot2_kernel!(r.cp_dot_mapped_dev::CuVector{Float64}, r.cp_dot_dev)
    else
        ensure_capacity!(r.cp_dot_host, 2)
        GC.@preserve r unsafe_copyto!(pointer(r.cp_dot_host.arr), pointer(r.cp_dot_dev), 2;
            stream = r.compute_stream, async = true)
    end
    return nothing
end

@inline function _dual_cp_finish_dot_readback(r::DualRankState)
    CUDA.device!(r.dev) do
        CUDA.synchronize(r.compute_stream)
    end
    if r.cp_dot_mapped_dev !== nothing
        return @inbounds (r.cp_dot_mapped.arr[1], r.cp_dot_mapped.arr[2])
    end
    return @inbounds (r.cp_dot_host.arr[1], r.cp_dot_host.arr[2])
end

function _dual_cp_sum_pair_dots(ranks::Tuple{DualRankState, DualRankState},
                                get_a, get_b, get_amu, get_bmu, get_act, do_mu::Bool)
    for r_idx in 1:2
        r = ranks[r_idx]
        r.n_owned == 0 && continue
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                if r.cp_dot_mapped_dev !== nothing && r.n_owned <= _DUAL_CP_DIRECT_REDUCE_MAX
                    @cuda threads=256 blocks=1 _dual_cp_dot_force_kernel!(
                        r.cp_dot_mapped_dev::CuVector{Float64}, get_a(r), get_b(r), get_amu(r), get_bmu(r), get_act(r),
                        r.owned_indices, Int32(r.n_owned), Val(do_mu), Val(true))
                else
                    buf = r.cp_dot_dev
                    fill!(buf, 0.0)
                    blocks = min(256, cld(r.n_owned, 256))
                    @cuda threads=256 blocks=blocks _dual_cp_dot_force_kernel!(
                        buf, get_a(r), get_b(r), get_amu(r), get_bmu(r), get_act(r),
                        r.owned_indices, Int32(r.n_owned), Val(do_mu))
                    _dual_cp_enqueue_dot_readback!(r)
                end
            end
        end
    end
    v1 = ranks[1].n_owned == 0 ? (0.0, 0.0) : _dual_cp_finish_dot_readback(ranks[1])
    v2 = ranks[2].n_owned == 0 ? (0.0, 0.0) : _dual_cp_finish_dot_readback(ranks[2])
    return (v1[1] + v2[1], v1[2] + v2[2])
end

function _dual_cp_write_scalar!(ranks::Tuple{DualRankState, DualRankState}, get_sc, idx::Int, val::Float64)
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                @cuda threads=1 blocks=1 _dual_cp_set_scalar_kernel!(get_sc(r), Int32(idx), val)
            end
        end
    end
    return nothing
end

function _dual_cp_write_two_scalars!(ranks::Tuple{DualRankState, DualRankState}, get_sc,
                                     idx1::Int, val1::Float64, idx2::Int, val2::Float64)
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                @cuda threads=1 blocks=1 _dual_cp_set_two_scalars_kernel!(
                    get_sc(r), Int32(idx1), val1, Int32(idx2), val2)
            end
        end
    end
    return nothing
end

# Execute distributed ConservativePressure delta (Block-PCG force + continuity + viscosity +
# velocity_filter + regularization + shifting/TVF/ALE + floating reactions) across both GPUs!
function _dual_cp_delta!(ranks::Tuple{DualRankState{D, T}, DualRankState{D, T}},
                         half::Bool, steps, SimKernel, SimConstants, nu0::Real,
                         transfer_mode::Symbol, telemetry::DualSimTelemetry;
                         SingleNeighbor::Bool = false, sph_clip::Val = Val(false),
                         record_telemetry::Bool = true) where {D, T}
    ranks[1].cp === nothing && return nothing
    step_pair = steps isa Tuple ? steps : (steps, steps)
    cfg = ranks[1].cp.cfg
    GCP = GPUConservativePressure
    consistent_wall = Val(cfg.salih_consistent_operators && hasproperty(ranks[1].sup.boundary_data, :wall_normals))
    nu0_t = T(nu0)
    use_visc = cfg.conservative_viscosity > zero(T) && nu0_t > zero(T) && !isempty(ranks[1].cp.ws.tau)
    use_vfilt = cfg.velocity_filter > zero(T) && !isempty(ranks[1].cp.ws.vel_grad)
    use_bulk = cfg.bulk_viscosity > zero(T) && !isempty(ranks[1].cp.ws.p_bulk)
    if cfg.iterations == 0 && !use_bulk && cfg.regularization <= zero(T) && cfg.regularization_damping <= zero(T) &&
            cfg.shifting_pressure <= zero(T) && cfg.shifting_pressure_coeff <= zero(T) && !use_visc && !use_vfilt
        return nothing
    end

    m₀ = T(SimConstants.m₀)
    c₀ = T(SimConstants.c₀)
    ρ₀ = T(SimConstants.ρ₀)
    ρ₀⁻¹ = inv(ρ₀)
    p_bg = T(SimConstants.BackgroundPressure)
    apply_rho = cfg.apply_to_density && !isempty(ranks[1].cp.ws.mu)
    is_pred = !half && !SingleNeighbor
    eff_iters = if is_pred && cfg.predictor_iterations >= 0
        cfg.predictor_iterations
    else
        cfg.iterations
    end
    if cfg.solve_every > 1 && eff_iters > 0
        ws1 = ranks[1].cp.ws
        c_idx = ws1.call_counter
        ws1.call_counter = c_idx + 1
        if (c_idx % cfg.solve_every) != 0
            eff_iters = 0
        end
    end

    ew_val = GCP._cp_ew_val(cfg.edge_weight)
    p_shift = cfg.shifting_pressure + cfg.shifting_pressure_coeff * ρ₀ * (c₀ * c₀)
    use_advect_shift = GCP._cp_uses_advect_shift(cfg) && !isempty(ranks[1].cp.ws.shift_vel)
    use_vmas = use_advect_shift && cfg.shifting_mode === :conservative_ale && !isempty(ranks[1].cp.ws.pmass)
    if use_vmas
        for r in ranks
            ws_r = r.cp.ws
            if !ws_r.pmass_ready
                CUDA.device!(r.dev) do
                    fill!(ws_r.pmass, m₀)
                    fill!(ws_r.pmass_half, m₀)
                    if cfg.uniform_initial_volume && r.n_total > 0
                        n_act_r = Int32(r.cl.partitioned && 0 <= r.cl.n_fluid <= r.n_total ? r.cl.n_fluid : r.n_total)
                        n_act_r > Int32(0) && GCP.equalize_particle_volumes!(
                            ws_r, r.gpu.Density, r.gpu.Type, m₀, ρ₀, n_act_r, Val(r.cl.partitioned))
                    end
                end
                ws_r.pmass_ready = true
            end
        end
    end
    shift_val = GCP._cp_shift_val(p_shift, cfg.shifting_mode)
    use_pot = p_shift > zero(T) && cfg.shifting_mode === :kernel_potential
    p_shift_lim = (p_shift > zero(T) && !use_pot && !use_advect_shift) ? p_shift : zero(T)
    p_shift_pot = use_pot ? p_shift : zero(T)

    # Sync free-surface mask across halos if active
    use_self_fs = ranks[1].sup.FreeSurfaceMasks === nothing && cfg.free_surface_threshold > zero(T) && !isempty(ranks[1].cp.ws.fs_skin)
    if ranks[1].sup.FreeSurfaceMasks !== nothing
        fs_slot = half ? 1 : 2
        _exchange_halo_u8!(ranks, r -> r.sup.FreeSurfaceMasks[fs_slot], transfer_mode, telemetry;
            steps = step_pair, record_telemetry)
    end

    function _rank_cp_args(r)
        pos, vel, rho, inv_d, p_c = if half
            ph, vh = predictor_arrays(r.sup, r.gpu)
            (ph, vh, predictor_density(r.sup, r.gpu), r.sup.InvDensityₙ⁺, r.sup.Pressureₙ⁺)
        else
            (r.gpu.Position, r.gpu.Velocity, r.gpu.Density, r.sup.InvDensity, r.sup.Pressure)
        end
        wcs = r.cl.partitioned ? wall_cell_start(r.cl) : nothing
        n_active = Int32(r.cl.partitioned && 0 <= r.cl.n_fluid <= r.n_total ? r.cl.n_fluid : r.n_total)
        fs_mask = if r.sup.FreeSurfaceMasks !== nothing
            r.sup.FreeSurfaceMasks[half ? 1 : 2]
        elseif use_self_fs
            r.cp.ws.fs_skin
        else
            nothing
        end
        per = r.local_periodicity
        sc = per === nothing ? sph_clip : Val(false)
        return (; pos, vel, rho, inv_d, p_c, wcs, n_active, fs_mask, per, sc,
                  part_val = Val(r.cl.partitioned && wcs !== nothing))
    end

    halos_synced = (ranks[1].cp_halo_rebuild == ranks[1].cl.nrebuilds) &&
                   (ranks[2].cp_halo_rebuild == ranks[2].cl.nrebuilds)

    if use_self_fs && (eff_iters > 0 || (cfg.iterations == 0 && (use_bulk || use_visc || use_vfilt || use_advect_shift)))
        for r_idx in 1:2
            r = ranks[r_idx]
            a = _rank_cp_args(r)
            a.n_active <= Int32(0) && continue
            ws = r.cp.ws
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    GCP._cp_launch_detect_fs_skin!(ws.fs_skin, a.pos, a.rho, a.inv_d, r.gpu.Type,
                        r.cl.CellStart, a.wcs, r.gpu.CellID, kernel_grid(r.cl), r.cl.cell_overflow, SimKernel,
                        m₀, cfg.free_surface_threshold, a.n_active, step_pair[r_idx], a.per, a.part_val, a.sc)
                end
            end
        end
        _exchange_halo_u8!(ranks, r -> r.cp.ws.fs_skin, transfer_mode, telemetry; steps = step_pair, record_telemetry)
    end

    # 1. Distributed Block-PCG for (lam, mu)
    if eff_iters > 0
        eff_mu = apply_rho ? (cfg.mu_iterations < 0 ? (T === Float32 ? min(2, eff_iters) : eff_iters) : min(cfg.mu_iterations, eff_iters)) : 0
        # 1a. RHS + active mask on each rank -> sync halo `active`!
        for r_idx in 1:2
            r = ranks[r_idx]
            a = _rank_cp_args(r)
            a.n_active <= Int32(0) && continue
            ws = r.cp.ws
            eff_pmass = use_vmas ? (half ? ws.pmass_half : ws.pmass) : nothing
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    has_dirs = Val(GCP._cp_wall_directions(r.sup.boundary_data, consistent_wall) !== nothing)
                    GCP._cp_launch_rhs_mask!(ws, a.fs_mask,
                        a.pos, a.rho, a.inv_d, a.vel, a.p_c, r.gpu.Type,
                        r.cl.CellStart, a.wcs, r.gpu.CellID, r.sup.boundary_data, kernel_grid(r.cl), r.cl.cell_overflow, SimKernel,
                        m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, cfg.free_surface_threshold, cfg.bulk_viscosity, p_shift, cfg.shifting_damping,
                        a.n_active, step_pair[r_idx], a.per,
                        a.part_val, Val(true), Val(apply_rho), Val(use_bulk), Val(true), has_dirs, consistent_wall, a.sc, shift_val, eff_pmass)
                end
            end
        end
        _exchange_halo_u8!(ranks, r -> r.cp.ws.active, transfer_mode, telemetry; steps = step_pair, record_telemetry)
        if use_bulk
            _exchange_halo_scalar!(ranks, r -> r.cp.ws.p_bulk, transfer_mode, telemetry; steps = step_pair, record_telemetry)
        end
        # Warm-start (lam, mu) halos stay valid across non-rebuild stages; only resync after a rebuild.
        if !halos_synced
            if apply_rho
                _exchange_halo_pair!(ranks, r -> r.cp.ws.lambda, r -> r.cp.ws.mu, transfer_mode, telemetry; steps = step_pair, record_telemetry)
            else
                _exchange_halo_vector!(ranks, r -> r.cp.ws.lambda, transfer_mode, telemetry; steps = step_pair, record_telemetry)
            end
        end

        # 1b. Diag + initial residual/search direction on each rank
        for r_idx in 1:2
            r = ranks[r_idx]
            a = _rank_cp_args(r)
            a.n_active <= Int32(0) && continue
            ws = r.cp.ws
            eff_pmass = use_vmas ? (half ? ws.pmass_half : ws.pmass) : nothing
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    GCP._cp_launch_diag_init!(ws,
                        nothing, nothing, nothing, ntuple(_ -> Int32(1), Val(D)), ntuple(_ -> Int32(0), Val(D)),
                        a.pos, a.rho, a.inv_d, r.gpu.Type, r.cl.CellStart, a.wcs, r.gpu.CellID, kernel_grid(r.cl), r.cl.cell_overflow, SimKernel,
                        m₀, a.n_active, step_pair[r_idx], a.per,
                        a.part_val, Val(true), Val(true), Val(apply_rho), Val(true), a.sc, Val(false), Val(false), ew_val, eff_pmass)
                end
            end
        end

        # Global initial <r, z> strictly over owned particles (p == z after diag_init!)
        _dual_cp_sum_pair_dots_to_scalars!(ranks, r -> r.cp.ws.r, r -> r.cp.ws.p,
            r -> r.cp.ws.r_mu, r -> r.cp.ws.p_mu, r -> r.cp.ws.active, apply_rho,
            r -> r.cp.ws.scalars, 1, 7)

        # 1c. Distributed Block-PCG iterations
        for k in 1:eff_iters
            solve_mu_k = apply_rho && k <= eff_mu
            cur = Int32((k - 1) & 1)
            nxt = Int32(k & 1)
            if solve_mu_k
                _exchange_halo_pair!(ranks, r -> r.cp.ws.p, r -> r.cp.ws.p_mu, transfer_mode, telemetry; steps = step_pair, record_telemetry)
            else
                _exchange_halo_vector!(ranks, r -> r.cp.ws.p, transfer_mode, telemetry; steps = step_pair, record_telemetry)
            end
            for r_idx in 1:2
                r = ranks[r_idx]
                a = _rank_cp_args(r)
                a.n_active <= Int32(0) && continue
                ws = r.cp.ws
                eff_pmass = use_vmas ? (half ? ws.pmass_half : ws.pmass) : nothing
                CUDA.device!(r.dev) do
                    CUDA.stream!(r.compute_stream) do
                        GCP._cp_launch_spmv!(ws, a.pos, nothing, a.rho, a.inv_d, r.gpu.Type,
                            r.cl.CellStart, r.gpu.CellID, kernel_grid(r.cl), r.cl.cell_overflow, SimKernel,
                            m₀, a.n_active, cur, nxt, 0.0, step_pair[r_idx], a.per,
                            a.part_val, Val(true), Val(solve_mu_k), a.sc, Val(false), ew_val, eff_pmass)
                    end
                end
            end
            _dual_cp_sum_pair_dots_to_scalars!(ranks, r -> r.cp.ws.p, r -> r.cp.ws.Ap,
                r -> r.cp.ws.p_mu, r -> r.cp.ws.Ap_mu, r -> r.cp.ws.active, solve_mu_k,
                r -> r.cp.ws.scalars, Int(4 + cur), Int(10 + cur))

            for r_idx in 1:2
                r = ranks[r_idx]
                a = _rank_cp_args(r)
                a.n_active <= Int32(0) && continue
                ws = r.cp.ws
                CUDA.device!(r.dev) do
                    CUDA.stream!(r.compute_stream) do
                        GCP._cp_launch_update!(ws, a.n_active, cur, nxt, 0.0, step_pair[r_idx],
                            T, Val(solve_mu_k), Val(false))
                    end
                end
            end
            if k < eff_iters
                _dual_cp_sum_pair_dots_to_scalars!(ranks, r -> r.cp.ws.r, r -> r.cp.ws.Ap,
                    r -> r.cp.ws.r_mu, r -> r.cp.ws.Ap_mu, r -> r.cp.ws.active, solve_mu_k,
                    r -> r.cp.ws.scalars, Int(1 + nxt), Int(7 + nxt))
                for r_idx in 1:2
                    r = ranks[r_idx]
                    a = _rank_cp_args(r)
                    a.n_active <= Int32(0) && continue
                    ws = r.cp.ws
                    CUDA.device!(r.dev) do
                        CUDA.stream!(r.compute_stream) do
                            GCP._cp_launch_p_update!(ws, a.n_active, cur, nxt, 0.0, step_pair[r_idx],
                                T, Val(solve_mu_k), Val(false))
                        end
                    end
                end
            end
        end
    end

    # Sync final (active, lam, mu) to peer halos so apply_delta & floating_reaction see exact pair values!
    # When eff_iters > 0, `active` was already synced right after rhs_mask and never changes during PCG.
    # When eff_iters == 0 and no rebuild occurred, all three are already synced from the previous corrector.
    if eff_iters > 0
        if apply_rho
            _exchange_halo_pair!(ranks, r -> r.cp.ws.lambda, r -> r.cp.ws.mu, transfer_mode, telemetry; steps = step_pair, record_telemetry)
        else
            _exchange_halo_vector!(ranks, r -> r.cp.ws.lambda, transfer_mode, telemetry; steps = step_pair, record_telemetry)
        end
        ranks[1].cp_halo_rebuild = ranks[1].cl.nrebuilds
        ranks[2].cp_halo_rebuild = ranks[2].cl.nrebuilds
    elseif !halos_synced
        _exchange_halo_u8!(ranks, r -> r.cp.ws.active, transfer_mode, telemetry; steps = step_pair, record_telemetry)
        if apply_rho
            _exchange_halo_pair!(ranks, r -> r.cp.ws.lambda, r -> r.cp.ws.mu, transfer_mode, telemetry; steps = step_pair, record_telemetry)
        else
            _exchange_halo_vector!(ranks, r -> r.cp.ws.lambda, transfer_mode, telemetry; steps = step_pair, record_telemetry)
        end
        ranks[1].cp_halo_rebuild = ranks[1].cl.nrebuilds
        ranks[2].cp_halo_rebuild = ranks[2].cl.nrebuilds
    end

    if use_bulk && eff_iters == 0
        for r_idx in 1:2
            r = ranks[r_idx]
            a = _rank_cp_args(r)
            a.n_active <= Int32(0) && continue
            ws = r.cp.ws
            eff_pmass = use_vmas ? (half ? ws.pmass_half : ws.pmass) : nothing
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    GCP._cp_launch_bulk_pressure!(ws.p_bulk, a.fs_mask,
                        a.pos, a.rho, a.inv_d, a.vel, r.gpu.Type,
                        r.cl.CellStart, a.wcs, nothing, nothing, r.gpu.CellID, kernel_grid(r.cl), r.cl.cell_overflow, SimKernel,
                        m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, cfg.free_surface_threshold, cfg.bulk_viscosity,
                        a.n_active, step_pair[r_idx], a.per, a.part_val, a.sc, eff_pmass)
                end
            end
        end
        _exchange_halo_scalar!(ranks, r -> r.cp.ws.p_bulk, transfer_mode, telemetry; steps = step_pair, record_telemetry)
    end

    # 2. Optional conservative_viscosity (tau) and velocity_filter (vel_grad) + halo sync!
    # Match single-GPU: predictor half-steps that reuse the corrector solve also reuse vel_grad
    # when halos are already synced (no rebuild since last corrector).
    r_g_inv = inv(min(SimKernel.H, T(2.85) * T(SimConstants.dx)))
    r_hp_inv = inv(min(SimKernel.h, T(1.8) * T(SimConstants.dx)))
    do_vfilt_now = use_vfilt && !(is_pred && cfg.predictor_iterations == 0 && halos_synced)
    if use_visc || do_vfilt_now
        for r_idx in 1:2
            r = ranks[r_idx]
            a = _rank_cp_args(r)
            n_v = use_visc ? Int32(r.n_total) : a.n_active
            n_v <= Int32(0) && continue
            ws = r.cp.ws
            eff_pmass = use_vmas ? (half ? ws.pmass_half : ws.pmass) : nothing
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    GCP._cp_launch_visc_tau!(ws.tau, ws.vel_grad, a.fs_mask, a.pos, a.rho, a.inv_d, a.vel, r.gpu.Type,
                        r.cl.CellStart, a.wcs, r.gpu.CellID, r.sup.boundary_data, kernel_grid(r.cl), r.cl.cell_overflow, SimKernel,
                        m₀, nu0_t, cfg.free_surface_threshold, r_g_inv, n_v, step_pair[r_idx], a.per,
                        a.part_val, a.sc, consistent_wall, Val(use_visc), Val(do_vfilt_now), eff_pmass)
                end
            end
        end
        if use_visc && do_vfilt_now
            _exchange_halo_pair!(ranks, r -> r.cp.ws.tau, r -> r.cp.ws.vel_grad, transfer_mode, telemetry; steps = step_pair, record_telemetry)
        else
            use_visc && _exchange_halo_generic!(ranks, r -> r.cp.ws.tau, transfer_mode, telemetry; steps = step_pair, record_telemetry)
            do_vfilt_now && _exchange_halo_generic!(ranks, r -> r.cp.ws.vel_grad, transfer_mode, telemetry; steps = step_pair, record_telemetry)
        end
    end

    # 3. Apply strictly-central conservative force & continuity deltas + optional TVF/ALE + floating reaction!
    use_reg = cfg.regularization > zero(T) || cfg.regularization_damping > zero(T)
    r0 = cfg.regularization_radius * T(SimConstants.dx)
    r0_sq = use_reg ? (r0 * r0) : zero(T)
    r0_inv = use_reg ? inv(r0) : zero(T)
    k_el = use_reg ? (m₀ * cfg.regularization * (c₀ * c₀) * r0_inv) : zero(T)
    k_damp = use_reg ? (m₀ * cfg.regularization_damping * c₀ * r0_inv) : zero(T)
    alpha_v = use_visc ? cfg.conservative_viscosity : zero(T)
    nu_hp = use_vfilt ? (cfg.velocity_filter * c₀ * SimKernel.h) : zero(T)

    for r_idx in 1:2
        r = ranks[r_idx]
        a = _rank_cp_args(r)
        a.n_active <= Int32(0) && continue
        ws = r.cp.ws
        eff_pmass = use_vmas ? (half ? ws.pmass_half : ws.pmass) : nothing
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                GCP._cp_launch_solver_apply_delta!(
                    r.gpu.Acceleration, r.sup.dρdtI, ws.lambda, ws.mu, ws.tau, ws.vel_grad, ws.active,
                    a.pos, a.rho, a.inv_d, a.vel, a.p_c, r.gpu.Type,
                    r.cl.CellStart, a.wcs, r.gpu.CellID, r.sup.boundary_data, kernel_grid(r.cl), r.cl.cell_overflow, SimKernel,
                    m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, cfg.max_correction_ratio, p_shift_lim, p_shift_pot,
                    r0_sq, r0_inv, k_el, k_damp, alpha_v, nu0_t, nu_hp, r_hp_inv,
                    a.n_active, step_pair[r_idx], a.per, a.part_val, Val(apply_rho), a.sc,
                    Val(use_reg), ew_val, Val(use_pot), Val(use_visc), consistent_wall, Val(use_vfilt),
                    eff_pmass, use_bulk ? ws.p_bulk : nothing)
            end
        end
    end

    if use_advect_shift
        alpha_tv = T(2) * p_shift * ρ₀⁻¹ / (c₀ * c₀)
        for r_idx in 1:2
            r = ranks[r_idx]
            a = _rank_cp_args(r)
            a.n_active <= Int32(0) && continue
            ws = r.cp.ws
            pmass_buf = half ? ws.pmass_half : ws.pmass
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    GCP._cp_launch_compute_shift_vel!(
                        ws.shift_vel, a.fs_mask, pmass_buf, a.pos, a.rho, a.inv_d, r.gpu.Type,
                        r.cl.CellStart, a.wcs, r.gpu.CellID, r.sup.boundary_data, kernel_grid(r.cl), r.cl.cell_overflow, SimKernel,
                        m₀, c₀, ρ₀, ρ₀⁻¹, T(SimConstants.dx), alpha_tv,
                        a.n_active, step_pair[r_idx], a.per, a.part_val, a.sc, consistent_wall, Val(use_vmas),
                        a.vel, cfg.shifting_flow_coeff)
                end
            end
        end
        _exchange_halo_vector!(ranks, r -> r.cp.ws.shift_vel, transfer_mode, telemetry; steps = step_pair, record_telemetry)
        for r_idx in 1:2
            r = ranks[r_idx]
            a = _rank_cp_args(r)
            a.n_active <= Int32(0) && continue
            ws = r.cp.ws
            pmass_buf = half ? ws.pmass_half : ws.pmass
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    GCP._cp_launch_apply_tv_ale!(
                        r.gpu.Acceleration, r.sup.dρdtI, ws.dm_dt, ws.shift_vel, pmass_buf,
                        a.pos, a.rho, a.inv_d, a.vel, r.gpu.Type,
                        r.cl.CellStart, a.wcs, r.gpu.CellID, kernel_grid(r.cl), r.cl.cell_overflow, SimKernel,
                        m₀, a.n_active, step_pair[r_idx], a.per, a.part_val, a.sc, Val(use_vmas))
                end
            end
        end
    end

    if ranks[1].floating !== nothing && ranks[1].floating.active
        for r_idx in 1:2
            r = ranks[r_idx]
            n_fl = Int32(length(r.floating.indices))
            n_fl <= Int32(0) && continue
            a = _rank_cp_args(r)
            ws = r.cp.ws
            eff_pmass = use_vmas ? (half ? ws.pmass_half : ws.pmass) : nothing
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    GCP._cp_launch_floating_reaction!(
                        r.gpu.Acceleration, ws.lambda, ws.tau, ws.active,
                        a.pos, a.rho, a.inv_d, a.vel, a.p_c, r.gpu.Type,
                        r.gpu.GroupMarker, r.floating.indices, r.floating.interaction_mass,
                        r.cl.CellStart, r.gpu.CellID, r.sup.boundary_data, kernel_grid(r.cl), r.cl.cell_overflow, SimKernel,
                        m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, cfg.max_correction_ratio, p_shift_lim, p_shift_pot,
                        r0_sq, r0_inv, k_el, k_damp, alpha_v, nu0_t,
                        n_fl, step_pair[r_idx], a.per, a.part_val, a.sc,
                        Val(use_reg), ew_val, Val(use_pot), Val(use_visc), consistent_wall,
                        eff_pmass, use_bulk ? ws.p_bulk : nothing)
                end
            end
        end
    end
    return nothing
end

function _dual_cp_advect_shift!(ranks::Tuple{DualRankState, DualRankState},
                                half::Bool, steps, SimKernel, SimConstants, factor::Real;
                                update_mass::Bool = false, use_cell_overflow::Bool = false)
    (ranks[1].cp === nothing || !_cp_uses_advect_shift(ranks[1].cp)) && return nothing
    step_pair = steps isa Tuple ? steps : (steps, steps)
    ov_slot = Int32(half ? 2 : 1)
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                pos = half ? predictor_arrays(r.sup, r.gpu)[1] : r.gpu.Position
                pc = half ? r.sup.PosCellsₙ⁺ : r.sup.PosCells
                n_fl = r.cl.partitioned && 0 <= r.cl.n_fluid <= r.n_total ? r.cl.n_fluid : nothing
                launch_conservative_pressure_advect_shift!(
                    r.cp, pos, r.gpu.Type, pc, r.gpu.CellID, kernel_grid(r.cl),
                    SimKernel.H, SimConstants.m₀, step_pair[r_idx], factor, n_fl;
                    update_mass, cell_overflow = use_cell_overflow ? r.cl.cell_overflow : nothing,
                    overflow_slot = ov_slot)
            end
        end
    end
    return nothing
end

# Distributed Helmholtz PPE post-step pressure projection across both GPUs!
function _dual_cp_projection!(ranks::Tuple{DualRankState{D, T}, DualRankState{D, T}},
                              steps, SimKernel, SimConstants, boundary_mode,
                              transfer_mode::Symbol, telemetry::DualSimTelemetry;
                              cache_final::Bool = false, sph_clip::Val = Val(false),
                              use_cell_overflow::Bool = false, record_telemetry::Bool = true) where {D, T}
    ranks[1].cp === nothing && return nothing
    cfg = ranks[1].cp.cfg
    omega = cfg.pressure_projection
    (omega <= zero(T) || ranks[1].cp.ws.ppe === nothing) && return nothing
    step_pair = steps isa Tuple ? steps : (steps, steps)
    GCP = GPUConservativePressure
    consistent_wall = Val(cfg.salih_consistent_operators && hasproperty(ranks[1].sup.boundary_data, :wall_normals))
    m₀ = T(SimConstants.m₀); c₀ = T(SimConstants.c₀); ρ₀ = T(SimConstants.ρ₀); ρ₀⁻¹ = inv(ρ₀)
    p_bg = T(SimConstants.BackgroundPressure)
    has_fs = cfg.free_surface_threshold > zero(T) || ranks[1].sup.FreeSurfaceMasks !== nothing
    pure_neumann = !has_fs
    dt_scale = T(cfg.pressure_projection_every)
    use_screen = isfinite(cfg.pressure_projection_screen) && c₀ > zero(T)
    ell_screen = use_screen ? (cfg.pressure_projection_screen * T(SimKernel.h)) : zero(T)
    tau_fixed = use_screen ? (ell_screen / c₀) : zero(T)
    inv_ell2 = use_screen ? inv(ell_screen * ell_screen) : zero(T)
    solve_neumann = pure_neumann && !use_screen
    fm_val = Val(T === Float32)

    # First exchange post-step accepted halo state so velocity divergence & PPE operator are globally exact!
    _enqueue_halo_state_exchange!(ranks, false, SimKernel, SimConstants, boundary_mode,
        transfer_mode, telemetry; use_cell_overflow, steps = step_pair, record_telemetry)
    if !_dual_cp_seg_active(ranks)
        for r_idx in 1:2
            CUDA.device!(ranks[r_idx].dev) do
                (ranks[1].n_send > 0 || ranks[2].n_send > 0) && CUDA.wait(ranks[r_idx].halo_ready_ev, ranks[r_idx].compute_stream)
            end
        end
    end

    use_self_fs = ranks[1].sup.FreeSurfaceMasks === nothing && cfg.free_surface_threshold > zero(T) && !isempty(ranks[1].cp.ws.fs_skin)
    function _ppe_args(r, st)
        wcs = r.cl.partitioned ? wall_cell_start(r.cl) : nothing
        n_active = Int32(r.cl.partitioned && 0 <= r.cl.n_fluid <= r.n_total ? r.cl.n_fluid : r.n_total)
        fs_mask = if cfg.free_surface_threshold > zero(T) && r.sup.FreeSurfaceMasks !== nothing
            r.sup.FreeSurfaceMasks[2]
        elseif use_self_fs
            r.cp.ws.fs_skin
        else
            nothing
        end
        per = r.local_periodicity
        sc = per === nothing ? sph_clip : Val(false)
        proj_step = (st !== nothing && cfg.pressure_projection_every > 1) ? GCP._SolveStep(st, Int32(cfg.pressure_projection_every)) : st
        return (; wcs, n_active, fs_mask, per, sc, proj_step, part_val = Val(r.cl.partitioned && wcs !== nothing))
    end

    # 1. Mark active mask + halo sync
    if has_fs
        if use_self_fs
            for r_idx in 1:2
                r = ranks[r_idx]
                a = _ppe_args(r, step_pair[r_idx])
                a.n_active <= Int32(0) && continue
                CUDA.device!(r.dev) do
                    CUDA.stream!(r.compute_stream) do
                        GCP._cp_launch_detect_fs_skin!(
                            r.cp.ws.fs_skin, r.gpu.Position, r.gpu.Density, cache_final ? r.sup.InvDensity : nothing, r.gpu.Type,
                            r.cl.CellStart, a.wcs, r.gpu.CellID, kernel_grid(r.cl), r.cl.cell_overflow, SimKernel,
                            m₀, cfg.free_surface_threshold, a.n_active, a.proj_step, a.per, a.part_val, a.sc)
                    end
                end
            end
            _exchange_halo_u8!(ranks, r -> r.cp.ws.fs_skin, transfer_mode, telemetry; steps = step_pair, record_telemetry)
        end
        for r_idx in 1:2
            r = ranks[r_idx]
            a = _ppe_args(r, step_pair[r_idx])
            a.n_active <= Int32(0) && continue
            ppe = r.cp.ws.ppe
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    GCP._cp_launch_ppe_mark_fs!(
                        ppe.active, a.fs_mask, r.gpu.Position, r.gpu.Density, cache_final ? r.sup.InvDensity : nothing, r.gpu.Type,
                        r.cl.CellStart, a.wcs, r.gpu.CellID, kernel_grid(r.cl), r.cl.cell_overflow, SimKernel,
                        m₀, cfg.free_surface_threshold, a.n_active, a.proj_step, a.per, a.part_val, a.sc)
                end
            end
        end
        _exchange_halo_u8!(ranks, r -> r.cp.ws.ppe.active, transfer_mode, telemetry; steps = step_pair, record_telemetry)
    end

    # 2. RHS + diagonal on each rank (fine distributed solve; no split-domain coarse mismatch!)
    for r_idx in 1:2
        r = ranks[r_idx]
        a = _ppe_args(r, step_pair[r_idx])
        a.n_active <= Int32(0) && continue
        ppe = r.cp.ws.ppe
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                @cuda threads=1 blocks=1 GCP._cp_ppe_zero_scalars_kernel!(ppe.scalars, a.proj_step)
                GCP._cp_launch_ppe_rhs_diag!(ppe,
                    nothing, nothing, nothing, nothing, ntuple(_ -> Int32(1), Val(D)), ntuple(_ -> Int32(0), Val(D)),
                    r.gpu.Position, r.gpu.Density, cache_final ? r.sup.InvDensity : nothing, r.gpu.Velocity, r.gpu.Type,
                    r.cl.CellStart, a.wcs, r.gpu.CellID, kernel_grid(r.cl), r.cl.cell_overflow, SimKernel,
                    m₀, tau_fixed, inv_ell2, dt_scale, zero(T), a.n_active, a.proj_step, a.per, a.part_val,
                    Val(has_fs), a.sc, Val(false))
            end
        end
    end
    _exchange_halo_u8!(ranks, r -> r.cp.ws.ppe.active, transfer_mode, telemetry; steps = step_pair, record_telemetry)

    dev_reduce = _dual_cp_can_device_reduce(ranks)
    seg = _dual_cp_seg_active(ranks)
    if solve_neumann
        bank = _dual_cp_next_bank!(ranks)
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    (dev_reduce && !seg) && CUDA.wait(r.cp_dot_free_ev, r.compute_stream)
                    if r.n_owned > 0
                        if r.cp_dot_mapped_dev !== nothing && r.n_owned <= _DUAL_CP_DIRECT_REDUCE_MAX
                            dst = _dual_cp_mapped_slot(r.cp_dot_mapped_dev::CuVector{Float64}, bank)
                            @cuda threads=256 blocks=1 _dual_cp_ppe_rhs_sum_owned_kernel!(
                                dst, r.cp.ws.ppe.r, r.cp.ws.ppe.active,
                                r.owned_indices, Int32(r.n_owned), Val(true))
                        else
                            fill!(r.cp_dot_dev, 0.0)
                            blocks = min(256, cld(r.n_owned, 256))
                            @cuda threads=256 blocks=blocks _dual_cp_ppe_rhs_sum_owned_kernel!(
                                r.cp_dot_dev, r.cp.ws.ppe.r, r.cp.ws.ppe.active, r.owned_indices, Int32(r.n_owned), Val(false))
                            if r.cp_dot_mapped_dev !== nothing
                                dst = _dual_cp_mapped_slot(r.cp_dot_mapped_dev::CuVector{Float64}, bank)
                                @cuda threads=1 blocks=1 _dual_cp_copy_dot2_kernel!(dst, r.cp_dot_dev)
                            else
                                _dual_cp_enqueue_dot_readback!(r)
                            end
                        end
                    elseif dev_reduce
                        dst = _dual_cp_mapped_slot(r.cp_dot_mapped_dev::CuVector{Float64}, bank)
                        @cuda threads=1 blocks=1 _dual_cp_zero_dot2_kernel!(dst)
                    end
                    (dev_reduce && !seg) && CUDA.record(r.cp_dot_ready_ev, r.compute_stream)
                end
            end
        end
        if dev_reduce
            _dual_cp_device_sum_to_scalars!(ranks, r -> r.cp.ws.ppe.scalars, 5, 6; bank)
        else
            rhs1 = ranks[1].n_owned == 0 ? (0.0, 0.0) : _dual_cp_finish_dot_readback(ranks[1])
            rhs2 = ranks[2].n_owned == 0 ? (0.0, 0.0) : _dual_cp_finish_dot_readback(ranks[2])
            _dual_cp_write_two_scalars!(ranks, r -> r.cp.ws.ppe.scalars, 5, rhs1[1] + rhs2[1], 6, rhs1[2] + rhs2[2])
        end
    end

    for r_idx in 1:2
        r = ranks[r_idx]
        a = _ppe_args(r, step_pair[r_idx])
        a.n_active <= Int32(0) && continue
        ppe = r.cp.ws.ppe
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                GCP._cp_launch_ppe_fine_init!(ppe, r.gpu.Density, cache_final ? r.sup.InvDensity : nothing,
                    a.n_active, a.proj_step, T, Val(solve_neumann), Val(false))
            end
        end
    end

    function _ppe_global_dot_to_scalar!(get_a, get_b, sc_idx::Int; scale_rho::Bool = false)
        bank = _dual_cp_next_bank!(ranks)
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    (dev_reduce && !seg) && CUDA.wait(r.cp_dot_free_ev, r.compute_stream)
                    if r.n_owned > 0
                        if r.cp_dot_mapped_dev !== nothing && r.n_owned <= _DUAL_CP_DIRECT_REDUCE_MAX
                            dst = _dual_cp_mapped_slot(r.cp_dot_mapped_dev::CuVector{Float64}, bank)
                            @cuda threads=256 blocks=1 _dual_cp_dot_ppe_kernel!(
                                dst, get_a(r), get_b(r), r.cp.ws.ppe.active,
                                r.owned_indices, Int32(r.n_owned), scale_rho ? r.gpu.Density : nothing, Val(true))
                        else
                            fill!(r.cp_dot_dev, 0.0)
                            blocks = min(256, cld(r.n_owned, 256))
                            @cuda threads=256 blocks=blocks _dual_cp_dot_ppe_kernel!(
                                r.cp_dot_dev, get_a(r), get_b(r), r.cp.ws.ppe.active, r.owned_indices, Int32(r.n_owned),
                                scale_rho ? r.gpu.Density : nothing, Val(false))
                            if r.cp_dot_mapped_dev !== nothing
                                dst = _dual_cp_mapped_slot(r.cp_dot_mapped_dev::CuVector{Float64}, bank)
                                @cuda threads=1 blocks=1 _dual_cp_copy_dot2_kernel!(dst, r.cp_dot_dev)
                            else
                                _dual_cp_enqueue_dot_readback!(r)
                            end
                        end
                    elseif dev_reduce
                        dst = _dual_cp_mapped_slot(r.cp_dot_mapped_dev::CuVector{Float64}, bank)
                        @cuda threads=1 blocks=1 _dual_cp_zero_dot2_kernel!(dst)
                    end
                    (dev_reduce && !seg) && CUDA.record(r.cp_dot_ready_ev, r.compute_stream)
                end
            end
        end
        if dev_reduce
            _dual_cp_device_sum_to_scalars!(ranks, r -> r.cp.ws.ppe.scalars, sc_idx; bank)
        else
            v1 = ranks[1].n_owned == 0 ? 0.0 : _dual_cp_finish_dot_readback(ranks[1])[1]
            v2 = ranks[2].n_owned == 0 ? 0.0 : _dual_cp_finish_dot_readback(ranks[2])[1]
            _dual_cp_write_scalar!(ranks, r -> r.cp.ws.ppe.scalars, sc_idx, v1 + v2)
        end
        return nothing
    end

    # ppe.p stores inv_rho * p_unscaled so SpMV avoids an inner-loop division; unscale by Density here.
    _ppe_global_dot_to_scalar!(r -> r.cp.ws.ppe.r, r -> r.cp.ws.ppe.p, 1; scale_rho = true)

    # 3. Distributed Jacobi-PCG sweeps on scalar dp
    fine_iters = cfg.pressure_projection_iterations
    for k in 1:fine_iters
        cur = Int32((k - 1) & 1)
        nxt = Int32(k & 1)
        _exchange_halo_scalar!(ranks, r -> r.cp.ws.ppe.p, transfer_mode, telemetry; steps = step_pair, record_telemetry)
        for r_idx in 1:2
            r = ranks[r_idx]
            a = _ppe_args(r, step_pair[r_idx])
            a.n_active <= Int32(0) && continue
            ppe = r.cp.ws.ppe
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    GCP._cp_launch_ppe_spmv!(ppe, r.gpu.Position, r.gpu.Density, cache_final ? r.sup.InvDensity : nothing, r.gpu.Type,
                        r.cl.CellStart, r.gpu.CellID, kernel_grid(r.cl), r.cl.cell_overflow, SimKernel,
                        m₀, a.n_active, cur, nxt, a.proj_step, a.per, a.part_val, a.sc)
                end
            end
        end
        _ppe_global_dot_to_scalar!(r -> r.cp.ws.ppe.p, r -> r.cp.ws.ppe.Ap, Int(3 + cur); scale_rho = true)
        for r_idx in 1:2
            r = ranks[r_idx]
            a = _ppe_args(r, step_pair[r_idx])
            a.n_active <= Int32(0) && continue
            ppe = r.cp.ws.ppe
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    GCP._cp_launch_ppe_update!(ppe, r.gpu.Density, cache_final ? r.sup.InvDensity : nothing,
                        a.n_active, cur, nxt, a.proj_step, T, Val(k == fine_iters), Val(false))
                end
            end
        end
        if k < fine_iters
            _ppe_global_dot_to_scalar!(r -> r.cp.ws.ppe.r, r -> r.cp.ws.ppe.Ap, Int(1 + nxt))
            for r_idx in 1:2
                r = ranks[r_idx]
                a = _ppe_args(r, step_pair[r_idx])
                a.n_active <= Int32(0) && continue
                ppe = r.cp.ws.ppe
                CUDA.device!(r.dev) do
                    CUDA.stream!(r.compute_stream) do
                        GCP._cp_launch_ppe_p_update!(ppe, r.gpu.Density, cache_final ? r.sup.InvDensity : nothing,
                            a.n_active, cur, nxt, a.proj_step, T)
                    end
                end
            end
        end
    end

    # 4. Global pure-Neumann volume-neutral mean + halo dp exchange + velocity/density update!
    if pure_neumann
        bank = _dual_cp_next_bank!(ranks)
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    (dev_reduce && !seg) && CUDA.wait(r.cp_dot_free_ev, r.compute_stream)
                    if r.n_owned > 0
                        if r.cp_dot_mapped_dev !== nothing && r.n_owned <= _DUAL_CP_DIRECT_REDUCE_MAX
                            dst = _dual_cp_mapped_slot(r.cp_dot_mapped_dev::CuVector{Float64}, bank)
                            @cuda threads=256 blocks=1 _dual_cp_ppe_mean_owned_kernel!(
                                dst, r.cp.ws.ppe.dp, r.gpu.Density,
                                cache_final ? r.sup.InvDensity : nothing, r.cp.ws.ppe.active,
                                r.owned_indices, Int32(r.n_owned), Val(true))
                        else
                            fill!(r.cp_dot_dev, 0.0)
                            blocks = min(256, cld(r.n_owned, 256))
                            @cuda threads=256 blocks=blocks _dual_cp_ppe_mean_owned_kernel!(
                                r.cp_dot_dev, r.cp.ws.ppe.dp, r.gpu.Density,
                                cache_final ? r.sup.InvDensity : nothing, r.cp.ws.ppe.active,
                                r.owned_indices, Int32(r.n_owned), Val(false))
                            if r.cp_dot_mapped_dev !== nothing
                                dst = _dual_cp_mapped_slot(r.cp_dot_mapped_dev::CuVector{Float64}, bank)
                                @cuda threads=1 blocks=1 _dual_cp_copy_dot2_kernel!(dst, r.cp_dot_dev)
                            else
                                _dual_cp_enqueue_dot_readback!(r)
                            end
                        end
                    elseif dev_reduce
                        dst = _dual_cp_mapped_slot(r.cp_dot_mapped_dev::CuVector{Float64}, bank)
                        @cuda threads=1 blocks=1 _dual_cp_zero_dot2_kernel!(dst)
                    end
                    (dev_reduce && !seg) && CUDA.record(r.cp_dot_ready_ev, r.compute_stream)
                end
            end
        end
        if dev_reduce
            _dual_cp_device_sum_to_scalars!(ranks, r -> r.cp.ws.ppe.scalars, 7, 8; bank)
        else
            m1 = ranks[1].n_owned == 0 ? (0.0, 0.0) : _dual_cp_finish_dot_readback(ranks[1])
            m2 = ranks[2].n_owned == 0 ? (0.0, 0.0) : _dual_cp_finish_dot_readback(ranks[2])
            _dual_cp_write_two_scalars!(ranks, r -> r.cp.ws.ppe.scalars, 7, m1[1] + m2[1], 8, m1[2] + m2[2])
        end
    end

    _exchange_halo_scalar!(ranks, r -> r.cp.ws.ppe.dp, transfer_mode, telemetry; steps = step_pair, record_telemetry)
    for r_idx in 1:2
        r = ranks[r_idx]
        a = _ppe_args(r, step_pair[r_idx])
        a.n_active <= Int32(0) && continue
        ppe = r.cp.ws.ppe
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                inv_d = cache_final ? r.sup.InvDensity : nothing
                press = cache_final ? r.sup.Pressure : nothing
                vr = accepted_vel_rho(r.gpu)
                GCP._cp_launch_ppe_apply!(r.gpu.Velocity, ppe, r.gpu.Position, r.gpu.Density, inv_d, r.gpu.Type,
                    r.cl.CellStart, a.wcs, r.gpu.CellID, r.sup.boundary_data, kernel_grid(r.cl), r.cl.cell_overflow, SimKernel,
                    m₀, c₀, ρ₀, omega, tau_fixed, dt_scale, zero(T), a.n_active, a.proj_step, a.per,
                    a.part_val, Val(pure_neumann), a.sc, consistent_wall)
                GCP._cp_launch_ppe_commit_density!(r.gpu.Density, inv_d, press, vr, r.gpu.Velocity, ppe,
                    c₀, ρ₀, ρ₀⁻¹, p_bg, a.n_active, a.proj_step)
            end
        end
    end
    return nothing
end

#---------------------------------------------------------------
# Timestep Diagnostics CSV & Floating Body CSV Logging
#---------------------------------------------------------------

function dual_timestep_diag_owned_kernel!(out::CuDeviceVector{GPUKernels.TimestepLimit{T, I}},
                                          Position, Velocity, Acceleration, PositionHalf,
                                          IDs, owned_indices, h::T, eta2::T, n_owned::Int32) where {T, I}
    tid = threadIdx().x
    idx = (blockIdx().x - Int32(1)) * blockDim().x + tid
    stride = blockDim().x * gridDim().x
    acc = GPUKernels.neutral_limit(T, I)
    @inbounds while idx <= n_owned
        i = owned_indices[idx]
        values = GPUKernels.step_map(i, Position, Velocity, Acceleration, PositionHalf, h, eta2)
        acc = GPUKernels.limit_reduce(acc, GPUKernels.TimestepLimit(values[1], values[2], IDs[i], IDs[i], true))
        idx += stride
    end
    block_acc = block_reduce(acc, GPUKernels.limit_reduce)
    if tid == Int32(1)
        @inbounds out[blockIdx().x] = block_acc
    end
    return nothing
end

function _dual_write_timestep_diagnostic!(io::IO, ranks::Tuple{DualRankState{D, T, TP, I}, DualRankState{D, T, TP, I}},
                                          output_time::Float64, iteration::Int, sim_time::Float64,
                                          dt_done::Float64, SimKernel, SimConstants) where {D, T, TP, I}
    global_lim = GPUKernels.neutral_limit(T, I)
    for r_idx in 1:2
        r = ranks[r_idx]
        r.n_owned == 0 && continue
        lim_r = CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                nb = min(256, cld(r.n_owned, 256))
                buf = CuVector{GPUKernels.TimestepLimit{T, I}}(undef, nb)
                pos_h = predictor_arrays(r.sup, r.gpu)[1]
                @cuda threads=256 blocks=nb dual_timestep_diag_owned_kernel!(
                    buf, r.gpu.Position, r.gpu.Velocity, r.gpu.Acceleration, pos_h,
                    r.gpu.ID, r.owned_indices, T(SimKernel.h), T(SimKernel.η²), Int32(r.n_owned))
                CUDA.synchronize(r.compute_stream)
                foldl(GPUKernels.limit_reduce, Array(buf); init = GPUKernels.neutral_limit(T, I))
            end
        end
        global_lim = GPUKernels.limit_reduce(global_lim, lim_r)
    end
    force_dt = SimConstants.CFL * global_lim.force
    acoustic_dt = SimConstants.CFL * (SimKernel.h / (SimConstants.c₀ + global_lim.visc))
    use_force = force_dt <= acoustic_dt
    min_dt = min(force_dt, acoustic_dt)
    clipped = dt_done < Float64(min_dt) * (1.0 - 1e-6)
    criterion = clipped ? "output" : (use_force ? "force" : "acoustic_viscous")
    pid = (!clipped && global_lim.valid) ? (use_force ? global_lim.force_id : global_lim.visc_id) : ""
    println(io, join((output_time, iteration, sim_time, T(dt_done), criterion, pid, force_dt, acoustic_dt), ","))
    flush(io)
    return nothing
end

function _dual_open_floating_logs(SimMetaData, SimGeometry, floating, ::Val{D}) where {D}
    (floating === nothing || !floating.active) && return (nothing, nothing, Int[])
    markers = Int[g.GroupMarker for g in SimGeometry if g.Type == Floating]
    path_fl = joinpath(SimMetaData.SaveLocation, SimMetaData.SimulationName * "_Floating.csv")
    io_fl = open(path_fl, "w")
    if D == 2
        hasproperty(floating, :mechanics) ?
            println(io_fl, "Time,Body,GroupMarker,Center:0,Center:1,Velocity:0,Velocity:1,Angle,Omega,Force:0,Force:1,Torque,ConstraintForce:0,ConstraintForce:1,ConstraintTorque,GravityForce:0,GravityForce:1") :
            println(io_fl, "Time,Body,GroupMarker,Center:0,Center:1,Velocity:0,Velocity:1,Angle,Omega,Force:0,Force:1,Torque")
    else
        hasproperty(floating, :mechanics) ?
            println(io_fl, "Time,Body,GroupMarker,Center:0,Center:1,Center:2,Velocity:0,Velocity:1,Velocity:2,Orientation:0,Orientation:1,Orientation:2,Orientation:3,Omega:0,Omega:1,Omega:2,Force:0,Force:1,Force:2,Torque:0,Torque:1,Torque:2,ConstraintForce:0,ConstraintForce:1,ConstraintForce:2,ConstraintTorque:0,ConstraintTorque:1,ConstraintTorque:2,GravityForce:0,GravityForce:1,GravityForce:2") :
            println(io_fl, "Time,Body,GroupMarker,Center:0,Center:1,Center:2,Velocity:0,Velocity:1,Velocity:2,Orientation:0,Orientation:1,Orientation:2,Orientation:3,Omega:0,Omega:1,Omega:2,Force:0,Force:1,Force:2,Torque:0,Torque:1,Torque:2")
    end
    io_sp = nothing
    if !isempty(floating.springs)
        path_sp = joinpath(SimMetaData.SaveLocation, SimMetaData.SimulationName * "_Springs.csv")
        io_sp = open(path_sp, "w")
        println(io_sp, D == 2 ?
            "Time,Body,Spring,Anchor:0,Anchor:1,Attachment:0,Attachment:1,Length,Extension,Force:0,Force:1,Torque" :
            "Time,Body,Spring,Anchor:0,Anchor:1,Anchor:2,Attachment:0,Attachment:1,Attachment:2,Length,Extension,Force:0,Force:1,Force:2,Torque:0,Torque:1,Torque:2")
    end
    return (io_fl, io_sp, markers)
end

function _dual_log_floating_state!(io_fl, io_sp, markers::Vector{Int}, floating, t::Float64, ::Val{D}) where {D}
    io_fl === nothing && return nothing
    s = floating_state(floating)
    has_mech = hasproperty(s, :constraint_force)
    for b in eachindex(markers)
        if D == 2
            cols = Any[t, b, markers[b], s.center[b][1], s.center[b][2],
                       s.velocity[b][1], s.velocity[b][2], s.angle[b], s.omega[b],
                       s.load_force[b][1], s.load_force[b][2], s.load_torque[b]]
            if has_mech
                append!(cols, (s.constraint_force[b][1], s.constraint_force[b][2], s.constraint_torque[b],
                               s.gravity_force[b][1], s.gravity_force[b][2]))
            end
        else
            cols = Any[t, b, markers[b],
                       s.center[b][1], s.center[b][2], s.center[b][3],
                       s.velocity[b][1], s.velocity[b][2], s.velocity[b][3],
                       s.orientation[b][1], s.orientation[b][2], s.orientation[b][3], s.orientation[b][4],
                       s.omega[b][1], s.omega[b][2], s.omega[b][3],
                       s.load_force[b][1], s.load_force[b][2], s.load_force[b][3],
                       s.load_torque[b][1], s.load_torque[b][2], s.load_torque[b][3]]
            if has_mech
                append!(cols, (s.constraint_force[b][1], s.constraint_force[b][2], s.constraint_force[b][3],
                               s.constraint_torque[b][1], s.constraint_torque[b][2], s.constraint_torque[b][3],
                               s.gravity_force[b][1], s.gravity_force[b][2], s.gravity_force[b][3]))
            end
        end
        println(io_fl, join(cols, ","))
    end
    flush(io_fl)
    if io_sp !== nothing
        for sp in floating_spring_state(floating)
            if D == 2
                println(io_sp, join((t, sp.body, sp.spring, sp.anchor[1], sp.anchor[2],
                    sp.attachment[1], sp.attachment[2], sp.length, sp.extension,
                    sp.force[1], sp.force[2], sp.torque), ","))
            else
                println(io_sp, join((t, sp.body, sp.spring, sp.anchor[1], sp.anchor[2], sp.anchor[3],
                    sp.attachment[1], sp.attachment[2], sp.attachment[3], sp.length, sp.extension,
                    sp.force[1], sp.force[2], sp.force[3], sp.torque[1], sp.torque[2], sp.torque[3]), ","))
            end
        end
        flush(io_sp)
    end
    return s
end

# Helper to resolve the active output clip deadline when SimOutputClipTimes is provided
function _dual_clip_deadline(SimMetaData, SimOutputClipTimes, t_out::Float64, sim_time::Float64)
    if SimOutputClipTimes === nothing
        return (SimMetaData.GPUClipTimeStepToOutput, t_out)
    end
    for tc in SimOutputClipTimes
        if tc > sim_time + 1e-15 * max(1.0, abs(tc))
            return (true, Float64(tc))
        end
    end
    return (true, Float64(SimMetaData.SimulationTime))
end

# Synchronous SimDensityObserver bridge on stitched host/device state
function _dual_observe_density!(observer, stage::Symbol, ranks::Tuple{DualRankState, DualRankState},
                                SimParticles, origin, step)
    observer === nothing && return nothing
    _dual_gather_owned_to_host!(SimParticles, ranks, (:Velocity, :Density, :Acceleration, :ID, :Type, :GroupMarker), origin)
    ctx_stub = (; gpu = SimParticles, sup = (; dρdtI = zeros(eltype(SimParticles.Density), length(SimParticles))),
                  ranks)
    observer(stage, ctx_stub, step)
    return nothing
end

#---------------------------------------------------------------
# 3D PeriodicBox local self-image replication on non-split axes
#---------------------------------------------------------------

function _dual_build_3d_box_images(owned_recs::AbstractVector{RecT}, halo_recs::AbstractVector{RecT},
                                   n_own::Int, n_hal::Int, box::PeriodicBox{3},
                                   axes2::NTuple{2, Int}, reach_dist::Float64) where {RecT}
    a1, a2 = axes2
    lo1, hi1 = Float64(box.lower[a1]), Float64(box.upper[a1])
    lo2, hi2 = Float64(box.lower[a2]), Float64(box.upper[a2])
    L1, L2 = hi1 - lo1, hi2 - lo2
    TP = eltype(fieldtype(RecT, :pos))
    own_h = n_own > 0 ? Array(view(owned_recs, 1:n_own)) : RecT[]
    hal_h = n_hal > 0 ? Array(view(halo_recs, 1:n_hal)) : RecT[]
    img_recs = RecT[]
    img_pre_src = Int32[]
    img_shifts = SVector{3, TP}[]
    n_base = n_own + n_hal
    @inbounds for pre_idx in 1:n_base
        rec = pre_idx <= n_own ? own_h[pre_idx] : hal_h[pre_idx - n_own]
        rec.ptype == Frozen && continue
        x1 = Float64(rec.pos[a1])
        x2 = Float64(rec.pos[a2])
        s1 = x1 <= lo1 + reach_dist ? L1 : (x1 >= hi1 - reach_dist ? -L1 : 0.0)
        s2 = x2 <= lo2 + reach_dist ? L2 : (x2 >= hi2 - reach_dist ? -L2 : 0.0)
        (s1 == 0.0 && s2 == 0.0) && continue
        for (d1, d2) in ((s1, 0.0), (0.0, s2), (s1, s2))
            (d1 == 0.0 && d2 == 0.0) && continue
            sh = zero(SVector{3, TP})
            sh = setindex(sh, TP(d1), a1)
            sh = setindex(sh, TP(d2), a2)
            gp_s = rec.ghost_point === nothing ? nothing :
                (iszero(rec.ghost_point) ? rec.ghost_point : rec.ghost_point + sh)
            rec_s = RecT(rec.pos + sh, rec.vel, rec.rho, rec.acc, rec.drhodt,
                rec.id, rec.ptype, rec.group, gp_s, rec.ghost_normal, rec.shift_vel,
                rec.motion_ref, rec.psi, rec.cp_carry)
            push!(img_recs, rec_s)
            push!(img_pre_src, Int32(pre_idx))
            push!(img_shifts, sh)
        end
    end
    return img_recs, img_pre_src, img_shifts
end

function _dual_inv_perm_kernel!(inv_perm, perm, n::Int32)
    s = thread_index()
    s > n && return nothing
    @inbounds inv_perm[perm[s]] = s
    return nothing
end

function _dual_map_box_imgs_kernel!(dst_src, dst_idx, pre_src, inv_perm, n_base::Int32, n_img::Int32)
    k = thread_index()
    k > n_img && return nothing
    @inbounds begin
        dst_src[k] = inv_perm[pre_src[k]]
        dst_idx[k] = inv_perm[n_base + k]
    end
    return nothing
end

function _dual_refresh_box_state_kernel!(Position, Velocity, Density, vel_rho,
                                         PosCells, InvDensity, Pressure, ParticleType,
                                         CellID, gridarg, H, cell_overflow, ov_slot::Int32,
                                         SimConstants, boundary_mode,
                                         img_src, img_dst, img_shift, n_img::Int32, step = nothing)
    _dual_step_active(step) || return nothing
    k = thread_index()
    T = eltype(Density)
    ov = zero(T)
    if k <= n_img
        (; c₀, ρ₀, BackgroundPressure) = SimConstants
        ρ₀⁻¹ = inv(ρ₀)
        canonical_vr = is_canonical_vel_rho(vel_rho, Velocity, Density)
        @inbounds begin
            s = img_src[k]
            d = img_dst[k]
            x = load_vec(Position, s) + img_shift[k]
            v, ρ = if vel_rho !== nothing
                vr = load_vel_rho(vel_rho, s)
                vr.vel, vr.rho
            else
                load_vec(Velocity, s), Density[s]
            end
            store_vec!(Position, d, x)
            if canonical_vr
                store_vel_rho_state!(vel_rho, d, v, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            else
                store_vec!(Velocity, d, v)
                Density[d] = ρ
                store_vel_rho_state!(vel_rho, d, v, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            end
            store_inverse_density!(InvDensity, d, ρ)
            if Pressure !== nothing
                store_pressure!(Pressure, d, particle_pressure(ρ, ParticleType[d], c₀, ρ₀, boundary_mode, ρ₀⁻¹, BackgroundPressure))
            end
            ov = store_pos_cell_overflow!(PosCells, cell_overflow, d, x, CellID, gridarg, H, ov_slot)
        end
    end
    block_update_cell_overflow!(cell_overflow, ov, ov_slot)
    return nothing
end

function _dual_refresh_box_field_kernel!(arr, img_src, img_dst, n_img::Int32, step)
    _dual_step_active(step) || return nothing
    k = thread_index()
    k > n_img && return nothing
    @inbounds arr[img_dst[k]] = arr[img_src[k]]
    return nothing
end

function _dual_refresh_box_images_state!(ranks::Tuple{DualRankState, DualRankState},
                                         half::Bool, SimKernel, SimConstants, boundary_mode;
                                         use_cell_overflow::Bool = false, steps = (nothing, nothing))
    ov_slot = Int32(half ? 2 : 1)
    for r_idx in 1:2
        r = ranks[r_idx]
        r.n_box_imgs == 0 && continue
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                pos, vel, rho, vr, pc, inv_d, p_c = if half
                    ph, vh = predictor_arrays(r.sup, r.gpu)
                    (ph, vh, predictor_density(r.sup, r.gpu), predictor_vel_rho(r.sup, r.gpu),
                     r.sup.PosCellsₙ⁺, r.sup.InvDensityₙ⁺, r.sup.Pressureₙ⁺)
                else
                    (r.gpu.Position, r.gpu.Velocity, r.gpu.Density, accepted_vel_rho(r.gpu),
                     r.sup.PosCells, r.sup.InvDensity, r.sup.Pressure)
                end
                @cuda threads=256 blocks=cld(r.n_box_imgs, 256) _dual_refresh_box_state_kernel!(
                    pos, vel, rho, vr, pc, inv_d, p_c, r.gpu.Type,
                    r.gpu.CellID, kernel_grid(r.cl), SimKernel.H,
                    use_cell_overflow ? r.cl.cell_overflow : nothing, ov_slot,
                    SimConstants, boundary_mode,
                    r.box_img_src, r.box_img_dst, r.box_img_shift, Int32(r.n_box_imgs), steps[r_idx])
            end
        end
    end
    return nothing
end

function _dual_refresh_box_images_field!(ranks::Tuple{DualRankState, DualRankState},
                                         get_arr; steps = (nothing, nothing))
    for r_idx in 1:2
        r = ranks[r_idx]
        r.n_box_imgs == 0 && continue
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                @cuda threads=256 blocks=cld(r.n_box_imgs, 256) _dual_refresh_box_field_kernel!(
                    get_arr(r), r.box_img_src, r.box_img_dst, Int32(r.n_box_imgs), steps[r_idx])
            end
        end
    end
    return nothing
end

