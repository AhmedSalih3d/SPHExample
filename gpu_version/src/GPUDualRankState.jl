# Included in GPUDualDevice.jl

#---------------------------------------------------------------
# Per-rank device state & backing pool
#---------------------------------------------------------------

mutable struct DualRankBacking{D, T, TP, I <: Integer, G <: Unsigned}
    capacity::Int
    ghost_capacity::Int
    # Double-buffered persistent particle arrays (a = primary, b = scratch)
    pos_a::CuVector{SVector{D, TP}}; pos_b::CuVector{SVector{D, TP}}
    pos4_a::Union{Nothing, CuVector{Pos4{D, TP}}}; pos4_b::Union{Nothing, CuVector{Pos4{D, TP}}}
    vel_a::CuVector{SVector{D, T}}; vel_b::CuVector{SVector{D, T}}
    rho_a::CuVector{T}; rho_b::CuVector{T}
    vr_a::Any; vr_b::Any
    id_a::CuVector{I}; id_b::CuVector{I}
    type_a::CuVector{ParticleType}; type_b::CuVector{ParticleType}
    grp_a::CuVector{G}; grp_b::CuVector{G}
    acc_a::CuVector{SVector{D, T}}; acc_b::CuVector{SVector{D, T}}
    cid::CuVector{Int32}
    bslot_a::Union{Nothing, CuVector{Int32}}; bslot_b::Union{Nothing, CuVector{Int32}}
    gp::CuVector{SVector{D, TP}}; gn::CuVector{SVector{D, T}}
    ghost_idx::CuVector{Int32}
    kern::CuVector{T}; kgrad::CuVector{SVector{D, T}}
    # Support arrays
    drhodt::CuVector{T}
    pos_half::CuVector{SVector{D, TP}}
    pos4_half::Union{Nothing, CuVector{Pos4{D, TP}}}
    vel_half::CuVector{SVector{D, T}}
    rho_half::CuVector{T}
    vr_half::Any
    pos_cells::Union{Nothing, CuVector{PosCell{D, T}}}
    pos_cells_half::Union{Nothing, CuVector{PosCell{D, T}}}
    grad_c::CuVector{SVector{D, T}}
    div_r::CuVector{T}
    inv_rho::Union{Nothing, CuVector{T}}
    inv_rho_half::Union{Nothing, CuVector{T}}
    pressure::Union{Nothing, CuVector{T}}
    pressure_half::Union{Nothing, CuVector{T}}
    shift_vel::Union{Nothing, CuVector{SVector{D, T}}}
    shift_vel_half::Union{Nothing, CuVector{SVector{D, T}}}
    density_grad::Union{Nothing, CuVector{SVector{D, T}}}
    # UpdatedMDBC / SalihBC boundary_data backing
    bd_active::Union{Nothing, CuVector{Bool}}
    bd_vel::Union{Nothing, CuVector{SVector{D, T}}}
    bd_tvel::Union{Nothing, CuVector{SVector{D, T}}}
    bd_contact::Union{Nothing, CuVector{SVector{D, T}}}
    bd_normals::Union{Nothing, CuVector{SVector{D, T}}}
    fluid_normals::Union{Nothing, CuVector{SVector{D, T}}}
    # Optional physics backing (nothing when unused -> 0 B)
    fs_mask_1::Union{Nothing, CuVector{UInt8}}
    fs_mask_2::Union{Nothing, CuVector{UInt8}}
    ref_pos_a::Union{Nothing, CuVector{DualMotionRef{D}}}
    ref_pos_b::Union{Nothing, CuVector{DualMotionRef{D}}}
    psi_a::Union{Nothing, CuVector{T}}
    psi_b::Union{Nothing, CuVector{T}}
    psi_half::Union{Nothing, CuVector{T}}
    psi_deriv::Union{Nothing, CuVector{T}}
    rk4_pos_sum::Union{Nothing, CuVector{SVector{D, T}}}
    rk4_vel_sum::Union{Nothing, CuVector{SVector{D, T}}}
    rk4_rho_sum::Union{Nothing, CuVector{T}}
    rk4_psi_sum::Union{Nothing, CuVector{T}}
    slot_tag2::Union{Nothing, CuVector{Int32}}
    # CellListWorkspace per-particle backing
    cl_perm::CuVector{Int32}
    cl_cid_scratch::CuVector{Int32}
    cl_multi::CuVector{Int32}
    # Classification / compaction scratch
    slot_tag::CuVector{Int32}
    is_owned_sorted::CuVector{UInt8}
    flags_owned::CuVector{Int32}
    flags_int_f::CuVector{Int32}
    flags_ifc_f::CuVector{Int32}
    flags_int_w::CuVector{Int32}
    flags_ifc_w::CuVector{Int32}
    scan_tmp::CuVector{Int32}
    owned_idx_back::CuVector{Int32}
    int_f_idx_back::CuVector{Int32}
    ifc_f_idx_back::CuVector{Int32}
    int_w_idx_back::CuVector{Int32}
    ifc_w_idx_back::CuVector{Int32}
end

function _alloc_vr_backing(::Val{D}, ::Type{T}, cap::Int, pack_vr::Bool, pack_vrp::Bool) where {D, T}
    if pack_vrp
        return CuVector{VelRhoP{2, Float32}}(undef, cap)
    elseif pack_vr
        return CuVector{VelRho{D, T}}(undef, cap)
    else
        return nothing
    end
end

function _allocate_rank_backing(::Val{D}, ::Type{T}, ::Type{TP}, ::Type{I}, ::Type{G},
                                cap::Int, gcap::Int;
                                pack_pos4::Bool, pack_vr::Bool, pack_vrp::Bool,
                                use_pos_cells::Bool, use_mdbc::Bool, cloned_boundary::Bool,
                                salih_bc::Bool = false, fluid_wall_normals::Bool = false,
                                no_penetration::Bool, free_slip_contact::Bool, store_kernel::Bool,
                                need_grad_c::Bool, need_div_r::Bool,
                                cache_fields::Bool, consistent_shift::Bool,
                                antuono::Bool, deterministic::Bool,
                                has_rotation::Bool = false, has_cleaning::Bool = false,
                                has_cp::Bool = false, has_rk4::Bool = false,
                                split_periodic::Bool = false) where {D, T, TP, I, G}
    cap = max(cap, 64)
    gcap = use_mdbc ? max(gcap, 32) : 0
    pos_a = pack_pos4 ? CuVector{SVector{D, TP}}(undef, 0) : CuVector{SVector{D, TP}}(undef, cap)
    pos_b = pack_pos4 ? CuVector{SVector{D, TP}}(undef, 0) : CuVector{SVector{D, TP}}(undef, cap)
    pos4_a = pack_pos4 ? CuVector{Pos4{D, TP}}(undef, cap) : nothing
    pos4_b = pack_pos4 ? CuVector{Pos4{D, TP}}(undef, cap) : nothing
    vr_a = _alloc_vr_backing(Val(D), T, cap, pack_vr, pack_vrp)
    vr_b = _alloc_vr_backing(Val(D), T, cap, pack_vr, pack_vrp)
    use_packed_vr = vr_a !== nothing
    vel_a = use_packed_vr ? CuVector{SVector{D, T}}(undef, 0) : CuVector{SVector{D, T}}(undef, cap)
    vel_b = use_packed_vr ? CuVector{SVector{D, T}}(undef, 0) : CuVector{SVector{D, T}}(undef, cap)
    rho_a = use_packed_vr ? CuVector{T}(undef, 0) : CuVector{T}(undef, cap)
    rho_b = use_packed_vr ? CuVector{T}(undef, 0) : CuVector{T}(undef, cap)

    pos_half = pack_pos4 ? CuVector{SVector{D, TP}}(undef, 0) : CuVector{SVector{D, TP}}(undef, cap)
    pos4_half = pack_pos4 ? CuVector{Pos4{D, TP}}(undef, cap) : nothing
    vr_half = _alloc_vr_backing(Val(D), T, cap, pack_vr, pack_vrp)
    vel_half = use_packed_vr ? CuVector{SVector{D, T}}(undef, 0) : CuVector{SVector{D, T}}(undef, cap)
    rho_half = use_packed_vr ? CuVector{T}(undef, 0) : CuVector{T}(undef, cap)

    return DualRankBacking{D, T, TP, I, G}(
        cap, gcap,
        pos_a, pos_b, pos4_a, pos4_b, vel_a, vel_b, rho_a, rho_b, vr_a, vr_b,
        CuVector{I}(undef, cap), CuVector{I}(undef, cap),
        CuVector{ParticleType}(undef, cap), CuVector{ParticleType}(undef, cap),
        CuVector{G}(undef, cap), CuVector{G}(undef, cap),
        CuVector{SVector{D, T}}(undef, cap), CuVector{SVector{D, T}}(undef, cap),
        CuVector{Int32}(undef, cap),
        use_mdbc ? CuVector{Int32}(undef, cap) : nothing,
        use_mdbc ? CuVector{Int32}(undef, cap) : nothing,
        CuVector{SVector{D, TP}}(undef, (use_mdbc && !salih_bc) ? gcap : 0),
        CuVector{SVector{D, T}}(undef, (use_mdbc && !salih_bc) ? gcap : 0),
        CuVector{Int32}(undef, gcap),
        CuVector{T}(undef, store_kernel ? cap : 0),
        CuVector{SVector{D, T}}(undef, store_kernel ? cap : 0),
        CuVector{T}(undef, cap),
        pos_half, pos4_half, vel_half, rho_half, vr_half,
        use_pos_cells ? CuVector{PosCell{D, T}}(undef, cap) : nothing,
        use_pos_cells ? CuVector{PosCell{D, T}}(undef, cap) : nothing,
        CuVector{SVector{D, T}}(undef, need_grad_c ? cap : 0),
        CuVector{T}(undef, need_div_r ? cap : 0),
        cache_fields ? CuVector{T}(undef, cap) : nothing,
        cache_fields ? CuVector{T}(undef, cap) : nothing,
        cache_fields ? CuVector{T}(undef, cap) : nothing,
        cache_fields ? CuVector{T}(undef, cap) : nothing,
        consistent_shift ? CUDA.zeros(SVector{D, T}, cap) : nothing,
        consistent_shift ? CUDA.zeros(SVector{D, T}, cap) : nothing,
        antuono ? CUDA.zeros(SVector{D, T}, cap) : nothing,
        cloned_boundary ? CUDA.ones(Bool, gcap) : nothing,
        cloned_boundary ? CUDA.zeros(SVector{D, T}, gcap) : nothing,
        cloned_boundary ? CUDA.zeros(SVector{D, T}, gcap) : nothing,
        (cloned_boundary && (no_penetration || free_slip_contact)) ? CUDA.zeros(SVector{D, T}, gcap) : nothing,
        salih_bc ? CUDA.zeros(SVector{D, T}, gcap) : nothing,
        fluid_wall_normals ? CUDA.zeros(SVector{D, T}, cap) : nothing,
        has_cp ? CUDA.zeros(UInt8, cap) : nothing,
        has_cp ? CUDA.zeros(UInt8, cap) : nothing,
        has_rotation ? CuVector{DualMotionRef{D}}(undef, cap) : nothing,
        has_rotation ? CuVector{DualMotionRef{D}}(undef, cap) : nothing,
        has_cleaning ? CUDA.zeros(T, cap) : nothing,
        has_cleaning ? CUDA.zeros(T, cap) : nothing,
        has_cleaning ? CUDA.zeros(T, cap) : nothing,
        has_cleaning ? CUDA.zeros(T, cap) : nothing,
        has_rk4 ? CUDA.zeros(SVector{D, T}, cap) : nothing,
        has_rk4 ? CUDA.zeros(SVector{D, T}, cap) : nothing,
        has_rk4 ? CUDA.zeros(T, cap) : nothing,
        (has_rk4 && has_cleaning) ? CUDA.zeros(T, cap) : nothing,
        split_periodic ? CuVector{Int32}(undef, cap) : nothing,
        CuVector{Int32}(undef, cap),
        CuVector{Int32}(undef, cap),
        CuVector{Int32}(undef, deterministic ? max(1, cld(cap, 2)) : 0),
        CuVector{Int32}(undef, cap),
        CuVector{UInt8}(undef, cap),
        CuVector{Int32}(undef, cap),
        CuVector{Int32}(undef, cap),
        CuVector{Int32}(undef, cap),
        CuVector{Int32}(undef, cap),
        CuVector{Int32}(undef, cap),
        CuVector{Int32}(undef, cap),
        CuVector{Int32}(undef, cap),
        CuVector{Int32}(undef, cap),
        CuVector{Int32}(undef, cap),
        CuVector{Int32}(undef, cap),
        CuVector{Int32}(undef, cap),
    )
end

function _backing_device_bytes(b::DualRankBacking)
    bytes = 0
    for f in fieldnames(typeof(b))
        v = getfield(b, f)
        if v isa CuArray
            bytes += sizeof(v)
        end
    end
    return bytes
end

mutable struct DualStepGraphs
    g_motion::Union{Nothing, CUDA.CuGraphExec}
    g_pack1::Union{Nothing, CUDA.CuGraphExec}
    g_unpack1::Union{Nothing, CUDA.CuGraphExec}
    g_mdbc1_send::Union{Nothing, CUDA.CuGraphExec}
    g_mdbc1_recv::Union{Nothing, CUDA.CuGraphExec}
    g_int1::Union{Nothing, CUDA.CuGraphExec}
    g_s1_compute::Union{Nothing, CUDA.CuGraphExec}
    g_pack2::Union{Nothing, CUDA.CuGraphExec}
    g_unpack2::Union{Nothing, CUDA.CuGraphExec}
    g_mdbc2_send::Union{Nothing, CUDA.CuGraphExec}
    g_mdbc2_recv::Union{Nothing, CUDA.CuGraphExec}
    g_int2::Union{Nothing, CUDA.CuGraphExec}
    g_s2_compute_stats_send::CUDA.CuGraphExec
    g_s2_compute_local::Union{Nothing, CUDA.CuGraphExec}
    g_finish::CUDA.CuGraphExec
end

function _count_captured_graphs(g::Union{Nothing, DualStepGraphs})
    g === nothing && return 0
    c = 0
    for f in fieldnames(DualStepGraphs)
        getfield(g, f) === nothing || (c += 1)
    end
    return c
end

mutable struct DualRankState{D, T, TP, I <: Integer, G <: Unsigned, R, B}
    rank::Int
    dev::CuDevice
    ctx::CuContext
    compute_stream::CuStream
    copy_stream::CuStream
    # Events (created in this rank's context, except host_buf_free_ev/stats_free_ev which are in peer's context!)
    pack_ready_ev::CuEvent
    send_done_ev::CuEvent
    halo_ready_ev::CuEvent
    unpack_done_ev::CuEvent
    stats_ready_ev::CuEvent
    stats_sent_ev::CuEvent
    host_buf_free_ev::CuEvent
    stats_free_ev::CuEvent
    chunk_send_ev::NTuple{4, CuEvent}
    # Backing storage + active views
    backing::DualRankBacking{D, T, TP, I, G}
    gpu::Any
    sup::Any
    cl::CellListWorkspace{D, TP}
    red::ReductionWorkspace{SVector{3, T}}
    pair_signal::Union{Nothing, CuVector{T}}
    motion::Any
    external_forces::Any
    damping::Any
    # Extended physics handles (nothing when unused)
    rotation::Any
    ref_pos::Union{Nothing, CuVector{DualMotionRef{D}}}
    floating::Any
    floating_force_peer::Union{Nothing, CuVector{T}}
    floating_force_host::PortableHostBuffer{T}
    cleaning::Any
    cleaning_model::Any
    cp::Any
    cp_cfg::Any
    cp_dot_dev::CuVector{Float64}
    cp_dot_mapped::MappedHostStats{Float64}
    cp_dot_mapped_dev::Union{Nothing, CuVector{Float64}}
    cp_dot_mapped_peer_dev::Union{Nothing, CuVector{Float64}}
    cp_dot_ready_ev::CuEvent
    cp_dot_free_ev::CuEvent
    cp_dot_host::PortableHostBuffer{Float64}
    open_boundary::Any
    rk4_pos_sum::Union{Nothing, CuVector{SVector{D, T}}}
    rk4_vel_sum::Union{Nothing, CuVector{SVector{D, T}}}
    rk4_rho_sum::Union{Nothing, CuVector{T}}
    rk4_psi_sum::Union{Nothing, CuVector{T}}
    rk4_floating::Any
    dual_symp::Any
    local_periodicity::Any
    send_shifts::CuVector{SVector{D, TP}}
    send_tags2::CuVector{Int32}
    send_scalar_buf::CuVector{T}
    recv_scalar_buf::CuVector{T}
    host_scalar_stage::PortableHostBuffer{T}
    send_u8_buf::CuVector{UInt8}
    recv_u8_buf::CuVector{UInt8}
    host_u8_stage::PortableHostBuffer{UInt8}
    send_gen_buf::CuVector{UInt8}
    recv_gen_buf::CuVector{UInt8}
    host_gen_stage::PortableHostBuffer{UInt8}
    small_counts_host::PortableHostBuffer{Int32}
    open_emitted_prev::Int
    cp_halo_rebuild::Int
    box_img_src::CuVector{Int32}
    box_img_dst::CuVector{Int32}
    box_img_shift::CuVector{SVector{D, TP}}
    n_box_imgs::Int
    frozen_total::Int
    # Device-resident step state & fusion/graph buffers
    step_state::StepState{T}
    cum_d4_dev::CuVector{Float64}
    next_dt_dev::CuVector{Float64}
    peer_stats_dev::CuVector{T}
    host_stats_exchange::PortableHostBuffer{T}
    mapped_stats::MappedHostStats{T}
    mapped_stats_local_dev::Union{Nothing, CuVector{T}}
    mapped_stats_peer_dev::Union{Nothing, CuVector{T}}
    stats_accum_dev::CuVector{T}
    window_steps_dev::CuVector{Int32}
    use_zero_copy_stats::Bool
    fused_partials::CuVector{SVector{4, T}}
    n_int_corr_blocks::Int
    n_ifc_corr_blocks::Int
    graphs::Union{Nothing, DualStepGraphs}
    cp_step_graph::Union{Nothing, CUDA.CuGraphExec}
    cp_seg_graph::Any
    cp_seg_recorder::Any
    cp_dot_bank::Int
    capturing_cp_graph::Bool
    graphs_dirty::Bool
    # Custom contiguous zone grid (`YMajorCellGrid` for 3D :y, `SplitXCellGrid` for 2D/3D :x)
    custom_grid_dev::Any
    custom_wall_cell_start::Any
    use_custom_grid::Bool
    # Live particle counts & index lists (views into backing)
    n_owned::Int
    n_halo::Int
    n_total::Int
    n_owned_ghosts::Int
    n_halo_walls::Int
    n_send::Int
    n_recv::Int
    n_send_walls::Int
    n_recv_walls::Int
    n_send_state::Int
    n_recv_state::Int
    owned_indices::CuVector{Int32}
    interior_fluid_indices::CuVector{Int32}
    interface_fluid_indices::CuVector{Int32}
    interior_wall_indices::CuVector{Int32}
    interface_wall_indices::CuVector{Int32}
    # Zero-indirection `ContiguousTargets` when range is contiguous, else `CuVector{Int32}`
    interior_fluid_targets::Any
    interface_fluid_targets::Any
    interior_wall_targets::Any
    interface_wall_targets::Any
    contiguous_interior::Bool
    send_indices::CuVector{Int32}
    recv_indices::CuVector{Int32}
    send_wall_indices::CuVector{Int32}
    recv_wall_indices::CuVector{Int32}
    send_state_indices::CuVector{Int32}
    recv_state_indices::CuVector{Int32}
    # Halo & migration communication buffers
    send_state_buf::CuVector{HaloStateRecord{D, T, TP}}
    recv_state_buf::CuVector{HaloStateRecord{D, T, TP}}
    send_wall_rho::CuVector{T}
    recv_wall_rho::CuVector{T}
    send_bstate_buf::CuVector{B}
    recv_bstate_buf::CuVector{B}
    send_vec_buf::CuVector{SVector{D, T}}
    recv_vec_buf::CuVector{SVector{D, T}}
    owned_stage::CuVector{R}
    mig_send_buf::CuVector{R}
    mig_recv_buf::CuVector{R}
    halo_send_buf::CuVector{R}
    halo_recv_buf::CuVector{R}
    stay_slots::CuVector{Int32}
    mig_slots::CuVector{Int32}
    send_tags::CuVector{Int32}
    wall_flags::CuVector{Int32}
    wall_scan::CuVector{Int32}
    small_counts::CuVector{Int32}
    ghost_reach_bits::CuVector{UInt32}
    halo_cell_ext::CuVector{Int32}
    local_stats_dev::CuVector{T}
    local_stats_host::PortableHostBuffer{T}
    # Portable pinned host staging for :host_staged transfer mode (owned by sender rank)
    host_state_stage::PortableHostBuffer{HaloStateRecord{D, T, TP}}
    host_wall_rho_stage::PortableHostBuffer{T}
    host_bstate_stage::PortableHostBuffer{B}
    host_vec_stage::PortableHostBuffer{SVector{D, T}}
    host_rec_stage::PortableHostBuffer{R}
    # Dynamic rebalancing histogram buffer
    hist_dev::CuVector{Int32}
    # Output gather scratch on device
    out_pos::CuVector{SVector{D, TP}}
    out_vec::CuVector{SVector{D, T}}
    out_scalar::CuVector{T}
    out_id::CuVector{I}
    out_type::CuVector{ParticleType}
    out_grp::CuVector{G}
    out_gp::CuVector{SVector{D, TP}}
    out_gn::CuVector{SVector{D, T}}
    # Peak telemetry
    peak_owned::Int
    peak_halo::Int
    # Opt-in 16-bit halo state compression (GPUQuantizedStorage = true)
    quantized_halo::Bool
    host_state16_stage::PortableHostBuffer{HaloStateRecord16{D, TP}}
end

function _make_support_arrays(::Val{D}, ::Type{T}, ::Type{TP},
                              drhodt, vel_half, pos_half, pos4_half, rho_half,
                              inv_rho, pressure, inv_rho_half, pressure_half,
                              grad_c, div_r, sv, sv_half, dgrad,
                              pc, pc_half, vr_half, bdata, pair_signal;
                              fs_masks = nothing, has_local_periodicity::Bool = false) where {D, T, TP}
    pbounds = has_local_periodicity ? CUDA.zeros(SVector{6, Float64}, 1 + max(1, min(cld(length(drhodt), 256), 256))) : CuVector{SVector{6, Float64}}(undef, 0)
    return GPUSupportArrays{D, T, TP, typeof(drhodt), typeof(pos_half), typeof(pos4_half),
        typeof(vel_half), typeof(rho_half), typeof(pc), typeof(vr_half), typeof(bdata),
        typeof(inv_rho), Nothing, Nothing, typeof(pair_signal), Nothing, Nothing,
        typeof(sv), typeof(sv_half), typeof(dgrad), typeof(fs_masks)}(
        drhodt, vel_half, pos_half, pos4_half, rho_half,
        inv_rho, pressure, inv_rho_half, pressure_half,
        grad_c, div_r, sv, sv_half, dgrad, fs_masks,
        pc, pc_half, nothing, vr_half, bdata, pbounds,
        nothing, nothing, pair_signal, nothing, nothing,
        false, false, false)
end

function _wrap_rank_views!(r::DualRankState{D, T, TP, I, G}, n_total::Int, n_ghosts::Int,
                           origin::SVector{D, Float64};
                           pack_pos4::Bool, pack_vr::Bool, pack_vrp::Bool,
                           use_mdbc::Bool, cloned_boundary::Bool, salih_bc::Bool = false,
                           no_penetration::Bool, free_slip_contact::Bool,
                           store_kernel::Bool, need_grad_c::Bool, need_div_r::Bool,
                           cache_fields::Bool, consistent_shift::Bool, antuono::Bool,
                           deterministic::Bool,
                           has_rotation::Bool = false, has_cleaning::Bool = false,
                           has_cp::Bool = false, has_rk4::Bool = false,
                           has_dual_symp::Bool = false) where {D, T, TP, I, G}
    b = r.backing
    # Primary & scratch particle arrays
    pos4_a = pack_pos4 ? _subcu(b.pos4_a, n_total) : nothing
    pos4_b = pack_pos4 ? _subcu(b.pos4_b, n_total) : nothing
    pos_a = pack_pos4 ? Pos4PosView(pos4_a) : _subcu(b.pos_a, n_total)
    pos_b = pack_pos4 ? Pos4PosView(pos4_b) : _subcu(b.pos_b, n_total)
    vr_a = (pack_vr || pack_vrp) ? _subcu(b.vr_a, n_total) : nothing
    vr_b = (pack_vr || pack_vrp) ? _subcu(b.vr_b, n_total) : nothing
    vel_a = vr_a !== nothing ? VelRhoVelView(vr_a) : _subcu(b.vel_a, n_total)
    vel_b = vr_b !== nothing ? VelRhoVelView(vr_b) : _subcu(b.vel_b, n_total)
    rho_a = vr_a !== nothing ? VelRhoRhoView(vr_a) : _subcu(b.rho_a, n_total)
    rho_b = vr_b !== nothing ? VelRhoRhoView(vr_b) : _subcu(b.rho_b, n_total)
    id_a = _subcu(b.id_a, n_total); id_b = _subcu(b.id_b, n_total)
    type_a = _subcu(b.type_a, n_total); type_b = _subcu(b.type_b, n_total)
    grp_a = _subcu(b.grp_a, n_total); grp_b = _subcu(b.grp_b, n_total)
    acc_a = _subcu(b.acc_a, n_total); acc_b = _subcu(b.acc_b, n_total)
    cid = _subcu(b.cid, n_total)
    bslot_a = use_mdbc ? _subcu(b.bslot_a, n_total) : nothing
    bslot_b = use_mdbc ? _subcu(b.bslot_b, n_total) : nothing
    gp = (use_mdbc && !salih_bc) ? _subcu(b.gp, n_ghosts) : CuVector{SVector{D, TP}}(undef, 0)
    gn = (use_mdbc && !salih_bc) ? _subcu(b.gn, n_ghosts) : CuVector{SVector{D, T}}(undef, 0)
    ghost_idx = use_mdbc ? _subcu(b.ghost_idx, n_ghosts) : CuVector{Int32}(undef, 0)
    kern = store_kernel ? _subcu(b.kern, n_total) : CuVector{T}(undef, 0)
    kgrad = store_kernel ? _subcu(b.kgrad, n_total) : CuVector{SVector{D, T}}(undef, 0)

    scratch = (
        Position = pos_b, Pos4 = pos4_b, Velocity = vel_b, Density = rho_b, VelRho = vr_b,
        ID = id_b, Type = type_b, GroupMarker = grp_b,
        GhostPoints = CuVector{SVector{D, TP}}(undef, 0),
        GhostNormals = CuVector{SVector{D, T}}(undef, 0),
        BoundarySlot = bslot_b,
        Acceleration = acc_b, AccRate = nothing,
    )
    r.gpu = GPUParticles{D, T, TP, typeof(scratch)}(
        pos_a, pos4_a, vel_a, rho_a, vr_a, id_a, type_a, grp_a,
        gp, gn, acc_a, nothing, cid, ghost_idx, bslot_a, kern, kgrad, scratch, origin)

    # Support arrays
    drhodt = _subcu(b.drhodt, n_total)
    pos4_half = pack_pos4 ? _subcu(b.pos4_half, n_total) : nothing
    pos_half = pack_pos4 ? Pos4PosView(pos4_half) : _subcu(b.pos_half, n_total)
    vr_half = (pack_vr || pack_vrp) ? _subcu(b.vr_half, n_total) : nothing
    vel_half = vr_half !== nothing ? VelRhoVelView(vr_half) : _subcu(b.vel_half, n_total)
    rho_half = vr_half !== nothing ? VelRhoRhoView(vr_half) : _subcu(b.rho_half, n_total)
    pc = b.pos_cells !== nothing ? _subcu(b.pos_cells, n_total) : nothing
    pc_half = b.pos_cells_half !== nothing ? _subcu(b.pos_cells_half, n_total) : nothing
    grad_c = need_grad_c ? _subcu(b.grad_c, n_total) : CuVector{SVector{D, T}}(undef, 0)
    div_r = need_div_r ? _subcu(b.div_r, n_total) : CuVector{T}(undef, 0)
    inv_rho = cache_fields ? _subcu(b.inv_rho, n_total) : nothing
    inv_rho_half = cache_fields ? _subcu(b.inv_rho_half, n_total) : nothing
    pressure = cache_fields ? _subcu(b.pressure, n_total) : nothing
    pressure_half = cache_fields ? _subcu(b.pressure_half, n_total) : nothing
    sv = consistent_shift ? _subcu(b.shift_vel, n_total) : nothing
    sv_half = consistent_shift ? _subcu(b.shift_vel_half, n_total) : nothing
    dgrad = antuono ? _subcu(b.density_grad, n_total) : nothing

    bdata = if cloned_boundary
        base = (; active = _subcu(b.bd_active, n_ghosts),
                  velocity = _subcu(b.bd_vel, n_ghosts),
                  tangent_velocity = _subcu(b.bd_tvel, n_ghosts),
                  slots = bslot_a)
        if no_penetration || free_slip_contact
            base = merge(base, (; contact_offsets = _subcu(b.bd_contact, n_ghosts)))
            free_slip_contact && (base = merge(base, (; free_slip_contact = Val(true))))
        end
        if salih_bc && b.bd_normals !== nothing
            base = merge(base, (; wall_normals = _subcu(b.bd_normals, n_ghosts)))
            b.fluid_normals === nothing || (base = merge(base, (; fluid_wall_normals = _subcu(b.fluid_normals, n_total))))
        end
        base
    else
        nothing
    end

    fs_masks = (has_cp && b.fs_mask_1 !== nothing) ?
        (_subcu(b.fs_mask_1, n_total), _subcu(b.fs_mask_2, n_total)) : nothing

    r.sup = _make_support_arrays(Val(D), T, TP,
        drhodt, vel_half, pos_half, pos4_half, rho_half,
        inv_rho, pressure, inv_rho_half, pressure_half,
        grad_c, div_r, sv, sv_half, dgrad,
        pc, pc_half, vr_half, bdata, r.pair_signal;
        fs_masks, has_local_periodicity = r.local_periodicity !== nothing)

    # Optional extended physics views
    r.ref_pos = (has_rotation && b.ref_pos_a !== nothing) ? _subcu(b.ref_pos_a, n_total) : nothing
    if has_cleaning && r.cleaning_model !== nothing && b.psi_a !== nothing
        typed_cm = DivergenceCleaning{T}(r.cleaning_model.kappa, r.cleaning_model.sigma,
            r.cleaning_model.courant, r.cleaning_model.absolute_pressure, r.cleaning_model.symmetric_gradient)
        sig = (r.cleaning !== nothing && r.cleaning.signal.nblocks >= cld(max(n_total, 1), GPUReductions.REDUCE_THREADS)) ?
            r.cleaning.signal : ReductionWorkspace{SVector{1, T}}(max(n_total, 1))
        r.cleaning = CleaningWorkspace(typed_cm, _subcu(b.psi_a, n_total), _subcu(b.psi_half, n_total),
            _subcu(b.psi_deriv, n_total), sig)
    end
    if has_rk4 && b.rk4_pos_sum !== nothing
        r.rk4_pos_sum = _subcu(b.rk4_pos_sum, n_total)
        r.rk4_vel_sum = _subcu(b.rk4_vel_sum, n_total)
        r.rk4_rho_sum = _subcu(b.rk4_rho_sum, n_total)
        r.rk4_psi_sum = (has_cleaning && b.rk4_psi_sum !== nothing) ? _subcu(b.rk4_psi_sum, n_total) : nothing
    end
    if has_cp && r.cp_cfg !== nothing
        need_cp = max(n_total, 1)
        if r.cp === nothing || length(r.cp.ws.lambda) < need_cp
            r.cp = ConservativePressureState(r.cp_cfg, Val(D), T, max(need_cp, b.capacity))
        end
    end
    if has_dual_symp
        need_ds = max(n_total, 1)
        if r.dual_symp === nothing || length(r.dual_symp.viscous) < need_ds
            r.dual_symp = GPUKernels.DualStepSupport{T}(max(need_ds, b.capacity); dimensions = D)
        end
    end

    # CellListWorkspace per-particle scratch views
    r.cl.Perm = _subcu(b.cl_perm, n_total)
    r.cl.CellIDScratch = _subcu(b.cl_cid_scratch, n_total)
    r.cl.MultiCells = deterministic ? _subcu(b.cl_multi, max(1, cld(n_total, 2))) : CuVector{Int32}(undef, 0)
    return nothing
end

function _ensure_rank_capacity!(r::DualRankState{D, T, TP, I, G}, n_total::Int, n_ghosts::Int;
                                kwargs...) where {D, T, TP, I, G}
    b = r.backing
    need_p = n_total > b.capacity
    need_g = n_ghosts > b.ghost_capacity
    if need_p || need_g
        new_cap = need_p ? max(n_total + 256, ceil(Int, 1.35 * n_total)) : b.capacity
        new_gcap = need_g ? max(n_ghosts + 128, ceil(Int, 1.35 * n_ghosts)) : b.ghost_capacity
        CUDA.device!(r.dev) do
            CUDA.synchronize(r.compute_stream)
            CUDA.synchronize(r.copy_stream)
            r.backing = _allocate_rank_backing(Val(D), T, TP, I, G, new_cap, new_gcap; kwargs...)
        end
    end
    return nothing
end

@inline _rank_kernel_grid(r::DualRankState) = r.use_custom_grid ? r.custom_grid_dev : kernel_grid(r.cl)
@inline _rank_wall_cell_start(r::DualRankState) = r.use_custom_grid ? r.custom_wall_cell_start : wall_cell_start(r.cl)

# Exact O(1) contiguity check for strictly increasing sorted index lists:
# `v[end] - v[1] == length(v) - 1` holds iff `v` is the contiguous range `v[1]:v[end]`.
function _as_contiguous_or_indexed(v::CuVector{Int32})
    m = length(v)
    m == 0 && return ContiguousTargets(Int32(0), Int32(0))
    first_i = Int32(Array(view(v, 1:1))[1])
    last_i = m == 1 ? first_i : Int32(Array(view(v, m:m))[1])
    if last_i - first_i == Int32(m - 1)
        return ContiguousTargets(first_i - Int32(1), Int32(m))
    end
    return v
end

function _reset_stats_accum!(r::DualRankState{D, T}) where {D, T}
    copyto!(r.stats_accum_dev, T[zero(T), T(Inf), zero(T), zero(T), zero(T), zero(T)])
    fill!(r.window_steps_dev, Int32(0))
    return nothing
end

function _rank_device_bytes(r::DualRankState)
    bytes = _backing_device_bytes(r.backing)
    cl = r.cl
    for v in (cl.CellStart, cl.Counts, cl.WallRowMask, cl.n_fluid_dev, cl.cell_overflow,
              cl.grid_dev, cl.grid_state_dev, cl.MultiCellCount,
              r.red.partial, r.pair_signal,
              r.send_state_buf, r.recv_state_buf, r.send_wall_rho, r.recv_wall_rho,
              r.send_bstate_buf, r.recv_bstate_buf, r.send_vec_buf, r.recv_vec_buf,
              r.owned_stage, r.mig_send_buf, r.mig_recv_buf, r.halo_send_buf, r.halo_recv_buf,
              r.stay_slots, r.mig_slots, r.send_tags, r.wall_flags, r.wall_scan,
              r.small_counts, r.ghost_reach_bits, r.halo_cell_ext, r.local_stats_dev,
              r.step_state.raw_dev, r.cum_d4_dev, r.next_dt_dev, r.peer_stats_dev,
              r.stats_accum_dev, r.window_steps_dev, r.fused_partials, r.custom_grid_dev,
              r.hist_dev, r.out_pos, r.out_vec, r.out_scalar, r.out_id, r.out_type, r.out_grp,
              r.out_gp, r.out_gn)
        if v isa CuArray
            bytes += sizeof(v)
        end
    end
    return bytes
end

function _rank_host_staging_bytes(r::DualRankState)
    return portable_bytes(r.local_stats_host) +
           portable_bytes(r.host_stats_exchange) +
           mapped_bytes(r.mapped_stats) +
           mapped_bytes(r.cp_dot_mapped) +
           portable_bytes(r.cp_dot_host) +
           portable_bytes(r.host_state_stage) +
           portable_bytes(r.host_state16_stage) +
           portable_bytes(r.host_wall_rho_stage) +
           portable_bytes(r.host_bstate_stage) +
           portable_bytes(r.host_vec_stage) +
           portable_bytes(r.host_rec_stage) +
           portable_bytes(r.floating_force_host) +
           portable_bytes(r.host_scalar_stage) +
           portable_bytes(r.host_u8_stage) +
           portable_bytes(r.host_gen_stage) +
           portable_bytes(r.small_counts_host)
end

#---------------------------------------------------------------
# Unified bidirectional GPU-to-GPU async transfer engine
#---------------------------------------------------------------

struct DualCPSegment
    exec1::CUDA.CuGraphExec
    exec2::CUDA.CuGraphExec
end

mutable struct DualSegmentedCPGraph
    segments::Vector{DualCPSegment}
    barriers::Vector{Function}
end

mutable struct DualSegmentedCPRecorder
    graphs1::Vector{CUDA.CuGraph}
    graphs2::Vector{CUDA.CuGraph}
    barriers::Vector{Function}
    active::Bool
end

@inline function _dual_cp_seg_active(ranks::Tuple{DualRankState, DualRankState})
    rec = ranks[1].cp_seg_recorder
    return rec !== nothing && (rec::DualSegmentedCPRecorder).active
end

@inline function _dual_has_cp_graph(ranks::Tuple{DualRankState, DualRankState})
    return ranks[1].cp_step_graph !== nothing || ranks[1].cp_seg_graph !== nothing
end

function _dual_end_stream_capture(s::CuStream)
    handle_ref = Ref{CUDA.CUDACore.CUgraph}()
    err = CUDA.CUDACore.unchecked_cuStreamEndCapture(s, handle_ref)
    err == CUDA.CUDACore.CUDA_SUCCESS || CUDA.CUDACore.throw_api_error(err)
    g = CUDA.CuGraph(0)
    CUDA.CUDACore.cuGraphDestroy(g.handle)
    g.handle = handle_ref[]
    return g
end

function _dual_seg_barrier!(ranks::Tuple{DualRankState, DualRankState}, cross_op::Function)
    rec = ranks[1].cp_seg_recorder
    if rec !== nothing && (rec::DualSegmentedCPRecorder).active
        r = rec::DualSegmentedCPRecorder
        r1, r2 = ranks[1], ranks[2]
        g1 = CUDA.device!(r1.dev) do; _dual_end_stream_capture(r1.compute_stream); end
        g2 = CUDA.device!(r2.dev) do; _dual_end_stream_capture(r2.compute_stream); end
        push!(r.graphs1, g1)
        push!(r.graphs2, g2)
        push!(r.barriers, cross_op)
        CUDA.device!(r1.dev) do; CUDA.CUDACore.cuStreamBeginCapture_v2(r1.compute_stream, CUDA.STREAM_CAPTURE_MODE_RELAXED); end
        CUDA.device!(r2.dev) do; CUDA.CUDACore.cuStreamBeginCapture_v2(r2.compute_stream, CUDA.STREAM_CAPTURE_MODE_RELAXED); end
        return nothing
    end
    cross_op()
    return nothing
end

function _bidirectional_transfer!(ranks::Tuple{DualRankState, DualRankState},
                                  src_bufs::Tuple{CuVector{E}, CuVector{E}},
                                  dst_bufs::Tuple{CuVector{E}, CuVector{E}},
                                  host_stages::Tuple{PortableHostBuffer{E}, PortableHostBuffer{E}},
                                  counts::Tuple{Int, Int},
                                  transfer_mode::Symbol;
                                  wait_pack_ready::Bool = false,
                                  use_compute_stream::Bool = false) where {E}
    if _dual_cp_seg_active(ranks)
        if transfer_mode === :host_staged
            for r_idx in 1:2
                counts[r_idx] > host_stages[r_idx].capacity && ensure_capacity!(host_stages[r_idx], counts[r_idx])
            end
        end
        _dual_seg_barrier!(ranks, () -> begin
            for r_idx in 1:2
                r = ranks[r_idx]
                CUDA.device!(r.dev) do; CUDA.record(r.unpack_done_ev, r.compute_stream); end
            end
            _bidirectional_transfer_impl!(ranks, src_bufs, dst_bufs, host_stages, counts, transfer_mode;
                wait_pack_ready = false, use_compute_stream = true)
            nothing
        end)
        return (counts[1] + counts[2]) * sizeof(E)
    end
    return _bidirectional_transfer_impl!(ranks, src_bufs, dst_bufs, host_stages, counts, transfer_mode;
        wait_pack_ready, use_compute_stream)
end

function _bidirectional_transfer_impl!(ranks::Tuple{DualRankState, DualRankState},
                                       src_bufs::Tuple{CuVector{E}, CuVector{E}},
                                       dst_bufs::Tuple{CuVector{E}, CuVector{E}},
                                       host_stages::Tuple{PortableHostBuffer{E}, PortableHostBuffer{E}},
                                       counts::Tuple{Int, Int},
                                       transfer_mode::Symbol;
                                       wait_pack_ready::Bool = false,
                                       use_compute_stream::Bool = false) where {E}
    # Pipelined chunked D2H/H2D for large :host_staged transfers so H2D of chunk k overlaps D2H of chunk k+1.
    if transfer_mode === :host_staged && max(counts[1], counts[2]) * sizeof(E) > 65536
        for r_idx in 1:2
            r = ranks[r_idx]
            n = counts[r_idx]
            CUDA.device!(r.dev) do
                s = use_compute_stream ? r.compute_stream : r.copy_stream
                wait_pack_ready && CUDA.wait(r.pack_ready_ev, s)
                if n > 0
                    if n > host_stages[r_idx].capacity
                        CUDA.synchronize(r.host_buf_free_ev)
                        ensure_capacity!(host_stages[r_idx], n)
                    else
                        CUDA.wait(r.host_buf_free_ev, s)
                    end
                end
            end
        end
        nchunks = 4
        for c in 1:nchunks
            for r_idx in 1:2
                r = ranks[r_idx]
                n = counts[r_idx]
                CUDA.device!(r.dev) do
                    s = use_compute_stream ? r.compute_stream : r.copy_stream
                    if n > 0
                        lo = ((c - 1) * n) ÷ nchunks + 1
                        hi = (c * n) ÷ nchunks
                        len = hi - lo + 1
                        if len > 0
                            GC.@preserve host_stages src_bufs begin
                                unsafe_copyto!(pointer(host_stages[r_idx].arr, lo), pointer(src_bufs[r_idx], lo), len; stream = s, async = true)
                            end
                        end
                    end
                    CUDA.record(r.chunk_send_ev[c], s)
                    c == nchunks && CUDA.record(r.send_done_ev, s)
                end
            end
            for r_idx in 1:2
                r = ranks[r_idx]
                p_idx = 3 - r_idx
                p = ranks[p_idx]
                n = counts[p_idx]
                CUDA.device!(r.dev) do
                    s = use_compute_stream ? r.compute_stream : r.copy_stream
                    CUDA.wait(p.chunk_send_ev[c], s)
                    if n > 0
                        lo = ((c - 1) * n) ÷ nchunks + 1
                        hi = (c * n) ÷ nchunks
                        len = hi - lo + 1
                        if len > 0
                            GC.@preserve host_stages dst_bufs begin
                                unsafe_copyto!(pointer(dst_bufs[r_idx], lo), pointer(host_stages[p_idx].arr, lo), len; stream = s, async = true)
                            end
                        end
                        c == nchunks && CUDA.record(p.host_buf_free_ev, s)
                    end
                end
            end
        end
        return (counts[1] + counts[2]) * sizeof(E)
    end

    # Phase 1: enqueue send from each rank on its active transfer stream
    for r_idx in 1:2
        r = ranks[r_idx]
        p_idx = 3 - r_idx
        p = ranks[p_idx]
        n = counts[r_idx]
        CUDA.device!(r.dev) do
            s = use_compute_stream ? r.compute_stream : r.copy_stream
            if wait_pack_ready
                CUDA.wait(r.pack_ready_ev, s)
            end
            if n > 0
                nbytes = n * sizeof(E)
                if transfer_mode === :same_device
                    CUDA.wait(p.unpack_done_ev, s)
                    GC.@preserve src_bufs dst_bufs begin
                        CUDA.CUDACore.cuMemcpyDtoDAsync_v2(pointer(dst_bufs[p_idx]), pointer(src_bufs[r_idx]), nbytes, s)
                    end
                elseif transfer_mode === :p2p
                    CUDA.wait(p.unpack_done_ev, s)
                    GC.@preserve src_bufs dst_bufs begin
                        CUDA.CUDACore.cuMemcpyPeerAsync(pointer(dst_bufs[p_idx]), p.ctx, pointer(src_bufs[r_idx]), r.ctx, nbytes, s)
                    end
                else # :host_staged
                    if n > host_stages[r_idx].capacity
                        CUDA.synchronize(r.host_buf_free_ev)
                        ensure_capacity!(host_stages[r_idx], n)
                    else
                        CUDA.wait(r.host_buf_free_ev, s)
                    end
                    GC.@preserve host_stages src_bufs begin
                        unsafe_copyto!(pointer(host_stages[r_idx].arr), pointer(src_bufs[r_idx]), n; stream = s, async = true)
                    end
                end
            end
            CUDA.record(r.send_done_ev, s)
        end
    end

    # Phase 2: on each receiver's transfer stream, wait on peer's send_done_ev and complete H2D if host-staged
    for r_idx in 1:2
        r = ranks[r_idx]
        p_idx = 3 - r_idx
        p = ranks[p_idx]
        n = counts[p_idx]
        CUDA.device!(r.dev) do
            s = use_compute_stream ? r.compute_stream : r.copy_stream
            CUDA.wait(p.send_done_ev, s)
            if transfer_mode === :host_staged && n > 0
                GC.@preserve host_stages dst_bufs begin
                    unsafe_copyto!(pointer(dst_bufs[r_idx]), pointer(host_stages[p_idx].arr), n; stream = s, async = true)
                end
                CUDA.record(p.host_buf_free_ev, s)
            end
        end
    end
    return (counts[1] + counts[2]) * sizeof(E)
end

# Helper to synchronize a 1D integer prefix scan on active stream using `cl.scan_ws`
function _gpu_inclusive_scan!(cl::CellListWorkspace, out::CuVector{Int32}, input::CuVector{Int32}, n::Int)
    n == 0 && return 0
    GPUCellGrid.scan_int32!(cl.scan_ws, out, input; inclusive = true)
    return Int(Array(view(out, n:n))[1])
end

#---------------------------------------------------------------
# Dual-GPU simulation coordinator
#---------------------------------------------------------------

mutable struct DualSimTelemetry
    rebalances::Int
    total_migrated::Int
    halo_exchanges::Int
    total_halo_bytes::Int
    total_migration_bytes::Int
    step_readbacks::Int
    graph_batches::Int
    direct_batches::Int
    graph_capture_failures::Int
    graph_capture_error::Union{Nothing, String}
    total_captured_graphs::Int
    graph_updates::Int
    graph_instantiations::Int
end

function _choose_initial_split(SimParticles, SimKernel, origin::SVector{D, Float64},
                               cfg::DualGPUConfig) where {D}
    n = length(SimParticles)
    n > 0 || throw(ArgumentError("DualGPU requires at least 1 particle"))
    fluid_idx = findall(==(Fluid), SimParticles.Type)
    ref_idx = isempty(fluid_idx) ? collect(1:n) : fluid_idx

    axis = if cfg.split_axis === :auto
        best_a = 1
        best_span = -1.0
        for d in 1:D
            lo = Inf; hi = -Inf
            @inbounds for i in ref_idx
                v = Float64(SimParticles.Position[i][d])
                lo = min(lo, v); hi = max(hi, v)
            end
            span = hi - lo
            if span > best_span
                best_span = span
                best_a = d
            end
        end
        best_a
    elseif cfg.split_axis === :x
        1
    elseif cfg.split_axis === :y
        2
    else
        D >= 3 || throw(ArgumentError("DualGPUConfig split_axis = :z requires a 3D simulation"))
        3
    end

    H = Float64(SimKernel.H)
    inv_H = 1.0 / H
    cut_dev = if cfg.cut !== nothing
        cfg.cut - origin[axis]
    else
        coords = Vector{Float64}(undef, length(ref_idx))
        @inbounds for (k, i) in enumerate(ref_idx)
            coords[k] = Float64(SimParticles.Position[i][axis]) - origin[axis]
        end
        sort!(coords)
        med = coords[cld(length(coords), 2)]
        c_med = Int(map_floor(med, inv_H))
        # Snap to the coarse H-cell face closest to the median.
        face_hi = (c_med + 0.5) * H
        face_lo = (c_med - 0.5) * H
        abs(med - face_lo) < abs(med - face_hi) ? face_lo : face_hi
    end
    return axis, cut_dev
end

function _maybe_rebalance_cut!(ranks::Tuple{DualRankState, DualRankState},
                               cut::Float64, axis::Int, H::Float64,
                               cfg::DualGPUConfig, telemetry::DualSimTelemetry;
                               per_plan = nothing)
    n1, n2 = ranks[1].n_owned, ranks[2].n_owned
    ntot = n1 + n2
    ntot == 0 && return cut
    # Use owned fluid counts when partitioned, otherwise total owned counts.
    f1 = ranks[1].cl.partitioned ? (length(ranks[1].interior_fluid_indices) + length(ranks[1].interface_fluid_indices)) : n1
    f2 = ranks[2].cl.partitioned ? (length(ranks[2].interior_fluid_indices) + length(ranks[2].interface_fluid_indices)) : n2
    ftot = f1 + f2
    w1, w2, wtot = ftot > 0 ? (f1, f2, ftot) : (n1, n2, ntot)
    imbalance = abs(w1 - w2) / max(1, wtot)
    imbalance <= cfg.rebalance_threshold && return cut

    # Build a compact 1D H-cell histogram along `axis` from both GPUs' local grid bounds.
    o1, d1 = _dual_grid_origin_dims(ranks[1].cl)
    o2, d2 = _dual_grid_origin_dims(ranks[2].cl)
    r_a = Int(axis_reach(ranks[1].cl.grid, axis))
    lo_c = min(Int(o1[axis]) ÷ max(1, r_a), Int(o2[axis]) ÷ max(1, r_a)) - 2
    hi_c = max((Int(o1[axis]) + Int(d1[axis])) ÷ max(1, r_a),
               (Int(o2[axis]) + Int(d2[axis])) ÷ max(1, r_a)) + 2
    nbins = clamp(hi_c - lo_c + 1, 1, 4096)
    nbins <= 2 && return cut
    inv_H = 1.0 / H

    hists = ntuple(2) do r_idx
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                r.hist_dev = _ensure_cuvec!(r.hist_dev, nbins)
                hview = _subcu(r.hist_dev, nbins)
                fill!(hview, Int32(0))
                if r.n_owned > 0
                    @cuda threads=256 blocks=cld(r.n_owned, 256) dual_fluid_histogram_kernel!(
                        hview, r.gpu.Position, r.gpu.Type, r.owned_indices,
                        inv_H, Int32(lo_c), Int32(nbins), Int32(axis), Int32(r.n_owned))
                end
                Array(hview)
            end
        end
    end
    combined = hists[1] .+ hists[2]
    total_h = sum(combined)
    total_h == 0 && return cut
    half_target = total_h ÷ 2
    running = 0
    best_bin = 1
    best_err = total_h
    for b in 1:(nbins - 1)
        running += combined[b]
        err = abs(running - half_target)
        if err < best_err
            best_err = err
            best_bin = b
        end
    end
    cur_cell = Int(map_floor(cut - 0.5 * H, inv_H))
    target_cell = lo_c + best_bin - 1
    max_step = max(1, nbins ÷ 8)
    new_cell = clamp(target_cell, cur_cell - max_step, cur_cell + max_step)
    new_cut = (new_cell + 0.5) * H
    if per_plan !== nothing && per_plan.split_wraps
        new_cut = clamp(new_cut, per_plan.split_lo + H, per_plan.split_hi - H)
    end
    if abs(new_cut - cut) > 0.25 * H
        telemetry.rebalances += 1
        return new_cut
    end
    return cut
end

# Full migration + halo selection + local cell-list rebuild + interior/interface classification.
function _dual_rebuild_and_migrate!(ranks::Tuple{DualRankState{D, T, TP, I, G}, DualRankState{D, T, TP, I, G}},
                                    cut::Float64, axis::Int, SimKernel, SimConstants,
                                    boundary_mode, halo_skin::Float64,
                                    transfer_mode::Symbol, origin::SVector{D, Float64},
                                    alloc_opts::NamedTuple,
                                    telemetry::DualSimTelemetry;
                                    initial_owned::Union{Nothing, Tuple{Vector, Vector}} = nothing,
                                    threads_i::Int = 128, K_i::Int = 1, fuse_corrector::Bool = false,
                                    per_plan = nothing, has_frozen_support::Bool = false,
                                    use_zone_grid::Bool = false) where {D, T, TP, I, G}
    use_mdbc = !(boundary_mode isa NoMDBC)
    cloned_boundary = boundary_mode isa ClonedPressureBoundary
    salih_bc = boundary_mode isa SalihBC
    split_wraps = per_plan !== nothing && per_plan.split_wraps
    has_box_3d = per_plan !== nothing && !isempty(per_plan.box_3d_local_axes)
    has_open = ranks[1].open_boundary !== nothing
    cut_tp = TP(cut)
    n_owned_new = (0, 0)

    if initial_owned !== nothing
        # Startup: upload pre-partitioned host owned records directly into `owned_stage`.
        n_owned_new = (length(initial_owned[1]), length(initial_owned[2]))
        for r_idx in 1:2
            r = ranks[r_idx]
            recs = initial_owned[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    r.owned_stage = _ensure_cuvec!(r.owned_stage, max(1, length(recs)))
                    if !isempty(recs)
                        copyto!(r.owned_stage, 1, recs, 1, length(recs))
                    end
                end
            end
        end
    else
        # Step M1: deterministically partition each rank's current owned particles into stay vs migrate.
        stay_mig = Vector{NTuple{2, Int}}(undef, 2)
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    if r.n_owned > 0
                        n_own = r.n_owned
                        r.stay_slots = _ensure_cuvec!(r.stay_slots, n_own)
                        r.mig_slots = _ensure_cuvec!(r.mig_slots, n_own)
                        f_stay = _subcu(r.backing.flags_owned, n_own)
                        f_mig = _subcu(r.backing.flags_int_f, n_own)
                        s_stay = _subcu(r.backing.flags_ifc_f, n_own)
                        s_mig = _subcu(r.backing.scan_tmp, n_own)
                        @cuda threads=256 blocks=cld(n_own, 256) dual_flag_migrate_kernel!(
                            f_stay, f_mig, r.gpu.Position, r.owned_indices,
                            cut_tp, Int32(axis), r_idx == 1, Int32(n_own))
                        ns = _gpu_inclusive_scan!(r.cl, s_stay, f_stay, n_own)
                        nm = _gpu_inclusive_scan!(r.cl, s_mig, f_mig, n_own)
                        @cuda threads=256 blocks=cld(n_own, 256) dual_scatter_migrate_kernel!(
                            r.stay_slots, r.mig_slots, f_stay, s_stay, f_mig, s_mig,
                            r.owned_indices, Int32(n_own))
                        stay_mig[r_idx] = (ns, nm)
                    else
                        stay_mig[r_idx] = (0, 0)
                    end
                end
            end
        end
        n_stay = (stay_mig[1][1], stay_mig[2][1])
        n_mig = (stay_mig[1][2], stay_mig[2][2])
        telemetry.total_migrated += n_mig[1] + n_mig[2]

        # Pack migrating particles and transfer across GPUs.
        for r_idx in 1:2
            r = ranks[r_idx]
            p_idx = 3 - r_idx
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    if n_mig[r_idx] > 0
                        r.mig_send_buf = _ensure_cuvec!(r.mig_send_buf, n_mig[r_idx])
                        cln_psi = r.cleaning === nothing ? nothing : r.cleaning.psi
                        cp_lam = r.cp === nothing ? nothing : r.cp.ws.lambda
                        cp_mu = r.cp === nothing ? nothing : r.cp.ws.mu
                        cp_pm = r.cp === nothing ? nothing : r.cp.ws.pmass
                        @cuda threads=256 blocks=cld(n_mig[r_idx], 256) dual_pack_records_kernel!(
                            r.mig_send_buf, r.gpu.Position, r.gpu.Velocity, r.gpu.Density, accepted_vel_rho(r.gpu),
                            r.gpu.Acceleration, r.sup.dρdtI, r.gpu.ID, r.gpu.Type, r.gpu.GroupMarker,
                            r.gpu.GhostPoints, r.gpu.GhostNormals, r.gpu.BoundarySlot, r.sup.ShiftVelocity,
                            r.ref_pos, cln_psi, cp_lam, cp_mu, cp_pm,
                            r.mig_slots, Int32(n_mig[r_idx]))
                    end
                    if n_mig[p_idx] > 0
                        r.mig_recv_buf = _ensure_cuvec!(r.mig_recv_buf, n_mig[p_idx])
                    end
                    CUDA.record(r.pack_ready_ev, r.compute_stream)
                end
            end
        end
        if n_mig[1] > 0 || n_mig[2] > 0
            telemetry.total_migration_bytes += _bidirectional_transfer!(
                ranks,
                (ranks[1].mig_send_buf, ranks[2].mig_send_buf),
                (ranks[1].mig_recv_buf, ranks[2].mig_recv_buf),
                (ranks[1].host_rec_stage, ranks[2].host_rec_stage),
                n_mig, transfer_mode; wait_pack_ready = true)
            for r_idx in 1:2
                r = ranks[r_idx]
                CUDA.device!(r.dev) do
                    CUDA.record(r.halo_ready_ev, r.copy_stream)
                    CUDA.wait(r.halo_ready_ev, r.compute_stream)
                end
            end
        end

        # Assemble `[stay; mig_recv]` into `owned_stage` on each GPU.
        n_owned_new = (n_stay[1] + n_mig[2], n_stay[2] + n_mig[1])
        for r_idx in 1:2
            r = ranks[r_idx]
            p_idx = 3 - r_idx
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    r.owned_stage = _ensure_cuvec!(r.owned_stage, max(1, n_owned_new[r_idx]))
                    if n_stay[r_idx] > 0
                        cln_psi = r.cleaning === nothing ? nothing : r.cleaning.psi
                        cp_lam = r.cp === nothing ? nothing : r.cp.ws.lambda
                        cp_mu = r.cp === nothing ? nothing : r.cp.ws.mu
                        cp_pm = r.cp === nothing ? nothing : r.cp.ws.pmass
                        @cuda threads=256 blocks=cld(n_stay[r_idx], 256) dual_pack_records_kernel!(
                            r.owned_stage, r.gpu.Position, r.gpu.Velocity, r.gpu.Density, accepted_vel_rho(r.gpu),
                            r.gpu.Acceleration, r.sup.dρdtI, r.gpu.ID, r.gpu.Type, r.gpu.GroupMarker,
                            r.gpu.GhostPoints, r.gpu.GhostNormals, r.gpu.BoundarySlot, r.sup.ShiftVelocity,
                            r.ref_pos, cln_psi, cp_lam, cp_mu, cp_pm,
                            r.stay_slots, Int32(n_stay[r_idx]))
                    end
                    if n_mig[p_idx] > 0
                        copyto!(r.owned_stage, n_stay[r_idx] + 1, r.mig_recv_buf, 1, n_mig[p_idx])
                    end
                end
            end
        end
    end

    # Step M2: if mDBC with ghost points is active, compute how far owned wall ghost points reach past `cut`.
    ghost_ext = (0.0, 0.0)
    if use_mdbc && !salih_bc
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    fill!(r.ghost_reach_bits, UInt32(0))
                    if n_owned_new[r_idx] > 0
                        @cuda threads=256 blocks=cld(n_owned_new[r_idx], 256) dual_ghost_reach_kernel!(
                            r.ghost_reach_bits, r.owned_stage, cut, Int32(axis), r_idx == 1, Int32(n_owned_new[r_idx]))
                    end
                end
            end
        end
        ext_vals = ntuple(2) do r_idx
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.synchronize(r.compute_stream)
                Float64(reinterpret(Float32, Array(r.ghost_reach_bits)[1]))
            end
        end
        ghost_ext = ext_vals
    end

    # Step M3: select halo particles from `owned_stage` and exchange across GPUs.
    H = Float64(SimKernel.H)
    eps_pad = 1e-4 * H
    reach_sent_by = (TP(H + halo_skin + ghost_ext[2] + eps_pad),
                     TP(H + halo_skin + ghost_ext[1] + eps_pad))
    wall_extra = TP(alloc_opts.fluid_wall_normals ? H : 0.0)
    n_halo_send_vec = Vector{Int}(undef, 2)
    for r_idx in 1:2
        r = ranks[r_idx]
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                n_own = n_owned_new[r_idx]
                if n_own > 0
                    if split_wraps
                        # Two-interface halo: interior cut (shift=0) + periodic wrap seam (shift=±translation).
                        r.halo_send_buf = _ensure_cuvec!(r.halo_send_buf, 2 * n_own)
                        r.send_shifts = _ensure_cuvec!(r.send_shifts, 2 * n_own)
                        r.send_tags = _ensure_cuvec!(r.send_tags, n_own)
                        r.send_tags2 = _ensure_cuvec!(r.send_tags2, n_own)
                        r.wall_flags = _ensure_cuvec!(r.wall_flags, 2 * n_own)
                        r.wall_scan = _ensure_cuvec!(r.wall_scan, 2 * n_own)
                        f_cut = _subcu_offset(r.wall_flags, 0, n_own)
                        f_seam = _subcu_offset(r.wall_flags, n_own, n_own)
                        s_cut = _subcu_offset(r.wall_scan, 0, n_own)
                        s_seam = _subcu_offset(r.wall_scan, n_own, n_own)
                        @cuda threads=256 blocks=cld(n_own, 256) dual_flag_periodic_halo_kernel!(
                            f_cut, f_seam, r.owned_stage, cut_tp, TP(per_plan.split_lo), TP(per_plan.split_hi),
                            reach_sent_by[r_idx], wall_extra, Int32(axis), r_idx == 1, Int32(n_own))
                        n_cut = _gpu_inclusive_scan!(r.cl, s_cut, f_cut, n_own)
                        n_seam = _gpu_inclusive_scan!(r.cl, s_seam, f_seam, n_own)
                        seam_shift = r_idx == 1 ? SVector{D, TP}(-per_plan.split_translation) :
                                                  SVector{D, TP}(per_plan.split_translation)
                        @cuda threads=256 blocks=cld(n_own, 256) dual_scatter_periodic_halo_kernel!(
                            r.halo_send_buf, r.send_shifts, r.send_tags, r.send_tags2,
                            f_cut, s_cut, f_seam, s_seam, Int32(n_cut),
                            r.owned_stage, seam_shift, Int32(n_own))
                        n_halo_send_vec[r_idx] = n_cut + n_seam
                    else
                        r.halo_send_buf = _ensure_cuvec!(r.halo_send_buf, n_own)
                        r.send_tags = _ensure_cuvec!(r.send_tags, n_own)
                        r.wall_flags = _ensure_cuvec!(r.wall_flags, n_own)
                        r.wall_scan = _ensure_cuvec!(r.wall_scan, n_own)
                        hf = _subcu(r.wall_flags, n_own)
                        hs = _subcu(r.wall_scan, n_own)
                        @cuda threads=256 blocks=cld(n_own, 256) dual_flag_halo_kernel!(
                            hf, r.owned_stage, cut_tp, reach_sent_by[r_idx], wall_extra, Int32(axis), r_idx == 1,
                            Int32(n_own))
                        n_hs = _gpu_inclusive_scan!(r.cl, hs, hf, n_own)
                        @cuda threads=256 blocks=cld(n_own, 256) dual_scatter_halo_kernel!(
                            r.halo_send_buf, r.send_tags, hf, hs, r.owned_stage, Int32(n_own))
                        n_halo_send_vec[r_idx] = n_hs
                    end
                else
                    n_halo_send_vec[r_idx] = 0
                end
                CUDA.record(r.pack_ready_ev, r.compute_stream)
            end
        end
    end
    n_halo_send = (n_halo_send_vec[1], n_halo_send_vec[2])
    n_halo_recv = (n_halo_send[2], n_halo_send[1])

    for r_idx in 1:2
        r = ranks[r_idx]
        if n_halo_recv[r_idx] > 0
            CUDA.device!(r.dev) do
                r.halo_recv_buf = _ensure_cuvec!(r.halo_recv_buf, n_halo_recv[r_idx])
            end
        end
    end
    if n_halo_send[1] > 0 || n_halo_send[2] > 0
        telemetry.total_halo_bytes += _bidirectional_transfer!(
            ranks,
            (ranks[1].halo_send_buf, ranks[2].halo_send_buf),
            (ranks[1].halo_recv_buf, ranks[2].halo_recv_buf),
            (ranks[1].host_rec_stage, ranks[2].host_rec_stage),
            n_halo_send, transfer_mode; wait_pack_ready = true)
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.record(r.halo_ready_ev, r.copy_stream)
                CUDA.record(r.unpack_done_ev, r.copy_stream)
                CUDA.wait(r.halo_ready_ev, r.compute_stream)
            end
        end
    end

    # Step M4: optional 3D PeriodicBox local self-images, count ghosts, resize/rewrap, unpack & rebuild!
    for r_idx in 1:2
        r = ranks[r_idx]
        n_own = n_owned_new[r_idx]
        n_peer_hal = n_halo_recv[r_idx]
        n_box_img = 0
        box_pre_src = Int32[]
        box_shifts = SVector{D, TP}[]
        if has_box_3d && D == 3 && (n_own + n_peer_hal) > 0
            CUDA.device!(r.dev) do
                CUDA.synchronize(r.compute_stream)
                img_recs, box_pre_src, box_shifts = _dual_build_3d_box_images(
                    r.owned_stage, r.halo_recv_buf, n_own, n_peer_hal,
                    per_plan.full_periodicity, per_plan.box_3d_local_axes, Float64(reach_sent_by[3 - r_idx]))
                n_box_img = length(img_recs)
                if n_box_img > 0
                    # Append local box self-images onto `halo_recv_buf` right after peer halo, preserving 1:n_peer_hal!
                    if length(r.halo_recv_buf) < n_peer_hal + n_box_img
                        old_buf = r.halo_recv_buf
                        new_cap = max(n_peer_hal + n_box_img, ceil(Int, 1.35 * (n_peer_hal + n_box_img)), 64)
                        new_buf = CuVector{eltype(old_buf)}(undef, new_cap)
                        n_peer_hal > 0 && copyto!(new_buf, 1, old_buf, 1, n_peer_hal)
                        r.halo_recv_buf = new_buf
                    end
                    copyto!(r.halo_recv_buf, n_peer_hal + 1, img_recs, 1, n_box_img)
                end
            end
        end
        n_hal = n_peer_hal + n_box_img
        n_tot = n_own + n_hal
        r.n_owned = n_own
        r.n_halo = n_hal
        r.n_total = n_tot
        r.n_send = n_halo_send[r_idx]
        r.n_recv = n_peer_hal
        r.n_box_imgs = n_box_img
        r.peak_owned = max(r.peak_owned, n_own)
        r.peak_halo = max(r.peak_halo, n_hal)

        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                n_own_g = 0
                n_hal_w = 0
                if use_mdbc && n_tot > 0
                    fill!(r.small_counts, Int32(0))
                    @cuda threads=256 blocks=cld(n_tot, 256) dual_count_ghosts_kernel!(
                        r.small_counts, r.owned_stage, Int32(n_own),
                        r.halo_recv_buf, Int32(n_hal), true, salih_bc)
                    GC.@preserve r unsafe_copyto!(pointer(r.small_counts_host.arr), pointer(r.small_counts), 2;
                        stream = r.compute_stream, async = true)
                    CUDA.synchronize(r.compute_stream)
                    n_own_g = Int(r.small_counts_host.arr[1])
                    n_hal_w = Int(r.small_counts_host.arr[2])
                end
                r.n_owned_ghosts = n_own_g
                r.n_halo_walls = n_hal_w
                n_tot_g = n_own_g + n_hal_w

                _ensure_rank_capacity!(r, n_tot, n_tot_g; alloc_opts...)
                _wrap_rank_views!(r, n_tot, n_tot_g, origin;
                    pack_pos4 = alloc_opts.pack_pos4, pack_vr = alloc_opts.pack_vr,
                    pack_vrp = alloc_opts.pack_vrp, use_mdbc = alloc_opts.use_mdbc,
                    cloned_boundary = alloc_opts.cloned_boundary, salih_bc = alloc_opts.salih_bc,
                    no_penetration = alloc_opts.no_penetration,
                    free_slip_contact = alloc_opts.free_slip_contact,
                    store_kernel = alloc_opts.store_kernel, need_grad_c = alloc_opts.need_grad_c,
                    need_div_r = alloc_opts.need_div_r, cache_fields = alloc_opts.cache_fields,
                    consistent_shift = alloc_opts.consistent_shift, antuono = alloc_opts.antuono,
                    deterministic = alloc_opts.deterministic,
                    has_rotation = alloc_opts.has_rotation, has_cleaning = alloc_opts.has_cleaning,
                    has_cp = alloc_opts.has_cp, has_rk4 = alloc_opts.has_rk4,
                    has_dual_symp = r.dual_symp !== nothing)

                slot_tag = _subcu(r.backing.slot_tag, n_tot)
                slot_tag2 = (split_wraps && r.backing.slot_tag2 !== nothing) ? _subcu(r.backing.slot_tag2, n_tot) : nothing
                if n_tot > 0
                    fill!(r.small_counts, Int32(0))
                    cln_psi = r.cleaning === nothing ? nothing : r.cleaning.psi
                    cp_lam = r.cp === nothing ? nothing : r.cp.ws.lambda
                    cp_mu = r.cp === nothing ? nothing : r.cp.ws.mu
                    cp_pm = r.cp === nothing ? nothing : r.cp.ws.pmass
                    @cuda threads=256 blocks=cld(n_tot, 256) dual_unpack_records_to_gpu_kernel!(
                        r.gpu.Position, r.gpu.Velocity, r.gpu.Density, accepted_vel_rho(r.gpu),
                        r.gpu.Acceleration, r.sup.dρdtI, r.gpu.ID, r.gpu.Type, r.gpu.GroupMarker,
                        r.gpu.GhostPoints, r.gpu.GhostNormals, r.gpu.BoundarySlot, r.sup.ShiftVelocity,
                        r.ref_pos, cln_psi, cp_lam, cp_mu, cp_pm,
                        slot_tag, slot_tag2, r.small_counts,
                        r.owned_stage, r.send_tags, split_wraps ? r.send_tags2 : nothing, Int32(n_own),
                        r.halo_recv_buf, Int32(n_hal), Int32(n_own_g), Int32(n_peer_hal),
                        SimConstants, use_mdbc, salih_bc)

                    # Prepare local cell grid bounds first so zone-ordered grids (`YMajorCellGrid`,
                    # `SplitXCellGrid`, or sparse brick zone sorting) can align strictly interior
                    # particles into a single contiguous range `1:n_int` during sorting.
                    freeze_st = (r.cl.fixed_grid || r.cl.frozen_total > 0 || has_frozen_support || has_open) ?
                        grid_freeze_state(r.gpu, nothing) : nothing
                    prepare_cell_grid!(r.cl, r.gpu.Position, SimKernel.H⁻¹;
                        freeze_state = freeze_st, periodic_state = periodic_particle_state(r.gpu, nothing))
                    sync_cell_grid!(r.cl)

                    grid_override = nothing
                    brick_zone_split = nothing
                    brick_classify_zone = nothing
                    r.use_custom_grid = false
                    if use_zone_grid
                        if r.cl.sparse !== nothing && D == 3 && n_hal > 0
                            inv_cell = bin_scale(r.cl.grid, SimKernel.H⁻¹)
                            inv_ax = TP(inv_cell isa Real ? inv_cell : inv_cell[axis])
                            fill!(r.halo_cell_ext, r_idx == 1 ? typemax(Int32) : typemin(Int32))
                            @cuda threads=256 blocks=cld(n_hal, 256) dual_halo_axis_ext_kernel!(
                                r.halo_cell_ext, r.halo_recv_buf, inv_ax, Int32(axis), r_idx == 1, Int32(n_hal))
                            GC.@preserve r unsafe_copyto!(pointer(r.small_counts_host.arr), pointer(r.halo_cell_ext), 1; async = false)
                            ext_c = r.small_counts_host.arr[1]
                            if (r_idx == 1 && ext_c < typemax(Int32)) || (r_idx == 2 && ext_c > typemin(Int32))
                                _, _, R_cl, Rx_cl, _ = typeof(r.cl).parameters
                                bshift = axis == 1 ? brick_shift_x(Val(Rx_cl)) : brick_shift_yz(Val(R_cl))
                                B_a = Int32(1) << bshift
                                r_a = axis_reach(r.cl.grid, axis)
                                int_lim = r_idx == 1 ? fld(ext_c - r_a, B_a) : fld(ext_c + r_a, B_a)
                                halo_lim = fld(ext_c, B_a)
                                brick_zone_split = (axis, r_idx == 1, int_lim, halo_lim)
                                brick_classify_zone = (int_lim, bshift)
                            end
                        elseif r.cl.sparse === nothing && D == 3 && axis == 2
                            yg = YMajorCellGrid(r.cl.grid)
                            if r.custom_grid_dev isa CuVector{typeof(yg)} && length(r.custom_grid_dev) == 1
                                fill!(r.custom_grid_dev, yg)
                            else
                                r.custom_grid_dev = CuArray([yg])
                            end
                            r.custom_wall_cell_start = WallCellStartView(r.cl.CellStart, r.custom_grid_dev, length(r.cl.WallCellStart))
                            r.use_custom_grid = true
                            grid_override = (r.custom_grid_dev, r.custom_wall_cell_start)
                        elseif r.cl.sparse === nothing && axis == 1 && n_hal > 0
                            inv_cell = bin_scale(r.cl.grid, SimKernel.H⁻¹)
                            inv_ax = TP(inv_cell isa Real ? inv_cell : inv_cell[1])
                            fill!(r.halo_cell_ext, r_idx == 1 ? typemax(Int32) : typemin(Int32))
                            @cuda threads=256 blocks=cld(n_hal, 256) dual_halo_axis_ext_kernel!(
                                r.halo_cell_ext, r.halo_recv_buf, inv_ax, Int32(1), r_idx == 1, Int32(n_hal))
                            GC.@preserve r unsafe_copyto!(pointer(r.small_counts_host.arr), pointer(r.halo_cell_ext), 1; async = false)
                            ext_cx = r.small_counts_host.arr[1]
                            if (r_idx == 1 && ext_cx < typemax(Int32)) || (r_idx == 2 && ext_cx > typemin(Int32))
                                rx = x_reach(r.cl.grid)
                                dims1 = r.cl.grid.dims[1]
                                ext_local = clamp(ext_cx - r.cl.grid.origin[1], rx, dims1 - rx - Int32(1))
                                split_lx = r_idx == 1 ? (ext_local - rx) : (ext_local + rx + Int32(1))
                                if split_lx > rx && split_lx < dims1 - rx
                                    sg = SplitXCellGrid(r.cl.grid, split_lx, r_idx == 1)
                                    if r.custom_grid_dev isa CuVector{typeof(sg)} && length(r.custom_grid_dev) == 1
                                        fill!(r.custom_grid_dev, sg)
                                    else
                                        r.custom_grid_dev = CuArray([sg])
                                    end
                                    r.custom_wall_cell_start = WallCellStartView(r.cl.CellStart, r.custom_grid_dev, length(r.cl.WallCellStart))
                                    r.use_custom_grid = true
                                    grid_override = (r.custom_grid_dev, r.custom_wall_cell_start)
                                end
                            end
                        end
                    end

                    # Reorder ALL owned + halo particles into local cell-sorted (and fluid|wall partitioned) order!
                    rebuild_cell_list!(r.gpu, r.cl, SimKernel.H⁻¹;
                        prepared = true, support = r.sup, constants = SimConstants,
                        boundary_mode, discard_acceleration = false,
                        preserve_pressure = false, kernel = SimKernel,
                        inactive_particles = has_frozen_support || has_open,
                        sort_inactive = !has_open,
                        grid_override, brick_zone_split)
                    if r.use_custom_grid
                        r.custom_wall_cell_start = WallCellStartView(r.cl.CellStart, r.custom_grid_dev, length(r.cl.WallCellStart))
                    end
                    # Also reorder dρdtI, ref_pos, cleaning.psi, and cp carry arrays using `r.cl.Perm`!
                    r.out_scalar = _ensure_cuvec!(r.out_scalar, n_tot)
                    dtmp = _subcu(r.out_scalar, n_tot)
                    @cuda threads=256 blocks=cld(n_tot, 256) gather_kernel!(
                        r.cl.Perm, (r.sup.dρdtI,), (dtmp,), Int32(n_tot))
                    copyto!(r.sup.dρdtI, 1, dtmp, 1, n_tot)
                    if r.ref_pos !== nothing && r.backing.ref_pos_b !== nothing
                        rtmp = _subcu(r.backing.ref_pos_b, n_tot)
                        @cuda threads=256 blocks=cld(n_tot, 256) gather_kernel!(
                            r.cl.Perm, (r.ref_pos,), (rtmp,), Int32(n_tot))
                        copyto!(r.ref_pos, 1, rtmp, 1, n_tot)
                    end
                    if r.cleaning !== nothing && r.backing.psi_b !== nothing
                        ptmp = _subcu(r.backing.psi_b, n_tot)
                        @cuda threads=256 blocks=cld(n_tot, 256) gather_kernel!(
                            r.cl.Perm, (r.cleaning.psi,), (ptmp,), Int32(n_tot))
                        copyto!(r.cleaning.psi, 1, ptmp, 1, n_tot)
                    end
                    if r.cp !== nothing
                        ws = r.cp.ws
                        r.out_vec = _ensure_cuvec!(r.out_vec, n_tot)
                        vtmp = _subcu(r.out_vec, n_tot)
                        @cuda threads=256 blocks=cld(n_tot, 256) gather_kernel!(
                            r.cl.Perm, (ws.lambda,), (vtmp,), Int32(n_tot))
                        copyto!(ws.lambda, 1, vtmp, 1, n_tot)
                        if !isempty(ws.mu)
                            @cuda threads=256 blocks=cld(n_tot, 256) gather_kernel!(
                                r.cl.Perm, (ws.mu,), (dtmp,), Int32(n_tot))
                            copyto!(ws.mu, 1, dtmp, 1, n_tot)
                        end
                        if !isempty(ws.pmass) && ws.pmass_ready
                            @cuda threads=256 blocks=cld(n_tot, 256) gather_kernel!(
                                r.cl.Perm, (ws.pmass,), (dtmp,), Int32(n_tot))
                            copyto!(ws.pmass, 1, dtmp, 1, n_tot)
                        end
                    end

                    # Re-sync `boundary_data.slots` to point at the post-swap `r.gpu.BoundarySlot`!
                    if cloned_boundary && r.sup.boundary_data !== nothing
                        s0 = r.sup
                        r.sup = _make_support_arrays(Val(D), T, TP,
                            s0.dρdtI, s0.Velocityₙ⁺, s0.Positionₙ⁺, s0.Pos4ₙ⁺, s0.ρₙ⁺,
                            s0.InvDensity, s0.Pressure, s0.InvDensityₙ⁺, s0.Pressureₙ⁺,
                            s0.∇Cᵢ, s0.∇◌rᵢ, s0.ShiftVelocity, s0.ShiftVelocityₙ⁺, s0.DensityGradient,
                            s0.PosCells, s0.PosCellsₙ⁺, s0.VelRhoₙ⁺,
                            merge(s0.boundary_data, (; slots = r.gpu.BoundarySlot)), s0.PairSignal;
                            fs_masks = s0.FreeSurfaceMasks, has_local_periodicity = r.local_periodicity !== nothing)
                    end

                    # Map 3D PeriodicBox local self-image source/dest indices into post-sort order!
                    if n_box_img > 0
                        inv_perm = _subcu(r.backing.scan_tmp, n_tot)
                        @cuda threads=256 blocks=cld(n_tot, 256) _dual_inv_perm_kernel!(
                            inv_perm, r.cl.Perm, Int32(n_tot))
                        r.box_img_src = _ensure_cuvec!(r.box_img_src, n_box_img)
                        r.box_img_dst = _ensure_cuvec!(r.box_img_dst, n_box_img)
                        r.box_img_shift = _ensure_cuvec!(r.box_img_shift, n_box_img)
                        pre_src_dev = CuArray(box_pre_src)
                        copyto!(r.box_img_shift, 1, box_shifts, 1, n_box_img)
                        @cuda threads=256 blocks=cld(n_box_img, 256) _dual_map_box_imgs_kernel!(
                            r.box_img_src, r.box_img_dst, pre_src_dev, inv_perm,
                            Int32(n_own + n_peer_hal), Int32(n_box_img))
                    end

                    # Recover post-sort `send_indices`, `recv_indices`, `is_owned_sorted`, and halo cell bound.
                    r.send_indices = _ensure_cuvec!(r.send_indices, max(1, r.n_send))
                    r.recv_indices = _ensure_cuvec!(r.recv_indices, max(1, r.n_recv))
                    r.send_state_buf = _ensure_cuvec!(r.send_state_buf, max(1, r.n_send))
                    r.recv_state_buf = _ensure_cuvec!(r.recv_state_buf, max(1, r.n_recv))
                    if alloc_opts.consistent_shift || alloc_opts.antuono || alloc_opts.has_cp
                        r.send_vec_buf = _ensure_cuvec!(r.send_vec_buf, max(1, r.n_send))
                        r.recv_vec_buf = _ensure_cuvec!(r.recv_vec_buf, max(1, r.n_recv))
                    end
                    is_owned_sorted = _subcu(r.backing.is_owned_sorted, n_tot)
                    fill!(r.halo_cell_ext, r_idx == 1 ? typemax(Int32) : typemin(Int32))
                    @cuda threads=256 blocks=cld(n_tot, 256) dual_post_sort_tags_kernel!(
                        r.send_indices, r.recv_indices, is_owned_sorted, r.halo_cell_ext,
                        slot_tag, slot_tag2, r.cl.Perm, r.gpu.CellID, r.gpu.Type, _rank_kernel_grid(r),
                        Int32(axis), r_idx == 1, Int32(n_tot))

                    # Classify sorted particles into owned / interior / interface lists preserving cell order!
                    f_own = _subcu(r.backing.flags_owned, n_tot)
                    f_if = _subcu(r.backing.flags_int_f, n_tot)
                    f_cf = _subcu(r.backing.flags_ifc_f, n_tot)
                    f_iw = _subcu(r.backing.flags_int_w, n_tot)
                    f_cw = _subcu(r.backing.flags_ifc_w, n_tot)
                    scan = _subcu(r.backing.scan_tmp, n_tot)
                    @cuda threads=256 blocks=cld(n_tot, 256) dual_classify_sorted_kernel!(
                        f_own, f_if, f_cf, f_iw, f_cw,
                        is_owned_sorted, r.gpu.Type, r.gpu.CellID, _rank_kernel_grid(r),
                        r.halo_cell_ext, Int32(axis), r_idx == 1, r.cl.partitioned,
                        n_hal > 0, Int32(n_tot), brick_classify_zone)

                    function _compact_flags(flags, dst_back)
                        cnt = _gpu_inclusive_scan!(r.cl, scan, flags, n_tot)
                        out = _subcu(dst_back, cnt)
                        if cnt > 0
                            @cuda threads=256 blocks=cld(n_tot, 256) dual_scatter_flagged_kernel!(
                                out, flags, scan, Int32(n_tot))
                        end
                        return out
                    end
                    r.owned_indices = _compact_flags(f_own, r.backing.owned_idx_back)
                    r.interior_fluid_indices = _compact_flags(f_if, r.backing.int_f_idx_back)
                    r.interface_fluid_indices = _compact_flags(f_cf, r.backing.ifc_f_idx_back)
                    r.interior_wall_indices = _compact_flags(f_iw, r.backing.int_w_idx_back)
                    r.interface_wall_indices = _compact_flags(f_cw, r.backing.ifc_w_idx_back)
                    # Convert strictly contiguous subsets to zero-indirection `ContiguousTargets`!
                    r.interior_fluid_targets = _as_contiguous_or_indexed(r.interior_fluid_indices)
                    r.interface_fluid_targets = _as_contiguous_or_indexed(r.interface_fluid_indices)
                    r.interior_wall_targets = _as_contiguous_or_indexed(r.interior_wall_indices)
                    r.interface_wall_targets = _as_contiguous_or_indexed(r.interface_wall_indices)
                    r.contiguous_interior = (r.interior_fluid_targets isa ContiguousTargets) &&
                                            (r.interior_wall_targets isa ContiguousTargets)
                    _dual_update_owned_floating_indices!(r)

                    # Deterministic 1-to-1 wall subsets of `send_indices` / `recv_indices` for mDBC wall exchange!
                    if use_mdbc
                        if r.n_send > 0
                            r.wall_flags = _ensure_cuvec!(r.wall_flags, r.n_send)
                            r.wall_scan = _ensure_cuvec!(r.wall_scan, r.n_send)
                            wf = _subcu(r.wall_flags, r.n_send)
                            ws = _subcu(r.wall_scan, r.n_send)
                            @cuda threads=256 blocks=cld(r.n_send, 256) dual_flag_wall_slots_kernel!(
                                wf, r.gpu.Type, r.send_indices, Int32(r.n_send))
                            nw = _gpu_inclusive_scan!(r.cl, ws, wf, r.n_send)
                            r.n_send_walls = nw
                            r.send_wall_indices = _ensure_cuvec!(r.send_wall_indices, max(1, nw))
                            if nw > 0
                                @cuda threads=256 blocks=cld(r.n_send, 256) dual_scatter_wall_slots_kernel!(
                                    r.send_wall_indices, wf, ws, r.send_indices, Int32(r.n_send))
                                if cloned_boundary
                                    r.send_bstate_buf = _ensure_cuvec!(r.send_bstate_buf, nw)
                                else
                                    r.send_wall_rho = _ensure_cuvec!(r.send_wall_rho, nw)
                                end
                            end
                        else
                            r.n_send_walls = 0
                        end
                        if r.n_recv > 0
                            r.wall_flags = _ensure_cuvec!(r.wall_flags, r.n_recv)
                            r.wall_scan = _ensure_cuvec!(r.wall_scan, r.n_recv)
                            wf = _subcu(r.wall_flags, r.n_recv)
                            ws = _subcu(r.wall_scan, r.n_recv)
                            @cuda threads=256 blocks=cld(r.n_recv, 256) dual_flag_wall_slots_kernel!(
                                wf, r.gpu.Type, r.recv_indices, Int32(r.n_recv))
                            nw = _gpu_inclusive_scan!(r.cl, ws, wf, r.n_recv)
                            r.n_recv_walls = nw
                            r.recv_wall_indices = _ensure_cuvec!(r.recv_wall_indices, max(1, nw))
                            if nw > 0
                                @cuda threads=256 blocks=cld(r.n_recv, 256) dual_scatter_wall_slots_kernel!(
                                    r.recv_wall_indices, wf, ws, r.recv_indices, Int32(r.n_recv))
                                if cloned_boundary
                                    r.recv_bstate_buf = _ensure_cuvec!(r.recv_bstate_buf, nw)
                                else
                                    r.recv_wall_rho = _ensure_cuvec!(r.recv_wall_rho, nw)
                                end
                            end
                        else
                            r.n_recv_walls = 0
                        end
                    end

                    # When walls are stationary under ClonedPressureBoundary (UpdatedMDBC / DBCPlus / SalihBC),
                    # static wall positions/velocities do not change between rebuilds and their densities and
                    # cloned boundary states are exchanged every stage via `_run_dual_mdbc!`.
                    # `SimpleMDBC` advances wall density in `half_step` without predictor mDBC, so keep walls in state exchange.
                    skip_static_walls = cloned_boundary &&
                        r.rotation === nothing && !r.motion.active &&
                        (r.floating === nothing || !r.floating.active) &&
                        !has_open && r.backing.slot_tag2 === nothing
                    if skip_static_walls
                        if r.n_send > 0
                            r.wall_flags = _ensure_cuvec!(r.wall_flags, r.n_send)
                            r.wall_scan = _ensure_cuvec!(r.wall_scan, r.n_send)
                            wf = _subcu(r.wall_flags, r.n_send)
                            ws = _subcu(r.wall_scan, r.n_send)
                            @cuda threads=256 blocks=cld(r.n_send, 256) dual_flag_nonwall_slots_kernel!(
                                wf, r.gpu.Type, r.send_indices, Int32(r.n_send))
                            nf = _gpu_inclusive_scan!(r.cl, ws, wf, r.n_send)
                            r.n_send_state = nf
                            r.send_state_indices = _ensure_cuvec!(r.send_state_indices, max(1, nf))
                            if nf > 0
                                @cuda threads=256 blocks=cld(r.n_send, 256) dual_scatter_wall_slots_kernel!(
                                    r.send_state_indices, wf, ws, r.send_indices, Int32(r.n_send))
                            end
                        else
                            r.n_send_state = 0
                        end
                        if r.n_recv > 0
                            r.wall_flags = _ensure_cuvec!(r.wall_flags, r.n_recv)
                            r.wall_scan = _ensure_cuvec!(r.wall_scan, r.n_recv)
                            wf = _subcu(r.wall_flags, r.n_recv)
                            ws = _subcu(r.wall_scan, r.n_recv)
                            @cuda threads=256 blocks=cld(r.n_recv, 256) dual_flag_nonwall_slots_kernel!(
                                wf, r.gpu.Type, r.recv_indices, Int32(r.n_recv))
                            nf = _gpu_inclusive_scan!(r.cl, ws, wf, r.n_recv)
                            r.n_recv_state = nf
                            r.recv_state_indices = _ensure_cuvec!(r.recv_state_indices, max(1, nf))
                            if nf > 0
                                @cuda threads=256 blocks=cld(r.n_recv, 256) dual_scatter_wall_slots_kernel!(
                                    r.recv_state_indices, wf, ws, r.recv_indices, Int32(r.n_recv))
                            end
                        else
                            r.n_recv_state = 0
                        end
                    else
                        r.n_send_state = r.n_send
                        r.n_recv_state = r.n_recv
                        r.send_state_indices = r.send_indices
                        r.recv_state_indices = r.recv_indices
                    end

                    # Refresh cached InvDensity / Pressure after rebuild when GPUCacheInteractionFields = true.
                    if alloc_opts.cache_fields
                        launch_prepare_interactions!(r.gpu.Position, HostStep(zero(T), 0.0);
                            inverse_density = r.sup.InvDensity, pressure = r.sup.Pressure,
                            Density = r.gpu.Density, SimConstants, ParticleType = r.gpu.Type, boundary_mode)
                    end
                    if skip_static_walls && r.n_recv_walls > 0
                        ph, vh = predictor_arrays(r.sup, r.gpu)
                        @cuda threads=256 blocks=cld(r.n_recv_walls, 256) dual_seed_static_wall_predictor_kernel!(
                            ph, vh, predictor_density(r.sup, r.gpu), predictor_vel_rho(r.sup, r.gpu),
                            r.sup.PosCellsₙ⁺, r.sup.InvDensityₙ⁺, r.sup.Pressureₙ⁺,
                            r.gpu.Position, r.gpu.Velocity, r.gpu.Density, accepted_vel_rho(r.gpu),
                            r.sup.PosCells, r.sup.InvDensity, r.sup.Pressure,
                            r.recv_wall_indices, Int32(r.n_recv_walls))
                    end
                    # Zero wall outputs for ClonedPressureBoundary when wall targets are skipped.
                    if cloned_boundary && r.cl.partitioned && 0 <= r.cl.n_fluid < n_tot
                        wrange = (r.cl.n_fluid + 1):n_tot
                        fill!(view(r.gpu.Acceleration, wrange), zero(SVector{D, T}))
                        fill!(view(r.sup.dρdtI, wrange), zero(T))
                    end
                else
                    r.use_custom_grid = false
                    r.owned_indices = CuVector{Int32}(undef, 0)
                    r.interior_fluid_indices = CuVector{Int32}(undef, 0)
                    r.interface_fluid_indices = CuVector{Int32}(undef, 0)
                    r.interior_wall_indices = CuVector{Int32}(undef, 0)
                    r.interface_wall_indices = CuVector{Int32}(undef, 0)
                    r.interior_fluid_targets = ContiguousTargets(Int32(0), Int32(0))
                    r.interface_fluid_targets = ContiguousTargets(Int32(0), Int32(0))
                    r.interior_wall_targets = ContiguousTargets(Int32(0), Int32(0))
                    r.interface_wall_targets = ContiguousTargets(Int32(0), Int32(0))
                    r.contiguous_interior = true
                    r.n_send_walls = 0
                    r.n_recv_walls = 0
                    r.n_send_state = 0
                    r.n_recv_state = 0
                    _dual_update_owned_floating_indices!(r)
                end
            end
        end
    end

    # Synchronize both devices after rebuild, mark cached graphs dirty so the next
    # step can patch them in-place via `CUDA.update` (`cuGraphExecUpdate`), and
    # pre-size fused-corrector partials & portable pinned host buffers so pointers
    # stay fixed across graph replays until the next rebuild.
    for r_idx in 1:2
        r = ranks[r_idx]
        r.graphs_dirty = true
        CUDA.device!(r.dev) do
            CUDA.synchronize(r.compute_stream)
            CUDA.synchronize(r.copy_stream)
            if r.cl.partitioned
                b_if = isempty(r.interior_fluid_indices) ? 0 : cld(length(r.interior_fluid_indices) * K_i, threads_i)
                b_iw = isempty(r.interior_wall_indices) ? 0 : cld(length(r.interior_wall_indices) * K_i, threads_i)
                b_cf = isempty(r.interface_fluid_indices) ? 0 : cld(length(r.interface_fluid_indices) * K_i, threads_i)
                b_cw = isempty(r.interface_wall_indices) ? 0 : cld(length(r.interface_wall_indices) * K_i, threads_i)
                r.n_int_corr_blocks = b_if + b_iw
                r.n_ifc_corr_blocks = b_cf + b_cw
            else
                r.n_int_corr_blocks = isempty(r.interior_fluid_indices) ? 0 : cld(length(r.interior_fluid_indices) * K_i, threads_i)
                r.n_ifc_corr_blocks = isempty(r.interface_fluid_indices) ? 0 : cld(length(r.interface_fluid_indices) * K_i, threads_i)
            end
            if fuse_corrector
                total_cb = max(1, r.n_int_corr_blocks + r.n_ifc_corr_blocks)
                r.fused_partials = _ensure_cuvec!(r.fused_partials, total_cb)
                fill!(view(r.fused_partials, 1:total_cb), zero(SVector{4, T}))
            end
        end
        if transfer_mode === :host_staged
            if r.quantized_halo
                r.n_send > 0 && ensure_capacity!(r.host_state16_stage, r.n_send)
            else
                r.n_send > 0 && ensure_capacity!(r.host_state_stage, r.n_send)
            end
            if use_mdbc && r.n_send_walls > 0
                if cloned_boundary
                    ensure_capacity!(r.host_bstate_stage, r.n_send_walls)
                else
                    ensure_capacity!(r.host_wall_rho_stage, r.n_send_walls)
                end
            end
            if (alloc_opts.consistent_shift || alloc_opts.antuono) && r.n_send > 0
                ensure_capacity!(r.host_vec_stage, r.n_send)
            end
        end
    end
    return nothing
end

