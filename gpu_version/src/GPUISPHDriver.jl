# Included in SPHCellList. Matrix-free GPU ISPH (Pressure Poisson Equation) driver.

@inline function _resolve_isph_case_preconditioner(
    requested::Symbol,
    ::Type{T};
    partitioned::Bool,
    has_open_boundary::Bool,
    has_periodicity::Bool,
    spherical_clip::Bool,
    mixed_precision::Bool,
    has_projected_history::Bool,
    cooperative_launch::Bool,
) where {T}
    requested === :auto || return requested
    if T === Float32 && partitioned && !has_open_boundary && !has_periodicity &&
       !spherical_clip && !mixed_precision && !has_projected_history && cooperative_launch
        return :multigrid_persistent
    end
    return :multigrid
end

struct ISPHParticleHistoryTag{I <: Integer, G <: Unsigned}
    id::I
    particle_type::ParticleType
    group_marker::G
end

mutable struct ISPHRuntimeState{D, T, I <: Integer, G <: Unsigned}
    ppe::GPUPPE.PPEWorkspace{T}
    pressure::CuVector{T}
    pressure_scratch::CuVector{T}
    pressure_history::CuVector{T}
    pressure_history_tags::CuVector{ISPHParticleHistoryTag{I, G}}
    pressure_history_tags_scratch::CuVector{ISPHParticleHistoryTag{I, G}}
    acc_proj::CuVector{SVector{D, T}}
    visc_rhs::CuVector{SVector{D, T}}
    ab2_previous::CuVector{SVector{D, T}}
    ab2_scratch::CuVector{SVector{D, T}}
    ab2_dt::CuVector{T}
    shift::CuVector{SVector{D, T}}
    dt_device::CuVector{Float64}
    dt_host::Vector{Float64}
    time::Float64
    dt::Float64
    initialized::Bool
    coarse_nrebuilds::Int
    pressure_history_valid::Bool
end

@noinline function _launch_isph_phase_graph!(
    ppe::GPUPPE.PPEWorkspace, key::NamedTuple, arrays::Tuple, parameters::Tuple, enqueue,
)
    # Warm up kernels outside stream capture on first encounter to avoid cuMemcpyHtoD_v2 capture errors (906).
    if !(key in ppe.pipeline_prepared)
        push!(ppe.pipeline_prepared, key)
        ppe.direct_batches += 1
        enqueue()
        return nothing
    end
    signature = (
        GPUPPE._pcg_graph_pointer_signature(ppe, arrays, nothing),
        parameters,
    )
    if !GPUPPE._launch_or_update_pcg_graph!(ppe, key, signature, enqueue)
        ppe.graph_capture_failures += 1
        ppe.direct_batches += 1
        enqueue()
    end
    return nothing
end

function allocate_isph_state(
    @nospecialize(gpu::GPUParticles{D, T}),
    @nospecialize(viscosity);
    @nospecialize(initial_pressure = nothing),
    shifting::Bool = true,
    reorder_scratch = nothing,
    compact::Bool = true,
) where {D, T}
    n = length(gpu)
    acc_proj = CUDA.zeros(SVector{D, T}, n)
    shift = CUDA.zeros(SVector{D, T}, shifting ? n : 0)
    pools = compact ? (acc_proj, shift, reorder_scratch) : ()
    ppe = GPUPPE.PPEWorkspace{T}(n; sps = viscosity isa LaminarSPS, lazy_pcg = true, scratch_pools = pools)
    pressure = if initial_pressure === nothing
        CUDA.zeros(T, n)
    else
        length(initial_pressure) == n || throw(DimensionMismatch(
            "Initial ISPH pressure length ($(length(initial_pressure))) must match particle count ($n).",
        ))
        eltype(initial_pressure) === T ? CuVector{T}(initial_pressure) : CuVector{T}(T.(initial_pressure))
    end
    pressure_scratch = CUDA.zeros(T, n)
    I = eltype(gpu.ID)
    G = eltype(gpu.GroupMarker)
    history_tag_type = ISPHParticleHistoryTag{I, G}
    pressure_history = CuVector{T}(undef, 0)
    pressure_history_tags = CuVector{history_tag_type}(undef, 0)
    pressure_history_tags_scratch = CuVector{history_tag_type}(undef, 0)
    visc_rhs = CuVector{SVector{D, T}}(undef, 0)
    dt_device = CUDA.zeros(Float64, 1)
    dt_host = Vector{Float64}(undef, 1)
    CUDA.pin(dt_host)
    return ISPHRuntimeState{D, T, I, G}(
        ppe, pressure, pressure_scratch, pressure_history, pressure_history_tags,
        pressure_history_tags_scratch, acc_proj, visc_rhs, similar(visc_rhs), similar(visc_rhs), CuVector{T}(undef, 0), shift,
        dt_device, dt_host,
        0.0, 0.0, false, -1, false,
    )
end

@inline function _isph_effective_rtol(
    base_rtol::Float64,
    previous_relres::Float64,
    completed_solves::Int,
    dt::Float64,
    dt_base::Float64,
)
    return GPUPPE.effective_rtol(base_rtol, previous_relres, completed_solves, dt, dt_base)
end

@inline function _isph_history_tag_matches(history_tags, ids, particle_types, group_markers, i::Int32)
    @inbounds begin
        previous = history_tags[i]
        return previous.id == ids[i] &&
               previous.particle_type == particle_types[i] &&
               previous.group_marker == group_markers[i]
    end
end

function _isph_full_pressure_guess_kernel!(
    Guess::CuDeviceVector{T},
    Pressure::CuDeviceVector{T},
    PressureHistory::CuDeviceVector{T},
    HistoryTags,
    ID,
    ParticleTypes,
    GroupMarkers,
    dt_ratio::T,
    history_valid::Bool,
    clamp_nonnegative::Bool,
    n::Int32,
    device_dt = nothing,
    previous_dt::T = one(T),
    records = nothing,
    slot = 0,
) where {T}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i <= n || return nothing
    @inbounds begin
        p_n = Pressure[i]
        has_history = history_valid &&
                      _isph_history_tag_matches(HistoryTags, ID, ParticleTypes, GroupMarkers, i)
        prev = records === nothing ? previous_dt : T(records[slot - 1].dt)
        ratio = device_dt === nothing || !history_valid ? dt_ratio : T(device_dt[1]) / prev
        p_guess = has_history ? p_n + ratio * (p_n - PressureHistory[i]) : p_n
        isfinite(p_guess) || (p_guess = p_n)
        if clamp_nonnegative && p_guess < zero(T)
            p_guess = zero(T)
        end
        Guess[i] = p_guess
        PressureHistory[i] = p_n
        HistoryTags[i] = ISPHParticleHistoryTag(ID[i], ParticleTypes[i], GroupMarkers[i])
    end
    return nothing
end

function _isph_incremental_pressure_guess_kernel!(
    Guess::CuDeviceVector{T},
    PressureHistory::CuDeviceVector{T},
    HistoryTags,
    ID,
    ParticleTypes,
    GroupMarkers,
    dt_ratio::T,
    history_valid::Bool,
    n::Int32,
    device_dt = nothing,
    previous_dt::T = one(T),
    records = nothing,
    slot = 0,
    retained_pressure = nothing,
) where {T}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i <= n || return nothing
    @inbounds begin
        p_guess = zero(T)
        if history_valid && _isph_history_tag_matches(HistoryTags, ID, ParticleTypes, GroupMarkers, i)
            prev = records === nothing ? previous_dt : T(records[slot - 1].dt)
            ratio = device_dt === nothing ? dt_ratio : T(device_dt[1]) / prev
            if retained_pressure === nothing
                p_guess = ratio * PressureHistory[i]
            elseif isfinite(ratio) && ratio > zero(T) && (device_dt === nothing || prev > zero(T))
                # The predictor already scaled the full pressure to h = 0.5 pⁿ.
                h = retained_pressure[i]
                p_guess = h + T(2) * (ratio * (PressureHistory[i] - h))
            end
            isfinite(p_guess) || (p_guess = zero(T))
        end
        Guess[i] = p_guess
        HistoryTags[i] = ISPHParticleHistoryTag(ID[i], ParticleTypes[i], GroupMarkers[i])
    end
    return nothing
end

function _isph_readback_dt_overflow!(
    dt_host::Vector{Float64},
    dt_device::CuVector{Float64},
    ov_host::Vector{UInt32},
    cell_overflow::CuVector{UInt32},
)
    stream = CUDA.stream()
    GC.@preserve dt_host dt_device ov_host cell_overflow begin
        unsafe_copyto!(pointer(dt_host), pointer(dt_device), 1; stream, async = true)
        unsafe_copyto!(pointer(ov_host), pointer(cell_overflow), 1; stream, async = true)
    end
    CUDA.synchronize(stream)
    return nothing
end

function _isph_rigid_dt_kernel!(out::CuDeviceVector{Float64}, ctrl, dt_base::T) where {T}
    @inbounds out[1] = Float64(GPUStepState.controlled_timestep(ctrl, dt_base))
    return nothing
end

function _isph_clamp_negative_pressure_kernel!(pressure::CuDeviceVector{T}, n::Int32) where {T}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i <= n || return nothing
    @inbounds if pressure[i] < zero(T)
        pressure[i] = zero(T)
    end
    return nothing
end

function _isph_add_pressure_increment_kernel!(
    p_new::CuDeviceVector{T},
    p_old::CuDeviceVector{T},
    free_surface_mask::CuDeviceVector{UInt8},
    clamp_fs::Bool,
    n::Int32,
    store_difference::Bool,
) where {T}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i <= n || return nothing
    @inbounds begin
        old = p_old[i]
        val = old + p_new[i]
        updated = clamp_fs && (free_surface_mask[i] == UInt8(1) || val < zero(T)) ? zero(T) : val
        p_new[i] = updated
        store_difference && (p_old[i] = updated - old)
    end
    return nothing
end

function _isph_pressure_diff_kernel!(
    delta_p::CuDeviceVector{T},
    p_new::CuDeviceVector{T},
    n::Int32,
) where {T}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i <= n || return nothing
    @inbounds delta_p[i] = p_new[i] - delta_p[i]
    return nothing
end

function _isph_cell_overflow_kernel!(
    cell_overflow::CuDeviceVector{UInt32},
    Position,
    CellID,
    gridarg,
    H::T,
    n::Int32,
) where {T}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    ov = i <= n ? GPUPPE._isph_overflow_at(i, Position, CellID, gridarg, H) : zero(T)
    block_update_cell_overflow!(cell_overflow, ov, Int32(1))
    return nothing
end

# Without active walls only fluid particles leave their bins.
@inline _isph_overflow_count(cl, gpu, has_active_walls::Bool) =
    (cl.partitioned && !has_active_walls && cl.n_fluid >= 0) ? Int32(cl.n_fluid) : Int32(length(gpu))

function _isph_update_cell_overflow!(cl, gpu, H, has_active_walls::Bool)
    n_chk = _isph_overflow_count(cl, gpu, has_active_walls)
    n_chk > Int32(0) || return nothing
    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n_chk, ELEMENTWISE_THREADS) _isph_cell_overflow_kernel!(
        cl.cell_overflow, gpu.Position, gpu.CellID, cl.grid_dev, H, n_chk,
    )
    return nothing
end

@inline function _isph_ab2_acceleration(current, previous, dt, previous_dt)
    return previous_dt > 0 ? current + (dt / (2 * previous_dt)) * (current - previous) : current
end

function _isph_ab2_kernel!(acc, previous, types, dt, device_dt, previous_dt)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    @inbounds if i <= length(acc) && types[i] == Fluid
        current = acc[i]
        h = device_dt === nothing ? dt : typeof(dt)(device_dt[1])
        acc[i] = _isph_ab2_acceleration(current, previous[i], h, previous_dt[1])
        previous[i] = current
    end
    return nothing
end

function _isph_motion_clock_kernel!(f, i, dt, time, first_step)
    @inbounds begin
        f[F_TIME] = first_step ? time : f[F_TIME] + f[F_DT]
        f[F_DT] = dt[1]
        i[I_STOP] = STOP_NONE
    end
    return nothing
end

function _isph_ab2_dt_kernel!(previous_dt, dt, device_dt)
    @inbounds previous_dt[1] = device_dt === nothing ? dt : typeof(dt)(device_dt[1])
    return nothing
end

function _rebind_isph_acc_proj_aliases!(isph_state::ISPHRuntimeState{D, T}, old_acc_proj::CuVector{SVector{D, T}}) where {D, T}
    ppe = isph_state.ppe
    n = length(isph_state.acc_proj)
    n == 0 && return nothing
    old_lo = UInt(pointer(old_acc_proj))
    old_hi = old_lo + UInt(n * sizeof(SVector{D, T}))
    new_base = UInt(pointer(isph_state.acc_proj))
    @inline function _rebind(v::CuVector{T})
        p = UInt(pointer(v))
        if old_lo <= p < old_hi
            return unsafe_wrap(CuArray, CuPtr{T}(new_base + (p - old_lo)), n; own = false)
        end
        return v
    end
    ppe.Ad   = _rebind(ppe.Ad)
    ppe.b    = _rebind(ppe.b)
    ppe.diag = _rebind(ppe.diag)
    return nothing
end

function _isph_rebuild_cell_list!(
    gpu, cl, isph_state::ISPHRuntimeState, inv_H;
    support, constants, kernel, floating, rotation, logger, time, iteration,
    inactive_particles::Bool, sort_inactive::Bool,
    active_walls = nothing, use_adami::Bool = false, use_visc_mirror::Bool = false,
    rebuild_limit::Real = kernel.h,
)
    old_pos_ref = gpu.Position
    old_acc_ref = isph_state.acc_proj
    rebuild_cell_list!(
        gpu, cl, inv_H; support, constants, kernel, floating, rotation,
        logger, time, iteration, inactive_particles, sort_inactive,
        position_scratch = old_acc_ref,
        swap_position_scratch = true,
    )
    if gpu.Position === old_acc_ref && old_pos_ref isa typeof(old_acc_ref)
        isph_state.acc_proj = old_pos_ref
        _rebind_isph_acc_proj_aliases!(isph_state, old_acc_ref)
    end
    _reorder_isph_pressure!(isph_state, cl.Perm)
    if active_walls !== nothing && cl.partitioned && cl.periodicity === nothing && !is_sparse(cl) &&
            !inactive_particles && cl.n_fluid > 0
        changed = GPUKernels.refresh_active_walls!(
            active_walls, gpu.Position, gpu.Type, gpu.CellID, cl.CellStart, cl.n_fluid_dev,
            cl.n_fluid, length(gpu), kernel_grid(cl), kernel, constants, cl.scan_ws;
            GhostPoints = gpu.GhostPoints, GhostNormals = gpu.GhostNormals, GhostIndex = gpu.GhostIndex,
            compact_ghosts = Val(gpu.BoundarySlot !== nothing),
            Velocity = gpu.Velocity,
            boundary_data = support.boundary_data,
            isph_p = use_adami ? isph_state.pressure : nothing,
            isph_p2 = use_adami ? isph_state.pressure_scratch : nothing,
            wall_reset_mode = use_adami ? :isph_adami : :none,
            ghost_reset_mode = use_visc_mirror ? :isph_vel : :none,
            rebuild_limit,
        )
        changed && (cl.generation += 1)
    end
    return nothing
end

function _reorder_isph_pressure!(isph_state::ISPHRuntimeState, perm::CuVector{Int32})
    n = Int32(length(isph_state.pressure))
    n == Int32(0) && return nothing
    if !isempty(isph_state.ab2_previous)
        @cuda threads=ELEMENTWISE_THREADS blocks=cld(n, ELEMENTWISE_THREADS) gather_kernel!(
            perm, (isph_state.ab2_previous,), (isph_state.ab2_scratch,), n)
        isph_state.ab2_previous, isph_state.ab2_scratch = isph_state.ab2_scratch, isph_state.ab2_previous
    end
    # For incremental extrapolation the projection buffer still holds the
    # last increment. Preserve its sorted values until the pressure swap.
    incremental_history = isph_state.pressure_history_valid && isempty(isph_state.pressure_history)
    if incremental_history
        @cuda threads=ELEMENTWISE_THREADS blocks=cld(n, ELEMENTWISE_THREADS) gather_kernel!(
            perm, (isph_state.pressure_scratch,), (isph_state.ppe.Ad,), n,
        )
    end
    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n, ELEMENTWISE_THREADS) gather_kernel!(
        perm, (isph_state.pressure,), (isph_state.pressure_scratch,), n,
    )
    isph_state.pressure, isph_state.pressure_scratch = isph_state.pressure_scratch, isph_state.pressure
    history = isph_state.ppe.subspace
    if history !== nothing
        for v in history.basis
            @cuda threads=ELEMENTWISE_THREADS blocks=cld(n, ELEMENTWISE_THREADS) gather_kernel!(
                perm, (v,), (history.scratch,), n)
            copyto!(v, history.scratch)
        end
    end
    if isph_state.pressure_history_valid
        if incremental_history
            copyto!(isph_state.pressure_scratch, isph_state.ppe.Ad)
        else
            @cuda threads=ELEMENTWISE_THREADS blocks=cld(n, ELEMENTWISE_THREADS) gather_kernel!(
                perm, (isph_state.pressure_history,), (isph_state.pressure_scratch,), n,
            )
            isph_state.pressure_history, isph_state.pressure_scratch =
                isph_state.pressure_scratch, isph_state.pressure_history
        end
        @cuda threads=ELEMENTWISE_THREADS blocks=cld(n, ELEMENTWISE_THREADS) gather_kernel!(
            perm, (isph_state.pressure_history_tags,), (isph_state.pressure_history_tags_scratch,), n,
        )
        isph_state.pressure_history_tags, isph_state.pressure_history_tags_scratch =
            isph_state.pressure_history_tags_scratch, isph_state.pressure_history_tags
    end
    return nothing
end

@noinline function isph_simulation_loop!(
    viscosity,
    kernel::SPHKernelInstance{<:Any, D, T},
    meta::SimulationMetaData{D, T},
    constants,
    gpu::GPUParticles{D, T},
    cl::CellListWorkspace,
    sup::GPUSupportArrays,
    motion,
    rotation,
    floating,
    external_forces,
    damping,
    state,
    isph_state::ISPHRuntimeState{D, T};
    open_boundary = nothing,
    logger = nothing,
    diagnostics = nothing,
    sample_deadline::Float64 = Inf,
    active_walls = nothing,
) where {D, T}
    scheme = meta.TimeSteppingMode::ISPHTimeStepping
    if scheme.fixed_dt !== nothing && !(isfinite(scheme.fixed_dt) && scheme.fixed_dt > 0)
        throw(ArgumentError("ISPH fixed_dt must be finite and positive"))
    end
    warm_start = scheme.pressure_warm_start
    if warm_start ∉ (:value, :extrapolate, :balanced_extrapolate, :residual_history, :recycle)
        throw(ArgumentError("Unsupported ISPH pressure_warm_start :$warm_start; expected :value, :extrapolate, :balanced_extrapolate, :residual_history or :recycle"))
    end
    balanced_extrapolate = warm_start === :balanced_extrapolate
    if balanced_extrapolate && !(scheme.pressure_incremental && scheme.incremental_pressure_weight == 0.5)
        throw(ArgumentError("ISPH pressure_warm_start = :balanced_extrapolate requires pressure_incremental = true and incremental_pressure_weight = 0.5"))
    end
    use_extrapolate = warm_start !== :value
    history_length = scheme.pressure_incremental ? 0 : length(gpu)
    if !use_extrapolate
        isph_state.pressure_history_valid = false
    elseif length(isph_state.pressure_history) != history_length
        isph_state.pressure_history = CuVector{T}(undef, history_length)
        isph_state.pressure_history_valid = false
    end
    θ_inc = Float64(scheme.incremental_pressure_weight)
    if !(isfinite(θ_inc) && 0.0 <= θ_inc <= 1.0)
        throw(ArgumentError("ISPH incremental_pressure_weight must lie in [0, 1], got $θ_inc"))
    end
    if θ_inc != 1.0 && !scheme.pressure_incremental
        throw(ArgumentError("ISPH incremental_pressure_weight requires pressure_incremental = true"))
    end
    pressure_weight = T(θ_inc)
    HourGlass = meta.HourGlass
    threads = choose_interaction_threads(length(gpu), meta.GPUInteractionThreads)
    TP = eltype(eltype(gpu.Position))
    per = cl.periodicity === nothing ? nothing : convert(AbstractPeriodicBoundary{D, TP}, cl.periodicity)
    floats = floating !== nothing && floating.active
    has_ext = external_forces !== nothing && !isempty(external_forces)
    has_damp = damping !== nothing && !isempty(damping)
    has_open = open_boundary !== nothing
    if scheme.predictor_ab2
        (has_open || GPUPPE._use_implicit_viscous(scheme, viscosity)) &&
            throw(ArgumentError("ISPH predictor_ab2 requires closed particle membership and explicit viscosity"))
        if isempty(isph_state.ab2_dt)
            isph_state.ab2_previous = CUDA.zeros(SVector{D, T}, length(gpu))
            isph_state.ab2_scratch = similar(isph_state.ab2_previous)
            isph_state.ab2_dt = CUDA.zeros(T, 1)
        end
    elseif !isempty(isph_state.ab2_dt)
        throw(ArgumentError("Cannot disable predictor_ab2 on an active ISPH state"))
    end
    if warm_start in (:residual_history, :recycle)
        cl.partitioned && !has_open && per === nothing && !scheme.free_surface && !scheme.mixed_precision ||
            throw(ArgumentError("Pressure subspace prediction requires partitioned closed nonperiodic ISPH without free surface or mixed precision"))
        h = isph_state.ppe.subspace
        if h === nothing || h.recycle != (warm_start === :recycle) || length(h.scratch) != length(gpu)
            isph_state.ppe.subspace = GPUPPE.PressureSubspace{T}(length(gpu), warm_start === :recycle)
        end
    else
        isph_state.ppe.subspace = nothing
    end
    open_cfg = has_open ? open_boundary.configuration : nothing
    boundary_forces = meta.GPUBoundaryForces
    store_kernel = typeof(meta).parameters[4] === StoreKernelOutput
    if store_kernel
        require_particle_field(gpu, :Kernel)
        require_particle_field(gpu, :KernelGradient)
    end
    boundary_mode = typeof(meta).parameters[5]()
    use_visc_mirror = mirror_wall_viscosity(boundary_mode) || free_slip_wall_viscosity(boundary_mode)
    has_ghosts = !isempty(gpu.GhostIndex)
    compact_ghosts = Val(gpu.BoundarySlot !== nothing)
    fastmath = meta.GPUInteractionFastMath
    always_inline = meta.GPUInteractionAlwaysInline
    use_graph = meta.GPUUseGraph && !meta.GPUSyncTimers
    use_skin = meta.GPURebuildSkin > 0.0 && !has_open
    skin_limit = use_skin ? Float32(meta.GPURebuildSkin * Float64(kernel.H)) : 0.0f0
    ov_host = use_skin ? Vector{UInt32}(undef, 1) : nothing
    use_skin && CUDA.pin(ov_host)
    skin_check_interval = meta.GPUSyncTimers || diagnostics !== nothing || meta.GPUTimestepDiagnosticsEvery > 0 ?
        1 : min(4, max(1, meta.GPUMaxStepsPerSync))
    use_sph_clip = D == 3 && meta.GPUSphericalRowClip && per === nothing && meta.GPUCellSubdivision >= 2
    # Clipped launches read the live overflow bound δ, since predictor, shifting and
    # (with GPURebuildSkin) PPE kernels run on positions that drifted from the bins.
    clip_grid = use_sph_clip ? ClipOverflowGrid(cl.grid_dev, cl.cell_overflow) : cl.grid_dev
    track_overflow = use_skin || use_sph_clip
    has_active_walls = boundary_forces || floats || motion.active || rotation !== nothing
    use_adami = scheme.boundary_pressure_bc === :adami
    aw_rebuild_limit = use_skin ? Float64(skin_limit) : Float64(kernel.h)

    if cl.nrebuilds == 0
        @timeit HourGlass "00 ISPH Init CellList" begin
            _isph_rebuild_cell_list!(
                gpu, cl, isph_state, kernel.H⁻¹; support = sup, constants, kernel, floating, rotation,
                logger, time = meta.TotalTime, iteration = meta.Iteration,
                inactive_particles = has_open, sort_inactive = !has_open,
                active_walls, use_adami, use_visc_mirror, rebuild_limit = aw_rebuild_limit,
            )
            if has_open
                GPUPPE.launch_isph_open_boundary_values!(
                    gpu.Velocity, isph_state.pressure, gpu.Position, gpu.Type, gpu.GroupMarker,
                    cl.CellStart, cl.grid_dev, kernel, constants, open_cfg;
                    partitioned = cl.partitioned, fastmath, always_inline, threads,
                )
            end
        end
    end

    rigid_ctrl = floats ? rigid_timestep_controller(floating, constants) : nothing
    rigid_dt_dev = rigid_ctrl === nothing ? nothing : CUDA.zeros(Float64, 1)
    rigid_dt_host = rigid_ctrl === nothing ? nothing : Vector{Float64}(undef, 1)
    dt_device = isph_state.dt_device
    dt_host = isph_state.dt_host
    spring_dt_lim = (floats && isfinite(floating.spring_dt)) ? Float64(floating.spring_dt) : Inf

    if !isph_state.initialized
        isph_state.time = Float64(meta.TotalTime)
        GPUPPE.compute_isph_dt_device!(
            isph_state.ppe, dt_device, gpu.Velocity, gpu.Acceleration, gpu.Type,
            kernel, constants, viscosity, scheme;
            dt_limit = spring_dt_lim, timestep_controller = rigid_ctrl,
        )
        copyto!(dt_host, dt_device)
        isph_state.dt = dt_host[1]
        isph_state.initialized = true
    end

    frame_deadline = Float64(next_output_time(meta))
    stop_deadline = min(frame_deadline, sample_deadline)
    shift_coeff = T(scheme.shifting_strength * Float64(kernel.h)^2)
    max_shift = T(scheme.max_shift_fraction * Float64(constants.dx))
    do_shift = scheme.shifting_strength > 0.0 && scheme.max_shift_fraction > 0.0
    # Wall and inlet extrapolation can change pressure before differencing.
    fuse_difference = !use_adami && !has_open
    open_cnt_mem = has_open ? CUDA.alloc(CUDA.HostMemory, sizeof(Int32)) : nothing
    open_cnt_host = open_cnt_mem !== nothing ? unsafe_wrap(Array, convert(Ptr{Int32}, open_cnt_mem), 1; own = false) : nothing
    last_emitted = if has_open
        GC.@preserve open_cnt_mem copyto!(open_cnt_host, 1, open_boundary.counters, 1, 1)
        Int(open_cnt_host[1])
    else
        0
    end
    has_dt_diag = diagnostics isa GPUPPE.ISPHTimestepDiagnostics
    implicit_visc_enabled = GPUPPE._use_implicit_viscous(scheme, viscosity)
    device_cfl = use_skin && T === Float32 && !floats && !motion.active &&
        !has_ext && !has_damp && !implicit_visc_enabled &&
        !meta.GPUSyncTimers && !has_dt_diag && meta.GPUTimestepDiagnosticsEvery == 0
    use_device_dt = device_cfl && rotation === nothing
    batch_motion = scheme.batch_steps && scheme.fixed_dt === nothing && rotation !== nothing
    preconditioner = scheme.preconditioner
    if preconditioner === :auto
        cooperative_launch = CUDA.attribute(
            CUDA.device(), CUDA.DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH,
        ) == 1
        preconditioner = _resolve_isph_case_preconditioner(
            preconditioner, T;
            partitioned = cl.partitioned,
            has_open_boundary = has_open,
            has_periodicity = per !== nothing,
            spherical_clip = use_sph_clip,
            mixed_precision = scheme.mixed_precision,
            has_projected_history = isph_state.ppe.subspace !== nothing,
            cooperative_launch,
        )
    end
    precond_id = GPUPPE._ppe_preconditioner_id(preconditioner)
    did_step = false
    batch_slot = batch_size = 0
    batch_limit = 0.0
    if scheme.batch_steps
        use_graph && use_skin && skin_check_interval >= 2 && !floats && !use_sph_clip &&
            GPUPPE._unsmoothed_resident_ppe_preconditioner(precond_id) && scheme.maxiter > 0 &&
            isph_state.ppe.subspace === nothing ||
            throw(ArgumentError("ISPH batch_steps needs persistent graph PCG, skin reuse, at least two steps per sync, and no clipping stencil, floating bodies, diagnostics or projected history"))
        if scheme.fixed_dt === nothing
            device_cfl && !meta.GPUClipTimeStepToOutput ||
                throw(ArgumentError("Adaptive batch_steps requires device timesteps without host clipping or legacy motion"))
            # Same speed floor as finish_isph_dt_kernel!; never enqueue a step
            # beyond the frame or measurement deadline.
            g = abs(Float64(constants.g))
            floor_u = g > 0 ? sqrt(g * Float64(kernel.h)) : 1.0
            batch_limit = min(scheme.max_dt, scheme.cfl_convective * Float64(constants.dx) / max(floor_u, 1e-6))
        else
            batch_limit = scheme.fixed_dt
        end
        isfinite(batch_limit) && batch_limit > 0 || throw(ArgumentError("ISPH batch_steps requires a positive finite timestep bound"))
        GPUPPE.prepare_step_batch!(isph_state.ppe, skin_check_interval)
    end

    try
    while isph_state.time < stop_deadline
        t_cur = isph_state.time
        rem = stop_deadline - t_cur
        check_skin_step = use_skin && (meta.Iteration + 1) % skin_check_interval == 0
        device_dt_step = use_device_dt &&
            !meta.GPUClipTimeStepToOutput && sample_deadline >= frame_deadline
        if scheme.batch_steps && batch_slot == 0 && isph_state.ppe.total_steps >= 3 &&
           (device_dt_step || scheme.fixed_dt !== nothing || (batch_motion && sample_deadline >= frame_deadline))
            # Device-mode skin checks precede the predictor. Host-mode checks
            # follow it, so end the batch on (not before) that step.
            available = skin_check_interval - mod(meta.Iteration + Int(device_dt_step), skin_check_interval)
            # Preserve the moving-wall check after the predictor. Run that
            # step individually so its rebuild has an exact host timestamp.
            batch_motion && (available -= 1)
            while available >= 2 && available * batch_limit >= rem - 1e-12 * max(1.0, abs(stop_deadline))
                available -= 1
            end
            batch_size = available >= 2 ? available : 0
        end
        batch_size > 0 && (batch_slot += 1)
        motion_clock = batch_motion && batch_slot > 0
        device_dt_step |= motion_clock
        need_rebuild_pre = false
        if has_dt_diag
            dt_base, dt_info = GPUPPE.compute_isph_dt_with_diagnostics(
                isph_state.ppe, diagnostics, gpu.Velocity, gpu.Acceleration, gpu.Type, gpu.ID,
                kernel, constants, viscosity, scheme; threads,
            )
        else
            GPUPPE.compute_isph_dt_device!(
                isph_state.ppe, dt_device, gpu.Velocity, gpu.Acceleration, gpu.Type,
                kernel, constants, viscosity, scheme;
                dt_limit = spring_dt_lim, timestep_controller = rigid_ctrl,
            )
            if device_dt_step
                if check_skin_step
                    n_chk = _isph_overflow_count(cl, gpu, has_active_walls)
                    if n_chk > Int32(0)
                        _isph_readback_dt_overflow!(
                            dt_host, dt_device, ov_host, cl.cell_overflow,
                        )
                        dt_base = dt_host[1]
                        need_rebuild_pre = reinterpret(Float32, ov_host[1]) >= skin_limit
                        # Without clipping only the threshold crossing matters:
                        # keeping a smaller maximum cannot trigger a rebuild.
                        if !need_rebuild_pre && use_sph_clip
                            # Restart δ from the current positions so the clipped predictor still sees their overflow.
                            CUDA.fill!(view(cl.cell_overflow, 1:1), UInt32(0))
                            _isph_update_cell_overflow!(cl, gpu, kernel.H, has_active_walls)
                        end
                    else
                        dt_base = isph_state.dt
                    end
                else
                    dt_base = isph_state.dt
                end
            elseif batch_slot > 0
                dt_base = scheme.fixed_dt
            else
                copyto!(dt_host, dt_device)
                dt_base = dt_host[1]
            end
            dt_info = nothing
        end
        if has_dt_diag
            dt_base = min(dt_base, spring_dt_lim)
        end
        if has_dt_diag && rigid_ctrl !== nothing
            @cuda threads=1 blocks=1 _isph_rigid_dt_kernel!(rigid_dt_dev, rigid_ctrl, T(dt_base))
            copyto!(rigid_dt_host, rigid_dt_dev)
            if isfinite(rigid_dt_host[1]) && rigid_dt_host[1] > 0.0
                dt_base = min(dt_base, rigid_dt_host[1])
            end
        end
        dt = device_dt_step ? (check_skin_step ? dt_base : isph_state.dt) :
             ((meta.GPUClipTimeStepToOutput || sample_deadline < frame_deadline) ? min(dt_base, rem) : dt_base)
        if dt <= 0.0
            break
        end
        dt_T = device_dt_step ? zero(T) : T(dt)
        step = if motion_clock
            @cuda threads=1 blocks=1 _isph_motion_clock_kernel!(state.f, state.i, dt_device, t_cur, batch_slot == 1)
            DeviceStep{T}(state.f, state.i)
        else
            device_dt_step ? HostStep(zero(T), 0.0) : HostStep(dt_T, t_cur)
        end

        # 1. Viscous + gravity + external-force predictor (also accumulates fluid-on-wall viscous forces)
        @timeit HourGlass "01 ISPH Predictor" begin
            wcs_pre = cl.partitioned ? cl.WallCellStart : nothing
            wrm_pre = (cl.partitioned && !isempty(cl.WallRowMask)) ? cl.WallRowMask : nothing
            nf_dev_pre = cl.partitioned ? cl.n_fluid_dev : nothing
            nf_host_pre = (cl.partitioned && !has_open && cl.n_fluid >= 0) ? cl.n_fluid : -1
            flt_state_pre = floats ? floating_mdbc_state((; gpu, floating), false; fraction = 0.0) : nothing
            use_implicit_visc = implicit_visc_enabled && !device_dt_step
            visc_theta = use_implicit_visc ? clamp(Float64(scheme.implicit_viscous_theta), 0.0, 1.0) : 0.0
            visc_scale = use_implicit_visc ? T(1.0 - visc_theta) : one(T)
            if use_implicit_visc && length(isph_state.visc_rhs) != length(gpu)
                isph_state.visc_rhs = CUDA.zeros(SVector{D, T}, length(gpu))
            end
            enqueue_predictor = () -> begin
                if use_visc_mirror && sup.boundary_data !== nothing && hasproperty(sup.boundary_data, :fluid_wall_normals)
                    GPUKernels.launch_fluid_wall_normals!(sup.boundary_data, gpu.Position, gpu.Type, gpu.CellID,
                        wcs_pre !== nothing ? wcs_pre : cl.CellStart, cl.grid_dev, step, kernel;
                        wall_row_mask = wrm_pre, periodicity = per, periodic_bounds = periodic_bounds(sup))
                end
                visc_bdata = GPUPPE.launch_isph_viscous!(
                    gpu.Acceleration, isph_state.ppe, gpu.Position, gpu.Velocity, gpu.Type,
                    cl.CellStart, clip_grid, kernel, constants, viscosity;
                    boundary_forces, GroupMarker = gpu.GroupMarker, open_boundary = open_cfg,
                    periodicity = per,
                    WallCellStart = wcs_pre, WallRowMask = wrm_pre,
                    n_fluid_dev = nf_dev_pre, n_fluid = nf_host_pre,
                    has_active_walls, sph_clip = use_sph_clip, fastmath, always_inline,
                    boundary_mode = boundary_mode,
                    boundary_data = use_visc_mirror ? sup.boundary_data : nothing,
                    GhostPoints = has_ghosts ? gpu.GhostPoints : nothing,
                    GhostNormals = has_ghosts ? gpu.GhostNormals : nothing,
                    GhostIndex = has_ghosts ? gpu.GhostIndex : nothing,
                    BoundarySlot = gpu.BoundarySlot,
                    compact_ghosts = compact_ghosts,
                    prescribed_motion = rotation,
                    prepared = false,
                    coefficient_slot = 1,
                    fraction = 0.0,
                    step = step,
                    floating_state = flt_state_pre,
                    viscous_scale = visc_scale,
                    active_ghosts = (cl.partitioned && !has_open && per === nothing && !is_sparse(cl)) ? GPUKernels.active_ghost_subset(active_walls)[1] : nothing,
                    ghost_launch_cap = (cl.partitioned && !has_open && per === nothing && !is_sparse(cl)) ? GPUKernels.active_ghost_subset(active_walls)[2] : 0,
                    threads,
                )
                if has_ext
                    launch_external_forces!(
                        external_forces, gpu.Acceleration, gpu.Position, gpu.Velocity,
                        gpu.Type, gpu.GroupMarker, step, constants.g,
                    )
                end
                if scheme.predictor_ab2
                    live_dt = device_dt_step ? dt_device : nothing
                    @cuda threads=threads blocks=cld(length(gpu), threads) _isph_ab2_kernel!(
                        gpu.Acceleration, isph_state.ab2_previous, gpu.Type, dt_T, live_dt, isph_state.ab2_dt)
                    @cuda threads=1 blocks=1 _isph_ab2_dt_kernel!(isph_state.ab2_dt, dt_T, live_dt)
                end
                if scheme.pressure_incremental
                    if pressure_weight != one(T)
                        # Keep θ pⁿ in the predictor; the PPE then solves for p^{n+1} - θ pⁿ.
                        isph_state.pressure .*= pressure_weight
                    end
                    # Evaluate -∇pⁿ / ρ₀ at current Lagrangian positions xⁿ (summing historical
                    # -∇(δp) across steps is invalid once particles move or change FS status).
                    GPUPPE.launch_ppe_project!(
                        isph_state.acc_proj, isph_state.pressure, gpu.Position, gpu.Type,
                        cl.CellStart, clip_grid, kernel, T(constants.m₀), T(constants.ρ₀);
                        AccTotal = gpu.Acceleration,
                        pressure_gradient = scheme.pressure_gradient,
                        boundary_pressure_bc = scheme.boundary_pressure_bc,
                        kernel_gradient_renormalization = scheme.kernel_gradient_renormalization,
                        renormalization_min_eigenvalue = scheme.renormalization_min_eigenvalue,
                        boundary_forces = false,
                        accumulate_total = true,
                        GroupMarker = gpu.GroupMarker,
                        open_boundary = open_cfg,
                        periodicity = per,
                        WallCellStart = wcs_pre,
                        WallRowMask = wrm_pre,
                        CellID = gpu.CellID,
                        n_fluid_dev = nf_dev_pre,
                        n_fluid = nf_host_pre,
                        has_active_walls = false,
                        fluid_only = true,
                        free_surface_mask = (scheme.free_surface && isph_state.ppe.total_steps > 0) ? isph_state.ppe.free_surface : nothing,
                        sph_clip = use_sph_clip,
                        fastmath,
                        always_inline,
                        threads,
                    )
                end
                if use_implicit_visc
                    GPUPPE.launch_isph_implicit_viscous!(
                        gpu.Position, gpu.Velocity, gpu.Acceleration,
                        isph_state.acc_proj, isph_state.visc_rhs,
                        gpu.Type, cl.CellStart, clip_grid, kernel, constants,
                        viscosity.ν₀, visc_theta, dt_T, scheme.implicit_viscous_iters;
                        GroupMarker = gpu.GroupMarker, open_boundary = open_cfg,
                        periodicity = per, WallCellStart = wcs_pre, WallRowMask = wrm_pre,
                        n_fluid_dev = nf_dev_pre, n_fluid = nf_host_pre,
                        boundary_data = visc_bdata,
                        sph_clip = use_sph_clip, fastmath, always_inline, threads,
                    )
                else
                    GPUPPE.launch_isph_predictor_update!(
                        gpu.Position, gpu.Velocity, gpu.Acceleration, gpu.Type, dt_T;
                        GroupMarker = gpu.GroupMarker, open_boundary = open_cfg,
                        periodicity = per, n_fluid_dev = nf_dev_pre, n_fluid = nf_host_pre,
                        device_dt = device_dt_step ? dt_device : nothing,
                        trapezoidal = scheme.trapezoidal_predictor, threads,
                    )
                end
                if rotation !== nothing
                    # Advance prescribed moving/rotating bodies to t + dt.
                    launch_rotation!(
                        rotation, gpu.Position, gpu.Velocity, gpu.Type, gpu.GroupMarker, gpu.ID, step;
                        fraction = 1.0,
                    )
                end
                if motion.active
                    # motion_kernel! integrates by step_dt/2; pass 2*dt at t + 0.5*dt.
                    launch_motion!(
                        gpu.Position, gpu.Velocity, gpu.Type, gpu.GroupMarker,
                        motion, HostStep(T(2.0 * dt), t_cur + 0.5 * dt),
                    )
                end
                if has_ghosts && (rotation !== nothing || motion.active)
                    GPUPPE.launch_isph_refresh_moving_ghosts!(
                        gpu.GhostPoints, gpu.GhostNormals, gpu.GhostIndex, gpu.Position, gpu.Type, gpu.GroupMarker;
                        prescribed_motion = rotation, coefficient_slot = 1, compact_ghosts, threads,
                    )
                end
            end

            # Motion and time-dependent forces need the current clock. The
            # remaining predictor kernels only consume dt (or its device slot).
            capture_predictor = use_graph && use_skin && !floats && !has_ext && !motion_clock &&
                (!use_visc_mirror || sup.boundary_data !== nothing) &&
                (!scheme.pressure_incremental || !scheme.free_surface || isph_state.ppe.total_steps > 0) &&
                (device_dt_step || (scheme.fixed_dt !== nothing && !motion.active && rotation === nothing))
            if capture_predictor
                boundary_arrays = sup.boundary_data === nothing ? () : Tuple(values(sup.boundary_data))
                predictor_nf = (cl.partitioned && 0 <= nf_host_pre <= length(gpu)) ? nf_host_pre : length(gpu)
                predictor_key = (
                    kind = :isph_predictor,
                    n = length(gpu),
                    launch_nf = predictor_nf,
                    partitioned = cl.partitioned,
                    pressure_incremental = scheme.pressure_incremental,
                    pressure_weight,
                    trapezoidal_predictor = scheme.trapezoidal_predictor,
                    predictor_ab2 = scheme.predictor_ab2,
                    use_implicit_visc,
                    has_ext, use_visc_mirror, has_ghosts, has_active_walls,
                    boundary_forces, motion_active = motion.active,
                    rotation_active = rotation !== nothing,
                    kernel_gradient_renormalization = scheme.kernel_gradient_renormalization,
                    sph_clip = use_sph_clip, device_dt_step, fastmath, always_inline, threads,
                    type_signature = (
                        D, T, typeof(viscosity), typeof(boundary_mode), typeof(open_cfg),
                        typeof(per), typeof(rotation), typeof(motion), typeof(external_forces),
                        typeof(sup.boundary_data),
                    ),
                )
                predictor_arrays = (
                    gpu.Acceleration, gpu.Position, gpu.Velocity, gpu.Type, gpu.GroupMarker, gpu.ID,
                    gpu.GhostPoints, gpu.GhostNormals, gpu.GhostIndex, gpu.BoundarySlot,
                    cl.CellStart, cl.grid_dev, cl.cell_overflow, gpu.CellID, wcs_pre, wrm_pre, nf_dev_pre,
                    isph_state.acc_proj, isph_state.visc_rhs, isph_state.pressure, isph_state.ppe.free_surface,
                    isph_state.ab2_previous, isph_state.ab2_dt,
                    boundary_arrays...,
                    device_dt_step ? dt_device : nothing,
                )
                predictor_parameters = (
                    Int(cl.generation), dt_T, constants.m₀, constants.ρ₀,
                    constants.c₀, constants.dx, constants.g, viscosity, scheme.pressure_gradient,
                    scheme.boundary_pressure_bc, scheme.kernel_gradient_renormalization,
                    scheme.renormalization_min_eigenvalue, boundary_mode, motion.active,
                    has_active_walls, boundary_forces, external_forces, typeof(rotation),
                    typeof(sup.boundary_data), device_dt_step,
                    use_implicit_visc, visc_theta, scheme.implicit_viscous_iters,
                )
                _launch_isph_phase_graph!(
                    isph_state.ppe, predictor_key, predictor_arrays, predictor_parameters,
                    enqueue_predictor,
                )
            else
                enqueue_predictor()
            end
        end

        # 2. Rebuild cell list at intermediate positions x* (and reorder ISPH pressure!),
        # or reuse the existing cell list & captured PPE graphs while max cell-face overflow < GPURebuildSkin * H.
        reset_skin_overflow = false
        @timeit HourGlass "02 ISPH CellList" begin
            need_rebuild = !use_skin
            if use_skin
                n_chk = _isph_overflow_count(cl, gpu, has_active_walls)
                if n_chk > Int32(0)
                    if !need_rebuild_pre
                        _isph_update_cell_overflow!(cl, gpu, kernel.H, has_active_walls)
                    end
                    if device_dt_step
                        need_rebuild = need_rebuild_pre
                    elseif check_skin_step
                        CUDA.copyto!(ov_host, 1, cl.cell_overflow, 1, 1)
                        need_rebuild = reinterpret(Float32, ov_host[1]) >= skin_limit
                        reset_skin_overflow = !need_rebuild && use_sph_clip
                    end
                else
                    need_rebuild = false
                end
            end
            if need_rebuild
                _isph_rebuild_cell_list!(
                    gpu, cl, isph_state, kernel.H⁻¹; support = sup, constants, kernel, floating, rotation,
                    logger, time = t_cur + dt, iteration = meta.Iteration + 1,
                    inactive_particles = has_open, sort_inactive = !has_open,
                    active_walls, use_adami, use_visc_mirror, rebuild_limit = aw_rebuild_limit,
                )
            end
        end

        # Refresh partitioned handles after rebuild (CellStart/WallCellStart may have grown)
        wcs = cl.partitioned ? cl.WallCellStart : nothing
        wrm = (cl.partitioned && !isempty(cl.WallRowMask)) ? cl.WallRowMask : nothing
        nf_dev = cl.partitioned ? cl.n_fluid_dev : nothing
        nf_host = (cl.partitioned && !has_open && cl.n_fluid >= 0) ? cl.n_fluid : -1

        # 3. Matrix-free GPU PPE solve (default :value reuses pⁿ in-place or zero δp)
        @timeit HourGlass "03 ISPH PPE Solve" begin
            n_p = Int32(length(isph_state.pressure))
            inc_guess_is_zero = true
            ppe_target = if use_extrapolate
                if length(isph_state.pressure_history_tags) != n_p
                    tag_T = eltype(isph_state.pressure_history_tags)
                    isph_state.pressure_history_tags = CuVector{tag_T}(undef, Int(n_p))
                    isph_state.pressure_history_tags_scratch = CuVector{tag_T}(undef, Int(n_p))
                    isph_state.pressure_history_valid = false
                end
                history_dt_ratio = if balanced_extrapolate && device_dt_step
                    one(T)  # Use the live timestep and, in later batch slots, the previous record.
                elseif isph_state.dt > 0.0
                    T(dt / isph_state.dt)
                else
                    balanced_extrapolate ? zero(T) : one(T)
                end
                has_pressure_history = isph_state.pressure_history_valid &&
                                       isfinite(history_dt_ratio) && history_dt_ratio > zero(T)
                history_dt_ratio = has_pressure_history ? history_dt_ratio : one(T)
                records = device_dt_step && batch_slot > 1 ? isph_state.ppe.step_batch.device : nothing
                if scheme.pressure_incremental
                    inc_guess_is_zero = !has_pressure_history
                    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n_p, ELEMENTWISE_THREADS) _isph_incremental_pressure_guess_kernel!(
                        isph_state.pressure_scratch, isph_state.pressure_scratch,
                        isph_state.pressure_history_tags, gpu.ID, gpu.Type, gpu.GroupMarker,
                        history_dt_ratio, has_pressure_history, n_p,
                        device_dt_step ? dt_device : nothing, T(isph_state.dt), records, batch_slot,
                        balanced_extrapolate ? isph_state.pressure : nothing,
                    )
                else
                    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n_p, ELEMENTWISE_THREADS) _isph_full_pressure_guess_kernel!(
                        isph_state.pressure_scratch, isph_state.pressure, isph_state.pressure_history,
                        isph_state.pressure_history_tags, gpu.ID, gpu.Type, gpu.GroupMarker,
                        history_dt_ratio, has_pressure_history, scheme.free_surface, n_p,
                        device_dt_step ? dt_device : nothing, T(isph_state.dt), records, batch_slot,
                    )
                end
                isph_state.pressure_scratch
            elseif scheme.pressure_incremental
                CUDA.fill!(isph_state.pressure_scratch, zero(T))
                isph_state.pressure_scratch
            else
                isph_state.pressure
            end
            GPUPPE.solve_ppe!(
                ppe_target, isph_state.ppe, gpu.Position, gpu.Velocity, gpu.Type,
                cl.CellStart, clip_grid, kernel, constants, dt_T;
                _batch_slot = batch_slot,
                rtol = batch_slot > 1 ? scheme.rtol : _isph_effective_rtol(
                    scheme.rtol, isph_state.ppe.last_rel_res, isph_state.ppe.total_steps, dt, dt_base,
                ),
                maxiter = scheme.maxiter,
                gauge = scheme.gauge,
                free_surface = scheme.free_surface,
                free_surface_detection = scheme.free_surface_detection,
                free_surface_threshold = scheme.free_surface_threshold,
                free_surface_lambda_low = scheme.free_surface_lambda_low,
                free_surface_lambda_high = scheme.free_surface_lambda_high,
                density_invariant = scheme.density_invariant,
                density_relaxation = scheme.density_relaxation,
                kernel_gradient_renormalization = scheme.kernel_gradient_renormalization,
                renormalization_min_eigenvalue = scheme.renormalization_min_eigenvalue,
                Density = gpu.Density,
                update_density = scheme.density_invariant || scheme.free_surface,
                GroupMarker = gpu.GroupMarker,
                open_boundary = open_cfg,
                periodicity = per,
                WallCellStart = wcs,
                WallRowMask = wrm,
                CellID = gpu.CellID,
                n_fluid_dev = nf_dev,
                n_fluid = nf_host,
                host_grid = cl.grid,
                sph_clip = use_sph_clip,
                fastmath,
                always_inline,
                use_graph,
                graph_generation = Int(cl.generation),
                preconditioner,
                check_every = scheme.pcg_check_every,
                incremental = scheme.pressure_incremental,
                incremental_guess_is_zero = inc_guess_is_zero,
                cache_weights = scheme.cache_weights,
                cache_weights_fp16 = scheme.cache_weights_fp16,
                stamp_walls = use_adami,
                mixed_precision = scheme.mixed_precision,
                device_dt = device_dt_step ? dt_device : nothing,
                dt_readback_host = device_dt_step ? dt_host : nothing,
                reassemble_coarse = (cl.nrebuilds != isph_state.coarse_nrebuilds),
                threads,
            )
            isph_state.coarse_nrebuilds = cl.nrebuilds
            if isph_state.ppe.subspace !== nothing
                ws = isph_state.ppe
                last_d = GPUPPE._resident_ppe_preconditioner(precond_id) || isodd(ws.last_pcg_iters) ? ws.d : ws.d_alt
                @cuda threads=ELEMENTWISE_THREADS blocks=cld(n_p, ELEMENTWISE_THREADS) GPUPPE.store_pressure_basis!(
                    ws.subspace.basis, ppe_target, last_d, nf_dev, ws.last_pcg_iters > 0)
            end
            if device_dt_step && batch_slot == 0
                dt = dt_host[1]
                dt_T = T(dt)
                step = HostStep(dt_T, t_cur)
            elseif device_dt_step && scheme.fixed_dt !== nothing
                dt_T = T(scheme.fixed_dt)
            end
            if scheme.pressure_incremental
                # Accumulate pⁿ⁺¹ = pⁿ + δp into ppe_target (pressure_scratch) with optional FS clamping
                @cuda threads=ELEMENTWISE_THREADS blocks=cld(n_p, ELEMENTWISE_THREADS) _isph_add_pressure_increment_kernel!(
                    ppe_target, isph_state.pressure, isph_state.ppe.free_surface, scheme.free_surface, n_p, fuse_difference,
                )
            elseif scheme.free_surface
                # Clamp unphysical tensile/cavitation fluid pressure in free-surface flows
                # (Cummins & Rudman 1999; Lind et al. 2012) before wall extrapolation & projection.
                @cuda threads=ELEMENTWISE_THREADS blocks=cld(n_p, ELEMENTWISE_THREADS) _isph_clamp_negative_pressure_kernel!(
                    ppe_target, n_p,
                )
            end
            # Extrapolate inlet buffer pressure (Neumann + hydrostatic) before wall extrapolation
            if has_open
                GPUPPE.launch_isph_open_inlet_pressure!(
                    ppe_target, gpu.Position, gpu.Type, gpu.GroupMarker,
                    cl.CellStart, cl.grid_dev, kernel, constants, open_cfg;
                    clamp_negative = scheme.free_surface,
                    n_fluid_dev = nf_dev, n_fluid = nf_host, partitioned = cl.partitioned,
                    fastmath, always_inline, threads,
                )
            end
            # Extrapolate wall pressure only when Adami boundary pressure BC is selected.
            # Build `flt_state_post` after the Step 2 cell-list rebuild so `pose.groups` points
            # to the freshly swapped sorted `gpu.GroupMarker`.
            if use_adami
                flt_state_post = floats ? floating_mdbc_state((; gpu, floating), false; fraction = 0.0) : nothing
                use_ws = cl.partitioned && open_cfg === nothing && per === nothing &&
                         length(isph_state.ppe.wall_fluid_stamp) >= length(gpu) &&
                         isph_state.ppe.wall_fluid_stamp_val > Int32(0)
                GPUPPE.launch_adami_wall_pressure!(
                    ppe_target, gpu.Position, gpu.Type, cl.CellStart, cl.grid_dev,
                    kernel, constants;
                    clamp_negative = scheme.free_surface,
                    periodicity = per,
                    Velocity = gpu.Velocity,
                    GroupMarker = gpu.GroupMarker,
                    step = step,
                    motion = motion.active ? motion : nothing,
                    prescribed_motion = rotation,
                    prepared = true,
                    coefficient_slot = 1,
                    floating_state = flt_state_post,
                    CellID = gpu.CellID,
                    n_fluid_dev = nf_dev, n_fluid = nf_host, partitioned = cl.partitioned,
                    sph_clip = use_sph_clip, fastmath, always_inline,
                    wall_stamp = use_ws ? isph_state.ppe.wall_fluid_stamp : nothing,
                    stamp_val = use_ws ? isph_state.ppe.wall_fluid_stamp_val : Int32(0),
                    active_walls = (cl.partitioned && !has_open && per === nothing && !is_sparse(cl)) ? GPUKernels.active_wall_subset(active_walls)[1] : nothing,
                    wall_launch_cap = (cl.partitioned && !has_open && per === nothing && !is_sparse(cl)) ? GPUKernels.active_wall_subset(active_walls)[2] : 0,
                    threads,
                )
            end
            if scheme.pressure_incremental
                if !fuse_difference
                    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n_p, ELEMENTWISE_THREADS) _isph_pressure_diff_kernel!(
                        isph_state.pressure, ppe_target, n_p,
                    )
                end
                isph_state.pressure, isph_state.pressure_scratch = isph_state.pressure_scratch, isph_state.pressure
                isph_state.pressure_history_valid = use_extrapolate
            elseif use_extrapolate
                isph_state.pressure, isph_state.pressure_scratch =
                    isph_state.pressure_scratch, isph_state.pressure
                isph_state.pressure_history_valid = true
            end
        end

        # 4. Pressure-gradient velocity/position projection + pairwise boundary/floating forces
        shift_overflow = do_shift && use_skin && !use_sph_clip && nf_host != 0 ?
            (; out = cl.cell_overflow, ids = gpu.CellID, grid = cl.grid_dev, H = kernel.H,
                n = _isph_overflow_count(cl, gpu, has_active_walls)) : nothing
        @timeit HourGlass "04 ISPH Project & Shift" begin
            project_masks = isph_state.ppe.row_masks_active ? isph_state.ppe.row_masks : nothing
            # Motion needs the host clock in the predictor, but the corrector can
            # still read the device CFL result unless the host clipped the step.
            graph_eligible = use_graph && use_skin && !floats && !has_damp && !need_rebuild
            project_device_dt = scheme.fixed_dt === nothing && !has_dt_diag &&
                                ((device_dt_step && batch_slot > 0) || (graph_eligible && (device_dt_step || dt == dt_base)))
            capture_project_shift = graph_eligible && (project_device_dt || scheme.fixed_dt !== nothing)
            project_dt = project_device_dt ? zero(T) : dt_T
            if capture_project_shift && do_shift && isempty(isph_state.shift)
                isph_state.shift = CUDA.zeros(SVector{D, T}, length(gpu))
            end
            enqueue_project_shift = () -> begin
                if scheme.pressure_incremental
                    # Project fluid particles with δp = pⁿ⁺¹ - pⁿ
                    GPUPPE.launch_ppe_project!(
                        isph_state.acc_proj, isph_state.pressure_scratch, gpu.Position, gpu.Type,
                        cl.CellStart, clip_grid, kernel, T(constants.m₀), T(constants.ρ₀);
                        AccTotal = gpu.Acceleration,
                        pressure_gradient = scheme.pressure_gradient,
                        boundary_pressure_bc = scheme.boundary_pressure_bc,
                        kernel_gradient_renormalization = scheme.kernel_gradient_renormalization,
                        renormalization_min_eigenvalue = scheme.renormalization_min_eigenvalue,
                        accumulate_total = true,
                        GroupMarker = gpu.GroupMarker,
                        open_boundary = open_cfg,
                        periodicity = per,
                        WallCellStart = wcs,
                        WallRowMask = wrm,
                        CellID = gpu.CellID,
                        n_fluid_dev = nf_dev,
                        n_fluid = nf_host,
                    has_active_walls = false,
                    fluid_only = true,
                    free_surface_mask = scheme.free_surface ? isph_state.ppe.free_surface : nothing,
                    _row_masks = project_masks,
                    sph_clip = use_sph_clip,
                    fastmath,
                    always_inline,
                    threads,
                )
                # Evaluate fluid-on-wall pressure forces from full pⁿ⁺¹
                if has_active_walls || boundary_forces
                        GPUPPE.launch_ppe_project!(
                            isph_state.acc_proj, isph_state.pressure, gpu.Position, gpu.Type,
                            cl.CellStart, clip_grid, kernel, T(constants.m₀), T(constants.ρ₀);
                            AccTotal = gpu.Acceleration,
                            pressure_gradient = scheme.pressure_gradient,
                            boundary_pressure_bc = scheme.boundary_pressure_bc,
                            kernel_gradient_renormalization = false,
                            renormalization_min_eigenvalue = scheme.renormalization_min_eigenvalue,
                            boundary_forces,
                            accumulate_total = true,
                            GroupMarker = gpu.GroupMarker,
                            open_boundary = open_cfg,
                            periodicity = per,
                            WallCellStart = wcs,
                            WallRowMask = wrm,
                            CellID = gpu.CellID,
                            n_fluid_dev = nf_dev,
                            n_fluid = nf_host,
                            has_active_walls,
                            wall_only = true,
                            sph_clip = use_sph_clip,
                            fastmath,
                            always_inline,
                            threads,
                        )
                    end
                else
                    GPUPPE.launch_ppe_project!(
                        isph_state.acc_proj, isph_state.pressure, gpu.Position, gpu.Type,
                        cl.CellStart, clip_grid, kernel, T(constants.m₀), T(constants.ρ₀);
                        AccTotal = gpu.Acceleration,
                        pressure_gradient = scheme.pressure_gradient,
                        boundary_pressure_bc = scheme.boundary_pressure_bc,
                        kernel_gradient_renormalization = scheme.kernel_gradient_renormalization,
                        renormalization_min_eigenvalue = scheme.renormalization_min_eigenvalue,
                        boundary_forces,
                        accumulate_total = true,
                        GroupMarker = gpu.GroupMarker,
                        open_boundary = open_cfg,
                        periodicity = per,
                        WallCellStart = wcs,
                        WallRowMask = wrm,
                        CellID = gpu.CellID,
                        n_fluid_dev = nf_dev,
                        n_fluid = nf_host,
                        has_active_walls,
                        free_surface_mask = scheme.free_surface ? isph_state.ppe.free_surface : nothing,
                        _row_masks = project_masks,
                        sph_clip = use_sph_clip,
                        fastmath,
                        always_inline,
                        threads,
                    )
                end
                GPUPPE.launch_isph_corrector_update!(
                    gpu.Position, gpu.Velocity, isph_state.acc_proj, gpu.Type, project_dt;
                    GroupMarker = gpu.GroupMarker, open_boundary = open_cfg,
                    periodicity = per, n_fluid_dev = nf_dev, n_fluid = nf_host,
                    device_dt = project_device_dt ? dt_device : nothing, threads,
                )
                if has_damp
                    launch_damping!(damping, gpu.Position, gpu.Velocity, gpu.Type, step)
                end
                if floats
                    # `launch_floating_update!(..., false)` consumes and clears `floating.force`,
                    # so re-accumulate the step's hydrodynamic force before the corrector update
                    # (`final = true`) to preserve buoyancy, load logs, and cached acceleration.
                    launch_floating_forces!(
                        floating, gpu.Acceleration, gpu.Position, gpu.Type, gpu.GroupMarker,
                        floating.center, constants.m₀, step,
                    )
                    prepare_rigid_stage!(floating, step)
                    launch_floating_update!(floating, step, constants.g, false; cache_derivative = true)
                    solve_rigid_stage!(floating, gpu, cl, kernel, step, false)
                    launch_floating_forces!(
                        floating, gpu.Acceleration, gpu.Position, gpu.Type, gpu.GroupMarker,
                        floating.center, constants.m₀, step,
                    )
                    prepare_rigid_stage!(floating, step)
                    launch_floating_update!(floating, step, constants.g, true)
                    solve_rigid_stage!(floating, gpu, cl, kernel, step, true)
                    launch_floating_particles!(
                        floating, gpu.Position, gpu.Velocity, gpu.Position,
                        gpu.Type, gpu.GroupMarker, step, true;
                        particle_ids = gpu.ID,
                    )
                    if has_ghosts
                        GPUKernels.launch_refresh_floating_ghosts!(
                            gpu, floating_mdbc_pose((; gpu, floating), false), step,
                        )
                    end
                end
                if do_shift
                    isempty(isph_state.shift) && (isph_state.shift = CUDA.zeros(SVector{D, T}, length(gpu)))
                    # The corrector moved particles off their bins; refresh δ before the clipped shift pass.
                    use_sph_clip && _isph_update_cell_overflow!(cl, gpu, kernel.H, has_active_walls)
                    # Reuse `isph_state.acc_proj` as the Taylor velocity-remap scratch buffer
                    # (its lifetime ended in `launch_isph_corrector_update!` above).
                    GPUPPE.launch_isph_shift!(
                        isph_state.shift, isph_state.acc_proj, isph_state.ppe,
                        gpu.Position, gpu.Velocity, gpu.Type,
                        cl.CellStart, clip_grid, kernel, T(constants.m₀), T(constants.ρ₀),
                        shift_coeff, max_shift;
                        _overflow = shift_overflow,
                        free_surface = scheme.free_surface,
                        GroupMarker = gpu.GroupMarker,
                        open_boundary = open_cfg,
                        periodicity = per,
                        WallCellStart = wcs,
                        WallRowMask = wrm,
                        n_fluid_dev = nf_dev,
                        n_fluid = nf_host,
                        sph_clip = use_sph_clip,
                        fastmath,
                        always_inline,
                        threads,
                    )
                end
                if has_open
                    # Inject reserve particles, convert inlet/outlet markers, and retire escaped fluid.
                    launch_open_boundary_events!(open_boundary, gpu, sup, cl, kernel, constants, step)
                    GC.@preserve open_cnt_mem copyto!(open_cnt_host, 1, open_boundary.counters, 1, 1)
                    emitted_now = Int(open_cnt_host[1])
                    if emitted_now != last_emitted
                        _isph_rebuild_cell_list!(
                            gpu, cl, isph_state, kernel.H⁻¹; support = sup, constants, kernel, floating, rotation,
                            logger, time = t_cur + dt, iteration = meta.Iteration + 1,
                            inactive_particles = true, sort_inactive = false,
                        )
                        nf_dev_open = cl.partitioned ? cl.n_fluid_dev : nothing
                        GPUPPE.launch_isph_open_inlet_pressure!(
                            isph_state.pressure, gpu.Position, gpu.Type, gpu.GroupMarker,
                            cl.CellStart, cl.grid_dev, kernel, constants, open_cfg;
                            clamp_negative = scheme.free_surface,
                            n_fluid_dev = nf_dev_open, n_fluid = -1, partitioned = cl.partitioned,
                            fastmath, always_inline, threads,
                        )
                        last_emitted = emitted_now
                    end
                    # Enforce prescribed inlet velocity, extrapolate outlet velocity, and sync Dirichlet p_out.
                    GPUPPE.launch_isph_open_boundary_values!(
                        gpu.Velocity, isph_state.pressure, gpu.Position, gpu.Type, gpu.GroupMarker,
                        cl.CellStart, cl.grid_dev, kernel, constants, open_cfg;
                        partitioned = cl.partitioned, fastmath, always_inline, threads,
                    )
                end
            end

            if capture_project_shift
                project_nf = (cl.partitioned && 0 <= nf_host <= length(gpu)) ? nf_host : length(gpu)
                project_key = (
                    kind = :isph_project_shift,
                    n = length(gpu),
                    launch_nf = project_nf,
                    partitioned = cl.partitioned,
                    incremental = scheme.pressure_incremental,
                    masked = project_masks !== nothing,
                    project_walls = has_active_walls || boundary_forces,
                    has_active_walls, boundary_forces, has_damp, do_shift,
                    pressure_gradient = scheme.pressure_gradient,
                    boundary_pressure_bc = scheme.boundary_pressure_bc,
                    free_surface = scheme.free_surface,
                    kernel_gradient_renormalization = scheme.kernel_gradient_renormalization,
                    sph_clip = use_sph_clip, device_dt_step = project_device_dt, fastmath, always_inline, threads,
                    type_signature = (D, T, typeof(open_cfg), typeof(per), typeof(damping)),
                )
                project_arrays = (
                    isph_state.pressure, isph_state.pressure_scratch, isph_state.acc_proj,
                    isph_state.ppe.free_surface, isph_state.shift, gpu.Position, gpu.Velocity, gpu.Type, gpu.GroupMarker,
                    gpu.Acceleration, gpu.CellID, cl.CellStart, cl.grid_dev, cl.cell_overflow, wcs, wrm, nf_dev, project_masks,
                    project_device_dt ? dt_device : nothing,
                )
                project_parameters = (
                    Int(cl.generation), project_dt, constants.m₀, constants.ρ₀,
                    scheme.pressure_gradient, scheme.boundary_pressure_bc,
                    scheme.kernel_gradient_renormalization, scheme.renormalization_min_eigenvalue,
                    scheme.free_surface, shift_coeff, max_shift, damping, fastmath, always_inline,
                    shift_overflow === nothing ? nothing : (shift_overflow.n, kernel.H),
                )
                _launch_isph_phase_graph!(
                    isph_state.ppe, project_key, project_arrays, project_parameters,
                    enqueue_project_shift,
                )
            else
                enqueue_project_shift()
            end
        end

        if track_overflow && shift_overflow === nothing
            n_chk = _isph_overflow_count(cl, gpu, has_active_walls)
            if n_chk > Int32(0)
                reset_skin_overflow && CUDA.fill!(view(cl.cell_overflow, 1:1), UInt32(0))
                _isph_update_cell_overflow!(cl, gpu, kernel.H, has_active_walls)
            end
        end

        if batch_slot > 0 && batch_slot == batch_size
            batch_time, last_dt = GPUPPE.finish_step_batch!(isph_state.ppe, batch_size, t_cur)
            isph_state.time = device_dt_step ? batch_time : t_cur + dt
            isph_state.dt = last_dt
            dt_T = T(last_dt)
            batch_slot = batch_size = 0
        elseif batch_slot == 0 || !device_dt_step
            isph_state.time = t_cur + dt
            isph_state.dt = dt
        end
        meta.TotalTime = isph_state.time
        meta.CurrentTimeStep = dt_T
        meta.Iteration += 1
        did_step = true
        if has_dt_diag
            clipped = dt < dt_base * (1.0 - 1e-12)
            crit = clipped ? :output : dt_info.criterion
            has_p = !clipped && dt_info.has_particle
            GPUPPE.record_isph_timestep_diagnostic!(
                diagnostics, Int(meta.Iteration), t_cur, dt, crit,
                dt_info.particle_id, has_p,
                dt_info.dt_conv, dt_info.dt_visc, dt_info.dt_force, dt_info.dt_max,
                isph_state.ppe.last_pcg_iters,
                isph_state.ppe.last_rel_res,
                isph_state.ppe.last_free_surface_count,
            )
        end
        state.graph_batches = isph_state.ppe.graph_batches
        state.direct_batches = isph_state.ppe.direct_batches
        state.graph_capture_failures = isph_state.ppe.graph_capture_failures
        isph_state.ppe.graph_capture_error !== nothing &&
            (state.graph_capture_error = isph_state.ppe.graph_capture_error)
        state.readbacks = isph_state.ppe.readbacks
        if meta.GPUClipTimeStepToOutput && abs(stop_deadline - isph_state.time) <= 1e-12 * max(1.0, abs(stop_deadline))
            isph_state.time = stop_deadline
            meta.TotalTime = stop_deadline
            break
        end
    end

    batch_slot == 0 || error("ISPH frame ended with an unfinished step batch")
    if store_kernel && did_step
        @timeit HourGlass "05 ISPH Kernel Output" begin
            GPUPPE.launch_isph_kernel_output!(
                gpu.Kernel, gpu.KernelGradient, gpu.Position, gpu.Type,
                cl.CellStart, cl.grid_dev, kernel;
                periodicity = per,
                WallCellStart = cl.partitioned ? cl.WallCellStart : nothing,
                always_inline,
                threads,
            )
        end
    end

    finally
        open_cnt_mem !== nothing && CUDA.free(open_cnt_mem)
    end
    return nothing
end
