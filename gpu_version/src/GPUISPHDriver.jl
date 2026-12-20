# Included in SPHCellList. Matrix-free GPU ISPH (Pressure Poisson Equation) driver.

mutable struct ISPHRuntimeState{D, T}
    ppe::GPUPPE.PPEWorkspace{T}
    pressure::CuVector{T}
    pressure_scratch::CuVector{T}
    acc_proj::CuVector{SVector{D, T}}
    shift::CuVector{SVector{D, T}}
    time::Float64
    dt::Float64
    initialized::Bool
    coarse_nrebuilds::Int
end

function allocate_isph_state(
    @nospecialize(gpu::GPUParticles{D, T}),
    @nospecialize(viscosity);
    @nospecialize(initial_pressure = nothing),
    shifting::Bool = true,
) where {D, T}
    n = length(gpu)
    ppe = GPUPPE.PPEWorkspace{T}(n; sps = viscosity isa LaminarSPS)
    pressure = if initial_pressure === nothing
        CUDA.zeros(T, n)
    else
        length(initial_pressure) == n || throw(DimensionMismatch(
            "Initial ISPH pressure length ($(length(initial_pressure))) must match particle count ($n).",
        ))
        eltype(initial_pressure) === T ? CuVector{T}(initial_pressure) : CuVector{T}(T.(initial_pressure))
    end
    pressure_scratch = CUDA.zeros(T, n)
    acc_proj = CUDA.zeros(SVector{D, T}, n)
    shift = CUDA.zeros(SVector{D, T}, shifting ? n : 0)
    return ISPHRuntimeState{D, T}(ppe, pressure, pressure_scratch, acc_proj, shift, 0.0, 0.0, false, -1)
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
) where {T}
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i <= n || return nothing
    @inbounds begin
        if clamp_fs && free_surface_mask[i] == UInt8(1)
            p_new[i] = zero(T)
        else
            val = p_old[i] + p_new[i]
            p_new[i] = (clamp_fs && val < zero(T)) ? zero(T) : val
        end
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
    ov = zero(T)
    if i <= n
        grid = load_grid(gridarg)
        c = @inbounds CellID[i]
        if c > Int32(1)
            s = cell_size(grid, H)
            pc = pos_cell(@inbounds(Position[i]), c, grid, s)
            ov = cell_overflow_distance(pc.rel, s)
        end
    end
    block_update_cell_overflow!(cell_overflow, ov, Int32(1))
    return nothing
end

function _reorder_isph_pressure!(isph_state::ISPHRuntimeState, perm::CuVector{Int32})
    n = Int32(length(isph_state.pressure))
    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n, ELEMENTWISE_THREADS) gather_kernel!(
        perm, (isph_state.pressure,), (isph_state.pressure_scratch,), n,
    )
    isph_state.pressure, isph_state.pressure_scratch = isph_state.pressure_scratch, isph_state.pressure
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
) where {D, T}
    scheme = meta.TimeSteppingMode::ISPHTimeStepping
    HourGlass = meta.HourGlass
    threads = Int(meta.GPUInteractionThreads)
    TP = eltype(eltype(gpu.Position))
    per = cl.periodicity === nothing ? nothing : convert(AbstractPeriodicBoundary{D, TP}, cl.periodicity)
    floats = floating !== nothing && floating.active
    has_ext = external_forces !== nothing && !isempty(external_forces)
    has_damp = damping !== nothing && !isempty(damping)
    has_open = open_boundary !== nothing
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
    # GPUPPE's spherical row clipping assumes zero cell-face overflow; disable it when reusing cells via skin.
    use_sph_clip = !use_skin && D == 3 && meta.GPUSphericalRowClip && per === nothing && meta.GPUCellSubdivision >= 2
    has_active_walls = boundary_forces || floats || motion.active || rotation !== nothing

    if cl.nrebuilds == 0
        @timeit HourGlass "00 ISPH Init CellList" begin
            rebuild_cell_list!(
                gpu, cl, kernel.H⁻¹; support = sup, constants, kernel, floating, rotation,
                logger, time = meta.TotalTime, iteration = meta.Iteration,
                inactive_particles = has_open, sort_inactive = !has_open,
            )
            _reorder_isph_pressure!(isph_state, cl.Perm)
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
    spring_dt_lim = (floats && isfinite(floating.spring_dt)) ? Float64(floating.spring_dt) : Inf

    if !isph_state.initialized
        isph_state.time = Float64(meta.TotalTime)
        dt0 = GPUPPE.compute_isph_dt(
            isph_state.ppe, gpu.Velocity, gpu.Acceleration, gpu.Type,
            kernel, constants, viscosity, scheme; threads,
        )
        dt0 = min(dt0, spring_dt_lim)
        if rigid_ctrl !== nothing
            @cuda threads=1 blocks=1 _isph_rigid_dt_kernel!(rigid_dt_dev, rigid_ctrl, T(dt0))
            copyto!(rigid_dt_host, rigid_dt_dev)
            if isfinite(rigid_dt_host[1]) && rigid_dt_host[1] > 0.0
                dt0 = min(dt0, rigid_dt_host[1])
            end
        end
        isph_state.dt = dt0
        isph_state.initialized = true
    end

    frame_deadline = Float64(next_output_time(meta))
    stop_deadline = min(frame_deadline, sample_deadline)
    shift_coeff = T(scheme.shifting_strength * Float64(kernel.h)^2)
    max_shift = T(scheme.max_shift_fraction * Float64(constants.dx))
    do_shift = scheme.shifting_strength > 0.0 && scheme.max_shift_fraction > 0.0
    use_adami = scheme.boundary_pressure_bc === :adami
    last_emitted = has_open ? Int(Array(open_boundary.counters)[1]) : 0
    has_dt_diag = diagnostics isa GPUPPE.ISPHTimestepDiagnostics
    did_step = false

    while isph_state.time < stop_deadline
        if has_dt_diag
            dt_base, dt_info = GPUPPE.compute_isph_dt_with_diagnostics(
                isph_state.ppe, diagnostics, gpu.Velocity, gpu.Acceleration, gpu.Type, gpu.ID,
                kernel, constants, viscosity, scheme; threads,
            )
        else
            dt_base = GPUPPE.compute_isph_dt(
                isph_state.ppe, gpu.Velocity, gpu.Acceleration, gpu.Type,
                kernel, constants, viscosity, scheme; threads,
            )
            dt_info = nothing
        end
        dt_base = min(dt_base, spring_dt_lim)
        if rigid_ctrl !== nothing
            @cuda threads=1 blocks=1 _isph_rigid_dt_kernel!(rigid_dt_dev, rigid_ctrl, T(dt_base))
            copyto!(rigid_dt_host, rigid_dt_dev)
            if isfinite(rigid_dt_host[1]) && rigid_dt_host[1] > 0.0
                dt_base = min(dt_base, rigid_dt_host[1])
            end
        end
        rem = stop_deadline - isph_state.time
        dt = (meta.GPUClipTimeStepToOutput || sample_deadline < frame_deadline) ? min(dt_base, rem) : dt_base
        if dt <= 0.0
            break
        end
        dt_T = T(dt)
        t_cur = isph_state.time
        step = HostStep(dt_T, t_cur)

        # 1. Viscous + gravity + external-force predictor (also accumulates fluid-on-wall viscous forces)
        @timeit HourGlass "01 ISPH Predictor" begin
            wcs_pre = cl.partitioned ? cl.WallCellStart : nothing
            wrm_pre = (cl.partitioned && !isempty(cl.WallRowMask)) ? cl.WallRowMask : nothing
            nf_dev_pre = cl.partitioned ? cl.n_fluid_dev : nothing
            nf_host_pre = (cl.partitioned && !has_open && cl.n_fluid >= 0) ? cl.n_fluid : -1
            flt_state_pre = floats ? floating_mdbc_state((; gpu, floating), false; fraction = 0.0) : nothing
            GPUPPE.launch_isph_viscous!(
                gpu.Acceleration, isph_state.ppe, gpu.Position, gpu.Velocity, gpu.Type,
                cl.CellStart, cl.grid_dev, kernel, constants, viscosity;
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
                threads,
            )
            if has_ext
                launch_external_forces!(
                    external_forces, gpu.Acceleration, gpu.Position, gpu.Velocity,
                    gpu.Type, gpu.GroupMarker, step, constants.g,
                )
            end
            if scheme.pressure_incremental
                # Van Kan (1986) 2nd-order pressure-incremental predictor: include -∇pⁿ / ρ₀
                GPUPPE.launch_ppe_project!(
                    isph_state.acc_proj, isph_state.pressure, gpu.Position, gpu.Type,
                    cl.CellStart, cl.grid_dev, kernel, T(constants.m₀), T(constants.ρ₀);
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
                    sph_clip = use_sph_clip,
                    fastmath,
                    always_inline,
                    threads,
                )
            end
            GPUPPE.launch_isph_predictor_update!(
                gpu.Position, gpu.Velocity, gpu.Acceleration, gpu.Type, dt_T;
                GroupMarker = gpu.GroupMarker, open_boundary = open_cfg,
                periodicity = per, n_fluid_dev = nf_dev_pre, n_fluid = nf_host_pre, threads,
            )
            # Advance prescribed moving/rotating bodies to t + dt
            if rotation !== nothing
                launch_rotation!(
                    rotation, gpu.Position, gpu.Velocity, gpu.Type, gpu.GroupMarker, gpu.ID, step;
                    fraction = 1.0,
                )
            end
            if motion.active
                # motion_kernel! integrates by step_dt/2; pass 2*dt at t + 0.5*dt for full step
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

        # 2. Rebuild cell list at intermediate positions x* (and reorder ISPH pressure!),
        # or reuse the existing cell list & captured PPE graphs while max cell-face overflow < GPURebuildSkin * H.
        @timeit HourGlass "02 ISPH CellList" begin
            need_rebuild = true
            if use_skin
                CUDA.fill!(view(cl.cell_overflow, 1:1), UInt32(0))
                n_chk = (cl.partitioned && !has_active_walls && cl.n_fluid >= 0) ? Int32(cl.n_fluid) : Int32(length(gpu))
                if n_chk > Int32(0)
                    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n_chk, ELEMENTWISE_THREADS) _isph_cell_overflow_kernel!(
                        cl.cell_overflow, gpu.Position, gpu.CellID, cl.grid_dev, kernel.H, n_chk,
                    )
                    CUDA.copyto!(ov_host, 1, cl.cell_overflow, 1, 1)
                    need_rebuild = reinterpret(Float32, ov_host[1]) >= skin_limit
                else
                    need_rebuild = false
                end
            end
            if need_rebuild
                rebuild_cell_list!(
                    gpu, cl, kernel.H⁻¹; support = sup, constants, kernel, floating, rotation,
                    logger, time = t_cur + dt, iteration = meta.Iteration + 1,
                    inactive_particles = has_open, sort_inactive = !has_open,
                )
                _reorder_isph_pressure!(isph_state, cl.Perm)
            end
        end

        # Refresh partitioned handles after rebuild (CellStart/WallCellStart may have grown)
        wcs = cl.partitioned ? cl.WallCellStart : nothing
        wrm = (cl.partitioned && !isempty(cl.WallRowMask)) ? cl.WallRowMask : nothing
        nf_dev = cl.partitioned ? cl.n_fluid_dev : nothing
        nf_host = (cl.partitioned && !has_open && cl.n_fluid >= 0) ? cl.n_fluid : -1

        # 3. Matrix-free GPU PPE solve (warm-started from reordered pressure, or zero-guessed δp for Van Kan)
        @timeit HourGlass "03 ISPH PPE Solve" begin
            ppe_target = if scheme.pressure_incremental
                CUDA.fill!(isph_state.pressure_scratch, zero(T))
                isph_state.pressure_scratch
            else
                isph_state.pressure
            end
            GPUPPE.solve_ppe!(
                ppe_target, isph_state.ppe, gpu.Position, gpu.Velocity, gpu.Type,
                cl.CellStart, cl.grid_dev, kernel, constants, dt_T;
                rtol = scheme.rtol,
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
                preconditioner = scheme.preconditioner,
                check_every = scheme.pcg_check_every,
                incremental = scheme.pressure_incremental,
                reassemble_coarse = (cl.nrebuilds != isph_state.coarse_nrebuilds),
                threads,
            )
            isph_state.coarse_nrebuilds = cl.nrebuilds
            n_p = Int32(length(isph_state.pressure))
            if scheme.pressure_incremental
                # Accumulate pⁿ⁺¹ = pⁿ + δp into ppe_target (pressure_scratch) with optional FS clamping
                @cuda threads=ELEMENTWISE_THREADS blocks=cld(n_p, ELEMENTWISE_THREADS) _isph_add_pressure_increment_kernel!(
                    ppe_target, isph_state.pressure, isph_state.ppe.free_surface, scheme.free_surface, n_p,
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
            # Extrapolate wall pressure for Adami BC (or smooth boundary Pressure visualization),
            # including moving/floating wall-acceleration term -ρ₀ a_w ⋅ x_wf.
            # Build `flt_state_post` after the Step 2 cell-list rebuild so `pose.groups` points
            # to the freshly swapped sorted `gpu.GroupMarker`.
            flt_state_post = floats ? floating_mdbc_state((; gpu, floating), false; fraction = 0.0) : nothing
            use_ws = cl.partitioned && open_cfg === nothing && per === nothing &&
                     length(isph_state.ppe.wall_fluid_stamp) >= length(gpu) &&
                     isph_state.ppe.wall_fluid_stamp_val > Int32(0)
            GPUPPE.launch_adami_wall_pressure!(
                ppe_target, gpu.Position, gpu.Type, cl.CellStart, cl.grid_dev,
                kernel, constants;
                clamp_negative = scheme.free_surface && use_adami,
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
                threads,
            )
            if scheme.pressure_incremental
                # Compute exact increment δp = pⁿ⁺¹ - pⁿ (including wall/FS BCs) into pressure, then swap
                # so isph_state.pressure holds pⁿ⁺¹ and isph_state.pressure_scratch holds δp.
                @cuda threads=ELEMENTWISE_THREADS blocks=cld(n_p, ELEMENTWISE_THREADS) _isph_pressure_diff_kernel!(
                    isph_state.pressure, ppe_target, n_p,
                )
                isph_state.pressure, isph_state.pressure_scratch = isph_state.pressure_scratch, isph_state.pressure
            end
        end

        # 4. Pressure-gradient velocity/position projection + pairwise boundary/floating forces
        @timeit HourGlass "04 ISPH Project & Shift" begin
            if scheme.pressure_incremental
                # Project fluid particles with δp = pⁿ⁺¹ - pⁿ
                GPUPPE.launch_ppe_project!(
                    isph_state.acc_proj, isph_state.pressure_scratch, gpu.Position, gpu.Type,
                    cl.CellStart, cl.grid_dev, kernel, T(constants.m₀), T(constants.ρ₀);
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
                    WallCellStart = wcs,
                    WallRowMask = wrm,
                    CellID = gpu.CellID,
                    n_fluid_dev = nf_dev,
                    n_fluid = nf_host,
                    has_active_walls = false,
                    fluid_only = true,
                    sph_clip = use_sph_clip,
                    fastmath,
                    always_inline,
                    threads,
                )
                # Evaluate fluid-on-wall/floating pressure forces from full pⁿ⁺¹
                if has_active_walls || boundary_forces
                    GPUPPE.launch_ppe_project!(
                        isph_state.acc_proj, isph_state.pressure, gpu.Position, gpu.Type,
                        cl.CellStart, cl.grid_dev, kernel, T(constants.m₀), T(constants.ρ₀);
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
                    cl.CellStart, cl.grid_dev, kernel, T(constants.m₀), T(constants.ρ₀);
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
                    sph_clip = use_sph_clip,
                    fastmath,
                    always_inline,
                    threads,
                )
            end
            GPUPPE.launch_isph_corrector_update!(
                gpu.Position, gpu.Velocity, isph_state.acc_proj, gpu.Type, dt_T;
                GroupMarker = gpu.GroupMarker, open_boundary = open_cfg,
                periodicity = per, n_fluid_dev = nf_dev, n_fluid = nf_host, threads,
            )
            if has_damp
                launch_damping!(damping, gpu.Position, gpu.Velocity, gpu.Type, step)
            end
            if floats
                # `launch_floating_update!(..., false)` consumes and clears `floating.force`,
                # so re-accumulate the step's hydrodynamic force before the corrector update
                # (`final = true`) to preserve buoyancy, load logs, and cached `floating.acceleration`.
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
                # Reuse `isph_state.acc_proj` as the Taylor velocity-remap scratch buffer
                # (its lifetime ended in `launch_isph_corrector_update!` above).
                GPUPPE.launch_isph_shift!(
                    isph_state.shift, isph_state.acc_proj, isph_state.ppe,
                    gpu.Position, gpu.Velocity, gpu.Type,
                    cl.CellStart, cl.grid_dev, kernel, T(constants.m₀), T(constants.ρ₀),
                    shift_coeff, max_shift;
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
                emitted_now = Int(Array(open_boundary.counters)[1])
                if emitted_now != last_emitted
                    rebuild_cell_list!(
                        gpu, cl, kernel.H⁻¹; support = sup, constants, kernel, floating, rotation,
                        logger, time = t_cur + dt, iteration = meta.Iteration + 1,
                        inactive_particles = true, sort_inactive = false,
                    )
                    _reorder_isph_pressure!(isph_state, cl.Perm)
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

        isph_state.time = t_cur + dt
        isph_state.dt = dt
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
        state.readbacks = isph_state.ppe.readbacks
        if meta.GPUClipTimeStepToOutput && abs(stop_deadline - isph_state.time) <= 1e-12 * max(1.0, abs(stop_deadline))
            isph_state.time = stop_deadline
            meta.TotalTime = stop_deadline
            break
        end
    end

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

    return nothing
end
