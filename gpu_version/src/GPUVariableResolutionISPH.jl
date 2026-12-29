# Included in VariableResolution. Coupled two-domain matrix-free GPU ISPH
# (Pressure Poisson Equation) across coarse and fine VariableResolution domains.
#
# Coupling strategy:
# - Buffer particles receive 1st-order MLS (with Shepard fallback) reconstructions
#   of (Density, Pressure, Velocity) from the donor domain's owned fluid particles.
# - Each timestep performs Multiplicative Alternating Schwarz over the overlapping
#   coarse/fine domains: buffer fluid particles act as inhomogeneous Dirichlet
#   pressure boundaries (`p = p_buf`) moved to the RHS of the symmetric positive
#   definite matrix-free PPE operator, reusing GPUPPE's fused zero-allocation PCG,
#   preconditioners (:jacobi, :chebyshev, :multigrid), and CUDA graph replay.
# - Incompressible interface mass flux emits particles carrying MLS-reconstructed
#   (Velocity, Density, Pressure) while retiring escaped/nonfinite particles.

struct VRISPHDomain{DOM, T, D}
    base::DOM
    ppe::GPUPPE.PPEWorkspace{T}
    pressure::CuVector{T}
    pressure_scratch::CuVector{T}
    b_base::CuVector{T}
    diag_base::CuVector{T}
    fs_phys::CuVector{UInt8}
    p_buf::CuVector{T}
    acc_proj::CuVector{SVector{D, T}}
    shift::CuVector{SVector{D, T}}
    schwarz_diff::CuVector{Float64}
    schwarz_diff_host::Vector{Float64}
    mean_buf::CuVector{Float64}
    mean_buf_host::Vector{Float64}
end

function make_vr_isph_domain(base::ResolutionDomain, viscosity, ::Type{T}, ::Val{D}; shifting::Bool = true) where {T, D}
    n = length(base.particles)
    acc_proj = CUDA.zeros(SVector{D, T}, n)
    shift = CUDA.zeros(SVector{D, T}, shifting ? n : 0)
    ppe = GPUPPE.PPEWorkspace{T}(n; sps = viscosity isa LaminarSPS, scratch_pools = (acc_proj, shift, base.cells.ReorderScratch))
    return VRISPHDomain(
        base,
        ppe,
        CUDA.zeros(T, n),
        CUDA.zeros(T, n),
        CUDA.zeros(T, n),
        CUDA.ones(T, n),
        CUDA.zeros(UInt8, n),
        CUDA.zeros(T, n),
        acc_proj,
        shift,
        CUDA.zeros(Float64, 2),
        zeros(Float64, 2),
        CUDA.zeros(Float64, 2),
        zeros(Float64, 2),
    )
end

function _reorder_vr_isph_pressure!(vd::VRISPHDomain, perm::CuVector{Int32})
    n = Int32(length(vd.pressure))
    @cuda threads=256 blocks=cld(n, 256) GPUCellGrid.gather_kernel!(
        perm, (vd.pressure,), (vd.pressure_scratch,), n,
    )
    copyto!(vd.pressure, vd.pressure_scratch)
    return nothing
end

function _rebuild_vr_isph_domain!(vd::VRISPHDomain)
    d = vd.base
    d.cells.frozen_total = max(1, d.cells.frozen_total)
    rebuild_cell_list!(
        d.particles, d.cells, d.kernel.H⁻¹;
        support = nothing, kernel = d.kernel, constants = d.constants,
        boundary_mode = d.boundary_mode, discard_acceleration = false,
        inactive_particles = true, sort_inactive = false,
    )
    _reorder_vr_isph_pressure!(vd, d.cells.Perm)
    return nothing
end

"First-order MLS reconstruction of `(Density, Pressure, Velocity...)` from owned donor fluid particles."
@inline function reconstruct_isph_state(
    query::SVector{D}, position, velocity, density, pressure, types, starts, gridarg,
    kernel, constants, limits, fine, wall_starts = nothing, ::Val{NeedSat} = Val(true),
) where {D, NeedSat}
    grid = load_grid(gridarg)
    coordinates = cell_coords(query, bin_scale(grid, kernel.H⁻¹))
    T = eltype(density)
    N = D + 1
    M = D + 2
    empty_value = SVector{M, Float64}(Float64(constants.ρ₀), 0.0, Tuple(zero(query))...)
    in_grid(grid, coordinates) || return (empty_value, false, 0.0, Inf)
    cell = linear_cell(grid, coordinates)
    m0 = constants.m₀
    rho0 = constants.ρ₀
    h_inv = kernel.h⁻¹
    H2 = kernel.H²
    fz_start = @inbounds wall_starts === nothing ? (starts[Int32(2)] + Int32(1)) : Int32(1)

    matrix = zero(SMatrix{N, N, T, N * N})
    rhs = zero(SMatrix{N, M, T, N * M})
    saturation = zero(T)
    nearest = T(Inf)

    for row in cell_rows(grid)
        first, last = row_range(grid, starts, cell, row)
        first = max(first, fz_start)
        @inbounds for j in first:last
            kind = types[j]
            kind == Frozen && continue
            disp64 = query - SVector{D, Float64}(position[j])
            displacement = SVector{D, T}(disp64)
            distance_squared = dot(displacement, displacement)
            distance_squared <= H2 || continue
            d = CUDA.sqrt(distance_squared)
            q = d * h_inv
            if wall_starts === nothing && (is_wall(kind) || kind == Floating)
                if NeedSat
                    gradient = ∇Wᵢⱼ(kernel, q, displacement, d)
                    saturation -= (m0 / rho0) * dot(displacement, gradient)
                end
            elseif kind == Fluid && !buffer_particle(position[j], limits, fine)
                vj = velocity[j]
                rhoj = density[j]
                pj = pressure[j]
                volume = m0 / rho0
                if NeedSat
                    gradient = ∇Wᵢⱼ(kernel, q, displacement, d)
                    saturation -= volume * dot(displacement, gradient)
                    nearest = min(nearest, distance_squared)
                end
                basis = SVector{N, T}(one(T), Tuple(-displacement * h_inv)...)
                val = SVector{M, T}(rhoj - rho0, pj, Tuple(vj)...)
                weight = volume * Wᵢⱼ(kernel, q)
                wb = weight * basis
                matrix += wb * transpose(basis)
                rhs += wb * transpose(val)
            end
        end
    end

    if NeedSat && wall_starts !== nothing
        wstarts = resolve_wall_cell_start(wall_starts, grid)
        wfz = @inbounds wstarts[Int32(2)] + Int32(1)
        vol_wall = m0 / rho0
        for row in cell_rows(grid)
            first, last = row_range(grid, wstarts, cell, row)
            first = max(first, wfz)
            @inbounds for j in first:last
                kind = types[j]
                (is_wall(kind) || kind == Floating) || continue
                displacement = SVector{D, T}(query - SVector{D, Float64}(position[j]))
                distance_squared = dot(displacement, displacement)
                distance_squared <= H2 || continue
                d = CUDA.sqrt(distance_squared)
                q = d * h_inv
                gradient = ∇Wᵢⱼ(kernel, q, displacement, d)
                saturation -= vol_wall * dot(displacement, gradient)
            end
        end
    end

    shepard = Float64(matrix[1, 1])
    shepard > 0.05 || return (empty_value, false, Float64(saturation), Float64(nearest))
    rhs64 = SMatrix{N, M, Float64, N * M}(rhs)
    mat64 = SMatrix{N, N, Float64, N * N}(matrix)
    value = rhs64[1, :] / shepard
    d_mat, cof1 = _mls_det_and_e1(mat64)
    if abs(d_mat) > 1e-8 * shepard^N
        weights = cof1 / d_mat
        reconstructed = transpose(rhs64) * weights
        rho_rec = reconstructed[1] + Float64(rho0)
        if all(isfinite, reconstructed) && 0.1 * Float64(rho0) < rho_rec < 2.0 * Float64(rho0)
            value = reconstructed
        end
    end
    final_val = setindex(value, value[1] + Float64(rho0), 1)
    return (final_val, true, Float64(saturation), Float64(nearest))
end

@inline function reconstructed_isph_velocity(value, ::Type{SVector{D, T}}) where {D, T}
    return SVector{D, T}(ntuple(d -> T(value[d + 2]), Val(D)))
end

function vr_isph_reconstruct_buffers_kernel!(
    position, velocity, density, pressure_dst, types,
    source_position, source_velocity, source_density, source_pressure, source_types,
    starts, grid, kernel, constants, limits, source_limits, origin_delta, fine, source_fine, n,
    source_wall_starts, diff_stats,
    ::Val{UpdateVelRho}, ::Val{UpdatePressure}, clamp_neg_p::Bool,
) where {UpdateVelRho, UpdatePressure}
    i = thread_index()
    diff_sq = 0.0
    p_sq = 0.0
    D = length(eltype(position))
    if i <= n
        @inbounds if types[i] == Fluid && buffer_particle(position[i], limits, fine)
            query = SVector{D, Float64}(position[i]) + origin_delta
            value, valid, _, _ = reconstruct_isph_state(
                query, source_position, source_velocity, source_density, source_pressure,
                source_types, starts, grid, kernel, constants, source_limits, source_fine,
                source_wall_starts, Val(false),
            )
            if valid
                if UpdateVelRho
                    density[i] = eltype(density)(value[1])
                    velocity[i] = reconstructed_isph_velocity(value, eltype(velocity))
                end
                if UpdatePressure
                    p_new = eltype(pressure_dst)(clamp_neg_p ? max(0.0, value[2]) : value[2])
                    if diff_stats !== nothing
                        dp = Float64(p_new) - Float64(pressure_dst[i])
                        diff_sq = dp * dp
                        p_sq = Float64(p_new) * Float64(p_new)
                    end
                    pressure_dst[i] = p_new
                end
            end
        end
    end
    if diff_stats !== nothing
        s_diff, s_p = GPUPPE._block_sum_2f64(diff_sq, p_sq)
        if threadIdx().x == Int32(1)
            s_diff != 0.0 && CUDA.atomic_add!(pointer(diff_stats, 1), s_diff)
            s_p != 0.0 && CUDA.atomic_add!(pointer(diff_stats, 2), s_p)
        end
    end
    return nothing
end

function vr_isph_predictor_update_kernel!(
    position::CuDeviceVector{SVector{D, TP}},
    velocity::CuDeviceVector{SVector{D, T}},
    acc::CuDeviceVector{SVector{D, T}},
    types, limits, fine::Bool, dt::T, n::Int32,
) where {D, T, TP}
    i = thread_index()
    i <= n || return nothing
    @inbounds if types[i] == Fluid
        xi = position[i]
        if buffer_particle(xi, limits, fine)
            position[i] = xi + SVector{D, TP}(dt * velocity[i])
        else
            vi = velocity[i] + dt * acc[i]
            velocity[i] = vi
            position[i] = xi + SVector{D, TP}(dt * vi)
        end
    end
    return nothing
end

function vr_isph_corrector_update_kernel!(
    position::CuDeviceVector{SVector{D, TP}},
    velocity::CuDeviceVector{SVector{D, T}},
    acc_proj::CuDeviceVector{SVector{D, T}},
    types, limits, fine::Bool, dt::T, n::Int32,
) where {D, T, TP}
    i = thread_index()
    i <= n || return nothing
    @inbounds if types[i] == Fluid
        xi = position[i]
        if !buffer_particle(xi, limits, fine)
            ap = acc_proj[i]
            velocity[i] = velocity[i] + dt * ap
            position[i] = xi + SVector{D, TP}((T(0.5) * dt * dt) * ap)
        end
    end
    return nothing
end

function vr_isph_zero_buffer_shift_kernel!(shift, vel_shift, position, types, limits, fine::Bool, n::Int32)
    i = thread_index()
    i <= n || return nothing
    @inbounds if types[i] == Fluid && buffer_particle(position[i], limits, fine)
        shift[i] = zero(eltype(shift))
        vel_shift[i] = zero(eltype(vel_shift))
    end
    return nothing
end

function vr_isph_dirichlet_rhs_kernel!(
    b::CuDeviceVector{T},
    diag::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    pressure::CuDeviceVector{T},
    b_base::CuDeviceVector{T},
    diag_base::CuDeviceVector{T},
    fs_phys::CuDeviceVector{UInt8},
    p_buf::CuDeviceVector{T},
    position::CuDeviceVector{SVector{D, TP}},
    types,
    cell_start::CuDeviceVector{Int32},
    cell_id,
    n_fluid_dev,
    gridarg,
    kernel::SPHKernelInstance{<:Any, D, T},
    neg2_vol0::T,
    limits,
    fine::Bool,
    stats_scalars::CuDeviceVector{T},
    stats_flags::CuDeviceVector{Int32},
    ::Val{Partitioned},
) where {D, T, TP, Partitioned}
    i = thread_index()
    n_tot = length(position) % Int32
    n_lim = Partitioned ? (@inbounds n_fluid_dev[1]) : n_tot
    b_contrib = zero(T)
    ndir_contrib = Int32(0)
    nfl_contrib = Int32(0)
    nfs_contrib = Int32(0)

    if i <= n_tot
        @inbounds begin
            is_fl = Partitioned ? (i <= n_lim) : (types[i] == Fluid)
            if !is_fl
                b[i] = zero(T)
                diag[i] = one(T)
                free_surface[i] = UInt8(0)
                pressure[i] = zero(T)
            else
                xi = position[i]
                if buffer_particle(xi, limits, fine)
                    b[i] = zero(T)
                    diag[i] = one(T)
                    free_surface[i] = UInt8(3)
                    pressure[i] = zero(T)
                    ndir_contrib = Int32(1)
                elseif fs_phys[i] != UInt8(0)
                    b[i] = zero(T)
                    diag[i] = one(T)
                    free_surface[i] = UInt8(1)
                    pressure[i] = zero(T)
                    ndir_contrib = Int32(1)
                    nfs_contrib = Int32(1)
                else
                    grid = load_grid(gridarg)
                    c = cell_id !== nothing ? cell_id[i] : linear_cell(grid, cell_coords(xi, bin_scale(grid, TP(kernel.H⁻¹))))
                    fz_start = Partitioned ? Int32(1) : (cell_start[Int32(2)] + Int32(1))
                    buf_rhs = zero(T)
                    for row in cell_rows(grid)
                        jlo, jhi = row_range(grid, cell_start, c, row)
                        Partitioned || (jlo = max(jlo, fz_start))
                        for j in jlo:jhi
                            j == i && continue
                            if !Partitioned
                                types[j] == Fluid || continue
                            end
                            xj = position[j]
                            buffer_particle(xj, limits, fine) || continue
                            xij = SVector{D, T}(xi - xj)
                            d2 = sum(abs2, xij)
                            (zero(T) < d2 < kernel.H²) || continue
                            w = GPUPPE._ppe_pair_weight(kernel, xij, d2, neg2_vol0)
                            buf_rhs += w * p_buf[j]
                        end
                    end
                    rhs = b_base[i] + buf_rhs
                    b[i] = rhs
                    diag[i] = diag_base[i]
                    free_surface[i] = UInt8(0)
                    b_contrib = rhs
                    nfl_contrib = Int32(1)
                end
            end
        end
    end

    sb, sd, sf, ss = GPUPPE._block_sum_rhs_stats(b_contrib, ndir_contrib, nfl_contrib, nfs_contrib)
    if threadIdx().x == Int32(1)
        sb != zero(T) && GPUPPE._red_add_pcg!(stats_scalars, GPUPPE.SC_SUM, sb)
        sd != Int32(0) && CUDA.atomic_add!(pointer(stats_flags, GPUPPE.FL_N_DIR), sd)
        sf != Int32(0) && CUDA.atomic_add!(pointer(stats_flags, GPUPPE.FL_N_FLUID), sf)
        ss != Int32(0) && CUDA.atomic_add!(pointer(stats_flags, GPUPPE.FL_N_FS), ss)
    end
    return nothing
end

function vr_isph_restore_buffer_pressure_kernel!(
    pressure::CuDeviceVector{T},
    free_surface::CuDeviceVector{UInt8},
    p_buf::CuDeviceVector{T},
    fs_phys::CuDeviceVector{UInt8},
    n::Int32,
) where {T}
    i = thread_index()
    i <= n || return nothing
    @inbounds if free_surface[i] == UInt8(3)
        pressure[i] = p_buf[i]
        free_surface[i] = fs_phys[i]
    end
    return nothing
end

function vr_isph_owned_pressure_sum_kernel!(
    out::CuDeviceVector{Float64},
    pressure::CuDeviceVector{T},
    position::CuDeviceVector{SVector{D, TP}},
    types, limits, fine::Bool, n::Int32,
) where {D, T, TP}
    i = thread_index()
    ps = 0.0
    cnt = 0.0
    if i <= n
        @inbounds if types[i] == Fluid && !buffer_particle(position[i], limits, fine)
            ps = Float64(pressure[i])
            cnt = 1.0
        end
    end
    s_p, s_c = GPUPPE._block_sum_2f64(ps, cnt)
    if threadIdx().x == Int32(1)
        s_p != 0.0 && CUDA.atomic_add!(pointer(out, 1), s_p)
        s_c != 0.0 && CUDA.atomic_add!(pointer(out, 2), s_c)
    end
    return nothing
end

function vr_isph_subtract_mean_pressure_kernel!(pressure::CuDeviceVector{T}, types, mean_p::T, n::Int32) where {T}
    i = thread_index()
    i <= n || return nothing
    @inbounds if types[i] == Fluid
        pressure[i] -= mean_p
    end
    return nothing
end

function vr_isph_clamp_negative_pressure_kernel!(pressure::CuDeviceVector{T}, n::Int32) where {T}
    i = thread_index()
    i <= n || return nothing
    @inbounds if pressure[i] < zero(T)
        pressure[i] = zero(T)
    end
    return nothing
end

function vr_isph_retire_particles_kernel!(position, velocity, density, pressure, types, events, limits, fine, n)
    i = thread_index()
    i > n && return nothing
    @inbounds if types[i] == Fluid
        nonfinite = !all(isfinite, position[i]) || !all(isfinite, velocity[i]) ||
                    !isfinite(density[i]) || !isfinite(pressure[i])
        if nonfinite || outside_domain(position[i], limits, fine)
            types[i] = Frozen
            position[i] = zero(eltype(position))
            velocity[i] = zero(eltype(velocity))
            pressure[i] = zero(eltype(pressure))
            CUDA.atomic_add!(pointer(events, nonfinite ? 4 : 2), Int64(1))
        end
    end
    return nothing
end

function vr_isph_interface_flux_kernel!(
    points, normals, widths, accumulated_mass,
    position, velocity, density, pressure, types, ids, groups,
    free_slots, allocation, next_id, events,
    target_starts, target_grid, target_kernel,
    source_position, source_velocity, source_density, source_pressure, source_types,
    starts, grid, kernel, constants, target_constants, fluid_marker,
    limits, source_limits, target_origin, source_origin, source_fine, dt, n, id_stride, target_wall_starts, source_wall_starts, clamp_neg_p::Bool,
)
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        point_world, normal, interface_velocity = resolution_face(limits, points[i], normals[i], dt)
        point_target = point_world - target_origin
        point_source = point_world - source_origin
        if blocked_interface(point_target, normal, position, types, target_starts, target_grid, target_kernel, target_constants.dx, target_wall_starts)
            accumulated_mass[i] = 0
            return nothing
        end
        value, valid, saturation, nearest = reconstruct_isph_state(
            point_source, source_position, source_velocity, source_density, source_pressure,
            source_types, starts, grid, kernel, constants, source_limits, source_fine, source_wall_starts,
        )
        wet = saturation > 1.5 || nearest < min(constants.dx, target_constants.dx)^2
        valid && wet || return nothing
        v_rec = reconstructed_isph_velocity(value, typeof(point_world))
        rho0_f = Float64(target_constants.ρ₀)
        incoming_mass = -rho0_f * dot(v_rec - interface_velocity, normal) * widths[i] * dt
        m0 = Float64(target_constants.m₀)
        dx = Float64(target_constants.dx)
        denom = rho0_f * widths[i]
        budget = max(accumulated_mass[i] + incoming_mass, -0.25 * m0)
        while budget >= m0
            request = CUDA.atomic_add!(pointer(allocation, 1), Int32(1)) + Int32(1)
            if request > length(free_slots)
                CUDA.atomic_xchg!(pointer(allocation, 2), Int32(1))
                break
            end
            slot = free_slots[request]
            if slot == 0
                CUDA.atomic_xchg!(pointer(allocation, 2), Int32(1))
                break
            end
            inward = 0.5 * dx + (denom > 0 ? clamp((budget - m0) / denom, 0.0, dx) : 0.0)
            position[slot] = eltype(position)(point_target - inward * normal)
            velocity[slot] = reconstructed_isph_velocity(value, eltype(velocity))
            density[slot] = eltype(density)(value[1])
            pressure[slot] = eltype(pressure)(clamp_neg_p ? max(0.0, value[2]) : value[2])
            ids[slot] = CUDA.atomic_add!(pointer(next_id, 1), id_stride)
            groups[slot] = eltype(groups)(fluid_marker)
            types[slot] = Fluid
            budget -= m0
            CUDA.atomic_add!(pointer(events, 1), Int64(1))
        end
        accumulated_mass[i] = budget
    end
    return nothing
end

function _vr_isph_exchange_buffers!(
    target::VRISPHDomain, source, limits;
    update_vel_rho::Bool = true, update_pressure::Bool = true,
    pressure_dst = target.pressure, track_diff::Bool = false, clamp_neg_p::Bool = false,
)
    tp, sp, sc = target.base.particles, source.base.particles, source.base.cells
    t_lim = shift_resolution_limits(limits, tp.origin)
    s_lim = shift_resolution_limits(limits, sp.origin)
    diff_stats = track_diff ? target.schwarz_diff : nothing
    track_diff && fill!(target.schwarz_diff, 0.0)
    @cuda threads=128 blocks=cld(length(tp), 128) vr_isph_reconstruct_buffers_kernel!(
        tp.Position, tp.Velocity, tp.Density, pressure_dst, tp.Type,
        sp.Position, sp.Velocity, sp.Density, source.pressure, sp.Type,
        sc.CellStart, sc.grid_dev, source.base.kernel, source.base.constants,
        t_lim, s_lim, tp.origin - sp.origin, target.base.fine, source.base.fine, Int32(length(tp)),
        sc.partitioned ? wall_cell_start(sc) : nothing,
        diff_stats, Val(update_vel_rho), Val(update_pressure), clamp_neg_p,
    )
    if track_diff
        copyto!(target.schwarz_diff_host, target.schwarz_diff)
        return sqrt(target.schwarz_diff_host[1]), sqrt(target.schwarz_diff_host[2])
    end
    return 0.0, 0.0
end

function _vr_isph_transfer_particles!(target::VRISPHDomain, source, limits, dt::Float64; clamp_neg_p::Bool = false)
    td, sd = target.base, source.base
    p, s, c = td.particles, sd.particles, sd.cells
    s_lim = shift_resolution_limits(limits, s.origin)
    fill!(td.free_slots, Int32(0))
    compact_nonzero!(td.cells, p.Type, td.free_slots; predicate = is_dormant)
    fill!(td.allocation, Int32(0))
    face = td.interface
    @cuda threads=128 blocks=cld(length(face.points), 128) vr_isph_interface_flux_kernel!(
        face.points, face.normals, face.widths, face.mass,
        p.Position, p.Velocity, p.Density, target.pressure, p.Type, p.ID, p.GroupMarker,
        td.free_slots, td.allocation, td.next_id, td.events,
        td.cells.CellStart, td.cells.grid_dev, td.kernel,
        s.Position, s.Velocity, s.Density, source.pressure, s.Type,
        c.CellStart, c.grid_dev, sd.kernel, sd.constants, td.constants, face.fluid_marker,
        limits, s_lim, p.origin, s.origin, sd.fine, dt, Int32(length(face.points)), td.id_stride,
        td.cells.partitioned ? wall_cell_start(td.cells) : nothing,
        c.partitioned ? wall_cell_start(c) : nothing, clamp_neg_p,
    )
    copyto!(td.allocation_host, td.allocation)
    td.allocation_host[2] == 0 || error("Variable-resolution particle reserve exhausted; increase particle_reserve (no buffer particles were silently dropped)")
    return td.allocation_host[1] > 0
end

function _vr_isph_retire_particles!(vd::VRISPHDomain, limits)
    d = vd.base
    p = d.particles
    local_limits = shift_resolution_limits(limits, p.origin)
    @cuda threads=128 blocks=cld(length(p), 128) vr_isph_retire_particles_kernel!(
        p.Position, p.Velocity, p.Density, vd.pressure, p.Type,
        d.events, local_limits, d.fine, Int32(length(p)),
    )
    return nothing
end

"Solve one domain's inhomogeneous-Dirichlet SPD PPE given `vd.b_base`, `vd.diag_base`, `vd.fs_phys`, and `vd.p_buf`."
function _solve_vr_isph_domain_ppe!(
    vd::VRISPHDomain{<:Any, T, D},
    limits,
    scheme::ISPHTimeStepping;
    fastmath::Bool = true,
    always_inline::Bool = true,
    use_graph::Bool = false,
    threads::Int = 128,
) where {T, D}
    if scheme.mixed_precision && T === Float64
        throw(ArgumentError("ISPH mixed_precision is not supported by variable-resolution PPE solves"))
    end
    scheme.predictor_ab2 && throw(ArgumentError("ISPH predictor_ab2 requires a single uniform GPU"))
    if scheme.batch_steps
        throw(ArgumentError("ISPH batch_steps requires a single uniform GPU"))
    end
    if scheme.incremental_pressure_weight != 1.0 || scheme.trapezoidal_predictor
        throw(ArgumentError("ISPH incremental_pressure_weight and trapezoidal_predictor are not supported by variable-resolution ISPH"))
    end
    d = vd.base
    p, c, k, consts = d.particles, d.cells, d.kernel, d.constants
    ws = vd.ppe
    n = length(p)
    n == 0 && return (0, 0.0)
    thr = GPUPPE._warp_threads(threads)
    partitioned = c.partitioned
    nf_dev = partitioned ? c.n_fluid_dev : nothing
    launch_nf = (partitioned && 0 <= c.n_fluid <= n) ? c.n_fluid : n
    fblocks = max(1, cld(launch_nf, thr))
    all_blocks = cld(n, thr)
    m0 = T(consts.m₀)
    rho0 = T(consts.ρ₀)
    neg2_vol0 = -T(2) * (m0 / rho0)
    fm = GPUPPE._use_fastmath(fastmath, T)
    part_val = Val(partitioned)
    clip_val = Val(false)

    precond_id = if scheme.preconditioner === :jacobi
        1
    elseif scheme.preconditioner === :chebyshev
        2
    elseif scheme.preconditioner === :multigrid
        3
    else
        throw(ArgumentError("Unsupported ISPH PPE preconditioner :$(scheme.preconditioner)"))
    end

    if ws.graph_generation != Int(c.generation)
        ws.graph_generation = Int(c.generation)
    end

    # 1. Reset PCG state & assemble effective RHS with buffer inhomogeneous Dirichlet BCs
    local_limits = shift_resolution_limits(limits, p.origin)
    @cuda threads=1 blocks=1 GPUPPE.ppe_reset_state_kernel!(
        ws.pcg_scalars, ws.pcg_flags, Float64(scheme.rtol)^2, Float64(scheme.gauge), Int32(max(0, scheme.maxiter)),
    )
    @cuda always_inline=always_inline fastmath=fm threads=thr blocks=all_blocks vr_isph_dirichlet_rhs_kernel!(
        ws.b, ws.diag, ws.free_surface, vd.pressure,
        vd.b_base, vd.diag_base, vd.fs_phys, vd.p_buf,
        p.Position, p.Type, c.CellStart, p.CellID, nf_dev, c.grid_dev,
        k, neg2_vol0, local_limits, d.fine, ws.pcg_scalars, ws.pcg_flags, part_val,
    )

    # Preconditioner metadata setup (before prepare so :multigrid coarse IDs fuse into ppe_prepare_kernel!)
    cheb_degree = 4
    cheb_alpha = T(0.05)
    cheb_beta = T(2.0)
    mg = nothing
    mg_single_block = false
    mg_blocks = 0
    c_init_blocks = 0
    eff_mg_iters = D == 2 ? 16 : 10
    mg_alpha = D == 2 ? T(0.02) : T(0.04)
    mg_beta = T(2.0)
    if precond_id == 2
        GPUPPE._ensure_cheb_aux!(ws, n)
    elseif precond_id == 3
        cmeta = GPUPPE._compute_coarse_meta(c.grid, T, 0)
        ncoarse = Int(cmeta.ncoarse)
        mg = GPUPPE._ensure_mg_workspace!(ws, Val(D), n, ncoarse)
        mg.meta = cmeta
        @cuda threads=1 blocks=1 GPUPPE._store_mg_meta_kernel!(mg.meta_dev, cmeta)
        sb_limit = D == 3 ? min(Int(GPUPPE._mg_sb_cap(T)), 512) : Int(GPUPPE._mg_sb_cap(T))
        mg_single_block = ncoarse <= sb_limit
        mg_blocks = mg_single_block ? 1 : cld(mg.capacity, 128)
        c_init_blocks = cld(ncoarse, 128)
    end

    # 2. Prepare (Neumann mean-shift if zero Dirichlet nodes, ‖b‖², mask Pressure, inv_diag, fused MG coarse_id)
    if mg !== nothing
        TP = eltype(eltype(p.Position))
        @cuda threads=thr blocks=all_blocks GPUPPE.ppe_prepare_kernel!(
            vd.pressure, ws.b, ws.diag, ws.inv_diag, ws.free_surface, p.Type, nothing,
            nf_dev, nothing, T(scheme.gauge), ws.pcg_scalars, ws.pcg_flags,
            mg.coarse_id, mg.meta_dev, p.Position, p.CellID, c.grid_dev, TP(k.H⁻¹),
        )
    else
        @cuda threads=thr blocks=all_blocks GPUPPE.ppe_prepare_kernel!(
            vd.pressure, ws.b, ws.diag, ws.inv_diag, ws.free_surface, p.Type, nothing,
            nf_dev, nothing, T(scheme.gauge), ws.pcg_scalars, ws.pcg_flags,
        )
    end

    # 3. Multigrid coarse operator assembly (coarse_id already assigned in ppe_prepare_kernel!)
    if mg !== nothing
        @cuda threads=128 blocks=c_init_blocks GPUPPE.mg_zero_matrix_kernel!(
            mg.diag, mg.off, mg.r_c, mg.meta_dev, Int32(mg.capacity),
        )
        @cuda always_inline=always_inline fastmath=fm threads=thr blocks=fblocks GPUPPE.ppe_coarse_assemble_kernel!(
            mg.coarse_id, mg.diag, mg.off, mg.meta_dev, Int32(mg.capacity),
            ws.free_surface, p.Position, p.Type, nothing, c.CellStart, p.CellID,
            nf_dev, c.grid_dev, k, neg2_vol0, nothing, nothing,
            ws.pcg_scalars, ws.pcg_flags, part_val, clip_val,
        )
        @cuda threads=128 blocks=c_init_blocks GPUPPE.mg_coarse_finalize_kernel!(
            mg.inv_diag, mg.r_c, mg.u_c, mg.diag, mg.meta_dev,
        )
    end

    # 4. Initial residual r_0 = b - A p_0 and direction d_0 = M⁻¹ r_0
    @cuda always_inline=always_inline fastmath=fm threads=thr blocks=fblocks GPUPPE.ppe_apply_kernel!(
        ws.Ad, vd.pressure, ws.free_surface, p.Position, p.Type, nothing, c.CellStart, p.CellID,
        nf_dev, c.grid_dev, k, neg2_vol0, zero(T), false, nothing, nothing,
        ws.pcg_scalars, ws.pcg_flags, part_val, clip_val,
    )
    if precond_id == 1
        @cuda threads=thr blocks=fblocks GPUPPE.pcg_init_rz_kernel!(
            vd.pressure, ws.b, ws.Ad, ws.r, ws.z, ws.d, ws.inv_diag, nf_dev,
            ws.pcg_scalars, ws.pcg_flags,
        )
    elseif precond_id == 2
        inv_theta = inv(T(0.5) * (cheb_beta + cheb_alpha))
        @cuda threads=thr blocks=fblocks GPUPPE.pcg_init_r_kernel!(
            vd.pressure, ws.b, ws.Ad, ws.r, ws.z, ws.cheb_aux, ws.inv_diag,
            nothing, nothing, inv_theta, nf_dev, ws.pcg_scalars, ws.pcg_flags, Val(1),
        )
        GPUPPE._enqueue_chebyshev_apply!(
            ws, p.Position, p.Type, nothing, c.CellStart, p.CellID,
            nf_dev, c.grid_dev, k, neg2_vol0, nothing, nothing,
            ws.pcg_scalars, ws.pcg_flags, Val(0), Val(true), part_val, clip_val,
            fm, always_inline, thr, fblocks, cheb_degree, cheb_alpha, cheb_beta,
        )
    else
        omega = T(2) / T(3)
        @cuda threads=thr blocks=fblocks GPUPPE.pcg_init_r_kernel!(
            vd.pressure, ws.b, ws.Ad, ws.r, ws.z, nothing, ws.inv_diag,
            nothing, nothing, omega, nf_dev, ws.pcg_scalars, ws.pcg_flags, Val(3),
        )
        @cuda always_inline=always_inline fastmath=fm threads=thr blocks=fblocks GPUPPE.ppe_apply_kernel!(
            ws.Ad, ws.z, ws.free_surface, p.Position, p.Type, nothing, c.CellStart, p.CellID,
            nf_dev, c.grid_dev, k, neg2_vol0, zero(T), false, nothing, nothing,
            ws.pcg_scalars, ws.pcg_flags, part_val, clip_val,
        )
        @cuda threads=thr blocks=fblocks GPUPPE.mg_vcycle_restrict_kernel!(
            mg.r_c, ws.r, ws.Ad, mg.coarse_id, nf_dev, ws.pcg_flags,
        )
        GPUPPE._enqueue_mg_coarse_solve!(mg, ws.pcg_flags, mg_single_block, mg_blocks, eff_mg_iters, mg_alpha, mg_beta, fm)
        @cuda threads=thr blocks=fblocks GPUPPE.mg_vcycle_prolong_kernel!(
            ws.z, mg.coarse_id, mg.u_c, nf_dev, ws.pcg_flags,
        )
        @cuda always_inline=always_inline fastmath=fm threads=thr blocks=fblocks GPUPPE.ppe_apply_kernel!(
            ws.Ad, ws.z, ws.free_surface, p.Position, p.Type, nothing, c.CellStart, p.CellID,
            nf_dev, c.grid_dev, k, neg2_vol0, zero(T), false, nothing, nothing,
            ws.pcg_scalars, ws.pcg_flags, part_val, clip_val,
        )
        @cuda threads=thr blocks=fblocks GPUPPE.mg_vcycle_postsmooth_dot_kernel!(
            ws.z, ws.d, ws.r, ws.Ad, ws.inv_diag, omega,
            nf_dev, ws.pcg_scalars, ws.pcg_flags, Val(0), Val(true),
        )
    end

    # 5. Pipelined chunked PCG loop (with optional CUDA graph replay)
    maxiter = scheme.maxiter
    check_every = scheme.pcg_check_every
    if maxiter <= 0
        GPUPPE._readback_pcg_state!(ws)
    else
        chunk_size = min(check_every, maxiter)
        mg_key_blocks = mg === nothing ? 0 : (mg_single_block ? -1 : mg_blocks)
        precond_param = precond_id == 2 ? cheb_degree : (precond_id == 3 ? eff_mg_iters : 0)
        nchunks = cld(maxiter, chunk_size)
        cache_mode = Int32(0)
        w_scale = one(T)
        for chunk_idx in 0:(nchunks - 1)
            start_phase = mod(chunk_idx * chunk_size, 6)
            if use_graph
                gkey = (
                    kind = :vr_pcg_chunk,
                    n, launch_nf, chunk_size, precond_id, start_phase,
                    mg_key_blocks, precond_param, cache_mode, partitioned, fm, always_inline,
                    threads = thr,
                    type_signature = (D, eltype(p.Position), typeof(k)),
                )
                prep_key = (precond_id, chunk_size, start_phase, partitioned, false, fm, mg_single_block, Int(cache_mode))
                if !(prep_key in ws.graph_prepared)
                    stopped_flags = CUDA.fill(Int32(1), GPUPPE.PCG_NUM_FLAGS)
                    try
                        GPUPPE._enqueue_pcg_chunk!(
                            vd.pressure, ws, p.Position, p.Type, nothing, c.CellStart, p.CellID,
                            nf_dev, c.grid_dev, k, neg2_vol0, nothing, nothing,
                            ws.pcg_scalars, stopped_flags, chunk_size, start_phase,
                            part_val, clip_val, fm, always_inline, thr, fblocks,
                            precond_id, cheb_degree, cheb_alpha, cheb_beta,
                            mg, mg_single_block, mg_blocks, eff_mg_iters, mg_alpha, mg_beta, cache_mode, w_scale,
                        )
                    finally
                        CUDA.synchronize()
                        CUDA.unsafe_free!(stopped_flags)
                    end
                    push!(ws.graph_prepared, prep_key)
                end
                graph_pointers = GPUPPE._pcg_graph_pointer_signature(
                    ws,
                    (vd.pressure, p.Position, p.Type, c.CellStart, p.CellID, nf_dev, c.grid_dev),
                    mg,
                )
                graph_signature = (
                    graph_pointers,
                    (
                        k, neg2_vol0, precond_id, cheb_degree, cheb_alpha, cheb_beta,
                        eff_mg_iters, mg_alpha, mg_beta, mg_blocks, cache_mode, w_scale,
                        mg === nothing ? 0 : mg.capacity,
                        mg === nothing ? nothing : mg.meta,
                    ),
                )
                enqueue_chunk = () -> GPUPPE._enqueue_pcg_chunk!(
                    vd.pressure, ws, p.Position, p.Type, nothing, c.CellStart, p.CellID,
                    nf_dev, c.grid_dev, k, neg2_vol0, nothing, nothing,
                    ws.pcg_scalars, ws.pcg_flags, chunk_size, start_phase,
                    part_val, clip_val, fm, always_inline, thr, fblocks,
                    precond_id, cheb_degree, cheb_alpha, cheb_beta,
                    mg, mg_single_block, mg_blocks, eff_mg_iters, mg_alpha, mg_beta, cache_mode, w_scale,
                )
                if !GPUPPE._launch_or_update_pcg_graph!(ws, gkey, graph_signature, enqueue_chunk)
                    ws.graph_capture_failures += 1
                    ws.direct_batches += 1
                    enqueue_chunk()
                end
            else
                ws.direct_batches += 1
                GPUPPE._enqueue_pcg_chunk!(
                    vd.pressure, ws, p.Position, p.Type, nothing, c.CellStart, p.CellID,
                    nf_dev, c.grid_dev, k, neg2_vol0, nothing, nothing,
                    ws.pcg_scalars, ws.pcg_flags, chunk_size, start_phase,
                    part_val, clip_val, fm, always_inline, thr, fblocks,
                    precond_id, cheb_degree, cheb_alpha, cheb_beta,
                    mg, mg_single_block, mg_blocks, eff_mg_iters, mg_alpha, mg_beta, cache_mode, w_scale,
                )
            end
            GPUPPE._readback_pcg_state!(ws)
            status = ws.pcg_flags_host[GPUPPE.FL_STATUS]
            iters_done = Int(ws.pcg_flags_host[GPUPPE.FL_ITERS])
            (status != Int32(0) || iters_done >= maxiter) && break
        end
    end

    # 6. Restore buffer pressures & true physical free-surface flags
    @cuda threads=thr blocks=all_blocks vr_isph_restore_buffer_pressure_kernel!(
        vd.pressure, ws.free_surface, vd.p_buf, vd.fs_phys, Int32(n),
    )

    iter = Int(ws.pcg_flags_host[GPUPPE.FL_ITERS])
    b2 = ws.pcg_scalars_host[GPUPPE.SC_B2]
    r2 = ws.pcg_scalars_host[GPUPPE.SC_LAST_R2]
    relres = (b2 > 0.0 && isfinite(r2)) ? sqrt(max(r2, 0.0) / b2) : 0.0
    ws.total_pcg_iters += iter
    ws.total_steps += 1
    ws.last_pcg_iters = iter
    ws.last_rel_res = relres
    if isfinite(relres) && relres > ws.max_rel_res
        ws.max_rel_res = relres
    end
    return (iter, relres)
end

function _vr_isph_subtract_global_mean!(vdomains::Tuple{VRISPHDomain{<:Any, T}, VRISPHDomain{<:Any, T}}, limits;
                                        devs::Tuple{CuDevice, CuDevice} = (CUDA.device(), CUDA.device())) where {T}
    total_p = 0.0
    total_c = 0.0
    for (idx, vd) in enumerate(vdomains)
        CUDA.device!(devs[idx]) do
            p = vd.base.particles
            local_limits = shift_resolution_limits(limits, p.origin)
            fill!(vd.mean_buf, 0.0)
            @cuda threads=256 blocks=cld(length(p), 256) vr_isph_owned_pressure_sum_kernel!(
                vd.mean_buf, vd.pressure, p.Position, p.Type, local_limits, vd.base.fine, Int32(length(p)),
            )
            copyto!(vd.mean_buf_host, vd.mean_buf)
            total_p += vd.mean_buf_host[1]
            total_c += vd.mean_buf_host[2]
        end
    end
    total_c > 0.0 || return nothing
    mean_p = T(total_p / total_c)
    for (idx, vd) in enumerate(vdomains)
        CUDA.device!(devs[idx]) do
            p = vd.base.particles
            @cuda threads=256 blocks=cld(length(p), 256) vr_isph_subtract_mean_pressure_kernel!(
                vd.pressure, p.Type, mean_p, Int32(length(p)),
            )
        end
    end
    return nothing
end

function _step_vr_isph!(
    vcoarse::VRISPHDomain{<:Any, T, D},
    vfine::VRISPHDomain{<:Any, T, D},
    limits,
    t_cur::Float64,
    dt::Float64,
    viscosity,
    scheme::ISPHTimeStepping,
    boundary_mode,
    damping;
    fastmath::Bool = true,
    always_inline::Bool = true,
    use_graph::Bool = false,
    threads::Int = 128,
    max_schwarz::Int = 24,
    devs::Tuple{CuDevice, CuDevice} = (CUDA.device(), CUDA.device()),
    exchange_ws = nothing,
) where {T, D}
    vdomains = (vcoarse, vfine)
    ex_f2c = exchange_ws === nothing ? nothing : exchange_ws.f2c
    ex_c2f = exchange_ws === nothing ? nothing : exchange_ws.c2f
    dt_T = T(dt)
    step = HostStep(dt_T, t_cur)
    use_visc_mirror = mirror_wall_viscosity(boundary_mode) || free_slip_wall_viscosity(boundary_mode)
    use_adami = scheme.boundary_pressure_bc === :adami
    shift_coeff_c = T(scheme.shifting_strength * Float64(vcoarse.base.kernel.h)^2)
    max_shift_c = T(scheme.max_shift_fraction * Float64(vcoarse.base.constants.dx))
    shift_coeff_f = T(scheme.shifting_strength * Float64(vfine.base.kernel.h)^2)
    max_shift_f = T(scheme.max_shift_fraction * Float64(vfine.base.constants.dx))
    do_shift = scheme.shifting_strength > 0.0 && scheme.max_shift_fraction > 0.0
    clamp_fluid_p = scheme.free_surface
    clamp_wall_p = scheme.free_surface && use_adami

    # 1. Viscous + gravity predictor & advect to x*, v*
    domain_limits = (shift_resolution_limits(limits, vcoarse.base.particles.origin),
        shift_resolution_limits(limits, vfine.base.particles.origin))
    domain_damping = (shift_damping(damping, vcoarse.base.particles.origin),
        shift_damping(damping, vfine.base.particles.origin))
    for (idx, vd) in enumerate(vdomains)
        CUDA.device!(devs[idx]) do
            d = vd.base
            p, c, s = d.particles, d.cells, d.support
            wcs = c.partitioned ? c.WallCellStart : nothing
            wrm = (c.partitioned && !isempty(c.WallRowMask)) ? c.WallRowMask : nothing
            nf_dev = c.partitioned ? c.n_fluid_dev : nothing
            nf_host = (c.partitioned && c.n_fluid >= 0) ? c.n_fluid : -1
            has_ghosts = !isempty(p.GhostIndex)
            GPUPPE.launch_isph_viscous!(
                p.Acceleration, vd.ppe, p.Position, p.Velocity, p.Type,
                c.CellStart, c.grid_dev, d.kernel, d.constants, viscosity;
                boundary_forces = false, WallCellStart = wcs, WallRowMask = wrm,
                n_fluid_dev = nf_dev, n_fluid = nf_host,
                has_active_walls = false, fastmath, always_inline,
                boundary_mode, boundary_data = (use_visc_mirror && s !== nothing) ? s.boundary_data : nothing,
                GhostPoints = has_ghosts ? p.GhostPoints : nothing,
                GhostNormals = has_ghosts ? p.GhostNormals : nothing,
                GhostIndex = has_ghosts ? p.GhostIndex : nothing,
                BoundarySlot = p.BoundarySlot,
                compact_ghosts = Val(p.BoundarySlot !== nothing),
                step, threads,
            )
            @cuda threads=128 blocks=cld(length(p), 128) vr_isph_predictor_update_kernel!(
                p.Position, p.Velocity, p.Acceleration, p.Type, domain_limits[idx], d.fine, dt_T, Int32(length(p)),
            )
        end
    end

    # 2. Rebuild cell lists at x* (reordering Pressure) & MLS-exchange buffer (v*, ρ, p)
    for (idx, vd) in enumerate(vdomains)
        CUDA.device!(devs[idx]) do
            _rebuild_vr_isph_domain!(vd)
        end
    end
    _dual_vr_isph_exchange_buffers!(vcoarse, vfine, limits, ex_f2c, devs[1]; update_vel_rho = true, update_pressure = true, clamp_neg_p = clamp_fluid_p)
    _dual_vr_isph_exchange_buffers!(vfine, vcoarse, limits, ex_c2f, devs[2]; update_vel_rho = true, update_pressure = true, clamp_neg_p = clamp_fluid_p)

    # 3. Coupled Two-Domain Alternating-Schwarz Matrix-Free PPE Solve
    # 3a. Assemble base RHS, diagonal, and physical free-surface mask once per domain
    total_phys_fs = 0
    for (idx, vd) in enumerate(vdomains)
        CUDA.device!(devs[idx]) do
            d = vd.base
            p, c, k, consts = d.particles, d.cells, d.kernel, d.constants
            wcs = c.partitioned ? c.WallCellStart : nothing
            wrm = (c.partitioned && !isempty(c.WallRowMask)) ? c.WallRowMask : nothing
            nf_dev = c.partitioned ? c.n_fluid_dev : nothing
            nf_host = (c.partitioned && c.n_fluid >= 0) ? c.n_fluid : -1
            use_geo_fs = scheme.free_surface && (scheme.free_surface_detection === :geometric)
            if use_geo_fs
                GPUPPE.launch_ppe_geometric_free_surface!(
                    vd.ppe, p.Position, p.Type, c.CellStart, c.grid_dev, k, T(consts.m₀), T(consts.ρ₀);
                    lambda_low = scheme.free_surface_lambda_low, lambda_high = scheme.free_surface_lambda_high,
                    WallCellStart = wcs, WallRowMask = wrm, CellID = p.CellID,
                    n_fluid_dev = nf_dev, n_fluid = nf_host, fastmath, always_inline, threads,
                )
            end
            @cuda threads=1 blocks=1 GPUPPE.ppe_reset_state_kernel!(
                vd.ppe.pcg_scalars, vd.ppe.pcg_flags, Float64(scheme.rtol)^2, Float64(scheme.gauge), Int32(scheme.maxiter),
            )
            GPUPPE.launch_ppe_rhs!(
                vd.ppe, p.Position, p.Velocity, p.Type, c.CellStart, c.grid_dev,
                k, T(consts.m₀), T(consts.ρ₀), dt_T;
                Density = p.Density,
                free_surface = scheme.free_surface,
                precomputed_fs = use_geo_fs,
                free_surface_threshold = scheme.free_surface_threshold,
                density_invariant = scheme.density_invariant,
                density_relaxation = scheme.density_relaxation,
                update_density = scheme.density_invariant || scheme.free_surface,
                g = T(consts.g),
                kernel_gradient_renormalization = scheme.kernel_gradient_renormalization,
                renormalization_min_eigenvalue = scheme.renormalization_min_eigenvalue,
                WallCellStart = wcs, WallRowMask = wrm, CellID = p.CellID,
                n_fluid_dev = nf_dev, n_fluid = nf_host,
                fastmath, always_inline, accumulate_stats = true,
                mirror_wall_velocity = true, threads,
            )
            GPUPPE._readback_pcg_state!(vd.ppe)
            total_phys_fs += Int(vd.ppe.pcg_flags_host[GPUPPE.FL_N_DIR])
            copyto!(vd.b_base, vd.ppe.b)
            copyto!(vd.diag_base, vd.ppe.diag)
            copyto!(vd.fs_phys, vd.ppe.free_surface)
            copyto!(vd.p_buf, vd.pressure)
        end
    end

    # 3b. Multiplicative Alternating Schwarz iterations (coarse then fine)
    schwarz_tol = max(1e-3, 2.0 * Float64(scheme.rtol))
    for k_sw in 1:max_schwarz
        diff_c, norm_c = _dual_vr_isph_exchange_buffers!(
            vcoarse, vfine, limits, ex_f2c, devs[1];
            update_vel_rho = false, update_pressure = true,
            pressure_dst = vcoarse.p_buf, track_diff = true, clamp_neg_p = clamp_fluid_p,
        )
        CUDA.device!(devs[1]) do
            _solve_vr_isph_domain_ppe!(vcoarse, limits, scheme; fastmath, always_inline, use_graph, threads)
        end

        diff_f, norm_f = _dual_vr_isph_exchange_buffers!(
            vfine, vcoarse, limits, ex_c2f, devs[2];
            update_vel_rho = false, update_pressure = true,
            pressure_dst = vfine.p_buf, track_diff = true, clamp_neg_p = clamp_fluid_p,
        )
        CUDA.device!(devs[2]) do
            _solve_vr_isph_domain_ppe!(vfine, limits, scheme; fastmath, always_inline, use_graph, threads)
        end

        if k_sw >= 2
            p_scale = max(norm_c, norm_f, 1.0)
            if max(diff_c, diff_f) <= schwarz_tol * p_scale
                break
            end
        end
    end

    # Global zero-mean pressure gauge for closed (non-free-surface) domains
    if total_phys_fs == 0
        _vr_isph_subtract_global_mean!(vdomains, limits; devs)
    elseif scheme.free_surface
        for (idx, vd) in enumerate(vdomains)
            CUDA.device!(devs[idx]) do
                n_p = Int32(length(vd.pressure))
                @cuda threads=256 blocks=cld(n_p, 256) vr_isph_clamp_negative_pressure_kernel!(vd.pressure, n_p)
            end
        end
    end

    # Final buffer pressure sync so walls straddling the interface see converged pressures
    _dual_vr_isph_exchange_buffers!(vcoarse, vfine, limits, ex_f2c, devs[1]; update_vel_rho = false, update_pressure = true, clamp_neg_p = clamp_fluid_p)
    _dual_vr_isph_exchange_buffers!(vfine, vcoarse, limits, ex_c2f, devs[2]; update_vel_rho = false, update_pressure = true, clamp_neg_p = clamp_fluid_p)

    # 3c. Adami wall pressure extrapolation on both domains (only when :adami BC is selected)
    if use_adami
        for (idx, vd) in enumerate(vdomains)
            CUDA.device!(devs[idx]) do
                d = vd.base
                p, c = d.particles, d.cells
                nf_dev = c.partitioned ? c.n_fluid_dev : nothing
                nf_host = (c.partitioned && c.n_fluid >= 0) ? c.n_fluid : -1
                GPUPPE.launch_adami_wall_pressure!(
                    vd.pressure, p.Position, p.Type, c.CellStart, c.grid_dev, d.kernel, d.constants;
                    clamp_negative = clamp_wall_p, Velocity = p.Velocity, step,
                    CellID = p.CellID, n_fluid_dev = nf_dev, n_fluid = nf_host,
                    partitioned = c.partitioned, fastmath, always_inline, threads,
                )
            end
        end
    end

    # 4. Pressure-gradient projection, corrector update, damping, shifting
    for (idx, (vd, sc_val, ms_val)) in enumerate(((vcoarse, shift_coeff_c, max_shift_c), (vfine, shift_coeff_f, max_shift_f)))
        CUDA.device!(devs[idx]) do
            d = vd.base
            p, c, k, consts = d.particles, d.cells, d.kernel, d.constants
            wcs = c.partitioned ? c.WallCellStart : nothing
            wrm = (c.partitioned && !isempty(c.WallRowMask)) ? c.WallRowMask : nothing
            nf_dev = c.partitioned ? c.n_fluid_dev : nothing
            nf_host = (c.partitioned && c.n_fluid >= 0) ? c.n_fluid : -1
            GPUPPE.launch_ppe_project!(
                vd.acc_proj, vd.pressure, p.Position, p.Type, c.CellStart, c.grid_dev,
                k, T(consts.m₀), T(consts.ρ₀);
                AccTotal = p.Acceleration,
                pressure_gradient = scheme.pressure_gradient,
                boundary_pressure_bc = scheme.boundary_pressure_bc,
                boundary_forces = false,
                accumulate_total = true,
                kernel_gradient_renormalization = scheme.kernel_gradient_renormalization,
                renormalization_min_eigenvalue = scheme.renormalization_min_eigenvalue,
                WallCellStart = wcs, WallRowMask = wrm, CellID = p.CellID,
                n_fluid_dev = nf_dev, n_fluid = nf_host,
                free_surface_mask = scheme.free_surface ? vd.ppe.free_surface : nothing,
                has_active_walls = false, fastmath, always_inline, threads,
            )
            @cuda threads=128 blocks=cld(length(p), 128) vr_isph_corrector_update_kernel!(
                p.Position, p.Velocity, vd.acc_proj, p.Type, domain_limits[idx], d.fine, dt_T, Int32(length(p)),
            )
            d_damp = domain_damping[idx]
            if !isempty(d_damp)
                launch_damping!(d_damp, p.Position, p.Velocity, p.Type, step)
            end
        end
    end

    # Optional ISPH particle shifting (owned fluid particles only)
    if do_shift
        _dual_vr_isph_exchange_buffers!(vcoarse, vfine, limits, ex_f2c, devs[1]; update_vel_rho = true, update_pressure = true, clamp_neg_p = clamp_fluid_p)
        _dual_vr_isph_exchange_buffers!(vfine, vcoarse, limits, ex_c2f, devs[2]; update_vel_rho = true, update_pressure = true, clamp_neg_p = clamp_fluid_p)
        for (idx, (vd, sc_val, ms_val)) in enumerate(((vcoarse, shift_coeff_c, max_shift_c), (vfine, shift_coeff_f, max_shift_f)))
            CUDA.device!(devs[idx]) do
                d = vd.base
                p, c, k, consts = d.particles, d.cells, d.kernel, d.constants
                wcs = c.partitioned ? c.WallCellStart : nothing
                wrm = (c.partitioned && !isempty(c.WallRowMask)) ? c.WallRowMask : nothing
                nf_dev = c.partitioned ? c.n_fluid_dev : nothing
                nf_host = (c.partitioned && c.n_fluid >= 0) ? c.n_fluid : -1
                n_tot = length(p)
                launch_n = (c.partitioned && 0 <= nf_host <= n_tot) ? nf_host : n_tot
                blocks = max(1, cld(launch_n, threads))
                fm = GPUPPE._use_fastmath(fastmath, T)
                dx_nom = T(consts.dx)
                @cuda always_inline=always_inline fastmath=fm threads=threads blocks=blocks GPUPPE.isph_shift_kernel!(
                    vd.shift, vd.acc_proj, vd.ppe.free_surface, p.Position, p.Velocity, p.Type, nothing,
                    c.CellStart, wcs, wrm, nf_dev, c.grid_dev, k, T(consts.m₀), T(consts.ρ₀),
                    dx_nom, sc_val, ms_val, scheme.free_surface, true, nothing, nothing,
                )
                @cuda threads=128 blocks=cld(n_tot, 128) vr_isph_zero_buffer_shift_kernel!(
                    vd.shift, vd.acc_proj, p.Position, p.Type, domain_limits[idx], d.fine, Int32(n_tot),
                )
                @cuda threads=threads blocks=blocks GPUPPE.isph_apply_shift_kernel!(
                    p.Position, p.Velocity, vd.shift, vd.acc_proj, p.Type, nothing,
                    nf_dev, nothing, nothing,
                )
            end
        end
    end

    # 5. Retire escaped/nonfinite particles, rebuild, interface mass-flux transfer, final buffer sync
    for (idx, vd) in enumerate(vdomains)
        CUDA.device!(devs[idx]) do
            _vr_isph_retire_particles!(vd, limits)
            _rebuild_vr_isph_domain!(vd)
        end
    end
    created_c = _dual_vr_isph_transfer_particles!(vcoarse, vfine, limits, dt, ex_f2c, devs[1]; clamp_neg_p = clamp_fluid_p)
    created_f = _dual_vr_isph_transfer_particles!(vfine, vcoarse, limits, dt, ex_c2f, devs[2]; clamp_neg_p = clamp_fluid_p)
    _dual_vr_isph_exchange_buffers!(vcoarse, vfine, limits, ex_f2c, devs[1]; update_vel_rho = true, update_pressure = true, clamp_neg_p = clamp_fluid_p)
    _dual_vr_isph_exchange_buffers!(vfine, vcoarse, limits, ex_c2f, devs[2]; update_vel_rho = true, update_pressure = true, clamp_neg_p = clamp_fluid_p)
    created_c && CUDA.device!(devs[1]) do; _rebuild_vr_isph_domain!(vcoarse); end
    created_f && CUDA.device!(devs[2]) do; _rebuild_vr_isph_domain!(vfine); end
    return nothing
end

function run_variable_resolution_isph(;
    SimGeometry, SimMetaData, SimConstants, SimKernel, SimLogger, SimParticles,
    SimViscosity, SimDensityDiffusion, SimTimeStepping::ISPHTimeStepping,
    ParticleNormalsPath, SimMeasurements, SimExternalForces, SimDamping,
    SimRotation, SimMotion, ParaviewPressureRange, SimStateSampling = nothing, SimLiveViewer = nothing,
    dev_info = nothing,
)
    if SimTimeStepping.pressure_warm_start === :balanced_extrapolate
        throw(ArgumentError("ISPH pressure_warm_start = :balanced_extrapolate is not supported by variable-resolution ISPH"))
    end
    meta, config = SimMetaData, SimMetaData.VariableResolution
    D = length(eltype(SimParticles.Position))
    T = eltype(SimParticles.Density)
    config.child === nothing && config.follow === nothing ||
        throw(ArgumentError("variable-resolution ISPHTimeStepping currently supports a single fixed refinement box (follow = nothing, child = nothing)"))
    SimRotation === nothing && SimMotion === nothing ||
        throw(ArgumentError("variable-resolution ISPHTimeStepping does not yet support SimRotation or SimMotion"))
    SimStateSampling === nothing ||
        throw(ArgumentError("variable-resolution ISPHTimeStepping does not support SimStateSampling"))

    fine_constants, fine_kernel = fine_resolution_parameters(config, SimConstants, SimKernel)
    limits = resolution_limits(config.region, Float64(SimKernel.h), Float64(fine_kernel.h))
    deadlines = resolution_output_deadlines(meta)
    resolve_output_variables!(meta)
    damping = prepare_damping(SimDamping, Val(D))
    meta.TimeSteppingMode = SimTimeStepping
    initial_time, initial_steps = Float64(meta.TotalTime), Int(meta.Iteration)
    cfg = effective_configuration(meta, SimKernel, SimDensityDiffusion, SimViscosity; particle_count = length(SimParticles))
    fastmath = cfg.effective.interaction_fastmath
    always_inline = meta.GPUInteractionAlwaysInline
    use_graph = cfg.effective.use_graph && !meta.GPUSyncTimers
    threads = choose_interaction_threads(length(d.gpu), meta.GPUInteractionThreads)
    boundary_mode = typeof(meta).parameters[5]()
    scheme = SimTimeStepping
    LOGGER.start_runtime!(SimLogger, initial_time)
    timer = meta.HourGlass
    store_log = typeof(meta).parameters[6] === StoreLog

    output, history = nothing, nothing
    status = "failed"
    frames, write_seconds = 0, 0.0
    times, files = Float64[], String[]
    snapshots = nothing
    devs = dev_info === nothing ? (CUDA.device(), CUDA.device()) : dev_info.devs
    exchange_ws = nothing
    local vcoarse, vfine, vdomains, frame, state, vr_gpu_buffers
    history_path = joinpath(meta.SaveLocation, meta.SimulationName * "_History.csv")

    try
        @timeit timer "00 Initialization" begin
            coarse_geometry = resolution_geometry(SimParticles, T; normals_path = ParticleNormalsPath, spacing = SimConstants.dx)
            reserves = map((SimConstants, fine_constants), (false, true)) do c, is_fine
                config.particle_reserve === nothing || return config.particle_reserve
                if D == 2
                    return max(1024, ceil(Int, 2 * prod(limits.fine_outer_hi - limits.fine_outer_lo) / c.dx^2))
                end
                return max(1024, 2 * length(interface_points(limits, is_fine, Float64(c.dx)).points))
            end
            x_reach = cfg.effective.x_cell_subdivision
            partitioned = cfg.effective.partitioned_cell_list
            use_origin_shift = cfg.effective.origin_shift
            vr_pos_type = cfg.effective.position_type
            compact = cfg.effective.compact_buffers
            coarse_origin = resolution_coarse_origin(coarse_geometry, config.region, use_origin_shift)
            fine_origin = resolution_box_origin(config.region, use_origin_shift)
            use_isph_shift = scheme.shifting_strength > 0.0 && scheme.max_shift_fraction > 0.0
            coarse, vcoarse = CUDA.device!(devs[1]) do
                d = make_resolution_domain(coarse_geometry, SimConstants, SimKernel, limits, false, reserves[1];
                    resident = false, standard = true, pairwise_timestep = false, shifting = false,
                    boundary_mode, x_reach, partitioned, pack_vel_rho = false, use_ghost_cache = false,
                    allocate_predictor = false, isph = true, position_type = vr_pos_type, origin = coarse_origin, compact)
                d.cells.max_cells = meta.GPUMaxCells
                d.cells.deterministic = meta.GPUDeterministicSort
                vd = make_vr_isph_domain(d, SimViscosity, T, Val(D); shifting = use_isph_shift)
                if hasproperty(SimParticles, :Pressure) && !all(iszero, SimParticles.Pressure)
                    p_init = zeros(T, length(d.particles))
                    n_init = min(length(SimParticles), length(p_init))
                    p_init[1:n_init] .= T.(SimParticles.Pressure[1:n_init])
                    copyto!(vd.pressure, p_init)
                end
                _vr_isph_retire_particles!(vd, limits)
                _rebuild_vr_isph_domain!(vd)
                (d, vd)
            end
            fine, vfine = CUDA.device!(devs[2]) do
                d = make_resolution_domain(config.fine_geometry, fine_constants, fine_kernel, limits, true, reserves[2];
                    resident = false, standard = true, pairwise_timestep = false, shifting = false,
                    boundary_mode, x_reach, partitioned, pack_vel_rho = false, use_ghost_cache = false,
                    allocate_predictor = false, isph = true, position_type = vr_pos_type, origin = fine_origin, compact)
                d.cells.max_cells = meta.GPUMaxCells
                d.cells.deterministic = meta.GPUDeterministicSort
                vd = make_vr_isph_domain(d, SimViscosity, T, Val(D); shifting = use_isph_shift)
                _vr_isph_retire_particles!(vd, limits)
                _rebuild_vr_isph_domain!(vd)
                (d, vd)
            end
            vdomains = (vcoarse, vfine)
            if dev_info !== nothing && !dev_info.same_device
                exchange_ws = DualVRExchangeWorkspace{D, T, vr_pos_type}(devs[1], devs[2], dev_info.transfer_mode;
                    initial_cap = max(256, min(length(coarse.particles), length(fine.particles)) ÷ 4),
                    x_reach, partitioned, max_cells = meta.GPUMaxCells,
                    deterministic = meta.GPUDeterministicSort, has_pressure = true)
            end
            ex_f2c = exchange_ws === nothing ? nothing : exchange_ws.f2c
            ex_c2f = exchange_ws === nothing ? nothing : exchange_ws.c2f
            _dual_vr_isph_exchange_buffers!(vcoarse, vfine, limits, ex_f2c, devs[1]; update_vel_rho = true, update_pressure = true,
                clamp_neg_p = scheme.free_surface)
            _dual_vr_isph_exchange_buffers!(vfine, vcoarse, limits, ex_c2f, devs[2]; update_vel_rho = true, update_pressure = true,
                clamp_neg_p = scheme.free_surface)

            state = GPUStepState.StepState{Float64}(; time = initial_time, iteration = initial_steps)
            state.configuration = cfg

            snapshots = ntuple(idx -> CUDA.device!(devs[idx]) do
                vd = vdomains[idx]
                solver_resolution_snapshot(vd.base, config.region, limits;
                    include_buffers = config.include_buffers, scheme, pressure = Array(vd.pressure))
            end, 2)
            frame = vcat(snapshots...)
            replace_resolution_particles!(SimParticles, frame)
            output = SetupVTKOutput(meta, frame, SimKernel, D; constants = SimConstants, damping, variable_count = true)
            history = open(history_path, "w")
            println(history, "time,iteration,coarse_fluid,fine_fluid,represented_fluid_mass,coarse_created,fine_created,coarse_retired,fine_retired,coarse_excluded,fine_excluded,coarse_nonfinite,fine_nonfinite")

            vr_gpu_buffers = (;
                particles = (coarse.particles, fine.particles),
                support = (coarse.support, fine.support),
                cells = (coarse.cells, fine.cells),
                auxiliary = (vcoarse.ppe, vfine.ppe, vcoarse.pressure, vfine.pressure),
            )
            if store_log
                log_effective_configuration(SimLogger, state.configuration; phase = "variable-resolution ISPH startup")
                LOGGER.InitializeLogger(SimLogger, SimConstants, meta, SimKernel, SimViscosity, SimDensityDiffusion,
                    [coarse_geometry; config.fine_geometry], SimParticles; gpu_buffers = vr_gpu_buffers)
                log_line(SimLogger, "Variable-resolution ISPH: ratio=$(config.region.ratio), coarse/fine spacing=$(SimConstants.dx)/$(fine_constants.dx), preconditioner=$(scheme.preconditioner), free_surface=$(scheme.free_surface)")
            end
            if SimLiveViewer !== nothing
                begin_simulation!(SimLiveViewer, [coarse_geometry; config.fine_geometry], meta, SimConstants, SimKernel,
                    frame, SimViscosity, SimDensityDiffusion, SimTimeStepping;
                    configuration = state.configuration, gpu_buffers = vr_gpu_buffers,
                    damping, paraview_pressure_range = ParaviewPressureRange,
                    output_vars = output.variable_names)
                wait_for_live_step!(SimLiveViewer) || throw(LiveRunCancelled())
            end
            CUDA.synchronize()
        end

        function write_vr_isph_frame!(; initial::Bool = false)
            @timeit timer "13 Output Frame" begin
                started = time_ns()
                events = ntuple(idx -> CUDA.device!(devs[idx]) do; Array(vdomains[idx].base.events); end, 2)
                all(e -> e[4] == 0, events) || error("Non-finite variable-resolution ISPH particle state at t=$(meta.TotalTime)")
                if !initial
                    snapshots = ntuple(idx -> CUDA.device!(devs[idx]) do
                        vd = vdomains[idx]
                        solver_resolution_snapshot(vd.base, config.region, limits;
                            include_buffers = config.include_buffers, scheme, pressure = Array(vd.pressure))
                    end, 2)
                    replace_resolution_particles!(frame, vcat(snapshots...))
                end
                frames += 1
                meta.OutputIterationCounter = frames
                output.save_particles(frames, meta.TotalTime)
                grid_cells = nothing
                if meta.ExportGridCells
                    cells = occupied_cells_host(frame.Position, SimKernel.H⁻¹)
                    output.save_grid(frames, cells, frame, meta.TotalTime)
                    meta.IndexCounter = length(cells)
                    grid_cells = cells
                end
                if SimLiveViewer !== nothing && frames > 1
                    wall_t = LOGGER.elapsed_wall_time(SimLogger)
                    publish_host_frame!(SimLiveViewer, frame;
                        frame_index = frames, iteration = meta.Iteration, sim_time = Float64(meta.TotalTime),
                        dt = Float64(meta.CurrentTimeStep), wall_time = wall_t, grid_cells = grid_cells)
                    wait_for_live_step!(SimLiveViewer) || throw(LiveRunCancelled())
                end
                counts = map(s -> count(==(Fluid), s.Type), snapshots)
                mass = sum(frame.Mass[i] for i in eachindex(frame.Type) if frame.Type[i] == Fluid && frame.Owned[i] == 1; init = 0.0)
                println(history, join((meta.TotalTime, meta.Iteration, counts..., mass,
                    events[1][1], events[2][1], events[1][2], events[2][2],
                    events[1][3], events[2][3], events[1][4], events[2][4]), ','))
                flush(history)
                push!(times, meta.TotalTime)
                if !meta.ExportSingleVTKHDF
                    push!(files, meta.SimulationName * "_" * lpad(string(frames), 6, '0') * ".vtkhdf")
                    open(joinpath(meta.SaveLocation, meta.SimulationName * ".vtkhdf.series"), "w") do io
                        println(io, "{\"file-series-version\": \"1.0\", \"files\": [")
                        for i in eachindex(files)
                            println(io, "{\"name\": \"", files[i], "\", \"time\": ", times[i], "}", i == length(files) ? "" : ",")
                        end
                        println(io, "]}")
                    end
                end
                store_log && LogStep(SimLogger, meta, timer)
                meta.StepsTakenForLastOutput = meta.Iteration
                write_seconds += (time_ns() - started) / 1e9
            end
            return nothing
        end

        write_vr_isph_frame!(; initial = true)

        t_sim = initial_time
        for deadline in deadlines
            t_sim >= deadline && continue
            @timeit timer "03 Launch Steps" while t_sim < deadline
                dt_c = CUDA.device!(devs[1]) do
                    GPUPPE.compute_isph_dt(vcoarse.ppe, vcoarse.base.particles.Velocity,
                        vcoarse.base.particles.Acceleration, vcoarse.base.particles.Type,
                        vcoarse.base.kernel, vcoarse.base.constants, SimViscosity, scheme; threads)
                end
                dt_f = CUDA.device!(devs[2]) do
                    GPUPPE.compute_isph_dt(vfine.ppe, vfine.base.particles.Velocity,
                        vfine.base.particles.Acceleration, vfine.base.particles.Type,
                        vfine.base.kernel, vfine.base.constants, SimViscosity, scheme; threads)
                end
                dt_base = min(dt_c, dt_f)
                rem = deadline - t_sim
                dt = meta.GPUClipTimeStepToOutput ? min(dt_base, rem) : dt_base
                dt <= 0.0 && break
                _step_vr_isph!(vcoarse, vfine, limits, t_sim, dt, SimViscosity, scheme, boundary_mode, damping;
                    fastmath, always_inline, use_graph, threads, devs, exchange_ws)
                t_sim += dt
                if meta.GPUClipTimeStepToOutput && abs(deadline - t_sim) <= 1e-12 * max(1.0, abs(deadline))
                    t_sim = deadline
                end
                meta.TotalTime = t_sim
                meta.CurrentTimeStep = T(dt)
                meta.Iteration += 1
            end
            state.graph_batches = vcoarse.ppe.graph_batches + vfine.ppe.graph_batches
            state.direct_batches = vcoarse.ppe.direct_batches + vfine.ppe.direct_batches
            state.graph_capture_failures = vcoarse.ppe.graph_capture_failures + vfine.ppe.graph_capture_failures
            if state.graph_capture_error === nothing
                state.graph_capture_error = vcoarse.ppe.graph_capture_error === nothing ?
                    vfine.ppe.graph_capture_error : vcoarse.ppe.graph_capture_error
            end
            state.readbacks = vcoarse.ppe.readbacks + vfine.ppe.readbacks
            write_vr_isph_frame!()
        end

        replace_resolution_particles!(SimParticles, frame)
        status = "finished"
    catch failure
        if failure isa Union{InterruptException, LiveRunCancelled} && output !== nothing && snapshots !== nothing
            snapshots = map(vd -> solver_resolution_snapshot(vd.base, config.region, limits;
                include_buffers = config.include_buffers, scheme, pressure = Array(vd.pressure)), vdomains)
            replace_resolution_particles!(SimParticles, vcat(snapshots...))
            status = failure isa LiveRunCancelled ? "cancelled" : "interrupted"
        else
            store_log && log_line(SimLogger, "Simulation error: " * sprint(showerror, failure))
            rethrow()
        end
    finally
        try
            try
                output === nothing || output.close_files()
            finally
                history === nothing || close(history)
                free_dual_vr_exchange!(exchange_ws)
            end
        catch
            status = "failed"
            rethrow()
        finally
            if store_log
                if @isdefined(state)
                    log_effective_configuration(SimLogger, configuration_snapshot(state); phase = "variable-resolution ISPH final", to_console = false)
                end
                LogFinal(SimLogger, timer; status)
                close(SimLogger.LoggerIo)
                AutoOpenLogFile(SimLogger, meta)
            end
        end
    end

    elapsed = LOGGER.elapsed_wall_time(SimLogger)
    steps, simulated = meta.Iteration - initial_steps, meta.TotalTime - initial_time
    configuration = configuration_snapshot(state)
    final_state = (;
        particles = SimParticles, floating = nothing, time = meta.TotalTime, iteration = meta.Iteration,
        timestep = meta.CurrentTimeStep, complete = status == "finished",
        resolution = (; coarse = snapshots[1], fine = snapshots[2]),
        resolution_pose = identity_resolution_pose(Val(D)), springs = NamedTuple[],
    )
    performance = (;
        steps, simulated_time = simulated, wall_time_seconds = elapsed,
        mean_timestep = steps > 0 ? simulated / steps : NaN,
        milliseconds_per_step = steps > 0 ? 1e3 * elapsed / steps : NaN,
        mparticle_steps_per_second = NaN,
        output_write_seconds = write_seconds, phase_timings = copy(timer),
        phase_timings_synchronized = meta.GPUSyncTimers,
    )
    cells_all = (vcoarse.base.cells, vfine.base.cells)
    diagnostics = (;
        particle_count = length(SimParticles), output_frames = frames,
        cell_list_rebuilds = sum(c.nrebuilds for c in cells_all),
        grid_dims = (; coarse = Tuple(vcoarse.base.cells.grid.dims), fine = Tuple(vfine.base.cells.grid.dims)),
        periodic_source_rebuilds = 0, periodic_source_count = 0, frozen_particles = 0,
        step_state_readbacks = state.readbacks,
        grid_status_readbacks = sum(c.grid_status_readbacks for c in cells_all),
        capacity_growths = sum(c.capacity_growths for c in cells_all),
        bbox_host_readbacks = sum(c.bbox_host_readbacks for c in cells_all),
        captured_graphs = GPUPPE._captured_graph_count(vcoarse.ppe) + GPUPPE._captured_graph_count(vfine.ppe),
        isph = (;
            coarse_pcg_iters = vcoarse.ppe.total_pcg_iters,
            fine_pcg_iters = vfine.ppe.total_pcg_iters,
            coarse_ppe_solves = vcoarse.ppe.total_steps,
            fine_ppe_solves = vfine.ppe.total_steps,
            max_rel_res = max(vcoarse.ppe.max_rel_res, vfine.ppe.max_rel_res),
        ),
        resolution = (;
            coarse_particles = length(snapshots[1]), fine_particles = length(snapshots[2]),
            capacities = (length(vcoarse.base.particles), length(vfine.base.particles)),
            dormant_slots = (vcoarse.base.cells.frozen_total, vfine.base.cells.frozen_total),
            events = ntuple(idx -> CUDA.device!(devs[idx]) do; Array(vdomains[idx].base.events); end, 2),
            history_path,
        ),
    )
    if dev_info !== nothing
        vr_ex_diag = exchange_ws === nothing ?
            (; mode = :direct_same_device, peak_c2f = 0, peak_f2c = 0, capacity_growths = 0) :
            (; mode = dev_info.transfer_mode, peak_c2f = exchange_ws.c2f.peak_count,
               peak_f2c = exchange_ws.f2c.peak_count,
               capacity_growths = exchange_ws.c2f.growths + exchange_ws.f2c.growths)
        dual_diag = (; devices = dev_info.ordinals, device_names = dev_info.names,
            same_device = dev_info.same_device, peer_access = dev_info.peer_access,
            transfer_mode = dev_info.transfer_mode, mode = :vr_isph_coarse_fine_split,
            domain_devices = (; coarse = dev_info.ordinals[1], fine = dev_info.ordinals[2]),
            vr_exchange = vr_ex_diag)
        diagnostics = merge(diagnostics, (; dual_gpu = dual_diag))
        configuration = merge(configuration, (; effective = merge(configuration.effective, (; dual_gpu = dual_diag))))
    end
    AutoOpenParaview(meta, SimConstants, meta.OutputVariables; pressure_range = ParaviewPressureRange, show_damping = !isempty(damping))
    AutoOpenLiveViewer(meta; viewer = SimLiveViewer)
    result = SimulationResult(final_state, performance, diagnostics, status == "finished" ? :completed : Symbol(status), configuration)
    if SimLiveViewer !== nothing
        end_simulation!(SimLiveViewer, status == "finished" ? "completed" : status,
            SimParticles, performance, diagnostics, configuration, vr_gpu_buffers, nothing;
            final_time = Float64(meta.TotalTime), final_iteration = Int(meta.Iteration),
            final_dt = Float64(meta.CurrentTimeStep), final_frame = Int(frames))
    end
    return result
end
