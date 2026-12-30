# Included in VariableResolution. Each domain keeps dense, uniform-mass
# interaction arrays; only interface reconstruction reads the other domain.
@inline is_dormant(kind) = kind == Frozen

function copy_predictor_kernel!(x,v,rho,types,owners,groups,ghosts,normals,
        xp,vp,rhop,accepted_types,accepted_groups,accepted_ghosts,accepted_normals,n)
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        x[i],v[i],rho[i] = xp[i],vp[i],rhop[i]
        types[i],groups[i] = accepted_types[i],accepted_groups[i]
        if ghosts !== nothing && !isempty(ghosts)
            ghosts[i],normals[i] = accepted_ghosts[i],accepted_normals[i]
        end
        owners[i] = eltype(owners)(i)
    end
    return nothing
end

function scatter_predictor_kernel!(acceleration,rate,rhop,sorted_acceleration,sorted_rate,sorted_density,owners,n)
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        original = owners[i]
        acceleration[original] = sorted_acceleration[i]
        rate[original] = sorted_rate[i]
        rhop[original] = sorted_density[i]
    end
    return nothing
end

"First-order MLS in coordinates scaled by h, with a normalized SPH fallback."
@inline function reconstruct_state(query::SVector{D}, position, velocity, density, types, starts, gridarg,
        kernel, constants, limits, fine, wall_starts = nothing, ::Val{NeedSat} = Val(true)) where {D, NeedSat}
    grid = load_grid(gridarg)
    coordinates = cell_coords(query, bin_scale(grid, kernel.H⁻¹))
    T = eltype(density)
    N = D + 1
    empty_value = SVector{N,Float64}(constants.ρ₀, Tuple(zero(query))...)
    in_grid(grid, coordinates) || return (empty_value, false, 0.0, Inf)
    cell = linear_cell(grid, coordinates)
    vr = vel_rho_pair(velocity, density)
    m0 = constants.m₀
    rho0 = constants.ρ₀
    h_inv = kernel.h⁻¹
    H2 = kernel.H²
    # Accumulate symmetric normal matrix and (ρ - ρ₀, v) RHS in working precision
    # T (subtracting ρ₀ preserves ~10 extra bits of density precision in Float32
    # while running at full FP32 throughput on consumer/workstation Ampere GPUs).
    matrix = zero(SMatrix{N,N,T,N*N})
    rhs = zero(SMatrix{N,N,T,N*N})
    saturation = zero(T)
    nearest = T(Inf)
    for row in cell_rows(grid)
        first, last = row_range(grid, starts, cell, row)
        @inbounds for j in first:last
            kind = types[j]
            kind == Frozen && continue
            disp64 = query - position[j]
            displacement = SVector{D,T}(disp64)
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
                vj, rhoj = if vr !== nothing
                    entry = load_vel_rho(vr, j)
                    entry.vel, entry.rho
                else
                    velocity[j], density[j]
                end
                volume = m0 / rhoj
                if NeedSat
                    gradient = ∇Wᵢⱼ(kernel, q, displacement, d)
                    saturation -= volume * dot(displacement, gradient)
                    nearest = min(nearest, distance_squared)
                end
                basis = SVector{N,T}(one(T), Tuple(-displacement * h_inv)...)
                val = SVector{N,T}(rhoj - rho0, Tuple(vj)...)
                weight = volume * Wᵢⱼ(kernel, q)
                wb = weight * basis
                matrix += wb * transpose(basis)
                rhs += wb * transpose(val)
            end
        end
    end
    if NeedSat && wall_starts !== nothing
        wstarts = resolve_wall_cell_start(wall_starts, grid)
        vol_wall = m0 / rho0
        for row in cell_rows(grid)
            first, last = row_range(grid, wstarts, cell, row)
            @inbounds for j in first:last
                kind = types[j]
                (is_wall(kind) || kind == Floating) || continue
                displacement = SVector{D,T}(query - position[j])
                distance_squared = dot(displacement, displacement)
                distance_squared <= H2 || continue
                d = CUDA.sqrt(distance_squared)
                q = d * h_inv
                gradient = ∇Wᵢⱼ(kernel, q, displacement, d)
                saturation -= vol_wall * dot(displacement, gradient)
            end
        end
    end
    shepard = Float64(matrix[1,1])
    shepard > 0.05 || return (empty_value, false, Float64(saturation), Float64(nearest))
    rhs64 = SMatrix{N,N,Float64,N*N}(rhs)
    mat64 = SMatrix{N,N,Float64,N*N}(matrix)
    value = rhs64[1,:] / shepard
    # h scaling makes this rank check independent of particle spacing. A thin
    # free-surface support can be singular while its Shepard value is usable.
    d_mat, cof1 = _mls_det_and_e1(mat64)
    if abs(d_mat) > 1e-8 * shepard^N
        weights = cof1 / d_mat
        reconstructed = transpose(rhs64) * weights
        rho_rec = reconstructed[1] + Float64(rho0)
        if all(isfinite,reconstructed) && 0.7Float64(rho0) < rho_rec < 1.3Float64(rho0)
            value = reconstructed
        end
    end
    final_val = setindex(value, value[1] + Float64(rho0), 1)
    return (final_val, true, Float64(saturation), Float64(nearest))
end

@inline function _mls_det_and_e1(M::SMatrix{3,3,Float64,9})
    @inbounds begin
        c1 = M[2,2]*M[3,3] - M[2,3]*M[3,2]
        c2 = -(M[2,1]*M[3,3] - M[2,3]*M[3,1])
        c3 = M[2,1]*M[3,2] - M[2,2]*M[3,1]
        d = M[1,1]*c1 + M[1,2]*c2 + M[1,3]*c3
        return d, SVector{3,Float64}(c1, c2, c3)
    end
end

@inline function _mls_det_and_e1(M::SMatrix{4,4,Float64,16})
    @inbounds begin
        s0 = M[3,1]*M[4,2] - M[3,2]*M[4,1]
        s1 = M[3,1]*M[4,3] - M[3,3]*M[4,1]
        s2 = M[3,1]*M[4,4] - M[3,4]*M[4,1]
        s3 = M[3,2]*M[4,3] - M[3,3]*M[4,2]
        s4 = M[3,2]*M[4,4] - M[3,4]*M[4,2]
        s5 = M[3,3]*M[4,4] - M[3,4]*M[4,3]
        c1 =  M[2,2]*s5 - M[2,3]*s4 + M[2,4]*s3
        c2 = -M[2,1]*s5 + M[2,3]*s2 - M[2,4]*s1
        c3 =  M[2,1]*s4 - M[2,2]*s2 + M[2,4]*s0
        c4 = -M[2,1]*s3 + M[2,2]*s1 - M[2,3]*s0
        d  =  M[1,1]*c1 + M[1,2]*c2 + M[1,3]*c3 + M[1,4]*c4
        return d, SVector{4,Float64}(c1, c2, c3, c4)
    end
end

@inline function reconstructed_velocity(value, ::Type{SVector{D,T}}) where {D,T}
    return SVector{D,T}(ntuple(d -> value[d + 1], Val(D)))
end

function reconstruct_buffers_kernel!(position, velocity, density, types,
        source_position, source_velocity, source_density, source_types, starts, grid,
        kernel, constants, limits, fine, source_fine, n, source_limits=limits, source_wall_starts=nothing,
        origin_delta=zero(SVector{length(eltype(position)),Float64}))
    i = thread_index()
    i > n && return nothing
    @inbounds if types[i] == Fluid && buffer_particle(position[i],limits,fine)
        query = SVector{length(eltype(position)),Float64}(position[i]) + origin_delta
        value, valid, _, _ = reconstruct_state(query,source_position,source_velocity,
            source_density,source_types,starts,grid,kernel,constants,source_limits,source_fine,source_wall_starts,Val(false))
        if valid
            density[i] = value[1]
            velocity[i] = reconstructed_velocity(value, eltype(velocity))
        end
    end
    return nothing
end

@inline function blocked_interface(query, normal, position, types, starts, gridarg, kernel, dx, wall_starts = nothing)
    grid = load_grid(gridarg)
    coordinates = cell_coords(query, bin_scale(grid, kernel.H⁻¹))
    in_grid(grid,coordinates) || return false
    cell = linear_cell(grid,coordinates)
    search_starts = wall_starts === nothing ? starts : resolve_wall_cell_start(wall_starts, grid)
    D = length(query)
    for row in cell_rows(grid)
        first, last = row_range(grid,search_starts,cell,row)
        @inbounds for j in first:last
            (is_wall(types[j]) || types[j] == Floating) || continue
            displacement = SVector{D,Float64}(position[j]) - query
            distance_squared = dot(displacement,displacement)
            if distance_squared < dx^2
                nd = dot(normal, displacement)
                if iszero(distance_squared) || nd <= 0.0 || nd * nd < 0.5 * distance_squared
                    return true
                end
            end
        end
    end
    return false
end

function interface_flux_kernel!(points, normals, widths, accumulated_mass,
        position, velocity, density, types, ids, groups, free_slots, allocation, next_id, events,
        target_starts, target_grid, target_kernel,
        source_position, source_velocity, source_density, source_types, starts, grid,
        kernel, constants, target_constants, fluid_marker, limits, source_fine, dt, n, pool = nothing,
        source_limits=limits, id_stride=Int64(2), target_wall_starts=nothing, source_wall_starts=nothing,
        target_origin=zero(SVector{length(eltype(position)),Float64}), source_origin=target_origin)
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        point_world,normal,interface_velocity = resolution_face(limits,points[i],normals[i],dt)
        point_target = point_world - target_origin
        point_source = point_world - source_origin
        if blocked_interface(point_target,normal,position,types,target_starts,target_grid,target_kernel,target_constants.dx,target_wall_starts)
            accumulated_mass[i] = 0
            return nothing
        end
        value, valid, saturation, nearest = reconstruct_state(point_source,source_position,source_velocity,
            source_density,source_types,starts,grid,kernel,constants,source_limits,source_fine,source_wall_starts)
        wet = saturation > 1.5 || nearest < min(constants.dx,target_constants.dx)^2
        valid && wet || return nothing
        incoming_mass = -value[1] * dot(reconstructed_velocity(value, typeof(point_world)) - interface_velocity,
            normal) * widths[i] * dt
        m0 = Float64(target_constants.m₀)
        dx = Float64(target_constants.dx)
        denom = value[1] * widths[i]
        budget = max(accumulated_mass[i] + incoming_mass, -0.25m0)
        while budget >= m0
            request = CUDA.atomic_add!(pointer(allocation,1),Int32(1)) + Int32(1)
            if request > (pool === nothing ? length(free_slots) : length(types) - pool[1])
                CUDA.atomic_xchg!(pointer(allocation,2),Int32(1))
                break
            end
            slot = pool === nothing ? free_slots[request] : pool[1] + request
            if slot == 0
                CUDA.atomic_xchg!(pointer(allocation,2),Int32(1))
                break
            end
            inward = 0.5dx + (denom > 0 ? clamp((budget - m0) / denom, 0.0, dx) : 0.0)
            position[slot] = eltype(position)(point_target - inward * normal)
            velocity[slot] = reconstructed_velocity(value, eltype(velocity))
            density[slot] = value[1]
            ids[slot] = CUDA.atomic_add!(pointer(next_id,1),id_stride)
            groups[slot] = eltype(groups)(fluid_marker)
            types[slot] = Fluid
            budget -= m0
            CUDA.atomic_add!(pointer(events,1),Int64(1))
        end
        accumulated_mass[i] = budget
    end
    return nothing
end

function retire_particles_kernel!(position, velocity, density, types, events, limits, fine, reference_density, n)
    i = thread_index()
    i > n && return nothing
    @inbounds if types[i] == Fluid
        nonfinite = !all(isfinite,position[i]) || !all(isfinite,velocity[i]) || !isfinite(density[i])
        density_out = !nonfinite && (density[i] < 0.7reference_density || density[i] > 1.3reference_density)
        if nonfinite || density_out || outside_domain(position[i],limits,fine)
            types[i] = Frozen
            position[i] = zero(eltype(position))
            velocity[i] = zero(eltype(velocity))
            CUDA.atomic_add!(pointer(events,nonfinite ? 4 : density_out ? 3 : 2),Int64(1))
        end
    end
    return nothing
end
