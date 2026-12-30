# Included inside GPUKernels. The original path keeps its vector RHS and
# arithmetic; the updated path accumulates a packed (density, velocity) pair
# without a dead zero slot for `b[1, 2]`, saving a register and log2(K) warp shuffles.
struct UpdatedMDBCRHS{D, N, T}
    density::SVector{N, T}
    velocity::SVector{D, SVector{N, T}}
end
@inline Base.zero(::Type{UpdatedMDBCRHS{D, N, T}}) where {D, N, T} =
    UpdatedMDBCRHS{D, N, T}(zero(SVector{N, T}), SVector{D, SVector{N, T}}(ntuple(_ -> zero(SVector{N, T}), Val(D))))
@inline function lanes_sum(rhs::UpdatedMDBCRHS{D, N, T}, ::Val{K}) where {D, N, T, K}
    K == 1 && return rhs
    return UpdatedMDBCRHS{D, N, T}(lanes_sum(rhs.density, Val(K)),
        SVector{D, SVector{N, T}}(ntuple(c -> lanes_sum(rhs.velocity[c], Val(K)), Val(D))))
end

@inline function mdbc_accumulate(b::SVector{N, T}, mass, W, grad, VW, V, velocity, j) where {N, T}
    return b + SVector{N, T}(mass * W, (mass * grad)...)
end

@inline function mdbc_accumulate(b::UpdatedMDBCRHS{D, N, T}, mass, W, grad, VW, V, velocity, j) where {D, N, T}
    @inbounds vⱼ = velocity[j]
    w_col = SVector{N, T}(VW, (V * grad)...)
    return UpdatedMDBCRHS{D, N, T}(
        b.density + SVector{N, T}(mass * W, (mass * grad)...),
        SVector{D, SVector{N, T}}(ntuple(c -> b.velocity[c] + w_col * vⱼ[c], Val(D))),
    )
end
@inline function mdbc_accumulate_vel(b::UpdatedMDBCRHS{D, N, T}, mass, W, grad, VW, V, vⱼ) where {D, N, T}
    w_col = SVector{N, T}(VW, (V * grad)...)
    return UpdatedMDBCRHS{D, N, T}(
        b.density + SVector{N, T}(mass * W, (mass * grad)...),
        SVector{D, SVector{N, T}}(ntuple(c -> b.velocity[c] + w_col * vⱼ[c], Val(D))),
    )
end
@inline mdbc_accumulate_vel(b::SVector{N, T}, mass, W, grad, VW, V, vⱼ) where {N, T} =
    mdbc_accumulate(b, mass, W, grad, VW, V, nothing, Int32(0))

# Zero-VRAM arithmetic slot/owner mapping for partitioned SalihBC runs without
# fixed-grid freezing or open boundaries, where walls always occupy (n_fluid+1):n_total.
struct PartitionedWallSlots
    n_fluid::Int32
    n_total::Int32
end
Base.length(s::PartitionedWallSlots) = Int(s.n_total)
@inline Base.getindex(s::PartitionedWallSlots, i::Integer) = i > s.n_fluid ? (Int32(i) - s.n_fluid) : Int32(0)

struct PartitionedWallOwners
    n_fluid::Int32
    n_wall::Int32
end
Base.length(o::PartitionedWallOwners) = Int(o.n_wall)
@inline Base.getindex(o::PartitionedWallOwners, owner::Integer) = o.n_fluid + Int32(owner)

@inline boundary_slot(::Nothing, types, i) = Int32(0)
@inline function boundary_slot(data, types, i)
    @inbounds return is_pressure_boundary(types[i]) ? (data.slots === nothing ? i : data.slots[i]) : Int32(0)
end
@inline boundary_enabled(::Nothing, slot) = true
@inline boundary_enabled(data, slot) = @inbounds slot == 0 || data.active[slot]
@inline boundary_velocity(::Nothing, velocity, types, i, slot) = @inbounds velocity[i]
@inline boundary_velocity(data, velocity, types, i, slot) = @inbounds (data.velocity !== nothing && is_pressure_boundary(types[i])) ?
    (slot == 0 ? zero(eltype(velocity)) : data.velocity[slot]) : velocity[i]
@inline boundary_viscous_velocity(::Nothing, velocity, types, i, slot) = @inbounds velocity[i]
@inline boundary_viscous_velocity(data, velocity, types, i, slot) = @inbounds is_pressure_boundary(types[i]) ?
    (slot == 0 ? zero(eltype(velocity)) : data.tangent_velocity[slot]) : velocity[i]

# Project fluid-wall laminar viscous velocity differences onto the wall tangent plane
# (since ∂v_n/∂n ≡ 0 at an impermeable no-slip wall in incompressible flow).
# Preserves exact pair antisymmetry (F_ij = -F_ji) and energy dissipation (-||dv_t||^2 <= 0);
# compiles to a no-op for boundary modes without `wall_normals`.
# With `fluid_wall_normals`, the wall direction is the one seen by the fluid particle. The averaged direction of a wall
# particle points between two faces at an edge, and nowhere in a thin plate with fluid on both sides, which would
# weaken the friction. `i` and `j` are the particle indices.
@inline project_wall_viscous_velocity(::Any, dv, wall_i::Bool, slot_i, wall_j::Bool, slot_j, i, j) = dv
@inline function project_wall_viscous_velocity(data::NamedTuple, dv, wall_i::Bool, slot_i, wall_j::Bool, slot_j, i, j)
    hasproperty(data, :wall_normals) || return dv
    wall_i == wall_j && return dv
    w_slot = wall_i ? slot_i : slot_j
    w_slot == 0 && return dv
    n̂ = wall_friction_normal(data, w_slot, wall_i ? j : i)
    return dv - dot(dv, n̂) * n̂
end
@inline wall_friction_normal(data, w_slot, fluid) =
    @inbounds hasproperty(data, :fluid_wall_normals) ? data.fluid_wall_normals[fluid] : data.wall_normals[w_slot]

# Non-clamping, acoustically stable SalihBC free-surface wall-adhesion cancellation:
# - Away from walls (g_wall = 0): identically zero (exact fluid-fluid momentum conservation).
# - On submerged walls (MovingSquare, Cavity, Poiseuille): g_fluid + g_wall ≈ 0 -> alpha = 0,
#   leaving submerged boundary layers and drag completely undisturbed.
# - On free-surface walls (DamBreak, Sloshing): alpha -> 1. Whenever the fluid-wall pressure
#   acceleration a_wall_p pulls fluid INTO the wall (dot(a_wall_p, g_wall) > 0, since g_wall
#   points into the wall), cancelling only that inward-pulling wall-normal component brings
#   wall suction to zero without clamping pressure and with ∂a_n/∂ρ_i >= 0 everywhere
#   (eliminating both wall sticking and anti-restoring cavitation runaways).
@inline salih_anti_stick_enabled(::Any) = false
@inline salih_anti_stick_enabled(data::NamedTuple) = hasproperty(data, :wall_normals)

@inline function salih_anti_stick_accel(a_tot_p::SVector{D, T}, a_wall_p::SVector{D, T},
                                        g_fluid::SVector{D, T}, g_wall::SVector{D, T}) where {D, T}
    gw2 = dot(g_wall, g_wall)
    gw2 > zero(T) || return zero(g_wall)
    pull = min(dot(a_wall_p, g_wall), dot(a_tot_p, g_wall))
    pull > zero(T) || return zero(g_wall)
    proj = dot(g_fluid + g_wall, g_wall)
    proj > zero(T) || return zero(g_wall)
    alpha = min(one(T), proj / (T(0.15) * gw2))
    return -(alpha * (pull / gw2)) * g_wall
end

@inline function salih_anti_stick_accel_proj(aw_g::T, af_g::T, gf_g::T, gw2::T, g_wall::SVector{D, T}) where {D, T}
    gw2 > zero(T) || return zero(g_wall)
    pull = min(aw_g, af_g + aw_g)
    pull > zero(T) || return zero(g_wall)
    proj = gf_g + gw2
    proj > zero(T) || return zero(g_wall)
    alpha = min(one(T), proj / (T(0.15) * gw2))
    return -(alpha * (pull / gw2)) * g_wall
end

@inline contact_offsets(data) = hasproperty(data, :contact_offsets) ? data.contact_offsets :
    (hasproperty(data, :wall_normals) ? data.wall_normals : nothing)
@inline salih_contact_enabled(data) = hasproperty(data, :wall_normals) && !hasproperty(data, :contact_offsets)
@inline free_slip_contact_enabled(data) = hasproperty(data, :free_slip_contact)

# Geometry-free SalihBC directed normal contact using unit outward `wall_normals` (`n_hat`).
# Identically zero outside the physical wall surface (`|x_f - x_w| >= 0.65 dx` or
# `dot(x_f - x_w, n_hat) >= 0.55 dx`), so submerged stagnation faces (MovingSquare),
# hydrostatic tanks, laminar channels, and floating-roll benchmarks remain undisturbed.
@inline function salih_normal_contact_rate(normal::SVector{D,T}, separation, relative_velocity, dx, sound_speed) where {D,T}
    distance_squared = dot(separation, separation)
    n2 = dot(normal, normal)
    if !(n2 > T(0.25) && distance_squared < (T(0.60) * dx)^2)
        return zero(normal)
    end
    inv_dx = inv(dx)
    depth = dot(separation, normal) * inv_dx
    depth < T(0.50) || return zero(normal)
    overlap = clamp(T(0.50) - depth, zero(T), T(0.25))
    ramp = clamp(overlap * T(4), zero(T), one(T))
    inward_speed = max(zero(T), -dot(relative_velocity, normal))
    return (sound_speed * inv_dx * ramp * (inward_speed + sound_speed * overlap)) * normal
end

# The physical surface is halfway between a boundary particle and its ghost.
# Return a normal acceleration per unit neighbor volume. The caller weights
# both sides of a pair with the opposite particle's interaction mass.
@inline function normal_contact_rate(offset::SVector{D,T}, separation, relative_velocity, dx, sound_speed) where {D,T}
    distance_squared = dot(separation, separation)
    length_squared = dot(offset, offset)
    if !(zero(T) < length_squared < (T(1.75)*dx)^2 && distance_squared < (T(1.25)*dx)^2)
        return zero(offset)
    end
    inv_length = inv(sqrt(length_squared))
    length_offset = length_squared * inv_length
    normal = offset * inv_length
    depth = dot(separation, normal) * inv_length
    depth < T(0.75) || return zero(offset)
    ramp = clamp(T(3) - T(4)*depth, zero(T), one(T))
    inward_speed = max(zero(T), -dot(relative_velocity, normal))
    inv_dx = inv(dx)
    overlap = clamp((T(0.5) - depth)*length_offset*inv_dx, zero(T), T(0.25))
    return (sound_speed*inv_dx * ramp * (inward_speed + sound_speed*overlap)) * normal
end

@inline function normal_contact_rate(data, offset::SVector{D,T}, separation, relative_velocity, dx, sound_speed) where {D,T}
    if salih_contact_enabled(data)
        return salih_normal_contact_rate(offset, separation, relative_velocity, dx, sound_speed)
    end
    if !free_slip_contact_enabled(data)
        return normal_contact_rate(offset, separation, relative_velocity, dx, sound_speed)
    end
    offset_squared = dot(offset, offset)
    if !(zero(T) < offset_squared < (T(1.75) * dx)^2 && dot(separation, separation) < (T(1.7) * dx)^2)
        return zero(offset)
    end
    offset_length = sqrt(offset_squared)
    normal = offset / offset_length
    gap = dot(separation, normal) - offset_length / 2
    # Leave the initial half-spacing gap unloaded. Ramp the approach damping
    # before the fluid centre reaches the spring's half-spacing clearance.
    activation = clamp((T(0.7) * dx - gap) / (T(0.3) * dx), zero(T), one(T))
    overlap = max(T(0.5) * dx - gap, zero(T))
    frequency = T(0.25) * sound_speed / dx
    inward_speed = max(-dot(relative_velocity, normal), zero(T))
    return frequency * (4 * activation * inward_speed + frequency * overlap) * normal
end

# An infinity-norm condition estimate uses only fixed-size arithmetic, including
# on CUDA (no LAPACK/SVD). DualSPHysics uses dx^2 * norm(A, Inf) * norm(inv(A), Inf).
@inline function mdbc_matrix_norm(A::SMatrix{N, N, T}) where {N, T}
    result = zero(T)
    for i in 1:N
        row = zero(T)
        for j in 1:N
            row += abs(A[i, j])
        end
        result = max(result, row)
    end
    return result
end

# Single-pass 3x3 and 4x4 determinant + adjugate via 2x2 minors.
# Avoids computing det(A) twice (once for the guard and again inside StaticArrays.inv)
# and allows evaluating the infinity-norm condition estimate and first-row solution
# directly from the adjugate without forming inv(A) as a second 16-register matrix.
@inline function _mdbc_det_and_adjugate(A::SMatrix{3, 3, T}) where {T}
    @inbounds begin
        a11, a21, a31 = A[1, 1], A[2, 1], A[3, 1]
        a12, a22, a32 = A[1, 2], A[2, 2], A[3, 2]
        a13, a23, a33 = A[1, 3], A[2, 3], A[3, 3]
    end
    j11 = a22 * a33 - a23 * a32
    j12 = a13 * a32 - a12 * a33
    j13 = a12 * a23 - a13 * a22
    d = muladd(a11, j11, muladd(a21, j12, a31 * j13))
    j21 = a23 * a31 - a21 * a33
    j22 = a11 * a33 - a13 * a31
    j23 = a13 * a21 - a11 * a23
    j31 = a21 * a32 - a22 * a31
    j32 = a12 * a31 - a11 * a32
    j33 = a11 * a22 - a12 * a21
    adj = SMatrix{3, 3, T, 9}(j11, j21, j31, j12, j22, j32, j13, j23, j33)
    return d, adj
end

@inline function _mdbc_det_and_minors(A::SMatrix{4, 4, T}) where {T}
    @inbounds begin
        a11, a21, a31, a41 = A[1, 1], A[2, 1], A[3, 1], A[4, 1]
        a12, a22, a32, a42 = A[1, 2], A[2, 2], A[3, 2], A[4, 2]
        a13, a23, a33, a43 = A[1, 3], A[2, 3], A[3, 3], A[4, 3]
        a14, a24, a34, a44 = A[1, 4], A[2, 4], A[3, 4], A[4, 4]
    end
    s0 = a11 * a22 - a12 * a21
    s1 = a11 * a23 - a13 * a21
    s2 = a11 * a24 - a14 * a21
    s3 = a12 * a23 - a13 * a22
    s4 = a12 * a24 - a14 * a22
    s5 = a13 * a24 - a14 * a23
    c5 = a33 * a44 - a34 * a43
    c4 = a32 * a44 - a34 * a42
    c3 = a32 * a43 - a33 * a42
    c2 = a31 * a44 - a34 * a41
    c1 = a31 * a43 - a33 * a41
    c0 = a31 * a42 - a32 * a41
    d = s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0
    return d, (s0, s1, s2, s3, s4, s5, c0, c1, c2, c3, c4, c5)
end

@inline function _mdbc_adjugate_from_minors(A::SMatrix{4, 4, T}, m) where {T}
    s0, s1, s2, s3, s4, s5, c0, c1, c2, c3, c4, c5 = m
    @inbounds begin
        a11, a21, a31, a41 = A[1, 1], A[2, 1], A[3, 1], A[4, 1]
        a12, a22, a32, a42 = A[1, 2], A[2, 2], A[3, 2], A[4, 2]
        a13, a23, a33, a43 = A[1, 3], A[2, 3], A[3, 3], A[4, 3]
        a14, a24, a34, a44 = A[1, 4], A[2, 4], A[3, 4], A[4, 4]
    end
    j11 =  a22 * c5 - a23 * c4 + a24 * c3
    j12 = -a12 * c5 + a13 * c4 - a14 * c3
    j13 =  a42 * s5 - a43 * s4 + a44 * s3
    j14 = -a32 * s5 + a33 * s4 - a34 * s3

    j21 = -a21 * c5 + a23 * c2 - a24 * c1
    j22 =  a11 * c5 - a13 * c2 + a14 * c1
    j23 = -a41 * s5 + a43 * s2 - a44 * s1
    j24 =  a31 * s5 - a33 * s2 + a34 * s1

    j31 =  a21 * c4 - a22 * c2 + a24 * c0
    j32 = -a11 * c4 + a12 * c2 - a14 * c0
    j33 =  a41 * s4 - a42 * s2 + a44 * s0
    j34 = -a31 * s4 + a32 * s2 - a34 * s0

    j41 = -a21 * c3 + a22 * c1 - a23 * c0
    j42 =  a11 * c3 - a12 * c1 + a13 * c0
    j43 = -a41 * s3 + a42 * s1 - a43 * s0
    j44 =  a31 * s3 - a32 * s1 + a33 * s0

    return SMatrix{4, 4, T, 16}(
        j11, j21, j31, j41,
        j12, j22, j32, j42,
        j13, j23, j33, j43,
        j14, j24, j34, j44,
    )
end

@inline function _mdbc_solve(A::SMatrix{3, 3, T}, b::SVector{3, T}) where {T}
    d_det, adj = _mdbc_det_and_adjugate(A)
    if abs(d_det) >= T(1e-3)
        return true, (adj * b) * inv(d_det)
    end
    return false, zero(b)
end

@inline function _mdbc_solve(A::SMatrix{4, 4, T}, b::SVector{4, T}) where {T}
    d_det, minors = _mdbc_det_and_minors(A)
    if abs(d_det) >= T(1e-3)
        return true, (_mdbc_adjugate_from_minors(A, minors) * b) * inv(d_det)
    end
    return false, zero(b)
end

@inline function _mdbc_solve(A::SMatrix{N, N, T}, b::SVector{N, T}) where {N, T}
    if abs(det(A)) >= T(1e-3)
        return true, A \ b
    end
    return false, zero(b)
end

@inline function updated_ghost_density(A::SMatrix{3, 3, T}, b, reference_density, dx = one(T)) where {T}
    weight = A[1, 1]
    if !(isfinite(weight) && weight > zero(T))
        return reference_density
    end
    density = b[1] / weight
    if weight < T(0.1)
        density = max(reference_density, density)
    else
        d, adj = _mdbc_det_and_adjugate(A)
        if abs(d) >= T(0.001)
            inv_d = inv(d)
            condition = (dx^2 * mdbc_matrix_norm(A) * mdbc_matrix_norm(adj)) * abs(inv_d)
            if isfinite(condition) && condition <= T(50)
                @inbounds density = muladd(adj[1, 1], b[1], muladd(adj[1, 2], b[2], adj[1, 3] * b[3])) * inv_d
            end
        end
    end
    return isfinite(density) && density > zero(T) ? density : reference_density
end

@inline function updated_ghost_density(A::SMatrix{4, 4, T}, b, reference_density, dx = one(T)) where {T}
    weight = A[1, 1]
    if !(isfinite(weight) && weight > zero(T))
        return reference_density
    end
    density = b[1] / weight
    if weight < T(0.1)
        density = max(reference_density, density)
    else
        d, minors = _mdbc_det_and_minors(A)
        if abs(d) >= T(0.001)
            adj = _mdbc_adjugate_from_minors(A, minors)
            inv_d = inv(d)
            condition = (dx^2 * mdbc_matrix_norm(A) * mdbc_matrix_norm(adj)) * abs(inv_d)
            if isfinite(condition) && condition <= T(50)
                @inbounds density = muladd(adj[1, 1], b[1], muladd(adj[1, 2], b[2], muladd(adj[1, 3], b[3], adj[1, 4] * b[4]))) * inv_d
            end
        end
    end
    return isfinite(density) && density > zero(T) ? density : reference_density
end

@inline function updated_ghost_density(A::SMatrix{N, N, T}, b, reference_density, dx = one(T)) where {N, T}
    weight = A[1, 1]
    if !(isfinite(weight) && weight > zero(T))
        return reference_density
    end
    density = b[1] / weight
    if weight < T(0.1)
        density = max(reference_density, density)
    elseif abs(det(A)) >= T(0.001)
        inverse = inv(A)
        condition = dx^2 * mdbc_matrix_norm(A) * mdbc_matrix_norm(inverse)
        if isfinite(condition) && condition <= T(50)
            density = (inverse * b)[1]
        end
    end
    return isfinite(density) && density > zero(T) ? density : reference_density
end

@inline function updated_ghost_velocity(A::SMatrix{3, 3, T}, b_vel::SVector{2, SVector{3, T}}, dx = one(T)) where {T}
    weight = A[1, 1]
    if !(isfinite(weight) && weight > zero(T))
        return zero(SVector{2, T})
    end
    @inbounds bx, by = b_vel[1], b_vel[2]
    shep = SVector{2, T}(bx[1] / weight, by[1] / weight)
    if weight >= T(0.1)
        d, adj = _mdbc_det_and_adjugate(A)
        if abs(d) >= T(0.001)
            inv_d = inv(d)
            condition = (dx^2 * mdbc_matrix_norm(A) * mdbc_matrix_norm(adj)) * abs(inv_d)
            if isfinite(condition) && condition <= T(50)
                @inbounds begin
                    vx = muladd(adj[1, 1], bx[1], muladd(adj[1, 2], bx[2], adj[1, 3] * bx[3])) * inv_d
                    vy = muladd(adj[1, 1], by[1], muladd(adj[1, 2], by[2], adj[1, 3] * by[3])) * inv_d
                end
                if isfinite(vx) && isfinite(vy)
                    return SVector{2, T}(vx, vy)
                end
            end
        end
    end
    return shep
end

@inline function updated_ghost_velocity(A::SMatrix{4, 4, T}, b_vel::SVector{3, SVector{4, T}}, dx = one(T)) where {T}
    weight = A[1, 1]
    if !(isfinite(weight) && weight > zero(T))
        return zero(SVector{3, T})
    end
    @inbounds bx, by, bz = b_vel[1], b_vel[2], b_vel[3]
    shep = SVector{3, T}(bx[1] / weight, by[1] / weight, bz[1] / weight)
    if weight >= T(0.1)
        d, minors = _mdbc_det_and_minors(A)
        if abs(d) >= T(0.001)
            adj = _mdbc_adjugate_from_minors(A, minors)
            inv_d = inv(d)
            condition = (dx^2 * mdbc_matrix_norm(A) * mdbc_matrix_norm(adj)) * abs(inv_d)
            if isfinite(condition) && condition <= T(50)
                @inbounds begin
                    vx = muladd(adj[1, 1], bx[1], muladd(adj[1, 2], bx[2], muladd(adj[1, 3], bx[3], adj[1, 4] * bx[4]))) * inv_d
                    vy = muladd(adj[1, 1], by[1], muladd(adj[1, 2], by[2], muladd(adj[1, 3], by[3], adj[1, 4] * by[4]))) * inv_d
                    vz = muladd(adj[1, 1], bz[1], muladd(adj[1, 2], bz[2], muladd(adj[1, 3], bz[3], adj[1, 4] * bz[4]))) * inv_d
                end
                if isfinite(vx) && isfinite(vy) && isfinite(vz)
                    return SVector{3, T}(vx, vy, vz)
                end
            end
        end
    end
    return shep
end

@inline function updated_ghost_velocity(A::SMatrix{N, N, T}, b_vel::SVector{D, SVector{N, T}}, dx = one(T)) where {N, D, T}
    weight = A[1, 1]
    if !(isfinite(weight) && weight > zero(T))
        return zero(SVector{D, T})
    end
    shep = SVector{D, T}(ntuple(c -> b_vel[c][1] / weight, Val(D)))
    if weight >= T(0.1) && abs(det(A)) >= T(0.001)
        inverse = inv(A)
        condition = dx^2 * mdbc_matrix_norm(A) * mdbc_matrix_norm(inverse)
        if isfinite(condition) && condition <= T(50)
            v = SVector{D, T}(ntuple(c -> (inverse * b_vel[c])[1], Val(D)))
            if all(isfinite, v)
                return v
            end
        end
    end
    return shep
end

@inline function cloned_boundary_pressure(density, normal, displacement, gravity, acceleration, c₀, ρ₀)
    # Momentum balance gives grad(P) = rho0 * (gravity - wall acceleration).
    # displacement is xb - xg: a submerged bottom wall has greater pressure.
    # Evaluate P_g with the fluid's Tait γ=7 EOS so cloned walls have zero EOS jump.
    return EquationOfStateGamma7(density, c₀, ρ₀) +
        ρ₀ * dot(gravity - acceleration, normal) * dot(displacement, normal)
end

@inline function cloned_boundary_state(density, normal, displacement, gravity, acceleration, c₀, ρ₀)
    pressure = cloned_boundary_pressure(density, normal, displacement, gravity, acceleration, c₀, ρ₀)
    return inverse_equation_of_state_gamma7_clamped(pressure, c₀, ρ₀)
end

@inline function approaching_wall_pressure(wall_velocity, ghost_velocity, normal, c₀, ρ₀)
    return (ρ₀ * c₀) * max(zero(c₀), dot(wall_velocity - ghost_velocity, normal))
end

@inline wall_acceleration(::Nothing, groups, i, step, velocity) = zero(velocity)
@inline function wall_acceleration(motion, groups, i, step, velocity)
    @inbounds begin
        group = Int(groups[i])
        motion.has[group] && motion.move_particles[group] || return zero(velocity)
        dt = step_dt(step)
        dt > zero(dt) || return zero(velocity)
        previous_time = step_time(step) - dt
        start = motion.start[group]
        stop = start + motion.duration[group]
        previous = motion.velocity[group] * motion.direction[group] * (start <= previous_time <= stop)
        return (velocity - previous) / dt
    end
end

@inline prescribed_wall_acceleration(motion, group, coefficient_slot, position, zero_acc) = zero_acc
@inline prescribed_ghost_offset(motion, group, coefficient_slot, normal0) = normal0
@inline prescribed_surface_velocity(motion, group, coefficient_slot, normal0, velocity) = velocity
@inline prepare_prescribed_mdbc!(motion, step, fraction) = nothing

@inline floating_wall_acceleration(::Nothing, position, i, step) = zero(position)
@inline function floating_wall_acceleration(state::NamedTuple, position::SVector{2,TP}, i, step) where TP
    T = eltype(eltype(state.acceleration))
    @inbounds begin
        b = state.pose.body[state.pose.groups[i]]
        step_time(step) < state.pause[b] && return zero(SVector{2,T})
        r = SVector{2,T}(position - state.center[b])
        omega, alpha = state.omega[b], state.angular_acceleration[b]
        return SVector{2,T}(state.acceleration[b]) + SVector(-alpha*r[2], alpha*r[1]) - omega^2*r
    end
end
@inline function floating_wall_acceleration(state::NamedTuple, position::SVector{3,TP}, i, step) where TP
    T = eltype(eltype(state.acceleration))
    @inbounds begin
        b = state.pose.body[state.pose.groups[i]]
        step_time(step) < state.pause[b] && return zero(SVector{3,T})
        r = SVector{3,T}(position - state.center[b])
        omega, alpha = state.omega[b], state.angular_acceleration[b]
        return SVector{3,T}(state.acceleration[b]) + cross(alpha, r) + cross(omega, cross(omega, r))
    end
end

@inline floating_surface_velocity(::Nothing, offset, velocity, i) = velocity
@inline function floating_surface_velocity(state::NamedTuple, offset::SVector{2,T}, velocity, i) where T
    @inbounds omega = state.omega[state.pose.body[state.pose.groups[i]]]
    return velocity + SVector(-omega*offset[2], omega*offset[1]) / 2
end
@inline function floating_surface_velocity(state::NamedTuple, offset::SVector{3,T}, velocity, i) where T
    @inbounds omega = state.omega[state.pose.body[state.pose.groups[i]]]
    return velocity + cross(omega, offset) / 2
end

function updated_mdbc_kernel!(Density::AbstractVector{T}, Position::AbstractVector{SVector{D, TP}},
                              Pairs, Velocity, GhostPoints, GhostNormals, GhostIndex, ParticleType,
                              CellStart, gridarg, step, SimKernel, SimConstants, data, motion, groups,
                              prescribed_motion, coefficient_slot::Int32,
                              InvDensity, Pressure, ::Val{K}, ::Val{Compact}, nghost::Int32, periodicity, periodic_bounds,
                              ::Val{MirrorViscosity}, ::Val{NormalImpedance}, floating_state = nothing,
                              fluid_only::Val = Val(false), vel_rho = nothing,
                              cell_overflow = nothing, sph_clip::Val = Val(false), ghost_cache = nothing,
                              owner_subset = nothing, ::Val{FreeSlip} = Val(false)) where {T, D, TP, K, Compact, MirrorViscosity, NormalImpedance, FreeSlip}
    step_active(step) || return nothing
    grid = load_grid(gridarg)
    t = thread_index()
    idx = (t - Int32(1)) ÷ Int32(K) + Int32(1)
    lane = (t - Int32(1)) % Int32(K)
    valid = idx <= _ghost_subset_count(owner_subset, nghost)
    N = D + 1
    A = _mdbc_init_matrix(Val(D), T, Val(SPHKernels.has_radial_gradient(SimKernel)))
    b = zero(UpdatedMDBCRHS{D, N, T})
    owner = Int32(1)
    i = Int32(1)
    slot = Int32(1)
    gp = zero(SVector{D, TP})
    @inbounds if valid
        owner = _ghost_owner_index(owner_subset, idx)
        i_tmp = GhostIndex[owner]
        valid = ParticleType[i_tmp] != Frozen
        if valid
            if ghost_cache !== nothing
                meta = ghost_cache.meta[owner]
                if meta.row_mask == GHOST_CACHE_DYNAMIC_MASK
                    valid = false
                end
            else
                i = i_tmp
                slot = Compact ? owner : i
                s = cell_size(grid, SimKernel.H)
                gp = GhostPoints[slot]
                # Normals in this package store the boundary-to-ghost displacement.
                # Reconstruct translating ghosts from the evaluated particle position.
                if ParticleType[i] == Moving
                    group_i = groups === nothing ? Int32(0) : Int32(groups[i])
                    gp = Position[i] + SVector{D, TP}(prescribed_ghost_offset(prescribed_motion, group_i, coefficient_slot, GhostNormals[slot]))
                elseif ParticleType[i] == Floating
                    pose = floating_state === nothing ? nothing : floating_state.pose
                    gp = Position[i] + SVector{D,TP}(floating_ghost_offset(pose, GhostNormals[slot], i))
                end
                b, A = mdbc_neighborhood(b, A, gp, Pairs, Position, grid, CellStart, s,
                    Density, ParticleType, SimKernel, SimConstants.m₀, lane, Val(K), Velocity, InvDensity, periodicity, periodic_bounds, fluid_only, vel_rho, cell_overflow, sph_clip)
            end
        end
    end
    if ghost_cache !== nothing
        row_mask_i = valid ? (@inbounds ghost_cache.meta[owner].row_mask) : UInt32(0)
        if _warp_or_u32(row_mask_i) != UInt32(0)
            s = cell_size(grid, SimKernel.H)
            ref = valid ? load_cached_ghost_ref(ghost_cache.ref, owner) : zero(eltype(ghost_cache.ref))
            lg = valid ? (@inbounds ghost_cache.meta[owner].lg) : ntuple(_ -> Int32(0), Val(D))
            b, A = mdbc_rows_cached(b, A, ref, lg, row_mask_i, grid, CellStart, Pairs, s,
                Density, ParticleType, SimKernel, SimConstants.m₀, lane, Val(K), Velocity, InvDensity, fluid_only, vel_rho, cell_overflow, sph_clip)
        end
    end
    if K > 1
        b = lanes_sum(b, Val(K))
        A = lanes_sum(A, Val(K))
    end
    @inbounds if valid && lane == Int32(0)
        if ghost_cache !== nothing
            i = GhostIndex[owner]
            slot = Compact ? owner : i
        end
        A_mat = _mdbc_to_smatrix(A)
        (; ρ₀, c₀, g) = SimConstants
        # Sum Vj (xj-xg) dot grad(Wgj), the divergence of position.
        divergence = zero(T)
        for k in 2:N
            divergence += A_mat[k, k]
        end
        active = isfinite(divergence) && divergence > zero(T) && A_mat[1, 1] > zero(T)
        state_slot = data.slots === nothing ? i : owner
        data.active[state_slot] = active
        density = updated_ghost_density(A_mat, b.density, ρ₀, SimConstants.dx)
        normal = ghost_cache === nothing && (ParticleType[i] == Floating || ParticleType[i] == Moving) ? SVector{D,T}(gp - Position[i]) : GhostNormals[slot]
        offsets = contact_offsets(data)
        offsets === nothing || (offsets[state_slot] = normal)
        n2 = dot(normal, normal)
        normal = n2 > zero(T) ? normal * CUDA.rsqrt(n2) : zero(normal)
        gravity = ConstructGravitySVector(normal, -g)
        # Interaction acceleration is not the prescribed wall acceleration.
        acceleration = if ghost_cache !== nothing
            zero(normal)
        elseif ParticleType[i] == Moving
            wall_acceleration(motion, groups, i, step, Velocity[i]) +
                prescribed_wall_acceleration(prescribed_motion, groups === nothing ? Int32(0) : Int32(groups[i]), coefficient_slot, Position[i], zero(normal))
        elseif ParticleType[i] == Floating
            floating_wall_acceleration(floating_state, Position[i], i, step)
        else
            zero(normal)
        end
        diff = ghost_cache !== nothing ? ghost_cache.diff[owner] : SVector{D, T}(Position[i] - gp)
        ghost_velocity = active ? updated_ghost_velocity(A_mat, b.velocity, SimConstants.dx) : zero(normal)
        wall_velocity = Velocity[i]
        ρ_wall = ρ₀
        p_wall = zero(T)
        if active
            pressure = cloned_boundary_pressure(density, normal, diff, gravity, acceleration, c₀, ρ₀)
            if NormalImpedance
                pressure += approaching_wall_pressure(wall_velocity, ghost_velocity, normal, c₀, ρ₀)
            end
            ρ_wall, p_wall = inverse_equation_of_state_gamma7_clamped(pressure, c₀, ρ₀)
        end
        Density[i] = ρ_wall
        if vel_rho !== nothing && !(Density isa VelRhoRhoView)
            store_vel_rho!(vel_rho, i, wall_velocity, ρ_wall)
        end
        store_inverse_density!(InvDensity, i, ρ_wall)
        store_pressure!(Pressure, i, iszero(SimConstants.BackgroundPressure) ? p_wall : p_wall + SimConstants.BackgroundPressure)
        # With rotation, the physical surface is halfway from boundary to ghost.
        # Mirror about its velocity so a co-rotating affine fluid has no false shear.
        surface_velocity = if ghost_cache === nothing && ParticleType[i] == Floating
            floating_surface_velocity(floating_state, SVector{D,T}(gp - Position[i]), wall_velocity, i)
        elseif ghost_cache === nothing && ParticleType[i] == Moving
            prescribed_surface_velocity(prescribed_motion, groups === nothing ? Int32(0) : Int32(groups[i]), coefficient_slot, GhostNormals[slot], wall_velocity)
        else
            wall_velocity
        end
        mirrored = active ? 2 * surface_velocity - ghost_velocity : wall_velocity
        # Continuity uses the physical wall velocity. Mirroring is the no-slip
        # viscous construction, not a second normal wall velocity for density.
        data.velocity[state_slot] = wall_velocity
        # Project out only the mirrored relative normal velocity so co-moving
        # normal wall translation stays Galilean invariant in viscosity.
        data.tangent_velocity[state_slot] = if active && MirrorViscosity
            mirrored - dot(mirrored - wall_velocity, normal) * normal
        elseif active && FreeSlip
            dv_g = ghost_velocity - wall_velocity
            wall_velocity + (dv_g - dot(dv_g, normal) * normal)
        else
            wall_velocity
        end
        ghost_cache === nothing && (ParticleType[i] == Moving || ParticleType[i] == Floating) && (GhostPoints[slot] = gp)
    end
    return nothing
end

function launch_updated_mdbc!(Density, Position, Velocity, GhostPoints, GhostNormals,
                               GhostIndex, ParticleType, CellStart, grid, step, SimKernel, SimConstants,
                               data; threads = 128, lanes = Val(1), pos_cells = nothing, motion = nothing, groups = nothing,
                               prescribed_motion = nothing, prepared::Bool = false, coefficient_slot::Integer = 1,
                               fraction = 0.0,
                               compact_ghosts::Val = Val(false), inverse_density = nothing, pressure = nothing,
                               periodicity = nothing, periodic_bounds = nothing, mirror_viscosity::Bool = true,
                               free_slip::Bool = false,
                               normal_impedance::Bool = false, floating_state = nothing, fluid_only::Val = Val(false),
                               vel_rho = nothing, cell_overflow = nothing, spherical_row_clip::Val = Val(false),
                               ghost_cache = nothing, hybrid_ghost_cache::Val = Val(false), l2_policy = nothing,
                               wall_dispatch = nothing, active_ghosts = nothing, ghost_launch_cap::Int = 0)
    n_total = length(GhostIndex)
    n_total == 0 && return nothing
    use_active = active_ghosts !== nothing && ghost_launch_cap > 0
    n = use_active ? ghost_launch_cap : n_total
    primary_subset = use_active ? active_ghosts : nothing
    canonical_vr = vel_rho_pair(Velocity, Density)
    if vel_rho === nothing
        vel_rho = canonical_vr
    elseif canonical_vr !== nothing && vel_rho !== canonical_vr
        throw(ArgumentError("Packed VelRho argument in launch_updated_mdbc! must match canonical Velocity/Density views"))
    end
    if !prepared && prescribed_motion !== nothing
        prepare_prescribed_mdbc!(prescribed_motion, step, Float64(fraction))
    end
    slot = Int32(prepared ? coefficient_slot : 1)
    K = typeof(lanes).parameters[1]
    pairs = pos_cells === nothing ? Position : pos_cells
    l2_win = resolve_l2_window(l2_policy, pairs, Velocity, vel_rho, CellStart, nothing, nothing; mdbc = true)
    has_dyn = ghost_cache !== nothing && ghost_cache.dynamic_owners !== nothing && !isempty(ghost_cache.dynamic_owners)
    if has_dyn && wall_dispatch !== nothing
        s1 = CUDA.stream()
        s2 = wall_dispatch.stream
        ndyn = length(ghost_cache.dynamic_owners)
        CUDA.record(wall_dispatch.fork, s1)
        CUDA.wait(wall_dispatch.fork, s2)
        l2_win === nothing || set_stream_access_policy!(s1, l2_win)
        try
            @cuda always_inline=true threads=threads blocks=cld(n * K, threads) updated_mdbc_kernel!(
                Density, Position, pairs, Velocity, GhostPoints, GhostNormals, GhostIndex, ParticleType,
                CellStart, grid, step, SimKernel, SimConstants, data, motion, groups, prescribed_motion, slot,
                inverse_density, pressure, lanes, compact_ghosts, Int32(n), periodicity, periodic_bounds,
                Val(mirror_viscosity), Val(normal_impedance), floating_state, fluid_only, vel_rho, cell_overflow,
                spherical_row_clip, ghost_cache, primary_subset, Val(free_slip))
        finally
            l2_win === nothing || reset_stream_access_policy!(s1)
        end
        dyn_raw_args = (Density, Position, pairs, Velocity, GhostPoints, GhostNormals, GhostIndex, ParticleType,
            CellStart, grid, step, SimKernel, SimConstants, data, motion, groups, prescribed_motion, slot,
            inverse_density, pressure, lanes, compact_ghosts, Int32(ndyn), periodicity, periodic_bounds,
            Val(mirror_viscosity), Val(normal_impedance), floating_state, fluid_only, vel_rho, cell_overflow,
            spherical_row_clip, nothing, ghost_cache.dynamic_owners, Val(free_slip))
        dyn_dev_args = map(CUDA.cudaconvert, dyn_raw_args)
        k_dyn = @cuda launch=false always_inline=true updated_mdbc_kernel!(dyn_dev_args...)
        l2_win === nothing || set_stream_access_policy!(s2, l2_win)
        try
            GC.@preserve dyn_raw_args k_dyn(dyn_dev_args...; threads = threads, blocks = cld(ndyn * K, threads), stream = s2)
        finally
            l2_win === nothing || reset_stream_access_policy!(s2)
        end
        CUDA.record(wall_dispatch.join, s2)
        CUDA.wait(wall_dispatch.join, s1)
        return nothing
    end
    s1 = CUDA.stream()
    l2_win === nothing || set_stream_access_policy!(s1, l2_win)
    try
        @cuda always_inline=true threads=threads blocks=cld(n * K, threads) updated_mdbc_kernel!(
            Density, Position, pairs, Velocity, GhostPoints, GhostNormals, GhostIndex, ParticleType,
            CellStart, grid, step, SimKernel, SimConstants, data, motion, groups, prescribed_motion, slot,
            inverse_density, pressure, lanes, compact_ghosts, Int32(n), periodicity, periodic_bounds,
            Val(mirror_viscosity), Val(normal_impedance), floating_state, fluid_only, vel_rho, cell_overflow,
            spherical_row_clip, ghost_cache, primary_subset, Val(free_slip))
        if has_dyn
            ndyn = length(ghost_cache.dynamic_owners)
            @cuda always_inline=true threads=threads blocks=cld(ndyn * K, threads) updated_mdbc_kernel!(
                Density, Position, pairs, Velocity, GhostPoints, GhostNormals, GhostIndex, ParticleType,
                CellStart, grid, step, SimKernel, SimConstants, data, motion, groups, prescribed_motion, slot,
                inverse_density, pressure, lanes, compact_ghosts, Int32(ndyn), periodicity, periodic_bounds,
                Val(mirror_viscosity), Val(normal_impedance), floating_state, fluid_only, vel_rho, cell_overflow,
                spherical_row_clip, nothing, ghost_cache.dynamic_owners, Val(free_slip))
        end
    finally
        l2_win === nothing || reset_stream_access_policy!(s1)
    end
    return nothing
end
