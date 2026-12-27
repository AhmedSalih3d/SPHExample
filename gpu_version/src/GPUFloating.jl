"""
Floating rigid bodies (the DualSPHysics "floating" objects) on the GPU.

The particles of a body (`Type == Floating`) take part in the neighbour loops
like boundary particles, but their momentum terms are always evaluated. After
each neighbour loop the accelerations of a body's particles are summed into
the force and the torque about its centre (`launch_floating_forces!`), the
body is advanced by one stage of the predictor/corrector scheme
(`launch_floating_update!`) and its particles are placed rigidly
(`launch_floating_particles!`):

* predictor: `V½ = Vₙ + (F/M + g) dt/2`, `ω½ = ωₙ + τ/I dt/2`,
  `C½ = Cₙ + Vₙ dt/2`, particles turned by `ωₙ dt/2` about the centre;
* corrector: `Vₙ₊₁ = Vₙ + (F½/M + g) dt`, `ωₙ₊₁ = ωₙ + τ½/I dt`,
  `Cₙ₊₁ = Cₙ + V½ dt`, particles turned by `ω½ dt`.

With `SingleNeighborTimeStepping`, the predictor reuses the linear and
angular acceleration cached at the previous corrector's half state. Startup
and cell-list rebuilds initialize that cache at the accepted full state.
This includes the 3D gyroscopic acceleration at the evaluated orientation,
so the carried torque is never reduced about an updated body centre.

The force on a body is its SPH interaction mass times `Σ aₖ` over its particles.
By default that mass is `m₀`, the uniform fluid particle mass. An explicit
`FloatingDetails.InteractionMass` changes both neighbour weighting and body
load reduction, preserving equal and opposite fluid/body forces. Rigid mass is
`RelativeWeight m₀ N`. In 2D the moment of inertia is scalar; in 3D the full
inertia tensor and quaternion orientation are used. The body state lives on the
device, so the step stays capturable as a CUDA graph.
"""
module GPUFloating

export FloatingArrays, initialize_floating_velocities!, launch_floating_forces!, launch_floating_update!,
       restore_floating_state!, prepare_floating_rk4, launch_floating_rk4_stage!, launch_floating_rk4_final!,
       launch_floating_particles!, launch_floating_derivative!, floating_state, update_floating_indices!, freeze_body_state!,
       launch_floating_springs!, floating_spring_state, attach_rigid_dynamics, prepare_rigid_stage!, solve_rigid_stage!, zero_rigid_interactions!, rigid_configuration,
       initialize_rigid_velocities!, rigid_joint_errors, rigid_dynamics_state, rigid_timestep_controller

using CUDA
using LinearAlgebra: cross, det, dot, norm, Diagonal, Symmetric, isposdef
using StaticArrays

using ..Constraints: axial_spring_force, axial_coulomb_force
using ..SimulationGeometry
using ..GPUCellGrid: thread_index, compact_nonzero!, store_vel_rho!, update_cell_overflow!, block_update_cell_overflow!, VelRhoVelView
using ..GPUStepState
using ..GPUKernels: lanes_sum, store_pos_cell!, store_pos_cell_overflow!, ELEMENTWISE_THREADS

include("GPUFloatingConstraints.jl")
include("GPUFloatingSprings.jl")

"""
    FloatingArrays(SimGeometry, SimParticles, SimConstants; position_type, time = 0) -> NamedTuple

Device state of the floating bodies, one entry per `SPHGeometry` of type
`Floating`, in the order of `SimGeometry`. Supports both 2D and 3D particle
vectors. `active` is false when the case has none, in which case nothing is
launched. `body` maps a group marker to its body (0 for other groups).
`time` determines whether prescribed initial velocities are paused. After
construction, `initialize_floating_velocities!` applies them to device particles.
"""
@inline floating_inertia_type(::Val{2}, ::Type{T}) where {T} = T
@inline floating_inertia_type(::Val{3}, ::Type{T}) where {T} = SMatrix{3, 3, T, 9}
@inline floating_dimension(::AbstractVector{SVector{D, T}}) where {D, T} = D

function initial_body_center(geometry)
    positions = geometry.Particles.Position
    D = length(first(positions))
    value = geometry.Floating.Center
    value === nothing && return sum(SVector{D,Float64}.(positions))/length(positions)
    length(value) == D || throw(ArgumentError("floating Center must have $D entries"))
    center = SVector{D,Float64}(value)
    all(isfinite,center) || throw(ArgumentError("floating Center must be finite"))
    return center
end

@noinline function _populate_floating_bodies!(
    floating::Vector{SPHGeometry{D, T}},
    @nospecialize(SimParticles),
    @nospecialize(SimConstants),
    ::Type{TP},
    time,
    origin::SVector{D, Float64},
    body::Vector{Int32},
    mass::Vector{T},
    inertia,
    inertia_inv,
    pause::Vector{T},
    center::Vector{SVector{D, TP}},
    constraints::AbstractVector,
    velocity::Vector{SVector{D, T}},
    omega,
    count::Vector{Int},
    springs::Vector{DeviceSpring{D, T, TP}},
    spring_starts::Vector{Int32},
    interaction_mass,
    restarting::Bool,
) where {D, T, TP}
    InertiaType = floating_inertia_type(Val(D), T)
    spring_dt = Inf
    gm = SimParticles.GroupMarker
    pt = SimParticles.Type
    pos = SimParticles.Position
    for (b, geom) in enumerate(floating)
        g = geom.GroupMarker
        body[g] != 0 && error("Two floating bodies share the group marker $g.")
        body[g] = b
        if geom.Floating.InteractionMass !== nothing
            value = T(geom.Floating.InteractionMass)
            isfinite(value) && value > 0 || throw(ArgumentError("floating InteractionMass must be finite and positive in $T"))
            interaction_mass[g] = value
        end
        members = findall(k -> gm[k] == g && pt[k] == Floating, eachindex(gm))
        if restarting && length(geom.Particles) != length(members)
            throw(ArgumentError("Cannot restart floating body $g with missing or frozen members."))
        end
        isempty(members) && error("The floating body with group marker $g has no particles.")
        mₖ = T(geom.Floating.RelativeWeight) * SimConstants.m₀
        # Inertia and spring offsets belong to the initial body frame, not the checkpoint pose.
        positions  = restarting ? eltype(pos).(geom.Particles.Position) : pos[members]
        c_world    = geom.Floating.Center === nothing ? sum(SVector{D, Float64}.(positions)) / length(members) : initial_body_center(geom)
        c          = iszero(origin) ? SVector{D, TP}(c_world) : SVector{D, TP}(c_world - origin)
        all(isfinite,c) || throw(ArgumentError("floating Center is not representable in $TP"))
        count[b]   = length(members)
        center[b]  = c
        mass[b]    = mₖ * length(members)
        if D == 2
            override = geom.Floating.Inertia
            override === nothing || override isa Real || throw(ArgumentError("2D floating Inertia must be a positive scalar"))
            inertia[b] = override === nothing ? mₖ * sum(x -> T(sum(abs2, SVector{D, Float64}(x) - c_world)), positions) : T(override)
            (isfinite(inertia[b]) && inertia[b] > zero(T)) ||
                throw(ArgumentError("Floating body $g has zero or invalid moment of inertia."))
            inertia_inv[b] = inv(inertia[b])
        else
            Ibody = zero(InertiaType)
            identity = one(InertiaType)
            override = geom.Floating.Inertia
            if override === nothing
                for x in positions
                    r = SVector{3, T}(SVector{D, Float64}(x) - c_world)
                    Ibody += mₖ * (dot(r, r) * identity - r * transpose(r))
                end
            else
                if override isa Tuple || override isa AbstractVector
                    length(override) == 3 || throw(ArgumentError("diagonal floating Inertia must have three entries"))
                    Ibody = InertiaType(Diagonal(SVector{3,T}(override)))
                elseif override isa AbstractMatrix && size(override) == (3,3)
                    Ibody = InertiaType(override)
                else
                    throw(ArgumentError("3D floating Inertia must be a diagonal tuple/vector or a 3×3 matrix"))
                end
                all(isfinite,Ibody) && Ibody == transpose(Ibody) && isposdef(Symmetric(Matrix(Ibody))) ||
                    throw(ArgumentError("floating Inertia must be finite, symmetric and positive definite"))
            end
            determinant = det(Ibody)
            (isfinite(determinant) && determinant > zero(T)) ||
                throw(ArgumentError("Floating body $g has a singular or invalid 3D inertia tensor."))
            inertia[b] = Ibody
            inertia_inv[b] = inv(Ibody)
        end
        pause[b]   = T(geom.Floating.PauseTime)
        initial = geom.Floating.InitialVelocity
        if initial !== nothing
            length(initial) == D || throw(ArgumentError("InitialVelocity for body $g must have $D entries"))
            all(x -> x isa Real && isfinite(T(x)),initial) || throw(ArgumentError("InitialVelocity must contain finite real values"))
            time >= pause[b] && (velocity[b] = SVector{D,T}(initial))
        end
        spring_starts[b] = length(springs)+1
        stiffness_rate,damping_rate = 0.0,0.0
        for spring in geom.Floating.Springs
            spring isa Union{LinearSpring{D,T},CoulombDamper{D,T}} || throw(ArgumentError("floating springs/dampers for group $g must use dimension $D and physics type $T"))
            offset = SVector{D,TP}(SVector{D,Float64}(spring.Attachment) - c_world)
            anchor = SVector{D,TP}(SVector{D,Float64}(spring.Anchor) - origin)
            if spring isa CoulombDamper
                push!(springs,DeviceSpring(anchor,offset,zero(T),zero(T),spring.RestLength,spring.Force))
                continue
            end
            push!(springs,DeviceSpring(anchor,offset,spring.Stiffness,spring.Damping,spring.RestLength))
            # Bound translational and rotational attachment mobility. Using
            # the inverse-inertia norm also bounds every 3D body orientation.
            inverse_inertia = D == 2 ? Float64(inertia_inv[b]) : sqrt(sum(abs2,inertia_inv[b]))
            mobility = inv(Float64(mass[b]))+Float64(dot(offset,offset))*inverse_inertia
            stiffness_rate += spring.Stiffness*mobility
            damping_rate += spring.Damping*mobility
        end
        spring_starts[b+1] = length(springs)+1
        rate = sqrt(stiffness_rate)+damping_rate
        if rate > 0
            limit = 0.2/rate
            isfinite(limit) && limit >= floatmin(T) || throw(ArgumentError("spring timestep is not representable in $T; reduce stiffness/damping or increase body mass"))
            spring_dt = min(spring_dt,limit)
        end
        config = geom.Floating.Constraints
        if config !== nothing
            config isa FloatingConstraints{D,T} ||
                throw(ArgumentError("Floating constraints for group $g must use dimension $D and physics type $T."))
            shifted_config = (config.hinge && !iszero(origin)) ?
                typeof(config)(config.active, config.translation_free, config.velocity,
                    config.rotation_free, config.omega, config.hinge, config.point - origin, config.axis,
                    config.hinge_prescribed, config.hinge_velocity) : config
            constraints[b] = shifted_config
            if time >= pause[b]
                omega[b] = constrained_omega(zero(eltype(omega)), shifted_config, Val(D))
                velocity[b] = shifted_config.hinge ? angular_cross(omega[b], SVector{D,T}(c - typeof(c)(shifted_config.point))) : constrained_velocity(velocity[b], shifted_config)
            end
        end
    end
    return spring_dt
end

function FloatingArrays(SimGeometry::Vector{SPHGeometry{D, T}}, @nospecialize(SimParticles), @nospecialize(SimConstants);
                        position_type::Type{TP} = T, time = zero(T),
                        origin::SVector{D, Float64} = zero(SVector{D, Float64}), restarting::Bool = false) where {D, T, TP}
    D in (2, 3) || throw(ArgumentError("floating bodies require 2D or 3D particles"))
    floating = filter(geom -> geom.Type == Floating || geom.Floating !== nothing, SimGeometry)
    for geom in floating
        (geom.Type == Floating && geom.Floating !== nothing) ||
            error("Floating bodies need `Type = Floating` together with `Floating = FloatingDetails(...)`" *
                  " (group marker $(geom.GroupMarker)).")
    end
    nbodies = length(floating)

    ngroups = max(1, Int(maximum(SimParticles.GroupMarker; init = 0)))
    nstate = max(nbodies, 1)
    InertiaType = floating_inertia_type(Val(D), T)
    body     = zeros(Int32, ngroups)
    mass     = ones(T, nstate)
    inertia  = fill(one(InertiaType), nstate)
    inertia_inv = fill(one(InertiaType), nstate)
    pause    = zeros(T, nstate)
    center   = zeros(SVector{D, TP}, nstate)
    constraints = fill(FloatingConstraints{D,T}(), nstate)
    velocity = zeros(SVector{D,T}, nstate)
    omega = zeros(D == 2 ? T : SVector{3,T}, nstate)
    count    = zeros(Int, max(nbodies, 1))
    springs = DeviceSpring{D,T,TP}[]
    spring_starts = ones(Int32,nstate+1)
    spring_dt = Inf
    interaction_mass = nbodies > 0 && any(g -> g.Floating.InteractionMass !== nothing,floating) ? fill(T(SimConstants.m₀),length(body)) : nothing
    if nbodies > 0
        spring_dt = _populate_floating_bodies!(
            floating, SimParticles, SimConstants, TP, time, origin,
            body, mass, inertia, inertia_inv, pause, center, constraints,
            velocity, omega, count, springs, spring_starts, interaction_mass, restarting)
    end

    floating_indices = findall(==(Floating), SimParticles.Type)
    if nbodies > 0 && !isempty(floating_indices) && hasproperty(SimParticles, :ID)
        min_id, max_id = extrema(Int(SimParticles.ID[i]) for i in floating_indices)
        local_offset_base = Int32(min_id - 1)
        span = max_id - min_id + 1
        local_offsets = zeros(SVector{D, TP}, span)
        local_offset_body = zeros(Int32, span)
        for i in floating_indices
            b = body[SimParticles.GroupMarker[i]]
            b == 0 && continue
            slot = Int(SimParticles.ID[i]) - Int(local_offset_base)
            local_offsets[slot] = SVector{D, TP}((SVector{D, Float64}(SimParticles.Position[i]) - origin) - SVector{D, Float64}(center[b]))
            local_offset_body[slot] = b
        end
    else
        local_offset_base = Int32(0)
        local_offsets = SVector{D, TP}[]
        local_offset_body = Int32[]
    end

    zv(E) = CUDA.zeros(E, nstate)
    common = (active = nbodies > 0, nbodies = Int32(nbodies), count = count, origin = origin,
              constrained = any(c -> c.active, constraints), constraints = CuArray(constraints),
              initial_velocity = any(!iszero,velocity),
              frozen = CUDA.zeros(Int32, nstate),
              body = CuArray(body), mass = CuArray(mass), inertia = CuArray(inertia),
              interaction_mass = interaction_mass === nothing ? nothing : CuArray(interaction_mass),
              springs = CuArray(springs), spring_starts = CuArray(spring_starts), spring_dt,
              inertia_inv = CuArray(inertia_inv), pause = CuArray(pause),
              center = CuArray(center), center_n = CuArray(center),
              center_half = CuArray(center), velocity = CuArray(velocity),
              velocity_half = CuArray(velocity),
              acceleration = zv(SVector{D, T}),
              angular_acceleration = zv(D == 2 ? T : SVector{3, T}),
              load_force = zv(SVector{D, T}),
              load_torque = zv(D == 2 ? T : SVector{3, T}),
              indices = CuArray(Int32.(floating_indices)),
              local_offsets = CuArray(local_offsets),
              local_offset_base = local_offset_base,
              local_offset_body = local_offset_body,
              force = CUDA.zeros(T, (D == 2 ? 3 : 6) * nstate))
    if D == 2
        return merge(common, (omega = CuArray(omega), omega_half = CuArray(omega),
                              angle = zv(T), angle_half = zv(T), turn = zv(T),
                              rotation = CuArray(fill(SVector{2, T}(0, 1), nstate))))
    end

    identity_orientation = SVector{4, T}(one(T), zero(T), zero(T), zero(T))
    orientation = fill(identity_orientation, nstate)
    return merge(common, (omega = CuArray(omega),
                          omega_half = CuArray(omega),
                          orientation = CuArray(orientation),
                          orientation_half = CuArray(orientation),
                          turn = zv(SVector{3, T}),
                          rotation = CuArray(fill(SVector{5, promote_type(T, TP)}(
                              0, 0, 0, 1, 0.5), nstate))))
end

function floating_membership_kernel!(flags, indices, n::Int32)
    j = thread_index()
    j > n && return nothing
    @inbounds flags[indices[j]] = Int32(1)
    return nothing
end

function reorder_membership_kernel!(permutation, flags, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds permutation[i] = flags[permutation[i]]
    return nothing
end

"""
    update_floating_indices!(floating, particle_types, cell_workspace; preserve_membership = false)

Refresh the compact floating-particle list after cell sorting, preserving its
device pointer for CUDA graphs. With `preserve_membership = true`, map previous
members through the current rebuild permutation, including frozen members.
Consume that permutation before any other compaction reuses workspace scratch.
"""
function update_floating_indices!(floating, particle_types, cell_workspace; preserve_membership = false)
    floating.active || return nothing
    if preserve_membership
        # Preserve identity even when other particle types share a group marker.
        # The old member flags and permutation are idle reorder scratch here.
        ws = cell_workspace
        fill!(ws.CellIDScratch, Int32(0))
        @cuda threads=256 blocks=cld(length(floating.indices), 256) floating_membership_kernel!(
            ws.CellIDScratch, floating.indices, Int32(length(floating.indices)))
        @cuda threads=256 blocks=cld(length(ws.Perm), 256) reorder_membership_kernel!(
            ws.Perm, ws.CellIDScratch, Int32(length(ws.Perm)))
        compact_nonzero!(ws, ws.Perm, floating.indices)
    else
        compact_nonzero!(cell_workspace, particle_types, floating.indices; predicate = ==(Floating))
    end
    return nothing
end

function freeze_body_state_kernel!(f)
    b = thread_index()
    b > f.nbodies && return nothing
    @inbounds if f.frozen[b] != 0
        f.velocity[b] = zero(eltype(f.velocity))
        f.velocity_half[b] = zero(eltype(f.velocity_half))
        f.acceleration[b] = zero(eltype(f.acceleration))
        f.omega[b] = zero(eltype(f.omega))
        f.omega_half[b] = zero(eltype(f.omega_half))
        f.angular_acceleration[b] = zero(eltype(f.angular_acceleration))
        f.load_force[b] = zero(eltype(f.load_force))
        f.load_torque[b] = zero(eltype(f.load_torque))
        f.center_half[b] = f.center[b]
        f.center_n[b] = f.center[b]
        stride = length(f.force) ÷ max(Int(f.nbodies), 1)
        for d in 1:stride
            f.force[stride * (b - 1) + d] = zero(eltype(f.force))
        end
    end
    return nothing
end

function freeze_body_state!(f)
    f === nothing && return nothing
    f.active && hasproperty(f, :frozen) || return nothing
    device = (; f.nbodies, f.frozen, f.force, f.velocity, f.velocity_half, f.acceleration,
        f.omega, f.omega_half, f.angular_acceleration, f.center, f.center_half, f.center_n,
        f.load_force, f.load_torque)
    @cuda threads=128 blocks=cld(Int(f.nbodies), 128) freeze_body_state_kernel!(device)
    return nothing
end

"""
    floating_state(floating) -> NamedTuple of host vectors

Centre and velocity of every body (synchronizes). In 2D, also returns the
scalar `angle` and `omega`; in 3D, returns the scalar-first quaternion
`orientation` and vector `omega`.
`load_force` and `load_torque` retain the last evaluated body loads before the
accumulator is cleared: fluid interactions plus spring and torsional loads, excluding gravity and
constraint reactions. Torque is about the evaluated centre of mass, in world
coordinates. Correctors retain half-state loads; startup/rebuild derivatives
retain full-state loads. They are zero until the first evaluation.
Native rigid mode additionally supplies `constraint_force`, `constraint_torque`
and `gravity_force`. Reactions are impulse-derived loads from the last accepted
step; gravity is the body's weight. These vectors are also exported per frame.
"""
function floating_state(f)
    state = floating_state(f, Val(floating_dimension(f.center)))
    hasproperty(f, :mechanics) || return state
    return merge(state, (; constraint_force = Array(f.constraint_force),
        constraint_torque = Array(f.constraint_torque), gravity_force = Array(f.gravity_force)))
end
function _world_centers(f)
    centers = Array(f.center)
    (hasproperty(f, :origin) && !iszero(f.origin)) || return centers
    o = f.origin
    return [SVector{length(o), Float64}(c) + o for c in centers]
end
floating_state(f, ::Val{2}) = (center = _world_centers(f), velocity = Array(f.velocity),
                               angle = Array(f.angle), omega = Array(f.omega),
                               load_force = Array(f.load_force), load_torque = Array(f.load_torque))
floating_state(f, ::Val{3}) = (center = _world_centers(f), velocity = Array(f.velocity),
                               orientation = Array(f.orientation), omega = Array(f.omega),
                               load_force = Array(f.load_force), load_torque = Array(f.load_torque))

function restore_floating_state!(f, state)
    old_centers = Array(f.center)
    pose = hasproperty(f, :angle) ? :angle : :orientation
    for name in (:center, :velocity, :omega, pose, :load_force, :load_torque)
        if !hasproperty(state, name)
            name in (:load_force, :load_torque) && continue
            throw(ArgumentError("Floating-body restart is missing $name."))
        end
        src = getproperty(state, name)
        dst = getproperty(f, name)
        src isa AbstractVector && length(src) == length(dst) ||
            throw(ArgumentError("Floating-body restart has an invalid body count for $name."))
        values = name === :center ? [eltype(dst)(SVector{length(f.origin), Float64}(c) - f.origin) for c in src] :
            Vector{eltype(dst)}(src)
        copyto!(dst, values)
    end
    copyto!(f.center_n, f.center)
    copyto!(f.center_half, f.center)
    copyto!(f.velocity_half, f.velocity)
    copyto!(f.omega_half, f.omega)
    if pose === :angle
        copyto!(f.angle_half, f.angle)
    else
        copyto!(f.orientation_half, f.orientation)
    end
    if hasproperty(f, :local_offsets) && !isempty(f.local_offsets) && hasproperty(f, :local_offset_body)
        new_centers = Array(f.center)
        offsets = Array(f.local_offsets)
        if pose === :angle
            angles = Array(f.angle)
            for slot in eachindex(offsets)
                b = f.local_offset_body[slot]
                b == 0 && continue
                rw = offsets[slot] + (old_centers[b] - new_centers[b])
                s, c = sincos(-angles[b])
                offsets[slot] = typeof(rw)(c * rw[1] - s * rw[2], s * rw[1] + c * rw[2])
            end
        else
            qs = Array(f.orientation)
            for slot in eachindex(offsets)
                b = f.local_offset_body[slot]
                b == 0 && continue
                rw = offsets[slot] + (old_centers[b] - new_centers[b])
                offsets[slot] = rotate_vector_tp(quaternion_conjugate(qs[b]), rw)
            end
        end
        copyto!(f.local_offsets, offsets)
    end
    return nothing
end

#---------------------------------------------------------------
# Force and torque on every body
#---------------------------------------------------------------

@inline floating_torque(r::SVector{2, T}, a::SVector{2, T}) where {T} =
    r[1] * a[2] - r[2] * a[1]
@inline floating_torque(r::SVector{3, T}, a::SVector{3, T}) where {T} = cross(r, a)

@inline floating_torque_component(τ::T, d) where {T} = τ
@inline floating_torque_component(τ::SVector{3, T}, d) where {T} = τ[d]
@inline floating_particle_mass(mass::Number,marker) = mass
@inline floating_particle_mass(mass::AbstractVector,marker) = @inbounds mass[marker]

function floating_force_kernel!(force::AbstractVector{T},
                                Acceleration::AbstractVector{SVector{D, T}},
                                Position::AbstractVector{SVector{D, TP}},
                                indices, ParticleType, GroupMarker, body,
                                center::AbstractVector{SVector{D, TP}},
                                masses, step, nbodies::Int32, n::Int32) where {D, T, TP}
    step_active(step) || return nothing
    j = thread_index()
    a = zero(SVector{D, T})
    r = zero(SVector{D, T})
    τ = zero(D == 2 ? T : SVector{3, T})
    b = Int32(0)
    m₀ = zero(T)
    @inbounds if j <= n
        i = indices[j]
        if ParticleType[i] != Frozen
            b = body[GroupMarker[i]]
            m₀ = floating_particle_mass(masses,GroupMarker[i])
            a = Acceleration[i]
            r = SVector{D, T}(Position[i] - center[b])
            τ = floating_torque(r, a)
        end
    end
    # Every lane takes part, including padding lanes in the last warp.
    lane = (threadIdx().x - Int32(1)) % Int32(32)
    stride = Int32(D == 2 ? 3 : 6)
    torque_components = D == 2 ? 1 : 3
    # Reduce only bodies represented in this warp, not every body in the case.
    remaining = CUDA.vote_ballot_sync(0xffffffff, b != Int32(0))
    while remaining != UInt32(0)
        k = CUDA.shfl_sync(0xffffffff, b, trailing_zeros(remaining) + 1)
        mine = b == k
        base = (k - Int32(1)) * stride
        for d in 1:D
            fd = lanes_sum(mine ? m₀ * a[d] : zero(T), Val(32))
            if lane == Int32(0) && fd != zero(T)
                @inbounds CUDA.@atomic force[base + Int32(d)] += fd
            end
        end
        for d in 1:torque_components
            τd = lanes_sum(mine ? m₀ * floating_torque_component(τ, d) : zero(T), Val(32))
            if lane == Int32(0) && τd != zero(T)
                @inbounds CUDA.@atomic force[base + Int32(D + d)] += τd
            end
        end
        remaining &= ~CUDA.vote_ballot_sync(0xffffffff, mine)
    end
    return nothing
end

"""
    launch_floating_forces!(floating, Acceleration, Position, ParticleType, GroupMarker, center, m₀, step)

Add the force and the torque about `center` (a vector of body centres) of the
accelerations of every body's particles to `floating.force`.
"""
function launch_floating_forces!(floating, Acceleration, Position, ParticleType, GroupMarker, center, m₀, step)
    n = length(floating.indices)
    n == 0 && return nothing
    T = eltype(floating.force)
    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n, ELEMENTWISE_THREADS) floating_force_kernel!(
        floating.force, Acceleration, Position, floating.indices, ParticleType, GroupMarker, floating.body, center,
        floating.interaction_mass === nothing ? T(m₀) : floating.interaction_mass, step, floating.nbodies, Int32(n))
    return nothing
end

#---------------------------------------------------------------
# Rigid body update (one thread per body)
#---------------------------------------------------------------

function floating_update_kernel!(f, step, g::T, ::Val{2}, ::Val{Final}, ::Val{Carried}, ::Val{CacheDerivative} = Val(false)) where {T, Final, Carried, CacheDerivative}
    step_active(step) || return nothing
    b = thread_index()
    b > f.nbodies && return nothing
    dt   = step_dt(step)
    time = step_time(step)
    gvec = SVector{2, T}(zero(T), -g)
    @inbounds begin
        f.frozen[b] != 0 && return nothing
        F = SVector{2, T}(f.force[3b - 2], f.force[3b - 1])
        τ = f.force[3b]
        if Final
            f.load_force[b] = F
            f.load_torque[b] = τ
        end
        f.force[3b - 2] = zero(T)
        f.force[3b - 1] = zero(T)
        f.force[3b]     = zero(T)
        if f.constraints[b].active
            constrained_floating_update!(f, b, F, τ, gvec, step, Val(Final), Val(Carried), Val(2), Val(CacheDerivative))
            return nothing
        end
        held = time < f.pause[b]
        Vₙ = f.velocity[b]
        ωₙ = f.omega[b]
        a  = Carried && !Final ? f.acceleration[b] : F / f.mass[b] + gvec
        α  = Carried && !Final ? f.angular_acceleration[b] : τ / f.inertia[b]
        if Final || CacheDerivative
            f.acceleration[b] = a
            f.angular_acceleration[b] = α
        end
        if !Final
            Cₙ = f.center[b]
            f.center_n[b] = Cₙ
            if held
                f.velocity_half[b] = zero(Vₙ)
                f.omega_half[b]    = zero(T)
                f.center_half[b]   = Cₙ
                f.turn[b]          = zero(T)
                f.angle_half[b]    = f.angle[b]
            else
                f.velocity_half[b] = Vₙ + a * (dt / 2)
                f.omega_half[b]    = ωₙ + α * (dt / 2)
                f.center_half[b]   = Cₙ + Vₙ * (dt / 2)
                f.turn[b]          = ωₙ * (dt / 2)
                f.angle_half[b]    = f.angle[b] + f.turn[b]
            end
        else
            Cₙ = f.center_n[b]
            if held
                f.velocity[b] = zero(Vₙ)
                f.omega[b]    = zero(T)
                f.center[b]   = Cₙ
                f.turn[b]     = zero(T)
            else
                f.velocity[b] = Vₙ + a * dt
                f.omega[b]    = ωₙ + α * dt
                f.center[b]   = Cₙ + f.velocity_half[b] * dt
                f.turn[b]     = f.omega_half[b] * dt
                f.angle[b]   += f.turn[b]
            end
        end
        s, c = sincos(f.turn[b])
        f.rotation[b] = SVector{2, T}(s, c)
    end
    return nothing
end

@inline quaternion_conjugate(q::SVector{4, T}) where {T} =
    SVector{4, T}(q[1], -q[2], -q[3], -q[4])

@inline function quaternion_multiply(a::SVector{4, T}, b::SVector{4, T}) where {T}
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return SVector{4, T}(aw * bw - ax * bx - ay * by - az * bz,
                         aw * bx + ax * bw + ay * bz - az * by,
                         aw * by - ax * bz + ay * bw + az * bx,
                         aw * bz + ax * by - ay * bx + az * bw)
end

@inline function rotate_vector(q::SVector{4, T}, v::SVector{3, T}) where {T}
    qv = SVector{3, T}(q[2], q[3], q[4])
    return v + (T(2) * q[1]) * cross(qv, v) + T(2) * cross(qv, cross(qv, v))
end

@inline function rotate_vector_tp(q::SVector{4, T}, v::SVector{3, TP}) where {T, TP}
    U = promote_type(T, TP)
    qᵤ = SVector{4, U}(q)
    vᵤ = SVector{3, U}(v)
    return SVector{3, TP}(rotate_vector(qᵤ, vᵤ))
end

@inline function rotation_quaternion(turn::SVector{3, T}) where {T}
    turn² = dot(turn, turn)
    if turn² < sqrt(eps(T))
        scale = T(0.5) - turn² / T(48) + turn² * turn² / T(3840)
        scalar = one(T) - turn² / T(8) + turn² * turn² / T(384)
    else
        angle = sqrt(turn²)
        s, c = sincos(angle / T(2))
        scale = s / angle
        scalar = c
    end
    return SVector{4, T}(scalar, scale * turn[1], scale * turn[2], scale * turn[3])
end

@inline function advance_orientation(q::SVector{4, T}, turn::SVector{3, T}) where {T}
    updated = quaternion_multiply(rotation_quaternion(turn), q)
    return updated / sqrt(dot(updated, updated))
end

@inline function rotation_coefficients(turnᵤ::SVector{3, U}) where {U}
    turn² = dot(turnᵤ, turnᵤ)
    if turn² < sqrt(eps(U))
        sine_scale = one(U) - turn² / U(6) + turn² * turn² / U(120)
        cosine_scale = U(0.5) - turn² / U(24) + turn² * turn² / U(720)
    else
        angle = sqrt(turn²)
        s, c = sincos(angle)
        sine_scale = s / angle
        cosine_scale = (one(U) - c) / turn²
    end
    return SVector{5, U}(turnᵤ..., sine_scale, cosine_scale)
end

@inline function rotate_offset(r::SVector{3, TP}, rotation::SVector{5, U}) where {TP, U}
    rᵤ = SVector{3, U}(r)
    turnᵤ = SVector{3, U}(rotation[1], rotation[2], rotation[3])
    return rᵤ + rotation[4] * cross(turnᵤ, rᵤ) +
           rotation[5] * cross(turnᵤ, cross(turnᵤ, rᵤ))
end

@inline function rotate_offset(r::SVector{3, TP}, turn::SVector{3, T}) where {TP, T}
    U = promote_type(TP, T)
    return rotate_offset(r, rotation_coefficients(SVector{3, U}(turn)))
end

@inline function angular_acceleration(q::SVector{4, T}, omega::SVector{3, T},
                                      torque::SVector{3, T},
                                      inertia::SMatrix{3, 3, T, 9},
                                      inertia_inv::SMatrix{3, 3, T, 9}) where {T}
    qinv = quaternion_conjugate(q)
    omega_body = rotate_vector(qinv, omega)
    torque_body = rotate_vector(qinv, torque)
    alpha_body = inertia_inv * (torque_body - cross(omega_body, inertia * omega_body))
    return rotate_vector(q, alpha_body)
end

function floating_update_kernel!(f, step, g::T, ::Val{3}, ::Val{Final}, ::Val{Carried}, ::Val{CacheDerivative} = Val(false)) where {T, Final, Carried, CacheDerivative}
    step_active(step) || return nothing
    b = thread_index()
    b > f.nbodies && return nothing
    dt   = step_dt(step)
    time = step_time(step)
    gvec = SVector{3, T}(zero(T), zero(T), -g)
    U = eltype(eltype(f.rotation))
    @inbounds begin
        f.frozen[b] != 0 && return nothing
        base = 6 * (b - 1)
        F = SVector{3, T}(f.force[base + 1], f.force[base + 2], f.force[base + 3])
        τ = SVector{3, T}(f.force[base + 4], f.force[base + 5], f.force[base + 6])
        if Final
            f.load_force[b] = F
            f.load_torque[b] = τ
        end
        for d in 1:6
            f.force[base + d] = zero(T)
        end
        if f.constraints[b].active
            constrained_floating_update!(f, b, F, τ, gvec, step, Val(Final), Val(Carried), Val(3), Val(CacheDerivative))
            return nothing
        end
        held = time < f.pause[b]
        Vₙ = f.velocity[b]
        ωₙ = f.omega[b]
        qₙ = f.orientation[b]
        a = Carried && !Final ? f.acceleration[b] : F / f.mass[b] + gvec
        α = if Carried && !Final
            f.angular_acceleration[b]
        elseif Final
            angular_acceleration(f.orientation_half[b], f.omega_half[b], τ, f.inertia[b], f.inertia_inv[b])
        else
            angular_acceleration(qₙ, ωₙ, τ, f.inertia[b], f.inertia_inv[b])
        end
        if Final || CacheDerivative
            f.acceleration[b] = a
            f.angular_acceleration[b] = α
        end
        if !Final
            Cₙ = f.center[b]
            f.center_n[b] = Cₙ
            if held
                f.velocity_half[b] = zero(Vₙ)
                f.omega_half[b]    = zero(ωₙ)
                f.center_half[b]   = Cₙ
                f.orientation_half[b] = qₙ
                f.turn[b]          = zero(ωₙ)
            else
                f.velocity_half[b] = Vₙ + a * (dt / 2)
                f.omega_half[b]    = ωₙ + α * (dt / 2)
                f.center_half[b]   = Cₙ + Vₙ * (dt / 2)
                f.turn[b]          = ωₙ * (dt / 2)
                f.orientation_half[b] = advance_orientation(qₙ, f.turn[b])
            end
        else
            Cₙ = f.center_n[b]
            if held
                f.velocity[b] = zero(Vₙ)
                f.omega[b]    = zero(ωₙ)
                f.center[b]   = Cₙ
                f.turn[b]     = zero(ωₙ)
            else
                f.velocity[b] = Vₙ + a * dt
                f.omega[b]    = ωₙ + α * dt
                f.center[b]   = Cₙ + f.velocity_half[b] * dt
                f.turn[b]     = f.omega_half[b] * dt
                f.orientation[b] = advance_orientation(qₙ, f.turn[b])
            end
        end
        f.rotation[b] = rotation_coefficients(SVector{3, U}(f.turn[b]))
    end
    return nothing
end

"""
    launch_floating_update!(floating, step, g, final::Bool; carried = false)

Advance every body by the predictor (`final = false`) or the corrector stage
from the force accumulated since the last update, and clear the force. With
`carried = true`, the predictor uses the cached linear/angular acceleration;
the corrector still evaluates and caches its half-state derivative.
`cache_derivative = true` also retains the predictor force-derived acceleration
for the floating UpdatedMDBC pressure correction. The default preserves the
existing predictor cache lifetime for other boundary modes.
"""
function launch_floating_update!(floating, step, g, final::Bool; carried::Bool = false, spring_forces::Bool = true, cache_derivative::Bool = false)
    spring_forces && !(carried && !final) && launch_floating_springs!(floating,step,final)
    return launch_floating_update!(floating, step, g, final,
                                   Val(floating_dimension(floating.center)); carried, cache_derivative)
end

function launch_floating_update!(floating, step, g, final::Bool, ::Val{2}; carried::Bool = false, cache_derivative::Bool = false)
    floating.nbodies == 0 && return nothing
    T = eltype(floating.force)
    f = floating
    device = (; f.nbodies, f.frozen, f.constraints, f.force, f.pause, f.mass, f.inertia, f.center, f.center_n, f.center_half,
                f.velocity, f.velocity_half, f.omega, f.omega_half, f.angle, f.angle_half, f.turn, f.rotation,
                f.acceleration, f.angular_acceleration, f.load_force, f.load_torque)
    @cuda threads=128 blocks=cld(Int(f.nbodies), 128) floating_update_kernel!(device, step, T(g), Val(2), Val(final), Val(carried), Val(cache_derivative))
    return nothing
end

function launch_floating_update!(floating, step, g, final::Bool, ::Val{3}; carried::Bool = false, cache_derivative::Bool = false)
    floating.nbodies == 0 && return nothing
    T = eltype(floating.force)
    f = floating
    device = (; f.nbodies, f.frozen, f.constraints, f.force, f.pause, f.mass, f.inertia, f.inertia_inv,
                f.center, f.center_n, f.center_half, f.velocity, f.velocity_half,
                f.omega, f.omega_half, f.orientation, f.orientation_half, f.turn, f.rotation,
                f.acceleration, f.angular_acceleration, f.load_force, f.load_torque)
    @cuda threads=128 blocks=cld(Int(f.nbodies), 128) floating_update_kernel!(device, step, T(g), Val(3), Val(final), Val(carried), Val(cache_derivative))
    return nothing
end

#---------------------------------------------------------------
# RK4 floating rigid-body accumulators and stage/final kernels
#---------------------------------------------------------------

prepare_floating_rk4(::Nothing) = nothing
function prepare_floating_rk4(floating)
    floating.active || return nothing
    nstate = max(Int(floating.nbodies), 1)
    return (;
        center_sum  = CUDA.zeros(eltype(floating.velocity), nstate),
        vel_sum     = CUDA.zeros(eltype(floating.velocity), nstate),
        omega_sum   = CUDA.zeros(eltype(floating.omega), nstate),
        ang_acc_sum = CUDA.zeros(eltype(floating.angular_acceleration), nstate),
    )
end

function floating_rk4_stage_kernel!(f, rk4, step, g::T, ::Val{D}, ::Val{Stage}, ::Val{CacheDerivative}) where {T, D, Stage, CacheDerivative}
    step_active(step) || return nothing
    b = thread_index()
    b > f.nbodies && return nothing
    dt = step_dt(step)
    time = step_time(step)
    w = Stage == 1 ? (one(T) / T(6)) : (one(T) / T(3))
    α_dt = Stage == 3 ? dt : (dt / T(2))
    gvec = SVector{D, T}(ntuple(d -> d == D ? -g : zero(T), Val(D)))
    stride = D == 2 ? 3 : 6
    @inbounds begin
        f.frozen[b] != 0 && return nothing
        base = stride * (b - 1)
        F = SVector{D, T}(ntuple(d -> f.force[base + d], Val(D)))
        τ = D == 2 ? f.force[base + 3] : SVector{3, T}(f.force[base + 4], f.force[base + 5], f.force[base + 6])
        for d in 1:stride
            f.force[base + d] = zero(T)
        end
        if Stage == 1
            f.center_n[b] = f.center[b]
        end
        Cₙ = f.center_n[b]
        Vₙ = f.velocity[b]
        ωₙ = f.omega[b]
        qₙ = body_orientation(f, b, Val(D))
        C_cur = Stage == 1 ? Cₙ : f.center_half[b]
        V_cur = Stage == 1 ? Vₙ : f.velocity_half[b]
        ω_cur = Stage == 1 ? ωₙ : f.omega_half[b]
        q_cur = Stage == 1 ? qₙ : half_orientation(f, b, Val(D))

        c_con = f.constraints[b]
        if c_con.active
            V_cur = constrained_velocity(V_cur, c_con)
            ω_cur = constrained_omega(ω_cur, c_con, Val(D))
            Vₙ = constrained_velocity(Vₙ, c_con)
            ωₙ = constrained_omega(ωₙ, c_con, Val(D))
            a, α = constrained_derivative(f, b, F, τ, gvec, C_cur, q_cur, ω_cur, Val(D))
        elseif D == 2
            a = F / f.mass[b] + gvec
            α = τ / f.inertia[b]
        else
            a = F / f.mass[b] + gvec
            α = angular_acceleration(q_cur, ω_cur, τ, f.inertia[b], f.inertia_inv[b])
        end
        if CacheDerivative
            f.acceleration[b] = a
            f.angular_acceleration[b] = α
        end

        held = time < f.pause[b]
        if held
            if Stage == 1
                rk4.center_sum[b]  = zero(Vₙ)
                rk4.vel_sum[b]     = zero(a)
                rk4.omega_sum[b]   = zero(ωₙ)
                rk4.ang_acc_sum[b] = zero(α)
            end
            f.velocity_half[b] = zero(Vₙ)
            f.omega_half[b]    = zero(ωₙ)
            f.center_half[b]   = Cₙ
            f.turn[b]          = zero(ωₙ)
            D == 2 ? (f.angle_half[b] = f.angle[b]) : (f.orientation_half[b] = qₙ)
        else
            if Stage == 1
                rk4.center_sum[b]  = w * V_cur
                rk4.vel_sum[b]     = w * a
                rk4.omega_sum[b]   = w * ω_cur
                rk4.ang_acc_sum[b] = w * α
            else
                rk4.center_sum[b]  += w * V_cur
                rk4.vel_sum[b]     += w * a
                rk4.omega_sum[b]   += w * ω_cur
                rk4.ang_acc_sum[b] += w * α
            end
            v_next = Vₙ + α_dt * a
            ω_next = ωₙ + α_dt * α
            if c_con.active
                v_next = constrained_velocity(v_next, c_con)
                ω_next = constrained_omega(ω_next, c_con, Val(D))
            end
            turn_s = α_dt * ω_cur
            f.turn[b] = turn_s
            f.omega_half[b] = ω_next
            if c_con.active && c_con.hinge
                r0 = Cₙ - typeof(Cₙ)(c_con.point)
                c_next = typeof(Cₙ)(c_con.point) + rotate_hinge_offset(r0, turn_s)
                f.center_half[b] = c_next
                f.velocity_half[b] = angular_cross(ω_next, SVector{D, T}(c_next - typeof(Cₙ)(c_con.point)))
            else
                f.center_half[b] = Cₙ + α_dt * V_cur
                f.velocity_half[b] = v_next
            end
            D == 2 ? (f.angle_half[b] = f.angle[b] + turn_s) : (f.orientation_half[b] = advance_orientation(qₙ, turn_s))
        end
        if D == 2
            s, c = sincos(f.turn[b])
            f.rotation[b] = SVector{2, T}(s, c)
        else
            U = eltype(eltype(f.rotation))
            f.rotation[b] = rotation_coefficients(SVector{3, U}(f.turn[b]))
        end
    end
    return nothing
end

function floating_rk4_final_kernel!(f, rk4, step, g::T, ::Val{D}) where {T, D}
    step_active(step) || return nothing
    b = thread_index()
    b > f.nbodies && return nothing
    dt = step_dt(step)
    time = step_time(step)
    w6 = one(T) / T(6)
    gvec = SVector{D, T}(ntuple(d -> d == D ? -g : zero(T), Val(D)))
    stride = D == 2 ? 3 : 6
    @inbounds begin
        f.frozen[b] != 0 && return nothing
        base = stride * (b - 1)
        F = SVector{D, T}(ntuple(d -> f.force[base + d], Val(D)))
        τ = D == 2 ? f.force[base + 3] : SVector{3, T}(f.force[base + 4], f.force[base + 5], f.force[base + 6])
        f.load_force[b] = F
        f.load_torque[b] = τ
        for d in 1:stride
            f.force[base + d] = zero(T)
        end
        Cₙ = f.center_n[b]
        Vₙ = f.velocity[b]
        ωₙ = f.omega[b]
        qₙ = body_orientation(f, b, Val(D))
        C_s4 = f.center_half[b]
        V_s4 = f.velocity_half[b]
        ω_s4 = f.omega_half[b]
        q_s4 = half_orientation(f, b, Val(D))

        c_con = f.constraints[b]
        if c_con.active
            V_s4 = constrained_velocity(V_s4, c_con)
            ω_s4 = constrained_omega(ω_s4, c_con, Val(D))
            Vₙ = constrained_velocity(Vₙ, c_con)
            ωₙ = constrained_omega(ωₙ, c_con, Val(D))
            a4, α4 = constrained_derivative(f, b, F, τ, gvec, C_s4, q_s4, ω_s4, Val(D))
        elseif D == 2
            a4 = F / f.mass[b] + gvec
            α4 = τ / f.inertia[b]
        else
            a4 = F / f.mass[b] + gvec
            α4 = angular_acceleration(q_s4, ω_s4, τ, f.inertia[b], f.inertia_inv[b])
        end
        a_avg = rk4.vel_sum[b] + w6 * a4
        α_avg = rk4.ang_acc_sum[b] + w6 * α4
        f.acceleration[b] = a_avg
        f.angular_acceleration[b] = α_avg

        held = time < f.pause[b]
        if held
            f.velocity[b] = zero(Vₙ)
            f.omega[b]    = zero(ωₙ)
            f.center[b]   = Cₙ
            f.turn[b]     = zero(ωₙ)
        else
            v_avg = rk4.center_sum[b] + w6 * V_s4
            ω_avg = rk4.omega_sum[b] + w6 * ω_s4
            v_new = Vₙ + dt * a_avg
            ω_new = ωₙ + dt * α_avg
            if c_con.active
                v_new = constrained_velocity(v_new, c_con)
                ω_new = constrained_omega(ω_new, c_con, Val(D))
            end
            turn_f = dt * ω_avg
            f.turn[b] = turn_f
            f.omega[b] = ω_new
            if c_con.active && c_con.hinge
                r0 = Cₙ - typeof(Cₙ)(c_con.point)
                c_new = typeof(Cₙ)(c_con.point) + rotate_hinge_offset(r0, turn_f)
                f.center[b] = c_new
                f.velocity[b] = angular_cross(ω_new, SVector{D, T}(c_new - typeof(Cₙ)(c_con.point)))
            else
                f.center[b] = Cₙ + dt * v_avg
                f.velocity[b] = v_new
            end
            if D == 2
                f.angle[b] += turn_f
            else
                f.orientation[b] = advance_orientation(qₙ, turn_f)
            end
        end
        if D == 2
            s, c = sincos(f.turn[b])
            f.rotation[b] = SVector{2, T}(s, c)
        else
            U = eltype(eltype(f.rotation))
            f.rotation[b] = rotation_coefficients(SVector{3, U}(f.turn[b]))
        end
    end
    return nothing
end

function launch_floating_rk4_stage!(floating, rk4, step, g, stage::Val; spring_forces::Bool = true, cache_derivative::Bool = false)
    floating.nbodies == 0 && return nothing
    spring_forces && launch_floating_springs!(floating, step, stage !== Val(1))
    D = floating_dimension(floating.center)
    T = eltype(floating.force)
    f = floating
    device = D == 2 ?
        (; f.nbodies, f.frozen, f.constraints, f.force, f.pause, f.mass, f.inertia, f.center, f.center_n, f.center_half,
           f.velocity, f.velocity_half, f.omega, f.omega_half, f.angle, f.angle_half, f.turn, f.rotation,
           f.acceleration, f.angular_acceleration, f.load_force, f.load_torque) :
        (; f.nbodies, f.frozen, f.constraints, f.force, f.pause, f.mass, f.inertia, f.inertia_inv,
           f.center, f.center_n, f.center_half, f.velocity, f.velocity_half,
           f.omega, f.omega_half, f.orientation, f.orientation_half, f.turn, f.rotation,
           f.acceleration, f.angular_acceleration, f.load_force, f.load_torque)
    @cuda threads=128 blocks=cld(Int(f.nbodies), 128) floating_rk4_stage_kernel!(
        device, rk4, step, T(g), Val(D), stage, Val(cache_derivative))
    return nothing
end

function launch_floating_rk4_final!(floating, rk4, step, g; spring_forces::Bool = true)
    floating.nbodies == 0 && return nothing
    spring_forces && launch_floating_springs!(floating, step, true)
    D = floating_dimension(floating.center)
    T = eltype(floating.force)
    f = floating
    device = D == 2 ?
        (; f.nbodies, f.frozen, f.constraints, f.force, f.pause, f.mass, f.inertia, f.center, f.center_n, f.center_half,
           f.velocity, f.velocity_half, f.omega, f.omega_half, f.angle, f.angle_half, f.turn, f.rotation,
           f.acceleration, f.angular_acceleration, f.load_force, f.load_torque) :
        (; f.nbodies, f.frozen, f.constraints, f.force, f.pause, f.mass, f.inertia, f.inertia_inv,
           f.center, f.center_n, f.center_half, f.velocity, f.velocity_half,
           f.omega, f.omega_half, f.orientation, f.orientation_half, f.turn, f.rotation,
           f.acceleration, f.angular_acceleration, f.load_force, f.load_torque)
    @cuda threads=128 blocks=cld(Int(f.nbodies), 128) floating_rk4_final_kernel!(
        device, rk4, step, T(g), Val(D))
    return nothing
end

# Bootstrap/rebuild derivatives are evaluated at the accepted full state.
# Ordinary single-neighbor predictors reuse the previous half-state derivative.
function floating_derivative_kernel!(f, step, g::T, ::Val{D}) where {T, D}
    step_active(step) || return nothing
    b = thread_index()
    b > f.nbodies && return nothing
    gvec = SVector{D, T}(ntuple(d -> d == D ? -g : zero(T), Val(D)))
    stride = D == 2 ? 3 : 6
    @inbounds begin
        f.frozen[b] != 0 && return nothing
        base = stride * (b - 1)
        force = SVector{D, T}(ntuple(d -> f.force[base + d], Val(D)))
        f.load_force[b] = force
        f.load_torque[b] = D == 2 ? f.force[base + 3] :
            SVector{3,T}(f.force[base + 4], f.force[base + 5], f.force[base + 6])
        if f.constraints[b].active
            torque = if D == 2
                f.force[base + 3]
            else
                SVector{3,T}(f.force[base + 4], f.force[base + 5], f.force[base + 6])
            end
            q = body_orientation(f, b, Val(D))
            a, alpha = constrained_derivative(f, b, force, torque, gvec, f.center[b], q, f.omega[b], Val(D))
            f.acceleration[b] = a
            f.angular_acceleration[b] = alpha
        elseif D == 2
            f.acceleration[b] = force / f.mass[b] + gvec
            f.angular_acceleration[b] = f.force[base + 3] / f.inertia[b]
        else
            f.acceleration[b] = force / f.mass[b] + gvec
            torque = SVector{3, T}(f.force[base + 4], f.force[base + 5], f.force[base + 6])
            f.angular_acceleration[b] = angular_acceleration(f.orientation[b], f.omega[b], torque,
                                                           f.inertia[b], f.inertia_inv[b])
        end
        for d in 1:stride
            f.force[base + d] = zero(T)
        end
    end
    return nothing
end

"""
    launch_floating_derivative!(floating, step, g)

Cache the linear and angular acceleration from the accumulated full-state
force/torque, and clear the force. Use after startup or rebuild evaluation in
the single-neighbor scheme. Corrector updates refresh the cache at the half state.
"""
function launch_floating_derivative!(floating, step, g)
    f = floating
    f.nbodies == 0 && return nothing
    launch_floating_springs!(f,step,false)
    D = floating_dimension(f.center)
    device = if D == 2
        (; f.nbodies, f.frozen, f.constraints, f.center, f.omega, f.force, f.mass, f.inertia, f.acceleration, f.angular_acceleration,
           f.load_force, f.load_torque)
    else
        (; f.nbodies, f.frozen, f.constraints, f.center, f.force, f.mass, f.inertia, f.inertia_inv, f.orientation, f.omega,
           f.acceleration, f.angular_acceleration, f.load_force, f.load_torque)
    end
    @cuda threads=128 blocks=cld(Int(f.nbodies), 128) floating_derivative_kernel!(device, step, eltype(f.force)(g), Val(D))
    return nothing
end

#---------------------------------------------------------------
# Rigid placement of the body particles
#---------------------------------------------------------------

function floating_particles_kernel!(PosOut, VelOut, PosIn, indices, ParticleType, GroupMarker, body, origin,
                                    center, velocity, omega, rotation, step, PosCellsOut, CellID, gridarg, H,
                                    ::Val{2}, n::Int32, vel_rho = nothing, Density = nothing, cell_overflow = nothing,
                                    overflow_slot::Int32 = Int32(1))
    step_active(step) || return nothing
    j = thread_index()
    T = eltype(eltype(VelOut))
    ov = zero(T)
    @inbounds if j <= n
        i = indices[j]
        if ParticleType[i] != Frozen
            b = body[GroupMarker[i]]
            r = PosIn[i] - origin[b]
            s, c = rotation[b]
            r = typeof(r)(c * r[1] - s * r[2], s * r[1] + c * r[2])
            x = center[b] + r
            PosOut[i] = x
            V = velocity[b]
            v = V + omega[b] * typeof(V)(-r[2], r[1])
            VelOut[i] = v
            if vel_rho !== nothing && !(VelOut isa VelRhoVelView)
                store_vel_rho!(vel_rho, i, v, Density[i])
            end
            ov = store_pos_cell_overflow!(PosCellsOut, cell_overflow, i, x, CellID, gridarg, H, overflow_slot)
        end
    end
    block_update_cell_overflow!(cell_overflow, ov, overflow_slot)
    return nothing
end

function floating_particles_kernel!(PosOut::AbstractVector{SVector{3, TP}},
                                    VelOut::AbstractVector{SVector{3, T}},
                                    PosIn::AbstractVector{SVector{3, TP}},
                                    indices, ParticleType, GroupMarker, body, origin,
                                    center::AbstractVector{SVector{3, TP}},
                                    velocity::AbstractVector{SVector{3, T}},
                                    omega::AbstractVector{SVector{3, T}},
                                    rotation::AbstractVector{SVector{5, U}},
                                    step, PosCellsOut, CellID, gridarg, H,
                                    ::Val{3}, n::Int32, vel_rho = nothing, Density = nothing, cell_overflow = nothing,
                                    overflow_slot::Int32 = Int32(1)) where {T, TP, U}
    step_active(step) || return nothing
    j = thread_index()
    ov = zero(T)
    @inbounds if j <= n
        i = indices[j]
        if ParticleType[i] != Frozen
            b = body[GroupMarker[i]]
            r = SVector{3, TP}(PosIn[i] - origin[b])
            rotated_r = rotate_offset(r, rotation[b])
            x = center[b] + rotated_r
            PosOut[i] = x
            v = velocity[b] + cross(omega[b], SVector{3, T}(rotated_r))
            VelOut[i] = v
            if vel_rho !== nothing && !(VelOut isa VelRhoVelView)
                store_vel_rho!(vel_rho, i, v, Density[i])
            end
            ov = store_pos_cell_overflow!(PosCellsOut, cell_overflow, i, x, CellID, gridarg, H, overflow_slot)
        end
    end
    block_update_cell_overflow!(cell_overflow, ov, overflow_slot)
    return nothing
end

function floating_particles_rigid_kernel!(PosOut, VelOut, ids, indices, ParticleType, GroupMarker, body,
                                          local_offsets, offset_base::Int32, center, velocity, omega, angle,
                                          step, PosCellsOut, CellID, gridarg, H, ::Val{2}, n::Int32,
                                          vel_rho = nothing, Density = nothing, cell_overflow = nothing,
                                          overflow_slot::Int32 = Int32(1))
    step_active(step) || return nothing
    j = thread_index()
    T = eltype(eltype(VelOut))
    TP = eltype(eltype(PosOut))
    ov = zero(T)
    @inbounds if j <= n
        i = indices[j]
        if ParticleType[i] != Frozen
            b = body[GroupMarker[i]]
            r0 = local_offsets[Int(ids[i]) - Int(offset_base)]
            s, c = sincos(angle[b])
            r = SVector{2, TP}(c * r0[1] - s * r0[2], s * r0[1] + c * r0[2])
            x = center[b] + r
            PosOut[i] = x
            V = velocity[b]
            v = V + omega[b] * typeof(V)(-r[2], r[1])
            VelOut[i] = v
            if vel_rho !== nothing && !(VelOut isa VelRhoVelView)
                store_vel_rho!(vel_rho, i, v, Density[i])
            end
            ov = store_pos_cell_overflow!(PosCellsOut, cell_overflow, i, x, CellID, gridarg, H, overflow_slot)
        end
    end
    block_update_cell_overflow!(cell_overflow, ov, overflow_slot)
    return nothing
end

function floating_particles_rigid_kernel!(PosOut::AbstractVector{SVector{3, TP}},
                                          VelOut::AbstractVector{SVector{3, T}},
                                          ids, indices, ParticleType, GroupMarker, body,
                                          local_offsets, offset_base::Int32,
                                          center::AbstractVector{SVector{3, TP}},
                                          velocity::AbstractVector{SVector{3, T}},
                                          omega::AbstractVector{SVector{3, T}},
                                          orientation::AbstractVector{SVector{4, T}},
                                          step, PosCellsOut, CellID, gridarg, H, ::Val{3}, n::Int32,
                                          vel_rho = nothing, Density = nothing, cell_overflow = nothing,
                                          overflow_slot::Int32 = Int32(1)) where {T, TP}
    step_active(step) || return nothing
    j = thread_index()
    ov = zero(T)
    @inbounds if j <= n
        i = indices[j]
        if ParticleType[i] != Frozen
            b = body[GroupMarker[i]]
            r0 = local_offsets[Int(ids[i]) - Int(offset_base)]
            rotated_r = rotate_vector_tp(orientation[b], r0)
            x = center[b] + rotated_r
            PosOut[i] = x
            v = velocity[b] + cross(omega[b], SVector{3, T}(rotated_r))
            VelOut[i] = v
            if vel_rho !== nothing && !(VelOut isa VelRhoVelView)
                store_vel_rho!(vel_rho, i, v, Density[i])
            end
            ov = store_pos_cell_overflow!(PosCellsOut, cell_overflow, i, x, CellID, gridarg, H, overflow_slot)
        end
    end
    block_update_cell_overflow!(cell_overflow, ov, overflow_slot)
    return nothing
end

"""
    launch_floating_particles!(floating, PosOut, VelOut, PosIn, ParticleType, GroupMarker, step, final::Bool;
                               pos_cells = nothing, CellID = nothing, grid = nothing, H = 0)

Move the body particles rigidly to the stage's centre and orientation, with the
rigid velocity `V + ω × r`. When stable `particle_ids` are supplied, positions
are reconstructed directly from immutable body-frame offsets `local_offsets` so
no incremental floating-point shear or drift can accumulate over long runs.
"""
function launch_floating_particles!(floating, PosOut, VelOut, PosIn, ParticleType, GroupMarker, step,
                                    final::Bool; pos_cells = nothing, CellID = nothing, grid = nothing,
                                    H = zero(eltype(floating.force)), particle_ids = nothing,
                                    vel_rho = nothing, Density = nothing, cell_overflow = nothing)
    n = length(floating.indices)
    n == 0 && return nothing
    if hasproperty(floating, :mechanics)
        return place_native_rigid_particles!(floating, PosOut, VelOut, particle_ids, ParticleType, GroupMarker, step, final;
            pos_cells, cells = CellID, grid, support = H, vel_rho, Density, cell_overflow)
    end
    center, velocity, omega = final ? (floating.center, floating.velocity, floating.omega) :
                                      (floating.center_half, floating.velocity_half, floating.omega_half)
    ov_slot = final ? Int32(1) : Int32(2)
    D = floating_dimension(floating.center)
    if particle_ids !== nothing && hasproperty(floating, :local_offsets) && !isempty(floating.local_offsets)
        pose = D == 2 ? (final ? floating.angle : floating.angle_half) :
                        (final ? floating.orientation : floating.orientation_half)
        @cuda threads=ELEMENTWISE_THREADS blocks=cld(n, ELEMENTWISE_THREADS) floating_particles_rigid_kernel!(
            PosOut, VelOut, particle_ids, floating.indices, ParticleType, GroupMarker, floating.body,
            floating.local_offsets, floating.local_offset_base, center, velocity, omega, pose,
            step, pos_cells, CellID, grid, H, Val(D), Int32(n), vel_rho, Density, cell_overflow, ov_slot)
        return nothing
    end
    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n, ELEMENTWISE_THREADS) floating_particles_kernel!(
        PosOut, VelOut, PosIn, floating.indices, ParticleType, GroupMarker, floating.body, floating.center_n,
        center, velocity, omega, floating.rotation, step, pos_cells, CellID, grid, H,
        Val(D), Int32(n), vel_rho, Density, cell_overflow, ov_slot)
    return nothing
end

include("GPURigidBodyDynamics.jl")
include("GPURigidBodyDynamicsPlanar.jl")
include("GPURigidTorsions.jl")
include("GPURigidVelocities.jl")
include("GPUFloatingBodySprings.jl")
include("GPURigidBodyContactsPlanar.jl")

end # module GPUFloating
