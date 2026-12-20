"""
    SpinningInlet{T}(; Center, Radius, RPM, Diameter, Velocity, Spacing, Duration,
                      Nozzles=1, Elevation=0, Phase=0, FluidMarker=1, ReserveMarker=2)

Prescribed 3D spray rotating about +Z. Center is the hub in metres, Radius the
arm length, and Velocity the discharge speed relative to each circular nozzle.
Angles are degrees from +X (Phase) and above horizontal (Elevation). Positive
RPM rotates counterclockwise viewed from above. Use with `inlet_geometry`.
"""
struct SpinningInlet{T}
    center::SVector{3,Float64}
    radius::Float64
    omega::Float64
    diameter::Float64
    velocity::T
    spacing::Float64
    duration::Float64
    nozzles::Int32
    elevation::Float64
    phase::Float64
    fluid_marker::Int32
    reserve_marker::Int32
end

function SpinningInlet{T}(; Center, Radius, RPM, Diameter, Velocity, Spacing, Duration,
                           Nozzles=1, Elevation=0, Phase=0, FluidMarker=1, ReserveMarker=2) where T
    length(Center) == 3 && all(isfinite, Center) && all(isfinite, (Radius, RPM, Diameter,
        T(Velocity), Spacing, Duration, Elevation, Phase)) || throw(ArgumentError("Enter finite spray parameters and a 3D center."))
    Radius >= 0 && Diameter >= Spacing > 0 && T(Velocity) > 0 && Duration > 0 &&
        -90 <= Elevation <= 90 || throw(ArgumentError("Use positive speed and duration, nonnegative radius, diameter ≥ dx and elevation within ±90 degrees."))
    isinteger(Nozzles) && 1 <= Nozzles <= typemax(Int32) || throw(ArgumentError("Use a positive integer nozzle count."))
    Nozzles > 1 && 2Radius * sinpi(1 / Nozzles) < Diameter && throw(ArgumentError("Nozzles overlap. Increase the arm radius or reduce their diameter or count."))
    FluidMarker != ReserveMarker && all(m -> isinteger(m) && 1 <= m <= typemax(Int32), (FluidMarker, ReserveMarker)) ||
        throw(ArgumentError("Use distinct positive fluid and reserve markers."))
    flow = SpinningInlet{T}(SVector{3,Float64}(Center), Radius, RPM * (pi / 30), Diameter,
        Velocity, Spacing, Duration, Nozzles, deg2rad(Elevation), deg2rad(Phase), FluidMarker, ReserveMarker)
    layers = ceil(flow.duration * flow.velocity / flow.spacing)
    (1 + layers) * flow.nozzles * max(1, (flow.diameter / (2flow.spacing))^2) <= typemax(Int32) ||
        throw(ArgumentError("Spinning inlet reserve exceeds the particle index range."))
    return flow
end

function spray_offsets(flow)
    r = flow.diameter / (2flow.spacing)
    n = floor(Int, r + 1e-10)
    return [(u * flow.spacing, v * flow.spacing) for u in -n:n for v in -n:n if hypot(u,v) <= r + 1e-10]
end

function spray_sample(flow, time, arm, u, v)
    sn, cs = sincos(flow.phase + flow.omega * time + 2pi * arm / flow.nozzles)
    tilt, horizontal = sincos(flow.elevation)
    radial = SVector(cs, sn, 0.0)
    tangent = SVector(-sn, cs, 0.0)
    up = SVector(0.0, 0.0, 1.0)
    offset = (flow.radius - v * tilt) * radial + u * tangent + v * horizontal * up
    velocity = flow.velocity * (horizontal * radial + tilt * up) +
        flow.omega * SVector(-offset[2], offset[1], 0.0)
    return flow.center + offset, velocity
end

function inlet_geometry(geometry::Vector{SPHGeometry{3,T}}, flow::SpinningInlet{T}, constants) where T
    any(g -> g.GroupMarker == flow.reserve_marker, geometry) && throw(ArgumentError("ReserveMarker already in use."))
    T(flow.spacing) == constants.dx || throw(ArgumentError("Spray spacing differs from simulation dx."))
    offsets = spray_offsets(flow)
    rows = length(offsets) * Int(flow.nozzles)
    layers = ceil(Int, flow.duration * flow.velocity / flow.spacing)
    rows * (layers + 1) + sum(g -> length(g.Particles.Position), geometry; init=0) <= typemax(Int32) ||
        throw(ArgumentError("Spinning inlet exceeds the particle index range."))
    samples = [spray_sample(flow, 0.0, arm, u, v) for arm in 0:flow.nozzles-1 for (u,v) in offsets]
    initial = particle_struct_array(first.(samples), T(constants.ρ₀); Velocity=SVector{3,T}.(last.(samples)))
    reserve = particle_struct_array(fill(flow.center, rows * layers), T(constants.ρ₀))
    return [geometry;
        SPHGeometry{3,T}(Particles=initial, GroupMarker=Int(flow.fluid_marker), Type=Fluid);
        SPHGeometry{3,T}(Particles=reserve, GroupMarker=Int(flow.reserve_marker), Type=Frozen)]
end

function prepare_open_boundary(flow::SpinningInlet{T}, particles, constants, kernel, metadata; origin=nothing) where T
    flow.duration >= metadata.SimulationTime || throw(ArgumentError("Spray duration is shorter than SimulationTime."))
    sort(Int.(particles.ID)) == collect(1:length(particles)) || throw(ArgumentError("Spinning inlet requires dense stable IDs."))
    reserve = sort!(findall(==(flow.reserve_marker), particles.GroupMarker); by=i -> particles.ID[i])
    offsets = spray_offsets(flow)
    rows = length(offsets) * Int(flow.nozzles)
    length(reserve) == rows * ceil(Int, flow.duration * flow.velocity / flow.spacing) &&
        all(i -> particles.Type[i] == Frozen, reserve) || throw(ArgumentError("Generate the spinning inlet reserve with inlet_geometry."))
    shift = origin === nothing ? zero(flow.center) : SVector{3,Float64}(origin)
    times = fill(Inf, length(particles))
    positions = zeros(SVector{3,Float64}, length(particles))
    velocities = zeros(SVector{3,T}, length(particles))
    # Precompute in stable ID order. Sorting on the GPU never changes the release schedule.
    for (k,i) in enumerate(reserve)
        id = particles.ID[i]
        layer, row = divrem(k-1, rows)
        arm, point = divrem(row, length(offsets))
        times[id] = (layer + 1) * flow.spacing / flow.velocity
        p, v = spray_sample(flow, times[id], arm, offsets[point+1]...)
        positions[id] = p - shift
        velocities[id] = v
    end
    return (; configuration=flow, emission_time=CuArray(times), emission_position=CuArray(positions),
        emission_velocity=CuArray(velocities), counters=CUDA.zeros(Int32,2),
        reserve_particles=length(reserve), initial_active_fluid=count(==(Fluid),particles.Type))
end

function spray_events_kernel!(positions, velocity, density, types, groups, ids, cells, pos_cells,
                              grid, state, kernel, constants, step, n, target_indices = nothing)
    step_active(step) || return nothing
    idx = thread_index()
    idx > n && return nothing
    flow = state.configuration
    @inbounds begin
        i = target_indices === nothing ? idx : target_indices[idx]
        if types[i] == Frozen && groups[i] == flow.reserve_marker
            id = ids[i]
            elapsed = step_time(step) + Float64(step_dt(step)) - state.emission_time[id]
            if elapsed >= 0
                velocity[i] = state.emission_velocity[id]
                positions[i] = state.emission_position[id] + elapsed * state.emission_velocity[id]
                density[i] = constants.ρ₀
                groups[i], types[i] = flow.fluid_marker, Fluid
                store_pos_cell!(pos_cells, i, positions[i], cells, grid, kernel.H)
                CUDA.@atomic state.counters[1] += Int32(1)
                _request_open_rebuild!(step, kernel.H)
            end
        end
    end
    return nothing
end
