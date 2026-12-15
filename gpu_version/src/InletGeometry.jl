using StaticArrays: SVector
using .OpenBoundaries: channel_distance, in_port_buffer

function port_geometry(geometry::Vector{SPHGeometry{D,T}}, flow, constants) where {D,T}
    inlet, outlet = flow.ports
    length(inlet.center) == D || throw(ArgumentError("Port and case dimensions differ."))
    events = ceil(Int, flow.duration * flow.velocity / flow.spacing) + 1
    count_rows(p) = (Int128(p.rows)+1)*(Int128(p.cols)+1)
    count_rows(inlet)*(events+flow.inlet_layers) + count_rows(outlet)*flow.outlet_layers <= typemax(Int32) ||
        throw(ArgumentError("Port buffers and reserve exceed the particle index range."))
    function overlaps(x, incoming)
        depth = channel_distance(flow,x,incoming) * (incoming ? -1 : 1)
        return depth >= -flow.spacing*1e-5 && in_port_buffer(flow,x,incoming,depth)
    end
    for g in geometry
        g.Type == Fluid || continue
        g.GroupMarker == flow.fluid_marker || throw(ArgumentError("Use one shared fluid marker."))
        any(x -> overlaps(x,true) || overlaps(x,false), g.Particles.Position) &&
            throw(ArgumentError("Initial fluid overlaps an opening or its buffer. Move it at least one spacing inside."))
    end
    function seed(p, marker, incoming)
        points = [p.center + flow.spacing*((i-p.rows/2)*p.u + (j-p.cols/2)*p.v)
                  for j in 0:p.cols for i in 0:p.rows]
        layers = incoming ? flow.inlet_layers : flow.outlet_layers
        step = (incoming ? -flow.spacing : flow.spacing)*p.n
        any(overlaps(x+k*step,!incoming) for x in points for k in 0:layers-1) &&
            throw(ArgumentError("The inlet and outlet buffers overlap. Check their positions and directions."))
        density = flow.hydrostatic_correction ? hydrostatic_density(points, constants; water_level = flow.water_level) : constants.ρ₀
        return SPHGeometry{D,T}(points; Density = density, Type = Fluid, GroupMarker = Int(marker))
    end
    return open_channel_geometry([geometry; seed(inlet,flow.inlet_marker,true); seed(outlet,flow.outlet_marker,false)],flow)
end

"""
    inlet_geometry(geometry, flow, constants; first_height, lateral = nothing)
    inlet_geometry(geometry, jet, constants)

Add matching open-boundary buffers and an emission reserve before allocating
particles. For a channel, supply the lowest particle height and, in 3D, the
first and last Y coordinates. For a 2D jet, draw the initial fluid with marker
1 and use wall markers above 5. Keep the drawn fluid inside the open planes.
"""
function inlet_geometry(geometry::Vector{SPHGeometry{D,T}}, flow::OpenChannel{T}, constants;
                        first_height = nothing, lateral = nothing) where {D,T}
    flow.ports === nothing || return port_geometry(geometry,flow,constants)
    first_height === nothing && throw(ArgumentError("Supply first_height for a straight channel."))
    dx = flow.spacing
    isfinite(first_height) && first_height <= flow.water_level ||
        throw(ArgumentError("First inlet height must be at or below WaterLevel."))
    D == 2 || (D == 3 && lateral !== nothing && length(lateral) == 2 &&
        all(isfinite, lateral) && lateral[1] <= lateral[2]) ||
        throw(ArgumentError("A 3D inlet requires ordered lateral Y limits."))
    heights = first_height:dx:flow.water_level
    ys = D == 3 ? (lateral[1]:dx:lateral[2]) : (0.0,)
    events = ceil(Int, flow.duration * flow.velocity / dx) + 1
    Int128(length(heights)) * length(ys) * (events + flow.inlet_layers + flow.outlet_layers) <= typemax(Int32) ||
        throw(ArgumentError("Channel buffers and reserve exceed the particle index range."))
    for g in geometry
        g.Type == Fluid || continue
        g.GroupMarker == flow.fluid_marker || throw(ArgumentError("Use one fluid group marker for the channel."))
        all(p -> flow.inlet < p[1] < flow.outlet, g.Particles.Position) ||
            throw(ArgumentError("Place initial fluid strictly between inlet and outlet X. Leave the planes for generated buffers."))
    end
    function seed(x, marker)
        points = [D == 2 ? SVector(x, h) : SVector(x, y, h) for y in ys for h in heights]
        density = flow.hydrostatic_correction ? hydrostatic_density(points, constants; water_level = flow.water_level) : constants.ρ₀
        return SPHGeometry{D,T}(points; Density = density, Type = Fluid, GroupMarker = Int(marker))
    end
    seeds = [geometry; seed(flow.inlet, flow.inlet_marker); seed(flow.outlet, flow.outlet_marker)]
    return open_channel_geometry(seeds, flow)
end

function inlet_geometry(geometry::Vector{SPHGeometry{2,T}}, jet::ImpingingJet{T}, constants) where T
    dx, layers = jet.spacing, Int(jet.layers)
    left, right, height = jet.inlet
    n = round(Int, (right - left) / dx)
    n > 0 && abs(n * dx - (right - left)) <= 1e-6 * dx ||
        throw(ArgumentError("Jet width must be a positive whole number of particle spacings."))
    rows = dx:dx:jet.outlet_height
    isempty(rows) && throw(ArgumentError("Jet outlet height must be at least one particle spacing."))
    events = ceil(Int, jet.duration * jet.velocity / dx) + 1
    (Int128(n) + 1) * (layers + events) + 2 * Int128(length(rows)) * layers <= typemax(Int32) ||
        throw(ArgumentError("Jet buffers and reserve exceed the particle index range."))
    xs = range(left, right; length = n + 1)
    velocity = SVector{2,T}(0, -jet.velocity)
    function region(points, marker, kind; v = zero(velocity), density = fill(constants.ρ₀, length(points)))
        particles = particle_struct_array(points, constants.ρ₀; Density = density, Velocity = fill(v, length(points)))
        return SPHGeometry{2,T}(; Particles = particles, GroupMarker = Int(marker), Type = kind)
    end
    result = SPHGeometry{2,T}[]
    for g in geometry
        if g.Type == Fluid
            g.GroupMarker == 1 || throw(ArgumentError("Use fluid group marker 1 for the jet."))
            all(p -> jet.outlets[1] < p[1] < jet.outlets[2] && p[2] < height, g.Particles.Position) ||
                throw(ArgumentError("Place jet fluid below the nozzle and between the outlets."))
            push!(result, region(g.Particles.Position, 1, Fluid; v = velocity, density = g.Particles.Density))
        else
            g.GroupMarker > 5 || throw(ArgumentError("Jet markers 1–5 are reserved. Use wall markers above 5."))
            push!(result, g)
        end
    end
    push!(result, region([SVector(x, height + k*dx) for k in 0:layers-1 for x in xs], 2, Fluid; v = velocity))
    for (marker, plane, sign) in ((3, jet.outlets[1], -1), (4, jet.outlets[2], 1))
        push!(result, region([SVector(plane + sign*k*dx, y) for k in 0:layers-1 for y in rows], marker, Fluid))
    end
    reserve = [SVector(x, height + (layers-1)*dx) for _ in 1:events for x in xs]
    push!(result, region(reserve, jet.reserve_marker, Frozen))
    return result
end
