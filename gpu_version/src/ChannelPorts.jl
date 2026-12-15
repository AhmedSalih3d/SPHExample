# Port centers and normals are in world coordinates. In 3D the transverse
# basis stays orthogonal even for a vertical nozzle.
function channel_ports(config, dx, speed)
    function build(c, velocity)
        D = length(c.center)
        D in (2,3) && all(isfinite, c.center) && isfinite(c.angle) &&
            isfinite(c.span) && c.span >= 0 && isfinite(velocity) && velocity > 0 ||
            throw(ArgumentError("Each opening needs a finite center, direction, nonnegative span and positive speed."))
        s, a = sind(Float64(c.angle)), cosd(Float64(c.angle))
        if D == 2
            n = SVector(a,s)
            u = SVector(-s,a)
            v = zero(u)
            width = 0.0
        else
            isfinite(c.width) && c.width >= 0 && -90 <= c.tilt <= 90 ||
                throw(ArgumentError("Use a nonnegative width and elevation from -90 to 90 degrees."))
            t, b = sind(Float64(c.tilt)), cosd(Float64(c.tilt))
            n = SVector(a*b,s*b,t)
            v = SVector(-s,a,0.0)
            u = cross(n,v)
            width = Float64(c.width)
        end
        rows = round(Int, c.span/dx)
        cols = round(Int, width/dx)
        return (; center = SVector{D,Float64}(c.center), n, u, v, rows, cols, velocity)
    end
    inlet = build(config.inlet, speed)
    outlet = build(config.outlet, typeof(speed)(config.outletSpeed))
    length(inlet.center) == length(outlet.center) || throw(ArgumentError("Port dimensions differ."))
    norm(inlet.center-outlet.center) >= dx || throw(ArgumentError("Separate the inlet and outlet centers by at least dx."))
    return (; inlet, outlet)
end

shift_ports(::Nothing, origin) = nothing
shift_ports(ports, origin) = map(p -> merge(p, (; center = p.center-origin)), ports)

@inline channel_port(flow, incoming) = incoming ? flow.ports.inlet : flow.ports.outlet

@inline function channel_distance(flow, point::SVector{D,T}, incoming) where {D,T}
    flow.ports === nothing && return point[1] - T(incoming ? flow.inlet : flow.outlet)
    port = channel_port(flow, incoming)
    return dot(point - SVector{D,T}(port.center), SVector{D,T}(port.n))
end

@inline function channel_offset(flow, dim::Val{D}, distance::T, incoming) where {D,T}
    flow.ports === nothing && return channel_vector(dim, distance)
    return distance * SVector{D,T}(channel_port(flow,incoming).n)
end

@inline function channel_velocity(flow, dim, incoming)
    speed = flow.ports === nothing ? flow.velocity : channel_port(flow,incoming).velocity
    return channel_offset(flow, dim, speed, incoming)
end

@inline function channel_ghost(flow, point::SVector{D,T}, incoming, factor) where {D,T}
    if flow.ports === nothing
        plane = incoming ? flow.inlet : flow.outlet
        return factor == 1 ? setindex(point,T(plane),1) : setindex(point,2plane-point[1],1)
    end
    return point - channel_offset(flow,Val(D),T(factor)*channel_distance(flow,point,incoming),incoming)
end

@inline function in_port_buffer(flow, point::SVector{D,T}, incoming, depth) where {D,T}
    flow.ports === nothing && return true
    port = channel_port(flow,incoming)
    delta = point - SVector{D,T}(port.center)
    dx = T(flow.spacing)
    layers = incoming ? flow.inlet_layers : flow.outlet_layers
    return depth <= layers*dx &&
        abs(dot(delta,SVector{D,T}(port.u))) <= T(port.rows+1)*dx/2 &&
        (D == 2 || abs(dot(delta,SVector{D,T}(port.v))) <= T(port.cols+1)*dx/2)
end
