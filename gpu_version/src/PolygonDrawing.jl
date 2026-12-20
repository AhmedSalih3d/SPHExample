module PolygonDrawing

Base.Experimental.@optlevel 1

"""
Draw the geometry of a particle case as Meshes.jl polygons.

Every 2D helper returns a `PolyArea` (or a `Multi` of them) whose outer ring is
counter clockwise and whose holes are clockwise, so the result can be passed
straight to `ParticleRegion`, combined in a `Multi` or written with
`SavePolygonVTKHDF`. Points can be given as tuples, vectors, `SVector`s or
Meshes `Point`s; lengths are plain numbers (metres) and angles are in radians
(use `deg2rad` for degrees).

* Filled shapes: `polygon`, `triangle`, `rectangle`, `square`,
  `regular_polygon`, `circle`.
* Walls with a thickness: `line`, `polyline`, `outline`. The `side` keyword
  places the wall relative to the drawn path along its normal, `offset` moves
  it further along that normal.
* `offset_polygon` grows or shrinks a shape, `arc` returns points on a circular
  arc for `polyline` and `polygon`, and `translate`, `rotate`, `scale` and
  `mirror` transform shapes.
* `prism` extrudes a 2D shape along `z` for 3D particle regions.
* `PolygonSurface` describes explicit 3D polygon faces for surface export.

Corners of offset paths are mitred, so straight walls keep sharp corners;
corners sharper than `miter_limit` are bevelled on their convex side. A wall that
is too thick for its path (an inner offset that crosses itself or collapses)
throws an `ArgumentError` instead of returning an invalid polygon.
"""

export polygon, triangle, rectangle, square, regular_polygon, circle, arc,
       line, polyline, outline, offset_polygon,
       translate, rotate, scale, mirror,
       ExtrudedPolygon, PolygonSurface, prism

using LinearAlgebra: cross, dot, norm
using Meshes
using StaticArrays

const Vec2 = SVector{2, Float64}
const Vec3 = SVector{3, Float64}
const Ring = Vector{Vec2}

"""
    PolygonSurface(points, faces)

A 3D surface with explicit polygon faces, for geometry that is not a vertical
extrusion (for example a pyramid or tapered prism). Points have three finite
coordinates; faces contain at least three distinct one-based point indices.
Faces should be planar convex polygons with outward winding. Accepted by
`SavePolygonVTKHDF` and `SavePolygonMotionSequence`.
"""
struct PolygonSurface
    points::Vector{SVector{3,Float64}}
    faces::Vector{Vector{Int}}

    function PolygonSurface(points, faces)
        ps = SVector{3,Float64}.(collect(points))
        fs = [Int.(collect(face)) for face in faces]
        !isempty(ps) && all(p -> all(isfinite, p), ps) ||
            throw(ArgumentError("surface points must be nonempty and finite"))
        !isempty(fs) && all(f -> length(f) >= 3 && length(unique(f)) == length(f) && all(i -> 1 <= i <= length(ps), f), fs) ||
            throw(ArgumentError("surface faces need at least three distinct valid point indices"))
        new(ps, fs)
    end
end

function translate(shape::PolygonSurface, displacement)
    length(displacement) == 3 || throw(DimensionMismatch("surface translation requires three components"))
    return PolygonSurface(shape.points .+ Ref(as_vec3(displacement)), shape.faces)
end

function rotate(shape::PolygonSurface, angle::Real; origin = (0.0, 0.0, 0.0), axis = (0.0, 0.0, 1.0))
    return PolygonSurface(rotate_points_3d(shape.points, angle, as_vec3(origin), as_vec3(axis)), shape.faces)
end

function scale(shape::PolygonSurface, factor; origin = (0.0, 0.0, 0.0))
    return PolygonSurface(scale_points_3d(shape.points, scale_factors_3d(factor), as_vec3(origin)), shape.faces)
end

#  Points and rings

as_vec2(p::Point) = as_vec2(Meshes.ustrip.(to(p)))
function as_vec2(p)
    length(p) == 2 || throw(ArgumentError("expected a 2D point, got $(repr(p))"))
    x = Vec2(Float64(p[1]), Float64(p[2]))
    all(isfinite, x) ||
        throw(ArgumentError("point coordinates must be finite, got $(repr(p))"))
    return x
end

as_vec3(p::Point) = as_vec3(Meshes.ustrip.(to(p)))
function as_vec3(p)
    length(p) == 3 || throw(ArgumentError("expected a 3D point, got $(repr(p))"))
    x = Vec3(Float64(p[1]), Float64(p[2]), Float64(p[3]))
    all(isfinite, x) ||
        throw(ArgumentError("point coordinates must be finite, got $(repr(p))"))
    return x
end

as_tuple(x::Vec2) = (x[1], x[2])

cross2(a, b)   = a[1] * b[2] - a[2] * b[1]
left_normal(u) = Vec2(-u[2], u[1])

function signed_area(ring::Ring)
    n = length(ring)
    return sum(cross2(ring[i], ring[mod1(i + 1, n)]) for i in 1:n) / 2
end

# Length scale of a set of rings, for relative tolerances.
function extent(rings)
    points = reduce(vcat, rings)
    lo = reduce((a, b) -> min.(a, b), points)
    hi = reduce((a, b) -> max.(a, b), points)
    return max(maximum(hi - lo), maximum(abs, hi), maximum(abs, lo), eps())
end

"""
Plain vertices of a point list with consecutive duplicates removed (and the
closing duplicate when `closed`), so that every edge has a direction.
"""
function clean_points(points; closed::Bool)
    raw = Vec2[as_vec2(p) for p in points]
    isempty(raw) && return raw
    tolerance = 1e-12 * extent([raw])
    cleaned = Vec2[raw[1]]
    for x in Iterators.drop(raw, 1)
        norm(x - cleaned[end]) > tolerance && push!(cleaned, x)
    end
    if closed && length(cleaned) > 1 && norm(cleaned[end] - cleaned[1]) <= tolerance
        pop!(cleaned)
    end
    return cleaned
end

shape_rings(shape::PolyArea) =
    Ring[Vec2[as_vec2(p) for p in vertices(r)] for r in rings(shape)]

"""
The first ring of `ring_list` made counter clockwise and the others (holes)
clockwise, so the left normal of every ring points into the shape.
"""
function normalized_rings(ring_list::Vector{Ring})
    outer = signed_area(ring_list[1]) < 0 ? reverse(ring_list[1]) : ring_list[1]
    holes = [signed_area(h) > 0 ? reverse(h) : h for h in ring_list[2:end]]
    return vcat([outer], holes)
end
normalized_rings(shape::PolyArea) = normalized_rings(shape_rings(shape))

"""`PolyArea` with outer ring `outer` and `holes`, oriented as Meshes expects."""
function make_polyarea(outer::Ring, holes = Ring[])
    oriented = normalized_rings(vcat([outer], holes))
    return PolyArea([as_tuple.(ring) for ring in oriented])
end

#  Validation

# Sign of the orientation of `c` relative to the line `a → b`, zero within `tolerance`.
function orientation(a, b, c, tolerance)
    o = cross2(b - a, c - a)
    return abs(o) <= tolerance ? 0 : Int(sign(o))
end

within_box(a, b, p, tol) = all(min.(a, b) .- tol .<= p .<= max.(a, b) .+ tol)

"""Whether the closed segments `a–b` and `c–d` touch or cross."""
function segments_meet(a, b, c, d, area_tolerance, length_tolerance)
    o1 = orientation(a, b, c, area_tolerance)
    o2 = orientation(a, b, d, area_tolerance)
    o3 = orientation(c, d, a, area_tolerance)
    o4 = orientation(c, d, b, area_tolerance)
    o1 * o2 < 0 && o3 * o4 < 0 && return true
    o1 == 0 && within_box(a, b, c, length_tolerance) && return true
    o2 == 0 && within_box(a, b, d, length_tolerance) && return true
    o3 == 0 && within_box(c, d, a, length_tolerance) && return true
    o4 == 0 && within_box(c, d, b, length_tolerance) && return true
    return false
end

"""
Throw an `ArgumentError` mentioning `what` unless every ring has at least
three vertices and a non zero area and no two edges of any rings meet, apart
from consecutive edges of the same ring at their shared vertex.
"""
function check_simple(rings::Vector{Ring}, what)
    scale = extent(rings)
    for ring in rings
        length(ring) >= 3 ||
            throw(ArgumentError("$what needs at least three distinct vertices"))
        abs(signed_area(ring)) > 1e-12 * scale^2 ||
            throw(ArgumentError("$what has zero area"))
    end

    edges = [(r, i) for (r, ring) in enumerate(rings) for i in eachindex(ring)]
    endpoints(r, i) = (rings[r][i], rings[r][mod1(i + 1, length(rings[r]))])
    adjacent(r, i, s, j) = r == s && (j == mod1(i + 1, length(rings[r])) ||
                                      i == mod1(j + 1, length(rings[r])))
    for k in eachindex(edges), l in (k + 1):lastindex(edges)
        (r, i), (s, j) = edges[k], edges[l]
        adjacent(r, i, s, j) && continue
        a, b = endpoints(r, i)
        c, d = endpoints(s, j)
        if segments_meet(a, b, c, d, 1e-12 * scale^2, 1e-12 * scale)
            throw(ArgumentError("$what intersects itself; for a wall, reduce the " *
                                "thickness or offset, or lengthen the short edges"))
        end
    end
    return nothing
end

function point_in_ring(p, ring::Ring)
    inside = false
    n = length(ring)
    for i in 1:n
        a, b = ring[i], ring[mod1(i + 1, n)]
        if (a[2] > p[2]) != (b[2] > p[2]) &&
           p[1] < a[1] + (p[2] - a[2]) * (b[1] - a[1]) / (b[2] - a[2])
            inside = !inside
        end
    end
    return inside
end

#  Offsetting

unit(v) = v / norm(v)

"""
Offset vertices for the joint at `p` between the incoming direction `u1` and
the outgoing direction `u2`, moved by `distance` along the left normal.
"""
function join_points(p, u1, u2, distance, miter_limit)
    n1, n2 = left_normal(u1), left_normal(u2)
    denominator = 1 + dot(n1, n2)
    denominator > 1e-12 ||
        throw(ArgumentError("the path doubles back on itself at $(as_tuple(p))"))
    miter = (n1 + n2) / denominator              # norm = 1 / cos(turn / 2)
    convex_side = distance * cross2(u1, u2) < 0
    if convex_side && norm(miter) > miter_limit
        return (p + distance * n1, p + distance * n2)
    end
    return (p + distance * miter,)
end

"""
    offset_path(points, distance; closed, miter_limit)

Vertices of the path through `points` moved by `distance` along its left
normal (`distance < 0` moves to the right), with mitred joints. The ends of an
open path are moved along the normal of their edge. Throws an `ArgumentError`
when an offset edge reverses its direction, i.e. the distance is larger than
the inner corners around that edge allow.
"""
function offset_path(points::Ring, distance; closed::Bool, miter_limit)
    iszero(distance) && return copy(points)
    n = length(points)
    edge_count = closed ? n : n - 1
    directions = [unit(points[mod1(i + 1, n)] - points[i]) for i in 1:edge_count]
    joints = map(1:n) do i
        if !closed && i == 1
            (points[1] + distance * left_normal(directions[1]),)
        elseif !closed && i == n
            (points[n] + distance * left_normal(directions[end]),)
        else
            incoming = directions[mod1(i - 1, edge_count)]
            join_points(points[i], incoming, directions[i], distance, miter_limit)
        end
    end
    for i in 1:edge_count
        shifted_edge = first(joints[mod1(i + 1, n)]) - last(joints[i])
        if !(dot(shifted_edge, directions[i]) > 0)
            a, b = as_tuple(points[i]), as_tuple(points[mod1(i + 1, n)])
            throw(ArgumentError("offsetting by $distance reverses the edge from $a " *
                                "to $b; the wall is too thick or the offset too " *
                                "large for it"))
        end
    end
    return Vec2[p for joint in joints for p in joint]
end

"""
Closed ring offset by `distance` along its left normal, checked to keep its
orientation (it has not collapsed through itself).
"""
function offset_ring(ring::Ring, distance, miter_limit, what)
    shifted = offset_path(ring, distance; closed = true, miter_limit)
    if sign(signed_area(shifted)) != sign(signed_area(ring))
        throw(ArgumentError("$what collapses: the offset is larger than the shape allows"))
    end
    return shifted
end

"""
The area between two non crossing closed loops as a `PolyArea`, the larger
loop being the outer ring.
"""
function band_between(loop_a::Ring, loop_b::Ring, what)
    check_simple([loop_a, loop_b], what)
    outer, inner = abs(signed_area(loop_a)) >= abs(signed_area(loop_b)) ?
                   (loop_a, loop_b) : (loop_b, loop_a)
    return make_polyarea(outer, [inner])
end

"""
Normal distance range `(low, high)` covered by a wall of `thickness` drawn on
`side`, measured positive towards `positive_side`, then moved by `offset`.
"""
function normal_range(side::Symbol, thickness, offset, positive_side, negative_side)
    (isfinite(thickness) && thickness > 0) ||
        throw(ArgumentError("thickness must be finite and positive, got $thickness"))
    isfinite(offset) || throw(ArgumentError("offset must be finite, got $offset"))
    t = Float64(thickness)
    low, high = side === positive_side ? (0.0, t) :
                side === negative_side ? (-t, 0.0) :
                side === :center ? (-t / 2, t / 2) :
                throw(ArgumentError("side must be :$positive_side, :$negative_side " *
                                    "or :center, got $(repr(side))"))
    return low + offset, high + offset
end

check_miter_limit(miter_limit) = miter_limit >= 1 ||
    throw(ArgumentError("miter_limit must be at least 1, got $miter_limit"))

#  Filled shapes

as_ring(shape::PolyArea) = first(shape_rings(shape))
as_ring(points) = clean_points(points; closed = true)

"""
    polygon(vertices; holes = ())

Arbitrary simple polygon through `vertices`, in either orientation; a repeated
closing vertex is ignored. `holes` are vertex lists or `PolyArea`s (their
outer ring is used) lying strictly inside. When `vertices` is a `PolyArea` its
own holes are kept and `holes` are added to them.

Throws an `ArgumentError` for fewer than three vertices, zero area, crossing
edges or holes outside the polygon.

```julia
water = polygon([(0, 0), (2, 0), (2, 1), (0, 1)]; holes = [circle((1, 0.5), 0.2)])
```
"""
function polygon(outline_points; holes = ())
    outer, existing = if outline_points isa PolyArea
        all_rings = shape_rings(outline_points)
        first(all_rings), all_rings[2:end]
    else
        as_ring(outline_points), Ring[]
    end
    inner = vcat(existing, Ring[as_ring(h) for h in holes])
    all_rings = vcat([outer], inner)
    check_simple(all_rings, "the polygon")
    for (k, hole) in enumerate(inner)
        point_in_ring(hole[1], outer) ||
            throw(ArgumentError("hole $k lies outside the polygon"))
        for (l, other) in enumerate(inner)
            l != k && point_in_ring(hole[1], other) &&
                throw(ArgumentError("hole $k lies inside hole $l"))
        end
    end
    return make_polyarea(outer, inner)
end

"""
    triangle(a, b, c)

Filled triangle with corners `a`, `b` and `c`, in any order.
"""
triangle(a, b, c) = polygon((a, b, c))

check_length(name, value) = (isfinite(value) && value > 0) ||
    throw(ArgumentError("$name must be finite and positive, got $value"))

"""
    rectangle(corner, width, height; angle = 0, centered = false)

Filled `width × height` rectangle whose lower left corner is `corner`, or whose
centre is `corner` with `centered = true`. The rectangle is turned
counter clockwise by `angle` (radians) about that point.
"""
function rectangle(corner, width, height; angle::Real = 0, centered::Bool = false)
    check_length("width", width)
    check_length("height", height)
    anchor = as_vec2(corner)
    lower_left = centered ? anchor - Vec2(width, height) / 2 : anchor
    corners = [lower_left, lower_left + Vec2(width, 0), lower_left + Vec2(width, height),
               lower_left + Vec2(0, height)]
    return polygon(rotate_points(corners, angle, anchor))
end

"""
    square(corner, side; angle = 0, centered = false)

Filled square of edge `side`; see `rectangle` for the placement keywords.
"""
square(corner, side; kwargs...) = rectangle(corner, side, side; kwargs...)

"""
    regular_polygon(center, radius, sides; angle = 0)

Filled regular polygon with `sides` corners on the circle of `radius` around
`center`, the first at `angle` (radians) from the `x` axis.
"""
function regular_polygon(center, radius, sides::Integer; angle::Real = 0)
    sides >= 3 ||
        throw(ArgumentError("a regular polygon needs at least 3 sides, got $sides"))
    return polygon(arc_points(as_vec2(center), radius, angle, 2π, sides)[1:sides])
end

"""
    circle(center, radius; segments = 128)

Filled circle drawn as a regular polygon of `segments` edges with its vertices
on the circle. The first vertex lies on the `+x` axis, so with `segments`
divisible by 4 the four extreme points are exact. The polygon lies inside the
true circle by at most `radius * (1 - cos(π / segments))` (`3e-4 radius` for the
default), so raise `segments` when lattice points on the circle must be kept.
"""
circle(center, radius; segments::Integer = 128) = regular_polygon(center, radius, segments)

"""
    arc(center, radius, start_angle, stop_angle; segments)

Points along a circular arc from `start_angle` to `stop_angle` (radians,
counter clockwise when `stop_angle > start_angle`), both ends included. The
default `segments` matches `circle`'s 128 per full turn. The points are
returned as tuples to build paths for `polyline` or outlines for `polygon`:

```julia
baffle = polyline(arc((1, 0), 0.5, 0, π); thickness = 0.04)
dome   = polygon(arc((1, 0), 0.5, 0, π))
```
"""
function arc(center, radius, start_angle::Real, stop_angle::Real;
             segments::Integer = max(1, ceil(Int, 64 * abs(stop_angle - start_angle) / π)))
    sweep = stop_angle - start_angle
    (isfinite(sweep) && 0 < abs(sweep) <= 2π + eps(2π)) ||
        throw(ArgumentError("the arc must sweep a non zero angle of at most 2π"))
    segments >= 1 || throw(ArgumentError("an arc needs at least one segment"))
    return as_tuple.(arc_points(as_vec2(center), radius, start_angle, sweep, segments))
end

function arc_points(center::Vec2, radius, start_angle, sweep, segments)
    check_length("radius", radius)
    return map(0:segments) do k
        # `sincospi` keeps multiples of π/2 exact (cos(π/2) is not 0 in Float64).
        s, c = sincospi(start_angle / π + (sweep / π) * k / segments)
        center + radius * Vec2(c, s)
    end
end

#  Walls with a thickness

"""
    polyline(points; thickness, side = :center, offset = 0, closed = false,
             miter_limit = 4)

Wall of `thickness` along the path through `points`, as a `PolyArea`.

`side` places the wall relative to the path, looking along the drawing
direction: `:left`, `:right` or `:center`. `offset` then moves the wall by that
distance along the left normal (negative: to the right), leaving a gap between
the path and the wall. Joints are mitred; joints whose miter would reach more
than `miter_limit` times the offset distance are bevelled. Open paths end
square to their first and last edges. With `closed = true` the path returns to
its first point and the wall is a ring.

```julia
# Open tank whose inner faces are the path: the walls grow outwards (right).
tank = polyline([(0, 1), (0, 0), (2, 0), (2, 1)]; thickness = 0.06, side = :right)
```
"""
function polyline(points; thickness::Real, side::Symbol = :center, offset::Real = 0,
                  closed::Bool = false, miter_limit::Real = 4)
    check_miter_limit(miter_limit)
    path = clean_points(points; closed)
    length(path) >= (closed ? 3 : 2) ||
        throw(ArgumentError("a $(closed ? "closed" : "open") path needs at least " *
                            "$(closed ? 3 : 2) distinct points"))
    low, high = normal_range(side, thickness, offset, :left, :right)
    if closed
        check_simple([path], "the closed path")
        loops = (offset_ring(path, low, miter_limit, "the wall"),
                 offset_ring(path, high, miter_limit, "the wall"))
        return band_between(loops..., "the wall")
    end
    right = offset_path(path, low; closed = false, miter_limit)
    left  = offset_path(path, high; closed = false, miter_limit)
    band  = vcat(right, reverse(left))
    check_simple([band], "the wall")
    return make_polyarea(band)
end

"""
    line(a, b; thickness, side = :center, offset = 0)

Straight wall of `thickness` from `a` to `b`; `side` (`:left`, `:right` or
`:center`, looking from `a` to `b`) and `offset` work as for `polyline`.
"""
line(a, b; kwargs...) = polyline((a, b); kwargs...)

"""
    outline(shape; thickness, side = :outward, offset = 0, miter_limit = 4)

Wall of `thickness` along the outline of a filled `shape` (a `PolyArea`, a
`Multi` of them or a vertex list).

`side = :outward` (default) builds the wall outside the shape, so the shape
itself stays free, e.g. for the fluid inside a tank; `:inward` builds it inside
the shape and `:center` straddles the outline. `offset` moves the wall away
from the shape (negative: into it). Every ring of the shape gets a wall; for a
hole, "outward" points into the hole. Returns a `PolyArea`, or a `Multi` when
the shape has several rings.

```julia
interior = rectangle((0, 0), 2, 1)
tank     = outline(interior; thickness = 0.04)                 # closed tank
pipe     = outline(circle((1, 0.5), 0.2); thickness = 0.02, side = :inward)
```
"""
function outline(shape::PolyArea; thickness::Real, side::Symbol = :outward,
                 offset::Real = 0, miter_limit::Real = 4)
    check_miter_limit(miter_limit)
    low, high = normal_range(side, thickness, offset, :outward, :inward)
    # The left normal of every normalized ring points into the shape, so
    # outward distances are negated.
    walls = map(normalized_rings(shape)) do ring
        loops = (offset_ring(ring, -low, miter_limit, "the wall"),
                 offset_ring(ring, -high, miter_limit, "the wall"))
        band_between(loops..., "the wall")
    end
    return length(walls) == 1 ? only(walls) : Multi(walls)
end
outline(shape::Multi; kwargs...) =
    Multi(reduce(vcat, collect_polygons(outline(p; kwargs...)) for p in parent(shape)))
outline(points; kwargs...) = outline(polygon(points); kwargs...)

collect_polygons(shape::PolyArea) = [shape]
collect_polygons(shape::Multi)    = collect(parent(shape))

"""
    offset_polygon(shape, distance; miter_limit = 4)

`shape` grown by `distance` along the outward normal of every edge (shrunk for
`distance < 0`), with mitred corners. Holes shrink as the shape grows. Throws an
`ArgumentError` when the shape would collapse or its rings would cross.
"""
function offset_polygon(shape::PolyArea, distance::Real; miter_limit::Real = 4)
    check_miter_limit(miter_limit)
    isfinite(distance) || throw(ArgumentError("distance must be finite, got $distance"))
    shifted = [offset_ring(ring, -distance, miter_limit, "the offset polygon")
               for ring in normalized_rings(shape)]
    check_simple(shifted, "the offset polygon")
    return make_polyarea(shifted[1], shifted[2:end])
end
offset_polygon(shape::Multi, distance::Real; kwargs...) =
    Multi([offset_polygon(p, distance; kwargs...) for p in parent(shape)])
offset_polygon(points, distance::Real; kwargs...) =
    offset_polygon(polygon(points), distance; kwargs...)

#  Transformations

function scale_factors_2d(factor::Real)
    s = Float64(factor)
    (isfinite(s) && s > 0) || throw(ArgumentError("scale factor must be finite and positive, got $factor"))
    return Vec2(s, s)
end
function scale_factors_2d(factor)
    length(factor) == 2 || throw(ArgumentError("expected a scalar or 2D scale factor, got $(repr(factor))"))
    s = Vec2(Float64(factor[1]), Float64(factor[2]))
    all(x -> isfinite(x) && x > 0, s) ||
        throw(ArgumentError("scale factors must be finite and positive, got $(repr(factor))"))
    return s
end

function scale_factors_3d(factor::Real)
    s = Float64(factor)
    (isfinite(s) && s > 0) || throw(ArgumentError("scale factor must be finite and positive, got $factor"))
    return Vec3(s, s, s)
end
function scale_factors_3d(factor)
    length(factor) == 3 || throw(ArgumentError("expected a scalar or 3D scale factor, got $(repr(factor))"))
    s = Vec3(Float64(factor[1]), Float64(factor[2]), Float64(factor[3]))
    all(x -> isfinite(x) && x > 0, s) ||
        throw(ArgumentError("scale factors must be finite and positive, got $(repr(factor))"))
    return s
end

function scale_points(points, factors::Vec2, origin::Vec2)
    return [origin + Vec2(factors[1] * (p[1] - origin[1]), factors[2] * (p[2] - origin[2]))
            for p in points]
end

function scale_points_3d(points, factors::Vec3, origin::Vec3)
    return [origin + Vec3(factors[1] * (p[1] - origin[1]),
                          factors[2] * (p[2] - origin[2]),
                          factors[3] * (p[3] - origin[3]))
            for p in points]
end

function rotate_points(points, angle, origin::Vec2)
    isfinite(angle) || throw(ArgumentError("rotation angle must be finite, got $angle"))
    s, c = sincospi(angle / π)                   # exact for quarter turns
    return [origin + Vec2(c * d[1] - s * d[2], s * d[1] + c * d[2])
            for d in (p - origin for p in points)]
end

function rotate_points_3d(points, angle::Real, origin::Vec3, axis::Vec3)
    isfinite(angle) || throw(ArgumentError("rotation angle must be finite, got $angle"))
    anorm = norm(axis)
    anorm > 0 || throw(ArgumentError("the rotation axis must be non zero"))
    k = axis / anorm
    s, c = sincospi(angle / π)                   # exact for quarter turns
    omc = 1.0 - c
    return [begin
        d = p - origin
        origin + c * d + s * cross(k, d) + omc * dot(k, d) * k
    end for p in points]
end

function reflect_points(points, origin::Vec2, direction::Vec2)
    u = unit(direction)
    return [origin + 2 * dot(p - origin, u) * u - (p - origin) for p in points]
end

function map_shape(f, shape::PolyArea)
    mapped = map(f, shape_rings(shape))
    return make_polyarea(mapped[1], mapped[2:end])
end
map_shape(f, shape::Multi)    = Multi([map_shape(f, p) for p in parent(shape)])
map_shape(f, points)          = as_tuple.(f(Vec2[as_vec2(p) for p in points]))

"""
    translate(shape, displacement)

`shape` (a `PolyArea`, `Multi`, vertex list, `ExtrudedPolygon`,
`PolygonSurface` or `TriangleSurface`) moved by `displacement`; give three
components to also move a prism along `z`.
"""
function translate(shape, displacement)
    d = as_vec2(displacement)
    return map_shape(points -> [p + d for p in points], shape)
end

"""
    rotate(shape, angle; origin = (0, 0))
    rotate(shape, angle; origin = (0, 0, 0), axis = (0, 0, 1))

`shape` turned counter clockwise by `angle` (radians) about `origin`. Prisms
turn about the vertical axis through `origin` (2D or 3D). 3D surfaces
(`PolygonSurface`, `TriangleSurface`) turn about `axis` through 3D `origin`.
"""
rotate(shape, angle::Real; origin = (0.0, 0.0)) =
    map_shape(points -> rotate_points(points, angle, as_vec2(origin)), shape)

"""
    scale(shape, factor; origin = (0, 0))
    scale(shape, factor; origin = (0, 0, 0))

`shape` scaled about `origin` by a positive scalar `factor` or per-axis factors
`(sx, sy)` (2D) / `(sx, sy, sz)` (3D). For `ExtrudedPolygon`, a scalar scales
all three axes, a 2-tuple scales the base only, and a 3-tuple scales all three
axes independently.
"""
scale(shape, factor; origin = (0.0, 0.0)) =
    map_shape(points -> scale_points(points, scale_factors_2d(factor), as_vec2(origin)), shape)

"""
    mirror(shape; origin = (0, 0), direction = (0, 1))

`shape` reflected across the line through `origin` along `direction`; the
default mirrors `x → -x`. Orientation is restored, so the result is valid.
"""
function mirror(shape; origin = (0.0, 0.0), direction = (0.0, 1.0))
    u = as_vec2(direction)
    norm(u) > 0 || throw(ArgumentError("the mirror direction must be non zero"))
    return map_shape(points -> reflect_points(points, as_vec2(origin), u), shape)
end

#  Layers parallel to an outline (conforming particle sampling)

"""
    level_ring(ring, depth, max_sagitta)

The exact offset of the closed `ring` by `depth` along its left normal: corners
turning towards the offset side are mitred (their offset is a corner as well),
the others get a circular join of radius `depth` around the vertex, drawn with
chords at most `max_sagitta` from the arc. Nothing is checked: where the
offset has collapsed through the shape the result is garbage, which the caller
removes by keeping only points at the right distance from the outline.
"""
function level_ring(ring::Ring, depth::Real, max_sagitta::Real)
    iszero(depth) && return copy(ring)
    n = length(ring)
    directions = [unit(ring[mod1(i + 1, n)] - ring[i]) for i in 1:n]
    max_step = 2 * acos(clamp(1 - max_sagitta / abs(depth), -1.0, 1.0))
    points = Vec2[]
    for i in 1:n
        u1, u2 = directions[mod1(i - 1, n)], directions[i]
        n1, n2 = left_normal(u1), left_normal(u2)
        turn = atan(cross2(u1, u2), dot(u1, u2))
        if depth * turn >= 0
            denominator = 1 + dot(n1, n2)
            denominator > 1e-12 && push!(points, ring[i] + depth * (n1 + n2) / denominator)
        else
            steps = ceil(Int, abs(turn) / max_step)
            for k in 0:steps
                s, c = sincos(turn * k / steps)
                push!(points, ring[i] + depth * Vec2(c * n1[1] - s * n1[2],
                                                     s * n1[1] + c * n1[2]))
            end
        end
    end
    return points
end

"""
    shapes_signed_distance(shapes, x)

Distance from the point `x` to the outline of the union of `shapes`, each the
rings of one polygon, positive inside and negative outside. Where polygons
overlap it is the depth inside the deepest one.
"""
shapes_signed_distance(shapes, x) = maximum(rings -> rings_signed_distance(rings, x), shapes)

function rings_signed_distance(rings, x)
    distance, inside = Inf, false
    for ring in rings, i in eachindex(ring)
        a, b = ring[i], ring[mod1(i + 1, length(ring))]
        edge = b - a
        squared = dot(edge, edge)
        t = squared > 0 ? clamp(dot(x - a, edge) / squared, 0.0, 1.0) : 0.0
        distance = min(distance, norm(x - (a + t * edge)))
        if (a[2] > x[2]) != (b[2] > x[2]) && x[1] < a[1] + (x[2] - a[2]) * edge[1] / edge[2]
            inside = !inside
        end
    end
    return inside ? distance : -distance
end

"""
    layer_points(shapes, depth, spacing, corner_angle)

Points about `spacing` apart on the curve at `depth` inside the union of
`shapes` (each the rings of one polygon), i.e. on the level set
`shapes_signed_distance == depth`. Every corner where the curve turns by more
than `corner_angle`, and both ends of a piece cut short where the offset
collapses, get a point; the stretches between them are split evenly. Points
may repeat where pieces meet.
"""
function layer_points(shapes::Vector{Vector{Ring}}, depth::Real, spacing::Real,
                      corner_angle::Real)
    on_layer(x) = abs(shapes_signed_distance(shapes, x) - depth) <= 1e-3 * spacing
    samples = Vec2[]
    for rings in shapes, ring in rings
        offset = clean_points(level_ring(ring, depth, 1e-4 * spacing); closed = true)
        for (path, closed) in level_pieces(offset, on_layer, spacing / 8, corner_angle)
            append!(samples, spaced_points(path, spacing; closed))
        end
    end
    return samples
end

function turn_angle(ring::Ring, i)
    n = length(ring)
    u1 = ring[i] - ring[mod1(i - 1, n)]
    u2 = ring[mod1(i + 1, n)] - ring[i]
    return atan(cross2(u1, u2), dot(u1, u2))
end

"""
    level_pieces(ring, on_layer, step, corner_angle)

The parts of the closed offset `ring` lying on the layer, as `(path, closed)`
pairs split at corners. The ring is walked in steps of at most `step` and the
ends of every part are located by bisection, so a part that collapsed through
the shape is cut off cleanly instead of being folded back over the layer.
"""
function level_pieces(ring::Ring, on_layer, step, corner_angle)
    n = length(ring)
    n <= 1 && return [(ring, false) for _ in 1:count(on_layer, ring)]
    corner = [abs(turn_angle(ring, i)) > corner_angle for i in 1:n]
    dense, dense_corner = Vec2[], Bool[]
    for i in 1:n
        a, b = ring[i], ring[mod1(i + 1, n)]
        m = max(1, ceil(Int, norm(b - a) / step))
        for k in 0:(m - 1)
            push!(dense, a + (k / m) * (b - a))
            push!(dense_corner, k == 0 && corner[i])
        end
    end
    valid = map(on_layer, dense)
    N = length(dense)
    pieces = Tuple{Ring, Bool}[]
    if all(valid)
        corners = findall(dense_corner)
        isempty(corners) && return [(dense, true)]
        for (k, c) in enumerate(corners)
            stop = k == length(corners) ? first(corners) + N : corners[k + 1]
            push!(pieces, ([dense[mod1(j, N)] for j in c:stop], false))
        end
        return pieces
    end
    # Walk once round from an invalid point, so every part has two ends.
    start = findfirst(!, valid)
    current = Vec2[]
    for s in 1:N
        j, previous = mod1(start + s, N), mod1(start + s - 1, N)
        if valid[j]
            isempty(current) && push!(current, layer_end(dense[previous], dense[j], on_layer))
            push!(current, dense[j])
            if dense_corner[j]
                push!(pieces, (current, false))
                current = Vec2[dense[j]]
            end
        elseif !isempty(current)
            push!(current, layer_end(dense[j], dense[previous], on_layer))
            push!(pieces, (current, false))
            current = Vec2[]
        end
    end
    return pieces
end

"""Point where the layer ends on the straight step from `outside` to `inside`."""
function layer_end(outside, inside, on_layer)
    for _ in 1:30
        middle = (outside + inside) / 2
        on_layer(middle) ? (inside = middle) : (outside = middle)
    end
    return inside
end

"""
    spaced_points(path, spacing; closed)

Points splitting the polyline `path` into `round(length / spacing)` (at least
one) equal parts, both ends included. With `closed = true` the path returns to
its first point, which is not repeated.
"""
function spaced_points(path::Ring, spacing; closed::Bool)
    loop = closed ? vcat(path, [path[1]]) : path
    lengths = [norm(loop[i + 1] - loop[i]) for i in 1:(length(loop) - 1)]
    total = sum(lengths; init = 0.0)
    total > 0 || return path[1:1]
    parts = max(1, round(Int, total / spacing))
    samples = Vec2[]
    edge, walked = 1, 0.0
    for k in 0:(closed ? parts - 1 : parts)
        target = total * k / parts
        while edge < length(lengths) && walked + lengths[edge] < target
            walked += lengths[edge]
            edge += 1
        end
        fraction = lengths[edge] > 0 ? clamp((target - walked) / lengths[edge], 0, 1) : 0.0
        push!(samples, loop[edge] + fraction * (loop[edge + 1] - loop[edge]))
    end
    return samples
end

#  Prisms

"""
    ExtrudedPolygon(base, bottom, top)

The 2D `base` (a `PolyArea` or `Multi`) extruded along `z` from `bottom` to
`top`; build it with `prism`. `ParticleRegion` and `sample_particles` fill it
on a 3D lattice and `SavePolygonVTKHDF` writes its surface.
"""
struct ExtrudedPolygon{G}
    base::G
    bottom::Float64
    top::Float64
end

"""
    prism(base, bottom, top)

3D prism with cross section `base` (a `PolyArea`, `Multi` or vertex list)
between the heights `bottom` and `top`. A rectangle gives a box, a circle a
cylinder and an `outline` a wall. Combine prisms in a tuple or vector to fill
them as one `ParticleRegion`:

```julia
interior = rectangle((0, 0), 1.0, 0.5)
tank = (prism(outline(interior; thickness = 0.04), -0.04, 0.6),      # walls
        prism(offset_polygon(interior, 0.04), -0.04, 0.0))           # floor
```
"""
function prism(base::Union{PolyArea, Multi}, bottom::Real, top::Real)
    embeddim(base) == 2 || throw(ArgumentError("the prism base must be 2D"))
    (isfinite(bottom) && isfinite(top) && bottom < top) ||
        throw(ArgumentError("prism heights must be finite with bottom < top, " *
                            "got $bottom and $top"))
    return ExtrudedPolygon(base, Float64(bottom), Float64(top))
end
prism(points, bottom::Real, top::Real) = prism(polygon(points), bottom, top)

function translate(shape::ExtrudedPolygon, displacement)
    length(displacement) in (2, 3) ||
        throw(ArgumentError("a prism moves by a 2D or 3D displacement"))
    dz = length(displacement) == 3 ? Float64(displacement[3]) : 0.0
    base = translate(shape.base, (displacement[1], displacement[2]))
    return prism(base, shape.bottom + dz, shape.top + dz)
end

function rotate(shape::ExtrudedPolygon, angle::Real; origin = (0.0, 0.0))
    length(origin) in (2, 3) ||
        throw(ArgumentError("a prism rotates about a 2D or 3D origin"))
    o2 = as_vec2((origin[1], origin[2]))
    return prism(rotate(shape.base, angle; origin = o2), shape.bottom, shape.top)
end

function scale(shape::ExtrudedPolygon, factor; origin = (0.0, 0.0, 0.0))
    length(origin) in (2, 3) ||
        throw(ArgumentError("a prism scales about a 2D or 3D origin"))
    o2 = as_vec2((origin[1], origin[2]))
    oz = length(origin) == 3 ? Float64(origin[3]) : 0.0
    isfinite(oz) || throw(ArgumentError("origin coordinates must be finite, got $(repr(origin))"))
    if factor isa Real
        s = scale_factors_3d(factor)
        return prism(scale(shape.base, (s[1], s[2]); origin = o2),
                     oz + s[3] * (shape.bottom - oz),
                     oz + s[3] * (shape.top - oz))
    elseif length(factor) == 2
        s = scale_factors_2d(factor)
        return prism(scale(shape.base, s; origin = o2), shape.bottom, shape.top)
    elseif length(factor) == 3
        s = scale_factors_3d(factor)
        return prism(scale(shape.base, (s[1], s[2]); origin = o2),
                     oz + s[3] * (shape.bottom - oz),
                     oz + s[3] * (shape.top - oz))
    else
        throw(ArgumentError("expected a scalar, 2D or 3D scale factor, got $(repr(factor))"))
    end
end

map_shape(f, shape::ExtrudedPolygon) =
    prism(map_shape(f, shape.base), shape.bottom, shape.top)

end # module PolygonDrawing
