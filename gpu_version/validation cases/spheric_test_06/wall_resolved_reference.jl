# Wall-resolved finite-difference reference for SPHERIC Test 06 (2D moving square).
#
# The viscous drag in the official tables is the shear about one of their grid cells away from the square, not the
# friction on it (see README.md). This solver fits its grid to the square and clusters the cells at the faces, so it
# gives the wall value. It also reports the viscous drag on boxes 17 mm (one official cell) and 25 mm outside the
# square, which reproduces the official curve.
#
# Method: incompressible Navier-Stokes on a staggered grid, second-order central differences, midpoint time stepping
# with a pressure projection in both stages. The grid near the square moves with it and the rest stretches to the
# fixed tank walls. The flow is symmetric about the centre line, so only the upper half is computed.
#
# Run (Re, wall cell [m], end time [s]); no GPU or package is needed:
#     julia -t 4 wall_resolved_reference.jl 100 0.005 7.0
using LinearAlgebra, Printf, SparseArrays

const OFFICIAL = joinpath(@__DIR__, "reference")
const RIGID = 0.7       # |x| up to which the grid moves rigidly with the square [m]
const GAPS = (0.017, 0.025)

function read_table(path)
    rows = [parse.(Float64, split(line)) for line in eachline(path) if occursin(r"^\s*[-+]?\d", line)]
    return permutedims(reduce(hcat, rows))
end

# Prescribed speed and the travel that is consistent with its linear interpolation.
const MOTION = read_table(joinpath(OFFICIAL, "Motion_Body.dat"))
const TIMES, SPEEDS = MOTION[:, 1], MOTION[:, 3]
const TRAVEL = [0.0; cumsum(diff(TIMES) .* (SPEEDS[1:end-1] .+ SPEEDS[2:end]) ./ 2)]
segment(t) = clamp(searchsortedlast(TIMES, t), 1, length(TIMES) - 1)
function speed(t)
    k = segment(t)
    w = clamp((t - TIMES[k]) / (TIMES[k+1] - TIMES[k]), 0, 1)
    return (1 - w) * SPEEDS[k] + w * SPEEDS[k+1]
end
travel(t) = (k = segment(t); TRAVEL[k] + (t - TIMES[k]) * (SPEEDS[k] + speed(t)) / 2)

"Cell widths over `len`, growing by 5 % from `first` to at most `largest`; `both` clusters at both ends."
function cell_widths(len, first, largest; both = false)
    half = both ? len / 2 : len
    w = [first]
    while sum(w) < half
        push!(w, min(largest, 1.05 * w[end]))
    end
    w .*= half / sum(w)
    return both ? [w; reverse(w)] : w
end

# Faces xf, yf, centres xc, yc and widths dx, dy, relative to the centre of the square.
# The square covers the cells i0:i1-1, 1:j1-1.
struct Grid
    xf::Vector{Float64}
    yf::Vector{Float64}
    xc::Vector{Float64}
    yc::Vector{Float64}
    dx::Vector{Float64}
    dy::Vector{Float64}
    i0::Int
    i1::Int
    j1::Int
end

function Grid(h)
    dx = [reverse(cell_widths(1.0, h, 0.0085)); cell_widths(1.0, h, 0.03; both = true);
          cell_widths(0.2, h, 0.02); cell_widths(7.8, 0.02, 0.1)]
    dy = [reverse(cell_widths(0.5, h, 0.03)); cell_widths(2.0, h, 0.08)]
    xf = -1.5 .+ cumsum([0.0; dx])
    yf = cumsum([0.0; dy])
    centre(f) = (f[1:end-1] .+ f[2:end]) ./ 2
    nearest(f, x) = argmin(abs.(f .- x))
    return Grid(xf, yf, centre(xf), centre(yf), dx, dy, nearest(xf, -0.5), nearest(xf, 0.5), nearest(yf, 0.5))
end

function bilinear(xs, ys, f, x, y)
    i = clamp(searchsortedlast(xs, x), 1, length(xs) - 1)
    j = clamp(searchsortedlast(ys, y), 1, length(ys) - 1)
    a = clamp((x - xs[i]) / (xs[i+1] - xs[i]), 0, 1)
    b = clamp((y - ys[j]) / (ys[j+1] - ys[j]), 0, 1)
    return (1 - a) * ((1 - b) * f[i, j] + b * f[i, j+1]) + a * ((1 - b) * f[i+1, j] + b * f[i+1, j+1])
end

"Viscous drag coefficient (shear and normal stress) on a box at distance `gap` outside the square."
function viscous_drag_on_box(g::Grid, u, v, ν, gap; samples = 400, e = 2e-3)
    b = 0.5 + gap
    U(x, y) = bilinear(g.xf, g.yc, u, x, y)
    V(x, y) = bilinear(g.xc, g.yf, v, x, y)
    force = 0.0
    for k in 1:samples
        s = (k - 0.5) / samples
        x, y = b * (2s - 1), b * s
        front = (U(b + e, y) - U(b - e, y)) / 2e
        back = (U(-b + e, y) - U(-b - e, y)) / 2e
        shear = (U(x, b + e) - U(x, b - e)) / 2e + (V(x + e, b) - V(x - e, b)) / 2e
        force -= 2ν * (front - back + shear) * 2b / samples      # both halves
    end
    return 2force
end

"Drag history rows (time, pressure Cd, viscous Cd at the wall, viscous Cd on each box in `GAPS`)."
function solve(re; wall_cell = 0.005, t_end = 7.0, interval = 0.01, progress = nothing)
    ν = 1 / re
    g = Grid(wall_cell)
    (; xf, yf, xc, yc, dx, dy, i0, i1, j1) = g
    nx, ny = length(dx), length(dy)
    xf0 = copy(xf)
    gap_x = fill(NaN, nx + 1)            # distance between neighbouring centres
    gap_y = [1 < j <= ny ? yc[j] - yc[j-1] : NaN for j in 1:ny+1]
    wc, wf = zeros(nx), zeros(nx + 1)    # grid velocity at centres and faces
    solid(i, j) = i0 <= i < i1 && j < j1

    function place_grid!(t)
        U = speed(t)
        left, right = xf0[1] - travel(t), xf0[end] - travel(t)     # tank walls seen from the square
        stretch(x) = x < -RIGID ? -RIGID + (x + RIGID) * (left + RIGID) / (xf0[1] + RIGID) :
            x > RIGID ? RIGID + (x - RIGID) * (right - RIGID) / (xf0[end] - RIGID) : x
        velocity(x) = x < -RIGID ? U * (x - left) / (-RIGID - left) : x > RIGID ? U * (right - x) / (right - RIGID) : U
        xf .= stretch.(xf0)
        for i in 1:nx
            dx[i] = xf[i+1] - xf[i]
            xc[i] = (xf[i] + xf[i+1]) / 2
            wc[i] = velocity(xc[i])
        end
        wf .= velocity.(xf)
        for i in 2:nx
            gap_x[i] = xc[i] - xc[i-1]
        end
    end
    place_grid!(0.0)

    # Pressure equation on the fluid cells, solved by conjugate gradients with an older factorization as preconditioner.
    id = zeros(Int, nx, ny)
    n = 0
    for j in 1:ny, i in 1:nx
        solid(i, j) || (id[i, j] = n += 1)
    end
    function pressure_matrix()
        I, J, C = Int[], Int[], Float64[]
        for j in 1:ny, i in 1:nx
            solid(i, j) && continue
            diagonal = 0.0
            for (a, b, c) in ((i - 1, j, i > 1 ? dy[j] / gap_x[i] : 0.0), (i + 1, j, i < nx ? dy[j] / gap_x[i+1] : 0.0),
                              (i, j - 1, j > 1 ? dx[i] / gap_y[j] : 0.0), (i, j + 1, j < ny ? dx[i] / gap_y[j+1] : 0.0))
                (c == 0 || solid(a, b)) && continue
                push!(I, id[i, j]); push!(J, id[a, b]); push!(C, -c)
                diagonal += c
            end
            # A closed tank fixes the pressure only up to a constant; pin it weakly in the last cell.
            push!(I, id[i, j]); push!(J, id[i, j]); push!(C, diagonal * (id[i, j] == n ? 1.001 : 1.0))
        end
        return sparse(I, J, C, n, n)
    end
    A = pressure_matrix()
    factor, factored_at = cholesky(Symmetric(A)), 0.0
    function pressure_solve(b)
        x = factor \ b
        r = b - A * x
        tolerance = 1e-11 * norm(b)
        norm(r) <= tolerance && return x
        z = factor \ r
        d = copy(z)
        rz = dot(r, z)
        for _ in 1:60
            Ad = A * d
            step = rz / dot(d, Ad)
            x .+= step .* d
            r .-= step .* Ad
            norm(r) <= tolerance && break
            z = factor \ r
            rz_new = dot(r, z)
            d .= z .+ (rz_new / rz) .* d
            rz = rz_new
        end
        return x
    end

    # Laboratory velocity: u on vertical faces, v on horizontal faces.
    u, v, p, rhs = zeros(nx + 1, ny), zeros(nx, ny + 1), zeros(nx, ny), zeros(n)
    us, vs, ru, rv = zero(u), zero(v), zero(u), zero(v)
    u_free = [1 < i <= nx && !(i0 <= i <= i1 && j < j1) for i in 1:nx+1, j in 1:ny]
    v_free = [1 < j <= ny && !(i0 <= i < i1 && j <= j1) for i in 1:nx, j in 1:ny+1]
    function no_slip!(u, v, U)
        u[i0:i1, 1:j1-1] .= U
        v[i0:i1-1, 1:j1] .= 0.0
    end

    # Convection relative to the moving grid plus diffusion. A wall between two cells mirrors the velocity.
    function rates!(u, v, U)
        Threads.@threads for j in 1:ny
            for i in 2:nx
                u_free[i, j] || continue
                on_top = j == j1 && i0 < i < i1
                below = j == 1 ? u[i, 1] : on_top ? 2U - u[i, j] : u[i, j-1]
                above = j == ny ? -u[i, j] : u[i, j+1]
                south = j == 1 ? dy[1] : on_top ? dy[j] : yc[j] - yc[j-1]
                north = j == ny ? dy[ny] : yc[j+1] - yc[j]
                ue, uw = (u[i, j] + u[i+1, j]) / 2, (u[i-1, j] + u[i, j]) / 2
                w = dx[i-1] / (dx[i-1] + dx[i])
                v_north, v_south = (1 - w) * v[i-1, j+1] + w * v[i, j+1], (1 - w) * v[i-1, j] + w * v[i, j]
                convection = ((ue - wc[i]) * ue - (uw - wc[i-1]) * uw + u[i, j] * (wc[i] - wc[i-1])) / gap_x[i] +
                    (v_north * (u[i, j] + above) - v_south * (u[i, j] + below)) / 2dy[j]
                diffusion = ((u[i+1, j] - u[i, j]) / dx[i] - (u[i, j] - u[i-1, j]) / dx[i-1]) / gap_x[i] +
                    ((above - u[i, j]) / north - (u[i, j] - below) / south) / dy[j]
                ru[i, j] = ν * diffusion - convection
            end
        end
        Threads.@threads for j in 2:ny
            for i in 1:nx
                v_free[i, j] || continue
                left_wall, right_wall = i == 1 || (i == i1 && j < j1), i == nx || (i == i0 - 1 && j < j1)
                left, right = left_wall ? -v[i, j] : v[i-1, j], right_wall ? -v[i, j] : v[i+1, j]
                west, east = left_wall ? dx[i] : xc[i] - xc[i-1], right_wall ? dx[i] : xc[i+1] - xc[i]
                v_north, v_south = (v[i, j] + v[i, j+1]) / 2, (v[i, j-1] + v[i, j]) / 2
                w = dy[j-1] / (dy[j-1] + dy[j])
                ue = (1 - w) * u[i+1, j-1] + w * u[i+1, j] - wf[i+1]
                uw = (1 - w) * u[i, j-1] + w * u[i, j] - wf[i]
                convection = (ue * (v[i, j] + right) - uw * (left + v[i, j]) + 2v[i, j] * (wf[i+1] - wf[i])) / 2dx[i] +
                    (v_north^2 - v_south^2) / gap_y[j]
                diffusion = ((right - v[i, j]) / east - (v[i, j] - left) / west) / dx[i] +
                    ((v[i, j+1] - v[i, j]) / dy[j] - (v[i, j] - v[i, j-1]) / dy[j-1]) / gap_y[j]
                rv[i, j] = ν * diffusion - convection
            end
        end
    end

    function project!(u, v, dt)
        for j in 1:ny, i in 1:nx
            solid(i, j) || (rhs[id[i, j]] = -((u[i+1, j] - u[i, j]) * dy[j] + (v[i, j+1] - v[i, j]) * dx[i]) / dt)
        end
        rhs .-= sum(rhs) / n
        q = pressure_solve(rhs)
        for j in 1:ny, i in 1:nx
            solid(i, j) || (p[i, j] = q[id[i, j]])
        end
        for j in 1:ny, i in 2:nx
            u_free[i, j] && (u[i, j] -= dt * (p[i, j] - p[i-1, j]) / gap_x[i])
        end
        for j in 2:ny, i in 1:nx
            v_free[i, j] && (v[i, j] -= dt * (p[i, j] - p[i, j-1]) / gap_y[j])
        end
    end

    function stage!(u1, v1, u0, v0, dt, t)
        u1 .= u0 .+ dt .* ru .* u_free
        v1 .= v0 .+ dt .* rv .* v_free
        place_grid!(t)
        A = pressure_matrix()
        no_slip!(u1, v1, speed(t))
        project!(u1, v1, dt)
    end

    function drag(t)
        U = speed(t)
        friction = sum(i0+1:i1-1) do i       # second-order one-sided slope at the top face
            slope = (9 * (U - u[i, j1]) - (U - u[i, j1+1])) / 3dy[j1]
            ν * slope * (dx[i-1] + dx[i]) / 2
        end
        front, back = sum(p[i1, j] * dy[j] for j in 1:j1-1), sum(p[i0-1, j] * dy[j] for j in 1:j1-1)
        return (t, 4 * (front - back), 4 * friction, (viscous_drag_on_box(g, u, v, ν, gap) for gap in GAPS)...)
    end

    rows = [ntuple(_ -> 0.0, 3 + length(GAPS))]
    for k in 1:round(Int, t_end / interval)
        start = (k - 1) * interval
        h = min(wall_cell, minimum(dx))      # cells ahead of the square shrink as it nears the end wall
        steps = ceil(Int, interval / (0.35 * min(h^2 / 2ν, h / 2)))
        dt = interval / steps
        for s in 1:steps
            t = start + (s - 1) * dt
            if travel(t) - factored_at > 0.02
                A = pressure_matrix()
                factor, factored_at = cholesky(Symmetric(A)), travel(t)
            end
            place_grid!(t)
            no_slip!(u, v, speed(t))
            rates!(u, v, speed(t))
            stage!(us, vs, u, v, dt / 2, t + dt / 2)
            rates!(us, vs, speed(t + dt / 2))
            stage!(u, v, u, v, dt, t + dt)
        end
        push!(rows, drag(k * interval))
        progress === nothing || k % 50 != 0 || progress(rows)
    end
    return rows
end

function write_history(path, rows)
    open(path, "w") do io
        println(io, "time,cd_pressure,cd_viscous,", join(("cd_viscous_$(round(Int, 1e3gap))mm" for gap in GAPS), ","))
        for row in rows
            println(io, @sprintf("%.2f", row[1]), ",", join((@sprintf("%.5f", x) for x in row[2:end]), ","))
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    re = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 100
    wall_cell = length(ARGS) >= 2 ? parse(Float64, ARGS[2]) : 0.005
    t_end = length(ARGS) >= 3 ? parse(Float64, ARGS[3]) : 7.0
    path = length(ARGS) >= 4 ? ARGS[4] : joinpath(@__DIR__, "wall_resolved", @sprintf("Re%03d.csv", re))
    mkpath(dirname(path))
    elapsed = @elapsed rows = solve(re; wall_cell, t_end, progress = rows -> write_history(path, rows))
    write_history(path, rows)
    peak = rows[argmax([row[3] for row in rows])]
    @printf("Re %d: peak viscous drag at the wall %.3f at %.2f s (%.0f s run time) -> %s\n", re, peak[3], peak[1], elapsed, path)
end
