# Usage: julia -t 1 smeared_wall_solver.jl RE CELLS_PER_SIDE DELTA_IN_CELLS velocity|acceleration [dtfactor] [t_end]
# The acceleration form lets the body velocity drift and is unreliable. Writes smear_*.txt in the current directory.
# Solver built from the description in Colicchio, Greco & Faltinsen (2006): fixed uniform staggered grid, projection,
# predictor-corrector, body as a signed distance psi, equations blended over |psi| < delta with their "modified sine".
# Not stated in the paper: how the drag is evaluated, and whether the velocity or the acceleration is blended. Both are varied.
include("wall_resolved_reference.jl")
psi(x, y) = (a = abs(x) - 0.5; b = abs(y) - 0.5; max(a, b) <= 0 ? max(a, b) : hypot(max(a, 0), max(b, 0)))
sine(s) = (1 + s + sinpi(s) / pi) / 2
function H(p, d)
    s = p / d
    s >= 1 ? 1.0 : s >= 0.3 ? sine(s) : s <= -1 ? 0.0 : clamp(sine(0.3) + (s - 0.3) * (1 + cospi(0.3)) / 2, 0, 1)
end
function smeared(re, n, d_cells, form; t_end = 2.0, dtfac = 1.0)
    h = 1 / n; nx, ny = 10n, round(Int, 2.5n); nu = 1 / re; d = d_cells * h; dt = dtfac * min(0.2h, 0.2h^2 / nu)
    xf = collect(0:nx) .* h; xc = xf[1:end-1] .+ h / 2; yf = collect(0:ny) .* h; yc = yf[1:end-1] .+ h / 2
    u = zeros(nx + 1, ny); v = zeros(nx, ny + 1); us = copy(u); vs = copy(v); ru = zero(u); rv = zero(v); hu = zero(u); hv = zero(v); p = zeros(nx, ny)
    id(i, j) = i + (j - 1) * nx
    function chi!(t); c = 1.5 + travel(t); for j in 1:ny, i in 1:nx+1; hu[i,j] = (i == 1 || i == nx+1) ? 0.0 : max(H(psi(xf[i]-c, yc[j]), d), 1e-6); end; for j in 1:ny+1, i in 1:nx; hv[i,j] = (j == 1 || j == ny+1) ? 0.0 : max(H(psi(xc[i]-c, yf[j]), d), 1e-6); end; end
    function matrix()
        I = Int[]; J = Int[]; V = Float64[]; sizehint!(I, 5nx*ny); sizehint!(J, 5nx*ny); sizehint!(V, 5nx*ny)
        for j in 1:ny, i in 1:nx
            a, b, c, e = hu[i,j], hu[i+1,j], hv[i,j], hv[i,j+1]
            push!(I, id(i,j)); push!(J, id(i,j)); push!(V, a+b+c+e+1e-9)
            i > 1 && (push!(I,id(i,j)); push!(J,id(i-1,j)); push!(V,-a)); i < nx && (push!(I,id(i,j)); push!(J,id(i+1,j)); push!(V,-b))
            j > 1 && (push!(I,id(i,j)); push!(J,id(i,j-1)); push!(V,-c)); j < ny && (push!(I,id(i,j)); push!(J,id(i,j+1)); push!(V,-e))
        end
        Symmetric(sparse(I, J, V))
    end
    chi!(0.0); F = cholesky(matrix())
    function rates!(u, v)
        for j in 1:ny, i in 2:nx
            up = j == ny ? -u[i,j] : u[i,j+1]; dn = j == 1 ? u[i,1] : u[i,j-1]; ue = (u[i,j]+u[i+1,j])/2; uw = (u[i,j]+u[i-1,j])/2; vn = (v[i-1,j+1]+v[i,j+1])/2; vs_ = (v[i-1,j]+v[i,j])/2
            ru[i,j] = -(ue^2-uw^2 + vn*(u[i,j]+up)/2 - vs_*(u[i,j]+dn)/2)/h + nu*(u[i+1,j]+u[i-1,j]+up+dn-4u[i,j])/h^2
        end
        for j in 2:ny, i in 1:nx
            r = i == nx ? -v[i,j] : v[i+1,j]; l = i == 1 ? -v[i,j] : v[i-1,j]; vn = (v[i,j]+v[i,j+1])/2; vs_ = (v[i,j]+v[i,j-1])/2; ue = (u[i+1,j]+u[i+1,j-1])/2; uw = (u[i,j]+u[i,j-1])/2
            rv[i,j] = -(vn^2-vs_^2 + ue*(v[i,j]+r)/2 - uw*(v[i,j]+l)/2)/h + nu*(r+l+v[i,j+1]+v[i,j-1]-4v[i,j])/h^2
        end
    end
    function stage!(a, b, u0, v0, t0, dt)
        chi!(t0 + dt); U0, U1 = speed(t0), speed(t0 + dt)
        for j in 1:ny, i in 2:nx; w = hu[i,j]; a[i,j] = form == :velocity ? w*(u0[i,j]+dt*ru[i,j]) + (1-w)*U1 : w <= 1e-6 ? U1 : u0[i,j] + w*dt*ru[i,j] + (1-w)*(U1-U0); end
        for j in 2:ny, i in 1:nx; w = hv[i,j]; b[i,j] = form == :velocity ? w*(v0[i,j]+dt*rv[i,j]) : w <= 1e-6 ? 0.0 : v0[i,j] + w*dt*rv[i,j]; end
        rhs = [-(a[i+1,j]-a[i,j]+b[i,j+1]-b[i,j])*h/dt for i in 1:nx, j in 1:ny]; rhs .-= sum(rhs)/length(rhs)
        cholesky!(F, matrix()); p .= reshape(F \ vec(rhs), nx, ny)
        for j in 1:ny, i in 2:nx; a[i,j] -= dt*hu[i,j]*(p[i,j]-p[i-1,j])/h; end; for j in 2:ny, i in 1:nx; b[i,j] -= dt*hv[i,j]*(p[i,j]-p[i,j-1])/h; end
    end
    gaps = (0.0, 0.5h, h, 1.5h); rows = Vector{Float64}[]; t = 0.0; k = 0
    while t < t_end - 1e-9
        rates!(u, v); stage!(us, vs, u, v, t, dt/2); rates!(us, vs); un = copy(u); vn = copy(v); stage!(u, v, un, vn, t, dt); t += dt; k += 1
        k % 4 == 0 || continue
        c = 1.5 + travel(t); g = Grid(xf .- c, yf, xc .- c, yc, fill(h,nx), fill(h,ny), 1, 1, 1)
        pd(gap) = (b = 0.5+gap; 4b*sum(bilinear(g.xc,g.yc,p,b,b*(q-0.5)/200)-bilinear(g.xc,g.yc,p,-b,b*(q-0.5)/200) for q in 1:200)/200)
        push!(rows, [t; [viscous_drag_on_box(g, u, v, nu, q; e = h/2) for q in gaps]; [pd(q) for q in (0.5h, h)]])
    end
    permutedims(reduce(hcat, rows))
end
re, n, d, form, fac = parse(Int,ARGS[1]), parse(Int,ARGS[2]), parse(Float64,ARGS[3]), Symbol(ARGS[4]), parse(Float64,get(ARGS,5,"1")); A = smeared(re, n, d, form; dtfac = fac, t_end = parse(Float64,get(ARGS,6,"2.0")))
open("smear_$(join(ARGS,'_')).txt","w") do io; for r in eachrow(A); println(io, join(r,' ')); end; end
at(t,c) = (i = argmin(abs.(A[:,1].-t)); A[i,c]); println(join(ARGS,' '), " | viscous peak at 0, .5, 1, 1.5 cells: ", join(round.([maximum(A[:,c]) for c in 2:5];digits=3),' '), " | at 1.0 s: ", join(round.([at(1.0,c) for c in 2:5];digits=3),' '), " | at 2.0 s: ", join(round.([at(2.0,c) for c in 2:5];digits=3),' '), " | pressure peak ", round(maximum(A[:,7]);digits=2), " , 2 s ", round(at(2.0,7);digits=2))
