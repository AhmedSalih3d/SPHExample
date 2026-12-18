using SPHExampleGPU: SVector
using SPHExampleGPU.ProduceHDFVTK.HDF5: h5open

function square_drag_history(path, c64, k64, viscosity, marker, body_size, dx, use_isph, boundary_mode;
        square_offsets = nothing)
    mirror = !use_isph && SPHExampleGPU.SimulationMetaDataConfiguration.mirror_wall_viscosity(boundary_mode())
    return h5open(path, "r") do file
        root = haskey(file, "VTKHDF/Particles") ? file["VTKHDF/Particles"] : file["VTKHDF"]
        times = read(root["Steps/Values"])
        offsets = read(root["Steps/PointOffsets"])
        counts = read(root["NumberOfPoints"])
        points = root["Points"]
        data = root["PointData"]
        velocity, density = data["Velocity"], data["Density"]
        pressure = haskey(data, "Pressure") ? data["Pressure"] : nothing
        types, markers = data["Type"], data["GroupMarker"]
        map(eachindex(times)) do frame
            cols = offsets[frame] + 1 : offsets[frame] + counts[frame]
            square_drag_frame(times[frame], points[:, cols], velocity[:, cols], density[cols],
                isnothing(pressure) ? nothing : pressure[cols], types[cols], markers[cols],
                c64, k64, viscosity, marker, body_size, dx, use_isph, mirror; square_offsets)
        end
    end
end

function square_ghost_offset(x, center, body_size, dx, square_offsets)
    # Float32 translation can break equal-distance ties along the diagonals.
    # Recover the cell identity, leaving the measured particle position untouched.
    index = round.(Int, (x - center + body_size / 2) / dx .+ 0.5)
    if square_offsets !== nothing
        return SVector{2, Float64}(square_offsets[index[1], index[2]])
    end
    # Archived frames have no offset table. Count wall distances in half cells.
    cells = round.(Int, body_size / dx)
    steps = (2 * index .- 1) - cells
    gaps = cells - abs.(steps)
    offset = SVector{2, Float32}(ntuple(d -> gaps[d] == minimum(gaps) ?
        (steps[d] >= 0 ? 1 : -1) * gaps[d] * dx : 0.0, 2))
    return SVector{2, Float64}(offset)
end

function square_drag_frame(time, pos, vel, rho, prs, types, markers,
        c64, k64, viscosity, marker, body_size, dx, use_isph, mirror_tangent; square_offsets = nothing)
    point(a, i) = SVector{2, Float64}(a[1, i], a[2, i])
    cell(x) = (floor(Int, x[1] / k64.H), floor(Int, x[2] / k64.H))
    body = findall(i -> markers[i] == marker && types[i] == Int(Moving), eachindex(types))
    isempty(body) && return (; time, cd_pressure = -0.0, cd_viscous = -0.0)
    center = zero(SVector{2, Float64})
    if mirror_tangent
        for i in body
            center += point(pos, i)
        end
        center /= length(body)
    end
    bc_cur = center
    ghost_offset(x) = square_ghost_offset(x, bc_cur, body_size, dx, square_offsets)

    # Cover every 3x3 stencil, including the mirrored velocity queries.
    xmin, ymin = cell(point(pos, first(body)))
    xmax, ymax = xmin, ymin
    for i in body
        x = point(pos, i)
        ix, iy = cell(x)
        gx, gy = mirror_tangent ? cell(x + ghost_offset(x)) : (ix, iy)
        xmin, xmax = min(xmin, ix, gx), max(xmax, ix, gx)
        ymin, ymax = min(ymin, iy, gy), max(ymax, iy, gy)
    end
    xmin -= 1
    ymin -= 1
    xmax += 1
    ymax += 1
    cells = [Int[] for _ in xmin:xmax, _ in ymin:ymax]
    # Keep file order within each cell to preserve the Float64 reduction order.
    for j in eachindex(types)
        types[j] == Int(Fluid) || continue
        cx, cy = cell(point(pos, j))
        xmin <= cx <= xmax && ymin <= cy <= ymax || continue
        push!(cells[cx - xmin + 1, cy - ymin + 1], j)
    end
    pf = zero(SVector{2, Float64})
    vf = zero(pf)
    for i in body
        ix, iy = cell(point(pos, i))
        pi = prs !== nothing ? Float64(prs[i]) : EquationOfStateGamma7(Float64(rho[i]), c64.c₀, c64.ρ₀, inv(c64.ρ₀), c64.BackgroundPressure)
        v_visc_i = point(vel, i)
        if mirror_tangent
            off = ghost_offset(point(pos, i))
            off_n = sqrt(sum(abs2, off))
            if off_n > 1e-12
                gp = point(pos, i) + off
                n_hat = off / off_n
                gix, giy = cell(gp)
                # 1st-order MLS ghost velocity matching UpdatedMDBC.updated_ghost_velocity (Shepard fallback)
                A = zero(SVector(0.0, 0.0, 0.0) * SVector(0.0, 0.0, 0.0)')
                b1 = zero(SVector{2, Float64})
                b2 = zero(SVector{2, Float64})
                b3 = zero(SVector{2, Float64})
                for cy in giy-1:giy+1, cx in gix-1:gix+1
                    for j in cells[cx - xmin + 1, cy - ymin + 1]
                        xij = gp - point(pos, j)
                        d2g = sum(abs2, xij)
                        0 < d2g < k64.H² || continue
                        q = sqrt(d2g) * k64.h⁻¹
                        Vj = c64.m₀ / Float64(rho[j])
                        wg = Wᵢⱼ(k64, q) * Vj
                        gW = ∇Wᵢⱼ(k64, q, xij) * Vj
                        xji = -xij
                        A += SVector(wg, gW[1], gW[2]) * SVector(1.0, xji[1], xji[2])'
                        b1 += wg * point(vel, j)
                        b2 += gW[1] * point(vel, j)
                        b3 += gW[2] * point(vel, j)
                    end
                end
                if A[1, 1] > 0.0
                    b_vel = SVector(SVector(b1[1], b2[1], b3[1]), SVector(b1[2], b2[2], b3[2]))
                    vg = SPHExampleGPU.GPUKernels.updated_ghost_velocity(A, b_vel, dx)
                    dv_rel = vg - point(vel, i)
                    dv_t = dv_rel - (dv_rel[1] * n_hat[1] + dv_rel[2] * n_hat[2]) * n_hat
                    v_visc_i = point(vel, i) - dv_t
                end
            end
        end
        for cy in iy-1:iy+1, cx in ix-1:ix+1
            for j in cells[cx - xmin + 1, cy - ymin + 1]
                sep = point(pos, i) - point(pos, j)
                d2 = sum(abs2, sep)
                0 < d2 < k64.H² || continue
                grad = ∇Wᵢⱼ(k64, sqrt(d2) * k64.h⁻¹, sep)
                pj = prs !== nothing ? Float64(prs[j]) : EquationOfStateGamma7(Float64(rho[j]), c64.c₀, c64.ρ₀, inv(c64.ρ₀), c64.BackgroundPressure)
                p_pair = use_isph ? (2.0 * pj) : (pi + pj)
                pf += -c64.m₀^2 * p_pair / (Float64(rho[i]) * Float64(rho[j])) * grad
                visc, _ = compute_viscosity(viscosity, k64, c64, nothing, sep,
                    v_visc_i - point(vel, j), grad, d2, Float64(rho[i]), Float64(rho[j]), inv(Float64(rho[i])), inv(Float64(rho[j])), 1, 2)
                vf += c64.m₀ * visc
            end
        end
    end
    scale = -2.0 / (c64.ρ₀ * body_size[1])
    return (; time, cd_pressure = scale * pf[1], cd_viscous = scale * vf[1])
end

# Return the entry point to the calling block.
square_drag_history
