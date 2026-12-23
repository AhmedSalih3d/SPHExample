using SPHExampleGPU: SVector
using SPHExampleGPU.ProduceHDFVTK.HDF5: h5open

function square_drag_history(path, c64, k64, viscosity, marker, body_size, dx, use_isph, boundary_mode;
        square_offsets = nothing, conservative_viscosity = 0.0, salih_consistent_operators = false)
    salih = !use_isph && boundary_mode === SPHExampleGPU.SalihBC
    mirror = SPHExampleGPU.SimulationMetaDataConfiguration.mirror_wall_viscosity(boundary_mode())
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
                c64, k64, viscosity, marker, body_size, dx, use_isph, mirror;
                square_offsets, salih_bc = salih, conservative_viscosity, salih_consistent_operators)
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
        c64, k64, viscosity, marker, body_size, dx, use_isph, mirror_tangent;
        square_offsets = nothing, salih_bc = false, conservative_viscosity = 0.0, salih_consistent_operators = false,
        surface_offset = nothing, lift = false)
    consistent_stress = salih_bc && salih_consistent_operators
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
    ghost_offset(x) = surface_offset === nothing ? square_ghost_offset(x, bc_cur, body_size, dx, square_offsets) : surface_offset(x)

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
    alpha_v = Float64(conservative_viscosity)
    list_walls = salih_bc || (use_isph && mirror_tangent) || alpha_v > 0.0
    pad = list_walls ? 2 : 1
    xmin -= pad
    ymin -= pad
    xmax += pad
    ymax += pad
    cells = [Int[] for _ in xmin:xmax, _ in ymin:ymax]
    all_cells = list_walls ? [Int[] for _ in xmin:xmax, _ in ymin:ymax] : nothing
    # Keep file order within each cell to preserve the Float64 reduction order.
    for j in eachindex(types)
        cx, cy = cell(point(pos, j))
        xmin <= cx <= xmax && ymin <= cy <= ymax || continue
        if all_cells !== nothing
            push!(all_cells[cx - xmin + 1, cy - ymin + 1], j)
        end
        types[j] == Int(Fluid) || continue
        push!(cells[cx - xmin + 1, cy - ymin + 1], j)
    end
    # Laminar SalihBC friction acts along the wall as each fluid particle sees it (`fluid_wall_normals`).
    fluid_normals = Dict{Int, SVector{2, Float64}}()
    fluid_normal(j) = get!(fluid_normals, j) do
        xj = point(pos, j)
        jx, jy = cell(xj)
        offset = zero(xj)
        for cy in jy-1:jy+1, cx in jx-1:jx+1, q in all_cells[cx - xmin + 1, cy - ymin + 1]
            types[q] == Int(Fluid) && continue
            x = xj - point(pos, q)
            d2 = sum(abs2, x)
            d2 < k64.H² && (offset += Wᵢⱼ(k64, sqrt(d2) * k64.h⁻¹) * x)
        end
        size = sqrt(sum(abs2, offset))
        size > 0.0 ? offset / size : offset
    end
    along_wall(dv, j) = (n = fluid_normal(j); dv - sum(dv .* n) * n)
    tau_all = nothing
    if alpha_v > 0.0
        nu0 = hasproperty(viscosity, :ν₀) ? Float64(viscosity.ν₀) : 0.0
        # Reconstruct SalihBC wall velocities for the stress assembly.
        wall_vvisc = Dict{Int, SVector{2, Float64}}()
        for bi in body
            xi_b = point(pos, bi); vi_b = point(vel, bi)
            vv_b = vi_b
            if salih_bc
                ibx, iby = cell(xi_b)
                ws_b = 0.0; vn_b = zero(SVector{2, Float64}); rn_b = zero(SVector{2, Float64}); dm_b = k64.H
                for cy in (iby - 1):(iby + 1), cx in (ibx - 1):(ibx + 1)
                    for fj in cells[cx - xmin + 1, cy - ymin + 1]
                        xij_b = xi_b - point(pos, fj); d2_b = sum(abs2, xij_b)
                        0 < d2_b < k64.H² || continue
                        d_b = sqrt(d2_b); w_b = Wᵢⱼ(k64, d_b * k64.h⁻¹)
                        ws_b += w_b; vn_b += w_b * point(vel, fj); rn_b += w_b * (-xij_b); dm_b = min(dm_b, d_b)
                    end
                end
                if ws_b > 0.0
                    vf_b = vn_b / ws_b; rb_b = rn_b / ws_b; rbn_b = sqrt(sum(abs2, rb_b))
                    if rbn_b > 1e-12
                        nh_b = rb_b / rbn_b
                        dw_b = max(0.5 * dx, dm_b - 0.5 * dx); yf_b = max(0.5 * dx, rbn_b - dw_b)
                        dv_b = vf_b - vi_b; dvt_b = dv_b - (dv_b[1]*nh_b[1] + dv_b[2]*nh_b[2]) * nh_b
                        vv_b = vi_b - min(1.0, dw_b / yf_b) * dvt_b
                    end
                end
            end
            wall_vvisc[bi] = vv_b
        end
        # Variational adjoint stress tensor tau_k = mu_k * (G_k + G_k^T) * B_k^{-T} for fluid + wall particles
        tau_all = Dict{Int, NTuple{4, Float64}}()
        for gy_c in (ymin + 1):(ymax - 1), gx_c in (xmin + 1):(xmax - 1)
            for j in all_cells[gx_c - xmin + 1, gy_c - ymin + 1]
                xj = point(pos, j)
                vj = types[j] == Int(Fluid) ? point(vel, j) : get(wall_vvisc, j, point(vel, j))
                B11 = 0.0; B12 = 0.0; B21 = 0.0; B22 = 0.0
                J11 = 0.0; J12 = 0.0; J21 = 0.0; J22 = 0.0
                for cy in (gy_c - 1):(gy_c + 1), cx in (gx_c - 1):(gx_c + 1)
                    for q_idx in all_cells[cx - xmin + 1, cy - ymin + 1]
                        q_idx == j && continue
                        xjq = xj - point(pos, q_idx)
                        d2 = sum(abs2, xjq)
                        0 < d2 < k64.H² || continue
                        Vq = c64.m₀ / Float64(rho[q_idx])
                        g = ∇Wᵢⱼ(k64, sqrt(d2) * k64.h⁻¹, xjq)
                        vq = types[q_idx] == Int(Fluid) ? point(vel, q_idx) : get(wall_vvisc, q_idx, point(vel, q_idx))
                        dv = vq - vj
                        if consistent_stress && ((types[j] == Int(Fluid)) != (types[q_idx] == Int(Fluid)))
                            dv = along_wall(dv, types[j] == Int(Fluid) ? j : q_idx)
                        end
                        B11 -= Vq * xjq[1] * g[1]; B12 -= Vq * xjq[1] * g[2]
                        B21 -= Vq * xjq[2] * g[1]; B22 -= Vq * xjq[2] * g[2]
                        J11 += Vq * dv[1] * g[1]; J12 += Vq * dv[1] * g[2]
                        J21 += Vq * dv[2] * g[1]; J22 += Vq * dv[2] * g[2]
                    end
                end
                trB = B11 + B22
                detB = B11 * B22 - B12 * B21
                if trB > 1.0 && detB > 0.25
                    invdet = 1.0 / detB
                    i11 = B22 * invdet; i12 = -B12 * invdet; i21 = -B21 * invdet; i22 = B11 * invdet
                    g11 = J11 * i11 + J12 * i21
                    g12 = J11 * i12 + J12 * i22
                    g21 = J21 * i11 + J22 * i21
                    g22 = J21 * i12 + J22 * i22
                    mu_j = Float64(rho[j]) * nu0
                    s11 = 2.0 * mu_j * g11
                    s12 = mu_j * (g12 + g21)
                    s22 = 2.0 * mu_j * g22
                    if consistent_stress
                        s11 = mu_j * (g11 - g22)
                        s22 = -s11
                    end
                    # tau_tilde = S * Binv^T  (rows: [t11 t12; t21 t22])
                    t11 = s11 * i11 + s12 * i12
                    t12 = s11 * i21 + s12 * i22
                    t21 = s12 * i11 + s22 * i12
                    t22 = s12 * i21 + s22 * i22
                    tau_all[j] = (t11, t12, t21, t22)
                end
            end
        end
    end
    pf = zero(SVector{2, Float64})
    vf = zero(pf)
    for i in body
        ix, iy = cell(point(pos, i))
        pi = prs !== nothing ? Float64(prs[i]) : EquationOfStateGamma7(Float64(rho[i]), c64.c₀, c64.ρ₀, inv(c64.ρ₀), c64.BackgroundPressure)
        v_visc_i = point(vel, i)
        if salih_bc
            xi = point(pos, i)
            wsum = 0.0
            vnum = zero(SVector{2, Float64})
            rnum = zero(SVector{2, Float64})
            dmin = k64.H
            for cy in iy-1:iy+1, cx in ix-1:ix+1
                for j in cells[cx - xmin + 1, cy - ymin + 1]
                    xij = xi - point(pos, j)
                    d2 = sum(abs2, xij)
                    0 < d2 < k64.H² || continue
                    d = sqrt(d2)
                    w = Wᵢⱼ(k64, d * k64.h⁻¹)
                    wsum += w
                    vnum += w * point(vel, j)
                    rnum += w * (-xij)
                    dmin = min(dmin, d)
                end
            end
            if wsum > 0.0
                vf_avg = vnum / wsum
                rbf = rnum / wsum
                rbf_n = sqrt(sum(abs2, rbf))
                if rbf_n > 1e-12
                    n_hat = rbf / rbf_n
                    dw = max(0.5 * dx, dmin - 0.5 * dx)
                    yf_bar = max(0.5 * dx, rbf_n - dw)
                    beta = min(1.0, dw / yf_bar)
                    dv = vf_avg - v_visc_i
                    dv_t = dv - (dv[1] * n_hat[1] + dv[2] * n_hat[2]) * n_hat
                    v_visc_i = v_visc_i - beta * dv_t
                end
            end
        elseif mirror_tangent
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
                dv_visc = v_visc_i - point(vel, j)
                if (salih_bc || (use_isph && mirror_tangent)) && (viscosity isa Laminar || viscosity isa LaminarSPS)
                    dv_visc = along_wall(dv_visc, j)
                end
                visc, _ = compute_viscosity(viscosity, k64, c64, nothing, sep,
                    dv_visc, grad, d2, Float64(rho[i]), Float64(rho[j]), inv(Float64(rho[i])), inv(Float64(rho[j])), 1, 2)
                if alpha_v > 0.0 && tau_all !== nothing
                    ti = get(tau_all, i, (0.0, 0.0, 0.0, 0.0))
                    tj = get(tau_all, j, (0.0, 0.0, 0.0, 0.0))
                    ViVj = (c64.m₀ / Float64(rho[i])) * (c64.m₀ / Float64(rho[j]))
                    f_stress = ViVj * SVector((ti[1] + tj[1]) * grad[1] + (ti[2] + tj[2]) * grad[2],
                                              (ti[3] + tj[3]) * grad[1] + (ti[4] + tj[4]) * grad[2])
                    if consistent_stress
                        f_stress = along_wall(f_stress, j)
                    end
                    vf += (1.0 - alpha_v) * (c64.m₀ * visc) + alpha_v * f_stress
                else
                    vf += c64.m₀ * visc
                end
            end
        end
    end
    scale = -2.0 / (c64.ρ₀ * body_size[1])
    lift && return (; time, cd_pressure = scale * pf[1], cd_viscous = scale * vf[1], cl_pressure = scale * pf[2], cl_viscous = scale * vf[2])
    return (; time, cd_pressure = scale * pf[1], cd_viscous = scale * vf[1])
end

# Return the entry point to the calling block.
square_drag_history
