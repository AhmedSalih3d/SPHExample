# GPU Matrix-Free ISPH (PPE) validation on SPHERIC Test 06: 2D Moving Square (Re = 100)
# Run with:
#   julia --project=gpu_version "gpu_version/validation cases/spheric_test_06/run_isph_moving_square.jl"
using CUDA
using StaticArrays
using LinearAlgebra: dot
using DelimitedFiles
using Printf
using SPHExampleGPU
using SPHExampleGPU.SPHKernels: ∇Wᵢⱼ, Wᵢⱼ
using SPHExampleGPU.GPUCellGrid: CellListWorkspace, update_cell_list!, CellGrid, cell_coords, linear_cell, row_range, load_grid

@inline function _tid()
    return (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
end

# Morris (1997) laminar viscosity predictor on fluid particles + viscous force on body (marker == 3)
function isph_visc_kernel!(
    AccVisc::CuDeviceVector{SVector{2, T}},
    BodyViscFx::CuDeviceVector{T},
    Position::CuDeviceVector{SVector{2, T}},
    Velocity::CuDeviceVector{SVector{2, T}},
    ParticleType::CuDeviceVector{Int32},
    GroupMarker::CuDeviceVector{Int32},
    CellStart::CuDeviceVector{Int32},
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, 2, T},
    m0::T,
    rho0::T,
    nu0::T,
    fluid_code::Int32,
) where {T}
    i = _tid()
    i <= length(Position) || return nothing
    @inbounds pti = ParticleType[i]
    @inbounds gm = GroupMarker[i]
    @inbounds BodyViscFx[i] = zero(T)
    if pti != fluid_code && gm != Int32(3)
        @inbounds AccVisc[i] = zero(SVector{2, T})
        return nothing
    end
    grid = load_grid(gridarg)
    R = typeof(grid).parameters[2]
    Rx = typeof(grid).parameters[3]
    @inbounds begin
        xi = Position[i]
        vi = Velocity[i]
    end
    c = linear_cell(grid, cell_coords(xi, (SimKernel.H⁻¹ * T(Rx), SimKernel.H⁻¹ * T(R))))
    nx = grid.dims[1]
    vol0 = m0 / rho0
    av = zero(SVector{2, T})
    @inbounds for dy in Int32(-R):Int32(R)
        jlo, jhi = row_range(grid, CellStart, c, dy * nx)
        for j in jlo:jhi
            j == i && continue
            if pti != fluid_code && ParticleType[j] != fluid_code
                continue
            end
            xij = xi - Position[j]
            d2 = sum(abs2, xij)
            (zero(T) < d2 < SimKernel.H²) || continue
            q = sqrt(d2) * SimKernel.h⁻¹
            gW = ∇Wᵢⱼ(SimKernel, q, xij)
            vij = vi - Velocity[j]
            w = T(2) * nu0 * vol0 * dot(xij, gW) / (d2 + SimKernel.η²)
            av += w * vij
        end
    end
    @inbounds if pti == fluid_code
        AccVisc[i] = av
    else
        AccVisc[i] = zero(SVector{2, T})
        BodyViscFx[i] = m0 * av[1]
    end
    return nothing
end

function isph_body_pressure_force_kernel!(
    BodyPresFx::CuDeviceVector{T},
    Pressure::CuDeviceVector{T},
    Position::CuDeviceVector{SVector{2, T}},
    ParticleType::CuDeviceVector{Int32},
    GroupMarker::CuDeviceVector{Int32},
    CellStart::CuDeviceVector{Int32},
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, 2, T},
    m0::T,
    rho0::T,
    fluid_code::Int32,
) where {T}
    i = _tid()
    i <= length(Position) || return nothing
    @inbounds if GroupMarker[i] != Int32(3)
        BodyPresFx[i] = zero(T)
        return nothing
    end
    grid = load_grid(gridarg)
    R = typeof(grid).parameters[2]
    Rx = typeof(grid).parameters[3]
    @inbounds xi = Position[i]
    c = linear_cell(grid, cell_coords(xi, (SimKernel.H⁻¹ * T(Rx), SimKernel.H⁻¹ * T(R))))
    nx = grid.dims[1]
    coeff = -(m0 * m0) / (rho0 * rho0)
    fx = zero(T)
    @inbounds for dy in Int32(-R):Int32(R)
        jlo, jhi = row_range(grid, CellStart, c, dy * nx)
        for j in jlo:jhi
            j == i && continue
            ParticleType[j] == fluid_code || continue
            xij = xi - Position[j]
            d2 = sum(abs2, xij)
            (zero(T) < d2 < SimKernel.H²) || continue
            q = sqrt(d2) * SimKernel.h⁻¹
            gW = ∇Wᵢⱼ(SimKernel, q, xij)
            fx += coeff * (T(2) * Pressure[j]) * gW[1]
        end
    end
    @inbounds BodyPresFx[i] = fx
    return nothing
end

# Gentle Lind et al. (2012) Fickian shifting on fluid particles to prevent wake gaps
function isph_shift_kernel!(
    Shift::CuDeviceVector{SVector{2, T}},
    Position::CuDeviceVector{SVector{2, T}},
    ParticleType::CuDeviceVector{Int32},
    CellStart::CuDeviceVector{Int32},
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, 2, T},
    m0::T,
    rho0::T,
    shift_coeff::T,
    max_shift::T,
    fluid_code::Int32,
) where {T}
    i = _tid()
    i <= length(Position) || return nothing
    @inbounds if ParticleType[i] != fluid_code
        Shift[i] = zero(SVector{2, T})
        return nothing
    end
    grid = load_grid(gridarg)
    R = typeof(grid).parameters[2]
    Rx = typeof(grid).parameters[3]
    @inbounds xi = Position[i]
    c = linear_cell(grid, cell_coords(xi, (SimKernel.H⁻¹ * T(Rx), SimKernel.H⁻¹ * T(R))))
    nx = grid.dims[1]
    vol0 = m0 / rho0
    gradC = zero(SVector{2, T})
    @inbounds for dy in Int32(-R):Int32(R)
        jlo, jhi = row_range(grid, CellStart, c, dy * nx)
        for j in jlo:jhi
            j == i && continue
            xij = xi - Position[j]
            d2 = sum(abs2, xij)
            (zero(T) < d2 < SimKernel.H²) || continue
            q = sqrt(d2) * SimKernel.h⁻¹
            gradC += vol0 * ∇Wᵢⱼ(SimKernel, q, xij)
        end
    end
    dx_s = -shift_coeff * gradC
    n2 = sum(abs2, dx_s)
    if n2 > max_shift * max_shift
        dx_s = dx_s * (max_shift / sqrt(n2))
    end
    @inbounds Shift[i] = dx_s
    return nothing
end

function load_motion(path::String)
    lines = readlines(path)
    ts = Float64[]
    vs = Float64[]
    for line in lines[3:end]
        s = strip(line)
        isempty(s) && continue
        parts = split(s)
        length(parts) >= 3 || continue
        push!(ts, parse(Float64, parts[1]))
        push!(vs, parse(Float64, parts[3]))
    end
    return ts, vs
end

function interp_vel(ts, vs, t::Float64)
    t <= ts[1] && return vs[1]
    t >= ts[end] && return vs[end]
    idx = searchsortedlast(ts, t)
    idx == length(ts) && return vs[end]
    w = (t - ts[idx]) / (ts[idx + 1] - ts[idx])
    return (1.0 - w) * vs[idx] + w * vs[idx + 1]
end

function run_isph()
    case_dir = @__DIR__
    dx = parse(Float64, get(ENV, "ISPH_DX", "0.05"))
    t_end = parse(Float64, get(ENV, "ISPH_TEND", "8.0"))
    nu0 = 0.01f0 # Re = U * L / nu0 = 1.0 * 1.0 / 0.01 = 100
    rho0 = 1000.0f0
    T = Float32

    h = T(2.0 * sqrt(2) * dx)
    kernel = SPHKernelInstance{2, T}(WendlandC2(); h = h)
    consts = SimulationConstants{T}(2; dx = T(dx), ρ₀ = rho0, c₀ = T(10.0))

    tank_size = SVector(10.0, 5.0)
    body_center = SVector(1.5, 2.5)
    body_size = SVector(1.0, 1.0)
    nx, ny = round.(Int, tank_size ./ dx)
    body_cells = round.(Int, body_size ./ dx)
    body_start = round.(Int, (body_center - body_size / 2) ./ dx)
    layers = ceil(Int, Float64(kernel.H) / dx) + 1

    pos = SVector{2, T}[]
    ptype = Int32[]
    marker = Int32[]
    for j in -layers:ny+layers-1, i in -layers:nx+layers-1
        p = SVector{2, T}((i + 0.5) * dx, (j + 0.5) * dx)
        if !(0 <= i < nx && 0 <= j < ny)
            push!(pos, p); push!(ptype, Int32(Fixed)); push!(marker, Int32(2))
        elseif body_start[1] <= i < body_start[1] + body_cells[1] &&
               body_start[2] <= j < body_start[2] + body_cells[2]
            push!(pos, p); push!(ptype, Int32(Moving)); push!(marker, Int32(3))
        else
            push!(pos, p); push!(ptype, Int32(Fluid)); push!(marker, Int32(1))
        end
    end

    n = length(pos)
    @printf("ISPH MovingSquare Re=100 | dx=%.4f | N=%d (fluid=%d, body=%d)\n",
            dx, n, count(==(Int32(Fluid)), ptype), count(==(Int32(3)), marker))

    d_pos = CuArray(pos)
    d_vel = CUDA.zeros(SVector{2, T}, n)
    d_ptype = CuArray(ptype)
    d_marker = CuArray(marker)
    d_p = CUDA.zeros(T, n)

    d_pos_s = similar(d_pos)
    d_vel_s = similar(d_vel)
    d_ptype_s = similar(d_ptype)
    d_marker_s = similar(d_marker)
    d_p_s = similar(d_p)

    d_acc_v = CUDA.zeros(SVector{2, T}, n)
    d_acc_p = CUDA.zeros(SVector{2, T}, n)
    d_shift = CUDA.zeros(SVector{2, T}, n)
    d_body_vx = CUDA.zeros(T, n)
    d_body_px = CUDA.zeros(T, n)

    grid_ws = CellListWorkspace{2, T}(n)
    ppe_ws = PPEWorkspace{T}(n)

    ts_ref, vs_ref = load_motion(joinpath(case_dir, "reference", "Motion_Body.dat"))

    # Convective & viscous CFL (no acoustic c0 limit!)
    dt = T(min(0.1 * dx / 1.0, 0.125 * Float64(h)^2 / Float64(nu0)))
    nsteps = ceil(Int, t_end / Float64(dt))
    @printf("dt = %.5f s | nsteps = %d\n", dt, nsteps)

    # Initial cell list
    update_cell_list!(grid_ws, d_pos, kernel.H⁻¹,
                      (d_pos, d_vel, d_ptype, d_marker, d_p),
                      (d_pos_s, d_vel_s, d_ptype_s, d_marker_s, d_p_s))
    d_pos, d_pos_s = d_pos_s, d_pos
    d_vel, d_vel_s = d_vel_s, d_vel
    d_ptype, d_ptype_s = d_ptype_s, d_ptype
    d_marker, d_marker_s = d_marker_s, d_marker
    d_p, d_p_s = d_p_s, d_p

    threads = 128
    blocks = cld(n, threads)
    fluid_code = Int32(Fluid)
    shift_coeff = T(0.5 * Float64(h)^2)
    max_shift = T(0.05 * dx)

    drag_rows = Vector{NTuple{4, Float64}}()
    saved_t4 = false
    vtk_dir = joinpath(case_dir, "isph_vtk")
    mkpath(vtk_dir)
    save_every = max(1, round(Int, 0.1 / Float64(dt)))
    frame_idx = 0
    function write_vtk_frame(idx::Int, pos_d, vel_d, p_d, m_d)
        hp = Array(pos_d); hv = Array(vel_d); hpr = Array(p_d); hm = Array(m_d)
        np = length(hp)
        open(joinpath(vtk_dir, @sprintf("isph_%04d.vtk", idx)), "w") do io
            println(io, "# vtk DataFile Version 3.0")
            println(io, "SPHExampleGPU ISPH MovingSquare")
            println(io, "ASCII")
            println(io, "DATASET POLYDATA")
            println(io, "POINTS ", np, " float")
            for k in 1:np
                @printf(io, "%.5f %.5f 0.0\n", hp[k][1], hp[k][2])
            end
            println(io, "VERTICES ", np, " ", 2 * np)
            for k in 0:(np - 1)
                println(io, "1 ", k)
            end
            println(io, "POINT_DATA ", np)
            println(io, "SCALARS Pressure float 1")
            println(io, "LOOKUP_TABLE default")
            for k in 1:np
                @printf(io, "%.3f\n", hpr[k])
            end
            println(io, "SCALARS GroupMarker int 1")
            println(io, "LOOKUP_TABLE default")
            for k in 1:np
                println(io, hm[k])
            end
            println(io, "VECTORS Velocity float")
            for k in 1:np
                @printf(io, "%.5f %.5f 0.0\n", hv[k][1], hv[k][2])
            end
        end
    end
    write_vtk_frame(0, d_pos, d_vel, d_p, d_marker)
    t0_wall = time()

    for step in 1:nsteps
        t_cur = (step - 1) * Float64(dt)
        t_next = step * Float64(dt)
        u_body = T(interp_vel(ts_ref, vs_ref, t_next))

        # 1. Viscous predictor (and viscous drag on body)
        @cuda threads=threads blocks=blocks isph_visc_kernel!(
            d_acc_v, d_body_vx, d_pos, d_vel, d_ptype, d_marker,
            grid_ws.CellStart, grid_ws.grid_dev, kernel, consts.m₀, rho0, nu0, fluid_code,
        )

        # Update body velocity & position; advect fluid to x*, v*
        @. d_vel = ifelse(d_marker == Int32(3), SVector{2, T}(u_body, zero(T)),
                   ifelse(d_ptype == fluid_code, d_vel + dt * d_acc_v, zero(SVector{2, T})))
        @. d_pos = ifelse(d_marker == Int32(3), d_pos + SVector{2, T}(dt * u_body, zero(T)),
                   ifelse(d_ptype == fluid_code, d_pos + dt * d_vel, d_pos))

        # 2. Rebuild cell list at x*
        update_cell_list!(grid_ws, d_pos, kernel.H⁻¹,
                          (d_pos, d_vel, d_ptype, d_marker, d_p),
                          (d_pos_s, d_vel_s, d_ptype_s, d_marker_s, d_p_s))
        d_pos, d_pos_s = d_pos_s, d_pos
        d_vel, d_vel_s = d_vel_s, d_vel
        d_ptype, d_ptype_s = d_ptype_s, d_ptype
        d_marker, d_marker_s = d_marker_s, d_marker
        d_p, d_p_s = d_p_s, d_p

        # 3. Solve matrix-free GPU PPE (warm-started from previous step's d_p)
        iters, rel_res = solve_ppe!(
            d_p, ppe_ws, d_pos, d_vel, d_ptype, grid_ws.CellStart, grid_ws.grid_dev,
            kernel, consts, dt; rtol = 1e-3, maxiter = 120, gauge = 1e-6,
        )

        # 4. Pressure projection on fluid + pressure drag on body
        launch_ppe_project!(d_acc_p, d_p, d_pos, d_ptype, grid_ws.CellStart, grid_ws.grid_dev, kernel, consts.m₀, rho0)
        @cuda threads=threads blocks=blocks isph_body_pressure_force_kernel!(
            d_body_px, d_p, d_pos, d_ptype, d_marker,
            grid_ws.CellStart, grid_ws.grid_dev, kernel, consts.m₀, rho0, fluid_code,
        )

        # Corrector: v^{n+1} = v* + dt * a_p, x^{n+1} = x* + 0.5 * dt^2 * a_p
        @. d_vel = ifelse(d_ptype == fluid_code, d_vel + dt * d_acc_p, d_vel)
        @. d_pos = ifelse(d_ptype == fluid_code, d_pos + (T(0.5) * dt * dt) * d_acc_p, d_pos)

        # 5. Gentle Fickian shifting
        @cuda threads=threads blocks=blocks isph_shift_kernel!(
            d_shift, d_pos, d_ptype, grid_ws.CellStart, grid_ws.grid_dev,
            kernel, consts.m₀, rho0, shift_coeff, max_shift, fluid_code,
        )
        @. d_pos = d_pos + d_shift

        # Record drag every 5 steps (Cd = -Fx / (0.5 * rho0 * U^2 * L) = -Fx / 500)
        if step % 5 == 0 || step == nsteps
            fx_p = Float64(sum(d_body_px))
            fx_v = Float64(sum(d_body_vx))
            cdp = -fx_p / 500.0
            cdv = -fx_v / 500.0
            push!(drag_rows, (t_next, cdp + cdv, cdp, cdv))
            if step % 100 == 0 || step == 1 || step == nsteps
                @printf("t=%5.2f s | step=%4d/%d | PCG=%3d (%.1e) | Cd=%.3f (p=%.3f, v=%.3f) | %.1fs\n",
                        t_next, step, nsteps, iters, rel_res, cdp + cdv, cdp, cdv, time() - t0_wall)
            end
        end

        if step % save_every == 0 || step == nsteps
            frame_idx += 1
            write_vtk_frame(frame_idx, d_pos, d_vel, d_p, d_marker)
        end

        if !saved_t4 && t_next >= 4.0
            saved_t4 = true
            h_pos = Array(d_pos)
            h_vel = Array(d_vel)
            h_p = Array(d_p)
            h_m = Array(d_marker)
            open(joinpath(case_dir, "isph_snapshot_t4.csv"), "w") do io
                println(io, "x,y,vx,vy,p,marker")
                for k in eachindex(h_pos)
                    @printf(io, "%.5f,%.5f,%.5f,%.5f,%.3f,%d\n",
                            h_pos[k][1], h_pos[k][2], h_vel[k][1], h_vel[k][2], h_p[k], h_m[k])
                end
            end
        end
    end

    open(joinpath(case_dir, "isph_drag_re100.csv"), "w") do io
        println(io, "t,cd_tot,cd_p,cd_v")
        for r in drag_rows
            @printf(io, "%.5f,%.6f,%.6f,%.6f\n", r[1], r[2], r[3], r[4])
        end
    end
    @printf("Done in %.1f s. Saved isph_drag_re100.csv and isph_snapshot_t4.csv.\n", time() - t0_wall)
end

run_isph()
