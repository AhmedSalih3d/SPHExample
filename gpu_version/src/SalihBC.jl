# SalihBC: Geometry-free, layer-resolved cloned-pressure and depth-ratio no-slip
# boundary condition requiring ZERO GhostPoints and ZERO GhostNormals.
#
# For every wall particle b (Fixed, Moving, or Floating), in one fluid-neighbor pass:
#   1. Hydrostatic + normal-inertial pressure balance (convex & corner-safe):
#        p_b = sum_{j in F} [p_j + rho_j (g - (a_b . n_hat) n_hat) . (x_b - x_j)] W_bj / sum_{j in F} W_bj
#   2. Smooth geometry-free outward normal from the fluid centroid:
#        r_bf = sum_{j in F} (x_j - x_b) W_bj / sum_{j in F} W_bj,  n_hat = r_bf / |r_bf|
#   3. Exact layer-by-layer depth reconstruction without precomputed normals:
#        d_w = max(0.5 dx, min_{j in F} |x_j - x_b| - 0.5 dx)
#        y_f = max(0.5 dx, |r_bf| - d_w),   beta_b = min(1.0, d_w / y_f)
#        v_b^visc = v_surf - beta_b * ((v_f_avg - v_surf) - ((v_f_avg - v_surf) . n_hat) n_hat)
#   4. Physical kinematic wall velocity v_wall is preserved for continuity & ConservativePressure.
#   5. Laminar friction acts along the wall as each fluid particle sees it (`fluid_wall_normals`):
#        n_f = unit(sum_{b in B} (x_f - x_b) W_fb),   dv_fb <- dv_fb - (dv_fb . n_f) n_f
#      The averaged n_hat of a wall particle points between two faces at an edge, and nowhere in a thin plate
#      with fluid on both sides, which would weaken the friction. On flat walls both directions coincide.

@inline function _salih_pair_accum(wsum::T, pnum::T, mnum::SVector{D, T}, vnum::SVector{D, T}, rnum::SVector{D, T}, dmin::T,
                                   xij::SVector{D, T}, d2::T, vj::SVector{D, T}, ρj::T, pj::T,
                                   SimKernel) where {D, T}
    d = CUDA.sqrt(d2)
    q = d * SimKernel.h⁻¹
    w = Wᵢⱼ(SimKernel, q)
    wsum += w
    pnum += w * pj
    mnum += (w * ρj) * xij
    vnum += w * vj
    rnum -= w * xij
    dmin = min(dmin, d)
    return wsum, pnum, mnum, vnum, rnum, dmin
end

@inline function _salih_pair_eos(ρj::T, Cb::T, inv_ρ₀::T) where {T}
    r = ρj * inv_ρ₀
    r2 = r * r
    return Cb * (r2 * r2 * r2 * r - one(T))
end

@inline function _salih_range_accum(wsum::T, pnum::T, mnum::SVector{D, T}, vnum::SVector{D, T}, rnum::SVector{D, T}, dmin::T,
                                    jlo::Int32, jhi::Int32, lane::Int32, ::Val{K}, xi::SVector{D, TP}, Position,
                                    Density, Velocity, ParticleType, vel_rho, Pressure, ::Val{PressureReady},
                                    SimKernel, Cb::T, inv_ρ₀::T, p_bg::T,
                                    ::Val{FluidOnly}) where {D, T, TP, K, FluidOnly, PressureReady}
    H² = SimKernel.H²
    j = jlo + lane
    @inbounds while j <= jhi
        if FluidOnly || ParticleType[j] == Fluid
            xij = SVector{D, T}(xi - Position[j])
            d2 = dot(xij, xij)
            if d2 > zero(T) && d2 < H²
                if vel_rho isa AbstractVector{VelRhoP{2, Float32}}
                    vr = load_vel_rho(vel_rho, j)
                    vj = vr.vel
                    ρj = vr.rho
                    pj = vr.p - p_bg
                elseif vel_rho !== nothing
                    vr = load_vel_rho(vel_rho, j)
                    vj = vr.vel
                    ρj = vr.rho
                    pj = (PressureReady && Pressure !== nothing) ? (Pressure[j] - p_bg) : _salih_pair_eos(ρj, Cb, inv_ρ₀)
                else
                    vj = Velocity[j]
                    ρj = Density[j]
                    pj = (PressureReady && Pressure !== nothing) ? (Pressure[j] - p_bg) : _salih_pair_eos(ρj, Cb, inv_ρ₀)
                end
                wsum, pnum, mnum, vnum, rnum, dmin = _salih_pair_accum(
                    wsum, pnum, mnum, vnum, rnum, dmin, xij, d2, vj, ρj, pj, SimKernel)
            end
        end
        j += Int32(K)
    end
    return wsum, pnum, mnum, vnum, rnum, dmin
end

@inline function _salih_periodic_range_accum(wsum::T, pnum::T, mnum::SVector{D, T}, vnum::SVector{D, T}, rnum::SVector{D, T}, dmin::T,
                                             jlo::Int32, jhi::Int32, lane::Int32, ::Val{K}, xi::SVector{D, TP}, Position,
                                             row, Density, Velocity, ParticleType, vel_rho, Pressure, ::Val{PressureReady},
                                             SimKernel, Cb::T, inv_ρ₀::T, p_bg::T,
                                             ::Val{FluidOnly}) where {D, T, TP, K, FluidOnly, PressureReady}
    H² = SimKernel.H²
    shift = SVector{D, TP}(row.shift)
    j = jlo + lane
    @inbounds while j <= jhi
        if FluidOnly || ParticleType[j] == Fluid
            xij = SVector{D, T}((xi - Position[j]) + shift)
            d2 = dot(xij, xij)
            if d2 > zero(T) && d2 < H²
                if vel_rho isa AbstractVector{VelRhoP{2, Float32}}
                    vr = load_vel_rho(vel_rho, j)
                    vj = vr.vel
                    ρj = vr.rho
                    pj = vr.p - p_bg
                elseif vel_rho !== nothing
                    vr = load_vel_rho(vel_rho, j)
                    vj = vr.vel
                    ρj = vr.rho
                    pj = (PressureReady && Pressure !== nothing) ? (Pressure[j] - p_bg) : _salih_pair_eos(ρj, Cb, inv_ρ₀)
                else
                    vj = Velocity[j]
                    ρj = Density[j]
                    pj = (PressureReady && Pressure !== nothing) ? (Pressure[j] - p_bg) : _salih_pair_eos(ρj, Cb, inv_ρ₀)
                end
                wsum, pnum, mnum, vnum, rnum, dmin = _salih_pair_accum(
                    wsum, pnum, mnum, vnum, rnum, dmin, xij, d2, vj, ρj, pj, SimKernel)
            end
        end
        j += Int32(K)
    end
    return wsum, pnum, mnum, vnum, rnum, dmin
end

@inline function _salih_neighborhood(xi::SVector{D, TP}, Position, grid, CellStart,
                                     Density, Velocity, ParticleType, vel_rho, Pressure, ::Val{PressureReady},
                                     SimKernel, Cb::T, inv_ρ₀::T, p_bg::T,
                                     ::Nothing, periodic_bounds, ::Val{FluidOnly},
                                     cell_overflow, ::Val{SphClip}, lane::Int32, ::Val{K}) where {D, T, TP, FluidOnly, SphClip, K, PressureReady}
    H = SimKernel.H
    H² = SimKernel.H²
    H⁻¹ = SimKernel.H⁻¹
    R = Int32(reach(grid))
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    c = linear_cell(grid, cell_coords(xi, inv_s))
    use_clip = SphClip && grid isa CellGrid
    s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
    s_clip = use_clip ? cell_size(grid, H) : zero(T)
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    relᵢ = zero(SVector{D, T})
    lzᵢ = Int32(0)
    rel_ok = false
    if use_clip
        lo = _grid_origin(grid)
        lc = local_coords(grid, c)
        cg = ntuple(d -> lo[d] + lc[d], Val(D))
        relᵢ = SVector{D, T}(xi - cell_anchor(cg, s_cell, TP))
        lzᵢ = D == 3 ? lc[3] : Int32(0)
        rel_ok = all(isfinite, relᵢ)
    end

    wsum = zero(T)
    pnum = zero(T)
    mnum = zero(SVector{D, T})
    vnum = zero(SVector{D, T})
    rnum = zero(SVector{D, T})
    dmin = H
    for dz in dz_lo:dz_hi
        δ_dz = δ_ov
        r_z² = zero(T)
        ok_dz = rel_ok
        if use_clip && D == 3
            δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
            r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
            ok_dz && r_z² > H² && continue
        end
        zoff = dz * ny
        for dy in -R:R
            rowoff = (dy + zoff) * nx
            if use_clip
                dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                dx_lo > dx_hi && continue
                jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
            else
                jlo, jhi = row_range(grid, CellStart, c, rowoff)
            end
            if jlo <= jhi
                wsum, pnum, mnum, vnum, rnum, dmin = _salih_range_accum(
                    wsum, pnum, mnum, vnum, rnum, dmin, jlo, jhi, lane, Val(K), xi, Position,
                    Density, Velocity, ParticleType, vel_rho, Pressure, Val(PressureReady),
                    SimKernel, Cb, inv_ρ₀, p_bg, Val(FluidOnly))
            end
        end
    end
    return wsum, pnum, mnum, vnum, rnum, dmin
end

@inline function _salih_neighborhood(xi::SVector{D, TP}, Position, grid::CellGrid{D}, CellStart,
                                     Density, Velocity, ParticleType, vel_rho, Pressure, ::Val{PressureReady},
                                     SimKernel, Cb::T, inv_ρ₀::T, p_bg::T,
                                     periodicity::PeriodicBoundary, periodic_bounds, ::Val{FluidOnly},
                                     cell_overflow, ::Val{SphClip}, lane::Int32, ::Val{K}) where {D, T, TP, FluidOnly, SphClip, K, PressureReady}
    H = SimKernel.H
    s = cell_size(grid, H)
    cg = cell_coords(xi, bin_scale(grid, TP(SimKernel.H⁻¹)))
    rows = periodic_bounds === nothing ? PeriodicRows(grid, cg, typeof(periodicity.lower).(s), periodicity) :
        neighbor_rows(periodicity, grid, Int32(0), s, xi, periodic_bounds)
    wsum = zero(T)
    pnum = zero(T)
    mnum = zero(SVector{D, T})
    vnum = zero(SVector{D, T})
    rnum = zero(SVector{D, T})
    dmin = H
    for row in rows
        jlo, jhi = periodic_row_range(grid, CellStart, row)
        if jlo <= jhi
            wsum, pnum, mnum, vnum, rnum, dmin = _salih_periodic_range_accum(
                wsum, pnum, mnum, vnum, rnum, dmin, jlo, jhi, lane, Val(K), xi, Position, row,
                Density, Velocity, ParticleType, vel_rho, Pressure, Val(PressureReady),
                SimKernel, Cb, inv_ρ₀, p_bg, Val(FluidOnly))
        end
    end
    return wsum, pnum, mnum, vnum, rnum, dmin
end

function fluid_wall_normals_kernel!(normals::AbstractVector{SVector{D, T}}, Position, ParticleType, CellID,
                                    WallStarts, WallRowMask, gridarg, step, SimKernel, n::Int32,
                                    periodicity, periodic_bounds, ::Val{FluidOnly} = Val(false)) where {D, T, FluidOnly}
    step_active(step) || return nothing
    i = thread_index()
    i > (FluidOnly ? n : step_particle_count(step, n)) && return nothing
    FluidOnly || (@inbounds ParticleType[i] == Fluid || return nothing)
    c = @inbounds CellID[i]
    if WallRowMask !== nothing && periodicity === nothing
        wmask = @inbounds WallRowMask[c]
        iszero(wmask) && return nothing
        grid = load_grid(gridarg)
        starts = resolve_wall_cell_start(WallStarts, grid)
        xi = @inbounds Position[i]
        offset = zero(SVector{D, T})
        while !iszero(wmask)
            bit = Int32(trailing_zeros(wmask))
            wmask &= wmask - one(wmask)
            row = wall_mask_row(grid, bit)
            jlo, jhi = row_range(grid, starts, c, row)
            for j in jlo:jhi
                FluidOnly || (@inbounds is_pressure_boundary(ParticleType[j]) || continue)
                x = SVector{D, T}(xi - @inbounds Position[j])
                d2 = dot(x, x)
                d2 < SimKernel.H² && (offset += Wᵢⱼ(SimKernel, CUDA.sqrt(d2) * SimKernel.h⁻¹) * x)
            end
        end
        length_squared = dot(offset, offset)
        @inbounds normals[i] = length_squared > zero(T) ? offset * CUDA.rsqrt(length_squared) : zero(offset)
        return nothing
    end
    grid = load_grid(gridarg)
    starts = resolve_wall_cell_start(WallStarts, grid)
    xi = @inbounds Position[i]
    offset = zero(SVector{D, T})
    for row in neighbor_rows(periodicity, grid, c, cell_size(grid, SimKernel.H), xi, periodic_bounds)
        jlo, jhi = row_range(grid, starts, c, row)
        for j in jlo:jhi
            FluidOnly || (@inbounds is_pressure_boundary(ParticleType[j]) || continue)
            xij = xi - @inbounds Position[j]
            row isa PeriodicRow && (xij += row.shift)
            x = SVector{D, T}(xij)
            d2 = dot(x, x)
            d2 < SimKernel.H² && (offset += Wᵢⱼ(SimKernel, CUDA.sqrt(d2) * SimKernel.h⁻¹) * x)
        end
    end
    length_squared = dot(offset, offset)
    @inbounds normals[i] = length_squared > zero(T) ? offset * CUDA.rsqrt(length_squared) : zero(offset)
    return nothing
end

"""
    launch_fluid_wall_normals!(boundary_data, Position, ParticleType, CellID, wall_starts, grid, step, SimKernel; ...)

Refresh the wall direction seen by each fluid particle for laminar SalihBC friction. Run it for every evaluated
state before the interactions; it does nothing when `boundary_data` has no `fluid_wall_normals`. `wall_starts`
lists the walls: `wall_cell_start(cells)` for a partitioned cell list, else its `CellStart`.
"""
function launch_fluid_wall_normals!(data, Position, ParticleType, CellID, wall_starts, grid, step, SimKernel;
                                    wall_row_mask = nothing, periodicity = nothing, periodic_bounds = nothing,
                                    n_fluid = nothing)
    (data === nothing || !hasproperty(data, :fluid_wall_normals)) && return nothing
    fluid_only = n_fluid !== nothing
    n = fluid_only ? min(Int(n_fluid), length(data.fluid_wall_normals)) : length(data.fluid_wall_normals)
    n == 0 && return nothing
    @cuda threads=256 blocks=cld(n, 256) fastmath=(eltype(eltype(data.fluid_wall_normals)) === Float32) fluid_wall_normals_kernel!(
        data.fluid_wall_normals, Position, ParticleType, CellID, wall_starts, periodicity === nothing ? wall_row_mask : nothing,
        grid, step, SimKernel, Int32(n), periodicity, periodic_bounds, Val(fluid_only))
    return nothing
end

@inline _salih_external_body_accel(::Tuple{}, pos, vel, time, g) = zero(vel)
@inline function _salih_external_body_accel(forces::Tuple, pos, vel, time, g)
    acc = zero(vel)
    for item in forces
        force = hasproperty(item, :history) ? item.history : item
        acc += external_acceleration(force, pos, vel, time, g)
    end
    return acc
end

function salih_bc_kernel!(Density::AbstractVector{T}, Position::AbstractVector{SVector{D, TP}},
                          Velocity, GhostIndex, ParticleType, CellStart, gridarg, step,
                          SimKernel, SimConstants, data, motion, groups,
                          prescribed_motion, coefficient_slot::Int32,
                          InvDensity, Pressure, ::Val{PressureReady}, nghost::Int32, periodicity, periodic_bounds,
                          floating_state, ::Val{FluidOnly}, vel_rho,
                          cell_overflow, ::Val{SphClip}, external_forces, time_fraction::Float64,
                          active_walls = nothing,
                          ::Val{K} = Val(1)) where {T, D, TP, FluidOnly, SphClip, K, PressureReady}
    step_active(step) || return nothing
    t = thread_index()
    idx = (t - Int32(1)) ÷ Int32(K) + Int32(1)
    lane = (t - Int32(1)) % Int32(K)
    valid = active_walls === nothing ? (idx <= nghost) : (idx <= active_wall_count(active_walls))
    K == 1 && !valid && return nothing
    grid = load_grid(gridarg)
    (; ρ₀, c₀, g, dx, m₀, Cb, BackgroundPressure) = SimConstants
    inv_ρ₀ = inv(ρ₀)
    wsum = zero(T)
    pnum = zero(T)
    mnum = zero(SVector{D, T})
    vnum = zero(SVector{D, T})
    rnum = zero(SVector{D, T})
    dmin = SimKernel.H
    owner = Int32(1)
    i = Int32(1)
    ptype = Frozen
    xi = zero(SVector{D, TP})
    @inbounds if valid
        if active_walls !== nothing
            i = active_wall_index(active_walls, idx)
            owner = data.slots === nothing ? i : data.slots[i]
        else
            owner = idx
            i = GhostIndex[owner]
        end
        ptype = ParticleType[i]
        if ptype != Frozen
            xi = Position[i]
            wsum, pnum, mnum, vnum, rnum, dmin = _salih_neighborhood(
                xi, Position, grid, CellStart, Density, Velocity, ParticleType, vel_rho, Pressure, Val(PressureReady),
                SimKernel, Cb, inv_ρ₀, BackgroundPressure, periodicity, periodic_bounds, Val(FluidOnly),
                cell_overflow, Val(SphClip), lane, Val(K))
        end
    end
    if K > 1
        wsum = lanes_sum(wsum, Val(K))
        pnum = lanes_sum(pnum, Val(K))
        mnum = lanes_sum(mnum, Val(K))
        vnum = lanes_sum(vnum, Val(K))
        rnum = lanes_sum(rnum, Val(K))
        dmin = lanes_min(dmin, Val(K))
    end
    @inbounds if valid && lane == Int32(0) && ptype != Frozen
        wall_velocity = Velocity[i]
        gravity = ConstructGravitySVector(wall_velocity, -g)
        acceleration = if ptype == Moving
            SVector{D, T}(wall_acceleration(motion, groups, i, step, wall_velocity)) +
                prescribed_wall_acceleration(prescribed_motion, groups === nothing ? Int32(0) : Int32(groups[i]), coefficient_slot, xi, zero(wall_velocity))
        elseif ptype == Floating
            SVector{D, T}(floating_wall_acceleration(floating_state, xi, i, step))
        else
            zero(wall_velocity)
        end

        # Require a non-negligible fluid volume fraction V₀ * wsum so grazing splash
        # particles at d ≈ H cannot extrapolate across a full H lever arm.
        active = isfinite(wsum) && (m₀ * inv_ρ₀) * wsum > T(1e-5)
        state_slot = data.slots === nothing ? i : owner
        data.active[state_slot] = active

        ρ_wall = ρ₀
        p_wall = zero(T)
        v_visc = wall_velocity
        n_hat = zero(wall_velocity)
        if active
            inv_w = inv(wsum)
            vf_avg = vnum * inv_w
            if !(external_forces isa Tuple{})
                t_eval = step_time(step) + time_fraction * step_dt(step)
                gravity += _salih_external_body_accel(external_forces, xi, vf_avg, t_eval, g)
            end
            rbf = rnum * inv_w
            rbf2 = dot(rbf, rbf)
            if isfinite(rbf2) && rbf2 > T(1e-24)
                inv_rbf = CUDA.rsqrt(rbf2)
                rbf_n = rbf2 * inv_rbf
                n_hat = rbf * inv_rbf
                half_dx = T(0.5) * dx
                dw = max(half_dx, dmin - half_dx)
                yf_bar = max(half_dx, rbf_n - dw)
                beta = min(one(T), dw / yf_bar)
                surface_velocity = if ptype == Floating
                    floating_surface_velocity(floating_state, (T(2) * dw) * n_hat, wall_velocity, i)
                else
                    wall_velocity
                end
                dv = vf_avg - surface_velocity
                dv_t = dv - dot(dv, n_hat) * n_hat
                v_visc = surface_velocity - beta * dv_t
            end
            # Impermeability constrains only the normal wall acceleration (a_b . n_hat) n_hat;
            # full body acceleration g acts on the fluid in all directions (exact hydrostatics).
            g_eff = SVector{D, T}(gravity - dot(acceleration, n_hat) * n_hat)
            p_raw = (pnum + dot(g_eff, mnum)) * inv_w
            # Above a free surface (fluid below the wall particle so g · (x_b - x_j) < 0),
            # extrapolating liquid hydrostatics into air yields unphysical sub-atmospheric
            # suction on dry hull/wall particles. Clamp to atmospheric gauge pressure (0)
            # without disturbing closed/submerged negative wakes (g = 0 or g · mnum >= 0).
            if dot(gravity, mnum) < zero(T) && p_raw < zero(T)
                p_raw = zero(T)
            end
            ρ_wall, p_wall = inverse_equation_of_state_gamma7_clamped(p_raw, c₀, ρ₀)
        end

        p_store = iszero(BackgroundPressure) ? p_wall : p_wall + BackgroundPressure
        if vel_rho isa AbstractVector{VelRhoP{2, Float32}}
            store_vel_rho_p!(vel_rho, i, wall_velocity, ρ_wall, p_store)
        else
            Density[i] = ρ_wall
            if vel_rho !== nothing && !(Density isa VelRhoRhoView)
                store_vel_rho!(vel_rho, i, wall_velocity, ρ_wall)
            end
        end
        store_inverse_density!(InvDensity, i, ρ_wall)
        store_pressure!(Pressure, i, p_store)
        data.velocity === nothing || (data.velocity[state_slot] = wall_velocity)
        data.tangent_velocity[state_slot] = v_visc
        if hasproperty(data, :wall_normals)
            data.wall_normals[state_slot] = n_hat
        end
    end
    return nothing
end

function launch_salih_bc!(Density, Position, Velocity, GhostIndex, ParticleType, CellStart, grid, step,
                          SimKernel, SimConstants, data; threads = 128, lanes::Val = Val(1), motion = nothing, groups = nothing,
                          prescribed_motion = nothing, prepared::Bool = false, coefficient_slot::Integer = 1,
                          fraction = 0.0, inverse_density = nothing, pressure = nothing,
                          pressure_ready::Val = Val(false),
                          periodicity = nothing, periodic_bounds = nothing,
                          floating_state = nothing, fluid_only::Val = Val(false),
                          vel_rho = nothing, cell_overflow = nothing, spherical_row_clip::Val = Val(false),
                          external_forces = (), active_walls = nothing, launch_cap::Int = 0)
    use_active = active_walls !== nothing && launch_cap > 0
    n = use_active ? launch_cap : length(GhostIndex)
    n == 0 && return nothing
    canonical_vr = vel_rho_pair(Velocity, Density)
    if vel_rho === nothing
        vel_rho = canonical_vr
    elseif canonical_vr !== nothing && vel_rho !== canonical_vr
        throw(ArgumentError("Packed VelRho argument in launch_salih_bc! must match canonical Velocity/Density views"))
    end
    if !prepared && prescribed_motion !== nothing
        prepare_prescribed_mdbc!(prescribed_motion, step, Float64(fraction))
    end
    K = typeof(lanes).parameters[1]
    blocks = cld(n * K, threads)
    @cuda threads=threads blocks=blocks fastmath=(eltype(Density) === Float32) salih_bc_kernel!(
        Density, Position, Velocity, GhostIndex, ParticleType, CellStart, grid, step,
        SimKernel, SimConstants, data, motion, groups,
        prescribed_motion, Int32(coefficient_slot),
        inverse_density, pressure, pressure_ready, Int32(n), periodicity, periodic_bounds,
        floating_state, fluid_only, vel_rho, cell_overflow, spherical_row_clip,
        external_forces, Float64(fraction), use_active ? active_walls : nothing, lanes)
    return nothing
end
