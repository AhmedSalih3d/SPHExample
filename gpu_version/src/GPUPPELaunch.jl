# Included in GPUPPE.jl

# -----------------------------------------------------------------------------
# 9. Public Launch Wrappers & Matrix-Free PCG Solver
# -----------------------------------------------------------------------------

"""
    launch_isph_wall_velocity!(boundary_data, Position, Velocity, GhostPoints,
                               GhostNormals, GhostIndex, ParticleType, CellStart,
                               grid, SimKernel, SimConstants;
                               boundary_mode = NoMDBC(), compact_ghosts = Val(false),
                               GroupMarker = nothing, prescribed_motion = nothing,
                               prepared = false, coefficient_slot = 1, fraction = 0.0,
                               step = nothing, floating_state = nothing,
                               periodicity = nothing, threads = 128)

Compute 1st-order MLS fluid ghost velocities at mDBC ghost points and populate
`boundary_data.tangent_velocity` for ISPH viscous interactions:
- `UpdatedMDBC` (and `UpdatedMDBCWithImpedance` / `UpdatedMDBCNoPenetration`):
  mirrored no-slip tangential velocity `2 v_surface - v_ghost` projected so the
  normal component remains the physical wall velocity `v_wall ⋅ n`.
- `FreeSlipMDBC`: free-slip tangential velocity `v_t,b = v_t,ghost` with
  physical normal wall velocity `v_wall ⋅ n` for zero tangential viscous shear.
- Other modes: physical wall velocity `v_wall`.

Unlike WCSPH `launch_updated_mdbc!`, this kernel never modifies particle
`Density` or `Pressure` buffers.
"""
function launch_isph_wall_velocity!(
    boundary_data, Position, Velocity, GhostPoints, GhostNormals, GhostIndex,
    ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, SimConstants;
    boundary_mode::MDBCMode = NoMDBC(),
    compact_ghosts::Val = Val(false),
    GroupMarker = nothing,
    prescribed_motion = nothing,
    prepared::Bool = false,
    coefficient_slot::Integer = 1,
    fraction::Real = 0.0,
    step = nothing,
    floating_state = nothing,
    periodicity = nothing,
    partitioned::Bool = false,
    fastmath::Bool = true,
    always_inline::Bool = true,
    active_owners = nothing,
    owner_launch_cap::Int = 0,
    threads::Int = 128,
) where {D, T}
    nghost = length(GhostIndex)
    nghost == 0 && return nothing
    use_active = active_owners !== nothing && owner_launch_cap > 0
    launch_n = use_active ? owner_launch_cap : nghost
    if !prepared && prescribed_motion !== nothing
        step === nothing && throw(ArgumentError("Unprepared prescribed_motion in launch_isph_wall_velocity! requires `step`"))
        prepare_prescribed_mdbc!(prescribed_motion, step, Float64(fraction))
    end
    slot = Int32(prepared ? coefficient_slot : 1)
    mirror = mirror_wall_viscosity(boundary_mode)
    free_slip = free_slip_wall_viscosity(boundary_mode)
    @cuda always_inline=always_inline threads=threads blocks=cld(launch_n, threads) isph_mdbc_wall_velocity_kernel!(
        boundary_data, Position, Velocity, GhostPoints, GhostNormals, GhostIndex, ParticleType,
        GroupMarker, CellStart, grid, SimKernel, T(SimConstants.m₀), T(SimConstants.ρ₀),
        T(SimConstants.dx), prescribed_motion, slot, floating_state,
        compact_ghosts, Val(mirror), Val(free_slip), Val(partitioned), periodicity,
        use_active ? active_owners : nothing,
    )
    return nothing
end

function launch_isph_refresh_moving_ghosts!(
    GhostPoints, GhostNormals, GhostIndex, Position, ParticleType, GroupMarker;
    prescribed_motion = nothing, coefficient_slot::Integer = 1,
    compact_ghosts::Val = Val(false), threads::Int = 128,
)
    nghost = length(GhostIndex)
    nghost == 0 && return nothing
    @cuda threads=threads blocks=cld(nghost, threads) isph_refresh_moving_ghosts_kernel!(
        GhostPoints, GhostNormals, GhostIndex, Position, ParticleType, GroupMarker,
        prescribed_motion, Int32(coefficient_slot), compact_ghosts,
    )
    return nothing
end

function launch_isph_viscous!(
    Acc, ws::PPEWorkspace{T}, Position, Velocity, ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, SimConstants, visc::SPHViscosity;
    boundary_forces::Bool = false, GroupMarker = nothing, open_boundary = nothing,
    periodicity = nothing,
    WallCellStart = nothing, WallRowMask = nothing, n_fluid_dev = nothing, n_fluid::Int = -1,
    has_active_walls::Bool = true,
    sph_clip::Bool = false,
    fastmath::Bool = true, always_inline::Bool = true,
    boundary_mode::MDBCMode = NoMDBC(),
    boundary_data = nothing,
    GhostPoints = nothing, GhostNormals = nothing, GhostIndex = nothing,
    BoundarySlot = nothing,
    compact_ghosts::Val = Val(false),
    prescribed_motion = nothing, prepared::Bool = false, coefficient_slot::Integer = 1,
    fraction::Real = 0.0, step = nothing, floating_state = nothing,
    viscous_scale::Real = 1.0,
    active_ghosts = nothing,
    ghost_launch_cap::Int = 0,
    threads::Int = 128,
) where {D, T}
    n = length(Position)
    partitioned = WallCellStart !== nothing && n_fluid_dev !== nothing
    launch_nf = (partitioned && 0 <= n_fluid <= n) ? n_fluid : n
    fluid_blocks = cld(launch_nf, threads)
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    use_ghost_vel = mirror_wall_viscosity(boundary_mode) || free_slip_wall_viscosity(boundary_mode)
    active_bdata = nothing
    if use_ghost_vel
        if !(visc isa ZeroViscosity)
            has_ghosts = GhostPoints !== nothing && GhostNormals !== nothing && GhostIndex !== nothing
            if has_ghosts
                bdata = boundary_data
                if bdata === nothing
                    if compact_ghosts isa Val{true} && BoundarySlot === nothing
                        throw(ArgumentError("Compact ghost velocity mirroring requires BoundarySlot or boundary_data"))
                    end
                    nb = compact_ghosts isa Val{true} ? length(GhostIndex) : n
                    bdata = (;
                        active = CUDA.ones(Bool, nb),
                        velocity = CUDA.zeros(SVector{D, T}, nb),
                        tangent_velocity = CUDA.zeros(SVector{D, T}, nb),
                        slots = compact_ghosts isa Val{true} ? BoundarySlot : nothing,
                    )
                end
                launch_isph_wall_velocity!(
                    bdata, Position, Velocity, GhostPoints, GhostNormals, GhostIndex,
                    ParticleType, CellStart, grid, SimKernel, SimConstants;
                    boundary_mode, compact_ghosts, GroupMarker, prescribed_motion,
                    prepared, coefficient_slot, fraction, step, floating_state, periodicity,
                    partitioned, fastmath, always_inline,
                    active_owners = active_ghosts, owner_launch_cap = ghost_launch_cap, threads,
                )
                active_bdata = bdata
            elseif boundary_data !== nothing
                active_bdata = boundary_data
            else
                throw(ArgumentError("$(typeof(boundary_mode)) viscous ghost-velocity mirroring requires either precomputed boundary_data or GhostPoints, GhostNormals, and GhostIndex."))
            end
        end
    elseif boundary_mode isa NoMDBC && boundary_data !== nothing
        active_bdata = boundary_data
    end
    fm = _use_fastmath(fastmath, T)
    if visc isa LaminarSPS && length(ws.strain_rate) == n && fluid_blocks > 0
        cs_dx2 = T((Float64(visc.SmagorinskyConstant) * Float64(SimConstants.dx))^2)
        @cuda always_inline=always_inline fastmath=fm threads=threads blocks=fluid_blocks isph_sps_strain_kernel!(
            ws.strain_rate, Position, Velocity, ParticleType, GroupMarker, CellStart,
            WallCellStart, WallRowMask, partitioned ? n_fluid_dev : nothing, grid,
            SimKernel, T(SimConstants.m₀), T(SimConstants.ρ₀), cs_dx2, active_bdata, open_cfg, periodicity,
        )
    end
    grav = _gravity_vec(Val(D), T, T(SimConstants.g))
    vscale = T(viscous_scale)
    clip_val = Val(sph_clip && D == 3 && periodicity === nothing)
    if partitioned
        if fluid_blocks > 0
            @cuda always_inline=always_inline fastmath=fm threads=threads blocks=fluid_blocks isph_viscous_kernel!(
                Acc, Position, Velocity, ParticleType, GroupMarker, CellStart,
                WallCellStart, WallRowMask, n_fluid_dev, grid, SimKernel, visc,
                ws.strain_rate, T(SimConstants.m₀), T(SimConstants.ρ₀), T(SimConstants.c₀), T(SimConstants.dx),
                grav, boundary_forces, active_bdata, open_cfg, periodicity, vscale, Val(1), clip_val,
            )
        end
        if has_active_walls || boundary_forces
            launch_nw = (0 <= n_fluid <= n) ? (n - n_fluid) : n
            if launch_nw > 0
                @cuda always_inline=always_inline fastmath=fm threads=threads blocks=cld(launch_nw, threads) isph_viscous_kernel!(
                    Acc, Position, Velocity, ParticleType, GroupMarker, CellStart,
                    WallCellStart, WallRowMask, n_fluid_dev, grid, SimKernel, visc,
                    ws.strain_rate, T(SimConstants.m₀), T(SimConstants.ρ₀), T(SimConstants.c₀), T(SimConstants.dx),
                    grav, boundary_forces, active_bdata, open_cfg, periodicity, one(T), Val(2), clip_val,
                )
            end
        end
    else
        @cuda always_inline=always_inline fastmath=fm threads=threads blocks=cld(n, threads) isph_viscous_kernel!(
            Acc, Position, Velocity, ParticleType, GroupMarker, CellStart,
            nothing, nothing, nothing, grid, SimKernel, visc,
            ws.strain_rate, T(SimConstants.m₀), T(SimConstants.ρ₀), T(SimConstants.c₀), T(SimConstants.dx),
            grav, boundary_forces, active_bdata, open_cfg, periodicity, vscale, Val(0), clip_val,
        )
    end
    return active_bdata
end

# Implicit viscous predictor (θ-method): solves the diagonally dominant SPD system
# (I + θ ν Δt (-L)) v* = vⁿ + Δt (a_nonvisc + (1 - θ) ν L vⁿ) at xⁿ with fixed Jacobi sweeps,
# then updates fluid Acceleration = (v* - vⁿ)/Δt and Position = wrap(xⁿ + Δt v*).
function isph_implicit_viscous_rhs_kernel!(
    VelRHS::CuDeviceVector{SVector{D, T}},
    Velocity::AbstractVector{SVector{D, T}},
    Acc::AbstractVector{SVector{D, T}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    n_fluid_dev,
    dt::T,
    open_cfg,
) where {D, T}
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, (length(Velocity) % Int32))
    i <= n_lim || return nothing
    @inbounds begin
        if n_fluid_dev === nothing || open_cfg !== nothing
            Int32(ParticleType[i]) == Int32(Fluid) || return nothing
        end
        grpi = _group_at(GroupMarker, i)
        if _is_inlet_buffer(open_cfg, grpi)
            VelRHS[i] = _inlet_velocity(open_cfg, Val(D), T)
        elseif _is_outlet_buffer(open_cfg, grpi)
            VelRHS[i] = Velocity[i]
        else
            VelRHS[i] = Velocity[i] + dt * Acc[i]
        end
    end
    return nothing
end

function isph_implicit_viscous_jacobi_kernel!(
    VelOut::CuDeviceVector{SVector{D, T}},
    VelIn::CuDeviceVector{SVector{D, T}},
    WallVel::CuDeviceVector{SVector{D, T}},
    VelRHS::CuDeviceVector{SVector{D, T}},
    Position::CuDeviceVector{SVector{D, TP}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    CellStart::CuDeviceVector{Int32},
    WallCellStart,
    WallRowMask,
    n_fluid_dev,
    gridarg,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    theta_nu_dt_neg2_vol0::T,
    boundary_data,
    open_cfg,
    per,
    ::Val{Partitioned},
    ::Val{SphClip},
) where {D, T, TP, Partitioned, SphClip}
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, (length(Position) % Int32))
    i <= n_lim || return nothing
    @inbounds begin
        if !Partitioned
            Int32(ParticleType[i]) == Int32(Fluid) || return nothing
        end
        if open_cfg !== nothing && !_is_interior_fluid(open_cfg, Int32(Fluid), _group_at(GroupMarker, i))
            VelOut[i] = VelRHS[i]
            return nothing
        end
        xi = Position[i]
        grid = load_grid(gridarg)
        R = typeof(grid).parameters[2]
        fz_start = Partitioned ? Int32(1) : (CellStart[Int32(2)] + Int32(1))
        H_p = TP(SimKernel.H)
        Hinv_p = TP(SimKernel.H⁻¹)
        inv_s = bin_scale(grid, Hinv_p)
        use_clip = SphClip && (D == 3) && (per === nothing)
        clip_δ = use_clip ? clip_overflow(gridarg, T) : zero(T)
        s = use_clip ? cell_size(grid, SimKernel.H) : zero(T)
        nx = grid.dims[1]
        ny = D == 3 ? grid.dims[2] : Int32(1)
        dz_lo = D == 3 ? Int32(-R) : Int32(0)
        dz_hi = D == 3 ? Int32(R) : Int32(0)
        w_sum = zero(T)
        wv_sum = zero(SVector{D, T})
        nimg = _periodic_shift_count(per)
        for img in Int32(1):nimg
            ok, sh = _periodic_shift(xi, H_p, per, img)
            ok || continue
            xq = xi + sh
            cg = cell_coords(xq, inv_s)
            c = linear_cell(grid, cg)
            rel = use_clip ? SVector{D, T}(xq - cell_anchor(cg, s, TP)) : zero(SVector{D, T})
            rel_ok = use_clip ? _rel_finite(rel) : false
            for dz in dz_lo:dz_hi
                r_z², ok_dz = use_clip ? _ppe_sph_clip_dz_r2(rel, rel_ok, s, SimKernel, dz, clip_δ) : (zero(T), false)
                zoff = dz * ny
                for dy in Int32(-R):Int32(R)
                    rowoff = (dy + zoff) * nx
                    if use_clip
                        dx_lo, dx_hi = _ppe_sph_clip_row_xbounds(grid, rel, rel_ok, s, SimKernel, dy, r_z², ok_dz, clip_δ)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = row_range(grid, CellStart, c, rowoff)
                    end
                    Partitioned || (jlo = max(jlo, fz_start))
                    for j in jlo:jhi
                        (img == Int32(1) && j == i) && continue
                        ptj = (Partitioned && open_cfg === nothing) ? Int32(Fluid) : Int32(ParticleType[j])
                        if !Partitioned || open_cfg !== nothing
                            ptj == Int32(Frozen) && continue
                        end
                        xij = SVector{D, T}(xq - Position[j])
                        d2 = sum(abs2, xij)
                        (zero(T) < d2 < SimKernel.H²) || continue
                        w = _ppe_pair_weight(SimKernel, xij, d2, theta_nu_dt_neg2_vol0)
                        vj = (Partitioned || ptj == Int32(Fluid)) ? VelIn[j] : _viscous_velocity(boundary_data, WallVel, ptj, j)
                        w_sum += w
                        wv_sum += w * vj
                    end
                end
            end
            if Partitioned
                WallStart = resolve_wall_cell_start(WallCellStart, grid)
                wfz = WallStart[Int32(2)] + Int32(1)
                if WallRowMask !== nothing && per === nothing
                    wmask = WallRowMask[c]
                    while wmask != zero(wmask)
                        bit = Int32(trailing_zeros(wmask))
                        wmask &= wmask - one(wmask)
                        row = wall_mask_row(grid, bit)
                        if use_clip
                            r_z², ok_dz = _ppe_sph_clip_dz_r2(rel, rel_ok, s, SimKernel, row.dz, clip_δ)
                            dx_lo, dx_hi = _ppe_sph_clip_row_xbounds(grid, rel, rel_ok, s, SimKernel, row.dy, r_z², ok_dz, clip_δ)
                            dx_lo > dx_hi && continue
                            wlo, whi = clipped_row_range(WallStart, c + row.off, dx_lo, dx_hi)
                        else
                            wlo, whi = row_range(grid, WallStart, c, row)
                        end
                        wlo = max(wlo, wfz)
                        for j in wlo:whi
                            ptj = Int32(ParticleType[j])
                            ptj == Int32(Frozen) && continue
                            xij = SVector{D, T}(xq - Position[j])
                            d2 = sum(abs2, xij)
                            (zero(T) < d2 < SimKernel.H²) || continue
                            w = _ppe_pair_weight(SimKernel, xij, d2, theta_nu_dt_neg2_vol0)
                            w_sum += w
                            wv_sum += w * _viscous_velocity(boundary_data, WallVel, ptj, j)
                        end
                    end
                else
                    for dz in dz_lo:dz_hi
                        r_z², ok_dz = use_clip ? _ppe_sph_clip_dz_r2(rel, rel_ok, s, SimKernel, dz, clip_δ) : (zero(T), false)
                        zoff = dz * ny
                        for dy in Int32(-R):Int32(R)
                            rowoff = (dy + zoff) * nx
                            if use_clip
                                dx_lo, dx_hi = _ppe_sph_clip_row_xbounds(grid, rel, rel_ok, s, SimKernel, dy, r_z², ok_dz, clip_δ)
                                dx_lo > dx_hi && continue
                                wlo, whi = clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi)
                            else
                                wlo, whi = row_range(grid, WallStart, c, rowoff)
                            end
                            wlo = max(wlo, wfz)
                            for j in wlo:whi
                                ptj = Int32(ParticleType[j])
                                ptj == Int32(Frozen) && continue
                                xij = SVector{D, T}(xq - Position[j])
                                d2 = sum(abs2, xij)
                                (zero(T) < d2 < SimKernel.H²) || continue
                                w = _ppe_pair_weight(SimKernel, xij, d2, theta_nu_dt_neg2_vol0)
                                w_sum += w
                                wv_sum += w * _viscous_velocity(boundary_data, WallVel, ptj, j)
                            end
                        end
                    end
                end
            end
        end
        VelOut[i] = (VelRHS[i] + wv_sum) * inv(one(T) + w_sum)
    end
    return nothing
end

function isph_implicit_viscous_finalize_kernel!(
    Position::CuDeviceVector{SVector{D, TP}},
    Velocity::AbstractVector{SVector{D, T}},
    Acc::AbstractVector{SVector{D, T}},
    VelRHS::CuDeviceVector{SVector{D, T}},
    ParticleType::CuDeviceVector,
    GroupMarker,
    n_fluid_dev,
    dt::T,
    inv_dt::T,
    open_cfg,
    per,
) where {D, T, TP}
    i = _thread_id()
    n_lim = _target_fluid_count(n_fluid_dev, (length(Position) % Int32))
    i <= n_lim || return nothing
    @inbounds begin
        if n_fluid_dev === nothing || open_cfg !== nothing
            Int32(ParticleType[i]) == Int32(Fluid) || return nothing
        end
        grpi = _group_at(GroupMarker, i)
        if _is_inlet_buffer(open_cfg, grpi)
            v_in = _inlet_velocity(open_cfg, Val(D), T)
            Velocity[i] = v_in
            Position[i] = wrap_periodic_position(Position[i] + SVector{D, TP}(dt * v_in), per)
        elseif _is_outlet_buffer(open_cfg, grpi)
            v_out = Velocity[i]
            Position[i] = wrap_periodic_position(Position[i] + SVector{D, TP}(dt * v_out), per)
        else
            v_star = Velocity[i]
            Acc[i] = Acc[i] + (v_star - VelRHS[i]) * inv_dt
            Position[i] = wrap_periodic_position(Position[i] + SVector{D, TP}(dt * v_star), per)
        end
    end
    return nothing
end

function launch_isph_implicit_viscous!(
    Position,
    Velocity::AbstractVector{SVector{D, T}},
    Acc::AbstractVector{SVector{D, T}},
    VelTmp::CuVector{SVector{D, T}},
    VelRHS::CuVector{SVector{D, T}},
    ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, SimConstants, nu::Real,
    theta::Real, dt::T, n_iters::Int;
    GroupMarker = nothing, open_boundary = nothing, periodicity = nothing,
    WallCellStart = nothing, WallRowMask = nothing,
    n_fluid_dev = nothing, n_fluid::Int = -1,
    boundary_data = nothing,
    sph_clip::Bool = false, fastmath::Bool = true, always_inline::Bool = true,
    threads::Int = 128,
) where {D, T}
    theta_clamped = clamp(Float64(theta), 0.0, 1.0)
    if n_iters <= 0 || nu <= 0 || theta_clamped <= 0.0 || dt <= zero(T)
        return launch_isph_predictor_update!(
            Position, Velocity, Acc, ParticleType, dt;
            GroupMarker, open_boundary, periodicity, n_fluid_dev, n_fluid, threads,
        )
    end
    n = length(Position)
    partitioned = WallCellStart !== nothing && n_fluid_dev !== nothing
    launch_nf = (partitioned && 0 <= n_fluid <= n) ? n_fluid : n
    launch_nf == 0 && return nothing
    thr = _warp_threads(threads)
    fblocks = max(1, cld(launch_nf, thr))
    m0 = T(SimConstants.m₀)
    rho0 = T(SimConstants.ρ₀)
    coeff = -T(2) * T(theta_clamped) * T(nu) * dt * (m0 / rho0)
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    fm = _use_fastmath(fastmath, T)
    clip_val = Val(sph_clip && D == 3 && periodicity === nothing)
    part_val = Val(partitioned)
    @cuda threads=thr blocks=fblocks isph_implicit_viscous_rhs_kernel!(
        VelRHS, Velocity, Acc, ParticleType, GroupMarker,
        partitioned ? n_fluid_dev : nothing, dt, open_cfg,
    )
    # Ping-pong fluid entries between Velocity and VelTmp so the final iterate always lands in Velocity.
    # Wall indices of Velocity are never written and serve as read-only WallVel on every sweep.
    v_in = VelRHS
    v_out = isodd(n_iters) ? Velocity : VelTmp
    for k in 1:n_iters
        if k > 1
            v_in = v_out
            v_out = (v_out === Velocity) ? VelTmp : Velocity
        end
        @cuda always_inline=always_inline fastmath=fm threads=thr blocks=fblocks isph_implicit_viscous_jacobi_kernel!(
            v_out, v_in, Velocity, VelRHS, Position, ParticleType, GroupMarker, CellStart,
            partitioned ? WallCellStart : nothing, partitioned ? WallRowMask : nothing,
            partitioned ? n_fluid_dev : nothing,
            grid, SimKernel, coeff, boundary_data, open_cfg, periodicity, part_val, clip_val,
        )
    end
    @cuda threads=thr blocks=fblocks isph_implicit_viscous_finalize_kernel!(
        Position, Velocity, Acc, VelRHS, ParticleType, GroupMarker,
        partitioned ? n_fluid_dev : nothing, dt, inv(dt), open_cfg, periodicity,
    )
    return nothing
end

function launch_isph_predictor_update!(
    Position, Velocity, Acc, ParticleType, dt::T;
    GroupMarker = nothing, open_boundary = nothing, periodicity = nothing,
    n_fluid_dev = nothing, n_fluid::Int = -1, device_dt = nothing, trapezoidal::Bool = false, threads::Int = 128,
) where {T}
    n = length(Position)
    launch_n = (n_fluid_dev !== nothing && 0 <= n_fluid <= n) ? n_fluid : n
    launch_n == 0 && return nothing
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    @cuda threads=threads blocks=cld(launch_n, threads) isph_predictor_update_kernel!(
        Position, Velocity, Acc, ParticleType, GroupMarker, n_fluid_dev, dt, device_dt, open_cfg, periodicity, trapezoidal,
    )
    return nothing
end

function launch_isph_corrector_update!(
    Position, Velocity, AccProj, ParticleType, dt::T;
    GroupMarker = nothing, open_boundary = nothing, periodicity = nothing,
    n_fluid_dev = nothing, n_fluid::Int = -1, device_dt = nothing, threads::Int = 128,
) where {T}
    n = length(Position)
    launch_n = (n_fluid_dev !== nothing && 0 <= n_fluid <= n) ? n_fluid : n
    launch_n == 0 && return nothing
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    @cuda threads=threads blocks=cld(launch_n, threads) isph_corrector_update_kernel!(
        Position, Velocity, AccProj, ParticleType, GroupMarker, n_fluid_dev, dt, device_dt, open_cfg, periodicity,
    )
    return nothing
end

function launch_ppe_geometric_free_surface!(
    ws::PPEWorkspace{T}, Position, ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, m0::T, rho0::T;
    lambda_low::Real = 0.20, lambda_high::Real = 0.75,
    GroupMarker = nothing, open_boundary = nothing,
    periodicity = nothing,
    WallCellStart = nothing, WallRowMask = nothing, CellID = nothing,
    n_fluid_dev = nothing, n_fluid::Int = -1,
    sph_clip::Bool = false, fastmath::Bool = true, always_inline::Bool = true,
    threads::Int = 128,
) where {D, T}
    n = length(Position)
    n == 0 && return nothing
    if length(ws.lambda_min) < n
        ws.lambda_min = CUDA.ones(T, n)
    end
    if length(ws.fs_normal) < D * n
        ws.fs_normal = CUDA.zeros(T, D * n)
    end
    partitioned = WallCellStart !== nothing && n_fluid_dev !== nothing
    launch_n = (partitioned && 0 <= n_fluid <= n) ? n_fluid : n
    launch_n == 0 && return nothing
    thr = _warp_threads(threads)
    vol0 = m0 / rho0
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    clip_val = Val(sph_clip && D == 3 && periodicity === nothing)
    ws_part = partitioned ? WallCellStart : nothing
    wm_part = partitioned ? WallRowMask : nothing
    nf_part = partitioned ? n_fluid_dev : nothing
    blocks = cld(launch_n, thr)
    fm = _use_fastmath(fastmath, T)
    @cuda always_inline=always_inline fastmath=fm threads=thr blocks=blocks ppe_geometric_fs_step1_kernel!(
        ws.free_surface, ws.lambda_min, ws.fs_normal, Position, ParticleType, GroupMarker,
        CellStart, ws_part, wm_part, CellID, nf_part, grid, SimKernel, vol0,
        T(lambda_low), T(lambda_high), open_cfg, periodicity, clip_val,
    )
    @cuda always_inline=always_inline fastmath=fm threads=thr blocks=blocks ppe_geometric_fs_step2_kernel!(
        ws.free_surface, ws.fs_normal, Position, ParticleType,
        CellStart, ws_part, wm_part, CellID, nf_part, grid, SimKernel, periodicity, clip_val,
    )
    return nothing
end

function launch_ppe_rhs!(
    ws::PPEWorkspace{T}, Position, Velocity, ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, m0::T, rho0::T, dt::T;
    Density = ws.b, free_surface::Bool = false, precomputed_fs::Bool = false,
    free_surface_threshold::Real = 0.75,
    density_invariant::Bool = false, density_relaxation::Real = 0.01,
    kernel_gradient_renormalization::Bool = false,
    renormalization_min_eigenvalue::Real = 0.25,
    update_density::Bool = false, g::Real = zero(T),
    GroupMarker = nothing, open_boundary = nothing,
    periodicity = nothing,
    WallCellStart = nothing, WallRowMask = nothing, CellID = nothing,
    n_fluid_dev = nothing, n_fluid::Int = -1,
    sph_clip::Bool = false, fastmath::Bool = true, always_inline::Bool = true,
    accumulate_stats::Bool = false,
    incremental::Bool = false,
    geo_fs::Bool = false,
    lambda_low::Real = 0.20,
    lambda_high::Real = 0.75,
    wall_stamp = nothing,
    stamp_val::Int32 = Int32(0),
    device_dt = nothing,
    step_f64 = nothing,
    step_i32 = nothing,
    mirror_wall_velocity::Bool = false,
    _row_masks = nothing,
    _initial_apply = nothing,
    threads::Int = 128,
) where {D, T}
    (isfinite(renormalization_min_eigenvalue) && renormalization_min_eigenvalue > 0) ||
        throw(ArgumentError("ISPH renormalization_min_eigenvalue must be finite and positive, got $renormalization_min_eigenvalue"))
    n = length(Position)
    partitioned = WallCellStart !== nothing && n_fluid_dev !== nothing
    launch_n = (partitioned && 0 <= n_fluid <= n) ? n_fluid : n
    launch_n == 0 && return nothing
    thr = _warp_threads(threads)
    g_T = T(g)
    grav = _gravity_vec(Val(D), T, g_T)
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    fm = _use_fastmath(fastmath, T)
    clip_val = Val(sph_clip && D == 3 && periodicity === nothing)
    renorm_val = Val(kernel_gradient_renormalization)
    min_eig_T = T(renormalization_min_eigenvalue)
    dt_arg = device_dt === nothing ? dt : zero(T)
    inv_dt_arg = device_dt === nothing ? inv(dt) : one(T)
    if geo_fs
        if length(ws.lambda_min) < n
            ws.lambda_min = CUDA.ones(T, n)
        end
        if length(ws.fs_normal) < D * n
            ws.fs_normal = CUDA.zeros(T, D * n)
        end
    end
    @cuda always_inline=always_inline fastmath=fm threads=thr blocks=cld(launch_n, thr) ppe_rhs_kernel!(
        ws.b, ws.diag, ws.free_surface, Density, Position, Velocity, ParticleType, GroupMarker,
        CellStart, partitioned ? WallCellStart : nothing, partitioned ? WallRowMask : nothing,
        CellID, partitioned ? n_fluid_dev : nothing, grid, SimKernel, m0, rho0, dt_arg, inv_dt_arg,
        g_T, grav, free_surface, precomputed_fs, T(free_surface_threshold), density_invariant,
        T(density_relaxation), update_density, open_cfg, periodicity,
        accumulate_stats ? ws.pcg_scalars : nothing,
        accumulate_stats ? ws.pcg_flags : nothing,
        clip_val, renorm_val, min_eig_T, incremental,
        geo_fs ? Val(true) : Val(false),
        geo_fs ? ws.lambda_min : nothing,
        geo_fs ? ws.fs_normal : nothing,
        geo_fs ? T(lambda_low) : zero(T),
        geo_fs ? T(lambda_high) : zero(T),
        wall_stamp, stamp_val,
        device_dt,
        step_f64,
        step_i32,
        mirror_wall_velocity,
        _row_masks,
        _initial_apply,
    )
    return nothing
end

function launch_ppe_apply!(
    y, x, ws::PPEWorkspace{T}, Position, ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, m0::T, rho0::T;
    gauge::T = T(1e-6), free_surface::Bool = false,
    GroupMarker = nothing, open_boundary = nothing,
    periodicity = nothing,
    CellID = nothing, n_fluid_dev = nothing, n_fluid::Int = -1,
    partitioned::Bool = (n_fluid_dev !== nothing),
    sph_clip::Bool = false, fastmath::Bool = true, always_inline::Bool = true,
    use_device_state::Bool = false,
    threads::Int = 128,
) where {D, T}
    n = length(Position)
    launch_n = (partitioned && 0 <= n_fluid <= n) ? n_fluid : n
    launch_n == 0 && return nothing
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    neg2_vol0 = -T(2) * (m0 / rho0)
    fm = _use_fastmath(fastmath, T)
    clip_val = Val(sph_clip && D == 3 && periodicity === nothing)
    @cuda always_inline=always_inline fastmath=fm threads=threads blocks=cld(launch_n, threads) ppe_apply_kernel!(
        y, x, ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
        partitioned ? n_fluid_dev : nothing, grid, SimKernel, neg2_vol0, gauge, free_surface,
        open_cfg, periodicity,
        use_device_state ? ws.pcg_scalars : nothing,
        use_device_state ? ws.pcg_flags : nothing,
        Val(partitioned), clip_val,
    )
    return nothing
end

# Backward-compatible 9-arg signature without `ws` (used by standalone callers)
function launch_ppe_apply!(
    y, x, Position, ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, m0::T, rho0::T;
    gauge::T = T(1e-6), GroupMarker = nothing, open_boundary = nothing,
    periodicity = nothing, fastmath::Bool = true, always_inline::Bool = true,
    threads::Int = 128,
) where {D, T}
    n = length(Position)
    dummy_fs = CUDA.zeros(UInt8, n)
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    neg2_vol0 = -T(2) * (m0 / rho0)
    fm = _use_fastmath(fastmath, T)
    @cuda always_inline=always_inline fastmath=fm threads=threads blocks=cld(n, threads) ppe_apply_kernel!(
        y, x, dummy_fs, Position, ParticleType, GroupMarker, CellStart, nothing, nothing, grid,
        SimKernel, neg2_vol0, gauge, false, open_cfg, periodicity, nothing, nothing,
        Val(false), Val(false),
    )
    return nothing
end

function launch_isph_open_inlet_pressure!(
    Pressure, Position, ParticleType, GroupMarker, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, SimConstants, open_boundary;
    clamp_negative::Bool = false, n_fluid_dev = nothing, n_fluid::Int = -1,
    partitioned::Bool = (n_fluid_dev !== nothing),
    fastmath::Bool = true, always_inline::Bool = true, threads::Int = 128,
) where {D, T}
    open_boundary === nothing && return nothing
    flow = hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary
    n = length(Position)
    launch_n = (partitioned && 0 <= n_fluid <= n) ? n_fluid : n
    launch_n == 0 && return nothing
    g_T = T(SimConstants.g)
    grav = _gravity_vec(Val(D), T, g_T)
    fm = _use_fastmath(fastmath, T)
    @cuda always_inline=always_inline fastmath=fm threads=threads blocks=cld(launch_n, threads) isph_open_inlet_pressure_kernel!(
        Pressure, Position, ParticleType, GroupMarker, CellStart,
        partitioned ? n_fluid_dev : nothing, grid, SimKernel,
        T(SimConstants.ρ₀), g_T, grav, clamp_negative, flow, Val(partitioned),
    )
    return nothing
end

function launch_isph_open_boundary_values!(
    Velocity, Pressure, Position, ParticleType, GroupMarker, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, SimConstants, open_boundary;
    partitioned::Bool = false, fastmath::Bool = true, always_inline::Bool = true,
    threads::Int = 128,
) where {D, T}
    open_boundary === nothing && return nothing
    flow = hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary
    n = length(Position)
    fm = _use_fastmath(fastmath, T)
    @cuda always_inline=always_inline fastmath=fm threads=threads blocks=cld(n, threads) isph_open_boundary_values_kernel!(
        Velocity, Pressure, Position, ParticleType, GroupMarker, CellStart, grid, SimKernel,
        T(SimConstants.ρ₀), T(SimConstants.g), flow, Val(partitioned),
    )
    return nothing
end

function launch_adami_wall_pressure!(
    Pressure, Position, ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, SimConstants;
    clamp_negative::Bool = false, periodicity = nothing,
    WallAcceleration = nothing,
    Velocity = nothing, GroupMarker = nothing, step = nothing,
    motion = nothing, prescribed_motion = nothing,
    prepared::Bool = false, coefficient_slot::Integer = 1, fraction::Real = 0.0,
    floating_state = nothing,
    CellID = nothing, n_fluid_dev = nothing, n_fluid::Int = -1,
    partitioned::Bool = (n_fluid_dev !== nothing),
    sph_clip::Bool = false, fastmath::Bool = true, always_inline::Bool = true,
    wall_stamp = nothing, stamp_val::Int32 = Int32(0),
    active_walls = nothing, wall_launch_cap::Int = 0,
    threads::Int = 128,
) where {D, T}
    n = length(Position)
    if WallAcceleration !== nothing && length(WallAcceleration) != n
        throw(DimensionMismatch("WallAcceleration length ($(length(WallAcceleration))) must match particle count ($n)"))
    end
    active_motion = (motion !== nothing && (!hasproperty(motion, :active) || motion.active)) ? motion : nothing
    if active_motion !== nothing && (step === nothing || Velocity === nothing || GroupMarker === nothing)
        throw(ArgumentError("motion wall acceleration in launch_adami_wall_pressure! requires `step`, `Velocity`, and `GroupMarker`"))
    end
    if !prepared && prescribed_motion !== nothing
        step === nothing && throw(ArgumentError("Unprepared prescribed_motion in launch_adami_wall_pressure! requires `step`"))
        prepare_prescribed_mdbc!(prescribed_motion, step, Float64(fraction))
    end
    use_active = active_walls !== nothing && wall_launch_cap > 0
    launch_n = use_active ? wall_launch_cap : ((partitioned && 0 <= n_fluid <= n) ? (n - n_fluid) : n)
    launch_n == 0 && return nothing
    slot = Int32(prepared ? coefficient_slot : 1)
    eff_step = (step === nothing && floating_state !== nothing) ? HostStep(zero(T), 0.0) : step
    grav = _gravity_vec(Val(D), T, T(SimConstants.g))
    clip_val = Val(sph_clip && D == 3 && periodicity === nothing)
    fm = _use_fastmath(fastmath, T)
    @cuda always_inline=always_inline fastmath=fm threads=threads blocks=cld(launch_n, threads) adami_wall_pressure_kernel!(
        Pressure, Position, ParticleType, CellStart, CellID,
        partitioned ? n_fluid_dev : nothing, grid, SimKernel,
        T(SimConstants.ρ₀), grav, clamp_negative,
        WallAcceleration, Velocity, GroupMarker, eff_step,
        active_motion, prescribed_motion, slot, floating_state, periodicity,
        Val(partitioned), clip_val, wall_stamp, stamp_val,
        use_active ? active_walls : nothing,
    )
    return nothing
end

function launch_ppe_project!(
    AccProj, Pressure, Position, ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, m0::T, rho0::T;
    AccTotal = AccProj, pressure_gradient::Symbol = :symmetric,
    boundary_pressure_bc::Symbol = :neumann,
    kernel_gradient_renormalization::Bool = false,
    renormalization_min_eigenvalue::Real = 0.25,
    boundary_forces::Bool = false,
    accumulate_total::Bool = false, GroupMarker = nothing, open_boundary = nothing,
    periodicity = nothing,
    WallCellStart = nothing, WallRowMask = nothing, CellID = nothing,
    n_fluid_dev = nothing, n_fluid::Int = -1,
    has_active_walls::Bool = true,
    fluid_only::Bool = false,
    wall_only::Bool = false,
    free_surface_mask = nothing,
    _row_masks = nothing,
    sph_clip::Bool = false, fastmath::Bool = true, always_inline::Bool = true,
    threads::Int = 128,
) where {D, T}
    (isfinite(renormalization_min_eigenvalue) && renormalization_min_eigenvalue > 0) ||
        throw(ArgumentError("ISPH renormalization_min_eigenvalue must be finite and positive, got $renormalization_min_eigenvalue"))
    n = length(Position)
    partitioned = WallCellStart !== nothing && n_fluid_dev !== nothing
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    fm = _use_fastmath(fastmath, T)
    clip_val = Val(sph_clip && D == 3 && periodicity === nothing)
    renorm_val = Val(kernel_gradient_renormalization)
    min_eig_T = T(renormalization_min_eigenvalue)
    if partitioned
        if !wall_only
            launch_nf = (0 <= n_fluid <= n) ? n_fluid : n
            if launch_nf > 0
                @cuda always_inline=always_inline fastmath=fm threads=threads blocks=cld(launch_nf, threads) ppe_project_kernel!(
                    AccProj, AccTotal, Pressure, Position, ParticleType, GroupMarker, CellStart,
                    WallCellStart, WallRowMask, CellID, n_fluid_dev, grid,
                    SimKernel, m0, rho0, pressure_gradient === :difference,
                    boundary_pressure_bc === :adami, boundary_forces, accumulate_total, open_cfg, periodicity,
                    Val(1), clip_val, renorm_val, min_eig_T, free_surface_mask, _row_masks,
                )
            end
        end
        if !fluid_only && (has_active_walls || boundary_forces)
            launch_nw = (0 <= n_fluid <= n) ? (n - n_fluid) : n
            if launch_nw > 0
                @cuda always_inline=always_inline fastmath=fm threads=threads blocks=cld(launch_nw, threads) ppe_project_kernel!(
                    AccProj, AccTotal, Pressure, Position, ParticleType, GroupMarker, CellStart,
                    WallCellStart, WallRowMask, CellID, n_fluid_dev, grid,
                    SimKernel, m0, rho0, pressure_gradient === :difference,
                    boundary_pressure_bc === :adami, boundary_forces, accumulate_total, open_cfg, periodicity,
                    Val(2), clip_val, Val(false), min_eig_T, nothing,
                )
            end
        end
    else
        mode_val = fluid_only ? Val(1) : (wall_only ? Val(2) : Val(0))
        r_val = wall_only ? Val(false) : renorm_val
        fs_arg = wall_only ? nothing : free_surface_mask
        @cuda always_inline=always_inline fastmath=fm threads=threads blocks=cld(n, threads) ppe_project_kernel!(
            AccProj, AccTotal, Pressure, Position, ParticleType, GroupMarker, CellStart,
            nothing, nothing, CellID, nothing, grid,
            SimKernel, m0, rho0, pressure_gradient === :difference,
            boundary_pressure_bc === :adami, boundary_forces, accumulate_total, open_cfg, periodicity,
            mode_val, clip_val, r_val, min_eig_T, fs_arg,
        )
    end
    return nothing
end

"""
    launch_isph_shift!(Shift, VelShift, ws, Position, Velocity, ParticleType,
                       CellStart, grid, SimKernel, m0, rho0, shift_coeff, max_shift;
                       free_surface = false, velocity_correction = true,
                       wall_normal_projection = true, GroupMarker = nothing,
                       open_boundary = nothing, periodicity = nothing,
                       WallCellStart = nothing, WallRowMask = nothing,
                       n_fluid_dev = nothing, n_fluid = -1,
                       fastmath = true, always_inline = true, threads = 128)

Compute and apply 2nd-order accurate Lind et al. (2012) Fickian particle
shifting for ISPH fluid particles: shifts `Position` by `δxᵢ = -shift_coeff ∇Cᵢ`
(zeroed on free-surface particles when `free_surface = true`, with
clearance-aware solid wall-normal projection near boundary particles when
`wall_normal_projection = true` so inward normal shifting cannot cross inside
nominal wall clearance `Δx = (m₀/ρ₀)^(1/D)`, and magnitude clamping
`‖δxᵢ‖ ≤ max_shift`) and remaps `Velocity` via the 1st-order Taylor expansion
`vᵢ ← vᵢ + (∇vᵢ) ⋅ δxᵢ` using the Bonet-Lok renormalized gradient `Gᵢ Bᵢ⁻¹`
when well-conditioned (2nd-order `O(‖δxᵢ‖²)` accurate).
"""
function launch_isph_shift!(
    Shift, VelShift, ws::PPEWorkspace{T}, Position, Velocity, ParticleType, CellStart, grid,
    SimKernel::SPHKernelInstance{<:Any, D, T}, m0::T, rho0::T, shift_coeff::T, max_shift::T;
    free_surface::Bool = false,
    velocity_correction::Bool = true,
    wall_normal_projection::Bool = true,
    _overflow = nothing,
    GroupMarker = nothing,
    open_boundary = nothing,
    periodicity = nothing,
    WallCellStart = nothing,
    WallRowMask = nothing,
    n_fluid_dev = nothing,
    n_fluid::Int = -1,
    sph_clip::Bool = false,
    fastmath::Bool = true,
    always_inline::Bool = true,
    threads::Int = 128,
) where {D, T}
    n = length(Position)
    partitioned = WallCellStart !== nothing && n_fluid_dev !== nothing
    launch_n = (partitioned && 0 <= n_fluid <= n) ? n_fluid : n
    launch_n == 0 && return nothing
    blocks = cld(launch_n, threads)
    vol0_f64 = Float64(m0) / Float64(rho0)
    dx_nom = T(D == 2 ? sqrt(vol0_f64) : cbrt(vol0_f64))
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    vel_arg = (velocity_correction && Velocity !== nothing) ? Velocity : nothing
    vshift_arg = vel_arg === nothing ? nothing : (VelShift === nothing ? similar(Velocity) : VelShift)
    fm = _use_fastmath(fastmath, T)
    clip_val = Val(sph_clip && D == 3 && periodicity === nothing)
    @cuda always_inline=always_inline fastmath=fm threads=threads blocks=blocks isph_shift_kernel!(
        Shift, vshift_arg, ws.free_surface, Position, vel_arg, ParticleType, GroupMarker, CellStart,
        partitioned ? WallCellStart : nothing, partitioned ? WallRowMask : nothing,
        partitioned ? n_fluid_dev : nothing, grid,
        SimKernel, m0, rho0, dx_nom, shift_coeff, max_shift, free_surface, wall_normal_projection,
        open_cfg, periodicity, clip_val,
    )
    apply_blocks = _overflow === nothing ? blocks : cld(max(launch_n, _overflow.n), threads)
    @cuda threads=threads blocks=apply_blocks isph_apply_shift_kernel!(
        Position, vel_arg, Shift, vshift_arg, ParticleType, GroupMarker,
        partitioned ? n_fluid_dev : nothing, open_cfg, periodicity, _overflow,
    )
    return nothing
end

# Backward-compatible 11-arg signature without positional `VelShift`/`Velocity`.
function launch_isph_shift!(
    Shift, ws::PPEWorkspace{T}, Position, ParticleType, CellStart, grid,
    SimKernel, m0::T, rho0::T, shift_coeff::T, max_shift::T;
    Velocity = nothing,
    VelShift = nothing,
    free_surface::Bool = false,
    velocity_correction::Bool = Velocity !== nothing,
    wall_normal_projection::Bool = true,
    GroupMarker = nothing,
    open_boundary = nothing,
    periodicity = nothing,
    WallCellStart = nothing,
    WallRowMask = nothing,
    n_fluid_dev = nothing,
    n_fluid::Int = -1,
    sph_clip::Bool = false,
    fastmath::Bool = true,
    always_inline::Bool = true,
    threads::Int = 128,
) where {T}
    return launch_isph_shift!(
        Shift, VelShift, ws, Position, Velocity, ParticleType, CellStart, grid,
        SimKernel, m0, rho0, shift_coeff, max_shift;
        free_surface, velocity_correction, wall_normal_projection, GroupMarker, open_boundary,
        periodicity, WallCellStart, WallRowMask, n_fluid_dev, n_fluid, sph_clip, fastmath, always_inline, threads,
    )
end

function _store_mg_meta_kernel!(meta_dev::CuDeviceVector{CoarseGridMeta{D}}, meta::CoarseGridMeta{D}) where {D}
    @inbounds meta_dev[1] = meta
    return nothing
end

function _compute_coarse_periodic(
    g::CellGrid{D, R, Rx}, dims::NTuple{D, Int32}, step::NTuple{D, Int32}, per, H::Real,
) where {D, R, Rx}
    if per === nothing
        return ntuple(_ -> false, Val(D)), ntuple(_ -> Int32(0), Val(D))
    elseif per isa PeriodicBox{D}
        p = ntuple(d -> dims[d] >= Int32(3), Val(D))
        return p, ntuple(_ -> Int32(0), Val(D))
    elseif per isa PeriodicBoundary{D}
        ax = Int(per.axis)
        p = ntuple(d -> d == ax && dims[d] >= Int32(3), Val(D))
        # Fine cell sizes: H/Rx along x (d == 1), H/R along y,z (d >= 2).
        coarse_h = ntuple(d -> Float64(H) * Float64(step[d]) / Float64(d == 1 ? Rx : R), Val(D))
        sh = ntuple(d -> (d == ax || !p[ax]) ? Int32(0) : round(Int32, Float64(per.translation[d]) / coarse_h[d]), Val(D))
        return p, sh
    else
        return ntuple(_ -> false, Val(D)), ntuple(_ -> Int32(0), Val(D))
    end
end

function _compute_coarse_meta(g::CellGrid{D, R, Rx}, ::Type{T}, mg_stride::Int, per = nothing, H::Real = one(T)) where {D, R, Rx, T}
    ad1 = max(1, Int(g.dims[1]) - 2 * Rx)
    ad2 = max(1, Int(g.dims[2]) - 2 * R)
    if D == 2
        cap = Int(_mg_sb_cap(T))
        nc1 = cld(ad1, Rx) * cld(ad2, R)
        S = if mg_stride > 0
            mg_stride
        elseif nc1 <= cap
            1
        elseif cld(ad1, 2 * Rx) * cld(ad2, 2 * R) <= cap
            2
        else
            4
        end
        step = (Int32(S * Rx), Int32(S * R))
        sh = (_pow2_shift(step[1]), _pow2_shift(step[2]))
        dims = (Int32(cld(ad1, Int(step[1]))), Int32(cld(ad2, Int(step[2]))))
        p_flags, s_shift = _compute_coarse_periodic(g, dims, step, per, H)
        return _make_coarse_meta(step, sh, dims, p_flags, s_shift)
    else
        ad3 = max(1, Int(g.dims[3]) - 2 * R)
        nc1 = cld(ad1, Rx) * cld(ad2, R) * cld(ad3, R)
        # In 3D, S = 1 already aggregates ~27-64 particles/cell; keep S = 1 up to 8192
        # coarse cells (covering ~250k-500k fluid particles) before switching to S = 2.
        S = mg_stride > 0 ? mg_stride : (nc1 <= 8192 ? 1 : 2)
        step = (Int32(S * Rx), Int32(S * R), Int32(S * R))
        sh = (_pow2_shift(step[1]), _pow2_shift(step[2]), _pow2_shift(step[3]))
        dims = (Int32(cld(ad1, Int(step[1]))), Int32(cld(ad2, Int(step[2]))), Int32(cld(ad3, Int(step[3]))))
        p_flags, s_shift = _compute_coarse_periodic(g, dims, step, per, H)
        return _make_coarse_meta(step, sh, dims, p_flags, s_shift)
    end
end

function _enqueue_chebyshev_apply!(
    ws::PPEWorkspace{T}, Position, ParticleType, GroupMarker, CellStart, CellID,
    nf_dev, grid, SimKernel, neg2_vol0::T, open_cfg, periodicity,
    scalars, flags, ::Val{TargetBank}, ::Val{InitD},
    ::Val{Partitioned}, ::Val{SphClip},
    fastmath::Bool, always_inline::Bool, thr::Int, fblocks::Int,
    cheb_degree::Int, cheb_alpha::T, cheb_beta::T,
) where {T, TargetBank, InitD, Partitioned, SphClip}
    theta = T(0.5) * (cheb_beta + cheb_alpha)
    delta = T(0.5) * (cheb_beta - cheb_alpha)
    sigma1 = theta / delta
    rho_prev = inv(sigma1)
    nsteps = max(2, cheb_degree)
    for s in 1:(nsteps - 1)
        rho_k = inv(T(2) * sigma1 - rho_prev)
        γ = rho_k * rho_prev
        ω = T(2) * rho_k / delta
        rho_prev = rho_k
        @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_kernel!(
            ws.Ad, ws.z, ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
            nf_dev, grid, SimKernel, neg2_vol0, zero(T), false, open_cfg, periodicity,
            scalars, flags, Val(Partitioned), Val(SphClip),
        )
        if s < nsteps - 1
            @cuda threads=thr blocks=fblocks cheb_step_kernel!(
                ws.z, ws.cheb_aux, ws.r, ws.Ad, ws.inv_diag, γ, ω, nf_dev, flags,
            )
        else
            @cuda threads=thr blocks=fblocks cheb_step_final_dot_kernel!(
                ws.z, ws.d, ws.cheb_aux, ws.r, ws.Ad, ws.inv_diag, γ, ω,
                nf_dev, scalars, flags, Val(TargetBank), Val(InitD),
            )
        end
    end
    return nothing
end

function _enqueue_mg_coarse_solve!(
    mg::CoarseGridWorkspace{D, T}, flags,
    mg_single_block::Bool, mg_blocks::Int,
    mg_coarse_iters::Int, alpha_c::T, beta_c::T,
    fastmath::Bool = false,
) where {D, T}
    off_stride = Int32(mg.capacity)
    fm = _use_fastmath(fastmath, T)
    if mg_single_block
        cap_val = Val(Int(_mg_sb_cap(T)))
        @cuda always_inline=true fastmath=fm threads=512 blocks=1 mg_coarse_solve_singleblock_kernel!(
            mg.u_c, mg.r_c, mg.diag, mg.inv_diag, mg.off, mg.meta_dev, off_stride,
            alpha_c, beta_c, Int32(mg_coarse_iters), flags, cap_val,
        )
    else
        theta = T(0.5) * (beta_c + alpha_c)
        delta = T(0.5) * (beta_c - alpha_c)
        inv_theta = inv(theta)
        sigma1 = theta / delta
        rho_prev = inv(sigma1)
        steps = max(0, mg_coarse_iters - 1)
        start_alt = isodd(steps)
        u_cur = start_alt ? mg.u_alt : mg.u_c
        u_nxt = start_alt ? mg.u_c : mg.u_alt
        @cuda threads=128 blocks=mg_blocks mg_cheb_init_kernel!(
            u_cur, mg.p_c, mg.r_c, mg.inv_diag, mg.meta_dev, inv_theta, flags,
        )
        for _ in 1:steps
            rho_k = inv(T(2) * sigma1 - rho_prev)
            γ = rho_k * rho_prev
            ω = T(2) * rho_k / delta
            rho_prev = rho_k
            @cuda always_inline=true fastmath=fm threads=128 blocks=mg_blocks mg_cheb_step_fused_kernel!(
                u_nxt, mg.p_c, u_cur, mg.r_c, mg.diag, mg.inv_diag, mg.off, mg.meta_dev, off_stride,
                γ, ω, flags,
            )
            u_cur, u_nxt = u_nxt, u_cur
        end
    end
    return nothing
end

function _enqueue_pcg_iter!(
    Pressure::CuVector{T}, ws::PPEWorkspace{T}, Position, ParticleType, GroupMarker,
    CellStart, CellID, nf_dev, grid, SimKernel, neg2_vol0::T, open_cfg, periodicity,
    scalars, flags, ::Val{CurBank}, ::Val{DParity}, ::Val{Partitioned}, ::Val{SphClip},
    fastmath::Bool, always_inline::Bool, thr::Int, fblocks::Int,
    precond_id::Int, cheb_degree::Int, cheb_alpha::T, cheb_beta::T,
    mg, mg_single_block::Bool, mg_blocks::Int, mg_coarse_iters::Int,
    mg_alpha::T, mg_beta::T, cache_mode::Int32, w_scale::T,
) where {T, CurBank, DParity, Partitioned, SphClip}
    nxt = _bank_next(Val(CurBank))
    d_cur  = DParity == 0 ? ws.d     : ws.d_alt
    d_prev = DParity == 0 ? ws.d_alt : ws.d
    if cache_mode == Int32(3)
        CellID = (; ids = CellID, masks = ws.row_masks)
    end
    # 1. Fused convergence check + d = z + β d_prev + SpMV + ⟨d, Ad⟩ + bank[nxt] zeroing
    if cache_mode == Int32(1)
        @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_dot_cached_kernel!(
            ws.Ad, d_cur, d_prev, ws.z, ws.diag, ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w, w_scale,
            ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
            nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
            scalars, flags, Val(CurBank), Val(Partitioned), Val(SphClip),
        )
    elseif cache_mode == Int32(2)
        @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_dot_cached_kernel!(
            ws.Ad, d_cur, d_prev, ws.z, ws.diag, ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w16, w_scale,
            ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
            nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
            scalars, flags, Val(CurBank), Val(Partitioned), Val(SphClip),
        )
    else
        @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_dot_kernel!(
            ws.Ad, d_cur, d_prev, ws.z, ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
            nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
            scalars, flags, Val(CurBank), Val(Partitioned), Val(SphClip),
        )
    end
    if precond_id == 1
        # :jacobi — fused p/r/z update + r2 & rz reductions
        @cuda threads=thr blocks=fblocks pcg_update_pr_z_kernel!(
            Pressure, ws.r, ws.z, d_cur, ws.Ad, ws.inv_diag, nf_dev, scalars, flags, Val(CurBank),
        )
    elseif precond_id == 2
        # :chebyshev — fused p/r/z0 update + Chebyshev recurrence reusing ws.Ad
        inv_theta = inv(T(0.5) * (cheb_beta + cheb_alpha))
        @cuda threads=thr blocks=fblocks pcg_update_pr_only_kernel!(
            Pressure, ws.r, ws.z, ws.cheb_aux, d_cur, ws.Ad, ws.inv_diag,
            nothing, nothing, inv_theta, nf_dev, scalars, flags, Val(CurBank), Val(1),
        )
        @cuda threads=1 blocks=1 pcg_check_residual_kernel!(scalars, flags, nxt)
        _enqueue_chebyshev_apply!(
            ws, Position, ParticleType, GroupMarker, CellStart, CellID,
            nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
            scalars, flags, nxt, Val(false), Val(Partitioned), Val(SphClip),
            fastmath, always_inline, thr, fblocks, cheb_degree, cheb_alpha, cheb_beta,
        )
    elseif precond_id == 4
        # :multigrid_additive — 1-SpMV SPD additive 2-level Schwarz (M^-1 = D^-1 + P A_c^-1 P^T)
        if !mg_single_block
            @cuda threads=128 blocks=mg_blocks mg_zero_rc_kernel!(mg.r_c, mg.meta_dev, flags)
        end
        @cuda threads=thr blocks=fblocks pcg_update_pr_only_kernel!(
            Pressure, ws.r, ws.z, nothing, d_cur, ws.Ad, ws.inv_diag,
            mg.coarse_id, mg.r_c, one(T), nf_dev, scalars, flags, Val(CurBank), Val(2),
        )
        @cuda threads=1 blocks=1 pcg_check_residual_kernel!(scalars, flags, nxt)
        _enqueue_mg_coarse_solve!(mg, flags, mg_single_block, mg_blocks, mg_coarse_iters, mg_alpha, mg_beta, fastmath)
        @cuda threads=thr blocks=fblocks pcg_mg_prolong_dot_kernel!(
            ws.z, d_cur, ws.r, ws.inv_diag, mg.coarse_id, mg.u_c,
            nf_dev, scalars, flags, nxt, Val(false),
        )
    else
        # :multigrid — symmetric multiplicative V-cycle (pre-smooth -> restrict -> coarse -> prolong -> post-smooth)
        omega = T(2) / T(3)
        if !mg_single_block
            @cuda threads=128 blocks=mg_blocks mg_zero_rc_kernel!(mg.r_c, mg.meta_dev, flags)
        end
        @cuda threads=thr blocks=fblocks pcg_update_pr_only_kernel!(
            Pressure, ws.r, ws.z, nothing, d_cur, ws.Ad, ws.inv_diag,
            nothing, nothing, omega, nf_dev, scalars, flags, Val(CurBank), Val(3),
        )
        @cuda threads=1 blocks=1 pcg_check_residual_kernel!(scalars, flags, nxt)
        if cache_mode == Int32(1)
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_cached_kernel!(
                ws.Ad, ws.z, ws.diag, ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w, w_scale,
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                scalars, flags, Val(Partitioned), Val(SphClip),
            )
        elseif cache_mode == Int32(2)
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_cached_kernel!(
                ws.Ad, ws.z, ws.diag, ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w16, w_scale,
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                scalars, flags, Val(Partitioned), Val(SphClip),
            )
        else
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_kernel!(
                ws.Ad, ws.z, ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, zero(T), false, open_cfg, periodicity,
                scalars, flags, Val(Partitioned), Val(SphClip),
            )
        end
        @cuda threads=thr blocks=fblocks mg_vcycle_restrict_kernel!(
            mg.r_c, ws.r, ws.Ad, mg.coarse_id, nf_dev, flags,
        )
        _enqueue_mg_coarse_solve!(mg, flags, mg_single_block, mg_blocks, mg_coarse_iters, mg_alpha, mg_beta, fastmath)
        @cuda threads=thr blocks=fblocks mg_vcycle_prolong_kernel!(
            ws.z, mg.coarse_id, mg.u_c, nf_dev, flags,
        )
        if cache_mode == Int32(1)
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_cached_kernel!(
                ws.Ad, ws.z, ws.diag, ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w, w_scale,
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                scalars, flags, Val(Partitioned), Val(SphClip),
            )
        elseif cache_mode == Int32(2)
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_cached_kernel!(
                ws.Ad, ws.z, ws.diag, ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w16, w_scale,
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                scalars, flags, Val(Partitioned), Val(SphClip),
            )
        else
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_kernel!(
                ws.Ad, ws.z, ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, zero(T), false, open_cfg, periodicity,
                scalars, flags, Val(Partitioned), Val(SphClip),
            )
        end
        @cuda threads=thr blocks=fblocks mg_vcycle_postsmooth_dot_kernel!(
            ws.z, d_cur, ws.r, ws.Ad, ws.inv_diag, omega,
            nf_dev, scalars, flags, nxt, Val(false),
        )
    end
    return nothing
end

include("GPUFoldedPPE.jl")
include("GPUPersistentPPE.jl")
include("GPUPressureHistory.jl")

function _enqueue_pcg_chunk!(
    Pressure::CuVector{T}, ws::PPEWorkspace{T}, Position, ParticleType, GroupMarker,
    CellStart, CellID, nf_dev, grid, SimKernel, neg2_vol0::T, open_cfg, periodicity,
    scalars, flags, chunk_size::Int, start_phase::Int,
    ::Val{Partitioned}, ::Val{SphClip},
    fastmath::Bool, always_inline::Bool, thr::Int, fblocks::Int,
    precond_id::Int, cheb_degree::Int, cheb_alpha::T, cheb_beta::T,
    mg, mg_single_block::Bool, mg_blocks::Int, mg_coarse_iters::Int,
    mg_alpha::T, mg_beta::T, cache_mode::Int32, w_scale::T,
) where {T, Partitioned, SphClip}
    if _resident_ppe_preconditioner(precond_id)
        rows = cache_mode == Int32(3) ? (; ids = CellID, masks = ws.row_masks) : CellID
        variant = precond_id == PPE_MODE.multigrid_complement ? mg.complement_diag :
            precond_id == PPE_MODE.multigrid_folded ? mg.folded_stencil : nothing
        return _launch_persistent_pcg!(Pressure, ws, Position, ParticleType, CellStart, rows, nf_dev,
            grid, SimKernel, neg2_vol0, flags, mg, mg_coarse_iters, mg_alpha, mg_beta, fastmath, Val(precond_id), variant)
    end
    for s in 0:(chunk_size - 1)
        ph = mod(start_phase + s, 6)
        if ph == 0
            _enqueue_pcg_iter!(
                Pressure, ws, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                scalars, flags, Val(0), Val(0), Val(Partitioned), Val(SphClip),
                fastmath, always_inline, thr, fblocks,
                precond_id, cheb_degree, cheb_alpha, cheb_beta,
                mg, mg_single_block, mg_blocks, mg_coarse_iters, mg_alpha, mg_beta, cache_mode, w_scale,
            )
        elseif ph == 1
            _enqueue_pcg_iter!(
                Pressure, ws, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                scalars, flags, Val(1), Val(1), Val(Partitioned), Val(SphClip),
                fastmath, always_inline, thr, fblocks,
                precond_id, cheb_degree, cheb_alpha, cheb_beta,
                mg, mg_single_block, mg_blocks, mg_coarse_iters, mg_alpha, mg_beta, cache_mode, w_scale,
            )
        elseif ph == 2
            _enqueue_pcg_iter!(
                Pressure, ws, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                scalars, flags, Val(2), Val(0), Val(Partitioned), Val(SphClip),
                fastmath, always_inline, thr, fblocks,
                precond_id, cheb_degree, cheb_alpha, cheb_beta,
                mg, mg_single_block, mg_blocks, mg_coarse_iters, mg_alpha, mg_beta, cache_mode, w_scale,
            )
        elseif ph == 3
            _enqueue_pcg_iter!(
                Pressure, ws, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                scalars, flags, Val(0), Val(1), Val(Partitioned), Val(SphClip),
                fastmath, always_inline, thr, fblocks,
                precond_id, cheb_degree, cheb_alpha, cheb_beta,
                mg, mg_single_block, mg_blocks, mg_coarse_iters, mg_alpha, mg_beta, cache_mode, w_scale,
            )
        elseif ph == 4
            _enqueue_pcg_iter!(
                Pressure, ws, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                scalars, flags, Val(1), Val(0), Val(Partitioned), Val(SphClip),
                fastmath, always_inline, thr, fblocks,
                precond_id, cheb_degree, cheb_alpha, cheb_beta,
                mg, mg_single_block, mg_blocks, mg_coarse_iters, mg_alpha, mg_beta, cache_mode, w_scale,
            )
        else
            _enqueue_pcg_iter!(
                Pressure, ws, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                scalars, flags, Val(2), Val(1), Val(Partitioned), Val(SphClip),
                fastmath, always_inline, thr, fblocks,
                precond_id, cheb_degree, cheb_alpha, cheb_beta,
                mg, mg_single_block, mg_blocks, mg_coarse_iters, mg_alpha, mg_beta, cache_mode, w_scale,
            )
        end
    end
    return nothing
end

@noinline function _enqueue_ppe_initial_pipeline!(plan)
    (;
        Pressure, ws, Position, Velocity, ParticleType, GroupMarker, CellStart, CellID,
        grid, SimKernel, m0, rho0, g_T, dt_T, device_dt, Density, open_cfg, periodicity,
        partitioned, WallCellStart, WallRowMask, nf_dev, launch_nf, free_surface,
        use_geo_fs, free_surface_threshold, density_invariant, density_relaxation,
        kernel_gradient_renormalization, renormalization_min_eigenvalue, update_density,
        incremental, use_clip, fastmath, always_inline, use_wall_stamp, stamp_arr,
        stamp_val, thr, fblocks, all_blocks, precond_id, gauge_T, mg,
        mg_single_block, mg_blocks, c_init_blocks, cmeta, store_mg_meta, need_assemble, coarse_variant,
        cache_mode, n_slices, kmax, w_scale, inv_w_scale, neg2_vol0, part_val,
        clip_val, cheb_degree, cheb_alpha, cheb_beta, eff_mg_iters, mg_alpha, mg_beta,
        zero_ad_val, _rhs_override, _diag_override, _free_surface_override, _flags_override,
        step_f64, step_i32,
    ) = plan

    @cuda threads=1 blocks=1 ppe_reset_state_kernel!(
        ws.pcg_scalars, ws.pcg_flags, Float64(plan.rtol)^2, Float64(plan.gauge), Int32(max(0, plan.maxiter)),
        step_f64,
    )
    if store_mg_meta
        @cuda threads=1 blocks=1 _store_mg_meta_kernel!(mg.meta_dev, cmeta)
    end

    # The unclipped RHS visits exactly the mask rows. Only closed Neumann
    # solves also know the gauge and all fluid pressures before preparation.
    zero_incremental_guess = incremental && plan.incremental_guess_is_zero
    build_masks = cache_mode == Int32(3) && _rhs_override === nothing && !use_geo_fs && !use_clip
    fuse_apply = build_masks && !free_surface && !zero_incremental_guess
    if _rhs_override !== nothing
        @cuda threads=thr blocks=all_blocks ppe_load_rhs_override_kernel!(
            ws.b, ws.diag, ws.free_surface,
            _rhs_override, _diag_override, _free_surface_override, _flags_override,
            ws.pcg_scalars, ws.pcg_flags,
        )
    elseif use_geo_fs
        launch_ppe_rhs!(
            ws, Position, Velocity, ParticleType, CellStart, grid, SimKernel, m0, rho0, dt_T;
            Density, free_surface = true, precomputed_fs = false,
            free_surface_threshold, density_invariant, density_relaxation,
            kernel_gradient_renormalization, renormalization_min_eigenvalue,
            update_density, g = g_T, GroupMarker, open_boundary = open_cfg, periodicity,
            WallCellStart = partitioned ? WallCellStart : nothing,
            WallRowMask = partitioned ? WallRowMask : nothing,
            CellID, n_fluid_dev = nf_dev, n_fluid = launch_nf,
            sph_clip = use_clip, fastmath, always_inline, accumulate_stats = true,
            incremental, geo_fs = true,
            lambda_low = plan.free_surface_lambda_low, lambda_high = plan.free_surface_lambda_high,
            wall_stamp = stamp_arr, stamp_val, threads = thr,
            device_dt, step_f64, step_i32, mirror_wall_velocity = true,
        )
        @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_geometric_fs_step2_kernel!(
            ws.free_surface, ws.fs_normal, Position, ParticleType,
            CellStart, partitioned ? WallCellStart : nothing,
            partitioned ? WallRowMask : nothing, CellID, nf_dev, grid,
            SimKernel, periodicity, clip_val,
            ws.b, ws.diag, ws.pcg_scalars, ws.pcg_flags,
        )
    else
        launch_ppe_rhs!(
            ws, Position, Velocity, ParticleType, CellStart, grid, SimKernel, m0, rho0, dt_T;
            Density, free_surface, precomputed_fs = false,
            free_surface_threshold, density_invariant, density_relaxation,
            kernel_gradient_renormalization, renormalization_min_eigenvalue,
            update_density, g = g_T, GroupMarker, open_boundary = open_cfg, periodicity,
            WallCellStart = partitioned ? WallCellStart : nothing,
            WallRowMask = partitioned ? WallRowMask : nothing,
            CellID, n_fluid_dev = nf_dev, n_fluid = launch_nf,
            sph_clip = use_clip, fastmath, always_inline, accumulate_stats = true,
            incremental, wall_stamp = stamp_arr, stamp_val, threads = thr,
            device_dt, step_f64, step_i32, mirror_wall_velocity = true,
            _row_masks = build_masks ? ws.row_masks : nothing,
            _initial_apply = fuse_apply ? (; p = Pressure, out = ws.Ad, gauge = gauge_T) : nothing,
        )
    end

    if mg !== nothing
        # Reset S_c before the fine preparation pass, regardless of A_c reuse.
        diagonal_sum = precond_id == PPE_MODE.multigrid_complement ? coarse_variant : nothing
        if need_assemble
            @cuda threads=128 blocks=c_init_blocks mg_zero_matrix_kernel!(
                mg.diag, mg.off, mg.r_c, mg.meta_dev, Int32(mg.capacity), nothing, diagonal_sum,
            )
        else
            @cuda threads=128 blocks=c_init_blocks mg_zero_rc_kernel!(mg.r_c, mg.meta_dev, ws.pcg_flags, diagonal_sum)
        end
        TP = eltype(eltype(Position))
        @cuda threads=thr blocks=all_blocks ppe_prepare_kernel!(
            Pressure, ws.b, ws.diag, ws.inv_diag, ws.free_surface, ParticleType, GroupMarker,
            nf_dev, open_cfg, gauge_T, ws.pcg_scalars, ws.pcg_flags,
            mg.coarse_id, mg.meta_dev, Position, CellID, grid, TP(SimKernel.H⁻¹), diagonal_sum,
        )
        if need_assemble
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_coarse_assemble_kernel!(
                mg.coarse_id, mg.diag, mg.off, mg.meta_dev, Int32(mg.capacity),
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                ws.pcg_scalars, ws.pcg_flags, part_val, clip_val,
            )
            @cuda threads=128 blocks=c_init_blocks mg_coarse_finalize_kernel!(
                mg.inv_diag, mg.r_c, mg.u_c, mg.diag, mg.meta_dev,
            )
            if precond_id == PPE_MODE.multigrid_folded
                @cuda threads=128 blocks=c_init_blocks _prepare_folded_stencil_kernel!(
                    coarse_variant, mg.diag, mg.inv_diag, mg.off, Int32(mg.capacity), mg.meta_dev, mg_alpha + mg_beta,
                )
            end
        end
    else
        @cuda threads=thr blocks=all_blocks ppe_prepare_kernel!(
            Pressure, ws.b, ws.diag, ws.inv_diag, ws.free_surface, ParticleType, GroupMarker,
            nf_dev, open_cfg, gauge_T, ws.pcg_scalars, ws.pcg_flags,
            nothing, nothing, nothing, nothing, nothing, zero(eltype(Pressure)), nothing,
        )
    end

    if cache_mode == Int32(3)
        if !build_masks
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_build_row_masks_kernel!(
                ws.row_masks, Position, CellStart, CellID, nf_dev, grid, SimKernel,
            )
        end
        CellID = (; ids = CellID, masks = ws.row_masks)
    elseif cache_mode != Int32(0) && launch_nf > 0
        @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_count_sell32_kernel!(
            ws.nbr_count, ws.nbr_slice_width, Int32(n_slices), Int32(kmax),
            ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
            nf_dev, grid, SimKernel, open_cfg, periodicity, ws.pcg_flags,
            part_val, clip_val,
        )
        @cuda threads=256 blocks=1 ppe_sell32_prefix_sum_kernel!(
            ws.nbr_slice_ptr, ws.nbr_slice_width, Int32(n_slices),
        )
        if cache_mode == Int32(2)
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_fill_sell32_kernel!(
                ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w16, inv_w_scale,
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity, ws.pcg_flags,
                part_val, clip_val,
            )
        else
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_fill_sell32_kernel!(
                ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w, inv_w_scale,
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity, ws.pcg_flags,
                part_val, clip_val,
            )
        end
    end

    if !zero_incremental_guess && !fuse_apply
        if cache_mode == Int32(1)
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_cached_kernel!(
                ws.Ad, Pressure, ws.diag, ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w, w_scale,
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                ws.pcg_scalars, ws.pcg_flags, part_val, clip_val,
            )
        elseif cache_mode == Int32(2)
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_cached_kernel!(
                ws.Ad, Pressure, ws.diag, ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w16, w_scale,
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                ws.pcg_scalars, ws.pcg_flags, part_val, clip_val,
            )
        else
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_kernel!(
                ws.Ad, Pressure, ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, zero(typeof(m0)), false, open_cfg, periodicity,
                ws.pcg_scalars, ws.pcg_flags, part_val, clip_val,
            )
        end
    end
    if ws.subspace !== nothing && !zero_incremental_guess
        _project_history!(plan, CellID)
    end
    if precond_id == 1
        @cuda threads=thr blocks=fblocks pcg_init_rz_kernel!(
            Pressure, ws.b, ws.Ad, ws.r, ws.z, ws.d, ws.inv_diag, nf_dev,
            ws.pcg_scalars, ws.pcg_flags, zero_ad_val,
        )
    elseif precond_id == 2
        inv_theta = inv(typeof(m0)(0.5) * (cheb_beta + cheb_alpha))
        @cuda threads=thr blocks=fblocks pcg_init_r_kernel!(
            Pressure, ws.b, ws.Ad, ws.r, ws.z, ws.cheb_aux, ws.inv_diag,
            nothing, nothing, inv_theta, nf_dev, ws.pcg_scalars, ws.pcg_flags, Val(1), zero_ad_val,
        )
        _enqueue_chebyshev_apply!(
            ws, Position, ParticleType, GroupMarker, CellStart, CellID,
            nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
            ws.pcg_scalars, ws.pcg_flags, Val(0), Val(true), part_val, clip_val,
            fastmath, always_inline, thr, fblocks, cheb_degree, cheb_alpha, cheb_beta,
        )
    elseif precond_id == 6
        @cuda threads=thr blocks=fblocks pcg_init_r_kernel!(
            Pressure, ws.b, ws.Ad, ws.r, ws.z, nothing, ws.inv_diag,
            nothing, nothing, one(typeof(m0)), nf_dev, ws.pcg_scalars, ws.pcg_flags, Val(0), zero_ad_val,
        )
    elseif precond_id == 4 || _unsmoothed_resident_ppe_preconditioner(precond_id)
        @cuda threads=thr blocks=fblocks pcg_init_r_kernel!(
            Pressure, ws.b, ws.Ad, ws.r, ws.z, nothing, ws.inv_diag,
            mg.coarse_id, mg.r_c, one(typeof(m0)), nf_dev, ws.pcg_scalars, ws.pcg_flags, Val(2), zero_ad_val,
        )
        if precond_id in (PPE_MODE.multigrid_complement, PPE_MODE.multigrid_folded)
            _launch_resident_coarse_init!(mg, ws.pcg_flags, eff_mg_iters, mg_alpha, mg_beta, fastmath, Val(precond_id), coarse_variant)
        else
            _enqueue_mg_coarse_solve!(mg, ws.pcg_flags, mg_single_block, mg_blocks, eff_mg_iters, mg_alpha, mg_beta, fastmath)
        end
        if precond_id == 7
            @cuda threads=128 blocks=cld(mg.capacity, 128) _parent_correction_kernel!(
                mg.u_c, mg.r_c, mg.diag, mg.off, Int32(mg.capacity), mg.meta_dev)
        end
        @cuda threads=thr blocks=fblocks pcg_mg_prolong_dot_kernel!(
            precond_id == 4 ? ws.z : nothing, ws.d, ws.r, ws.inv_diag, mg.coarse_id, mg.u_c,
            nf_dev, ws.pcg_scalars, ws.pcg_flags, Val(0), Val(true),
        )
    else
        omega = typeof(m0)(2) / typeof(m0)(3)
        @cuda threads=thr blocks=fblocks pcg_init_r_kernel!(
            Pressure, ws.b, ws.Ad, ws.r, ws.z, nothing, ws.inv_diag,
            nothing, nothing, omega, nf_dev, ws.pcg_scalars, ws.pcg_flags, Val(3), zero_ad_val,
        )
        if cache_mode == Int32(1)
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_cached_kernel!(
                ws.Ad, ws.z, ws.diag, ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w, w_scale,
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                ws.pcg_scalars, ws.pcg_flags, part_val, clip_val,
            )
        elseif cache_mode == Int32(2)
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_cached_kernel!(
                ws.Ad, ws.z, ws.diag, ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w16, w_scale,
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                ws.pcg_scalars, ws.pcg_flags, part_val, clip_val,
            )
        else
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_kernel!(
                ws.Ad, ws.z, ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, zero(typeof(m0)), false, open_cfg, periodicity,
                ws.pcg_scalars, ws.pcg_flags, part_val, clip_val,
            )
        end
        @cuda threads=thr blocks=fblocks mg_vcycle_restrict_kernel!(
            mg.r_c, ws.r, ws.Ad, mg.coarse_id, nf_dev, ws.pcg_flags,
        )
        _enqueue_mg_coarse_solve!(mg, ws.pcg_flags, mg_single_block, mg_blocks, eff_mg_iters, mg_alpha, mg_beta, fastmath)
        @cuda threads=thr blocks=fblocks mg_vcycle_prolong_kernel!(
            ws.z, mg.coarse_id, mg.u_c, nf_dev, ws.pcg_flags,
        )
        if cache_mode == Int32(1)
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_cached_kernel!(
                ws.Ad, ws.z, ws.diag, ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w, w_scale,
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                ws.pcg_scalars, ws.pcg_flags, part_val, clip_val,
            )
        elseif cache_mode == Int32(2)
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_cached_kernel!(
                ws.Ad, ws.z, ws.diag, ws.nbr_count, ws.nbr_slice_ptr, ws.nbr_j, ws.nbr_w16, w_scale,
                ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                ws.pcg_scalars, ws.pcg_flags, part_val, clip_val,
            )
        else
            @cuda always_inline=always_inline fastmath=fastmath threads=thr blocks=fblocks ppe_apply_kernel!(
                ws.Ad, ws.z, ws.free_surface, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, zero(typeof(m0)), false, open_cfg, periodicity,
                ws.pcg_scalars, ws.pcg_flags, part_val, clip_val,
            )
        end
        @cuda threads=thr blocks=fblocks mg_vcycle_postsmooth_dot_kernel!(
            ws.z, ws.d, ws.r, ws.Ad, ws.inv_diag, omega,
            nf_dev, ws.pcg_scalars, ws.pcg_flags, Val(0), Val(true),
        )
    end
    return nothing
end

function _enqueue_ppe_graph_finalization!(
    Pressure::CuVector{T}, ws::PPEWorkspace{T}, Position, ParticleType, GroupMarker,
    nf_dev, open_cfg, rho0::T, g_scalar::T, incremental::Bool, thr::Int, fblocks::Int,
) where {T}
    # Device guards defer final pressure handling until the captured PCG chunk completes.
    @cuda threads=1 blocks=1 ppe_zero_sum_kernel!(ws.pcg_scalars, ws.pcg_flags, true)
    @cuda threads=thr blocks=fblocks ppe_sum_fluid_kernel!(
        Pressure, ParticleType, GroupMarker, nf_dev, open_cfg, ws.pcg_scalars, ws.pcg_flags, true,
    )
    @cuda threads=thr blocks=fblocks ppe_subtract_mean_kernel!(
        Pressure, ParticleType, GroupMarker, nf_dev, open_cfg, ws.pcg_scalars, ws.pcg_flags, true,
    )
    @cuda threads=thr blocks=fblocks ppe_set_dirichlet_pressure_kernel!(
        Pressure, ws.free_surface, Position, ParticleType, GroupMarker, nf_dev,
        open_cfg, rho0, g_scalar, incremental, ws.pcg_flags, true,
    )
    return nothing
end

function _prewarm_ppe_graph_pipeline!(plan, Pressure::CuVector)
    # Compile setup/finalization kernels outside capture without changing the caller's pressure or aliased RHS input.
    warm_pressure = copy(Pressure)
    restore_density = plan.Density === plan.ws.b ? copy(plan.ws.b) : nothing
    warm_density = copy(plan.Density)
    warm_stamp = plan.stamp_arr === nothing ? nothing : copy(plan.stamp_arr)
    warm_plan = merge(
        plan,
        (; Pressure = warm_pressure, Density = warm_density, stamp_arr = warm_stamp),
    )
    _enqueue_ppe_initial_pipeline!(warm_plan)
    _enqueue_ppe_graph_finalization!(
        warm_pressure, plan.ws, plan.Position, plan.ParticleType, plan.GroupMarker,
        plan.nf_dev, plan.open_cfg, plan.rho0, plan.g_T, plan.incremental,
        plan.thr, plan.fblocks,
    )
    CUDA.synchronize()
    if restore_density !== nothing
        copyto!(plan.ws.b, restore_density)
        CUDA.synchronize()
    end
    return nothing
end

@inline function _first_pcg_chunk(use_graph::Bool, last_iters::Int, base_chunk::Int, maxiter::Int)
    maxiter <= 0 && return 0
    if use_graph && last_iters > 0
        target = min(last_iters, maxiter)
        target += min(2, maxiter - target)
        target < maxiter && isodd(target) && (target += 1)
        return max(base_chunk, target)
    end
    return base_chunk
end

@inline function _fast_graph_flags(
    precond_id::Int, cache_mode::Int32, partitioned::Bool, use_clip::Bool,
    fastmath::Bool, always_inline::Bool, use_geo_fs::Bool, use_wall_stamp::Bool,
    incremental::Bool, zero_incremental_guess::Bool, need_assemble::Bool, store_mg_meta::Bool,
    renorm::Bool, free_surface::Bool, density_invariant::Bool, update_density::Bool,
    cache_fp16::Bool,
)::UInt64
    # Bits 0:4 identify the preconditioner, 5:19 are booleans, 20:21 the cache.
    f = UInt64(precond_id)
    f |= UInt64(cache_mode) << 20
    partitioned && (f |= UInt64(1) << 5)
    use_clip && (f |= UInt64(1) << 6)
    fastmath && (f |= UInt64(1) << 7)
    always_inline && (f |= UInt64(1) << 8)
    use_geo_fs && (f |= UInt64(1) << 9)
    use_wall_stamp && (f |= UInt64(1) << 10)
    incremental && (f |= UInt64(1) << 11)
    zero_incremental_guess && (f |= UInt64(1) << 12)
    need_assemble && (f |= UInt64(1) << 13)
    store_mg_meta && (f |= UInt64(1) << 14)
    renorm && (f |= UInt64(1) << 15)
    free_surface && (f |= UInt64(1) << 16)
    density_invariant && (f |= UInt64(1) << 17)
    update_density && (f |= UInt64(1) << 18)
    cache_fp16 && (f |= UInt64(1) << 19)
    return f
end

@inline function _lookup_fast_graph(
    ws::PPEWorkspace, flags::UInt64, ints::NTuple{10, Int64},
    floats::NTuple{18, Float64}, ptrs::NTuple{25, UInt},
    kt::DataType, pt::DataType, vt::DataType, tt::DataType, gt::DataType,
)
    entries = ws.fast_graphs
    @inbounds for idx in eachindex(entries)
        e = entries[idx]
        if e.flags == flags && e.ints == ints && e.floats == floats && e.ptrs == ptrs &&
           e.kernel_type === kt && e.pos_type === pt && e.vel_type === vt &&
           e.type_type === tt && e.gm_type === gt
            return e.exec
        end
    end
    return nothing
end

const MAX_FAST_PPE_GRAPHS = 8

function _store_fast_graph!(ws::PPEWorkspace, entry::PPEFastGraphEntry)
    entries = ws.fast_graphs
    @inbounds for idx in eachindex(entries)
        if entries[idx].exec === entry.exec
            entries[idx] = entry
            return nothing
        end
    end
    if length(entries) < MAX_FAST_PPE_GRAPHS
        push!(entries, entry)
    else
        idx = ws.fast_graph_next
        entries[idx] = entry
        ws.fast_graph_next = idx == MAX_FAST_PPE_GRAPHS ? 1 : idx + 1
    end
    return nothing
end

function _update_pcg_host_status!(ws::PPEWorkspace)
    device_status = ws.pcg_flags_host[FL_STATUS]
    status = device_status
    iters_done = Int(ws.pcg_flags_host[FL_ITERS])
    if status == Int32(0) && iters_done > 0
        end_bank = mod(iters_done, 3)
        r2_end = end_bank == 0 ? ws.pcg_scalars_host[SC_B0_R2] :
                 end_bank == 1 ? ws.pcg_scalars_host[SC_B1_R2] :
                                 ws.pcg_scalars_host[SC_B2_R2]
        b2_h = ws.pcg_scalars_host[SC_B2]
        rtol2_h = ws.pcg_scalars_host[SC_RTOL2]
        if !isfinite(r2_end) || r2_end <= rtol2_h * b2_h
            ws.pcg_scalars_host[SC_LAST_R2] = r2_end
            status = isfinite(r2_end) ? Int32(1) : Int32(2)
            ws.pcg_flags_host[FL_STATUS] = status
        end
    end
    return status, iters_done, device_status
end

"""
    solve_ppe!(Pressure, ws, Position, Velocity, ParticleType, CellStart, grid,
               SimKernel, SimConstants, dt;
               rtol = 1e-4, maxiter = 150, gauge = 1e-6,
               free_surface = false, free_surface_threshold = 0.75,
               density_invariant = false, density_relaxation = 0.01,
               kernel_gradient_renormalization = false,
               renormalization_min_eigenvalue = 0.25,
               Density = ws.b, update_density = false,
               GroupMarker = nothing, open_boundary = nothing,
               periodicity = nothing,
               WallCellStart = nothing, WallRowMask = nothing, CellID = nothing,
               n_fluid_dev = nothing, n_fluid = -1, host_grid = nothing,
               sph_clip = false, fastmath = true, always_inline = true,
               use_graph = false, graph_generation = 0,
               preconditioner = :jacobi, check_every = 8,
               cheb_degree = 4, mg_stride = 0, mg_coarse_iters = 0,
               incremental_guess_is_zero = true,
               mixed_precision = false,
               threads = 128)

Solve the ISPH Pressure Poisson Equation on the GPU using warm-started
matrix-free Preconditioned Conjugate Gradient (PCG) with fused zero-allocation
device-scalar kernels, pipelined chunked convergence checks (`check_every`),
optional CUDA graph replay (`use_graph`), fluid-only partitioned cell-list
launches, 3D exact spherical row clipping (`sph_clip`), and selectable SPD
preconditioners (`:jacobi`, `:chebyshev`, `:multigrid`, `:multigrid_additive`,
experimental `:multigrid_persistent`, `:multigrid_threelevel`, `:multigrid_smoothed`,
`:multigrid_complement` or `:multigrid_folded`). The complementary resident solver removes the
aggregate part of Jacobi using the current fine diagonal, even on coarse reuse.
Folded Chebyshev is a 2D resident experiment requiring an even number of
coarse sweeps (`mg_coarse_iters = 0` selects 16). It is not selected automatically.
With `use_graph = true`, the adaptive first PCG batch reuses six-iteration
cycles after setup, with pressure finalization only at the readback boundary.
Later PCG batches use cached graphs until convergence is read back.
Automatic caching (`cache_weights = nothing`) selects either the fluid-only
SELL-32 pair-weight cache or neighbor row masks; `cache_weights = false`
disables both caches for direct comparisons. When `cache_weights_fp16 = nothing`,
`Float32` solves with `rtol >= 1e-4` store `h²`-normalized `Float16` weights
with `Float32` accumulation (auto-enabled in 3D up to `65,535` fluid particles
and on large-L2 GPUs when the cache fits in half of L2); set `false` for exact
`Float32` weights.
For incremental solves, `incremental_guess_is_zero = false` applies the PPE
operator to a supplied nonzero initial increment; the default preserves the
zero-increment fast path.
For Float64 solves, `mixed_precision = true` enables up to two Float32
defect-correction solves with Float64 residual checks and a strict Float64
fallback if the requested tolerance is not reached.
Returns `(iterations, rel_residual)`.
"""
function solve_ppe!(
    Pressure::CuVector{T},
    ws::PPEWorkspace{T},
    Position,
    Velocity,
    ParticleType,
    CellStart,
    grid,
    SimKernel::SPHKernelInstance{<:Any, D, T},
    SimConstants,
    dt::Real;
    rtol::Real = 1e-4,
    maxiter::Int = 150,
    gauge::Real = 1e-6,
    free_surface::Bool = false,
    free_surface_detection::Symbol = :kernel_sum,
    free_surface_threshold::Real = 0.75,
    free_surface_lambda_low::Real = 0.20,
    free_surface_lambda_high::Real = 0.75,
    density_invariant::Bool = false,
    density_relaxation::Real = 0.01,
    kernel_gradient_renormalization::Bool = false,
    renormalization_min_eigenvalue::Real = 0.25,
    Density = ws.b,
    update_density::Bool = false,
    GroupMarker = nothing,
    open_boundary = nothing,
    periodicity = nothing,
    WallCellStart = nothing,
    WallRowMask = nothing,
    CellID = nothing,
    n_fluid_dev = nothing,
    n_fluid::Int = -1,
    host_grid = nothing,
    sph_clip::Bool = false,
    fastmath::Bool = true,
    always_inline::Bool = true,
    use_graph::Bool = false,
    graph_generation::Int = 0,
    preconditioner::Symbol = :jacobi,
    check_every::Int = 8,
    cheb_degree::Int = 4,
    mg_stride::Int = 0,
    mg_coarse_iters::Int = 0,
    incremental::Bool = false,
    incremental_guess_is_zero::Bool = true,
    cache_weights::Union{Nothing, Bool} = nothing,
    cache_weights_fp16::Union{Nothing, Bool} = nothing,
    stamp_walls::Bool = true,
    mixed_precision::Bool = false,
    device_dt = nothing,
    dt_readback_host = nothing,
    _batch_slot::Int = 0,
    _rhs_override = nothing,
    _diag_override = nothing,
    _free_surface_override = nothing,
    _flags_override = nothing,
    reassemble_coarse::Bool = true,
    threads::Int = 128,
) where {D, T<:AbstractFloat}
    ws.row_masks_active = false
    precond_id = _ppe_preconditioner_id(preconditioner)
    resident = _resident_ppe_preconditioner(precond_id)
    unsmoothed_resident = _unsmoothed_resident_ppe_preconditioner(precond_id)
    if precond_id == PPE_MODE.multigrid_folded
        D == 2 || throw(ArgumentError("Folded multigrid PCG requires a 2D grid"))
        mg_coarse_iters >= 0 && iseven(mg_coarse_iters) ||
            throw(ArgumentError("Folded multigrid PCG requires an even positive mg_coarse_iters or 0 for the default"))
    end
    if resident
        T === Float32 && n_fluid_dev !== nothing && WallCellStart !== nothing &&
            open_boundary === nothing && periodicity === nothing && !sph_clip &&
            cache_weights !== true || throw(ArgumentError("Persistent PCG requires partitioned Float32, nonperiodic closed boundaries, no spherical clipping and no SELL cache"))
        _ppe_device_caps().coop ||
            throw(ArgumentError("Persistent PCG requires CUDA cooperative launch support"))
    end
    check_every >= 1 || throw(ArgumentError("ISPH pcg_check_every must be >= 1, got $check_every"))
    if _batch_slot != 0
        use_graph && unsmoothed_resident && maxiter > 0 &&
            ws.step_batch !== nothing && 1 <= _batch_slot <= length(ws.step_batch.device) ||
            throw(ArgumentError("ISPH step batching requires a prepared persistent PCG graph batch"))
    end
    (device_dt === nothing) == (dt_readback_host === nothing) ||
        throw(ArgumentError("ISPH device timestep requires a paired host readback buffer"))
    device_dt === nothing || length(device_dt) == 1 ||
        throw(DimensionMismatch("ISPH device timestep buffer must have length 1"))
    dt_readback_host === nothing || length(dt_readback_host) == 1 ||
        throw(DimensionMismatch("ISPH timestep readback buffer must have length 1"))

    has_rhs_override = _rhs_override !== nothing
    has_diag_override = _diag_override !== nothing
    has_fs_override = _free_surface_override !== nothing
    has_flags_override = _flags_override !== nothing
    if any((has_rhs_override, has_diag_override, has_fs_override, has_flags_override)) &&
       !all((has_rhs_override, has_diag_override, has_fs_override, has_flags_override))
        throw(ArgumentError("PPE RHS override requires RHS, diagonal, free-surface, and PCG-flag buffers"))
    end

    n = length(Position)
    n == 0 && return (0, 0.0)
    if mixed_precision && T === Float64 && maxiter > 0 && _rhs_override === nothing
        options = (;
            rtol, maxiter, gauge, free_surface, free_surface_detection, free_surface_threshold,
            free_surface_lambda_low, free_surface_lambda_high, density_invariant,
            density_relaxation, kernel_gradient_renormalization, renormalization_min_eigenvalue,
            Density, update_density, GroupMarker, open_boundary, periodicity, WallCellStart,
            WallRowMask, CellID, n_fluid_dev, n_fluid, host_grid, sph_clip, fastmath,
            always_inline, use_graph, graph_generation, preconditioner, check_every,
            cheb_degree, mg_stride, mg_coarse_iters, incremental, incremental_guess_is_zero,
            cache_weights, cache_weights_fp16, stamp_walls, reassemble_coarse, threads,
        )
        return _solve_ppe_mixed!(
            Pressure, ws, Position, Velocity, ParticleType, CellStart, grid, SimKernel,
            SimConstants, dt, options,
        )
    end

    if has_rhs_override
        n == length(_rhs_override) ||
            throw(DimensionMismatch("PPE RHS override length ($(length(_rhs_override))) must match particle count ($n)"))
        n == length(_diag_override) ||
            throw(DimensionMismatch("PPE diagonal override length ($(length(_diag_override))) must match particle count ($n)"))
        n == length(_free_surface_override) ||
            throw(DimensionMismatch("PPE free-surface override length ($(length(_free_surface_override))) must match particle count ($n)"))
        length(_flags_override) >= PCG_NUM_FLAGS ||
            throw(DimensionMismatch("PPE PCG flags override must contain at least $PCG_NUM_FLAGS entries"))
    end

    m0 = T(SimConstants.m₀)
    rho0 = T(SimConstants.ρ₀)
    g_T = T(SimConstants.g)
    dt_T = T(dt)
    thr = _warp_threads(threads)
    partitioned = WallCellStart !== nothing && n_fluid_dev !== nothing
    nf_dev = partitioned ? n_fluid_dev : nothing
    launch_nf = (partitioned && 0 <= n_fluid <= n) ? n_fluid : n
    fblocks = max(1, cld(launch_nf, thr))
    all_blocks = cld(n, thr)
    open_cfg = open_boundary === nothing ? nothing : (hasproperty(open_boundary, :configuration) ? open_boundary.configuration : open_boundary)
    neg2_vol0 = -T(2) * (m0 / rho0)
    use_clip = sph_clip && (D == 3) && (periodicity === nothing)
    fastmath = _use_fastmath(fastmath, T)
    part_val = Val(partitioned)
    clip_val = Val(use_clip)

    ws.graph_generation = graph_generation
    use_geo_fs = free_surface && (free_surface_detection === :geometric)
    if free_surface && !use_geo_fs && free_surface_detection !== :kernel_sum
        throw(ArgumentError("Unsupported free_surface_detection :$free_surface_detection; expected :kernel_sum or :geometric"))
    end
    use_wall_stamp = stamp_walls && partitioned && (open_cfg === nothing) && (periodicity === nothing)
    stamp_val = use_wall_stamp ? _advance_wall_stamp!(ws, n) : Int32(0)
    stamp_arr = use_wall_stamp ? ws.wall_fluid_stamp : nothing
    if use_geo_fs
        length(ws.lambda_min) < n && (ws.lambda_min = CUDA.ones(T, n))
        length(ws.fs_normal) < D * n && (ws.fs_normal = CUDA.zeros(T, D * n))
    end

    # Preconditioner metadata setup (before prepare so :multigrid coarse IDs fuse into ppe_prepare_kernel!)
    # Resident PCG updates d in place. Only smoothing and history need a separate z.
    if isempty(ws.z) && (!unsmoothed_resident || ws.subspace !== nothing)
        ws.z = CUDA.zeros(T, n)
    end
    if isempty(ws.d_alt) && !resident
        ws.d_alt = CUDA.zeros(T, n)
    end
    cheb_alpha = T(0.05)
    cheb_beta = T(2.0)
    mg = nothing
    cmeta = nothing
    store_mg_meta = false
    mg_single_block = false
    mg_blocks = 0
    c_init_blocks = 0
    coarse_variant = nothing
    folded_operator = nothing
    eff_mg_iters = mg_coarse_iters > 0 ? mg_coarse_iters : (D == 2 ? 16 : 10)
    mg_alpha = D == 2 ? T(0.02) : T(0.04)
    mg_beta = T(2.0)
    if precond_id == 2
        _ensure_cheb_aux!(ws, n)
    elseif precond_id >= PPE_MODE.multigrid
        g_host = host_grid === nothing ? only(Array(grid)) : host_grid
        cmeta = _compute_coarse_meta(g_host, T, mg_stride, periodicity, SimKernel.H)
        ncoarse = Int(cmeta.ncoarse)
        mg = _ensure_mg_workspace!(ws, Val(D), n, ncoarse)
        coarse_variant = _ensure_mg_variant!(mg, precond_id)
        if precond_id == PPE_MODE.multigrid_folded
            folded_operator = (SimKernel, g_host, fastmath)
        end
        if !mg.meta_loaded || mg.meta != cmeta
            mg.meta = cmeta
            store_mg_meta = true
        end
        # Spread sweeps across SMs once a block cannot hold one thread per cell.
        mg_single_block = ncoarse <= 512
        mg_blocks = mg_single_block ? 1 : cld(mg.capacity, 128)
        # Use mg.capacity (not live ncoarse) so splashing grids don't re-capture graphs on every +1 cell growth.
        c_init_blocks = cld(mg.capacity, 128)
    end

    # 3. Multigrid coarse operator assembly (reassembled on rebuilds or metadata changes;
    #    reused as a preconditioner between cell-list rebuilds while keeping the fine solve exact)
    mg_akey = nothing
    need_assemble = false
    if mg !== nothing
        mg_akey = (graph_generation, mg.generation, launch_nf, free_surface, open_cfg !== nothing, Float64(gauge), Float64(neg2_vol0))
        need_assemble = reassemble_coarse || !mg.assembled || mg.assembled_key != mg_akey || mg.assembled_meta != cmeta
        # Capture folding with assembly so the two stencils always describe the same operator.
        need_assemble |= folded_operator !== nothing && mg.folded_operator != folded_operator
    end

    # 3b. Per-step fluid-only Sliced-ELLPACK (SELL-32) pair-weight cache vs.
    # neighbor row masks (`cache_mode`: 0 = matrix-free, 1 = SELL-32 T weights,
    # 2 = SELL-32 h^2-normalized Float16 weights + Float32 accumulation, 3 = row masks).
    # - `cache_weights_fp16 === nothing` enables Float16 weights only for Float32
    #   solves with `rtol >= 1e-4` (matching Float16's ~1e-4 matrix rounding).
    # - `cache_weights === nothing` auto-enables SELL-32 on large-L2 GPUs (>= 8 MiB)
    #   when the cache fits in half of L2, and on any GPU (`ws.l2_bytes > 0`) for
    #   partitioned 3D Float32 FP16 solves up to 65,535 fluid particles where
    #   packed UInt16 indices + Float16 weights (4 B/edge) beat row masks.
    kmax = D == 2 ? 40 : 96
    use_fp16_weights = cache_weights_fp16 === nothing ? (T === Float32 && Float64(rtol) >= 1e-4) : cache_weights_fp16
    j_sizeof = n <= 65535 ? sizeof(UInt16) : sizeof(Int32)
    w_sizeof = use_fp16_weights ? sizeof(Float16) : sizeof(T)
    est_avg_width = D == 2 ? 28 : 56
    cache_bytes = launch_nf * (est_avg_width * (j_sizeof + w_sizeof) + sizeof(Int32))
    use_cache = if resident || ws.subspace !== nothing
        false
    elseif cache_weights !== nothing
        cache_weights && maxiter >= 1
    else
        maxiter >= 4 && ws.l2_bytes > 0 && (
            (ws.l2_bytes >= 8 * 1024 * 1024 && cache_bytes <= (ws.l2_bytes ÷ 2)) ||
            (D == 3 && use_fp16_weights && launch_nf <= 65535 && partitioned &&
             open_cfg === nothing && periodicity === nothing)
        )
    end
    cache_mode = Int32(0)
    w_scale = use_fp16_weights ? (SimKernel.h⁻¹ * SimKernel.h⁻¹) : one(T)
    inv_w_scale = use_fp16_weights ? (SimKernel.h * SimKernel.h) : one(T)
    n_slices = 0
    if use_cache && launch_nf > 0
        n <= length(ws.b) || throw(DimensionMismatch("PPE cache workspace is smaller than the particle array"))
        n_slices = _ensure_ppe_cache_meta!(ws, launch_nf, kmax)
        # Preallocate to the guaranteed upper bound so count -> scan -> fill runs
        # completely sync-free on-device (SpMV still reads only compacted slice_ptr ranges).
        max_entries = n_slices * 32 * kmax
        _ensure_ppe_cache_entries!(ws, max_entries, use_fp16_weights)
        cache_mode = use_fp16_weights ? Int32(2) : Int32(1)
    elseif cache_weights === nothing && maxiter >= 4 && launch_nf > 0 && partitioned &&
           T === Float32 && eltype(Position) === SVector{D, Float32} &&
           grid isa CuVector{<:CellGrid{D, 1}} && CellID !== nothing &&
           open_cfg === nothing && periodicity === nothing && _ppe_mask_fits(eltype(grid), SimKernel.H, m0 / rho0)
        nrows = D == 2 ? 3 : 9
        if size(ws.row_masks, 1) < launch_nf || size(ws.row_masks, 2) != nrows
            ws.row_masks = CuMatrix{D == 2 ? Tuple{Int32, UInt32} : UInt64}(undef, launch_nf, nrows)
        end
        cache_mode = Int32(3)
    end
    ws.row_masks_active = cache_mode == Int32(3)

    # 4. Initial residual r_0 = b - A p_0 (or b directly for a zero incremental guess)
    #    and initial preconditioned direction d_0 = M^{-1} r_0
    zero_incremental_guess = incremental && incremental_guess_is_zero
    zero_ad_val = Val(zero_incremental_guess)
    step_f64 = use_graph ? ws.step_params_f64 : nothing
    step_i32 = (use_graph && use_wall_stamp) ? ws.step_params_i32 : nothing
    if use_graph
        if _batch_slot == 0
            _upload_step_params!(ws, Float64(rtol)^2, Float64(dt), Int32(stamp_val))
        else
            @cuda threads=1 blocks=1 _batch_step_params!(ws.step_params_f64, ws.step_params_i32,
                ws.step_batch.device, _batch_slot, Float64(rtol), Float64(dt), Int32(stamp_val))
        end
        # Update coarse metadata eagerly outside the graph so cmeta growth never triggers a graph re-capture.
        if store_mg_meta && mg !== nothing
            @cuda threads=1 blocks=1 _store_mg_meta_kernel!(mg.meta_dev, cmeta)
            mg.meta_loaded = true
            store_mg_meta = false
        end
    end

    # 5. Pipelined chunked PCG loop (with optional CUDA graph replay)
    base_chunk = maxiter > 0 ? min(check_every, maxiter) : 0
    first_chunk = _first_pcg_chunk(use_graph, ws.last_pcg_iters, base_chunk, maxiter)
    # Three scalar banks and two direction buffers return to their initial
    # phase after six iterations. Share that graph across adaptive batch sizes
    # without moving the convergence readback or finalizing pressure twice.
    first_span = resident ? maxiter : (use_graph ? min(first_chunk, 6) : first_chunk)
    first_finalizes = resident || first_span == first_chunk
    mg_key_blocks = mg === nothing ? 0 : (mg_single_block ? -1 : mg_blocks)
    precond_param = precond_id == 2 ? cheb_degree : (mg === nothing ? 0 : eff_mg_iters)
    pipeline_finalized = false
    pcg_done = false
    enqueued = 0

    # Zero-allocation fast-path lookup before constructing NamedTuples, closures, or Dict keys.
    can_fast_graph = use_graph && ws.subspace === nothing && maxiter > 0 && open_cfg === nothing &&
                     periodicity === nothing && _rhs_override === nothing && cache_mode in (Int32(0), Int32(3))
    fg_flags = UInt64(0)
    fg_ints = ntuple(_ -> Int64(0), Val(10))
    fg_floats = ntuple(_ -> 0.0, Val(18))
    fg_ptrs = ntuple(_ -> zero(UInt), Val(25))
    fast_hit = false
    if can_fast_graph
        fg_flags = _fast_graph_flags(
            precond_id, cache_mode, partitioned, use_clip, fastmath, always_inline,
            use_geo_fs, use_wall_stamp, incremental, zero_incremental_guess,
            need_assemble, store_mg_meta, kernel_gradient_renormalization,
            free_surface, density_invariant, update_density, use_fp16_weights,
        )
        mg_cap = mg === nothing ? 0 : mg.capacity
        mg_gen = mg === nothing ? Int64(0) : Int64(mg.generation)
        fg_ints = (
            Int64(n), Int64(launch_nf), Int64(first_span), Int64(mg_key_blocks),
            Int64(precond_param), Int64(thr), Int64(maxiter), Int64(mg_cap),
            mg_gen, Int64(first_finalizes),
        )
        fg_floats = (
            Float64(m0), Float64(rho0), Float64(g_T), Float64(gauge),
            Float64(free_surface_threshold), Float64(free_surface_lambda_low),
            Float64(free_surface_lambda_high), Float64(density_relaxation),
            Float64(renormalization_min_eigenvalue), Float64(SimKernel.h),
            Float64(SimKernel.k), Float64(SimKernel.sph_clip_H),
            Float64(SimKernel.αD), Float64(SimKernel.η²),
            Float64(cheb_alpha), Float64(cheb_beta), Float64(mg_alpha), Float64(mg_beta),
        )
        fg_ptrs = (
            _pcg_graph_pointer(Pressure), _pcg_graph_pointer(Position),
            _pcg_graph_pointer(Velocity), _pcg_graph_pointer(ParticleType),
            _pcg_graph_pointer(GroupMarker), _pcg_graph_pointer(CellStart),
            _pcg_graph_pointer(CellID), _pcg_graph_pointer(nf_dev),
            _pcg_graph_pointer(grid), _pcg_graph_pointer(Density),
            _pcg_graph_pointer(partitioned ? WallCellStart : nothing),
            _pcg_graph_pointer(partitioned ? WallRowMask : nothing),
            _pcg_graph_pointer(stamp_arr), _pcg_graph_pointer(device_dt),
            _pcg_graph_pointer(ws.raw_dev), _pcg_graph_pointer(ws.step_params_raw_dev),
            mg === nothing ? zero(UInt) : _pcg_graph_pointer(mg.coarse_id),
            mg === nothing ? zero(UInt) : _pcg_graph_pointer(mg.diag),
            mg === nothing ? zero(UInt) : _pcg_graph_pointer(mg.off),
            mg === nothing ? zero(UInt) : _pcg_graph_pointer(mg.u_c),
            mg === nothing ? zero(UInt) : _pcg_graph_pointer(mg.u_alt),
            mg === nothing ? zero(UInt) : _pcg_graph_pointer(mg.p_c),
            mg === nothing ? zero(UInt) : _pcg_graph_pointer(mg.r_c),
            _pcg_graph_pointer(ws.row_masks),
            _pcg_graph_pointer(coarse_variant),
        )
        fast_exec = _lookup_fast_graph(
            ws, fg_flags, fg_ints, fg_floats, fg_ptrs,
            typeof(SimKernel), typeof(Position), typeof(Velocity),
            typeof(ParticleType), typeof(GroupMarker),
        )
        if fast_exec !== nothing
            CUDA.launch(fast_exec)
            ws.graph_batches += 1
            fast_hit = true
        end
    end

    pipeline_plan = nothing
    if !fast_hit
        pipeline_plan = (;
            Pressure, ws, Position, Velocity, ParticleType, GroupMarker, CellStart, CellID, grid, SimKernel,
            m0, rho0, g_T, dt_T, device_dt, Density, open_cfg, periodicity,
            partitioned, WallCellStart, WallRowMask, nf_dev, launch_nf, free_surface, use_geo_fs,
            free_surface_threshold, free_surface_lambda_low, free_surface_lambda_high,
            density_invariant, density_relaxation, kernel_gradient_renormalization,
            renormalization_min_eigenvalue, update_density, incremental, incremental_guess_is_zero,
            use_clip, fastmath, always_inline, use_wall_stamp, stamp_arr, stamp_val,
            thr, fblocks, all_blocks, precond_id, rtol, gauge_T = T(gauge), gauge, maxiter,
            mg, mg_single_block, mg_blocks, c_init_blocks, cmeta, store_mg_meta, need_assemble, coarse_variant,
            cache_mode, n_slices, kmax, w_scale, inv_w_scale, neg2_vol0, part_val, clip_val,
            cheb_degree, cheb_alpha, cheb_beta, eff_mg_iters, mg_alpha, mg_beta, zero_ad_val,
            _rhs_override, _diag_override, _free_surface_override, _flags_override,
            step_f64, step_i32,
        )
    end

    if fast_hit
        # Setup and the first span already launched via the fast slot.
    elseif maxiter <= 0
        _enqueue_ppe_initial_pipeline!(pipeline_plan)
        ws.direct_batches += 1
        _readback_pcg_state!(ws, device_dt, dt_readback_host)
    elseif use_graph
        # Reset and initial preconditioning in this graph establish bank and direction parity 0.
        start_phase = 0
        prep_key = (precond_id, first_span, start_phase, partitioned, use_clip, fastmath, mg_single_block, Int(cache_mode))
        if !(prep_key in ws.graph_prepared)
            stopped_flags = CUDA.fill(Int32(1), PCG_NUM_FLAGS)
            try
                _enqueue_pcg_chunk!(
                    Pressure, ws, Position, ParticleType, GroupMarker, CellStart, CellID,
                    nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                    ws.pcg_scalars, stopped_flags, first_span, start_phase,
                    part_val, clip_val, fastmath, always_inline, thr, fblocks,
                    precond_id, cheb_degree, cheb_alpha, cheb_beta,
                    mg, mg_single_block, mg_blocks, eff_mg_iters, mg_alpha, mg_beta, cache_mode, w_scale,
                )
            finally
                CUDA.synchronize()
                CUDA.unsafe_free!(stopped_flags)
            end
            push!(ws.graph_prepared, prep_key)
        end

        pipeline_key = (
            kind = :solve_pipeline,
            n, launch_nf, chunk_size = first_span, precond_id, start_phase, finalizes = first_finalizes,
            mg_key_blocks, precond_param, cache_mode, partitioned, use_clip,
            fastmath, always_inline, threads = thr, free_surface, use_geo_fs, use_wall_stamp,
            incremental, zero_incremental_guess, has_rhs_override,
            need_assemble, store_mg_meta,
            kernel_gradient_renormalization,
            type_signature = (
                D, typeof(Pressure), typeof(Position), typeof(Velocity), typeof(ParticleType),
                typeof(GroupMarker), typeof(CellStart), typeof(CellID), typeof(grid), typeof(nf_dev),
                typeof(Density), typeof(WallCellStart), typeof(WallRowMask), typeof(stamp_arr),
                typeof(_rhs_override), typeof(_diag_override), typeof(_free_surface_override),
                typeof(_flags_override), typeof(device_dt), typeof(SimKernel), typeof(open_cfg), typeof(periodicity),
            ),
        )
        pipeline_prep_key = (
            kind = :pipeline_warmup,
            n, launch_nf, precond_id, mg_key_blocks, precond_param, cache_mode,
            partitioned, use_clip, fastmath, always_inline, threads = thr,
            free_surface, use_geo_fs, use_wall_stamp, incremental, zero_incremental_guess,
            has_rhs_override, need_assemble, store_mg_meta, kernel_gradient_renormalization,
            type_signature = pipeline_key.type_signature,
        )
        if !(pipeline_prep_key in ws.pipeline_prepared)
            _prewarm_ppe_graph_pipeline!(pipeline_plan, Pressure)
            push!(ws.pipeline_prepared, pipeline_prep_key)
        end
        pipeline_pointers = _pcg_graph_pointer_signature(
            ws,
            (
                Pressure, Position, Velocity, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, Density, partitioned ? WallCellStart : nothing,
                partitioned ? WallRowMask : nothing, stamp_arr,
                _rhs_override, _diag_override, _free_surface_override, _flags_override, device_dt,
            ),
            mg, coarse_variant,
        )
        pipeline_signature = (
            pipeline_pointers,
            (
                SimKernel, m0, rho0, g_T, gauge, maxiter,
                free_surface, free_surface_detection, free_surface_threshold,
                free_surface_lambda_low, free_surface_lambda_high, density_invariant,
                density_relaxation, kernel_gradient_renormalization,
                renormalization_min_eigenvalue, update_density, incremental,
                incremental_guess_is_zero, has_rhs_override, open_cfg, periodicity,
                need_assemble, mg === nothing ? 0 : mg.capacity,
                mg === nothing ? 0 : mg.generation,
                use_fp16_weights, kmax, n_slices, w_scale, inv_w_scale,
                cheb_degree, cheb_alpha, cheb_beta, eff_mg_iters, mg_alpha, mg_beta,
            ),
        )
        enqueue_first_pipeline = () -> begin
            _enqueue_ppe_initial_pipeline!(pipeline_plan)
            _enqueue_pcg_chunk!(
                Pressure, ws, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                ws.pcg_scalars, ws.pcg_flags, first_span, start_phase,
                part_val, clip_val, fastmath, always_inline, thr, fblocks,
                precond_id, cheb_degree, cheb_alpha, cheb_beta,
                mg, mg_single_block, mg_blocks, eff_mg_iters, mg_alpha, mg_beta, cache_mode, w_scale,
            )
            first_finalizes && _enqueue_ppe_graph_finalization!(
                Pressure, ws, Position, ParticleType, GroupMarker,
                nf_dev, open_cfg, rho0, g_T, incremental, thr, fblocks,
            )
        end
        if !_launch_or_update_pcg_graph!(ws, pipeline_key, pipeline_signature, enqueue_first_pipeline)
            ws.graph_capture_failures += 1
            ws.direct_batches += 1
            enqueue_first_pipeline()
        elseif can_fast_graph
            captured_exec = get(ws.graphs, pipeline_key, nothing)
            if captured_exec !== nothing
                _store_fast_graph!(ws, PPEFastGraphEntry(
                    captured_exec, fg_flags, fg_ints, fg_floats, fg_ptrs,
                    typeof(SimKernel), typeof(Position), typeof(Velocity),
                    typeof(ParticleType), typeof(GroupMarker),
                ))
            end
        end
    else
        _enqueue_ppe_initial_pipeline!(pipeline_plan)
        ws.direct_batches += 1
    end

    if use_graph && maxiter > 0
        enqueued = first_span
        if first_finalizes && _batch_slot == 0
            _readback_pcg_state!(ws, device_dt, dt_readback_host)
            status, iters_done, device_status = _update_pcg_host_status!(ws)
            pipeline_finalized = device_status != Int32(0) || iters_done >= maxiter
            pcg_done = status != Int32(0) || iters_done >= maxiter
        end
    end

    if mg !== nothing
        if store_mg_meta
            mg.meta_loaded = true
        end
        if need_assemble
            mg.assembled = true
            mg.assembled_key = mg_akey
            mg.assembled_meta = cmeta
            mg.folded_operator = folded_operator
            mg.steps_since_assemble = 0
            ws.coarse_assemblies += 1
        else
            mg.steps_since_assemble += 1
            ws.coarse_reuses += 1
        end
    end

    if _batch_slot != 0
        @cuda threads=1 blocks=1 _save_step_record!(ws.step_batch.device, _batch_slot, ws.pcg_scalars,
            ws.pcg_flags, device_dt, Float64(dt))
        return nothing
    end

    while enqueued < maxiter && !pcg_done
        remaining = first_chunk - enqueued
        chunk_size = use_graph && remaining > 0 ? min(6, remaining) : min(base_chunk, maxiter - enqueued)
        finalizes = chunk_size >= remaining
        repeats = 1
        start_phase = mod(enqueued, 6)
        if use_graph
            prep_key = (precond_id, chunk_size, start_phase, partitioned, use_clip, fastmath, mg_single_block, Int(cache_mode))
            if !(prep_key in ws.graph_prepared)
                stopped_flags = CUDA.fill(Int32(1), PCG_NUM_FLAGS)
                try
                    _enqueue_pcg_chunk!(
                        Pressure, ws, Position, ParticleType, GroupMarker, CellStart, CellID,
                        nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                        ws.pcg_scalars, stopped_flags, chunk_size, start_phase,
                        part_val, clip_val, fastmath, always_inline, thr, fblocks,
                        precond_id, cheb_degree, cheb_alpha, cheb_beta,
                        mg, mg_single_block, mg_blocks, eff_mg_iters, mg_alpha, mg_beta, cache_mode, w_scale,
                    )
                finally
                    CUDA.synchronize()
                    CUDA.unsafe_free!(stopped_flags)
                end
                push!(ws.graph_prepared, prep_key)
            end
            chunk_key = (
                kind = :pcg_chunk,
                n, launch_nf, chunk_size, precond_id, start_phase,
                mg_key_blocks, precond_param, cache_mode, partitioned, use_clip,
                fastmath, always_inline, threads = thr, finalizes,
                type_signature = (
                    typeof(Pressure), typeof(Position), typeof(ParticleType), typeof(GroupMarker),
                    typeof(CellStart), typeof(CellID), typeof(nf_dev), typeof(grid),
                    typeof(SimKernel), typeof(open_cfg), typeof(periodicity),
                ),
            )
            chunk_pointers = _pcg_graph_pointer_signature(
                ws,
                (Pressure, Position, ParticleType, GroupMarker, CellStart, CellID, nf_dev, grid),
                mg, coarse_variant,
            )
            chunk_signature = (
                chunk_pointers,
                (
                    SimKernel, neg2_vol0, open_cfg, periodicity, precond_id,
                    cheb_degree, cheb_alpha, cheb_beta, eff_mg_iters,
                    mg_alpha, mg_beta, mg_blocks, cache_mode, w_scale,
                    mg === nothing ? 0 : mg.capacity, rho0, g_T, incremental,
                ),
            )
            enqueue_chunk = () -> begin
                _enqueue_pcg_chunk!(
                    Pressure, ws, Position, ParticleType, GroupMarker, CellStart, CellID,
                    nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                    ws.pcg_scalars, ws.pcg_flags, chunk_size, start_phase,
                    part_val, clip_val, fastmath, always_inline, thr, fblocks,
                    precond_id, cheb_degree, cheb_alpha, cheb_beta,
                    mg, mg_single_block, mg_blocks, eff_mg_iters, mg_alpha, mg_beta, cache_mode, w_scale,
                )
                finalizes && _enqueue_ppe_graph_finalization!(
                    Pressure, ws, Position, ParticleType, GroupMarker,
                    nf_dev, open_cfg, rho0, g_T, incremental, thr, fblocks,
                )
            end
            if !_launch_or_update_pcg_graph!(ws, chunk_key, chunk_signature, enqueue_chunk)
                ws.graph_capture_failures += 1
                ws.direct_batches += 1
                enqueue_chunk()
            elseif !finalizes
                # Leave 1:6 iterations for the graph carrying finalization.
                repeats = (remaining - 1) ÷ 6
                exec = ws.graphs[chunk_key]
                for _ in 2:repeats
                    CUDA.launch(exec)
                end
                ws.graph_batches += repeats - 1
            end
        else
            ws.direct_batches += 1
            _enqueue_pcg_chunk!(
                Pressure, ws, Position, ParticleType, GroupMarker, CellStart, CellID,
                nf_dev, grid, SimKernel, neg2_vol0, open_cfg, periodicity,
                ws.pcg_scalars, ws.pcg_flags, chunk_size, start_phase,
                part_val, clip_val, fastmath, always_inline, thr, fblocks,
                precond_id, cheb_degree, cheb_alpha, cheb_beta,
                mg, mg_single_block, mg_blocks, eff_mg_iters, mg_alpha, mg_beta, cache_mode, w_scale,
            )
        end
        enqueued += repeats * chunk_size
        finalizes || continue
        _readback_pcg_state!(ws, device_dt, dt_readback_host)
        status, iters_done, device_status = _update_pcg_host_status!(ws)
        if use_graph
            pipeline_finalized = device_status != Int32(0) || iters_done >= maxiter
        end
        pcg_done = status != Int32(0) || iters_done >= maxiter
    end

    status = ws.pcg_flags_host[FL_STATUS]
    iter = Int(ws.pcg_flags_host[FL_ITERS])
    has_dirichlet = ws.pcg_flags_host[FL_N_DIR] > Int32(0)
    n_fs = Int(ws.pcg_flags_host[FL_N_FS])
    b2 = ws.pcg_scalars_host[SC_B2]
    r2 = ws.pcg_scalars_host[SC_LAST_R2]

    if status == Int32(3)
        if has_dirichlet && !pipeline_finalized
            @cuda threads=thr blocks=fblocks ppe_set_dirichlet_pressure_kernel!(
                Pressure, ws.free_surface, Position, ParticleType, GroupMarker, nf_dev,
                open_cfg, rho0, g_T, incremental,
            )
        end
        ws.last_pcg_iters = 0
        ws.last_rel_res = 0.0
        ws.last_free_surface_count = n_fs
        ws.total_steps += 1
        ws.total_free_surface_count += n_fs
        ws.max_free_surface_count = max(ws.max_free_surface_count, n_fs)
        ws.interval_steps += 1
        return (0, 0.0)
    end

    if !pipeline_finalized
        if has_dirichlet
            # Preserve Dirichlet p = 0 on free surface and p = p_out on outlet buffers
            @cuda threads=thr blocks=fblocks ppe_set_dirichlet_pressure_kernel!(
                Pressure, ws.free_surface, Position, ParticleType, GroupMarker, nf_dev,
                open_cfg, rho0, g_T, incremental,
            )
        else
            # Zero-sync closed-Neumann pressure mean removal
            @cuda threads=1 blocks=1 ppe_zero_sum_kernel!(ws.pcg_scalars, nothing, false)
            @cuda threads=thr blocks=fblocks ppe_sum_fluid_kernel!(
                Pressure, ParticleType, GroupMarker, nf_dev, open_cfg, ws.pcg_scalars, nothing, false,
            )
            @cuda threads=thr blocks=fblocks ppe_subtract_mean_kernel!(
                Pressure, ParticleType, GroupMarker, nf_dev, open_cfg, ws.pcg_scalars, ws.pcg_flags, false,
            )
        end
    end

    rel = (b2 > 0.0 && isfinite(b2) && isfinite(r2)) ? sqrt(max(0.0, r2) / b2) : 0.0
    return _record_pcg_result!(ws, iter, rel, n_fs)
end

function _record_pcg_result!(ws, iter, rel, n_fs)
    ws.last_pcg_iters = iter
    ws.last_rel_res = rel
    ws.last_free_surface_count = n_fs
    ws.total_pcg_iters += iter
    ws.total_steps += 1
    ws.max_rel_res = max(ws.max_rel_res, rel)
    ws.total_free_surface_count += n_fs
    ws.max_free_surface_count = max(ws.max_free_surface_count, n_fs)
    ws.interval_pcg_iters += iter
    ws.interval_steps += 1
    ws.interval_max_rel_res = max(ws.interval_max_rel_res, rel)
    return (iter, rel)
end

@inline _mixed_sph_kernel(kernel::CubicSpline) =
    CubicSpline{Float32}(Float32(kernel.eps))
@inline _mixed_sph_kernel(kernel) = kernel

@inline function _ppe_true_residual_relative(ws::PPEWorkspace{Float64})
    b2 = ws.pcg_scalars_host[SC_B2]
    r2 = ws.pcg_scalars_host[SC_LAST_R2]
    return (b2 > 0.0 && isfinite(b2) && isfinite(r2)) ? sqrt(max(0.0, r2) / b2) : 0.0
end

@inline function _ppe_true_residual_converged(ws::PPEWorkspace{Float64}, rtol::Real)
    ws.pcg_flags_host[FL_STATUS] == Int32(3) && return true
    b2 = ws.pcg_scalars_host[SC_B2]
    r2 = ws.pcg_scalars_host[SC_LAST_R2]
    return b2 > 0.0 && isfinite(b2) && isfinite(r2) &&
           sqrt(max(0.0, r2) / b2) <= abs(Float64(rtol))
end

function _ppe_update_true_residual!(
    Pressure::CuVector{Float64},
    ws::PPEWorkspace{Float64},
    Position,
    ParticleType,
    CellStart,
    grid,
    SimKernel::SPHKernelInstance{<:Any, D, Float64},
    SimConstants,
    options::NamedTuple,
) where {D}
    n = length(Position)
    m0 = Float64(SimConstants.m₀)
    rho0 = Float64(SimConstants.ρ₀)
    partitioned = options.WallCellStart !== nothing && options.n_fluid_dev !== nothing
    nf_dev = partitioned ? options.n_fluid_dev : nothing
    launch_nf = (partitioned && 0 <= options.n_fluid <= n) ? options.n_fluid : n
    threads = _warp_threads(options.threads)
    blocks = max(1, cld(launch_nf, threads))
    open_cfg = options.open_boundary === nothing ? nothing :
        (hasproperty(options.open_boundary, :configuration) ? options.open_boundary.configuration : options.open_boundary)

    @cuda threads=1 blocks=1 ppe_zero_last_r2_kernel!(ws.pcg_scalars)
    launch_ppe_apply!(
        ws.Ad, Pressure, ws, Position, ParticleType, CellStart, grid, SimKernel, m0, rho0;
        gauge = Float64(options.gauge),
        free_surface = options.free_surface,
        GroupMarker = options.GroupMarker,
        open_boundary = open_cfg,
        periodicity = options.periodicity,
        CellID = options.CellID,
        n_fluid_dev = nf_dev,
        n_fluid = launch_nf,
        partitioned,
        sph_clip = options.sph_clip,
        fastmath = options.fastmath,
        always_inline = options.always_inline,
        use_device_state = true,
        threads,
    )
    @cuda threads=threads blocks=blocks ppe_true_residual_dot_kernel!(
        ws.r, ws.b, ws.Ad, ws.free_surface, nf_dev, ws.pcg_scalars,
    )
    _readback_pcg_state!(ws)
    return _ppe_true_residual_relative(ws)
end

function _solve_ppe_mixed!(
    Pressure::CuVector{Float64},
    ws::PPEWorkspace{Float64},
    Position,
    Velocity,
    ParticleType,
    CellStart,
    grid,
    SimKernel::SPHKernelInstance{<:Any, D, Float64},
    SimConstants,
    dt::Real,
    options::NamedTuple,
) where {D}
    n = length(Position)
    base_total_iters = ws.total_pcg_iters
    base_total_steps = ws.total_steps
    base_max_rel_res = ws.max_rel_res
    base_total_fs = ws.total_free_surface_count
    base_max_fs = ws.max_free_surface_count
    base_interval_iters = ws.interval_pcg_iters
    base_interval_steps = ws.interval_steps
    base_interval_max_rel = ws.interval_max_rel_res
    mixed = nothing
    inner = nothing
    inner_graph_batches = 0
    inner_direct_batches = 0
    inner_graph_failures = 0
    inner_readbacks = 0
    inner_coarse_assemblies = 0
    inner_coarse_reuses = 0

    prep_options = merge(options, (;
        maxiter = 0,
        preconditioner = :jacobi,
        use_graph = false,
        cache_weights = false,
        cache_weights_fp16 = false,
    ))
    solve_ppe!(
        Pressure, ws, Position, Velocity, ParticleType, CellStart, grid, SimKernel,
        SimConstants, dt; prep_options..., mixed_precision = false,
    )
    rel = if ws.pcg_flags_host[FL_STATUS] == Int32(3)
        0.0
    else
        _ppe_update_true_residual!(
            Pressure, ws, Position, ParticleType, CellStart, grid, SimKernel,
            SimConstants, options,
        )
    end
    total_iters = 0
    strict_fallback = false

    if !_ppe_true_residual_converged(ws, options.rtol)
        mixed = _ensure_mixed_ppe_workspace!(ws, n)
        inner = mixed.solver
        inner_graph_batches = inner.graph_batches
        inner_direct_batches = inner.direct_batches
        inner_graph_failures = inner.graph_capture_failures
        inner_readbacks = inner.readbacks
        inner_coarse_assemblies = inner.coarse_assemblies
        inner_coarse_reuses = inner.coarse_reuses
        kernel32 = SPHKernelInstance{D, Float32}(
            _mixed_sph_kernel(SimKernel.kernel);
            h = Float32(SimKernel.h),
            k = Float32(SimKernel.k),
            sph_clip_padding = Float32(SimKernel.sph_clip_H - SimKernel.H),
        )
        inner_rtol = max(abs(Float64(options.rtol)), Float64(sqrt(eps(Float32))))
        inner_options = merge(options, (;
            rtol = inner_rtol,
            incremental = true,
            incremental_guess_is_zero = true,
            _rhs_override = ws.r,
            _diag_override = ws.diag,
            _free_surface_override = ws.free_surface,
            _flags_override = ws.pcg_flags,
        ))
        threads = _warp_threads(options.threads)
        blocks = max(1, cld(n, threads))
        nf_dev = options.WallCellStart !== nothing && options.n_fluid_dev !== nothing ?
                 options.n_fluid_dev : nothing

        for pass in 1:2
            _ppe_true_residual_converged(ws, options.rtol) && break
            fill!(mixed.correction, zero(Float32))
            pass_options = pass == 1 ? inner_options :
                          merge(inner_options, (; reassemble_coarse = false))
            iter, _ = solve_ppe!(
                mixed.correction, inner, Position, Velocity, ParticleType, CellStart, grid,
                kernel32, SimConstants, dt; pass_options...,
            )
            total_iters += iter
            @cuda threads=threads blocks=blocks ppe_add_correction_kernel!(
                Pressure, mixed.correction, nf_dev,
            )
            rel = _ppe_update_true_residual!(
                Pressure, ws, Position, ParticleType, CellStart, grid, SimKernel,
                SimConstants, options,
            )
        end
    end

    if !_ppe_true_residual_converged(ws, options.rtol) && options.maxiter > 0
        strict_fallback = true
        exact_options = merge(options, (; mixed_precision = false))
        iter, rel = solve_ppe!(
            Pressure, ws, Position, Velocity, ParticleType, CellStart, grid, SimKernel,
            SimConstants, dt; exact_options...,
        )
        total_iters += iter
    end

    n_fs = ws.last_free_surface_count
    if !strict_fallback && ws.pcg_flags_host[FL_STATUS] != Int32(3)
        ws.pcg_flags_host[FL_STATUS] = Int32(1)
    end
    ws.pcg_flags_host[FL_ITERS] = Int32(total_iters)
    ws.pcg_flags_host[FL_MAXITER] = Int32(options.maxiter)
    ws.last_pcg_iters = total_iters
    ws.last_rel_res = rel
    ws.total_pcg_iters = base_total_iters + total_iters
    ws.total_steps = base_total_steps + 1
    ws.max_rel_res = max(base_max_rel_res, rel)
    ws.last_free_surface_count = n_fs
    ws.total_free_surface_count = base_total_fs + n_fs
    ws.max_free_surface_count = max(base_max_fs, n_fs)
    ws.interval_pcg_iters = base_interval_iters + total_iters
    ws.interval_steps = base_interval_steps + 1
    ws.interval_max_rel_res = max(base_interval_max_rel, rel)
    if inner !== nothing
        ws.graph_batches += inner.graph_batches - inner_graph_batches
        ws.direct_batches += inner.direct_batches - inner_direct_batches
        ws.graph_capture_failures += inner.graph_capture_failures - inner_graph_failures
        ws.graph_capture_error === nothing && (ws.graph_capture_error = inner.graph_capture_error)
        ws.readbacks += inner.readbacks - inner_readbacks
        ws.coarse_assemblies += inner.coarse_assemblies - inner_coarse_assemblies
        ws.coarse_reuses += inner.coarse_reuses - inner_coarse_reuses
    end
    return (total_iters, rel)
end

