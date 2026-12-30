# Included in GPUKernels.jl

"""
    ActiveWallWorkspace

Order-preserving, cell-sorted compact wet-wall and wet-ghost-owner index lists
rebuilt once per cell-list rebuild for partitioned, non-periodic dense grids.
Uses an exact triangle-inequality distance filter (`H + rebuild_limit` for Fixed
walls, `H + 2 * rebuild_limit` for Moving/Floating walls) and prefix-sum stream
compaction so wet walls stay in strict cell-sorted order for full warp
coherence and L1/L2 cache coalescing, while keeping CUDA graph launch
dimensions stable via hysteresis bucketing (`wall_launch_cap`,
`ghost_launch_cap`).
"""
mutable struct ActiveWallWorkspace
    wall_indices::CuVector{Int32}
    wall_count_dev::CuVector{Int32}
    wall_count_host::Vector{Int32}
    wall_launch_cap::Int
    ghost_owners::CuVector{Int32}
    ghost_count_dev::CuVector{Int32}
    ghost_count_host::Vector{Int32}
    ghost_launch_cap::Int
    flags::CuVector{Int32}
    offsets::CuVector{Int32}
    last_wet_walls::Int
    last_wet_ghosts::Int
end

function ActiveWallWorkspace(n_wall::Integer, nghost::Integer = 0)
    nw = max(0, Int(n_wall))
    ng = max(0, Int(nghost))
    n_scratch = max(nw, ng)
    return ActiveWallWorkspace(
        CuVector{Int32}(undef, nw),
        CUDA.zeros(Int32, 1),
        Int32[0],
        0,
        CuVector{Int32}(undef, ng),
        CUDA.zeros(Int32, 1),
        Int32[0],
        0,
        CuVector{Int32}(undef, n_scratch),
        CuVector{Int32}(undef, n_scratch),
        nw,
        ng,
    )
end

@inline function active_wall_subset(aw::Union{Nothing, ActiveWallWorkspace})
    (aw === nothing || aw.wall_launch_cap <= 0) && return nothing, 0
    return ActiveWallSubset(aw.wall_indices, aw.wall_count_dev), aw.wall_launch_cap
end

@inline function active_ghost_subset(aw::Union{Nothing, ActiveWallWorkspace})
    (aw === nothing || aw.ghost_launch_cap <= 0) && return nothing, 0
    return ActiveWallSubset(aw.ghost_owners, aw.ghost_count_dev), aw.ghost_launch_cap
end

function _next_wall_launch_cap(n_wet::Int, n_total::Int, prev_cap::Int)
    # Only activate culling when at least 25% of walls are dry.
    (n_total < 256 || n_wet * 4 >= 3 * n_total) && return 0
    if prev_cap > 0 && n_wet <= prev_cap && n_wet * 2 >= prev_cap
        return prev_cap
    end
    raw = max(256, n_wet + max(256, n_wet ÷ 4))
    cap = cld(raw, 256) * 256
    return cap >= n_total ? 0 : cap
end

@inline _sub_tuple(a::NTuple{D, Int32}, b::NTuple{D, Int32}) where {D} = ntuple(d -> @inbounds(a[d] - b[d]), Val(D))

@inline function _point_has_fluid_within(Position, CellStart, grid::CellGrid{2, R, Rx},
                                         xq::SVector{2, TP}, lg::NTuple{2, Int32},
                                         pad_x::Int32, pad_y::Int32, rcut2::T) where {R, Rx, TP, T}
    n1, n2 = grid.dims
    rx = Int32(Rx) + pad_x
    r = Int32(R) + pad_y
    xlo = max(lg[1] - rx, Int32(0))
    xhi = min(lg[1] + rx, n1 - Int32(1))
    xlo <= xhi || return false
    span = xhi - xlo + Int32(1)
    @inbounds for dy in -r:r
        ly = lg[2] + dy
        if (ly >= Int32(0)) & (ly < n2)
            row0 = Int32(1) + xlo + n1 * ly
            jlo = CellStart[row0] + Int32(1)
            jhi = CellStart[row0 + span]
            for j in jlo:jhi
                d = SVector{2, T}(xq - Position[j])
                if dot(d, d) <= rcut2
                    return true
                end
            end
        end
    end
    return false
end

@inline function _point_has_fluid_within(Position, CellStart, grid::CellGrid{3, R, Rx},
                                         xq::SVector{3, TP}, lg::NTuple{3, Int32},
                                         pad_x::Int32, pad_y::Int32, rcut2::T) where {R, Rx, TP, T}
    n1, n2, n3 = grid.dims
    rx = Int32(Rx) + pad_x
    r = Int32(R) + pad_y
    xlo = max(lg[1] - rx, Int32(0))
    xhi = min(lg[1] + rx, n1 - Int32(1))
    xlo <= xhi || return false
    span = xhi - xlo + Int32(1)
    n12 = n1 * n2
    @inbounds for dz in -r:r
        lz = lg[3] + dz
        if (lz >= Int32(0)) & (lz < n3)
            zbase = n12 * lz
            for dy in -r:r
                ly = lg[2] + dy
                if (ly >= Int32(0)) & (ly < n2)
                    row0 = Int32(1) + xlo + n1 * ly + zbase
                    jlo = CellStart[row0] + Int32(1)
                    jhi = CellStart[row0 + span]
                    for j in jlo:jhi
                        d = SVector{3, T}(xq - Position[j])
                        if dot(d, d) <= rcut2
                            return true
                        end
                    end
                end
            end
        end
    end
    return false
end

@inline function _point_has_fluid_within(Position, CellStart, grid::YMajorCellGrid{R, Rx},
                                         xq::SVector{3, TP}, lg::NTuple{3, Int32},
                                         pad_x::Int32, pad_y::Int32, rcut2::T) where {R, Rx, TP, T}
    n1, n2, n3 = grid.dims
    rx = Int32(Rx) + pad_x
    r = Int32(R) + pad_y
    xlo = max(lg[1] - rx, Int32(0))
    xhi = min(lg[1] + rx, n1 - Int32(1))
    xlo <= xhi || return false
    span = xhi - xlo + Int32(1)
    n13 = n1 * n3
    @inbounds for dy in -r:r
        ly = lg[2] + dy
        if (ly >= Int32(0)) & (ly < n2)
            ybase = n13 * ly
            for dz in -r:r
                lz = lg[3] + dz
                if (lz >= Int32(0)) & (lz < n3)
                    row0 = Int32(1) + xlo + n1 * lz + ybase
                    jlo = CellStart[row0] + Int32(1)
                    jhi = CellStart[row0 + span]
                    for j in jlo:jhi
                        d = SVector{3, T}(xq - Position[j])
                        if dot(d, d) <= rcut2
                            return true
                        end
                    end
                end
            end
        end
    end
    return false
end

@inline function _reset_dry_wall_density!(Density, Velocity, vel_rho, InvDensity, Pressure,
                                          i::Int32, ρ_val::T, p_val::T) where {T}
    @inbounds begin
        if vel_rho isa AbstractVector{VelRhoP{2, Float32}}
            v_cur = load_vel_rho(vel_rho, i).vel
            store_vel_rho_p!(vel_rho, i, v_cur, ρ_val, p_val)
        else
            Density === nothing || (Density[i] = ρ_val)
            if vel_rho !== nothing && !(Density isa VelRhoRhoView)
                store_vel_rho!(vel_rho, i, Velocity[i], ρ_val)
            end
        end
        store_inverse_density!(InvDensity, i, ρ_val)
        store_pressure!(Pressure, i, p_val)
    end
    return nothing
end

function mark_wet_walls_kernel!(
    flags::AbstractVector{Int32},
    Position::AbstractVector{SVector{D, TP}},
    CellStart::AbstractVector{Int32},
    CellID::AbstractVector{Int32},
    ParticleType::AbstractVector,
    n_fluid_dev::AbstractVector{Int32},
    gridarg,
    n::Int32,
    pad_x_dyn::Int32,
    pad_y_dyn::Int32,
    rcut2_fixed::T,
    rcut2_dyn::T,
    # Optional dry-wall reset state
    Density, Velocity, vel_rho, InvDensity, Pressure,
    Density_half, vel_rho_half, InvDensity_half, Pressure_half,
    dρdtI, boundary_data, isph_p, isph_p2,
    ρ₀::T, c₀::T, p_bg::T,
    ::Val{ResetMode},
) where {D, TP, T, ResetMode}
    t = thread_index()
    nf = @inbounds n_fluid_dev[1]
    i = nf + t
    i <= n || return nothing
    grid = load_grid(gridarg)
    @inbounds ptype = ParticleType[i]
    wet = false
    if ptype != Frozen
        c = @inbounds CellID[i]
        lg = local_coords(grid, c)
        xi = @inbounds Position[i]
        is_fixed = ptype == Fixed
        px = is_fixed ? Int32(0) : pad_x_dyn
        py = is_fixed ? Int32(0) : pad_y_dyn
        rc2 = is_fixed ? rcut2_fixed : rcut2_dyn
        wet = _point_has_fluid_within(Position, CellStart, grid, xi, lg, px, py, rc2)
    end
    @inbounds flags[t] = wet ? Int32(1) : Int32(0)
    wet && return nothing
    # Dry wall reset so skipped dry walls match unculled state exactly.
    @inbounds begin
        if ResetMode === :salih && boundary_data !== nothing
            slot = boundary_data.slots === nothing ? i : boundary_data.slots[i]
            boundary_data.active[slot] = false
            v_wall = Velocity[i]
            _reset_dry_wall_density!(Density, Velocity, vel_rho, InvDensity, Pressure, i, ρ₀, p_bg)
            if Density_half !== nothing && Density_half !== Density
                _reset_dry_wall_density!(Density_half, Velocity, vel_rho_half, InvDensity_half, Pressure_half, i, ρ₀, p_bg)
            end
            boundary_data.velocity === nothing || (boundary_data.velocity[slot] = v_wall)
            boundary_data.tangent_velocity[slot] = v_wall
            if hasproperty(boundary_data, :wall_normals)
                boundary_data.wall_normals[slot] = zero(v_wall)
            end
        elseif ResetMode === :simple_or_dbc
            dρdtI === nothing || (dρdtI[i] = zero(T))
            if Density !== nothing
                ρ_cur = vel_rho !== nothing ? load_vel_rho(vel_rho, i).rho : Density[i]
                p_cur = EquationOfStateGamma7(ρ_cur, c₀, ρ₀, inv(ρ₀), p_bg)
                store_inverse_density!(InvDensity, i, ρ_cur)
                store_pressure!(Pressure, i, p_cur)
                if Density_half !== nothing && Density_half !== Density
                    _reset_dry_wall_density!(Density_half, Velocity, vel_rho_half, InvDensity_half, Pressure_half, i, ρ_cur, p_cur)
                end
            end
        elseif ResetMode === :isph_adami
            isph_p === nothing || (isph_p[i] = zero(eltype(isph_p)))
            isph_p2 === nothing || (isph_p2[i] = zero(eltype(isph_p2)))
        end
    end
    return nothing
end

function scatter_wet_walls_kernel!(
    wet_indices::CuDeviceVector{Int32},
    wet_count::CuDeviceVector{Int32},
    flags::CuDeviceVector{Int32},
    offsets::CuDeviceVector{Int32},
    n_fluid_dev::CuDeviceVector{Int32},
    n_wall::Int32,
)
    t = thread_index()
    t <= n_wall || return nothing
    @inbounds begin
        if t == n_wall
            wet_count[1] = offsets[n_wall]
        end
        if flags[t] != Int32(0)
            wet_indices[offsets[t]] = n_fluid_dev[1] + t
        end
    end
    return nothing
end

function mark_wet_ghost_owners_kernel!(
    flags::AbstractVector{Int32},
    Position::AbstractVector{SVector{D, TP}},
    GhostPoints::AbstractVector,
    GhostIndex::AbstractVector{Int32},
    ParticleType::AbstractVector,
    CellStart::AbstractVector{Int32},
    gridarg,
    H_inv::T,
    nghost::Int32,
    pad_x_dyn::Int32,
    pad_y_dyn::Int32,
    rcut2_fixed::T,
    rcut2_dyn::T,
    ghost_cache,
    ::Val{SkipDynamicInCache},
    ::Val{Compact},
    # Optional dry-wall reset state
    Density, Velocity, vel_rho, InvDensity, Pressure,
    Density_half, vel_rho_half, InvDensity_half, Pressure_half,
    boundary_data,
    ρ₀::T, c₀::T, p_bg::T,
    ::Val{ResetMode},
) where {D, T, TP, SkipDynamicInCache, Compact, ResetMode}
    owner = thread_index()
    owner <= nghost || return nothing
    @inbounds i = GhostIndex[owner]
    @inbounds ptype = ParticleType[i]
    wet = false
    skip_reset = false
    if ptype != Frozen
        if ghost_cache !== nothing
            @inbounds mask = ghost_cache.meta[owner].row_mask
            if mask == GHOST_CACHE_DYNAMIC_MASK
                if SkipDynamicInCache
                    skip_reset = true
                else
                    grid = load_grid(gridarg)
                    slot = Compact ? owner : i
                    @inbounds gp = GhostPoints[slot]
                    cg = cell_coords(gp, bin_scale(grid, TP(H_inv)))
                    lg = _sub_tuple(cg, grid.origin)
                    wet = _point_has_fluid_within(Position, CellStart, grid, gp, lg, pad_x_dyn, pad_y_dyn, rcut2_dyn)
                end
            elseif mask != UInt32(0)
                grid = load_grid(gridarg)
                slot = Compact ? owner : i
                @inbounds gp = GhostPoints[slot]
                @inbounds lg = ghost_cache.meta[owner].lg
                wet = _point_has_fluid_within(Position, CellStart, grid, gp, lg, Int32(0), Int32(0), rcut2_fixed)
            end
        else
            grid = load_grid(gridarg)
            slot = Compact ? owner : i
            @inbounds gp = GhostPoints[slot]
            cg = cell_coords(gp, bin_scale(grid, TP(H_inv)))
            lg = _sub_tuple(cg, grid.origin)
            is_fixed = ptype == Fixed
            px = is_fixed ? Int32(0) : pad_x_dyn
            py = is_fixed ? Int32(0) : pad_y_dyn
            rc2 = is_fixed ? rcut2_fixed : rcut2_dyn
            wet = _point_has_fluid_within(Position, CellStart, grid, gp, lg, px, py, rc2)
        end
    end
    @inbounds flags[owner] = wet ? Int32(1) : Int32(0)
    (wet || skip_reset) && return nothing
    @inbounds begin
        if ResetMode === :updated_mdbc && boundary_data !== nothing
            state_slot = boundary_data.slots === nothing ? i : owner
            boundary_data.active[state_slot] = false
            v_wall = Velocity[i]
            _reset_dry_wall_density!(Density, Velocity, vel_rho, InvDensity, Pressure, i, ρ₀, p_bg)
            if Density_half !== nothing && Density_half !== Density
                _reset_dry_wall_density!(Density_half, Velocity, vel_rho_half, InvDensity_half, Pressure_half, i, ρ₀, p_bg)
            end
            if hasproperty(boundary_data, :pressure)
                boundary_data.pressure[state_slot] = zero(T)
            end
            boundary_data.velocity === nothing || (boundary_data.velocity[state_slot] = v_wall)
            boundary_data.tangent_velocity[state_slot] = v_wall
        elseif ResetMode === :simple_mdbc
            if Density !== nothing
                ρ_cur = vel_rho !== nothing ? load_vel_rho(vel_rho, i).rho : Density[i]
                p_cur = EquationOfStateGamma7(ρ_cur, c₀, ρ₀, inv(ρ₀), p_bg)
                store_inverse_density!(InvDensity, i, ρ_cur)
                store_pressure!(Pressure, i, p_cur)
            end
        elseif ResetMode === :isph_vel && boundary_data !== nothing
            state_slot = boundary_data.slots === nothing ? i : owner
            boundary_data.tangent_velocity[state_slot] = Velocity[i]
        end
    end
    return nothing
end

function scatter_wet_owners_kernel!(
    wet_owners::CuDeviceVector{Int32},
    wet_count::CuDeviceVector{Int32},
    flags::CuDeviceVector{Int32},
    offsets::CuDeviceVector{Int32},
    nghost::Int32,
)
    owner = thread_index()
    owner <= nghost || return nothing
    @inbounds begin
        if owner == nghost
            wet_count[1] = offsets[nghost]
        end
        if flags[owner] != Int32(0)
            wet_owners[offsets[owner]] = owner
        end
    end
    return nothing
end

@inline _grid_reaches(::Type{<:AbstractCellGrid{D, R, Rx}}) where {D, R, Rx} = (Int(R), Int(Rx))

"""
    refresh_active_walls!(aw, Position, ParticleType, CellID, CellStart, n_fluid_dev,
                          n_fluid, n_total, grid, SimKernel, SimConstants, scan_ws; ...) -> Bool

Rebuild the cell-sorted compact wet-wall (and wet-ghost-owner) index lists
after a cell-list rebuild, resetting dry wall states so skipped dry walls
remain bit-for-bit identical to unculled kernels. Returns `true` if a bucketed
launch capacity changed (so callers can bump `cl.generation` to invalidate
cached CUDA graphs).
"""
function refresh_active_walls!(
    aw::Union{Nothing, ActiveWallWorkspace},
    Position, ParticleType, CellID, CellStart, n_fluid_dev,
    n_fluid::Int, n_total::Int, grid, SimKernel, SimConstants, scan_ws;
    GhostPoints = nothing, GhostNormals = nothing, GhostIndex = nothing,
    compact_ghosts::Val = Val(false),
    ghost_cache = nothing,
    Density = nothing, Velocity = nothing, vel_rho = nothing,
    InvDensity = nothing, Pressure = nothing,
    Density_half = nothing, vel_rho_half = nothing,
    InvDensity_half = nothing, Pressure_half = nothing,
    dρdtI = nothing, boundary_data = nothing, isph_p = nothing, isph_p2 = nothing,
    wall_reset_mode::Symbol = :none,
    ghost_reset_mode::Symbol = :none,
    rebuild_limit::Real = SimKernel.h,
)
    aw === nothing && return false
    n_wall = n_total - n_fluid
    if n_wall <= 0 || n_fluid <= 0
        changed = (aw.wall_launch_cap != 0) || (aw.ghost_launch_cap != 0)
        aw.wall_launch_cap = 0
        aw.ghost_launch_cap = 0
        aw.last_wet_walls = max(0, n_wall)
        aw.last_wet_ghosts = GhostIndex === nothing ? 0 : length(GhostIndex)
        return changed
    end
    nghost = (GhostIndex === nothing || isempty(GhostIndex)) ? 0 : length(GhostIndex)
    n_need = max(n_wall, nghost)
    if length(aw.wall_indices) < n_wall
        CUDA.unsafe_free!(aw.wall_indices)
        aw.wall_indices = CuVector{Int32}(undef, n_wall)
    end
    if length(aw.flags) < n_need
        CUDA.unsafe_free!(aw.flags)
        CUDA.unsafe_free!(aw.offsets)
        aw.flags = CuVector{Int32}(undef, n_need)
        aw.offsets = CuVector{Int32}(undef, n_need)
    end
    T = eltype(SimConstants.ρ₀)
    G = grid isa AbstractArray ? eltype(grid) : typeof(grid)
    R, Rx = _grid_reaches(G)
    # Exact triangle-inequality safety radius: before the next rebuild, any
    # fluid particle moves by < rebuild_limit (Fixed wall: 0; Moving/Floating:
    # < rebuild_limit), plus a 1% floating-point safety margin.
    r_fixed = T(1.01 * (Float64(SimKernel.H) + Float64(rebuild_limit)))
    r_dyn = T(1.01 * (Float64(SimKernel.H) + 2.0 * Float64(rebuild_limit)))
    rcut2_fixed = r_fixed * r_fixed
    rcut2_dyn = r_dyn * r_dyn
    pad_x = Int32(max(1, ceil(Int, Float64(rebuild_limit) * Float64(Rx) / Float64(SimKernel.H))))
    pad_y = Int32(max(1, ceil(Int, Float64(rebuild_limit) * Float64(R) / Float64(SimKernel.H))))

    flags_w = view(aw.flags, 1:n_wall)
    offsets_w = view(aw.offsets, 1:n_wall)
    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n_wall, ELEMENTWISE_THREADS) mark_wet_walls_kernel!(
        flags_w, Position, CellStart, CellID, ParticleType, n_fluid_dev,
        grid, Int32(n_total), pad_x, pad_y, rcut2_fixed, rcut2_dyn,
        Density, Velocity, vel_rho, InvDensity, Pressure,
        Density_half, vel_rho_half, InvDensity_half, Pressure_half,
        dρdtI, boundary_data, isph_p, isph_p2,
        T(SimConstants.ρ₀), T(SimConstants.c₀), T(SimConstants.BackgroundPressure),
        Val(wall_reset_mode),
    )
    GPUCellGrid.scan_int32!(scan_ws, offsets_w, flags_w; inclusive = true)
    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n_wall, ELEMENTWISE_THREADS) scatter_wet_walls_kernel!(
        aw.wall_indices, aw.wall_count_dev, flags_w, offsets_w, n_fluid_dev, Int32(n_wall),
    )

    has_dyn = ghost_cache !== nothing && ghost_cache.dynamic_owners !== nothing && !isempty(ghost_cache.dynamic_owners)
    if nghost > 0 && GhostPoints !== nothing
        if length(aw.ghost_owners) < nghost
            CUDA.unsafe_free!(aw.ghost_owners)
            aw.ghost_owners = CuVector{Int32}(undef, nghost)
        end
        flags_g = view(aw.flags, 1:nghost)
        offsets_g = view(aw.offsets, 1:nghost)
        @cuda threads=ELEMENTWISE_THREADS blocks=cld(nghost, ELEMENTWISE_THREADS) mark_wet_ghost_owners_kernel!(
            flags_g, Position, GhostPoints, GhostIndex, ParticleType, CellStart,
            grid, T(SimKernel.H⁻¹), Int32(nghost), pad_x, pad_y, rcut2_fixed, rcut2_dyn,
            ghost_cache, Val(has_dyn), compact_ghosts,
            Density, Velocity, vel_rho, InvDensity, Pressure,
            Density_half, vel_rho_half, InvDensity_half, Pressure_half,
            boundary_data,
            T(SimConstants.ρ₀), T(SimConstants.c₀), T(SimConstants.BackgroundPressure),
            Val(ghost_reset_mode),
        )
        GPUCellGrid.scan_int32!(scan_ws, offsets_g, flags_g; inclusive = true)
        @cuda threads=ELEMENTWISE_THREADS blocks=cld(nghost, ELEMENTWISE_THREADS) scatter_wet_owners_kernel!(
            aw.ghost_owners, aw.ghost_count_dev, flags_g, offsets_g, Int32(nghost),
        )
    end

    copyto!(aw.wall_count_host, aw.wall_count_dev)
    n_wet_walls = Int(aw.wall_count_host[1])
    aw.last_wet_walls = n_wet_walls
    new_wall_cap = _next_wall_launch_cap(n_wet_walls, n_wall, aw.wall_launch_cap)

    new_ghost_cap = 0
    if nghost > 0 && GhostPoints !== nothing
        copyto!(aw.ghost_count_host, aw.ghost_count_dev)
        n_wet_ghosts = Int(aw.ghost_count_host[1])
        aw.last_wet_ghosts = n_wet_ghosts
        new_ghost_cap = _next_wall_launch_cap(n_wet_ghosts, nghost, aw.ghost_launch_cap)
    else
        aw.last_wet_ghosts = 0
    end

    changed = (new_wall_cap != aw.wall_launch_cap) || (new_ghost_cap != aw.ghost_launch_cap)
    aw.wall_launch_cap = new_wall_cap
    aw.ghost_launch_cap = new_ghost_cap
    return changed
end
