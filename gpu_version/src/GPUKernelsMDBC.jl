# Included in GPUKernels.jl

#---------------------------------------------------------------
# mDBC: ghost node interpolation and density correction
#---------------------------------------------------------------

# Reference of a ghost node for `pair_vector`: the node itself in the working
# precision, or its cell relative form for the cell with global coordinates
# `cg` when the pair source holds `PosCell`s.
@inline mdbc_reference(::AbstractVector{<:SVector}, gp::SVector{D, TP}, cg, s) where {D, TP} = SVector{D, eltype(s)}(gp)
@inline mdbc_reference(::AbstractVector{<:PosCell}, gp::SVector{D, TP}, cg::NTuple{D, Int32}, s) where {D, TP} =
    pos_cell(gp, cg, s)

struct MDBCSymMatrix{D, S, T}
    a11::T
    row1::SVector{D, T}
    col1::SVector{D, T}
    sym::SVector{S, T}
end

@inline Base.zero(::Type{MDBCSymMatrix{D, S, T}}) where {D, S, T} =
    MDBCSymMatrix{D, S, T}(zero(T), zero(SVector{D, T}), zero(SVector{D, T}), zero(SVector{S, T}))

@inline function lanes_sum(A::MDBCSymMatrix{D, S, T}, ::Val{K}) where {D, S, T, K}
    K == 1 && return A
    return MDBCSymMatrix{D, S, T}(
        lanes_sum(A.a11, Val(K)),
        lanes_sum(A.row1, Val(K)),
        lanes_sum(A.col1, Val(K)),
        lanes_sum(A.sym, Val(K)),
    )
end

@inline _mdbc_init_matrix(::Val{2}, ::Type{T}, ::Val{true}) where {T} = zero(MDBCSymMatrix{2, 3, T})
@inline _mdbc_init_matrix(::Val{3}, ::Type{T}, ::Val{true}) where {T} = zero(MDBCSymMatrix{3, 6, T})
@inline _mdbc_init_matrix(::Val{D}, ::Type{T}, ::Val{false}) where {D, T} = zero(SMatrix{D + 1, D + 1, T, (D + 1) * (D + 1)})

@inline _mdbc_to_smatrix(A::SMatrix) = A
@inline function _mdbc_to_smatrix(A::MDBCSymMatrix{2, 3, T}) where {T}
    @inbounds return SMatrix{3, 3, T, 9}(
        A.a11, A.col1[1], A.col1[2],
        A.row1[1], A.sym[1], A.sym[2],
        A.row1[2], A.sym[2], A.sym[3],
    )
end
@inline function _mdbc_to_smatrix(A::MDBCSymMatrix{3, 6, T}) where {T}
    @inbounds return SMatrix{4, 4, T, 16}(
        A.a11, A.col1[1], A.col1[2], A.col1[3],
        A.row1[1], A.sym[1], A.sym[2], A.sym[3],
        A.row1[2], A.sym[2], A.sym[4], A.sym[5],
        A.row1[3], A.sym[3], A.sym[5], A.sym[6],
    )
end

@inline function _mdbc_accum_sym(A::MDBCSymMatrix{2, 3, T}, VⱼWᵢⱼ, Vⱼf, x::SVector{2}) where {T}
    xT = SVector{2, T}(x)
    vw = T(VⱼWᵢⱼ)
    g = T(Vⱼf) * xT
    @inbounds return MDBCSymMatrix{2, 3, T}(
        A.a11 + vw,
        A.row1 - vw * xT,
        A.col1 + g,
        SVector{3, T}(
            A.sym[1] - g[1] * xT[1],
            A.sym[2] - g[1] * xT[2],
            A.sym[3] - g[2] * xT[2],
        ),
    )
end

@inline function _mdbc_accum_sym(A::MDBCSymMatrix{3, 6, T}, VⱼWᵢⱼ, Vⱼf, x::SVector{3}) where {T}
    xT = SVector{3, T}(x)
    vw = T(VⱼWᵢⱼ)
    g = T(Vⱼf) * xT
    @inbounds return MDBCSymMatrix{3, 6, T}(
        A.a11 + vw,
        A.row1 - vw * xT,
        A.col1 + g,
        SVector{6, T}(
            A.sym[1] - g[1] * xT[1],
            A.sym[2] - g[1] * xT[2],
            A.sym[3] - g[1] * xT[3],
            A.sym[4] - g[2] * xT[2],
            A.sym[5] - g[2] * xT[3],
            A.sym[6] - g[3] * xT[3],
        ),
    )
end

# Accumulate the contributions of the fluid particles in the (1-based) index
# range `jlo:jhi` (every `K`-th starting at `lane`) to the ghost node `ref`,
# which lies in the stencil row `row` with `rowcell` the linear index of the
# cell of that row with the node's first coordinate (see `pair_vector`).
# Testing the fluid type before the support predicate lets the compiler
# schedule the type load independently of the distance calculation.
@inline function mdbc_range(b, A::MDBCSymMatrix{D, S, T}, jlo::Int32, jhi::Int32, lane::Int32, ::Val{K}, ref,
                            Pairs, rowcell::Int32, row, s, Density, ParticleType, SimKernel,
                            m₀, Velocity = nothing, InvDensity = nothing, ::Val{FluidOnly} = Val(false),
                            vel_rho = nothing) where {D, S, T, K, FluidOnly}
    (; h⁻¹, H²) = SimKernel
    j = jlo + lane
    @inbounds while j <= jhi
        xᵢⱼ  = pair_vector(Pairs, ref, j, rowcell, row, s)
        xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
        if FluidOnly || ParticleType[j] == Fluid
            if xᵢⱼ² <= H²
                dᵢⱼ = CUDA.sqrt(xᵢⱼ²)
                q   = dᵢⱼ * h⁻¹ # in [0, 2]: the guard above enforces xᵢⱼ² <= H² = (2h)²
                if Velocity !== nothing && vel_rho !== nothing
                    vⱼ, ρⱼ = load_neighbor_vel_rho(vel_rho, Velocity, Density, j)
                else
                    ρⱼ = Density[j]
                end

                Wᵢⱼ, radial_factor = SPHKernels.kernel_value_and_radial_factor(SimKernel, q, dᵢⱼ)
                ∇ᵢWᵢⱼ = radial_factor * xᵢⱼ

                Vⱼ    = divide_by_density(m₀, InvDensity, j, ρⱼ)
                VⱼWᵢⱼ = Vⱼ * Wᵢⱼ

                if Velocity !== nothing && vel_rho !== nothing
                    b = mdbc_accumulate_vel(b, m₀, Wᵢⱼ, ∇ᵢWᵢⱼ, VⱼWᵢⱼ, Vⱼ, vⱼ)
                else
                    b = mdbc_accumulate(b, m₀, Wᵢⱼ, ∇ᵢWᵢⱼ, VⱼWᵢⱼ, Vⱼ, Velocity, j)
                end

                A = _mdbc_accum_sym(A, VⱼWᵢⱼ, Vⱼ * radial_factor, xᵢⱼ)
            end
        end
        j += Int32(K)
    end
    return b, A
end

@inline function mdbc_range(b, A::SMatrix{DP, DP, T}, jlo::Int32, jhi::Int32, lane::Int32, ::Val{K}, ref,
                            Pairs, rowcell::Int32, row, s, Density, ParticleType, SimKernel,
                            m₀, Velocity = nothing, InvDensity = nothing, ::Val{FluidOnly} = Val(false),
                            vel_rho = nothing) where {K, DP, T, FluidOnly}
    (; h⁻¹, H²) = SimKernel
    j = jlo + lane
    @inbounds while j <= jhi
        xᵢⱼ  = pair_vector(Pairs, ref, j, rowcell, row, s)
        xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
        if FluidOnly || ParticleType[j] == Fluid
            if xᵢⱼ² <= H²
                dᵢⱼ = CUDA.sqrt(xᵢⱼ²)
                q   = dᵢⱼ * h⁻¹ # in [0, 2]: the guard above enforces xᵢⱼ² <= H² = (2h)²
                if Velocity !== nothing && vel_rho !== nothing
                    vⱼ, ρⱼ = load_neighbor_vel_rho(vel_rho, Velocity, Density, j)
                else
                    ρⱼ = Density[j]
                end

                Wᵢⱼ, ∇ᵢWᵢⱼ = SPHKernels.kernel_value_and_gradient(SimKernel, q, xᵢⱼ, dᵢⱼ)

                Vⱼ    = divide_by_density(m₀, InvDensity, j, ρⱼ)
                VⱼWᵢⱼ = Vⱼ * Wᵢⱼ

                xⱼᵢ          = -xᵢⱼ
                first_column = SVector{DP, T}(VⱼWᵢⱼ, (Vⱼ * ∇ᵢWᵢⱼ)...)
                if Velocity !== nothing && vel_rho !== nothing
                    b = mdbc_accumulate_vel(b, m₀, Wᵢⱼ, ∇ᵢWᵢⱼ, VⱼWᵢⱼ, Vⱼ, vⱼ)
                else
                    b = mdbc_accumulate(b, m₀, Wᵢⱼ, ∇ᵢWᵢⱼ, VⱼWᵢⱼ, Vⱼ, Velocity, j)
                end
                A += first_column * SVector{DP, T}(one(T), xⱼᵢ...)'
            end
        end
        j += Int32(K)
    end
    return b, A
end

@inline mdbc_ghost_rel(ref::PosCell, gp, cg, s, ::Type{T}) where {T} = ref.rel
@inline mdbc_ghost_rel(ref::SVector{D, T}, gp::SVector{D, TP}, cg::NTuple{D, Int32}, s, ::Type{T}) where {D, TP, T} =
    SVector{D, T}(gp - cell_anchor(cg, s, TP))

# Visit the (2Rx+1)*(2R+1)^(D-1) cells around the ghost node (Rx the x-reach and
# R the reach of axes 2..D of the grid).
# Ghost nodes may lie outside the particle grid, so every row is range
# checked. `lg` are the local cell coordinates of the node; the row's
# `rowcell` for `pair_vector` is the (possibly virtual, never dereferenced)
# linear index of the cell of the row with the node's first coordinate.
@inline function mdbc_rows(b, A, ref, gp, cg, lg, grid::CellGrid{2}, CellStart, Pairs, s,
                           Density, ParticleType, SimKernel, m₀, lane, lanes::Val, Velocity = nothing, InvDensity = nothing,
                           fluid_only::Val = Val(false), vel_rho = nothing,
                           cell_overflow = nothing, ::Val{SphClip} = Val(false)) where {SphClip}
    T = eltype(Density)
    n1, n2 = grid.dims
    R   = reach(grid)
    Rx  = x_reach(grid)
    use_clip = SphClip && cell_overflow !== nothing
    rel = use_clip ? mdbc_ghost_rel(ref, gp, cg, s, T) : zero(SVector{2, T})
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    xlo_box = max(lg[1] - Rx, Int32(0))
    xhi_box = min(lg[1] + Rx, n1 - Int32(1))
    @inbounds if xlo_box <= xhi_box
        for dy in -R:R
            ly = lg[2] + dy
            if (ly >= Int32(0)) & (ly < n2)
                xlo = xlo_box
                xhi = xhi_box
                if use_clip
                    dx_lo, dx_hi = spherical_row_xbounds(grid, CellRow(Int32(0), dy, Int32(0)), rel, s, SimKernel.H, SimKernel.H², SimKernel.H⁻¹, δ_ov)
                    dx_lo > dx_hi && continue
                    xlo = max(lg[1] + dx_lo, Int32(0))
                    xhi = min(lg[1] + dx_hi, n1 - Int32(1))
                    xlo <= xhi || continue
                end
                row0    = Int32(1) + xlo + n1 * ly
                jlo     = CellStart[row0] + Int32(1)
                jhi     = CellStart[row0 + (xhi - xlo) + Int32(1)]
                if jlo <= jhi
                    rowcell = row0 + (lg[1] - xlo)
                    b, A = mdbc_range(b, A, jlo, jhi, lane, lanes, ref, Pairs, rowcell, CellRow(Int32(0), dy, Int32(0)),
                                      s, Density, ParticleType, SimKernel, m₀, Velocity, InvDensity, fluid_only, vel_rho)
                end
            end
        end
    end
    return b, A
end

@inline function mdbc_rows(b, A, ref, gp, cg, lg, grid::CellGrid{3}, CellStart, Pairs, s,
                           Density, ParticleType, SimKernel, m₀, lane, lanes::Val, Velocity = nothing, InvDensity = nothing,
                           fluid_only::Val = Val(false), vel_rho = nothing,
                           cell_overflow = nothing, ::Val{SphClip} = Val(false)) where {SphClip}
    T = eltype(Density)
    n1, n2, n3 = grid.dims
    R   = reach(grid)
    Rx  = x_reach(grid)
    use_clip = SphClip && cell_overflow !== nothing
    rel = use_clip ? mdbc_ghost_rel(ref, gp, cg, s, T) : zero(SVector{3, T})
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    xlo_box = max(lg[1] - Rx, Int32(0))
    xhi_box = min(lg[1] + Rx, n1 - Int32(1))
    @inbounds if xlo_box <= xhi_box
        for dz in -R:R
            lz = lg[3] + dz
            if (lz >= Int32(0)) & (lz < n3)
                for dy in -R:R
                    ly = lg[2] + dy
                    if (ly >= Int32(0)) & (ly < n2)
                        xlo = xlo_box
                        xhi = xhi_box
                        if use_clip
                            dx_lo, dx_hi = spherical_row_xbounds(grid, CellRow(Int32(0), dy, dz), rel, s, SimKernel.H, SimKernel.H², SimKernel.H⁻¹, δ_ov)
                            dx_lo > dx_hi && continue
                            xlo = max(lg[1] + dx_lo, Int32(0))
                            xhi = min(lg[1] + dx_hi, n1 - Int32(1))
                            xlo <= xhi || continue
                        end
                        row0    = Int32(1) + xlo + n1 * (ly + n2 * lz)
                        jlo     = CellStart[row0] + Int32(1)
                        jhi     = CellStart[row0 + (xhi - xlo) + Int32(1)]
                        if jlo <= jhi
                            rowcell = row0 + (lg[1] - xlo)
                            b, A = mdbc_range(b, A, jlo, jhi, lane, lanes, ref, Pairs, rowcell, CellRow(Int32(0), dy, dz),
                                              s, Density, ParticleType, SimKernel, m₀, Velocity, InvDensity, fluid_only, vel_rho)
                        end
                    end
                end
            end
        end
    end
    return b, A
end

@inline function mdbc_rows(b, A, ref, gp, cg, lg, grid::YMajorCellGrid{R, Rx}, CellStart, Pairs, s,
                           Density, ParticleType, SimKernel, m₀, lane, lanes::Val, Velocity = nothing, InvDensity = nothing,
                           fluid_only::Val = Val(false), vel_rho = nothing,
                           cell_overflow = nothing, ::Val{SphClip} = Val(false)) where {R, Rx, SphClip}
    T = eltype(Density)
    n1, n2, n3 = grid.dims
    use_clip = SphClip && cell_overflow !== nothing
    rel = use_clip ? mdbc_ghost_rel(ref, gp, cg, s, T) : zero(SVector{3, T})
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    xlo_box = max(lg[1] - Int32(Rx), Int32(0))
    xhi_box = min(lg[1] + Int32(Rx), n1 - Int32(1))
    @inbounds if xlo_box <= xhi_box
        for dz in -Int32(R):Int32(R)
            lz = lg[3] + dz
            if (lz >= Int32(0)) & (lz < n3)
                for dy in -Int32(R):Int32(R)
                    ly = lg[2] + dy
                    if (ly >= Int32(0)) & (ly < n2)
                        xlo = xlo_box
                        xhi = xhi_box
                        if use_clip
                            dx_lo, dx_hi = spherical_row_xbounds(grid, CellRow(Int32(0), dy, dz), rel, s, SimKernel.H, SimKernel.H², SimKernel.H⁻¹, δ_ov)
                            dx_lo > dx_hi && continue
                            xlo = max(lg[1] + dx_lo, Int32(0))
                            xhi = min(lg[1] + dx_hi, n1 - Int32(1))
                            xlo <= xhi || continue
                        end
                        row0    = Int32(1) + xlo + n1 * (lz + n3 * ly)
                        jlo     = CellStart[row0] + Int32(1)
                        jhi     = CellStart[row0 + (xhi - xlo) + Int32(1)]
                        if jlo <= jhi
                            rowcell = row0 + (lg[1] - xlo)
                            b, A = mdbc_range(b, A, jlo, jhi, lane, lanes, ref, Pairs, rowcell, CellRow(Int32(0), dy, dz),
                                              s, Density, ParticleType, SimKernel, m₀, Velocity, InvDensity, fluid_only, vel_rho)
                        end
                    end
                end
            end
        end
    end
    return b, A
end

@inline function mdbc_rows(b, A, ref, gp, cg, lg, grid::SplitXCellGrid{D, R, Rx}, CellStart, Pairs, s,
                           Density, ParticleType, SimKernel, m₀, lane, lanes::Val, Velocity = nothing, InvDensity = nothing,
                           fluid_only::Val = Val(false), vel_rho = nothing,
                           cell_overflow = nothing, ::Val{SphClip} = Val(false)) where {D, R, Rx, SphClip}
    T = eltype(Density)
    n1 = grid.dims[1]
    n2 = grid.dims[2]
    n3 = D == 3 ? grid.dims[3] : Int32(1)
    use_clip = SphClip && cell_overflow !== nothing
    rel = use_clip ? mdbc_ghost_rel(ref, gp, cg, s, T) : zero(SVector{D, T})
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    xlo_box = max(lg[1] - Int32(Rx), Int32(0))
    xhi_box = min(lg[1] + Int32(Rx), n1 - Int32(1))
    z0_lo = grid.is_left ? Int32(0) : grid.split_lx
    z0_hi = grid.is_left ? (grid.split_lx - Int32(1)) : (n1 - Int32(1))
    z1_lo = grid.is_left ? grid.split_lx : Int32(0)
    z1_hi = grid.is_left ? (n1 - Int32(1)) : (grid.split_lx - Int32(1))
    dz_lo = D == 3 ? -Int32(R) : Int32(0)
    dz_hi = D == 3 ? Int32(R) : Int32(0)
    @inbounds if xlo_box <= xhi_box
        for dz in dz_lo:dz_hi
            lz = D == 3 ? (lg[3] + dz) : Int32(0)
            if D == 2 || ((lz >= Int32(0)) & (lz < n3))
                for dy in -Int32(R):Int32(R)
                    ly = lg[2] + dy
                    if (ly >= Int32(0)) & (ly < n2)
                        xlo = xlo_box
                        xhi = xhi_box
                        if use_clip
                            dx_lo, dx_hi = spherical_row_xbounds(grid, CellRow(Int32(0), dy, dz), rel, s, SimKernel.H, SimKernel.H², SimKernel.H⁻¹, δ_ov)
                            dx_lo > dx_hi && continue
                            xlo = max(lg[1] + dx_lo, Int32(0))
                            xhi = min(lg[1] + dx_hi, n1 - Int32(1))
                            xlo <= xhi || continue
                        end
                        row_idx = D == 3 ? (ly + n2 * lz) : ly
                        a0 = max(xlo, z0_lo); e0 = min(xhi, z0_hi)
                        if a0 <= e0
                            base0 = Int32(1) + grid.w0 * row_idx
                            jlo = CellStart[base0 + (a0 - z0_lo)] + Int32(1)
                            jhi = CellStart[base0 + (e0 - z0_lo) + Int32(1)]
                            if jlo <= jhi
                                rowcell = base0 + (lg[1] - z0_lo)
                                b, A = mdbc_range(b, A, jlo, jhi, lane, lanes, ref, Pairs, rowcell, CellRow(Int32(0), dy, dz),
                                                  s, Density, ParticleType, SimKernel, m₀, Velocity, InvDensity, fluid_only, vel_rho)
                            end
                        end
                        a1 = max(xlo, z1_lo); e1 = min(xhi, z1_hi)
                        if a1 <= e1
                            base1 = grid.ncells0 + Int32(1) + grid.w1 * row_idx
                            jlo = CellStart[base1 + (a1 - z1_lo)] + Int32(1)
                            jhi = CellStart[base1 + (e1 - z1_lo) + Int32(1)]
                            if jlo <= jhi
                                rowcell = base1 + (lg[1] - z1_lo)
                                b, A = mdbc_range(b, A, jlo, jhi, lane, lanes, ref, Pairs, rowcell, CellRow(Int32(0), dy, dz),
                                                  s, Density, ParticleType, SimKernel, m₀, Velocity, InvDensity, fluid_only, vel_rho)
                            end
                        end
                    end
                end
            end
        end
    end
    return b, A
end

@inline function mdbc_rows(b, A, ref, gp, cg::NTuple{3, Int32}, lg, grid::LoadedBrickGrid{3, R, Rx}, CellStart, Pairs, s,
                           Density, ParticleType, SimKernel, m₀, lane, lanes::Val, Velocity = nothing, InvDensity = nothing,
                           fluid_only::Val = Val(false), vel_rho = nothing,
                           cell_overflow = nothing, ::Val{SphClip} = Val(false)) where {R, Rx, SphClip}
    T = eltype(Density)
    use_clip = SphClip && cell_overflow !== nothing
    rel = use_clip ? mdbc_ghost_rel(ref, gp, cg, s, T) : zero(SVector{3, T})
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    nb = ghost_brick_neighborhood(grid, cg)
    @inbounds for dz in -Int32(R):Int32(R)
        for dy in -Int32(R):Int32(R)
            b0, b1, row_local_off = brick_row_bricks(grid, nb, dy, dz)
            row_has_fluid_bricks(b0, b1) || continue
            dx_lo = -Int32(Rx)
            dx_hi = Int32(Rx)
            row = CellRow(Int32(0), dy, dz)
            if use_clip
                dx_lo, dx_hi = spherical_row_xbounds(grid, row, rel, s, SimKernel.H, SimKernel.H², SimKernel.H⁻¹, δ_ov)
                dx_lo > dx_hi && continue
            end
            for piece in Int32(0):Int32(1)
                jlo, jhi, rowcell = brick_piece_range(grid, CellStart, nb, b0, b1, row_local_off, dx_lo, dx_hi, piece, Val(1))
                if jlo <= jhi
                    b, A = mdbc_range(b, A, jlo, jhi, lane, lanes, ref, Pairs, rowcell, row,
                                      s, Density, ParticleType, SimKernel, m₀, Velocity, InvDensity, fluid_only, vel_rho)
                end
            end
        end
    end
    return b, A
end

# GhostNormals remains in the initial body frame, including across reordering.
@inline floating_ghost_offset(::Nothing, offset, i) = offset
@inline function floating_ghost_offset(pose::NamedTuple, offset::SVector{2,T}, i) where T
    @inbounds b = pose.body[pose.groups[i]]
    @inbounds angle = pose.angle[b] + (pose.turn === nothing ? zero(T) : pose.turn[b])
    s, c = sincos(angle)
    return SVector(c * offset[1] - s * offset[2], s * offset[1] + c * offset[2])
end
@inline function floating_ghost_offset(pose::NamedTuple, offset::SVector{3,T}, i) where T
    @inbounds q = pose.orientation[pose.body[pose.groups[i]]]
    axis = SVector(q[2], q[3], q[4])
    turn = 2cross(axis, offset)
    return offset + q[1] * turn + cross(axis, turn)
end

#---------------------------------------------------------------
# Cached stationary mDBC ghost query geometry (refreshed on rebuild)
#---------------------------------------------------------------

# Sentinel bit (bit 31) marking Moving/Floating ghost entries in a hybrid
# GhostQueryCache. Valid row masks occupy bits 0..30 (up to 31 rows, covering
# 2D R <= 15 and 3D R <= 2 / 25 rows).
const GHOST_CACHE_DYNAMIC_MASK = UInt32(0x80000000)

struct GhostQueryMeta{D}
    lg::NTuple{D, Int32}
    row_mask::UInt32
end

struct GhostQueryCache{D, T, RefV, DiffV, MetaV, DynV}
    ref::RefV
    diff::DiffV
    meta::MetaV
    dynamic_owners::DynV
end
GhostQueryCache{D, T}(ref::RefV, diff::DiffV, meta::MetaV, dynamic_owners::DynV = nothing) where {D, T, RefV, DiffV, MetaV, DynV} =
    GhostQueryCache{D, T, RefV, DiffV, MetaV, DynV}(ref, diff, meta, dynamic_owners)
Adapt.adapt_structure(to, c::GhostQueryCache{D, T}) where {D, T} =
    GhostQueryCache{D, T}(Adapt.adapt(to, c.ref), Adapt.adapt(to, c.diff), Adapt.adapt(to, c.meta), Adapt.adapt(to, c.dynamic_owners))

function GhostQueryCache{D, T}(nghost::Integer; pos_cells::Bool = false,
                               dynamic_owners::Union{Nothing, AbstractVector{Int32}} = nothing) where {D, T}
    RefT = pos_cells ? PosCell{D, T} : SVector{D, T}
    dyn_dev = dynamic_owners === nothing ? nothing : CuVector{Int32}(dynamic_owners)
    return GhostQueryCache{D, T}(
        CuVector{RefT}(undef, nghost),
        CuVector{SVector{D, T}}(undef, nghost),
        CuVector{GhostQueryMeta{D}}(undef, nghost),
        dyn_dev,
    )
end

@inline _ghost_owner_index(::Nothing, idx::Int32) = idx
@inline _ghost_owner_index(owners::AbstractVector{Int32}, idx::Int32) = @inbounds owners[idx]
@inline _ghost_owner_index(owners::ActiveWallSubset, idx::Int32) = active_wall_index(owners, idx)

@inline _ghost_subset_count(::Any, nghost::Int32) = nghost
@inline _ghost_subset_count(owners::ActiveWallSubset, ::Int32) = active_wall_count(owners)

@inline load_cached_ghost_ref(refs::AbstractVector{<:PosCell}, g::Integer) = load_pos_cell(refs, g)
@inline load_cached_ghost_ref(refs::AbstractVector, g::Integer) = @inbounds refs[g]

@inline cached_ghost_rel(ref::PosCell, lg, grid, s, ::Type{T}) where {T} = ref.rel
@inline function cached_ghost_rel(ref::SVector{D, T}, lg::NTuple{D, Int32}, grid::AbstractCellGrid{D}, s, ::Type{T}) where {D, T}
    orig = _grid_origin(grid)
    cg = ntuple(d -> lg[d] + orig[d], Val(D))
    return SVector{D, T}(ref - cell_anchor(cg, s, T))
end

@inline function range_has_fluid(ParticleType, jlo::Int32, jhi::Int32, ::Val{FluidOnly}) where {FluidOnly}
    jlo <= jhi || return false
    FluidOnly && return true
    @inbounds for j in jlo:jhi
        ParticleType[j] == Fluid && return true
    end
    return false
end

@inline function row_has_fluid(CellStart, ParticleType, row0::Int32, span::Int32, ::Val{FluidOnly}) where {FluidOnly}
    @inbounds begin
        jlo = CellStart[row0] + Int32(1)
        jhi = CellStart[row0 + span + Int32(1)]
        return range_has_fluid(ParticleType, jlo, jhi, Val(FluidOnly))
    end
end

function refresh_ghost_query_cache_kernel!(cache::GhostQueryCache{D, T}, Position, Pairs,
                                           GhostPoints, GhostIndex, ParticleType, CellStart, gridarg,
                                           SimKernel, ::Val{Compact}, ::Val{FluidOnly}, nghost::Int32) where {D, T, Compact, FluidOnly}
    g = thread_index()
    g > nghost && return nothing
    grid = load_grid(gridarg)
    @inbounds begin
        i = GhostIndex[g]
        type_i = ParticleType[i]
        if type_i == Frozen
            cache.meta[g] = GhostQueryMeta{D}(ntuple(_ -> Int32(0), Val(D)), UInt32(0))
            cache.diff[g] = zero(SVector{D, T})
            return nothing
        elseif type_i != Fixed
            # Moving and Floating ghosts update their position every stage and use
            # the dynamic neighborhood path while Fixed tank walls stay cached.
            cache.meta[g] = GhostQueryMeta{D}(ntuple(_ -> Int32(0), Val(D)), GHOST_CACHE_DYNAMIC_MASK)
            cache.diff[g] = zero(SVector{D, T})
            return nothing
        end
        slot = Compact ? g : i
        gp = GhostPoints[slot]
        s = cell_size(grid, SimKernel.H)
        cg = cell_coords(gp, bin_scale(grid, SimKernel.H⁻¹))
        orig = _grid_origin(grid)
        lg = ntuple(d -> cg[d] - orig[d], Val(D))
        cache.ref[g] = mdbc_reference(Pairs, gp, cg, s)
        cache.diff[g] = SVector{D, T}(Position[i] - gp)

        mask = UInt32(0)
        R = reach(grid)
        Rx = x_reach(grid)
        W = Int32(2) * R + Int32(1)
        if grid isa LoadedBrickGrid{3}
            nb = ghost_brick_neighborhood(grid, cg)
            for dz in -R:R
                for dy in -R:R
                    b0, b1, row_local_off = brick_row_bricks(grid, nb, dy, dz)
                    row_has_fluid_bricks(b0, b1) || continue
                    has_f = false
                    for piece in Int32(0):Int32(1)
                        jlo, jhi, _ = brick_piece_range(grid, CellStart, nb, b0, b1, row_local_off, -Rx, Rx, piece, Val(1))
                        if range_has_fluid(ParticleType, jlo, jhi, Val(FluidOnly))
                            has_f = true
                            break
                        end
                    end
                    if has_f
                        mask |= UInt32(1) << ((dy + R) + W * (dz + R))
                    end
                end
            end
        else
            n1 = grid.dims[1]
            xlo = max(lg[1] - Rx, Int32(0))
            xhi = min(lg[1] + Rx, n1 - Int32(1))
            if xlo <= xhi
                span = xhi - xlo
                if D == 2
                    n2 = grid.dims[2]
                    for dy in -R:R
                        ly = lg[2] + dy
                        if (ly >= Int32(0)) & (ly < n2)
                            row0 = Int32(1) + xlo + n1 * ly
                            if row_has_fluid(CellStart, ParticleType, row0, span, Val(FluidOnly))
                                mask |= UInt32(1) << (dy + R)
                            end
                        end
                    end
                else
                    n2, n3 = grid.dims[2], grid.dims[3]
                    for dz in -R:R
                        lz = lg[3] + dz
                        if (lz >= Int32(0)) & (lz < n3)
                            for dy in -R:R
                                ly = lg[2] + dy
                                if (ly >= Int32(0)) & (ly < n2)
                                    row0 = Int32(1) + xlo + n1 * (ly + n2 * lz)
                                    if row_has_fluid(CellStart, ParticleType, row0, span, Val(FluidOnly))
                                        mask |= UInt32(1) << ((dy + R) + W * (dz + R))
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        cache.meta[g] = GhostQueryMeta{D}(lg, mask)
    end
    return nothing
end

function launch_refresh_ghost_query_cache!(cache::GhostQueryCache{D, T}, Position, GhostPoints, GhostIndex,
                                           ParticleType, CellStart, grid, SimKernel;
                                           pos_cells = nothing, compact_ghosts::Val = Val(false),
                                           fluid_only::Val = Val(false)) where {D, T}
    n = length(GhostIndex)
    n == 0 && return nothing
    length(cache.meta) == n || throw(DimensionMismatch("GhostQueryCache length does not match GhostIndex"))
    Pairs = pos_cells === nothing ? Position : pos_cells
    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n, ELEMENTWISE_THREADS) refresh_ghost_query_cache_kernel!(
        cache, Position, Pairs, GhostPoints, GhostIndex, ParticleType, CellStart, grid,
        SimKernel, compact_ghosts, fluid_only, Int32(n))
    return nothing
end

@inline function mdbc_rows_cached(b, A, ref, lg::NTuple{2, Int32}, row_mask::UInt32,
                                  grid::CellGrid{2, R, Rx}, CellStart, Pairs, s,
                                  Density, ParticleType, SimKernel, m₀, lane, lanes::Val,
                                  Velocity = nothing, InvDensity = nothing,
                                  fluid_only::Val = Val(false), vel_rho = nothing,
                                  cell_overflow = nothing, ::Val{SphClip} = Val(false)) where {R, Rx, SphClip}
    T = eltype(Density)
    n1 = grid.dims[1]
    use_clip = SphClip && cell_overflow !== nothing
    rel = use_clip ? cached_ghost_rel(ref, lg, grid, s, T) : zero(SVector{2, T})
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    xlo_box = max(lg[1] - Int32(Rx), Int32(0))
    xhi_box = min(lg[1] + Int32(Rx), n1 - Int32(1))
    mask = row_mask
    @inbounds while mask != UInt32(0)
        bit = Int32(trailing_zeros(mask))
        mask &= mask - UInt32(1)
        dy = bit - Int32(R)
        ly = lg[2] + dy
        xlo = xlo_box
        xhi = xhi_box
        if use_clip
            dx_lo, dx_hi = spherical_row_xbounds(grid, CellRow(Int32(0), dy, Int32(0)), rel, s, SimKernel.H, SimKernel.H², SimKernel.H⁻¹, δ_ov)
            dx_lo > dx_hi && continue
            xlo = max(lg[1] + dx_lo, Int32(0))
            xhi = min(lg[1] + dx_hi, n1 - Int32(1))
            xlo <= xhi || continue
        end
        row0 = Int32(1) + xlo + n1 * ly
        jlo = CellStart[row0] + Int32(1)
        jhi = CellStart[row0 + (xhi - xlo) + Int32(1)]
        if jlo <= jhi
            rowcell = row0 + (lg[1] - xlo)
            b, A = mdbc_range(b, A, jlo, jhi, lane, lanes, ref, Pairs, rowcell, CellRow(Int32(0), dy, Int32(0)),
                              s, Density, ParticleType, SimKernel, m₀, Velocity, InvDensity, fluid_only, vel_rho)
        end
    end
    return b, A
end

@inline function _warp_or_u32(m::UInt32)
    m |= CUDA.shfl_xor_sync(FULL_MASK, m, Int32(16))
    m |= CUDA.shfl_xor_sync(FULL_MASK, m, Int32(8))
    m |= CUDA.shfl_xor_sync(FULL_MASK, m, Int32(4))
    m |= CUDA.shfl_xor_sync(FULL_MASK, m, Int32(2))
    m |= CUDA.shfl_xor_sync(FULL_MASK, m, Int32(1))
    return m
end

@inline function mdbc_rows_cached(b, A, ref, lg::NTuple{3, Int32}, row_mask::UInt32,
                                  grid::CellGrid{3, R, Rx}, CellStart, Pairs, s,
                                  Density, ParticleType, SimKernel, m₀, lane, lanes::Val,
                                  Velocity = nothing, InvDensity = nothing,
                                  fluid_only::Val = Val(false), vel_rho = nothing,
                                  cell_overflow = nothing, ::Val{SphClip} = Val(false)) where {R, Rx, SphClip}
    T = eltype(Density)
    n1, n2 = grid.dims[1], grid.dims[2]
    W_u = UInt32(2 * R + 1)
    use_clip = SphClip && cell_overflow !== nothing
    rel = use_clip ? cached_ghost_rel(ref, lg, grid, s, T) : zero(SVector{3, T})
    # Walk the union mask across the warp so all 32 lanes evaluate the same
    # (dy, dz) plane in lockstep (preserving L1/L2 spatial locality), while
    # each lane still skips rows absent from its own `row_mask`.
    wmask = _warp_or_u32(row_mask)
    @inbounds while wmask != UInt32(0)
        bit_u = UInt32(trailing_zeros(wmask))
        wmask &= wmask - UInt32(1)
        if (row_mask & (UInt32(1) << bit_u)) != UInt32(0)
            dz_u = Base.udiv_int(bit_u, W_u)
            dy_u = bit_u - dz_u * W_u
            dz = reinterpret(Int32, dz_u) - Int32(R)
            dy = reinterpret(Int32, dy_u) - Int32(R)
            ly = lg[2] + dy
            lz = lg[3] + dz
            if use_clip
                δ_row = load_slab_overflow(cell_overflow, lz, T, Val(false))
                dx_lo, dx_hi = spherical_row_xbounds(grid, CellRow(Int32(0), dy, dz), rel, s, SimKernel.H, SimKernel.H², SimKernel.H⁻¹, δ_row)
                dx_lo > dx_hi && continue
                xlo = max(lg[1] + dx_lo, Int32(0))
                xhi = min(lg[1] + dx_hi, n1 - Int32(1))
            else
                xlo = max(lg[1] - Int32(Rx), Int32(0))
                xhi = min(lg[1] + Int32(Rx), n1 - Int32(1))
            end
            xlo <= xhi || continue
            row0 = Int32(1) + xlo + n1 * (ly + n2 * lz)
            jlo = CellStart[row0] + Int32(1)
            jhi = CellStart[row0 + (xhi - xlo) + Int32(1)]
            if jlo <= jhi
                rowcell = row0 + (lg[1] - xlo)
                b, A = mdbc_range(b, A, jlo, jhi, lane, lanes, ref, Pairs, rowcell, CellRow(Int32(0), dy, dz),
                                  s, Density, ParticleType, SimKernel, m₀, Velocity, InvDensity, fluid_only, vel_rho)
            end
        end
    end
    return b, A
end

@inline function mdbc_rows_cached(b, A, ref, lg::NTuple{3, Int32}, row_mask::UInt32,
                                  grid::LoadedBrickGrid{3, R, Rx}, CellStart, Pairs, s,
                                  Density, ParticleType, SimKernel, m₀, lane, lanes::Val,
                                  Velocity = nothing, InvDensity = nothing,
                                  fluid_only::Val = Val(false), vel_rho = nothing,
                                  cell_overflow = nothing, ::Val{SphClip} = Val(false)) where {R, Rx, SphClip}
    T = eltype(Density)
    W_u = UInt32(2 * R + 1)
    use_clip = SphClip && cell_overflow !== nothing
    rel = use_clip ? cached_ghost_rel(ref, lg, grid, s, T) : zero(SVector{3, T})
    orig = grid.meta.origin
    cg = (lg[1] + orig[1], lg[2] + orig[2], lg[3] + orig[3])
    nb = ghost_brick_neighborhood(grid, cg)
    wmask = _warp_or_u32(row_mask)
    @inbounds while wmask != UInt32(0)
        bit_u = UInt32(trailing_zeros(wmask))
        wmask &= wmask - UInt32(1)
        if (row_mask & (UInt32(1) << bit_u)) != UInt32(0)
            dz_u = Base.udiv_int(bit_u, W_u)
            dy_u = bit_u - dz_u * W_u
            dz = reinterpret(Int32, dz_u) - Int32(R)
            dy = reinterpret(Int32, dy_u) - Int32(R)
            dx_lo = -Int32(Rx)
            dx_hi = Int32(Rx)
            row = CellRow(Int32(0), dy, dz)
            if use_clip
                δ_row = load_slab_overflow(cell_overflow, lg[3] + dz, T, Val(false))
                dx_lo, dx_hi = spherical_row_xbounds(grid, row, rel, s, SimKernel.H, SimKernel.H², SimKernel.H⁻¹, δ_row)
                dx_lo > dx_hi && continue
            end
            b0, b1, row_local_off = brick_row_bricks(grid, nb, dy, dz, dx_lo, dx_hi)
            row_has_fluid_bricks(b0, b1) || continue
            jlo0, jhi0, rowcell0 = brick_piece_range(grid, CellStart, nb, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(1))
            if jlo0 <= jhi0
                b, A = mdbc_range(b, A, jlo0, jhi0, lane, lanes, ref, Pairs, rowcell0, row,
                                  s, Density, ParticleType, SimKernel, m₀, Velocity, InvDensity, fluid_only, vel_rho)
            end
            if b1 != Int32(0)
                jlo1, jhi1, rowcell1 = brick_piece_range(grid, CellStart, nb, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(1))
                if jlo1 <= jhi1
                    b, A = mdbc_range(b, A, jlo1, jhi1, lane, lanes, ref, Pairs, rowcell1, row,
                                      s, Density, ParticleType, SimKernel, m₀, Velocity, InvDensity, fluid_only, vel_rho)
                end
            end
        end
    end
    return b, A
end

# Thread group `g` (its `K` lanes) handles the `g`-th ghost node owner of
# `GhostIndex`, so the launch covers only boundary particles with a ghost
# node, contiguously: no half empty warps from the fluid particles that are
# interleaved with them in cell order. `Position` and `GhostPoints` are in the
# position precision `TP`, `Pairs` is the pair source (see `pair_vector`).
function mdbc_kernel!(Density::AbstractVector{T}, Position::AbstractVector{SVector{D, TP}}, Pairs,
                      GhostPoints, GhostIndex, ParticleType, CellStart, gridarg, step,
                      SimKernel, SimConstants, InvDensity, Pressure, ::Val{K}, ::Val{Compact}, nghost::Int32, periodicity, GhostNormals, periodic_bounds, ::Val{ResetDry}, floating_pose = nothing,
                      fluid_only::Val = Val(false), vel_rho = nothing, Velocity = nothing,
                      cell_overflow = nothing, sph_clip::Val = Val(false), ghost_cache = nothing,
                      owner_subset = nothing) where {D, T, TP, K, Compact, ResetDry}
    step_active(step) || return nothing
    grid = load_grid(gridarg)
    t    = thread_index()
    idx  = (t - Int32(1)) ÷ Int32(K) + Int32(1)
    lane = (t - Int32(1)) % Int32(K)

    DP = D + 1
    (; m₀, ρ₀, c₀) = SimConstants
    s = cell_size(grid, SimKernel.H)

    b = zero(SVector{DP, T})
    A = _mdbc_init_matrix(Val(D), T, Val(SPHKernels.has_radial_gradient(SimKernel)))

    g     = Int32(1)
    i     = Int32(1)
    gp    = zero(SVector{D, TP})
    valid = idx <= _ghost_subset_count(owner_subset, nghost)
    @inbounds if valid
        g = _ghost_owner_index(owner_subset, idx)
        i = GhostIndex[g]
        valid = ParticleType[i] != Frozen
        if valid
            if ghost_cache !== nothing
                meta = ghost_cache.meta[g]
                if meta.row_mask == GHOST_CACHE_DYNAMIC_MASK
                    valid = false
                end
            else
                gp = GhostPoints[Compact ? g : i]
                # A translating mDBC wall keeps its ghost offset in the wall frame.
                if GhostNormals !== nothing && ParticleType[i] == Moving
                    gp = Position[i] + SVector{D, TP}(GhostNormals[Compact ? g : i])
                elseif GhostNormals !== nothing && ParticleType[i] == Floating
                    gp = Position[i] + SVector{D,TP}(floating_ghost_offset(floating_pose,GhostNormals[Compact ? g : i],i))
                end
                b, A = mdbc_neighborhood(b, A, gp, Pairs, Position, grid, CellStart, s,
                    Density, ParticleType, SimKernel, m₀, lane, Val(K), nothing, InvDensity, periodicity, periodic_bounds, fluid_only, nothing, cell_overflow, sph_clip)
            end
        end
    end
    if ghost_cache !== nothing
        # All 32 warp lanes enter `mdbc_rows_cached` uniformly so `_warp_or_u32`
        # never executes on a divergent warp mask.
        row_mask_i = valid ? (@inbounds ghost_cache.meta[g].row_mask) : UInt32(0)
        if _warp_or_u32(row_mask_i) != UInt32(0)
            ref = valid ? load_cached_ghost_ref(ghost_cache.ref, g) : zero(eltype(ghost_cache.ref))
            lg = valid ? (@inbounds ghost_cache.meta[g].lg) : ntuple(_ -> Int32(0), Val(D))
            b, A = mdbc_rows_cached(b, A, ref, lg, row_mask_i, grid, CellStart, Pairs, s,
                Density, ParticleType, SimKernel, m₀, lane, Val(K), nothing, InvDensity, fluid_only, nothing, cell_overflow, sph_clip)
        end
    end

    if K > 1
        b = lanes_sum(b, Val(K))
        A = lanes_sum(A, Val(K))
    end

    # Density correction (mirrors ApplyMDBCCorrection of the CPU code)
    # https://github.com/DualSPHysics/DualSPHysics/blob/f4fa76ad5083873fa1c6dd3b26cdce89c55a9aeb/src/source/JSphCpu_mdbc.cpp#L347
    @inbounds if valid & (lane == Int32(0))
        A_mat = _mdbc_to_smatrix(A)
        ρ = ResetDry ? ρ₀ : Density[i]
        solved, sol = _mdbc_solve(A_mat, b)
        if solved
            # in the position precision, then rounded: the two points are close
            diff = ghost_cache !== nothing ? ghost_cache.diff[g] : SVector{D, T}(Position[i] - gp)
            grad = SVector{D, T}(ntuple(k -> sol[k + 1], Val(D)))
            v1   = sol[1] + dot(grad, diff)
            ρ    = isnan(v1) ? ρ₀ : v1
        elseif A_mat[1, 1] > zero(T)
            v = b[1] / A_mat[1, 1]
            ρ = isnan(v) ? ρ₀ : v
        end
        ρ₀⁻¹ = inv(ρ₀)
        p_new = EquationOfStateGamma7(ρ, c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
        if vel_rho isa AbstractVector{VelRhoP{2, Float32}}
            v_cur = load_vel_rho(vel_rho, i).vel
            store_vel_rho_p!(vel_rho, i, v_cur, ρ, p_new)
        elseif Density isa VelRhoRhoView && Density.data isa AbstractVector{VelRhoP{2, Float32}}
            v_cur = load_vel_rho(Density.data, i).vel
            store_vel_rho_p!(Density.data, i, v_cur, ρ, p_new)
        else
            Density[i]  = ρ
            if vel_rho !== nothing && !(Density isa VelRhoRhoView)
                store_vel_rho!(vel_rho, i, Velocity[i], ρ)
            end
        end
        if ghost_cache === nothing && GhostNormals !== nothing && (ParticleType[i] == Moving || ParticleType[i] == Floating)
            GhostPoints[Compact ? g : i] = gp
        end
        store_inverse_density!(InvDensity, i, ρ)
        store_pressure!(Pressure, i, p_new)
    end
    return nothing
end

"""
    launch_mdbc!(Density, Position, GhostPoints, GhostIndex, ParticleType, CellStart, grid,
                 step, SimKernel, SimConstants; threads, lanes, pos_cells)

mDBC correction of the density of the boundary particles that own a ghost
node. The launch covers the particles listed in `GhostIndex` (the ghost node
owners, see `GPUParticles`), `K` lanes each. `step` gates the kernel (see
`GPUStepState`). `pos_cells` is the `PosCell` array of `Position` when the
positions are stored in a higher precision than the working precision (the
fluid neighbours of a node are then found through it, see `GPUCellGrid`).

With `compact_ghosts = Val(true)`, `GhostPoints` is indexed by owner slot
rather than particle index; otherwise the full-particle layout is retained.
`inverse_density` must contain the current fluid reciprocals before launch;
corrected boundary entries (and `pressure` when cached) are refreshed by this kernel.
`reset_dry = Val(true)` resets unsupported ghosts to reference density, as in
the original DualSPHysics mDBC. The default preserves the CPU reference fallback.

When `ghost_normals` is supplied, floating ghosts are reconstructed from the
evaluated `Position` and their initial body-frame boundary-to-ghost displacement.
The uniform simulation driver supplies `floating_pose` for the accepted or
predictor rigid orientation; without a pose the displacement is unrotated.
This keeps translation and rotation on the GPU, including graph replay.
"""
mutable struct _MdbcLaunchCfg
    Density::Any; Position::Any; GhostPoints::Any; GhostIndex::Any; ParticleType::Any
    CellStart::Any; grid::Any; step::Any; SimKernel::Any; SimConstants::Any
    threads::Int; lanes::Any; pos_cells::Any; compact_ghosts::Any
    inverse_density::Any; pressure::Any; periodicity::Any; ghost_normals::Any
    periodic_bounds::Any; reset_dry::Any; floating_pose::Any; fluid_only::Any
    vel_rho::Any; Velocity::Any; cell_overflow::Any; spherical_row_clip::Any
    ghost_cache::Any; hybrid_ghost_cache::Any; l2_policy::Any; wall_dispatch::Any
    active_ghosts::Any; ghost_launch_cap::Int
    _MdbcLaunchCfg() = new()
end

function launch_mdbc!(Density, Position, GhostPoints, GhostIndex, ParticleType, CellStart, grid, step,
                      SimKernel, SimConstants; threads::Integer = 128, lanes::Val = Val(1), pos_cells = nothing,
                      compact_ghosts::Val = Val(false), inverse_density = nothing, pressure = nothing, periodicity = nothing,
                      ghost_normals = nothing, periodic_bounds = nothing, reset_dry::Val = Val(false), floating_pose = nothing,
                      fluid_only::Val = Val(false), vel_rho = nothing, Velocity = nothing,
                      cell_overflow = nothing, spherical_row_clip::Val = Val(false), ghost_cache = nothing,
                      hybrid_ghost_cache::Val = Val(false), l2_policy = nothing,
                      wall_dispatch = nothing, active_ghosts = nothing, ghost_launch_cap::Int = 0)
    cfg = _MdbcLaunchCfg()
    cfg.Density = Density; cfg.Position = Position; cfg.GhostPoints = GhostPoints; cfg.GhostIndex = GhostIndex
    cfg.ParticleType = ParticleType; cfg.CellStart = CellStart; cfg.grid = grid; cfg.step = step
    cfg.SimKernel = SimKernel; cfg.SimConstants = SimConstants; cfg.threads = Int(threads); cfg.lanes = lanes
    cfg.pos_cells = pos_cells; cfg.compact_ghosts = compact_ghosts; cfg.inverse_density = inverse_density
    cfg.pressure = pressure; cfg.periodicity = periodicity; cfg.ghost_normals = ghost_normals
    cfg.periodic_bounds = periodic_bounds; cfg.reset_dry = reset_dry; cfg.floating_pose = floating_pose
    cfg.fluid_only = fluid_only; cfg.vel_rho = vel_rho; cfg.Velocity = Velocity
    cfg.cell_overflow = cell_overflow; cfg.spherical_row_clip = spherical_row_clip
    cfg.ghost_cache = ghost_cache; cfg.hybrid_ghost_cache = hybrid_ghost_cache
    cfg.l2_policy = l2_policy; cfg.wall_dispatch = wall_dispatch
    cfg.active_ghosts = active_ghosts; cfg.ghost_launch_cap = ghost_launch_cap
    return _launch_mdbc_impl!(cfg)
end

@noinline function _launch_mdbc_impl!(cfg::_MdbcLaunchCfg)
    (; Density, Position, GhostPoints, GhostIndex, ParticleType, CellStart, grid, step,
       SimKernel, SimConstants, threads, lanes, pos_cells, compact_ghosts,
       inverse_density, pressure, periodicity, ghost_normals, periodic_bounds, reset_dry,
       floating_pose, fluid_only, vel_rho, Velocity, cell_overflow, spherical_row_clip,
       ghost_cache, hybrid_ghost_cache, l2_policy, wall_dispatch, active_ghosts, ghost_launch_cap) = cfg
    n_total = length(GhostIndex)
    n_total == 0 && return nothing
    use_active = active_ghosts !== nothing && ghost_launch_cap > 0
    n = use_active ? ghost_launch_cap : n_total
    primary_subset = use_active ? active_ghosts : nothing
    vel_rho === nothing || Density isa VelRhoRhoView || Velocity !== nothing ||
        throw(ArgumentError("Packed VelRho updates in launch_mdbc! require Velocity"))
    K = typeof(lanes).parameters[1]
    Pairs = pos_cells === nothing ? Position : pos_cells
    l2_win = resolve_l2_window(l2_policy, Pairs, Velocity, vel_rho, CellStart, nothing, nothing; mdbc = true)
    has_dyn = ghost_cache !== nothing && ghost_cache.dynamic_owners !== nothing && !isempty(ghost_cache.dynamic_owners)
    s1 = CUDA.stream()
    if has_dyn && wall_dispatch !== nothing
        s2 = wall_dispatch.stream
        ndyn = length(ghost_cache.dynamic_owners)
        CUDA.record(wall_dispatch.fork, s1)
        CUDA.wait(wall_dispatch.fork, s2)
        l2_win === nothing || set_stream_access_policy!(s1, l2_win)
        try
            @cuda threads=threads blocks=cld(n * K, threads) mdbc_kernel!(
                Density, Position, Pairs, GhostPoints, GhostIndex, ParticleType, CellStart, grid, step,
                SimKernel, SimConstants, inverse_density, pressure, lanes, compact_ghosts, Int32(n), periodicity, ghost_normals, periodic_bounds, reset_dry, floating_pose, fluid_only, vel_rho, Velocity, cell_overflow, spherical_row_clip, ghost_cache, primary_subset)
        finally
            l2_win === nothing || reset_stream_access_policy!(s1)
        end
        dyn_raw_args = (Density, Position, Pairs, GhostPoints, GhostIndex, ParticleType, CellStart, grid, step,
            SimKernel, SimConstants, inverse_density, pressure, lanes, compact_ghosts, Int32(ndyn), periodicity, ghost_normals, periodic_bounds, reset_dry, floating_pose, fluid_only, vel_rho, Velocity, cell_overflow, spherical_row_clip, nothing, ghost_cache.dynamic_owners)
        dyn_dev_args = map(CUDA.cudaconvert, dyn_raw_args)
        k_dyn = @cuda launch=false mdbc_kernel!(dyn_dev_args...)
        l2_win === nothing || set_stream_access_policy!(s2, l2_win)
        try
            GC.@preserve dyn_raw_args k_dyn(dyn_dev_args...; threads = threads, blocks = cld(ndyn * K, threads), stream = s2)
        finally
            l2_win === nothing || reset_stream_access_policy!(s2)
        end
        CUDA.record(wall_dispatch.join, s2)
        CUDA.wait(wall_dispatch.join, s1)
        return nothing
    end
    l2_win === nothing || set_stream_access_policy!(s1, l2_win)
    try
        @cuda threads=threads blocks=cld(n * K, threads) mdbc_kernel!(
            Density, Position, Pairs, GhostPoints, GhostIndex, ParticleType, CellStart, grid, step,
            SimKernel, SimConstants, inverse_density, pressure, lanes, compact_ghosts, Int32(n), periodicity, ghost_normals, periodic_bounds, reset_dry, floating_pose, fluid_only, vel_rho, Velocity, cell_overflow, spherical_row_clip, ghost_cache, primary_subset)
        if has_dyn
            ndyn = length(ghost_cache.dynamic_owners)
            @cuda threads=threads blocks=cld(ndyn * K, threads) mdbc_kernel!(
                Density, Position, Pairs, GhostPoints, GhostIndex, ParticleType, CellStart, grid, step,
                SimKernel, SimConstants, inverse_density, pressure, lanes, compact_ghosts, Int32(ndyn), periodicity, ghost_normals, periodic_bounds, reset_dry, floating_pose, fluid_only, vel_rho, Velocity, cell_overflow, spherical_row_clip, nothing, ghost_cache.dynamic_owners)
        end
    finally
        l2_win === nothing || reset_stream_access_policy!(s1)
    end
    return nothing
end

function refresh_floating_ghosts_kernel!(ghosts,normals,owners,types,position,pose,step,::Val{Compact}) where Compact
    step_active(step) || return nothing
    owner = thread_index()
    owner > length(owners) && return nothing
    @inbounds begin
        i = owners[owner]
        if types[i] == Floating
            slot = Compact ? owner : i
            ghosts[slot] = position[i] + floating_ghost_offset(pose,normals[slot],i)
        end
    end
    return nothing
end

function launch_refresh_floating_ghosts!(gpu,pose,step)
    (isempty(gpu.GhostIndex) || isempty(gpu.GhostPoints) || isempty(gpu.GhostNormals)) && return nothing
    @cuda threads=128 blocks=cld(length(gpu.GhostIndex),128) refresh_floating_ghosts_kernel!(
        gpu.GhostPoints,gpu.GhostNormals,gpu.GhostIndex,gpu.Type,gpu.Position,pose,step,Val(gpu.BoundarySlot !== nothing))
    return nothing
end

#---------------------------------------------------------------
include("UpdatedMDBC.jl")
include("SalihBC.jl")

