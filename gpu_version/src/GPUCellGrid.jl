"""
GPU cell list (uniform grid neighbour search).

Particles are binned into a dense grid of cells with edge lengths
`(H / Rx, H / R, ...)` (`H` the kernel support radius, `R` the reach of axes
`2..D` and `Rx` the reach along the contiguous `x` axis, both type parameters
defaulting to `Rx = R`). A particle's neighbours then lie in the
`(2Rx+1) * (2R+1)^(D-1)` cells around its own: `R = Rx = 1` is the classic
cubic grid of edge `H` with a 3x3(x3) stencil, `R = Rx = 2` bins at `H/2` with
a 5x5(x5) stencil, which scans about 42 % less volume in 3D (2.5^3 = 15.6 cells
of edge `H` instead of 27) at the price of more, shorter cell ranges, while
anisotropic x-subdivision (`R = 1, Rx > 1`, e.g. `Rx = 2` or `Rx = 4`) keeps
only `(2R+1)^(D-1)` contiguous row ranges (3 in 2D, 9 in 3D for `R = 1`) and
narrows each x-row from `3H` (`Rx = 1`) to `(2 + 1/Rx) H`. The grid covers the
bounding box of all particles plus an `Rx` cell margin along `x` and an `R`
cell margin on axes `2..D`, so that the rows of neighbouring cells around any
occupied cell are always valid indices. Particles are physically reordered by
cell (counting sort) so that a particle's neighbours in each x-row are
contiguous in memory.

Cell indices are linear with the first coordinate varying fastest. The
`2Rx+1` cells `(cx-Rx .. cx+Rx, cy, cz)` of one row therefore form one
contiguous particle range (`row_range`), which the interaction kernels exploit:
a 3D particle scans `(2R+1)^2` ranges (9 for `R = 1`, 25 for `R = 2`).

`CellStart` stores exclusive prefix sums with a leading zero: particles of
cell `c` occupy the (1-based) index range `CellStart[c]+1 : CellStart[c+1]`.

Positions may be stored in a higher precision than the rest of the state
(`GPUDoublePosition`: `Float64` positions with `Float32` arithmetic). The pair
loops then never touch the double positions: every particle carries a
`PosCell`, its position relative to the anchor of its cell list cell in the
working precision plus the linear cell index (the `poscell` of DualSPHysics),
and the pair vector is `(relᵢ - relⱼ) + cellsize .* (cellᵢ - cellⱼ)`
(`pair_vector`). The cell difference is a small integer known from the row
being scanned, so the pair distance has the precision of the cell edge rather
than of the distance to the origin.
"""
module GPUCellGrid

using Adapt
using CUDA
using StaticArrays
using ..AuxiliaryFunctions: llvm_assume
using ..PeriodicBoundaries: AbstractPeriodicBoundary, PeriodicBoundary, PeriodicBox, wrap_periodic_position, periodic_expansion_flags, periodic_min_span
using ..SimulationGeometry: Fluid, Fixed, Moving, Frozen, Floating
using ..GPUStepState: DeviceStep, StepState, I_STOP, STOP_REBUILD, STOP_PERIODIC_IMAGES,
                      I_GRID_STATUS, I_GRID_ORIGIN, I_GRID_DIMS, I_GRID_NCELLS, I_GRID_FROZEN

export AbstractCellGrid, CellGrid, YMajorCellGrid, SplitXCellGrid, BrickGridMeta, SparseBrickGrid, LoadedBrickGrid, SparseHostGrid, BrickNeighborhood,
       CellListWorkspace, update_cell_list!, compact_nonzero!, unique_cells_host, occupied_cells_host,
       OccupiedCellsWorkspace, export_grid_box, enqueue_occupied_cells_gpu!, decode_occupied_cells!, occupied_cells_gpu!, gpu_occupied_cells_valid,
       occupied_cells_host_bitmask!, HOST_GRID_OCCUPANCY_MAX_PARTICLES, DIRECT_BITMASK_MAX_WORDS,
       map_floor, cell_coords, linear_cell, local_coords, row_offsets, row_range, in_grid,
       reach, x_reach, axis_reach, axis_scale, bin_scale, gather_kernel!, thread_index, load_grid,
       ClipOverflowGrid, clip_overflow,
       row_stride_y, row_stride_z,
       kernel_grid, wall_cell_start, wall_row_mask, wall_mask_row, host_cell_grid, is_sparse, active_brick_count, active_cell_count,
       row_neighborhood, max_row_piece, row_active_bricks, row_piece_range,
       row_has_fluid_bricks, row_has_wall_bricks,
       ghost_brick_neighborhood, brick_row_bricks, brick_piece_range,
       morton3d_u64, morton_radix_sort!,
       PosCell, PosCellIDView, CuPosCellIDView, Pos4, Pos4PosView, load_pos4, store_pos4!,
       AbstractVelRho, VelRho, VelRhoP, VelRhoVelView, VelRhoRhoView, vel_rho_pair, is_canonical_vel_rho,
       VelRho16, VelRho16Array, VelRho16VelView, VelRho16RhoView, VecF16, VecF16View, PosDelta16View,
       ConstScalarVector, SymMatF16, SymMatF16_2D, SymMatF16View,
       AccRate, AccRateAccView, AccRateRateView, AccRate16, AccRate16AccView, AccRate16RateView,
       load_acc_rate, store_acc_rate!, store_acc!,
       load_vec, store_vec!, SCAN_OFFSET_THREADS,
       OffsetCellStart, WallCellStartView, resolve_wall_cell_start,
       CellRow, cell_rows, cell_size, cell_anchor, global_coords, pos_cell, load_pos_cell, pair_vector,
       load_vel_rho, store_vel_rho!, store_vel_rho_p!, spherical_row_xbounds, clipped_row_range,
       sph_clip_dz_r2, sph_clip_row_xbounds,
       CELL_OVERFLOW_SLABS, CELL_OVERFLOW_SLAB_LEN, cell_local_z,
       cell_overflow_distance, overflow_bits, load_cell_overflow, load_cell_overflow_accepted,
       load_cell_overflow_coherent, load_slab_overflow, update_cell_overflow!, block_update_cell_overflow!,
       update_slab_overflow!,
       prepare_cell_grid!, sync_cell_grid!, consume_cell_grid!, GRID_OK, GRID_NOT_NEEDED, GRID_CAPACITY,
       GRID_NONFINITE, GRID_COORD_OVERFLOW, GRID_CELL_OVERFLOW, GRID_MAX_CELLS, GRID_FIXED_BOUNDS,
       ActiveWallSubset, active_wall_count, active_wall_index

const SORT_THREADS = 256
# Padded launch indices and the final, one-based cell boundary must fit Int32.
const CELL_INDEX_LIMIT = Int(typemax(Int32)) - SORT_THREADS
# Default upper bound on coarse Level-1 brick-directory entries (16M bricks = 64 MiB;
# at R=2, Rx=4 with 128 subcells/brick this covers > 2 billion dense fine cells).
const MAX_SPARSE_DIR_ENTRIES = 16_000_000

abstract type AbstractCellGrid{D, R, Rx} end

"""
Return the global 1D thread index as an `Int32`.
"""
@inline function thread_index()
    t = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    llvm_assume(t >= Int32(1))
    return t
end

"""
    map_floor(x, InverseCutOff)

Cell coordinate of position `x`. Identical formula to the CPU version so that
both codes bin particles into the same cells: round to nearest, ties away
from zero.
"""
@inline function map_floor(x::T, InverseCutOff) where {T}
    u = unsafe_trunc(Int32, muladd(abs(x), InverseCutOff, T(0.5)))
    return ifelse(x < zero(T), -u, ifelse(x > zero(T), u, Int32(0)))
end

# Precomputed exact unsigned division `(magic, shift)` for 31-bit dividends
# `0 <= n < 2^31` and positive divisors `1 <= d < 2^31`. Replaces software
# 32-bit `div.u32` (~20 SASS instructions on sm_86) with `mul.wide.u32` + `shr`.
struct FastU32Div
    magic::UInt32
    shift::UInt32
end

@inline function fast_u32_div(d::UInt32)
    l = d <= UInt32(1) ? UInt32(0) : UInt32(32) - UInt32(leading_zeros(d - UInt32(1)))
    shift = UInt32(31) + l
    num = UInt64(1) << shift
    m = Base.udiv_int(num + UInt64(d) - UInt64(1), UInt64(d)) % UInt32
    return FastU32Div(m, shift)
end

@inline fast_udiv(n::UInt32, fd::FastU32Div) =
    ((UInt64(n) * UInt64(fd.magic)) >>> fd.shift) % UInt32

"""
Uniform grid description: `origin` is the global cell coordinate of the first
grid cell (including the margin) and `dims` the number of cells per axis. The
type parameter `R` is the reach of the neighbour stencil in cells along axes
`2..D` (edge `H / R`) and `Rx` is the reach along the contiguous `x` axis
(edge `H / Rx`, see the module documentation); `CellGrid{D, R}` defaults to
`Rx = R` and `CellGrid{D}` is `R = Rx = 1`.
"""
struct CellGrid{D, R, Rx} <: AbstractCellGrid{D, R, Rx}
    origin::NTuple{D, Int32}
    dims::NTuple{D, Int32}
    ncells::Int32
    inv_dims::NTuple{2, FastU32Div}
    @inline function CellGrid{D, R, Rx}(origin::NTuple{D, Int32}, dims::NTuple{D, Int32}, ncells::Int32) where {D, R, Rx}
        d1 = fast_u32_div(reinterpret(UInt32, max(dims[1], Int32(1))))
        d2 = D >= 3 ? fast_u32_div(reinterpret(UInt32, max(dims[2], Int32(1)))) : FastU32Div(UInt32(0x80000000), UInt32(31))
        return new{D, R, Rx}(origin, dims, ncells, (d1, d2))
    end
end

"""
Dense 3D cell grid with `y` as the slowest-varying linear axis
(`1 + l1 + dims[1] * (l3 + dims[3] * l2)`), keeping `x` as the contiguous row
axis while making `y`-slab Dual-GPU partitions `[interior | interface | halo]`
strictly contiguous in particle memory.
"""
struct YMajorCellGrid{R, Rx} <: AbstractCellGrid{3, R, Rx}
    origin::NTuple{3, Int32}
    dims::NTuple{3, Int32}
    ncells::Int32
    inv_dims::NTuple{2, FastU32Div} # (1/dims[1], 1/dims[3])
    @inline function YMajorCellGrid{R, Rx}(origin::NTuple{3, Int32}, dims::NTuple{3, Int32}, ncells::Int32) where {R, Rx}
        d1 = fast_u32_div(reinterpret(UInt32, max(dims[1], Int32(1))))
        d3 = fast_u32_div(reinterpret(UInt32, max(dims[3], Int32(1))))
        return new{R, Rx}(origin, dims, ncells, (d1, d3))
    end
end
YMajorCellGrid(g::CellGrid{3, R, Rx}) where {R, Rx} = YMajorCellGrid{R, Rx}(g.origin, g.dims, g.ncells)

"""
Two-zone dense cell grid split along `x` at local column `split_lx`:
Zone 0 (`1:ncells0`) packs all strictly interior `x`-columns contiguously ahead
of Zone 1 (`(ncells0+1):ncells`, interface + halo) while preserving contiguous
`x`-rows inside each zone via 2-piece `row_piece_range` dispatch.
"""
struct SplitXCellGrid{D, R, Rx} <: AbstractCellGrid{D, R, Rx}
    origin::NTuple{D, Int32}
    dims::NTuple{D, Int32}
    ncells::Int32
    split_lx::Int32
    is_left::Bool
    w0::Int32
    w1::Int32
    ncells0::Int32
    inv_w0::FastU32Div
    inv_w1::FastU32Div
    inv_d2::FastU32Div
    @inline function SplitXCellGrid{D, R, Rx}(origin::NTuple{D, Int32}, dims::NTuple{D, Int32},
                                              ncells::Int32, split_lx::Int32, is_left::Bool) where {D, R, Rx}
        w0 = is_left ? split_lx : (dims[1] - split_lx)
        w1 = dims[1] - w0
        plane = D == 3 ? dims[2] * dims[3] : dims[2]
        ncells0 = w0 * plane
        iw0 = fast_u32_div(reinterpret(UInt32, max(w0, Int32(1))))
        iw1 = fast_u32_div(reinterpret(UInt32, max(w1, Int32(1))))
        id2 = D >= 3 ? fast_u32_div(reinterpret(UInt32, max(dims[2], Int32(1)))) : FastU32Div(UInt32(0x80000000), UInt32(31))
        return new{D, R, Rx}(origin, dims, ncells, split_lx, is_left, w0, w1, ncells0, iw0, iw1, id2)
    end
end
SplitXCellGrid(g::CellGrid{D, R, Rx}, split_lx::Integer, is_left::Bool) where {D, R, Rx} =
    SplitXCellGrid{D, R, Rx}(g.origin, g.dims, g.ncells, Int32(split_lx), is_left)

@inline row_stride_y(g::CellGrid{2}) = g.dims[1]
@inline row_stride_z(::CellGrid{2}) = Int32(0)
@inline row_stride_y(g::CellGrid{3}) = g.dims[1]
@inline row_stride_z(g::CellGrid{3}) = g.dims[1] * g.dims[2]
@inline row_stride_y(g::YMajorCellGrid) = g.dims[1] * g.dims[3]
@inline row_stride_z(g::YMajorCellGrid) = g.dims[1]
@inline row_stride_y(::AbstractCellGrid) = Int32(0)
@inline row_stride_z(::AbstractCellGrid) = Int32(0)

# The grid is built on the device. Simulations return this header through the
# timestep state; standalone rebuilds copy it separately. Bounding-box partials
# stay on the device. GRID_NOT_NEEDED marks skipped conditional preparation.
const GRID_OK             = Int32(0)
const GRID_NOT_NEEDED     = Int32(1)
const GRID_CAPACITY       = Int32(2)
const GRID_NONFINITE      = Int32(3)
const GRID_COORD_OVERFLOW = Int32(4)
const GRID_CELL_OVERFLOW  = Int32(5)
const GRID_MAX_CELLS      = Int32(6)
const GRID_FIXED_BOUNDS   = Int32(7)

struct GridBuildState{D, R, Rx}
    grid::CellGrid{D, R, Rx}
    status::Int32
    nfrozen::Int32
end
GridBuildState(grid::CellGrid{D, R, Rx}, status, nfrozen = Int32(0)) where {D, R, Rx} =
    GridBuildState{D, R, Rx}(grid, Int32(status), Int32(nfrozen))
GridBuildState{D, R, Rx}(grid, status) where {D, R, Rx} =
    GridBuildState{D, R, Rx}(grid, Int32(status), Int32(0))
GridBuildState{D, R}(grid::CellGrid{D, R, Rx}, status, nfrozen = Int32(0)) where {D, R, Rx} =
    GridBuildState{D, R, Rx}(grid, Int32(status), Int32(nfrozen))

struct BoundingBoxWorkspace{D, T}
    partial::CuVector{T}
    invalid::CuVector{Int32}
    nblocks::Int
end

function BoundingBoxWorkspace{D, T}(n::Integer) where {D, T}
    nblocks = max(1, min(512, cld(n, 256)))
    return BoundingBoxWorkspace{D, T}(CuVector{T}(undef, 2D * nblocks),
                                      CuVector{Int32}(undef, nblocks), nblocks)
end

(::Type{CellGrid{D, R}})(origin, dims, ncells) where {D, R} = CellGrid{D, R, R}(origin, dims, ncells)
(::Type{CellGrid{D}})(origin, dims, ncells) where {D} = CellGrid{D, 1, 1}(origin, dims, ncells)
CellGrid{D, R, Rx}() where {D, R, Rx} = CellGrid{D, R, Rx}(ntuple(_ -> Int32(0), Val(D)), ntuple(_ -> Int32(1), Val(D)), Int32(1))
CellGrid{D, R}() where {D, R} = CellGrid{D, R, R}()
CellGrid{D}() where {D} = CellGrid{D, 1, 1}()

"""
    reach(grid) -> Int32

Number of cells the neighbour stencil extends from a particle's own cell along
axes `2..D` (`R`, matching `GPUCellSubdivision`).
"""
@inline reach(::AbstractCellGrid{D, R}) where {D, R} = Int32(R)

"""
    x_reach(grid) -> Int32

Number of cells the neighbour stencil extends from a particle's own cell along
the contiguous `x` axis (`Rx`, matching `GPUXCellSubdivision`).
"""
@inline x_reach(::AbstractCellGrid{D, R, Rx}) where {D, R, Rx} = Int32(Rx)

@inline axis_reach(::AbstractCellGrid{D, R, Rx}, d::Integer) where {D, R, Rx} = d == 1 ? Int32(Rx) : Int32(R)
@inline axis_reach(::Val{R}, ::Val{Rx}, d::Integer) where {R, Rx} = d == 1 ? Int32(Rx) : Int32(R)
@inline axis_scale(s::Real, d::Integer) = s
@inline axis_scale(s::Union{Tuple, StaticVector}, d::Integer) = @inbounds s[d]
@inline scale_valid(s::Real) = isfinite(s) & (s > zero(s))
@inline scale_valid(s::Union{Tuple, StaticVector}) = all(x -> isfinite(x) & (x > zero(x)), s)

"""
    bin_scale(grid, InverseCutOff)

Factor that converts a position into cell coordinates of `grid`: scalar `R / H`
when `Rx == R`, or `SVector{D, T}((Rx / H, R / H, ...))` when `Rx != R`.
`R` and `Rx` are small integers, so the scaled values are exact for `1, 2, 4`.
"""
@inline bin_scale(::AbstractCellGrid{D, R, R}, InverseCutOff::T) where {D, R, T} = T(R) * InverseCutOff
@inline bin_scale(::AbstractCellGrid{D, R, Rx}, InverseCutOff::T) where {D, R, Rx, T} =
    SVector{D, T}(ntuple(d -> (d == 1 ? T(Rx) : T(R)) * InverseCutOff, Val(D)))

"""
    load_grid(g) -> AbstractCellGrid

Grid description for a kernel: either a `CellGrid` passed by value, the single
element of a device vector (`CellListWorkspace.grid_dev`), or a
`SparseBrickGrid` (loaded into a `LoadedBrickGrid`), which lets kernels pick up
the grid of the latest cell list rebuild without changing launch arguments.
"""
@inline load_grid(g::AbstractCellGrid) = g
@inline load_grid(v::AbstractVector{<:AbstractCellGrid}) = @inbounds v[1]

"""
    ClipOverflowGrid(grid, cell_overflow)

Grid argument that also carries the live `cell_overflow` buffer, so kernels
evaluated on a stale cell list can widen spherical row clipping by the
conservative overflow bound `δ` (see [`clip_overflow`](@ref)).
"""
struct ClipOverflowGrid{G, O}
    grid::G
    cell_overflow::O
end
Adapt.adapt_structure(to, g::ClipOverflowGrid) =
    ClipOverflowGrid(Adapt.adapt(to, g.grid), Adapt.adapt(to, g.cell_overflow))
Base.Array(g::ClipOverflowGrid) = Array(g.grid)
@inline load_grid(g::ClipOverflowGrid) = load_grid(g.grid)

"""
    clip_overflow(gridarg, T) -> T

Conservative cell-overflow bound `δ` for spherical row clipping: the live value
for a [`ClipOverflowGrid`](@ref), zero for a freshly binned plain grid.
"""
@inline clip_overflow(g::ClipOverflowGrid, ::Type{T}) where {T} = load_cell_overflow(g.cell_overflow, T)
@inline clip_overflow(g, ::Type{T}) where {T} = zero(T)

#---------------------------------------------------------------
# Sparse 2-Level Brick Grid (3D coarse directory + compact Morton-ordered bricks)
#---------------------------------------------------------------

# Power-of-two brick dimensions chosen so `Bx >= 4*Rx` (at least half of all
# subcells in x are strictly interior with zero x-brick splits, e.g. `16 x 4 x 4
# = 256` subcells = `4H x 2H x 2H` at `R=2, Rx=4`) and `By = Bz >= 2*R`.
# Every particle's `±H` stencil touches at most 2 bricks per axis (<= 8 bricks total).
const BRICK_ID_MASK   = Int32(0x3fffffff)
const BRICK_FLUID_BIT = Int32(0x40000000)
const BRICK_WALL_BIT  = reinterpret(Int32, UInt32(0x80000000))

@inline brick_dim_x(::Val{Rx}) where {Rx} = Int32(nextpow(2, 4 * Rx))
@inline brick_dim_yz(::Val{R}) where {R} = Int32(nextpow(2, 2 * R))
@inline brick_shift_x(::Val{Rx}) where {Rx} = Int32(trailing_zeros(nextpow(2, 4 * Rx)))
@inline brick_shift_yz(::Val{R}) where {R} = Int32(trailing_zeros(nextpow(2, 2 * R)))
@inline brick_axis_shift(::Val{R}, ::Val{Rx}, d::Integer) where {R, Rx} =
    d == 1 ? brick_shift_x(Val(Rx)) : brick_shift_yz(Val(R))
@inline brick_vol_shift(::Val{R}, ::Val{Rx}) where {R, Rx} =
    brick_shift_x(Val(Rx)) + Int32(2) * brick_shift_yz(Val(R))
@inline brick_vol(::Val{R}, ::Val{Rx}) where {R, Rx} =
    Int32(1) << brick_vol_shift(Val(R), Val(Rx))

"""
Device-resident metadata for a 3D sparse 2-level brick grid.
`origin` and `dims` retain the fine-cell bounding box for fixed-grid checks and
export; `brick_origin` and `brick_dims` describe the coarse Level-1 directory
(including a 1-brick empty margin on all 6 faces); `n_bricks` is the active
brick count `M`; `ncells = 1 + M * BVol` is the active slot count (slot 1 is
reserved for inactive/frozen particles; active bricks occupy slots `2:ncells`).
"""
struct BrickGridMeta{D, R, Rx}
    origin::NTuple{D, Int32}
    dims::NTuple{D, Int32}
    brick_origin::NTuple{D, Int32}
    brick_dims::NTuple{D, Int32}
    n_bricks::Int32
    ncells::Int32
end

function BrickGridMeta{D, R, Rx}() where {D, R, Rx}
    z = ntuple(_ -> Int32(0), Val(D))
    o = ntuple(_ -> Int32(1), Val(D))
    return BrickGridMeta{D, R, Rx}(z, o, z, o, Int32(0), Int32(1))
end

"""
Fixed-pointer handle to a sparse 2-level brick grid passed to GPU kernels.
Adapts cleanly to device pointers without per-rebuild launch argument changes
unless directory or brick capacity grows (`generation` increments).
"""
struct SparseBrickGrid{D, R, Rx, MetaV <: AbstractVector{BrickGridMeta{D, R, Rx}},
                       DirV <: AbstractVector{Int32}, CoordV <: AbstractVector{NTuple{D, Int32}}}
    meta::MetaV
    dir::DirV
    coords::CoordV
end

Adapt.adapt_structure(to, g::SparseBrickGrid{D, R, Rx}) where {D, R, Rx} =
    SparseBrickGrid{D, R, Rx, typeof(Adapt.adapt(to, g.meta)), typeof(Adapt.adapt(to, g.dir)), typeof(Adapt.adapt(to, g.coords))}(
        Adapt.adapt(to, g.meta), Adapt.adapt(to, g.dir), Adapt.adapt(to, g.coords))

"""
Kernel-loaded sparse brick grid (holds the scalar `BrickGridMeta` in registers
alongside the Level-1 directory and Level-2 brick coordinate pointers).
"""
struct LoadedBrickGrid{D, R, Rx, DirV <: AbstractVector{Int32}, CoordV <: AbstractVector{NTuple{D, Int32}}} <: AbstractCellGrid{D, R, Rx}
    meta::BrickGridMeta{D, R, Rx}
    dir::DirV
    coords::CoordV
end

@inline load_grid(g::SparseBrickGrid{D, R, Rx}) where {D, R, Rx} =
    LoadedBrickGrid{D, R, Rx, typeof(g.dir), typeof(g.coords)}(@inbounds(g.meta[1]), g.dir, g.coords)
@inline load_grid(v::AbstractVector{<:BrickGridMeta}) = @inbounds v[1]

"""
Host-side snapshot of a sparse brick grid for decoding `CellID` slots into
global fine-cell `CartesianIndex` coordinates on download.
"""
struct SparseHostGrid{D, R, Rx}
    meta::BrickGridMeta{D, R, Rx}
    coords::Vector{NTuple{D, Int32}}
end

@inline function global_coords(grid::Union{LoadedBrickGrid{3, R, Rx}, SparseHostGrid{3, R, Rx}}, slot::Int32) where {R, Rx}
    slot <= Int32(1) && return grid.meta.origin
    Sx = brick_shift_x(Val(Rx))
    Sy = brick_shift_yz(Val(R))
    SVol = brick_vol_shift(Val(R), Val(Rx))
    Bx = brick_dim_x(Val(Rx))
    By = brick_dim_yz(Val(R))
    BVol = brick_vol(Val(R), Val(Rx))
    slot0 = slot - Int32(2)
    b = (slot0 >> SVol) + Int32(1)
    loc = slot0 & (BVol - Int32(1))
    lx = loc & (Bx - Int32(1))
    ly = (loc >> Sx) & (By - Int32(1))
    lz = loc >> (Sx + Sy)
    bx, by, bz = @inbounds grid.coords[b]
    return ((bx << Sx) + lx, (by << Sy) + ly, (bz << Sy) + lz)
end

"""
Compact 2-register brick anchor for a particle in a 3D sparse 2-level brick grid:
`d_self` is the 1-based Level-1 directory index of the particle's own brick and
`loc` packs `(lx, ly, lz)` as `lx + ((ly + By * lz) << Sx)`. Every row lookup
visits the center brick (`bx`, shared by all threads in the same brick for warp
coherence) before the optional side neighbor (`bx - 1` or `bx + 1`).
"""
struct BrickNeighborhood{R, Rx}
    d_self::Int32
    loc::Int32
end

"""
Bounds-checked brick anchor for mDBC ghost nodes, which may lie outside the
particle brick bounding box.
"""
struct GhostBrickNeighborhood{R, Rx}
    lbx::Int32
    lby::Int32
    lbz::Int32
    loc::Int32
end

@inline function brick_neighborhood(grid::LoadedBrickGrid{3, R, Rx}, slot::Int32) where {R, Rx}
    SVol = brick_vol_shift(Val(R), Val(Rx))
    BVol = brick_vol(Val(R), Val(Rx))
    slot0 = slot - Int32(2)
    b_self = (slot0 >> SVol) + Int32(1)
    loc = slot0 & (BVol - Int32(1))
    bx, by, bz = @inbounds grid.coords[b_self]
    bo = grid.meta.brick_origin
    bd = grid.meta.brick_dims
    d_self = Int32(1) + (bx - bo[1]) + bd[1] * ((by - bo[2]) + bd[2] * (bz - bo[3]))
    return BrickNeighborhood{R, Rx}(d_self, loc)
end

@inline function _lookup_brick_checked(dir, lbx::Int32, lby::Int32, lbz::Int32, bd::NTuple{3, Int32})
    if (lbx >= Int32(0)) & (lbx < bd[1]) & (lby >= Int32(0)) & (lby < bd[2]) & (lbz >= Int32(0)) & (lbz < bd[3])
        return @inbounds dir[Int32(1) + lbx + bd[1] * (lby + bd[2] * lbz)]
    end
    return Int32(0)
end

@inline function ghost_brick_neighborhood(grid::LoadedBrickGrid{3, R, Rx}, cg::NTuple{3, Int32}) where {R, Rx}
    Sx = brick_shift_x(Val(Rx))
    Sy = brick_shift_yz(Val(R))
    Bx = brick_dim_x(Val(Rx))
    By = brick_dim_yz(Val(R))
    bx = cg[1] >> Sx; lx = cg[1] & (Bx - Int32(1))
    by = cg[2] >> Sy; ly = cg[2] & (By - Int32(1))
    bz = cg[3] >> Sy; lz = cg[3] & (By - Int32(1))
    bo = grid.meta.brick_origin
    loc = lx + ((ly + By * lz) << Sx)
    return GhostBrickNeighborhood{R, Rx}(bx - bo[1], by - bo[2], bz - bo[3], loc)
end

@inline function brick_row_bricks(grid::LoadedBrickGrid{3, R, Rx}, nb::BrickNeighborhood{R, Rx},
                                  dy::Int32, dz::Int32,
                                  dx_lo::Int32 = -Int32(Rx), dx_hi::Int32 = Int32(Rx)) where {R, Rx}
    Sx = brick_shift_x(Val(Rx))
    Sy = brick_shift_yz(Val(R))
    Bx = brick_dim_x(Val(Rx))
    By = brick_dim_yz(Val(R))
    lx = nb.loc & (Bx - Int32(1))
    ly = (nb.loc >> Sx) & (By - Int32(1))
    lz = nb.loc >> (Sx + Sy)
    ny = ly + dy
    nz = lz + dz
    db_y = ny >> Sy
    db_z = nz >> Sy
    ly_n = ny & (By - Int32(1))
    lz_n = nz & (By - Int32(1))
    bd = grid.meta.brick_dims
    n1 = bd[1]
    d_center = nb.d_self + db_y * n1 + db_z * (n1 * bd[2])
    b_center = @inbounds grid.dir[d_center]
    need_side = (lx + dx_lo < Int32(0)) | (lx + dx_hi >= Bx)
    b_side = if need_side
        side_dx = ifelse(lx < (Bx >> Int32(1)), Int32(-1), Int32(1))
        @inbounds grid.dir[d_center + side_dx]
    else
        Int32(0)
    end
    row_local_off = (ly_n + By * lz_n) << Sx
    return b_center, b_side, row_local_off
end

@inline function brick_row_bricks(grid::LoadedBrickGrid{3, R, Rx}, nb::GhostBrickNeighborhood{R, Rx},
                                  dy::Int32, dz::Int32,
                                  dx_lo::Int32 = -Int32(Rx), dx_hi::Int32 = Int32(Rx)) where {R, Rx}
    Sx = brick_shift_x(Val(Rx))
    Sy = brick_shift_yz(Val(R))
    Bx = brick_dim_x(Val(Rx))
    By = brick_dim_yz(Val(R))
    lx = nb.loc & (Bx - Int32(1))
    ly = (nb.loc >> Sx) & (By - Int32(1))
    lz = nb.loc >> (Sx + Sy)
    ny = ly + dy
    nz = lz + dz
    db_y = ny >> Sy
    db_z = nz >> Sy
    ly_n = ny & (By - Int32(1))
    lz_n = nz & (By - Int32(1))
    bd = grid.meta.brick_dims
    b_center = _lookup_brick_checked(grid.dir, nb.lbx, nb.lby + db_y, nb.lbz + db_z, bd)
    need_side = (lx + dx_lo < Int32(0)) | (lx + dx_hi >= Bx)
    b_side = if need_side
        side_dx = ifelse(lx < (Bx >> Int32(1)), Int32(-1), Int32(1))
        _lookup_brick_checked(grid.dir, nb.lbx + side_dx, nb.lby + db_y, nb.lbz + db_z, bd)
    else
        Int32(0)
    end
    row_local_off = (ly_n + By * lz_n) << Sx
    return b_center, b_side, row_local_off
end

@inline brick_row_bricks(grid::LoadedBrickGrid{3, R, Rx}, nb::Union{BrickNeighborhood{R, Rx}, GhostBrickNeighborhood{R, Rx}}, row) where {R, Rx} =
    brick_row_bricks(grid, nb, row.dy, row.dz)
@inline brick_row_bricks(grid::LoadedBrickGrid{3, R, Rx}, nb::Union{BrickNeighborhood{R, Rx}, GhostBrickNeighborhood{R, Rx}}, row, dx_lo::Int32, dx_hi::Int32) where {R, Rx} =
    brick_row_bricks(grid, nb, row.dy, row.dz, dx_lo, dx_hi)

@inline function brick_piece_range(::LoadedBrickGrid{3, R, Rx}, CellStart,
                                   nb::Union{BrickNeighborhood{R, Rx}, GhostBrickNeighborhood{R, Rx}},
                                   b_center::Int32, b_side::Int32, row_local_off::Int32,
                                   dx_lo::Int32, dx_hi::Int32, piece::Int32,
                                   ::Val{PartKind} = Val(0)) where {R, Rx, PartKind}
    Bx = brick_dim_x(Val(Rx))
    SVol = brick_vol_shift(Val(R), Val(Rx))
    lx = nb.loc & (Bx - Int32(1))
    side_shift = ifelse(lx < (Bx >> Int32(1)), Bx, -Bx)
    b_raw = ifelse(piece == Int32(0), b_center, b_side)
    # PartKind: 0 = any occupied brick, 1 = brick has fluid (bit 30), 2 = brick has wall (sign bit 31).
    present = if PartKind == 1
        (b_raw & BRICK_FLUID_BIT) != Int32(0)
    elseif PartKind == 2
        b_raw < Int32(0)
    else
        b_raw != Int32(0)
    end
    shift_x = ifelse(piece == Int32(0), Int32(0), side_shift)
    s_lo = max(lx + dx_lo + shift_x, Int32(0))
    s_hi = min(lx + dx_hi + shift_x, Bx - Int32(1))
    if !present || s_lo > s_hi
        return Int32(1), Int32(0), Int32(0)
    end
    b = b_raw & BRICK_ID_MASK
    base = Int32(1) + ((b - Int32(1)) << SVol) + row_local_off
    @inbounds jlo = CellStart[base + s_lo + Int32(1)] + Int32(1)
    @inbounds jhi = CellStart[base + s_hi + Int32(2)]
    rowcell = base + lx + shift_x + Int32(1)
    return jlo, jhi, rowcell
end

# Unified row-piece dispatch so dense `CellGrid` / `YMajorCellGrid` compile with
# zero loop overhead while `SplitXCellGrid` and `LoadedBrickGrid` share the exact
# same 2-piece inner pair-loop body.
@inline row_neighborhood(::Union{CellGrid, YMajorCellGrid}, ::Int32) = nothing
@inline row_neighborhood(grid::SplitXCellGrid, c::Int32) = local_coords(grid, c)
@inline row_neighborhood(grid::LoadedBrickGrid{3}, c::Int32) = brick_neighborhood(grid, c)
@inline max_row_piece(::Union{CellGrid, YMajorCellGrid}) = Int32(0)
@inline max_row_piece(::Union{SplitXCellGrid, LoadedBrickGrid}) = Int32(1)
# For dense `CellGrid` / `YMajorCellGrid`, `-1` has both BRICK_FLUID_BIT and BRICK_WALL_BIT
# set so partition-presence checks constant-fold to `true` with zero emitted instructions.
@inline row_active_bricks(::Union{CellGrid, YMajorCellGrid}, nb, row) = (Int32(-1), Int32(0), Int32(0))
@inline row_active_bricks(::Union{CellGrid, YMajorCellGrid}, nb, row, dx_lo::Int32, dx_hi::Int32) = (Int32(-1), Int32(0), Int32(0))
@inline function row_active_bricks(grid::SplitXCellGrid{D, R, Rx}, nb, row,
                                   dx_lo::Int32 = -Int32(Rx), dx_hi::Int32 = Int32(Rx)) where {D, R, Rx}
    l1 = nb[1]
    xlo = l1 + dx_lo
    xhi = l1 + dx_hi
    z0_lo = grid.is_left ? Int32(0) : grid.split_lx
    z0_hi = grid.is_left ? (grid.split_lx - Int32(1)) : (grid.dims[1] - Int32(1))
    z1_lo = grid.is_left ? grid.split_lx : Int32(0)
    z1_hi = grid.is_left ? (grid.dims[1] - Int32(1)) : (grid.split_lx - Int32(1))
    has0 = max(xlo, z0_lo) <= min(xhi, z0_hi)
    has1 = max(xlo, z1_lo) <= min(xhi, z1_hi)
    return ifelse(has0, Int32(-1), Int32(0)), ifelse(has1, Int32(-1), Int32(0)), Int32(0)
end
@inline row_active_bricks(grid::LoadedBrickGrid{3}, nb, row) = brick_row_bricks(grid, nb, row)
@inline row_active_bricks(grid::LoadedBrickGrid{3}, nb, row, dx_lo::Int32, dx_hi::Int32) = brick_row_bricks(grid, nb, row, dx_lo, dx_hi)
@inline row_has_fluid_bricks(b0::Int32, b1::Int32) = ((b0 | b1) & BRICK_FLUID_BIT) != Int32(0)
@inline row_has_wall_bricks(b0::Int32, b1::Int32) = (b0 | b1) < Int32(0)

@inline function row_piece_range(grid::Union{CellGrid, YMajorCellGrid}, CellStart, c::Int32, nb, row,
                                 b0::Int32, b1::Int32, row_local_off::Int32,
                                 dx_lo::Int32, dx_hi::Int32, piece::Int32, ::Val{UseClip},
                                 ::Val{PartKind} = Val(0)) where {UseClip, PartKind}
    rowcell = c + row.off
    jlo, jhi = UseClip ?
        clipped_row_range(CellStart, rowcell, dx_lo, dx_hi) :
        row_range(grid, CellStart, c, row)
    return jlo, jhi, rowcell
end

@inline function row_piece_range(grid::SplitXCellGrid{D, R, Rx}, CellStart, c::Int32, nb, row,
                                 b0::Int32, b1::Int32, row_local_off::Int32,
                                 dx_lo::Int32, dx_hi::Int32, piece::Int32, ::Val{UseClip},
                                 ::Val{PartKind} = Val(0)) where {D, R, Rx, UseClip, PartKind}
    b_flag = ifelse(piece == Int32(0), b0, b1)
    b_flag == Int32(0) && return Int32(1), Int32(0), Int32(0)
    l1 = nb[1]
    xlo = l1 + (UseClip ? dx_lo : -Int32(Rx))
    xhi = l1 + (UseClip ? dx_hi : Int32(Rx))
    ny = nb[2] + row.dy
    row_idx = D == 3 ? (ny + grid.dims[2] * (nb[3] + row.dz)) : ny
    if piece == Int32(0)
        z_lo = grid.is_left ? Int32(0) : grid.split_lx
        z_hi = grid.is_left ? (grid.split_lx - Int32(1)) : (grid.dims[1] - Int32(1))
        a = max(xlo, z_lo)
        e = min(xhi, z_hi)
        a > e && return Int32(1), Int32(0), Int32(0)
        base = Int32(1) + grid.w0 * row_idx
        @inbounds jlo = CellStart[base + (a - z_lo)] + Int32(1)
        @inbounds jhi = CellStart[base + (e - z_lo) + Int32(1)]
        rowcell = base + (l1 - z_lo)
        return jlo, jhi, rowcell
    else
        z_lo = grid.is_left ? grid.split_lx : Int32(0)
        z_hi = grid.is_left ? (grid.dims[1] - Int32(1)) : (grid.split_lx - Int32(1))
        a = max(xlo, z_lo)
        e = min(xhi, z_hi)
        a > e && return Int32(1), Int32(0), Int32(0)
        base = grid.ncells0 + Int32(1) + grid.w1 * row_idx
        @inbounds jlo = CellStart[base + (a - z_lo)] + Int32(1)
        @inbounds jhi = CellStart[base + (e - z_lo) + Int32(1)]
        rowcell = base + (l1 - z_lo)
        return jlo, jhi, rowcell
    end
end

@inline function row_piece_range(grid::LoadedBrickGrid{3}, CellStart, c::Int32, nb, row,
                                 b0::Int32, b1::Int32, row_local_off::Int32,
                                 dx_lo::Int32, dx_hi::Int32, piece::Int32, ::Val{UseClip},
                                 ::Val{PartKind} = Val(0)) where {UseClip, PartKind}
    return brick_piece_range(grid, CellStart, nb, b0, b1, row_local_off, dx_lo, dx_hi, piece, Val(PartKind))
end

#---------------------------------------------------------------
# Preallocated Int32 prefix scan
#---------------------------------------------------------------

const SCAN_THREADS = 256

"""
    IntScanWorkspace(n)

Scratch storage for the block-hierarchical exclusive/inclusive `Int32` scan
used by the cell histogram and stream compaction. CUDA.jl's generic scan
allocates an aggregate vector for long inputs; keeping those vectors here
avoids temporary device allocations during steady-state rebuilds and leaves
all scan pointers stable between graph replays. Host launches still allocate.
"""
mutable struct IntScanWorkspace
    capacity::Int
    sums::Vector{CuVector{Int32}}
    offsets::Vector{CuVector{Int32}}
end

function IntScanWorkspace(n::Integer)
    capacity = max(1, Int(n))
    sums = CuVector{Int32}[]
    offsets = CuVector{Int32}[]
    level_n = capacity
    while true
        nb = cld(level_n, SCAN_THREADS)
        push!(sums, CuVector{Int32}(undef, max(1, nb)))
        push!(offsets, CuVector{Int32}(undef, max(1, nb)))
        nb <= 1 && break
        level_n = nb
    end
    return IntScanWorkspace(capacity, sums, offsets)
end

function ensure_scan_capacity!(ws::IntScanWorkspace, n::Integer)
    n <= ws.capacity && return nothing
    newcap = max(Int(n), max(ws.capacity + 1, (3 * ws.capacity) ÷ 2))
    old_sums = ws.sums
    old_offsets = ws.offsets
    fresh = IntScanWorkspace(newcap)
    ws.capacity = fresh.capacity
    ws.sums = fresh.sums
    ws.offsets = fresh.offsets
    foreach(CUDA.unsafe_free!, old_sums)
    foreach(CUDA.unsafe_free!, old_offsets)
    return nothing
end

@inline function cell_coords(pos::SVector{D, T}, InverseCutOff::Real) where {D, T}
    return ntuple(d -> map_floor(pos[d], InverseCutOff), Val(D))
end

@inline function cell_coords(pos::SVector{D, T}, InverseCutOff::Union{NTuple{D, Real}, StaticVector{D, <:Real}}) where {D, T}
    return ntuple(d -> map_floor(pos[d], @inbounds(InverseCutOff[d])), Val(D))
end

@inline function in_grid(grid::Union{CellGrid{D}, SplitXCellGrid{D}}, c::NTuple{D, Int32}) where {D}
    ok = true
    for d in 1:D
        l = c[d] - grid.origin[d]
        ok &= (l >= Int32(0)) & (l < grid.dims[d])
    end
    return ok
end
@inline function in_grid(grid::YMajorCellGrid, c::NTuple{3, Int32})
    ok = true
    for d in 1:3
        l = c[d] - grid.origin[d]
        ok &= (l >= Int32(0)) & (l < grid.dims[d])
    end
    return ok
end

"""
Linear (1-based) cell index of the global cell coordinates `c`. The result is
clamped to the interior of the grid (`Rx` cells away from the `x` edge and `R`
cells away from the `2..D` edges, i.e. inside the margin) so that a corrupt
position can never produce an out of bounds neighbour range.
"""
@inline function linear_cell(grid::CellGrid{2, R, Rx}, c::NTuple{2, Int32}) where {R, Rx}
    l1 = clamp(c[1] - grid.origin[1], Int32(Rx), grid.dims[1] - Int32(Rx + 1))
    l2 = clamp(c[2] - grid.origin[2], Int32(R), grid.dims[2] - Int32(R + 1))
    return Int32(1) + l1 + grid.dims[1] * l2
end

@inline function linear_cell(grid::CellGrid{3, R, Rx}, c::NTuple{3, Int32}) where {R, Rx}
    l1 = clamp(c[1] - grid.origin[1], Int32(Rx), grid.dims[1] - Int32(Rx + 1))
    l2 = clamp(c[2] - grid.origin[2], Int32(R), grid.dims[2] - Int32(R + 1))
    l3 = clamp(c[3] - grid.origin[3], Int32(R), grid.dims[3] - Int32(R + 1))
    return Int32(1) + l1 + grid.dims[1] * (l2 + grid.dims[2] * l3)
end

@inline function linear_cell(grid::YMajorCellGrid{R, Rx}, c::NTuple{3, Int32}) where {R, Rx}
    l1 = clamp(c[1] - grid.origin[1], Int32(Rx), grid.dims[1] - Int32(Rx + 1))
    l2 = clamp(c[2] - grid.origin[2], Int32(R), grid.dims[2] - Int32(R + 1))
    l3 = clamp(c[3] - grid.origin[3], Int32(R), grid.dims[3] - Int32(R + 1))
    return Int32(1) + l1 + grid.dims[1] * (l3 + grid.dims[3] * l2)
end

@inline function linear_cell(grid::SplitXCellGrid{2, R, Rx}, c::NTuple{2, Int32}) where {R, Rx}
    l1 = clamp(c[1] - grid.origin[1], Int32(Rx), grid.dims[1] - Int32(Rx + 1))
    l2 = clamp(c[2] - grid.origin[2], Int32(R), grid.dims[2] - Int32(R + 1))
    if grid.is_left ? (l1 < grid.split_lx) : (l1 >= grid.split_lx)
        lx0 = grid.is_left ? l1 : (l1 - grid.split_lx)
        return Int32(1) + lx0 + grid.w0 * l2
    else
        lx1 = grid.is_left ? (l1 - grid.split_lx) : l1
        return grid.ncells0 + Int32(1) + lx1 + grid.w1 * l2
    end
end

@inline function linear_cell(grid::SplitXCellGrid{3, R, Rx}, c::NTuple{3, Int32}) where {R, Rx}
    l1 = clamp(c[1] - grid.origin[1], Int32(Rx), grid.dims[1] - Int32(Rx + 1))
    l2 = clamp(c[2] - grid.origin[2], Int32(R), grid.dims[2] - Int32(R + 1))
    l3 = clamp(c[3] - grid.origin[3], Int32(R), grid.dims[3] - Int32(R + 1))
    row_idx = l2 + grid.dims[2] * l3
    if grid.is_left ? (l1 < grid.split_lx) : (l1 >= grid.split_lx)
        lx0 = grid.is_left ? l1 : (l1 - grid.split_lx)
        return Int32(1) + lx0 + grid.w0 * row_idx
    else
        lx1 = grid.is_left ? (l1 - grid.split_lx) : l1
        return grid.ncells0 + Int32(1) + lx1 + grid.w1 * row_idx
    end
end

"""
Linear index from local (0-based, unclamped) coordinates.
"""
@inline linear_local(grid::CellGrid{2}, l::NTuple{2, Int32}) = Int32(1) + l[1] + grid.dims[1] * l[2]
@inline linear_local(grid::CellGrid{3}, l::NTuple{3, Int32}) = Int32(1) + l[1] + grid.dims[1] * (l[2] + grid.dims[2] * l[3])
@inline linear_local(grid::YMajorCellGrid, l::NTuple{3, Int32}) = Int32(1) + l[1] + grid.dims[1] * (l[3] + grid.dims[3] * l[2])

"""
Local (0-based) coordinates of linear cell index `c`.
"""
@inline function local_coords(grid::CellGrid{2}, c::Int32)
    c0 = reinterpret(UInt32, c - Int32(1))
    n1 = reinterpret(UInt32, grid.dims[1])
    l2 = fast_udiv(c0, grid.inv_dims[1])
    l1 = c0 - l2 * n1
    return (reinterpret(Int32, l1), reinterpret(Int32, l2))
end

@inline function local_coords(grid::CellGrid{3}, c::Int32)
    c0 = reinterpret(UInt32, c - Int32(1))
    n1 = reinterpret(UInt32, grid.dims[1])
    n2 = reinterpret(UInt32, grid.dims[2])
    t  = fast_udiv(c0, grid.inv_dims[1])
    l1 = c0 - t * n1
    l3 = fast_udiv(t, grid.inv_dims[2])
    l2 = t - l3 * n2
    return (reinterpret(Int32, l1), reinterpret(Int32, l2), reinterpret(Int32, l3))
end

@inline function local_coords(grid::YMajorCellGrid, c::Int32)
    c0 = reinterpret(UInt32, c - Int32(1))
    n1 = reinterpret(UInt32, grid.dims[1])
    n3 = reinterpret(UInt32, grid.dims[3])
    t  = fast_udiv(c0, grid.inv_dims[1])
    l1 = c0 - t * n1
    l2 = fast_udiv(t, grid.inv_dims[2])
    l3 = t - l2 * n3
    return (reinterpret(Int32, l1), reinterpret(Int32, l2), reinterpret(Int32, l3))
end

@inline function local_coords(grid::SplitXCellGrid{2}, c::Int32)
    if c <= grid.ncells0
        c0 = reinterpret(UInt32, c - Int32(1))
        w = reinterpret(UInt32, grid.w0)
        l2 = fast_udiv(c0, grid.inv_w0)
        lx = reinterpret(Int32, c0 - l2 * w)
        l1 = grid.is_left ? lx : (lx + grid.split_lx)
        return (l1, reinterpret(Int32, l2))
    else
        c0 = reinterpret(UInt32, c - grid.ncells0 - Int32(1))
        w = reinterpret(UInt32, grid.w1)
        l2 = fast_udiv(c0, grid.inv_w1)
        lx = reinterpret(Int32, c0 - l2 * w)
        l1 = grid.is_left ? (lx + grid.split_lx) : lx
        return (l1, reinterpret(Int32, l2))
    end
end

@inline function local_coords(grid::SplitXCellGrid{3}, c::Int32)
    if c <= grid.ncells0
        c0 = reinterpret(UInt32, c - Int32(1))
        w = reinterpret(UInt32, grid.w0)
        t = fast_udiv(c0, grid.inv_w0)
        lx = reinterpret(Int32, c0 - t * w)
        l1 = grid.is_left ? lx : (lx + grid.split_lx)
    else
        c0 = reinterpret(UInt32, c - grid.ncells0 - Int32(1))
        w = reinterpret(UInt32, grid.w1)
        t = fast_udiv(c0, grid.inv_w1)
        lx = reinterpret(Int32, c0 - t * w)
        l1 = grid.is_left ? (lx + grid.split_lx) : lx
    end
    n2 = reinterpret(UInt32, grid.dims[2])
    l3 = fast_udiv(t, grid.inv_d2)
    l2 = t - l3 * n2
    return (l1, reinterpret(Int32, l2), reinterpret(Int32, l3))
end

"""
Global cell coordinates of linear cell index `c`.
"""
@inline function global_coords(grid::Union{CellGrid{D}, SplitXCellGrid{D}}, c::Int32) where {D}
    l = local_coords(grid, c)
    return ntuple(d -> l[d] + grid.origin[d], Val(D))
end
@inline function global_coords(grid::YMajorCellGrid, c::Int32)
    l = local_coords(grid, c)
    return (l[1] + grid.origin[1], l[2] + grid.origin[2], l[3] + grid.origin[3])
end

"""
One row of the neighbour stencil: `off` is the linear index offset of the
row's centre cell from the particle's own cell, `dy` and `dz` the shifts of
the row along the second and third axis in cells (`dz = 0` in 2D).
"""
struct CellRow
    off::Int32
    dy::Int32
    dz::Int32
end

"""
    cell_rows(grid)

The neighbouring rows of an interior cell (`2R+1` rows in 2D, `(2R+1)^2` in
3D). Each row holds the `2R+1` consecutive cells `(cx-R .. cx+R)`; `off`
points at the centre cell of the row. For `R = 1` a tuple (the kernels' row
loops unroll), for `R >= 2` a lazy iterator.
"""
@inline function cell_rows(grid::CellGrid{2, 1})
    n1 = grid.dims[1]
    return (CellRow(-n1, Int32(-1), Int32(0)), CellRow(Int32(0), Int32(0), Int32(0)),
            CellRow(n1, Int32(1), Int32(0)))
end

@inline function cell_rows(grid::CellGrid{3, 1})
    n1  = grid.dims[1]
    n12 = grid.dims[1] * grid.dims[2]
    return (CellRow(-n12 - n1, Int32(-1), Int32(-1)), CellRow(-n12, Int32(0), Int32(-1)),
            CellRow(-n12 + n1, Int32(1), Int32(-1)),
            CellRow(-n1, Int32(-1), Int32(0)), CellRow(Int32(0), Int32(0), Int32(0)),
            CellRow(n1, Int32(1), Int32(0)),
            CellRow(n12 - n1, Int32(-1), Int32(1)), CellRow(n12, Int32(0), Int32(1)),
            CellRow(n12 + n1, Int32(1), Int32(1)))
end

"""
Lazy rows of a grid with reach `R >= 2`: `(2R+1)^(D-1)` rows in the same
order as the tuples above (last coordinate outermost). A tuple would unroll
the pair loop body 25 times in 3D, which costs instruction cache; this
iterates with a counter and carries the linear offset forward by row/plane
strides instead of recomputing it from each row coordinate.
"""
struct CellRows{D, R}
    n1::Int32
    n12::Int32
end

Base.length(::CellRows{D, R}) where {D, R} = (2R + 1)^(D - 1)
Base.eltype(::Type{<:CellRows}) = CellRow
@inline Base.iterate(r::CellRows) = iterate(r, Int32(0))
@inline function Base.iterate(r::CellRows{D, R}, k::Int32) where {D, R}
    W = Int32(2R + 1)
    count = W^(D - 1)
    k >= count && return nothing
    dy = -Int32(R)
    dz = D == 2 ? Int32(0) : -Int32(R)
    off = dy * r.n1 + dz * r.n12
    return CellRow(off, dy, dz), (Int32(1), dy, dz, off)
end

@inline function Base.iterate(r::CellRows{D, R},
                              (k, dy, dz, off)::NTuple{4, Int32}) where {D, R}
    W = Int32(2R + 1)
    count = W^(D - 1)
    k >= count && return nothing
    if dy < Int32(R)
        dy += Int32(1)
        off += r.n1
    elseif D == 3
        dy = -Int32(R)
        dz += Int32(1)
        off += r.n12 - Int32(2R) * r.n1
    end
    return CellRow(off, dy, dz), (k + Int32(1), dy, dz, off)
end

@inline cell_rows(grid::CellGrid{D, R}) where {D, R} = CellRows{D, R}(grid.dims[1], grid.dims[1] * grid.dims[2])
@inline cell_rows(grid::YMajorCellGrid{R}) where {R} = CellRows{3, R}(grid.dims[1] * grid.dims[3], grid.dims[1])
@inline cell_rows(::SplitXCellGrid{D, R}) where {D, R} = CellRows{D, R}(Int32(0), Int32(0))

@inline function wall_row_mask_type(D::Int, R::Int)
    nrows = (2 * R + 1)^(D - 1)
    return nrows <= 8 ? UInt8 : nrows <= 16 ? UInt16 : nrows <= 32 ? UInt32 : UInt64
end

@inline wall_row_mask_supported(D::Int, R::Int) = (D == 2 || D == 3) && (2 * R + 1)^(D - 1) <= 64

"""
    wall_mask_row(grid, bit) -> CellRow

Decode the `0`-based bit index `bit` of a cell's `WallRowMask` into the
corresponding `CellRow` in the same `(dz, dy)` order as `cell_rows(grid)`.
Uses unsigned division by compile-time constant `2R + 1` to avoid `div.s32`.
"""
@inline function wall_mask_row(grid::CellGrid{2, R}, bit::Int32) where {R}
    dy = bit - Int32(R)
    return CellRow(dy * grid.dims[1], dy, Int32(0))
end

@inline function wall_mask_row(grid::CellGrid{3, R}, bit::Int32) where {R}
    W = UInt32(2R + 1)
    u = reinterpret(UInt32, bit)
    dz_u = Base.udiv_int(u, W)
    dy_u = u - dz_u * W
    dy = reinterpret(Int32, dy_u) - Int32(R)
    dz = reinterpret(Int32, dz_u) - Int32(R)
    n1 = grid.dims[1]
    n12 = n1 * grid.dims[2]
    return CellRow(dy * n1 + dz * n12, dy, dz)
end

@inline function wall_mask_row(grid::YMajorCellGrid{R}, bit::Int32) where {R}
    W = UInt32(2R + 1)
    u = reinterpret(UInt32, bit)
    dz_u = Base.udiv_int(u, W)
    dy_u = u - dz_u * W
    dy = reinterpret(Int32, dy_u) - Int32(R)
    dz = reinterpret(Int32, dz_u) - Int32(R)
    n1 = grid.dims[1]
    n13 = n1 * grid.dims[3]
    return CellRow(dy * n13 + dz * n1, dy, dz)
end

@inline function wall_mask_row(::SplitXCellGrid{2, R}, bit::Int32) where {R}
    return CellRow(Int32(0), bit - Int32(R), Int32(0))
end

@inline function wall_mask_row(::Union{LoadedBrickGrid{3, R}, SplitXCellGrid{3, R}}, bit::Int32) where {R}
    W = UInt32(2R + 1)
    u = reinterpret(UInt32, bit)
    dz_u = Base.udiv_int(u, W)
    dy_u = u - dz_u * W
    dy = reinterpret(Int32, dy_u) - Int32(R)
    dz = reinterpret(Int32, dz_u) - Int32(R)
    return CellRow(Int32(0), dy, dz)
end

"""
    row_offsets(grid)

Linear index offsets of the rows of `cell_rows(grid)` (a tuple for `R = 1`,
lazy otherwise).
"""
@inline row_offsets(grid::CellGrid{D, 1}) where {D} = map(r -> r.off, cell_rows(grid))
@inline row_offsets(grid::CellGrid) = Iterators.map(r -> r.off, cell_rows(grid))

"""
    row_range(grid, CellStart, c, off) -> (jlo, jhi)

The (1-based, inclusive) particle index range of the row of `2Rx+1` cells
centred on cell `c + off`, where `off` is one of `row_offsets(grid)` or a
`CellRow` of `cell_rows(grid)`.
"""
@inline function row_range(grid::CellGrid{D, R, Rx}, CellStart, c::Int32, off::Int32) where {D, R, Rx}
    row0 = c + off - Int32(Rx)
    @inbounds jlo = CellStart[row0] + Int32(1)
    @inbounds jhi = CellStart[row0 + Int32(2Rx + 1)]
    return jlo, jhi
end
@inline function row_range(grid::YMajorCellGrid{R, Rx}, CellStart, c::Int32, off::Int32) where {R, Rx}
    row0 = c + off - Int32(Rx)
    @inbounds jlo = CellStart[row0] + Int32(1)
    @inbounds jhi = CellStart[row0 + Int32(2Rx + 1)]
    return jlo, jhi
end

@inline row_range(grid::Union{CellGrid, YMajorCellGrid}, CellStart, c::Int32, row::CellRow) = row_range(grid, CellStart, c, row.off)

# Bitwise finiteness check that LLVM fastmath (nnan/ninf) cannot fold away.
@inline _is_finite_bits(x::Float32) = (reinterpret(UInt32, x) & UInt32(0x7f800000)) != UInt32(0x7f800000)
@inline _is_finite_bits(x::Float64) = (reinterpret(UInt64, x) & UInt64(0x7ff0000000000000)) != UInt64(0x7ff0000000000000)
@inline _is_finite_bits(x::Real) = isfinite(x)

@inline _rel_finite(rel::SVector{2, T}) where {T} = _is_finite_bits(rel[1]) & _is_finite_bits(rel[2])
@inline _rel_finite(rel::SVector{3, T}) where {T} = _is_finite_bits(rel[1]) & _is_finite_bits(rel[2]) & _is_finite_bits(rel[3])

# Register-lean hoisted 3D dz-plane + inner dy-row SphClip helpers:
# keep only (r_z², δ_dz) live across the inner dy loop instead of caching
# derived cell scales (sx, sy, sz, inv_sx) in per-thread vector registers.
@inline function sph_clip_dz_r2(rel::SVector{3, T}, rel_ok::Bool, s, H::T, δ::T, dz::Int32) where {T}
    ok = rel_ok & _is_finite_bits(δ)
    ok || return zero(T), false
    sz = axis_scale(s, 3)
    mz = T(0.5) * sz + δ + T(1e-4) * H
    min_dz = max(zero(T), abs(rel[3] - T(dz) * sz) - mz)
    return min_dz * min_dz, true
end

@inline function sph_clip_row_xbounds(::AbstractCellGrid{2, R, Rx}, rel::SVector{2, T}, rel_ok::Bool,
                                      s, H::T, H²::T, H⁻¹::T, δ::T, dy::Int32, ::T, ::Bool) where {R, Rx, T}
    rx_i = Int32(Rx)
    (rel_ok & _is_finite_bits(δ)) || return -rx_i, rx_i
    ε = T(1e-4) * H
    sx = axis_scale(s, 1)
    sy = axis_scale(s, 2)
    min_dy = max(zero(T), abs(rel[2] - T(dy) * sy) - (T(0.5) * sy + δ + ε))
    r_y² = min_dy * min_dy
    if r_y² > H²
        return Int32(1), Int32(0)
    end
    rx_span = r_y² == zero(T) ? H : sqrt(max(zero(T), H² - r_y²))
    rx_max = rx_span + T(0.5) * sx + δ + ε
    inv_sx = T(Rx) * H⁻¹
    rx_f = T(Rx)
    lo_f = clamp((rel[1] - rx_max) * inv_sx, -rx_f, rx_f + one(T))
    hi_f = clamp((rel[1] + rx_max) * inv_sx, -rx_f - one(T), rx_f)
    (_is_finite_bits(lo_f) & _is_finite_bits(hi_f)) || return -rx_i, rx_i
    dx_lo = clamp(unsafe_trunc(Int32, ceil(lo_f)), -rx_i, rx_i + Int32(1))
    dx_hi = clamp(unsafe_trunc(Int32, floor(hi_f)), -rx_i - Int32(1), rx_i)
    return dx_lo, dx_hi
end

@inline function sph_clip_row_xbounds(::AbstractCellGrid{3, R, Rx}, rel::SVector{3, T}, ::Bool,
                                      s, H::T, H²::T, H⁻¹::T, δ::T, dy::Int32, r_z²::T, ok::Bool) where {R, Rx, T}
    rx_i = Int32(Rx)
    ok || return -rx_i, rx_i
    ε = T(1e-4) * H
    sx = axis_scale(s, 1)
    sy = axis_scale(s, 2)
    min_dy = max(zero(T), abs(rel[2] - T(dy) * sy) - (T(0.5) * sy + δ + ε))
    r_yz² = muladd(min_dy, min_dy, r_z²)
    if r_yz² > H²
        return Int32(1), Int32(0)
    end
    rx_span = r_yz² == zero(T) ? H : sqrt(max(zero(T), H² - r_yz²))
    rx_max = rx_span + T(0.5) * sx + δ + ε
    inv_sx = T(Rx) * H⁻¹
    rx_f = T(Rx)
    lo_f = clamp((rel[1] - rx_max) * inv_sx, -rx_f, rx_f + one(T))
    hi_f = clamp((rel[1] + rx_max) * inv_sx, -rx_f - one(T), rx_f)
    (_is_finite_bits(lo_f) & _is_finite_bits(hi_f)) || return -rx_i, rx_i
    dx_lo = clamp(unsafe_trunc(Int32, ceil(lo_f)), -rx_i, rx_i + Int32(1))
    dx_hi = clamp(unsafe_trunc(Int32, floor(hi_f)), -rx_i - Int32(1), rx_i)
    return dx_lo, dx_hi
end

"""
    spherical_row_xbounds(grid, row, rel, s, H, H², H⁻¹, δ) -> (dx_lo, dx_hi)

Tighten the x-subcell offset range `[-Rx, Rx]` of stencil row `row` for a target
particle with cell-relative position `rel`, using the live conservative particle
cell-overflow bound `δ = max_k max_d max(0, |rel_{k,d}| - s_d / 2)`.
Returns `dx_lo > dx_hi` when the entire row lies outside the support sphere of
radius `H`. Every candidate particle with `‖xᵢ - xⱼ‖ <= H` is guaranteed to lie
in `dx_lo:dx_hi`. Non-finite inputs fall back to the full `[-Rx, Rx]` range so
`clipped_row_range` can never index `CellStart` out of bounds.
"""
@inline function spherical_row_xbounds(grid::AbstractCellGrid{2, R, Rx}, row::CellRow,
                                       rel::SVector{2, T}, s, H::T, H²::T, H⁻¹::T, δ::T) where {R, Rx, T}
    rx_i = Int32(Rx)
    (_is_finite_bits(rel[1]) & _is_finite_bits(rel[2]) & _is_finite_bits(δ)) || return -rx_i, rx_i
    ε = T(1e-4) * H
    sx = axis_scale(s, 1)
    sy = axis_scale(s, 2)
    my = T(0.5) * sy + δ + ε
    uy = abs(rel[2] - T(row.dy) * sy)
    min_dy = max(zero(T), uy - my)
    r_y² = min_dy * min_dy
    if r_y² > H²
        return Int32(1), Int32(0)
    end
    rx_span = r_y² == zero(T) ? H : sqrt(max(zero(T), H² - r_y²))
    rx_max = rx_span + T(0.5) * sx + δ + ε
    inv_sx = T(Rx) * H⁻¹
    rx_f = T(Rx)
    lo_f = clamp((rel[1] - rx_max) * inv_sx, -rx_f, rx_f + one(T))
    hi_f = clamp((rel[1] + rx_max) * inv_sx, -rx_f - one(T), rx_f)
    (_is_finite_bits(lo_f) & _is_finite_bits(hi_f)) || return -rx_i, rx_i
    dx_lo = clamp(unsafe_trunc(Int32, ceil(lo_f)), -rx_i, rx_i + Int32(1))
    dx_hi = clamp(unsafe_trunc(Int32, floor(hi_f)), -rx_i - Int32(1), rx_i)
    return dx_lo, dx_hi
end

@inline function spherical_row_xbounds(grid::AbstractCellGrid{3, R, Rx}, row::CellRow,
                                       rel::SVector{3, T}, s, H::T, H²::T, H⁻¹::T, δ::T) where {R, Rx, T}
    rx_i = Int32(Rx)
    (_is_finite_bits(rel[1]) & _is_finite_bits(rel[2]) & _is_finite_bits(rel[3]) & _is_finite_bits(δ)) || return -rx_i, rx_i
    ε = T(1e-4) * H
    sx = axis_scale(s, 1)
    sy = axis_scale(s, 2)
    sz = axis_scale(s, 3)
    my = T(0.5) * sy + δ + ε
    mz = T(0.5) * sz + δ + ε
    uy = abs(rel[2] - T(row.dy) * sy)
    uz = abs(rel[3] - T(row.dz) * sz)
    min_dy = max(zero(T), uy - my)
    min_dz = max(zero(T), uz - mz)
    r_yz² = muladd(min_dy, min_dy, min_dz * min_dz)
    if r_yz² > H²
        return Int32(1), Int32(0)
    end
    rx_span = r_yz² == zero(T) ? H : sqrt(max(zero(T), H² - r_yz²))
    rx_max = rx_span + T(0.5) * sx + δ + ε
    inv_sx = T(Rx) * H⁻¹
    rx_f = T(Rx)
    lo_f = clamp((rel[1] - rx_max) * inv_sx, -rx_f, rx_f + one(T))
    hi_f = clamp((rel[1] + rx_max) * inv_sx, -rx_f - one(T), rx_f)
    (_is_finite_bits(lo_f) & _is_finite_bits(hi_f)) || return -rx_i, rx_i
    dx_lo = clamp(unsafe_trunc(Int32, ceil(lo_f)), -rx_i, rx_i + Int32(1))
    dx_hi = clamp(unsafe_trunc(Int32, floor(hi_f)), -rx_i - Int32(1), rx_i)
    return dx_lo, dx_hi
end

@inline function clipped_row_range(CellStart, rowcell::Int32, dx_lo::Int32, dx_hi::Int32)
    dx_lo > dx_hi && return Int32(1), Int32(0)
    @inbounds jlo = CellStart[rowcell + dx_lo] + Int32(1)
    @inbounds jhi = CellStart[rowcell + dx_hi + Int32(1)]
    return jlo, jhi
end

# Non-negative IEEE-754 floats preserve order under UInt32 bit reinterpretation.
# Float64 rounds upward to the next Float32 so the bound stays strictly conservative.
# Check finiteness bitwise first so LLVM fastmath cannot fold NaN/Inf away.
@inline function overflow_bits(x::Float32)
    _is_finite_bits(x) || return reinterpret(UInt32, Inf32)
    return x <= 0.0f0 ? UInt32(0) : reinterpret(UInt32, x)
end
@inline function overflow_bits(x::Float64)
    _is_finite_bits(x) || return reinterpret(UInt32, Inf32)
    x <= 0.0 && return UInt32(0)
    f = Float32(x)
    return reinterpret(UInt32, Float64(f) < x ? nextfloat(f) : f)
end

# `cell_overflow` layout:
#   slot 1: global monotonic max overflow for accepted positions (and unfused predictor/motion writes)
#   slot 2: global monotonic max overflow written exclusively by fused gather+predict (`GPUFusePredictor`)
# For 3D grids with `R >= 2` (`length(ov) >= CELL_OVERFLOW_SLAB_LEN`):
#   slots `3 : 2 + S`       (`S = 64`): per-z-slab accepted overflow
#   slots `3 + S : 2 + 2*S`:            per-z-slab fused-predictor overflow
# Keeping accepted and fused-predictor slots disjoint avoids read/write races
# while letting calm bulk z-slabs keep tight `SphClip` bounds even when fast
# splashing droplets drift in upper z-slabs.
const CELL_OVERFLOW_SLABS = Int32(64)
const CELL_OVERFLOW_SLAB_LEN = 2 + 2 * Int(CELL_OVERFLOW_SLABS)

@inline cell_local_z(grid::CellGrid{2}, c::Int32) = Int32(0)
@inline cell_local_z(grid::SplitXCellGrid{2}, c::Int32) = Int32(0)
@inline function cell_local_z(grid::CellGrid{3}, c::Int32)
    c <= Int32(1) && return Int32(0)
    c0 = reinterpret(UInt32, c - Int32(1))
    t = fast_udiv(c0, grid.inv_dims[1])
    return reinterpret(Int32, fast_udiv(t, grid.inv_dims[2]))
end
@inline function cell_local_z(grid::Union{YMajorCellGrid, SplitXCellGrid{3}}, c::Int32)
    c <= Int32(1) && return Int32(0)
    return local_coords(grid, c)[3]
end
@inline function cell_local_z(grid::LoadedBrickGrid{3}, c::Int32)
    c <= Int32(1) && return Int32(0)
    return global_coords(grid, c)[3] - grid.meta.origin[3]
end

@inline _overflow_slab_index(lz::Int32, slot::Int32) =
    Int32(3) + (slot == Int32(2) ? CELL_OVERFLOW_SLABS : Int32(0)) + clamp(lz, Int32(0), CELL_OVERFLOW_SLABS - Int32(1))

@inline load_cell_overflow_accepted(::Nothing, ::Type{T}) where {T} = zero(T)
@inline load_cell_overflow_accepted(ov::AbstractVector{UInt32}, ::Type{T}) where {T} =
    T(reinterpret(Float32, @inbounds ov[1]))

@inline load_cell_overflow(::Nothing, ::Type{T}) where {T} = zero(T)
@inline function load_cell_overflow(ov::AbstractVector{UInt32}, ::Type{T}) where {T}
    @inbounds bits = length(ov) >= 2 ? max(ov[1], ov[2]) : ov[1]
    return T(reinterpret(Float32, bits))
end

@inline load_slab_overflow(::Nothing, lz::Int32, ::Type{T}, ::Val{AcceptedOnly} = Val(false)) where {T, AcceptedOnly} = zero(T)
@inline function load_slab_overflow(ov::AbstractVector{UInt32}, lz::Int32, ::Type{T}, ::Val{AcceptedOnly} = Val(false)) where {T, AcceptedOnly}
    if length(ov) < CELL_OVERFLOW_SLAB_LEN
        return AcceptedOnly ? load_cell_overflow_accepted(ov, T) : load_cell_overflow(ov, T)
    end
    s = clamp(lz, Int32(0), CELL_OVERFLOW_SLABS - Int32(1))
    @inbounds begin
        b1 = ov[Int32(3) + s]
        bits = AcceptedOnly ? b1 : max(b1, ov[Int32(3) + CELL_OVERFLOW_SLABS + s])
    end
    return T(reinterpret(Float32, bits))
end

@inline update_slab_overflow!(::Nothing, ov, lz::Int32, slot::Int32 = Int32(1)) = nothing
@inline function update_slab_overflow!(ov_dev::AbstractVector{UInt32}, ov, lz::Int32, slot::Int32 = Int32(1))
    length(ov_dev) < CELL_OVERFLOW_SLAB_LEN && return nothing
    bits = overflow_bits(ov)
    bits == UInt32(0) && return nothing
    idx = _overflow_slab_index(lz, slot)
    @inbounds ov_dev[idx] >= bits && return nothing
    CUDA.atomic_max!(pointer(ov_dev, idx), bits)
    return nothing
end

# L2-coherent read for `finish_kernel!` (including inside fused `complete_final_step!`
# where the last block previously read `ov[1]` before `threadfence()`).
@inline load_cell_overflow_coherent(::Nothing, ::Type{T}) where {T} = zero(T)
@inline load_cell_overflow_coherent(ov::AbstractVector{UInt32}, ::Type{T}) where {T} =
    load_cell_overflow(ov, T)
@inline function load_cell_overflow_coherent(ov::CuDeviceArray{UInt32}, ::Type{T}) where {T}
    b1 = CUDA.atomic_or!(pointer(ov, 1), UInt32(0))
    b2 = length(ov) >= 2 ? CUDA.atomic_or!(pointer(ov, 2), UInt32(0)) : UInt32(0)
    return T(reinterpret(Float32, max(b1, b2)))
end

@inline function cell_overflow_distance(rel::SVector{D, T}, s::T) where {D, T <: Real}
    half = T(0.5) * s
    ov = zero(T)
    @inbounds for d in 1:D
        ov = max(ov, abs(rel[d]) - half)
    end
    return ov
end

@inline function cell_overflow_distance(rel::SVector{D, T}, s::SVector{D, T}) where {D, T <: Real}
    ov = zero(T)
    @inbounds for d in 1:D
        ov = max(ov, abs(rel[d]) - T(0.5) * s[d])
    end
    return ov
end

@inline update_cell_overflow_bits!(::Nothing, bits::UInt32, slot::Int32 = Int32(1)) = nothing
@inline function update_cell_overflow_bits!(ov_dev::AbstractVector{UInt32}, bits::UInt32, slot::Int32 = Int32(1))
    bits == UInt32(0) && return nothing
    @inbounds ov_dev[slot] >= bits && return nothing
    CUDA.atomic_max!(pointer(ov_dev, slot), bits)
    return nothing
end

@inline update_cell_overflow!(::Nothing, ov, slot::Int32 = Int32(1)) = nothing
@inline update_cell_overflow!(ov_dev::AbstractVector{UInt32}, ov, slot::Int32 = Int32(1)) =
    update_cell_overflow_bits!(ov_dev, overflow_bits(ov), slot)

# Block-reduce encoded `UInt32` overflow bits across arbitrary 1D block sizes up to 1024
# (32 warps) before issuing at most one global `atomic_max!` per block.
# When `K > 1` divides 32 and only every `K`-th lane holds a nonzero value,
# the first warp reduction stops at `offset >= K`.
@inline block_update_cell_overflow!(::Nothing, ov, slot::Int32 = Int32(1), ::Val{K} = Val(1)) where {K} = nothing
@inline function block_update_cell_overflow!(ov_dev::AbstractVector{UInt32}, ov, slot::Int32 = Int32(1), ::Val{K} = Val(1)) where {K}
    bits = overflow_bits(ov)
    if blockDim().x % Int32(32) != Int32(0)
        update_cell_overflow_bits!(ov_dev, bits, slot)
        return nothing
    end
    tid = threadIdx().x - Int32(1)
    lane = tid % Int32(32) + Int32(1)
    warp = tid ÷ Int32(32) + Int32(1)
    nwarps = blockDim().x ÷ Int32(32)
    shared = CuStaticSharedArray(UInt32, 32)
    min_off = (K > 1 && K <= 32 && 32 % K == 0) ? Int32(K) : Int32(1)
    offset = Int32(16)
    while offset >= min_off
        other = CUDA.shfl_down_sync(UInt32(0xffffffff), bits, offset)
        bits = max(bits, other)
        offset ÷= Int32(2)
    end
    lane == Int32(1) && (@inbounds shared[warp] = bits)
    sync_threads()
    if warp == Int32(1)
        bits = lane <= nwarps ? (@inbounds shared[lane]) : UInt32(0)
        offset = Int32(16)
        while offset > Int32(0)
            if offset < nwarps
                other = CUDA.shfl_down_sync(UInt32(0xffffffff), bits, offset)
                bits = max(bits, other)
            end
            offset ÷= Int32(2)
        end
        lane == Int32(1) && update_cell_overflow_bits!(ov_dev, bits, slot)
    end
    return nothing
end

"""
Device-side compact subset of active (wet) wall particle or ghost-owner indices
with an exact device-side count. Used by wall-processing kernels so CUDA graphs
can launch a bucketed block count while skipping dry wall particles.
"""
struct ActiveWallSubset{V<:AbstractVector{Int32}, C<:AbstractVector{Int32}}
    indices::V
    count::C
end
Adapt.adapt_structure(to, s::ActiveWallSubset) =
    ActiveWallSubset(Adapt.adapt(to, s.indices), Adapt.adapt(to, s.count))

@inline active_wall_count(s::ActiveWallSubset) = @inbounds s.count[1]
@inline active_wall_index(s::ActiveWallSubset, idx::Integer) = @inbounds s.indices[idx]
@inline Base.getindex(s::ActiveWallSubset, idx::Integer) = @inbounds s.indices[idx]

include("GPUCellGridPosCell.jl")
include("GPUCellGridKernels.jl")
include("GPUCellGridDriver.jl")

end # module
