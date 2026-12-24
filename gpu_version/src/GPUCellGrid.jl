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
       AccRate, AccRateAccView, AccRateRateView, load_acc_rate, store_acc_rate!, store_acc!,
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
       GRID_NONFINITE, GRID_COORD_OVERFLOW, GRID_CELL_OVERFLOW, GRID_MAX_CELLS, GRID_FIXED_BOUNDS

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

#---------------------------------------------------------------
# Cell relative positions (DualSPHysics `poscell`)
#---------------------------------------------------------------

"""
    PosCell{D, T}

Position of a particle relative to the anchor of its cell list cell, in the
working precision `T`, together with the linear index of that cell. Built
from the (possibly higher precision) position by `pos_cell`; pair vectors are
formed with `pair_vector`. The anchor is `cell .* cellsize` in the global cell
coordinates, so the relative position is bounded by the cell edge plus the
displacement since the last rebuild, and rounding it to `T` costs an ulp of
the cell edge instead of an ulp of the position itself. In 3D the struct is
16 bytes, the `float4` of DualSPHysics.
"""
struct PosCell{D, T}
    rel::SVector{D, T}
    cell::Int32
end

@inline Base.zero(::Type{PosCell{D, T}}) where {D, T} = PosCell{D, T}(zero(SVector{D, T}), Int32(0))
@inline Base.zero(::PosCell{D, T}) where {D, T} = zero(PosCell{D, T})

"""
    cell_size(grid, H)

Edge of a cell of `grid` for the support radius `H` (in the precision of `H`;
exact for `R, Rx in (1, 2, 4)`): scalar `H / R` when `Rx == R`, or
`SVector{D, T}((H / Rx, H / R, ...))` when `Rx != R`. The pair vectors of
`PosCell`s are formed with this value, so it must be the same in `pos_cell`
and `pair_vector`.
"""
@inline cell_size(::AbstractCellGrid{D, R, R}, H::T) where {D, R, T} = H / T(R)
@inline cell_size(::AbstractCellGrid{D, R, Rx}, H::T) where {D, R, Rx, T} =
    SVector{D, T}(ntuple(d -> H / (d == 1 ? T(Rx) : T(R)), Val(D)))

"""
    cell_anchor(c, s, TP) -> SVector{D, TP}

Anchor point of the cell with global coordinates `c` and edge `s` (scalar or
per-axis vector/tuple), in the position precision `TP`: `c .* s` evaluated in
`TP`, exact for the cell counts of any realistic grid.
"""
@inline cell_anchor(c::NTuple{D, Int32}, s::T, ::Type{TP}) where {D, T <: Real, TP} =
    SVector{D, TP}(ntuple(d -> TP(c[d]) * TP(s), Val(D)))
@inline cell_anchor(c::NTuple{D, Int32}, s::Union{NTuple{D, T}, StaticVector{D, T}}, ::Type{TP}) where {D, T <: Real, TP} =
    SVector{D, TP}(ntuple(d -> TP(c[d]) * TP(@inbounds(s[d])), Val(D)))

"""
    pos_cell(x, c, grid, s) -> PosCell
    pos_cell(x, cg, s)      -> PosCell

Cell relative form of the position `x` for the linear cell `c` of `grid`
(the cell the particle was binned into) and cell edge `s`, or, for a point
that is not a particle (a ghost node), for the global cell coordinates `cg`
(the stored cell index is then meaningless and set to zero).
"""
@inline function pos_cell(x::SVector{D, TP}, c::Int32, grid::AbstractCellGrid{D}, s::Union{T, NTuple{D, T}, StaticVector{D, T}}) where {D, TP, T <: Real}
    return PosCell{D, T}(SVector{D, T}(x - cell_anchor(global_coords(grid, c), s, TP)), c)
end

@inline function pos_cell(x::SVector{D, TP}, cg::NTuple{D, Int32}, s::Union{T, NTuple{D, T}, StaticVector{D, T}}) where {D, TP, T <: Real}
    return PosCell{D, T}(SVector{D, T}(x - cell_anchor(cg, s, TP)), Int32(0))
end

@inline cell_shift(::Val{2}, δx::Int32, row::CellRow, ::Type{T}) where {T} = SVector{2, T}(T(δx), T(-row.dy))
@inline cell_shift(::Val{3}, δx::Int32, row::CellRow, ::Type{T}) where {T} =
    SVector{3, T}(T(δx), T(-row.dy), T(-row.dz))

"""
    pair_vector(pos, pᵢ, j, rowcell, row, s) -> xᵢ - xⱼ

Vector from particle `j` to the reference `pᵢ` (`pos[i]` for a particle),
where `j` lies in the stencil row `row` and `rowcell` is the linear index of
the cell of that row with the first coordinate of the reference. With plain
positions this is `pᵢ - pos[j]` (`rowcell`, `row` and `s` are ignored). With
`PosCell`s it is `(relᵢ - relⱼ) + s .* (cellᵢ - cellⱼ)`: the cell difference is
`(rowcell - cellⱼ, -row.dy, -row.dz)`, at most `(Rx, R, R)` per axis, so the
whole computation stays in the working precision.
"""
@inline load_vec(arr::AbstractVector, j::Integer) = @inbounds arr[j]
@inline function load_vec(arr::CuDeviceArray{SVector{2, Float32}, N, AS}, j::Integer) where {N, AS}
    V = NTuple{2, VecElement{UInt32}}
    v = unsafe_load(reinterpret(Core.LLVMPtr{V, AS}, pointer(arr)), j, Val(8))
    return SVector{2, Float32}(reinterpret(Float32, v[1].value), reinterpret(Float32, v[2].value))
end
@inline function load_vec(arr::CuDeviceArray{SVector{2, Float64}, N, AS}, j::Integer) where {N, AS}
    V = NTuple{2, VecElement{UInt64}}
    v = unsafe_load(reinterpret(Core.LLVMPtr{V, AS}, pointer(arr)), j, Val(16))
    return SVector{2, Float64}(reinterpret(Float64, v[1].value), reinterpret(Float64, v[2].value))
end

@inline function store_vec!(arr::AbstractVector, i::Integer, val)
    @inbounds arr[i] = val
    return nothing
end
@inline function store_vec!(arr::CuDeviceArray{SVector{2, Float32}, N, AS}, i::Integer, val::SVector{2, Float32}) where {N, AS}
    V = NTuple{2, VecElement{UInt32}}
    packed = (VecElement(reinterpret(UInt32, val[1])), VecElement(reinterpret(UInt32, val[2])))
    unsafe_store!(reinterpret(Core.LLVMPtr{V, AS}, pointer(arr)), packed, i, Val(8))
    return nothing
end
@inline function store_vec!(arr::CuDeviceArray{SVector{2, Float64}, N, AS}, i::Integer, val::SVector{2, Float64}) where {N, AS}
    V = NTuple{2, VecElement{UInt64}}
    packed = (VecElement(reinterpret(UInt64, val[1])), VecElement(reinterpret(UInt64, val[2])))
    unsafe_store!(reinterpret(Core.LLVMPtr{V, AS}, pointer(arr)), packed, i, Val(16))
    return nothing
end

@inline function pair_vector(Position::AbstractVector{<:SVector}, xᵢ::SVector, j::Int32, rowcell::Int32,
                             row::CellRow, s)
    return xᵢ - load_vec(Position, j)
end

@inline load_pos_cell(PosCells::AbstractVector{<:PosCell}, j::Integer) = @inbounds PosCells[j]

# `PosCell{3, Float32}` is 16 bytes, but Julia's composite struct alignment is 4 bytes.
# Explicit 16-byte aligned `v4.b32` device loads emit a single `LDG.E.128` transaction.
@inline function load_pos_cell(PosCells::CuDeviceArray{PosCell{3, Float32}, N, AS}, j::Integer) where {N, AS}
    V = NTuple{4, VecElement{UInt32}}
    v = unsafe_load(reinterpret(Core.LLVMPtr{V, AS}, pointer(PosCells)), j, Val(16))
    return PosCell{3, Float32}(
        SVector{3, Float32}(
            reinterpret(Float32, v[1].value),
            reinterpret(Float32, v[2].value),
            reinterpret(Float32, v[3].value),
        ),
        reinterpret(Int32, v[4].value),
    )
end

"""
    Pos4{D, T}

16-byte aligned packed position for 3D `Float32` simulations (`(x, y, z, 0)`).
Stores a 3D coordinate in a 16-byte slot so neighbor gathers, cell-list
reorders, and elementwise integration kernels issue single 128-bit
`LDG.E.128` / `STG.E.128` transactions (`v4.b32`) without straddling cache-line
boundaries, while `Pos4PosView` exposes a zero-allocation `AbstractVector{SVector{3, Float32}}`.
"""
struct Pos4{D, T}
    pos::SVector{D, T}
    pad::T
end
Pos4(pos::SVector{D, T}) where {D, T} = Pos4{D, T}(pos, zero(T))

struct Pos4PosView{D, T, A <: AbstractVector{Pos4{D, T}}} <: AbstractVector{SVector{D, T}}
    data::A
end

Adapt.adapt_structure(to, v::Pos4PosView{D, T}) where {D, T} = Pos4PosView(Adapt.adapt(to, v.data))

Base.parent(v::Pos4PosView) = v.data
Base.size(v::Pos4PosView) = size(v.data)
Base.IndexStyle(::Type{<:Pos4PosView}) = IndexLinear()
Base.pointer(v::Pos4PosView) = pointer(v.data)
Base.similar(v::Pos4PosView{D, T, <:CuArray}, ::Type{E}, dims::Dims) where {D, T, E} = CuArray{E}(undef, dims)

@inline load_pos4(arr::AbstractVector{Pos4{D, T}}, j::Integer) where {D, T} = (@inbounds arr[j]).pos
@inline function load_pos4(arr::CuDeviceArray{Pos4{3, Float32}, N, AS}, j::Integer) where {N, AS}
    V = NTuple{4, VecElement{UInt32}}
    v = unsafe_load(reinterpret(Core.LLVMPtr{V, AS}, pointer(arr)), j, Val(16))
    return SVector{3, Float32}(
        reinterpret(Float32, v[1].value),
        reinterpret(Float32, v[2].value),
        reinterpret(Float32, v[3].value),
    )
end

@inline function store_pos4!(arr::AbstractVector{Pos4{D, T}}, i::Integer, val) where {D, T}
    @inbounds arr[i] = Pos4{D, T}(SVector{D, T}(val), zero(T))
    return nothing
end
@inline function store_pos4!(arr::CuDeviceArray{Pos4{3, Float32}, N, AS}, i::Integer,
                             val::SVector{3, Float32}) where {N, AS}
    V = NTuple{4, VecElement{UInt32}}
    packed = (VecElement(reinterpret(UInt32, val[1])),
              VecElement(reinterpret(UInt32, val[2])),
              VecElement(reinterpret(UInt32, val[3])),
              VecElement(UInt32(0)))
    unsafe_store!(reinterpret(Core.LLVMPtr{V, AS}, pointer(arr)), packed, i, Val(16))
    return nothing
end

@inline load_vec(arr::Pos4PosView{3, Float32, CuDeviceArray{Pos4{3, Float32}, N, AS}}, j::Integer) where {N, AS} =
    load_pos4(arr.data, j)
@inline store_vec!(arr::Pos4PosView{3, Float32, CuDeviceArray{Pos4{3, Float32}, N, AS}}, i::Integer,
                   val::SVector{3, Float32}) where {N, AS} =
    store_pos4!(arr.data, i, val)

Base.@propagate_inbounds @inline function Base.getindex(v::Pos4PosView{3, Float32, <:CuDeviceArray{Pos4{3, Float32}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    return load_pos4(v.data, i)
end
Base.@propagate_inbounds @inline function Base.setindex!(v::Pos4PosView{3, Float32, <:CuDeviceArray{Pos4{3, Float32}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    store_pos4!(v.data, i, SVector{3, Float32}(val))
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::Pos4PosView{D, T}, i::Int) where {D, T}
    @boundscheck checkbounds(v.data, i)
    return @inbounds v.data[i].pos
end
Base.@propagate_inbounds @inline function Base.setindex!(v::Pos4PosView{D, T}, val, i::Int) where {D, T}
    @boundscheck checkbounds(v.data, i)
    @inbounds v.data[i] = Pos4{D, T}(SVector{D, T}(val), zero(T))
    return v
end

const CuPos4PosView{D, T} = Pos4PosView{D, T, <:CuVector}

function Base.Array(v::CuPos4PosView{D, T}) where {D, T}
    h = Array(v.data)
    out = Vector{SVector{D, T}}(undef, length(h))
    @inbounds for i in eachindex(h)
        out[i] = h[i].pos
    end
    return out
end
Base.collect(v::CuPos4PosView) = Array(v)

function Base.fill!(v::CuPos4PosView{D, T}, val) where {D, T}
    fill!(v.data, Pos4{D, T}(SVector{D, T}(val), zero(T)))
    return v
end
function Base.copy(v::CuPos4PosView{D, T}) where {D, T}
    out = CuVector{SVector{D, T}}(undef, length(v))
    copyto!(out, v)
    return out
end
function _host_copy_from_pos4_view!(dst::AbstractVector, src::CuPos4PosView)
    h = Array(src.data)
    length(dst) >= length(h) || throw(BoundsError(dst, length(h)))
    @inbounds for i in eachindex(h)
        dst[i] = h[i].pos
    end
    return dst
end
function _host_copy_to_pos4_view!(dst::CuPos4PosView{D, T}, src::AbstractVector) where {D, T}
    length(dst) >= length(src) || throw(BoundsError(dst, length(src)))
    isempty(src) && return dst
    buf = Vector{Pos4{D, T}}(undef, length(src))
    @inbounds for i in eachindex(src)
        buf[i] = Pos4{D, T}(SVector{D, T}(src[i]), zero(T))
    end
    copyto!(view(dst.data, 1:length(src)), buf)
    return dst
end
Base.copyto!(dst::CuVector, src::CuPos4PosView) = _device_copy_view!(dst, src)
Base.copyto!(dst::CuPos4PosView, src::CuVector) = _device_copy_view!(dst, src)
Base.copyto!(dst::CuPos4PosView, src::CuPos4PosView) = (copyto!(dst.data, src.data); dst)
Base.copyto!(dst::Vector, src::CuPos4PosView) = _host_copy_from_pos4_view!(dst, src)
Base.copyto!(dst::AbstractVector, src::CuPos4PosView) = _host_copy_from_pos4_view!(dst, src)
Base.copyto!(dst::CuPos4PosView, src::Vector) = _host_copy_to_pos4_view!(dst, src)
Base.copyto!(dst::CuPos4PosView, src::AbstractVector) = _host_copy_to_pos4_view!(dst, src)
Base.Broadcast.BroadcastStyle(::Type{Pos4PosView{D, T, A}}) where {D, T, A} = Base.Broadcast.BroadcastStyle(A)
function Base.copyto!(dst::CuPos4PosView, bc::Base.Broadcast.Broadcasted{Nothing})
    axes(dst) == axes(bc) || Base.Broadcast.throwdm(axes(dst), axes(bc))
    n = length(dst)
    n == 0 && return dst
    bc′ = Base.Broadcast.preprocess(dst, bc)
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _broadcast_vel_rho_view_kernel!(dst, bc′, Int32(n))
    return dst
end
function Base.copyto!(dst::CuPos4PosView, bc::Base.Broadcast.Broadcasted)
    return copyto!(dst, convert(Base.Broadcast.Broadcasted{Nothing}, bc))
end

"""
    PosCellIDView(data)

Zero-allocation `AbstractVector{Int32}` view of the `.cell` field of a
`PosCell{D, T}` array. Lets `GPUParticles.CellID` share storage with
`GPUSupportArrays.PosCells` in `GPUDoublePosition` WCSPH/ICSPH runs without
allocating a separate `CuVector{Int32}` cell-index buffer.
"""
struct PosCellIDView{D, T, A <: AbstractVector{PosCell{D, T}}} <: AbstractVector{Int32}
    data::A
end

Adapt.adapt_structure(to, v::PosCellIDView{D, T}) where {D, T} = PosCellIDView(Adapt.adapt(to, v.data))

Base.parent(v::PosCellIDView) = v.data
Base.size(v::PosCellIDView) = size(v.data)
Base.IndexStyle(::Type{<:PosCellIDView}) = IndexLinear()
Base.similar(v::PosCellIDView{D, T, <:CuArray}, ::Type{E}, dims::Dims) where {D, T, E} = CuArray{E}(undef, dims)

Base.@propagate_inbounds @inline function Base.getindex(v::PosCellIDView, i::Int)
    return v.data[i].cell
end

Base.@propagate_inbounds @inline function Base.setindex!(v::PosCellIDView{D, T}, val, i::Int) where {D, T}
    v.data[i] = PosCell{D, T}(v.data[i].rel, Int32(val))
    return v
end

const CuPosCellIDView{D, T} = PosCellIDView{D, T, <:CuVector}

function Base.Array(v::CuPosCellIDView)
    h = Array(v.data)
    out = Vector{Int32}(undef, length(h))
    @inbounds for i in eachindex(h)
        out[i] = h[i].cell
    end
    return out
end

Base.collect(v::CuPosCellIDView) = Array(v)

function _fill_poscell_id_view_kernel!(dst, val::Int32, n::Int32)
    i = thread_index()
    i <= n && (@inbounds dst[i] = val)
    return nothing
end

function Base.fill!(v::CuPosCellIDView, val)
    n = length(v)
    n == 0 && return v
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _fill_poscell_id_view_kernel!(v, Int32(val), Int32(n))
    return v
end

function Base.copy(v::CuPosCellIDView)
    out = CuVector{Int32}(undef, length(v))
    copyto!(out, v)
    return out
end

function _host_copy_from_poscell_id_view!(dst::AbstractVector, src::CuPosCellIDView)
    h = Array(src.data)
    length(dst) >= length(h) || throw(BoundsError(dst, length(h)))
    @inbounds for i in eachindex(h)
        dst[i] = h[i].cell
    end
    return dst
end

function _host_copy_to_poscell_id_view!(dst::CuPosCellIDView, src::AbstractVector)
    length(dst) == length(src) || throw(DimensionMismatch("destination length $(length(dst)) does not match source length $(length(src))"))
    src_dev = CuArray(Int32.(src))
    _device_copy_view!(dst, src_dev)
    return dst
end

Base.copyto!(dst::CuVector, src::CuPosCellIDView) = _device_copy_view!(dst, src)
Base.copyto!(dst::CuPosCellIDView, src::CuVector) = _device_copy_view!(dst, src)
Base.copyto!(dst::CuPosCellIDView, src::CuPosCellIDView) = _device_copy_view!(dst, src)
Base.copyto!(dst::Vector, src::CuPosCellIDView) = _host_copy_from_poscell_id_view!(dst, src)
Base.copyto!(dst::AbstractVector, src::CuPosCellIDView) = _host_copy_from_poscell_id_view!(dst, src)
Base.copyto!(dst::CuPosCellIDView, src::Vector) = _host_copy_to_poscell_id_view!(dst, src)
Base.copyto!(dst::CuPosCellIDView, src::AbstractVector) = _host_copy_to_poscell_id_view!(dst, src)
Base.Broadcast.BroadcastStyle(::Type{PosCellIDView{D, T, A}}) where {D, T, A} = Base.Broadcast.BroadcastStyle(A)
function Base.copyto!(dst::CuPosCellIDView, bc::Base.Broadcast.Broadcasted{Nothing})
    n = length(dst)
    n == 0 && return dst
    bc′ = Base.Broadcast.preprocess(dst, bc)
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _broadcast_vel_rho_view_kernel!(dst, bc′, Int32(n))
    return dst
end
function Base.copyto!(dst::CuPosCellIDView, bc::Base.Broadcast.Broadcasted)
    return copyto!(dst, convert(Base.Broadcast.Broadcasted{Nothing}, bc))
end

abstract type AbstractVelRho{D, T} end

"""
    VelRho{D, T}

Packed `(velocity, density)` pair for an evaluated particle state. In 3D
`Float32` the struct is 16 bytes, allowing a single 128-bit `LDG.E.128` /
`STG.E.128` transaction (`v4.b32`) per particle instead of separate 12-byte
velocity and 4-byte density accesses across two arrays.
"""
struct VelRho{D, T} <: AbstractVelRho{D, T}
    vel::SVector{D, T}
    rho::T
end

"""
    VelRhoP{D, T}

Packed `(velocity, density, pressure)` triple for a 2D evaluated particle state.
In 2D `Float32` the struct is 16 bytes `(vx, vy, ρ, P)` with zero padding waste,
allowing a single 128-bit `LDG.E.128` / `STG.E.128` transaction per particle so
neighbor gathers load `(vⱼ, ρⱼ, Pⱼ)` in one instruction without recomputing
`EquationOfStateGamma7` inside the pair loop.
"""
struct VelRhoP{D, T} <: AbstractVelRho{D, T}
    vel::SVector{D, T}
    rho::T
    p::T
end
VelRhoP{D, T}(vel::SVector{D, T}, rho::T) where {D, T} = VelRhoP{D, T}(vel, rho, zero(T))

@inline load_vel_rho(vr::AbstractVector{<:AbstractVelRho{D, T}}, j::Integer) where {D, T} = @inbounds vr[j]
@inline function load_vel_rho(vr::CuDeviceArray{VelRho{3, Float32}, N, AS}, j::Integer) where {N, AS}
    V = NTuple{4, VecElement{UInt32}}
    v = unsafe_load(reinterpret(Core.LLVMPtr{V, AS}, pointer(vr)), j, Val(16))
    return VelRho{3, Float32}(
        SVector{3, Float32}(
            reinterpret(Float32, v[1].value),
            reinterpret(Float32, v[2].value),
            reinterpret(Float32, v[3].value),
        ),
        reinterpret(Float32, v[4].value),
    )
end
@inline function load_vel_rho(vr::CuDeviceArray{VelRhoP{2, Float32}, N, AS}, j::Integer) where {N, AS}
    V = NTuple{4, VecElement{UInt32}}
    v = unsafe_load(reinterpret(Core.LLVMPtr{V, AS}, pointer(vr)), j, Val(16))
    return VelRhoP{2, Float32}(
        SVector{2, Float32}(
            reinterpret(Float32, v[1].value),
            reinterpret(Float32, v[2].value),
        ),
        reinterpret(Float32, v[3].value),
        reinterpret(Float32, v[4].value),
    )
end

@inline store_vel_rho!(::Nothing, i, v, ρ) = nothing
@inline function store_vel_rho!(vr::AbstractVector{VelRho{D, T}}, i::Integer, v, ρ) where {D, T}
    @inbounds vr[i] = VelRho{D, T}(SVector{D, T}(v), T(ρ))
    return nothing
end
@inline function store_vel_rho!(vr::AbstractVector{VelRhoP{D, T}}, i::Integer, v, ρ) where {D, T}
    @inbounds vr[i] = VelRhoP{D, T}(SVector{D, T}(v), T(ρ), vr[i].p)
    return nothing
end
@inline function store_vel_rho!(vr::CuDeviceArray{VelRho{3, Float32}, N, AS}, i::Integer,
                                v::SVector{3, Float32}, ρ::Float32) where {N, AS}
    V = NTuple{4, VecElement{UInt32}}
    packed = (VecElement(reinterpret(UInt32, v[1])),
              VecElement(reinterpret(UInt32, v[2])),
              VecElement(reinterpret(UInt32, v[3])),
              VecElement(reinterpret(UInt32, ρ)))
    unsafe_store!(reinterpret(Core.LLVMPtr{V, AS}, pointer(vr)), packed, i, Val(16))
    return nothing
end
@inline function store_vel_rho!(vr::CuDeviceArray{VelRhoP{2, Float32}, N, AS}, i::Integer,
                                v::SVector{2, Float32}, ρ::Float32) where {N, AS}
    old = load_vel_rho(vr, i)
    store_vel_rho_p!(vr, i, v, ρ, old.p)
    return nothing
end

@inline store_vel_rho_p!(::Nothing, i, v, ρ, p) = nothing
@inline store_vel_rho_p!(vr::AbstractVector{VelRho{D, T}}, i::Integer, v, ρ, p) where {D, T} =
    store_vel_rho!(vr, i, v, ρ)
@inline function store_vel_rho_p!(vr::AbstractVector{VelRhoP{D, T}}, i::Integer, v, ρ, p) where {D, T}
    @inbounds vr[i] = VelRhoP{D, T}(SVector{D, T}(v), T(ρ), T(p))
    return nothing
end
@inline function store_vel_rho_p!(vr::CuDeviceArray{VelRhoP{2, Float32}, N, AS}, i::Integer,
                                  v::SVector{2, Float32}, ρ::Float32, p::Float32) where {N, AS}
    V = NTuple{4, VecElement{UInt32}}
    packed = (VecElement(reinterpret(UInt32, v[1])),
              VecElement(reinterpret(UInt32, v[2])),
              VecElement(reinterpret(UInt32, ρ)),
              VecElement(reinterpret(UInt32, p)))
    unsafe_store!(reinterpret(Core.LLVMPtr{V, AS}, pointer(vr)), packed, i, Val(16))
    return nothing
end

"""
    AccRate{D, T}

Packed `(acceleration, dρdt)` pair for a particle's interaction derivatives.
In 3D `Float32` the struct is 16 bytes, allowing a single 128-bit `LDG.E.128` /
`STG.E.128` transaction (`v4.b32`) per particle instead of separate 12-byte
acceleration and 4-byte density-rate accesses across two arrays.
"""
struct AccRate{D, T}
    acc::SVector{D, T}
    rate::T
end

@inline Base.zero(::Type{AccRate{D, T}}) where {D, T} = AccRate{D, T}(zero(SVector{D, T}), zero(T))
@inline Base.zero(::AccRate{D, T}) where {D, T} = zero(AccRate{D, T})

struct AccRateAccView{D, T, A <: AbstractVector{AccRate{D, T}}} <: AbstractVector{SVector{D, T}}
    data::A
end

struct AccRateRateView{D, T, A <: AbstractVector{AccRate{D, T}}} <: AbstractVector{T}
    data::A
end

Adapt.adapt_structure(to, v::AccRateAccView{D, T}) where {D, T} = AccRateAccView(Adapt.adapt(to, v.data))
Adapt.adapt_structure(to, v::AccRateRateView{D, T}) where {D, T} = AccRateRateView(Adapt.adapt(to, v.data))

Base.parent(v::AccRateAccView) = v.data
Base.parent(v::AccRateRateView) = v.data
Base.size(v::AccRateAccView) = size(v.data)
Base.size(v::AccRateRateView) = size(v.data)
Base.IndexStyle(::Type{<:AccRateAccView}) = IndexLinear()
Base.IndexStyle(::Type{<:AccRateRateView}) = IndexLinear()

Base.similar(v::AccRateAccView{D, T, <:CuArray}, ::Type{E}, dims::Dims) where {D, T, E} = CuArray{E}(undef, dims)
Base.similar(v::AccRateRateView{D, T, <:CuArray}, ::Type{E}, dims::Dims) where {D, T, E} = CuArray{E}(undef, dims)

Base.@propagate_inbounds @inline function Base.getindex(v::AccRateAccView{3, Float32, <:CuDeviceArray{AccRate{3, Float32}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{Float32, AS}, pointer(v.data, i))
    return SVector{3, Float32}(unsafe_load(ptr, 1, Val(4)), unsafe_load(ptr, 2, Val(4)), unsafe_load(ptr, 3, Val(4)))
end
Base.@propagate_inbounds @inline function Base.setindex!(v::AccRateAccView{3, Float32, <:CuDeviceArray{AccRate{3, Float32}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    sv = SVector{3, Float32}(val)
    ptr = reinterpret(Core.LLVMPtr{Float32, AS}, pointer(v.data, i))
    unsafe_store!(ptr, sv[1], 1, Val(4))
    unsafe_store!(ptr, sv[2], 2, Val(4))
    unsafe_store!(ptr, sv[3], 3, Val(4))
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::AccRateRateView{3, Float32, <:CuDeviceArray{AccRate{3, Float32}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{Float32, AS}, pointer(v.data, i))
    return unsafe_load(ptr, 4, Val(4))
end
Base.@propagate_inbounds @inline function Base.setindex!(v::AccRateRateView{3, Float32, <:CuDeviceArray{AccRate{3, Float32}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{Float32, AS}, pointer(v.data, i))
    unsafe_store!(ptr, Float32(val), 4, Val(4))
    return v
end

Base.@propagate_inbounds @inline function Base.getindex(v::AccRateAccView{D, T}, i::Int) where {D, T}
    @boundscheck checkbounds(v.data, i)
    return @inbounds v.data[i].acc
end
Base.@propagate_inbounds @inline function Base.setindex!(v::AccRateAccView{D, T}, val, i::Int) where {D, T}
    @boundscheck checkbounds(v.data, i)
    @inbounds v.data[i] = AccRate{D, T}(SVector{D, T}(val), v.data[i].rate)
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::AccRateRateView{D, T}, i::Int) where {D, T}
    @boundscheck checkbounds(v.data, i)
    return @inbounds v.data[i].rate
end
Base.@propagate_inbounds @inline function Base.setindex!(v::AccRateRateView{D, T}, val, i::Int) where {D, T}
    @boundscheck checkbounds(v.data, i)
    @inbounds v.data[i] = AccRate{D, T}(v.data[i].acc, T(val))
    return v
end

const CuAccRateAccView{D, T} = AccRateAccView{D, T, <:CuVector}
const CuAccRateRateView{D, T} = AccRateRateView{D, T, <:CuVector}

function Base.Array(v::CuAccRateAccView{D, T}) where {D, T}
    h = Array(v.data)
    out = Vector{SVector{D, T}}(undef, length(h))
    @inbounds for i in eachindex(h)
        out[i] = h[i].acc
    end
    return out
end
function Base.Array(v::CuAccRateRateView{D, T}) where {D, T}
    h = Array(v.data)
    out = Vector{T}(undef, length(h))
    @inbounds for i in eachindex(h)
        out[i] = h[i].rate
    end
    return out
end
Base.collect(v::CuAccRateAccView) = Array(v)
Base.collect(v::CuAccRateRateView) = Array(v)

function Base.fill!(v::CuAccRateAccView{D, T}, val) where {D, T}
    n = length(v)
    n == 0 && return v
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _fill_vel_rho_view_kernel!(v, SVector{D, T}(val), Int32(n))
    return v
end
function Base.fill!(v::CuAccRateRateView{D, T}, val) where {D, T}
    n = length(v)
    n == 0 && return v
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _fill_vel_rho_view_kernel!(v, T(val), Int32(n))
    return v
end
function Base.fill!(v::SubArray{SVector{D, T}, 1, <:CuAccRateAccView{D, T}}, val) where {D, T}
    n = length(v)
    n == 0 && return v
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _fill_vel_rho_view_kernel!(v, SVector{D, T}(val), Int32(n))
    return v
end
function Base.fill!(v::SubArray{T, 1, <:CuAccRateRateView{D, T}}, val) where {D, T}
    n = length(v)
    n == 0 && return v
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _fill_vel_rho_view_kernel!(v, T(val), Int32(n))
    return v
end
function Base.copyto!(dst::Vector{SVector{D, T}}, src::CuAccRateAccView{D, T}) where {D, T}
    length(dst) == length(src) || throw(DimensionMismatch("destination and source lengths differ"))
    h = Array(src.data)
    @inbounds for i in eachindex(h)
        dst[i] = h[i].acc
    end
    return dst
end
function Base.copyto!(dst::Vector{T}, src::CuAccRateRateView{D, T}) where {D, T}
    length(dst) == length(src) || throw(DimensionMismatch("destination and source lengths differ"))
    h = Array(src.data)
    @inbounds for i in eachindex(h)
        dst[i] = h[i].rate
    end
    return dst
end
function Base.copyto!(dst::CuAccRateAccView{D, T}, src::AbstractVector) where {D, T}
    length(dst) == length(src) || throw(DimensionMismatch("destination and source lengths differ"))
    n = length(dst)
    n == 0 && return dst
    src_dev = src isa Union{CuArray, CuVelRhoVelView, CuAccRateAccView} ? src : CuArray(src)
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _copy_vel_rho_view_kernel!(dst, src_dev, Int32(n))
    return dst
end
function Base.copyto!(dst::CuAccRateRateView{D, T}, src::AbstractVector) where {D, T}
    length(dst) == length(src) || throw(DimensionMismatch("destination and source lengths differ"))
    n = length(dst)
    n == 0 && return dst
    src_dev = src isa Union{CuArray, CuVelRhoRhoView, CuAccRateRateView} ? src : CuArray(src)
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _copy_vel_rho_view_kernel!(dst, src_dev, Int32(n))
    return dst
end

@inline function load_acc_rate(Acceleration, dρdtI, i::Integer)
    return @inbounds (load_vec(Acceleration, i), dρdtI[i])
end
@inline function load_acc_rate(Acceleration::AccRateAccView{3, Float32, CuDeviceArray{AccRate{3, Float32}, N, AS}},
                               dρdtI::AccRateRateView{3, Float32, CuDeviceArray{AccRate{3, Float32}, N, AS}},
                               i::Integer) where {N, AS}
    if pointer(Acceleration.data) == pointer(dρdtI.data)
        V = NTuple{4, VecElement{UInt32}}
        v = unsafe_load(reinterpret(Core.LLVMPtr{V, AS}, pointer(Acceleration.data)), i, Val(16))
        acc = SVector{3, Float32}(reinterpret(Float32, v[1].value), reinterpret(Float32, v[2].value), reinterpret(Float32, v[3].value))
        return (acc, reinterpret(Float32, v[4].value))
    end
    return @inbounds (Acceleration[i], dρdtI[i])
end

@inline function store_acc_rate!(Acceleration, dρdtI, i::Integer, acc, rate)
    @inbounds begin
        store_vec!(Acceleration, i, acc)
        dρdtI[i] = rate
    end
    return nothing
end
@inline function store_acc_rate!(Acceleration::AccRateAccView{3, Float32, CuDeviceArray{AccRate{3, Float32}, N, AS}},
                                 dρdtI::AccRateRateView{3, Float32, CuDeviceArray{AccRate{3, Float32}, N, AS}},
                                 i::Integer, acc::SVector{3, Float32}, rate::Float32) where {N, AS}
    if pointer(Acceleration.data) == pointer(dρdtI.data)
        V = NTuple{4, VecElement{UInt32}}
        packed = (VecElement(reinterpret(UInt32, acc[1])),
                  VecElement(reinterpret(UInt32, acc[2])),
                  VecElement(reinterpret(UInt32, acc[3])),
                  VecElement(reinterpret(UInt32, rate)))
        unsafe_store!(reinterpret(Core.LLVMPtr{V, AS}, pointer(Acceleration.data)), packed, i, Val(16))
        return nothing
    end
    @inbounds begin
        Acceleration[i] = acc
        dρdtI[i] = rate
    end
    return nothing
end

@inline store_acc!(Acceleration, dρdtI, i::Integer, acc, rate) = store_vec!(Acceleration, i, acc)
@inline function store_acc!(Acceleration::AccRateAccView{3, Float32, CuDeviceArray{AccRate{3, Float32}, N, AS}},
                            dρdtI::AccRateRateView{3, Float32, CuDeviceArray{AccRate{3, Float32}, N, AS}},
                            i::Integer, acc::SVector{3, Float32}, rate::Float32) where {N, AS}
    return store_acc_rate!(Acceleration, dρdtI, i, acc, rate)
end

"""
    VelRhoVelView(data)

Zero-allocation `AbstractVector{SVector{D, T}}` view over the velocity component
of a canonical `VelRho{D, T}` buffer. On CUDA devices, element loads/stores
access bytes `0..11` directly without touching the density slot (`bytes 12..15`).
"""
struct VelRhoVelView{D, T, A <: AbstractVector{<:AbstractVelRho{D, T}}} <: AbstractVector{SVector{D, T}}
    data::A
end

"""
    VelRhoRhoView(data)

Zero-allocation `AbstractVector{T}` view over the density component of a
canonical `VelRho{D, T}` or `VelRhoP{D, T}` buffer. On CUDA devices, element
loads/stores access only the density slot without reading or writing velocity.
"""
struct VelRhoRhoView{D, T, A <: AbstractVector{<:AbstractVelRho{D, T}}} <: AbstractVector{T}
    data::A
end

Adapt.adapt_structure(to, v::VelRhoVelView{D, T}) where {D, T} = VelRhoVelView(Adapt.adapt(to, v.data))
Adapt.adapt_structure(to, v::VelRhoRhoView{D, T}) where {D, T} = VelRhoRhoView(Adapt.adapt(to, v.data))

Base.parent(v::VelRhoVelView) = v.data
Base.parent(v::VelRhoRhoView) = v.data
Base.size(v::VelRhoVelView) = size(v.data)
Base.size(v::VelRhoRhoView) = size(v.data)
Base.IndexStyle(::Type{<:VelRhoVelView}) = IndexLinear()
Base.IndexStyle(::Type{<:VelRhoRhoView}) = IndexLinear()

Base.similar(v::VelRhoVelView{D, T, <:CuArray}, ::Type{E}, dims::Dims) where {D, T, E} = CuArray{E}(undef, dims)
Base.similar(v::VelRhoRhoView{D, T, <:CuArray}, ::Type{E}, dims::Dims) where {D, T, E} = CuArray{E}(undef, dims)

Base.@propagate_inbounds @inline function Base.getindex(v::VelRhoVelView{3, Float32, <:CuDeviceArray{VelRho{3, Float32}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{Float32, AS}, pointer(v.data, i))
    return SVector{3, Float32}(unsafe_load(ptr, 1, Val(4)), unsafe_load(ptr, 2, Val(4)), unsafe_load(ptr, 3, Val(4)))
end
Base.@propagate_inbounds @inline function Base.setindex!(v::VelRhoVelView{3, Float32, <:CuDeviceArray{VelRho{3, Float32}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    sv = SVector{3, Float32}(val)
    ptr = reinterpret(Core.LLVMPtr{Float32, AS}, pointer(v.data, i))
    unsafe_store!(ptr, sv[1], 1, Val(4))
    unsafe_store!(ptr, sv[2], 2, Val(4))
    unsafe_store!(ptr, sv[3], 3, Val(4))
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::VelRhoRhoView{3, Float32, <:CuDeviceArray{VelRho{3, Float32}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{Float32, AS}, pointer(v.data, i))
    return unsafe_load(ptr, 4, Val(4))
end
Base.@propagate_inbounds @inline function Base.setindex!(v::VelRhoRhoView{3, Float32, <:CuDeviceArray{VelRho{3, Float32}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{Float32, AS}, pointer(v.data, i))
    unsafe_store!(ptr, Float32(val), 4, Val(4))
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::VelRhoVelView{2, Float32, <:CuDeviceArray{VelRhoP{2, Float32}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    V = NTuple{2, VecElement{UInt32}}
    p = unsafe_load(reinterpret(Core.LLVMPtr{V, AS}, pointer(v.data, i)), 1, Val(8))
    return SVector{2, Float32}(reinterpret(Float32, p[1].value), reinterpret(Float32, p[2].value))
end
Base.@propagate_inbounds @inline function Base.setindex!(v::VelRhoVelView{2, Float32, <:CuDeviceArray{VelRhoP{2, Float32}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    sv = SVector{2, Float32}(val)
    V = NTuple{2, VecElement{UInt32}}
    packed = (VecElement(reinterpret(UInt32, sv[1])), VecElement(reinterpret(UInt32, sv[2])))
    unsafe_store!(reinterpret(Core.LLVMPtr{V, AS}, pointer(v.data, i)), packed, 1, Val(8))
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::VelRhoRhoView{2, Float32, <:CuDeviceArray{VelRhoP{2, Float32}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{Float32, AS}, pointer(v.data, i))
    return unsafe_load(ptr, 3, Val(4))
end
Base.@propagate_inbounds @inline function Base.setindex!(v::VelRhoRhoView{2, Float32, <:CuDeviceArray{VelRhoP{2, Float32}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{Float32, AS}, pointer(v.data, i))
    unsafe_store!(ptr, Float32(val), 3, Val(4))
    return v
end

Base.@propagate_inbounds @inline function Base.getindex(v::VelRhoVelView{D, T}, i::Int) where {D, T}
    @boundscheck checkbounds(v.data, i)
    return @inbounds v.data[i].vel
end
Base.@propagate_inbounds @inline function Base.setindex!(v::VelRhoVelView{D, T, <:AbstractVector{VelRho{D, T}}}, val, i::Int) where {D, T}
    @boundscheck checkbounds(v.data, i)
    @inbounds v.data[i] = VelRho{D, T}(SVector{D, T}(val), v.data[i].rho)
    return v
end
Base.@propagate_inbounds @inline function Base.setindex!(v::VelRhoVelView{D, T, <:AbstractVector{VelRhoP{D, T}}}, val, i::Int) where {D, T}
    @boundscheck checkbounds(v.data, i)
    @inbounds v.data[i] = VelRhoP{D, T}(SVector{D, T}(val), v.data[i].rho, v.data[i].p)
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::VelRhoRhoView{D, T}, i::Int) where {D, T}
    @boundscheck checkbounds(v.data, i)
    return @inbounds v.data[i].rho
end
Base.@propagate_inbounds @inline function Base.setindex!(v::VelRhoRhoView{D, T, <:AbstractVector{VelRho{D, T}}}, val, i::Int) where {D, T}
    @boundscheck checkbounds(v.data, i)
    @inbounds v.data[i] = VelRho{D, T}(v.data[i].vel, T(val))
    return v
end
Base.@propagate_inbounds @inline function Base.setindex!(v::VelRhoRhoView{D, T, <:AbstractVector{VelRhoP{D, T}}}, val, i::Int) where {D, T}
    @boundscheck checkbounds(v.data, i)
    @inbounds v.data[i] = VelRhoP{D, T}(v.data[i].vel, T(val), v.data[i].p)
    return v
end

const CuVelRhoVelView{D, T} = VelRhoVelView{D, T, <:CuVector}
const CuVelRhoRhoView{D, T} = VelRhoRhoView{D, T, <:CuVector}

function Base.copyto!(dst::CuAccRateAccView{D, T}, src::CuVelRhoVelView{D, T}) where {D, T}
    length(dst) == length(src) || throw(DimensionMismatch("destination and source lengths differ"))
    n = length(dst)
    n == 0 && return dst
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _copy_vel_rho_view_kernel!(dst, src, Int32(n))
    return dst
end

function Base.Array(v::CuVelRhoVelView{D, T}) where {D, T}
    h = Array(v.data)
    out = Vector{SVector{D, T}}(undef, length(h))
    @inbounds for i in eachindex(h)
        out[i] = h[i].vel
    end
    return out
end
function Base.Array(v::CuVelRhoRhoView{D, T}) where {D, T}
    h = Array(v.data)
    out = Vector{T}(undef, length(h))
    @inbounds for i in eachindex(h)
        out[i] = h[i].rho
    end
    return out
end
Base.collect(v::CuVelRhoVelView) = Array(v)
Base.collect(v::CuVelRhoRhoView) = Array(v)

function _fill_vel_rho_view_kernel!(dst, val, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds dst[i] = val
    return nothing
end

function _copy_vel_rho_view_kernel!(dst, src, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds dst[i] = src[i]
    return nothing
end

function _broadcast_vel_rho_view_kernel!(dst, bc, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds dst[i] = bc[i]
    return nothing
end

function Base.fill!(v::CuVelRhoVelView{D, T}, val) where {D, T}
    n = length(v)
    n == 0 && return v
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _fill_vel_rho_view_kernel!(v, SVector{D, T}(val), Int32(n))
    return v
end
function Base.fill!(v::CuVelRhoRhoView{D, T}, val) where {D, T}
    n = length(v)
    n == 0 && return v
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _fill_vel_rho_view_kernel!(v, T(val), Int32(n))
    return v
end

function Base.copy(v::CuVelRhoVelView{D, T}) where {D, T}
    out = CuVector{SVector{D, T}}(undef, length(v))
    copyto!(out, v)
    return out
end
function Base.copy(v::CuVelRhoRhoView{D, T}) where {D, T}
    out = CuVector{T}(undef, length(v))
    copyto!(out, v)
    return out
end

function _device_copy_view!(dst, src)
    n = length(src)
    length(dst) >= n || throw(BoundsError(dst, n))
    n == 0 && return dst
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _copy_vel_rho_view_kernel!(dst, src, Int32(n))
    return dst
end

function _host_copy_from_vel_view!(dst::AbstractVector, src::CuVelRhoVelView)
    h = Array(src.data)
    length(dst) >= length(h) || throw(BoundsError(dst, length(h)))
    @inbounds for i in eachindex(h)
        dst[i] = h[i].vel
    end
    return dst
end
function _host_copy_from_rho_view!(dst::AbstractVector, src::CuVelRhoRhoView)
    h = Array(src.data)
    length(dst) >= length(h) || throw(BoundsError(dst, length(h)))
    @inbounds for i in eachindex(h)
        dst[i] = h[i].rho
    end
    return dst
end
function _host_copy_to_vel_view!(dst::CuVelRhoVelView{D, T}, src::AbstractVector) where {D, T}
    length(dst) >= length(src) || throw(BoundsError(dst, length(src)))
    isempty(src) && return dst
    tmp = CuArray(convert(Vector{SVector{D, T}}, src))
    return _device_copy_view!(dst, tmp)
end
function _host_copy_to_rho_view!(dst::CuVelRhoRhoView{D, T}, src::AbstractVector) where {D, T}
    length(dst) >= length(src) || throw(BoundsError(dst, length(src)))
    isempty(src) && return dst
    tmp = CuArray(convert(Vector{T}, src))
    return _device_copy_view!(dst, tmp)
end

Base.copyto!(dst::CuVector, src::CuVelRhoVelView) = _device_copy_view!(dst, src)
Base.copyto!(dst::CuVector, src::CuVelRhoRhoView) = _device_copy_view!(dst, src)
Base.copyto!(dst::CuVelRhoVelView, src::CuVector) = _device_copy_view!(dst, src)
Base.copyto!(dst::CuVelRhoRhoView, src::CuVector) = _device_copy_view!(dst, src)
Base.copyto!(dst::CuVelRhoVelView, src::CuVelRhoVelView) = _device_copy_view!(dst, src)
Base.copyto!(dst::CuVelRhoRhoView, src::CuVelRhoRhoView) = _device_copy_view!(dst, src)
Base.copyto!(dst::Vector, src::CuVelRhoVelView) = _host_copy_from_vel_view!(dst, src)
Base.copyto!(dst::Vector, src::CuVelRhoRhoView) = _host_copy_from_rho_view!(dst, src)
Base.copyto!(dst::AbstractVector, src::CuVelRhoVelView) = _host_copy_from_vel_view!(dst, src)
Base.copyto!(dst::AbstractVector, src::CuVelRhoRhoView) = _host_copy_from_rho_view!(dst, src)
Base.copyto!(dst::CuVelRhoVelView, src::Vector) = _host_copy_to_vel_view!(dst, src)
Base.copyto!(dst::CuVelRhoRhoView, src::Vector) = _host_copy_to_rho_view!(dst, src)
Base.copyto!(dst::CuVelRhoVelView, src::AbstractVector) = _host_copy_to_vel_view!(dst, src)
Base.copyto!(dst::CuVelRhoRhoView, src::AbstractVector) = _host_copy_to_rho_view!(dst, src)

Base.Broadcast.BroadcastStyle(::Type{VelRhoVelView{D, T, A}}) where {D, T, A} = Base.Broadcast.BroadcastStyle(A)
Base.Broadcast.BroadcastStyle(::Type{VelRhoRhoView{D, T, A}}) where {D, T, A} = Base.Broadcast.BroadcastStyle(A)

function Base.copyto!(dst::Union{CuVelRhoVelView, CuVelRhoRhoView},
                      bc::Base.Broadcast.Broadcasted{Nothing})
    axes(dst) == axes(bc) || Base.Broadcast.throwdm(axes(dst), axes(bc))
    n = length(dst)
    n == 0 && return dst
    bc′ = Base.Broadcast.preprocess(dst, bc)
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _broadcast_vel_rho_view_kernel!(dst, bc′, Int32(n))
    return dst
end
function Base.copyto!(dst::Union{CuVelRhoVelView, CuVelRhoRhoView},
                      bc::Base.Broadcast.Broadcasted)
    return copyto!(dst, convert(Base.Broadcast.Broadcasted{Nothing}, bc))
end

const PackedFieldView = Union{Pos4PosView, PosCellIDView, VelRhoVelView, VelRhoRhoView, AccRateAccView, AccRateRateView}
Base.mightalias(a::PackedFieldView, b::PackedFieldView) = Base.mightalias(a.data, b.data)
Base.mightalias(a::PackedFieldView, b::AbstractArray) = Base.mightalias(a.data, b)
Base.mightalias(a::AbstractArray, b::PackedFieldView) = Base.mightalias(a, b.data)

"""
    vel_rho_pair(Velocity, Density)

Return the backing `VelRho` array when `Velocity` and `Density` are canonical
views over the same `VelRho` buffer, or `nothing` otherwise.
"""
@inline vel_rho_pair(Velocity::VelRhoVelView, Density::VelRhoRhoView) =
    Velocity.data === Density.data ? Velocity.data : nothing
@inline vel_rho_pair(Velocity, Density) = nothing

"""
    is_canonical_vel_rho(vel_rho, Velocity, Density) -> Bool

Compile-time predicate indicating that `Velocity` and `Density` are canonical
views backed by `vel_rho`, so a single 128-bit `store_vel_rho!` updates both
without separate `Velocity`/`Density` stores.
"""
@inline is_canonical_vel_rho(::Nothing, Velocity, Density) = false
@inline is_canonical_vel_rho(::AbstractVector{<:AbstractVelRho}, ::VelRhoVelView, ::VelRhoRhoView) = true
@inline is_canonical_vel_rho(vr, Velocity, Density) = false

@inline function pair_vector(PosCells::AbstractVector{PosCell{D, T}}, pᵢ::PosCell{D, T}, j::Int32,
                             rowcell::Int32, row::CellRow, s::T) where {D, T <: Real}
    pⱼ = load_pos_cell(PosCells, j)
    return (pᵢ.rel - pⱼ.rel) + s * cell_shift(Val(D), rowcell - pⱼ.cell, row, T)
end

@inline function pair_vector(PosCells::AbstractVector{PosCell{D, T}}, pᵢ::PosCell{D, T}, j::Int32,
                             rowcell::Int32, row::CellRow, s::SVector{D, T}) where {D, T <: Real}
    pⱼ = load_pos_cell(PosCells, j)
    return (pᵢ.rel - pⱼ.rel) + s .* cell_shift(Val(D), rowcell - pⱼ.cell, row, T)
end

@inline function pair_vector(PosCells::AbstractVector{PosCell{D, T}}, pᵢ::PosCell{D, T}, j::Int32,
                             rowcell::Int32, row::CellRow, s::NTuple{D, T}) where {D, T <: Real}
    return pair_vector(PosCells, pᵢ, j, rowcell, row, SVector{D, T}(s))
end

"""
Zero-overhead shifted view of the boundary partition inside a unified
`CellStart` buffer (`offset == grid.ncells`), keeping `ncells` in a register
inside interaction kernels.
"""
struct OffsetCellStart{A <: AbstractVector{Int32}} <: AbstractVector{Int32}
    data::A
    offset::Int32
end

Base.parent(o::OffsetCellStart) = o.data
Base.size(o::OffsetCellStart) = (max(0, length(o.data) - Int(o.offset)),)
Base.IndexStyle(::Type{<:OffsetCellStart}) = IndexLinear()
Base.@propagate_inbounds @inline Base.getindex(o::OffsetCellStart, i::Integer) =
    @inbounds o.data[o.offset + Int32(i)]

"""
Fixed-pointer view of the boundary-cell prefix sums (`CellStart[ncells+1 : 2*ncells+1]`)
inside a unified partitioned `CellStart` buffer. Because both `data` and
`grid_dev` pointers remain invariant across dynamic `ncells` changes, captured
CUDA graphs never need invalidation unless cell capacity grows.
"""
struct WallCellStartView{A <: AbstractVector{Int32}, G <: AbstractVector} <: AbstractVector{Int32}
    data::A
    grid_dev::G
    len::Int
end

Adapt.adapt_structure(to, w::WallCellStartView) =
    WallCellStartView(Adapt.adapt(to, w.data), Adapt.adapt(to, w.grid_dev), w.len)

Base.parent(w::WallCellStartView) = w.data
Base.size(w::WallCellStartView) = (w.len,)
Base.IndexStyle(::Type{<:WallCellStartView}) = IndexLinear()
Base.@propagate_inbounds @inline Base.getindex(w::WallCellStartView, i::Integer) =
    @inbounds w.data[w.grid_dev[1].ncells + Int32(i)]

function Base.Array(w::WallCellStartView{<:CuVector{Int32}})
    w.len == 0 && return Int32[]
    nc = Int(only(Array(w.grid_dev)).ncells)
    return Array(view(w.data, (nc + 1):(nc + w.len)))
end

function Base.Array(v::SubArray{Int32, 1, <:WallCellStartView{<:CuVector{Int32}}, Tuple{UnitRange{Int}}})
    w = parent(v)
    r = first(parentindices(v))
    isempty(r) && return Int32[]
    nc = Int(only(Array(w.grid_dev)).ncells)
    return Array(view(w.data, (nc + first(r)):(nc + last(r))))
end

@inline resolve_wall_cell_start(w::WallCellStartView, grid::Union{CellGrid, YMajorCellGrid, SplitXCellGrid}) = OffsetCellStart(w.data, grid.ncells)
@inline resolve_wall_cell_start(w::WallCellStartView, grid::LoadedBrickGrid) = OffsetCellStart(w.data, grid.meta.ncells)
@inline resolve_wall_cell_start(w, grid::AbstractCellGrid) = w

"""
Device-side Level-1 brick directory and Morton-ordering buffers for a sparse
2-level brick `CellListWorkspace`.
"""
mutable struct SparseBrickWorkspace{D, R, Rx}
    meta::BrickGridMeta{D, R, Rx}
    meta_dev::CuVector{BrickGridMeta{D, R, Rx}}
    dir_capacity::Int
    dir::CuVector{Int32}
    dir_ranks::CuVector{Int32}
    brick_capacity::Int
    coords::CuVector{NTuple{D, Int32}}
    morton_keys_a::CuVector{UInt64}
    morton_keys_b::CuVector{UInt64}
    morton_vals_a::CuVector{Int32}
    morton_vals_b::CuVector{Int32}
    radix_hist::CuVector{Int32}
    radix_offsets::CuVector{Int32}
    WallCellStart::WallCellStartView{<:CuVector{Int32}, <:CuVector{BrickGridMeta{D, R, Rx}}}
    active_bricks_host::Vector{Int32}
end

function SparseBrickWorkspace{D, R, Rx}(cell_start::CuVector{Int32}, cell_capacity::Int,
                                        partitioned::Bool;
                                        initial_dir::Int = 4096, initial_bricks::Int = 1024) where {D, R, Rx}
    meta = BrickGridMeta{D, R, Rx}()
    meta_dev = CuArray([meta])
    dcap = max(1, initial_dir)
    bcap = max(1, initial_bricks)
    rblocks = max(1, cld(bcap, SORT_THREADS))
    wall_start = WallCellStartView(cell_start, meta_dev, partitioned ? cell_capacity + 1 : 0)
    host_buf = zeros(Int32, 1)
    return SparseBrickWorkspace{D, R, Rx}(
        meta,
        meta_dev,
        dcap,
        CUDA.zeros(Int32, dcap),
        CuVector{Int32}(undef, dcap),
        bcap,
        CuVector{NTuple{D, Int32}}(undef, bcap),
        CuVector{UInt64}(undef, bcap),
        CuVector{UInt64}(undef, bcap),
        CuVector{Int32}(undef, bcap),
        CuVector{Int32}(undef, bcap),
        CuVector{Int32}(undef, 256 * rblocks),
        CuVector{Int32}(undef, 256 * rblocks),
        wall_start,
        host_buf,
    )
end

@inline sparse_grid_view(sp::SparseBrickWorkspace{D, R, Rx}) where {D, R, Rx} =
    SparseBrickGrid{D, R, Rx, typeof(sp.meta_dev), typeof(sp.dir), typeof(sp.coords)}(sp.meta_dev, sp.dir, sp.coords)

"""
Device side buffers of the cell list. Capacities grow on demand when the
bounding box of the particles grows; `generation` counts those
reallocations so that holders of raw device pointers (captured graphs) can
notice. `grid_dev` is a one element device copy of `grid` for the kernels.
The bounding-box reduction and grid validation finish on the device; the host
consumes the status/header through the necessary timestep readback, or through
a dedicated header read for standalone calls, before launching the histogram.
`T` is the element type of the positions that are binned (`Float64` with
`GPUDoublePosition`), used by the bounding box reduction.
`fixed_grid` retains the first consumed bounds and `expansion` enables growth
per side; `grid_initialized` distinguishes those bounds from the placeholder
header, including when conditional preparation skips the first launch.
"""
mutable struct CellListWorkspace{D, T, R, Rx, M <: Unsigned}
    grid::CellGrid{D, R, Rx}
    grid_dev::CuVector{CellGrid{D, R, Rx}}
    grid_state_dev::CuVector{GridBuildState{D, R, Rx}}
    grid_state_host::Vector{GridBuildState{D, R, Rx}}
    grid_prepared::Bool
    grid_initialized::Bool
    fixed_grid::Bool
    expansion::NTuple{D, Tuple{Bool, Bool}}
    periodicity::Union{Nothing, PeriodicBoundary{D, T}, PeriodicBox{D, T}}
    freeze_count::Union{Nothing, CuVector{Int32}}
    newly_frozen::Int
    frozen_total::Int
    generation::Int
    cell_capacity::Int               # max ncells before reallocation
    CellStart::CuVector{Int32}       # capacity >= ncells + 1 (or 2*ncells + 1 when partitioned)
    Counts::CuVector{Int32}          # capacity >= ncells (or 2*ncells when partitioned)
    partitioned::Bool
    WallCellStart::WallCellStartView{<:CuVector{Int32}, <:CuVector{CellGrid{D, R, Rx}}}
    WallRowMask::CuVector{M}         # dense partitioned per-cell wall-row bitmask (empty otherwise)
    n_fluid_dev::CuVector{Int32}     # 1-element live fluid count when partitioned, else empty
    n_fluid::Int
    cell_overflow::CuVector{UInt32}  # 2-element live monotonic max cell overflow (slot 1: accepted, slot 2: fused predictor)
    ReorderScratch::CuVector{Int32}  # length 2n contiguous backing buffer for (Perm, CellIDScratch), idle between rebuilds
    Perm::CuVector{Int32}            # length n view into ReorderScratch[1:n], new index -> old index
    CellIDScratch::CuVector{Int32}   # length n view into ReorderScratch[n+1:2n], cell of particle (old order)
    MultiCells::CuVector{Int32}      # compact list of cells with count >= 2 (length <= cld(n, 2))
    MultiCellCount::CuVector{Int32}  # 1-element device count of cells in MultiCells
    bbox_ws::BoundingBoxWorkspace{D, T}
    scan_ws::IntScanWorkspace
    max_cells::Int
    deterministic::Bool
    sparse::Union{Nothing, SparseBrickWorkspace{D, R, Rx}}
    nrebuilds::Int
    grid_status_readbacks::Int
    capacity_growths::Int
    bbox_host_readbacks::Int
end

@inline is_sparse(ws::CellListWorkspace) = ws.sparse !== nothing
@inline kernel_grid(ws::CellListWorkspace) = ws.sparse === nothing ? ws.grid_dev : sparse_grid_view(ws.sparse)
@inline wall_cell_start(ws::CellListWorkspace) = ws.sparse === nothing ? ws.WallCellStart : ws.sparse.WallCellStart
@inline wall_row_mask(ws::CellListWorkspace) = isempty(ws.WallRowMask) ? nothing : ws.WallRowMask
@inline active_brick_count(ws::CellListWorkspace) = ws.sparse === nothing ? 0 : Int(ws.sparse.meta.n_bricks)
@inline active_cell_count(ws::CellListWorkspace) = ws.sparse === nothing ? Int(ws.grid.ncells) : Int(ws.sparse.meta.ncells)

function host_cell_grid(ws::CellListWorkspace{D, T, R, Rx}) where {D, T, R, Rx}
    ws.sparse === nothing && return ws.grid
    sp = ws.sparse
    nb = Int(sp.meta.n_bricks)
    coords = nb == 0 ? NTuple{D, Int32}[] : Array(view(sp.coords, 1:nb))
    return SparseHostGrid{D, R, Rx}(sp.meta, coords)
end

@inline sparse_max_dir_entries(ws::CellListWorkspace) = min(Int(0x0fffffff), max(MAX_SPARSE_DIR_ENTRIES, ws.max_cells))

"""
    CellListWorkspace{D, T}(n; reach = 1, x_reach = reach, max_cells, deterministic, fixed_grid = false, expansion, sparse = false)

Cell list buffers for `n` particles whose positions are `SVector{D, T}`.
`reach` selects the grid along axes `2..D` and `x_reach` along the contiguous
`x` axis: cells of edges `(H / x_reach, H / reach, ...)` and a
`(2 x_reach + 1) * (2 reach + 1)^(D-1)` stencil (see the module documentation).
With `sparse = true` (3D only), Level 1 stores a coarse brick directory of
power-of-two `~2H` bricks (e.g. `8 x 4 x 4 = 128` fine subcells for
`R = 2, Rx = 4`) and Level 2 allocates `CellStart`/`Counts` only for occupied
bricks ordered along a 3D Morton (Z-order) curve.
With `fixed_grid = true`, the first successfully consumed preparation sets the
initial bounds. Subsequent rebuilds retain them and grow only on sides enabled
by `expansion`, a tuple of `(negative, positive)` Boolean pairs in axis order.
All sides are locked by default. The simulation driver freezes escaped
particles before reordering. Raw position-only calls cannot freeze particle
state and report a locked-side error instead. The support radius must remain
constant for the lifetime of a fixed workspace.
"""
function CellListWorkspace{D, T}(n::Integer; reach::Integer = 1, x_reach::Integer = reach,
                                 max_cells::Integer = 50_000_000,
                                 deterministic::Bool = true, fixed_grid::Bool = false,
                                 expansion::NTuple{D, Tuple{Bool, Bool}} = ntuple(_ -> (false, false), D),
                                 periodicity::Union{Nothing, AbstractPeriodicBoundary{D}} = nothing,
                                 partitioned::Bool = false,
                                 sparse::Bool = false,
                                 multi_cells::Union{Nothing, CuVector{Int32}} = nothing) where {D, T}
    reach >= 1 || throw(ArgumentError("the cell list reach must be at least 1, got $reach"))
    reach <= typemax(Int32) || throw(ArgumentError("the cell list reach is too large: $reach"))
    x_reach >= 1 || throw(ArgumentError("the cell list x_reach must be at least 1, got $x_reach"))
    x_reach <= typemax(Int32) || throw(ArgumentError("the cell list x_reach is too large: $x_reach"))
    0 <= n <= CELL_INDEX_LIMIT || throw(ArgumentError("the cell-list particle count must be between 0 and $CELL_INDEX_LIMIT, got $n"))
    max_cells >= 1 || throw(ArgumentError("GPUMaxCells must be at least 1, got $max_cells"))
    fixed_grid || !any(sides -> any(sides), expansion) ||
        throw(ArgumentError("grid expansion requires fixed_grid = true"))
    !sparse || (D == 3 && periodicity === nothing) ||
        throw(ArgumentError("sparse 2-level brick cell lists require nonperiodic 3D domains"))
    R = Int(reach)
    Rx = Int(x_reach)
    bbox_ws = BoundingBoxWorkspace{D, T}(n)
    grid = CellGrid{D, R, Rx}()
    grid_dev = CuArray([grid])
    counts_capacity = 1024
    cell_start = CuVector{Int32}(undef, (partitioned ? 2 * counts_capacity : counts_capacity) + 1)
    counts = CuVector{Int32}(undef, partitioned ? 2 * counts_capacity : counts_capacity)
    wall_start = WallCellStartView(cell_start, grid_dev, partitioned ? counts_capacity + 1 : 0)
    M = wall_row_mask_type(D, R)
    wall_mask = (partitioned && wall_row_mask_supported(D, R)) ? CuVector{M}(undef, counts_capacity) : CuVector{M}(undef, 0)
    sparse_ws = sparse ? SparseBrickWorkspace{D, R, Rx}(cell_start, counts_capacity, partitioned) : nothing
    multi_cells_buf = if !deterministic
        CuVector{Int32}(undef, 0)
    elseif multi_cells !== nothing
        n == 0 || length(multi_cells) >= max(1, cld(n, 2)) ||
            throw(ArgumentError("multi_cells alias has length $(length(multi_cells)), need at least $(max(1, cld(n, 2)))"))
        multi_cells
    else
        CuVector{Int32}(undef, max(1, cld(n, 2)))
    end
    reorder_scratch = CuVector{Int32}(undef, 2 * n)
    perm_view = n == 0 ? CuVector{Int32}(undef, 0) : view(reorder_scratch, 1:n)
    cid_scratch_view = n == 0 ? CuVector{Int32}(undef, 0) : view(reorder_scratch, (n + 1):(2 * n))
    grid_state = GridBuildState{D, R, Rx}(grid, GRID_NOT_NEEDED)
    return CellListWorkspace{D, T, R, Rx, M}(
        grid,
        grid_dev,
        CuArray([grid_state]),
        [grid_state],
        false,
        false,
        fixed_grid,
        periodic_expansion_flags(periodicity, expansion),
        periodicity === nothing ? nothing : convert(AbstractPeriodicBoundary{D, T}, periodicity),
        fixed_grid ? CUDA.zeros(Int32, 1) : nothing,
        0,
        0,
        0,
        counts_capacity,
        cell_start,
        counts,
        partitioned,
        wall_start,
        wall_mask,
        partitioned ? CUDA.zeros(Int32, 1) : CuVector{Int32}(undef, 0),
        -1,
        CUDA.zeros(UInt32, (D == 3 && R >= 2) ? CELL_OVERFLOW_SLAB_LEN : 2),
        reorder_scratch,
        perm_view,
        cid_scratch_view,
        multi_cells_buf,
        deterministic ? CUDA.zeros(Int32, 1) : CuVector{Int32}(undef, 0),
        bbox_ws,
        IntScanWorkspace(max(n, partitioned ? 2 * counts_capacity : counts_capacity)),
        Int(max_cells),
        deterministic,
        sparse_ws,
        0,
        0,
        0,
        0,
    )
end

@inline request_periodic_rebuild!(::Nothing) = nothing
@inline function request_periodic_rebuild!(step::DeviceStep)
    @inbounds step.i[I_STOP] == STOP_PERIODIC_IMAGES || CUDA.atomic_xchg!(pointer(step.i, I_STOP), STOP_REBUILD)
    return nothing
end

function periodic_wrap_kernel!(Position, periodicity, step, state, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        state === nothing || !(state.types[i] in (Fixed, Frozen)) || return nothing
        x = Position[i]
        wrapped = if state !== nothing && state.floating !== nothing && state.types[i] == Floating
            body = state.floating
            b = body.body[state.groups[i]]
            center = body.center[b]
            x + (wrap_periodic_position(center, periodicity) - center)
        else
            wrap_periodic_position(x, periodicity)
        end
        if wrapped != x && all(isfinite, wrapped)
            Position[i] = wrapped
            request_periodic_rebuild!(step)
        end
        if state !== nothing && state.ghosts !== nothing
            slot = state.slots === nothing ? i : state.slots[i]
            if slot > 0 && !iszero(state.ghosts[slot])
                state.ghosts[slot] = state.types[i] == Moving ? wrapped + state.normals[slot] : state.ghosts[slot] + (wrapped - x)
            end
        end
    end
    return nothing
end

function periodic_wrap_bodies_kernel!(body, periodicity, step)
    b = thread_index()
    b > body.nbodies && return nothing
    @inbounds begin
        body.frozen[b] == 0 || return nothing
        center = body.center[b]
        delta = wrap_periodic_position(center, periodicity) - center
        if !iszero(delta) && all(isfinite, delta)
            body.center[b] += delta
            body.center_n[b] += delta
            body.center_half[b] += delta
            c = body.constraints[b]
            if c.hinge
                body.constraints[b] = typeof(c)(c.active, c.translation_free, c.velocity,
                    c.rotation_free, c.omega, c.hinge, c.point + delta, c.axis,
                    c.hinge_prescribed, c.hinge_velocity)
            end
            request_periodic_rebuild!(step)
        end
    end
    return nothing
end

#---------------------------------------------------------------
# Kernels
#---------------------------------------------------------------

@inline function rounded_coordinate_valid(x, inv_cell)
    q = muladd(abs(x), inv_cell, typeof(x)(0.5))
    q_limit = typeof(q)(typemax(Int32)) + one(q)
    return isfinite(q) & (q >= zero(q)) & (q < q_limit)
end

@inline bbox_finite(b::SVector{4, T}) where {T} =
    isfinite(b[1]) & isfinite(b[2]) & isfinite(b[3]) & isfinite(b[4])
@inline bbox_finite(b::SVector{6, T}) where {T} =
    isfinite(b[1]) & isfinite(b[2]) & isfinite(b[3]) &
    isfinite(b[4]) & isfinite(b[5]) & isfinite(b[6])
@inline bbox_finite(b::NTuple{4, T}) where {T} =
    isfinite(b[1]) & isfinite(b[2]) & isfinite(b[3]) & isfinite(b[4])
@inline bbox_finite(b::NTuple{6, T}) where {T} =
    isfinite(b[1]) & isfinite(b[2]) & isfinite(b[3]) &
    isfinite(b[4]) & isfinite(b[5]) & isfinite(b[6])

@inline publish_grid_state!(::Nothing, state) = nothing
@inline function publish_grid_state!(step::DeviceStep, state::GridBuildState{D}) where {D}
    @inbounds begin
        step.i[I_GRID_STATUS] = state.status
        for d in 1:3
            step.i[I_GRID_ORIGIN + d - 1] = d <= D ? state.grid.origin[d] : Int32(0)
            step.i[I_GRID_DIMS + d - 1] = d <= D ? state.grid.dims[d] : Int32(1)
        end
        step.i[I_GRID_NCELLS] = state.grid.ncells
        step.i[I_GRID_FROZEN] = state.nfrozen
    end
    return nothing
end

@inline function store_grid_state!(state_dev, grid, status, step, nfrozen = Int32(0))
    state = GridBuildState(grid, status, nfrozen)
    @inbounds state_dev[1] = state
    publish_grid_state!(step, state)
    return nothing
end

@inline function write_grid_result!(grid_dev, state_dev, bbox,
                                    inv_cell, max_cells::Int64, capacity::Int64,
                                    fixed_grid::Bool, expansion, initialized::Bool,
                                    step, ::Val{D}, ::Val{R}, nfrozen::Int32, ::Val{Rx} = Val(R),
                                    ::Val{Sparse} = Val(false)) where {D, R, Rx, Sparse}
    old_grid = load_grid(grid_dev)
    status = GRID_OK

    # With every particle frozen, retain the last valid domain. Empty reduction
    # extrema differ from nonfinite particle input, which the block flags reject.
    if fixed_grid && initialized && scale_valid(inv_cell) &&
       all(d -> bbox[d] == Inf && bbox[D + d] == -Inf, 1:D)
        store_grid_state!(state_dev, old_grid, GRID_OK, step, nfrozen)
        return nothing
    end

    if !bbox_finite(bbox)
        status = GRID_NONFINITE
        store_grid_state!(state_dev, old_grid, status, step)
        return nothing
    end

    valid = scale_valid(inv_cell)
    for d in 1:D
        sc = axis_scale(inv_cell, d)
        valid &= rounded_coordinate_valid(bbox[d], sc)
        valid &= rounded_coordinate_valid(bbox[D + d], sc)
    end
    if !valid
        store_grid_state!(state_dev, old_grid, GRID_COORD_OVERFLOW, step)
        return nothing
    end

    required_min = ntuple(d -> Int64(map_floor(bbox[d], axis_scale(inv_cell, d))) - Int64(axis_reach(Val(R), Val(Rx), d)), Val(D))
    required_max = ntuple(d -> Int64(map_floor(bbox[D + d], axis_scale(inv_cell, d))) + Int64(axis_reach(Val(R), Val(Rx), d)), Val(D))
    for d in 1:D
        r_d = Int64(axis_reach(Val(R), Val(Rx), d))
        coord_limit_lo = Int64(typemin(Int32)) + r_d
        coord_limit_hi = Int64(typemax(Int32)) - r_d
        valid &= (required_min[d] >= coord_limit_lo) & (required_max[d] <= coord_limit_hi)
    end
    if !valid
        store_grid_state!(state_dev, old_grid, GRID_COORD_OVERFLOW, step)
        return nothing
    end

    old_max = ntuple(d -> Int64(old_grid.origin[d]) + Int64(old_grid.dims[d]) - Int64(1), Val(D))
    retain_bounds = fixed_grid && initialized
    if retain_bounds
        for d in 1:D
            if (!expansion[d][1] && required_min[d] < old_grid.origin[d]) ||
               (!expansion[d][2] && required_max[d] > old_max[d])
                store_grid_state!(state_dev, old_grid, GRID_FIXED_BOUNDS, step)
                return nothing
            end
        end
        if all(d -> required_min[d] >= old_grid.origin[d] && required_max[d] <= old_max[d], 1:D)
            status = Int64(old_grid.ncells) > capacity ? GRID_CAPACITY : GRID_OK
            store_grid_state!(state_dev, old_grid, status, step, nfrozen)
            return nothing
        end
    end

    cmin = retain_bounds ? ntuple(d -> min(required_min[d], Int64(old_grid.origin[d])), Val(D)) : required_min
    cmax = retain_bounds ? ntuple(d -> max(required_max[d], old_max[d]), Val(D)) : required_max
    dims64 = ntuple(d -> cmax[d] - cmin[d] + Int64(1), Val(D))
    ncells64 = Int64(1)
    overflow = false
    int32_limit = Int64(CELL_INDEX_LIMIT)
    if Sparse && D == 3
        for d in 1:3
            dim = dims64[d]
            if dim <= Int64(0) || dim > int32_limit
                overflow = true
            else
                sh = Int64(brick_axis_shift(Val(R), Val(Rx), d))
                bmin = (cmin[d] >> sh) - Int64(1)
                bmax = (cmax[d] >> sh) + Int64(1)
                bdim = bmax - bmin + Int64(1)
                if bdim <= Int64(0) || bdim > int32_limit || ncells64 > int32_limit ÷ bdim
                    overflow = true
                else
                    ncells64 *= bdim
                end
            end
        end
    else
        for d in 1:D
            dim = dims64[d]
            if dim <= Int64(0) || dim > int32_limit || ncells64 > int32_limit ÷ dim
                overflow = true
            else
                ncells64 *= dim
            end
        end
    end
    if overflow
        store_grid_state!(state_dev, old_grid, GRID_CELL_OVERFLOW, step)
        return nothing
    end
    if ncells64 > max_cells
        store_grid_state!(state_dev, old_grid, GRID_MAX_CELLS, step)
        return nothing
    end

    dims = ntuple(d -> Int32(dims64[d]), Val(D))
    origin = ntuple(d -> Int32(cmin[d]), Val(D))
    grid = CellGrid{D, R, Rx}(origin, dims, Int32(ncells64))
    status = ncells64 > capacity ? GRID_CAPACITY : GRID_OK
    @inbounds grid_dev[1] = grid
    store_grid_state!(state_dev, grid, status, step, nfrozen)
    return nothing
end

@inline grid_build_needed(::Nothing) = true
@inline grid_build_needed(step::DeviceStep) = @inbounds step.i[I_STOP] == STOP_REBUILD

@inline function locked_grid_sides(x, grid::CellGrid{D, R, Rx}, inv_cell, expansion) where {D, R, Rx}
    sides = UInt32(0)
    for d in 1:D
        sc = axis_scale(inv_cell, d)
        r_d = Int64(axis_reach(grid, d))
        # Numerical failures remain explicit grid errors, rather than becoming
        # frozen positions that the output grid cannot represent.
        isfinite(x[d]) && rounded_coordinate_valid(x[d], sc) || return UInt32(0)
        c = Int64(map_floor(x[d], sc))
        lo = Int64(grid.origin[d]) + r_d
        hi = Int64(grid.origin[d]) + grid.dims[d] - r_d - 1
        !expansion[d][1] && c < lo && (sides |= UInt32(1) << (2d - 2))
        !expansion[d][2] && c > hi && (sides |= UInt32(1) << (2d - 1))
    end
    return sides
end

function mark_frozen_bodies_kernel!(Position, types, groups, body, frozen_bodies, grid,
                                     inv_cell, expansion, step, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds if types[i] == Floating && locked_grid_sides(Position[i], grid, inv_cell, expansion) != 0
        CUDA.atomic_or!(pointer(frozen_bodies, body[groups[i]]), Int32(1))
    end
    return nothing
end

function freeze_particles_kernel!(Position, state, events, count, grid, inv_cell, expansion, step, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        state.types[i] == Frozen && return nothing
        x = Position[i]
        all(d -> isfinite(x[d]) && rounded_coordinate_valid(x[d], axis_scale(inv_cell, d)), eachindex(x)) || return nothing
        body_frozen = state.body !== nothing && state.types[i] == Floating &&
            state.frozen_bodies[state.body[state.groups[i]]] != 0
        if body_frozen || locked_grid_sides(x, grid, inv_cell, expansion) != 0
            state.types[i] = Frozen
            state.velocity[i] = zero(eltype(state.velocity))
            state.acceleration[i] = zero(eltype(state.acceleration))
            rank = CUDA.atomic_add!(pointer(count), Int32(1)) + Int32(1)
            events[rank] = i
        end
    end
    return nothing
end

function finish_freeze_kernel!(count, step::DeviceStep)
    @inbounds step.i[I_STOP] != STOP_PERIODIC_IMAGES && count[1] > 0 && (step.i[I_STOP] = STOP_REBUILD)
    return nothing
end
finish_freeze_kernel!(count, ::Nothing) = nothing

@inline live_particle(::Nothing, i) = true
@inline live_particle(types, i) = @inbounds types[i] != Frozen
@inline frozen_count(::Nothing) = Int32(0)
@inline frozen_count(count) = @inbounds count[1]

function bbox_reduce_scalar_kernel!(partial, invalid, Position, types, n::Int32,
                                    lo_init::T, hi_init::T, step, ::Val{2}) where {T}
    grid_build_needed(step) || return nothing
    i = Int64(thread_index())
    stride = Int64(blockDim().x) * Int64(gridDim().x)
    lo1 = lo_init; lo2 = lo_init; hi1 = hi_init; hi2 = hi_init
    bad = zero(T)
    @inbounds while i <= n
        j = Int64(2) * (i - Int64(1)) + Int64(1)
        x = Position[j]; y = Position[j + Int64(1)]
        if live_particle(types, i)
            bad = (isfinite(x) & isfinite(y)) ? bad : one(T)
            lo1 = min(lo1, x); lo2 = min(lo2, y)
            hi1 = max(hi1, x); hi2 = max(hi2, y)
        end
        i += stride
    end
    tid = threadIdx().x
    B = 256
    shared = CuStaticSharedArray(T, 5 * B)
    @inbounds begin
        shared[tid] = lo1; shared[B + tid] = lo2
        shared[2B + tid] = hi1; shared[3B + tid] = hi2
        shared[4B + tid] = bad
    end
    sync_threads()
    s = Int32(B ÷ 2)
    while s >= Int32(1)
        if tid <= s
            @inbounds begin
                shared[tid] = min(shared[tid], shared[tid + s])
                shared[B + tid] = min(shared[B + tid], shared[B + tid + s])
                shared[2B + tid] = max(shared[2B + tid], shared[2B + tid + s])
                shared[3B + tid] = max(shared[3B + tid], shared[3B + tid + s])
                shared[4B + tid] = max(shared[4B + tid], shared[4B + tid + s])
            end
        end
        sync_threads()
        s ÷= Int32(2)
    end
    if tid == Int32(1)
        base = (blockIdx().x - Int32(1)) * Int32(4)
        @inbounds begin
            partial[base + 1] = shared[1]; partial[base + 2] = shared[B + 1]
            partial[base + 3] = shared[2B + 1]; partial[base + 4] = shared[3B + 1]
            invalid[blockIdx().x] = Int32(shared[4B + 1])
        end
    end
    return nothing
end

function bbox_reduce_scalar_kernel!(partial, invalid, Position, types, n::Int32,
                                    lo_init::T, hi_init::T, step, ::Val{3}) where {T}
    grid_build_needed(step) || return nothing
    i = Int64(thread_index())
    stride = Int64(blockDim().x) * Int64(gridDim().x)
    lo1 = lo_init; lo2 = lo_init; lo3 = lo_init
    hi1 = hi_init; hi2 = hi_init; hi3 = hi_init
    bad = zero(T)
    @inbounds while i <= n
        j = Int64(3) * (i - Int64(1)) + Int64(1)
        x = Position[j]; y = Position[j + Int64(1)]; z = Position[j + Int64(2)]
        if live_particle(types, i)
            bad = (isfinite(x) & isfinite(y) & isfinite(z)) ? bad : one(T)
            lo1 = min(lo1, x); lo2 = min(lo2, y); lo3 = min(lo3, z)
            hi1 = max(hi1, x); hi2 = max(hi2, y); hi3 = max(hi3, z)
        end
        i += stride
    end
    tid = threadIdx().x
    B = 256
    shared = CuStaticSharedArray(T, 7 * B)
    @inbounds begin
        shared[tid] = lo1; shared[B + tid] = lo2; shared[2B + tid] = lo3
        shared[3B + tid] = hi1; shared[4B + tid] = hi2; shared[5B + tid] = hi3
        shared[6B + tid] = bad
    end
    sync_threads()
    s = Int32(B ÷ 2)
    while s >= Int32(1)
        if tid <= s
            @inbounds begin
                shared[tid] = min(shared[tid], shared[tid + s])
                shared[B + tid] = min(shared[B + tid], shared[B + tid + s])
                shared[2B + tid] = min(shared[2B + tid], shared[2B + tid + s])
                shared[3B + tid] = max(shared[3B + tid], shared[3B + tid + s])
                shared[4B + tid] = max(shared[4B + tid], shared[4B + tid + s])
                shared[5B + tid] = max(shared[5B + tid], shared[5B + tid + s])
                shared[6B + tid] = max(shared[6B + tid], shared[6B + tid + s])
            end
        end
        sync_threads()
        s ÷= Int32(2)
    end
    if tid == Int32(1)
        base = (blockIdx().x - Int32(1)) * Int32(6)
        @inbounds begin
            partial[base + 1] = shared[1]; partial[base + 2] = shared[B + 1]
            partial[base + 3] = shared[2B + 1]; partial[base + 4] = shared[3B + 1]
            partial[base + 5] = shared[4B + 1]; partial[base + 6] = shared[5B + 1]
            invalid[blockIdx().x] = Int32(shared[6B + 1])
        end
    end
    return nothing
end

function bbox_reduce_pos4_kernel!(partial, invalid, Position, types, n::Int32,
                                  lo_init::T, hi_init::T, step) where {T}
    grid_build_needed(step) || return nothing
    i = Int64(thread_index())
    stride = Int64(blockDim().x) * Int64(gridDim().x)
    lo1 = lo_init; lo2 = lo_init; lo3 = lo_init
    hi1 = hi_init; hi2 = hi_init; hi3 = hi_init
    bad = zero(T)
    @inbounds while i <= n
        p = load_vec(Position, Int32(i))
        x = p[1]; y = p[2]; z = p[3]
        if live_particle(types, i)
            bad = (isfinite(x) & isfinite(y) & isfinite(z)) ? bad : one(T)
            lo1 = min(lo1, x); lo2 = min(lo2, y); lo3 = min(lo3, z)
            hi1 = max(hi1, x); hi2 = max(hi2, y); hi3 = max(hi3, z)
        end
        i += stride
    end
    tid = threadIdx().x
    B = 256
    shared = CuStaticSharedArray(T, 7 * B)
    @inbounds begin
        shared[tid] = lo1; shared[B + tid] = lo2; shared[2B + tid] = lo3
        shared[3B + tid] = hi1; shared[4B + tid] = hi2; shared[5B + tid] = hi3
        shared[6B + tid] = bad
    end
    sync_threads()
    s = Int32(B ÷ 2)
    while s >= Int32(1)
        if tid <= s
            @inbounds begin
                shared[tid] = min(shared[tid], shared[tid + s])
                shared[B + tid] = min(shared[B + tid], shared[B + tid + s])
                shared[2B + tid] = min(shared[2B + tid], shared[2B + tid + s])
                shared[3B + tid] = max(shared[3B + tid], shared[3B + tid + s])
                shared[4B + tid] = max(shared[4B + tid], shared[4B + tid + s])
                shared[5B + tid] = max(shared[5B + tid], shared[5B + tid + s])
                shared[6B + tid] = max(shared[6B + tid], shared[6B + tid + s])
            end
        end
        sync_threads()
        s ÷= Int32(2)
    end
    if tid == Int32(1)
        base = (blockIdx().x - Int32(1)) * Int32(6)
        @inbounds begin
            partial[base + 1] = shared[1]; partial[base + 2] = shared[B + 1]
            partial[base + 3] = shared[2B + 1]; partial[base + 4] = shared[3B + 1]
            partial[base + 5] = shared[4B + 1]; partial[base + 6] = shared[5B + 1]
            invalid[blockIdx().x] = Int32(shared[6B + 1])
        end
    end
    return nothing
end

function finish_grid_metadata_kernel!(grid_dev, state_dev, partial, invalid, nblocks::Int32,
                                      lo_init::T, hi_init::T, inv_cell,
                                      max_cells::Int64, capacity::Int64,
                                      fixed_grid::Bool, expansion, initialized::Bool, freeze_count,
                                      step, ::Val{2}, ::Val{R}, ::Val{Rx} = Val(R),
                                      ::Val{Sparse} = Val(false)) where {T, R, Rx, Sparse}
    tid = threadIdx().x
    if !grid_build_needed(step)
        if tid == Int32(1)
            store_grid_state!(state_dev, load_grid(grid_dev), GRID_NOT_NEEDED, step)
        end
        return nothing
    end
    lo1 = lo_init; lo2 = lo_init; hi1 = hi_init; hi2 = hi_init
    b = tid
    @inbounds while b <= nblocks
        base = (b - Int32(1)) * Int32(4)
        lo1 = min(lo1, partial[base + 1]); lo2 = min(lo2, partial[base + 2])
        hi1 = max(hi1, partial[base + 3]); hi2 = max(hi2, partial[base + 4])
        b += blockDim().x
    end
    B = 256
    shared = CuStaticSharedArray(T, 4 * B)
    @inbounds begin
        shared[tid] = lo1; shared[B + tid] = lo2
        shared[2B + tid] = hi1; shared[3B + tid] = hi2
    end
    sync_threads()
    s = Int32(B ÷ 2)
    while s >= Int32(1)
        if tid <= s
            @inbounds begin
                shared[tid] = min(shared[tid], shared[tid + s])
                shared[B + tid] = min(shared[B + tid], shared[B + tid + s])
                shared[2B + tid] = max(shared[2B + tid], shared[2B + tid + s])
                shared[3B + tid] = max(shared[3B + tid], shared[3B + tid + s])
            end
        end
        sync_threads()
        s ÷= Int32(2)
    end
    tid == Int32(1) || return nothing
    @inbounds for b in Int32(1):nblocks
        if invalid[b] != Int32(0)
            store_grid_state!(state_dev, load_grid(grid_dev), GRID_NONFINITE, step)
            return nothing
        end
    end
    bbox = (shared[1], shared[B + 1], shared[2B + 1], shared[3B + 1])
    write_grid_result!(grid_dev, state_dev, bbox, inv_cell, max_cells,
                       capacity, fixed_grid, expansion, initialized, step, Val(2), Val(R), frozen_count(freeze_count), Val(Rx))
    return nothing
end

function finish_grid_metadata_kernel!(grid_dev, state_dev, partial, invalid, nblocks::Int32,
                                      lo_init::T, hi_init::T, inv_cell,
                                      max_cells::Int64, capacity::Int64,
                                      fixed_grid::Bool, expansion, initialized::Bool, freeze_count,
                                      step, ::Val{3}, ::Val{R}, ::Val{Rx} = Val(R),
                                      ::Val{Sparse} = Val(false)) where {T, R, Rx, Sparse}
    tid = threadIdx().x
    if !grid_build_needed(step)
        if tid == Int32(1)
            store_grid_state!(state_dev, load_grid(grid_dev), GRID_NOT_NEEDED, step)
        end
        return nothing
    end
    lo1 = lo_init; lo2 = lo_init; lo3 = lo_init
    hi1 = hi_init; hi2 = hi_init; hi3 = hi_init
    b = tid
    @inbounds while b <= nblocks
        base = (b - Int32(1)) * Int32(6)
        lo1 = min(lo1, partial[base + 1]); lo2 = min(lo2, partial[base + 2]); lo3 = min(lo3, partial[base + 3])
        hi1 = max(hi1, partial[base + 4]); hi2 = max(hi2, partial[base + 5]); hi3 = max(hi3, partial[base + 6])
        b += blockDim().x
    end
    B = 256
    shared = CuStaticSharedArray(T, 6 * B)
    @inbounds begin
        shared[tid] = lo1; shared[B + tid] = lo2; shared[2B + tid] = lo3
        shared[3B + tid] = hi1; shared[4B + tid] = hi2; shared[5B + tid] = hi3
    end
    sync_threads()
    s = Int32(B ÷ 2)
    while s >= Int32(1)
        if tid <= s
            @inbounds begin
                shared[tid] = min(shared[tid], shared[tid + s])
                shared[B + tid] = min(shared[B + tid], shared[B + tid + s])
                shared[2B + tid] = min(shared[2B + tid], shared[2B + tid + s])
                shared[3B + tid] = max(shared[3B + tid], shared[3B + tid + s])
                shared[4B + tid] = max(shared[4B + tid], shared[4B + tid + s])
                shared[5B + tid] = max(shared[5B + tid], shared[5B + tid + s])
            end
        end
        sync_threads()
        s ÷= Int32(2)
    end
    tid == Int32(1) || return nothing
    @inbounds for b in Int32(1):nblocks
        if invalid[b] != Int32(0)
            store_grid_state!(state_dev, load_grid(grid_dev), GRID_NONFINITE, step)
            return nothing
        end
    end
    bbox = (shared[1], shared[B + 1], shared[2B + 1], shared[3B + 1],
            shared[4B + 1], shared[5B + 1])
    write_grid_result!(grid_dev, state_dev, bbox, inv_cell, max_cells,
                       capacity, fixed_grid, expansion, initialized, step, Val(3), Val(R), frozen_count(freeze_count), Val(Rx), Val(Sparse))
    return nothing
end

# One block scans 256 values (8 warps of 32 lanes) via intra-warp shuffles and
# an 8-element shared-memory warp-total scan (2 barriers, 32 B shared memory),
# stores the block totals, and writes either the exclusive or inclusive result.
# A second scan over the block totals supplies the offsets for all following blocks.
function scan_block_kernel!(out, input, sums, n::Int32, inclusive::Bool,
                            ::Val{ClearInput} = Val(false), zero_head = nothing, zero_count = nothing) where {ClearInput}
    tid = threadIdx().x
    i = (blockIdx().x - Int32(1)) * blockDim().x + tid
    if blockIdx().x == Int32(1) && tid == Int32(1)
        zero_head === nothing || (@inbounds zero_head[1] = Int32(0))
        zero_count === nothing || (@inbounds zero_count[1] = Int32(0))
    end
    value = Int32(0)
    if i <= n
        @inbounds value = input[i]
        if ClearInput
            @inbounds input[i] = Int32(0)
        end
    end
    tid0 = tid - Int32(1)
    lane = tid0 & Int32(31)
    warp = (tid0 >> Int32(5)) + Int32(1)
    mask = UInt32(0xffffffff)

    val = value
    up = CUDA.shfl_up_sync(mask, val, Int32(1))
    val = ifelse(lane >= Int32(1), val + up, val)
    up = CUDA.shfl_up_sync(mask, val, Int32(2))
    val = ifelse(lane >= Int32(2), val + up, val)
    up = CUDA.shfl_up_sync(mask, val, Int32(4))
    val = ifelse(lane >= Int32(4), val + up, val)
    up = CUDA.shfl_up_sync(mask, val, Int32(8))
    val = ifelse(lane >= Int32(8), val + up, val)
    up = CUDA.shfl_up_sync(mask, val, Int32(16))
    val = ifelse(lane >= Int32(16), val + up, val)

    nwarps = Int32(SCAN_THREADS ÷ 32)
    warp_sums = CuStaticSharedArray(Int32, SCAN_THREADS ÷ 32)
    if lane == Int32(31)
        @inbounds warp_sums[warp] = val
    end
    sync_threads()

    if warp == Int32(1)
        wval = lane < nwarps ? (@inbounds warp_sums[lane + Int32(1)]) : Int32(0)
        wsum = wval
        up = CUDA.shfl_up_sync(mask, wsum, Int32(1))
        wsum = ifelse(lane >= Int32(1), wsum + up, wsum)
        up = CUDA.shfl_up_sync(mask, wsum, Int32(2))
        wsum = ifelse(lane >= Int32(2), wsum + up, wsum)
        up = CUDA.shfl_up_sync(mask, wsum, Int32(4))
        wsum = ifelse(lane >= Int32(4), wsum + up, wsum)
        if lane < nwarps
            @inbounds warp_sums[lane + Int32(1)] = wsum - wval
        end
        if lane == nwarps - Int32(1)
            @inbounds sums[blockIdx().x] = wsum
        end
    end
    sync_threads()

    total = val + (@inbounds warp_sums[warp])
    if i <= n
        @inbounds out[i] = inclusive ? total : (total - value)
    end
    return nothing
end

const SCAN_OFFSET_THREADS = SCAN_THREADS ÷ 4

function scan_add_offsets_kernel!(out, offsets, n::Int32)
    base = (blockIdx().x - Int32(1)) * Int32(SCAN_THREADS) + (threadIdx().x - Int32(1)) * Int32(4) + Int32(1)
    base > n && return nothing
    @inbounds off = offsets[blockIdx().x]
    @inbounds for j in base:min(base + Int32(3), n)
        out[j] += off
    end
    return nothing
end
function scan_add_offsets_kernel!(out::CuDeviceArray{Int32, N, AS}, offsets, n::Int32) where {N, AS}
    base = (blockIdx().x - Int32(1)) * Int32(SCAN_THREADS) + (threadIdx().x - Int32(1)) * Int32(4) + Int32(1)
    base > n && return nothing
    @inbounds off = offsets[blockIdx().x]
    if base + Int32(3) <= n && (reinterpret(UInt, pointer(out)) & UInt(15)) == UInt(0)
        V = NTuple{4, VecElement{UInt32}}
        ptr = reinterpret(Core.LLVMPtr{V, AS}, pointer(out))
        idx4 = (base - Int32(1)) >>> Int32(2) + Int32(1)
        v = unsafe_load(ptr, idx4, Val(16))
        u = (VecElement(reinterpret(UInt32, reinterpret(Int32, v[1].value) + off)),
             VecElement(reinterpret(UInt32, reinterpret(Int32, v[2].value) + off)),
             VecElement(reinterpret(UInt32, reinterpret(Int32, v[3].value) + off)),
             VecElement(reinterpret(UInt32, reinterpret(Int32, v[4].value) + off)))
        unsafe_store!(ptr, u, idx4, Val(16))
    else
        @inbounds for j in base:min(base + Int32(3), n)
            out[j] += off
        end
    end
    return nothing
end

function scan_level!(ws::IntScanWorkspace, out, input, n::Int, level::Int, inclusive::Bool;
                     clear_input::Bool = false, zero_head = nothing, zero_count = nothing)
    n == 0 && return nothing
    blocks = cld(n, SCAN_THREADS)
    sums = ws.sums[level]
    if clear_input || zero_head !== nothing || zero_count !== nothing
        @cuda threads=SCAN_THREADS blocks=blocks scan_block_kernel!(out, input, sums,
                                                                    Int32(n), inclusive, Val(clear_input), zero_head, zero_count)
    else
        @cuda threads=SCAN_THREADS blocks=blocks scan_block_kernel!(out, input, sums,
                                                                    Int32(n), inclusive)
    end
    if blocks > 1
        offsets = ws.offsets[level]
        scan_level!(ws, offsets, sums, blocks, level + 1, false)
        @cuda threads=SCAN_OFFSET_THREADS blocks=blocks scan_add_offsets_kernel!(out, offsets, Int32(n))
    end
    return nothing
end

function scan_int32!(ws::IntScanWorkspace, out, input; inclusive::Bool = false,
                     clear_input::Bool = false, zero_head = nothing, zero_count = nothing)
    n = length(input)
    length(out) == n || throw(DimensionMismatch("scan input and output lengths differ"))
    n == 0 && return out
    ensure_scan_capacity!(ws, n)
    scan_level!(ws, out, input, n, 1, inclusive; clear_input, zero_head, zero_count)
    return out
end

# Cell of every particle and histogram of cell occupation.
function cellid_hist_kernel!(CellIDScratch, Counts, Position, types, InverseCutOff, gridarg, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        grid = load_grid(gridarg)
        # The corner margin cell is reserved for inactive particles. Pair loops
        # reject their type, including when a stencil touches this cell.
        c = live_particle(types, i) ? linear_cell(grid, cell_coords(Position[i], InverseCutOff)) : Int32(1)
        CellIDScratch[i] = c
        CUDA.atomic_add!(pointer(Counts, c), Int32(1))
    end
    return nothing
end

@inline function warp_emit_multi_cell!(MultiCells, MultiCellCount, emit::Bool, cell_idx::Int32)
    mask = CUDA.vote_ballot_sync(UInt32(0xffffffff), emit)
    if mask != UInt32(0)
        lane = (threadIdx().x - Int32(1)) & Int32(31)
        leader = Int32(trailing_zeros(mask))
        base = lane == leader ? CUDA.atomic_add!(pointer(MultiCellCount, 1), Int32(count_ones(mask))) : Int32(0)
        base = CUDA.shfl_sync(UInt32(0xffffffff), base, leader + Int32(1))
        if emit
            rank = Int32(count_ones(mask & ((UInt32(1) << lane) - UInt32(1))))
            @inbounds MultiCells[base + rank + Int32(1)] = cell_idx
        end
    end
    return nothing
end

# Counting sort scatter: every particle claims a slot inside its cell range.
# When `MultiCells !== nothing`, the unique particle that claims slot `k == 1`
# (the second particle in its cell) appends that cell index to `MultiCells`
# via warp-aggregated atomics, building a compact list of `count >= 2` cells
# with zero extra grid passes and up to 32x less atomic contention.
function scatter_kernel!(Perm, Counts, CellStart, CellIDScratch, MultiCells, MultiCellCount,
                         ::Val{SortInactive}, n::Int32) where {SortInactive}
    i = thread_index()
    emit = false
    c = Int32(0)
    if i <= n
        @inbounds begin
            c    = CellIDScratch[i]
            k    = CUDA.atomic_add!(pointer(Counts, c), Int32(1))
            slot = CellStart[c] + k + Int32(1)
            Perm[slot] = i
            emit = (MultiCells !== nothing) & (k == Int32(1)) & (SortInactive || c != Int32(1))
        end
    end
    MultiCells === nothing || warp_emit_multi_cell!(MultiCells, MultiCellCount, emit, c)
    return nothing
end

# Partitioned cell histogram into unified `Counts[1 : 2*ncells]`: Fluid
# particles bin into `1:ncells` and non-Fluid particles (Fixed/Moving/Floating/
# Frozen) bin into `(ncells+1):(2*ncells)`. Frozen particles always occupy cell 1
# of the wall partition.
function partitioned_cellid_hist_kernel!(CellIDScratch, Counts,
                                         Position, particle_types, freeze_types,
                                         InverseCutOff, gridarg, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        grid = load_grid(gridarg)
        t = particle_types[i]
        c = live_particle(freeze_types, i) ? linear_cell(grid, cell_coords(Position[i], InverseCutOff)) : Int32(1)
        CellIDScratch[i] = c
        idx = t == Fluid ? c : grid.ncells + c
        CUDA.atomic_add!(pointer(Counts, idx), Int32(1))
    end
    return nothing
end

# Partitioned scatter into unified `CellStart[1 : 2*ncells + 1]` (already
# shifted by `n_fluid = CellStart[ncells + 1]` via the single `2*ncells` prefix
# scan). Thread 1 also publishes `n_fluid_dev[1]`, eliminating a separate shift
# kernel. When `MultiCells !== nothing`, every fluid or wall cell with
# `count >= 2` appends its unified index `idx` once (`k == 1`) using warp-
# aggregated atomics.
function partitioned_scatter_kernel!(Perm, Counts, CellStart,
                                     CellIDScratch, particle_types, n_fluid_dev, gridarg,
                                     MultiCells, MultiCellCount, ::Val{SortInactive}, n::Int32) where {SortInactive}
    i = thread_index()
    emit = false
    idx = Int32(0)
    if i <= n
        @inbounds begin
            ncells = load_grid(gridarg).ncells
            i == Int32(1) && (n_fluid_dev[1] = CellStart[ncells + Int32(1)])
            c = CellIDScratch[i]
            is_fluid = particle_types[i] == Fluid
            idx = is_fluid ? c : ncells + c
            k = CUDA.atomic_add!(pointer(Counts, idx), Int32(1))
            Perm[CellStart[idx] + k + Int32(1)] = i
            emit = (MultiCells !== nothing) & (k == Int32(1)) & (is_fluid || SortInactive || c != Int32(1))
        end
    end
    MultiCells === nothing || warp_emit_multi_cell!(MultiCells, MultiCellCount, emit, idx)
    return nothing
end

@inline function insertion_sort_range!(Perm, lo::Int32, hi::Int32)
    @inbounds begin
        k = lo + Int32(1)
        while k <= hi
            v = Perm[k]
            m = k - Int32(1)
            while m >= lo && Perm[m] > v
                Perm[m + Int32(1)] = Perm[m]
                m -= Int32(1)
            end
            Perm[m + Int32(1)] = v
            k += Int32(1)
        end
    end
    return nothing
end

# In-place 32-lane warp-cooperative Batcher odd-even mergesort for crowded cells
# (`len > 32`). Every comparator sorts ascending, so out-of-range virtual
# sentinels are guaranteed no-ops and arbitrary non-power-of-two lengths sort
# in place without shared memory or integer division.
@inline function warp_oddeven_sort_range!(Perm, lo::Int32, hi::Int32, lane::Int32)
    n = hi - lo + Int32(1)
    p = Int32(1)
    sp = Int32(0)
    while p < n
        k = p
        sk = sp
        mask_2p = ~((p << Int32(1)) - Int32(1))
        while k >= Int32(1)
            j_start = k == p ? Int32(0) : k
            k_mask = k - Int32(1)
            sk1 = sk + Int32(1)
            idx = lane
            while true
                a = j_start + ((idx >> sk) << sk1) + (idx & k_mask)
                b = a + k
                b >= n && break
                if (a & mask_2p) == (b & mask_2p)
                    @inbounds begin
                        va = Perm[lo + a]
                        vb = Perm[lo + b]
                        if va > vb
                            Perm[lo + a] = vb
                            Perm[lo + b] = va
                        end
                    end
                end
                idx += Int32(32)
            end
            CUDA.sync_warp()
            k >>= Int32(1)
            sk -= Int32(1)
        end
        p <<= Int32(1)
        sp += Int32(1)
    end
    return nothing
end

# Sort only the compact list of cells with `count >= 2` (skipping empty and
# 1-particle cells completely). Small cells (`<= 32` particles) use fast per-
# thread insertion sort; crowded cells (`> 32` particles) are detected via
# `vote_ballot_sync` and sorted cooperatively by all 32 warp lanes.
function compact_cell_sort_kernel!(Perm, CellStart, MultiCells, MultiCellCount)
    t = thread_index()
    m = @inbounds MultiCellCount[1]
    valid = t <= m
    lo = Int32(1)
    hi = Int32(0)
    if valid
        @inbounds begin
            c = MultiCells[t]
            lo = CellStart[c] + Int32(1)
            hi = CellStart[c + Int32(1)]
        end
    end
    len = hi - lo + Int32(1)
    if valid && len >= Int32(2) && len <= Int32(32)
        insertion_sort_range!(Perm, lo, hi)
    end
    crowded = valid && len > Int32(32)
    mask = CUDA.vote_ballot_sync(UInt32(0xffffffff), crowded)
    if mask != UInt32(0)
        lane = (threadIdx().x - Int32(1)) & Int32(31)
        while mask != UInt32(0)
            owner = Int32(trailing_zeros(mask))
            mask &= mask - UInt32(1)
            c_lo = CUDA.shfl_sync(UInt32(0xffffffff), lo, owner + Int32(1))
            c_hi = CUDA.shfl_sync(UInt32(0xffffffff), hi, owner + Int32(1))
            warp_oddeven_sort_range!(Perm, c_lo, c_hi, lane)
        end
    end
    return nothing
end

# Insertion sort of the particle indices inside every cell. Retained for
# external callers (`GPUVariableResolutionDriver`).
function cell_sort_kernel!(Perm, CellStart, gridarg, first_cell::Int32 = Int32(1))
    grid = load_grid(gridarg)
    c = thread_index()
    (c < first_cell || c > grid.ncells) && return nothing
    @inbounds begin
        lo = CellStart[c] + Int32(1)
        hi = CellStart[c + Int32(1)]
        insertion_sort_range!(Perm, lo, hi)
    end
    return nothing
end

@inline _gather_copy!(dst, src, i, old) = store_vec!(dst, i, load_vec(src, old))
@inline function _gather_copy!(dst::CuDeviceArray{VelRho{3, Float32}, N, AS},
                               src::CuDeviceArray{VelRho{3, Float32}, N, AS}, i, old) where {N, AS}
    vr = load_vel_rho(src, old)
    store_vel_rho!(dst, i, vr.vel, vr.rho)
    return nothing
end
@inline function _gather_copy!(dst::CuDeviceArray{VelRhoP{2, Float32}, N, AS},
                               src::CuDeviceArray{VelRhoP{2, Float32}, N, AS}, i, old) where {N, AS}
    V = NTuple{4, VecElement{UInt32}}
    v = unsafe_load(reinterpret(Core.LLVMPtr{V, AS}, pointer(src)), old, Val(16))
    unsafe_store!(reinterpret(Core.LLVMPtr{V, AS}, pointer(dst)), v, i, Val(16))
    return nothing
end
@inline function _gather_copy!(dst::CuDeviceArray{Pos4{3, Float32}, N, AS},
                               src::CuDeviceArray{Pos4{3, Float32}, N, AS}, i, old) where {N, AS}
    V = NTuple{4, VecElement{UInt32}}
    v = unsafe_load(reinterpret(Core.LLVMPtr{V, AS}, pointer(src)), old, Val(16))
    unsafe_store!(reinterpret(Core.LLVMPtr{V, AS}, pointer(dst)), v, i, Val(16))
    return nothing
end
@inline function _gather_copy!(dst::CuDeviceArray{AccRate{3, Float32}, N, AS},
                               src::CuDeviceArray{AccRate{3, Float32}, N, AS}, i, old) where {N, AS}
    V = NTuple{4, VecElement{UInt32}}
    v = unsafe_load(reinterpret(Core.LLVMPtr{V, AS}, pointer(src)), old, Val(16))
    unsafe_store!(reinterpret(Core.LLVMPtr{V, AS}, pointer(dst)), v, i, Val(16))
    return nothing
end

@inline gather_fields!(i, old, ::Tuple{}, ::Tuple{}) = nothing
@inline function gather_fields!(i, old, srcs::Tuple, dsts::Tuple)
    _gather_copy!(dsts[1], srcs[1], i, old)
    gather_fields!(i, old, Base.tail(srcs), Base.tail(dsts))
end

"""
Permute every array in `srcs` into the matching array of `dsts` following
`perm` (`dst[i] = src[perm[i]]`). One launch for all fields.
"""
function gather_kernel!(perm, srcs::Tuple, dsts::Tuple, n::Int32, cell_overflow = nothing)
    i = thread_index()
    if cell_overflow !== nothing && i <= Int32(length(cell_overflow))
        @inbounds cell_overflow[i] = UInt32(0)
    end
    i > n && return nothing
    @inbounds old = perm[i]
    gather_fields!(i, old, srcs, dsts)
    return nothing
end

# Stream compaction: flag the non-zero entries, rank them with an inclusive
# scan and scatter every flagged index to its rank.
function nonzero_flag_kernel!(flags, x, predicate, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds flags[i] = Int32(predicate(x[i]))
    return nothing
end

function compact_kernel!(out, flags, ranks, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds flagged = flags[i] != Int32(0)
    if flagged
        # bounds checked on purpose: a rank beyond `out` means the caller's
        # count of non-zero entries is wrong
        @inbounds r = ranks[i]
        out[r] = i
    end
    return nothing
end

#---------------------------------------------------------------
# 3D Morton encoding, GPU 8-bit LSB radix sort & sparse brick rebuild kernels
#---------------------------------------------------------------

@inline function _part1by2_u64(n::UInt32)
    x = UInt64(n) & UInt64(0x001fffff)
    x = (x | (x << 32)) & UInt64(0x001f00000000ffff)
    x = (x | (x << 16)) & UInt64(0x001f0000ff0000ff)
    x = (x | (x << 8))  & UInt64(0x100f00f00f00f00f)
    x = (x | (x << 4))  & UInt64(0x10c30c30c30c30c3)
    x = (x | (x << 2))  & UInt64(0x1249249249249249)
    return x
end

"""
    morton3d_u64(x, y, z) -> UInt64

Interleave the low 21 bits of nonnegative coordinates `(x, y, z)` into a 63-bit
3D Morton (Z-order) key.
"""
@inline morton3d_u64(x::UInt32, y::UInt32, z::UInt32) =
    _part1by2_u64(x) | (_part1by2_u64(y) << 1) | (_part1by2_u64(z) << 2)
@inline morton3d_u64(x::Integer, y::Integer, z::Integer) =
    morton3d_u64(UInt32(x), UInt32(y), UInt32(z))

function radix_hist_kernel!(block_hist, keys, shift::Int32, n::Int32, nblocks::Int32)
    tid = threadIdx().x
    shared = CuStaticSharedArray(Int32, 256)
    @inbounds shared[tid] = Int32(0)
    sync_threads()
    i = (blockIdx().x - Int32(1)) * Int32(256) + tid
    if i <= n
        @inbounds bucket = unsafe_trunc(Int32, (keys[i] >> reinterpret(UInt32, shift)) & UInt64(0xff))
        CUDA.atomic_add!(pointer(shared, bucket + Int32(1)), Int32(1))
    end
    sync_threads()
    @inbounds block_hist[(tid - Int32(1)) * nblocks + blockIdx().x] = shared[tid]
    return nothing
end

function radix_scatter_kernel!(keys_out, vals_out, keys_in, vals_in, block_offsets,
                               shift::Int32, n::Int32, nblocks::Int32)
    tid = threadIdx().x
    lane = (tid - Int32(1)) & Int32(31)
    warp = (tid - Int32(1)) >> Int32(5)
    warp_counts = CuStaticSharedArray(UInt8, 8 * 256)
    @inbounds for k in Int32(0):Int32(7)
        warp_counts[tid + k * Int32(256)] = UInt8(0)
    end
    sync_threads()

    i = (blockIdx().x - Int32(1)) * Int32(256) + tid
    valid = i <= n
    key = valid ? (@inbounds keys_in[i]) : UInt64(0)
    val = valid ? (@inbounds vals_in[i]) : Int32(0)
    bucket = valid ? UInt32((key >> shift) & UInt64(0xff)) : UInt32(0)

    # All 32 warp lanes participate unconditionally in 8-bit ballot matching to
    # compute exact intra-warp bucket membership and stable rank without atomics.
    same = CUDA.vote_ballot_sync(UInt32(0xffffffff), valid)
    for b in Int32(0):Int32(7)
        bit_set = ((bucket >> b) & UInt32(1)) != UInt32(0)
        ballot = CUDA.vote_ballot_sync(UInt32(0xffffffff), bit_set)
        same &= ifelse(bit_set, ballot, ~ballot)
    end
    lane_rank = Int32(0)
    if valid
        lane_rank = Int32(count_ones(same & ((UInt32(1) << lane) - UInt32(1))))
        if lane_rank == Int32(0)
            @inbounds warp_counts[warp * Int32(256) + Int32(bucket) + Int32(1)] = UInt8(count_ones(same))
        end
    end
    sync_threads()

    if valid
        b_idx = Int32(bucket) + Int32(1)
        prefix = Int32(0)
        @inbounds for w in Int32(0):(warp - Int32(1))
            prefix += Int32(warp_counts[w * Int32(256) + b_idx])
        end
        @inbounds dst = block_offsets[Int32(bucket) * nblocks + blockIdx().x] + prefix + lane_rank + Int32(1)
        @inbounds keys_out[dst] = key
        @inbounds vals_out[dst] = val
    end
    return nothing
end

"""
    morton_radix_sort!(keys_a, vals_a, keys_b, vals_b, block_hist, block_offsets, scan_ws, n, max_dim) -> (keys, vals)

Stable GPU 8-bit LSB radix sort of `n` `(UInt64, Int32)` pairs keyed by 3D
Morton codes whose axis coordinates lie in `0:(max_dim - 1)`. Returns the pair
of buffers holding the sorted output (`(keys_a, vals_a)` or `(keys_b, vals_b)`).
"""
function morton_radix_sort!(keys_a::CuVector{UInt64}, vals_a::CuVector{Int32},
                            keys_b::CuVector{UInt64}, vals_b::CuVector{Int32},
                            block_hist::CuVector{Int32}, block_offsets::CuVector{Int32},
                            scan_ws::IntScanWorkspace, n::Int, max_dim::Int;
                            extra_bits::Int = 0)
    n <= 1 && return keys_a, vals_a
    axis_bits = max_dim <= 1 ? 1 : (32 - leading_zeros(UInt32(max_dim - 1)))
    total_bits = min(63, 3 * axis_bits + extra_bits)
    n_passes = cld(total_bits, 8)
    nblocks = cld(n, SORT_THREADS)
    hist_len = 256 * nblocks
    ensure_scan_capacity!(scan_ws, hist_len)

    ka, va, kb, vb = keys_a, vals_a, keys_b, vals_b
    for pass in 0:(n_passes - 1)
        shift = Int32(8 * pass)
        @cuda threads=SORT_THREADS blocks=nblocks radix_hist_kernel!(
            block_hist, ka, shift, Int32(n), Int32(nblocks))
        scan_int32!(scan_ws, view(block_offsets, 1:hist_len), view(block_hist, 1:hist_len); inclusive = false)
        @cuda threads=SORT_THREADS blocks=nblocks radix_scatter_kernel!(
            kb, vb, ka, va, block_offsets, shift, Int32(n), Int32(nblocks))
        ka, kb = kb, ka
        va, vb = vb, va
    end
    return ka, va
end

function mark_bricks_kernel!(dir, Perm, CellIDScratch, Position, types, particle_types, inv_cell,
                             borig::NTuple{3, Int32}, bdims::NTuple{3, Int32},
                             ::Val{R}, ::Val{Rx}, n::Int32) where {R, Rx}
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        if !live_particle(types, i)
            Perm[i] = Int32(0)
            CellIDScratch[i] = Int32(0)
            return nothing
        end
        Sx = brick_shift_x(Val(Rx))
        Sy = brick_shift_yz(Val(R))
        Bx = brick_dim_x(Val(Rx))
        By = brick_dim_yz(Val(R))
        cg = cell_coords(Position[i], inv_cell)
        bx = cg[1] >> Sx; lx = cg[1] & (Bx - Int32(1))
        by = cg[2] >> Sy; ly = cg[2] & (By - Int32(1))
        bz = cg[3] >> Sy; lz = cg[3] & (By - Int32(1))
        lbx = clamp(bx - borig[1], Int32(1), bdims[1] - Int32(2))
        lby = clamp(by - borig[2], Int32(1), bdims[2] - Int32(2))
        lbz = clamp(bz - borig[3], Int32(1), bdims[3] - Int32(2))
        d_idx = Int32(1) + lbx + bdims[1] * (lby + bdims[2] * lbz)
        Perm[i] = d_idx
        CellIDScratch[i] = lx + ((ly + By * lz) << Sx)
        if particle_types === nothing
            if dir[d_idx] == Int32(0)
                dir[d_idx] = Int32(3)
            end
        else
            bit = particle_types[i] == Fluid ? Int32(1) : Int32(2)
            if (dir[d_idx] & bit) == Int32(0)
                CUDA.atomic_or!(pointer(dir, d_idx), bit)
            end
        end
    end
    return nothing
end

function dir_occupied_flags_kernel!(dir_ranks, dir, n_dir::Int32)
    d_idx = thread_index()
    d_idx > n_dir && return nothing
    @inbounds dir_ranks[d_idx] = Int32(dir[d_idx] != Int32(0))
    return nothing
end

function compact_active_bricks_kernel!(keys_out, vals_out, dir, dir_ranks,
                                       bdims::NTuple{3, Int32}, n_dir::Int32,
                                       borig::NTuple{3, Int32} = (Int32(0), Int32(0), Int32(0)),
                                       zone_split = nothing)
    d_idx = thread_index()
    d_idx > n_dir && return nothing
    @inbounds begin
        flags = dir[d_idx]
        if flags != Int32(0)
            rank = dir_ranks[d_idx]
            c0  = reinterpret(UInt32, d_idx - Int32(1))
            bd1 = reinterpret(UInt32, bdims[1])
            bd2 = reinterpret(UInt32, bdims[2])
            t   = Base.udiv_int(c0, bd1)
            lbx = c0 - t * bd1
            lbz = Base.udiv_int(t, bd2)
            lby = t - lbz * bd2
            mkey = morton3d_u64(lbx, lby, lbz)
            if zone_split !== nothing
                axis_z, is_left_z, int_lim, halo_lim, zshift = zone_split
                lb = axis_z == Int32(1) ? reinterpret(Int32, lbx) :
                     (axis_z == Int32(2) ? reinterpret(Int32, lby) : reinterpret(Int32, lbz))
                bc = borig[axis_z] + lb
                zone = if is_left_z
                    bc < int_lim ? UInt64(0) : (bc <= halo_lim ? UInt64(1) : UInt64(2))
                else
                    bc > int_lim ? UInt64(0) : (bc >= halo_lim ? UInt64(1) : UInt64(2))
                end
                mkey = (zone << zshift) | mkey
            end
            keys_out[rank] = mkey
            vals_out[rank] = (flags << Int32(28)) | d_idx
        end
    end
    return nothing
end

function assign_bricks_kernel!(dir, coords, sorted_vals, borig::NTuple{3, Int32},
                               bdims::NTuple{3, Int32}, n_bricks::Int32)
    b = thread_index()
    b > n_bricks && return nothing
    @inbounds begin
        packed = sorted_vals[b]
        d_idx = packed & Int32(0x0fffffff)
        flags = packed >> Int32(28)
        encoded = b |
            ifelse((flags & Int32(1)) != Int32(0), BRICK_FLUID_BIT, Int32(0)) |
            ifelse((flags & Int32(2)) != Int32(0), BRICK_WALL_BIT, Int32(0))
        dir[d_idx] = encoded
        c0  = reinterpret(UInt32, d_idx - Int32(1))
        bd1 = reinterpret(UInt32, bdims[1])
        bd2 = reinterpret(UInt32, bdims[2])
        t   = Base.udiv_int(c0, bd1)
        lbx = reinterpret(Int32, c0 - t * bd1)
        lbz = Base.udiv_int(t, bd2)
        lby = reinterpret(Int32, t - lbz * bd2)
        coords[b] = (borig[1] + lbx, borig[2] + lby, borig[3] + reinterpret(Int32, lbz))
    end
    return nothing
end

function sparse_hist_kernel!(CellIDScratch, Counts, Perm, dir, ::Val{R}, ::Val{Rx}, n::Int32) where {R, Rx}
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        d_idx = Perm[i]
        slot = if d_idx == Int32(0)
            Int32(1)
        else
            b = dir[d_idx] & BRICK_ID_MASK
            Int32(2) + ((b - Int32(1)) << brick_vol_shift(Val(R), Val(Rx))) + CellIDScratch[i]
        end
        CellIDScratch[i] = slot
        CUDA.atomic_add!(pointer(Counts, slot), Int32(1))
    end
    return nothing
end

function sparse_partitioned_hist_kernel!(CellIDScratch, Counts, Perm, dir, particle_types,
                                         n_slots::Int32, ::Val{R}, ::Val{Rx}, n::Int32) where {R, Rx}
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        d_idx = Perm[i]
        slot = if d_idx == Int32(0)
            Int32(1)
        else
            b = dir[d_idx] & BRICK_ID_MASK
            Int32(2) + ((b - Int32(1)) << brick_vol_shift(Val(R), Val(Rx))) + CellIDScratch[i]
        end
        CellIDScratch[i] = slot
        idx = particle_types[i] == Fluid ? slot : n_slots + slot
        CUDA.atomic_add!(pointer(Counts, idx), Int32(1))
    end
    return nothing
end

function ensure_brick_dir_capacity!(ws::CellListWorkspace, n_dir::Integer)
    sp = ws.sparse
    sp === nothing && return nothing
    limit = sparse_max_dir_entries(ws)
    1 <= n_dir <= limit ||
        throw(ArgumentError("sparse brick directory size must be between 1 and $limit, got $n_dir"))
    if sp.dir_capacity < n_dir
        old_cap = sp.dir_capacity
        new_cap = min(limit, max(Int(n_dir), max(old_cap + 1, (3 * old_cap) ÷ 2)))
        dir = CuVector{Int32}(undef, new_cap)
        ranks = CuVector{Int32}(undef, new_cap)
        ensure_scan_capacity!(ws.scan_ws, new_cap)
        old_dir, old_ranks = sp.dir, sp.dir_ranks
        sp.dir_capacity = new_cap
        sp.dir, sp.dir_ranks = dir, ranks
        ws.generation += 1
        ws.capacity_growths += 1
        CUDA.unsafe_free!(old_dir)
        CUDA.unsafe_free!(old_ranks)
    end
    return nothing
end

function ensure_brick_pool_capacity!(ws::CellListWorkspace{D, T, R, Rx}, n_bricks::Integer) where {D, T, R, Rx}
    sp = ws.sparse
    sp === nothing && return nothing
    n_bricks <= 0 && return nothing
    if sp.brick_capacity < n_bricks
        old_cap = sp.brick_capacity
        new_cap = max(Int(n_bricks), max(old_cap + 1, (3 * old_cap) ÷ 2))
        rblocks = max(1, cld(new_cap, SORT_THREADS))
        coords = CuVector{NTuple{D, Int32}}(undef, new_cap)
        ka = CuVector{UInt64}(undef, new_cap)
        kb = CuVector{UInt64}(undef, new_cap)
        va = CuVector{Int32}(undef, new_cap)
        vb = CuVector{Int32}(undef, new_cap)
        rh = CuVector{Int32}(undef, 256 * rblocks)
        ro = CuVector{Int32}(undef, 256 * rblocks)
        ensure_scan_capacity!(ws.scan_ws, 256 * rblocks)
        old = (sp.coords, sp.morton_keys_a, sp.morton_keys_b, sp.morton_vals_a, sp.morton_vals_b,
               sp.radix_hist, sp.radix_offsets)
        sp.brick_capacity = new_cap
        sp.coords = coords
        sp.morton_keys_a, sp.morton_keys_b = ka, kb
        sp.morton_vals_a, sp.morton_vals_b = va, vb
        sp.radix_hist, sp.radix_offsets = rh, ro
        ws.generation += 1
        ws.capacity_growths += 1
        foreach(CUDA.unsafe_free!, old)
    end
    return nothing
end

#---------------------------------------------------------------
# Host driver
#---------------------------------------------------------------

function ensure_capacity!(ws::CellListWorkspace, ncells::Integer)
    index_limit = ws.partitioned ? (CELL_INDEX_LIMIT ÷ 2) : CELL_INDEX_LIMIT
    1 <= ncells <= min(ws.max_cells, index_limit) ||
        throw(ArgumentError("cell capacity must be between 1 and $(min(ws.max_cells, index_limit)), got $ncells"))
    actual_capacity = ws.partitioned ? (length(ws.Counts) ÷ 2) : length(ws.Counts)
    if ws.cell_capacity < ncells || actual_capacity < ncells
        old_capacity = min(ws.cell_capacity, actual_capacity)
        new_capacity = min(index_limit, max(Int(ncells), max(old_capacity + 1, (3 * old_capacity) ÷ 2)))
        total_cells = ws.partitioned ? 2 * new_capacity : new_capacity
        # The caller has synchronized the previous users. Allocate replacements
        # before releasing the current buffers so allocation failure is safe.
        cell_start = CuVector{Int32}(undef, total_cells + 1)
        counts = CuVector{Int32}(undef, total_cells)
        ensure_scan_capacity!(ws.scan_ws, max(length(ws.Perm), total_cells))
        old_start, old_counts = ws.CellStart, ws.Counts
        ws.cell_capacity = new_capacity
        ws.CellStart, ws.Counts = cell_start, counts
        ws.WallCellStart = WallCellStartView(cell_start, ws.grid_dev, ws.partitioned ? new_capacity + 1 : 0)
        if !isempty(ws.WallRowMask)
            old_mask = ws.WallRowMask
            ws.WallRowMask = CuVector{eltype(old_mask)}(undef, new_capacity)
            CUDA.unsafe_free!(old_mask)
        end
        if ws.sparse !== nothing
            ws.sparse.WallCellStart = WallCellStartView(cell_start, ws.sparse.meta_dev, ws.partitioned ? new_capacity + 1 : 0)
        end
        ws.generation += 1
        ws.capacity_growths += 1
        CUDA.unsafe_free!(old_start)
        CUDA.unsafe_free!(old_counts)
    end
    return nothing
end

function grid_build_error(ws::CellListWorkspace, state::GridBuildState)
    status = state.status
    if status == GRID_NONFINITE
        error("Non-finite particle position encountered while building the cell list.")
    elseif status == GRID_COORD_OVERFLOW
        error("Particle position is outside the representable cell-coordinate range while building the cell list.")
    elseif status == GRID_CELL_OVERFLOW
        error("Cell grid dimensions or cell count overflow the Int32 cell-list index range.")
    elseif status == GRID_MAX_CELLS
        error("Cell grid would need more than the allowed $(ws.max_cells) cells. " *
              "A particle probably escaped the domain. Increase `GPUMaxCells` if this is expected.")
    elseif status == GRID_FIXED_BOUNDS
        error("A particle crossed a locked side of the fixed cell grid. " *
              "Enable that side in `GPUGridExpansion` (workspace `expansion`) or use the dynamic grid.")
    end
    error("Unknown device cell-grid status $(status).")
end

"""
    prepare_cell_grid!(ws, Position, InverseCutOff; step = nothing)

Launch the device bounding-box reduction and grid calculation. No host data is
read here. With `step`, preparation runs only when the timestep stop flag asks
for a rebuild and publishes the status/header into its existing integer state.
Fixed grids retain their bounds and grow only on enabled sides. With the
driver's `freeze_state`, escaped particles become inactive before the bounds
reduction. `Perm[1:newly_frozen]` records their original indices until sorting
or compaction reuses that scratch. Frozen entries use the corner margin bin;
interactions explicitly exclude them.
"""
function prepare_cell_grid!(ws::CellListWorkspace{D, T, R, Rx},
                            Position::AbstractVector{SVector{D, T}}, InverseCutOff;
                            step::Union{Nothing, StepState} = nothing, freeze_state = nothing,
                            periodic_state = nothing) where {D, T, R, Rx}
    n = length(Position)
    1 <= n <= CELL_INDEX_LIMIT || error("The cell-list particle count must be between 1 and $CELL_INDEX_LIMIT.")
    n == length(ws.Perm) || throw(DimensionMismatch("positions and cell-list workspace particle counts differ"))
    ws.frozen_total == 0 || freeze_state !== nothing ||
        throw(ArgumentError("A workspace with frozen particles requires particle state; use rebuild_cell_list! with GPU particles."))
    ws.grid_prepared = false
    inv_cell = bin_scale(CellGrid{D, R, Rx}(), InverseCutOff)
    if ws.periodicity !== nothing
        periodic_min_span(ws.periodicity) > 2 / InverseCutOff ||
            throw(ArgumentError("Periodic interval must exceed twice the kernel support radius"))
        @cuda threads=256 blocks=cld(n, 256) periodic_wrap_kernel!(Position, ws.periodicity, step, periodic_state, Int32(n))
        if periodic_state !== nothing && periodic_state.floating !== nothing
            body = periodic_state.floating
            @cuda threads=256 blocks=cld(Int(body.nbodies), 256) periodic_wrap_bodies_kernel!(body, ws.periodicity, step)
        end
    end
    ws.freeze_count === nothing || fill!(ws.freeze_count, Int32(0))
    if ws.fixed_grid && ws.grid_initialized && freeze_state !== nothing && scale_valid(inv_cell)
        if freeze_state.body !== nothing
            @cuda threads=256 blocks=cld(n, 256) mark_frozen_bodies_kernel!(
                Position, freeze_state.types, freeze_state.groups, freeze_state.body,
                freeze_state.frozen_bodies, ws.grid, inv_cell, ws.expansion, step, Int32(n))
        end
        # Perm is idle until histogram/scatter. Consume event indices before the
        # next rebuild or compaction reuses it; no per-particle event buffer.
        @cuda threads=256 blocks=cld(n, 256) freeze_particles_kernel!(Position, freeze_state,
            ws.Perm, ws.freeze_count, ws.grid, inv_cell, ws.expansion, step, Int32(n))
        # Batches end at accepted full states, including STOP_OUTPUT. A crossing
        # forces a rebuild now so an output cannot publish an unfrozen escape.
        step === nothing || @cuda threads=1 blocks=1 finish_freeze_kernel!(ws.freeze_count, step)
    end
    types = freeze_state === nothing ? nothing : freeze_state.types
    lo = T(Inf)
    hi = T(-Inf)
    if Position isa CuPos4PosView{3, Float32}
        @cuda threads=256 blocks=ws.bbox_ws.nblocks bbox_reduce_pos4_kernel!(
            ws.bbox_ws.partial, ws.bbox_ws.invalid, Position, types, Int32(n), lo, hi, step)
    else
        PositionScalar = reinterpret(T, Position)
        @cuda threads=256 blocks=ws.bbox_ws.nblocks bbox_reduce_scalar_kernel!(
            ws.bbox_ws.partial, ws.bbox_ws.invalid, PositionScalar, types, Int32(n), lo, hi, step, Val(D))
    end
    sparse_flag = ws.sparse !== nothing
    max_limit = sparse_flag ? Int64(sparse_max_dir_entries(ws)) :
        Int64(ws.partitioned ? min(ws.max_cells, CELL_INDEX_LIMIT ÷ 2) : ws.max_cells)
    cap_limit = sparse_flag ? Int64(ws.sparse.dir_capacity) : Int64(ws.cell_capacity)
    @cuda threads=256 blocks=1 finish_grid_metadata_kernel!(
        ws.grid_dev, ws.grid_state_dev, ws.bbox_ws.partial, ws.bbox_ws.invalid,
        Int32(ws.bbox_ws.nblocks), lo, hi, inv_cell,
        max_limit, cap_limit, ws.fixed_grid, ws.expansion, ws.grid_initialized, ws.freeze_count, step, Val(D), Val(R), Val(Rx), Val(sparse_flag))
    return nothing
end

"""
    sync_cell_grid!(ws) -> Bool

Copy and consume the one-element device grid status after a standalone
preparation launch. This adds a dedicated synchronization; the simulation
driver instead uses `consume_cell_grid!` after its necessary timestep readback.
"""
function sync_cell_grid!(ws::CellListWorkspace{D, T, R, Rx}) where {D, T, R, Rx}
    copyto!(ws.grid_state_host, ws.grid_state_dev)
    ws.grid_status_readbacks += 1
    state = @inbounds ws.grid_state_host[1]
    return consume_cell_grid!(ws, state)
end

function consume_cell_grid!(ws::CellListWorkspace, state::GridBuildState)
    ws.grid_prepared = false
    ws.newly_frozen = 0
    status = state.status
    status == GRID_NOT_NEEDED && return false
    if status == GRID_OK || status == GRID_CAPACITY
        if ws.sparse !== nothing
            n_dir = Int(state.grid.ncells)
            1 <= n_dir <= sparse_max_dir_entries(ws) ||
                error("The prepared sparse brick directory has an invalid entry count.")
            (status == GRID_CAPACITY || n_dir > ws.sparse.dir_capacity) && ensure_brick_dir_capacity!(ws, n_dir)
            n_dir <= ws.sparse.dir_capacity || error("The prepared sparse brick directory exceeds the allocated capacity.")
        else
            1 <= Int(state.grid.ncells) <= min(ws.max_cells, CELL_INDEX_LIMIT) ||
                error("The prepared cell grid has an invalid cell count.")
            status == GRID_CAPACITY && ensure_capacity!(ws, Int(state.grid.ncells))
            Int(state.grid.ncells) <= ws.cell_capacity || error("The prepared cell grid exceeds the allocated capacity.")
        end
        ws.grid = state.grid
        ws.grid_initialized = true
        ws.newly_frozen = Int(state.nfrozen)
        ws.frozen_total += ws.newly_frozen
        ws.grid_prepared = true
        return true
    end
    grid_build_error(ws, state)
end

"""
    consume_cell_grid!(ws, host_step_integers) -> Bool

Validate and consume the header returned by the existing timestep readback,
updating host geometry and growing capacity before histogram/scatter launches.
The caller must have completed `readback!(step)` after conditional preparation.
This function does not transfer data or synchronize the device. Capacity
growth changes `generation`; callers must invalidate their captured graphs.
"""
function consume_cell_grid!(ws::CellListWorkspace{D, T, R, Rx}, ih::AbstractVector{Int32}) where {D, T, R, Rx}
    length(ih) >= I_GRID_FROZEN || throw(DimensionMismatch("the timestep header has no cell-grid state"))
    origin = ntuple(d -> ih[I_GRID_ORIGIN + d - 1], Val(D))
    dims = ntuple(d -> ih[I_GRID_DIMS + d - 1], Val(D))
    grid = CellGrid{D, R, Rx}(origin, dims, ih[I_GRID_NCELLS])
    return consume_cell_grid!(ws, GridBuildState{D, R, Rx}(grid, ih[I_GRID_STATUS], ih[I_GRID_FROZEN]))
end

"""
    update_cell_list!(ws, Position, InverseCutOff, srcs, dsts; prepared = false) -> grid

Rebuild the cell list from `Position` (device array) and reorder the arrays
in `srcs` into `dsts` by cell. `srcs`/`dsts` are tuples of device arrays of
equal length; the caller is expected to swap them afterwards. The sorted
cell id of every particle is written to `dsts[end]` when `srcs[end]` is the
workspace scratch cell id array, so include `(ws.CellIDScratch => CellID)`
as the last pair. `InverseCutOff` is used in its own precision (the working
precision), so positions of a higher precision are binned exactly like the
ghost nodes in the kernels.

With `prepared = true`, the caller has already prepared and consumed a valid
grid header, so no dedicated grid-status synchronization is performed. The
enqueue phase can be captured with fixed grid dimensions and stable buffers;
conditional preparation and host capacity growth remain outside that capture.
`sort_inactive = false` skips the deterministic insertion sort of reserved
cell one. Only inactive particles occupy that margin cell; their order becomes
unspecified while every active cell retains its deterministic sort. This is
useful for drivers with a large dormant particle pool. The default is `true`.
"""
@inline function _build_wall_row_mask!(WallRowMask, WallCellStart, grid::CellGrid{2, R, Rx}, c::Int32) where {R, Rx}
    M = eltype(WallRowMask)
    n1 = grid.dims[1]
    n2 = grid.dims[2]
    r = Int32(R)
    rx = Int32(Rx)
    cx, cy = local_coords(grid, c)
    if cx < rx || cx >= n1 - rx || cy < r || cy >= n2 - r
        @inbounds WallRowMask[c] = zero(M)
        return nothing
    end
    WallStart = resolve_wall_cell_start(WallCellStart, grid)
    @inbounds wfz = WallStart[Int32(2)]
    mask = zero(M)
    bit = one(M)
    @inbounds for dy in -r:r
        row0 = c + dy * n1 - rx
        wlo = row0 == Int32(1) ? wfz : WallStart[row0]
        whi = WallStart[row0 + Int32(2) * rx + Int32(1)]
        if whi > wlo
            mask |= bit
        end
        bit <<= 1
    end
    @inbounds WallRowMask[c] = mask
    return nothing
end

@inline function _build_wall_row_mask!(WallRowMask, WallCellStart, grid::CellGrid{3, R, Rx}, c::Int32) where {R, Rx}
    M = eltype(WallRowMask)
    n1 = grid.dims[1]
    n2 = grid.dims[2]
    n3 = grid.dims[3]
    r = Int32(R)
    rx = Int32(Rx)
    cx, cy, cz = local_coords(grid, c)
    if cx < rx || cx >= n1 - rx || cy < r || cy >= n2 - r || cz < r || cz >= n3 - r
        @inbounds WallRowMask[c] = zero(M)
        return nothing
    end
    n12 = n1 * n2
    WallStart = resolve_wall_cell_start(WallCellStart, grid)
    @inbounds wfz = WallStart[Int32(2)]
    mask = zero(M)
    bit = one(M)
    @inbounds for dz in -r:r
        plane0 = c + dz * n12 - rx
        for dy in -r:r
            row0 = plane0 + dy * n1
            wlo = row0 == Int32(1) ? wfz : WallStart[row0]
            whi = WallStart[row0 + Int32(2) * rx + Int32(1)]
            if whi > wlo
                mask |= bit
            end
            bit <<= 1
        end
    end
    @inbounds WallRowMask[c] = mask
    return nothing
end

@inline function _build_wall_row_mask!(WallRowMask, WallCellStart, grid::YMajorCellGrid{R, Rx}, c::Int32) where {R, Rx}
    M = eltype(WallRowMask)
    n1 = grid.dims[1]
    n2 = grid.dims[2]
    n3 = grid.dims[3]
    r = Int32(R)
    rx = Int32(Rx)
    cx, cy, cz = local_coords(grid, c)
    if cx < rx || cx >= n1 - rx || cy < r || cy >= n2 - r || cz < r || cz >= n3 - r
        @inbounds WallRowMask[c] = zero(M)
        return nothing
    end
    n13 = n1 * n3
    WallStart = resolve_wall_cell_start(WallCellStart, grid)
    @inbounds wfz = WallStart[Int32(2)]
    mask = zero(M)
    bit = one(M)
    @inbounds for dz in -r:r
        plane0 = c + dz * n1 - rx
        for dy in -r:r
            row0 = plane0 + dy * n13
            wlo = row0 == Int32(1) ? wfz : WallStart[row0]
            whi = WallStart[row0 + Int32(2) * rx + Int32(1)]
            if whi > wlo
                mask |= bit
            end
            bit <<= 1
        end
    end
    @inbounds WallRowMask[c] = mask
    return nothing
end

@inline function _build_wall_row_mask!(WallRowMask, WallCellStart, grid::SplitXCellGrid{D, R, Rx}, c::Int32) where {D, R, Rx}
    M = eltype(WallRowMask)
    n1 = grid.dims[1]
    n2 = grid.dims[2]
    r = Int32(R)
    rx = Int32(Rx)
    nb = local_coords(grid, c)
    cx, cy = nb[1], nb[2]
    if cx < rx || cx >= n1 - rx || cy < r || cy >= n2 - r || (D == 3 && (nb[3] < r || nb[3] >= grid.dims[3] - r))
        @inbounds WallRowMask[c] = zero(M)
        return nothing
    end
    WallStart = resolve_wall_cell_start(WallCellStart, grid)
    @inbounds wfz = WallStart[Int32(2)] + Int32(1)
    mask = zero(M)
    bit = one(M)
    dz_lo = D == 3 ? -r : Int32(0)
    dz_hi = D == 3 ? r : Int32(0)
    @inbounds for dz in dz_lo:dz_hi
        for dy in -r:r
            row = CellRow(Int32(0), dy, dz)
            b0, b1, _ = row_active_bricks(grid, nb, row, -rx, rx)
            has_w = false
            if b0 != Int32(0)
                wlo0, whi0, _ = row_piece_range(grid, WallStart, c, nb, row, b0, b1, Int32(0), -rx, rx, Int32(0), Val(false), Val(2))
                wlo0 = max(wlo0, wfz)
                has_w = wlo0 <= whi0
            end
            if !has_w && b1 != Int32(0)
                wlo1, whi1, _ = row_piece_range(grid, WallStart, c, nb, row, b0, b1, Int32(0), -rx, rx, Int32(1), Val(false), Val(2))
                wlo1 = max(wlo1, wfz)
                has_w = wlo1 <= whi1
            end
            if has_w
                mask |= bit
            end
            bit <<= 1
        end
    end
    @inbounds WallRowMask[c] = mask
    return nothing
end

@inline function _build_wall_row_mask!(WallRowMask, WallCellStart, grid::LoadedBrickGrid{3, R, Rx}, c::Int32) where {R, Rx}
    M = eltype(WallRowMask)
    if c <= Int32(1)
        @inbounds WallRowMask[c] = zero(M)
        return nothing
    end
    r = Int32(R)
    rx = Int32(Rx)
    nb = brick_neighborhood(grid, c)
    WallStart = resolve_wall_cell_start(WallCellStart, grid)
    @inbounds wfz = WallStart[Int32(2)] + Int32(1)
    mask = zero(M)
    bit = one(M)
    @inbounds for dz in -r:r
        for dy in -r:r
            b0, b1, row_local_off = brick_row_bricks(grid, nb, dy, dz)
            if row_has_wall_bricks(b0, b1)
                wlo0, whi0, _ = brick_piece_range(grid, WallStart, nb, b0, b1, row_local_off, -rx, rx, Int32(0), Val(2))
                wlo0 = max(wlo0, wfz)
                has_w = wlo0 <= whi0
                if !has_w && b1 != Int32(0)
                    wlo1, whi1, _ = brick_piece_range(grid, WallStart, nb, b0, b1, row_local_off, -rx, rx, Int32(1), Val(2))
                    wlo1 = max(wlo1, wfz)
                    has_w = wlo1 <= whi1
                end
                if has_w
                    mask |= bit
                end
            end
            bit <<= 1
        end
    end
    @inbounds WallRowMask[c] = mask
    return nothing
end

function build_wall_row_mask_kernel!(WallRowMask, WallCellStart, gridarg)
    grid = load_grid(gridarg)
    c = thread_index()
    nc = grid isa LoadedBrickGrid ? grid.meta.ncells : grid.ncells
    c > nc && return nothing
    _build_wall_row_mask!(WallRowMask, WallCellStart, grid, c)
    return nothing
end

function store_brick_meta_kernel!(meta_dev, meta)
    @inbounds meta_dev[1] = meta
    return nothing
end

function update_cell_list!(ws::CellListWorkspace{D, T, R, Rx}, Position::AbstractVector{SVector{D, T}},
                           InverseCutOff, srcs::Tuple, dsts::Tuple; prepared::Bool = false, freeze_state = nothing,
                           sort_inactive::Bool = true, particle_types = nothing,
                           grid_override = nothing, brick_zone_split = nothing) where {D, T, R, Rx}
    n = length(Position)
    n == length(ws.Perm) || throw(DimensionMismatch("positions and cell-list workspace particle counts differ"))
    ws.frozen_total == 0 || freeze_state !== nothing ||
        throw(ArgumentError("Frozen particles require their particle state when rebuilding the cell list."))
    !ws.partitioned || particle_types !== nothing ||
        throw(ArgumentError("A partitioned cell-list workspace requires particle_types when rebuilding."))

    if !prepared
        prepare_cell_grid!(ws, Position, InverseCutOff; freeze_state)
        sync_cell_grid!(ws)
    end
    ws.grid_prepared || error("The cell grid must be prepared and its valid status consumed before rebuilding.")
    ws.grid_prepared = false

    grid = ws.grid
    ncells = grid.ncells
    ncells > Int32(0) || error("The device returned an empty cell grid.")
    inv_cell = bin_scale(grid, InverseCutOff)

    threads = SORT_THREADS
    blocks  = cld(n, threads)
    types = freeze_state === nothing ? nothing : freeze_state.types
    multi_cells = ws.deterministic ? ws.MultiCells : nothing
    multi_count = ws.deterministic ? ws.MultiCellCount : nothing
    max_multi = n ÷ 2

    if ws.sparse !== nothing
        sp = ws.sparse
        Sx = brick_shift_x(Val(Rx))
        Sy = brick_shift_yz(Val(R))
        brick_origin = (
            (grid.origin[1] >> Sx) - Int32(1),
            (grid.origin[2] >> Sy) - Int32(1),
            (grid.origin[3] >> Sy) - Int32(1),
        )
        brick_max = (
            ((grid.origin[1] + grid.dims[1] - Int32(1)) >> Sx) + Int32(1),
            ((grid.origin[2] + grid.dims[2] - Int32(1)) >> Sy) + Int32(1),
            ((grid.origin[3] + grid.dims[3] - Int32(1)) >> Sy) + Int32(1),
        )
        brick_dims = (
            brick_max[1] - brick_origin[1] + Int32(1),
            brick_max[2] - brick_origin[2] + Int32(1),
            brick_max[3] - brick_origin[3] + Int32(1),
        )
        n_dir = Int(brick_dims[1]) * Int(brick_dims[2]) * Int(brick_dims[3])
        ensure_brick_dir_capacity!(ws, n_dir)

        dir_view = view(sp.dir, 1:n_dir)
        ranks_view = view(sp.dir_ranks, 1:n_dir)
        fill!(dir_view, Int32(0))
        mark_types = ws.partitioned ? particle_types : nothing
        @cuda threads=threads blocks=blocks mark_bricks_kernel!(
            sp.dir, ws.Perm, ws.CellIDScratch, Position, types, mark_types, inv_cell,
            brick_origin, brick_dims, Val(R), Val(Rx), Int32(n))
        @cuda threads=threads blocks=cld(n_dir, threads) dir_occupied_flags_kernel!(
            sp.dir_ranks, sp.dir, Int32(n_dir))
        scan_int32!(ws.scan_ws, ranks_view, ranks_view; inclusive = true)
        copyto!(sp.active_bricks_host, 1, sp.dir_ranks, n_dir, 1)
        n_bricks = Int(sp.active_bricks_host[1])

        bvol = Int(brick_vol(Val(R), Val(Rx)))
        n_slots = 1 + n_bricks * bvol
        slot_limit = min(ws.max_cells, ws.partitioned ? (CELL_INDEX_LIMIT ÷ 2) : CELL_INDEX_LIMIT)
        n_slots <= slot_limit || error(
            "Sparse cell grid requires $n_slots active subcells ($n_bricks bricks), exceeding the allowed $(ws.max_cells) cells. " *
            "Increase `GPUMaxCells` if this is expected.")

        ensure_brick_pool_capacity!(ws, n_bricks)
        ensure_capacity!(ws, n_slots)

        if n_bricks > 0
            max_bdim = Int(max(brick_dims[1], brick_dims[2], brick_dims[3]))
            zone_arg = if brick_zone_split !== nothing
                axis_z, is_left_z, int_lim, halo_lim = brick_zone_split
                axis_bits = max_bdim <= 1 ? 1 : (32 - leading_zeros(UInt32(max_bdim - 1)))
                zshift = Int32(min(61, 3 * axis_bits))
                (Int32(axis_z), Bool(is_left_z), Int32(int_lim), Int32(halo_lim), zshift)
            else
                nothing
            end
            @cuda threads=threads blocks=cld(n_dir, threads) compact_active_bricks_kernel!(
                sp.morton_keys_a, sp.morton_vals_a, sp.dir, sp.dir_ranks, brick_dims, Int32(n_dir),
                brick_origin, zone_arg)
            _, sorted_vals = morton_radix_sort!(
                sp.morton_keys_a, sp.morton_vals_a, sp.morton_keys_b, sp.morton_vals_b,
                sp.radix_hist, sp.radix_offsets, ws.scan_ws, n_bricks, max_bdim;
                extra_bits = zone_arg === nothing ? 0 : 2)
            @cuda threads=threads blocks=cld(n_bricks, threads) assign_bricks_kernel!(
                sp.dir, sp.coords, sorted_vals, brick_origin, brick_dims, Int32(n_bricks))
        end

        meta = BrickGridMeta{3, R, Rx}(grid.origin, grid.dims, brick_origin, brick_dims, Int32(n_bricks), Int32(n_slots))
        sp.meta = meta
        @cuda threads=1 blocks=1 store_brick_meta_kernel!(sp.meta_dev, meta)

        if ws.partitioned
            total_cells = 2 * n_slots
            all_counts = view(ws.Counts, 1:total_cells)
            fill!(all_counts, Int32(0))
            @cuda threads=threads blocks=blocks sparse_partitioned_hist_kernel!(
                ws.CellIDScratch, ws.Counts, ws.Perm, sp.dir, particle_types,
                Int32(n_slots), Val(R), Val(Rx), Int32(n))
            scan_int32!(ws.scan_ws, view(ws.CellStart, 2:(total_cells + 1)), all_counts;
                inclusive = true, clear_input = true, zero_head = ws.CellStart,
                zero_count = ws.deterministic ? ws.MultiCellCount : nothing)
            if !isempty(ws.WallRowMask)
                @cuda threads=threads blocks=cld(n_slots, threads) build_wall_row_mask_kernel!(
                    ws.WallRowMask, sp.WallCellStart, sparse_grid_view(sp))
            end
            @cuda threads=threads blocks=blocks partitioned_scatter_kernel!(
                ws.Perm, ws.Counts, ws.CellStart,
                ws.CellIDScratch, particle_types, ws.n_fluid_dev, sp.meta_dev,
                multi_cells, multi_count, Val(sort_inactive), Int32(n))
            if ws.deterministic && max_multi > 0
                sort_blocks = cld(min(total_cells, max_multi), threads)
                @cuda threads=threads blocks=sort_blocks compact_cell_sort_kernel!(
                    ws.Perm, ws.CellStart, ws.MultiCells, ws.MultiCellCount)
            end
            if ws.newly_frozen > 0 || ws.n_fluid < 0
                new_nf = Int(only(Array(ws.n_fluid_dev)))
                if ws.n_fluid >= 0 && new_nf != ws.n_fluid
                    ws.generation += 1
                end
                ws.n_fluid = new_nf
            end
        else
            Counts = view(ws.Counts, 1:n_slots)
            fill!(Counts, Int32(0))
            @cuda threads=threads blocks=blocks sparse_hist_kernel!(
                ws.CellIDScratch, ws.Counts, ws.Perm, sp.dir, Val(R), Val(Rx), Int32(n))
            scan_int32!(ws.scan_ws, view(ws.CellStart, 2:(n_slots + 1)), Counts;
                inclusive = true, clear_input = true, zero_head = ws.CellStart,
                zero_count = ws.deterministic ? ws.MultiCellCount : nothing)
            @cuda threads=threads blocks=blocks scatter_kernel!(
                ws.Perm, ws.Counts, ws.CellStart, ws.CellIDScratch, multi_cells, multi_count,
                Val(sort_inactive), Int32(n))
            if ws.deterministic && max_multi > 0
                sort_blocks = cld(min(n_slots, max_multi), threads)
                @cuda threads=threads blocks=sort_blocks compact_cell_sort_kernel!(
                    ws.Perm, ws.CellStart, ws.MultiCells, ws.MultiCellCount)
            end
        end
    elseif ws.partitioned
        gdev = grid_override === nothing ? ws.grid_dev : grid_override[1]
        wcs = grid_override === nothing ? ws.WallCellStart : grid_override[2]
        total_cells = 2 * Int(ncells)
        all_counts = view(ws.Counts, 1:total_cells)
        fill!(all_counts, Int32(0))
        @cuda threads=threads blocks=blocks partitioned_cellid_hist_kernel!(
            ws.CellIDScratch, ws.Counts, Position, particle_types, types,
            inv_cell, gdev, Int32(n))

        # Single inclusive prefix scan over `2 * ncells`: produces `FluidCellStart`
        # in `1:(ncells+1)` and already-shifted `WallCellStart` in `(ncells+1):(2*ncells+1)`
        # with `n_fluid = CellStart[ncells + 1]`, while fusing `Counts` clearing,
        # `CellStart[1] = 0`, and `MultiCellCount[1] = 0` into level-1 scan blocks.
        scan_int32!(ws.scan_ws, view(ws.CellStart, 2:(total_cells + 1)), all_counts;
            inclusive = true, clear_input = true, zero_head = ws.CellStart,
            zero_count = ws.deterministic ? ws.MultiCellCount : nothing)

        if !isempty(ws.WallRowMask)
            @cuda threads=threads blocks=cld(Int(ncells), threads) build_wall_row_mask_kernel!(
                ws.WallRowMask, wcs, gdev)
        end

        @cuda threads=threads blocks=blocks partitioned_scatter_kernel!(
            ws.Perm, ws.Counts, ws.CellStart,
            ws.CellIDScratch, particle_types, ws.n_fluid_dev, gdev,
            multi_cells, multi_count, Val(sort_inactive), Int32(n))

        if ws.deterministic && max_multi > 0
            sort_blocks = cld(min(total_cells, max_multi), threads)
            @cuda threads=threads blocks=sort_blocks compact_cell_sort_kernel!(
                ws.Perm, ws.CellStart, ws.MultiCells, ws.MultiCellCount)
        end

        # Refresh host-side fluid count only when unknown (standalone rebuilds)
        # or when fixed-grid freezing may have moved fluid particles to Frozen.
        # Invalidate captured graphs if the fluid/wall launch split changed.
        if ws.newly_frozen > 0 || ws.n_fluid < 0
            new_nf = Int(only(Array(ws.n_fluid_dev)))
            if ws.n_fluid >= 0 && new_nf != ws.n_fluid
                ws.generation += 1
            end
            ws.n_fluid = new_nf
        end
    else
        gdev = grid_override === nothing ? ws.grid_dev : grid_override[1]
        Counts = view(ws.Counts, 1:ncells)
        fill!(Counts, Int32(0))
        @cuda threads=threads blocks=blocks cellid_hist_kernel!(ws.CellIDScratch, ws.Counts, Position, types,
                                                                 inv_cell, gdev, Int32(n))

        # Exclusive prefix sum with leading zero, fusing `Counts`/`MultiCellCount` clears.
        scan_int32!(ws.scan_ws, view(ws.CellStart, 2:(ncells + 1)), Counts;
            inclusive = true, clear_input = true, zero_head = ws.CellStart,
            zero_count = ws.deterministic ? ws.MultiCellCount : nothing)

        @cuda threads=threads blocks=blocks scatter_kernel!(ws.Perm, ws.Counts, ws.CellStart,
                                                             ws.CellIDScratch, multi_cells, multi_count,
                                                             Val(sort_inactive), Int32(n))

        if ws.deterministic && max_multi > 0
            sort_blocks = cld(min(Int(ncells), max_multi), threads)
            @cuda threads=threads blocks=sort_blocks compact_cell_sort_kernel!(
                ws.Perm, ws.CellStart, ws.MultiCells, ws.MultiCellCount)
        end
    end

    if n >= length(ws.cell_overflow)
        @cuda threads=threads blocks=blocks gather_kernel!(ws.Perm, srcs, dsts, Int32(n), ws.cell_overflow)
    else
        n > 0 && @cuda threads=threads blocks=blocks gather_kernel!(ws.Perm, srcs, dsts, Int32(n))
        fill!(ws.cell_overflow, UInt32(0))
    end

    ws.nrebuilds += 1
    return grid
end

"""
    compact_nonzero!(ws, x, out; predicate = !iszero) -> out

Write the (1-based, ascending) indices of the non-zero entries of the device
vector `x` into `out`, an `Int32` vector with capacity for at least their
number. Entries beyond the selected count are left unchanged. `x` must
have one entry per particle. Uses the `Perm` and
`CellIDScratch` buffers of `ws` as scratch space, so call it only after
`update_cell_list!` is done with them, i.e. after the reorder. The driver
uses it in full-buffer mode to list ghost-owning boundary particles in cell order
after every rebuild, so that the mDBC kernel is launched over those alone.
Pass `predicate` to select entries by a different condition.
"""
function compact_nonzero!(ws::CellListWorkspace, x::CuVector, out::CuVector{Int32};
                          predicate = !iszero)
    n = length(x)
    n == length(ws.Perm) || throw(ArgumentError("`x` must have one entry per particle"))
    n == 0 && return out
    flags   = ws.CellIDScratch
    ranks   = ws.Perm
    threads = SORT_THREADS
    blocks  = cld(n, threads)
    @cuda threads=threads blocks=blocks nonzero_flag_kernel!(flags, x, predicate, Int32(n))
    scan_int32!(ws.scan_ws, ranks, flags; inclusive = true)
    @cuda threads=threads blocks=blocks compact_kernel!(out, flags, ranks, Int32(n))
    return out
end

"""
    unique_cells_host(grid, CellID_host) -> Vector{CartesianIndex{D}}

Global cell coordinates of the occupied cells, in ascending linear order, from
the (sorted) per particle cell ids copied to the host. These describe the last
cell-list rebuild, not necessarily the current particle positions.
"""
function unique_cells_host(grid::CellGrid{D}, CellID_host::AbstractVector{Int32}) where {D}
    cells = CartesianIndex{D}[]
    isempty(CellID_host) && return cells
    @inline function cell_coord(c::Int32)
        l = local_coords(grid, c)
        return CartesianIndex(ntuple(d -> Int(l[d] + grid.origin[d]), Val(D)))
    end
    last = Int32(-1)
    split = 0
    @inbounds for idx in eachindex(CellID_host)
        c = CellID_host[idx]
        if c < last
            split = idx
            break
        elseif c != last
            push!(cells, cell_coord(c))
            last = c
        end
    end
    split == 0 && return cells

    # Partitioned cell lists contain two sorted runs (`firstindex:(split-1)` and `split:lastindex`).
    # Merge them in linear time without hashing or sorting; fall back only if a third run appears.
    empty!(cells)
    i = firstindex(CellID_host)
    iend = split - 1
    j = split
    jend = lastindex(CellID_host)
    prev_j = @inbounds CellID_host[j]
    last = Int32(-1)
    two_runs = true
    @inbounds while i <= iend && j <= jend
        ci = CellID_host[i]
        cj = CellID_host[j]
        if cj < prev_j
            two_runs = false
            break
        end
        prev_j = cj
        if ci <= cj
            c = ci
            i += 1
            ci == cj && (j += 1)
        else
            c = cj
            j += 1
        end
        if c != last
            push!(cells, cell_coord(c))
            last = c
        end
    end
    if two_runs
        @inbounds while i <= iend
            c = CellID_host[i]
            i += 1
            if c != last
                push!(cells, cell_coord(c))
                last = c
            end
        end
        @inbounds while j <= jend
            c = CellID_host[j]
            if c < prev_j
                two_runs = false
                break
            end
            prev_j = c
            j += 1
            if c != last
                push!(cells, cell_coord(c))
                last = c
            end
        end
    end
    two_runs && return cells

    empty!(cells)
    ids = sort!(unique(CellID_host))
    sizehint!(cells, length(ids))
    for c in ids
        push!(cells, cell_coord(c))
    end
    return cells
end

function unique_cells_host(grid::SparseHostGrid{3}, CellID_host::AbstractVector{Int32})
    isempty(CellID_host) && return CartesianIndex{3}[]
    seen = Set{Int32}()
    cells = CartesianIndex{3}[]
    @inbounds for c in CellID_host
        if !(c in seen)
            push!(seen, c)
            cg = global_coords(grid, c)
            push!(cells, CartesianIndex(Int(cg[1]), Int(cg[2]), Int(cg[3])))
        end
    end
    return sort!(cells; alg = QuickSort)
end

"""
    occupied_cells_host(positions, inverse_cell, scratch = CartesianIndex{D}[],
                        seen = Set{CartesianIndex{D}}(); origin = nothing) -> Vector{CartesianIndex{D}}

Occupied cells at the downloaded frame's positions, in ascending cell order.
Unlike `unique_cells_host`, this does not use potentially stale cell-list bins.
`inverse_cell` must use the same subdivision and precision as the cell list.
Passing reusable `scratch` and `seen` containers avoids per-frame allocations.
"""
function occupied_cells_host(positions::AbstractVector{<:SVector{D}}, inverse_cell,
                             scratch::Vector{CartesianIndex{D}} = CartesianIndex{D}[],
                             seen::Set{CartesianIndex{D}} = Set{CartesianIndex{D}}();
                             origin::Union{Nothing, SVector{D, Float64}} = nothing) where {D}
    empty!(seen)
    empty!(scratch)
    isempty(positions) && return scratch
    shifted = origin !== nothing && !iszero(origin)
    @inbounds begin
        p1 = shifted ? SVector{D, Float64}(positions[1]) + origin : positions[1]
        prev = CartesianIndex(cell_coords(p1, inverse_cell))
        push!(seen, prev)
        push!(scratch, prev)
        for i in 2:length(positions)
            p = shifted ? SVector{D, Float64}(positions[i]) + origin : positions[i]
            c = CartesianIndex(cell_coords(p, inverse_cell))
            if c != prev && !(c in seen)
                push!(seen, c)
                push!(scratch, c)
            end
            prev = c
        end
    end
    return sort!(scratch; alg = QuickSort)
end

#---------------------------------------------------------------
# GPU-side bitmask occupied-cell extraction for VTKHDF grid export
#---------------------------------------------------------------

const MAX_GPU_OCCUPIED_CELLS = 16_000_000

"""
    OccupiedCellsWorkspace(n)

Reusable GPU scratch buffers for computing the exact occupied cubic export cells
of the current frame's positions on the device (`1` bit per candidate grid cell,
compacted into ascending linear indices without host hashing or sorting).
Capacity grows on demand up to `MAX_GPU_OCCUPIED_CELLS` (`6 MiB` max device scratch).
"""
mutable struct OccupiedCellsWorkspace
    word_capacity::Int
    bitmask::CuVector{UInt32}
    word_counts::CuVector{Int32}
    word_offsets::CuVector{Int32}
    cells_dev::CuVector{Int32}
    header_dev::CuVector{Int32}
    overflow_flag::CuVector{Int32}
    scan_ws::IntScanWorkspace
end

function OccupiedCellsWorkspace(n::Integer; initial_words::Integer = 4096)
    wcap = max(1, Int(initial_words))
    ncap = max(1, Int(n))
    return OccupiedCellsWorkspace(
        wcap,
        CuVector{UInt32}(undef, wcap),
        CuVector{Int32}(undef, wcap),
        CuVector{Int32}(undef, wcap),
        CuVector{Int32}(undef, ncap),
        CUDA.zeros(Int32, 2),
        CUDA.zeros(Int32, 1),
        IntScanWorkspace(wcap),
    )
end

function ensure_occupied_capacity!(ws::OccupiedCellsWorkspace, nwords::Int, nparticles::Int)
    if nwords > ws.word_capacity
        new_wcap = max(nwords, max(ws.word_capacity + 1, (3 * ws.word_capacity) ÷ 2))
        bitmask = CuVector{UInt32}(undef, new_wcap)
        counts  = CuVector{Int32}(undef, new_wcap)
        offsets = CuVector{Int32}(undef, new_wcap)
        ensure_scan_capacity!(ws.scan_ws, new_wcap)
        old_bm, old_c, old_o = ws.bitmask, ws.word_counts, ws.word_offsets
        ws.word_capacity = new_wcap
        ws.bitmask, ws.word_counts, ws.word_offsets = bitmask, counts, offsets
        CUDA.unsafe_free!(old_bm)
        CUDA.unsafe_free!(old_c)
        CUDA.unsafe_free!(old_o)
    end
    if nparticles > length(ws.cells_dev)
        old_cells = ws.cells_dev
        ws.cells_dev = CuVector{Int32}(undef, nparticles)
        CUDA.unsafe_free!(old_cells)
    end
    return nothing
end

"""
    export_grid_box(grid, H, origin, export_scale) -> (box_origin, box_dims, ncells)

Conservative world-space bounding box of cubic export cells (`edge = H / R`)
estimated on the host from the current neighbor `grid` and `origin` with a
`±2` cell safety pad (zero GPU synchronization). Returns `ncells = 0` when the
estimated box exceeds `MAX_GPU_OCCUPIED_CELLS` or has non-finite coordinates,
signalling the caller to fall back to `occupied_cells_host`.
"""
function export_grid_box(grid::CellGrid{D, R, Rx}, H, origin::SVector{D, Float64}, export_scale) where {D, R, Rx}
    zero_t = ntuple(_ -> Int32(0), Val(D))
    scale_valid(export_scale) || return zero_t, zero_t, Int64(0)
    box_origin = Vector{Int32}(undef, D)
    box_dims = Vector{Int32}(undef, D)
    ncells = Int64(1)
    for d in 1:D
        s_d = Float64(H) / (d == 1 ? Rx : R)
        x_lo = (Float64(grid.origin[d]) - 0.5) * s_d + origin[d]
        x_hi = (Float64(grid.origin[d] + grid.dims[d]) - 0.5) * s_d + origin[d]
        (isfinite(x_lo) && isfinite(x_hi) &&
            rounded_coordinate_valid(x_lo, export_scale) &&
            rounded_coordinate_valid(x_hi, export_scale)) || return zero_t, zero_t, Int64(0)
        pad = Int64(max(2, R))
        c_lo = Int64(map_floor(x_lo, export_scale)) - pad
        c_hi = Int64(map_floor(x_hi, export_scale)) + pad
        (c_lo >= Int64(typemin(Int32)) && c_hi <= Int64(typemax(Int32))) || return zero_t, zero_t, Int64(0)
        dim_d = c_hi - c_lo + Int64(1)
        (dim_d >= 1 && dim_d <= MAX_GPU_OCCUPIED_CELLS && ncells <= MAX_GPU_OCCUPIED_CELLS ÷ dim_d) ||
            return zero_t, zero_t, Int64(0)
        box_origin[d] = Int32(c_lo)
        box_dims[d] = Int32(dim_d)
        ncells *= dim_d
    end
    return ntuple(d -> box_origin[d], Val(D)), ntuple(d -> box_dims[d], Val(D)), ncells
end

const DIRECT_BITMASK_MAX_WORDS = 512
# For small async output frames where Position is already downloaded to host
# memory, computing the compact bitmask on the collector CPU thread avoids
# interrupting the GPU compute stream with memset + bitmask kernel + D2H copy.
const HOST_GRID_OCCUPANCY_MAX_PARTICLES = 16_384

function occupied_cells_host_bitmask!(linear_host::AbstractVector{Int32},
                                      header_host::AbstractVector{Int32},
                                      positions::AbstractVector{SVector{D, TP}},
                                      export_scale,
                                      box_origin::NTuple{D, Int32},
                                      box_dims::NTuple{D, Int32};
                                      origin::SVector{D, Float64} = zero(SVector{D, Float64})) where {D, TP}
    n = length(positions)
    n == 0 && return false
    box_ncells = Int64(1)
    for d in 1:D
        dim_d = Int64(box_dims[d])
        dim_d > 0 || return false
        box_ncells *= dim_d
    end
    nwords = cld(Int(box_ncells), 32)
    (1 <= nwords <= DIRECT_BITMASK_MAX_WORDS && nwords + 1 <= length(linear_host) && length(header_host) >= 2) || return false
    @inbounds for w in 1:(nwords + 1)
        linear_host[w] = Int32(0)
    end
    shifted = !iszero(origin)
    o1 = box_origin[1]; n1 = box_dims[1]
    o2 = box_origin[2]; n2 = box_dims[2]
    o3 = D == 3 ? box_origin[3] : Int32(0)
    n3 = D == 3 ? box_dims[3] : Int32(1)
    @inbounds for i in eachindex(positions)
        x = positions[i]
        pos = shifted ? (SVector{D, Float64}(x) + origin) : x
        all(isfinite, pos) || return false
        c = cell_coords(pos, export_scale)
        l1 = c[1] - o1
        l2 = c[2] - o2
        in_box = (l1 >= Int32(0)) & (l1 < n1) & (l2 >= Int32(0)) & (l2 < n2)
        idx0 = if D == 2
            l1 + n1 * l2
        else
            l3 = c[3] - o3
            in_box &= (l3 >= Int32(0)) & (l3 < n3)
            l1 + n1 * (l2 + n2 * l3)
        end
        in_box || return false
        w = Int(idx0 >> Int32(5)) + 1
        bits = reinterpret(UInt32, linear_host[w]) | (UInt32(1) << (idx0 & Int32(31)))
        linear_host[w] = reinterpret(Int32, bits)
    end
    @inbounds header_host[1] = -Int32(nwords)
    @inbounds header_host[2] = Int32(0)
    return true
end

@inline function gpu_occupied_cells_valid(header::AbstractVector{Int32}, linear::AbstractVector{Int32})
    isempty(header) && return false
    h1 = @inbounds header[1]
    if h1 < Int32(0)
        nw = Int(-h1)
        return nw + 1 <= length(linear) && (@inbounds linear[nw + 1]) == Int32(0)
    end
    return (@inbounds header[2]) == Int32(0)
end

function mark_occupied_bitmask_kernel!(bitmask, overflow_flag, Position::AbstractVector{SVector{D, TP}},
                                       origin::SVector{D, Float64}, export_scale,
                                       box_origin::NTuple{D, Int32}, box_dims::NTuple{D, Int32},
                                       ::Val{Shifted}, n::Int32) where {D, TP, Shifted}
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        x = Position[i]
        pos = Shifted ? (SVector{D, Float64}(x) + origin) : x
        if !all(isfinite, pos)
            overflow_flag[1] = one(eltype(overflow_flag))
            return nothing
        end
        c = cell_coords(pos, export_scale)
        l1 = c[1] - box_origin[1]
        l2 = c[2] - box_origin[2]
        in_box = (l1 >= Int32(0)) & (l1 < box_dims[1]) & (l2 >= Int32(0)) & (l2 < box_dims[2])
        idx0 = if D == 2
            l1 + box_dims[1] * l2
        else
            l3 = c[3] - box_origin[3]
            in_box &= (l3 >= Int32(0)) & (l3 < box_dims[3])
            l1 + box_dims[1] * (l2 + box_dims[2] * l3)
        end
        if !in_box
            overflow_flag[1] = one(eltype(overflow_flag))
            return nothing
        end
        w = (idx0 >> Int32(5)) + Int32(1)
        bit = UInt32(1) << (idx0 & Int32(31))
        if (bitmask[w] & bit) == UInt32(0)
            CUDA.atomic_or!(pointer(bitmask, w), bit)
        end
    end
    return nothing
end

function bitmask_popcount_kernel!(word_counts, bitmask, nwords::Int32)
    w = thread_index()
    w > nwords && return nothing
    @inbounds word_counts[w] = Int32(count_ones(bitmask[w]))
    return nothing
end

function compact_occupied_bitmask_kernel!(cells_out, header_out, bitmask, word_offsets,
                                          overflow_flag, nwords::Int32, max_out::Int32)
    w = thread_index()
    w > nwords && return nothing
    @inbounds begin
        bits = bitmask[w]
        base = word_offsets[w]
        if w == nwords
            total = base + Int32(count_ones(bits))
            header_out[1] = min(total, max_out)
            header_out[2] = overflow_flag[1] | Int32(total > max_out)
        end
        bits == UInt32(0) && return nothing
        word_base = (w - Int32(1)) << Int32(5)
        k = Int32(1)
        while bits != UInt32(0)
            b = Int32(trailing_zeros(bits))
            bits &= bits - UInt32(1)
            slot = base + k
            slot <= max_out && (cells_out[slot] = word_base + b + Int32(1))
            k += Int32(1)
        end
    end
    return nothing
end

"""
    enqueue_occupied_cells_gpu!(ws, linear_host, header_host, Position, origin, export_scale,
                                box_origin, box_dims, box_ncells) -> Bool

Launch the GPU bitmask occupancy + prefix-scan compaction kernels and enqueue
asynchronous D2H copies into pinned `linear_host` and `header_host` on the
current stream (zero host synchronization). Returns `true` if the GPU path was
enqueued, or `false` if `box_ncells` is invalid / exceeds `MAX_GPU_OCCUPIED_CELLS`.
"""
function enqueue_occupied_cells_gpu!(ws::OccupiedCellsWorkspace,
                                     linear_host::Vector{Int32}, header_host::Vector{Int32},
                                     Position::AbstractVector{SVector{D, TP}},
                                     origin::SVector{D, Float64}, export_scale,
                                     box_origin::NTuple{D, Int32}, box_dims::NTuple{D, Int32},
                                     box_ncells::Int64) where {D, TP}
    n = length(Position)
    (n > 0 && 1 <= box_ncells <= MAX_GPU_OCCUPIED_CELLS) || return false
    nwords = cld(Int(box_ncells), 32)
    threads = SORT_THREADS
    shifted = !iszero(origin)

    # Small/medium grids (<= DIRECT_BITMASK_MAX_WORDS * 32 cells): pack the
    # overflow word right behind the bitmask, clear both in one memset, launch
    # only `mark_occupied_bitmask_kernel!`, and transfer the tiny raw bitmask
    # directly into `linear_host` (skipping popcount, scan, compact, and the
    # separate header D2H copy). `header_host[1] = -Int32(nwords)` signals
    # direct-bitmask decoding on the writer thread.
    if nwords <= DIRECT_BITMASK_MAX_WORDS && nwords + 1 <= length(linear_host)
        ensure_occupied_capacity!(ws, nwords + 1, n)
        fill!(view(ws.bitmask, 1:(nwords + 1)), UInt32(0))
        @cuda threads=threads blocks=cld(n, threads) mark_occupied_bitmask_kernel!(
            ws.bitmask, view(ws.bitmask, (nwords + 1):(nwords + 1)), Position, origin, export_scale,
            box_origin, box_dims, Val(shifted), Int32(n))
        @inbounds header_host[1] = -Int32(nwords)
        @inbounds header_host[2] = Int32(0)
        GC.@preserve linear_host ws begin
            unsafe_copyto!(Ptr{UInt32}(pointer(linear_host)), pointer(ws.bitmask), nwords + 1; async = true)
        end
        return true
    end

    ensure_occupied_capacity!(ws, nwords, n)
    fill!(view(ws.bitmask, 1:nwords), UInt32(0))
    fill!(ws.overflow_flag, Int32(0))
    @cuda threads=threads blocks=cld(n, threads) mark_occupied_bitmask_kernel!(
        ws.bitmask, ws.overflow_flag, Position, origin, export_scale,
        box_origin, box_dims, Val(shifted), Int32(n))
    @cuda threads=threads blocks=cld(nwords, threads) bitmask_popcount_kernel!(
        ws.word_counts, ws.bitmask, Int32(nwords))
    scan_int32!(ws.scan_ws, view(ws.word_offsets, 1:nwords), view(ws.word_counts, 1:nwords); inclusive = false)
    max_out = min(n, Int(box_ncells))
    @cuda threads=threads blocks=cld(nwords, threads) compact_occupied_bitmask_kernel!(
        ws.cells_dev, ws.header_dev, ws.bitmask, ws.word_offsets, ws.overflow_flag,
        Int32(nwords), Int32(max_out))

    GC.@preserve header_host ws begin
        unsafe_copyto!(pointer(header_host), pointer(ws.header_dev), 2; async = true)
    end
    GC.@preserve linear_host ws begin
        unsafe_copyto!(pointer(linear_host), pointer(ws.cells_dev), max_out; async = true)
    end
    return true
end

"""
    decode_occupied_cells!(scratch, linear_cells, count, box_origin, box_dims) -> scratch

Decode `count` ascending 1-based linear cell indices (or `-count` raw bitmask
`UInt32` words when `count < 0`) produced by `enqueue_occupied_cells_gpu!` into
ascending `CartesianIndex{D}` coordinates in `scratch` without hashing or sorting.
"""
function decode_occupied_cells!(scratch::Vector{CartesianIndex{2}}, linear_cells::AbstractVector{Int32},
                                count::Int, box_origin::NTuple{2, Int32}, box_dims::NTuple{2, Int32})
    o1, o2 = Int(box_origin[1]), Int(box_origin[2])
    n1 = Int(box_dims[1])
    if count < 0
        nwords = -count
        total = 0
        @inbounds for w in 1:nwords
            total += count_ones(reinterpret(UInt32, linear_cells[w]))
        end
        resize!(scratch, total)
        k = 0
        @inbounds for w in 1:nwords
            bits = reinterpret(UInt32, linear_cells[w])
            bits == UInt32(0) && continue
            word_base = (w - 1) << 5
            while bits != UInt32(0)
                c0 = word_base + trailing_zeros(bits)
                bits &= bits - UInt32(1)
                k += 1
                l2, l1 = divrem(c0, n1)
                scratch[k] = CartesianIndex(o1 + l1, o2 + l2)
            end
        end
        return scratch
    end
    resize!(scratch, count)
    @inbounds for k in 1:count
        c0 = Int(linear_cells[k]) - 1
        l2, l1 = divrem(c0, n1)
        scratch[k] = CartesianIndex(o1 + l1, o2 + l2)
    end
    return scratch
end

function decode_occupied_cells!(scratch::Vector{CartesianIndex{3}}, linear_cells::AbstractVector{Int32},
                                count::Int, box_origin::NTuple{3, Int32}, box_dims::NTuple{3, Int32})
    o1, o2, o3 = Int(box_origin[1]), Int(box_origin[2]), Int(box_origin[3])
    n1, n2 = Int(box_dims[1]), Int(box_dims[2])
    if count < 0
        nwords = -count
        total = 0
        @inbounds for w in 1:nwords
            total += count_ones(reinterpret(UInt32, linear_cells[w]))
        end
        resize!(scratch, total)
        k = 0
        @inbounds for w in 1:nwords
            bits = reinterpret(UInt32, linear_cells[w])
            bits == UInt32(0) && continue
            word_base = (w - 1) << 5
            while bits != UInt32(0)
                c0 = word_base + trailing_zeros(bits)
                bits &= bits - UInt32(1)
                k += 1
                t, l1 = divrem(c0, n1)
                l3, l2 = divrem(t, n2)
                scratch[k] = CartesianIndex(o1 + l1, o2 + l2, o3 + l3)
            end
        end
        return scratch
    end
    resize!(scratch, count)
    @inbounds for k in 1:count
        c0 = Int(linear_cells[k]) - 1
        t, l1 = divrem(c0, n1)
        l3, l2 = divrem(t, n2)
        scratch[k] = CartesianIndex(o1 + l1, o2 + l2, o3 + l3)
    end
    return scratch
end

"""
    occupied_cells_gpu!(ws, Position, export_scale; grid, H, origin = zero(SVector{D, Float64})) -> Vector{CartesianIndex{D}}

Synchronous convenience wrapper around `enqueue_occupied_cells_gpu!` with
automatic host fallback for outlier boxes exceeding `MAX_GPU_OCCUPIED_CELLS`.
Produces the exact same ascending `CartesianIndex{D}` vector as `occupied_cells_host`.
"""
function occupied_cells_gpu!(ws::OccupiedCellsWorkspace, Position::AbstractVector{SVector{D, TP}},
                             export_scale; grid::CellGrid{D}, H,
                             origin::SVector{D, Float64} = zero(SVector{D, Float64}),
                             scratch::Vector{CartesianIndex{D}} = CartesianIndex{D}[]) where {D, TP}
    n = length(Position)
    n == 0 && (empty!(scratch); return scratch)
    box_origin, box_dims, box_ncells = export_grid_box(grid, H, origin, export_scale)
    if 1 <= box_ncells <= MAX_GPU_OCCUPIED_CELLS
        header = Vector{Int32}(undef, 2)
        linear = Vector{Int32}(undef, min(n, Int(box_ncells)))
        if enqueue_occupied_cells_gpu!(ws, linear, header, Position, origin, export_scale, box_origin, box_dims, box_ncells)
            CUDA.synchronize()
            if gpu_occupied_cells_valid(header, linear)
                return decode_occupied_cells!(scratch, linear, Int(header[1]), box_origin, box_dims)
            end
        end
    end
    return occupied_cells_host(Array(Position), export_scale, scratch; origin)
end

end # module
