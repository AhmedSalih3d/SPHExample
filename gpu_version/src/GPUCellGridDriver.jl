# Included in GPUCellGrid.jl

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

