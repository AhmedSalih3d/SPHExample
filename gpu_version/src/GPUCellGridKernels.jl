# Included in GPUCellGrid.jl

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
                                                                    Int32(n), inclusive, Val(false), nothing, nothing)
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

@inline function _gather_kernel_impl!(perm, srcs::Tuple, dsts::Tuple, n::Int32, cell_overflow)
    i = thread_index()
    if cell_overflow !== nothing && i <= (length(cell_overflow) % Int32)
        @inbounds cell_overflow[i] = UInt32(0)
    end
    i > n && return nothing
    @inbounds old = perm[i]
    gather_fields!(i, old, srcs, dsts)
    return nothing
end

"""
Permute every array in `srcs` into the matching array of `dsts` following
`perm` (`dst[i] = src[perm[i]]`). One launch for all fields.
"""
function gather_kernel!(perm, srcs::Tuple, dsts::Tuple, n::Int32, cell_overflow)
    _gather_kernel_impl!(perm, srcs, dsts, n, cell_overflow)
    return nothing
end
function gather_kernel!(perm, srcs::Tuple, dsts::Tuple, n::Int32)
    _gather_kernel_impl!(perm, srcs, dsts, n, nothing)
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

