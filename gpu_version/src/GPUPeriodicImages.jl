# Dense, cell-sorted periodic sources. Only the original targets are integrated.
mutable struct PeriodicImageWorkspace{A,C,P,O,IC,OV,DG,PM}
    raw::A
    sorted::A
    tags::CuVector{Int32}
    targets::CuVector{Int32}
    cells::CuVector{Int32}
    pairs::P
    count::CuVector{Int32}
    count_host::Vector{Int32}
    invalid::CuVector{Int32}
    invalid_host::Vector{Int32}
    builds::CuVector{Int32}
    order::O
    inverse_density::IC
    pressure::IC
    density_gradient::DG
    pmass::PM
    zero_overflow::OV
    cl::C
    initialized::Bool
end

@inline function read_periodic_invalid(images::PeriodicImageWorkspace)
    copyto!(images.invalid_host, images.invalid)
    return @inbounds images.invalid_host[1]
end

@inline function read_periodic_count(images::PeriodicImageWorkspace)
    copyto!(images.count_host, images.count)
    return Int(@inbounds images.count_host[1])
end

function _alloc_periodic_image_arrays(::Val{D}, ::Type{T}, ::Type{TP}, cap::Int;
        use_vr::Bool, use_p4::Bool, shift_velocity::Bool) where {D,T,TP}
    pos4 = use_p4 ? CuVector{Pos4{D,TP}}(undef, cap) : nothing
    pos  = use_p4 ? Pos4PosView(pos4) : CuVector{SVector{D,TP}}(undef, cap)
    sv   = shift_velocity ? CuVector{SVector{D,T}}(undef, cap) : nothing
    if use_vr
        vr = CuVector{VelRho{D,T}}(undef, cap)
        return (; Position=pos, Pos4=pos4,
            Velocity=VelRhoVelView(vr), Density=VelRhoRhoView(vr),
            VelRho=vr, Type=CuVector{ParticleType}(undef, cap), ShiftVelocity=sv)
    end
    return (; Position=pos, Pos4=pos4,
        Velocity=CuVector{SVector{D,T}}(undef, cap), Density=CuVector{T}(undef, cap),
        VelRho=nothing, Type=CuVector{ParticleType}(undef, cap), ShiftVelocity=sv)
end

function PeriodicImageWorkspace{D,T,TP}(n; reach=1, x_reach=reach, max_cells=50_000_000, deterministic=true,
        preserve_pair_order=false, cache_fields=false, partitioned=false, pack_vel_rho=false, pack_position=false,
        image_factor=2, shift_velocity=false, density_gradient=false, pmass=false) where {D,T,TP}
    max_cap = image_factor * n
    0 < max_cap <= GPUCellGrid.CELL_INDEX_LIMIT || throw(ArgumentError("Periodic source capacity exceeds Int32 indexing"))
    # Start at 1.25N (clamped to image_factor*N) and grow on demand if more
    # particles enter periodic face strips; saves 60-85% VRAM in PeriodicBox.
    cap = min(max_cap, max(n + 64, ceil(Int, 1.25 * n)))
    use_vr = pack_vel_rho && D == 3 && T === Float32
    use_p4 = pack_position && D == 3 && TP === Float32
    raw = _alloc_periodic_image_arrays(Val(D), T, TP, cap; use_vr, use_p4, shift_velocity)
    sorted = _alloc_periodic_image_arrays(Val(D), T, TP, cap; use_vr, use_p4, shift_velocity)
    cl = CellListWorkspace{D,TP}(cap; reach, x_reach, max_cells, deterministic, partitioned)
    pairs = TP === T ? nothing : CuVector{PosCell{D,T}}(undef, cap)
    dg = density_gradient ? CUDA.zeros(SVector{D,T}, cap) : nothing
    pm = pmass ? CUDA.zeros(T, cap) : nothing
    return PeriodicImageWorkspace(raw,sorted,CuVector{Int32}(undef,cap),CuVector{Int32}(undef,n),
        CuVector{Int32}(undef,cap),pairs,
        CuArray(Int32[n]),Int32[n],CUDA.zeros(Int32,1),zeros(Int32,1),CUDA.zeros(Int32,1),
        preserve_pair_order ? (; owners=CuVector{Int32}(undef,cap), cells=CuVector{Int32}(undef,cap)) : nothing,
        cache_fields ? CuVector{T}(undef,cap) : nothing,
        cache_fields ? CuVector{T}(undef,cap) : nothing,
        dg,
        pm,
        CUDA.zeros(UInt32,2),cl,false)
end

function ensure_periodic_image_capacity!(images::PeriodicImageWorkspace, needed::Integer)
    cur_cap = length(images.tags)
    needed <= cur_cap && return false
    new_cap = min(GPUCellGrid.CELL_INDEX_LIMIT, max(Int(needed), ceil(Int, 1.5 * needed)))
    D, TP, R, Rx = typeof(images.cl).parameters[1:4]
    T = eltype(images.raw.Density)
    use_vr = images.raw.VelRho !== nothing
    use_p4 = images.raw.Pos4 !== nothing
    shift_velocity = images.raw.ShiftVelocity !== nothing
    images.raw = _alloc_periodic_image_arrays(Val(D), T, TP, new_cap; use_vr, use_p4, shift_velocity)
    images.sorted = _alloc_periodic_image_arrays(Val(D), T, TP, new_cap; use_vr, use_p4, shift_velocity)
    images.tags = CuVector{Int32}(undef, new_cap)
    images.cells = CuVector{Int32}(undef, new_cap)
    images.pairs = images.pairs === nothing ? nothing : CuVector{PosCell{D,T}}(undef, new_cap)
    if images.order !== nothing
        images.order = (; owners=CuVector{Int32}(undef, new_cap), cells=CuVector{Int32}(undef, new_cap))
    end
    if images.inverse_density !== nothing
        images.inverse_density = CuVector{T}(undef, new_cap)
    end
    if images.pressure !== nothing
        images.pressure = CuVector{T}(undef, new_cap)
    end
    if images.density_gradient !== nothing
        images.density_gradient = CUDA.zeros(SVector{D,T}, new_cap)
    end
    if images.pmass !== nothing
        images.pmass = CUDA.zeros(T, new_cap)
    end
    old_cl = images.cl
    new_cl = CellListWorkspace{D,TP}(new_cap; reach=R, x_reach=Rx,
        max_cells=old_cl.max_cells, deterministic=old_cl.deterministic, partitioned=old_cl.partitioned)
    if images.initialized
        GPUCellGrid.ensure_capacity!(new_cl, Int(old_cl.grid.ncells))
        new_cl.grid = old_cl.grid
        copyto!(new_cl.grid_dev, [old_cl.grid])
    end
    new_cl.generation = old_cl.generation + 1
    images.cl = new_cl
    return true
end

# Grow outside graph capture. Retaining an enclosing grid keeps graph launch
# dimensions and pointers stable while the original particle grid shrinks.
function configure_periodic_images!(images,periodicity,original_grid,kernel)
    D = length(original_grid.dims)
    s = Float64.(cell_size(original_grid,kernel.H))
    lower = ntuple(d -> (original_grid.origin[d]+GPUCellGrid.axis_reach(original_grid, d)-1)*GPUCellGrid.axis_scale(s, d) - 2kernel.H,D)
    upper = ntuple(d -> (original_grid.origin[d]+original_grid.dims[d]-GPUCellGrid.axis_reach(original_grid, d))*GPUCellGrid.axis_scale(s, d) + 2kernel.H,D)
    bounds = (; domain_min=lower,domain_max=upper)
    # The initializer adds transverse image margins itself.
    if !images.initialized
        return initialize_periodic_images!(images,periodicity,bounds,kernel)
    end
    periodicity isa PeriodicBox && return nothing
    grid = images.cl.grid
    scale = GPUCellGrid.bin_scale(grid, kernel.H⁻¹)
    all(d -> begin
        r_d = Int(GPUCellGrid.axis_reach(grid, d))
        sc = Float64(GPUCellGrid.axis_scale(scale, d))
        coordinate_limit = Float64(typemax(Int32))-2r_d-4
        abs((lower[d]-abs(periodicity.translation[d]))*sc) < coordinate_limit &&
            abs((upper[d]+abs(periodicity.translation[d]))*sc) < coordinate_limit
    end,1:D) ||
        throw(ArgumentError("Periodic force-source grid coordinates exceed Int32 indexing"))
    lo = ntuple(d -> d == periodicity.axis ? grid.origin[d] :
        min(grid.origin[d],GPUCellGrid.map_floor(bounds.domain_min[d]-abs(periodicity.translation[d]),Float64(GPUCellGrid.axis_scale(scale, d)))-(GPUCellGrid.axis_reach(grid, d)+Int32(1))),D)
    hi = ntuple(d -> d == periodicity.axis ? grid.origin[d]+grid.dims[d]-Int32(1) :
        max(grid.origin[d]+grid.dims[d]-Int32(1),GPUCellGrid.map_floor(bounds.domain_max[d]+abs(periodicity.translation[d]),Float64(GPUCellGrid.axis_scale(scale, d)))+(GPUCellGrid.axis_reach(grid, d)+Int32(1))),D)
    dims64 = ntuple(d -> Int64(hi[d])-Int64(lo[d])+1,D)
    ncells = prod(Float64.(dims64))
    index_limit = images.cl.partitioned ? (GPUCellGrid.CELL_INDEX_LIMIT ÷ 2) : GPUCellGrid.CELL_INDEX_LIMIT
    0 < ncells <= min(images.cl.max_cells,index_limit) ||
        throw(ArgumentError("Periodic force-source grid exceeds GPUMaxCells"))
    fresh = typeof(grid)(lo,Int32.(dims64),Int32(ncells))
    if fresh != grid
        GPUCellGrid.ensure_capacity!(images.cl,Int(ncells))
        images.cl.grid = fresh
        copyto!(images.cl.grid_dev,[fresh])
        images.cl.generation += 1
    end
    return nothing
end

function initialize_periodic_images!(images, periodicity, scheme, kernel)
    images.initialized && return nothing
    periodicity === nothing && throw(ArgumentError("Periodic images require a periodic boundary"))
    D = length(images.cl.grid.dims)
    # A particle can own at most one image per axis when face strips do not overlap.
    periodic_min_span(periodicity) > 2kernel.H ||
        throw(ArgumentError("Periodic images require a period greater than twice the support radius"))
    all(d -> isfinite(scheme.domain_min[d]) && isfinite(scheme.domain_max[d]) &&
        scheme.domain_min[d] < scheme.domain_max[d],1:D) ||
        throw(ArgumentError("Periodic images require finite, ordered domain bounds"))
    grid0 = images.cl.grid
    scale = GPUCellGrid.bin_scale(grid0, kernel.H⁻¹)
    lower = if periodicity isa PeriodicBox
        ntuple(d -> Float64(periodicity.lower[d]) - kernel.H, D)
    else
        ntuple(D) do d
            d == periodicity.axis ? Float64(periodicity.lower) - kernel.H :
                scheme.domain_min[d] - abs(periodicity.translation[d])
        end
    end
    upper = if periodicity isa PeriodicBox
        ntuple(d -> Float64(periodicity.upper[d]) + kernel.H, D)
    else
        ntuple(D) do d
            d == periodicity.axis ? Float64(periodicity.upper) + kernel.H :
                scheme.domain_max[d] + abs(periodicity.translation[d])
        end
    end
    all(d -> begin
        r_d = Int(GPUCellGrid.axis_reach(grid0, d))
        sc = Float64(GPUCellGrid.axis_scale(scale, d))
        coordinate_limit = Float64(typemax(Int32)) - 2r_d - 4
        abs(lower[d]*sc) < coordinate_limit && abs(upper[d]*sc) < coordinate_limit
    end,1:D) ||
        throw(ArgumentError("Periodic source grid coordinates exceed Int32 indexing"))
    lo = ntuple(d -> GPUCellGrid.map_floor(lower[d],Float64(GPUCellGrid.axis_scale(scale, d))) - (GPUCellGrid.axis_reach(grid0, d)+Int32(1)),D)
    hi = ntuple(d -> GPUCellGrid.map_floor(upper[d],Float64(GPUCellGrid.axis_scale(scale, d))) + (GPUCellGrid.axis_reach(grid0, d)+Int32(1)),D)
    dims64 = ntuple(d -> Int64(hi[d]) - Int64(lo[d]) + 1,D)
    index_limit = images.cl.partitioned ? (GPUCellGrid.CELL_INDEX_LIMIT ÷ 2) : GPUCellGrid.CELL_INDEX_LIMIT
    limit = min(images.cl.max_cells,index_limit)
    ncells = prod(Float64.(dims64))
    all(>(0),dims64) && 0 < ncells <= limit ||
        throw(ArgumentError("Periodic source grid requires $ncells cells; increase GPUMaxCells or narrow the domain bounds"))
    dims = Int32.(dims64)
    grid = typeof(images.cl.grid)(lo,dims,Int32(ncells))
    GPUCellGrid.ensure_capacity!(images.cl,Int(ncells))
    images.cl.grid = grid
    copyto!(images.cl.grid_dev,[grid])
    images.initialized = true
    images.cl.generation += 1
    return nothing
end

@inline function periodic_source_inside(x,grid,scale)
    valid = all(isfinite,x)
    for d in 1:length(x)
        r_d = GPUCellGrid.axis_reach(grid, d)
        # Check before converting coordinates to Int32.
        value = x[d] * GPUCellGrid.axis_scale(scale, d)
        valid &= grid.origin[d] + r_d + 0.5 <= value <=
            grid.origin[d] + grid.dims[d] - r_d - 1.5
    end
    return valid
end

function periodic_reset_kernel!(count,invalid,builds,n,step)
    step_active(step) || return nothing
    @inbounds count[1],invalid[1],builds[1] = n,Int32(0),builds[1]+Int32(1)
    return nothing
end

function periodic_status_kernel!(invalid,step)
    @inbounds if step_active(step) && invalid[1] != 0
        step.i[I_STOP] = STOP_PERIODIC_IMAGES
    end
    return nothing
end
publish_periodic_status!(invalid,::HostStep) = nothing
function publish_periodic_status!(invalid,step::StepState)
    @cuda threads=1 blocks=1 periodic_status_kernel!(invalid,step)
    return nothing
end

@inline function _emit_periodic_copy!(raw, tags, count, invalid, copy_point, vi, ri, svi, kind, grid, scale, tag_val)
    slot = CUDA.atomic_add!(pointer(count), Int32(1)) + Int32(1)
    if slot > length(tags)
        # Signal capacity overflow (2) without overwriting an invalid-position flag (1).
        CUDA.atomic_cas!(pointer(invalid), Int32(0), Int32(2))
        return nothing
    end
    copy_kind = kind
    if !periodic_source_inside(copy_point, grid, scale)
        CUDA.atomic_xchg!(pointer(invalid), Int32(1))
        copy_kind = Frozen
    end
    @inbounds begin
        raw.Position[slot] = copy_point
        raw.Type[slot] = copy_kind
        if raw.VelRho !== nothing
            GPUCellGrid.store_vel_rho!(raw.VelRho, slot, vi, ri)
        else
            raw.Velocity[slot] = vi
            raw.Density[slot] = ri
        end
        if raw.ShiftVelocity !== nothing
            raw.ShiftVelocity[slot] = svi
        end
        tags[slot] = tag_val
    end
    return nothing
end

function periodic_sources_kernel!(raw,tags,count,invalid,x,v,rho,src_vr,src_sv,types,periodicity,H,grid,scale,n,step)
    step_active(step) || return nothing
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        kind = types[i]
        point = kind == Frozen ? x[i] : wrap_periodic_position(x[i],periodicity)
        if kind != Frozen && !periodic_source_inside(point,grid,scale)
            CUDA.atomic_xchg!(pointer(invalid),Int32(1))
            kind = Frozen
        end
        if src_vr !== nothing
            vr = GPUCellGrid.load_vel_rho(src_vr, i)
            vi, ri = vr.vel, vr.rho
        else
            vi, ri = v[i], rho[i]
        end
        svi = (raw.ShiftVelocity !== nothing && src_sv !== nothing) ? src_sv[i] : zero(vi)
        raw.Position[i], raw.Type[i] = point, kind
        if raw.VelRho !== nothing
            GPUCellGrid.store_vel_rho!(raw.VelRho, i, vi, ri)
        else
            raw.Velocity[i], raw.Density[i] = vi, ri
        end
        if raw.ShiftVelocity !== nothing
            raw.ShiftVelocity[i] = svi
        end
        tags[i] = i
        if kind != Frozen
            if periodicity isa PeriodicBox{2}
                sx = point[1] < periodicity.lower[1] + H ? 1 : point[1] > periodicity.upper[1] - H ? -1 : 0
                sy = point[2] < periodicity.lower[2] + H ? 1 : point[2] > periodicity.upper[2] - H ? -1 : 0
                Lx, Ly = periodicity.lengths[1], periodicity.lengths[2]
                sx != 0 && _emit_periodic_copy!(raw, tags, count, invalid, SVector(point[1] + sx * Lx, point[2]), vi, ri, svi, kind, grid, scale, Int32(1) * n + i)
                sy != 0 && _emit_periodic_copy!(raw, tags, count, invalid, SVector(point[1], point[2] + sy * Ly), vi, ri, svi, kind, grid, scale, Int32(2) * n + i)
                (sx != 0 && sy != 0) && _emit_periodic_copy!(raw, tags, count, invalid, SVector(point[1] + sx * Lx, point[2] + sy * Ly), vi, ri, svi, kind, grid, scale, Int32(3) * n + i)
            elseif periodicity isa PeriodicBox{3}
                sx = point[1] < periodicity.lower[1] + H ? 1 : point[1] > periodicity.upper[1] - H ? -1 : 0
                sy = point[2] < periodicity.lower[2] + H ? 1 : point[2] > periodicity.upper[2] - H ? -1 : 0
                sz = point[3] < periodicity.lower[3] + H ? 1 : point[3] > periodicity.upper[3] - H ? -1 : 0
                Lx, Ly, Lz = periodicity.lengths[1], periodicity.lengths[2], periodicity.lengths[3]
                sx != 0 && _emit_periodic_copy!(raw, tags, count, invalid, SVector(point[1] + sx * Lx, point[2], point[3]), vi, ri, svi, kind, grid, scale, Int32(1) * n + i)
                sy != 0 && _emit_periodic_copy!(raw, tags, count, invalid, SVector(point[1], point[2] + sy * Ly, point[3]), vi, ri, svi, kind, grid, scale, Int32(2) * n + i)
                sz != 0 && _emit_periodic_copy!(raw, tags, count, invalid, SVector(point[1], point[2], point[3] + sz * Lz), vi, ri, svi, kind, grid, scale, Int32(3) * n + i)
                (sx != 0 && sy != 0) && _emit_periodic_copy!(raw, tags, count, invalid, SVector(point[1] + sx * Lx, point[2] + sy * Ly, point[3]), vi, ri, svi, kind, grid, scale, Int32(4) * n + i)
                (sx != 0 && sz != 0) && _emit_periodic_copy!(raw, tags, count, invalid, SVector(point[1] + sx * Lx, point[2], point[3] + sz * Lz), vi, ri, svi, kind, grid, scale, Int32(5) * n + i)
                (sy != 0 && sz != 0) && _emit_periodic_copy!(raw, tags, count, invalid, SVector(point[1], point[2] + sy * Ly, point[3] + sz * Lz), vi, ri, svi, kind, grid, scale, Int32(6) * n + i)
                (sx != 0 && sy != 0 && sz != 0) && _emit_periodic_copy!(raw, tags, count, invalid, SVector(point[1] + sx * Lx, point[2] + sy * Ly, point[3] + sz * Lz), vi, ri, svi, kind, grid, scale, Int32(7) * n + i)
            else
                axial = point[periodicity.axis]
                direction = axial < periodicity.lower + H ? -1 : axial > periodicity.upper - H ? 1 : 0
                if direction != 0
                    copy_point = point + direction * periodicity.translation
                    _emit_periodic_copy!(raw, tags, count, invalid, copy_point, vi, ri, svi, kind, grid, scale, n + i)
                end
            end
        end
    end
    return nothing
end

function periodic_hist_kernel!(ids,counts,raw,count,scale,grid,capacity,step)
    step_active(step) || return nothing
    i = thread_index()
    @inbounds if i <= capacity && i <= count[1]
        c = raw.Type[i] == Frozen ? Int32(1) : GPUCellGrid.linear_cell(grid,GPUCellGrid.cell_coords(raw.Position[i],scale))
        ids[i] = c
        CUDA.atomic_add!(pointer(counts,c),Int32(1))
    end
    return nothing
end

function periodic_partitioned_hist_kernel!(ids,counts,raw,count,scale,grid,capacity,step)
    step_active(step) || return nothing
    i = thread_index()
    @inbounds if i <= capacity && i <= count[1]
        t = raw.Type[i]
        c = t == Frozen ? Int32(1) : GPUCellGrid.linear_cell(grid,GPUCellGrid.cell_coords(raw.Position[i],scale))
        ids[i] = c
        idx = t == Fluid ? c : grid.ncells + c
        CUDA.atomic_add!(pointer(counts,idx),Int32(1))
    end
    return nothing
end

function periodic_scatter_kernel!(perm,counts,starts,ids,count,capacity,step)
    step_active(step) || return nothing
    i = thread_index()
    @inbounds if i <= capacity && i <= count[1]
        c = ids[i]
        slot = starts[c] + CUDA.atomic_add!(pointer(counts,c),Int32(1)) + Int32(1)
        perm[slot] = i
    end
    return nothing
end

function periodic_partitioned_scatter_kernel!(perm,counts,starts,ids,types,n_fluid_dev,count,grid,
        multi_cells,multi_count,capacity,step)
    step_active(step) || return nothing
    i = thread_index()
    emit = false
    idx = Int32(0)
    @inbounds if i <= capacity && i <= count[1]
        i == Int32(1) && (n_fluid_dev[1] = starts[grid.ncells + Int32(1)])
        c = ids[i]
        idx = types[i] == Fluid ? c : grid.ncells + c
        k = CUDA.atomic_add!(pointer(counts,idx),Int32(1))
        perm[starts[idx] + k + Int32(1)] = i
        emit = (multi_cells !== nothing) & (k == Int32(1)) & (c != Int32(1))
    end
    multi_cells === nothing || GPUCellGrid.warp_emit_multi_cell!(multi_cells,multi_count,emit,idx)
    return nothing
end

@inline function warp_oddeven_sort_tags_range!(perm, tags, lo::Int32, hi::Int32, lane::Int32)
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
                        va = perm[lo + a]
                        vb = perm[lo + b]
                        if tags[va] > tags[vb]
                            perm[lo + a] = vb
                            perm[lo + b] = va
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

function compact_periodic_sort_kernel!(perm,starts,tags,multi_cells,multi_count,step)
    step_active(step) || return nothing
    t = thread_index()
    m = @inbounds multi_count[1]
    valid = t <= m
    lo = Int32(1)
    hi = Int32(0)
    if valid
        @inbounds begin
            c = multi_cells[t]
            lo = starts[c] + Int32(1)
            hi = starts[c + Int32(1)]
        end
    end
    len = hi - lo + Int32(1)
    if valid && len >= Int32(2) && len <= Int32(32)
        @inbounds begin
            k = lo + Int32(1)
            while k <= hi
                value = perm[k]
                tval = tags[value]
                j = k - Int32(1)
                while j >= lo && tags[perm[j]] > tval
                    perm[j + Int32(1)] = perm[j]
                    j -= Int32(1)
                end
                perm[j + Int32(1)] = value
                k += Int32(1)
            end
        end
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
            warp_oddeven_sort_tags_range!(perm, tags, c_lo, c_hi, lane)
        end
    end
    return nothing
end

function periodic_sort_kernel!(perm,starts,tags,grid,step)
    step_active(step) || return nothing
    c = thread_index()
    # Inactive particles share the reserved corner cell; its order is irrelevant.
    (c <= 1 || c > grid.ncells) && return nothing
    @inbounds begin
        lo,hi = starts[c]+Int32(1),starts[c+Int32(1)]
        k = lo+Int32(1)
        while k <= hi
            value = perm[k]
            m = k-Int32(1)
            while m >= lo && tags[perm[m]] > tags[value]
                perm[m+Int32(1)] = perm[m]
                m -= Int32(1)
            end
            perm[m+Int32(1)] = value
            k += Int32(1)
        end
    end
    return nothing
end

@inline function _periodic_owner_index(tag::Int32, n::Int32)
    owner = tag
    while owner > n
        owner -= n
    end
    return owner
end

function periodic_gather_kernel!(sorted,pairs,cells,targets,raw,tags,perm,ids,count,grid,s,n,capacity,
        order,original_cells,inverse_density,pressure,constants,step)
    step_active(step) || return nothing
    i = thread_index()
    @inbounds if i <= capacity && i <= count[1]
        old = perm[i]
        raw_pos = raw.Pos4 !== nothing ? raw.Pos4 : raw.Position
        sorted_pos = sorted.Pos4 !== nothing ? sorted.Pos4 : sorted.Position
        if raw.VelRho !== nothing
            GPUCellGrid.gather_fields!(i,old,(raw_pos,raw.VelRho,raw.Type),(sorted_pos,sorted.VelRho,sorted.Type))
        else
            GPUCellGrid.gather_fields!(i,old,(raw_pos,raw.Velocity,raw.Density,raw.Type),(sorted_pos,sorted.Velocity,sorted.Density,sorted.Type))
        end
        if raw.ShiftVelocity !== nothing
            sorted.ShiftVelocity[i] = raw.ShiftVelocity[old]
        end
        c = ids[old]
        cells[i] = c
        pairs === nothing || (pairs[i] = pos_cell(raw.Position[old],c,grid,s))
        tag = tags[old]
        tag <= n && (targets[tag] = i)
        if order !== nothing
            owner = _periodic_owner_index(tag, n)
            order.owners[i] = owner
            order.cells[i] = original_cells[owner]
        end
        if inverse_density !== nothing
            density = sorted.Density[i]
            GPUKernels.store_inverse_density!(inverse_density,i,density)
            GPUKernels.store_pressure!(pressure,i,EquationOfStateGamma7(density,constants.c₀,constants.ρ₀,inv(constants.ρ₀),constants.BackgroundPressure))
        end
    end
    return nothing
end

function build_periodic_images!(images,x,v,rho,types,periodicity,scheme,kernel;
        original_cells=nothing,constants=nothing,step=HostStep(0.0,0.0),shift_velocity=nothing)
    # The initial batch stops for an original-grid rebuild before any force
    # evaluation. Its graph preparation must remain a harmless no-op.
    !images.initialized && scheme === nothing && return nothing
    images.initialized || initialize_periodic_images!(images,periodicity,scheme,kernel)
    images.order === nothing || original_cells !== nothing || throw(ArgumentError("Periodic sources require original cell IDs for reference pair orientation"))
    images.inverse_density === nothing || constants !== nothing || throw(ArgumentError("Cached periodic sources require simulation constants"))
    n,capacity = length(types),length(images.tags)
    cl = images.cl
    grid = cl.grid
    scale = GPUCellGrid.bin_scale(grid,kernel.H⁻¹)
    threads = 256
    src_vr = vel_rho_pair(v, rho)
    @cuda threads=1 blocks=1 periodic_reset_kernel!(images.count,images.invalid,images.builds,Int32(n),step)
    @cuda threads=threads blocks=cld(n,threads) periodic_sources_kernel!(images.raw,images.tags,
        images.count,images.invalid,x,v,rho,src_vr,shift_velocity,types,periodicity,kernel.H,grid,scale,Int32(n),step)
    if step isa HostStep && Array(images.invalid)[1] == Int32(2)
        needed = Int(Array(images.count)[1])
        ensure_periodic_image_capacity!(images, needed)
        return build_periodic_images!(images,x,v,rho,types,periodicity,scheme,kernel;
            original_cells,constants,step,shift_velocity)
    end
    publish_periodic_status!(images.invalid,step)
    if cl.partitioned
        total_cells = 2 * Int(grid.ncells)
        counts = view(cl.Counts, 1:total_cells)
        fill!(counts, Int32(0))
        @cuda threads=threads blocks=cld(capacity,threads) periodic_partitioned_hist_kernel!(cl.CellIDScratch,cl.Counts,
            images.raw,images.count,scale,grid,Int32(capacity),step)
        multi_cells = cl.deterministic ? cl.MultiCells : nothing
        multi_count = cl.deterministic ? cl.MultiCellCount : nothing
        GPUCellGrid.scan_int32!(cl.scan_ws, view(cl.CellStart, 2:(total_cells + 1)), counts;
            inclusive=true, clear_input=true, zero_head=cl.CellStart, zero_count=multi_count)
        @cuda threads=threads blocks=cld(capacity,threads) periodic_partitioned_scatter_kernel!(cl.Perm,cl.Counts,
            cl.CellStart,cl.CellIDScratch,images.raw.Type,cl.n_fluid_dev,images.count,grid,
            multi_cells,multi_count,Int32(capacity),step)
        if cl.deterministic && capacity >= 2
            sort_blocks = cld(min(total_cells, capacity ÷ 2), threads)
            @cuda threads=threads blocks=sort_blocks compact_periodic_sort_kernel!(
                cl.Perm,cl.CellStart,images.tags,cl.MultiCells,cl.MultiCellCount,step)
        end
    else
        counts = view(cl.Counts,1:grid.ncells)
        fill!(counts,Int32(0))
        @cuda threads=threads blocks=cld(capacity,threads) periodic_hist_kernel!(cl.CellIDScratch,cl.Counts,
            images.raw,images.count,scale,grid,Int32(capacity),step)
        GPUCellGrid.scan_int32!(cl.scan_ws,view(cl.CellStart,2:grid.ncells+1),counts;
            inclusive=true, clear_input=true, zero_head=cl.CellStart)
        @cuda threads=threads blocks=cld(capacity,threads) periodic_scatter_kernel!(cl.Perm,cl.Counts,
            cl.CellStart,cl.CellIDScratch,images.count,Int32(capacity),step)
        if cl.deterministic
            @cuda threads=threads blocks=cld(grid.ncells,threads) periodic_sort_kernel!(cl.Perm,cl.CellStart,images.tags,grid,step)
        end
    end
    @cuda threads=threads blocks=cld(capacity,threads) periodic_gather_kernel!(images.sorted,images.pairs,
        images.cells,images.targets,images.raw,images.tags,cl.Perm,cl.CellIDScratch,images.count,
        grid,cell_size(grid,kernel.H),Int32(n),Int32(capacity),images.order,original_cells,
        images.inverse_density,images.pressure,constants,step)
    return nothing
end

function periodic_density_gradient_kernel!(dst, src, tags, perm, count, n::Int32, capacity::Int32, step)
    step_active(step) || return nothing
    i = thread_index()
    @inbounds if i <= capacity && i <= count[1]
        owner = _periodic_owner_index(tags[perm[i]], n)
        dst[i] = src[owner]
    end
    return nothing
end

function gather_periodic_density_gradient!(images, src, n::Integer, step)
    dst = images.density_gradient
    dst === nothing && throw(ArgumentError("PeriodicImageWorkspace density_gradient buffer was not allocated; allocate with density_gradient = true"))
    capacity = length(images.tags)
    threads = 256
    @cuda threads=threads blocks=cld(capacity, threads) periodic_density_gradient_kernel!(
        dst, src, images.tags, images.cl.Perm, images.count, Int32(n), Int32(capacity), step)
    return nothing
end

function gather_periodic_pmass!(images, src, n::Integer, step)
    dst = images.pmass
    dst === nothing && throw(ArgumentError("PeriodicImageWorkspace pmass buffer was not allocated; allocate with pmass = true"))
    capacity = length(images.tags)
    threads = 256
    @cuda threads=threads blocks=cld(capacity, threads) periodic_density_gradient_kernel!(
        dst, src, images.tags, images.cl.Perm, images.count, Int32(n), Int32(capacity), step)
    return nothing
end
