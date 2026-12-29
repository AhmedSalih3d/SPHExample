# Included in VariableResolution. A restartable device phase machine keeps
# capacity growth on the host without repeating an integration or mass flux.
# StepState slots retain dt/time/deadline/iteration/stop; F_DX is reused for
# the previous predictor's timestep limit. Phases: 0 accepted forces/predict;
# 1–2 predictor rebuilds; 3 predictor forces/correct/retire; 4–5 accepted
# rebuilds; 6 flux/exchange; 7–8 conditional creation rebuilds; 9 commit.
struct ResolutionPool{O,R}
    count::CuVector{Int32} # live prefix (may contain newly retired holes), spare, rebuilds
    owners::O
    owner_scratch::O
    reduction::R
end

const _POOL_OWNERS_DEFAULT = :default

function ResolutionPool(host, initial_count; standard=false, owners=_POOL_OWNERS_DEFAULT, owner_scratch=_POOL_OWNERS_DEFAULT)
    if owners === _POOL_OWNERS_DEFAULT
        host_owners = zeros(Int32, length(host))
        indices = findall(!iszero, host.GhostPoints)
        host_owners[indices] = Int32.(eachindex(indices))
        owners = CuArray(host_owners)
    end
    if owner_scratch === _POOL_OWNERS_DEFAULT
        owner_scratch = owners === nothing ? nothing : CuVector{Int32}(undef, length(owners))
    end
    reduction = standard ? ReductionWorkspace{SVector{3,eltype(host.Density)}}(length(host)) : nothing
    return ResolutionPool(CuArray(Int32[initial_count, 0, 0]), owners, owner_scratch, reduction)
end

struct ResolutionStep{F,I,P,A}
    f::F
    i::I
    count::P
    allocation::A
    phase::Int32
    created_only::Bool
end
ResolutionStep(state, domain, phase; created_only = false) = ResolutionStep(
    state.f, state.i, domain.pool.count, hasproperty(domain, :allocation) ? domain.allocation : nothing,
    Int32(phase), created_only)
Adapt.@adapt_structure ResolutionStep

@inline GPUStepState.step_active(s::ResolutionStep) = @inbounds s.i[1] == 0 && s.i[2] == s.phase &&
    (s.allocation === nothing || !s.created_only || s.allocation[1] > 0)
@inline GPUStepState.step_dt(s::ResolutionStep) = @inbounds s.f[1]
@inline GPUStepState.step_time(s::ResolutionStep) = @inbounds s.f[2]
@inline GPUStepState.step_particle_count(s::ResolutionStep, n) = @inbounds min(n, s.count[1])
@inline GPUCellGrid.grid_build_needed(s::ResolutionStep) = GPUStepState.step_active(s)
@inline GPUCellGrid.publish_grid_state!(::ResolutionStep, state) = nothing

# The normal integrators keep arithmetic in the working precision while the
# refinement controller and reference scheme retain their Float64 clock.
struct ResolutionArithmeticStep{T,S}
    step::S
end
ResolutionArithmeticStep{T}(step) where T = ResolutionArithmeticStep{T,typeof(step)}(step)
Adapt.adapt_structure(to,s::ResolutionArithmeticStep{T}) where T = ResolutionArithmeticStep{T}(Adapt.adapt(to,s.step))
@inline GPUStepState.step_active(s::ResolutionArithmeticStep) = GPUStepState.step_active(s.step)
@inline GPUStepState.step_dt(s::ResolutionArithmeticStep{T}) where T = T(GPUStepState.step_dt(s.step))
@inline GPUStepState.step_time(s::ResolutionArithmeticStep) = GPUStepState.step_time(s.step)
@inline GPUStepState.step_particle_count(s::ResolutionArithmeticStep,n) = GPUStepState.step_particle_count(s.step,n)

const RESOLUTION_CAPACITY = Int32(3)
const RESOLUTION_GRID_ERROR = Int32(4)
const RESOLUTION_RESERVE_ERROR = Int32(5)
const RESOLUTION_STATE_ERROR = Int32(6)
const RESOLUTION_MOTION_ERROR = Int32(7)
const RESOLUTION_BODY_CLEARANCE_ERROR = Int32(8)

function resolution_timestep_limit_kernel!(step,limit)
    GPUStepState.step_active(step) || return nothing
    @inbounds step.f[1] = min(step.f[1],limit)
    return nothing
end

function resolution_phase_kernel!(step, next)
    GPUStepState.step_active(step) || return nothing
    @inbounds step.i[2] = next
    return nothing
end

function resolution_clear_kernel!(values, step)
    GPUStepState.step_active(step) || return nothing
    i = thread_index()
    @inbounds i <= length(values) && (values[i] = 0)
    return nothing
end

function resolution_scan_block_kernel!(out, input, sums, n, inclusive, step)
    GPUStepState.step_active(step) || return nothing
    GPUCellGrid.scan_block_kernel!(out, input, sums, n, inclusive)
    return nothing
end
function resolution_scan_offsets_kernel!(out, offsets, n, step)
    GPUStepState.step_active(step) || return nothing
    GPUCellGrid.scan_add_offsets_kernel!(out, offsets, n)
    return nothing
end
function resolution_scan!(ws, out, input, n, step, level = 1; inclusive = true)
    blocks = cld(n, 256)
    sums, offsets = ws.sums[level], ws.offsets[level]
    @cuda threads=256 blocks=blocks resolution_scan_block_kernel!(out,input,sums,Int32(n),inclusive,step)
    if blocks > 1
        resolution_scan!(ws, offsets, sums, blocks, step, level + 1; inclusive = false)
        @cuda threads=GPUCellGrid.SCAN_OFFSET_THREADS blocks=blocks resolution_scan_offsets_kernel!(out,offsets,Int32(n),step)
    end
end

function resolution_bbox_kernel!(partial, invalid, positions, types, n, step, dimension)
    GPUStepState.step_active(step) || return nothing
    TP = eltype(positions)
    GPUCellGrid.bbox_reduce_scalar_kernel!(partial,invalid,positions,types,
        GPUStepState.step_particle_count(step,n),TP(Inf),TP(-Inf),step,dimension)
    return nothing
end
function resolution_grid_status_kernel!(status, step)
    GPUStepState.step_active(step) || return nothing
    @inbounds begin
        code = status[1].status
        if code != GRID_OK
            step.i[1] = code == GRID_CAPACITY ? RESOLUTION_CAPACITY : RESOLUTION_GRID_ERROR
        end
    end
    return nothing
end

function resolution_grid_metadata_kernel!(step,dimension,reach_val,x_reach_val,args...)
    GPUStepState.step_active(step) || return nothing
    GPUCellGrid.finish_grid_metadata_kernel!(args...,step,dimension,reach_val,x_reach_val)
    return nothing
end

function resolution_histogram_kernel!(ids, counts, positions, types, inv_cell, gridarg, step, n)
    GPUStepState.step_active(step) || return nothing
    i = thread_index()
    i > GPUStepState.step_particle_count(step,n) && return nothing
    @inbounds begin
        c = types[i] == Frozen ? Int32(0) : linear_cell(load_grid(gridarg),cell_coords(positions[i],inv_cell))
        ids[i] = c
        c == 0 || CUDA.atomic_add!(pointer(counts,c),Int32(1))
    end
    return nothing
end
function resolution_partitioned_histogram_kernel!(ids, counts, positions, types, inv_cell, gridarg, step, n)
    GPUStepState.step_active(step) || return nothing
    i = thread_index()
    i > GPUStepState.step_particle_count(step,n) && return nothing
    @inbounds begin
        grid = load_grid(gridarg)
        t = types[i]
        c = t == Frozen ? Int32(0) : linear_cell(grid,cell_coords(positions[i],inv_cell))
        ids[i] = c
        if c != 0
            idx = t == Fluid ? c : grid.ncells + c
            CUDA.atomic_add!(pointer(counts,idx),Int32(1))
        end
    end
    return nothing
end
function resolution_scatter_kernel!(perm, counts, starts, ids, step, n)
    GPUStepState.step_active(step) || return nothing
    i = thread_index()
    i > GPUStepState.step_particle_count(step,n) && return nothing
    @inbounds begin
        c = ids[i]
        if c != 0
            slot = starts[c] + CUDA.atomic_add!(pointer(counts,c),Int32(1)) + Int32(1)
            perm[slot] = i
        end
    end
    return nothing
end
function resolution_partitioned_scatter_kernel!(perm, counts, starts, ids, types, gridarg, step, n)
    GPUStepState.step_active(step) || return nothing
    i = thread_index()
    i > GPUStepState.step_particle_count(step,n) && return nothing
    @inbounds begin
        c = ids[i]
        if c != 0
            idx = types[i] == Fluid ? c : load_grid(gridarg).ncells + c
            slot = starts[idx] + CUDA.atomic_add!(pointer(counts,idx),Int32(1)) + Int32(1)
            perm[slot] = i
        end
    end
    return nothing
end
function resolution_sort_kernel!(perm, starts, grid, step)
    GPUStepState.step_active(step) || return nothing
    GPUCellGrid.cell_sort_kernel!(perm,starts,grid,Int32(1))
    return nothing
end
function resolution_partitioned_sort_kernel!(perm, starts, gridarg, step)
    GPUStepState.step_active(step) || return nothing
    grid = load_grid(gridarg)
    c = thread_index()
    c > Int32(2) * grid.ncells && return nothing
    @inbounds begin
        lo = starts[c] + Int32(1)
        hi = starts[c + Int32(1)]
        GPUCellGrid.insertion_sort_range!(perm, lo, hi)
    end
    return nothing
end
function resolution_wall_row_mask_kernel!(mask, wall_starts, gridarg, step)
    GPUStepState.step_active(step) || return nothing
    GPUCellGrid.build_wall_row_mask_kernel!(mask, wall_starts, gridarg)
    return nothing
end
function resolution_gather_kernel!(perm, srcs, dsts, starts, step)
    GPUStepState.step_active(step) || return nothing
    @inbounds GPUCellGrid.gather_kernel!(perm,srcs,dsts,starts[end])
    return nothing
end
function resolution_copyback_kernel!(srcs, dsts, cellids, sorted_ids, owners, sorted_owners,
        ghost_index, types, ghosts, normals, starts, step,
        acc = nothing, rate = nothing, gridarg = nothing)
    GPUStepState.step_active(step) || return nothing
    i = thread_index()
    @inbounds begin
        if i <= starts[end]
            GPUCellGrid.gather_fields!(i,i,srcs,dsts)
            cellids[i] = sorted_ids[i]
            if owners !== nothing
                slot = sorted_owners[i]
                owners[i] = slot
                slot == 0 || (ghost_index[slot] = i)
            end
            if acc !== nothing && i > starts[load_grid(gridarg).ncells + Int32(1)]
                acc[i] = zero(eltype(acc))
                rate[i] = zero(eltype(rate))
            end
        elseif i <= step.count[1]
            types[i] = Frozen
            if ghosts !== nothing
                ghosts[i] = zero(eltype(ghosts))
                normals[i] = zero(eltype(normals))
            end
            owners === nothing || (owners[i] = 0)
        end
    end
    return nothing
end
function resolution_rebuild_finish_kernel!(starts, step, n_fluid_dev = nothing, gridarg = nothing)
    GPUStepState.step_active(step) || return nothing
    @inbounds begin
        step.count[1] = starts[end]
        step.count[3] += 1
        n_fluid_dev === nothing || (n_fluid_dev[1] = starts[load_grid(gridarg).ncells + Int32(1)])
    end
    return nothing
end
function resolution_refresh_ghost_cache_kernel!(cache, Position, Pairs, GhostPoints, GhostIndex,
        ParticleType, CellStart, gridarg, SimKernel, compact, fluid_only, nghost, step)
    GPUStepState.step_active(step) || return nothing
    GPUKernels.refresh_ghost_query_cache_kernel!(cache, Position, Pairs, GhostPoints, GhostIndex,
        ParticleType, CellStart, gridarg, SimKernel, compact, fluid_only, nghost)
    return nothing
end

const RESOLUTION_FIELDS = (:Position, :Velocity, :Density, :Type, :ID, :GroupMarker, :GhostPoints, :GhostNormals)
const RESOLUTION_PACKED_FIELDS = (:Position, :VelRho, :Type, :ID, :GroupMarker, :GhostPoints, :GhostNormals)
const RESOLUTION_FIELDS_NO_GHOST = (:Position, :Velocity, :Density, :Type, :ID, :GroupMarker)
const RESOLUTION_PACKED_FIELDS_NO_GHOST = (:Position, :VelRho, :Type, :ID, :GroupMarker)

function enqueue_resolution_rebuild!(domain, step)
    p,c,pool = domain.particles,domain.cells,domain.pool
    n = length(p)
    D, TP, R, Rx = typeof(c).parameters[1:4]
    dimension = Val(D)
    reach_val, x_reach_val = Val(R), Val(Rx)
    inv_cell = bin_scale(CellGrid{D, R, Rx}(), domain.kernel.H⁻¹)
    total_bins = length(c.Counts)
    capacity = c.partitioned ? (total_bins ÷ 2) : total_bins
    max_limit = Int64(c.partitioned ? min(c.max_cells, GPUCellGrid.CELL_INDEX_LIMIT ÷ 2) : c.max_cells)
    expansion = ntuple(_ -> (true,true), D)
    blocks = cld(n,256)
    @cuda threads=256 blocks=c.bbox_ws.nblocks resolution_bbox_kernel!(c.bbox_ws.partial,
        c.bbox_ws.invalid,reinterpret(TP,p.Position),p.Type,Int32(n),step,dimension)
    # Retain allocated bounds and expand on the device. An empty pool retains
    # the last valid grid, so all-fluid domains can empty and refill safely.
    @cuda threads=256 blocks=1 resolution_grid_metadata_kernel!(step,dimension,reach_val,x_reach_val,
        c.grid_dev,c.grid_state_dev,c.bbox_ws.partial,c.bbox_ws.invalid,Int32(c.bbox_ws.nblocks),
        TP(Inf),TP(-Inf),inv_cell,max_limit,Int64(capacity),true,expansion,true,nothing)
    @cuda threads=1 resolution_grid_status_kernel!(c.grid_state_dev,step)
    @cuda threads=256 blocks=cld(total_bins,256) resolution_clear_kernel!(c.Counts,step)
    @cuda threads=1 resolution_clear_kernel!(view(c.CellStart,1:1),step)
    if c.partitioned
        @cuda threads=256 blocks=blocks resolution_partitioned_histogram_kernel!(c.CellIDScratch,c.Counts,
            p.Position,p.Type,inv_cell,c.grid_dev,step,Int32(n))
    else
        @cuda threads=256 blocks=blocks resolution_histogram_kernel!(c.CellIDScratch,c.Counts,
            p.Position,p.Type,inv_cell,c.grid_dev,step,Int32(n))
    end
    resolution_scan!(c.scan_ws,view(c.CellStart,2:total_bins+1),c.Counts,total_bins,step)
    @cuda threads=256 blocks=cld(total_bins,256) resolution_clear_kernel!(c.Counts,step)
    if c.partitioned
        @cuda threads=256 blocks=blocks resolution_partitioned_scatter_kernel!(c.Perm,c.Counts,c.CellStart,
            c.CellIDScratch,p.Type,c.grid_dev,step,Int32(n))
    else
        @cuda threads=256 blocks=blocks resolution_scatter_kernel!(c.Perm,c.Counts,c.CellStart,
            c.CellIDScratch,step,Int32(n))
    end
    if c.deterministic
        if c.partitioned
            @cuda threads=256 blocks=cld(total_bins,256) resolution_partitioned_sort_kernel!(c.Perm,c.CellStart,c.grid_dev,step)
        else
            @cuda threads=256 blocks=cld(capacity,256) resolution_sort_kernel!(c.Perm,c.CellStart,c.grid_dev,step)
        end
    end
    if c.partitioned && !isempty(c.WallRowMask)
        @cuda threads=256 blocks=cld(capacity,256) resolution_wall_row_mask_kernel!(c.WallRowMask,c.WallCellStart,c.grid_dev,step)
    end
    sort_ghosts = p.BoundarySlot === nothing && !isempty(p.GhostPoints)
    fields = if p.VelRho !== nothing
        sort_ghosts ? RESOLUTION_PACKED_FIELDS : RESOLUTION_PACKED_FIELDS_NO_GHOST
    else
        sort_ghosts ? RESOLUTION_FIELDS : RESOLUTION_FIELDS_NO_GHOST
    end
    srcs = pool.owners === nothing ?
        (map(f -> getproperty(p,f),fields)...,c.CellIDScratch) :
        (map(f -> getproperty(p,f),fields)...,c.CellIDScratch,pool.owners)
    dsts = pool.owners === nothing ?
        (map(f -> getproperty(p.scratch,f),fields)...,p.CellID) :
        (map(f -> getproperty(p.scratch,f),fields)...,p.CellID,pool.owner_scratch)
    if domain.attachment !== nothing
        srcs = (srcs...,domain.attachment.slots)
        dsts = (dsts...,domain.attachment.scratch)
    end
    if domain.prescribed !== nothing
        srcs = (srcs...,domain.prescribed.slots)
        dsts = (dsts...,domain.prescribed.scratch)
    end
    @cuda threads=256 blocks=blocks resolution_gather_kernel!(c.Perm,srcs,dsts,c.CellStart,step)
    # Stable pointers let one graph survive every reorder. Only the live prefix
    # is copied; capacity tails do not enter either sorting pass.
    zero_wall_acc = c.partitioned && domain.boundary_mode isa ClonedPressureBoundary &&
        domain.attachment === nothing && domain.prescribed === nothing
    @cuda threads=256 blocks=blocks resolution_copyback_kernel!(
        map(f -> getproperty(p.scratch,f),fields),map(f -> getproperty(p,f),fields),
        p.CellID,p.CellID,pool.owners,pool.owner_scratch,p.GhostIndex,p.Type,
        sort_ghosts ? p.GhostPoints : nothing, sort_ghosts ? p.GhostNormals : nothing, c.CellStart,step,
        zero_wall_acc ? p.Acceleration : nothing, zero_wall_acc ? domain.support.dρdtI : nothing,
        zero_wall_acc ? c.grid_dev : nothing)
    if domain.attachment !== nothing
        a = domain.attachment
        @cuda threads=256 blocks=blocks resolution_body_indices_kernel!(a.slots,a.scratch,a.indices,c.CellStart,step)
    end
    if domain.prescribed !== nothing
        a = domain.prescribed
        @cuda threads=256 blocks=blocks resolution_body_indices_kernel!(a.slots,a.scratch,a.indices,c.CellStart,step)
    end
    @cuda threads=1 resolution_rebuild_finish_kernel!(c.CellStart,step,
        c.partitioned ? c.n_fluid_dev : nothing, c.partitioned ? c.grid_dev : nothing)
    if domain.ghost_cache !== nothing && !isempty(p.GhostIndex)
        ng = length(p.GhostIndex)
        pairs = domain.support.PosCells === nothing ? p.Position : domain.support.PosCells
        @cuda threads=256 blocks=cld(ng,256) resolution_refresh_ghost_cache_kernel!(
            domain.ghost_cache, p.Position, pairs, p.GhostPoints, p.GhostIndex, p.Type,
            c.CellStart, c.grid_dev, domain.kernel, Val(p.BoundarySlot !== nothing), Val(c.partitioned), Int32(ng), step)
    end
    return nothing
end

function resolution_criteria_kernel!(partial, velocity, acceleration, types, viscous, step, n)
    GPUStepState.step_active(step) || return nothing
    GPUKernels.dual_criteria_kernel!(partial,velocity,acceleration,types,viscous,
        GPUStepState.step_particle_count(step,n),nothing,nothing)
    return nothing
end
function resident_force_stage!(domain, step; density_diffusion=LinearDensityDiffusion(),viscosity=ArtificialViscosity(),scheme=DualSPHysicsSymplectic(),
        correct_boundary=true,compute_shifting=false,include_gravity=Val(false),half=false,interaction=(;))
    p,s,c,k = domain.particles,domain.support,domain.cells,domain.kernel
    mdbc = get(interaction, :mdbc, (;))
    force = get(interaction, :force, (;))
    s.PosCells === nothing || launch_pos_cells!(s.PosCells,p.Position,p.CellID,c.grid_dev,step,k)
    compact_ghosts = Val(p.BoundarySlot !== nothing)
    if domain.boundary_mode isa SalihBC
        f = domain.attachment === nothing ? nothing : domain.attachment.floating
        floating = SPHCellList.floating_mdbc_state((;gpu=p,floating=f),half)
        GPUKernels.launch_fluid_wall_normals!(s.boundary_data,p.Position,p.Type,p.CellID,
            c.partitioned ? wall_cell_start(c) : c.CellStart,c.grid_dev,step,k;
            wall_row_mask=c.partitioned ? wall_row_mask(c) : nothing)
        GPUKernels.launch_salih_bc!(p.Density,p.Position,p.Velocity,
            p.GhostIndex,p.Type,c.CellStart,c.grid_dev,step,k,domain.constants,s.boundary_data;
            floating_state=floating,fluid_only=Val(c.partitioned),vel_rho=p.VelRho,
            threads=get(mdbc, :threads, 128))
    elseif domain.boundary_mode isa UpdatedMDBC
        f = domain.attachment === nothing ? nothing : domain.attachment.floating
        floating = SPHCellList.floating_mdbc_state((;gpu=p,floating=f),half)
        GPUKernels.launch_updated_mdbc!(p.Density,p.Position,p.Velocity,p.GhostPoints,p.GhostNormals,
            p.GhostIndex,p.Type,c.CellStart,c.grid_dev,step,k,domain.constants,s.boundary_data;
            pos_cells=s.PosCells,compact_ghosts,floating_state=floating,
            fluid_only=Val(c.partitioned),vel_rho=p.VelRho,ghost_cache=domain.ghost_cache,mdbc...)
    elseif correct_boundary && !(domain.boundary_mode isa NoMDBC)
        launch_mdbc!(p.Density,p.Position,p.GhostPoints,p.GhostIndex,p.Type,c.CellStart,c.grid_dev,step,k,domain.constants;
            pos_cells=s.PosCells,compact_ghosts,fluid_only=Val(c.partitioned),
            vel_rho=p.VelRho,Velocity=p.Velocity,ghost_cache=domain.ghost_cache,mdbc...)
    end
    stationary_walls = Val(domain.attachment === nothing && domain.prescribed === nothing)
    has_floating = Val(domain.attachment !== nothing && domain.attachment.floating !== nothing)
    use_fastmath = !(scheme isa DualSPHysicsSymplectic) && get(force, :fastmath, false)
    use_fuse_ref = !(scheme isa DualSPHysicsSymplectic) && get(force, :fuse_reference_forces, use_fastmath)
    launch_interactions!(s.dρdtI,p.Acceleration,p.Kernel,p.KernelGradient,s.∇Cᵢ,s.∇◌rᵢ,
        p.Position,p.Density,p.Velocity,p.Type,c.CellStart,p.CellID,c.grid_dev,step,
        density_diffusion,viscosity,k,domain.constants,Val(false),Val(compute_shifting && !isempty(s.∇Cᵢ));
        boundary_forces=Val(false),boundary_mode=domain.boundary_mode,pos_cells=s.PosCells,boundary_data=s.boundary_data,
        pair_signal=scheme isa DualSPHysicsSymplectic ? nothing : s.PairSignal,
        viscous_dt=scheme isa DualSPHysicsSymplectic ? s.dual_state.viscous : nothing,
        include_gravity,
        wall_cell_start=c.partitioned ? wall_cell_start(c) : nothing,
        wall_row_mask=c.partitioned ? wall_row_mask(c) : nothing,
        n_fluid_dev=c.partitioned ? c.n_fluid_dev : nothing,
        stationary_walls,has_floating,vel_rho=p.VelRho,
        fastmath=use_fastmath,fuse_reference_forces=use_fuse_ref,
        threads=get(force, :threads, 128),always_inline=get(force, :always_inline, true))
    scheme isa DualSPHysicsSymplectic || return nothing
    r = s.dual_state.reduction
    @cuda threads=REDUCE_THREADS blocks=r.nblocks resolution_criteria_kernel!(r.partial,p.Velocity,p.Acceleration,p.Type,
        s.dual_state.viscous,step,Int32(length(p)))
end

# Support arrays have empty buffers when shifting is disabled. Scatter and
# corrector kernels use nothing to omit the indexed accesses altogether.
resolution_shifting_fields(s) = isempty(s.∇Cᵢ) ? (nothing,nothing) : (s.∇Cᵢ,s.∇◌rᵢ)

function resolution_standard_reduction_kernel!(partial,x,v,a,types,step,kernel,n,signal=nothing)
    GPUStepState.step_active(step) || return nothing
    T = eltype(eltype(v))
    value = SVector(zero(T),T(Inf),zero(T))
    i = thread_index()
    n = GPUStepState.step_particle_count(step,n)
    @inbounds while i <= n
        if types[i] != Frozen
            value = GPUKernels.step_reduce(value,GPUKernels.step_values(x[i],v[i],a[i],x[i],kernel.h,kernel.η²,signal))
        end
        i += blockDim().x*gridDim().x
    end
    block_reduce_store!(partial,value,GPUKernels.step_reduce)
    return nothing
end

function initialize_resolution_numerics!(domains,state,scheme; density_diffusion=LinearDensityDiffusion(),viscosity=ArtificialViscosity(),interaction=(;))
    scheme isa DualSPHysicsSymplectic && return nothing
    for d in domains
        p,red = d.particles,d.pool.reduction
        if scheme isa SingleNeighborTimeStepping || d.support.PairSignal !== nothing
            resident_force_stage!(d,ResolutionStep(state,d,0);density_diffusion,viscosity,scheme,include_gravity=Val(true),interaction)
        end
        @cuda threads=REDUCE_THREADS blocks=red.nblocks resolution_standard_reduction_kernel!(
            red.partial,p.Position,p.Velocity,p.Acceleration,p.Type,ResolutionStep(state,d,0),d.kernel,Int32(length(p)),d.support.PairSignal)
        d.support.PairSignal === nothing || copyto!(d.predictor.support.PairSignal,d.support.PairSignal)
    end
    return nothing
end

@inline function resolution_standard_dt(partial,kernel,constants,signal=nothing)
    T = typeof(constants.dx)
    value = SVector(zero(T),T(Inf),zero(T))
    @inbounds for i in eachindex(partial)
        value = GPUKernels.step_reduce(value,partial[i])
    end
    return Float64(constants.CFL*min(value[2],kernel.h/GPUKernels.acoustic_denominator(signal,value[1],constants.c₀,kernel.h)))
end

function resolution_standard_dt_kernel!(a,b,ka,kb,ca,cb,step,sa=nothing,sb=nothing)
    GPUStepState.step_active(step) || return nothing
    @inbounds begin
        dt = min(resolution_standard_dt(a,ka,ca,sa),resolution_standard_dt(b,kb,cb,sb))
        step.f[1] = step.i[GPUStepState.I_CLIP_OUTPUT] != 0 ? min(dt,step.f[4]-step.f[2]) : dt
        isfinite(step.f[1]) && step.f[1] > 0 || (step.i[1] = RESOLUTION_STATE_ERROR)
    end
    return nothing
end

@inline predictor_limits(limits, ::Nothing) = limits
@inline predictor_limits(limits, _) = limits
@inline predictor_limits(limits::AttachedResolutionLimits, a) = AttachedResolutionLimits(limits.reference, a.pose, limits.origin)

function resolution_standard_predictor_kernel!(xp,vp,rp,x,v,rho,a,rate,types,groups,step,constants,boundary_mode,limits,fine,n,
        vel_rho_half=nothing,vel_rho_src=nothing)
    GPUStepState.step_active(step) || return nothing
    i = thread_index()
    count = GPUStepState.step_particle_count(step,n)
    i > count && return nothing
    @inbounds begin
        is_buf = types[i] == Fluid && buffer_particle(x[i],limits,fine)
        acc_in = is_buf ? zero(eltype(a)) : a[i]
        rate_in = is_buf ? zero(eltype(rate)) : rate[i]
        acc, _ = GPUKernels.predict_particle!(i,xp,vp,rp,x,v,rho,types,acc_in,rate_in,step,constants,
            nothing,nothing,nothing,zero(constants.dx),boundary_mode,nothing,nothing,Val(false),Val(false),
            vel_rho_half,nothing,vel_rho_src)
        types[i] == Frozen || (a[i] = acc)
    end
    return nothing
end

function resolution_standard_corrector_kernel!(x,v,a,rho,rate,rp,xp,vp,types,gradient,divergence,
        step,kernel,constants,boundary_mode,partial,damping,n,signal=nothing,vel_rho=nothing,vel_rho_half=nothing)
    GPUKernels.final_step_kernel!(x,v,a,rho,rate,rp,xp,vp,types,gradient,divergence,step,kernel,constants,
        partial,Val(gradient !== nothing),boundary_mode,nothing,nothing,nothing,nothing,nothing,nothing,
        nothing,nothing,nothing,nothing,nothing,damping,Val(false),GPUStepState.step_particle_count(step,n),nothing,signal,
        nothing,vel_rho,nothing,vel_rho_half)
    return nothing
end

@inline function resolution_dt(partial, kernel, constants, respect_stability_limits = false)
    value = zero(eltype(partial))
    @inbounds for i in eachindex(partial)
        value = GPUKernels.dual_max(value,partial[i])
    end
    acceleration, speed = sqrt(Float64(value[1])),sqrt(Float64(value[2]))
    h, sound = Float64(kernel.h),Float64(constants.c₀)
    force = iszero(acceleration) ? Inf : sqrt(h / acceleration)
    acoustic = h / (max(sound,10speed) + h * Float64(value[3]))
    limited_dt = Float64(constants.CFL) * min(force,acoustic)
    return respect_stability_limits ? limited_dt : max(0.05h / sound,limited_dt)
end
function resolution_dt_kernel!(a,b,ka,kb,ca,cb,step,predictor,respect_stability_limits = false)
    GPUStepState.step_active(step) || return nothing
    @inbounds begin
        dt = min(resolution_dt(a,ka,ca,respect_stability_limits),resolution_dt(b,kb,cb,respect_stability_limits))
        if predictor
            step.f[3] = dt
        else
            limit = min(dt,step.f[3])
            step.f[1] = step.i[GPUStepState.I_CLIP_OUTPUT] != 0 ? min(limit,step.f[4]-step.f[2]) : limit
            dt = step.f[1]
        end
        isfinite(dt) && dt > 0 || (step.i[1] = RESOLUTION_STATE_ERROR)
    end
    return nothing
end

function resolution_predictor_kernel!(xp,vp,rp,x,v,rho,a,rate,types,step,constants,n)
    GPUStepState.step_active(step) || return nothing
    GPUKernels.dual_predictor_kernel!(xp,vp,rp,x,v,rho,a,rate,types,GPUStepState.step_dt(step),constants,
        nothing,nothing,DualSPHysicsSymplectic(),GPUStepState.step_particle_count(step,n),nothing)
    return nothing
end
function resolution_predictor_metadata_kernel!(types,ids,groups,ghosts,normals,owners,predictor_count,
        source_types,source_groups,source_ghosts,source_normals,source_owners,step,n)
    GPUStepState.step_active(step) || return nothing
    i = thread_index()
    @inbounds begin
        i == 1 && (predictor_count[1] = step.count[1])
        if i <= GPUStepState.step_particle_count(step,n)
            types[i],ids[i],groups[i] = source_types[i],eltype(ids)(i),source_groups[i]
            if ghosts !== nothing
                ghosts[i],normals[i] = source_ghosts[i],source_normals[i]
            end
            owners === nothing || (owners[i] = source_owners[i])
        end
    end
    return nothing
end
function resolution_scatter_predictor_kernel!(a,rate,rho,position,velocity,qa,qrate,qrho,qposition,qvelocity,ids,
        step,n,accepted_position=nothing,accepted_density=nothing,accepted_types=nothing,limits=nothing,fine=false,
        grad_c=nothing,div_r=nothing,qgrad_c=nothing,qdiv_r=nothing)
    GPUStepState.step_active(step) || return nothing
    count = GPUStepState.step_particle_count(step,n)
    scatter_predictor_kernel!(a,rate,rho,qa,qrate,qrho,ids,count)
    i = thread_index()
    @inbounds if velocity !== nothing && i <= count
        original = ids[i]
        position[original],velocity[original] = qposition[i],qvelocity[i]
        is_buf = accepted_types !== nothing && accepted_types[original] == Fluid &&
            buffer_particle(accepted_position[original],limits,fine)
        if is_buf
            a[original] = zero(eltype(a))
            rate[original] = zero(eltype(rate))
            accepted_density[original] = qrho[i]
        end
        if grad_c !== nothing
            if is_buf && qdiv_r[i] < eltype(qdiv_r)(1.85)
                grad_c[original] = zero(eltype(grad_c))
                div_r[original] = zero(eltype(div_r))
            else
                grad_c[original] = qgrad_c[i]
                div_r[original] = qdiv_r[i]
            end
        end
    end
    return nothing
end
function resolution_corrector_kernel!(x,v,rho,xp,rp,a,rate,types,step,constants,n)
    GPUStepState.step_active(step) || return nothing
    dt_val = GPUStepState.step_dt(step)
    GPUKernels.dual_corrector_kernel!(x,v,rho,xp,rp,a,rate,types,dt_val,constants,
        GPUStepState.step_particle_count(step,n),nothing,nothing,zero(dt_val),Inf,nothing)
    return nothing
end
function resolution_retire_kernel!(x,v,rho,types,events,limits,fine,reference,step,n)
    GPUStepState.step_active(step) || return nothing
    retire_particles_kernel!(x,v,rho,types,events,limits,fine,reference,GPUStepState.step_particle_count(step,n))
    return nothing
end
function resolution_transfer_kernel!(step,source_limits,stride,target_wall_starts,source_wall_starts,target_origin,source_origin,args...)
    GPUStepState.step_active(step) || return nothing
    interface_flux_kernel!(args...,GPUStepState.step_dt(step),Int32(length(args[1])),step.count,
        source_limits,stride,target_wall_starts,source_wall_starts,target_origin,source_origin)
    return nothing
end
function resolution_allocation_finish_kernel!(allocation, events, capacity, step)
    GPUStepState.step_active(step) || return nothing
    @inbounds begin
        step.count[1] = min(Int32(capacity),step.count[1]+allocation[1])
        if allocation[2] != 0
            step.i[1] = RESOLUTION_RESERVE_ERROR
        elseif events[4] != 0
            step.i[1] = RESOLUTION_STATE_ERROR
        end
    end
    return nothing
end
function resolution_exchange_kernel!(step,n,source_limits,source_wall_starts,origin_delta,args...)
    GPUStepState.step_active(step) || return nothing
    reconstruct_buffers_kernel!(args...,GPUStepState.step_particle_count(step,n),source_limits,source_wall_starts,origin_delta)
    return nothing
end
function resolution_commit_kernel!(step)
    GPUStepState.step_active(step) || return nothing
    @inbounds begin
        dt,time,deadline = step.f[1],step.f[2],step.f[4]
        step.f[2] = dt == deadline-time ? deadline : time+dt
        step.i[3] += 1
        step.i[2] = 0
        GPUStepState.output_time_reached(step.f[2],deadline,step.i[GPUStepState.I_CLIP_OUTPUT] != 0) &&
            (step.i[1] = GPUStepState.STOP_OUTPUT)
    end
    return nothing
end

function enqueue_resolution_step!(domains,limits,state; density_diffusion=LinearDensityDiffusion(),viscosity=ArtificialViscosity(),scheme=DualSPHysicsSymplectic(),damping=(),interaction=(;))
    coarse,fine = domains
    reference = scheme isa DualSPHysicsSymplectic
    coarse_limits = shift_resolution_limits(limits, coarse.particles.origin)
    fine_limits = shift_resolution_limits(limits, fine.particles.origin)
    domain_limits = (coarse_limits, fine_limits)
    domain_damping = (shift_damping(damping, coarse.particles.origin), shift_damping(damping, fine.particles.origin))
    if !reference
        @cuda threads=1 resolution_standard_dt_kernel!(coarse.pool.reduction.partial,fine.pool.reduction.partial,
            coarse.kernel,fine.kernel,coarse.constants,fine.constants,ResolutionStep(state,coarse,0),coarse.predictor.support.PairSignal,fine.predictor.support.PairSignal)
    end
    if fine.attachment !== nothing && fine.attachment.floating !== nothing && isfinite(fine.attachment.floating.spring_dt)
        @cuda threads=1 resolution_timestep_limit_kernel!(ResolutionStep(state,fine,0),fine.attachment.floating.spring_dt)
    end
    for d in domains
        resident_force_stage!(d,ResolutionStep(state,d,0); density_diffusion,viscosity,scheme,interaction)
    end
    reference && @cuda threads=1 resolution_dt_kernel!(coarse.support.dual_state.reduction.partial,fine.support.dual_state.reduction.partial,
        coarse.kernel,fine.kernel,coarse.constants,fine.constants,ResolutionStep(state,coarse,0),false,scheme.respect_stability_limits)
    if fine.attachment !== nothing
        a = fine.attachment
        if a.motion !== nothing
            @cuda threads=1 resolution_motion_dt_kernel!(limits.frames,a.motion,a.motion_slot,limits.reference,
                ResolutionStep(state,fine,0),Float64(fine.constants.dx))
        end
        update_resolution_floating!(fine,ResolutionStep(state,fine,0),false;limits)
    end
    for (idx,d) in enumerate(domains)
        p,s,q = d.particles,d.support,d.predictor.particles
        d_limits = domain_limits[idx]
        step = ResolutionStep(state,d,0)
        if reference
            @cuda threads=128 blocks=cld(length(p),128) resolution_predictor_kernel!(q.Position,q.Velocity,q.Density,
                p.Position,p.Velocity,p.Density,p.Acceleration,s.dρdtI,p.Type,step,d.constants,Int32(length(p)))
        else
            @cuda threads=128 blocks=cld(length(p),128) resolution_standard_predictor_kernel!(q.Position,q.Velocity,q.Density,
                p.Position,p.Velocity,p.Density,p.Acceleration,s.dρdtI,p.Type,p.GroupMarker,
                ResolutionArithmeticStep{eltype(p.Density)}(step),d.constants,d.boundary_mode,d_limits,d.fine,Int32(length(p)),
                q.VelRho,p.VelRho)
        end
        copy_ghosts = p.BoundarySlot === nothing && !isempty(p.GhostPoints)
        @cuda threads=128 blocks=cld(length(p),128) resolution_predictor_metadata_kernel!(q.Type,q.ID,q.GroupMarker,
            copy_ghosts ? q.GhostPoints : nothing, copy_ghosts ? q.GhostNormals : nothing,
            d.predictor.pool.owners,d.predictor.pool.count,p.Type,p.GroupMarker,
            copy_ghosts ? p.GhostPoints : nothing, copy_ghosts ? p.GhostNormals : nothing,
            d.pool.owners,step,Int32(length(p)))
        if d.attachment !== nothing
            a,qa = d.attachment,d.predictor.attachment
            @cuda threads=128 blocks=cld(length(p),128) resolution_body_predictor_indices_kernel!(qa.slots,qa.indices,a.slots,step,Int32(length(p)))
            limits isa AttachedResolutionLimits && sample_resolution_body!(a,step,0.5)
            place_resolution_body!(d.predictor,step;half=true)
        end
        if d.prescribed !== nothing
            a,qa = d.prescribed,d.predictor.prescribed
            @cuda threads=128 blocks=cld(length(p),128) resolution_body_predictor_indices_kernel!(qa.slots,qa.indices,a.slots,step,Int32(length(p)))
            place_resolution_prescribed!(d.predictor,step,0.5)
        end
    end
    @cuda threads=1 resolution_phase_kernel!(ResolutionStep(state,coarse,0),Int32(1))
    for (phase,d) in ((1,coarse.predictor),(2,fine.predictor))
        enqueue_resolution_rebuild!(d,ResolutionStep(state,d,phase))
        @cuda threads=1 resolution_phase_kernel!(ResolutionStep(state,d,phase),Int32(phase+1))
    end
    if !reference
        half_coarse_limits = predictor_limits(coarse_limits, fine.attachment)
        half_fine_limits = predictor_limits(fine_limits, fine.attachment)
        for (d,source,t_lim,s_lim) in ((coarse,fine,half_coarse_limits,half_fine_limits),(fine,coarse,half_fine_limits,half_coarse_limits))
            qp,sp,sc = d.predictor.particles,source.predictor.particles,source.predictor.cells
            @cuda threads=128 blocks=cld(length(qp),128) resolution_exchange_kernel!(ResolutionStep(state,d.predictor,3),Int32(length(qp)),
                s_lim,sc.partitioned ? wall_cell_start(sc) : nothing,qp.origin - sp.origin,
                qp.Position,qp.Velocity,qp.Density,qp.Type,sp.Position,sp.Velocity,sp.Density,sp.Type,sc.CellStart,sc.grid_dev,
                source.kernel,source.constants,t_lim,d.fine,source.fine)
        end
    end
    for d in domains
        resident_force_stage!(d.predictor,ResolutionStep(state,d.predictor,3); density_diffusion,viscosity,scheme,
            correct_boundary=reference,compute_shifting=!reference,half=true,interaction)
    end
    reference && @cuda threads=1 resolution_dt_kernel!(coarse.predictor.support.dual_state.reduction.partial,fine.predictor.support.dual_state.reduction.partial,
        coarse.kernel,fine.kernel,coarse.constants,fine.constants,ResolutionStep(state,coarse,3),true,scheme.respect_stability_limits)
    if fine.attachment !== nothing
        update_resolution_floating!(fine.predictor,ResolutionStep(state,fine.predictor,3),true)
    end
    for d in domains
        if d.prescribed !== nothing
            place_resolution_prescribed!(d,ResolutionStep(state,d,3),1.0)
        end
    end
    for (idx,d) in enumerate(domains)
        p,s,q,qs = d.particles,d.support,d.predictor.particles,d.predictor.support
        d_limits = domain_limits[idx]
        d_damp = domain_damping[idx]
        step = ResolutionStep(state,d,3)
        gradient,divergence = resolution_shifting_fields(s)
        half_gradient,half_divergence = resolution_shifting_fields(qs)
        pos_half, vel_half = predictor_arrays(s, p)
        rho_half = predictor_density(s, p)
        vr_half = predictor_vel_rho(s, p)
        @cuda threads=128 blocks=cld(length(p),128) resolution_scatter_predictor_kernel!(p.Acceleration,s.dρdtI,rho_half,
            reference ? nothing : pos_half,reference ? nothing : vel_half,
            q.Acceleration,qs.dρdtI,q.Density,q.Position,q.Velocity,q.ID,
            ResolutionStep(state,d.predictor,3),Int32(length(p)),
            reference ? nothing : p.Position,reference ? nothing : p.Density,reference ? nothing : p.Type,d_limits,d.fine,
            gradient,divergence,half_gradient,half_divergence)
        if reference
            @cuda threads=128 blocks=cld(length(p),128) resolution_corrector_kernel!(p.Position,p.Velocity,p.Density,
                pos_half,rho_half,p.Acceleration,s.dρdtI,p.Type,step,d.constants,Int32(length(p)))
            launch_damping!(d_damp,p.Position,p.Velocity,p.Type,step)
        else
            red = d.pool.reduction
            @cuda threads=REDUCE_THREADS blocks=red.nblocks resolution_standard_corrector_kernel!(p.Position,p.Velocity,
                p.Acceleration,p.Density,s.dρdtI,rho_half,pos_half,vel_half,p.Type,gradient,divergence,
                ResolutionArithmeticStep{eltype(p.Density)}(step),d.kernel,d.constants,d.boundary_mode,red.partial,d_damp,Int32(length(p)),d.predictor.support.PairSignal,
                p.VelRho,vr_half)
        end
    end
    if fine.attachment !== nothing
        step = ResolutionStep(state,fine,3)
        limits isa AttachedResolutionLimits && sample_resolution_body!(fine.attachment,step,1.0)
        place_resolution_body!(fine,step)
        if limits isa AttachedResolutionLimits
            @cuda threads=1 resolution_frame_kernel!(limits.frames,fine.attachment.pose,limits.reference,step,
                0.5Float64(fine.kernel.h),false)
        end
        p,red = fine.particles,fine.pool.reduction
        @cuda threads=REDUCE_THREADS blocks=red.nblocks resolution_standard_reduction_kernel!(
            red.partial,p.Position,p.Velocity,p.Acceleration,p.Type,step,fine.kernel,Int32(length(p)),fine.support.PairSignal)
    end
    for (idx,d) in enumerate(domains)
        p = d.particles
        @cuda threads=128 blocks=cld(length(p),128) resolution_retire_kernel!(p.Position,p.Velocity,p.Density,p.Type,
            d.events,domain_limits[idx],d.fine,d.constants.ρ₀,ResolutionStep(state,d,3),Int32(length(p)))
    end
    @cuda threads=1 resolution_phase_kernel!(ResolutionStep(state,coarse,3),Int32(4))
    for (phase,d) in ((4,coarse),(5,fine))
        enqueue_resolution_rebuild!(d,ResolutionStep(state,d,phase))
        @cuda threads=1 resolution_phase_kernel!(ResolutionStep(state,d,phase),Int32(phase+1))
    end
    for (d,source,s_lim) in ((coarse,fine,fine_limits),(fine,coarse,coarse_limits))
        p,s,c,face = d.particles,source.particles,source.cells,d.interface
        step = ResolutionStep(state,d,6)
        @cuda threads=2 resolution_clear_kernel!(d.allocation,step)
        @cuda threads=128 blocks=cld(length(face.points),128) resolution_transfer_kernel!(step,
            s_lim,d.id_stride,d.cells.partitioned ? wall_cell_start(d.cells) : nothing,
            c.partitioned ? wall_cell_start(c) : nothing,p.origin,s.origin,
            face.points,face.normals,face.widths,face.mass,p.Position,p.Velocity,p.Density,p.Type,p.ID,p.GroupMarker,
            nothing,d.allocation,d.next_id,d.events,d.cells.CellStart,d.cells.grid_dev,d.kernel,
            s.Position,s.Velocity,s.Density,s.Type,c.CellStart,c.grid_dev,source.kernel,source.constants,
            d.constants,face.fluid_marker,limits,source.fine)
    end
    # Neither source grid includes particles born in this transfer, matching
    # the reference ordering of the two flux evaluations and exchanges.
    for d in domains
        @cuda threads=1 resolution_allocation_finish_kernel!(d.allocation,d.events,length(d.particles),ResolutionStep(state,d,6))
    end
    for (d,source,t_lim,s_lim) in ((coarse,fine,coarse_limits,fine_limits),(fine,coarse,fine_limits,coarse_limits))
        p,s,c = d.particles,source.particles,source.cells
        @cuda threads=128 blocks=cld(length(p),128) resolution_exchange_kernel!(ResolutionStep(state,d,6),Int32(length(p)),
            s_lim,c.partitioned ? wall_cell_start(c) : nothing,p.origin - s.origin,
            p.Position,p.Velocity,p.Density,p.Type,s.Position,s.Velocity,s.Density,s.Type,c.CellStart,c.grid_dev,
            source.kernel,source.constants,t_lim,d.fine,source.fine)
    end
    @cuda threads=1 resolution_phase_kernel!(ResolutionStep(state,coarse,6),Int32(7))
    for (phase,d) in ((7,coarse),(8,fine))
        enqueue_resolution_rebuild!(d,ResolutionStep(state,d,phase; created_only=true))
        @cuda threads=1 resolution_phase_kernel!(ResolutionStep(state,d,phase),Int32(phase+1))
    end
    @cuda threads=1 resolution_commit_kernel!(ResolutionStep(state,coarse,9))
    return nothing
end

function initialize_resident_domains!(domains; time=0.0, iteration=0,state=GPUStepState.StepState{Float64}(;time,iteration))
    state.fh[3] = Inf
    copyto!(state.f,state.fh)
    for d in (domains...,map(d -> d.predictor,domains)...)
        d === nothing && continue
        c,p = d.cells,d.particles
        # Initialization can allocate and synchronize. Steady-state rebuilds
        # use the same validated metadata kernel without its host-return API.
        prepare_cell_grid!(c,p.Position,d.kernel.H⁻¹; freeze_state=(; types=p.Type))
        sync_cell_grid!(c)
        hasproperty(d,:fine) && enqueue_resolution_rebuild!(d,ResolutionStep(state,d,0))
    end
    CUDA.synchronize()
    GPUStepState.readback!(state)
    state.ih[1] == 0 || error("Variable-resolution grid initialization failed")
    return state
end

resolution_graph_key(batch_steps,density_diffusion,viscosity,scheme,damping,interaction) = (hash((density_diffusion,viscosity,scheme,damping,interaction)),0,Int(batch_steps))

function prepare_resolution_graph!(domains,limits,state; batch_steps,use_graphs,density_diffusion=LinearDensityDiffusion(),viscosity=ArtificialViscosity(),scheme=DualSPHysicsSymplectic(),damping=(),interaction=(;))
    !use_graphs && return nothing
    key = resolution_graph_key(batch_steps,density_diffusion,viscosity,scheme,damping,interaction)
    haskey(state.graphs,key) && return nothing
    # Compile with stopped state; even scans are gated, so warmup/capture never
    # destroys the accepted grid or mutates the flux budget.
    saved_stop = state.ih[1]
    GPUStepState.set_slot!(state.i,state.ih,1,GPUStepState.STOP_OUTPUT)
    enqueue_resolution_step!(domains,limits,state; density_diffusion,viscosity,scheme,damping,interaction)
    CUDA.synchronize()
    graph = CUDA.capture(; flags=CUDA.STREAM_CAPTURE_MODE_RELAXED) do
        for _ in 1:batch_steps
            enqueue_resolution_step!(domains,limits,state; density_diffusion,viscosity,scheme,damping,interaction)
        end
    end
    state.graphs[key] = CUDA.instantiate(graph)
    GPUStepState.set_slot!(state.i,state.ih,1,saved_stop)
    return nothing
end

function resolution_pending_domain(domains,phase)
    n = length(domains)
    1 <= phase <= n && return domains[phase].predictor
    n+2 <= phase <= 2n+1 && return domains[phase-n-1]
    2n+3 <= phase <= 3n+2 && return domains[phase-2n-2]
    error("Invalid variable-resolution rebuild phase: $phase")
end

function advance_resolution!(domains,limits,state,deadline; batch_steps=32,use_graphs=true,clip_timestep=true,density_diffusion=LinearDensityDiffusion(),viscosity=ArtificialViscosity(),scheme=DualSPHysicsSymplectic(),damping=(),interaction=(;))
    GPUStepState.set_output_time!(state,deadline; clip_timestep)
    while !GPUStepState.output_time_reached(state.fh[2],deadline,clip_timestep)
        prepare_resolution_graph!(domains,limits,state; batch_steps,use_graphs,density_diffusion,viscosity,scheme,damping,interaction)
        if use_graphs
            CUDA.launch(state.graphs[resolution_graph_key(batch_steps,density_diffusion,viscosity,scheme,damping,interaction)])
            state.graph_batches += 1
        else
            for _ in 1:batch_steps
                enqueue_resolution_step!(domains,limits,state; density_diffusion,viscosity,scheme,damping,interaction)
            end
            state.direct_batches += 1
        end
        GPUStepState.readback!(state)
        stop = state.ih[1]
        if stop in (RESOLUTION_CAPACITY,RESOLUTION_GRID_ERROR)
            d = resolution_pending_domain(domains,state.ih[2])
            sync_cell_grid!(d.cells) # exceptional growth/error only
            empty!(state.graphs)
            GPUStepState.set_slot!(state.i,state.ih,1,0)
        elseif stop == RESOLUTION_RESERVE_ERROR
            error("Variable-resolution particle reserve exhausted; increase particle_reserve (no buffer particles were silently dropped)")
        elseif stop == RESOLUTION_STATE_ERROR
            error("Non-finite variable-resolution particle state or nonpositive/nonfinite VRes timestep")
        elseif stop == RESOLUTION_MOTION_ERROR
            error("Attached refinement motion is nonfinite, discontinuous or outruns its buffer; use continuous/slower motion or a smaller CFL")
        elseif stop == RESOLUTION_BODY_CLEARANCE_ERROR
            error("Floating body crossed the fixed refinement clearance; enlarge the fine box to cover its motion")
        elseif !(stop in (0,GPUStepState.STOP_OUTPUT))
            error("Unexpected variable-resolution device status: $stop")
        end
    end
    return nothing
end

function sync_resolution_counters!(domains)
    for d in (domains...,map(d -> d.predictor,domains)...)
        d === nothing && continue
        count = Array(d.pool.count)
        d.cells.nrebuilds = count[3]
        d.cells.frozen_total = length(d.particles)-count[1]
        d.cells.grid = only(Array(d.cells.grid_dev))
    end
    return nothing
end
