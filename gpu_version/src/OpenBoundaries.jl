"""Native planar open boundaries with GPU particle emission."""
module OpenBoundaries
using CUDA,StaticArrays,LinearAlgebra
using ..SimulationGeometry
using ..SimulationConstantsConfiguration
using ..GPUCellGrid
using ..GPUKernels: store_pos_cell!,ELEMENTWISE_THREADS
using ..GPUStepState
using ..SPHKernels

export ImpingingJet,OpenChannel,SpinningInlet,inlet_geometry,open_channel_geometry,prepare_open_boundary,launch_open_boundary_values!,
       launch_open_boundary_events!,open_boundary_state

"""
    OpenChannel{T}(; Inlet, Outlet, WaterLevel, Velocity, Spacing, Duration,
        InletLayers=5, OutletLayers=8, FluidMarker=1, InletMarker=2,
        OutletMarker=3, ReserveMarker=4, HydrostaticCorrection=false,
        OutletPressure=zero(T))

One-way X-directed 2D or 3D flow with prescribed velocity and zeroth-order ghost
density extrapolation (WCSPH) or Neumann inlet / Dirichlet outlet pressure
`p = OutletPressure` (+ hydrostatic head `ρ₀ g max(0, WaterLevel - x_D)` when
`g ≠ 0`) with zero-gradient outlet velocity extrapolation (`ISPHTimeStepping`).
`open_channel_geometry` expands the seed lines into buffer layers and
preallocates inactive inlet particles for `Duration`.
Emission, conversion and retirement stay on CUDA; opposite ends have no
periodic neighbour interactions. Pass the configuration as `SimOpenBoundaries`.
Currently requires nonperiodic, expanding-grid 2D/3D domains and standard or
ISPH stepping.
Inactive reserves use `Frozen`; distinguish them from lost physical particles.
`HydrostaticCorrection=true` extrapolates departures from the hydrostatic
background, then restores that background at the ghost point. This preserves
an exact hydrostatic density profile near inlet/floor/sidewall intersections.
The default retains direct zeroth-order density extrapolation.

For finite openings replace `Inlet` and `Outlet` with
`Ports = (; inlet, outlet, outletSpeed)`. Each opening is a named tuple with
`center` (world coordinates), `angle` (degrees from +X toward +Y), and
`span` (distance between outer particle centers). In 3D add `tilt`
(degrees above XY) and transverse `width`. Use `inlet_geometry` to seed
the openings. WCSPH prescribes both speeds. ISPH extrapolates outlet velocity.
"""
struct OpenChannel{T,P}
    inlet::Float64
    outlet::Float64
    water_level::Float64
    velocity::T
    spacing::Float64
    duration::Float64
    inlet_layers::Int32
    outlet_layers::Int32
    fluid_marker::Int32
    inlet_marker::Int32
    outlet_marker::Int32
    reserve_marker::Int32
    hydrostatic_correction::Bool
    outlet_pressure::T
    ports::P
end

include("ChannelPorts.jl")

function OpenChannel{T}(;Inlet = nothing,Outlet = nothing,WaterLevel,Velocity,Spacing,Duration,InletLayers = 5,OutletLayers = 8,
        FluidMarker = 1,InletMarker = 2,OutletMarker = 3,ReserveMarker = 4,HydrostaticCorrection = false,
        OutletPressure = zero(T), Ports = nothing) where {T<:AbstractFloat}
    if Ports !== nothing
        Inlet === Outlet === nothing || throw(ArgumentError("Specify either Ports or Inlet and Outlet."))
        Inlet, Outlet = 0.0, 1.0 # Scalar planes are unused for finite ports.
    elseif Inlet === nothing || Outlet === nothing
        throw(ArgumentError("Specify both Inlet and Outlet."))
    end
    left,right,level,duration = Float64.((Inlet,Outlet,WaterLevel,Duration))
    speed,spacing,p_out = T(Velocity),Float64(Spacing),T(OutletPressure)
    all(isfinite,(left,right,level,duration,speed,spacing,p_out)) && right > left && speed > 0 && spacing > 0 && duration > 0 ||
        throw(ArgumentError("open-channel bounds and outlet pressure must be finite, Outlet > Inlet, and velocity/spacing/duration positive"))
    markers = Int32.((FluidMarker,InletMarker,OutletMarker,ReserveMarker))
    all(>(0),markers) && length(unique(markers)) == 4 || throw(ArgumentError("open-channel markers must be positive and distinct"))
    InletLayers >= 2 && OutletLayers >= 2 || throw(ArgumentError("open boundaries need at least two buffer layers"))
    ports = Ports === nothing ? nothing : channel_ports(Ports, spacing, speed)
    return OpenChannel(left,right,level,speed,spacing,duration,Int32(InletLayers),Int32(OutletLayers),markers...,Bool(HydrostaticCorrection),p_out,ports)
end

@inline channel_vector(::Val{D},x::T) where {D,T} = SVector{D,T}(ntuple(k -> k == 1 ? x : zero(T),Val(D)))

function open_channel_geometry(geometry::Vector{SPHGeometry{D,T}},flow::OpenChannel{T}) where {D,T}
    any(g -> g.GroupMarker == flow.reserve_marker,geometry) && throw(ArgumentError("ReserveMarker already belongs to input geometry"))
    incoming = only(filter(g -> g.GroupMarker == flow.inlet_marker && g.Type == Fluid,geometry))
    outgoing = only(filter(g -> g.GroupMarker == flow.outlet_marker && g.Type == Fluid,geometry))
    select(g) = flow.ports === nothing ? findall(p -> p[D] <= flow.water_level+1e-6*flow.spacing,g.Particles.Position) : eachindex(g.Particles.Position)
    inlet_rows,outlet_rows = select(incoming),select(outgoing)
    isempty(inlet_rows) && throw(ArgumentError("inlet seed line has no points below WaterLevel"))
    flow.ports !== nothing || length(inlet_rows) == length(outlet_rows) || throw(ArgumentError("this one-way channel requires matching inlet/outlet row counts"))
    all(p -> abs(channel_distance(flow,p,true)) < 1e-5*flow.spacing,incoming.Particles.Position) &&
        all(p -> abs(channel_distance(flow,p,false)) < 1e-5*flow.spacing,outgoing.Particles.Position) || throw(ArgumentError("seed-line positions differ from the configured inlet/outlet"))
    function region(points,density,marker,kind)
        vector = channel_velocity(flow,Val(D),marker != flow.outlet_marker)
        velocity = fill(kind == Fluid ? vector : zero(vector),length(points))
        return SPHGeometry{D,T}(Particles = particle_struct_array(SVector{D,Float64}.(points),T(1000);
            Density = T.(density),Velocity = velocity),GroupMarker = Int(marker),Type = kind)
    end
    result = SPHGeometry{D,T}[]
    for g in geometry
        if g.Type == Fluid && g.GroupMarker in (flow.inlet_marker,flow.outlet_marker)
            active = select(g)
            inactive = setdiff(eachindex(g.Particles.Position),active)
            push!(result,region(g.Particles.Position[active],g.Particles.Density[active],g.GroupMarker,Fluid))
            isempty(inactive) || push!(result,region(g.Particles.Position[inactive],g.Particles.Density[inactive],g.GroupMarker,Frozen))
        elseif g.Type == Fluid && flow.ports === nothing
            push!(result,region(g.Particles.Position,g.Particles.Density,g.GroupMarker,Fluid))
        else
            push!(result,g)
        end
    end
    for (g,indices,layers,sign) in ((incoming,inlet_rows,flow.inlet_layers,-1),(outgoing,outlet_rows,flow.outlet_layers,1))
        points = [SVector{D,Float64}(g.Particles.Position[i])+channel_offset(flow,Val(D),sign*Float64(flow.spacing)*layer,sign < 0) for layer in 1:layers-1 for i in indices]
        densities = [g.Particles.Density[i] for _ in 1:layers-1 for i in indices]
        push!(result,region(points,densities,g.GroupMarker,Fluid))
    end
    events = ceil(Int,flow.duration*flow.velocity/flow.spacing)+1
    events*length(inlet_rows) <= typemax(Int32) || throw(ArgumentError("inlet reserve does not fit Int32 indexing"))
    points = [SVector{D,Float64}(incoming.Particles.Position[i])-channel_offset(flow,Val(D),Float64(flow.spacing)*(flow.inlet_layers-1),true) for _ in 1:events for i in inlet_rows]
    push!(result,region(points,fill(T(1000),length(points)),flow.reserve_marker,Frozen))
    return result
end

prepare_open_boundary(::Nothing,particles,constants,kernel,metadata;origin = nothing) = nothing
function prepare_open_boundary(flow::OpenChannel{T},particles,constants,kernel,metadata;origin = nothing) where T
    flow.duration >= metadata.SimulationTime || throw(ArgumentError("inlet reserve duration is shorter than SimulationTime"))
    T(flow.spacing) == constants.dx || throw(ArgumentError("open-channel spacing differs from simulation dx"))
    T((min(flow.inlet_layers,flow.outlet_layers)-1)*flow.spacing) >= kernel.H || throw(ArgumentError("open-channel buffer thickness must cover the SPH support"))
    sort(Int.(particles.ID)) == collect(1:length(particles)) || throw(ArgumentError("open boundaries require dense stable IDs 1:N"))
    reserve = sort!(findall(==(flow.reserve_marker),particles.GroupMarker);by = i -> particles.ID[i])
    !isempty(reserve) && all(i -> particles.Type[i] == Frozen,reserve) || throw(ArgumentError("call open_channel_geometry before allocation"))
    events = ceil(Int,flow.duration*flow.velocity/flow.spacing)+1
    length(reserve)%events == 0 || throw(ArgumentError("inlet reserve layout differs from its duration"))
    rows = length(reserve)÷events
    D = length(eltype(particles.Position))
    pos_origin = origin === nothing ? zero(SVector{D,Float64}) : SVector{D,Float64}(origin)
    shifted_flow = iszero(pos_origin) ? flow : OpenChannel(
        flow.inlet - pos_origin[1], flow.outlet - pos_origin[1], flow.water_level - pos_origin[D],
        flow.velocity, flow.spacing, flow.duration, flow.inlet_layers, flow.outlet_layers,
        flow.fluid_marker, flow.inlet_marker, flow.outlet_marker, flow.reserve_marker,
        flow.hydrostatic_correction, flow.outlet_pressure, shift_ports(flow.ports, pos_origin))
    times = fill(Inf,length(particles))
    pos_type = iszero(pos_origin) ? eltype(particles.Position) : SVector{D,Float64}
    positions = zeros(pos_type,length(particles))
    for (k,i) in enumerate(reserve)
        id = particles.ID[i]
        times[id] = (1+(k-1)÷rows)*Float64(flow.spacing)/Float64(flow.velocity)
        positions[id] = iszero(pos_origin) ? particles.Position[i] : SVector{D,Float64}(particles.Position[i]) - pos_origin
    end
    return (;configuration = shifted_flow,emission_time = CuArray(times),emission_position = CuArray(positions),
        counters = CUDA.zeros(Int32,2),reserve_particles = length(reserve),initial_active_fluid = count(==(Fluid),particles.Type))
end

@inline function channel_background_density(height,flow,constants)
    T = typeof(constants.ρ₀)
    depth = max(zero(T),T(flow.water_level)-T(height))
    return constants.ρ₀*(one(T)+T(7)*constants.g*depth/constants.c₀^2)^(one(T)/T(7))
end

@inline function open_ghost_density(point,side,flow,positions,density,types,groups,starts,grid,kernel,constants)
    T = eltype(density)
    D = length(point)
    ghost = channel_ghost(flow, point, side == flow.inlet_marker, 2)
    cg = cell_coords(ghost,bin_scale(grid,kernel.H⁻¹))
    local_cell = ntuple(k -> cg[k]-grid.origin[k],Val(D))
    Rx = x_reach(grid)
    xlo,xhi = max(Int32(0),local_cell[1]-Rx),min(grid.dims[1]-1,local_cell[1]+Rx)
    weight,perturbation = zero(T),zero(T)
    @inbounds if xlo <= xhi
        for row in cell_rows(grid)
            y = local_cell[2]+row.dy
            z = D == 3 ? local_cell[3]+row.dz : Int32(0)
            if 0 <= y < grid.dims[2] && (D == 2 || 0 <= z < grid.dims[3])
                first_cell = Int32(1)+xlo+grid.dims[1]*y
                D == 3 && (first_cell += grid.dims[1]*grid.dims[2]*z)
                for j in starts[first_cell]+Int32(1):starts[first_cell+(xhi-xlo)+Int32(1)]
                    if types[j] == Fluid && groups[j] == flow.fluid_marker
                        delta = SVector{D,T}(positions[j]-ghost)
                        distance2 = dot(delta,delta)
                        if distance2 <= kernel.H²
                            w = SPHKernels.Wᵢⱼ(kernel,CUDA.sqrt(distance2)*kernel.h⁻¹)*constants.m₀
                            volume_weight = w/density[j]
                            weight += volume_weight
                            background = flow.hydrostatic_correction ? channel_background_density(positions[j][D],flow,constants) : constants.ρ₀
                            perturbation += volume_weight*(density[j]-background)
                        end
                    end
                end
            end
        end
    end
    background = flow.hydrostatic_correction ? channel_background_density(point[D],flow,constants) : constants.ρ₀
    value = weight > eps(T) ? background+perturbation/weight : background
    return isfinite(value) && value > 0 ? value : constants.ρ₀
end

function open_values_kernel!(positions,velocity,density,types,groups,starts,gridarg,kernel,constants,flow,step,n,target_indices=nothing)
    step_active(step) || return nothing
    idx = thread_index()
    idx > n && return nothing
    TP = eltype(eltype(positions))
    @inbounds begin
        i = target_indices === nothing ? idx : target_indices[idx]
        buffer = types[i] == Fluid && (groups[i] == flow.inlet_marker || groups[i] == flow.outlet_marker)
        # Outside the open planes the DBC floor has a truncated fluid
        # neighbourhood. Extend ghost density there instead of accumulating
        # an artificial end-wall pressure through its continuity equation.
        wall = types[i] == Fixed && flow.ports === nothing && (positions[i][1] <= TP(flow.inlet) || positions[i][1] >= TP(flow.outlet))
        if buffer || wall
            side = wall ? (positions[i][1] <= TP(flow.inlet) ? flow.inlet_marker : flow.outlet_marker) : groups[i]
            density[i] = open_ghost_density(positions[i],side,flow,positions,density,types,groups,starts,load_grid(gridarg),kernel,constants)
            buffer && (velocity[i] = channel_velocity(flow,Val(length(positions[i])),side == flow.inlet_marker))
        end
    end
    return nothing
end

launch_open_boundary_values!(::Nothing,args...;kwargs...) = nothing
function launch_open_boundary_values!(state,position,velocity,density,types,groups,starts,grid,kernel,constants,step;target_indices=nothing)
    state.configuration isa SpinningInlet && return nothing
    n = target_indices === nothing ? length(position) : length(target_indices)
    n == 0 && return nothing
    value_kernel! = state.configuration isa ImpingingJet ? jet_values_kernel! : open_values_kernel!
    @cuda threads=128 blocks=cld(n,128) value_kernel!(position,velocity,density,types,groups,starts,grid,kernel,constants,state.configuration,step,Int32(n),target_indices)
    return nothing
end

@inline function _request_open_rebuild!(step::DeviceStep, H)
    CUDA.@atomic step.f[F_DX] = max(step.f[F_DX], Float64(2 * H))
    return nothing
end
@inline _request_open_rebuild!(::HostStep, H) = nothing

function open_events_kernel!(positions,velocity,density,types,groups,ids,cells,pos_cells,grid,state,kernel,constants,step,n,target_indices=nothing)
    step_active(step) || return nothing
    idx = thread_index()
    idx > n && return nothing
    flow = state.configuration
    time = step_time(step)+Float64(step_dt(step))
    changed = false
    @inbounds begin
        i = target_indices === nothing ? idx : target_indices[idx]
        id = ids[i]
        if types[i] == Frozen && groups[i] == flow.reserve_marker && state.emission_time[id] <= time+max(64eps(max(1.,time)),8eps(eltype(density))*flow.spacing)
            positions[i] = state.emission_position[id]+channel_offset(flow,Val(length(positions[i])),(time-state.emission_time[id])*flow.velocity,true)
            velocity[i] = channel_velocity(flow,Val(length(positions[i])),true)
            depth = flow.ports !== nothing && !flow.hydrostatic_correction ? 0.0 : max(0.,flow.water_level-positions[i][end])
            density[i] = eltype(density)(constants.ρ₀*(1+7constants.g*depth/constants.c₀^2)^(1/7))
            groups[i],types[i] = flow.inlet_marker,Fluid
            store_pos_cell!(pos_cells,i,positions[i],cells,grid,kernel.H)
            CUDA.@atomic state.counters[1] += Int32(1)
            changed = true
        elseif types[i] == Fluid
            TP = eltype(eltype(positions))
            p = positions[i]
            di = channel_distance(flow,p,true)
            dout = channel_distance(flow,p,false)
            backflow = groups[i] == flow.fluid_marker && di < 0 && in_port_buffer(flow,p,true,-di)
            retired = flow.ports === nothing ? p[1] > TP(flow.outlet + flow.outlet_layers * flow.spacing) :
                groups[i] == flow.outlet_marker && dout > TP(flow.outlet_layers * flow.spacing)
            if backflow || retired
                types[i] = Frozen
                velocity[i] = zero(eltype(velocity))
                CUDA.@atomic state.counters[2] += Int32(1)
                # Retirement only removes a source. Existing sorted ranges
                # remain conservative and every reader skips Frozen entries.
                # Activation below needs a rebuild; removal does not.
            elseif groups[i] == flow.inlet_marker && di > 0
                groups[i] = flow.fluid_marker
            elseif groups[i] == flow.fluid_marker && dout >= 0 && in_port_buffer(flow,p,false,dout)
                groups[i] = flow.outlet_marker
            elseif groups[i] == flow.outlet_marker && dout < 0
                groups[i] = flow.fluid_marker
            end
        end
        if changed
            # Force a rebuild before any subsequent force evaluation sees a
            # changed active set. The existing graph stop/readback handles it.
            _request_open_rebuild!(step, kernel.H)
        end
    end
    return nothing
end

launch_open_boundary_events!(::Nothing,args...;kwargs...) = nothing
function launch_open_boundary_events!(state,gpu,support,cl,kernel,constants,step;target_indices=nothing)
    n = target_indices === nothing ? length(gpu) : length(target_indices)
    n == 0 && return nothing
    event_kernel! = state.configuration isa SpinningInlet ? spray_events_kernel! :
        state.configuration isa ImpingingJet ? jet_events_kernel! : open_events_kernel!
    @cuda threads=128 blocks=cld(n,128) event_kernel!(gpu.Position,gpu.Velocity,gpu.Density,gpu.Type,
        gpu.GroupMarker,gpu.ID,gpu.CellID,support.PosCells,cl.grid_dev,state,kernel,constants,step,Int32(n),target_indices)
    return nothing
end

open_boundary_state(::Nothing,particles) = nothing
function open_boundary_state(state,particles)
    counters = Array(state.counters)
    return (;emitted_particles = counters[1],retired_particles = counters[2],active_fluid = count(==(Fluid),particles.Type),
        reserve_particles = state.reserve_particles,initial_active_fluid = state.initial_active_fluid,
        remaining_reserve = count(i -> particles.Type[i] == Frozen && particles.GroupMarker[i] == state.configuration.reserve_marker,eachindex(particles.ID)))
end
include("ImpingingJet.jl")
include("SpinningInlet.jl")
end
