# Included in GPUKernels. This path keeps the CPU-reference integrators intact.
mutable struct DualStepSupport{T,PQ,PI}
    viscous::CuVector{T}
    exclusions::CuVector{UInt8}
    reduction::ReductionWorkspace{SVector{4,T}}
    time::Float64
    dt::Float64
    travel::Float64
    initialized::Bool
    excluded_position::Int
    excluded_density::Int
    proposed_limit_ratio::Float64
    accepted_limit_ratio::Float64
    timestep_retries::Int
    queries::PQ
    images::PI
end
function DualStepSupport{T}(n; dimensions=3, cache_periodic_queries=false, images=nothing) where {T}
    !cache_periodic_queries || n <= typemax(Int32)÷3 ||
        throw(ArgumentError("Periodic-query cache indices exceed Int32 capacity"))
    queries = cache_periodic_queries ? PeriodicQueryCache(CUDA.zeros(SVector{2dimensions,Int32},3n)) : nothing
    return DualStepSupport(CUDA.zeros(T,n), CUDA.zeros(UInt8,n), ReductionWorkspace{SVector{4,T}}(n),
        0.0, 0.0, 0.0, false, 0, 0, 0.0, 0.0, 0, queries, images)
end

@inline dual_max(a, b) = max.(a, b)

@inline function dual_pressure(density,constants,::Val{Fast},inv_rho0=inv(constants.ρ₀)) where {Fast}
    ratio = density * inv_rho0
    power = Fast ? Base.FastMath.pow_fast(ratio,constants.γ) : ratio^constants.γ
    p = constants.Cb * (power - one(density))
    return iszero(constants.BackgroundPressure) ? p : p + constants.BackgroundPressure
end

function dual_criteria_kernel!(partial, velocity, acceleration, types, viscous, n, invalid, target_indices)
    value = zero(eltype(partial))
    if invalid !== nothing
        @inbounds value = setindex(value,eltype(value)(invalid[1]),4)
    end
    idx = thread_index()
    @inbounds while idx <= n
        i = target_indices === nothing ? idx : target_indices[idx]
        if types[i] != Frozen
            v = velocity[i]
            a = types[i] == Fluid ? acceleration[i] : zero(v)
            value = dual_max(value, SVector(dot(a,a), dot(v,v), viscous[i], zero(v[1])))
        end
        idx += blockDim().x * gridDim().x
    end
    block_reduce_store!(partial, value, dual_max)
    return nothing
end

function launch_dual_criteria!(support, velocity, acceleration, types; target_indices = nothing)
    n = target_indices === nothing ? length(types) : length(target_indices)
    n == 0 && return zero(eltype(support.reduction.partial))
    @cuda threads=REDUCE_THREADS blocks=support.reduction.nblocks dual_criteria_kernel!(
        support.reduction.partial, velocity, acceleration, types, support.viscous, Int32(n),
        support.images === nothing ? nothing : support.images.invalid, target_indices)
    return finish_reduction(support.reduction, dual_max, zero(eltype(support.reduction.partial)))
end

@inline function dual_outside(position,scheme)
    outside = false
    for d in 1:length(position)
        outside |= position[d] < scheme.domain_min[d] || position[d] > scheme.domain_max[d]
    end
    return outside
end

function dual_predictor_kernel!(xp, vp, rp, x, v, rho, acceleration, rate, types, dt, constants, exclusions, periodicity, scheme, n, target_indices)
    idx = thread_index()
    idx > n && return nothing
    T = eltype(rho)
    @inbounds begin
        i = target_indices === nothing ? idx : target_indices[idx]
        kind = types[i]
        xp[i], vp[i], rp[i] = x[i], v[i], rho[i]
        kind == Frozen && return nothing
        density = T(Float64(rho[i]) + (dt / 2) * Float64(rate[i]))
        rp[i] = is_wall(kind) ? max(constants.ρ₀,density) : density
        if kind == Fluid
            gravity = ConstructGravitySVector(v[i], -constants.g)
            total = SVector{length(v[i]),Float64}(acceleration[i]) + SVector{length(v[i]),Float64}(gravity)
            xp[i] = x[i] + SVector{length(v[i]),Float64}(v[i]) * (dt / 2)
            vp[i] = SVector{length(v[i]),T}(SVector{length(v[i]),Float64}(v[i]) + total * (dt / 2))
            if exclusions !== nothing
                # Keep predictor coordinates continuous relative to their old
                # cell anchors. Wrapping here would inflate global search
                # bounds by an entire period until the next accepted rebuild.
                checked_position = periodicity === nothing ? xp[i] : GPUCellGrid.wrap_periodic_position(xp[i],periodicity)
                out_position = dual_outside(checked_position,scheme)
                out_density = density < scheme.density_min || density > scheme.density_max
                if out_position || out_density
                    exclusions[i] = out_position ? UInt8(1) : UInt8(2)
                    types[i] = Frozen
                    x[i],rho[i],v[i],acceleration[i] = checked_position,density,zero(v[i]),zero(acceleration[i])
                end
            end
        end
    end
    return nothing
end

function launch_dual_predictor!(xp,vp,rp,x,v,rho,acceleration,rate,types,dt,constants;
        exclusions=nothing,periodicity=nothing,scheme=DualSPHysicsSymplectic(),target_indices=nothing)
    n = target_indices === nothing ? length(types) : length(target_indices)
    n == 0 && return nothing
    needs_exclusions = any(isfinite,scheme.domain_min) || any(isfinite,scheme.domain_max) || isfinite(scheme.density_min) || isfinite(scheme.density_max)
    needs_exclusions && exclusions===nothing && throw(ArgumentError("Reference exclusions require their event buffer"))
    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n,ELEMENTWISE_THREADS) dual_predictor_kernel!(
        xp,vp,rp,x,v,rho,acceleration,rate,types,dt,constants,exclusions,periodicity,scheme,Int32(n),target_indices)
end

function dual_corrector_kernel!(x,v,rho,xp,rp,acceleration,rate,types,dt,constants,n,
        gradient,predictor_velocity,h,fraction,target_indices)
    idx = thread_index()
    idx > n && return nothing
    T = eltype(rho)
    @inbounds begin
        i = target_indices === nothing ? idx : target_indices[idx]
        kind = types[i]
        kind == Frozen && return nothing
        epsilon = -Float64(rate[i]) / Float64(rp[i]) * dt
        density = T(Float64(rho[i]) * (2 - epsilon) / (2 + epsilon))
        rho[i] = is_wall(kind) ? max(constants.ρ₀,density) : density
        if kind == Fluid
            old_velocity = SVector{length(v[i]),Float64}(v[i])
            gravity = ConstructGravitySVector(v[i], -constants.g)
            total = SVector{length(v[i]),Float64}(acceleration[i]) + SVector{length(v[i]),Float64}(gravity)
            velocity = SVector{length(v[i]),T}(old_velocity + total * dt)
            predicted = xp[i]
            xp[i] = x[i] # retain the old accepted position for the finish pass
            x[i] += (old_velocity + SVector{length(v[i]),Float64}(velocity)) * (dt / 2)
            if gradient !== nothing
                x[i] += planar_shifting_displacement(gradient[i], predictor_velocity[i], dt, h, constants.dx, fraction)
                # The finish pass also needs the predictor excursion when the shift
                # cancels some of the accepted displacement.
                d1 = predicted - xp[i]
                d2 = x[i] - predicted
                travel = CUDA.sqrt(max(dot(d1, d1), dot(d2, d2)))
                predictor_velocity[i] = setindex(zero(velocity), T(travel), 1)
            end
            v[i] = velocity
        end
    end
    return nothing
end

function launch_dual_corrector!(x,v,rho,xp,rp,acceleration,rate,types,dt,constants;
        gradient=nothing,predictor_velocity=nothing,h=zero(dt),fraction=Inf,target_indices=nothing)
    n = target_indices === nothing ? length(types) : length(target_indices)
    n == 0 && return nothing
    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n,ELEMENTWISE_THREADS) dual_corrector_kernel!(
        x,v,rho,xp,rp,acceleration,rate,types,dt,constants,Int32(n),
        gradient,predictor_velocity,h,fraction,target_indices)
end

@inline dual_finish_merge(a,b) = SVector(a[1]+b[1],a[2]+b[2],max(a[3],b[3]),max(a[4],b[4]))

function dual_motion_finish_kernel!(partial,x,v,rho,previous,types,exclusions,dt,periodicity,domain_min,domain_max,rho_min,rho_max,n,predictor_travel,target_indices)
    value = zero(eltype(partial))
    T = eltype(eltype(v))
    idx = thread_index()
    @inbounds while idx <= n
        i = target_indices === nothing ? idx : target_indices[idx]
        if types[i] == Frozen
            event = exclusions[i]
            value = dual_finish_merge(value,SVector(T(event==1),T(event==2),zero(T),zero(T)))
            exclusions[i] = 0
        else
            # Measure the continuous accepted displacement before wrapping.
            # A seam crossing must not count as a full-period grid excursion.
            displacement = x[i] - previous[i]
            travel = CUDA.sqrt(dot(displacement, displacement))
            if predictor_travel !== nothing && types[i] == Fluid
                travel = max(travel, predictor_travel[i][1])
            end
            wrapped = false
            if periodicity !== nothing && types[i] == Fluid
                position = GPUCellGrid.wrap_periodic_position(x[i],periodicity)
                wrapped = position != x[i]
                x[i] = position
            end
            if types[i] == Moving
                v[i] = SVector{length(displacement),T}(displacement / dt)
            end
            out_position = false
            if types[i] == Fluid
                for d in 1:length(displacement)
                    out_position |= x[i][d] < domain_min[d] || x[i][d] > domain_max[d]
                end
            end
            out_density = types[i] == Fluid && (rho[i] < rho_min || rho[i] > rho_max)
            if out_position || out_density
                types[i] = Frozen
                v[i] = zero(v[i])
            end
            value = dual_finish_merge(value, SVector(T(out_position),T(out_density && !out_position),T(wrapped),T(travel)))
        end
        idx += blockDim().x * gridDim().x
    end
    block_reduce_store!(partial,value,dual_finish_merge)
    return nothing
end

function launch_dual_motion_finish!(support,x,v,rho,previous,types,dt,periodicity,scheme; predictor_travel=nothing,target_indices=nothing)
    n = target_indices === nothing ? length(types) : length(target_indices)
    n == 0 && return zero(eltype(support.reduction.partial))
    @cuda threads=REDUCE_THREADS blocks=support.reduction.nblocks dual_motion_finish_kernel!(
        support.reduction.partial,x,v,rho,previous,types,support.exclusions,dt,periodicity,
        scheme.domain_min,scheme.domain_max,scheme.density_min,scheme.density_max,Int32(n),predictor_travel,target_indices)
    return finish_reduction(support.reduction,dual_finish_merge,zero(eltype(support.reduction.partial)))
end
