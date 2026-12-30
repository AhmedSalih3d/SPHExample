# Included in GPUKernels.jl

# Half step (symplectic predictor) fused with density limiting, motion, and the
# cell relative form of the half step position when the positions are of a
# higher precision
#---------------------------------------------------------------

@inline function planar_shifting_displacement(gradient::SVector{D,T}, velocity, dt, h, dx, fraction) where {D,T}
    scale = -2.0 * Float64(dt) * Float64(h) * norm(SVector{D,Float64}(velocity))
    displacement = SVector{D,T}(scale * SVector{D,Float64}(gradient))
    isinf(fraction) && return displacement
    limit = T(fraction * Float64(dx))
    return clamp.(displacement, -limit, limit)
end

@inline function consistent_shifting_velocity(gradient::SVector{D, T}, velocity, u_global, c₀, dt, h, dx,
                                              fraction::Float64, strength::Float64, ale::Bool = true) where {D, T}
    if !ale
        # Ricci et al. (2024) non-ALE interior Fickian shifting:
        # δr = -(0.005 * strength) * h^2 * ∇C (0.01 * h^2 * ∇C at default strength = 2.0),
        # capped at min(0.1 dx, 0.01 / |∇C|) so it stays independent of u_global and
        # prevents free-surface/density drift without ALE continuity fluxes.
        dt_f = Float64(dt)
        dt_f > 0.0 || return zero(SVector{D, T})
        g_f = SVector{D, Float64}(gradient)
        gnorm = norm(g_f)
        gnorm == 0.0 && return zero(SVector{D, T})
        h_f = Float64(h)
        dr = (-(0.005 * strength) * h_f * h_f) * g_f
        drnorm = norm(dr)
        max_dr = min(0.1 * Float64(dx), 0.01 / gnorm)
        if drnorm > max_dr
            dr = dr * (max_dr / drnorm)
        end
        return SVector{D, T}(dr / dt_f)
    end
    # Sun et al. (2019) Eq. 19 uses the global flow speed scale U_max (capped at
    # Ma = 0.1 * c₀ so an isolated jet/splash cannot trigger runaway shifting) so
    # shifting stays active at hyperbolic stagnation points where local velocity vanishes.
    u_cap = 0.1 * Float64(c₀)
    u_scale = min(max(norm(SVector{D, Float64}(velocity)), Float64(u_global)), u_cap)
    u_scale == 0.0 && return zero(SVector{D, T})
    du = (-strength * Float64(h) * u_scale) * SVector{D, Float64}(gradient)
    dunorm = norm(du)
    dunorm == 0.0 && return zero(SVector{D, T})
    cap_v = isinf(fraction) ? (0.05 * Float64(c₀)) : min(fraction * u_scale, 0.05 * Float64(c₀))
    cap_x = Float64(dt) > 0.0 ? (0.2 * Float64(dx) / Float64(dt)) : Inf
    cap = min(cap_v, cap_x)
    if dunorm > cap
        du = du * (cap / dunorm)
    end
    return SVector{D, T}(du)
end

@inline resolve_particle_type(::Nothing, ParticleType, i) = @inbounds ParticleType[i]
@inline resolve_particle_type(::Val{KT}, ParticleType, i) where {KT} = KT

@inline function predict_particle!(i, Positionₙ⁺, Velocityₙ⁺, ρₙ⁺, Position, Velocity, Density,
                                   ParticleType, acc, rate, step, SimConstants,
                                   PosCellsₙ⁺, CellID, gridarg, H, boundary_mode, InvDensity, Pressure,
                                   ::Val{ReusePredictors}, ::Val{Carried},
                                   vel_rho_half = nothing, cell_overflow = nothing,
                                   vel_rho_src = nothing, known_type = nothing,
                                   ov_slot::Int32 = Int32(1),
                                   known_source = nothing, known_cell = nothing, known_grid = nothing,
                                   shift_velocity = nothing, ∇Cᵢ = nothing, h = zero(eltype(Density)),
                                   ::Val{FlagShift} = Val(false), shift_velocity_out = nothing,
                                   known_grad_c = nothing, cp_ale = nothing, known_dm_dt = nothing) where {ReusePredictors, Carried, FlagShift}
    dt₂       = step_dt(step) / 2
    (; g, ρ₀, c₀) = SimConstants
    T = eltype(Density)
    canonical_dst = is_canonical_vel_rho(vel_rho_half, Velocityₙ⁺, ρₙ⁺)
    @inbounds begin
        type = resolve_particle_type(known_type, ParticleType, i)
        if type == Frozen
            ρ = vel_rho_src !== nothing ? load_vel_rho(vel_rho_src, i).rho : Density[i]
            v_zero = zero(eltype(Velocity))
            x_frozen = load_vec(Position, i)
            store_vec!(Positionₙ⁺, i, x_frozen)
            if canonical_dst
                store_vel_rho_state!(vel_rho_half, i, v_zero, ρ, c₀, ρ₀, inv(ρ₀), SimConstants.BackgroundPressure)
            else
                store_vec!(Velocityₙ⁺, i, v_zero)
                ρₙ⁺[i] = ρ
                store_vel_rho_state!(vel_rho_half, i, v_zero, ρ, c₀, ρ₀, inv(ρ₀), SimConstants.BackgroundPressure)
            end
            store_inverse_density!(InvDensity, i, ρ)
            store_pressure!(Pressure, i, EquationOfStateGamma7(ρ, c₀, ρ₀, inv(ρ₀), SimConstants.BackgroundPressure))
            store_pos_cell!(PosCellsₙ⁺, i, x_frozen, CellID, gridarg, H)
            return acc, zero(T)
        end
        ML  = MotionLimiterValue(T, type)
        if !Carried
            acc += ConstructGravitySVector(acc, g * GravityFactorValue(T, type))
        end
        # the increment is promoted to the precision of the position
        xₙ⁺ = (known_source !== nothing && known_source[1] !== nothing) ? known_source[1] : load_vec(Position, i)
        vₙ⁺, ρ_old = if known_source !== nothing
            known_source[2], known_source[3]
        elseif vel_rho_src !== nothing
            vr = load_vel_rho(vel_rho_src, i)
            vr.vel, vr.rho
        else
            load_vec(Velocity, i), Density[i]
        end
        ρ = ρ_old + rate * dt₂
        ρ = boundary_mode isa ClonedPressureBoundary && is_pressure_boundary(type) ? ρ_old : limit_density(ρ, ρ₀, ML)
        ρ₀⁻¹ = inv(ρ₀)
        if !ReusePredictors || type != Fixed
            if cp_ale !== nothing && type == Fluid
                δv_cp = cp_ale.shift_vel[i]
                xₙ⁺ += (vₙ⁺ + δv_cp) * dt₂ * ML
                if cp_ale.pmass !== nothing
                    m_old = cp_ale.pmass[i]
                    dm_i = known_dm_dt !== nothing ? known_dm_dt : cp_ale.dm_dt[i]
                    m_half = max(m_old + dm_i * dt₂, T(0.25) * SimConstants.m₀)
                    cp_ale.pmass_half[i] = m_half
                    vₙ⁺ = vₙ⁺ + (dt₂ * (m_old / m_half) * ML) * acc
                else
                    vₙ⁺ = vₙ⁺ + acc * dt₂ * ML
                end
            elseif is_consistent_shifting(Val(FlagShift)) && shifting_ale(Val(FlagShift)) && shift_velocity !== nothing && type == Fluid
                δv = shift_velocity[i]
                xₙ⁺ += (vₙ⁺ + δv) * dt₂ * ML
                if Carried && shift_velocity_out !== nothing
                    shift_velocity_out[i] = δv
                end
                vₙ⁺ = vₙ⁺ + acc * dt₂ * ML
            else
                xₙ⁺ += vₙ⁺ * dt₂ * ML
                vₙ⁺ = vₙ⁺ + acc * dt₂ * ML
            end
            if is_consistent_shifting(Val(FlagShift)) && shifting_ale(Val(FlagShift)) && !Carried && type == Fluid &&
                    (known_grad_c !== nothing || ∇Cᵢ !== nothing)
                dst_sv = shift_velocity_out !== nothing ? shift_velocity_out : shift_velocity
                if dst_sv !== nothing
                    grad_c = known_grad_c !== nothing ? known_grad_c : ∇Cᵢ[i]
                    dst_sv[i] = consistent_shifting_velocity(
                        grad_c, vₙ⁺, step_umax(step), c₀, step_dt(step), h, SimConstants.dx,
                        shifting_fraction(FlagShift), shifting_strength(FlagShift), !shifting_ricci(Val(FlagShift)))
                end
            end
            store_vec!(Positionₙ⁺, i, xₙ⁺)
            if canonical_dst
                store_vel_rho_state!(vel_rho_half, i, vₙ⁺, ρ, c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
            else
                store_vec!(Velocityₙ⁺, i, vₙ⁺)
                ρₙ⁺[i] = ρ
                store_vel_rho_state!(vel_rho_half, i, vₙ⁺, ρ, c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
            end
        else
            # Fixed particles with reused predictor scratch keep their initialized
            # position and velocity untouched and update only the density (and
            # packed pressure when using VelRhoP) slot.
            if vel_rho_half isa AbstractVector{VelRhoP{2, Float32}}
                store_vel_rho_state!(vel_rho_half, i, vₙ⁺, ρ, c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
            else
                ρₙ⁺[i] = ρ
                if !canonical_dst
                    store_vel_rho!(vel_rho_half, i, vₙ⁺, ρ)
                end
            end
        end
        store_inverse_density!(InvDensity, i, ρ)
        store_pressure!(Pressure, i, particle_pressure(ρ, type, c₀, ρ₀, boundary_mode, ρ₀⁻¹, SimConstants.BackgroundPressure))

        ov = store_pos_cell_overflow!(PosCellsₙ⁺, cell_overflow, i, xₙ⁺, CellID, gridarg, H, ov_slot, known_cell, known_grid)
    end
    return acc, ov
end

@inline predictor_cell_overflow(::Nothing) = nothing
@inline predictor_cell_overflow(out) = get(out, :cell_overflow, nothing)

@inline function predict_rk4_stage!(out, i, acc_in, rate_in, step, SimConstants, ::Val{Stage},
                                    known_type = nothing, known_source = nothing,
                                    known_cell = nothing, known_grid = nothing,
                                    known_grad_c = nothing) where {Stage}
    T = eltype(out.source_density)
    dt = step_dt(step)
    w = Stage == 1 ? (one(T) / T(6)) : (one(T) / T(3))
    α_dt = Stage == 3 ? dt : (dt / T(2))
    (; g, ρ₀, c₀, BackgroundPressure) = SimConstants
    ρ₀⁻¹ = inv(ρ₀)
    boundary_mode = get(out, :boundary_mode, NoMDBC())
    vr_src = get(out, :source_vel_rho, nothing)
    vr_dst = get(out, :vel_rho, nothing)
    canonical_src = is_canonical_vel_rho(vr_src, out.source_velocity, out.source_density)
    canonical_dst = is_canonical_vel_rho(vr_dst, out.velocity, out.density)
    cell_overflow = predictor_cell_overflow(out)
    flag_shift = get(out, :flag_shift, Val(false))
    sv_in = get(out, :shift_velocity, nothing)
    sv_out = get(out, :shift_velocity_out, nothing)
    @inbounds begin
        type = resolve_particle_type(known_type, out.types, i)
        if type == Frozen
            if Stage == 1
                out.pos_sum[i] = zero(eltype(out.pos_sum))
                out.vel_sum[i] = zero(eltype(out.vel_sum))
                out.rho_sum[i] = zero(T)
            end
            x = load_vec(out.source_position, i)
            v, ρ = if canonical_src
                vr = load_vel_rho(vr_src, i)
                vr.vel, vr.rho
            else
                load_vec(out.source_velocity, i), out.source_density[i]
            end
            store_vec!(out.position, i, x)
            if canonical_dst
                store_vel_rho_state!(vr_dst, i, v, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            else
                store_vec!(out.velocity, i, v)
                out.density[i] = ρ
                store_vel_rho_state!(vr_dst, i, v, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            end
            store_inverse_density!(out.inverse_density, i, ρ)
            if out.pressure !== nothing
                store_pressure!(out.pressure, i, particle_pressure(ρ, type, c₀, ρ₀, boundary_mode, ρ₀⁻¹, BackgroundPressure))
            end
            ov = store_pos_cell_overflow!(out.pos_cells, cell_overflow, i, x, out.cell_ids, out.grid, out.H, Int32(2), known_cell, known_grid)
            return acc_in, ov
        end
        ML = MotionLimiterValue(T, type)
        x₀ = (Stage == 1 && known_source !== nothing && known_source[1] !== nothing) ?
            known_source[1] : load_vec(out.source_position, i)
        v₀, ρ₀_i = if Stage == 1 && known_source !== nothing
            known_source[2], known_source[3]
        elseif canonical_src
            vr = load_vel_rho(vr_src, i)
            vr.vel, vr.rho
        else
            load_vec(out.source_velocity, i), out.source_density[i]
        end
        v_cur = if Stage == 1
            v₀
        elseif known_source !== nothing
            known_source[2]
        else
            vr_stg = get(out, :stage_vel_rho, nothing)
            vr_stg !== nothing ? load_vel_rho(vr_stg, i).vel : load_vec(out.stage_velocity, i)
        end
        δv = (is_consistent_shifting(flag_shift) && sv_in !== nothing && type == Fluid) ? sv_in[i] : zero(v_cur)
        v_adv = v_cur + δv
        acc = acc_in + ConstructGravitySVector(acc_in, g * GravityFactorValue(T, type))
        if Stage == 1
            out.pos_sum[i] = w * v_adv
            out.vel_sum[i] = w * acc
            out.rho_sum[i] = w * rate_in
        else
            out.pos_sum[i] += w * v_adv
            out.vel_sum[i] += w * acc
            out.rho_sum[i] += w * rate_in
        end
        ρ_next = boundary_mode isa ClonedPressureBoundary && is_pressure_boundary(type) ? ρ₀_i : limit_density(ρ₀_i + α_dt * rate_in, ρ₀, ML)
        x_next = x₀
        if !(out.reuse_predictors isa Val{true}) || type != Fixed
            x_next = x₀ + (α_dt * ML) * v_adv
            v_next = v₀ + (α_dt * ML) * acc
            if is_consistent_shifting(flag_shift) && sv_out !== nothing && type == Fluid && known_grad_c !== nothing
                sv_out[i] = consistent_shifting_velocity(
                    known_grad_c, v_next, step_umax(step), c₀, dt, get(out, :h, zero(T)), SimConstants.dx,
                    _shifting_fraction(flag_shift), _shifting_strength(flag_shift), shifting_ale(flag_shift))
            end
            store_vec!(out.position, i, x_next)
            if canonical_dst
                store_vel_rho_state!(vr_dst, i, v_next, ρ_next, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            else
                store_vec!(out.velocity, i, v_next)
                out.density[i] = ρ_next
                store_vel_rho_state!(vr_dst, i, v_next, ρ_next, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            end
        elseif vr_dst isa AbstractVector{VelRhoP{2, Float32}}
            store_vel_rho_state!(vr_dst, i, zero(v₀), ρ_next, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
        else
            out.density[i] = ρ_next
            if !canonical_dst
                store_vel_rho_state!(vr_dst, i, zero(v₀), ρ_next, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            end
        end
        store_inverse_density!(out.inverse_density, i, ρ_next)
        if out.pressure !== nothing
            store_pressure!(out.pressure, i, particle_pressure(ρ_next, type, c₀, ρ₀, boundary_mode, ρ₀⁻¹, BackgroundPressure))
        end
        ov = store_pos_cell_overflow!(out.pos_cells, cell_overflow, i, x_next, out.cell_ids, out.grid, out.H, Int32(2), known_cell, known_grid)
        return acc, ov
    end
end

@inline predict_after_gather_overflow!(::Nothing, i, acc, rate, step, constants, known_type = nothing, known_source = nothing, known_cell = nothing, known_grid = nothing, known_grad_c = nothing, known_dm_dt = nothing) = (acc, zero(eltype(acc)))
@inline function predict_after_gather_overflow!(out, i, acc, rate, step, constants, known_type = nothing, known_source = nothing, known_cell = nothing, known_grid = nothing, known_grad_c = nothing, known_dm_dt = nothing)
    # Preserve the derivative storage conversion for custom models returning wider types.
    acc = convert(eltype(out.source_velocity), acc)
    rate = convert(eltype(out.source_density), rate)
    rk4_stage = get(out, :rk4_stage, nothing)
    if rk4_stage !== nothing
        return predict_rk4_stage!(out, i, acc, rate, step, constants, rk4_stage, known_type, known_source, known_cell, known_grid, known_grad_c)
    end
    cell_overflow = predictor_cell_overflow(out)
    return predict_particle!(i, out.position, out.velocity, out.density,
        out.source_position, out.source_velocity, out.source_density, out.types, acc, rate, step, constants,
        out.pos_cells, out.cell_ids, out.grid, out.H, get(out, :boundary_mode, NoMDBC()), out.inverse_density, out.pressure,
        out.reuse_predictors, Val(false), get(out, :vel_rho, nothing), cell_overflow,
        get(out, :source_vel_rho, nothing), known_type, Int32(2), known_source, known_cell, known_grid,
        get(out, :shift_velocity, nothing), nothing, get(out, :h, zero(eltype(out.source_density))),
        get(out, :flag_shift, Val(false)), get(out, :shift_velocity_out, nothing), known_grad_c,
        get(out, :cp_ale, nothing), known_dm_dt)
end

# Lightweight wall predictor sync for stationary ClonedPressureBoundary when
# `skip_wall_targets = true` and `ReusePredictors = false`, `GPUDoublePosition = true`,
# or `FrozenParticles = true`. (With `ReusePredictors = true`, `pos_cells === nothing`,
# and no Frozen particles, Fixed predictors are already initialized on rebuild and
# `07 Updated mDBC corrector` overwrites every wall density before the corrector gather.)
@inline _target_subset_count(t::ActiveWallSubset) = active_wall_count(t)
@inline _target_subset_count(t) = length(t) % Int32

function copy_cloned_wall_predictor_kernel!(out, n_fluid_dev, step, SimConstants, boundary_mode,
                                            n::Int32, ::Val{FrozenParticles},
                                            wall_targets = nothing) where {FrozenParticles}
    step_active(step) || return nothing
    t = thread_index()
    if wall_targets !== nothing
        t > _target_subset_count(wall_targets) && return nothing
        i = @inbounds wall_targets[t]
    else
        n_cur = step_particle_count(step, n)
        nf = @inbounds n_fluid_dev[1]
        i = nf + t
        i > n_cur && return nothing
    end
    T = eltype(out.source_density)
    (; ρ₀, c₀, BackgroundPressure) = SimConstants
    ρ₀⁻¹ = inv(ρ₀)
    canonical_dst = is_canonical_vel_rho(get(out, :vel_rho, nothing), out.velocity, out.density)
    vr_src = get(out, :source_vel_rho, nothing)
    vr_dst = get(out, :vel_rho, nothing)
    @inbounds begin
        type = out.types[i]
        x = load_vec(out.source_position, i)
        v, ρ = if vr_src !== nothing
            vr = load_vel_rho(vr_src, i)
            vr.vel, vr.rho
        else
            load_vec(out.source_velocity, i), out.source_density[i]
        end
        if FrozenParticles && type == Frozen
            v = zero(v)
        end
        if !(out.reuse_predictors isa Val{true}) || type != Fixed
            store_vec!(out.position, i, x)
            if canonical_dst
                store_vel_rho_state!(vr_dst, i, v, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            else
                store_vec!(out.velocity, i, v)
                out.density[i] = ρ
                store_vel_rho_state!(vr_dst, i, v, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            end
        elseif vr_dst isa AbstractVector{VelRhoP{2, Float32}}
            store_vel_rho_state!(vr_dst, i, v, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
        else
            out.density[i] = ρ
            if !canonical_dst
                store_vel_rho!(vr_dst, i, v, ρ)
            end
        end
        store_pos_cell!(out.pos_cells, i, x, out.cell_ids, out.grid, out.H)
        if FrozenParticles && type == Frozen
            store_inverse_density!(out.inverse_density, i, ρ)
            if out.pressure !== nothing
                store_pressure!(out.pressure, i, particle_pressure(ρ, type, c₀, ρ₀, boundary_mode, ρ₀⁻¹, BackgroundPressure))
            end
        end
    end
    return nothing
end

@inline predict_after_gather!(::Nothing, i, acc, rate, step, constants) = acc
@inline function predict_after_gather!(out, i, acc, rate, step, constants)
    acc_out, _ = predict_after_gather_overflow!(out, i, acc, rate, step, constants)
    return acc_out
end

#---------------------------------------------------------------
# Fused corrector integration & squared-norm block reduction
#---------------------------------------------------------------

@inline step_reduce_max4(a::SVector{4, T}, b::SVector{4, T}) where {T} =
    SVector{4, T}(max(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]), max(a[4], b[4]))
@inline step_reduce_max5(a::SVector{5, T}, b::SVector{5, T}) where {T} =
    SVector{5, T}(max(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]), max(a[4], b[4]), max(a[5], b[5]))

@inline function store_corrector_acc_rate!(Acceleration, dρdtI, i, acc, dρdt, ::Val{StoreRate}) where {StoreRate}
    if StoreRate || Acceleration isa Union{AccRateAccView, AccRate16AccView}
        store_acc_rate!(Acceleration, dρdtI, i, acc, dρdt)
    else
        store_vec!(Acceleration, i, acc)
    end
    return nothing
end

@inline _shifting_fraction(::Val{FS}) where {FS} = shifting_fraction(FS)
@inline _shifting_strength(::Val{FS}) where {FS} = shifting_strength(FS)

@inline function correct_after_gather!(out, i, acc_in, rate_in, step, SimKernel, SimConstants, known_type = nothing,
                                       known_half = nothing, known_cell = nothing, known_grid = nothing,
                                       known_grad_c = nothing, known_dm_dt = nothing)
    T = eltype(out.density)
    acc_in = convert(eltype(out.velocity), acc_in)
    rate_in = convert(T, rate_in)
    dt = step_dt(step)
    (; g, ρ₀, c₀, BackgroundPressure) = SimConstants
    ρ₀⁻¹ = inv(ρ₀)
    boundary_mode = get(out, :boundary_mode, NoMDBC())
    canonical_dst = is_canonical_vel_rho(out.vel_rho, out.velocity, out.density)
    @inbounds begin
        type = resolve_particle_type(known_type, out.types, i)
        if type == Frozen
            ρ = canonical_dst ? load_vel_rho(out.vel_rho, i).rho : out.density[i]
            store_inverse_density!(out.next_inverse_density, i, ρ)
            if out.next_pressure !== nothing
                store_pressure!(out.next_pressure, i, particle_pressure(ρ, type, c₀, ρ₀, boundary_mode, ρ₀⁻¹, BackgroundPressure))
            end
            return acc_in, zero(T), zero(T), zero(T), zero(T)
        end
        ML = MotionLimiterValue(T, type)
        v_old, ρ_old = if canonical_dst
            vr = load_vel_rho(out.vel_rho, i)
            vr.vel, vr.rho
        else
            load_vec(out.velocity, i), out.density[i]
        end
        vₙ⁺, ρ_half = if known_half !== nothing
            known_half[2], known_half[3]
        elseif out.vel_rho_half !== nothing
            vr_h = load_vel_rho(out.vel_rho_half, i)
            vr_h.vel, vr_h.rho
        else
            load_vec(out.velocity_half, i), out.density_half[i]
        end

        if get(out, :rk4_final, Val(false)) isa Val{true}
            w6 = one(T) / T(6)
            acc4 = acc_in + ConstructGravitySVector(acc_in, g * GravityFactorValue(T, type))
            flag_shift = get(out, :flag_shift, Val(false))
            sv_in = get(out, :shift_velocity, nothing)
            δv = (is_consistent_shifting(flag_shift) && sv_in !== nothing && type == Fluid) ? sv_in[i] : zero(vₙ⁺)
            v_avg = out.pos_sum[i] + w6 * (vₙ⁺ + δv)
            acc = out.vel_sum[i] + w6 * acc4
            r_avg = out.rho_sum[i] + w6 * rate_in
            ρ = boundary_mode isa ClonedPressureBoundary && is_pressure_boundary(type) ? ρ_half : limit_density(ρ_old + dt * r_avg, ρ₀, ML)
            store_inverse_density!(out.next_inverse_density, i, ρ)
            if out.next_pressure !== nothing
                store_pressure!(out.next_pressure, i, particle_pressure(ρ, type, c₀, ρ₀, boundary_mode, ρ₀⁻¹, BackgroundPressure))
            end
            a2 = dot(acc, acc)
            if ML != zero(T)
                v = v_old + acc * dt
                old_x = load_vec(out.position, i)
                x = old_x + v_avg * dt
                store_vec!(out.position, i, x)
                v = damped_velocity(get(out, :damping, ()), x, v, type, dt, step_time(step) + dt)
                sv_out = get(out, :shift_velocity_out, nothing)
                if is_consistent_shifting(flag_shift) && sv_out !== nothing && type == Fluid && known_grad_c !== nothing
                    sv_out[i] = consistent_shifting_velocity(
                        known_grad_c, v, step_umax(step), c₀, dt, SimKernel.h, SimConstants.dx,
                        _shifting_fraction(flag_shift), _shifting_strength(flag_shift), shifting_ale(flag_shift))
                end
                if canonical_dst
                    store_vel_rho_state!(out.vel_rho, i, v, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
                else
                    store_vec!(out.velocity, i, v)
                    out.density[i] = ρ
                end
                v2 = dot(v, v)
                diff_x = SVector{length(v), T}(x - old_x)
                d2 = dot(diff_x, diff_x)
                if is_concentration_shifting(flag_shift) && type == Fluid
                    x_half = (known_half !== nothing && known_half[1] !== nothing) ? known_half[1] : load_vec(out.position_half, i)
                    diff_half = SVector{length(v), T}(x_half - old_x)
                    d2 = max(d2, dot(diff_half, diff_half))
                end
                ov = store_pos_cell_overflow!(out.pos_cells, out.cell_overflow, i, x, out.cell_ids, out.grid, SimKernel.H, Int32(1), known_cell, known_grid)
                return acc, v2, a2, d2, ov
            else
                motion_opt = get(out, :motion, nothing)
                if motion_opt !== nothing && motion_opt.active && type == Moving
                    grp = out.groups[i]
                    v_m = v_old
                    old_x = load_vec(out.position, i)
                    x_acc = old_x
                    if motion_opt.has[grp]
                        t_end = step_time(step) + dt
                        active_m = (t_end >= motion_opt.start[grp]) & (t_end <= motion_opt.start[grp] + motion_opt.duration[grp])
                        v_m = active_m ? motion_opt.velocity[grp] * motion_opt.direction[grp] : zero(v_old)
                        if motion_opt.move_particles[grp]
                            x_acc = old_x + dt * v_m
                            store_vec!(out.position, i, x_acc)
                        end
                    end
                    if canonical_dst
                        store_vel_rho_state!(out.vel_rho, i, v_m, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
                    else
                        store_vec!(out.velocity, i, v_m)
                        out.density[i] = ρ
                    end
                    if (boundary_mode isa SimpleMDBC || boundary_mode isa ClonedPressureBoundary)
                        gp = get(out, :ghost_points, nothing)
                        gn = get(out, :ghost_normals, nothing)
                        if gp !== nothing && gn !== nothing && !isempty(gp)
                            bs = get(out, :boundary_slots, nothing)
                            slot = bs === nothing ? i : bs[i]
                            slot == 0 || (gp[slot] = x_acc + gn[slot])
                        end
                    end
                    v2 = dot(v_m, v_m)
                    diff_x = SVector{length(v_m), T}(x_acc - old_x)
                    d2 = dot(diff_x, diff_x)
                    ov = store_pos_cell_overflow!(out.pos_cells, out.cell_overflow, i, x_acc, out.cell_ids, out.grid, SimKernel.H, Int32(1), known_cell, known_grid)
                    return acc, v2, a2, d2, ov
                end
                if canonical_dst
                    store_vel_rho_state!(out.vel_rho, i, v_old, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
                else
                    out.density[i] = ρ
                end
                if get(out, :has_moving, Val(false)) isa Val{true} && type == Moving
                    x_acc = load_vec(out.position, i)
                    if boundary_mode isa SimpleMDBC
                        gp = get(out, :ghost_points, nothing)
                        gn = get(out, :ghost_normals, nothing)
                        if gp !== nothing && gn !== nothing && !isempty(gp)
                            bs = get(out, :boundary_slots, nothing)
                            slot = bs === nothing ? i : bs[i]
                            slot == 0 || (gp[slot] = x_acc + gn[slot])
                        end
                    end
                    v2 = dot(v_old, v_old)
                    d2 = (v2 * dt) * dt
                    ov = store_pos_cell_overflow!(out.pos_cells, out.cell_overflow, i, x_acc, out.cell_ids, out.grid, SimKernel.H, Int32(1), known_cell, known_grid)
                    return acc, v2, a2, d2, ov
                elseif get(out, :has_floating, Val(false)) isa Val{true} && type == Floating
                    # Return Stage 4 interaction acceleration `acc_in` so `launch_floating_forces!`
                    # receives k_4 for `floating_rk4_final_kernel!`, while `a2` uses `a_avg`.
                    v2 = dot(vₙ⁺, vₙ⁺)
                    d2 = (v2 * dt) * dt
                    return acc_in, v2, a2, d2, zero(T)
                end
                return acc, zero(T), a2, zero(T), zero(T)
            end
        end

        cp_ale = get(out, :cp_ale, nothing)
        ale_mass = cp_ale !== nothing && cp_ale.pmass !== nothing && type == Fluid
        dm_i = zero(T)
        m_old = m_half = m_new = SimConstants.m₀
        if ale_mass
            m_old = cp_ale.pmass[i]
            m_half = cp_ale.pmass_half[i]
            dm_i = known_dm_dt !== nothing ? known_dm_dt : cp_ale.dm_dt[i]
            m_new = max(m_old + dm_i * dt, T(0.25) * SimConstants.m₀)
        end
        if boundary_mode isa ClonedPressureBoundary && is_pressure_boundary(type)
            ρ = ρ_half
        else
            epsi = -divide_by_density(rate_in, out.inverse_density, i, ρ_half) * dt
            ρ = ale_mass ? ale_final_density(ρ_old, epsi, m_old, m_half, m_new) :
                ρ_old * ((T(2) - epsi) / (T(2) + epsi))
            ρ = limit_density(ρ, ρ₀, ML)
        end
        store_inverse_density!(out.next_inverse_density, i, ρ)
        if out.next_pressure !== nothing
            store_pressure!(out.next_pressure, i, particle_pressure(ρ, type, c₀, ρ₀, boundary_mode, ρ₀⁻¹, BackgroundPressure))
        end

        acc = acc_in + ConstructGravitySVector(acc_in, g * GravityFactorValue(T, type))
        a2 = dot(acc, acc)
        if ML != zero(T)
            old_x = load_vec(out.position, i)
            flag_shift = get(out, :flag_shift, Val(false))
            sv_in = get(out, :shift_velocity, nothing)
            if cp_ale !== nothing && type == Fluid
                δv_cp = cp_ale.shift_vel[i]
                x = old_x + (vₙ⁺ + δv_cp) * dt
                if cp_ale.pmass !== nothing
                    cp_ale.pmass[i] = m_new
                    v = (m_old * v_old + dt * (m_half * acc + dm_i * vₙ⁺)) / m_new
                else
                    v = v_old + acc * dt
                end
            elseif is_consistent_shifting(flag_shift) && type == Fluid &&
                    (shifting_ale(flag_shift) ? (sv_in !== nothing) : (known_grad_c !== nothing))
                v = v_old + acc * dt
                δv = if shifting_ale(flag_shift)
                    sv_in[i]
                else
                    consistent_shifting_velocity(
                        known_grad_c, v, step_umax(step), c₀, dt, SimKernel.h, SimConstants.dx,
                        _shifting_fraction(flag_shift), _shifting_strength(flag_shift), false)
                end
                x = old_x + (vₙ⁺ + δv) * dt
            else
                v = v_old + acc * dt
                x = old_x + vₙ⁺ * dt
            end
            store_vec!(out.position, i, x)
            v = damped_velocity(get(out, :damping, ()), x, v, type, dt, step_time(step) + dt)
            sv_out = get(out, :shift_velocity_out, nothing)
            if is_consistent_shifting(flag_shift) && shifting_ale(flag_shift) && sv_out !== nothing && type == Fluid && known_grad_c !== nothing
                sv_out[i] = consistent_shifting_velocity(
                    known_grad_c, v, step_umax(step), c₀, dt, SimKernel.h, SimConstants.dx,
                    _shifting_fraction(flag_shift), _shifting_strength(flag_shift), !shifting_ricci(flag_shift))
            end
            if canonical_dst
                store_vel_rho_state!(out.vel_rho, i, v, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            else
                store_vec!(out.velocity, i, v)
                out.density[i] = ρ
            end
            v2 = dot(v, v)
            x_half = (known_half !== nothing && known_half[1] !== nothing) ? known_half[1] : load_vec(out.position_half, i)
            diff_x = SVector{length(v), T}(x_half - x)
            d2 = dot(diff_x, diff_x)
            if (is_concentration_shifting(flag_shift) || cp_ale !== nothing) && type == Fluid
                diff_half = SVector{length(v), T}(x_half - old_x)
                d2 = max(d2, dot(diff_half, diff_half))
            end
            ov = store_pos_cell_overflow!(out.pos_cells, out.cell_overflow, i, x, out.cell_ids, out.grid, SimKernel.H, Int32(1), known_cell, known_grid)
            return acc, v2, a2, d2, ov
        else
            if canonical_dst
                store_vel_rho_state!(out.vel_rho, i, v_old, ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            else
                out.density[i] = ρ
            end
            if get(out, :has_moving, Val(false)) isa Val{true} && type == Moving
                x_acc = load_vec(out.position, i)
                if (boundary_mode isa SimpleMDBC || boundary_mode isa ClonedPressureBoundary)
                    gp = get(out, :ghost_points, nothing)
                    gn = get(out, :ghost_normals, nothing)
                    if gp !== nothing && gn !== nothing && !isempty(gp)
                        bs = get(out, :boundary_slots, nothing)
                        slot = bs === nothing ? i : bs[i]
                        slot == 0 || (gp[slot] = x_acc + gn[slot])
                    end
                end
                v2 = dot(v_old, v_old)
                diff_x = SVector{length(v_old), T}(load_vec(out.position_half, i) - x_acc)
                d2 = dot(diff_x, diff_x)
                ov = store_pos_cell_overflow!(out.pos_cells, out.cell_overflow, i, x_acc, out.cell_ids, out.grid, SimKernel.H, Int32(1), known_cell, known_grid)
                return acc, v2, a2, d2, ov
            elseif get(out, :has_floating, Val(false)) isa Val{true} && type == Floating
                v2 = dot(v_old, v_old)
                diff_x = SVector{length(v_old), T}(load_vec(out.position_half, i) - load_vec(out.position, i))
                d2 = dot(diff_x, diff_x)
                return acc, v2, a2, d2, zero(T)
            end
            return acc, zero(T), a2, zero(T), zero(T)
        end
    end
end

# ClonedPressureBoundary corrector completion when wall neighbor targets are
# skipped (`GPUBoundaryForces = false`): copies half-step cloned wall densities
# to the accepted state (matching `final_step_kernel!`), zeroes unused trailing
# slots of `out.partials`, and when `HasMoving` is true reduces Moving-wall
# velocity/displacement/overflow stats identically to `correct_after_gather!`.
function copy_cloned_wall_corrector_kernel!(out, n_fluid_dev, step, SimConstants, SimKernel, boundary_mode,
                                            n::Int32, fluid_blocks::Int32, ::Val{FrozenParticles},
                                            ::Val{HasMoving} = Val(false),
                                            wall_targets = nothing) where {FrozenParticles, HasMoving}
    step_active(step) || return nothing
    t = thread_index()
    T = eltype(out.density)
    n_part = length(out.partials) % Int32
    stride = blockDim().x * gridDim().x
    clear_base = HasMoving ? (fluid_blocks + gridDim().x) : fluid_blocks
    s_idx = clear_base + t
    while s_idx <= n_part
        @inbounds out.partials[s_idx] = zero(SVector{4, T})
        s_idx += stride
    end
    active = false
    i = Int32(0)
    if wall_targets !== nothing
        if t <= _target_subset_count(wall_targets)
            i = @inbounds wall_targets[t]
            active = true
        end
    else
        n_cur = step_particle_count(step, n)
        nf = @inbounds n_fluid_dev[1]
        i = nf + t
        active = i <= n_cur
    end
    v2 = zero(T)
    d2 = zero(T)
    ov = zero(T)
    if active
        canonical_dst = is_canonical_vel_rho(out.vel_rho, out.velocity, out.density)
        @inbounds begin
            type = out.types[i]
            if FrozenParticles && type == Frozen
                ρ = canonical_dst ? load_vel_rho(out.vel_rho, i).rho : out.density[i]
            else
                if out.vel_rho isa AbstractVector{VelRhoP{2, Float32}} && out.vel_rho_half isa AbstractVector{VelRhoP{2, Float32}}
                    vr_h = load_vel_rho(out.vel_rho_half, i)
                    ρ = vr_h.rho
                    v_old = load_vel_rho(out.vel_rho, i).vel
                    store_vel_rho_p!(out.vel_rho, i, v_old, ρ, vr_h.p)
                else
                    ρ = out.vel_rho_half !== nothing ? load_vel_rho(out.vel_rho_half, i).rho : out.density_half[i]
                    if canonical_dst
                        v_old = load_vel_rho(out.vel_rho, i).vel
                        store_vel_rho!(out.vel_rho, i, v_old, ρ)
                    else
                        out.density[i] = ρ
                    end
                end
                if HasMoving && type == Moving
                    v_mov = canonical_dst ? load_vel_rho(out.vel_rho, i).vel : load_vec(out.velocity, i)
                    x_acc = load_vec(out.position, i)
                    v2 = dot(v_mov, v_mov)
                    diff_x = SVector{length(v_mov), T}(load_vec(out.position_half, i) - x_acc)
                    d2 = dot(diff_x, diff_x)
                    ov = store_pos_cell_overflow!(out.pos_cells, out.cell_overflow, i, x_acc, out.cell_ids, out.grid, SimKernel.H, Int32(1))
                end
            end
            store_inverse_density!(out.next_inverse_density, i, ρ)
            if out.next_pressure !== nothing
                (; c₀, ρ₀, BackgroundPressure) = SimConstants
                store_pressure!(out.next_pressure, i, particle_pressure(ρ, type, c₀, ρ₀, boundary_mode, inv(ρ₀), BackgroundPressure))
            end
        end
    end
    if HasMoving
        store_corrector_block_stats!(out, v2, zero(T), d2, zero(T), ov, DisjointPairOffset(fluid_blocks))
    end
    return nothing
end

# 16-byte aligned vector load/store for `CuDeviceVector{SVector{4, Float32}}`
# block partials, turning 4 scalar `LDG.E.32`/`STG.E.32` ops into 1 `LDG.E.128`/`STG.E.128`.
@inline function _load_partial4(partials::CuDeviceVector{SVector{4, Float32}, AS}, idx::Integer) where {AS}
    V = NTuple{4, VecElement{Float32}}
    ptr = reinterpret(Core.LLVMPtr{V, AS}, pointer(partials))
    v = unsafe_load(ptr, idx, Val(16))
    return SVector{4, Float32}(v[1].value, v[2].value, v[3].value, v[4].value)
end
@inline _load_partial4(partials, idx::Integer) = @inbounds partials[idx]

@inline function _store_partial4!(partials::CuDeviceVector{SVector{4, Float32}, AS}, idx::Integer, val::SVector{4, Float32}) where {AS}
    V = NTuple{4, VecElement{Float32}}
    ptr = reinterpret(Core.LLVMPtr{V, AS}, pointer(partials))
    unsafe_store!(ptr, (VecElement(val[1]), VecElement(val[2]), VecElement(val[3]), VecElement(val[4])), idx, Val(16))
    return nothing
end
@inline _store_partial4!(partials, idx::Integer, val) = (@inbounds partials[idx] = val; nothing)

@inline function _write_corrector_partial!(partials, val::SVector{4, T}, ::Nothing) where {T}
    _store_partial4!(partials, blockIdx().x, val)
    return nothing
end
@inline function _write_corrector_partial!(partials, val::SVector{4, T}, off::DisjointPairOffset) where {T}
    _store_partial4!(partials, off.offset + blockIdx().x, val)
    return nothing
end
@inline function _write_corrector_partial!(partials, val::SVector{4, T}, offset::Int32) where {T}
    n = length(partials) % Int32
    slot = offset + blockIdx().x
    if slot <= n
        _store_partial4!(partials, slot, val)
    else
        wrap = slot - n
        _store_partial4!(partials, wrap, step_reduce_max4(_load_partial4(partials, wrap), val))
    end
    return nothing
end

@inline _shfl_down_svec(v::SVector{N, T}, offset::Int32) where {N, T} =
    SVector{N, T}(ntuple(j -> CUDA.shfl_down_sync(FULL_MASK, v[j], offset), Val(N)))

# Whole-warp block reduction delivering the final reduced value to thread 1 in
# registers with 1 barrier and 128-256 B of static shared memory (avoiding the
# 4 KiB partial-warp fallback buffer in generic `block_reduce`).
# When `K > 1` divides 32 and only every `K`-th lane holds a nonzero value,
# the first warp reduction stops at `offset >= K`.
@inline function block_reduce_to_thread1(acc::SVector{N, T}, op::O, ::Val{K} = Val(1)) where {N, T <: Union{Float32, Float64}, O, K}
    tid = threadIdx().x
    lane = (tid - Int32(1)) & Int32(31)
    warp = (tid - Int32(1)) >>> Int32(5) + Int32(1)
    nwarps = blockDim().x >>> Int32(5)
    shmem = CuStaticSharedArray(SVector{N, T}, REDUCE_THREADS ÷ 32)

    if K > 1 && K <= 32 && 32 % K == 0
        offset = Int32(16)
        while offset >= Int32(K)
            acc = op(acc, _shfl_down_svec(acc, offset))
            offset ÷= Int32(2)
        end
    else
        acc = GPUReductions.warp_reduce(acc, op, lane + Int32(1), Int32(32))
    end
    if lane == Int32(0)
        @inbounds shmem[warp] = acc
    end
    sync_threads()

    if warp == Int32(1)
        if lane < nwarps
            @inbounds acc = shmem[lane + Int32(1)]
        end
        acc = GPUReductions.warp_reduce(acc, op, lane + Int32(1), nwarps)
    end
    return acc
end

@inline store_corrector_block_stats!(::Nothing, v2, a2, d2, pair_rate, ov, block_offset, ::Val{K} = Val(1)) where {K} = nothing
@inline function store_corrector_block_stats!(out::NamedTuple, v2::T, a2::T, d2::T, pair_rate::T, ov::T, block_offset, ::Val{K} = Val(1)) where {T, K}
    if out.cell_overflow !== nothing
        r5 = block_reduce_to_thread1(SVector{5, T}(v2, a2, d2, pair_rate, ov), step_reduce_max5, Val(K))
        if threadIdx().x == Int32(1)
            _write_corrector_partial!(out.partials, SVector{4, T}(r5[1], r5[2], r5[3], r5[4]), block_offset)
            update_cell_overflow!(out.cell_overflow, r5[5], Int32(1))
        end
    else
        r4 = block_reduce_to_thread1(SVector{4, T}(v2, a2, d2, pair_rate), step_reduce_max4, Val(K))
        if threadIdx().x == Int32(1)
            _write_corrector_partial!(out.partials, r4, block_offset)
        end
    end
    return nothing
end

@inline function consume_n3l_acc_rate!(acc_source::CuDeviceArray{AccRate{3, Float32}, N, AS}, dρdtI, i::Integer,
                                       ::Val{ClearRate}) where {N, AS, ClearRate}
    V = NTuple{4, VecElement{UInt32}}
    ptr = reinterpret(Core.LLVMPtr{V, AS}, pointer(acc_source))
    v = unsafe_load(ptr, i, Val(16))
    z = (VecElement(UInt32(0)), VecElement(UInt32(0)), VecElement(UInt32(0)), VecElement(UInt32(0)))
    unsafe_store!(ptr, z, i, Val(16))
    acc = SVector{3, Float32}(
        reinterpret(Float32, v[1].value),
        reinterpret(Float32, v[2].value),
        reinterpret(Float32, v[3].value),
    )
    return (acc, reinterpret(Float32, v[4].value))
end

@inline function consume_n3l_acc_rate!(acc_source, dρdtI, i::Integer, ::Val{ClearRate}) where {ClearRate}
    @inbounds begin
        acc_in = load_vec(acc_source, i)
        rate_in = dρdtI[i]
        store_vec!(acc_source, i, zero(acc_in))
        ClearRate && (dρdtI[i] = zero(rate_in))
        return (acc_in, rate_in)
    end
end

@inline function zero_n3l_acc_rate!(acc_source::CuDeviceArray{AccRate{3, Float32}, N, AS}, dρdtI, i::Integer,
                                    ::Val{ClearRate}) where {N, AS, ClearRate}
    V = NTuple{4, VecElement{UInt32}}
    ptr = reinterpret(Core.LLVMPtr{V, AS}, pointer(acc_source))
    z = (VecElement(UInt32(0)), VecElement(UInt32(0)), VecElement(UInt32(0)), VecElement(UInt32(0)))
    unsafe_store!(ptr, z, i, Val(16))
    return nothing
end

@inline function zero_n3l_acc_rate!(acc_source, dρdtI, i::Integer, ::Val{ClearRate}) where {ClearRate}
    @inbounds begin
        store_vec!(acc_source, i, zero(eltype(acc_source)))
        ClearRate && (dρdtI[i] = zero(eltype(dρdtI)))
    end
    return nothing
end

function half_step_kernel!(Positionₙ⁺, Velocityₙ⁺, ρₙ⁺,
                           Position, Velocity, Acceleration, Density, dρdtI,
                           ParticleType, GroupMarker, motion, step, SimConstants,
                           PosCellsₙ⁺, CellID, gridarg, H, boundary_mode, InvDensity, Pressure,
                           reuse_predictors::Val, ::Val{FirstMotion}, carried::Val, n::Int32, cleaning = nothing,
                           vel_rho_half = nothing, cell_overflow = nothing, vel_rho_src = nothing,
                           acc_source = nothing, ::Val{ClearRate} = Val(false),
                           shift_velocity = nothing, ∇Cᵢ = nothing, h = zero(eltype(Density)),
                           flag_shift::Val = Val(false), shift_velocity_out = nothing,
                           target_indices = nothing, cp_ale = nothing) where {FirstMotion, ClearRate}
    step_active(step) || return nothing
    idx = thread_index()
    T = eltype(Density)
    ov = zero(T)
    if idx <= n
        i = target_indices === nothing ? idx : (@inbounds target_indices[idx])
        dt₂ = step_dt(step) / 2
        TotalTime = step_time(step)
        FirstMotion && apply_motion!(i, Position, Velocity, ParticleType, GroupMarker, motion, dt₂, TotalTime)
        @inbounds begin
            type = ParticleType[i]
            cleaning_predict!(cleaning,i,type,step_dt(step))
            if acc_source !== nothing
                if carried isa Val{false}
                    acc_in, rate_in = consume_n3l_acc_rate!(acc_source, dρdtI, i, Val(ClearRate))
                else
                    acc_in, rate_in = load_acc_rate(Acceleration, dρdtI, i)
                    # Packed 3D `AccRate` N3L buffers are already zeroed by `final_step_kernel!`;
                    # legacy split buffers clear `acc_source` and `dρdtI` here.
                    if !(acc_source isa CuDeviceArray{AccRate{3, Float32}})
                        zero_n3l_acc_rate!(acc_source, dρdtI, i, Val(ClearRate))
                    end
                end
            else
                acc_in, rate_in = load_acc_rate(Acceleration, dρdtI, i)
            end
            acc, ov = predict_particle!(i, Positionₙ⁺, Velocityₙ⁺, ρₙ⁺, Position, Velocity, Density,
                ParticleType, acc_in, rate_in, step, SimConstants,
                PosCellsₙ⁺, CellID, gridarg, H, boundary_mode, InvDensity, Pressure, reuse_predictors, carried,
                vel_rho_half, cell_overflow, FirstMotion ? nothing : vel_rho_src,
                nothing, Int32(1), nothing, nothing, nothing, shift_velocity, ∇Cᵢ, h, flag_shift, shift_velocity_out,
                nothing, cp_ale)
            if type != Frozen
                carried isa Val{false} && acc_source === nothing && store_acc!(Acceleration, dρdtI, i, acc, rate_in)
                if motion !== nothing && type == Moving
                    apply_motion!(i, Position, Velocity, ParticleType, GroupMarker, motion, dt₂, TotalTime)
                    if cell_overflow !== nothing
                        ov = max(ov, store_pos_cell_overflow!(nothing, cell_overflow, i, Position[i], CellID, gridarg, H))
                    end
                end
            end
        end
    end
    block_update_cell_overflow!(cell_overflow, ov, Int32(1))
    return nothing
end

"""
    launch_half_step!(...; pos_cells, CellID, grid, SimKernel)

Symplectic predictor. With `pos_cells` (the `PosCell` array of the half step
positions, for positions stored in a higher precision than the working
precision) the kernel also writes the cell relative form of every half step
position; `CellID`, `grid` and `SimKernel` are then required.
`first_motion = true` also applies the first prescribed-motion half increment
before constructing the predictor, for single-neighbor DBC steps.
`reuse_predictors = true` uses the reorder scratch as dense predictor outputs.
Fixed position/velocity entries must be initialized after every rebuild; this
kernel leaves them untouched. Density and cell-relative preparation still cover
every particle.
With `inverse_density` and/or `pressure`, prediction also writes each predictor
reciprocal and pressure.
`carried = true` reuses total acceleration, including gravity, from the previous
corrector or a startup/rebuild interaction with `include_gravity = Val(true)`.
The default expects interaction acceleration and adds gravity once.
"""
mutable struct _HalfStepLaunchCfg
    Positionₙ⁺::Any; Velocityₙ⁺::Any; ρₙ⁺::Any
    Position::Any; Velocity::Any; Acceleration::Any; Density::Any; dρdtI::Any
    ParticleType::Any; GroupMarker::Any; motion::Any; step::Any; SimConstants::Any
    pos_cells::Any; CellID::Any; grid::Any; SimKernel::Any; boundary_mode::Any
    first_motion::Bool; reuse_predictors::Bool; inverse_density::Any; pressure::Any
    carried::Bool; cleaning::Any; vel_rho_half::Any; cell_overflow::Any
    acc_source::Any; clear_rate::Bool; shift_velocity::Any; ∇Cᵢ::Any
    flag_shift::Any; shift_velocity_out::Any; target_indices::Any; cp_ale::Any
    _HalfStepLaunchCfg() = new()
end

function launch_half_step!(Positionₙ⁺, Velocityₙ⁺, ρₙ⁺,
                           Position, Velocity, Acceleration, Density, dρdtI,
                           ParticleType, GroupMarker, motion, step, SimConstants;
                           pos_cells = nothing, CellID = nothing, grid = nothing, SimKernel = nothing,
                           boundary_mode = SimpleMDBC(), first_motion::Bool = false, reuse_predictors::Bool = false,
                           inverse_density = nothing, pressure = nothing, carried::Bool = false, cleaning = nothing,
                           vel_rho_half = nothing, cell_overflow = nothing,
                           acc_source = nothing, clear_rate::Bool = false,
                           shift_velocity = nothing, ∇Cᵢ = nothing,
                           flag_shift::Val = Val(false),
                           shift_velocity_out = nothing,
                           target_indices = nothing,
                           cp_ale = nothing)
    cfg = _HalfStepLaunchCfg()
    cfg.Positionₙ⁺ = Positionₙ⁺; cfg.Velocityₙ⁺ = Velocityₙ⁺; cfg.ρₙ⁺ = ρₙ⁺
    cfg.Position = Position; cfg.Velocity = Velocity; cfg.Acceleration = Acceleration
    cfg.Density = Density; cfg.dρdtI = dρdtI; cfg.ParticleType = ParticleType
    cfg.GroupMarker = GroupMarker; cfg.motion = motion; cfg.step = step; cfg.SimConstants = SimConstants
    cfg.pos_cells = pos_cells; cfg.CellID = CellID; cfg.grid = grid; cfg.SimKernel = SimKernel
    cfg.boundary_mode = boundary_mode; cfg.first_motion = first_motion; cfg.reuse_predictors = reuse_predictors
    cfg.inverse_density = inverse_density; cfg.pressure = pressure; cfg.carried = carried
    cfg.cleaning = cleaning; cfg.vel_rho_half = vel_rho_half; cfg.cell_overflow = cell_overflow
    cfg.acc_source = acc_source; cfg.clear_rate = clear_rate; cfg.shift_velocity = shift_velocity
    cfg.∇Cᵢ = ∇Cᵢ; cfg.flag_shift = flag_shift; cfg.shift_velocity_out = shift_velocity_out
    cfg.target_indices = target_indices; cfg.cp_ale = cp_ale
    return _launch_half_step_impl!(cfg)
end

@noinline function _launch_half_step_impl!(cfg::_HalfStepLaunchCfg)
    (; Positionₙ⁺, Velocityₙ⁺, ρₙ⁺, Position, Velocity, Acceleration, Density, dρdtI,
       ParticleType, GroupMarker, motion, step, SimConstants, pos_cells, CellID, grid,
       SimKernel, boundary_mode, first_motion, reuse_predictors, inverse_density, pressure,
       carried, cleaning, vel_rho_half, cell_overflow, acc_source, clear_rate,
       shift_velocity, ∇Cᵢ, flag_shift, shift_velocity_out, target_indices, cp_ale) = cfg
    n = target_indices === nothing ? length(Position) : length(target_indices)
    n == 0 && return nothing
    canonical_dst = vel_rho_pair(Velocityₙ⁺, ρₙ⁺)
    if vel_rho_half === nothing
        vel_rho_half = canonical_dst
    elseif canonical_dst !== nothing && vel_rho_half !== canonical_dst
        throw(ArgumentError("Packed vel_rho_half must match canonical predictor Velocity/Density views"))
    end
    vel_rho_src = first_motion ? nothing : vel_rho_pair(Velocity, Density)
    H = SimKernel === nothing ? zero(eltype(Density)) : SimKernel.H
    h = SimKernel === nothing ? zero(eltype(Density)) : SimKernel.h
    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n, ELEMENTWISE_THREADS) half_step_kernel!(
        Positionₙ⁺, Velocityₙ⁺, ρₙ⁺,
        Position, Velocity, Acceleration, Density, dρdtI,
        ParticleType, GroupMarker, motion, step, SimConstants,
        pos_cells, CellID, grid, H, boundary_mode, inverse_density, pressure, Val(reuse_predictors), Val(first_motion), Val(carried), Int32(n), cleaning,
        vel_rho_half, cell_overflow, vel_rho_src, acc_source, Val(clear_rate),
        shift_velocity, ∇Cᵢ, h, flag_shift, shift_velocity_out, target_indices, cp_ale)
    return nothing
end

#---------------------------------------------------------------
# Final step: density update, density limiting, symplectic corrector, the
# pressure for the next step and the per step reduction (time step limits and
# displacement) for the next step.
#
# The corrector advances the position with the half step velocity `Velocityₙ⁺`
# (the velocity the second neighbour loop was evaluated at) times `dt`, which
# is the scheme of the CPU `FullTimeStep`.
#---------------------------------------------------------------

"""
Per particle quantities reduced once per step: the viscous time step term,
the force based time step term and the displacement since the last half step
(used to decide when the cell list must be rebuilt). `r` and `posn` may be
of a higher precision than the rest; the result is in the working precision
of `h`.
"""
@inline function step_map(i, Position, Velocity, Acceleration, Positionₙ⁺, h, η², pair_signal = nothing)
    @inbounds begin
        r = Position[i]
        v = Velocity[i]
        a = Acceleration[i]
        posn = Positionₙ⁺[i]
    end
    return step_values(r, v, a, posn, h, η²,pair_signal)
end

@inline function step_values(r::SVector{D, TP}, v::SVector{D, T}, a, posn::SVector{D, TP}, h::T,
                             η²::T,pair_signal = nothing) where {D, TP, T}
    rT   = SVector{D, T}(r)
    visc = pair_signal === nothing ? abs(h * dot(v, rT) / (dot(rT, rT) + η²)) : CUDA.sqrt(dot(v, v))
    a2   = dot(a, a)
    dt1  = a2 > zero(T) ? CUDA.sqrt(h * CUDA.rsqrt(a2)) : T(Inf)
    dr   = posn - r
    disp = T(CUDA.sqrt(dot(dr, dr)))   # the difference in the position precision
    return SVector{3, T}(visc, dt1, disp)
end

@inline step_reduce(a::SVector{3, T}, b::SVector{3, T}) where {T} =
    SVector{3, T}(max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]))
@inline step_reduce(a::SVector{4, T}, b::SVector{4, T}) where {T} =
    SVector{4, T}(max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]), max(a[4], b[4]))

@inline store_step_statistics!(partial, acc, signal) = block_reduce_store!(partial, acc, step_reduce)
@inline function store_step_statistics!(partial, acc, signal::PairSignalPartials)
    r = block_reduce(SVector(acc[1], acc[2], acc[3], integration_pair_maximum(signal)), step_reduce)
    if threadIdx().x == Int32(1)
        @inbounds begin
            partial[blockIdx().x] = SVector(r[1], r[2], r[3])
            signal.reduced[blockIdx().x] = r[4]
        end
    end
    return nothing
end

function final_step_kernel!(Position, Velocity, Acceleration, Density, dρdtI, ρₙ⁺, Positionₙ⁺,
                            Velocityₙ⁺, ParticleType, ∇Cᵢ, ∇◌rᵢ, step, SimKernel, SimConstants,
                            partial, ::Val{FlagShift}, boundary_mode, GhostPoints, GhostNormals, BoundarySlots,
                            PosCells, CellID, gridarg, InvDensity, NextInvDensity, NextPressure,
                            diagnostic_partial, particle_ids, damping, ::Val{CommitStep}, n::Int32, cleaning = nothing, pair_signal = nothing,
                            batch_end = nothing, vel_rho = nothing, cell_overflow = nothing,
                            vel_rho_half = nothing, acc_source = nothing, ::Val{ClearRate} = Val(false),
                            shift_velocity = nothing, shift_velocity_in = nothing,
                            target_indices = nothing, cp_ale = nothing) where {FlagShift, CommitStep, ClearRate}
    step_active(step) || return nothing
    dt = step_dt(step)
    (; g, ρ₀) = SimConstants
    ρ₀⁻¹ = inv(ρ₀)
    T = eltype(Density)
    canonical_dst = is_canonical_vel_rho(vel_rho, Velocity, Density)
    acc_red = SVector{3, T}(zero(T), T(Inf), zero(T))
    acc_ov = zero(T)
    cleaning_speed = zero(T)
    acc_diagnostic = diagnostic_init(diagnostic_partial)

    idx = thread_index()
    stride = blockDim().x * gridDim().x
    @inbounds while idx <= n
        i = target_indices === nothing ? idx : target_indices[idx]
        type = ParticleType[i]
        cleaning_commit!(cleaning,i,type,dt)
        if type == Frozen
            if acc_source !== nothing
                zero_n3l_acc_rate!(acc_source, dρdtI, i, Val(ClearRate))
            end
            ρ = canonical_dst ? load_vel_rho(vel_rho, i).rho : Density[i]
            if !canonical_dst
                store_vel_rho!(vel_rho, i, Velocity[i], ρ)
            end
            store_inverse_density!(NextInvDensity, i, ρ)
            if NextPressure !== nothing
                store_pressure!(NextPressure, i, particle_pressure(ρ, type, SimConstants.c₀, ρ₀, boundary_mode, ρ₀⁻¹, SimConstants.BackgroundPressure))
            end
            idx += stride
            continue
        end
        ML = MotionLimiterValue(T, type)

        v_old, ρ = if canonical_dst
            vr = load_vel_rho(vel_rho, i)
            vr.vel, vr.rho
        else
            Velocity[i], Density[i]
        end
        vₙ⁺, ρ_half = if vel_rho_half !== nothing
            vr_h = load_vel_rho(vel_rho_half, i)
            vr_h.vel, vr_h.rho
        else
            Velocityₙ⁺[i], ρₙ⁺[i]
        end

        # DensityEpsi! followed by LimitDensityAtBoundary! (CPU order: "07
        # Final Density", "08 Final LimitDensityAtBoundary")
        if acc_source !== nothing
            acc_in, rate_in = consume_n3l_acc_rate!(acc_source, dρdtI, i, Val(false))
        else
            acc_in, rate_in = load_acc_rate(Acceleration, dρdtI, i)
        end
        epsi = -divide_by_density(rate_in, InvDensity, i, ρ_half) * dt
        ale_mass = cp_ale !== nothing && cp_ale.pmass !== nothing && type == Fluid
        dm_i = zero(T)
        m_old = m_half = m_new = SimConstants.m₀
        if ale_mass
            m_old = cp_ale.pmass[i]
            m_half = cp_ale.pmass_half[i]
            dm_i = cp_ale.dm_dt[i]
            m_new = max(m_old + dm_i * dt, T(0.25) * SimConstants.m₀)
            ρ = ale_final_density(ρ, epsi, m_old, m_half, m_new)
        else
            ρ *= (2 - epsi) / (2 + epsi)
        end
        ρ    = boundary_mode isa ClonedPressureBoundary && is_pressure_boundary(type) ? ρ_half : limit_density(ρ, ρ₀, ML)
        if !canonical_dst
            Density[i] = ρ
        end
        cleaning_speed = max(cleaning_speed,signal_value(cleaning,type,ρ,SimConstants))
        # The predictor reciprocal must be consumed before an aliased cache is overwritten.
        store_inverse_density!(NextInvDensity, i, ρ)
        if NextPressure !== nothing
            store_pressure!(NextPressure, i, particle_pressure(ρ, type, SimConstants.c₀, ρ₀, boundary_mode, ρ₀⁻¹, SimConstants.BackgroundPressure))
        end

        # FullTimeStep
        acc = acc_in + ConstructGravitySVector(acc_in, g * GravityFactorValue(T, type))
        packed_n3l = acc_source isa CuDeviceArray{AccRate{3, Float32}}
        stored_rate = (acc_source !== nothing && ClearRate && !packed_n3l) ? zero(rate_in) : rate_in
        store_acc!(Acceleration, dρdtI, i, acc, stored_rate)
        if acc_source !== nothing && ClearRate && !packed_n3l && !(Acceleration isa Union{AccRateAccView, AccRate16AccView})
            dρdtI[i] = zero(rate_in)
        end

        # Symplectic corrector: the position moves with the half step velocity
        old_x = load_vec(Position, i)
        x = old_x
        if cp_ale !== nothing && type == Fluid
            δv_cp = cp_ale.shift_vel[i]
            x += (vₙ⁺ + δv_cp) * dt * ML
            if cp_ale.pmass !== nothing
                cp_ale.pmass[i] = m_new
                v = (m_old * v_old + (dt * ML) * (m_half * acc + dm_i * vₙ⁺)) / m_new
            else
                v = v_old + acc * dt * ML
            end
        else
            v = v_old + acc * dt * ML
            if FlagShift === true
                D     = length(v)
                A     = 2      # Value between 1 to 6 advised
                A_FST = 0      # zero for internal flows
                A_FSM = D      # 2d, 3d val different
                A_FSC = (∇◌rᵢ[i] - A_FST) / (A_FSM - A_FST)
                δxᵢ = A_FSC < 0 ? zero(v) : -A_FSC * A * SimKernel.h * CUDA.sqrt(dot(vₙ⁺, vₙ⁺)) * dt * ∇Cᵢ[i]
                x += (vₙ⁺ * dt + δxᵢ) * ML
            elseif is_consistent_shifting(Val(FlagShift)) && (shift_velocity_in !== nothing || shift_velocity !== nothing || !shifting_ale(Val(FlagShift))) && type == Fluid
                δv = if shifting_ale(Val(FlagShift))
                    sv_src = shift_velocity_in !== nothing ? shift_velocity_in : shift_velocity
                    sv_src[i]
                else
                    consistent_shifting_velocity(
                        ∇Cᵢ[i], v, step_umax(step), SimConstants.c₀, dt, SimKernel.h, SimConstants.dx,
                        shifting_fraction(FlagShift), shifting_strength(FlagShift), false)
                end
                x += (vₙ⁺ + δv) * dt * ML
            else
                x += (vₙ⁺ * dt) * ML
                if is_planar_shifting(Val(FlagShift)) && type == Fluid
                    x += planar_shifting_displacement(∇Cᵢ[i], vₙ⁺, dt, SimKernel.h, SimConstants.dx, shifting_fraction(FlagShift))
                end
            end
        end
        store_vec!(Position, i, x)
        v = damped_velocity(damping, x, v, type, dt, step_time(step) + dt)
        if is_consistent_shifting(Val(FlagShift)) && shifting_ale(Val(FlagShift)) && shift_velocity !== nothing && type == Fluid
            shift_velocity[i] = consistent_shifting_velocity(
                ∇Cᵢ[i], v, step_umax(step), SimConstants.c₀, dt, SimKernel.h, SimConstants.dx,
                shifting_fraction(FlagShift), shifting_strength(FlagShift), !shifting_ricci(Val(FlagShift)))
        end
        if canonical_dst
            store_vel_rho_state!(vel_rho, i, v, ρ, SimConstants.c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
        else
            store_vec!(Velocity, i, v)
            store_vel_rho_state!(vel_rho, i, v, ρ, SimConstants.c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
        end
        acc_ov = max(acc_ov, store_pos_cell_overflow!(PosCells, cell_overflow, i, x, CellID, gridarg, SimKernel.H))
        # Keep SimpleMDBC output and the next step's correction at the accepted pose.
        if (boundary_mode isa SimpleMDBC || boundary_mode isa ClonedPressureBoundary) &&
            type == Moving && GhostPoints !== nothing && GhostNormals !== nothing
            slot = BoundarySlots === nothing ? i : BoundarySlots[i]
            slot == 0 || (GhostPoints[slot] = x + GhostNormals[slot])
        end

        # Values for the time step and cell list update decision of the next step
        values = step_values(x, v, acc, Positionₙ⁺[i], SimKernel.h, SimKernel.η²,pair_signal)
        if (is_concentration_shifting(Val(FlagShift)) || cp_ale !== nothing) && type == Fluid
            # A shift can partly cancel the corrector's advective displacement.
            # Include the excursion to the predictor in the rebuild bound.
            d_pred = Positionₙ⁺[i] - old_x
            values = setindex(values, max(values[3], T(CUDA.sqrt(dot(d_pred, d_pred)))), 3)
        end
        acc_red = step_reduce(acc_red, values)
        acc_diagnostic = diagnostic_accumulate(acc_diagnostic, values, particle_ids, i)

        idx += stride
    end

    store_step_statistics!(partial, acc_red, pair_signal)
    block_update_cell_overflow!(cell_overflow, acc_ov, Int32(1))
    store_signal!(cleaning,cleaning_speed)
    diagnostic_store!(diagnostic_partial, acc_diagnostic)
    # A single block has completed every particle write at the reduction barrier.
    CommitStep && threadIdx().x == 1 && commit_kernel!(step)
    complete_final_step!(batch_end, step)
    return nothing
end

"""
    complete_final_step!(batch_end, step)

Let the last block of a multi-block final integration complete the step in
the same launch, instead of a following single-block kernel. Every block
publishes its particle writes and partial reductions, then counts itself in
`batch_end.done`. The last block commits the step (`batch_end.finish ===
nothing`) or runs `finish_kernel!` with `commit_previous` on those partials,
selecting the next timestep exactly like the separate launch, and resets the
counter for the next step.
"""
@inline complete_final_step!(::Nothing, step) = nothing
# Inlined with `finish_kernel!`: passing the argument bundle to an out-of-line
# call makes every thread copy the kernel parameters to local memory.
@inline function complete_final_step!(batch_end, step)
    # Thread 1 wrote this block's partial reductions; publish them, count the
    # block, and order the last block's reads after every counted write.
    sync_threads()
    last = CuStaticSharedArray(Int32, 1)
    if threadIdx().x == Int32(1)
        CUDA.threadfence()
        ticket = CUDA.atomic_add!(pointer(batch_end.done), Int32(1))
        is_last = ticket == gridDim().x - Int32(1)
        is_last && CUDA.threadfence()
        @inbounds last[1] = Int32(is_last)
    end
    sync_threads()
    @inbounds (last[1] == Int32(0)) && return nothing
    if batch_end.finish === nothing
        threadIdx().x == Int32(1) && @inline commit_kernel!(step)
    else
        @inline finish_kernel!(step, batch_end.finish...)
    end
    threadIdx().x == Int32(1) && (@inbounds batch_end.done[1] = Int32(0))
    return nothing
end

"""
Launch the final step. Uses `red.nblocks` blocks in a grid stride loop so the
per block reduction results fit the reduction workspace; they are consumed by
`launch_finish!` (device) or `finish_reduction(red, step_reduce, init)` (host).
`step` is a `StepState` or a `HostStep` with a fixed `dt`.
`commit_step = true` commits the device step after the reduction barrier and
requires a single reduction block; multiple blocks need a separate commit launch
or `batch_end`. With `batch_end = (; done, finish)` (a zeroed `Int32` counter and
`nothing` or `finish_arguments(...; commit_previous = true)`), the last block to
finish commits the step, or commits it and selects the next timestep, in this
launch (see `complete_final_step!`). Use it only when nothing else of the step
runs after final integration.
With `pos_cells` (the `PosCell` array of the start-of-step positions) the
kernel also writes the cell relative form of the new positions for the cell
list whose sorted cell ids are `CellID`, so the next step needs no separate
pass; `CellID` and `grid` are then required.
`inverse_density` must hold the evaluated predictor reciprocals, including any
boundary corrections, for reuse in the final density update.
With `next_inverse_density` and/or `next_pressure`, also cache the accepted
density's reciprocal and pressure for the next step. `next_inverse_density`
may alias `inverse_density`: each predictor reciprocal is read before being
overwritten. Frozen entries cache their unchanged accepted density.
Without these destinations, the predictor caches are left unchanged.
With `diagnostics`, retain the stable `particle_ids` of both timestep limits
alongside the numerical reduction, excluding the same frozen entries.
"""
mutable struct _FinalStepLaunchCfg
    Position::Any; Velocity::Any; Acceleration::Any; Density::Any; dρdtI::Any; ρₙ⁺::Any
    Positionₙ⁺::Any; Velocityₙ⁺::Any; ParticleType::Any; ∇Cᵢ::Any; ∇◌rᵢ::Any
    step::Any; SimKernel::Any; SimConstants::Any; red::Any; FlagShift::Any
    boundary_mode::Any; ghost_points::Any; ghost_normals::Any; boundary_slots::Any
    pos_cells::Any; CellID::Any; grid::Any; commit_step::Bool
    inverse_density::Any; next_inverse_density::Any; next_pressure::Any
    diagnostics::Any; particle_ids::Any; damping::Any; cleaning::Any; pair_signal::Any
    batch_end::Any; vel_rho::Any; cell_overflow::Any; vel_rho_half::Any
    acc_source::Any; clear_rate::Bool; shift_velocity::Any; shift_velocity_in::Any; target_indices::Any; cp_ale::Any
    function _FinalStepLaunchCfg()
        cfg = new()
        cfg.target_indices = nothing
        cfg.cp_ale = nothing
        return cfg
    end
end

function launch_final_step!(Position, Velocity, Acceleration, Density, dρdtI, ρₙ⁺, Positionₙ⁺,
                            Velocityₙ⁺, ParticleType, ∇Cᵢ, ∇◌rᵢ, step, SimKernel, SimConstants,
                            red::ReductionWorkspace, FlagShift::Val; boundary_mode = SimpleMDBC(),
                            ghost_points = nothing, ghost_normals = nothing, boundary_slots = nothing,
                            pos_cells = nothing, CellID = nothing, grid = nothing, commit_step::Bool = false,
                            inverse_density = nothing, next_inverse_density = nothing, next_pressure = nothing,
                            diagnostics = nothing, particle_ids = nothing, damping = (), cleaning = nothing, pair_signal = nothing,
                            batch_end = nothing, vel_rho = nothing, cell_overflow = nothing, vel_rho_half = nothing,
                            acc_source = nothing, clear_rate::Bool = false, shift_velocity = nothing,
                            shift_velocity_in = nothing, target_indices = nothing, cp_ale = nothing)
    cfg = _FinalStepLaunchCfg()
    cfg.Position = Position; cfg.Velocity = Velocity; cfg.Acceleration = Acceleration; cfg.Density = Density
    cfg.dρdtI = dρdtI; cfg.ρₙ⁺ = ρₙ⁺; cfg.Positionₙ⁺ = Positionₙ⁺; cfg.Velocityₙ⁺ = Velocityₙ⁺
    cfg.ParticleType = ParticleType; cfg.∇Cᵢ = ∇Cᵢ; cfg.∇◌rᵢ = ∇◌rᵢ; cfg.step = step
    cfg.SimKernel = SimKernel; cfg.SimConstants = SimConstants; cfg.red = red; cfg.FlagShift = FlagShift
    cfg.boundary_mode = boundary_mode; cfg.ghost_points = ghost_points; cfg.ghost_normals = ghost_normals
    cfg.boundary_slots = boundary_slots; cfg.pos_cells = pos_cells; cfg.CellID = CellID; cfg.grid = grid
    cfg.commit_step = commit_step; cfg.inverse_density = inverse_density
    cfg.next_inverse_density = next_inverse_density; cfg.next_pressure = next_pressure
    cfg.diagnostics = diagnostics; cfg.particle_ids = particle_ids; cfg.damping = damping
    cfg.cleaning = cleaning; cfg.pair_signal = pair_signal; cfg.batch_end = batch_end
    cfg.vel_rho = vel_rho; cfg.cell_overflow = cell_overflow; cfg.vel_rho_half = vel_rho_half
    cfg.acc_source = acc_source; cfg.clear_rate = clear_rate; cfg.shift_velocity = shift_velocity
    cfg.shift_velocity_in = shift_velocity_in; cfg.target_indices = target_indices; cfg.cp_ale = cp_ale
    return _launch_final_step_impl!(cfg)
end

@noinline function _launch_final_step_impl!(cfg::_FinalStepLaunchCfg)
    (; Position, Velocity, Acceleration, Density, dρdtI, ρₙ⁺, Positionₙ⁺, Velocityₙ⁺,
       ParticleType, ∇Cᵢ, ∇◌rᵢ, step, SimKernel, SimConstants, red, FlagShift,
       boundary_mode, ghost_points, ghost_normals, boundary_slots, pos_cells, CellID, grid,
       commit_step, inverse_density, next_inverse_density, next_pressure, diagnostics,
       particle_ids, damping, cleaning, pair_signal, batch_end, vel_rho, cell_overflow,
       vel_rho_half, acc_source, clear_rate, shift_velocity, shift_velocity_in, target_indices, cp_ale) = cfg
    commit_step && red.nblocks != 1 && throw(ArgumentError("fused commit requires one reduction block"))
    commit_step && batch_end !== nothing && throw(ArgumentError("a single-block commit and a batch-end completion are exclusive"))
    batch_end === nothing || step isa StepState ||
        throw(ArgumentError("batch-end completion requires the device step state"))
    next_inverse_density === nothing || length(next_inverse_density) == length(Density) ||
        throw(DimensionMismatch("Next-state reciprocal cache must have one entry per density"))
    next_pressure === nothing || length(next_pressure) == length(Density) ||
        throw(DimensionMismatch("Next-state pressure cache must have one entry per density"))
    n = target_indices === nothing ? length(Position) : length(target_indices)
    if n == 0
        T = eltype(Density)
        fill!(red.partial, SVector{3, T}(zero(T), T(Inf), zero(T)))
        return nothing
    end
    canonical_dst = vel_rho_pair(Velocity, Density)
    if vel_rho === nothing
        vel_rho = canonical_dst
    elseif canonical_dst !== nothing && vel_rho !== canonical_dst
        throw(ArgumentError("Packed vel_rho must match canonical Velocity/Density views"))
    end
    canonical_half = vel_rho_pair(Velocityₙ⁺, ρₙ⁺)
    if vel_rho_half === nothing
        vel_rho_half = canonical_half
    elseif canonical_half !== nothing && vel_rho_half !== canonical_half
        throw(ArgumentError("Packed vel_rho_half must match canonical predictor Velocity/Density views"))
    end
    if diagnostics !== nothing
        diagnostics.reduction.nblocks == red.nblocks || throw(DimensionMismatch("Timestep diagnostic reduction must match the step reduction"))
        particle_ids !== nothing && length(particle_ids) == length(Position) || throw(DimensionMismatch("Timestep diagnostics require one stable ID per particle"))
    end
    diagnostic_partial = diagnostics === nothing ? nothing : diagnostics.reduction.partial
    # Full inlining keeps the batch-end path from taking kernel parameters by
    # reference, which would copy them to local memory in every thread.
    @cuda always_inline=(batch_end !== nothing) threads=ELEMENTWISE_THREADS blocks=red.nblocks final_step_kernel!(
        Position, Velocity, Acceleration, Density, dρdtI, ρₙ⁺, Positionₙ⁺,
        Velocityₙ⁺, ParticleType, ∇Cᵢ, ∇◌rᵢ, step, SimKernel, SimConstants,
        red.partial, FlagShift, boundary_mode, ghost_points, ghost_normals, boundary_slots,
        pos_cells, CellID, grid, inverse_density, next_inverse_density, next_pressure,
        diagnostic_partial, particle_ids, damping, Val(commit_step), Int32(n), cleaning, pair_signal, batch_end,
        vel_rho, cell_overflow, vel_rho_half, acc_source, Val(clear_rate), shift_velocity, shift_velocity_in,
        target_indices, cp_ale)
    return nothing
end

#---------------------------------------------------------------
# Classical 4-stage, 4th-order Runge–Kutta (RK4) stage and final kernels.
# Uses running weighted-sum accumulators (pos_sum, vel_sum, rho_sum) so only
# one extra accumulator set is allocated alongside the stage state arrays.
#---------------------------------------------------------------

function rk4_stage_kernel!(pos_sum, vel_sum, rho_sum,
                           Positionₛ, Velocityₛ, ρₛ,
                           Position, Velocity, Acceleration, Density, dρdtI,
                           ParticleType, GroupMarker, motion, step, SimConstants,
                           PosCellsₛ, CellID, gridarg, H, boundary_mode,
                           InvDensityₛ, Pressureₛ, ::Val{Stage}, n::Int32,
                           cleaning = nothing, psi_sum = nothing,
                           vel_rho_stage = nothing, cell_overflow = nothing, vel_rho_src = nothing,
                           shift_velocity = nothing, ∇Cᵢ = nothing, h = zero(eltype(Density)),
                           ::Val{FlagShift} = Val(false), shift_velocity_out = nothing,
                           target_indices = nothing) where {Stage, FlagShift}
    step_active(step) || return nothing
    idx = thread_index()
    T = eltype(Density)
    ov = zero(T)
    if idx <= n
        i = target_indices === nothing ? idx : (@inbounds target_indices[idx])
        dt = step_dt(step)
        w = Stage == 1 ? (one(T) / T(6)) : (one(T) / T(3))
        α_dt = Stage == 3 ? dt : (dt / T(2))
        (; g, ρ₀) = SimConstants
        ρ₀⁻¹ = inv(ρ₀)
        canonical_src = is_canonical_vel_rho(vel_rho_src, Velocity, Density)
        canonical_stg = is_canonical_vel_rho(vel_rho_stage, Velocityₛ, ρₛ)
        @inbounds begin
            type = ParticleType[i]
            cleaning_rk4_stage!(cleaning, psi_sum, i, type, dt, Val(Stage))
            if type == Frozen
                if Stage == 1
                    pos_sum[i] = zero(eltype(pos_sum))
                    vel_sum[i] = zero(eltype(vel_sum))
                    rho_sum[i] = zero(T)
                end
                x = load_vec(Position, i)
                v, ρ = if canonical_src
                    vr = load_vel_rho(vel_rho_src, i)
                    vr.vel, vr.rho
                else
                    Velocity[i], Density[i]
                end
                store_vec!(Positionₛ, i, x)
                if canonical_stg
                    store_vel_rho_state!(vel_rho_stage, i, v, ρ, SimConstants.c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
                else
                    Velocityₛ[i] = v
                    ρₛ[i] = ρ
                    store_vel_rho_state!(vel_rho_stage, i, v, ρ, SimConstants.c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
                end
                store_inverse_density!(InvDensityₛ, i, ρ)
                if Pressureₛ !== nothing
                    store_pressure!(Pressureₛ, i, particle_pressure(ρ, type, SimConstants.c₀, ρ₀, boundary_mode, ρ₀⁻¹, SimConstants.BackgroundPressure))
                end
                ov = store_pos_cell_overflow!(PosCellsₛ, cell_overflow, i, x, CellID, gridarg, H, Int32(2))
            else
                ML = MotionLimiterValue(T, type)
                x₀ = load_vec(Position, i)
                v₀, ρ₀_i = if canonical_src
                    vr = load_vel_rho(vel_rho_src, i)
                    vr.vel, vr.rho
                else
                    Velocity[i], Density[i]
                end
                v_cur = if Stage == 1
                    v₀
                elseif canonical_stg
                    load_vel_rho(vel_rho_stage, i).vel
                else
                    Velocityₛ[i]
                end
                δv = (is_consistent_shifting(Val(FlagShift)) && shift_velocity !== nothing && type == Fluid) ?
                    shift_velocity[i] : zero(v_cur)
                v_adv = v_cur + δv
                acc_in, rate_in = load_acc_rate(Acceleration, dρdtI, i)
                acc = acc_in + ConstructGravitySVector(acc_in, g * GravityFactorValue(T, type))

                if Stage == 1
                    pos_sum[i] = w * v_adv
                    vel_sum[i] = w * acc
                    rho_sum[i] = w * rate_in
                else
                    pos_sum[i] += w * v_adv
                    vel_sum[i] += w * acc
                    rho_sum[i] += w * rate_in
                end

                x_next = x₀ + (α_dt * ML) * v_adv
                v_next = v₀ + (α_dt * ML) * acc
                if motion.active && type == Moving
                    grp = GroupMarker[i]
                    if motion.has[grp]
                        t_stage = step_time(step) + (Stage == 3 ? dt : (dt / T(2)))
                        active_m = (t_stage >= motion.start[grp]) & (t_stage <= motion.start[grp] + motion.duration[grp])
                        v_m = active_m ? motion.velocity[grp] * motion.direction[grp] : zero(v_next)
                        v_next = v_m
                        if motion.move_particles[grp]
                            x_next = x₀ + α_dt * v_m
                        end
                    end
                end
                ρ_next = limit_density(ρ₀_i + α_dt * rate_in, ρ₀, ML)
                if is_consistent_shifting(Val(FlagShift)) && type == Fluid && ∇Cᵢ !== nothing
                    dst_sv = shift_velocity_out !== nothing ? shift_velocity_out : shift_velocity
                    if dst_sv !== nothing
                        dst_sv[i] = consistent_shifting_velocity(
                            ∇Cᵢ[i], v_next, step_umax(step), SimConstants.c₀, dt, h, SimConstants.dx,
                            shifting_fraction(FlagShift), shifting_strength(FlagShift), shifting_ale(Val(FlagShift)))
                    end
                end

                store_vec!(Positionₛ, i, x_next)
                if canonical_stg
                    store_vel_rho_state!(vel_rho_stage, i, v_next, ρ_next, SimConstants.c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
                else
                    Velocityₛ[i] = v_next
                    ρₛ[i] = ρ_next
                    store_vel_rho_state!(vel_rho_stage, i, v_next, ρ_next, SimConstants.c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
                end
                store_inverse_density!(InvDensityₛ, i, ρ_next)
                if Pressureₛ !== nothing
                    store_pressure!(Pressureₛ, i, particle_pressure(ρ_next, type, SimConstants.c₀, ρ₀, boundary_mode, ρ₀⁻¹, SimConstants.BackgroundPressure))
                end
                ov = store_pos_cell_overflow!(PosCellsₛ, cell_overflow, i, x_next, CellID, gridarg, H, Int32(2))
            end
        end
    end
    block_update_cell_overflow!(cell_overflow, ov, Int32(2))
    return nothing
end

function launch_rk4_stage!(pos_sum, vel_sum, rho_sum,
                           Positionₛ, Velocityₛ, ρₛ,
                           Position, Velocity, Acceleration, Density, dρdtI,
                           ParticleType, GroupMarker, motion, step, SimConstants, stage::Val;
                           pos_cells = nothing, CellID = nothing, grid = nothing, SimKernel = nothing,
                           boundary_mode = SimpleMDBC(), inverse_density = nothing, pressure = nothing,
                           cleaning = nothing, psi_sum = nothing,
                           vel_rho_stage = nothing, cell_overflow = nothing,
                           shift_velocity = nothing, ∇Cᵢ = nothing, flag_shift::Val = Val(false),
                           shift_velocity_out = nothing, target_indices = nothing)
    n = target_indices === nothing ? length(Position) : length(target_indices)
    n == 0 && return nothing
    canonical_stg = vel_rho_pair(Velocityₛ, ρₛ)
    vel_rho_stage = vel_rho_stage === nothing ? canonical_stg : vel_rho_stage
    vel_rho_src = vel_rho_pair(Velocity, Density)
    H = SimKernel === nothing ? zero(eltype(Density)) : SimKernel.H
    h = SimKernel === nothing ? zero(eltype(Density)) : SimKernel.h
    @cuda threads=ELEMENTWISE_THREADS blocks=cld(n, ELEMENTWISE_THREADS) rk4_stage_kernel!(
        pos_sum, vel_sum, rho_sum,
        Positionₛ, Velocityₛ, ρₛ,
        Position, Velocity, Acceleration, Density, dρdtI,
        ParticleType, GroupMarker, motion, step, SimConstants,
        pos_cells, CellID, grid, H, boundary_mode,
        inverse_density, pressure, stage, Int32(n),
        cleaning, psi_sum,
        vel_rho_stage, cell_overflow, vel_rho_src,
        shift_velocity, ∇Cᵢ, h, flag_shift, shift_velocity_out, target_indices)
    return nothing
end

function rk4_final_kernel!(pos_sum, vel_sum, rho_sum,
                           Position, Velocity, Acceleration, Density, dρdtI,
                           Positionₛ, Velocityₛ, ρₛ,
                           ParticleType, GroupMarker, motion, ∇Cᵢ, ∇◌rᵢ, step, SimKernel, SimConstants,
                           partial, ::Val{FlagShift}, boundary_mode,
                           GhostPoints, GhostNormals, BoundarySlots,
                           PosCells, CellID, gridarg, NextInvDensity, NextPressure,
                           diagnostic_partial, particle_ids, damping, ::Val{CommitStep}, n::Int32,
                           cleaning = nothing, psi_sum = nothing,
                           pair_signal = nothing, batch_end = nothing,
                           vel_rho = nothing, cell_overflow = nothing, vel_rho_stage = nothing,
                           shift_velocity = nothing, shift_velocity_in = nothing,
                           target_indices = nothing) where {FlagShift, CommitStep}
    step_active(step) || return nothing
    dt = step_dt(step)
    (; g, ρ₀) = SimConstants
    ρ₀⁻¹ = inv(ρ₀)
    T = eltype(Density)
    w6 = one(T) / T(6)
    canonical_dst = is_canonical_vel_rho(vel_rho, Velocity, Density)
    canonical_stg = is_canonical_vel_rho(vel_rho_stage, Velocityₛ, ρₛ)
    acc_red = SVector{3, T}(zero(T), T(Inf), zero(T))
    acc_ov = zero(T)
    cleaning_speed = zero(T)
    acc_diagnostic = diagnostic_init(diagnostic_partial)

    idx = thread_index()
    stride = blockDim().x * gridDim().x
    @inbounds while idx <= n
        i = target_indices === nothing ? idx : target_indices[idx]
        type = ParticleType[i]
        cleaning_rk4_final!(cleaning, psi_sum, i, type, dt)
        if type == Frozen
            ρ = canonical_dst ? load_vel_rho(vel_rho, i).rho : Density[i]
            if !canonical_dst
                store_vel_rho_state!(vel_rho, i, Velocity[i], ρ, SimConstants.c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
            end
            store_inverse_density!(NextInvDensity, i, ρ)
            if NextPressure !== nothing
                store_pressure!(NextPressure, i, particle_pressure(ρ, type, SimConstants.c₀, ρ₀, boundary_mode, ρ₀⁻¹, SimConstants.BackgroundPressure))
            end
            idx += stride
            continue
        end
        ML = MotionLimiterValue(T, type)
        v_old, ρ_old = if canonical_dst
            vr = load_vel_rho(vel_rho, i)
            vr.vel, vr.rho
        else
            Velocity[i], Density[i]
        end
        v_s4, ρ_s4 = if canonical_stg
            vr_s = load_vel_rho(vel_rho_stage, i)
            vr_s.vel, vr_s.rho
        else
            Velocityₛ[i], ρₛ[i]
        end
        acc_in, rate_in = load_acc_rate(Acceleration, dρdtI, i)
        acc4 = acc_in + ConstructGravitySVector(acc_in, g * GravityFactorValue(T, type))
        sv_src = shift_velocity_in !== nothing ? shift_velocity_in : shift_velocity
        δv = (is_consistent_shifting(Val(FlagShift)) && sv_src !== nothing && type == Fluid) ?
            sv_src[i] : zero(v_s4)

        v_avg = pos_sum[i] + w6 * (v_s4 + δv)
        a_avg = vel_sum[i] + w6 * acc4
        r_avg = rho_sum[i] + w6 * rate_in

        ρ = boundary_mode isa ClonedPressureBoundary && is_pressure_boundary(type) ? ρ_s4 :
            limit_density(ρ_old + dt * r_avg, ρ₀, ML)
        if !canonical_dst
            Density[i] = ρ
        end
        cleaning_speed = max(cleaning_speed, signal_value(cleaning, type, ρ, SimConstants))
        store_inverse_density!(NextInvDensity, i, ρ)
        if NextPressure !== nothing
            store_pressure!(NextPressure, i, particle_pressure(ρ, type, SimConstants.c₀, ρ₀, boundary_mode, ρ₀⁻¹, SimConstants.BackgroundPressure))
        end

        store_acc!(Acceleration, dρdtI, i, a_avg, r_avg)
        v = v_old + (dt * ML) * a_avg
        old_x = load_vec(Position, i)
        x = old_x + (dt * ML) * v_avg
        if motion.active && type == Moving
            grp = GroupMarker[i]
            if motion.has[grp]
                t_end = step_time(step) + dt
                active_m = (t_end >= motion.start[grp]) & (t_end <= motion.start[grp] + motion.duration[grp])
                v_m = active_m ? motion.velocity[grp] * motion.direction[grp] : zero(v)
                v = v_m
                if motion.move_particles[grp]
                    x = old_x + dt * v_m
                end
            end
        end
        if FlagShift === true
            D = length(v)
            A = 2; A_FST = 0; A_FSM = D
            A_FSC = (∇◌rᵢ[i] - A_FST) / (A_FSM - A_FST)
            δxᵢ = A_FSC < 0 ? zero(v) : -A_FSC * A * SimKernel.h * CUDA.sqrt(dot(v_avg, v_avg)) * dt * ∇Cᵢ[i]
            x += δxᵢ * ML
        elseif is_planar_shifting(Val(FlagShift)) && type == Fluid
            x += planar_shifting_displacement(∇Cᵢ[i], v_avg, dt, SimKernel.h, SimConstants.dx, shifting_fraction(FlagShift))
        end
        store_vec!(Position, i, x)
        v = damped_velocity(damping, x, v, type, dt, step_time(step) + dt)
        if is_consistent_shifting(Val(FlagShift)) && shift_velocity !== nothing && type == Fluid
            shift_velocity[i] = consistent_shifting_velocity(
                ∇Cᵢ[i], v, step_umax(step), SimConstants.c₀, dt, SimKernel.h, SimConstants.dx,
                shifting_fraction(FlagShift), shifting_strength(FlagShift), shifting_ale(Val(FlagShift)))
        end
        if canonical_dst
            store_vel_rho_state!(vel_rho, i, v, ρ, SimConstants.c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
        else
            Velocity[i] = v
            store_vel_rho_state!(vel_rho, i, v, ρ, SimConstants.c₀, ρ₀, ρ₀⁻¹, SimConstants.BackgroundPressure)
        end
        acc_ov = max(acc_ov, store_pos_cell_overflow!(PosCells, cell_overflow, i, x, CellID, gridarg, SimKernel.H))
        if (boundary_mode isa SimpleMDBC || (boundary_mode isa ClonedPressureBoundary && motion.active)) &&
                type == Moving && GhostPoints !== nothing && GhostNormals !== nothing
            slot = BoundarySlots === nothing ? i : BoundarySlots[i]
            slot == 0 || (GhostPoints[slot] = x + GhostNormals[slot])
        end

        values = step_values(x, v, a_avg, old_x, SimKernel.h, SimKernel.η², pair_signal)
        if is_concentration_shifting(Val(FlagShift)) && type == Fluid
            d_s = Positionₛ[i] - old_x
            values = setindex(values, max(values[3], T(CUDA.sqrt(dot(d_s, d_s)))), 3)
        elseif type == Moving && !motion.active
            values = setindex(values, max(values[3], CUDA.sqrt(dot(v, v)) * dt), 3)
        elseif type == Floating
            values = setindex(values, max(values[3], CUDA.sqrt(dot(v_s4, v_s4)) * dt), 3)
        end
        acc_red = step_reduce(acc_red, values)
        acc_diagnostic = diagnostic_accumulate(acc_diagnostic, values, particle_ids, i)
        idx += stride
    end

    store_step_statistics!(partial, acc_red, pair_signal)
    block_update_cell_overflow!(cell_overflow, acc_ov, Int32(1))
    store_signal!(cleaning, cleaning_speed)
    diagnostic_store!(diagnostic_partial, acc_diagnostic)
    CommitStep && threadIdx().x == 1 && commit_kernel!(step)
    complete_final_step!(batch_end, step)
    return nothing
end

function launch_rk4_final!(pos_sum, vel_sum, rho_sum,
                           Position, Velocity, Acceleration, Density, dρdtI,
                           Positionₛ, Velocityₛ, ρₛ,
                           ParticleType, GroupMarker, motion, ∇Cᵢ, ∇◌rᵢ, step, SimKernel, SimConstants,
                           red::ReductionWorkspace, FlagShift::Val;
                           boundary_mode = SimpleMDBC(),
                           ghost_points = nothing, ghost_normals = nothing, boundary_slots = nothing,
                           pos_cells = nothing, CellID = nothing, grid = nothing, commit_step::Bool = false,
                           next_inverse_density = nothing, next_pressure = nothing,
                           diagnostics = nothing, particle_ids = nothing, damping = (),
                           cleaning = nothing, psi_sum = nothing,
                           pair_signal = nothing, batch_end = nothing,
                           vel_rho = nothing, cell_overflow = nothing, vel_rho_stage = nothing,
                           shift_velocity = nothing, shift_velocity_in = nothing,
                           target_indices = nothing)
    n = target_indices === nothing ? length(Position) : length(target_indices)
    n == 0 && return nothing
    canonical_dst = vel_rho_pair(Velocity, Density)
    vel_rho = vel_rho === nothing ? canonical_dst : vel_rho
    canonical_stg = vel_rho_pair(Velocityₛ, ρₛ)
    vel_rho_stage = vel_rho_stage === nothing ? canonical_stg : vel_rho_stage
    diagnostic_partial = diagnostics === nothing ? nothing : diagnostics.reduction.partial
    @cuda always_inline=(batch_end !== nothing) threads=ELEMENTWISE_THREADS blocks=red.nblocks rk4_final_kernel!(
        pos_sum, vel_sum, rho_sum,
        Position, Velocity, Acceleration, Density, dρdtI,
        Positionₛ, Velocityₛ, ρₛ,
        ParticleType, GroupMarker, motion, ∇Cᵢ, ∇◌rᵢ, step, SimKernel, SimConstants,
        red.partial, FlagShift, boundary_mode,
        ghost_points, ghost_normals, boundary_slots,
        pos_cells, CellID, grid, next_inverse_density, next_pressure,
        diagnostic_partial, particle_ids, damping, Val(commit_step), Int32(n),
        cleaning, psi_sum,
        pair_signal, batch_end, vel_rho, cell_overflow, vel_rho_stage, shift_velocity, shift_velocity_in, target_indices)
    return nothing
end

"""
    launch_step_reduction!(red, Position, Velocity, Acceleration, Positionₙ⁺, SimKernel)

Per block partial results of the step reduction for a state that was not
produced by `launch_final_step!` (the initial state). Consumed by
`launch_finish!`.
Pass the same optional `diagnostics` workspace and stable `particle_ids` used
by final integration to initialize the limiter provenance too.
"""
@inline function step_map_indexed(idx, target_indices, Position, Velocity, Acceleration, Positionₙ⁺, h, η², pair_signal = nothing)
    i = @inbounds target_indices[idx]
    return step_map(i, Position, Velocity, Acceleration, Positionₙ⁺, h, η², pair_signal)
end

function launch_step_reduction!(red::ReductionWorkspace{SVector{3, T}}, Position, Velocity, Acceleration,
                                Positionₙ⁺, SimKernel; diagnostics = nothing, particle_ids = nothing,
                                cleaning_state = nothing, density = nothing, types = nothing, constants = nothing, pair_signal = nothing,
                                target_indices = nothing) where {T}
    init = SVector{3, T}(zero(T), T(Inf), zero(T))
    if target_indices === nothing
        launch_reduce!(red, step_map, step_reduce, init, length(Position), Position, Velocity, Acceleration,
                       Positionₙ⁺, T(SimKernel.h), T(SimKernel.η²), pair_signal)
    else
        launch_reduce!(red, step_map_indexed, step_reduce, init, length(target_indices), target_indices, Position, Velocity, Acceleration,
                       Positionₙ⁺, T(SimKernel.h), T(SimKernel.η²), pair_signal)
    end
    compact_pair_signal!(pair_signal)
    initialize_signal!(cleaning_state,density,types,constants)
    if diagnostics !== nothing
        launch_timestep_diagnostic_reduction!(diagnostics, Position, Velocity, Acceleration, Positionₙ⁺, particle_ids, SimKernel)
    end
    return nothing
end

function squared_step_reduction_kernel!(partials::CuDeviceVector{SVector{4, T}, 1},
                                        Position, Velocity, Acceleration, Positionₙ⁺,
                                        pair_signal, n::Int32) where {T}
    i = thread_index()
    stride = blockDim().x * gridDim().x
    acc = SVector{4, T}(zero(T), zero(T), zero(T), zero(T))
    @inbounds while i <= n
        v = Velocity[i]
        a = Acceleration[i]
        dx = SVector{length(v), T}(Positionₙ⁺[i] - Position[i])
        acc = step_reduce_max4(acc, SVector{4, T}(dot(v, v), dot(a, a), dot(dx, dx), zero(T)))
        i += stride
    end
    ps = pair_signal === nothing ? zero(T) :
        (pair_signal isa PairSignalPartials ? integration_pair_maximum(pair_signal) :
         (blockIdx().x == Int32(1) && threadIdx().x == Int32(1) ? (@inbounds pair_signal[1]) : zero(T)))
    r = block_reduce_to_thread1(SVector{4, T}(acc[1], acc[2], acc[3], max(acc[4], ps)), step_reduce_max4)
    if threadIdx().x == Int32(1)
        _store_partial4!(partials, blockIdx().x, r)
    end
    return nothing
end

"""
    launch_squared_step_reduction!(partials, Position, Velocity, Acceleration, Positionₙ⁺; pair_signal = nothing)

Populate `partials` (`CuVector{SVector{4, T}}`) with squared-norm initial step
statistics `(max ‖v‖², max ‖a‖², max ‖xₙ⁺ - x‖², max pair_signal)` for
`finish_kernel!` with `squared_partials`. Zeroes unused trailing slots so
`finish_kernel!` can reduce the full `partials` length uniformly across startup,
rebuilds, and fused-corrector steps.
"""
function launch_squared_step_reduction!(partials::CuVector{SVector{4, T}}, Position, Velocity, Acceleration,
                                        Positionₙ⁺; pair_signal = nothing,
                                        max_blocks::Integer = length(partials)) where {T}
    n = length(Position)
    fill!(partials, zero(SVector{4, T}))
    n == 0 && return nothing
    cap = clamp(Int(max_blocks), 1, length(partials))
    nb = min(cap, max(1, cld(n, ELEMENTWISE_THREADS)))
    @cuda threads=ELEMENTWISE_THREADS blocks=nb squared_step_reduction_kernel!(
        partials, Position, Velocity, Acceleration, Positionₙ⁺, pair_signal, Int32(n))
    return nothing
end

#---------------------------------------------------------------
# Device side loop control: time step from the reduction of the previous
# step (with the cell list rebuild and output time decisions) and the commit
# of a completed step. Both replace host work that needed a synchronization.
#---------------------------------------------------------------

# One block of REDUCE_THREADS threads. Combines the per block partial results
# into the time step of the next step, exactly like the host used to:
# `dt = CFL * min(dt1, h / (c₀ + visc))`, `Δx += 4 * maxdisp`. Sets the stop
# flag when the output time is reached (before computing anything) or when
# the accumulated displacement bound requires a cell list rebuild.
@inline function _nonneg_sqrt(x::T) where {T <: AbstractFloat}
    llvm_assume(!(x < zero(T)))
    return sqrt(x)
end

@inline function _commit_step!(step::DeviceStep)
    f = step.f
    s = step.i
    @inbounds if s[I_STOP] == STOP_NONE
        # Assign the deadline exactly on a clipped step, including when this
        # commit is fused into the final particle kernel. Do not relabel an
        # overshooting state: every integrator has already used the clipped dt.
        time = f[F_TIME]
        dt = f[F_DT]
        f[F_TIME] = s[I_CLIP_OUTPUT] != 0 && dt >= f[F_TCLIP] - time ? f[F_TCLIP] : time + dt
        s[I_ITER] += Int32(1)
        s[I_PHASE] = PHASE_NEED_DT
    end
    return nothing
end

function finish_kernel!(step::DeviceStep{T}, partial, nblocks::Int32, CFL::T, c₀::T, h::T,
                        diagnostic_partial, diagnostic_result, stage_sampler,dt_limit, timestep_controller = nothing,
                        ::Val{CommitPrevious} = Val(false), cleaning = nothing, pair_signal = nothing,
                        rebuild_limit::T = h, cell_overflow = nothing, rebuild_skin::T = zero(T),
                        ::Val{NetDispRebuild} = Val(false),
                        squared_partials = nothing) where {T, CommitPrevious, NetDispRebuild}
    if CommitPrevious
        threadIdx().x == Int32(1) && _commit_step!(step)
        # The preceding step's particle writes completed in earlier kernels.
        # Publish its clock/phase update before any lane tests the next step.
        sync_threads()
    end
    f = step.f
    s = step.i
    @inbounds begin
        s[I_STOP] == STOP_NONE || return nothing
        phase = s[I_PHASE]
        if phase == PHASE_NEED_DT && GPUStepState.output_time_reached(f[F_TIME], f[F_TOUT], s[I_CLIP_OUTPUT] != 0)
            if threadIdx().x == Int32(1)
                s[I_STOP] = STOP_OUTPUT
            end
            return nothing
        end
        # `dt` was computed before a rebuild interrupted the step: keep it.
        if phase == PHASE_DT_READY
            threadIdx().x == Int32(1) && GPUStepState.prepare_stage_samples!(stage_sampler, step)
            return nothing
        end
    end

    if squared_partials !== nothing
        acc4 = SVector{4, T}(zero(T), zero(T), zero(T), zero(T))
        b = threadIdx().x
        @inbounds while b <= nblocks
            acc4 = step_reduce_max4(acc4, _load_partial4(squared_partials, b))
            b += blockDim().x
        end
        r4 = block_reduce(acc4, step_reduce_max4)
        if threadIdx().x == Int32(1)
            @inbounds begin
                visc = _nonneg_sqrt(r4[1])
                dt1 = r4[2] > zero(T) ? _nonneg_sqrt(h / _nonneg_sqrt(r4[2])) : T(Inf)
                maxdisp = _nonneg_sqrt(r4[3])
                acoustic = h / acoustic_denominator(r4[4], visc, c₀, h)
                dt = min(Float64(GPUStepState.controlled_timestep(timestep_controller, CFL * min(dt1, acoustic))), dt_limit)
                if s[I_CLIP_OUTPUT] != 0
                    dt = min(dt, f[F_TCLIP] - f[F_TIME])
                end
                d4 = 4 * maxdisp
                ov = cell_overflow !== nothing ? load_cell_overflow(cell_overflow, T) : zero(T)
                prev_dx = T(f[F_DX])
                if NetDispRebuild && cell_overflow !== nothing
                    dx = prev_dx >= rebuild_limit ? prev_dx : T(2) * ov
                    step_disp = prev_dx >= rebuild_limit ? d4 : max(dx - prev_dx, maxdisp)
                else
                    dx = prev_dx + d4
                    step_disp = d4
                end
                f[F_DT] = dt
                f[F_DISP] = step_disp
                f[F_DX] = dx
                f[F_UMAX] = Float64(visc)
                s[I_PHASE] = PHASE_DT_READY
                skin_exceeded = cell_overflow !== nothing && rebuild_skin > zero(T) && ov >= rebuild_skin
                if dx >= rebuild_limit || skin_exceeded
                    s[I_STOP] = STOP_REBUILD
                else
                    GPUStepState.prepare_stage_samples!(stage_sampler, step)
                end
            end
        end
        return nothing
    end

    acc = SVector{3, T}(zero(T), T(Inf), zero(T))
    b = threadIdx().x
    @inbounds while b <= nblocks
        acc = step_reduce(acc, partial[b])
        b += blockDim().x
    end
    r = block_reduce(pair_signal_accumulator(pair_signal, acc, threadIdx().x, blockDim().x), step_reduce)
    limit = finish_diagnostic(diagnostic_partial, nblocks)
    cleaning_limit = cleaning_timestep(cleaning,nblocks,h,c₀)

    if threadIdx().x == Int32(1)
        @inbounds begin
            visc = r[1]
            dt1  = r[2]
            acoustic = h / acoustic_denominator(reduced_pair_signal(pair_signal,r),visc,c₀,h)
            dt   = min(Float64(GPUStepState.controlled_timestep(timestep_controller, CFL * min(dt1, acoustic))),dt_limit,cleaning_limit)
            if s[I_CLIP_OUTPUT] != 0
                dt = min(dt, f[F_TCLIP] - f[F_TIME])
            end
            d4   = 4 * r[3]
            ov   = cell_overflow !== nothing ? load_cell_overflow(cell_overflow, T) : zero(T)
            prev_dx = T(f[F_DX])
            if NetDispRebuild && cell_overflow !== nothing
                dx = prev_dx >= rebuild_limit ? prev_dx : T(2) * ov
                step_disp = prev_dx >= rebuild_limit ? d4 : max(dx - prev_dx, r[3])
            else
                dx = prev_dx + d4
                step_disp = d4
            end
            f[F_DT]   = dt
            record_diagnostic!(diagnostic_result, limit, step, dt, CFL * dt1, CFL * acoustic, dt1 <= acoustic)
            f[F_DISP] = step_disp
            f[F_DX]   = dx
            f[F_UMAX] = pair_signal !== nothing ? Float64(visc) : 0.0
            s[I_PHASE] = PHASE_DT_READY
            skin_exceeded = cell_overflow !== nothing && rebuild_skin > zero(T) && ov >= rebuild_skin
            if dx >= rebuild_limit || skin_exceeded
                s[I_STOP] = STOP_REBUILD
            else
                GPUStepState.prepare_stage_samples!(stage_sampler, step)
            end
        end
    end
    return nothing
end

# Dedicated 1-block strict-math squared-norm timestep completion kernel for
# `GPUFuseCorrector`. Uses a single 32-thread warp (`SingleWarp = Val(true)`,
# 0 B shared memory, 0 CTA barriers) for up to 256 partial blocks and
# `block_reduce_to_thread1` (128-256 B shared memory, 1 CTA barrier) for larger
# grids, avoiding generic `block_reduce`'s 4 KiB partial-warp fallback buffer
# while keeping interaction kernels at 48 registers.
function finish_squared_kernel!(step::DeviceStep{T}, squared_partials, nblocks::Int32,
                                CFL::T, c₀::T, h::T, stage_sampler, dt_limit::Float64,
                                timestep_controller, ::Val{CommitPrevious},
                                rebuild_limit::T, cell_overflow, rebuild_skin::T,
                                ::Val{NetDispRebuild}, ::Val{SingleWarp}) where {T, CommitPrevious, NetDispRebuild, SingleWarp}
    tid = threadIdx().x
    if CommitPrevious
        tid == Int32(1) && _commit_step!(step)
        SingleWarp ? CUDA.sync_warp() : sync_threads()
    end
    f = step.f
    s = step.i
    @inbounds begin
        s[I_STOP] == STOP_NONE || return nothing
        phase = s[I_PHASE]
        if phase == PHASE_NEED_DT && GPUStepState.output_time_reached(f[F_TIME], f[F_TOUT], s[I_CLIP_OUTPUT] != 0)
            tid == Int32(1) && (s[I_STOP] = STOP_OUTPUT)
            return nothing
        end
        if phase == PHASE_DT_READY
            tid == Int32(1) && GPUStepState.prepare_stage_samples!(stage_sampler, step)
            return nothing
        end
    end

    acc4 = SVector{4, T}(zero(T), zero(T), zero(T), zero(T))
    b = tid
    stride = SingleWarp ? Int32(32) : blockDim().x
    @inbounds while b <= nblocks
        acc4 = step_reduce_max4(acc4, _load_partial4(squared_partials, b))
        b += stride
    end
    r4 = SingleWarp ? GPUReductions.warp_reduce(acc4, step_reduce_max4, tid, Int32(32)) :
                      block_reduce_to_thread1(acc4, step_reduce_max4)
    if tid == Int32(1)
        @inbounds begin
            visc = _nonneg_sqrt(r4[1])
            dt1 = r4[2] > zero(T) ? _nonneg_sqrt(h / _nonneg_sqrt(r4[2])) : T(Inf)
            maxdisp = _nonneg_sqrt(r4[3])
            acoustic = h / acoustic_denominator(r4[4], visc, c₀, h)
            dt = min(Float64(GPUStepState.controlled_timestep(timestep_controller, CFL * min(dt1, acoustic))), dt_limit)
            if s[I_CLIP_OUTPUT] != 0
                dt = min(dt, f[F_TCLIP] - f[F_TIME])
            end
            d4 = 4 * maxdisp
            ov = cell_overflow !== nothing ? load_cell_overflow(cell_overflow, T) : zero(T)
            prev_dx = T(f[F_DX])
            if NetDispRebuild && cell_overflow !== nothing
                dx = prev_dx >= rebuild_limit ? prev_dx : T(2) * ov
                step_disp = prev_dx >= rebuild_limit ? d4 : max(dx - prev_dx, maxdisp)
            else
                dx = prev_dx + d4
                step_disp = d4
            end
            f[F_DT] = dt
            f[F_DISP] = step_disp
            f[F_DX] = dx
            f[F_UMAX] = Float64(visc)
            s[I_PHASE] = PHASE_DT_READY
            skin_exceeded = cell_overflow !== nothing && rebuild_skin > zero(T) && ov >= rebuild_skin
            if dx >= rebuild_limit || skin_exceeded
                s[I_STOP] = STOP_REBUILD
            else
                GPUStepState.prepare_stage_samples!(stage_sampler, step)
            end
        end
    end
    return nothing
end

"""
    launch_finish!(state, red, SimKernel, SimConstants)

Compute the time step of the next step on the device from the reduction in
`red` (see `finish_kernel!`).
With `diagnostics`, retain the selected criterion and its particle ID for
the step being started; a pending step interrupted by a rebuild keeps them.
An optional `stage_sampler` prepares motion coefficients in the same launch,
after an active timestep is ready, including the resumed rebuild path.
`dt_limit` caps the timestep before motion sampling; floating springs supply
their stability limit here. The default `Inf` retains the usual criterion.
With `commit_previous = true`, commit the preceding completed step before
selecting the next timestep. Only use this after all of that step's particle,
body and open-boundary updates have completed, in place of `launch_commit!`.
"""
@noinline function launch_finish!(@nospecialize(state::StepState), @nospecialize(red::ReductionWorkspace), @nospecialize(SimKernel),
                        @nospecialize(SimConstants); @nospecialize(diagnostics = nothing), @nospecialize(stage_sampler = nothing), dt_limit = Inf, @nospecialize(timestep_controller = nothing),
                        commit_previous::Bool = false, @nospecialize(cleaning = nothing), @nospecialize(pair_signal = nothing),
                        rebuild_limit = SimKernel.h, @nospecialize(cell_overflow = nothing), rebuild_skin = zero(typeof(state).parameters[1]),
                        net_disp_rebuild::Bool = false,
                        @nospecialize(squared_partials = nothing), squared_nblocks::Integer = 0)
    T = typeof(state).parameters[1]
    if squared_partials !== nothing
        single_warp = squared_nblocks <= 256
        thr = single_warp ? 32 : REDUCE_THREADS
        @cuda threads=thr blocks=1 finish_squared_kernel!(
            state, squared_partials, Int32(squared_nblocks),
            T(SimConstants.CFL), T(SimConstants.c₀), T(SimKernel.h),
            stage_sampler, Float64(dt_limit), timestep_controller, Val(commit_previous),
            T(rebuild_limit), cell_overflow, T(rebuild_skin),
            Val(net_disp_rebuild), Val(single_warp))
        return nothing
    end
    args = finish_arguments(red, SimKernel, SimConstants;
        diagnostics, stage_sampler, dt_limit, timestep_controller, commit_previous, cleaning, pair_signal,
        rebuild_limit, cell_overflow, rebuild_skin, net_disp_rebuild, squared_partials, squared_nblocks)
    @cuda threads=REDUCE_THREADS blocks=1 finish_kernel!(state, args...)
    return nothing
end

"""
    finish_arguments(red, SimKernel, SimConstants; commit_previous = false, ...) -> Tuple

Arguments of `finish_kernel!` after the step state, shared by `launch_finish!`
and the batch-end completion of `launch_final_step!`.
"""
function finish_arguments(red::ReductionWorkspace{SVector{3, T}}, SimKernel, SimConstants;
                          diagnostics = nothing, stage_sampler = nothing, dt_limit = Inf, timestep_controller = nothing,
                          commit_previous::Bool = false, cleaning = nothing, pair_signal = nothing,
                          rebuild_limit = SimKernel.h, cell_overflow = nothing, rebuild_skin = zero(T),
                          net_disp_rebuild::Bool = false,
                          squared_partials = nothing, squared_nblocks::Integer = 0) where {T}
    diagnostic_partial = diagnostics === nothing ? nothing : diagnostics.reduction.partial
    diagnostic_result = diagnostics === nothing ? nothing : diagnostics.result
    nb = squared_partials === nothing ? Int32(red.nblocks) : Int32(squared_nblocks)
    return (red.partial, nb, T(SimConstants.CFL), T(SimConstants.c₀), T(SimKernel.h),
            diagnostic_partial, diagnostic_result, stage_sampler, Float64(dt_limit), timestep_controller,
            Val(commit_previous), cleaning, pair_signal, T(rebuild_limit), cell_overflow, T(rebuild_skin),
            Val(net_disp_rebuild), squared_partials)
end

# Single thread. Advances the time and the iteration counter after a step ran.
function commit_kernel!(step::DeviceStep)
    return _commit_step!(step)
end

"""
    launch_commit!(state)

Commit the step that was just launched: `TotalTime += dt`, `Iteration += 1`.
"""
function launch_commit!(state::StepState)
    @cuda threads=1 blocks=1 commit_kernel!(state)
    return nothing
end

