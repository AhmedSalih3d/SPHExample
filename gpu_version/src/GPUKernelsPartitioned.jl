# Included in GPUKernels.jl

"""
    launch_interactions!(...; threads, lanes, boundary_forces, pos_cells, radial, scalar_sps,
                         always_inline = true, fastmath = true, fuse_reference_forces = fastmath)

Launch the gather interaction kernel. `Position`, `Density` and
`Velocity` are the arrays of the state being evaluated (the half step arrays
for the second neighbour loop). Pressure and reciprocal densities are computed
on demand from that state, once per target and once per accepted neighbor, unless
`inverse_density` supplies a cache refreshed from exactly that state. The viscosity and diffusion models
receive the densities and reciprocals of this state as arguments, like the
CPU code. Custom models additionally get the same arrays as the NamedTuple
`SimParticles`, so nothing in the kernel can read a stale state. `grid` is a
`CellGrid` or the device vector holding it, `step` the step state (see
`GPUStepState`). `lanes` is the number of warp lanes per particle (`Val`).
With `boundary_forces = Val(false)` the momentum terms are skipped for
particles with `MotionLimiter == 0`. `pos_cells` is the `PosCell` array of
`Position` when the positions are stored in a higher precision than the
working precision (the pair vectors are then formed from it, see
`GPUCellGrid`); `nothing` forms them from `Position` directly.
`radial = Val(true)` opts into scalar Wendland contractions, direct symmetric
viscosity, and linear diffusion weighted by `(inv(Density[i]) + inv(Density[j])) / 2`.
Diffusion is evaluated directly from the target particle's viewpoint. This
changes the reference diffusion operator as well as floating-point rounding.
SPS viscosity retains the original tensor arithmetic and pair ordering.
Unsupported kernel/model combinations use the reference specialization;
the default is `Val(false)`. Standalone unsupported requests warn once per
option with the effective specialization; the driver exposes its full resolved
settings in `SimulationResult.configuration`.
`scalar_sps = Val(true)` separately opts into the rank-one SPS stress
contraction while retaining its pair orientation and closure. It can be
selected without radial continuity/diffusion, and changes rounding.
`preload_types = Val(true)` reuses the already-loaded fluid predicate for
reference `LinearDensityDiffusion`, retaining its pair ordering and formula.
It can change compiler fusion/rounding. Other diffusion models and effective
radial interactions warn and leave this optimization disabled.
`include_gravity = Val(true)` writes total acceleration for startup/rebuild
evaluations carried into a single-neighbor predictor. The default writes only
interaction acceleration; the predictor or corrector then adds gravity.
`always_inline = true` forces helper-function inlining. Independently,
`fastmath = true` enables relaxed floating-point semantics throughout the
interaction kernel and its callees, including custom models. It may change
rounding and NaN/Inf checks, flush Float32 subnormals, and use approximate
arithmetic. Both default to `true` and can be disabled independently. Other kernels,
including mDBC corrections and pressure/reciprocal cache preparation, are not
recompiled with these options.
`fuse_reference_forces = fastmath` combines reference pressure and artificial-viscosity
coefficients before their shared gradient multiplication. It retains the selected
density-diffusion formula and pair ordering, but changes force rounding. The driver
enables it with interaction fast math; `fastmath = false` retains separate reference
forces by default. Existing radial force fusion remains enabled independently.
`target_indices` optionally maps the `target_count` outputs to source indices.
Sources and their cell IDs must share dense cell order; outputs remain in target
order. This permits periodic copies as neighbors without integrating them.
`predictor_output` is an internal stationary-DBC destination bundle. It predicts
each target after the gather-lane reduction, including gravity, density limiting,
and predictor caches. All destinations must be disjoint from gather inputs.
Prediction then inherits this kernel's compiler options, including fast math.
`pair_order` optionally supplies dense original owner indices and cell IDs,
preserving reference pair orientation after sorting periodic sources.
"""
#---------------------------------------------------------------
# Partitioned particle interactions (Fluid in 1:n_fluid, Boundary in n_fluid+1:n)
#---------------------------------------------------------------

@inline function _cp_fused_edge_c(SimKernel, q::T, d::T, inv_d::T, ViVj_over_m0::T,
                                  radial_grad::Bool, radial_factor::T, ∇W, xij, ::Val{EW}) where {T, EW}
    if EW === :kernel
        if radial_grad
            return ViVj_over_m0 * abs(radial_factor) * inv_d
        elseif SPHKernels.has_radial_gradient(SimKernel)
            return ViVj_over_m0 * abs(SPHKernels.radial_gradient_factor(SimKernel, q, d)) * inv_d
        else
            return ViVj_over_m0 * abs(dot(∇W, xij)) * (inv_d * inv_d * inv_d)
        end
    end
    s = max(one(T) - d * SimKernel.H⁻¹, zero(T))
    scale = T(8) * SimKernel.αD_grad
    if EW === :linear2
        return ViVj_over_m0 * scale * (s * s) * inv_d
    elseif EW === :linear25
        return ViVj_over_m0 * scale * (s * s * CUDA.sqrt(s)) * inv_d
    elseif EW === :linear1
        return ViVj_over_m0 * scale * s * inv_d
    elseif EW === :flat2
        return ViVj_over_m0 * (scale * SimKernel.H) * (s * s) * (inv_d * inv_d)
    elseif EW === :flat1
        return ViVj_over_m0 * (scale * SimKernel.H) * s * (inv_d * inv_d)
    end
    if radial_grad
        return ViVj_over_m0 * abs(radial_factor) * inv_d
    elseif SPHKernels.has_radial_gradient(SimKernel)
        return ViVj_over_m0 * abs(SPHKernels.radial_gradient_factor(SimKernel, q, d)) * inv_d
    else
        return ViVj_over_m0 * abs(dot(∇W, xij)) * (inv_d * inv_d * inv_d)
    end
end

@inline function _cp_fused_radial_c_times_d(SimKernel, q::T, d::T, inv_d::T, ViVj_over_m0::T,
                                            radial_grad::Bool, radial_factor::T, ∇W, xij) where {T}
    if radial_grad
        return ViVj_over_m0 * abs(radial_factor)
    elseif SPHKernels.has_radial_gradient(SimKernel)
        return ViVj_over_m0 * abs(SPHKernels.radial_gradient_factor(SimKernel, q, d))
    else
        return ViVj_over_m0 * abs(dot(∇W, xij)) * (inv_d * inv_d)
    end
end

@inline function partitioned_fluid_fluid_pair(
        dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, inner_diffusion, pair_rate,
        i, j, xᵢⱼ, xᵢⱼ², ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, psi_i,
        Density, Velocity, ParticleType, SimParticles, own_lo, own_hi,
        SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
        ::Val{FlagKernel}, ::Val{FlagShift}, ::Val{Radial}, ::Val{ScalarSPS},
        ::Val{FuseReferenceForces}, ::Val{FastMath}, InvDensity, Pressure, ρ₀⁻¹, cleaning, pair_signal,
        vel_rho = nothing, owner_i::Int32 = i, anchor_i::Int32 = Int32(0), pair_order = nothing,
        ::Val{UnitRadialScale} = Val(false), ::Val{UnitMass} = Val(false),
        δvᵢ = nothing, ShiftVelocity = nothing, inv_W_dx = zero(typeof(ρᵢ)),
        grad_ρᵢ = nothing, DensityGradient = nothing,
        cp_apply = nothing, cp_act_i::Bool = false, cp_li = zero(vᵢ),
        has_wall_as::Bool = false, g_wl_as = zero(vᵢ), g_fl_dot_gw = zero(ρᵢ), a_fl_dot_gw = zero(ρᵢ),
        interaction_mass = nothing, cp_dvi = zero(vᵢ), cp_mi = SimConstants.m₀, dm_dt = zero(ρᵢ),
        inv_m₀ = inv(SimConstants.m₀), inv_cp_mi = inv(cp_mi), ale_ap_i = one(ρᵢ), ale_am_i = one(ρᵢ),
        cp_p_bulk_i = zero(ρᵢ)) where {FlagKernel, FlagShift, Radial, ScalarSPS, FuseReferenceForces, FastMath, UnitRadialScale, UnitMass}
    T = typeof(ρᵢ)
    (; m₀, dx, c₀, ρ₀, BackgroundPressure) = SimConstants
    (; h⁻¹) = SimKernel
    if cp_apply !== nothing && FastMath && T === Float32
        inv_d_cp = xᵢⱼ² > zero(T) ? CUDA.rsqrt(xᵢⱼ²) : zero(T)
        dᵢⱼ = xᵢⱼ² * inv_d_cp
    else
        inv_d_cp = zero(T)
        dᵢⱼ = CUDA.sqrt(xᵢⱼ²)
    end
    q   = dᵢⱼ * h⁻¹
    radial_grad = (Radial || (FuseReferenceForces && !(SimViscosity isa ZeroViscosity))) &&
        SPHKernels.has_radial_gradient(SimKernel)
    laminar_radial = radial_grad && SimViscosity isa LaminarLike
    defer_grad = radial_grad && !FlagKernel && FlagShift === false && !(∇C isa _FreeSurfaceShiftAcc) && cleaning === nothing &&
        SimViscosity isa Union{ZeroViscosity, ArtificialViscosityLike, LaminarLike} &&
        SimDensityDiffusion isa Union{ZeroDensityDiffusion, ZeroGravityLinearDensityDiffusion, LinearDensityDiffusion, AbstractFourtakasDiffusion, AbstractComplexDiffusion, AntuonoDensityDiffusion}
    if radial_grad
        if FlagKernel
            kernel_value, radial_factor = SPHKernels.kernel_value_and_radial_factor(SimKernel, q, dᵢⱼ)
        elseif UnitRadialScale && SimKernel isa SPHKernelInstance{<:WendlandC2}
            qₘ₂ = q - T(2)
            radial_factor = qₘ₂ * qₘ₂ * qₘ₂
        else
            radial_factor = SPHKernels.radial_gradient_factor(SimKernel, q, dᵢⱼ)
        end
        ∇ᵢWᵢⱼ = defer_grad ? zero(xᵢⱼ) : radial_factor * xᵢⱼ
    elseif FlagKernel
        kernel_value, ∇ᵢWᵢⱼ = SPHKernels.kernel_value_and_gradient(SimKernel, q, xᵢⱼ, dᵢⱼ)
    else
        ∇ᵢWᵢⱼ = ∇Wᵢⱼ(SimKernel, q, xᵢⱼ, dᵢⱼ)
    end

    @inbounds begin
        vⱼ, ρⱼ, Pⱼ = load_neighbor_vel_rho_p(vel_rho, Velocity, Density, Pressure, j,
            Fluid, c₀, ρ₀, nothing, ρ₀⁻¹, BackgroundPressure)
        ρⱼ⁻¹ = interaction_inverse_density(InvDensity, j, ρⱼ)
        has_pack3d = cp_apply !== nothing && cp_apply.pack3d !== nothing
        pack3d_j = has_pack3d ? cp_apply.pack3d[j] : zero(SVector{8, Float32})
        mass_eff = if UnitMass
            one(T)
        elseif has_pack3d
            abs(T(pack3d_j[8]))
        elseif cp_apply !== nothing && cp_apply.pmass !== nothing
            cp_apply.pmass[j]
        else
            interaction_particle_mass(interaction_mass, j, m₀)
        end
        volume_j = mass_eff * ρⱼ⁻¹
    end
    vᵢⱼ = vᵢ - vⱼ
    need_v_dot_x = (pair_signal !== nothing) || radial_grad || (SimViscosity isa ArtificialViscosityLike) ||
        (SPHViscosityModels.riemann_eta(SimViscosity) > 0)
    v_dot_x = need_v_dot_x ? dot(vᵢⱼ, xᵢⱼ) : zero(T)
    need_inv_d2 = (pair_signal !== nothing) || !(SimDensityDiffusion isa ZeroDensityDiffusion) || !(SimViscosity isa ZeroViscosity)
    inverse_distance = need_inv_d2 ? one(T) / (xᵢⱼ² + SimKernel.η²) : zero(T)
    if pair_signal !== nothing
        pair_rate = max(pair_rate, v_dot_x * inverse_distance)
    end
    density_symmetric_term = radial_grad ? radial_factor * v_dot_x : dot(vᵢⱼ, ∇ᵢWᵢⱼ)
    if cleaning !== nothing
        divergence_sum += volume_j * density_symmetric_term
        acc += cleaning_acceleration(cleaning, psi_i, j, Fluid, volume_j, ∇ᵢWᵢⱼ)
    end
    dρdt += ρᵢ * volume_j * density_symmetric_term
    if ShiftVelocity !== nothing && shifting_ale(Val(FlagShift)) && δvᵢ !== nothing
        δvⱼ = @inbounds ShiftVelocity[j]
        # Sun et al. (2019) Eq. 14–15 consistent ALE shifting transport fluxes.
        dρdt += (ρᵢ * dot(δvᵢ - δvⱼ, ∇ᵢWᵢⱼ) + dot(ρⱼ * δvⱼ + ρᵢ * δvᵢ, ∇ᵢWᵢⱼ)) * volume_j
        acc -= (mass_eff * ρᵢ⁻¹) * dot(δvⱼ, ∇ᵢWᵢⱼ) * vᵢⱼ
        if cleaning !== nothing
            psi_j = cleaning_psi(cleaning, j, Fluid, T)
            divergence_sum += ((psi_i * dot(δvᵢ - δvⱼ, ∇ᵢWᵢⱼ) + dot(psi_j * δvⱼ + psi_i * δvᵢ, ∇ᵢWᵢⱼ)) * volume_j) * inv(c₀ * c₀)
        end
    end

    same_cell = pair_order === nothing ? ((j >= own_lo) & (j <= own_hi)) : (anchor_i == @inbounds(pair_order.cells[j]))
    owner_j = pair_order === nothing ? j : @inbounds(pair_order.owners[j])
    i_first = pair_order === nothing ? xor(i > j, same_cell) : (same_cell ? (owner_i < owner_j) : (owner_i > owner_j))
    sgn  = i_first ? one(T) : -one(T)
    ia   = i_first ? i : j
    ja   = i_first ? j : i
    ρa   = i_first ? ρᵢ : ρⱼ
    ρb   = i_first ? ρⱼ : ρᵢ
    ρa⁻¹ = i_first ? ρᵢ⁻¹ : ρⱼ⁻¹
    ρb⁻¹ = i_first ? ρⱼ⁻¹ : ρᵢ⁻¹
    has_var_mass_j = !UnitMass && (interaction_mass !== nothing || (cp_apply !== nothing && cp_apply.pmass !== nothing))
    dd_mass_scale = has_var_mass_j ? (mass_eff * inv_m₀) : one(T)
    if SimDensityDiffusion isa AbstractFourtakasDiffusion
        if radial_grad
            inner_diffusion += dd_mass_scale * SPHDensityDiffusionModels.fourtakas_diffusion(
                SimDensityDiffusion, SimKernel, SimConstants, xᵢⱼ[end], radial_factor, xᵢⱼ², ρᵢ, ρⱼ, ρⱼ⁻¹, Val(FastMath), inverse_distance)
        else
            inner_diffusion += dd_mass_scale * SPHDensityDiffusionModels.fourtakas_diffusion(
                SimDensityDiffusion, SimKernel, SimConstants, xᵢⱼ, ∇ᵢWᵢⱼ, xᵢⱼ², ρᵢ, ρⱼ, ρⱼ⁻¹, Val(FastMath), inverse_distance)
        end
    elseif Radial
        # Both endpoints are statically Fluid; bypass ParticleType reads.
        D1, _ = SPHDensityDiffusionModels.radial_density_diffusion(SimDensityDiffusion,
            SimKernel, SimConstants, xᵢⱼ, xᵢⱼ², ρᵢ, ρⱼ, ρᵢ⁻¹, ρⱼ⁻¹,
            i, j, true, radial_factor, inverse_distance, Val(UnitMass))
        dρdt += dd_mass_scale * D1
    elseif SimDensityDiffusion isa Union{ZeroDensityDiffusion, ZeroGravityLinearDensityDiffusion, LinearDensityDiffusion}
        if radial_grad && !(SimDensityDiffusion isa ZeroDensityDiffusion)
            dρdt += dd_mass_scale * SPHDensityDiffusionModels.reference_radial_density_diffusion(
                SimDensityDiffusion, SimKernel, SimConstants, xᵢⱼ, xᵢⱼ², ρᵢ, ρⱼ, ρb⁻¹,
                radial_factor, inverse_distance, true, Val(UnitMass))
        elseif !(SimDensityDiffusion isa ZeroDensityDiffusion)
            D1, _ = compute_density_diffusion(SimDensityDiffusion, SimKernel, SimConstants,
                SimParticles, xᵢⱼ, ∇ᵢWᵢⱼ, xᵢⱼ², ρᵢ, ρⱼ, ρᵢ⁻¹, ρb⁻¹, ia, ja, true, inverse_distance)
            dρdt += dd_mass_scale * D1
        end
    elseif SimDensityDiffusion isa AbstractComplexDiffusion
        if radial_grad
            D1, D2 = SPHDensityDiffusionModels.reference_radial_complex_diffusion(
                SimDensityDiffusion, SimKernel, SimConstants, sgn * xᵢⱼ[end], xᵢⱼ²,
                ρa, ρb, ρb⁻¹, radial_factor, inverse_distance, true)
            dρdt += dd_mass_scale * (i_first ? D1 : D2)
        else
            D1, D2 = compute_density_diffusion(SimDensityDiffusion, SimKernel, SimConstants,
                SimParticles, xᵢⱼ, ∇ᵢWᵢⱼ, xᵢⱼ², ρa, ρb, ρa⁻¹, ρb⁻¹, ia, ja, true, sgn * xᵢⱼ[end], inverse_distance)
            dρdt += dd_mass_scale * (i_first ? D1 : D2)
        end
    elseif SimDensityDiffusion isa AntuonoDensityDiffusion
        grad_ρⱼ = DensityGradient !== nothing ? @inbounds(DensityGradient[j]) : zero(xᵢⱼ)
        g_i = grad_ρᵢ !== nothing ? grad_ρᵢ : zero(xᵢⱼ)
        if radial_grad
            dρdt += dd_mass_scale * SPHDensityDiffusionModels.antuono_radial_density_diffusion(
                SimDensityDiffusion, SimKernel, SimConstants, xᵢⱼ, xᵢⱼ²,
                ρᵢ, ρⱼ, ρⱼ⁻¹, g_i, grad_ρⱼ, radial_factor, inverse_distance, Val(UnitMass))
        else
            dρdt += dd_mass_scale * SPHDensityDiffusionModels.antuono_density_diffusion(
                SimDensityDiffusion, SimKernel, SimConstants, xᵢⱼ, ∇ᵢWᵢⱼ, xᵢⱼ²,
                ρᵢ, ρⱼ, ρⱼ⁻¹, g_i, grad_ρⱼ, inverse_distance, Val(UnitMass))
        end
    else
        D1, D2 = compute_density_diffusion(SimDensityDiffusion, SimKernel, SimConstants,
            SimParticles, sgn * xᵢⱼ, sgn * ∇ᵢWᵢⱼ, xᵢⱼ², ρa, ρb, ρa⁻¹, ρb⁻¹, ia, ja, ParticleType, inverse_distance)
        dρdt += dd_mass_scale * (i_first ? D1 : D2)
    end

    if (Radial || FuseReferenceForces) && SimViscosity isa ArtificialViscosityLike
        visc = SPHViscosityModels.radial_viscosity(SimViscosity, SimKernel, SimConstants,
            v_dot_x, ρᵢ, ρⱼ, inverse_distance, Val(UnitMass))
    elseif laminar_radial
        visc = SPHViscosityModels.radial_viscosity(SimViscosity, SimKernel, SimConstants,
            xᵢⱼ², vᵢⱼ, radial_factor, ρᵢ, ρⱼ, inverse_distance, Val(UnitMass))
    elseif ScalarSPS
        v1 = SPHViscosityModels.scalar_sps_viscosity(SimViscosity, SimKernel, SimConstants,
            sgn * xᵢⱼ, sgn * vᵢⱼ, sgn * ∇ᵢWᵢⱼ, xᵢⱼ², ρa, ρb, ρa⁻¹, ρb⁻¹, inverse_distance)
        visc = sgn * v1
    elseif Radial && !(SimViscosity isa LaminarSPSLike)
        visc = SPHViscosityModels.radial_viscosity(SimViscosity, SimKernel, SimConstants,
            xᵢⱼ, vᵢⱼ, ∇ᵢWᵢⱼ, ρᵢ, ρⱼ, inverse_distance)
    elseif SimViscosity isa Union{ZeroViscosity, ArtificialViscosityLike, LaminarLike}
        visc, _ = compute_viscosity(SimViscosity, SimKernel, SimConstants, SimParticles,
            xᵢⱼ, vᵢⱼ, ∇ᵢWᵢⱼ, xᵢⱼ², ρa, ρb, ρa⁻¹, ρb⁻¹, ia, ja, inverse_distance)
    else
        v1, _ = compute_viscosity(SimViscosity, SimKernel, SimConstants, SimParticles,
            sgn * xᵢⱼ, sgn * vᵢⱼ, sgn * ∇ᵢWᵢⱼ, xᵢⱼ², ρa, ρb, ρa⁻¹, ρb⁻¹, ia, ja, inverse_distance)
        visc = sgn * v1
    end

    has_var_mass_j && (visc *= dd_mass_scale)
    neg_p_scale = -(mass_eff * ρᵢ⁻¹)
    f_ab = InvDensity === nothing ? tensile_correction(SimKernel, Pᵢ, ρᵢ, Pⱼ, ρⱼ, q, dx * h⁻¹) :
        tensile_correction(SimKernel, Pᵢ, ρᵢ, Pⱼ, ρⱼ, q, dx * h⁻¹, ρᵢ⁻¹, ρⱼ⁻¹)
    ∇C, pressure_sum = _pressure_pair(∇C, Val(FlagShift), true, Pᵢ, Pⱼ, volume_j, ∇ᵢWᵢⱼ)
    direct_sum = ((cp_apply === nothing || cp_apply.p_bulk === nothing) ? pressure_sum :
        pressure_sum + (cp_p_bulk_i + (has_pack3d ? T(pack3d_j[4]) : (@inbounds cp_apply.p_bulk[j])))) +
        SPHViscosityModels.riemann_shock_pressure(SimViscosity, v_dot_x, dᵢⱼ, ρᵢ, ρⱼ, c₀)
    neg_p_term = direct_sum * (neg_p_scale * ρⱼ⁻¹) - mass_eff * f_ab
    if (Radial || FuseReferenceForces) && SimViscosity isa ArtificialViscosityLike
        if defer_grad
            acc += ((neg_p_term + visc) * radial_factor) * xᵢⱼ
        else
            acc += (neg_p_term + visc) * ∇ᵢWᵢⱼ
        end
    elseif defer_grad
        acc += (neg_p_term * radial_factor) * xᵢⱼ + visc
    else
        acc += neg_p_term * ∇ᵢWᵢⱼ + visc
    end

    if cp_apply !== nothing && xᵢⱼ² > zero(T)
        act_j = if cp_apply.all_active isa Val{true}
            true
        elseif has_pack3d
            T(pack3d_j[8]) > zero(T)
        else
            @inbounds cp_apply.active[j] != UInt8(0)
        end
        do_cp = cp_act_i && act_j
        has_ls = !has_pack3d && cp_apply.lam_shift !== nothing
        ls_j = has_ls ? (@inbounds cp_apply.lam_shift[j]) : zero(SVector{4, Float32})
        if do_cp || (cp_apply.use_reg isa Val{true} && xᵢⱼ² < cp_apply.r0_sq)
            inv_d = (FastMath && T === Float32) ? inv_d_cp : inv(dᵢⱼ)
            df_over_d = zero(T)
            if do_cp
                ViVj_m0 = (mass_eff * ρⱼ⁻¹) * ρᵢ⁻¹
                rf_cp = radial_grad ? radial_factor : zero(T)
                lj = if has_pack3d
                    SVector{3, T}(T(pack3d_j[1]), T(pack3d_j[2]), T(pack3d_j[3]))
                elseif has_ls
                    SVector{2, T}(T(ls_j[1]), T(ls_j[2]))
                else
                    @inbounds cp_apply.lam[j]
                end
                if cp_apply.edge_weight isa Val{:kernel} && radial_grad
                    w_lim = ViVj_m0 * abs(rf_cp)
                    s_cp = inv_d * dot(cp_li - lj, xᵢⱼ)
                    if cp_apply.beta_finite isa Val{true}
                        p_mag = abs(Pᵢ + Pⱼ)
                        lim_s = cp_apply.beta * (cp_apply.two_p_shift_lim === nothing ? p_mag : (p_mag + cp_apply.two_p_shift_lim))
                        s_cp = clamp(s_cp, -lim_s, lim_s)
                    end
                    if cp_apply.two_p_shift_pot !== nothing
                        s_cp += cp_apply.two_p_shift_pot
                    end
                    df_over_d = w_lim * s_cp
                elseif cp_apply.edge_weight isa Val{:linear2} && radial_grad
                    s_ew = max(one(T) - dᵢⱼ * SimKernel.H⁻¹, zero(T))
                    s_cp = ((T(8) * SimKernel.αD_grad) * (s_ew * s_ew) * inv_d) * dot(cp_li - lj, xᵢⱼ)
                    if cp_apply.beta_finite isa Val{true}
                        p_mag = abs(Pᵢ + Pⱼ)
                        lim_s = cp_apply.beta * (cp_apply.two_p_shift_lim === nothing ? p_mag : (p_mag + cp_apply.two_p_shift_lim)) * abs(rf_cp)
                        s_cp = clamp(s_cp, -lim_s, lim_s)
                    end
                    if cp_apply.two_p_shift_pot !== nothing
                        s_cp += cp_apply.two_p_shift_pot * abs(rf_cp)
                    end
                    df_over_d = ViVj_m0 * s_cp
                else
                    cij_a = _cp_fused_edge_c(SimKernel, q, dᵢⱼ, inv_d, ViVj_m0, radial_grad, rf_cp, ∇ᵢWᵢⱼ, xᵢⱼ, cp_apply.edge_weight)
                    df_over_d = cij_a * dot(cp_li - lj, xᵢⱼ)
                    if cp_apply.beta_finite isa Val{true}
                        w_lim = cp_apply.edge_weight isa Val{:kernel} ? (cij_a * dᵢⱼ) :
                            _cp_fused_radial_c_times_d(SimKernel, q, dᵢⱼ, inv_d, ViVj_m0, radial_grad, rf_cp, ∇ᵢWᵢⱼ, xᵢⱼ)
                        p_mag = abs(Pᵢ + Pⱼ)
                        lim_over_d = cp_apply.beta * (cp_apply.two_p_shift_lim === nothing ? p_mag : (p_mag + cp_apply.two_p_shift_lim)) * w_lim
                        df_over_d = clamp(df_over_d, -lim_over_d, lim_over_d)
                    end
                    if cp_apply.two_p_shift_pot !== nothing
                        w_pot = cp_apply.edge_weight isa Val{:kernel} ? (cij_a * dᵢⱼ) :
                            _cp_fused_radial_c_times_d(SimKernel, q, dᵢⱼ, inv_d, ViVj_m0, radial_grad, rf_cp, ∇ᵢWᵢⱼ, xᵢⱼ)
                        df_over_d += cp_apply.two_p_shift_pot * w_pot
                    end
                end
                if cp_apply.use_vfilt isa Val{true}
                    u_hp = dᵢⱼ * cp_apply.r_hp_inv
                    if u_hp < one(T)
                        w_hp = one(T) - u_hp
                        x_dot_g = radial_grad ? (radial_factor * xᵢⱼ²) : dot(xᵢⱼ, ∇ᵢWᵢⱼ)
                        vf_scale = cp_apply.pmass === nothing ? cp_apply.vfilt_coeff : (cp_apply.vfilt_coeff * dd_mass_scale)
                        c_hp = ((vf_scale * x_dot_g * inverse_distance) * inv(ρᵢ + ρⱼ)) * (w_hp * w_hp)
                        Gi = @inbounds cp_apply.vel_grad[i]
                        Gj = @inbounds cp_apply.vel_grad[j]
                        eij = vᵢⱼ - T(0.5) * (Gi * xᵢⱼ + Gj * xᵢⱼ)
                        acc += c_hp * eij
                    end
                end
            end
            if cp_apply.use_reg isa Val{true} && xᵢⱼ² < cp_apply.r0_sq
                xi_r = one(T) - dᵢⱼ * cp_apply.r0_inv
                f_mag_a = cp_apply.k_el * (xi_r * xi_r)
                if cp_apply.k_damp !== nothing
                    vn = (need_v_dot_x ? v_dot_x : dot(vᵢⱼ, xᵢⱼ)) * inv_d
                    if vn < zero(T)
                        f_mag_a -= cp_apply.k_damp * xi_r * vn
                    end
                end
                if cp_apply.pmass !== nothing
                    f_mag_a *= (m₀ / cp_mi)
                end
                df_over_d += f_mag_a * inv_d
            end
            acc += df_over_d * xᵢⱼ
        end
        if !(cp_apply.use_ale isa Val{:none})
            dvj = if has_pack3d
                SVector{3, T}(T(pack3d_j[5]), T(pack3d_j[6]), T(pack3d_j[7]))
            elseif has_ls
                SVector{2, T}(T(ls_j[3]), T(ls_j[4]))
            else
                @inbounds cp_apply.shift_vel[j]
            end
            g_ale = radial_grad ? (radial_factor * xᵢⱼ) : ∇ᵢWᵢⱼ
            Vi_ale = cp_mi * ρᵢ⁻¹
            Vj_ale = volume_j
            if cp_apply.use_ale isa Val{:conservative_ale}
                q_raw = T(0.5) * (ρᵢ + ρⱼ) * (Vi_ale * Vj_ale) * dot(cp_dvi + dvj, g_ale)
                q_ij = _ale_limit_mass_flux_fast(q_raw, ale_ap_i, ale_am_i, dd_mass_scale)
                dm_dt += q_ij
                acc -= (T(0.5) * q_ij * inv_cp_mi) * vᵢⱼ
                # The density gains the same limited mass flux (added once after the loop as
                # dm_dt * (ρᵢ / cp_mi)), so V = m/ρ changes only through div(δv).
                dρdt += Vj_ale * (ρᵢ * dot(cp_dvi - dvj, g_ale))
            else
                acc += ((Vi_ale * Vj_ale) * inv_cp_mi) * (ρᵢ * vᵢ * dot(cp_dvi, g_ale) + ρⱼ * vⱼ * dot(dvj, g_ale))
                dρdt += Vj_ale * (ρᵢ * dot(cp_dvi - dvj, g_ale) + dot(ρᵢ * cp_dvi + ρⱼ * dvj, g_ale))
            end
        end
    end

    if has_wall_as
        gf_dot_gw = defer_grad ? ((volume_j * radial_factor) * dot(xᵢⱼ, g_wl_as)) : (volume_j * dot(∇ᵢWᵢⱼ, g_wl_as))
        g_fl_dot_gw += gf_dot_gw
        a_fl_dot_gw += (-(pressure_sum * ρᵢ⁻¹)) * gf_dot_gw
    end

    if FlagKernel
        Wsum  += kernel_value
        ∇Wsum += ∇ᵢWᵢⱼ
    end
    if is_concentration_shifting(Val(FlagShift)) || (∇C isa _FreeSurfaceShiftAcc)
        w_rep = one(T)
        if is_consistent_shifting(Val(FlagShift)) && shifting_repulsion(FlagShift) > 0.0
            w_shift = FlagKernel ? kernel_value : Wᵢⱼ(SimKernel, q)
            wr = w_shift * inv_W_dx
            wr2 = wr * wr
            w_rep = one(T) + T(shifting_repulsion(FlagShift)) * (wr2 * wr2)
        end
        ∇C = radial_grad ?
            _accum_shift_grad_radial(∇C, xᵢⱼ, radial_factor, volume_j, w_rep) :
            _accum_shift_grad(∇C, xᵢⱼ, ∇ᵢWᵢⱼ, volume_j, w_rep)
    elseif FlagShift === true
        ∇C += (m₀ * ρᵢ⁻¹) * ∇ᵢWᵢⱼ
        ∇r += volume_j * dot(-xᵢⱼ, ∇ᵢWᵢⱼ)
    end
    return dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, inner_diffusion, pair_rate, g_fl_dot_gw, a_fl_dot_gw, dm_dt
end

@inline function partitioned_general_pair(
        dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate,
        i, j, typeᵢ, wallᵢ, MLᵢ, slotᵢ, forces, typeⱼ, wallⱼ, slotⱼ, xᵢⱼ, xᵢⱼ²,
        ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, viscous_vᵢ, psi_i, c, CellID, own_lo, own_hi, same_partition::Bool,
        Density, Velocity, ParticleType, SimParticles,
        SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
        ::Val{FlagKernel}, ::Val{FlagShift}, ::Val{Radial}, ::Val{ScalarSPS},
        ::Val{FuseReferenceForces}, boundary_data, offsets, InvDensity, Pressure,
        interaction_mass, ρ₀⁻¹, cleaning, pair_signal, vel_rho = nothing,
        owner_i::Int32 = i, anchor_i::Int32 = Int32(0), pair_order = nothing,
        boundary_visc_factor = SimViscosity isa ArtificialViscosityLike ? typeof(ρᵢ)(SimViscosity.boundary_factor) : one(typeof(ρᵢ)),
        ::Val{StationaryFixedJ} = Val(false),
        ::Val{UnitRadialScale} = Val(false),
        ::Val{UnitMass} = Val(false),
        δvᵢ = nothing,
        inv_W_dx = zero(typeof(ρᵢ)),
        cp_apply = nothing, cp_act_i::Bool = false, cp_li = zero(vᵢ),
        use_salih_as::Bool = false, g_wl_as = zero(vᵢ), a_wl_p_as = zero(vᵢ),
        cp_dvi = zero(vᵢ), cp_mi = SimConstants.m₀) where {FlagKernel, FlagShift, Radial, ScalarSPS, FuseReferenceForces, StationaryFixedJ, UnitRadialScale, UnitMass}
    T = typeof(ρᵢ)
    (; m₀, dx, c₀, ρ₀, BackgroundPressure) = SimConstants
    (; h⁻¹) = SimKernel
    dᵢⱼ = CUDA.sqrt(xᵢⱼ²)
    q   = dᵢⱼ * h⁻¹
    radial_grad = (Radial || (FuseReferenceForces && !(SimViscosity isa ZeroViscosity))) &&
        SPHKernels.has_radial_gradient(SimKernel)
    laminar_radial = radial_grad && SimViscosity isa LaminarLike
    defer_grad = radial_grad && !FlagKernel && FlagShift === false && !(∇C isa _FreeSurfaceShiftAcc) && cleaning === nothing &&
        SimViscosity isa Union{ZeroViscosity, ArtificialViscosityLike, LaminarLike} &&
        SimDensityDiffusion isa Union{ZeroDensityDiffusion, ZeroGravityLinearDensityDiffusion, LinearDensityDiffusion, AbstractFourtakasDiffusion, AbstractComplexDiffusion}
    if radial_grad
        if FlagKernel
            kernel_value, radial_factor = SPHKernels.kernel_value_and_radial_factor(SimKernel, q, dᵢⱼ)
        elseif UnitRadialScale && SimKernel isa SPHKernelInstance{<:WendlandC2}
            qₘ₂ = q - T(2)
            radial_factor = qₘ₂ * qₘ₂ * qₘ₂
        else
            radial_factor = SPHKernels.radial_gradient_factor(SimKernel, q, dᵢⱼ)
        end
        ∇ᵢWᵢⱼ = defer_grad ? zero(xᵢⱼ) : radial_factor * xᵢⱼ
    elseif FlagKernel
        kernel_value, ∇ᵢWᵢⱼ = SPHKernels.kernel_value_and_gradient(SimKernel, q, xᵢⱼ, dᵢⱼ)
    else
        ∇ᵢWᵢⱼ = ∇Wᵢⱼ(SimKernel, q, xᵢⱼ, dᵢⱼ)
    end

    Pⱼ_packed = zero(T)
    @inbounds begin
        if StationaryFixedJ && boundary_data === nothing
            if vel_rho isa AbstractVector{VelRhoP{2, Float32}}
                vrⱼ = load_vel_rho(vel_rho, j)
                ρⱼ, Pⱼ_packed = vrⱼ.rho, vrⱼ.p
            else
                ρⱼ = Density[j]
            end
            vⱼ = zero(vᵢ)
        elseif vel_rho isa AbstractVector{VelRhoP{2, Float32}} && (boundary_data === nothing || typeⱼ == Fluid || salih_anti_stick_enabled(boundary_data))
            vrⱼ = load_vel_rho(vel_rho, j)
            vⱼ, ρⱼ, Pⱼ_packed = vrⱼ.vel, vrⱼ.rho, vrⱼ.p
        elseif vel_rho !== nothing && (boundary_data === nothing || typeⱼ == Fluid || salih_anti_stick_enabled(boundary_data))
            vⱼ, ρⱼ = load_neighbor_vel_rho(vel_rho, Velocity, Density, j)
        else
            ρⱼ = Density[j]
            vⱼ = boundary_velocity(boundary_data, Velocity, ParticleType, j, slotⱼ)
        end
        mass_j = UnitMass ? one(T) : interaction_particle_mass(interaction_mass, j, m₀)
        ρⱼ⁻¹   = interaction_inverse_density(InvDensity, j, ρⱼ)
        volume_j = mass_j * ρⱼ⁻¹
    end
    vᵢⱼ = (StationaryFixedJ && boundary_data === nothing) ? vᵢ : (vᵢ - vⱼ)
    need_v_dot_x = (pair_signal !== nothing) || radial_grad ||
        ((boundary_data === nothing || salih_anti_stick_enabled(boundary_data)) && SimViscosity isa ArtificialViscosityLike) ||
        (SPHViscosityModels.riemann_eta(SimViscosity) > 0)
    v_dot_x = need_v_dot_x ? dot(vᵢⱼ, xᵢⱼ) : zero(T)
    need_inv_d2 = (pair_signal !== nothing) ||
        !(SimDensityDiffusion isa Union{ZeroDensityDiffusion, LinearDensityDiffusion, AbstractComplexDiffusion, AbstractFourtakasDiffusion, AntuonoDensityDiffusion}) ||
        !(SimViscosity isa ZeroViscosity)
    inverse_distance = need_inv_d2 ? one(T) / (xᵢⱼ² + SimKernel.η²) : zero(T)
    if pair_signal !== nothing
        pair_rate = max(pair_rate, v_dot_x * inverse_distance)
    end
    density_symmetric_term = radial_grad ? radial_factor * v_dot_x : dot(vᵢⱼ, ∇ᵢWᵢⱼ)
    if cleaning !== nothing && typeᵢ == Fluid
        divergence_sum += volume_j * density_symmetric_term
        acc += cleaning_acceleration(cleaning, psi_i, j, typeⱼ, volume_j, ∇ᵢWᵢⱼ)
    end
    wall_pair = wallᵢ && wallⱼ
    if !wall_pair
        dρdt += ρᵢ * volume_j * density_symmetric_term
    end
    if δvᵢ !== nothing && shifting_ale(Val(FlagShift)) && typeᵢ == Fluid
        # Wall neighbor j has δvⱼ = 0, so Eq. 14 reduces to 2 ρᵢ (δvᵢ · ∇Wᵢⱼ) Vⱼ and Eq. 15 vanishes.
        dρdt += (T(2) * ρᵢ * dot(δvᵢ, ∇ᵢWᵢⱼ)) * volume_j
        if cleaning !== nothing
            divergence_sum += ((T(2) * psi_i * dot(δvᵢ, ∇ᵢWᵢⱼ)) * volume_j) * inv(c₀ * c₀)
        end
    end

    # Fluid-Wall and Wall-Wall pairs never contribute to Linear/Complex/Fourtakas/Antuono
    # density diffusion; only models that act across boundaries need `i_first`.
    need_order = !(SimDensityDiffusion isa Union{ZeroDensityDiffusion, LinearDensityDiffusion, AbstractComplexDiffusion, AbstractFourtakasDiffusion, AntuonoDensityDiffusion}) ||
                 !(SimViscosity isa Union{ZeroViscosity, ArtificialViscosityLike, LaminarLike})
    i_first = if need_order
        if pair_order !== nothing
            same_cell = anchor_i == @inbounds(pair_order.cells[j])
            owner_j = @inbounds pair_order.owners[j]
            same_cell ? (owner_i < owner_j) : (owner_i > owner_j)
        elseif same_partition
            same_cell = (j >= own_lo) & (j <= own_hi)
            xor(i > j, same_cell)
        else
            cⱼ = @inbounds CellID[j]
            c == cⱼ ? (typeᵢ == Fluid) : (c > cⱼ)
        end
    else
        true
    end
    sgn  = i_first ? one(T) : -one(T)
    ia   = i_first ? i : j
    ja   = i_first ? j : i
    ρa   = i_first ? ρᵢ : ρⱼ
    ρb   = i_first ? ρⱼ : ρᵢ
    ρa⁻¹ = i_first ? ρᵢ⁻¹ : ρⱼ⁻¹
    ρb⁻¹ = i_first ? ρⱼ⁻¹ : ρᵢ⁻¹
    dd_mass_scale = (UnitMass || interaction_mass === nothing) ? one(T) : (mass_j / m₀)
    if SimDensityDiffusion isa AbstractFourtakasDiffusion
        diffusion_blocked |= !SimDensityDiffusion.full && wallⱼ
    elseif SimDensityDiffusion isa Union{ZeroDensityDiffusion, LinearDensityDiffusion, AbstractComplexDiffusion, AntuonoDensityDiffusion}
        # Zero for every pair where at least one particle is non-Fluid.
    elseif Radial
        D1, _ = SPHDensityDiffusionModels.radial_density_diffusion(SimDensityDiffusion,
            SimKernel, SimConstants, xᵢⱼ, xᵢⱼ², ρᵢ, ρⱼ, ρᵢ⁻¹, ρⱼ⁻¹,
            i, j, ParticleType, radial_factor, inverse_distance, Val(UnitMass))
        dρdt += dd_mass_scale * D1
    elseif SimDensityDiffusion isa ZeroGravityLinearDensityDiffusion
        if radial_grad
            dρdt += dd_mass_scale * SPHDensityDiffusionModels.reference_radial_density_diffusion(
                SimDensityDiffusion, SimKernel, SimConstants, xᵢⱼ, xᵢⱼ², ρᵢ, ρⱼ, ρb⁻¹,
                radial_factor, inverse_distance, true, Val(UnitMass))
        else
            D1, _ = compute_density_diffusion(SimDensityDiffusion, SimKernel, SimConstants,
                SimParticles, xᵢⱼ, ∇ᵢWᵢⱼ, xᵢⱼ², ρᵢ, ρⱼ, ρᵢ⁻¹, ρb⁻¹, ia, ja, ParticleType, inverse_distance)
            dρdt += D1
        end
    else
        D1, D2 = compute_density_diffusion(SimDensityDiffusion, SimKernel, SimConstants,
            SimParticles, sgn * xᵢⱼ, sgn * ∇ᵢWᵢⱼ, xᵢⱼ², ρa, ρb, ρa⁻¹, ρb⁻¹, ia, ja, ParticleType, inverse_distance)
        dρdt += i_first ? D1 : D2
    end

    if forces
        if offsets !== nothing
            if typeᵢ == Fluid && slotⱼ != Int32(0)
                contact = normal_contact_rate(boundary_data, @inbounds(offsets[slotⱼ]), xᵢⱼ, vᵢⱼ, dx, c₀)
                weight = FlagKernel ? kernel_value : SPHKernels.Wᵢⱼ(SimKernel, q)
                acc += (mass_j / ρ₀ * weight) * contact
            elseif typeᵢ == Floating && slotᵢ != Int32(0) && typeⱼ == Fluid
                contact = normal_contact_rate(boundary_data, @inbounds(offsets[slotᵢ]), -xᵢⱼ, -vᵢⱼ, dx, c₀)
                weight = FlagKernel ? kernel_value : SPHKernels.Wᵢⱼ(SimKernel, q)
                acc -= (mass_j / ρ₀ * weight) * contact
            end
        end
        use_mirrored_visc = boundary_data !== nothing &&
            !(SimViscosity isa ArtificialViscosityLike && salih_anti_stick_enabled(boundary_data))
        viscous_velocity = !use_mirrored_visc ? vᵢⱼ :
            viscous_vᵢ - boundary_viscous_velocity(boundary_data, Velocity, ParticleType, j, slotⱼ)
        if boundary_data !== nothing && (SimViscosity isa Union{LaminarLike, LaminarSPSLike})
            viscous_velocity = project_wall_viscous_velocity(boundary_data, viscous_velocity,
                is_pressure_boundary(typeᵢ), slotᵢ, is_pressure_boundary(typeⱼ), slotⱼ, i, j)
        end
        if (Radial || FuseReferenceForces) && SimViscosity isa ArtificialViscosityLike
            visc_v_dot_x = !use_mirrored_visc ? v_dot_x : dot(viscous_velocity, xᵢⱼ)
            visc = SPHViscosityModels.radial_viscosity(SimViscosity, SimKernel, SimConstants,
                visc_v_dot_x, ρᵢ, ρⱼ, inverse_distance, Val(UnitMass))
        elseif laminar_radial
            visc = SPHViscosityModels.radial_viscosity(SimViscosity, SimKernel, SimConstants,
                xᵢⱼ², viscous_velocity, radial_factor, ρᵢ, ρⱼ, inverse_distance, Val(UnitMass))
        elseif ScalarSPS
            v1 = SPHViscosityModels.scalar_sps_viscosity(SimViscosity, SimKernel, SimConstants,
                sgn * xᵢⱼ, sgn * viscous_velocity, sgn * ∇ᵢWᵢⱼ, xᵢⱼ², ρa, ρb, ρa⁻¹, ρb⁻¹, inverse_distance)
            visc = sgn * v1
        elseif Radial && !(SimViscosity isa LaminarSPSLike)
            visc = SPHViscosityModels.radial_viscosity(SimViscosity, SimKernel, SimConstants,
                xᵢⱼ, viscous_velocity, ∇ᵢWᵢⱼ, ρᵢ, ρⱼ, inverse_distance)
        elseif SimViscosity isa Union{ZeroViscosity, ArtificialViscosityLike, LaminarLike}
            visc, _ = compute_viscosity(SimViscosity, SimKernel, SimConstants, SimParticles,
                xᵢⱼ, viscous_velocity, ∇ᵢWᵢⱼ, xᵢⱼ², ρa, ρb, ρa⁻¹, ρb⁻¹, ia, ja, inverse_distance)
        else
            v1, _ = compute_viscosity(SimViscosity, SimKernel, SimConstants, SimParticles,
                sgn * xᵢⱼ, sgn * viscous_velocity, sgn * ∇ᵢWᵢⱼ, xᵢⱼ², ρa, ρb, ρa⁻¹, ρb⁻¹, ia, ja, inverse_distance)
            visc = sgn * v1
        end

        if SimViscosity isa ArtificialViscosityLike && (wallᵢ || wallⱼ)
            visc *= boundary_visc_factor
        end
        (UnitMass || interaction_mass === nothing) || (visc *= mass_j / m₀)
        Pⱼ = (vel_rho isa AbstractVector{VelRhoP{2, Float32}} && (boundary_data === nothing || typeⱼ == Fluid || salih_anti_stick_enabled(boundary_data))) ?
            Pⱼ_packed : interaction_pressure(Pressure, j, ρⱼ, typeⱼ, c₀, ρ₀, boundary_data, ρ₀⁻¹, BackgroundPressure)
        neg_p_scale = -(mass_j * ρᵢ⁻¹)
        f_ab = InvDensity === nothing ? tensile_correction(SimKernel, Pᵢ, ρᵢ, Pⱼ, ρⱼ, q, dx * h⁻¹) :
            tensile_correction(SimKernel, Pᵢ, ρᵢ, Pⱼ, ρⱼ, q, dx * h⁻¹, ρᵢ⁻¹, ρⱼ⁻¹)
        ∇C, pressure_sum = _pressure_pair(∇C, Val(FlagShift), typeᵢ == Fluid, Pᵢ, Pⱼ, volume_j, ∇ᵢWᵢⱼ)
        # Walls mirror the bulk pressure of the fluid particle.
        direct_sum = ((cp_apply === nothing || cp_apply.p_bulk === nothing || typeᵢ != Fluid) ? pressure_sum :
            pressure_sum + T(2) * @inbounds(cp_apply.p_bulk[i])) +
            SPHViscosityModels.riemann_shock_pressure(SimViscosity, v_dot_x, dᵢⱼ, ρᵢ, ρⱼ, c₀)
        neg_p_term = direct_sum * (neg_p_scale * ρⱼ⁻¹) - mass_j * f_ab
        if (Radial || FuseReferenceForces) && SimViscosity isa ArtificialViscosityLike
            if defer_grad
                acc += ((neg_p_term + visc) * radial_factor) * xᵢⱼ
            else
                acc += (neg_p_term + visc) * ∇ᵢWᵢⱼ
            end
        elseif defer_grad
            acc += (neg_p_term * radial_factor) * xᵢⱼ + visc
        else
            acc += neg_p_term * ∇ᵢWᵢⱼ + visc
        end

        if cp_apply !== nothing && typeᵢ == Fluid && xᵢⱼ² > zero(T)
            if cp_act_i || (cp_apply.use_reg isa Val{true} && xᵢⱼ² < cp_apply.r0_sq)
                inv_d = inv(dᵢⱼ)
                df_over_d = zero(T)
                if cp_act_i
                    ViVw_m0 = (mass_j * ρⱼ⁻¹) * ρᵢ⁻¹
                    rf_cp = radial_grad ? radial_factor : zero(T)
                    if cp_apply.edge_weight isa Val{:kernel} && radial_grad
                        w_lim = ViVw_m0 * abs(rf_cp)
                        s_cp = inv_d * dot(cp_li, xᵢⱼ)
                        if cp_apply.beta_finite isa Val{true}
                            p_mag = abs(pressure_sum)
                            lim_s = cp_apply.beta * (cp_apply.two_p_shift_lim === nothing ? p_mag : (p_mag + cp_apply.two_p_shift_lim))
                            s_cp = clamp(s_cp, -lim_s, lim_s)
                        end
                        if cp_apply.two_p_shift_pot !== nothing
                            s_cp += cp_apply.two_p_shift_pot
                        end
                        df_over_d = w_lim * s_cp
                    elseif cp_apply.edge_weight isa Val{:linear2} && radial_grad
                        s_ew = max(one(T) - dᵢⱼ * SimKernel.H⁻¹, zero(T))
                        s_cp = ((T(8) * SimKernel.αD_grad) * (s_ew * s_ew) * inv_d) * dot(cp_li, xᵢⱼ)
                        if cp_apply.beta_finite isa Val{true}
                            p_mag = abs(pressure_sum)
                            lim_s = cp_apply.beta * (cp_apply.two_p_shift_lim === nothing ? p_mag : (p_mag + cp_apply.two_p_shift_lim)) * abs(rf_cp)
                            s_cp = clamp(s_cp, -lim_s, lim_s)
                        end
                        if cp_apply.two_p_shift_pot !== nothing
                            s_cp += cp_apply.two_p_shift_pot * abs(rf_cp)
                        end
                        df_over_d = ViVw_m0 * s_cp
                    else
                        cij_a = _cp_fused_edge_c(SimKernel, q, dᵢⱼ, inv_d, ViVw_m0, radial_grad, rf_cp, ∇ᵢWᵢⱼ, xᵢⱼ, cp_apply.edge_weight)
                        df_over_d = cij_a * dot(cp_li, xᵢⱼ)
                        if cp_apply.beta_finite isa Val{true}
                            w_lim = cp_apply.edge_weight isa Val{:kernel} ? (cij_a * dᵢⱼ) :
                                _cp_fused_radial_c_times_d(SimKernel, q, dᵢⱼ, inv_d, ViVw_m0, radial_grad, rf_cp, ∇ᵢWᵢⱼ, xᵢⱼ)
                            p_mag = abs(pressure_sum)
                            lim_over_d = cp_apply.beta * (cp_apply.two_p_shift_lim === nothing ? p_mag : (p_mag + cp_apply.two_p_shift_lim)) * w_lim
                            df_over_d = clamp(df_over_d, -lim_over_d, lim_over_d)
                        end
                        if cp_apply.two_p_shift_pot !== nothing
                            w_pot = cp_apply.edge_weight isa Val{:kernel} ? (cij_a * dᵢⱼ) :
                                _cp_fused_radial_c_times_d(SimKernel, q, dᵢⱼ, inv_d, ViVw_m0, radial_grad, rf_cp, ∇ᵢWᵢⱼ, xᵢⱼ)
                            df_over_d += cp_apply.two_p_shift_pot * w_pot
                        end
                    end
                end
                if cp_apply.use_reg isa Val{true} && xᵢⱼ² < cp_apply.r0_sq
                    xi_r = one(T) - dᵢⱼ * cp_apply.r0_inv
                    f_mag_a = cp_apply.k_el * (xi_r * xi_r)
                    if cp_apply.k_damp !== nothing
                        vn = dot(vᵢⱼ, xᵢⱼ) * inv_d
                        if vn < zero(T)
                            f_mag_a -= cp_apply.k_damp * xi_r * vn
                        end
                    end
                    if cp_apply.pmass !== nothing
                        f_mag_a *= (m₀ / cp_mi)
                    end
                    df_over_d += f_mag_a * inv_d
                end
                acc += df_over_d * xᵢⱼ
            end
            if !(cp_apply.use_ale isa Val{:none})
                g_ale = radial_grad ? (radial_factor * xᵢⱼ) : ∇ᵢWᵢⱼ
                # Walls exchange no mass, so a variable-mass particle only dilates here.
                ρ_ale = cp_apply.use_ale isa Val{:conservative_ale} ? ρᵢ : T(0.5) * (ρᵢ + ρⱼ)
                dρdt += ρ_ale * volume_j * dot(cp_dvi, g_ale)
            end
        end
        if use_salih_as && typeᵢ == Fluid && typeⱼ != Floating
            vol_w = volume_j
            g_w = defer_grad ? ((vol_w * radial_factor) * xᵢⱼ) : (vol_w * ∇ᵢWᵢⱼ)
            g_wl_as += g_w
            a_wl_p_as += (-(pressure_sum * ρᵢ⁻¹)) * g_w
        end
    end

    if FlagKernel
        Wsum  += kernel_value
        ∇Wsum += ∇ᵢWᵢⱼ
    end
    if is_concentration_shifting(Val(FlagShift)) || (∇C isa _FreeSurfaceShiftAcc)
        if typeᵢ == Fluid
            w_rep = one(T)
            wall_n = zero(xᵢⱼ)
            w_wall = zero(T)
            want_wall_M = wallⱼ && corrected_pressure_enabled(Val(FlagShift)) && offsets !== nothing && slotⱼ != Int32(0)
            if (is_consistent_shifting(Val(FlagShift)) && shifting_repulsion(FlagShift) > 0.0) || want_wall_M
                w_shift = FlagKernel ? kernel_value : Wᵢⱼ(SimKernel, q)
                if want_wall_M
                    off_j = @inbounds offsets[slotⱼ]
                    off_sq = dot(off_j, off_j)
                    if off_sq > zero(T)
                        wall_n = off_j * CUDA.rsqrt(off_sq)
                        w_wall = w_shift
                    end
                end
                if is_consistent_shifting(Val(FlagShift)) && shifting_repulsion(FlagShift) > 0.0
                    wr = w_shift * inv_W_dx
                    wr2 = wr * wr
                    w_rep = one(T) + T(shifting_repulsion(FlagShift)) * (wr2 * wr2)
                end
            end
            ∇C = radial_grad ?
                _accum_shift_grad_radial(∇C, xᵢⱼ, radial_factor, volume_j, w_rep, wallⱼ, wall_n, w_wall) :
                _accum_shift_grad(∇C, xᵢⱼ, ∇ᵢWᵢⱼ, volume_j, w_rep, wallⱼ, wall_n, w_wall)
        end
    elseif FlagShift === true
        MLcond = MLᵢ * MotionLimiterValue(T, typeⱼ)
        ∇C += (mass_j * ρᵢ⁻¹) * ∇ᵢWᵢⱼ
        ∇r += volume_j * dot(-xᵢⱼ, ∇ᵢWᵢⱼ) * MLcond
    end
    return dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate, g_wl_as, a_wl_p_as
end

@inline function _partitioned_fluid_wall_pass(
        dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate, g_wl_as, a_wl_p_as,
        source_i, pᵢ, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ, psi_i, c, own_lo, own_hi, owner_i, anchor_i,
        relᵢ, lzᵢ, rel_ok, nb, lane, s, H², δ_ov, use_clip,
        Pairs, Density, Velocity, ParticleType, SimParticles, WallCellStart, WallRowMask, CellID, grid,
        SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
        ::Val{FlagKernel}, ::Val{FlagShift}, ::Val{K}, ::Val{Radial}, ::Val{ScalarSPS}, ::Val{FrozenParticles},
        ::Val{FuseReferenceForces}, ::Val{ShortRowBitWalk},
        boundary_data, InvDensity, Pressure, interaction_mass, ρ₀⁻¹, cleaning, pair_signal, corrector_output,
        vel_rho, cell_overflow, periodicity, periodic_bounds, pair_order, boundary_visc_factor,
        predictor_output, δvᵢ, inv_W_dx, cp_apply, cp_act_i, cp_li, use_salih_as,
        cp_dvi = zero(vᵢ), cp_mi = SimConstants.m₀,
        ::Val{UnitRadialScale} = Val(false), ::Val{UnitMass} = Val(false)) where {FlagKernel, FlagShift, K, Radial, ScalarSPS, FrozenParticles, FuseReferenceForces, ShortRowBitWalk, UnitRadialScale, UnitMass}
    WallCellStart isa NoWallCells &&
        return dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate, g_wl_as, a_wl_p_as
    T = typeof(ρᵢ)
    D = length(vᵢ)
    @inbounds if WallRowMask !== nothing && periodicity === nothing
        wmask = WallRowMask[c]
        if wmask != zero(wmask)
            WallStart = resolve_wall_cell_start(WallCellStart, grid)
            offsets = contact_offsets(boundary_data)
            wfz = FrozenParticles ? (WallStart[Int32(2)] + Int32(1)) : Int32(1)
            while wmask != zero(wmask)
                bit = Int32(trailing_zeros(wmask))
                wmask &= wmask - one(wmask)
                row = wall_mask_row(grid, bit)
                dx_lo = -x_reach(grid)
                dx_hi = x_reach(grid)
                if use_clip
                    δ_row = D == 3 ? load_slab_overflow(cell_overflow, lzᵢ + row.dz, T, Val(is_accepted_gather_overflow(predictor_output))) : δ_ov
                    dx_lo, dx_hi = spherical_row_xbounds(grid, row, relᵢ, s, SimKernel.H, H², SimKernel.H⁻¹, δ_row)
                    dx_lo > dx_hi && continue
                end
                b0, b1, row_local_off = row_active_bricks(grid, nb, row, dx_lo, dx_hi)
                row_has_wall_bricks(b0, b1) || continue
                wlo0, whi0, wrc0 = use_clip ?
                    row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(true), Val(2)) :
                    row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false), Val(2))
                wlo1, whi1, wrc1 = (max_row_piece(grid) > Int32(0) && b1 != Int32(0)) ?
                    (use_clip ?
                        row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(true), Val(2)) :
                        row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false), Val(2))) :
                    (Int32(1), Int32(0), Int32(0))
                if FrozenParticles
                    wlo0 = max(wlo0, wfz)
                    wlo1 = max(wlo1, wfz)
                end
                whas0 = wlo0 <= whi0
                whas1 = wlo1 <= whi1
                if whas0 | whas1
                    wlo = whas0 ? wlo0 : wlo1
                    whi = whas0 ? whi0 : whi1
                    rowcell = whas0 ? wrc0 : wrc1
                    wrem_lo = (whas0 & whas1) ? wlo1 : Int32(1)
                    wrem_hi = (whas0 & whas1) ? whi1 : Int32(0)
                    walk_bits_w = ShortRowBitWalk && (max_row_piece(grid) == Int32(0)) && K <= 32 && 32 % K == 0 && whi - wlo < 32
                    pending_w = UInt32(0)
                    j = wlo + lane
                    if walk_bits_w
                        pending_w = (typemax(UInt32) ÷ ((UInt32(1) << K) - UInt32(1))) << lane
                        j = wlo + Int32(trailing_zeros(pending_w))
                    elseif j > whi && wrem_lo <= wrem_hi
                        j = wrem_lo + lane
                        whi = wrem_hi
                        rowcell = wrc1
                        wrem_hi = Int32(0)
                    end
                    while j <= whi
                        typeⱼ = ParticleType[j]
                        if !FrozenParticles || typeⱼ != Frozen
                            xᵢⱼ  = pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                            xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                            if xᵢⱼ² <= H²
                                slotⱼ = boundary_slot(boundary_data, ParticleType, j)
                                wallⱼ = is_wall(typeⱼ)
                                if SimDensityDiffusion isa AbstractFourtakasDiffusion
                                    diffusion_blocked |= !SimDensityDiffusion.full && wallⱼ
                                end
                                if boundary_enabled(boundary_data, slotⱼ)
                                    dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate, g_wl_as, a_wl_p_as =
                                        partitioned_general_pair(
                                            dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate,
                                            source_i, j, Fluid, false, one(T), Int32(0), true, typeⱼ, wallⱼ, slotⱼ, xᵢⱼ, xᵢⱼ²,
                                            ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, vᵢ, psi_i, c, CellID, own_lo, own_hi, false,
                                            Density, Velocity, ParticleType, SimParticles,
                                            SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                            Val(FlagKernel), Val(FlagShift), Val(Radial), Val(ScalarSPS),
                                            Val(FuseReferenceForces), boundary_data, offsets, InvDensity, Pressure,
                                            interaction_mass, ρ₀⁻¹, cleaning,
                                            pair_signal === nothing ? corrector_output : pair_signal, vel_rho,
                                            owner_i, anchor_i, pair_order, boundary_visc_factor,
                                            Val(false), Val(UnitRadialScale), Val(UnitMass), δvᵢ, inv_W_dx,
                                            cp_apply, cp_act_i, cp_li, use_salih_as, g_wl_as, a_wl_p_as, cp_dvi, cp_mi)
                                end
                            end
                        end
                        if walk_bits_w
                            pending_w &= pending_w - UInt32(1)
                            j = wlo + Int32(trailing_zeros(pending_w))
                        else
                            j += Int32(K)
                            if j > whi && wrem_lo <= wrem_hi
                                j = wrem_lo + lane
                                whi = wrem_hi
                                rowcell = wrc1
                                wrem_hi = Int32(0)
                            end
                        end
                    end
                end
            end
        end
    else
        @inbounds begin
            WallStart = resolve_wall_cell_start(WallCellStart, grid)
            offsets = contact_offsets(boundary_data)
            for row in neighbor_rows(periodicity, grid, c, s, pair_position(pᵢ), periodic_bounds, source_i)
                b0, b1, row_local_off = row_active_bricks(grid, nb, row)
                row_has_wall_bricks(b0, b1) || continue
                dx_lo = -x_reach(grid)
                dx_hi = x_reach(grid)
                if use_clip
                    δ_row = (D == 3 && periodicity === nothing) ? load_slab_overflow(cell_overflow, lzᵢ + row.dz, T, Val(is_accepted_gather_overflow(predictor_output))) : δ_ov
                    dx_lo, dx_hi = spherical_row_xbounds(grid, row, relᵢ, s, SimKernel.H, H², SimKernel.H⁻¹, δ_row)
                    dx_lo > dx_hi && continue
                end
                wlo0, whi0, wrc0 = use_clip ?
                    row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(true), Val(2)) :
                    row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false), Val(2))
                wlo1, whi1, wrc1 = max_row_piece(grid) > Int32(0) ?
                    (use_clip ?
                        row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(true), Val(2)) :
                        row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false), Val(2))) :
                    (Int32(1), Int32(0), Int32(0))
                if FrozenParticles
                    wfz = WallStart[Int32(2)] + Int32(1)
                    wlo0 = max(wlo0, wfz)
                    wlo1 = max(wlo1, wfz)
                end
                whas0 = wlo0 <= whi0
                whas1 = wlo1 <= whi1
                if whas0 | whas1
                    wlo = whas0 ? wlo0 : wlo1
                    whi = whas0 ? whi0 : whi1
                    rowcell = whas0 ? wrc0 : wrc1
                    wrem_lo = (whas0 & whas1) ? wlo1 : Int32(1)
                    wrem_hi = (whas0 & whas1) ? whi1 : Int32(0)
                    walk_bits_w = ShortRowBitWalk && (max_row_piece(grid) == Int32(0)) && K <= 32 && 32 % K == 0 && whi - wlo < 32
                    pending_w = UInt32(0)
                    j = wlo + lane
                    if walk_bits_w
                        pending_w = (typemax(UInt32) ÷ ((UInt32(1) << K) - UInt32(1))) << lane
                        j = wlo + Int32(trailing_zeros(pending_w))
                    elseif j > whi && wrem_lo <= wrem_hi
                        j = wrem_lo + lane
                        whi = wrem_hi
                        rowcell = wrc1
                        wrem_hi = Int32(0)
                    end
                    while j <= whi
                        typeⱼ = ParticleType[j]
                        if !FrozenParticles || typeⱼ != Frozen
                            xᵢⱼ  = pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                            xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                            if xᵢⱼ² <= H²
                                slotⱼ = boundary_slot(boundary_data, ParticleType, j)
                                wallⱼ = is_wall(typeⱼ)
                                if SimDensityDiffusion isa AbstractFourtakasDiffusion
                                    diffusion_blocked |= !SimDensityDiffusion.full && wallⱼ
                                end
                                if boundary_enabled(boundary_data, slotⱼ)
                                    dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate, g_wl_as, a_wl_p_as =
                                        partitioned_general_pair(
                                            dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate,
                                            source_i, j, Fluid, false, one(T), Int32(0), true, typeⱼ, wallⱼ, slotⱼ, xᵢⱼ, xᵢⱼ²,
                                            ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, vᵢ, psi_i, c, CellID, own_lo, own_hi, false,
                                            Density, Velocity, ParticleType, SimParticles,
                                            SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                            Val(FlagKernel), Val(FlagShift), Val(Radial), Val(ScalarSPS),
                                            Val(FuseReferenceForces), boundary_data, offsets, InvDensity, Pressure,
                                            interaction_mass, ρ₀⁻¹, cleaning,
                                            pair_signal === nothing ? corrector_output : pair_signal, vel_rho,
                                            owner_i, anchor_i, pair_order, boundary_visc_factor,
                                            Val(false), Val(UnitRadialScale), Val(UnitMass), δvᵢ, inv_W_dx,
                                            cp_apply, cp_act_i, cp_li, use_salih_as, g_wl_as, a_wl_p_as, cp_dvi, cp_mi)
                                end
                            end
                        end
                        if walk_bits_w
                            pending_w &= pending_w - UInt32(1)
                            j = wlo + Int32(trailing_zeros(pending_w))
                        else
                            j += Int32(K)
                            if j > whi && wrem_lo <= wrem_hi
                                j = wrem_lo + lane
                                whi = wrem_hi
                                rowcell = wrc1
                                wrem_hi = Int32(0)
                            end
                        end
                    end
                end
            end
        end
    end
    return dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate, g_wl_as, a_wl_p_as
end

function partitioned_fluid_interaction_kernel!(dρdtI, Acceleration, Kernel, KernelGradient, ∇Cᵢ, ∇◌rᵢ,
                                               Pairs, Position, Density,
                                               Velocity::AbstractVector{SVector{D, T}}, ParticleType, SimParticles,
                                               FluidCellStart, WallCellStart, n_fluid_dev, CellID, gridarg, step,
                                               SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                               ::Val{FlagKernel}, ::Val{FlagShift}, ::Val{K},
                                               boundary_data, InvDensity, Pressure,
                                               ::Val{Radial}, ::Val{ScalarSPS}, ::Val{FrozenParticles}, include_gravity,
                                               interaction_mass, ρ₀⁻¹, predictor_output, ::Val{FuseReferenceForces},
                                               cleaning, pair_signal, ::Val{ShortRowBitWalk},
                                               vel_rho = nothing, cell_overflow = nothing,
                                               ::Val{SphClip} = Val(false),
                                               ::Val{FastMath} = Val(false),
                                               periodicity = nothing, periodic_bounds = nothing,
                                               target_indices = nothing, pair_order = nothing,
                                               boundary_visc_factor::T = SimViscosity isa ArtificialViscosityLike ? T(SimViscosity.boundary_factor) : one(T),
                                               corrector_output = nothing,
                                               WallRowMask = nothing,
                                               ::Val{TIC} = Val(false),
                                               ShiftVelocity = nothing,
                                               DensityGradient = nothing,
                                               ::Val{InplaceTargets} = Val(false),
                                               FreeSurfaceMasks = nothing,
                                               cp_apply = nothing) where {D, T, FlagKernel, FlagShift, K, Radial, ScalarSPS, FrozenParticles, FuseReferenceForces, ShortRowBitWalk, SphClip, FastMath, TIC, InplaceTargets}
    step_active(step) || return nothing
    grid = load_grid(gridarg)
    t    = thread_index()
    if predictor_output !== nothing && t == Int32(1)
        signal = get(predictor_output, :reset_signal, nothing)
        signal === nothing || (@inbounds signal[1] = zero(eltype(signal)))
    end
    i    = (t - Int32(1)) ÷ Int32(K) + Int32(1)
    lane = (t - Int32(1)) % Int32(K)
    nf   = (InplaceTargets && target_indices !== nothing) ? (length(target_indices) % Int32) : (@inbounds n_fluid_dev[1])
    valid = i <= nf

    (; m₀, c₀, ρ₀, BackgroundPressure) = SimConstants
    (; H²) = SimKernel
    s = cell_size(grid, SimKernel.H)
    use_clip = SphClip && periodicity === nothing && cell_overflow !== nothing
    δ_ov = (use_clip && (D != 3 || periodicity !== nothing)) ? (is_accepted_gather_overflow(predictor_output) ?
        load_cell_overflow_accepted(cell_overflow, T) :
        load_cell_overflow(cell_overflow, T)) : zero(T)

    dρdt = zero(T)
    dm_dt = zero(T)
    cp_rho_over_m = zero(T)
    inv_m₀ = inv(m₀)
    divergence_sum = zero(T)
    inner_diffusion = zero(T)
    diffusion_blocked = false
    pair_rate = zero(T)
    acc   = zero(SVector{D, T})
    Wsum  = zero(T)
    ∇Wsum = zero(SVector{D, T})
    ∇C    = _init_shift_acc(Val(D), T, Val(FlagShift), Val(TIC))
    ∇r    = zero(T)
    tic_active = false
    tic_P = zero(T)
    tic_inv_rho = zero(T)
    use_salih_as = salih_anti_stick_enabled(boundary_data)
    hoist_alpha_grad = !FlagKernel && (FlagShift === false) && !TIC && cleaning === nothing && cp_apply === nothing &&
        !use_salih_as && (SimKernel isa SPHKernelInstance{<:WendlandC2}) &&
        (Radial || (FuseReferenceForces && !(SimViscosity isa ZeroViscosity))) &&
        (SimViscosity isa Union{ZeroViscosity, ArtificialViscosityLike, LaminarLike}) &&
        (SimDensityDiffusion isa Union{ZeroDensityDiffusion, ZeroGravityLinearDensityDiffusion, LinearDensityDiffusion, AbstractFourtakasDiffusion, AbstractComplexDiffusion, AntuonoDensityDiffusion})
    hoist_m0 = (D == 2) && hoist_alpha_grad && interaction_mass === nothing &&
        (SimDensityDiffusion isa Union{ZeroDensityDiffusion, ZeroGravityLinearDensityDiffusion, LinearDensityDiffusion, AntuonoDensityDiffusion}) && !TIC
    g_wl_as = zero(SVector{D, T})
    a_wl_p_as = zero(SVector{D, T})
    gw2_as = zero(T)
    aw_g_as = zero(T)
    has_wall_as = false
    g_fl_dot_gw = zero(T)
    a_fl_dot_gw = zero(T)
    fs_in = FreeSurfaceMasks === nothing ? nothing : FreeSurfaceMasks[1]
    fs_out = FreeSurfaceMasks === nothing ? nothing : FreeSurfaceMasks[2]
    near_fs = false

    source_i = i

    # For SalihBC with multi-lane K > 1, run the wall pass first in a separate block so
    # all warp lanes reach `lanes_allreduce` unconditionally before entering the fluid pass.
    if use_salih_as && K > 1
        @inbounds if valid
            source_i = target_indices === nothing ? i : target_indices[i]
            if !FrozenParticles || ParticleType[source_i] != Frozen
                pᵢ = load_pair_point(Pairs, source_i)
                c = pair_cell(pᵢ, CellID, source_i)
                if WallRowMask === nothing || periodicity !== nothing || WallRowMask[c] != zero(eltype(WallRowMask))
                    vᵢ, ρᵢ, Pᵢ = load_neighbor_vel_rho_p(vel_rho, Velocity, Density, Pressure, source_i,
                        Fluid, c₀, ρ₀, nothing, ρ₀⁻¹, BackgroundPressure)
                    δvᵢ = ShiftVelocity !== nothing ? ShiftVelocity[source_i] : nothing
                    inv_W_dx = (is_consistent_shifting(Val(FlagShift)) && shifting_repulsion(FlagShift) > 0.0) ?
                        inv(Wᵢⱼ(SimKernel, SimConstants.dx * SimKernel.h⁻¹)) : zero(T)
                    ρᵢ⁻¹ = interaction_inverse_density(InvDensity, source_i, ρᵢ)
                    if cp_apply !== nothing && cp_apply.pack3d !== nothing
                        cp_p3_i = cp_apply.pack3d[source_i]
                        cp_act_i = cp_apply.all_active isa Val{true} ? true : (T(cp_p3_i[8]) > zero(T))
                        cp_li = cp_act_i ? SVector{3, T}(T(cp_p3_i[1]), T(cp_p3_i[2]), T(cp_p3_i[3])) : zero(vᵢ)
                        cp_dvi = SVector{3, T}(T(cp_p3_i[5]), T(cp_p3_i[6]), T(cp_p3_i[7]))
                        cp_mi = abs(T(cp_p3_i[8]))
                    else
                        cp_act_i = cp_apply !== nothing ? (cp_apply.all_active isa Val{true} ? true : (cp_apply.active[source_i] != UInt8(0))) : false
                        if cp_apply !== nothing && cp_apply.lam_shift !== nothing
                            cp_ls_i = cp_apply.lam_shift[source_i]
                            cp_li = cp_act_i ? SVector{2, T}(T(cp_ls_i[1]), T(cp_ls_i[2])) : zero(vᵢ)
                            cp_dvi = SVector{2, T}(T(cp_ls_i[3]), T(cp_ls_i[4]))
                        else
                            cp_li = (cp_apply !== nothing && cp_act_i) ? cp_apply.lam[source_i] : zero(vᵢ)
                            cp_dvi = (cp_apply !== nothing && cp_apply.shift_vel !== nothing) ? cp_apply.shift_vel[source_i] : zero(vᵢ)
                        end
                        cp_mi = (cp_apply !== nothing && cp_apply.pmass !== nothing) ? cp_apply.pmass[source_i] : m₀
                    end
                    psi_i = cleaning_psi(cleaning, source_i, Fluid, T)
                    own_lo = FluidCellStart[c] + Int32(1)
                    own_hi = FluidCellStart[c + Int32(1)]
                    owner_i = pair_order === nothing ? source_i : pair_order.owners[source_i]
                    anchor_i = pair_order === nothing ? c : pair_order.cells[source_i]
                    relᵢ, lzᵢ = use_clip ? pair_rel_and_lz(pᵢ, c, grid, s) : (zero(SVector{D, T}), Int32(0))
                    rel_ok = use_clip ? GPUCellGrid._rel_finite(relᵢ) : false
                    nb = row_neighborhood(grid, c)
                    dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate, g_wl_as, a_wl_p_as =
                        _partitioned_fluid_wall_pass(
                            dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate, g_wl_as, a_wl_p_as,
                            source_i, pᵢ, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ, psi_i, c, own_lo, own_hi, owner_i, anchor_i,
                            relᵢ, lzᵢ, rel_ok, nb, lane, s, H², δ_ov, use_clip,
                            Pairs, Density, Velocity, ParticleType, SimParticles, WallCellStart, WallRowMask, CellID, grid,
                            SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                            Val(FlagKernel), Val(FlagShift), Val(K), Val(Radial), Val(ScalarSPS), Val(FrozenParticles),
                            Val(FuseReferenceForces), Val(ShortRowBitWalk),
                            boundary_data, InvDensity, Pressure, interaction_mass, ρ₀⁻¹, cleaning, pair_signal, corrector_output,
                            vel_rho, cell_overflow, periodicity, periodic_bounds, pair_order, boundary_visc_factor,
                            predictor_output, δvᵢ, inv_W_dx, cp_apply, cp_act_i, cp_li, true, cp_dvi, cp_mi)
                end
            end
        end
        g_wl_as = lanes_allreduce(g_wl_as, Val(K))
        a_wl_p_as = lanes_allreduce(a_wl_p_as, Val(K))
        gw2_as = dot(g_wl_as, g_wl_as)
        aw_g_as = dot(a_wl_p_as, g_wl_as)
        has_wall_as = (gw2_as > zero(T)) && (aw_g_as > zero(T))
    end

    @inbounds if valid
        source_i = target_indices === nothing ? i : target_indices[i]
        if !FrozenParticles || ParticleType[source_i] != Frozen
            # Pure Fluid target: `typeᵢ == Fluid`, `MLᵢ == 1`, `forces == true`, `slotᵢ == 0`.
            pᵢ   = load_pair_point(Pairs, source_i)
            vᵢ, ρᵢ, Pᵢ = load_neighbor_vel_rho_p(vel_rho, Velocity, Density, Pressure, source_i,
                Fluid, c₀, ρ₀, nothing, ρ₀⁻¹, BackgroundPressure)
            δvᵢ = ShiftVelocity !== nothing ? ShiftVelocity[source_i] : nothing
            grad_ρᵢ = DensityGradient !== nothing ? DensityGradient[source_i] : nothing
            inv_W_dx = (is_consistent_shifting(Val(FlagShift)) && shifting_repulsion(FlagShift) > 0.0) ?
                inv(Wᵢⱼ(SimKernel, SimConstants.dx * SimKernel.h⁻¹)) : zero(T)
            ρᵢ⁻¹ = interaction_inverse_density(InvDensity, source_i, ρᵢ)
            if cp_apply !== nothing && cp_apply.pack3d !== nothing
                cp_p3_i = cp_apply.pack3d[source_i]
                cp_act_i = cp_apply.all_active isa Val{true} ? true : (T(cp_p3_i[8]) > zero(T))
                cp_li = cp_act_i ? SVector{3, T}(T(cp_p3_i[1]), T(cp_p3_i[2]), T(cp_p3_i[3])) : zero(vᵢ)
                cp_p_bulk_i = cp_apply.p_bulk !== nothing ? T(cp_p3_i[4]) : zero(T)
                cp_dvi = SVector{3, T}(T(cp_p3_i[5]), T(cp_p3_i[6]), T(cp_p3_i[7]))
                cp_mi = abs(T(cp_p3_i[8]))
            else
                cp_act_i = cp_apply !== nothing ? (cp_apply.all_active isa Val{true} ? true : (cp_apply.active[source_i] != UInt8(0))) : false
                if cp_apply !== nothing && cp_apply.lam_shift !== nothing
                    cp_ls_i = cp_apply.lam_shift[source_i]
                    cp_li = cp_act_i ? SVector{2, T}(T(cp_ls_i[1]), T(cp_ls_i[2])) : zero(vᵢ)
                    cp_dvi = SVector{2, T}(T(cp_ls_i[3]), T(cp_ls_i[4]))
                else
                    cp_li = (cp_apply !== nothing && cp_act_i) ? cp_apply.lam[source_i] : zero(vᵢ)
                    cp_dvi = (cp_apply !== nothing && cp_apply.shift_vel !== nothing) ? cp_apply.shift_vel[source_i] : zero(vᵢ)
                end
                cp_p_bulk_i = (cp_apply !== nothing && cp_apply.p_bulk !== nothing) ? cp_apply.p_bulk[source_i] : zero(T)
                cp_mi = (cp_apply !== nothing && cp_apply.pmass !== nothing) ? cp_apply.pmass[source_i] : m₀
            end
            inv_cp_mi = inv(cp_mi)
            cp_rho_over_m = ρᵢ * inv_cp_mi
            ale_ap_i, ale_am_i = (cp_apply !== nothing && cp_apply.use_ale isa Val{:conservative_ale}) ?
                _ale_mass_limit_factors_ratio(cp_mi * inv_m₀) : (one(T), one(T))
            if TIC || corrected_pressure_enabled(Val(FlagShift))
                tic_active = true
                tic_P = Pᵢ
                tic_inv_rho = ρᵢ⁻¹
            end
            psi_i = cleaning_psi(cleaning, source_i, Fluid, T)
            c      = pair_cell(pᵢ, CellID, source_i)
            own_lo = FluidCellStart[c] + Int32(1)
            own_hi = FluidCellStart[c + Int32(1)]
            owner_i = pair_order === nothing ? source_i : pair_order.owners[source_i]
            anchor_i = pair_order === nothing ? c : pair_order.cells[source_i]
            relᵢ, lzᵢ = use_clip ? pair_rel_and_lz(pᵢ, c, grid, s) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? GPUCellGrid._rel_finite(relᵢ) : false
            nb = row_neighborhood(grid, c)

            # For SalihBC with K == 1, run the wall pass first (skipped in 1 cycle when
            # WallRowMask[c] == 0) so `has_wall_as` is false for >99% of fluid particles and
            # `a_wl_p_as` dies before entering the Fluid–Fluid loop.
            if use_salih_as && K == 1
                dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate, g_wl_as, a_wl_p_as =
                    _partitioned_fluid_wall_pass(
                        dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate, g_wl_as, a_wl_p_as,
                        source_i, pᵢ, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ, psi_i, c, own_lo, own_hi, owner_i, anchor_i,
                        relᵢ, lzᵢ, rel_ok, nb, lane, s, H², δ_ov, use_clip,
                        Pairs, Density, Velocity, ParticleType, SimParticles, WallCellStart, WallRowMask, CellID, grid,
                        SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                        Val(FlagKernel), Val(FlagShift), Val(K), Val(Radial), Val(ScalarSPS), Val(FrozenParticles),
                        Val(FuseReferenceForces), Val(ShortRowBitWalk),
                        boundary_data, InvDensity, Pressure, interaction_mass, ρ₀⁻¹, cleaning, pair_signal, corrector_output,
                        vel_rho, cell_overflow, periodicity, periodic_bounds, pair_order, boundary_visc_factor,
                        predictor_output, δvᵢ, inv_W_dx, cp_apply, cp_act_i, cp_li, true, cp_dvi, cp_mi)
                gw2_as = dot(g_wl_as, g_wl_as)
                aw_g_as = dot(a_wl_p_as, g_wl_as)
                has_wall_as = (gw2_as > zero(T)) && (aw_g_as > zero(T))
            end

            # Pass 1: Fluid–Fluid pairs only (keeps wall pointers/boundary_data out of live registers).
            if periodicity === nothing && cp_apply !== nothing && cp_apply.row_masks !== nothing && target_indices === nothing && !FrozenParticles
                rm = cp_apply.row_masks
                nrows_rm = Int32(size(rm, 2))
                xi_rm = Position[source_i]
                lane_bitmask = K == 1 ? typemax(UInt32) : ((typemax(UInt32) ÷ ((UInt32(1) << K) - UInt32(1))) << lane)
                for r_idx in Int32(1):nrows_rm
                    rm_lo, rm_bits = rm[source_i, r_idx]
                    rm_lo == Int32(0) && continue
                    if rm_lo > Int32(0)
                        bits = rm_bits & lane_bitmask
                        while bits != UInt32(0)
                            j = rm_lo + Int32(trailing_zeros(bits))
                            bits &= bits - UInt32(1)
                            xᵢⱼ = SVector{D, T}(xi_rm - Position[j])
                            xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                            if fs_in !== nothing
                                near_fs |= (@inbounds fs_in[j]) != 0x00
                            end
                            dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, inner_diffusion, pair_rate, g_fl_dot_gw, a_fl_dot_gw, dm_dt =
                                partitioned_fluid_fluid_pair(
                                    dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, inner_diffusion, pair_rate,
                                    source_i, j, xᵢⱼ, xᵢⱼ², ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, psi_i,
                                    Density, Velocity, ParticleType, SimParticles, own_lo, own_hi,
                                    SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                    Val(FlagKernel), Val(FlagShift), Val(Radial), Val(ScalarSPS),
                                    Val(FuseReferenceForces), Val(FastMath), InvDensity, Pressure, ρ₀⁻¹, cleaning,
                                    pair_signal === nothing ? corrector_output : pair_signal,
                                    vel_rho, owner_i, anchor_i, pair_order,
                                    Val(hoist_alpha_grad), Val(hoist_m0), δvᵢ, ShiftVelocity, inv_W_dx, grad_ρᵢ, DensityGradient,
                                    cp_apply, cp_act_i, cp_li, has_wall_as, g_wl_as, g_fl_dot_gw, a_fl_dot_gw,
                                    interaction_mass, cp_dvi, cp_mi, dm_dt, inv_m₀, inv_cp_mi, ale_ap_i, ale_am_i, cp_p_bulk_i)
                        end
                    else
                        j = -rm_lo + lane
                        jhi_rm = Int32(rm_bits)
                        while j <= jhi_rm
                            if j != source_i
                                xᵢⱼ = SVector{D, T}(xi_rm - Position[j])
                                xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                                if xᵢⱼ² <= H²
                                    if fs_in !== nothing
                                        near_fs |= (@inbounds fs_in[j]) != 0x00
                                    end
                                    dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, inner_diffusion, pair_rate, g_fl_dot_gw, a_fl_dot_gw, dm_dt =
                                        partitioned_fluid_fluid_pair(
                                            dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, inner_diffusion, pair_rate,
                                            source_i, j, xᵢⱼ, xᵢⱼ², ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, psi_i,
                                            Density, Velocity, ParticleType, SimParticles, own_lo, own_hi,
                                            SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                            Val(FlagKernel), Val(FlagShift), Val(Radial), Val(ScalarSPS),
                                            Val(FuseReferenceForces), Val(FastMath), InvDensity, Pressure, ρ₀⁻¹, cleaning,
                                            pair_signal === nothing ? corrector_output : pair_signal,
                                            vel_rho, owner_i, anchor_i, pair_order,
                                            Val(hoist_alpha_grad), Val(hoist_m0), δvᵢ, ShiftVelocity, inv_W_dx, grad_ρᵢ, DensityGradient,
                                            cp_apply, cp_act_i, cp_li, has_wall_as, g_wl_as, g_fl_dot_gw, a_fl_dot_gw,
                                            interaction_mass, cp_dvi, cp_mi, dm_dt, inv_m₀, inv_cp_mi, ale_ap_i, ale_am_i, cp_p_bulk_i)
                                end
                            end
                            j += Int32(K)
                        end
                    end
                end
            elseif periodicity === nothing
                R_g = reach(grid)
                Rx_g = x_reach(grid)
                n1_g = row_stride_y(grid)
                n12_g = row_stride_z(grid)
                dz_lo_g = D == 3 ? -R_g : Int32(0)
                dz_hi_g = D == 3 ? R_g : Int32(0)
                for dz in dz_lo_g:dz_hi_g
                    δ_dz = δ_ov
                    r_z² = zero(T)
                    ok_dz = rel_ok
                    if use_clip && D == 3
                        δ_dz = load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(is_accepted_gather_overflow(predictor_output)))
                        r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s, SimKernel.H, δ_dz, dz)
                        if ok_dz && r_z² > H²
                            continue
                        end
                    end
                    for dy in -R_g:R_g
                        dx_lo = -Rx_g
                        dx_hi = Rx_g
                        if use_clip
                            dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s, SimKernel.H, H², SimKernel.H⁻¹, δ_dz, dy, r_z², ok_dz)
                            dx_lo > dx_hi && continue
                        end
                        row = CellRow(dy * n1_g + dz * n12_g, dy, dz)
                        b0, b1, row_local_off = row_active_bricks(grid, nb, row, dx_lo, dx_hi)
                        row_has_fluid_bricks(b0, b1) || continue
                        jlo0, jhi0, rc0 = use_clip ?
                            row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(true), Val(1)) :
                            row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false), Val(1))
                        jlo1, jhi1, rc1 = (max_row_piece(grid) > Int32(0) && b1 != Int32(0)) ?
                            (use_clip ?
                                row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(true), Val(1)) :
                                row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false), Val(1))) :
                            (Int32(1), Int32(0), Int32(0))
                        has0 = jlo0 <= jhi0
                        has1 = jlo1 <= jhi1
                        if has0 | has1
                            jlo = has0 ? jlo0 : jlo1
                            jhi = has0 ? jhi0 : jhi1
                            rowcell = has0 ? rc0 : rc1
                            rem_lo = (has0 & has1) ? jlo1 : Int32(1)
                            rem_hi = (has0 & has1) ? jhi1 : Int32(0)
                            walk_bits = ShortRowBitWalk && (max_row_piece(grid) == Int32(0)) && K <= 32 && 32 % K == 0 && jhi - jlo < 32
                            pending = UInt32(0)
                            j = jlo + lane
                            if walk_bits
                                pending = (typemax(UInt32) ÷ ((UInt32(1) << K) - UInt32(1))) << lane
                                j = jlo + Int32(trailing_zeros(pending))
                            elseif j > jhi && rem_lo <= rem_hi
                                j = rem_lo + lane
                                jhi = rem_hi
                                rowcell = rc1
                                rem_hi = Int32(0)
                            end
                            while j <= jhi
                                if j != source_i && (!FrozenParticles || ParticleType[j] != Frozen)
                                    xᵢⱼ  = pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                                    xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                                    if xᵢⱼ² <= H²
                                        if fs_in !== nothing
                                            near_fs |= (@inbounds fs_in[j]) != 0x00
                                        end
                                        dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, inner_diffusion, pair_rate, g_fl_dot_gw, a_fl_dot_gw, dm_dt =
                                            partitioned_fluid_fluid_pair(
                                                dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, inner_diffusion, pair_rate,
                                                source_i, j, xᵢⱼ, xᵢⱼ², ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, psi_i,
                                                Density, Velocity, ParticleType, SimParticles, own_lo, own_hi,
                                                SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                                Val(FlagKernel), Val(FlagShift), Val(Radial), Val(ScalarSPS),
                                                Val(FuseReferenceForces), Val(FastMath), InvDensity, Pressure, ρ₀⁻¹, cleaning,
                                                pair_signal === nothing ? corrector_output : pair_signal,
                                                vel_rho, owner_i, anchor_i, pair_order,
                                                Val(hoist_alpha_grad), Val(hoist_m0), δvᵢ, ShiftVelocity, inv_W_dx, grad_ρᵢ, DensityGradient,
                                                cp_apply, cp_act_i, cp_li, has_wall_as, g_wl_as, g_fl_dot_gw, a_fl_dot_gw,
                                                interaction_mass, cp_dvi, cp_mi, dm_dt, inv_m₀, inv_cp_mi, ale_ap_i, ale_am_i, cp_p_bulk_i)
                                    end
                                end
                                if walk_bits
                                    pending &= pending - UInt32(1)
                                    j = jlo + Int32(trailing_zeros(pending))
                                else
                                    j += Int32(K)
                                    if j > jhi && rem_lo <= rem_hi
                                        j = rem_lo + lane
                                        jhi = rem_hi
                                        rowcell = rc1
                                        rem_hi = Int32(0)
                                    end
                                end
                            end
                        end
                    end
                end
            else
                for row in neighbor_rows(periodicity, grid, c, s, pair_position(pᵢ), periodic_bounds, source_i)
                    b0, b1, row_local_off = row_active_bricks(grid, nb, row)
                    row_has_fluid_bricks(b0, b1) || continue
                    dx_lo = -x_reach(grid)
                    dx_hi = x_reach(grid)
                    if use_clip
                        dx_lo, dx_hi = spherical_row_xbounds(grid, row, relᵢ, s, SimKernel.H, H², SimKernel.H⁻¹, δ_ov)
                        dx_lo > dx_hi && continue
                    end
                    jlo0, jhi0, rc0 = use_clip ?
                        row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(true), Val(1)) :
                        row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false), Val(1))
                    jlo1, jhi1, rc1 = max_row_piece(grid) > Int32(0) ?
                        (use_clip ?
                            row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(true), Val(1)) :
                            row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false), Val(1))) :
                        (Int32(1), Int32(0), Int32(0))
                    has0 = jlo0 <= jhi0
                    has1 = jlo1 <= jhi1
                    if has0 | has1
                        jlo = has0 ? jlo0 : jlo1
                        jhi = has0 ? jhi0 : jhi1
                        rowcell = has0 ? rc0 : rc1
                        rem_lo = (has0 & has1) ? jlo1 : Int32(1)
                        rem_hi = (has0 & has1) ? jhi1 : Int32(0)
                        walk_bits = ShortRowBitWalk && (max_row_piece(grid) == Int32(0)) && K <= 32 && 32 % K == 0 && jhi - jlo < 32
                        pending = UInt32(0)
                        j = jlo + lane
                        if walk_bits
                            pending = (typemax(UInt32) ÷ ((UInt32(1) << K) - UInt32(1))) << lane
                            j = jlo + Int32(trailing_zeros(pending))
                        elseif j > jhi && rem_lo <= rem_hi
                            j = rem_lo + lane
                            jhi = rem_hi
                            rowcell = rc1
                            rem_hi = Int32(0)
                        end
                        while j <= jhi
                            if j != source_i && (!FrozenParticles || ParticleType[j] != Frozen)
                                xᵢⱼ  = pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                                xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                                if xᵢⱼ² <= H²
                                    if fs_in !== nothing
                                        near_fs |= (@inbounds fs_in[j]) != 0x00
                                    end
                                    dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, inner_diffusion, pair_rate, g_fl_dot_gw, a_fl_dot_gw, dm_dt =
                                        partitioned_fluid_fluid_pair(
                                            dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, inner_diffusion, pair_rate,
                                            source_i, j, xᵢⱼ, xᵢⱼ², ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, psi_i,
                                            Density, Velocity, ParticleType, SimParticles, own_lo, own_hi,
                                            SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                            Val(FlagKernel), Val(FlagShift), Val(Radial), Val(ScalarSPS),
                                            Val(FuseReferenceForces), Val(FastMath), InvDensity, Pressure, ρ₀⁻¹, cleaning,
                                            pair_signal === nothing ? corrector_output : pair_signal,
                                            vel_rho, owner_i, anchor_i, pair_order,
                                            Val(hoist_alpha_grad), Val(hoist_m0), δvᵢ, ShiftVelocity, inv_W_dx, grad_ρᵢ, DensityGradient,
                                            cp_apply, cp_act_i, cp_li, has_wall_as, g_wl_as, g_fl_dot_gw, a_fl_dot_gw,
                                            interaction_mass, cp_dvi, cp_mi, dm_dt, inv_m₀, inv_cp_mi, ale_ap_i, ale_am_i, cp_p_bulk_i)
                                end
                            end
                            if walk_bits
                                pending &= pending - UInt32(1)
                                j = jlo + Int32(trailing_zeros(pending))
                            else
                                j += Int32(K)
                                if j > jhi && rem_lo <= rem_hi
                                    j = rem_lo + lane
                                    jhi = rem_hi
                                    rowcell = rc1
                                    rem_hi = Int32(0)
                                end
                            end
                        end
                    end
                end
            end

            # Pass 2: Fluid–Wall pairs (skipped here if already executed wall-first for SalihBC).
            if !use_salih_as
                dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate, g_wl_as, a_wl_p_as =
                    _partitioned_fluid_wall_pass(
                        dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate, g_wl_as, a_wl_p_as,
                        source_i, pᵢ, vᵢ, ρᵢ, ρᵢ⁻¹, Pᵢ, psi_i, c, own_lo, own_hi, owner_i, anchor_i,
                        relᵢ, lzᵢ, rel_ok, nb, lane, s, H², δ_ov, use_clip,
                        Pairs, Density, Velocity, ParticleType, SimParticles, WallCellStart, WallRowMask, CellID, grid,
                        SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                        Val(FlagKernel), Val(FlagShift), Val(K), Val(Radial), Val(ScalarSPS), Val(FrozenParticles),
                        Val(FuseReferenceForces), Val(ShortRowBitWalk),
                        boundary_data, InvDensity, Pressure, interaction_mass, ρ₀⁻¹, cleaning, pair_signal, corrector_output,
                        vel_rho, cell_overflow, periodicity, periodic_bounds, pair_order, boundary_visc_factor,
                        predictor_output, δvᵢ, inv_W_dx, cp_apply, cp_act_i, cp_li, false, cp_dvi, cp_mi,
                        Val(hoist_alpha_grad), Val(hoist_m0))
            end
        end
    end

    if K > 1
        if cleaning !== nothing
            divergence_sum = lanes_sum(divergence_sum, Val(K))
        end
        if SimDensityDiffusion isa AbstractFourtakasDiffusion
            inner_diffusion = lanes_sum(inner_diffusion, Val(K))
            diffusion_blocked = lanes_sum(diffusion_blocked ? one(T) : zero(T), Val(K)) > zero(T)
        end
        dρdt = lanes_sum(dρdt, Val(K))
        acc  = lanes_sum(acc, Val(K))
        if cp_apply !== nothing && cp_apply.use_ale isa Val{:conservative_ale}
            dm_dt = lanes_sum(dm_dt, Val(K))
        end
        if FlagKernel
            Wsum  = lanes_sum(Wsum, Val(K))
            ∇Wsum = lanes_sum(∇Wsum, Val(K))
        end
        if FlagShift !== false || TIC
            ∇C = lanes_sum(∇C, Val(K))
        end
        if FlagShift === true
            ∇r = lanes_sum(∇r, Val(K))
        end
        if fs_in !== nothing
            near_fs = lanes_sum(near_fs ? Int32(1) : Int32(0), Val(K)) > Int32(0)
        end
        if use_salih_as
            g_fl_dot_gw = lanes_sum(g_fl_dot_gw, Val(K))
            a_fl_dot_gw = lanes_sum(a_fl_dot_gw, Val(K))
        end
    end

    pred_ov = zero(T)
    corr_v2 = zero(T)
    corr_a2 = zero(T)
    corr_d2 = zero(T)
    corr_ov = zero(T)
    @inbounds if valid & (lane == Int32(0))
        out_i = InplaceTargets ? source_i : i
        type_out = FrozenParticles ? ParticleType[source_i] : Fluid
        in_fs_zone = false
        if fs_out !== nothing && type_out == Fluid && (∇C isa _FreeSurfaceShiftAcc)
            is_fs = _sym_trace(∇C.B) < (D == 2 ? T(1.7) : T(2.75))
            fs_out[out_i] = UInt8(is_fs)
            in_fs_zone = is_fs | near_fs
        end
        if use_salih_as && has_wall_as && type_out == Fluid
            acc += salih_anti_stick_accel_proj(aw_g_as, a_fl_dot_gw, g_fl_dot_gw, gw2_as, g_wl_as)
        end
        acc = _finish_pressure(acc, ∇C, tic_active, tic_P, tic_inv_rho, Val(FlagShift), Val(TIC), boundary_data, SimKernel.h, in_fs_zone)
        if cleaning !== nothing
            density_i = Density[source_i]
            pressure_i = EquationOfStateGamma7(density_i, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            cleaning_derivative!(cleaning, out_i, type_out, divergence_sum, pressure_i, density_i, c₀, SimKernel.h)
            predictor_output === nothing || cleaning_predict!(cleaning, out_i, type_out, step_dt(step))
        end
        if SimDensityDiffusion isa AbstractFourtakasDiffusion && !diffusion_blocked
            dρdt += inner_diffusion
        end
        if hoist_alpha_grad
            scale = hoist_m0 ? (m₀ * SimKernel.αD_grad) : SimKernel.αD_grad
            dρdt *= scale
            acc *= scale
        end
        if _flag_bool(include_gravity)
            acc += ConstructGravitySVector(acc, SimConstants.g * GravityFactorValue(T, type_out))
        end
        if cp_apply !== nothing && cp_apply.dm_dt !== nothing
            cp_apply.dm_dt[out_i] = dm_dt
        end
        if cp_apply !== nothing && cp_apply.use_ale isa Val{:conservative_ale}
            dρdt += dm_dt * cp_rho_over_m
        end
        if cp_apply !== nothing && cp_apply.volume_rate !== nothing
            dρdt += cp_apply.volume_rate[1]
        end
        known_dm = (cp_apply !== nothing && cp_apply.use_ale isa Val{:conservative_ale}) ? dm_dt : nothing
        grad_c = (FlagShift !== false) ? _finalize_shift_grad(∇C, Val(FlagShift), in_fs_zone) : nothing
        acc, pred_ov = predict_after_gather_overflow!(predictor_output, out_i, acc, dρdt, step, SimConstants, FrozenParticles ? nothing : Val(Fluid), nothing, nothing, nothing, grad_c, known_dm)
        if corrector_output !== nothing
            acc, corr_v2, corr_a2, corr_d2, corr_ov = correct_after_gather!(
                corrector_output, out_i, acc, dρdt, step, SimKernel, SimConstants, FrozenParticles ? nothing : Val(Fluid), nothing, nothing, nothing, grad_c, known_dm)
            store_corrector_acc_rate!(Acceleration, dρdtI, out_i, acc, dρdt, corrector_output.store_rate)
        elseif predictor_stores_acc(predictor_output)
            store_acc_rate!(Acceleration, dρdtI, out_i, acc, dρdt)
        end
        if FlagKernel
            Kernel[out_i]         = Wsum
            KernelGradient[out_i] = ∇Wsum
        end
        if FlagShift !== false && !(is_consistent_shifting(Val(FlagShift)) && (predictor_output !== nothing || corrector_output !== nothing))
            ∇Cᵢ[out_i] = grad_c
        end
        if FlagShift === true
            ∇◌rᵢ[out_i] = ∇r
        end
    end
    block_update_cell_overflow!(predictor_cell_overflow(predictor_output), pred_ov, Int32(2))
    store_corrector_block_stats!(corrector_output, corr_v2, corr_a2, corr_d2, pair_rate, corr_ov, nothing)
    store_pair_signal!(pair_signal, pair_rate)
    return nothing
end

function partitioned_wall_interaction_kernel!(dρdtI, Acceleration, Kernel, KernelGradient, ∇Cᵢ, ∇◌rᵢ,
                                              Pairs, Position, Density,
                                              Velocity::AbstractVector{SVector{D, T}}, ParticleType, SimParticles,
                                              FluidCellStart, WallCellStart, n_fluid_dev, CellID, gridarg, step,
                                              SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                              ::Val{FlagKernel}, ::Val{FlagShift}, ::Val{BoundaryForces}, ::Val{K},
                                              boundary_data, InvDensity, Pressure, n::Int32,
                                              ::Val{Radial}, ::Val{ScalarSPS}, ::Val{FrozenParticles}, include_gravity,
                                              interaction_mass, ρ₀⁻¹, predictor_output, ::Val{FuseReferenceForces},
                                              cleaning, pair_signal, pair_block_offset,
                                              ::Val{SkipWallWall},
                                              vel_rho = nothing, cell_overflow = nothing,
                                              ::Val{SphClip} = Val(false),
                                              periodicity = nothing, periodic_bounds = nothing,
                                              target_indices = nothing, pair_order = nothing,
                                              boundary_visc_factor::T = SimViscosity isa ArtificialViscosityLike ? T(SimViscosity.boundary_factor) : one(T),
                                              ::Val{NativeRigid} = Val(false),
                                              corrector_output = nothing,
                                              ::Val{InplaceTargets} = Val(false)) where {D, T, FlagKernel, FlagShift, BoundaryForces, K, Radial, ScalarSPS, FrozenParticles, FuseReferenceForces, SkipWallWall, SphClip, NativeRigid, InplaceTargets}
    step_active(step) || return nothing
    grid = load_grid(gridarg)
    t    = thread_index()
    if predictor_output !== nothing && t == Int32(1)
        signal = get(predictor_output, :reset_signal, nothing)
        signal === nothing || (@inbounds signal[1] = zero(eltype(signal)))
    end
    w    = (t - Int32(1)) ÷ Int32(K) + Int32(1)
    lane = (t - Int32(1)) % Int32(K)
    if InplaceTargets && target_indices !== nothing
        i = w
        valid = w <= (length(target_indices) % Int32)
    else
        n    = step_particle_count(step, n)
        nf   = @inbounds n_fluid_dev[1]
        i    = nf + w
        valid = i <= n
    end

    (; m₀, c₀, ρ₀, BackgroundPressure) = SimConstants
    (; h⁻¹, H²) = SimKernel
    s = cell_size(grid, SimKernel.H)
    use_clip = SphClip && periodicity === nothing && cell_overflow !== nothing
    δ_ov = use_clip ? (is_accepted_gather_overflow(predictor_output) ?
        load_cell_overflow_accepted(cell_overflow, T) :
        load_cell_overflow(cell_overflow, T)) : zero(T)

    dρdt = zero(T)
    divergence_sum = zero(T)
    diffusion_blocked = false
    pair_rate = zero(T)
    acc   = zero(SVector{D, T})
    Wsum  = zero(T)
    ∇Wsum = zero(SVector{D, T})
    ∇C    = zero(SVector{D, T})
    ∇r    = zero(T)
    source_i = i

    @inbounds if valid
        source_i = target_indices === nothing ? i : target_indices[i]
        typeᵢ = ParticleType[source_i]
        slotᵢ = boundary_slot(boundary_data, ParticleType, source_i)
        # Under ClonedPressureBoundary (UpdatedMDBC / DBCPlus) with
        # BoundaryForces = false, Fixed wall densities are overwritten before
        # every gather, Fixed walls do not move, and Fixed–Fluid pair signals
        # are already accumulated symmetrically by the fluid kernel.
        skip_cloned_fixed = boundary_data !== nothing && !BoundaryForces &&
            !FlagKernel && (FlagShift === false || is_concentration_shifting(Val(FlagShift))) &&
            cleaning === nothing && typeᵢ == Fixed
        if (!FrozenParticles || typeᵢ != Frozen) && !skip_cloned_fixed && boundary_enabled(boundary_data, slotᵢ)
            pᵢ = load_pair_point(Pairs, source_i)
            Pᵢ_packed = zero(T)
            if vel_rho isa AbstractVector{VelRhoP{2, Float32}} && boundary_data === nothing
                vrᵢ = load_vel_rho(vel_rho, source_i)
                vᵢ, ρᵢ, Pᵢ_packed = vrᵢ.vel, vrᵢ.rho, vrᵢ.p
                viscous_vᵢ = vᵢ
            elseif vel_rho !== nothing && boundary_data === nothing
                vᵢ, ρᵢ = load_neighbor_vel_rho(vel_rho, Velocity, Density, source_i)
                viscous_vᵢ = vᵢ
            else
                vᵢ = boundary_velocity(boundary_data, Velocity, ParticleType, source_i, slotᵢ)
                viscous_vᵢ = boundary_viscous_velocity(boundary_data, Velocity, ParticleType, source_i, slotᵢ)
                ρᵢ = Density[source_i]
            end
            c = pair_cell(pᵢ, CellID, source_i)
            relᵢ = use_clip ? pair_rel(pᵢ, c, grid, s) : zero(SVector{D, T})
            nb = row_neighborhood(grid, c)

            if SkipWallWall
                # Fast wall-fluid-only continuity path (zero wall-wall visits).
                for row in neighbor_rows(periodicity, grid, c, s, pair_position(pᵢ), periodic_bounds, source_i)
                    b0, b1, row_local_off = row_active_bricks(grid, nb, row)
                    row_has_fluid_bricks(b0, b1) || continue
                    dx_lo = -x_reach(grid)
                    dx_hi = x_reach(grid)
                    if use_clip
                        dx_lo, dx_hi = spherical_row_xbounds(grid, row, relᵢ, s, SimKernel.H, H², SimKernel.H⁻¹, δ_ov)
                        dx_lo > dx_hi && continue
                    end
                    jlo0, jhi0, rc0 = use_clip ?
                        row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(true), Val(1)) :
                        row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false), Val(1))
                    jlo1, jhi1, rc1 = max_row_piece(grid) > Int32(0) ?
                        (use_clip ?
                            row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(true), Val(1)) :
                            row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false), Val(1))) :
                        (Int32(1), Int32(0), Int32(0))
                    has0 = jlo0 <= jhi0
                    has1 = jlo1 <= jhi1
                    if has0 | has1
                        j = (has0 ? jlo0 : jlo1) + lane
                        jhi = has0 ? jhi0 : jhi1
                        rowcell = has0 ? rc0 : rc1
                        rem_lo = (has0 & has1) ? jlo1 : Int32(1)
                        rem_hi = (has0 & has1) ? jhi1 : Int32(0)
                        if j > jhi && rem_lo <= rem_hi
                            j = rem_lo + lane
                            jhi = rem_hi
                            rowcell = rc1
                            rem_hi = Int32(0)
                        end
                        while j <= jhi
                            if !FrozenParticles || ParticleType[j] != Frozen
                                xᵢⱼ  = pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                                xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                                if xᵢⱼ² <= H²
                                    dᵢⱼ = CUDA.sqrt(xᵢⱼ²)
                                    q   = dᵢⱼ * h⁻¹
                                    vⱼ, ρⱼ = load_neighbor_vel_rho(vel_rho, Velocity, Density, j)
                                    ρⱼ⁻¹ = interaction_inverse_density(InvDensity, j, ρⱼ)
                                    vᵢⱼ = vᵢ - vⱼ
                                    radial_grad_w = (Radial || FuseReferenceForces) && SPHKernels.has_radial_gradient(SimKernel)
                                    v_dot_x_w = (pair_signal !== nothing || corrector_output !== nothing || radial_grad_w) ? dot(vᵢⱼ, xᵢⱼ) : zero(T)
                                    if pair_signal !== nothing || corrector_output !== nothing
                                        pair_rate = max(pair_rate, v_dot_x_w / (xᵢⱼ² + SimKernel.η²))
                                    end
                                    if radial_grad_w
                                        radial_factor = SPHKernels.radial_gradient_factor(SimKernel, q, dᵢⱼ)
                                        dρdt += ρᵢ * (m₀ * ρⱼ⁻¹) * (radial_factor * v_dot_x_w)
                                    else
                                        ∇ᵢWᵢⱼ = ∇Wᵢⱼ(SimKernel, q, xᵢⱼ, dᵢⱼ)
                                        dρdt += ρᵢ * (m₀ * ρⱼ⁻¹) * dot(vᵢⱼ, ∇ᵢWᵢⱼ)
                                    end
                                end
                            end
                            j += Int32(K)
                            if j > jhi && rem_lo <= rem_hi
                                j = rem_lo + lane
                                jhi = rem_hi
                                rowcell = rc1
                                rem_hi = Int32(0)
                            end
                        end
                    end
                end
            else
                # Full wall target (BoundaryForces, Floating, FlagKernel, FlagShift, or moving walls):
                # pass 0 scans FluidCellStart, pass 1 scans WallStart (one shared loop body).
                WallStart = resolve_wall_cell_start(WallCellStart, grid)
                offsets = contact_offsets(boundary_data)
                ρᵢ⁻¹ = interaction_inverse_density(InvDensity, source_i, ρᵢ)
                wallᵢ = is_wall(typeᵢ)
                MLᵢ = MotionLimiterValue(T, typeᵢ)
                forces = BoundaryForces | (MLᵢ != zero(T)) | (typeᵢ == Floating)
                Pᵢ = forces ? ((vel_rho isa AbstractVector{VelRhoP{2, Float32}} && boundary_data === nothing) ?
                    Pᵢ_packed : interaction_pressure(Pressure, source_i, ρᵢ, typeᵢ, c₀, ρ₀, boundary_data, ρ₀⁻¹, BackgroundPressure)) : zero(T)
                psi_i = cleaning_psi(cleaning, source_i, typeᵢ, T)
                own_lo = WallStart[c] + Int32(1)
                own_hi = WallStart[c + Int32(1)]
                owner_i = pair_order === nothing ? source_i : pair_order.owners[source_i]
                anchor_i = pair_order === nothing ? c : pair_order.cells[source_i]

                for row in neighbor_rows(periodicity, grid, c, s, pair_position(pᵢ), periodic_bounds, source_i)
                    b0, b1, row_local_off = row_active_bricks(grid, nb, row)
                    (b0 | b1) == Int32(0) && continue
                    dx_lo = -x_reach(grid)
                    dx_hi = x_reach(grid)
                    if use_clip
                        dx_lo, dx_hi = spherical_row_xbounds(grid, row, relᵢ, s, SimKernel.H, H², SimKernel.H⁻¹, δ_ov)
                        dx_lo > dx_hi && continue
                    end
                    skip_salih_wall_pass = !(FlagKernel || FlagShift === true) && salih_anti_stick_enabled(boundary_data)
                    for pass in Int32(0):Int32(1)
                        is_fluid_pass = pass == Int32(0)
                        (NativeRigid || skip_salih_wall_pass) && !is_fluid_pass && continue
                        (is_fluid_pass ? row_has_fluid_bricks(b0, b1) : row_has_wall_bricks(b0, b1)) || continue
                        jlo0, jhi0, rc0 = if use_clip
                            is_fluid_pass ?
                                row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(true), Val(1)) :
                                row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(true), Val(2))
                        else
                            is_fluid_pass ?
                                row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false), Val(1)) :
                                row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false), Val(2))
                        end
                        jlo1, jhi1, rc1 = if max_row_piece(grid) > Int32(0)
                            if use_clip
                                is_fluid_pass ?
                                    row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(true), Val(1)) :
                                    row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(true), Val(2))
                            else
                                is_fluid_pass ?
                                    row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false), Val(1)) :
                                    row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false), Val(2))
                            end
                        else
                            (Int32(1), Int32(0), Int32(0))
                        end
                        if !is_fluid_pass && FrozenParticles
                            wfz = WallStart[Int32(2)] + Int32(1)
                            jlo0 = max(jlo0, wfz)
                            jlo1 = max(jlo1, wfz)
                        end
                        has0 = jlo0 <= jhi0
                        has1 = jlo1 <= jhi1
                        (has0 | has1) || continue
                        j = (has0 ? jlo0 : jlo1) + lane
                        jhi = has0 ? jhi0 : jhi1
                        rowcell = has0 ? rc0 : rc1
                        rem_lo = (has0 & has1) ? jlo1 : Int32(1)
                        rem_hi = (has0 & has1) ? jhi1 : Int32(0)
                        if j > jhi && rem_lo <= rem_hi
                            j = rem_lo + lane
                            jhi = rem_hi
                            rowcell = rc1
                            rem_hi = Int32(0)
                        end
                        while j <= jhi
                            if is_fluid_pass || j != source_i
                                typeⱼ = is_fluid_pass ? (FrozenParticles ? ParticleType[j] : Fluid) : ParticleType[j]
                                if !FrozenParticles || typeⱼ != Frozen
                                    xᵢⱼ  = pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                                    xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                                    if xᵢⱼ² <= H²
                                        slotⱼ = is_fluid_pass ? Int32(0) : boundary_slot(boundary_data, ParticleType, j)
                                        wallⱼ = is_fluid_pass ? false : is_wall(typeⱼ)
                                        skip_solid_pair = !is_fluid_pass && boundary_data !== nothing &&
                                            (typeᵢ == Floating || typeⱼ == Floating)
                                        if boundary_enabled(boundary_data, slotⱼ) && !skip_solid_pair
                                            dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate =
                                                partitioned_general_pair(
                                                    dρdt, acc, Wsum, ∇Wsum, ∇C, ∇r, divergence_sum, diffusion_blocked, pair_rate,
                                                    source_i, j, typeᵢ, wallᵢ, MLᵢ, slotᵢ, forces, typeⱼ, wallⱼ, slotⱼ, xᵢⱼ, xᵢⱼ²,
                                                    ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, viscous_vᵢ, psi_i, c, CellID, own_lo, own_hi, !is_fluid_pass,
                                                    Density, Velocity, ParticleType, SimParticles,
                                                    SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                                    Val(FlagKernel), Val(FlagShift), Val(Radial), Val(ScalarSPS),
                                                    Val(FuseReferenceForces), boundary_data, offsets, InvDensity, Pressure,
                                                    interaction_mass, ρ₀⁻¹, cleaning,
                                                    pair_signal === nothing ? corrector_output : pair_signal, vel_rho,
                                                    owner_i, anchor_i, pair_order, boundary_visc_factor)
                                        end
                                    end
                                end
                            end
                            j += Int32(K)
                            if j > jhi && rem_lo <= rem_hi
                                j = rem_lo + lane
                                jhi = rem_hi
                                rowcell = rc1
                                rem_hi = Int32(0)
                            end
                        end
                    end
                end
            end
        end
    end

    if K > 1
        dρdt = lanes_sum(dρdt, Val(K))
        if !SkipWallWall
            acc = lanes_sum(acc, Val(K))
            if FlagKernel
                Wsum  = lanes_sum(Wsum, Val(K))
                ∇Wsum = lanes_sum(∇Wsum, Val(K))
            end
            if FlagShift !== false
                ∇C = lanes_sum(∇C, Val(K))
            end
            if FlagShift === true
                ∇r = lanes_sum(∇r, Val(K))
            end
        end
    end

    pred_ov = zero(T)
    corr_v2 = zero(T)
    corr_a2 = zero(T)
    corr_d2 = zero(T)
    corr_ov = zero(T)
    @inbounds if valid & (lane == Int32(0))
        out_i = InplaceTargets ? source_i : i
        if cleaning !== nothing
            density_i = Density[source_i]
            pressure_i = EquationOfStateGamma7(density_i, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            cleaning_derivative!(cleaning, out_i, ParticleType[source_i], zero(T), pressure_i, density_i, c₀, SimKernel.h)
            predictor_output === nothing || cleaning_predict!(cleaning, out_i, ParticleType[source_i], step_dt(step))
        end
        if _flag_bool(include_gravity)
            acc += ConstructGravitySVector(acc, SimConstants.g * GravityFactorValue(T, ParticleType[source_i]))
        end
        acc, pred_ov = predict_after_gather_overflow!(predictor_output, out_i, acc, dρdt, step, SimConstants)
        if corrector_output !== nothing
            acc, corr_v2, corr_a2, corr_d2, corr_ov = correct_after_gather!(
                corrector_output, out_i, acc, dρdt, step, SimKernel, SimConstants)
            store_corrector_acc_rate!(Acceleration, dρdtI, out_i, acc, dρdt, corrector_output.store_rate)
        elseif predictor_stores_acc(predictor_output)
            store_acc_rate!(Acceleration, dρdtI, out_i, acc, dρdt)
        end
        if FlagKernel
            Kernel[out_i]         = Wsum
            KernelGradient[out_i] = ∇Wsum
        end
        if FlagShift !== false
            ∇Cᵢ[out_i] = ∇C
        end
        if FlagShift === true
            ∇◌rᵢ[out_i] = ∇r
        end
    end
    block_update_cell_overflow!(predictor_cell_overflow(predictor_output), pred_ov, Int32(2))
    store_corrector_block_stats!(corrector_output, corr_v2, corr_a2, corr_d2, pair_rate, corr_ov, pair_block_offset)
    store_pair_signal!(pair_signal, pair_rate, pair_block_offset)
    return nothing
end

@inline stationary_wall_predict!(::Nothing, i, rate, step, constants, ::Val{FrozenParticles}) where {FrozenParticles} = nothing
@inline predictor_stores_acc(::Nothing) = true
@inline predictor_stores_acc(out) = !(get(out, :store_acc, Val(true)) isa Val{false})
@inline is_accepted_gather_overflow(::Nothing) = false
@inline is_accepted_gather_overflow(out) = !(get(out, :rk4_stage, nothing) isa Union{Val{2}, Val{3}})

@inline function stationary_wall_predict!(out, i, rate_in, step, constants, ::Val{FrozenParticles}) where {FrozenParticles}
    T = eltype(out.source_density)
    rate = convert(T, rate_in)
    (; ρ₀, c₀, BackgroundPressure) = constants
    ρ₀⁻¹ = inv(ρ₀)
    rk4_stage = get(out, :rk4_stage, nothing)
    @inbounds begin
        if FrozenParticles && out.types[i] == Frozen
            if rk4_stage isa Val{1}
                out.rho_sum[i] = zero(T)
            end
            ρ = out.source_vel_rho !== nothing ? load_vel_rho(out.source_vel_rho, i).rho : out.source_density[i]
            if out.vel_rho isa AbstractVector{VelRhoP{2, Float32}}
                store_vel_rho_state!(out.vel_rho, i, zero(eltype(out.velocity)), ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
            else
                out.density[i] = ρ
            end
            store_inverse_density!(out.inverse_density, i, ρ)
            store_pressure!(out.pressure, i, EquationOfStateGamma7(ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure))
            return nothing
        end
        ρ_old = out.source_vel_rho !== nothing ? load_vel_rho(out.source_vel_rho, i).rho : out.source_density[i]
        dt = step_dt(step)
        if rk4_stage isa Val{1}
            out.rho_sum[i] = (one(T) / T(6)) * rate
            α_dt = dt / T(2)
        elseif rk4_stage isa Val{2}
            out.rho_sum[i] += (one(T) / T(3)) * rate
            α_dt = dt / T(2)
        elseif rk4_stage isa Val{3}
            out.rho_sum[i] += (one(T) / T(3)) * rate
            α_dt = dt
        else
            α_dt = dt / T(2)
        end
        ρ = limit_density(ρ_old + rate * α_dt, ρ₀, zero(T))
        if out.vel_rho isa AbstractVector{VelRhoP{2, Float32}}
            store_vel_rho_state!(out.vel_rho, i, zero(eltype(out.velocity)), ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
        else
            out.density[i] = ρ
        end
        if !(out.reuse_predictors isa Val{true})
            store_vec!(out.position, i, load_vec(out.source_position, i))
            if !(out.vel_rho isa AbstractVector{VelRhoP{2, Float32}})
                store_vec!(out.velocity, i, zero(eltype(out.velocity)))
            end
        end
        if out.pos_cells !== nothing
            store_pos_cell!(out.pos_cells, i, load_vec(out.source_position, i), out.cell_ids, out.grid, out.H)
        end
        store_inverse_density!(out.inverse_density, i, ρ)
        store_pressure!(out.pressure, i, EquationOfStateGamma7(ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure))
    end
    return nothing
end

@inline stationary_wall_correct!(::Nothing, i, rate, step, constants, ::Val{FrozenParticles}) where {FrozenParticles} = nothing
@inline function stationary_wall_correct!(out, i, rate_in, step, constants, ::Val{FrozenParticles}) where {FrozenParticles}
    T = eltype(out.density)
    rate = convert(T, rate_in)
    dt = step_dt(step)
    (; ρ₀, c₀, BackgroundPressure) = constants
    ρ₀⁻¹ = inv(ρ₀)
    @inbounds begin
        if FrozenParticles && out.types[i] == Frozen
            ρ = out.vel_rho !== nothing ? load_vel_rho(out.vel_rho, i).rho : out.density[i]
            store_inverse_density!(out.next_inverse_density, i, ρ)
            if out.next_pressure !== nothing
                store_pressure!(out.next_pressure, i, EquationOfStateGamma7(ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure))
            end
            return nothing
        end
        ρ_old = out.vel_rho !== nothing ? load_vel_rho(out.vel_rho, i).rho : out.density[i]
        if get(out, :rk4_final, Val(false)) isa Val{true}
            r_avg = out.rho_sum[i] + (one(T) / T(6)) * rate
            ρ = limit_density(ρ_old + dt * r_avg, ρ₀, zero(T))
        else
            ρ_half = out.vel_rho_half !== nothing ? load_vel_rho(out.vel_rho_half, i).rho : out.density_half[i]
            epsi = -divide_by_density(rate, out.inverse_density, i, ρ_half) * dt
            ρ = limit_density(ρ_old * ((T(2) - epsi) / (T(2) + epsi)), ρ₀, zero(T))
        end
        if out.vel_rho isa AbstractVector{VelRhoP{2, Float32}}
            store_vel_rho_state!(out.vel_rho, i, zero(eltype(out.velocity)), ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure)
        else
            out.density[i] = ρ
        end
        store_inverse_density!(out.next_inverse_density, i, ρ)
        if out.next_pressure !== nothing
            store_pressure!(out.next_pressure, i, EquationOfStateGamma7(ρ, c₀, ρ₀, ρ₀⁻¹, BackgroundPressure))
        end
    end
    return nothing
end

# Single-kernel Fluid/Wall specialized dispatch for partitioned stationary walls
# with `GPUBoundaryForces = false`: blocks `1:fluid_blocks` execute pure-Fluid
# targets (compile-time `forces = true`, skipping wall-empty cells/rows via the
# per-cell `WallRowMask` on dense 2D/3D grids or brick bits on sparse 3D grids),
# while blocks `fluid_blocks+1 : fluid_blocks+wall_blocks` execute stationary
# wall targets scanning only `FluidCellStart` (zero Wall–Wall pairs, zero
# momentum ALU, zero wall block reduction). Eliminates dual-stream fork/join
# overhead while keeping homogeneous Fluid and Wall warps.
function unified_partitioned_interaction_kernel!(
        dρdtI, Acceleration, ∇Cᵢ,
        Pairs, Position, Density,
        Velocity::AbstractVector{SVector{D, T}}, ParticleType, SimParticles,
        FluidCellStart, WallCellStart, WallRowMask, n_fluid_dev, CellID, gridarg, step,
        SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
        ::Val{FlagShift}, ::Val{K}, InvDensity, Pressure, n::Int32, fluid_blocks::Int32,
        ::Val{Radial}, ::Val{ScalarSPS}, ::Val{FrozenParticles}, include_gravity,
        interaction_mass, ρ₀⁻¹, predictor_output, ::Val{FuseReferenceForces},
        pair_signal, ::Val{ShortRowBitWalk},
        vel_rho = nothing, cell_overflow = nothing,
        ::Val{SphClip} = Val(false), ::Val{FastMath} = Val(false),
        boundary_visc_factor::T = SimViscosity isa ArtificialViscosityLike ? T(SimViscosity.boundary_factor) : one(T),
        corrector_output = nothing,
        ::Val{TIC} = Val(false),
        ShiftVelocity = nothing,
        DensityGradient = nothing,
        FreeSurfaceMasks = nothing,
        fluid_targets = nothing,
        wall_targets = nothing) where {D, T, FlagShift, K, Radial, ScalarSPS, FrozenParticles, FuseReferenceForces, ShortRowBitWalk, SphClip, FastMath, TIC}
    step_active(step) || return nothing
    grid = load_grid(gridarg)
    bid = blockIdx().x
    tid = threadIdx().x
    nf = (fluid_targets === nothing || wall_targets === nothing) ? (@inbounds n_fluid_dev[1]) : Int32(0)

    (; m₀, c₀, ρ₀, BackgroundPressure) = SimConstants
    (; H², h⁻¹) = SimKernel
    s = cell_size(grid, SimKernel.H)
    use_clip = SphClip && cell_overflow !== nothing
    δ_ov = (use_clip && D != 3) ? (is_accepted_gather_overflow(predictor_output) ?
        load_cell_overflow_accepted(cell_overflow, T) :
        load_cell_overflow(cell_overflow, T)) : zero(T)

    if bid <= fluid_blocks
        if predictor_output !== nothing && bid == Int32(1) && tid == Int32(1)
            signal = get(predictor_output, :reset_signal, nothing)
            signal === nothing || (@inbounds signal[1] = zero(eltype(signal)))
        end
        t = (bid - Int32(1)) * blockDim().x + tid
        idx = (t - Int32(1)) ÷ Int32(K) + Int32(1)
        lane = (t - Int32(1)) % Int32(K)
        if fluid_targets === nothing
            i = idx
            valid = i <= nf
        else
            valid = idx <= (length(fluid_targets) % Int32)
            i = valid ? (@inbounds fluid_targets[idx]) : Int32(1)
        end

        dρdt = zero(T)
        inner_diffusion = zero(T)
        diffusion_blocked = false
        pair_rate = zero(T)
        # In 2D, carry `acc` as two scalar floats instead of an 8-byte `SVector{2, Float32}`
        # PHI so LLVM keeps them in native f32 registers without i64 pack/unpack per pair.
        acc_x = zero(T)
        acc_y = zero(T)
        acc = zero(SVector{D, T})
        ∇C = _init_shift_acc(Val(D), T, Val(FlagShift), Val(TIC))
        tic_active = false
        tic_P = zero(T)
        tic_inv_rho = zero(T)
        fs_in = FreeSurfaceMasks === nothing ? nothing : FreeSurfaceMasks[1]
        fs_out = FreeSurfaceMasks === nothing ? nothing : FreeSurfaceMasks[2]
        near_fs = false
        hoist_alpha_grad = (FlagShift === false) && !TIC && (SimKernel isa SPHKernelInstance{<:WendlandC2}) &&
            (Radial || (FuseReferenceForces && !(SimViscosity isa ZeroViscosity))) &&
            (SimViscosity isa Union{ZeroViscosity, ArtificialViscosityLike, LaminarLike}) &&
            (SimDensityDiffusion isa Union{ZeroDensityDiffusion, ZeroGravityLinearDensityDiffusion, LinearDensityDiffusion, AbstractFourtakasDiffusion, AbstractComplexDiffusion, AntuonoDensityDiffusion})
        hoist_m0 = (D == 2) && hoist_alpha_grad && interaction_mass === nothing &&
            (SimDensityDiffusion isa Union{ZeroDensityDiffusion, ZeroGravityLinearDensityDiffusion, LinearDensityDiffusion, AntuonoDensityDiffusion})
        # In 2D, `unified_partitioned_interaction_kernel!` sits well below the
        # 48-register Ampere bucket, so keeping the already-loaded target state
        # alive across `lanes_sum` avoids reloading (Position, Velocity, Density,
        # CellID, grid) in the fused predictor/corrector epilogue. In 3D, keep
        # live ranges tight so `R=2 + SphClip` stays below the 64-register cliff.
        # Keep target state alive across `lanes_sum` only for lean 2D no-shift/no-TIC
        # gathers; `_FreeSurfaceShiftAcc` (ConsistentShifting / TIC) already carries
        # its own B-matrix and gradient accumulators and must keep live ranges tight.
        reuse_epilogue_state = (D == 2) && (FlagShift === false) && !TIC
        pᵢ_pos = zero(SVector{D, T})
        vᵢ_saved = zero(SVector{D, T})
        ρᵢ_saved = zero(T)
        c_saved = Int32(1)

        @inbounds if valid && (!FrozenParticles || ParticleType[i] != Frozen)
            pᵢ = load_pair_point(Pairs, i)
            vᵢ, ρᵢ, Pᵢ = load_neighbor_vel_rho_p(vel_rho, Velocity, Density, Pressure, i,
                Fluid, c₀, ρ₀, nothing, ρ₀⁻¹, BackgroundPressure)
            δvᵢ = ShiftVelocity !== nothing ? ShiftVelocity[i] : nothing
            grad_ρᵢ = DensityGradient !== nothing ? DensityGradient[i] : nothing
            inv_W_dx = (is_consistent_shifting(Val(FlagShift)) && shifting_repulsion(FlagShift) > 0.0) ?
                inv(Wᵢⱼ(SimKernel, SimConstants.dx * SimKernel.h⁻¹)) : zero(T)
            ρᵢ⁻¹ = interaction_inverse_density(InvDensity, i, ρᵢ)
            if TIC || corrected_pressure_enabled(Val(FlagShift))
                tic_active = true
                tic_P = Pᵢ
                tic_inv_rho = ρᵢ⁻¹
            end
            c = pair_cell(pᵢ, CellID, i)
            if reuse_epilogue_state
                if Pairs === Position
                    pᵢ_pos = pᵢ
                end
                vᵢ_saved = vᵢ
                ρᵢ_saved = ρᵢ
                c_saved = c
            end
            own_lo = FluidCellStart[c] + Int32(1)
            own_hi = FluidCellStart[c + Int32(1)]
            relᵢ, lzᵢ = use_clip ? pair_rel_and_lz(pᵢ, c, grid, s) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? GPUCellGrid._rel_finite(relᵢ) : false
            nb = row_neighborhood(grid, c)

            # Pass 1: Fluid–Fluid pairs only (hoisted dz-plane pruning + localized z-slab overflow in 3D).
            R_g = reach(grid)
            Rx_g = x_reach(grid)
            n1_g = row_stride_y(grid)
            n12_g = row_stride_z(grid)
            dz_lo_g = D == 3 ? -R_g : Int32(0)
            dz_hi_g = D == 3 ? R_g : Int32(0)
            for dz in dz_lo_g:dz_hi_g
                δ_dz = δ_ov
                r_z² = zero(T)
                ok_dz = rel_ok
                if use_clip && D == 3
                    δ_dz = load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(is_accepted_gather_overflow(predictor_output)))
                    r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s, SimKernel.H, δ_dz, dz)
                    if ok_dz && r_z² > H²
                        continue
                    end
                end
                for dy in -R_g:R_g
                    dx_lo = -Rx_g
                    dx_hi = Rx_g
                    if use_clip
                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s, SimKernel.H, H², SimKernel.H⁻¹, δ_dz, dy, r_z², ok_dz)
                        dx_lo > dx_hi && continue
                    end
                    row = CellRow(dy * n1_g + dz * n12_g, dy, dz)
                    b0, b1, row_local_off = row_active_bricks(grid, nb, row, dx_lo, dx_hi)
                    row_has_fluid_bricks(b0, b1) || continue
                    jlo0, jhi0, rc0 = use_clip ?
                        row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(true), Val(1)) :
                        row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false), Val(1))
                    jlo1, jhi1, rc1 = (max_row_piece(grid) > Int32(0) && b1 != Int32(0)) ?
                        (use_clip ?
                            row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(true), Val(1)) :
                            row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false), Val(1))) :
                        (Int32(1), Int32(0), Int32(0))
                    has0 = jlo0 <= jhi0
                    has1 = jlo1 <= jhi1
                    if has0 | has1
                        jlo = has0 ? jlo0 : jlo1
                        jhi = has0 ? jhi0 : jhi1
                        rowcell = has0 ? rc0 : rc1
                        rem_lo = (has0 & has1) ? jlo1 : Int32(1)
                        rem_hi = (has0 & has1) ? jhi1 : Int32(0)
                        walk_bits = ShortRowBitWalk && (max_row_piece(grid) == Int32(0)) && K <= 32 && 32 % K == 0 && jhi - jlo < 32
                        pending = UInt32(0)
                        j = jlo + lane
                        if walk_bits
                            pending = (typemax(UInt32) ÷ ((UInt32(1) << K) - UInt32(1))) << lane
                            j = jlo + Int32(trailing_zeros(pending))
                        elseif j > jhi && rem_lo <= rem_hi
                            j = rem_lo + lane
                            jhi = rem_hi
                            rowcell = rc1
                            rem_hi = Int32(0)
                        end
                        prefetch2 = (D == 2) && !ShortRowBitWalk && !FrozenParticles &&
                            (max_row_piece(grid) == Int32(0)) && (FlagShift === false) && !TIC
                        if prefetch2
                            while j + Int32(K) <= jhi
                                j1 = j
                                j2 = j + Int32(K)
                                x1 = pair_vector(Pairs, pᵢ, j1, rowcell, row, s)
                                x2 = pair_vector(Pairs, pᵢ, j2, rowcell, row, s)
                                r2_1 = dot(x1, x1)
                                r2_2 = dot(x2, x2)
                                if j1 != i && r2_1 <= H²
                                    if fs_in !== nothing
                                        near_fs |= (@inbounds fs_in[j1]) != 0x00
                                    end
                                    dρdt, Δacc, _, _, ∇C, _, _, inner_diffusion, pair_rate =
                                        partitioned_fluid_fluid_pair(
                                            dρdt, zero(SVector{D, T}), zero(T), zero(SVector{D, T}), ∇C, zero(T), zero(T), inner_diffusion, pair_rate,
                                            i, j1, x1, r2_1, ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, zero(T),
                                            Density, Velocity, ParticleType, SimParticles, own_lo, own_hi,
                                            SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                            Val(false), Val(FlagShift), Val(Radial), Val(ScalarSPS),
                                            Val(FuseReferenceForces), Val(FastMath), InvDensity, Pressure, ρ₀⁻¹, nothing,
                                            pair_signal === nothing ? corrector_output : pair_signal,
                                            vel_rho, i, c, nothing, Val(hoist_alpha_grad), Val(hoist_m0),
                                            δvᵢ, ShiftVelocity, inv_W_dx, grad_ρᵢ, DensityGradient)
                                    acc_x += Δacc[1]
                                    acc_y += Δacc[2]
                                end
                                if j2 != i && r2_2 <= H²
                                    if fs_in !== nothing
                                        near_fs |= (@inbounds fs_in[j2]) != 0x00
                                    end
                                    dρdt, Δacc, _, _, ∇C, _, _, inner_diffusion, pair_rate =
                                        partitioned_fluid_fluid_pair(
                                            dρdt, zero(SVector{D, T}), zero(T), zero(SVector{D, T}), ∇C, zero(T), zero(T), inner_diffusion, pair_rate,
                                            i, j2, x2, r2_2, ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, zero(T),
                                            Density, Velocity, ParticleType, SimParticles, own_lo, own_hi,
                                            SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                            Val(false), Val(FlagShift), Val(Radial), Val(ScalarSPS),
                                            Val(FuseReferenceForces), Val(FastMath), InvDensity, Pressure, ρ₀⁻¹, nothing,
                                            pair_signal === nothing ? corrector_output : pair_signal,
                                            vel_rho, i, c, nothing, Val(hoist_alpha_grad), Val(hoist_m0),
                                            δvᵢ, ShiftVelocity, inv_W_dx, grad_ρᵢ, DensityGradient)
                                    acc_x += Δacc[1]
                                    acc_y += Δacc[2]
                                end
                                j += Int32(2 * K)
                            end
                        end
                        while j <= jhi
                            if j != i && (!FrozenParticles || ParticleType[j] != Frozen)
                                xᵢⱼ = pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                                xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                                if xᵢⱼ² <= H²
                                    if fs_in !== nothing
                                        near_fs |= (@inbounds fs_in[j]) != 0x00
                                    end
                                    dρdt, Δacc, _, _, ∇C, _, _, inner_diffusion, pair_rate =
                                        partitioned_fluid_fluid_pair(
                                            dρdt, zero(SVector{D, T}), zero(T), zero(SVector{D, T}), ∇C, zero(T), zero(T), inner_diffusion, pair_rate,
                                            i, j, xᵢⱼ, xᵢⱼ², ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, zero(T),
                                            Density, Velocity, ParticleType, SimParticles, own_lo, own_hi,
                                            SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                            Val(false), Val(FlagShift), Val(Radial), Val(ScalarSPS),
                                            Val(FuseReferenceForces), Val(FastMath), InvDensity, Pressure, ρ₀⁻¹, nothing,
                                            pair_signal === nothing ? corrector_output : pair_signal,
                                            vel_rho, i, c, nothing, Val(hoist_alpha_grad), Val(hoist_m0),
                                            δvᵢ, ShiftVelocity, inv_W_dx, grad_ρᵢ, DensityGradient)
                                    if D == 2
                                        acc_x += Δacc[1]
                                        acc_y += Δacc[2]
                                    else
                                        acc += Δacc
                                    end
                                end
                            end
                            if walk_bits
                                pending &= pending - UInt32(1)
                                j = jlo + Int32(trailing_zeros(pending))
                            else
                                j += Int32(K)
                                if j > jhi && rem_lo <= rem_hi
                                    j = rem_lo + lane
                                    jhi = rem_hi
                                    rowcell = rc1
                                    rem_hi = Int32(0)
                                end
                            end
                        end
                    end
                end
            end

            # Pass 2: Fluid–Wall pairs, skipped completely when WallRowMask[c] == 0.
            if WallRowMask !== nothing
                wmask = WallRowMask[c]
                if wmask != zero(wmask)
                    WallStart = resolve_wall_cell_start(WallCellStart, grid)
                    wfz = FrozenParticles ? (WallStart[Int32(2)] + Int32(1)) : Int32(1)
                    while wmask != zero(wmask)
                        bit = Int32(trailing_zeros(wmask))
                        wmask &= wmask - one(wmask)
                        row = wall_mask_row(grid, bit)
                        dx_lo = -x_reach(grid)
                        dx_hi = x_reach(grid)
                        if use_clip
                            δ_row = D == 3 ? load_slab_overflow(cell_overflow, lzᵢ + row.dz, T, Val(is_accepted_gather_overflow(predictor_output))) : δ_ov
                            dx_lo, dx_hi = spherical_row_xbounds(grid, row, relᵢ, s, SimKernel.H, H², SimKernel.H⁻¹, δ_row)
                            dx_lo > dx_hi && continue
                        end
                        b0, b1, row_local_off = row_active_bricks(grid, nb, row, dx_lo, dx_hi)
                        row_has_wall_bricks(b0, b1) || continue
                        wlo0, whi0, wrc0 = use_clip ?
                            row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(true), Val(2)) :
                            row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false), Val(2))
                        wlo1, whi1, wrc1 = (max_row_piece(grid) > Int32(0) && b1 != Int32(0)) ?
                            (use_clip ?
                                row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(true), Val(2)) :
                                row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false), Val(2))) :
                            (Int32(1), Int32(0), Int32(0))
                        if FrozenParticles
                            wlo0 = max(wlo0, wfz)
                            wlo1 = max(wlo1, wfz)
                        end
                        whas0 = wlo0 <= whi0
                        whas1 = wlo1 <= whi1
                        if whas0 | whas1
                            wlo = whas0 ? wlo0 : wlo1
                            whi = whas0 ? whi0 : whi1
                            rowcell = whas0 ? wrc0 : wrc1
                            wrem_lo = (whas0 & whas1) ? wlo1 : Int32(1)
                            wrem_hi = (whas0 & whas1) ? whi1 : Int32(0)
                            j = wlo + lane
                            if j > whi && wrem_lo <= wrem_hi
                                j = wrem_lo + lane
                                whi = wrem_hi
                                rowcell = wrc1
                                wrem_hi = Int32(0)
                            end
                            while j <= whi
                                typeⱼ = FrozenParticles ? ParticleType[j] : Fixed
                                if !FrozenParticles || typeⱼ != Frozen
                                    xᵢⱼ = pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                                    xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                                    if xᵢⱼ² <= H²
                                        wallⱼ = true
                                        if SimDensityDiffusion isa AbstractFourtakasDiffusion
                                            diffusion_blocked |= !SimDensityDiffusion.full
                                        end
                                        dρdt, Δacc, _, _, ∇C, _, _, diffusion_blocked, pair_rate =
                                            partitioned_general_pair(
                                                dρdt, zero(SVector{D, T}), zero(T), zero(SVector{D, T}), ∇C, zero(T), zero(T), diffusion_blocked, pair_rate,
                                                i, j, Fluid, false, one(T), Int32(0), true, typeⱼ, wallⱼ, Int32(0), xᵢⱼ, xᵢⱼ²,
                                                ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, vᵢ, zero(T), c, CellID, own_lo, own_hi, false,
                                                Density, Velocity, ParticleType, SimParticles,
                                                SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                                Val(false), Val(FlagShift), Val(Radial), Val(ScalarSPS),
                                                Val(FuseReferenceForces), nothing, nothing, InvDensity, Pressure,
                                                interaction_mass, ρ₀⁻¹, nothing,
                                                pair_signal === nothing ? corrector_output : pair_signal, vel_rho,
                                                i, c, nothing, boundary_visc_factor, Val(true), Val(hoist_alpha_grad), Val(hoist_m0),
                                                δvᵢ, inv_W_dx)
                                        if D == 2
                                            acc_x += Δacc[1]
                                            acc_y += Δacc[2]
                                        else
                                            acc += Δacc
                                        end
                                    end
                                end
                                j += Int32(K)
                                if j > whi && wrem_lo <= wrem_hi
                                    j = wrem_lo + lane
                                    whi = wrem_hi
                                    rowcell = wrc1
                                    wrem_hi = Int32(0)
                                end
                            end
                        end
                    end
                end
            else
                WallStart = resolve_wall_cell_start(WallCellStart, grid)
                for row in neighbor_rows(nothing, grid, c, s, pair_position(pᵢ), nothing, i)
                    b0, b1, row_local_off = row_active_bricks(grid, nb, row)
                    row_has_wall_bricks(b0, b1) || continue
                    dx_lo = -x_reach(grid)
                    dx_hi = x_reach(grid)
                    if use_clip
                        δ_row = D == 3 ? load_slab_overflow(cell_overflow, lzᵢ + row.dz, T, Val(is_accepted_gather_overflow(predictor_output))) : δ_ov
                        dx_lo, dx_hi = spherical_row_xbounds(grid, row, relᵢ, s, SimKernel.H, H², SimKernel.H⁻¹, δ_row)
                        dx_lo > dx_hi && continue
                    end
                    wlo0, whi0, wrc0 = use_clip ?
                        row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(true), Val(2)) :
                        row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false), Val(2))
                    wlo1, whi1, wrc1 = max_row_piece(grid) > Int32(0) ?
                        (use_clip ?
                            row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(true), Val(2)) :
                            row_piece_range(grid, WallStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false), Val(2))) :
                        (Int32(1), Int32(0), Int32(0))
                    if FrozenParticles
                        wfz = WallStart[Int32(2)] + Int32(1)
                        wlo0 = max(wlo0, wfz)
                        wlo1 = max(wlo1, wfz)
                    end
                    whas0 = wlo0 <= whi0
                    whas1 = wlo1 <= whi1
                    if whas0 | whas1
                        wlo = whas0 ? wlo0 : wlo1
                        whi = whas0 ? whi0 : whi1
                        rowcell = whas0 ? wrc0 : wrc1
                        wrem_lo = (whas0 & whas1) ? wlo1 : Int32(1)
                        wrem_hi = (whas0 & whas1) ? whi1 : Int32(0)
                        j = wlo + lane
                        if j > whi && wrem_lo <= wrem_hi
                            j = wrem_lo + lane
                            whi = wrem_hi
                            rowcell = wrc1
                            wrem_hi = Int32(0)
                        end
                        while j <= whi
                            typeⱼ = FrozenParticles ? ParticleType[j] : Fixed
                            if !FrozenParticles || typeⱼ != Frozen
                                xᵢⱼ = pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                                xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                                if xᵢⱼ² <= H²
                                    wallⱼ = true
                                    if SimDensityDiffusion isa AbstractFourtakasDiffusion
                                        diffusion_blocked |= !SimDensityDiffusion.full
                                    end
                                    dρdt, Δacc, _, _, ∇C, _, _, diffusion_blocked, pair_rate =
                                        partitioned_general_pair(
                                            dρdt, zero(SVector{D, T}), zero(T), zero(SVector{D, T}), ∇C, zero(T), zero(T), diffusion_blocked, pair_rate,
                                            i, j, Fluid, false, one(T), Int32(0), true, typeⱼ, wallⱼ, Int32(0), xᵢⱼ, xᵢⱼ²,
                                            ρᵢ, ρᵢ⁻¹, Pᵢ, vᵢ, vᵢ, zero(T), c, CellID, own_lo, own_hi, false,
                                            Density, Velocity, ParticleType, SimParticles,
                                            SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                            Val(false), Val(FlagShift), Val(Radial), Val(ScalarSPS),
                                            Val(FuseReferenceForces), nothing, nothing, InvDensity, Pressure,
                                            interaction_mass, ρ₀⁻¹, nothing,
                                            pair_signal === nothing ? corrector_output : pair_signal, vel_rho,
                                            i, c, nothing, boundary_visc_factor, Val(true), Val(hoist_alpha_grad), Val(hoist_m0),
                                            δvᵢ, inv_W_dx)
                                    if D == 2
                                        acc_x += Δacc[1]
                                        acc_y += Δacc[2]
                                    else
                                        acc += Δacc
                                    end
                                end
                            end
                            j += Int32(K)
                            if j > whi && wrem_lo <= wrem_hi
                                j = wrem_lo + lane
                                whi = wrem_hi
                                rowcell = wrc1
                                wrem_hi = Int32(0)
                            end
                        end
                    end
                end
            end
        end

        if D == 2
            acc = SVector{D, T}(acc_x, acc_y)
        end

        if K > 1
            if SimDensityDiffusion isa AbstractFourtakasDiffusion
                inner_diffusion = lanes_sum(inner_diffusion, Val(K))
                diffusion_blocked = lanes_sum(diffusion_blocked ? one(T) : zero(T), Val(K)) > zero(T)
            end
            dρdt = lanes_sum(dρdt, Val(K))
            acc = lanes_sum(acc, Val(K))
            if FlagShift !== false || TIC
                ∇C = lanes_sum(∇C, Val(K))
            end
            if corrector_output !== nothing
                pair_rate = lanes_max(pair_rate, Val(K))
            end
            if fs_in !== nothing
                near_fs = lanes_sum(near_fs ? Int32(1) : Int32(0), Val(K)) > Int32(0)
            end
        end

        pred_ov = zero(T)
        corr_v2 = zero(T)
        corr_a2 = zero(T)
        corr_d2 = zero(T)
        corr_ov = zero(T)
        @inbounds if valid & (lane == Int32(0))
            type_out = FrozenParticles ? ParticleType[i] : Fluid
            in_fs_zone = false
            if fs_out !== nothing && type_out == Fluid && (∇C isa _FreeSurfaceShiftAcc)
                is_fs = _sym_trace(∇C.B) < (D == 2 ? T(1.7) : T(2.75))
                fs_out[i] = UInt8(is_fs)
                in_fs_zone = is_fs | near_fs
            end
            acc = _finish_pressure(acc, ∇C, tic_active, tic_P, tic_inv_rho, Val(FlagShift), Val(TIC), nothing, SimKernel.h, in_fs_zone)
            if SimDensityDiffusion isa AbstractFourtakasDiffusion && !diffusion_blocked
                dρdt += inner_diffusion
            end
            if hoist_alpha_grad
                scale = hoist_m0 ? (m₀ * SimKernel.αD_grad) : SimKernel.αD_grad
                dρdt *= scale
                acc *= scale
            end
            if _flag_bool(include_gravity)
                acc += ConstructGravitySVector(acc, SimConstants.g * GravityFactorValue(T, type_out))
            end
            known_state = reuse_epilogue_state ? (Pairs === Position ? pᵢ_pos : nothing, vᵢ_saved, ρᵢ_saved) : nothing
            known_cell = reuse_epilogue_state ? c_saved : nothing
            known_grid = reuse_epilogue_state ? grid : nothing
            grad_c = (FlagShift !== false) ? _finalize_shift_grad(∇C, Val(FlagShift), in_fs_zone) : nothing
            acc, pred_ov = predict_after_gather_overflow!(predictor_output, i, acc, dρdt, step, SimConstants,
                FrozenParticles ? nothing : Val(Fluid), known_state, known_cell, known_grid, grad_c)
            if corrector_output !== nothing
                acc, corr_v2, corr_a2, corr_d2, corr_ov = correct_after_gather!(
                    corrector_output, i, acc, dρdt, step, SimKernel, SimConstants,
                    FrozenParticles ? nothing : Val(Fluid), known_state, known_cell, known_grid, grad_c)
                store_corrector_acc_rate!(Acceleration, dρdtI, i, acc, dρdt, corrector_output.store_rate)
            elseif predictor_stores_acc(predictor_output)
                store_acc_rate!(Acceleration, dρdtI, i, acc, dρdt)
            end
            if FlagShift !== false && !(is_consistent_shifting(Val(FlagShift)) && (predictor_output !== nothing || corrector_output !== nothing))
                ∇Cᵢ[i] = grad_c
            end
        end
        block_update_cell_overflow!(predictor_cell_overflow(predictor_output), pred_ov, Int32(2), Val(K))
        store_corrector_block_stats!(corrector_output, corr_v2, corr_a2, corr_d2, pair_rate, corr_ov, nothing, Val(K))
        store_pair_signal!(pair_signal, pair_rate)
    else
        # Stationary wall block: scan ONLY FluidCellStart for continuity rate.
        # Zero Wall–Wall pairs, zero momentum ALU, zero wall block reduction,
        # and stationary wall velocity vᵢ = 0 (skipping Velocity[i] loads and
        # hoisting `-(ρᵢ * m₀)` out of the inner neighbor loop).
        wbid = bid - fluid_blocks
        wt = (wbid - Int32(1)) * blockDim().x + tid
        w = (wt - Int32(1)) ÷ Int32(K) + Int32(1)
        lane = (wt - Int32(1)) % Int32(K)
        if wall_targets === nothing
            n_cur = step_particle_count(step, n)
            i = nf + w
            valid = i <= n_cur
        else
            valid = w <= _target_subset_count(wall_targets)
            i = valid ? (@inbounds wall_targets[w]) : Int32(1)
        end
        wall_radial_wendland = (Radial || FuseReferenceForces) && SimKernel isa SPHKernelInstance{<:WendlandC2}
        wall_radial = (Radial || FuseReferenceForces) && SPHKernels.has_radial_gradient(SimKernel)

        dρdt = zero(T)
        wall_active = valid && (!FrozenParticles || (@inbounds ParticleType[i] != Frozen))
        @inbounds if wall_active
            pᵢ = load_pair_point(Pairs, i)
            c = pair_cell(pᵢ, CellID, i)
            relᵢ, lzᵢ = use_clip ? pair_rel_and_lz(pᵢ, c, grid, s) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? GPUCellGrid._rel_finite(relᵢ) : false
            nb = row_neighborhood(grid, c)

            R_w = reach(grid)
            Rx_w = x_reach(grid)
            n1_w = row_stride_y(grid)
            n12_w = row_stride_z(grid)
            dz_lo_w = D == 3 ? -R_w : Int32(0)
            dz_hi_w = D == 3 ? R_w : Int32(0)
            for dz in dz_lo_w:dz_hi_w
                δ_dz = δ_ov
                r_z² = zero(T)
                ok_dz = rel_ok
                if use_clip && D == 3
                    δ_dz = load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(is_accepted_gather_overflow(predictor_output)))
                    r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s, SimKernel.H, δ_dz, dz)
                    if ok_dz && r_z² > H²
                        continue
                    end
                end
                for dy in -R_w:R_w
                    dx_lo = -Rx_w
                    dx_hi = Rx_w
                    if use_clip
                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s, SimKernel.H, H², SimKernel.H⁻¹, δ_dz, dy, r_z², ok_dz)
                        dx_lo > dx_hi && continue
                    end
                    row = CellRow(dy * n1_w + dz * n12_w, dy, dz)
                    b0, b1, row_local_off = row_active_bricks(grid, nb, row, dx_lo, dx_hi)
                    row_has_fluid_bricks(b0, b1) || continue
                    jlo0, jhi0, rc0 = use_clip ?
                        row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(true), Val(1)) :
                        row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false), Val(1))
                    jlo1, jhi1, rc1 = (max_row_piece(grid) > Int32(0) && b1 != Int32(0)) ?
                        (use_clip ?
                            row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(true), Val(1)) :
                            row_piece_range(grid, FluidCellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false), Val(1))) :
                        (Int32(1), Int32(0), Int32(0))
                    has0 = jlo0 <= jhi0
                    has1 = jlo1 <= jhi1
                    if has0 | has1
                        j = (has0 ? jlo0 : jlo1) + lane
                        jhi = has0 ? jhi0 : jhi1
                        rowcell = has0 ? rc0 : rc1
                        rem_lo = (has0 & has1) ? jlo1 : Int32(1)
                        rem_hi = (has0 & has1) ? jhi1 : Int32(0)
                        if j > jhi && rem_lo <= rem_hi
                            j = rem_lo + lane
                            jhi = rem_hi
                            rowcell = rc1
                            rem_hi = Int32(0)
                        end
                        while j <= jhi
                            if !FrozenParticles || ParticleType[j] != Frozen
                                xᵢⱼ = pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                                xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                                if xᵢⱼ² <= H²
                                    dᵢⱼ = CUDA.sqrt(xᵢⱼ²)
                                    q = dᵢⱼ * h⁻¹
                                    vⱼ, ρⱼ = load_neighbor_vel_rho(vel_rho, Velocity, Density, j)
                                    ρⱼ⁻¹ = interaction_inverse_density(InvDensity, j, ρⱼ)
                                    if wall_radial_wendland
                                        qₘ₂ = q - T(2)
                                        dρdt += ρⱼ⁻¹ * ((qₘ₂ * qₘ₂ * qₘ₂) * dot(vⱼ, xᵢⱼ))
                                    elseif wall_radial
                                        radial_factor = SPHKernels.radial_gradient_factor(SimKernel, q, dᵢⱼ)
                                        dρdt += ρⱼ⁻¹ * (radial_factor * dot(vⱼ, xᵢⱼ))
                                    else
                                        ∇ᵢWᵢⱼ = ∇Wᵢⱼ(SimKernel, q, xᵢⱼ, dᵢⱼ)
                                        dρdt += ρⱼ⁻¹ * dot(vⱼ, ∇ᵢWᵢⱼ)
                                    end
                                end
                            end
                            j += Int32(K)
                            if j > jhi && rem_lo <= rem_hi
                                j = rem_lo + lane
                                jhi = rem_hi
                                rowcell = rc1
                                rem_hi = Int32(0)
                            end
                        end
                    end
                end
            end
        end

        if K > 1
            dρdt = lanes_sum(dρdt, Val(K))
        end

        @inbounds if valid & (lane == Int32(0))
            if wall_active
                ρᵢ = vel_rho !== nothing ? load_vel_rho(vel_rho, i).rho : Density[i]
                scale = wall_radial_wendland ? -(ρᵢ * (m₀ * SimKernel.αD_grad)) : -(ρᵢ * m₀)
                dρdt *= scale
            end
            stationary_wall_predict!(predictor_output, i, dρdt, step, SimConstants, Val(FrozenParticles))
            if corrector_output !== nothing
                stationary_wall_correct!(corrector_output, i, dρdt, step, SimConstants, Val(FrozenParticles))
                store_corrector_acc_rate!(Acceleration, dρdtI, i, zero(SVector{D, T}), dρdt, corrector_output.store_rate)
            elseif predictor_stores_acc(predictor_output)
                store_acc_rate!(Acceleration, dρdtI, i, zero(SVector{D, T}), dρdt)
            end
        end
        if tid == Int32(1)
            if corrector_output !== nothing && !(get(corrector_output, :zero_wall_partials, Val(true)) isa Val{false})
                @inbounds corrector_output.partials[bid] = zero(SVector{4, T})
                if bid == gridDim().x
                    n_part = length(corrector_output.partials) % Int32
                    s_idx = bid + Int32(1)
                    while s_idx <= n_part
                        @inbounds corrector_output.partials[s_idx] = zero(SVector{4, T})
                        s_idx += Int32(1)
                    end
                end
            end
            if pair_signal isa PairSignalPartials
                n_ps = length(pair_signal.values) % Int32
                if bid <= n_ps
                    @inbounds pair_signal.values[bid] = zero(T)
                end
                if bid == gridDim().x
                    s_idx = bid + Int32(1)
                    while s_idx <= n_ps
                        @inbounds pair_signal.values[s_idx] = zero(T)
                        s_idx += Int32(1)
                    end
                end
            end
        end
    end
    return nothing
end

#---------------------------------------------------------------
# Antuono et al. (2010, 2012) MLS-renormalized density gradient
#---------------------------------------------------------------

@inline function _accum_renorm_radial(B::SVector{3, T}, raw_grad::SVector{2, T},
                                      x::SVector{2, T}, w::T, dr::T) where {T}
    wx1 = w * x[1]
    wx2 = w * x[2]
    B_new = SVector{3, T}(
        B[1] + wx1 * x[1],
        B[2] + wx1 * x[2],
        B[3] + wx2 * x[2],
    )
    rg_new = SVector{2, T}(
        raw_grad[1] + dr * wx1,
        raw_grad[2] + dr * wx2,
    )
    return B_new, rg_new
end

@inline function _accum_renorm_radial(B::SVector{6, T}, raw_grad::SVector{3, T},
                                      x::SVector{3, T}, w::T, dr::T) where {T}
    wx1 = w * x[1]
    wx2 = w * x[2]
    wx3 = w * x[3]
    B_new = SVector{6, T}(
        B[1] + wx1 * x[1],
        B[2] + wx1 * x[2],
        B[3] + wx1 * x[3],
        B[4] + wx2 * x[2],
        B[5] + wx2 * x[3],
        B[6] + wx3 * x[3],
    )
    rg_new = SVector{3, T}(
        raw_grad[1] + dr * wx1,
        raw_grad[2] + dr * wx2,
        raw_grad[3] + dr * wx3,
    )
    return B_new, rg_new
end

function renormalized_density_gradient_kernel!(DensityGradient, Pairs, Density, ParticleType,
                                               CellStart, CellID, gridarg, step,
                                               SimKernel::SPHKernelInstance{<:Any, D, T}, SimConstants,
                                               InvDensity, n::Int32, ::Val{FrozenParticles},
                                               periodicity, periodic_bounds, target_indices, vel_rho,
                                               ::Val{K} = Val(1), ::Val{FluidOnly} = Val(false),
                                               n_fluid_dev = nothing, cell_overflow = nothing,
                                               ::Val{SphClip} = Val(false), ::Val{ShortRowBitWalk} = Val(false),
                                               ::Val{AcceptedOverflow} = Val(false),
                                               ::Val{InplaceTargets} = Val(false)) where {D, T, FrozenParticles, K, FluidOnly, SphClip, ShortRowBitWalk, AcceptedOverflow, InplaceTargets}
    step_active(step) || return nothing
    t = thread_index()
    i = (t - Int32(1)) ÷ Int32(K) + Int32(1)
    lane = (t - Int32(1)) % Int32(K)
    n_limit = (n_fluid_dev !== nothing && target_indices === nothing) ? (@inbounds n_fluid_dev[1]) : n
    valid = i <= n_limit
    if K == 1 && !valid
        return nothing
    end
    grid = load_grid(gridarg)
    (; m₀) = SimConstants
    (; H², h⁻¹) = SimKernel
    s = cell_size(grid, SimKernel.H)
    use_clip = SphClip && cell_overflow !== nothing && periodicity === nothing
    δ_ov = (use_clip && D != 3) ? (AcceptedOverflow ?
        load_cell_overflow_accepted(cell_overflow, T) :
        load_cell_overflow(cell_overflow, T)) : zero(T)
    B = _zero_sym_tensor(Val(D), T)
    raw_grad = zero(SVector{D, T})
    radial_grad = SPHKernels.has_radial_gradient(SimKernel)
    is_wendland = SimKernel isa SPHKernelInstance{<:WendlandC2}
    is_fluid = false
    source_i = i
    @inbounds if valid
        source_i = target_indices === nothing ? i : target_indices[i]
        is_fluid = FluidOnly ? (!FrozenParticles || ParticleType[source_i] != Frozen) : (ParticleType[source_i] == Fluid)
        if is_fluid
            pᵢ = load_pair_point(Pairs, source_i)
            ρᵢ = vel_rho !== nothing ? load_vel_rho(vel_rho, source_i).rho : Density[source_i]
            c = pair_cell(pᵢ, CellID, source_i)
            nb = row_neighborhood(grid, c)
            if periodicity === nothing
                relᵢ, lzᵢ = use_clip ? pair_rel_and_lz(pᵢ, c, grid, s) : (zero(SVector{D, T}), Int32(0))
                rel_ok = use_clip ? GPUCellGrid._rel_finite(relᵢ) : false
                R_g = reach(grid)
                Rx_g = x_reach(grid)
                n1_g = row_stride_y(grid)
                n12_g = row_stride_z(grid)
                dz_lo_g = D == 3 ? -R_g : Int32(0)
                dz_hi_g = D == 3 ? R_g : Int32(0)
                fz_start = FrozenParticles ? (CellStart[Int32(2)] + Int32(1)) : Int32(1)
                for dz in dz_lo_g:dz_hi_g
                    δ_dz = δ_ov
                    r_z² = zero(T)
                    ok_dz = rel_ok
                    if use_clip && D == 3
                        δ_dz = load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(AcceptedOverflow))
                        r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s, SimKernel.H, δ_dz, dz)
                        if ok_dz && r_z² > H²
                            continue
                        end
                    end
                    for dy in -R_g:R_g
                        dx_lo = -Rx_g
                        dx_hi = Rx_g
                        if use_clip
                            dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s, SimKernel.H, H², SimKernel.H⁻¹, δ_dz, dy, r_z², ok_dz)
                            dx_lo > dx_hi && continue
                        end
                        row = CellRow(dy * n1_g + dz * n12_g, dy, dz)
                        b0, b1, row_local_off = row_active_bricks(grid, nb, row, dx_lo, dx_hi)
                        (FluidOnly ? row_has_fluid_bricks(b0, b1) : ((b0 | b1) != Int32(0))) || continue
                        jlo0, jhi0, rc0 = use_clip ?
                            row_piece_range(grid, CellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(true), Val(1)) :
                            row_piece_range(grid, CellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false), Val(1))
                        jlo1, jhi1, rc1 = (max_row_piece(grid) > Int32(0) && b1 != Int32(0)) ?
                            (use_clip ?
                                row_piece_range(grid, CellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(true), Val(1)) :
                                row_piece_range(grid, CellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false), Val(1))) :
                            (Int32(1), Int32(0), Int32(0))
                        if FrozenParticles
                            jlo0 = max(jlo0, fz_start)
                            jlo1 = max(jlo1, fz_start)
                        end
                        has0 = jlo0 <= jhi0
                        has1 = jlo1 <= jhi1
                        (has0 | has1) || continue
                        jlo = has0 ? jlo0 : jlo1
                        jhi = has0 ? jhi0 : jhi1
                        rowcell = has0 ? rc0 : rc1
                        rem_lo = (has0 & has1) ? jlo1 : Int32(1)
                        rem_hi = (has0 & has1) ? jhi1 : Int32(0)
                        walk_bits = ShortRowBitWalk && (max_row_piece(grid) == Int32(0)) && K <= 32 && 32 % K == 0 && jhi - jlo < 32
                        pending = UInt32(0)
                        j = jlo + lane
                        if walk_bits
                            pending = (typemax(UInt32) ÷ ((UInt32(1) << K) - UInt32(1))) << lane
                            j = jlo + Int32(trailing_zeros(pending))
                        elseif j > jhi && rem_lo <= rem_hi
                            j = rem_lo + lane
                            jhi = rem_hi
                            rowcell = rc1
                            rem_hi = Int32(0)
                        end
                        while j <= jhi
                            if j != source_i && (FluidOnly ? (!FrozenParticles || ParticleType[j] != Frozen) : (ParticleType[j] == Fluid))
                                xᵢⱼ = pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                                xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                                if xᵢⱼ² <= H²
                                    dᵢⱼ = CUDA.sqrt(xᵢⱼ²)
                                    ρⱼ = vel_rho !== nothing ? load_vel_rho(vel_rho, j).rho : Density[j]
                                    ρⱼ⁻¹ = interaction_inverse_density(InvDensity, j, ρⱼ)
                                    if is_wendland
                                        u = T(2) - dᵢⱼ * h⁻¹
                                        w = (u * u * u) * ρⱼ⁻¹
                                        B, raw_grad = _accum_renorm_radial(B, raw_grad, xᵢⱼ, w, ρᵢ - ρⱼ)
                                    elseif radial_grad
                                        q = dᵢⱼ * h⁻¹
                                        w = (-SPHKernels.radial_gradient_factor(SimKernel, q, dᵢⱼ)) * ρⱼ⁻¹
                                        B, raw_grad = _accum_renorm_radial(B, raw_grad, xᵢⱼ, w, ρᵢ - ρⱼ)
                                    else
                                        q = dᵢⱼ * h⁻¹
                                        ∇ᵢWᵢⱼ = ∇Wᵢⱼ(SimKernel, q, xᵢⱼ, dᵢⱼ)
                                        volⱼ = m₀ * ρⱼ⁻¹
                                        B = _accum_sym_tensor(B, xᵢⱼ, ∇ᵢWᵢⱼ, volⱼ)
                                        raw_grad += ((ρⱼ - ρᵢ) * volⱼ) * ∇ᵢWᵢⱼ
                                    end
                                end
                            end
                            if walk_bits
                                pending &= pending - UInt32(1)
                                j = jlo + Int32(trailing_zeros(pending))
                            else
                                j += Int32(K)
                                if j > jhi && rem_lo <= rem_hi
                                    j = rem_lo + lane
                                    jhi = rem_hi
                                    rowcell = rc1
                                    rem_hi = Int32(0)
                                end
                            end
                        end
                    end
                end
            else
                fz_start = FrozenParticles ? (CellStart[Int32(2)] + Int32(1)) : Int32(1)
                for row in neighbor_rows(periodicity, grid, c, s, pair_position(pᵢ), periodic_bounds, source_i)
                    b0, b1, row_local_off = row_active_bricks(grid, nb, row)
                    (b0 | b1) == Int32(0) && continue
                    dx_lo = -x_reach(grid)
                    dx_hi = x_reach(grid)
                    jlo0, jhi0, rc0 = row_piece_range(grid, CellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(0), Val(false))
                    jlo1, jhi1, rc1 = max_row_piece(grid) > Int32(0) ?
                        row_piece_range(grid, CellStart, c, nb, row, b0, b1, row_local_off, dx_lo, dx_hi, Int32(1), Val(false)) :
                        (Int32(1), Int32(0), Int32(0))
                    if FrozenParticles
                        jlo0 = max(jlo0, fz_start)
                        jlo1 = max(jlo1, fz_start)
                    end
                    has0 = jlo0 <= jhi0
                    has1 = jlo1 <= jhi1
                    (has0 | has1) || continue
                    jlo = has0 ? jlo0 : jlo1
                    jhi = has0 ? jhi0 : jhi1
                    rowcell = has0 ? rc0 : rc1
                    rem_lo = (has0 & has1) ? jlo1 : Int32(1)
                    rem_hi = (has0 & has1) ? jhi1 : Int32(0)
                    j = jlo + lane
                    if j > jhi && rem_lo <= rem_hi
                        j = rem_lo + lane
                        jhi = rem_hi
                        rowcell = rc1
                        rem_hi = Int32(0)
                    end
                    while j <= jhi
                        if j != source_i && (FluidOnly ? (!FrozenParticles || ParticleType[j] != Frozen) : (ParticleType[j] == Fluid))
                            xᵢⱼ = pair_vector(Pairs, pᵢ, j, rowcell, row, s)
                            xᵢⱼ² = dot(xᵢⱼ, xᵢⱼ)
                            if xᵢⱼ² <= H²
                                dᵢⱼ = CUDA.sqrt(xᵢⱼ²)
                                ρⱼ = vel_rho !== nothing ? load_vel_rho(vel_rho, j).rho : Density[j]
                                ρⱼ⁻¹ = interaction_inverse_density(InvDensity, j, ρⱼ)
                                if is_wendland
                                    u = T(2) - dᵢⱼ * h⁻¹
                                    w = (u * u * u) * ρⱼ⁻¹
                                    B, raw_grad = _accum_renorm_radial(B, raw_grad, xᵢⱼ, w, ρᵢ - ρⱼ)
                                elseif radial_grad
                                    q = dᵢⱼ * h⁻¹
                                    w = (-SPHKernels.radial_gradient_factor(SimKernel, q, dᵢⱼ)) * ρⱼ⁻¹
                                    B, raw_grad = _accum_renorm_radial(B, raw_grad, xᵢⱼ, w, ρᵢ - ρⱼ)
                                else
                                    q = dᵢⱼ * h⁻¹
                                    ∇ᵢWᵢⱼ = ∇Wᵢⱼ(SimKernel, q, xᵢⱼ, dᵢⱼ)
                                    volⱼ = m₀ * ρⱼ⁻¹
                                    B = _accum_sym_tensor(B, xᵢⱼ, ∇ᵢWᵢⱼ, volⱼ)
                                    raw_grad += ((ρⱼ - ρᵢ) * volⱼ) * ∇ᵢWᵢⱼ
                                end
                            end
                        end
                        j += Int32(K)
                        if j > jhi && rem_lo <= rem_hi
                            j = rem_lo + lane
                            jhi = rem_hi
                            rowcell = rc1
                            rem_hi = Int32(0)
                        end
                    end
                end
            end
        end
    end
    if K > 1
        B = lanes_sum(B, Val(K))
        raw_grad = lanes_sum(raw_grad, Val(K))
    end
    @inbounds if valid && lane == Int32(0)
        out_i = InplaceTargets ? source_i : i
        if is_fluid
            if is_wendland
                scale = m₀ * SimKernel.αD_grad
                B = scale * B
                raw_grad = scale * raw_grad
            elseif radial_grad
                B = m₀ * B
                raw_grad = m₀ * raw_grad
            end
            DensityGradient[out_i] = _sym_solve_renorm(B, raw_grad)
        else
            DensityGradient[out_i] = zero(SVector{D, T})
        end
    end
    return nothing
end

function launch_renormalized_density_gradient!(DensityGradient, Position, Density, ParticleType,
                                               CellStart, CellID, grid, step, SimKernel, SimConstants;
                                               threads::Integer = 128, lanes::Val = Val(1),
                                               pos_cells = nothing,
                                               inverse_density = nothing,
                                               frozen_particles::Val = Val(true),
                                               periodicity = nothing, periodic_bounds = nothing,
                                               periodic_cell_coordinates::Bool = false,
                                               target_indices = nothing, target_count::Integer = target_indices === nothing ? length(Position) : length(target_indices),
                                               vel_rho = nothing,
                                               fluid_only::Val = Val(false),
                                               n_fluid_dev = nothing, n_fluid = nothing,
                                               cell_overflow = nothing,
                                               spherical_row_clip::Val = Val(false),
                                               short_row_bit_walk::Val = Val(false),
                                               accepted_overflow::Val = Val(false),
                                               inplace_targets::Val = Val(false),
                                               always_inline::Bool = true, fastmath::Bool = true)
    n = Int(target_count)
    n == 0 && return nothing
    expected_len = inplace_targets isa Val{true} ? length(Position) : n
    length(DensityGradient) == expected_len ||
        throw(DimensionMismatch("DensityGradient buffer must match target count ($expected_len)"))
    K = typeof(lanes).parameters[1]
    launch_n = (target_indices === nothing && n_fluid !== nothing && n_fluid > 0) ? Int(n_fluid) : n
    Pairs = periodicity === nothing ? (pos_cells === nothing ? Position : pos_cells) :
        periodic_cell_coordinates ? PeriodicCellPairSource(eltype(Density), Position, pos_cells, grid) :
        PeriodicPairSource(eltype(Density), Position)
    @cuda always_inline=always_inline fastmath=fastmath threads=Int(threads) blocks=cld(launch_n * K, Int(threads)) renormalized_density_gradient_kernel!(
        DensityGradient, Pairs, Density, ParticleType, CellStart, CellID, grid, step,
        SimKernel, SimConstants, inverse_density, Int32(n), frozen_particles,
        periodicity, periodic_bounds, target_indices, vel_rho,
        lanes, fluid_only, target_indices === nothing ? n_fluid_dev : nothing,
        cell_overflow, spherical_row_clip, short_row_bit_walk, accepted_overflow, inplace_targets)
    return nothing
end

mutable struct _InteractionLaunchCfg
    dρdtI::Any; Acceleration::Any; Kernel::Any; KernelGradient::Any; ∇Cᵢ::Any; ∇◌rᵢ::Any
    Position::Any; Density::Any; Velocity::Any; ParticleType::Any
    CellStart::Any; CellID::Any; grid::Any; step::Any
    SimDensityDiffusion::Any; SimViscosity::Any; SimKernel::Any; SimConstants::Any
    FlagKernel::Any; FlagShift::Any
    threads::Int; lanes::Any; boundary_forces::Any; pos_cells::Any; boundary_data::Any
    radial::Any; scalar_sps::Any; inverse_density::Any; preload_types::Any
    pressure::Any; frozen_particles::Any; include_gravity::Any; periodicity::Any
    periodic_bounds::Any; periodic_cell_coordinates::Bool; viscous_dt::Any
    fast_math::Bool; always_inline::Bool; fastmath::Bool; fuse_reference_forces::Bool
    target_indices::Any; target_count::Int; pair_order::Any
    wall_target_indices::Any; inplace_targets::Any
    native_rigid::Any; interaction_mass::Any; predictor_output::Any; corrector_output::Any
    cleaning::Any; pair_signal::Any; density_budget::Any
    pair_signal_precleared::Bool; pair_signal_trailing_zeroed::Bool
    short_row_bit_walk::Any; boundary_mode::Any
    wall_cell_start::Any; wall_row_mask::Any; n_fluid_dev::Any; n_fluid::Any
    wall_dispatch::Any; stationary_walls::Any; has_floating::Any
    vel_rho::Any; cell_overflow::Any; spherical_row_clip::Any; l2_policy::Any
    tensile_instability_control::Any; shift_velocity::Any; density_gradient::Any; free_surface_masks::Any
    cp_apply::Any
    active_walls::Any; wall_launch_cap::Int
    function _InteractionLaunchCfg()
        cfg = new()
        cfg.wall_target_indices = nothing
        cfg.inplace_targets = Val(false)
        cfg.free_surface_masks = nothing
        cfg.cp_apply = nothing
        cfg.active_walls = nothing
        cfg.wall_launch_cap = 0
        return cfg
    end
end

function launch_interactions!(dρdtI, Acceleration, Kernel, KernelGradient, ∇Cᵢ, ∇◌rᵢ,
                              Position, Density, Velocity, ParticleType,
                              CellStart, CellID, grid, step,
                              SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                              FlagKernel::Val, FlagShift::Val; threads::Integer = 128, lanes::Val = Val(1),
                              boundary_forces::Val = Val(true), pos_cells = nothing, boundary_data = nothing,
                              radial::Val = Val(false), scalar_sps::Val = Val(false), inverse_density = nothing,
                              preload_types::Val = Val(false),
                              pressure = nothing, frozen_particles::Val = Val(true), include_gravity::Val = Val(false), periodicity = nothing,
                              periodic_bounds = nothing, periodic_cell_coordinates::Bool = false, viscous_dt = nothing,
                              fast_math::Bool = false,
                              always_inline::Bool = true, fastmath::Bool = true, fuse_reference_forces::Bool = fastmath,
                              target_indices = nothing, target_count::Integer = target_indices === nothing ? length(Position) : length(target_indices), pair_order = nothing,
                              wall_target_indices = nothing, inplace_targets::Val = Val(false),
                              native_rigid::Val = Val(false), interaction_mass = nothing, predictor_output = nothing,
                              corrector_output = nothing,
                              cleaning = nothing, pair_signal = nothing, density_budget = nothing,
                              pair_signal_precleared::Bool = false, pair_signal_trailing_zeroed::Bool = false,
                              short_row_bit_walk::Val = Val(false),
                              boundary_mode = nothing,
                              wall_cell_start = nothing, wall_row_mask = nothing, n_fluid_dev = nothing, n_fluid = nothing,
                              wall_dispatch = nothing,
                              stationary_walls::Val = Val(false), has_floating::Val = Val(false),
                              vel_rho = nothing, cell_overflow = nothing,
                              spherical_row_clip::Val = Val(false),
                              l2_policy = nothing,
                              tensile_instability_control::Val = Val(false),
                              shift_velocity = nothing,
                              density_gradient = nothing,
                              free_surface_masks = nothing,
                              cp_apply = nothing,
                              active_walls = nothing, wall_launch_cap::Int = 0)
    cfg = _InteractionLaunchCfg()
    cfg.dρdtI = dρdtI; cfg.Acceleration = Acceleration; cfg.Kernel = Kernel; cfg.KernelGradient = KernelGradient
    cfg.∇Cᵢ = ∇Cᵢ; cfg.∇◌rᵢ = ∇◌rᵢ; cfg.Position = Position; cfg.Density = Density
    cfg.Velocity = Velocity; cfg.ParticleType = ParticleType; cfg.CellStart = CellStart; cfg.CellID = CellID
    cfg.grid = grid; cfg.step = step; cfg.SimDensityDiffusion = SimDensityDiffusion; cfg.SimViscosity = SimViscosity
    cfg.SimKernel = SimKernel; cfg.SimConstants = SimConstants; cfg.FlagKernel = FlagKernel; cfg.FlagShift = FlagShift
    cfg.threads = Int(threads); cfg.lanes = lanes; cfg.boundary_forces = boundary_forces; cfg.pos_cells = pos_cells
    cfg.boundary_data = boundary_data; cfg.radial = radial; cfg.scalar_sps = scalar_sps
    cfg.inverse_density = inverse_density; cfg.preload_types = preload_types; cfg.pressure = pressure
    cfg.frozen_particles = frozen_particles; cfg.include_gravity = include_gravity; cfg.periodicity = periodicity
    cfg.periodic_bounds = periodic_bounds; cfg.periodic_cell_coordinates = periodic_cell_coordinates
    cfg.viscous_dt = viscous_dt; cfg.fast_math = fast_math; cfg.always_inline = always_inline
    cfg.fastmath = fastmath; cfg.fuse_reference_forces = fuse_reference_forces; cfg.target_indices = target_indices
    cfg.target_count = Int(target_count); cfg.pair_order = pair_order
    cfg.wall_target_indices = wall_target_indices; cfg.inplace_targets = inplace_targets
    cfg.native_rigid = native_rigid
    cfg.interaction_mass = interaction_mass; cfg.predictor_output = predictor_output
    cfg.corrector_output = corrector_output; cfg.cleaning = cleaning; cfg.pair_signal = pair_signal
    cfg.density_budget = density_budget; cfg.pair_signal_precleared = pair_signal_precleared
    cfg.pair_signal_trailing_zeroed = pair_signal_trailing_zeroed; cfg.short_row_bit_walk = short_row_bit_walk
    cfg.boundary_mode = boundary_mode; cfg.wall_cell_start = wall_cell_start; cfg.wall_row_mask = wall_row_mask
    cfg.n_fluid_dev = n_fluid_dev; cfg.n_fluid = n_fluid; cfg.wall_dispatch = wall_dispatch
    cfg.stationary_walls = stationary_walls; cfg.has_floating = has_floating; cfg.vel_rho = vel_rho
    cfg.cell_overflow = cell_overflow; cfg.spherical_row_clip = spherical_row_clip; cfg.l2_policy = l2_policy
    cfg.tensile_instability_control = tensile_instability_control
    cfg.shift_velocity = shift_velocity
    cfg.density_gradient = density_gradient
    cfg.free_surface_masks = free_surface_masks
    cfg.cp_apply = cp_apply
    cfg.active_walls = active_walls
    cfg.wall_launch_cap = wall_launch_cap
    return _launch_interactions_impl!(cfg)
end

@noinline function _launch_interactions_impl!(cfg::_InteractionLaunchCfg)
    (; dρdtI, Acceleration, Kernel, KernelGradient, ∇Cᵢ, ∇◌rᵢ, Position, Density, Velocity, ParticleType,
       CellStart, CellID, grid, step, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
       FlagKernel, FlagShift, threads, lanes, boundary_forces, pos_cells, boundary_data,
       radial, scalar_sps, inverse_density, preload_types, pressure, frozen_particles, include_gravity,
       periodicity, periodic_bounds, periodic_cell_coordinates, viscous_dt, fast_math, always_inline,
       fastmath, fuse_reference_forces, target_indices, target_count, pair_order, wall_target_indices, inplace_targets, native_rigid,
       interaction_mass, predictor_output, corrector_output, cleaning, pair_signal, density_budget,
       pair_signal_precleared, pair_signal_trailing_zeroed, short_row_bit_walk, boundary_mode,
       wall_cell_start, wall_row_mask, n_fluid_dev, n_fluid, wall_dispatch, stationary_walls,
       has_floating, vel_rho, cell_overflow, spherical_row_clip, l2_policy, tensile_instability_control,
       shift_velocity, density_gradient, free_surface_masks, cp_apply, active_walls, wall_launch_cap) = cfg
    density_budget === nothing || (
        lanes isa Val{1} && radial isa Val{false} && viscous_dt === nothing &&
        SimDensityDiffusion isa Union{ZeroDensityDiffusion, ZeroGravityLinearDensityDiffusion, LinearDensityDiffusion} &&
        target_indices === nothing && predictor_output === nothing) ||
        throw(ArgumentError("Density budgets require one-lane unfused reference linear/zero diffusion"))
    density_budget === nothing || all(length(getproperty(density_budget, name)) == length(Density)
        for name in (:continuity, :diffusion, :absolute)) ||
        throw(DimensionMismatch("Density budget arrays must match the evaluated particle count"))
    cleaning === nothing || ((target_indices === nothing || inplace_targets isa Val{true}) && length(cleaning.psi) == length(Density) &&
        length(cleaning.derivative) == length(Density)) ||
        throw(ArgumentError("Divergence cleaning requires dense, unmapped particle fields"))
    inverse_density === nothing || length(inverse_density) == length(Density) ||
        throw(DimensionMismatch("Reciprocal cache must have one entry per evaluated density"))
    pressure === nothing || length(pressure) == length(Density) ||
        throw(DimensionMismatch("Pressure cache must have one entry per evaluated density"))
    canonical_vr = vel_rho_pair(Velocity, Density)
    if vel_rho === nothing
        vel_rho = canonical_vr
    elseif canonical_vr !== nothing && vel_rho !== canonical_vr
        throw(ArgumentError("Packed VelRho argument must match canonical Velocity/Density views"))
    end
    vel_rho === nothing || length(vel_rho) == length(Density) ||
        throw(DimensionMismatch("Packed VelRho buffer must have one entry per evaluated particle"))
    if interaction_mass !== nothing
        if interaction_mass isa AbstractVector
            length(interaction_mass) == length(Density) ||
                throw(DimensionMismatch("Per-particle interaction mass buffer must match evaluated density length"))
        elseif interaction_mass isa FluidOnlyMass
            length(interaction_mass.pmass) >= Int(interaction_mass.n_fluid) ||
                throw(DimensionMismatch("Fluid-only interaction mass buffer must cover all fluid particles"))
        elseif interaction_mass isa FluidFloatingMass
            (length(interaction_mass.pmass) >= Int(interaction_mass.n_fluid) && length(interaction_mass.floating.groups) == length(Density)) ||
                throw(DimensionMismatch("Combined fluid/floating interaction mass buffers must cover all fluid and floating particles"))
        else
            (length(interaction_mass.groups) == length(Density) &&
                (SimDensityDiffusion isa ZeroDensityDiffusion || SimDensityDiffusion isa AbstractFourtakasDiffusion)) ||
                throw(ArgumentError("custom floating interaction masses require dense source group markers and zero/Fourtakas diffusion"))
        end
    end
    n = target_count
    if inplace_targets isa Val{true}
        target_indices === nothing || length(target_indices) == n ||
            throw(DimensionMismatch("Target map and target count differ"))
        (n == 0 && (wall_target_indices === nothing || isempty(wall_target_indices))) && return nothing
    else
        target_indices === nothing ? (n == length(Position) || throw(DimensionMismatch("Unmapped targets must cover all sources"))) :
            (length(target_indices) == n || throw(DimensionMismatch("Target map and target count differ")))
        n == 0 && return nothing
    end
    K = typeof(lanes).parameters[1]
    include_gravity_flag = _flag_bool(include_gravity)
    direct_search = periodicity === nothing || periodicity isa TorusSearch
    if predictor_output !== nothing
        direct_search &&
            !include_gravity_flag || throw(ArgumentError("Fused prediction requires nonperiodic, torus-search or periodic-image targets without included gravity"))
        vr_out = get(predictor_output, :vel_rho, nothing)
        canonical_out = vel_rho_pair(predictor_output.velocity, predictor_output.density)
        if vr_out === nothing
            vr_out = canonical_out
        elseif canonical_out !== nothing && vr_out !== canonical_out
            throw(ArgumentError("Fused predictor vel_rho must match canonical predictor Velocity/Density views"))
        end
        vr_src = get(predictor_output, :source_vel_rho, nothing)
        if vr_src === nothing
            vr_src = vel_rho_pair(predictor_output.source_velocity, predictor_output.source_density)
        end
        if vr_out !== get(predictor_output, :vel_rho, nothing) || vr_src !== get(predictor_output, :source_vel_rho, nothing)
            predictor_output = merge(predictor_output, (; vel_rho = vr_out, source_vel_rho = vr_src))
        end
        expected_out_n = inplace_targets isa Val{true} ? length(Position) : n
        inputs = (Position, Velocity, Density, pos_cells, inverse_density, pressure, vel_rho, shift_velocity)
        for output in (predictor_output.position, predictor_output.velocity, predictor_output.density,
                       predictor_output.pos_cells, predictor_output.inverse_density, predictor_output.pressure,
                       get(predictor_output, :vel_rho, nothing),
                       get(predictor_output, :shift_velocity_out, nothing))
            output === nothing && continue
            length(output) == expected_out_n || throw(DimensionMismatch("Fused predictor destinations must cover every target"))
            any(input -> input !== nothing && Base.mightalias(input, output), inputs) &&
                throw(ArgumentError("Fused predictor destinations must not alias gather inputs"))
        end
        pred_ov_buf = predictor_cell_overflow(predictor_output)
        pred_ov_buf === nothing || length(pred_ov_buf) >= 2 ||
            throw(DimensionMismatch("Fused predictor cell_overflow requires at least 2 slots to avoid read/write races"))
    end
    if corrector_output !== nothing
        predictor_output === nothing || throw(ArgumentError("Fused predictor and fused corrector are mutually exclusive"))
        direct_search &&
            !include_gravity_flag && (FlagShift isa Val{false} || is_consistent_shifting(FlagShift)) && cleaning === nothing ||
            throw(ArgumentError("Fused corrector requires nonperiodic, torus-search or periodic-image targets without classic/planar shifting, cleaning, or included gravity"))
        expected_out_n = inplace_targets isa Val{true} ? length(Position) : n
        inputs = (Position, Velocity, Density, pos_cells, inverse_density, pressure, vel_rho, shift_velocity)
        for output in (corrector_output.position, corrector_output.velocity, corrector_output.density,
                       corrector_output.pos_cells, corrector_output.next_inverse_density, corrector_output.next_pressure,
                       corrector_output.vel_rho, get(corrector_output, :shift_velocity_out, nothing))
            output === nothing && continue
            length(output) == expected_out_n || throw(DimensionMismatch("Fused corrector destinations must cover every target"))
            any(input -> input !== nothing && Base.mightalias(input, output), inputs) &&
                throw(ArgumentError("Fused corrector destinations must not alias gather inputs"))
        end
        corr_blocks = if wall_cell_start === nothing
            cld(n * K, threads)
        elseif inplace_targets isa Val{true}
            (target_indices === nothing ? 0 : cld(length(target_indices) * K, threads)) +
            (wall_target_indices === nothing ? 0 : cld(length(wall_target_indices) * K, threads))
        else
            cld(n * K, threads) + 1
        end
        (threads % 32 == 0 && threads <= REDUCE_THREADS) ||
            throw(ArgumentError("Fused corrector requires a whole-warp thread block size <= $REDUCE_THREADS, got $threads"))
        length(corrector_output.partials) >= corr_blocks ||
            throw(DimensionMismatch("Fused corrector partials require at least $corr_blocks slots"))
        pair_signal = nothing
    end
    periodic_cell_coordinates && (periodicity === nothing || pos_cells === nothing) &&
        throw(ArgumentError("Periodic cell coordinates require periodicity and mixed-precision PosCell buffers"))
    Pairs = periodicity === nothing ? (pos_cells === nothing ? Position : pos_cells) :
        periodic_cell_coordinates ? PeriodicCellPairSource(eltype(Density), Position, pos_cells, grid) :
        PeriodicPairSource(eltype(Density), Position)
    SimParticles = (Position = Position, Density = Density, Velocity = Velocity,
                    Type = ParticleType)
    options = interaction_options(SimKernel, SimDensityDiffusion, SimViscosity;
        radial = typeof(radial).parameters[1], scalar_sps = typeof(scalar_sps).parameters[1],
        preload_types = typeof(preload_types).parameters[1])
    if typeof(radial).parameters[1] && !options.radial
        @warn "Unsupported radial interaction request; interaction_kernel! uses radial=false (reference pair arithmetic)." kernel = typeof(SimKernel) diffusion = typeof(SimDensityDiffusion) viscosity = typeof(SimViscosity) scalar_sps = options.scalar_sps maxlog = 1
    end
    if typeof(scalar_sps).parameters[1] && !options.scalar_sps
        @warn "Unsupported scalar SPS request; interaction_kernel! uses scalar_sps=false with the selected model's viscosity arithmetic." kernel = typeof(SimKernel) viscosity = typeof(SimViscosity) radial = options.radial maxlog = 1
    end
    if typeof(preload_types).parameters[1] && !options.preload_types
        @warn "GPU preloaded types require reference LinearDensityDiffusion; preload_types=false retains the selected diffusion path." diffusion = typeof(SimDensityDiffusion) radial = options.radial maxlog = 1
    end
    use_radial = Val(options.radial)
    use_scalar_sps = Val(options.scalar_sps)
    T_work = typeof(SimConstants.ρ₀)
    boundary_visc_factor = SimViscosity isa ArtificialViscosityLike ? T_work(SimViscosity.boundary_factor) : one(T_work)
    SimViscosity = device_viscosity(T_work, SimViscosity)
    if pair_signal isa PairSignalPartials
        base_blocks = cld(n * K, threads)
        valid_len = wall_cell_start === nothing ?
            length(pair_signal.values) == base_blocks :
            (length(pair_signal.values) == base_blocks ||
             length(pair_signal.values) == base_blocks + 1 ||
             length(pair_signal.values) == 2 * base_blocks)
        valid_len ||
            throw(ArgumentError("Pair signal partials require one slot per interaction block"))
    end
    pair_signal_precleared || reset_pair_signal!(pair_signal,step)
    l2_win = resolve_l2_window(l2_policy, Pairs, Velocity, vel_rho, CellStart, Acceleration, dρdtI;
        n_fluid = n_fluid === nothing ? nothing : Int(n_fluid))
    if wall_cell_start !== nothing
        n_fluid_dev !== nothing || throw(ArgumentError("Partitioned interactions require n_fluid_dev"))
        viscous_dt === nothing && density_budget === nothing ||
            throw(ArgumentError("Partitioned interactions do not support viscous_dt or density_budget"))
        if inplace_targets isa Val{true}
            nf_launch = target_indices === nothing ? 0 : length(target_indices)
            nw_launch = wall_target_indices === nothing ? 0 : length(wall_target_indices)
        elseif n_fluid === nothing
            nf_launch = n
            nw_launch = n
        else
            nf_host = Int(n_fluid)
            0 <= nf_host <= n || throw(ArgumentError("Partitioned n_fluid ($nf_host) must lie in 0:$n"))
            nf_launch = nf_host
            nw_launch = n - nf_host
        end
        fluid_blocks = nf_launch == 0 ? 0 : cld(nf_launch * K, threads)
        wall_copy_blocks = corrector_output === nothing ? 0 :
            max(1, cld(max(nw_launch, max(0, length(corrector_output.partials) - fluid_blocks)), ELEMENTWISE_THREADS))
        # ClonedPressureBoundary (UpdatedMDBC / DBCPlus / SalihBC) overwrites wall densities
        # before both gathers and never reads dρdtI[wall]; with stationary walls
        # (Fixed/Frozen only, zero gravity factor), or SalihBC moving walls without
        # predictor fusion or RK4 final stage, no wall forces, floating bodies,
        # or extra wall outputs, wall targets perform zero useful work and the wall
        # kernel is skipped completely. Callers must keep wall Acceleration/dρdtI
        # zeroed across startup and freeze rebuilds.
        salih_moving_skip_ok = boundary_mode isa SalihBC &&
            (corrector_output === nothing ||
             (!(get(corrector_output, :rk4_final, Val(false)) isa Val{true}) &&
              fluid_blocks + wall_copy_blocks <= length(corrector_output.partials)))
        skip_wall_targets = boundary_mode isa ClonedPressureBoundary &&
            boundary_forces isa Val{false} && FlagKernel isa Val{false} &&
            (FlagShift isa Val{false} || is_concentration_shifting(FlagShift)) &&
            has_floating isa Val{false} &&
            (stationary_walls isa Val{true} || salih_moving_skip_ok) &&
            cleaning === nothing
        # When wall targets still need continuity (DBC / SimpleMDBC) with no wall
        # forces, floating bodies or wall-wall diffusion/signals, skip WallCellStart.
        skip_wall_wall = !skip_wall_targets && boundary_data === nothing &&
            boundary_forces isa Val{false} && FlagKernel isa Val{false} &&
            (FlagShift isa Val{false} || is_concentration_shifting(FlagShift)) &&
            has_floating isa Val{false} &&
            ((pair_signal === nothing && corrector_output === nothing) || stationary_walls isa Val{true}) &&
            cleaning === nothing &&
            SimDensityDiffusion isa Union{ZeroDensityDiffusion, LinearDensityDiffusion, AbstractFourtakasDiffusion, AbstractComplexDiffusion, AntuonoDensityDiffusion}
        run_walls = !skip_wall_targets && nw_launch > 0
        wall_blocks = run_walls ? cld(nw_launch * K, threads) : 0
        wall_predictor_output = (predictor_output !== nothing && fluid_blocks > 0 && hasproperty(predictor_output, :reset_signal)) ?
            merge(predictor_output, (; reset_signal = nothing)) : predictor_output
        # Stationary wall–fluid pairs are symmetric with the fluid–wall pairs already
        # accumulated by the fluid kernel, so the fast wall kernel needs no pair signal.
        wall_pair_signal = (skip_wall_wall && stationary_walls isa Val{true}) ? nothing : pair_signal
        need_trailing_clear = pair_signal isa PairSignalPartials &&
            (!run_walls || wall_pair_signal === nothing) &&
            !pair_signal_trailing_zeroed && fluid_blocks < length(pair_signal.values)
        disjoint_pair_signal = (!(wall_pair_signal isa PairSignalPartials) ||
            fluid_blocks + wall_blocks <= length(wall_pair_signal.values)) &&
            (corrector_output === nothing || fluid_blocks + wall_blocks <= length(corrector_output.partials))
        wall_pair_offset = disjoint_pair_signal ? DisjointPairOffset(Int32(fluid_blocks)) : Int32(fluid_blocks)
        wall_targets_arg = inplace_targets isa Val{true} ? wall_target_indices : target_indices
        use_unified_dispatch = cp_apply === nothing && skip_wall_wall && stationary_walls isa Val{true} &&
            (FlagShift isa Val{false} || is_consistent_shifting(FlagShift)) &&
            periodicity === nothing && pair_order === nothing &&
            disjoint_pair_signal &&
            ((!(inplace_targets isa Val{true}) && target_indices === nothing && n_fluid !== nothing && fluid_blocks > 0 && run_walls) ||
             (inplace_targets isa Val{true} && (fluid_blocks > 0 || run_walls)))
        if use_unified_dispatch
            use_active_u = !(inplace_targets isa Val{true}) && active_walls !== nothing && wall_launch_cap > 0
            u_fluid_targets = inplace_targets isa Val{true} ?
                (target_indices === nothing ? ContiguousTargets(Int32(0), Int32(0)) : target_indices) : nothing
            u_wall_targets = inplace_targets isa Val{true} ?
                (wall_target_indices === nothing ? ContiguousTargets(Int32(0), Int32(0)) : wall_target_indices) :
                (use_active_u ? active_walls : nothing)
            u_wall_blocks = use_active_u ? cld(wall_launch_cap * K, threads) : wall_blocks
            s1 = CUDA.stream()
            l2_win === nothing || set_stream_access_policy!(s1, l2_win)
            try
                @cuda always_inline=always_inline fastmath=fastmath threads=threads blocks=(fluid_blocks + u_wall_blocks) unified_partitioned_interaction_kernel!(
                    dρdtI, Acceleration, ∇Cᵢ,
                    Pairs, Position, Density, Velocity, ParticleType, SimParticles,
                    CellStart, wall_cell_start, wall_row_mask, n_fluid_dev, CellID, grid, step,
                    SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                    FlagShift, lanes, inverse_density, pressure, Int32(n), Int32(fluid_blocks),
                    use_radial, use_scalar_sps, frozen_particles, include_gravity_flag,
                    interaction_mass, inv(SimConstants.ρ₀), predictor_output, Val(fuse_reference_forces),
                    pair_signal, short_row_bit_walk,
                    vel_rho, cell_overflow, spherical_row_clip, Val(fast_math),
                    boundary_visc_factor, corrector_output, tensile_instability_control, shift_velocity, density_gradient, free_surface_masks,
                    u_fluid_targets, u_wall_targets)
            finally
                l2_win === nothing || reset_stream_access_policy!(s1)
            end
            return nothing
        end

        use_concurrent_wall = !(inplace_targets isa Val{true}) && wall_dispatch !== nothing && fluid_blocks > 0 && run_walls &&
            disjoint_pair_signal && !need_trailing_clear

        if use_concurrent_wall
            s1 = CUDA.stream()
            s2 = wall_dispatch.stream
            CUDA.record(wall_dispatch.fork, s1)
            CUDA.wait(wall_dispatch.fork, s2)
            l2_win === nothing || set_stream_access_policy!(s1, l2_win)
            try
                @cuda always_inline=always_inline fastmath=fastmath threads=threads blocks=fluid_blocks partitioned_fluid_interaction_kernel!(
                    dρdtI, Acceleration, Kernel, KernelGradient, ∇Cᵢ, ∇◌rᵢ,
                    Pairs, Position, Density, Velocity, ParticleType, SimParticles,
                    CellStart, wall_cell_start, n_fluid_dev, CellID, grid, step,
                    SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                    FlagKernel, FlagShift, lanes, boundary_data, inverse_density, pressure,
                    use_radial, use_scalar_sps, frozen_particles, include_gravity_flag,
                    interaction_mass, inv(SimConstants.ρ₀), predictor_output, Val(fuse_reference_forces),
                    cleaning, pair_signal, short_row_bit_walk,
                    vel_rho, cell_overflow, spherical_row_clip, Val(fast_math),
                    periodicity, periodic_bounds, target_indices, pair_order, boundary_visc_factor, corrector_output, wall_row_mask, tensile_instability_control, shift_velocity, density_gradient, Val(false), free_surface_masks, cp_apply)
            finally
                l2_win === nothing || reset_stream_access_policy!(s1)
            end
            # Convert on s1 (current owner) so launching on s2 never triggers
            # CUDA.jl's stream-ownership synchronization during graph capture.
            wall_raw_args = (dρdtI, Acceleration, Kernel, KernelGradient, ∇Cᵢ, ∇◌rᵢ,
                Pairs, Position, Density, Velocity, ParticleType, SimParticles,
                CellStart, wall_cell_start, n_fluid_dev, CellID, grid, step,
                SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                FlagKernel, FlagShift, boundary_forces, lanes, boundary_data, inverse_density, pressure, Int32(n),
                use_radial, use_scalar_sps, frozen_particles, include_gravity_flag,
                interaction_mass, inv(SimConstants.ρ₀), wall_predictor_output, Val(fuse_reference_forces),
                cleaning, wall_pair_signal, wall_pair_offset, Val(skip_wall_wall),
                vel_rho, cell_overflow, spherical_row_clip,
                periodicity, periodic_bounds, target_indices, pair_order, boundary_visc_factor, native_rigid, corrector_output)
            wall_dev_args = map(CUDA.cudaconvert, wall_raw_args)
            k_wall = @cuda launch=false always_inline=always_inline fastmath=fastmath partitioned_wall_interaction_kernel!(wall_dev_args...)
            l2_win === nothing || set_stream_access_policy!(s2, l2_win)
            try
                GC.@preserve wall_raw_args k_wall(wall_dev_args...; threads = threads, blocks = wall_blocks, stream = s2)
            finally
                l2_win === nothing || reset_stream_access_policy!(s2)
            end
            CUDA.record(wall_dispatch.join, s2)
            CUDA.wait(wall_dispatch.join, s1)
            return nothing
        end

        if fluid_blocks > 0
            s1 = CUDA.stream()
            l2_win === nothing || set_stream_access_policy!(s1, l2_win)
            try
                @cuda always_inline=always_inline fastmath=fastmath threads=threads blocks=fluid_blocks partitioned_fluid_interaction_kernel!(
                    dρdtI, Acceleration, Kernel, KernelGradient, ∇Cᵢ, ∇◌rᵢ,
                    Pairs, Position, Density, Velocity, ParticleType, SimParticles,
                    CellStart, wall_cell_start, n_fluid_dev, CellID, grid, step,
                    SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                    FlagKernel, FlagShift, lanes, boundary_data, inverse_density, pressure,
                    use_radial, use_scalar_sps, frozen_particles, include_gravity_flag,
                    interaction_mass, inv(SimConstants.ρ₀), predictor_output, Val(fuse_reference_forces),
                    cleaning, pair_signal, short_row_bit_walk,
                    vel_rho, cell_overflow, spherical_row_clip, Val(fast_math),
                    periodicity, periodic_bounds, target_indices, pair_order, boundary_visc_factor, corrector_output, wall_row_mask, tensile_instability_control, shift_velocity, density_gradient, inplace_targets, free_surface_masks, cp_apply)
            finally
                l2_win === nothing || reset_stream_access_policy!(s1)
            end
        end
        if need_trailing_clear
            clear_pair_signal_partials!(pair_signal, step, fluid_blocks)
        end

        if skip_wall_targets && corrector_output !== nothing
            if nw_launch > 0 || length(corrector_output.partials) > fluid_blocks
                use_active_copy = !(inplace_targets isa Val{true}) && stationary_walls isa Val{true} &&
                    active_walls !== nothing && wall_launch_cap > 0
                copy_blocks = use_active_copy ? max(1, cld(wall_launch_cap, ELEMENTWISE_THREADS)) : wall_copy_blocks
                copy_targets = inplace_targets isa Val{true} ? wall_target_indices :
                    (use_active_copy ? active_walls : nothing)
                @cuda threads=ELEMENTWISE_THREADS blocks=copy_blocks copy_cloned_wall_corrector_kernel!(
                    corrector_output, n_fluid_dev, step, SimConstants, SimKernel, boundary_mode,
                    Int32(n), Int32(fluid_blocks), frozen_particles, Val(!(stationary_walls isa Val{true})),
                    copy_targets)
            end
        elseif skip_wall_targets && predictor_output !== nothing &&
                !(predictor_output.reuse_predictors isa Val{true} && predictor_output.pos_cells === nothing && frozen_particles isa Val{false})
            if nw_launch > 0
                use_active_copy = !(inplace_targets isa Val{true}) && stationary_walls isa Val{true} &&
                    active_walls !== nothing && wall_launch_cap > 0
                wall_copy_blocks = max(1, cld(use_active_copy ? wall_launch_cap : nw_launch, ELEMENTWISE_THREADS))
                copy_targets = inplace_targets isa Val{true} ? wall_target_indices :
                    (use_active_copy ? active_walls : nothing)
                @cuda threads=ELEMENTWISE_THREADS blocks=wall_copy_blocks copy_cloned_wall_predictor_kernel!(
                    predictor_output, n_fluid_dev, step, SimConstants, boundary_mode,
                    Int32(n), frozen_particles,
                    copy_targets)
            end
        elseif run_walls
            s1 = CUDA.stream()
            l2_win === nothing || set_stream_access_policy!(s1, l2_win)
            try
                @cuda always_inline=always_inline fastmath=fastmath threads=threads blocks=wall_blocks partitioned_wall_interaction_kernel!(
                    dρdtI, Acceleration, Kernel, KernelGradient, ∇Cᵢ, ∇◌rᵢ,
                    Pairs, Position, Density, Velocity, ParticleType, SimParticles,
                    CellStart, wall_cell_start, n_fluid_dev, CellID, grid, step,
                    SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                    FlagKernel, FlagShift, boundary_forces, lanes, boundary_data, inverse_density, pressure, Int32(n),
                    use_radial, use_scalar_sps, frozen_particles, include_gravity_flag,
                    interaction_mass, inv(SimConstants.ρ₀), wall_predictor_output, Val(fuse_reference_forces),
                    cleaning, wall_pair_signal, wall_pair_offset, Val(skip_wall_wall),
                    vel_rho, cell_overflow, spherical_row_clip,
                    periodicity, periodic_bounds, wall_targets_arg, pair_order, boundary_visc_factor, native_rigid, corrector_output, inplace_targets)
            finally
                l2_win === nothing || reset_stream_access_policy!(s1)
            end
        end
        return nothing
    end
    # These diffusion models contribute zero for wall targets on wall-wall pairs.
    skip_dbc_wall_pairs = boundary_mode isa NoMDBC && boundary_data === nothing &&
        boundary_forces isa Val{false} && FlagKernel isa Val{false} && FlagShift isa Val{false} &&
        viscous_dt === nothing && pair_signal === nothing && corrector_output === nothing && cleaning === nothing && density_budget === nothing &&
        SimDensityDiffusion isa Union{ZeroDensityDiffusion, LinearDensityDiffusion}
    s1 = CUDA.stream()
    l2_win === nothing || set_stream_access_policy!(s1, l2_win)
    try
        @cuda always_inline=always_inline fastmath=fastmath threads=threads blocks=cld(n * K, threads) interaction_kernel!(
            dρdtI, Acceleration, Kernel, KernelGradient, ∇Cᵢ, ∇◌rᵢ,
            Pairs, Position, Density, Velocity, ParticleType, SimParticles,
            CellStart, CellID, grid, step,
            SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
            FlagKernel, FlagShift, boundary_forces, lanes, boundary_data, inverse_density, pressure, Int32(n), use_radial, use_scalar_sps, frozen_particles, include_gravity_flag, periodicity, periodic_bounds, viscous_dt, Val(fast_math), target_indices, pair_order, native_rigid, interaction_mass, Val(options.preload_types), inv(SimConstants.ρ₀), predictor_output, Val(fuse_reference_forces), cleaning, pair_signal, density_budget, short_row_bit_walk, Val(skip_dbc_wall_pairs),
            vel_rho, cell_overflow, spherical_row_clip, boundary_visc_factor, corrector_output, tensile_instability_control, shift_velocity, density_gradient, inplace_targets, free_surface_masks)
    finally
        l2_win === nothing || reset_stream_access_policy!(s1)
    end
    return nothing
end

