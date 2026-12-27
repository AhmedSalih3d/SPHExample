"""
    GPUConservativePressure

Strictly-central, 1st-order conservative force projection via matrix-free
Block-PCG on the `D`-component tensor Graph-Laplacian (`K = 2` in 2D, `K = 3`
in 3D). Simultaneously preserves:
1. Exact pairwise linear momentum conservation (`F_ij = -F_ji` to machine precision),
2. Exact pairwise angular momentum conservation (`x_ij × F_ij = 0`, strictly central),
3. Strict radial repulsion (`|ΔF_ij| <= β |(p_i + p_j) A_ij^SPH|`) for positive
   pressure without modifying hydrostatic stiffness (zero anti-restoring buckling),
4. Exact 0th-order constant-pressure cancellation (`p = P_0 => F_i -> 0`), and
5. Exact 1st-order linear-gradient consistency (`p = P_0 + G·x => F_i -> -V_i G`)
   by projecting the 1st-order renormalized pressure force
   `F_i^corr = -V_i B_i^{-1} ∑_j V_j (p_j - p_i) ∇_i W_ij` onto the nearest
   strictly-central pairwise-conservative force field:

    ∑_j w_ij (e_ij e_ij^T) (λ_i - λ_j) = s_i (F_i^corr - F_i^SPH)
    ΔF_ij = clamp(w_ij ((λ_i - λ_j) · e_ij), -lim_ij, +lim_ij) e_ij

where `w_ij = |V_i V_j ∇_i W_ij · e_ij|`, `lim_ij = β |p_i + p_j| w_ij`, and
`λ_i = 0` outside the interior (2h free-surface and 2h near-wall zones).
"""
module GPUConservativePressure

using Adapt
using CUDA
using LinearAlgebra: dot
using StaticArrays
using ..SPHKernels: SPHKernelInstance, WendlandC2, Wᵢⱼ, ∇Wᵢⱼ, radial_gradient_factor, kernel_value_and_radial_factor, has_radial_gradient
using ..SimulationEquations: EquationOfStateGamma7
using ..SimulationGeometry: Fluid, Frozen, Floating
using ..PeriodicBoundaries: PeriodicBoundary, PeriodicBox
using ..GPUStepState: step_active, step_dt, HostStep, I_ITER, F_DT
using ..GPUReductions: block_reduce
using ..GPUKernels: _ale_limit_mass_flux, _sym_solve_renorm, wall_friction_normal, TorusSearch, torus_image, torus_image_count, torus_row_range
using ..GPUCellGrid: AbstractCellGrid, CellGrid, LoadedBrickGrid, load_grid, cell_coords, linear_cell,
                     local_coords, global_coords, cell_size, cell_anchor,
                     row_range, clipped_row_range, bin_scale, reach, x_reach, thread_index,
                     resolve_wall_cell_start, wall_mask_row, sph_clip_dz_r2, sph_clip_row_xbounds,
                     load_cell_overflow, load_slab_overflow, _rel_finite,
                     load_vel_rho, store_vel_rho!, store_vel_rho_p!, VelRhoP,
                     pos_cell, cell_overflow_distance, CELL_OVERFLOW_SLAB_LEN,
                     update_slab_overflow!, cell_local_z, block_update_cell_overflow!

export ConservativePressure, ConservativePressureWorkspace, ConservativePressureState,
       solve_conservative_pressure_lambda!, launch_conservative_pressure_acceleration!,
       launch_conservative_pressure_delta!, launch_conservative_pressure_projection!,
       launch_conservative_pressure_advect_shift!, _cp_uses_advect_shift, _cp_uses_var_mass,
       _cp_limit_mass_flux, _cp_mass,
       reorder_conservative_pressure!, prepare_conservative_pressure!,
       launch_conservative_pressure_pre_interaction!,
       launch_conservative_pressure_post_interaction!,
       conservative_pressure_reference

"""
    ConservativePressure(; iterations = 4, omega = 2/3, free_surface_threshold = 0.0,
                           max_correction_ratio = 0.5, apply_to_density = true,
                           bulk_viscosity = 0.0, tolerance = -1.0,
                           predictor_iterations = 0, solve_every = 1,
                           mu_iterations = -1, coarse_grid = false,
                           mixed_precision = false,
                           regularization = 0.0, regularization_radius = 1.05,
                           regularization_damping = 0.0, edge_weight = :kernel)

Configuration for strictly-central 1st-order conservative force and continuity projection.
- `iterations`: Maximum number of matrix-free Block-PCG sweeps on the `D`-component
  tensor Graph-Laplacian (default `4`: warm-started sweeps match `B_i^{-1}` interior
  smoothness while preserving exact linear and angular momentum).
- `omega`: Retained for backward-compatible API signatures.
- `free_surface_threshold`: Normalized kernel-sum threshold `∑_j V_j W_ij` below
  which `λ_i = 0` is enforced, with a smooth C¹ Hermite ramp over
  `[threshold, threshold + 0.10]` (`0.0` for closed/periodic domains). In solver
  calls without an external `free_surface_mask`, setting `free_surface_threshold > 0`
  also runs a self-contained outer free-surface skin detector (`w_sum < threshold` or
  `λ_min(B_i) < 0.69`) and applies a C¹ Hermite ramp over `[0.80 H, H]` from the
  nearest skin particle so air-truncated free-surface layers remain on standard
  symmetric SPH without anti-restoring `B_i^{-1}` inward pull.
- `max_correction_ratio`: Pairwise-symmetric limiter `β > 0` (default `0.5`,
  `Inf` to disable) capping `|ΔF_ij| <= β |p_i + p_j| w_ij` so positive pressure
  never flips attractive while preserving exact linear and angular momentum.
- `apply_to_density`: Defaults to `true`, projecting the wall-filtered 1st-order
  continuity residual `q_i = s_i (ε / (tr(M_{w,i}) + ε)) V_i (-tr(B_i^{-1} ∇v_i) - (∇·v)_i^SPH)`
  onto pairwise-antisymmetric volume-rate fluxes `ΔQ_ij = w_ij (μ_i - μ_j)` via a
  fused `K = 1` pure-Neumann scalar Graph-Laplacian (exact global volume conservation
  `∑ ΔQ_i = 0` + 1st-order continuity consistent with 1st-order momentum). Pass
  `false` to revert to 0th-order symmetric SPH continuity. The `μ` flux is solved
  independently of the momentum correction `λ`, so it is not energy-adjoint to it
  and can amplify particle-scale pressure noise in violent free-surface or
  impulsively started flows; the WCSPH example presets therefore use `false`.
- `bulk_viscosity`: Optional dimensionless coefficient `α_bulk >= 0` (default `0.0`)
  adding physical zero-shear Stokes bulk (dilatational) viscosity via
  `p_bulk,i = -s_fs α_bulk ρ_i c_0 h tr(B_i^{-1} ∇v_i)` (homogeneous Neumann at solid
  and floating walls, `0` on free surfaces). The pair force
  `-V_i V_j (p_bulk,i + p_bulk,j) ∇W_ij` is applied directly (Sun et al. 2023) with
  zero temporal lag on every predictor and corrector half-step (including `solve_every > 1`,
  `iterations = 0`, and Dual-GPU runs). Sound of wavenumber `k` therefore decays at the
  continuum rate `α_bulk c_0 h k² / 2` while incompressible flows (`∇·v = 0`, including
  linear shear, vortices, and potential gravity waves) receive zero spurious force.
- `tolerance`: Relative `D^{-1}`-norm residual tolerance for device-side CUDA-graph-safe
  adaptive early-exit (`< 0` auto-selects `0.0` so warm-started pressurized flows never
  freeze PCG sweeps against a static hydrostatic background; pass `> 0` explicitly to
  enable early exit). Measured against the un-warm-started target norm `||r_target||_{D^{-1}}`.
- `predictor_iterations`: Number of PCG sweeps on symplectic predictor half-steps
  (default `0`: reuses the cached `λ`/`μ`/`active` from the previous corrector half-step
  with fresh geometry and exact symmetric limiter, preserving exact momentum conservation
  at ~1.5×–1.7× whole-solver speedup; pass `-1` to match `iterations`).
- `solve_every`: Solve PCG every `M >= 1` solver steps (CUDA-graph-safe via device
  `step.i[I_ITER] % M == 0`); intermediate steps apply the cached `λ`/`μ` with fresh
  geometry and exact symmetric limiter.
- `mu_iterations`: Iteration cap for the better-conditioned `K = 1` continuity
  projection (`-1` auto-selects `min(2, iterations)` in `Float32` solver calls and
  `iterations` in `Float64`).
- `coarse_grid`: When `true`, applies a CUDA-graph-safe cell-aggregate 2-level Galerkin
  coarse-grid warm-start (`A_c = Pᵀ A P` fused into `diag_init`) before fine Block-PCG.
- `mixed_precision`: When `true` in `Float64` simulations, runs inner PCG sweeps in
  `Float32` while keeping RHS construction and pairwise force application in `Float64`.
- `regularization`: Legacy opt-in non-continuum short-range elastic pair bumper
  (`α_reg >= 0`, default `0.0`; off in physical WCSPH presets), active only for `r_ij < r_0`
  (`r_0 = regularization_radius * dx`), adding `a_ij = (α_reg c_0² / r_0) ξ² e_ij` where
  `ξ = 1 - r_ij / r_0`. Preserves exact pairwise linear and angular momentum and is
  identically zero on any uniform lattice with spacing `>= r_0`.
- `regularization_radius`: Cutoff ratio `r_0 / dx > 0` for the short-range regularizer
  (default `1.05`).
- `regularization_damping`: Legacy opt-in non-continuum radial collision dashpot
  (`α_damp >= 0`, default `0.0`; off in physical WCSPH presets) adding
  `-(α_damp c_0 / r_0) ξ min(0, v_ij·e_ij) e_ij` for approaching pairs with `r_ij < r_0`.
  Not a continuum fluid viscosity (scales with artificial `c_0` and `dx`, and acts on
  incompressible shear/wave compression and floating-body contact).
- `edge_weight`: Symmetric positive Graph-Laplacian edge weight profile decoupled from
  the SPH kernel (`:kernel` default `V_i V_j |∇W_ij|`, `:flat1` for `V_i V_j (1-u)`,
  `:flat2` for `V_i V_j (1-u)²`, `:linear1` for `V_i V_j u(1-u)`, `:linear2` for
  `V_i V_j u(1-u)²`, or `:linear25` for `V_i V_j u(1-u)^2.5`, where `u = r_ij / H`).
  Preserves exact pairwise linear and angular momentum while keeping the physical
  no-tension limiter anchored to `w_ij^SPH = V_i V_j |∇W_ij|`.
- `shifting_pressure`: Optional momentum-equation particle shifting pressure `p_s >= 0`
  (in Pascals, default `0.0`, independent of artificial `c_0`), driving smooth
  kernel-range particle regularization `F_i^shift = -2 p_s V_i ∑_j V_0 ∇_i W_ij`
  (with constant geometric volume `V_0 = m_0 / ρ_0` so uniform lattices with
  non-uniform density produce zero spurious shifting) inside the momentum equation
  (usable with `NoShifting` while preserving exact linear and angular momentum).
- `shifting_pressure_coeff`: Dimensionless momentum-equation shifting pressure
  coefficient `C_s >= 0` (default `0.0`), setting `p_s = C_s * ρ_0 * c_0²`
  (additive with `shifting_pressure` if both are nonzero) for scale-invariant
  particle regularization across arbitrary fluids, densities, and sound speeds.
- `shifting_flow_coeff`: Optional dimensionless Galilean-invariant flow-scaled
  shifting gain `γ_flow >= 0` (default `0.0`) for `:transport_velocity` and
  `:conservative_ale`. Scales the advection shifting velocity with the kernel-weighted
  local velocity spread `u_rms = √(∑ V_j W_ij |v_i - v_j|² / ∑ V_j W_ij)` via
  `u_shift = min(2 C_s c_0 + γ_flow u_rms, 0.1 c_0)`, keeping shifting active at
  hyperbolic stagnation points and wakes while remaining zero in quiescent or
  uniformly translating fluid and independent of artificial `c_0`.
- `volume_conservation`: Optional gain `κ_V ∈ [0, 2]` (default `0.0`, disabled) of a
  closed-domain volume constraint. The SPH continuity equation does not conserve the
  total fluid volume, `d/dt ∑ V_i = -2 ∑ V_i (v_i + δv_i)·∇C_i`, so in a periodic box or
  sealed tank the mean density drifts away from `M / V` and the mean pressure drifts by
  `c_0²` times that error. When enabled, every corrector stage adds the uniform rate
  `dρ_i/dt = κ_V (c_0 / h) ρ_0 (∑ m_j/ρ_j / V_ref - 1)`, with `V_ref` measured from the
  initial state. It changes no mass, velocity or density gradient. Only valid when the
  fluid volume is constant: it requires `free_surface_threshold = 0` and rejects open
  boundaries.
- `uniform_initial_volume`: Start `:conservative_ale` fluid particles with equal volumes
  `m_0 / ρ_0`, i.e. masses `ρ_i m_0 / ρ_0`, instead of equal masses (default `false`). Use it
  when the initial density varies over evenly spaced particles: equal masses then give
  volumes `m_0 / ρ_i` that do not tile the domain, an `O(Ma²)` error the flow retains.
- `shifting_mode`: Projection mode for `shifting_pressure > 0`:
  `:wall_tangential` (default: projects `F^shift` tangentially to solid walls via
  `ε (M_w + ε I)^{-1}` and solves via the strictly-central Graph-Laplacian),
  `:isobar_tangential` (also orthogonal to the 1st-order pressure gradient `∇p`),
  `:zero_work` (orthogonal to velocity `v_i`, doing zero kinetic-energy work
  without double-filtering against wall normals), `:isotropic` (unfiltered interior Graph-Laplacian projection), `:kernel_potential`
  (direct pairwise gradient `+2 p_s w_ij^SPH e_ij` of `p_s ∑ V_i V_j W_ij`),
  `:transport_velocity` (Adami et al. 2013 constant-mass Transport-Velocity SPH:
  Galilean-invariant wall-tangential advection `δv_i = -2 C_s c_0 h P_w ∇C_i` with
  exact pairwise momentum-conserving artificial stress `V_i V_j (A_i + A_j)·∇W_ij`
  and Sun et al. 2019 Eq. 14 ratchet-free ALE continuity matching `interaction_kernel!`),
  or `:conservative_ale` (skew-symmetric variable-mass conservative ALE-SPH: evolves
  `dm_i/dt = ∑ q_ij` and `m_i dv_i/dt += ∑ ½(v_j - v_i) q_ij`, simultaneously
  preserving exact global mass, linear momentum, kinetic-energy neutrality, and
  Galilean invariance to machine precision. The density receives the same `q_ij`,
  `dρ_i/dt += ρ_i ∑ V_j (δv_i - δv_j)·∇W_ij + (ρ_i / m_i) ∑ q_ij`, so the particle
  volume `m_i / ρ_i` changes only through the divergence of the transport velocity).
- `shifting_damping`: Legacy opt-in XSPH Laplacian velocity smoothing gain `ζ >= 0`
  (default `0.0`; off in physical WCSPH presets) adding
  `F_i^damp = 2 ζ √(2 p_s / (ρ_0 h²)) m_0 (v̄_i - v_i)` when momentum-equation shifting
  is active. Not a physical viscosity (adds `O(h²)` artificial Laplacian damping on
  curved/vortical flows).
- `pressure_projection`: Optional ISPH-style weakly-compressible pressure projection
  damping gain `ω_p >= 0` (default `0.0`, disabled). When `> 0`, runs a post-step
  matrix-free scalar Morris–Cummins PPE with homogeneous Neumann conditions at solid
  walls and Dirichlet `0` on free surfaces. It updates velocity using the renormalized
  pressure-difference gradient and density using the volume-neutral (to first order)
  pressure correction. For finite Helmholtz screening, the density gain is
  `min(1, ω_p M Δt / τ)`. With `salih_consistent_operators = true`, SalihBC uses a velocity gain
  `min(1, 2ω_p √(1 + ω_p/2) M Δt / τ)`, which gives damping ratio `ω_p/2`
  for the screening-scale mode `kℓ = 1` in the unclipped linearized acoustic equations.
  The original formulation uses the density gain for both corrections.
- `pressure_projection_every`: Run the post-step PPE every `M >= 1` solver steps
  (default `1`, CUDA-graph-safe via device `step.i[I_ITER] % M == 0`).
- `pressure_projection_iterations`: Number of fine scalar Jacobi-PCG sweeps per
  projection (default `4`).
- `pressure_projection_coarse`: When `true` (default), accelerates the scalar PPE
  with a CUDA-graph-safe 2-level cell-aggregate Galerkin coarse grid (`A_c = Pᵀ A P`)
  to damp tank-scale longitudinal acoustic waves in one solve.
- `pressure_projection_screen`: Helmholtz acoustic screening length in units of `h`
  (`ℓ = screen * h`, default `20.0`; `Inf` for unscreened pure Poisson). Adds the
  exact weakly-compressible mass diagonal `V_i / ℓ²` with `τ = ℓ / c_0`, eliminating
  the `1 / (k c_0 Δt)` low-wavenumber singularity while impedance-matching tank-scale
  acoustic waves.
- `conservative_viscosity`: Optional blend fraction `α_v ∈ [0, 1]` (default `0.0`)
  replacing `α_v` of the 0th-order Morris laminar viscosity with the 1st-order
  adjoint viscous stress tensor `τ̃_i = μ_i (G_i + G_iᵀ) B_i⁻ᵀ`
  exchanged via exact momentum-conserving pairwise forces
  `F_ij = V_i V_j (τ̃_i + τ̃_j) · ∇W_ij` with `(1 - α_v)` Morris stabilization.
  With `salih_consistent_operators = true`, SalihBC uses the deviatoric symmetric
  strain and the same tangential projection for fluid-wall velocity differences and
  their pairwise stress traction.
- `salih_consistent_operators`: Optional SalihBC formulation (default `false`) using
  individual wall normals for the pressure constraint, Neumann-consistent bulk and
  Helmholtz pressure moments, deviatoric tangential viscous stress, and the normalized
  Helmholtz velocity gain. It reuses the existing SalihBC wall-normal buffer.
- `velocity_filter`: Legacy opt-in non-continuum 4th-order biharmonic hyperviscosity
  filter (`α_hp >= 0`, default `0.0`; off in physical WCSPH presets, diffusivity
  `ν_hp = α_hp c_0 h`). Exchanges symmetric fluid-fluid pair forces
  `F_ij^hp = (4 m_0² ν_hp (x_ij · ∇_i W_ij)) / ((r_ij² + η²)(ρ_i + ρ_j)) * [(v_i - v_j) - ½(G_i + G_j) x_ij]`
  reusing `G_i = J_i B_i⁻¹`. Conserves linear momentum (`F_ij = -F_ji`) and vanishes on
  uniform, linear, rigid-rotation, and quadratic flows, but scales with artificial `c_0`,
  uses particle-spacing cutoffs, and is non-central (does not conserve angular momentum).
  With `predictor_iterations = 0`, predictor half-steps also reuse the corrector's
  compact gradient `G_i` (carried through particle reordering), halving its
  neighbor traversals.
"""
const _CP_EDGE_WEIGHTS = (:kernel, :flat1, :flat2, :linear1, :linear2, :linear25)
const _CP_SHIFT_MODES  = (:wall_tangential, :isobar_tangential, :zero_work, :isotropic, :kernel_potential, :transport_velocity, :conservative_ale)

struct ConservativePressure{T <: AbstractFloat}
    iterations::Int
    omega::T
    free_surface_threshold::T
    max_correction_ratio::T
    apply_to_density::Bool
    bulk_viscosity::T
    tolerance::T
    predictor_iterations::Int
    solve_every::Int
    mu_iterations::Int
    coarse_grid::Bool
    mixed_precision::Bool
    regularization::T
    regularization_radius::T
    regularization_damping::T
    edge_weight::Symbol
    shifting_pressure::T
    shifting_mode::Symbol
    shifting_damping::T
    pressure_projection::T
    pressure_projection_every::Int
    pressure_projection_iterations::Int
    pressure_projection_coarse::Bool
    pressure_projection_screen::T
    conservative_viscosity::T
    salih_consistent_operators::Bool
    velocity_filter::T
    shifting_pressure_coeff::T
    shifting_flow_coeff::T
    volume_conservation::T
    uniform_initial_volume::Bool
    function ConservativePressure{T}(iterations::Integer, omega::Real,
                                     free_surface_threshold::Real,
                                     max_correction_ratio::Real = T(0.5),
                                     apply_to_density::Bool = true,
                                     bulk_viscosity::Real = zero(T),
                                     tolerance::Real = -one(T),
                                     predictor_iterations::Integer = 0,
                                     solve_every::Integer = 1,
                                     mu_iterations::Integer = -1,
                                     coarse_grid::Bool = false,
                                     mixed_precision::Bool = false,
                                     regularization::Real = zero(T),
                                     regularization_radius::Real = T(1.05),
                                     regularization_damping::Real = zero(T),
                                     edge_weight::Symbol = :kernel,
                                     shifting_pressure::Real = zero(T),
                                     shifting_mode::Symbol = :wall_tangential,
                                     shifting_damping::Real = zero(T),
                                     pressure_projection::Real = zero(T),
                                     pressure_projection_every::Integer = 1,
                                     pressure_projection_iterations::Integer = 4,
                                     pressure_projection_coarse::Bool = true,
                                     pressure_projection_screen::Real = T(20.0),
                                     conservative_viscosity::Real = zero(T),
                                     salih_consistent_operators::Bool = false,
                                     velocity_filter::Real = zero(T),
                                     shifting_pressure_coeff::Real = zero(T),
                                     shifting_flow_coeff::Real = zero(T),
                                     volume_conservation::Real = zero(T),
                                     uniform_initial_volume::Bool = false) where {T <: AbstractFloat}
        iterations >= 0 || throw(ArgumentError("ConservativePressure iterations must be nonnegative"))
        0 < omega <= 1 || throw(ArgumentError("ConservativePressure omega must lie in (0, 1]"))
        free_surface_threshold >= 0 || throw(ArgumentError("ConservativePressure free_surface_threshold must be nonnegative"))
        max_correction_ratio > 0 || throw(ArgumentError("ConservativePressure max_correction_ratio must be positive"))
        bulk_viscosity >= 0 || throw(ArgumentError("ConservativePressure bulk_viscosity must be nonnegative"))
        (tolerance >= 0 || tolerance == -1) || throw(ArgumentError("ConservativePressure tolerance must be >= 0 or -1 (auto)"))
        predictor_iterations >= -1 || throw(ArgumentError("ConservativePressure predictor_iterations must be >= -1"))
        solve_every >= 1 || throw(ArgumentError("ConservativePressure solve_every must be >= 1"))
        mu_iterations >= -1 || throw(ArgumentError("ConservativePressure mu_iterations must be >= -1"))
        regularization >= 0 || throw(ArgumentError("ConservativePressure regularization must be nonnegative"))
        regularization_radius > 0 || throw(ArgumentError("ConservativePressure regularization_radius must be positive"))
        regularization_damping >= 0 || throw(ArgumentError("ConservativePressure regularization_damping must be nonnegative"))
        edge_weight in _CP_EDGE_WEIGHTS || throw(ArgumentError("ConservativePressure edge_weight must be one of $_CP_EDGE_WEIGHTS"))
        shifting_pressure >= 0 || throw(ArgumentError("ConservativePressure shifting_pressure must be nonnegative"))
        shifting_mode in _CP_SHIFT_MODES || throw(ArgumentError("ConservativePressure shifting_mode must be one of $_CP_SHIFT_MODES"))
        shifting_damping >= 0 || throw(ArgumentError("ConservativePressure shifting_damping must be nonnegative"))
        pressure_projection >= 0 || throw(ArgumentError("ConservativePressure pressure_projection must be nonnegative"))
        pressure_projection_every >= 1 || throw(ArgumentError("ConservativePressure pressure_projection_every must be >= 1"))
        pressure_projection_iterations >= 0 || throw(ArgumentError("ConservativePressure pressure_projection_iterations must be nonnegative"))
        pressure_projection_screen > 0 || throw(ArgumentError("ConservativePressure pressure_projection_screen must be positive"))
        0 <= conservative_viscosity <= 1 || throw(ArgumentError("ConservativePressure conservative_viscosity must lie in [0, 1]"))
        velocity_filter >= 0 || throw(ArgumentError("ConservativePressure velocity_filter must be nonnegative"))
        shifting_pressure_coeff >= 0 || throw(ArgumentError("ConservativePressure shifting_pressure_coeff must be nonnegative"))
        shifting_flow_coeff >= 0 || throw(ArgumentError("ConservativePressure shifting_flow_coeff must be nonnegative"))
        0 <= volume_conservation <= 2 || throw(ArgumentError("ConservativePressure volume_conservation must lie in [0, 2]"))
        volume_conservation == 0 || free_surface_threshold == 0 ||
            throw(ArgumentError("ConservativePressure volume_conservation requires a closed or periodic domain (free_surface_threshold = 0)"))
        !uniform_initial_volume || (shifting_mode === :conservative_ale &&
            (shifting_pressure > 0 || shifting_pressure_coeff > 0 || shifting_flow_coeff > 0)) ||
            throw(ArgumentError("ConservativePressure uniform_initial_volume requires variable particle masses (shifting_mode = :conservative_ale with a positive shifting gain)"))
        new{T}(Int(iterations), T(omega), T(free_surface_threshold), T(max_correction_ratio),
               apply_to_density, T(bulk_viscosity), T(tolerance),
               Int(predictor_iterations), Int(solve_every), Int(mu_iterations),
               coarse_grid, mixed_precision, T(regularization), T(regularization_radius),
               T(regularization_damping), edge_weight, T(shifting_pressure), shifting_mode,
               T(shifting_damping), T(pressure_projection), Int(pressure_projection_every),
               Int(pressure_projection_iterations), pressure_projection_coarse,
               T(pressure_projection_screen), T(conservative_viscosity), salih_consistent_operators,
               T(velocity_filter), T(shifting_pressure_coeff), T(shifting_flow_coeff), T(volume_conservation),
               uniform_initial_volume)
    end
end

ConservativePressure(; iterations::Integer = 4, omega::Real = 2 / 3,
                       free_surface_threshold::Real = 0.0,
                       max_correction_ratio::Real = 0.5,
                       apply_to_density::Bool = true,
                       bulk_viscosity::Real = 0.0,
                       tolerance::Real = -1.0,
                       predictor_iterations::Integer = 0,
                       solve_every::Integer = 1,
                       mu_iterations::Integer = -1,
                       coarse_grid::Bool = false,
                       mixed_precision::Bool = false,
                       regularization::Real = 0.0,
                       regularization_radius::Real = 1.05,
                       regularization_damping::Real = 0.0,
                       edge_weight::Symbol = :kernel,
                       shifting_pressure::Real = 0.0,
                       shifting_mode::Symbol = :wall_tangential,
                       shifting_damping::Real = 0.0,
                       pressure_projection::Real = 0.0,
                       pressure_projection_every::Integer = 1,
                       pressure_projection_iterations::Integer = 4,
                       pressure_projection_coarse::Bool = true,
                       pressure_projection_screen::Real = 20.0,
                       conservative_viscosity::Real = 0.0,
                       salih_consistent_operators::Bool = false,
                       velocity_filter::Real = 0.0,
                       shifting_pressure_coeff::Real = 0.0,
                       shifting_flow_coeff::Real = 0.0,
                       volume_conservation::Real = 0.0,
                       uniform_initial_volume::Bool = false) =
    ConservativePressure{Float64}(iterations, omega, free_surface_threshold,
                                  max_correction_ratio, apply_to_density, bulk_viscosity,
                                  tolerance, predictor_iterations, solve_every, mu_iterations,
                                  coarse_grid, mixed_precision, regularization, regularization_radius,
                                  regularization_damping, edge_weight, shifting_pressure, shifting_mode,
                                  shifting_damping, pressure_projection, pressure_projection_every,
                                  pressure_projection_iterations, pressure_projection_coarse,
                                  pressure_projection_screen, conservative_viscosity, salih_consistent_operators,
                                  velocity_filter, shifting_pressure_coeff, shifting_flow_coeff,
                                  volume_conservation, uniform_initial_volume)

# Optional 2-level cell-aggregate Galerkin coarse-grid workspace (allocated lazily when coarse_grid = true)
mutable struct CoarseCPWorkspace{D, T, S}
    dims::NTuple{D, Int32}
    shifts::NTuple{D, Int32}
    n_coarse::Int32
    r_c::CuVector{SVector{D, T}}
    z_c::CuVector{SVector{D, T}}
    p_c::CuVector{SVector{D, T}}
    Ap_c::CuVector{SVector{D, T}}
    lam_c::CuVector{SVector{D, T}}
    dmat_c::CuVector{SVector{S, T}}
    dinv_c::CuVector{SVector{S, T}}
    off_c::CuMatrix{SVector{S, T}}     # (n_coarse, 3^D - 1) off-diagonal symmetric blocks
    scalars_c::CuVector{Float64}       # [rz_0, rz_1, pAp_0, pAp_1]
end

function CoarseCPWorkspace{D, T, S}(dims::NTuple{D, Int32}, shifts::NTuple{D, Int32}) where {D, T, S}
    nc = Int(prod(dims))
    nslots = (D == 2 ? 8 : 26)
    return CoarseCPWorkspace{D, T, S}(
        dims, shifts, Int32(nc),
        CUDA.zeros(SVector{D, T}, nc),
        CUDA.zeros(SVector{D, T}, nc),
        CUDA.zeros(SVector{D, T}, nc),
        CUDA.zeros(SVector{D, T}, nc),
        CUDA.zeros(SVector{D, T}, nc),
        CUDA.zeros(SVector{S, T}, nc),
        CUDA.zeros(SVector{S, T}, nc),
        CUDA.zeros(SVector{S, T}, nc, nslots),
        CUDA.zeros(Float64, 4),
    )
end

# Optional Float32 inner PCG workspace for mixed-precision Float64 defect correction
struct MixedF32CPWorkspace{D, S}
    pos32::CuVector{SVector{D, Float32}}
    inv_rho32::CuVector{Float32}
    lam32::CuVector{SVector{D, Float32}}
    r32::CuVector{SVector{D, Float32}}
    p32::CuVector{SVector{D, Float32}}
    Ap32::CuVector{SVector{D, Float32}}
    dmat32::CuVector{SVector{S, Float32}}
    mu32::CuVector{Float32}
    r_mu32::CuVector{Float32}
    p_mu32::CuVector{Float32}
    Ap_mu32::CuVector{Float32}
    d_mu32::CuVector{Float32}
end

function MixedF32CPWorkspace{D, S}(n::Integer; apply_to_density::Bool = true, n_total::Integer = n) where {D, S}
    n_mu = apply_to_density ? n : 0
    return MixedF32CPWorkspace{D, S}(
        CuVector{SVector{D, Float32}}(undef, n_total),
        CuVector{Float32}(undef, n_total),
        CUDA.zeros(SVector{D, Float32}, n),
        CUDA.zeros(SVector{D, Float32}, n),
        CUDA.zeros(SVector{D, Float32}, n),
        CUDA.zeros(SVector{D, Float32}, n),
        CUDA.zeros(SVector{S, Float32}, n),
        CUDA.zeros(Float32, n_mu),
        CUDA.zeros(Float32, n_mu),
        CUDA.zeros(Float32, n_mu),
        CUDA.zeros(Float32, n_mu),
        CUDA.zeros(Float32, n_mu),
    )
end

# Optional 2-level scalar Galerkin coarse-grid workspace for WCSPH-ISPH pressure projection
mutable struct CoarsePPEWorkspace{D, T}
    dims::NTuple{D, Int32}
    shifts::NTuple{D, Int32}
    n_coarse::Int32
    r_c::CuVector{T}
    z_c::CuVector{T}
    p_c::CuVector{T}
    Ap_c::CuVector{T}
    dp_c::CuVector{T}
    d_c::CuVector{T}
    cnt_c::CuVector{T}
    off_c::CuMatrix{T}           # (n_coarse, 3^D - 1) off-diagonal scalar couplings
    scalars_c::CuVector{Float64} # [rz_0, rz_1, pAp_0, pAp_1]
end

function CoarsePPEWorkspace{D, T}(dims::NTuple{D, Int32}, shifts::NTuple{D, Int32}) where {D, T}
    nc = Int(prod(dims))
    nslots = D == 2 ? 8 : 26
    return CoarsePPEWorkspace{D, T}(
        dims, shifts, Int32(nc),
        CUDA.zeros(T, nc),
        CUDA.zeros(T, nc),
        CUDA.zeros(T, nc),
        CUDA.zeros(T, nc),
        CUDA.zeros(T, nc),
        CUDA.zeros(T, nc),
        CUDA.zeros(T, nc),
        CUDA.zeros(T, nc, nslots),
        CUDA.zeros(Float64, 4),
    )
end

# Optional scalar K = 1 workspace for post-step WCSPH-ISPH pressure projection (allocated lazily)
mutable struct PressureProjectionWorkspace{D, T}
    dp::CuVector{T}
    r::CuVector{T}
    p::CuVector{T}
    Ap::CuVector{T}              # shared between SpMV output Ap and preconditioned residual z
    d::CuVector{T}
    active::CuVector{UInt8}
    # 1..2: rz[0..1], 3..4: pAp[0..1], 5: sum_q, 6: count_act, 7: sum_dp_w, 8: sum_w
    scalars::CuVector{Float64}
    coarse::Union{Nothing, CoarsePPEWorkspace{D, T}}
end

function PressureProjectionWorkspace{D, T}(n::Integer) where {D, T}
    return PressureProjectionWorkspace{D, T}(
        CUDA.zeros(T, n),
        CUDA.zeros(T, n),
        CUDA.zeros(T, n),
        CUDA.zeros(T, n),
        CUDA.zeros(T, n),
        CUDA.zeros(UInt8, n),
        CUDA.zeros(Float64, 8),
        nothing,
    )
end

function _cp_take_scratch_slice!(raw_u8::CuVector{UInt8}, offset::Base.RefValue{Int}, ::Type{E}, n::Int) where {E}
    n <= 0 && return CuVector{E}(undef, 0)
    align = 16
    start = ((offset[] + align - 1) ÷ align) * align
    need = n * sizeof(E)
    if start + need <= length(raw_u8)
        offset[] = start + need
        return reinterpret(E, view(raw_u8, (start + 1):(start + need)))
    end
    return nothing
end

mutable struct ConservativePressureWorkspace{D, T, S, L}
    lambda::CuVector{SVector{D, T}}
    r::CuVector{SVector{D, T}}
    p::CuVector{SVector{D, T}}
    Ap::CuVector{SVector{D, T}}     # shared between SpMV output Ap, preconditioned residual z, and ALE dm_dt
    dmat::CuVector{SVector{S, T}}   # regularized diagonal block; D^{-1} computed on the fly via _sym_inv
    active::CuVector{UInt8}
    active_scratch::CuVector{UInt8}
    # Optional outer free-surface skin mask (allocated when free_surface_threshold > 0)
    fs_skin::CuVector{UInt8}
    fs_skin_next::CuVector{UInt8}
    # Scalars layout (16 Float64s):
    #   1..2:  rz[0..1]
    #   4..5:  pAp[0..1]
    #   7..8:  rz_mu[0..1]
    #  10..11: pAp_mu[0..1]
    #  13:     rz_ref (||r_target||_{D^{-1}}^2 for adaptive early-exit)
    #  14:     rz_mu_ref
    scalars::CuVector{Float64}
    # Optional K = 1 pairwise-conservative continuity buffers (empty when apply_to_density = false)
    mu::CuVector{T}
    r_mu::CuVector{T}
    p_mu::CuVector{T}
    Ap_mu::CuVector{T}              # shared between SpMV output Ap_mu and preconditioned residual z_mu
    d_mu::CuVector{T}
    # Optional zero-shear 1st-order bulk divergence damping buffers (empty when bulk_viscosity == 0)
    p_bulk::CuVector{T}
    p_bulk_next::CuVector{T}
    binv::CuVector{SMatrix{D, D, T, L}}
    # Optional 1st-order variational adjoint viscous stress tensor tau_k = mu_k*(G_k+G_k^T)*B_k^{-T} (fluid + wall)
    tau::CuVector{SMatrix{D, D, T, L}}
    # Optional 1st-order velocity gradient G_k = J_k*B_k^{-1} for 4th-order conservative high-pass velocity filter
    vel_grad::CuVector{SMatrix{D, D, T, L}}
    # Optional Transport-Velocity / Variable-Mass Conservative ALE buffers
    shift_vel::CuVector{SVector{D, T}}
    lam_shift::CuVector{SVector{4, Float32}}
    pmass::CuVector{T}
    pmass_half::CuVector{T}
    dm_dt::CuVector{T}
    pmass_ready::Bool
    # Closed-domain volume constraint: per-block Σ m/ρ, the resulting uniform density
    # rate, and the initial fluid volume (empty when volume_conservation == 0)
    volume_partials::CuVector{Float64}
    volume_rate::CuVector{T}
    volume_reference::Float64
    # Set true once prepare_conservative_pressure! has initialized active/fs_skin/p_bulk
    # so the time-stepping loop can run the single-pass fused RHS+Diag+VelFilter+FS setup.
    fused_ready::Bool
    # Set true by RunSimulation when single-GPU fused setup is guaranteed so step-0
    # graph preparation / STOP_REBUILD no-op launches stay on the fused path without
    # lazily allocating `binv` or compiling unfused kernels.
    prefer_fused::Bool
    # Tracks whether fluid-only partitioned workspaces have completed the initial reorder.
    partitioned_order_ready::Bool
    # Optional 2-level coarse-grid workspace & Float32 mixed-precision defect-correction workspace
    coarse::Union{Nothing, CoarseCPWorkspace{D, T, S}}
    mixed::Union{Nothing, MixedF32CPWorkspace{D, S}}
    ppe::Union{Nothing, PressureProjectionWorkspace{D, T}}
    # Multi-rate solve counter
    call_counter::Int
end

function ConservativePressureWorkspace{D, T}(n::Integer;
                                             apply_to_density::Bool = true,
                                             bulk_viscosity::Bool = false,
                                             need_binv::Bool = bulk_viscosity,
                                             prefer_fused::Bool = false,
                                             mixed_precision::Bool = false,
                                             pressure_projection::Bool = false,
                                             conservative_viscosity::Bool = false,
                                             velocity_filter::Bool = false,
                                             advect_shift::Bool = false,
                                             variable_mass::Bool = false,
                                             volume_conservation::Bool = false,
                                             free_surface::Bool = false,
                                             n_tau::Integer = n,
                                             n_total::Integer = n,
                                             r_scratch = nothing,
                                             reorder_scratch = nothing) where {D, T}
    S = (D * (D + 1)) ÷ 2
    L = D * D
    n_i = Int(n)
    n_fs = free_surface ? n_i : 0
    n_mu = apply_to_density ? n_i : 0
    n_bk = bulk_viscosity ? n_i : 0
    n_bv = (bulk_viscosity && need_binv) ? n_i : 0
    n_tv = conservative_viscosity ? Int(n_tau) : 0
    n_vg = velocity_filter ? n_i : 0
    n_sv = advect_shift ? n_i : 0
    n_ls = (D == 2 && T === Float32 && advect_shift) ? n_i : 0
    n_pm = variable_mass ? n_i : 0

    r_buf = if r_scratch !== nothing && n_i > 0 && sizeof(r_scratch) >= n_i * sizeof(SVector{D, T})
        r_u8 = reinterpret(UInt8, r_scratch)
        reinterpret(SVector{D, T}, view(r_u8, 1:(n_i * sizeof(SVector{D, T}))))
    else
        CUDA.zeros(SVector{D, T}, n_i)
    end

    p_buf = nothing
    p_bulk_next_buf = nothing
    active_scratch_buf = nothing
    fs_skin_next_buf = nothing
    if reorder_scratch !== nothing && n_i > 0
        raw_u8 = reinterpret(UInt8, reorder_scratch)
        off = Ref(0)
        p_bytes = n_i * sizeof(SVector{D, T})
        aux_bytes = n_bk * sizeof(T) + n_i + n_fs
        if p_bytes <= length(raw_u8) && p_bytes >= aux_bytes
            p_buf = _cp_take_scratch_slice!(raw_u8, off, SVector{D, T}, n_i)
            n_bk > 0 && (p_bulk_next_buf = _cp_take_scratch_slice!(raw_u8, off, T, n_bk))
            active_scratch_buf = _cp_take_scratch_slice!(raw_u8, off, UInt8, n_i)
            n_fs > 0 && (fs_skin_next_buf = _cp_take_scratch_slice!(raw_u8, off, UInt8, n_fs))
        else
            n_bk > 0 && (p_bulk_next_buf = _cp_take_scratch_slice!(raw_u8, off, T, n_bk))
            active_scratch_buf = _cp_take_scratch_slice!(raw_u8, off, UInt8, n_i)
            n_fs > 0 && (fs_skin_next_buf = _cp_take_scratch_slice!(raw_u8, off, UInt8, n_fs))
            p_buf = _cp_take_scratch_slice!(raw_u8, off, SVector{D, T}, n_i)
        end
    end
    p_vec = p_buf === nothing ? CUDA.zeros(SVector{D, T}, n_i) : p_buf
    active_scratch_vec = active_scratch_buf === nothing ? CUDA.zeros(UInt8, n_i) : active_scratch_buf
    fs_skin_next_vec = n_fs == 0 ? CUDA.zeros(UInt8, 0) :
        (fs_skin_next_buf === nothing ? CUDA.zeros(UInt8, n_fs) : fs_skin_next_buf)
    p_bulk_next_vec = n_bk == 0 ? CUDA.zeros(T, 0) :
        (p_bulk_next_buf === nothing ? CUDA.zeros(T, n_bk) : p_bulk_next_buf)

    Ap_vec = CUDA.zeros(SVector{D, T}, n_i)
    dm_dt_vec = n_pm == 0 ? CUDA.zeros(T, 0) : view(reinterpret(T, Ap_vec), 1:n_pm)

    mixed = (mixed_precision && T === Float64) ? MixedF32CPWorkspace{D, S}(n_i; apply_to_density, n_total = Int(n_total)) : nothing
    ppe = pressure_projection ? PressureProjectionWorkspace{D, T}(n_i) : nothing
    return ConservativePressureWorkspace{D, T, S, L}(
        CUDA.zeros(SVector{D, T}, n_i),
        r_buf,
        p_vec,
        Ap_vec,
        CUDA.zeros(SVector{S, T}, n_i),
        CUDA.zeros(UInt8, n_i),
        active_scratch_vec,
        CUDA.zeros(UInt8, n_fs),
        fs_skin_next_vec,
        CUDA.zeros(Float64, 16),
        CUDA.zeros(T, n_mu),
        CUDA.zeros(T, n_mu),
        CUDA.zeros(T, n_mu),
        CUDA.zeros(T, n_mu),
        CUDA.zeros(T, n_mu),
        CUDA.zeros(T, n_bk),
        p_bulk_next_vec,
        CUDA.zeros(SMatrix{D, D, T, L}, n_bv),
        CUDA.zeros(SMatrix{D, D, T, L}, n_tv),
        CUDA.zeros(SMatrix{D, D, T, L}, n_vg),
        CUDA.zeros(SVector{D, T}, n_sv),
        CUDA.zeros(SVector{4, Float32}, n_ls),
        CUDA.zeros(T, n_pm),
        CUDA.zeros(T, n_pm),
        dm_dt_vec,
        false,
        CUDA.zeros(Float64, volume_conservation ? cld(n, _CP_VEC_THREADS) : 0),
        CUDA.zeros(T, volume_conservation ? 1 : 0),
        0.0,
        false,
        prefer_fused,
        false,
        nothing,
        mixed,
        ppe,
        0,
    )
end

struct ConservativePressureState{D, T, S, L}
    cfg::ConservativePressure{T}
    ws::ConservativePressureWorkspace{D, T, S, L}
end

@inline _cp_uses_advect_shift(cfg::ConservativePressure) =
    (cfg.shifting_mode === :transport_velocity || cfg.shifting_mode === :conservative_ale) &&
    (cfg.shifting_pressure > zero(cfg.shifting_pressure) ||
     cfg.shifting_pressure_coeff > zero(cfg.shifting_pressure_coeff) ||
     cfg.shifting_flow_coeff > zero(cfg.shifting_flow_coeff))
@inline _cp_uses_advect_shift(::Nothing) = false
@inline _cp_uses_advect_shift(st::ConservativePressureState) = _cp_uses_advect_shift(st.cfg)

@inline _cp_uses_var_mass(cfg::ConservativePressure) =
    _cp_uses_advect_shift(cfg) && cfg.shifting_mode === :conservative_ale
@inline _cp_uses_var_mass(::Nothing) = false
@inline _cp_uses_var_mass(st::ConservativePressureState) = _cp_uses_var_mass(st.cfg)

@inline _cp_mass(::Nothing, ::Int32, m₀::T) where {T} = m₀
@inline _cp_mass(pmass, i::Int32, ::T) where {T} = @inbounds pmass[i]

# Smooth C¹ pairwise-symmetric mass-bound flux limiter keeping every particle strictly
# inside [0.5 m₀, 1.5 m₀] without breaking q_ij = -q_ji (exact global mass, linear
# momentum, kinetic-energy neutrality, and Galilean invariance to machine precision).
const _cp_limit_mass_flux = _ale_limit_mass_flux

"""
Reject options that the selected driver would otherwise silently ignore.
"""
validate_conservative_pressure(::Nothing; kwargs...) = nothing
function validate_conservative_pressure(cfg::ConservativePressure; rk4::Bool = false, open_boundaries::Bool = false, dual_gpu::Bool = false)
    rk4 && _cp_uses_advect_shift(cfg) &&
        throw(ArgumentError("ConservativePressure shifting_mode = :$(cfg.shifting_mode) requires SymplecticTimeStepping or SingleNeighborTimeStepping: RK4 stages do not advect particles with the shifting velocity"))
    open_boundaries && cfg.volume_conservation > 0 &&
        throw(ArgumentError("ConservativePressure volume_conservation requires a constant fluid volume and cannot be combined with open boundaries"))
    dual_gpu && (cfg.volume_conservation > 0 || cfg.uniform_initial_volume) &&
        throw(ArgumentError("ConservativePressure volume_conservation and uniform_initial_volume are not available in dual-GPU runs"))
    return nothing
end

ConservativePressureState(::Nothing, ::Val{D}, ::Type{T}, n::Integer; kwargs...) where {D, T} = nothing
function ConservativePressureState(cfg::ConservativePressure, ::Val{D}, ::Type{T}, n::Integer;
                                   n_tau::Integer = n,
                                   n_total::Integer = n,
                                   need_binv::Bool = cfg.bulk_viscosity > zero(cfg.bulk_viscosity),
                                   prefer_fused::Bool = false,
                                   r_scratch = nothing,
                                   reorder_scratch = nothing) where {D, T}
    cfg_t = ConservativePressure{T}(cfg.iterations, cfg.omega, cfg.free_surface_threshold,
                                    cfg.max_correction_ratio, cfg.apply_to_density, cfg.bulk_viscosity,
                                    cfg.tolerance, cfg.predictor_iterations, cfg.solve_every,
                                    cfg.mu_iterations, cfg.coarse_grid, cfg.mixed_precision,
                                    cfg.regularization, cfg.regularization_radius, cfg.regularization_damping,
                                    cfg.edge_weight, cfg.shifting_pressure, cfg.shifting_mode,
                                    cfg.shifting_damping, cfg.pressure_projection,
                                    cfg.pressure_projection_every, cfg.pressure_projection_iterations,
                                    cfg.pressure_projection_coarse, cfg.pressure_projection_screen,
                                    cfg.conservative_viscosity, cfg.salih_consistent_operators,
                                    cfg.velocity_filter, cfg.shifting_pressure_coeff, cfg.shifting_flow_coeff,
                                    cfg.volume_conservation, cfg.uniform_initial_volume)
    adv_shift = _cp_uses_advect_shift(cfg)
    var_mass = adv_shift && cfg.shifting_mode === :conservative_ale
    ws = ConservativePressureWorkspace{D, T}(n;
        apply_to_density = cfg.apply_to_density,
        bulk_viscosity = cfg.bulk_viscosity > zero(cfg.bulk_viscosity),
        need_binv = need_binv,
        prefer_fused = prefer_fused,
        mixed_precision = cfg.mixed_precision,
        pressure_projection = cfg.pressure_projection > zero(cfg.pressure_projection),
        conservative_viscosity = cfg.conservative_viscosity > zero(cfg.conservative_viscosity),
        velocity_filter = cfg.velocity_filter > zero(cfg.velocity_filter),
        advect_shift = adv_shift,
        variable_mass = var_mass,
        volume_conservation = cfg.volume_conservation > zero(cfg.volume_conservation),
        free_surface = cfg.free_surface_threshold > zero(cfg.free_surface_threshold),
        n_tau = n_tau,
        n_total = n_total,
        r_scratch = r_scratch,
        reorder_scratch = reorder_scratch)
    S = (D * (D + 1)) ÷ 2
    L = D * D
    return ConservativePressureState{D, T, S, L}(cfg_t, ws)
end

const _CP_THREADS = 128
const _CP_VEC_THREADS = 256
const _CP_FULL_MASK = UInt32(0xffffffff)

@inline function _cp_red_add_f32_ptr!(ptr::UInt64, val::Float32)
    Base.llvmcall(
        ("""
         define void @entry(i64 %p, float %v) alwaysinline {
             call void asm sideeffect "red.relaxed.gpu.global.add.f32 [\$0], \$1;", "l,f"(i64 %p, float %v)
             ret void
         }
         """, "entry"),
        Nothing, Tuple{UInt64, Float32}, ptr, val)
    return nothing
end

@inline function _cp_atomic_add_val!(arr::CuDeviceArray{Float32}, lin::Int32, val::Float32)
    base = UInt64(reinterpret(UInt, pointer(arr, lin)))
    _cp_red_add_f32_ptr!(base, val)
    return nothing
end
@inline function _cp_atomic_add_val!(arr::CuDeviceArray{Float64}, lin::Int32, val::Float64)
    CUDA.atomic_add!(reinterpret(Core.LLVMPtr{Float64, 1}, pointer(arr, lin)), val)
    return nothing
end
@inline function _cp_atomic_add_svec!(arr::CuDeviceArray{SVector{M, Float32}}, lin::Int32, v::SVector{M, Float32}) where {M}
    base = UInt64(reinterpret(UInt, pointer(arr, lin)))
    for k in 1:M
        _cp_red_add_f32_ptr!(base + UInt64(4 * (k - 1)), @inbounds v[k])
    end
    return nothing
end
@inline function _cp_atomic_add_svec!(arr::CuDeviceArray{SVector{M, Float64}}, lin::Int32, v::SVector{M, Float64}) where {M}
    base_ptr = reinterpret(Core.LLVMPtr{Float64, 1}, pointer(arr, lin))
    for k in 1:M
        CUDA.atomic_add!(base_ptr + 8 * (k - 1), @inbounds v[k])
    end
    return nothing
end

@inline _cp_sym_outer(cij::T, x::SVector{2, T}) where {T} =
    SVector{3, T}(cij * x[1] * x[1], cij * x[1] * x[2], cij * x[2] * x[2])
@inline _cp_sym_outer(cij::T, x::SVector{3, T}) where {T} =
    SVector{6, T}(cij * x[1] * x[1], cij * x[1] * x[2], cij * x[1] * x[3],
                  cij * x[2] * x[2], cij * x[2] * x[3], cij * x[3] * x[3])

@inline _cp_coarse_shift(r::Int32) = r <= Int32(1) ? Int32(0) : (r <= Int32(2) ? Int32(1) : Int32(2))

@inline function _cp_coarse_coords(grid::CellGrid{2}, c::Int32, shifts::NTuple{2, Int32}, cdims::NTuple{2, Int32})
    l = local_coords(grid, c)
    return (clamp(l[1] >> shifts[1], Int32(0), cdims[1] - Int32(1)),
            clamp(l[2] >> shifts[2], Int32(0), cdims[2] - Int32(1)))
end
@inline function _cp_coarse_coords(grid::CellGrid{3}, c::Int32, shifts::NTuple{3, Int32}, cdims::NTuple{3, Int32})
    l = local_coords(grid, c)
    return (clamp(l[1] >> shifts[1], Int32(0), cdims[1] - Int32(1)),
            clamp(l[2] >> shifts[2], Int32(0), cdims[2] - Int32(1)),
            clamp(l[3] >> shifts[3], Int32(0), cdims[3] - Int32(1)))
end

@inline _cp_coarse_lin(cc::NTuple{2, Int32}, cdims::NTuple{2, Int32}) =
    Int32(1) + cc[1] + cdims[1] * cc[2]
@inline _cp_coarse_lin(cc::NTuple{3, Int32}, cdims::NTuple{3, Int32}) =
    Int32(1) + cc[1] + cdims[1] * (cc[2] + cdims[2] * cc[3])

@inline function _cp_coarse_slot(ci::NTuple{2, Int32}, cj::NTuple{2, Int32})
    dx = cj[1] - ci[1]; dy = cj[2] - ci[2]
    (abs(dx) <= Int32(1) && abs(dy) <= Int32(1)) || return Int32(0)
    code = (dx + Int32(1)) + Int32(3) * (dy + Int32(1))
    return code == Int32(4) ? Int32(0) : (code < Int32(4) ? code + Int32(1) : code)
end
@inline function _cp_coarse_slot(ci::NTuple{3, Int32}, cj::NTuple{3, Int32})
    dx = cj[1] - ci[1]; dy = cj[2] - ci[2]; dz = cj[3] - ci[3]
    (abs(dx) <= Int32(1) && abs(dy) <= Int32(1) && abs(dz) <= Int32(1)) || return Int32(0)
    code = (dx + Int32(1)) + Int32(3) * ((dy + Int32(1)) + Int32(3) * (dz + Int32(1)))
    return code == Int32(13) ? Int32(0) : (code < Int32(13) ? code + Int32(1) : code)
end

# Single-barrier 4-value Float64 block reduction for fused 1-sync CG (gamma, delta, gamma_mu, delta_mu)
@inline function _block_atomic_add4_f64!(buf, idx1::Int32, val1::Float64, idx2::Int32, val2::Float64,
                                         idx3::Int32, val3::Float64, idx4::Int32, val4::Float64,
                                         ::Val{NWarps} = Val(4)) where {NWarps}
    v1 = val1; v2 = val2; v3 = val3; v4 = val4
    for d in (Int32(16), Int32(8), Int32(4), Int32(2), Int32(1))
        v1 += CUDA.shfl_down_sync(0xffffffff, v1, d)
        v2 += CUDA.shfl_down_sync(0xffffffff, v2, d)
        v3 += CUDA.shfl_down_sync(0xffffffff, v3, d)
        v4 += CUDA.shfl_down_sync(0xffffffff, v4, d)
    end
    smem = CUDA.CuStaticSharedArray(Float64, (4, NWarps))
    tid = threadIdx().x
    lane = (tid - Int32(1)) & Int32(31)
    warp = ((tid - Int32(1)) >> Int32(5)) + Int32(1)
    if lane == Int32(0)
        @inbounds smem[1, warp] = v1
        @inbounds smem[2, warp] = v2
        @inbounds smem[3, warp] = v3
        @inbounds smem[4, warp] = v4
    end
    CUDA.sync_threads()
    if tid == Int32(1)
        t1 = 0.0; t2 = 0.0; t3 = 0.0; t4 = 0.0
        for w in 1:NWarps
            t1 += @inbounds smem[1, w]
            t2 += @inbounds smem[2, w]
            t3 += @inbounds smem[3, w]
            t4 += @inbounds smem[4, w]
        end
        t1 != 0.0 && CUDA.atomic_add!(pointer(buf, idx1), t1)
        t2 != 0.0 && CUDA.atomic_add!(pointer(buf, idx2), t2)
        t3 != 0.0 && CUDA.atomic_add!(pointer(buf, idx3), t3)
        t4 != 0.0 && CUDA.atomic_add!(pointer(buf, idx4), t4)
    end
    return nothing
end

@inline _sym_mul(m::SVector{3, T}, v::SVector{2, T}) where {T} =
    SVector{2, T}(m[1] * v[1] + m[2] * v[2], m[2] * v[1] + m[3] * v[2])

@inline _sym_mul(m::SVector{6, T}, v::SVector{3, T}) where {T} =
    SVector{3, T}(
        m[1] * v[1] + m[2] * v[2] + m[3] * v[3],
        m[2] * v[1] + m[4] * v[2] + m[5] * v[3],
        m[3] * v[1] + m[5] * v[2] + m[6] * v[3],
    )

@inline function _sym_inv(m::SVector{3, T}) where {T}
    a11 = m[1]; a12 = m[2]; a22 = m[3]
    detM = a11 * a22 - a12 * a12
    if !(detM > zero(T))
        return zero(SVector{3, T})
    end
    invdet = one(T) / detM
    return SVector{3, T}(a22 * invdet, -a12 * invdet, a11 * invdet)
end

@inline function _sym_inv(m::SVector{6, T}) where {T}
    a11 = m[1]; a12 = m[2]; a13 = m[3]
    a22 = m[4]; a23 = m[5]; a33 = m[6]
    c11 = a22 * a33 - a23 * a23
    c22 = a11 * a33 - a13 * a13
    c33 = a11 * a22 - a12 * a12
    c12 = a13 * a23 - a12 * a33
    c13 = a12 * a23 - a13 * a22
    c23 = a12 * a13 - a11 * a23
    detM = a11 * c11 + a12 * c12 + a13 * c13
    if !(detM > zero(T))
        return zero(SVector{6, T})
    end
    invdet = one(T) / detM
    return SVector{6, T}(c11 * invdet, c12 * invdet, c13 * invdet,
                         c22 * invdet, c23 * invdet, c33 * invdet)
end

@inline _cp_inv_d(r2::Float32, ::Val{true}) = CUDA.rsqrt(r2)
@inline _cp_inv_d(r2::T, ::Val{FM}) where {T, FM} = one(T) / sqrt(r2)

@inline function _cp_radial_c_and_w(SimKernel, q::T, xij::SVector{D, T}, d::T, inv_d::T, ViVj::T) where {D, T}
    if has_radial_gradient(SimKernel)
        abs_rf = abs(radial_gradient_factor(SimKernel, q, d))
        cij = ViVj * abs_rf * inv_d
        return cij, cij * (d * d)
    end
    wij = ViVj * abs(dot(∇Wᵢⱼ(SimKernel, q, xij, d), xij * inv_d))
    return wij * (inv_d * inv_d), wij
end

@inline function _cp_radial_c(SimKernel, q::T, xij::SVector{D, T}, d::T, inv_d::T, ViVj::T) where {D, T}
    if has_radial_gradient(SimKernel)
        return ViVj * abs(radial_gradient_factor(SimKernel, q, d)) * inv_d
    end
    return ViVj * abs(dot(∇Wᵢⱼ(SimKernel, q, xij, d), xij * inv_d)) * (inv_d * inv_d)
end

# Decoupled symmetric positive Graph-Laplacian edge weight c_ij = w_ij / d^2 (scaled by 8*αD_grad*H = 10*αD/h
# to match |∇W_C2| units & magnitude across dimensions and resolutions). Compiles away completely for :kernel.
@inline function _cp_gl_c(SimKernel, q::T, xij::SVector{D, T}, d::T, inv_d::T, ViVj::T, ::Val{EW}) where {D, T, EW}
    if EW === :kernel
        return _cp_radial_c(SimKernel, q, xij, d, inv_d, ViVj)
    end
    s = max(one(T) - d * SimKernel.H⁻¹, zero(T))
    scale = T(8) * SimKernel.αD_grad
    if EW === :linear2
        return ViVj * scale * (s * s) * inv_d
    elseif EW === :linear25
        return ViVj * scale * (s * s * sqrt(s)) * inv_d
    elseif EW === :linear1
        return ViVj * scale * s * inv_d
    elseif EW === :flat2
        return ViVj * (scale * SimKernel.H) * (s * s) * (inv_d * inv_d)
    elseif EW === :flat1
        return ViVj * (scale * SimKernel.H) * s * (inv_d * inv_d)
    end
    return _cp_radial_c(SimKernel, q, xij, d, inv_d, ViVj)
end

@inline function _cp_gl_c_and_w(SimKernel, q::T, xij::SVector{D, T}, d::T, inv_d::T, ViVj::T, ::Val{EW}) where {D, T, EW}
    if EW === :kernel
        return _cp_radial_c_and_w(SimKernel, q, xij, d, inv_d, ViVj)
    end
    cij = _cp_gl_c(SimKernel, q, xij, d, inv_d, ViVj, Val(EW))
    return cij, cij * (d * d)
end

@inline _cp_inv_rho(::Nothing, Density, j::Int32, ::Type{T}) where {T} = one(T) / @inbounds(Density[j])
@inline _cp_inv_rho(InvDensity, Density, j::Int32, ::Type{T}) where {T} = @inbounds InvDensity[j]

@inline _cp_pressure(::Nothing, Density, j::Int32, c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T) where {T} =
    EquationOfStateGamma7(@inbounds(Density[j]), c₀, ρ₀, ρ₀⁻¹, p_bg)
@inline _cp_pressure(Pressure, Density, j::Int32, c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T) where {T} =
    @inbounds Pressure[j]

@inline function _cp_pair_rel_and_lz(x::SVector{2, TP}, c::Int32, grid::AbstractCellGrid{2}, s, ::Type{T}) where {TP, T}
    return SVector{2, T}(x - cell_anchor(global_coords(grid, c), s, TP)), Int32(0)
end
@inline function _cp_pair_rel_and_lz(x::SVector{3, TP}, c::Int32, grid::CellGrid{3}, s, ::Type{T}) where {TP, T}
    l = local_coords(grid, c)
    cg = (grid.origin[1] + l[1], grid.origin[2] + l[2], grid.origin[3] + l[3])
    return SVector{3, T}(x - cell_anchor(cg, s, TP)), l[3]
end
@inline function _cp_pair_rel_and_lz(x::SVector{3, TP}, c::Int32, grid::LoadedBrickGrid{3}, s, ::Type{T}) where {TP, T}
    cg = global_coords(grid, c)
    return SVector{3, T}(x - cell_anchor(cg, s, TP)), cg[3] - grid.meta.origin[3]
end

# Closed-form regularized symmetric 2x2 / 3x3 inverse for D_i (compact upper-triangular storage)
@inline function _reg_sym_inv(M::SMatrix{2, 2, T, 4}) where {T}
    trM = M[1, 1] + M[2, 2]
    if !(trM > zero(T))
        return false, zero(SVector{3, T}), zero(SVector{3, T})
    end
    reg = (T === Float32 ? T(1e-5) : T(1e-7)) * (trM * T(0.5))
    a11 = M[1, 1] + reg
    a22 = M[2, 2] + reg
    a12 = T(0.5) * (M[1, 2] + M[2, 1])
    detM = a11 * a22 - a12 * a12
    tol = (T === Float32 ? T(1e-5) : T(1e-11)) * trM * trM
    if !(detM > tol)
        return false, zero(SVector{3, T}), zero(SVector{3, T})
    end
    invdet = one(T) / detM
    Dreg = SVector{3, T}(a11, a12, a22)
    Dinv = SVector{3, T}(a22 * invdet, -a12 * invdet, a11 * invdet)
    return true, Dreg, Dinv
end

@inline function _reg_sym_inv(M::SMatrix{3, 3, T, 9}) where {T}
    trM = M[1, 1] + M[2, 2] + M[3, 3]
    if !(trM > zero(T))
        return false, zero(SVector{6, T}), zero(SVector{6, T})
    end
    reg = (T === Float32 ? T(1e-5) : T(1e-7)) * (trM * T(1 / 3))
    a11 = M[1, 1] + reg; a22 = M[2, 2] + reg; a33 = M[3, 3] + reg
    a12 = T(0.5) * (M[1, 2] + M[2, 1])
    a13 = T(0.5) * (M[1, 3] + M[3, 1])
    a23 = T(0.5) * (M[2, 3] + M[3, 2])
    c11 = a22 * a33 - a23 * a23
    c22 = a11 * a33 - a13 * a13
    c33 = a11 * a22 - a12 * a12
    c12 = a13 * a23 - a12 * a33
    c13 = a12 * a23 - a13 * a22
    c23 = a12 * a13 - a11 * a23
    detM = a11 * c11 + a12 * c12 + a13 * c13
    tol = (T === Float32 ? T(1e-5) : T(1e-11)) * trM * trM * trM
    if !(detM > tol)
        return false, zero(SVector{6, T}), zero(SVector{6, T})
    end
    invdet = one(T) / detM
    Dreg = SVector{6, T}(a11, a12, a13, a22, a23, a33)
    Dinv = SVector{6, T}(c11 * invdet, c12 * invdet, c13 * invdet,
                         c22 * invdet, c23 * invdet, c33 * invdet)
    return true, Dreg, Dinv
end

# Well-conditioned 2x2 / 3x3 renormalization matrix inverse B_i^{-1}
@inline function _safe_B_inv(B::SMatrix{2, 2, T, 4}) where {T}
    trB = B[1, 1] + B[2, 2]
    detB = B[1, 1] * B[2, 2] - B[1, 2] * B[2, 1]
    if trB > T(1.0) && detB > T(0.25)
        invdet = one(T) / detB
        return true, SMatrix{2, 2, T, 4}(B[2, 2] * invdet, -B[2, 1] * invdet, -B[1, 2] * invdet, B[1, 1] * invdet)
    end
    return false, zero(SMatrix{2, 2, T, 4})
end

@inline function _safe_B_inv(B::SMatrix{3, 3, T, 9}) where {T}
    trB = B[1, 1] + B[2, 2] + B[3, 3]
    c11 = B[2, 2] * B[3, 3] - B[2, 3] * B[3, 2]
    c12 = B[2, 3] * B[3, 1] - B[2, 1] * B[3, 3]
    c13 = B[2, 1] * B[3, 2] - B[2, 2] * B[3, 1]
    detB = B[1, 1] * c11 + B[1, 2] * c12 + B[1, 3] * c13
    if trB > T(1.5) && detB > T(0.15)
        return true, inv(B)
    end
    return false, zero(SMatrix{3, 3, T, 9})
end

# Scale-invariant conditioning check for compactly weighted gradient moment matrices B_c.
@inline function _safe_B_inv_scaled(B::SMatrix{2, 2, T, 4}) where {T}
    trB = B[1, 1] + B[2, 2]
    detB = B[1, 1] * B[2, 2] - B[1, 2] * B[2, 1]
    if trB > T(1e-6) && detB > T(0.0625) * (trB * trB)
        invdet = one(T) / detB
        return true, SMatrix{2, 2, T, 4}(B[2, 2] * invdet, -B[2, 1] * invdet, -B[1, 2] * invdet, B[1, 1] * invdet)
    end
    return false, zero(SMatrix{2, 2, T, 4})
end

@inline function _safe_B_inv_scaled(B::SMatrix{3, 3, T, 9}) where {T}
    trB = B[1, 1] + B[2, 2] + B[3, 3]
    c11 = B[2, 2] * B[3, 3] - B[2, 3] * B[3, 2]
    c12 = B[2, 3] * B[3, 1] - B[2, 1] * B[3, 3]
    c13 = B[2, 1] * B[3, 2] - B[2, 2] * B[3, 1]
    detB = B[1, 1] * c11 + B[1, 2] * c12 + B[1, 3] * c13
    s = trB / T(3)
    if s > T(1e-6) && detB > T(0.15) * (s * s * s)
        return true, inv(B)
    end
    return false, zero(SMatrix{3, 3, T, 9})
end

@inline function _block_atomic_add_f64!(buf, idx::Int32, val::Float64, ::Val{NWarps} = Val(4)) where {NWarps}
    v = val
    v += CUDA.shfl_down_sync(0xffffffff, v, Int32(16))
    v += CUDA.shfl_down_sync(0xffffffff, v, Int32(8))
    v += CUDA.shfl_down_sync(0xffffffff, v, Int32(4))
    v += CUDA.shfl_down_sync(0xffffffff, v, Int32(2))
    v += CUDA.shfl_down_sync(0xffffffff, v, Int32(1))
    smem = CUDA.CuStaticSharedArray(Float64, NWarps)
    tid = threadIdx().x
    lane = (tid - Int32(1)) & Int32(31)
    warp = ((tid - Int32(1)) >> Int32(5)) + Int32(1)
    if lane == Int32(0)
        @inbounds smem[warp] = v
    end
    CUDA.sync_threads()
    if tid == Int32(1)
        tot = 0.0
        for w in 1:NWarps
            tot += @inbounds smem[w]
        end
        if tot != 0.0
            CUDA.atomic_add!(pointer(buf, idx), tot)
        end
    end
    return nothing
end

# Single-barrier dual Float64 block reduction for fused (lambda, mu) solves
@inline function _block_atomic_add2_f64!(buf, idx1::Int32, val1::Float64, idx2::Int32, val2::Float64,
                                         ::Val{NWarps} = Val(4)) where {NWarps}
    v1 = val1
    v2 = val2
    v1 += CUDA.shfl_down_sync(0xffffffff, v1, Int32(16))
    v2 += CUDA.shfl_down_sync(0xffffffff, v2, Int32(16))
    v1 += CUDA.shfl_down_sync(0xffffffff, v1, Int32(8))
    v2 += CUDA.shfl_down_sync(0xffffffff, v2, Int32(8))
    v1 += CUDA.shfl_down_sync(0xffffffff, v1, Int32(4))
    v2 += CUDA.shfl_down_sync(0xffffffff, v2, Int32(4))
    v1 += CUDA.shfl_down_sync(0xffffffff, v1, Int32(2))
    v2 += CUDA.shfl_down_sync(0xffffffff, v2, Int32(2))
    v1 += CUDA.shfl_down_sync(0xffffffff, v1, Int32(1))
    v2 += CUDA.shfl_down_sync(0xffffffff, v2, Int32(1))
    smem = CUDA.CuStaticSharedArray(Float64, (2, NWarps))
    tid = threadIdx().x
    lane = (tid - Int32(1)) & Int32(31)
    warp = ((tid - Int32(1)) >> Int32(5)) + Int32(1)
    if lane == Int32(0)
        @inbounds smem[1, warp] = v1
        @inbounds smem[2, warp] = v2
    end
    CUDA.sync_threads()
    if tid == Int32(1)
        tot1 = 0.0
        tot2 = 0.0
        for w in 1:NWarps
            tot1 += @inbounds smem[1, w]
            tot2 += @inbounds smem[2, w]
        end
        if tot1 != 0.0
            CUDA.atomic_add!(pointer(buf, idx1), tot1)
        end
        if tot2 != 0.0
            CUDA.atomic_add!(pointer(buf, idx2), tot2)
        end
    end
    return nothing
end

@inline _cp_step_active(::Nothing) = true
@inline _cp_step_active(step) = step_active(step)

struct _SolveStep{S}
    step::S
    every::Int32
end
Adapt.adapt_structure(to, s::_SolveStep) = _SolveStep(Adapt.adapt(to, s.step), s.every)
@inline _cp_step_active(s::_SolveStep{<:HostStep}) = true
@inline _cp_step_active(s::_SolveStep) =
    step_active(s.step) && ((@inbounds s.step.i[I_ITER]) % s.every == Int32(0))

struct _SkipSolveStep{S}
    step::S
    every::Int32
end
Adapt.adapt_structure(to, s::_SkipSolveStep) = _SkipSolveStep(Adapt.adapt(to, s.step), s.every)
@inline _cp_step_active(s::_SkipSolveStep{<:HostStep}) = false
@inline _cp_step_active(s::_SkipSolveStep) =
    step_active(s.step) && ((@inbounds s.step.i[I_ITER]) % s.every != Int32(0))

# ---------------------------------------------------------------------------
# Unified Setup, Block-PCG SpMV/Update, and Apply Kernels (K = D)
# ---------------------------------------------------------------------------

function _cp_reorder_state_kernel!(dst_lam, src_lam, dst_act, src_act, perm, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        p = perm[i]
        dst_lam[i] = src_lam[p]
        dst_act[i] = src_act[p]
    end
    return nothing
end

function _cp_reorder_lambda_kernel!(dst, src, perm, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds dst[i] = src[perm[i]]
    return nothing
end

# Permute a D×D matrix field column-wise through SVector{D} scratch buffers so the
# persistent field keeps its device pointer (CUDA-graph safe) without extra memory.
function _cp_reorder_mat_gather_kernel!(c1, c2, c3, src, perm, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        G = src[perm[i]]
        D = size(G, 1)
        c1[i] = G[:, 1]
        c2[i] = G[:, 2]
        D == 3 && (c3[i] = G[:, 3])
    end
    return nothing
end

function _cp_reorder_mat_scatter_kernel!(dst, c1, c2, c3, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        D = length(eltype(c1))
        dst[i] = D == 2 ? hcat(c1[i], c2[i]) : hcat(c1[i], c2[i], c3[i])
    end
    return nothing
end

reorder_conservative_pressure!(::Nothing, perm, grid_host = nothing, n_active = nothing) = nothing
function _cp_pack_lam_shift_kernel!(lam_shift, lam, shift_vel, active, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        if active[i] != UInt8(0)
            li = lam[i]
            sv = shift_vel[i]
            lam_shift[i] = SVector{4, Float32}(Float32(li[1]), Float32(li[2]), Float32(sv[1]), Float32(sv[2]))
        else
            lam_shift[i] = zero(SVector{4, Float32})
        end
    end
    return nothing
end

function reorder_conservative_pressure!(st::ConservativePressureState{D, T}, perm, grid_host = nothing,
                                        n_active = nothing) where {D, T}
    ws = st.ws
    cap = length(ws.lambda)
    cap <= 0 && return nothing
    # On fluid-only partitioned workspaces (cap < length(perm)), the very first
    # cell-list rebuild converts initial geometry order into [1:n_fluid | n_fluid+1:N]
    # before prepare_conservative_pressure! has run; all fluid arrays are still zero
    # or uniform m₀, and old indices in perm[1:n_fluid] can exceed cap.
    if cap < length(perm) && !ws.partitioned_order_ready
        ws.partitioned_order_ready = true
        if st.cfg.coarse_grid && grid_host isa CellGrid
            _ensure_coarse_workspace!(ws, grid_host)
        end
        if ws.ppe !== nothing && st.cfg.pressure_projection_coarse && grid_host isa CellGrid
            _ensure_coarse_ppe_workspace!(ws.ppe, grid_host)
        end
        return nothing
    end
    n_re = n_active === nothing ? cap : min(cap, Int(n_active))
    n_re <= 0 && return nothing
    n = Int32(n_re)
    blocks = cld(n_re, _CP_VEC_THREADS)
    # Use ONLY ws.Ap and ws.dmat as reorder scratch (never ws.r, ws.p, ws.p_bulk_next,
    # ws.active_scratch, or ws.fs_skin_next, which may alias cl.Perm/cl.CellIDScratch
    # or gpu.Acceleration during steps). Keep persistent workspace device pointers
    # invariant across rebuilds so captured CUDA step graphs never observe rotated pointers.
    @cuda threads=_CP_VEC_THREADS blocks=blocks _cp_reorder_lambda_kernel!(ws.Ap, ws.lambda, perm, n)
    copyto!(ws.lambda, 1, ws.Ap, 1, n_re)
    u8_tmp = view(reinterpret(UInt8, ws.Ap), 1:n_re)
    @cuda threads=_CP_VEC_THREADS blocks=blocks _cp_reorder_lambda_kernel!(u8_tmp, ws.active, perm, n)
    copyto!(ws.active, 1, u8_tmp, 1, n_re)
    if !isempty(ws.fs_skin)
        @cuda threads=_CP_VEC_THREADS blocks=blocks _cp_reorder_lambda_kernel!(u8_tmp, ws.fs_skin, perm, n)
        copyto!(ws.fs_skin, 1, u8_tmp, 1, n_re)
    end
    t_tmp = view(reinterpret(T, ws.Ap), 1:n_re)
    if !isempty(ws.p_bulk)
        @cuda threads=_CP_VEC_THREADS blocks=blocks _cp_reorder_lambda_kernel!(t_tmp, ws.p_bulk, perm, n)
        copyto!(ws.p_bulk, 1, t_tmp, 1, n_re)
    end
    if !isempty(ws.mu)
        @cuda threads=_CP_VEC_THREADS blocks=blocks _cp_reorder_lambda_kernel!(t_tmp, ws.mu, perm, n)
        copyto!(ws.mu, 1, t_tmp, 1, n_re)
    end
    if !isempty(ws.shift_vel)
        @cuda threads=_CP_VEC_THREADS blocks=blocks _cp_reorder_lambda_kernel!(ws.Ap, ws.shift_vel, perm, n)
        copyto!(ws.shift_vel, 1, ws.Ap, 1, n_re)
    end
    if !isempty(ws.lam_shift)
        @cuda threads=_CP_VEC_THREADS blocks=blocks _cp_pack_lam_shift_kernel!(ws.lam_shift, ws.lambda, ws.shift_vel, ws.active, n)
    end
    if !isempty(ws.vel_grad)
        dmat_f = reinterpret(T, ws.dmat)
        c1 = reinterpret(SVector{D, T}, view(dmat_f, 1:(D * n_re)))
        c2 = D == 3 ? reinterpret(SVector{D, T}, view(dmat_f, (D * n_re + 1):(2 * D * n_re))) : ws.Ap
        c3 = ws.Ap
        @cuda threads=_CP_VEC_THREADS blocks=blocks _cp_reorder_mat_gather_kernel!(
            c1, c2, c3, ws.vel_grad, perm, n)
        @cuda threads=_CP_VEC_THREADS blocks=blocks _cp_reorder_mat_scatter_kernel!(
            ws.vel_grad, c1, c2, c3, n)
    end
    if !isempty(ws.pmass) && ws.pmass_ready
        @cuda threads=_CP_VEC_THREADS blocks=blocks _cp_reorder_lambda_kernel!(t_tmp, ws.pmass, perm, n)
        copyto!(ws.pmass, 1, t_tmp, 1, n_re)
    end
    # Pre-allocate coarse-grid workspace on host outside CUDA graph capture when coarse_grid = true.
    if st.cfg.coarse_grid && grid_host isa CellGrid
        _ensure_coarse_workspace!(ws, grid_host)
    end
    if ws.ppe !== nothing && st.cfg.pressure_projection_coarse && grid_host isa CellGrid
        _ensure_coarse_ppe_workspace!(ws.ppe, grid_host)
    end
    return nothing
end

@inline _cp_wall_directions(data, ::Val{true}) = data.wall_normals
@inline _cp_wall_directions(data, ::Val{false}) = hasproperty(data, :contact_offsets) ? data.contact_offsets : nothing
@inline _cp_boundary_slots(::Nothing) = nothing
@inline _cp_boundary_slots(data) = hasproperty(data, :slots) ? data.slots : nothing

# Variational 1st-order viscous stress tensor, with an optional deviatoric
# strain for SalihBC. Both forms use the adjoint of the corrected gradient.
@inline function _cp_var_tau_from_G(G::SMatrix{D, D, T, L}, Binv::SMatrix{D, D, T, L}, mu_s::T,
                                    ::Val{Deviatoric} = Val(false)) where {D, T, L, Deviatoric}
    strain = G + G'
    if Deviatoric
        # SalihBC separates shear stresses from the acoustic bulk pressure.
        div = zero(T)
        for d in 1:D
            div += G[d, d]
        end
        strain -= ((T(2) / T(D)) * div) * one(G)
    end
    return (mu_s * strain) * Binv'
end
@inline function _cp_var_tau(Jv::SMatrix{D, D, T, L}, Binv::SMatrix{D, D, T, L}, mu_s::T,
                             dev::Val{Deviatoric} = Val(false)) where {D, T, L, Deviatoric}
    return _cp_var_tau_from_G(Jv * Binv, Binv, mu_s, dev)
end
@inline _cp_wall_visc_vel(::Nothing, Velocity, j::Int32) = @inbounds Velocity[j]
@inline function _cp_wall_visc_vel(boundary_data, Velocity, j::Int32)
    @inbounds begin
        slots = boundary_data.slots
        slot = slots === nothing ? j : slots[j]
        return slot == Int32(0) ? Velocity[j] : boundary_data.tangent_velocity[slot]
    end
end
@inline _cp_wall_tang_dv(::Nothing, dv, w::Int32, fluid::Int32) = dv
@inline _cp_wall_pressure_sum(::Any, pf::T, pw::T) where {T} = pf + pw

# Pairwise-symmetric force limiter preserving exact Newton's 3rd law (F_ij = -F_ji)
# and angular momentum without clamping pressure.
@inline function _cp_clamp_pair_force(df_over_d::T, p_pair::T, beta::T, p_shift_lim::T, w_lim::T) where {T}
    lim = beta * (abs(p_pair) + T(2) * p_shift_lim) * w_lim
    return clamp(df_over_d, -lim, lim)
end

@inline function _cp_wall_tang_dv(boundary_data, dv, w::Int32, fluid::Int32)
    hasproperty(boundary_data, :wall_normals) || return dv
    @inbounds begin
        slots = boundary_data.slots
        slot = slots === nothing ? w : slots[w]
        slot == Int32(0) && return dv
        n̂ = wall_friction_normal(boundary_data, slot, fluid)
        return dv - dot(dv, n̂) * n̂
    end
end

# Homogeneous-Neumann pressure corrections have zero normal derivative at solid walls.
# Only complete the normal moment with wall particles; the tangential gradient is
# reconstructed from the fluid part of the support.
@inline function _cp_neumann_wall_moment(boundary_data, w, xij, g, Vw)
    if hasproperty(boundary_data, :wall_normals)
        @inbounds begin
            slots = boundary_data.slots
            slot = slots === nothing ? w : slots[w]
            if slot != Int32(0)
                n = boundary_data.wall_normals[slot]
                if dot(n, n) > zero(Vw)
                    return -(Vw * dot(n, xij) * dot(n, g)) * (n * n')
                end
            end
        end
    end
    return -Vw * (xij * g')
end

# Wall-normal filter: ε (M_w + ε I)^{-1} v projects kinematic shifting vectors
# tangentially to solid walls (at corners, multiple wall normals constrain motion).
@inline function _wall_normal_filter(Mw::SMatrix{2, 2, T, 4}, v::SVector{2, T}, eps::T) where {T}
    a11 = Mw[1, 1] + eps
    a22 = Mw[2, 2] + eps
    a12 = T(0.5) * (Mw[1, 2] + Mw[2, 1])
    invdet = eps / (a11 * a22 - a12 * a12)
    return SVector{2, T}((a22 * v[1] - a12 * v[2]) * invdet, (-a12 * v[1] + a11 * v[2]) * invdet)
end

@inline function _wall_normal_filter(Mw::SMatrix{3, 3, T, 9}, v::SVector{3, T}, eps::T) where {T}
    a11 = Mw[1, 1] + eps; a22 = Mw[2, 2] + eps; a33 = Mw[3, 3] + eps
    a12 = T(0.5) * (Mw[1, 2] + Mw[2, 1])
    a13 = T(0.5) * (Mw[1, 3] + Mw[3, 1])
    a23 = T(0.5) * (Mw[2, 3] + Mw[3, 2])
    c11 = a22 * a33 - a23 * a23
    c22 = a11 * a33 - a13 * a13
    c33 = a11 * a22 - a12 * a12
    c12 = a13 * a23 - a12 * a33
    c13 = a12 * a23 - a13 * a22
    c23 = a12 * a13 - a11 * a23
    invdet = eps / (a11 * c11 + a12 * c12 + a13 * c13)
    return SVector{3, T}(
        (c11 * v[1] + c12 * v[2] + c13 * v[3]) * invdet,
        (c12 * v[1] + c22 * v[2] + c23 * v[3]) * invdet,
        (c13 * v[1] + c23 * v[2] + c33 * v[3]) * invdet,
    )
end

# Pass 1: Compute active interior mask, r_i = s_i ε (M_w + ε I)^{-1} (F_i^corr - F_i^SPH),
# optional K=1 continuity residual r_mu[i], and optional zero-shear bulk pressure p_bulk[i] & si*B_i^{-1}.
@inline _cp_periodic_shift_count(::Nothing) = Int32(1)
@inline _cp_periodic_shift_count(::PeriodicBoundary) = Int32(3)
@inline _cp_periodic_shift_count(::PeriodicBox{2}) = Int32(9)
@inline _cp_periodic_shift_count(::PeriodicBox{3}) = Int32(27)
@inline _cp_periodic_shift_count(p::TorusSearch) = torus_image_count(p)

# Periodic queries visit one more cell per side and derive each row from the translated query
# position. Binned cells would miss pairs across a face between rebuilds, and only from one side,
# which breaks momentum conservation. Nonperiodic searches keep the symmetric binned stencil.
const _PositionSearch = Union{TorusSearch, PeriodicBox, PeriodicBoundary}
@inline _cp_stencil_reach(grid, periodicity) = Int32(reach(grid))
@inline _cp_stencil_reach(grid::CellGrid, ::_PositionSearch) = Int32(reach(grid)) + Int32(1)
@inline _cp_row_range(periodicity, grid, starts, c, rowoff, xq, dy, dz, cell_overflow, H) =
    row_range(grid, starts, c, rowoff)
@inline _cp_row_range(::_PositionSearch, grid::CellGrid, starts, c, rowoff, xq, dy, dz, cell_overflow, H) =
    torus_row_range(grid, starts, xq, dy, dz, cell_overflow, H)
@inline _cp_periodic_shift(xi::SVector{D, TP}, H::TP, p::TorusSearch{D, TP}, img::Int32) where {D, TP} =
    torus_image(p, xi, img - Int32(1))

@inline _cp_periodic_shift(xi::SVector{D, TP}, H::TP, ::Nothing, img::Int32) where {D, TP} =
    (img == Int32(1), zero(SVector{D, TP}))

# An image is needed within 2.3 H of a face: the support radius, the part of the outermost cell
# past that face (up to one cell of size H) and the drift allowed before a rebuild.
@inline function _cp_periodic_shift(xi::SVector{D, TP}, H::TP, per::PeriodicBoundary{D}, img::Int32) where {D, TP}
    img == Int32(1) && return (true, zero(SVector{D, TP}))
    ax = per.axis
    lo = TP(per.lower)
    hi = TP(per.upper)
    margin = TP(2.3) * H
    tr = SVector{D, TP}(per.translation)
    if img == Int32(2)
        return xi[ax] - lo <= margin ? (true, -tr) : (false, zero(SVector{D, TP}))
    else
        return hi - xi[ax] <= margin ? (true, tr) : (false, zero(SVector{D, TP}))
    end
end

@inline function _cp_periodic_shift(xi::SVector{2, TP}, H::TP, per::PeriodicBox{2}, img::Int32) where {TP}
    img == Int32(1) && return (true, zero(SVector{2, TP}))
    k = img - Int32(1)
    idx = k >= Int32(5) ? k : k - Int32(1)
    ox = (idx % Int32(3)) - Int32(1)
    oy = (idx ÷ Int32(3)) - Int32(1)
    margin = TP(2.3) * H
    ok_x = ox == Int32(0) || (ox == Int32(1) && xi[1] - TP(per.lower[1]) <= margin) || (ox == Int32(-1) && TP(per.upper[1]) - xi[1] <= margin)
    ok_y = oy == Int32(0) || (oy == Int32(1) && xi[2] - TP(per.lower[2]) <= margin) || (oy == Int32(-1) && TP(per.upper[2]) - xi[2] <= margin)
    (ok_x && ok_y) || return (false, zero(SVector{2, TP}))
    return (true, SVector{2, TP}(TP(ox) * TP(per.lengths[1]), TP(oy) * TP(per.lengths[2])))
end

@inline function _cp_periodic_shift(xi::SVector{3, TP}, H::TP, per::PeriodicBox{3}, img::Int32) where {TP}
    img == Int32(1) && return (true, zero(SVector{3, TP}))
    k = img - Int32(1)
    idx = k >= Int32(14) ? k : k - Int32(1)
    ox = (idx % Int32(3)) - Int32(1)
    rem1 = idx ÷ Int32(3)
    oy = (rem1 % Int32(3)) - Int32(1)
    oz = (rem1 ÷ Int32(3)) - Int32(1)
    margin = TP(2.3) * H
    ok_x = ox == Int32(0) || (ox == Int32(1) && xi[1] - TP(per.lower[1]) <= margin) || (ox == Int32(-1) && TP(per.upper[1]) - xi[1] <= margin)
    ok_y = oy == Int32(0) || (oy == Int32(1) && xi[2] - TP(per.lower[2]) <= margin) || (oy == Int32(-1) && TP(per.upper[2]) - xi[2] <= margin)
    ok_z = oz == Int32(0) || (oz == Int32(1) && xi[3] - TP(per.lower[3]) <= margin) || (oz == Int32(-1) && TP(per.upper[3]) - xi[3] <= margin)
    (ok_x && ok_y && ok_z) || return (false, zero(SVector{3, TP}))
    return (true, SVector{3, TP}(TP(ox) * TP(per.lengths[1]), TP(oy) * TP(per.lengths[2]), TP(oz) * TP(per.lengths[3])))
end

@inline function _cp_sym_min_eigenvalue(B::SVector{3, T}) where {T}
    m = T(0.5) * (B[1] + B[3])
    d = T(0.5) * (B[1] - B[3])
    return m - sqrt(d * d + B[2] * B[2])
end

@inline function _cp_sym_min_eigenvalue(B::SVector{6, T}) where {T}
    b11, b12, b13, b22, b23, b33 = B[1], B[2], B[3], B[4], B[5], B[6]
    p1 = b12 * b12 + b13 * b13 + b23 * b23
    if p1 <= T(1e-12)
        return min(b11, min(b22, b33))
    end
    q = (b11 + b22 + b33) / T(3)
    d11 = b11 - q; d22 = b22 - q; d33 = b33 - q
    p2 = d11 * d11 + d22 * d22 + d33 * d33 + T(2) * p1
    p = sqrt(p2 / T(6))
    p > zero(T) || return q
    inv_p = inv(p)
    k11 = d11 * inv_p; k12 = b12 * inv_p; k13 = b13 * inv_p
    k22 = d22 * inv_p; k23 = b23 * inv_p; k33 = d33 * inv_p
    detK = k11 * (k22 * k33 - k23 * k23) -
           k12 * (k12 * k33 - k23 * k13) +
           k13 * (k12 * k23 - k22 * k13)
    r = clamp(T(0.5) * detK, -one(T), one(T))
    phi = acos(r) / T(3)
    return q + T(2) * p * cos(phi + T(2 * pi / 3))
end

@inline _cp_sym_b_accum(B::SVector{3, T}, x::SVector{2, T}, g::SVector{2, T}, Vj::T) where {T} =
    SVector{3, T}(
        B[1] - Vj * x[1] * g[1],
        B[2] - T(0.5) * Vj * (x[1] * g[2] + x[2] * g[1]),
        B[3] - Vj * x[2] * g[2],
    )

@inline _cp_sym_b_accum(B::SVector{6, T}, x::SVector{3, T}, g::SVector{3, T}, Vj::T) where {T} =
    SVector{6, T}(
        B[1] - Vj * x[1] * g[1],
        B[2] - T(0.5) * Vj * (x[1] * g[2] + x[2] * g[1]),
        B[3] - T(0.5) * Vj * (x[1] * g[3] + x[3] * g[1]),
        B[4] - Vj * x[2] * g[2],
        B[5] - T(0.5) * Vj * (x[2] * g[3] + x[3] * g[2]),
        B[6] - Vj * x[3] * g[3],
    )

# C1 Hermite ramp over [0.80 H, H] from the nearest outer free-surface skin particle:
# strictly 0 inside d <= 0.80 H (keeping every air-truncated layer on standard symmetric SPH
# without anti-restoring B_i^{-1} inward pull) and C1-continuous across r = H.
@inline function _cp_fs_ramp(min_d2_fs::T, H::T, H²::T) where {T}
    min_d2_fs >= H² && return one(T)
    r_lo = T(0.80) * H
    r_lo2 = r_lo * r_lo
    min_d2_fs <= r_lo2 && return zero(T)
    t = (sqrt(min_d2_fs) - r_lo) / (H - r_lo)
    return t * t * (T(3) - T(2) * t)
end

# Use the binned cell CellID[i] for non-periodic / primary-image lookups so neighbor
# stencils stay strictly symmetric between cell-list rebuilds (exact Newton's 3rd law
# F_ij = -F_ji and exact PCG operator symmetry even when particles cross cell faces).
@inline _cp_stencil_cell(::Nothing, i::Int32, img::Int32, grid, xq, inv_s) =
    linear_cell(grid, cell_coords(xq, inv_s))
@inline function _cp_stencil_cell(CellID, i::Int32, img::Int32, grid, xq, inv_s)
    if img == Int32(1)
        cid = @inbounds CellID[i]
        if cid > Int32(1)
            return cid
        end
    end
    return linear_cell(grid, cell_coords(xq, inv_s))
end

# Detect outer free-surface skin particles using both Shepard kernel sum and the
# continuum-invariant minimum eigenvalue of B_i = -∑ V_j (x_ij ⊗ ∇W_ij):
# λ_min(B_i) ≈ 0.50 on flat 2D/3D free surfaces (0.58-0.67 even at 2D/3D dry-wall menisci)
# vs >= 0.70 one layer below and >= 0.82 in disordered interiors.
function _cp_detect_fs_skin_kernel!(fs_skin_out, Position, Density, InvDensity, ParticleType,
                                    CellStart, WallCellStart, CellID, gridarg, cell_overflow, SimKernel,
                                    m₀::T, fs_thresh::T, n_active::Int32, step, periodicity,
                                    ::Val{Partitioned}, ::Val{SphClip}, ::Val{FastMath}) where {T, Partitioned, SphClip, FastMath}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if (!Partitioned && Int32(ParticleType[i]) != Int32(Fluid))
        fs_skin_out[i] = UInt8(0)
        return nothing
    end
    grid = load_grid(gridarg)
    D = length(eltype(Position))
    S = (D * (D + 1)) ÷ 2
    TP = eltype(eltype(Position))
    (; h⁻¹, H, H⁻¹, H²) = SimKernel
    R = _cp_stencil_reach(grid, periodicity)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    use_clip = SphClip && periodicity === nothing && grid isa CellGrid
    s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
    s_clip = use_clip ? cell_size(grid, H) : zero(T)
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    n_img = _cp_periodic_shift_count(periodicity)
    @inbounds begin
        xi = Position[i]
        Vi = m₀ * _cp_inv_rho(InvDensity, Density, i, T)
        w_sum = Vi * Wᵢⱼ(SimKernel, zero(T))
        B_sym = zero(SVector{S, T})
        WallStart = (Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
        for img in Int32(1):n_img
            active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
            active_img || continue
            xq = xi + shift
            c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
            relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? _rel_finite(relᵢ) : false
            for dz in dz_lo:dz_hi
                δ_dz = δ_ov; r_z² = zero(T); ok_dz = rel_ok
                if use_clip && D == 3
                    δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                    r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                    ok_dz && r_z² > H² && continue
                end
                zoff = dz * ny
                for dy in -R:R
                    rowoff = (dy + zoff) * nx
                    dx_lo = Int32(0); dx_hi = Int32(-1)
                    if use_clip
                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    end
                    j = jlo
                    while j <= jhi
                        if j != i && (Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                            xij = SVector{D, T}(xq - Position[j])
                            r2 = dot(xij, xij)
                            if r2 <= H² && r2 > zero(T)
                                d = r2 * _cp_inv_d(r2, Val(FastMath))
                                q = d * h⁻¹
                                Vj = m₀ * _cp_inv_rho(InvDensity, Density, j, T)
                                if has_radial_gradient(SimKernel)
                                    wj, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                    w_sum += Vj * wj
                                    B_sym += _cp_sym_outer(-Vj * rf, xij)
                                else
                                    w_sum += Vj * Wᵢⱼ(SimKernel, q)
                                    B_sym = _cp_sym_b_accum(B_sym, xij, ∇Wᵢⱼ(SimKernel, q, xij, d), Vj)
                                end
                            end
                        end
                        j += Int32(1)
                    end
                    if WallStart !== nothing
                        wlo, whi = use_clip ? clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi) : _cp_row_range(periodicity, grid, WallStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                        widx = wlo
                        while widx <= whi
                            xij = SVector{D, T}(xq - Position[widx])
                            r2 = dot(xij, xij)
                            if r2 <= H² && r2 > zero(T)
                                d = r2 * _cp_inv_d(r2, Val(FastMath))
                                q = d * h⁻¹
                                Vw = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                                if has_radial_gradient(SimKernel)
                                    ww, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                    w_sum += Vw * ww
                                    B_sym += _cp_sym_outer(-Vw * rf, xij)
                                else
                                    w_sum += Vw * Wᵢⱼ(SimKernel, q)
                                    B_sym = _cp_sym_b_accum(B_sym, xij, ∇Wᵢⱼ(SimKernel, q, xij, d), Vw)
                                end
                            end
                            widx += Int32(1)
                        end
                    end
                end
            end
        end
        lmin = _cp_sym_min_eigenvalue(B_sym)
        fs_skin_out[i] = UInt8((w_sum < fs_thresh) || (lmin < T(0.69)))
    end
    return nothing
end

function _cp_rhs_mask_kernel!(lam_out, r_out, mu_out, r_mu_out, p_bulk_out, binv_out,
                              active, scalars, free_surface_mask,
                              Position, Density, InvDensity, Velocity, Pressure, ParticleType,
                              CellStart, WallCellStart, CellID, boundary_data, gridarg, cell_overflow, SimKernel,
                              m₀::T, c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, fs_thresh::T, bulk_visc::T, p_shift::T, shift_damp::T,
                              n_active::Int32, step, periodicity,
                              ::Val{Partitioned}, ::Val{CheckTypes}, ::Val{ApplyDensity},
                              ::Val{UseBulk}, ::Val{WarmStart}, ::Val{HasDirections}, ::Val{ConsistentWall},
                              ::Val{SphClip}, ::Val{FastMath}, ::Val{ShiftMode},
                              pmass = nothing) where {T, Partitioned, CheckTypes, ApplyDensity, UseBulk, WarmStart, HasDirections, ConsistentWall, SphClip, FastMath, ShiftMode}
    _cp_step_active(step) || return nothing
    i = thread_index()
    if i == Int32(1)
        @inbounds for s in Int32(1):Int32(16)
            scalars[s] = 0.0
        end
    end
    i > n_active && return nothing
    D = length(eltype(Position))
    L = D * D
    if !WarmStart
        @inbounds lam_out[i] = zero(SVector{D, T})
        if ApplyDensity
            @inbounds mu_out[i] = zero(T)
        end
    end
    skip = (CheckTypes && !Partitioned && (@inbounds Int32(ParticleType[i]) != Int32(Fluid))) ||
           (free_surface_mask !== nothing && (@inbounds free_surface_mask[i] != UInt8(0)))
    if skip
        @inbounds begin
            active[i] = UInt8(0)
            r_out[i] = zero(SVector{D, T})
            lam_out[i] = zero(SVector{D, T})
            if ApplyDensity
                r_mu_out[i] = zero(T)
                mu_out[i] = zero(T)
            end
            if UseBulk
                p_bulk_out[i] = zero(T)
                binv_out[i] = zero(SMatrix{D, D, T, L})
            end
        end
        return nothing
    end
    grid = load_grid(gridarg)
    TP = eltype(eltype(Position))
    (; h, h⁻¹, H, H⁻¹, H²) = SimKernel
    R = _cp_stencil_reach(grid, periodicity)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    use_clip = SphClip && periodicity === nothing && grid isa CellGrid
    s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
    s_clip = use_clip ? cell_size(grid, H) : zero(T)
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    use_proj_shift = ShiftMode !== :none && ShiftMode !== :kernel_potential
    use_sdamp = use_proj_shift && (shift_damp > zero(T)) && (Velocity !== nothing)
    need_vel = ApplyDensity || UseBulk || use_sdamp
    n_img = _cp_periodic_shift_count(periodicity)
    @inbounds begin
        xi = Position[i]
        mi = _cp_mass(pmass, i, m₀)
        Vi = mi * _cp_inv_rho(InvDensity, Density, i, T)
        V0 = m₀ * ρ₀⁻¹
        pi = _cp_pressure(Pressure, Density, i, c₀, ρ₀, ρ₀⁻¹, p_bg)
        vi = (need_vel || (ShiftMode === :zero_work && Velocity !== nothing)) ? Velocity[i] : zero(SVector{D, T})
        fsph = zero(SVector{D, T})
        gp_diff = zero(SVector{D, T})
        grad_C = zero(SVector{D, T})
        v_diff_sum = zero(SVector{D, T})
        Bi = zero(SMatrix{D, D, T, L})
        # The bulk-pressure gradient omits wall pressure differences. Complete
        # only its normal moment at SalihBC walls, keeping Bi intact for the
        # momentum and continuity gradients.
        neumann_bulk = UseBulk && ConsistentWall
        B_bulk_deficit = neumann_bulk ? zero(Bi) : nothing
        Mw_acc = HasDirections ? zero(SMatrix{D, D, T, L}) : nothing
        wall_dir = HasDirections ? nothing : zero(SVector{D, T})
        w_wall_sum = HasDirections ? nothing : zero(T)
        J_raw = (ApplyDensity || UseBulk) ? zero(SMatrix{D, D, T, L}) : nothing
        dri_sph = zero(T)
        w_sum = Vi * Wᵢⱼ(SimKernel, zero(T))
        WallStart = (CheckTypes && Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
        wall_directions = (CheckTypes && HasDirections) ? _cp_wall_directions(boundary_data, Val(ConsistentWall)) : nothing
        slots = (CheckTypes && HasDirections) ? _cp_boundary_slots(boundary_data) : nothing
        min_d2_fs = H²
        has_wall = false
        for img in Int32(1):n_img
            active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
            active_img || continue
            xq = xi + shift
            c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
            relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? _rel_finite(relᵢ) : false
            for dz in dz_lo:dz_hi
                δ_dz = δ_ov
                r_z² = zero(T)
                ok_dz = rel_ok
                if use_clip && D == 3
                    δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                    r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                    if ok_dz && r_z² > H²
                        continue
                    end
                end
                zoff = dz * ny
                for dy in -R:R
                    rowoff = (dy + zoff) * nx
                    dx_lo = Int32(0); dx_hi = Int32(-1)
                    if use_clip
                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    end
                    j = jlo
                    while j <= jhi
                        if j != i && (!CheckTypes || Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                            xij = SVector{D, T}(xq - Position[j])
                        r2 = dot(xij, xij)
                        if r2 <= H² && r2 > zero(T)
                            is_fluid_j = !CheckTypes || Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                            if is_fluid_j && free_surface_mask !== nothing && free_surface_mask[j] != UInt8(0)
                                min_d2_fs = min(min_d2_fs, r2)
                            end
                            inv_d = _cp_inv_d(r2, Val(FastMath))
                            d = r2 * inv_d
                            q = d * h⁻¹
                            mj = is_fluid_j ? _cp_mass(pmass, j, m₀) : m₀
                            Vj = mj * _cp_inv_rho(InvDensity, Density, j, T)
                            pj = _cp_pressure(Pressure, Density, j, c₀, ρ₀, ρ₀⁻¹, p_bg)
                            need_w = (fs_thresh > zero(T)) || !is_fluid_j || use_sdamp
                            if need_w && has_radial_gradient(SimKernel)
                                wj, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                g = rf * xij
                            elseif has_radial_gradient(SimKernel)
                                g = radial_gradient_factor(SimKernel, q, d) * xij
                                wj = zero(T)
                            else
                                g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                wj = need_w ? Wᵢⱼ(SimKernel, q) : zero(T)
                            end
                            p_sph_j = is_fluid_j ? (pi + pj) : _cp_wall_pressure_sum(boundary_data, pi, pj)
                            fsph -= p_sph_j * ((Vi * Vj) * g)
                            gp_diff += (Vj * (pj - pi)) * g
                            if use_proj_shift
                                grad_C += V0 * g
                            end
                            Bi += -Vj * (xij * g')
                            if neumann_bulk && !is_fluid_j
                                B_bulk_deficit += -Vj * (xij * g') - _cp_neumann_wall_moment(boundary_data, j, xij, g, Vj)
                            end
                            if need_vel
                                vj = Velocity[j]
                                if ApplyDensity
                                    dri_sph += Vj * dot(vi - vj, g)
                                end
                                if ApplyDensity || UseBulk
                                    J_raw += Vj * ((vj - vi) * g')
                                end
                                if use_sdamp
                                    v_diff_sum += (Vj * wj) * (vj - vi)
                                end
                            end
                            if fs_thresh > zero(T) || use_sdamp
                                w_sum += Vj * wj
                            end
                            if !is_fluid_j
                                has_wall = true
                                if HasDirections
                                    slot_j = slots === nothing ? j : slots[j]
                                    direction_j = slot_j == Int32(0) ? zero(xij) : wall_directions[slot_j]
                                    direction_sq = dot(direction_j, direction_j)
                                    if direction_sq > zero(T)
                                        nw = direction_j * _cp_inv_d(direction_sq, Val(FastMath))
                                        Mw_acc += (Vj * wj) * (nw * nw')
                                    elseif ConsistentWall
                                        # A symmetric or dry wall neighborhood may not
                                        # provide a centroid normal. Use the pair direction.
                                        nw = xij * inv_d
                                        Mw_acc += (Vj * wj) * (nw * nw')
                                    end
                                else
                                    wall_dir += Vj * g
                                    w_wall_sum += Vj * wj
                                end
                            end
                        end
                    end
                    j += Int32(1)
                end
                if WallStart !== nothing
                    wlo, whi = use_clip ? clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi) : _cp_row_range(periodicity, grid, WallStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    widx = wlo
                    while widx <= whi
                        xij = SVector{D, T}(xq - Position[widx])
                        r2 = dot(xij, xij)
                        if r2 <= H² && r2 > zero(T)
                            has_wall = true
                            inv_d = _cp_inv_d(r2, Val(FastMath))
                            d = r2 * inv_d
                            q = d * h⁻¹
                            Vw = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                            pw = _cp_pressure(Pressure, Density, widx, c₀, ρ₀, ρ₀⁻¹, p_bg)
                            if has_radial_gradient(SimKernel)
                                ww, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                g = rf * xij
                            else
                                g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                ww = Wᵢⱼ(SimKernel, q)
                            end
                            fsph -= _cp_wall_pressure_sum(boundary_data, pi, pw) * ((Vi * Vw) * g)
                            gp_diff += (Vw * (pw - pi)) * g
                            if use_proj_shift
                                grad_C += V0 * g
                            end
                            Bi += -Vw * (xij * g')
                            if neumann_bulk
                                B_bulk_deficit += -Vw * (xij * g') - _cp_neumann_wall_moment(boundary_data, widx, xij, g, Vw)
                            end
                            if need_vel
                                vw = Velocity[widx]
                                if ApplyDensity
                                    dri_sph += Vw * dot(vi - vw, g)
                                end
                                if ApplyDensity || UseBulk
                                    J_raw += Vw * ((vw - vi) * g')
                                end
                                if use_sdamp
                                    v_diff_sum += (Vw * ww) * (vw - vi)
                                end
                            end
                            if fs_thresh > zero(T) || use_sdamp
                                w_sum += Vw * ww
                            end
                            if HasDirections
                                slot_w = slots === nothing ? widx : slots[widx]
                                direction_w = slot_w == Int32(0) ? zero(xij) : wall_directions[slot_w]
                                direction_sq = dot(direction_w, direction_w)
                                if direction_sq > zero(T)
                                    nw = direction_w * _cp_inv_d(direction_sq, Val(FastMath))
                                    Mw_acc += (Vw * ww) * (nw * nw')
                                elseif ConsistentWall
                                    nw = xij * inv_d
                                    Mw_acc += (Vw * ww) * (nw * nw')
                                end
                            else
                                wall_dir += Vw * g
                                w_wall_sum += Vw * ww
                            end
                        end
                        widx += Int32(1)
                    end
                end
            end
        end
        end
        s_fs = free_surface_mask === nothing ? one(T) : _cp_fs_ramp(min_d2_fs, H, H²)
        si = zero(T)
        if s_fs > zero(T)
            if fs_thresh <= zero(T)
                si = s_fs
            elseif w_sum > fs_thresh
                t = clamp((w_sum - fs_thresh) / T(0.10), zero(T), one(T))
                si = s_fs * t * t * (T(3) - T(2) * t)
            end
        end
        okB, Binv = si > zero(T) ? _safe_B_inv(Bi) : (false, zero(SMatrix{D, D, T, L}))
        if okB
            F_corr = -Vi * (Binv * gp_diff)
            dF = F_corr - fsph
            wall_scale_mu = one(T)
            Mw = zero(SMatrix{D, D, T, L})
            if has_wall
                Mw = if HasDirections
                    Mw_acc
                else
                    wd2 = dot(wall_dir, wall_dir)
                    if wd2 > zero(T) && w_wall_sum > zero(T)
                        nw = wall_dir * _cp_inv_d(wd2, Val(FastMath))
                        w_wall_sum * (nw * nw')
                    else
                        zero(SMatrix{D, D, T, L})
                    end
                end
                if ApplyDensity
                    tr_Mw = D == 2 ? (Mw[1, 1] + Mw[2, 2]) : (Mw[1, 1] + Mw[2, 2] + Mw[3, 3])
                    wall_scale_mu = T(0.03) / (tr_Mw + T(0.03))
                end
            end
            if use_proj_shift
                F_sh = -(T(2) * p_shift * Vi) * grad_C
                # Note: do NOT combine _wall_normal_filter (⊥ n_w) with :zero_work (⊥ v_i),
                # since n_w and tangential v_i span R^2 at solid walls and would annihilate F_sh!
                if ShiftMode !== :isotropic && ShiftMode !== :zero_work && has_wall
                    F_sh = _wall_normal_filter(Mw, F_sh, T(0.03))
                end
                if ShiftMode === :isobar_tangential
                    gp_corr = -(F_corr / Vi)
                    eps_p = T(0.05) * p_shift * h⁻¹
                    denom_p = dot(gp_corr, gp_corr) + eps_p * eps_p
                    F_sh = F_sh - (dot(F_sh, gp_corr) / denom_p) * gp_corr
                elseif ShiftMode === :zero_work
                    v_ref2 = T(2.5e-3) * (p_shift * ρ₀⁻¹)
                    denom_v = dot(vi, vi) + v_ref2
                    F_sh = F_sh - (dot(F_sh, vi) / denom_v) * vi
                end
                if use_sdamp && w_sum > zero(T)
                    gamma_s = T(2) * shift_damp * sqrt(T(2) * p_shift * ρ₀⁻¹) * h⁻¹
                    F_sh = F_sh + (gamma_s * m₀ / w_sum) * v_diff_sum
                end
                dF = dF + F_sh
            end
            active[i] = UInt8(1)
            r_out[i] = si * dF
            if ApplyDensity || UseBulk
                div_corr = zero(T)
                for d_idx in 1:D, k_idx in 1:D
                    div_corr += Binv[d_idx, k_idx] * J_raw[k_idx, d_idx]
                end
                if ApplyDensity
                    r_mu_out[i] = (si * wall_scale_mu) * Vi * (-div_corr - dri_sph)
                end
                if UseBulk
                    p_bulk_out[i] = -(si * bulk_visc * Density[i] * c₀ * h) * div_corr
                    if neumann_bulk && has_wall
                        ok_bulk, Binv_bulk = _safe_B_inv(Bi - B_bulk_deficit)
                        binv_out[i] = si * (ok_bulk ? Binv_bulk : Binv)
                    else
                        binv_out[i] = si * Binv
                    end
                end
            end
        else
            active[i] = UInt8(0)
            r_out[i] = zero(SVector{D, T})
            lam_out[i] = zero(SVector{D, T})
            if ApplyDensity
                r_mu_out[i] = zero(T)
                mu_out[i] = zero(T)
            end
            if UseBulk
                p_bulk_out[i] = zero(T)
                binv_out[i] = zero(SMatrix{D, D, T, L})
            end
        end
    end
    return nothing
end

@inline _cp_kernel_gradient(SimKernel, q, xij, d) = has_radial_gradient(SimKernel) ?
    radial_gradient_factor(SimKernel, q, d) * xij : ∇Wᵢⱼ(SimKernel, q, xij, d)

# Pass 2: Assemble compact symmetric block diagonal D_i, warm-started momentum residual r_0,
# optional zero-shear bulk force F_bulk, optional K=1 continuity setup, and (when CoarseGrid=true)
# fused 2-level Galerkin coarse operator A_c = P^T A P + r_c = P^T r_0 in the same traversal!
function _cp_diag_init_kernel!(lam_io, r_io, p_out, dmat_out,
                               mu_io, r_mu_io, p_mu_out, d_mu_out,
                               p_bulk, binv, active, scalars,
                               r_c, dmat_c, off_c, cdims, shifts,
                               Position, Density, InvDensity, ParticleType, CellStart, WallCellStart, CellID, gridarg, cell_overflow,
                               SimKernel, m₀::T, n_active::Int32, step, periodicity,
                               ::Val{Partitioned}, ::Val{CheckTypes}, ::Val{NeumannFS},
                               ::Val{ApplyDensity}, ::Val{UseBulk}, ::Val{WarmStart},
                               ::Val{SphClip}, ::Val{FastMath}, ::Val{TrackRef}, ::Val{CoarseGrid},
                               ::Val{EdgeWeight}, pmass = nothing, ::Val{DirectBulk} = Val(false)) where {T, Partitioned, CheckTypes, NeumannFS, ApplyDensity, UseBulk, WarmStart, SphClip, FastMath, TrackRef, CoarseGrid, EdgeWeight, DirectBulk}
    _cp_step_active(step) || return nothing
    i = thread_index()
    D = length(eltype(Position))
    L = D * D
    S = (D * (D + 1)) ÷ 2
    rz_local = 0.0
    rz_mu_local = 0.0
    rz_ref_local = 0.0
    rz_mu_ref_local = 0.0
    if i <= n_active
        @inbounds if active[i] == UInt8(0)
            dmat_out[i] = zero(SVector{S, T})
            p_out[i] = zero(SVector{D, T})
            if WarmStart
                lam_io[i] = zero(SVector{D, T})
            end
            if ApplyDensity
                d_mu_out[i] = zero(T)
                p_mu_out[i] = zero(T)
                if WarmStart
                    mu_io[i] = zero(T)
                end
            end
        else
            grid = load_grid(gridarg)
            TP = eltype(eltype(Position))
            (; h⁻¹, H, H⁻¹, H²) = SimKernel
            R = _cp_stencil_reach(grid, periodicity)
            nx = grid.dims[1]
            ny = D == 3 ? grid.dims[2] : Int32(1)
            dz_lo = D == 3 ? -R : Int32(0)
            dz_hi = D == 3 ? R : Int32(0)
            inv_s = bin_scale(grid, TP(H⁻¹))
            use_clip = SphClip && periodicity === nothing && grid isa CellGrid
            s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
            s_clip = use_clip ? cell_size(grid, H) : zero(T)
            δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
            n_img = _cp_periodic_shift_count(periodicity)
            @inbounds begin
                xi = Position[i]
                mi = _cp_mass(pmass, i, m₀)
                Vi = mi * _cp_inv_rho(InvDensity, Density, i, T)
                Vi_m0 = Vi * m₀
                Di = zero(SMatrix{D, D, T, L})
                off_lam = zero(SVector{D, T})
                D_sc = zero(T)
                off_mu = zero(T)
                c0 = CoarseGrid ? _cp_stencil_cell(CellID, i, Int32(1), grid, xi, inv_s) : Int32(0)
                cci = CoarseGrid ? _cp_coarse_coords(grid, c0, shifts, cdims) : nothing
                Ci = CoarseGrid ? _cp_coarse_lin(cci, cdims) : Int32(0)
                Dc_loc = CoarseGrid ? zero(SVector{S, T}) : nothing
                WallStart = (CheckTypes && Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
                for img in Int32(1):n_img
                    active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
                    active_img || continue
                    xq = xi + shift
                    c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
                    relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
                    rel_ok = use_clip ? _rel_finite(relᵢ) : false
                    for dz in dz_lo:dz_hi
                        δ_dz = δ_ov
                        r_z² = zero(T)
                        ok_dz = rel_ok
                        if use_clip && D == 3
                            δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                            r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                            if ok_dz && r_z² > H²
                                continue
                            end
                        end
                        zoff = dz * ny
                        for dy in -R:R
                            rowoff = (dy + zoff) * nx
                            dx_lo = Int32(0); dx_hi = Int32(-1)
                            if use_clip
                                dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                                dx_lo > dx_hi && continue
                                jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                            else
                                jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                            end
                            j = jlo
                            while j <= jhi
                                if j != i && (!CheckTypes || Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                                    is_fluid_j = !CheckTypes || Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                                    act_j = is_fluid_j && active[j] != UInt8(0)
                                    include_j = !NeumannFS || !is_fluid_j || act_j
                                    if include_j
                                        xij = SVector{D, T}(xq - Position[j])
                                        r2 = dot(xij, xij)
                                        if r2 <= H² && r2 > zero(T)
                                            inv_d = _cp_inv_d(r2, Val(FastMath))
                                            d = r2 * inv_d
                                            q = d * h⁻¹
                                            inv_ρj = _cp_inv_rho(InvDensity, Density, j, T)
                                            mj = is_fluid_j ? _cp_mass(pmass, j, m₀) : m₀
                                            Vj = mj * inv_ρj
                                            ViVj = Vi * Vj
                                            cij, wij = _cp_gl_c_and_w(SimKernel, q, xij, d, inv_d, ViVj, Val(EdgeWeight))
                                            Di += cij * (xij * xij')
                                            if WarmStart && act_j
                                                off_lam += (cij * dot(xij, lam_io[j])) * xij
                                            end
                                            if ApplyDensity && act_j
                                                D_sc += wij
                                                if WarmStart
                                                    off_mu += wij * mu_io[j]
                                                end
                                            end
                                            if CoarseGrid
                                                if act_j
                                                    cj = _cp_stencil_cell(CellID, j, Int32(1), grid, Position[j], inv_s)
                                                    slot = _cp_coarse_slot(cci, _cp_coarse_coords(grid, cj, shifts, cdims))
                                                    if slot != Int32(0) # Cj == Ci intra-cell skip
                                                        blk = _cp_sym_outer(cij, xij)
                                                        Dc_loc += blk
                                                        lin_slot = Ci + (slot - Int32(1)) * Int32(size(off_c, 1))
                                                        _cp_atomic_add_svec!(off_c, lin_slot, blk)
                                                    end
                                                else
                                                    Dc_loc += _cp_sym_outer(cij, xij)
                                                end
                                            end
                                        end
                                    end
                                end
                            j += Int32(1)
                        end
                        if WallStart !== nothing
                            wlo, whi = use_clip ? clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi) : _cp_row_range(periodicity, grid, WallStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                            widx = wlo
                            while widx <= whi
                                xij = SVector{D, T}(xq - Position[widx])
                                r2 = dot(xij, xij)
                                if r2 <= H² && r2 > zero(T)
                                    inv_d = _cp_inv_d(r2, Val(FastMath))
                                    d = r2 * inv_d
                                    q = d * h⁻¹
                                    cij = _cp_gl_c(SimKernel, q, xij, d, inv_d, Vi_m0 * _cp_inv_rho(InvDensity, Density, widx, T), Val(EdgeWeight))
                                    Di += cij * (xij * xij')
                                    if CoarseGrid
                                        Dc_loc += _cp_sym_outer(cij, xij)
                                    end
                                end
                                widx += Int32(1)
                            end
                        end
                    end
                end
                end
                okD, Dreg, Dinv = _reg_sym_inv(Di)
                if okD
                    r_target = r_io[i]
                    ri = if WarmStart
                        r_new = r_target - (_sym_mul(Dreg, lam_io[i]) - off_lam)
                        r_io[i] = r_new
                        r_new
                    else
                        r_target
                    end
                    if CoarseGrid
                        _cp_atomic_add_svec!(r_c, Ci, ri)
                        if !iszero(Dc_loc)
                            _cp_atomic_add_svec!(dmat_c, Ci, Dc_loc)
                        end
                    end
                    zi = _sym_mul(Dinv, ri)
                    dmat_out[i] = Dreg
                    p_out[i] = zi
                    rz_local = Float64(dot(ri, zi))
                    if TrackRef
                        rz_ref_local = WarmStart ? Float64(dot(r_target, _sym_mul(Dinv, r_target))) : rz_local
                    end
                    if ApplyDensity
                        if D_sc > zero(T)
                            reg_sc = T === Float32 ? T(1e-5) : T(1e-7)
                            d_sc_reg = D_sc * (one(T) + reg_sc)
                            inv_d_sc = one(T) / d_sc_reg
                            r_mu_target = r_mu_io[i]
                            r_mi = if WarmStart
                                rm_new = r_mu_target - (d_sc_reg * mu_io[i] - off_mu)
                                r_mu_io[i] = rm_new
                                rm_new
                            else
                                r_mu_target
                            end
                            z_mi = r_mi * inv_d_sc
                            d_mu_out[i] = d_sc_reg
                            p_mu_out[i] = z_mi
                            rz_mu_local = Float64(r_mi * z_mi)
                            if TrackRef
                                rz_mu_ref_local = WarmStart ? Float64(r_mu_target * r_mu_target * inv_d_sc) : rz_mu_local
                            end
                        else
                            d_mu_out[i] = zero(T)
                            p_mu_out[i] = zero(T)
                            if WarmStart
                                mu_io[i] = zero(T)
                            end
                        end
                    end
                else
                    active[i] = UInt8(0)
                    dmat_out[i] = zero(SVector{S, T})
                    p_out[i] = zero(SVector{D, T})
                    if WarmStart
                        lam_io[i] = zero(SVector{D, T})
                    end
                    if ApplyDensity
                        d_mu_out[i] = zero(T)
                        p_mu_out[i] = zero(T)
                        if WarmStart
                            mu_io[i] = zero(T)
                        end
                    end
                end
            end
        end
    end
    if TrackRef
        if ApplyDensity
            _block_atomic_add4_f64!(scalars, Int32(1), rz_local, Int32(13), rz_ref_local,
                                     Int32(7), rz_mu_local, Int32(14), rz_mu_ref_local)
        else
            _block_atomic_add2_f64!(scalars, Int32(1), rz_local, Int32(13), rz_ref_local)
        end
    else
        if ApplyDensity
            _block_atomic_add2_f64!(scalars, Int32(1), rz_local, Int32(7), rz_mu_local)
        else
            _block_atomic_add_f64!(scalars, Int32(1), rz_local)
        end
    end
    return nothing
end

@inline _cp_sym_b_from_mat(B::SMatrix{2, 2, T, 4}) where {T} =
    SVector{3, T}(B[1, 1], T(0.5) * (B[1, 2] + B[2, 1]), B[2, 2])
@inline _cp_sym_b_from_mat(B::SMatrix{3, 3, T, 9}) where {T} =
    SVector{6, T}(B[1, 1], T(0.5) * (B[1, 2] + B[2, 1]), T(0.5) * (B[1, 3] + B[3, 1]),
                  B[2, 2], T(0.5) * (B[2, 3] + B[3, 2]), B[3, 3])
@inline _cp_sym_to_mat(m::SVector{3, T}) where {T} =
    SMatrix{2, 2, T, 4}(m[1], m[2], m[2], m[3])
@inline _cp_sym_to_mat(m::SVector{6, T}) where {T} =
    SMatrix{3, 3, T, 9}(m[1], m[2], m[3], m[2], m[4], m[5], m[3], m[5], m[6])
@inline function _cp_neumann_wall_moment_sym(boundary_data, w, xij::SVector{D, T}, g::SVector{D, T}, Vw::T) where {D, T}
    if hasproperty(boundary_data, :wall_normals)
        @inbounds begin
            slots = boundary_data.slots
            slot = slots === nothing ? w : slots[w]
            if slot != Int32(0)
                n = boundary_data.wall_normals[slot]
                if dot(n, n) > zero(T)
                    return _cp_sym_outer(-(Vw * dot(n, xij) * dot(n, g)), n)
                end
            end
        end
    end
    return _cp_sym_b_accum(zero(SVector{D == 2 ? 3 : 6, T}), xij, g, Vw)
end

# Startup one-shot initialization of ws.active (and ws.fs_skin when free_surface_threshold > 0)
# before entering the CUDA-graph time-stepping loop so every subsequent step runs the
# single-pass fused RHS + DiagInit + VelFilter + FS-skin update kernel.
function _cp_init_active_kernel!(active_out, fs_skin_in, Position, Density, InvDensity, ParticleType,
                                 CellStart, WallCellStart, CellID, gridarg, SimKernel,
                                 m₀::T, fs_thresh::T, n_active::Int32, periodicity,
                                 ::Val{Partitioned}, ::Val{SphClip}, ::Val{FastMath}) where {T, Partitioned, SphClip, FastMath}
    i = thread_index()
    i > n_active && return nothing
    D = length(eltype(Position))
    L = D * D
    @inbounds if (!Partitioned && Int32(ParticleType[i]) != Int32(Fluid)) ||
                 (fs_skin_in !== nothing && fs_skin_in[i] != UInt8(0))
        active_out[i] = UInt8(0)
        return nothing
    end
    grid = load_grid(gridarg)
    TP = eltype(eltype(Position))
    (; h⁻¹, H, H⁻¹, H²) = SimKernel
    R = _cp_stencil_reach(grid, periodicity)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    use_clip = SphClip && periodicity === nothing && grid isa CellGrid
    s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
    s_clip = use_clip ? cell_size(grid, H) : zero(T)
    n_img = _cp_periodic_shift_count(periodicity)
    @inbounds begin
        xi = Position[i]
        Vi = m₀ * _cp_inv_rho(InvDensity, Density, i, T)
        Bi = zero(SMatrix{D, D, T, L})
        w_sum = fs_thresh > zero(T) ? (Vi * Wᵢⱼ(SimKernel, zero(T))) : zero(T)
        min_d2_fs = H²
        WallStart = (Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
        for img in Int32(1):n_img
            active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
            active_img || continue
            xq = xi + shift
            c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
            relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? _rel_finite(relᵢ) : false
            for dz in dz_lo:dz_hi
                r_z² = zero(T); ok_dz = rel_ok
                if use_clip && D == 3
                    r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, zero(T), dz)
                    ok_dz && r_z² > H² && continue
                end
                zoff = dz * ny
                for dy in -R:R
                    rowoff = (dy + zoff) * nx
                    dx_lo = Int32(0); dx_hi = Int32(-1)
                    if use_clip
                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, zero(T), dy, r_z², ok_dz)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, nothing, H)
                    end
                    j = jlo
                    while j <= jhi
                        if j != i && (Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                            xij = SVector{D, T}(xq - Position[j])
                            r2 = dot(xij, xij)
                            if r2 <= H² && r2 > zero(T)
                                is_fluid_j = Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                                if is_fluid_j && fs_skin_in !== nothing && fs_skin_in[j] != UInt8(0)
                                    min_d2_fs = min(min_d2_fs, r2)
                                end
                                inv_d = _cp_inv_d(r2, Val(FastMath))
                                d = r2 * inv_d
                                q = d * h⁻¹
                                Vj = m₀ * _cp_inv_rho(InvDensity, Density, j, T)
                                if fs_thresh > zero(T) && has_radial_gradient(SimKernel)
                                    wj, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                    g = rf * xij
                                    w_sum += Vj * wj
                                elseif has_radial_gradient(SimKernel)
                                    g = radial_gradient_factor(SimKernel, q, d) * xij
                                else
                                    g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                    fs_thresh > zero(T) && (w_sum += Vj * Wᵢⱼ(SimKernel, q))
                                end
                                Bi += -Vj * (xij * g')
                            end
                        end
                        j += Int32(1)
                    end
                    if WallStart !== nothing
                        wlo, whi = use_clip ? clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi) : _cp_row_range(periodicity, grid, WallStart, c, rowoff, xq, dy, dz, nothing, H)
                        widx = wlo
                        while widx <= whi
                            xij = SVector{D, T}(xq - Position[widx])
                            r2 = dot(xij, xij)
                            if r2 <= H² && r2 > zero(T)
                                inv_d = _cp_inv_d(r2, Val(FastMath))
                                d = r2 * inv_d
                                q = d * h⁻¹
                                Vw = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                                if fs_thresh > zero(T) && has_radial_gradient(SimKernel)
                                    ww, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                    g = rf * xij
                                    w_sum += Vw * ww
                                elseif has_radial_gradient(SimKernel)
                                    g = radial_gradient_factor(SimKernel, q, d) * xij
                                else
                                    g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                    fs_thresh > zero(T) && (w_sum += Vw * Wᵢⱼ(SimKernel, q))
                                end
                                Bi += -Vw * (xij * g')
                            end
                            widx += Int32(1)
                        end
                    end
                end
            end
        end
        s_fs = fs_skin_in === nothing ? one(T) : _cp_fs_ramp(min_d2_fs, H, H²)
        si = zero(T)
        if s_fs > zero(T)
            if fs_thresh <= zero(T)
                si = s_fs
            elseif w_sum > fs_thresh
                t = clamp((w_sum - fs_thresh) / T(0.10), zero(T), one(T))
                si = s_fs * t * t * (T(3) - T(2) * t)
            end
        end
        okB, _ = si > zero(T) ? _safe_B_inv(Bi) : (false, zero(SMatrix{D, D, T, L}))
        active_out[i] = okB ? UInt8(1) : UInt8(0)
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Closed-domain volume constraint
# ---------------------------------------------------------------------------

# Σ m/ρ per block. Overwriting the partials keeps repeated launches within one
# iteration (RK4 stages, rebuild derivatives) and graph replays correct.
function _cp_volume_partial_kernel!(partials, pmass, Density, InvDensity, ParticleType, m₀::T,
                                    n_active::Int32, step, ::Val{Partitioned}) where {T, Partitioned}
    _cp_step_active(step) || return nothing
    i = thread_index()
    volume = 0.0
    @inbounds if i <= n_active && (Partitioned || Int32(ParticleType[i]) == Int32(Fluid))
        volume = Float64(_cp_mass(pmass, i, m₀) * _cp_inv_rho(InvDensity, Density, i, T))
    end
    total = block_reduce(SVector(volume), +)
    threadIdx().x == Int32(1) && (@inbounds partials[blockIdx().x] = total[1])
    return nothing
end

function _cp_volume_rate_kernel!(rate_out::AbstractVector{T}, partials, nblocks::Int32,
                                 inv_reference::Float64, gain::Float64, step) where {T}
    _cp_step_active(step) || return nothing
    b = threadIdx().x
    volume = 0.0
    @inbounds while b <= nblocks
        volume += partials[b]
        b += blockDim().x
    end
    total = block_reduce(SVector(volume), +)
    threadIdx().x == Int32(1) && (@inbounds rate_out[1] = T(gain * (total[1] * inv_reference - 1.0)))
    return nothing
end

function _cp_apply_volume_rate_kernel!(dρdtI, volume_rate, ParticleType, n_active::Int32, step,
                                       ::Val{Partitioned}) where {Partitioned}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if Partitioned || Int32(ParticleType[i]) == Int32(Fluid)
        dρdtI[i] += volume_rate[1]
    end
    return nothing
end

"""
Measure the fluid volume of the evaluated state and return the device buffer holding the
uniform density rate that restores the initial volume, or `nothing` when disabled.
"""
function launch_closed_volume_rate!(state::ConservativePressureState{D, T}, Density, InvDensity, ParticleType,
                                    SimKernel, SimConstants, n_active::Int32, partitioned::Val, pmass, step) where {D, T}
    (; cfg, ws) = state
    (cfg.volume_conservation > zero(T) && ws.volume_reference > 0.0) || return nothing
    nblocks = cld(Int(n_active), _CP_VEC_THREADS)
    gain = Float64(cfg.volume_conservation) * Float64(SimConstants.ρ₀) * Float64(SimConstants.c₀) / Float64(SimKernel.h)
    @cuda threads=_CP_VEC_THREADS blocks=nblocks _cp_volume_partial_kernel!(
        ws.volume_partials, pmass, Density, InvDensity, ParticleType, T(SimConstants.m₀), n_active, step, partitioned)
    @cuda threads=_CP_VEC_THREADS blocks=1 _cp_volume_rate_kernel!(
        ws.volume_rate, ws.volume_partials, Int32(nblocks), inv(ws.volume_reference), gain, step)
    return ws.volume_rate
end

function _cp_equal_volume_mass_kernel!(pmass, pmass_half, Density, ParticleType, V₀::T, n_active::Int32, ::Val{Partitioned}) where {T, Partitioned}
    i = thread_index()
    i > n_active && return nothing
    @inbounds if Partitioned || Int32(ParticleType[i]) == Int32(Fluid)
        pmass[i] = pmass_half[i] = Density[i] * V₀
    end
    return nothing
end

"""
Give the fluid particles of a sorted initial state equal volumes `m₀ / ρ₀`, i.e. masses `ρᵢ m₀ / ρ₀`.
"""
function equalize_particle_volumes!(ws::ConservativePressureWorkspace{D, T}, Density, ParticleType, m₀::T, ρ₀::T,
                                    n_active::Int32, partitioned::Val) where {D, T}
    @cuda threads=_CP_VEC_THREADS blocks=cld(Int(n_active), _CP_VEC_THREADS) _cp_equal_volume_mass_kernel!(
        ws.pmass, ws.pmass_half, Density, ParticleType, m₀ / ρ₀, n_active, partitioned)
    return nothing
end

prepare_conservative_pressure!(::Nothing, args...; kwargs...) = nothing
function prepare_conservative_pressure!(state::ConservativePressureState{D, T}, Position, Density, ParticleType,
                                        CellStart, WallCellStart, grid, SimKernel, SimConstants, n_fluid;
                                        InvDensity = nothing, CellID = nothing,
                                        Velocity = nothing, boundary_data = nothing,
                                        spherical_row_clip::Val = Val(false), periodicity = nothing) where {D, T}
    (; cfg, ws) = state
    partitioned = WallCellStart !== nothing && n_fluid !== nothing
    n_active = Int32(partitioned ? n_fluid : length(Position))
    n_active <= Int32(0) && return nothing
    part_val = Val(partitioned)
    m₀ = T(SimConstants.m₀)
    c₀ = T(SimConstants.c₀)
    ρ₀ = T(SimConstants.ρ₀)
    ρ₀⁻¹ = inv(ρ₀)
    blocks = cld(Int(n_active), _CP_THREADS)
    use_vmas = _cp_uses_var_mass(cfg) && !isempty(ws.pmass)
    if use_vmas && !ws.pmass_ready
        fill!(ws.pmass, m₀)
        fill!(ws.pmass_half, m₀)
        ws.pmass_ready = true
    end
    use_vmas && cfg.uniform_initial_volume && equalize_particle_volumes!(ws, Density, ParticleType, m₀, ρ₀, n_active, part_val)
    if cfg.volume_conservation > zero(T)
        nblocks = cld(Int(n_active), _CP_VEC_THREADS)
        @cuda threads=_CP_VEC_THREADS blocks=nblocks _cp_volume_partial_kernel!(
            ws.volume_partials, use_vmas ? ws.pmass : nothing, Density, InvDensity, ParticleType,
            m₀, n_active, nothing, part_val)
        ws.volume_reference = sum(Array(view(ws.volume_partials, 1:nblocks)))
    end
    fm = (T === Float32)
    fm_val = Val(fm)
    use_self_fs = cfg.free_surface_threshold > zero(T) && !isempty(ws.fs_skin)
    if use_self_fs
        @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_detect_fs_skin_kernel!(
            ws.fs_skin, Position, Density, InvDensity, ParticleType,
            CellStart, WallCellStart, CellID, grid, nothing, SimKernel,
            m₀, cfg.free_surface_threshold, n_active, nothing, periodicity,
            part_val, spherical_row_clip, fm_val)
    end
    fs_in = use_self_fs ? ws.fs_skin : nothing
    @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_init_active_kernel!(
        ws.active, fs_in, Position, Density, InvDensity, ParticleType,
        CellStart, WallCellStart, CellID, grid, SimKernel,
        m₀, cfg.free_surface_threshold, n_active, periodicity,
        part_val, spherical_row_clip, fm_val)
    !isempty(ws.p_bulk) && fill!(ws.p_bulk, zero(T))
    fill!(ws.lambda, zero(SVector{D, T}))
    if _cp_uses_advect_shift(cfg) && !isempty(ws.shift_vel)
        p_shift = cfg.shifting_pressure + cfg.shifting_pressure_coeff * ρ₀ * (c₀ * c₀)
        alpha_tv = T(2) * p_shift * ρ₀⁻¹ / (c₀ * c₀)
        consistent_wall = Val(cfg.salih_consistent_operators && hasproperty(boundary_data, :wall_normals))
        @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_compute_shift_vel_kernel!(
            ws.shift_vel, fs_in, ws.pmass,
            Position, Density, InvDensity, ParticleType,
            CellStart, WallCellStart, CellID, boundary_data, grid, nothing, SimKernel,
            m₀, c₀, ρ₀, ρ₀⁻¹, T(SimConstants.dx), alpha_tv,
            n_active, nothing, periodicity, part_val, spherical_row_clip, fm_val, consistent_wall, Val(use_vmas),
            Velocity, cfg.shifting_flow_coeff)
        if !isempty(ws.lam_shift)
            vec_blocks = cld(Int(n_active), _CP_VEC_THREADS)
            @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_pack_lam_shift_kernel!(ws.lam_shift, ws.lambda, ws.shift_vel, ws.active, n_active)
        end
    end
    ws.fused_ready = true
    return nothing
end

# Single-pass fused setup kernel collapsing up to 4 neighbor passes into 1:
#   1. Outer free-surface skin detection (fs_skin_out from w_sum & B_sym)
#   2. RHS assembly (F_corr - F_SPH, wall-normal filter, shifting, bulk pressure update)
#   3. Block-PCG diagonal D_i, inverse D_i^{-1}, warm-start residual r_0 = r_target - A * lam_0
#   4. Compact 1st-order velocity gradient G_c for the 4th-order high-pass velocity filter
# Reads active_in (fixed across this fused pass, SpMV, and apply_delta for exact SPD A = A^T
# and exact Newton's 3rd law F_ij = -F_ji) and writes active_out / fs_skin_out / p_bulk_out
# committed after apply_delta via _cp_commit_fused_state_kernel! (pointer-invariant for graphs).
@inline function _cp_load_state(vel_rho, ::Nothing, Density, InvDensity, Pressure, j::Int32,
                                c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, ::Bool, ::Val{NeedRho} = Val(false)) where {T, NeedRho}
    @inbounds begin
        ρ = NeedRho ? Density[j] : zero(T)
        inv_ρ = _cp_inv_rho(InvDensity, Density, j, T)
        p = _cp_pressure(Pressure, Density, j, c₀, ρ₀, ρ₀⁻¹, p_bg)
        return nothing, inv_ρ, p, ρ
    end
end
@inline function _cp_load_state(vel_rho, Velocity, Density, InvDensity, Pressure, j::Int32,
                                c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, need_vel::Bool, ::Val{NeedRho} = Val(false)) where {T, NeedRho}
    @inbounds if vel_rho isa AbstractVector{VelRhoP{2, Float32}}
        vr = load_vel_rho(vel_rho, j)
        ρ = T(vr.rho)
        inv_ρ = inv(ρ)
        p = T(vr.p)
        return vr.vel, inv_ρ, p, ρ
    elseif vel_rho !== nothing
        vr = load_vel_rho(vel_rho, j)
        ρ = T(vr.rho)
        inv_ρ = InvDensity === nothing ? inv(ρ) : InvDensity[j]
        p = Pressure === nothing ? EquationOfStateGamma7(ρ, c₀, ρ₀, ρ₀⁻¹, p_bg) : Pressure[j]
        return vr.vel, inv_ρ, p, ρ
    else
        v = need_vel ? Velocity[j] : zero(eltype(Velocity))
        ρ = NeedRho ? Density[j] : zero(T)
        inv_ρ = _cp_inv_rho(InvDensity, Density, j, T)
        p = _cp_pressure(Pressure, Density, j, c₀, ρ₀, ρ₀⁻¹, p_bg)
        return v, inv_ρ, p, ρ
    end
end

function _cp_fused_rhs_diag_kernel!(lam_io, r_out, p_out, dmat_out,
                                    vel_grad_out, p_bulk_in, p_bulk_out,
                                    active_in, active_out, fs_skin_in, fs_skin_out, scalars,
                                    Position, Density, InvDensity, Velocity, Pressure, ParticleType,
                                    CellStart, WallCellStart, WallRowMask, vel_rho, CellID, boundary_data, gridarg, cell_overflow, SimKernel,
                                    m₀::T, c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, fs_thresh::T, bulk_visc::T,
                                    p_shift::T, shift_damp::T, r_g_inv::T,
                                    n_active::Int32, step, periodicity,
                                    ::Val{Partitioned}, ::Val{UseBulk}, ::Val{UseVelFilter}, ::Val{SelfFS},
                                    ::Val{HasDirections}, ::Val{ConsistentWall}, ::Val{SphClip}, ::Val{FastMath},
                                    ::Val{TrackRef}, ::Val{EdgeWeight}, ::Val{ShiftMode},
                                    pmass = nothing, shift_vel_out = nothing,
                                    alpha_tv::T = zero(T), flow_coeff::T = zero(T), dx_shift::T = zero(T),
                                    ::Val{AdvectShift} = Val(false),
                                    density_gradient_out = nothing,
                                    ::Val{ScaledP} = Val(false)) where {T, Partitioned, UseBulk, UseVelFilter, SelfFS, HasDirections, ConsistentWall, SphClip, FastMath, TrackRef, EdgeWeight, ShiftMode, AdvectShift, ScaledP}
    _cp_step_active(step) || return nothing
    i = thread_index()
    if i == Int32(1)
        @inbounds for s in Int32(1):Int32(16)
            scalars[s] = 0.0
        end
    end
    D = length(eltype(Position))
    L = D * D
    S = (D * (D + 1)) ÷ 2
    rz_local = 0.0
    rz_ref_local = 0.0
    if i <= n_active
        @inbounds begin
            skip_type = !Partitioned && Int32(ParticleType[i]) != Int32(Fluid)
            if skip_type
                active_out[i] = UInt8(0)
                r_out[i] = zero(SVector{D, T})
                p_out[i] = zero(SVector{D, T})
                dmat_out[i] = zero(SVector{S, T})
                lam_io[i] = zero(SVector{D, T})
                UseBulk && (p_bulk_out[i] = zero(T))
                UseVelFilter && (vel_grad_out[i] = zero(SMatrix{D, D, T, L}))
                SelfFS && (fs_skin_out[i] = UInt8(0))
                AdvectShift && (shift_vel_out[i] = zero(SVector{D, T}))
                density_gradient_out === nothing || (density_gradient_out[i] = zero(SVector{D, T}))
            else
                act_i = active_in[i] != UInt8(0)
                ext_fs_i = (!SelfFS && fs_skin_in !== nothing && fs_skin_in[i] != UInt8(0))
                skin_i = SelfFS && (fs_skin_in[i] != UInt8(0))
                grid = load_grid(gridarg)
                TP = eltype(eltype(Position))
                (; h, h⁻¹, H, H⁻¹, H²) = SimKernel
                R = _cp_stencil_reach(grid, periodicity)
                nx = grid.dims[1]
                ny = D == 3 ? grid.dims[2] : Int32(1)
                dz_lo = D == 3 ? -R : Int32(0)
                dz_hi = D == 3 ? R : Int32(0)
                inv_s = bin_scale(grid, TP(H⁻¹))
                use_clip = SphClip && periodicity === nothing && grid isa CellGrid
                s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
                s_clip = use_clip ? cell_size(grid, H) : zero(T)
                δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
                use_proj_shift = ShiftMode !== :none && ShiftMode !== :kernel_potential
                need_grad_c = use_proj_shift || AdvectShift
                use_sdamp = use_proj_shift && (shift_damp > zero(T)) && (Velocity !== nothing)
                need_flow_vel = AdvectShift && (flow_coeff > zero(T)) && (Velocity !== nothing)
                need_vel = UseBulk || use_sdamp || UseVelFilter || need_flow_vel
                n_img = _cp_periodic_shift_count(periodicity)
                xi = Position[i]
                mi = _cp_mass(pmass, i, m₀)
                Vi = mi * _cp_inv_rho(InvDensity, Density, i, T)
                WallStart = (Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing

                if !act_i
                    r_out[i] = zero(SVector{D, T})
                    p_out[i] = zero(SVector{D, T})
                    dmat_out[i] = zero(SVector{S, T})
                    lam_io[i] = zero(SVector{D, T})
                    UseBulk && (p_bulk_out[i] = zero(T))
                    density_gradient_out === nothing || (density_gradient_out[i] = zero(SVector{D, T}))
                    UseVelFilter && (vel_grad_out[i] = zero(SMatrix{D, D, T, L}))
                    AdvectShift && (shift_vel_out[i] = zero(SVector{D, T}))
                    if ext_fs_i
                        active_out[i] = UInt8(0)
                    else
                        # Lightweight geometric check to update fs_skin_out and re-admit newly submerged particles.
                        Bi = zero(SVector{S, T})
                        need_w_inact = SelfFS || (fs_thresh > zero(T))
                        w_sum = need_w_inact ? (Vi * Wᵢⱼ(SimKernel, zero(T))) : zero(T)
                        min_d2_fs = H²
                        for img in Int32(1):n_img
                            active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
                            active_img || continue
                            xq = xi + shift
                            c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
                            relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
                            rel_ok = use_clip ? _rel_finite(relᵢ) : false
                            for dz in dz_lo:dz_hi
                                δ_dz = δ_ov; r_z² = zero(T); ok_dz = rel_ok
                                if use_clip && D == 3
                                    δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                                    r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                                    ok_dz && r_z² > H² && continue
                                end
                                zoff = dz * ny
                                for dy in -R:R
                                    rowoff = (dy + zoff) * nx
                                    if use_clip
                                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                                        dx_lo > dx_hi && continue
                                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                                    else
                                        jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                                    end
                                    j = jlo
                                    while j <= jhi
                                        if j != i && (Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                                            xij = SVector{D, T}(xq - Position[j])
                                            r2 = dot(xij, xij)
                                            if r2 <= H² && r2 > zero(T)
                                                is_fluid_j = Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                                                if is_fluid_j && fs_skin_in !== nothing && fs_skin_in[j] != UInt8(0)
                                                    min_d2_fs = min(min_d2_fs, r2)
                                                end
                                                inv_d = _cp_inv_d(r2, Val(FastMath))
                                                d = r2 * inv_d
                                                q = d * h⁻¹
                                                mj_in = is_fluid_j ? _cp_mass(pmass, j, m₀) : m₀
                                                Vj = mj_in * _cp_inv_rho(InvDensity, Density, j, T)
                                                if need_w_inact && has_radial_gradient(SimKernel)
                                                    wj, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                                    w_sum += Vj * wj
                                                    Bi += _cp_sym_outer(-Vj * rf, xij)
                                                elseif has_radial_gradient(SimKernel)
                                                    rf = radial_gradient_factor(SimKernel, q, d)
                                                    Bi += _cp_sym_outer(-Vj * rf, xij)
                                                else
                                                    g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                                    need_w_inact && (w_sum += Vj * Wᵢⱼ(SimKernel, q))
                                                    Bi = _cp_sym_b_accum(Bi, xij, g, Vj)
                                                end
                                            end
                                        end
                                        j += Int32(1)
                                    end
                                end
                            end
                            if WallStart !== nothing
                                if WallRowMask !== nothing && periodicity === nothing
                                    wmask = WallRowMask[c]
                                    while wmask != zero(wmask)
                                        bit = Int32(trailing_zeros(wmask))
                                        wmask &= wmask - one(wmask)
                                        row = wall_mask_row(grid, bit)
                                        wlo, whi = if use_clip
                                            δ_row = (D == 3 && cell_overflow !== nothing) ? load_slab_overflow(cell_overflow, lzᵢ + row.dz, T, Val(false)) : δ_ov
                                            r_z², ok_dz = D == 3 ? sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_row, row.dz) : (zero(T), rel_ok)
                                            (ok_dz && r_z² > H²) && continue
                                            dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_row, row.dy, r_z², ok_dz)
                                            dx_lo > dx_hi && continue
                                            clipped_row_range(WallStart, c + row.off, dx_lo, dx_hi)
                                        else
                                            row_range(grid, WallStart, c, row.off)
                                        end
                                        widx = wlo
                                        while widx <= whi
                                            xij = SVector{D, T}(xq - Position[widx])
                                            r2 = dot(xij, xij)
                                            if r2 <= H² && r2 > zero(T)
                                                inv_d = _cp_inv_d(r2, Val(FastMath))
                                                d = r2 * inv_d
                                                q = d * h⁻¹
                                                Vw = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                                                if need_w_inact && has_radial_gradient(SimKernel)
                                                    ww, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                                    w_sum += Vw * ww
                                                    Bi += _cp_sym_outer(-Vw * rf, xij)
                                                elseif has_radial_gradient(SimKernel)
                                                    rf = radial_gradient_factor(SimKernel, q, d)
                                                    Bi += _cp_sym_outer(-Vw * rf, xij)
                                                else
                                                    g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                                    need_w_inact && (w_sum += Vw * Wᵢⱼ(SimKernel, q))
                                                    Bi = _cp_sym_b_accum(Bi, xij, g, Vw)
                                                end
                                            end
                                            widx += Int32(1)
                                        end
                                    end
                                else
                                    for dz in dz_lo:dz_hi
                                        δ_dz = δ_ov; r_z² = zero(T); ok_dz = rel_ok
                                        if use_clip && D == 3
                                            δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                                            r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                                            ok_dz && r_z² > H² && continue
                                        end
                                        zoff = dz * ny
                                        for dy in -R:R
                                            rowoff = (dy + zoff) * nx
                                            wlo, whi = if use_clip
                                                dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                                                dx_lo > dx_hi && continue
                                                clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi)
                                            else
                                                _cp_row_range(periodicity, grid, WallStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                                            end
                                            widx = wlo
                                            while widx <= whi
                                                xij = SVector{D, T}(xq - Position[widx])
                                                r2 = dot(xij, xij)
                                                if r2 <= H² && r2 > zero(T)
                                                    inv_d = _cp_inv_d(r2, Val(FastMath))
                                                    d = r2 * inv_d
                                                    q = d * h⁻¹
                                                    Vw = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                                                    if need_w_inact && has_radial_gradient(SimKernel)
                                                        ww, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                                        w_sum += Vw * ww
                                                        Bi += _cp_sym_outer(-Vw * rf, xij)
                                                    elseif has_radial_gradient(SimKernel)
                                                        rf = radial_gradient_factor(SimKernel, q, d)
                                                        Bi += _cp_sym_outer(-Vw * rf, xij)
                                                    else
                                                        g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                                        need_w_inact && (w_sum += Vw * Wᵢⱼ(SimKernel, q))
                                                        Bi = _cp_sym_b_accum(Bi, xij, g, Vw)
                                                    end
                                                end
                                                widx += Int32(1)
                                            end
                                        end
                                    end
                                end
                            end
                        end
                        if SelfFS
                            is_skin = (w_sum < fs_thresh) || (_cp_sym_min_eigenvalue(Bi) < T(0.69))
                            fs_skin_out[i] = is_skin ? UInt8(1) : UInt8(0)
                        end
                        s_fs = fs_skin_in === nothing ? one(T) : _cp_fs_ramp(min_d2_fs, H, H²)
                        si = zero(T)
                        if s_fs > zero(T) && !skin_i
                            if fs_thresh <= zero(T)
                                si = s_fs
                            elseif w_sum > fs_thresh
                                t = clamp((w_sum - fs_thresh) / T(0.10), zero(T), one(T))
                                si = s_fs * t * t * (T(3) - T(2) * t)
                            end
                        end
                        okB, _ = si > zero(T) ? _safe_B_inv(_cp_sym_to_mat(Bi)) : (false, zero(SMatrix{D, D, T, L}))
                        active_out[i] = okB ? UInt8(1) : UInt8(0)
                    end
                else
                    Vi_m0 = Vi * m₀
                    V0 = m₀ * ρ₀⁻¹
                    vi_s, _, pi, ρi = _cp_load_state(vel_rho, Velocity, Density, InvDensity, Pressure, i, c₀, ρ₀, ρ₀⁻¹, p_bg, need_vel || (ShiftMode === :zero_work && Velocity !== nothing), Val(density_gradient_out !== nothing))
                    vi = vi_s
                    fsph = zero(SVector{D, T})
                    gp_diff = zero(SVector{D, T})
                    grho_diff = density_gradient_out !== nothing ? zero(SVector{D, T}) : nothing
                    grad_C = zero(SVector{D, T})
                    v_diff_sum = zero(SVector{D, T})
                    u_rel_num = zero(T)
                    u_rel_den = zero(T)
                    Di = zero(SVector{S, T})
                    off_lam = zero(SVector{D, T})
                    Bi = zero(SVector{S, T})
                    J_raw = UseBulk ? zero(SMatrix{D, D, T, L}) : nothing
                    Bi_c = UseVelFilter ? zero(SVector{S, T}) : nothing
                    Jv_c = UseVelFilter ? zero(SMatrix{D, D, T, L}) : nothing
                    use_adv_rep = AdvectShift && (dx_shift > zero(T))
                    inv_W_dx = use_adv_rep ? inv(Wᵢⱼ(SimKernel, dx_shift * h⁻¹)) : zero(T)
                    need_w_all = SelfFS || (fs_thresh > zero(T)) || use_sdamp || need_flow_vel || use_adv_rep
                    w_sum = need_w_all ? (Vi * Wᵢⱼ(SimKernel, zero(T))) : zero(T)
                    min_d2_fs = H²
                    has_wall = false
                    # When Partitioned == true, Pass 1 scans CellStart (Fluid-only) with zero wall
                    # accumulators live in registers; Pass 2 scans WallStart gated by WallRowMask.
                    Mw_acc = (HasDirections && !Partitioned) ? zero(SVector{S, T}) : nothing
                    wall_dir = (!HasDirections && !Partitioned) ? zero(SVector{D, T}) : nothing
                    w_wall_sum = (!HasDirections && !Partitioned) ? zero(T) : nothing

                    for img in Int32(1):n_img
                        active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
                        active_img || continue
                        xq = xi + shift
                        c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
                        relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
                        rel_ok = use_clip ? _rel_finite(relᵢ) : false
                        for dz in dz_lo:dz_hi
                            δ_dz = δ_ov; r_z² = zero(T); ok_dz = rel_ok
                            if use_clip && D == 3
                                δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                                r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                                ok_dz && r_z² > H² && continue
                            end
                            zoff = dz * ny
                            for dy in -R:R
                                rowoff = (dy + zoff) * nx
                                if use_clip
                                    dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                                    dx_lo > dx_hi && continue
                                    jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                                else
                                    jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                                end
                                j = jlo
                                while j <= jhi
                                    if j != i && (Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                                        xij = SVector{D, T}(xq - Position[j])
                                        r2 = dot(xij, xij)
                                        if r2 <= H² && r2 > zero(T)
                                            is_fluid_j = Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                                            act_j = is_fluid_j && active_in[j] != UInt8(0)
                                            if is_fluid_j && fs_skin_in !== nothing && fs_skin_in[j] != UInt8(0)
                                                min_d2_fs = min(min_d2_fs, r2)
                                            end
                                            inv_d = _cp_inv_d(r2, Val(FastMath))
                                            d = r2 * inv_d
                                            q = d * h⁻¹
                                            vj_s, inv_ρj, pj, ρj = _cp_load_state(vel_rho, Velocity, Density, InvDensity, Pressure, j, c₀, ρ₀, ρ₀⁻¹, p_bg, need_vel, Val(density_gradient_out !== nothing))
                                            mj = is_fluid_j ? _cp_mass(pmass, j, m₀) : m₀
                                            Vj = mj * inv_ρj
                                            need_w = need_w_all || !is_fluid_j
                                            rf = zero(T)
                                            if need_w && has_radial_gradient(SimKernel)
                                                wj, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                                g = rf * xij
                                            elseif has_radial_gradient(SimKernel)
                                                rf = radial_gradient_factor(SimKernel, q, d)
                                                g = rf * xij
                                                wj = zero(T)
                                            else
                                                g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                                wj = need_w ? Wᵢⱼ(SimKernel, q) : zero(T)
                                            end
                                            p_sph_j = is_fluid_j ? (pi + pj) : _cp_wall_pressure_sum(boundary_data, pi, pj)
                                            fsph -= p_sph_j * ((Vi * Vj) * g)
                                            gp_diff += (Vj * (pj - pi)) * g
                                            if density_gradient_out !== nothing
                                                grho_diff += (Vj * (ρj - ρi)) * g
                                            end
                                            if need_grad_c
                                                if use_adv_rep
                                                    wr_j = wj * inv_W_dx
                                                    wr_j2 = wr_j * wr_j
                                                    grad_C += (V0 * (one(T) + T(0.2) * (wr_j2 * wr_j2))) * g
                                                else
                                                    grad_C += V0 * g
                                                end
                                            end
                                            if has_radial_gradient(SimKernel)
                                                Bi += _cp_sym_outer(-Vj * rf, xij)
                                            else
                                                Bi = _cp_sym_b_accum(Bi, xij, g, Vj)
                                            end
                                            if need_vel
                                                vj = vj_s
                                                if UseBulk
                                                    J_raw += Vj * ((vj - vi) * g')
                                                end
                                                if use_sdamp
                                                    v_diff_sum += (Vj * wj) * (vj - vi)
                                                end
                                                if need_flow_vel
                                                    dv_fl = vi - vj
                                                    vw_j = Vj * wj
                                                    u_rel_num += vw_j * dot(dv_fl, dv_fl)
                                                    u_rel_den += vw_j
                                                end
                                                if UseVelFilter
                                                    u_g = d * r_g_inv
                                                    if u_g < one(T)
                                                        w_g = one(T) - u_g
                                                        w_g2 = w_g * w_g
                                                        gc = w_g2 * g
                                                        vj_f = is_fluid_j ? vj : _cp_wall_visc_vel(boundary_data, Velocity, j)
                                                        if has_radial_gradient(SimKernel)
                                                            Bi_c += _cp_sym_outer(-Vj * w_g2 * rf, xij)
                                                        else
                                                            Bi_c = _cp_sym_b_accum(Bi_c, xij, gc, Vj)
                                                        end
                                                        Jv_c += Vj * ((vj_f - vi) * gc')
                                                    end
                                                end
                                            end
                                            if need_w_all
                                                w_sum += Vj * wj
                                            end
                                            if !is_fluid_j
                                                has_wall = true
                                                if HasDirections
                                                    wall_directions = _cp_wall_directions(boundary_data, Val(ConsistentWall))
                                                    slots = _cp_boundary_slots(boundary_data)
                                                    slot_j = slots === nothing ? j : slots[j]
                                                    direction_j = slot_j == Int32(0) ? zero(xij) : wall_directions[slot_j]
                                                    direction_sq = dot(direction_j, direction_j)
                                                    if direction_sq > zero(T)
                                                        nw = direction_j * _cp_inv_d(direction_sq, Val(FastMath))
                                                        Mw_acc += _cp_sym_outer(Vj * wj, nw)
                                                    elseif ConsistentWall
                                                        nw = xij * inv_d
                                                        Mw_acc += _cp_sym_outer(Vj * wj, nw)
                                                    end
                                                else
                                                    wall_dir += Vj * g
                                                    w_wall_sum += Vj * wj
                                                end
                                            end
                                            # Fused diag_init (NeumannFS = true: include active fluid + all walls)
                                            if !is_fluid_j || act_j
                                                ViVj = Vi * Vj
                                                cij = if EdgeWeight === :kernel && has_radial_gradient(SimKernel)
                                                    ViVj * abs(rf) * inv_d
                                                else
                                                    _cp_gl_c(SimKernel, q, xij, d, inv_d, ViVj, Val(EdgeWeight))
                                                end
                                                Di += _cp_sym_outer(cij, xij)
                                                if act_j
                                                    off_lam += (cij * dot(xij, lam_io[j])) * xij
                                                end
                                            end
                                        end
                                    end
                                    j += Int32(1)
                                end
                            end
                        end
                    end

                    if density_gradient_out !== nothing
                        # Only fluid pairs are summed so far (Partitioned): exact renormalized ∇ρ.
                        density_gradient_out[i] = _sym_solve_renorm(Bi, grho_diff)
                    end

                    # Pass 2 (Partitioned WallStart): skipped in 1 instruction when WallRowMask[c] == 0.
                    Mw_acc_p2 = HasDirections ? (Partitioned ? zero(SVector{S, T}) : Mw_acc) : nothing
                    wall_dir_p2 = !HasDirections ? (Partitioned ? zero(SVector{D, T}) : wall_dir) : nothing
                    w_wall_sum_p2 = !HasDirections ? (Partitioned ? zero(T) : w_wall_sum) : nothing
                    if WallStart !== nothing
                        wall_directions = HasDirections ? _cp_wall_directions(boundary_data, Val(ConsistentWall)) : nothing
                        slots = HasDirections ? _cp_boundary_slots(boundary_data) : nothing
                        if WallRowMask !== nothing && periodicity === nothing
                            c = _cp_stencil_cell(CellID, i, Int32(1), grid, xi, inv_s)
                            wmask = WallRowMask[c]
                            if wmask != zero(wmask)
                                relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xi, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
                                rel_ok = use_clip ? _rel_finite(relᵢ) : false
                                while wmask != zero(wmask)
                                    bit = Int32(trailing_zeros(wmask))
                                    wmask &= wmask - one(wmask)
                                    row = wall_mask_row(grid, bit)
                                    wlo, whi = if use_clip
                                        δ_row = (D == 3 && cell_overflow !== nothing) ? load_slab_overflow(cell_overflow, lzᵢ + row.dz, T, Val(false)) : δ_ov
                                        r_z², ok_dz = D == 3 ? sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_row, row.dz) : (zero(T), rel_ok)
                                        (ok_dz && r_z² > H²) && continue
                                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_row, row.dy, r_z², ok_dz)
                                        dx_lo > dx_hi && continue
                                        clipped_row_range(WallStart, c + row.off, dx_lo, dx_hi)
                                    else
                                        row_range(grid, WallStart, c, row.off)
                                    end
                                    widx = wlo
                                    while widx <= whi
                                        xij = SVector{D, T}(xi - Position[widx])
                                        r2 = dot(xij, xij)
                                        if r2 <= H² && r2 > zero(T)
                                            has_wall = true
                                            inv_d = _cp_inv_d(r2, Val(FastMath))
                                            d = r2 * inv_d
                                            q = d * h⁻¹
                                            vw_s, inv_ρw, pw = _cp_load_state(vel_rho, Velocity, Density, InvDensity, Pressure, widx, c₀, ρ₀, ρ₀⁻¹, p_bg, UseBulk || use_sdamp || need_flow_vel)
                                            Vw = m₀ * inv_ρw
                                            rf = zero(T)
                                            if has_radial_gradient(SimKernel)
                                                ww, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                                g = rf * xij
                                            else
                                                g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                                ww = Wᵢⱼ(SimKernel, q)
                                            end
                                            fsph -= _cp_wall_pressure_sum(boundary_data, pi, pw) * ((Vi * Vw) * g)
                                            gp_diff += (Vw * (pw - pi)) * g
                                            if need_grad_c
                                                if use_adv_rep
                                                    wr_w = ww * inv_W_dx
                                                    wr_w2 = wr_w * wr_w
                                                    grad_C += (V0 * (one(T) + T(0.2) * (wr_w2 * wr_w2))) * g
                                                else
                                                    grad_C += V0 * g
                                                end
                                            end
                                            if has_radial_gradient(SimKernel)
                                                Bi += _cp_sym_outer(-Vw * rf, xij)
                                            else
                                                Bi = _cp_sym_b_accum(Bi, xij, g, Vw)
                                            end
                                            if need_vel
                                                if UseBulk
                                                    J_raw += Vw * ((vw_s - vi) * g')
                                                end
                                                if use_sdamp
                                                    v_diff_sum += (Vw * ww) * (vw_s - vi)
                                                end
                                                if need_flow_vel
                                                    dv_wl = vi - vw_s
                                                    vw_w = Vw * ww
                                                    u_rel_num += vw_w * dot(dv_wl, dv_wl)
                                                    u_rel_den += vw_w
                                                end
                                                if UseVelFilter
                                                    u_g = d * r_g_inv
                                                    if u_g < one(T)
                                                        w_g = one(T) - u_g
                                                        w_g2 = w_g * w_g
                                                        gc = w_g2 * g
                                                        vw_f = _cp_wall_visc_vel(boundary_data, Velocity, widx)
                                                        if has_radial_gradient(SimKernel)
                                                            Bi_c += _cp_sym_outer(-Vw * w_g2 * rf, xij)
                                                        else
                                                            Bi_c = _cp_sym_b_accum(Bi_c, xij, gc, Vw)
                                                        end
                                                        Jv_c += Vw * ((vw_f - vi) * gc')
                                                    end
                                                end
                                            end
                                            if need_w_all
                                                w_sum += Vw * ww
                                            end
                                            if HasDirections
                                                slot_w = slots === nothing ? widx : slots[widx]
                                                direction_w = slot_w == Int32(0) ? zero(xij) : wall_directions[slot_w]
                                                direction_sq = dot(direction_w, direction_w)
                                                if direction_sq > zero(T)
                                                    nw = direction_w * _cp_inv_d(direction_sq, Val(FastMath))
                                                    Mw_acc_p2 += _cp_sym_outer(Vw * ww, nw)
                                                elseif ConsistentWall
                                                    nw = xij * inv_d
                                                    Mw_acc_p2 += _cp_sym_outer(Vw * ww, nw)
                                                end
                                            else
                                                wall_dir_p2 += Vw * g
                                                w_wall_sum_p2 += Vw * ww
                                            end
                                            cij = if EdgeWeight === :kernel && has_radial_gradient(SimKernel)
                                                (Vi_m0 * inv_ρw) * abs(rf) * inv_d
                                            else
                                                _cp_gl_c(SimKernel, q, xij, d, inv_d, Vi_m0 * inv_ρw, Val(EdgeWeight))
                                            end
                                            Di += _cp_sym_outer(cij, xij)
                                        end
                                        widx += Int32(1)
                                    end
                                end
                            end
                        else
                            for img in Int32(1):n_img
                                active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
                                active_img || continue
                                xq = xi + shift
                                c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
                                relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
                                rel_ok = use_clip ? _rel_finite(relᵢ) : false
                                for dz in dz_lo:dz_hi
                                    δ_dz = δ_ov; r_z² = zero(T); ok_dz = rel_ok
                                    if use_clip && D == 3
                                        δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                                        r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                                        ok_dz && r_z² > H² && continue
                                    end
                                    zoff = dz * ny
                                    for dy in -R:R
                                        rowoff = (dy + zoff) * nx
                                        wlo, whi = if use_clip
                                            dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                                            dx_lo > dx_hi && continue
                                            clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi)
                                        else
                                            _cp_row_range(periodicity, grid, WallStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                                        end
                                        widx = wlo
                                        while widx <= whi
                                            xij = SVector{D, T}(xq - Position[widx])
                                            r2 = dot(xij, xij)
                                            if r2 <= H² && r2 > zero(T)
                                                has_wall = true
                                                inv_d = _cp_inv_d(r2, Val(FastMath))
                                                d = r2 * inv_d
                                                q = d * h⁻¹
                                                vw_s, inv_ρw, pw = _cp_load_state(vel_rho, Velocity, Density, InvDensity, Pressure, widx, c₀, ρ₀, ρ₀⁻¹, p_bg, UseBulk || use_sdamp || need_flow_vel)
                                                Vw = m₀ * inv_ρw
                                                rf = zero(T)
                                                if has_radial_gradient(SimKernel)
                                                    ww, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                                    g = rf * xij
                                                else
                                                    g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                                    ww = Wᵢⱼ(SimKernel, q)
                                                end
                                                fsph -= _cp_wall_pressure_sum(boundary_data, pi, pw) * ((Vi * Vw) * g)
                                                gp_diff += (Vw * (pw - pi)) * g
                                                if need_grad_c
                                                    if use_adv_rep
                                                        wr_w = ww * inv_W_dx
                                                        wr_w2 = wr_w * wr_w
                                                        grad_C += (V0 * (one(T) + T(0.2) * (wr_w2 * wr_w2))) * g
                                                    else
                                                        grad_C += V0 * g
                                                    end
                                                end
                                                if has_radial_gradient(SimKernel)
                                                    Bi += _cp_sym_outer(-Vw * rf, xij)
                                                else
                                                    Bi = _cp_sym_b_accum(Bi, xij, g, Vw)
                                                end
                                                if need_vel
                                                    if UseBulk
                                                        J_raw += Vw * ((vw_s - vi) * g')
                                                    end
                                                    if use_sdamp
                                                        v_diff_sum += (Vw * ww) * (vw_s - vi)
                                                    end
                                                    if need_flow_vel
                                                        dv_wl = vi - vw_s
                                                        vw_w = Vw * ww
                                                        u_rel_num += vw_w * dot(dv_wl, dv_wl)
                                                        u_rel_den += vw_w
                                                    end
                                                    if UseVelFilter
                                                        u_g = d * r_g_inv
                                                        if u_g < one(T)
                                                            w_g = one(T) - u_g
                                                            w_g2 = w_g * w_g
                                                            gc = w_g2 * g
                                                            vw_f = _cp_wall_visc_vel(boundary_data, Velocity, widx)
                                                            if has_radial_gradient(SimKernel)
                                                                Bi_c += _cp_sym_outer(-Vw * w_g2 * rf, xij)
                                                            else
                                                                Bi_c = _cp_sym_b_accum(Bi_c, xij, gc, Vw)
                                                            end
                                                            Jv_c += Vw * ((vw_f - vi) * gc')
                                                        end
                                                    end
                                                end
                                                if need_w_all
                                                    w_sum += Vw * ww
                                                end
                                                if HasDirections
                                                    slot_w = slots === nothing ? widx : slots[widx]
                                                    direction_w = slot_w == Int32(0) ? zero(xij) : wall_directions[slot_w]
                                                    direction_sq = dot(direction_w, direction_w)
                                                    if direction_sq > zero(T)
                                                        nw = direction_w * _cp_inv_d(direction_sq, Val(FastMath))
                                                        Mw_acc_p2 += _cp_sym_outer(Vw * ww, nw)
                                                    elseif ConsistentWall
                                                        nw = xij * inv_d
                                                        Mw_acc_p2 += _cp_sym_outer(Vw * ww, nw)
                                                    end
                                                else
                                                    wall_dir_p2 += Vw * g
                                                    w_wall_sum_p2 += Vw * ww
                                                end
                                                cij = if EdgeWeight === :kernel && has_radial_gradient(SimKernel)
                                                    (Vi_m0 * inv_ρw) * abs(rf) * inv_d
                                                else
                                                    _cp_gl_c(SimKernel, q, xij, d, inv_d, Vi_m0 * inv_ρw, Val(EdgeWeight))
                                                end
                                                Di += _cp_sym_outer(cij, xij)
                                            end
                                            widx += Int32(1)
                                        end
                                    end
                                end
                            end
                        end
                    end

                    if SelfFS
                        is_skin = (w_sum < fs_thresh) || (_cp_sym_min_eigenvalue(Bi) < T(0.69))
                        fs_skin_out[i] = is_skin ? UInt8(1) : UInt8(0)
                    end
                    s_fs = fs_skin_in === nothing ? one(T) : _cp_fs_ramp(min_d2_fs, H, H²)
                    si = zero(T)
                    if s_fs > zero(T) && !skin_i && !ext_fs_i
                        if fs_thresh <= zero(T)
                            si = s_fs
                        elseif w_sum > fs_thresh
                            t = clamp((w_sum - fs_thresh) / T(0.10), zero(T), one(T))
                            si = s_fs * t * t * (T(3) - T(2) * t)
                        end
                    end
                    okB, Binv = si > zero(T) ? _safe_B_inv(_cp_sym_to_mat(Bi)) : (false, zero(SMatrix{D, D, T, L}))
                    Mw = zero(SMatrix{D, D, T, L})
                    if has_wall && (okB || AdvectShift)
                        Mw = if HasDirections
                            _cp_sym_to_mat(Mw_acc_p2)
                        else
                            wd2 = dot(wall_dir_p2, wall_dir_p2)
                            if wd2 > zero(T) && w_wall_sum_p2 > zero(T)
                                nw = wall_dir_p2 * _cp_inv_d(wd2, Val(FastMath))
                                w_wall_sum_p2 * (nw * nw')
                            else
                                zero(SMatrix{D, D, T, L})
                            end
                        end
                    end
                    if AdvectShift
                        if skin_i || ext_fs_i
                            shift_vel_out[i] = zero(SVector{D, T})
                        else
                            g_tan = has_wall ? _wall_normal_filter(Mw, grad_C, T(0.03)) : grad_C
                            u_rms = (need_flow_vel && u_rel_den > zero(T)) ? sqrt(u_rel_num / u_rel_den) : zero(T)
                            u_shift = min(alpha_tv * c₀ + flow_coeff * u_rms, T(0.1) * c₀)
                            dv_sh = -(s_fs * h * u_shift) * g_tan
                            dv_sh2 = dot(dv_sh, dv_sh)
                            dt_sh = _cp_step_dt(step, zero(T))
                            v_cap = dt_sh > zero(T) ? min(T(0.05) * c₀, T(0.2) * dx_shift / dt_sh) : T(0.05) * c₀
                            if dv_sh2 > v_cap * v_cap
                                dv_sh = dv_sh * (v_cap * _cp_inv_d(dv_sh2, Val(FastMath)))
                            end
                            shift_vel_out[i] = dv_sh
                        end
                    end
                    okD, Dreg, Dinv = _reg_sym_inv_vec(Di)
                    if okD
                        r_target = zero(SVector{D, T})
                        if okB
                            F_corr = -Vi * (Binv * gp_diff)
                            dF = F_corr - fsph
                            if use_proj_shift
                                F_sh = -(T(2) * p_shift * Vi) * grad_C
                                if ShiftMode !== :isotropic && ShiftMode !== :zero_work && has_wall
                                    F_sh = _wall_normal_filter(Mw, F_sh, T(0.03))
                                end
                                if ShiftMode === :isobar_tangential
                                    gp_corr = -(F_corr / Vi)
                                    eps_p = T(0.05) * p_shift * h⁻¹
                                    denom_p = dot(gp_corr, gp_corr) + eps_p * eps_p
                                    F_sh = F_sh - (dot(F_sh, gp_corr) / denom_p) * gp_corr
                                elseif ShiftMode === :zero_work
                                    v_ref2 = T(2.5e-3) * (p_shift * ρ₀⁻¹)
                                    denom_v = dot(vi, vi) + v_ref2
                                    F_sh = F_sh - (dot(F_sh, vi) / denom_v) * vi
                                end
                                if use_sdamp && w_sum > zero(T)
                                    gamma_s = T(2) * shift_damp * sqrt(T(2) * p_shift * ρ₀⁻¹) * h⁻¹
                                    F_sh = F_sh + (gamma_s * m₀ / w_sum) * v_diff_sum
                                end
                                dF = dF + F_sh
                            end
                            r_target = si * dF
                            if UseBulk
                                div_corr = sum(Binv .* transpose(J_raw))
                                p_bulk_out[i] = -(si * bulk_visc * Density[i] * c₀ * h) * div_corr
                            end
                            if UseVelFilter
                                okBc, Binv_c = _safe_B_inv_scaled(_cp_sym_to_mat(Bi_c))
                                vel_grad_out[i] = okBc ? (Jv_c * Binv_c) : zero(SMatrix{D, D, T, L})
                            end
                        else
                            UseBulk && (p_bulk_out[i] = zero(T))
                            UseVelFilter && (vel_grad_out[i] = zero(SMatrix{D, D, T, L}))
                        end
                        ri = r_target - (_sym_mul(Dreg, lam_io[i]) - off_lam)
                        zi = _sym_mul(Dinv, ri)
                        r_out[i] = ri
                        dmat_out[i] = Dreg
                        if ScaledP
                            w_i = pmass === nothing ? _cp_inv_rho(InvDensity, Density, i, T) : Vi
                            p_out[i] = w_i * zi
                        else
                            p_out[i] = zi
                        end
                        rz_local = Float64(dot(ri, zi))
                        if TrackRef
                            rz_ref_local = Float64(dot(r_target, _sym_mul(Dinv, r_target)))
                        end
                        active_out[i] = okB ? UInt8(1) : UInt8(0)
                    else
                        r_out[i] = zero(SVector{D, T})
                        dmat_out[i] = zero(SVector{S, T})
                        p_out[i] = zero(SVector{D, T})
                        lam_io[i] = zero(SVector{D, T})
                        UseBulk && (p_bulk_out[i] = zero(T))
                        UseVelFilter && (vel_grad_out[i] = zero(SMatrix{D, D, T, L}))
                        active_out[i] = UInt8(0)
                    end
                end
            end
        end
    end
    if TrackRef
        _block_atomic_add2_f64!(scalars, Int32(1), rz_local, Int32(13), rz_ref_local)
    else
        _block_atomic_add_f64!(scalars, Int32(1), rz_local)
    end
    return nothing
end

function _cp_commit_fused_state_kernel!(active, active_next, lam, fs_skin, fs_skin_next,
                                        p_bulk, p_bulk_next, n_active::Int32, step,
                                        ::Val{SelfFS}, ::Val{UseBulk}) where {SelfFS, UseBulk}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds begin
        a = active_next[i]
        active[i] = a
        if a == UInt8(0)
            lam[i] = zero(eltype(lam))
        end
        if SelfFS
            fs_skin[i] = fs_skin_next[i]
        end
        if UseBulk
            p_bulk[i] = p_bulk_next[i]
        end
    end
    return nothing
end

# Device-side adaptive convergence check (compile-time gated via Val(UseTol) for zero overhead when tol==0).
@inline _cp_std_converged(scalars, cur::Int32, tol_sq::Float64, ::Val{SolveMu}, ::Val{false}) where {SolveMu} = false
@inline function _cp_std_converged(scalars, cur::Int32, tol_sq::Float64, ::Val{SolveMu}, ::Val{true}) where {SolveMu}
    @inbounds begin
        lam_done = scalars[Int32(1) + cur] <= tol_sq * scalars[Int32(13)]
        if !SolveMu
            return lam_done
        end
        return lam_done && (scalars[Int32(7) + cur] <= tol_sq * scalars[Int32(14)])
    end
end

# Matrix-free Block-PCG SpMV (lean register footprint, direct Position[j] + cached InvDensity + SphClip):
#   Ap_i = D_i p_i - ∑_{j active} c_ij (x_ij · p_j) x_ij
#   and (when SolveMu=true) fused K=1 scalar SpMV: Ap_mu_i = D_sc_i p_mu_i - ∑_{j active} w_ij p_mu_j
function _cp_spmv_kernel!(Ap_out, p_in, dmat, Ap_mu_out, p_mu_in, d_mu,
                          active, scalars,
                          Position, GridPosition, Density, InvDensity, ParticleType,
                          CellStart, CellID, gridarg, cell_overflow, SimKernel,
                          m₀::T, n_active::Int32, cur::Int32, nxt::Int32, tol_sq::Float64, step, periodicity,
                          ::Val{Partitioned}, ::Val{CheckTypes}, ::Val{SolveMu},
                          ::Val{SphClip}, ::Val{FastMath}, ::Val{UseTol}, ::Val{EdgeWeight},
                          pmass = nothing, ::Val{ScaledP} = Val(false), ::Val{WriteAp} = Val(true)) where {T, Partitioned, CheckTypes, SolveMu, SphClip, FastMath, UseTol, EdgeWeight, ScaledP, WriteAp}
    _cp_step_active(step) || return nothing
    i = thread_index()
    if _cp_std_converged(scalars, cur, tol_sq, Val(SolveMu), Val(UseTol))
        # The next sweep reads the other bank, which still holds an older residual.
        if i == Int32(1)
            @inbounds scalars[Int32(1) + nxt] = scalars[Int32(1) + cur]
            SolveMu && (@inbounds scalars[Int32(7) + nxt] = scalars[Int32(7) + cur])
        end
        return nothing
    end
    if i == Int32(1)
        @inbounds scalars[Int32(1) + nxt] = 0.0
        if SolveMu
            @inbounds scalars[Int32(7) + nxt] = 0.0
        end
    end
    D = length(eltype(Position))
    pAp_local = 0.0
    pAp_mu_local = 0.0
    if i <= n_active
        @inbounds if active[i] == UInt8(0)
            Ap_out[i] = zero(SVector{D, T})
            if SolveMu
                Ap_mu_out[i] = zero(T)
            end
        else
            grid = load_grid(gridarg)
            TP = GridPosition === nothing ? eltype(eltype(Position)) : eltype(eltype(GridPosition))
            (; h⁻¹, H, H⁻¹, H²) = SimKernel
            R = _cp_stencil_reach(grid, periodicity)
            nx = grid.dims[1]
            ny = D == 3 ? grid.dims[2] : Int32(1)
            dz_lo = D == 3 ? -R : Int32(0)
            dz_hi = D == 3 ? R : Int32(0)
            inv_s = bin_scale(grid, TP(H⁻¹))
            use_clip = SphClip && periodicity === nothing && grid isa CellGrid
            s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
            s_clip = use_clip ? cell_size(grid, H) : zero(T)
            δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
            n_img = _cp_periodic_shift_count(periodicity)
            xi = Position[i]
            mi = _cp_mass(pmass, i, m₀)
            inv_ρi = _cp_inv_rho(InvDensity, Density, i, T)
            Vi = mi * inv_ρi
            Vi_m0 = Vi * m₀
            pi_vec = if ScaledP
                inv_wi = pmass === nothing ? Density[i] : (Density[i] / mi)
                inv_wi * p_in[i]
            else
                p_in[i]
            end
            hoist_wend_k = !SolveMu && (SimKernel isa SPHKernelInstance{<:WendlandC2}) && (EdgeWeight === :kernel || EdgeWeight === :linear2)
            accL = hoist_wend_k ? zero(SVector{D, T}) : _sym_mul(dmat[i], pi_vec)
            pmi = SolveMu ? p_mu_in[i] : zero(T)
            acc_mu = SolveMu ? d_mu[i] * pmi : zero(T)
            xi_grid = GridPosition === nothing ? xi : GridPosition[i]
            for img in Int32(1):n_img
                active_img, shift_g = _cp_periodic_shift(xi_grid, TP(H), periodicity, img)
                active_img || continue
                xq_grid = xi_grid + shift_g
                xq = xi + SVector{D, eltype(xi)}(shift_g)
                c = _cp_stencil_cell(CellID, i, img, grid, xq_grid, inv_s)
                relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq_grid, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
                rel_ok = use_clip ? _rel_finite(relᵢ) : false
                for dz in dz_lo:dz_hi
                    δ_dz = δ_ov
                    r_z² = zero(T)
                    ok_dz = rel_ok
                    if use_clip && D == 3
                        δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                        r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                        if ok_dz && r_z² > H²
                            continue
                        end
                    end
                    zoff = dz * ny
                    for dy in -R:R
                        rowoff = (dy + zoff) * nx
                        if use_clip
                            dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                            dx_lo > dx_hi && continue
                            jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                        else
                            jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq_grid, dy, dz, cell_overflow, H)
                        end
                        j = jlo
                        while j <= jhi
                            if j != i && (!CheckTypes || Partitioned || Int32(ParticleType[j]) == Int32(Fluid))
                                if ScaledP && !SolveMu
                                    # p_in[j] already stores active[j] ? w_j * p[j] : 0, eliminating
                                    # active[j], InvDensity[j], and pmass[j] loads from the inner loop.
                                    xij = SVector{D, T}(xq - Position[j])
                                    r2 = dot(xij, xij)
                                    if r2 <= H² && r2 > zero(T)
                                        inv_d = _cp_inv_d(r2, Val(FastMath))
                                        d = r2 * inv_d
                                        if hoist_wend_k
                                            if EdgeWeight === :kernel
                                                u = T(2) - d * h⁻¹
                                                c_part = (u * u * u) * inv_d
                                            else
                                                s = max(one(T) - d * H⁻¹, zero(T))
                                                c_part = (s * s) * inv_d
                                            end
                                            accL += (c_part * dot(xij, p_in[j])) * xij
                                        else
                                            q = d * h⁻¹
                                            v_sc = pmass === nothing ? Vi_m0 : Vi
                                            cij = _cp_gl_c(SimKernel, q, xij, d, inv_d, v_sc, Val(EdgeWeight))
                                            accL -= (cij * dot(xij, p_in[j])) * xij
                                        end
                                    end
                                elseif active[j] != UInt8(0)
                                    xij = SVector{D, T}(xq - Position[j])
                                    r2 = dot(xij, xij)
                                    if r2 <= H² && r2 > zero(T)
                                        inv_d = _cp_inv_d(r2, Val(FastMath))
                                        d = r2 * inv_d
                                        inv_ρj = _cp_inv_rho(InvDensity, Density, j, T)
                                        mj = _cp_mass(pmass, j, m₀)
                                        if hoist_wend_k
                                            w_j = pmass === nothing ? inv_ρj : (mj * inv_ρj)
                                            if EdgeWeight === :kernel
                                                u = T(2) - d * h⁻¹
                                                c_part = (w_j * (u * u * u)) * inv_d
                                            else
                                                s = max(one(T) - d * H⁻¹, zero(T))
                                                c_part = (w_j * (s * s)) * inv_d
                                            end
                                            accL += (c_part * dot(xij, p_in[j])) * xij
                                        else
                                            q = d * h⁻¹
                                            ViVj = Vi * (mj * inv_ρj)
                                            if SolveMu
                                                cij, wij = _cp_gl_c_and_w(SimKernel, q, xij, d, inv_d, ViVj, Val(EdgeWeight))
                                                accL -= (cij * dot(xij, p_in[j])) * xij
                                                acc_mu -= wij * p_mu_in[j]
                                            else
                                                cij = _cp_gl_c(SimKernel, q, xij, d, inv_d, ViVj, Val(EdgeWeight))
                                                accL -= (cij * dot(xij, p_in[j])) * xij
                                            end
                                        end
                                    end
                                end
                            end
                            j += Int32(1)
                        end
                    end
                end
            end
            if hoist_wend_k
                v_sc = pmass === nothing ? Vi_m0 : Vi
                scale_i = EdgeWeight === :kernel ? (v_sc * abs(SimKernel.αD_grad)) : (v_sc * (T(8) * SimKernel.αD_grad))
                accL = _sym_mul(dmat[i], pi_vec) - scale_i * accL
            end
            WriteAp && (Ap_out[i] = accL)
            pAp_local = Float64(dot(pi_vec, accL))
            if SolveMu
                Ap_mu_out[i] = acc_mu
                pAp_mu_local = Float64(pmi * acc_mu)
            end
        end
    end
    if SolveMu
        _block_atomic_add2_f64!(scalars, Int32(4) + cur, pAp_local, Int32(10) + cur, pAp_mu_local)
    else
        _block_atomic_add_f64!(scalars, Int32(4) + cur, pAp_local)
    end
    return nothing
end

function _cp_update_kernel!(lam, r, p, Ap_z, dmat,
                            mu, r_mu, p_mu, Ap_z_mu, d_mu,
                            active, scalars, n_active::Int32,
                            cur::Int32, nxt::Int32, tol_sq::Float64, step,
                            ::Val{T}, ::Val{SolveMu}, ::Val{UseTol},
                            ::Val{IsLast} = Val(false),
                            Density = nothing, pmass = nothing,
                            ::Val{ScaledP} = Val(false),
                            lam_shift = nothing, shift_vel = nothing) where {T, SolveMu, UseTol, IsLast, ScaledP}
    _cp_step_active(step) || return nothing
    if !(IsLast && lam_shift !== nothing)
        _cp_std_converged(scalars, cur, tol_sq, Val(SolveMu), Val(UseTol)) && return nothing
    end
    i = thread_index()
    if IsLast
        if i <= n_active
            @inbounds if active[i] != UInt8(0)
                conv = _cp_std_converged(scalars, cur, tol_sq, Val(SolveMu), Val(UseTol))
                lam_new = lam[i]
                if !conv
                    rz_cur = scalars[Int32(1) + cur]
                    pAp_cur = scalars[Int32(4) + cur]
                    lam_conv = UseTol && (rz_cur <= tol_sq * scalars[Int32(13)])
                    alpha = (pAp_cur > 1e-30 && rz_cur > 1e-30 && !lam_conv) ? T(rz_cur / pAp_cur) : zero(T)
                    pi_vec = ScaledP ? ((pmass === nothing ? Density[i] : (Density[i] / pmass[i])) * p[i]) : p[i]
                    lam_new = lam_new + alpha * pi_vec
                    lam[i] = lam_new
                    if SolveMu
                        d_sc = d_mu[i]
                        if d_sc > zero(T)
                            rz_m = scalars[Int32(7) + cur]
                            pAp_m = scalars[Int32(10) + cur]
                            mu_conv = UseTol && (rz_m <= tol_sq * scalars[Int32(14)])
                            alpha_m = (pAp_m > 1e-30 && rz_m > 1e-30 && !mu_conv) ? T(rz_m / pAp_m) : zero(T)
                            mu[i] = mu[i] + alpha_m * p_mu[i]
                        end
                    end
                end
                if lam_shift !== nothing
                    sv = shift_vel[i]
                    lam_shift[i] = SVector{4, Float32}(Float32(lam_new[1]), Float32(lam_new[2]), Float32(sv[1]), Float32(sv[2]))
                end
            elseif lam_shift !== nothing
                lam_shift[i] = zero(SVector{4, Float32})
            end
        end
        return nothing
    end
    if i == Int32(1)
        @inbounds scalars[Int32(4) + nxt] = 0.0
        if SolveMu
            @inbounds scalars[Int32(10) + nxt] = 0.0
        end
    end
    rz_local = 0.0
    rz_mu_local = 0.0
    if i <= n_active
        @inbounds if active[i] != UInt8(0)
            rz_cur = scalars[Int32(1) + cur]
            pAp_cur = scalars[Int32(4) + cur]
            lam_conv = UseTol && (rz_cur <= tol_sq * scalars[Int32(13)])
            alpha = (pAp_cur > 1e-30 && rz_cur > 1e-30 && !lam_conv) ? T(rz_cur / pAp_cur) : zero(T)
            pi_vec = ScaledP ? ((pmass === nothing ? Density[i] : (Density[i] / pmass[i])) * p[i]) : p[i]
            lam[i] = lam[i] + alpha * pi_vec
            ri_new = r[i] - alpha * Ap_z[i]
            zi_new = _sym_mul(_sym_inv(dmat[i]), ri_new)
            r[i] = ri_new
            Ap_z[i] = zi_new
            rz_local = Float64(dot(ri_new, zi_new))
            if SolveMu
                d_sc = d_mu[i]
                if d_sc > zero(T)
                    rz_m = scalars[Int32(7) + cur]
                    pAp_m = scalars[Int32(10) + cur]
                    mu_conv = UseTol && (rz_m <= tol_sq * scalars[Int32(14)])
                    alpha_m = (pAp_m > 1e-30 && rz_m > 1e-30 && !mu_conv) ? T(rz_m / pAp_m) : zero(T)
                    mu[i] = mu[i] + alpha_m * p_mu[i]
                    rm_new = r_mu[i] - alpha_m * Ap_z_mu[i]
                    zm_new = rm_new / d_sc
                    r_mu[i] = rm_new
                    Ap_z_mu[i] = zm_new
                    rz_mu_local = Float64(rm_new * zm_new)
                end
            end
        end
    end
    if SolveMu
        _block_atomic_add2_f64!(scalars, Int32(1) + nxt, rz_local, Int32(7) + nxt, rz_mu_local, Val(8))
    else
        _block_atomic_add_f64!(scalars, Int32(1) + nxt, rz_local, Val(8))
    end
    return nothing
end

function _cp_p_update_kernel!(p, z, p_mu, z_mu, active, scalars, n_active::Int32,
                              cur::Int32, nxt::Int32, tol_sq::Float64, step,
                              ::Val{T}, ::Val{SolveMu}, ::Val{UseTol},
                              Density = nothing, InvDensity = nothing, pmass = nothing,
                              ::Val{ScaledP} = Val(false)) where {T, SolveMu, UseTol, ScaledP}
    _cp_step_active(step) || return nothing
    _cp_std_converged(scalars, nxt, tol_sq, Val(SolveMu), Val(UseTol)) && return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if active[i] != UInt8(0)
        rz_cur = scalars[Int32(1) + cur]
        rz_nxt = scalars[Int32(1) + nxt]
        beta_cg = (rz_cur > 1e-30 && rz_nxt > 1e-30) ? T(rz_nxt / rz_cur) : zero(T)
        if ScaledP
            inv_ρi = _cp_inv_rho(InvDensity, Density, i, T)
            w_i = pmass === nothing ? inv_ρi : (pmass[i] * inv_ρi)
            p[i] = w_i * z[i] + beta_cg * p[i]
        else
            p[i] = z[i] + beta_cg * p[i]
        end
        if SolveMu
            rz_m_cur = scalars[Int32(7) + cur]
            rz_m_nxt = scalars[Int32(7) + nxt]
            beta_m = (rz_m_cur > 1e-30 && rz_m_nxt > 1e-30) ? T(rz_m_nxt / rz_m_cur) : zero(T)
            p_mu[i] = z_mu[i] + beta_m * p_mu[i]
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# 2-Level Cell-Aggregate Galerkin Coarse-Grid Warm-Start (A_c = P^T A P)
# ---------------------------------------------------------------------------

function _cp_coarse_zero_kernel!(r_c, lam_c, dmat_c, off_c, scalars_c, nc::Int32, step, ::Val{D}, ::Val{T}, ::Val{S}) where {D, T, S}
    _cp_step_active(step) || return nothing
    i = thread_index()
    if i == Int32(1)
        @inbounds for s in Int32(1):Int32(4)
            scalars_c[s] = 0.0
        end
    end
    i > nc && return nothing
    nslots = D == 2 ? Int32(8) : Int32(26)
    @inbounds begin
        r_c[i] = zero(SVector{D, T})
        lam_c[i] = zero(SVector{D, T})
        dmat_c[i] = zero(SVector{S, T})
        for s in Int32(1):nslots
            off_c[i, s] = zero(SVector{S, T})
        end
    end
    return nothing
end

@inline function _reg_sym_inv_vec(m::SVector{3, T}) where {T}
    return _reg_sym_inv(SMatrix{2, 2, T, 4}(m[1], m[2], m[2], m[3]))
end
@inline function _reg_sym_inv_vec(m::SVector{6, T}) where {T}
    return _reg_sym_inv(SMatrix{3, 3, T, 9}(m[1], m[2], m[3], m[2], m[4], m[5], m[3], m[5], m[6]))
end

function _cp_coarse_diag_inv_kernel!(r_c, z_c, p_c, dmat_c, dinv_c, scalars_c, nc::Int32, step, ::Val{D}, ::Val{T}, ::Val{S}) where {D, T, S}
    _cp_step_active(step) || return nothing
    i = thread_index()
    rz_loc = 0.0
    if i <= nc
        @inbounds begin
            ok, Dreg, Dinv = _reg_sym_inv_vec(dmat_c[i])
            if ok
                ri = r_c[i]
                zi = _sym_mul(Dinv, ri)
                dmat_c[i] = Dreg
                dinv_c[i] = Dinv
                z_c[i] = zi
                p_c[i] = zi
                rz_loc = Float64(dot(ri, zi))
            else
                dmat_c[i] = zero(SVector{S, T})
                dinv_c[i] = zero(SVector{S, T})
                z_c[i] = zero(SVector{D, T})
                p_c[i] = zero(SVector{D, T})
            end
        end
    end
    _block_atomic_add_f64!(scalars_c, Int32(1), rz_loc, Val(8))
    return nothing
end

function _cp_coarse_spmv_kernel!(Ap_c, p_c, dmat_c, off_c, scalars_c, cdims::NTuple{D, Int32}, nc::Int32,
                                 cur::Int32, nxt::Int32, step, ::Val{T}) where {D, T}
    _cp_step_active(step) || return nothing
    i = thread_index()
    if i == Int32(1)
        @inbounds scalars_c[Int32(1) + nxt] = 0.0
    end
    pAp_loc = 0.0
    if i <= nc
        @inbounds begin
            dm = dmat_c[i]
            if dm[1] > zero(T)
                pi_v = p_c[i]
                acc = _sym_mul(dm, pi_v)
                idx0 = i - Int32(1)
                ncx = cdims[1]
                cx = idx0 % ncx
                if D == 2
                    cy = idx0 ÷ ncx
                    ncy = cdims[2]
                    slot = Int32(0)
                    for dy in Int32(-1):Int32(1)
                        ny_c = cy + dy
                        for dx in Int32(-1):Int32(1)
                            (dx == Int32(0) && dy == Int32(0)) && continue
                            slot += Int32(1)
                            nx_c = cx + dx
                            if nx_c >= Int32(0) && nx_c < ncx && ny_c >= Int32(0) && ny_c < ncy
                                nb = Int32(1) + nx_c + ncx * ny_c
                                acc -= _sym_mul(off_c[i, slot], p_c[nb])
                            end
                        end
                    end
                else
                    ncy = cdims[2]; ncz = cdims[3]
                    rem_yz = idx0 ÷ ncx
                    cy = rem_yz % ncy
                    cz = rem_yz ÷ ncy
                    slot = Int32(0)
                    for dz in Int32(-1):Int32(1)
                        nz_c = cz + dz
                        for dy in Int32(-1):Int32(1)
                            ny_c = cy + dy
                            for dx in Int32(-1):Int32(1)
                                (dx == Int32(0) && dy == Int32(0) && dz == Int32(0)) && continue
                                slot += Int32(1)
                                nx_c = cx + dx
                                if nx_c >= Int32(0) && nx_c < ncx && ny_c >= Int32(0) && ny_c < ncy && nz_c >= Int32(0) && nz_c < ncz
                                    nb = Int32(1) + nx_c + ncx * (ny_c + ncy * nz_c)
                                    acc -= _sym_mul(off_c[i, slot], p_c[nb])
                                end
                            end
                        end
                    end
                end
                Ap_c[i] = acc
                pAp_loc = Float64(dot(pi_v, acc))
            else
                Ap_c[i] = zero(SVector{D, T})
            end
        end
    end
    _block_atomic_add_f64!(scalars_c, Int32(3) + cur, pAp_loc, Val(8))
    return nothing
end

function _cp_coarse_update_kernel!(lam_c, r_c, z_c, p_c, Ap_c, dinv_c, scalars_c, nc::Int32,
                                   cur::Int32, nxt::Int32, step, ::Val{T}) where {T}
    _cp_step_active(step) || return nothing
    i = thread_index()
    if i == Int32(1)
        @inbounds scalars_c[Int32(3) + nxt] = 0.0
    end
    rz_loc = 0.0
    if i <= nc
        @inbounds if dinv_c[i][1] > zero(T)
            rz_cur = scalars_c[Int32(1) + cur]
            pAp_cur = scalars_c[Int32(3) + cur]
            alpha = (pAp_cur > 1e-30 && rz_cur > 1e-30) ? T(rz_cur / pAp_cur) : zero(T)
            lam_c[i] = lam_c[i] + alpha * p_c[i]
            ri_new = r_c[i] - alpha * Ap_c[i]
            zi_new = _sym_mul(dinv_c[i], ri_new)
            r_c[i] = ri_new
            z_c[i] = zi_new
            rz_loc = Float64(dot(ri_new, zi_new))
        end
    end
    _block_atomic_add_f64!(scalars_c, Int32(1) + nxt, rz_loc, Val(8))
    return nothing
end

function _cp_coarse_p_update_kernel!(p_c, z_c, dinv_c, scalars_c, nc::Int32,
                                     cur::Int32, nxt::Int32, step, ::Val{T}) where {T}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > nc && return nothing
    @inbounds if dinv_c[i][1] > zero(T)
        rz_cur = scalars_c[Int32(1) + cur]
        rz_nxt = scalars_c[Int32(1) + nxt]
        beta = (rz_cur > 1e-30 && rz_nxt > 1e-30) ? T(rz_nxt / rz_cur) : zero(T)
        p_c[i] = z_c[i] + beta * p_c[i]
    end
    return nothing
end

function _cp_coarse_prolong_kernel!(lam_fine, p_fine, lam_c, active,
                                    Position, CellID, gridarg, SimKernel, cdims::NTuple{D, Int32}, shifts::NTuple{D, Int32},
                                    n_active::Int32, step) where {D}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds active[i] == UInt8(0) && return nothing
    grid = load_grid(gridarg)
    TP = eltype(eltype(Position))
    inv_s = bin_scale(grid, TP(SimKernel.H⁻¹))
    @inbounds begin
        c = _cp_stencil_cell(CellID, i, Int32(1), grid, Position[i], inv_s)
        Ci = _cp_coarse_lin(_cp_coarse_coords(grid, c, shifts, cdims), cdims)
        dl = lam_c[Ci]
        lam_fine[i] = lam_fine[i] + dl
        p_fine[i] = dl
    end
    return nothing
end

function _cp_coarse_refresh_r_kernel!(r_fine, p_fine, Ap_fine, dmat_fine,
                                      active, scalars, n_active::Int32, step)
    _cp_step_active(step) || return nothing
    i = thread_index()
    if i == Int32(1)
        @inbounds scalars[Int32(4)] = 0.0
    end
    rz_loc = 0.0
    if i <= n_active
        @inbounds if active[i] != UInt8(0)
            ri_new = r_fine[i] - Ap_fine[i]
            zi_new = _sym_mul(_sym_inv(dmat_fine[i]), ri_new)
            r_fine[i] = ri_new
            p_fine[i] = zi_new
            rz_loc = Float64(dot(ri_new, zi_new))
        end
    end
    _block_atomic_add_f64!(scalars, Int32(1), rz_loc, Val(8))
    return nothing
end

function _ensure_coarse_workspace!(ws::ConservativePressureWorkspace{D, T, S}, grid) where {D, T, S}
    # If already pre-allocated on host (e.g., via reorder_conservative_pressure! outside CUDA graph capture),
    # avoid any device-to-host Array(grid)[1] read during graph capture!
    if !(grid isa CellGrid) && ws.coarse !== nothing
        return ws.coarse
    end
    g = grid isa CellGrid ? grid : Array(grid)[1]
    R = Int32(reach(g))
    Rx = Int32(x_reach(g))
    shifts = D == 2 ? (_cp_coarse_shift(Rx), _cp_coarse_shift(R)) :
                      (_cp_coarse_shift(Rx), _cp_coarse_shift(R), _cp_coarse_shift(R))
    cdims = ntuple(d -> ((g.dims[d] - Int32(1)) >> shifts[d]) + Int32(1), Val(D))
    if ws.coarse === nothing || ws.coarse.dims != cdims || ws.coarse.shifts != shifts
        ws.coarse = CoarseCPWorkspace{D, T, S}(cdims, shifts)
    end
    return ws.coarse
end

# ---------------------------------------------------------------------------
# Mixed-Precision Float32 Defect-Correction Inner PCG (for Float64 Runs)
# ---------------------------------------------------------------------------

function _cp_cast_to_f32_kernel!(pos32, inv_rho32, lam32, r32, p32, dmat32,
                                 mu32, r_mu32, p_mu32, d_mu32,
                                 Position, Density, InvDensity, r64, p64, dmat64,
                                 r_mu64, p_mu64, d_mu64,
                                 n_total::Int32, n_active::Int32, step,
                                 ::Val{D}, ::Val{S}, ::Val{ApplyDensity}) where {D, S, ApplyDensity}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_total && return nothing
    @inbounds begin
        x0 = Position[1]
        pos32[i] = SVector{D, Float32}(Position[i] - x0)
        inv_rho32[i] = Float32(_cp_inv_rho(InvDensity, Density, i, Float64))
        if i <= n_active
            lam32[i] = zero(SVector{D, Float32})
            r32[i] = SVector{D, Float32}(r64[i])
            p32[i] = SVector{D, Float32}(p64[i])
            dmat32[i] = SVector{S, Float32}(dmat64[i])
            if ApplyDensity
                mu32[i] = 0.0f0
                r_mu32[i] = Float32(r_mu64[i])
                p_mu32[i] = Float32(p_mu64[i])
                d_mu32[i] = Float32(d_mu64[i])
            end
        end
    end
    return nothing
end

function _cp_accum_from_f32_kernel!(lam64, lam32, mu64, mu32, active, n_active::Int32, step,
                                    ::Val{D}, ::Val{ApplyDensity}) where {D, ApplyDensity}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if active[i] != UInt8(0)
        lam64[i] = lam64[i] + SVector{D, Float64}(lam32[i])
        if ApplyDensity
            mu64[i] = mu64[i] + Float64(mu32[i])
        end
    end
    return nothing
end

# Standalone full acceleration kernel: a_i = (F_i^SPH + ∑_j ΔF_ij) / m_0
function _cp_accel_kernel!(Acceleration, lam, active, Position, Density, Pressure, CellStart, gridarg,
                           SimKernel, m₀::T, beta::T, n::Int32, periodicity, ::Val{EdgeWeight}) where {T, EdgeWeight}
    i = thread_index()
    i > n && return nothing
    grid = load_grid(gridarg)
    D = length(eltype(Position))
    TP = eltype(eltype(Position))
    (; h⁻¹, H, H⁻¹, H²) = SimKernel
    R = _cp_stencil_reach(grid, periodicity)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    n_img = _cp_periodic_shift_count(periodicity)
    @inbounds begin
        xi = Position[i]
        Vi = m₀ / Density[i]
        pi = Pressure[i]
        li = lam[i]
        act_i = active[i] != UInt8(0)
        f_acc = zero(SVector{D, T})
        for img in Int32(1):n_img
            active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
            active_img || continue
            xq = xi + shift
            c = linear_cell(grid, cell_coords(xq, inv_s))
            for dz in dz_lo:dz_hi
                zoff = dz * ny
                for dy in -R:R
                    jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, (dy + zoff) * nx, xq, dy, dz, nothing, H)
                    j = jlo
                    while j <= jhi
                        if j != i
                            xij = SVector{D, T}(xq - Position[j])
                            r2 = dot(xij, xij)
                            if r2 <= H² && r2 > zero(T)
                                d = sqrt(r2)
                                inv_d = inv(d)
                                q = d * h⁻¹
                                Vj = m₀ / Density[j]
                                pj = Pressure[j]
                                g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                Asph = (Vi * Vj) * g
                                f_acc -= (pi + pj) * Asph
                                if act_i || active[j] != UInt8(0)
                                    e = xij * inv_d
                                    wij_sph = abs(dot(Asph, e))
                                    wij_gl = EdgeWeight === :kernel ? wij_sph : (_cp_gl_c(SimKernel, q, xij, d, inv_d, Vi * Vj, Val(EdgeWeight)) * r2)
                                    df_mag = wij_gl * dot(li - lam[j], e)
                                    if isfinite(beta)
                                        lim = beta * abs(pi + pj) * wij_sph
                                        df_mag = clamp(df_mag, -lim, lim)
                                    end
                                    f_acc += df_mag * e
                                end
                            end
                        end
                        j += Int32(1)
                    end
                end
            end
        end
        Acceleration[i] = f_acc / m₀
    end
    return nothing
end

@inline function _cp_reg_force_over_d(xij::SVector{D, T}, d::T, inv_d::T,
                                      vi, vj, r0_inv::T, k_el::T, k_damp::T) where {D, T}
    xi = one(T) - d * r0_inv
    f_mag = k_el * (xi * xi)
    if k_damp > zero(T) && vi !== nothing && vj !== nothing
        vn = dot(vi - vj, xij) * inv_d
        if vn < zero(T)
            f_mag -= k_damp * xi * vn
        end
    end
    return f_mag * inv_d
end

# Solver additive delta kernel on top of standard symmetric SPH:
#   Acceleration[i] += (1 / m_0) ∑_j [clamp(w_ij ((λ_i - λ_j)·e_ij), -lim, lim) e_ij + F_ij^reg]
#   and (when ApplyDensity=true) fused K=1 pairwise-conservative continuity correction:
#   dρdtI[i]        += (ρ_i / V_i) ∑_{j active fluid} w_ij (μ_i - μ_j)
# Free-surface fluid edges (!active[i] || !active[j]) carry zero flux (Neumann), while solid walls
# carry λ_wall = 0 (Dirichlet) for momentum and zero flux (Neumann) for continuity.
# Variational adjoint stress on fluid and wall particles. Consistent SalihBC uses the
# tangential part of the fluid-wall velocity differences and a trace-free
# strain. Its force kernel applies the same tangent projection to the pair
# traction. The adjoint identity holds for the extended velocity field at
# fixed geometry, and the pair forces are antisymmetric.
function _cp_visc_tau_kernel!(tau_out, vel_grad_out, free_surface_mask, Position, Density, InvDensity, Velocity, ParticleType,
                              CellStart, WallCellStart, CellID, boundary_data, gridarg, cell_overflow, SimKernel,
                              m₀::T, nu0::T, fs_thresh::T, r_g_inv::T, n_total::Int32, step, periodicity,
                              ::Val{Partitioned}, ::Val{SphClip}, ::Val{FastMath},
                              ::Val{ConsistentWall}, ::Val{UseVisc} = Val(true),
                              ::Val{UseVelFilter} = Val(false), pmass = nothing) where {T, Partitioned, SphClip, FastMath, ConsistentWall, UseVisc, UseVelFilter}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_total && return nothing
    D = length(eltype(Position))
    L = D * D
    @inbounds pti = Int32(ParticleType[i])
    if pti == Int32(Frozen)
        @inbounds begin
            UseVisc && (tau_out[i] = zero(SMatrix{D, D, T, L}))
            UseVelFilter && i <= Int32(length(vel_grad_out)) && (vel_grad_out[i] = zero(SMatrix{D, D, T, L}))
        end
        return nothing
    end
    is_fluid_i = pti == Int32(Fluid)
    if is_fluid_i && free_surface_mask !== nothing && (@inbounds free_surface_mask[i] != UInt8(0))
        @inbounds begin
            UseVisc && (tau_out[i] = zero(SMatrix{D, D, T, L}))
            UseVelFilter && (vel_grad_out[i] = zero(SMatrix{D, D, T, L}))
        end
        return nothing
    end
    # Deep inactive wall layers (> H from any fluid) never interact with fluid pairs;
    # skip their neighbor traversal immediately for exact bit-for-bit output at lower cost.
    if !is_fluid_i && boundary_data !== nothing
        @inbounds begin
            slots = boundary_data.slots
            slot_i = slots === nothing ? i : slots[i]
            if slot_i != Int32(0) && !boundary_data.active[slot_i]
                UseVisc && (tau_out[i] = zero(SMatrix{D, D, T, L}))
                return nothing
            end
        end
    end
    grid = load_grid(gridarg)
    TP = eltype(eltype(Position))
    (; h⁻¹, H, H⁻¹, H²) = SimKernel
    R = _cp_stencil_reach(grid, periodicity)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    use_clip = SphClip && periodicity === nothing && grid isa CellGrid
    s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
    s_clip = use_clip ? cell_size(grid, H) : zero(T)
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    need_w = is_fluid_i && (fs_thresh > zero(T))
    n_img = _cp_periodic_shift_count(periodicity)
    @inbounds begin
        xi = Position[i]
        mi = is_fluid_i ? _cp_mass(pmass, i, m₀) : m₀
        Vi = mi * _cp_inv_rho(InvDensity, Density, i, T)
        vi = is_fluid_i ? Velocity[i] : _cp_wall_visc_vel(boundary_data, Velocity, i)
        Bi = zero(SMatrix{D, D, T, L})
        Jv = zero(SMatrix{D, D, T, L})
        # Compactly weighted unprojected velocity gradient (radius r_g = min(H, 2.85*dx))
        # for the 4th-order high-pass filter so thin shear layers and separation bubbles
        # (lambda ~ 0.25m) are resolved accurately even when H >> 3*dx.
        Bi_c = UseVelFilter ? zero(SMatrix{D, D, T, L}) : nothing
        Jv_c = UseVelFilter ? zero(SMatrix{D, D, T, L}) : nothing
        w_sum = need_w ? (Vi * Wᵢⱼ(SimKernel, zero(T))) : zero(T)
        min_d2_fs = H²
        WallStart = (Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
        for img in Int32(1):n_img
            active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
            active_img || continue
            xq = xi + shift
            c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
            relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? _rel_finite(relᵢ) : false
            for dz in dz_lo:dz_hi
                δ_dz = δ_ov; r_z² = zero(T); ok_dz = rel_ok
                if use_clip && D == 3
                    δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                    r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                    ok_dz && r_z² > H² && continue
                end
                zoff = dz * ny
                for dy in -R:R
                    rowoff = (dy + zoff) * nx
                    dx_lo = Int32(0); dx_hi = Int32(-1)
                    if use_clip
                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    end
                    j = jlo
                    while j <= jhi
                        if j != i && (Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                            xij = SVector{D, T}(xq - Position[j])
                        r2 = dot(xij, xij)
                        if r2 <= H² && r2 > zero(T)
                            is_fluid_j = Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                            if is_fluid_i && is_fluid_j && free_surface_mask !== nothing && free_surface_mask[j] != UInt8(0)
                                min_d2_fs = min(min_d2_fs, r2)
                            end
                            inv_d = _cp_inv_d(r2, Val(FastMath))
                            d = r2 * inv_d
                            q = d * h⁻¹
                            mj = is_fluid_j ? _cp_mass(pmass, j, m₀) : m₀
                            Vj = mj * _cp_inv_rho(InvDensity, Density, j, T)
                            if need_w && has_radial_gradient(SimKernel)
                                wj, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                g = rf * xij
                                w_sum += Vj * wj
                            elseif has_radial_gradient(SimKernel)
                                g = radial_gradient_factor(SimKernel, q, d) * xij
                            else
                                g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                if need_w
                                    w_sum += Vj * Wᵢⱼ(SimKernel, q)
                                end
                            end
                            vj = is_fluid_j ? Velocity[j] : _cp_wall_visc_vel(boundary_data, Velocity, j)
                            dv_full = vj - vi
                            if UseVelFilter && is_fluid_i
                                u_g = d * r_g_inv
                                if u_g < one(T)
                                    w_g = one(T) - u_g
                                    gc = (w_g * w_g) * g
                                    Bi_c += -Vj * (xij * gc')
                                    Jv_c += Vj * (dv_full * gc')
                                end
                            end
                            if UseVisc
                                Bi += -Vj * (xij * g')
                                dv = (ConsistentWall && is_fluid_i != is_fluid_j) ?
                                    _cp_wall_tang_dv(boundary_data, dv_full, is_fluid_i ? j : i, is_fluid_i ? i : j) : dv_full
                                Jv += Vj * (dv * g')
                            end
                        end
                    end
                    j += Int32(1)
                end
                if WallStart !== nothing
                    wlo, whi = use_clip ? clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi) : _cp_row_range(periodicity, grid, WallStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    widx = wlo
                    while widx <= whi
                        if widx != i
                            xij = SVector{D, T}(xq - Position[widx])
                            r2 = dot(xij, xij)
                            if r2 <= H² && r2 > zero(T)
                                inv_d = _cp_inv_d(r2, Val(FastMath))
                                d = r2 * inv_d
                                q = d * h⁻¹
                                Vw = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                                if need_w && has_radial_gradient(SimKernel)
                                    ww, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                    g = rf * xij
                                    w_sum += Vw * ww
                                elseif has_radial_gradient(SimKernel)
                                    g = radial_gradient_factor(SimKernel, q, d) * xij
                                else
                                    g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                    if need_w
                                        w_sum += Vw * Wᵢⱼ(SimKernel, q)
                                    end
                                end
                                vw = _cp_wall_visc_vel(boundary_data, Velocity, widx)
                                dv_full = vw - vi
                                if UseVelFilter && is_fluid_i
                                    u_g = d * r_g_inv
                                    if u_g < one(T)
                                        w_g = one(T) - u_g
                                        gc = (w_g * w_g) * g
                                        Bi_c += -Vw * (xij * gc')
                                        Jv_c += Vw * (dv_full * gc')
                                    end
                                end
                                if UseVisc
                                    Bi += -Vw * (xij * g')
                                    dv = (ConsistentWall && is_fluid_i) ?
                                        _cp_wall_tang_dv(boundary_data, dv_full, widx, i) : dv_full
                                    Jv += Vw * (dv * g')
                                end
                            end
                        end
                        widx += Int32(1)
                    end
                end
            end
        end
        end
        si = one(T)
        if is_fluid_i
            s_fs = free_surface_mask === nothing ? one(T) : _cp_fs_ramp(min_d2_fs, H, H²)
            if s_fs <= zero(T)
                si = zero(T)
            elseif fs_thresh > zero(T)
                if w_sum > fs_thresh
                    t = clamp((w_sum - fs_thresh) / T(0.10), zero(T), one(T))
                    si = s_fs * t * t * (T(3) - T(2) * t)
                else
                    si = zero(T)
                end
            else
                si = s_fs
            end
        end
        # Velocity-filter-only passes skip the full-support B/J moments; a singular
        # compact moment then leaves the filter on its plain velocity differences.
        okB, Binv = (UseVisc && si > zero(T)) ? _safe_B_inv(Bi) : (false, zero(SMatrix{D, D, T, L}))
        if UseVisc
            tau_out[i] = okB ? _cp_var_tau(Jv, Binv, si * Density[i] * nu0, Val(ConsistentWall)) :
                zero(SMatrix{D, D, T, L})
        end
        if UseVelFilter && is_fluid_i
            if si > zero(T)
                okBc, Binv_c = _safe_B_inv_scaled(Bi_c)
                vel_grad_out[i] = okBc ? (Jv_c * Binv_c) : (okB ? (Jv * Binv) : zero(SMatrix{D, D, T, L}))
            else
                vel_grad_out[i] = zero(SMatrix{D, D, T, L})
            end
        end
    end
    return nothing
end

# When UseReg=true, the strictly-central short-range regularizer F_ij^reg (r_ij < r_0) acts on all
# fluid-fluid and fluid-wall pairs (including free-surface particles) while conserving exact momentum.
function _cp_solver_apply_delta_kernel!(Acceleration, dρdtI, lam, mu, tau, vel_grad, active,
                                        Position, Density, InvDensity, Velocity, Pressure, ParticleType,
                                        CellStart, WallCellStart, CellID, boundary_data, gridarg, cell_overflow, SimKernel,
                                        m₀::T, c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, beta::T, p_shift_lim::T, p_shift_pot::T,
                                        r0_sq::T, r0_inv::T, k_el::T, k_damp::T, alpha_v::T, nu0::T, nu_hp::T, r_hp_inv::T,
                                        n_active::Int32, step, periodicity, ::Val{Partitioned}, ::Val{ApplyDensity},
                                        ::Val{SphClip}, ::Val{FastMath}, ::Val{UseReg}, ::Val{EdgeWeight},
                                        ::Val{UsePot}, ::Val{UseVisc}, ::Val{ConsistentWall},
                                        ::Val{UseVelFilter} = Val(false), pmass = nothing, p_bulk = nothing) where {T, Partitioned, ApplyDensity, SphClip, FastMath, UseReg, EdgeWeight, UsePot, UseVisc, ConsistentWall, UseVelFilter}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if (!Partitioned && Int32(ParticleType[i]) != Int32(Fluid))
        return nothing
    end
    @inbounds act_i = active[i] != UInt8(0)
    if !UseReg && !act_i && p_bulk === nothing
        return nothing
    end
    grid = load_grid(gridarg)
    D = length(eltype(Position))
    TP = eltype(eltype(Position))
    (; h⁻¹, H, H⁻¹, H², η²) = SimKernel
    R = _cp_stencil_reach(grid, periodicity)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    use_clip = SphClip && periodicity === nothing && grid isa CellGrid
    s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
    s_clip = use_clip ? cell_size(grid, H) : zero(T)
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    n_img = _cp_periodic_shift_count(periodicity)
    @inbounds begin
        xi = Position[i]
        ρi = (ApplyDensity || UseVisc || UseVelFilter) ? Density[i] : zero(T)
        mi = _cp_mass(pmass, i, m₀)
        Vi = mi * _cp_inv_rho(InvDensity, Density, i, T)
        Vi_m0 = Vi * m₀
        pi = (act_i && isfinite(beta)) ? _cp_pressure(Pressure, Density, i, c₀, ρ₀, ρ₀⁻¹, p_bg) : zero(T)
        vi = ((UseReg || UseVisc || UseVelFilter) && Velocity !== nothing) ? Velocity[i] : zero(SVector{D, T})
        li = act_i ? lam[i] : zero(SVector{D, T})
        mui = (ApplyDensity && act_i) ? mu[i] : zero(T)
        tau_i = (UseVisc && act_i) ? tau[i] : zero(eltype(tau))
        G_i = (UseVelFilter && act_i) ? vel_grad[i] : zero(eltype(vel_grad))
        qb_i = p_bulk === nothing ? zero(T) : p_bulk[i]
        df_acc = zero(SVector{D, T})
        dQ_acc = zero(T)
        WallStart = (Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
        for img in Int32(1):n_img
            active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
            active_img || continue
            xq = xi + shift
            c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
            relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? _rel_finite(relᵢ) : false
            for dz in dz_lo:dz_hi
                δ_dz = δ_ov
                r_z² = zero(T)
                ok_dz = rel_ok
                if use_clip && D == 3
                    δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                    r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                    if ok_dz && r_z² > H²
                        continue
                    end
                end
                zoff = dz * ny
                for dy in -R:R
                    rowoff = (dy + zoff) * nx
                    dx_lo = Int32(0); dx_hi = Int32(-1)
                    if use_clip
                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    end
                    j = jlo
                    while j <= jhi
                        if j != i && (Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                            is_fluid_j = Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                            act_j = is_fluid_j && active[j] != UInt8(0)
                            do_cp = act_i && (!is_fluid_j || act_j)
                            if do_cp || UseReg || p_bulk !== nothing
                                xij = SVector{D, T}(xq - Position[j])
                            r2 = dot(xij, xij)
                            if r2 > zero(T) && (((do_cp || p_bulk !== nothing) && r2 <= H²) || (UseReg && r2 < r0_sq))
                                inv_d = _cp_inv_d(r2, Val(FastMath))
                                d = r2 * inv_d
                                df_over_d = zero(T)
                                if do_cp && r2 <= H²
                                    q = d * h⁻¹
                                    mj = is_fluid_j ? _cp_mass(pmass, j, m₀) : m₀
                                    ViVj = Vi * (mj * _cp_inv_rho(InvDensity, Density, j, T))
                                    cij = _cp_gl_c(SimKernel, q, xij, d, inv_d, ViVj, Val(EdgeWeight))
                                    lj = is_fluid_j ? lam[j] : zero(SVector{D, T})
                                    df_over_d = cij * dot(li - lj, xij)
                                    if isfinite(beta)
                                        pj = _cp_pressure(Pressure, Density, j, c₀, ρ₀, ρ₀⁻¹, p_bg)
                                        cij_lim = EdgeWeight === :kernel ? cij : _cp_radial_c(SimKernel, q, xij, d, inv_d, ViVj)
                                        p_pair = is_fluid_j ? (pi + pj) : _cp_wall_pressure_sum(boundary_data, pi, pj)
                                        df_over_d = _cp_clamp_pair_force(df_over_d, p_pair, beta, p_shift_lim, cij_lim * d)
                                    end
                                    if UsePot
                                        cij_pot = EdgeWeight === :kernel ? cij : _cp_radial_c(SimKernel, q, xij, d, inv_d, ViVj)
                                        df_over_d += (T(2) * p_shift_pot) * (cij_pot * d)
                                    end
                                    if ApplyDensity && act_j
                                        dQ_acc += (cij * r2) * (mui - mu[j])
                                    end
                                    u_hp = UseVelFilter ? (d * r_hp_inv) : one(T)
                                    if UseVisc || (UseVelFilter && is_fluid_j && u_hp < one(T))
                                        g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xij) : ∇Wᵢⱼ(SimKernel, q, xij, d)
                                        m_base = (T(4) * mi * mj * dot(xij, g)) / ((r2 + η²) * (ρi + Density[j]))
                                        if UseVisc
                                            f_stress = ViVj * ((tau_i + tau[j]) * g)
                                            # Apply the same tangent projector as in the
                                            # strain assembly to keep the discrete adjoint.
                                            if ConsistentWall && !is_fluid_j
                                                f_stress = _cp_wall_tang_dv(boundary_data, f_stress, j, i)
                                            end
                                            vj_v = is_fluid_j ? Velocity[j] : _cp_wall_visc_vel(boundary_data, Velocity, j)
                                            dv_mor = is_fluid_j ? (vi - vj_v) : _cp_wall_tang_dv(boundary_data, vi - vj_v, j, i)
                                            df_acc += alpha_v * (f_stress - (m_base * nu0) * dv_mor)
                                        end
                                        if UseVelFilter && is_fluid_j && u_hp < one(T)
                                            w_hp = one(T) - u_hp
                                            eij = (vi - Velocity[j]) - T(0.5) * ((G_i + vel_grad[j]) * xij)
                                            df_acc += (m_base * nu_hp * (w_hp * w_hp)) * eij
                                        end
                                    end
                                end
                                if p_bulk !== nothing && r2 <= H²
                                    Vj_b = (is_fluid_j ? _cp_mass(pmass, j, m₀) : m₀) * _cp_inv_rho(InvDensity, Density, j, T)
                                    qb_j = is_fluid_j ? p_bulk[j] : qb_i
                                    df_acc -= (Vi * Vj_b * (qb_i + qb_j)) * _cp_kernel_gradient(SimKernel, d * h⁻¹, xij, d)
                                end
                                if UseReg && r2 < r0_sq
                                    vj = Velocity !== nothing ? Velocity[j] : nothing
                                    df_over_d += _cp_reg_force_over_d(xij, d, inv_d, vi, vj, r0_inv, k_el, k_damp)
                                end
                                df_acc += df_over_d * xij
                            end
                        end
                    end
                    j += Int32(1)
                end
                if WallStart !== nothing
                    wlo, whi = use_clip ? clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi) : _cp_row_range(periodicity, grid, WallStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    widx = wlo
                    while widx <= whi
                        xij = SVector{D, T}(xq - Position[widx])
                        r2 = dot(xij, xij)
                        if r2 > zero(T) && (((act_i || p_bulk !== nothing) && r2 <= H²) || (UseReg && r2 < r0_sq))
                            inv_d = _cp_inv_d(r2, Val(FastMath))
                            d = r2 * inv_d
                            df_over_d = zero(T)
                            if act_i && r2 <= H²
                                q = d * h⁻¹
                                ViVw = Vi_m0 * _cp_inv_rho(InvDensity, Density, widx, T)
                                cij = _cp_gl_c(SimKernel, q, xij, d, inv_d, ViVw, Val(EdgeWeight))
                                df_over_d = cij * dot(li, xij)
                                if isfinite(beta)
                                    pw = _cp_pressure(Pressure, Density, widx, c₀, ρ₀, ρ₀⁻¹, p_bg)
                                    cij_lim = EdgeWeight === :kernel ? cij : _cp_radial_c(SimKernel, q, xij, d, inv_d, ViVw)
                                    p_pair = _cp_wall_pressure_sum(boundary_data, pi, pw)
                                    df_over_d = _cp_clamp_pair_force(df_over_d, p_pair, beta, p_shift_lim, cij_lim * d)
                                end
                                if UsePot
                                    cij_pot = EdgeWeight === :kernel ? cij : _cp_radial_c(SimKernel, q, xij, d, inv_d, ViVw)
                                    df_over_d += (T(2) * p_shift_pot) * (cij_pot * d)
                                end
                                if UseVisc
                                    g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xij) : ∇Wᵢⱼ(SimKernel, q, xij, d)
                                    f_stress = ViVw * ((tau_i + tau[widx]) * g)
                                    if ConsistentWall
                                        f_stress = _cp_wall_tang_dv(boundary_data, f_stress, widx, i)
                                    end
                                    vw_v = _cp_wall_visc_vel(boundary_data, Velocity, widx)
                                    dv_mor = _cp_wall_tang_dv(boundary_data, vi - vw_v, widx, i)
                                    mor_fac = (T(4) * mi * m₀ * nu0 * dot(xij, g)) / ((r2 + η²) * (ρi + Density[widx]))
                                    df_acc += alpha_v * (f_stress - mor_fac * dv_mor)
                                end
                            end
                            if p_bulk !== nothing && r2 <= H²
                                Vw_b = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                                df_acc -= (Vi * Vw_b * (T(2) * qb_i)) * _cp_kernel_gradient(SimKernel, d * h⁻¹, xij, d)
                            end
                            if UseReg && r2 < r0_sq
                                vw = Velocity !== nothing ? Velocity[widx] : nothing
                                df_over_d += _cp_reg_force_over_d(xij, d, inv_d, vi, vw, r0_inv, k_el, k_damp)
                            end
                            df_acc += df_over_d * xij
                        end
                        widx += Int32(1)
                    end
                end
            end
        end
        end
        Acceleration[i] += df_acc / mi
        if ApplyDensity && act_i
            dρdtI[i] += (ρi / Vi) * dQ_acc
        end
    end
    return nothing
end

# Pure-gather opposite reaction onto Floating particles so fluid + floating linear AND angular
# momentum are conserved to machine precision (even with custom floating interaction_mass).
function _cp_solver_floating_reaction_kernel!(Acceleration, lam, tau, active,
                                              Position, Density, InvDensity, Velocity, Pressure, ParticleType,
                                              GroupMarker, floating_indices, floating_masses,
                                              CellStart, CellID, boundary_data, gridarg, cell_overflow, SimKernel,
                                              m₀::T, c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, beta::T, p_shift_lim::T, p_shift_pot::T,
                                              r0_sq::T, r0_inv::T, k_el::T, k_damp::T, alpha_v::T, nu0::T,
                                              n_floating::Int32, step, periodicity, ::Val{Partitioned},
                                              ::Val{SphClip}, ::Val{FastMath}, ::Val{UseReg}, ::Val{EdgeWeight},
                                              ::Val{UsePot}, ::Val{UseVisc}, ::Val{ConsistentWall},
                                              pmass = nothing, p_bulk = nothing) where {T, Partitioned, SphClip, FastMath, UseReg, EdgeWeight, UsePot, UseVisc, ConsistentWall}
    _cp_step_active(step) || return nothing
    k = thread_index()
    k > n_floating && return nothing
    @inbounds w = floating_indices[k]
    @inbounds if Int32(ParticleType[w]) == Int32(Frozen)
        return nothing
    end
    grid = load_grid(gridarg)
    D = length(eltype(Position))
    TP = eltype(eltype(Position))
    (; h⁻¹, H, H⁻¹, H², η²) = SimKernel
    R = _cp_stencil_reach(grid, periodicity)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    use_clip = SphClip && periodicity === nothing && grid isa CellGrid
    s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
    s_clip = use_clip ? cell_size(grid, H) : zero(T)
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    n_img = _cp_periodic_shift_count(periodicity)
    @inbounds begin
        xw = Position[w]
        ρw = UseVisc ? Density[w] : zero(T)
        Vw_m0 = (m₀ * _cp_inv_rho(InvDensity, Density, w, T)) * m₀
        pw = isfinite(beta) ? _cp_pressure(Pressure, Density, w, c₀, ρ₀, ρ₀⁻¹, p_bg) : zero(T)
        vw = (UseReg && Velocity !== nothing) ? Velocity[w] : nothing
        vw_v = (UseVisc && Velocity !== nothing) ? _cp_wall_visc_vel(boundary_data, Velocity, w) : zero(SVector{D, T})
        tau_w = UseVisc ? tau[w] : zero(eltype(tau))
        df_w = zero(SVector{D, T})
        for img in Int32(1):n_img
            active_img, shift = _cp_periodic_shift(xw, TP(H), periodicity, img)
            active_img || continue
            xqw = xw + shift
            c = _cp_stencil_cell(CellID, w, img, grid, xqw, inv_s)
            relw, lzw = use_clip ? _cp_pair_rel_and_lz(xqw, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? _rel_finite(relw) : false
            for dz in dz_lo:dz_hi
                δ_dz = δ_ov
                r_z² = zero(T)
                ok_dz = rel_ok
                if use_clip && D == 3
                    δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzw + dz, T, Val(false))
                    r_z², ok_dz = sph_clip_dz_r2(relw, rel_ok, s_clip, H, δ_dz, dz)
                    if ok_dz && r_z² > H²
                        continue
                    end
                end
                zoff = dz * ny
                for dy in -R:R
                    rowoff = (dy + zoff) * nx
                    if use_clip
                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relw, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xqw, dy, dz, cell_overflow, H)
                    end
                    j = jlo
                    while j <= jhi
                        if j != w && (Partitioned || Int32(ParticleType[j]) == Int32(Fluid))
                            act_j = active[j] != UInt8(0)
                            if act_j || UseReg || p_bulk !== nothing
                                # Exact opposite of fluid j's fluid-wall term: x_jw = x_j - x_w
                                xjw = SVector{D, T}(Position[j] - xqw)
                            r2 = dot(xjw, xjw)
                            if r2 > zero(T) && (((act_j || p_bulk !== nothing) && r2 <= H²) || (UseReg && r2 < r0_sq))
                                inv_d = _cp_inv_d(r2, Val(FastMath))
                                d = r2 * inv_d
                                df_over_d = zero(T)
                                if act_j && r2 <= H²
                                    q = d * h⁻¹
                                    mj = _cp_mass(pmass, j, m₀)
                                    VwVj = (m₀ * _cp_inv_rho(InvDensity, Density, w, T)) * (mj * _cp_inv_rho(InvDensity, Density, j, T))
                                    cij = _cp_gl_c(SimKernel, q, xjw, d, inv_d, VwVj, Val(EdgeWeight))
                                    df_over_d = cij * dot(lam[j], xjw)
                                    if isfinite(beta)
                                        pj = _cp_pressure(Pressure, Density, j, c₀, ρ₀, ρ₀⁻¹, p_bg)
                                        cij_lim = EdgeWeight === :kernel ? cij : _cp_radial_c(SimKernel, q, xjw, d, inv_d, VwVj)
                                        p_pair = _cp_wall_pressure_sum(boundary_data, pj, pw)
                                        df_over_d = _cp_clamp_pair_force(df_over_d, p_pair, beta, p_shift_lim, cij_lim * d)
                                    end
                                    if UsePot
                                        cij_pot = EdgeWeight === :kernel ? cij : _cp_radial_c(SimKernel, q, xjw, d, inv_d, VwVj)
                                        df_over_d += (T(2) * p_shift_pot) * (cij_pot * d)
                                    end
                                    if UseVisc
                                        g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xjw) : ∇Wᵢⱼ(SimKernel, q, xjw, d)
                                        f_stress = VwVj * ((tau[j] + tau_w) * g)
                                        if ConsistentWall
                                            f_stress = _cp_wall_tang_dv(boundary_data, f_stress, w, j)
                                        end
                                        dv_mor = _cp_wall_tang_dv(boundary_data, Velocity[j] - vw_v, w, j)
                                        mor_fac = (T(4) * mj * m₀ * nu0 * dot(xjw, g)) / ((r2 + η²) * (Density[j] + ρw))
                                        df_w -= alpha_v * (f_stress - mor_fac * dv_mor)
                                    end
                                end
                                if p_bulk !== nothing && r2 <= H²
                                    mj_b = _cp_mass(pmass, j, m₀)
                                    VwVj_b = (m₀ * _cp_inv_rho(InvDensity, Density, w, T)) * (mj_b * _cp_inv_rho(InvDensity, Density, j, T))
                                    df_w += (T(2) * p_bulk[j] * VwVj_b) * _cp_kernel_gradient(SimKernel, d * h⁻¹, xjw, d)
                                end
                                if UseReg && r2 < r0_sq
                                    vj = Velocity !== nothing ? Velocity[j] : nothing
                                    df_over_d += _cp_reg_force_over_d(xjw, d, inv_d, vj, vw, r0_inv, k_el, k_damp)
                                end
                                df_w -= df_over_d * xjw
                            end
                            end
                        end
                    j += Int32(1)
                end
            end
        end
        end
        mw = floating_masses === nothing ? m₀ : floating_masses[GroupMarker[w]]
        Acceleration[w] += df_w / mw
    end
    return nothing
end

@inline _cp_is_dense_cellgrid(::CellGrid) = true
@inline _cp_is_dense_cellgrid(::CuVector{<:CellGrid}) = true
@inline _cp_is_dense_cellgrid(::Any) = false

@inline function _cp_ew_val(ew::Symbol)
    ew === :kernel   && return Val(:kernel)
    ew === :flat1    && return Val(:flat1)
    ew === :flat2    && return Val(:flat2)
    ew === :linear1  && return Val(:linear1)
    ew === :linear2  && return Val(:linear2)
    ew === :linear25 && return Val(:linear25)
    return Val(:kernel)
end

@inline function _cp_shift_val(p_shift::T, mode::Symbol) where {T}
    p_shift <= zero(T) && return Val(:none)
    mode === :wall_tangential   && return Val(:wall_tangential)
    mode === :isobar_tangential && return Val(:isobar_tangential)
    mode === :zero_work         && return Val(:zero_work)
    mode === :isotropic         && return Val(:isotropic)
    mode === :kernel_potential  && return Val(:kernel_potential)
    return Val(:none)
end

function _run_force_pcg!(ws::ConservativePressureWorkspace{D, T, S}, Position, Density, InvDensity, Velocity, Pressure,
                         ParticleType, CellStart, WallCellStart, boundary_data, grid, cell_overflow, SimKernel,
                         m₀::T, c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, fs_thresh::T, bulk_visc::T, p_shift::T, shift_damp::T,
                         iterations::Int, mu_iterations::Int, tol_sq::Float64,
                         n_active::Int32, free_surface_mask, step,
                         part_val::Val{Partitioned}, check_types::Val{CheckTypes},
                         apply_density::Val{ApplyDensity},
                         use_bulk::Val{UseBulk}, neumann_fs::Val{NeumannFS}, warm_start::Val{WarmStart},
                         sph_clip::Val{SphClip}, ew_val::Val{EdgeWeight}, shift_val::Val{ShiftMode};
                         fastmath::Bool = false,
                         coarse_grid::Bool = false,
                         mixed_precision::Bool = false, consistent_wall::Val = Val(false),
                         periodicity = nothing, CellID = nothing, pmass = nothing) where {D, T, S, Partitioned, CheckTypes, ApplyDensity, UseBulk, NeumannFS, WarmStart, SphClip, EdgeWeight, ShiftMode}
    blocks = cld(Int(n_active), _CP_THREADS)
    vec_blocks = cld(Int(n_active), _CP_VEC_THREADS)
    n_total = Int32(length(Position))
    pack_blocks = cld(Int(n_total), _CP_VEC_THREADS)
    has_directions = Val(CheckTypes && _cp_wall_directions(boundary_data, consistent_wall) !== nothing)
    fm_val = Val(fastmath)
    use_tol = Val(tol_sq > 0.0)
    use_coarse = coarse_grid && periodicity === nothing && _cp_is_dense_cellgrid(grid) && iterations > 0
    coarse_val = Val(use_coarse)
    cws = use_coarse ? _ensure_coarse_workspace!(ws, grid) : nothing
    r_c_arg = cws === nothing ? nothing : cws.r_c
    dmat_c_arg = cws === nothing ? nothing : cws.dmat_c
    off_c_arg = cws === nothing ? nothing : cws.off_c
    cdims_arg = cws === nothing ? nothing : cws.dims
    shifts_arg = cws === nothing ? nothing : cws.shifts
    eff_mu_iters = ApplyDensity ? (mu_iterations < 0 ? iterations : min(mu_iterations, iterations)) : 0
    if use_coarse
        nc = cws.n_coarse
        cblocks = cld(Int(nc), _CP_VEC_THREADS)
        @cuda threads=_CP_VEC_THREADS blocks=cblocks _cp_coarse_zero_kernel!(
            cws.r_c, cws.lam_c, cws.dmat_c, cws.off_c, cws.scalars_c, nc, step, Val(D), Val(T), Val(S))
    end
    if UseBulk && isempty(ws.binv)
        L = D * D
        ws.binv = CUDA.zeros(SMatrix{D, D, T, L}, length(ws.lambda))
    end
    if fastmath
        @cuda threads=_CP_THREADS blocks=blocks fastmath=true _cp_rhs_mask_kernel!(
            ws.lambda, ws.r, ws.mu, ws.r_mu, ws.p_bulk, ws.binv,
            ws.active, ws.scalars, free_surface_mask,
            Position, Density, InvDensity, Velocity, Pressure, ParticleType,
            CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
            m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, fs_thresh, bulk_visc, p_shift, shift_damp, n_active, step, periodicity,
            part_val, check_types, apply_density, use_bulk, warm_start, has_directions, consistent_wall, sph_clip, fm_val, shift_val, pmass)
        @cuda threads=_CP_THREADS blocks=blocks fastmath=true _cp_diag_init_kernel!(
            ws.lambda, ws.r, ws.p, ws.dmat,
            ws.mu, ws.r_mu, ws.p_mu, ws.d_mu,
            ws.p_bulk, ws.binv, ws.active, ws.scalars,
            r_c_arg, dmat_c_arg, off_c_arg, cdims_arg, shifts_arg,
            Position, Density, InvDensity, ParticleType, CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
            m₀, n_active, step, periodicity, part_val, check_types, neumann_fs, apply_density, use_bulk, warm_start, sph_clip, fm_val, use_tol, coarse_val, ew_val, pmass, Val(true))
    else
        @cuda threads=_CP_THREADS blocks=blocks _cp_rhs_mask_kernel!(
            ws.lambda, ws.r, ws.mu, ws.r_mu, ws.p_bulk, ws.binv,
            ws.active, ws.scalars, free_surface_mask,
            Position, Density, InvDensity, Velocity, Pressure, ParticleType,
            CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
            m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, fs_thresh, bulk_visc, p_shift, shift_damp, n_active, step, periodicity,
            part_val, check_types, apply_density, use_bulk, warm_start, has_directions, consistent_wall, sph_clip, fm_val, shift_val, pmass)
        @cuda threads=_CP_THREADS blocks=blocks _cp_diag_init_kernel!(
            ws.lambda, ws.r, ws.p, ws.dmat,
            ws.mu, ws.r_mu, ws.p_mu, ws.d_mu,
            ws.p_bulk, ws.binv, ws.active, ws.scalars,
            r_c_arg, dmat_c_arg, off_c_arg, cdims_arg, shifts_arg,
            Position, Density, InvDensity, ParticleType, CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
            m₀, n_active, step, periodicity, part_val, check_types, neumann_fs, apply_density, use_bulk, warm_start, sph_clip, fm_val, use_tol, coarse_val, ew_val, pmass, Val(true))
    end

    # Optional 2-level cell-aggregate Galerkin coarse-grid warm-start (A_c = P^T A P, fused into diag_init!)
    if use_coarse
        nc = cws.n_coarse
        cblocks = cld(Int(nc), _CP_VEC_THREADS)
        @cuda threads=_CP_VEC_THREADS blocks=cblocks _cp_coarse_diag_inv_kernel!(
            cws.r_c, cws.z_c, cws.p_c, cws.dmat_c, cws.dinv_c, cws.scalars_c, nc, step, Val(D), Val(T), Val(S))
        coarse_iters = 12
        for ck in 1:coarse_iters
            ccur = Int32((ck - 1) & 1)
            cnxt = Int32(ck & 1)
            @cuda threads=_CP_VEC_THREADS blocks=cblocks fastmath=fastmath _cp_coarse_spmv_kernel!(
                cws.Ap_c, cws.p_c, cws.dmat_c, cws.off_c, cws.scalars_c, cws.dims, nc, ccur, cnxt, step, Val(T))
            @cuda threads=_CP_VEC_THREADS blocks=cblocks fastmath=fastmath _cp_coarse_update_kernel!(
                cws.lam_c, cws.r_c, cws.z_c, cws.p_c, cws.Ap_c, cws.dinv_c, cws.scalars_c, nc, ccur, cnxt, step, Val(T))
            if ck < coarse_iters
                @cuda threads=_CP_VEC_THREADS blocks=cblocks fastmath=fastmath _cp_coarse_p_update_kernel!(
                    cws.p_c, cws.z_c, cws.dinv_c, cws.scalars_c, nc, ccur, cnxt, step, Val(T))
            end
        end
        @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_coarse_prolong_kernel!(
            ws.lambda, ws.p, cws.lam_c, ws.active,
            Position, CellID, grid, SimKernel, cws.dims, cws.shifts, n_active, step)
        # Recompute fine residual r <- r - A (P lam_c) via 1 fine SpMV (cur=1, nxt=0 zeroes scalars[1] before refresh!)
        @cuda threads=_CP_THREADS blocks=blocks fastmath=fastmath _cp_spmv_kernel!(
            ws.Ap, ws.p, ws.dmat, ws.Ap_mu, ws.p_mu, ws.d_mu,
            ws.active, ws.scalars,
            Position, nothing, Density, InvDensity, ParticleType, CellStart, CellID, grid, cell_overflow, SimKernel,
            m₀, n_active, Int32(1), Int32(0), 0.0, step, periodicity, part_val, check_types, Val(false), sph_clip, fm_val, Val(false), ew_val, pmass)
        @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_coarse_refresh_r_kernel!(
            ws.r, ws.p, ws.Ap, ws.dmat, ws.active, ws.scalars, n_active, step)
    end

    # Optional Mixed-Precision Float32 defect-correction inner PCG for Float64 runs
    if mixed_precision && T === Float64 && ws.mixed !== nothing && iterations > 0
        mx = ws.mixed
        kern32 = SPHKernelInstance{D, Float32}(SimKernel.kernel; h = Float32(SimKernel.h), k = Float32(SimKernel.k))
        m₀_32 = Float32(m₀)
        @cuda threads=_CP_VEC_THREADS blocks=pack_blocks _cp_cast_to_f32_kernel!(
            mx.pos32, mx.inv_rho32, mx.lam32, mx.r32, mx.p32, mx.dmat32,
            mx.mu32, mx.r_mu32, mx.p_mu32, mx.d_mu32,
            Position, Density, InvDensity, ws.r, ws.p, ws.dmat,
            ws.r_mu, ws.p_mu, ws.d_mu,
            n_total, n_active, step, Val(D), Val(S), apply_density)
        for k in 1:iterations
            solve_mu_k = Val(ApplyDensity && k <= eff_mu_iters)
            cur = Int32((k - 1) & 1)
            nxt = Int32(k & 1)
            @cuda threads=_CP_THREADS blocks=blocks fastmath=true _cp_spmv_kernel!(
                mx.Ap32, mx.p32, mx.dmat32, mx.Ap_mu32, mx.p_mu32, mx.d_mu32,
                ws.active, ws.scalars,
                mx.pos32, Position, Density, mx.inv_rho32, ParticleType, CellStart, CellID, grid, cell_overflow, kern32,
                m₀_32, n_active, cur, nxt, tol_sq, step, periodicity, part_val, check_types, solve_mu_k, sph_clip, Val(true), use_tol, ew_val)
            @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=true _cp_update_kernel!(
                mx.lam32, mx.r32, mx.p32, mx.Ap32, mx.dmat32,
                mx.mu32, mx.r_mu32, mx.p_mu32, mx.Ap_mu32, mx.d_mu32,
                ws.active, ws.scalars, n_active, cur, nxt, tol_sq, step, Val(Float32), solve_mu_k, use_tol, Val(k == iterations))
            if k < iterations
                @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=true _cp_p_update_kernel!(
                    mx.p32, mx.Ap32, mx.p_mu32, mx.Ap_mu32, ws.active,
                    ws.scalars, n_active, cur, nxt, tol_sq, step, Val(Float32), solve_mu_k, use_tol)
            end
        end
        @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_accum_from_f32_kernel!(
            ws.lambda, mx.lam32, ws.mu, mx.mu32, ws.active, n_active, step, Val(D), apply_density)
        return ws.lambda
    end

    for k in 1:iterations
        solve_mu_k = Val(ApplyDensity && k <= eff_mu_iters)
        cur = Int32((k - 1) & 1)
        nxt = Int32(k & 1)
        if fastmath
            @cuda threads=_CP_THREADS blocks=blocks fastmath=true _cp_spmv_kernel!(
                ws.Ap, ws.p, ws.dmat, ws.Ap_mu, ws.p_mu, ws.d_mu,
                ws.active, ws.scalars,
                Position, nothing, Density, InvDensity, ParticleType, CellStart, CellID, grid, cell_overflow, SimKernel,
                m₀, n_active, cur, nxt, tol_sq, step, periodicity, part_val, check_types, solve_mu_k, sph_clip, fm_val, use_tol, ew_val, pmass)
            @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=true _cp_update_kernel!(
                ws.lambda, ws.r, ws.p, ws.Ap, ws.dmat,
                ws.mu, ws.r_mu, ws.p_mu, ws.Ap_mu, ws.d_mu,
                ws.active, ws.scalars, n_active, cur, nxt, tol_sq, step, Val(T), solve_mu_k, use_tol, Val(k == iterations))
            if k < iterations
                @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=true _cp_p_update_kernel!(
                    ws.p, ws.Ap, ws.p_mu, ws.Ap_mu, ws.active,
                    ws.scalars, n_active, cur, nxt, tol_sq, step, Val(T), solve_mu_k, use_tol)
            end
        else
            @cuda threads=_CP_THREADS blocks=blocks _cp_spmv_kernel!(
                ws.Ap, ws.p, ws.dmat, ws.Ap_mu, ws.p_mu, ws.d_mu,
                ws.active, ws.scalars,
                Position, nothing, Density, InvDensity, ParticleType, CellStart, CellID, grid, cell_overflow, SimKernel,
                m₀, n_active, cur, nxt, tol_sq, step, periodicity, part_val, check_types, solve_mu_k, sph_clip, fm_val, use_tol, ew_val, pmass)
            @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_update_kernel!(
                ws.lambda, ws.r, ws.p, ws.Ap, ws.dmat,
                ws.mu, ws.r_mu, ws.p_mu, ws.Ap_mu, ws.d_mu,
                ws.active, ws.scalars, n_active, cur, nxt, tol_sq, step, Val(T), solve_mu_k, use_tol, Val(k == iterations))
            if k < iterations
                @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_p_update_kernel!(
                    ws.p, ws.Ap, ws.p_mu, ws.Ap_mu, ws.active,
                    ws.scalars, n_active, cur, nxt, tol_sq, step, Val(T), solve_mu_k, use_tol)
            end
        end
    end
    return ws.lambda
end

"""
    solve_conservative_pressure_lambda!(ws, Position, Density, Pressure, CellStart, grid, SimKernel, m₀, cfg)

Compute the 1st-order strictly-central force projection multipliers `λ ∈ R^D`
in `ws` using `cfg.iterations` Block-PCG sweeps. Returns `ws.lambda`.
"""
function solve_conservative_pressure_lambda!(ws::ConservativePressureWorkspace{D, T}, Position, Density, Pressure,
                                             CellStart, grid, SimKernel, m₀, cfg::ConservativePressure;
                                             periodicity = nothing) where {D, T}
    n = Int32(length(Position))
    n == 0 && return ws.lambda
    eff_tol = cfg.tolerance < zero(cfg.tolerance) ? 0.0 : Float64(cfg.tolerance)
    tol_sq = eff_tol * eff_tol
    ew_val = _cp_ew_val(cfg.edge_weight)
    return _run_force_pcg!(ws, Position, Density, nothing, nothing, Pressure, nothing, CellStart, nothing, nothing, grid, nothing, SimKernel,
                           T(m₀), zero(T), one(T), one(T), zero(T), T(cfg.free_surface_threshold), zero(T), zero(T), zero(T),
                           cfg.iterations, cfg.mu_iterations, tol_sq, n, nothing, nothing,
                           Val(false), Val(false), Val(false), Val(false), Val(false), Val(false), Val(false), ew_val, Val(:none);
                           fastmath = false, coarse_grid = cfg.coarse_grid, mixed_precision = cfg.mixed_precision, periodicity)
end

"""
    launch_conservative_pressure_acceleration!(Acceleration, ws, Position, Density, Pressure,
                                               CellStart, grid, SimKernel, m₀, cfg)

Solve for the 1st-order force-projection multipliers `λ` and write the
strictly-central, 1st-order conservative pressure acceleration into `Acceleration`.
"""
function launch_conservative_pressure_acceleration!(Acceleration, ws::ConservativePressureWorkspace{D, T},
                                                    Position, Density, Pressure, CellStart, grid,
                                                    SimKernel, m₀, cfg::ConservativePressure;
                                                    periodicity = nothing) where {D, T}
    n = Int32(length(Position))
    n == 0 && return nothing
    lam = solve_conservative_pressure_lambda!(ws, Position, Density, Pressure, CellStart, grid, SimKernel, m₀, cfg; periodicity)
    blocks = cld(Int(n), _CP_THREADS)
    @cuda threads=_CP_THREADS blocks=blocks _cp_accel_kernel!(
        Acceleration, lam, ws.active, Position, Density, Pressure, CellStart, grid, SimKernel,
        T(m₀), T(cfg.max_correction_ratio), n, periodicity, _cp_ew_val(cfg.edge_weight))
    return nothing
end

# ---------------------------------------------------------------------------
# Unified Advection-Shifting Modes:
#   - :transport_velocity (Adami et al. 2013 constant-mass TVF)
#   - :conservative_ale   (skew-symmetric variable-mass conservative ALE-SPH)
# ---------------------------------------------------------------------------

function _cp_compute_shift_vel_kernel!(shift_vel, free_surface_mask, pmass,
                                       Position, Density, InvDensity, ParticleType,
                                       CellStart, WallCellStart, CellID, boundary_data, gridarg, cell_overflow, SimKernel,
                                       m₀::T, c₀::T, ρ₀::T, ρ₀⁻¹::T, dx::T, alpha_tv::T,
                                       n_active::Int32, step, periodicity, ::Val{Partitioned}, ::Val{SphClip},
                                       ::Val{FastMath}, ::Val{ConsistentWall}, ::Val{VarMass},
                                       Velocity = nothing, flow_coeff::T = zero(T)) where {T, Partitioned, SphClip, FastMath, ConsistentWall, VarMass}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    D = length(eltype(Position))
    @inbounds if (!Partitioned && Int32(ParticleType[i]) != Int32(Fluid))
        shift_vel[i] = zero(SVector{D, T})
        return nothing
    end
    @inbounds if free_surface_mask !== nothing && free_surface_mask[i] != UInt8(0)
        shift_vel[i] = zero(SVector{D, T})
        return nothing
    end
    grid = load_grid(gridarg)
    TP = eltype(eltype(Position))
    L = D * D
    (; h, h⁻¹, H, H⁻¹, H²) = SimKernel
    R = _cp_stencil_reach(grid, periodicity)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    use_clip = SphClip && periodicity === nothing && grid isa CellGrid
    s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
    s_clip = use_clip ? cell_size(grid, H) : zero(T)
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    wall_dirs = _cp_wall_directions(boundary_data, Val(ConsistentWall))
    wall_slots = _cp_boundary_slots(boundary_data)
    has_dirs = wall_dirs !== nothing
    need_flow_vel = (flow_coeff > zero(T)) && (Velocity !== nothing)
    n_img = _cp_periodic_shift_count(periodicity)
    @inbounds begin
        xi = Position[i]
        vi = need_flow_vel ? Velocity[i] : zero(SVector{D, T})
        V0 = m₀ * ρ₀⁻¹
        use_rep = dx > zero(T)
        inv_W_dx = use_rep ? inv(Wᵢⱼ(SimKernel, dx * h⁻¹)) : zero(T)
        grad_C = zero(SVector{D, T})
        wall_dir = zero(SVector{D, T})
        w_wall_sum = zero(T)
        Mw_acc = zero(SMatrix{D, D, T, L})
        u_rel_num = zero(T)
        u_rel_den = zero(T)
        has_wall = false
        min_d2_fs = H²
        WallStart = (Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
        for img in Int32(1):n_img
            active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
            active_img || continue
            xq = xi + shift
            c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
            relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? _rel_finite(relᵢ) : false
            for dz in dz_lo:dz_hi
                δ_dz = δ_ov
                r_z² = zero(T)
                ok_dz = rel_ok
                if use_clip && D == 3
                    δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                    r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                    ok_dz && r_z² > H² && continue
                end
                zoff = dz * ny
                for dy in -R:R
                    rowoff = (dy + zoff) * nx
                    dx_lo = Int32(0); dx_hi = Int32(-1)
                    if use_clip
                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    end
                    j = jlo
                    while j <= jhi
                        if j != i && (Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                            is_fluid_j = Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                            xij = SVector{D, T}(xq - Position[j])
                        r2 = dot(xij, xij)
                        if r2 > zero(T) && r2 <= H²
                            inv_d = _cp_inv_d(r2, Val(FastMath))
                            d = r2 * inv_d
                            q = d * h⁻¹
                            # Measure purely geometric spacing disorder with constant V0 = m₀/ρ₀
                            # so neither variable particle masses nor density/pressure gradients
                            # pump particles into high-pressure corners on a uniform lattice.
                            mj = (VarMass && is_fluid_j) ? pmass[j] : m₀
                            Vj = mj * _cp_inv_rho(InvDensity, Density, j, T)
                            if is_fluid_j
                                if free_surface_mask !== nothing && free_surface_mask[j] != UInt8(0)
                                    min_d2_fs = min(min_d2_fs, r2)
                                end
                                if (need_flow_vel || use_rep) && has_radial_gradient(SimKernel)
                                    w_f, rf_f = kernel_value_and_radial_factor(SimKernel, q, d)
                                    g = rf_f * xij
                                else
                                    g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xij) : ∇Wᵢⱼ(SimKernel, q, xij, d)
                                    w_f = (need_flow_vel || use_rep) ? Wᵢⱼ(SimKernel, q) : zero(T)
                                end
                                if need_flow_vel
                                    dv_f = vi - Velocity[j]
                                    vw_f = Vj * w_f
                                    u_rel_num += vw_f * dot(dv_f, dv_f)
                                    u_rel_den += vw_f
                                end
                                if use_rep
                                    wr_f = w_f * inv_W_dx
                                    wr_f2 = wr_f * wr_f
                                    grad_C += (V0 * (one(T) + T(0.2) * (wr_f2 * wr_f2))) * g
                                else
                                    grad_C += V0 * g
                                end
                            else
                                has_wall = true
                                w = Wᵢⱼ(SimKernel, q)
                                g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xij) : ∇Wᵢⱼ(SimKernel, q, xij, d)
                                if use_rep
                                    wr_w = w * inv_W_dx
                                    wr_w2 = wr_w * wr_w
                                    grad_C += (V0 * (one(T) + T(0.2) * (wr_w2 * wr_w2))) * g
                                else
                                    grad_C += V0 * g
                                end
                                Vj_w = Vj * w
                                if need_flow_vel
                                    dv_w = vi - Velocity[j]
                                    u_rel_num += Vj_w * dot(dv_w, dv_w)
                                    u_rel_den += Vj_w
                                end
                                if has_dirs
                                    slot_j = wall_slots === nothing ? j : wall_slots[j]
                                    if slot_j > Int32(0)
                                        nj = wall_dirs[slot_j]
                                        n2 = dot(nj, nj)
                                        if n2 > zero(T)
                                            inv_n2 = _cp_inv_d(n2, Val(FastMath))
                                            Mw_acc += (Vj_w * (inv_n2 * inv_n2)) * (nj * nj')
                                        end
                                    end
                                else
                                    wall_dir += Vj * g
                                    w_wall_sum += Vj_w
                                end
                            end
                        end
                    end
                    j += Int32(1)
                end
                if WallStart !== nothing
                    wlo, whi = use_clip ? clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi) : _cp_row_range(periodicity, grid, WallStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    widx = wlo
                    while widx <= whi
                        xij = SVector{D, T}(xq - Position[widx])
                        r2 = dot(xij, xij)
                        if r2 > zero(T) && r2 <= H²
                            has_wall = true
                            inv_d = _cp_inv_d(r2, Val(FastMath))
                            d = r2 * inv_d
                            q = d * h⁻¹
                            Vw = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                            w = Wᵢⱼ(SimKernel, q)
                            g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xij) : ∇Wᵢⱼ(SimKernel, q, xij, d)
                            if use_rep
                                wr_w = w * inv_W_dx
                                wr_w2 = wr_w * wr_w
                                grad_C += (V0 * (one(T) + T(0.2) * (wr_w2 * wr_w2))) * g
                            else
                                grad_C += V0 * g
                            end
                            Vw_w = Vw * w
                            if need_flow_vel
                                dv_w = vi - Velocity[widx]
                                u_rel_num += Vw_w * dot(dv_w, dv_w)
                                u_rel_den += Vw_w
                            end
                            if has_dirs
                                slot_w = wall_slots === nothing ? widx : wall_slots[widx]
                                if slot_w > Int32(0)
                                    nw = wall_dirs[slot_w]
                                    n2 = dot(nw, nw)
                                    if n2 > zero(T)
                                        inv_n2 = _cp_inv_d(n2, Val(FastMath))
                                        Mw_acc += (Vw_w * (inv_n2 * inv_n2)) * (nw * nw')
                                    end
                                end
                            else
                                wall_dir += Vw * g
                                w_wall_sum += Vw_w
                            end
                        end
                        widx += Int32(1)
                    end
                end
            end
        end
        end
        g_tan = grad_C
        if has_wall
            Mw = if has_dirs
                Mw_acc
            else
                wd2 = dot(wall_dir, wall_dir)
                if wd2 > zero(T) && w_wall_sum > zero(T)
                    nw = wall_dir * _cp_inv_d(wd2, Val(FastMath))
                    w_wall_sum * (nw * nw')
                else
                    zero(SMatrix{D, D, T, L})
                end
            end
            g_tan = _wall_normal_filter(Mw, g_tan, T(0.03))
        end
        s_fs = free_surface_mask === nothing ? one(T) : _cp_fs_ramp(min_d2_fs, H, H²)
        u_rms = (need_flow_vel && u_rel_den > zero(T)) ? sqrt(u_rel_num / u_rel_den) : zero(T)
        u_shift = min(alpha_tv * c₀ + flow_coeff * u_rms, T(0.1) * c₀)
        dv = -(s_fs * h * u_shift) * g_tan
        dv2 = dot(dv, dv)
        dt = _cp_step_dt(step, zero(T))
        v_cap = dt > zero(T) ? min(T(0.05) * c₀, T(0.2) * dx / dt) : T(0.05) * c₀
        if dv2 > v_cap * v_cap
            dv = dv * (v_cap * _cp_inv_d(dv2, Val(FastMath)))
        end
        shift_vel[i] = dv
    end
    return nothing
end

function _cp_apply_tv_ale_kernel!(Acceleration, dρdtI, dm_dt, shift_vel, pmass,
                                  Position, Density, InvDensity, Velocity, ParticleType,
                                  CellStart, WallCellStart, CellID, gridarg, cell_overflow, SimKernel,
                                  m₀::T, n_active::Int32, step, periodicity,
                                  ::Val{Partitioned}, ::Val{SphClip}, ::Val{FastMath}, ::Val{VarMass}) where {T, Partitioned, SphClip, FastMath, VarMass}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if (!Partitioned && Int32(ParticleType[i]) != Int32(Fluid))
        if VarMass
            dm_dt[i] = zero(T)
        end
        return nothing
    end
    grid = load_grid(gridarg)
    D = length(eltype(Position))
    TP = eltype(eltype(Position))
    (; h⁻¹, H, H⁻¹, H²) = SimKernel
    R = _cp_stencil_reach(grid, periodicity)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    use_clip = SphClip && periodicity === nothing && grid isa CellGrid
    s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
    s_clip = use_clip ? cell_size(grid, H) : zero(T)
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    n_img = _cp_periodic_shift_count(periodicity)
    @inbounds begin
        xi = Position[i]
        ρi = Density[i]
        mi = VarMass ? pmass[i] : m₀
        Vi = mi * _cp_inv_rho(InvDensity, Density, i, T)
        vi = Velocity[i]
        dvi = shift_vel[i]
        f_acc = zero(SVector{D, T})
        drho_acc = zero(T)
        dm_acc = zero(T)
        WallStart = (Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
        for img in Int32(1):n_img
            active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
            active_img || continue
            xq = xi + shift
            c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
            relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? _rel_finite(relᵢ) : false
            for dz in dz_lo:dz_hi
                δ_dz = δ_ov
                r_z² = zero(T)
                ok_dz = rel_ok
                if use_clip && D == 3
                    δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                    r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                    ok_dz && r_z² > H² && continue
                end
                zoff = dz * ny
                for dy in -R:R
                    rowoff = (dy + zoff) * nx
                    dx_lo = Int32(0); dx_hi = Int32(-1)
                    if use_clip
                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    end
                    j = jlo
                    while j <= jhi
                        if j != i && (Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                            is_fluid_j = Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                            xij = SVector{D, T}(xq - Position[j])
                        r2 = dot(xij, xij)
                        if r2 > zero(T) && r2 <= H²
                            inv_d = _cp_inv_d(r2, Val(FastMath))
                            d = r2 * inv_d
                            q = d * h⁻¹
                            g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xij) : ∇Wᵢⱼ(SimKernel, q, xij, d)
                            ρj = Density[j]
                            if is_fluid_j
                                inv_rhoj = _cp_inv_rho(InvDensity, Density, j, T)
                                Vj_m0 = m₀ * inv_rhoj
                                mj = VarMass ? pmass[j] : m₀
                                Vj = VarMass ? (mj * inv_rhoj) : Vj_m0
                                ViVj = Vi * Vj
                                vj = Velocity[j]
                                dvj = shift_vel[j]
                                if VarMass
                                    # Skew-symmetric variable-mass conservative ALE-SPH with
                                    # symmetric pairwise mass-bound limiter: exact global mass,
                                    # linear momentum, kinetic-energy neutrality, and Galilean
                                    # invariance to machine precision. The density gains the same
                                    # flux, so m/ρ changes only through the divergence of δv.
                                    v_flux = ViVj * dot(dvi + dvj, g)
                                    q_raw = T(0.5) * (ρi + ρj) * v_flux
                                    q_ij = _cp_limit_mass_flux(q_raw, mi, mj, m₀)
                                    dm_acc += q_ij
                                    f_acc += (T(0.5) * q_ij) * (vj - vi)
                                    drho_acc += Vj * (ρi * dot(dvi - dvj, g)) + q_ij * (ρi / mi)
                                else
                                    # Adami et al. (2013) Transport-Velocity Formulation (constant mass m₀)
                                    # paired with Sun et al. (2019) Eq. 14 ratchet-free ALE continuity.
                                    f_acc += ViVj * (ρi * vi * dot(dvi, g) + ρj * vj * dot(dvj, g))
                                    drho_acc += Vj_m0 * (ρi * dot(dvi - dvj, g) + dot(ρi * dvi + ρj * dvj, g))
                                end
                            else
                                # Wall neighbor (dv_w = 0, no mass exchange): variable-mass particles
                                # only dilate, ρ_i V_w (dv_i · ∇W). Constant-mass TVF adds the
                                # half-support tangential advection.
                                Vw = m₀ * _cp_inv_rho(InvDensity, Density, j, T)
                                drho_acc += (VarMass ? ρi : T(0.5) * (ρi + ρj)) * Vw * dot(dvi, g)
                            end
                        end
                    end
                    j += Int32(1)
                end
                if WallStart !== nothing
                    wlo, whi = use_clip ? clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi) : _cp_row_range(periodicity, grid, WallStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    widx = wlo
                    while widx <= whi
                        xij = SVector{D, T}(xq - Position[widx])
                        r2 = dot(xij, xij)
                        if r2 > zero(T) && r2 <= H²
                            inv_d = _cp_inv_d(r2, Val(FastMath))
                            d = r2 * inv_d
                            q = d * h⁻¹
                            g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xij) : ∇Wᵢⱼ(SimKernel, q, xij, d)
                            ρw = Density[widx]
                            Vw = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                            drho_acc += (VarMass ? ρi : T(0.5) * (ρi + ρw)) * Vw * dot(dvi, g)
                        end
                        widx += Int32(1)
                    end
                end
            end
        end
        end
        Acceleration[i] += f_acc / mi
        if dρdtI !== nothing
            dρdtI[i] += drho_acc
        end
        if VarMass
            dm_dt[i] = dm_acc
        end
    end
    return nothing
end

function _cp_advect_shift_kernel!(Position, PosCells, CellID, pmass, shift_vel, dm_dt, ParticleType,
                                  gridarg, cell_overflow, H::T, m₀::T, factor::T, dt_fb::T,
                                  n_active::Int32, step, ov_slot::Int32, ::Val{Partitioned}, ::Val{UpdateMass}) where {T, Partitioned, UpdateMass}
    _cp_step_active(step) || return nothing
    i = thread_index()
    D = length(eltype(Position))
    TP = eltype(eltype(Position))
    ov = zero(T)
    @inbounds if i <= n_active && (Partitioned || Int32(ParticleType[i]) == Int32(Fluid))
        dt = _cp_step_dt(step, dt_fb)
        dt_eff = factor * dt
        x = Position[i] + SVector{D, TP}(shift_vel[i] * dt_eff)
        Position[i] = x
        if PosCells !== nothing || cell_overflow !== nothing
            grid = load_grid(gridarg)
            c = CellID[i]
            if c == Int32(1)
                PosCells === nothing || (PosCells[i] = eltype(PosCells)(zero(x), c))
            else
                s = cell_size(grid, H)
                pc = pos_cell(x, c, grid, s)
                PosCells === nothing || (PosCells[i] = pc)
                if cell_overflow !== nothing
                    ov = cell_overflow_distance(pc.rel, s)
                    if D == 3 && ov > zero(T) && length(cell_overflow) >= CELL_OVERFLOW_SLAB_LEN
                        update_slab_overflow!(cell_overflow, ov, cell_local_z(grid, c), ov_slot)
                    end
                end
            end
        end
        if UpdateMass
            pmass[i] = max(pmass[i] + dm_dt[i] * dt_eff, T(0.25) * m₀)
        end
    end
    if cell_overflow !== nothing
        block_update_cell_overflow!(cell_overflow, ov, ov_slot)
    end
    return nothing
end

function launch_conservative_pressure_advect_shift!(state::ConservativePressureState{D, T}, Position, ParticleType,
                                                    PosCells, CellID, grid, H, m₀, step, factor::Real, n_fluid = nothing;
                                                    update_mass::Bool = false, cell_overflow = nothing,
                                                    overflow_slot::Int32 = Int32(1), dt_fallback::Real = 0.0) where {D, T}
    (; cfg, ws) = state
    _cp_uses_advect_shift(cfg) || return nothing
    isempty(ws.shift_vel) && return nothing
    partitioned = n_fluid !== nothing
    n_active = Int32(partitioned ? n_fluid : length(Position))
    n_active <= Int32(0) && return nothing
    do_mass = update_mass && cfg.shifting_mode === :conservative_ale && !isempty(ws.pmass) && ws.pmass_ready
    blocks = cld(Int(n_active), _CP_VEC_THREADS)
    @cuda threads=_CP_VEC_THREADS blocks=blocks _cp_advect_shift_kernel!(
        Position, PosCells, CellID, ws.pmass, ws.shift_vel, ws.dm_dt, ParticleType,
        grid, cell_overflow, T(H), T(m₀), T(factor), T(dt_fallback),
        n_active, step, overflow_slot, Val(partitioned), Val(do_mass))
    return nothing
end

"""
    launch_conservative_pressure_delta!(state, Acceleration, Position, Density, ParticleType,
                                        CellStart, WallCellStart, grid, SimKernel, SimConstants, n_fluid;
                                        free_surface_mask = nothing, dρdtI = nothing, Velocity = nothing, step = nothing)

Solve for the 1st-order force-projection multipliers `λ ∈ R^D` (and optional `K = 1`
pairwise-conservative continuity multipliers `μ` and zero-shear bulk divergence damping)
and accumulate the additive strictly-central conservative corrections directly into
`Acceleration` (and `dρdtI` when `apply_to_density = true`) on top of standard symmetric SPH.
"""
# Lightweight zero-lag Stokes bulk pressure pass for stages where the full PCG setup kernel
# does not execute (predictor half-steps with predictor_iterations = 0, odd steps with
# solve_every > 1, or standalone iterations = 0 with bulk_viscosity > 0):
#   p_bulk[i] = -(s_fs * α_bulk * ρ_i * c_0 * h) * tr(B_i^{-1} ∇v_i)
# Strictly zero on free surfaces (s_fs = 0) and active everywhere in the fluid interior
# right up to solid and floating walls (homogeneous Neumann p_bulk,w = p_bulk,i).
function _cp_bulk_pressure_kernel!(p_bulk_out, fs_skin_in,
                                   Position, Density, InvDensity, Velocity, ParticleType,
                                   CellStart, WallCellStart, WallRowMask, vel_rho, CellID, gridarg, cell_overflow, SimKernel,
                                   m₀::T, c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, fs_thresh::T, bulk_visc::T,
                                   n_active::Int32, step, periodicity,
                                   ::Val{Partitioned}, ::Val{SphClip}, ::Val{FastMath},
                                   pmass = nothing) where {T, Partitioned, SphClip, FastMath}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if (!Partitioned && Int32(ParticleType[i]) != Int32(Fluid)) ||
                 (fs_skin_in !== nothing && fs_skin_in[i] != UInt8(0))
        p_bulk_out[i] = zero(T)
        return nothing
    end
    grid = load_grid(gridarg)
    D = length(eltype(Position))
    L = D * D
    S = (D * (D + 1)) ÷ 2
    TP = eltype(eltype(Position))
    (; h, h⁻¹, H, H⁻¹, H²) = SimKernel
    R = _cp_stencil_reach(grid, periodicity)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    use_clip = SphClip && periodicity === nothing && grid isa CellGrid
    s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
    s_clip = use_clip ? cell_size(grid, H) : zero(T)
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    need_w = fs_thresh > zero(T)
    n_img = _cp_periodic_shift_count(periodicity)
    @inbounds begin
        xi = Position[i]
        mi = _cp_mass(pmass, i, m₀)
        vi, inv_ρi, _ = _cp_load_state(vel_rho, Velocity, Density, InvDensity, nothing, i, c₀, ρ₀, ρ₀⁻¹, p_bg, true)
        Vi = mi * inv_ρi
        Bi = zero(SVector{S, T})
        J_raw = zero(SMatrix{D, D, T, L})
        w_sum = need_w ? (Vi * Wᵢⱼ(SimKernel, zero(T))) : zero(T)
        min_d2_fs = H²
        WallStart = (Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
        for img in Int32(1):n_img
            active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
            active_img || continue
            xq = xi + shift
            c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
            relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? _rel_finite(relᵢ) : false
            for dz in dz_lo:dz_hi
                δ_dz = δ_ov; r_z² = zero(T); ok_dz = rel_ok
                if use_clip && D == 3
                    δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                    r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                    ok_dz && r_z² > H² && continue
                end
                zoff = dz * ny
                for dy in -R:R
                    rowoff = (dy + zoff) * nx
                    if use_clip
                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    end
                    j = jlo
                    while j <= jhi
                        if j != i && (Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                            xij = SVector{D, T}(xq - Position[j])
                            r2 = dot(xij, xij)
                            if r2 <= H² && r2 > zero(T)
                                is_fluid_j = Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                                if is_fluid_j && fs_skin_in !== nothing && fs_skin_in[j] != UInt8(0)
                                    min_d2_fs = min(min_d2_fs, r2)
                                end
                                inv_d = _cp_inv_d(r2, Val(FastMath))
                                d = r2 * inv_d
                                q = d * h⁻¹
                                vj, inv_ρj, _ = _cp_load_state(vel_rho, Velocity, Density, InvDensity, nothing, j, c₀, ρ₀, ρ₀⁻¹, p_bg, true)
                                mj = is_fluid_j ? _cp_mass(pmass, j, m₀) : m₀
                                Vj = mj * inv_ρj
                                if need_w && has_radial_gradient(SimKernel)
                                    wj, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                    g = rf * xij
                                    w_sum += Vj * wj
                                    Bi += _cp_sym_outer(-Vj * rf, xij)
                                elseif has_radial_gradient(SimKernel)
                                    rf = radial_gradient_factor(SimKernel, q, d)
                                    g = rf * xij
                                    Bi += _cp_sym_outer(-Vj * rf, xij)
                                else
                                    g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                    need_w && (w_sum += Vj * Wᵢⱼ(SimKernel, q))
                                    Bi = _cp_sym_b_accum(Bi, xij, g, Vj)
                                end
                                J_raw += Vj * ((vj - vi) * g')
                            end
                        end
                        j += Int32(1)
                    end
                end
            end
        end
        if WallStart !== nothing
            if WallRowMask !== nothing && periodicity === nothing
                c = _cp_stencil_cell(CellID, i, Int32(1), grid, xi, inv_s)
                wmask = WallRowMask[c]
                if wmask != zero(wmask)
                    relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xi, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
                    rel_ok = use_clip ? _rel_finite(relᵢ) : false
                    while wmask != zero(wmask)
                        bit = Int32(trailing_zeros(wmask))
                        wmask &= wmask - one(wmask)
                        row = wall_mask_row(grid, bit)
                        wlo, whi = if use_clip
                            δ_row = (D == 3 && cell_overflow !== nothing) ? load_slab_overflow(cell_overflow, lzᵢ + row.dz, T, Val(false)) : δ_ov
                            r_z², ok_dz = D == 3 ? sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_row, row.dz) : (zero(T), rel_ok)
                            (ok_dz && r_z² > H²) && continue
                            dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_row, row.dy, r_z², ok_dz)
                            dx_lo > dx_hi && continue
                            clipped_row_range(WallStart, c + row.off, dx_lo, dx_hi)
                        else
                            row_range(grid, WallStart, c, row.off)
                        end
                        widx = wlo
                        while widx <= whi
                            xij = SVector{D, T}(xi - Position[widx])
                            r2 = dot(xij, xij)
                            if r2 <= H² && r2 > zero(T)
                                inv_d = _cp_inv_d(r2, Val(FastMath))
                                d = r2 * inv_d
                                q = d * h⁻¹
                                vw, inv_ρw, _ = _cp_load_state(vel_rho, Velocity, Density, InvDensity, nothing, widx, c₀, ρ₀, ρ₀⁻¹, p_bg, true)
                                Vw = m₀ * inv_ρw
                                if need_w && has_radial_gradient(SimKernel)
                                    ww, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                    g = rf * xij
                                    w_sum += Vw * ww
                                    Bi += _cp_sym_outer(-Vw * rf, xij)
                                elseif has_radial_gradient(SimKernel)
                                    rf = radial_gradient_factor(SimKernel, q, d)
                                    g = rf * xij
                                    Bi += _cp_sym_outer(-Vw * rf, xij)
                                else
                                    g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                    need_w && (w_sum += Vw * Wᵢⱼ(SimKernel, q))
                                    Bi = _cp_sym_b_accum(Bi, xij, g, Vw)
                                end
                                J_raw += Vw * ((vw - vi) * g')
                            end
                            widx += Int32(1)
                        end
                    end
                end
            else
                for img in Int32(1):n_img
                    active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
                    active_img || continue
                    xq = xi + shift
                    c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
                    relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
                    rel_ok = use_clip ? _rel_finite(relᵢ) : false
                    for dz in dz_lo:dz_hi
                        δ_dz = δ_ov; r_z² = zero(T); ok_dz = rel_ok
                        if use_clip && D == 3
                            δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                            r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                            ok_dz && r_z² > H² && continue
                        end
                        zoff = dz * ny
                        for dy in -R:R
                            rowoff = (dy + zoff) * nx
                            wlo, whi = if use_clip
                                dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                                dx_lo > dx_hi && continue
                                clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi)
                            else
                                _cp_row_range(periodicity, grid, WallStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                            end
                            widx = wlo
                            while widx <= whi
                                xij = SVector{D, T}(xq - Position[widx])
                                r2 = dot(xij, xij)
                                if r2 <= H² && r2 > zero(T)
                                    inv_d = _cp_inv_d(r2, Val(FastMath))
                                    d = r2 * inv_d
                                    q = d * h⁻¹
                                    vw, inv_ρw, _ = _cp_load_state(vel_rho, Velocity, Density, InvDensity, nothing, widx, c₀, ρ₀, ρ₀⁻¹, p_bg, true)
                                    Vw = m₀ * inv_ρw
                                    if need_w && has_radial_gradient(SimKernel)
                                        ww, rf = kernel_value_and_radial_factor(SimKernel, q, d)
                                        g = rf * xij
                                        w_sum += Vw * ww
                                        Bi += _cp_sym_outer(-Vw * rf, xij)
                                    elseif has_radial_gradient(SimKernel)
                                        rf = radial_gradient_factor(SimKernel, q, d)
                                        g = rf * xij
                                        Bi += _cp_sym_outer(-Vw * rf, xij)
                                    else
                                        g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                        need_w && (w_sum += Vw * Wᵢⱼ(SimKernel, q))
                                        Bi = _cp_sym_b_accum(Bi, xij, g, Vw)
                                    end
                                    J_raw += Vw * ((vw - vi) * g')
                                end
                                widx += Int32(1)
                            end
                        end
                    end
                end
            end
        end
        s_fs = fs_skin_in === nothing ? one(T) : _cp_fs_ramp(min_d2_fs, H, H²)
        si = zero(T)
        if s_fs > zero(T)
            if fs_thresh <= zero(T)
                si = s_fs
            elseif w_sum > fs_thresh
                t = clamp((w_sum - fs_thresh) / T(0.10), zero(T), one(T))
                si = s_fs * t * t * (T(3) - T(2) * t)
            end
        end
        okB, Binv = si > zero(T) ? _safe_B_inv(_cp_sym_to_mat(Bi)) : (false, zero(SMatrix{D, D, T, L}))
        p_bulk_out[i] = okB ? (-(si * bulk_visc * Density[i] * c₀ * h) * sum(Binv .* transpose(J_raw))) : zero(T)
    end
    return nothing
end

function launch_conservative_pressure_delta!(state::ConservativePressureState{D, T}, Acceleration,
                                             Position, Density, ParticleType, CellStart, WallCellStart,
                                             grid, SimKernel, SimConstants, n_fluid;
                                             free_surface_mask = nothing,
                                             boundary_data = nothing,
                                             dρdtI = nothing, Velocity = nothing,
                                             Pressure = nothing,
                                             InvDensity = nothing,
                                             CellID = nothing,
                                             WallRowMask = nothing,
                                             vel_rho = nothing,
                                             cell_overflow = nothing,
                                             spherical_row_clip::Val = Val(false),
                                             is_predictor::Bool = false,
                                             GroupMarker = nothing, floating = nothing,
                                             nu0::Real = zero(T),
                                             step = nothing,
                                             periodicity = nothing,
                                             pmass = nothing,
                                             constrain_volume::Bool = false) where {D, T}
    (; cfg, ws) = state
    consistent_wall = Val(cfg.salih_consistent_operators && hasproperty(boundary_data, :wall_normals))
    nu0_t = T(nu0)
    use_visc = cfg.conservative_viscosity > zero(T) && nu0_t > zero(T) && Velocity !== nothing && !isempty(ws.tau)
    use_vfilt = cfg.velocity_filter > zero(T) && Velocity !== nothing && !isempty(ws.vel_grad)
    use_bulk_cfg = cfg.bulk_viscosity > zero(T) && Velocity !== nothing && !isempty(ws.p_bulk)
    cfg.iterations == 0 && !use_bulk_cfg && cfg.regularization <= zero(T) && cfg.regularization_damping <= zero(T) &&
        cfg.shifting_pressure <= zero(T) && cfg.shifting_pressure_coeff <= zero(T) &&
        cfg.shifting_flow_coeff <= zero(T) && cfg.volume_conservation <= zero(T) && !use_visc && !use_vfilt && return nothing
    partitioned = WallCellStart !== nothing && n_fluid !== nothing
    n_active = Int32(partitioned ? n_fluid : length(Position))
    n_active <= Int32(0) && return nothing
    part_val = Val(partitioned)
    m₀ = T(SimConstants.m₀)
    c₀ = T(SimConstants.c₀)
    ρ₀ = T(SimConstants.ρ₀)
    ρ₀⁻¹ = inv(ρ₀)
    p_bg = T(SimConstants.BackgroundPressure)
    apply_rho = cfg.apply_to_density && dρdtI !== nothing && Velocity !== nothing && !isempty(ws.mu)
    use_bulk = cfg.bulk_viscosity > zero(T) && Velocity !== nothing && !isempty(ws.p_bulk)

    # Determine effective iteration count (predictor_iterations & CUDA-graph-safe solve_every).
    eff_iters = if is_predictor && cfg.predictor_iterations >= 0
        cfg.predictor_iterations
    elseif step === nothing && cfg.solve_every > 1
        call_idx = ws.call_counter
        ws.call_counter = call_idx + 1
        (call_idx % cfg.solve_every) == 0 ? cfg.iterations : 0
    else
        cfg.iterations
    end

    ew_val = _cp_ew_val(cfg.edge_weight)
    p_shift = cfg.shifting_pressure + cfg.shifting_pressure_coeff * ρ₀ * (c₀ * c₀)
    use_advect_shift = _cp_uses_advect_shift(cfg) && !isempty(ws.shift_vel) && Velocity !== nothing
    use_vmas = use_advect_shift && cfg.shifting_mode === :conservative_ale && !isempty(ws.pmass)
    if use_vmas && !ws.pmass_ready
        fill!(ws.pmass, m₀)
        fill!(ws.pmass_half, m₀)
        ws.pmass_ready = true
    end
    eff_pmass = use_vmas ? (pmass !== nothing ? pmass : ws.pmass) : nothing
    alpha_tv = use_advect_shift ? (T(2) * p_shift * ρ₀⁻¹ / (c₀ * c₀)) : zero(T)
    shift_val = _cp_shift_val(p_shift, cfg.shifting_mode)
    use_pot = p_shift > zero(T) && cfg.shifting_mode === :kernel_potential
    p_shift_lim = (p_shift > zero(T) && !use_pot && !use_advect_shift) ? p_shift : zero(T)
    p_shift_pot = use_pot ? p_shift : zero(T)
    use_self_fs = free_surface_mask === nothing && cfg.free_surface_threshold > zero(T) && !isempty(ws.fs_skin)
    eff_fs_mask = use_self_fs ? ws.fs_skin : free_surface_mask
    r_g_inv = inv(min(SimKernel.H, T(2.85) * T(SimConstants.dx)))
    r_hp_inv = inv(min(SimKernel.h, T(1.8) * T(SimConstants.dx)))
    blocks = cld(Int(n_active), _CP_THREADS)
    vec_blocks = cld(Int(n_active), _CP_VEC_THREADS)
    fm = (T === Float32)
    fm_val = Val(fm)
    use_fused = (ws.fused_ready || ws.prefer_fused) && step !== nothing && eff_iters > 0 && !apply_rho &&
                !cfg.coarse_grid && !cfg.mixed_precision && !use_visc
    solve_step = (step !== nothing && cfg.solve_every > 1) ? _SolveStep(step, Int32(cfg.solve_every)) : step
    shift_vel_fused = false
    if use_fused
        eff_tol = _cp_solver_tolerance(cfg)
        tol_sq = eff_tol * eff_tol
        use_tol = Val(tol_sq > 0.0)
        has_directions = Val(_cp_wall_directions(boundary_data, consistent_wall) !== nothing)
        @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_fused_rhs_diag_kernel!(
            ws.lambda, ws.r, ws.p, ws.dmat,
            ws.vel_grad, ws.p_bulk, ws.p_bulk,
            ws.active, ws.active_scratch, eff_fs_mask, ws.fs_skin_next, ws.scalars,
            Position, Density, InvDensity, Velocity, Pressure, ParticleType,
            CellStart, WallCellStart, WallRowMask, vel_rho, CellID, boundary_data, grid, cell_overflow, SimKernel,
            m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, cfg.free_surface_threshold, cfg.bulk_viscosity,
            p_shift, cfg.shifting_damping, r_g_inv,
            n_active, solve_step, periodicity,
            part_val, Val(use_bulk), Val(use_vfilt), Val(use_self_fs),
            has_directions, consistent_wall, spherical_row_clip, fm_val,
            use_tol, ew_val, shift_val,
            eff_pmass, use_advect_shift ? ws.shift_vel : nothing,
            alpha_tv, cfg.shifting_flow_coeff, T(SimConstants.dx), Val(use_advect_shift),
            nothing, Val(true))
        shift_vel_fused = use_advect_shift
        for k in 1:eff_iters
            cur = Int32((k - 1) & 1)
            nxt = Int32(k & 1)
            @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_spmv_kernel!(
                ws.Ap, ws.p, ws.dmat, ws.Ap_mu, ws.p_mu, ws.d_mu,
                ws.active, ws.scalars,
                Position, nothing, Density, InvDensity, ParticleType, CellStart, CellID, grid, cell_overflow, SimKernel,
                m₀, n_active, cur, nxt, tol_sq, solve_step, periodicity, part_val, Val(true), Val(false), spherical_row_clip, fm_val, use_tol, ew_val, eff_pmass, Val(true), Val(k < eff_iters))
            @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=fm _cp_update_kernel!(
                ws.lambda, ws.r, ws.p, ws.Ap, ws.dmat,
                ws.mu, ws.r_mu, ws.p_mu, ws.Ap_mu, ws.d_mu,
                ws.active, ws.scalars, n_active, cur, nxt, tol_sq, solve_step, Val(T), Val(false), use_tol, Val(k == eff_iters), Density, eff_pmass, Val(true))
            if k < eff_iters
                @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=fm _cp_p_update_kernel!(
                    ws.p, ws.Ap, ws.p_mu, ws.Ap_mu, ws.active,
                    ws.scalars, n_active, cur, nxt, tol_sq, solve_step, Val(T), Val(false), use_tol, Density, InvDensity, eff_pmass, Val(true))
            end
        end
        lam = ws.lambda
    elseif eff_iters > 0
        eff_tol = _cp_solver_tolerance(cfg)
        tol_sq = eff_tol * eff_tol
        eff_mu = cfg.mu_iterations < 0 ? (T === Float32 ? min(2, eff_iters) : eff_iters) : cfg.mu_iterations
        if use_self_fs
            @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_detect_fs_skin_kernel!(
                ws.fs_skin, Position, Density, InvDensity, ParticleType,
                CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
                m₀, cfg.free_surface_threshold, n_active, solve_step, periodicity,
                part_val, spherical_row_clip, fm_val)
        end
        lam = _run_force_pcg!(ws, Position, Density, InvDensity, Velocity, Pressure, ParticleType, CellStart, WallCellStart, boundary_data,
                              grid, cell_overflow, SimKernel,
                              m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, cfg.free_surface_threshold, cfg.bulk_viscosity, p_shift, cfg.shifting_damping,
                              eff_iters, eff_mu, tol_sq, n_active, eff_fs_mask, solve_step,
                              part_val, Val(true), Val(apply_rho), Val(use_bulk), Val(true), Val(true),
                              spherical_row_clip, ew_val, shift_val; fastmath = fm, coarse_grid = cfg.coarse_grid,
                              mixed_precision = cfg.mixed_precision, consistent_wall, periodicity, CellID, pmass = eff_pmass)
    else
        # Reuse cached λ / μ with fresh geometry, pressure, and exact symmetric limiter (1 pass!).
        if use_self_fs && cfg.iterations == 0 && (use_bulk || use_visc || use_vfilt || use_advect_shift)
            @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_detect_fs_skin_kernel!(
                ws.fs_skin, Position, Density, InvDensity, ParticleType,
                CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
                m₀, cfg.free_surface_threshold, n_active, step, periodicity,
                part_val, spherical_row_clip, fm_val)
        end
        lam = ws.lambda
    end
    if use_bulk && (eff_iters == 0 || (step !== nothing && cfg.solve_every > 1))
        bulk_step = eff_iters == 0 ? step : _SkipSolveStep(step, Int32(cfg.solve_every))
        @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_bulk_pressure_kernel!(
            ws.p_bulk, eff_fs_mask,
            Position, Density, InvDensity, Velocity, ParticleType,
            CellStart, WallCellStart, WallRowMask, vel_rho, CellID, grid, cell_overflow, SimKernel,
            m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, cfg.free_surface_threshold, cfg.bulk_viscosity,
            n_active, bulk_step, periodicity, part_val, spherical_row_clip, fm_val, eff_pmass)
    end
    if !use_fused && (use_visc || (use_vfilt && !(is_predictor && cfg.predictor_iterations == 0)))
        # Compute variational adjoint stress tensor tau_k (fluid+wall) and/or compact 1st-order velocity
        # gradient G_c (for 4th-order high-pass velocity filter) in a single pass per stage.
        # Like λ/μ, predictor half-steps that reuse the corrector solve also reuse G_c.
        n_v = use_visc ? Int32(length(Position)) : n_active
        blocks_v = cld(Int(n_v), _CP_THREADS)
        @cuda threads=_CP_THREADS blocks=blocks_v fastmath=fm _cp_visc_tau_kernel!(
            ws.tau, ws.vel_grad, eff_fs_mask, Position, Density, InvDensity, Velocity, ParticleType,
            CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
            m₀, nu0_t, cfg.free_surface_threshold, r_g_inv, n_v, step, periodicity, part_val, spherical_row_clip, fm_val,
            consistent_wall, Val(use_visc), Val(use_vfilt), eff_pmass)
    end
    use_reg = cfg.regularization > zero(T) || cfg.regularization_damping > zero(T)
    r0 = cfg.regularization_radius * T(SimConstants.dx)
    r0_sq = use_reg ? (r0 * r0) : zero(T)
    r0_inv = use_reg ? inv(r0) : zero(T)
    k_el = use_reg ? (m₀ * cfg.regularization * (c₀ * c₀) * r0_inv) : zero(T)
    k_damp = use_reg ? (m₀ * cfg.regularization_damping * c₀ * r0_inv) : zero(T)
    alpha_v = use_visc ? cfg.conservative_viscosity : zero(T)
    nu_hp = use_vfilt ? (cfg.velocity_filter * c₀ * SimKernel.h) : zero(T)
    p_bulk = use_bulk ? ws.p_bulk : nothing
    @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_solver_apply_delta_kernel!(
        Acceleration, dρdtI, lam, ws.mu, ws.tau, ws.vel_grad, ws.active,
        Position, Density, InvDensity, Velocity, Pressure, ParticleType,
        CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel, m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, cfg.max_correction_ratio,
        p_shift_lim, p_shift_pot,
        r0_sq, r0_inv, k_el, k_damp, alpha_v, nu0_t, nu_hp, r_hp_inv,
        n_active, step, periodicity, part_val, Val(apply_rho), spherical_row_clip, fm_val, Val(use_reg), ew_val, Val(use_pot), Val(use_visc), consistent_wall, Val(use_vfilt), eff_pmass, p_bulk)
    if use_advect_shift
        if !shift_vel_fused && !(is_predictor && cfg.predictor_iterations == 0 && ws.fused_ready && cfg.iterations > 0)
            @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_compute_shift_vel_kernel!(
                ws.shift_vel, eff_fs_mask, eff_pmass === nothing ? ws.pmass : eff_pmass,
                Position, Density, InvDensity, ParticleType,
                CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
                m₀, c₀, ρ₀, ρ₀⁻¹, T(SimConstants.dx), alpha_tv,
                n_active, step, periodicity, part_val, spherical_row_clip, fm_val, consistent_wall, Val(use_vmas),
                Velocity, cfg.shifting_flow_coeff)
        end
        @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_apply_tv_ale_kernel!(
            Acceleration, dρdtI, ws.dm_dt, ws.shift_vel, eff_pmass === nothing ? ws.pmass : eff_pmass,
            Position, Density, InvDensity, Velocity, ParticleType,
            CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
            m₀, n_active, step, periodicity, part_val, spherical_row_clip, fm_val, Val(use_vmas))
    end
    if dρdtI !== nothing
        volume_rate = !constrain_volume ? nothing :
            launch_closed_volume_rate!(state, Density, InvDensity, ParticleType, SimKernel, SimConstants,
                n_active, part_val, eff_pmass, step)
        volume_rate === nothing || @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_apply_volume_rate_kernel!(
            dρdtI, volume_rate, ParticleType, n_active, step, part_val)
    end
    if floating !== nothing && floating.active && GroupMarker !== nothing
        n_fl = Int32(length(floating.indices))
        if n_fl > Int32(0)
            fl_blocks = cld(Int(n_fl), _CP_THREADS)
            @cuda threads=_CP_THREADS blocks=fl_blocks fastmath=fm _cp_solver_floating_reaction_kernel!(
                Acceleration, lam, ws.tau, ws.active, Position, Density, InvDensity, Velocity, Pressure, ParticleType,
                GroupMarker, floating.indices, floating.interaction_mass,
                CellStart, CellID, boundary_data, grid, cell_overflow, SimKernel, m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, cfg.max_correction_ratio,
                p_shift_lim, p_shift_pot,
                r0_sq, r0_inv, k_el, k_damp, alpha_v, nu0_t,
                n_fl, step, periodicity, part_val, spherical_row_clip, fm_val, Val(use_reg), ew_val, Val(use_pot), Val(use_visc), consistent_wall, eff_pmass, p_bulk)
        end
    end
    if use_fused
        @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_commit_fused_state_kernel!(
            ws.active, ws.active_scratch, ws.lambda, ws.fs_skin, ws.fs_skin_next,
            ws.p_bulk, ws.p_bulk_next, n_active, solve_step, Val(use_self_fs), Val(false))
    end
    return nothing
end

# Auto tolerance defaults to 0.0 (fixed sweeps) so warm-started pressurized flows never
# skip solves and enter a relaxation limit cycle against a static hydrostatic background.
_cp_solver_tolerance(cfg::ConservativePressure{T}) where {T} =
    cfg.tolerance < zero(cfg.tolerance) ? 0.0 : Float64(cfg.tolerance)

# Split pre-/post-interaction entry points for fusing CP pair acceleration directly into
# GPUKernels.partitioned_fluid_interaction_kernel! (eliminating both predictor and corrector
# apply_delta neighbor passes while preserving exact fresh-lambda evaluation and conservation).
# Whether the corrector's fused setup pass also yields the renormalized density gradient. All
# fluid particles must be processed there, which excludes free-surface masks.
provides_density_gradient(::Nothing, step) = false
function provides_density_gradient(state::ConservativePressureState, step)
    (; cfg, ws) = state
    return (ws.fused_ready || ws.prefer_fused) && step !== nothing && cfg.iterations > 0 && cfg.solve_every <= 2 &&
        !cfg.coarse_grid && !cfg.mixed_precision && cfg.free_surface_threshold == 0
end

function launch_conservative_pressure_pre_interaction!(state::ConservativePressureState{D, T},
                                                       Position, Density, ParticleType, CellStart, WallCellStart,
                                                       grid, SimKernel, SimConstants, n_fluid;
                                                       boundary_data = nothing,
                                                       Velocity = nothing,
                                                       Pressure = nothing,
                                                       InvDensity = nothing,
                                                       CellID = nothing,
                                                       WallRowMask = nothing,
                                                       vel_rho = nothing,
                                                       cell_overflow = nothing,
                                                       spherical_row_clip::Val = Val(false),
                                                       is_predictor::Bool = false,
                                                       step = nothing,
                                                       periodicity = nothing,
                                                       pmass = nothing,
                                                       constrain_volume::Bool = false,
                                                       density_gradient = nothing) where {D, T}
    (; cfg, ws) = state
    consistent_wall = Val(cfg.salih_consistent_operators && hasproperty(boundary_data, :wall_normals))
    use_vfilt = cfg.velocity_filter > zero(T) && Velocity !== nothing && !isempty(ws.vel_grad)
    use_bulk_cfg = cfg.bulk_viscosity > zero(T) && Velocity !== nothing && !isempty(ws.p_bulk)
    if cfg.iterations == 0 && !use_bulk_cfg && cfg.regularization <= zero(T) && cfg.regularization_damping <= zero(T) &&
            cfg.shifting_pressure <= zero(T) && cfg.shifting_pressure_coeff <= zero(T) &&
            cfg.shifting_flow_coeff <= zero(T) && cfg.volume_conservation <= zero(T) && !use_vfilt
        return nothing, nothing
    end
    n_active = Int32(n_fluid)
    n_active <= Int32(0) && return nothing, nothing
    part_val = Val(true)
    m₀ = T(SimConstants.m₀)
    c₀ = T(SimConstants.c₀)
    ρ₀ = T(SimConstants.ρ₀)
    ρ₀⁻¹ = inv(ρ₀)
    p_bg = T(SimConstants.BackgroundPressure)
    use_bulk = cfg.bulk_viscosity > zero(T) && Velocity !== nothing && !isempty(ws.p_bulk)
    eff_iters = if is_predictor && cfg.predictor_iterations >= 0
        cfg.predictor_iterations
    elseif step === nothing && cfg.solve_every > 1
        call_idx = ws.call_counter
        ws.call_counter = call_idx + 1
        (call_idx % cfg.solve_every) == 0 ? cfg.iterations : 0
    else
        cfg.iterations
    end
    ew_val = _cp_ew_val(cfg.edge_weight)
    p_shift = cfg.shifting_pressure + cfg.shifting_pressure_coeff * ρ₀ * (c₀ * c₀)
    use_advect_shift = _cp_uses_advect_shift(cfg) && !isempty(ws.shift_vel) && Velocity !== nothing
    use_vmas = use_advect_shift && cfg.shifting_mode === :conservative_ale && !isempty(ws.pmass)
    if use_vmas && !ws.pmass_ready
        fill!(ws.pmass, m₀)
        fill!(ws.pmass_half, m₀)
        ws.pmass_ready = true
    end
    eff_pmass = use_vmas ? (pmass !== nothing ? pmass : ws.pmass) : nothing
    alpha_tv = use_advect_shift ? (T(2) * p_shift * ρ₀⁻¹ / (c₀ * c₀)) : zero(T)
    shift_val = _cp_shift_val(p_shift, cfg.shifting_mode)
    use_pot = p_shift > zero(T) && cfg.shifting_mode === :kernel_potential
    p_shift_lim = (p_shift > zero(T) && !use_pot && !use_advect_shift) ? p_shift : zero(T)
    p_shift_pot = use_pot ? p_shift : zero(T)
    use_self_fs = cfg.free_surface_threshold > zero(T) && !isempty(ws.fs_skin)
    eff_fs_mask = use_self_fs ? ws.fs_skin : nothing
    r_g_inv = inv(min(SimKernel.H, T(2.85) * T(SimConstants.dx)))
    r_hp_inv = inv(min(SimKernel.h, T(1.8) * T(SimConstants.dx)))
    blocks = cld(Int(n_active), _CP_THREADS)
    vec_blocks = cld(Int(n_active), _CP_VEC_THREADS)
    fm = (T === Float32)
    fm_val = Val(fm)
    use_fused = (ws.fused_ready || ws.prefer_fused) && step !== nothing && eff_iters > 0 &&
                !cfg.coarse_grid && !cfg.mixed_precision
    solve_step = (step !== nothing && cfg.solve_every > 1) ? _SolveStep(step, Int32(cfg.solve_every)) : step
    shift_vel_fused = false
    if use_fused
        eff_tol = _cp_solver_tolerance(cfg)
        tol_sq = eff_tol * eff_tol
        use_tol = Val(tol_sq > 0.0)
        has_directions = Val(_cp_wall_directions(boundary_data, consistent_wall) !== nothing)
        @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_fused_rhs_diag_kernel!(
            ws.lambda, ws.r, ws.p, ws.dmat,
            ws.vel_grad, ws.p_bulk, ws.p_bulk,
            ws.active, ws.active_scratch, eff_fs_mask, ws.fs_skin_next, ws.scalars,
            Position, Density, InvDensity, Velocity, Pressure, ParticleType,
            CellStart, WallCellStart, WallRowMask, vel_rho, CellID, boundary_data, grid, cell_overflow, SimKernel,
            m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, cfg.free_surface_threshold, cfg.bulk_viscosity,
            p_shift, cfg.shifting_damping, r_g_inv,
            n_active, solve_step, periodicity,
            part_val, Val(use_bulk), Val(use_vfilt), Val(use_self_fs),
            has_directions, consistent_wall, spherical_row_clip, fm_val,
            use_tol, ew_val, shift_val,
            eff_pmass, use_advect_shift ? ws.shift_vel : nothing,
            alpha_tv, cfg.shifting_flow_coeff, T(SimConstants.dx), Val(use_advect_shift),
            density_gradient, Val(true))
        shift_vel_fused = use_advect_shift
        for k in 1:eff_iters
            cur = Int32((k - 1) & 1)
            nxt = Int32(k & 1)
            @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_spmv_kernel!(
                ws.Ap, ws.p, ws.dmat, ws.Ap_mu, ws.p_mu, ws.d_mu,
                ws.active, ws.scalars,
                Position, nothing, Density, InvDensity, ParticleType, CellStart, CellID, grid, cell_overflow, SimKernel,
                m₀, n_active, cur, nxt, tol_sq, solve_step, periodicity, part_val, Val(true), Val(false), spherical_row_clip, fm_val, use_tol, ew_val, eff_pmass, Val(true), Val(k < eff_iters))
            pack_ls = (k == eff_iters) && use_advect_shift && !isempty(ws.lam_shift)
            @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=fm _cp_update_kernel!(
                ws.lambda, ws.r, ws.p, ws.Ap, ws.dmat,
                ws.mu, ws.r_mu, ws.p_mu, ws.Ap_mu, ws.d_mu,
                ws.active, ws.scalars, n_active, cur, nxt, tol_sq, solve_step, Val(T), Val(false), use_tol, Val(k == eff_iters), Density, eff_pmass, Val(true),
                pack_ls ? ws.lam_shift : nothing, pack_ls ? ws.shift_vel : nothing)
            if k < eff_iters
                @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=fm _cp_p_update_kernel!(
                    ws.p, ws.Ap, ws.p_mu, ws.Ap_mu, ws.active,
                    ws.scalars, n_active, cur, nxt, tol_sq, solve_step, Val(T), Val(false), use_tol, Density, InvDensity, eff_pmass, Val(true))
            end
        end
    elseif eff_iters > 0
        eff_tol = _cp_solver_tolerance(cfg)
        tol_sq = eff_tol * eff_tol
        if use_self_fs
            @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_detect_fs_skin_kernel!(
                ws.fs_skin, Position, Density, InvDensity, ParticleType,
                CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
                m₀, cfg.free_surface_threshold, n_active, solve_step, periodicity,
                part_val, spherical_row_clip, fm_val)
        end
        _run_force_pcg!(ws, Position, Density, InvDensity, Velocity, Pressure, ParticleType, CellStart, WallCellStart, boundary_data,
                        grid, cell_overflow, SimKernel,
                        m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, cfg.free_surface_threshold, cfg.bulk_viscosity, p_shift, cfg.shifting_damping,
                        eff_iters, 0, tol_sq, n_active, eff_fs_mask, solve_step,
                        part_val, Val(true), Val(false), Val(use_bulk), Val(true), Val(true),
                        spherical_row_clip, ew_val, shift_val; fastmath = fm, coarse_grid = cfg.coarse_grid,
                        mixed_precision = cfg.mixed_precision, consistent_wall, periodicity, CellID, pmass = eff_pmass)
        if use_vfilt
            @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_visc_tau_kernel!(
                ws.tau, ws.vel_grad, eff_fs_mask, Position, Density, InvDensity, Velocity, ParticleType,
                CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
                m₀, zero(T), cfg.free_surface_threshold, r_g_inv, n_active, solve_step, periodicity, part_val, spherical_row_clip, fm_val,
                consistent_wall, Val(false), Val(true), eff_pmass)
        end
    elseif use_vfilt && cfg.iterations == 0 && !(is_predictor && cfg.predictor_iterations == 0)
        if use_self_fs
            @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_detect_fs_skin_kernel!(
                ws.fs_skin, Position, Density, InvDensity, ParticleType,
                CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
                m₀, cfg.free_surface_threshold, n_active, step, periodicity,
                part_val, spherical_row_clip, fm_val)
        end
        @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_visc_tau_kernel!(
            ws.tau, ws.vel_grad, eff_fs_mask, Position, Density, InvDensity, Velocity, ParticleType,
            CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
            m₀, zero(T), cfg.free_surface_threshold, r_g_inv, n_active, step, periodicity, part_val, spherical_row_clip, fm_val,
            consistent_wall, Val(false), Val(true), eff_pmass)
    end
    if use_advect_shift && !shift_vel_fused && !(is_predictor && cfg.predictor_iterations == 0 && ws.fused_ready && cfg.iterations > 0)
        if use_self_fs && cfg.iterations == 0 && !use_vfilt
            @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_detect_fs_skin_kernel!(
                ws.fs_skin, Position, Density, InvDensity, ParticleType,
                CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
                m₀, cfg.free_surface_threshold, n_active, step, periodicity,
                part_val, spherical_row_clip, fm_val)
        end
        @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_compute_shift_vel_kernel!(
            ws.shift_vel, eff_fs_mask, eff_pmass === nothing ? ws.pmass : eff_pmass,
            Position, Density, InvDensity, ParticleType,
            CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
            m₀, c₀, ρ₀, ρ₀⁻¹, T(SimConstants.dx), alpha_tv,
            n_active, step, periodicity, part_val, spherical_row_clip, fm_val, consistent_wall, Val(use_vmas),
            Velocity, cfg.shifting_flow_coeff)
    end
    if use_bulk && (eff_iters == 0 || (step !== nothing && cfg.solve_every > 1))
        if use_self_fs && cfg.iterations == 0 && !use_vfilt && !use_advect_shift
            @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_detect_fs_skin_kernel!(
                ws.fs_skin, Position, Density, InvDensity, ParticleType,
                CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
                m₀, cfg.free_surface_threshold, n_active, step, periodicity,
                part_val, spherical_row_clip, fm_val)
        end
        bulk_step = eff_iters == 0 ? step : _SkipSolveStep(step, Int32(cfg.solve_every))
        @cuda threads=_CP_THREADS blocks=blocks fastmath=fm _cp_bulk_pressure_kernel!(
            ws.p_bulk, eff_fs_mask,
            Position, Density, InvDensity, Velocity, ParticleType,
            CellStart, WallCellStart, WallRowMask, vel_rho, CellID, grid, cell_overflow, SimKernel,
            m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, cfg.free_surface_threshold, cfg.bulk_viscosity,
            n_active, bulk_step, periodicity, part_val, spherical_row_clip, fm_val, eff_pmass)
    end
    use_reg = cfg.regularization > zero(T) || cfg.regularization_damping > zero(T)
    r0 = cfg.regularization_radius * T(SimConstants.dx)
    r0_sq = use_reg ? (r0 * r0) : zero(T)
    r0_inv = use_reg ? inv(r0) : zero(T)
    # Acceleration units (divided by m₀) for direct fusion into partitioned_fluid_interaction_kernel!
    k_el_a = use_reg ? (cfg.regularization * (c₀ * c₀) * r0_inv) : zero(T)
    k_damp_a = use_reg ? (cfg.regularization_damping * c₀ * r0_inv) : zero(T)
    nu_hp = use_vfilt ? (cfg.velocity_filter * c₀ * SimKernel.h) : zero(T)
    cp_apply = (;
        lam = ws.lambda,
        active = ws.active,
        all_active = Val(cfg.free_surface_threshold == zero(T) && eff_fs_mask === nothing),
        lam_shift = (use_fused && use_advect_shift && !isempty(ws.lam_shift)) ? ws.lam_shift : nothing,
        p_bulk = use_bulk ? ws.p_bulk : nothing,
        vel_grad = use_vfilt ? ws.vel_grad : nothing,
        beta = cfg.max_correction_ratio,
        beta_finite = Val(isfinite(cfg.max_correction_ratio)),
        two_p_shift_lim = p_shift_lim > zero(T) ? (T(2) * p_shift_lim) : nothing,
        two_p_shift_pot = use_pot ? (T(2) * p_shift_pot) : nothing,
        r0_sq = use_reg ? r0_sq : nothing,
        r0_inv = use_reg ? r0_inv : nothing,
        k_el = use_reg ? k_el_a : nothing,
        k_damp = (use_reg && k_damp_a > zero(T)) ? k_damp_a : nothing,
        vfilt_coeff = use_vfilt ? (T(4) * m₀ * nu_hp) : nothing,
        r_hp_inv = use_vfilt ? r_hp_inv : nothing,
        edge_weight = ew_val,
        use_reg = Val(use_reg),
        use_vfilt = Val(use_vfilt),
        shift_vel = use_advect_shift ? ws.shift_vel : nothing,
        pmass = eff_pmass,
        dm_dt = use_vmas ? ws.dm_dt : nothing,
        volume_rate = !constrain_volume ? nothing :
            launch_closed_volume_rate!(state, Density, InvDensity, ParticleType, SimKernel, SimConstants,
                n_active, part_val, eff_pmass, step),
        use_ale = Val(use_advect_shift ? (use_vmas ? :conservative_ale : :transport_velocity) : :none),
    )
    commit_info = (; use_fused, solve_step, n_active, use_self_fs, use_bulk,
        p_shift_lim, p_shift_pot, r0_sq, r0_inv, k_el = k_el_a * m₀, k_damp = k_damp_a * m₀,
        ew_val, use_reg, use_pot, consistent_wall, eff_pmass)
    return cp_apply, commit_info
end

function launch_conservative_pressure_post_interaction!(state::ConservativePressureState{D, T}, commit_info,
                                                        Acceleration, Position, Density, ParticleType, CellStart,
                                                        grid, SimKernel, SimConstants;
                                                        boundary_data = nothing, Velocity = nothing,
                                                        Pressure = nothing, InvDensity = nothing,
                                                        CellID = nothing, cell_overflow = nothing,
                                                        spherical_row_clip::Val = Val(false),
                                                        GroupMarker = nothing, floating = nothing,
                                                        step = nothing, periodicity = nothing) where {D, T}
    commit_info === nothing && return nothing
    (; cfg, ws) = state
    if floating !== nothing && floating.active && GroupMarker !== nothing
        n_fl = Int32(length(floating.indices))
        if n_fl > Int32(0)
            m₀ = T(SimConstants.m₀)
            c₀ = T(SimConstants.c₀)
            ρ₀ = T(SimConstants.ρ₀)
            ρ₀⁻¹ = inv(ρ₀)
            p_bg = T(SimConstants.BackgroundPressure)
            fl_blocks = cld(Int(n_fl), _CP_THREADS)
            fm = (T === Float32)
            @cuda threads=_CP_THREADS blocks=fl_blocks fastmath=fm _cp_solver_floating_reaction_kernel!(
                Acceleration, ws.lambda, ws.tau, ws.active, Position, Density, InvDensity, Velocity, Pressure, ParticleType,
                GroupMarker, floating.indices, floating.interaction_mass,
                CellStart, CellID, boundary_data, grid, cell_overflow, SimKernel, m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, cfg.max_correction_ratio,
                commit_info.p_shift_lim, commit_info.p_shift_pot,
                commit_info.r0_sq, commit_info.r0_inv, commit_info.k_el, commit_info.k_damp, zero(T), zero(T),
                n_fl, step, periodicity, Val(true), spherical_row_clip, Val(fm), Val(commit_info.use_reg),
                commit_info.ew_val, Val(commit_info.use_pot), Val(false), commit_info.consistent_wall, commit_info.eff_pmass,
                commit_info.use_bulk ? ws.p_bulk : nothing)
        end
    end
    if commit_info.use_fused
        vec_blocks = cld(Int(commit_info.n_active), _CP_VEC_THREADS)
        @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_commit_fused_state_kernel!(
            ws.active, ws.active_scratch, ws.lambda, ws.fs_skin, ws.fs_skin_next,
            ws.p_bulk, ws.p_bulk_next, commit_info.n_active, commit_info.solve_step,
            Val(commit_info.use_self_fs), Val(false))
    end
    return nothing
end

# ---------------------------------------------------------------------------
# ISPH-Style Weakly-Compressible Pressure Projection (WCSPH-ISPH Hybrid, K = 1)
# ---------------------------------------------------------------------------

@inline _cp_step_dt(::Nothing, dt_fb::T) where {T} = dt_fb
@inline _cp_step_dt(s::_SolveStep, dt_fb::T) where {T} = _cp_step_dt(s.step, dt_fb)
@inline _cp_step_dt(step, ::T) where {T} = T(step_dt(step))

function _ensure_coarse_ppe_workspace!(ppe::PressureProjectionWorkspace{D, T}, grid) where {D, T}
    if !(grid isa CellGrid) && ppe.coarse !== nothing
        return ppe.coarse
    end
    g = grid isa CellGrid ? grid : Array(grid)[1]
    R = Int32(reach(g))
    Rx = Int32(x_reach(g))
    # 1H coarse cells (matching CoarseCPWorkspace): every pair r <= H lies in |dc| <= 1
    # while keeping prolongation jumps small enough for 4 fine PCG sweeps to smooth cleanly.
    shifts = D == 2 ? (_cp_coarse_shift(Rx), _cp_coarse_shift(R)) :
                      (_cp_coarse_shift(Rx), _cp_coarse_shift(R), _cp_coarse_shift(R))
    cdims = ntuple(d -> ((g.dims[d] - Int32(1)) >> shifts[d]) + Int32(1), Val(D))
    if ppe.coarse === nothing || ppe.coarse.dims != cdims || ppe.coarse.shifts != shifts
        ppe.coarse = CoarsePPEWorkspace{D, T}(cdims, shifts)
    end
    return ppe.coarse
end

function _cp_ppe_mark_fs_kernel!(active_out, free_surface_mask, Position, Density, InvDensity, ParticleType,
                                 CellStart, WallCellStart, CellID, gridarg, cell_overflow, SimKernel,
                                 m₀::T, fs_thresh::T, n_active::Int32, step, periodicity,
                                 ::Val{Partitioned}, ::Val{SphClip}, ::Val{FastMath}) where {T, Partitioned, SphClip, FastMath}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if (!Partitioned && Int32(ParticleType[i]) != Int32(Fluid)) ||
                 (free_surface_mask !== nothing && free_surface_mask[i] != UInt8(0))
        active_out[i] = UInt8(0)
        return nothing
    end
    grid = load_grid(gridarg)
    D = length(eltype(Position))
    TP = eltype(eltype(Position))
    (; h⁻¹, H, H⁻¹, H²) = SimKernel
    R = _cp_stencil_reach(grid, periodicity)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    use_clip = SphClip && periodicity === nothing && grid isa CellGrid
    s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
    s_clip = use_clip ? cell_size(grid, H) : zero(T)
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    n_img = _cp_periodic_shift_count(periodicity)
    @inbounds begin
        xi = Position[i]
        Vi = m₀ * _cp_inv_rho(InvDensity, Density, i, T)
        w_sum = Vi * Wᵢⱼ(SimKernel, zero(T))
        min_d2_fs = H²
        WallStart = (Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
        for img in Int32(1):n_img
            active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
            active_img || continue
            xq = xi + shift
            c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
            relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? _rel_finite(relᵢ) : false
            for dz in dz_lo:dz_hi
                δ_dz = δ_ov; r_z² = zero(T); ok_dz = rel_ok
                if use_clip && D == 3
                    δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                    r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                    ok_dz && r_z² > H² && continue
                end
                zoff = dz * ny
                for dy in -R:R
                    rowoff = (dy + zoff) * nx
                    dx_lo = Int32(0); dx_hi = Int32(-1)
                    if use_clip
                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    end
                    j = jlo
                    while j <= jhi
                        if j != i && (Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                            xij = SVector{D, T}(xq - Position[j])
                            r2 = dot(xij, xij)
                            if r2 <= H² && r2 > zero(T)
                                is_fluid_j = Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                                if is_fluid_j && free_surface_mask !== nothing && free_surface_mask[j] != UInt8(0)
                                    min_d2_fs = min(min_d2_fs, r2)
                                end
                                d = r2 * _cp_inv_d(r2, Val(FastMath))
                                w_sum += (m₀ * _cp_inv_rho(InvDensity, Density, j, T)) * Wᵢⱼ(SimKernel, d * h⁻¹)
                            end
                        end
                        j += Int32(1)
                    end
                    if WallStart !== nothing
                        wlo, whi = use_clip ? clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi) : _cp_row_range(periodicity, grid, WallStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                        widx = wlo
                        while widx <= whi
                            xij = SVector{D, T}(xq - Position[widx])
                            r2 = dot(xij, xij)
                            if r2 <= H² && r2 > zero(T)
                                d = r2 * _cp_inv_d(r2, Val(FastMath))
                                w_sum += (m₀ * _cp_inv_rho(InvDensity, Density, widx, T)) * Wᵢⱼ(SimKernel, d * h⁻¹)
                            end
                            widx += Int32(1)
                        end
                    end
                end
            end
        end
        r_fs_lo = T(0.80) * H
        active_out[i] = ((free_surface_mask === nothing || min_d2_fs > r_fs_lo * r_fs_lo) && w_sum >= fs_thresh) ? UInt8(1) : UInt8(0)
    end
    return nothing
end

function _cp_ppe_zero_scalars_kernel!(scalars, step)
    _cp_step_active(step) || return nothing
    if thread_index() == Int32(1)
        @inbounds for s in Int32(1):Int32(8)
            scalars[s] = 0.0
        end
    end
    return nothing
end

function _cp_ppe_coarse_zero_kernel!(r_c, dp_c, d_c, cnt_c, off_c, scalars_c, fine_scalars, nc::Int32, step, ::Val{D}, ::Val{T}) where {D, T}
    _cp_step_active(step) || return nothing
    i = thread_index()
    if i == Int32(1)
        @inbounds for s in Int32(1):Int32(4)
            scalars_c[s] = 0.0
        end
        @inbounds for s in Int32(1):Int32(8)
            fine_scalars[s] = 0.0
        end
    end
    i > nc && return nothing
    nslots = D == 2 ? Int32(8) : Int32(26)
    @inbounds begin
        r_c[i] = zero(T)
        dp_c[i] = zero(T)
        d_c[i] = zero(T)
        cnt_c[i] = zero(T)
        for s in Int32(1):nslots
            off_c[i, s] = zero(T)
        end
    end
    return nothing
end

@inline function _cp_ppe_weight(SimKernel, q::T, xij::SVector{D, T}, d::T, inv_d::T, ViVj::T) where {D, T}
    # Morris-Cummins SPD scalar Laplacian edge weight: a_ij = 2 V_i V_j |∇W_ij| / d_ij
    if has_radial_gradient(SimKernel)
        return T(2) * ViVj * abs(radial_gradient_factor(SimKernel, q, d))
    end
    return T(2) * ViVj * abs(dot(∇Wᵢⱼ(SimKernel, q, xij, d), xij * inv_d)) * inv_d
end

function _cp_ppe_rhs_diag_kernel!(dp_out, r_out, d_out, active, scalars,
                                  r_c, d_c, cnt_c, off_c, cdims, shifts,
                                  Position, Density, InvDensity, Velocity, ParticleType,
                                  CellStart, WallCellStart, CellID, gridarg, cell_overflow, SimKernel,
                                  m₀::T, tau_fixed::T, inv_ell2::T, dt_scale::T, dt_fb::T, n_active::Int32, step, periodicity,
                                  ::Val{Partitioned}, ::Val{HasFS}, ::Val{SphClip},
                                  ::Val{FastMath}, ::Val{CoarseGrid}, WallRowMask = nothing) where {T, Partitioned, HasFS, SphClip, FastMath, CoarseGrid}
    _cp_step_active(step) || return nothing
    i = thread_index()
    D = length(eltype(Position))
    L = D * D
    q_local = 0.0
    cnt_local = 0.0
    if i <= n_active
        @inbounds begin
            is_act = if HasFS
                active[i] != UInt8(0)
            else
                Partitioned || Int32(ParticleType[i]) == Int32(Fluid)
            end
            if !is_act
                active[i] = UInt8(0)
                dp_out[i] = zero(T)
                r_out[i] = zero(T)
                d_out[i] = zero(T)
            else
                grid = load_grid(gridarg)
                TP = eltype(eltype(Position))
                (; h⁻¹, H, H⁻¹, H²) = SimKernel
                R = _cp_stencil_reach(grid, periodicity)
                nx = grid.dims[1]
                ny = D == 3 ? grid.dims[2] : Int32(1)
                dz_lo = D == 3 ? -R : Int32(0)
                dz_hi = D == 3 ? R : Int32(0)
                inv_s = bin_scale(grid, TP(H⁻¹))
                use_clip = SphClip && periodicity === nothing && grid isa CellGrid
                s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
                s_clip = use_clip ? cell_size(grid, H) : zero(T)
                δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
                dt = tau_fixed > zero(T) ? tau_fixed : (dt_scale * _cp_step_dt(step, dt_fb))
                inv_dt = dt > zero(T) ? inv(dt) : zero(T)
                n_img = _cp_periodic_shift_count(periodicity)

                xi = Position[i]
                Vi = m₀ * _cp_inv_rho(InvDensity, Density, i, T)
                Vi_m0 = Vi * m₀
                vi = Velocity[i]
                Bi = zero(SMatrix{D, D, T, L})
                J_raw = zero(SMatrix{D, D, T, L})
                J_visc = zero(SMatrix{D, D, T, L})
                div_sph = zero(T)
                Di = zero(T)
                c0 = CoarseGrid ? _cp_stencil_cell(CellID, i, Int32(1), grid, xi, inv_s) : Int32(0)
                WallStart = (Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
                cci = CoarseGrid ? _cp_coarse_coords(grid, c0, shifts, cdims) : ntuple(_ -> Int32(0), Val(D))
                Ci = CoarseGrid ? _cp_coarse_lin(cci, cdims) : Int32(0)
                dc_loc = zero(T)

                for img in Int32(1):n_img
                    active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
                    active_img || continue
                    xq = xi + shift
                    c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
                    relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
                    rel_ok = use_clip ? _rel_finite(relᵢ) : false
                    for dz in dz_lo:dz_hi
                        δ_dz = δ_ov; r_z² = zero(T); ok_dz = rel_ok
                        if use_clip && D == 3
                            δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                            r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                            ok_dz && r_z² > H² && continue
                        end
                        zoff = dz * ny
                        for dy in -R:R
                            rowoff = (dy + zoff) * nx
                            dx_lo = Int32(0); dx_hi = Int32(-1)
                            if use_clip
                                dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                                dx_lo > dx_hi && continue
                                jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                            else
                                jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                            end
                            j = jlo
                            while j <= jhi
                                if j != i && (Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                                    xij = SVector{D, T}(xq - Position[j])
                                r2 = dot(xij, xij)
                                if r2 <= H² && r2 > zero(T)
                                    inv_d = _cp_inv_d(r2, Val(FastMath))
                                    d = r2 * inv_d
                                    q = d * h⁻¹
                                    inv_ρj = _cp_inv_rho(InvDensity, Density, j, T)
                                    Vj = m₀ * inv_ρj
                                    dv = Velocity[j] - vi
                                    if has_radial_gradient(SimKernel)
                                        rf = radial_gradient_factor(SimKernel, q, d)
                                        g = rf * xij
                                    else
                                        g = ∇Wᵢⱼ(SimKernel, q, xij, d)
                                    end
                                    Bi += -Vj * (xij * g')
                                    J_raw += Vj * (dv * g')
                                    div_sph += Vj * dot(dv, g)
                                    is_fluid_j = Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                                    if is_fluid_j
                                        aij = _cp_ppe_weight(SimKernel, q, xij, d, inv_d, Vi_m0 * inv_ρj)
                                        Di += aij
                                        if CoarseGrid
                                            act_j = !HasFS || active[j] != UInt8(0)
                                            if act_j
                                                cj = _cp_stencil_cell(CellID, j, Int32(1), grid, Position[j], inv_s)
                                                slot = _cp_coarse_slot(cci, _cp_coarse_coords(grid, cj, shifts, cdims))
                                                if slot != Int32(0)
                                                    dc_loc += aij
                                                    lin_slot = Ci + (slot - Int32(1)) * Int32(size(off_c, 1))
                                                    _cp_atomic_add_val!(off_c, lin_slot, aij)
                                                end
                                            else
                                                dc_loc += aij
                                            end
                                        end
                                    end
                                end
                            end
                            j += Int32(1)
                        end
                    end
                end
                if WallStart !== nothing
                    if WallRowMask !== nothing && periodicity === nothing
                        wmask = WallRowMask[c]
                        while wmask != zero(wmask)
                            bit = Int32(trailing_zeros(wmask))
                            wmask &= wmask - one(wmask)
                            row = wall_mask_row(grid, bit)
                            wlo, whi = if use_clip
                                δ_row = (D == 3 && cell_overflow !== nothing) ? load_slab_overflow(cell_overflow, lzᵢ + row.dz, T, Val(false)) : δ_ov
                                r_z², ok_dz = D == 3 ? sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_row, row.dz) : (zero(T), rel_ok)
                                (ok_dz && r_z² > H²) && continue
                                dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_row, row.dy, r_z², ok_dz)
                                dx_lo > dx_hi && continue
                                clipped_row_range(WallStart, c + row.off, dx_lo, dx_hi)
                            else
                                row_range(grid, WallStart, c, row.off)
                            end
                            widx = wlo
                            while widx <= whi
                                xij = SVector{D, T}(xq - Position[widx])
                                r2 = dot(xij, xij)
                                if r2 <= H² && r2 > zero(T)
                                    inv_d = _cp_inv_d(r2, Val(FastMath))
                                    d = r2 * inv_d
                                    q = d * h⁻¹
                                    Vw = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                                    dv = Velocity[widx] - vi
                                    g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xij) : ∇Wᵢⱼ(SimKernel, q, xij, d)
                                    Bi += -Vw * (xij * g')
                                    J_raw += Vw * (dv * g')
                                    div_sph += Vw * dot(dv, g)
                                end
                                widx += Int32(1)
                            end
                        end
                    else
                        for dz in dz_lo:dz_hi
                            δ_dz = δ_ov; r_z² = zero(T); ok_dz = rel_ok
                            if use_clip && D == 3
                                δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                                r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                                ok_dz && r_z² > H² && continue
                            end
                            zoff = dz * ny
                            for dy in -R:R
                                rowoff = (dy + zoff) * nx
                                wlo, whi = if use_clip
                                    dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                                    dx_lo > dx_hi && continue
                                    clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi)
                                else
                                    _cp_row_range(periodicity, grid, WallStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                                end
                                widx = wlo
                                while widx <= whi
                                    xij = SVector{D, T}(xq - Position[widx])
                                    r2 = dot(xij, xij)
                                    if r2 <= H² && r2 > zero(T)
                                        inv_d = _cp_inv_d(r2, Val(FastMath))
                                        d = r2 * inv_d
                                        q = d * h⁻¹
                                        Vw = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                                        dv = Velocity[widx] - vi
                                        g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xij) : ∇Wᵢⱼ(SimKernel, q, xij, d)
                                        Bi += -Vw * (xij * g')
                                        J_raw += Vw * (dv * g')
                                        div_sph += Vw * dot(dv, g)
                                    end
                                    widx += Int32(1)
                                end
                            end
                        end
                    end
                end
                end
                d_min = T(0.05) * Vi * (h⁻¹ * h⁻¹)
                if Di > d_min
                    okB, Binv = _safe_B_inv(Bi)
                    div_v = if okB
                        sum(Binv .* transpose(J_raw))
                    else
                        div_sph
                    end
                    qi = -(m₀ * inv_dt) * div_v
                    m_diag = Vi * inv_ell2
                    reg_sc = inv_ell2 > zero(T) ? zero(T) : (T === Float32 ? T(1e-5) : T(1e-8))
                    active[i] = UInt8(1)
                    dp_out[i] = zero(T)
                    r_out[i] = qi
                    d_out[i] = Di * (one(T) + reg_sc) + m_diag
                    q_local = Float64(qi)
                    cnt_local = 1.0
                    if CoarseGrid
                        _cp_atomic_add_val!(r_c, Ci, qi)
                        _cp_atomic_add_val!(cnt_c, Ci, one(T))
                        dc_tot = dc_loc + m_diag
                        if dc_tot > zero(T)
                            _cp_atomic_add_val!(d_c, Ci, dc_tot)
                        end
                    end
                else
                    active[i] = UInt8(0)
                    dp_out[i] = zero(T)
                    r_out[i] = zero(T)
                    d_out[i] = zero(T)
                end
            end
        end
    end
    _block_atomic_add2_f64!(scalars, Int32(5), q_local, Int32(6), cnt_local)
    return nothing
end

function _cp_ppe_coarse_init_kernel!(r_c, z_c, p_c, d_c, cnt_c, scalars_c, fine_scalars, nc::Int32, step,
                                     ::Val{T}, ::Val{PureNeumann}) where {T, PureNeumann}
    _cp_step_active(step) || return nothing
    i = thread_index()
    rz_local = 0.0
    if i <= nc
        @inbounds begin
            di = d_c[i]
            if di > zero(T)
                reg = T === Float32 ? T(1e-5) : T(1e-8)
                d_reg = di * (one(T) + reg)
                d_c[i] = d_reg
                ri = r_c[i]
                if PureNeumann
                    cnt_tot = fine_scalars[6]
                    q_mean = cnt_tot > 0.0 ? T(fine_scalars[5] / cnt_tot) : zero(T)
                    ri = ri - q_mean * cnt_c[i]
                    r_c[i] = ri
                end
                zi = ri / d_reg
                z_c[i] = zi
                p_c[i] = zi
                rz_local = Float64(ri * zi)
            else
                d_c[i] = zero(T)
                z_c[i] = zero(T)
                p_c[i] = zero(T)
            end
        end
    end
    _block_atomic_add_f64!(scalars_c, Int32(1), rz_local, Val(8))
    return nothing
end

function _cp_ppe_coarse_spmv_kernel!(Ap_c, p_c, d_c, off_c, scalars_c, cdims::NTuple{D, Int32}, nc::Int32,
                                     cur::Int32, nxt::Int32, step, ::Val{T}) where {D, T}
    _cp_step_active(step) || return nothing
    i = thread_index()
    if i == Int32(1)
        @inbounds scalars_c[Int32(1) + nxt] = 0.0
    end
    pAp_local = 0.0
    if i <= nc
        @inbounds begin
            di = d_c[i]
            if di > zero(T)
                pi = p_c[i]
                acc = di * pi
                idx0 = i - Int32(1)
                if D == 2
                    nx_c = cdims[1]; ny_c = cdims[2]
                    cx = idx0 % nx_c; cy = idx0 ÷ nx_c
                    slot = Int32(0)
                    for oy in Int32(-1):Int32(1), ox in Int32(-1):Int32(1)
                        (ox == Int32(0) && oy == Int32(0)) && continue
                        slot += Int32(1)
                        tx = cx + ox; ty = cy + oy
                        if tx >= Int32(0) && tx < nx_c && ty >= Int32(0) && ty < ny_c
                            w = off_c[i, slot]
                            if w > zero(T)
                                j = Int32(1) + tx + nx_c * ty
                                acc -= w * p_c[j]
                            end
                        end
                    end
                else
                    nx_c = cdims[1]; ny_c = cdims[2]; nz_c = cdims[3]
                    cx = idx0 % nx_c; tmp = idx0 ÷ nx_c; cy = tmp % ny_c; cz = tmp ÷ ny_c
                    slot = Int32(0)
                    for oz in Int32(-1):Int32(1), oy in Int32(-1):Int32(1), ox in Int32(-1):Int32(1)
                        (ox == Int32(0) && oy == Int32(0) && oz == Int32(0)) && continue
                        slot += Int32(1)
                        tx = cx + ox; ty = cy + oy; tz = cz + oz
                        if tx >= Int32(0) && tx < nx_c && ty >= Int32(0) && ty < ny_c && tz >= Int32(0) && tz < nz_c
                            w = off_c[i, slot]
                            if w > zero(T)
                                j = Int32(1) + tx + nx_c * (ty + ny_c * tz)
                                acc -= w * p_c[j]
                            end
                        end
                    end
                end
                Ap_c[i] = acc
                pAp_local = Float64(pi * acc)
            else
                Ap_c[i] = zero(T)
            end
        end
    end
    _block_atomic_add_f64!(scalars_c, Int32(3) + cur, pAp_local, Val(8))
    return nothing
end

function _cp_ppe_coarse_update_kernel!(dp_c, r_c, z_c, p_c, Ap_c, d_c, scalars_c, nc::Int32,
                                       cur::Int32, nxt::Int32, step, ::Val{T}, ::Val{IsLast} = Val(false)) where {T, IsLast}
    _cp_step_active(step) || return nothing
    i = thread_index()
    if IsLast
        if i <= nc
            @inbounds if d_c[i] > zero(T)
                rz_cur = scalars_c[Int32(1) + cur]
                pAp_cur = scalars_c[Int32(3) + cur]
                alpha = (pAp_cur > 1e-30 && rz_cur > 1e-30) ? T(rz_cur / pAp_cur) : zero(T)
                dp_c[i] = dp_c[i] + alpha * p_c[i]
            end
        end
        return nothing
    end
    if i == Int32(1)
        @inbounds scalars_c[Int32(3) + nxt] = 0.0
    end
    rz_local = 0.0
    if i <= nc
        @inbounds begin
            di = d_c[i]
            if di > zero(T)
                rz_cur = scalars_c[Int32(1) + cur]
                pAp_cur = scalars_c[Int32(3) + cur]
                alpha = (pAp_cur > 1e-30 && rz_cur > 1e-30) ? T(rz_cur / pAp_cur) : zero(T)
                dp_c[i] = dp_c[i] + alpha * p_c[i]
                ri = r_c[i] - alpha * Ap_c[i]
                zi = ri / di
                r_c[i] = ri
                z_c[i] = zi
                rz_local = Float64(ri * zi)
            end
        end
    end
    _block_atomic_add_f64!(scalars_c, Int32(1) + nxt, rz_local, Val(8))
    return nothing
end

function _cp_ppe_coarse_p_update_kernel!(p_c, z_c, d_c, scalars_c, nc::Int32,
                                         cur::Int32, nxt::Int32, step, ::Val{T}) where {T}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > nc && return nothing
    @inbounds if d_c[i] > zero(T)
        rz_cur = scalars_c[Int32(1) + cur]
        rz_nxt = scalars_c[Int32(1) + nxt]
        beta_cg = (rz_cur > 1e-30 && rz_nxt > 1e-30) ? T(rz_nxt / rz_cur) : zero(T)
        p_c[i] = z_c[i] + beta_cg * p_c[i]
    end
    return nothing
end

# Multi-block cooperative coarse-grid PPE PCG solver: runs init + all coarse PCG
# iterations in ONE kernel launch across all SMs using hardware grid synchronization
# (CUDA.CG.sync). Eliminates ~84 tiny kernel launches per step (including on skipped
# ppe_every steps) and exits early once coarse residual drops below tol_sq * rz0.
function _cp_ppe_coarse_coop_solve_kernel!(dp_c, r_c, z_c, p_c, Ap_c, d_c, cnt_c, off_c,
                                           scalars_c, fine_scalars, cdims::NTuple{D, Int32}, nc::Int32,
                                           coarse_iters::Int32, step, ::Val{T}, ::Val{PureNeumann}) where {D, T, PureNeumann}
    _cp_step_active(step) || return nothing
    g = CUDA.CG.this_grid()
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x

    # Register-resident 2D fast path when every coarse cell maps to its own resident thread (nc <= stride):
    # keeps off_c[i, 1..8], di, inv_di, ri, zi, dpi, pi, qi, wi in registers across all iterations and
    # uses Chronopoulos-Gear PCG (2 grid syncs/iter instead of 3) with early exit at 1e-6 * gamma0.
    if D == 2 && nc <= stride
        nx_c = cdims[1]; ny_c = cdims[2]
        reg = T === Float32 ? T(1e-5) : T(1e-8)
        active_i = false
        di = zero(T); inv_di = zero(T); ri = zero(T); zi = zero(T); dpi = zero(T)
        w1 = zero(T); w2 = zero(T); w3 = zero(T); w4 = zero(T)
        w5 = zero(T); w6 = zero(T); w7 = zero(T); w8 = zero(T)
        @inbounds if tid <= nc
            di_raw = d_c[tid]
            if di_raw > zero(T)
                active_i = true
                di = di_raw * (one(T) + reg)
                inv_di = inv(di)
                ri = r_c[tid]
                if PureNeumann
                    cnt_tot = fine_scalars[6]
                    q_mean = cnt_tot > 0.0 ? T(fine_scalars[5] / cnt_tot) : zero(T)
                    ri = ri - q_mean * cnt_c[tid]
                end
                zi = ri * inv_di
                dpi = dp_c[tid]
                p_c[tid] = zi
                idx0 = tid - Int32(1)
                cx = idx0 % nx_c; cy = idx0 ÷ nx_c
                has_xm = cx > Int32(0); has_xp = cx + Int32(1) < nx_c
                has_ym = cy > Int32(0); has_yp = cy + Int32(1) < ny_c
                w1 = (has_xm & has_ym) ? off_c[tid, Int32(1)] : zero(T)
                w2 = has_ym            ? off_c[tid, Int32(2)] : zero(T)
                w3 = (has_xp & has_ym) ? off_c[tid, Int32(3)] : zero(T)
                w4 = has_xm            ? off_c[tid, Int32(4)] : zero(T)
                w5 = has_xp            ? off_c[tid, Int32(5)] : zero(T)
                w6 = (has_xm & has_yp) ? off_c[tid, Int32(6)] : zero(T)
                w7 = has_yp            ? off_c[tid, Int32(7)] : zero(T)
                w8 = (has_xp & has_yp) ? off_c[tid, Int32(8)] : zero(T)
            else
                p_c[tid] = zero(T)
            end
        end
        CUDA.CG.sync(g)

        wi = zero(T)
        gamma_local = 0.0
        delta_local = 0.0
        @inbounds if active_i
            wi = di * zi
            w1 > zero(T) && (wi -= w1 * p_c[tid - nx_c - Int32(1)])
            w2 > zero(T) && (wi -= w2 * p_c[tid - nx_c])
            w3 > zero(T) && (wi -= w3 * p_c[tid - nx_c + Int32(1)])
            w4 > zero(T) && (wi -= w4 * p_c[tid - Int32(1)])
            w5 > zero(T) && (wi -= w5 * p_c[tid + Int32(1)])
            w6 > zero(T) && (wi -= w6 * p_c[tid + nx_c - Int32(1)])
            w7 > zero(T) && (wi -= w7 * p_c[tid + nx_c])
            w8 > zero(T) && (wi -= w8 * p_c[tid + nx_c + Int32(1)])
            gamma_local = Float64(ri * zi)
            delta_local = Float64(zi * wi)
        end
        _block_atomic_add2_f64!(scalars_c, Int32(1), gamma_local, Int32(3), delta_local, Val(4))
        CUDA.CG.sync(g)

        gamma0 = @inbounds scalars_c[Int32(1)]
        delta_cur = @inbounds scalars_c[Int32(3)]
        (gamma0 > 1e-30 && delta_cur > 1e-30) || return nothing

        gamma_cur = gamma0
        gamma_prev = 0.0
        alpha_prev = 0.0
        pi = zero(T)
        qi = zero(T)
        tol_gamma = 1e-6 * gamma0

        for ck in Int32(1):coarse_iters
            nxt = ck & Int32(1)
            if ck == Int32(1)
                beta = zero(T)
                denom = delta_cur
            else
                beta_f = gamma_cur / gamma_prev
                beta = T(beta_f)
                denom = delta_cur - (beta_f * gamma_cur) / alpha_prev
            end
            denom > 1e-30 || break
            alpha_f = gamma_cur / denom
            alpha = T(alpha_f)
            if active_i
                pi = zi + beta * pi
                dpi = dpi + alpha * pi
            end
            ck == coarse_iters && break
            if tid == Int32(1)
                @inbounds scalars_c[Int32(1) + nxt] = 0.0
                @inbounds scalars_c[Int32(3) + nxt] = 0.0
            end
            if active_i
                qi = wi + beta * qi
                ri = ri - alpha * qi
                zi = ri * inv_di
                @inbounds p_c[tid] = zi
            end
            CUDA.CG.sync(g)

            gamma_local = 0.0
            delta_local = 0.0
            @inbounds if active_i
                wi = di * zi
                w1 > zero(T) && (wi -= w1 * p_c[tid - nx_c - Int32(1)])
                w2 > zero(T) && (wi -= w2 * p_c[tid - nx_c])
                w3 > zero(T) && (wi -= w3 * p_c[tid - nx_c + Int32(1)])
                w4 > zero(T) && (wi -= w4 * p_c[tid - Int32(1)])
                w5 > zero(T) && (wi -= w5 * p_c[tid + Int32(1)])
                w6 > zero(T) && (wi -= w6 * p_c[tid + nx_c - Int32(1)])
                w7 > zero(T) && (wi -= w7 * p_c[tid + nx_c])
                w8 > zero(T) && (wi -= w8 * p_c[tid + nx_c + Int32(1)])
                gamma_local = Float64(ri * zi)
                delta_local = Float64(zi * wi)
            end
            _block_atomic_add2_f64!(scalars_c, Int32(1) + nxt, gamma_local, Int32(3) + nxt, delta_local, Val(4))
            CUDA.CG.sync(g)

            gamma_prev = gamma_cur
            alpha_prev = alpha_f
            gamma_cur = @inbounds scalars_c[Int32(1) + nxt]
            delta_cur = @inbounds scalars_c[Int32(3) + nxt]
            (gamma_cur > tol_gamma && delta_cur > 1e-30) || break
        end
        if active_i
            @inbounds dp_c[tid] = dpi
        end
        return nothing
    end

    # 1) Coarse init: regularize diagonal, subtract Neumann mean if needed, build z_c = p_c = r_c / d_c.
    rz_local = 0.0
    i = tid
    @inbounds while i <= nc
        di = d_c[i]
        if di > zero(T)
            reg = T === Float32 ? T(1e-5) : T(1e-8)
            d_reg = di * (one(T) + reg)
            d_c[i] = d_reg
            ri = r_c[i]
            if PureNeumann
                cnt_tot = fine_scalars[6]
                q_mean = cnt_tot > 0.0 ? T(fine_scalars[5] / cnt_tot) : zero(T)
                ri = ri - q_mean * cnt_c[i]
                r_c[i] = ri
            end
            zi = ri / d_reg
            z_c[i] = zi
            p_c[i] = zi
            rz_local += Float64(ri * zi)
        else
            d_c[i] = zero(T)
            z_c[i] = zero(T)
            p_c[i] = zero(T)
        end
        i += stride
    end
    _block_atomic_add_f64!(scalars_c, Int32(1), rz_local, Val(4))
    CUDA.CG.sync(g)

    rz0 = @inbounds scalars_c[Int32(1)]
    rz0 > 1e-30 || return nothing
    tol_rz = 1e-6 * rz0

    # 2) Coarse PCG loop across all SMs with on-chip grid barriers (exact match to multi-kernel solve).
    for ck in Int32(1):coarse_iters
        cur = (ck - Int32(1)) & Int32(1)
        nxt = ck & Int32(1)
        rz_cur = @inbounds scalars_c[Int32(1) + cur]
        rz_cur > 1e-30 || break
        if tid == Int32(1)
            @inbounds scalars_c[Int32(1) + nxt] = 0.0
        end
        pAp_local = 0.0
        i = tid
        @inbounds while i <= nc
            di = d_c[i]
            if di > zero(T)
                pi = p_c[i]
                acc = di * pi
                idx0 = i - Int32(1)
                if D == 2
                    nx_c = cdims[1]; ny_c = cdims[2]
                    cx = idx0 % nx_c; cy = idx0 ÷ nx_c
                    slot = Int32(0)
                    for oy in Int32(-1):Int32(1), ox in Int32(-1):Int32(1)
                        (ox == Int32(0) && oy == Int32(0)) && continue
                        slot += Int32(1)
                        tx = cx + ox; ty = cy + oy
                        if tx >= Int32(0) && tx < nx_c && ty >= Int32(0) && ty < ny_c
                            w = off_c[i, slot]
                            if w > zero(T)
                                j = Int32(1) + tx + nx_c * ty
                                acc -= w * p_c[j]
                            end
                        end
                    end
                else
                    nx_c = cdims[1]; ny_c = cdims[2]; nz_c = cdims[3]
                    cx = idx0 % nx_c; tmp = idx0 ÷ nx_c; cy = tmp % ny_c; cz = tmp ÷ ny_c
                    slot = Int32(0)
                    for oz in Int32(-1):Int32(1), oy in Int32(-1):Int32(1), ox in Int32(-1):Int32(1)
                        (ox == Int32(0) && oy == Int32(0) && oz == Int32(0)) && continue
                        slot += Int32(1)
                        tx = cx + ox; ty = cy + oy; tz = cz + oz
                        if tx >= Int32(0) && tx < nx_c && ty >= Int32(0) && ty < ny_c && tz >= Int32(0) && tz < nz_c
                            w = off_c[i, slot]
                            if w > zero(T)
                                j = Int32(1) + tx + nx_c * (ty + ny_c * tz)
                                acc -= w * p_c[j]
                            end
                        end
                    end
                end
                Ap_c[i] = acc
                pAp_local += Float64(pi * acc)
            else
                Ap_c[i] = zero(T)
            end
            i += stride
        end
        _block_atomic_add_f64!(scalars_c, Int32(3) + cur, pAp_local, Val(4))
        CUDA.CG.sync(g)

        pAp_cur = @inbounds scalars_c[Int32(3) + cur]
        alpha = pAp_cur > 1e-30 ? T(rz_cur / pAp_cur) : zero(T)
        if ck == coarse_iters
            i = tid
            @inbounds while i <= nc
                if d_c[i] > zero(T)
                    dp_c[i] = dp_c[i] + alpha * p_c[i]
                end
                i += stride
            end
            break
        end
        if tid == Int32(1)
            @inbounds scalars_c[Int32(3) + nxt] = 0.0
        end
        rz_next_local = 0.0
        i = tid
        @inbounds while i <= nc
            di = d_c[i]
            if di > zero(T)
                dp_c[i] = dp_c[i] + alpha * p_c[i]
                ri = r_c[i] - alpha * Ap_c[i]
                zi = ri / di
                r_c[i] = ri
                z_c[i] = zi
                rz_next_local += Float64(ri * zi)
            end
            i += stride
        end
        _block_atomic_add_f64!(scalars_c, Int32(1) + nxt, rz_next_local, Val(4))
        CUDA.CG.sync(g)

        rz_nxt = @inbounds scalars_c[Int32(1) + nxt]
        rz_nxt > tol_rz || break
        beta_cg = T(rz_nxt / rz_cur)
        i = tid
        @inbounds while i <= nc
            if d_c[i] > zero(T)
                p_c[i] = z_c[i] + beta_cg * p_c[i]
            end
            i += stride
        end
        CUDA.CG.sync(g)
    end
    return nothing
end

function _cp_ppe_coarse_prolong_kernel!(dp_fine, p_fine, r_fine, dp_c, active, fine_scalars,
                                        Position, Density, InvDensity, CellID, gridarg, SimKernel, cdims, shifts, n_active::Int32, step,
                                        ::Val{T}, ::Val{PureNeumann}) where {T, PureNeumann}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if active[i] != UInt8(0)
        grid = load_grid(gridarg)
        TP = eltype(eltype(Position))
        inv_s = bin_scale(grid, TP(SimKernel.H⁻¹))
        c = _cp_stencil_cell(CellID, i, Int32(1), grid, Position[i], inv_s)
        Ci = _cp_coarse_lin(_cp_coarse_coords(grid, c, shifts, cdims), cdims)
        val = dp_c[Ci]
        dp_fine[i] = val
        # Pre-scale p_fine[i] = inv_rho[i] * val so _cp_ppe_spmv_kernel! never loads InvDensity[j] or active[j].
        p_fine[i] = val * _cp_inv_rho(InvDensity, Density, i, T)
        if PureNeumann
            cnt_tot = fine_scalars[6]
            q_mean = cnt_tot > 0.0 ? T(fine_scalars[5] / cnt_tot) : zero(T)
            r_fine[i] = r_fine[i] - q_mean
        end
    else
        dp_fine[i] = zero(T)
        p_fine[i] = zero(T)
    end
    return nothing
end

function _cp_ppe_fine_init_kernel!(r_io, p_out, Ap_in, d_in, active, scalars,
                                   Density, InvDensity, n_active::Int32, step,
                                   ::Val{T}, ::Val{PureNeumann}, ::Val{FromCoarse}) where {T, PureNeumann, FromCoarse}
    _cp_step_active(step) || return nothing
    i = thread_index()
    rz_local = 0.0
    if i <= n_active
        @inbounds if active[i] != UInt8(0) && d_in[i] > zero(T)
            ri = if FromCoarse
                r_io[i] - Ap_in[i]
            elseif PureNeumann
                cnt_tot = scalars[6]
                q_mean = cnt_tot > 0.0 ? T(scalars[5] / cnt_tot) : zero(T)
                r_io[i] - q_mean
            else
                r_io[i]
            end
            r_io[i] = ri
            zi = ri / d_in[i]
            p_out[i] = zi * _cp_inv_rho(InvDensity, Density, i, T)
            rz_local = Float64(ri * zi)
        else
            p_out[i] = zero(T)
        end
    end
    _block_atomic_add_f64!(scalars, Int32(1), rz_local, Val(8))
    return nothing
end

function _cp_ppe_spmv_kernel!(Ap_out, p_in, d_in, active, scalars,
                              Position, Density, InvDensity, ParticleType,
                              CellStart, CellID, gridarg, cell_overflow, SimKernel,
                              m₀::T, n_active::Int32, cur::Int32, nxt::Int32, step, periodicity,
                              ::Val{Partitioned}, ::Val{SphClip}, ::Val{FastMath}) where {T, Partitioned, SphClip, FastMath}
    _cp_step_active(step) || return nothing
    i = thread_index()
    if i == Int32(1)
        @inbounds scalars[Int32(1) + nxt] = 0.0
    end
    D = length(eltype(Position))
    pAp_local = 0.0
    if i <= n_active
        @inbounds if active[i] == UInt8(0)
            Ap_out[i] = zero(T)
        else
            grid = load_grid(gridarg)
            TP = eltype(eltype(Position))
            (; h⁻¹, H, H⁻¹, H²) = SimKernel
            R = _cp_stencil_reach(grid, periodicity)
            nx = grid.dims[1]
            ny = D == 3 ? grid.dims[2] : Int32(1)
            dz_lo = D == 3 ? -R : Int32(0)
            dz_hi = D == 3 ? R : Int32(0)
            inv_s = bin_scale(grid, TP(H⁻¹))
            use_clip = SphClip && periodicity === nothing && grid isa CellGrid
            s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
            s_clip = use_clip ? cell_size(grid, H) : zero(T)
            δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
            n_img = _cp_periodic_shift_count(periodicity)
            xi = Position[i]
            Vi_m0 = (m₀ * _cp_inv_rho(InvDensity, Density, i, T)) * m₀
            # p_in stores pre-scaled inv_rho[j] * p[j] (zero for inactive j); recover unscaled pi once.
            pi = p_in[i] * Density[i]
            hoist_wend_ppe = SimKernel isa SPHKernelInstance{<:WendlandC2}
            acc = hoist_wend_ppe ? zero(T) : (d_in[i] * pi)
            for img in Int32(1):n_img
                active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
                active_img || continue
                xq = xi + shift
                c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
                relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
                rel_ok = use_clip ? _rel_finite(relᵢ) : false
                for dz in dz_lo:dz_hi
                    δ_dz = δ_ov; r_z² = zero(T); ok_dz = rel_ok
                    if use_clip && D == 3
                        δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                        r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                        ok_dz && r_z² > H² && continue
                    end
                    zoff = dz * ny
                    for dy in -R:R
                        rowoff = (dy + zoff) * nx
                        if use_clip
                            dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                            dx_lo > dx_hi && continue
                            jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                        else
                            jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                        end
                        j = jlo
                        while j <= jhi
                            if j != i && (Partitioned || Int32(ParticleType[j]) == Int32(Fluid))
                                xij = SVector{D, T}(xq - Position[j])
                                r2 = dot(xij, xij)
                                if r2 <= H² && r2 > zero(T)
                                    if hoist_wend_ppe
                                        u = T(2) - sqrt(r2) * h⁻¹
                                        acc += (u * u * u) * p_in[j]
                                    else
                                        inv_d = _cp_inv_d(r2, Val(FastMath))
                                        d = r2 * inv_d
                                        aij = _cp_ppe_weight(SimKernel, d * h⁻¹, xij, d, inv_d, Vi_m0)
                                        acc -= aij * p_in[j]
                                    end
                                end
                            end
                            j += Int32(1)
                        end
                    end
                end
            end
            if hoist_wend_ppe
                acc = d_in[i] * pi - (T(2) * Vi_m0 * abs(SimKernel.αD_grad)) * acc
            end
            Ap_out[i] = acc
            pAp_local = Float64(pi * acc)
        end
    end
    _block_atomic_add_f64!(scalars, Int32(3) + cur, pAp_local)
    return nothing
end

function _cp_ppe_update_kernel!(dp, r, p, Ap_z, d_in, active, scalars,
                                Density, InvDensity, n_active::Int32,
                                cur::Int32, nxt::Int32, step, ::Val{T}, ::Val{IsLast} = Val(false),
                                ::Val{PureNeumann} = Val(false)) where {T, IsLast, PureNeumann}
    _cp_step_active(step) || return nothing
    i = thread_index()
    if IsLast
        sum_w_dp = 0.0
        sum_w = 0.0
        if i <= n_active
            @inbounds if active[i] != UInt8(0)
                dp_new = dp[i]
                if d_in[i] > zero(T)
                    rz_cur = scalars[Int32(1) + cur]
                    pAp_cur = scalars[Int32(3) + cur]
                    alpha = (pAp_cur > 1e-30 && rz_cur > 1e-30) ? T(rz_cur / pAp_cur) : zero(T)
                    dp_new = dp_new + alpha * (p[i] * Density[i])
                    dp[i] = dp_new
                end
                if PureNeumann
                    inv_ρ = Float64(_cp_inv_rho(InvDensity, Density, i, T))
                    w = inv_ρ * inv_ρ
                    sum_w_dp = w * Float64(dp_new)
                    sum_w = w
                end
            end
        end
        if PureNeumann
            _block_atomic_add2_f64!(scalars, Int32(7), sum_w_dp, Int32(8), sum_w, Val(8))
        end
        return nothing
    end
    if i == Int32(1)
        @inbounds scalars[Int32(3) + nxt] = 0.0
    end
    rz_local = 0.0
    if i <= n_active
        @inbounds if active[i] != UInt8(0) && d_in[i] > zero(T)
            rz_cur = scalars[Int32(1) + cur]
            pAp_cur = scalars[Int32(3) + cur]
            alpha = (pAp_cur > 1e-30 && rz_cur > 1e-30) ? T(rz_cur / pAp_cur) : zero(T)
            dp[i] = dp[i] + alpha * (p[i] * Density[i])
            ri = r[i] - alpha * Ap_z[i]
            zi = ri / d_in[i]
            r[i] = ri
            Ap_z[i] = zi
            rz_local = Float64(ri * zi)
        end
    end
    _block_atomic_add_f64!(scalars, Int32(1) + nxt, rz_local, Val(8))
    return nothing
end

function _cp_ppe_p_update_kernel!(p, z, active, scalars, Density, InvDensity, n_active::Int32,
                                  cur::Int32, nxt::Int32, step, ::Val{T}) where {T}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if active[i] != UInt8(0)
        rz_cur = scalars[Int32(1) + cur]
        rz_nxt = scalars[Int32(1) + nxt]
        beta_cg = (rz_cur > 1e-30 && rz_nxt > 1e-30) ? T(rz_nxt / rz_cur) : zero(T)
        p[i] = z[i] * _cp_inv_rho(InvDensity, Density, i, T) + beta_cg * p[i]
    end
    return nothing
end

@inline function _cp_ppe_spmv_row(i::Int32, p_in, d_in, Position, Density, InvDensity, ParticleType,
                                  CellStart, CellID, grid, cell_overflow, SimKernel,
                                  m₀::T, periodicity, ::Val{Partitioned}, ::Val{SphClip}, ::Val{FastMath}) where {T, Partitioned, SphClip, FastMath}
    D = length(eltype(Position))
    TP = eltype(eltype(Position))
    (; h⁻¹, H, H⁻¹, H²) = SimKernel
    R = _cp_stencil_reach(grid, periodicity)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    use_clip = SphClip && periodicity === nothing && grid isa CellGrid
    s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
    s_clip = use_clip ? cell_size(grid, H) : zero(T)
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    n_img = _cp_periodic_shift_count(periodicity)
    @inbounds begin
        xi = Position[i]
        Vi_m0 = (m₀ * _cp_inv_rho(InvDensity, Density, i, T)) * m₀
        pi = p_in[i] * Density[i]
        hoist_wend_ppe = SimKernel isa SPHKernelInstance{<:WendlandC2}
        acc = hoist_wend_ppe ? zero(T) : (d_in[i] * pi)
        for img in Int32(1):n_img
            active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
            active_img || continue
            xq = xi + shift
            c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
            relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? _rel_finite(relᵢ) : false
            for dz in dz_lo:dz_hi
                δ_dz = δ_ov; r_z² = zero(T); ok_dz = rel_ok
                if use_clip && D == 3
                    δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                    r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                    ok_dz && r_z² > H² && continue
                end
                zoff = dz * ny
                for dy in -R:R
                    rowoff = (dy + zoff) * nx
                    if use_clip
                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    end
                    j = jlo
                    while j <= jhi
                        if j != i && (Partitioned || Int32(ParticleType[j]) == Int32(Fluid))
                            xij = SVector{D, T}(xq - Position[j])
                            r2 = dot(xij, xij)
                            if r2 <= H² && r2 > zero(T)
                                if hoist_wend_ppe
                                    u = T(2) - sqrt(r2) * h⁻¹
                                    acc += (u * u * u) * p_in[j]
                                else
                                    inv_d = _cp_inv_d(r2, Val(FastMath))
                                    d = r2 * inv_d
                                    aij = _cp_ppe_weight(SimKernel, d * h⁻¹, xij, d, inv_d, Vi_m0)
                                    acc -= aij * p_in[j]
                                end
                            end
                        end
                        j += Int32(1)
                    end
                end
            end
        end
        if hoist_wend_ppe
            acc = d_in[i] * pi - (T(2) * Vi_m0 * abs(SimKernel.αD_grad)) * acc
        end
        return pi, acc
    end
end

# Cooperative persistent fine-grid Helmholtz PPE PCG solver:
# fuses coarse prolongation + residual refresh + fine_init + all fine_iters PCG sweeps +
# PureNeumann mean reduction into ONE cooperative kernel launch across all SMs.
function _cp_ppe_fine_coop_solve_kernel!(dp, r, p, Ap, d_in, active, scalars,
                                         dp_c, cdims, shifts,
                                         Position, Density, InvDensity, ParticleType,
                                         CellStart, CellID, gridarg, cell_overflow, SimKernel,
                                         m₀::T, n_active::Int32, fine_iters::Int32, step, periodicity,
                                         ::Val{Partitioned}, ::Val{SphClip}, ::Val{FastMath},
                                         ::Val{FromCoarse}, ::Val{SolveNeumann}, ::Val{PureNeumann}) where {T, Partitioned, SphClip, FastMath, FromCoarse, SolveNeumann, PureNeumann}
    _cp_step_active(step) || return nothing
    g = CUDA.CG.this_grid()
    tid = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    stride = gridDim().x * blockDim().x
    grid = load_grid(gridarg)
    TP = eltype(eltype(Position))

    # 1) Prolongation + residual refresh + fine init
    if FromCoarse
        inv_s = bin_scale(grid, TP(SimKernel.H⁻¹))
        q_mean = zero(T)
        if SolveNeumann
            cnt_tot = @inbounds scalars[6]
            q_mean = cnt_tot > 0.0 ? T(@inbounds(scalars[5]) / cnt_tot) : zero(T)
        end
        i = tid
        @inbounds while i <= n_active
            if active[i] != UInt8(0)
                c = _cp_stencil_cell(CellID, i, Int32(1), grid, Position[i], inv_s)
                Ci = _cp_coarse_lin(_cp_coarse_coords(grid, c, shifts, cdims), cdims)
                val = dp_c[Ci]
                dp[i] = val
                p[i] = val * _cp_inv_rho(InvDensity, Density, i, T)
                if SolveNeumann
                    r[i] = r[i] - q_mean
                end
            else
                dp[i] = zero(T)
                p[i] = zero(T)
            end
            i += stride
        end
        if fine_iters == Int32(0)
            if PureNeumann
                sum_w_dp = 0.0
                sum_w = 0.0
                i = tid
                @inbounds while i <= n_active
                    if active[i] != UInt8(0)
                        inv_ρ = Float64(_cp_inv_rho(InvDensity, Density, i, T))
                        w = inv_ρ * inv_ρ
                        sum_w_dp += w * Float64(dp[i])
                        sum_w += w
                    end
                    i += stride
                end
                _block_atomic_add2_f64!(scalars, Int32(7), sum_w_dp, Int32(8), sum_w, Val(4))
            end
            return nothing
        end
        if tid == Int32(1)
            @inbounds scalars[Int32(1)] = 0.0
            @inbounds scalars[Int32(3)] = 0.0
        end
        CUDA.CG.sync(g)

        # Refresh fine residual r <- r - L(P dp_c) and build scaled initial search direction in Ap.
        rz_local = 0.0
        i = tid
        @inbounds while i <= n_active
            if active[i] != UInt8(0) && d_in[i] > zero(T)
                _, acc = _cp_ppe_spmv_row(i, p, d_in, Position, Density, InvDensity, ParticleType,
                    CellStart, CellID, grid, cell_overflow, SimKernel, m₀, periodicity,
                    Val(Partitioned), Val(SphClip), Val(FastMath))
                ri = r[i] - acc
                r[i] = ri
                zi = ri / d_in[i]
                Ap[i] = zi * _cp_inv_rho(InvDensity, Density, i, T)
                rz_local += Float64(ri * zi)
            else
                Ap[i] = zero(T)
            end
            i += stride
        end
        _block_atomic_add_f64!(scalars, Int32(1), rz_local, Val(4))
        CUDA.CG.sync(g)

        i = tid
        @inbounds while i <= n_active
            p[i] = Ap[i]
            i += stride
        end
        CUDA.CG.sync(g)
    else
        if tid == Int32(1)
            @inbounds scalars[Int32(1)] = 0.0
            @inbounds scalars[Int32(3)] = 0.0
        end
        q_mean = zero(T)
        if SolveNeumann
            cnt_tot = @inbounds scalars[6]
            q_mean = cnt_tot > 0.0 ? T(@inbounds(scalars[5]) / cnt_tot) : zero(T)
        end
        rz_local = 0.0
        i = tid
        @inbounds while i <= n_active
            if active[i] != UInt8(0) && d_in[i] > zero(T)
                ri = SolveNeumann ? (r[i] - q_mean) : r[i]
                r[i] = ri
                zi = ri / d_in[i]
                p[i] = zi * _cp_inv_rho(InvDensity, Density, i, T)
                rz_local += Float64(ri * zi)
            else
                p[i] = zero(T)
            end
            i += stride
        end
        _block_atomic_add_f64!(scalars, Int32(1), rz_local, Val(4))
        CUDA.CG.sync(g)
    end

    # 2) Fine PCG loop
    for k in Int32(1):fine_iters
        cur = (k - Int32(1)) & Int32(1)
        nxt = k & Int32(1)
        if tid == Int32(1)
            @inbounds scalars[Int32(1) + nxt] = 0.0
        end
        pAp_local = 0.0
        i = tid
        @inbounds while i <= n_active
            if active[i] != UInt8(0)
                pi, acc = _cp_ppe_spmv_row(i, p, d_in, Position, Density, InvDensity, ParticleType,
                    CellStart, CellID, grid, cell_overflow, SimKernel, m₀, periodicity,
                    Val(Partitioned), Val(SphClip), Val(FastMath))
                if k < fine_iters
                    Ap[i] = acc
                end
                pAp_local += Float64(pi * acc)
            elseif k < fine_iters
                Ap[i] = zero(T)
            end
            i += stride
        end
        _block_atomic_add_f64!(scalars, Int32(3) + cur, pAp_local, Val(4))
        CUDA.CG.sync(g)

        rz_cur = @inbounds scalars[Int32(1) + cur]
        pAp_cur = @inbounds scalars[Int32(3) + cur]
        alpha = (pAp_cur > 1e-30 && rz_cur > 1e-30) ? T(rz_cur / pAp_cur) : zero(T)

        if k == fine_iters
            sum_w_dp = 0.0
            sum_w = 0.0
            i = tid
            @inbounds while i <= n_active
                if active[i] != UInt8(0)
                    dp_new = dp[i]
                    if d_in[i] > zero(T)
                        dp_new = dp_new + alpha * (p[i] * Density[i])
                        dp[i] = dp_new
                    end
                    if PureNeumann
                        inv_ρ = Float64(_cp_inv_rho(InvDensity, Density, i, T))
                        w = inv_ρ * inv_ρ
                        sum_w_dp += w * Float64(dp_new)
                        sum_w += w
                    end
                end
                i += stride
            end
            if PureNeumann
                _block_atomic_add2_f64!(scalars, Int32(7), sum_w_dp, Int32(8), sum_w, Val(4))
            end
            break
        end

        if tid == Int32(1)
            @inbounds scalars[Int32(3) + nxt] = 0.0
        end
        rz_local = 0.0
        i = tid
        @inbounds while i <= n_active
            if active[i] != UInt8(0) && d_in[i] > zero(T)
                dp[i] = dp[i] + alpha * (p[i] * Density[i])
                ri = r[i] - alpha * Ap[i]
                zi = ri / d_in[i]
                r[i] = ri
                Ap[i] = zi
                rz_local += Float64(ri * zi)
            end
            i += stride
        end
        _block_atomic_add_f64!(scalars, Int32(1) + nxt, rz_local, Val(4))
        CUDA.CG.sync(g)

        rz_nxt = @inbounds scalars[Int32(1) + nxt]
        beta_cg = (rz_cur > 1e-30 && rz_nxt > 1e-30) ? T(rz_nxt / rz_cur) : zero(T)
        i = tid
        @inbounds while i <= n_active
            if active[i] != UInt8(0)
                p[i] = Ap[i] * _cp_inv_rho(InvDensity, Density, i, T) + beta_cg * p[i]
            end
            i += stride
        end
        CUDA.CG.sync(g)
    end
    return nothing
end

function _cp_ppe_mean_kernel!(dp, Density, InvDensity, active, scalars, n_active::Int32, step, ::Val{T}) where {T}
    _cp_step_active(step) || return nothing
    i = thread_index()
    sum_w_dp = 0.0
    sum_w = 0.0
    if i <= n_active
        @inbounds if active[i] != UInt8(0)
            inv_ρ = Float64(_cp_inv_rho(InvDensity, Density, i, T))
            w = inv_ρ * inv_ρ
            sum_w_dp = w * Float64(dp[i])
            sum_w = w
        end
    end
    _block_atomic_add2_f64!(scalars, Int32(7), sum_w_dp, Int32(8), sum_w, Val(8))
    return nothing
end

@inline function _cp_helmholtz_gains(omega::T, step_ratio::T, ::Val{Critical}) where {T, Critical}
    density_gain = min(one(T), omega * step_ratio)
    if Critical
        # In the linearized acoustic equations at k*ell = 1, the density
        # feedback raises the squared frequency by (1 + omega/2). Normalize
        # the velocity damping so the modal damping ratio is omega/2.
        velocity_gain = min(one(T), T(2) * omega * sqrt(one(T) + omega / T(2)) * step_ratio)
        return density_gain, velocity_gain
    end
    return density_gain, density_gain
end

# Exact ISPH 1st-order renormalized difference velocity projection:
#   Δv_i = -ω (Δt / ρ_i) B_i^{-1} ∑_{j ∈ Fluid} V_j (δp_j - δp_i) ∇_i W_ij
# Homogeneous Neumann δp_w = δp_i at solid/moving walls removes wall terms from
# the pressure-difference gradient. With consistent SalihBC, complete the corresponding
# normal moment so an affine tangential pressure correction remains consistent.
function _cp_ppe_apply_kernel!(Velocity, drho_out, dp, active, scalars,
                               Position, Density, InvDensity, ParticleType,
                               CellStart, WallCellStart, CellID, boundary_data, gridarg, cell_overflow, SimKernel,
                               m₀::T, c₀::T, ρ₀::T, omega::T, tau_fixed::T, dt_scale::T, dt_fb::T, n_active::Int32, step, periodicity,
                               ::Val{Partitioned}, ::Val{PureNeumann}, ::Val{SphClip}, ::Val{FastMath},
                               ::Val{ConsistentWall}, WallRowMask = nothing) where {T, Partitioned, PureNeumann, SphClip, FastMath, ConsistentWall}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if active[i] == UInt8(0)
        drho_out[i] = zero(T)
        return nothing
    end
    grid = load_grid(gridarg)
    D = length(eltype(Position))
    L = D * D
    TP = eltype(eltype(Position))
    (; h⁻¹, H, H⁻¹, H²) = SimKernel
    R = _cp_stencil_reach(grid, periodicity)
    nx = grid.dims[1]
    ny = D == 3 ? grid.dims[2] : Int32(1)
    dz_lo = D == 3 ? -R : Int32(0)
    dz_hi = D == 3 ? R : Int32(0)
    inv_s = bin_scale(grid, TP(H⁻¹))
    use_clip = SphClip && periodicity === nothing && grid isa CellGrid
    s_cell = use_clip ? cell_size(grid, TP(H)) : zero(TP)
    s_clip = use_clip ? cell_size(grid, H) : zero(T)
    δ_ov = use_clip ? load_cell_overflow(cell_overflow, T) : zero(T)
    n_img = _cp_periodic_shift_count(periodicity)
    @inbounds begin
        dt_step = dt_scale * _cp_step_dt(step, dt_fb)
        use_helm = tau_fixed > zero(T)
        dt = use_helm ? tau_fixed : dt_step
        # Retain the existing density feedback and use the normalized
        # velocity gain for SalihBC. Unscreened Poisson uses the same gain
        # for both fields as before.
        density_gain, velocity_gain = if use_helm
            _cp_helmholtz_gains(omega, dt_step / tau_fixed, Val(ConsistentWall))
        else
            gain = min(one(T), omega)
            gain, gain
        end
        dp_mean = (PureNeumann && scalars[8] > 0.0) ? T(scalars[7] / scalars[8]) : zero(T)
        dpi = dp[i] - dp_mean
        xi = Position[i]
        inv_ρi = _cp_inv_rho(InvDensity, Density, i, T)
        gp_diff = zero(SVector{D, T})
        Bi = zero(SMatrix{D, D, T, L})
        WallStart = (Partitioned && WallCellStart !== nothing) ? resolve_wall_cell_start(WallCellStart, grid) : nothing
        for img in Int32(1):n_img
            active_img, shift = _cp_periodic_shift(xi, TP(H), periodicity, img)
            active_img || continue
            xq = xi + shift
            c = _cp_stencil_cell(CellID, i, img, grid, xq, inv_s)
            relᵢ, lzᵢ = use_clip ? _cp_pair_rel_and_lz(xq, c, grid, s_cell, T) : (zero(SVector{D, T}), Int32(0))
            rel_ok = use_clip ? _rel_finite(relᵢ) : false
            for dz in dz_lo:dz_hi
                δ_dz = δ_ov; r_z² = zero(T); ok_dz = rel_ok
                if use_clip && D == 3
                    δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                    r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                    ok_dz && r_z² > H² && continue
                end
                zoff = dz * ny
                for dy in -R:R
                    rowoff = (dy + zoff) * nx
                    dx_lo = Int32(0); dx_hi = Int32(-1)
                    if use_clip
                        dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                        dx_lo > dx_hi && continue
                        jlo, jhi = clipped_row_range(CellStart, c + rowoff, dx_lo, dx_hi)
                    else
                        jlo, jhi = _cp_row_range(periodicity, grid, CellStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                    end
                    j = jlo
                    while j <= jhi
                        if j != i && (Partitioned || Int32(ParticleType[j]) != Int32(Frozen))
                            xij = SVector{D, T}(xq - Position[j])
                            r2 = dot(xij, xij)
                            if r2 <= H² && r2 > zero(T)
                                inv_d = _cp_inv_d(r2, Val(FastMath))
                                d = r2 * inv_d
                                q = d * h⁻¹
                                Vj = m₀ * _cp_inv_rho(InvDensity, Density, j, T)
                                g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xij) : ∇Wᵢⱼ(SimKernel, q, xij, d)
                                is_fluid_j = Partitioned || Int32(ParticleType[j]) == Int32(Fluid)
                                if is_fluid_j
                                    Bi += -Vj * (xij * g')
                                    dpj = active[j] != UInt8(0) ? (dp[j] - dp_mean) : zero(T)
                                    gp_diff += (Vj * (dpj - dpi)) * g
                                elseif ConsistentWall
                                    Bi += _cp_neumann_wall_moment(boundary_data, j, xij, g, Vj)
                                else
                                    Bi += -Vj * (xij * g')
                                end
                            end
                        end
                        j += Int32(1)
                    end
                end
            end
            if WallStart !== nothing
                if WallRowMask !== nothing && periodicity === nothing
                    wmask = WallRowMask[c]
                    while wmask != zero(wmask)
                        bit = Int32(trailing_zeros(wmask))
                        wmask &= wmask - one(wmask)
                        row = wall_mask_row(grid, bit)
                        wlo, whi = if use_clip
                            δ_row = (D == 3 && cell_overflow !== nothing) ? load_slab_overflow(cell_overflow, lzᵢ + row.dz, T, Val(false)) : δ_ov
                            r_z², ok_dz = D == 3 ? sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_row, row.dz) : (zero(T), rel_ok)
                            (ok_dz && r_z² > H²) && continue
                            dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_row, row.dy, r_z², ok_dz)
                            dx_lo > dx_hi && continue
                            clipped_row_range(WallStart, c + row.off, dx_lo, dx_hi)
                        else
                            row_range(grid, WallStart, c, row.off)
                        end
                        widx = wlo
                        while widx <= whi
                            xij = SVector{D, T}(xq - Position[widx])
                            r2 = dot(xij, xij)
                            if r2 <= H² && r2 > zero(T)
                                inv_d = _cp_inv_d(r2, Val(FastMath))
                                d = r2 * inv_d
                                q = d * h⁻¹
                                Vw = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                                g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xij) : ∇Wᵢⱼ(SimKernel, q, xij, d)
                                Bi += ConsistentWall ? _cp_neumann_wall_moment(boundary_data, widx, xij, g, Vw) :
                                    -Vw * (xij * g')
                            end
                            widx += Int32(1)
                        end
                    end
                else
                    for dz in dz_lo:dz_hi
                        δ_dz = δ_ov; r_z² = zero(T); ok_dz = rel_ok
                        if use_clip && D == 3
                            δ_dz = cell_overflow === nothing ? zero(T) : load_slab_overflow(cell_overflow, lzᵢ + dz, T, Val(false))
                            r_z², ok_dz = sph_clip_dz_r2(relᵢ, rel_ok, s_clip, H, δ_dz, dz)
                            ok_dz && r_z² > H² && continue
                        end
                        zoff = dz * ny
                        for dy in -R:R
                            rowoff = (dy + zoff) * nx
                            wlo, whi = if use_clip
                                dx_lo, dx_hi = sph_clip_row_xbounds(grid, relᵢ, rel_ok, s_clip, H, H², H⁻¹, δ_dz, dy, r_z², ok_dz)
                                dx_lo > dx_hi && continue
                                clipped_row_range(WallStart, c + rowoff, dx_lo, dx_hi)
                            else
                                _cp_row_range(periodicity, grid, WallStart, c, rowoff, xq, dy, dz, cell_overflow, H)
                            end
                            widx = wlo
                            while widx <= whi
                                xij = SVector{D, T}(xq - Position[widx])
                                r2 = dot(xij, xij)
                                if r2 <= H² && r2 > zero(T)
                                    inv_d = _cp_inv_d(r2, Val(FastMath))
                                    d = r2 * inv_d
                                    q = d * h⁻¹
                                    Vw = m₀ * _cp_inv_rho(InvDensity, Density, widx, T)
                                    g = has_radial_gradient(SimKernel) ? (radial_gradient_factor(SimKernel, q, d) * xij) : ∇Wᵢⱼ(SimKernel, q, xij, d)
                                    Bi += ConsistentWall ? _cp_neumann_wall_moment(boundary_data, widx, xij, g, Vw) :
                                        -Vw * (xij * g')
                                end
                                widx += Int32(1)
                            end
                        end
                    end
                end
            end
        end
        okB, Binv = _safe_B_inv(Bi)
        grad_dp = okB ? (Binv * gp_diff) : gp_diff
        dv = -(velocity_gain * dt * inv_ρi) * grad_dp
        dv_max = T(0.05) * c₀
        dv2 = dot(dv, dv)
        if dv2 > dv_max * dv_max
            dv = dv * (dv_max / sqrt(dv2))
        end
        Velocity[i] = Velocity[i] + dv
        max_drho = T(0.05) * ρ₀
        drho_out[i] = clamp(density_gain * dpi / (c₀ * c₀), -max_drho, max_drho)
    end
    return nothing
end

function _cp_ppe_commit_density_kernel!(Density, InvDensity, Pressure, vel_rho, Velocity, drho_in, active,
                                        c₀::T, ρ₀::T, ρ₀⁻¹::T, p_bg::T, n_active::Int32, step) where {T}
    _cp_step_active(step) || return nothing
    i = thread_index()
    i > n_active && return nothing
    @inbounds if active[i] != UInt8(0)
        ρ_new = Density[i] + drho_in[i]
        Density[i] = ρ_new
        if InvDensity !== nothing
            InvDensity[i] = inv(ρ_new)
        end
        p_new = (Pressure !== nothing || vel_rho isa AbstractVector{<:VelRhoP}) ?
            EquationOfStateGamma7(ρ_new, c₀, ρ₀, ρ₀⁻¹, p_bg) : zero(T)
        if Pressure !== nothing
            Pressure[i] = p_new
        end
        if vel_rho !== nothing
            store_vel_rho_p!(vel_rho, i, Velocity[i], ρ_new, p_new)
        end
    end
    return nothing
end

"""
    launch_conservative_pressure_projection!(state, Position, Velocity, Density, ParticleType,
                                             CellStart, WallCellStart, grid, SimKernel, SimConstants, n_fluid;
                                             free_surface_mask = nothing, boundary_data = nothing,
                                             InvDensity = nothing, Pressure = nothing,
                                             vel_rho = nothing, cell_overflow = nothing,
                                             spherical_row_clip = Val(false), GroupMarker = nothing,
                                             floating = nothing, step = nothing, dt = 0.0)

Run the optional ISPH-style weakly-compressible post-step scalar pressure projection
(`pressure_projection > 0`). Solves the Morris–Cummins scalar PPE for `δp` from
`tr(B_i^{-1} ∇v_i)` with optional 2-level cell-aggregate Galerkin coarse grid to damp
tank-scale acoustic waves. It updates fluid velocities with a renormalized
pressure-difference gradient and updates densities using the mean-subtracted
pressure correction in closed domains. With `salih_consistent_operators = true`, the normal part of the
wall moment completes the homogeneous-Neumann pressure gradient, and the
Helmholtz velocity gain accounts for the density feedback.
"""
function launch_conservative_pressure_projection!(state::ConservativePressureState{D, T},
                                                  Position, Velocity, Density, ParticleType,
                                                  CellStart, WallCellStart, grid, SimKernel, SimConstants, n_fluid;
                                                  free_surface_mask = nothing,
                                                  boundary_data = nothing,
                                                  InvDensity = nothing,
                                                  Pressure = nothing,
                                                  vel_rho = nothing,
                                                  CellID = nothing,
                                                  WallRowMask = nothing,
                                                  cell_overflow = nothing,
                                                  spherical_row_clip::Val = Val(false),
                                                  GroupMarker = nothing,
                                                  floating = nothing,
                                                  step = nothing,
                                                  dt::Real = 0.0,
                                                  periodicity = nothing) where {D, T}
    (; cfg, ws) = state
    consistent_wall = Val(cfg.salih_consistent_operators && hasproperty(boundary_data, :wall_normals))
    omega = cfg.pressure_projection
    (omega <= zero(T) || ws.ppe === nothing) && return nothing
    ppe = ws.ppe
    partitioned = WallCellStart !== nothing && n_fluid !== nothing
    n_active = Int32(partitioned ? n_fluid : length(Position))
    n_active <= Int32(0) && return nothing
    part_val = Val(partitioned)
    has_fs = cfg.free_surface_threshold > zero(T) || free_surface_mask !== nothing
    pure_neumann = !has_fs
    proj_step = (step !== nothing && cfg.pressure_projection_every > 1) ?
        _SolveStep(step, Int32(cfg.pressure_projection_every)) : step
    m₀ = T(SimConstants.m₀)
    c₀ = T(SimConstants.c₀)
    ρ₀ = T(SimConstants.ρ₀)
    ρ₀⁻¹ = inv(ρ₀)
    p_bg = T(SimConstants.BackgroundPressure)
    dt_fb = T(dt)
    fm_val = Val(T === Float32)
    blocks = cld(Int(n_active), _CP_THREADS)
    vec_blocks = cld(Int(n_active), _CP_VEC_THREADS)

    if has_fs
        use_self_fs = free_surface_mask === nothing && cfg.free_surface_threshold > zero(T) && !isempty(ws.fs_skin)
        eff_fs_mask = use_self_fs ? ws.fs_skin : free_surface_mask
        if use_self_fs
            @cuda threads=_CP_THREADS blocks=blocks fastmath=(T === Float32) _cp_detect_fs_skin_kernel!(
                ws.fs_skin, Position, Density, InvDensity, ParticleType,
                CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
                m₀, cfg.free_surface_threshold, n_active, proj_step, periodicity, part_val, spherical_row_clip, fm_val)
        end
        @cuda threads=_CP_THREADS blocks=blocks fastmath=(T === Float32) _cp_ppe_mark_fs_kernel!(
            ppe.active, eff_fs_mask, Position, Density, InvDensity, ParticleType,
            CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
            m₀, cfg.free_surface_threshold, n_active, proj_step, periodicity, part_val, spherical_row_clip, fm_val)
    end

    use_coarse = cfg.pressure_projection_coarse && periodicity === nothing && _cp_is_dense_cellgrid(grid)
    cws = use_coarse ? _ensure_coarse_ppe_workspace!(ppe, grid) : nothing
    r_c_arg = cws === nothing ? nothing : cws.r_c
    d_c_arg = cws === nothing ? nothing : cws.d_c
    cnt_c_arg = cws === nothing ? nothing : cws.cnt_c
    off_c_arg = cws === nothing ? nothing : cws.off_c
    cdims_arg = cws === nothing ? nothing : cws.dims
    shifts_arg = cws === nothing ? nothing : cws.shifts

    dt_scale = T(cfg.pressure_projection_every)
    use_screen = isfinite(cfg.pressure_projection_screen) && c₀ > zero(T)
    ell_screen = use_screen ? (cfg.pressure_projection_screen * T(SimKernel.h)) : zero(T)
    tau_fixed = use_screen ? (ell_screen / c₀) : zero(T)
    inv_ell2 = use_screen ? inv(ell_screen * ell_screen) : zero(T)
    # Helmholtz screening removes the constant nullspace from the linear solve, while
    # volume-neutral mean subtraction on δρ still preserves exact global fluid volume.
    solve_neumann = pure_neumann && !use_screen
    if use_coarse
        nc = cws.n_coarse
        cblocks = cld(Int(nc), _CP_VEC_THREADS)
        @cuda threads=_CP_VEC_THREADS blocks=cblocks _cp_ppe_coarse_zero_kernel!(
            cws.r_c, cws.dp_c, cws.d_c, cws.cnt_c, cws.off_c, cws.scalars_c, ppe.scalars, nc, proj_step, Val(D), Val(T))
    else
        @cuda threads=1 blocks=1 _cp_ppe_zero_scalars_kernel!(ppe.scalars, proj_step)
    end

    @cuda threads=_CP_THREADS blocks=blocks fastmath=(T === Float32) _cp_ppe_rhs_diag_kernel!(
        ppe.dp, ppe.r, ppe.d, ppe.active, ppe.scalars,
        r_c_arg, d_c_arg, cnt_c_arg, off_c_arg, cdims_arg, shifts_arg,
        Position, Density, InvDensity, Velocity, ParticleType,
        CellStart, WallCellStart, CellID, grid, cell_overflow, SimKernel,
        m₀, tau_fixed, inv_ell2, dt_scale, dt_fb, n_active, proj_step, periodicity, part_val, Val(has_fs), spherical_row_clip, fm_val, Val(use_coarse), WallRowMask)

    if use_coarse
        nc = cws.n_coarse
        cblocks = cld(Int(nc), _CP_VEC_THREADS)
        coarse_iters = 28
        if CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH) == 1
            coop_threads = _CP_THREADS
            k_coop = @cuda launch=false fastmath=(T === Float32) _cp_ppe_coarse_coop_solve_kernel!(
                cws.dp_c, cws.r_c, cws.z_c, cws.p_c, cws.Ap_c, cws.d_c, cws.cnt_c, cws.off_c,
                cws.scalars_c, ppe.scalars, cws.dims, nc, Int32(coarse_iters), proj_step, Val(T), Val(solve_neumann))
            sms = CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            max_coop_blocks = sms * CUDA.active_blocks(k_coop.fun, coop_threads)
            if max_coop_blocks >= 1
                coop_blocks = max(1, min(max_coop_blocks, cld(Int(nc), coop_threads)))
                k_coop(cws.dp_c, cws.r_c, cws.z_c, cws.p_c, cws.Ap_c, cws.d_c, cws.cnt_c, cws.off_c,
                    cws.scalars_c, ppe.scalars, cws.dims, nc, Int32(coarse_iters), proj_step, Val(T), Val(solve_neumann);
                    threads = coop_threads, blocks = coop_blocks, cooperative = true)
            else
                @cuda threads=_CP_VEC_THREADS blocks=cblocks _cp_ppe_coarse_init_kernel!(
                    cws.r_c, cws.z_c, cws.p_c, cws.d_c, cws.cnt_c, cws.scalars_c, ppe.scalars, nc, proj_step, Val(T), Val(solve_neumann))
                for ck in 1:coarse_iters
                    ccur = Int32((ck - 1) & 1)
                    cnxt = Int32(ck & 1)
                    @cuda threads=_CP_VEC_THREADS blocks=cblocks fastmath=(T === Float32) _cp_ppe_coarse_spmv_kernel!(
                        cws.Ap_c, cws.p_c, cws.d_c, cws.off_c, cws.scalars_c, cws.dims, nc, ccur, cnxt, proj_step, Val(T))
                    @cuda threads=_CP_VEC_THREADS blocks=cblocks fastmath=(T === Float32) _cp_ppe_coarse_update_kernel!(
                        cws.dp_c, cws.r_c, cws.z_c, cws.p_c, cws.Ap_c, cws.d_c, cws.scalars_c, nc, ccur, cnxt, proj_step, Val(T), Val(ck == coarse_iters))
                    if ck < coarse_iters
                        @cuda threads=_CP_VEC_THREADS blocks=cblocks fastmath=(T === Float32) _cp_ppe_coarse_p_update_kernel!(
                            cws.p_c, cws.z_c, cws.d_c, cws.scalars_c, nc, ccur, cnxt, proj_step, Val(T))
                    end
                end
            end
        else
            @cuda threads=_CP_VEC_THREADS blocks=cblocks _cp_ppe_coarse_init_kernel!(
                cws.r_c, cws.z_c, cws.p_c, cws.d_c, cws.cnt_c, cws.scalars_c, ppe.scalars, nc, proj_step, Val(T), Val(solve_neumann))
            for ck in 1:coarse_iters
                ccur = Int32((ck - 1) & 1)
                cnxt = Int32(ck & 1)
                @cuda threads=_CP_VEC_THREADS blocks=cblocks fastmath=(T === Float32) _cp_ppe_coarse_spmv_kernel!(
                    cws.Ap_c, cws.p_c, cws.d_c, cws.off_c, cws.scalars_c, cws.dims, nc, ccur, cnxt, proj_step, Val(T))
                @cuda threads=_CP_VEC_THREADS blocks=cblocks fastmath=(T === Float32) _cp_ppe_coarse_update_kernel!(
                    cws.dp_c, cws.r_c, cws.z_c, cws.p_c, cws.Ap_c, cws.d_c, cws.scalars_c, nc, ccur, cnxt, proj_step, Val(T), Val(ck == coarse_iters))
                if ck < coarse_iters
                    @cuda threads=_CP_VEC_THREADS blocks=cblocks fastmath=(T === Float32) _cp_ppe_coarse_p_update_kernel!(
                        cws.p_c, cws.z_c, cws.d_c, cws.scalars_c, nc, ccur, cnxt, proj_step, Val(T))
                end
            end
        end
    end

    fine_iters = cfg.pressure_projection_iterations
    used_fine_coop = false
    if CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH) == 1
        dp_c_arg = cws === nothing ? nothing : cws.dp_c
        k_pcoop = @cuda launch=false fastmath=(T === Float32) _cp_ppe_fine_coop_solve_kernel!(
            ppe.dp, ppe.r, ppe.p, ppe.Ap, ppe.d, ppe.active, ppe.scalars,
            dp_c_arg, cdims_arg, shifts_arg,
            Position, Density, InvDensity, ParticleType,
            CellStart, CellID, grid, cell_overflow, SimKernel,
            m₀, n_active, Int32(fine_iters), proj_step, periodicity,
            part_val, spherical_row_clip, fm_val, Val(use_coarse), Val(solve_neumann), Val(pure_neumann))
        sms = CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
        max_pblocks = sms * CUDA.active_blocks(k_pcoop.fun, _CP_THREADS)
        if max_pblocks >= 1
            pblocks = max(1, min(max_pblocks, blocks))
            k_pcoop(ppe.dp, ppe.r, ppe.p, ppe.Ap, ppe.d, ppe.active, ppe.scalars,
                dp_c_arg, cdims_arg, shifts_arg,
                Position, Density, InvDensity, ParticleType,
                CellStart, CellID, grid, cell_overflow, SimKernel,
                m₀, n_active, Int32(fine_iters), proj_step, periodicity,
                part_val, spherical_row_clip, fm_val, Val(use_coarse), Val(solve_neumann), Val(pure_neumann);
                threads = _CP_THREADS, blocks = pblocks, cooperative = true)
            used_fine_coop = true
        end
    end
    if !used_fine_coop
        if use_coarse
            @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_ppe_coarse_prolong_kernel!(
                ppe.dp, ppe.p, ppe.r, cws.dp_c, ppe.active, ppe.scalars,
                Position, Density, InvDensity, CellID, grid, SimKernel, cws.dims, cws.shifts, n_active, proj_step, Val(T), Val(solve_neumann))
            if fine_iters > 0
                # Refresh fine residual r <- r - L (P dp_c); cur=1, nxt=0 zeroes scalars[1] before init!
                @cuda threads=_CP_THREADS blocks=blocks fastmath=(T === Float32) _cp_ppe_spmv_kernel!(
                    ppe.Ap, ppe.p, ppe.d, ppe.active, ppe.scalars,
                    Position, Density, InvDensity, ParticleType, CellStart, CellID, grid, cell_overflow, SimKernel,
                    m₀, n_active, Int32(1), Int32(0), proj_step, periodicity, part_val, spherical_row_clip, fm_val)
                @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_ppe_fine_init_kernel!(
                    ppe.r, ppe.p, ppe.Ap, ppe.d, ppe.active, ppe.scalars, Density, InvDensity, n_active, proj_step, Val(T), Val(solve_neumann), Val(true))
            end
        else
            @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_ppe_fine_init_kernel!(
                ppe.r, ppe.p, ppe.Ap, ppe.d, ppe.active, ppe.scalars, Density, InvDensity, n_active, proj_step, Val(T), Val(solve_neumann), Val(false))
        end

        for k in 1:fine_iters
            cur = Int32((k - 1) & 1)
            nxt = Int32(k & 1)
            @cuda threads=_CP_THREADS blocks=blocks fastmath=(T === Float32) _cp_ppe_spmv_kernel!(
                ppe.Ap, ppe.p, ppe.d, ppe.active, ppe.scalars,
                Position, Density, InvDensity, ParticleType, CellStart, CellID, grid, cell_overflow, SimKernel,
                m₀, n_active, cur, nxt, proj_step, periodicity, part_val, spherical_row_clip, fm_val)
            @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=(T === Float32) _cp_ppe_update_kernel!(
                ppe.dp, ppe.r, ppe.p, ppe.Ap, ppe.d, ppe.active, ppe.scalars, Density, InvDensity, n_active, cur, nxt, proj_step, Val(T), Val(k == fine_iters), Val(pure_neumann))
            if k < fine_iters
                @cuda threads=_CP_VEC_THREADS blocks=vec_blocks fastmath=(T === Float32) _cp_ppe_p_update_kernel!(
                    ppe.p, ppe.Ap, ppe.active, ppe.scalars, Density, InvDensity, n_active, cur, nxt, proj_step, Val(T))
            end
        end

        if pure_neumann && fine_iters == 0
            @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_ppe_mean_kernel!(
                ppe.dp, Density, InvDensity, ppe.active, ppe.scalars, n_active, proj_step, Val(T))
        end
    end

    @cuda threads=_CP_THREADS blocks=blocks fastmath=(T === Float32) _cp_ppe_apply_kernel!(
        Velocity, ppe.Ap, ppe.dp, ppe.active, ppe.scalars,
        Position, Density, InvDensity, ParticleType, CellStart, WallCellStart, CellID, boundary_data, grid, cell_overflow, SimKernel,
        m₀, c₀, ρ₀, omega, tau_fixed, dt_scale, dt_fb, n_active, proj_step, periodicity, part_val, Val(pure_neumann), spherical_row_clip, fm_val, consistent_wall, WallRowMask)

    @cuda threads=_CP_VEC_THREADS blocks=vec_blocks _cp_ppe_commit_density_kernel!(
        Density, InvDensity, Pressure, vel_rho, Velocity, ppe.Ap, ppe.active,
        c₀, ρ₀, ρ₀⁻¹, p_bg, n_active, proj_step)
    return nothing
end

"""
    conservative_pressure_reference(positions, densities, pressures, kernel, m₀, cfg;
                                    velocities = nothing, c₀ = 0.0)

Pure-CPU O(N²) reference implementation of the strictly-central 1st-order
conservative force projection (plus optional `K = 1` pairwise-conservative
continuity projection and zero-shear bulk divergence damping) for unit testing
and GPU parity verification.
Returns `(acc, lam, r)` (or `(acc, drho, lam, r)` when `velocities !== nothing`).
"""
function conservative_pressure_reference(positions::AbstractVector{SVector{D, T}},
                                         densities::AbstractVector{T},
                                         pressures::AbstractVector{T},
                                         kernel, m₀::T, cfg::ConservativePressure;
                                         velocities = nothing, c₀::Real = zero(T)) where {D, T}
    n = length(positions)
    L = D * D
    S = (D * (D + 1)) ÷ 2
    (; h, h⁻¹, H²) = kernel
    r = zeros(SVector{D, T}, n)
    z = zeros(SVector{D, T}, n)
    p = zeros(SVector{D, T}, n)
    lam = zeros(SVector{D, T}, n)
    Ap = zeros(SVector{D, T}, n)
    dmat = zeros(SVector{S, T}, n)
    dinv = zeros(SVector{S, T}, n)
    F_sph = zeros(SVector{D, T}, n)
    drho_sph = velocities === nothing ? nothing : zeros(T, n)
    apply_rho = velocities !== nothing && cfg.apply_to_density
    use_bulk = velocities !== nothing && cfg.bulk_viscosity > zero(cfg.bulk_viscosity) && c₀ > 0
    mu = zeros(T, apply_rho ? n : 0)
    r_mu = zeros(T, apply_rho ? n : 0)
    z_mu = zeros(T, apply_rho ? n : 0)
    p_mu = zeros(T, apply_rho ? n : 0)
    Ap_mu = zeros(T, apply_rho ? n : 0)
    d_mu = zeros(T, apply_rho ? n : 0)
    p_bulk = zeros(T, use_bulk ? n : 0)
    binv_arr = zeros(SMatrix{D, D, T, L}, use_bulk ? n : 0)
    active = falses(n)
    fs_thresh = T(cfg.free_surface_threshold)
    beta = T(cfg.max_correction_ratio)
    bulk_visc = T(cfg.bulk_viscosity)
    c0_t = T(c₀)
    w0 = Wᵢⱼ(kernel, zero(T))

    for i in 1:n
        Vi = m₀ / densities[i]
        pi = pressures[i]
        w_sum = Vi * w0
        fsph = zero(SVector{D, T})
        gp_diff = zero(SVector{D, T})
        Bi = zero(SMatrix{D, D, T, L})
        Di = zero(SMatrix{D, D, T, L})
        J_raw = zero(SMatrix{D, D, T, L})
        dri_sph = zero(T)
        for j in 1:n
            i == j && continue
            xij = positions[i] - positions[j]
            r2 = dot(xij, xij)
            if r2 <= H² && r2 > zero(T)
                d = sqrt(r2)
                q = d * h⁻¹
                Vj = m₀ / densities[j]
                pj = pressures[j]
                g = ∇Wᵢⱼ(kernel, q, xij, d)
                Asph = (Vi * Vj) * g
                e = xij / d
                fsph -= (pi + pj) * Asph
                gp_diff += (Vj * (pj - pi)) * g
                Bi += -Vj * (xij * g')
                Di += abs(dot(Asph, e)) * (e * e')
                if velocities !== nothing
                    dri_sph += Vj * dot(velocities[i] - velocities[j], g)
                    J_raw += Vj * ((velocities[j] - velocities[i]) * g')
                end
                if fs_thresh > zero(T)
                    w_sum += Vj * Wᵢⱼ(kernel, q)
                end
            end
        end
        F_sph[i] = fsph
        if drho_sph !== nothing
            drho_sph[i] = densities[i] * dri_sph
        end
        si = if fs_thresh <= zero(T)
            one(T)
        elseif w_sum <= fs_thresh
            zero(T)
        else
            t = clamp((w_sum - fs_thresh) / T(0.10), zero(T), one(T))
            t * t * (T(3) - T(2) * t)
        end
        okB, Binv = si > zero(T) ? _safe_B_inv(Bi) : (false, zero(SMatrix{D, D, T, L}))
        okD, Dreg, Dinv_i = okB ? _reg_sym_inv(Di) : (false, zero(SVector{S, T}), zero(SVector{S, T}))
        if okD
            F_corr = -Vi * (Binv * gp_diff)
            r[i] = si * (F_corr - fsph)
            active[i] = true
            dmat[i] = Dreg
            dinv[i] = Dinv_i
            if apply_rho || use_bulk
                div_corr = zero(T)
                for d_idx in 1:D, k_idx in 1:D
                    div_corr += Binv[d_idx, k_idx] * J_raw[k_idx, d_idx]
                end
                if apply_rho
                    r_mu[i] = si * Vi * (-div_corr - dri_sph)
                end
                if use_bulk
                    p_bulk[i] = -(si * bulk_visc * densities[i] * c0_t * h) * div_corr
                    binv_arr[i] = si * Binv
                end
            end
        end
    end

    # Pass 2: scalar K=1 diagonal setup + PCG initialization (Stokes bulk force is applied directly as pair pressure)
    rz = 0.0
    rz_mu = 0.0
    for i in 1:n
        active[i] || continue
        Vi = m₀ / densities[i]
        zi = _sym_mul(dinv[i], r[i])
        z[i] = zi
        p[i] = zi
        rz += Float64(dot(r[i], zi))
        if apply_rho
            D_sc = zero(T)
            for j in 1:n
                (i == j || !active[j]) && continue
                xij = positions[i] - positions[j]
                r2 = dot(xij, xij)
                if r2 <= H² && r2 > zero(T)
                    d = sqrt(r2)
                    e = xij / d
                    D_sc += abs((Vi * (m₀ / densities[j])) * dot(∇Wᵢⱼ(kernel, d * h⁻¹, xij, d), e))
                end
            end
            if D_sc > zero(T)
                reg_sc = T === Float32 ? T(1e-5) : T(1e-7)
                d_mu[i] = D_sc * (one(T) + reg_sc)
                z_mu[i] = r_mu[i] / d_mu[i]
                p_mu[i] = z_mu[i]
                rz_mu += Float64(r_mu[i] * z_mu[i])
            end
        end
    end

    for k in 1:cfg.iterations
        pAp = 0.0
        pAp_mu = 0.0
        for i in 1:n
            if !active[i]
                Ap[i] = zero(SVector{D, T})
                apply_rho && (Ap_mu[i] = zero(T))
                continue
            end
            Vi = m₀ / densities[i]
            accL = _sym_mul(dmat[i], p[i])
            acc_mu = apply_rho ? d_mu[i] * p_mu[i] : zero(T)
            for j in 1:n
                (i == j || !active[j]) && continue
                xij = positions[i] - positions[j]
                r2 = dot(xij, xij)
                if r2 <= H² && r2 > zero(T)
                    d = sqrt(r2)
                    q = d * h⁻¹
                    Vj = m₀ / densities[j]
                    e = xij / d
                    wij = abs((Vi * Vj) * dot(∇Wᵢⱼ(kernel, q, xij, d), e))
                    accL -= (wij * dot(e, p[j])) * e
                    if apply_rho
                        acc_mu -= wij * p_mu[j]
                    end
                end
            end
            Ap[i] = accL
            pAp += Float64(dot(p[i], accL))
            if apply_rho
                Ap_mu[i] = acc_mu
                pAp_mu += Float64(p_mu[i] * acc_mu)
            end
        end
        alpha = (pAp > 1e-30 && rz > 1e-30) ? T(rz / pAp) : zero(T)
        alpha_m = (apply_rho && pAp_mu > 1e-30 && rz_mu > 1e-30) ? T(rz_mu / pAp_mu) : zero(T)
        rz_nxt = 0.0
        rz_mu_nxt = 0.0
        for i in 1:n
            active[i] || continue
            lam[i] = lam[i] + alpha * p[i]
            ri_new = r[i] - alpha * Ap[i]
            zi_new = _sym_mul(dinv[i], ri_new)
            r[i] = ri_new
            z[i] = zi_new
            rz_nxt += Float64(dot(ri_new, zi_new))
            if apply_rho && d_mu[i] > zero(T)
                mu[i] = mu[i] + alpha_m * p_mu[i]
                rm_new = r_mu[i] - alpha_m * Ap_mu[i]
                zm_new = rm_new / d_mu[i]
                r_mu[i] = rm_new
                z_mu[i] = zm_new
                rz_mu_nxt += Float64(rm_new * zm_new)
            end
        end
        if k < cfg.iterations
            beta_cg = (rz > 1e-30 && rz_nxt > 1e-30) ? T(rz_nxt / rz) : zero(T)
            beta_m = (apply_rho && rz_mu > 1e-30 && rz_mu_nxt > 1e-30) ? T(rz_mu_nxt / rz_mu) : zero(T)
            for i in 1:n
                active[i] || continue
                p[i] = z[i] + beta_cg * p[i]
                if apply_rho && d_mu[i] > zero(T)
                    p_mu[i] = z_mu[i] + beta_m * p_mu[i]
                end
            end
        end
        rz = rz_nxt
        rz_mu = rz_mu_nxt
    end

    acc = zeros(SVector{D, T}, n)
    drho = drho_sph === nothing ? nothing : copy(drho_sph)
    for i in 1:n
        Vi = m₀ / densities[i]
        pi = pressures[i]
        li = lam[i]
        mui = apply_rho ? mu[i] : zero(T)
        df = zero(SVector{D, T})
        dQ = zero(T)
        for j in 1:n
            i == j && continue
            (active[i] || active[j]) || continue
            xij = positions[i] - positions[j]
            r2 = dot(xij, xij)
            if r2 <= H² && r2 > zero(T)
                d = sqrt(r2)
                q = d * h⁻¹
                Vj = m₀ / densities[j]
                e = xij / d
                wij = abs((Vi * Vj) * dot(∇Wᵢⱼ(kernel, q, xij, d), e))
                df_mag = wij * dot(li - lam[j], e)
                if isfinite(beta)
                    lim = beta * abs(pi + pressures[j]) * wij
                    df_mag = clamp(df_mag, -lim, lim)
                end
                df += df_mag * e
                if use_bulk
                    df -= (Vi * Vj * (p_bulk[i] + p_bulk[j])) * ∇Wᵢⱼ(kernel, q, xij, d)
                end
                if apply_rho && active[i] && active[j]
                    dQ += wij * (mui - mu[j])
                end
            end
        end
        acc[i] = (F_sph[i] + df) / m₀
        if apply_rho
            drho[i] += (densities[i] / Vi) * dQ
        end
    end
    return drho === nothing ? (acc, lam, r) : (acc, drho, lam, r)
end

end
