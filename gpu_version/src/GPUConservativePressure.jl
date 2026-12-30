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
                     VecF16, VecF16View, SymMatF16, SymMatF16_2D, SymMatF16View,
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

mutable struct ConservativePressureWorkspace{D, T, S, L, DM <: AbstractVector{SVector{S, T}}, SV <: AbstractVector{SVector{D, T}}}
    lambda::CuVector{SVector{D, T}}
    r::CuVector{SVector{D, T}}
    p::CuVector{SVector{D, T}}
    Ap::CuVector{SVector{D, T}}     # shared between SpMV output Ap, preconditioned residual z, and ALE dm_dt
    dmat::DM                        # regularized diagonal block; D^{-1} computed on the fly via _sym_inv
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
    # Optional zero-shear 1st-order bulk divergence damping buffer (empty when bulk_viscosity == 0)
    p_bulk::CuVector{T}
    # Optional 1st-order variational adjoint viscous stress tensor tau_k = mu_k*(G_k+G_k^T)*B_k^{-T} (fluid + wall)
    tau::CuVector{SMatrix{D, D, T, L}}
    # Optional 1st-order velocity gradient G_k = J_k*B_k^{-1} for 4th-order conservative high-pass velocity filter
    vel_grad::CuVector{SMatrix{D, D, T, L}}
    # Optional Transport-Velocity / Variable-Mass Conservative ALE buffers
    shift_vel::SV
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
    # compiling unfused kernels.
    prefer_fused::Bool
    # Tracks whether fluid-only partitioned workspaces have completed the initial reorder.
    partitioned_order_ready::Bool
    # True when `p` aliases the fluid slice `1:n_fluid` of `gpu.scratch.Position` and must
    # refresh its non-owning pointer after `gpu.Position` <-> `gpu.scratch.Position` swaps.
    p_aliases_pos_scratch::Bool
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
                                             reorder_scratch = nothing,
                                             p_scratch = nothing,
                                             quantized::Bool = false,
                                             dmat_scale::Real = 1.0f0) where {D, T}
    S = (D * (D + 1)) ÷ 2
    L = D * D
    n_i = Int(n)
    n_fs = free_surface ? n_i : 0
    n_mu = apply_to_density ? n_i : 0
    n_bk = bulk_viscosity ? n_i : 0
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
    active_scratch_buf = nothing
    fs_skin_next_buf = nothing
    if reorder_scratch !== nothing && n_i > 0
        raw_u8 = reinterpret(UInt8, reorder_scratch)
        off = Ref(0)
        p_bytes = n_i * sizeof(SVector{D, T})
        aux_bytes = n_i + n_fs
        if p_bytes <= length(raw_u8) && p_bytes >= aux_bytes
            p_buf = _cp_take_scratch_slice!(raw_u8, off, SVector{D, T}, n_i)
            active_scratch_buf = _cp_take_scratch_slice!(raw_u8, off, UInt8, n_i)
            n_fs > 0 && (fs_skin_next_buf = _cp_take_scratch_slice!(raw_u8, off, UInt8, n_fs))
        else
            active_scratch_buf = _cp_take_scratch_slice!(raw_u8, off, UInt8, n_i)
            n_fs > 0 && (fs_skin_next_buf = _cp_take_scratch_slice!(raw_u8, off, UInt8, n_fs))
            p_buf = _cp_take_scratch_slice!(raw_u8, off, SVector{D, T}, n_i)
        end
    end
    p_aliases_pos = false
    if p_buf === nothing && p_scratch !== nothing && n_i > 0 &&
       length(p_scratch) * sizeof(eltype(p_scratch)) >= n_i * sizeof(SVector{D, T})
        p_buf = unsafe_wrap(CuArray, CuPtr{SVector{D, T}}(pointer(p_scratch)), n_i; own = false)
        p_aliases_pos = true
    end
    p_vec = p_buf === nothing ? CUDA.zeros(SVector{D, T}, n_i) : p_buf
    active_scratch_vec = active_scratch_buf === nothing ? CUDA.zeros(UInt8, n_i) : active_scratch_buf
    fs_skin_next_vec = n_fs == 0 ? CUDA.zeros(UInt8, 0) :
        (fs_skin_next_buf === nothing ? CUDA.zeros(UInt8, n_fs) : fs_skin_next_buf)

    Ap_vec = CUDA.zeros(SVector{D, T}, n_i)
    dm_dt_vec = n_pm == 0 ? CUDA.zeros(T, 0) : view(reinterpret(T, Ap_vec), 1:n_pm)

    mixed = (mixed_precision && T === Float64) ? MixedF32CPWorkspace{D, S}(n_i; apply_to_density, n_total = Int(n_total)) : nothing
    ppe = pressure_projection ? PressureProjectionWorkspace{D, T}(n_i) : nothing
    use_q16_dmat = quantized && T === Float32 && !velocity_filter && n_i > 0
    d_scale = Float32(dmat_scale)
    d_scale = (isfinite(d_scale) && d_scale > 0.0f0) ? d_scale : 1.0f0
    dmat_vec = if use_q16_dmat
        S == 3 ? SymMatF16View{3, CuVector{SymMatF16_2D}}(CUDA.zeros(SymMatF16_2D, n_i), d_scale, inv(d_scale)) :
                 SymMatF16View{S, CuVector{SymMatF16{S}}}(CUDA.zeros(SymMatF16{S}, n_i), d_scale, inv(d_scale))
    else
        CUDA.zeros(SVector{S, T}, n_i)
    end
    shift_vel_vec = (quantized && T === Float32 && n_sv > 0) ? VecF16View(CUDA.zeros(VecF16{D}, n_sv)) : CUDA.zeros(SVector{D, T}, n_sv)
    return ConservativePressureWorkspace{D, T, S, L, typeof(dmat_vec), typeof(shift_vel_vec)}(
        CUDA.zeros(SVector{D, T}, n_i),
        r_buf,
        p_vec,
        Ap_vec,
        dmat_vec,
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
        CUDA.zeros(SMatrix{D, D, T, L}, n_tv),
        CUDA.zeros(SMatrix{D, D, T, L}, n_vg),
        shift_vel_vec,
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
        p_aliases_pos,
        nothing,
        mixed,
        ppe,
        0,
    )
end

struct ConservativePressureState{D, T, S, L, W <: ConservativePressureWorkspace{D, T, S, L}}
    cfg::ConservativePressure{T}
    ws::W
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
                                   prefer_fused::Bool = false,
                                   r_scratch = nothing,
                                   reorder_scratch = nothing,
                                   p_scratch = nothing,
                                   quantized::Bool = false,
                                   dmat_scale::Real = 1.0f0) where {D, T}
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
        reorder_scratch = reorder_scratch,
        p_scratch = p_scratch,
        quantized = quantized,
        dmat_scale = dmat_scale)
    S = (D * (D + 1)) ÷ 2
    L = D * D
    return ConservativePressureState{D, T, S, L, typeof(ws)}(cfg_t, ws)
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
@inline _cp_inv_d(r2::T, ::Val{FM}) where {T, FM} = one(T) / CUDA.sqrt(r2)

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
        return ViVj * scale * (s * s * CUDA.sqrt(s)) * inv_d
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

include("GPUConservativePressureKernels.jl")
include("GPUConservativePressureLaunch.jl")
include("GPUConservativePressurePPE.jl")

end
