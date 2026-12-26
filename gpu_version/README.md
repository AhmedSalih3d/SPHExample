# SPHExampleGPU – CUDA version of SPHExample

`gpu_version/` is a copy of `src/` ported to NVIDIA GPUs with
[CUDA.jl](https://github.com/JuliaGPU/CUDA.jl). It is a self contained Julia
package (`SPHExampleGPU`) with the same public API as the CPU package: the
example scripts only differ in `using SPHExampleGPU` instead of
`using SPHExample`. All physics (Wendland/cubic kernels, artificial, laminar
and laminar+SPS viscosity, all density diffusion models, dynamic and mDBC
boundary conditions, particle shifting, prescribed motion of bodies) is
supported in 2D and 3D, in `Float64` or `Float32`.

A single simulation runs on one CUDA device by default, or across two NVIDIA
GPUs via `SimDualGPU = true` / `:auto` / `:virtual` / `DualGPU(...)` (or
`GPUDualGPU = :auto` on `SimulationMetaData`) with full physics support across
all WCSPH/ISPH integrators, boundary modes, floating/rigid bodies, open
boundaries, periodicity, conservative pressure, divergence cleaning, and
variable resolution (see the [dual-GPU simulation guide](docs/dual_gpu_simulation.md),
[3D Dual-GPU DamBreak example](example/DualGPUDamBreak3D.jl), and
[paired Single vs. Dual-GPU benchmark](benchmark/dual_gpu.jl)).

## Default timestep criterion

Ordinary GPU symplectic and single-neighbor simulations now use a neighbor-based
acoustic criterion, following the structure used by DualSPHysics:

```math
\Delta t = \mathrm{CFL}\min\left(\sqrt{h/a_{\max}},
\frac{h}{\max(c_0,10v_{\max})+h q_{\max}}\right),\qquad
q_{\max} = \max\left(0,\max_{ij}\frac{\mathbf v_{ij}\cdot\mathbf r_{ij}}{r_{ij}^2+\eta^2}\right).
```

Here pairs are the accepted interaction neighbors. Only positive signed pair
rates contribute to the acoustic denominator. This replaces the old expression
based on a particle's absolute position. It preserves the ordinary integrator,
pressure, viscosity and diffusion operators, including mDBC, caches and graphs.
Uniform, two-level and nested variable-resolution simulations use this default.
With `Laminar` or `LaminarSPS` viscosity, uniform single-GPU simulations (symplectic,
single-neighbor and RK4) also keep `Δt ≤ h²/(8ν)`. It only acts when `c₀h/ν < 1/(8 CFL)`;
the dual-GPU and variable-resolution drivers do not apply it yet.
The initial derivative is evaluated before selecting the first step. Later steps
use the most recent corrector pair rates and accepted-state maximum speed.
Existing output, cleaning and rigid-body timestep policies remain in place. This is an
explicit estimate, not a current-stage rejection/retry scheme or a guarantee
that WCSPH pressure/force noise disappears.

In ordinary GPU simulations, each interaction block writes its local pairwise
maximum. Final integration reduces those maxima alongside the other step
statistics, and the timestep kernel combines the block results using the same
timestep formula.

Plain DBC gathers can skip fixed and prescribed-moving wall pairs before
loading pair positions when boundary momentum, pair timestep signals, kernel
sums, shifting, divergence cleaning, and density-budget diagnostics are
disabled for that gather. The specialization applies to zero diffusion and
fluid-only linear diffusion, including their radial forms.

Set `GPULegacyTimestep = true` in `SimulationMetaData` to reproduce the previous
ordinary criterion. Historical SPHERIC comparison scripts explicitly select it.
The optional `GPUTimestepDiagnosticsEvery` provenance recorder currently requires
this legacy setting for WCSPH runs; requesting it with the WCSPH pairwise
criterion fails explicitly (`ISPHTimeStepping` supports it directly with
`GPULegacyTimestep = false`).
See the [StillWedge timing comparison](benchmark/still_wedge_timestep.md)
for measurements from the original rollout.

## Reference timestep safeguard

For the reference `DualSPHysicsSymplectic` scheme, the optional
`DualSPHysicsSymplectic(respect_stability_limits = true)` prevents its minimum
timestep floor from increasing a step above the computed force/acoustic cap.
It checks both current stages and retries a trial before committing an oversized
step. The reference path now supports laminar viscosity with an additional
`h²/(8ν)` cap; collecting neighbor criteria preserves the selected force model.
Use double-position DBC, Wendland C2, Fourtakas inner diffusion, one gather lane,
direct steps, no interaction-field cache and no external forces/floating bodies.
Strict variable-resolution stepping is rejected until retries are implemented.
The default of this separate reference integrator retains reference behavior.
Its retry safeguard is distinct from the ordinary solver's new default criterion.

## Experimental DBC+ pressure boundary

Select `DBCPlus` as the boundary-mode type parameter of `SimulationMetaData`
to test **DBC+**: UpdatedMDBC's fluid-ghost pressure reconstruction, support
checks and gravity/prescribed-acceleration correction, with **physical DBC wall
velocity for both continuity and viscosity** instead of mirrored viscous velocity.
Wall density encodes the reconstructed wall pressure through the same Tait
gamma-seven EOS (`InverseEquationOfStateGamma7`) as the fluid and is not
independently integrated. Ghost points
and finite nonzero normals are required; existing translation/motion and
floating-body restrictions of the cloned-pressure path apply.

DBC+ is opt-in and does not change `NoMDBC`, `SimpleMDBC` or `UpdatedMDBC`.
It is **not a validated replacement**: the initial Re=100 n80 moving-square
startup control worsens the force reversal and permits penetration despite
passing isolated pressure-traction checks.

`DBCPlusImpedance` is a separate experimental mode. It
adds pressure proportional to the ghost fluid's normal speed toward the
wall relative to the wall's motion (`rho0 * c0 * approach_speed`), with no
extra pressure during separation. It retains DBC+'s physical viscous wall
velocity and does not guarantee impermeability.

`UpdatedMDBCWithImpedance` applies the same approach pressure to UpdatedMDBC
and retains its mirrored tangential wall velocity for viscosity. Both
impedance variants use ghost points and normals.

## Experimental corrected pressure gradient

The symmetric pressure force remains the default. To try a corrected gradient,
use this shifting type in `SimulationMetaData` for uniform-resolution WCSPH.

```julia
shift = typeof(ConsistentShifting(corrected_pressure = true))
meta = SimulationMetaData{2, Float32, shift, NoKernelOutput, FreeSlipMDBCNoPenetration, StoreLog}(
    SimulationName = "Waves", SaveLocation = "output",
    TimeSteppingMode = SymplecticTimeStepping())
```

For interior fluid targets whose shifting moment matrix satisfies `λ_min(Bᵢ) ≥ 0.90`
and whose wall gradient has squared norm at most `1e-20`, the pressure acceleration is
`-Bᵢ⁻¹ ∑ⱼ Vⱼ (Pⱼ - Pᵢ) ∇ᵢWᵢⱼ / ρᵢ`. The fluid gather accumulates this difference
separately so constant pressure contributes zero and the solve affects only
pressure. It reuses the existing matrix and neighbor pass. Free-surface
detection must stay enabled. Weakly supported fluid targets recover the
symmetric sum from the difference and the volume-weighted gradient sum.
With `FreeSlipMDBCNoPenetration`, supported fluid targets blend the
wall-normal pressure force toward the symmetric force as wall support
increases. Normal contact adds a spring below half a particle spacing and
damps approaching motion. Set `GhostNormals` to `GhostPoints .- Position`
so moving walls retain the reflected offsets. Other boundary modes use the
symmetric fallback for wall-adjacent fluid. When tensile instability control
is enabled, it still applies to eligible negative-pressure fallback targets.

The corrected operator is not pairwise conservative. Check net force and
momentum drift before using it for load or long-duration predictions.
See the [wave benchmark](benchmark/dualsphysics_wave_generation/README.md)
and [2D and 3D GPU tests](test/corrected_pressure.jl).

## 1st-Order Strictly-Central Conservative Pressure Projection

To obtain 1st-order `Bᵢ⁻¹` interior pressure accuracy **while preserving exact
pairwise linear momentum (`F_ij = -F_ji`) and exact angular momentum
(`x_ij × F_ij = 0`)**, enable `SimConservativePressure`:

```julia
RunSimulation(;
    # Existing SimGeometry, SimMetaData (with corrected_pressure = false), SimConstants, SimKernel, etc.
    SimConservativePressure = ConservativePressure(;
        iterations = 4,
        free_surface_threshold = 0.85,
        max_correction_ratio = 0.5,
        apply_to_density = true,
        bulk_viscosity = 0.0,
    ),
)
```

`GPUConservativePressure` projects the 1st-order renormalized pressure force
`F_i^corr = -V_i B_i⁻¹ ∑_j V_j (p_j - p_i) ∇_i W_ij` (with the
`ε (M_w + ε I)⁻¹` wall-normal no-penetration filter at solid and moving walls)
onto strictly-central pairwise edge corrections `ΔF_ij = clamp(w_ij ((λ_i - λ_j)·e_ij), -lim_ij, +lim_ij) e_ij`
by solving the `D`-component tensor Graph-Laplacian (`K = 2` in 2D, `K = 3` in 3D)
via warm-started matrix-free Block-PCG with zero host-device synchronizations:

- **Boundaries:** Neumann (zero-flux) on the `2h` free-surface fluid zone so
  free-surface particles stay undisturbed (using the external `FreeSurfaceMasks`
  when available, or a self-contained outer-skin detector `w_sum < free_surface_threshold`
  or `λ_min(B_i) < 0.69` with a C¹ `[0.80 H, H]` distance ramp when running with
  `NoShifting` and `SalihBC`), and Dirichlet `λ_wall = 0` on solid walls so
  hydrostatic column reactions transfer strictly into fixed boundaries. All
  stencil traversals anchor on the binned `CellID[i]` and keep persistent
  workspace device pointers invariant across cell-list rebuilds, preserving exact
  pairwise Newton's 3rd law and CUDA-graph safety even as particles cross cell
  faces between rebuilds. When `Floating` bodies are active, the exact opposite
  fluid–floating edge reaction `-ΔF_iw` is gathered onto each floating particle
  (supporting custom `InteractionMass`) so fluid + floating linear and angular
  momentum are jointly conserved to machine precision.
- **Pairwise-conservative 1st-order continuity (`apply_to_density`):** Defaults to
  `true` so continuity matches momentum at 1st-order accuracy while conserving
  exact discrete global fluid volume (`∑ (V_i/ρ_i) Δ(dρ_i/dt) == 0`). Fuses a
  pure-Neumann `K = 1` scalar Graph-Laplacian (`mu_iterations = min(2, iterations)`
  in `Float32`) into the same neighbor loops, projecting the wall-filtered
  residual `q_i = s_i (ε / (tr(M_{w,i}) + ε)) V_i (-tr(B_i⁻¹ ∇v_i) - (∇·v)_i^SPH)`
  onto pairwise-antisymmetric volume-rate fluxes `ΔQ_ij = w_ij (μ_i - μ_j)`. The
  scalar wall filter `ε / (tr(M_{w,i}) + ε)` (`ε = 0.03`, exact `1.0` in the
  interior) matches momentum's `_wall_normal_filter`, preventing free-slip wall
  shear and violent thin-sheet wall impacts from smearing into the interior:
  on 2D hydrostatic settling (`tol = 0`) it cuts `p_RMSE` by `-7%` to `-16%`
  (`6.26 -> 5.26–5.81 Pa`), on `60.8 s` `WaveGeneration` it cuts Stokes II RMSE
  by `-5.9%` (`0.0800 -> 0.0753 m`) and vertical drift `2*dy` by `-47%`
  (`-11.09 -> -5.93 mm`), and on `8.30 s` 3D `01_Sloshing` (`DivClean = off`) it
  cuts Sensor 1 RMSE by `-9.4%` (`789.8 -> 715.3 Pa`, beating DualSPHysics 6.0's
  `758.9 Pa`) at `+1.0%` wall time (`351.4 s`, `2.5%` fewer steps). Pass
  `apply_to_density = false` to revert to 0th-order symmetric SPH continuity.
- **Zero-shear 1st-order bulk divergence damping (`bulk_viscosity`):** Optional
  dimensionless `α_bulk >= 0` (default `0.0`; recommended `0.10–0.15` for
  acoustic-spike damping, `0.5` in the periodic Test 22). Evaluates
  `p_bulk,i = -α_bulk ρ_i c_0 h tr(B_i⁻¹ ∇v_i)` with homogeneous Neumann at solid walls
  and `0` on free surfaces. The pair force `-V_i V_j (p_bulk,i + p_bulk,j) ∇W_ij` is
  applied directly, as in the acoustic damper of
  [Sun et al. (2023)](https://doi.org/10.1016/j.jcp.2023.112056), and the solver only
  supplies the remaining 1st-order correction. Sound of wavenumber `k` then decays at the
  continuum rate `α_bulk c_0 h k² / 2`. Sending the whole force through two solver sweeps
  damped a box-length wave at only 22 % of that rate. Produces machine-zero extra force on
  linear incompressible shear (`< 1e-9`) and exact linear + angular momentum conservation,
  and costs about 8 % per step in Test 22 at `N = 200`. Note that `bulk_viscosity` damps
  acoustic divergence (`∇·v ≠ 0`) rather than shifting particles.
  Dual-GPU runs still send the whole force through the solver.
- **Strictly-central short-range pair regularizer (`regularization`, `regularization_radius`,
  `regularization_damping`):** Optional dimensionless Hamiltonian elastic bumper
  (`regularization >= 0`, default `0.0`) active only for `r_ij < r_0 = regularization_radius * dx`
  (default `1.05`; recommended `0.85–0.90` strictly below equilibrium lattice spacing to
  avoid crystal jamming) with optional approaching-pair radial dashpot
  (`regularization_damping >= 0`, default `0.0`). Applies `a_ij = (α_reg c_0² / r_0) ξ² e_ij`
  (where `ξ = 1 - r_ij / r_0`) symmetrically across fluid–fluid, fluid–wall, and
  fluid–floating pairs (zero force on uniform lattices with spacing `>= r_0`, zero overhead
  via `Val(false)` when disabled, exact fluid + floating linear and angular momentum
  conservation to `< 1e-10`). On closed/confined shear flows (2D Taylor–Green vortex,
  `Re = 100`), `NoShifting` + `regularization = 0.05, regularization_radius = 0.85`
  outperforms `ConsistentShifting` on velocity L2 error (`3.15%` vs `5.52%`), kinetic
  energy (`-2.02%` vs `+8.28%`), and spacing uniformity (`r_min = 0.713 dx` vs `0.480 dx`)
  while conserving exact momentum; open free-surface wave propagation still requires
  `ConsistentShifting` for void-filling near air interfaces.
- **Momentum-equation & advection shifting (`shifting_pressure`, `shifting_pressure_coeff`, `shifting_flow_coeff`, `shifting_mode`):**
  Optional particle-disorder shifting pressure `p_s = shifting_pressure + shifting_pressure_coeff * ρ_0 * c_0²`
  (`shifting_pressure_coeff >= 0` provides dimensionless scale-invariant scaling across arbitrary
  densities and sound speeds; default `0.0`). Both momentum-equation and advection-shifting paths
  evaluate `∇C_i` with constant geometric reference volume `V_0 = m_0 / ρ_0` (plus the Sun et al.
  2019 short-range repulsion weight `1 + 0.2 (W_ij / W(Δx))⁴` in advection modes) so uniform
  lattices with non-uniform density/pressure gradients produce zero spurious shifting.
  In momentum-equation modes (`:wall_tangential`, `:isobar_tangential`, `:zero_work`,
  `:isotropic`, `:kernel_potential`, plus optional `shifting_damping >= 0`), drives smooth
  kernel-range shifting `F_i^shift = -2 p_s V_i ∇C_i` directly inside the momentum equation with
  `NoShifting` (exact linear and angular momentum conservation). Also supports two unified,
  Galilean-invariant, fused 1.5-pass advection-shifting modes (`dx_i/dt = v_i + δv_i` with
  multi-wall-tangential `δv_i = -s_fs h min(2 C_s c_0 + γ_flow u_rms, 0.1 c_0) P_w ∇C_i` where
  `u_rms = √(∑ V_j W_ij |v_i - v_j|² / ∑ V_j W_ij)` is scaled by `shifting_flow_coeff >= 0`
  independently of artificial `c_0`, with zero momentum-equation shifting force and full
  `GPUFusePredictor` + `GPUFuseCorrector` stage-fusion support):
  - `:transport_velocity` (Adami et al. 2013 constant-mass Transport-Velocity SPH): exact pairwise
    linear momentum conservation (`F_ij = V_i V_j (A_i + A_j)·∇W_ij`, `< 1e-10`) paired with
    ratchet-free Sun et al. (2019) Eq. 14 ALE continuity matching `interaction_kernel!`.
  - `:conservative_ale` (end-to-end variable-mass skew-symmetric conservative ALE-SPH): evolves
    per-particle fluid masses `ws.pmass` (`dm_i/dt = ∑ q_ij` with a `C¹` symmetric pairwise
    mass-bound limiter keeping `[0.5 m_0, 1.5 m_0]` without breaking `q_ij = -q_ji`), wires
    `ws.pmass` through `GPUKernels.jl`, `GPUConservativePressure.jl`, `GPUPeriodicImages.jl`,
    and exact finite-`Δt` conservative momentum integration (`v^{n+1} = (m^n v^n + Δt(m^{n+1/2} a + dm/dt v^{n+1/2})) / m^{n+1}`),
    preserving exact global mass (`< 1e-15`), multi-step finite-`Δt` linear momentum (`< 1e-13`),
    kinetic-energy neutrality, and exact Galilean invariance (`< 1e-14`), fused directly into
    `_cp_fused_rhs_diag_kernel!` and `partitioned_fluid_interaction_kernel!`. The density gains
    exactly the limited mass flux and is integrated as `ρ = m / V`, so exchanging mass between
    particles never changes their volume. `uniform_initial_volume = true` starts from masses
    `ρ_i m_0 / ρ_0`; use it when the initial density varies over evenly spaced particles.
    RK4 stages do not advect particles with `δv`, so both modes require symplectic or
    single-neighbor stepping.
  Cross-benchmark validation with `SalihBC + ConservativePressure` (`conservative_viscosity = 0.0`,
  `iterations = 2, solve_every = 2`, zero `GhostPoints`/`GhostNormals`):
  - **SPHERIC Test 22 (`TaylorGreenVortex`, `Ma = 0.1`, `N = 100`, `WendlandC2`, `1.5 s`):**
    `:conservative_ale` (`Cs = 0.001, flow = 16, reg = 0, volume_conservation = 1`,
    `uniform_initial_volume = true`) achieves center-pressure and kinetic-energy RMSE of
    `0.0017 / 3.6e-4` at `Re = 100` and `0.0021 / 2.5e-5` at `Re = 1000`. The convergence study is in the
    [case README](<validation cases/spheric_test_22/README.md#accuracy>).
  - **SPHERIC Test 03 (`LidDrivenCavity`, `Re = 1000`, `N = 100`, `35 s`, `out = 0`):**
    fused `:conservative_ale` (`Cs = 0.001, flow = 12, reg = 0, volume_conservation = 1`) achieves
    `u_RMSE = 0.0070–0.0073`, `v_RMSE = 0.0080` over two runs (`0.0078–0.0079` and `0.0085` with friction
    along the averaged wall-particle normals) and `ρ_mean = 999.99`
    (`0.0066 / 0.0080` and `1000.82`, a `+82 Pa` mean-pressure offset, in one run without the volume
    constraint). `:wall_tangential` gave `0.0198 / 0.0220` and `ρ_mean = 1005.61`,
    and `SimpleMDBC + RK4 + ConsistentShifting` gave `0.0364 / 0.0442`. With `reg = 0.005, reg_damp = 0`
    it ran in `58.5 s` (fused `:wall_tangential`: `71.1 s`) at `u_RMSE = 0.0093`, `v_RMSE = 0.0093`.
  - **SPHERIC Test 06 (`MovingSquare`, `L/dp = 40`, `c_0 = 40`, `8.0 s`):**
    fused `:conservative_ale` (`Cs = 0.001, flow = 12, reg = 0, volume_conservation = 1`) with `h = 1.5 dx` has
    a viscous-drag RMS error of `0.088 / 0.075 / 0.065` at `Re = 50 / 100 / 150` over `0.2–3 s`, down from
    `0.182 / 0.142 / 0.119` with `h = 2√2 dx` and friction along the averaged wall-particle normals. It leaves no
    voids around the square. These errors are against a
    [wall-resolved reference](<validation cases/spheric_test_06/README.md#viscous-drag>), because the official
    viscous table is the shear about one grid cell away from the wall. Against the official tables at `Re = 100`,
    the `h = 2√2 dx` version had `Cd_p = 0.171–0.176`, `Cd_v = 0.057`, `Cd_tot = 0.206–0.210` over repeated runs. It removed a
    `+290 Pa` mean-pressure offset that exceeds the pressure variation in the tank (beating `:wall_tangential`'s `Cd_p = 0.1819`,
    `Cd_v = 0.0640` while cutting runtime from `197.8 s` unfused down to `~129 s`).
- **Closed-domain volume constraint (`volume_conservation`):** Optional gain `κ_V ∈ [0, 2]`
  (default `0.0`; `1.0` recommended for sealed tanks and periodic boxes). SPH continuity does not
  conserve the total particle volume, and the sound speed turns the drift into a mean-pressure
  offset that does not converge with resolution. Every corrector adds the uniform rate
  `κ_V (c_0 / h) ρ_0 (∑ V_j / V_ref - 1)`, which leaves masses, velocities and density
  gradients unchanged and costs two small reductions. It requires `free_surface_threshold = 0` and
  is rejected with open boundaries and in dual-GPU runs.
- **WCSPH–ISPH weakly-compressible Helmholtz pressure projection (`pressure_projection`):**
  Optional post-step scalar Morris–Cummins Helmholtz-PPE projection (`pressure_projection`
  damping gain `ω_p >= 0`, default `0.0`; density relaxation
  `ω_ρ = min(1, ω_p * M Δt / τ)`; `pressure_projection_every >= 1`, default `1`;
  `pressure_projection_iterations >= 0`, default `4`; `pressure_projection_coarse`,
  default `true` for 1H cell-aggregate Galerkin MG `A_c = Pᵀ A P`;
  `pressure_projection_screen > 0`, default `20.0` in units of `h` so `ℓ = screen * h`,
  `τ = ℓ / c_0`, or `Inf` for unscreened pure Poisson). Solves
  `(V_i / ℓ² + L) δp = -(m_0 / τ) tr(B_i⁻¹ ∇v_i)` (strictly SPD, no closed-tank nullspace,
  eliminating the `1 / (k c_0 Δt)` low-wavenumber singularity and bounding
  `|δp| <= 0.5 ρ_0 c_0 |u|` uniformly across all wavelengths), applies matched
  1st-order homogeneous-Neumann velocity projection `Δv = -(ω_u τ / ρ) B_i⁻¹ ∇(δp)` and
  volume-neutral density projection `Δρ = +ω_ρ (δp - ⟨δp⟩_{V/ρ}) / c_0²` (`∑ (m_0 / ρ_i²) Δρ_i = 0`
  to first order), and executes cleanly inside CUDA graphs for both `RK4TimeStepping` and
  `SymplecticTimeStepping`. On SPHERIC Test 06 (`MovingSquare`, `Re = 100`, `8.0 s`,
  `NoShifting`, `:zero_work`, `RK4`):
  - `L/dp = 20` (`dx = 0.05`, `c_0 = 40`): cuts `Cd_p` RMSE **`-53.1%`** (`0.5962 -> 0.2794`),
    steady fluctuation `std` **`-65.6%`** (`0.524 -> 0.180`), and tank-scale longitudinal
    acoustic wave `pLR_std` **`4.1×`** (`338.8 -> 81.8 Pa`), `in_body = 0`.
  - `L/dp = 20` (`dx = 0.05`, `c_0 = 160`): cuts `Cd_p` RMSE **`-63.7%`** (`1.9464 -> 0.7067`),
    steady `std` **`-69.7%`** (`1.813 -> 0.549`), and `pLR_std` **`17.4×`** (`2154 -> 124.1 Pa`),
    `in_body = 0`.
  - `L/dp = 40` (`dx = 0.025`, `88,596` particles, `c_0 = 40`, `w = 0.25`, `screen = 40`,
    `374 s`): cuts steady `[1.5, 7.5] s` `Cd_p` `std` **`2.7×`** (`0.25 -> 0.092`, steady
    RMSE **`0.0988`**, **2.2× quieter** than Standard WCSPH's `0.203`), cuts `pLR_std`
    **`4.3×`** (`265 -> 62.1 Pa`, matching incompressible ISPH's `59.8 Pa` within `2.3 Pa`),
    cuts global pressure breathing `pG_std` **`33×`** (`712 -> 21.4 Pa`), and reduces full-range
    `Cd_p` RMSE `0.3268 -> 0.2779` (`in_body = 0`, `voids = 0`). At `c_0 = 160`, `pLR_std`
    drops `3×` to **`87.6 Pa`** (far-field `std = 4.2 Pa`) with `in_body = 0`, `voids = 0`.
- **Geometry-free layer-resolved boundary condition (`SalihBC`):**
  First-class `ClonedPressureBoundary` mode requiring **zero precomputed `GhostPoints`
  and zero `GhostNormals`** (`SalihBC` in `SimulationMetaData`). In a single fluid-neighbor
  pass per wall particle (`Fixed`, `Moving`, or `Floating`, 2D/3D, CUDA-graph-safe),
  it reconstructs wall pressure via convex hydrostatic/inertial balance
  `p_b = ∑ [p_j + ρ_j (g - a_b) · (x_b - x_j)] W_bj / ∑ W_bj`, derives a smooth outward
  normal `n_hat = r_bf / |r_bf|` from the fluid centroid (eliminating discontinuous 90°
  corner jumps), applies bounded per-layer linear no-slip extrapolation
  `v_b^visc = v_surf - min(1, d_w / y_f) (v_f - v_surf)_t` with
  `d_w = max(0.5 dx, min |x_j - x_b| - 0.5 dx)` and `y_f = max(0.5 dx, |r_bf| - d_w)`,
  and projects fluid–wall `Laminar`/`LaminarSPS` velocity differences onto the wall
  tangent plane (`Δv_t = Δv - (Δv · n_f) n_f`, enforcing the exact incompressible no-slip
  identity `∂v_n/∂n ≡ 0` while preserving exact pair antisymmetry `F_iw = -F_wi` and
  energy dissipation `-||Δv_t||² <= 0`). The direction `n_f` is the one seen by the fluid
  particle, `n_f = unit(∑_w (x_f - x_w) W_fw)`. The averaged `n_hat` of a wall particle
  points between two faces at an edge, and has no meaning in a thin plate with fluid on
  both sides: a one-layer plate would lose half of its friction. `RunSimulation` stores
  `n_f` in `fluid_wall_normals` for laminar WCSPH runs (`Float32`: 8 B per fluid particle
  in 2D, 12 B in 3D), refreshes it before each interaction stage, and shares it with
  `conservative_viscosity`. The extra pass costs about 1–2 % per step in 2D.
  On SPHERIC Test 06 (`MovingSquare`, `L/dp = 40`, `88,596` pts, `c_0 = 40`, `NoShifting`,
  `:zero_work`, critically damped Helmholtz PPE `w = 2.0, M = 2`), `SalihBC` beats Standard
  WCSPH across every accuracy & quality metric: full `Cd_p` RMSE = **`0.1976`** (`-15.0%` vs
  Standard WCSPH's `0.2323`, `-28.9%` vs `UpdatedMDBC`'s `0.2779`), steady `[1.5, 7.5] s`
  `Cd_p` RMSE = **`0.126`** (`bias = -0.039`, `std = 0.120`), full `Cd_v` RMSE = **`0.0564`**
  (`-24.6%` vs Standard WCSPH's `0.0748`), full `Cd_tot` RMSE = **`0.2281`**, `pLR_std = 64.1 Pa`
  (`3.9×` quieter than Standard WCSPH), `pG_std = 24.0 Pa`, `in_body = 0`, `voids = 0` in
  **`330 s`** (`-11.8%` faster than `UpdatedMDBC`, zero ghost-buffer VRAM). The Test 06 drag
  errors in this and the following sections are against the official tables, whose viscous
  part is not the friction on the wall
  ([details](<validation cases/spheric_test_06/README.md#viscous-drag>)). See
  [SalihBC.jl](src/SalihBC.jl) and [test/salih_bc.jl](test/salih_bc.jl).
- **Variational 1st-order `B_k⁻¹` conservative viscous stress tensor (`conservative_viscosity`):**
  Optional blend weight `α_v ∈ [0, 1]` (default `0.0`, also in `MovingSquare.jl`)
  replacing `α_v` of Morris laminar viscosity with the exact variational adjoint 1st-order
  stress tensor computed on **both fluid and active wall particles**:
  `G_k = (∑_j V_j (v_j - v_k) ∇_k W_kjᵀ) B_k⁻¹`, `τ̃_k = μ_k (G_k + G_kᵀ) B_k⁻ᵀ`, exchanging
  strictly symmetric pairwise forces `F_ij = V_i V_j (τ̃_i + τ̃_j) · ∇_i W_ij` blended with
  `(1 - α_v)` Morris stabilization. The right `B_k⁻ᵀ` adjoint factor and fluid+wall symmetry
  give antisymmetric pair forces (including fluid–floating reaction transfer) and the
  discrete dissipative adjoint identity `dE_k/dt = -∑_k 2 μ_k V_k ||S_k||_F² <= 0`
  for independent extended velocities at fixed geometry. This stress vanishes on an
  affine rigid-body rotation in the fluid interior. The original formulation was tested
  on SPHERIC Test 06 (`MovingSquare`, `Re = 100`, `8.0 s`, `SalihBC`, `PPE w = 2.0, M = 2`, `α_v = 0.25`):
  - `L/dp = 20` (`dx = 0.05`): cuts `Cd_v` RMSE **`-43.7%`** (`0.0323 -> 0.0182`, beating
    `ISPH_20`'s `0.0200`) and steady `Cd_v` RMSE **`-44.4%`** (`0.0171 -> 0.0095`, beating
    `ISPH_20`'s `0.0124`) with `in_body = 0`.
  - `L/dp = 40` (`dx = 0.025`, `88,596` pts, `403 s`, with the original `SalihBC` tangential-only wall
    laminar viscosity): cuts full `Cd_v` RMSE to **`0.0345`** (**`-55.4%`** vs Standard
    WCSPH's `0.0773`, **`-40.8%`** vs `α_v = 0`'s `0.0583`), cuts steady `[2, 8] s` `Cd_v`
    RMSE to **`0.0097`** (beating Standard WCSPH's `0.0109`; matching FD within `1–2%` from
    `t = 1..8 s`: `0.530/0.536` at `1 s`, `0.256/0.253` at `2 s`, `0.190/0.188` at `4 s`,
    `0.169/0.173` at `6 s`), lowers peak `Cd_v` (`1.041 -> 0.960`, `0.923` at `t = 0.70 s`
    matching DualSPHysics `n=80`'s `0.915`), and reduces total drag RMSE to **`0.2142`**
    (`Cd_p = 0.1961`, steady `0.1304`, `in_body = 0`, `voids = 0`).
- **Consistent pressure and shear gradients at SalihBC walls (`salih_consistent_operators`):**
  Set `salih_consistent_operators = true` in `ConservativePressure` to enable this
  formulation. The library default is `false` so existing simulations and archived
  force reconstructions retain their original numerical operators. The conservative pressure
  solver uses the individual `wall_normals` to form its wall-normal moment tensor
  `M_w = ∑ V_w W_iw n_w n_wᵀ`. This retains separate normal directions at corners.
  The bulk-pressure and Helmholtz pressure-difference gradients omit wall pressure
  differences under the homogeneous-Neumann condition. Their renormalization matrices
  consequently retain the fluid moment and complete only the normal wall moment,
  `B_N = B_F + ∑ P_n B_iw P_n`, where `P_n = n_w n_wᵀ` and
  `B_iw = -V_w x_iw ∇_i W_iwᵀ`. For an affine pressure correction tangent to a flat
  wall, `B_N⁻¹ B_F ∇δp = ∇δp`. The physical pressure and continuity moments retain
  their full fluid-plus-wall support.

  SalihBC also uses the trace-free symmetric strain
  `G + Gᵀ - (2/D) tr(G) I` in the conservative viscous stress. Both the strain assembly
  and its pair force apply the same tangential projector `P_t = I - n_f n_fᵀ` on
  fluid-wall edges, with the wall direction `n_f` seen by the fluid particle. This removes spurious normal viscous traction at the wall and
  leaves equal-and-opposite pair forces, including floating-body reactions.

  For the screened Helmholtz PPE, the SalihBC velocity gain is
  `ω_u = min(1, 2 ω_p √(1 + ω_p/2) M Δt / τ)`. The density feedback increases the
  squared acoustic frequency at `kℓ = 1` by `1 + ω_p/2`. Accounting for that feedback
  yields `ζ = ω_p/2` at this screening-scale mode in the unclipped linearized equations.
  The tensor moments and corrected gain use the existing compact wall normals, and the
  deviatoric shear stress uses `fluid_wall_normals`, so no further particle buffers are needed.
- **Compact 4th-order conservative high-pass velocity filter (`velocity_filter`):**
  Optional dimensionless hyperviscosity gain `α_hp >= 0` (default `0.0`, `"0.10"` in
  `MovingSquare.jl`, diffusivity `ν_hp = α_hp c_0 h`) that eliminates particle-scale
  velocity jitter, leading-corner spikes, and elastic shifting wall-bouncing without
  adding `O(h²)` artificial shear viscosity or damping thin separation shear layers.
  In `_cp_visc_tau_kernel!` (which also early-exits inactive deep wall layers via
  `boundary_data.active[slot]`), it computes an unprojected compactly weighted 1st-order
  velocity gradient `G_c = J_c B_c⁻¹` within `r_g = min(H, 2.85 dx)` (weight `(1 - d/r_g)²`,
  scale-invariant trace conditioning `_safe_B_inv_scaled`), then exchanges compact
  (`r < r_hp = min(h, 1.8 dx)`, weight `(1 - d/r_hp)²`) strictly antisymmetric fluid–fluid
  pair forces `F_ij^hp = (4 m_0² ν_hp (1 - d/r_hp)² (x_ij · ∇_i W_ij)) / ((r_ij² + η²)(ρ_i + ρ_j)) * [(v_i - v_j) - ½(G_c,i + G_c,j) x_ij]`.
  This vanishes identically on uniform flow, linear shear, rigid-body rotation, **and**
  quadratic Poiseuille flow (`< 1e-12`), conserves fluid linear momentum to `< 1e-10`,
  has strictly negative disordered-cloud eigenvalues (`max Re(eig) <= 1e-15`), cuts
  thin-shear-layer (`λ = 0.25 m`) attenuation `5.3×` vs `r < h` wide `G` (eliminating
  separation-bubble damping on `t = 1.2–2.5 s`), and skips `~90%` of outer pairs in 2D.
  When only the filter is active (`conservative_viscosity = 0`), the pass skips the
  full-support `B`/`J` moments, and predictor half-steps with `predictor_iterations = 0`
  reuse the corrector's `G_c` (permuted with the particles at each cell-list rebuild,
  through the PCG scratch buffers). This removes one of the two neighbor traversals per
  step while keeping the pair forces exactly antisymmetric.
  On SPHERIC Test 06 (`MovingSquare`, `L/dp = 40`, `88,596` pts, `8.0 s`, `Symplectic`,
  `NoShifting`, `SalihBC`, `salih_consistent_operators = true`, `cp_visc = 0.5`,
  `velocity_filter = 0.10`, `regularization_damping = 0.25`, `M = 4`, `iterations = 3`):
  - **Speed:** **`207 s`** (`8.83 ms/step`, **`10.04 M particle-steps/s`** — `2×` faster
    than RK4 `403 s` and `-9%` faster than `228 s` baseline).
  - **Drag accuracy:** `Cd_p` RMSE = **`0.2104`** (steady **`0.1279`**), `Cd_v` RMSE =
    **`0.0151`** (**`-80.5%`** vs Standard WCSPH's `0.0773`; steady **`0.0134`**,
    `t = 0.70 s` `0.802` vs FD `0.788`, `t = 1.0 s` `0.538/0.536`, `t = 1.4 s` `0.356/0.345`,
    `t = 1.6 s` `0.315/0.301`, `t = 4.0 s` `0.199/0.188`), `Cd_tot` RMSE = **`0.2092`**,
    `in_body = 0`, `voids = 0`.
  - **Velocity smoothness:** cuts `t = 8 s` near-square jitter `-38%` (`0.157 -> 0.098`),
    `t = 8 s` wake jitter **`0.0270`** (cleaner than `ISPH_40`'s `0.0271`), `t = 8 s`
    top/bottom wall-normal max `2.9×` lower (`0.263 -> 0.090`), and `pG = 72.6 Pa`.
- **Decoupled Graph-Laplacian edge weights (`edge_weight`):** Optional symmetric
  positive edge-weight profile decoupled from the SPH kernel (`:kernel` default
  `V_i V_j |∇W_ij|`, `:flat1` for `(1-u)`, `:flat2` for `(1-u)²`, `:linear1` for
  `u(1-u)`, `:linear2` for `u(1-u)²`, `:linear25` for `u(1-u)^2.5`, where `u = r_ij / H`),
  while keeping the physical no-tension limiter anchored to `w_ij^SPH = V_i V_j |∇W_ij|`
  and preserving exact fluid + floating linear and angular momentum (`< 1e-10`).
  On `WendlandC2` benchmarks, `β = 1` (`:flat1`) over-clips outer edges (`~20%`
  clipped, degrading 2D hydrostatic `p_RMSE` `6.26 -> 30.56 Pa`), whereas **`β = 2`
  (`:flat2` and `:linear2`)** improves accuracy across all tested regimes:
  - `:flat2` (`(1-u)²`): `-8.1%` 2D hydrostatic `p_RMSE` at `k = 4` (`5.75` vs `6.26 Pa`),
    `-12% / -11%` 3D `Float64` pressurized-cloud error at `k = 4 / 8`, `+23%` better
    `r_min` on `60.8 s` `WaveGeneration` (`0.520` vs `0.423 dx`, `H = 3.017 m`,
    RMSE `0.0819 m`), and `-7.6%` 3D `01_Sloshing` Sensor 1 RMSE (`729.7` vs `789.8 Pa`).
  - `:linear2` (`u(1-u)²`): `-41%` 2D hydrostatic `p_RMSE` at `k = 2` (`18.56` vs
    `31.38 Pa`), lowest `60.8 s` `WaveGeneration` Stokes II RMSE (`0.0796 m`, `std = 0.0449`),
    and `-7.7%` 3D `01_Sloshing` Sensor 1 RMSE (`728.8 Pa`, peak `8,772 Pa`) in `331.7 s`
    (`-4.7%` faster than `:kernel`'s `347.9 s`).
- **GPU Performance Optimizations & Scheduling Options:**
  - *Always-on exact optimizations:* Direct reuse of `SPHCellList`'s cached
    `InvDensity` and `Pressure` (`GPUCacheInteractionFields = true`) without
    extra packing passes or memory bloat, eliminating per-neighbor divisions and
    7th-power EOS calls while keeping rejected-candidate loads minimal (8 B in
    2D, 12 B in 3D); `CUDA.rsqrt` + direct scalar `radial_gradient_factor` /
    `kernel_value_and_radial_factor`; compact symmetric upper-triangular
    `dmat`/`dinv` (`SVector{3}`/`SVector{6}`, -25%/-33% VRAM & bandwidth);
    `Val(HasOffsets)` specialization keeping 3D `rhs` under the 64-reg Ampere
    occupancy cliff; `Val(UseTol)` zero-overhead early-exit gating; single-barrier
    dual `Float64` reductions; zero-copy `reorder_conservative_pressure!` buffer
    swap; and full `R >= 2` spherical row clipping (`GPUSphericalRowClip` +
    `cell_overflow` z-slab bitmasks, **+7%–9% whole-solver** exact 3D speedup on
    `R=2, Rx=4` and **1.59× vs `R=1`**).
  - *Default `Float32`-optimized scheduling & opt-in modes (all preserve exact
    pairwise linear & angular momentum conservation):*
    - **`iterations = 4` (default), `predictor_iterations = 0` (default),
      `tolerance = -1.0` (auto: `1e-3` in `Float32` solver calls, `0.0` in
      `Float64` / standalone solves), and `mu_iterations = -1` (auto: `min(2, iterations)`
      in `Float32` solver calls, `iterations` in `Float64`):** delivers **~2.5×
      whole-solver `Float32` speedup** vs. fixed 8-sweep baseline (`< 0.04% dx`
      RMS trajectory difference, `~0.014%` KE difference, `+1.4–2.6 Pa`
      hydrostatic RMSE out of `122 Pa` CP gain over Sym SPH; measured with `1e-2`).
      Particle-scale modes dominate the residual, so a tolerance of `1e-2` skips sweeps
      while long waves still lag. That tripled the kinetic-energy error of Test 22. Pass
      `predictor_iterations = -1, tolerance = 0.0` to force fixed-sweep solves on
      both half-steps.
    - `solve_every = M` (default `1`): CUDA-graph-safe device-side multi-rate
      scheduling (`step.i[I_ITER] % M == 0`), reusing cached `λ`/`μ` with fresh
      geometry and exact symmetric limiter on intermediate steps.
    - **Fused setup + interaction-kernel delta (`1.5` CP neighbor passes/step):**
      when `apply_to_density = false`, `conservative_viscosity = 0`, and
      partitioned cell lists are active, `prepare_conservative_pressure!`
      initializes the active/free-surface state once at startup so each solve
      step collapses `fs_skin + rhs_mask + diag_init + velocity_filter` into
      one `_cp_fused_rhs_diag_kernel!` pass and fuses the pairwise CP delta
      (`λ`, limiter, pair regularization, and compact velocity filter) directly
      inside `partitioned_fluid_interaction_kernel!` (`0` extra delta passes).
      With the WCSPH preset defaults (`iterations = 2, solve_every = 2`), CP
      drops from `8–9` neighbor passes/step to `3` passes on even steps and `0`
      on odd steps (**`1.5` CP passes/step average**) while preserving exact
      linear/angular momentum and CUDA-graph pointer invariance. Fused CP also
      supports `GPUFusePredictor = true` and `GPUFuseCorrector = true` directly
      inside `partitioned_fluid_interaction_kernel!`, compacts symmetric `D×D`
      matrices into `SVector{S, T}` (zero `lmem` spills), skips `r/z/reduction`
      on the final PCG iteration (`Val(IsLast)`), and runs the screened
      Helmholtz PPE coarse-grid solve in one multi-block cooperative kernel
      (`_cp_ppe_coarse_coop_solve_kernel!`, replacing 84 launches/step across
      all SMs inside CUDA graphs).
    - **Non-clamping `SalihBC` free-surface wall anti-sticking & wall-pass
      fast path:** on exposed free-surface walls (`dot(g_fluid + g_wall, g_wall) > 0`),
      `salih_anti_stick_accel` / `salih_anti_stick_accel_proj` cancels only the
      inward wall-normal suction component of the fluid–wall pressure
      acceleration without clamping pressure or perturbing submerged walls
      (`g_fluid + g_wall ≈ 0`), reducing stuck wall particles on
      `Dambreak2dMDBC` from `198` to `5` while keeping `MovingSquare` viscous
      drag intact. `partitioned_fluid_interaction_kernel!` runs the wall pass
      first for `SalihBC` so >99% of fluid particles skip fluid–fluid
      anti-stick projections,       `salih_bc_kernel!` uses multi-lane ghost evaluation (`mdbc_lanes_per_ghost`),
      hoisted `Cb`/`inv(ρ₀)` with `Float32` `fastmath`, and `SalihBC` skips
      unphysical solid–solid Wall–Wall pairs in both partitioned and
      unpartitioned interaction kernels. With `GPUBoundaryForces = false` and
      `GPUFuseCorrector = true` (now enabled across the WCSPH presets, examples,
      and benchmarks alongside `GPUCacheInteractionFields = (D == 2)` so 3D
      uses 16-byte `VelRho{3, Float32}` with 8 B/particle lower VRAM),
      `copy_cloned_wall_corrector_kernel!(..., Val(HasMoving))` also handles
      `Moving` `SalihBC` walls (`v²`, `d²`, `cell_overflow` block reductions),
      eliminating `partitioned_wall_interaction_kernel!` on both predictor and
      corrector even for moving-wall cases (`MovingSquare2D_dp0.02`: `1.400 ms/step`,
      `DamBreak3D_dp0.02`: `1.350 ms/step`, `Duckling3D_MDBC_dp0.01`: `1.612 ms/step`
      on RTX A1000 `Float32`).
    - `coarse_grid = true` (default `false`): CUDA-graph-safe 2-level
      cell-aggregate Galerkin coarse-grid warm-start (`A_c = Pᵀ A P` fused into
      `diag_init`, `Cj == Ci` skip, PTX `red.relaxed` assembly; pre-allocated on
      host during `reorder_conservative_pressure!`; **1.13× whole-solver in 2D**
      at `k=2` vs `k=8`).
    - `mixed_precision = true` (default `false`): `Float32` defect-correction
      inner PCG for `Float64` simulations (**2.69×** speedup on 3D `Float64`
      with identical 1st-order accuracy and `~4e-15` momentum conservation).
  - *Prototyped and rejected on RTX A1000 (`sm_86`, 1.5 MiB L2):* `PosV4` 16-byte
    packed pre-pass (`-29%` whole-solver in 2D due to 2× rejected-candidate
    bandwidth & 34→48 reg occupancy drop), ELLPACK edge cache (-25% to -27%, L2
    spill to DRAM), half-stencil `red.relaxed` symmetric SpMV (`P=4,K=8` and
    1-thread: 0.65×–1.01× due to L2 atomic saturation), Chronopoulos–Gear 1-sync
    PCG (0.93×–1.01×, delayed early-exit), and warp-ballot `active_ids`
    compaction (0.96×–0.98×, breaks cell-sorted inter-CTA L2 locality).
- **Validation (RTX A1000 Laptop GPU):**
  - **2D/3D disordered pressurized clouds (`P₀ = 50 kPa + G·x`):** `>10⁵×–6×10⁶×`
    reduction in `P₀ + G` error with exact linear + angular momentum (`~1e-11`),
    exact `K = 1` global volume conservation (`< 1e-12`), `< 1e-9` zero-shear
    bulk invariance, and strictly dissipative acoustic standing-wave damping.
  - **2D `03_WaveGeneration --quick` (40,495 particles, 60.8 s, ~109k steps):**
    - With `DivClean = on`: `0.00426 m/s` / `0.04996 kPa` (`apply_to_density = false`,
      `269.4 s`, `0.0550 m` Stokes II aligned RMSE); `apply_to_density = true`
      cuts volume drift `20×` (`-15.9 mm -> -0.81 mm`) and achieves `0.04649 kPa`
      interior pressure residual.
  - **Sloshing tank and moving square (`SalihBC` stack, Float32):** the `μ`
    continuity flux is solved independently of the momentum correction and is not
    energy-adjoint to it. In the rotating sloshing tank (`dx = 0.004`, 3 s) it raised
    interior particle-pressure noise from `19` to `52 Pa` RMS and wall-probe
    high-frequency noise from `16` to `287 Pa` (SalihBC alone: `12` / `8.5 Pa`).
    Combined with the Helmholtz density commit, it made the near-inviscid
    `MovingSquare2d` example (`dx = 0.02`) diverge before `0.15 s`. The momentum-only
    projection stays stable, lowers 95th-percentile pressure noise from `487 Pa`
    (SalihBC alone) to `124 Pa` and runs at `4.83` vs `6.28 ms/step`. Both WCSPH
    presets therefore use `apply_to_density = false` and `pressure_projection = 0`.
    Re-enable them per case when long-run volume drift matters more than
    particle-scale pressure noise.
    - Standalone **`DivClean = off` with `bulk_viscosity = 0.15` (`WendlandC2`)**:
      sets lowest interior velocity residual (`0.00383 m/s`), lowest floor RMS
      (`0.1076 m/s`), and near-exact wave height (`H = 3.001–3.024 m` vs exact
      `3.000 m`). With the `Float32`-optimized defaults (`iterations = 4, pred = 0,
      tol = 1e-2`), solver time drops from `270.8 s` to **`178.1 s`** (`se = 1`,
      `H = 3.001 m`, Stokes II RMSE `0.0754 m`), **`138.2 s`** (`se = 2, cache = off`,
      `H = 2.988 m`, RMSE `0.0772 m`), **`128.6 s`** (`se = 2, cache = on`, `2.11×` vs
      prior CP and `2.78×` vs DualSPHysics 6.0, `H = 3.024 m`, RMSE `0.0863 m`), and
      **`119.1 s`** (`se = 4, cache = on`, `H = 2.944 m`), matching `SPHExampleGPU`'s
      own Sym SPH (`119.85 s`, `H = 2.867 m`).
    - *Kernel comparison (`WendlandC2` vs `WendlandCM04`, `60.8 s`, `se = 2, cache = on`):*
      `WendlandC2` preserves full wave height (`H = 3.008 m`, RMSE `0.0800 m`,
      `r_min = 0.423 dx`, `v_max = 1.53 m/s`), whereas `WendlandCM04`'s singular
      near-origin gradient damps long-run inviscid waves by `-18.6%` (`H = 2.442 m`,
      RMSE `0.2085 m`, `r_min = 0.144 dx`, `v_max = 3.45 m/s`).
  - **3D `01_Sloshing` (SPHERIC Test 10, 57,728 particles, 8.30 s):**
    - `Sym SPH + Ricci + DivClean`: peak `11,670 Pa`, RMSE `717.0 Pa` (DualSPHysics 6.0: `758.9 Pa`).
    - `ConservativePressure + Ricci + DivClean`: peak `9,901 Pa`, RMSE `619.2 Pa`.
    - `ConservativePressure + bulk_viscosity = 0.15 + Ricci` (`DivClean = off`,
      `WendlandC2`): with `Float32`-optimized defaults drops from `451.8 s` to
      **`347.9 s`** (`se = 1`, peak `8,927 Pa`, RMSE `789.8 Pa`) and **`311.5 s`**
      (`se = 2, cache = on`, `1.45×` speedup, RMSE `783.6 Pa`).
    - **`ConservativePressure + bulk_viscosity = 0.15 + Ricci` (`DivClean = off`,
      `WendlandCM04`):** cuts impact peak to **`5,462.5 Pa`** (`t = 5.71 s`; exp
      `3,478 Pa`) and achieves **`514.2 Pa`** Sensor 1 RMSE (`32.2%` lower than
      DualSPHysics 6.0 and `16.2%` lower than `CP + bulk + DivClean`, in `397.5 s` /
      `56,428` steps) because its steeper near-origin gradient damps high-frequency
      acoustic impact spikes.
    - **`ConservativePressure + bulk_viscosity = 0.15 + Ricci + DivClean` (`WendlandC2`)**:
      cuts impact peak `-25%` vs `CP` / `-36%` vs `Sym SPH` to **`7,434 Pa`**
      (`t = 2.42 s`, exp `3,478 Pa` @ `2.38 s`) and achieves **`613.5 Pa`**
      Sensor 1 RMSE (`19.2%` better than DualSPHysics 6.0).
  - See [GPUConservativePressure.jl](src/GPUConservativePressure.jl) and
    [test/conservative_pressure.jl](test/conservative_pressure.jl).

## Optional experimental velocity-divergence cleaning

The GPU solver implements the hyperbolic/parabolic velocity-divergence method
of [Fourtakas, Vacondio and Rogers (2025)](https://doi.org/10.1016/j.compfluid.2025.106638).
It remains experimental: the tested moving-square settings at 160 m/s worsen
startup pressure error. Keep it off for that benchmark pending further validation.
Enable it explicitly in an existing simulation:

```julia
RunSimulation(;
    # Existing SimGeometry, SimMetaData, SimConstants, SimKernel, etc.
    SimDivergenceCleaning = DivergenceCleaning(kappa = 10, sigma = 1, courant = 0.1, pressure_mode = :absolute),
    # ...
)
```

The default `SimDivergenceCleaning = nothing` retains the original solver.
With a nonzero `SimConstants.BackgroundPressure`,
cleaning uses the offset in both the local decay speed and device timestep
bound, consistently with the momentum pressure; a large offset may therefore
increase the step count.
Disabled cleaning allocates no cleaning buffers. The enabled mode evolves a scalar ψ, initially
zero, and adds its negative gradient to fluid acceleration. It transports and
damps velocity-divergence error throughout the fluid, with ψ = 0 on solid and
frozen particles. It does not impose incompressibility or guarantee accurate
wall loads. The original pressure equation, physical viscosity and density
diffusion remain in place; no edge damping zone is needed.

The propagation speed is `c₀`. Local decay uses
`1/τ = sigma*kappa*sqrt(abs(p)/ρ)/h`, and a separate device-side limit enforces
`dt ≤ courant*h/max(c₀, maximum(kappa*sqrt(abs(p)/ρ)))`, in addition to existing
timestep restrictions. `kappa` corresponds to the nominal `c₀/Uref` in the paper
(10 for its usual Mach 0.1 setting, 40 or 160 for the moving-square c₀ = 40 or
160 m/s with Uref = 1 m/s). Absolute pressure magnitude is an explicit extension of the paper's
positive-pressure formula to negative gauge pressures; it preserves local
decay in rarefactions and does not clip actual pressure. The alternative
`pressure_mode = :positive` uses `max(p,0)` only for this decay speed. That
alternative caused large startup excursions in the moving-square DBC controls
and is retained for diagnostic comparisons. The damping
sign follows Eq. 3.2; the inconsistent positive RHS sign printed in Eq. 3.4
would amplify ψ and is not used. Parameters must be finite, with `kappa > 0`,
`0 ≤ sigma ≤ 1`, and `0 < courant ≤ 0.5`; use the default 0.1 for the paper's
conservative timestep choice.

Cleaning is fused into the two existing neighbor traversals and the
predictor/corrector kernels, including eligible fused predictors. Its signal
speed is reduced alongside final integration and timestep selection, without
a per-step host synchronization or an extra neighbor search. All scalar fields
use the working precision. It adds three N-element device scalars (ψ, its
predictor and derivative) plus one scalar per reduction block. The predictor
also supplies idle sorting scratch, so ψ follows particle IDs across rebuilds.
The disabled specialization removes these terms. This describes allocation
and execution structure, not a measured universal speedup.

The initial implementation supports 2D/3D Float32/Float64, standard
`SymplecticTimeStepping`, DBC/mDBC, prescribed motion and translated periodic
queries (`GPUPeriodicImages = false` for periodic cases). Unsupported combinations
fail explicitly: single-neighbor/reference stepping, dense periodic images,
variable resolution, open-boundary activation, floating-body reactions,
timestep-provenance diagnostics and restarting with a nonzero clock. A restart
also needs the persistent ψ field; it must not silently reset it.
`result.final_state.divergence_cleaning.psi` contains the final host scalar
array in `result.final_state.particles` order. ψ is not added to VTKHDF output.

The method remains experimental: reduced ringing on the
[SPHERIC Test 06 moving square](validation%20cases/spheric_test_06/README.md)
does not establish accurate transient loads or a validated wall treatment.
At 160 m/s, the nominal κ = 160 control also worsens startup and total force
error despite reducing central-window noise; a larger κ is not automatically
a better configuration. Re = 100 controls at κ = 10 and 40 also worsen the
full-transient pressure error; the API default is not an automatic tuning rule
for an arbitrary c₀. Leave cleaning off for this benchmark until the transient
and wall treatment are validated.
Run the focused implementation checks with:

```bash
julia --project=gpu_version -t 2,0 gpu_version/test/divergence_cleaning.jl
```

## Recirculating flow from CaseRZ_Flow2D

[`example/RZFlow2d.jl`](example/RZFlow2d.jl) adapts the DualSPHysics video case:
water circulates around an L-shaped barrier in a 1.3 m tank, driven by a
submerged uniform-flow relaxation zone with a time-varying target velocity.
The geometry is generated in Julia; no CSV inputs are required.

```bash
julia --project=gpu_version -t 2,0 gpu_version/example/RZFlow2d.jl
```

See the [case guide](example/RZFlow2d/README.md) for reference dimensions,
output paths, customization and numerical differences. `UniformFlowZone`
can also be passed to `RunSimulation` through `SimDamping`, alone or alongside
ordinary damping zones. It blends accepted fluid velocities towards the
interpolated target; boundaries and floating bodies are unchanged.

## Requirements

* An NVIDIA GPU with a recent driver (CUDA 12 or newer). The CUDA toolkit is
  downloaded automatically by CUDA.jl, `nvcc` is not needed.
* Julia 1.12 or later in the 1.x series, matching `julia = "^1.12.0"` in
  [Project.toml](Project.toml).

## Getting started

Use a supported Julia installation for both dependency installation and example
runs. Check the selected version before instantiating the GPU package:

```bash
# from the repository root
julia --version # must report 1.12.x or later in the 1.x series
julia --project=gpu_version -e 'using Pkg; Pkg.instantiate()'
julia --project=gpu_version gpu_version/example/Dambreak2dMDBC.jl
```

The examples in `gpu_version/example/` mirror those in `example/`. Choose the
precision with `FloatType = Float32` or `Float64` at the top of a script.

Dedicated Incompressible SPH (`ISPHTimeStepping`) ports of all 37 fluid-coupled
examples live in [`gpu_version/example/ISPH/`](example/ISPH/README.md), with an
interactive & CLI list-group launcher (`RunISPH.jl`) that lets you select up to
5 cases at a time:

```bash
julia --project=gpu_version gpu_version/example/ISPH/RunISPH.jl
julia --project=gpu_version gpu_version/example/ISPH/RunISPH.jl --list
julia --project=gpu_version gpu_version/example/ISPH/RunISPH.jl --select Dambreak2dMDBC,MovingSquare2d,LidDrivenCavity2d --no-visualize
```

Dedicated improved WCSPH (`SalihBC` + `ConservativePressure`, requiring zero
`GhostPoints`/`GhostNormals`) ports of all 37 fluid-coupled examples live in
[`gpu_version/example/WCSPH/`](example/WCSPH/README.md), with a matching
interactive & CLI list-group launcher (`RunWCSPH.jl`, up to 5 cases at a time):

```bash
julia --project=gpu_version gpu_version/example/WCSPH/RunWCSPH.jl
julia --project=gpu_version gpu_version/example/WCSPH/RunWCSPH.jl --list
julia --project=gpu_version gpu_version/example/WCSPH/RunWCSPH.jl --select Dambreak2dMDBC,MovingSquare2d,LidDrivenCavity2d --no-visualize
```

Matching `WCSPH/` (`SalihBC` + `ConservativePressure`) and `ISPH/` folders with
up-to-5 list-group launchers are also available for all 11 SPHERIC validation
cases ([`validation cases/WCSPH/`](validation%20cases/WCSPH/README.md),
[`validation cases/ISPH/`](validation%20cases/ISPH/README.md)) and all 9
DualSPHysics benchmarks ([`benchmark/WCSPH/`](benchmark/WCSPH/README.md),
[`benchmark/ISPH/`](benchmark/ISPH/README.md)), plus `--salih-wcsph` and `--isph`
modes on `gpu_version/benchmark/benchmark_gpu.jl`:

```bash
julia --project=gpu_version "gpu_version/validation cases/WCSPH/RunWCSPH.jl" --list
julia --project=gpu_version "gpu_version/validation cases/ISPH/RunISPH.jl" --list
julia --project=gpu_version gpu_version/benchmark/WCSPH/RunWCSPH.jl --list
julia --project=gpu_version gpu_version/benchmark/ISPH/RunISPH.jl --list
julia --project=gpu_version gpu_version/benchmark/benchmark_gpu.jl --float32 --salih-wcsph StillWedge2D_MDBC_dp0.02
```

### Variable-resolution dam break

Refinement is available through the normal solver:

```julia
refinement = VariableResolutionConfig(VariableResolutionBox((2.5,-0.2),(4.1,0.6));
    fine_geometry = fine_geometry, particle_reserve = 40000)
meta = SimulationMetaData{2,Float32,NoShifting,NoKernelOutput,SimpleMDBC,StoreLog}(
    SimulationName = "RefinedTank", SaveLocation = output_directory,
    SimulationTime = 1.0, OutputTimes = 0.0025,
    VariableResolution = refinement, GPUClipTimeStepToOutput = true)
```

Allocate particles with `AllocateDataStructures(coarse_geometry, meta)` and
call `RunSimulation` with the coarse constants/kernel, `ArtificialViscosity()`,
`LinearDensityDiffusion()` and `SymplecticTimeStepping()`. Select any other
GPU-compatible density diffusion model through the usual `SimDensityDiffusion`
argument. `SingleNeighborTimeStepping()` and `DualSPHysicsSymplectic()` are also
supported, and both `NoShifting` and `PlanarShifting` (with an outer-buffer
kernel-support guard) can be selected in `SimulationMetaData`. Fine constants/kernel
are derived from the ratio unless supplied in the config; optional
`BackgroundPressure` in `SimulationConstants` is inherited automatically across
levels.
Normal file naming, output fields, scalar/vector schedules, logging and
`SimulationResult` apply; `SimDamping` acts on both domains. The case guide
contains a complete call and supported-option details.

[VResolutionDamBreak2d.jl](example/VResolutionDamBreak2d.jl) runs a native Julia/CUDA
adaptation of DualSPHysics 5.4 `vresolution/01_DamBreak2D`. A 0.01 m coarse domain
couples to a 0.005 m downstream patch through reconstructed buffers and accumulated
interface mass flux. It supports fixed mDBC walls and one stationary refinement
rectangle. This experimental implementation uses first-order MLS reconstruction.
the example shows its geometry, constants, kernels, refinement metadata and
normal `RunSimulation` call directly, in the same layout as `Bathymetry2d.jl`.
See the [case guide](example/VResolutionDamBreak2d/README.md) for numerical
differences, output fields, customization and validation commands.

```bash
julia --project=gpu_version -t 2,0 gpu_version/example/VResolutionDamBreak2d.jl
```

Variable-resolution runs use GPU-resident timestep, transfer and grid control,
with dense active prefixes that exclude dormant reserves from routine work.
Normal runs use `GPUUseGraph` and `GPUMaxStepsPerSync` in metadata (default 32)
for graph execution and status checks. The host handles exceptional grid growth
and output downloads. The standalone validation driver also accepts
`execution=:host` for reference comparisons, `use_graphs=false` for direct
device launches and `batch_steps` for its status interval. Float64 positions/MLS
and subdivision `R=1` are preserved. Normal timestep schemes reuse the ordinary
GPU predictor/corrector kernels and timestep formula. Refinement rebuilds both
domains each step, so single-neighbor stepping refreshes its accepted derivative
after every rebuild, as the ordinary solver does after a rebuild.

For 3D, the normal solver also supports one fixed refinement box with
Wendland C2, `UpdatedMDBC`, `NoShifting`, and `SymplecticTimeStepping()`.
Supply the complete floating body in the fine geometry. Maintain a coarse
kernel support radius of clearance between the hull and the coarse
exclusion-box faces. Body forces can be sampled independently of the
particle snapshots. See [test/variable_resolution_floating.jl](test/variable_resolution_floating.jl)
and [SPHERIC Test 14](validation%20cases/spheric_test_14/README.md).

To attach the patch to a moving or floating body, set `follow` to its
`GroupMarker`:

```julia
refinement = VariableResolutionConfig(
    VariableResolutionBox((-0.7,-0.85),(0.7,0.55));
    fine_geometry=fine_geometry, follow=5)
```

The rectangle translates and rotates with group 5. Its bounds use the body's
reference geometry coordinates. Supply the body in `fine_geometry`, with
`Type=Moving` and `MotionDetails`, `SimMotion` or `SimRotation`, or with
`Type=Floating` and `FloatingDetails`. Virtual parents in `MotionSystem` and
floating constraints are supported. An optional coarse copy of the followed
body is omitted: its mass, inertia and fluid forces use only the fine body.
Other groups may be fluid or fixed boundaries. A followed floating body also
supports independent `Moving` walls through `SimMotion`, including a wave piston
present only in the coarse domain. The body must fit inside the
coarse exclusion rectangle with an additional coarse support radius of clearance;
the constructor reports when the box needs enlarging.
Fluid and fixed-wall input positions remain world coordinates; provide the
fine fluid covering the initially occupied patch, as for stationary refinement.

Attached refinement supports 2D `NoMDBC` and `SimpleMDBC`, and
`SymplecticTimeStepping()` or `SingleNeighborTimeStepping()`. Moving mDBC
ghost points and normals turn with the body. The standalone reference driver
retains its fixed-box API. Body integration, moving bounds, ownership and
flux relative to the moving interface remain on the GPU, including CUDA graphs.
Body motion limits the timestep by corner travel; discontinuous motion
or a floating step that outruns the buffer fails explicitly. Choose continuous
trajectories and reduce `CFL` for very rapid floating motion. As with fixed
refinement, this is an experimental MLS/flux method, not exact particle splitting
or an exact mass-conservation guarantee; inspect the represented-mass history
and validate convergence for the intended trajectory.

Output uses the current rotated rectangle, including buffer flags and owned
particles in both single and numbered VTKHDF files. The final transform is
`result.final_state.resolution_pose`; floating state and `_Floating.csv`
follow the usual body-output format. Body poses are downloaded only at output.
See [VResolutionAttachedBody2d.jl](example/VResolutionAttachedBody2d.jl) for a
complete tank example; call `run_attached_resolution_example(floating=false)`
for prescribed motion. Both body-following examples expose their input structs
in the main `.jl` file. Including the attached-body file defines its functions;
running or including the point-absorber file starts its simulation immediately.
They save one temporal `.vtkhdf` containing `Particles` and animated `Geometry`
blocks (body outline, tracked patch and, for the point
absorber, spring). Histories remain available as CSV files.

```bash
julia --project=gpu_version gpu_version/test/resolution_attachment.jl
julia --project=gpu_version gpu_version/example/VResolutionAttachedBody2d.jl
```

[VResolutionPointAbsorberSpring2d.jl](example/VResolutionPointAbsorberSpring2d.jl)
implements `vresolution/06_Special/CasePointAbsorberSpringVRes`: a heaving box
on a damped linear spring, wave piston and body-following fine patch. Its
default smoothing length matches the reference's `h = 1.2√2 dp` on both levels.
Initial fluid rows follow the sloping bed with an area-preserving shear to
avoid the repeated clearance steps and DBC pressure spikes of a clipped
Cartesian fill.
It uses our ordinary viscosity, DBC and density-diffusion settings and the
existing DualSPHysics history for a comparison CSV; it never launches
DualSPHysics. See its
[case guide](example/VResolutionPointAbsorberSpring2d/README.md) for settings,
link animation and focused validation.
Its `Springs` block contains an animated helical wire coloured by the accepted
spring-and-damper force magnitude in N, with signed axial force and the elastic
and damping contributions available for inspection. Use the renderer's
`--spring-detail` option for a close view; all data remains in the same VTKHDF.

[VResolutionFallingWedge2d.jl](example/VResolutionFallingWedge2d.jl) implements a
wedge entering water at **-6.15 m/s** with **two nested moving boxes and three
simultaneous particle resolutions**. `FloatingDetails(InitialVelocity=...)`
sets a force-responsive initial body velocity; `VariableResolutionConfig(...;
child=another_config)` adds a nested level. The body is represented only on the
finest level. All levels, the wedge and both tracked boxes are saved in one
temporal VTKHDF. See the [case guide](example/VResolutionFallingWedge2d/README.md)
for readable inputs, coarse checks, rendering and reference-model differences.

The native `SPHExampleGPU.Constraints` module owns `FloatingConstraints`,
`LinearSpring` and the host/device axial force law `axial_spring_force`.
The types remain exported at the package level for existing callers. Floating
bodies in either GPU solver can use fixed-anchor springs:

```julia
using SPHExampleGPU.Constraints: FloatingConstraints, LinearSpring

spring = LinearSpring{2,Float32}(Anchor=(2.0,0.0), Attachment=(2.0,0.325),
    Stiffness=100, Damping=500, RestLength=0.325)
body = FloatingDetails{Float32}(RelativeWeight=0.5, Springs=(spring,),
    Constraints=FloatingConstraints{2,Float32}(TranslationLocks=(true,false), RotationLocks=(true,)))
```

The attachment is specified in the initial geometry's world coordinates and
then moves rigidly with the body. Axial damping uses its point velocity;
off-centre forces also exert torque. Springs support tension and compression
in 2D and 3D. Force evaluation, body updates and spring timestep limits remain
on the GPU with ordinary symplectic and single-neighbor stepping, including
CUDA graphs. Attached runs write endpoint, extension and force histories to
`<SimulationName>_Springs.csv`; the accepted records are also available as
`result.final_state.springs`. The ordinary uniform solver exposes output
snapshots through `SPHExampleGPU.GPUFloating.floating_spring_state(floating)`.

Open either example's `.vtkhdf` directly in ParaView and press **Apply**. Select
the `Particles` block for point fields and `Geometry` for outlines/link geometry;
use the time controls to animate. A render helper uses ParaView's bundled VTK:

```powershell
pvpython --dr gpu_version/example/RenderRefinement2d.py path/to/PointAbsorberSpring2D.vtkhdf preview.png
# Numbered PNG frames for an animation:
pvpython --dr gpu_version/example/RenderRefinement2d.py path/to/FloatingRefinement.vtkhdf frames --all-frames
```

Paired whole-solver timings and particle-state checks are available with:

```bash
julia --project=gpu_version -t 2,0 gpu_version/benchmark/variable_resolution.jl
```

### Dimension-aware physical constants

Pass the simulation dimension to set the default particle mass from density
and spacing:

```julia
constants_2d = SimulationConstants{Float32}(2; ρ₀ = 1000, dx = 0.02) # m₀ = ρ₀ * dx^2
constants_3d = SimulationConstants{Float32}(3; ρ₀ = 1000, dx = 0.02) # m₀ = ρ₀ * dx^3
```

The 2D convention assumes unit out-of-plane depth (one metre in SI units).
Only dimensions 2 and 3 are supported. An explicit `m₀` overrides the default;
all other keywords work as before. The existing keyword-only constructor,
`SimulationConstants{T}(; ...)`, retains its 2D mass default. The dimension-aware constructor returns the same `SimulationConstants{T}` type
and selects only the default mass; use the same dimension for the geometry,
kernel and metadata.

Viscosity parameters belong to the chosen `SPHViscosity` model rather than
`SimulationConstants` (`ArtificialViscosity(α = 0.01; boundary_factor = 1)` or
`alpha`, `Laminar(ν₀ = 1e-6)` or `ν` / `nu`, and `LaminarSPS(ν₀ = 1e-6;
SmagorinskyConstant = 0.12, BlinConstant = 0.0066)`). On the GPU, `launch_interactions!`
converts the active model to the kernel's working float type on the host so
`Float32` CUDA kernels receive pure `Float32` parameters without FP64
conversions, while `SimulationConstants` drops unused viscosity fields across
all device kernels.

Run the constructor regressions without a GPU from the repository root:

```bash
julia --project=gpu_version gpu_version/test/simulation_constants.jl
```

For a linear, function-by-function explanation of the current StillWedge GPU
example, including CPU/GPU ownership, neighbor construction, both symplectic
interaction passes and asynchronous output, see the
[StillWedge GPU walkthrough](docs/StillWedgeGPUWalkthrough.md) and its
[top-to-bottom visual](docs/StillWedgeGPUFlow.svg). The companion
[complete package-function index](docs/StillWedgeGPUFunctionIndex.md) includes
local subfunctions, callbacks and inactive branches.

For literal source code under each stage, CPU line-hit evidence, and a
chronological recording of GPU kernel entries, open the standalone
[StillWedge execution-backed code visual](docs/StillWedgeGPUCodeTrace.html)
in a browser. It includes expandable helper implementations and the complete
function index. Recorded kernel entries are distinguished from accepted
physical steps and from unmeasured per-thread GPU branches.

### Periodic boundaries

For a self-contained **3D motor-driven floating paddle wheel**, see
[WheelPeriodic3d.jl](example/WheelPeriodic3d.jl) and its
[case guide](example/WheelPeriodic3d.md). It generates the trough and wheel,
applies a uniform initial velocity to every fluid particle, and combines a
prescribed floating-body hinge with physical longitudinal periodicity. The
video-inspired showcase inputs are explicitly illustrative and configurable.
Run from the repository root with an NVIDIA GPU:

```sh
julia --project=gpu_version -t 2,0 gpu_version/example/WheelPeriodic3d.jl
```

Output defaults to `gpu_version/output/wheel_periodic_3d`; use a new or empty
directory for each run. Geometry and host initialization can be checked without
CUDA using `gpu_version/test/wheel_periodic.jl`.

Set a physical periodic interval independently of the neighbor-grid cell size:

```julia
meta = SimulationMetaData{2, Float32}(
    SimulationName = "Periodic", SaveLocation = "output/periodic",
    Periodicity = PeriodicBoundary{2}(1; min = -0.011, max = 0.801, shift = (0, 0.3)),
    GPUFixedGrid = true, GPUGridExpansion = ((false, false), (true, true)),
)
```

This example wraps x into `[-0.011, 0.801)`: crossing the right edge raises
height by 0.3 m, and crossing the left edge lowers it. Omit `shift` for ordinary
periodicity. Axis indices follow the simulation coordinates (`x, y` in 2D;
`x, y, z` in 3D). Bounds are explicit physical faces, not grid-cell centers.
For a lattice with both end particles present, put the faces half a spacing
outside their extrema to avoid duplicate seam particles.

Pressure, continuity, viscosity, density diffusion, shifting and both mDBC
formulations use neighbors across the seam. No image particles or duplicate
output IDs are allocated. Positions are wrapped at accepted batch boundaries,
before fixed-grid freezing and output, and the cell list is rebuilt after a
crossing. The periodic axis cannot freeze particles. Other axes retain their
configured escape behavior; allow height expansion when using a height shift.
Both time-stepping schemes, CUDA graphs, buffer modes and position precisions
are supported. Periodic pair differences are formed in position precision and
then converted to the working precision (`:translated_absolute` in the
configuration report). `Periodicity = nothing` keeps the existing path.

Fixed boundaries stay stationary and must start inside the interval. Moving
walls keep their prescribed velocity; their owned ghosts translate with each
wrapped wall particle. Floating bodies wrap together when their center crosses
a face. All particle positions, full/half/previous centers and hinge anchors
receive the same translation, preserving rigid geometry, orientation, linear
and angular velocity, and torque arms. A straddling body is exported whole;
some of its particles can lie outside the primary interval until its center
crosses. Its periodic images still interact across the seam.

Currently one periodic axis is supported in 2D or 3D. Its length must exceed
twice the support radius `H`. A floating body's diameter plus `2H` must fit
inside the interval, and its initial center must be inside it. Existing mDBC
mode restrictions still apply (floating UpdatedMDBC requires nonperiodic free bodies).
This does not enable periodicity in the separate CPU package.

[Periodicity2d.jl](example/Periodicity2d.jl) generates the floor, step, baffle
and water columns from DualSPHysics 5.4 `examples/main/02_Periodicity`, mapping
its x/z plane to x/y. Defaults are `dx = 0.002`, 6 seconds and output every
0.06 seconds, with `XPeriodicIncZ = 0.3`, symplectic stepping, Wendland C2 and
artificial viscosity 0.2. It uses this solver's complex hydrostatic diffusion;
matching the geometry and periodic topology does not establish numerical
equivalence to DualSPHysics' integration, DDT and particle-exclusion policies.
The example needs no DualSPHysics files at runtime.

```bash
# From the repository root; optional arguments: output directory, spacing, duration
julia --project=gpu_version gpu_version/example/Periodicity2d.jl
julia --project=gpu_version -t 2,0 gpu_version/test/periodicity.jl
```

### Sinusoidal wave maker

[Wavemaker.jl](example/Wavemaker/Wavemaker.jl) adapts DualSPHysics example 06: a 3D tank,
sloping beach and sinusoidal piston, with periodicity across the tank width.
The editable geometry lives in [Geometry.jl](example/Wavemaker/Geometry.jl);
the [case guide](example/Wavemaker/README.md) describes the motion schedule, settings
and exported geometry. Defaults are `dx = 0.02`, 10 seconds and output every
0.1 seconds, using the reference's DBC particle layout, Fourtakas inner diffusion,
double positions and `DualSPHysicsSymplectic()` reference stepping. The generated
counts are 31,600 fixed, 30,000 moving and 401,600 fluid particles. The separate
reference scheme leaves the existing CPU-compatible integrators unchanged.
Running or including `Wavemaker.jl` starts the case. For customized calls to
`run_wavemaker(...)`, include `example/Wavemaker/WavemakerSetup.jl` instead.
Periodic DBC defaults to copies (`GPUPeriodicImages = true`), and
both runnable entry points enable `periodic_images = true`: dense,
GPU-generated periodic copies replace translated force queries while only
original particles are integrated and exported. The scheme default is
on. See the case guide for selecting the query backend and measuring the
implemented backend with whole-solver timings.

```sh
# From the repository root; optional arguments: output directory, spacing, duration
julia --project=gpu_version -t 2,0 gpu_version/example/Wavemaker/Wavemaker.jl
julia --project=gpu_version -t 2,0 gpu_version/example/Wavemaker/test_wavemaker.jl
```

### Wave maker driven by a measured signal

[WavemakerFile2d.jl](example/WavemakerFile2d.jl) adapts DualSPHysics example 07
(`07_WavemakerFile`) in a single file. In this 2D flume, a piston follows the
measured CIEMito paddle signal, and the waves shoal on a beach before running up
a vertical wall. The flume, piston and water are drawn as polygons in the file,
replacing the reference's STL structure. The beach has a 2 cm step at its toe
at x = 4 m and rises to z = 0.235 m at the wall (x = 6.045 m). The still water
depth is 0.31 m. The tank is sampled with `sampling = :conforming`, so the bed,
step, slope and wall have four smooth particle layers, without a lattice staircase.
The piston slides one spacing above the bed. At `dx = 0.005` the case has
4,448 wall, 770 piston and 50,713 fluid particles.

The example uses this package's defaults instead of the reference's
DualSPHysics-specific settings. These are Wendland C2 with `h = 2dx`,
`SymplecticTimeStepping()`, artificial viscosity `α = 0.01` and
`LinearDensityDiffusion()` with `δ = 0.1`. The sound speed is
`c₀ = 20√(g · 0.31)`. Boundaries retain the reference's DBC setting; positions
are stored in Float64. The piston signal is interpolated
linearly between its 0.025-second samples. The signal and CIEMito validation
data are bundled in
[example/data/wavemaker_file](example/data/wavemaker_file/README.md), with their
source notice and license. Water-column probes `WG1`–`WG3` at x = 1.38, 2.83 and
4.12 m are written to the output file. Subtract each probe's initial height to
compare with the experimental elevations.

```sh
julia --project=gpu_version -t 2,0 gpu_version/example/WavemakerFile2d.jl
```

The 10-second Float32 run took 161 s and 174,402 steps on an NVIDIA RTX A1000
Laptop GPU. Against the experiment from 1 to 10 s, sampled every 0.05 s, the
gauge RMSEs were 8.6, 8.7 and 9.1 mm, with correlations of 0.92, 0.91 and 0.87.
A DualSPHysics 5.4 GPU run of the distributed case gave 7.9, 8.3 and 8.9 mm, and
0.93, 0.92 and 0.87. The pressure integrals over the 54 wall-face particles,
including impact peaks of about 1 kN/m after the waves break, closely follow the
same DualSPHysics run. That run used the same pressure integral; the reference's
`ComputeForces` uses a different measure. No fluid particle crossed the bed or wall.

### Regular and irregular piston waves

[WavesPiston2d.jl](example/WavesPiston2d.jl) adapts all four variants of
DualSPHysics 5.4 example 09 (`09_WavesPiston`). A piston makes second-order
waves in 0.66 m of water. Select a 1:10 beach starting at x = 9 m and ending
at (19, 1) m, or a flat flume ending at x = 15.5 m with an absorbing zone
from x = 11 to 15.5 m. Reference x/z coordinates map to simulation x/y.
The default is the regular-wave beach case; running or including the file
starts its 30-second simulation.

```bash
julia --project=gpu_version -t 2,0 gpu_version/example/WavesPiston2d.jl beach regular
julia --project=gpu_version -t 2,0 gpu_version/example/WavesPiston2d.jl damping regular
julia --project=gpu_version -t 2,0 gpu_version/example/WavesPiston2d.jl beach irregular
julia --project=gpu_version -t 2,0 gpu_version/example/WavesPiston2d.jl damping irregular
```

Regular waves have height 0.15 m and period 2 s. The piston uses the same
second-order transfer function as `FloatingWavesPiston2d.jl`, with the
reference's smooth one-period ramp as in `Bathymetry2d.jl`. Irregular waves
use JONSWAP with significant height 0.15 m, peak period 2 s, peak enhancement
3.3, 1024 energy-stretched components and seed 1234, including second-order
interactions. The reference's fitted series start is 560.075 s and it has no
startup ramp. Its bundled 0.01 s motion history is interpolated linearly.
Runs are limited to the bundled motion/theory interval of 30 s. See the
[data provenance and regeneration instructions](example/data/waves_piston/README.md).
DualSPHysics is only needed to regenerate those tables.

The native polygons use four conforming wall layers and a piston whose wet
face is at x = 0, one particle spacing above the bed. At the default
`dx = 0.02`, the solver uses hydrostatic initial density, `h = 1.2√2 dx`,
Wendland C2 with `(0.1h)^2` regularization, artificial viscosity 0.01 with `boundary_factor = 0`, Fourtakas
inner density diffusion 0.1, no shifting, DBC and Float64 positions.
`DualSPHysicsSymplectic` selects the reference integrator and timestep rules;
its direct steps require `GPUUseGraph = false`, `GPUBoundaryForces = false`
and one lane per particle.

The damping variant passes a `DampingZone` as `SimDamping`. After each
completed step, it multiplies each fluid velocity component by
`max(0, 1 - dt * 10 * min((x - 11) / 4.5, 1)^2)` for 11 < x ≤ 16.5 m,
matching the reference's quadratic zone and 1 m overlimit. The general API
also supports oriented `DampingZone` planes, `DampingBox` side regions and
radial `DampingCylinder` regions, with per-component factors and multiple
zones. Box corners use the strongest active-side profile; box and cylinder
profiles follow the DualSPHysics squared ramp. All three shapes work with both
CPU-style integrators and CUDA graphs. Boundary, floating and frozen particles
retain their velocities.

When `SimDamping` is set, particle VTKHDF output also contains `DampingZones`
and `DampingProfiles` wireframe blocks. The zone block outlines the active
region. Plane extents are projected from the initial particle bounds because
planes are unbounded transversely; cylinder extents are similarly bounded only
for visualization along their infinite axes. Box zones use their configured
bounds. The profile block records reference values 0 and 1 and the spatial ramp
for each plane, active box side and cylinder. The per-step velocity multiplier
is `max(0, 1 - dt * rate * profile * factors[d])`. The zone wireframe uses the
same normalized weight for point coloring, with a fixed 0-1 ParaView color
scale. The generated ParaView state enables this array for coloring and labels
it as dimensionless. Both blocks are included in single-file and numbered
VTKHDF output and displayed as wireframes when damping is enabled.

Each variant writes to `output/waves_piston_<termination>_<waves>/`: particle
and grid VTKHDF series, the polygon geometry, gauges at x = 2, 6 and 10 m,
and a submerged velocity probe at (6, 0.4) m. `_Theory.csv` contains the
reference's first/second-order predictions at x = 6 m and 0.26 m below still
water. `_Comparison.csv` aligns them with the measured elevations (subtracting
each gauge's initial height) and velocity. Compare after the startup waves
have reached x = 6 m; the theory does not propagate the startup transient.
These tables support validation; they are not experimental data.

For customized runs, include the definitions instead of the entry point:

```julia
include("gpu_version/example/WavesPiston/WavesPistonSetup.jl")
result = run_waves_piston(termination = :damping, waves = :irregular,
    dx = 0.02, duration = 10, visualize = false)
```

Focused geometry, motion, damping, graph and four-variant CUDA regressions:

```bash
julia --project=gpu_version -t 2,0 gpu_version/test/waves_piston.jl
```

All four default-resolution cases were run for 30 s on an NVIDIA RTX 5080
with Julia 1.12.7. Each wrote 601 frames. No fluid particle crossed the bed,
piston or damping-case end wall in those frames, and no particle was frozen.
At x = 6 m, using outputs from 8–30 s without a phase adjustment:

| Termination | Waves | Total / fluid particles | Steps | Elevation RMSE vs second-order theory |
| --- | --- | ---: | ---: | ---: |
| Beach | Regular | 23,603 / 19,488 | 222,245 | 7.6 mm |
| Beach | Irregular | 23,603 / 19,488 | 221,418 | 10.6 mm |
| Damping | Regular | 28,384 / 24,768 | 219,821 | 7.2 mm |
| Damping | Irregular | 28,384 / 24,768 | 219,507 | 10.0 mm |

The fluid counts are close to the reference's; the four wall layers deliberately
add boundary particles. These results validate this resolution and setup;
they do not establish convergence or an exact match to the reference solver.

![Four piston-wave variants at 10 seconds, colored by fluid speed](example/WavesPiston/preview.png)

[Wave-gauge comparison with second-order theory](example/WavesPiston/theory_comparison.png).

### DualSPHysics 5.4 `20_Damping`

[Damping.jl](example/Damping.jl) builds the five physical configurations from
the installed v5.4 `20_Damping` XML files. `plane_mdbc` is the narrow flume
with its moving piston and damping enabled; `plane` is the same mDBC/piston case
with damping disabled as the control. `angle` releases the reference 3D water
block into a closed tank with an angled damping plane. `box` and `cylinder`
each reproduce the shallow pool plus falling fluid drop, with damped and
undamped tanks side by side. These use `DampingBox` and `DampingCylinder`,
respectively, not approximations made from intersecting planes.

```sh
julia --project=gpu_version -t 2,0 gpu_version/example/Damping.jl plane_mdbc
julia --project=gpu_version -t 2,0 gpu_version/example/Damping.jl plane
julia --project=gpu_version -t 2,0 gpu_version/example/Damping.jl angle
julia --project=gpu_version -t 2,0 gpu_version/example/Damping.jl box
julia --project=gpu_version -t 2,0 gpu_version/example/Damping.jl cylinder
```

The physical inputs follow the installed XML: `dp = 0.0125 m` for the narrow
flume (0.37 m width) and `dp = 0.005 m` for the other 3D cases; run durations
are 20, 3.5 and 2.5 s for the plane, angle and drop cases. The original
361-sample piston history is
bundled at [CaseDampingPlane_PistonMovement.dat](example/data/damping/CaseDampingPlane_PistonMovement.dat)
with its provenance. Both plane XML files use boundary method 2 (mDBC); the
`Not_mDBC` file disables damping for the control run. To keep runs practical,
pass a larger `dx` or shorter duration when testing:

```julia
include("gpu_version/example/Damping/DampingSetup.jl")
run_damping_case20(variant = :box, dx = 0.025, duration = 0.1,
    visualize = false, save_location = mktempdir())
```

The cases use this package's
`SymplecticTimeStepping()` and `LinearDensityDiffusion()` rather than importing
DualSPHysics' time-step or density-diffusion implementation; damping rates,
zones, fluid blocks, drops and paddle motion come from the reference inputs.

Focused damping-profile, physical-case construction, VTKHDF, CUDA-kernel and
short integration regressions:

```sh
julia --project=gpu_version gpu_version/test/damping.jl
```

### Floating box in a wave tank

[FloatingBox3d.jl](example/FloatingBox3d.jl) adapts DualSPHysics example 11
(`11_Floating`, `CaseFloating`) in a single file, following its
[video](https://youtu.be/hdgJJJ_5Mxo) and description: a 3D floating box in a
wave tank, periodic across the width, with a sinusoidal piston and δ-SPH. The
5.4 distribution's XML keeps the geometry but replaces the periodicity with side
walls. The tank is 16 m long, 6 m wide and 6 m high. The water fills it to 4 m;
its top particle layer lies at 3.9 m, as with GenCase's `fillbox`. The 0.3 m
piston stands at x = 0.7 m and moves as x = 0.5 sin(2π · 0.3 t), starting at
full speed into the tank. The 2 m box of 10 t starts half submerged, with its
centre at (11, 3, 4) m. The tank, piston, box and water are drawn as prisms and
sampled on one lattice. The bed and end wall have four particle layers, and the
piston slides one spacing above the bed. The periodic faces are at
y = −dx/2 and 6 − dx/2, so no particle row is duplicated at the seam. At
`dx = 0.1` the case has 53,760 wall, 12,000 piston, 9,261 box and 344,250 fluid
particles.

As in the previous example, the package's defaults replace the reference's
DualSPHysics-specific settings: `SymplecticTimeStepping()`, artificial
viscosity `α = 0.01` and `LinearDensityDiffusion()` (δ-SPH with `δ = 0.1`). The
kernel is Wendland C2 with `h = √3 dx`, the reference's `coefh = 1`. The sound
speed `c₀ = 20√(g · 3.8)` uses the sampled water column, as GenCase does.
Densities start hydrostatic. `RelativeWeight = 10000 / (m₀ N) ≈ 1.08` gives
the reference's `massbody`. Boundaries use DBC, and positions are stored in
Float64. `FloatingBox3D_Floating.csv` records the box's centre, velocity,
orientation and angular velocity. Water-column probes `WG1` and `WG2`, at
x = 6 m (between the piston and box) and x = 14 m (behind it), with y = 1 m,
are written to the output file.

```sh
julia --project=gpu_version -t 2,0 gpu_version/example/FloatingBox3d.jl
```

The 10-second Float32 run took 1,461 s and 35,304 steps on an NVIDIA RTX A1000
Laptop GPU. A DualSPHysics 5.4 GPU run gave the reference. It used the
distributed case's settings (Laminar+SPS, Fourtakas DDT 0.1), made periodic in
y with `YPeriodicIncZ = 0`. GenCase's BCC boundary lattice (`lattice
bound="2"`) offsets wall particles by ±dp/4, which cannot tile the periodic
seam. That run therefore used the cubic lattice and the four-layer walls drawn
here. Its water, piston and box particles coincide with this example's.

In both runs, the box first sinks from its 1 m draft. It then hangs fully
submerged, with its centre about 2.1 m above the bed, until the first wave crests
lift it towards the surface after 4 s. The comparison samples 0.1 to 10 s every
0.1 s. Surge, from −0.73 to 0.62 m, had an RMSE of 6.1 cm and a correlation of
0.993. Heave, down to −1.97 m, had an RMSE of 7.1 cm and a correlation of 0.990.
Pitch shows the same rocking of about ±10°, but its phase drifts after 6 s
(RMSE 4.3°, correlation 0.67). The largest pitch magnitude was 13.5° in the
reference and 11.7° here. Gauge elevations agree closely. `WG1` ranges from
−0.58 to 1.17 m, with an RMSE of 1.4 cm and a correlation of 0.9997. Behind the
box, `WG2` had an RMSE of 4.7 cm and a correlation of 0.996. No fluid particle
crossed the bed, end wall or piston.

### Floating boxes in flap and piston waves

DualSPHysics example 12 (`12_FloatingWaves`) checks a 2D floating box in waves
against two experiments, and each case is adapted here in a single file. As in
the previous examples, the flume, wave maker, box and water are drawn as
polygons. The tank is sampled with `sampling = :conforming`, so the bed and
beach have four smooth particle layers, without a lattice staircase. The wave
maker is four particles thick and starts one spacing above the bed. Its wet face
lies where the reference's does, so the box and water particles coincide with
GenCase's lattice. The top particle row of the water lies one spacing below the
0.4 m still water level, as with GenCase's `fillbox`. The data files are bundled
in [example/data/floating_waves](example/data/floating_waves/README.md), with
their source notice and license.

Both examples use the package's defaults: `SymplecticTimeStepping()`,
artificial viscosity `α = 0.01`, as in the 5.4 reference, and
`LinearDensityDiffusion()` (δ-SPH with `δ = 0.1`), where the reference uses
Fourtakas' diffusion term with the same coefficient. The kernel is Wendland C2
with `h = 1.2√2 dx`, the reference's `coefh = 1.2`. The sound speed uses the
reference's `coefsound` and the height of the sampled water column, as GenCase
does. Densities start hydrostatic. Boundaries retain the reference's DBC
setting, and positions are stored in Float64. The box's centre,
velocity, angle and angular velocity are written to
`<SimulationName>_Floating.csv`. Its angle is counterclockwise in the x-y plane,
so DualSPHysics' pitch and the roll of Ren et al. are its negative; the roll in
the Hadžić et al. data file has the angle's sign.
Water-column probes are written to the output file; subtract each probe's
initial height for the wave elevation.

#### Flap waves

[FloatingWavesFlap2d.jl](example/FloatingWavesFlap2d.jl) adapts
`CaseFloatingWavesVal` ([video](https://youtu.be/nwbS8QcDnm4)), validated
against Hadžić et al. (2005). A flap hinged on the bed at x = 0 follows the
bundled angle signal, within ±4.7°, for 10.9 s and then holds its last angle.
As in DualSPHysics, a positive angle turns the flap away from the water; at
1.5 s the flap particles coincide with the reference's to rounding.
The waves break on a 1:10 beach that starts at x = 4 m. The 10 × 5 cm box has
a relative density of 0.68 and starts with its bottom at 0.37 m, 3 cm below the
still water level. Probes `WG1` and `WG2` lie at the reference's elevation
points, x = 1.16 and 2.66 m. The video names Laminar+SPS viscosity, from version
4.4; the 5.4 case uses artificial viscosity. At `dx = 0.002` the case has
21,064 wall, 1,200 flap, 1,326 box and 595,041 fluid particles, against
GenCase's 594,842 fluid particles and the same box.

```sh
julia --project=gpu_version -t 2,0 gpu_version/example/FloatingWavesFlap2d.jl
```

The 15-second Float32 run took 4,791 s and 653,349 steps (84 million
particle-steps per second) on an NVIDIA RTX A1000 Laptop GPU. A DualSPHysics
5.4 GPU run of the distributed case, with 602,920 particles, took 10,652 s and
657,991 steps (37 million particle-steps per second). Sampled every 0.05 s, the
two runs nearly coincide. Heave, within ±4 cm, has an RMSE of 0.4 mm and a
correlation of 0.999. Roll, from −13° to 23°, has an RMSE of 0.18° and a
correlation of 0.999. The box drifts 15 cm here and 14 cm in the reference;
sway has an RMSE of 1.3 cm and a correlation of 0.982. `WG1` and `WG2` have
RMSEs of 0.6 mm and correlations of 0.999 and 0.998. Against the experiment,
the RMSEs here and in DualSPHysics are 2.5 and 2.4 mm at `WG1`, 5.0 and 5.5 mm
at `WG2`, 7.3 and 6.8 mm in heave, 4.3° and 4.4° in roll, and 10 and 7.5 mm in
sway, with correlations from 0.91 to 0.99 in both. No fluid particle crossed
the bed or flap.

#### Piston waves

[FloatingWavesPiston2d.jl](example/FloatingWavesPiston2d.jl) adapts
`CaseFloatingWavesVal2` ([video](https://youtu.be/VnBVXMVNV7s)), validated
against Ren et al. (2015). The piston's wet face starts at x = 0.205 m. It makes
regular waves 0.1 m high, with a 1.2 s period, by second-order wave maker theory
(Madsen, 1971): x = a₁ sin ωt + a₂ sin 2ωt, with a₁ = 4.03 cm and
a₂ = −0.31 mm. The file solves the linear dispersion relation for the stroke,
and the result matches the motion DualSPHysics writes for this case. The piston
starts at full speed, without a ramp, as in the reference. The beach rises
1.8 m over 7 m from x = 5 m. The walls end at 0.75 m, where the reference crops
its domain. The 30 × 20 cm box, of relative density 0.5, starts with its centre
at (2, 0.4) m. Probe `WG1` lies at x = 1 m, between the piston and the box. At
`dx = 0.005` the case has 6,415 wall, 600 piston, 2,501 box and 86,628 fluid
particles, against GenCase's 86,602 fluid particles and the same box.

```sh
julia --project=gpu_version -t 2,0 gpu_version/example/FloatingWavesPiston2d.jl
```

The 13.5-second Float32 run took 368 s and 311,257 steps (81 million
particle-steps per second) on an NVIDIA RTX A1000 Laptop GPU. A DualSPHysics
5.4 GPU run of the distributed case, with 91,115 particles, took 1,289 s and
319,143 steps (23 million particle-steps per second). Sampled every 0.05 s, the
two runs agree closely. The box drifts 0.94 m with the waves here and 0.92 m
in the reference; surge has an RMSE of 2.2 cm and a correlation of 1.000. Heave,
within ±5.5 cm, has an RMSE of 3.1 mm and a correlation of 0.995. Roll, from
−10° to 19°, has an RMSE of 1.0° and a correlation of 0.993. `WG1` has an RMSE
of 1.8 mm and a correlation of 0.998. Against the experiment, from 1.8 to
8.9 s, both runs miss the first wave's larger response before 2.5 s. After
that, heave and roll follow it, but the measured drift is faster: by 8.9 s the
box has moved 0.72 m in the experiment, 0.61 m here and 0.59 m in the
reference. Over the whole record, the RMSEs here and in DualSPHysics are 5.9
and 7.6 cm in surge, 19 and 18 mm in heave, and 3.2° and 3.6° in roll. No fluid
particle crossed the bed or piston.

### Wave run-up over an armoured slope

[WaveRunup3d.jl](example/WaveRunup3d.jl) adapts DualSPHysics example 17
(`17_WaveRunup`, `CaseWaveRunup`) in the single-file layout of
`Bathymetry2d.jl`. The reference is three-dimensional: a measured CIEMito
piston signal generates waves in 0.25 m of water, which run up a slope covered
by 98 fixed armour blocks. The example retains x/y/z coordinates and all block
orientations from the reference's scaled STL, with its −90° rotation about z
and translation by `(5.95, 0.37, 0)` m. The wedge rises 0.468 m over 0.884 m
and starts at x = 5.953 m. The bottom extends from x = −0.5 to 7 m; the
piston's wet face starts at x = 0 and its height is 0.55 m.

The native bed, piston and water prisms and the convex STL interiors share
one origin-anchored lattice at `dx = 0.008`. Boundary ownership excludes fluid
inside the slope and blocks and removes duplicate particles at overlaps.
There are 1,498,881 particles, including 1,060,530 fluid particles.
The bottom and piston have six layers to cover the `2h = 5.20dx` support;
the reference instead rasterizes thin boundary skins. Consequently this is
an adaptation of the physical case, with a different boundary particle layout.
The 46 transverse rows run from y = 0 to 0.36 m. As in the initialized
reference, periodic faces at −0.004 and 0.364 m give a period of 0.368 m.
The top water particle row is at z = 0.24 m; the sampled column height of
0.232 m sets `c₀ = 20√(g · 0.232)`. Densities start hydrostatic and positions
use Float64.

The piston follows `Mov_piston.dat` with linear interpolation until 15 s and
then holds zero displacement. The example removes the signal's identical
duplicate row at time zero. It uses DBC, Wendland C2 with `h = 1.5√3 dx`,
`SymplecticTimeStepping()`, artificial viscosity `α = 0.01` with zero boundary
factor, and Fourtakas inner density diffusion with `δ = 0.1`. These viscosity
and diffusion settings match Case 17; time integration uses the package's
normal symplectic scheme, as in `Bathymetry2d.jl`.

The 20 s run writes every 0.02 s to `output/wave_runup_3d/`, including particle
and occupied-cell output, the drawn geometry, four water-column probes at
x = 3.10, 3.20, 3.34 and 3.63 m (y = 0.18 m), and a binned free surface over
the beach. Subtract each probe's initial height to compare wave elevations
with the bundled experiment. The free surface shows the swash front using the
highest particle in each horizontal bin; it does **not** implement the
reference's seven inclined kernel-mass-threshold run-up gauges. Experimental
run-up is absolute height, with still water at 0.25 m.
See [data provenance](example/data/wave_runup/README.md). GenCase and a separate
DualSPHysics installation are not required to run the example.

Validation on Julia 1.12.7 and an RTX 5080 covered the 8 mm case through
0.15 s, including the first piston movement, plus an 8 s propagation check
at `dx = 0.016` with output every second. The latter completed 27,707 steps
with finite particle states and gauge records. At completion, fluid positions
were above the bed and densities were 992.1–1034.3 kg/m³. These are geometry and simulation
checks; the complete 20 s response and experimental run-up accuracy have not
been validated.

```sh
julia --project=gpu_version -t 2,0 gpu_version/example/WaveRunup3d.jl
julia --project=gpu_version -t 2,0 gpu_version/test/wave_runup.jl
```

### Waves over a bathymetry from XYZ points

[Bathymetry2d.jl](example/Bathymetry2d.jl) adapts DualSPHysics example 18
(`18_Bathymetry`, `CaseBathymetry2D`) in a single file. A piston makes regular
waves, 1.5 m high with a 4 s period, which cross a surveyed seabed and break on
its beach. The reference builds the bed with GenCase's `drawbathymetry`, and
the file follows the same steps with the bundled survey points. It moves them
to the reference's frame, scales their heights by 1.8 and keeps the 5,200
points of the selected area. Then it samples them on a 2 m grid over
200 ≤ x ≤ 260 m. As in the reference, the grid is extended upstream by flat
nodes 15 m high at x = 190 and 182 m and up to a 28 m beach crest at
x = 280 m, then moved by (−185, −30, −21) m. The 2D case is the grid row at
y = 32 m after the move, so the bed is straight between nodes 2 m apart. It
lies 6 m below the still water level at the piston and deepens to 8.6 m at
x = 43 m. From x = 51 m it rises steeply to a shelf 0.5 to 1.1 m deep between
x = 65 and 75 m, and then the beach climbs 7.5 m over 20 m.

GenCase does not document how it computes grid heights from scattered points.
Here they are interpolated linearly on a Delaunay triangulation of the points
(Meshes.jl's `DelaunayTesselation`, with a fixed seed). Along the section, these
heights differ from GenCase's by 19 cm RMS. The largest difference, 0.86 m, is
at x = 63 m, where the survey has no points within 2 m upstream of the node.
The survey file is bundled in
[example/data/bathymetry](example/data/bathymetry/README.md), with its source
notice and license.

The bed is sampled with `sampling = :conforming`, so it has four smooth
particle layers, without a lattice staircase. The piston's wet face stands at
x = 0.8 m, one spacing above the bed, and nothing closes the dry flume behind
it. The top particle row of the water lies one spacing below the still water
level, as with GenCase's `fillbox`. At `dx = 0.2` the case has 2,035 bed,
236 piston and 10,368 fluid particles, against GenCase's 236 piston and 10,308
fluid particles. The piston follows second-order wave maker theory for the
reference's nominal depth of 5.5 m. Its first harmonic is amplified by the
reference's `gainstroke` of 1.1, giving a 1.17 m stroke, and a ramp
r(s) = 6s² − 8s³ + 3s⁴, with s = t / 4 s, scales both harmonics over the first
period. The motion matches the one DualSPHysics writes for this case to 1 µm.

The example uses the package's defaults, as the previous examples do: Wendland
C2 with `h = 1.2√2 dx`, the reference's `coefh = 1.2`,
`SymplecticTimeStepping()`, artificial viscosity `α = 0.01` and
`LinearDensityDiffusion()` (δ-SPH with `δ = 0.1`). The reference uses
Fourtakas' diffusion term with the same coefficient. The sound speed is
`c₀ = 20√(g · 8.2)`, from the height of the sampled water column, as GenCase
computes it. Densities start hydrostatic. Boundaries retain the reference's DBC
setting, and positions are stored in Float64. The run
lasts 30 s and writes a frame every 0.1 s, as the reference does. Water-column
probes stand on the bed at x = 6 m, where DualSPHysics writes the theoretical
elevation, and every 5 m from x = 10 to 75 m. They give the water depth;
subtract each probe's initial depth for the wave elevation.

```sh
julia --project=gpu_version -t 2,0 gpu_version/example/Bathymetry2d.jl
```

### External forces

`SimExternalForces` adds prescribed acceleration histories to fluid groups,
following DualSPHysics 5.4 `examples/main/04_ExternalForces`. The implementation
lives in `src/ExternalForces.jl`; the interaction kernels are unchanged.

```julia
force = ExternalForce{3, Float32}(3;
    times = [0, 1, 3, 5],
    linear_acceleration = [(0, 0, 0), (0, 0, 15), (0, 0, 0), (0, 0, 0)],
    angular_acceleration = [(0, 0, 0), (0, 0, 0), (0, 2, 0), (0, 0, 0)],
    center = (0, 0, 0), global_gravity = true)
# Add SimExternalForces = force (or a tuple/vector of forces) to RunSimulation.
# Reference CSV files can also be read directly:
# force = ExternalForce{3, Float32}(3, "CaseForcesData_0.csv")
```

Markers use this package's `SPHGeometry.GroupMarker`, rather than the reference's
separate `mkfluid` numbering. Each selected marker must contain only fluid
particles, and can have one history. Fixed, moving and floating groups are
rejected. Other fluid groups retain their usual gravity. Forces use acceleration
units (m/s² and rad/s²), with seconds and metres for time and center.

Samples interpolate linearly and hold their first/last value outside the table.
`start_time` and `end_time` optionally restrict the inclusive active interval;
outside it the force and its gravity override are inactive. Set
`global_gravity = false` to cancel gravity for that group during the interval.
For 2D, linear vectors and centers have two components, and angular samples are
scalars, positive counterclockwise. Reference CSV columns are
`time;ax;ay;az;alpha_x;alpha_y;alpha_z`, with optional `#` comments. In 2D their
x/z coordinates map to x/y, and angular y changes sign; unused components must
be zero.

Angular terms reproduce the 5.4 source conventions: frame velocities start at
zero at the first table sample and accumulate each interval's **right-end**
acceleration, then interpolate linearly. Tangential, centripetal and Coriolis
terms run only when angular acceleration is nonzero. Coriolis follows the
reference's component-wise frame-velocity subtraction, including its asymmetry;
this is not the general `2ω × (v - v_frame)` expression. These details matter
when reproducing this case. Both time integrators, compact buffers, particle
sorting, Float32/Float64 physics, double positions and CUDA graph replay are
supported. Corrector forces use half-step positions, velocities and time; the
single-neighbor predictor carries the previous evaluated acceleration.

The driver samples each group's history once on the device at each evaluated
stage, then reuses the coefficients in its particle kernel. The existing
timestep kernel prepares the full- and half-stage samples together, avoiding
separate sampling launches during integration. The single-neighbor integrator
prepares only the half-stage sample; startup and rebuild derivative evaluations
sample their accepted state independently. Both integrators and CUDA graph
replay use this path. Low-level experiments can still use
`prepare_external_forces(...; sample_once = false)` for per-particle sampling.
Shared sampling does not change
endpoint holding, the inclusive active interval, gravity overrides or the
angular-acceleration gate.

Run the self-contained generated 3D example from the repository root:

```powershell
julia --project=gpu_version gpu_version/example/ExternalForces.jl
# Optional arguments: output directory, spacing, duration (defaults: 0.02 m, 5 s).
julia --project=gpu_version gpu_version/example/ExternalForces.jl output/forces 0.05 5
julia --project=gpu_version -t 4,0 gpu_version/test/external_forces.jl
```

The example generates a cubic container, central sphere and two water blocks in
Julia, then applies the reference's upward acceleration and angular oscillation
to the two fluid groups. It needs no DualSPHysics installation or input CSVs.
The container has three outer particle layers. This example demonstrates the
force contract; it is not a complete solver-to-solver trajectory equivalence
claim (boundary viscosity and other SPH operators can differ).

### Sloshing tank

`example/SloshingTank.jl` supports both variants of DualSPHysics 5.4
`examples/main/05_SloshingTank`. The lever near the top of the file is:

```julia
const SLOSHING_DRIVING_MODE = :rotation  # or :acceleration
```

`:rotation` is the default: the tank physically rotates about its bottom
midpoint `(0, 0)` following `CaseSloshingMotionData.dat`, with constant world
gravity and no external fluid acceleration. `:acceleration` keeps the tank
fixed and uses `CaseSloshingAccData.csv`. The same choice is available as
`run_sloshing_tank(; driving_mode = :rotation)`.

The example generates a closed 0.9 m
wide, 0.508 m high tank with a 0.093 m water layer directly from Julia polygons.
Reference x/z coordinates map to simulation x/y. Defaults are 0.002 m spacing,
8.35 seconds, 0.01-second output, symplectic stepping, Wendland C2,
`h = 0.91924√2 * dx`, artificial viscosity `α = 0.05`, and complex density
diffusion `δ = 0.1`. Automatic sound speed uses the sampled fluid depth, giving
`c₀ ≈ 28.1888 m/s` at the default spacing, as in the resolved reference case.
No solver source changes are needed.

```powershell
julia --project=gpu_version gpu_version/example/SloshingTank.jl
# Optional arguments: output directory, spacing, duration.
julia --project=gpu_version gpu_version/example/SloshingTank.jl output/sloshing 0.004 8.35
julia --project=gpu_version -t 4,0 gpu_version/test/sloshing_tank.jl
julia --project=gpu_version -t 4,0 gpu_version/test/prescribed_rotation.jl
julia --project=gpu_version -t 4,0 gpu_version/test/motion_stage_sampling.jl
```

Both original 167,001-sample histories are bundled under
`example/data/sloshing_tank/`, with its source notice and upstream license.
They are not resampled or replaced with synthetic sinusoids. The geometry needs
no input CSVs or DualSPHysics installation. In acceleration mode, linear input already contains
the changing gravity vector: `ExternalForce` disables global gravity for the
fluid group and applies the full linear/angular history. The tank stays fixed.
The acceleration-mode force center `(0.45, 0)` follows the reference XML; its explanatory
note instead describes the bottom midpoint. The example's `force_center`
keyword can select that alternative explicitly. Runs beyond the supplied
history are rejected.

The pressure probe at reference location `(-0.4461, 0.093)` rotates with the tank
in rotation mode. Its world positions are saved for every output frame. The
left/center/right vertical water-column probes are included in acceleration
mode. Pressure uses normalized SPH interpolation over fluid particles with the
simulation's kernel and smoothing length. The example uses three wall layers
at the default spacing and the solver's standard boundary viscosity; the
reference sets its separate boundary-viscosity multiplier to zero. Together
with other operator differences, this prevents a solver-to-solver or experimental
pressure-equivalence claim. Mode-specific default outputs are in
`output/sloshing_tank_rotation` and `output/sloshing_tank_acceleration`.

Physical rotation support lives in `src/PrescribedRotation.jl`. Low-level cases
can pass `SimRotation = RotationMotion(marker; times, angles, center)` to
`RunSimulation`, with `Moving` geometry and angles in radians, positive
counterclockwise. Absolute placement uses stable reference slots at the start,
half-step and accepted times; wall velocity is the derivative of the interpolated angle.
Endpoint angles are held with zero velocity beyond the table. This currently
supports nonperiodic 2D DBC cases; the rotating group cannot also use
`MotionDetails`. Motion tables retain Float64 precision with either physics
precision. Pressure and velocity probes accept a host `trajectory(time)`
keyword when their locations need to follow motion.

For translation, acceleration, sinusoidal/circular trajectories, file input
and hierarchical rigid motion, pass `SimMotion = PrescribedMotion(...)` or
`MotionSystem(...)`. This path supports nonperiodic 2D/3D DBC and both
integrators, plus translation-only `SimpleMDBC` and `UpdatedMDBC` cases, with
analytical wall velocities (and stage accelerations for `UpdatedMDBC` pressure
cloning) at the start, predictor and accepted times. Both mDBC modes keep their
ghost-normal offset fixed; prescribed rotations remain DBC-only.
Periodic DBC cases additionally allow independent translations
that leave the periodic coordinate unchanged, as in the wave-maker example.
Periodic rotations and parent hierarchies remain unsupported.
The [nine runnable Motion examples](example/Motion/README.md)
now reproduce the distributed DualSPHysics 5.4 Motion01–09 geometry and commanded
motion, opening animated polygon surfaces by default. Their Julia implementation
uses independent trajectory and transform abstractions. Actual-case geometry
and motion fixtures from GenCase/BoundaryVTK validate the matching scenes,
timelines, simultaneous tracks, instantaneous resets and file transitions.
The [upstream motion-engine comparison](test/reference/README.md) validates
representative positions for all nine patterns; finite-increment wall rates,
general event semantics and fluid-solver equivalence are not claimed.

```powershell
julia --project=gpu_version -t 2,0 gpu_version/example/Motion/Motion01.jl
julia --project=gpu_version -t 2,0 gpu_version/test/prescribed_motion.jl
julia --project=gpu_version -t 2,0 gpu_version/test/motion_examples.jl
```

For `SimRotation`, the timestep kernel samples the rotation table and computes sine/cosine once
for each of the start, half and accepted stages. Compact wall-particle kernels
reuse these three samples without separate preparation launches.
Reference-owner indices follow the cell-sort permutation using idle cell-list
scratch, without per-particle ID searches, sparse ID-indexed buffers, or
additional full-particle persistent arrays. Low-level callers that sort must
pass their prepared `rotation` to `rebuild_cell_list!`.
Standalone motion launches prepare their own samples by default. Sampling
buffers contain three rotation coefficient vectors and two samples per force
history; no additional particle-sized persistent arrays are needed. Stopped
steps leave these buffers untouched, and a step resumed after sorting samples
the retained timestep before applying motion.

`SimMotion` uses the same stage/sort lifecycle, caching three rigid poses and
their first two derivatives per hierarchy node. Its compact reference positions,
owner indices and group markers cover only the selected moving particles.

#### Stage-sampling performance experiment

Run the paired benchmark from the repository root (the default comparison
is against the original per-particle implementation):

```powershell
julia --project=gpu_version -t 2,0 gpu_version\benchmark\motion_sampling.jl --rounds=9 --duration=0.1 --dx=0.002
```

By default the benchmark loads the original particle-sampling kernels and driver from
git commit `2067c583521dd06d317b56a33beb957f0889684b` without changing the
worktree. That git object must be available locally. It uses the complete,
unresampled 167,001-entry sloshing histories, two warmup pairs per mode, and
alternating paired **complete** `RunSimulation` calls including setup, graph
preparation, sorting, readbacks, downloads and output finalization. It checks
exact ID-ordered particle state and every exported dataset, as well as matching
accepted time, steps, rebuilds, readbacks, output frames and frozen counts.
`--single-neighbor`, `--no-graph`, `--float64`, `--double-position`,
`--modes=rotation` and `--output=path.csv` select additional comparisons.

For the first shared-stage implementation (`f06a58d`, which still used separate
sampling launches), measurements on an NVIDIA RTX A1000 Laptop GPU with Julia
1.12.7, Float32 physics/positions,
CUDA graphs, deterministic sorting, `R = 1`, 24,902 particles and 5,422 steps:

| Mode | Original median complete run | Shared-stage median | Median paired ratio (stage/original) | Faster pairs |
|---|---:|---:|---:|---:|
| Rotation | 1.7962 s | 1.6600 s | 0.9231 | 9/9 |
| External acceleration | 1.7689 s | 1.7896 s | 1.0113 | 0/9 |

Rotation's paired ratio IQR was 0.9218–0.9242 (about 7.7% lower elapsed time);
external acceleration's was 1.0102–1.0115 (about 1.1% higher elapsed time).
Raw pairs are in `benchmark/motion_sampling_results.csv`. All pairs had exact
state/output equality. This is short-duration, shared-laptop evidence, not a
general speedup or long-run stability claim. The current timestep-fused
implementation removes the separate sampling launches used in that experiment.
Set `SPH_MOTION_BASELINE_COMMIT` to compare against a later committed driver;
CSV variants are labelled `baseline` and `current`.

The timestep-fused sampler was compared with both `f06a58d` and the original
`2067c58` on an NVIDIA GeForce RTX 5080 (driver 616.92), Julia 1.12.7, using the
same Float32, graph, sorting, history, particle-count and duration settings
above. Each comparison used two warmup pairs and nine alternating measured pairs:

| Baseline | Mode | Baseline median complete run | Current median complete run | Median paired ratio (current/baseline) | Faster pairs |
|---|---|---:|---:|---:|---:|
| Separate stage launches (`f06a58d`) | Rotation | 0.4461 s | 0.4098 s | 0.9162 | 9/9 |
| Separate stage launches (`f06a58d`) | External acceleration | 0.4313 s | 0.4117 s | 0.9544 | 9/9 |
| Per-particle sampling (`2067c58`) | Rotation | 0.4869 s | 0.4126 s | 0.8482 | 9/9 |
| Per-particle sampling (`2067c58`) | External acceleration | 0.4230 s | 0.4149 s | 0.9796 | 9/9 |

This is about 8.4% and 4.6% lower elapsed time than the separate-stage version,
and 15.2% and 2.0% lower than the original version, respectively. The paired
ratio IQRs against `f06a58d` were 0.9154–0.9214 for rotation and 0.9537–0.9567
for external acceleration. Every pair had exact ID-ordered particle-state and
exported-dataset equality, with matching work counts. Raw pairs are in
`benchmark/motion_stage_fusion_results.csv` and
`benchmark/motion_stage_fusion_original_results.csv`. These are measurements of
this case and device, rather than a general performance guarantee.

Three alternating pairs at a longer 1.0 s physical duration also matched
exactly, including 54,267 steps and 123 rebuilds for rotation, and 54,265 steps
and 104 rebuilds for external acceleration. Median paired elapsed time was
8.1% lower for rotation and 4.9% lower for external acceleration than `f06a58d`;
all six pairs were faster. Raw pairs are in
`benchmark/motion_stage_fusion_long_results.csv`. This checks a longer segment
of the same case, rather than full-history stability or other devices.

To reproduce the comparison with the separate-stage version from the repository root:

```powershell
$env:SPH_MOTION_BASELINE_COMMIT = "f06a58d0a7cc03235a9e15ce7cdec39db776d3eb"
julia --project=gpu_version -t 2,0 gpu_version\benchmark\motion_sampling.jl --rounds=9 --duration=0.1 --dx=0.002 --output=gpu_version/benchmark/motion_stage_fusion_results.csv
Remove-Item Env:SPH_MOTION_BASELINE_COMMIT
```

### Choosing the mDBC formulation

The fifth `SimulationMetaData` type parameter selects the boundary formulation:

| Mode | Behavior |
| --- | --- |
| `NoMDBC` | Original dynamic boundary conditions (default). |
| `SimpleMDBC` | Existing mDBC density extrapolation and determinant/Shepard fallback, unchanged. |
| `UpdatedMDBC` | Aaron English's *Updates on modified Dynamic Boundary Conditions (mDBC)*, 7th DualSPHysics Workshop, 20 March 2024, slides 13–17. |

For example, select the updated formulation with:

```julia
SimMetaData = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, UpdatedMDBC, StoreLog}(
    SimulationName = "UpdatedMDBC", SaveLocation = "output/updated_mdbc",
    SimulationTime = 1.0, OutputTimes = 0.02,
)
```

Use `SimpleMDBC` in the same position to retain the original method. Existing
examples continue to select their original mode. Both mDBC modes accept
`ParticleNormalsPath`, or generated `GhostPoints` and `GhostNormals`. The updated
mode requires valid ghost data for every wall particle. As elsewhere in this
package, `GhostNormals` stores the displacement from boundary to ghost, not just
a unit direction. Translating walls reconstruct their ghosts from that displacement.

In the uniform-resolution solver, `SimpleMDBC` also reconstructs floating-body
ghosts from the current particle position and the rotated initial body-frame
displacement at each evaluated stage. Accepted ghosts are refreshed after rigid
placement for output. This supports 2D and 3D translation/rotation with compact
or full ghost storage and CUDA graphs, without additional device arrays.
Experimental floating `UpdatedMDBC` and `UpdatedMDBCWithImpedance` now support
free rigid motion and initial holds in uniform nonperiodic 2D/3D runs. Their
pressure encoding, rigid acceleration and mirrored surface velocity are applied
consistently at the evaluated stages. The planar heave-only locks are also
supported. Other constrained modes and native multibody dynamics remain
unsupported. The rotating floating-ghost path also supports a single
fine-domain body in fixed 3D refinement with `UpdatedMDBC`.
`UpdatedMDBCNoPenetration` adds a one-sided near-surface normal contact force.
It applies equal and opposite forces to fluid and floating neighbors and uses
the same mirrored no-slip treatment as UpdatedMDBC. See
[SPHERIC Test 14](validation%20cases/spheric_test_14/README.md) for runnable
3D ([FreeHeave3D.jl](validation%20cases/spheric_test_14/FreeHeave3D.jl)) and
2D planar ([FreeHeave2D.jl](validation%20cases/spheric_test_14/FreeHeave2D.jl)) cases.

`UpdatedMDBC` provides:

* Divergence-of-position detection; an unsubmerged ghost switches off the wall's
  contributions to fluid interactions.
* Kernel support, determinant and condition-number checks, with Shepard fallback.
  The details omitted by the slides follow the
  [DualSPHysics mDBC2 implementation](https://github.com/DualSPHysics/DualSPHysics/blob/master/src/source/JSphCpu_mdbc.cpp):
  support threshold `0.1`, determinant threshold `0.001`, and scaled infinity-norm
  condition number `dx² ‖A‖∞ ‖A⁻¹‖∞ ≤ 50`. Very low support uses a reference-density
  floor on the Shepard estimate before cloning.
* Pressure cloning from ghost density and the normal component of gravity minus
  prescribed wall acceleration. Displacement is `xb - xg`, as in the reference
  implementation, so pressure increases towards a submerged bottom wall.
* Physical wall velocity `U` for continuity, matching the reference mDBC2
  density interaction. Mirrored no-slip velocity `2U - ug` is used for viscosity, which projects
  out only the mirrored relative normal velocity (`(2U - ug) - (((2U - ug) - U) · n) n`),
  preserving Galilean invariance when walls translate along their normal.
  Physical wall velocity remains separate, including in output.
  Viscosity uses the usual coefficient (boundary factor one).
  Earlier moving-square studies used mirrored velocity in continuity; that
  implementation mismatch is corrected.
* Corrections before both interaction stages, including with CUDA graphs, both
  time-stepping schemes, 2D/3D, either precision, and double-position storage.
  Cloned boundary density is not advanced through continuity or clamped by the
  time-step kernels, preserving negative boundary pressure.

Pressure cloning evaluates `P_g = EquationOfStateGamma7(ρ_g)` using the same
Tait gamma-seven EOS as fluid particles, adds `ρ₀ (g - a_w) · (x_b - x_g)`
(plus approach impedance when enabled), and inverts back to `ρ_b` via
`InverseEquationOfStateGamma7` (guarding `1 + P_b / C_b >= 1e-7`, i.e.
`P_b > -C_b`). Both fluid and cloned wall particles then evaluate pressure
uniformly with `EquationOfStateGamma7`, eliminating any EOS jump at arbitrary
depth or Mach number while preserving negative wall pressures.
Prescribed translation supports both `SimMotion` (`PrescribedMotion` /
`MotionSystem`, supplying exact analytical stage accelerations) and the existing
piecewise-constant `MotionDetails` API (where wall acceleration at a velocity
jump is a backward difference over the current step). Velocity-only walls have
zero geometric acceleration. Floating bodies are rejected in this mode: their
coupling is listed as future work in the presentation.
This implements the formulation; it does not reproduce the presentation's full
experimental validation campaign. To display negative pressures, pass a suitable
`ParaviewPressureRange`, for example `(-1000.0, 20000.0)`.

Focused analytical and CUDA regression tests (from the repository root):

```bash
julia --project=gpu_version gpu_version/test/updated_mdbc.jl
```

### Automatic ParaView visualization

With `VisualizeInParaview = true` and `ExportGridCells = true`, automatic ParaView
opening loads both the particles and cell grid in the same session and view.
The grid appears as a wireframe. This works with single-file VTKHDF output and
numbered VTKHDF file series; the generated state script can also be opened later.

Exported cells have edge length `H / GPUCellSubdivision` and include only cells
containing particles at each output frame, not empty cells or the neighbor-search
grid's stencil margin. Occupancy is computed from that frame's downloaded
positions, even between neighbor-list rebuilds. Adjacent occupied cells share
identical face coordinates in both single-file and numbered output; gaps appear
only where cells are empty. This visualization does not change neighbor-search
rebuilds or SPH results. The grid writer flushes early when its pending frames
reach the output memory budget.
The buffered grid writer reuses coordinate storage as cell counts change,
retaining capacity for later frames while exporting only the active coordinates.

Focused grid export tests (including ParaView reader checks when `pvpython` is
on PATH):

```bash
julia --project=gpu_version -t 2,0 gpu_version/test/grid_export.jl
```

Particles are colored by pressure when `Pressure` is exported, otherwise density.
`RunSimulation` fixes the pressure color range to `0` through `ρ₀ g h` Pa, where
`h` is the initial fluid height plus one particle spacing (`y` in 2D, `z` in 3D).
The fixed scale makes colors comparable across timesteps. For impact pressures
or a different scale, pass `ParaviewPressureRange = (0.0, 20000.0)` to
`RunSimulation`; negative lower limits are also supported. Values outside the
range use the endpoint colors. With zero gravity or no fluid, the state uses
the initial pressure data range, with a nonzero fallback for uniform data.
When generating a state directly, use
`AutoOpenParaview(metadata, constants, variables; pressure_range = (0.0, 20000.0))`.
The generated Python state's `pressure_range` can also be edited before opening.
The pressure legend is visible only when Pressure is selected for coloring.

### Using generated particles directly

`SPHGeometry` holds input particles in `geometry.Particles`, a `StructArray`.
Pass sampled positions directly without writing or reading CSV:

```julia
sampled = sample_particles(regions, constants.dx)
geometries = [SPHGeometry{2, Float32}(region.positions;
    Density = region.type == Fluid ?
        hydrostatic_density(region.positions, constants) : constants.ρ₀,
    GroupMarker = marker, Type = region.type)
    for (marker, region) in enumerate(sampled)]
particles = AllocateDataStructures(geometries, metadata)
```

Alternatively, use `Particles = StructArray((Position = positions,
Density = densities, ID = ids))`. IDs are one based and unique across groups;
when omitted they are assigned automatically after explicit IDs. Optional
`Velocity`, `GhostPoints`, and `GhostNormals` fields initialize the solver.
The group's `Type`, `GroupMarker`, `Motion`, and `Floating` settings still apply.
Allocation copies inputs and converts them to the simulation precision, so
geometries can be reused without being changed by a run.

Existing `CSVFile = path` calls remain supported: they load the `StructArray`
once when constructing the geometry, preserving CSV position precision and
converting zero based IDs. Allocation no longer reads files. The StillWedge
and other generated examples sample particles inside the same file that runs
the solver. Including or running that file starts the simulation. Their
previous `CSVFile` settings remain commented out.
The first-region ownership rule applies only when all regions are passed to
`sample_particles` together; CSV loading preserves every row, including
coincident positions. `write_particle_csv` writes coordinates and densities as
`Float64`, preserving `Float32` values when promoted for double-position runs.
Boundary normals can still be loaded separately with `ParticleNormalsPath`.
For `SimpleMDBC` or `UpdatedMDBC`, supplying `GhostPoints` and `GhostNormals` on every boundary
group also supports a run entirely from memory; cavity and 2D dam break use this.

### Generating a case from polygons (StillWedge 2D)

`example/StillWedgeMDBC.jl` generates the 2D still-wedge particles in memory and
runs the GPU solver. Including the file does the same thing. From the
repository root:

```bash
julia --project=gpu_version gpu_version/example/StillWedgeMDBC.jl
```

The tank is one polygon (floor and walls of 0.04 m carrying a hollow 45°
wedge with its tip at `(1.1, 0.26)` m; the inner V of the wedge shell continues
through the floor, so there is no boundary below the wedge), the water a
second polygon up to 0.5 m. The default run keeps those particles in memory.
`generate_still_wedge_2d_example` can still write them to an output directory:

* `StillWedge2D_Geometry.vtkhdf` – polygon cells with a `Region` cell array
  (`1` = tank, `2` = water); concave and holed faces are triangulated;
* `StillWedge2D_Dp<dx>_Bound.csv`, `..._Fluid.csv` – particles in the layout
  read by `SPHGeometry` (with `dx = 0.02` they reproduce `input/still_wedge/`
  exactly, densities included);
* `StillWedge2D_Dp<dx>_Particles.vtkhdf` – the same particles with `Density`,
  `Pressure`, `Type` and `GroupMarker` for ParaView.

Boundary particles start at `ρ₀`. Fluid particles start in hydrostatic
equilibrium: `hydrostatic_density` inverts the solver's equation of state
(`EquationOfStateGamma7`) for `P = ρ₀ g (water_level - y)`. By default the water
level is the highest fluid particle (the DualSPHysics convention); pass
`water_level` to override it, and the `SimConstants` of your simulation so that
`ρ₀`, `g` and `c₀` agree (the default matches `StillWedgeMDBC.jl`).

#### Optional Typst PDF summary

Use `write_simulation_report` to generate editable Typst source and a PDF
summary for a GPU run with fluid particles. The GPU project's `Typst_jll`
dependency provides the PDF compiler. See the
[report writer](src/SimulationReports.jl) and
[layout template](src/SimulationReportTemplate.typ).

Enable `StoreLog` in the simulation metadata so
`RunSimulation` writes `SimulationOutput.log` to `SaveLocation`. After the
run, pass the result and the same configuration objects to the report writer:

```julia
report_files = write_simulation_report(
    result,
    SimConstants;
    output_dir = SimMetaData.SaveLocation,
    simulation_time = SimMetaData.SimulationTime,
    metadata = SimMetaData,
    geometry = SimGeometry,
    kernel = SimKernel,
    viscosity = SimViscosity,
    density_diffusion = SimDensityDiffusion,
)
```

The report name defaults to `SimMetaData.SimulationName`. Pass
`simulation_name = "My report"` to override it, or `compile_pdf = false` to
generate the editable Typst source only. The returned `typ_path` identifies
the source file, and `pdf_path` identifies the PDF when compilation is enabled.

The StillWedge example generates both files by default. Set
`GeneratePDFReport = false` near the top of
`example/StillWedgeMDBC.jl` to skip report generation. Run from the repository
root:

```bash
julia --project=gpu_version gpu_version/example/StillWedgeMDBC.jl
```

`<SimulationName>_report.typ` and `<SimulationName>_report.pdf` are written to
the run's `SaveLocation`. For the example, look for `StillWedge_report.typ` and
`StillWedge_report.pdf` in `C:/TestSimulations/StillWedge2D_MDBC_GPU` unless
you change the output location. The report summarizes the run settings,
performance and solver diagnostics, plus minimum, mean and maximum final fluid density,
pressure and speed. Pressure statistics include the equation-of-state offset
from `SimulationConstants.BackgroundPressure`, which also appears in the
physical-constants table. Boundary particles are excluded from those statistics.
It reorganizes the logger's environment, model settings, effective GPU
configuration, memory accounting, output-frame progress and phase timings into
colored, labeled tables, with a guide explaining each component. It does not
paste the raw log into the PDF. The editable `.typ` source is kept alongside
the PDF.

To test report generation and PDF compilation with a synthetic simulation
result, run the following from the repository root. This test does not need
an NVIDIA GPU.

```bash
julia --project=gpu_version gpu_version/test/typst_report.jl
```

#### Particle sampling and geometry export

The particles come from `ParticleRegion` and `sample_particles`
(`src/ParticleGenerator.jl`): one lattice of spacing `dx` is laid over all
regions with `RegularSampling` and each lattice point goes to the first region
that contains it. Walls are listed first and own their outline, the fluid only
takes the open interior of its polygon, so boundary and fluid particles never
overlap and the fluid stops one spacing short of the walls and the free
surface. Pass `offset` to a `ParticleRegion` to shrink it by that distance (for
example `ParticleRegion("Fluid", water, Fluid; offset = 0.5dx)` keeps the fluid
at least half a spacing away from every edge, including slanted ones); a
negative `offset` grows the region. A `Float32` spacing such as
`SimConstants.dx` is sampled as the decimal it represents (`0.02f0` → `0.02`):
widening it to `0.019999999552965164` would drift the lattice off the wall
outlines and drop wall particles. `SavePolygonVTKHDF` writes convex polygons
without holes as n-sided cells; concave or holed faces use constrained
Delaunay triangulation to preserve their actual area. The single file
`SaveVTKHDF(path, points, ...)`
lives in `src/ProduceHDFVTK.jl`. The geometry tests run without a GPU:
`julia --project=gpu_version gpu_version/test/still_wedge_geometry.jl`.

### Generating the middle-square still-wedge geometry

`example/StillWedgeMiddleSquareMDBC.jl` generates the tank, hollow wedge,
water and fixed central block in memory and runs the GPU solver. Including
the file does the same thing. It does not read input CSVs:

```bash
julia --project=gpu_version gpu_version/example/StillWedgeMiddleSquareMDBC.jl
```

The tank and wedge use the StillWedge dimensions above. The fixed block is
0.4 m wide and 0.5 m high, with its lower-left corner at `(0.9, 0.36)` m; the
water excludes it. At `dx = 0.02`, sampling reproduces the reference case's
1,126 boundary and 2,300 fluid positions without copying them.

Output defaults to `gpu_version/input/still_wedge_middle_square_generated/`:

* `StillWedge_MiddleSquare_Geometry.vtkhdf` – polygon cells with `Region`
  labels (`1` = tank/wedge, `2` = water, `3` = fixed block); concave and
  holed faces are triangulated;
* `StillWedge_MiddleSquare_Dp<dx>_Bound.csv`, `..._Fluid.csv` – sampled
  particles for `SPHGeometry`, with hydrostatic fluid densities;
* `StillWedge_MiddleSquare_Dp<dx>_Particles.vtkhdf` – sampled points with
  density, pressure, type and group marker (`1` = all fixed boundaries,
  `2` = fluid).

The default generated files are included with the example. Pass an output
directory and optionally `dx` to regenerate at another resolution. The
original MDBC simulation inputs and ghost-node data remain unchanged.
The geometry tests need no GPU:
`julia --project=gpu_version gpu_version/test/still_wedge_middle_square_geometry.jl`.

### StillWedge performance

The [candidate-range investigation](benchmark/still_wedge_candidate_ranges.md)
records paired RTX 5080 timings and the experiments that led to enumerating
short interaction rows with a lane bit set. The StillWedge example enables
this traversal and accepts `short_row_bit_walk = false` for comparisons.
Every lane visits the same indices in increasing order, and each pair still
uses the live cutoff. Rows longer than 32 candidates use the ordinary stride.

Reusing unchanged output fields reduced the staged device-to-host payload
from 46.01 MB to 34.08 MB (25.9%) across 400 GPU frames in the four-second
StillWedge run on an RTX A1000 Laptop GPU. The CUDA profiler counted 2,800
copies before and 1,224 after. With the short-row walk enabled in both
variants, warm elapsed time was 1.4% lower at the median of 21 alternating
pairs. Final particle state and the saved particle and grid datasets matched
exactly.

The [occupied-grid reuse proposal](benchmark/still_wedge_grid_reuse.md)
describes how the output writer could reuse the grid mesh when consecutive
frames occupy the same cells.

The StillWedge example uses the original **symplectic** timestep scheme,
Float64 positions, Float32 force calculations, boundary forces, and its
0.01 s particle and grid output interval. Both neighbor evaluations are
retained. Despite the filename, this generated example selects `NoMDBC`
(the DBC path). Its
8 MB output queue avoids allocating the default 256 MB for this small case.
Including or running `example/StillWedgeMDBC.jl` defines `run_still_wedge` and
starts the symplectic case. Do not call `run_still_wedge()` again after
`include`; that starts a second run.

```julia
include("gpu_version/example/StillWedgeMDBC.jl")
```

The same-workload benchmark compares the original example, cleanup, interaction
kernels and driver at revision `2167212` with the current example. It includes
input preparation, cleanup, upload, stepping, logging, all particle/grid output
and closing. Julia/package loading, warmup, output verification and viewers are
excluded; unchanged geometry/physics helpers and installed dependencies are shared.
An identical-original control exposes timing noise. Final state and every exported
particle/grid dataset must match exactly, with 8,500 steps, 401 particle frames
and 400 nonempty grid frames.

Five paired runs on an RTX A1000 Laptop GPU measured about **1.004 s original
versus 0.808 s current**, a median paired **19.5% reduction**. This reflects the
retained cleanup improvement, not a faster interaction algorithm. The original
cleanup forces full garbage collection even for a fresh output folder; the current
cleanup only collects when a blocked deletion needs a retry. **The requested
50% runtime reduction was not achieved.** Experimental caches, cell tiling and
constant specialization did not justify a solver change.

Run from `gpu_version/`:

```bash
julia --project=. -t 4,0 benchmark/still_wedge_same_work.jl
# Fails unless current/original total runtime is at most 0.5:
julia --project=. -t 4,0 benchmark/still_wedge_same_work.jl --assert-half-runtime
```

Results are saved in `benchmark/still_wedge_same_work_results.csv`.
`run_still_wedge` also accepts `save_location`, `simulation_time`, `visualize`,
and `open_log_file` for noninteractive runs.

#### Radial diffusion bounds propagation

The radial helper shared by linear and zero-gravity linear diffusion propagates
the interaction gather's `@inbounds` context to its linear model's particle-type reads. Ordinary
standalone calls to linear radial diffusion still throw `BoundsError` for
invalid type indices; zero-gravity diffusion does not read types. This changes
no example settings or diffusion formula. `test/radial_bounds.jl` checks both
precisions in 2D and 3D. `benchmark/still_wedge_instructions.jl` clones the
current driver, configuration resolver, kernels and diffusion module to make
an otherwise identical checked baseline. An identical-source clone control
matches the packaged driver exactly.

On an RTX 5080 (Julia 1.12.7), Nsight Compute's `smsp__inst_issued.sum` for
active StillWedge radial interaction launches fell from 1,665,623 to 1,588,781
for the fused first interaction (4.61%) and from 1,391,377 to 1,300,698 for
the corrector (6.52%). Each used 379 blocks; these are issued warp instructions
for selected launches, not whole-solver instructions. Generated PTX instruction
counts fell from 493 to 477 and 263 to 244 respectively. Nine warmed,
alternating, unprofiled four-second complete-run pairs had a median optimized
to checked ratio of 0.989, range 0.939–1.063, faster in 5/9 pairs: no clear
small-case solver speedup.

Larger radial cases with Float32 physics, Float64 positions, cached interaction
fields and `GPUXCellSubdivision = 4` were measured over 0.01 s of physical time:

| Case | Particles | Paired complete-run ratio, median (range) | Faster pairs |
| --- | ---: | ---: | ---: |
| StillWedge DBC, 2D, dx=0.01 | 11,246 | 0.978 (0.913–1.109) | 3/5 |
| DamBreak, 3D, dx=0.02 | 17,446 | 0.988 (0.912–1.036) | 3/5 |
| DamBreak, 3D, dx=0.0085 | 171,496 | 0.937 (0.920–1.114) | 8/9 |

The large 3D case's median simulation-loop ratio was 0.925. These short runs
have different output schedules and are not substitutes for the four-second
StillWedge workload. The 128,775-particle zero-gravity moving-square control
matched exactly and had a 0.990 median complete-run ratio over five pairs;
that radial model does not read particle types.

The linear-diffusion runs **do not match bit for bit**. In the four-second
StillWedge comparison, initial particles, 8,499 steps, 3 rebuilds and 404
readbacks matched, but final state, accepted time and 9 of 50 particle/grid
HDF5 datasets differed.
The maximum position difference was 0.00364 m after four seconds (5.2e-9 m
at 0.01 s); the maximum density difference was 0.179 kg/m³. The same-source
clone control matched exactly, so this is associated with the compiled
annotation change, not the benchmark's module cloning. These measurements
show instruction savings, not exact numerical equivalence or a guaranteed
complete-run speedup. Reproduce with:

```bash
julia --project=. -t 2,0 test/radial_bounds.jl
julia --project=. -t 2,0 benchmark/still_wedge_instructions.jl --rounds=9 --duration=4 --timing-only
julia --project=. -t 2,0 benchmark/radial_bounds_cases.jl --rounds=9 --duration=0.01 DamBreak3D_dp0.0085
```

#### Default radial pressure-viscosity fusion

Pressure and artificial viscosity share one final gradient multiplication in
the radial interaction path. Reference interactions also use this force fusion
with `GPUInteractionFastMath = true`, independently of the selected diffusion
formula. `GPUInteractionFastMath = false` retains separate reference forces;
radial force fusion remains enabled. This does not change the default value of
`GPURadialInteractions` or switch reference runs to symmetric diffusion.

The implementation combines the scalar pressure and artificial-viscosity
coefficients before multiplying by the kernel gradient.
It preserves the model algebra but changes floating-point rounding. Wall
viscosity and particle-mass scaling are applied before that multiplication;
other viscosity models keep their original vector operations. DualSPHysics-style stepping retains its existing force
arithmetic as well. No new buffers, kernel launches or graph-cache settings
are needed. The resolved setting is `result.configuration.effective.force_fusion`.
Standalone `launch_interactions!` also accepts `fuse_reference_forces`, defaulting
to its `fastmath` option, for controlled comparisons. The historical measurements
below describe the original radial-only optimization; reference-path measurements
and validation are documented [separately](benchmark/reference_force_fusion.md).

[`benchmark/operator_fusion.jl`](benchmark/operator_fusion.jl) compares the
installed implementation against a cloned pre-fusion vector-force baseline.
It warms both variants, alternates paired complete runs, checks an
unmodified clone against the packaged solver exactly, and requires equal
step/rebuild/readback counts, particle identities and output shapes. Timings
include upload, stepping, logging and particle output, but exclude case/host
construction, compilation warmup and output verification. Final state is
compared by particle ID; exported dataset hashes also expose output differences.
The default maximum final-position drift is **0.1 particle spacings (`dx`)**.
This is an experiment's screening threshold, not a general accuracy guarantee.

On an RTX A1000 Laptop GPU with Julia 1.12.7 and CUDA.jl 6.4.2, using Float32
physics, Float64 positions, cached interaction fields, fast math, CUDA graphs,
`R=1` and `Rx=4`, final installed-implementation checks gave these paired complete-run
ratios (fused/baseline, lower is faster):

| Candidate / case | Physical time | Median ratio (range) | Faster pairs |
| --- | ---: | ---: | ---: |
| Force / 3D dam break, dx=0.02, 17,446 particles | 0.03 s | 0.9468 (0.8549-0.9610) | 7/7 |
| Force / 3D dam break, dx=0.0085, 171,496 particles | 0.03 s | 0.9703 (0.9363-0.9754) | 7/7 |
| Earlier force prototype / StillWedge mDBC, dx=0.02 | 4 s | 1.0102 (0.9329-1.0384) | 1/3 |
| Earlier unit-wall alternative / 3D dam break, dx=0.0085 | 0.03 s | 1.0147 (0.9814-1.0309) | 3/7 |

The large-case median complete-run times were 2.2461 s before and 2.1768 s
after, with a **2.97% median paired runtime reduction**. A separate confirmation
measured 3.36%. The small case's final 5.32% paired reduction was not stable
across runs: the preceding confirmation was 0.89% slower, so do not assume a
reliable small-case speedup.

At 0.03 s, the 171,496-particle 3D dam break's
maximum position difference was only `1.31e-5 dx`; at 0.3 s it grew to
**`0.517307 dx` (4.40 mm)**. This exceeded the original `0.1 dx` screening
threshold; fusion was subsequently accepted as the radial default with this
rounding/trajectory tradeoff. It is not a promise of a bounded error for other
cases or longer durations. The installed implementation reproduced that drift
with identical 3,382 steps, 80 rebuilds and 181 readbacks; maximum velocity,
density and acceleration differences were 0.0689 m/s, 2.62 kg/m^3 and
118.49 m/s^2 respectively. Four-second StillWedge **mDBC**
runs passed the position threshold (`0.002573 dx`) but did not show a clear
speedup; this is not the generated DBC example's workload. Force-fused state
and output are not bitwise equivalent, even with fast math disabled.

**Register usage did not decrease.** Separate compiled-kernel queries for the
same cases, at 128 threads per block, measured:

| Particles / lanes per particle | Pass | Registers/thread, baseline -> fused | Local bytes/thread, baseline -> fused |
| --- | --- | ---: | ---: |
| 17,446 / 2 | Fused gather + predictor | 56 -> 61 | 32 -> 32 |
| 17,446 / 2 | Corrector gather | 56 -> 56 | 0 -> 0 |
| 171,496 / 1 | Fused gather + predictor | 55 -> 56 | 32 -> 32 |
| 171,496 / 1 | Corrector gather | 55 -> 55 | 0 -> 0 |

These are CUDA function attributes, not PTX virtual-register counts or measured
occupancy. Local memory size alone does not establish spill traffic.
The timing benefit is not evidence of reduced registers or memory use.

The `--registers` report also counts `ld.local`/`st.local` in generated PTX and
`LDL`/`STL` in compiled SASS, using the same inlining and fast-math options as
the launched kernel. These are static instruction counts, not dynamic traffic
counters. On an RTX 5080, 128-thread runs of the 171,496-particle 3D dam break
used 56–64 registers/thread and had no local loads in the pair kernels. The
correctors had no local-memory frame or SASS local operations. The fused
predictor had a 32-byte frame and nine SASS local stores, but no local loads;
the stores were in CUDA's cold exception-reporting path (`@cuprintf`), not
register spill/reload traffic. The 365,656-particle 3D duckling likewise had
no pair-kernel local operations in either radial/cached or reference/uncached
resource runs. Do not remove bounds/error reporting or impose a register cap
based on the predictor's frame size; neither would address spills in these
measured variants.

The historical unit-wall alternative (skipping multiplication by a wall factor
of one) matched state and output exactly but did not establish a reliable
large-case speedup. It remains benchmark-only. `--candidate=unit-wall` now tests
that alternative against the installed force-fused solver.

Raw paired measurements are in
[`operator_fusion_production_results.csv`](benchmark/operator_fusion_production_results.csv)
and
[`operator_fusion_confirmation_results.csv`](benchmark/operator_fusion_confirmation_results.csv),
with compiled resource counts in
[`operator_fusion_registers.csv`](benchmark/operator_fusion_registers.csv)
and the longer-run state comparison in
[`operator_fusion_validation_results.csv`](benchmark/operator_fusion_validation_results.csv).
Earlier experiments are in
[`operator_fusion_results.csv`](benchmark/operator_fusion_results.csv),
[`operator_fusion_long_results.csv`](benchmark/operator_fusion_long_results.csv)
and [`operator_fusion_unit_wall_results.csv`](benchmark/operator_fusion_unit_wall_results.csv).
The reference-path and strict uncached checks are recorded separately in
[`operator_fusion_reference_results.csv`](benchmark/operator_fusion_reference_results.csv)
and [`operator_fusion_strict_results.csv`](benchmark/operator_fusion_strict_results.csv);
those short controls validate behavior, not performance.

Run from the repository root:

```powershell
julia --project=gpu_version -t 2,0 gpu_version\test\radial_benchmark.jl
julia --project=gpu_version -t 2,0 gpu_version\benchmark\operator_fusion.jl --rounds=7 --duration=0.03 --output=gpu_version\benchmark\operator_fusion_production_results.csv
julia --project=gpu_version -t 2,0 gpu_version\benchmark\operator_fusion.jl --rounds=3 --duration=4 --output=gpu_version\benchmark\operator_fusion_long_results.csv StillWedge2D_MDBC_dp0.02
# Explicit screening threshold for the accepted longer-run comparison:
julia --project=gpu_version -t 2,0 gpu_version\benchmark\operator_fusion.jl --rounds=3 --duration=0.3 --max-position-dx=0.6 DamBreak3D_dp0.0085
julia --project=gpu_version -t 2,0 gpu_version\benchmark\operator_fusion.jl --registers --duration=0.03
julia --project=gpu_version -t 2,0 gpu_version\benchmark\operator_fusion.jl --candidate=unit-wall --rounds=7 --duration=0.03 --output=gpu_version\benchmark\operator_fusion_unit_wall_results.csv DamBreak3D_dp0.0085
```

`SingleNeighborTimeStepping()` remains an explicitly selected alternative:
it changes integration and must not count as an equivalent-workload speedup.
The earlier scheme comparison measured about 1.52x throughput, but changed final
positions by up to 0.021 m and pressure by 521 Pa. To reproduce that separate
comparison, use `benchmark/still_wedge_speed.jl --compare-schemes`; its optional
`--assert-1.5x-throughput` flag checks throughput only, not a 50% runtime reduction.

With `GPUUseGraph = true`, the solver caches graphs of 1, 2, 4, 8, 16, and 32 steps
and composes each host batch from them. Each step still checks the device stop
flag, so output deadlines and cell-list rebuilds use the same decisions.
Before the first capture, the solver launches the exact step kernels with a
separate inactive device state. This finishes first-use compilation and
linking without advancing particles, body state, reductions or simulation
time. Preparation runs again after graph invalidation. In particular, this
keeps CUDA.jl's synchronous kernel-relocation copies outside capture, avoiding
the startup `ERROR_STREAM_CAPTURE_IMPLICIT` (906) fallback.
The [preparation benchmark](benchmark/graph_preparation.md) removed that
fallback in three fresh-process StillWedge runs; warm complete-run medians
were 0.328 s without preparation and 0.330 s with it, so this is a startup
reliability improvement with a small measured overhead in that case.
With double positions, the final step writes the cell-relative positions of
the next step; for DBC, prescribed motion refreshes those of the moved
particles in its preparation kernel. Reciprocal densities are computed on demand in
the interaction kernel. The package also precompiles this
StillWedge configuration to reduce compilation on the first run of a session.

For DBC, prescribed motion shares start-state position preparation in the
symplectic scheme and the half-step predictor in the single-neighbor scheme.
The order of the two motion increments is preserved. mDBC retains its separate
motion launch because boundary correction needs the moved geometry first.
With at most 256 particles, final integration and timestep metadata commit
share one block; its reduction barrier completes all particle writes before
committing. Larger grids retain a separate commit launch, and timestep
finalization remains separate because it consumes all blocks' reductions.
Floating bodies remain supported in both schemes: final rigid placement
finishes before the next timestep kernel runs.

Control-state readback queues the floating-point and integer downloads into
pinned host mirrors on the current CUDA stream, then waits once for both.
The mirrors and device buffers stay GC-rooted through completion; `readback!`
still returns a complete host state and preserves timestep/stop-flag decisions.
Pinning failures now propagate from `StepState` construction rather than
silently falling back to pageable storage.

Run the focused readback checks (both precisions, stream changes, graph replay,
50,000-step clock accumulation and rebuild/output stop transitions) from the repository root:

```bash
julia --project=gpu_version gpu_version/test/step_state.jl
```

Compare against the original two synchronized `copyto!` calls, changing only
readback in an otherwise identical driver:

```bash
julia --project=gpu_version -t 2,0 gpu_version/benchmark/step_state.jl --rounds=61 --duration=4
```

This benchmark warms both paths twice, alternates their order, and reports
idle readback latency separately from complete solver time (including setup,
uploads, graph construction, stepping, and particle/grid output and closing).
Geometry sampling, host particle allocation, logger creation/closing, and
output verification are outside the timed `RunSimulation` call.
Each pair must have identical accepted particle state, exported datasets,
accepted time, step/rebuild/readback counts. The solver readback timer also
includes pending device work, so it is not an isolated transfer-latency metric.
Results go to `benchmark/step_state_results.csv`; `--float64`,
`--single-neighbor`, and `--no-graph` select additional validation configurations.

On 2026-10-22, Julia 1.12.7 on an RTX A1000 Laptop GPU (driver 596.58)
measured the following over 61 warmed, alternating pairs:

| Metric | Two synchronized copies | Queued copies, one wait |
| --- | ---: | ---: |
| Median idle readback latency | 30.945 microseconds | 17.254 microseconds |
| Median complete solver time | 0.776225 s | 0.770100 s |

The median paired idle-latency reduction was **45.6%**; the median paired
complete-run reduction was **0.65%**, with the queued path faster in 46/61
pairs. The paired total-time ratio IQR was 0.9863-0.9999, with individual
ratios ranging from 0.9697 to 1.1171 (all samples retained). This is a small,
workload-specific end-to-end benefit, not a bandwidth or universal speedup
claim. Every run used 3,027 particles, Float32 physics, Float64 positions,
symplectic stepping, CUDA graphs, `R = 1`, and 4 s simulated with 0.01 s
output intervals. Both variants accepted exactly 8,500 steps, 3 rebuilds,
and **405 readbacks of 20 + 48 bytes**, with identical final particle fields
and every exported particle/grid dataset. Raw data:
[step_state_results.csv](benchmark/step_state_results.csv).

Reproduce the warm complete-loop benchmark, including rebuild checks and
host synchronization, with:

```bash
julia --project=. benchmark/orchestration.jl
```

It compares the original driver at `c47b34b` (or a revision supplied as the
first argument) with the current driver, using 128 and 1,024 particles,
prescribed motion, both schemes, and host batch limits of 8, 32, and 128.
Graph batches are capped at 32 steps to bound capture size; host batches can
compose several graphs. Output deadlines and estimated rebuild intervals
still bound the usable batch. A second measurement uses a short output
interval to show that requesting a larger batch does not override a deadline.

On an RTX 5080 with Float32 physics and Float64 positions, the warm medians
were as follows (microseconds per step). The baseline uses a host batch of
32 and the original eight-step graph cap.

| Particles | Scheme | Baseline | New, host batch 32 | New, host batch 128 |
| --- | --- | ---: | ---: | ---: |
| 128 | Symplectic | 22.00 | 19.61 | 18.57 |
| 128 | Single neighbor | 16.05 | 14.22 | 13.00 |
| 1,024 | Symplectic | 30.42 | 28.44 | 26.02 |
| 1,024 | Single neighbor | 19.52 | 18.97 | 17.20 |

These runs had identical particle states, step counts, and rebuild counts.
With the short 0.001 s deadline, the largest captured graph was only two
steps even when the host batch limit was 128. Results exclude compilation,
initial graph capture, and file output; larger graphs add startup work, and
benefits depend on the particle count and intervals. Full timings and actual
graph sizes are in `benchmark/orchestration_results.txt`.


Benchmark the generated case with its normal particle and grid outputs:

```bash
julia -t 8,0 --project=gpu_version gpu_version/benchmark/still_wedge_speed.jl
julia -t 8,0 --project=gpu_version gpu_version/test/gpu_execution.jl
```

Without `--compare-schemes`, the benchmark retains its symplectic tuning sweep.
It warms each setting before measuring three interleaved repeats
and reports particle-state differences from the automatic kernel settings.
Use warmed timings to compare stepping performance; launching Julia and
compiling a changed package are separate costs.

See [the StillWedge benchmark report](benchmark/still_wedge_performance.md) for
historical symplectic measurements and validation on an RTX 5080.

### Device-resident cell-list rebuilds

Cell-list bounding boxes and dynamic grid metadata are reduced and validated
on the GPU. Conditional preparation after a timestep batch returns its grid
header through the existing timestep readback. The simulation driver performs
no separate bounding-box or grid-status readback. Standalone
`update_cell_list!` calls still synchronize to read a small status/header.
Nonfinite positions, coordinate/cell-count overflow, and `GPUMaxCells`
violations stop before histogram/scatter/gather launches.

Reduction and scan storage is preallocated for normal rebuilds. Capacity
growth allocates replacement buffers on the host and invalidates cached step
graphs before continuing. Host launch allocations, timestep stop-state
readbacks, resume/output slot writes, and output transfers remain. Dynamic
origins/dimensions, rounding, stencil margins, deterministic sorting, and
asymmetric density-diffusion orientation retain the original semantics.

Step graphs support alternating particle buffers. Conditional preparation,
capacity handling, rebuilding, and ghost/floating index compaction remain
outside production step graph capture. Tests also cover capturing only the
prevalidated rebuild enqueue phase with fixed dimensions and stable pointers;
dimension/capacity changes require recapture.

On the measured RTX 5080, repeated rebuilds sharing the timestep readback were
23–31% faster, while complete moving-square runs improved by about 3% in paired
medians. A Float64 3D complete run was 0.4% slower, and the stationary control's
standalone rebuild was 3.3% slower. See the
[validation and performance report](benchmark/cell_list_rebuild_performance.md)
for configurations, raw results, synchronization evidence, allocation limits,
and untested comparisons. Run focused GPU checks with
`julia --project=. test/cell_list_rebuild.jl`, or reproduce interleaved baseline
comparisons with `julia --project=. benchmark/cell_list_rebuild.jl --profile`.

### Fixed grid and directional expansion

Set `GPUFixedGrid = true` in `SimulationMetaData` to keep the neighbour grid
defined by the initial particle geometry (including fluid, fixed, moving and
floating particles). The first rebuild runs before time integration and fixes
the initial cell bounds, with the usual stencil margin. The default remains
the dynamic grid, `GPUFixedGrid = false`.

```julia
# Keep all initial bounds fixed in 2D.
meta = SimulationMetaData{2, Float32}(
    SimulationName = "FixedTank", SaveLocation = "output",
    GPUFixedGrid = true,
)

# Alternatively, allow growth only in +y; keep -x, +x and -y locked.
meta.GPUGridExpansion = ((false, false), (false, true))
```

`GPUGridExpansion` contains one `(negative, positive)` Boolean pair per axis,
in `(x, y)` or `(x, y, z)` order. Its default locks every side. For example,
`((false, true), (false, false), (true, true))` allows only `+x` and both
`z` directions in 3D. Expansion requires `GPUFixedGrid = true` and is driven
by particle positions at rebuild time. Allowed sides grow as needed and never
shrink, so previously allocated domain cells remain part of the grid.

A particle crossing a locked side becomes permanently `Frozen` at the next
grid check between timestep batches, before further steps or output. Freezing
forces a rebuild even when the displacement threshold has not been reached.
Its detected position, density and pressure are retained. Velocity and
acceleration become zero, and it no longer contributes to SPH interactions,
motion or timestep limits. Frozen particles remain in output with `Type = 5`.
If any particle of a floating body crosses a locked limit, the entire body
freezes, preserving its rigid shape and stopping its body state.

Each event is written to `SimulationOutput.log`, including with `NoLog`: the
number of newly frozen particles, cumulative count, simulation time, step,
particle IDs, group markers, positions and crossed limits. Each particle is
reported once. Group members frozen along with an escaped floating particle
are identified as frozen because their body crossed a limit. Routine progress
logging remains controlled by the existing log mode.

Bounds use the existing rounded cell coordinates with edge
`H / GPUCellSubdivision`, rather than exact
position extrema. The stencil margin is reserved for neighbour traversal;
it is not extra space for particles to escape into. This option constrains
the search domain and does not add physical walls or remove frozen particles.

Active particles are still rebinned and sorted at rebuilds. Their cell rounding,
pair order and interaction arithmetic are unchanged. Grid output still includes only
cells occupied by the current output frame. `GPUMaxCells` also limits
directional growth, and capacity growth invalidates captured graphs as usual.
Nonfinite positions and coordinate overflow remain explicit errors rather than
freeze events.

Fixed bounds avoid repeatedly changing the grid shape; unchanged bounds also
skip dimension and cell-count calculations. The position bounding-box check
and dense-grid scans remain necessary. A retained grid can contain more empty
cells than a shrinking dynamic grid, so this option does not guarantee a speedup.

Low-level callers can use `CellListWorkspace{D, T}(n; fixed_grid = true,
expansion = ((false, false), (false, true)))` for the 2D example above. The
first successfully consumed preparation defines the bounds; keep the support
radius constant for that workspace's lifetime. Position-only cell-list calls
retain a clear locked-side error because they have no velocity/type state to
freeze. Use the simulation driver or `rebuild_cell_list!` with GPU particles
for automatic freezing.

Run focused regressions from the repository root:

```bash
julia --project=gpu_version -t 2,0 gpu_version/test/fixed_grid.jl
julia --project=gpu_version -t 2,0 gpu_version/test/frozen_grid.jl
julia --project=gpu_version -t 2,0 gpu_version/test/cell_list_rebuild.jl
```

Benchmark warmed solver intervals (setup and output excluded) with:

```bash
julia --project=gpu_version -t 2,0 gpu_version/benchmark/fixed_grid.jl
```

The benchmark alternates dynamic/fixed variant order and requires identical
particle states, steps, rebuilds and readback counts for each measured pair.
The [initial RTX 5080 measurement](benchmark/fixed_grid_results.md), recorded
before frozen-particle checks were added, found no clear elapsed speedup in
MovingSquare2D. Use the benchmark above to measure the current implementation.

### Generating the 2D DamBreak case

`example/Dambreak2dMDBC.jl` generates the 2D dam-break particles in memory and
runs the GPU solver. Including the file does the same thing. It uses the same
lattice sampling and hydrostatic initialization as the StillWedge example:

```bash
julia --project=gpu_version gpu_version/example/Dambreak2dMDBC.jl
```

The default geometry is a 4 m × 3 m tank with 0.06 m walls and a 1 m × 2 m
water column. Output defaults to `gpu_version/input/dam_break_2d_generated/`;
pass a simulation's `SimConstants` to
`generate_dam_break_2d_example` when a different `c₀`, `ρ₀`, or `g` is used.

### Generating the 2D MovingSquare case

The [SPHERIC Test 06 validation case](validation%20cases/spheric_test_06/README.md)
([MovingSquare.jl](validation%20cases/spheric_test_06/MovingSquare.jl)) uses the
official motion and separate pressure/viscous drag reference tables at
Re = 50, 100 and 150.

`example/MovingSquare2d.jl` generates the closed tank, fluid and moving square
in memory and runs the GPU solver. Including the file does the same thing.
The tank is 10 m × 5 m with 0.04 m walls; the 1 m square starts at `(1, 2)` m:

```bash
julia --project=gpu_version gpu_version/example/MovingSquare2d.jl
```

The example samples particles at its configured `dx` and opens a motion preview
in ParaView when `paraview` is on `PATH`. `generate_moving_square_2d_example`
can still write CSV and VTKHDF files, but including the example starts the solver.

To preview a prescribed motion before running the simulation, write a temporal
VTKHDF `PolyData` file. `motions` maps region names to `MotionDetails`, and
`times` gives the frame times in seconds:

```julia
using SPHExampleGPU
using StaticArrays: SVector

tank = outline(rectangle((0.0, 0.0), 10.0, 5.0);
               thickness = 0.04, side = :outward)
square = rectangle((1.0, 2.0), 1.0, 1.0)
motion = MotionDetails{2, Float64}(
    Velocity = 2.8,
    StartTime = 0.0,
    Duration = 3.0,
    Direction = SVector{2, Float64}(1.0, 0.0),
)
SavePolygonMotionSequence(
    "MovingSquare2D_Motion.vtkhdf",
    (; tank, square);
    motions = (; square = motion),
    times = 0.0:0.1:3.0,
)
```

This writes a single temporal VTKHDF `PolyData` file with the polygon geometry
and time steps. Regions omitted from
`motions` remain fixed, as do regions whose `MotionDetails` has
`MoveParticles = false`. The preview follows the prescribed translation only;
it does not predict fluid interactions.

### 2D lid-driven cavity (Re = 100)

`example/LidDrivenCavity2d.jl` generates the cavity particles and ghost nodes
in memory and runs the GPU solver. Including the file does the same thing.
It sets up the square, fluid-filled cavity from the
Rocky 2025 R1 SPH verification manual. The cavity is 1 m × 1 m; the bottom
and side walls are stationary, while the top boundary moves at 1 m/s in `+x`
without changing its position. The lid spans the complete 1.1 m outside width
of the tank and overlaps both side walls. The sample spacing is 0.01 m, wall
thickness 0.05 m, and simulation duration 60 s.

The configuration specifies an initial density of 10 kg/m³, dynamic viscosity
0.1 Pa·s, and sound speed 10 m/s. The solver takes kinematic viscosity, so the
example sets `ν₀ = μ/ρ₀ = 0.01 m²/s`, which gives `Re = ρ₀ U L/μ = 100`.
It uses zero gravity, laminar (Morris) viscosity, `CFL = 0.2`, and a
Wendland C2 kernel with `h = 1.2√2 dx` (the manual does not specify a kernel
or smoothing length). The thermal model and the 3D periodic thickness are not
represented in this 2D solver case.

The lid uses `MotionDetails(...; MoveParticles = false)`: its boundary
particles retain their positions while carrying the prescribed velocity used
in the no-slip viscous interaction. This differs from a moving body, whose
particles translate with the prescribed velocity.

Three choices stabilize the cavity run:

* **mDBC walls.** The generator writes one ghost node per wall/lid particle in
  `LidDrivenCavity2D_Dp<dx>_GhostNodes.csv`, mirrored across the wetted face
  into the fluid; corner particles mirror across both faces. With plain DBC,
  the sliding lid and fixed side-wall particles have different prescribed
  velocities, so their wall-wall continuity terms grow corner densities
  exponentially, over-pressurize the corners, and push fluid out of the
  cavity. mDBC interpolates boundary density from fluid neighbours and avoids
  this DBC failure.
* **Zero-gravity linear density diffusion** (`δᵩ = 0.1`) suppresses density
  drift and prevents the fluid under the lid from rarefying and seeping into
  it.
* **Planar shifting**, the DualSPHysics setting for internal flows, keeps the
  fluid particles evenly distributed and improves the velocity profiles.

The GPU run disables `GPUBoundaryForces`, since the fixed/prescribed walls do
not respond to their reaction accelerations. Including those unused
accelerations in the global time-step constraint shrinks `dt` dramatically.
It also uses `GPUMaxStepsPerSync = 256` and writes frames every 0.5 s by
default. Set the `mdbc`, `density_diffusion`, or `shifting` keyword to `false`
in `run_lid_driven_cavity_2d` to disable each option for comparison.

At `dx = 0.01`, the full 60 s run takes about 54 s on an RTX A1000 laptop GPU
(176,758 steps). Fluid density stays within about 5% of `ρ₀`. At `t = 60 s`,
the centreline profiles agree with Ghia, Ghia & Shin (1982) to within
`0.016 U` for `u(y)` on `x = 0.5` and `0.017 U` for `v(x)` on `y = 0.5`.

```bash
julia --project=gpu_version gpu_version/example/LidDrivenCavity2d.jl
```

Including that file also starts the run. Optional arguments are
`[save_dir] [dx] [duration] [input_dir]`. Particles and ghost nodes are sampled
in `run_lid_driven_cavity_2d`. The simulation writes velocity, density and
pressure frames to `C:\TestSimulations\LidDrivenCavity2D_GPU` by default.

### 2D periodic Poiseuille flow

`example/Poiseuille2d.jl` matches **DualSPHysics 5.4 `examples/main/15_Poiseuille`**.
The channel is 5 mm long and 1 mm high, centred at y = 0. Its 20 µm
spacing gives exactly **12,750 particles: 12,250 fluid and 500 fixed wall**.
There are 250 fluid columns and 49 rows, with one fixed particle row on
each plate. GenCase's `pointref` puts the first and last x-columns at
0.01 and 4.99 mm. The plates lie at y = ±0.5 mm, and the fluid spans
y = -0.48 to +0.48 mm. There are no inlet/outlet end caps.

![Poiseuille particle layout and developed velocity](example/images/Poiseuille2d.png)

The streamwise boundary is periodic over **0 ≤ x < 5 mm**, matching the
reference's `XPeriodicIncZ = 0` without a transverse shift. Fluid starts
from rest at `ρ₀ = 1000 kg/m³`, with kinematic viscosity `ν₀ = 10⁻⁶ m²/s`,
sound speed `c₀ = 1 m/s`, and horizontal acceleration `a = 10⁻⁴ m/s²`.
Scalar gravity is zero; `ExternalForce` supplies the acceleration.
Wendland C2 uses `h = √2 dx`, `CFL = 0.2`, and laminar + SPS viscosity,
without shifting or density diffusion. Julia uses symplectic stepping;
the distributed reference selects Verlet with a 40-step Euler interval.

Like `Bathymetry2d.jl`, the example has a single `let` block with the
dimensions and spacing, named particle groups, `SimConstants`, `SimMetaData`,
kernel/models, allocated particles and the final `RunSimulation` call.
Edit its settings directly. **Including or running the file starts the run.**

```bash
# From the repository root:
julia --project=gpu_version -t 2,0 gpu_version/example/Poiseuille2d.jl
```

The default run lasts 0.5 s and saves 251 frames at 0.002 s intervals under
`gpu_version/output/poiseuille_2d`. `Poiseuille2D_Profile.csv` contains each
fluid particle's numerical and analytical velocity; the example prints its
relative L2 error. In ParaView, colour by **Velocity → Magnitude** to see
the developed profile. Analytical/profile helpers live in
`example/data/poiseuille/validation.jl`.

For configurable headless runs, the shared benchmark harness loads the
example's actual setup without starting its interactive run:

```julia
include("gpu_version/benchmark/poiseuille_case.jl")
result = run_poiseuille_2d(; visualize = false, open_log_file = false)
poiseuille_profile(result; path = "profile.csv")
```

`poiseuille_velocity(y, t)` evaluates the analytical startup series between
the centred plates. Without a time argument, it gives the steady profile
`a*(H²/4-y²)/(2ν₀)`, with maximum speed **12.5 µm/s** (`Re = 0.0125`).
Validation uses the actual final time, including the small remaining
startup transient. The [MFiX verification case](https://mfix.netl.doe.gov/doc/vvuq-manual/main/html/fluid/fld-01.html)
describes the equivalent pressure-gradient problem and steady solution.

The [comparison benchmark](benchmark/poiseuille.jl) runs the unchanged
`main/15_Poiseuille` XML through the installed 5.4 executable. It warms
both solvers, alternates run order, and records particle retention,
analytical errors, steps, frames and whole-run wall times. From `gpu_version/`:

```powershell
julia --project=. -t 2,0 benchmark/poiseuille.jl W:\DualSPHysics_v5.4 3
julia --project=. -t 2,0 test/poiseuille.jl
```

See the [measured accuracy and performance comparison](benchmark/poiseuille_results.md)
for results, including the different time integrators. This case uses the
main example's geometry, resolution and physical parameters. The
[channel-flow validation case](<validation cases/analytical_channel_flow/README.md>) compares
WCSPH and ISPH with the exact start-up of Poiseuille and Couette flow at Re = 1, 10 and 100.


### Floating bodies: the 2D falling cylinder and 3D rigid bodies

Run a four-cylinder example with relative densities 0.7, 1.0, 1.2 and 1.5:

```powershell
julia --project=. -t 1,0 example/MultipleFloatingCylinders2d.jl
julia --project=. example/PreviewMultipleFloatingCylinders2d.jl <output_dir>
```

The first command runs two seconds of motion and prints its output directory
under `particles/`. The second requires `pvpython` on PATH and creates
`motion.gif`, `initial.png`, `final.png`, `displacement.png` and a colored
`PreviewState.py` for ParaView. Generated outputs are Git ignored.

A `Floating` particle group is a rigid body moved by gravity and the forces of
the surrounding particles (the DualSPHysics "floating" object, `RigidAlgorithm
= 1`). Give the group `Type = Floating` and its `FloatingDetails`:

```julia
Cylinder = SPHGeometry{2, FloatType}(CSVFile = "...", GroupMarker = 3, Type = Floating,
    Floating = FloatingDetails{FloatType}(RelativeWeight = 1.2, PauseTime = 1.0))
```

`RelativeWeight` is the body density relative to `ρ₀`. The body is held still
until `PauseTime` (DualSPHysics `FtPause`). Its particles join the neighbour
loops like boundary particles, but their momentum terms are always evaluated.
After each neighbour loop, their accelerations are summed into the force
`m₀ Σ aₖ` and the torque about the body centre. The body mass is
`RelativeWeight m₀ N`, and its moment of inertia comes from the particle
positions. The centre, velocity and angular velocity advance with the
symplectic predictor and corrector, and the particles are then moved rigidly.
The same `FloatingDetails` also works with `SPHGeometry{3, FloatType}`:
3D bodies use a full inertia tensor, vector angular velocity and quaternion
orientation. All of this runs on the device, so steps are still batched and
replayed as CUDA graphs (`src/GPUFloating.jl`). Floating bodies support both
`SymplecticTimeStepping()` and `SingleNeighborTimeStepping()`. The latter
reuses cached body linear and angular acceleration from the previous
corrector in its predictor, then evaluates fluid/body interactions once at
the half state. Startup and cell-list rebuilds evaluate fresh derivatives at
the accepted full state. In 3D the cached angular acceleration includes the
half-state orientation, inertia tensor, and gyroscopic term; torque is never
recomputed from old particle accelerations at new particle positions.

To restart ordinary single-GPU, uniform-resolution floating bodies, call
`capture_restart_checkpoint(result; ...)` and pass the checkpoint (or its
`save_restart_checkpoint` HDF5 path) as `SimRestart`. Reuse the original
geometry and floating group order so inertia and spring attachments are
reconstructed in the original body frame. The checkpoint restores the
accepted position, velocity, orientation and angular velocity of each body.
VTKHDF frames and older checkpoints without body state cannot restart floating
bodies. Native multibody, variable-resolution, dual-GPU and frozen-body
restarts are not supported.

Carried fluid acceleration includes gravity exactly once: startup and
rebuild evaluations include it, and the next single-neighbor predictor reuses
that total acceleration. Each corrector replaces it with fresh interaction
acceleration before adding gravity.
Pause/release, rigid placement, and body output remain supported. Select this scheme with
`SimTimeStepping = SingleNeighborTimeStepping()` in `RunSimulation`. `<SimulationName>_Floating.csv` records the centre
and velocity at each output time; its 2D angle/omega columns remain unchanged,
while 3D output includes the scalar-first quaternion (`Orientation:0` through
`Orientation:3`) and the three angular-velocity components.
After the initial frame, body state is downloaded with its particle frame.
With `GPUAsyncOutput = true`, the output worker writes the CSV rows in frame
order from independent snapshots, so later body updates cannot change queued
rows. CSV times and column formats are the same in both output modes.

Floating-body loads are saved automatically in both ordinary and body-following
variable-resolution runs. `_Floating.csv` appends `Force:0`, `Force:1` (also
`Force:2` in 3D) and `Torque` (2D) or `Torque:0` through `Torque:2` (3D).
The particle `.vtkhdf` also contains a `FloatingBodies` block with one point at
each body's centre of mass, carrying `Body`, `GroupMarker`, `Velocity`, `Force`,
`Torque` and `ForceMagnitude`. This block is independent of particle
`OutputVariables`, and works with single-file and numbered output. Runs with
floating bodies now store particle data under `/VTKHDF/Particles`.

`Force` is the resultant fluid-interaction plus spring/damper load in N;
`Torque` is its moment about the evaluated centre of mass in N m, in world
coordinates. Gravity and constraint reactions are excluded, so loads remain
visible on paused or constrained bodies. In 2D the force has zero z component
and torque occupies the z component. Values retain the latest force evaluation
used by the integrator: ordinarily the corrector's half state, or the full
state after a single-neighbour startup/rebuild evaluation. The initial frame
has zero loads before any force evaluation; permanently frozen bodies report
zero loads. These are body resultants, not per-particle forces.

In ParaView, extract `FloatingBodies` and colour by `ForceMagnitude` or a
component of `Force`/`Torque`. Use **Glyph → Arrow**, orientation `Force`, to
show force direction, or **Plot Data Over Time** for load histories. The
generated ParaView state shows **Floating force arrows** automatically as solid
surfaces, with length scaled to the scene and a separate force colour legend.
Nonzero loads have uniform arrow length and use colour for magnitude; zero
loads have no visible arrow. Advance past the initial frame to see evaluated
loads. Change the glyph's **Scale Factor** to adjust its size. All body snapshots are captured with
their particle frame, including asynchronous output and CUDA graph runs.

Constrain a body with `FloatingDetails(..., Constraints = FloatingConstraints{D,T}(...))`.
All options use fixed world coordinates. Translation tuples have `D` entries;
rotation tuples have one entry in 2D and three in 3D. For example:

```julia
# A 2D body that can heave vertically, with horizontal translation and spin locked.
heave = FloatingConstraints{2,FloatType}(
    TranslationLocks = (true, false), RotationLocks = (true,))

# Tow horizontally at 0.2 m/s while vertical translation responds to fluid forces.
tow = FloatingConstraints{2,FloatType}(
    PrescribedVelocity = (0.2, nothing), RotationLocks = (true,))

# A freely rotating 2D body pinned at an off-centre world-space pivot.
hinge = FloatingConstraints{2,FloatType}(HingePoint = (0.0, 0.5))

# A 3D hinge about a fixed axis, driven at 0.5 rad/s regardless of applied torque.
driven_hinge = FloatingConstraints{3,FloatType}(
    HingePoint = (0.0, 0.0, 0.5), HingeAxis = (0.0, 1.0, 0.0), HingeVelocity = 0.5)

body = FloatingDetails{FloatType}(RelativeWeight = 1.2, Constraints = heave)
```

`TranslationLocks` and `RotationLocks` default to `false`. A `true` entry
imposes zero velocity for that component. `PrescribedVelocity` (m/s) and
`PrescribedOmega` (rad/s) default to `nothing` entries, which remain force
responsive; numeric entries impose constant velocities. A degree of freedom
cannot be both locked and prescribed. These prescriptions support constant
rates; time-varying trajectories are not currently exposed. Rotation locks
constrain components of world angular velocity, rather than Euler angles.
In 3D, the angular equations are solved using the inertia tensor restricted
to the permitted axes, including the gyroscopic term and constraint reactions.

`HingePoint` fixes a pivot and replaces the component options. A 3D hinge
also needs a nonzero `HingeAxis`, normalized internally; a 2D hinge rotates
perpendicular to its plane. The centre follows a circular arc about the pivot,
and particle velocities follow that same rigid motion. Free hinges include
the parallel-axis inertia and the moment of fluid force and gravity about
the pivot. `HingeVelocity` optionally imposes a constant angular speed. Hinges
cannot be combined with component locks or prescriptions. Pivot coordinates
retain Float64 precision. Constraint dimension and physics type must match
the geometry; invalid or conflicting options fail before stepping.

Constraints apply to predictor placement, corrector placement and carried
derivatives in both stepping schemes, including CUDA graphs and cell sorting.
`PauseTime` holds all motion until release, including prescribed motion;
crossing a locked grid limit permanently freezes the body. Initial particle
and body velocities already include any active prescribed rates. No
constraint-reaction force or torque columns are currently exported.
Run the focused regressions with
`julia --project=. -t 1,0 test/floating_constraints.jl`.

Force reduction and rigid placement use a compact list of floating particles,
refreshed after cell sorting without changing its device address. Each warp
reduces only the bodies it contains. Rotation coefficients are computed once
per body and stage, including the promoted precision used for 3D double
positions. These changes preserve CUDA graph replay and the rigid-body scheme;
force summation order can differ slightly due to floating-point rounding.

Body-state predictor/corrector updates and startup/rebuild derivatives assign
one GPU thread to each body in both 2D and 3D. Constraints remain local to each
body, including hinges, prescribed rates, pause/release and frozen bodies.
This removes serial body loops for cases with tens or hundreds of bodies;
little benefit is expected for a single cylinder or paddle wheel.
Run the multi-body, multi-block and CUDA graph regression with
`julia --project=. -t 1,0 test/floating_body_updates.jl`.

On an RTX 5080, a warmed GPU benchmark with 250,000 particles (5,000 floating,
`Float32` physics and `Float64` positions) measured 1.5 times faster floating
stages for eight 2D bodies and 2.5 times faster 3D particle placement. These are
floating-kernel gains, not whole-simulation speedups: a single 2D cylinder's
complete timestep remained approximately unchanged because fluid interactions
dominate. Run `benchmark/floating_kernels.jl` for device timings or
`benchmark/floating_steps.jl` for the complete cylinder timestep, supplying a
saved baseline `GPUFloating.jl`; the latter also accepts its Git revision.
The focused physics checks run with `julia --project=. -t 1,0 test/run_floating.jl`
from `gpu_version/`. These include fluid-only analytical free fall in 2D/3D,
both precisions and stepping schemes, direct launches and graph replay, and
multiple cell-list rebuilds. Run just this regression with
`julia --project=. -t 1,0 test/fluid_free_fall.jl`.

`benchmark/floating_single_neighbor.jl` compares complete warmed timesteps for
both schemes, including rebuilds and excluding file output. On the RTX 5080,
with 232,715 particles (5,152 floating), Float32 physics and Float64 positions,
the median timestep fell from 0.290 ms to 0.165 ms, a 1.76 times speedup.
Both runs rebuilt 23 times; the final body centres differed by 0.000378 m
at 0.2 s simulated time. The physics and graph tests cover both schemes, including
pause/release, buoyancy, rigid placement, and 3D gyroscopic derivatives.

#### Native coupled joints and rigid contacts

`SimRigidBodyDynamics` enables coupled rigid mechanics entirely on CUDA. It
adds ball joints, revolute hinges and a point sliding along a fixed line,
plus unilateral particle contacts with restitution and Coulomb friction.
No Chrono installation, library or host constraint solve is used. Existing
floating bodies and fixed-anchor springs remain available.

```julia
mechanics = RigidBodyDynamics(
    Joints = (
        BallJoint(3, 4; Anchor = (0, 0, 1)),
        HingeJoint(4, 5; Anchor = (0, 0, 0.5), Axis = (0, 1, 0)),
        PointLineJoint(3; Point = (0, 0, 1), Direction = (1, 0, -1)),
    ),
    Contacts = RigidContacts(ParticleDiameter = dx,
        Friction = 0.75, FixedFriction = 0.45, Restitution = 0.5),
    Iterations = 32,
)
# Pass SimRigidBodyDynamics = mechanics to RunSimulation.
```

Joint body numbers are floating `GroupMarker`s; zero denotes the fixed world.
Anchors and axes are initial world coordinates. A point-line joint permits
translation along the infinite line and unrestricted rotation; its optional
`Attachment` is the body's initial attachment point. An off-centre attachment
transfers torque. A ball constrains three translations, and a hinge also
aligns two rotation axes. Both predictor and corrector project positions and
velocities. Body-disjoint graph colours prevent competing body writes. Small
systems cache body state in shared memory; larger systems use global memory.
This implementation targets small articulated systems, with one CUDA block
for the iterative solve and quadratic body-pair storage for contact manifolds.

In this opt-in mode native mechanics owns solid-solid interactions: ordinary
SPH solid-solid pressure/viscosity pairs are excluded even if `Contacts=nothing`.
Fluid interactions retain their SPH coupling. Distinct rigid bodies and static
`Fixed` groups can contact; particles belonging to one body never self-collide.
`FixedGroups=(...)` restricts contact to selected fixed markers.
`FloatingGroups=(...)` similarly restricts which floating groups collide;
their joints and fluid coupling remain active. Both default to `nothing`
(all eligible groups). `Materials=(group => RigidMaterial(Friction=...,
Restitution=...), ...)` overrides individual floating-body coefficients;
other bodies retain the uniform `Friction` and `Restitution` settings.
Material pairs use the smaller coefficient, mixed once at setup and stored
on CUDA. Fixed surfaces retain `FixedFriction` and `FixedRestitution`. The mode
requires nonperiodic, single-resolution 2D or 3D, the standard symplectic or
single-neighbor integrator, and no per-body `FloatingConstraints`. Moving
contact surfaces are currently unsupported. Native mode requires dense stable
particle IDs `1:N`; references remain keyed by ID across cell sorting.
Planar 2D supports ball, hinge, point-line, rotation-locked guide and pulley
joints, plus frictional particle contacts. For 2D, give joint points in world `(x,0,z)`,
hinge axes parallel to world Y and sliding directions in world X-Z. The SPH
coordinates and exported body centres remain `(x,z)`. Planar hinges and ball
joints both leave the single relative pitch rotation free.

Contact uses particle centres separated by `ParticleDiameter-Slop`, with
candidates extending to `ParticleDiameter+Margin`. This search radius must
not exceed half the SPH kernel support. Up to 24 contact samples per body pair
are retained by normal direction and tangent quadrant. Friction includes
sticking and sliding and is limited by the accumulated normal impulse.
Fixed-body pairs use the smaller dynamic/fixed friction and restitution
coefficients. `BounceThreshold` suppresses tiny rebounds. Particle surfaces
approximate CAD geometry; sparse walls, small features and finite manifolds
need resolution and convergence checks. The existing SPH pressure interaction
alone does not provide this frictional contact law.

`MaxTimeStep=nothing` retains the usual SPH timestep. For cases with **no
fluid**, a positive `MaxTimeStep` selects a CUDA rigid timestep controller:
it caps predicted surface travel by `CFL*dx` (or the contact distance), limits
accelerated and centripetal travel, and retains the spring stability cap.
This removes an acoustic restriction that has no physical role without fluid.
Convergence in timestep and constraint iterations still needs checking.
SPH force/acoustic timestep diagnostics are unavailable with this controller.

Native body output includes `ConstraintForce` and `ConstraintTorque` (joint
and contact impulse reactions), `GravityForce`, and `TotalForce` (SPH/spring
load + gravity + constraint reaction). Vectors are world coordinates in N
and N m. They appear in `_Floating.csv` and the temporal `FloatingBodies`
VTKHDF block, captured with each output frame, including asynchronous output.
The existing `Force`/`Torque` fields retain their SPH/spring meaning. At time
zero the reaction has not yet been evaluated. `result.final_state.rigid`
also retains the final native reaction vectors.

The default ParaView state displays blue gravity arrows and red joint/contact
reaction arrows at each body centre. Arrow lengths are normalized for visibility;
they show direction. Inspect the named arrays in **Body forces [N]** for
magnitudes. Green net-force arrows are available but hidden initially. In a
resting body gravity and support reactions oppose one another and the net
force is near zero. For cases with no fluid or springs the original `Force`
field is zero; it cannot show gravity or these native reactions.
`rigid_joint_errors(mechanics, geometry, result.final_state.floating)` returns
translation residuals in metres and hinge-axis residuals in radians. This is
an output-time download; no body state is downloaded during each solve.

#### Pendulum 3D

[example/Pendulum3d.jl](example/Pendulum3d.jl) reproduces DualSPHysics 5.4
`examples/chrono/01_Pendulum/CasePendulum`, using the same direct `let` layout
as `Bathymetry2d.jl`. It has **7,852 particles** at dp = 0.05 m: 7,200 fixed
floor nodes and four rigid arms containing 161, 161, 161 and 169 nodes.
Four spherical joints connect the arms and the analytical world pivot at
(5,5,5). There is no fluid, contact, periodicity or joint damping, matching
the reference's collision-free configuration. The run lasts six seconds,
with output every 0.01 s. This implements `CasePendulum`, not the separate
`CaseDemolisher` in the same upstream folder.

```sh
julia --project=gpu_version -t 2,0 gpu_version/example/Pendulum3d.jl
```

The example uses the existing `SymplecticTimeStepping()`; set
`time_stepping = SingleNeighborTimeStepping()` to use the existing carried
derivative scheme. Bilateral joint predictor impulses are scaled from the
half step to the full midpoint corrector, including the reported reactions.
No additional time stepping API or Chrono dependency is introduced. All
joint iterations and body updates stay on CUDA. The example uses Float64
physics and positions, 48 constraint iterations and a 0.001 s native
timestep ceiling; the controller may reduce that ceiling during fast motion.
Double precision limits accumulated projection noise in this undamped chain.

The moving cylinder meshes and container are copied from GenCase's actual
indexed surface geometry. The generated default ParaView state has a Z-up
overview, a tracked detail view and visible blue gravity/red reaction arrows.
The pivot sphere is a visual guide. See [geometry provenance and force
interpretation](example/data/pendulum/README.md) and the
[validation report](docs/pendulum_validation.md).

Run geometry, independent planar dynamics and GPU regressions from
`gpu_version/` with `julia --project=. -t 2,0 test/pendulum.jl`.
`benchmark/pendulum.jl` performs whole-path warm-up and alternating native /
DualSPHysics timing pairs; its header documents optional reference paths.
The reference executable needs a GenCase-generated case prefix and
`Floating_Materials.xml` in that prefix's directory.

#### Demolisher 3D

[example/Demolisher3d.jl](example/Demolisher3d.jl) implements the second
`01_Pendulum` configuration, `CaseDemolisher`: a four-arm chain with a spherical
wrecking ball striking a wall of sixteen movable blocks. It uses the same
direct `let` layout as `Pendulum3d.jl` and `Bathymetry2d.jl`.

```sh
julia --project=gpu_version -t 2,0 gpu_version/example/Demolisher3d.jl
```

The reference lattice has **91,319 particles**: 67,541 fixed container nodes,
643 arm nodes, 1,839 ball nodes and 21,296 block nodes. The spacing is 0.05 m.
Five spherical joints connect the chain, world pivot at (5,5,5.2), and ball.
Relative weights are 1.2 for the arms/blocks and 2.5 for the ball. The run
lasts three seconds with output every 0.01 s, Float32 physics, Float64
positions, 32 constraint iterations and a 0.001 s rigid timestep ceiling.
It uses the existing `SymplecticTimeStepping()` and native CUDA solver.

As in the reference, only the ball, blocks and container collide. The arms
have no collision mesh in the supplied XML and remain linked without contact.
The ball/container use the reference steel coefficients (friction 0.45,
restitution 0.8); blocks use soft wood (0.75, 0.5). Native contacts use particle
samples at a full-dp distance, while the reference uses Chrono CAD contacts
with a half-dp overlap allowance. Their collision trajectories need not be
identical. Neither case has fluid, periodic boundaries, springs or joint damping.

The default ParaView state shows the copied GenCase surfaces with coloured
blocks and a grey ball in a Z-up overview and a tracked close view. The close
view shows the wrecking ball's gravity (blue) and joint/contact reaction (red).
Arrows have equal length to show direction; inspect `Body forces [N]` or the
floating CSV for all 21 bodies' magnitudes. See [geometry provenance](example/data/demolisher/README.md)
and the [validation report](docs/demolisher_validation.md).

From `gpu_version/`, run `julia --project=. -t 2,0 test/demolisher.jl` for the
lattice, material-pair, collision-filter, graph/direct and block-impact checks.
`benchmark/demolisher.jl` runs warmed solver comparisons. The optional
`benchmark/render_demolisher.py` renders the generated default state into
PNG frames for video encoding; commands are in the validation report.

#### Flexible gate 2D

[example/FlexibleGate2d.jl](example/FlexibleGate2d.jl) implements the reference
`chrono/03_FlexibleGate` dam release with five elastic hinged blocks. The
4,489-particle GenCase layout, initial densities, 0.8 relative body weight,
750 Nm/rad torsional stiffness and 50 Nms/rad damping are preserved. Native
CUDA torsional loads augment the existing floating predictor/corrector and
limit its timestep for stiffness/damping stability. No Chrono library or
additional integration scheme is used.

```sh
julia --project=gpu_version -t 2,0 gpu_version/example/FlexibleGate2d.jl
julia --project=gpu_version -t 2,0 gpu_version/test/rigid_torsions.jl
julia --project=gpu_version -t 2,0 gpu_version/test/flexible_gate.jl
```

The example writes original indexed CAD surfaces and a default ParaView state
with fluid speed, time and labelled force directions. See
[validation and reproduction](docs/flexible_gate_validation.md).

#### OWSC 3D

[example/OWSC3d.jl](example/OWSC3d.jl) implements the 173,388-particle
`chrono/05_OWSC` oscillating wave surge converter. The native world-Y hinge
retains the reference stiffness and damping, while `FloatingDetails.Center`
and `Inertia` preserve its explicitly prescribed mass centre and body tensor.
A moving piston produces second-order regular waves with the original
one-period startup ramp. Indexed tank/flap CAD follows the simulated poses
in the generated default ParaView state.

```sh
julia --project=gpu_version -t 2,0 gpu_version/example/OWSC3d.jl
julia --project=gpu_version -t 2,0 gpu_version/test/owsc.jl
```

See [reference settings and validation](docs/owsc_validation.md).

#### Dam-break cubes and blocks 3D

[example/DamBreakCubes3d.jl](example/DamBreakCubes3d.jl) implements all three
`chrono/07_DamBreakCubes` variants. Select `variant = :one_cube`, `:three_cubes`
or `:blocks` in the direct `let` setup. Original GenCase particles/densities,
2.7 kg cube masses, block relative weight/materials and CAD displays are
preserved. Fluid loads couple to native CUDA contacts with friction and
restitution. The block case also preserves its distributed SPH body-particle
mass through opt-in `FloatingDetails.InteractionMass`.

```sh
julia --project=gpu_version -t 2,0 gpu_version/example/DamBreakCubes3d.jl
julia --project=gpu_version -t 2,0 gpu_version/test/dam_break_cubes.jl
```

See [validation and contact-model limits](docs/dam_break_cubes_validation.md).

#### Water mill 3D

[example/WaterMill3d.jl](example/WaterMill3d.jl) implements `chrono/08_WaterMill`
with the original 917,323 particles: two fluid groups, a wheel and four
independently hinged buckets. Falling water drives the mechanism. World and
bucket damping remain 500 / 100 Nms/rad, solved natively on CUDA with the
existing Symplectic scheme. Original indexed CAD, fluid speed and force
directions are included in the default ParaView state.

```sh
julia --project=gpu_version -t 2,0 gpu_version/example/WaterMill3d.jl
julia --project=gpu_version -t 2,0 gpu_version/test/water_mill.jl
```

See [settings and validation](docs/water_mill_validation.md).

#### Point absorber 2D

[example/PointAbsorber2d.jl](example/PointAbsorber2d.jl) implements all four
`chrono/10_PointAbsorber` variants. Choose `:direct`, `:point_line`, `:spring`
or `:coulomb` at the top. The original 19,897 particles, regular wave piston,
heave restrictions and PTO coefficients are preserved. The native guide uses
`PointLineJoint(...; LockRotation = true)`. `CoulombDamper` adds GPU sliding
resistance through the existing floating stages. Default states include a
PTO/force close-up, and original CAD follows the simulated body.

```sh
julia --project=gpu_version -t 2,0 gpu_version/example/PointAbsorber2d.jl
julia --project=gpu_version -t 2,0 gpu_version/test/point_absorber.jl
```

See [validation, damping limits and force definitions](docs/point_absorber_validation.md).

#### Pelamis 2D

[example/Pelamis2d.jl](example/Pelamis2d.jl) implements DualSPHysics 5.4
`examples/chrono/04_Pelamis`: four floating segments in a piston-wave flume
with a 1:6.67 beach. It follows the direct `let` layout of `Bathymetry2d.jl`.
The supplied reference is genuinely 2D, with the particle domain at world
y = 0. Native planar joints couple the bodies to the 2D SPH fluid on CUDA.

```sh
julia --project=gpu_version -t 2,0 gpu_version/example/Pelamis2d.jl
```

The bundled GenCase lattice has **30,801 particles** at dp = 0.025 m:
26,839 fluid, 1,037 fixed beach, 300 moving piston, and 655, 655, 655, 660
floating samples. Initial densities are copied from GenCase. The body relative
weight is 0.5. A vertical point-line attachment at (5.8,0,1.5) and three hinges
at x = 7.15, 8.45 and 9.75 m permit heave and relative pitch. There are no
rigid collisions, periodic conditions, springs or joint damping. The analytical
sliding line has no particle support.

The case generates second-order waves of height 0.2 m and period 1.5 s in
1.5 m water depth, with no ramp. It runs ten seconds, writing every 0.05 s.
It uses the existing `SymplecticTimeStepping()`, Wendland C2, artificial
viscosity 0.01 with zero wall factor and Fourtakas density diffusion 0.1.
Float32 physics and Float64 positions retain the reference's acoustic
timestep restriction; a dry-body timestep override is not used with fluid.
No Chrono or DualSPHysics installation is required to run the native example.

The generated default ParaView state shows fluid speed and the copied segment
surfaces in an overview and a tracked detail view. Force arrows are displayed
above each body to keep them visible: blue gravity, orange fluid load and red
joint reaction. Their equal lengths show direction; arrays and CSV retain
magnitudes for a one-metre out-of-plane width. The grey line is the analytical
vertical attachment. See [geometry provenance](example/data/pelamis/README.md)
and the [validation report](docs/pelamis_validation.md).

From `gpu_version/`, focused checks are `test/rigid_body_planar.jl` and
`test/pelamis.jl`. `benchmark/pelamis.jl` records full-run timings and optional
reference motion differences. `test/paraview_pelamis.py` checks the actual
generated state, including the fluid-only triangulation and speed scale.

#### ZipLine 3D

[example/ZipLine3d.jl](example/ZipLine3d.jl) follows the direct `let`-block
layout of `Bathymetry2d.jl` and reproduces the initial particle geometry of
DualSPHysics 5.4 `examples/chrono/06_ZipLine`. It has **31,727 particles**:
31,049 fixed and 678 floating in ten ragdoll parts, with no fluid and no
periodicity. Spacing is 0.04 m, gravity is 9.81 m/s², and the run lasts 3.5 s
with output every 0.02 s. Four hinges, five ball joints and the left forearm's
point-line attachment use the reference coordinates. The cable is a visual
guide drawn as a line in ParaView; the analytical point-line constraint
performs its mechanical role. The reference's 415 cable particles are not
allocated or simulated. The container is the fixed contact surface. All
physical container/body nodes retain GenCase's coordinates and group markers.
Body masses and full inertia tensors match GenCase to its printed precision.

```sh
julia --project=gpu_version -t 2,0 gpu_version/example/ZipLine3d.jl
```

The example uses Float32 physics, Float64 positions, CUDA graphs and the
native rigid timestep controller. `max_timestep=nothing` restores the acoustic
controller for comparison. The reference uses Chrono CAD mesh contacts with
a half-dp overlap allowance; this example uses full-dp particle contact
distance to keep sampled walls closed. These are different contact models,
so identical ragdoll trajectories or superior contact accuracy are not claimed.
The moving `RagdollSurfaces` block uses indexed vertices and faces copied
directly from GenCase's `CaseZipLine__Actual.vtk`, including its draw offsets.
Shared vertices preserve the reference topology and shading. The container
surface is copied from that file too, including faces outside the sampled
particle domain. These are display geometry; contact still uses particles.
Their motion comes from simulated body poses. The generated default state
shows these meshes and the analytical axis in a Z-up overview, alongside a
close view that follows the ragdoll and shows its force arrows clearly.
See [geometry provenance](example/data/zipline/README.md).
The [ZipLine validation report](docs/zipline_validation.md) records warmed
timings, the causes of the original slowdown, residuals and comparison limits.

Run focused native regressions from `gpu_version/`:

```sh
julia --project=. -t 2,0 test/rigid_body_dynamics.jl
```

`example/FloatingCylinder2d.jl` generates the falling-cylinder particles in
memory and runs the GPU solver. Including the file does the same thing. It
reproduces DualSPHysics `examples/main/11_Floating/CaseFloatingSphereVal2D`.
A cylinder of radius 1 m and relative weight 1.2 starts half submerged in a
10 m wide, 14 m deep tank and sinks after a 1 s pause. The case uses
`dp = 0.025`, `coefh = 1.2`, laminar + SPS viscosity, density diffusion 0.1,
`CFL = 0.2` and `c₀ = 30 √(g · 0.8)`. Two things differ from DualSPHysics:
* The periodic sides are fixed walls.
* The cylinder is sampled as concentric rings (`sampling = :conforming`)
  rather than on the lattice.

```bash
julia --project=gpu_version gpu_version/example/FloatingCylinder2d.jl
```

The validation data of the DualSPHysics case (Fekken 2004; Moyo and Greenhow
2000) give the sinking distance and velocity against `t* = (t − 1 s) √(g/R)`
for `t* ≤ 8`. At `dx = 0.025` (about 233 000 particles, 84 000 steps, about
7 minutes on an RTX A1000 laptop GPU) the GPU run follows Fekken closely up to
`t* ≈ 3`. After that it lies between the two experiments, ending at a sink
depth of 3.9 R (Fekken 3.4 R, Moyo and Greenhow below 4 R). Over the window,
its velocity differs from Fekken's by 0.07 √(gR) on average. Past the window
(`t > 3.5 s`) the wake loses its symmetry, the cylinder drifts sideways, and
near the end it touches a side wall; this is where fixed walls differ from
the periodic sides of the original case.

### Drawing shapes for particle generation

`src/PolygonDrawing.jl` provides drawing helpers that return Meshes.jl
`PolyArea`s, which go straight into `ParticleRegion`, `Multi` and
`SavePolygonVTKHDF`. Points may be tuples, vectors, `SVector`s or `Point`s;
angles are in radians (use `deg2rad` for degrees). The outer ring of every result
runs counter-clockwise and its holes clockwise, whatever the input orientation.

| Helper | Draws |
| --- | --- |
| `polygon(vertices; holes)` | any simple polygon, optionally with holes (vertex lists or shapes) |
| `triangle(a, b, c)` | a filled triangle |
| `rectangle(corner, w, h; angle, centered)`, `square(corner, a; ...)` | rectangles, optionally rotated about the corner or centre |
| `regular_polygon(center, r, n; angle)`, `circle(center, r; segments = 128)` | regular polygons; a circle is one with its vertices on the circle |
| `arc(center, r, θ₀, θ₁; segments)` | points along an arc, to build paths or outlines |
| `line(a, b; thickness, side, offset)` | a straight wall |
| `polyline(points; thickness, side, offset, closed, miter_limit)` | a wall along a path |
| `outline(shape; thickness, side, offset, miter_limit)` | a wall around a shape (every ring, holes included) |
| `offset_polygon(shape, distance)` | the shape grown (or shrunk, `distance < 0`) along its normals |
| `translate`, `rotate(shape, θ; origin[, axis])`, `scale(shape, factor; origin)`, `mirror(shape; origin, direction)` | transformed copies (2D shapes, prisms, `PolygonSurface`, `TriangleSurface`) |
| `prism(base, bottom, top)` | a 3D extrusion of a 2D shape along `z` (box, cylinder, wall…) |

Walls are placed relative to the drawn path with `side`. For paths, `:left`,
`:right` or `:center` are taken looking along the drawing direction. For
`outline`, `:outward` (default), `:inward` or `:center` are taken relative to
the shape. `offset` then moves the wall further along the normal: towards the
left for paths, away from the shape for outlines. It leaves a gap between the
drawn surface and the wall. Joints are mitred, so straight walls keep sharp
corners. Convex joints whose miter would exceed `miter_limit` (default 4) times
the offset are bevelled. A wall too thick for its path throws an
`ArgumentError` instead of returning an invalid polygon. This happens when an
inner offset reverses an edge or crosses itself.

```julia
dx = 0.02
domain = rectangle((0, 0), 2.0, 1.0)
tank   = outline(domain; thickness = 3dx)                      # closed tank, walls outside
open_tank = polyline([(0, 1), (0, 0), (2, 0), (2, 1)];         # wetted surface drawn,
                     thickness = 3dx, side = :right)           # walls grow outwards
pipe   = outline(circle((1.0, 0.5), 0.2); thickness = 2dx, side = :inward)
ramp   = line((1.2, 0.0), (2.0, 0.3); thickness = 3dx, side = :right)
water  = rectangle((0, 0), 2.0, 0.5)
regions = [ParticleRegion("Bound", Multi([tank, pipe, ramp]), Fixed),
           ParticleRegion("Fluid", water, Fluid)]
```

Shapes listed earlier claim the lattice points first, so obstacles inside the
water rarely need to be cut out as holes. In 3D, a `ParticleRegion` takes a
prism or a tuple of prisms, which is filled as their union. `sample_particles`
then fills a 3D lattice, and `SavePolygonVTKHDF` writes the prism surfaces:

```julia
interior = rectangle((0, 0), 1.0, 0.6)
tank  = (prism(outline(interior; thickness = 3dx), -3dx, 0.6),     # walls
         prism(offset_polygon(interior, 3dx), -3dx, 0.0))          # floor
water = prism(interior, 0.0, 0.3)
```

#### Sampling a shape along its own outline

On the lattice, a circle or a tilted wall becomes a staircase. For selected 2D
regions, pass `sampling = :conforming` to place the particles along the shape
instead. They lie on layers parallel to the outline, at depths `0, dx, 2dx, …`.
Each layer is split evenly into steps of about `dx`, and every sharp corner
gets a particle. A circle becomes concentric rings, and an arc wall becomes
arcs one spacing apart. All other regions stay on the common lattice:

```julia
regions = [ParticleRegion("Cylinder", circle((1.0, 0.3), 0.15), Fixed;
                          sampling = :conforming),                # rings to the centre
           ParticleRegion("Pipe", circle((0.4, 0.5), 0.2), Fixed;
                          sampling = :conforming, layers = 3),    # hollow: 3 rings
           ParticleRegion("Baffle", polyline(arc((1.6, 0.7), 0.3, π, 2π);
                                             thickness = 2dx), Fixed;
                          sampling = :conforming),                # 3 arcs
           ParticleRegion("Tank", open_tank, Fixed),              # lattice
           ParticleRegion("Fluid", water, Fluid)]                 # lattice
```

The first layer lies on the outline, or one spacing inside it with
`include_surface = false`; `offset` moves it further in. `layers` limits the
number of layers, and the core beyond them stays free for later regions (here
the pipe fills with water). A conforming region claims its particles plus
`dx / 2` on either side of its first and last layers. Later lattice regions
skip that band, so lattice particles stay at least half a spacing away from
conforming ones. Conforming particles in an earlier region, or within `dx / 2`
of an earlier particle, are dropped, so list conforming boundaries first.

`example/GenerateShapesShowcase.jl` draws a 2D tank with a cylinder, wedge,
ramp, arc baffle and tilted square, and a 3D tank of prisms. The cylinder,
baffle and square are sampled along their outlines. It writes both scenes as
VTKHDF and CSV files:

#### Generating mDBC ghost points and normals

For `SimpleMDBC` / `UpdatedMDBC` simulations built from `PolygonDrawing`
shapes, `generate_mdbc_ghosts` mirrors boundary particles across the selected
boundary surfaces (offset by `surface_shift * dx`, default `0.5 * dx`) and
returns `(; ghost_points, ghost_normals)`. Set `normal_mode` either per
`ParticleRegion` or directly on `generate_mdbc_ghosts`:

- `:auto` (default) — infers wetted surfaces from polyline `wall_side`, fluid
  geometries, and domain bounds.
- `:both` — uses **all** outward-facing surfaces of the solid so walls,
  internal baffles, dividers, obstacles, and floating bodies generate normals
  pointing into fluid on every side (each particle reflects across its nearest
  face; walls hit from both sides should be at least two particle layers thick).
- `:inward` / `:outward` — forces single-sided normals into a hollow wall's
  cavity or away from its outer perimeter (keeping all layers of an outer tank
  wall mirrored into the fluid).
- `:left` / `:right` — single-sided path-relative normals for polyline walls (or
  `-x` / `+x` faces for general solids), or pass an explicit direction vector
  such as `SVector(1.0, 0.0)`.

```julia
regions = [
    ParticleRegion("Tank", tank, Fixed; normal_mode = :inward),
    ParticleRegion("Baffle", baffle, Fixed; normal_mode = :both),
    ParticleRegion("Fluid", water, Fluid),
]
sampled = sample_particles(regions, dx)
ghosts  = generate_mdbc_ghosts(regions, sampled, dx)
```

```bash
julia --project=gpu_version gpu_version/example/GenerateShapesShowcase.jl [output_dir] [dx]
```

The 2D water polygon excludes the portions occupied by the cylinder, wedge,
ramp, baffle and square, including cutouts where shapes cross the waterline.
Concave polygons are triangulated with constrained Delaunay so empty regions
such as the open tank interior are not filled in ParaView.

The DamBreak and MovingSquare generators above are drawn with `polyline`,
`outline`, `rectangle` and `polygon`. They reproduce their previous particles
exactly. The drawing tests need no GPU:
`julia --project=gpu_version gpu_version/test/polygon_drawing.jl`.

### Which precision?

All GPU steppers accumulate simulation time in `Float64`, including with
`FloatType = Float32`. `TotalTime`, `SimulationTime`, `OutputEach` and scalar
or vector `OutputTimes` retain Float64 precision through device execution,
motion sampling, metadata readback and output timestamps. The standard
steppers' adaptive timestep selection and particle integration retain the
working precision; clipping
keeps the remaining deadline interval in Float64 and converts it to the
working precision when integrating particles. Density, velocity and force
arithmetic retain their working precision. The five-entry floating
control vector uses 40 bytes on the device (20 bytes more for Float32 runs),
with the same two control-state downloads and one wait per readback.

For illustration, adding `dt = 0.0002f0` 50,000 times gives about
`9.999040604` seconds with a Float32 accumulator and `9.999999747` seconds
with a Float64 accumulator using the same timestep values. This isolates
clock arithmetic; it is not a measurement of WaveMaker drift. Float64 time
reduces accumulation error in motion phase, segment transitions, output
deadlines and termination. It does not make Float32 particle trajectories
identical to Float64 runs.

* With `GPUInteractionFastMath = false`, `Float64` reproduces the CPU results to round-off (the test suite checks
  that densities, positions and velocities agree to about `1e-14` relative
  after a few dozen steps).
* `Float32` is where consumer and laptop GPUs are fast. GeForce/RTX-A/Quadro
  cards execute double precision at 1/32 (Ampere, Ada) or 1/64 (Blackwell) of
  their single precision rate, so `Float64` on such a GPU is not faster than a
  modern multi core CPU. Datacenter GPUs (A100, H100) have fast `Float64`.
  `Float32` is the precision DualSPHysics uses by default as well; densities
  stay well within the ~1 % variation of weakly compressible SPH.
* `Float32` with `GPUDoublePosition = true` also keeps the positions in
  `Float64`, matching DualSPHysics 5.4's internal position storage. Its
  `SavePosDouble` option controls output precision. A `Float32` position
  is quantised to an ulp of its distance from the origin (1e-3 at 10 000 m,
  a tenth of a typical `dx`), and every step adds increments that are far
  smaller than that ulp; a `Float64` position is not. Nonperiodic force
  pairs use cell relative `Float32` coordinates (see "Double positions"
  below). Periodic force pairs default to position-precision subtraction;
  periodic DBC can select `GPUPeriodicCellCoordinates = true`. The wave-maker
  investigation measures the performance and rounding differences.

### Startup time and precompilation

The package ships a [PrecompileTools](https://github.com/JuliaLang/PrecompileTools.jl)
workload (`src/PrecompileWorkload.jl`). When the package is precompiled it
exercises the polygon/particle generation tools and runs small multi-block
versions (>256 particles) of the example configurations (2D/3D, mDBC and DBC,
radial and reference interactions, moving and floating bodies, planar shifting,
single-neighbor and symplectic time stepping, and SPH measurements) for one
short output interval. The host driver, logging, configuration snapshots,
VTKHDF output, geometry exports, and CUDA kernel-launch wrappers are structured
with non-parametric configuration/state structs and `@nospecialize` boundaries
so they compile once rather than once per concrete particle/support-array
layout. If a working GPU is present during precompilation, the CUDA kernels are
also cached for one lane (all cases) and four lanes (small 2D cases), plus
automatic lane selection (`choose_lanes`).

Measured on an RTX A1000 laptop GPU (Julia 1.12.7):

* With dependencies already precompiled, package precompilation drops from
  ~386 s (313 MiB pkgimage `.dll`, 32.0 MiB `.text`) to ~153–205 s (164.8 MiB
  `.dll`, ~9.6 MiB `.text`) with a working GPU, and from ~90–122 s (111.7 MiB
  `.dll`) to ~85–89 s (78.6 MiB `.dll`) without a GPU. Package precompilation
  runs once per package or dependency change, not once per session.
* Loading the package (`using SPHExampleGPU`) drops from ~12–13 s to ~6.8–8.5 s
  (close to the ~6.0 s no-workload floor, dominated by CUDA.jl/Meshes.jl/HDF5.jl).
* Precompiled 2D/3D cases compile `RunSimulation` in ~0.34–0.52 s (down from
  ~0.94–1.02 s).
* Unprecompiled GPU configurations (for example `GPUFuseCorrector = true` or
  `UpdatedMDBC`) drop from ~15.7–16.4 s to ~3.7–6.4 s of first-run compilation
  (almost entirely pure CUDA kernel compilation, with host driver overhead
  eliminated).
* Kernels are cached only for the GPU architecture present during
  precompilation. Without a GPU (for example on an HPC login node) only the host
  code is cached, and kernels compile on the first run. Precompile on a GPU node
  to cache them as well.
* Only the precompiled types and lane counts are cached. Other types and
  explicit lane counts still work and benefit from the type-erased host driver,
  compiling only their new CUDA kernels on first use. By default that means
  `Float32`, the `WendlandC2` kernel, both `SymplecticTimeStepping` and
  `SingleNeighborTimeStepping`, the viscosity and density diffusion models of
  the examples, one-lane gather kernels for all cases, and four-lane kernels
  for small 2D cases (`StillWedge*`). Keep `FloatType`, the models and (for
  explicit tuning) `GPULanesPerParticle` consistent between runs to benefit.

The following preferences, stored in `LocalPreferences.toml`, change the
workload. Restart Julia after setting them; the package then precompiles again.

```julia
using Preferences, SPHExampleGPU
# choose precompile coverage: "fast" (default: CaseBuilder + 2D mDBC + 3D DBC + measurements),
# "full" (also caches 2D DBC, Moving/PlanarShifting, Floating, 3D mDBC, and geometry tools),
# or "host" (host-only, no CUDA kernels during precompilation)
set_preferences!(SPHExampleGPU, "precompile_profile" => "full")
# also cache Float64 (the test suite and CPU parity runs use it)
set_preferences!(SPHExampleGPU, "precompile_float_types" => ["Float32", "Float64"])
# also cache additional explicit gather lane counts (default [1]; [1, 4] adds small-2D 4-lane kernels)
set_preferences!(SPHExampleGPU, "precompile_gpu_lanes" => [1, 2, 4, 8, 16, 32])
# also cache the kernels of GPUDoublePosition = true for every case
set_preferences!(SPHExampleGPU, "precompile_double_position" => true)
# also cache concave/holed DelaunayTriangulation in SavePolygonVTKHDF (default false)
set_preferences!(SPHExampleGPU, "precompile_polygon_triangulation" => true)
# turn the workload off, e.g. while editing the package source
set_preferences!(SPHExampleGPU, "precompile_workload" => false; force = true)
```

## What the GPU does differently

The CPU code loops over cells, evaluates each particle pair once and scatters
the two halves into per thread arrays that are reduced afterwards. On the GPU
that would need atomics or large reductions, so the GPU version instead uses
the standard *gather* formulation:

* **One thread (or a few warp lanes) per particle.** The thread of particle
  `i` loops over the particles of the 9 (2D) or 27 (3D) surrounding cells and
  accumulates `dρ/dt`, the acceleration and the optional kernel and shifting
  sums in registers, then writes them once. No atomics, no per thread arrays,
  no reduction step, no zeroing of arrays. For small particle counts the
  neighbour loop is split over several lanes of a warp (each lane takes every
  `K`-th candidate) and the partial sums are merged with warp shuffles, so a
  3 000 particle 2D case still keeps the whole GPU busy.
* **CPU pair semantics.** The CPU's density diffusion uses `Dⱼ = -Dᵢ` as a
  short cut that is not symmetric in the particle roles. The gather kernel
  reconstructs which particle of a pair was the CPU's `i` (lower index inside
  a cell, higher index across cells) and calls the very same
  `compute_viscosity`/`compute_density_diffusion` functions with the same
  signature. Use `GPUInteractionFastMath = false` to retain strict arithmetic
  for CPU comparisons; fast math is enabled by default. As on the CPU, the models receive the densities of the state being
  evaluated (`ρᵢ, ρⱼ, ρᵢ⁻¹, ρⱼ⁻¹`) as arguments, so the corrector loop sees the
  predictor density and velocity, and the reciprocals are computed once per
  particle instead of once per pair.
  The separate GPU model `FourtakasDensityDiffusion()` instead evaluates the
  reference wave-maker's DDT2 inner operator from each target's viewpoint.
  It uses the neighbour's reciprocal density and a nonlinear hydrostatic
  correction, and suppresses the whole diffusion sum when a prescribed wall
  lies within the support radius. `FourtakasDensityDiffusion(full = true)`
  selects DDT3, retaining fluid-fluid diffusion near walls while excluding
  wall pairs. `TaylorFourtakasDensityDiffusion(; full = false)` and
  `TaylorComplexDensityDiffusion()` provide fast degree-3 Horner Taylor 7th-root
  polynomial variants (see below). `ComplexDensityDiffusion()` retains its
  existing CPU pair orientation and fluid-fluid diffusion near walls.
  `AntuonoDensityDiffusion()` implements Antuono et al. (2010, 2012)
  MLS-renormalized $\delta$-SPH density diffusion: a fluid-only pre-pass
  (`launch_renormalized_density_gradient!`) computes
  $\langle\nabla\rho\rangle_i^L = \mathbf{B}_i^{-1} \sum_j (\rho_j - \rho_i) \nabla_i W_{ij} V_j$
  (falling back to zero for ill-conditioned/isolated particles with
  $\lambda_{\min}(\mathbf{B}_i) < 0.1$) and subtracts
  $\frac{1}{2}(\langle\nabla\rho\rangle_i^L + \langle\nabla\rho\rangle_j^L) \cdot (\mathbf{x}_j - \mathbf{x}_i)$
  from $(\rho_j - \rho_i)$ in $\boldsymbol{\psi}_{ij}$ on fluid-fluid pairs,
  annihilating constant, linear, and smooth quadratic density profiles while
  retaining full fourth-order damping of high-frequency acoustic noise (see
  [test/antuono_diffusion.jl](test/antuono_diffusion.jl)).
  `AntuonoDensityDiffusion(; frozen = true)` evaluates the gradient once per symplectic step. In
  closed domains with a fused `ConservativePressure` correction it follows from the pressure
  gradient of the correction's setup pass, which removes the pre-pass altogether. On SPHERIC
  Test 22 all errors agree to three digits. On Test 06 one run gave a pressure-drag error of `0.1755`,
  within the run-to-run scatter of the default.
* **Fluid gating of density diffusion by select, not early exit.** The
  `LinearDensityDiffusion` and `ComplexDensityDiffusion` terms act only between
  two fluid particles. The CPU code returns early when either particle is not
  fluid (about 6% faster there). On the GPU that `return` is a divergent branch
  inside the pair loop: it pays off for warps of boundary particles and costs
  in warps of fluid particles with boundary neighbours. Measured on an RTX
  A1000 (Float32, pair kernel time, 9 interleaved rounds, median ratio to the
  old MotionLimiter multiply): early exit 1.00 (DamBreak2D), 1.02
  (StillWedge2D), 1.01 (DamBreak3D), 0.99 (Duckling3D), a wash; a branch
  free select of the finished term 0.98, 0.99, 0.90, 0.96. The models
  therefore compute the term unconditionally and select it. A multiply by one
  is exact, so this is equivalent to the old form; the only differences seen
  in tests are ulp level and come from FMA contraction in `dot`, which can
  change with any recompile.
* **Dense uniform grid + counting sort.** Particles are binned into cells of
  edge `H` on a grid covering their bounding box (plus a one cell margin).
  A histogram (atomics), a prefix scan and a scatter reorder all particle
  arrays by cell in a single fused gather kernel; the three cells of one row
  form one contiguous index range so a 3D particle scans 9 ranges instead of
  27 cells. `GPUCellSubdivision = 2` bins at `H/2` with a 5x5(x5) stencil
  instead (25 row ranges in 3D), which scans 42 % less volume in 3D and 31 %
  in 2D; see the next point for what that buys. The reorder is followed by an in-cell insertion sort, which makes
  runs bitwise reproducible (`GPUDeterministicSort = false` skips it). The
  cell list is only rebuilt when the accumulated displacement exceeds `h`,
  exactly like the CPU version. Gravity and motion factors are derived from
  particle type instead of stored or reordered as separate arrays.
* **Half width cells (`GPUCellSubdivision = 2`).** Candidates per particle
  drop from 30.5 to 21.8 (DamBreak2D), 34.3 to 23.7 (MovingSquare2D), 520 to
  322 (DamBreak3D) and 262 to 159 (Duckling3D); the share of candidates
  inside the support rises from 20-31 % to 32-46 %. The pairs found are the
  same (tested with the density diffusion off, where every term is
  antisymmetric: both grids agree to 1e-14). The price is 25 instead of 9 row
  ranges per particle in 3D (iterated lazily; a 25-tuple would unroll the
  pair body 25 times), a grid with 4-8 times more cells, and an mDBC kernel
  that visits the fluid ranges of 125 instead of 27 cells. Measured on an RTX
  A1000 (Float32, device time per step, 9 interleaved rounds, median ratio to
  `GPUCellSubdivision = 1`): with one lane per particle the pair kernel takes
  0.84 (DamBreak2D mDBC), 0.73 (MovingSquare2D), 0.77 (DamBreak3D), 0.65
  (Duckling3D mDBC) and the whole step 0.94, 0.76, 0.77, 0.73. With the
  automatic lane split of the small cases (32, 4, 8, 4 lanes) the pair kernel
  takes 1.41, 0.85, 0.94, 0.81 and the step 1.33, 0.87, 0.93, 0.94: the lanes
  stride each of the 25 short row ranges separately, and the mDBC kernel
  time roughly doubles. The default therefore stays 1, the grid whose pair
  orientation reproduces the CPU results; use 2 for large cases that run with
  one lane per particle. A row-per-lane prototype did not improve the measured
  3D cases; shorter ranges alone do not justify changing scheduling. A full run of the 3D dam break at
  `dp = 0.0085` (1.6 s simulated, `GPUCellSubdivision = 2`,
  `GPULanesPerParticle = 1`) finished 40 s sooner than with the `H` grid.
* **Lanes per particle (`GPULanesPerParticle`).** With one lane, particle
  `i` gets thread `i`, and that thread visits every candidate itself. With
  `K` lanes, particle `i` gets `K` consecutive threads of a warp instead:
  lane `k` starts at candidate `k` of each row range and steps by `K`, so the
  `K` lanes together visit every candidate exactly once, each accumulating
  its own partial sums. At the end the partial sums are merged across the
  lanes with warp shuffles (`lanes_sum`) and lane 0 writes the result; the
  mDBC kernel does the same for its ghost node matrix. The option exists
  because a small case has too few particles to fill the GPU: an RTX A1000
  holds roughly 16 000 resident threads per pass, so a 3 000 particle 2D
  case with one lane leaves most of the chip idle. The automatic choice
  (`0`) is dimension-aware: it targets roughly one resident thread per
  particle-lane in 3D and one quarter of that target in 2D, where neighborhoods
  generally contain fewer candidates. This avoids assigning large lane groups
  solely because the particle count is low. Lanes
  interact badly with half width cells: they stride within one row range and
  only finish together when the range holds many candidates. With `H/2`
  cells there are 25 rows per particle, each about five times shorter, so
  lanes sit idle while the loop overhead is paid 25 times instead of 9 (the
  1.41 above). Even on the `H` grid, 32 lanes took 2.6 times the device time
  of 1 lane on the pair kernel of the 6 700 particle 2D dam break; many lanes
  only help when the GPU would otherwise be idle, and they cost real work in
  shuffles and duplicated loop control. The heuristic was tuned on wall time
  on Windows, where launch overhead dominates the small cases, so device
  time alone is not the whole picture, but a sweep with `benchmark/tune.jl`
  on the small cases is worth doing. Rule of thumb: large cases run with 1
  lane and `GPUCellSubdivision = 2`; small cases keep both defaults unless
  measured otherwise.
* **mDBC launch shape.** Run `julia --project=. benchmark/tune_mdbc.jl --quick`
  from `gpu_version` to compare mDBC block sizes and lanes per ghost on the
  2D still wedge and 3D duckling cases. Omit `--quick` for the full sweep,
  add `--float64` for double precision, or pass case name substrings. The
  sweep holds the force shape fixed and reports paired whole-run timings,
  work counts and final particle-state differences.
* **Finer cells need measurement, not a lower rejection rate alone.** The
  existing grid also supports `GPUCellSubdivision = 3, 4, ...`; cells have
  edge `H/R`, with `(2R+1)^(D-1)` contiguous row ranges. The traversal
  investigation below measures `R = 1, 2, 4`, including cell-list rebuilding,
  mDBC and host orchestration, without changing the defaults or equations.
* **Fused element-wise kernels.** Half step, density limiting, and prescribed
  motion are one kernel; the final step also computes the block wise reduction
  of the time step limits and the maximum displacement. Pressure is not stored
  as a particle property on the host or GPU: the interaction kernel evaluates
  it on demand in registers from the evaluated density, and output intervals
  compute it on the host from the downloaded density (and particle type for
  Updated mDBC) when writing VTKHDF files or sampling pressure probes. The
  corrector advances the position with the half step velocity times `dt`, the
  same symplectic scheme as the CPU `FullTimeStep`. The launch count depends
  on boundary, cache and predictor-fusion modes. Single-block final integration
  also commits the step at its reduction barrier.
* **Device resident time step.** The time step, the simulated time, the
  displacement bound that triggers a cell list rebuild and the loop flags
  live on the device. A single block kernel turns the block wise reduction
  of the previous step into `dt` and decides whether the step may run; the
  other kernels read `dt` from device memory and exit at once when it may
  not. The host enqueues a batch of steps (its size estimated from the last
  read back, at most `GPUMaxStepsPerSync`), reads the state back once, and
  only then rebuilds the cell list or writes an output. Because nothing in
  the launch sequence of a step changes from step to step, it is captured
  as graphs of up to 32 steps and replayed (`GPUUseGraph`), which removes most of
  the per launch overhead that bounds the small 2D cases on Windows.
  With multiple reduction blocks, interior graph steps combine the completed
  step's commit with the next timestep selection. A batch of `B` steps saves
  `B - 1` launches and retains complete first/last steps, the same stop decisions,
  and the same arithmetic. Direct launches select each timestep separately.
  See the [paired benchmark and validation](benchmark/batch_commit.md).
  The last block of final integration to finish runs that commit, or the
  combined commit and selection, itself instead of a following single-block
  launch: each block publishes its partial reductions and counts itself in a
  device counter, and the block that completes the count reads every partial
  and resets the counter. Each step needs one launch fewer, and every decision
  and value is unchanged; only the timestep selection that starts a graph batch
  or a direct step keeps its own launch. Floating bodies, open boundaries,
  density observers and `GPUSyncTimers` keep the separate launches. On the RTX
  A1000 (three warmed, alternating rounds of complete runs), eleven cases from
  3,027 to 171,496 particles (2D/3D, DBC/mDBC, wedges, lid-driven cavities,
  dam breaks, moving squares and the duckling) kept every frame bit-identical.
  Their median elapsed-time change was −0.5% (range −14.5% to +5.9%), within
  the timing noise of these short runs: a launch-count reduction, not an
  established speedup.
* **Batches queued behind readbacks.** With `GPUAsyncOutput = true`, the host
  queues the next batch of steps before it waits for the current batch's
  readback, so the device keeps working while the host reads the step state,
  logs progress and hands frames to the writer. Readbacks alternate between
  two pinned mirrors. When a batch is expected to reach its output deadline,
  the frame download, a one-thread kernel that installs the next deadline
  (the device-side equivalent of `set_output_time!`) and the first batch of
  the next interval follow it in stream order. The deadline advance acts only
  after the batch reached its deadline; otherwise queued steps continue the
  current interval, and stop flags turn them into no-ops after a rebuild
  request. Queued batches end at the projected rebuild, like host-sized
  batches, and no batch is queued behind one that is expected to need a
  rebuild. Every step, timestep and stop decision is unchanged, so particle
  states and frames are bit-identical to the synchronous loop. Sampled or
  clipped output schedules, timestep diagnostics, stage observers,
  `GPUSyncTimers`, `DualSPHysicsSymplectic`, open boundaries, floating bodies
  and periodic domains keep the synchronous loop. Fixed grids are included;
  their escape check runs at the end of each batch, so once a particle
  freezes, later frames can depend on where queued batches end. The log reports
  how many frames were queued behind their batch and how many queued
  downloads were discarded. On the RTX A1000 (Float32 with Float64 positions,
  warmed, alternating runs), `StillWedgeMDBC.jl` (3,027 particles, 8,502
  steps, 401 frames) took 0.450 s instead of 0.590 s (median of five) with
  all frames bit-identical; before, the GPU idled for a median 0.38 ms at each
  of its 403 readbacks. A 3 s lid-driven cavity run, dominated by 322 host
  rebuilds, took 1.56 s instead of 1.59 s (median of six), also with
  bit-identical frames. With `GPUFixedGrid = true` (four warmed rounds, every
  frame bit-identical to the synchronous loop): the wedge took 0.415 s instead
  of 0.555 s, the 3 s cavity at dx = 0.01 1.510 s instead of 1.535 s, a 5 s
  cavity at dx = 0.02 (37 frozen particles) 0.650 s instead of 0.675 s, the
  2D mDBC dam break 0.280 s instead of 0.290 s and the 3D dam break 0.860 s
  instead of 0.880 s. The 2D moving square alternated between two GPU clock
  states in both loops, with matching times in each state.
  A device-side fixed-grid rebuild queued behind each batch, tried on the same
  cases, was not consistently faster than these host rebuilds and is not used.
* **mDBC on the GPU.** One thread (or `K` lanes) per boundary particle with
  a ghost node gathers the fluid neighbours of the node, assembles the
  `(D+1)×(D+1)` system in registers and solves it with StaticArrays inside
  the kernel. The launch covers only those particles: the reorder of every
  cell list rebuild also relists the ghost node owners in cell order
  (`GhostIndex`, mapping ghost slots to current particle indices), so the
  warps are dense instead of scattered over the fluid particles that are
  interleaved with the boundary in cell order and exit at once. The neighbour
  loop tests the distance before it loads the particle type, so only the
  candidates inside the support (roughly a third) pay for the second load.
* **Asynchronous output.** Output fields are downloaded asynchronously into
  two pinned staging buffers. In single-file mode (`ExportSingleVTKHDF = true`),
  the collector converts and writes completed particle downloads directly into
  the `PolyDataFrameWriter` slab slot, only materializing `SimParticles` fields
  during intermediate frames when required by `SimMeasurements` or
  `ExportGridCells` (and once at the end of the run so the final state remains
  in `SimParticles`). In multi-file mode, the collector copies completed
  downloads into a reusable host frame queue (`GPUOutputQueueBytes`, allocated
  on demand and reused) and immediately returns the staging buffers.
  In uniform-grid runs where particle metadata changes only on a cell-list
  rebuild, a field mask lets each staging buffer reuse its `ID`, `Type`,
  `GroupMarker` and cell ID data until the next rebuild. Positions and
  other live fields still download for every frame; the exported grid still
  comes from the frame's current positions. Fixed-grid, open-boundary,
  DualSPHysics-style stepping and runs with device-state sampling or density
  observers retain full frame downloads.
  Progress log lines are emitted and flushed at each output interval, independently
  of queued frame writes. A separate task writes queued frames to disk in order,
  so HDF5 writes do not
  prevent the collector from receiving subsequent frames. The collector runs
  in the simulation's thread pool; the writer prefers the other pool. Use
  `julia -t 2,1` to give collection and simulation enough CPU threads while
  disk writes run separately. With only one CPU thread, blocking writes can
  still interrupt simulation launches.
  No frames are dropped:
  sustained disk throughput below frame production eventually fills the queue
  and makes the simulation wait. GPU downloads still precede subsequent kernels
  on the simulation stream. File writes
  are batched: appending one frame to the transient `vtkhdf` file costs some
  35 tiny HDF5 operations (extend and write one element of every
  bookkeeping dataset, update the step count), about 20 µs each, which for a
  3 000 particle frame was three times the cost of the particle data. The
  writers (`PolyDataFrameWriter`, `GridFrameWriter`) keep the dataset
  handles open and collect frames in host memory, at most 16 or as many as
  fit into `GPUOutputBufferBytes`, then write them with one hyperslab write
  per dataset. Small batches occupy one chunk; large particle batches span
  chunks capped at 1 MiB per dataset. This avoids slow HDF5 writes caused by
  frame-sized chunks in cases with many particles, without changing output
  values, precision or timestamps. The particle buffer budget counts the
  actual Float64 positions written to the file; at least one frame is allocated
  even when it exceeds the budget. The cell grid frame is
  built in preallocated buffers instead of one array per cell. The
  measurements of the previous two-staging-buffer pipeline (Float32, RTX A1000,
  cell grid exported, default threads) show
  the run time has become nearly independent of the number of frames: the
  2D dam break (6 678 particles, 4 448 steps) takes 0.79 s with 2 frames,
  0.82 s with 51 and 0.90 s with 201 frames (1.04 s before batching, 1.63 s
  before the asynchronous download); the 2D still wedge (3 027 particles,
  8 499 steps) takes 0.86 s with 41 frames and 0.96 s with 401 frames
  (0.98 s and 1.49 s before batching, when the simulation thread waited
  0.34 s for the writer). What remains of the difference is the host
  synchronization of the step loop at every output time, the enqueueing of
  the copies and the file close, not the writing. `GPUAsyncOutput = false`
  writes the frame on the simulation thread instead (the download stays
  asynchronous). `benchmark/bench_output_interval.jl` measures the run time
  as a function of the output interval; its `--buffer-mib` option sets the
  frame buffer.
  `benchmark/bench_particle_chunks.jl` compares the previous batch-sized chunks
  with bounded chunks on MovingSquare2D using warmed, alternating runs and
  verifies matching solver counters, final states and saved particle fields.
  Pressing `Ctrl+C` during `RunSimulation` drains queued downloads, flushes and
  closes VTKHDF and log files, then opens the results written so far in
  ParaView. A Julia exit while the simulation is running triggers the same
  finalization.
* **Double positions (`GPUDoublePosition = true`).** DualSPHysics stores
  `posxy`/`posz` as doubles and everything else as floats, and hands the
  interaction kernels a `float4 poscell`: the position relative to the
  corner of the particle's cell plus the cell index, so that a pair distance
  is `(poscell₁ - poscell₂) + cellsize * (cell₁ - cell₂)` in single
  precision. The nonperiodic GPU force path uses this representation;
  periodic DBC can opt in with `GPUPeriodicCellCoordinates`. With the option on, `Position`,
  the half step position and the mDBC ghost node positions are `Float64`
  arrays on the device (and on the host when the particles are allocated
  with `AllocateDataStructures(SimGeometry, SimMetaData)`); velocities,
  densities, pressures, accelerations, the kernel sums and all constants
  stay `FloatType`. The element-wise kernels add the `Float32` increment to
  the `Float64` position (one promoted add per particle) and write the
  `PosCell` of the half step position. The final step kernel writes the
  `PosCell` of the start-of-step position of the next step, so no separate
  pass over the particles is needed; prescribed motion and the floating body
  placement refresh the particles they move, and a cell list rebuild
  rewrites every `PosCell` for the new order and cells. The
  interaction and mDBC kernels take a *pair source* argument, either the
  position array (plain mode, unchanged code path and bitwise unchanged
  results) or the `PosCell` array, and form every pair vector with
  `pair_vector`: `(relᵢ - relⱼ) + s * (cellᵢ - cellⱼ)` with `s = H / R` the
  cell edge and the cell difference `(rowcell - cellⱼ, -dy, -dz)` read off
  the stencil row being scanned. A `PosCell{3, Float32}` is 16 bytes, so the
  pair loop moves the same data as before instead of the 24 bytes of a
  `Float64` position and does no `Float64` arithmetic. A ghost node is
  referred to its own cell in the same way. With `FloatType = Float64` the
  option is a no-op. Measured on the 2D still wedge (DBC, `dp = 0.01`)
  translated by 10 000 m in both directions and run for 218 steps: plain
  `Float32` ends 1.1e-3 from the `Float64` reference with a 2e-3 density and
  8 % velocity error, `Float32` with double positions 1.7e-6, 1.2e-5 and
  2e-4, the same as the untranslated `Float32` run; the step time was
  identical.

Data stays on the GPU for the whole run; the host `StructArray` passed to
`RunSimulation` holds the state of the last written output (reordered by
cell, like the CPU version) when the function returns.

### Simulation result

`RunSimulation` returns a `SimulationResult` after output has drained and files
have closed. Existing calls can continue to ignore the return value.

```julia
result = RunSimulation(; SimGeometry, SimMetaData, SimConstants, SimKernel,
    SimLogger, SimParticles, SimViscosity, SimDensityDiffusion, SimTimeStepping)

result.final_state.particles       # same host array as SimParticles, in cell order
result.final_state.floating        # body-state host vectors, or nothing
result.final_state.time            # actual solver time; may overshoot SimulationTime
result.performance.steps          # steps taken during this call, including resumed runs
result.performance.wall_time_seconds
result.performance.mparticle_steps_per_second
result.diagnostics.cell_list_rebuilds
result.diagnostics.step_state_readbacks
result.configuration.effective    # resolved kernel, operators, precision and launch settings
result.configuration.fallbacks    # requested settings that could not be used, with reasons
result.configuration.execution    # actual graph/direct batch counts and capture failures
result.termination_reason          # :completed or :interrupted
```

`final_state` also snapshots `iteration` and `timestep`. Copy its `particles`
array to keep it independent of later changes to `SimParticles`. Only allocated
host columns are available; compact-buffer allocation rules still apply. The
result retains no solver device buffers.

Performance statistics include simulated time advanced, mean timestep,
milliseconds per step and output writer time. Wall time covers setup, final
downloads, output draining and finalization. Writer time may overlap GPU work;
it must not be added to wall time. Rates with no completed steps are `NaN`.
`performance.phase_timings` is an independent copy of `SimMetaData.HourGlass`,
including entries from before the call if that timer was reused. Unless
`performance.phase_timings_synchronized` is true (`GPUSyncTimers`), section
timings measure host enqueue/readback boundaries, not GPU kernel durations.
Diagnostics also include particle and written-frame counts (including the
initial frame), grid dimensions, frozen particles, grid-status and bounding-box
readbacks, capacity growths and captured graph count.

`configuration` is available with both `StoreLog` and `NoLog`. It snapshots
`requested` options, implementation `capabilities`, and the last `effective`
driver settings. These identify the SPH kernel and interaction specialization,
diffusion model/operator, viscosity model/arithmetic, precision, pair coordinates,
time stepping, boundary/shifting modes, cell subdivision, interaction-field cache,
lane count and graph eligibility. Radial linear diffusion is reported as
`:symmetric_reciprocal_density`; unsupported combinations report `:reference`
and a fallback reason. Scalar SPS support is resolved independently. Capability
support does not establish accuracy or CPU equivalence.

`configuration.execution.path` reports `:direct`, `:cuda_graph`, `:mixed` or
`:not_run` from submitted batches. Its `graph_batches`, `direct_batches` and
`graph_capture_failures` counts survive graph-cache invalidation. Batches may
contain steps gated off by device stop flags, so these are launch counts, not
accepted-step counts. A failed capture uses direct launches for that batch;
later batches may capture successfully. The first failure warning includes
the underlying CUDA exception when available and states that graphs remain
enabled. The corresponding `configuration.fallbacks` entry retains its
`detail` string after successful retries, so use `configuration.execution`
to distinguish an earlier failure from sustained direct execution.
`effective.use_graph` describes
eligibility, while `execution` records what happened. `GPUSyncTimers = true`
disables graphs and limits batches to one, with an explicit fallback reason if
graphs were requested. `StoreLog` writes resolved settings at startup, changes
at output-interval boundaries, and a final summary with observed execution.
The startup configuration appears before the progress table. Subsequent
configuration reports go only to `SimulationOutput.log`, so they do not
interrupt console progress or displace the final timing and results output.
Runtime warnings remain visible, and the complete final configuration is
also available in `result.configuration`.

To inspect settings before a run, use
`effective_configuration(meta, kernel, diffusion, viscosity; particle_count = n)`.
This preview does not execute kernels or attempt graph capture. Automatic lanes
query the CUDA device; explicit `GPULanesPerParticle` settings can be inspected
without a GPU. Run the reporting and capture-fallback regressions with:

```bash
julia --project=. -t 4,0 test/effective_configuration.jl
```

A caught interrupt returns `termination_reason = :interrupted` after cleanup
and a final device download. Since it can stop midway through a step,
`final_state.complete` is false; its time and iteration refer to the last
committed step, and its particle/body snapshot may contain partly evaluated
state. Normal completion sets `complete = true`. Other errors still propagate
after cleanup rather than returning a result.

### Measurements

Use `MeasurementConfig` to opt into pressure and velocity probes, water-column
heights, free-surface tracking, or any combination. Each probe uses the
simulation's coordinate dimension; in 2D the vertical axis defaults to 2 and
in 3D it defaults to 3.

```julia
measurements = MeasurementConfig(
    pressure_probes = [MeasurementProbe("gauge", (0.25, 0.5))],
    velocity_probes = [MeasurementProbe("outlet", (1.0, 0.1))],
    water_column_probes = [WaterColumnProbe("column", (0.25, 0.0))],
    free_surface = FreeSurfaceDomain((0.0, 0.0), (1.2, 0.0), 0.02),
    sample_every = 1,
)

RunSimulation(;
    SimGeometry, SimMetaData, SimConstants, SimKernel, SimLogger, SimParticles,
    SimViscosity, SimDensityDiffusion, SimTimeStepping,
    SimMeasurements = measurements,
)
```

The default combined output stores all selected series in the same
`<SimulationName>.vtkhdf` file as blocks under `/VTKHDF`, linked through
`/VTKHDF/Assembly/Measurements`; set
`ExportSingleVTKHDF = true` when constructing the metadata. Samples share the
particle output times, and `sample_every` can reduce their frequency without
changing the simulation step. The GPU computes and writes measurements on its
existing output worker, not in the timestep kernels. Pressure and velocity use
normalized SPH interpolation over fluid particles within `SimKernel.H`, using
the exact `SimKernel` instance (kernel family, smoothing length and dimension)
and the simulation's periodic boundaries, including transverse shifts. For a
particle field `A`, each probe records `sum(W * A / ρ) / sum(W / ρ)`; the common
particle mass cancels. This preserves constant fields near walls and free
surfaces. Only fluid particles contribute, and probes with no positive kernel
weight return `NaN`. Pressure is evaluated per particle before interpolation,
using the simulation's equation of state when no stored pressure is present.
The output records the kernel name, smoothing length, support radius and
weighting as probe-block attributes. Density is staged for both pressure and
velocity probes even when omitted from `OutputVariables`.
Water-column height is the nonnegative height above
the probe's vertical coordinate within its radius (the kernel support radius by
default; zero means the surface is below the probe and `NaN` means no particle
was found).
Free-surface values are the highest fluid-particle coordinate in each
horizontal bin; empty bins contain `NaN`. Each block stores its coordinates in
`Points`, series in `PointData`, and frame times in `Steps/Values`. Probe names
and surface-grid metadata are in `FieldData`.
Omitting `SimMeasurements` creates no measurement datasets or extra downloads.
Fields omitted from `OutputVariables` are added only to the existing GPU output
staging when the selected measurements need them.

### Modes are type parameters

As in the CPU package, the optional features of a run are type parameters of
`SimulationMetaData{Dimensions, FloatType, SMode, KMode, BMode, LMode}` rather
than boolean flags, so the fused kernels are specialised at compile time:

| Parameter | Types | Meaning |
|-----------|-------|---------|
| `SMode` | `NoShifting`, `PlanarShifting`, `typeof(PlanarShifting(fraction))` | particle shifting |
| `KMode` | `NoKernelOutput`, `StoreKernelOutput` | store the kernel and kernel gradient sums for output |
| `BMode` | `NoMDBC`, `SimpleMDBC`, `UpdatedMDBC` | Boundary formulation (mDBC needs `ParticleNormalsPath` or generated ghost fields; see "Choosing the mDBC formulation") |
| `LMode` | `NoLog`, `StoreLog` | write the simulation log file |

Trailing parameters can be omitted, `SimulationMetaData{2, Float32}(...)`
selects all defaults. `RunSimulation` takes the time stepping scheme as
`SimTimeStepping`: `SymplecticTimeStepping()` evaluates two neighbour loops per
step and is the scheme validated against the CPU; `SingleNeighborTimeStepping()`
reuses the corrector derivative of the previous step as the next predictor and
evaluates one neighbour loop per step. Like the CPU scheme it applies the mDBC
correction (with `SimpleMDBC`) to the boundary densities before every half
step, and it evaluates the derivative at the accepted full state (mDBC,
pressure, neighbour loop) before the first step and after every cell list
rebuild. Unlike the CPU it does not re-evaluate the carried derivative every
20 steps. Because both packages share these types
and the `AllocateDataStructures(SimGeometry, SimMetaData)` form, the case
definitions in `benchmark/cases.jl` construct against either package.

The GPU-only `DualSPHysicsSymplectic()` path reproduces the reference DBC
predictor/corrector, Float64 clock, neighbour-relative timestep limits and
increment-averaged wall velocities. It currently requires direct execution,
one gather lane, double positions, Wendland C2, artificial viscosity and
Fourtakas inner diffusion, without floating bodies or external forces. See
the [wave-maker guide](example/Wavemaker/README.md) for the matched setup and
explicit reference exclusions. Existing integrators retain their arithmetic.
For periodic reference runs, `DualSPHysicsSymplectic(cache_periodic_queries = true)`
precomputes the same image search limits before each interaction stage. It retains
row and pair order while adding 48 bytes per particle in 2D or 72 in 3D to live
device support storage. The option defaults to `false`, including in WaveMaker;
its benefit depends on the interaction compiler settings and workload.
`GPUPeriodicImages = true` (the default) builds dense periodic sources for DBC
in 2D/3D with either standard integrator or the DualSPHysics-style scheme.
It preserves the selected diffusion and viscosity models. Dense original-owner
and cell metadata retain reference pair orientation for ordered diffusion and
SPS viscosity; neighbor summation order and rounding can still change.
Copies stay out of integration, timestep reductions and exports. Their grid
grows outside graph capture when needed, and source-build diagnostics count
active graph replays rather than queued or stopped work. The source grid is
derived from the original grid, or finite reference domain bounds when supplied.

`GPUPeriodicImages = false` searches an all-fluid `PeriodicBox` directly
(`GPUKernels.TorusSearch`) when positions use the working precision
(`GPUDoublePosition = false`), stepping is symplectic, and shifting modes, kernel output and
boundary forces are off. Each query is centered on the particle's current position and
widened by the live cell-overflow bound, so both particles of a pair find each other between
cell-list rebuilds. It needs no image particles and keeps the fused predictor, corrector and
conservative-pressure passes, which makes SPHERIC Test 22 with `ConservativePressure` 2.1 to 2.7
times faster per step. Other periodic cases retain the legacy translated-query backend.
The reference scheme also accepts `periodic_images = false`. mDBC and periods
no larger than twice the support radius retain queries automatically, with
the reason recorded in the resolved configuration. Nonperiodic cases allocate
no copy workspace.

The legacy query-backend selection will be deprecated in a future release once
copies support the remaining boundary modes and full-run validation is complete.
The opt-out remains supported today; no removal version is scheduled.

To benchmark the standard 2D case while preserving its symplectic integrator,
complex hydrostatic diffusion, fixed grid and CUDA graphs:

```sh
julia --project=. -t 2,0 benchmark/periodic_backend_defaults.jl 0.1 0.002 4
```
The reference driver also honors `GPUInteractionAlwaysInline` and
`GPUInteractionFastMath`, independently of the scheme's pressure/diffusion
`fast_math` option.

`SPHKernelInstance` accepts optional `η²` and `αD` keywords. Omitting them
retains the existing normalization and `(0.01h)^2` regularization. The
wave-maker explicitly selects DualSPHysics' `(0.1h)^2` regularization and its
normalization evaluated from the reference smoothing length.

`GPUPeriodicCellCoordinates = true` enables working-precision cell-relative
force coordinates for the periodic query backend with mixed position precision. It is
selected by the reference wave-maker. The default `false` retains periodic
absolute-coordinate arithmetic. This changes rounding and requires numerical
validation; it is not a bitwise-preserving performance option.

### Planar shifting

For fixed-resolution GPU runs, use `PlanarShifting` as the shifting type in
`SimulationMetaData` for uncapped shifting. Use
`SimulationMetaData{2, Float32, typeof(PlanarShifting(0.1))}(...)` to cap
each displacement component at 10% of the particle spacing. The constructor
accepts nonnegative fractions and defaults to `Inf`.

The fixed-resolution GPU driver supports this mode with
`SymplecticTimeStepping`, `SingleNeighborTimeStepping`, and
`DualSPHysicsSymplectic`.

The corrector sums `(m? / ??) ??W??` over fluid and boundary neighbors and
applies `-2 h |v?| ?t` times that gradient using the predicted velocity and
the full timestep. The variable-resolution backend uses neighbor-volume
weighting with its own free-surface scaling and accepts the bare
`PlanarShifting` type.

### GPU specific `SimulationMetaData` options

| Option | Default | Meaning |
|--------|---------|---------|
| `GPUSyncTimers` | `false` | Synchronize after every phase so the `TimerOutputs` table shows real per kernel times (costs a few percent). |
| `GPUDeterministicSort` | `true` | Sort particles inside each cell after the counting sort; results become bitwise reproducible between runs. |
| `GPUMaxCells` | `50_000_000` | Abort with a clear message if the neighbour grid would need more cells (a particle escaped). |
| `GPUPeriodicImages` | `true` | Dense periodic sources for supported DBC runs. `false` searches all-fluid `PeriodicBox` cases directly in fused passes when supported, and otherwise selects legacy translated queries. mDBC and short periods retain queries automatically; nonperiodic runs allocate no copies. The legacy selection is intended for future deprecation after compatibility and trajectory validation. |
| `GPUFixedGrid` | `false` | Retain the initial particle-grid bounds. Particles crossing locked sides freeze and are logged at rebuilds; allowed sides grow without shrinking. See "Fixed grid and directional expansion". |
| `GPUGridExpansion` | `((false, false), ...)` | One `(negative, positive)` Boolean pair per axis, selecting which sides of a fixed grid may expand. Requires `GPUFixedGrid = true`. |
| `GPUInteractionThreads` | `128` | Threads per block of the force gather. Uniform mDBC inherits this value when `GPUMDBCThreads = 0`. |
| `GPUMDBCThreads` | `0` | Threads per block for Simple mDBC and cloned-pressure ghost correction. Use a whole number of warps, up to 1024 threads, within the device kernel's resource limits. Zero inherits the force block size in uniform runs and uses 128 in variable-resolution runs. |
| `GPUMDBCLanesPerGhost` | `0` | Lanes per ghost owner (1, 2, 4, 8, 16, or 32). Zero inherits the resolved force lanes in uniform runs and uses one lane in variable-resolution runs. Changing the lane count can change the order of floating-point sums in the ghost solve. |
| `GPUShortRowBitWalk` | `false` | Enumerate interaction rows with at most 32 candidate indices using a lane bit set when the lane count divides 32. The uniform-grid solver supports this option outside DualSPHysics-style stepping. StillWedge enables it explicitly. |
| `GPULanesPerParticle` | `0` (auto) | Warp lanes that share one particle's neighbour loop (1, 2, 4, ... 32). The automatic choice targets roughly one resident thread per particle-lane in 3D and one quarter of that in 2D, where neighborhoods generally contain fewer candidates; it caps lanes at 32 and combines them with warp shuffles. Explicit settings are unchanged. Use `1` for large cases and together with `GPUCellSubdivision = 2` (see "Lanes per particle" above). |
| `GPUInteractionAlwaysInline` | `true` | Force helper-function inlining in the interaction kernel without requesting relaxed floating-point semantics. Independent of fast math; set to `false` to disable. Benchmark the intended model and GPU. |
| `GPUInteractionFastMath` | `true` | CUDA fast math in the interaction kernel and its callees, including custom models. Allows approximate arithmetic, reassociation, Float32 subnormal flushing and NaN/Inf assumptions. Set to `false` for strict interaction arithmetic. Independent of forced inlining; other kernels retain their existing compilation options. See "Interaction compiler options" below. |
| `GPURadialInteractions` | `false` | **Experimental** scalar Wendland C2 contractions and symmetric linear diffusion using `(ρᵢ⁻¹ + ρⱼ⁻¹) / 2`. Supported with `ZeroDensityDiffusion`, `LinearDensityDiffusion` or `ZeroGravityLinearDensityDiffusion`, and `ZeroViscosity`, `ArtificialViscosity`, `Laminar` or `LaminarSPS`, in 2D/3D Float32/Float64. SPS retains its original ordered tensor calculation; the other supported viscosities use direct symmetric evaluation. Other combinations warn and use reference interactions. Changes the reference diffusion operator as well as rounding; see below before opting in. |
| `GPUScalarSPSViscosity` | `false` | **Experimental**, separately selectable rank-one SPS stress contraction with `LaminarSPS` in 2D/3D Float32/Float64. Preserves the closure and CPU pair ordering, but changes rounding. Does not require `GPURadialInteractions`. Other viscosities warn and use their existing path. |
| `GPUPreloadInteractionTypes` | `true` | Reuse the loaded fluid predicate for reference `LinearDensityDiffusion`. Retains the diffusion formula and pair orientation, but compiler fusion/rounding can change. Set `false` for the previous type-loading path. Other diffusion models, effective radial interactions and variable resolution explicitly fall back without preloading. |
| `GPUBoundaryForces` | `true` | Evaluate the momentum equation for boundary particles too, as the CPU does (their acceleration only enters the force based time step limit). `false` skips it and saves 10-20 % in cases with many boundary particles, at the price of a slightly different adaptive time step. |
| `GPUAsyncOutput` | `true` | Write output files on a task while the GPU continues (see "Asynchronous output"), and queue each next step batch before waiting for a readback where supported (see "Batches queued behind readbacks"). `false` keeps the synchronous loop. |
| `GPUMaxStepsPerSync` | `32` | Upper bound on the steps enqueued between two host read backs of the device resident step state. The actual batch is the estimated number of steps until the next cell list rebuild or output. `1` reproduces a synchronization per step. |
| `GPUUseGraph` | `true` | Cache CUDA graphs of 1, 2, 4, 8, 16, and 32 steps and compose each host batch from them. Disabled automatically with `GPUSyncTimers`. |
| `GPULegacyTimestep` | `false` | Opt back into the old ordinary timestep expression based on absolute position. The default uses the neighbor pair signal and maximum speed; it preserves the selected integrator and interaction operators. Does not change the separate `DualSPHysicsSymplectic` scheme. |
| `GPUClipTimeStepToOutput` | `false` | Shorten adaptive timesteps to land exactly on output deadlines, including `SimulationTime`. Changes trajectories and potentially step counts; see "Exact output deadlines" below. |
| `GPUCellSubdivision` | `1` | Positive integer `R`: cells of edge `H/R` on axes `2..D` (and along `x` when `R > 1` unless `GPUXCellSubdivision` overrides it), a `(2R+1)^D` isotropic stencil, and `(2R+1)^(D-1)` contiguous row ranges. `1` uses `H` on axes `2..D`, `2` uses half-width cells, and `4` uses quarter-width cells. Finer isotropic grids reduce candidates but increase dense-grid memory, row overhead and mDBC work. With reference interactions, only `R = 1, Rx = 1` reproduces the CPU's density-diffusion pair orientation. Radial symmetric diffusion removes that orientation dependence; accumulation and SPS rounding can still differ. Benchmark the intended precision, lane count and boundary mode before changing it. |
| `GPUXCellSubdivision` | `4` (`max(4, GPUCellSubdivision)`) | Positive integer `Rx`: cells of edge `H/Rx` along the contiguous `x` axis (`CellGrid{D, R, Rx}`). By default (`Rx = 4`), each contiguous x-row is narrowed to `2.25H` (with `R = 1`: `3^(D-1)` row ranges; with `R = 2`: `5^(D-1)` row ranges). Like `GPUCellSubdivision > 1`, `Rx > 1` reorders particles into finer x-subcells, changing summation order and reference density-diffusion pair orientation (set `GPUXCellSubdivision = 1` for strict CPU reference pair orientation); exported VTKHDF grid cells continue to use cubic edge `H / GPUCellSubdivision`. |
| `GPUPartitionedCellList` | `true` | Partition the cell-sorted particle array into a contiguous fluid block (`1:n_fluid`, indexed by `CellStart`) followed by a contiguous boundary/non-fluid block (`n_fluid+1:N`, indexed by `WallCellStart`). Enabled across uniform-grid nonperiodic, periodic (both `GPUPeriodicImages = true` — partitioning the dense periodic image workspace as well — and translated periodic queries), open-boundary (`OpenChannel`, `ImpingingJet`), fluid-coupled native rigid-body (`SimRigidBodyDynamics`), and standard-stepping variable-resolution (`VariableResolution`) runs. Simple mDBC, Updated mDBC, and open-boundary ghost kernels scan only fluid cells; native rigid-body contact broad-phase and variable-resolution interface checks scan only solid cells (`WallCellStart`) and partitioned wall targets skip solid–solid pairs; interaction gathers specialize Fluid–Fluid pairs, skip empty Fluid–Wall rows via `WallRowMask`, skip wall–wall scans for stationary `!GPUBoundaryForces` DBC/Simple mDBC runs, skip wall target gathers entirely for stationary `!GPUBoundaryForces` `UpdatedMDBC`/`ClonedPressureBoundary` runs, and skip `Fixed` wall targets in `partitioned_wall_interaction_kernel!` when floating bodies coexist under `!GPUBoundaryForces` `ClonedPressureBoundary`. Open-boundary and variable-resolution partitioned runs keep constant launch shapes so CUDA graphs survive particle emission/retirement without invalidation. Disabled automatically for solid-only (`n_fluid == 0`) native rigid-body runs, 2D `NoMDBC` runs with `GPUBoundaryForces = true`, as well as `DualSPHysicsSymplectic` and density-observer runs. See "Fluid / boundary partitioned cell lists" below. |
| `GPUPackVelRho` | `true` | Use 16-byte packed `(vx, vy, vz, ρ)` (`VelRho{3, Float32}`) as canonical on-device velocity/density storage in supported 3D `Float32` runs (including uniform-grid, periodic — both `GPUPeriodicImages = true` and translated queries — open-boundary, native rigid-body, and standard-stepping variable-resolution runs) so interaction gathers, dense periodic-image builds, `UpdatedMDBC` ghost gathers, MLS interface reconstruction, cell-list reorders, and elementwise integration kernels issue single 128-bit `LDG.E.128` / `STG.E.128` transactions without duplicating `Velocity`/`Density` buffers. With `GPUCompactBuffers = true`, predictor state reuses `scratch.VelRho` (`-4` bytes/particle vs `GPUPackVelRho = false`, zero extra bytes on fused predictor), and `0` bytes overhead when `GPUCompactBuffers = false`. Inactive in 2D or `Float64`. Set `false` to store separate `Velocity` and `Density` arrays. |
| `GPUPackPosition` | `false` | Opt-in 16-byte aligned `Pos4{3, Float32}` (`(x, y, z, 0)`) canonical on-device position storage for 3D `Float32` runs (`TP === Float32`, e.g., under `GPUOriginShift = true`). Emits single 128-bit `LDG.E.128` / `STG.E.128` loads/stores (55 vs 56 regs, 0 spills, bit-exact `0.0` diff) instead of three 32-bit loads/stores straddling cache lines, at `+4` B/particle per position buffer (`+8` B/particle with reorder scratch). Defaults to `false` because on 2 MB L2 laptop GPUs (`sm_86`) it gains `+0.6%–1.0%` at `R = 1, Rx = 4` (`DamBreak3D`) while losing `-0.7%–1.9%` at `R = 2 + SphClip` and `Duckling3D_MDBC`; enable to benchmark on high-L2 desktop GPUs (`benchmark/profile_target_gpu.jl`). Inactive in 2D, `Float64`, or `GPUDoublePosition = true`. |
| `GPUSphericalRowClip` | `true` | Enable exact particle-local spherical row-range clipping whenever `GPUCellSubdivision >= 2` in supported uniform-grid nonperiodic, open-boundary, native rigid-body (`SimRigidBodyDynamics`), and periodic-image (`GPUPeriodicImages = true`) runs. Each target particle (and mDBC ghost) skips out-of-sphere `(dy, dz)` rows and narrows each row's `x`-subcell range using its cell-relative offset and a live 8-byte (two-slot) device-side conservative cell-overflow bound `δ` (zero for freshly binned periodic images), preserving every accepted neighbor. Inactive at `GPUCellSubdivision = 1` or on translated periodic queries (`GPUPeriodicImages = false`). |
| `GPURebuildSkin` | `0.0` | Optional particle cell-overflow skin in units of `H` (for example `0.04`) that triggers a cell-list rebuild when a device-overflow poll sees `>= GPURebuildSkin * H` while `GPUSphericalRowClip` or `GPUNetDisplacementRebuild` is active, keeping `δ` tight across long high-speed runs. Single-GPU 3D ISPH keeps spherical clipping enabled with this option; its clipped ISPH kernels (with or without the skin) widen the clip by the live device overflow `δ` of the current positions, so predictor, PPE, projection and shifting passes on a stale cell list keep every pair within `H` that the `±R` stencil reaches. It polls overflow every `min(4, max(1, GPUMaxStepsPerSync))` steps (every step with synchronized timers or timestep diagnostics). Eligible Float32 3D ISPH skin runs without output-time clipping, moving/floating bodies, external forces, damping, shifting, or diagnostics finalize adaptive `dt` on-device and read it with the PCG status transfer. `0.0` (default) retains the standard `h` rebuild threshold. |
| `GPUNetDisplacementRebuild` | `true` | Trigger cell-list rebuilds from the live device-side maximum cell-face overflow (`2 * δ >= h`, tracked in the existing 8-byte `CellListWorkspace.cell_overflow` buffer across fluid, moving and floating/native-rigid particles at predictor and accepted states) instead of the loose cumulative `F_DX += 4 * max_i ‖xₙ⁺ - xₙ‖` bound. Enabled across uniform-grid nonperiodic, periodic, open-boundary, and native rigid-body (`SimRigidBodyDynamics`) runs (preserving emission-triggered rebuilds). Cuts rebuilds by `1.5×–2.0×` on oscillatory 3D sloshing, moving-wall, open-channel and mDBC flows with zero extra VRAM while keeping `δ` bounded for `GPUSphericalRowClip`. Disabled automatically for `GPULegacyTimestep = true`, `DualSPHysicsSymplectic`, variable-resolution and density-observer runs; set `false` for legacy cumulative rebuild cadence. |
| `GPUSparseGrid` | `false` | Enable a **Sparse 2-Level Brick Grid** with 3D Morton (Z-order) brick ordering for 3D uniform-grid nonperiodic simulations. Level 1 stores a coarse brick directory of power-of-two `4H × 2H × 2H` bricks (for example `16 × 4 × 4 = 256` fine subcells at `R = 2, Rx = 4`, compressing the directory `256×` with packed per-brick fluid/wall presence bits); Level 2 allocates `CellStart`/`Counts` only for occupied bricks ordered along a 3D Morton curve while keeping x-subcells contiguous inside each brick. Eliminates empty-air VRAM explosion on sparse 3D domains and splash-prone flows (up to `12.6×` less cell-list VRAM on an `8 × 2 × 5 m` splash flume at `R = 2, Rx = 4`, and splash-proof where dense `R = 2` exceeds `GPUMaxCells`). Inactive in 2D, periodic, variable-resolution, open-boundary, native rigid-body, `DualSPHysicsSymplectic`, or density-observer runs. See "Sparse 2-level brick grid" below. |
| `GPUDoublePosition` | `false` | Store and integrate the particle positions (and the mDBC ghost node positions) in `Float64` while everything else stays in `FloatType`; the pair loops use cell relative `FloatType` coordinates (see "Double positions" above). Use it for `Float32` runs of domains far from the origin or with many steps. No effect with `FloatType = Float64`. Allocate the particles with `AllocateDataStructures(SimGeometry, SimMetaData)` so that the input is read in `Float64`. |
| `GPUOriginShift` | `true` | Enabled by default on `Float32` runs (`GPUDoublePosition = false`) — including `ISPHTimeStepping`, `VariableResolution` (two-domain WCSPH, nested multi-level hierarchies, 2D/3D attached/floating boxes, and `VRISPH` with a local `Float64` origin per refinement box), periodic, open-boundary (`OpenChannel`, `ImpingingJet`), and native rigid-body (`SimRigidBodyDynamics`) runs — to preserve mantissa precision on domains offset far from `(0, 0, 0)` whose local span fits in 24 mantissa bits without paying for `Float64` device positions or `PosCell` conversions (saving 28 B/particle in 2D and 40–57 B/particle live VRAM in 3D on uniform domains, and 81.8 B/particle on 3D variable-resolution domains on top of compact buffers; skipping `PosCell` buffers on `PeriodicImageWorkspace` too; under `ISPHTimeStepping` on `sm_86`, paired 5-round alternating runs vs `GPUDoublePosition = true` measured **2.92×** on 332k 2D `MovingSquare`, **3.11×** on 25k 3D hydrostatic box, and **4.52×** on 64k 3D Taylor-Green vortex). `AllocateDataStructures(SimGeometry, SimMetaData)` keeps host `Position`/`GhostPoints` in `Float64`; in `RunSimulation` the `Float64` domain bounding-box midpoint (or each refinement box's midpoint in `VariableResolution`) is subtracted before converting to `Float32` and added back in `Float64` on download, VTKHDF output, grid-cell export, floating-body/spring logs and measurements. Damping, external force centers, prescribed motion/rotation, floating bodies, native rigid joints/springs/references, open-boundary planes/reserves, variable-resolution limits/MLS/interface queries, and periodic bounds are shifted automatically. Automatically inactive when `GPUDoublePosition = true`, `FloatType = Float64`, `GPULegacyTimestep = true`, `DualSPHysicsSymplectic`, or raw device `SimStateSampling`; set `false` for unshifted `Float32` coordinates. |
| `GPUCacheInteractionFields` | `false` | Cache inverse density and pressure per particle for reuse in neighbor interactions. Adds two `FloatType` scalars per particle (8 bytes with `Float32`, 16 with `Float64`), independently of `GPUCompactBuffers`. Refreshed for each evaluated density state, including predictor and mDBC corrections. Trades memory for fewer neighbor-loop divisions and EOS evaluations; benchmark elapsed solver time for your case. |
| `GPUFusePredictor` | `true` | Fuse the first gather and half-step prediction for stationary nonperiodic DBC symplectic runs with `GPUInteractionFastMath = true`. Separate predictor caches and cell-relative positions prevent concurrent input overwrites. Prediction inherits interaction fast math and may change trajectories slightly. Moving walls, floating bodies, external forces, rotations, open boundaries, mDBC, periodic, single-neighbor, strict-math and variable-resolution runs retain separate prediction. See "Gather/predictor fusion" below. |
| `GPUCompactBuffers` | `true` | Omit unused ghost, kernel-output and shifting buffers on the GPU, and omit inactive `Cells`, `Kernel`, `KernelGradient`, `GhostPoints` and `GhostNormals` columns on the host when allocated with `AllocateDataStructures(SimGeometry, SimMetaData)`; store enabled mDBC ghosts and Updated mDBC state only for ghost-owning boundaries, without ghost reorder scratch; share position/velocity predictors with existing reorder scratch; and remove acceleration sorting shadows. Acceleration is refreshed before post-rebuild readers. Fixed predictor writes are skipped; boundary density and requested force calculations are retained. Host and GPU IDs use `Int32` and group markers use `UInt8`, `UInt16` or `UInt32` only when every value fits; otherwise each field independently retains its original width. Precision and neighbor ranges are unchanged. `false` restores the previous full host and GPU allocation layout. |
| `GPUOutputQueueBytes` | `256 * 2^20` | Separate host memory budget for frames between the download collector and disk writer. Allocated on demand and reused; capacity for at least one frame. Used with `GPUAsyncOutput`. |
| `GPUOutputBufferBytes` | `256 * 2^20` | Host memory for output frames that are held before they are written to the single `vtkhdf` file (see "Asynchronous output"). The number of frames per flush uses the particle fields plus an initial grid-size estimate, at least 1 and at most 16. Dense grid frames are checked against the remaining byte budget and can flush sooner; a frame larger than the budget is written immediately. `0` writes every frame at once. |
| `GridOutputTimes` | `nothing` | Independent export cadence for `ExportGridCells = true`: `nothing` (default) writes a grid frame at every `OutputTimes` frame; a positive scalar interval or strictly increasing vector of timestamps (including `Float64[]` for none) exports occupied cubic grid cells (`edge = H / GPUCellSubdivision`) only on particle output frames reaching those times, cutting grid HDF5 volume without altering stepping or particle output. Occupied cells are extracted on the GPU via a 1-bit-per-cell bitmask + prefix-scan compaction (`OccupiedCellsWorkspace`, `occupied_cells_gpu!`; **4.3×–17.4× faster** than host `Set` + `QuickSort` on 171k–366k 3D cases at `R = 2`), removing per-frame `CellID` DMA and host `Position` pooling for grid export, with automatic host fallback for sparse outliers. |
| `OutputVariables` | `DEFAULT_OUTPUT_VARIABLES` | PointData fields written to particle VTKHDF output (only required device fields are downloaded). Pass `copy(SLIM_OUTPUT_VARIABLES)` (`["Velocity", "Pressure", "Type"]`, ~38% less PointData than `DEFAULT_OUTPUT_VARIABLES`) or `String[]` (positions only) to reduce output I/O on heavy 3D runs. |
| `GPUTimestepDiagnosticsEvery` | `0` | Record the timestep limiter every N output intervals in `<SimulationName>_Timestep.csv`; `0` disables diagnostics. Works with `NoLog`, either integrator, CUDA graphs and asynchronous output. |

`OutputTimes` also accepts `Float64` values or vectors when `FloatType = Float32`.
The positions of `Float32` runs are written as `Float64` to the output files
in either case (that is the point precision of the writer).

### Exact output deadlines

By default the solver takes full adaptive timesteps and saves the first state
strictly beyond each output deadline. The saved timestamp is the actual
integration time, so the final state can be up to one adaptive step beyond
`SimulationTime`. This preserves the existing stepping behavior used for CPU
reference comparisons.

Set `GPUClipTimeStepToOutput = true` in `SimulationMetaData` to use
`dt = min(adaptive_dt, next_output_time - current_time)`. For example:

```julia
meta = SimulationMetaData{2, Float32}(
    SimulationName = "ExactFrames", SaveLocation = "output",
    SimulationTime = 0.025, OutputTimes = 0.01,
    GPUClipTimeStepToOutput = true)
```

This saves the initial state and integrated states at `0.01`, `0.02`, and
`0.025`, represented in Float64. A vector such as
`OutputTimes = [0.01, 0.02]` gives the same deadlines; the simulation end is
included even when absent from the schedule. Clipping applies to both time
stepping schemes, prescribed motion and floating bodies, with direct launches
or batched CUDA graphs, and with single-file or numbered VTKHDF output.
Measurements share these frame times. No interpolation is used, and reaching
a deadline exactly does not take an extra step.

For a diagnostic replay with extra output frames, pass
`SimOutputClipTimes` to `RunSimulation` as a sorted subset of the explicit
`OutputTimes` vector ending at `SimulationTime`. The standard symplectic
solver still clips at those times. Other outputs record the first accepted
state at or after their requested time, using the actual state time.

Shorter steps change the numerical trajectory, subsequent adaptive timesteps
and potentially cell-list rebuilds. Changing `OutputTimes` with clipping enabled
can therefore change the trajectory and iteration count. Frequent deadlines
can add solver steps; compare actual step counts when timing runs. For example,
with a constant adaptive step of `0.004` and an end time of `0.0131`, deadlines
at `0.0045` and `0.009` require six clipped steps instead of four full steps
(which end at `0.016`). Clipping only at the final time takes four steps.

Run the deadline, graph, rebuild and saved-state regressions from the repository root:

```bash
julia --project=gpu_version -t 2,0 gpu_version/test/output_deadlines.jl
```

### Reporting the timestep limiter

Set `GPUTimestepDiagnosticsEvery = 1` in `SimulationMetaData` to record the
last accepted timestep at every output interval, or use `2`, `10`, etc. to
sample every second, tenth, etc. interval. `OutputTimes` controls the output
schedule, including irregular schedules. The initial frame has no accepted
step and is not sampled. The default `0` allocates no diagnostic buffers and
creates no diagnostic file; positive values add an ID reduction each step.

`<SimulationName>_Timestep.csv` contains `OutputTime`, the accepted step's
`Iteration`, its start `Time`, actual `TimeStep`, `Criterion`, `ParticleID`,
`ForceTimeStep` and `AcousticViscousTimeStep`. Both candidate limits include
the CFL factor and follow the solver's existing formulas:

```julia
force_dt = CFL * minimum(sqrt(h / norm(a)) for a in acceleration)
visc = maximum(abs(h * dot(v, r) / (dot(r, r) + η²)) for (r, v) in zip(position, velocity))
acoustic_viscous_dt = CFL * (h / (c₀ + visc))
```

The criterion is `force` or `acoustic_viscous`; its particle ID identifies
the minimum force limit or maximum viscous term, respectively. These are
stable input IDs, preserved as integers through cell sorting and compact
buffer allocation. Equal particle limits choose the lowest ID; equal
criteria before applying CFL choose `force`. Frozen entries omitted by final integration have no
contribution. If no particles contributed, `ParticleID` is blank. A step
shortened below both physical limits is reported as `output`, also with a
blank ID. Candidate values and IDs come from the same state as the solver's
reduction, including when a selected step waits for a cell-list rebuild.

Records describe one sampled step per selected interval, not every step or
the most restrictive step in the interval. Diagnostics retain the original
timestep calculation and trajectories, with extra GPU reduction work while
enabled and a small result download at sampled outputs.

Under `ISPHTimeStepping`, `GPUTimestepDiagnosticsEvery > 0` works directly with
the default `GPULegacyTimestep = false` (keeping `GPUOriginShift = true`) and
writes `OutputTime,Iteration,Time,TimeStep,Criterion,ParticleID,ConvectiveTimeStep,ViscousTimeStep,ForceTimeStep,MaxTimeStep,PCGIterations,PCGRelResidual,FreeSurfaceParticles`
where `Criterion` is `convective`, `viscous`, `force`, `max_dt`, `fixed`, or
`output` and `ParticleID` holds the stable integer ID of the limiting particle
when a particle speed or fluid acceleration governs the step. In addition,
ISPH runs report per-interval and run-wide PCG telemetry (mean iterations, max
relative residual, and free-surface particle count) in `SimulationLogger`
(`StoreLog`) and expose structured run-wide totals on
`SimulationResult.diagnostics.pcg`.

### Logging CUDA and particle memory

With the `StoreLog` mode, the simulation log includes CUDA runtime, driver and
library information, the active GPU name, compute capability, total VRAM and
CUDA.jl version. It also records dimensionality, physics/position precision and
particle counts by type, so fluid and boundary populations can be matched when
comparing with DualSPHysics.

The timing table appears at the bottom of the console output, after the final
diagnostics and completion message. With `StoreLog`, it also ends the saved log.

Progress `Run Time`, `Time/Sec`, estimated finish dates and the final
`Simulation took` message use elapsed wall time from a monotonic clock started
when `RunSimulation` begins. This includes setup, untimed work and output waits;
the final duration includes draining and closing output. For resumed runs, the
rate uses physical time advanced during the current run. The rate and finish
date are unavailable until physical time advances. The timing table continues
to report individual measured sections. Direct logging-helper calls use the
clock started when the logger was created.

Memory figures use exact bytes, MiB (`2^20` bytes) and average bytes per total
particle, using the actual element types and allocated field lengths:

* **CPU particle arrays**: host `SimParticles` array payload for the allocated
  host columns. With `AllocateDataStructures(SimGeometry, SimMetaData)` and
  `GPUCompactBuffers = true`, inactive `Cells`, `Kernel`, `KernelGradient`,
  `GhostPoints` and `GhostNormals` columns are omitted on the host as well.
  This excludes geometry inputs, output/staging buffers, array headers and
  spare capacity; it is not total process RAM.
* **GPU particle arrays (state + reorder)**: all live device particle fields,
  including compact boundary fields, metadata and reorder scratch.
* **GPU support arrays**, **GPU cell-list workspace** and **GPU auxiliary arrays**
  are separate breakdowns. Auxiliary arrays include prescribed motion,
  reductions, timestep state and floating bodies. Shared array objects, such as
  the Updated-mDBC boundary-slot map, are counted only once across the breakdown.
* **GPU accounted buffers total** sums those device categories. It excludes
  output/staging buffers, CUDA context/JIT/graph storage, allocator reservations
  and allocation overhead; it is not total or peak VRAM use.
* **CUDA pool**: active CUDA memory-pool usage (`CUDA.used_memory()`), reserved
  pool capacity (`CUDA.cached_memory()`) and current free device VRAM
  (`CUDA.free_memory()`) at the time of each snapshot.
* **Output staging & buffer capacity**: page-locked host download staging buffers,
  asynchronous host output-queue capacity (with its maximum frame count) and
  the HDF5 writer buffer budget (`PolyDataFrameWriter` / `GridFrameWriter` or
  multi-file component buffers).

The startup snapshot is taken after device allocation but **before the first
cell-list rebuild**. The final snapshot uses the current cell-list capacity,
including growth during the run; neither snapshot is a high-water measurement.
Do not compare these payload totals directly with a solver's process RAM or
allocator-reserved VRAM without matching the accounting scope. Low-level,
host-only `InitializeLogger` calls explicitly mark GPU memory as unreported
when no device buffers are supplied, and report unavailable CUDA when appropriate.

Focused logging regressions (host tests also run without a GPU):

```bash
julia --project=gpu_version -t 2,0 gpu_version/test/logging.jl
julia --project=. -t 2,0 test/logging.jl
```

### Cached interaction fields

Set `GPUCacheInteractionFields = true` in `SimulationMetaData` to reuse inverse
density and pressure from device memory instead of recomputing them for every
accepted neighbor. `example/FloatingCylinder2d.jl` enables this option. With mixed position
precision, cell-relative positions are already stored per particle; by default
(`GPUCacheInteractionFields = false`), both inverse density and pressure are
computed on demand from density.
Within each accepted pair, continuity, density-budget diagnostics, divergence
cleaning, and applicable shifting terms share the neighbor volume. The gather
forms it from the neighbor's interaction mass and the evaluated stage's
reciprocal density, including mDBC wall updates. Reuse is local to the gather,
so there is no volume buffer to load or refresh between stages.
The cache uses one dense vector for `InvDensity` and one for `Pressure` in
`GPUSupportArrays`, shared between the full and predictor states unless gather/predictor
fusion is active. Both are
refreshed after prediction and boundary corrections. For stationary non-mDBC
runs (no active prescribed motion or floating bodies), final integration
reads the predictor reciprocal before overwriting the caches with the accepted
density's reciprocal and pressure. Startup and every cell-list reorder explicitly
refresh them; steady steps need no separate cache-preparation launch.
Other paths still recompute caches before start-of-step interactions. Low-level
`launch_final_step!` callers retain predictor caches unless they supply
`next_inverse_density` and/or `next_pressure` destinations.
It adds no reorder scratch and works with
either compact or full buffers, both time stepping schemes, prescribed motion,
floating bodies, and CUDA graphs.

The stored reciprocals feed continuity, pressure forces, diffusion, shifting,
SPS stresses, ghost-node `m/ρ` weights, the final density update and cubic-spline
tensile correction. Existing `m * invρ` terms also reuse the cache. Pair-dependent
denominators such as `ρᵢ + ρⱼ` are evaluated from the pair densities.

The option preserves the interaction formulas and pair ordering. Separating
reciprocal calculation from interactions can still change floating-point
rounding. The extra reads and preparation work mean a speedup is case dependent;
compare warmed whole-solver runs with matching step and rebuild counts. No fixed
saving per physical second is guaranteed. Leave it `false` for minimum storage.
Select it before allocating support arrays; changing it during a run requires
reallocating those arrays and the step/graph state.

Validate accepted-state cache fusion and compare warmed, alternating complete
cached runs (including particle/grid output) against the pre-fusion revision:

```bash
julia --project=gpu_version -t 2,0 gpu_version/test/final_state_caches.jl
julia --project=gpu_version -t 2,0 gpu_version/benchmark/final_state_caches.jl --profile
```

The benchmark requires git revision `a2f57c4` locally, checks exact accepted
states and every exported HDF5 dataset, and matches step/rebuild/readback counts.
It writes paired unprofiled timings to `final_state_caches_results.csv`; optional
preparation-entry profiling runs separately and is not included in the timings.
Use `--rounds=N`, `--duration=seconds`, `--dx=spacing`, or `--output=path` to change
the run size and result destination.

On an NVIDIA RTX A1000 Laptop GPU with Julia 1.12.7, the default four-second
generated wedge (`dx = 0.02`, 3,027 particles, Float32 physics / Float64 positions,
symplectic, `R = 1`) retained exactly 8,500 accepted steps, three rebuilds and
405 state readbacks. Separate profiling counted 8,503 preparation entries before
fusion and three afterward; final-integration entries stayed at 8,503 (including
guarded no-ops). Accepted particle state and every particle/grid HDF5 dataset
matched exactly. Two independent sets of 21 alternating, unprofiled complete
runs, including output, measured median paired elapsed-time reductions of 1.27%
and 1.15%, with the fused driver faster in 19/21 and 18/21 pairs. Individual
ratios ranged from 0.736 to 1.062 and 0.725 to 1.038, respectively: this is a
small, noisy, hardware-specific improvement, not a kernel-count-based speedup.

### Gather/predictor fusion

`RunSimulation` enables `GPUFusePredictor` for the stationary DBC symplectic
path described in the settings table. The first neighbor gather directly uses
each target's acceleration and density rate to produce its half-step state,
removing one kernel launch and intermediate derivative reads. The predictor
uses the same integration helper as the separate kernel, compiled with the
interaction kernel's fast math. Small trajectory differences can accumulate;
`GPUFusePredictor = false` restores separate prediction. This setting changes
neither the integrator nor the neighbor search or diffusion operator.

Both gathers retain dense position/velocity inputs. Predictor pressure and
reciprocal density have separate buffers when interaction fields are cached,
adding `2 * sizeof(FloatType)` bytes per particle. Mixed-precision compact runs
also separate the two cell-relative position buffers, adding
`sizeof(PosCell{D,FloatType})` bytes per particle. The combined addition is
20 bytes per particle in 2D with Float32 physics and Float64 positions (60,540
bytes for the 3,027-particle StillWedge case). Full buffers already have distinct
cell-relative positions. These are live support-buffer costs, separate from
allocator reservations and whole-solver memory. Low-level support constructors
keep their previous allocations unless passed `fuse_predictor = true`.

The effective setting is recorded in `result.configuration.effective.fuse_predictor`.
Validate sorting, graph replay, fixed/frozen entries and cache ownership, then
compare warmed alternating complete runs, including particle and occupied-cell
output and all saved-frame positions:

```powershell
julia --project=gpu_version -t 4,0 gpu_version/test/predictor_fusion.jl
julia --project=gpu_version -t 4,0 gpu_version/benchmark/predictor_fusion.jl --rounds=9 --duration=4
```

The benchmark accepts a maximum 5 mm position difference by default and reports
velocity, density, pressure and frame-time differences separately. It requires
matching step, rebuild and readback counts. See the [measurement notes](benchmark/predictor_fusion.md)
for results and their limits.

### Fluid / boundary partitioned cell lists

`RunSimulation` enables `GPUPartitionedCellList = true` by default on uniform,
non-rigid-body, non-observer runs outside `DualSPHysicsSymplectic` — including
periodic runs (both `GPUPeriodicImages = true` and translated queries) and
open-boundary (`OpenChannel`, `ImpingingJet`) runs — except 2D `NoMDBC` runs
with `GPUBoundaryForces = true` (where neither mDBC ghost scans nor wall-pair
skipping can amortize the split fluid/wall pass). During each cell-list rebuild, fluid particles are
packed into indices `1:n_fluid` (indexed by `CellStart[1:ncells+1]`) and all
remaining particles (`Fixed`, `Moving`, `Floating`, `Frozen`) into `n_fluid+1:N`
(indexed via the fixed-pointer `WallCellStartView` over
`CellStart[ncells+1:2*ncells+1]`), with `n_fluid` published to `n_fluid_dev`
during scatter so rebuilds add no host readback or separate shift kernel.
Fluid and boundary histograms share one contiguous `2 * ncells` `Counts` buffer
and a single `2 * ncells` inclusive prefix scan (producing `CellStart` and
already-shifted `WallCellStart` in one pass with half the memsets). When
`GPUDeterministicSort = true`, `scatter_kernel!` / `partitioned_scatter_kernel!`
record every cell with `count >= 2` once (via warp-aggregated atomics at
`k == 1`) into `MultiCells` (`<= cld(N, 2)` `Int32`s), and
`compact_cell_sort_kernel!` sorts only those cells (per-thread insertion sort
for `<= 32` particles, 32-lane warp-cooperative Batcher odd-even mergesort for
crowded cells `> 32`), skipping all empty and single-particle cells while
producing bit-identical `Perm`. On `NVIDIA RTX A1000 Laptop GPU` (`sm_86`,
prepared cell-list rebuilds on cell-sorted 3D states), this speeds up rebuilds
by **1.050×–1.207×** across `DamBreak3D_dp0.0085` (171k) and
`Duckling3D_MDBC_dp0.005` (366k) at `R=1..2, Rx=2..4` (for example `0.374 → 0.310 ms`
on 171k `DamBreak3D` `R=1, Rx=4` and `0.836 → 0.740 ms` on 366k `Duckling3D`
`R=2, Rx=4`), with larger gains on sparser grids. Low-level `CellListWorkspace`
constructors default to `partitioned = false` so existing low-level APIs and
buffer layouts are preserved unless requested; enabling partitioning extends
`CellStart` and `Counts` to `2 * cap + 1` and `2 * cap` `Int32`s (reusing the
same cell grid).

Because fluid particles keep their identical relative `(CellID, index)` order
inside `1:n_fluid`, reference `LinearDensityDiffusion` preserves its exact
fluid–fluid pair orientation. Ghost correction (`launch_mdbc!` and
`launch_updated_mdbc!`) scans only `CellStart`, eliminating boundary-candidate
filtering and `ParticleType` loads in ghost stencils. In `launch_interactions!`,
fluid targets (`1:n_fluid`) and boundary targets (`n_fluid+1:N`) are compiled
into separate `partitioned_fluid_interaction_kernel!` and
`partitioned_wall_interaction_kernel!` kernels sized from host-tracked `n_fluid`
(initialized from `SimParticles.Type` and refreshed only on fixed-grid freezing,
with zero readbacks on ordinary rebuilds):

- Fluid targets execute a specialized Fluid–Fluid loop followed by a Fluid–Wall
  loop that skips empty boundary rows in one comparison.
- Stationary `GPUBoundaryForces = false` `UpdatedMDBC`/`ClonedPressureBoundary`
  runs skip launching the wall kernel entirely (zero wall threads launched),
  keeping wall `Acceleration`, `dρdtI`, and `∇Cᵢ` zeroed on startup and freeze
  rebuilds.
- Stationary `GPUBoundaryForces = false` DBC/Simple mDBC runs launch a lean
  wall–fluid-only continuity kernel (`SkipWallWall`, 31 registers and 100%
  occupancy at 128 threads/block on `sm_86`, vs 55 registers / 75% occupancy in
  the unified kernel), omitting redundant wall pair-signal reductions.
- When both fluid and wall kernels run (outside `GPUSyncTimers = true`), they
  write disjoint `PairSignalPartials` slots (`cld(N * K, threads) + 1` entries)
  and execute concurrently via a non-blocking stream fork/join captured directly
  into the CUDA step graph, avoiding sequential wave-tail serialization.

On NVIDIA RTX A1000 Laptop GPU (`sm_86`, 5-round warmed alternating paired A/B
with matching step, rebuild, and readback counts), splitting the partitioned
interaction kernel with concurrent CUDA-graph dispatch improves whole-solver
throughput by `+4.7%` (`1.047×`) on 171k 3D DamBreak DBC (`GPUBoundaryForces = false`),
`+2.2%` (`1.022×`) with `GPUBoundaryForces = true`, `+4.6%` (`1.046×`, bit-exact)
on 366k 3D Duckling `SimpleMDBC` (`dx = 0.005`), `+3.2%` (`1.032×`, bit-exact)
on 55k 3D Duckling `SimpleMDBC` (`dx = 0.01`), and `+1.4%` (`1.014×`, bit-exact)
on 2D `StillWedge` `UpdatedMDBC`.

The effective setting is recorded in `result.configuration.effective.partitioned_cell_list`.
Validate partitioned workspace mechanics, mDBC/Updated mDBC/DBC modes, moving
walls, floating bodies, caching, radial interactions and fixed-grid freezing
with:

```powershell
julia --project=gpu_version -t 4,0 gpu_version/test/partitioned_cell_list.jl
```

Paired, warmed, alternating end-to-end `RunSimulation` measurements (5 rounds,
CUDA graphs, `Float32`, `GPUXCellSubdivision = 4`, NVIDIA RTX A1000 Laptop GPU,
`sm_86`, Julia 1.12.7) with matching step, rebuild and readback counts:

| Case | Particles (Fluid / Wall) | `GPUBoundaryForces` | Partitioned vs unpartitioned | Max Δx |
| --- | ---: | :---: | ---: | ---: |
| 2D Tank, `SimpleMDBC` | 2,440 (2,106 / 334) | `false` | +7.0% (1.08×), IQR [0.900, 0.964] | 1.7e-6 |
| 2D Tank, `UpdatedMDBC` | 2,440 (2,106 / 334) | `false` | +11.9% (1.14×), IQR [0.877, 0.907] | 1.3e-6 |
| 3D DamBreak (`dx=0.02`), DBC | 15,128 (8,736 / 6,392) | `true` | +2.7% (1.03×), IQR [0.969, 0.985] | 4.8e-7 |
| 3D DamBreak (`dx=0.02`), DBC | 15,128 (8,736 / 6,392) | `false` | +16.1% (1.19×), IQR [0.839, 0.898] | 4.6e-7 |
| 3D DamBreak (`dx=0.02`), `SimpleMDBC` | 15,128 (8,736 / 6,392) | `false` | +11.9% (1.13×), IQR [0.863, 1.026] | 6.4e-7 |
| 3D DamBreak (`dx=0.02`), `UpdatedMDBC` | 15,128 (8,736 / 6,392) | `false` | +31.9% (1.47×), IQR [0.676, 0.700] | 9.6e-7 |
| 3D DamBreak (`dx=0.012`), DBC | 55,203 (38,012 / 17,191) | `true` | +0.7% (1.01×), IQR [0.991, 1.052] | 1.8e-7 |
| 3D DamBreak (`dx=0.012`), DBC | 55,203 (38,012 / 17,191) | `false` | +10.9% (1.12×), IQR [0.852, 1.002] | 2.1e-7 |
| 3D DamBreak (`dx=0.012`), `SimpleMDBC` | 55,203 (38,012 / 17,191) | `false` | +16.5% (1.20×), IQR [0.795, 0.846] | 3.6e-7 |
| 3D DamBreak (`dx=0.012`), `UpdatedMDBC` | 55,203 (38,012 / 17,191) | `false` | +39.9% (1.66×), IQR [0.596, 0.627] | 4.5e-7 |

Set `GPUPartitionedCellList = false` to restore the single mixed cell list.

#### Periodic and open-boundary fast-path stack

`GPUPartitionedCellList`, canonical `VelRho4` (`GPUPackVelRho`),
`GPUOriginShift`, `GPUSphericalRowClip` (on open-boundary and
`GPUPeriodicImages = true` runs at `GPUCellSubdivision >= 2`), and
`GPUNetDisplacementRebuild` compose on periodic and open-boundary 3D
simulations (`test/periodic_and_open_fast_paths.jl`). For
`GPUPeriodicImages = true`, `PeriodicImageWorkspace` partitions fluid and wall
image copies with compact multi-particle cell sorting, packs 3D `Float32`
velocity/density into canonical `VelRho4`, omits `PosCell` buffers when
`GPUOriginShift = true`, and clips rows with zero overflow (`δ = 0`).
Open-boundary partitioned runs keep constant full-domain launch counts with
`2 * blocks` disjoint `PairSignalPartials` slots so CUDA graphs survive
emission/retirement without invalidation, while filtering retired particles in
both fluid and wall gathers between rebuilds.

Paired warmed alternating 5-round end-to-end `RunSimulation` timings
(`NVIDIA RTX A1000 Laptop GPU`, `sm_86`, `Float32`, `GPUUseGraph = true`,
`GPUBoundaryForces = false`), comparing legacy unpartitioned `GPUDoublePosition`
(A) against the full fast-path stack (B: `GPUPartitionedCellList + GPUPackVelRho + GPUOriginShift + GPUSphericalRowClip + GPUNetDisplacementRebuild`):

| Case | Particles | Grid | Baseline A | Fast-path B | Speedup (B/A IQR) | Steps (A/B) | Rebuilds (A/B) | Max Δx |
| --- | ---: | :---: | ---: | ---: | ---: | :---: | :---: | ---: |
| 3D Periodic DBC (`GPUPeriodicImages=true`) | 47,040 | `R=1, Rx=4` | 0.585 s | 0.430 s | **1.36×** `[0.649, 0.771]` | 154/154 | 3/3 | 2.0e-5 |
| 3D Periodic DBC (`GPUPeriodicImages=true`) | 47,040 | `R=2, Rx=4` | 0.426 s | 0.316 s | **1.35×** `[0.735, 0.789]` | 154/154 | 3/3 | 8.8e-7 |
| 3D Periodic `UpdatedMDBC` (`GPUPeriodicImages=false`) | 45,240 | `R=1, Rx=4` | 3.575 s | 0.831 s | **4.30×** `[0.232, 0.233]` | 157/157 | 3/3 | 3.2e-6 |
| 3D `OpenChannel` DBC (with floor & side walls) | 41,444 | `R=1, Rx=4` | 1.360 s | 0.598 s | **2.27×** `[0.435, 0.443]` | 162/162 | 6/4 | 1.1e-4 |
| 3D `OpenChannel` DBC (with floor & side walls) | 41,444 | `R=2, Rx=4` | 1.050 s | 0.497 s | **2.11×** `[0.462, 0.477]` | 162/162 | 6/4 | 1.1e-4 |

### Packed `VelRho4` (128-bit loads) and spherical row-range clipping (`SphClip`)

Two additional GPU memory and neighbor-search optimizations compose directly with
partitioned cell lists:

- **Canonical 128-bit `VelRho{3, Float32}` (`GPUPackVelRho = true`, default):** In
  3D `Float32` uniform-grid nonperiodic runs (outside `DualSPHysicsSymplectic`
  and variable resolution), `GPUParticles` stores accepted `(vx, vy, vz, ρ)`
  canonically in a 16-byte `VelRho{3, Float32}` device vector accessed via
  aligned `v4.b32` (`LDG.E.128` / `STG.E.128`), mirroring `PosCell{3, Float32}`,
  with zero-allocation `VelRhoVelView` / `VelRhoRhoView` component views exposed
  through `.Velocity` and `.Density`. With `GPUCompactBuffers = true`,
  predictor state reuses `scratch.VelRho` (always disjoint from accepted
  `gpu.VelRho`, so `GPUFusePredictor` adds `0` extra `VelRho` bytes and
  separate `ρₙ⁺` is omitted: `-4` bytes/particle relative to
  `GPUPackVelRho = false` and `-36` bytes/particle relative to shadow-buffer
  packing on fused 3D DBC). Elementwise predictor, corrector, rebuild, and
  output-staging paths read/write `VelRho` directly without redundant per-field
  stores. Results are bit-exact (`max |Δx| = 0`).
- **Dynamic spherical row-range clipping (`GPUSphericalRowClip = true`, default
  when `GPUCellSubdivision >= 2`):** Uses each target particle's cell-relative
  offset and a live 8-byte (two-slot) device-side monotonic overflow bound `δ`
  (`CellListWorkspace.cell_overflow`, updated by integration and motion kernels
  and reset to `0` on rebuild) to skip out-of-sphere `(dy, dz)` rows and narrow
  each row's `[dx_lo, dx_hi]` x-subcell range without missing any neighbor
  within radius `H`. Setting `GPURebuildSkin = 0.04` (default `0.0`, standard
  `h` threshold) optionally triggers a rebuild once actual overflow reaches
  `0.04H`, keeping `δ` small across long high-speed large-`N` runs.

Paired alternating end-to-end `RunSimulation` timings (`NVIDIA RTX A1000 Laptop GPU`,
`sm_86`, `Float32` physics / `Float64` positions, `GPUUseGraph = true`,
`GPUAsyncOutput = false`, matching step counts):

| Comparison / Workload | `GPUBoundaryForces` | Loop Time (`A → B`) | Speed-Up (`IQR`) | `max \|Δx\|` |
| --- | :---: | ---: | ---: | ---: |
| **Isolated `GPUPackVelRho`** (`R=1, Rx=4`, partitioned, canonical `VelRho4`) | | | | |
| `DamBreak3D_dp0.02` (17k, 97 steps) | `true` | `57.72 → 56.60 ms` | 1.02× (+1.9%), `[0.977, 0.987]` | `0.0` |
| `DamBreak3D_dp0.02` (17k, 97 steps) | `false` | `48.05 → 44.86 ms` | 1.07× (+6.6%), `[0.922, 0.942]` | `0.0` |
| `Duckling3D_MDBC_dp0.01` (55k, 157 steps) | `true` | `165.42 → 164.21 ms` | 1.01× (+0.7%), `[0.986, 0.994]` | `0.0` |
| `DamBreak3D_dp0.0085` (171k, 114 steps) | `true` | `644.90 → 599.79 ms` | 1.08× (+7.0%), `[0.930, 0.931]` | `0.0` |
| `DamBreak3D_dp0.0085` (171k, 114 steps) | `false` | `600.04 → 549.46 ms` | 1.09× (+8.4%), `[0.913, 0.914]` | `0.0` |
| **Isolated `GPUSphericalRowClip`** (`R=2, Rx=4`, partitioned + `VelRho4`) | | | | |
| `Duckling3D_MDBC_dp0.01` (55k, `skin=0.0`) | `false` | `187.54 → 176.84 ms` | 1.06× (+5.7%), `[0.933, 0.945]` | `0.0` |
| `DamBreak3D_dp0.0085` (171k, 0.04s, `skin=0.0`) | `false` | `1876.41 → 1826.11 ms` | 1.03× (+2.6%), `[0.973, 0.974]` | `0.0` |
| `DamBreak3D_dp0.0085` (171k, 0.04s, `skin=0.04`) | `false` | `1880.11 → 1807.01 ms` | 1.04× (+3.9%), `[0.961, 0.961]` | `1.1e-7` |
| **Combined Stack** (`R=1, Rx=4` unpartitioned → `R=2, Rx=4` + `SphClip(0.04H)` + Partitioned + `VelRho4`) | | | | |
| `DamBreak3D_dp0.02` (17k, 97 steps) | `false` | `58.51 → 46.47 ms` | 1.28× (+22.1%), `[0.765, 0.798]` | `5.1e-7` |
| `Duckling3D_MDBC_dp0.01` (55k, 235 steps) | `false` | `241.63 → 179.45 ms` | 1.35× (+25.7%), `[0.742, 0.743]` | `5.5e-6` |
| `DamBreak3D_dp0.0085` (171k, 114 steps) | `true` | `671.36 → 484.59 ms` | 1.39× (+27.8%), `[0.721, 0.722]` | `1.4e-7` |
| `DamBreak3D_dp0.0085` (171k, 114 steps) | `false` | `672.17 → 438.04 ms` | 1.53× (+34.8%), `[0.651, 0.652]` | `1.4e-7` |

*(Moving from `R = 1` to `R = 2` changes neighbor summation order and reference
density-diffusion pair orientation; keep `GPUCellSubdivision = 1` and
`GPUXCellSubdivision = 1` for strict CPU reference comparisons.)*

- **Evaluated and rejected gather scheduling variants (`sm_86`):** Two additional
  3D Fluid–Fluid gather ideas were prototyped and measured with warmed
  CUDA-graph alternating A/B comparisons on the RTX A1000 (`sm_86`, 1.50 MiB L2)
  and rejected:
  - **2D CTA block swizzling (`tw ∈ {4, 8, 16}, th ∈ {2, 4, 8}`):** Remapping
    `blockIdx().x` across `(x-tile, z-slice)` tiles to improve `z ± 1` L2 reuse
    was neutral to slightly negative (`0.988×–1.000×`, `-0.2%` to `-1.2%`)
    across `DamBreak3D_dp0.02` (`17k`), `Duckling3D_MDBC_dp0.01` (`55k`),
    `DamBreak3D_dp0.0085` (`171k`, `R=1` and `R=2`), and a `518k` 3D cube
    (`slice_blks = 110`, `0.994×–0.997×` across 9 cooled alternating rounds).
  - **Register-only warp-broadcast same-cell gather (`P ∈ {4, 8, 32}`, zero
    atomics, zero shared memory):** Grouping `P` consecutive particles across
    `(c_min, c_max)` regressed severely on 3D `R = 1` (`-19.9%` to `-37.6%` on
    171k) and `R = 2` (`-48.0%` to `-87.8%` on 55k and 171k), because `K = 1`
    gather already achieves natural L1/L2 reuse across 32 consecutive cell-sorted
    particles with per-particle `SphClip` and zero `c_min..c_max` candidate bloat.
- **Localized per-z-slab `cell_overflow` and hoisted `dz`-plane pruning (`GPUSphericalRowClip`):**
  For 3D grids with `GPUCellSubdivision >= 2`, `CellListWorkspace.cell_overflow`
  expands from 2 to `CELL_OVERFLOW_SLAB_LEN = 130` `UInt32`s (`slots 1:2` global
  accepted / fused-predictor max, `slots 3:66` per-z-slab accepted overflow,
  `slots 67:130` per-z-slab fused-predictor overflow; 2-slot fallback buffers
  remain supported cleanly via `load_slab_overflow`). `store_pos_cell_overflow!`
  populates the local z-slab slot across all particle-moving kernels, while
  nonperiodic `partitioned_fluid_interaction_kernel!` and
  `unified_partitioned_interaction_kernel!` replace the stateful `CellRows{3, R}`
  iterator with nested `for dz in -R:R ... for dy in -R:R` loops that hoist
  `_rel_finite(relᵢ)`, read `load_slab_overflow(cell_overflow, lzᵢ + dz, ...)`,
  and skip whole out-of-sphere `dz` planes in one branch via `sph_clip_dz_r2` /
  `sph_clip_row_xbounds` before touching `dy` rows or brick directories.
  - Replacing `CellRows{3, R}` with nested `(dz, dy)` loops also cuts
    `unified_partitioned_interaction_kernel!` register usage on `sm_86` from
    `59/62/64 → 56/56/56` regs (`SphClip = false`, unlocking 9 blocks/SM = 75%
    occupancy) and `62/64/64 → 61/63/62` regs (`SphClip = true`, `0` spills),
    with bit-exact (`0.00e+00`) particle-state parity across all tested cases.
  - On the RTX A1000 Laptop GPU (`sm_86`, 3D `Float32`, `R = 2, Rx = 4`, CUDA
    graphs, warmed alternating A/B):
    - **High-speed splash + calm bulk tank** (`N = 47,727`, 0.5% surface
      droplets drifted `0.35 H` in top z-slabs while 99.5% bulk stays at
      `0.005 H`, 7 cooled rounds): global 2-slot `SphClip` degrades to
      `1.5464 ms` (`0.916×` vs `NoClip` `1.4158 ms`), whereas localized 130-slot
      per-z-slab `SphClip` runs in **`1.3715 ms/launch`** (**`+12.7%` /
      `1.127×` vs global 2-slot**, **`+3.2%` / `1.032×` vs `NoClip`**, **7/7
      wins**, `max |Δa| = 0.0`, `max |Δρ̇| = 0.0`).
    - **End-to-end 3D benchmarks vs `b3f61817` baseline** (5 cooled rounds,
      `GPUFusePredictor = GPUFuseCorrector = true`): `NoClip` improves
      **+2.4%** on `DamBreak3D_dp0.02` (`17k`, `3.0487 → 2.9785 s`), **+9.7%**
      on `Duckling3D_MDBC_dp0.01` (`55k`, `2.1101 → 1.9228 s`), and **+2.1%**
      on `DamBreak3D_dp0.0085` (`171k`, `14.4774 → 14.1780 s`); `SphClip`
      improves **+0.5% to +0.8%** on these moderate-drift cases while protecting
      against violent splash degradation.

### Sparse 2-level brick grid (`GPUSparseGrid = true`)

In 3D domains where most of the bounding box is empty air (wave flumes, ship hulls, free-surface splash, or fine `GPUCellSubdivision = 2, GPUXCellSubdivision = 4` grids), a dense bounding-box cell list allocates `CellStart`/`Counts` for millions of empty air cells and can exhaust VRAM or hit `GPUMaxCells`.

Setting `GPUSparseGrid = true` activates a **Sparse 2-Level Brick Grid** for 3D uniform-grid nonperiodic simulations (`GPUCellGrid.SparseBrickWorkspace`):

- **Level 1 (coarse brick directory):** groups fine `(H/Rx, H/R, H/R)` subcells into power-of-two `4H × 2H × 2H` bricks (`Bx = nextpow(2, 4*Rx)`, `By = Bz = nextpow(2, 2*R)`, e.g. `16 × 4 × 4 = 256` subcells at `R = 2, Rx = 4` — `256×` smaller than the dense fine grid so it fits in GPU L1/L2 cache). Each directory entry packs the Morton-ordered brick ID (`bits 0..29`) together with per-brick `BRICK_FLUID_BIT` (`bit 30`) and `BRICK_WALL_BIT` (`bit 31` sign bit), allowing interior fluid threads to skip pure-fluid `WallCellStart` lookups in a single register test and wall/mDBC threads to skip pure-wall bricks without touching Level 2.
- **Level 2 (compact Morton-ordered active brick pool):** allocates `CellStart`, `Counts`, and active brick coordinates only for occupied bricks, sorted on the GPU along a 3D Morton (Z-order) curve via a deterministic 8-bit LSB radix sort (`morton_radix_sort!`). Within each brick, x-subcells remain strictly contiguous and `Bx >= 4*Rx` keeps at least half of all subcells strictly interior with zero x-brick splits; when a row does cross a brick boundary, a fused center-first single-`while` loop transitions directly from the center brick to the side brick without per-piece warp barriers.
- **Full solver integration:** works with partitioned and unpartitioned cell lists, `GPUSphericalRowClip`, `GPUNetDisplacementRebuild`, `GPUOriginShift`, `GPUDoublePosition` (`PosCell`), `GPUPackVelRho`, `GPUFusePredictor`, `SimpleMDBC` (including `GhostQueryCache`), `UpdatedMDBC`/`DBCPlus`, 3D floating bodies, `GPUFixedGrid`, `ExportGridCells`, and CUDA graphs.

Paired warmed alternating timings and alias-aware live GPU buffer accounting (`gpu + support + cells`, excluding output staging, reductions and CUDA allocator pool) on an `NVIDIA RTX A1000 Laptop GPU` (`sm_86`, `Float32` + `GPUOriginShift = true`, CUDA graphs, 3 rounds; `benchmark/sparse_brick_grid.jl`):

| Case (`Float32`, `N`) | Variant | Med Time (s) | Cell VRAM (MiB) | Total VRAM (MiB) | Active Cells | Active Bricks | `max \|Δx\|` vs Dense `R=2` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `DamBreak3D_dp0.02` (`17,446`, compact) | Dense `R=1, Rx=4` | `0.2921` | `0.35` | `1.81` | `11,817` | `—` | `—` |
| | Dense `R=2, Rx=4 + SphClip` | `0.2791` | `0.84` | `2.30` | `43,632` | `—` | `0` |
| | Sparse `R=2, Rx=4 + SphClip` | `0.3348` | `0.62` | `2.08` | `24,577` | `96` | `8.45e-7` |
| `Duckling3D_MDBC_dp0.01` (`54,817`, mDBC) | Dense `R=1, Rx=4` | `0.4282` | `1.14` | `6.16` | `39,690` | `—` | `—` |
| | Dense `R=2, Rx=4 + SphClip` | `0.3893` | `2.83` | `7.85` | `150,255` | `—` | `0` |
| | Sparse `R=2, Rx=4 + SphClip` | `0.5375` | `2.42` | `7.44` | `118,529` | `463` | `2.37e-5` |
| `DamBreak3D_dp0.0085` (`171,496`, compact) | Dense `R=1, Rx=4` | `2.2863` | `3.27` | `17.66` | `105,768` | `—` | `—` |
| | Dense `R=2, Rx=4 + SphClip` | `1.9178` | `8.01` | `22.40` | `414,936` | `—` | `0` |
| | Sparse `R=2, Rx=4 + SphClip` | `2.4533` | `4.26` | `18.66` | `165,889` | `648` | `5.39e-7` |
| `SparseFlume3D_splash` (`94,582`, `4×1×2.4 m`) | Dense `R=1, Rx=4` | `0.3303` | `2.60` | `10.54` | `110,352` | `—` | `—` |
| | Dense `R=2, Rx=4 + SphClip` | `0.2620` | `7.35` | `15.28` | `420,090` | `—` | `0` |
| | Sparse `R=2, Rx=4 + SphClip` | `0.3767` | `2.06` | `10.00` | `70,145` | `274` | `2.67e-7` |
| `LargeSparseFlume3D_splash` (`233,054`, `8×2×5 m`) | Dense `R=1, Rx=4` | `0.4866` | `13.81` | `33.37` | `755,832` | `—` | `—` |
| | Dense `R=2, Rx=4 + SphClip` | `0.4100` | `47.38` | `66.94` | `2,946,845` | `—` | `0` |
| | Sparse `R=2, Rx=4 + SphClip` | `0.5487` | **`3.75`** (`12.6×` less) | **`23.30`** (`-65%`) | **`86,785`** (`34×` less) | `339` | `3.37e-7` |

**When to enable `GPUSparseGrid = true`:** keep the default dense grid (`GPUSparseGrid = false`) on 2D domains and compact 3D boxes where dense `R = 2, Rx = 4 + GPUSphericalRowClip` fits comfortably in VRAM (`1.10×–1.26×` faster than `R = 1, Rx = 4`). Enable `GPUSparseGrid = true` on sparse 3D domains, tall/long flumes, and splash-prone runs where dense `R = 2` wastes tens to hundreds of MiB on empty air or triggers `GPUMaxCells` (tested in `test/sparse_brick_grid.jl` on a `112.5M`-cell splash domain that fails dense `GPUMaxCells = 50_000_000` while sparse allocates `< 25 MiB` with `<= 10` bricks).

### Origin-shifted `Float32` positions (`GPUOriginShift = true`)

For large `Float32` domains offset far from `(0, 0, 0)` whose local span fits in 24 mantissa bits, `GPUOriginShift = true` (with `GPUDoublePosition = false`) keeps host `Position` and `GhostPoints` in `Float64`, subtracts the `Float64` domain midpoint on upload into `Float32` device arrays (avoiding `Float64` position storage and `PosCell` conversions), and adds the midpoint back in `Float64` on download, VTKHDF output, grid-cell export, and floating-body state. Paired warmed alternating A/B vs `GPUDoublePosition = true` (`NVIDIA RTX A1000 Laptop GPU`, `sm_86`, 5 rounds, matching step/rebuild counts):

| Case (`Float32`) | Grid (`R, Rx`) | `N` | Loop Time (`DoublePos → OriginShift`) | Speed-Up | Live GPU VRAM (`gpu+sup+cl`) | `max \|Δx\|` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| `DamBreak3D_dp0.0085` (0.02 s, 227 steps) | `1, 4` | 171,496 | `1.1565 → 1.0856 s` | **1.065×** | `26.5 → 17.4 MiB` (`-55.9 B/p`) | `1.62e-6` |
| `DamBreak3D_dp0.0085` (0.02 s, 227 steps) | `2, 2` | 171,496 | `1.0431 → 0.9565 s` | **1.091×** | `28.1 → 18.8 MiB` (`-56.8 B/p`) | `1.62e-6` |
| `Duckling3D_MDBC_dp0.01` (0.03 s, 235 steps) | `1, 4` | 54,817 | `0.2418 → 0.2157 s` | **1.121×** | `9.0 → 6.6 MiB` (`-45.6 B/p`) | `1.25e-5` |
| `Duckling3D_MDBC_dp0.005` (0.008 s, 126 steps) | `1, 4` | 365,656 | `0.6778 → 0.5865 s` | **1.156×** | `56.9 → 41.8 MiB` (`-43.2 B/p`) | `7.90e-7` |

### Opt-in 16-byte `Pos4` positions (`GPUPackPosition`), native rigid-body fast paths, and desktop GPU profiling

- **16-byte aligned `Pos4{3, Float32}` (`GPUPackPosition = true`, opt-in):** Packs 3D `Float32` device positions (`(x, y, z, 0)`) with a zero-allocation `Pos4PosView` so neighbor gathers, cell-list reorders, bounding-box reductions, and integration kernels emit single 128-bit `LDG.E.128` / `STG.E.128` instructions (`partitioned_fluid_interaction_kernel!`: `LDG.E.128` `3 → 6`, `LDG.E.32` `21 → 12`, `56 → 55` registers, `0` spills) with bit-exact (`0.0`) particle-state parity. On the `NVIDIA RTX A1000 Laptop GPU` (`sm_86`, 1.5 MiB L2, 5-round paired warmed alternating A/B), `GPUPackPosition = true` gains **+1.0%** on `DamBreak3D_dp0.0085` (`R = 1, Rx = 4`, `1.0973 → 1.0866 s`, IQR `[0.9904, 0.9907]`) and **+0.6%** on `DamBreak3D_dp0.02` (`R = 1, Rx = 4`, `1.9207 → 1.9120 s`), while the `+33%` position cache footprint loses **-0.7%** to **-1.9%** at `R = 2, Rx = 4 + SphClip` and on `Duckling3D_MDBC_dp0.01`. It therefore defaults to `false` on `sm_86` and is ready to benchmark on large-L2 desktop GPUs (such as RTX 5080 / `sm_120`).
- **Native rigid-body (`SimRigidBodyDynamics`) fast-path stack:** Fluid-coupled 2D and 3D native rigid-body simulations now run `GPUPartitionedCellList`, `GPUOriginShift`, `GPUNetDisplacementRebuild`, `GPUSphericalRowClip` (at `R >= 2`), and canonical `VelRho4` (`GPUPackVelRho`). Partitioned wall targets skip solid–solid pairs in SPH interactions while rigid contact broad-phase (`rigid_candidates_kernel!`, `rigid_partners_kernel!`) scans only `WallCellStart` (skipping all fluid particles), and solid-only (`n_fluid == 0`) rigid-body runs automatically skip the empty fluid partition. On a 3D coupled fluid + hinged body + contacts case (`N = 18,837`, 623 steps, 5-round paired A/B on RTX A1000), the fast-path stack delivers **1.169×** (`R = 1, Rx = 4`, `0.6780 → 0.5798 s`, IQR `[0.8453, 0.8770]`) and **1.103×** (`R = 2, Rx = 4 + SphClip`, `0.6429 → 0.5830 s`, IQR `[0.8993, 0.9219]`).
- **Desktop GPU (`sm_120` / RTX 5080) heuristic sweep and Nsight Compute (`ncu`) driver:** Run [`benchmark/profile_target_gpu.jl`](benchmark/profile_target_gpu.jl) on your production GPU to re-evaluate target-dependent heuristics (`GPUPackPosition`, `R = 2 + SphClip`, `GPUSparseGrid`, `GPULanesPerParticle`, `GPUInteractionThreads`, `GPUShortRowBitWalk`, `GPUCacheInteractionFields`) or capture a warmed, steady-state Nsight Compute report:

```bash
# Paired alternating A/B heuristic sweep
julia --project=gpu_version gpu_version/benchmark/profile_target_gpu.jl --sweep --rounds 5

# Warmed steady-state Nsight Compute capture (excludes JIT compilation)
ncu --profile-from-start off --set full --target-processes all -o target_gpu_profile \
    julia --project=gpu_version gpu_version/benchmark/profile_target_gpu.jl --ncu-profile --case dambreak3d
```

### Newton's 3rd Law half-stencil interactions (`GPUSymmetricInteractions`, opt-in)

`GPUSymmetricInteractions = true` enables Newton's-3rd-law half-stencil warp-subgroup interaction kernels for dense uniform-grid 2D/3D `Float32` radial runs (`WendlandC2`, `ZeroDensityDiffusion` / `LinearDensityDiffusion` / `ZeroGravityLinearDensityDiffusion`, `ZeroViscosity` / `ArtificialViscosity` / `Laminar`, `NoMDBC` or `SimpleMDBC`, `NoShifting`, `NoKernelOutput`, any dense `GPUCellSubdivision >= 1` with `!GPUSparseGrid`, `position_type === Float32`, nonperiodic, no auxiliary force/body systems). Each 32-thread warp processes `P = 4` consecutive cell-sorted particles across `K = 8` neighbor lanes (`128` threads/block), visits each pair `(i, j)` with `j > i` once over the upper half-stencil (`R + 1` rows in 2D, `((2R + 1)² + 1) ÷ 2` rows in 3D: `5` at `R = 1`, `13` at `R = 2`), reduces equal-and-opposite updates for `j` across the 4 subgroup lanes via full-warp shuffles (`0xffffffff`), and scatters once per subgroup with relaxed fire-and-forget PTX global reductions (`red.relaxed.gpu.global.add.f32`):

- **3D Partitioned split dispatch & `WallRowMask`:** In 3D (`GPUPartitionedCellList = true`), `launch_symmetric_interactions!` dispatches a lean pure Fluid–Fluid kernel (`symmetric_partitioned_ff_kernel!`, zero `ParticleType` loads, zero wall arguments) on stream 1 concurrently with a `WallRowMask`-gated Fluid–Wall kernel (`symmetric_partitioned_fw_kernel!`, skipping ~70–75% of bulk fluid warps in one bitmask check) and, only when `GPUBoundaryForces = true`, a Wall–Wall half-stencil kernel (`symmetric_partitioned_wall_wall_kernel!`) on stream 2 (all captured into the CUDA step graph with disjoint `PairSignalPartials` slots). Subgroups straddling a `y`/`z` row boundary cluster-split on `c - c_min <= 2*Rx` so warps never bridge empty cell gaps. In 2D, `GPUSymmetricInteractions` retains single-kernel unpartitioned dispatch (`symmetric_interaction_kernel!`) to avoid multi-stream launch overhead on small 2D runs.
- **Unified 16-byte `AccRate{3, Float32}` accumulation buffer:** In 3D `Float32`, `sup.N3LAcc` stores `(ax, ay, az, dρdt)` in a single 16-byte aligned `AccRate{3, Float32}` element so every `j` scatter hits one aligned cache sector (instead of two separate arrays), and `half_step_kernel!` / `final_step_kernel!` consume and zero it in one `LDG.E.128` + `STG.E.128` pair while preserving exact `Acceleration` output.
- **Empirical `(P, K)` & spatial-tiling study (`sm_86`, 1.50 MiB L2):** Sweeping `P ∈ {1, 2, 4, 8, 16, 32}` (`K = 32 ÷ P`) established `P = 4, K = 8` as the global optimum across 3D `R = 1` and `R = 2` (`P = 1, 2` suffer higher `red.relaxed` contention; `P = 8, 16, 32` suffer more loop iterations and cell-span bloat). On `DamBreak3D_dp0.0085` (171k, `5.65 MiB` working set > `1.50 MiB` L2), a `4×4` `(y, z)`-tiled cell ordering regressed `1.013×–1.118×` due to extra row-filter iterations, and `red.relaxed` scatter itself accounted for only ~10–12% of FF kernel time; the remaining gap vs `Gather R=2 + SphClip` on 1.5 MiB L2 comes from Gather's 32-particle-per-warp `K = 1` L2 read reuse, `SphClip`, and `GPUFusePredictor` (which N3L cannot fuse). On high-L2 desktop GPUs (e.g. RTX 5080 / 64 MiB L2), 171k–1M particle working sets fit inside L2.

Because atomic scatter order varies, `Float32` rounding is non-deterministic at machine epsilon; unsupported modes fall back cleanly to `interaction_kernel!`.

Paired warmed alternating 5-round A/B measurements on `NVIDIA RTX A1000 Laptop GPU` (`sm_86`, 1.50 MiB L2, `Rx = 4`, CUDA graphs, matching step/rebuild counts):

| Case (`Float32`, `GPUOriginShift = true`, `GPURadialInteractions = true`) | `GPUBoundaryForces` | Integrator | `N` | Gather `R=1` | Gather `R=2+Sph` | N3L v2 `R=1` (vs G `R=1` / `R=2+Sph`) | N3L v2 `R=2` (vs G `R=1` / `R=2+Sph`) |
| --- | :---: | --- | ---: | ---: | ---: | ---: | ---: |
| `StillWedgeMDBC` (2.0 s, 4,251 steps) | `true` | Symplectic | 3,027 | `245.08 ms` | `248.09 ms` | **`196.97 ms`** (**+24.2%** / **+26.0%**) | `201.52 ms` (+20.5% / +23.1%) |
| `StillWedgeMDBC` (2.0 s, 4,251 steps) | `false` | Symplectic | 3,027 | **`192.96 ms`** | `226.99 ms` | `203.45 ms` (-5.0% / **+12.0%**) | `209.38 ms` (-7.8% / +9.6%) |
| `StillWedgeMDBC` (2.0 s, 4,251 steps) | `false` | SingleNeighbor | 3,027 | **`148.66 ms`** | `163.62 ms` | `151.85 ms` (-1.8% / **+8.1%**) | `152.57 ms` (-2.6% / +7.2%) |
| `DamBreak3D_dp0.02` (0.15 s, 731 steps) | `false` | Symplectic | 17,446 | `279.90 ms` | `277.95 ms` | **`248.35 ms`** (**+12.7%** / **+11.4%**) | `259.08 ms` (+8.5% / +6.7%) |
| `DamBreak3D_dp0.02` (0.15 s, 731 steps) | `true` | Symplectic | 17,446 | `347.61 ms` | `355.58 ms` | **`302.10 ms`** (**+15.2%** / **+17.5%**) | `334.97 ms` (+3.8% / +6.2%) |
| `DamBreak3D_dp0.02` (0.15 s, 731 steps) | `false` | SingleNeighbor | 17,446 | `157.44 ms` | `155.27 ms` | **`147.56 ms`** (**+6.7%** / **+5.4%**) | `152.79 ms` (+2.6% / +1.2%) |
| `DamBreak3D_dp0.02` (0.15 s, 731 steps) | `true` | SingleNeighbor | 17,446 | `192.08 ms` | `199.12 ms` | **`173.89 ms`** (**+10.5%** / **+15.0%**) | `192.18 ms` (+0.1% / +3.9%) |
| `DamBreak3D_dp0.0085` (0.02 s, >1.5 MiB L2) | `false` | Symplectic | 171,496 | `911.17 ms` | **`733.83 ms`** | `1002.43 ms` (-9.1% / -26.8%) | `950.09 ms` (-4.1% / -22.8%) |
| `DamBreak3D_dp0.0085` (0.02 s, >1.5 MiB L2) | `true` | Symplectic | 171,496 | `982.48 ms` | **`810.27 ms`** | `1089.90 ms` (-9.8% / -25.7%) | `1069.13 ms` (-8.0% / -24.2%) |

`GPUSymmetricInteractions` defaults to `false` in `SimulationMetaData` (and can be enabled in [example/StillWedgeMDBC.jl](example/StillWedgeMDBC.jl) via `run_still_wedge(symmetric_interactions = true)`). Focused tests live in [test/symmetric_interactions.jl](test/symmetric_interactions.jl).

### Fast 7th-root Taylor polynomial density diffusion (`TaylorFourtakasDensityDiffusion` & `TaylorComplexDensityDiffusion`)

`FourtakasDensityDiffusion` evaluates `pow_fast(1 + u, 1/γ)` (`exp2(log2(1 + u)/7)`) on every accepted fluid–fluid pair (two SFU transcendentals + domain guards per neighbor), and `ComplexDensityDiffusion` runs `Estimate7thRoot` (bit-hack + 2 Newton iterations with 2 divisions per pair). Across one smoothing length `H`, `u = (ρ₀ * g * Cb⁻¹) * x[end]` is typically `1e-4` to `1e-2`.

Two opt-in density-diffusion models replace that per-pair 7th root with a guarded degree-3 Horner Taylor polynomial around `u = 0`:

```julia
# (1 + u)^(1/7) - 1 ≈ u * (1/7 + u * (-3/49 + u * (13/343)))
# 4th-order remainder ≈ -(65/2401) * u^4 (< 3e-10 for |u| <= 0.01; ~1.7e-7 at |u| = 0.05)
```

- `TaylorFourtakasDensityDiffusion(; full = false)`: mirrors `FourtakasDensityDiffusion` (DDT2 inner when `full = false`, DDT3 full when `full = true`), using 3 FMAs / 0 SFUs / 0 divisions and avoiding `root - 1` cancellation for `γ == 7` and `|u| <= 0.05`, falling back to `pow` / `pow_fast` outside that range or for `γ != 7`.
- `TaylorComplexDensityDiffusion()`: mirrors `ComplexDensityDiffusion` (available in both `SPHExample` and `SPHExampleGPU`), falling back to `Estimate7thRoot` for `|u| > 0.05`.

Paired warmed alternating 5-round A/B timings (`NVIDIA RTX A1000 Laptop GPU`, `sm_86`, `Float32`, `GPUOriginShift = true`, `GPUBoundaryForces = false`, `Rx = 4`, CUDA graphs, matching step and rebuild counts):

| Case (`N`) | Grid | Comparison (`A → B`) | Loop Time (`A → B`) | Speed-Up (`B/A` IQR, wins) | `max \|Δx\|` | `max \|Δρ\|` |
| --- | :---: | --- | ---: | ---: | ---: | ---: |
| `DamBreak3D_dp0.02` (`17,446`, 0.15 s, 735 steps) | `R=2+Sph` | `Fourtakas(inner) → TaylorFourtakas(inner)` | `418.02 → 313.67 ms` | **1.326× (+32.6%)**, `[0.734, 0.755]`, 5/5 | `5.0e-6` | `9.9e-3` |
| `DamBreak3D_dp0.02` (`17,446`, 0.15 s, 731 steps) | `R=2+Sph` | `Fourtakas(full) → TaylorFourtakas(full)` | `416.03 → 316.11 ms` | **1.316× (+31.6%)**, `[0.759, 0.764]`, 5/5 | `2.6e-6` | `1.0e-3` |
| `DamBreak3D_dp0.02` (`17,446`, 0.15 s, 731 steps) | `R=2+Sph` | `Complex → TaylorComplex` | `360.41 → 335.66 ms` | **1.070× (+7.0%)**, `[0.928, 0.939]`, 5/5 | `2.0e-6` | `1.4e-3` |
| `Duckling3D_MDBC_dp0.01` (`54,817`, 0.06 s, 470 steps) | `R=2+Sph` | `Fourtakas(inner) → TaylorFourtakas(inner)` | `373.69 → 321.09 ms` | **1.160× (+16.0%)**, `[0.856, 0.868]`, 5/5 | `4.1e-5` | `2.1e-1` |
| `Duckling3D_MDBC_dp0.01` (`54,817`, 0.06 s, 470 steps) | `R=2+Sph` | `Fourtakas(full) → TaylorFourtakas(full)` | `373.42 → 319.52 ms` | **1.168× (+16.8%)**, `[0.856, 0.857]`, 5/5 | `4.8e-5` | `1.0e-1` |
| `Duckling3D_MDBC_dp0.01` (`54,817`, 0.06 s, 470 steps) | `R=2+Sph` | `Complex → TaylorComplex` | `339.70 → 336.48 ms` | **1.014× (+1.4%)**, `[0.976, 0.998]`, 5/5 | `3.3e-5` | `1.7e-1` |
| `DamBreak3D_dp0.0085` (`171,496`, 0.02 s, 227 steps) | `R=1` | `Fourtakas(inner) → TaylorFourtakas(inner)` | `1562.03 → 1076.60 ms` | **1.452× (+45.2%)**, `[0.689, 0.689]`, 5/5 | `3.7e-7` | `1.1e-3` |
| `DamBreak3D_dp0.0085` (`171,496`, 0.02 s, 227 steps) | `R=1` | `Complex → TaylorComplex` | `1288.36 → 1148.75 ms` | **1.122× (+12.2%)**, `[0.890, 0.892]`, 5/5 | `2.4e-7` | `9.2e-4` |
| `DamBreak3D_dp0.0085` (`171,496`, 0.02 s, 227 steps) | `R=2+Sph` | `Fourtakas(inner) → TaylorFourtakas(inner)` | `1166.86 → 852.86 ms` | **1.368× (+36.8%)**, `[0.730, 0.731]`, 5/5 | `4.2e-7` | `1.1e-3` |
| `DamBreak3D_dp0.0085` (`171,496`, 0.02 s, 227 steps) | `R=2+Sph` | `Fourtakas(full) → TaylorFourtakas(full)` | `1168.92 → 854.38 ms` | **1.367× (+36.7%)**, `[0.731, 0.732]`, 5/5 | `3.0e-7` | `7.3e-4` |
| `DamBreak3D_dp0.0085` (`171,496`, 0.02 s, 227 steps) | `R=2+Sph` | `Complex → TaylorComplex` | `976.81 → 935.04 ms` | **1.044× (+4.4%)**, `[0.957, 0.958]`, 5/5 | `3.0e-7` | `6.7e-4` |

Focused tests live in [test/taylor_density_diffusion.jl](test/taylor_density_diffusion.jl).

### Fused corrector integration via `max ‖a‖²` (`GPUFuseCorrector`, opt-in)

`GPUFuseCorrector = true` combines the corrector interaction gather (`interaction_kernel!`, `partitioned_fluid/wall_interaction_kernel!`, and `unified_partitioned_interaction_kernel!`) with final particle integration (`Position`, `Velocity`, `Density`, `Acceleration`, `PosCells`, `cell_overflow`, inline `SimDamping` velocity damping, and optional next-state caches) for nonperiodic uniform-grid runs with `GPUInteractionFastMath = true`, `!GPULegacyTimestep`, `!GPUSymmetricInteractions`, `NoShifting`, no prescribed wall motion/external forces/open boundaries, and `NoMDBC`, `SimpleMDBC`, or `ClonedPressureBoundary` (`UpdatedMDBC`, `DBCPlus`, etc.)—including ordinary floating rigid bodies (`FloatingDetails`, excluding `SimRigidBodyDynamics`)—in both `SymplecticTimeStepping` and `SingleNeighborTimeStepping`. For stationary `ClonedPressureBoundary`—and for `Moving` `SalihBC` walls in symplectic/single-neighbor runs—with `GPUBoundaryForces = false` (`skip_wall_targets = true`), a compact `copy_cloned_wall_corrector_kernel!` copies the half-step cloned wall densities to the accepted state (preserving negative wall pressure), zeroes unused trailing partial slots, and (when `HasMoving` is true) reduces `Moving`-wall velocity/displacement/overflow stats via `store_corrector_block_stats!` without running `partitioned_wall_interaction_kernel!`. When floating bodies coexist with `ClonedPressureBoundary` and `GPUBoundaryForces = false`, `partitioned_wall_interaction_kernel!` skips `Fixed` wall neighbor loops (`skip_cloned_fixed`), evaluates floating-body interactions, and fuses fluid/wall/floating final integration (including floating velocity and displacement norms in the squared-norm reduction) while preserving `Acceleration` for `launch_floating_forces!`. Instead of reducing `min_i sqrt(h / ‖aᵢ‖)` (which produces `Inf` for zero acceleration and is unsafe under `fastmath`), each interaction block reduces squared norms `max(‖v‖², ‖a‖², ‖xₙ⁺ - x‖², pair_rate)` in one block reduction alongside `cell_overflow`, eliminating `final_step_kernel!` and per-particle `sqrt`/division. A 1-block strict-math `finish_kernel!` recovers `dt1 = max_a2 > 0 ? sqrt(h / sqrt(max_a2)) : Inf`, commits the step, and selects the next timestep. Results remain deterministic; corrector integration inherits interaction fast math.

- **Floating `UpdatedMDBC` + `Laminar` radial/reference fusion + host graph-launch cleanup:**
  - `Laminar` viscosity now reuses `radial_factor * d²` instead of recomputing `dot(x, ∇W)` in both `GPURadialInteractions = true` and reference `GPUInteractionFastMath = true` (`force_fusion = true` for `WendlandC2` and `CubicSpline`), delivering **1.036× (+3.6%)** on reference and **1.038× (+3.8%)** on radial 3D `Laminar + LinearDensityDiffusion` gathers (`N = 41,896`, `R = 1, Rx = 4`, 5 paired alternating rounds on RTX A1000 `sm_86`: `1.755 → 1.695 / 1.691 ms`).
  - Profiling cold vs. warm SPHERIC Test 14 runs confirmed that `~99.9%` of the `920 MiB` / `7.09 s` reported under `03 Launch Steps` was one-time cold-start GPU JIT compilation inside `prepare_step_graph!` (plus background async HDF5 writer allocations captured by process-global `Base.gc_bytes()`). Warm cached graph replay (`_launch_cached_graph!`) allocates `0 B`; eliminating `T[v]` staging in `GPUStepState.set_slot!` (`set_output_time!`: `288 → 32 B`) and adding a concrete `_simulation_loop_cached!` fast path in `SimulationLoop` cut non-subtimer `00 SimulationLoop` allocations over 250 outputs by **-74%** (`616 → 162 KiB`, `2.46 → 0.65 KiB/interval`, warm 250-output run `90.2 → 81.0 ms`).
  - Paired 3-round alternating A/B on 3D SPHERIC Test 14 `float1_down` (`dx = 0.04`, `N = 119,212` = 71,768 Fluid + 47,168 Fixed + 276 Floating, `UpdatedMDBC + Laminar + SingleNeighbor + DampingCylinder`, `t = 0.15 s`, 253 steps, 30 outputs @ 200 Hz, `GPUDoublePosition = true`, RTX A1000 `sm_86`): `bf=true, fc=false, R=1` **`3.1965 s`** → `bf=true, fc=true, R=1` **`3.1650 s`** (**1.010×**, `Δheave = -0.0005 mm`) → `bf=false, fc=false, R=1` **`2.6867 s`** (**1.190×**, `Δheave = 0.0000 mm`) → `bf=false, fc=true, R=1` **`2.6632 s`** (**1.200×**, `Δheave = -0.0005 mm`) → `bf=false, fc=true, R=2 + SphClip` **`1.8456 s`** (**1.732× / +73.2%**, `Δheave = -0.0004 mm`).

In addition, `GPUFusePredictor = true` (default) now also covers stationary nonperiodic `SimpleMDBC` symplectic runs (in addition to `NoMDBC`), fusing half-step prediction directly into the first interaction gather after `launch_mdbc!` while keeping predictor caches (`InvDensityₙ⁺`, `Pressureₙ⁺`, `PosCellsₙ⁺`) separate from gather inputs. On `NVIDIA RTX A1000 Laptop GPU` (`sm_86`, 4-round paired warmed alternating A/B with `GPUFuseCorrector = true`, `GPUBoundaryForces = false`), enabling `GPUFusePredictor` for `SimpleMDBC` speeds up `StillWedge2D_MDBC_dp0.02` (`0.4 s`, 851 steps) by **+4.10%** (`0.0453 → 0.0435 s`, `B/A = 0.9815`) and `Duckling3D_MDBC_dp0.01` (`0.08 s`, 627 steps, `R = 1, Rx = 4`) by **+2.35%** (`0.4017 → 0.3924 s`, `B/A = 0.9790`, IQR `[0.9755, 0.9793]`). Stationary 3D `UpdatedMDBC` (`N = 25,504`, `0.08 s`, 334 steps, `R = 1, Rx = 4`) gains **+0.84%** with `GPUBoundaryForces = false` (`0.4259 → 0.4223 s`, `B/A = 0.9915`, IQR `[0.9888, 0.9932]`, `dpos = 1.18e-6`, `drho = 1.77e-3`).

Paired warmed alternating A/B measurements on `NVIDIA RTX A1000 Laptop GPU` (`sm_86`, 1.50 MiB L2, `R = 1, Rx = 4`, CUDA graphs, matching step/rebuild counts):

| Case (`Float32`, `GPUOriginShift = true`) | Integrator | `N` | Comparison (`A → GPUFuseCorrector`) | Paired Ratio (Speed-Up) | Wins |
| --- | --- | ---: | ---: | ---: | :---: |
| `StillWedgeMDBC` (4.0 s, solver-only, vs unfused gather) | Symplectic | 3,027 | `312.79 → 295.12 ms` | `0.9508` (**+4.92%**, `1.05×`) | 9/9 |
| `StillWedgeMDBC` (4.0 s, solver-only, vs `GPUSymmetricInteractions`) | Symplectic | 3,027 | `304.77 → 296.99 ms` | `0.9708` (**+2.92%**, `1.03×`) | 9/9 |
| `StillWedgeMDBC` (4.0 s, full 0.01 s VTKHDF + grid, vs `GPUSymmetricInteractions`) | Symplectic | 3,027 | `372.59 → 357.62 ms` | `0.9616` (**+3.84%**, `1.04×`) | 8/9 |
| `StillWedgeMDBC` (4.0 s, solver-only, vs unfused gather) | SingleNeighbor | 3,027 | `223.45 → 199.07 ms` | `0.8961` (**+10.39%**, `1.12×`) | 9/9 |
| `StillWedgeMDBC` (4.0 s, solver-only, vs `GPUSymmetricInteractions`) | SingleNeighbor | 3,027 | `213.40 → 202.77 ms` | `0.9503` (**+4.97%**, `1.05×`) | 9/9 |
| `DamBreak3D_dp0.02` (0.15 s, partitioned) | Symplectic | 17,446 | `404.03 → 408.07 ms` | `1.0027` (`-0.27%`) | 2/5 |
| `DamBreak3D_dp0.0085` (0.02 s, partitioned) | Symplectic | 171,496 | `1329.52 → 1252.52 ms` | `1.0007` (`-0.07%`) | 2/5 |

`GPUFuseCorrector` defaults to `false` in `SimulationMetaData` and is enabled by default in [example/StillWedgeMDBC.jl](example/StillWedgeMDBC.jl) (toggle via `run_still_wedge(fuse_corrector = false)`). Focused tests live in [test/corrector_fusion.jl](test/corrector_fusion.jl).

**Reduction & `finish_squared_kernel!` tuning (and rejected last-block fusion inside `GPUFuseCorrector`):**
- Fusing last-block `finish_kernel!` completion (`blocks_done` `atom.acq_rel.gpu` counter + exact IEEE `sqrt.rn`/`div.rn` + `ld.global.cg` coherent reads) directly into the corrector gather to cut Symplectic CUDA graphs from 3 → 2 launches/step was prototyped across three variants (full-block `block_reduce` + `threadfence`, `block_reduce_to_thread1`, and a 1-warp zero-extra-shmem `shfl_sync` tail) and **rejected** on `NVIDIA RTX A1000 Laptop GPU` (`sm_86`): even the lightest 1-warp variant pushed `unified_partitioned_interaction_kernel!` across the Ampere `48 → 58` register occupancy cliff (`48 → 64` regs/thread allocation granularity) and added 96-block atomic contention (`+1.26 µs/step`), outweighing the `~0.43 µs/step` CUDA-graph launch overhead of standalone 1-block `finish_kernel!`. Paired warmed alternating A/B on `StillWedgeMDBC` (`dx = 0.02`, `N = 3,027`, 4.0 s, 8,503 steps, `dpos = 0.0`, `drho = 0.0`) regressed `-2.66%` (`277.22 → 283.08 ms`, 1/9 wins) on Symplectic, `-4.22%` (`192.94 → 200.87 ms`, 0/9 wins) on SingleNeighbor, and `-0.99%` (`298.97 → 300.03 ms`, 2/9 wins) on `GPUBoundaryForces = true` (neutral `+0.08%` at `dx = 0.01`, `N = 12,000`).
- Instead, `GPUFuseCorrector` keeps the standalone strict-math 1-block finish kernel and applies the two wins discovered during profiling: (1) whole-warp `block_reduce_to_thread1` in `store_corrector_block_stats!` and `squared_step_reduction_kernel!` cuts corrector static shared memory from `4,224 B → 128 B` (eliminating generic `block_reduce`'s dead 4 KiB partial-warp buffer and `3 → 1` CTA barriers while holding `48` registers), and (2) a dedicated `finish_squared_kernel!` runs on a single 32-thread warp (`0 B` shared memory, `0` CTA barriers) for `≤ 256` partial blocks (and `block_reduce_to_thread1` above 256), bringing warmed `StillWedgeMDBC` (`dx = 0.02`, 4.0 s, solver-only, `GPUBoundaryForces = false`) to **`274.33 ms`** median (min `271.11 ms`) on Symplectic and **`187.15 ms`** median (min `185.92 ms`) on SingleNeighbor (`287.60 ms` with `GPUBoundaryForces = true`).

### Single-kernel Fluid/Wall specialized dispatch and 2D/3D `WallRowMask`

For partitioned grids (dense and 3D `GPUSparseGrid`, `(2R + 1)^(D - 1) <= 64`), `build_wall_row_mask_kernel!` builds a per-cell wall-row bitmask at rebuild (`UInt8` in 2D, `UInt16` for 3D `R = 1` / 9 rows, `UInt32` for 3D `R = 2` / 25 rows, `UInt64` for 3D `R = 3` / 49 rows) that is consumed by both `unified_partitioned_interaction_kernel!` (stationary `NoMDBC`/`SimpleMDBC` with `GPUBoundaryForces = false`) and `partitioned_fluid_interaction_kernel!` (`GPUBoundaryForces = true`, `UpdatedMDBC`, moving/floating walls, and shifting/kernel outputs). Both kernels split Fluid–Fluid (Pass 1) and Fluid–Wall (Pass 2), skipping Pass 2 completely whenever `WallRowMask[c] == 0` and walking only occupied wall rows via `trailing_zeros` + `wall_mask_row` (bit-exact `0.00e+00` state parity vs unmasked scans).

### Inner-loop radial diffusion/pair fusion, symmetric mDBC, `SphClip` central-row skip, sparse `WallRowMask`, and fused rebuild clears

Additional microarchitectural GPU optimizations across interactions, mDBC, `SphClip`, sparse brick grids, and cell-list rebuilds:

- **Inner-loop pair fusion & SFU elimination (`GPUKernels.jl`, `SPHDensityDiffusionModels.jl`, `SPHViscosityModels.jl`):** Under `GPUInteractionFastMath = true` (with radial kernels `WendlandC2` / `CubicSpline` and non-zero viscosity), `partitioned_fluid_fluid_pair`, `partitioned_general_pair`, and `interaction_kernel!` reuse scalar `radial_factor * xᵢⱼ²` across reference `LinearDensityDiffusion` / `ZeroGravityLinearDensityDiffusion`, `FourtakasDensityDiffusion` / `TaylorFourtakasDensityDiffusion`, and `ComplexDensityDiffusion` / `TaylorComplexDensityDiffusion` (preserving the exact reference pair-oriented operator while replacing `1 / (Cb * γ)` with precomputed `Cb⁻¹ * γ⁻¹` to eliminate a per-neighbor SFU `div.approx.ftz.f32`), hoist `v_dot_x = dot(vᵢⱼ, xᵢⱼ)` and `inverse_distance = 1 / (xᵢⱼ² + η²)` once across `pair_rate`, continuity, diffusion, and `ArtificialViscosity`, and defer `∇ᵢWᵢⱼ = radial_factor * xᵢⱼ` until final force accumulation (`partitioned_fluid_interaction_kernel!` drops to `56` regs, `0` spills on `sm_86`). Strict-math (`GPUInteractionFastMath = false`) and `DualSPHysicsSymplectic` paths remain bit-exact.
- **Symmetric lower-right `MDBCSymMatrix`, per-z-slab overflow, and concurrent dynamic ghosts (`GPUKernels.jl`, `UpdatedMDBC.jl`):** For radial kernels, `A[2:D+1, 2:D+1] = -Vⱼ · radial_factor · (xᵢⱼ xᵢⱼᵀ)` is symmetric; accumulating only the upper triangle (`6` unique entries in 3D instead of `9`) and dropping hoisted `xlo_box`/`xhi_box` + live `i` across `mdbc_rows_cached` cuts `updated_mdbc_kernel!` on `sm_86` from `61 → 58` regs (`SphClip = false`) and `70 → 64` regs (`SphClip = true`, breaking the 64-register occupancy cliff with `0` spills). `mdbc_rows_cached` now uses localized per-z-slab `load_slab_overflow` (plus `_warp_or_u32` lockstep on `LoadedBrickGrid`), and `hybrid_ghost_cache` overlaps `dynamic_owners` on `wall_dispatch.stream` (`s2`).
- **`SphClip` central-row `sqrt` skip & `UInt64` `R = 3` `WallRowMask` (`GPUCellGrid.jl`, `GPUSymmetricInteractions.jl`):** `sph_clip_row_xbounds` and `spherical_row_xbounds` skip `sqrt(H² - 0)` whenever `r_yz² == 0` (`9` of `25` rows at 3D `R = 2`), and `WallRowMask` extends to `UInt64` (up to `64` rows) for 3D `R = 3` across gather and N3L kernels.
- **`GPUSparseGrid` per-cell `WallRowMask` & hoisted x-brick checks (`GPUCellGrid.jl`, `GPUKernels.jl`):** Active sparse bricks now build and consume per-cell `WallRowMask` in Pass 2, and `brick_row_bricks` skips the side-brick directory load + piece-1 lookup whenever `[lx + dx_lo, lx + dx_hi] ⊆ [0, Bx - 1]`.
- **Fused rebuild clears (`GPUCellGrid.jl`):** `scan_block_kernel!` fuses `Counts` clearing (`Val(ClearInput)`), `CellStart[1] = 0`, and `MultiCellCount[1] = 0` into the level-1 prefix scan, and `gather_kernel!` clears `cell_overflow` inline, eliminating 4 separate `cudaMemsetAsync` launches per rebuild.

Paired warmed alternating 3-round A/B timings (`NVIDIA RTX A1000 Laptop GPU`, `sm_86`, `Float32`, `GPUOriginShift = true`, `Rx = 4`, CUDA graphs, matching step/rebuild/readback counts vs `bba9b1e5`):

| Case (`N`) | Grid / Mode | Baseline `bba9b1e5` | Optimized | Speed-Up (`B/A` ratios, 3/3 wins) |
| --- | --- | ---: | ---: | ---: |
| `DamBreak3D_dp0.0085` (`171,496`) | `R=1`, Linear, `bf=false` | `0.7722 s` | **`0.6785 s`** | **1.139× (+13.9%)**, `[0.8777, 0.8778, 0.8816]` |
| `DamBreak3D_dp0.0085` (`171,496`) | `R=2+SphClip`, Linear, `bf=false` | `0.6129 s` | **`0.5571 s`** | **1.100× (+10.0%)**, `[0.9057, 0.9091, 0.9107]` |
| `DamBreak3D_dp0.0085` (`171,496`) | `R=2+SphClip`, `TaylorFourtakas`, `bf=false` | `0.6426 s` | **`0.6090 s`** | **1.055× (+5.5%)**, `[0.9457, 0.9478, 0.9483]` |
| `DamBreak3D_dp0.0085` (`171,496`) | `GPUSparseGrid R=2+SphClip`, Linear | `0.7597 s` | **`0.6834 s`** | **1.112× (+11.2%)**, `[0.8943, 0.8996, 0.9046]` |
| `Duckling3D_MDBC_dp0.01` (`54,817`) | `SimpleMDBC R=2+SphClip`, `bf=false` | `0.2155 s` | **`0.2048 s`** | **1.052× (+5.2%)**, `[0.9457, 0.9504, 0.9769]` |
| `DamBreak3D_dp0.02` (`17,446`) | `R=3 + UInt64 WallRowMask + SphClip` | `0.1948 s` | **`0.1829 s`** | **1.037× (+3.7%)**, `[0.9323, 0.9647, 0.9804]` |
| `MovingSquare2D_dp0.02` (`128,775`, 29 rebuilds) | `R=1`, `LaminarSPS + Shifting` | `0.5631 s` | **`0.5556 s`** | **1.014× (+1.4%)**, `[0.9845, 0.9865, 0.9877]` |
| Isolated `updated_mdbc_kernel!` (`nghost = 7,692`) | Cached 3D `R=2`, `NoClip` / `SphClip` | `0.2196 / 0.2005 ms` | **`0.2121 / 0.1964 ms`** | **+3.5% / +2.1%** (`61→58` / `70→64` regs, `0` spills) |

On dense 3D benchmarks (`NVIDIA RTX A1000 Laptop GPU`, `sm_86`, 1.50 MiB L2, 4-round paired warmed alternating A/B, `dpos = 0.00e+00`, `drho = 0.00e+00`):
- `DamBreak3D_dp0.0085` (`nf = 128,310`, `nw = 43,186`): skips **71.0%** of fluid particles' wall passes (**85.9%** of row scans, avg `1.27/9`) at `R = 1, Rx = 4` (`UInt16`, **+0.92%** with `GPUBoundaryForces = true`, neutral `-0.12%` with `false`), and skips **75.5%** of wall passes (**90.0%** of row scans, avg `2.50/25`) at `R = 2, Rx = 4 + SphClip` (`UInt32`, **+1.63%** unified `bf = false`, **+0.43%** `bf = true`).
- `Duckling3D_MDBC_dp0.01` (`nf = 33,409`, `nw = 21,408`): skips **52.0%** of fluid wall passes (**72.4%** of row scans, avg `2.48/9`) at `R = 1, Rx = 4` (`UInt16`), and **59.4%** (**80.5%** of row scans, avg `4.87/25`) at `R = 2, Rx = 4` (`UInt32`).

For partitioned stationary-wall `NoMDBC` and `SimpleMDBC` simulations with `GPUBoundaryForces = false` (`NoShifting`, nonperiodic, unmapped targets), `launch_interactions!` dispatches a single `unified_partitioned_interaction_kernel!` instead of launching separate Fluid and Wall kernels across two CUDA streams. Blocks `1:fluid_blocks` execute pure-Fluid targets (compile-time `forces = true`, skipping wall-empty stencil rows via `WallRowMask` on dense 2D/3D grids — skipping **67.1%** of fluid particles' wall scans on `StillWedgeMDBC` — or 3D brick bits on sparse grids), while blocks `fluid_blocks+1 : fluid_blocks+wall_blocks` execute stationary wall targets scanning only `FluidCellStart` (zero Wall–Wall pairs, zero wall momentum/viscosity/diffusion ALU, scalar stationary-wall predictor/corrector updates, and zero wall block reductions). `GPUBoundaryForces = true` does not enter this path and retains full wall-force evaluation.

Paired, warmed, alternating A/B solver timings on the RTX A1000 Laptop GPU (`sm_86`, 1.50 MiB L2, `StillWedgeMDBC` `dx = 0.02`, `N = 3,027`, 4.0 s / 8,503 steps, on top of `GPUFuseCorrector = true`):

| Case (`Float32`, `GPUOriginShift = true`, `GPUFuseCorrector = true`) | Integrator | Comparison (`GPUBoundaryForces = true` → `false` unified) | Paired Ratio (Speed-Up) | Wins |
|---|---|---|---|---|
| `StillWedgeMDBC` 4.0 s (solver-only) | `Symplectic` | `295.00 ms → 283.41 ms` (min `277.67 ms`) | **1.041× (+3.93%)** | 8/9 |
| `StillWedgeMDBC` 4.0 s (solver-only) | `SingleNeighbor` | `202.10 ms → 195.20 ms` (min `194.23 ms`) | **1.035× (+3.41%)** | 9/9 |
| `StillWedgeMDBC` 4.0 s (full output, 401 frames + grid) | `Symplectic` | `365.88 ms → 359.99 ms` (min `346.23 ms`) | **1.016× (+1.61%)** | 5/7 |

[example/StillWedgeMDBC.jl](example/StillWedgeMDBC.jl) defaults to `boundary_forces = false` (toggle via `run_still_wedge(boundary_forces = true)`). Focused tests live in [test/unified_fluid_wall_dispatch.jl](test/unified_fluid_wall_dispatch.jl).

- **Radial SFU elimination, stationary-wall specialization, `K`-lane epilogue reductions, and direct-bitmask `ExportGridCells`:**
  - `radial_density_diffusion` (`SPHDensityDiffusionModels.jl`) now uses precomputed `Cb⁻¹ * γ⁻¹` via `_reference_radial_linear_diff` and cancels the `2 × 1/2` factor, eliminating a per-neighbor SFU `div.approx.ftz.f32` in `GPURadialInteractions = true` runs, while `radial_viscosity(ArtificialViscosity(), ...)` (`SPHViscosityModels.jl`) folds `/ 2` into the loop-invariant coefficient and reuses `v_dot_x * inverse_distance` from `pair_rate`.
  - `unified_partitioned_interaction_kernel!` (`GPUKernels.jl`, stationary `Fixed` walls) specializes Pass 2 (`StationaryFixedJ = Val(true)`, eliminating `ParticleType[j]` and `Velocity[j]` loads and `vᵢ - vⱼ`) and the Wall block (dropping `Velocity[i]` loads and hoisting `-(ρᵢ * m₀ * αD_grad)` after `lanes_sum`), eliminates the `Int32(length(...))` narrowing throw / `32 B` local-memory frame, stops `K`-lane warp reductions at `offset >= K` in `block_reduce_to_thread1` / `block_update_cell_overflow!`, and reuses already-loaded target state across `lanes_sum` in 2D (`D == 2`) while keeping 3D live ranges tight below the 64-register Ampere cliff.
  - `enqueue_occupied_cells_gpu!` (`GPUCellGrid.jl`, `SPHCellList.jl`) adds a direct-bitmask D2H fast path for small/medium grids (`nwords <= 512`, up to `16,384` cells), packing the overflow word behind the bitmask, clearing both in one memset, launching only `mark_occupied_bitmask_kernel!` (skipping popcount, scan, and compaction), and decoding set bits via `trailing_zeros` on the writer thread (bit-exact with `occupied_cells_host`, cutting `400`-frame `StillWedgeMDBC` grid export by 1,200 kernel launches, 400 memsets, and 400 D2H copies).

  Paired warmed alternating A/B timings vs `c50df981` (`NVIDIA RTX A1000 Laptop GPU`, `sm_86`, `Float32`, `GPUOriginShift = true`, `Rx = 4`, CUDA graphs, matching step/rebuild/readback counts):

  | Case (`N`) | Mode / Grid | Baseline `c50df981` | Optimized | Speed-Up (`B/A` IQR, wins) |
  | --- | --- | ---: | ---: | --- |
  | `StillWedgeMDBC` `dx = 0.02` (`3,027`, 4.0 s solver-only) | `Symplectic`, `bf=false`, `fc=true` | `276.32 ms` | **`261.74 ms`** | **1.051× (+5.1%)**, `[0.8907, 0.9574]`, 7/7 |
  | `StillWedgeMDBC` `dx = 0.02` (`3,027`, 4.0 s solver-only) | `SingleNeighbor`, `bf=false`, `fc=true` | `187.90 ms` | **`178.69 ms`** | **1.059× (+5.9%)**, `[0.9287, 0.9455]`, 7/7 |
  | `StillWedgeMDBC` `dx = 0.02` (`3,027`, 4.0 s, 401 frames + grid) | `Symplectic`, full output `[loop / wall]` | `318.87 / 366.91 ms` | **`304.92 / 349.98 ms`** | **1.037× / 1.045×**, `[0.9360, 0.9723]` / `[0.9296, 0.9820]`, 6/7 |
  | `StillWedgeMDBC` `dx = 0.02` (`3,027`, 4.0 s solver-only) | `Symplectic`, `bf=true`, `fc=true` | `285.04 ms` | **`280.55 ms`** | **1.016× (+1.6%)**, `[0.9734, 0.9902]`, 5/5 |
  | `StillWedgeMDBC` `dx = 0.01` (`12,000`, 0.5 s solver-only) | `Symplectic`, `bf=false`, `fc=true` | `197.32 ms` | **`181.19 ms`** | **1.088× (+8.8%)**, `[0.9182, 0.9274]`, 5/5 |
  | `DamBreak3D_dp0.02` (`17,446`, 0.15 s) | `R=1` / `R=2+SphClip`, radial, `bf=false` | `268.01 / 273.31 ms` | **`261.81 / 260.95 ms`** | **1.029× / 1.050×**, 4/5 & 5/5 |
  | `DamBreak3D_dp0.0085` (`171,496`, 0.02 s) | `R=2+SphClip`, radial / ref, `bf=false` | `704.12 / 713.70 ms` | **`677.02 / 695.96 ms`** | **1.040× / 1.026×**, 5/5 & 5/5 |

  *(For solver-only or coarse-output `StillWedgeMDBC` runs with long intervals between outputs, raising `GPUMaxStepsPerSync = 128` reduces host readbacks `267 → 68` and adds another **1.053× (+5.3%)**, `256.78 → 244.04 ms`, 7/7 wins.)*

- **Inner-loop PTX cleanup, zero-lmem/zero-atomic `finish_squared_kernel!`, and output/download pipeline improvements:**
  - In `unified_partitioned_interaction_kernel!` (`GPUKernels.jl`), 2D `Float32` runs now carry scalar `(acc_x, acc_y)` accumulators across Pass 1 and Pass 2 (eliminating LLVM's 6-instruction `i64` bit-pack/unpack per accepted neighbor), hoist `WendlandC2` `αD_grad` out of Pass 1 and Pass 2 (`UnitRadialScale = Val(true)`), and remove redundant inner-loop `neg.ftz.f32` instructions in `radial_density_diffusion` / `reference_radial_density_diffusion` (`SPHDensityDiffusionModels.jl`). `CellGrid` (`GPUCellGrid.jl`) precomputes exact 31-bit unsigned magic multipliers (`FastU32Div`) so `local_coords` and `cell_local_z` eliminate software `div.u32` in predictor/corrector `store_pos_cell_overflow!`.
  - In `finish_squared_kernel!` and `finish_kernel!` (`GPUKernels.jl`), inlining `_commit_step!`, guarding non-negative `sqrt` arguments via `llvm_assume` (`_nonneg_sqrt`), using 16-byte aligned `_load_partial4` / `_store_partial4!` (`LDG.E.128` / `STG.E.128`) on `Float32` `SVector{4}` block partials, and replacing `load_cell_overflow_coherent` (`2` serialized L2 `atomic_or!` ops) with plain `load_cell_overflow` cuts `finish_squared_kernel!` to **`0 B` local memory, `0` calls, and `0` atomics** (down from `96 B` lmem, `4` calls, `2` atomics). Unified stationary-wall steps with `GPUFuseCorrector` also pass `squared_nblocks = fluid_blocks` (`77` vs `96` on `StillWedgeMDBC`), skip wall-block partial zeroing, and hoist `m₀` alongside `αD_grad` in 2D (`D == 2`, adding another `+1.3%`, 6/7 wins on `StillWedgeMDBC` Symplectic while keeping 3D `R=1` register occupancy intact).
  - Output downloads (`enqueue_download!` in `SPHCellList.jl`) now dispatch known particle fields directly via raw pinned pointers (eliminating dynamic `Vector{AbstractVector}` / `getproperty` boxing per frame), `GridFrameWriter` (`ProduceHDFVTK.jl`) fills pending batch arrays directly (`append_grid_geometry_direct!`, eliminating double-copying through `w.buf`), and `launch_step_batch!` raises its power-of-two CUDA graph chunk cap from `32 → 64` for large `GPUMaxStepsPerSync` batches. *(A GPU pack-kernel coalescing prototype for small 2D D2H downloads was also evaluated via paired A/B and rejected: launching an extra pack kernel on the compute stream between step graphs regressed 401-frame `StillWedgeMDBC` by `-3.8%` vs direct async DMA.)*

  Paired warmed alternating A/B timings vs `bed5bac4` (`NVIDIA RTX A1000 Laptop GPU`, `sm_86`, `Float32`, `GPUOriginShift = true`, `Rx = 4`, CUDA graphs):

  | Case (`N`) | Mode / Grid | Baseline `bed5bac4` | Optimized | Speed-Up (`B/A` IQR, wins) |
  | --- | --- | ---: | ---: | --- |
  | `StillWedgeMDBC` `dx = 0.02` (`3,027`, 4.0 s solver-only) | `Symplectic`, `bf=false`, `fc=true` | `255.51 ms` | **`246.74 ms`** | **1.033× (+3.3%)**, `[0.9587, 0.9711]`, 7/7 |
  | `StillWedgeMDBC` `dx = 0.02` (`3,027`, 4.0 s solver-only) | `SingleNeighbor`, `bf=false`, `fc=true` | `172.63 ms` | **`164.03 ms`** | **1.057× (+5.7%)**, `[0.9256, 0.9545]`, 7/7 |
  | `StillWedgeMDBC` `dx = 0.02` (`3,027`, 4.0 s, 401 frames + grid) | `Symplectic`, full output `[loop / wall]` | `291.52 / 329.64 ms` | **`280.69 / 319.47 ms`** | **1.023× / 1.032×**, 6/7 loop |
  | `StillWedgeMDBC` `dx = 0.02` (`3,027`, 4.0 s solver-only) | `Symplectic`, `bf=true`, `fc=true` | `285.04 ms` | **`275.89 ms`** | **1.027× (+2.7%)**, `[0.9679, 0.9806]`, 5/5 |
  | `StillWedgeMDBC` `dx = 0.01` (`12,000`, 0.5 s solver-only) | `Symplectic`, `bf=false`, `fc=true` | `180.28 ms` | **`175.80 ms`** | **1.017× (+1.7%)**, `[0.9734, 0.9875]`, 4/5 |
  | `DamBreak3D_dp0.0085` (`171,496`, 0.02 s) | `R=1` / `R=2+SphClip`, radial, `bf=false` | `864.06 / 677.40 ms` | **`840.44 / 669.87 ms`** | **1.028× / 1.012×**, 5/5 & 5/5 |

- **2-wide Fluid–Fluid candidate prefetch, exact-`K` step graph caching, and startup version-info caching:**
  - `unified_partitioned_interaction_kernel!` (`GPUKernels.jl`) prefetches two candidate positions (`j` and `j + K`) per loop step (`prefetch2`, compile-time gated to dense 2D `NoShifting`, non-TIC, non-frozen, non-bit-walk runs), overlapping `LDG.E.64` distance-check latency while keeping `Pred`/`Corr` kernels at `44`/`45` registers (`0 B` local memory, well below the 48-register Ampere occupancy bucket) and preserving bitwise-identical pair summation order.
  - `_launch_graph_batch!` (`SPHCellList.jl`, `GPUStepState.jl`) caches an exact-`K` CUDA step graph on the second request of any repeating non-power-of-two batch size `1 < K <= 64` (capped at `MAX_EXACT_STEP_GRAPHS = 8` per graph generation, cleared on `invalidate_graphs!`). On 401-frame `StillWedgeMDBC` (`K = 22`–`23` steps/frame), this replaces 3–4 power-of-two graph launches (`16 + 4 + 2 + 1`) per output interval with a single launch, cutting `cuGraphLaunch` calls by 75% (`~1,600 → 407`), `commit_kernel!` and `finish_squared_kernel!(Val(false))` launches by ~71%, and captured graphs from `8 → 7`.
  - `InitializeLogger` and `step_log_line` (`SimulationLoggerConfiguration.jl`) lazily cache process-invariant `InteractiveUtils.versioninfo`, `CUDA.versioninfo`, and `pkgversion(CUDA)` strings and reuse a precompiled `dateformat"dd-mm-yyyy HH:MM:SS"`.
  - On `NVIDIA RTX A1000 Laptop GPU` (`sm_86`, `Float32`, `GPUOriginShift = true`, `Rx = 4`, `Symplectic`, `bf = false`, `fc = true`), `StillWedgeMDBC` (`N = 3,027`, 4.0 s, 8,503 steps, 2 rebuilds) improved from `251.52 → 236.28 ms` (`+6.1%`, min `234.96 ms`) on solver-only `00 SimulationLoop`, `293.10 → 275.22 ms` (`+6.1%`) on 401-frame no-grid wall time, and `313.79 → 290.74 ms` (`+7.3%`, min `288.74 ms`) on full 401-frame + grid `StoreLog` wall time.
  - *(Tested and rejected on the same `sm_86` GPU: enabling `GPUSphericalRowClip` at `R = 1, Rx = 4` / `Rx = 8` regressed `-4.3%` / `-4.9%` despite `-14.1%` / `-16.7%` fewer candidates due to `pair_rel` + per-row clip overhead; a single-launch cooperative multi-step kernel with `CG.sync(this_grid())` spilled `32 B` local memory at 60 registers and regressed `-37.5%`; and `K = 8, threads = 256` regressed `-1.6%` to `-3.2%` on the full fused solver.)*

### 2D 128-bit packed `(vx, vy, ρ, P)` (`GPUPackVelRhoP`, opt-in)

`GPUPackVelRhoP = true` (default `false`) packs 2D `Float32` particle velocity, density, and pressure into a canonical 16-byte `VelRhoP{2, Float32}` struct (zero padding waste) for nonperiodic 2D `Float32` `NoMDBC` and `SimpleMDBC` simulations (`Velocity` and `Density` remain zero-allocation views over `gpu.VelRho`, adding 4 bytes/particle over unpacked 2D arrays). Neighbor gathers load `(vⱼ, ρⱼ, Pⱼ)` in a single 128-bit `LDG.E.128` transaction without recomputing `EquationOfStateGamma7` inside pair loops, while predictor, corrector, and mDBC updates keep the packed pressure slot synchronized via 128-bit `STG.E.128` writes. Works with `GPUBoundaryForces = true`, `GPUBoundaryForces = false` (unified Fluid/Wall dispatch), `GPUFuseCorrector`, `GPUFusePredictor`, and `GPUSymmetricInteractions`.

Paired, warmed, alternating A/B solver timings on the RTX A1000 Laptop GPU (`sm_86`, 1.50 MiB L2, `GPUFuseCorrector = true`):

| Case (`Float32`, `GPUOriginShift = true`, `GPUFuseCorrector = true`) | `GPUBoundaryForces` | Comparison (`GPUPackVelRhoP = false → true`) | Paired Ratio (Speed-Up) | Wins |
|---|---|---|---|---|
| `StillWedgeMDBC` `dx = 0.02` (`N = 3,027`, 4.0 s solver-only, `Symplectic`) | `true` | `292.36 ms → 286.92 ms` | **1.019× (+1.86%)** | 8/9 |
| `StillWedgeMDBC` `dx = 0.02` (`N = 3,027`, 4.0 s solver-only, `SingleNeighbor`) | `true` | `201.27 ms → 198.26 ms` | **1.015× (+1.50%)** | 9/9 |
| `StillWedgeMDBC` `dx = 0.02` (`N = 3,027`, 4.0 s full output, `Symplectic`) | `true` | `384.38 ms → 372.46 ms` | **1.032× (+3.10%)** | 6/7 |
| `StillWedgeMDBC` `dx = 0.01` (`N = 12,000`, 0.5 s solver-only, `Symplectic`) | `true` | `203.67 ms → 197.00 ms` | **1.034× (+3.28%)** | 6/7 |
| `StillWedgeMDBC` `dx = 0.01` (`N = 12,000`, 0.5 s solver-only, `Symplectic`) | `false` (unified) | `208.80 ms → 204.48 ms` | **1.021× (+2.06%)** | 7/7 |
| `StillWedgeMDBC` `dx = 0.02` (`N = 3,027`, 4.0 s solver-only, `Symplectic`) | `false` (unified) | `274.98 ms → 281.23 ms` | 0.978× (-2.27%) | 0/9 |

Because `dx = 0.02` (`N = 3,027`) already fits entirely in L1 cache and benefits most from skipping stationary wall EOS under unified dispatch, `GPUPackVelRhoP` stays opt-in (`false` by default in `SimulationMetaData` and `StillWedgeMDBC.jl`, toggle via `run_still_wedge(pack_vel_rho_p = true)`), delivering its largest gains on `GPUBoundaryForces = true` runs and larger 2D resolutions (`N ≥ 10k`). Focused tests live in [test/pack_vel_rho_p.jl](test/pack_vel_rho_p.jl).

### L2 cache persistence / access policy windows (`L2AccessPolicy`, opt-in)

`RunSimulation(...; SimL2Policy = L2AccessPolicy(...))` attaches CUDA compute-capability `>= 8.0` L2 persisting set-aside (`CU_LIMIT_PERSISTING_L2_CACHE_SIZE`) and per-kernel `CUaccessPolicyWindow` hints onto interaction and mDBC launches — including CUDA Graph kernel nodes on both primary and concurrent wall streams — with zero overhead when disabled (`SimL2Policy = nothing`, the default).

Across 5-round paired warmed alternating A/B sweeps on an `NVIDIA RTX A1000 Laptop GPU` (`sm_86`, 1.50 MiB L2, 1.03 MiB max persisting L2) spanning 55k (`Duckling3D_MDBC_dp0.01`), 171k (`DamBreak3D_dp0.0085`, `Position` and `PosCells`), and 517k (`DamBreak3D_517k`) 3D cases at `R = 1, Rx = 4` and `R = 2, Rx = 4 + SphClip`, every persisting policy (`:pairs`, `:vel_rho`, `:cell_start`, with `NORMAL` or `STREAMING` miss policy, `100%/50%/25%` set-aside, and fluid-prefix windows) monotonically regressed with set-aside size (up to **-7.85%** on `517k R = 2`), while `:outputs_streaming` on `AccRate` (`0 B` set-aside) was neutral (`1.0000x–1.0010x`) with bit-exact (`0.0`) parity. Because cell-sorted gather warps sweep linearly across a moving 3D spatial slab, persisting set-aside pins finished slabs behind the wavefront and starves co-accessed arrays in the normal L2 pool. L2 persistence therefore remains disabled by default; see [`benchmark/l2_persistence.md`](benchmark/l2_persistence.md) and [`benchmark/l2_persistence.jl`](benchmark/l2_persistence.jl) to re-test on high-L2 desktop GPUs (e.g. RTX 5080 / 64 MiB L2) up to 1M–2M particles.

### Stationary mDBC ghost-query cache and precomputed Wendland C2 gradient constants

- **Precomputed `WendlandC2` gradient constants:** `SPHKernelInstance` caches
  `αD_grad = αD * (5/8) * h⁻²` and `αD_grad_fused = αD * (-5) * h⁻²`, removing
  loop-invariant multiplications from `radial_gradient_factor` and
  `kernel_value_and_radial_factor` (especially under strict-math mDBC kernels).
- **Stationary and Split-Hybrid `GhostQueryCache` + mDBC/`UpdatedMDBC` Acceleration:**
  For nonperiodic `SimpleMDBC` and `UpdatedMDBC`/`DBCPlus` runs with
  `(2R + 1)^(D - 1) <= 31` (covering `R = 1` and `R = 2` in 3D), `RunSimulation`
  caches each `Fixed` ghost's reference point (`PosCell` or `SVector`),
  boundary-to-ghost offset `Position[i] - gp` in working precision, local grid
  cell `lg`, and a 31-bit non-empty fluid row bitmask (`row_mask`), refreshed on
  each cell-list rebuild (bit 31 `GHOST_CACHE_DYNAMIC_MASK` marks `Moving` and
  `Floating` ghosts).
  - **Split-kernel hybrid caching:** When `Moving` or `Floating` bodies coexist
    with `Fixed` tank walls under compact boundary slots (`GPUCompactBuffers = true`),
    `Fixed` ghosts run the lean cached kernel (`68` regs, warp-coherent
    `_warp_or_u32` row mask traversal with unsigned `Base.udiv_int`, exiting
    immediately on dry walls) while `Moving`/`Floating` ghosts run in a tiny
    separate dynamic pass (`GhostQueryCache.dynamic_owners`), avoiding the
    `79`-register Ampere occupancy cliff of a combined kernel. On SPHERIC Test 14
    3D heave (`40,140` `Fixed` + `164` `Floating` ghosts, `GPUDoublePosition = true`,
    `R = 1`, CUDA graphs, 9-round alternating A/B on RTX A1000), isolated
    `UpdatedMDBC` replay improves by **+24.1% (`1.241×`, `2.032 → 1.663 ms/launch`)**
    with bit-exact (`max |Δρ| = 0.0`, `max |Δv_t| = 0.0`) parity (`+6.7%` at
    `dbl = false, R = 2`).

### Variable-resolution GPU fast-path stack

Both two-level (`VariableResolutionSolver.jl`) and nested multi-level (`VariableResolutionHierarchySolver.jl`) `RunSimulation` variable-resolution runs now use the GPU fast-path stack by default (while preserving `DualSPHysicsSymplectic` reference fallbacks and opt-out switches):

- **`GPUXCellSubdivision = 4` (`Rx = 4`)** across accepted and predictor `CellListWorkspace`s, device-resident metadata/histogram/scatter kernels, and MLS/interface queries (`bin_scale(grid, kernel.H⁻¹)`).
- **`GPUPartitionedCellList = true`** (for standard stepping) with device-resident partitioned histograms, unified `2 * capacity` scans, `WallRowMask`, `n_fluid_dev`, `fluid_only = Val(true)` mDBC/`UpdatedMDBC`, `skip_wall_targets` on stationary `UpdatedMDBC` domains (e.g. coarse 3D tanks), `skip_cloned_fixed` for `Fixed` tank walls coexisting with a `Floating` body, and wall-only `blocked_interface` scans — all graph-capturable without host readbacks.
- **Canonical 16-byte `VelRho4` + `AccRate` (`GPUPackVelRho = true`)** in 3D `Float32` variable resolution, covering interactions, `UpdatedMDBC`, predictor/corrector kernels, single-field `VelRho` reorder gather/copyback, MLS neighbor loads, and single-copy output downloads.
- **Split-hybrid `GhostQueryCache`** refreshed inside `enqueue_resolution_rebuild!` on both accepted and predictor domains for `SimpleMDBC` and `UpdatedMDBC`.
- **`GPUInteractionFastMath = true`** (and `force_fusion` for `ArtificialViscosity`) in standard-stepping variable-resolution interactions, plus working-precision `(ρ - ρ₀, v)` MLS accumulation, `Val(false)` wall/gradient skipping in `reconstruct_buffers_kernel!`, and single-pass symmetric first-row cofactor solve (`_mls_det_and_e1`).
- **`GPUAsyncOutput = true`** using two rotating pinned `ResolutionOutputSlot` buffers (`CUDA.HostMemory` + `CuEvent`) feeding a background `spawn_writer` task that overlaps host snapshot assembly and HDF5/CSV writes with GPU stepping (bit-exact with `GPUAsyncOutput = false`), including per-slot compact `GhostIndex` snapshots and world-coordinate unshifting of particle positions, ghost points, and floating-body centers/springs.
- **Per-box `GPUOriginShift = true`, `GPUCompactBuffers = true`, and predictor-free `VRISPH`:** Each variable-resolution level keeps its own `Float64` local origin (coarse domain bounding-box midpoint for level 0; refinement box midpoint `0.5 * (lower + upper)` for each fine/nested box), keeping device `Position` and `GhostPoints` in `Float32` without `PosCells` while shifting cross-domain MLS queries by `O_target - O_source` and interface faces by `-O_d` in `Float64` (preserving `DualSPHysicsSymplectic` and `GPUDoublePosition = true` `Float64` paths). `make_resolution_domain` honors `GPUCompactBuffers` (omitting `NoMDBC` ghost buffers, storing mDBC/`UpdatedMDBC` ghosts and `boundary_data` in stable boundary-only slots aliased with `ResolutionPool.owners`, omitting unused `scratch.Acceleration`/`AccRate`, narrowing `GroupMarker` and predictor `ID`, and aliasing WCSPH predictor arrays onto idle `gpu.scratch` via `ReusePredictors`), and `GPUVariableResolutionISPH.jl` passes `allocate_predictor = false, isph = true` to omit the unused predictor domain and WCSPH support buffers.
  - **Alias-aware live GPU buffer savings (`particles + support + cells + auxiliary`, excluding staging/allocator pool, `NVIDIA RTX A1000 Laptop GPU`, `sm_86`, `Float32`):**
    - 3D WCSPH `UpdatedMDBC` (`N = 4,463`, `N_fl = 3,150`, `N_bd = 289`, `reserve = 1,024`, accepted + predictor): `683.4` (`Float64` full) → `317.3` (`Float64` + compact) → **`235.5 B/p`** (`Float32` `GPUOriginShift` + compact, **`-65.5%` / `-447.9 B/p`**; `GPUOriginShift` alone saves `81.8 B/p` over `Float64` + compact).
    - 3D `VRISPH` `NoMDBC` (`N = 4,463`, incl. `PPEWorkspace` + pressure/RHS/shift arrays): `686.9` (`Float64` full + unused predictor) → **`184.4 B/p`** (`Float32` `GPUOriginShift` + compact + predictor-free, **`-73.2%` / `-502.5 B/p`**; excluding PPE workspace: `608.8 → 106.3 B/p`, `-82.5%`).
    - 2D WCSPH `SimpleMDBC` (coarse DamBreak `dx = 0.02`, `N = 11,646`, `walls = 2,550`, `fluid = 5,000`, `reserve = 4,096`): `469.2` → **`200.0 B/p`** (**`-57.4%` / `-269.2 B/p`**).
  - **Paired 5-round warmed alternating A/B whole-solver timings (`Float64` non-compact → `Float32` `GPUOriginShift` + compact, matching step/rebuild counts on `sm_86`):** 2D WCSPH `SimpleMDBC` (`7,000/1,075` owned, 2,953 steps, 11,814 rebuilds): `3,762.73 → 3,390.09 ms` (**1.111×**, 5/5 wins); 3D WCSPH `UpdatedMDBC` (`2,196/3,225` owned, 134 steps, 538 rebuilds): `330.57 → 329.06 ms` (**1.005×**, 5/5 wins); 2D `VRISPH` `Jacobi` (`1,044/1,664` owned, 21 steps, 86 rebuilds): `663.54 → 479.16 ms` (**1.392×**, 5/5 wins); 2D `VRISPH` `Multigrid` V-cycle: `503.97 → 392.44 ms` (**1.277×**, 5/5 wins).

Measured on `NVIDIA RTX A1000 Laptop GPU` (`sm_86`, Julia 1.12.7, `-t 1,1`, paired warmed alternating A/B, SPHERIC Test 14 3D heave `UpdatedMDBC`):
- **Smoke (`dx = 0.05`, `h = 1.0 dx`, `N = 80,628`, 255 steps, 5 rounds):** `resident_force_stage!` drops `4.14 → 0.72 ms` (**5.7×** coarse) and `4.68 → 0.73 ms` (**6.4×** fine); `exchange fine ← coarse` drops `11.46 → 2.43 ms` (**4.7×**); simulation-thread output drops `0.26–0.31 s → 0.027 s` (**~10×**); whole-solver wall time drops `11.44 s` (pre-port baseline) → **`4.87 s`** (**2.35×**, `1.190×` vs toggles-off with MLS+GC enabled; `|Δz| ≤ 6.9e-9 m`, `rel ΔF ≤ 1.3e-5`).
- **Denser 3D stencil (`dx = 0.04`, `h = 2.0 dx`, `N = 282,780`, 64 steps, 3 rounds):** `15.47 s` (toggles-off) → **`10.29 s`** (**1.504×** on top of MLS+GC, `step 1.473×`, simulation-thread output `1.72 s → 0.082 s` = **21×** less stall; `|Δz| ≤ 1.7e-9 m`, `rel ΔF ≤ 6.2e-6`).

- **`ConsistentShifting` (`δ⁺-SPH` ALE shifting)** (shifting mode type parameter on `SimulationMetaData`, e.g. `SimulationMetaData{2, Float32, ConsistentShifting, ...}` or `typeof(ConsistentShifting(0.5; strength = 2.0, repulsion = 0.2, free_surface = true))`): implements Sun et al. (2019, Eq. 14–22) consistent ALE particle shifting in uniform-grid `SymplecticTimeStepping` and `SingleNeighborTimeStepping` runs (with CUDA graphs and `PeriodicBox`/`PeriodicBoundary`). Fluid particles advect with `u + δu` in both predictor and corrector stages — using global flow speed `u_scale = min(max(‖uᵢ‖, U_max), 0.1 c₀)` (published via `StepState` `F_UMAX` with zero extra reductions so shifting stays active at hyperbolic stagnation points without splash runaway), the Monaghan repulsive kernel weight `1 + repulsion * (Wᵢⱼ / W(Δx))⁴`, and (when `free_surface = true`, default) Marrone et al. (2010) / Sun et al. (2019, Eq. 20–22) free-surface normal projection `(I - nᵢ ⊗ nᵢ) δuᵢ` plus wall-tangential projection (`δu · n_w = 0` on wall-adjacent fluid particles) via the register-only renormalization tensor `Bᵢ = ∑ⱼ (-xᵢⱼ) ⊗ ∇ᵢWᵢⱼ Vⱼ` (zero shifting on isolated splashes `λ_min <= 0.20`, pure tangential shifting on free surfaces `λ_min <= 0.75`, smooth blend over `[0.75, 0.90]`, and unmodified interior shifting away from walls for `λ_min >= 0.90`). Fluid continuity and momentum include the matching conservative ALE transport fluxes (`+ρᵢ ∑ (δuᵢ - δuⱼ)·∇Wᵢⱼ Vⱼ + ∑ (ρⱼ δuⱼ + ρᵢ δuᵢ)·∇Wᵢⱼ Vⱼ` and `+ρᵢ⁻¹ ∑ mⱼ (uⱼ - uᵢ) (δuⱼ·∇Wᵢⱼ)`), making `ConsistentShifting` safe on both enclosed/periodic flows and violent free-surface flows with solid/moving walls (dam breaks, sloshing, waves, perforated breakwaters) without an extra neighbor pass. Pair with `GPUTensileInstabilityControl = true` and `BackgroundPressure = 0` for the full `δ⁺-SPH` formulation. Verified in [test/consistent_shifting.jl](test/consistent_shifting.jl).

- **`GPUTensileInstabilityControl = true`** (default `false`): opt-in Sun et al. (2018, Eq. 14) Tensile Instability Control (TIC). For interior fluid target particles (`λ_min(Bᵢ) >= 0.75`) with negative pressure `Pᵢ < 0`, switches `(Pᵢ + Pⱼ)` to `(Pⱼ - Pᵢ)` via the exact post-loop identity `+(2 Pᵢ / ρᵢ) ∑ Vⱼ ∇ᵢWᵢⱼ` (zero register overhead when disabled), while automatically suppressing TIC on free-surface particles (`λ_min(Bᵢ) < 0.75`) and wall targets so free surfaces never blow apart into empty air. Prevents tensile particle clumping in low-pressure vortex cores and wakes without requiring an artificial global `BackgroundPressure`, and works safely on both enclosed and free-surface flows. Supported across uniform-grid `SymplecticTimeStepping` and `SingleNeighborTimeStepping` (including CUDA graphs and `PeriodicBox`); automatically falls back from `GPUSymmetricInteractions` (`:unsupported_tic`) and rejects `DualSPHysicsSymplectic` and `VariableResolution` explicitly. Verified in [test/tensile_instability_control.jl](test/tensile_instability_control.jl).

Focused tests live in [test/variable_resolution_solver.jl](test/variable_resolution_solver.jl), [test/variable_resolution.jl](test/variable_resolution.jl), [test/variable_resolution_floating.jl](test/variable_resolution_floating.jl), [test/resolution_attachment.jl](test/resolution_attachment.jl), and [test/nested_resolution.jl](test/nested_resolution.jl).
  - **Single-pass 3×3 / 4×4 adjugate + determinant & packed `UpdatedMDBCRHS`:**
    Both `mdbc_kernel!` and `updated_ghost_density` compute `det(A)` and the
    adjugate matrix in one 2×2-minor pass (eliminating duplicate determinant
    computation and forming the infinity-norm condition number and first-row
    solution without a second `inv(A)` matrix), and `updated_mdbc_kernel!` packs
    its RHS as `UpdatedMDBCRHS{D, D+1, T}` (`SVector{D+1}`, `SVector{D}`) to
    drop the dead zero `b[1, 2]` register and `log2(K)` warp shuffles.
  - **Stationary `ClonedPressureBoundary` (`UpdatedMDBC` / `DBCPlus`) `GPUFusePredictor`:**
    Fuses half-step prediction directly into the first symplectic gather (keeping
    `skip_wall_targets = true` with zero wall predictor launch when
    `ReusePredictors = true`, `GPUDoublePosition = false`, and no frozen
    particles, or a lightweight `copy_cloned_wall_predictor_kernel!` otherwise).
    On RTX A1000 (5-round alternating A/B with `GPUFuseCorrector = true`,
    `GPUBoundaryForces = false`), end-to-end solver time improves by **+12.2%
    (`1.122×`)** on 2D `StillWedge` `UpdatedMDBC`, **+6.1% (`1.061×`, `R = 1`)**
    and **+5.0% (`1.050×`, `R = 2`)** on a 3D `UpdatedMDBC` tank (`N = 17,748`,
    `max |Δx| = 1.8e-7`).
  - **Dead predictor `Acceleration`/`dρdtI` write elimination & fused `RK4TimeStepping`:**
    `predictor_outputs(ctx)` passes `store_acc = Val(false)` when no
    `density_observer` is active, eliminating dead global-memory writes of
    `Acceleration` and `dρdtI` on every fused Symplectic predictor pass (while
    preserving `store_acc = Val(true)` for standalone low-level
    `launch_interactions!` callers). Extending `GPUFusePredictor` (ping-pong
    stage buffers for stages 1–3, `NoMDBC`/`SimpleMDBC`, `NoShifting`, non-`SphClip`)
    and `GPUFuseCorrector` (stage 4 combine + squared-norm reduction) to
    `RK4TimeStepping()` cuts stationary RK4 from `9 → 5` launches/step and
    removes all four full-array `Acceleration`/`dρdtI` round-trips per step.
    Fused RK4 also covers stationary `ClonedPressureBoundary`
    (`UpdatedMDBC`/`DBCPlus`, via `stage_override` on `enqueue_boundary_correction!`
    for stage 3) and `R >= 2 + GPUSphericalRowClip` (via `is_accepted_gather_overflow`
    on `load_slab_overflow`), while excluding the single 3D
    `ClonedPressureBoundary + R >= 2 + SphClip` combination that crosses the
    64-register Ampere occupancy cliff.
    On RTX A1000 (`sm_86`, paired warmed alternating A/B,
    `GPUBoundaryForces = false`), fused RK4 gains **+15.95%** (`548.9 → 473.4 ms`,
    7/7 wins) on `StillWedge` (`N = 3,027`, 8,503 steps, **+16.75%** loop /
    **+11.4%** wall with 401 frames + grid), **+21.79%** (`1132.9 → 930.2 ms`,
    7/7 wins, reaching the theoretical `2.006×` Symplectic ratio) on 2D
    `StillWedge` (`N = 47,790`, 2,126 steps), **+4.22%** (`215.8 → 207.0 ms`,
    6/7 wins) on 2D `UpdatedMDBC` `R = 1`, **+3.75%** (`106.7 → 102.9 ms`,
    4/5 wins) on 3D `NoMDBC` `R = 2 + SphClip`, and **+3.68%** (`210.9 → 203.4 ms`)
    on 3D `NoMDBC` `R = 1` (`N = 30,081`).
  - **Unified Fluid/Wall dispatch & fused predictor/corrector for `ConsistentShifting` ($\delta^+$-SPH) + `GPUTensileInstabilityControl` (TIC):**
    Extended `unified_partitioned_interaction_kernel!` to support
    `ConsistentShifting` and the exact Sun et al. (2018) Eq. 14 free-surface
    TIC guard (while gating `hoist_alpha_grad` and `reuse_epilogue_state` off
    when shifting/TIC is active so `NoShifting` PTX is untouched and
    `_FreeSurfaceShiftAcc` stays compact). Added a race-free ping-pong
    `ShiftVelocityₙ⁺` buffer in `GPUSupportArrays` (allocated only when
    `ConsistentShifting` and predictor/corrector fusion are active) and wired
    `ConsistentShifting` advection, `consistent_shifting_velocity` updates
    directly from register-resident `∇C`, and predictor-excursion rebuild
    bounds into `GPUFusePredictor` and `GPUFuseCorrector` for 2D `lanes == 1`
    `SymplecticTimeStepping` and `SingleNeighborTimeStepping` runs (excluding
    `lanes > 1` and `3D`, where `_FreeSurfaceShiftAcc` crosses the 64-register
    Ampere occupancy cliff). On RTX A1000 (`sm_86`, paired warmed alternating
    A/B on a 2D dam break with `ConsistentShifting` + `TIC`, `N = 12,908`,
    `GPUBoundaryForces = false`, `lanes = 1`), fusion gains **+17.98%** on
    `NoMDBC` Symplectic (`382.8 → 324.4 ms`, 7/7 wins), **+18.89%** on
    `NoMDBC` SingleNeighbor (`216.8 → 182.4 ms`, 7/7 wins), **+17.30%** on
    `SimpleMDBC` Symplectic (`452.9 → 386.1 ms`, 5/5 wins), and **+13.94%** on
    `UpdatedMDBC` Symplectic (`524.2 → 460.1 ms`, 5/5 wins), with 7-step
    position parity `max |Δx| = 3.0e-8–6.0e-8`.
  - **Moving-wall (`MotionDetails`, `PrescribedMotion`, `RotationMotion`) `GPUFuseCorrector`:**
    Extended `GPUFuseCorrector` to nonperiodic `SymplecticTimeStepping` and
    `SingleNeighborTimeStepping` runs with moving/rotating walls by placing
    accepted `launch_rotation!(..., fraction = 1.0)` poses right before the
    corrector gather (which reads disjoint predictor arrays), preserving moving-wall
    `GhostPoints`, `PosCells`, and `(v², d²)` reduction bounds inside
    `correct_after_gather!`, and enabling `skip_cloned_fixed` in
    `partitioned_wall_interaction_kernel!` for `ConsistentShifting` /
    `PlanarShifting` (`GPUBoundaryForces = false`). On RTX A1000 (`sm_86`,
    5-round paired warmed alternating A/B with `ConsistentShifting` + `TIC`,
    `lanes = 1`), `GPUFuseCorrector = true` gains **+34.07%** on 83.6k
    `MovingSquare` `UpdatedMDBC` SingleNeighbor (`389.5 → 290.5 ms`, 5/5 wins,
    `max |Δx| = 2.07e-6`), **+33.12%** on 83.6k `MovingSquare` `NoMDBC`
    (`339.5 → 255.0 ms`, 5/5 wins, `max |Δx| = 1.02e-6`), and **+7.26% / +10.56%**
    on 11.2k `LidDrivenCavity` `SimpleMDBC` (Symplectic `173.7 → 161.9 ms` /
    SingleNeighbor `120.2 → 108.7 ms`, 5/5 wins).
  - **Periodic-image (`GPUPeriodicImages = true`) `GPUFusePredictor` & `GPUFuseCorrector`:**
    Extended `GPUFusePredictor` and `GPUFuseCorrector` to `lanes == 1`
    `SymplecticTimeStepping` and `SingleNeighborTimeStepping` runs using dense
    periodic images (`GPUPeriodicImages = true`, `NoMDBC`), where gathers read
    from the disjoint `images.sorted` buffer via `target_indices` while writing
    directly to `1:n` accepted/predictor arrays (forwarding predictor
    `ShiftVelocityₙ⁺` into `build_periodic_images!`). On RTX A1000 (`sm_86`,
    5-round paired warmed alternating A/B on 2D `PeriodicBox` Taylor-Green
    vortex with `ConsistentShifting` + `TIC`, `lanes = 1`), fusion gains
    **+19.09%** (`294.6 → 247.4 ms`, 5/5 wins, `max |Δx| = 1.14e-5`) on 40k
    Symplectic, **+15.25%** (`165.5 → 143.6 ms`, 5/5 wins, `max |Δx| = 1.31e-5`)
    on 40k SingleNeighbor, and **+13.21% / +8.56%** on 10k Symplectic /
    SingleNeighbor (all 5/5 wins). Multi-lane (`lanes > 1`) periodic runs stay
    unfused to avoid 3D register-occupancy regressions.
  - **Antuono pre-pass, radial shift tensor, periodic scan/owner, overflow block-reduction, and RK4 correctness/fusion improvements:**
    - Optimized `renormalized_density_gradient_kernel!` (`GPUKernels.jl`,
      `SPHCellList.jl`) with radial symmetric tensor accumulation
      (`_accum_renorm_radial`, hoisting `m₀` and `WendlandC2` `αD_grad` out of
      the neighbor loop — compiling to `33` regs on `sm_86`), `FluidOnly` +
      `n_fluid` dispatch on partitioned grids, `GPUSphericalRowClip` + 3D
      `dz`-plane pruning (`0.6746 → 0.4991 ms/launch`, **1.352× / +35.2%** on
      3D `N = 53,632`, `R = 2, Rx = 4`), `K`-lane warp reductions, and
      `short_row_bit_walk = Val(false)` (avoiding `-14%` to `-19%` bit-walk
      overhead). Also enabled `hoist_alpha_grad`/`hoist_m0` for
      `AntuonoDensityDiffusion` in `unified_partitioned_interaction_kernel!`
      and radial symmetric tensor accumulation (`_accum_sym_tensor_radial`) for
      `ConsistentShifting` and `GPUTensileInstabilityControl`.
    - Fused 3 per-stage `fill!` memsets into `GPUCellGrid.scan_int32!`
      (`clear_input`, `zero_head`, `zero_count`) inside
      `build_periodic_images!` (`GPUPeriodicImages.jl`) and replaced `div.s32`
      `mod1` owner decoding with subtraction-loop `_periodic_owner_index`.
    - Replaced per-thread global `update_cell_overflow!` atomics with
      block-reduced `block_update_cell_overflow!` and corrected predictor/stage
      overflow slot targeting (`slot = Int32(2)`) across `motion_kernel!`,
      `prepare_interactions_kernel!`, `rotation_kernel!`,
      `prescribed_motion_kernel!`, `floating_particles_kernel!`,
      `native_rigid_particles_kernel!`, and `planar_particles_kernel!`.
    - Fixed correctness across RK4 & fused correctors: passed Stage 4
      `fraction = 1.0, coefficient_slot = 3` into
      `enqueue_boundary_correction!` (`UpdatedMDBC` moving/rotating/floating
      walls at `t + dt`), fixed `skip_wall_wall` in `_launch_interactions_impl!`
      to check `pair_signal === nothing && corrector_output === nothing` so
      moving–fixed wall pair signals are preserved under `GPUFuseCorrector`,
      updated `ConsistentShifting` stage shift velocities across RK4 stages via
      `ShiftVelocityₙ⁺`, preserved rotated `ClonedPressureBoundary`
      `GhostPoints` and `Moving`/`Floating` rebuild displacements in
      `rk4_final_kernel!`, synced `VelRhoP` pressure via `store_vel_rho_state!`,
      and extended nonperiodic `RK4TimeStepping` `GPUFuseCorrector` to
      `ConsistentShifting`, `MotionDetails`/`PrescribedMotion`/`RotationMotion`,
      and `NoMDBC`/`SimpleMDBC` `Floating` bodies (**+2.01%**, `5/5` wins,
      bit-exact on 2D `Floating + NoMDBC + Antuono + RK4`; gating out
      periodic/3D-cloned/`UpdatedMDBC`-floating RK4 fusion where register
      pressure regresses).

### Compact GPU buffers

The default `GPUCompactBuffers = true` reduces device storage without changing
the simulation equations, particle order or implicit cell-range neighbor search:

* `NoMDBC` does not allocate ghost positions, normals, owner indices or their
  reorder buffers on the GPU, and omits `GhostPoints` and `GhostNormals` from
  host `SimParticles` when allocated with `AllocateDataStructures(SimGeometry, SimMetaData)`
  (unless an input geometry explicitly supplies ghost fields).
* Enabled mDBC stores ghost positions and displacements only for ghost owners,
  in stable boundary slots with no ghost sorting copies. Updated mDBC stores
  activation and mirrored/tangential interaction velocities in those slots too.
  A particle-to-slot `Int32` map and its sorting scratch cost 8 bytes per
  particle; the existing `GhostIndex` maps slots back to current particle indices.
  Rebuilds update these maps without sorting the boundary vectors or scanning
  ghost positions. Simple mDBC adds no map access to ordinary interactions.
  Updated mDBC reads a slot only for a wall within the cutoff, reusing it for
  activation and both velocities; fluid-fluid pairs do not read the map.
  Synchronous/asynchronous output expands compact ghosts back to full host
  fields, with zeros for fluid particles and the original host element types.
  Both output modes use the frame's own owner indices, so later rebuilds cannot
  corrupt an earlier frame.
* `NoKernelOutput` does not allocate kernel sums or kernel-gradient sums on the
  host or GPU.
* `ExportGridCells = false` omits the host `Cells` (`CartesianIndex{D}`) column
  when allocating with `SimMetaData`.
* `NoShifting` does not allocate the two shifting work arrays.
* Acceleration retains its ordinary device array but has no full-size sorting
  destination. (Pressure is not stored as a host or GPU particle property in
  either mode; it is evaluated on demand in the interaction kernel and computed
  only at output intervals.) Initial acceleration is reduced for the first
  timestep before sorting. The driver then overwrites every acceleration entry
  before the next reader: symplectic stepping does so in its first interaction,
  while single-neighbor stepping explicitly refreshes carried derivatives and
  floating-body acceleration caches after each rebuild. A pending step completes
  before output, so synchronous/asynchronous downloads retain valid acceleration.
* Position/velocity predictors share the existing reorder scratch, which is idle
  between cell-list rebuilds. Fixed entries are initialized once after sorting
  and left untouched by the predictor kernel; only fluid, moving (including
  velocity-only walls) and floating entries are rewritten each step.
  No separate predictor vectors or per-neighbor index map are needed. Density predictors,
  ordinary DBC wall-density evolution and requested boundary-force calculations
  remain unchanged. Double-position cell-relative data (`PosCells` and
  `PosCellsₙ⁺`) shares a single `PosCell` buffer across the start-of-step and
  half-step interaction stages, saving an additional **12 bytes per particle in 2D**
  or **16 bytes per particle in 3D** when `GPUDoublePosition = true`.
* Host and GPU IDs (`Int32`) and group markers (`UInt8`, `UInt16`, or `UInt32`),
  including their GPU reorder buffers, use the narrowest lossless integer type
  after checking every value. An out-of-range value keeps that entire field wide;
  there is no truncation. Single-argument `AllocateDataStructures(geometries)` and
  `GPUCompactBuffers = false` retain `Int` and `UInt`.

* `SalihBC` + `ConservativePressure` (including `:conservative_ale` and free-surface
  presets) applies additional zero-accuracy-loss buffer compaction under
  `RunSimulation` with `GPUCompactBuffers = true`:
  - `ConservativePressureWorkspace` omits `dinv` (computing the exact 2×2 / 3×3
    symmetric diagonal inverse on the fly from `dmat`), eliminates separate
    `z` / `z_mu` / `ppe.z` buffers by sharing `Ap` / `Ap_mu` / `ppe.Ap` across
    disjoint SpMV and preconditioned-residual phases, aliases `:conservative_ale`
    `dm_dt` onto `Ap` (disjoint with PCG), and omits `binv` on the single-GPU
    fused setup path (`prefer_fused = true`, keeping a lazy fallback if unfused
    `_run_force_pcg!` is invoked).
  - On partitioned single-GPU runs without open boundaries or periodic image
    duplication, fluid-only `ConservativePressure` arrays (`lambda`, `dmat`,
    `vel_grad`, `shift_vel`, `p_bulk`, `pmass`, `pmass_half`, `active`, etc.) are
    sized to `n_fluid` instead of `N` (keeping `tau` at `N` when
    `conservative_viscosity > 0`), with `FluidOnlyMass` guarding wall accesses.
  - Ephemeral PCG/commit scratch (`r`, `p`, `p_bulk_next`, `active_scratch`,
    `fs_skin_next`) aliases idle non-swapping buffers (`gpu.AccRate` /
    `gpu.Acceleration` before interaction on the fused path, and the contiguous
    `2N` `CellListWorkspace.ReorderScratch` backing `(Perm, CellIDScratch)`
    between rebuilds), while `reorder_conservative_pressure!` uses only `Ap` and
    `dmat` so rebuilds never clobber aliased scratch.
  - Partitioned `SalihBC` runs without `GPUFixedGrid` or open boundaries replace
    `BoundarySlot`, `scratch.BoundarySlot`, and `GhostIndex` (`8.8 B/particle`)
    with zero-VRAM arithmetic `PartitionedWallSlots` / `PartitionedWallOwners`,
    omit the redundant `boundary_data.velocity` copy (`SalihBC` always uses
    `Velocity[i]`), and share `InvDensity`/`Pressure` across half-steps when
    `!fuse_predictor && updated_mdbc`.
  - Laminar runs (`Laminar`, `LaminarSPS`) add `boundary_data.fluid_wall_normals`, one
    `SVector{D, T}` per fluid particle (`Float32`: 8 B in 2D, 12 B in 3D). The
    measurements below predate this buffer.
  - `RunSimulation` includes `conservative_pressure` in `gpu_buffers.auxiliary`,
    and `device_buffer_bytes` deduplicates views/reinterprets by underlying
    `DeviceMemory` so live GPU memory reports match `CUDA.used_memory()`.
  - Measured live GPU buffers on RTX A1000 (`Float32`, `N = 100,000`, pre-rebuild
    `gpu + support + cells + cp.ws`, excluding output/reductions/allocator pool):
    - **2D `:conservative_ale` (80% fluid / 20% wall)**: `236.21 → 147.01 B/p` (**-37.8% total**, `cp.ws` `126.00 → 55.20 B/p`, **-56.2%**); `MovingSquare2D_dp0.02` (`N = 128,775`, 94.5% fluid, post-rebuild with full cell grid): `21.25 MiB` (`173.02 B/p`, `1.37 ms/step`).
    - **3D `:conservative_ale` (80% fluid / 20% wall)**: `326.65 → 198.25 B/p` (**-39.3% total**, `cp.ws` `214.00 → 96.80 B/p`, **-54.8%**); at **60% fluid / 40% wall**: `334.05 → 174.25 B/p` (**-47.8% total**, `cp.ws` `214.00 → 67.80 B/p`, **-68.3%**).
    - **2D / 3D free-surface (80% fluid / 20% wall)**: `218.21 → 135.01 B/p` (**-38.1%**) and `304.65 → 183.05 B/p` (**-39.9%**); `DamBreak3D_dp0.02` (`171.72 B/p`, `1.33 ms/step`) and `Duckling3D_MDBC_dp0.01` (`176.15 B/p`, `1.49 ms/step`) post-rebuild.

For `Float32` physics with double positions, no mDBC, no kernel output, no
shifting, no grid-cell export and metadata that fits `Int32`/`UInt8`, inactive
fields and narrow metadata remove **63 bytes per particle in 2D** (from 105 to 42 bytes, **60.00%**) or
**87 bytes per particle in 3D** (from 145 to 58 bytes, **60.00%**) from host
`SimParticles` storage, and **102 bytes per particle in 2D** or **138 bytes per particle in 3D** (including shared `PosCell` storage) from GPU particle/reorder/support storage.
Sharing position/velocity predictors additionally saves **24 bytes per particle
in 2D** or **36 bytes per particle in 3D**, including every fixed particle, in
this precision configuration.
Removing the acceleration sorting shadow additionally saves
**8 bytes per particle in 2D** or **12 bytes per particle in 3D** with
`Float32` physics, regardless of position precision (16 or 24 bytes with `Float64`
physics). This saving applies to all boundary, shifting and kernel-output modes.
Enabled modes keep their required buffers. Output, cell-grid, reduction and
floating-body storage still consume memory, so particle-capacity gains depend
on the case and available VRAM; this is not a universal speedup guarantee.
The existing `Int32` cell/particle-index limits are unchanged.

Measured host `SimParticles` and live GPU buffers on an RTX A1000 Laptop GPU (`Float32` physics,
`Float64` positions, default cell subdivision), including the rebuilt cell-grid
workspace on the GPU but excluding output, motion, reductions and allocator-pool reserves:

| Case | Particles | Host full (MiB) | Host compact (MiB) | Host saved | GPU full (MiB) | GPU compact (MiB) | GPU saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Generated StillWedge, `dx = 0.02` | 3,027 | 0.3031 | 0.1212 | 60.00% | 0.7185 | 0.3201 | 55.44% |
| Generated StillWedge, `dx = 0.005` | 47,790 | 4.7855 | 1.9142 | 60.00% | 11.2553 | 4.9658 | 55.88% |
| Synthetic uniform 3D cube, `64^3` | 262,144 | 36.2500 | 14.5000 | 60.00% | 82.5856 | 35.0856 | 57.52% |

Low-level `AllocateDataStructures(geometries)`, `upload_particles(particles)` and `GPUSupportArrays{D,T}(n)` retain
their previous full-buffer defaults. For mode-aware allocation, use
`AllocateDataStructures(geometries, metadata)`, `upload_particles(particles, metadata)` and
`GPUSupportArrays{D,T}(n, metadata)`. To also compact stationary predictors and
Updated mDBC boundary state, use
`GPUSupportArrays{D,T}(gpu, metadata)` and pass
`support = support_arrays` (and `floating = floating_arrays` when applicable)
to `SPHExampleGPU.SPHCellList.rebuild_cell_list!` to refresh fixed scratch entries.
Standalone rebuilds preserve acceleration by temporarily reordering it into
idle velocity scratch before initializing fixed predictors; immediate reductions,
floating-force calculations and downloads remain valid. Only the simulation
driver passes `discard_acceleration = true`, where a derivative overwrite is
guaranteed before any reader. Low-level
`upload_particles(...; reconstruct_fields = true)` opts into the same shadow
removal without changing other allocation options.
Low-level `upload_particles(...; boundary_only = true)` independently opts into
compact ghost storage. Pass `compact_ghosts = Val(true)` to direct mDBC kernel
launches and `boundary_slots = gpu.BoundarySlot` to a direct updated-mDBC final
step. `RunSimulation` wires these arguments automatically. Integer-count
support constructors cannot infer ghost owners and retain dense boundary state;
use the device-particle constructor for boundary-only Updated mDBC state.
`RunSimulation` handles this automatically. Omitted fields are empty device vectors and
are not reordered or downloaded by default. Explicitly requesting an omitted
field for download, or running a mode without its required buffers, throws an
error instead of returning incomplete data.

Reproduce allocation measurements and focused correctness/output tests from
the repository root:

```bash
julia --project=gpu_version gpu_version/benchmark/memory_buffers.jl
julia --project=gpu_version gpu_version/test/gpu_memory.jl
julia --project=gpu_version gpu_version/test/stationary_predictors.jl
julia --project=gpu_version -t 2,0 gpu_version/test/sorting_shadows.jl
julia --project=gpu_version -t 2,0 gpu_version/benchmark/sorting_shadows.jl
julia --project=gpu_version -t 2,0 gpu_version/benchmark/stationary_predictors.jl
```

#### Boundary-only mDBC memory and performance

Let `N` be all particles, `B` ghost-owning boundaries, `D` the dimension,
`T` the physics type and `TP` the position type. Define
`G = D * (sizeof(TP) + sizeof(T))` and
`U = sizeof(Bool) + 2 * D * sizeof(T)`.
Compared with dense ghost arrays and their sorting copies, boundary-only
storage saves exactly:

* Simple mDBC: `(2N - B) * G - 8N` bytes.
* Updated mDBC: `(2N - B) * G + (N - B) * U - 8N` bytes.

These formulas include both slot-map buffers; the unchanged `4B`-byte
`GhostIndex` cancels. They describe live device buffers, not CUDA allocator-pool
reserves. Host particle storage, cell grids, reductions, floating data and other
compact-buffer optimizations are separate.

For **3D Float32 physics / Float64 positions**, this is **64 bytes per fluid
particle plus 28 per boundary** with Simple mDBC, or **89 bytes per fluid
particle plus 28 per boundary** with Updated mDBC. Thus one million particles
with 10% ghost-owning boundaries save **57.60 MiB** or **79.06 MiB** respectively.
The mDBC auxiliary allocation itself falls from 69.05 to 11.44 MiB (83.4%) for
Simple mDBC, or from 92.89 to 13.83 MiB (85.1%) for Updated mDBC, including maps
and owner indices. These percentages are not whole-solver VRAM savings.

Reproduce a comparison that changes **only boundary storage**, keeping all
other compact-buffer choices identical:

```bash
julia --project=gpu_version -t 2,0 gpu_version/benchmark/boundary_storage.jl
```

The benchmark checks exact particle states and identical step/rebuild/readback
counts, warms both variants, alternates measurement order, and reports paired
solver-time ratios for both stepping schemes. Output writing is excluded;
interval-start rebuilds are forced to include the mapping maintenance cost.

Measured on an **RTX A1000 Laptop GPU**, Julia 1.12.7, Float32 physics /
Float64 positions, graph batches and 15 alternating rounds:

| Case | Particles / ghost owners | Dense live buffers (MiB) | Boundary-only (MiB) | Saved |
| --- | ---: | ---: | ---: | ---: |
| StillWedge2D, Simple mDBC | 3,027 / 580 | 0.5244 | 0.4222 | 19.49% |
| Synthetic 3D cube, Simple mDBC | 33,792 / 1,024 | 7.6932 | 5.6658 | 26.35% |
| Synthetic 3D cube, Updated mDBC | 33,792 / 1,024 | 8.4988 | 5.6902 | 33.05% |

Live buffers include particles, sorting scratch, support arrays and the rebuilt
cell-grid workspace; output, motion, reductions and allocator reserves are
excluded. These savings are incremental to the other compact-buffer options.

| Case | Symplectic paired time ratio | Single-neighbor paired time ratio |
| --- | ---: | ---: |
| StillWedge2D, Simple mDBC | 1.0568 | 0.9608 |
| Synthetic 3D cube, Simple mDBC | 1.0036 | 1.0046 |
| Synthetic 3D cube, Updated mDBC | 1.0085 | 1.0030 |

A ratio below 1 means faster. The 3D medians differed by only **0.3-0.9%**,
with individual paired ratios spanning approximately 0.97-1.04: treat speed as
effectively unchanged, not a demonstrated speedup. The small 2D case was
noisier (approximately 0.84-1.11 across pairs); its medians ranged from 3.9%
faster to 5.7% slower. A reasonable planning estimate is **near-neutral solver
performance**, with a few percent of case/hardware-dependent variation, while
the device-buffer savings are exact. The synthetic cube is a stationary
bottom-wall case, not a representative benchmark of every 3D flow.

The sorting-shadow benchmark isolates only these two destinations, keeping
predictor sharing and all other compact-buffer choices identical. It warms
CUDA graphs, forces an interval-start rebuild, alternates measurement order
over 11 paired rounds, and checks bitwise-identical particle state and matching
step/rebuild/readback counts. On the RTX A1000, the 47,790-particle 2D wedge
had median removed/full solver-time ratios of roughly `0.998`–`1.010` across
repeat runs of both time-stepping schemes; the 3,027-particle case was noisy. This is a confirmed memory saving,
not a demonstrated general speedup.

The stationary-predictor benchmark compares the pre-sharing solver at `7966a05`,
the current solver with full predictors, and scratch sharing in one process.
It warms kernels/graphs, alternates measurement order over 21 rounds, checks
identical particle states and measured step/rebuild/readback counts, and reports
paired-median solver time per step. Output and visualization are excluded.
Cases cover the generated 3,027-particle wedge at `R = 8` with radial
interactions (`user`), the same wedge at `R = 1` (`default`), and the
47,790-particle wedge at `R = 1` (`large`). Pass case names to select them;
set `SPH_PREDICTOR_BASELINE` to compare against a different compatible revision.
Isolated CUDA phases use graph batches targeting 20 ms (capped at 4,096
launches), rather than interpreting individual microsecond launches as a
performance result. Laptop/desktop outliers can still be substantial.

Keeping neighbor reads dense is important: a tested index-mapped predictor
layout saved memory but slowed solver time by roughly 9–19% on the RTX A1000,
with 25–41% slower corrector interactions. Reorder-scratch sharing removes that
per-neighbor indirection without extra accepted-state copies.
In a 21-round scratch-sharing comparison against `7966a05`, paired-median
solver-time ratios were `0.9978` (`user`), `0.9997` (`default`) and `1.0024`
(`large`): effectively baseline speed within measurement noise, rather than a
universal speedup claim. Particle states and measured work counts matched exactly.

### On-demand reciprocal density

The interaction kernel computes `inv(ρᵢ)` once per target particle and
`inv(ρⱼ)` for each accepted neighbor, reusing those scalar values for
continuity, pressure, density diffusion, viscosity and shifting. Reciprocals
always come from the density of the state being evaluated, including
predictor densities and densities corrected by Updated mDBC. There are no
start-state or predictor reciprocal-density vectors and no density-cache
refresh launches. Position/motion preparation remains fused where needed.
Precision, reciprocal arithmetic, pair ordering and physics are unchanged.

Removing the two vectors saves **8 bytes per particle with Float32 physics**
or **16 bytes with Float64 physics**, in both compact and full-buffer modes:
approximately **7.63 MiB** or **15.26 MiB** per million particles.

An RTX A1000 Laptop GPU investigation (Julia 1.12.7, CUDA.jl 6.4.2) found only
a modest benefit from caching. In the symplectic comparisons,
computing reciprocals on demand increased paired-median solver time by about
**0–3% for Float32** and **3–5% for Float64**. Isolated interactions typically
benefited more than the entire solver; preparation costs reduced or erased
that advantage in some cases. Desktop/laptop timing outliers were substantial,
especially for small cases, so these are indicative results, not a guaranteed
speedup or regression. The default favors lower memory use rather than
retaining two arrays for this small measured benefit.

The reproducible benchmark compares the current solver with a pinned
cached-density baseline and an experimental one-vector shared-cache variant.
It checks exact particle states and timestep/rebuild/readback counts, verifies
the exact allocation difference, and measures both isolated interactions
(with and without start-state preparation) and solver intervals. Nine paired,
alternating samples are taken after warmup; kernel samples replay CUDA graphs.
Solver timings include orchestration and rebuilds but not output-file writing.
CSV results are written to a unique temporary path printed by the script, or
to the path supplied with `--output=...`. The cached baseline requires its git
history to be available.

```bash
julia --project=gpu_version gpu_version/benchmark/inverse_density.jl
julia --project=gpu_version gpu_version/benchmark/inverse_density.jl GeneratedWedge DamBreak3D --float64
julia --project=gpu_version gpu_version/benchmark/inverse_density.jl GeneratedWedge DamBreak3D --native-positions
julia --project=gpu_version gpu_version/benchmark/inverse_density.jl StillWedge2D_MDBC MovingSquare --single-neighbor --subdivision=2
```

Low-level callers no longer pass reciprocal vectors to `launch_interactions!`
or `launch_half_step!`; `GPUSupportArrays` no longer contains `InvDensity` or
`InvDensityₙ⁺`. For fused DBC position/motion preparation, use
`launch_prepare_interactions!`. The high-level `RunSimulation` API is unchanged.

### Reducing interaction instruction count

The reference `LinearDensityDiffusion` model propagates the gather loop's
`@inbounds` context to its two ordered particle-type reads. The loop already
validates the target and neighbor ranges; repeating bounds checks inside the
model issued unnecessary integer comparisons, branches and address work for
every accepted pair. `Base.@propagate_inbounds` removes these checks **only for
an inbounds caller**: ordinary standalone calls still throw `BoundsError` for
invalid indices. Pair ordering, arithmetic, precision, neighbor search, and
custom-model handling are unchanged. No new setting or buffer is required.

Measured on 2026-11-10 with Julia 1.12.7, CUDA.jl 6.4.2 and an RTX A1000 Laptop
GPU, against `aa91e13`, using Float32 physics, Float64 positions, symplectic
stepping, `R = 1`, default interaction compiler flags, and no interaction caches:

| Case | Particles | Fewer issued interaction instructions | Median paired solver runtime reduction |
| --- | ---: | ---: | ---: |
| StillWedge 2D mDBC, dp 0.02 | 3,027 | 7.9% | 6.3% |
| DamBreak 3D, dp 0.02 | 17,446 | 6.4% | 6.1% |
| DamBreak 3D, dp 0.0085 | 171,496 | 3.2% | 3.8% |

Instruction counts are the median of three cache-flushed CUPTI
`smsp__inst_issued.sum` samples of the same interaction snapshot after three
output intervals, not a sum over a complete simulation. Whole-solver timings
are separate, unprofiled measurements: two warm runs per variant, then seven
alternating pairs. Timed durations are 0.2 s physical time for the wedge and
0.03 s for each dam-break. Timing covers `RunSimulation`, including upload,
stepping, rebuilds, readbacks and particle-file output; package compilation,
host geometry/allocation, dataset hashing and directory cleanup are excluded.
The small wedge is noisy (paired ratios 0.750--1.154); these measurements are
not universal speed guarantees or claims of memory-bandwidth saturation.

Final positions, velocities, densities, accelerations, accepted times and
step/rebuild/readback counts matched exactly, including separate 0.3 s runs
(638, 1,440 and 3,382 steps respectively). The benchmark also checks all saved
particle coordinates and fields by dataset shape, element type and SHA-256,
along with frame counts and timestamps. Separate strict-arithmetic validation
uses `--strict`; the benchmark fails rather than accepting trajectory drift.

An initially faster preloaded-type specialization was **rejected**. Although
it removed more instructions, changed compiler fusion caused a 5.96 mm maximum
position difference after 0.3 s in the large dam-break. Explicit fused
accumulation repaired the sampled default kernel but did not preserve all
tested specializations. Neither experimental arithmetic change is enabled.

Reproduce the paired run and longer validation from the repository root:

```powershell
julia --project=gpu_version -t 2,0 gpu_version\benchmark\interaction_instructions.jl --long-time=0.3
julia --project=gpu_version -t 2,0 gpu_version\benchmark\interaction_instructions.jl --strict --rounds=3 --time=0.003 --long-time=0.1 --output=gpu_version\benchmark\interaction_instructions_strict.csv
```

Raw evidence: [paired timings](benchmark/interaction_instructions_results.csv),
[instruction counters](benchmark/interaction_instruction_counters.csv),
[saved-dataset validation](benchmark/interaction_instructions_validation.csv),
and [strict validation](benchmark/interaction_instructions_strict.csv).
The regressions in [radial_interactions.jl](test/radial_interactions.jl) cover
2D/3D, Float32/Float64, mixed positions, both compiler arithmetic modes,
multiple lane counts, frozen/updated-mDBC gating and standalone bounds safety.
The wider file currently stops at an unrelated floating-output fixture that
expects `VTKHDF/Steps/Values` at the composite-file root; the same failure was
reproduced with the unchanged `aa91e13` kernels, driver and diffusion models.

#### Experimental preloaded-type follow-up

The rejection above was from the **unchanged-results optimization**, not proof
that the faster formulation is physically wrong. A follow-up now lives in
[preloaded_types.jl](benchmark/preloaded_types.jl), isolated in experimental
kernel/driver modules. It reuses the already-loaded fluid-type predicate but
extracts the reference diffusion formula from the current source, preserving
its pair orientation, hydrostatic correction and reciprocal-density weight.
It does **not** enable radial/symmetric diffusion. The installed solver now
**enables the same optimization by default** for reference linear diffusion.
No example edit is required. Set `GPUPreloadInteractionTypes = false` to restore
the previous type-loading path. It can also be stated explicitly:

```julia
meta = SimulationMetaData{3,Float32}(
    SimulationName = "FastLinearDiffusion", SaveLocation = save,
    GPUPreloadInteractionTypes = true,
)
```

The option applies to both integrators, startup/rebuild derivatives,
predictor/corrector evaluations, and graph/direct execution. It works independently
of `GPUInteractionFastMath`. Changing it between output intervals invalidates
graphs and refreshes the single-neighbor carried derivative. Requested/effective
values appear as `preload_interaction_types` in configuration snapshots and logs.
Other diffusion models, effective radial interactions and variable resolution
report a disabled fallback; the selected diffusion operator is never replaced.
Low-level callers use `launch_interactions!(...; preload_types = Val(true))`.

On the same RTX A1000, relative to the **already optimized** `3473acb` solver:

| Case | Fewer issued interaction instructions | Median paired runtime change |
| --- | ---: | ---: |
| 171,496-particle 3D dam-break | 7.88% | 6.80% less time; faster in all five pairs |
| 3,027-particle 2D mDBC wedge | 8.65% | No convincing speedup; median ratio 1.006 with substantial noise |

The installed public option was separately remeasured on the large 3D case:
five alternating pairs gave **5.82% less whole-solver time** (median paired
ratio 0.942, range 0.839--1.015), with matching work counts. Its 0.1 s
validation completed 1,128 steps with a 0.000600-dx maximum fluid-position
difference. These installed-mode results are in
[timings](benchmark/preloaded_types_installed_timings.csv),
[observables](benchmark/preloaded_types_installed_observables.csv) and
[differences](benchmark/preloaded_types_installed_differences.csv); the longer
table below describes the isolated prototype investigation.

These are incremental gains, not gains against the earlier `aa91e13`.
Whole-solver timing uses two warm runs per variant, then five alternating,
unprofiled pairs with matching step/rebuild/readback counts (339/2/14 for the
0.03 s dam-break; 425/1/21 for the 0.2 s wedge). It includes upload, simulation
and output, but excludes geometry/host allocation, post-run diagnostics and
cleanup. Separate cache-flushed CUPTI snapshots after three output intervals
measure `smsp__inst_issued.sum`, not whole-run instruction counts.

Longer comparisons use four variants: current fast math, preloaded fast math,
current strict interaction arithmetic, and current fast math with **each
initial fluid density increased by one Float32 ULP**. The latter is a
sensitivity control, not a numerically equivalent initial condition. Strict
arithmetic is also a sensitivity control, **not an exact physical solution**.

After 0.6 s in the large dam-break (6,762 steps in every variant), the
fluid-particle differences relative to current fast math were:

| Variant | RMS position difference / dx | 99th percentile / dx | Maximum / dx |
| --- | ---: | ---: | ---: |
| Preloaded types | 0.0733 | 0.213 | 7.267 |
| Strict interactions | 0.0850 | 0.274 | 5.856 |
| One-ULP initial density perturbation | 0.0902 | 0.293 | 7.272 |

Here `dx = 8.5 mm`: the prototype's RMS difference is 0.623 mm, while the
worst particle differs by 61.8 mm. At 0.3 s the prototype reproduces the earlier
5.96 mm maximum difference. This growth is comparable to the rounding
controls, so maximum particle mismatch alone is not evidence that the
optimization changes the modeled physics.

The prototype's final bulk kinetic-energy difference is 0.00195%, its
center-of-mass difference is 1.31 micrometers, and its maximum-x fluid-front
difference is 0.0141 mm. However, the final **ID-matched particle-pressure**
differences reach 3.50 kPa (RMS 53.2 Pa); particles no longer occupy identical
locations, so these are not fixed-location pressure-gauge errors. Through
4 s of the wedge (8,498 steps), the maximum position difference is 0.0245 mm,
versus 0.0243 mm for strict arithmetic and 0.0299 mm for the ULP control.
All runs retain finite states, positive densities, identical particle
IDs/types and fluid mass, and matching work counts. Mass here follows the
unchanged equal particle masses/count, not an independent conservation proof.

Diagnostics cover **every output frame**, not just the final state. Matching
frame numbers correspond to the same requested output deadlines, but their
accepted times can differ; the CSV records this explicitly (maximum absolute
offset below 0.16 microseconds in these runs). No temporal interpolation is
used. The CSVs include density ranges, pressure, fluid momentum, kinetic
energy, center of mass, fluid-front and surface extrema. The front is a
particle-position statistic, not a reconstructed free-surface measurement.

**Assessment:** promising especially in large 3D runs, and now the selected
simulation default, with an
explicit opt-out, rather than a bitwise-equivalence guarantee. These two cases
do not establish physical accuracy for every application.
Validation still needs application-specific tolerances, fixed-location
pressure/force measurements, longer runs, and resolution/timestep convergence
against trusted reference or experimental data. A small bulk difference does
not guarantee acceptable local impact loads.

Reproduce the investigation (the first command runs all four long-run variants):

```powershell
julia --project=gpu_version -t 2,0 gpu_version\benchmark\preloaded_types.jl
julia --project=gpu_version -t 2,0 gpu_version\benchmark\preloaded_types.jl --installed --output-prefix=gpu_version\benchmark\preloaded_types_installed
julia --project=gpu_version -t 2,0 gpu_version\test\preloaded_types.jl
```

`--time=...` sets the validation duration, `--timed-duration=...` the short
paired-run duration, `--rounds=...` the paired repetitions, and
`--output-prefix=...` the CSV prefix. Case substrings select cases;
`--no-controls` omits strict/ULP validation variants. `--installed` exercises
the public metadata option instead of the isolated prototype (the latter uses
the `3473acb` source snapshot). Defaults are 0.6 s
validation for 3D and 4 s for 2D, with output every 0.01 s.

Raw evidence: [timings/work counts](benchmark/preloaded_types_timings.csv),
[frame observables](benchmark/preloaded_types_observables.csv),
[frame differences](benchmark/preloaded_types_differences.csv), and
[instruction counters](benchmark/preloaded_types_counters.csv).
The focused test file covers source-transformation guards,
diagnostic normalization, the ordered diffusion formula for both precisions
and all particle types, fallback models, standalone bounds safety, GPU smoke
runs in strict/fast modes, graph invalidation, and single-neighbor derivative refresh.

### Interaction compiler options

Forced inlining and fast math are independent compiler options, both enabled
by default. To restore the previous strict, unforced compilation, disable
both in the metadata constructor, or disable either one alone:

```julia
meta = SimulationMetaData{2,Float32}(
    SimulationName = "CompilerTuning", SaveLocation = save,
    GPUInteractionAlwaysInline = false,
    GPUInteractionFastMath = false,
)
```

Both default to `true`. The driver applies them to every evaluation of
`interaction_kernel!`, including predictor/corrector stages, startup and
post-rebuild derivatives, either time-stepping scheme, and direct or CUDA-graph
execution. They are reported as `interaction_always_inline` and
`interaction_fastmath` in `effective_configuration(...)`, simulation results
and configuration logs. Changing either setting between `SimulationLoop`
output intervals invalidates captured graphs and refreshes the carried
single-neighbor derivative before the next predictor.
With artificial viscosity, interaction fast math also enables reference
pressure-viscosity force fusion; `effective.force_fusion` reports that choice
independently of the density-diffusion operator.

Inlining does not request fast arithmetic, but performance and exact rounding
still need checking for each specialization. Fast math relaxes floating-point
semantics throughout the compiled interaction kernel and its callees, including
user-supplied viscosity/diffusion models. Depending on precision and compiler
version, it may use approximate division/square roots, reassociate expressions,
flush Float32 subnormals, and optimize away NaN/Inf checks. It is not a
CPU-equivalence or accuracy-preserving switch.

These settings do **not** enable fast math or forced inlining in mDBC
correction, time integration, timestep reduction, motion or floating-body
kernels. In particular, the mDBC finite-value checks and NaN fallbacks retain
their existing compilation semantics. Interaction pressure/reciprocal caches
are still prepared separately without these flags: cached and uncached fast-math
runs need not follow identical trajectories. Avoid global
`julia --math-mode=fast` when relying on strict arithmetic outside interactions.

Low-level callers use the same defaults and can opt out with
`launch_interactions!(...; always_inline = false, fastmath = false)`. No register
limit is imposed: forcing fewer registers can cause spills and reduce
performance. Check paired, warmed, unprofiled **whole-solver** timings with the
same configuration and work counts; isolated interaction improvements are not
solver speedups. Before using fast math in production, compare long-duration
positions, velocities, densities, pressures and adaptive timesteps against the
strict configuration (`GPUInteractionFastMath = false`) and validate the case's physical accuracy.

Focused regressions cover all four flag combinations, device/custom-model
semantics, boundary modes, position/physics precisions, both integrators,
graph/direct equivalence and option changes:

```bash
julia --project=gpu_version -t 2,0 -e 'include("gpu_version/test/effective_configuration.jl"); include("gpu_version/test/radial_interactions.jl")'
```

### Experimental radial interaction arithmetic

`GPURadialInteractions = true` enables an explicitly experimental interaction
specialization; the package default is `false`. With Wendland C2,
`grad(W) = factor * separation`, allowing continuity and linear diffusion
contractions to use scalar dot products and the already-computed squared
distance. Diffusion and viscosity share the reciprocal of `distance^2 + eta^2`.
Zero/artificial/laminar viscosity is evaluated directly from the target
particle's viewpoint instead of converting to and from the CPU pair orientation.
Linear diffusion uses the symmetric volume weight
`m₀ * (ρᵢ⁻¹ + ρⱼ⁻¹) / 2` instead of the reference pair owner's `m₀ * ρⱼ⁻¹`.
It is evaluated directly from the target particle's viewpoint: swapping both
particle roles and the separation reverses the diffusion contribution, so the
two assigned terms are equal and opposite without choosing a canonical owner.
This applies to both linear diffusion models; their existing fluid gating and
hydrostatic correction are unchanged. With SPS, continuity and diffusion use
the radial path while viscosity retains its original tensor arithmetic and pair
ordering. Nonlinear diffusion, custom models and other kernels retain reference
interactions.

Within radial mode, artificial viscosity is combined with the pressure
coefficient before multiplying by the kernel gradient, by default and without
a separate flag. This changes rounding relative to separate vector forces;
see the [measurements and trajectory tradeoff](#default-radial-pressure-viscosity-fusion).

**Symmetrizing this density weight changes the diffusion operator, not just its
floating-point evaluation.** It agrees with the old weight at equal densities
and averages the two possible oriented weights otherwise. Validate the modified
operator for the intended simulation; it is not a reference-equivalent speedup.
The default-off path retains the original oriented diffusion.

The option does not change precision, physics parameters, the timestep scheme,
neighbor selection, boundary forces, shifting or output fields. It introduces
no extra device arrays or per-step launches with a fixed interaction mode. The host selects a `Val`-specialized
kernel, so default-off runs retain the reference density-diffusion operator. Changing the option
between timestep intervals invalidates cached graphs and refreshes the carried
derivative when using single-neighbor stepping. mDBC interpolation is
unchanged, including Updated mDBC boundary activation and tangential velocity.
Direct kernel callers can use `launch_interactions!(...; radial = Val(true))`.

`GPUScalarSPSViscosity = true` is a separate second stage for `LaminarSPS`.
It contracts the existing stress tensors using the rank-one identities
`(u * g') * g = u * dot(g, g)` and
`sum(abs2, u * g') = dot(u, u) * dot(g, g)`. Shear and isotropic stress terms
remain present; the force is not assumed radial. The original laminar term,
SPS coefficients and CPU pair orientation are preserved. There is no direct
pair-order simplification or changed turbulence closure. This option has its
own graph-cache invalidation and introduces no extra device buffers or launches.

The stages are independently selectable:

```julia
# Stage one: radial continuity/diffusion, original SPS viscosity.
meta.GPURadialInteractions = true
meta.GPUScalarSPSViscosity = false

# Stage two only: original continuity/diffusion, rank-one SPS stress.
meta.GPURadialInteractions = false
meta.GPUScalarSPSViscosity = true
```

Both flags default to `false`; the existing solver remains the reference.
Direct kernel callers select the second stage with `scalar_sps = Val(true)`.
Both options warn explicitly and need case-specific accuracy/convergence
validation. Radial diffusion changes its density weighting; scalar SPS only
reassociates the existing closure. The default kernels and custom viscosity
models are unchanged.

#### SPS measurements

Measured on 2026-10-11, before radial DDT symmetrization, with Julia 1.12.7 and an RTX A1000 Laptop GPU. Five warmed
rounds alternated baseline, reference, radial-only, scalar-SPS-only and both
stages. Complete wall time includes input preparation, upload, graph construction,
simulation, logging, particle/grid output and file closing. Output verification
and Julia/package loading are excluded.

These are historical measurements of the earlier oriented radial DDT.
Radial-enabled rows do not measure the new symmetric diffusion operator.
Scalar-SPS-only/reference rows keep radial mode off and retain reference DDT.

| SPS workload | Reference total | Scalar SPS total | Median paired time reduction |
| --- | ---: | ---: | ---: |
| 171,496-particle 3D dam-break geometry, **SPS on both sides**, 0.03 s simulated | 18.222 s | 3.833 s | **79.0%** |
| 128,775-particle MovingSquare with its native SPS/shifting, 0.15 s simulated | 1.106 s | 1.073 s | 4.8% |

The 3D case is an explicitly labeled viscosity override, not a comparison of
SPS against artificial viscosity. Both variants took 339 steps with identical
settings. Scalar-SPS-only/reference ratios ranged from 0.208 to 0.222; the
unchanged baseline/reference ratio was 1.003. Radial continuity/diffusion alone
was about 1.1% slower in this SPS case, so the gain comes from the separate
stress contraction, not stage one. The native 2D timing was noisier; combining
both stages measured 7.5% less total time, but individual rounds regressed.
Do not infer a universal 79% speedup from these results.

**These are arithmetic performance measurements, not a claim of identical
long-run physics.** A single longer 0.3 s SPS 3D comparison retained 3,385 steps
on both sides and took 196.905 s reference versus 39.997 s scalar SPS, but final
positions differed by up to **0.0174 m** (2.05 spacings), RMS 0.0289 spacings.
Maximum velocity/density differences were 0.264 m/s and 6.03 kg/m^3. For the
moving/shifting case at 0.5 s, position differences reached **0.930 m**, velocity
6.36 m/s and density 87.6 kg/m^3. Thus the latter does **not** establish equivalent
trajectories. Use both experimental flags only after case-specific accuracy
and convergence checks. The baseline/default-off outputs remained bitwise equal,
and the small default-off StillWedge comparison was within timing noise.

Reproduce the separate-stage comparison:

```bash
# Same 3D geometry and SPS model for all variants; assert >=5% total gain:
julia --project=. -t 4,0 benchmark/radial_interactions.jl --time 0.03 --long-time 0.3 --viscosity laminar-sps --scalar-sps --assert-min-reduction 0.05 --output benchmark/sps_interactions_3d_results.csv DamBreak3D_dp0.0085
# Native SPS/shifting case:
julia --project=. -t 4,0 benchmark/radial_interactions.jl --time 0.15 --long-time 0.5 --scalar-sps --output benchmark/sps_interactions_moving_results.csv MovingSquare2D_dp0.02
```

With `--scalar-sps`, the speed assertion checks scalar SPS alone and the
long-run comparison uses that same option without radial continuity/diffusion.
`--assert-max-position-dx` independently rejects excessive position differences.
Raw results: [3D SPS](benchmark/sps_interactions_3d_results.csv),
[MovingSquare SPS](benchmark/sps_interactions_moving_results.csv) and
[small default control](benchmark/sps_small_default_results.csv).

#### Historical radial measurements (before symmetric DDT)

The following comparisons used the earlier oriented radial diffusion, which
only reassociated the reference formula. They do not establish the performance
or accuracy of the new symmetric density weighting.

**Mathematical equivalence is not validated trajectory equivalence.** The
reassociated products change rounding and FMA opportunities. Five warmed
171,496-particle 3D dam-break comparisons on an RTX A1000 Laptop GPU measured
about **12.4% less complete runtime** at 0.03 seconds simulated: median
reference 3.194 s versus radial 2.800 s. These timings include preparation,
upload, stepping, logging, particle/grid output and closing, excluding warmup
and result verification. The step loop decreased about 11.5%; startup noise
affects these short whole-run timings. A separate three-round threshold
recheck measured about 6.1% less total time, so the observed gain is not a
universal 12.4%. All runs took 339 steps with tiny
early position differences (about `1e-7 m`).

However, at 0.3 seconds the maximum position difference reached about **0.79
particle spacings**, and at the full 1.6 seconds it reached **1.83 m** for a few
particles, with RMS about **5.46 particle spacings**. Full-run maximum velocity
and density differences were about **5.94 m/s** and **6.24 kg/m^3**; exported
densities differed by up to **46.4 kg/m^3** during the run. Both versions remained
finite and took 18,056 steps, but this does **not** establish equivalent physical
results. **Do not treat this as a validated production speedup for that case.**
Opting in emits an explicit warning; accuracy and convergence need independent
case-specific validation. Small default-off StillWedge runs matched the baseline
bitwise, including output; paired default timings were within roughly 1% of
the baseline in the measured repeats.

From `gpu_version/`, reproduce the short performance measurement or examine a
longer trajectory:

```bash
julia --project=. -t 4,0 benchmark/radial_interactions.jl --time 0.03 --assert-min-reduction 0.05 DamBreak3D_dp0.0085
julia --project=. -t 4,0 benchmark/radial_interactions.jl --time 0.03 --long-time 1.6 DamBreak3D_dp0.0085
```

`--assert-max-position-dx <limit>` optionally enforces a maximum position
difference in units of particle spacing. A speed assertion alone is not an
accuracy check. For example, `--long-time 1.6 --assert-max-position-dx 0.1`
rejects the measured full-duration result rather than treating finite output
as success. Long-run verification reads particle frames and hashes grid datasets
in bounded chunks, rather than holding all output in RAM.

The baseline is `911a76c`, with unchanged physics/input helpers and dependencies
shared. Raw measurements are in
[radial_interactions_full_duration.csv](benchmark/radial_interactions_full_duration.csv)
and [radial_small_default_results.csv](benchmark/radial_small_default_results.csv).
Pair-level algebra, graph/fallback behavior and boundary tests run with:

```bash
julia --project=. -t 4,0 test/radial_interactions.jl
```

## Live WebGPU Visualization

`SPHExampleGPU` includes an opt-in, browser-based **WebGPU** live visualization
application ([LiveViewer.jl](src/LiveViewer.jl) and [web/](web/)) for inspecting
2D and 3D particle fields, occupied SPH search cells, damping/flow zones,
floating-body telemetry, real-time solver trends, and full simulation metadata
while a CUDA simulation runs — without adding external Julia or Node.js
dependencies.

### Usage

Create a `LiveViewer` server and pass it to `RunSimulation` via `SimLiveViewer`:

```julia
using SPHExampleGPU

viewer = LiveViewer(; port = 8088, open_browser = true, max_fps = 20.0)
result = RunSimulation(
    SimGeometry = SimulationGeometry,
    SimMetaData = SimMetaData,
    SimConstants = SimConstants,
    SimKernel = SimKernel,
    SimLogger = SimLogger,
    SimParticles = SimParticles,
    SimViscosity = SimViscosity,
    SimDensityDiffusion = SimDensityDiffusion,
    SimTimeStepping = SymplecticTimeStepping(),
    SimLiveViewer = viewer,
)
# `keep_alive = true` (default) leaves the viewer open for post-run inspection
# or sequential runs in the same browser tab. Call `close(viewer)` when done.
close(viewer)
```

Or run the bundled interactive 3D / 2D demo from the repository root:

```bash
julia --project=gpu_version -t 1,1 gpu_version/example/LiveViewerDemo.jl
# 2D mDBC dam break:
SPH_LIVE_CASE=2d julia --project=gpu_version -t 1,1 gpu_version/example/LiveViewerDemo.jl
```

To visualize **any** example or SPHERIC validation case live without editing
code, set `SPH_LIVE_VIEWER=true` (or call `enable_live_viewer!()` in the REPL):

```bash
SPH_LIVE_VIEWER=true julia --project=gpu_version "gpu_version/validation cases/spheric_test_22/TaylorGreenVortex.jl"
SPH_LIVE_VIEWER=true julia --project=gpu_version gpu_version/example/VResolutionDamBreak2d.jl
```

To inspect an existing `.vtkhdf` result file offline (or upload/drag-and-drop
any `.vtkhdf` in the browser via **Open `.vtkhdf`**):

```julia
viewer = open_vtkhdf_viewer("gpu_version/output/my_run/Result.vtkhdf")
```

### Save snapshots and animations

**Save Snap** downloads a PNG of the displayed simulation or the entire
sweep grid. **Save Animation** exports all saved frames from start to finish
as a 30 fps VP8 WebM. In sweeps, each shared timeline position produces one
video frame. Simulation time appears in each tile. Playback speed therefore
depends on the output interval. Cancel during export to discard the video
and return to the original frame.

Open the viewer on localhost in a WebCodecs-capable browser such as Chrome
or Edge. The export includes particle rendering, canvas probe overlays and
run labels. Browser controls and separate measurement drawers are excluded.
Output follows the viewport layout, scaled to at most 4096 pixels per side.
Long exports keep compressed video in browser memory until download.

During live streaming, **Save Animation** starts real-time WebM recording.
Click **Stop Rec** to download what you recorded. Open the saved VTKHDF
file for a complete animation including frames from before recording began.

### Compare a parameter sweep

In the browser, open **Case Builder → General → Parameter sweep**. Choose
a parameter, enter comma-separated values and click **Run sweep**. For example,
use the 2D dam break with artificial viscosity α set to `0.01, 0.02, 0.05`.
The top bar shows the current run. **Cancel simulation** stops the queue.
Click **Compare** under the sweep controls to view saved runs together.
Completed runs remain available after cancellation and after restarting Julia.

Check **Use all available GPUs** to distribute independent cases across
CUDA devices. Start Julia with at least one compute thread per GPU, for
example `julia --project=. -t 2,1` for two GPUs from the GPU package directory.
Each device takes one value at a time and picks up the next queued value
when free. With one visible device, runs remain sequential. Live preview
and pause follow the first worker. Cancel from Case Builder to stop the whole
queue. The comparison preserves input order and `sweep.json` records the CUDA
device index for each run. Leave **Dual-GPU** off for this mode. To split
each individual simulation over two devices instead, use **Dual-GPU** with
sequential sweeps.

Browser sweeps always write single-file results to a fresh folder under
`gpu_version/output/sweeps`, independently of the single-run save location.
Choose **Delete comparison** in a saved comparison or **Delete** beside it
in the builder's sweep list. Confirming permanently removes that folder,
including every run and its data, and closes its viewer sessions. Finish
or cancel an active sweep first. Comparisons opened from external files
have no delete button.
**Run in LiveViewer** still launches one case with the ordinary settings.
**Group** and **Vary** list the scalar fields in the current case, including
individual array components. Select the corresponding model or configure
motion first so its fields are present and active. Example sweeps include

| Group | Vary | Values |
|---|---|---|
| Shape 2 · WaterColumn | width | `0.3, 0.6, 0.9` |
| constants | gamma | `5, 6, 7` |
| kernel | type | `WendlandC2, CubicSpline` |
| gpu | useGraph | `true, false` |

Click **+ Add parameter** to combine fields. Each row takes at least two
comma-separated values. For example, two water column widths `0.3, 0.6`
and three viscosity alpha values `0.01, 0.02, 0.03` give **2 × 3 = 6 runs**.
The count updates before launch. The last row varies fastest, so the first
three tiles show the three viscosities at width 0.3. Each tile lists its
combination and the saved index records all parameter values for that run.
Use **Remove** to drop a row.

Use the solver's exact option names for text choices. Names, IDs, file paths
and the single-file export setting are reserved. Solver and geometry
constraints still apply to every combination. Choose compatible settings
that are active across all runs.

#### Julia API

From the GPU package directory, run the three-viscosity dam-break example with
`julia --project=. -t 1,1 example/ParameterSweep.jl`. Keep the terminal open
while viewing. In the Julia REPL you can choose your own values.

```julia
include("example/ParameterSweep.jl")
sweep = run_parameter_sweep(dam_break_case, "α", [0.01, 0.02, 0.05])
println(sweep.url)
println(sweep.runs)  # ordered labels and output paths
close(sweep.viewer)  # when finished
```

For your own case, define a function taking the parameter value and a fresh
output directory. Build fresh particles and settings for each call. Set
`SaveLocation` to that directory, `ExportSingleVTKHDF = true` and
`VisualizeInLiveViewer = false`. Run the simulation and return its metadata
or the completed VTKHDF path. Runs execute sequentially and the grid opens
after the last run. Pass `output_dir` to change the parent folder or
`open_browser = false` to open `sweep.url` manually.

Play or scrub the shared timeline to show the nearest saved frame in each
tile. Each tile reports its own time and holds its last frame after it ends.
Choose **Point probe** and click, or **Line profile** and drag inside any
tile. **Apply probes to all runs** is on by default. It shares the physical
coordinates across tiles even when the cameras differ. Each run samples
its own particles at its displayed time. Line edits, graph properties and
deletions propagate while sharing is on. Turn it off to work locally.
Turning it back on leaves existing local probes alone until edited.
**Clear all probes** clears interactive probes across the grid.

**Recorded measurements** opens the saved measurement histories in each
tile. Seeking on a graph moves the shared timeline. Interactive probes last
for the current page and do not modify saved files or recorded histories.
Enable **Link views** to match the last camera you moved (initially the first
tile). Pan, zoom or orbit in any tile to update the others. **Fit all** uses
the combined bounds when linked and fits each run independently otherwise.
Unlink to keep the current framing and explore one tile. Mixed 2D and 3D
runs share the X/Y center and scale. Orbit applies to 3D views only.
Probe sharing has its own toggle and color scales stay independent.

Use **Inspect** for the full viewer, including measurements.
Each tile uses a WebGPU renderer, so large
sweeps may need to be viewed in subsets.

The printed sweep folder contains one directory per run and a `sweep.json`
index updated after each successful run. Keep these together. After closing
the server the URL expires, but the data stays on disk.

```julia
replay = open_sweep_viewer("output/sweep-XXXXXX")  # use your saved folder
subset = open_sweep_viewer(replay.runs[1:2]; port = 0)
close(subset.viewer)
close(replay.viewer)
```

You can also pass a vector of `"label" => "path/to/result.vtkhdf"` pairs.
Run the CUDA regression with `julia --project=. -t 1,1 test/parameter_sweep.jl`.

### Automatically open a completed simulation

To **automatically open the full simulation** in `LiveViewer` after
`RunSimulation` finishes (so every saved output frame and physical data point
can be inspected at full fidelity without live-streaming during the run), set
`VisualizeInLiveViewer = true` on `SimulationMetaData` (requires
`ExportSingleVTKHDF = true`, the default):

```julia
SimMetaData = SimulationMetaData{Dimensions, FloatType}(
    SimulationName = "MyCase",
    SaveLocation = "./output/MyCase",
    SimulationTime = 1.0,
    VisualizeInParaview = false,
    VisualizeInLiveViewer = true,
)
```

You can also invoke `AutoOpenLiveViewer(SimMetaData)` directly. When run from
a non-interactive terminal script, `AutoOpenLiveViewer` keeps the local HTTP
server alive at script exit until you press Enter.

The Case Builder and Live Viewer use Δx for particle spacing, h for smoothing
length, H for support radius, ρ₀ for reference density, and c₀ for sound speed.
Saved cases and exported Julia scripts retain their original parameter names.

To launch the interactive **Case Builder GUI** for drawing geometries on a grid,
previewing exact Julia particle discretization, configuring parameters,
exporting validation-case-style `.jl` scripts, and running directly into the
live WebGPU viewer:

```julia
viewer = launch_case_builder() # opens http://127.0.0.1:8088/builder.html
```

### Zero-slowdown design

- **No extra CUDA work:** `LiveViewer` taps frames already copied to host memory
  by the solver's asynchronous `OutputDownload` collector — adding zero extra
  CUDA kernels, zero extra device synchronizations, and zero extra PCIe transfers.
- **Wait-free triple-buffered binary mailbox:** Particle records are packed once
  into pre-allocated 32-byte little-endian `SPHV` structs matching WGSL
  `struct Particle` (zero per-frame heap allocations, zero JS parsing, direct
  `device.queue.writeBuffer` upload). If the browser or network falls behind,
  intermediate frames are dropped in the mailbox rather than stalling the solver
  or HDF5 writer. When no browser tab is connected, the per-frame check is a
  single atomic integer load.
- **Zero idle WebGPU usage & iGPU offload:** The browser renders strictly on
  demand (only when a new frame arrives or you interact with the camera/UI) and
  requests the integrated GPU by default. In Case Builder, open **GPU → LiveViewer
  rendering → Preferred GPU** and select **Dedicated (high performance)** before
  opening a viewer or sweep. For an open viewer, use **Preferred GPU** in
  **Zero-Slowdown Budget**. The browser remembers the choice for this server
  address and port. Check the adapter badge for the actual WebGPU adapter.
  The browser may choose the same GPU for both preferences. Switching clears
  GPU frame caches and leaves CUDA device selection unchanged.
  Controls in the **Zero-Slowdown Budget** panel let you adjust render cadence
  (`On New Frame`, `10/20/60 Hz`, or `Telemetry Only`), server push rate
  (`5–60 Hz`), and preview particle striding live.

### Visualization & telemetry features

- **WebGPU 3D sphere impostors & 2D shaded discs** (4× MSAA, analytical sphere
  normals with `@builtin(frag_depth)` depth sorting in 3D, Z-up 3D orbit/pan/zoom
  and Y-up 2D orthographic pan/zoom).
- **GPU-evaluated fields & colormaps:** Speed `‖v‖`, exact Tait/mDBC Pressure
  `P` (or direct per-particle PPE Pressure `P` via `FIELD_DIRECT_PRESSURE` for
  `ISPHTimeStepping` live runs and `.vtkhdf` replay), Density `ρ`, velocity
  components, elevation, `ParticleType`, `GroupMarker`, Acceleration `‖a‖`, and
  **Free Surface (ISPH)** (`FIELD_FREE_SURFACE`, `0` = interior, `1` = free
  surface `p = 0`, `2` = outlet Dirichlet — supporting both `:kernel_sum` and
  two-step Marrone 2010 / Lind 2012 `:geometric` `λ_min` + cone-umbrella
  detection) across 6 colormaps (`Turbo`, `Ocean`, `Viridis`, `Plasma`,
  `Cool-Warm`, `Inferno`) with continuous or manual color ranging.
- **Cutaway & overlays:** Solid / Bayer-dithered Ghost / Hidden walls, per-type
  visibility toggles, 3D/2D axis slice box, domain bounds & reference grid,
  damping/uniform-flow boxes & cylinders, periodic boundary indicators,
  floating-body centers & velocity vectors, and opt-in live instanced occupied
  SPH cell-grid wireframes (`ExportGridCells = true`).
- **Physical SPH Kernel Mouse Probe (`K`):** Move the mouse across 2D or 3D
  fluid domains to evaluate Shepard-normalized physical fields using the exact
  simulation kernel (`WendlandC2` or `CubicSpline`, smoothing length `h`,
  support radius `H`, periodic wrapping) — showing interpolated pressure `P`,
  density `ρ`, velocity `v`, kernel completeness `C(x)` (Interior / Free Surface
  / Air), divergence `∇·v`, vorticity `ω`, and neighbor count `N_nbr`, with a
  live support-radius reticle and click-to-pin probes.
- **Measurement Points & Full-Simulation Graphs (`M`):** Displays all
  `PressureProbes`, `VelocityProbes`, `WaterColumnProbes`, and `FreeSurface`
  locations with live projected labels on the viewport and a resizable
  interactive multi-series chart drawer covering the entire simulation history
  (probe toggles, hover readout, synced timeline cursor, click-to-seek, summary
  statistics, and CSV export) — works for live runs, late-joining browsers, and
  replayed `.vtkhdf` files.
- **Full `.vtkhdf` Upload & VCR Replay:** Upload `.vtkhdf` files via drag-and-drop
  or the **Open `.vtkhdf`** modal (streamed to disk for multi-hundred-MB runs),
  browse local workspace results, or open directly via `open_vtkhdf_viewer(path)`
  with full-range scrubbing, Play/Pause, speed control (`0.25×`–`Max`), loop,
  LRU frame caching, and full measurement/probe integration.
- **Interactive GUI Case Builder (`/builder.html` / `launch_case_builder()`):**
  Under **ISPH (PPE) Parameters**, choose **Internal** for closed flows
  (surface detection off, Neumann walls, shifting strength 0.5) or **Free-surface**
  for dam breaks and sloshing (geometric detection, Adami walls, shifting
  strength 0.2). **Free-surface** enables `density_invariant` to limit volume
  drift, as in `example/Periodicity2d.jl`. **Internal** disables it.
  Both buttons preserve PCG settings and leave the fields editable.
  Draw rectangles, polygons, thick polyline walls, circles, and measurement
  probes on a snap-to-grid metric canvas. With **Wall (W)**, place at least
  three corners and click the first corner to close the loop. Press Enter
  or double-click to finish an open wall.
  Inspect real-time Julia particle
  discretization (`PolygonDrawing` + `ParticleGenerator`), hydrostatic pressure,
  mDBC ghost normals (with per-shape `auto`/`both`/`inward`/`outward`/`left`/`right`
  direction control), and estimated GPU VRAM; configure all physics, kernel,
  boundary, shifting, time-stepping (including `ISPHTimeStepping` PPE controls),
  and GPU parameters; export clean
  validation-case-style `.jl` scripts; or launch simulations directly on the GPU
  into LiveViewer.
  - Click **Back to Case Builder** in Live Viewer to reopen the editable
    setup for the latest builder run on that viewer, even after cancellation
    or completion. The viewer keeps the original setup in memory until a
    new run replaces it or the viewer is discarded. Returning leaves a
    running simulation alone. Edits apply to your next launch.
    Switching via **Live Viewer** in the same tab also preserves unsent
    edits, undo history, selection, cameras, ruler and sweep inputs in
    browser session storage. If browser storage is full or disabled, the
    builder keeps the tab open so you can open the viewer separately.
    A standalone Julia simulation or saved particle file does not supply
    an editable builder setup. Referenced STL files must remain available.
  - Choose **+ Import .STL** or load **3D Dam Break with STL Boat Hull** to
    inspect the mesh before discretization. Import switches a 2D case to 3D.
    Under **STL mesh**, choose **Shaded surface**, **Wireframe** or **Hidden**.
    The preview follows the mesh scale, rotation and translation in plan,
    elevation and orbit views. Hiding it leaves simulation geometry unchanged.
  - Choose **Select (V)** and click a region or probe in plan, elevation or
    3D orbit view to open **Properties**. Drag in orbit view to rotate the
    camera. Use the region or probe list to select obscured objects.
    Edit the region name, Type, group marker, sampling, dimensions and
    applicable boundary, hydrostatic, motion or floating settings. Probes
    expose their measurement type and coordinates. Click empty space to
    return to the previous settings tab.
  - **Parametric Geometry** links dimensions and probe positions to named
    values. In **General → Parametric Geometry**, click **Example** or enter
    one definition per line, then click **Apply Parameters** (Ctrl+Enter).

    ```text
    L = 2
    H = 1
    WaterDepth = 0.4H
    WallThickness = 4Δx
    ```

    Select a rectangle and enter `0.3L` for Width and `WaterDepth` for Height
    in **Properties**. Use `WallThickness` on a wall or `0.75L` for a probe's
    X coordinate. Changing L to 2.5 and applying updates the width to 0.75 m
    and the probe position to 1.875 m. The existing spacing control supplies
    both `Δx` and `dx`. Changing it to 0.025 m sets the wall thickness to 0.1 m.
    The particle preview follows the Auto-Discretize setting.
  - Choose **Color Particles → Kernel Completeness** to inspect the initial
    particle layout. Hover in X-Y for a particle's value. The legend reports
    the minimum, mean and maximum for previewed fluid particles.
    The fixed scale marks values near 1 in teal. Lower values are expected
    at free surfaces. Check unexpected low values inside the fluid for gaps
    and high values for overlapping regions.
    Each sample uses Cᵢ = ∑ⱼ (ρ₀ Δxᴰ / ρⱼ) Wᵢⱼ with the selected kernel,
    initial densities and periodicity. The sum includes self and all real
    neighbours, including walls, even when the preview skips particles for
    display. It excludes mDBC ghost markers. This optional calculation uses
    the existing preview limits and does not change the simulation.

    Rectangle, circle and regular polygon drawing fields also accept formulas.
    Properties supports coordinates, polygon and wall vertices, dimensions,
    rotation angles, Z limits, offsets, water levels, STL scale and translation,
    and probe coordinates and support radius. Enter a number to unlink a field.
    Dragging or transforming geometry unlinks changed fields. Converting a shape
    to a polygon drops formulas for fields that no longer exist. Undo restores
    the previous values and links.

    Names are case-sensitive. Use metres for lengths and degrees for angle
    fields. Expressions support parentheses, `+ - * / ^`, implicit multiplication
    such as `4Δx`, `π` or `pi`, `sqrt`, `abs`, `min`, `max`, `floor`, `ceil`,
    `round` and `sin`, `cos`, `tan` (radians). Forward references are allowed.
    Circular references, unknown names and invalid results leave the applied
    geometry unchanged. **Revert Edits** discards unapplied definitions.
    Save or export case JSON to keep formulas. Julia export uses the current
    numerical values. Parameter sweeps operate on the resolved numeric snapshot,
    so sweep axes do not re-evaluate formulas for each run.
  - In plan view, enter optional dimensions under the drawing tools before
    placing a shape. Blank fields follow the pointer. Positive lengths in
    metres override snapping. Angles are in degrees counterclockwise from +X.
    Rectangles rotate about their lower-left anchor. For polygons and walls,
    change the length or angle before placing each successive vertex, then
    press Enter to finish. The canvas shows segment length and angle while
    drawing. Ghost normals dim during edits and return at full opacity in Select.
  - Choose **Construction Line (J)** and drag in X-Y to create an infinite
    guide. Leave **Angle θ** blank for free direction or enter degrees from
    +X (0 horizontal, 90 vertical). Drawing snaps to visible lines, their
    anchors and intersections. Hold Alt to bypass snapping or uncheck
    **Show & Snap to Construction Lines** to hide all guides. Select a line
    in the tool's list and click **Delete Line** to remove it. Guides support
    undo and redo, stay in the saved case and generate no particles.
  - Select a region, group or probe and open **Properties → Construction
    Line Transform**. Choose a visible reference line and click **Apply
    Transform** after entering the angle or signed distance. Undo restores
    the whole selection. As with other manual edits, changing a linked
    dimension detaches its formula.
    - **Rotate in X-Y About Anchor** pivots around the square at the start
      of the line. Positive angles turn counterclockwise.
    - **Rotate About Line in 3D** uses the entire line at **Axis Z** as
      the rotation axis. Point your right thumb from the anchor toward the
      drag endpoint to find the positive rotation direction. This works
      with STL meshes and point probes. Vertical extrusions and water
      columns cannot tilt.
    - **Mirror Across Line** reflects planar shapes and probes, including
      polygon holes and the side of polyline walls. STL reflection is unavailable.
    - Move **Along** or **Perpendicular** to the line. Positive distances
      follow the drawing direction or move to its left, respectively.
  - Open **Scene** for layers, geometry locks, local refinement, damping
    and motion playback. These settings are saved with the builder case.
    - **Layers & Geometry Locks** lets you name layers and assign regions
      with each region's dropdown. Hide or lock individual regions or an
      entire layer. Hidden regions still contribute to particle generation,
      neighbour support and simulation. Locked regions remain visible and
      can serve as snap references. Removing a layer returns its regions to
      Default. Layer order does not change particle sampling priority.
    - **Paint Refinement** draws a stationary X-Y rectangle. Choose 2×, 3×
      or 4× finer spacing per level. Try **2D Dam Break · Local Refinement**
      first. Nested 2D boxes require clearance for the child buffer and
      one parent support radius. Remove the innermost box first. In 3D,
      specify Z bounds for one box. The canvas shows the coarse particles
      and box outlines. Fine geometry is resampled and cropped with support
      margins at launch and export, subject to the builder lattice budget.
      The exported script uses the package's Case Builder refinement helper.
    - The refinement editor supports nonperiodic, single-GPU, fixed-wall
      and fluid cases without probes, joints or inlets. Use Wendland C2,
      No Shifting, cell subdivision 1, timestep diagnostics off and tensile
      instability control off. Choose NoMDBC or SimpleMDBC with Symplectic
      or Single Neighbor in 2D. Use UpdatedMDBC and Symplectic in 3D.
    - **Draw Damping Ramp** sets the two planes of a native `DampingZone`.
      Drag from zero absorption to full strength. The ramp spans the
      transverse plane, including depth in 3D. Set the rate in s⁻¹ and
      the distance beyond the second plane in metres. Use **Set Rate &
      Limit** to update an existing ramp. Press Escape to cancel drawing.
    - **Motion Timeline** edits start times and durations for physical
      linear and prescribed motion, including wave paddles. Enable particles
      and discretize first. Drag the time slider or play at ¼× to 2×.
      The preview samples 601 poses over the simulation duration and moves
      displayed particles and ghost markers. Fluid and floating bodies stay
      at their initial positions. Reset returns to the drawing view. Use
      shorter case durations to inspect very fast motions.
  - Choose **2D Wave Paddle · Regular Waves** for a piston, sloping beach
    and three wave gauges. For existing geometry select a **Moving** region
    and choose **Moving Body Control → Wave Paddle Generator**. The original
    wave-tank starter retains its constant-speed piston.
    - Enter crest-to-trough wave height H, period T, still-water depth h and
      the initial piston direction (±X in 2D, ±X or ±Y in 3D). The generator
      solves ω² = g k tanh(kh) with the case gravity. First order uses the
      fundamental. Second order adds the second harmonic from
      [Pelamis2d.jl](example/Pelamis2d.jl).
    - Start, duration and ramp are in seconds. A half-cosine ramp of the
      specified length applies at both ends. Use a positive ramp to return
      smoothly to rest. With zero ramp the final displacement is held.
    - The preview plots signed paddle displacement along the chosen direction
      for up to five periods and reports wavelength and harmonic amplitudes.
      Check clearance on both sides of the piston. Measure the resulting
      surface elevation with gauges to verify the target wave height.
    - Live runs and Julia exports use `piston_wave_trajectory`, a cubic
      displacement table with analytic velocity samples at least 200 times
      per period. A single motion supports up to 5,000 periods.
  - Open **Joints** to connect floating groups. Choose **Body A**, select
    another floating group or **Fixed World** for **Body B**, then click
    **Add Joint**. Select an existing joint to update or delete it.
    **Pick Anchor in X-Y** uses drawing snaps. Copying a construction line
    sets the anchor and any editable direction once. Set Z separately in 3D.
    The X-Y preview labels saved anchors while the Joints tab is open.
    Use **Preview 2D Joint**, then drag in X-Y to swing Body A around the
    anchor or slide it along the guide. The outline shows one allowed
    motion with Body B held fixed. Press Escape to return to editing.
    - **Hinge** allows rotation about the anchor and optional torsional
      stiffness and damping. Enter the rest angle in radians.
    - **Ball** keeps the two attachment points together and allows free rotation.
    - **Sliding Guide** constrains a body to a fixed line. In 2D, enable
      **Lock Rotation** for a prismatic guide. An optional separate attachment
      uses initial world coordinates.
    - **Pulley** couples two 2D shaft angles by a signed ratio. Add each
      shaft's world hinge separately.
    - Use nonperiodic, single-GPU Symplectic or Single Neighbor cases.
      For individual locks or prescribed velocities, open **Body Constraints**.
      Set all bodies to **Free** before using native joints. The editor uses
      X-Y for 2D and maps positions to the native solver's (x, 0, y) coordinates.
      Joint settings apply to live runs, tuning and exported Julia scripts.
  - Enable **Snap Drawing to Geometry** for vertices, midpoints, straight-edge
    intersections, perpendicular projections from the current drawing anchor,
    circle centers and edges, and visible probes. Hold Alt to bypass snapping.
    Grid snapping remains the fallback when enabled.
  - In **Select (V)**, drag from empty plan space to select fully enclosed
    regions. Shift-drag adds regions. Shift-click toggles a region in the plan
    or list. Drag a selected region to move the group. Delete removes it.
  - Choose **Union**, **Difference** or **Intersection** in **Properties**
    for selected rectangles, circles and polygons. The first listed region
    supplies the result's properties and is the starting shape for Difference.
    Select it first, then Shift-click the cutters. Box selection uses region
    priority order. Operations replace the inputs with editable polygons,
    preserving holes and splitting disconnected pieces into separate regions.
    Circles use their preview segments. Extrusions must share the same Z range.
    Empty results leave the inputs unchanged. Ctrl+Z reverses an operation.
    The browser uses the bundled polygon-clipping 0.15.7 library offline
    (licenses in `web/vendor/`).
  - Choose **Measure (D) → Measure Snap → Geometry + Grid** in plan view.
    Drag between endpoints. Within 9 screen pixels, vertices, midpoints,
    centers and visible probes take priority over edges and circles. Elsewhere
    the tool follows **Snap to Grid** and its spacing. Choose **Geometry Only**
    or **Free** to ignore the grid. Hold Alt to bypass snapping for an endpoint.
    The ruler stays visible until you measure again or leave the tool.
  - Use **Import CAD Mesh** to open an STL or triangulated OBJ in the 3D
    viewport. OBJ triangles are converted to STL for the existing mesh
    workflow. For STEP or IGES models, export an STL from your CAD program
    first. LiveBuilder applies explicit unit declarations such as `units=mm`
    in an STL header or early OBJ comment. Check **Scale** in Properties
    when the file has no recognized unit declaration.
  - In **Select** mode, set **Transform Gizmo** to **Selected Item** or
    **All Items** to edit shapes, STL meshes and probes together. Drag an
    axis arrow to translate, the white center to move in the view plane
    (XY in orbit), the gold dot to rotate, or the purple square to scale
    uniformly. Drag the colored square beyond X, Y or Z to resize along
    that axis about the pivot. Stretching circles, regular polygons or rotated
    rectangles in XY converts them to polygons. Axis squares are hidden for
    probes alone and selections containing STL meshes. Wall thickness stays
    fixed during axis resizing. Use the Q menu to set a custom pivot. A point probe rotates
    around an external pivot or as part of a group. In 3D, extrusions stay
    upright and rotate about Z. Use XZ or YZ to tilt an STL mesh.
    In X-Y, select one region and press **G** to grab, **R** to rotate or
    **S** to scale where supported. Click or press Enter to apply. Press
    Escape to cancel. During a grab, hold Alt to move along the dominant
    world axis. During rotation, hold Alt to snap to right angles.
    Press **B** and drag to box-select, or hold Shift while dragging to
    add to the selection. **E** draws rectangles and **N** draws regular
    polygons. **Shift+D** duplicates the selected region.
    Set **Move Axes → Local** to translate a single rectangle, regular
    polygon or STL mesh along its own axes. Grid snapping measures distance
    along the arrow. The white center still moves in the view plane.
    Groups and regions without a stored orientation use world axes.
    The **Q** menu also switches between **Local Axes** and **World Axes**.
    Choose **World** to show the axis resize handles.
    Hold Shift after starting a drag for 15° rotation steps, 5% scale steps or unsnapped movement.
    Escape cancels a drag. Undo reverses one drag. Choose **Off** to reach
    vertices beneath the handles.
  - Under **Physics → SPH solver**, choose WCSPH or ISPH. Switching back
    restores the previous WCSPH integrator. ISPH exposes the pressure
    Poisson equation controls.
  - Under **Physics → Initial fluid density**, **Highest fluid point** uses
    the highest sampled fluid particle across all regions (Y in 2D, Z in 3D)
    as the hydrostatic surface. The deepest fluid particles normally have
    the highest density. The preview reports the highest elevation and peak
    density before display subsampling. For separate tanks, choose **Highest
    in each region** or enter a water level in the region inspector. Existing
    explicit water levels and disabled hydrostatic profiles are respected.
    Leave **Maximum** blank for automatic density or enter a cap in kg/m³
    at or above ρ₀. The cap applies only to initial drawn fluid, excluding
    generated inlet buffers and later solver updates.
  - Load **3D Inlet · Spinning spray** for a two-arm sprinkler above a shallow
    pool, or choose **Physics → Inlet & outlet → Spinning spray (3D)**.
    - Enter the hub XYZ and arm radius in metres. Nozzles are equally spaced
      around the vertical axis. Phase is measured from +X toward +Y. Positive
      RPM rotates counterclockwise from above. Negative RPM reverses it.
    - Set elevation to 90° for upward dishwasher jets, 0° for radial spray,
      or a negative angle to point down. A single nozzle at zero radius
      rotates in place. The dashed plan circle shows the path and blue
      segments show the initial discharge directions relative to the arm.
    - Use nonperiodic, single-GPU 3D WCSPH with NoMDBC and NoShifting.
      Start dry by deleting the shallow pool, or use one shared marker for
      existing fluid. Keep the swept nozzle openings clear of walls
      and existing fluid. The prescribed spray adds water without an outlet
      or recirculation. There is no solid arm or reaction torque model.
    - Each circular aperture is sampled on a dx lattice. Use a diameter
      of at least dx and refine dx to resolve the jet. A layer starts at
      time zero and another is released every dx / speed seconds. Particles
      inherit the local arm velocity plus the specified relative jet speed.
      Released water moves freely. Reserve size grows with duration, speed,
      nozzle count and points per layer. The preview excludes these particles.
      Live launches and exported scripts use `SpinningInlet` and `inlet_geometry`.
  - Under **Physics → Inlet & outlet**, choose **Place inlet & outlet**
    for one independently positioned pair in 2D or 3D. To try it, load
    **2D Inlet · Open channel**, switch to this mode and click **Reverse flow**.
    The openings swap ends and both arrows point toward negative X.
    - Click **Place center** for either opening, then click in XY, XZ or YZ.
      Only the two displayed coordinates change. Use **Aim flow** in XY or
      enter an angle in degrees from +X toward +Y. In 3D set elevation
      from −90° (down) to +90° (up). Blue points into the domain and
      orange points out. **Fit** includes the dashed buffer outlines.
    - Span measures the distance between outer particle centers along the
      opening (vertical for horizontal 3D flow). Width is transverse in 3D.
      Both round to multiples of dx. Zero gives one row. The panel shows
      particles per layer and the prescribed velocity components.
    - Leave the buffer regions clear of initial fluid and walls. Openings
      do not cut holes in walls. Place fluid one spacing inside, using a
      single fluid marker, or start with walls only. Existing fluid keeps
      its initial velocity. The openings act locally, so provide walls or
      other containment elsewhere as needed.
    - WCSPH uses **NoMDBC** and separate positive inlet and outlet speeds.
      For steady volume, match each speed times its particles per layer.
      ISPH prescribes inlet speed and outlet pressure plus hydrostatic head,
      extrapolating outlet velocity from the fluid. Use **NoShifting**,
      nonperiodic boundaries and one GPU. Each buffer must cover kernel support.
  - Under **Physics → Inlet & outlet**, choose **Open channel (+X)** in
    2D or 3D, or **Downward jet** in 2D. Start with either **2D Inlet**
    template to see the required geometry. Blue lines show inlet positions
    and orange lines show outlets. Speeds are positive in m/s.
    - For a channel, place initial fluid strictly between the X planes
      using one shared fluid marker. Enter the first particle height and
      water level (Y in 2D, Z in 3D). In 3D, set the first and last Y
      positions across the channel. WCSPH requires NoMDBC.
    - For a jet, use fluid marker 1, wall markers above 5 and a floor at
      Y = 0. Set the nozzle width to a whole multiple of dx. WCSPH requires
      SimpleMDBC or UpdatedMDBC. The two outlets extend up from the floor.
    - Both models initialize the drawn fluid at the inlet velocity. Use
      NoShifting, single-GPU mode and nonperiodic boundaries. ISPH exposes
      outlet pressure in Pa. Each buffer must cover the kernel support.
      Live runs and exported scripts call `inlet_geometry` to generate
      buffers and reserve particles for the simulation duration. The
      drawing preview counts only the original geometry.
  - Under **Physics → Periodic boundaries**, choose X, Y, Z (3D only) or
    **Box** for all axes. Off is the default. Enter physical limits in metres.
    For example, to match the shifted wrap in `example/Periodicity2d.jl`,
    choose X, set its limits to −0.011 and 0.801, and enter 0.3 for Shift Y.
    Crossing the upper limit adds the shift, and crossing the lower limit
    reverses it. Teal dashed lines mark the limits in orthographic views.
    Each span must exceed twice the kernel support radius. Keep fixed
    particles inside `[min, max)` and remove walls across wrapping faces.
    WCSPH boxes require NoMDBC. Live runs and exported scripts use the same
    `Periodicity` setting (supported on both single-GPU and Dual-GPU).
  - Under **GPU**, enable **Dual-GPU mode** to use `DualGPU()` for live runs
    and exported scripts (`dualGPU = true`, `"auto"`, or `"virtual"` in specs).
    Live dual-device execution requires two visible CUDA devices (or `"auto"`
    for automatic single-GPU fallback) and supports all time-stepping schemes,
    boundary modes, floating/rigid bodies, prescribed motion, periodicity,
    open boundaries, conservative pressure, divergence cleaning, diagnostics,
    and variable resolution.
  - Under **Probes**, enter coordinates in metres as `x, y` or `x, y, z`.
    Choose **Add Probe** for one point. For a profile, enter both endpoints
    and choose **Add Probe Line**. For example, 11 velocity samples from
    `0.5, 0` to `0.5, 1` give a vertical profile every 0.1 m. The 2–512
    samples include both endpoints and become individually editable named
    probes in the case, live measurements and exported script. Undo removes
    the whole line in one action.
  - **Cancel simulation** in the builder or beside **Pause** on the LiveViewer
    timeline stops the active run at the next output
    boundary, even when paused. Wait for **Cancelled** while the solver
    closes its writers. Existing output stays on disk until another run
    cleans the same output directory.
    LiveViewer also supports cancellation for simulations started directly
    from Julia. The returned result has `termination_reason == :cancelled`.
- **Universal simulation support:** Works across uniform-resolution, two-level
  and nested `VariableResolution`, `PeriodicBoundary`, `PeriodicBox`,
  `DampingZone`/`DampingBox`/`DampingCylinder`/`UniformFlowZone`, `OpenBoundaries`,
  `RK4TimeStepping`, `DualSPHysicsSymplectic`, `ISPHTimeStepping`,
  micro-scale domains, slim `OutputVariables`, and all 11 SPHERIC validation cases.
- **Matrix-free GPU Incompressible SPH (`ISPHTimeStepping`):** First-class
  `TimeSteppingMode` solving the Pressure Poisson Equation directly on
  `GPUCellGrid` via fused zero-allocation device-scalar PCG (`GPUPPE.jl` +
  `GPUISPHDriver.jl`) with pipelined convergence checks (`pcg_check_every = 8`,
  checking stop/breakdown once per chunk instead of synchronizing CPU↔GPU every
  iteration while preserving exact device-side early termination), `Float32`
  `fastmath` + scalar radial Laplacian pair weights, fluid-only
  `GPUPartitionedCellList` launches (`FluidCellStart` + `WallRowMask`-gated
  `WallCellStart`), exact `δ = 0` 3D `GPUSphericalRowClip` at `R ≥ 2` with
  `CellID` reuse, batched `GPUUseGraph` CUDA graph replay of fixed PCG chunks,
  and selectable matrix-free
  SPD preconditioners (`preconditioner = :jacobi`, `:chebyshev` using the exact
  Gershgorin bound `λ_max ≤ 2`, or `:multigrid` 2-level cell-grid exact
  Galerkin `A_c = Pᵀ A P` with `3^D` structured coarse stencil and SPD coarse
  Chebyshev solver). Uniform-resolution multigrid spreads coarse sweeps over
  multiple CUDA blocks above 512 coarse cells. Nonperiodic sweeps use linear
  offsets with zero exterior weights. Unshifted 2D periodic grids compute the
  four axis offsets once per cell and reuse them at corners. Translated seams
  retain the full neighbour mapping.
  Float32 PCG reductions use Float32 block and global
  accumulators. For the single-GPU Float64 PPE solver, `mixed_precision = true`
  enables up to two Float32 PCG/MG defect-correction solves, each checked with a
  Float64 residual; a strict Float64 solve finishes from the current pressure if
  the target tolerance is not met. The default `false` keeps strict Float64 PCG.
  DualGPU and variable-resolution ISPH retain their native precision paths.
  **Single-GPU graph reuse:** Each pressure solve and project/shift topology keeps up
  to four executables because pressure and sorted particle buffers can swap
  independently. Other graph topologies retain up to two executables each.
  Replay requires a matching signature, including device addresses and
  captured parameters. Further distinct signatures replace cached executables.
  The adaptive first PCG batch replays six iterations at a time, the cycle
  length of the three scalar banks and two direction buffers. Changing the
  predicted iteration count no longer requires capturing a full new solve.
  For uniform single-GPU multigrid and Chebyshev solves, PCG checks the
  newly reduced residual before preconditioning it. A converged iteration
  skips the unused final preconditioner without an extra host readback.
  Convergence checks remain on-device each iteration; only the last segment
  of the batch handles pressure finalization and host readback.
  With cell-list reuse, adaptive project/shift graphs read the device timestep
  even when motion needs the host clock in the predictor. Host-clipped adaptive
  steps and diagnostic timesteps use direct launches. With a fixed timestep, advancing the simulation clock
  alone does not invalidate the predictor or projection graph. External
  forces in the predictor and damping in the corrector use direct launches
  to preserve their time dependence.
  With skin reuse and no spherical clipping, the final shift also measures
  cell overflow, including active walls. A below-threshold maximum can stay
  until the next rebuild. Clipped kernels still refresh their geometric bound.
  [PressureSolve.jl](./benchmark/ISPH/PressureSolve.jl) compares warmed
  fixed and alternating pressure buffers on the same closed-box PPE problem.
  When automatic selection leaves SELL-32 off, partitioned Float32 solves
  with Float32 positions, cell IDs, reach one, no periodic or open boundaries
  and `maxiter >= 4` can cache fluid row masks. In 2D, three row starts and
  32-bit masks cost 24 bytes per allocated fluid slot. The 2D operator gathers
  two neighbours at a time in bit order, then handles any odd tail. In 3D, nine 64-bit
  masks cost 72 bytes per slot; starts come from the cell list. The 3D path
  stays off when the estimated uniform row population `(2 + 1/Rx) H³ / V₀`
  exceeds 64 (`V₀ = m₀ / ρ₀`). Each solve rebuilds masks from current positions,
  even between cell-list rebuilds. The unclipped RHS pass also builds the
  masks and, for closed problems without a free surface, evaluates the
  initial pressure product using the same pair weights as the diagonal.
  Geometric surface detection and RHS overrides retain separate mask
  construction. Pressure applications visit set bits in
  increasing index order and recompute weights at full precision. Rows with
  more than 32 (2D) or 64 (3D) candidates retain their full range and distance checks.
  Single-GPU projection reuses the current solve's fluid masks at the same predicted
  positions. Wall interactions still use the cell list, and shifting searches again
  after the corrector moves the particles.
  Low-level `cache_weights = false` forces the original matrix-free traversal.
  **Experimental `:multigrid_persistent`:** On cooperative-launch GPUs,
  partitioned single-GPU Float32 solves without open boundaries, periodicity,
  spherical clipping or SELL can run additive PCG in one resident grid.
  During residual updates, adjacent lanes targeting the same coarse cell
  combine their contributions before issuing a single atomic addition.
  The single-GPU driver uses `PPEWorkspace{T}(n; lazy_pcg=true)`. Plain
  persistent PCG with no subspace history omits both `z` and `d_alt`
  (8 bytes per allocated Float32 particle). Smoothing or subspace history
  needs `z`; nonresident solvers need both. Buffers are retained after first
  use. The low-level constructor still allocates both by default.
  Incremental extrapolation reuses the previous projection increment in
  place instead of storing another pressure vector. Reordering temporarily
  uses the idle operator output `Ad` and still permutes the identity tags;
  full-pressure extrapolation retains a separate history vector.
  Closed Neumann solves form the exact increment from the rounded, clamped
  pressure in the same pass. Adami and open boundaries defer differencing
  until after pressure extrapolation.
  For balanced incremental projection (`pressure_incremental = true`,
  `incremental_pressure_weight = 0.5`), `pressure_warm_start = :balanced_extrapolate`
  predicts the next increment as `h + 2r(q - h)`. Here `h` is the retained
  half-pressure, `q` the last increment and `r` the new/previous timestep
  ratio. Unlike scaling the entire increment by `r`, this preserves a steady
  pressure as the timestep changes. It reuses the same buffers and history
  checks as `:extrapolate`. This is a uniform single-GPU option, not a change
  to the projection or stopping tolerance.
  The experimental `:residual_history` and `:recycle` starts evaluate all
  three or four basis products in one current-neighbour traversal. They reuse
  PCG and reorder scratch, then recompute the residual before starting PCG.
  This mode materializes the search direction once per iteration, synchronizes
  coarse Chebyshev sweeps on-device, and reads back once at termination.
  **Variable-step AB2 (experimental):** `predictor_ab2=true` integrates the
  explicit nonpressure acceleration with an Euler startup and a two-step
  Adams-Bashforth update. The previous acceleration follows particle sorting;
  the previous accepted timestep stays on the GPU. This costs two vector
  buffers and requires a single uniform GPU without open boundaries or
  implicit viscosity. Only the acceleration substep is second-order; neither
  a larger stability limit nor second-order pressure projection is implied.

  **Batched ISPH steps (experimental):** `ISPHTimeStepping(batch_steps=true,
  preconditioner=:multigrid_persistent)` keeps timestep and convergence
  dependencies on the device between skin checks. The host queues the phases
  on one stream and reads the batch of solver records together. The first
  three solves, short tails near output deadlines, and clipped steps are
  handled individually. The existing skin interval (at most four steps)
  limits the batch; skin checks and grid rebuilds still synchronize. Requires
  graph execution, skin reuse, at least two steps per sync, no diagnostics,
  floating bodies, spherical clipping or projected history. Adaptive runs
  require the device CFL path and no output clipping. Sampled prescribed
  trajectories use a Float64 device clock between checks. Their skin-check
  step runs individually to retain the post-predictor rebuild decision.
  Legacy motion arrays require `fixed_dt`. No step is taken beyond the
  normal output policy.
  For unsmoothed additive iterations, the dot product is accumulated as
  `rᵀ D⁻¹ r + (Pᵀ r)ᵀ u` using the restricted residual and coarse solution.
  The direction update reconstructs the preconditioned residual in registers,
  avoiding an intermediate vector write and read without another grid barrier.
  If the estimated fine-grid working set exceeds L2, the unsmoothed solver
  can keep pressure, residual and operator output in shared memory across
  iterations. If all three do not fit, 2D tries residual plus operator output,
  then residual alone. Each candidate must fit the padded allocation and
  preserve cooperative occupancy. Small or oversized problems keep the global
  path. Staging reduces traffic, not the size of the allocated workspace.
  In five alternating warmed pairs on an RTX A1000 Laptop GPU, the median
  whole-solver speedups over global memory were 1.10x (400² nonperiodic
  vortex, two arrays) and 1.11x (480², one array). The corresponding 3D
  tank trials (49³ and 56³ fluid particles) took about 8–9% longer, so 3D
  retains all-or-none staging.
  When the cooperative grid can assign a thread to each coarse row, the
  Chebyshev recurrence stays thread-local across sweeps, including the eight
  2D off-diagonal weights. Larger coarse grids use strided global scratch.

  `:multigrid_complement` is an experimental 2D/3D persistent alternative.
  Ordinary additive PCG gives every aggregate both a Jacobi correction and
  a coarse correction. This variant uses `D⁻¹ + P (B_c - (Pᵀ D P)⁻¹) Pᵀ`,
  where `D` is the current fine diagonal and `B_c` the coarse Chebyshev
  solve. The diagonal sums `Pᵀ D P` include internal pairs that cancel in
  `Pᵀ A P`. They are refreshed during fine-grid setup even when the coarse
  matrix is reused. Rows unsupported by the coarse solve keep Jacobi alone.
  The additional buffer costs one Float32 per allocated coarse row, allocated
  on first use. This option supports step batching and does not change the
  pressure operator or stopping tolerance.

  `:multigrid_folded` is an experimental 2D persistent alternative, **not
  a recommended speed setting**. For `H = D_c⁻¹ A_c`, `g = D_c⁻¹ r_c` and
  Chebyshev bounds `[a,b]`, it solves with `H ((a+b)I - H)` and right-hand
  side `((a+b)I - H) g` on `[ab, (a+b)²/4]`. The identity
  `T₂ₘ(x) = Tₘ(2x² - 1)` gives the same zero-start polynomial in exact
  arithmetic with half the sweeps. The low-level `mg_coarse_iters` must be
  even (0 selects 16). Assembly builds a 25-point stencil, costing 100
  extra bytes per allocated coarse row on first use. The wider stencil
  took longer despite halving the sweep count on the
  [MovingSquare test](<validation cases/spheric_test_06/README.md#speed-and-accuracy>).

  `:multigrid_threelevel` adds an experimental third level to persistent PCG.
  For the piecewise-constant transfer `Q` grouping adjacent 2-by-2 (or
  2-by-2-by-2) coarse cells, it adds `Q diag(Q' A_c Q)^-1 Q'` to the
  Chebyshev preconditioner. The parent diagonal is computed directly from
  the current coarse stencil, with no new matrix allocation. Empty or
  numerically singular parents contribute zero. This is an additive Jacobi
  correction, not an exact coarsest solve. It increased iterations on
  MovingSquare and is not the default.

  `:multigrid_smoothed` has the same requirements and uses
  `S = (I - (2/3) D⁻¹ A) P` for prolongation and its transpose for restriction.
  It retains the original coarse solver built on `Pᵀ A P`, unlike the
  [explicit sparse experiment](benchmark/ISPH/PressureAlternatives.jl).
  Two extra fine-grid passes per iteration avoid storing a wider coarse stencil.
  It ignores the intermediate `pcg_check_every` cadence. Grid barriers can
  outweigh the savings for isolated pressure solves. Compare full intervals
  before selecting it, especially on GPUs with a display watchdog.
  When the optional SELL-32 pressure cache is active, workspaces with at most
  65,535 particles (including walls) store exact neighbour indices as `UInt16`;
  larger workspaces keep `Int32`. With Float32 weights this reduces index
  plus weight storage from 8 to 6 bytes per allocated entry, not counting row
  metadata. This does not enable half-precision weights or change cache selection.
  Supports 2D/3D, `Float32`/`Float64`, `GPUOriginShift = true`
  baseline on `Float32` (`2.1×–4.5×` faster and `28–40 B/particle` lower live
  VRAM than `GPUDoublePosition = true` on `sm_86`), all kernels and viscosity
  models (`ZeroViscosity`, `Laminar`, `MonaghanGingold`, `ArtificialViscosity`,
  `LaminarSPS`), gravity, `SimExternalForces`, `SimDamping`, `SimMotion` /
  `SimRotation`, `GPUFloating`, `SimRigidBodyDynamics` (2D planar and 3D native
  multibody joints, springs, and `RigidContacts` with midpoint predictor/corrector
  constraint projection and `spring_dt`/`MaxTimeStep` timestep limiting),
  `VariableResolution` (fixed-box two-domain MLS `(ρ, p, v)` buffer coupling,
  inhomogeneous-Dirichlet Alternating Schwarz GPU PPE solve, and incompressible
  interface mass-flux transfer in `GPUVariableResolutionISPH.jl`), `SimDualGPU`
  (distributed 2D/3D dual-GPU ISPH in `GPUDualISPH.jl` with overlapped scalar
  halo exchange of PCG search direction `d`, fluid/wall `Pressure`, and
  geometric free-surface normals, distributed 2-scalar PCG dot products,
  migration/rebalancing, and `10⁻¹⁵` `Float64` parity against single-GPU ISPH),
  `Periodicity`, `SimOpenBoundaries`
  (`OpenChannel` 2D/3D and `ImpingingJet` 2D with inlet injection/recycling,
  prescribed inlet velocity, zero-gradient Neumann inlet pressure, and Dirichlet
  outlet pressure `p = OutletPressure` + hydrostatic head when `g ≠ 0`),
  free-surface Dirichlet `p = 0`
  detection (`free_surface = true`, `:kernel_sum` or two-step Marrone/Lind
  `:geometric`, with non-negative fluid cavitation clamping and zero-diagonal
  disconnected-droplet Dirichlet safeguarding), Asai et al. (2012) density-invariant hybrid
  RHS (`density_invariant = true`), optional Bonet & Lok (1999) kernel-gradient
  renormalization (`kernel_gradient_renormalization = true`,
  `renormalization_min_eigenvalue = 0.25`) applying `∇̃ᵢWᵢⱼ = Lᵢ ∇ᵢWᵢⱼ`
  (`Lᵢ = Bᵢ⁻¹`, single-pass with automatic fallback to `Lᵢ = I` when
  `λ_min(Bᵢ) < renormalization_min_eigenvalue`) on PPE velocity divergence and
  fluid pressure gradient for exact 1st-order linear-field consistency on
  disordered particles and near walls, Adami et al. (2012) wall pressure
  extrapolation (`boundary_pressure_bc = :adami`, including moving/floating
  wall-acceleration term `-ρ₀ a_w ⋅ x_wf`), `UpdatedMDBC` mirrored no-slip and
  `FreeSlipMDBC` zero-shear ghost-velocity wall viscosity, free-surface-safe 2nd-order
  Lind et al. (2012) Fickian shifting (Taylor velocity remap
  `vᵢ += (∇vᵢ) ⋅ δxᵢ` with Bonet-Lok renormalized gradients and clearance-aware
  wall-normal projection near boundaries), `StoreKernelOutput` (`Kernel` and
  `KernelGradient` sums), `GPUTimestepDiagnosticsEvery` (`_Timestep.csv` with
  ISPH CFL limits, stable particle IDs, and per-step PCG stats), PCG telemetry
  in `SimulationLogger` and `SimulationResult.diagnostics.pcg`, direct VTKHDF
  `Pressure` export, checkpoint/VTKHDF restart pressure warm-start, and
  `SimMeasurements` pressure probes — with zero WCSPH memory overhead. On
  the single-GPU path, `pressure_warm_start = :value` (the default) reuses the
  latest solved pressure `pⁿ` directly in-place for full-pressure solves and
  starts Van Kan incremental solves from zero increment (skipping the initial
  SpMV and avoiding history-buffer allocations/reorders); setting
  `pressure_warm_start = :extrapolate` opts into 1st-order linear temporal
  extrapolation (`pⁿ + (Δtₙ/Δtₙ₋₁)(pⁿ - pⁿ⁻¹)` for full pressure and
  `(Δtₙ/Δtₙ₋₁)δpⁿ⁻¹` for Van Kan, with ID/type/group reset and nonnegative
  free-surface clamping).
  The single-GPU driver also applies an Eisenstat-Walker-style adaptive PCG
  tolerance, capped at `max(rtol, min(1e-2, 10rtol))` and returning to `rtol`
  when the previous relative residual exceeds that cap. Dual-GPU and
  variable-resolution ISPH retain their existing warm-start/tolerance behavior.
  On SPHERIC Test 06
  (`MovingSquare`, `Re = 100`, `dx = 0.025 m`), `ISPHTimeStepping` reaches
  `1.63%` total drag NRMSE (`1.72%` pressure, `2.01%` viscous) vs `19.84%` in
  WCSPH (`c₀ = 160 m/s`); enabling Bonet & Lok renormalization
  (`kernel_gradient_renormalization = true`, `pressure_gradient = :difference`)
  further reduces NRMSE across smoothing lengths (`2.00% → 1.50%` at `h = 1.5 dx`,
  `1.56% → 1.39%` at `h = 2.0 dx`, and `1.07% → 1.03%` total / `1.02%` solver
  acceleration at `h = 2√2 dx`, `1.12%` pressure, `1.17%` viscous) with zero
  extra GPU buffers. On an NVIDIA RTX A1000 Laptop GPU (`sm_86`, `Float32`,
  paired 5-round warmed alternating benchmarks, `rtol = 1e-4`), the PPE/PCG
  optimization stack delivers **1.50×–2.76×** speedup out of the box with
  `:jacobi` and **3.38×–8.90×** total speedup with `preconditioner = :multigrid`
  (2D `MovingSquare` 23.7k: `658 → 78.9 ms`, **8.34×**, `133.2 → 18.7` iters/step;
  87.3k: `1371 → 154.1 ms`, **8.90×**, `291.1 → 31.9` iters/step; 3D
  `Hydrostatic 24³` 24.9k `R=1`/`R=2`: `287 → 81.4 ms` **3.52×** /
  `263 → 77.8 ms` **3.38×**; 3D `Cavity 32³` 54.9k `R=1`/`R=2`:
  `397 → 97.2 ms` **4.08×** / `364 → 79.0 ms` **4.61×**, matching baseline
  `p_rms` and `v_rms` to 4–5 significant digits). The first-order Chorin
  projection removes `Δt²|∇p/ρ|²` of kinetic energy per step, a numerical
  viscosity of about `U²Δt/8` in the Taylor-Green vortex. The single-GPU driver
  can cancel it with a balanced incremental projection
  (`pressure_incremental = true, incremental_pressure_weight = 0.5,
  trapezoidal_predictor = true`), which moves particles with
  `(vⁿ + v*)/2` and lets `½pⁿ` into the predictor. At no extra cost, the
  inviscid Taylor-Green energy RMSE at `N = 100` falls from `4.5e-3` to `2.5e-4`
  (see the [SPHERIC Test 22 README](validation%20cases/spheric_test_22/README.md#i-sph-accuracy)).
  Combine it with `pressure_warm_start = :extrapolate`, since the increment no
  longer starts near zero. On SPHERIC Test 06 the Chorin dissipation is only about
  2 % of the physical viscosity, so the drag error does not change
  (see the [Test 06 README](validation%20cases/spheric_test_06/README.md#isph-projection)).
  Dual-GPU and variable-resolution ISPH reject these options. Dedicated free-surface SPHERIC
  validation scripts support `SPH_ISPH=true` (with `SPH_FS_DETECTION=geometric`
  or `kernel_sum`): at `dx = 6 mm`, SPHERIC Test 05 (`WetBedDamBreak.jl`, full
  `0.56 s`, 1,536 steps) achieves `10.91 mm` overall free-surface MAE across all
  7 Janosi et al. (2004) snapshots (`24.2` mean PCG iters/solve), and SPHERIC
  Test 10 (`SloshingImpact.jl`, `lateral_water`, `UpdatedMDBC`, `1.8 s`, 6,139
  steps) predicts `379.1 Pa` peak Sensor 1 pressure vs `357.7 Pa` experimental
  CEHINAV-UPM (`85.0 Pa` MAE, `23.6` mean PCG iters/solve).
- **Live dashboard & scrubbing:** Progress/ETA bar, solver KPIs (`Iteration`,
  `Δt`, `M particle-steps/s`, `ms/step`, cell-list rebuilds, grid dimensions,
  CUDA graph execution path), 4 live sparklines (`Δt`, throughput, max fluid
  speed, pressure), tabbed metadata inspector (`Physics`, `GPU Config`,
  `Geometry`, `Memory`), PNG snapshots, and an in-browser frame ring buffer for
  pausing and scrubbing recent frames without affecting the running solver.

### Measured overhead

Paired, warmed, alternating A/B runs (`benchmark/live_viewer.jl`, 5 rounds on an
NVIDIA RTX A1000 Laptop GPU with a live WebGPU browser tab connected and
rendering on the Intel iGPU at 20 Hz, `julia --project=gpu_version -t 1,1`):

- **DamBreak3D** (`N = 171,496`, 3,518 steps, 75 rebuilds, 31 output frames):
  median solver time **14,456 ms** baseline vs **14,556 ms** live (**+0.69%**,
  within normal run-to-run variance) with identical step/rebuild/readback counts
  and bitwise-identical particle positions.
- **StillWedge2D** (`N = 3,027`, 8,503 steps, 2 rebuilds, 401 output frames):
  median solver time **317.5 ms** baseline vs **328.6 ms** live (**+3.49%** on a
  ~0.3 s run, range `-8.79%` to `+10.58%`) with bitwise-identical final states.

## Layout

```
gpu_version/
├── Project.toml          # package SPHExampleGPU (adds CUDA.jl)
├── src/
│   ├── SPHExampleGPU.jl              # module glue, same exports as SPHExample
│   ├── GPUReductions.jl              # fused SVector block reductions
│   ├── GPUCellGrid.jl                # dense grid, counting sort, reorder kernel, cell relative positions
│   ├── GPUKernels.jl                 # interaction, mDBC, half/final step kernels
│   ├── GPUFloating.jl                # floating rigid bodies: force sums, body update, rigid placement
│   ├── LiveViewer.jl                 # zero-dependency HTTP/WebSocket live WebGPU streaming server
│   ├── LiveViewerVTKHDF.jl           # streaming .vtkhdf upload, workspace browser & on-demand frame replay
│   ├── LiveViewerCaseBuilder.jl      # GUI case builder backend (discretization, script export & live run)
│   ├── SPHCellList.jl                # device containers, time loop, RunSimulation
│   ├── SPHMeasurements.jl            # output-time pressure, velocity and surface samples
│   ├── PrecompileWorkload.jl         # tiny example runs cached at precompile time
│   └── ...                           # unchanged host side files from src/
├── web/                  # WebGPU live viewer (kernel probe, measurements, VTKHDF player) & Case Builder GUI
├── example/              # GPU versions of the example scripts (including LiveViewerDemo.jl)
│   ├── ISPH/             # Standalone ISPH ports of all fluid cases + RunISPH.jl list-group launcher (≤5 at a time)
│   └── WCSPH/            # Standalone improved WCSPH (SalihBC + ConservativePressure) ports + RunWCSPH.jl launcher (≤5 at a time)
├── validation cases/     # Self-contained SPHERIC validation benchmarks
│   ├── ISPH/             # Standalone ISPH validation launchers + RunISPH.jl (≤5 at a time)
│   └── WCSPH/            # Standalone SalihBC + ConservativePressure validation launchers + RunWCSPH.jl (≤5 at a time)
├── benchmark/            # CPU/GPU benchmark harness (benchmark_gpu.jl --salih-wcsph / --isph) & DualSPHysics benchmarks
│   ├── ISPH/             # Standalone ISPH benchmark launchers + RunISPH.jl (≤5 at a time)
│   └── WCSPH/            # Standalone SalihBC + ConservativePressure benchmark launchers + RunWCSPH.jl (≤5 at a time)
└── test/                 # unit tests and CPU vs GPU comparison
```

Files not listed under `src/` above are identical to the CPU version except
for small changes that make them precision generic (`Float32` literals), the
`Float32` variant of `Estimate7thRoot`, and the removal of the CPU only
`AllocateThreadedArrays`.

## Tests

GPU mDBC reconstruction and `StoreKernelOutput` evaluate kernel values and gradients together,
sharing polynomial terms for Wendland C2 and cubic splines. The focused regression checks
Float32 and Float64 in 2D and 3D, including zero separation and the support edge:
`julia --project=. test/kernel_value_and_gradient.jl` from `gpu_version`.

```bash
julia --project=gpu_version gpu_version/test/runtests.jl
```

Run the measurement output and analytical interpolation checks without a GPU:

```bash
julia --project=gpu_version -e 'using Test, SPHExampleGPU; include("gpu_version/test/measurements.jl"); measurement_output_tests(SPHExampleGPU); measurement_interpolation_tests(SPHExampleGPU)'
```

`measurement_gpu_tests(SPHExampleGPU)` in the same test file additionally checks
velocity-only probes with synchronous/asynchronous output and both time steppers.

The time-step and final-step reductions use warp shuffles for Float32/Float64
`SVector` accumulators in whole-warp blocks, reducing block-wide barriers from
ten to three for the standard 256-thread launch. The max/min/max operator,
including infinite force limits, is unchanged; every thread receives the result,
and consecutive calls can safely reuse shared storage. Other accumulator types
and partial-warp blocks retain a shared-memory fallback. Neighbor traversal,
lanes per particle, and kernel launch counts are unchanged.

Run the focused checks for empty/partial/multiple blocks, both precisions,
infinities, all-thread broadcast, shared-storage reuse, and generic fallback:

```bash
julia --project=gpu_version gpu_version/test/reductions.jl
```

Run the focused checks for the WebGPU live viewer (HTTP/CORS/WebSocket, 2D & 3D
GPU streaming, periodic/damping/VR/RK4/open-boundary modes, measurement history
streaming, `.vtkhdf` upload/replay, and exact solver parity) and the GUI Case
Builder (JSON parser, 2D/3D discretization, mDBC ghosts, script export, and
direct GPU launch):

```bash
node gpu_version/test/live_camera.js  # camera drags with a simulated busy WebGPU queue
julia --project=gpu_version -t 1,1 gpu_version/test/live_viewer.jl
julia --project=gpu_version -t 1,1 gpu_version/test/case_builder.jl
julia --project=gpu_version -t 1,1 gpu_version/test/case_builder_cancel.jl
julia --project=gpu_version -t 1,1 gpu_version/test/case_builder_dual_gpu.jl
julia --project=gpu_version -t 1,1 gpu_version/test/case_builder_periodic.jl
julia --project=gpu_version -t 1,1 gpu_version/test/case_builder_inlet.jl
julia --project=gpu_version -t 1,1 gpu_version/test/case_builder_density.jl
node gpu_version/test/builder_probes.js
node gpu_version/test/builder_solver.cjs
node gpu_version/test/builder_gizmo.cjs
node gpu_version/test/builder_parameters.cjs
node gpu_version/test/live_viewer_cancel.cjs
```

Run the focused GPU ISPH multi-domain (`VariableResolution`), multi-GPU
(`SimDualGPU`), free-surface SPHERIC (Tests 05 & 10 + disconnected-droplet
guard), and `SimRigidBodyDynamics` 2D/3D joint & contact regression suite:

```bash
julia --project=gpu_version gpu_version/test/isph_multidomain_validation.jl
```

Compare warmed, alternating **complete solver runs** (including particle/grid
output) against the shared-memory tree, with only the reducer changed:

```bash
julia --project=gpu_version -t 2,0 gpu_version/benchmark/reductions.jl --rounds=15 --duration=20
```

This requires git revision `629e972` locally. The benchmark checks exact
accepted particle states and exported HDF5 datasets, and equal step, rebuild,
readback and accepted-time counts for every pair. It writes unprofiled timings
to `reductions_results.csv`. Use `--float64`, `--single-neighbor`, `--no-graph`,
`--dx=spacing`, or `--output=path` to select other validation paths. A smaller
isolated reduction time alone does not establish a solver speedup.

On an NVIDIA RTX A1000 Laptop GPU with Julia 1.12.7, a 20-second generated
wedge (3,027 particles, Float32 physics / Float64 positions, symplectic,
CUDA graphs, `R = 1`) was **1.20% faster by median paired complete-run time**
across 15 alternating pairs (warp/tree ratio 0.9880; faster in 13/15 pairs).
Every pair retained exactly 42,470 accepted steps, six rebuilds, 1,407 state
readbacks, and identical accepted states and exported datasets. Individual
ratios ranged from 0.9550 to 1.0238: this is a modest, hardware/workload-specific
gain, not a guaranteed speedup for every run.
The corresponding four-second Float64 graph workload remained bitwise
equivalent, but its median complete-run time was 0.38% slower across seven
pairs (ratio 1.0038); no Float64 speedup was established on this GPU.
A short 0.2-second Float64 single-neighbor/direct-launch check also matched
exactly, but was 1.66% slower by median across three pairs; it is too short to
establish a reliable performance difference.

The suite checks the grid helpers and reductions, bitwise reproducibility,
`Float32` sanity, the cell relative pair vectors and the double position
mode (including a case translated by 10 000 m), and runs four cases (2D
mDBC wedge, 2D moving square with shifting and SPS turbulence, 3D dam break,
3D duckling with mDBC) with the CPU package in a separate process and
compares the final state. `test/geometry_particles.jl` checks direct and CSV-backed particle holders,
precision conversion and reusable allocations. `test/generated_examples.jl`
checks that all six main examples with generators prepare particles in memory.
`test/floating_bodies.jl` checks that a floating
body falls freely and stays rigid in air, without numerical error. It also
checks that in water a neutrally buoyant body stays put while a heavier one
sinks. `test/lid_driven_cavity.jl` checks the extended lid geometry, generated
mDBC ghost nodes, bounded wall/fluid densities in a short cavity run, and the
wall-wall continuity regression on a fixed wall next to a sliding wall.

`test/output_queue.jl` checks lazy frame allocation, reuse, bounded backpressure,
frame ordering and writer-failure propagation. `test/floating_output.jl` compares
queued and synchronous floating-body CSV and particle output in 2D/3D and both
precisions. Run the focused output checks with:

```bash
julia -t 4,0 --project=gpu_version -L gpu_version/test/output_queue.jl gpu_version/test/floating_output.jl
julia -t 2,0 --project=gpu_version gpu_version/test/floating_forces.jl
```

`test/step_state.jl` checks that a queued step-state readback captures the
state before later device work, and that the device-side deadline advance
equals `set_output_time!` after an output stop or unflagged crossing while
leaving unreached deadlines and rebuild requests unchanged.
`test/gpu_execution.jl` compares batches queued behind readbacks with the
synchronous loop (`GPUAsyncOutput = false`) for short and long batches, both
schemes and three cases. It requires identical steps, final particle fields
and saved frames, and checks that frames were actually queued. Its fixed-grid
set repeats the comparison with `GPUFixedGrid = true` and no frozen particles:

```bash
julia --project=gpu_version -L gpu_version/test/step_state.jl gpu_version/test/gpu_execution.jl
```

`test/cell_subdivision_benchmark.jl` checks candidate accounting against the
device, self exclusion versus coincident particles, inclusive support cutoffs,
retained cell assignments after motion, and exact frozen-state neighbor IDs
for isotropic subdivisions `R in (1, 2, 3, 4)` and anisotropic x-row
subdivisions `Rx in (1, 2, 4)` (`CellGrid{D, R, Rx}`) in 2D/3D and native/mixed
precision, including positions translated by 10 000 m and `SimpleMDBC` /
`UpdatedMDBC` ghost interpolation. Short Float64 trajectories with zero
density diffusion also agree across isotropic and anisotropic subdivisions.
These checks do not promise bitwise trajectory equality with asymmetric reference
diffusion or at floating-point cutoff ties.

```bash
julia --project=gpu_version -L gpu_version/test/cell_subdivision_benchmark.jl gpu_version/test/cell_list_rebuild.jl
```

## Benchmarks

The [persistent step loop experiment](benchmark/persistent_step_loop.md) compares
bounded, single-block SPH batches with direct launches and CUDA graph replay on
32- and 64-particle cases.

The [GPU performance roadmap](docs/gpu_performance_roadmap.md) lists 100
experiments, with starting points for Duckling, DamBreak, StillWedge, and
MovingSquare.

```bash
# CPU (use -t N,0 on Julia 1.12: `-t auto` adds an interactive thread which the
# CPU code does not account for and crashes)
julia -t 24,0 --project=. gpu_version/benchmark/benchmark_cpu.jl
# GPU
julia --project=gpu_version gpu_version/benchmark/benchmark_gpu.jl --float32
julia --project=gpu_version gpu_version/benchmark/benchmark_gpu.jl --float32 --double-position  # Float64 positions
julia --project=gpu_version gpu_version/benchmark/benchmark_gpu.jl            # Float64
# kernel level profile of one case
julia --project=gpu_version gpu_version/benchmark/profile_steps.jl --float32 DamBreak3D_dp0.0085
# run time as a function of the output interval (frames written)
julia --project=gpu_version gpu_version/benchmark/bench_output_interval.jl --float32 --time 0.5 --intervals 0.0025,0.01,0.05,0.5 --grid DamBreak2D_MDBC
```

### Neighbor traversal investigation

The large 3D dam-break snapshot reproduces the reported search overhead:
about **767 candidates per particle, 137 inside the support**, so roughly
**82% fail the distance check**. A cubic stencil encloses far more volume
than the spherical support; this is not evidence that the GPU has saturated
memory bandwidth. Establishing that would require hardware traffic,
throughput and stall measurements, not just candidate counts.

Use the subdivision benchmark to compare the existing search strategies:

```bash
julia --project=gpu_version gpu_version/benchmark/bench_cell_subdivision.jl --rounds 9 --subdiv 1,2,4 --lanes 1 --double-position --output gpu_version/benchmark/neighbor_traversal_results.csv StillWedge2D_MDBC_dp0.02 DamBreak3D_dp0.0085 Duckling3D_MDBC_dp0.01
# Match an opt-in simulation's arithmetic instead of benchmarking a different path:
julia --project=gpu_version gpu_version/benchmark/bench_cell_subdivision.jl --rounds 9 --subdiv 1,2,4 --lanes 1 --double-position --radial DamBreak3D_dp0.0085
```

`--float64`, `--scalar-sps` and `--lanes 0` select Float64 physics, the
opt-in scalar SPS contraction and automatic lanes respectively. All variants
start from the same inputs and warm up for three output intervals. Measured
rounds rotate which variant starts first. Every sample contains an
unprofiled wall-time interval and a separate profiled interval, with their
actual adaptive step counts. Wall time includes rebuilds and orchestration
but excludes output writing; device time is the sum of kernel durations,
not elapsed solver time. Ratios are paired by round; the wall-ratio IQR helps
expose timing variability. `--output` persists every raw round as CSV.

Candidate counts are a **post-warmup snapshot**, not a full-run average.
They exclude self, retain coincident particles, include the support boundary,
and test distance only, before boundary activation or model-specific gating.
Mixed-precision snapshots reconstruct current `PosCell`s using the retained
cell assignments, rather than reading stale predictor/start-state buffers.
The report also includes the 95th-percentile and maximum candidates and
empty-row fraction. Evolved states can differ between grid variants;
similar accepted counts alone do not prove neighbor-set or trajectory parity.

Measured on 2026-10-14 with Julia 1.12.7 and an RTX A1000 Laptop GPU, Float32
physics/Float64 positions, reference interactions, one lane per particle,
symplectic stepping and nine rotating rounds. The recorded solver was
revision `d4ae12b` with cached reciprocal densities; later reciprocal-density
changes require a fresh timing run. Raw rounds are in
[neighbor_traversal_results.csv](benchmark/neighbor_traversal_results.csv).

| Large DamBreak3D, 171,496 particles | `R=1` | `R=2` | `R=4` |
| --- | ---: | ---: | ---: |
| Candidates per particle | 766.7 | 464.0 | 345.7 |
| Accepted per particle | 136.9 | 136.9 | 136.9 |
| Rejected by distance | 82.1% | 70.5% | 60.4% |
| Row ranges per particle | 9 | 25 | 81 |
| Dense-grid cells | 26,676 | 209,304 | 1,582,000 |
| Median unprofiled loop ms/step | 12.862 | 9.658 | 8.943 |
| Paired-median wall ratio to `R=1` | 1.000 | 0.747 | 0.694 |
| Wall-ratio interquartile range | 1.000-1.000 | 0.742-0.756 | 0.693-0.700 |

Quarter-width cells remove about **55% of candidates** and reduce measured
loop time by about **31%** here, without a new traversal algorithm. The
logical histogram/prefix storage grows from about 0.20 MiB to 1.60 MiB and
12.07 MiB; allocated capacity, scan scratch and exported-grid storage can be
larger. The 3D duckling with mDBC instead has wall ratios **0.706 / 0.706**
for `R=2 / 4`: more pruning brings almost no additional whole-loop benefit,
and mDBC device time grows from about 0.179 to 0.250 ms/step.

**Reflection and recommendation:** tune the existing subdivision first,
keeping `R=1, Rx=1` when reproducing reference CPU pair orientation matters.
Anisotropic x-row subdivision (`GPUCellSubdivision = 1, GPUXCellSubdivision = Rx`,
e.g. `Rx = 2` or `Rx = 4`) narrows each contiguous x-row from `3H` to
`(2 + 1/Rx) H` while keeping only `3^(D-1)` row ranges per particle (`3` in 2D,
`9` in 3D) and `Rx` times the `R=1` cell count instead of `R^D`.
Measured on an NVIDIA RTX A1000 Laptop GPU (`sm_86`, Julia 1.12.7, CUDA.jl 6.4.2,
`Float32` physics / `Float64` positions, CUDA graphs, 5 alternating warmed rounds):

| Case | Particles | `(R, Rx)` | Candidate reduction | CUPTI `interaction_kernel!` `smsp__inst_issued.sum` | CUPTI `interaction_kernel!` `gpu__time_duration.sum` | Paired whole-solver `RunSimulation` | Paired `SimulationLoop` |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `StillWedge2D_MDBC_dp0.02` (`1.0 s`, `2,125` steps) | 3,027 | `(1, 2)` | -16.03% | -8.31% (`1.12M -> 1.02M`) | -35.59% (`155.7 -> 100.3 μs`) | **-3.03%** (`0.1698 -> 0.1646 s`) | **-6.34%** (`0.1451 -> 0.1362 s`) |
| `StillWedge2D_MDBC_dp0.02` (`1.0 s`, `2,125` steps) | 3,027 | `(1, 4)` | -23.91% | -17.74% (`1.12M -> 0.92M`) | -57.04% (`155.7 -> 66.9 μs`) | **-9.95%** (`0.1698 -> 0.1545 s`) | **-10.72%** (`0.1451 -> 0.1292 s`) |
| `DamBreak3D_dp0.02` (`0.2 s`, `960` steps) | 17,446 | `(1, 2)` | -15.16% | -8.89% (`25.45M -> 23.19M`) | -15.22% (`389.5 -> 330.2 μs`) | **-9.74%** (`0.7270 -> 0.6591 s`) | **-9.08%** (`0.6963 -> 0.6349 s`) |
| `DamBreak3D_dp0.02` (`0.2 s`, `960` steps) | 17,446 | `(1, 4)` | -20.54% | -13.11% (`25.45M -> 22.11M`) | -20.05% (`389.5 -> 311.4 μs`) | **-12.10%** (`0.7270 -> 0.6394 s`) | **-13.48%** (`0.6963 -> 0.6014 s`) |
| `DamBreak3D_dp0.0085` (`0.03 s`, `339` steps) | 171,496 | `(1, 2)` | -15.46% | -13.16% (`352.04M -> 305.70M`) | -11.16% (`3.824 -> 3.397 ms`) | **-10.54% to -11.01%** (`2.651 -> 2.358 s`) | **-11.19% to -11.34%** (`2.599 -> 2.305 s`) |
| `DamBreak3D_dp0.0085` (`0.03 s`, `339` steps) | 171,496 | `(1, 4)` | -23.54% | -20.73% (`352.04M -> 279.07M`) | -18.89% (`3.824 -> 3.102 ms`) | **-17.61% to -18.62%** (`2.651 -> 2.156 s`) | **-18.36% to -18.99%** (`2.599 -> 2.103 s`) |

`R=2` is a lower-memory isotropic alternative; consider `R=4` or `R=1, Rx=4` for large measured cases
without assuming it helps mDBC, other GPUs, later states or output-heavy runs.
Reference density diffusion can change with grid-dependent pair orientation.
Radial diffusion removes that dependence but changes the reference operator,
so it is not an accuracy-preserving shortcut. Validate long-run numerical
behavior for the intended case before adopting a different grid.

The rejected prototypes explain why fewer candidates are not sufficient:
fresh 8/16/32-particle bounding boxes reduced the large-case candidates to
about 332/386/448, but preparation and traversal made isolated interactions
**27-29% slower**. Global cell-relative-envelope row clipping was also slower
despite pruning; row-per-lane traversal regressed the measured 3D cases,
and merging self/distance guards had no robust gain. None were installed.
Static cell-box pruning was avoided because particles move between rebuilds.
No solver defaults, physics or CPU code changed in this investigation.

### CPU/GPU timing baseline

Each case runs the same physics as the corresponding example script for a
few hundred steps after a warm up run that compiles everything. Results
measured on an Intel i7-12850HX (16 cores, 24 threads) and an NVIDIA RTX
A1000 Laptop GPU (16 SMs, 4 GB, 1/32 rate `Float64`) are listed in the table
below (time per step of the time loop, output excluded).

| Case | Dim | Particles | CPU 24 threads, Float64 [ms/step] | GPU Float32 [ms/step] | Speedup Float32 | GPU Float64 [ms/step] | Speedup Float64 |
|------|-----|----------:|------------:|------------:|--------:|------------:|--------:|
| StillWedge2D_MDBC_dp0.02 | 2D | 3,027 | 1.27 | 0.217 | **5.8x** | 3.16 | 0.4x |
| DamBreak2D_MDBC_dp0.01 | 2D | 6,678 | 1.21 | 0.245 | **4.9x** | 4.16 | 0.3x |
| StillWedge2D_DBC_dp0.01 | 2D | 11,246 | 1.83 | 0.302 | **6.1x** | 8.55 | 0.2x |
| MovingSquare2D_dp0.04 | 2D | 33,020 | 7.48 | 0.710 | **10.5x** | 14.24 | 0.5x |
| MovingSquare2D_dp0.02 | 2D | 128,775 | 29.20 | 1.598 | **18.3x** | 41.63 | 0.7x |
| DamBreak3D_dp0.02 | 3D | 17,446 | 8.23 | 1.367 | **6.0x** | 33.52 | 0.2x |
| Duckling3D_MDBC_dp0.01 | 3D | 54,817 | 20.45 | 2.747 | **7.4x** | 72.35 | 0.3x |
| DamBreak3D_dp0.0085 | 3D | 171,496 | 99.78 | 15.425 | **6.5x** | 478.41 | 0.2x |
| Duckling3D_MDBC_dp0.005 | 3D | 365,656 | 161.08 | 15.746 | **10.2x** | 476.85 | 0.3x |

Notes on reading the table:

* Times are the best of 2-3 runs of the whole time stepping loop (a few
  hundred adaptive steps each), file output excluded; measured 2026-09-25.
* The RTX A1000 Laptop GPU is a small 16 SM GPU whose `Float64` throughput is
  1/32 of `Float32` — that is why `Float64` loses to 24 CPU cores here. On a
  datacenter GPU (A100/H100, 1/2 rate) `Float64` scales like `Float32` does.
* The `Float32` speedup grows with the particle count (18x at 129k particles
  in 2D, 10x at 366k in 3D) because large launches amortize the fixed
  per-kernel overhead (~16 µs on Windows/WDDM); a desktop GPU with more SMs
  will extend this trend to even larger cases.

### Boat hull in a 3D open current

[example/Boat3d.jl](example/Boat3d.jl) runs a fixed STL hull in a genuine 3D
inlet/outlet channel. The default fixture retains the principal hull from
DualSPHysics 5.4 CurrentHull, with its dry opening sealed; separate propellers
and fittings are omitted. STL preprocessing uses accelerated triangle-distance
queries and constrained particle relaxation. Both ends prescribe the reference
current and extrapolate density departures from a hydrostatic background
using mirrored interior neighborhoods. The opt-in background correction avoids
truncation bias at inlet-wall corners.

```sh
julia --project=gpu_version -t 2,0 gpu_version/example/Boat3d.jl
```

See [setup, geometry scope and validation](example/Boat3d.md) before using
custom STL units or interpreting the wake and forces. The short CUDA smoke
test is `gpu_version/test/boat_simulation.jl`; a complete two-second coarse run is recorded in
[the validation report](docs/boat_validation.md). Full-resolution hydrodynamic
convergence remains separate from these regressions.

### Current wheel and pulley (native CUDA)

[example/CurrentWheelPulley2d.jl](example/CurrentWheelPulley2d.jl) implements
`chrono/11_CurrentWheelPulley` with `:wheel` and `:pulley` variants. It retains
original CAD/particle geometry, a 1 m/s open current, analytical shafts and
an optional 6:1 pulley constraint. There is no periodic wrapping or Chrono
import. The default ParaView state shows labelled forces and a gear pointer.

```sh
julia --project=gpu_version -t 2,0 gpu_version/example/CurrentWheelPulley2d.jl
julia --project=gpu_version -t 2,0 gpu_version/test/open_boundaries.jl
julia --project=gpu_version -t 2,0 gpu_version/test/current_wheel.jl
```

Read the [validation report](docs/current_wheel_validation.md) for supported
open-boundary scope, inactive particle capacity, complete four-second runs
and comparison with the installed reference. Allocated entries include inlet
reserves and retired particles; they are not the active physical count.

### External velocities, hauling and ship (native CUDA)

[example/ExternalVelocity.jl](example/ExternalVelocity.jl) implements all five
`chrono/12_ExternalVelocity` configurations. Select `:boxes`, `:breaking_wall`,
`:many_blocks`, `:hauling` or `:ship` in its direct `let` setup. Original
particle layouts, CAD and velocity programs are bundled. The second box reads
the original CSV files; hauling uses a spring between both moving bodies;
the ship propeller is motor-driven and hinged to the freely responding hull.

`VelocitySeries` supports piecewise linear commands, right-continuous jumps
and release with `nothing`. `RigidVelocity` prescribes complete native linear
vectors and/or angular velocity, retaining contact/joint response in the other
degrees of freedom. `BodySpring` adds equal/opposite attachment forces and
torques. Put these in `RigidBodyDynamics(Velocities=(...), Springs=(...))`.
Native planar particle contacts now include Coulomb friction and restitution.
Velocity programs, body springs and planar contact material overrides must
refer to existing floating groups by positive marker. Supplied velocity series
must have matching, nonempty time and value lists.
All use CUDA and the existing floating predictor/corrector; no Chrono import.

```sh
julia --project=gpu_version -t 2,0 gpu_version/example/ExternalVelocity.jl
julia --project=gpu_version -t 2,0 gpu_version/test/rigid_velocities.jl
julia --project=gpu_version -t 2,0 gpu_version/test/external_velocity.jl
```

See [fixture provenance](example/data/external_velocity/README.md) and the
[validation report](docs/external_velocity_validation.md). The two wall cases
contain about one million particles each; their default 0.01 s output is large.
Their original CAD is displayed, while collision mechanics use sampled particles.

### Impinging jet

The DualSPHysics-based [2D impinging jet](example/ImpingingJet2d.md) constructs all geometry and simulation settings in `example/ImpingingJet2d.jl`. It uses mDBC wall ghosts, a downward fixed-density inlet and two side outlets with fixed density and extrapolated velocity. Run with `julia --project=. example/ImpingingJet2d.jl`; see the example documentation for the reference settings and a smaller run through first impact.
