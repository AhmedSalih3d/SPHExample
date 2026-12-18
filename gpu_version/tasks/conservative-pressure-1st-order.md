# 1st-Order Strictly-Central Conservative Force Projection (`GPUConservativePressure`)

Status: **Completed and GPU-validated across 2D and 3D.** All Phase 1 and Phase 2 tasks finished and verified with unit/GPU regressions (`77/77` in [conservative_pressure.jl](../test/conservative_pressure.jl), `7,758/7,758` in [case_builder.jl](../test/case_builder.jl)), 10 s 40 m hydrostatic tank benchmarks, 2D `03_WaveGeneration --quick` + ParaView comparison, and 3D `01_Sloshing` (SPHERIC Test 10).

## Formulation Summary

Project the 1st-order renormalized pressure force
`F_i^corr = -V_i B_i^{-1} ∑_j V_j (p_j - p_i) ∇_i W_ij` — filtered at solid and
moving walls by the `FreeSlipMDBCNoPenetration` normal tensor
`ε (M_w + ε I)^{-1}` (`M_w = ∑_w V_w W_{iw} (n_w ⊗ n_w)`, `ε = 0.03`, with
`wall_dir` fallback for non-contact boundary modes) — onto the nearest
strictly-central pairwise-conservative force field on top of standard symmetric SPH:

    ∑_j w_ij (e_ij e_ij^T) (λ_i - λ_j) = s_i ε (M_w + ε I)^{-1} (F_i^corr - F_i^SPH)
    ΔF_ij = clamp(w_ij ((λ_i - λ_j) · e_ij), -lim_ij, +lim_ij) e_ij

with `w_ij = |V_i V_j ∇_i W_ij · e_ij|`, `lim_ij = β |p_i + p_j| w_ij`, Neumann
(zero-flux) on the `2h` free-surface fluid zone (`ΔF_{i,fs} = 0`), Dirichlet
`λ_wall = 0` on solid walls, warm-started `ws.lambda` reordered on cell-list
rebuilds (`reorder_conservative_pressure!`), and pure-gather opposite reactions
`-ΔF_{iw}` onto `Floating` bodies (`_cp_solver_floating_reaction_kernel!`,
supporting custom `InteractionMass`).

### Why Force Projection Replaced Direct 1st-Order Area Projection

- Direct 1st-order area projection (`A_ij = (1 + δ_ij) A_ij^SPH` with full `K = 5/9` or deviatoric `K = 4/8`) multiplies the hydrostatic sum `(p_i + p_j) ≈ 800 kPa` by `B_i`-dependent corrections that weaken repulsion on compressed pairs (`B_i > I`), causing anti-restoring vertical buckling on 40 m hydrostatic tanks (`-3.42 m` full, `-7.89 m` deviatoric).
- Force projection (`K = D`: `2` floats in 2D, `3` in 3D) avoids modifying `A_ij` on `(p_i + p_j)`, eliminating buckling while keeping exact pairwise linear momentum (`F_ij = -F_ji`), exact angular momentum (`x_ij × F_ij = 0`), and 1st-order hydrostatic exactness.

## Verified Results (RTX A1000 Laptop GPU)

- **2D & 3D disordered pressurized clouds (`P0 = 50 kPa + G·x`, `54/54` CPU+GPU tests passing in [conservative_pressure.jl](../test/conservative_pressure.jl)):**
  - 2D: `P0 + G` error drops `122.12 -> 0.048` (`k = 16`, `2,500x`) and `0.00002` (`k = 40`, `6,000,000x`); `|lin| = 2.7e-11`, `|ang| = 9.7e-13`.
  - 3D: `P0 + G` error drops `27.92 -> 0.00048` (`k = 16`, `58,000x`) and `0.00001` (`k = 40`, `2,800,000x`); `|lin| = 7.4e-12`, `|ang| = 1.7e-13`.
  - Warm-start, `reorder_conservative_pressure!`, CUDA-graph `step_active` stop guard on zeroed predictor densities, and 2D/3D fluid + floating-body linear & angular momentum conservation (`< 1e-10` with custom `InteractionMass = 1.7 m₀`) all verified.
- **240 ms 2D WCSPH colliding water droplets (`N = 394`, `1,600` steps):**
  - `|V_cm| = 8.52e-17 m/s`, `|L| = 7.64e-7`, `stray = 9` (matching `Sym SPH`'s `8`).
- **10 s 40 m deep laminar hydrostatic tank (warm-started NeumannFS + WallDir):**
  - `Sym SPH`: `2*dz = -0.0025 m`, `mid_vrms = 0.10849 m/s`, `max|v| = 0.2269 m/s`.
  - `CorrectedPressure` (`B^-1`, non-conservative): `2*dz = -0.0102 m`, `mid_vrms = 0.00150 m/s`, `max|v| = 0.0538 m/s`.
  - `WarmStart ForceProj (k = 4, rho = false)`: `3.98 s`, `2*dz = -0.0036 m`, `mid_vrms = 0.00107 m/s`, `max|v| = 0.0678 m/s` (6.3x faster than cold-start `k = 48`, 30% quieter and 2.8x tighter volume drift than `CorrectedPressure`).
  - `WarmStart ForceProj (k = 4, rho = true)`: `4.38 s`, `2*dz = -0.0044 m`, `mid_vrms = 0.00104 m/s`, `max|v| = 0.0638 m/s`.
- **2D `03_WaveGeneration --quick` (`40,495` particles, `60.8 s`, ParaView verified):**
  - `ConservativePressure (k = 4, rho = false)`: `269.42 s` (`1.32x` faster than DualSPHysics 6.0 `356.55 s`), interior velocity residual `0.00426 m/s` (vs `0.00415 m/s` Corrected), interior pressure residual `0.04996 kPa` (vs `0.04999 kPa` Corrected), floor RMS `0.1099 m/s` (vs DualSPHysics `0.1254 m/s`), Stokes II phase-aligned RMSE `0.0550 m` (beats Corrected `0.0575 m` and DualSPHysics `0.1009 m`), Fenton 5th open RMSE `0.0553 m` (beats Corrected `0.0580 m` and DualSPHysics `0.1087 m`), `2*dz = -0.0105 m`, `max|v| = 1.535 m/s`.
  - `ConservativePressure (k = 4, rho = true)`: `275.17 s`, interior velocity `0.00416 m/s`, interior pressure `0.04825 kPa` (cleanest!), floor RMS `0.1091 m/s`, Stokes II aligned `0.0615 m`, `2*dz = -0.0159 m`.
- **3D `01_Sloshing` (SPHERIC Test 10, `dp = 0.010 m`, `57,728` particles, `8.30 s`):**
  - DualSPHysics v6.0: peak `10,213 Pa` (`t = 5.71 s`), RMSE vs experiment `758.9 Pa`.
  - `Sym SPH` baseline: peak `11,670 Pa` (`t = 2.43 s`), RMSE vs experiment `717.5 Pa`.
  - `ConservativePressure (k = 4, rho = false)`: peak `10,197 Pa` (`t = 2.43 s`), RMSE vs experiment `696.6 Pa`.
  - `ConservativePressure (k = 4, rho = true)`: peak `9,700 Pa` (`t = 2.43 s`), RMSE vs experiment **`620.6 Pa`** (13.5% better than Sym SPH, 18.2% better than DualSPHysics 6.0).

## Phase 2 Upgrades: Pairwise-Conservative `K = 1` Continuity & Zero-Shear Bulk Divergence Damping

Built on top of the `72bf6958` kernel optimizations (compact upper-triangular `dmat`/`dinv`, radial gradient factors, zero-copy reorder swap, 256-thread updates), gated on compile-time `Val{ApplyDensity}` and `Val{UseBulk}` with lazy optional workspace buffers (zero overhead when disabled):

1. **Fused `K = 1` Pairwise-Conservative 1st-Order Continuity (`apply_to_density = true`):**
   - Solves pure-Neumann scalar Graph-Laplacian `∑_{j active fluid} w_ij (μ_i - μ_j) = s_i V_i (-tr(B_i^{-1} ∇v_i) - (∇·v)_i^SPH)` fused inside the exact same neighbor traversal (`+0.14 ms` on 3D 15.6k cloud), with warm-started `ws.mu` zero-copy reordered in `reorder_conservative_pressure!`.
   - Enforces exact discrete global volume conservation `∑ (V_i/ρ_i) Δ(dρ_i/dt) == 0` (`< 1e-12`).
   - On 2D `03_WaveGeneration --quick`: cuts volume drift `20×` (`-15.9 mm -> -0.81 mm`) and achieves `0.04649 kPa` interior pressure residual (record). Defaults to `false` because thin-sheet violent wall impacts (`3D Sloshing`, 9 particles deep) carry large wall-impact net compression sums where pure-Neumann fluid-only `K = 1` spreads compression into the interior (`700.3 Pa` vs `613.5 Pa`).
2. **Zero-Shear 1st-Order Bulk Divergence Damping (`bulk_viscosity >= 0`):**
   - Evaluates `p_bulk,i = -(s_i α_bulk ρ_i c_0 h) tr(B_i^{-1} ∇v_i)` (`0` on free surfaces), computes `gb = ∑_{j ∈ Fluid} V_j (p_bulk,j - p_bulk,i) ∇W_ij` with **homogeneous Neumann at solid walls** (`p_bulk,w = p_bulk,i`, preventing wall-suction cliffs), and injects `F_bulk = -V_i (s_i B_i^{-1} gb)` into the strictly-central Block-PCG force target (`< 1%` marginal GPU cost).
   - Preserves machine-zero force on incompressible linear shear (`< 1e-10` CPU, `< 1e-9` GPU), strictly dissipative damping on acoustic standing waves (`dot(v, a_bulk) < 0`), and exact joint fluid + floating linear & angular momentum conservation.
   - **2D `03_WaveGeneration --quick` (`bulk_viscosity = 0.15`, `DivClean = off`):** beats `DivClean = on` across the board — `0.00383 m/s` interior velocity residual (`-10%`), `0.1076 m/s` floor RMS, `1.682 m/s` `max|v|` (`-17%`), `H = 3.052 m` vs exact `3.000 m` (`-58%` overshoot), `-0.85 mm` volume drift (`-2.52 mm` mean_y with `K = 1` continuity), in `270.8 s`.
   - **3D `01_Sloshing` (SPHERIC Test 10, `dp = 0.010 m`):**
     - `bulk_viscosity = 0.15`, `DivClean = off`: peak `8,640 Pa`, RMSE `715.6 Pa` in `451.0 s` (`1.44×` faster than `DivClean = on`).
     - `bulk_viscosity = 0.15` + `DivClean = on`: peak **`7,434.1 Pa`** (`t = 2.42 s`, `-25%` vs `CP` `9,901 Pa`, `-36%` vs `Sym SPH` `11,670 Pa`) and **`613.5 Pa`** Sensor 1 RMSE (**all-time record, 19.2% better than DualSPHysics 6.0** `758.9 Pa`).

## Completed Checklist

1. [x] Validated warm-started Block-PCG (`k = 2, 4, 6, 8`) on the 10 s 40 m hydrostatic tank.
2. [x] Added wall-normal `ε (M_w + ε I)^{-1}` filter, warm-start reorder, CUDA-graph `step_active` guard, and floating-body reaction transfer tests (`77/77` passing in [conservative_pressure.jl](../test/conservative_pressure.jl)).
3. [x] Validated `03_WaveGeneration --conservative-pressure --quick` + ParaView comparison (`WaveGenerationComparison.png`, `WaveDiagnostics.png`, `PressureComparison.png`).
4. [x] Upgraded `apply_to_density = true` to fused pure-Neumann `K = 1` pairwise-conservative continuity and added zero-shear 1st-order `bulk_viscosity` divergence damping, validated across both 2D `03_WaveGeneration` and 3D `01_Sloshing`.
5. [x] Implemented pure-gather floating-body reaction transfer (`_cp_solver_floating_reaction_kernel!`) preserving exact joint fluid + floating linear and angular momentum.
6. [x] Exposed `ConservativePressure` (including `bulkViscosity`) in [LiveViewerCaseBuilder.jl](../src/LiveViewerCaseBuilder.jl), [builder.html](../web/builder.html), [builder.js](../web/builder.js), [case_builder.jl](../test/case_builder.jl) (`7,758/7,758` passing), [WaveGeneration.jl](../benchmark/dualsphysics_wave_generation/WaveGeneration.jl), [Sloshing.jl](../benchmark/dualsphysics_sloshing/Sloshing.jl), and [gpu_version/README.md](../README.md).
