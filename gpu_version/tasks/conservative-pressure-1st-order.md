# 1st-Order Strictly-Central Conservative Force Projection (`GPUConservativePressure`)

Status: **Completed and GPU-validated across 2D and 3D.** All 6 tasks finished and verified with unit/GPU regressions (`54/54` in [conservative_pressure.jl](../test/conservative_pressure.jl), `7,758/7,758` in [case_builder.jl](../test/case_builder.jl)), 10 s 40 m hydrostatic tank benchmarks, 2D `03_WaveGeneration --quick` + ParaView comparison, and 3D `01_Sloshing` (SPHERIC Test 10).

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

## Completed Checklist

1. [x] Validated warm-started Block-PCG (`k = 2, 4, 6, 8`) on the 10 s 40 m hydrostatic tank.
2. [x] Added wall-normal `ε (M_w + ε I)^{-1}` filter, warm-start reorder, CUDA-graph `step_active` guard, and floating-body reaction transfer tests (`54/54` passing in [conservative_pressure.jl](../test/conservative_pressure.jl)).
3. [x] Validated `03_WaveGeneration --conservative-pressure --quick` + ParaView comparison (`WaveGenerationComparison.png`, `WaveDiagnostics.png`, `PressureComparison.png`).
4. [x] Evaluated `apply_to_density` (`false` vs `true`) on both 2D `03_WaveGeneration` and 3D `01_Sloshing`.
5. [x] Implemented pure-gather floating-body reaction transfer (`_cp_solver_floating_reaction_kernel!`) preserving exact joint fluid + floating linear and angular momentum.
6. [x] Exposed `ConservativePressure` in [LiveViewerCaseBuilder.jl](../src/LiveViewerCaseBuilder.jl), [builder.html](../web/builder.html), [builder.js](../web/builder.js), [case_builder.jl](../test/case_builder.jl) (`7,758/7,758` passing), [Sloshing.jl](../benchmark/dualsphysics_sloshing/Sloshing.jl), and [gpu_version/README.md](../README.md).
