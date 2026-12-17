# 1st-Order Strictly-Central Conservative Force Projection (`GPUConservativePressure`)

Status: Core GPU implementation (`K = D` Block-PCG force projection with Neumann free-surface, Dirichlet solid-wall boundaries, and warm-start `ws.lambda` reordering) implemented in [GPUConservativePressure.jl](../src/GPUConservativePressure.jl) and [SPHCellList.jl](../src/SPHCellList.jl). Cold-start 2D/3D CPU+GPU unit tests (`40/40`) and cold-start 10 s 40 m hydrostatic tank validation completed; warm-start validation and full `03_WaveGeneration` + ParaView comparison remain.

## Formulation Summary

Project the 1st-order renormalized pressure force
`F_i^corr = -V_i B_i^{-1} ∑_j V_j (p_j - p_i) ∇_i W_ij` onto the nearest
strictly-central pairwise-conservative force field on top of standard symmetric SPH:

    ∑_j w_ij (e_ij e_ij^T) (λ_i - λ_j) = s_i (F_i^corr - F_i^SPH)
    ΔF_ij = clamp(w_ij ((λ_i - λ_j) · e_ij), -lim_ij, +lim_ij) e_ij

with `w_ij = |V_i V_j ∇_i W_ij · e_ij|`, `lim_ij = β |p_i + p_j| w_ij`, Neumann
(zero-flux) on the `2h` free-surface fluid zone (`ΔF_{i,fs} = 0`), and Dirichlet
`λ_wall = 0` on solid walls so hydrostatic column reactions transfer strictly
into fixed boundaries.

### Why Force Projection Replaced Direct 1st-Order Area Projection

- Direct 1st-order area projection (`A_ij = (1 + δ_ij) A_ij^SPH` with full `K = 5/9` or deviatoric `K = 4/8`) multiplies the hydrostatic sum `(p_i + p_j) ≈ 800 kPa` by `B_i`-dependent corrections that weaken repulsion on compressed pairs (`B_i > I`), causing anti-restoring vertical buckling on 40 m hydrostatic tanks (`-3.42 m` full, `-7.89 m` deviatoric).
- Force projection (`K = D`: `2` floats in 2D, `3` in 3D) avoids modifying `A_ij` on `(p_i + p_j)`, eliminating buckling while keeping exact pairwise linear momentum (`F_ij = -F_ji`), exact angular momentum (`x_ij × F_ij = 0`), and 1st-order hydrostatic exactness.

## Completed Evidence

- **2D & 3D disordered pressurized clouds (`P0 = 50 kPa + G·x`, `40/40` CPU+GPU tests passing in [conservative_pressure.jl](../test/conservative_pressure.jl)):**
  - 2D: `P0 + G` error drops `122.12 -> 0.048` (`k = 16`, `2,500x`) and `0.00002` (`k = 40`, `6,000,000x`); `|lin| = 2.7e-11`, `|ang| = 9.7e-13`.
  - 3D: `P0 + G` error drops `27.92 -> 0.00048` (`k = 16`, `58,000x`) and `0.00001` (`k = 40`, `2,800,000x`); `|lin| = 7.4e-12`, `|ang| = 1.7e-13`.
- **240 ms 2D WCSPH colliding water droplets (`N = 394`, `1,600` steps):**
  - `|V_cm| = 8.52e-17 m/s`, `|L| = 7.64e-7`, `stray = 9` (matching `Sym SPH`'s `8`).
- **10 s 40 m deep laminar hydrostatic tank (cold-start NeumannFS + WallDir):**
  - `Sym SPH`: `2*dz = -0.0025 m`, `mid_vrms = 0.10849 m/s`, `max|v| = 0.2269 m/s`.
  - `CorrectedPressure` (`B^-1`, non-conservative): `2*dz = -0.0102 m`, `mid_vrms = 0.00150 m/s`, `max|v| = 0.0538 m/s`.
  - `ForceProj (k = 32, conservative)`: `2*dz = -0.0051 m`, `mid_vrms = 0.00267 m/s`, `max|v| = 0.0750 m/s`.
  - `ForceProj (k = 48, conservative)`: `2*dz = -0.0045 m`, `mid_vrms = 0.00100 m/s`, `max|v| = 0.0721 m/s` (quieter and 2.3x less volume drift than `CorrectedPressure`!).

## Remaining Tasks

1. **Validate warm-started Block-PCG (`k = 4, 6, 8`) on the 10 s 40 m hydrostatic tank:** Confirm warm-starting `ws.lambda` (with `reorder_conservative_pressure!` across cell-list rebuilds) matches cold-start `k = 48` (`mid_vrms ~ 0.001 m/s`, `2*dz ~ -0.0045 m`) at 6x–12x fewer iterations per half-step, and check whether step-0 needs a single cold warmup (`k = 32`) or converges automatically within the first few milliseconds.
2. **Re-run unit & solver regression tests:** Verify `gpu_version/test/conservative_pressure.jl` (`40/40`) plus add a focused warm-start + cell-list-reorder GPU regression test (covering `reorder_conservative_pressure!` and `step_active(step)` CUDA-graph capture).
3. **Run `03_WaveGeneration --conservative-pressure --quick` + ParaView comparison:** Benchmark wall-clock time, wave gauge RMSE vs DualSPHysics 6.0 / Stokes II / Fenton 5th-order, pressure probe RMSE, floor-layer speed, and interior velocity/pressure fluctuations in `WaveGenerationComparison.png`, `WaveDiagnostics.png`, and `PressureComparison.png`, targeting `~0.004 m/s` interior smoothness with exact conservation.
4. **Verify density-field behavior (`apply_to_density` & continuity):** Compare `apply_to_density = false` vs `true` on both `03_WaveGeneration --quick` and a momentum-critical free-surface impact / floating-body case (e.g., `01_Sloshing` or `04_WaveRunup`) to confirm whether `B^-1` continuity helps or hurts volume/density smoothness in long dynamic runs.
5. **Integrate across additional cases & LiveViewer / CaseBuilder:** Expose `SimConservativePressure` cleanly in `LiveViewerCaseBuilder` / `gpu_version/README.md`, and run representative cases (`01_Sloshing`, `04_WaveRunup`, 3D hydrostatic/dam break) before deciding whether to promote it as a standard option alongside `CorrectedPressure`.
6. **Check floating-body force transfer:** When `Floating` wall particles are present, ensure fluid–floating wall reaction forces (`ΔF_{iw}`) are accumulated onto the floating body so fluid+floating linear and angular momentum remain jointly conserved.
