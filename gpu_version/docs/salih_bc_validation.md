# SalihBC + ConservativePressure — Visual Validation Atlas (Minor-Recall Guide)

**Branch:** `agents/cuda-optimized-gpu-version`  
**Campaign commits:** `7d6c7f54` → `9030bcc8` → `98c9ed8e` → `68d74175` → `8b9edff6` → `61337c0b` → `c63f51e8` → `b47cfbc9` → `6ae933ff` → `396ccb9d`  
**Regression verification at `396ccb9d`:** `1,510 / 1,510` passing (`917` in [test/salih_bc.jl](../test/salih_bc.jl), `579` in [test/conservative_pressure.jl](../test/conservative_pressure.jl), `14` in [test_square_drag.jl](../validation%20cases/spheric_test_06/test_square_drag.jl)).

This guide documents the complete `Testing BC'` validation and formulation campaign through **14 self-contained figures** under [images/salih_bc_validation/](./images/salih_bc_validation). Every figure is annotated directly with before/after metrics, physical causes, and visual takeaways so you can recall and assess each improvement in seconds.

---

## 30-Second Executive Recap

1. **Geometry-free `SalihBC` (`7d6c7f54`, `8b9edff6`, `61337c0b`):** Requires **zero `GhostPoints` and zero `GhostNormals`** across fixed, moving, and curved floating walls. On drop-in multi-physics benchmarks with zero parameter tuning, it runs **`1.48×` faster** than `UpdatedMDBC` on SPHERIC Test 05 (and uncovered/fixed the exact normal-only wall-acceleration Neumann BC `g_eff = g - (a_b · n̂) n̂`), cuts Test 10 sloshing pressure RMSE **`1.49×`** vs `NoMDBC` and **`1.28×`** vs `UpdatedMDBC` (`429.3 → 368.8 → 289.0 Pa`), and matches/beats `UpdatedMDBC` on curved floating heave in Test 14 (`21.14 → 20.67 mm`).
2. **Dimensionless, Galilean-invariant unified shifting (`b47cfbc9`, `6ae933ff`):** Replacing dimensional `3000 Pa` with `p_s = C_s ρ₀ c₀²` (`C_s = 0.001875`) eliminated Test 03 vortex collapse; replacing frame-dependent `:zero_work` (`6.32%` Galilean boost error and cavity streamline worms) with `:wall_tangential` (`1.26%`), `:transport_velocity` (`1.58%`), and `:conservative_ale` (`1.21%`, conserving mass, linear momentum, KE neutrality, volume, and Galilean invariance to `10⁻¹⁵–10⁻¹⁷`) unified moving-body and recirculating-flow physics.
3. **Commit `396ccb9d` triple breakthrough (`V₀`, Sun 2019 Eq. 14 ALE, `cvisc = 0.0`):**
   - Constant geometric reference volume `V₀ = m₀ / ρ₀` in `∇C_i` eliminates spurious shifting up pressure/density gradients on uniform lattices.
   - Sun et al. (2019) Eq. 14 ratchet-free ALE continuity cuts 35 s Test 03 density drift **`24–25×`** (`+7.47% → +0.30%`) and pushes Ghia (1982) RMSE to **`0.0285 / 0.0337` (`:transport_velocity`)** and **`0.0303 / 0.0356` (`:conservative_ale`)** — **beating `SimpleMDBC + RK4 + ConsistentShifting` (`0.0364 / 0.0442`) with zero ghost normals and `out = 0`**.
   - Setting `conservative_viscosity = 0.0` in `MovingSquare.jl` removes wall–wall `β = 1` shear dilution, cutting `:wall_tangential` Test 06 `Cd_v` RMSE **`-35%`** (`0.0799 → 0.0517`) and `Cd_p` RMSE **`-18%`** (`0.2272 → 0.1860`).

---

## Quick Figure Index

| # | Figure | Primary Purpose for Recall |
|---:|---|---|
| 01 | [Executive Improvement Scorecard & Matrix](#figure-01--executive-scorecard-commit-roadmap--capability-matrix) | One-page before→after error drops, commit map, and mode comparison table |
| 02 | [Physics & Operator Schematics](#figure-02--physics--operator-mechanism-schematics) | Visual diagrams of `SalihBC`, rising-gate `a_b·n̂`, shifting modes, and `396ccb9d` |
| 03 | [Master 3×3 Cross-Case Validation Dashboard](#figure-03--master-33-cross-case-validation-dashboard) | All benchmarks on one unified 9-panel dashboard |
| 04 | [Test 03 Cavity Progression Curves](#figure-04--spheric-test-03-lid-driven-cavity-complete-progression) | Step-by-step `u(0.5,y)`, `v(x,0.5)`, `KE(t)` from `0.1760` down to `0.0285` |
| 05 | [Test 03 2D ParaView Particle Gallery](#figure-05--spheric-test-03-2d-paraview-particle--microstructure-gallery) | Direct visual proof: collapsed vortex → streamline worms → uniform lattice |
| 06 | [Commit `396ccb9d` Density-Ratchet Breakthrough](#figure-06--commit-396ccb9d-breakthrough-25-less-density-drift--beating-simplemdbc) | Before/after Sun (2019) Eq. 14 + `V₀` drift (`+7.47% → +0.30%`) & RMSE leap |
| 07 | [Test 06 Moving Square Operator Evolution](#figure-07--spheric-test-06-moving-square-operator-evolution-re--100) | Full drag curves (`Cd_p`, `Cd_v`, `Cd_tot`) with steady zooms & RMSE bars |
| 08 | [Test 06 2D Wake, Density & Corner Gaps](#figure-08--spheric-test-06-2d-wake-density--corner-boundary-layer-microstructure) | Direct `t = 4.0 s` 2D particle wake, `Δρ`, and leading-top corner zoom |
| 09 | [Test 06 Zero-Tuning Reynolds Sweep](#figure-09--spheric-test-06-zero-tuning-reynolds-sweep-re--50-100-150) | `Re = 50, 100, 150` validation across a `3×` viscosity range with fixed parameters |
| 10 | [Test 05 Wet-Bed Dam Break & Rising Gate](#figure-10--spheric-test-05-wet-bed-dam-break-d--18-mm) | Side-by-side ParaView plunging jets + 7 Janosi snapshots + `1.48×` speedup |
| 11 | [Test 10 Rolling Sloshing Wave Impact](#figure-11--spheric-test-10-rolling-sloshing-tank-wave-impact) | ParaView tank pressure renders + 3 zoomed violent impacts (`-93%` peak spike error) |
| 12 | [Test 14 Curved Floating Body Free Heave](#figure-12--spheric-test-14-curved-floating-body-free-heave-2d) | Curved moving hull without ghost normals (`21.14 → 20.67 mm`) + ParaView render |
| 13 | [Combined Square-in-Cavity Galilean Litmus & Invariants](#figure-13--combined-square-in-cavity-galilean-invariance--float64-invariants) | `+2 m/s` frame-invariance test (`6.32% → 1.21%`) & `10⁻¹⁵–10⁻¹⁷` invariants |
| 14 | [15-Case Operator Ablation & Final Mode Selector](#figure-14--15-case-operator-ablation-matrix--final-mode-selection-guide) | Component-by-component ablation proof & practical mode selection guide |

---

## Part I — Executive Overview & Physics Mechanisms

### Figure 01 — Executive Scorecard, Commit Roadmap & Capability Matrix

![Figure 01 — Executive Minor-Recall Scorecard](./images/salih_bc_validation/01_improvement_roadmap_scorecard.png)

- **Panel (a):** Every major quantitative gain normalized against its starting baseline — `-84%` on Test 03 cavity velocity RMSE, `25×` less density drift, `5.2×` lower Galilean boost error, `-44%` Test 06 `Cd_p`, `-35%` to `-42%` Test 06 `Cd_v`, `-93%` Test 10 sloshing spike overshoot, and `-100%` Test 05 rising-gate suction bias.
- **Panel (b):** Chronological commit timeline (`7d6c7f54` → `396ccb9d`) linking each commit hash directly to the physical problem it solved.
- **Panel (c):** Color-coded capability matrix comparing legacy `SimpleMDBC + RK4`, `:zero_work`, old vs fixed `:wall_tangential`, `:transport_velocity`, and `:conservative_ale` across conservation, frame invariance, and zero-tuning benchmark accuracy.

### Figure 02 — Physics & Operator Mechanism Schematics

![Figure 02 — Physics & Operator Schematics](./images/salih_bc_validation/02_physics_salihbc_and_shifting_schematics.png)

- **Panel (a):** Why `SalihBC` eliminates precomputed `GhostPoints`/`GhostNormals` and discontinuous `90°` corner reflections via single-pass fluid-centroid normals `n̂ = r_bf / |r_bf|` and bounded layer-depth extrapolation `d_w / y_f`.
- **Panel (b):** Why full `g - a_b` created `-1,915 Pa` tensile suction on the rising vertical gate in Test 05 (`a_{b,y} = +18.75 m/s²`), and how normal-only projection `g_eff = g - (a_b · n̂) n̂` (`61337c0b`) restores the exact continuum impermeability Neumann BC.
- **Panel (c):** Why `:zero_work` (`F_shift ⊥ v_i`) cannot separate particles along circular streamlines (causing cavity worms) and breaks Galilean invariance, contrasted with unified wall-tangential projection `P_w = I - M_w`.
- **Panel (d):** The three surgical fixes in commit `396ccb9d`: removing wall–wall `β = 1` shear dilution (`cvisc = 0.0`), constant geometric `V₀` in `∇C_i`, and Sun et al. (2019) Eq. 14 ratchet-free ALE continuity.

### Figure 03 — Master 3×3 Cross-Case Validation Dashboard

![Figure 03 — Master 3x3 Cross-Case Validation Dashboard](./images/salih_bc_validation/03_master_cross_case_comparison.png)

- Single-glance synthesis of all key curves post-`396ccb9d`: Test 06 `Cd_p` / `Cd_v` / `Re` sweep (row 1), Test 03 centerlines & `25×` drift collapse (row 2), and Test 10 sloshing, Test 14 curved heave, and Combined Square-in-Cavity Galilean boost (row 3).

---

## Part II — Internal Recirculating Flow: SPHERIC Test 03 (Lid-Driven Cavity, Re = 1000)

### Figure 04 — SPHERIC Test 03 Lid-Driven Cavity Complete Progression

![Figure 04 — SPHERIC Test 03 Progression Curves](./images/salih_bc_validation/04_test03_cavity_progression_curves.png)

- **What broke before:** Carrying `MovingSquare`'s dimensional `3000 Pa` `:zero_work` shifting into `c₀ = 10 m/s` cavity flow made shifting `18×` larger than the physical pressure drop (`u_RMSE = 0.1760`, oscillating `KE = 0.0196`). Making `C_s = 0.001875` dimensionless stopped vortex collapse (`0.1527`), but `:zero_work` still left streamline worms.
- **What changed:** Switching to `:wall_tangential` immediately cut `u_RMSE` by `-74%` (`0.0459`), setting `cvisc = 0.0` reached `0.0388` (with `V₀`), and adding Sun (2019) Eq. 14 ALE continuity pushed `:transport_velocity` to **`0.0285 / 0.0337`** and `:conservative_ale` to **`0.0303 / 0.0356`** — both outperforming `SimpleMDBC + RK4 + ConsistentShifting` (`0.0364 / 0.0442`) with `out = 0` and zero ghost normals.

### Figure 05 — SPHERIC Test 03 2D ParaView Particle & Microstructure Gallery

![Figure 05 — SPHERIC Test 03 2D Particle Gallery](./images/salih_bc_validation/05_test03_cavity_2d_particle_gallery.png)

- **What to look for:** Compare the bottom zoomed particle-microstructure row left-to-right:
  1. `Old 3000 Pa :zero_work`: torn swirling streak detaching from the left wall and collapsed primary vortex.
  2. `Nondim Cs :zero_work`: unmistakable streamline-aligned particle "worms" filling the recirculating band.
  3. `:wall_tangential` (`cv=0.5` → `cv=0.0`): worms vanish and the primary + secondary corner vortices snap into crisp Ghia alignment with `0` escaped particles.
  4. Advection shifting (`ConsALE` / `TVF`): crystal-uniform particle lattice across the entire domain.

### Figure 06 — Commit `396ccb9d` Breakthrough: 25× Less Density Drift & Beating SimpleMDBC

![Figure 06 — Commit 396ccb9d Density Ratchet Breakthrough](./images/salih_bc_validation/06_test03_density_ratchet_breakthrough.png)

- **What broke before (`6ae933ff`):** Under one-sided difference ALE continuity, both `:transport_velocity` and `:conservative_ale` drifted `+7.45%` to `+7.47%` in mean density over 35 s (`ρ ≈ 1075 kg/m³`), causing a `t = 20 s` KE overshoot and degrading Ghia RMSE to `0.0799 / 0.0803`.
- **What changed (`396ccb9d`):** Upgrading `_cp_apply_tv_ale_kernel!` to Sun et al. (2019) Eq. 14 + fluid–wall partner and enforcing constant `V₀` in `∇C_i` slashed 35 s drift **`24–25×`** (`+0.31%` / `+0.30%`, `ConsALE` tightly bounded in `[1000.9, 1013.0]`) and cut Ghia RMSE by **`-64%`** (`0.0803 → 0.0285 / 0.0303`).

---

## Part III — Moving-Body Drag & Wake: SPHERIC Test 06 (Moving Square)

> **Reference note:** The official viscous table is the shear about one grid cell away from the square, not the friction on it. The figures below compare against that table and predate the compact kernel. The [case README](<../validation cases/spheric_test_06/README.md#viscous-drag>) has a wall-resolved reference and current results.

### Figure 07 — SPHERIC Test 06 Moving Square Operator Evolution (Re = 100)

![Figure 07 — SPHERIC Test 06 Operator Evolution](./images/salih_bc_validation/07_test06_movingsquare_evolution.png)

- **What to look for:**
  - In **Panel (a) steady zoom (`[2.0, 6.5] s`)**, compare the severe acoustic oscillations of `Standard WCSPH` and `CP no-PPE` against the flat, quiet `FD`-matching band achieved once Helmholtz PPE + `SalihBC` + `ConservativePressure` are active.
  - In **Panel (b) steady zoom (`[1.5, 7.5] s`)**, observe how `Old :wall_tangential (cv = 0.5)` sagged to `~0.105` (vs FD `0.188`) due to wall–wall `β = 1` shear dilution, while `Fixed :wall_tangential (cv = 0.0, DEFAULT)` and `TVF (Cs = 0.003)` recover the FD viscous curve (`-35%` to `-42%` `Cd_v` RMSE) while also beating `:zero_work` on `Cd_p` (`0.1860` vs `0.2125`) and `Cd_tot` (`0.1929` vs `0.2114`).

### Figure 08 — SPHERIC Test 06 2D Wake, Density & Corner Boundary-Layer Microstructure

![Figure 08 — SPHERIC Test 06 2D Wake & Corner Gaps](./images/salih_bc_validation/08_test06_movingsquare_wake_and_gaps.png)

- **What to look for:** Direct `t = 4.0 s` particle fields in the square-centered frame showing wake speed (row 1), tight density/pressure fluctuation `Δρ` (row 2), and zoomed leading-top corner particle spacing (row 3) — documenting the legacy shifting wall-detachment voids/gaps that motivated `SalihBC` + multi-wall-tangential `ConservativePressure`.

### Figure 09 — SPHERIC Test 06 Zero-Tuning Reynolds Sweep (Re = 50, 100, 150)

![Figure 09 — SPHERIC Test 06 Reynolds Sweep](./images/salih_bc_validation/09_test06_reynolds_sweep_zero_tuning.png)

- **What to look for:** Across a **`3×` viscosity range** (`ν₀ = 0.02, 0.01, 0.0067`) with zero solver constants changed, `SalihBC + ConservativePressure` tracks all three FD reference viscous and pressure drag curves smoothly (`Cd_p` RMSE `0.195–0.203`, `Cd_v` RMSE `0.015` at `Re = 100` and `0.018` at `Re = 150`).

---

## Part IV — Multi-Physics Free-Surface, Impact & Curved-Body Drop-In Tests

### Figure 10 — SPHERIC Test 05 Wet-Bed Dam Break (d = 18 mm)

![Figure 10 — SPHERIC Test 05 Wet-Bed Dam Break](./images/salih_bc_validation/10_test05_wetbed_dambreak.png)

- **Top row:** Side-by-side ParaView plunging-jet particle renders (`NoMDBC`, `UpdatedMDBC`, `SalihBC`) confirming matched bore geometry and plunging crest height (`SalihBC` `81 mm` vs `UpdatedMDBC` `76 mm` vs Janosi Exp `90 mm` at `t = 0.343 s`).
- **Bottom grid & summary:** All 7 experimental free-surface snapshots (`t = 0.156–0.531 s`), **`1.48×` faster runtime** than `UpdatedMDBC` (`18.82 s` vs `27.76 s`) with zero ghost buffers, and the exact normal-only wall acceleration discovery (`61337c0b`) that eliminated `-1,915 Pa` tangential gate suction.

### Figure 11 — SPHERIC Test 10 Rolling Sloshing Tank Wave Impact

![Figure 11 — SPHERIC Test 10 Sloshing Impact](./images/salih_bc_validation/11_test10_sloshing_impact.png)

- **Top row:** Side-by-side ParaView pressure renders across `NoMDBC`, `UpdatedMDBC`, and `SalihBC`.
- **Middle & bottom zooms:** Across all three violent rolling-tank wall impacts, pure drop-in `SalihBC` (zero ghosts, zero tuning) achieves **`289.0 Pa` RMSE** — **`1.49×` lower than `NoMDBC` (`429.3 Pa`)** and **`1.28×` lower than `UpdatedMDBC` (`368.8 Pa`)** — while cutting the `8,078 Pa` unphysical `NoMDBC` pressure spike overshoot by **`-93%`** (`3,779 Pa` vs experiment `3,478 Pa`).

### Figure 12 — SPHERIC Test 14 Curved Floating Body Free Heave (2D)

![Figure 12 — SPHERIC Test 14 Curved Floating Heave](./images/salih_bc_validation/12_test14_curved_free_heave.png)

- **Why this validates curved geometry:** Traditional MDBC requires precomputed analytic or STL ghost normals mapped onto every curved hull particle. Drop-in `SalihBC` (`8b9edff6`) computes smooth fluid-centroid normals on the fly for `Floating` rigid bodies, matching `UpdatedMDBC` within `±1.2 mm` across 4.5 s and slightly improving experimental RMSE (`21.14 → 20.67 mm`) with zero ghost buffers.

---

## Part V — Galilean Invariance, Machine-Precision Conservation & Ablation Proof

### Figure 13 — Combined Square-in-Cavity Galilean Invariance & Float64 Invariants

![Figure 13 — Combined Square-in-Cavity & Exact Invariants](./images/salih_bc_validation/13_galilean_invariance_and_invariants.png)

- **Combined litmus test (`4 m × 2 m` tank, sliding lid `U_lid = 1.0 m/s`, translating square `U_sq = 0.5 m/s`, `+2 m/s` uniform Galilean boost):** Exposes `:zero_work`'s `6.32%` frame-invariance failure (`5.2×` worse) while confirming `:wall_tangential` (`1.26%`), `:transport_velocity` (`1.58%`), and `:conservative_ale` (`1.21%`) preserve Galilean consistency.
- **Exact Float64 discrete invariants (Unit Test #15):** Global mass (`3.55e-15`), linear momentum (`8.88e-15`), kinetic-energy neutrality (`5.33e-15`), fluid volume (`1.56e-17`), Galilean boost (`5.59e-16`), and TVF pairwise momentum (`2.68e-14`).

### Figure 14 — 15-Case Operator Ablation Matrix & Final Mode Selection Guide

![Figure 14 — Operator Ablation & Final Selection Guide](./images/salih_bc_validation/14_ablation_and_final_verdict.png)

- **Panel (a):** Removing any single core operator (`ConservativePressure`, `Block-PCG`, `SalihBC`, `salih_consistent_operators`, `Helmholtz PPE`, or `velocity_filter`) measurably degrades `Cd_p` and/or `Cd_v` — proving every remaining term earns its keep.
- **Panel (b):** Direct `L/dp = 40` proof of commit `396ccb9d`'s `cvisc = 0.5 → 0.0` recovery across `:wall_tangential`, `:transport_velocity`, and `:conservative_ale`.
- **Panel (c):** Quick practical mode selector for future simulations.

---

## Reproduction & Verification Commands

Run from the repository root (`C:\git\SPHExample`):

```bash
# Focused unit & GPU integration tests (1,510 assertions)
julia --project=gpu_version gpu_version/test/salih_bc.jl
julia --project=gpu_version gpu_version/test/conservative_pressure.jl
julia --project=gpu_version "gpu_version/validation cases/spheric_test_06/test_square_drag.jl"

# Benchmarks
julia --project=gpu_version "gpu_version/validation cases/spheric_test_06/MovingSquare.jl"
julia --project=gpu_version "gpu_version/validation cases/spheric_test_03/LidDrivenCavity.jl"
julia --project=gpu_version "gpu_version/validation cases/spheric_test_05/WetBedDamBreak.jl"
julia --project=gpu_version "gpu_version/validation cases/spheric_test_10/SloshingImpact.jl"
julia --project=gpu_version "gpu_version/validation cases/spheric_test_14/FreeHeave2D.jl"
```
