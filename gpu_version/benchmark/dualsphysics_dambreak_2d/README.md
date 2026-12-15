# DualSPHysics 2D Dam Break Benchmark

GPU reproduction of the DualSPHysics [Dambreak 2D](https://dualsphysics.github.io/docs/benchmarks/dambreak_2d/) benchmark (Koshizuka & Oka, 1996) using `SPHExampleGPU`.

## Configuration

Matches `Dambreak2D_Def.xml`:

- **Tank**: 4.0 m × 3.0 m open-top tank, 4 boundary layers (`vdp = 0,1,2,3`), `Dp = 0.01 m` (4,028 boundary particles).
- **Water column**: 1.0 m × 2.0 m against the left wall, overwritten on `x = 0` and `z = 0` by the tank (20,000 fluid particles).
- **mDBC**: `hdp` wall surface `0.5 * Dp = 0.005 m` inwards (`x = 0.005`, `z = 0.005`, `x = 3.995`), `SimpleMDBC` default (switchable via `SPH_MDBC`).
- **Physics & numerics**: `ρ₀ = 999 kg/m³`, `g = 9.81 m/s²`, `γ = 7`, `h = 1.3 * √2 * Dp ≈ 0.018385 m` (Wendland C2), `c₀ = 20 * √(g * 2) ≈ 88.59 m/s`, `CFL = 0.2`, `SymplecticTimeStepping()`, `FourtakasDensityDiffusion()` (`δᵩ = 0.1`), `ArtificialViscosity(α = 1e-6 * 8 / (h * c₀); boundary_factor = 1)` (`α ≈ 4.91e-6`), hydrostatic initial density (`rhopgradient = 2`).
- **Duration & output**: `TimeMax = 1.5 s`, `TimeOut = 0.01 s` (150 frames), horizontal SWL gauge at `z = 0.03 m` (`x ∈ [-0.05, 4.05]`, spacing `0.5 * Dp`).

## Running

From the repository root:

```bash
julia --project=gpu_version gpu_version/benchmark/dualsphysics_dambreak_2d/Dambreak2D.jl
```

To compare directly against a DualSPHysics run, point `DUALSPHYSICS_CSV` to DualSPHysics's `GaugesSWL_Swl_z003.csv` (or place it at `reference/DualSPHysics_GaugesSWL_Swl_z003.csv`):

```bash
DUALSPHYSICS_CSV=path/to/GaugesSWL_Swl_z003.csv julia --project=gpu_version gpu_version/benchmark/dualsphysics_dambreak_2d/Dambreak2D.jl
```

### ParaView Comparison State (`*.pvsm`)

When `pvpython` is on `PATH`, each run automatically generates:

- `runs/dambreak2d_dp0.01_<MDBC>/Dambreak2DComparison.pvsm` — configurable ParaView state with the animated 2D particle view + `z = 0.03 m` SWL gauge line on top, and an `XYChartView` comparing `SPHExampleGPU`, Koshizuka & Oka (1996) experimental front positions, and DualSPHysics (when `DUALSPHYSICS_CSV` is provided) on the bottom.
- `runs/dambreak2d_dp0.01_<MDBC>/Dambreak2DComparison.png` — offscreen screenshot of the comparison layout.

Set `SPH_OPEN_PARAVIEW=true` to launch ParaView directly with `Dambreak2DComparison.pvsm`.

## Baseline Results (`SimpleMDBC`, `Float32`, `Dp = 0.01 m`)

Compared on the same GPU (`NVIDIA RTX A1000 Laptop GPU`) against DualSPHysics v6.0.36 (`Dambreak2D_Def.xml`, `GaugesSWL_Swl_z003.csv` stored in `reference/DualSPHysics_GaugesSWL_Swl_z003.csv`):

| Metric | `SPHExampleGPU` (`SimpleMDBC`) | DualSPHysics v6.0.36 (`mDBC No-slip`) |
| --- | --- | --- |
| Total runtime (1.50 s physical) | **19.61 s** | 116.68 s |
| Total steps | 50,223 | 53,222 |
| Live GPU memory | 4.31 MiB | 5.81 MiB |
| Excluded particles (`z > 3.0 m`) | 0 (open domain) | 1,181 |
| Front vs Koshizuka & Oka (14 pts) | **RMSE = 0.2558 m**, MAE = 0.2402 m | RMSE = 0.2667 m, MAE = 0.2507 m |
| `SPHExampleGPU` vs DualSPHysics v6.0 (`t ≤ 0.75 s`, 75 frames) | **RMSE = 0.0106 m** (~1 `Dp`), MAE = 0.0094 m, Max `|diff|` = 0.0209 m | — |
