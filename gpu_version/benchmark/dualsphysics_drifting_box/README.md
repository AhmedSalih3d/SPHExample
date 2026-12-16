# DualSPHysics Benchmark: 2D Drifting Floating Box (`05_DriftingBox`)

This benchmark recreates the DualSPHysics v6.0 2D drifting floating box under regular waves (`05_DriftingBox`, Ren et al.) in `SPHExampleGPU` at `dp = 0.01 m` (`T = 12.0 s`, 10 wave periods) and compares the wave-body interaction and horizontal box drift `x(t)` against DualSPHysics v6.0.

## Setup (`dp = 0.01 m`, `T = 12.0 s`)

- **Water depth**: `0.40 m`, **wave**: `H = 0.10 m`, `T = 1.20 s` (2nd-order piston wavemaker)
- **Floating box**: `0.30 × 0.20 m`, centered at `(2.0, 0.0)`, `RelativeWeight = 0.50`
- **Damping zone**: `x = 4.0..10.0 m` (`rate = 10.0`)
- **SPH formulation**: WCSPH, `WendlandC2` (`h = 0.01838 m`), `Laminar(1e-6)`, `FourtakasDensityDiffusion(; full = true)`, `SymplecticTimeStepping`

## Runtime Comparison (RTX A1000 Laptop GPU)

| Solver | Particles | Duration | Wall Time |
| --- | ---: | ---: | ---: |
| `SPHExampleGPU` | 44,427 | 12.0 s | **111.5 s** (2.97× faster) |
| DualSPHysics v6.0 | 45,419 | 12.0 s | 331.2 s |

## Usage

```bash
julia --project=gpu_version gpu_version/benchmark/dualsphysics_drifting_box/DriftingBox.jl
pvpython gpu_version/benchmark/dualsphysics_drifting_box/paraview_drifting_box.py
```
