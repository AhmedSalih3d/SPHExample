# DualSPHysics Benchmark: 3D Moored Floating Box (`06_MooredBox`)

This benchmark recreates the DualSPHysics v6.0 3D moored floating box under regular waves (`06_MooredBox`) in `SPHExampleGPU` at `dp = 0.0625 m` (`T = 6.4 s`, 4 wave periods) using 4 native `LinearSpring` mooring lines, `piston_wave_trajectory`, `DampingZone`, and `FourtakasDensityDiffusion(; full = true)`.

## Runtime Comparison (RTX A1000 Laptop GPU)

| Solver | Particles | Duration | Wall Time |
| --- | ---: | ---: | ---: |
| `SPHExampleGPU` | 74,734 | 6.4 s | **85.2 s** (2.40× faster) |
| DualSPHysics v6.0 | 74,734 | 6.4 s | 204.6 s |

## Usage

```bash
julia --project=gpu_version gpu_version/benchmark/dualsphysics_moored_box/MooredBox.jl
pvpython gpu_version/benchmark/dualsphysics_moored_box/paraview_moored_box.py
```
