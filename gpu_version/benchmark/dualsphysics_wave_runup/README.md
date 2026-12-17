# DualSPHysics Benchmark: 3D Wave Run-up on Armoured Breakwater (`04_WaveRunup`)

This benchmark recreates the DualSPHysics v6.0 3D periodic-in-Y wave run-up benchmark (`04_WaveRunup`) in `SPHExampleGPU` at coarse resolution (`nY = 12`, `dp = 0.03083 m`, `T = 10.0 s`) and compares wave propagation, run-up onto the 28° armoured breakwater slope (98 armour blocks), and wave gauge `WG2` elevation against DualSPHysics v6.0.

## Setup (`nY = 12`, `dp = 0.03083 m`, `T = 10.0 s`)

- **Geometry**: 3D wave flume (`domainWidthY = 0.37 m`, periodic in Y), `depth = 0.25 m`, 28° slope with 98 armour blocks, piston motion from `mov_piston.dat`
- **SPH formulation**: WCSPH, `WendlandC2` (`h = 0.06943 m`), `LaminarSPS(ν = 1e-6)`, `FourtakasDensityDiffusion(; full = true)`, `SymplecticTimeStepping`, `ConsistentShifting(0.5; strength = 0.75, repulsion = 0.0, free_surface = true, corrected_pressure = false, ale = :ricci)` (with $2h$ `FreeSurfaceMasks`), symmetric `DivergenceCleaning(; kappa = 20.0, courant = 0.2, gradient = :symmetric)` (set `SPH_DIVCLEAN=0` to disable), `PeriodicBoundary{3, Float32}(2; min = -0.185, max = 0.185)` with `GPUPeriodicImages = false`
- **Particles**: `36,040` (`17,221` fluid + `17,499` fixed + `1,320` piston) — exact 1-to-1 match with DualSPHysics

## Runtime Comparison (RTX A1000 Laptop GPU)

| Solver | Particles | Duration | Wall Time |
| --- | ---: | ---: | ---: |
| `SPHExampleGPU` | 36,040 | 10.0 s | **204.8 s** (1.28× faster) |
| DualSPHysics v6.0 | 36,040 | 10.0 s | 261.8 s |

## Usage

```bash
julia --project=gpu_version gpu_version/benchmark/dualsphysics_wave_runup/WaveRunup.jl
pvpython gpu_version/benchmark/dualsphysics_wave_runup/paraview_wave_runup.py
```
