# DualSPHysics 02_Dambreak (3D Kleefsman / SPHERIC Test 2) Benchmark

Recreates the DualSPHysics [Dambreak 3D benchmark](https://dualsphysics.github.io/docs/benchmarks/dambreak_3d/) (`02_Dambreak`, SPHERIC Test 2) in `SPHExampleGPU` with `WendlandC2`, `FourtakasDensityDiffusion`, `SymplecticTimeStepping`, and `UpdatedMDBCNoPenetration`.

## Quick Start

```powershell
julia --project=gpu_version gpu_version\benchmark\dualsphysics_dambreak_3d\Dambreak3D.jl
```

Defaults to coarse resolution (`SPH_DP=0.0322` m = `BoxLength/5`, `SPH_DURATION=3.0` s) for rapid validation; override via `SPH_DP` and `SPH_DURATION`.
