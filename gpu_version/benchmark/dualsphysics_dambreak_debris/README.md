# DualSPHysics v6.0 Benchmark 08: 3D Dam-Break with Floating Debris

3D dam-break flow released by a vertical lifting gate (`vz = 0.11 m/s` for `1.5 s`), sweeping 3 floating PVC debris boxes (`mass = 0.025 kg` each, `PauseTime = 0.6 s`) past a building obstacle.

## Setup

- Resolution: `dp = 0.015 m` (`78,455` particles: `7,167` fluid, `69,257` fixed, `1,815` lifting gate, `3 × 72` floating PVC boxes)
- Duration: `T = 1.11 s`, output every `0.01 s`
- Physics: `WendlandC2`, `LaminarSPS(ν = 1e-6)`, `FourtakasDensityDiffusion(; full = true)`, `ConsistentShifting`, `SymplecticTimeStepping`.

## Run

```bash
julia --project=gpu_version gpu_version/benchmark/dualsphysics_dambreak_debris/DambreakDebris.jl
"C:\Program Files\ParaView 6.1.1\bin\pvpython.exe" gpu_version/benchmark/dualsphysics_dambreak_debris/paraview_dambreak_debris.py
```
