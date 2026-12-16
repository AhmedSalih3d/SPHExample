# DualSPHysics v6.0 Benchmark 07: 3D Heave Decay

Free heave decay of a 3D cylindrical floating buoy (`radius = 0.15 m`, `mass = 9.75 kg`, initial vertical offset `+0.076 m`, expected period `0.90 s`) in a `2.4 m × 2.4 m × 0.975 m` tank with a perimeter `DampingBox`.

## Setup

- Resolution: `dp = 0.0375 m` (`radius / 4`, `181,818` particles: `103,074` fluid, `78,440` fixed, `304` floating)
- Duration: `T = 5.4 s` (6 oscillation periods), output every `0.0225 s`
- Physics: `WendlandC2`, `LaminarSPS(ν = 1e-6)`, `FourtakasDensityDiffusion(; full = true)`, `UpdatedMDBCNoPenetration`, `ConsistentShifting`, `Symplectic`, `FloatingConstraints` (`TranslationLocks = (true, true, false)`, `RotationLocks = (true, true, true)`), perimeter `DampingBox`.

## Run

```bash
julia --project=gpu_version gpu_version/benchmark/dualsphysics_heave_decay/HeaveDecay.jl
"C:\Program Files\ParaView 6.1.1\bin\pvpython.exe" gpu_version/benchmark/dualsphysics_heave_decay/paraview_heave_decay.py
```
