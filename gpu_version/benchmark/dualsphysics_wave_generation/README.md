# DualSPHysics Benchmark: 2D Regular Wave Generation (`03_WaveGeneration`)

This benchmark recreates the DualSPHysics v6.0 2D regular wave generation benchmark (`03_WaveGeneration`) in `SPHExampleGPU` and compares the wave train and free-surface elevation at `x = 0 m` (2 wavelengths from the piston) against DualSPHysics v6.0 and 2nd-order Stokes wave theory.

## Setup (`dp = 0.597 m`, `T = 60.8 s`, 8 wave periods)

- **Water depth**: `d = 40.0 m`, **wave height**: `H = 3.0 m`, **wave period**: `T = 7.6 s`, **wavelength**: `L = 89.5264 m`
- **Wavemaker**: 2nd-order regular piston trajectory (`piston_wave_trajectory`) with 2-period start ramp
- **Damping zone**: `DampingZone` from `x = 8.953 m` to `x = 143.242 m` (`rate = 3.0`, `overlimit = 0.0`)
- **SPH formulation**: WCSPH, `WendlandC2` (`h = 1.0976 m`), `Laminar(1e-6)`, `FourtakasDensityDiffusion(; full = true)`, `UpdatedMDBCNoPenetration`, `ConsistentShifting`, `SymplecticTimeStepping`
- **Particles**: `40,484` (`36,180` fluid + `3,894` fixed + `410` piston) vs DualSPHysics `40,495`

## Runtime Comparison (RTX A1000 Laptop GPU)

| Solver | Particles | Duration | Wall Time |
| --- | ---: | ---: | ---: |
| `SPHExampleGPU` | 40,484 | 60.8 s | **121.4 s** (3.08× faster) |
| DualSPHysics v6.0 | 40,495 | 60.8 s | 374.0 s |

## Usage

```bash
julia --project=gpu_version gpu_version/benchmark/dualsphysics_wave_generation/WaveGeneration.jl
pvpython gpu_version/benchmark/dualsphysics_wave_generation/paraview_wave_generation.py
```

Open `output/WaveGenerationComparison.pvsm` in ParaView for synchronized playback of `SPHExampleGPU`, `DualSPHysics v6.0`, and the `x = 0 m` free-surface elevation comparison.
