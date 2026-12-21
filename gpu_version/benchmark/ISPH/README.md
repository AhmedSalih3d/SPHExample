# GPU Benchmarks — GPU ISPH (`ISPHTimeStepping`)

Standalone matrix-free GPU ISPH (`ISPHTimeStepping`) launchers for all **9 DualSPHysics
benchmark cases** under [`gpu_version/benchmark/`](..), writing isolated outputs to
`gpu_version/output/benchmark_isph/<case>/`.

## Interactive & CLI list-group selector (up to 5 cases at a time)

```powershell
# Interactive group & multi-select menu
julia --project=gpu_version gpu_version/benchmark/ISPH/RunISPH.jl

# List all 9 DualSPHysics benchmark cases
julia --project=gpu_version gpu_version/benchmark/ISPH/RunISPH.jl --list

# Run up to 5 cases in one warmed CUDA session
julia --project=gpu_version gpu_version/benchmark/ISPH/RunISPH.jl --select Dambreak2D,Sloshing,WaveGeneration --no-visualize
```

## Core GPU throughput benchmark (`benchmark_gpu.jl`)

Benchmark all shared CPU/GPU cases (`StillWedge`, `DamBreak2D`, `MovingSquare2D`,
`DamBreak3D`, `Duckling3D`) with `ISPHTimeStepping`:

```powershell
julia --project=gpu_version gpu_version/benchmark/benchmark_gpu.jl --float32 --isph
```

Environment overrides: `SPH_ISPH_DURATION`, `SPH_ISPH_SAVE_DIR`,
`SPH_ISPH_VISUALIZE=true`, `SPH_LIVE_VIEWER=true`.

## Case catalog (9 DualSPHysics benchmarks)

| # | Script | Dim | Benchmark |
| ---: | --- | :---: | --- |
| 1 | [Dambreak2D.jl](./Dambreak2D.jl) | 2D | DualSPHysics `00_GettingStarted` 2D dam break (free-surface ISPH) |
| 2 | [Dambreak3D.jl](./Dambreak3D.jl) | 3D | DualSPHysics `02_Dambreak` 3D dam break & P1 sensor (free-surface ISPH) |
| 3 | [Sloshing.jl](./Sloshing.jl) | 3D | DualSPHysics `01_Sloshing` 3D rolling tank impact (free-surface ISPH) |
| 4 | [WaveGeneration.jl](./WaveGeneration.jl) | 2D | DualSPHysics `03_WaveGeneration` Stokes II regular waves (free-surface ISPH) |
| 5 | [WaveRunup.jl](./WaveRunup.jl) | 3D | DualSPHysics `04_WaveRunup` 3D wave run-up (free-surface ISPH) |
| 6 | [DriftingBox.jl](./DriftingBox.jl) | 2D | DualSPHysics `05_DriftingBox` floating box in waves (free-surface ISPH) |
| 7 | [MooredBox.jl](./MooredBox.jl) | 3D | DualSPHysics `06_MooredBox` 3D moored box in waves (free-surface ISPH) |
| 8 | [HeaveDecay.jl](./HeaveDecay.jl) | 3D | DualSPHysics `07_HeaveDecay` 3D buoy free heave decay (free-surface ISPH) |
| 9 | [DambreakDebris.jl](./DambreakDebris.jl) | 3D | DualSPHysics `08_DambreakDebris` 3D dam break with 3 debris boxes (free-surface ISPH) |
