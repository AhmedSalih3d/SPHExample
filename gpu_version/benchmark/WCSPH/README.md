# GPU Benchmarks — Improved WCSPH (`SalihBC` + `ConservativePressure`)

Standalone improved WCSPH (`SalihBC` + `ConservativePressure`, zero `GhostPoints`/`GhostNormals`)
launchers for all **9 DualSPHysics benchmark cases** under [`gpu_version/benchmark/`](..),
writing isolated outputs to `gpu_version/output/benchmark_wcsph/<case>/`.

## Interactive & CLI list-group selector (up to 5 cases at a time)

```powershell
# Interactive group & multi-select menu
julia --project=gpu_version gpu_version/benchmark/WCSPH/RunWCSPH.jl

# List all 9 DualSPHysics benchmark cases
julia --project=gpu_version gpu_version/benchmark/WCSPH/RunWCSPH.jl --list

# Run up to 5 cases in one warmed CUDA session
julia --project=gpu_version gpu_version/benchmark/WCSPH/RunWCSPH.jl --select Dambreak2D,Sloshing,WaveGeneration --no-visualize
```

## Core GPU throughput benchmark (`benchmark_gpu.jl`)

Benchmark all shared CPU/GPU cases (`StillWedge`, `DamBreak2D`, `MovingSquare2D`,
`DamBreak3D`, `Duckling3D`) with `SalihBC` + `ConservativePressure`:

```powershell
julia --project=gpu_version gpu_version/benchmark/benchmark_gpu.jl --float32 --salih-wcsph
```

Environment overrides: `SPH_WCSPH_DURATION`, `SPH_WCSPH_SAVE_DIR`,
`SPH_WCSPH_VISUALIZE=true`, `SPH_LIVE_VIEWER=true`.

## Case catalog (9 DualSPHysics benchmarks)

| # | Script | Dim | Benchmark |
| ---: | --- | :---: | --- |
| 1 | [Dambreak2D.jl](./Dambreak2D.jl) | 2D | DualSPHysics `00_GettingStarted` 2D dam break (`SalihBC` + `ConservativePressure`) |
| 2 | [Dambreak3D.jl](./Dambreak3D.jl) | 3D | DualSPHysics `02_Dambreak` 3D dam break & P1 sensor (`SalihBC` + `ConservativePressure`) |
| 3 | [Sloshing.jl](./Sloshing.jl) | 3D | DualSPHysics `01_Sloshing` 3D rolling tank impact (`SalihBC` + `ConservativePressure`) |
| 4 | [WaveGeneration.jl](./WaveGeneration.jl) | 2D | DualSPHysics `03_WaveGeneration` Stokes II regular waves (`SalihBC` + `ConservativePressure`) |
| 5 | [WaveRunup.jl](./WaveRunup.jl) | 3D | DualSPHysics `04_WaveRunup` 3D wave run-up (`SalihBC` + `ConservativePressure`) |
| 6 | [DriftingBox.jl](./DriftingBox.jl) | 2D | DualSPHysics `05_DriftingBox` floating box in waves (`SalihBC` + `ConservativePressure`) |
| 7 | [MooredBox.jl](./MooredBox.jl) | 3D | DualSPHysics `06_MooredBox` 3D moored box in waves (`SalihBC` + `ConservativePressure`) |
| 8 | [HeaveDecay.jl](./HeaveDecay.jl) | 3D | DualSPHysics `07_HeaveDecay` 3D buoy free heave decay (`SalihBC` + `ConservativePressure`) |
| 9 | [DambreakDebris.jl](./DambreakDebris.jl) | 3D | DualSPHysics `08_DambreakDebris` 3D dam break with 3 debris boxes (`SalihBC` + `ConservativePressure`) |
