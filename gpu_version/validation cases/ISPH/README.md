# SPHERIC Validation Cases — GPU ISPH (`ISPHTimeStepping`)

Standalone matrix-free GPU ISPH (`ISPHTimeStepping`) launchers for all **11 SPHERIC
validation cases** under [`gpu_version/validation cases/`](..). Every script executes
the full official geometry, reference-data error metrics, and ParaView comparison
charts while writing isolated outputs to `gpu_version/output/validation_isph/<case>/`.

## Interactive & CLI list-group selector (up to 5 cases at a time)

```powershell
# Interactive group & multi-select menu
julia --project=gpu_version "gpu_version/validation cases/ISPH/RunISPH.jl"

# List all 11 validation cases
julia --project=gpu_version "gpu_version/validation cases/ISPH/RunISPH.jl" --list

# Run up to 5 cases in one warmed CUDA session
julia --project=gpu_version "gpu_version/validation cases/ISPH/RunISPH.jl" --select LidDrivenCavity,MovingSquare,WetBedDamBreak --no-visualize
```

## Individual scripts

```powershell
julia --project=gpu_version "gpu_version/validation cases/ISPH/LidDrivenCavity.jl"
julia --project=gpu_version "gpu_version/validation cases/ISPH/MovingSquare.jl"
julia --project=gpu_version "gpu_version/validation cases/ISPH/WetBedDamBreak.jl"
```

Environment overrides: `SPH_ISPH_DURATION`, `SPH_ISPH_SAVE_DIR`,
`SPH_ISPH_VISUALIZE=false`, `SPH_ISPH_OPEN_LOG=false`, `SPH_LIVE_VIEWER=true`.

## Case catalog (11 cases)

| # | Script | SPHERIC Test | Dim | Highlights |
| ---: | --- | :---: | :---: | --- |
| 1 | [LidDrivenCavity.jl](./LidDrivenCavity.jl) | Test 03 | 2D | Multigrid ISPH + implicit viscous predictor |
| 2 | [RippledBed.jl](./RippledBed.jl) | Test 04 | 2D | Periodic oscillatory channel (multigrid ISPH) |
| 3 | [MovingSquare.jl](./MovingSquare.jl) | Test 06 | 2D | Moving square drag benchmark (multigrid ISPH) |
| 4 | [TaylorGreenVortex.jl](./TaylorGreenVortex.jl) | Test 22 | 2D | Bi-periodic torus (ISPH) |
| 5 | [DamBreak3DObstacle.jl](./DamBreak3DObstacle.jl) | Test 02 | 3D | MARIN 3D dam break & obstacle (free-surface ISPH) |
| 6 | [WetBedDamBreak.jl](./WetBedDamBreak.jl) | Test 05 | 2D | Wet-bed dam break & rising gate (free-surface ISPH) |
| 7 | [SloshingImpact.jl](./SloshingImpact.jl) | Test 10 | 2D | Rolling sloshing impact (free-surface ISPH) |
| 8 | [FloatingBodyWaves.jl](./FloatingBodyWaves.jl) | Test 12 | 2D | Floating box in wave packet (free-surface ISPH) |
| 9 | [PerforatedBreakwater.jl](./PerforatedBreakwater.jl) | Test 13 | 2D | Perforated caisson breakwater (free-surface ISPH) |
| 10 | [FreeHeave2D.jl](./FreeHeave2D.jl) | Test 14 (2D) | 2D | Curved floating body free heave (free-surface ISPH) |
| 11 | [FreeHeave3D.jl](./FreeHeave3D.jl) | Test 14 (3D) | 3D | 3D curved floating body free heave (free-surface ISPH) |
