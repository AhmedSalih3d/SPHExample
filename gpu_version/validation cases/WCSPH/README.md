# SPHERIC Validation Cases — Improved WCSPH (`SalihBC` + `ConservativePressure`)

Standalone improved WCSPH (`SalihBC` + `ConservativePressure`, zero `GhostPoints`/`GhostNormals`)
launchers for all **11 SPHERIC validation cases** under [`gpu_version/validation cases/`](..).
Every script executes the full official geometry, reference-data error metrics, and
ParaView comparison charts while writing isolated outputs to
`gpu_version/output/validation_wcsph/<case>/`.

## Interactive & CLI list-group selector (up to 5 cases at a time)

```powershell
# Interactive group & multi-select menu
julia --project=gpu_version "gpu_version/validation cases/WCSPH/RunWCSPH.jl"

# List all 11 validation cases
julia --project=gpu_version "gpu_version/validation cases/WCSPH/RunWCSPH.jl" --list

# Run up to 5 cases in one warmed CUDA session
julia --project=gpu_version "gpu_version/validation cases/WCSPH/RunWCSPH.jl" --select LidDrivenCavity,MovingSquare,WetBedDamBreak --no-visualize
```

## Individual scripts

```powershell
julia --project=gpu_version "gpu_version/validation cases/WCSPH/LidDrivenCavity.jl"
julia --project=gpu_version "gpu_version/validation cases/WCSPH/MovingSquare.jl"
julia --project=gpu_version "gpu_version/validation cases/WCSPH/WetBedDamBreak.jl"
```

Environment overrides: `SPH_WCSPH_DURATION`, `SPH_WCSPH_SAVE_DIR`,
`SPH_WCSPH_VISUALIZE=false`, `SPH_WCSPH_OPEN_LOG=false`, `SPH_LIVE_VIEWER=true`.

## Case catalog (11 cases)

| # | Script | SPHERIC Test | Dim | Highlights |
| ---: | --- | :---: | :---: | --- |
| 1 | [LidDrivenCavity.jl](./LidDrivenCavity.jl) | Test 03 | 2D | `SalihBC` + `ConservativePressure` (`:transport_velocity` ALE + Helmholtz PPE) |
| 2 | [RippledBed.jl](./RippledBed.jl) | Test 04 | 2D | Periodic oscillatory channel (`SalihBC` + `ConservativePressure` + Helmholtz PPE) |
| 3 | [MovingSquare.jl](./MovingSquare.jl) | Test 06 | 2D | Moving square drag benchmark (`SalihBC` + `ConservativePressure` + Helmholtz PPE) |
| 4 | [TaylorGreenVortex.jl](./TaylorGreenVortex.jl) | Test 22 | 2D | Bi-periodic torus (`ConservativePressure`, no walls) |
| 5 | [DamBreak3DObstacle.jl](./DamBreak3DObstacle.jl) | Test 02 | 3D | MARIN 3D dam break & obstacle (`SalihBC` + `ConservativePressure`) |
| 6 | [WetBedDamBreak.jl](./WetBedDamBreak.jl) | Test 05 | 2D | Wet-bed dam break & rising gate (`SalihBC` + `ConservativePressure`) |
| 7 | [SloshingImpact.jl](./SloshingImpact.jl) | Test 10 | 2D | Rolling sloshing impact (`SalihBC` + `ConservativePressure`) |
| 8 | [FloatingBodyWaves.jl](./FloatingBodyWaves.jl) | Test 12 | 2D | Floating box in wave packet (`SalihBC` + `ConservativePressure`) |
| 9 | [PerforatedBreakwater.jl](./PerforatedBreakwater.jl) | Test 13 | 2D | Perforated caisson breakwater (`SalihBC` + `ConservativePressure`) |
| 10 | [FreeHeave2D.jl](./FreeHeave2D.jl) | Test 14 (2D) | 2D | Curved floating body free heave (`SalihBC` + `ConservativePressure`) |
| 11 | [FreeHeave3D.jl](./FreeHeave3D.jl) | Test 14 (3D) | 3D | 3D curved floating body free heave (`SalihBC` + `ConservativePressure`) |
