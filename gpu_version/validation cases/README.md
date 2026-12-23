# Validation cases

Self-contained GPU validation scripts for SPHERIC benchmarks. Each script is
directly runnable from the repository root with `julia --project=gpu_version`,
following the same flat layout as [example/DucklingMDBC.jl](../example/DucklingMDBC.jl).

For the complete 14-figure visual comparison atlas covering `SalihBC` and
`ConservativePressure` across SPHERIC Tests 03, 05, 06, 10, 14, and the combined
Square-in-Cavity Galilean-invariance litmus test, see
[docs/salih_bc_validation.md](../docs/salih_bc_validation.md).

Dedicated solver-specific folders with interactive & CLI list-group launchers
(selecting up to 5 cases at a time) are provided for all 11 validation scripts:

- **[WCSPH/](WCSPH/README.md):** Improved WCSPH (`SalihBC` + `ConservativePressure`,
  zero `GhostPoints`/`GhostNormals`) — `julia --project=gpu_version "gpu_version/validation cases/WCSPH/RunWCSPH.jl"`
- **[ISPH/](ISPH/README.md):** Matrix-free GPU ISPH (`ISPHTimeStepping`) —
  `julia --project=gpu_version "gpu_version/validation cases/ISPH/RunISPH.jl"`

| Benchmark | Script(s) | Description |
| --- | --- | --- |
| [SPHERIC Test 02](spheric_test_02/README.md) | [DamBreak3DObstacle.jl](spheric_test_02/DamBreak3DObstacle.jl) | 3D dam break impacting a box obstacle vs MARIN / Kleefsman et al. (2005) |
| [SPHERIC Test 03](spheric_test_03/README.md) | [LidDrivenCavity.jl](spheric_test_03/LidDrivenCavity.jl) | 2D lid-driven square cavity without gravity vs Ghia et al. (1982) |
| [SPHERIC Test 04](spheric_test_04/README.md) | [RippledBed.jl](spheric_test_04/RippledBed.jl) | 2D oscillatory flow over a rippled bed (periodic channel, sinusoidal body force) |
| [SPHERIC Test 05](spheric_test_05/README.md) | [WetBedDamBreak.jl](spheric_test_05/WetBedDamBreak.jl) | 2D dam break over a wet bed with rising gate vs Janosi et al. (2004) and DualSPHysics, with solving times |
| [SPHERIC Test 06](spheric_test_06/README.md) | [MovingSquare.jl](spheric_test_06/MovingSquare.jl) | 2D moving square in a closed tank at Re = 50, 100, or 150 |
| [SPHERIC Test 10](spheric_test_10/README.md) | [SloshingImpact.jl](spheric_test_10/SloshingImpact.jl) | 2D rolling sloshing tank wave impact vs CEHINAV-UPM pressure sensors |
| [SPHERIC Test 12](spheric_test_12/README.md) | [FloatingBodyWaves.jl](spheric_test_12/FloatingBodyWaves.jl) | 2D wave packet interaction with a floating box vs Hadžić et al. (2005) |
| [SPHERIC Test 13](spheric_test_13/README.md) | [PerforatedBreakwater.jl](spheric_test_13/PerforatedBreakwater.jl) | 2D regular wave interaction with perforated wall-caisson breakwaters |
| [SPHERIC Test 14](spheric_test_14/README.md) | [FreeHeave3D.jl](spheric_test_14/FreeHeave3D.jl), [FreeHeave2D.jl](spheric_test_14/FreeHeave2D.jl) | 3D and 2D planar free heave of rounded floats |
| [SPHERIC Test 22](spheric_test_22/README.md) | [TaylorGreenVortex.jl](spheric_test_22/TaylorGreenVortex.jl) | 2D weakly-compressible Taylor-Green vortex on a bi-periodic torus vs Antuono & Marrone (2024) |
| [Channel flow](analytical_channel_flow/README.md) | [ChannelFlow.jl](analytical_channel_flow/ChannelFlow.jl) | 2D start-up of plane Poiseuille and Couette flow vs the exact solution and DualSPHysics |
| [Still water](still_water/README.md) | [StillWater.jl](still_water/StillWater.jl) | 2D still water over a wedge vs the hydrostatic solution and DualSPHysics, with solving times |
| [Cylinder flow](cylinder_flow/README.md) | [CylinderFlow.jl](cylinder_flow/CylinderFlow.jl) | 2D uniform flow past a circular cylinder at Re = 20 and 100 vs published values and DualSPHysics, with solving times |
