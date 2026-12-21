# GPU ISPH Examples (`ISPHTimeStepping`)

Standalone Incompressible SPH (`ISPHTimeStepping`) ports of the fluid-coupled
GPU examples in [`gpu_version/example/`](..), so you can run `ISPH` cases
directly without toggling solver settings in the `WCSPH` scripts. Every case
writes to its own subfolder under `gpu_version/output/isph/<case_name>/`.

## Selecting from a list-group (up to 5 cases at a time)

Launch the interactive list-group selector from the repository root:

```powershell
julia --project=gpu_version gpu_version/example/ISPH/RunISPH.jl
```

1. Pick one of the four category list-groups (or **All Groups**).
2. Toggle **1 to 5** cases with `Space`/`Enter` and press `d` to run them
   sequentially in one warmed CUDA session.

For non-interactive / CLI batch runs (up to 5 cases per invocation):

```powershell
# List all 37 ported ISPH cases by group
julia --project=gpu_version gpu_version/example/ISPH/RunISPH.jl --list

# Run up to 5 cases by index or name, with optional duration / visualization overrides
julia --project=gpu_version gpu_version/example/ISPH/RunISPH.jl --select 1,8,9,11,23 --no-visualize
julia --project=gpu_version gpu_version/example/ISPH/RunISPH.jl --select Dambreak2dMDBC,MovingSquare2d,LidDrivenCavity2d --duration 0.2 --no-visualize
```

## Running an individual ISPH case

Every script is also directly runnable on its own:

```powershell
julia --project=gpu_version gpu_version/example/ISPH/Dambreak2dMDBC.jl
julia --project=gpu_version gpu_version/example/ISPH/MovingSquare2d.jl
julia --project=gpu_version gpu_version/example/ISPH/LidDrivenCavity2d.jl
```

Environment overrides supported by every script:

- `SPH_ISPH_DURATION`: override physical duration in seconds.
- `SPH_ISPH_SAVE_DIR`: override output directory.
- `SPH_ISPH_VISUALIZE=false`: disable automatic ParaView launch.
- `SPH_ISPH_OPEN_LOG=false`: disable automatic log-file launch.
- `SPH_LIVE_VIEWER=true`: stream live frames to `LiveViewer`.

## Ported ISPH case catalog (37 cases)

### 1. Dam Breaks & Hydrostatics

| # | Script | Dim | Physics & ISPH highlights |
| ---: | --- | :---: | --- |
| 1 | [Dambreak2dMDBC.jl](./Dambreak2dMDBC.jl) | 2D | Free-surface dam break, `SimpleMDBC` ghosts, Adami wall pressure, geometric free-surface PPE |
| 2 | [Dambreak3d.jl](./Dambreak3d.jl) | 3D | 3D dam break, 3D spherical row clip + `GPURebuildSkin = 0.04` |
| 3 | [DualGPUDamBreak3D.jl](./DualGPUDamBreak3D.jl) | 3D | Distributed Dual-GPU ISPH (`GPUDualISPH`, virtual `(0,0)` fallback on 1 GPU) |
| 4 | [StillWedgeMDBC.jl](./StillWedgeMDBC.jl) | 2D | Hydrostatic tank with 45° bottom wedge, Van Kan incremental PPE |
| 5 | [StillWedgeMiddleSquareMDBC.jl](./StillWedgeMiddleSquareMDBC.jl) | 2D | Hydrostatic wedge tank with central obstacle (`SimpleMDBC`), Van Kan incremental PPE |
| 6 | [DucklingMDBC.jl](./DucklingMDBC.jl) | 3D | 3D duckling tank with `SimpleMDBC` boundary normals |
| 7 | [DucklingMeasurements.jl](./DucklingMeasurements.jl) | 3D | 3D duckling tank with pressure, velocity, water-column, and free-surface probes |

### 2. Enclosed, Periodic & Open-Boundary Flows

| # | Script | Dim | Physics & ISPH highlights |
| ---: | --- | :---: | --- |
| 8 | [MovingSquare2d.jl](./MovingSquare2d.jl) | 2D | Closed-tank moving square, 2-level Galerkin `:multigrid` PPE + Fickian shifting |
| 9 | [LidDrivenCavity2d.jl](./LidDrivenCavity2d.jl) | 2D | Re = 100 cavity, `SimpleMDBC`, `:multigrid` PPE + θ-method `implicit_viscous` |
| 10 | [Poiseuille2d.jl](./Poiseuille2d.jl) | 2D | Periodic plane Poiseuille flow with `ExternalForce` + `implicit_viscous` |
| 11 | [Periodicity2d.jl](./Periodicity2d.jl) | 2D | Shifted-periodic dam break (`PeriodicBoundary` with vertical seam shift) |
| 12 | [SloshingTank.jl](./SloshingTank.jl) | 2D | Rolling sloshing tank (`SimRotation` / `ExternalForce`) with wall pressure probe |
| 13 | [ImpingingJet2d.jl](./ImpingingJet2d.jl) | 2D | Open-boundary `ImpingingJet` on an mDBC plate |
| 14 | [Boat3d.jl](./Boat3d.jl) | 3D | Open-boundary `OpenChannel` towing tank past a fixed STL boat hull |

### 3. Waves, Damping & Variable Resolution

| # | Script | Dim | Physics & ISPH highlights |
| ---: | --- | :---: | --- |
| 15 | [WavesPiston2d.jl](./WavesPiston2d.jl) | 2D | Second-order regular/irregular piston wave flume (`beach` or `damping`) |
| 16 | [WavemakerFile2d.jl](./WavemakerFile2d.jl) | 2D | CIEMito file-driven piston wavemaker flume |
| 17 | [Wavemaker3d.jl](./Wavemaker3d.jl) | 3D | 3D sinusoidal piston wavemaker with lateral periodicity and sloping beach |
| 18 | [WaveRunup3d.jl](./WaveRunup3d.jl) | 3D | 3D wave run-up over slope and 98 STL armour blocks |
| 19 | [Bathymetry2d.jl](./Bathymetry2d.jl) | 2D | Shoaling waves over Delaunay-interpolated surveyed bathymetry |
| 20 | [Damping.jl](./Damping.jl) | 3D | Planar, angled, box, and cylindrical `SimDamping` zones |
| 21 | [RZFlow2d.jl](./RZFlow2d.jl) | 2D | Recirculating barrier flow driven by `UniformFlowZone` relaxation |
| 22 | [VResolutionDamBreak2d.jl](./VResolutionDamBreak2d.jl) | 2D | Coupled two-domain variable-resolution ISPH (`GPUVariableResolutionISPH`) |

### 4. Floating Bodies, Motors & Multibody FSI

| # | Script | Dim | Physics & ISPH highlights |
| ---: | --- | :---: | --- |
| 23 | [FloatingCylinder2d.jl](./FloatingCylinder2d.jl) | 2D | Sinking cylinder (`RelativeWeight = 1.2`, `PauseTime = 1.0`) |
| 24 | [MultipleFloatingCylinders2d.jl](./MultipleFloatingCylinders2d.jl) | 2D | Four cylinders (`RelativeWeight = 0.7, 1.0, 1.2, 1.5`) in one tank |
| 25 | [FloatingBox3d.jl](./FloatingBox3d.jl) | 3D | 3D floating box in periodic piston wave tank |
| 26 | [FloatingWavesFlap2d.jl](./FloatingWavesFlap2d.jl) | 2D | Floating box in flap-generated nonlinear waves |
| 27 | [FloatingWavesPiston2d.jl](./FloatingWavesPiston2d.jl) | 2D | Floating box in regular piston waves |
| 28 | [ExternalForces.jl](./ExternalForces.jl) | 3D | Container with fixed sphere under time-varying linear & angular body forces |
| 29 | [WheelPeriodic3d.jl](./WheelPeriodic3d.jl) | 3D | Motor-driven paddle wheel in a periodic trough |
| 30 | [PointAbsorber2d.jl](./PointAbsorber2d.jl) | 2D | Heaving point absorber with `LinearSpring` / `CoulombDamper` PTO |
| 31 | [Pelamis2d.jl](./Pelamis2d.jl) | 2D | 4-segment articulated Pelamis WEC (`PointLineJoint` + `HingeJoint`s) |
| 32 | [FlexibleGate2d.jl](./FlexibleGate2d.jl) | 2D | 5-link elastic-hinge gate under hydrostatic loading (`RigidBodyDynamics`) |
| 33 | [CurrentWheelPulley2d.jl](./CurrentWheelPulley2d.jl) | 2D | `OpenChannel` current wheel coupled via `PulleyJoint` |
| 34 | [DamBreakCubes3d.jl](./DamBreakCubes3d.jl) | 3D | 3D dam break impacting rigid cubes/blocks with `RigidContacts` |
| 35 | [OWSC3d.jl](./OWSC3d.jl) | 3D | 3D oscillating wave surge converter flap (`HingeJoint`) |
| 36 | [WaterMill3d.jl](./WaterMill3d.jl) | 3D | 3D water mill with 5 damped hinges driven by free-surface flow |
| 37 | [ExternalVelocityShip2d.jl](./ExternalVelocityShip2d.jl) | 2D | Paddle-propelled ship hull with prescribed angular motor (`RigidVelocity`) |
