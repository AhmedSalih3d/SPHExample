# GPU Improved WCSPH Examples (`SalihBC` + `ConservativePressure`)

Standalone ports of all 37 fluid-coupled GPU examples in [`gpu_version/example/`](..)
configured with our improved Weakly-Compressible SPH formulation:

- **Geometry-free `SalihBC` boundaries:** layer-resolved cloned pressure, smooth
  fluid-centroid outward normals, non-clamping free-surface wall anti-sticking
  (cancels inward wall-normal suction on exposed free-surface walls while
  leaving submerged walls and negative pressures untouched), and bounded
  per-layer no-slip tangential extrapolation across `Fixed`, `Moving`, and
  `Floating` bodies with **zero `GhostPoints` and zero `GhostNormals`**.
- **Strictly-central 1st-order `ConservativePressure`:** matrix-free Block-PCG
  momentum projection (`iterations = 2, solve_every = 2`, fused setup pass +
  interaction-fused pair delta = **1.5 CP neighbor passes/step average**,
  down from 8–9) with standard symmetric SPH continuity
  (`apply_to_density = false`, `salih_consistent_operators = true`,
  `conservative_viscosity = 0.0`, `bulk_viscosity = 0.15`, compact 4th-order
  `velocity_filter`) preserving exact pairwise linear and angular momentum,
  paired with `GPUBoundaryForces = false`, `GPUFuseCorrector = true`, and
  dimension-aware interaction caching (`GPUCacheInteractionFields = true` in 2D;
  `false` in 3D, where 16-byte `VelRho{3, Float32}` is faster and saves
  8 bytes/particle of VRAM). The optional `K = 1` continuity
  projection (`apply_to_density = true`) is not energy-adjoint to the momentum
  correction and amplified particle-scale pressure noise in sloshing (≈3×
  interior, ≈14× wall-probe high-frequency noise), so the presets leave it off.
- **Regime-tailored regularization:**
  - *Enclosed & periodic internal flows:* Galilean-invariant variable-mass
    `:conservative_ale` shifting (`shifting_pressure_coeff = 0.001`,
    `shifting_flow_coeff = 12.0`, eliminating vacuum voids on internal walls
    and wakes while conserving mass, linear momentum, and kinetic energy). The
    screened Helmholtz pressure projection is opt-in (`pressure_projection = 2.0`,
    `pressure_projection_every = 8`; the lid-driven cavity keeps it); combined
    with `apply_to_density = true` it made the near-inviscid moving square diverge.
  - *Free-surface, wave, open-boundary & floating flows:* smooth C¹ free-surface
    ramp (`free_surface_threshold = 0.85`) and `:linear2` Graph-Laplacian edge
    weights.

Every case writes to its own isolated subfolder under
`gpu_version/output/wcsph/<case_name>/`.

## Selecting from a list-group (up to 5 cases at a time)

Launch the interactive list-group selector from the repository root:

```powershell
julia --project=gpu_version gpu_version/example/WCSPH/RunWCSPH.jl
```

1. Pick one of the four category list-groups (or **All Groups**).
2. Toggle **1 to 5** cases with `Space`/`Enter` and press `d` to run them
   sequentially in one warmed CUDA session.

For non-interactive / CLI batch runs (up to 5 cases per invocation):

```powershell
# List all 37 improved WCSPH cases by group
julia --project=gpu_version gpu_version/example/WCSPH/RunWCSPH.jl --list

# Run up to 5 cases by index or name, with optional duration / visualization overrides
julia --project=gpu_version gpu_version/example/WCSPH/RunWCSPH.jl --select 1,8,9,11,23 --no-visualize
julia --project=gpu_version gpu_version/example/WCSPH/RunWCSPH.jl --select Dambreak2dMDBC,MovingSquare2d,LidDrivenCavity2d --duration 0.2 --no-visualize
```

## Running an individual improved WCSPH case

Every script is also directly runnable on its own:

```powershell
julia --project=gpu_version gpu_version/example/WCSPH/Dambreak2dMDBC.jl
julia --project=gpu_version gpu_version/example/WCSPH/MovingSquare2d.jl
julia --project=gpu_version gpu_version/example/WCSPH/LidDrivenCavity2d.jl
```

Environment overrides supported by every script:

- `SPH_WCSPH_DURATION`: override physical duration in seconds.
- `SPH_WCSPH_SAVE_DIR`: override output directory.
- `SPH_WCSPH_VISUALIZE=false`: disable automatic ParaView launch.
- `SPH_WCSPH_OPEN_LOG=false`: disable automatic log-file launch.
- `SPH_LIVE_VIEWER=true`: stream live frames to `LiveViewer`.

## Ported improved WCSPH case catalog (37 cases)

### 1. Dam Breaks & Hydrostatics

| # | Script | Dim | Physics & Improved WCSPH highlights |
| ---: | --- | :---: | --- |
| 1 | [Dambreak2dMDBC.jl](./Dambreak2dMDBC.jl) | 2D | Free-surface dam break, zero-ghost `SalihBC` + `ConservativePressure` (`free_surface_threshold = 0.85`) |
| 2 | [Dambreak3d.jl](./Dambreak3d.jl) | 3D | 3D dam break, `SalihBC` + `ConservativePressure`, spherical row clip |
| 3 | [DualGPUDamBreak3D.jl](./DualGPUDamBreak3D.jl) | 3D | Distributed Dual-GPU `SalihBC` + `ConservativePressure` (virtual `(0,0)` fallback on 1 GPU) |
| 4 | [StillWedgeMDBC.jl](./StillWedgeMDBC.jl) | 2D | Hydrostatic tank with 45° bottom wedge, geometry-free `SalihBC` + `ConservativePressure` |
| 5 | [StillWedgeMiddleSquareMDBC.jl](./StillWedgeMiddleSquareMDBC.jl) | 2D | Hydrostatic wedge tank with central obstacle, zero-ghost `SalihBC` + `ConservativePressure` |
| 6 | [DucklingMDBC.jl](./DucklingMDBC.jl) | 3D | 3D duckling tank with geometry-free `SalihBC` (no `GhostNodes.csv` required) + `ConservativePressure` |
| 7 | [DucklingMeasurements.jl](./DucklingMeasurements.jl) | 3D | 3D duckling tank with pressure, velocity, water-column, and free-surface probes (`SalihBC` + `ConservativePressure`) |

### 2. Enclosed, Periodic & Open-Boundary Flows

| # | Script | Dim | Physics & Improved WCSPH highlights |
| ---: | --- | :---: | --- |
| 8 | [MovingSquare2d.jl](./MovingSquare2d.jl) | 2D | Closed-tank moving square, `SalihBC` + `ConservativePressure` (`:wall_tangential` + `velocity_filter = 0.10`) |
| 9 | [LidDrivenCavity2d.jl](./LidDrivenCavity2d.jl) | 2D | Re = 100 cavity, `SalihBC` + `ConservativePressure` (`:wall_tangential` + Helmholtz PPE) |
| 10 | [Poiseuille2d.jl](./Poiseuille2d.jl) | 2D | Periodic plane Poiseuille flow with `ExternalForce`, `SalihBC` + `ConservativePressure` |
| 11 | [Periodicity2d.jl](./Periodicity2d.jl) | 2D | Shifted-periodic dam break (`PeriodicBoundary` with vertical seam shift), `SalihBC` + `ConservativePressure` |
| 12 | [SloshingTank.jl](./SloshingTank.jl) | 2D | Rolling sloshing tank (`PrescribedMotion` rotation) with wall pressure probe, `SalihBC` + `ConservativePressure` |
| 13 | [ImpingingJet2d.jl](./ImpingingJet2d.jl) | 2D | Open-boundary `ImpingingJet` on a geometry-free `SalihBC` plate + `ConservativePressure` |
| 14 | [Boat3d.jl](./Boat3d.jl) | 3D | Open-boundary `OpenChannel` towing tank past a fixed STL boat hull (`SalihBC` + `ConservativePressure`) |

### 3. Waves, Damping & Variable Resolution

| # | Script | Dim | Physics & Improved WCSPH highlights |
| ---: | --- | :---: | --- |
| 15 | [WavesPiston2d.jl](./WavesPiston2d.jl) | 2D | Second-order regular/irregular piston wave flume (`beach` or `damping`), `SalihBC` + `ConservativePressure` |
| 16 | [WavemakerFile2d.jl](./WavemakerFile2d.jl) | 2D | CIEMito file-driven piston wavemaker flume (`SalihBC` + `ConservativePressure`) |
| 17 | [Wavemaker3d.jl](./Wavemaker3d.jl) | 3D | 3D sinusoidal piston wavemaker with lateral periodicity and sloping beach (`SalihBC` + `ConservativePressure`) |
| 18 | [WaveRunup3d.jl](./WaveRunup3d.jl) | 3D | 3D wave run-up over slope and 98 STL armour blocks (`SalihBC` + `ConservativePressure`) |
| 19 | [Bathymetry2d.jl](./Bathymetry2d.jl) | 2D | Shoaling waves over Delaunay-interpolated surveyed bathymetry (`SalihBC` + `ConservativePressure`) |
| 20 | [Damping.jl](./Damping.jl) | 3D | Planar, angled, box, and cylindrical `SimDamping` zones (`SalihBC` + `ConservativePressure`) |
| 21 | [RZFlow2d.jl](./RZFlow2d.jl) | 2D | Recirculating barrier flow driven by `UniformFlowZone` relaxation (`SalihBC` + `ConservativePressure`) |
| 22 | [VResolutionDamBreak2d.jl](./VResolutionDamBreak2d.jl) | 2D | Coupled two-domain variable-resolution WCSPH with geometry-free `SalihBC` |

### 4. Floating Bodies, Motors & Multibody FSI

| # | Script | Dim | Physics & Improved WCSPH highlights |
| ---: | --- | :---: | --- |
| 23 | [FloatingCylinder2d.jl](./FloatingCylinder2d.jl) | 2D | Sinking cylinder (`RelativeWeight = 1.2`, `PauseTime = 1.0`) with `RigidContacts`, `SalihBC` + `ConservativePressure` |
| 24 | [MultipleFloatingCylinders2d.jl](./MultipleFloatingCylinders2d.jl) | 2D | Four cylinders (`RelativeWeight = 0.7, 1.0, 1.2, 1.5`) in one tank (`SalihBC` + `ConservativePressure`) |
| 25 | [FloatingBox3d.jl](./FloatingBox3d.jl) | 3D | 3D floating box in periodic piston wave tank (`SalihBC` + `ConservativePressure`) |
| 26 | [FloatingWavesFlap2d.jl](./FloatingWavesFlap2d.jl) | 2D | Floating box in flap-generated nonlinear waves (`SalihBC` + `ConservativePressure`) |
| 27 | [FloatingWavesPiston2d.jl](./FloatingWavesPiston2d.jl) | 2D | Floating box in regular piston waves (`SalihBC` + `ConservativePressure`) |
| 28 | [ExternalForces.jl](./ExternalForces.jl) | 3D | Container with fixed sphere under time-varying linear & angular body forces (`SalihBC` + `ConservativePressure`) |
| 29 | [WheelPeriodic3d.jl](./WheelPeriodic3d.jl) | 3D | Motor-driven paddle wheel in a periodic trough (`SalihBC` + `ConservativePressure`) |
| 30 | [PointAbsorber2d.jl](./PointAbsorber2d.jl) | 2D | Heaving point absorber with `LinearSpring` / `CoulombDamper` PTO (`SalihBC` + `ConservativePressure`) |
| 31 | [Pelamis2d.jl](./Pelamis2d.jl) | 2D | 4-segment articulated Pelamis WEC (`PointLineJoint` + `HingeJoint`s), `SalihBC` + `ConservativePressure` |
| 32 | [FlexibleGate2d.jl](./FlexibleGate2d.jl) | 2D | 5-link elastic-hinge gate under hydrostatic loading (`RigidBodyDynamics`, `SalihBC` + `ConservativePressure`) |
| 33 | [CurrentWheelPulley2d.jl](./CurrentWheelPulley2d.jl) | 2D | `OpenChannel` current wheel coupled via `PulleyJoint` (`SalihBC` + `ConservativePressure`) |
| 34 | [DamBreakCubes3d.jl](./DamBreakCubes3d.jl) | 3D | 3D dam break impacting rigid cubes/blocks with `RigidContacts` (`SalihBC` + `ConservativePressure`) |
| 35 | [OWSC3d.jl](./OWSC3d.jl) | 3D | 3D oscillating wave surge converter flap (`HingeJoint`, `SalihBC` + `ConservativePressure`) |
| 36 | [WaterMill3d.jl](./WaterMill3d.jl) | 3D | 3D water mill with 5 damped hinges driven by free-surface flow (`SalihBC` + `ConservativePressure`) |
| 37 | [ExternalVelocityShip2d.jl](./ExternalVelocityShip2d.jl) | 2D | Paddle-propelled ship hull with prescribed angular motor (`RigidVelocity`, `SalihBC` + `ConservativePressure`) |
