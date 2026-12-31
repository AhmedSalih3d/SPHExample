# Physics & Solvers

This page summarizes the core numerical methods available in `SPHExample` and `SPHExampleGPU`. For exact function signatures and keyword options, consult the [CPU API Reference](api/cpu.md) and [GPU API Reference](api/gpu.md).

---

## SPH Kernels

Both packages support 2D and 3D radial smoothing kernels via `SPHKernel`:

- **Wendland family:** `WendlandC0`, `WendlandC2` (default quintic), `WendlandC4`, `WendlandC6`, `WendlandCM05`, `WendlandCM04`
- **B-spline:** `CubicSpline` (with optional `tensile_correction`)

Evaluate kernel weights and gradients via `Wᵢⱼ` and `∇Wᵢⱼ`.

---

## Time Integrators

Configured via `TimeSteppingMode` on `SimulationMetaData`:

- `SymplecticTimeStepping` — second-order symplectic predictor-corrector (default for most WCSPH cases).
- `SingleNeighborTimeStepping` — single neighbor-loop evaluation per step.
- `RK4TimeStepping` (`SPHExampleGPU`) — classical fourth-order Runge-Kutta.
- `DualSPHysicsSymplectic` (`SPHExampleGPU`) — reference DualSPHysics-compatible symplectic scheme with optional `respect_stability_limits = true`.
- `ISPHTimeStepping` (`SPHExampleGPU`) — projection-based Incompressible SPH solving a Pressure Poisson Equation (PPE) on GPU with multigrid / persistent PCG preconditioning, CUDA graphs, and balanced incremental projection (`isph_case_time_stepping`).

---

## Boundary Conditions

Selected via the `MDBCMode` type parameter of `SimulationMetaData`:

- `NoMDBC` — standard Dynamic Boundary Conditions (DBC); wall particles evolve density from fluid neighbors only.
- `SimpleMDBC` — ghost-node modified DBC using precomputed `GhostPoints` and `GhostNormals`.
- `UpdatedMDBC` / `UpdatedMDBCWithImpedance` / `UpdatedMDBCNoPenetration` — enhanced mDBC with hydrostatic/acceleration correction and mirrored viscous velocity.
- `FreeSlipMDBC` / `FreeSlipMDBCNoPenetration` — free-slip wall variants.
- `SalihBC` (`SPHExampleGPU`) — geometry-free boundary condition requiring **zero ghost points and zero ghost normals** across fixed, moving, and curved floating walls. See the [SalihBC + ConservativePressure Atlas](generated/salih_bc_validation.md) and [Floating-Body Roll Resonance](generated/floating_roll_resonance.md).

---

## Viscosity & Density Diffusion

### Viscosity (`SPHViscosity`)

- `ZeroViscosity`
- `ArtificialViscosity` (Monaghan artificial viscosity)
- `Laminar` (Morris physical viscosity)
- `MonaghanGingold` (`SPHExampleGPU`)
- `LaminarSPS` (laminar + sub-particle-scale turbulence closure)

### Density Diffusion (`SPHDensityDiffusion`)

- `ZeroDensityDiffusion`
- `ZeroGravityLinearDensityDiffusion`
- `LinearDensityDiffusion`
- `ComplexDensityDiffusion` / `TaylorComplexDensityDiffusion`
- `FourtakasDensityDiffusion` / `TaylorFourtakasDensityDiffusion` (`SPHExampleGPU`)
- `AntuonoDensityDiffusion` (`SPHExampleGPU`)

---

## Conservative Pressure, Shifting & Divergence Cleaning (`SPHExampleGPU`)

- **`ConservativePressure`:** Variational/conservative pressure and unified Galilean-invariant particle shifting (`:wall_tangential`, `:transport_velocity`, `:conservative_ale`) with Sun (2019) Eq. 14 ratchet-free ALE continuity.
- **Standard Shifting:** `NoShifting`, `PlanarShifting`, `ConsistentShifting`.
- **`DivergenceCleaning`:** Optional acoustic/hyperbolic divergence damping.

---

## Domain Features (`SPHExampleGPU`)

- **Open Boundaries:** `OpenChannel`, `ImpingingJet`, `SpinningInlet` (`inlet_geometry`).
- **Periodic Boundaries:** `PeriodicBoundary`, `PeriodicBox`.
- **Damping & External Forces:** `DampingZone`, `DampingBox`, `DampingCylinder`, `UniformFlowZone`, `ExternalForce`.
- **Floating & Rigid Bodies:** `FloatingDetails`, `FloatingConstraints`, `RigidBodyDynamics`, `RigidContacts`, `BallJoint`, `HingeJoint`, `PointLineJoint`, `PulleyJoint`, `LinearSpring`, `CoulombDamper`, `BodySpring`.
- **Prescribed Motion:** `MotionDetails`, `RotationMotion`, `PrescribedMotion`, `MotionSystem`, `piston_wave_trajectory`, `SampledTrajectory`, `MotionSequence`.
- **Variable Resolution:** `VariableResolutionBox`, `VariableResolutionConfig`, `run_variable_resolution_simulation`.
- **Dual-GPU Execution:** `DualGPU` / `DualGPUConfig` spatial domain decomposition — see [Dual-GPU Simulation](generated/dual_gpu_simulation.md).
