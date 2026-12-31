# SPHExample.jl & SPHExampleGPU.jl

**Weakly-compressible (WCSPH) and incompressible (ISPH) Smoothed Particle Hydrodynamics in Julia — for multithreaded CPUs and NVIDIA CUDA GPUs.**

This repository provides two closely aligned Julia packages:

- **`SPHExample`** (repository root) — a clean, educational multithreaded CPU WCSPH solver in 2D and 3D.
- **`SPHExampleGPU`** (`gpu_version/`) — a full-featured CUDA GPU port with the same core API plus GPU-accelerated ISPH, `SalihBC` and mDBC boundary conditions, `ConservativePressure`, floating/rigid bodies with mechanical joints, open and periodic boundaries, damping zones, variable resolution, dual-GPU domain decomposition, VTKHDF output, and a live WebGPU viewer.

---

## Highlights

| Capability | `SPHExample` (CPU) | `SPHExampleGPU` (CUDA) |
| --- | --- | --- |
| Dimensions & precision | 2D / 3D, `Float32` / `Float64` | 2D / 3D, `Float32` / `Float64` (optional `Float64` positions) |
| Time integrators | Symplectic, Single-neighbor | Symplectic, Single-neighbor, RK4, DualSPHysics-Symplectic, **ISPH** |
| Boundary conditions | Dynamic (DBC), mDBC | DBC, `SimpleMDBC`, `UpdatedMDBC`, `FreeSlipMDBC`, **`SalihBC`** (geometry-free) |
| Viscosity & diffusion | Artificial, Laminar, Laminar+SPS; Linear/Complex δ-SPH | + Monaghan-Gingold, Fourtakas, Antuono, `ConservativePressure` |
| Geometry & particles | CSV particle layouts | Polygon drawing, STL discretization, hydrostatic sampling, automatic mDBC ghosts |
| Rigid & floating bodies | Prescribed motion | 6-DOF floating bodies, hinges, ball/pulley/point-line joints, springs, Coulomb dampers |
| Multi-GPU & adaptivity | Multithreaded CPU | **Dual-GPU** spatial decomposition & nested **Variable Resolution** |
| Output & visualization | VTKHDF (ParaView 5.12+), CSV probes | Async VTKHDF, cell-grid export, restart checkpoints, **Live WebGPU Viewer** |

---

## Where to Go Next

- **New to the project?** Start with [Getting Started](getting_started.md) for installation, running your first 2D/3D simulation, and opening VTKHDF output in ParaView.
- **Exploring the physics?** Read [Physics & Solvers](physics_and_solvers.md) for an overview of kernels, integrators, boundary conditions, and pressure/shifting schemes.
- **Looking for validation results?** Browse the [SalihBC + ConservativePressure Atlas](generated/salih_bc_validation.md), [Floating-Body Roll Resonance](generated/floating_roll_resonance.md), and the 12 native CUDA validation studies in the sidebar.
- **Optimizing or scaling on GPUs?** See [Dual-GPU Simulation](generated/dual_gpu_simulation.md), the [GPU Performance Roadmap](generated/gpu_performance_roadmap.md), and the [StillWedge GPU Walkthrough](generated/StillWedgeGPUWalkthrough.md).
- **Looking up types & functions?** Use the searchable [CPU API Reference (`SPHExample`)](api/cpu.md) and [GPU API Reference (`SPHExampleGPU`)](api/gpu.md).
