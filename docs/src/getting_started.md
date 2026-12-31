# Getting Started

## Installation

Clone the repository and instantiate either the CPU package (`SPHExample`) or the CUDA GPU package (`SPHExampleGPU`):

### CPU Package (`SPHExample`)

```bash
git clone https://github.com/AhmedSalihNOV/SPHExample.git
cd SPHExample
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

### GPU Package (`SPHExampleGPU`)

Requires Julia 1.12+ and an NVIDIA CUDA-capable GPU:

```bash
julia --project=gpu_version -e 'using Pkg; Pkg.instantiate()'
```

---

## Running Your First Simulation

### CPU Example

On Julia 1.12, launch multithreaded CPU runs with an explicit compute thread count and no interactive thread (`-t N,0`):

```bash
julia -t 8,0 --project=. example/StillWedgeMDBC.jl
```

### GPU Example

```bash
julia --project=gpu_version gpu_version/example/Dambreak2dMDBC.jl
```

Most example scripts are self-contained: they construct `SimulationConstants`, `SimulationMetaData`, particle geometry (either from CSV files in `input/` or directly via `PolygonDrawing` / `ParticleGenerator` on GPU), and call `RunSimulation`.

### Minimal GPU Script Structure

```julia
using SPHExampleGPU

SimConstants = SimulationConstants{Float32}(
    dx = 0.02,
    c₀ = 42.5,
    δᵩ = 0.1,
    CFL = 0.5,
)

SimMetaData = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, SalihBC, StoreLog}(
    SimulationName = "MyCase",
    SaveLocation = "output",
    TimeSteppingMode = SymplecticTimeStepping(),
    SimulationTime = 2.0,
    OutputEach = 0.02,
)
```

---

## Output, Visualization & Diagnostics

- **VTKHDF for ParaView (5.12+):** Simulations write particle and optional cell-grid time series in VTKHDF (`.vtkhdf`) format. Set `AutoOpenParaview` or open the generated `.vtkhdf` file directly in ParaView.
- **Live WebGPU Viewer (`SPHExampleGPU`):** Stream frames interactively to a browser while a simulation runs via `LiveViewer` / `enable_live_viewer!`.
- **Measurements & Probes:** Pass `SimMeasurements = MeasurementConfig(...)` to `RunSimulation` to sample pressure/velocity probes (`MeasurementProbe`), water columns (`WaterColumnProbe`), and free-surface elevations (`FreeSurfaceDomain`) at output times.
- **Restart Checkpoints (`SPHExampleGPU`):** Save and resume long GPU simulations with `save_restart_checkpoint`, `load_restart_checkpoint`, and `prepare_restart!`.

---

## Running the Test Suites

### CPU Tests

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

### GPU Tests

```bash
julia --project=gpu_version gpu_version/test/runtests.jl
```

Focused GPU regression files can also be run individually (for example `gpu_version/test/damping.jl`, `gpu_version/test/gpu_memory.jl`, `gpu_version/test/updated_mdbc.jl`, `gpu_version/test/dual_gpu.jl`, `gpu_version/test/salih_bc.jl`, and `gpu_version/test/ppe.jl`).

---

## Building This Documentation Locally

```bash
julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.develop(path="gpu_version"); Pkg.instantiate()'
julia --project=docs docs/make.jl
```

The generated static site is written to `docs/build/` and can be previewed with any local HTTP server (for example `python -m http.server -d docs/build 8000`).
