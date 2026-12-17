# DualSPHysics 01_Sloshing (SPHERIC Test 10) 3D Benchmark

Recreates the DualSPHysics [Sloshing Tank benchmark](https://dualsphysics.github.io/docs/benchmarks/sloshing/) (SPHERIC Test 10, `01_Sloshing`) in `SPHExampleGPU` with a 1-to-1 physics setup (`WendlandC2`, `FourtakasDensityDiffusion`, `SymplecticTimeStepping`, `UpdatedMDBCNoPenetration`, hydrostatic initialization, difference-form `ale = :ricci` shifting with $2h$ `FreeSurfaceMasks`, 1st-order strictly-central `ConservativePressure` enabled by default, symmetric `DivergenceCleaning`, and tank-frame `ExternalForce` reconstructed from the SPHERIC Test 10 datasets bundled in this repository).

No local DualSPHysics or ParaView installation is required; the script runs on any PC with a CUDA-capable NVIDIA GPU and only uses dependencies declared in `gpu_version/Project.toml`.

## Quick Start

```powershell
julia --project=gpu_version gpu_version\benchmark\dualsphysics_sloshing\Sloshing.jl
```

By default the script runs at a fast coarse resolution (`SPH_DP=0.010` m, full `8.30` s) with `ConservativePressure` enabled (`SPH_CONSERVATIVE_PRESSURE=1`, `SPH_CP_ITERS=4`, `SPH_CP_DENSITY=0`). Override options via environment variables:

```powershell
$env:SPH_DP = "0.005"                   # or "0.002" for full SPHERIC Test 10 resolution
$env:SPH_DURATION = "8.30"
$env:SPH_CONSERVATIVE_PRESSURE = "1"    # default: 1 (set 0 to disable)
$env:SPH_CP_ITERS = "4"                 # default: 4 Block-PCG iterations
$env:SPH_CP_DENSITY = "0"               # default: 0 (set 1 for 1st-order B^-1 continuity)
$env:SPH_DIVCLEAN = "1"                 # default: 1 (set 0 to disable)
$env:SPH_SKIP_PARAVIEW = "0"            # set 1 to skip pvpython .pvsm/.png generation
julia --project=gpu_version gpu_version\benchmark\dualsphysics_sloshing\Sloshing.jl
```

## Outputs

Saved under `runs/dp_<dp>_cp/` (or `runs/dp_<dp>_cp_rho/` / `runs/dp_<dp>/`, or `SPH_OUTPUT_DIR`):
- `Sloshing.vtkhdf`: Full 3D particle trajectory (`dt_out = 0.01 s`).
- `pressure_sph.csv`: Sensor 1 (`(-0.450, 0.0, 0.093) m`) Shepard-normalized pressure (`kclimit = 0.01`, matching DualSPHysics `MeasureTool`).
- `pressure_exp.csv`: SPHERIC Test 10 experimental pressure (from the repository-bundled `lateral_water.csv` or `SPH_EXP_DATA`).
- `pressure_dualsphysics.csv`: DualSPHysics v6.0 `MeasureTool` pressure (optional, when `SPH_DUALSPHYSICS_DIR` or `DUALSPHYSICS_ROOT` is provided).
- `SloshingComparison.pvsm` & `SloshingComparison.png`: Synchronized ParaView state (`TemporalShiftScale` + `AnnotateTime`) comparing `SPHExampleGPU`, experimental Sensor 1 pressure, and (when provided) `DualSPHysics v6.0`.
