# DualSPHysics 01_Sloshing (SPHERIC Test 10) 3D Benchmark

Recreates the DualSPHysics [Sloshing Tank benchmark](https://dualsphysics.github.io/docs/benchmarks/sloshing/) (SPHERIC Test 10, `01_Sloshing`) in `SPHExampleGPU` with a 1-to-1 physics setup (`WendlandC2`, `FourtakasDensityDiffusion`, `SymplecticTimeStepping`, `UpdatedMDBCNoPenetration`, hydrostatic initialization, difference-form `ale = :ricci` shifting with $2h$ `FreeSurfaceMasks` and pairwise-conservative symmetric pressure, symmetric `DivergenceCleaning`, and tank-frame `ExternalForce` from `SloshingAccData.csv`). Set `SPH_DIVCLEAN=0` to disable divergence cleaning.

## Quick Start

```powershell
julia --project=gpu_version gpu_version\benchmark\dualsphysics_sloshing\Sloshing.jl
```

By default the script runs at a fast coarse resolution (`SPH_DP=0.010` m, full `8.30` s) so both `SPHExampleGPU` and `DualSPHysics v6.0` complete in minutes rather than hours. Override resolution or duration via environment variables:

```powershell
$env:SPH_DP = "0.005"          # or "0.002" for full SPHERIC Test 10 resolution
$env:SPH_DURATION = "8.30"
julia --project=gpu_version gpu_version\benchmark\dualsphysics_sloshing\Sloshing.jl
```

## Outputs

Saved under `runs/dp_<dp>/`:
- `Sloshing.vtkhdf`: Full 3D particle trajectory (`dt_out = 0.01 s`).
- `pressure_sph.csv`: Sensor 1 (`(-0.450, 0.0, 0.093) m`) Shepard-normalized pressure (`kclimit = 0.01`, matching DualSPHysics `MeasureTool`).
- `pressure_exp.csv`: SPHERIC Test 10 experimental pressure (`lateral_water_1x.txt`, converted from mbar to Pa).
- `pressure_dualsphysics.csv`: DualSPHysics v6.0 `MeasureTool` pressure (when `SPH_DUALSPHYSICS_DIR` or the local DualSPHysics v6.0 output folder is present).
- `SloshingComparison.pvsm` & `SloshingComparison.png`: Synchronized ParaView state (`TemporalShiftScale` + `AnnotateTime`) comparing `SPHExampleGPU`, `DualSPHysics v6.0`, and the Sensor 1 pressure curve.
