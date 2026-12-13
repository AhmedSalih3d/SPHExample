# SPHERIC Test 05 — 2D dam break over a wet bed

[SPHERIC Test 05 specification](https://www.spheric-sph.org/tests/test-05)
(Janosi et al., *Experiments in Fluids*, 2004; Crespo et al., *J. Waterway, Port, Coastal, and Ocean Eng.*, 2008)
models a 2D water column (`0.38 m × 0.15 m`) released by a vertical gate lifted at
`1.5 m/s` into a `2.0 m` tank containing a quiescent wet bed of depth `18 mm` or `38 mm`
(or `0 mm` dry bed).

Official digitized experimental free-surface profiles (`d18_1..7`, `d38_1..8`) and
front velocities (`veloc.txt`) are stored in [reference/](reference/sha256.toml).

## Run

From the repository root with an NVIDIA GPU:

```powershell
julia --project=gpu_version "gpu_version/validation cases/spheric_test_05/WetBedDamBreak.jl"
```

## Key settings in `WetBedDamBreak.jl`

- `wet_depth_mm`: `18` (default), `38`, or `0` (dry bed).
- `dx`: particle spacing in metres (`0.002` default; `0.001` for fine resolution).
- `use_isph`: set `SPH_ISPH=true` to run with matrix-free GPU `ISPHTimeStepping` (`free_surface = true`, `boundary_pressure_bc = :adami`, and `SPH_FS_DETECTION=geometric` or `kernel_sum`; defaults to WCSPH `SymplecticTimeStepping`).
- `boundary_mode`: `NoMDBC` (default), `SimpleMDBC`, or `UpdatedMDBC`.
- `open_paraview`: opens the animated 2D dam break with a synchronized experimental free-surface overlay above three snapshot profile charts (`WetBedComparison_dXX.py` via [paraview_wet_bed.py](paraview_wet_bed.py)). Set to `false` for headless runs.
