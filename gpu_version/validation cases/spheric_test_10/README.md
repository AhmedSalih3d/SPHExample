# SPHERIC Test 10 — 2D sloshing wave impact

[SPHERIC Test 10 specification](https://www.spheric-sph.org/tests/test-10)
(Souto-Iglesias & Botia-Vera, CEHINAV-UPM; Delorme et al., *Ocean Engineering* 36, 2009)
models a closed 2D rectangular tank (`900 mm × 508 mm`) undergoing measured periodic
roll motion about its bottom midpoint `(0, 0)`, recording wall impact pressures at
**Sensor 1** (lateral wall, `y = 93 mm`) for 18% fill (`H = 93 mm`) and **Sensor 3**
(roof, `25 mm` from the left wall) for 70% fill (`H = 355.6 mm`).

200 Hz resampled CEHINAV-UPM roll-angle and experimental pressure histories for all
four fluid/fill combinations are stored in [reference/](reference/sha256.toml).

## Run

From the repository root with an NVIDIA GPU:

```powershell
julia --project=gpu_version "gpu_version/validation cases/spheric_test_10/SloshingImpact.jl"
```

## Key settings in `SloshingImpact.jl`

- `case_name`: `"lateral_water"` (default), `"lateral_oil"`, `"roof_water"`, or `"roof_oil"`.
- `dx`: particle spacing in metres (`0.002` default).
- `use_isph`: set `SPH_ISPH=true` to run with matrix-free GPU `ISPHTimeStepping` (`free_surface = true`, `boundary_pressure_bc = :adami` with rotating-wall acceleration, and `SPH_FS_DETECTION=geometric` or `kernel_sum`; defaults to WCSPH `SymplecticTimeStepping`).
- `boundary_mode`: `UpdatedMDBC` (default, using rotating walls via `PrescribedMotion` and 19 mm sensor-diaphragm wall pressure sampling), `SimpleMDBC`, or `NoMDBC`.
- `open_paraview`: opens the animated rolling sloshing tank above the synchronized experimental vs GPU sensor pressure chart (`SloshingComparison_<case>.py` via [paraview_sloshing.py](paraview_sloshing.py)). Set to `false` for headless runs (which still render the comparison PNG via `pvpython` when available).

## Physical notes

- Water cases (`Re ≈ 9.8 × 10⁴`) use `ArtificialViscosity(α = 0.02)` (`c₀ = 20 √(gH)`) and `ComplexDensityDiffusion()`; sunflower-oil cases (`Re ≈ 1,748`) use `LaminarSPS(ν₀ = 5e-5)`.
- Because the physical CEHINAV-UPM tank has a narrow `1x = 62 mm` breadth, 2D oil simulations omit front/back plexiglass wall Stokes boundary-layer drag and therefore predict stronger, earlier impacts than the `1x` experiment (as also noted in the SPHERIC Test 10 specification and published DualSPHysics/Suna 2D benchmarks).
