# SPHERIC Test 06 — 2D moving square in a closed tank

[SPHERIC Test 06 specification](https://www.spheric-sph.org/tests/test-06)
accelerates a `1 m × 1 m` square horizontally inside a `10 m × 5 m` closed tank
filled with viscous fluid at Reynolds numbers `50`, `100`, or `150`.

Official benchmark motion and finite-difference drag reference tables are stored
in [reference/](reference/README.md).

Both solver modes in `MovingSquare.jl` and the standalone ISPH runner use
Wendland C2 with smoothing length `h = 2√2 × dx` and support radius `H = 2h`.
The wall thickness is `ceil(H / dx) + 1` particle layers (seven layers).

## Run

From the repository root with an NVIDIA GPU:

```powershell
julia --project=gpu_version "gpu_version/validation cases/spheric_test_06/MovingSquare.jl"
```

## Key settings in `MovingSquare.jl`

- `SPH_ISPH`: `true` by default. This uses matrix-free GPU ISPH with the multigrid PPE preconditioner, `GPURebuildSkin = 0.04` (skipping per-step cell-list rebuilds and coarse Galerkin `A_c` reassembly while particle cell-face overflow stays below `0.04 H`); set it to `false` to run the WCSPH comparison.
- `reynolds`: `50`, `100` (default), or `150`.
- `dx`: particle spacing in metres (default `0.025`; must divide `10`, `5`, and `1`).
- `SPH_BOUNDARY_MODE`: `NoMDBC` (default for ISPH), `SalihBC` (default for WCSPH), `SimpleMDBC`, `UpdatedMDBC`, or `DBCPlus`.
- `SPH_CP_SALIH_CONSISTENCY`: enable the consistent SalihBC pressure and shear operators (default `1` for SalihBC; set `0` for the previous formulation).
- `SPH_CP_VISC`: conservative viscous stress blend. The example uses `0.5` for the consistent SalihBC formulation at `dx <= 0.025`, and `0.25` at coarser spacing or with the previous formulation.
- `SPH_CP_VEL_FILTER`: compact (`r < min(h, 1.8 dx)` with compact `r_g = min(H, 2.85 dx)` gradient) 4th-order conservative high-pass velocity filter gain (default `0.10` with consistent SalihBC; `0.0` otherwise) that suppresses particle-scale velocity jitter while preserving linear/quadratic shear, thin separation bubbles, and wake flow.
- `SPH_CP_REG_DAMP`: radial dashpot damping on the short-range pair regularizer (default `0.25` with `NoShifting`).
- `SPH_CP_ITERS` / `SPH_CP_PPE_EVERY`: CP Block-PCG iterations (default `3`) and Helmholtz PPE cadence `M` (default `4`).
- `SPH_C0`: sound-speed override in m/s. Set it to `40` to reproduce the Re = 100 SalihBC formulation comparisons.
- `open_paraview`: opens the combined particle + pressure/viscous drag comparison state (`ForceComparison_ReXXX.py` via `paraview_force_plot.py`) against the official finite-difference reference curves. Set to `false` for headless runs.

## Speed and accuracy

On an NVIDIA RTX A1000 Laptop GPU (`sm_86`, `Float32`), a warmed full-duration
`Re = 100`, `dx = 0.025 m` run took **32.82 s** end-to-end with the default
ISPH + multigrid path with `GPURebuildSkin = 0.04` and coarse Galerkin `A_c`
reuse (**1,468** cell-list rebuilds over **4,611** steps, down from **35.86 s**
and **4,612** rebuilds without skin, **1.093×** faster), versus **174.79 s**
with `SPH_ISPH=false`. The default ISPH drag history had **1.172%** total NRMSE
(`1.295%` pressure, `1.160%` viscous) against the official reference at the
0.02 s output times.

## Force post-processing

[`square_drag.jl`](square_drag.jl) reads the saved particle fields and builds a local
grid covering the square and any mirrored ghost queries. It preserves the order
of neighbors within each cell and evaluates the force terms in Float64.

For SalihBC with the consistent operators enabled, the reconstruction uses the same
deviatoric stress and fluid-wall tangent projection as the force kernel. The
driver passes `salih_consistent_operators` to the reconstruction. When replaying
saved results, set this keyword to the formulation used by the simulation
(the default `false` reproduces the previous stress reconstruction). The
reported pressure drag is the pressure contribution reconstructed from the
saved particle fields, and the viscous drag includes the selected laminar
stress blend. The artificial regularization, graph-Laplacian pressure correction
and Helmholtz projection contribute to the particle evolution and are excluded
from these drag reconstructions.

For mirrored viscosity, the driver saves the original ghost offsets in memory.
Each frame maps the translating square's particles back to their lattice cells
so Float32 rounding cannot turn diagonal offsets into single-face offsets.
When replaying archived frames without that table, the measurement reconstructs
offsets from integer cell distances. Both paths assume a complete, axis-aligned
square with no rotation. Run `julia --project=../.. test_square_drag.jl` from
this directory to check the mapping.

![Elapsed time for 11 frames of each force history](force_performance.png)

The chart compares the force loop from `7e08a969` with the local grid on 11 evenly
spaced frames per file (Re 100, dx = 0.025 m). Each implementation ran in a Julia
function, with one warm-up followed by five pairs in alternating order. Times
include opening the file, reading VTKHDF data and computing both coefficients.
They exclude simulation, CSV writing and ParaView. The UpdatedMDBC measurement
replays archived frames using the current WCSPH force settings.

On the complete 401-frame ISPH file, the optimized median was 1.39 s over five
warm runs. Against the saved CSV, times and pressure coefficients matched exactly.
The maximum absolute viscous coefficient difference was 2.23e-16 or less.
