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

- `reynolds`: `50`, `100` (default), or `150`.
- `dx`: particle spacing in metres (default `0.025`; must divide `10`, `5`, and `1`).
- `boundary_mode`: `NoMDBC` (default), `SimpleMDBC`, or `UpdatedMDBC`.
- `open_paraview`: opens the combined particle + pressure/viscous drag comparison state (`ForceComparison_ReXXX.py` via `paraview_force_plot.py`) against the official finite-difference reference curves. Set to `false` for headless runs.

## Force post-processing

[`square_drag.jl`](square_drag.jl) reads the saved particle fields and builds a local
grid covering the square and any mirrored ghost queries. It preserves the order
of neighbors within each cell and evaluates the force terms in Float64.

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
