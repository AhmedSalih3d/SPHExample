# SPHERIC Test 06 — 2D moving square in a closed tank

[SPHERIC Test 06 specification](https://www.spheric-sph.org/tests/test-06)
accelerates a `1 m × 1 m` square horizontally inside a `10 m × 5 m` closed tank
filled with viscous fluid at Reynolds numbers `50`, `100`, or `150`.

Official benchmark motion and finite-difference drag reference tables are stored
in [reference/](reference/README.md).

Both solver modes in `MovingSquare.jl` and the standalone ISPH runner use
Wendland C2 with support radius `H = 2h`. The standalone runner uses
`h = 2√2 × dx`. `MovingSquare.jl` uses `h = 1.5 × dx`, because the layer of slow fluid on the square is only a few
particles thick (see [Viscous drag](#viscous-drag)). The wall thickness is
`ceil(H / dx) + 1` particle layers: seven in the standalone runner, five in
`MovingSquare.jl`.

## Run

From the repository root with an NVIDIA GPU:

```powershell
julia --project=gpu_version "gpu_version/validation cases/spheric_test_06/MovingSquare.jl"
```

## Key settings in `MovingSquare.jl`

- `SPH_ISPH`: `true` by default. This uses matrix-free GPU ISPH with the multigrid PPE preconditioner, `GPURebuildSkin = 0.04` (skipping per-step cell-list rebuilds and coarse Galerkin `A_c` reassembly while particle cell-face overflow stays below `0.04 H`); set it to `false` to run the WCSPH comparison.
- `SPH_ISPH_PROJECTION`: `chorin` or `balanced` (default), the second-order energy-balanced incremental projection (`incremental_pressure_weight = 0.5`, `trapezoidal_predictor = true`, `pressure_warm_start = :extrapolate`); see [ISPH projection](#isph-projection).
- `SPH_ISPH_WARM_START`: `value` (Chorin default), `extrapolate` (balanced default), `balanced_extrapolate`, `residual_history` or `recycle`. `balanced_extrapolate` requires balanced ISPH and scales only the changing part of the pressure with the timestep ratio. The last two use three pressure-history vectors; `recycle` also projects along the last PCG direction. Extra operator evaluations can outweigh iteration savings.
- `SPH_ISPH_PREDICTOR_AB2=true` enables the experimental variable-step nonpressure predictor without changing the projection or CFL limits.
- `SPH_ISPH_BATCH_STEPS=true` queues persistent pressure solves between skin checks. A device clock samples the square's prescribed trajectory using the actual adaptive timesteps. `SPH_ISPH_FIXED_DT` optionally selects a positive constant step in seconds; compare against **the same fixed step** with batching off. The default remains adaptive with batching disabled.

  On an RTX A1000 Laptop GPU (Re 100, 86,100 particles, balanced projection,
  extrapolation, persistent PCG), adaptive batching reduced step-state transfers
  from 4,720/4,720 to 2,983/4,717 over eight simulated seconds. Frames 25–400
  took 12.063 vs 11.835 s, with wall-resolved total drag RMSE through 7 s of
  0.16514 vs 0.16635. Frames 0–400 including compilation instead took 45.482
  vs 64.156 s. These are single runs, not a guaranteed speedup. The host still
  queues kernels and handles skin checks, rebuilds and output.
- `SPH_ISPH_PRECONDITIONER`: `auto` (default) selects `multigrid_persistent` on cooperative-launch GPUs and `multigrid_additive` otherwise. Both use Jacobi plus a coarse correction. Explicit selections override `auto`. For the former defaults, use `multigrid` (symmetric V-cycle) with `SPH_ISPH_PROJECTION=chorin` and leave the warm start unset.
  `multigrid_smoothed` is an experimental cooperative alternative with smoothed restriction and prolongation.
  `multigrid_threelevel` adds an experimental diagonal parent-grid correction; it was slower than `multigrid_persistent` on this case.
  `multigrid_complement` removes the overlap between the Jacobi and coarse corrections. It also supports `SPH_ISPH_BATCH_STEPS=true`.
  `multigrid_folded` is an opt-in 2D experiment: eight wider Chebyshev sweeps replace sixteen ordinary sweeps. It was slower here.
- `reynolds`: `50`, `100` (default), or `150`.
- `dx`: particle spacing in metres (default `0.025`; must divide `10`, `5`, and `1`).
- `SPH_H_OVER_DX`: smoothing length divided by the particle spacing (default `1.5`).
- `SPH_BOUNDARY_MODE`: `NoMDBC` (default for ISPH), `SalihBC` (default for WCSPH), `SimpleMDBC`, `UpdatedMDBC`, or `DBCPlus`.
- `SPH_CP_SALIH_CONSISTENCY`: enable the consistent SalihBC pressure and shear operators (default `1` for SalihBC; set `0` for the previous formulation).
- `SPH_CP_VISC`: conservative viscous stress blend (default `0.0` for the consistent SalihBC formulation, `0.25` with the previous formulation). At Re = 100, `0.5` lowers the peak viscous drag from `1.08` to `0.98`: closer to the official table, but further from the friction on the wall (`1.05`).
- `SPH_CP_VEL_FILTER`: compact (`r < min(h, 1.8 dx)` with compact `r_g = min(H, 2.85 dx)` gradient) 4th-order conservative high-pass velocity filter gain (default `0.10` with consistent SalihBC; `0.0` otherwise) that suppresses particle-scale velocity jitter while preserving linear/quadratic shear, thin separation bubbles, and wake flow.
- `SPH_CP_REG_DAMP`: radial dashpot damping on the short-range pair regularizer (default `0.25` with `NoShifting`).
- `SPH_CP_ITERS` / `SPH_CP_PPE_EVERY`: CP Block-PCG iterations (default `2`) and Helmholtz PPE cadence `M` (default `4`).
- `SPH_C0`: sound-speed override in m/s. Set it to `40` to reproduce the Re = 100 SalihBC formulation comparisons.
- `open_paraview`: opens the combined particle + pressure/viscous drag comparison state (`ForceComparison_ReXXX.py` via `paraview_force_plot.py`) against the official and the wall-resolved finite-difference curves. Set to `false` for headless runs.

## Viscous drag

The viscous drag in the official tables is not the friction on the square. At all
three Reynolds numbers it matches the viscous drag 17–25 mm away from the wall, which
is 1 to 1.5 cells of their `600 × 300` grid. A solver that resolves the wall
therefore seems to overshoot the initial peak by 20–40 %.

[`wall_resolved_reference.jl`](wall_resolved_reference.jl) solves the same problem
with finite differences on a grid fitted to the square, with 5 mm cells at the
faces. It needs no GPU. `wall_resolved/Re050.csv`, `Re100.csv` and `Re150.csv`
hold the pressure drag, the viscous drag on the wall, and the viscous drag on
boxes 17 mm and 25 mm outside the square, up to 7 s.

![Viscous drag at Re = 50, 100 and 150](viscous_drag.png)

| | Re = 50 | Re = 100 | Re = 150 |
|---|---|---|---|
| Peak, official table | 1.230 | 0.788 | 0.601 |
| Peak, wall-resolved, 25 mm from the wall | 1.308 | 0.812 | 0.602 |
| Peak, wall-resolved, on the wall | 1.507 | 1.047 | 0.846 |
| Peak, WCSPH | 1.589 | 1.084 | 0.848 |
| WCSPH RMS error on the wall over 0.2–3 s | 0.088 | 0.075 | 0.063–0.066 |
| The same before both changes below | 0.182 | 0.142 | 0.119 |
| WCSPH RMS error of the pressure drag over 0.8–7 s | 0.107 | 0.094–0.101 | 0.136–0.143 |
| The same before both changes below | 0.184 | 0.176 | 0.161 |

The WCSPH runs use the default settings with `dx = 0.025 m`; the values for
Re = 100 and 150 cover three runs each. Two changes reduced the error:

- **Compact kernel.** The friction error of a flat wall depends only on the
  thickness of the slow layer divided by `h`, and stays within 5 % when the layer
  is at least about `2h` thick. `h = 1.5 dx` therefore resolves a thinner layer
  than `2√2 dx` with the same particles. It also removes the voids around the
  square and costs less than half the time per step. The steps are shorter; a full
  run took 94–139 s on an RTX A1000 Laptop GPU, compared with 138–160 s before.
- **Friction along the wall seen by the fluid.** SalihBC used the averaged normal
  of each wall particle, which points between two faces at a corner. Each fluid
  particle now supplies its own wall direction (`fluid_wall_normals` in
  [SalihBC.jl](../../src/SalihBC.jl)).

Neither change has a constant fitted to this case. Both were fixed at Re = 100
before the first comparison at Re = 50 and 150.

After about 1 s WCSPH still has more friction than the wall-resolved solution,
mostly at the leading corners (at Re = 100 and 5 s: 0.12 instead of 0.05). This
excess shrinks with the particle spacing.

Checks of the wall-resolved solution:

- With 10, 5 and 2.5 mm wall cells, the peak at Re = 100 is 1.067, 1.047 and 1.037.
- The work done by the drag must exceed the kinetic energy of ideal flow at the same
  speed, the smallest possible for an incompressible fluid. The wall-resolved
  solution stays at least 13 % above this limit. The official tables for Re = 100
  and 150 are 3–6 % below it during the first 0.25 s.

To compute a reference again, run this from this directory (10 to 30 minutes for one
Reynolds number):

```powershell
julia -t 4 wall_resolved_reference.jl 100 0.005 7.0
```

### Smoothing length for ISPH

ISPH uses the full velocity difference between fluid and wall, so it needs no wall
direction for the friction. It does need the slow layer to be resolved. With the
previous `h = 2√2 dx` its viscous drag was close to the official table, but not to the
friction on the wall. `h = 1.5 dx` moves both drag components towards the
wall-resolved solution (`dx = 0.025 m`, one run each):

| ISPH, RMS error against the wall-resolved solution | Re = 50 | Re = 100 | Re = 150 |
|---|---|---|---|
| Viscous drag over 0.2–3 s, `h = 2√2 dx` | 0.171 | 0.170 | 0.167 |
| Viscous drag over 0.2–3 s, `h = 1.5 dx` | 0.108 | 0.106 | 0.105 |
| Pressure drag over 0.8–7 s, `h = 2√2 dx` | 0.310 | 0.339 | 0.341 |
| Pressure drag over 0.8–7 s, `h = 1.5 dx` | 0.166 | 0.177 | 0.176 |

![ISPH drag with both smoothing lengths](isph_smoothing_length.png)

The sample-to-sample noise of the pressure drag is 3 to 4 times larger with
`h = 1.5 dx`. The viscous drag moves away from the official table: the RMS difference
over 0.2–7 s rises from 0.012–0.017 to 0.044–0.052. Set `SPH_H_OVER_DX=2.8284271247461903`
for the previous setting. At this spacing WCSPH is still closer to the wall-resolved
solution.

### Mirrored wall for ISPH

`SPH_BOUNDARY_MODE=UpdatedMDBC` mirrors the fluid velocity at the wall. In the
[channel-flow case](../analytical_channel_flow/README.md) this removes most of the ISPH
error. Here the result is mixed (`h = 1.5 dx`, `dx = 0.025 m`, one run each):

![ISPH with the plain and the mirrored wall](isph_mirrored_wall.png)

| Against the wall-resolved solution, plain wall → mirrored wall | Re = 50 | Re = 100 | Re = 150 |
|---|---|---|---|
| Viscous peak (wall-resolved: 1.507, 1.047, 0.846) | 1.355 → 1.637 | 0.851 → 1.096 | 0.633 → 0.863 |
| RMS error of the viscous drag, 0.2–3 s | 0.108 → 0.137 | 0.106 → 0.105 | 0.105 → 0.092 |
| RMS error of the viscous drag, 3–7 s | 0.100 → 0.137 | 0.093 → 0.108 | 0.085 → 0.094 |
| RMS error of the pressure drag, 0.8–7 s | 0.166 → 0.114 | 0.176 → 0.114 | 0.179 → 0.118 |

The start-up peak and the pressure drag improve, but the friction after about 1 s, which
was already too high, rises further. The default therefore stays `NoMDBC`.

### ISPH projection

The balanced projection removes the Chorin projection's numerical viscosity, about `U²Δt/8`
(see the [Taylor-Green README](../spheric_test_22/README.md#i-sph-accuracy)). Here, with
`Δt ≈ 1.7e-3 s`, that is about 2 % of `ν = 0.01 m²/s`, so it barely matters.
Drag NRMSE at `Re = 100`, `dx = 0.025 m`, original symmetric V-cycle (total / pressure / viscous):

| Projection | Official reference | Wall-resolved reference | PCG iterations per step | ms per step |
|---|---|---|---:|---:|
| Chorin (two runs) | 1.83–1.86 / 1.97–2.00 / 5.8 % | 2.48–2.52 / 2.76–2.79 / 9.2 % | 8.7 | 10.9 |
| balanced | 1.75 / 1.81 / 4.5 % | 2.49 / 2.85 / 10.2 % | 9.2 | 11.7 |

Against the official table the total drops by about 0.1 points. Against the wall-resolved reference it
does not change, and the viscous drag is slightly worse. The error here comes from the wall
treatment and the smeared boundary layer (see above), not from the time integration. The balanced
run needs `pressure_warm_start = :extrapolate`: with the default `:value` warm start, each solve
starts the increment from zero instead of about `pⁿ/2`, which takes 22.7 PCG iterations per step
and 17.4 ms per step.

### Why the official table differs

The official solver is described in
[Colicchio, Greco and Faltinsen (2006)](http://iwwwfb.org/Abstracts/iwwwfb21/iwwwfb21_06.pdf).
It uses a fixed Cartesian grid and blends the fluid and body velocities across a thin
layer around the surface, which the paper calls a "relaxed no-slip condition".
[`smeared_wall_solver.jl`](smeared_wall_solver.jl) follows that description on the
official grid spacing (60 cells per side, blending over ±0.75 cells):

![Official table, wall-resolved solution and smeared-wall solver](smeared_wall.png)

| RMS difference from the official viscous drag, 0.2–2 s | Re = 50 | Re = 100 | Re = 150 |
|---|---|---|---|
| Wall-resolved, on the wall | 0.192 | 0.175 | 0.164 |
| Smeared wall, read on the wall | 0.129 | 0.117 | 0.108 |
| Smeared wall, read one cell away | 0.031 | 0.017 | 0.013 |

The smeared wall lowers the peak, and reading the friction one cell away explains the
higher values after 1 s. At Re = 100, the peak read on the smeared wall rises with
27, 40, 60 and 100 cells per side (0.44, 0.72, 0.80, 0.89), towards the wall-resolved
1.05.

The paper does not include the moving square and does not say where the drag is
evaluated, so the one-cell distance is inferred from the match. At Re = 100, the
one-cell RMS difference is 0.030 with half the time step and 0.055 with a layer twice
as thick.

## Speed and accuracy

Short balanced-projection comparison on an RTX A1000 Laptop GPU (Float32,
Re = 100, dx = 0.025 m, h/dx = 1.5, 86,100 particles, `rtol = 1e-3`).
One run per revision, `SPH_DURATION=3`, `SPH_ISPH_PROJECTION=balanced`,
`SPH_OPEN_PARAVIEW=false`. Times are differences between logged output
frames 25 and 150 (about 0.5 to 3 s), including output overhead but excluding
startup. Total drag RMSE uses pressure plus viscous drag at frames 26–150,
with the [wall-resolved reference](wall_resolved/Re100.csv) interpolated
linearly to actual frame times.

| Revision / preconditioner | Steps | ms/step | PCG iterations/step | Total drag RMSE |
| --- | ---: | ---: | ---: | ---: |
| `a7b6e9e9` / multigrid | 1435 | 5.843 | 8.94 | 0.23403 |
| `23b92c7a` / skip unused final correction | 1434 | 5.046 | 9.11 | 0.23456 |
| `e9744b2b` / row masks | 1434 | 4.911 | 8.98 | 0.23132 |
| Row masks + `SPH_ISPH_PRECONDITIONER=multigrid_additive` | 1434 | 3.901 | 13.97 | 0.23281 |
| Additive, after sharing the mask code with 3D | 1434 | 4.411 | 14.00 | 0.23157 |
| `SPH_ISPH_PRECONDITIONER=multigrid_persistent` | 1434 | 3.482 | 14.13 | 0.23273 |
| Persistent + `SPH_ISPH_WARM_START=recycle` | 1433 | 4.800 | 19.43 | 0.23588 |
| New case defaults (`auto`, balanced, extrapolate) | 1434 | 3.538 | 14.06 | 0.23242 |
| `SPH_ISPH_PRECONDITIONER=multigrid_smoothed` | 1433 | 4.301 | 11.05 | 0.23431 |
| Persistent, split dot product (first 3 s of eight-second run) | 1434 | 3.400 | 13.91 | 0.23148 |
| Persistent, thread-local coarse sweeps | 1434 | 3.242 | 14.05 | 0.23499 |
| Persistent, paired 2D masked gathers | 1434 | 3.112 | 14.23 | 0.23098 |
| Persistent, paired coarse restriction (CUDA events) | 1434 | 3.020 | 14.15 | 0.23316 |
| Persistent, masks and initial product built with RHS | 1435 | 2.954 | 14.11 | 0.23400 |
| Persistent, shared pressure and residual (first 3 s of eight-second run, CUDA events) | 1434 | 2.773 | 14.11 | 0.23451 |

CUDA events around the pressure phase measured 2.159 ms/step (71.5% of
elapsed time) in the paired coarse restriction run, down from 2.524 ms
(74.2%) in a separate profile at `a7e0627d`. Replaying 48 saved pressure
systems (three 16-step intervals) before and after RHS fusion gave a
median paired 1.048x solve speedup at 15.54 iterations in both versions.
The same inputs gave a further 1.121x paired speedup with shared staging,
again at 15.54 iterations. The maximum independently recomputed relative
residual of the staged replay was 0.000999.

Smoothing reduced iterations by 21% but took 22% more time per step than
`auto` on this GPU. Each iteration adds two fine-grid neighbour passes.

Keep `extrapolate` as the default for this case. Minimizing the initial Euclidean
residual along history vectors did not reduce the subsequent preconditioned
iterations. On 48 recorded steps with retained half-pressure, `balanced_extrapolate`
reduced the mean from 16.23 to 14.15 iterations. That comparison resets the
history to the same inputs before each solve. In a continuous three-second
batched run the warmed mean was 14.14 versus 14.16 with `extrapolate`
(2.485 vs 2.545 ms/step; drag RMSE 0.23332 vs 0.23375). These are single
trajectory measurements, not a repeatable speedup estimate.

On the same 48 recorded systems, adding `multigrid_complement` to
`balanced_extrapolate` reduced the mean further to 13.81 iterations.
Median pressure times over eight alternating rounds were 1.920, 1.741
and 1.706 ms respectively (ordinary, balanced start, both). All three
stayed below 0.001 independently recomputed relative residual. The paired
0.217 ms saving for both changes is **not** an end-to-end step saving.

In a second eight-round replay on those inputs, the paired saving was
0.220 ms. With the balanced guess, folded and ordinary Chebyshev both
averaged 14.15 iterations, but median pressure time was 1.999 vs 1.796 ms.
The 25-point stencil adds 248,400 bytes at 2,484 coarse rows. Increasing
the folded kernel's register budget reduced compiler-reported local memory
from 336 to 32 bytes per thread on this GPU, but did not make folding faster
than the ordinary 9-point stencil.

Continuous adaptive batches, frames 25–150, one run each:

| Pressure guess | Preconditioner | Elapsed (s) | ms/step | PCG iterations/step | Total drag RMSE |
| --- | --- | ---: | ---: | ---: | ---: |
| `extrapolate` | `multigrid_persistent` | 3.615 | 2.523 | 14.09 | 0.23220 |
| `balanced_extrapolate` | `multigrid_persistent` | 3.564 | 2.485 | 14.14 | 0.23332 |
| `balanced_extrapolate` | `multigrid_complement` | 3.542 | 2.472 | 14.02 | 0.23420 |
| `balanced_extrapolate` | `multigrid_folded` | 3.923 | 2.738 | 14.15 | 0.23421 |

The first and third rows use the short window of the eight-second runs below.
The timing differences between the first three rows are small. Leave `auto`
unchanged rather than treating any one run as a universal ranking.

The additive algorithm reduces fine-grid
work per iteration but may need more iterations than the V-cycle to converge.
These single measurements are not a repeatability study or full-duration
validation. The second additive run was slower than the first; it does
not exercise the [3D mask path](../../benchmark/ISPH/README.md#3d-neighbour-mask-comparison).
Persistent PCG reduced pressure-state readbacks from 2,202 to 1,634 over the
full 1,634 steps, with 369 cell-list rebuilds in both runs.

### Eight-second resident PCG check

Same hardware and balanced setup as above, `SPH_DURATION=8`. The archived
`Re100_dx0.025_isph` run (revision unknown), the split-dot resident solver,
and the later resident solver with shared staging each produced 401 frames.
Times include output. The last column compares staged with archived.

| Simulated seconds (approx.) | Frames | Archived ms/step | Split dot ms/step | Staged ms/step | Staged PPE ms/step | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0.5–3 | 25–150 | 6.119 | 3.400 | 2.773 | 1.890 | 2.21× |
| 3–5.5 | 150–275 | 5.639 | 3.223 | 2.680 | 1.789 | 2.10× |
| 5.5–8 | 275–400 | 6.696 | 3.762 | 3.073 | 2.126 | 2.18× |
| 0.5–8 | 25–400 | 6.146 | 3.460 | 2.842 | 1.934 | 2.16× |

The staged run took 12.838 s for 4,518 warmed steps, with 68.1% in the
pressure phase (CUDA events). Maximum logged warm residual was 0.001.
Total drag RMSE over the 324 comparable frames through 7 s was 0.165386
vs 0.164395 archived. Including startup, frames 0–400 took 47.059 s.
These are single runs; the gains apply to warmed stepping, not cold startup.

On this GPU the staged launch used 80 blocks of 128 threads and 13,824
dynamic shared bytes per block. The live ISPH arrays sampled after 221
steps occupied 7,964,520 bytes, including PPE, multigrid, masks, pressure
history tags, reductions, projection and shifting. Omitting three redundant
Float32 vectors saved 1,033,200 bytes (11.5% of these buffers). This excludes
particle storage, cell lists, output, graph executables and allocator reserves.

For the earlier split-dot comparison:
Frames 25–400 took 27.779 s (4,520 steps) versus 15.627 s (4,517 steps).
The resident run reported at most 0.0009999 relative PCG residual in that
window. Across the complete run, pressure readbacks fell from 5,963 to
4,717, while iterations per step rose from 9.24 to 14.47. The speedup
covers the entire optimization series, not just the dot product.

Including startup, frames 0–400 took **45.684 s archived vs 48.207 s resident**.
The first output interval alone took 14.828 vs 30.181 s. The resident run
used `--compiled-modules=existing`; compilation and cache state were not
matched. These are single runs, not a controlled cold-start comparison.

Total drag RMSE over the 324 frames after frame 25 within the wall-resolved
reference (through 7 s) was 0.164395 archived vs 0.164661 resident. For
7–8 s there is no wall reference: the RMS difference from the archived
total drag interpolated to 50 resident frame times was 0.157695, not a
measure of error against independent data.

### Eight-second adaptive batch comparison

Same ISPH case, `SPH_ISPH_BATCH_STEPS=true` and adaptive timesteps. The new
run sets `SPH_ISPH_WARM_START=balanced_extrapolate` and
`SPH_ISPH_PRECONDITIONER=multigrid_complement`. Timings include output
between frames 25 and 400; total drag RMSE uses the 324 frames after
frame 25 within the wall-resolved reference through 7 s.

| Configuration | Steps | Elapsed (s) | ms/step | PCG iterations/step | Total drag RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Persistent, extrapolate | 4,517 | 11.835 | 2.620 | 14.12 | 0.16635 |
| Complement, balanced extrapolate | 4,516 | 11.476 | 2.541 | 13.90 | 0.16581 |
| WCSPH, conservative pressure | 40,852 | 82.677 | 2.024 | — | 0.14067 |

One continuous run per configuration, not paired repeats. The two ISPH
runs each rebuilt the cell list 1,140 times, with a maximum logged warm
residual of 0.001 or less. The combined change saved 0.079 ms/step here;
most of the elapsed difference came after 5.5 s. The WCSPH comparison
matches spacing, kernel length and output cadence but uses SalihBC and
no shifting rather than NoMDBC with shifting. It compares working setups,
not just pressure algorithms.

### Historical timings

The older timings below use a different setup and timing scope.

On an NVIDIA RTX A1000 Laptop GPU (`sm_86`, `Float32`), a warmed full-duration
`Re = 100`, `dx = 0.025 m` run took **32.82 s** end-to-end with the then-default
ISPH + multigrid path with `GPURebuildSkin = 0.04` and coarse Galerkin `A_c`
reuse (**1,468** cell-list rebuilds over **4,611** steps, down from **35.86 s**
and **4,612** rebuilds without skin, **1.093×** faster), versus **174.79 s**
with `SPH_ISPH=false`. The default ISPH drag history had **1.172%** total NRMSE
(`1.295%` pressure, `1.160%` viscous) against the official reference at the
0.02 s output times. These timings and errors predate the compact kernel
and the wall-resolved reference.

## Force post-processing

[`square_drag.jl`](square_drag.jl) reads the saved particle fields and builds a local
grid covering the square and any mirrored ghost queries. It preserves the order
of neighbors within each cell and evaluates the force terms in Float64.

For SalihBC, the reconstruction uses the same fluid-wall tangent projection as the
force kernel, and the same deviatoric stress when the consistent operators are enabled. The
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
