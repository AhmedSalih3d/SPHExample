# GPU Benchmarks — GPU ISPH (`ISPHTimeStepping`)

Standalone matrix-free GPU ISPH (`ISPHTimeStepping`) launchers for all **9 DualSPHysics
benchmark cases** under [`gpu_version/benchmark/`](..), writing isolated outputs to
`gpu_version/output/benchmark_isph/<case>/`.

## Short solver and pressure benchmarks

```powershell
julia --project=gpu_version gpu_version\benchmark\ISPH\SolverIntervals.jl
julia --project=gpu_version gpu_version\benchmark\ISPH\PressureSolve.jl
julia --project=gpu_version gpu_version\benchmark\ISPH\NeighborReads.jl
```

[SolverIntervals.jl](./SolverIntervals.jl) runs the single-GPU Float32 solver
without file output. Each sample starts fresh, warms up for 16 steps, then
times steps 17–48 with synchronization. Counts cover all 48 steps. In 2D,
`error` is the relative L2 velocity error against the inviscid Taylor–Green
solution evaluated at the final particle positions. In 3D it is the RMS fluid
speed (m/s) after starting a free-surface tank at rest with zero pressure,
**not** a hydrostatic equilibrium validation. `solver_interval` also returns
positions, velocities and pressures sorted by ID for revision comparisons.
[PressureSolve.jl](./PressureSolve.jl) isolates pressure solves with fixed
versus alternating buffers, not whole simulation steps.

[NeighborReads.jl](./NeighborReads.jl) compares direct gathers with staging
128 adjacent particles' positions and search directions in shared memory.
Both variants use the same masked fine-grid operator and pair order; neighbors
outside the block still use direct reads. `relative_max` is the maximum absolute
output difference divided by the maximum absolute reference value. The script
times eight alternating pairs of 100 applications to fixed Float32 inputs after
warmup. `paired_speedup` below one means staging was slower. These are operator
timings, not whole-solver speedups.

### Resident coarse-grid sweep overlap

Run `julia --project=gpu_version gpu_version\benchmark\ISPH\CoarseSweepPairs.jl`.
[CoarseSweepPairs.jl](./CoarseSweepPairs.jl) compares the production
resident Chebyshev recurrence with two Float32, nonperiodic 2D prototypes:

- **First pair:** Recompute each neighbor's first-sweep value from the
  restricted residual and inverse diagonal. This removes one grid barrier
  without allocating another buffer, when each resident thread owns at most
  one coarse row.
- **Tiled pairs:** After the initial sweep, fuse consecutive updates in
  16×8 tiles with a one-cell halo. Each block recomputes the halo for the
  first update and reads it from shared memory for the second. The extra
  work and a second momentum buffer reduce grid barriers from 16 to 9
  for a 16-sweep solve.

Both variants matched the production coarse correction (`rtol = 1e-6`)
for 1, 2, 3, 9 and 16 sweeps, including partial tiles and more rows than
resident threads. On an RTX A1000 Laptop GPU, 12 alternating warmed
samples of 100 solves (16 sweeps each, 24 blocks of 128 threads) gave
the following medians. Speedups are medians of paired ratios; the GPU
was shared, so small timing differences are not conclusive.

| Coarse rows | Baseline (µs) | First pair (µs) | Tiled pairs (µs) | Tiled speedup |
|---:|---:|---:|---:|---:|
| 1 | 41.83 | 54.30 | 51.09 | 0.85× |
| 480 | 26.49 | 25.81 | 28.37 | 0.93× |
| 1,881 | 24.85 | 25.81 | 28.41 | 0.87× |
| 2,880 | 22.27 | 25.19 | 25.71 | 0.87× |
| 3,185 | 31.06 | 30.25 (fallback) | 44.14 | 0.70× |

Repeating the experiment gave the same slowdown direction for every
tiled case. A separate eight-pair, warmed whole-solver A/B with only the
first-pair prototype integrated temporarily gave 1.05×, 0.92× and 1.00×
on 64², 144² and 288² fluid lattices in a closed 2D box, respectively.
Each pair ran 48 steps with the same rebuild and readback counts; PCG
iteration totals differed by at most three. Final relative L2 differences
were below `1.1e-7` for position, `1.1e-6` for velocity and `5.2e-5` for
pressure. Neither prototype replaces the production path.

### Equal-duration viscous vortex

`julia --project=gpu_version gpu_version\benchmark\ISPH\SolverIntervals.jl --viscous`
compares the existing explicit and semi-implicit viscosity predictors on a
64² Taylor–Green vortex (`ν = 0.1`, `h = 1.3/64`, symmetric multigrid).
The explicit viscous limit `0.125 h²/ν` is about 0.000516 s. All variants
warm up through 1/128 s and time the next 2/128 s without file output.
The relative L2 velocity error at 3/128 s uses the analytic decay
`exp(-8π²νt)` at the final particle positions. Four alternating warmed
rounds on an RTX A1000 Laptop GPU gave:

| Predictor | Fixed step | Timed steps | Median interval | Paired speedup | Velocity error |
|---|---:|---:|---:|---:|---:|
| Explicit | 1/2048 s | 32 | 61.93 ms | 1.00× | 0.941% |
| Semi-implicit | 1/1024 s | 16 | 39.03 ms | 1.59× | 1.033% |
| Semi-implicit | 1/512 s | 8 | 22.07 ms | 2.77× | 1.399% |

These are fixed-step accuracy/cost comparisons, not a recommendation to
override adaptive limits. In particular, MovingSquare at Re = 100 has a
viscous limit of about 0.0176 s, well above its typical 0.0017 s step.
Removing that limit alone would not give it these speedups.

### Experimental pressure operators

Run `julia --project=gpu_version gpu_version\benchmark\ISPH\PressureAlternatives.jl`.
[PressureAlternatives.jl](./PressureAlternatives.jl) takes closed fluid-only
2D and 3D snapshots from the solver's SELL rows. It compares two and three
additive Galerkin levels with piecewise constant or damped-Jacobi-smoothed
transfers, using transpose restriction and ten coarse sweeps. The local
update check changes an edge and aggregate membership, compares the GPU
correction with a full rebuild and reverses the change. It differences
host sparse matrices to find affected rows and rebuilds above 25% change
or a dimension change. This checks the update algebra, not efficient change
detection in a moving simulation.

Printed times are one warmed GPU solve including host PCG control and
Float32 matrix-free residual verification, **excluding** snapshot extraction,
CPU sparse hierarchy construction and upload. These are research alternatives,
not timestep modes or timings comparable to the production CUDA graphs.

The pair comparison uses the same two-level smoothed preconditioner for
three GPU operators: full directed rows, signed Int16 relative indices
and normalized Float16 weights with Float32 accumulation, or one Float32
flux per undirected edge scattered to both endpoints. Compact storage falls
back to full rows for the entire snapshot on offset or weight overflow or
weight underflow. A deliberate 70,000-slot offset test emits one warning.
The solver checks `norm(b-Ap)/norm(b)` with the original Float32 operator,
restarts in Float32 above `1e-3`, and rejects an inaccurate correction.
A deliberately biased operator exercises this restart. `bytes` counts only
device row pointers, indices and weights, not total GPU memory. `us/apply`
averages 100 applications, including clearing the scatter destination.

### Selective GPU coarse assembly

Run [LocalCoarse.jl](./LocalCoarse.jl) with the full eight-second Test 06
`Re=100`, `dx=0.025`, `h/dx=1.5` single-file output:

```powershell
julia --project=gpu_version gpu_version\benchmark\ISPH\LocalCoarse.jl "path\to\MovingSquare.vtkhdf"
```

This experiment targets closed, nonperiodic 2D fluid with fixed grid,
population, gauge, kernel and boundary classification. It compares sorted
fluid positions and counts per fine cell on the GPU, marks the surrounding
3×3 coarse rows, and reassembles only those rows. Emptying a cell marks
its old neighbors too. Reordering within a cell can cause extra work but
cannot hide a changed position. A changed grid or population requires a
full rebuild. The default solver continues to rebuild the whole matrix.

On an RTX A1000 Laptop GPU, ten alternating warmed CUDA graph samples
(20 transitions each) gave these median assembly times. Both paths start
after sorting and coarse ID assignment. Local times include detection,
mask expansion and saving the next snapshot. Diagonal, inverse diagonal
and all off-diagonal slots were checked against fresh assembly in both
directions (`rtol=1e-5`).

| Input | Rows rebuilt | Full (µs) | Local (µs) |
|---|---:|---:|---:|
| Stationary control | 0% | 117.66 | 33.84 |
| Local displacement control | 1.16% | 101.75 | 54.14 |
| Frames 25–26 | 98.01% | 102.13 | 124.52 |
| Frames 150–151 | 99.63% | 117.84 | 139.64 |
| Frames 275–276 | 99.50% | 123.08 | 143.60 |
| Frames 399–400 | 99.63% | 124.43 | 145.06 |

Output frames span multiple solver steps. A separate instrumented run
captured adjacent rebuilds near 0.5, 3, 5.5 and 7.95 s: even there
97.71–99.52% of rows were dirty. The localized control is an assembly
speedup, not a whole-simulation gain.

On an RTX A1000 Laptop GPU (Julia 1.12.7), four warmed, alternating rounds
comparing `c6fbedac` with `74a1db6f` gave the following median milliseconds
per step. Speedup is the median of paired ratios. Both revisions used the
same timestep, precision, tolerance policy and number of rebuilds/readbacks.

| Case | Original ms | Updated ms | Speedup | Final error, both revisions |
|---|---:|---:|---:|---:|
| 144² vortex, multigrid | 7.09 | 3.40 | 2.08× | 0.8410% |
| 96² vortex, multigrid | 4.22 | 2.48 | 1.70× | 0.8399% |
| 64² vortex, Jacobi | 1.60 | 1.22 | 1.32× | 0.8376% |
| 20³ fluid tank, multigrid | 4.59 | 3.97 | 1.16× | 0.13942 m/s |

These short intervals include graph captures and are sensitive to how often
buffers swap and solve lengths change. They do not predict long-run speedups
or stability. In the last pair of runs, the largest relative L2 differences
between revisions were 1.9e-7 in position, 1.4e-6 in velocity and 1.1e-5 in
pressure (rounded up). The optional pair cache was inactive on this GPU.

### 3D neighbour-mask comparison

On the same GPU, four warmed alternating pairs of the 40³ free-surface tank
with `x_reach = 4` compared direct traversal with 64-bit row masks in the same
solver, toggling only the automatic mask eligibility check. Median time for
steps 17–48 fell from 13.50 to 9.62 ms/step (1.40×). Both paths took 558 PCG
iterations, one rebuild and 49 readbacks across all 48 steps. Maximum relative
L2 differences were below 9.2e-7 for velocity and 6.5e-6 for pressure. Final
fluid RMS speed was 0.13725 m/s in both cases. The masks added 4,608,000
live device bytes for 64,000 fluid particles, not counting allocator reserves.
This measures a short 3D startup interval, not long-run equilibrium.

## Interactive & CLI list-group selector (up to 5 cases at a time)

```powershell
# Interactive group & multi-select menu
julia --project=gpu_version gpu_version/benchmark/ISPH/RunISPH.jl

# List all 9 DualSPHysics benchmark cases
julia --project=gpu_version gpu_version/benchmark/ISPH/RunISPH.jl --list

# Run up to 5 cases in one warmed CUDA session
julia --project=gpu_version gpu_version/benchmark/ISPH/RunISPH.jl --select Dambreak2D,Sloshing,WaveGeneration --no-visualize
```

## Core GPU throughput benchmark (`benchmark_gpu.jl`)

Benchmark all shared CPU/GPU cases (`StillWedge`, `DamBreak2D`, `MovingSquare2D`,
`DamBreak3D`, `Duckling3D`) with `ISPHTimeStepping`:

```powershell
julia --project=gpu_version gpu_version/benchmark/benchmark_gpu.jl --float32 --isph
```

Environment overrides: `SPH_ISPH_DURATION`, `SPH_ISPH_SAVE_DIR`,
`SPH_ISPH_VISUALIZE=true`, `SPH_LIVE_VIEWER=true`.

## Case catalog (9 DualSPHysics benchmarks)

| # | Script | Dim | Benchmark |
| ---: | --- | :---: | --- |
| 1 | [Dambreak2D.jl](./Dambreak2D.jl) | 2D | DualSPHysics `00_GettingStarted` 2D dam break (free-surface ISPH) |
| 2 | [Dambreak3D.jl](./Dambreak3D.jl) | 3D | DualSPHysics `02_Dambreak` 3D dam break & P1 sensor (free-surface ISPH) |
| 3 | [Sloshing.jl](./Sloshing.jl) | 3D | DualSPHysics `01_Sloshing` 3D rolling tank impact (free-surface ISPH) |
| 4 | [WaveGeneration.jl](./WaveGeneration.jl) | 2D | DualSPHysics `03_WaveGeneration` Stokes II regular waves (free-surface ISPH) |
| 5 | [WaveRunup.jl](./WaveRunup.jl) | 3D | DualSPHysics `04_WaveRunup` 3D wave run-up (free-surface ISPH) |
| 6 | [DriftingBox.jl](./DriftingBox.jl) | 2D | DualSPHysics `05_DriftingBox` floating box in waves (free-surface ISPH) |
| 7 | [MooredBox.jl](./MooredBox.jl) | 3D | DualSPHysics `06_MooredBox` 3D moored box in waves (free-surface ISPH) |
| 8 | [HeaveDecay.jl](./HeaveDecay.jl) | 3D | DualSPHysics `07_HeaveDecay` 3D buoy free heave decay (free-surface ISPH) |
| 9 | [DambreakDebris.jl](./DambreakDebris.jl) | 3D | DualSPHysics `08_DambreakDebris` 3D dam break with 3 debris boxes (free-surface ISPH) |
