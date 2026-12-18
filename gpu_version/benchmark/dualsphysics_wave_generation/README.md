# Regular waves in ParaView

From the repository root on Windows, run the [DualSPHysics wave generation benchmark](https://dualsphysics.github.io/docs/benchmarks/wave_generation/#theoretical-elevation) with Julia, an NVIDIA GPU, DualSPHysics 6.0 and ParaView 6.1. Put `pvpython` and `paraview` on PATH. The visualization uses the NumPy, h5py and VTK modules available to pvpython.

```powershell
julia --project=gpu_version gpu_version/benchmark/dualsphysics_wave_generation/WaveGeneration.jl
```

The driver runs the original DualSPHysics case on GPU 0, exports its fluid, boundaries and gauge, runs SPHExampleGPU and opens ParaView two wave periods before the end. Use the same default CUDA device for Julia. The full case needs roughly 22 GB of disk space. Generated files stay local.

| Case | Periods | Duration | Spacing | Fluid / fixed / moving | Frames | Generated folders |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| Default | 25 | 190 s | 40/133 m | 142,576 / 7,692 / 815 | 1,001 | `full/reference/`, `full/output/` |
| `--quick` | 8 | 60.8 s | 40/67 m | 36,180 / 3,900 / 415 | 321 | `reference/`, `output/` |

The default copies the installed XML unchanged. The quick case changes the requested spacing from H/10 to H/5 and reduces the period count. Both use 40 m depth, 3 m wave height, 7.6 s period, 0.19 s output, CFL 0.2 and a two-period piston ramp. Julia interpolates the exported piston displacements with cubic Hermite segments. The driver checks particle counts, spacing, smoothing length, sound speed and time settings before replacing Julia output.

- Set `$env:DUALSPHYSICS_ROOT` to the folder containing `bin` and `examples` if the installation is outside the standard G:, C: or W: locations.
- Use `--theory-only` to run `SPHExampleGPU` standalone with the exact analytical 2nd-order Madsen/Biesel/Zhao piston trajectory and compare directly against linear-dispersion Stokes II and Fenton (1985) 5th-order nonlinear Stokes theory (closed-tank $Q = 0$ and open-tank $\bar{u} = 0$) without needing DualSPHysics installed.
- Use `--reuse-reference` to keep the selected case's completed reference run. Its timing will be from that earlier run. Use `--no-view` to skip ParaView and the comparison postprocessing.
- Close an open state before rerunning. The driver refreshes the generated files in the selected folders.
- Rebuild only the visualization with `pvpython --disable-registry gpu_version/benchmark/dualsphysics_wave_generation/paraview_wave_generation.py`. Append `--quick` for the short case, `--symmetric-pressure` for the symmetric baseline, or `--theory-only` for standalone theory plots.
- Run the diagnostic checks with `pvpython --disable-registry gpu_version/benchmark/dualsphysics_wave_generation/test_wave_metrics.py`.

## Comparing pressure gradients

By default, `WaveGeneration.jl` runs the corrected-pressure configuration with `FreeSlipMDBCNoPenetration`, interior Ricci Fickian shifting with $2h$ `FreeSurfaceMasks` and difference-form ALE advection (`strength = 0.75`, `ale = :ricci`, `repulsion = 0.0`, excluding particles within $2h$ of free-surface nodes $\operatorname{tr}(B) < 1.7$ in 2D / $2.75$ in 3D), and symmetric `DivergenceCleaning(kappa = 20, courant = 0.2, gradient = :symmetric)`. For well-supported interior particles outside the $2h$ free-surface zone it blends wall-normal pressure toward the symmetric force using the multi-wall normal tensor $M_w = \sum_{j \in \text{wall}} V_j W_{ij}\,(\mathbf{n}_j \otimes \mathbf{n}_j)$ and a smooth ramp over $\lambda_{\min} \in [0.80, 0.90]$, decoupling orthogonal wall normals at corners while keeping tangential pressure purely corrected. Short-range contact protects the half-spacing gap and damps approach along the wall normal. The contact adds no tangential force. Weakly supported and free-surface-zone particles use symmetric pressure. In both Julia variants, the piston ghosts reflect through the physical wall using the full displacement from each boundary particle to its ghost.

To compare against the symmetric-pressure / ALE baseline (`ConsistentShifting`, `FreeSlipMDBC`, no divergence cleaning), keep the default outputs and run the symmetric variant:

```powershell
julia --project=gpu_version gpu_version/benchmark/dualsphysics_wave_generation/WaveGeneration.jl --symmetric-pressure --reuse-reference
```

The symmetric variant writes to `full/output_symmetric/` (or `output_symmetric/` with `--quick`). Pass the same `--symmetric-pressure` flag when rebuilding its visualization with `pvpython` (`--corrected-pressure` is accepted as an alias for the default). Budget another 8 GB for the full case.

With both `output/` and `output_symmetric/` available, the **Pressure comparison** tab and `PressureComparison.png` show the final two periods of gauge elevation and the history of local velocity and pressure fluctuations. Every fifth output frame, a separate affine fit removes the local mean and linear trend in each 2 m square over −140 ≤ x < 0 m and −35 ≤ z < −5 m. The plots show particle RMS residuals in this interior region. They include unresolved wave curvature and exclude the walls and free surface. The CSV summarizes residuals over the same final periods used for the Stokes comparison.

The corrected pressure force does not conserve momentum pairwise. Check force balance separately before using it for load predictions.

## Reading the comparison

Open `WaveGenerationComparison.pvsm` in the selected output folder. The state references local files by absolute path. Its two tabs also have PNG previews, `WaveGenerationComparison.png` and `WaveDiagnostics.png`. The output includes `comparison.csv` with timings, steps, GPU models, byte counts and errors, plus the plotted time series.

**Regular waves** shows both tanks with linked cameras and a common speed scale. Press Play to advance both. The orange line marks the x = 0 m gauge. Both numerical curves use the fluid kernel-sum threshold 0.4 at 0.01 m vertical spacing from −6 m, with the initial level subtracted. Julia interpolates the threshold crossing. DualSPHysics uses MeasureTool.

- The solver RMSE compares the two elevations on the common 0.19 s grid over the entire run. The signed difference is Julia minus DualSPHysics.
- Stokes II RMSE compares each solver to `Elevation_o2` at the theory timestamps every 0.38 s. The last ten periods (114–190 s) exclude startup and wave travel to the gauge. Quick mode uses the last two periods (45.6–60.8 s). Numerical values are linearly interpolated in time without adjusting phase or amplitude.
- For laboratory measurements, place `experiment.csv` beside this README with columns `time,elevation_m` in seconds and metres, strictly increasing time, the same time origin and still-water datum. Rebuild the visualization. The green trace appears only when measurements are supplied.

**Wave diagnostics** shows the signed elevation difference, pressure at x = 0 m and z = −6 m, total fluid kinetic energy per metre of flume width, and RMS speed in the bottom 3 m between x = −140 m and the gauge. Pressure uses normalized, volume-weighted Wendland C2 interpolation of exported fluid pressures. Energy sums ½ m |v|² with particle mass per width ρ₀ dp². Pressure and energy errors pair corresponding output frames. All curves use fluid particles only.

## Shifting strength and Stokes II accuracy

Set `SPH_WAVE_SHIFT_STRENGTH` to a finite nonnegative value to override the
0.75 default for corrected or conservative pressure. Symmetric pressure keeps
its existing shifting mode. This example uses the full corrected-pressure case
and replaces the usual `full/output` results. It requires a completed reference.

```powershell
$env:SPH_WAVE_SHIFT_STRENGTH = "1.75"
julia --project=gpu_version gpu_version/benchmark/dualsphysics_wave_generation/WaveGeneration.jl --reuse-reference
Remove-Item Env:SPH_WAVE_SHIFT_STRENGTH
```

Four full GPU trials and the saved 0.75 baseline used corrected pressure,
151,083 particles, 190 s and the same reference piston. The logged numerical
configurations differed only in shifting strength. Each row represents one run.

| Strength | Stokes II RMSE (m) | Mean error (m) | Mean cycle height (m) | Interior velocity residual (m/s) | Interior pressure residual (kPa) | Floor RMS (m/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 0.11655 | +0.00905 | 2.9915 | 0.01494 | 0.12489 | 0.22294 |
| 0.25 | 0.14169 | −0.09978 | 2.9696 | 0.00275 | 0.01539 | 0.11092 |
| 0.75 | 0.11847 | −0.06566 | 2.9773 | 0.00281 | 0.01285 | 0.10985 |
| 1.25 | 0.10269 | −0.02665 | 2.9795 | 0.00338 | 0.01287 | 0.10945 |
| 1.75 | 0.09992 | −0.01185 | 2.9691 | 0.00391 | 0.01307 | 0.10955 |

RMSE uses all 201 unadjusted theory samples from 114 to 190 s. Mean error
and fundamental phase use the first 200 to avoid counting the endpoint twice.
Cycle height averages ten peak-to-trough ranges at 40 samples per period.
Interior columns report the RMS of `wave_metrics.residual_history` over the
same window, sampled every fifth frame.

At 1.75 the raw RMSE fell 15.7%, primarily through reduced mean error.
The fundamental still led theory by 0.108 s (0.106 s at 0.75), and the
interior velocity residual rose 39%. At 1.25 the raw RMSE fell 13.3%
with a smaller increase in velocity residual. The default stays at 0.75
because the best elevation fit trades off against interior flow smoothness.

## Targeting the Stokes II phase at x = 0

Use `--target-stokes-gauge` when the objective is to generate a particular
wave at the gauge. Leave it off when validating propagation with identical
piston motion in both solvers. The option delays the entire Julia piston
trajectory, including the ramp, before the simulation starts. It keeps the
theory, time origin, sample window and exported elevations unchanged.

For gauge distance L from the piston, angular frequency ω, linear wavenumber
k₂ and nonlinear wavenumber k₅, the desired phase is ωt − k₂L. The delayed
carrier has phase ω(t − Δt) − k₅L. Equating them gives

```text
Δt = (k₂ − k₅)L / ω
```

`GaugeTarget.jl` solves the fixed-period, zero-discharge Fenton dispersion
relation with the same coefficients as `wave_metrics.py`. For the full case,
L = 179.164 m, k₂ = 0.0701825 rad/m and k₅ = 0.0696996 rad/m. This predicts
Δt = 0.104661 s without fitting the simulated elevation. The delay targets
one location. At another distance x from the piston the predicted residual
phase is (k₂ − k₅)(x − L).

Run from the repository root with an existing full reference. Use
`--theory-only` in place of `--reuse-reference` for the analytical piston.
Targeted output goes under `full/target_stokes/` (or `target_stokes/` for
`--quick`). The plots show theory curves only alongside Julia results because
the DualSPHysics piston follows the original schedule.

```powershell
julia --project=gpu_version gpu_version/benchmark/dualsphysics_wave_generation/test_gauge_target.jl
$env:SPH_WAVE_SHIFT_STRENGTH = "1.75"
julia --project=gpu_version gpu_version/benchmark/dualsphysics_wave_generation/WaveGeneration.jl --reuse-reference --target-stokes-gauge
Remove-Item Env:SPH_WAVE_SHIFT_STRENGTH
```

### Full-case check with the recorded piston

Both corrected-pressure runs used strength 1.75, 151,083 particles and 190 s.
The only change to the input motion was the predicted delay. The table uses
the original `Elevation_o2` reference at x = 0 and the same sampling conventions
as the shifting comparison. No time shift was applied to the results.

| Last ten periods | Original piston | Delayed piston |
|---|---:|---:|
| Stokes II RMSE (m) | 0.09992 | 0.03502 |
| Fundamental phase lead (s) | 0.10809 | 0.00310 |
| Mean cycle height (m) | 2.9691 | 2.9712 |
| Second harmonic amplitude (m) | 0.11214 | 0.11175 |
| Floor RMS speed (m/s) | 0.10955 | 0.10962 |

The second harmonic still exceeds the 0.08128 m target. Its contribution to
the remaining mean squared error is 44.2%, computed as twice the squared
magnitude of the normalized error DFT at bin 20 divided by the mean square
of the 200 endpoint-excluded samples.

The improvement is local. Fitting forward and backward fundamental waves to
16 gauges spaced 9 m apart from −135 to 0 m gave wavenumbers of 0.069730
and 0.069732 rad/m, respectively. At −90 m the local Stokes II RMSE increased
from 0.0540 to 0.0669 m (every other frame, 114 ≤ t < 190 s). This mode
controls arrival phase at the target without correcting spatial dispersion.

### Separating second-harmonic components

The full corrected-pressure case has two optional piston trims calibrated
with shifting strength 1.75. Both include the delay above and use the recorded
piston. They change the forcing. Use the original piston for solver validation.

`spatial_wave.jl` samples the last ten periods every other frame, excluding
the repeated endpoint. On 35 gauges from −153 to 0 m at 4.5 m spacing, it
fits forward and backward waves to the complex fundamental. At twice the
frequency it fits waves at ±2k and ±q, with k from the fundamental and q
chosen by least squares over 0.24–0.31 rad/m. On the delayed baseline,
q = 0.26644 rad/m. The forward component at 2k has amplitude 0.0801 m
(Stokes II target 0.0813 m). The shorter component has amplitude 0.0367 m.
This decomposition describes spatial variation and cannot identify its cause.

For the convention η = Re(B exp(i(2ωt − qx))), B is the shorter forward
component at the gauge. Back-propagate it to the piston, undo the command
delay and assume a real elevation-to-displacement gain of two. This gives
the approximate piston increment S + iC = −B exp(i(qL + 2ωΔt))/2.
The estimated S and C are 0.01699 and 0.00696 m. The trials used

```text
δx(t) = ramp(t) [A sin(ωt) + 0.017 sin(2ωt) + 0.007 cos(2ωt)] m
```

`--trim-harmonic` sets A = 0. `--trim-both` adds A = 0.015 m to address
the fundamental amplitude deficit. Both add the derivative of the ramped
increment to the recorded knot velocities before delaying the motion.
The two outputs are isolated from the original case and from each other.

```powershell
$bench = "gpu_version/benchmark/dualsphysics_wave_generation"
$env:SPH_WAVE_SHIFT_STRENGTH = "1.75"
julia --project=gpu_version "$bench/WaveGeneration.jl" --reuse-reference --trim-harmonic
julia --project=gpu_version "$bench/WaveGeneration.jl" --reuse-reference --trim-both
Remove-Item Env:SPH_WAVE_SHIFT_STRENGTH
julia --project=gpu_version "$bench/spatial_wave.jl" "$bench/full/target_stokes/output/WaveGeneration2D.vtkhdf" "$bench/full/harmonic_only/output/WaveGeneration2D.vtkhdf" "$bench/full/harmonic_and_gain/output/WaveGeneration2D.vtkhdf"
```

The 30 check stations are interleaved with the fit stations, from −132.75
to −2.25 m at 4.5 m spacing. Their pooled error uses the local Stokes II
wave at the actual sample times. The last column compares the complex
second-harmonic coefficients, so it includes both amplitude and phase error.

| Piston | x = 0 RMSE (m) | Mean cycle height (m) | Check stations RMSE (m) | Second harmonic RMS error (m) |
|---|---:|---:|---:|---:|
| Delayed | 0.03502 | 2.9712 | 0.05678 | 0.03664 |
| Delayed with harmonic trim | 0.04046 | 2.9580 | 0.06572 | 0.01337 |
| Delayed with both trims | 0.01933 | 3.0196 | 0.04925 | 0.01566 |

Both trims together reduced elevation RMSE at all 30 check stations in
these runs. The largest sampled fluid speed rose from 2.83 to 3.37 m/s.
Across 1,001 frames, 75 particle samples exceeded 2.5 m/s with both trims,
compared with 3 for delay alone. All were within 0.9 m of the moving piston.
No fluid centre crossed the piston face in the saved frames. Keep the
unmodified benchmark for assessing boundary velocities. These results cover
one run per setting at one resolution, period and wave height.

## Timing and memory scope

The Julia gauge reader opens each particle dataset once and passes the frame arrays
to a specialized particle loop. On the same cached 1,001-frame full output,
two warmed comparisons in opposite orders took 29.47 and 30.21 s with the old
reader and 2.91 and 2.95 s with the new reader. Julia allocations per pass
fell from 29.1 to 4.4 GB. These timings cover gauge extraction only. All
timestamps and elevations matched the saved CSVs exactly for the full run
and two 321-frame quick runs.

The panels compare logged Julia `Simulation took` and DualSPHysics `Simulation Runtime`, including solver output and excluding external postprocessing. These are individual runs. Startup costs, adaptive steps, shifting implementations, precision and output formats differ. Both use symplectic stepping, Wendland C2, free-slip mDBC, laminar viscosity and Fourtakas diffusion.

Julia reports final live GPU buffers, counting shared scratch once and including particle, reorder, support, cell-list and auxiliary arrays. It excludes CPU storage, output staging, CUDA pool reservations and context overhead. DualSPHysics reports its GPU allocation maximum, including cell memory. Their accounting scopes differ, so a ratio of these values would not measure overall VRAM savings.

## Full-case result on an RTX 5080

One sequential pair on GPU 0 with Julia 1.12.7, CUDA.jl 6.4.2 and DualSPHysics 6.0 produced the following results. This is a single-run comparison with 1,001 frames per solver.

| Metric | SPHExampleGPU | DualSPHysics |
| --- | ---: | ---: |
| Logged runtime | 301.75 s | 1,835.86 s |
| Adaptive steps | 680,101 | 683,401 |
| GPU buffers | 16.56 MiB final live | 40.87 MiB maximum allocated |
| Elevation RMSE against Stokes II, 114–190 s | 0.248 m | 0.118 m |

Julia used 1,534.11 s less time. Across all 190 s, the two solvers differed by 0.1185 m RMS in elevation, 0.917 kPa RMS in probe pressure and 0.0647 MJ/m RMS in kinetic energy per unit width. The largest absolute elevation difference reached 0.334 m. The smaller Julia crests and increasing difference late in the run warrant further investigation before treating the solutions as equivalent.

### Earlier corrected-pressure trial on the same full case

The earlier implementation used a symmetric wall fallback without normal contact. It completed all 1,001 frames. All fluid positions, velocities and densities were finite. No saved frame showed fluid crossing the piston, bottom or right wall.

| Metric | Symmetric | Corrected |
| --- | ---: | ---: |
| Interior velocity residual at 3.8 s (m/s) | 0.11191 | 0.00063 |
| Interior velocity RMS residual, final ten periods (m/s) | 0.06033 | 0.05528 |
| Interior pressure RMS residual, final ten periods (kPa) | 0.682 | 0.237 |
| Elevation RMSE against Stokes II, final ten periods (m) | 0.248 | 0.268 |
| Elevation RMSE against DualSPHysics, full run (m) | 0.1185 | 0.1380 |
| Pressure probe RMSE against DualSPHysics (kPa) | 0.917 | 1.921 |
| Kinetic energy RMSE against DualSPHysics (MJ/m) | 0.0647 | 0.2488 |
| Largest fluid speed in saved frames (m/s) | 2.28 | 4.23 |
| Logged runtime (s) | 301.75 | 317.60 |
| Steps / cell-list rebuilds | 680,101 / 885 | 685,421 / 1,356 |

The corrected interior pressure is smoother, but velocity fluctuations grow near the floor and the wave crests overshoot. Keep the symmetric setting for reference calculations. The two full timings include different startup costs and adaptive trajectories. In four warmed alternating pairs of the first 3.8 s on a second RTX 5080, both modes took about 5.2 s. The symmetric and corrected runs took 13,605 and 13,606 steps, seven and nine rebuilds, and 443 and 444 state readbacks respectively. Each mode reproduced its own final positions, velocities and densities across all four repeats. These timings do not establish an isolated kernel speed difference.

### Free-slip boundary result

The updated corrected-pressure run completed 1,001 frames at full resolution without a recorded wall crossing. The smallest centre-to-wall gap in saved frames was 0.117 m at the piston. In the floor strip at 25.08 s, RMS speed decreased from 0.583 m/s in the earlier corrected run to 0.093 m/s. DualSPHysics measured 0.088 m/s. Over the final ten periods, floor RMS speeds were 0.117 m/s and 0.109 m/s respectively.

The elevation RMSE against Stokes II decreased from 0.268 m to 0.207 m. The pressure-probe RMSE against DualSPHysics decreased from 1.921 kPa to 0.841 kPa. Localized velocity spikes persist near the piston and surface at some times. The maximum saved particle speed was 16.2 m/s.

### Current default full-case result (`--theory-only`, 25 periods, RTX A1000 Laptop GPU)

Running the full benchmark (`151,083` particles, `dp = 0.300752 m`, `190 s`, `1,001` frames, `685,186` steps) standalone with corrector-only non-ALE shifting (`strength = 0.75`, `ale = false`), $2h$ `FreeSurfaceMasks`, multi-wall normal tensor $M_w$, `FreeSlipMDBCNoPenetration`, symmetric `DivergenceCleaning(kappa = 20, courant = 0.2, gradient = :symmetric)`, and uniform Tait $\gamma=7$ cloned-pressure boundaries produced over the final 10 periods (`114–190 s`):

| Metric | SPHExampleGPU (default) | Reference |
| --- | ---: | ---: |
| Logged runtime (RTX A1000 Laptop GPU) | 1,447.80 s | — |
| Adaptive steps / final live GPU buffers | 685,186 / 18.77 MiB | — |
| Elevation RMSE vs Stokes II (linear $k$, `114–190 s`) | 0.110 m | 0.118 m (DualSPHysics 6.0) |
| Phase shift vs Stokes II (linear $k$) | −0.100 s | −0.105 s (exact closed-tank Fenton 5th) |
| Elevation RMSE vs Fenton 5th-order ($Q = 0$, `114–190 s`) | 0.066 m raw / 0.036 m zero-mean | — |
| Phase shift vs Fenton 5th-order ($Q = 0$) | +0.0045 s | 0.000 s |
| Wave height $H$ at $x = 0\text{ m}$ | 3.031 m | 3.000 m |
| Floor-layer RMS speed (`bottom 3 m`) | 0.1089 m/s | 0.109 m/s (DualSPHysics 6.0) |
| Interior velocity / pressure residual | 0.00357 m/s / 0.0133 kPa | — |

The remaining `−0.100 s` lead against linear-dispersion Stokes II matches Fenton (1985) 5th-order closed-tank ($Q = 0$) nonlinear dispersion (`−0.105 s`) to `4.5 ms` (`0.06%` of a wave period). Reducing non-ALE shifting `strength` from `2.0` to `0.75` and applying it only on the corrector cut 190-second geometric volume drift by `2.2×` (`+0.130 m → +0.059 m`), reduced raw Stokes II RMSE from `0.144 m` to `0.110 m`, and reduced interior velocity fluctuations by `43%` (`0.00622 → 0.00357 m/s`).

### Current default result (`--quick` on an RTX A1000 Laptop GPU)

With the multi-wall normal tensor $M_w$, non-ALE interior Fickian shifting (`ale = false`) with $2h$ `FreeSurfaceMasks`, symmetric `DivergenceCleaning(kappa = 20, courant = 0.2, gradient = :symmetric)`, and uniform Tait $\gamma=7$ cloned-pressure boundaries enabled by default, the `--quick` case (`40,495` particles, `dp = 0.597 m`, `60.8 s`, `321` frames) produced:

| Metric | SPHExampleGPU (default) | DualSPHysics 6.0 |
| --- | ---: | ---: |
| Logged runtime | 111–130 s | 356.55 s |
| Adaptive steps | 109,782 | 109,821 |
| GPU buffers | 5.18 MiB final live | 10.98 MiB maximum allocated |
| Elevation RMSE against Stokes II, 45.6–60.8 s | 0.152 m | 0.126 m |
| Elevation RMSE against DualSPHysics, full run | 0.065 m | — |
| Pressure probe RMSE against DualSPHysics | 0.392 kPa | — |
| Floor-layer RMS speed, bottom 3 m | 0.1085 m/s | 0.1254 m/s |
| Interior velocity / pressure residual | 0.00382 m/s / 0.0424 kPa | 0.00387 m/s / 0.0405 kPa |
| Largest fluid speed in saved frames | 1.675 m/s | — |
