# SPHERIC Test 05 — 2D dam break over a wet bed

A water column of `0.38 m × 0.15 m` is released by a gate that is lifted at `1.5 m/s`, into a flume that holds
still water `18 mm` or `38 mm` deep. Janosi et al. (*Experiments in Fluids* 37, 2004) photographed the wave;
[SPHERIC Test 05](https://www.spheric-sph.org/tests/test-05) (Crespo et al., *J. Waterway, Port, Coastal, and
Ocean Eng.* 134, 2008) provides the digitised outlines. This case compares this solver and DualSPHysics 6.0 with
those outlines, with identical particles, settings and measurement.

## Result

Error of the water surface against the photographs (RMSE over all photographs, see [Measurement](#measurement)),
and the solving time on an RTX A1000 Laptop GPU:

| Bed 18 mm | RMSE, dx = 2 mm | RMSE, dx = 1 mm | Time, 28,373 particles | Time, 100,312 particles |
|---|---|---|---|---|
| This solver, DBC | 7.7 mm | 9.2 mm | 5.9 s | 30.9 s |
| DualSPHysics, DBC | 7.8 mm | 9.1 mm | 25.6 s | 124.3 s |
| This solver, WCSPH | 10.3 mm | 9.5 mm | 10.9 s | 60.1 s |

| Bed 38 mm | RMSE, dx = 2 mm | RMSE, dx = 1 mm | Time, 36,443 particles | Time, 132,592 particles |
|---|---|---|---|---|
| This solver, DBC | 7.9 mm | 8.5 mm | 7.6 s | 43.7 s |
| DualSPHysics, DBC | 7.9 mm | 8.8 mm | 31.0 s | 141.7 s |
| This solver, WCSPH | 9.1 mm | 8.7 mm | 14.3 s | 86.2 s |

- **Same formulation (DBC):** the two codes give the same surface. Their errors differ by at most 0.3 mm, far
  less than the error itself. This solver is 4.3, 4.0, 4.1 and 3.2 times faster, with the same number of steps
  within 0.6 %.
- **WCSPH** (`SalihBC` + `ConservativePressure`) is not more accurate here. It is 1.2 to 2.6 mm worse at 2 mm and
  equal within 0.4 mm at 1 mm, and takes about twice as long as DBC. It is 2.4 to 1.6 times faster than
  DualSPHysics DBC. Its gate lifts a thread of water (see [Limitations](#limitations)).
- **No convergence is shown.** With DBC the error grows from 2 mm to 1 mm spacing in both codes. The error is a
  few millimetres above the uncertainty of the outlines themselves, and it is dominated by the position of the
  wave front, which depends on the gate motion.
- **1 mm is the fair resolution** on this GPU: 18 particles across the shallow bed, 100,312 to 132,592
  particles, 25 MiB of particle arrays or less in either code, 0.5 to 2.4 minutes per run. 2 mm (9 particles
  across the bed) is the earlier baseline. 0.5 mm was not run.

![Bed of 18 mm](comparison_d18.png)

![Bed of 38 mm](comparison_d38.png)

Error per photograph at 1 mm (This solver DBC / DualSPHysics DBC / This solver WCSPH), in mm:

| Time [s] | 0.156 | 0.219 | 0.281 | 0.343 | 0.406 | 0.468 | 0.531 | 0.593 |
|---|---|---|---|---|---|---|---|---|
| Bed 18 mm | 6.3 / 6.3 / 6.5 | 10.1 / 10.3 / 10.4 | 9.8 / 10.1 / 11.4 | 8.9 / 9.2 / 11.0 | 9.0 / 9.0 / 9.9 | 7.7 / 7.5 / 5.9 | 11.3 / 10.8 / 10.0 | |
| Bed 38 mm | 7.2 / 7.1 / 7.2 | 8.5 / 8.5 / 8.5 | 7.1 / 7.0 / 7.0 | 10.0 / 10.2 / 10.8 | 8.9 / 9.0 / 9.4 | 9.3 / 9.6 / 8.9 | 8.0 / 8.8 / 8.2 | 8.7 / 9.4 / 8.9 |

All values are in [`results/summary.csv`](results/summary.csv) (one row per run) and
[`results/scores.csv`](results/scores.csv) (one row per photograph).

## Settings

Both codes start from identical particles, checked one by one at every spacing.

| | This solver, DBC | DualSPHysics 6.0.36, DBC | This solver, WCSPH |
|---|---|---|---|
| Kernel, smoothing length | Wendland C2, `h = 1.3 √2 dx` | same | same |
| Sound speed | `20 √(g · 0.15 m)` = 24.26 m/s, `γ = 7` | same | same |
| Viscosity | artificial, `α = 0.04`, also at walls | same | same, plus `ConservativePressure` |
| Density diffusion | Fourtakas form, `δ = 0.1`, between water particles | Fourtakas "full", `0.1` | same as DBC |
| Walls and gate | 5 layers of dynamic particles (`NoMDBC`) | 5 layers, DBC | 5 layers, `SalihBC` |
| Time stepping | symplectic, CFL 0.2 | symplectic, CFL 0.2 | symplectic, CFL 0.2 |
| Precision | `Float32`, positions `Float64` | single, positions relative to cells | `Float32` |
| Initial density | hydrostatic | hydrostatic | hydrostatic |
| Gate | rest to 1.5 m/s in 0.08 s, 0.25 s at 1.5 m/s | same | same |
| Duration, output | 0.56 s (18 mm), 0.62 s (38 mm); every 0.01 s and at the photographs | same | same |

Remaining differences between the two DBC runs:

- DualSPHysics reports its density diffusion as "full"; ours acts between water particles only.
- The time-step rules differ in detail: 19,209 and 19,110 steps at 2 mm, 18 mm bed.
- Our output frames are exactly at the requested times. DualSPHysics writes the first step after each, at most
  0.03 ms late.
- DualSPHysics measures the initial depth from the highest particle, half a spacing below the surface: its
  initial density is lower by 0.017 kg/m³ (2 mm) and 0.008 kg/m³ (1 mm).
- DualSPHysics follows the gate law exactly; ours interpolates it from a table with 2 ms steps (0.01 mm).
- DualSPHysics removes particles with a density outside 700–1300 kg/m³. It removed none.

DualSPHysics has no counterpart of `SalihBC` + `ConservativePressure`. Its mDBC modes were not run: they need
wall normals, and the gate is only 3 to 6 particles thick.

## Measurement

The surface is the top of the water that is connected to the bed ([`free_surface.jl`](free_surface.jl), used
by `WetBedDamBreak.jl` and by both codes of the comparison):

- The range `0.38 m ≤ x ≤ 1.04 m` of the outlines is split into bins `2 dx` wide.
- In each bin the water particles are scanned upward from the bed. The column ends at the first vertical gap
  larger than `3 dx`. Particles above it are drops, spray or an overturning jet and are ignored.
- Half a spacing is added to the highest particle of the column, because a particle fills a cell of one
  spacing. The value is the surface, not a particle centre.
- The error is the RMSE between this height and the photograph over all bins the outline crosses.

**The photographs.** The digitised points trace the outline of the water in order. Where the wave overturns or
encloses air the outline is multi-valued: it runs over the jet, back along its underside and on along the layer
below, and air pockets are separate closed loops. The points are joined by straight lines, and in each bin the
lowest crossing is taken, which is the top of the water connected to the bed, as in the simulation. These bins
(grey in the figures; 6 % of the bins for 18 mm, 3 % for 38 mm) are scored and not left out. Their error is
15 to 26 mm, against 7 to 8.5 mm in the single-valued bins (`rmse_multi_mm`, `rmse_single_mm`): a jet that lands
a few centimetres away from the photographed one counts fully.

**Gap threshold.** The error does change between `1.5 dx` and `3 dx` for DBC, and not for WCSPH:

| RMSE at 2 mm, bed 18 mm | gap 1.5 dx | gap 2 dx | gap 3 dx (used) | gap 4 dx | kernel sum | highest particle (old) |
|---|---|---|---|---|---|---|
| This solver, DBC | 14.4 mm | 11.1 mm | 7.7 mm | 7.8 mm | 7.5 mm | 8.4 mm |
| DualSPHysics, DBC | 13.9 mm | 10.4 mm | 7.8 mm | 7.7 mm | 7.7 mm | 8.9 mm |
| This solver, WCSPH | 10.1 mm | 10.2 mm | 10.3 mm | 10.4 mm | 10.0 mm | 67.2 mm |

Stretched water has rows of particles up to two spacings apart. A gap of `2 dx` or less cuts through water
that is whole and sets the surface of such bins to the bed (green in the figure below). From `3 dx` on the
result is stable, within 0.2 mm in every run, and agrees with the second definition. `2 dx` would also have
reversed the order of DBC and WCSPH, so the threshold matters for the conclusion.

**Second definition.** `kernel_surface` takes the height at which the kernel sum of the particle volumes falls
to 0.5, going up from the bed. DualSPHysics MeasureTool defines the elevation in the same way; on one frame its
`eta1` and our function agree within 0.001 `dx`. Against the column definition, over all photographs and runs:

- the two differ by 0.13 to 0.26 `dx` on average, and the RMSE against the photographs by at most 0.3 mm;
- 0.5 to 1.5 % of the bins differ by more than one `dx`, up to 73 `dx`. These lie at the faces of the bore and
  under jets: the kernel sum bridges voids thinner than its support of `3.7 dx` and rounds a vertical face.

The column definition is used for the score. It can be applied to the outline of the photograph in the same
way, which the kernel sum cannot, and it does not smooth the front.

![The two definitions](definitions.png)

**Before.** The measurement used the highest water particle in bins of 6 mm, so drops and spray counted as
surface. For WCSPH, water lifted by the gate gave 48 to 71 mm; for DBC the value changes by 0.7 to 2.4 mm
(`rmse_max_particle_mm`).

## Particles of the WCSPH run

The water particles of the WCSPH run at 1 mm, at their positions and one spacing wide, coloured by speed,
under the digitised points. No surface is fitted. The frames are exactly at the times of the photographs.

![Particles, bed of 18 mm](particles_wcsph_d18.png)

![Particles, bed of 38 mm](particles_wcsph_d38.png)

- **Front:** ahead of the photograph by 2 to 3 cm at 0.219 and 0.281 s for the 18 mm bed, and level with it
  from 0.343 s on. For the 38 mm bed the front face stays within about 2 cm of the points.
- **Crest:** about 10 mm lower than the photographs for both beds.
- **Air pockets:** the pocket under the first jet (18 mm bed) forms where it was photographed, at 0.67–0.71 m
  (0.343 s), 0.74–0.77 m (0.406 s) and 0.78–0.83 m (0.468 s). The second jet travels further than the
  photographed one: to 0.98 m against 0.92 m at 0.468 s.
- **Spray:** there is almost none. Apart from the water on the gate, only two small drops fall near 0.41 and
  0.45 m (18 mm bed).
- **Voids:** a small void opens behind the secondary wave (0.64 m at 0.406 s for 18 mm, 0.53 m for 38 mm).

```powershell
$env:SPH_RERUN = "false"; $env:SPH_SOLVER = "wcsph"; $env:SPH_DX = "0.001"
julia --project=gpu_version "gpu_version/validation cases/spheric_test_05/Comparison.jl"
python "gpu_version/validation cases/spheric_test_05/plot_results.py" --particles
```

The first command reads the saved output again and stores the particle speeds; nothing is solved.

## Solving time

- **This solver:** `RunSimulation` of the second run in a process, after a run of 0.02 s has compiled the
  solver: upload to the GPU, time loop, 63 or 68 output frames, download. Particle generation, compilation and
  the measurement are excluded.
- **DualSPHysics:** "Total Runtime" of `Run.out`: loading the particles, time loop, 64 or 69 output files.
  GenCase and PartVTK are excluded.
- The time loop alone takes 98 % or more of either value (`loop_seconds`). Output writing is included in both.
- Each time is the lower of two runs; the two differ by about 1 % or less. Nothing else used the GPU.
- These are small cases. The ratios must not be applied to millions of particles, which were not measured.

| Steps per second | 28,373 | 36,443 | 100,312 | 132,592 particles |
|---|---|---|---|---|
| This solver, DBC | 3,256 | 2,780 | 1,234 | 964 |
| DualSPHysics, DBC | 745 | 675 | 306 | 296 |
| This solver, WCSPH | 1,762 | 1,474 | 637 | 488 |

## The case and its sources

Checked against the SPHERIC page and its archive (`SPHERIC_TestCase5.zip`):

- **Reference files:** `reference/` is byte-identical to the archive.
- **Geometry:** lock length 0.38 m, column height 0.15 m, bed depths 18 and 38 mm.
- **Times:** 0.156, 0.219, 0.281, 0.343, 0.406, 0.468, 0.531 s (and 0.593 s for 38 mm) are printed on the
  photographs in the archive.
- **Units and origin:** centimetres; x from the back wall of the lock (gate at 38), y from the bed. SPHERIC
  gives the range `0.38 m ≤ X ≤ 1.04 m`, `0 ≤ Y ≤ 0.13 m`; the undisturbed bed lies near the nominal depth.
- **`veloc.txt`** is not the gate motion. It is the mean front velocity over the first 3 m, divided by
  `√(g d₀)`, against `d/d₀` (figure 3 of the test). It is not used here.

Not confirmed, or different from the source:

- **Gate ramp.** SPHERIC specifies a constant 1.5 m/s. `WetBedDamBreak.jl` accelerates the gate over 0.08 s
  first and attributes this to Janosi et al.; this was not found in the SPHERIC material, and the two papers
  were not consulted. It matters: with a constant 1.5 m/s the wave arrives earlier and the error at 2 mm is
  13.8 mm (This solver, DBC), 14.3 mm (DualSPHysics) and 14.7 mm (WCSPH) for 18 mm, and 14.8, 15.1 and 16.8 mm
  for 38 mm (`gate_ramp = 0` in the results).
- **Tank.** SPHERIC gives no length. The front velocity was averaged over up to 9.55 m, so the flume is far
  longer than the 2.0 m used. The wave stays within 1.1 m during the run. Gate thickness (6 mm), gate height
  (0.20 m) and wall height (0.30 m) are choices of the script.
- **Accuracy of the outlines.** The undisturbed bed is digitised at 44 to 46 mm in the first two photographs
  of the 38 mm bed and at 35 mm in the third, and between 17 and 21 mm for the 18 mm bed. Some points are out
  of order. The simulated surface is on average 2.6 mm (18 mm) and 4.5 mm (38 mm) lower than the outlines.

## Limitations

- One run per case decides the surface; the two timing runs give the same steps but were not compared
  particle by particle.
- With DBC both codes open small voids inside the wave at 1 mm. The surface drops into them, which is part of
  the larger error at 1 mm.
- With WCSPH the rising gate lifts a thread of water. It tears off the surface between 0.22 and 0.28 s and
  50 to 170 particles stay on the gate, up to 0.58 m high. They are not connected to the bed and do not enter
  the error, but they are not in the photographs.
- Air is not modelled. The photographs show air pockets under the jets from 0.4 s on.

## Run

From the repository root with an NVIDIA GPU:

```powershell
julia --project=gpu_version "gpu_version/validation cases/spheric_test_05/WetBedDamBreak.jl"
```

- `wet_depth_mm`: `18` (default), `38`, or `0` (dry bed). `dx`: `0.002` (default) or `0.001`.
- `boundary_mode`: `NoMDBC` (default), `SimpleMDBC`, or `UpdatedMDBC`. `SPH_SOLVER_PRESET=wcsph_salih` selects
  `SalihBC` + `ConservativePressure`, `SPH_ISPH=true` the matrix-free GPU ISPH solver.
- `open_paraview`: opens the animation with the outlines of the photographs
  ([paraview_wet_bed.py](paraview_wet_bed.py)). `SPH_OPEN_PARAVIEW=false` for headless runs.
- The script prints the RMSE of every photograph.

The comparison:

```powershell
$env:SPH_REPEATS = "2"
julia --project=gpu_version "gpu_version/validation cases/spheric_test_05/Comparison.jl"
julia --project=gpu_version "gpu_version/validation cases/spheric_test_05/dualsphysics_benchmark.jl" C:/DualSPHysics_v6.0
$env:SPH_GATE_RAMP = "0.0"; $env:SPH_DX = "0.002"; $env:SPH_REPEATS = "1"
julia --project=gpu_version "gpu_version/validation cases/spheric_test_05/Comparison.jl"
julia --project=gpu_version "gpu_version/validation cases/spheric_test_05/dualsphysics_benchmark.jl" C:/DualSPHysics_v6.0
julia --project=gpu_version "gpu_version/validation cases/spheric_test_05/score.jl"
python "gpu_version/validation cases/spheric_test_05/plot_results.py"
```

- `SPH_DEPTH`: default `18,38`. `SPH_DX`: default `0.002,0.001`. `SPH_SOLVER`: `dbc`, `wcsph` (default both).
- `SPH_GATE_RAMP`: default `0.08`. `SPH_REPEATS`: default `1`. `SPH_OUTPUT_DIR`: default `runs/`.
- `SPH_RERUN=false` reads the saved output again without solving. `score.jl` needs no GPU and measures both
  codes from the particles they stored at the photographs.
- `results/` holds copies of `runs/summary.csv` and `runs/scores.csv`. Run one solver at a time and close
  other GPU programs before measuring time.
