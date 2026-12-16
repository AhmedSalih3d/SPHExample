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
- Use `--reuse-reference` to keep the selected case's completed reference run. Its timing will be from that earlier run. Use `--no-view` to skip ParaView and the comparison postprocessing.
- Close an open state before rerunning. The driver refreshes the generated files in the selected folders.
- Rebuild only the visualization with `pvpython --disable-registry gpu_version/benchmark/dualsphysics_wave_generation/paraview_wave_generation.py`. Append `--quick` for the short case.
- Run the diagnostic checks with `pvpython --disable-registry gpu_version/benchmark/dualsphysics_wave_generation/test_wave_metrics.py`.

## Reading the comparison

Open `WaveGenerationComparison.pvsm` in the selected output folder. The state references local files by absolute path. Its two tabs also have PNG previews, `WaveGenerationComparison.png` and `WaveDiagnostics.png`. The output includes `comparison.csv` with timings, steps, GPU models, byte counts and errors, plus the plotted time series.

**Regular waves** shows both tanks on a common speed scale. Press Play to advance both. The orange line marks the x = 0 m gauge. Both numerical curves use the fluid kernel-sum threshold 0.4 at 0.01 m vertical spacing from −6 m, with the initial level subtracted. Julia interpolates the threshold crossing. DualSPHysics uses MeasureTool.

- The solver RMSE compares the two elevations on the common 0.19 s grid over the entire run. The signed difference is Julia minus DualSPHysics.
- Stokes II RMSE compares each solver to `Elevation_o2` at the theory timestamps every 0.38 s. The last ten periods (114–190 s) exclude startup and wave travel to the gauge. Quick mode uses the last two periods (45.6–60.8 s). Numerical values are linearly interpolated in time without adjusting phase or amplitude.
- For laboratory measurements, place `experiment.csv` beside this README with columns `time,elevation_m` in seconds and metres, strictly increasing time, the same time origin and still-water datum. Rebuild the visualization. The green trace appears only when measurements are supplied.

**Wave diagnostics** shows the signed elevation difference, pressure at x = 0 m and z = −6 m, and total fluid kinetic energy per metre of flume width. Pressure uses normalized, volume-weighted Wendland C2 interpolation of exported fluid pressures. Energy sums ½ m |v|² with particle mass per width ρ₀ dp². Pressure and energy errors pair corresponding output frames. Both use the same fluid-only calculation on each solver's particle data.

## Timing and memory scope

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
