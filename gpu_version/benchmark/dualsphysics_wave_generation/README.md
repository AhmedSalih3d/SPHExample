# Regular waves in ParaView

Run this from the repository root on Windows with Julia, an NVIDIA GPU, DualSPHysics 6.0 and ParaView 6.1 (`pvpython` and `paraview` on PATH).

```powershell
julia --project=gpu_version gpu_version/benchmark/dualsphysics_wave_generation/WaveGeneration.jl
```

The driver runs DualSPHysics on GPU 0, exports its fluid, boundaries and gauge, runs SPHExampleGPU, then opens the synchronized comparison at 45.6 s. Use the same default CUDA device for Julia. The two flumes share a speed scale. The orange line marks the gauge. Press Play to advance both tanks.

- Set `$env:DUALSPHYSICS_ROOT` to the folder containing `bin` and `examples` if the installation is outside the standard G:, C: or W: locations.
- Use `--reuse-reference` to keep a completed `reference/` run. Its timing will be from that earlier run. Use `--no-view` to skip ParaView entirely.
- Close an open state before rerunning. The driver refreshes generated files in `reference/` and `output/`. The installed XML is untouched.
- Rebuild just the visualization with `pvpython --disable-registry gpu_version/benchmark/dualsphysics_wave_generation/paraview_wave_generation.py`. Open `output/WaveGenerationComparison.pvsm` or view `output/WaveGenerationComparison.png`. The state references local files by absolute path.

## What the curves measure

The [DualSPHysics benchmark](https://dualsphysics.github.io/docs/benchmarks/wave_generation/#theoretical-elevation) supplies second-order Stokes theory and a numerical gauge. The theory does not account for travel time during startup. Both numerical curves use the fluid kernel-sum threshold 0.4 at x = 0 m, sampled vertically every 0.01 m from −6 m, with the initial level subtracted. Julia interpolates the threshold crossing. DualSPHysics uses MeasureTool.

For laboratory measurements, place `experiment.csv` beside this README with columns `time,elevation_m` in seconds and metres, strictly increasing time, the same time origin and still-water datum. Rebuild the visualization. The green trace appears only when measurements are supplied.

## Matched eight-period case

The driver adapts the installed 25-period case to eight periods and changes the target spacing from H/10 to H/5. Both runs use 40 m depth, 3 m wave height, 7.6 s period, 60.8 s duration, 0.19 s output, dp = 40/67 m, h = 1.0976 m, sound speed 393.214 m/s, CFL 0.2 and 40,495 particles (36,180 fluid, 3,900 fixed, 415 moving). Julia uses cubic interpolation of the exported piston displacements to follow the same two-period ramp.

Both use symplectic stepping, Wendland C2, free-slip mDBC, laminar viscosity and Fourtakas diffusion. Shifting implementations, precision, adaptive steps and output formats differ. The panels compare the logged Julia `Simulation took` and DualSPHysics `Simulation Runtime` values including solver output, excluding external postprocessing. Startup overhead can differ. The delta describes one pair of runs, not a general speedup.
