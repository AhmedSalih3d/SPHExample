# Still water in a tank

Water at rest over a triangular wedge in a 2.2 m wide tank, for 4 s. Nothing should
move, and the pressure must be `ρg` times the depth. The sloping walls cross the particle
grid, which is where many wall treatments create false currents.

The case is DualSPHysics `examples/mdbc/01_StillWedge`. SPHERIC has no still-water test.
Both codes start from identical particles (checked one by one at every spacing) and use
the same smoothing length (`h = 2 dx`), sound speed, artificial viscosity (0.01), CFL
number (0.2), initial density, duration and output interval (0.01 s).

- **WCSPH** and **ISPH**: the settings of `example/WCSPH/StillWedgeMDBC.jl` and
  `example/ISPH/StillWedgeMDBC.jl`.
- **Plain WCSPH (DBC)**: the formulation of the DualSPHysics DBC run, for a
  like-for-like speed comparison.
- **DualSPHysics 6.0**: DBC, mDBC no-slip (the mode it recommends) and the older
  mDBC 2022.

## Accuracy

![Pressure of every particle](pressure.png)

![False currents](field.png)

Averages over 2–4 s. Pressure is relative to the pressure at full depth `ρgD`, velocity to
`√(gD)`, the speed of a long wave in this tank.

| RMS pressure error | dx = 0.02 m | dx = 0.01 m | dx = 0.005 m |
|---|---|---|---|
| WCSPH | 0.37 % | 0.14 % | 0.08 % |
| ISPH | 6.9 % | 2.2 % | 0.77 % |
| Plain WCSPH (DBC) | 2.2 % | 3.6 % | 3.2 % |
| DualSPHysics, mDBC no-slip | 0.72 % | 0.38 % | 0.46 % |
| DualSPHysics, DBC | 2.4 % | 3.0 % | 2.7 % |
| DualSPHysics, mDBC 2022 | 69 % | 98 % | 61 % |

| RMS false current | dx = 0.02 m | dx = 0.01 m | dx = 0.005 m |
|---|---|---|---|
| WCSPH | 0.032 % | 0.029 % | 0.083 % |
| ISPH | 2.0 % | 0.98 % | 0.53 % |
| Plain WCSPH (DBC) | 0.067 % | 0.13 % | 0.19 % |
| DualSPHysics, mDBC no-slip | 0.050 % | 0.015 % | 0.018 % |
| DualSPHysics, DBC | 0.053 % | 0.13 % | 0.13 % |
| DualSPHysics, mDBC 2022 | 3.7 % | 5.2 % | 3.2 % |

No solver lost a particle.

- **WCSPH** has the most accurate pressure, and its pressure error falls with every
  refinement. DualSPHysics mDBC no-slip is calmer at 0.01 and 0.005 m. The false currents
  of WCSPH grow at 0.005 m.
- **ISPH** is not still at the surface: single particles reach 11–17 % of `√(gD)` there. The water
  below is calm. The error falls with refinement. On the coarse tank, ten changes of
  the shifting, density correction, wall pressure, pressure form, tolerance and time step did not
  give a better overall result.
- **mDBC 2022** runs without density diffusion in the DualSPHysics case file, and
  pressure noise fills the tank. DualSPHysics prints a warning that recommends the
  no-slip mode instead.

## Solving time

![Time and errors](performance.png)

Median of three runs on an RTX A1000 Laptop GPU with nothing else on the GPU, including
setup and 400 output frames:

| Solving time for 4 s | 3,027 particles | 11,250 particles | 43,235 particles |
|---|---|---|---|
| WCSPH | 2.7 s | 12.1 s | 65.6 s |
| ISPH | 2.1 s | 4.1 s | 13.6 s |
| Plain WCSPH (DBC) | 0.68 s | 3.3 s | 18.6 s |
| DualSPHysics, mDBC no-slip | 21.9 s | 56.5 s | 162.8 s |
| DualSPHysics, DBC | 18.7 s | 46.6 s | 188.0 s |

- **Same formulation (DBC):** 27, 14 and 10 times faster than DualSPHysics, with the
  same number of steps within 0.1 %.
- **Most accurate mode of each code:** WCSPH is 8, 4.7 and 2.5 times faster than mDBC
  no-slip.
- The advantage shrinks as the case grows. These are small cases; the ratios must not
  be applied to millions of particles, which were not measured.
- Julia compiles first. The times exclude that; at 43,235 particles, the complete Julia
  process took 43 s for DBC and 98 s for WCSPH, still less than DualSPHysics.
- Two further rounds in alternating order at 43,235 particles gave the same picture
  (`results/alternating.csv`).

All values are in [`results/summary.csv`](results/summary.csv).

## Exact solution

`p = ρg (z_s − z)`. The surface `z_s` lies half a spacing above the highest row of
particles, because each particle fills a cell of one spacing. The water compresses by at
most 0.3 % at the sound speed used, which is neglected.

## Run

From the repository root with an NVIDIA GPU:

```powershell
$env:SPH_DX = "0.02,0.01,0.005"; $env:SPH_REPEATS = "3"
julia --project=gpu_version "gpu_version/validation cases/still_water/StillWater.jl"
julia --project=gpu_version "gpu_version/validation cases/still_water/dualsphysics_benchmark.jl" C:/DualSPHysics_v6.0
python "gpu_version/validation cases/still_water/plot_results.py"
```

- `SPH_SOLVER`: `wcsph`, `isph`, `dbc` (default all). `SPH_DX`: default `0.02,0.01`.
- `SPH_REPEATS`: default `1`. `SPH_OUTPUT_DIR`: default `runs/`.

DualSPHysics ships the case at 0.02 and 0.01 m; those files are used unchanged. The
0.005 m case refines the 0.01 m file. Close other GPU programs before measuring time.
