# Channel flow with an exact solution

Two plates 1 m apart with viscous fluid between them, starting from rest:

- **Poiseuille:** a constant body force drives the fluid.
- **Couette:** the upper plate starts to move at speed `U`.

Both have an exact solution for the velocity and the wall friction at every moment, so
the reference has no error of its own. In the units used here (time `t* = νt/H²`,
velocity `u/U`, friction in `ρνU/H`) the solution is the same at every Reynolds number.

SPHERIC has no Poiseuille or Couette test. DualSPHysics has
`examples/mdbc/02_Poiseuille`; the Poiseuille case at Re = 10 has the same plates,
viscosity, body force and particle rows.

## Results

![Velocity profiles](velocity.png)

![Wall friction](friction.png)

RMS velocity error over the whole start-up, in % of `U`, as the range over
Re = 1, 10 and 100:

| Particles across | Poiseuille, WCSPH | Poiseuille, ISPH | Couette, WCSPH | Couette, ISPH |
|---|---|---|---|---|
| 25 | 0.52–0.61 | 0.35–0.37 | 0.19–0.20 | 0.12–0.18 |
| 50 | 0.29–0.33 | 0.21–0.22 | 0.08–0.09 | 0.05–0.06 |
| 100 | 0.23–0.24 | 0.18 | 0.05 | 0.04 |

The RMS error of the friction on the upper plate for `t* ≥ 0.02` is at most 1.6 % with
25 particles across and at most 0.4 % with 100. All values are in
[`results/summary.csv`](results/summary.csv).

![Convergence](convergence.png)

- **Smoothing length.** With `h = 1.5 dx` the Poiseuille error levels off near 0.2 %,
  because the number of neighbors stays the same. With `h = 2 dx` and 100 particles
  across it is 0.06 % for ISPH and 0.26 % for WCSPH.
- **Disturbed start.** Neat rows of particles suit SPH. Moving every particle by up to
  0.1 dx in each direction at the start (`SPH_DISORDER=0.2`) changes the errors by at
  most 0.05 % of `U` (`results/disorder.csv`).
- **ISPH walls.** With the plain wall velocity (`SPH_BOUNDARY_MODE=NoMDBC`) the fluid
  stops at the first wall particle, half a spacing behind the plate. The Poiseuille error
  is then 7.1, 3.6 and 1.9 % with 25, 50 and 100 particles across. This case therefore
  uses `UpdatedMDBC` for ISPH, which mirrors the velocity at the plate.

### DualSPHysics

DualSPHysics 6.0 ran its own case files unchanged. RMS velocity error in % of `U` for
Poiseuille flow at Re = 10:

| Particles across | DualSPHysics DBC | DualSPHysics mDBC no-slip | WCSPH, `h = 1.25 dx` | ISPH, `h = 1.25 dx` | WCSPH, default | ISPH, default |
|---|---|---|---|---|---|---|
| 25 | 8.6 | 4.3 | 1.9 | 1.8 | 0.57 | 0.37 |
| 100 | 3.9 | 3.4 | 1.7 | 1.2 | 0.24 | 0.18 |

DualSPHysics uses `h = 1.25 dx` here, which explains part of the difference; the third
and fourth result columns use the same value. The case files also choose their own sound
speed, time step and density diffusion, so this compares the distributed setup, not the
best result DualSPHysics can give. Run times are not compared.

## Run

From the repository root with an NVIDIA GPU:

```powershell
julia --project=gpu_version "gpu_version/validation cases/analytical_channel_flow/ChannelFlow.jl"
```

Comma-separated lists run every combination:

- `SPH_FLOW`: `poiseuille`, `couette` (default both).
- `SPH_SOLVER`: `wcsph`, `isph` (default both).
- `SPH_RE`: default `10`. `SPH_DX`: default `0.04,0.02`; must divide 1 m.
- `SPH_BOUNDARY_MODE`: default `SalihBC` for WCSPH and `UpdatedMDBC` for ISPH.
- `SPH_H_OVER_DX` (default `1.5`), `SPH_DISORDER` (default `0`), `SPH_OUTPUT_DIR`.

Each run writes `history.csv` (velocity errors), `friction.csv` and `profiles.csv`. The
friction comes from the force balance of each half of the channel: shear stress in the
middle, change of momentum and body force. It needs no assumption about the velocity
next to the wall.

The figures need runs with `SPH_RE=1,10,100` and `SPH_DX=0.04,0.02,0.01` (about 45
minutes on an RTX A1000 Laptop GPU):

```powershell
python plot_results.py runs
python dualsphysics_benchmark.py C:/DualSPHysics_v6.0
```

## What this case found

- WCSPH had no viscous time-step limit in the uniform single-GPU drivers. At Re = 1 the
  velocity next to the plates oscillated and the error reached 37 %. The step is now at
  most `h²/(8ν)`, and the error is 0.2 to 0.5 %. The limit only acts when `c₀h/ν` is
  below `1/(8 CFL)` (0.625 for `CFL = 0.2`).
- ISPH without particle shifting became unstable at Re = 100 after the fluid had moved
  about 20 channel widths. This case uses the shifting of the lid-driven cavity.
