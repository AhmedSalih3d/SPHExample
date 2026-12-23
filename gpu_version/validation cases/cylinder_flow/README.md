# Flow past a circular cylinder

A uniform stream past a cylinder at Re = 20 (steady wake) and Re = 100 (vortex
shedding). Unlike the moving square of [SPHERIC Test 06](../spheric_test_06/README.md) it
has no corners, and many published values exist. They spread by 11 % for the drag at Re = 20.

The tank is 25 diameters long and 20 wide, with the cylinder 8 diameters from the
upstream end. The side walls move with the stream, or the sides are periodic
(`SPH_SIDES=periodic`, ISPH only). The tank is periodic in the flow direction, and
the last four diameters restore the uniform stream (`UniformFlowZone`).

## Results

![Speed around the cylinder](field.png)

![Drag and lift](forces.png)

The grey bands in this figure show only part of the published values (drag 2.00–2.05 and
1.33–1.35, lift 0.332–0.339). The complete ranges are in the tables below.

### Re = 20

| 20 particles per diameter | Drag | Pressure part | Friction part | Wake length / D |
|---|---|---|---|---|
| Measured (Tritton 1959; Coutanceau and Bouard 1977) | 2.22 | not found | not found | 0.73 |
| Published computations (six) | 2.00–2.20 | not found | not found | 0.91–0.94 |
| Body-fitted solver, unlimited stream | 2.01 | 1.21 | 0.80 | 0.91 |
| WCSPH | 2.26 | 1.38 | 0.88 | 0.95 |
| WCSPH, tank twice as long and wide | 2.15 | 1.31 | 0.84 | 0.94 |
| ISPH, mirrored wall | 2.20 | 1.35 | 0.85 | 0.94 |
| ISPH, mirrored wall, tank twice as long and wide | 2.08 | 1.27 | 0.81 | 0.94 |
| ISPH, plain wall | 2.10 | 1.32 | 0.78 | 0.75 |
| DualSPHysics, mDBC no-slip | 2.06 | 1.33 | 0.73 | 1.09 |

![Pressure and friction drag](drag.png)

- With 10, 20 and 40 particles per diameter the drag is 2.25, 2.26 and 2.28 for WCSPH
  and 2.19, 2.20 and 2.20 for ISPH, so the spacing hardly matters.
- The room around the cylinder matters more (next section). Compare a drag with a
  published value only if the width is known.
- The plain wall of ISPH gives a drag inside the published range, but a wake 20 % shorter
  than every computation. The measured wake length of 0.73 also differs from all
  computations; the original paper was not checked.

### Side walls, periodic sides and room

![Effect of the tank and the wall](wall_test.png)

Drag at Re = 20. All dimensions of the tank grow together:

| Width | 20 D | 40 D | 80 D |
|---|---|---|---|
| ISPH, periodic sides, 10 particles per diameter | 2.18 | 2.07 | 2.02 |
| ISPH, periodic sides, 20 particles per diameter | 2.19 | 2.07 | not run |
| ISPH, moving side walls, 20 particles per diameter | 2.20 | 2.08 | not run |
| WCSPH, moving side walls, 10 particles per diameter | 2.25 | 2.12 | 2.10 |
| DualSPHysics, moving side walls, 20 particles per diameter | 2.06 | 1.95 | not run |

- **Periodic sides give the same drag as moving side walls** within 0.3 %. They describe an
  endless row of cylinders, each squeezed by its neighbours, so they do not remove the
  effect of the limited width.
- **With more room ISPH approaches the body-fitted value** (2.01, unlimited stream): 2.02 with a
  wake of 0.92 D. WCSPH stays 4 % above it.
- The published drag of 2.00–2.20 spans the values found here between 20 and more than
  80 diameters. The widths used by those studies were not checked.
- A free-slip wall (`FreeSlipMDBC`) applies to every wall, so it would also remove the friction of
  the cylinder. It was not run.
- WCSPH with `SalihBC` or `UpdatedMDBC` cannot be periodic in both directions.

### Wall treatment and pressure correction

Re = 20, 20 particles per diameter:

| | Drag | Friction part | Wake length / D | Time |
|---|---|---|---|---|
| WCSPH, `SalihBC` | 2.26 | 0.88 | 0.95 | 252 s |
| WCSPH, `UpdatedMDBC` (no-slip) | 2.28 | 0.93 | 0.93 | 246 s |
| WCSPH, `SalihBC`, no pressure correction, `h = 2 dx` | 2.13 | 0.82 | 1.68 | 142 s |
| WCSPH, `UpdatedMDBC`, no pressure correction, `h = 2 dx` | 2.08 | 0.85 | 1.76 | 120 s |
| DualSPHysics, mDBC no-slip, `h = 2 dx` | 2.06 | 0.73 | 1.09 | 174 s |
| DualSPHysics, tank twice as long and wide | 1.95 | 0.69 | 1.06 | 494 s |

- **`SalihBC` is not the cause.** `UpdatedMDBC` gives 1 % more drag and 5 % more friction
  with everything else unchanged.
- **DualSPHysics** lies inside the published range in this tank, but its drag is 6 % below ISPH
  and falls below every published value in the larger tank. Its friction there is 14 % below
  the body-fitted value, and its wake is 13 % longer.
- **Without the pressure correction** (`ConservativePressure`, including its particle
  shifting) the drag is inside the published range, but the wake is almost twice as long as
  published. Drag alone does not show whether the flow is right.
- **Time.** Without the correction WCSPH is 1.2 to 1.5 times faster than DualSPHysics.
  The correction and the 31 % more steps at `h = 1.5 dx` account for the longer time.
- WCSPH keeps 3 % more drag than ISPH in the same tank. Switching off the velocity filter
  does not change this (2.27). Doubling the sound speed closes about a third of the
  difference (2.24). The rest is unexplained.

### Re = 100

| 20 particles per diameter | Mean drag | Friction part | Lift, RMS | Strouhal number |
|---|---|---|---|---|
| Published (eight) | 1.33–1.39 | not found | 0.18–0.24 | 0.164–0.165 |
| WCSPH | 1.50 | 0.36 | 0.33 | 0.174 |
| ISPH, mirrored wall | 1.39 | 0.33 | 0.28 | 0.174 |
| DualSPHysics, mDBC no-slip | 1.50 | 0.33 | 0.37 | 0.171 |

The published lift is a peak of 0.25–0.339, divided by √2 here. Values are averages over
80–120 D/U. The limited width is expected to raise all of them; a published calculation with slip walls also
gives a higher Strouhal number (0.175 for a width of 12 D). The larger tank and other
spacings were not run at Re = 100.

### Solving time

RTX A1000 Laptop GPU, 20 particles per diameter, one run each, including setup and output:

| | Particles | Re = 20 (30 D/U) | Re = 100 (120 D/U) |
|---|---|---|---|
| ISPH | 203,885 | 121 s | 512 s |
| WCSPH | 203,885 | 252 s | 1090 s |
| DualSPHysics, mDBC no-slip | 207,415 | 174 s | 721 s |

WCSPH is about 1.5 times slower than DualSPHysics here, ISPH about 1.4 times faster. The
times for Julia include compilation in some runs, and a second program used the CPU
during the ISPH and DualSPHysics runs at Re = 20. DualSPHysics uses `h = 2 dx`, this package `1.5 dx`.

## Setup notes

- **Start.** The run starts from ideal flow around the cylinder with the matching
  pressure. Starting with a uniform stream drives water into the cylinder and tears WCSPH apart.
- **WCSPH** uses the settings of the moving square. With those of the lid-driven cavity
  a gap opened behind the cylinder at Re = 100 and the run failed.
- **ISPH** uses the settings of the [channel flow](../analytical_channel_flow/README.md).
- No setting depends on the Reynolds number. At Re = 100 a short transverse push at the
  start triggers the shedding.
- **Forces** are the pair forces between water and cylinder, computed like the
  [drag of the moving square](../spheric_test_06/square_drag.jl).
- **DualSPHysics** runs `examples/mdbc/05_FlowCylinder` with its no-slip wall. Only the tank,
  spacing, viscosity, duration and output interval change; it keeps its own inlet and
  outlet. Its tool ComputeForces gives a drag of 1.71 at Re = 20 and 1.34 at Re = 100. It
  appears to use the resting wall velocity, while the solver mirrors it.
  [`dualsphysics_forces.jl`](dualsphysics_forces.jl) mirrors the velocity and measures the
  saved particles like our own; the tables use those values.
- **Body-fitted solver.** [`body_fitted_reference.py`](body_fitted_reference.py) computes the split into
  pressure and friction, which was not found in the sources below. It is used at Re = 20
  only: at Re = 100 its drag settles 4 % below the published values.

## Published values

All values are in [`results/published.csv`](results/published.csv). They are quoted from two secondary sources; the
original papers were not checked:

- The [Wolf Dynamics tutorial](https://www.wolfdynamics.com/wiki/tut_2D_cylinder.pdf), pages 4 and 5: the measurements of
  Tritton (drag 2.22 at Re = 20) and of Coutanceau and Bouard, and most computations.
- The [MFC validation](https://mflowcode.github.io/documentation/validation_cyl_drag_nu.html): Dennis and Chang, Park et al.,
  Henderson, and Williamson.

A calculation at Re = 100 between slip walls 12 D apart gives a Strouhal number of 0.175
([GALES](https://gales.pi.ingv.it/fixed-cylinder-re-100/)).

## Run

From the repository root with an NVIDIA GPU:

```powershell
$env:SPH_RE = "20,100"
julia --project=gpu_version "gpu_version/validation cases/cylinder_flow/CylinderFlow.jl"
```

- `SPH_SOLVER`: `wcsph`, `isph` (default both). `SPH_RE`: default `20`.
- `SPH_N`: particles per diameter, default `20`. `SPH_TANK`: tank size factor, default `1`.
- `SPH_SIDES`: `moving` (default) or `periodic` (ISPH only).
- `SPH_DURATION` in D/U (default 30, or 120 with shedding), `SPH_BOUNDARY_MODE`,
  `SPH_CONSERVATIVE_PRESSURE` (WCSPH, default `1` with `SalihBC`, otherwise `0`),
  `SPH_H_OVER_DX` (default `1.5`), `SPH_OUTPUT_DIR`.
- `SPH_KEEP_FIELDS=true` keeps the particle file, which is deleted after evaluation by default.

```powershell
python body_fitted_reference.py
python dualsphysics_benchmark.py C:/DualSPHysics_v6.0 WORK_FOLDER 20:20 100:20
julia --project=../.. dualsphysics_forces.jl C:/DualSPHysics_v6.0 WORK_FOLDER 20:20 100:20
python plot_results.py runs WORK_FOLDER
```

All values are in [`results/`](results/).
