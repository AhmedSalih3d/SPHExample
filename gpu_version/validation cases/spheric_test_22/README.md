# 2D Taylor-Green vortex with I-SPH and SPHERIC Test 22 WCSPH

[SPHERIC Test 22 specification](https://www.spheric-sph.org/tests/test-22)
(Antuono & Marrone, *Studies in Applied Mathematics*, 2024) provides an
$\mathcal{O}(\varepsilon)$ ($\varepsilon = \mathrm{Ma}^2$) weakly-compressible
analytical approximation of the 2D Taylor-Green vortex on the bi-periodic torus
$D = [0, 1]^2$, drastically reducing the spurious acoustic ringing produced by
classic incompressible initial conditions.

## Run

The default I-SPH run uses constant density, the classic incompressible velocity
and pressure fields, and a periodic pressure Poisson solve with a difference
gradient and built-in particle shifting. The center-pressure comparison subtracts
the particle mean at each frame to match the analytical pressure gauge. The
pressure chart uses seconds. Results go to `runs/Re100_N100_ISPH` by default.

The I-SPH run uses a balanced incremental projection by default
(`SPH_ISPH_PROJECTION = "balanced"`). Set `SPH_ISPH_PROJECTION = "chorin"` for
the classic first-order Chorin projection.

From the repository root with an NVIDIA GPU, run either mode in PowerShell:

```powershell
$env:SPH_ISPH = "true"  # Set to "false" for the original SPHERIC Test 22 RK4 WCSPH case
julia --project=gpu_version "gpu_version/validation cases/spheric_test_22/TaylorGreenVortex.jl"
```

For the most accurate weakly-compressible setup, enable the conservative pressure
correction with variable-mass ALE shifting:

```powershell
$env:SPH_ISPH = "false"
$env:SPH_CONSERVATIVE_PRESSURE = "1"
$env:SPH_RE = "100"                          # default 1000; "Inf" for inviscid flow
$env:TGV_OPEN_PARAVIEW = "false"
julia --project=gpu_version "gpu_version/validation cases/spheric_test_22/TaylorGreenVortex.jl"
```

## Accuracy

Errors against the analytical solution for `SPH_CONSERVATIVE_PRESSURE = "1"`, `Ma = 0.1` and
`t U₀/L = 0..1.5`. Kinetic energy is scaled by `U₀²`, pressure by `ρ₀U₀²` and velocity by `U₀`.
The first three error columns are RMS values in time; the field columns are time averages of the
particle RMS error, and the pressure field excludes its spatial mean.

| Re | N | Kinetic energy | Center pressure | Mean pressure | Pressure field | Velocity field |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 50 | 1.2e-3 | 7.2e-3 | 5.0e-4 | 1.3e-2 | 2.4e-3 |
| 100 | 100 | 3.6e-4 | 1.7e-3 | 1.3e-4 | 3.4e-3 | 7.5e-4 |
| 100 | 200 | 1.2e-4 | 7.6e-4 | 5e-5 | 1.2e-3 | 4.0e-4 |
| 100 | 400 | 5.6e-5 | 5.7e-4 | 6e-5 | 6.2e-4 | 2.6e-4 |
| 1000 | 50 | 4.8e-4 | 8.1e-3 | 6.2e-4 | 2.7e-2 | 2.9e-3 |
| 1000 | 100 | 2.5e-5 | 2.1e-3 | 1.9e-4 | 6.7e-3 | 6.7e-4 |
| 1000 | 200 | 3.7e-5 | 8.5e-4 | 1.0e-4 | 2.0e-3 | 4.9e-4 |
| 1000 | 400 | 5.3e-5 | 8.3e-4 | 6e-5 | 9.7e-4 | 2.3e-4 |
| Inf | 50 | 1.3e-3 | 9.0e-3 | 6.4e-4 | 2.9e-2 | 4.2e-3 |
| Inf | 100 | 1.7e-4 | 2.2e-3 | 2.1e-4 | 7.4e-3 | 1.1e-3 |
| Inf | 200 | 6.6e-5 | 9.0e-4 | 1.5e-4 | 2.1e-3 | 5.9e-4 |
| Inf | 400 | 6.9e-5 | 8.9e-4 | 1.1e-4 | 9.8e-4 | 2.0e-4 |

The leading pressure-field error is the `O(h²)` smoothing of the kernel gradient, about 2 % of the
pressure amplitude at `N = 100`. The center pressure is a Shepard average over the kernel support,
whose smoothing largely cancels that error; a quadratic moving-least-squares probe gives `8.7e-3`,
`2.1e-3` and `9.6e-4` at `Re = 1000` for `N = 100`, `200` and `400`. At high Reynolds number the
center pressure error levels off near `8e-4`. The initial packing rearranges near `t U₀/L = 0.15`
and emits box-scale sound of about that size, which decays more slowly at higher resolution.

Relative to the previous default (equal masses, a nearly Cartesian packing, short-range
regularization, `CFL = 0.2`), the errors at `Re = 1000`, `N = 100` fell from `3.0e-3` to `2.5e-5`
(kinetic energy), `8.1e-3` to `2.1e-3` (center pressure) and `8.4e-3` to `6.7e-4` (velocity). On an
RTX A1000 Laptop GPU the solver time fell from 8.1 s to 2.1 s at `N = 100` and from 48.9 s to 9.7 s
at `N = 200`.

What matters for this accuracy:

- **Closed-domain volume (`SPH_CP_VOLUME`).** The SPH continuity equation does not conserve the total
  particle volume, and in a periodic box `c₀²` amplifies that drift into a mean-pressure error
  that does not converge. A uniform density rate restores the initial volume.
- **Equal initial volumes (`SPH_CP_EQUAL_VOLUMES`).** The initial density varies by `O(Ma²)` over evenly
  spaced particles. Equal masses would give volumes `m₀/ρᵢ` that do not tile the box.
- **Disordered packing (`SPH_LATTICE_JITTER`, `SPH_RELAX_ITERATIONS`).** A nearly Cartesian lattice
  collapses everywhere at once near `t U₀/L = 0.15`, at `N = 100` and `200` alike, and the
  pressure pulse rings through the box.
- **Acoustic damping (`SPH_CP_BULK`).** Bulk viscosity acts as a direct pair force, so sound of
  wavenumber `k` decays at the continuum rate `α c₀ h k² / 2`. Without it the center-pressure error
  at `Re = 1000`, `N = 100` is `6.5e-3`.
- **Equation of state.** The analytical solution assumes a linear equation of state. The Tait
  equation of the solver lowers the exact mean pressure by `3/16 Ma² (1 - F⁴)`, with
  `F = exp(-8π²t/Re)`; the reference includes this term.

To compare density-diffusion or shifting models, set `SPH_DENSITY_DIFFUSION`
(`"antuono"` by default, `"zero"`, `"linear"`, `"fourtakas"`, `"complex"`) or
`SPH_CP_SHIFT_MODE` (`"conservative_ale"` by default, `"transport_velocity"`,
`"wall_tangential"`, `"isotropic"`).

## I-SPH accuracy

The classic Chorin projection is first order in time. Because the projection is orthogonal, it
removes `Δt²|∇p/ρ|²` of kinetic energy every step. In the Taylor-Green vortex this acts as a
numerical viscosity of about `U₀²Δt/8`: `1.25e-4` predicted against `1.32e-4` measured at the
default `Δt ≈ 1e-3`. That is larger than the physical viscosity at `Re = 1000`. Lowering the PCG
tolerance, packing differently or renormalizing the kernel gradient barely changes it. Halving `Δt`
halves it.

The balanced projection puts `θ pⁿ` with `θ = ½` into the predictor and solves for the increment,
`pⁿ⁺¹ = ½pⁿ + δp`. The explicit pressure gradient adds `θ²Δt²|∇p|²` of energy and the projection
removes `(1 - θ)²Δt²|∇p|²`, so the leading error cancels. Particles move with
`(vⁿ + v*)/2`, which mainly improves the center pressure. The full incremental scheme (`θ = 1`)
gains energy instead. The cost per step is unchanged.

Errors at `N = 100` with the default adaptive `Δt`, using the same scaling as above (field columns
are at the final time):

| Re | Projection | Kinetic energy | Center pressure | Velocity field | Pressure field |
|---:|---|---:|---:|---:|---:|
| 100 | Chorin | 3.0e-4 | – | 1.2e-4 | – |
| 100 | balanced | 3.1e-4 | 1.2e-3 | 7.7e-4 | 6.9e-4 |
| 1000 | Chorin | 3.4e-3 | 5.8e-3 | 6.1e-3 | – |
| 1000 | balanced | 6.3e-5 | 9.3e-4 | 2.0e-4 | 3.6e-3 |
| Inf | Chorin | 4.5e-3 | 7.7e-3 | 1.1e-2 | – |
| Inf | balanced | 2.5e-4 | 1.1e-3 | 8.3e-3 | 5.6e-3 |

Chorin looks accurate at `Re = 100` only because two errors cancel: the laminar viscous operator
under-predicts the viscosity by about 0.5 % at `N = 100`, while the projection adds numerical viscosity.
With the balanced projection the remaining `Re = 100` error is that `O(h²)` viscous operator. At
`N = 200` the kinetic-energy error falls to `9.0e-5` and the velocity error to `2.3e-4`.

In inviscid runs with fixed time steps, the final energy loss with Chorin is `1.48e-2`, `7.7e-3` and
`4.0e-3` at `Δt = 2e-3`, `1e-3` and `5e-4`. The balanced projection gives `6.5e-4`, `3.9e-4` and
`2.5e-4`, so the part that depends on `Δt` is about 28 times smaller. With `θ = ½` the
particle pressure carries high-frequency noise that the gradient cannot see, and that noise decays
by a factor `θ` per step. This is why the balanced pressure-field error is larger than its velocity error.

## Key settings in `TaylorGreenVortex.jl`

- `SPH_RE` (`1000.0` default): Reynolds number (try `100.0`, or `Inf` for inviscid).
- `SPH_N` (`100` default): particles per side on `[0, 1]²` (`dx = 1 / N`).
- `SPH_DURATION` (`1.5` default): physical simulation time in seconds.
- `TGV_OPEN_PARAVIEW`: set `"false"` to skip opening the interactive viewer.

### WCSPH & `ConservativePressure` settings

- `SPH_MA` (`0.1` default): Mach number `U₀ / c₀` (try `0.2` or `0.3`).
- `SPH_DENSITY_DIFFUSION`: density diffusion model — `"antuono"` (default for WCSPH), `"zero"` (`ZeroDensityDiffusion()`, default for I-SPH), `"linear"` (`ZeroGravityLinearDensityDiffusion()`), `"fourtakas"`, or `"complex"`.
- `SPH_CONSERVATIVE_PRESSURE` (`"0"` default): set `"1"` to enable periodic `ConservativePressure` (defaults to `SymplecticTimeStepping()`, `NoShifting`, `SPH_CP_SHIFT_MODE = "conservative_ale"`, `SPH_CP_SHIFT_COEFF = 0.001`, `SPH_CP_FLOW_COEFF = 16.0`, `SPH_CP_REG = 0.0`, `SPH_CP_BULK = 0.5`, `SPH_CP_VOLUME = 1.0`, `SPH_CP_EQUAL_VOLUMES = 1`, `SPH_CP_VEL_FILTER = 0.10`, `SPH_CP_VISC = 0.0`).
- `SPH_CFL`: CFL number (default `0.4` with `ConservativePressure`, which stays stable up to `0.5`; `0.2` otherwise). Results at `N = 100` do not depend on it between `0.2` and `0.5`.
- `SPH_TORUS_SEARCH` (`"1"` default with `ConservativePressure`): search the periodic box directly in fused `Float32` passes (`GPUPeriodicImages = false`). `"0"` builds periodic image particles in `Float64` positions; it gives the same errors and is about 2.5 times slower per step.
- `SPH_STEPPING`: override time stepper (`"symplectic"` or `"rk4"`). RK4 does not support the advecting shifting modes `conservative_ale` and `transport_velocity`.
- `SPH_NO_SHIFTING` / `SPH_TIC`: override `ConsistentShifting` and tensile instability control.
- `ConsistentShifting(0.5; strength = 8.0, repulsion = 0.2, free_surface = false)` + `GPUTensileInstabilityControl = true` + `SPH_RELAX_ITERATIONS = 150`: Sun et al. (2019) consistent ALE shifting paired with periodic Colagrossi et al. (2012) initial particle packing keeps particle spacing isotropic across the hyperbolic stagnation points in standard WCSPH mode.
- `OutputTimes = 0.005`: resolves the $T_{\text{ac}} = 0.50$ and $T_{\text{ac}} = 1/\sqrt{2}$ standing acoustic modes without temporal aliasing.

## References

- Sun, P. N., Pilloton, C., Antuono, M., & Colagrossi, A. (2023). *Inclusion of an acoustic damper term in weakly-compressible SPH models*. Journal of Computational Physics, 483, 112056. https://doi.org/10.1016/j.jcp.2023.112056
- Colagrossi, A., Bouscasse, B., Antuono, M., & Marrone, S. (2012). *Particle packing algorithm for SPH schemes*. Computer Physics Communications, 183(8), 1641–1653. https://doi.org/10.1016/j.cpc.2012.02.032
- Antuono, M., & Marrone, S. (2024). *Weakly Compressible Approximation of the Taylor–Green Vortex Solution*. Studies in Applied Mathematics, 153(4), e12792. https://doi.org/10.1111/sapm.12792
- Antuono, M., Colagrossi, A., Marrone, S., & Molteni, D. (2010). *Free-surface flows solved by means of SPH schemes with numerical diffusive terms*. Computer Physics Communications, 181(3), 532–549. https://doi.org/10.1016/j.cpc.2009.11.002
- Antuono, M., Colagrossi, A., & Marrone, S. (2012). *Numerical diffusive terms in weakly-compressible SPH schemes*. Computer Physics Communications, 183(12), 2570–2580. https://doi.org/10.1016/j.cpc.2012.07.006
- Sun, P. N., Colagrossi, A., Marrone, S., Antuono, M., & Zhang, A.-M. (2019). *A consistent approach to particle shifting in the $\delta$-Plus-SPH model*. Computer Methods in Applied Mechanics and Engineering, 348, 912–934. https://doi.org/10.1016/j.cma.2019.01.045

