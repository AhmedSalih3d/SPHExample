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

From the repository root with an NVIDIA GPU, run either mode in PowerShell:

```powershell
$env:SPH_ISPH = "true"  # Set to "false" for the original SPHERIC Test 22 RK4 WCSPH case
julia --project=gpu_version "gpu_version/validation cases/spheric_test_22/TaylorGreenVortex.jl"
```

To compare `AntuonoDensityDiffusion()` vs `ZeroDensityDiffusion()` (with either
standard WCSPH or `ConservativePressure`):

```powershell
$env:SPH_ISPH = "false"
$env:SPH_CONSERVATIVE_PRESSURE = "1"
$env:SPH_CP_SHIFT_MODE = "wall_tangential"   # or "transport_velocity", "conservative_ale", "isotropic"
$env:SPH_DENSITY_DIFFUSION = "zero"          # or "antuono" (default), "linear", "fourtakas", "complex"
$env:TGV_OPEN_PARAVIEW = "false"
julia --project=gpu_version "gpu_version/validation cases/spheric_test_22/TaylorGreenVortex.jl"
```

## Key settings in `TaylorGreenVortex.jl`

- `SPH_RE` (`100.0` default): Reynolds number (try `1000.0` or `Inf` for inviscid).
- `SPH_N` (`100` default): particles per side on `[0, 1]²` (`dx = 1 / N`).
- `SPH_DURATION` (`1.5` default): physical simulation time in seconds.
- `TGV_OPEN_PARAVIEW`: set `"false"` to skip opening the interactive viewer.

### WCSPH & `ConservativePressure` settings

- `SPH_MA` (`0.1` default): Mach number `U₀ / c₀` (try `0.2` or `0.3`).
- `SPH_DENSITY_DIFFUSION`: density diffusion model — `"antuono"` (default for WCSPH), `"zero"` (`ZeroDensityDiffusion()`, default for I-SPH), `"linear"` (`ZeroGravityLinearDensityDiffusion()`), `"fourtakas"`, or `"complex"`.
- `SPH_CONSERVATIVE_PRESSURE` (`"0"` default): set `"1"` to enable periodic `ConservativePressure` (defaults to `SymplecticTimeStepping()`, `NoShifting`, `SPH_CP_SHIFT_MODE = "conservative_ale"`, `SPH_CP_SHIFT_COEFF = 0.001`, `SPH_CP_FLOW_COEFF = 16.0`, `SPH_CP_REG = 0.005`, `SPH_CP_REG_DAMP = 0.0`, `SPH_CP_VEL_FILTER = 0.10`, `SPH_CP_VISC = 0.0`).
- `SPH_STEPPING`: override time stepper (`"symplectic"` or `"rk4"`).
- `SPH_NO_SHIFTING` / `SPH_TIC`: override `ConsistentShifting` and tensile instability control.
- `ConsistentShifting(0.5; strength = 8.0, repulsion = 0.2, free_surface = false)` + `GPUTensileInstabilityControl = true` + `relax_iterations = 15`: Sun et al. (2019) consistent ALE shifting paired with periodic Colagrossi et al. (2012) initial particle packing keeps particle spacing isotropic across the hyperbolic stagnation points in standard WCSPH mode.
- `OutputTimes = 0.005`: resolves the $T_{\text{ac}} = 0.50$ and $T_{\text{ac}} = 1/\sqrt{2}$ standing acoustic modes without temporal aliasing.

## References

- Antuono, M., & Marrone, S. (2024). *Weakly Compressible Approximation of the Taylor–Green Vortex Solution*. Studies in Applied Mathematics, 153(4), e12792. https://doi.org/10.1111/sapm.12792
- Antuono, M., Colagrossi, A., Marrone, S., & Molteni, D. (2010). *Free-surface flows solved by means of SPH schemes with numerical diffusive terms*. Computer Physics Communications, 181(3), 532–549. https://doi.org/10.1016/j.cpc.2009.11.002
- Antuono, M., Colagrossi, A., & Marrone, S. (2012). *Numerical diffusive terms in weakly-compressible SPH schemes*. Computer Physics Communications, 183(12), 2570–2580. https://doi.org/10.1016/j.cpc.2012.07.006
- Sun, P. N., Colagrossi, A., Marrone, S., Antuono, M., & Zhang, A.-M. (2019). *A consistent approach to particle shifting in the $\delta$-Plus-SPH model*. Computer Methods in Applied Mechanics and Engineering, 348, 912–934. https://doi.org/10.1016/j.cma.2019.01.045

