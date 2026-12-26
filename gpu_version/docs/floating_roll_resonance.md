# Floating-Body Roll Resonance & `SalihBC` Physics Note (`FloatingWavesPiston2D`)

![Floating-body GM / T_roll resonance schematic and SalihBC verification](./images/floating_roll_resonance.svg)

## Why Surge & Heave Match Experiment While Roll ($\theta$) Depends on $GM$ / $T_{\text{roll}}$ Resonance

On the 2D regular-wave floating box benchmark ([FloatingWavesPiston2d.jl](../example/WCSPH/FloatingWavesPiston2d.jl), Ren et al. 2015 / DualSPHysics `CaseFloatingWavesVal2`: `0.30 × 0.20 m` box, $\rho = 500\text{ kg/m}^3$, draft $d = 0.10\text{ m}$, $H = 0.10\text{ m}$, $T_{\text{wave}} = 1.20\text{ s}$):

1. **`SalihBC` fixes for floating structures** (commits `ccbec81d`, `e68f4f3e`):
   - **Atmospheric free-surface pressure floor** ([SalihBC.jl](../src/SalihBC.jl)): clamps sub-atmospheric hydrostatic extrapolation (`p_raw < 0` when `g · mnum < 0`) to `p_atm = 0` on dry/above-waterline hull particles and rejects grazing `V₀ * wsum <= 1e-5` lever-arm singularities, while preserving submerged negative wakes (`g = 0`).
   - **Exact Newton's 3rd Law** ([GPUKernels.jl](../src/GPUKernels.jl), [GPUConservativePressure.jl](../src/GPUConservativePressure.jl)): excludes `Floating` pairs from one-sided `salih_anti_stick_accel`, aligns `p_bulk` gating in `_cp_solver_floating_reaction_kernel!`, and uses physical relative velocity `vᵢⱼ` (not mirrored no-slip `tangent_velocity`) for radial shock-capturing `ArtificialViscosity`.
   - With `SalihBC` + `LaminarSPS(ν = 1e-6)` and exact box mass/inertia (`30.0 kg/m`, `I = M(W² + H²)/12`), **Surge/Drift RMSE drops to `19.3 mm` (`3.7×` better than `NoMDBC`'s `71.7 mm`)** and **mean heave hits `+3.5 mm` vs Ren et al.'s `+3.4 mm`**.

2. **Why `NoMDBC` (DBC) rolls `-19.4°` while `SimpleMDBC`, `UpdatedMDBC`, and `SalihBC` roll `-11°` to `-12°` at homogeneous `CoG`:**
   - For a homogeneous `0.30 × 0.20 m` box at $d = 0.10\text{ m}$ draft, the metacentric height is a small difference of two large numbers:
     $$\mathrm{GM} = \mathrm{BM} - \mathrm{BG} = \frac{W^2}{12 d} - (K_G - K_B) = 0.075 - 0.050 = 0.025\text{ m}$$
   - Including ~35% hydrodynamic rotational added inertia ($I_{\text{wet}} \approx 1.35 I$), the true wet natural roll period is:
     $$T_{\text{roll}} = 2\pi\sqrt{\frac{I_{\text{wet}}}{M g\,\mathrm{GM}}} \approx 1.53\text{ s}$$
   - Calm-water free-roll decay tests (`+15°` initial tilt, `dx = 0.01 m`) confirm:
     | Boundary Condition | 1st Trough | 2nd Peak | Wet $T_{\text{roll}}$ | $T_{\text{roll}} / T_{\text{wave}}$ |
     | --- | ---: | ---: | ---: | ---: |
     | `SimpleMDBC` (analytic ghosts) | `-9.41°` | `+5.91°` | `1.520 s` | `1.27` (off resonance) |
     | `SalihBC` (zero ghosts) | `-9.81°` | `+6.37°` | `1.560 s` | `1.30` (off resonance) |
     | `UpdatedMDBC` (analytic ghosts) | `-8.53°` | `+5.05°` | `1.600 s` | `1.33` (off resonance) |
     | `NoMDBC` (DBC — `~1.5 dx` gap) | `-3.57°` | `+4.55°` | **`1.240 s`** | **`1.03` (accidental resonance!)** |
   - `NoMDBC`'s unphysical `~1.5 dx` boundary gap inflates the effective waterline beam $W_{\text{eff}}$, raising $\mathrm{GM}$ by ~`+50%` and artificially shifting $T_{\text{roll}}$ from `1.53 s` down to `1.24 s` — dead on resonance with $T_{\text{wave}} = 1.20\text{ s}$.

3. **Direct verification via CoG shift under `SalihBC + LaminarSPS(1e-6)` (`dx = 0.01 m`, `T = 10.5 s`):**
   Lowering the box CoG by `15 mm` (representative of bottom ballast in a laboratory box) increases $\mathrm{GM}$ from `0.025 → 0.040 m`, shifting $T_{\text{roll}} \to 1.21\text{ s} \approx T_{\text{wave}}$ and reproducing the exact textbook resonance peak while surge and heave remain invariant:
   | CoG Shift $\Delta z_{\text{CoG}}$ | $\mathrm{GM}$ | $T_{\text{roll}}$ | $T_{\text{roll}} / T_{\text{wave}}$ | Roll Range | Roll p2p |
   | ---: | ---: | ---: | ---: | --- | ---: |
   | `0.0 mm` (solid block) | `0.025 m` | `1.53 s` | `1.28` | `[-14.7°, +14.2°]` | `28.9°` |
   | `-10.0 mm` | `0.035 m` | `1.30 s` | `1.08` | `[-16.7°, +16.6°]` | `33.3°` |
   | **`-15.0 mm` (resonance)** | **`0.040 m`** | **`1.21 s`** | **`1.01`** | **`[-18.3°, +17.2°]`** | **`35.5°`** |
   | `-20.0 mm` (past resonance) | `0.045 m` | `1.14 s` | `0.95` | `[-17.7°, +15.8°]` | `33.5°` |
