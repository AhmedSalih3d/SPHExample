module SimulationMetaDataConfiguration
using ..PeriodicBoundaries: AbstractPeriodicBoundary, PeriodicBoundary, PeriodicBox, periodic_min_span
using ..VariableResolutionConfiguration: VariableResolutionConfig

using TimerOutputs

export SimulationMetaData, UpdateMetaData!, ShiftingMode, NoShifting, PlanarShifting, ConsistentShifting,
       KernelOutputMode, NoKernelOutput, StoreKernelOutput,
       MDBCMode, NoMDBC, SimpleMDBC, UpdatedMDBC, UpdatedMDBCWithImpedance, UpdatedMDBCNoPenetration, DBCPlus, DBCPlusImpedance, FreeSlipMDBC, FreeSlipMDBCNoPenetration, SalihBC, ClonedPressureBoundary,
       LogMode, NoLog, StoreLog,
       TimeSteppingMode, SymplecticTimeStepping, SingleNeighborTimeStepping, RK4TimeStepping, DualSPHysicsSymplectic, ISPHTimeStepping,
       OUTPUT_VARIABLES, DEFAULT_OUTPUT_VARIABLES, SLIM_OUTPUT_VARIABLES, resolve_output_variables!, position_float_type, host_position_float_type

# CPU-compatible mode types mirror the CPU package. They select code paths at compile
# time (as type parameters of `SimulationMetaData`) instead of run time flags,
# so that one case definition constructs against both packages.
abstract type ShiftingMode end
struct NoShifting     <: ShiftingMode end
"""
    PlanarShifting([max_displacement_fraction=Inf])

Shift fluid positions using neighbor volumes. A finite fraction caps each
component of the corrector displacement relative to particle spacing.
Use `typeof(PlanarShifting(0.1))` as the metadata shifting type for a 10% cap.
The bare type `PlanarShifting` selects the uncapped default.
"""
struct PlanarShifting{Fraction} <: ShiftingMode end

function PlanarShifting(fraction::Real = Inf)
    limit = Float64(fraction)
    limit >= 0 || throw(ArgumentError("shifting displacement fraction must be nonnegative"))
    return PlanarShifting{limit}()
end

@inline shifting_fraction(::Type{PlanarShifting}) = Inf
@inline shifting_fraction(::Type{PlanarShifting{Fraction}}) where {Fraction} = Fraction
@inline is_planar_shifting(::Val{Mode}) where {Mode} = Mode isa Type && Mode <: PlanarShifting

"""
    ConsistentShifting([max_velocity_fraction=0.5]; strength=2.0, repulsion=0.2, free_surface=true, corrected_pressure=false, ale=true)

Consistent Arbitrary Lagrangian-Eulerian (ALE) particle shifting following
Sun et al. (2019, δ⁺-SPH Eq. 14–21). Fluid particles move with `u + δu` in both
predictor and corrector stages, where
`δuᵢ = -strength * h * u_scale * ∑ⱼ [1 + repulsion * (Wᵢⱼ / W(Δx))⁴] Vⱼ ∇ᵢWᵢⱼ`
with global flow speed `u_scale = max(‖uᵢ‖, U_max)` (staying active even at
hyperbolic stagnation points where `uᵢ = 0`, capped at
`max_velocity_fraction * u_scale` and displacement `0.2 * dx`). When
`free_surface = true` (default), computes the Marrone et al. (2010) / Sun et al.
(2019, Eq. 20–21) renormalization tensor `Bᵢ = ∑ⱼ (-xᵢⱼ) ⊗ ∇ᵢWᵢⱼ Vⱼ` in the same
neighbor pass, projects out the normal component `(I - nᵢ ⊗ nᵢ) δuᵢ` on
free-surface particles (`λ_min(Bᵢ) <= 0.75`, smoothly blended over
`[0.75, 0.90]`), and zeroes shifting on isolated splashes (`λ_min(Bᵢ) <= 0.20`),
while leaving interior fluid particles (`λ_min >= 0.90`) unchanged. Fluid
continuity and momentum include the matching ALE transport fluxes:
`+ρᵢ ∑ (δuᵢ - δuⱼ)·∇Wᵢⱼ Vⱼ + ∑ (ρⱼ δuⱼ + ρᵢ δuᵢ)·∇Wᵢⱼ Vⱼ` and
`+ρᵢ⁻¹ ∑ mⱼ (uⱼ - uᵢ) (δuⱼ·∇Wᵢⱼ)`.
Setting `ale = false` selects Ricci et al. (2024) non-ALE interior Fickian
shifting (`δr = -(0.005 * strength) * h² * ∇C`, capped at
`min(0.1 * dx, 0.01 / |∇C|)`, zeroed for `λ_min < 0.90`, with ALE transport
fluxes omitted) so it composes cleanly with `DivergenceCleaning(gradient = :symmetric)`.
Pair with `GPUTensileInstabilityControl = true` and `BackgroundPressure = 0`
in enclosed or low-pressure flows, or with free-surface flows such as dam breaks
and waves.
Use bare `ConsistentShifting` for defaults (`0.5`, `strength = 2.0`,
`repulsion = 0.2`, `free_surface = true`, `ale = true`), or
`typeof(ConsistentShifting(fraction; strength, repulsion, free_surface, corrected_pressure, ale))` to customize.

Experimental `corrected_pressure=true` uses the inverse shifting moment matrix
on pressure differences for well-supported interior fluid targets (λ_min ≥ 0.90).
With `FreeSlipMDBCNoPenetration`, the wall-normal pressure approaches the symmetric
reaction as wall support increases. Other boundary modes retain the symmetric
reaction at wall-adjacent targets.
This preserves constant pressures but sacrifices pairwise momentum conservation.
It requires free-surface detection. Other targets retain symmetric pressure.
"""
struct ConsistentShifting{Fraction, Strength, Repulsion, FreeSurface, CorrectedPressure, ALE} <: ShiftingMode end

ConsistentShifting{F,S,R,FS}() where {F,S,R,FS} = ConsistentShifting{F,S,R,FS,false,true}()
ConsistentShifting{F,S,R,FS,CP}() where {F,S,R,FS,CP} = ConsistentShifting{F,S,R,FS,CP,true}()

function ConsistentShifting(fraction::Real = 0.5; strength::Real = 2.0, repulsion::Real = 0.2,
                            free_surface::Bool = true, corrected_pressure::Bool = false, ale::Union{Bool, Symbol} = true)
    corrected_pressure && !free_surface && throw(ArgumentError("Corrected pressure requires free_surface=true"))
    (ale isa Bool || ale === :ricci) || throw(ArgumentError("ConsistentShifting ale must be true, false, or :ricci"))
    limit = Float64(fraction)
    coeff = Float64(strength)
    rep   = Float64(repulsion)
    limit >= 0 || throw(ArgumentError("ConsistentShifting velocity fraction must be nonnegative"))
    coeff >= 0 || throw(ArgumentError("ConsistentShifting strength must be nonnegative"))
    rep   >= 0 || throw(ArgumentError("ConsistentShifting repulsion must be nonnegative"))
    return ConsistentShifting{limit, coeff, rep, free_surface, corrected_pressure, ale}()
end

@inline shifting_fraction(::Type{ConsistentShifting}) = 0.5
@inline shifting_fraction(::Type{<:ConsistentShifting{F}}) where {F} = F
@inline shifting_strength(::Type{ConsistentShifting}) = 2.0
@inline shifting_strength(::Type{<:ConsistentShifting{F,S}}) where {F,S} = S
@inline shifting_repulsion(::Type{ConsistentShifting}) = 0.2
@inline shifting_repulsion(::Type{<:ConsistentShifting{F,S,R}}) where {F,S,R} = R
@inline shifting_free_surface(::Type{ConsistentShifting}) = true
@inline shifting_free_surface(::Type{<:ConsistentShifting{F,S,R,FS}}) where {F,S,R,FS} = FS
@inline shifting_ale(::Type{ConsistentShifting}) = true
@inline shifting_ale(::Type{<:ConsistentShifting{F,S,R,FS,CP,A}}) where {F,S,R,FS,CP,A} = A === true || A === :ricci
@inline shifting_ale(::Val{Mode}) where {Mode} = Mode isa Type && Mode <: ConsistentShifting ? shifting_ale(Mode) : false
@inline shifting_ricci(::Type{ConsistentShifting}) = false
@inline shifting_ricci(::Type{<:ConsistentShifting{F,S,R,FS,CP,A}}) where {F,S,R,FS,CP,A} = A === false || A === :ricci
@inline shifting_ricci(::Val{Mode}) where {Mode} = Mode isa Type && Mode <: ConsistentShifting ? shifting_ricci(Mode) : false
@inline corrected_pressure_enabled(::Val) = false
@inline corrected_pressure_enabled(::Val{<:ConsistentShifting{F,S,R,true,true}}) where {F,S,R} = true
@inline is_consistent_shifting(::Val{Mode}) where {Mode} = Mode isa Type && Mode <: ConsistentShifting
@inline is_concentration_shifting(::Val{Mode}) where {Mode} = is_planar_shifting(Val(Mode)) || is_consistent_shifting(Val(Mode))

abstract type KernelOutputMode end
struct NoKernelOutput    <: KernelOutputMode end
struct StoreKernelOutput <: KernelOutputMode end

abstract type MDBCMode end
struct NoMDBC     <: MDBCMode end
struct SimpleMDBC <: MDBCMode end
abstract type ClonedPressureBoundary <: MDBCMode end
"""
The 2024 mDBC update: numerical checks, pressure cloning and mirrored no-slip
velocity. Uniform-resolution 2D/3D runs support free floating bodies and initial
holds, using rigid-body acceleration and rotating ghosts. Planar heave-only
locks are supported. Other constraints, native multibody dynamics and periodic
floating bodies remain unsupported. This mode
does not include the separate geometric no-penetration correction.
"""
struct UpdatedMDBC <: ClonedPressureBoundary end
"""
    DBCPlus

Experimental DBC+ pressure boundary: reconstruct wall pressure from fluid
ghost interpolation with gravity/prescribed-acceleration correction, while
retaining physical DBC wall velocity for continuity and viscosity. Uses the
UpdatedMDBC support/activation checks; requires ghost points and normals.
Wall density is a pressure encoding, not an independently integrated state.
Select as the boundary type parameter of `SimulationMetaData`.
"""
struct DBCPlus <: ClonedPressureBoundary end

"""
    DBCPlusImpedance

Experimental DBC+ variant that adds a linear acoustic pressure response
`rho0 * c0 * max(0, (v_wall - v_ghost) ⋅ n)` for approach along the outward
wall normal. Keeps DBC+ viscosity and ghost support rules. This response is
not a geometric nonpenetration constraint.
"""
struct DBCPlusImpedance <: ClonedPressureBoundary end

"""
    UpdatedMDBCWithImpedance

Experimental UpdatedMDBC mode that adds the DBCPlusImpedance normal
approach pressure while retaining UpdatedMDBC's mirrored tangential
velocity for viscosity. Requires ghost points and normals.
"""
struct UpdatedMDBCWithImpedance <: ClonedPressureBoundary end

"""
    FreeSlipMDBC

mDBC boundary mode matching DualSPHysics `SlipMode = 3 (FREE_SLIP)`:
reconstructs wall pressure from 1st-order MLS ghost interpolation with
gravity/prescribed-acceleration cloning, keeps physical normal wall velocity
for continuity, and sets tangential boundary velocity equal to the fluid ghost
velocity (`v_t,b = v_t,ghost`) for zero tangential viscous shear.
"""
struct FreeSlipMDBC <: ClonedPressureBoundary end

"""
UpdatedMDBC with one-sided normal contact forces near the reflected surface.
Fluid and floating neighbors receive equal and opposite pair forces.
"""
struct UpdatedMDBCNoPenetration <: ClonedPressureBoundary end

"""
    FreeSlipMDBCNoPenetration

Free-slip mDBC with a normal-only contact force near the reflected surface.
A spring responds when a fluid centre comes within half a particle spacing
of the wall. Damping acts on approaching normal velocity. With corrected
pressure, the wall-normal pressure force transitions toward the symmetric
force as wall support increases. Tangential motion remains free slip.
"""
struct FreeSlipMDBCNoPenetration <: ClonedPressureBoundary end

"""
    SalihBC

Geometry-free, layer-resolved cloned-pressure and depth-ratio no-slip boundary
condition requiring **no** precomputed `GhostPoints` or `GhostNormals`.
Reconstructs wall pressure from fluid neighbors via hydrostatic/inertial balance
(`p_b = sum [p_j + rho_j (g - a_b) . (x_b - x_j)] W_bj / sum W_bj`), derives a
smooth outward normal `n_hat = r_bf / |r_bf|` from the kernel-weighted fluid
centroid (avoiding discontinuous 90° corner jumps), and applies bounded per-layer
linear no-slip extrapolation `v_b^visc = v_surf - min(1, d_w / y_f) (v_f - v_surf)_t`
with `d_w = max(0.5 dx, min |x_j - x_b| - 0.5 dx)` and `y_f = max(0.5 dx, |r_bf| - d_w)`.
Works identically in 2D and 3D for `Fixed`, `Moving`, and `Floating` walls.
"""
struct SalihBC <: ClonedPressureBoundary end

const WallContactMDBC = Union{UpdatedMDBCNoPenetration,FreeSlipMDBCNoPenetration}

@inline mirror_wall_viscosity(mode) = mode isa Union{UpdatedMDBC,UpdatedMDBCWithImpedance,UpdatedMDBCNoPenetration}
@inline free_slip_wall_viscosity(mode) = mode isa Union{FreeSlipMDBC,FreeSlipMDBCNoPenetration}
@inline normal_wall_impedance(mode) = mode isa Union{DBCPlusImpedance,UpdatedMDBCWithImpedance}

abstract type LogMode end
struct NoLog    <: LogMode end
struct StoreLog <: LogMode end

abstract type TimeSteppingMode end
struct SymplecticTimeStepping     <: TimeSteppingMode end
struct SingleNeighborTimeStepping <: TimeSteppingMode end
"""
    RK4TimeStepping()

Classical four-stage, fourth-order explicit Runge–Kutta time integrator for
uniform-resolution GPU runs. Supports all uniform-resolution boundary modes
(`NoMDBC`, `SimpleMDBC`, `UpdatedMDBC`, `UpdatedMDBCNoPenetration`, `DBCPlus`),
shifting modes (`NoShifting`, `PlanarShifting`, `ConsistentShifting`),
`GPUTensileInstabilityControl`, `Periodicity` (translated and periodic images),
prescribed motion/rotation (`SimMotion`, `SimRotation`, `MotionDetails`),
2D/3D floating rigid bodies (with constraints and springs), `SimDamping`,
`SimExternalForces`, `SimOpenBoundaries`, and `SimDivergenceCleaning`.
Uses running weighted-sum accumulators (`20` B/particle in 2D
`Float32`, `28` B/particle in 3D `Float32`, `0` B when unused) and executes
inside CUDA graph step batching.
"""
struct RK4TimeStepping            <: TimeSteppingMode end
"""
    DualSPHysicsSymplectic(; cache_periodic_queries = false, ...)

Reference DBC predictor/corrector, pair-based timestep limits and Float64 clock.
For periodic runs, caching image search limits preserves row/pair order and
adds 48 bytes per particle in 2D or 72 in 3D to device support storage. Limits
are refreshed for each evaluated state; nonperiodic runs cannot enable it.
`periodic_images = true` (the default) instead builds dense, cell-sorted originals plus
periodic copies for each force evaluation. Only originals are integrated,
reduced and exported. The period must exceed twice the kernel support radius.
Finite reference domain bounds initialize the source grid when supplied;
otherwise it follows the original particle grid. Selecting query caching uses
the query backend. `periodic_images = false` disables copies for this scheme.
It uses additional device storage and changes neighbor summation order.
`respect_stability_limits = true` prevents the reference minimum-step floor
from increasing a timestep above its computed force/acoustic limit. In uniform
resolution it checks the current predictor and corrector limits, retrying a
trial with a smaller step before committing it. Strict variable-resolution
stepping is rejected because stage retries there are not implemented. The
default retains the reference stepping sequence and floor for reproducibility.
"""
Base.@kwdef struct DualSPHysicsSymplectic <: TimeSteppingMode
    smoothing_length::Float64 = NaN
    sound_speed::Float64 = NaN
    domain_min::NTuple{3,Float64} = (-Inf,-Inf,-Inf)
    domain_max::NTuple{3,Float64} = (Inf,Inf,Inf)
    density_min::Float64 = -Inf
    density_max::Float64 = Inf
    fast_math::Bool = true
    cache_periodic_queries::Bool = false
    periodic_images::Bool = true
    respect_stability_limits::Bool = false
end

"""
    ISPHTimeStepping(; rtol = 1e-3, maxiter = 150, ...)

Matrix-free GPU Incompressible SPH (ISPH) projection time integrator solving the
Pressure Poisson Equation (Cummins & Rudman 1999; Lind et al. 2012; Asai et al.
2012) directly on `GPUCellGrid` via warm-started Jacobi-Preconditioned Conjugate
Gradient (PCG).

Supports 2D and 3D geometries, `Float32` and `Float64`, all SPH kernels and
viscosity models (`ZeroViscosity`, `Laminar`, `MonaghanGingold`,
`ArtificialViscosity`, `LaminarSPS`), gravity, `SimExternalForces`, `SimDamping`,
`SimMotion` / `SimRotation`, `GPUFloating` rigid bodies, `Periodicity`,
`SimOpenBoundaries` (`OpenChannel` 2D/3D and `ImpingingJet` 2D with inlet
injection/recycling, prescribed inlet velocity, Neumann inlet pressure, and
Dirichlet outlet pressure `OutletPressure`), `StoreKernelOutput` (`Kernel` and
`KernelGradient`), `GPUTimestepDiagnosticsEvery` (`<SimulationName>_Timestep.csv`
with ISPH CFL limits and per-step PCG telemetry), `SimulationLogger` and
`SimulationResult.diagnostics.pcg` telemetry, `SimMeasurements` (including direct
PPE pressure probes), VTKHDF output, grid export, ParaView, and LiveViewer.

# Keywords
- `rtol = 1e-3`: Base relative PCG residual tolerance `‖r‖₂ / ‖b‖₂`. The
  single-GPU ISPH driver uses an Eisenstat-Walker-style forcing tolerance,
  relaxing by up to 10× during its first solves or output-clipped substeps and
  returning to `rtol` when the previous relative residual exceeds that cap.
- `maxiter = 150`: Maximum PCG iterations per timestep.
- `gauge = 1e-6`: Small SPD diagonal shift for closed all-Neumann domains.
- `free_surface = false`: Enable Dirichlet `p = 0` free-surface detection
  for open-surface flows (dam breaks, sloshing, waves). Keep `false` for
  closed-tank flows (moving square, cavity).
- `free_surface_detection = :kernel_sum`: Free-surface classifier when
  `free_surface = true`: `:kernel_sum` uses normalized kernel-sum thresholding
  (`∑ Vⱼ Wᵢⱼ < free_surface_threshold`); `:geometric` uses the two-step
  Marrone et al. (2010) / Lind et al. (2012) detector (Step 1: minimum
  eigenvalue `λ_min` of the renormalization matrix `Bᵢ`; Step 2: 45° cone +
  radius-`h` umbrella scan along the renormalized outward normal for candidate
  particles `free_surface_lambda_low < λ_min < free_surface_lambda_high`).
- `free_surface_threshold = 0.75`: Normalized kernel-sum threshold for
  free-surface classification when `free_surface = true` and
  `free_surface_detection = :kernel_sum`.
- `free_surface_lambda_low = 0.20`: Lower `λ_min` threshold for
  `free_surface_detection = :geometric` (particles with `λ_min ≤ λ_low` are
  immediately classified as free-surface droplets/jets).
- `free_surface_lambda_high = 0.75`: Upper `λ_min` threshold for
  `free_surface_detection = :geometric` (particles with `λ_min ≥ λ_high` are
  immediately classified as interior; particles in `(λ_low, λ_high)` undergo
  the geometric cone-umbrella scan).
- `density_invariant = free_surface`: Add Asai et al. (2012) density-error source term
  `-α (ρ₀ - ρ*) / Δt²` to the PPE RHS to prevent long-term volume drift (defaults to
  `true` when `free_surface = true` and `false` for internal flows).
- `density_relaxation = 0.01`: Blending factor `α` when `density_invariant = true`.
- `shifting_strength = 0.5`: Free-surface-safe 2nd-order Lind et al. (2012)
  Fickian shifting coefficient (`δx = -strength * h² ∇C` with clearance-aware
  wall-normal projection near solid boundaries and Taylor velocity remap
  `vᵢ ← vᵢ + (∇vᵢ) ⋅ δxᵢ`; set `0.0` to disable).
- `max_shift_fraction = 0.05`: Maximum shift distance per step in units of `dx`.
- `cfl_convective = 0.1`: Convective CFL (`Δt ≤ cfl_convective * dx / U_max`).
- `cfl_viscous = 0.125`: Viscous CFL (`Δt ≤ cfl_viscous * h² / ν_eff`).
- `cfl_force = 0.25`: Force/gravity CFL (`Δt ≤ cfl_force * sqrt(h / a_max)`).
- `fixed_dt = nothing`: Optional fixed timestep overriding adaptive CFL.
- `max_dt = Inf`: Optional upper cap on adaptive timestep.
- `pressure_gradient = :symmetric`: Pressure gradient operator (`:symmetric`
  uses `pᵢ + pⱼ` for exact Newton's 3rd law; `:difference` uses `pⱼ - pᵢ`).
- `boundary_pressure_bc = :neumann`: Wall pressure condition (`:neumann` sets
  `p_wall = p_fluid`; `:adami` extrapolates fluid pressure plus hydrostatic and
  moving/floating wall-acceleration balance `ρ₀ (g - a_w) ⋅ x_wf` per Adami et
  al. 2012). Viscous wall interactions respect `UpdatedMDBC` (mirrored no-slip
  ghost velocity) and `FreeSlipMDBC` (free-slip zero tangential shear ghost
  velocity) when selected as the metadata boundary mode.
- `preconditioner = :jacobi`: Matrix-free SPD PCG preconditioner (`:jacobi`
  diagonal scaling, `:chebyshev` polynomial preconditioner using the exact
  Gershgorin bound `λ_max ≤ 2`, or `:multigrid` 2-level cell-grid exact
  Galerkin `A_c = Pᵀ A P` preconditioner). Runnable single-GPU case presets
  also accept `:auto`, selecting persistent multigrid PCG when its device and
  geometry requirements are met and standard multigrid otherwise. Uniform
  single-GPU ISPH also
  accepts `:multigrid_additive`, which adds a coarse correction to Jacobi
  instead of applying fine-grid pre- and post-smoothing. Experimental
  `:multigrid_persistent` runs additive PCG within a CUDA cooperative grid
  (partitioned Float32, no periodicity, open boundaries or spherical clipping).
  `:multigrid_threelevel` adds a diagonal Galerkin correction on 2^D-cell
  aggregates of the persistent coarse grid (experimental).
  `:multigrid_complement` subtracts the aggregate component of Jacobi from
  the persistent coarse correction, using current fine-grid diagonal sums.
  `:multigrid_folded` is an experimental 2D persistent mode using a wider
  coarse stencil to halve the Chebyshev sweep count. It can be slower.
  `:multigrid_smoothed` uses the same grid with damped-Jacobi smoothing of
  both transfers, retaining the original coarse operator.
- `mixed_precision = false`: For Float64 single-GPU uniform-grid PPE solves,
  use Float32 PCG defect corrections with Float64 residual checks and a strict
  Float64 fallback if the requested tolerance is not reached. Not supported by
  DualGPU or variable-resolution ISPH.
- `pcg_check_every = 8`: Pipelined PCG convergence-check interval and CUDA
  graph replay chunk size when `GPUUseGraph = true`. Checks convergence/breakdown
  once per chunk instead of synchronizing CPU↔GPU every iteration while
  preserving exact device-side early termination.
- `kernel_gradient_renormalization = false`: Enable Bonet & Lok (1999)
  kernel-gradient renormalization (`∇̃ᵢWᵢⱼ = Lᵢ ∇ᵢWᵢⱼ`, with symmetric
  `Lᵢ = Bᵢ⁻¹`, `Bᵢ = ∑ⱼ Vⱼ (xⱼ - xᵢ) ⊗ ∇ᵢWᵢⱼ`) on the PPE velocity divergence
  and fluid pressure gradient for 1st-order linear-field consistency on
  disordered particles and near walls, falling back smoothly to `Lᵢ = I` when
  `λ_min(Bᵢ) < renormalization_min_eigenvalue`.
- `renormalization_min_eigenvalue = 0.25`: Minimum eigenvalue threshold for
  `Bᵢ` below which Bonet & Lok kernel-gradient renormalization falls back to
  the unrenormalized kernel gradient (`Lᵢ = I`), bounding `‖Lᵢ‖₂ ≤ 1 / λ_min`.
- `pressure_warm_start = :value`: Single-GPU PCG initial-guess strategy
  (`:value` reuses the latest solved pressure `pⁿ` directly in-place for
  full-pressure solves and starts Van Kan incremental solves from zero
  increment with `incremental_guess_is_zero = true`; `:extrapolate` enables
  1st-order linear temporal extrapolation
  `p_guess = pⁿ + (Δtₙ / Δtₙ₋₁) (pⁿ - pⁿ⁻¹)` for full-pressure solves and
  `(Δtₙ / Δtₙ₋₁) δpⁿ⁻¹` for Van Kan solves, clamping free-surface full-pressure
  guesses nonnegative and falling back when particle IDs/types/groups change).
  `:balanced_extrapolate` requires `pressure_incremental = true` and
  `incremental_pressure_weight = 0.5`. It guesses `h + 2r(q - h)` from the
  latest increment `q = pⁿ - 0.5pⁿ⁻¹`, retained pressure `h = 0.5pⁿ`, and
  timestep ratio `r = Δtₙ / Δtₙ₋₁`. This preserves steady pressures under
  changing timesteps and starts from zero without valid history. It is not
  supported by DualGPU or variable-resolution ISPH.
  Experimental `:residual_history` also minimizes the current PPE residual
  successively along the previous pressure (or increment) and its first and
  second differences. `:recycle` additionally uses the previous PCG direction.
  These require fixed-population, partitioned, nonperiodic closed flow without
  a free surface or mixed precision. Both recompute the residual before PCG.
- `pressure_incremental = false`: Enable Van Kan (1986) 2nd-order
  pressure-incremental projection. Includes `-∇pⁿ / ρ₀` in the viscous
  predictor, solves the PPE only for the small pressure increment
  `δp = pⁿ⁺¹ - pⁿ` (starting from zero under `pressure_warm_start = :value`,
  or extrapolating `(Δtₙ / Δtₙ₋₁) δpⁿ⁻¹` after the first solve under
  `:extrapolate`), updates `pⁿ⁺¹ = pⁿ + δp`, and corrects fluid velocities with
  `-∇(δp) / ρ₀` while evaluating wall/floating pressure forces from the full
  `pⁿ⁺¹`.
- `incremental_pressure_weight = 1.0`: Fraction `θ` of `pⁿ` kept in the
  incremental predictor (requires `pressure_incremental = true`). The PPE then
  solves for `δp = pⁿ⁺¹ - θ pⁿ` and sets `pⁿ⁺¹ = θ pⁿ + δp`. The orthogonal
  projection removes `(1 - θ)² Δt² |∇p / ρ₀|²` of kinetic energy per step, while
  the explicit `-θ ∇pⁿ / ρ₀` predictor adds `θ² Δt² |∇p / ρ₀|²`. The
  non-incremental projection (`θ = 0`) therefore dissipates like a viscosity
  `ν ≈ U² Δt / 8` in a Taylor-Green vortex, `θ = 1` gains energy at the same
  rate, and `θ = 0.5` cancels this leading-order error. Pressure modes that
  are invisible to the gradient decay by `θ` per step instead of being solved
  afresh, so particle pressures are noisier than with `θ = 0`. With `θ < 1`
  the increment is about `(1 - θ) pⁿ`, so use `pressure_warm_start =
  :extrapolate`; starting it from zero can more than double the PCG iterations.
- `trapezoidal_predictor = false`: Advance the explicit predictor positions
  with `xⁿ + Δt (vⁿ + v*) / 2` instead of `xⁿ + Δt v*`, which removes the
  first-order position error of the predictor accelerations. Not applied by
  the implicit viscous predictor.
- `predictor_ab2 = false`: Variable-step Adams-Bashforth integration of explicit
  nonpressure acceleration after one Euler startup step (single uniform GPU).
- `batch_steps = false`: Queue consecutive persistent GPU solves between
  skin checks, reading their convergence records together. Requires a
  fixed timestep or a bounded adaptive device timestep.
- `implicit_viscous = false`, `implicit_viscous_theta = 0.5`,
  `implicit_viscous_iters = 4`: Opt-in θ-method implicit viscous predictor for
  `Laminar` viscosity. Scales the explicit fluid viscous acceleration by
  `1 - θ` (keeping gravity, contact, and fluid-on-wall viscous forces at full
  strength) and solves `(I + θ ν Δt (-L)) v* = v_rhs` at `xⁿ` with
  `implicit_viscous_iters` Jacobi sweeps before advancing fluid positions to
  `x* = xⁿ + Δt v*`. For `θ >= 0.5`, skips the explicit `cfl_viscous` timestep
  limit; for `0 < θ < 0.5`, scales the explicit viscous limit by `1 - 2θ`.
- `cache_weights = nothing`, `cache_weights_fp16 = nothing`: Control the
  per-step fluid-only SELL-32 PPE pair-weight cache. `cache_weights = nothing`
  (auto) enables SELL-32 for partitioned 3D `Float32` nonperiodic solves with
  `rtol >= 1e-4` up to `65,535` fluid particles (and on large-L2 GPUs with
  `L2 >= 8 MiB` when the cache fits in half of L2), falling back to neighbor
  row masks otherwise; `cache_weights = false` disables both caches.
  `cache_weights_fp16 = nothing` (auto) stores `h²`-normalized `Float16`
  weights with `Float32` accumulation when `T === Float32` and `rtol >= 1e-4`;
  set `false` to keep `Float32` weights or `true` to force `Float16` weights.
"""
Base.@kwdef struct ISPHTimeStepping <: TimeSteppingMode
    rtol::Float64 = 1e-3
    maxiter::Int = 150
    gauge::Float64 = 1e-6
    free_surface::Bool = false
    free_surface_detection::Symbol = :kernel_sum
    free_surface_threshold::Float64 = 0.75
    free_surface_lambda_low::Float64 = 0.20
    free_surface_lambda_high::Float64 = 0.75
    density_invariant::Bool = free_surface
    density_relaxation::Float64 = 0.01
    shifting_strength::Float64 = 0.5
    max_shift_fraction::Float64 = 0.05
    cfl_convective::Float64 = 0.1
    cfl_viscous::Float64 = 0.125
    cfl_force::Float64 = 0.25
    fixed_dt::Union{Nothing, Float64} = nothing
    max_dt::Float64 = Inf
    pressure_gradient::Symbol = :symmetric
    boundary_pressure_bc::Symbol = :neumann
    preconditioner::Symbol = :jacobi
    mixed_precision::Bool = false
    pcg_check_every::Int = 8
    kernel_gradient_renormalization::Bool = false
    renormalization_min_eigenvalue::Float64 = 0.25
    pressure_warm_start::Symbol = :value
    pressure_incremental::Bool = false
    incremental_pressure_weight::Float64 = 1.0
    trapezoidal_predictor::Bool = false
    batch_steps::Bool = false
    predictor_ab2::Bool = false
    implicit_viscous::Bool = false
    implicit_viscous_theta::Float64 = 0.5
    implicit_viscous_iters::Int = 4
    cache_weights::Union{Nothing, Bool} = nothing
    cache_weights_fp16::Union{Nothing, Bool} = nothing
end

"""
    SimulationMetaData{Dimensions, FloatType, SMode, KMode, BMode, LMode}(; SimulationName, SaveLocation, kwargs...)

Run time meta data of a simulation. Same type parameters, fields and defaults
as the CPU version plus a few GPU specific options (all prefixed `GPU`).

The mode parameters select code paths at compile time:

* `SMode <: ShiftingMode`: `NoShifting` (default), `PlanarShifting`, or a configured `typeof(PlanarShifting(fraction))`
* `KMode <: KernelOutputMode`: `NoKernelOutput` (default) or `StoreKernelOutput`
  (also store the kernel sum and kernel gradient sum of every particle)
* `BMode <: MDBCMode`: `NoMDBC` (default), `SimpleMDBC`, `UpdatedMDBC`, or experimental `DBCPlus`, `DBCPlusImpedance`, or `UpdatedMDBCWithImpedance` (requires
  `ParticleNormalsPath` in `RunSimulation`)
* `LMode <: LogMode`: `NoLog` (default) or `StoreLog`

Trailing mode parameters may be omitted, `SimulationMetaData{D, T}(...)`
selects all defaults. The time stepping scheme is not a type parameter; it is
passed to `RunSimulation` as `SimTimeStepping` and stored in the
`TimeSteppingMode` field.

The accumulated clock (`TotalTime`), simulation end (`SimulationTime`) and
output schedule (`OutputEach`, `OutputTimes`) use Float64 independently of
`FloatType`. `CurrentTimeStep` and particle arithmetic retain `FloatType`.
The keyword constructor and later assignments accept scalar or vector output
times in either precision.

`VariableResolution = VariableResolutionConfig(region; fine_geometry, ...)`
enables two-domain refinement in the normal `RunSimulation` entry point.
The usual geometry, constants and kernel describe the coarse domain; the
configuration supplies the fine geometry and optional fine constants/kernel.
This backend supports 2D NoMDBC or SimpleMDBC, NoShifting and NoKernelOutput.
The usual `SimDensityDiffusion` and `SimViscosity` arguments select GPU-compatible
models for ordinary timestep schemes. `SymplecticTimeStepping()`, `SingleNeighborTimeStepping()` and
`DualSPHysicsSymplectic()` select the integration scheme.
It supports `SimDamping`, normal output fields/names, single-file or numbered
VTKHDF, scalar/vector schedules and `GPUClipTimeStepToOutput`. Graph execution,
batch size, interaction threads, sort determinism and cell limits use the
corresponding metadata fields. Positions use Float64; conservative interaction
arithmetic and synchronous variable-count output are reported in the effective
configuration. Periodic/fixed grids, subdivision other than one,
external forces and measurements are currently unsupported and fail
explicitly. Body-following configurations support moving/floating boundaries.
Use `VariableResolutionConfig(...; child=...)` for a chain of nested boxes;
nested runs require ordinary timestep schemes, a shared floating-body pose
or stationary boxes, and single-file VTKHDF output. `nothing` (the default)
selects the ordinary uniform-resolution path.

`GPUClipTimeStepToOutput = true` clips each adaptive step to the next output
deadline (including `SimulationTime`). Frames then contain the integrated state
at that Float64 deadline, with the timestep converted to `FloatType` for
particle integration, without interpolation. The default `false`
keeps full adaptive steps and writes the first state strictly beyond each
deadline. Clipping changes the integration trajectory and can change the step
count; with it enabled, changing `OutputTimes` can also change the trajectory.

`GPUDoublePosition = true` stores and integrates the particle positions in
`Float64` while velocities, densities, forces and all constants stay in
`FloatType` (the `posdouble` mode of DualSPHysics). The pair loops then read
cell relative positions in `FloatType`, see `GPUCellGrid.PosCell`. Allocate
the host particles with `AllocateDataStructures(SimGeometry, SimMetaData)` so
that they hold `Float64` positions from the input files onwards.

`GPUOriginShift = true` (default) keeps device `Position` and `GhostPoints` in
`Float32` (eliminating `Float64` position arrays and `PosCell` conversions)
while retaining `Float64` host positions on `AllocateDataStructures`: in
`RunSimulation`, the `Float64` domain bounding-box midpoint (or each refinement
box midpoint in `VariableResolution`) is subtracted in `Float64` on upload
before converting to `Float32`, and added back in `Float64` on download, VTKHDF
output, grid-cell export, floating-body output and host measurements. This
recovers `Float32` mantissa precision for domains offset far from `(0, 0, 0)`
wherever the local domain span fits in 24 mantissa bits; set
`GPUDoublePosition = true` when `Float64` position accumulation itself is
required, or `GPUOriginShift = false` for unshifted `Float32` coordinates.
Automatically inactive when `GPUDoublePosition = true`, `FloatType = Float64`,
`GPULegacyTimestep = true`, `DualSPHysicsSymplectic`, or raw device
`SimStateSampling`.

`GPUCompactBuffers = true` omits unused ghost, kernel-output and shifting
buffers (and omits inactive `Cells`, `Kernel`, `KernelGradient`, `GhostPoints`
and `GhostNormals` columns from host `SimParticles` when allocated with
`AllocateDataStructures(SimGeometry, SimMetaData)`), shares position/velocity
predictors with reorder scratch, omits acceleration sorting shadows,
and narrows host and GPU IDs (`Int32`) and group markers (`UInt8`, `UInt16` or
`UInt32`) losslessly when every value fits. The driver
overwrites acceleration before any post-rebuild reader. Fixed predictor entries
are initialized after sorting and not rewritten each step. Boundary density
updates and requested boundary-force calculations are unchanged.
Out-of-range metadata retains its original width. `false` keeps the previous
full host and GPU allocation layout.

`GPUCacheInteractionFields = true` stores reciprocal density and pressure per
particle for reuse by the interaction loops, using an additional
`2 * sizeof(FloatType)` bytes per particle. Cell-relative positions are already
cached when needed; with `GPUCacheInteractionFields = false` (default), both
reciprocal density and pressure are computed on demand from density. The
reciprocal and pressure buffers are shared between evaluated states and
refreshed after density prediction and boundary corrections. This option is
independent of `GPUCompactBuffers`, defaults to `false`, and trades device
memory for fewer neighbor-loop divisions and EOS evaluations; elapsed speed
depends on the case and GPU.
`GPUFusePredictor = true` combines the first symplectic gather and prediction in
stationary nonperiodic `NoMDBC` and `SimpleMDBC` runs with interaction fast math
enabled. The driver keeps predictor caches and cell-relative positions separate
from gather inputs. Prediction inherits interaction fast math and can change
trajectories slightly; set this option to false for the separate predictor and
its smaller scratch use.

`GPUFuseCorrector = true` combines the corrector interaction gather and final
particle integration (`Position`, `Velocity`, `Density`, `Acceleration`,
`PosCells`, `cell_overflow`, and optional next-state caches) for stationary
nonperiodic uniform-grid runs with `GPUInteractionFastMath = true`,
`!GPULegacyTimestep`, `!GPUSymmetricInteractions`, `NoShifting`, and `NoMDBC`,
`SimpleMDBC`, or `ClonedPressureBoundary` (`UpdatedMDBC`, `DBCPlus`, etc.).
Each interaction block reduces squared norms
`max(‖v‖², ‖a‖², ‖xₙ⁺ - x‖², pair_rate)` (avoiding `Inf` under `fastmath` and
eliminating per-particle `sqrt`/division in the timestep reduction), and a
1-block strict-math `finish_kernel!` recovers `dt1 = max_a2 > 0 ? sqrt(h / sqrt(max_a2)) : Inf`,
commits the step, and selects the next timestep. Corrector integration inherits
interaction fast math and can change trajectories slightly. Defaults to `true`.

`GPUSymmetricInteractions = true` opts into a Newton's-3rd-law half-stencil
interaction kernel (`symmetric_interaction_kernel!`) for supported uniform-grid
`Float32` radial runs (`NoMDBC` or `SimpleMDBC`, `NoShifting`, `NoKernelOutput`,
`GPUCellSubdivision = 1`, `position_type === Float32`, nonperiodic, no sparse
grid or auxiliary force/body systems). Each 32-thread warp processes a group of
`P = 4` consecutive cell-sorted particles across `K = 8` neighbor lanes, visits
each pair `(i, j)` with `j > i` once over the upper half-stencil, reduces `j`'s
equal-and-opposite force/continuity updates across the `P` lanes via warp
shuffles, and scatters once per subgroup with relaxed PTX global reductions
(`red.relaxed.gpu.global.add.f32`). Derivatives accumulate into a dedicated
device buffer (`N3LAcc`) that the predictor/final integration kernels zero on
consume, preserving exact `Acceleration` output without extra zeroing launches.
Because atomic scatter order varies, `Float32` rounding is non-deterministic at
machine epsilon. Defaults to `false`; unsupported configurations fall back
automatically to the standard gather kernel.

`GPUTensileInstabilityControl = true` opts into Sun et al. (2018, Eq. 14) Tensile
Instability Control (TIC) for interior fluid target particles in uniform-grid
`SymplecticTimeStepping` and `SingleNeighborTimeStepping` runs. When an interior
fluid target particle (`λ_min(Bᵢ) >= 0.75`) has negative pressure (`Pᵢ < 0`),
the pressure-gradient term switches from `(Pᵢ + Pⱼ)` to `(Pⱼ - Pᵢ)` via the
exact post-loop identity `+(2 Pᵢ / ρᵢ) ∑ Vⱼ ∇ᵢWᵢⱼ`, preventing tensile particle
clumping in low-pressure vortex cores and wakes without requiring a global
`BackgroundPressure`, while automatically suppressing TIC on free-surface
particles (`λ_min(Bᵢ) < 0.75`) and wall targets so free surfaces keep physical
`(Pᵢ + Pⱼ)`. Defaults to `false`; automatically disables
`GPUSymmetricInteractions` (since TIC is not pair-antisymmetric when `Pᵢ` and
`Pⱼ` differ in sign) and rejects `DualSPHysicsSymplectic` and
`VariableResolution`.
With periodic copies, the dense source capacity also holds its own two cache
fields. Capacity is twice the original count, adding another
`4 * sizeof(FloatType)` bytes per original beyond the original-state cache.
The live-buffer report includes these arrays.

`GPURadialInteractions = true` opts into experimental scalar Wendland C2 pair contractions
for supported linear diffusion and built-in viscosity models. Linear diffusion
uses the symmetric reciprocal-density average `(ρᵢ⁻¹ + ρⱼ⁻¹) / 2`, changing
the reference diffusion operator, not just rounding. SPS keeps its original
viscosity arithmetic and pair ordering. Radial artificial viscosity combines
its scalar coefficient with pressure before applying their shared gradient;
this force fusion is always enabled within the radial path and changes rounding.
The default for `GPURadialInteractions` is `false`, preserving
the reference density-diffusion operator. With `GPUInteractionFastMath = true`,
reference artificial viscosity and pressure also share their final gradient
multiplication, independently of radial diffusion. Set interaction fast math
to false to retain separate reference forces. Accuracy and convergence must be validated for the
intended simulation; unsupported models use the reference path.

`GPUScalarSPSViscosity = true` separately opts into a rank-one contraction of
the existing SPS stress tensors. Pair orientation and the closure are unchanged,
but rounding can differ. It defaults to `false` and does not require radial
continuity/diffusion. Other viscosity models retain their existing path.

`GPUPreloadInteractionTypes = true` reuses the already-loaded fluid predicate
for reference `LinearDensityDiffusion`. It preserves the model and pair ordering
but can change compiler fusion/rounding. The default is `true`; set it to `false`
to restore the previous type-loading path. Radial diffusion,
other diffusion models and variable resolution disable it with a reported fallback.
Changing it between output intervals invalidates graphs and refreshes the
carried single-neighbor derivative.

`GPUInteractionAlwaysInline = true` forces helper-function inlining in the
interaction kernel without requesting relaxed floating-point semantics.
`GPUInteractionFastMath = true` enables CUDA fast math in that kernel and its
callees, including custom models: approximate arithmetic, reassociation,
Float32 subnormal flushing and assumptions about NaN/Inf may change results.
Both default to `true`, can be disabled independently, and do not change the compilation of
boundary-correction, integration, reduction or interaction-cache preparation
kernels. Validate accuracy and elapsed solver time for the intended case.
Changing either option between output intervals invalidates captured graphs
and refreshes the carried single-neighbor derivative.

`GPUFixedGrid = true` retains the neighbour-grid bounds from the initial
particle geometry. `GPUGridExpansion` selects which sides may grow, as one
`(negative, positive)` Boolean pair per axis, for example
`((false, false), (false, true))` allows only upward growth in 2D. All sides
are locked by default. Bounds never shrink in this mode; particles crossing
a locked side become permanently `Frozen` at the next batch check, with zero
velocity/acceleration and no SPH interactions. Their IDs, positions, time and
crossed limits are logged, even with `NoLog`. Floating bodies freeze as a whole.
Cell size and particle rebinning are unchanged. Expansion requires `GPUFixedGrid = true`.

`Periodicity = PeriodicBoundary{Dimensions}(axis; min, max, shift)` connects
opposite faces of a physical interval, with an optional transverse translation
when crossing `max`. The default `nothing` disables periodicity. Interactions
and mDBC interpolation include neighbors across the seam. Accepted positions
are wrapped before grid escape checks and output, triggering a reorder when
needed. The periodic axis is exempt from freezing; `GPUGridExpansion` still
controls the other axes, including height changes from `shift`. One periodic
axis is supported, with interval length greater than twice the support radius.
Floating bodies wrap as a whole, keeping all centers, torque arms and hinge
anchors in the same periodic image. Their diameter plus twice the support
radius must fit inside the interval. Fixed boundaries remain stationary.

`GPUTimestepDiagnosticsEvery = N` records the last accepted step's limiting
criterion and stable particle ID every `N` output intervals in
`<SimulationName>_Timestep.csv`. The default `0` disables diagnostics. Positive
values retain integer IDs alongside the existing timestep reduction without
changing its arithmetic. Under `ISPHTimeStepping`, this works directly with the
default `GPULegacyTimestep = false` and records convective, viscous, force and
`max_dt` limits alongside the accepted step's PCG iterations, relative residual
and free-surface particle count. Sampling follows `OutputTimes` and works with
`NoLog`.

`GPUCellSubdivision = R` subdivides the neighbor-search grid isotropically into
cells of edge `H / R` per axis (`1` by default: edge `H` and `(2R+1)^(D-1)`
stencil row ranges). `GPUXCellSubdivision = Rx` (defaulting to `4` when
`GPUCellSubdivision == 1`, and `GPUCellSubdivision` otherwise) subdivides the
contiguous `x` axis into cells of edge `H / Rx` while keeping axes `2..D` at
edge `H / R`. With the default `R = 1, Rx = 4`, the grid keeps only `3` row
ranges in 2D and `9` in 3D (`1` contiguous `jlo:jhi` particle range per row)
while narrowing the scanned x-width from `3H` to `2.25H`. Like
`GPUCellSubdivision > 1`, `Rx > 1` reorders particles into finer x-subcells,
which changes floating-point summation order and the pair orientation of
reference density diffusion; exact CPU reference orientation requires
`GPUCellSubdivision = 1` and `GPUXCellSubdivision = 1`. Exported VTKHDF grid
cells continue to use cubic edge length `H / GPUCellSubdivision`.

`GPUPartitionedCellList = true` (default) partitions reordered particles in
supported uniform-grid simulations (including periodic and open-boundary runs)
into two contiguous cell-sorted blocks: `Fluid` particles (`1:n_fluid`, indexed
by `CellStart`) and boundary / non-fluid particles (`n_fluid+1:N`, indexed by
`WallCellStart`). This allows mDBC ghost interpolation and open-boundary ghost
extrapolation to scan only fluid particles, removes type checks from
fluid–fluid interactions, lets interior fluid particles skip empty wall rows,
and avoids wall–wall or unused wall-target evaluations when `GPUBoundaryForces`
is disabled. For periodic DBC runs with `GPUPeriodicImages = true`, the dense
periodic image workspace is partitioned as well. Set
`GPUPartitionedCellList = false` to retain the single mixed cell-sorted array.

`GPUPackVelRho = true` (default) uses 16-byte packed `(vx, vy, vz, ρ)`
(`VelRho{3, Float32}`) as canonical on-device storage for velocity and density
in supported 3D `Float32` uniform-grid simulations (including periodic and
open-boundary runs). Interaction gathers (and dense periodic-image builds) and
elementwise integration kernels read and write velocity and density in single
128-bit `LDG.E.128` / `STG.E.128` transactions instead of separate velocity and
density accesses, while `GPUParticles.Velocity` and `.Density` expose
zero-allocation component views over `VelRho`. With `GPUCompactBuffers = true`,
predictor state reuses the reorder `VelRho` scratch (eliminating separate `ρₙ⁺`
and shadow `VelRho` buffers, saving 4 bytes/particle relative to
`GPUPackVelRho = false` and 36 bytes/particle relative to shadow packing on
fused 3D DBC). Inactive in 2D or `Float64`. Set `GPUPackVelRho = false` to
store separate `Velocity` and `Density` device arrays.

`GPUPackVelRhoP = true` (default `true` for 2D `Float32` `SalihBC`, opt-in
default `false` otherwise) packs 2D `Float32`
`(vx, vy, ρ, P)` into canonical 16-byte `VelRhoP{2, Float32}` slots (zero
padding waste) for supported nonperiodic 2D `Float32` `NoMDBC` / `SimpleMDBC` /
`SalihBC` simulations. Neighbor gathers read `(vⱼ, ρⱼ, Pⱼ)` in a single 128-bit
`LDG.E.128` transaction without recomputing `EquationOfStateGamma7` inside pair
loops, while predictor/corrector updates write `(vx, vy, ρ, P)` in a single
128-bit `STG.E.128` transaction and `Velocity` / `Density` remain zero-allocation
views. Adds 4 bytes/particle over unpacked 2D `Velocity + Density`.

`GPUPackPosition = true` (opt-in, default `false`) stores 3D `Float32` device
positions (`TP === Float32`, e.g., under `GPUOriginShift = true`) in 16-byte
aligned `Pos4{3, Float32}` slots (`(x, y, z, 0)`) so neighbor gathers, cell-list
reorders, and integration kernels issue single 128-bit `LDG.E.128` / `STG.E.128`
transactions instead of three 32-bit loads/stores straddling cache lines, while
`GPUParticles.Position` exposes a zero-allocation `Pos4PosView`. Inactive in 2D,
`Float64`, or when `GPUDoublePosition = true` (which already uses 16-byte
`PosCell{3, Float32}`). Defaults to `false` because the extra 4 bytes/particle
padding trades `-67%` position load instructions for `+33%` position cache/L2
traffic (`+1.0%` at `R = 1, Rx = 4` vs `-0.7%` to `-1.9%` at `R = 2` / mDBC on
1.5 MiB L2 laptop GPUs); opt in to benchmark on larger-L2 desktop GPUs.

`GPUSphericalRowClip = true` (default) enables exact particle-local spherical
row-range clipping whenever `GPUCellSubdivision >= 2` in supported uniform-grid
nonperiodic, open-boundary, and periodic-image (`GPUPeriodicImages = true`)
runs. Each target particle clips stencil rows and x-subcell ranges against the
support sphere of radius `H` using its cell-relative offset and a live
device-side conservative cell-overflow bound `δ` (zero for freshly binned
periodic images), preserving every accepted neighbor. `GPURebuildSkin = 0.0`
(in units of `H`, default `0.0` = disabled) optionally triggers a cell-list
rebuild once actual particle overflow reaches `GPURebuildSkin * H` while
spherical row clipping or net-displacement rebuild is active (for example
`GPURebuildSkin = 0.04` on large 3D runs to keep `δ <= 0.04H` across long
simulations); `0.0` retains the standard `h` rebuild threshold.

`GPUNetDisplacementRebuild = true` (default) replaces the loose cumulative
`F_DX += 4 * max_i ‖xₙ⁺ - xₙ‖` cell-list rebuild trigger with the live
device-side maximum cell-face overflow bound `2 * δ >= h` (computed in the
existing 8-byte `CellListWorkspace.cell_overflow` buffer across fluid, moving
and floating particles at both predictor and accepted states), avoiding
unnecessary rebuilds in oscillatory, sloshing, wave-tank, periodic, open-boundary
and long 3D flows while keeping `δ` bounded for `GPUSphericalRowClip`.
Automatically disabled when `GPULegacyTimestep = true` (preserving exact legacy
CPU rebuild cadence), or for `DualSPHysicsSymplectic`,
variable-resolution, or density-observer runs. Set `false` to restore the
legacy cumulative `4 * maxdisp` trigger.

`GPUSparseGrid = true` enables a **Sparse 2-Level Brick Grid** with 3D Morton
(Z-order) brick ordering for 3D uniform-grid nonperiodic simulations. Level 1
stores a coarse brick directory of power-of-two `~2H × 2H × 2H` bricks (for
example `8 × 4 × 4 = 128` fine subcells at `R = 2, Rx = 4`, compressing the
directory `128×` so it fits in GPU L2 cache); Level 2 allocates `CellStart` and
`Counts` only for occupied bricks, ordered along a 3D Morton curve for L2
spatial locality while keeping x-subcells contiguous inside each brick. This
eliminates dense empty-air VRAM overhead on sparse 3D domains and splash-prone
flows and pairs directly with `GPUCellSubdivision = 2, GPUXCellSubdivision = 4`
and `GPUSphericalRowClip = true`. Defaults to `false` (dense uniform grid);
inactive in 2D, periodic, variable-resolution, open-boundary, native rigid-body,
`DualSPHysicsSymplectic`, or density-observer runs.
"""
mutable struct SimulationMetaData{Dimensions,
                                  FloatType <: AbstractFloat,
                                  SMode <: ShiftingMode,
                                  KMode <: KernelOutputMode,
                                  BMode <: MDBCMode,
                                  LMode <: LogMode}
    SimulationName::String
    SaveLocation::String
    HourGlass::TimerOutput
    Iteration::Int
    OutputEach::Float64
    OutputTimes::Union{Float64, Vector{Float64}}
    OutputIterationCounter::Int
    StepsTakenForLastOutput::Int
    CurrentTimeStep::FloatType
    TotalTime::Float64
    SimulationTime::Float64
    IndexCounter::Int
    VisualizeInParaview::Bool
    VisualizeInLiveViewer::Bool
    ExportSingleVTKHDF::Bool
    ExportGridCells::Bool
    GridOutputTimes::Union{Nothing, Float64, Vector{Float64}}
    OutputVariables::Vector{String}
    OpenLogFile::Bool
    TimeSteppingMode::TimeSteppingMode
    VariableResolution::Union{Nothing,VariableResolutionConfig}
    # GPU specific options
    GPUSyncTimers::Bool          # synchronize after every phase so the timer output is meaningful
    GPUDeterministicSort::Bool   # sort particles inside each cell for bitwise reproducible runs
    GPUMaxCells::Int             # safety limit for the size of the neighbour grid
    GPUInteractionThreads::Int   # threads per block for the interaction kernels (0 = automatic: 128 for n < 24k, 256 for n >= 24k)
    GPULanesPerParticle::Int     # warp lanes per particle in the force gather (0 = automatic)
    GPUMDBCThreads::Int          # threads per mDBC block (0 = backend default)
    GPUMDBCLanesPerGhost::Int    # warp lanes per ghost owner (0 = backend default)
    GPUShortRowBitWalk::Bool     # enumerate short interaction rows using lane bit sets
    GPUInteractionAlwaysInline::Bool # force inlining only in the interaction kernel
    GPUInteractionFastMath::Bool # relaxed arithmetic only in the interaction kernel
    GPURadialInteractions::Bool  # opt-in scalar Wendland arithmetic and symmetric linear diffusion
    GPUSymmetricInteractions::Bool # opt-in Newton's 3rd law half-stencil warp-subgroup interactions
    GPUTensileInstabilityControl::Bool # opt-in Sun et al. (2018) TIC: use (Pⱼ - Pᵢ) when Pᵢ < 0 on fluid targets
    GPUScalarSPSViscosity::Bool   # separate opt-in rank-one SPS stress arithmetic (changes rounding)
    GPUPreloadInteractionTypes::Bool # reuse reference linear-diffusion type predicates (changes rounding)
    GPUBoundaryForces::Bool      # also evaluate the momentum equation for boundary particles (CPU parity)
    GPUAsyncOutput::Bool         # write output files on a Julia task while the GPU continues
    GPUMaxStepsPerSync::Int      # upper bound on the time steps enqueued between two host read backs
    GPUUseGraph::Bool            # replay the launch sequence of a step as a CUDA graph
    GPUClipTimeStepToOutput::Bool # shorten adaptive steps to land exactly on output deadlines
    GPULegacyTimestep::Bool      # reproduce the old origin-dependent ordinary timestep
    GPUCellSubdivision::Int      # cells per support radius H on axes 2..D (1: edge H, 3^(D-1) rows; 2: edge H/2, 5^(D-1) rows)
    GPUXCellSubdivision::Int     # cells per support radius H along contiguous x-axis (defaults to GPUCellSubdivision)
    GPUPartitionedCellList::Bool # partition reordered particles into fluid and boundary cell-sorted blocks
    GPUPackVelRho::Bool          # pack 3D Float32 (vx, vy, vz, ρ) into 16-byte VelRho for 128-bit gather loads
    GPUPackVelRhoP::Bool         # pack 2D Float32 (vx, vy, ρ, P) into 16-byte VelRhoP for 128-bit gather loads without pair-loop EOS
    GPUPackPosition::Bool        # pack 3D Float32 positions into 16-byte Pos4 for 128-bit LDG.E.128 / STG.E.128
    GPUSphericalRowClip::Bool    # particle-local spherical row-range clipping when GPUCellSubdivision >= 2
    GPURebuildSkin::Float64      # overflow skin (in units of H) triggering rebuild when spherical clipping or net-displacement rebuild is active (0 disables)
    GPUNetDisplacementRebuild::Bool # trigger cell-list rebuilds from live max cell-face overflow (2*δ) instead of cumulative 4*maxdisp
    GPUSparseGrid::Bool          # sparse 2-level Morton-ordered brick grid for 3D uniform-grid nonperiodic runs
    GPUFixedGrid::Bool           # retain initial grid bounds, growing only on explicitly allowed sides
    GPUGridExpansion::NTuple{Dimensions, Tuple{Bool, Bool}} # (negative, positive) growth per axis
    Periodicity::Union{Nothing, AbstractPeriodicBoundary{Dimensions, Float64}}
    GPUDoublePosition::Bool      # integrate positions in Float64 (pair loops use cell relative positions in FloatType)
    GPUOriginShift::Bool         # subtract Float64 domain center on upload and add back on output so device positions stay Float32
    GPUPeriodicCellCoordinates::Bool # opt-in cell-relative arithmetic for periodic force pairs
    GPUPeriodicImages::Bool      # dense periodic force sources for supported DBC runs; false searches all-fluid PeriodicBox cases directly
    GPUCacheInteractionFields::Bool # cache reciprocal density for interaction loops
    GPUFusePredictor::Bool       # fuse stationary DBC prediction into the first symplectic gather
    GPUFuseCorrector::Bool       # fuse stationary final integration and squared-norm reduction into the corrector gather
    GPUCompactBuffers::Bool      # omit unused buffers and narrow GPU-only metadata when lossless
    GPUQuantizedStorage::Bool    # opt-in 16-bit on-GPU VelRho16 + AccRate16 storage for 3D Float32 WCSPH (-24 B/p)
    GPUOutputQueueBytes::Int     # reusable host frames between collector and disk writer
    GPUOutputBufferBytes::Int    # host memory that holds output frames before they are written to the file
    GPUTimestepDiagnosticsEvery::Int # record the timestep limiter every N output intervals (0 disables)
    GPUDualGPU::Any              # false/nothing (single GPU), true, :auto, :virtual, (d0, d1), or DualGPU(...)
end

"""
    position_float_type(SimMetaData) -> Type

Element precision of the particle positions: `Float64` with
`GPUDoublePosition` or reference `DualSPHysicsSymplectic` variable resolution,
otherwise the `FloatType` of the meta data. With `FloatType = Float64` the
option changes nothing.
"""
position_float_type(m::SimulationMetaData{D, T}) where {D, T} =
    (m.GPUDoublePosition || (m.VariableResolution !== nothing && m.TimeSteppingMode isa DualSPHysicsSymplectic)) ? Float64 : T

"""
    host_position_float_type(SimMetaData) -> Type

Element precision of host `Position` and `GhostPoints` allocated by
`AllocateDataStructures`: `Float64` with `GPUDoublePosition`, `GPUOriginShift`,
or variable resolution (so offset world coordinates are not quantized before
subtracting the origin on upload), otherwise `FloatType`.
"""
host_position_float_type(m::SimulationMetaData{D, T}) where {D, T} =
    m.GPUDoublePosition || m.GPUOriginShift || m.VariableResolution !== nothing ? Float64 : T

# Particle fields that can be written to the output files. `Position` is always
# written as the point coordinates and is not listed. `Kernel` and
# `KernelGradient` are only computed with `KMode = StoreKernelOutput`, the mDBC
# ghost data only exists with `SimpleMDBC` or a `ClonedPressureBoundary`; in other modes these
# fields would be written as zeros, so `resolve_output_variables!` drops them.
const OUTPUT_VARIABLES = [
    "Velocity",
    "Density",
    "Pressure",
    "Acceleration",
    "ID",
    "Type",
    "GroupMarker",
    "Kernel",
    "KernelGradient",
    "GhostPoints",
    "GhostNormals",
    "Resolution", "Spacing", "Mass", "Owned", "IsBuffer",
]

# The state and identity of every particle. Diagnostics (`Acceleration`, the
# kernel sums and the ghost data) are opt in through `OutputVariables`.
const DEFAULT_OUTPUT_VARIABLES = [
    "Velocity",
    "Density",
    "Pressure",
    "ID",
    "Type",
    "GroupMarker",
]

# Compact production preset: omits `Density`, `ID`, and `GroupMarker` (~38% less
# PointData per frame while retaining velocity, pressure, and particle type).
const SLIM_OUTPUT_VARIABLES = [
    "Velocity",
    "Pressure",
    "Type",
]

"""
    resolve_output_variables!(SimMetaData) -> Vector{String}

Validate `SimMetaData.OutputVariables` against the mode type parameters and
drop, with a warning, the variables this run never fills with data (the kernel
sums without `StoreKernelOutput`, the ghost data without an mDBC mode). Unknown
names are an error. The trimmed list is stored back into the meta data so that
the writer, the GPU download and the ParaView state file all agree on it.
"""
function resolve_output_variables!(SimMetaData::SimulationMetaData{D, T, SMode, KMode, BMode}) where {D, T, SMode, KMode, BMode}
    requested = SimMetaData.OutputVariables
    SimMetaData.VariableResolution !== nothing ||
        isempty(intersect(requested,["Resolution","Spacing","Mass","Owned","IsBuffer"])) ||
        throw(ArgumentError("resolution output fields require VariableResolution in SimulationMetaData"))
    unknown   = setdiff(requested, OUTPUT_VARIABLES)
    if !isempty(unknown)
        hint = any(in(("ChunkID", "BoundaryBool")), unknown) ?
               " `ChunkID` and `BoundaryBool` are no longer written: the first carried no information " *
               "on the GPU and the second equals `Type != Fluid`." : ""
        error("Unknown output variable(s) $(unknown). Available: $(OUTPUT_VARIABLES)." * hint)
    end
    keep = String[]
    for name in unique(requested)
        if name in ("Kernel", "KernelGradient") && KMode !== StoreKernelOutput
            @warn "Output variable `$name` is only computed with the `StoreKernelOutput` kernel mode and is not written."
        elseif name in ("GhostPoints", "GhostNormals") && (BMode === NoMDBC || BMode === SalihBC)
            @warn "Output variable `$name` only exists with an mDBC boundary mode and is not written."
        else
            push!(keep, name)
        end
    end
    SimMetaData.OutputVariables = keep
    return keep
end

_output_times(::Type{T}, x::Real) where {T} = T(x)
_output_times(::Type{T}, x::AbstractVector) where {T} = Vector{T}(x)
_grid_output_times(::Nothing) = nothing
function _grid_output_times(x::Real)
    v = Float64(x)
    (isfinite(v) && v > 0.0) || throw(ArgumentError("GridOutputTimes interval must be finite and positive, got $x"))
    return v
end
function _grid_output_times(x::AbstractVector)
    v = Vector{Float64}(x)
    all(isfinite, v) || throw(ArgumentError("GridOutputTimes timestamps must be finite"))
    all(>(0.0), diff(v)) || throw(ArgumentError("GridOutputTimes timestamps must be strictly increasing"))
    return v
end

function SimulationMetaData{Dimensions, FloatType, SMode, KMode, BMode, LMode}(;
        SimulationName::String,
        SaveLocation::String,
        HourGlass::TimerOutput                  = TimerOutput(),
        Iteration::Int                          = 0,
        OutputEach                              = 0.02, # seconds
        OutputTimes                             = OutputEach,
        OutputIterationCounter::Int             = 0,
        StepsTakenForLastOutput::Int            = 0,
        CurrentTimeStep                         = 0,
        TotalTime                               = 0,
        SimulationTime                          = 0,
        IndexCounter::Int                       = 0,
        VisualizeInParaview::Bool               = true,
        VisualizeInLiveViewer::Bool             = false,
        ExportSingleVTKHDF::Bool                = true,
        ExportGridCells::Bool                   = false,
        GridOutputTimes                         = nothing,
        OutputVariables::Vector{String}         = copy(DEFAULT_OUTPUT_VARIABLES),
        OpenLogFile::Bool                       = true,
        TimeSteppingMode::TimeSteppingMode      = SingleNeighborTimeStepping(),
        VariableResolution::Union{Nothing,VariableResolutionConfig} = nothing,
        GPUSyncTimers::Bool                     = false,
        GPUDeterministicSort::Bool              = true,
        GPUMaxCells::Int                        = 50_000_000,
        GPUInteractionThreads::Int              = 0,
        GPULanesPerParticle::Int                = 0,
        GPUMDBCThreads::Int                      = 0,
        GPUMDBCLanesPerGhost::Int                = 0,
        GPUShortRowBitWalk::Bool                = false,
        GPUInteractionAlwaysInline::Bool        = true,
        GPUInteractionFastMath::Bool            = true,
        GPURadialInteractions::Bool             = false,
        GPUSymmetricInteractions::Bool          = false,
        GPUTensileInstabilityControl::Bool      = false,
        GPUScalarSPSViscosity::Bool              = false,
        GPUPreloadInteractionTypes::Bool        = true,
        GPUBoundaryForces::Bool                 = true,
        GPUAsyncOutput::Bool                    = true,
        GPUMaxStepsPerSync::Int                 = 32,
        GPUUseGraph::Bool                       = true,
        GPULegacyTimestep::Bool                  = false,
        GPUClipTimeStepToOutput::Bool            = false,
        GPUCellSubdivision::Int                 = 1,
        GPUXCellSubdivision::Int                = max(4, GPUCellSubdivision),
        GPUPartitionedCellList::Bool            = true,
        GPUPackVelRho::Bool                     = true,
        GPUPackVelRhoP::Bool                    = (Dimensions == 2 && FloatType === Float32 && BMode === SalihBC),
        GPUPackPosition::Bool                   = false,
        GPUSphericalRowClip::Bool               = true,
        GPURebuildSkin::Real                    = 0.0,
        GPUNetDisplacementRebuild::Bool         = true,
        GPUSparseGrid::Bool                     = false,
        GPUFixedGrid::Bool                      = false,
        GPUGridExpansion::NTuple{Dimensions, Tuple{Bool, Bool}} = ntuple(_ -> (false, false), Dimensions),
        Periodicity::Union{Nothing, AbstractPeriodicBoundary{Dimensions}} = nothing,
        GPUDoublePosition::Bool                 = false,
        GPUOriginShift::Bool                    = true,
        GPUPeriodicCellCoordinates::Bool        = false,
        GPUPeriodicImages::Bool                 = true,
        GPUCacheInteractionFields::Bool         = false,
        GPUFusePredictor::Bool                  = true,
        GPUFuseCorrector::Bool                  = true,
        GPUCompactBuffers::Bool                 = true,
        GPUQuantizedStorage::Bool               = false,
        GPUOutputQueueBytes::Int                = 256 * 2^20,
        GPUOutputBufferBytes::Int               = 256 * 2^20,
        GPUTimestepDiagnosticsEvery::Int        = 0,
        GPUDualGPU                              = false,
    ) where {Dimensions, FloatType <: AbstractFloat, SMode <: ShiftingMode, KMode <: KernelOutputMode,
             BMode <: MDBCMode, LMode <: LogMode}
    GPUCellSubdivision >= 1 || throw(ArgumentError("GPUCellSubdivision must be at least 1, got $GPUCellSubdivision"))
    GPUXCellSubdivision >= 1 || throw(ArgumentError("GPUXCellSubdivision must be at least 1, got $GPUXCellSubdivision"))
    rebuild_skin = Float64(GPURebuildSkin)
    (isfinite(rebuild_skin) && rebuild_skin >= 0.0) ||
        throw(ArgumentError("GPURebuildSkin must be finite and nonnegative, got $GPURebuildSkin"))
    GPUFixedGrid || !any(sides -> any(sides), GPUGridExpansion) ||
        throw(ArgumentError("GPUGridExpansion requires GPUFixedGrid = true"))
    GPUOutputQueueBytes >= 0 || throw(ArgumentError("GPUOutputQueueBytes must be nonnegative"))
    GPUOutputBufferBytes >= 0 || throw(ArgumentError("GPUOutputBufferBytes must not be negative, got $GPUOutputBufferBytes"))
    GPUTimestepDiagnosticsEvery >= 0 || throw(ArgumentError("GPUTimestepDiagnosticsEvery must be nonnegative"))
    VariableResolution === nothing || Dimensions == 2 || throw(ArgumentError("variable resolution currently supports only 2D"))
    return SimulationMetaData{Dimensions, FloatType, SMode, KMode, BMode, LMode}(
        SimulationName, SaveLocation, HourGlass, Iteration,
        Float64(OutputEach), _output_times(Float64, OutputTimes),
        OutputIterationCounter, StepsTakenForLastOutput,
        FloatType(CurrentTimeStep), Float64(TotalTime), Float64(SimulationTime),
        IndexCounter, VisualizeInParaview, VisualizeInLiveViewer, ExportSingleVTKHDF, ExportGridCells,
        _grid_output_times(GridOutputTimes),
        OutputVariables, OpenLogFile, TimeSteppingMode, VariableResolution,
        GPUSyncTimers, GPUDeterministicSort, GPUMaxCells, GPUInteractionThreads, GPULanesPerParticle,
        GPUMDBCThreads, GPUMDBCLanesPerGhost, GPUShortRowBitWalk,
        GPUInteractionAlwaysInline, GPUInteractionFastMath, GPURadialInteractions, GPUSymmetricInteractions, GPUTensileInstabilityControl, GPUScalarSPSViscosity,
        GPUPreloadInteractionTypes,
        GPUBoundaryForces, GPUAsyncOutput, GPUMaxStepsPerSync, GPUUseGraph, GPUClipTimeStepToOutput,
        GPULegacyTimestep,
        GPUCellSubdivision, GPUXCellSubdivision, GPUPartitionedCellList,
        GPUPackVelRho, GPUPackVelRhoP, GPUPackPosition, GPUSphericalRowClip, rebuild_skin, GPUNetDisplacementRebuild, GPUSparseGrid,
        GPUFixedGrid, GPUGridExpansion, Periodicity,
        GPUDoublePosition, GPUOriginShift, GPUPeriodicCellCoordinates, GPUPeriodicImages, GPUCacheInteractionFields, GPUFusePredictor, GPUFuseCorrector, GPUCompactBuffers, GPUQuantizedStorage, GPUOutputQueueBytes, GPUOutputBufferBytes,
        GPUTimestepDiagnosticsEvery, GPUDualGPU,
    )
end

# Legacy query selection will be deprecated after compatibility
# and trajectory validation; the opt-out remains supported in this release.
function periodic_images_enabled(meta::SimulationMetaData{D,T,S,K,B}, kernel=nothing) where {D,T,S,K,B}
    mode = meta.TimeSteppingMode
    return meta.GPUPeriodicImages && meta.Periodicity !== nothing && B === NoMDBC &&
        !(mode isa ISPHTimeStepping) &&
        (!(mode isa DualSPHysicsSymplectic) || (mode.periodic_images && !mode.cache_periodic_queries)) &&
        (kernel === nothing || periodic_min_span(meta.Periodicity) > 2kernel.H)
end

# `GPUPeriodicImages = false` searches an all-fluid `PeriodicBox` directly
# (`GPUKernels.TorusSearch`), which keeps the fused interaction passes available.
function torus_search_enabled(meta::SimulationMetaData{D,T,S,K,B}, kernel=nothing) where {D,T,S,K,B}
    return !meta.GPUPeriodicImages && meta.Periodicity isa PeriodicBox && B === NoMDBC &&
        S === NoShifting && K === NoKernelOutput && meta.TimeSteppingMode isa SymplecticTimeStepping &&
        position_float_type(meta) === T && meta.GPUPartitionedCellList && !meta.GPUBoundaryForces &&
        !meta.GPUFixedGrid && !meta.GPULegacyTimestep && meta.VariableResolution === nothing &&
        (kernel === nothing || periodic_min_span(meta.Periodicity) > 2kernel.H)
end

# Trailing mode parameters default like in the CPU package.
SimulationMetaData{D,T,S,K,B}(; kwargs...) where {D,T,S<:ShiftingMode,K<:KernelOutputMode,B<:MDBCMode} =
    SimulationMetaData{D,T,S,K,B,NoLog}(; kwargs...)
SimulationMetaData{D,T,S,K}(; kwargs...) where {D,T,S<:ShiftingMode,K<:KernelOutputMode} =
    SimulationMetaData{D,T,S,K,NoMDBC,NoLog}(; kwargs...)
SimulationMetaData{D,T,S}(; kwargs...) where {D,T,S<:ShiftingMode} =
    SimulationMetaData{D,T,S,NoKernelOutput,NoMDBC,NoLog}(; kwargs...)
SimulationMetaData{D,T}(; kwargs...) where {D,T} =
    SimulationMetaData{D,T,NoShifting,NoKernelOutput,NoMDBC,NoLog}(; kwargs...)

# Accept scalar and vector schedules without narrowing the clock precision.
function Base.setproperty!(m::SimulationMetaData{D, T}, name::Symbol, x) where {D, T}
    if name === :OutputTimes
        return setfield!(m, name, _output_times(Float64, x))
    elseif name === :GridOutputTimes
        return setfield!(m, name, _grid_output_times(x))
    elseif name === :GPUCellSubdivision
        v = convert(Int, x)
        v >= 1 || throw(ArgumentError("GPUCellSubdivision must be at least 1, got $v"))
        old_r = getfield(m, :GPUCellSubdivision)
        old_rx = getfield(m, :GPUXCellSubdivision)
        if old_rx == old_r || old_rx == max(4, old_r)
            setfield!(m, :GPUXCellSubdivision, v)
        end
        return setfield!(m, name, v)
    elseif name === :GPUXCellSubdivision
        v = convert(Int, x)
        v >= 1 || throw(ArgumentError("GPUXCellSubdivision must be at least 1, got $v"))
        return setfield!(m, name, v)
    elseif name === :GPURebuildSkin
        v = Float64(x)
        (isfinite(v) && v >= 0.0) || throw(ArgumentError("GPURebuildSkin must be finite and nonnegative, got $x"))
        return setfield!(m, name, v)
    else
        return setfield!(m, name, convert(fieldtype(typeof(m), name), x))
    end
end

function UpdateMetaData!(SimMetaData, dt)
    SimMetaData.Iteration      += 1
    SimMetaData.CurrentTimeStep = dt
    SimMetaData.TotalTime      += dt
    return nothing
end

end
