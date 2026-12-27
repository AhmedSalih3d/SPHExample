# Dual-GPU simulation in SPHExampleGPU

`SPHExampleGPU` advances any 2D or 3D SPH simulation across two NVIDIA GPUs
via spatial domain decomposition (or coarse/fine split for two-domain
`VariableResolution`). Splitting a case across two devices doubles aggregate
VRAM capacity for large 3D simulations and accelerates compute-heavy cases once
particle count and interface geometry amortize halo transfer and synchronization
overhead.

## Quick start (one line to enable)

### 1. Pass `SimDualGPU = true` (or `:auto`) to `RunSimulation`

`DualGPU` is an alias for `DualGPUConfig`, and `RunSimulation` accepts concise
shorthands directly — or you can set `GPUDualGPU` on `SimulationMetaData`:

```julia
using SPHExampleGPU

# Simplest: run across GPUs (0, 1) with automatic axis selection & load balancing
result = RunSimulation(; ..., SimDualGPU = true)

# Portable scripts: use 2 GPUs if >= 2 are visible, else fall back cleanly to 1 GPU
result = RunSimulation(; ..., SimDualGPU = :auto)

# Test/validate the full dual-rank pipeline on a single-GPU laptop/workstation
result = RunSimulation(; ..., SimDualGPU = :virtual)   # equivalent to (0, 0)

# Pick explicit device ordinals or customize split axis / cut / tuning
result = RunSimulation(; ..., SimDualGPU = (0, 1))
result = RunSimulation(; ..., SimDualGPU = DualGPU(0, 1; split_axis = :x, rebalance_every = 8))

# Or set once on SimulationMetaData (SimDualGPU = false still overrides it off)
SimMetaData = SimulationMetaData{3, Float32}(; ..., GPUDualGPU = :auto)

# Quick boolean check and device/link discovery:
dual_gpu_available()                                   # true when >= 2 CUDA GPUs are visible
dual_gpu_devices()                                     # VRAM, compute capabilities, P2P matrix
benchmark_dual_gpu_link(; bytes = 16 * 1024^2, rounds = 5)
```

### 2. Full configuration options (`DualGPU` / `DualGPUConfig`)

```julia
dual = DualGPU(;
    devices = nothing,             # auto-selects (0, 1); pass (0, 0) or DualGPU(:virtual) on 1 GPU
    split_axis = :auto,            # :auto (longest fluid span), :x, :y, or :z
    cut = nothing,                 # optional explicit world coordinate along split_axis
    transfer_mode = :auto,         # :auto (P2P if supported, else portable pinned host staging), :p2p, :host_staged
    overlap_communication = true,  # overlap halo DMA with interior interactions on compute_stream
    rebalance_every = 8,           # whole-cell dynamic load balancing cadence in rebuilds (0 = static)
    rebalance_threshold = 0.08,    # fractional owned-fluid imbalance triggering a cut shift
    halo_skin_factor = 1.5,        # skin width in multiples of h so halo stays static between rebuilds
    capacity_headroom = 1.25,      # initial per-GPU buffer headroom for migration growth
    dt_sync_every = 1,             # global dt/rebuild sync cadence in steps (1 = exact parity, 4-8 = relaxed barrier-free windows)
    dt_sync_margin = 0.95,         # conservative CFL margin applied to locked dt when dt_sync_every > 1
    zero_copy_stats = true,        # use MEMHOSTALLOC_DEVICEMAP mapped pinned host memory for 24B stats exchange
    fallback_single_gpu = false,   # true in DualGPU(:auto): fall back to 1 GPU when < 2 devices exist
    virtual_single_gpu = false,    # true in DualGPU(:virtual): split virtually on device (0, 0)
)

# Per-GPU ownership, halo traffic, migration, rebalancing, and live VRAM breakdown:
result.diagnostics.dual_gpu
```

### 3. Ready-to-run example, benchmark, and regression suite

From the repository root:

```bash
# Run the full Dual-GPU regression suite (runs virtual (0, 0) parity tests across
# all physics modules everywhere, plus real (0, 1) hardware tests when >= 2 GPUs exist)
julia --project=gpu_version gpu_version/test/dual_gpu.jl

# Run the standalone 3D Dual-GPU DamBreak example
julia --project=gpu_version gpu_version/example/DualGPUDamBreak3D.jl

# Run the paired Single-GPU vs Dual-GPU scaling & link benchmark (including Dual-5080 2M-5M+ preset)
julia --project=gpu_version gpu_version/benchmark/dual_gpu.jl --preset=5080 --simtime=0.04 --rounds=3 --compare-dt-sync
julia --project=gpu_version gpu_version/benchmark/dual_gpu.jl --dx=0.015,0.0085,0.005 --simtime=0.05 --rounds=3 --compare-overlap
```

On a single-GPU workstation, pass `--devices=0,0` to `benchmark/dual_gpu.jl` or
`SPH_DUAL_GPU_DEVICES=0,0` to `example/DualGPUDamBreak3D.jl` to exercise the
entire dual-rank decomposition, migration, halo exchange, and output-stitching
pipeline virtually on device 0.

## Architecture & implementation

The Dual-GPU engine is organized into five cohesive modules under `gpu_version/src/`,
with zero-overhead `target_indices = nothing` hooks in [GPUKernels.jl](../src/GPUKernels.jl),
[GPUDualSymplectic.jl](../src/GPUDualSymplectic.jl), and [OpenBoundaries.jl](../src/OpenBoundaries.jl):

- [GPUDualDevice.jl](../src/GPUDualDevice.jl): `DualGPU` / `DualGPUConfig` ergonomics,
  P2P & portable pinned host staging transport, capacity-backed `[owned + halo]` pools,
  static-skin halo exchange, migration & dynamic load balancing, CUDA Graph capture,
  zero-sync multi-step batching, and `SPHCellList.run_dual_gpu`.
- [GPUDualPhysics.jl](../src/GPUDualPhysics.jl): distributed implementations of
  `GPUFixedGrid` + `GPUGridExpansion`, `SimRotation`/`SimMotion` (carried `DualMotionRef`),
  `Floating` + 2D/3D `SimRigidBodyDynamics` (reduced body forces + deterministic contact merge),
  `Periodicity` (`PeriodicBoundary` & 2D/3D `PeriodicBox`), `SimOpenBoundaries`
  (`OpenChannel`, `ImpingingJet`, `SpinningInlet`), `SimDivergenceCleaning`,
  `SimConservativePressure` (distributed Block-PCG, `tau`/`vel_grad`, TVF/ALE, floating
  reactions, and distributed Helmholtz PPE), `GPUTimestepDiagnosticsEvery`,
  `SimOutputClipTimes`, `SimDensityObserver`, and floating/spring CSV logging.
- [GPUDualIntegrators.jl](../src/GPUDualIntegrators.jl): distributed `RK4TimeStepping`
  and `DualSPHysicsSymplectic` time-integration loops.
- [GPUDualISPH.jl](../src/GPUDualISPH.jl): distributed matrix-free PCG ISPH solver with
  `StoreKernelOutput`, Van Kan `pressure_incremental`, geometric/kernel-sum free-surface
  detection, `Periodicity`, `Floating`/`SimRigidBodyDynamics`, `SimOpenBoundaries`,
  `SimRotation`/`SimMotion`, `GPUFixedGrid`, `GPUTimestepDiagnosticsEvery`, and `SimStateSampling`.
- [GPUDualVariableResolution.jl](../src/GPUDualVariableResolution.jl): two-GPU
  `VariableResolution` backend placing the coarse domain on GPU 0 and fine domain on GPU 1
  for both 2-domain WCSPH and 2-domain ISPH (`VRISPH`, with device-compacted interface-zone
  exchange over P2P or persistent portable pinned host staging and reused shadow
  `CellListWorkspace` buffers), and explicit single-device fallback metadata for nested
  hierarchies and body-attached VR.

| Solver concern | Implemented two-GPU design |
| --- | --- |
| Ownership | Splits the domain in the shared shifted coordinate frame (`origin`) at a coarse `H`-cell face `cut` along `split_axis` (`x[axis] < cut` on rank 1, `x[axis] >= cut` on rank 2). Ownership stays fixed during predictor and corrector stages and every global ID is owned by exactly one GPU. |
| Memory layout | Each GPU keeps a single capacity-backed, cell-sorted `[owned + halo]` pool wrapped via zero-allocation `CuVector` views (`_subcu`), avoiding owned/sorted duplication and preserving packed `VelRho`, `VelRhoP`, `Pos4`, `PosCell`, 3D `GPUSparseGrid`, and fluid/wall partitioning. Optional physics fields (`DualParticleRecord` and `HaloBoundaryState`) are parameterized with `Nothing` when unused, adding zero overhead to standard WCSPH. |
| Static-skin halo & overlap | At each cell-list rebuild, halo selection exports owned particles within `H + halo_skin + ghost_ext` of `cut` (walls `H` further with laminar `SalihBC`, so that halo fluid sees its own walls) using deterministic prefix-scan compaction (`scan_int32!`). Between rebuilds, `send_indices` / `recv_indices` remain 1-to-1 aligned via `slot_tag`, and the halo skin trigger uses the exact triangle-inequality closing bound `2 * sum(maxdisp) >= halo_skin_factor * h` (default `halo_skin_factor = 1.5`) so Dual-GPU never rebuilds earlier than Single-GPU's net-displacement trigger. Each GPU uses dedicated non-blocking `compute_stream` and `copy_stream`: strictly interior owned targets (whose entire cell stencil avoids every halo cell) run on `compute_stream` while halo pack, P2P/pinned DMA, and unpack run concurrently on `copy_stream`. |
| Contiguous interior partitioning | At rebuild time, zone-ordered cell grids align strictly interior particles into a single contiguous range (`ContiguousTargets`, zero `target_indices` global loads) and enable `unified_partitioned_interaction_kernel!` for stationary walls: `YMajorCellGrid` makes 3D `:y`-splits 100% contiguous across interior, interface, and halo; `SplitXCellGrid` packs 2D/3D `:x`-split interior columns contiguously into `1:n_int` via 2-piece rows; standard `CellGrid` is natively contiguous for 3D `:z` and 2D `:y`; and 3D `GPUSparseGrid` sorts active Morton bricks by `(zone, morton)` so interior bricks occupy `1:n_int`. |
| Transport & zero-copy stats | Automatically enables bidirectional peer-to-peer DMA (`cuMemcpyPeerAsync`) when `CUDA.can_access_peer` and `enable_peer_access` succeed on both GPUs; otherwise uses reusable portable page-locked host staging (`MEMHOSTALLOC_PORTABLE`) with cross-context `CuEvent` stream waits (`cuStreamWaitEvent`). For the tiny 24-byte global stats exchange, `zero_copy_stats = true` allocates `MEMHOSTALLOC_PORTABLE \| MEMHOSTALLOC_DEVICEMAP` mapped pinned memory (`cuMemHostGetDevicePointer_v2` per context + `threadfence_system()`) so kernels write/read stats directly over PCIe without separate D2H/H2D DMA engine submissions. Optional `dt_sync_every = M` (with `dt_sync_margin = 0.95`) relaxes global `dt`/rebuild syncs to every `M` steps inside K-step batches, eliminating inter-GPU stats barriers on intermediate steps. |
| Migration & dynamic load balancing | At synchronized rebuild boundaries (`dx >= h`, `2 * sum(maxdisp) >= halo_skin_factor * h`, or `ov >= rebuild_skin`), optional whole-cell dynamic load balancing (`rebalance_every > 0`) computes a 1D `H`-cell histogram of owned fluid counts and shifts `cut` toward the heavier GPU before migrating particles that crossed `cut`. |
| mDBC, Updated-mDBC & SalihBC | Owned wall particles occupy compact boundary slots `1:n_owned_ghosts` and halo walls occupy `(n_owned_ghosts + 1):(n_owned_ghosts + n_halo_walls)`. Halo width includes `ghost_ext` (the furthest owned ghost query point past `cut`). For laminar `SalihBC`, each GPU computes `fluid_wall_normals` for its owned and halo fluid. After boundary correction runs on owned walls, corrected halo wall states (`rho`, `wall_normals` for `SalihBC`, and for `ClonedPressureBoundary` also `active`, `velocity`, `tangent_velocity`, `contact_offsets`) are exchanged before fluid interactions. |
| Floating & RigidBodyDynamics | Floating body state is replicated on both GPUs; each rank sums hydrodynamic forces/torques on its owned floating particles, exchanges the tiny `6*nbodies` force buffer, and runs identical body integration and rigid-joint solves. With `RigidContacts`, both ranks scan owned floating particles against `[owned + halo]` solids and deterministically merge the winning contact slots before running identical 2D/3D contact projection. |
| Periodicity | Non-split periodic axes use native rank-local periodic stencils (`local_periodicity`). Split-axis periodicity uses dual-interface halos (interior `cut` + periodic wrap seam via `send_shifts` and `slot_tag2`) and wraps owned particles cleanly across ranks. 3D `PeriodicBox{3}` adds local self-images for the two non-split periodic axes. |
| ConservativePressure | Runs distributed Block-PCG force & continuity projection across both GPUs with halo exchange of `lambda`, `mu`, `p_bulk`, `tau`, `vel_grad`, `shift_vel`, and `pmass` plus global 2-GPU inner products, exact TVF/ALE advection, floating reactions, and distributed Helmholtz PPE (`pressure_projection`). |
| Fusion & CUDA Graphs (`GPUUseGraph`) | Standard WCSPH supports `GPUFusePredictor`, `GPUFuseCorrector`, and per-phase single-stream `CuGraphExec` capture with zero-copy 24-byte on-device stats exchange (`dual_global_finish_kernel!`), running up to `GPUMaxStepsPerSync` consecutive steps with **zero CPU synchronization** between steps. Across cell-list rebuilds, cached `CuGraphExec` handles are patched in-place via `CUDA.update` (`cuGraphExecUpdate`), falling back to `CUDA.instantiate` only when graph topology changes (tracked in `graph_updates` vs `graph_instantiations`). |
| Output & grid export | At each output deadline, owned particles are compacted on both GPUs, unshifted back to world coordinates, stitched into `SimParticles`, and passed directly to `SetupVTKOutput` (single-file or numbered VTKHDF, `SimMeasurements`, `LiveViewer`, floating/spring CSVs, timestep diagnostics CSV). `ExportGridCells` computes the exact occupied-cell union from merged owned positions at edge length `H / GPUCellSubdivision`. |

## Supported physics & automatic fallbacks

All physics modules implemented in `SPHExampleGPU` now run under `DualGPU`:

- **Dimensions & precision:** 2D and 3D; `Float32` and `Float64`; `GPUDoublePosition` (`PosCell`), `GPUOriginShift`, 3D `GPUSparseGrid`, and `GPUFixedGrid` + `GPUGridExpansion`.
- **Time integrators:** `SymplecticTimeStepping`, `SingleNeighborTimeStepping`, `RK4TimeStepping`, `DualSPHysicsSymplectic` (including `respect_stability_limits`), and `ISPHTimeStepping` (including `StoreKernelOutput`, Van Kan `pressure_incremental`, geometric & kernel-sum free-surface detection, and `Adami` wall pressure).
- **Boundary modes:** `NoMDBC`, `SimpleMDBC`, `UpdatedMDBC`, `UpdatedMDBCWithImpedance`, `UpdatedMDBCNoPenetration`, `DBCPlus`, `DBCPlusImpedance`, and `SalihBC`.
- **Constitutive & stabilization models:** all SPH kernels; `ZeroViscosity`, `ArtificialViscosity`, `Laminar`, `LaminarSPS`; all density diffusion models (`ZeroDensityDiffusion`, `LinearDensityDiffusion`, `FourtakasDensityDiffusion`, `AntuonoDensityDiffusion`); `NoShifting`, `PlanarShifting`, `ConsistentShifting`; `GPUTensileInstabilityControl`; `SimDivergenceCleaning`; and `SimConservativePressure` (Block-PCG force/continuity, conservative viscosity, velocity filter, TVF, `:conservative_ale`, floating reactions, and Helmholtz PPE).
- **Bodies, motion & boundaries:** `MotionDetails`, `SimRotation`, `SimMotion`, `Floating` (free, springs/dampers, constraints, `InteractionMass`), 2D & 3D `SimRigidBodyDynamics` (joints, motors, torsions, body springs, `RigidContacts`), `Periodicity` (`PeriodicBoundary` along any axis and 2D/3D `PeriodicBox`), `SimOpenBoundaries` (`OpenChannel`, `ImpingingJet`, `SpinningInlet`), `SimDamping`, `SimExternalForces`, and `VariableResolution`.
- **Output, diagnostics & tooling:** `StoreKernelOutput`, `ExportGridCells`, `SimMeasurements`, `LiveViewer` & Case Builder (`dualGPU = true / "auto" / "virtual"`), `SimRestart`, `GPUTimestepDiagnosticsEvery`, `SimOutputClipTimes`, `SimStateSampling`, `SimDensityObserver`, `GPUFusePredictor`, `GPUFuseCorrector`, `GPUUseGraph`, `GPURadialInteractions`, `GPUCellSubdivision`, `GPUXCellSubdivision`, `GPUPartitionedCellList`, `GPUPackVelRho`, `GPUPackVelRhoP`, `GPUPackPosition`, `GPUSphericalRowClip`, `GPUCacheInteractionFields`, `GPULegacyTimestep`, `GPUClipTimeStepToOutput`, and `GPUDeterministicSort`.
- **Automatic fallbacks (recorded in `result.configuration.fallbacks`):**
  - `GPUSymmetricInteractions` falls back to gather kernels (`interaction_kernel!`).
  - `GPUUseGraph` falls back to direct-batched execution when per-step host reductions or non-graphable modes (`AntuonoDensityDiffusion`, `ConsistentShifting`, `SimConservativePressure`, `SimDivergenceCleaning`, `SimOpenBoundaries`, `Periodicity`, `Floating`, `RK4TimeStepping`, `SimDensityObserver`, or `GPUSyncTimers = true`) are active.
  - `VariableResolution` splits 2-domain WCSPH (`mode = :vr_coarse_fine_split`) and 2-domain ISPH (`mode = :vr_isph_coarse_fine_split`) across `(dev0, dev1)`; nested hierarchies (`child !== nothing`) and body-attached VR (`follow !== nothing`) run cleanly on `dev0` with `mode = :vr_single_device_fallback`.

`SimRestart` is not supported with floating bodies in dual-GPU runs.

## Validation & expected scaling

For an interface of area `A`, volume particle density `n`, and halo width `w = H + halo_skin + ghost_ext`, each stage transfers `A × w × n` packed `HaloStateRecord`s per direction (20 bytes/particle in 2D `Float32`, 28 bytes/particle in 3D `Float32`). Symplectic stepping performs two state exchanges per step (one accepted, one predictor), with migration and cell-list rebuilds amortized over ~15–30 steps. Small cases (e.g. 3,000-particle 2D StillWedge) are latency-bound and are intended for numerical parity validation; large 3D runs (`N >= 250k` to multi-million particles) amortize PCIe latency and showcase both VRAM doubling and overlapped compute scaling.

When benchmarking on dual GPUs, always report both devices, `transfer_mode` (`:p2p` vs `:host_staged`), `peer_access`, precision, particle and wall counts, `total_halo_bytes`, `total_migrated_particles`, `rebalances`, and per-GPU `device_memory_bytes` alongside warmed, alternating paired whole-solver timings (`benchmark/dual_gpu.jl`).

