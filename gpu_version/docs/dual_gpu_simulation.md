# Dual-GPU simulation in SPHExampleGPU

`SPHExampleGPU` supports advancing a single uniform-resolution 2D or 3D SPH
simulation across two NVIDIA GPUs via spatial domain decomposition (`SimDualGPU = DualGPUConfig(...)`).
Splitting a case across two devices doubles aggregate VRAM capacity for large 3D
simulations and accelerates compute-heavy cases once particle count and interface
geometry amortize halo transfer and synchronization overhead.

## Quick start (testing on a Dual-GPU PC)

### 1. Inspect devices & measure bidirectional link bandwidth

```julia
using SPHExampleGPU

# List GPUs, VRAM, compute capabilities, and P2P matrix
dual_gpu_devices()

# Benchmark bidirectional P2P/D2D vs portable pinned host staging (16 MiB)
benchmark_dual_gpu_link(; bytes = 16 * 1024^2, rounds = 5)
```

### 2. Enable Dual-GPU in any `RunSimulation` call

Pass `SimDualGPU = DualGPUConfig(...)` alongside your normal `RunSimulation`
keyword arguments:

```julia
result = RunSimulation(;
    SimGeometry, SimMetaData, SimConstants, SimKernel, SimLogger, SimParticles,
    SimViscosity, SimDensityDiffusion, SimTimeStepping,
    SimDualGPU = DualGPUConfig(;
        devices = nothing,             # auto-selects (0, 1); use (0, 0) on a 1-GPU machine
        split_axis = :auto,            # :auto (longest fluid span), :x, :y, or :z
        cut = nothing,                 # optional explicit world coordinate along split_axis
        transfer_mode = :auto,         # :auto (P2P if supported, else portable pinned host staging), :p2p, :host_staged
        overlap_communication = true,  # overlap halo DMA with interior interactions on compute_stream
        rebalance_every = 8,           # whole-cell dynamic load balancing cadence in rebuilds (0 = static)
        rebalance_threshold = 0.08,    # fractional owned-fluid imbalance triggering a cut shift
        halo_skin_factor = 1.0,        # skin width in multiples of h so halo stays static between rebuilds
        capacity_headroom = 1.25,      # initial per-GPU buffer headroom for migration growth
    ),
)

# Per-GPU ownership, halo traffic, migration, rebalancing, and live VRAM breakdown:
result.diagnostics.dual_gpu
```

### 3. Ready-to-run example, benchmark, and regression suite

From the repository root:

```bash
# Run the full Dual-GPU regression suite (runs virtual (0, 0) tests everywhere,
# plus real (0, 1) hardware tests automatically when >= 2 CUDA devices are present)
julia --project=gpu_version gpu_version/test/dual_gpu.jl

# Run the standalone 3D Dual-GPU DamBreak example
julia --project=gpu_version gpu_version/example/DualGPUDamBreak3D.jl

# Run the paired Single-GPU vs Dual-GPU scaling & link benchmark
julia --project=gpu_version gpu_version/benchmark/dual_gpu.jl --dx=0.015,0.0085,0.005 --simtime=0.05 --rounds=3 --compare-overlap
```

On a single-GPU workstation, pass `--devices=0,0` to `benchmark/dual_gpu.jl` or
`SPH_DUAL_GPU_DEVICES=0,0` to `example/DualGPUDamBreak3D.jl` to exercise the
entire dual-rank decomposition, migration, halo exchange, and output-stitching
pipeline virtually on device 0.

## Architecture & implementation

The implementation lives in [GPUDualDevice.jl](../src/GPUDualDevice.jl) with
minimal, zero-overhead target-subset hooks in [GPUKernels.jl](../src/GPUKernels.jl)
and [GPUStepState.jl](../src/GPUStepState.jl).

| Solver concern | Implemented two-GPU design |
| --- | --- |
| Ownership | Splits the domain in the shared shifted coordinate frame (`origin`) at a coarse `H`-cell face `cut` along `split_axis` (`x[axis] < cut` on rank 1, `x[axis] >= cut` on rank 2). Ownership stays fixed during predictor and corrector stages and every global ID is owned by exactly one GPU. |
| Memory layout | Each GPU keeps a single capacity-backed, cell-sorted `[owned + halo]` pool wrapped via zero-allocation `CuVector` views (`_subcu`), avoiding owned/sorted duplication and preserving packed `VelRho`, `VelRhoP`, `Pos4`, `PosCell`, and fluid/wall partitioning. |
| Static-skin halo & overlap | At each cell-list rebuild, halo selection exports owned particles within `H + halo_skin + ghost_ext` of `cut` using deterministic prefix-scan compaction (`scan_int32!`). Between rebuilds, `send_indices` / `recv_indices` remain 1-to-1 aligned via `slot_tag`. Each GPU uses dedicated non-blocking `compute_stream` and `copy_stream`: strictly interior owned targets (whose entire cell stencil avoids every halo cell) run on `compute_stream` while halo pack, P2P/pinned DMA, and unpack run concurrently on `copy_stream`. |
| Transport | Automatically enables bidirectional peer-to-peer DMA (`cuMemcpyPeerAsync`) when `CUDA.can_access_peer` and `enable_peer_access` succeed on both GPUs; otherwise uses reusable portable page-locked host staging (`CUDA.alloc(CUDA.HostMemory, ..., MEMHOSTALLOC_PORTABLE)`) with cross-context `CuEvent` stream waits (`cuStreamWaitEvent`) so both GPUs pipeline D2H and H2D without CPU stalls. |
| Migration & dynamic load balancing | At synchronized rebuild boundaries (`dx >= h`, `cumulative_d4 >= halo_skin`, or `ov >= rebuild_skin`), optional whole-cell dynamic load balancing (`rebalance_every > 0`) computes a 1D `H`-cell histogram of owned fluid counts and shifts `cut` toward the heavier GPU before migrating particles that crossed `cut`. |
| mDBC & Updated-mDBC | Owned wall particles occupy compact boundary slots `1:n_owned_ghosts` and halo walls occupy `(n_owned_ghosts + 1):(n_owned_ghosts + n_halo_walls)`. Halo width includes `ghost_ext` (the furthest owned ghost query point past `cut`). After `launch_mdbc!` / `launch_updated_mdbc!` runs on owned ghosts, corrected halo wall states (`rho`, and for `ClonedPressureBoundary` also `active`, `velocity`, `tangent_velocity`, `contact_offsets`) are exchanged before fluid interactions. |
| Fusion (`GPUFusePredictor` & `GPUFuseCorrector`) | Fully supported on Dual-GPU using `inplace_targets = Val(true)` and zero-allocation disjoint `fused_partials` subslices per interior/interface launch. Stage 1 fuses half-step prediction directly into the accepted-state gather (`store_acc = Val(false)`), and Stage 2 fuses final integration + squared-norm reduction directly into the corrector gather, followed by a strict-math 1-block `dual_local_stats_squared_kernel!`. |
| CUDA Graphs & zero-sync batching (`GPUUseGraph`) | Each rank maintains its own device-resident `StepState{T}` (`DeviceStep`) and captures single-stream per-phase `CuGraphExec` graphs (`g_pack1/2`, `g_unpack1/2`, `g_int1/2`, `g_s1_compute`, `g_mdbc1/2`, `g_s2_compute_stats_send`, `g_finish`) once per cell-list rebuild. At step end, both GPUs exchange only their 20-byte local reduction summary (`local_stats_dev` ↔ `peer_stats_dev`, via P2P or portable pinned host staging) and run the canonical 1-thread `dual_global_finish_kernel!` identically on both devices, allowing up to `GPUMaxStepsPerSync` consecutive steps to execute back-to-back with **zero CPU synchronization** between steps. |
| Time integration | Both GPUs compute bit-identical `dt`, `time`, `dx`, `cum_d4`, `u_max`, `STOP_REBUILD`, and `STOP_OUTPUT` on-device from the canonically ordered `(rank1_stats, rank2_stats)` pair, matching the single-GPU timestep formula while reading back `StepState` only once per multi-step batch. |
| Output & grid export | At each output deadline, owned particles are compacted on both GPUs, unshifted back to world coordinates, stitched into `SimParticles`, and passed directly to `SetupVTKOutput` (single-file or numbered VTKHDF, `SimMeasurements`, `LiveViewer`). `ExportGridCells` computes the exact occupied-cell union from merged owned positions at edge length `H / GPUCellSubdivision`. |

## Supported modes & current limitations

- **Supported:** 2D and 3D; `Float32` and `Float64`; `GPUDoublePosition` (`PosCell`) and `GPUOriginShift`; `SymplecticTimeStepping` and `SingleNeighborTimeStepping`; `GPUFusePredictor`, `GPUFuseCorrector`, `GPUUseGraph` (per-phase single-stream CUDA Graph capture & multi-step zero-sync batching up to `GPUMaxStepsPerSync`); `NoMDBC`, `SimpleMDBC`, `UpdatedMDBC`, `UpdatedMDBCWithImpedance`, `UpdatedMDBCNoPenetration`, `DBCPlus`, and `DBCPlusImpedance`; all SPH kernels, viscosity models (`ZeroViscosity`, `ArtificialViscosity`, `Laminar`, `LaminarSPS`), and density diffusion models (including `FourtakasDensityDiffusion` and `AntuonoDensityDiffusion`); `NoShifting`, `PlanarShifting`, and `ConsistentShifting`; `GPUTensileInstabilityControl`, `StoreKernelOutput`, `GPURadialInteractions`, `GPUCellSubdivision`, `GPUXCellSubdivision`, `GPUPartitionedCellList`, `GPUPackVelRho`, `GPUPackVelRhoP`, `GPUPackPosition`, `GPUSphericalRowClip`, `GPUCacheInteractionFields`, `GPULegacyTimestep`, `GPUClipTimeStepToOutput`, `GPUDeterministicSort`; `MotionDetails`, `SimDamping`, `SimExternalForces`, `SimMeasurements`, `LiveViewer`, `ExportGridCells`, and `SimRestart`.
- **Automatic fallbacks (recorded in `result.configuration.fallbacks`):** `GPUSymmetricInteractions` falls back to gather kernels (`interaction_kernel!`), and `GPUUseGraph` falls back to direct-batched execution when `AntuonoDensityDiffusion`, `ConsistentShifting`, or `GPUSyncTimers = true` is selected (both fusion options and multi-step zero-sync batching remain active where eligible).
- **Not yet supported (rejected with explicit `ArgumentError`):** `RK4TimeStepping`, `DualSPHysicsSymplectic`, `VariableResolution`, `Periodicity`, `GPUFixedGrid`, `GPUSparseGrid`, `SimOpenBoundaries`, `SimDivergenceCleaning`, `Floating` / `SimRigidBodyDynamics`, `SimRotation` / `SimMotion`, `SimDensityObserver`, `SimStateSampling`, `SimOutputClipTimes`, and `GPUTimestepDiagnosticsEvery > 0`.

## Validation & expected scaling

For an interface of area `A`, volume particle density `n`, and halo width `w = H + halo_skin + ghost_ext`, each stage transfers `A × w × n` packed `HaloStateRecord`s per direction (20 bytes/particle in 2D `Float32`, 28 bytes/particle in 3D `Float32`). Symplectic stepping performs two state exchanges per step (one accepted, one predictor), with migration and cell-list rebuilds amortized over ~15–30 steps. Small cases (e.g. 3,000-particle 2D StillWedge) are latency-bound and are intended for numerical parity validation; large 3D runs (`N >= 250k` to multi-million particles) amortize PCIe latency and showcase both VRAM doubling and overlapped compute scaling.

When benchmarking on dual GPUs, always report both devices, `transfer_mode` (`:p2p` vs `:host_staged`), `peer_access`, precision, particle and wall counts, `total_halo_bytes`, `total_migrated_particles`, `rebalances`, and per-GPU `device_memory_bytes` alongside warmed, alternating paired whole-solver timings (`benchmark/dual_gpu.jl`).

