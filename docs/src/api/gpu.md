# GPU API Reference (`SPHExampleGPU`)

Complete reference for the CUDA GPU package `SPHExampleGPU`.

```@contents
Pages = ["gpu.md"]
Depth = 2
```

## Simulation Driver, Configuration & Results

```@autodocs
Modules = [
    SPHExampleGPU,
    SPHExampleGPU.SPHCellList,
    SPHExampleGPU.SimulationMetaDataConfiguration,
    SPHExampleGPU.SimulationConstantsConfiguration,
    SPHExampleGPU.GPUConfiguration,
    SPHExampleGPU.SimulationResults,
]
Private = false
Order   = [:type, :function, :constant]
```

## Kernels, Viscosity & Density Diffusion

```@autodocs
Modules = [
    SPHExampleGPU.SPHKernels,
    SPHExampleGPU.SPHViscosityModels,
    SPHExampleGPU.SPHDensityDiffusionModels,
]
Private = false
Order   = [:type, :function, :constant]
```

## Equations, Conservative Pressure & Divergence Cleaning

```@autodocs
Modules = [
    SPHExampleGPU.SimulationEquations,
    SPHExampleGPU.TimeStepping,
    SPHExampleGPU.GPUConservativePressure,
    SPHExampleGPU.GPUDivergenceCleaning,
]
Private = false
Order   = [:type, :function, :constant]
```

## ISPH & Pressure Poisson Solver (PPE)

```@autodocs
Modules = [SPHExampleGPU.GPUPPE]
Private = false
Order   = [:type, :function, :constant]
```

## Geometry, Polygons, STL & Particle Generation

```@autodocs
Modules = [
    SPHExampleGPU.SimulationGeometry,
    SPHExampleGPU.PolygonDrawing,
    SPHExampleGPU.STLDiscretization,
    SPHExampleGPU.ParticleGenerator,
    SPHExampleGPU.PreProcess,
    SPHExampleGPU.AuxiliaryFunctions,
]
Private = false
Order   = [:type, :function, :constant]
```

## Floating Bodies, Rigid Constraints & Prescribed Motions

```@autodocs
Modules = [
    SPHExampleGPU.GPUFloating,
    SPHExampleGPU.Constraints,
    SPHExampleGPU.PrescribedRotation,
    SPHExampleGPU.MotionTrajectories,
    SPHExampleGPU.PrescribedMotions,
]
Private = false
Order   = [:type, :function, :constant]
```

## Open & Periodic Boundaries, Damping & External Forces

```@autodocs
Modules = [
    SPHExampleGPU.OpenBoundaries,
    SPHExampleGPU.PeriodicBoundaries,
    SPHExampleGPU.DampingZones,
    SPHExampleGPU.ExternalForces,
]
Private = false
Order   = [:type, :function, :constant]
```

## GPU Cell Grid, Kernels, Step State & Dual-GPU

```@autodocs
Modules = [
    SPHExampleGPU.GPUCellGrid,
    SPHExampleGPU.GPUKernels,
    SPHExampleGPU.GPUStepState,
    SPHExampleGPU.GPUReductions,
    SPHExampleGPU.GPUL2Policy,
    SPHExampleGPU.GPUDualDevice,
]
Private = false
Order   = [:type, :function, :constant]
```

## Variable Resolution

```@autodocs
Modules = [SPHExampleGPU.VariableResolution]
Private = false
Order   = [:type, :function, :constant]
```

## Measurements, Output, Restart, Viewer & Auto-Tuner

```@autodocs
Modules = [
    SPHExampleGPU.SPHMeasurements,
    SPHExampleGPU.ProduceHDFVTK,
    SPHExampleGPU.SimulationRestart,
    SPHExampleGPU.SimulationReports,
    SPHExampleGPU.SimulationLoggerConfiguration,
    SPHExampleGPU.LiveViewerModule,
    SPHExampleGPU.TunerModule,
    SPHExampleGPU.OpenExternalPrograms,
]
Private = false
Order   = [:type, :function, :constant]
```
