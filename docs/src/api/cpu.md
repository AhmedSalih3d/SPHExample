# CPU API Reference (`SPHExample`)

Complete reference for the multithreaded CPU package `SPHExample`.

```@contents
Pages = ["cpu.md"]
Depth = 2
```

## Simulation Driver & Cell List

```@autodocs
Modules = [SPHExample.SPHCellList]
Private = false
Order   = [:type, :function, :constant]
```

## Configuration

```@autodocs
Modules = [
    SPHExample.SimulationMetaDataConfiguration,
    SPHExample.SimulationConstantsConfiguration,
]
Private = false
Order   = [:type, :function, :constant]
```

## Kernels, Viscosity & Density Diffusion

```@autodocs
Modules = [
    SPHExample.SPHKernels,
    SPHExample.SPHViscosityModels,
    SPHExample.SPHDensityDiffusionModels,
]
Private = false
Order   = [:type, :function, :constant]
```

## Equations & Time Stepping

```@autodocs
Modules = [
    SPHExample.SimulationEquations,
    SPHExample.TimeStepping,
]
Private = false
Order   = [:type, :function, :constant]
```

## Geometry & Pre-Processing

```@autodocs
Modules = [
    SPHExample.SimulationGeometry,
    SPHExample.PreProcess,
    SPHExample.AuxiliaryFunctions,
]
Private = false
Order   = [:type, :function, :constant]
```

## Measurements, Output & Logging

```@autodocs
Modules = [
    SPHExample.SPHMeasurements,
    SPHExample.ProduceHDFVTK,
    SPHExample.SimulationLoggerConfiguration,
    SPHExample.OpenExternalPrograms,
]
Private = false
Order   = [:type, :function, :constant]
```
