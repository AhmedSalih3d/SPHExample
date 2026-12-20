module SPHExample

    # Include submodules in dependency order
    submodules = [
        "AuxiliaryFunctions.jl",
        "SPHMeasurements.jl",
        "SPHKernels.jl",
        "SPHViscosityModels.jl",
        "ProduceHDFVTK.jl",
        "TimeStepping.jl",
        "SimulationEquations.jl",
        "SimulationGeometry.jl",
        "SimulationMetaDataConfiguration.jl",
        "SimulationConstantsConfiguration.jl",
        "SimulationLoggerConfiguration.jl",
        "PreProcess.jl",
        "OpenExternalPrograms.jl",
        "SPHDensityDiffusionModels.jl",
        "SPHCellList.jl",
        "CustomPrettyPrinting.jl",
    ]
    foreach(include, submodules)

    # Re-export desired functions from each submodule
    using .AuxiliaryFunctions
    export ResetArrays!, to_3d, CloseHDFVTKManually, CleanUpSimulationFolder

    using .SPHMeasurements
    export SPHMeasurements, MeasurementProbe, WaterColumnProbe,
           FreeSurfaceDomain, MeasurementConfig

    using .SPHKernels
    export SPHKernel, AbstractWendlandKernel, SPHKernelInstance, WendlandC0, WendlandC2, WendlandC4, WendlandC6, WendlandCM05, WendlandCM04, CubicSpline, Wᵢⱼ, ∇Wᵢⱼ, tensile_correction

    using .SPHViscosityModels
    export SPHViscosity, ZeroViscosity, ArtificialViscosity, Laminar, LaminarSPS, compute_viscosity

    using .SPHDensityDiffusionModels
    export SPHDensityDiffusion, ZeroDensityDiffusion, ZeroGravityLinearDensityDiffusion, LinearDensityDiffusion, ComplexDensityDiffusion, TaylorComplexDensityDiffusion, compute_density_diffusion
 
    using .SimulationGeometry
    export ParticleType, Fixed, Fluid, Moving, Geometry, MotionDetails

    using .PreProcess
    export AllocateDataStructures, AllocateSupportDataStructures, AllocateThreadedArrays, LoadBoundaryNormals

    using .ProduceHDFVTK
    export SaveVTKHDF, GenerateGeometryStructure, GenerateStepStructure, AppendVTKHDFData, SaveCellGridVTKHDF, AppendVTKHDFGridData, SetupVTKOutput

    using .TimeStepping: Δt
    export Δt

    using .SimulationEquations
    export EquationOfState, EquationOfStateGamma7, Pressure!, DensityEpsi!, LimitDensityAtBoundary!, ConstructGravitySVector, InverseHydrostaticEquationOfState, TaylorInverseHydrostaticEquationOfState, Estimate7thRoot, taylor_root7_minus_one

    using .SimulationLoggerConfiguration
    export SimulationLogger, generate_format_string, InitializeLogger, LogSimulationDetails, LogStep, LogFinal

    using .SimulationMetaDataConfiguration
    export SimulationMetaData

    using .SimulationConstantsConfiguration
    export SimulationConstants

    using .SPHCellList
    export ConstructStencil, ExtractCells!, UpdateNeighbors!, NeighborLoop!, ComputeInteractions!, RunSimulation

    using .OpenExternalPrograms
    export AutoOpenLogFile, AutoOpenParaview

end
