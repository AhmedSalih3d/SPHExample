module SPHExampleGPU

    # CUDA port of SPHExample. The public API mirrors the CPU package so that the
    # example scripts only need `using SPHExampleGPU` instead of `using SPHExample`.
    # Particle data is loaded on the host (CSV), uploaded to the GPU once and
    # only copied back for output. All time stepping runs on the GPU.

    using CUDA

    # Include submodules in dependency order
    submodules = [
        "AuxiliaryFunctions.jl",
        "HDF5Append.jl",
        "PolygonDrawing.jl",
        "Constraints.jl",
        "SimulationGeometry.jl",
        "STLDiscretization.jl",
        "SPHKernels.jl",
        "PeriodicBoundaries.jl",
        "VariableResolutionConfiguration.jl",
        "SimulationMetaDataConfiguration.jl",
        "SimulationConstantsConfiguration.jl",
        "SimulationEquations.jl",
        "SPHMeasurements.jl",
        "SPHViscosityModels.jl",
        "TimeStepping.jl",
        "SimulationLoggerConfiguration.jl",
        "PreProcess.jl",
        "OpenExternalPrograms.jl",
        "SPHDensityDiffusionModels.jl",
        "GPUReductions.jl",
        "GPUStepState.jl",
        "GPUPairwiseTimesteps.jl",
        "GPUDivergenceCleaning.jl",
        "DampingZones.jl",
        "ProduceHDFVTK.jl",
        "ExternalForces.jl",
        "GPUCellGrid.jl",
        "GPUL2Policy.jl",
        "GPUKernels.jl",
        "GPUConservativePressure.jl",
        "OpenBoundaries.jl",
        "GPUPPE.jl",
        "PrescribedRotation.jl",
        "MotionTrajectories.jl",
        "PrescribedMotions.jl",
        "MotionStageSampling.jl",
        "GPUConfiguration.jl",
        "GPUFloating.jl",
        "SimulationResults.jl",
        "SimulationRestart.jl",
        "SimulationReports.jl",
        "LiveViewer.jl",
        "SPHCellList.jl",
        "GPUDualDevice.jl",
        "Tuner.jl",
        "ParticleGenerator.jl",
        "VariableResolution.jl",
        "CustomPrettyPrinting.jl",
    ]
    foreach(include, submodules)

    # Re-export desired functions from each submodule
    using .AuxiliaryFunctions
    export to_3d, CloseHDFVTKManually, CleanUpSimulationFolder

    using .SPHMeasurements
    export SPHMeasurements, MeasurementProbe, WaterColumnProbe,
           FreeSurfaceDomain, MeasurementConfig, mdbc_surface_stress_force

    using .GPUPPE
    export GPUPPE, PPEWorkspace, solve_ppe!, launch_ppe_rhs!, launch_ppe_apply!, launch_ppe_project!,
           launch_isph_viscous!, launch_isph_wall_velocity!, launch_adami_wall_pressure!, launch_isph_shift!,
           launch_isph_open_inlet_pressure!, launch_isph_open_boundary_values!,
           launch_isph_kernel_output!

    using .SPHKernels
    export SPHKernel, AbstractWendlandKernel, SPHKernelInstance, WendlandC0, WendlandC2, WendlandC4, WendlandC6, WendlandCM05, WendlandCM04, CubicSpline, Wᵢⱼ, ∇Wᵢⱼ, tensile_correction

    using .SPHViscosityModels
    export SPHViscosity, ZeroViscosity, ArtificialViscosity, Laminar, MonaghanGingold, LaminarSPS, compute_viscosity

    using .SPHDensityDiffusionModels
    export SPHDensityDiffusion, ZeroDensityDiffusion, ZeroGravityLinearDensityDiffusion, LinearDensityDiffusion, ComplexDensityDiffusion, TaylorComplexDensityDiffusion, FourtakasDensityDiffusion, TaylorFourtakasDensityDiffusion, AntuonoDensityDiffusion, compute_density_diffusion

    using .Constraints
    export Constraints, axial_spring_force, axial_coulomb_force, BallJoint, HingeJoint, PointLineJoint, PulleyJoint, RigidMaterial, RigidContacts, RigidBodyDynamics, VelocitySeries, RigidVelocity, BodySpring

    using .OpenBoundaries
    using .STLDiscretization
    export TriangleSurface, load_stl, signed_distance, sample_solid, packing_quality
    import .OpenBoundaries: inlet_geometry
    export OpenChannel,open_channel_geometry,ImpingingJet,SpinningInlet

    using .SimulationGeometry
    export ParticleType, Fixed, Fluid, Moving, Floating, Frozen, SPHGeometry, MotionDetails, FloatingDetails, FloatingConstraints, LinearSpring, CoulombDamper,
           GravityFactorValue, MotionLimiterValue, particle_struct_array

    using .PeriodicBoundaries
    export PeriodicBoundary, PeriodicBox

    using .ExternalForces
    export ExternalForce, external_acceleration

    using .DampingZones
    export DampingZone, DampingBox, DampingCylinder, UniformFlowZone

    using .GPUDivergenceCleaning
    export DivergenceCleaning

    using .GPUConservativePressure
    export GPUConservativePressure, ConservativePressure, ConservativePressureWorkspace,
           ConservativePressureState, solve_conservative_pressure_lambda!,
           launch_conservative_pressure_acceleration!, launch_conservative_pressure_delta!,
           conservative_pressure_reference

    using .PrescribedRotation
    export RotationMotion, rotation_state, rotation_position

    using .MotionTrajectories
    export piston_wave_trajectory, SampledTrajectory, KinematicSegment, SinusoidalSegment, MotionSequence, TrajectoryWindow,
           CircularTrajectory, trajectory_state

    using .PrescribedMotions
    export PrescribedMotion, MotionSystem, motion_state, motion_position, motion_velocity,
           motion_acceleration, load_translation_trajectory, load_rotation_trajectory

    using .PreProcess
    export AllocateDataStructures, AllocateSupportDataStructures, LoadBoundaryNormals

    using .ProduceHDFVTK
    export SaveVTKHDF, SavePolygonVTKHDF, SavePolygonMotionSequence,
           GenerateGeometryStructure,
           GenerateStepStructure, AppendVTKHDFData, SaveCellGridVTKHDF,
           AppendVTKHDFGridData, SetupVTKOutput, GridGeometryBuffers,
           fill_grid_geometry!, GridFrameWriter, append_grid_frame!,
           PolyDataFrameWriter, append_frame!, flush_frames!, frames_written,
           frames_pending, buffered_frames, MAX_BUFFERED_FRAMES

    using .TimeStepping: Δt
    export Δt

    using .SimulationEquations
    export EquationOfState, EquationOfStateGamma7, InverseEquationOfStateGamma7, Pressure!, particle_pressure, DensityEpsi!, LimitDensityAtBoundary!, ConstructGravitySVector, InverseHydrostaticEquationOfState, TaylorInverseHydrostaticEquationOfState, Estimate7thRoot, taylor_root7_minus_one

    using .SimulationLoggerConfiguration
    export SimulationLogger, generate_format_string, InitializeLogger, LogSimulationDetails, LogStep, step_log_line, log_line, LogFinal

    using .SimulationMetaDataConfiguration
    export SimulationMetaData, ShiftingMode, NoShifting, PlanarShifting, ConsistentShifting,
           KernelOutputMode, NoKernelOutput, StoreKernelOutput,
           MDBCMode, NoMDBC, SimpleMDBC, UpdatedMDBC, UpdatedMDBCWithImpedance, UpdatedMDBCNoPenetration, DBCPlus, DBCPlusImpedance, FreeSlipMDBC, FreeSlipMDBCNoPenetration, SalihBC,
           LogMode, NoLog, StoreLog,
           TimeSteppingMode, SymplecticTimeStepping, SingleNeighborTimeStepping, RK4TimeStepping, DualSPHysicsSymplectic, ISPHTimeStepping,
           OUTPUT_VARIABLES, DEFAULT_OUTPUT_VARIABLES, SLIM_OUTPUT_VARIABLES, resolve_output_variables!, position_float_type, host_position_float_type
    export isph_case_time_stepping

    """
        isph_case_time_stepping(; backend = :single_gpu, kwargs...)

    Construct the recommended ISPH configuration used by the runnable GPU cases.
    Uniform single-GPU cases use balanced incremental projection, an extrapolated
    pressure guess, and automatic selection between persistent and standard
    multigrid PCG. DualGPU and variable-resolution cases retain their supported
    projection scheme and use standard multigrid. Other case-specific settings
    are preserved. Use `ISPHTimeStepping` directly to request a different solver
    configuration.
    """
    function isph_case_time_stepping(; backend::Symbol = :single_gpu, kwargs...)
        options = (; kwargs...)
        recommended = if backend === :single_gpu
            (;
                preconditioner = :auto,
                pressure_warm_start = :extrapolate,
                pressure_incremental = true,
                incremental_pressure_weight = 0.5,
                trapezoidal_predictor = true,
            )
        elseif backend in (:dual_gpu, :variable_resolution)
            (; preconditioner = :multigrid)
        else
            throw(ArgumentError("Unsupported ISPH case backend :$backend; use :single_gpu, :dual_gpu or :variable_resolution"))
        end
        if backend === :single_gpu && haskey(options, :pressure_incremental) &&
           !options.pressure_incremental && !haskey(options, :incremental_pressure_weight)
            recommended = merge(recommended, (; incremental_pressure_weight = 1.0))
        end
        if backend !== :single_gpu && haskey(options, :preconditioner) &&
           options.preconditioner === :auto
            options = merge(options, (; preconditioner = :multigrid))
        end
        return ISPHTimeStepping(; merge(recommended, options)...)
    end

    using .SimulationConstantsConfiguration
    export SimulationConstants

    using .GPUReductions
    export ReductionWorkspace, reduce_svector

    using .GPUStepState
    export StepState, HostStep, readback!

    using .GPUCellGrid
    export CellGrid, CellListWorkspace, update_cell_list!, compact_nonzero!, unique_cells_host, occupied_cells_host,
           OccupiedCellsWorkspace, occupied_cells_gpu!, map_floor,
           reach, x_reach, is_sparse, active_brick_count, active_cell_count,
           PosCell, CellRow, cell_rows, cell_size, pos_cell, pair_vector

    using .GPUL2Policy
    export L2AccessPolicy, l2_persistence_capabilities

    using .GPUKernels
    export launch_interactions!, launch_mdbc!, launch_motion!, launch_half_step!, launch_final_step!,
           launch_finish!, launch_commit!, launch_pos_cells!, launch_prepare_interactions!, choose_lanes, choose_interaction_threads

    using .GPUConfiguration
    export effective_configuration

    using .GPUFloating
    export FloatingArrays, floating_state, rigid_joint_errors

    using .SPHCellList
    export GPUParticles, GPUSupportArrays, MotionArrays, upload_particles, download_particles!,
           RunSimulation, SimulationLoop, position_type, uses_pos_cells

    using .GPUDualDevice
    export DualGPU, DualGPUConfig, dual_gpu_available, dual_gpu_devices, benchmark_dual_gpu_link

    using .SimulationResults
    export SimulationResult

    using .SimulationRestart
    export RestartCheckpoint, extract_base_parameters, capture_restart_checkpoint,
           save_restart_checkpoint, load_restart_checkpoint,
           validate_restart_parameters, prepare_restart!

    using .SimulationReports
    export write_simulation_report

    using .LiveViewerModule
    export LiveViewer, start_live_viewer!, stop_live_viewer!, live_viewer_url, live_viewer_stats,
           enable_live_viewer!, disable_live_viewer!, default_live_viewer, open_vtkhdf_viewer,
           run_parameter_sweep, open_sweep_viewer,
           AutoOpenLiveViewer,
           launch_case_builder, pause_simulation!, resume_simulation!, is_simulation_paused,
           set_retain_frames!, clear_retained_frames!,
           wait_if_paused!

    using .TunerModule
    export TuneMode, TuneForSpeed, TuneForPrecision,
           TuneCandidate, TuneParameterDiff, TuneResult,
           auto_tune, tune_result_to_dict

    using .PolygonDrawing
    export polygon, triangle, rectangle, square, regular_polygon, circle, arc,
           line, polyline, outline, offset_polygon,
           translate, rotate, scale, mirror,
           ExtrudedPolygon, PolygonSurface, prism

    using .ParticleGenerator
    include("InletGeometry.jl")
    export inlet_geometry
    export ParticleRegion, sample_particles, hydrostatic_density, write_particle_csv,
           MDBC_NORMAL_MODES, generate_mdbc_ghosts

    using .VariableResolution
    export VariableResolutionBox, VariableResolutionConfig, run_variable_resolution_simulation

    using .OpenExternalPrograms
    export AutoOpenLogFile, AutoOpenParaview, OpenParaviewFile

    include("PrecompileWorkload.jl")

end
