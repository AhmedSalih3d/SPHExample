"""Resolved GPU settings and host-only snapshots of the paths submitted by the driver."""
module GPUConfiguration

Base.Experimental.@optlevel 1

using Logging
using LoggingExtras: FormatLogger
using ..SimulationMetaDataConfiguration
using ..SimulationMetaDataConfiguration: periodic_images_enabled, torus_search_enabled
using ..SPHDensityDiffusionModels: ZeroDensityDiffusion, FourtakasDensityDiffusion, TaylorFourtakasDensityDiffusion, TaylorComplexDensityDiffusion, AntuonoDensityDiffusion, AbstractFourtakasDiffusion
using ..SPHKernels: has_radial_gradient
using ..SPHViscosityModels: ZeroViscosity, Laminar, LaminarSPS, ArtificialViscosity
using ..GPUKernels: choose_lanes, choose_interaction_threads, interaction_options, symmetric_interactions_supported

export effective_configuration

function mdbc_launch_shape(meta::SimulationMetaData{D,T,S,K,B}, force_lanes, force_threads::Int = choose_interaction_threads(0, meta.GPUInteractionThreads)) where {D,T,S,K,B}
    threads = meta.GPUMDBCThreads
    lanes = meta.GPUMDBCLanesPerGhost
    (threads == 0 || (32 <= threads <= 1024 && threads % 32 == 0)) ||
        throw(ArgumentError("GPUMDBCThreads must be zero or a whole-warp block size from 32 to 1024"))
    lanes in (0, 1, 2, 4, 8, 16, 32) ||
        throw(ArgumentError("GPUMDBCLanesPerGhost must be zero or a power of two from 1 to 32"))
    variable = meta.VariableResolution !== nothing
    threads = threads == 0 ? (variable ? 128 : force_threads) : threads
    lanes = lanes == 0 ? (variable ? 1 : force_lanes) : lanes
    if B === NoMDBC
        return (; threads = nothing, lanes = nothing)
    end
    if meta.GPUMDBCThreads != 0 || meta.GPUMDBCLanesPerGhost != 0
        lanes in (1, 2, 4, 8, 16, 32) && threads >= lanes && threads % lanes == 0 &&
            (lanes == 1 || threads % 32 == 0) ||
            throw(ArgumentError("The resolved mDBC block must fit whole ghost groups and use whole warps for multiple lanes"))
    end
    return (; threads, lanes)
end

"""
    effective_configuration(metadata, kernel, diffusion, viscosity; particle_count)

Resolve supported GPU specializations and launch settings without running a
simulation. Returns host-only `requested`, `capabilities`, `effective` and
`fallbacks` snapshots. Automatic lanes require a functional CUDA device;
explicit `GPULanesPerParticle` values can be resolved without one.

`effective` identifies the SPH kernel, interaction specialization, diffusion
operator, viscosity arithmetic, interaction compiler options, precision, pair coordinates and simulation
modes. A radial linear-diffusion operator is `:symmetric_reciprocal_density`;
`:reference` retains CPU pair orientation (CPU equivalence also requires cell
subdivisions `GPUCellSubdivision = 1` and `GPUXCellSubdivision = 1`, and
`GPUInteractionFastMath = false`). Capabilities describe implementation support, not accuracy.

This is a configuration preview. `RunSimulation(...).configuration` additionally
resolves `fuse_predictor` against allocated support and actual motion, floating
bodies, external forces, rotation and open boundaries, and reports observed
graph/direct batch counts and capture failures under `execution`.
"""
function effective_configuration(meta::SimulationMetaData, kernel, diffusion, viscosity;
                                 particle_count::Integer,
                                 conservative_pressure::Bool = false)
    return _effective_configuration_impl(meta, kernel, diffusion, viscosity, Int(particle_count), conservative_pressure)
end

@noinline function _effective_configuration_impl(@nospecialize(meta::SimulationMetaData), @nospecialize(kernel), @nospecialize(diffusion), @nospecialize(viscosity),
                                                 particle_count::Int, conservative_pressure::Bool = false)
    D, T, S, K, B = typeof(meta).parameters[1:5]
    particle_count >= 0 || throw(ArgumentError("particle_count must be nonnegative"))
    options = interaction_options(kernel, diffusion, viscosity;
        radial = meta.GPURadialInteractions, scalar_sps = meta.GPUScalarSPSViscosity,
        preload_types = meta.GPUPreloadInteractionTypes)
    symmetric_supported = symmetric_interactions_supported(kernel, diffusion, viscosity)
    requested = (; radial_interactions = meta.GPURadialInteractions,
        symmetric_interactions = meta.GPUSymmetricInteractions,
        tensile_instability_control = meta.GPUTensileInstabilityControl,
        fuse_predictor = meta.GPUFusePredictor,
        fuse_corrector = meta.GPUFuseCorrector,
        variable_resolution = meta.VariableResolution !== nothing,
        interaction_always_inline = meta.GPUInteractionAlwaysInline,
        interaction_fastmath = meta.GPUInteractionFastMath,
        preload_interaction_types = meta.GPUPreloadInteractionTypes,
        scalar_sps_viscosity = meta.GPUScalarSPSViscosity, use_graph = meta.GPUUseGraph,
        sync_timers = meta.GPUSyncTimers, lanes_per_particle = meta.GPULanesPerParticle,
        mdbc_threads = meta.GPUMDBCThreads, mdbc_lanes_per_ghost = meta.GPUMDBCLanesPerGhost,
        short_row_bit_walk = meta.GPUShortRowBitWalk,
        max_steps_per_sync = meta.GPUMaxStepsPerSync, double_position = meta.GPUDoublePosition,
        origin_shift = meta.GPUOriginShift,
        cell_subdivision = meta.GPUCellSubdivision, x_cell_subdivision = meta.GPUXCellSubdivision,
        partitioned_cell_list = meta.GPUPartitionedCellList,
        pack_vel_rho = meta.GPUPackVelRho,
        pack_vel_rho_p = meta.GPUPackVelRhoP,
        pack_position = meta.GPUPackPosition,
        spherical_row_clip = meta.GPUSphericalRowClip,
        rebuild_skin = meta.GPURebuildSkin,
        net_displacement_rebuild = meta.GPUNetDisplacementRebuild,
        sparse_grid = meta.GPUSparseGrid,
        periodic_cell_coordinates = meta.GPUPeriodicCellCoordinates, periodic_images=meta.GPUPeriodicImages)
    capabilities = (; radial_interactions = options.radial_supported,
        symmetric_interactions = symmetric_supported,
        scalar_sps_viscosity = options.scalar_sps_supported, preload_interaction_types = options.preload_types_supported)
    lanes = meta.VariableResolution !== nothing ? 1 : meta.GPULanesPerParticle <= 0 ? choose_lanes(particle_count, Val(D); conservative_pressure) : meta.GPULanesPerParticle
    int_threads = choose_interaction_threads(particle_count, meta.GPUInteractionThreads; conservative_pressure)
    mdbc = mdbc_launch_shape(meta, lanes, int_threads)
    position_type = position_float_type(meta)
    is_isph = meta.TimeSteppingMode isa ISPHTimeStepping
    origin_shift = meta.GPUOriginShift && T === Float32 && !meta.GPUDoublePosition && !meta.GPULegacyTimestep &&
        !(meta.TimeSteppingMode isa DualSPHysicsSymplectic)
    use_symmetric = !is_isph && meta.GPUSymmetricInteractions && !meta.GPUTensileInstabilityControl && options.radial && symmetric_supported &&
        T === Float32 && position_type === Float32 && D in (2, 3) &&
        S === NoShifting && K === NoKernelOutput && (B === NoMDBC || B === SimpleMDBC) &&
        meta.Periodicity === nothing && meta.VariableResolution === nothing &&
        !(meta.TimeSteppingMode isa DualSPHysicsSymplectic) &&
        !(meta.TimeSteppingMode isa RK4TimeStepping) &&
        !meta.GPUSparseGrid
    rk4_3d_cloned_sph = D == 3 && B <: ClonedPressureBoundary && meta.GPUSphericalRowClip && meta.GPUCellSubdivision >= 2
    consistent_shift_fusion_ok = (S === NoShifting) || (S <: ConsistentShifting && D == 2 && lanes == 1)
    torus_search = torus_search_enabled(meta, kernel)
    periodic_fusion_ok = meta.Periodicity === nothing || torus_search || (periodic_images_enabled(meta, kernel) && lanes == 1)
    effective = (; sph_kernel = typeof(kernel.kernel), kernel_regularization = kernel.η²,
        variable_resolution = meta.VariableResolution === nothing ? nothing :
            (; method=:two_domain_mls,region=meta.VariableResolution.region,follow=meta.VariableResolution.follow,
                include_buffers=meta.VariableResolution.include_buffers,particle_reserve=meta.VariableResolution.particle_reserve,
                coarse_smoothing_length=kernel.h,fine_smoothing_length=meta.VariableResolution.fine_kernel === nothing ?
                    kernel.h/meta.VariableResolution.region.ratio : meta.VariableResolution.fine_kernel.h),
        kernel_normalization = kernel.αD,
        interaction_kernel = use_symmetric ? :symmetric_interaction_kernel! : :interaction_kernel!,
        interaction_path = options.radial ? :radial : :reference,
        radial_interactions = options.radial,
        symmetric_interactions = use_symmetric,
        tensile_instability_control = meta.GPUTensileInstabilityControl &&
            meta.VariableResolution === nothing && !(meta.TimeSteppingMode isa DualSPHysicsSymplectic),
        scalar_sps_viscosity = options.scalar_sps,
        preload_interaction_types = options.preload_types,
        interaction_always_inline = meta.GPUInteractionAlwaysInline,
        interaction_fastmath = meta.GPUInteractionFastMath,
        density_diffusion_model = typeof(diffusion),
        density_diffusion_operator = diffusion isa ZeroDensityDiffusion ? :disabled :
            diffusion isa AntuonoDensityDiffusion ? :antuono_renormalized :
            diffusion isa TaylorFourtakasDensityDiffusion ? (diffusion.full ? :taylor_fourtakas_full : :taylor_fourtakas_inner) :
            diffusion isa FourtakasDensityDiffusion ? (diffusion.full ? :fourtakas_full : :fourtakas_inner) :
            diffusion isa TaylorComplexDensityDiffusion ? :taylor_complex :
            options.radial ? :symmetric_reciprocal_density : :reference,
        viscosity_model = typeof(viscosity),
        boundary_viscosity_factor = viscosity isa ArtificialViscosity ? viscosity.boundary_factor : nothing,
        force_fusion = (viscosity isa ArtificialViscosity ||
            (viscosity isa Laminar && has_radial_gradient(kernel))) &&
            (options.radial || meta.GPUInteractionFastMath) &&
            !(meta.TimeSteppingMode isa DualSPHysicsSymplectic),
        viscosity_path = viscosity isa ZeroViscosity ? :disabled : options.scalar_sps ? :scalar_sps :
            options.radial && !(viscosity isa LaminarSPS) ? :radial_symmetric : :reference_ordered,
        dimensions = D, float_type = T, position_type, origin_shift,
        periodic_images = periodic_images_enabled(meta,kernel), torus_search,
        pair_coordinates = periodic_images_enabled(meta,kernel) ?
            (position_type === T ? (origin_shift ? :periodic_images_origin_shifted : :periodic_images_absolute) : :periodic_images_cell_relative) :
            torus_search ? (origin_shift ? :torus_origin_shifted : :torus_absolute) :
            meta.Periodicity !== nothing ?
                (meta.GPUPeriodicCellCoordinates ? :periodic_cell_relative : (origin_shift ? :periodic_origin_shifted : :translated_absolute)) :
            position_type === T ? (origin_shift ? :origin_shifted : :absolute) : :cell_relative,
        time_stepping = typeof(meta.TimeSteppingMode), boundary_mode = B, shifting_mode = S,
        timestep_criterion = is_isph ? :isph_cfl :
            meta.TimeSteppingMode isa DualSPHysicsSymplectic ? :reference_pairwise :
            meta.GPULegacyTimestep ? :legacy_absolute_position : :pairwise_signal,
        reference_step_parameters = meta.TimeSteppingMode isa DualSPHysicsSymplectic ?
            (; smoothing_length=meta.TimeSteppingMode.smoothing_length, sound_speed=meta.TimeSteppingMode.sound_speed,
                domain_min=meta.TimeSteppingMode.domain_min, domain_max=meta.TimeSteppingMode.domain_max,
                density_min=meta.TimeSteppingMode.density_min, density_max=meta.TimeSteppingMode.density_max,
                fast_math=meta.TimeSteppingMode.fast_math,
                respect_stability_limits=meta.TimeSteppingMode.respect_stability_limits,
                cache_periodic_queries=meta.TimeSteppingMode.cache_periodic_queries,
                periodic_images=meta.TimeSteppingMode.periodic_images) : nothing,
        kernel_output_mode = K, cell_subdivision = meta.GPUCellSubdivision,
        x_cell_subdivision = meta.GPUXCellSubdivision,
        partitioned_cell_list = meta.GPUPartitionedCellList &&
            !(meta.TimeSteppingMode isa DualSPHysicsSymplectic) &&
            !(D == 2 && use_symmetric) &&
            !(meta.VariableResolution === nothing && D == 2 && B === NoMDBC && meta.GPUBoundaryForces && !is_isph),
        pack_vel_rho = !is_isph && meta.GPUPackVelRho && D == 3 && T === Float32 &&
            !(meta.TimeSteppingMode isa DualSPHysicsSymplectic),
        pack_vel_rho_p = !is_isph && meta.GPUPackVelRhoP && D == 2 && T === Float32 &&
            (B === NoMDBC || B === SimpleMDBC || B === SalihBC) && (meta.Periodicity === nothing || torus_search) &&
            meta.VariableResolution === nothing && !(meta.TimeSteppingMode isa DualSPHysicsSymplectic),
        pack_position = !is_isph && meta.GPUPackPosition && D == 3 && position_type === Float32 && meta.VariableResolution === nothing &&
            !(meta.TimeSteppingMode isa DualSPHysicsSymplectic),
        spherical_row_clip = meta.GPUSphericalRowClip && meta.GPUCellSubdivision >= 2 &&
            meta.VariableResolution === nothing && !(meta.TimeSteppingMode isa DualSPHysicsSymplectic) &&
            (meta.Periodicity === nothing || periodic_images_enabled(meta, kernel)),
        net_displacement_rebuild = meta.GPUNetDisplacementRebuild && !meta.GPULegacyTimestep &&
            meta.VariableResolution === nothing && !(meta.TimeSteppingMode isa DualSPHysicsSymplectic),
        sparse_grid = meta.GPUSparseGrid && D == 3 &&
            meta.VariableResolution === nothing && !(meta.TimeSteppingMode isa DualSPHysicsSymplectic) &&
            meta.Periodicity === nothing,
        rebuild_skin = is_isph ?
            (meta.VariableResolution === nothing ? meta.GPURebuildSkin : 0.0) :
            ((((meta.GPUSphericalRowClip && meta.GPUCellSubdivision >= 2 &&
                (meta.Periodicity === nothing || periodic_images_enabled(meta, kernel))) ||
            (meta.GPUNetDisplacementRebuild && !meta.GPULegacyTimestep)) &&
            meta.VariableResolution === nothing && !(meta.TimeSteppingMode isa DualSPHysicsSymplectic)) ? meta.GPURebuildSkin : 0.0),
        periodicity = meta.Periodicity,
        cache_interaction_fields = meta.GPUCacheInteractionFields,
        fuse_predictor = !use_symmetric && meta.GPUFusePredictor && meta.GPUInteractionFastMath &&
            meta.VariableResolution === nothing &&
            (B === NoMDBC || B === SimpleMDBC || B <: ClonedPressureBoundary) &&
            ((meta.TimeSteppingMode isa SymplecticTimeStepping && consistent_shift_fusion_ok && periodic_fusion_ok) ||
             (meta.TimeSteppingMode isa RK4TimeStepping && S === NoShifting && meta.Periodicity === nothing && !rk4_3d_cloned_sph)),
        fuse_corrector = !use_symmetric && meta.GPUFuseCorrector && meta.GPUInteractionFastMath &&
            !meta.GPULegacyTimestep &&
            (B === NoMDBC || B === SimpleMDBC || B <: ClonedPressureBoundary) &&
            meta.VariableResolution === nothing &&
            meta.GPUTimestepDiagnosticsEvery == 0 &&
            (((meta.TimeSteppingMode isa SymplecticTimeStepping || meta.TimeSteppingMode isa SingleNeighborTimeStepping) &&
                consistent_shift_fusion_ok && periodic_fusion_ok) ||
             (meta.TimeSteppingMode isa RK4TimeStepping && consistent_shift_fusion_ok && meta.Periodicity === nothing && !rk4_3d_cloned_sph)),
        boundary_forces = meta.GPUBoundaryForces, deterministic_sort = meta.GPUDeterministicSort,
        clip_timestep_to_output = meta.GPUClipTimeStepToOutput,
        interaction_threads = int_threads, lanes_per_particle = lanes,
        mdbc_threads = mdbc.threads, mdbc_lanes_per_ghost = mdbc.lanes,
        short_row_bit_walk = !use_symmetric && meta.GPUShortRowBitWalk && meta.VariableResolution === nothing &&
            !(meta.TimeSteppingMode isa DualSPHysicsSymplectic) && lanes <= 32 && 32 % lanes == 0,
        use_graph = meta.GPUUseGraph && !meta.GPUSyncTimers,
        max_steps_per_sync = meta.GPUSyncTimers ? 1 : max(1, meta.GPUMaxStepsPerSync))
    fallbacks = NamedTuple[]
    if meta.VariableResolution !== nothing
        is_reference = meta.TimeSteppingMode isa DualSPHysicsSymplectic
        vr_fastmath = !is_reference && meta.GPUInteractionFastMath
        vr_force_fusion = !is_reference && (viscosity isa ArtificialViscosity ||
            (viscosity isa Laminar && has_radial_gradient(kernel))) && vr_fastmath
        vr_position_type = is_reference ? Float64 : position_type
        vr_origin_shift = !is_reference && origin_shift
        vr_pair_coordinates = vr_position_type === T ? (vr_origin_shift ? :origin_shifted : :absolute) : :cell_relative
        effective = merge(effective,(;position_type=vr_position_type, origin_shift=vr_origin_shift, pair_coordinates=vr_pair_coordinates,
            cell_subdivision=1,x_cell_subdivision=meta.GPUXCellSubdivision,
            interaction_fastmath=vr_fastmath,radial_interactions=false,symmetric_interactions=false,fuse_corrector=false,scalar_sps_viscosity=false,preload_interaction_types=false,force_fusion=vr_force_fusion,
            interaction_path=:reference,viscosity_path=viscosity isa ZeroViscosity ? :disabled : :reference_ordered,cache_interaction_fields=false,
            boundary_forces=false,lanes_per_particle=1,compact_buffers=meta.GPUCompactBuffers,async_output=meta.GPUAsyncOutput,
            output_buffer_bytes=0,max_steps_per_sync=meta.GPUSyncTimers ? 1 : clamp(meta.GPUMaxStepsPerSync,1,256)))
        if meta.VariableResolution.child !== nothing
            regions,hs = Any[],[kernel.h]
            config = meta.VariableResolution
            while true
                push!(regions,config.region)
                push!(hs,config.fine_kernel === nothing ? last(hs)/config.region.ratio : config.fine_kernel.h)
                config.child === nothing && break
                config = config.child
            end
            effective = merge(effective,(;variable_resolution=merge(effective.variable_resolution,
                (;method=:nested_domain_mls,level_count=length(hs),regions=Tuple(regions),smoothing_lengths=Tuple(hs)))))
        end
        if effective.reference_step_parameters !== nothing
            effective = merge(effective,(;reference_step_parameters=merge(effective.reference_step_parameters,
                (;fast_math=false,periodic_images=false))))
            meta.TimeSteppingMode.fast_math && push!(fallbacks,(;option=:DualSPHysicsSymplecticFastMath,
                requested=true,effective=false,reason=:variable_resolution_backend))
        end
        for (option,requested_value,effective_value) in (
                (:GPUDoublePosition,meta.GPUDoublePosition,vr_position_type === Float64 && T === Float32 ? true : meta.GPUDoublePosition),
                (:GPUInteractionFastMath,meta.GPUInteractionFastMath,effective.interaction_fastmath),
                (:GPUPartitionedCellList,meta.GPUPartitionedCellList,effective.partitioned_cell_list),
                (:GPURadialInteractions,meta.GPURadialInteractions,false),
                (:GPUSymmetricInteractions,meta.GPUSymmetricInteractions,false),
                (:GPUFuseCorrector,meta.GPUFuseCorrector,false),
                (:GPUScalarSPSViscosity,meta.GPUScalarSPSViscosity,false),
                (:GPUPreloadInteractionTypes,meta.GPUPreloadInteractionTypes,false),
                (:GPUCacheInteractionFields,meta.GPUCacheInteractionFields,false),
                (:GPUBoundaryForces,meta.GPUBoundaryForces,effective.boundary_forces),
                (:GPUOutputBufferBytes,meta.GPUOutputBufferBytes,0),
                (:GPULanesPerParticle,meta.GPULanesPerParticle,1),
                (:GPUMaxStepsPerSync,meta.GPUMaxStepsPerSync,effective.max_steps_per_sync))
            requested_value == effective_value && continue
            push!(fallbacks,(;option,requested=requested_value,effective=effective_value,reason=:variable_resolution_backend))
        end
    end
    if requested.periodic_images && meta.Periodicity !== nothing && !effective.periodic_images
        reason = B !== NoMDBC ? :unsupported_boundary_mode :
            meta.TimeSteppingMode isa DualSPHysicsSymplectic && meta.TimeSteppingMode.cache_periodic_queries ? :query_cache_selected :
            meta.TimeSteppingMode isa DualSPHysicsSymplectic && !meta.TimeSteppingMode.periodic_images ? :scheme_selected_queries :
            :period_not_larger_than_twice_support
        push!(fallbacks,(;option=:GPUPeriodicImages,requested=true,effective=false,reason))
    end
    if meta.VariableResolution === nothing && requested.radial_interactions && !effective.radial_interactions
        push!(fallbacks, (; option = :GPURadialInteractions, requested = true, effective = false,
            reason = :unsupported_kernel_or_models))
    end
    if meta.VariableResolution === nothing && requested.symmetric_interactions && !effective.symmetric_interactions
        sym_reason = meta.GPUTensileInstabilityControl ? :unsupported_tic :
            !options.radial ? :requires_radial_interactions :
            !symmetric_supported ? :unsupported_kernel_or_models :
            T !== Float32 || position_type !== Float32 ? :requires_float32_positions :
            !(B === NoMDBC || B === SimpleMDBC) ? :unsupported_boundary_mode :
            S !== NoShifting || K !== NoKernelOutput ? :unsupported_shifting_or_kernel_output :
            meta.Periodicity !== nothing ? :unsupported_periodicity :
            meta.TimeSteppingMode isa DualSPHysicsSymplectic ? :unsupported_time_stepping :
            meta.GPUSparseGrid ? :requires_dense_grid :
            :unsupported_configuration
        push!(fallbacks, (; option = :GPUSymmetricInteractions, requested = true, effective = false,
            reason = sym_reason))
    end
    if meta.VariableResolution === nothing && requested.fuse_corrector && !effective.fuse_corrector
        fc_reason = use_symmetric ? :symmetric_interactions_selected :
            !meta.GPUInteractionFastMath ? :requires_interaction_fastmath :
            meta.GPULegacyTimestep ? :requires_pairwise_timestep :
            S !== NoShifting ? :unsupported_shifting_mode :
            !(B === NoMDBC || B === SimpleMDBC || B <: ClonedPressureBoundary) ? :unsupported_boundary_mode :
            meta.Periodicity !== nothing ? :unsupported_periodicity :
            meta.GPUTimestepDiagnosticsEvery != 0 ? :unsupported_timestep_diagnostics :
            :unsupported_time_stepping
        push!(fallbacks, (; option = :GPUFuseCorrector, requested = true, effective = false,
            reason = fc_reason))
    end
    if meta.VariableResolution === nothing && requested.scalar_sps_viscosity && !effective.scalar_sps_viscosity
        push!(fallbacks, (; option = :GPUScalarSPSViscosity, requested = true, effective = false,
            reason = :unsupported_kernel_or_viscosity))
    end
    if requested.use_graph && !effective.use_graph
        push!(fallbacks, (; option = :GPUUseGraph, requested = true, effective = false,
            reason = :synchronized_timers))
    end
    if meta.VariableResolution === nothing && requested.preload_interaction_types && !effective.preload_interaction_types
        push!(fallbacks, (; option = :GPUPreloadInteractionTypes, requested = true, effective = false,
            reason = options.radial ? :radial_diffusion_selected : :unsupported_diffusion_model))
    end
    return (; requested, capabilities, effective, fallbacks = Tuple(fallbacks))
end

function _format_named_tuple(@nospecialize(nt::NamedTuple))::String
    ks = keys(nt)
    n = length(ks)
    n == 0 && return "NamedTuple()"
    io = IOBuffer()
    print(io, '(')
    for i in 1:n
        i > 1 && print(io, ", ")
        k = ks[i]
        v = getfield(nt, i)
        print(io, k, " = ")
        if v isa NamedTuple
            print(io, _format_named_tuple(v))
        else
            show(io, v)
        end
    end
    n == 1 && print(io, ',')
    print(io, ')')
    return String(take!(io))
end

function configuration_snapshot(@nospecialize(state))
    configuration = state.configuration
    configuration === nothing && return nothing
    graph_batches, direct_batches = state.graph_batches, state.direct_batches
    path = graph_batches > 0 ? (direct_batches > 0 ? :mixed : :cuda_graph) :
        (direct_batches > 0 ? :direct : :not_run)
    execution = (; path, graph_batches, direct_batches, graph_capture_failures = state.graph_capture_failures)
    fallbacks = configuration.fallbacks
    if state.graph_capture_failures > 0
        fallbacks = (fallbacks..., (; option = :GPUUseGraph, requested = true, effective = :direct_batches,
            reason = :graph_capture_failed,
            detail = something(state.graph_capture_error, "CUDA invalidated capture without exposing an underlying exception.")))
    end
    return merge(configuration, (; fallbacks, execution))
end

function log_effective_configuration(@nospecialize(logger), @nospecialize(configuration); phase::AbstractString, to_console::Bool = true)
    configuration === nothing && return nothing
    e = configuration.effective
    lines = String[
        "Effective GPU configuration ($phase):",
        "Requested GPU options: $(_format_named_tuple(configuration.requested))",
        "Supported specializations: $(_format_named_tuple(configuration.capabilities))",
        "SPH kernel: $(e.sph_kernel); interaction kernel: $(e.interaction_kernel), path=$(e.interaction_path), scalar_sps=$(e.scalar_sps_viscosity)",
        "Density diffusion: $(e.density_diffusion_model), operator=$(e.density_diffusion_operator); viscosity: $(e.viscosity_model), path=$(e.viscosity_path)",
        "Numerical configuration: $(_format_named_tuple(e))",
    ]
    for fallback in configuration.fallbacks
        push!(lines, "Configuration fallback: $(fallback.option), requested=$(fallback.requested), effective=$(fallback.effective), reason=$(fallback.reason)")
        if hasproperty(fallback, :detail)
            push!(lines, "Capture failure detail: $(fallback.detail)")
        end
    end
    if hasproperty(configuration, :execution)
        push!(lines, "Observed GPU execution: $(_format_named_tuple(configuration.execution))")
    end
    report_logger = to_console ? logger.Logger :
        FormatLogger((io, args) -> println(io, args.message), logger.LoggerIo)
    with_logger(report_logger) do
        for line in lines
            @info line
        end
    end
    return nothing
end

end # module
