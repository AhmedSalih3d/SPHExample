# Included in GPUDualDevice.jl

#---------------------------------------------------------------
# Host output stitching (owned particles only -> merged SimParticles)
#---------------------------------------------------------------

function _dual_gather_owned_to_host!(SimParticles::StructArray,
                                     ranks::Tuple{DualRankState{D, T, TP, I, G}, DualRankState{D, T, TP, I, G}},
                                     fields::Tuple, origin::SVector{D, Float64}) where {D, T, TP, I, G}
    n1, n2 = ranks[1].n_owned, ranks[2].n_owned
    n_total = n1 + n2
    length(SimParticles) == n_total ||
        throw(DimensionMismatch("Dual-GPU owned particle count ($n_total = $n1 + $n2) differs from host SimParticles ($(length(SimParticles)))"))

    need_ghosts = any(f -> f in (:GhostPoints, :GhostNormals), fields)
    # Gather owned particles into contiguous rank staging buffers on both GPUs in parallel,
    # then download into disjoint slices of `SimParticles` (1:n1 and n1+1:n_total).
    for r_idx in 1:2
        r = ranks[r_idx]
        n = r.n_owned
        n == 0 && continue
        CUDA.device!(r.dev) do
            CUDA.stream!(r.compute_stream) do
                r.out_pos = _ensure_cuvec!(r.out_pos, n)
                @cuda threads=256 blocks=cld(n, 256) dual_pack_vec_kernel!(
                    r.out_pos, r.gpu.Position, r.owned_indices, Int32(n), nothing)
                if need_ghosts && !isempty(r.gpu.GhostPoints)
                    r.out_gp = _ensure_cuvec!(r.out_gp, n)
                    r.out_gn = _ensure_cuvec!(r.out_gn, n)
                    @cuda threads=256 blocks=cld(n, 256) dual_expand_owned_ghosts_kernel!(
                        r.out_gp, r.out_gn, r.gpu.GhostPoints, r.gpu.GhostNormals,
                        r.gpu.BoundarySlot, r.owned_indices, Int32(n))
                end
            end
        end
    end

    # Copy Position (unshifting origin back to world coordinates) and all requested fields.
    offsets = (0, n1)
    HostPosType = eltype(eltype(SimParticles.Position))
    for r_idx in 1:2
        r = ranks[r_idx]
        n = r.n_owned
        n == 0 && continue
        off = offsets[r_idx]
        CUDA.device!(r.dev) do
            CUDA.synchronize(r.compute_stream)
            # Position
            dst_pos = SimParticles.Position
            if iszero(origin) && HostPosType === eltype(eltype(r.out_pos))
                copyto!(dst_pos, off + 1, r.out_pos, 1, n)
            else
                p_host = Array(view(r.out_pos, 1:n))
                if iszero(origin)
                    @inbounds for k in 1:n
                        dst_pos[off + k] = SVector{D, HostPosType}(p_host[k])
                    end
                else
                    @inbounds for k in 1:n
                        dst_pos[off + k] = SVector{D, HostPosType}(SVector{D, Float64}(p_host[k]) + origin)
                    end
                end
            end

            for f in fields
                if f === :Velocity
                    r.out_vec = _ensure_cuvec!(r.out_vec, n)
                    CUDA.stream!(r.compute_stream) do
                        @cuda threads=256 blocks=cld(n, 256) dual_pack_vec_kernel!(
                            r.out_vec, r.gpu.Velocity, r.owned_indices, Int32(n), nothing)
                    end
                    CUDA.synchronize(r.compute_stream)
                    copyto!(SimParticles.Velocity, off + 1, r.out_vec, 1, n)
                elseif f === :Density
                    r.out_scalar = _ensure_cuvec!(r.out_scalar, n)
                    CUDA.stream!(r.compute_stream) do
                        @cuda threads=256 blocks=cld(n, 256) dual_pack_vec_kernel!(
                            r.out_scalar, r.gpu.Density, r.owned_indices, Int32(n), nothing)
                    end
                    CUDA.synchronize(r.compute_stream)
                    copyto!(SimParticles.Density, off + 1, r.out_scalar, 1, n)
                elseif f === :Pressure && hasproperty(SimParticles, :Pressure)
                    r.out_scalar = _ensure_cuvec!(r.out_scalar, n)
                    CUDA.stream!(r.compute_stream) do
                        @cuda threads=256 blocks=cld(n, 256) dual_pack_vec_kernel!(
                            r.out_scalar, r.sup.dρdtI, r.owned_indices, Int32(n), nothing)
                    end
                    CUDA.synchronize(r.compute_stream)
                    copyto!(SimParticles.Pressure, off + 1, r.out_scalar, 1, n)
                elseif f === :Acceleration
                    r.out_vec = _ensure_cuvec!(r.out_vec, n)
                    CUDA.stream!(r.compute_stream) do
                        @cuda threads=256 blocks=cld(n, 256) dual_pack_vec_kernel!(
                            r.out_vec, r.gpu.Acceleration, r.owned_indices, Int32(n), nothing)
                    end
                    CUDA.synchronize(r.compute_stream)
                    copyto!(SimParticles.Acceleration, off + 1, r.out_vec, 1, n)
                elseif f === :ID
                    r.out_id = _ensure_cuvec!(r.out_id, n)
                    CUDA.stream!(r.compute_stream) do
                        @cuda threads=256 blocks=cld(n, 256) dual_pack_vec_kernel!(
                            r.out_id, r.gpu.ID, r.owned_indices, Int32(n), nothing)
                    end
                    CUDA.synchronize(r.compute_stream)
                    if eltype(SimParticles.ID) === eltype(r.out_id)
                        copyto!(SimParticles.ID, off + 1, r.out_id, 1, n)
                    else
                        ids_h = Array(view(r.out_id, 1:n))
                        dst_id = SimParticles.ID
                        @inbounds for k in 1:n
                            dst_id[off + k] = ids_h[k]
                        end
                    end
                elseif f === :Type
                    r.out_type = _ensure_cuvec!(r.out_type, n)
                    CUDA.stream!(r.compute_stream) do
                        @cuda threads=256 blocks=cld(n, 256) dual_pack_vec_kernel!(
                            r.out_type, r.gpu.Type, r.owned_indices, Int32(n), nothing)
                    end
                    CUDA.synchronize(r.compute_stream)
                    copyto!(SimParticles.Type, off + 1, r.out_type, 1, n)
                elseif f === :GroupMarker
                    r.out_grp = _ensure_cuvec!(r.out_grp, n)
                    CUDA.stream!(r.compute_stream) do
                        @cuda threads=256 blocks=cld(n, 256) dual_pack_vec_kernel!(
                            r.out_grp, r.gpu.GroupMarker, r.owned_indices, Int32(n), nothing)
                    end
                    CUDA.synchronize(r.compute_stream)
                    if eltype(SimParticles.GroupMarker) === eltype(r.out_grp)
                        copyto!(SimParticles.GroupMarker, off + 1, r.out_grp, 1, n)
                    else
                        grps_h = Array(view(r.out_grp, 1:n))
                        dst_grp = SimParticles.GroupMarker
                        @inbounds for k in 1:n
                            dst_grp[off + k] = grps_h[k]
                        end
                    end
                elseif f === :Kernel && !isempty(r.gpu.Kernel)
                    r.out_scalar = _ensure_cuvec!(r.out_scalar, n)
                    CUDA.stream!(r.compute_stream) do
                        @cuda threads=256 blocks=cld(n, 256) dual_pack_vec_kernel!(
                            r.out_scalar, r.gpu.Kernel, r.owned_indices, Int32(n), nothing)
                    end
                    CUDA.synchronize(r.compute_stream)
                    copyto!(SimParticles.Kernel, off + 1, r.out_scalar, 1, n)
                elseif f === :KernelGradient && !isempty(r.gpu.KernelGradient)
                    r.out_vec = _ensure_cuvec!(r.out_vec, n)
                    CUDA.stream!(r.compute_stream) do
                        @cuda threads=256 blocks=cld(n, 256) dual_pack_vec_kernel!(
                            r.out_vec, r.gpu.KernelGradient, r.owned_indices, Int32(n), nothing)
                    end
                    CUDA.synchronize(r.compute_stream)
                    copyto!(SimParticles.KernelGradient, off + 1, r.out_vec, 1, n)
                elseif f === :GhostPoints && !isempty(r.gpu.GhostPoints)
                    dst_gp = SimParticles.GhostPoints
                    if iszero(origin) && HostPosType === eltype(eltype(r.out_gp))
                        copyto!(dst_gp, off + 1, r.out_gp, 1, n)
                    else
                        gp_h = Array(view(r.out_gp, 1:n))
                        if iszero(origin)
                            @inbounds for k in 1:n
                                dst_gp[off + k] = SVector{D, HostPosType}(gp_h[k])
                            end
                        else
                            @inbounds for k in 1:n
                                v = gp_h[k]
                                dst_gp[off + k] = iszero(v) ? zero(SVector{D, HostPosType}) :
                                    SVector{D, HostPosType}(SVector{D, Float64}(v) + origin)
                            end
                        end
                    end
                elseif f === :GhostNormals && !isempty(r.gpu.GhostNormals)
                    copyto!(SimParticles.GhostNormals, off + 1, r.out_gn, 1, n)
                end
            end
        end
    end
    return nothing
end

#---------------------------------------------------------------
# Main Dual-GPU RunSimulation backend (`SPHCellList.run_dual_gpu`)
#---------------------------------------------------------------

function _validate_dual_gpu_run(SimDualGPU::DualGPUConfig, SimGeometry,
                                SimMetaData::SimulationMetaData{D, T, SMode, KMode, BMode, LMode},
                                SimKernel, SimViscosity, SimDensityDiffusion,
                                SimParticles, SimTimeStepping, SimRigidBodyDynamics,
                                SimOpenBoundaries, SimDivergenceCleaning, SimConservativePressure,
                                SimDensityObserver, SimStateSampling, SimOutputClipTimes,
                                SimRotation, SimMotion, SimExternalForces, SimDamping) where {D, T, SMode, KMode, BMode, LMode}
    D in (2, 3) || throw(ArgumentError("DualGPU requires 2D or 3D simulation, got D=$D"))
    validate_shifting(SMode, SimTimeStepping, SimMetaData.VariableResolution)
    sample_floating = SimStateSampling !== nothing && get(SimStateSampling, :floating_history, false)
    if SimStateSampling !== nothing
        times = SimStateSampling.times
        !isempty(times) && all(isfinite, times) && all(>(0), diff(times)) &&
            SimMetaData.TotalTime < first(times) && last(times) <= SimMetaData.SimulationTime ||
            throw(ArgumentError("State sampling requires strictly increasing deadlines within the run"))
    end
    if SimOutputClipTimes !== nothing
        outputs = SimMetaData.OutputTimes
        SimMetaData.GPUClipTimeStepToOutput && SimTimeStepping isa SymplecticTimeStepping &&
            SimOpenBoundaries === nothing && outputs isa Vector{Float64} && !isempty(SimOutputClipTimes) &&
            all(>(0), diff(SimOutputClipTimes)) && first(SimOutputClipTimes) > 0 &&
            last(SimOutputClipTimes) == SimMetaData.SimulationTime && all(in(outputs), SimOutputClipTimes) ||
            throw(ArgumentError("SimOutputClipTimes requires standard clipped symplectic output and an increasing subset of OutputTimes ending at SimulationTime"))
    end
    !(SimTimeStepping isa ISPHTimeStepping) && !SimMetaData.GPULegacyTimestep && SimMetaData.GPUTimestepDiagnosticsEvery > 0 &&
        throw(ArgumentError("Pairwise timestep limiter provenance is not implemented; set GPULegacyTimestep=true for the legacy diagnostic"))
    validate_cleaning(SimDivergenceCleaning, SimMetaData, SimKernel, SimTimeStepping;
        open_boundary = SimOpenBoundaries, floating = any(g -> g.Type == Floating, SimGeometry))
    if BMode <: WallContactMDBC
        SimMetaData.Periodicity === nothing &&
            (SimTimeStepping isa SymplecticTimeStepping || SimTimeStepping isa ISPHTimeStepping) &&
            (SMode === NoShifting || SMode <: ConsistentShifting) ||
            throw(ArgumentError("$BMode requires uniform, nonperiodic symplectic or ISPH stepping with NoShifting or ConsistentShifting"))
    end
    if SimOpenBoundaries !== nothing
        is_isph_open = SimTimeStepping isa ISPHTimeStepping
        supported_open_mode = (SimOpenBoundaries isa OpenChannel{T} && (BMode in (NoMDBC, SalihBC) || (is_isph_open && BMode in (SimpleMDBC, UpdatedMDBC, FreeSlipMDBC)))) ||
            (SimOpenBoundaries isa ImpingingJet{T} && (BMode in (SimpleMDBC, UpdatedMDBC, SalihBC) || (is_isph_open && BMode in (NoMDBC, FreeSlipMDBC))))
        supported_open_mode |= SimOpenBoundaries isa SpinningInlet{T} && !is_isph_open && BMode === NoMDBC
        valid_dims = SimOpenBoundaries isa SpinningInlet ? D == 3 : SimOpenBoundaries isa OpenChannel ? D in (2, 3) : D == 2
        supported_open_mode && valid_dims && SMode === NoShifting &&
            SimMetaData.Periodicity === nothing && !SimMetaData.GPUFixedGrid &&
            !(SimTimeStepping isa DualSPHysicsSymplectic) && SimMetaData.TotalTime == 0 && SimMetaData.Iteration == 0 &&
            SimMotion === nothing && SimRotation === nothing &&
            SimExternalForces === nothing && SimDamping === nothing ||
            throw(ArgumentError("Open boundaries require matching precision, a nonperiodic expanding grid, no shifting and no prescribed/external particle motion."))
    end
    if SimRigidBodyDynamics !== nothing
        SimRigidBodyDynamics isa RigidBodyDynamics || throw(ArgumentError("SimRigidBodyDynamics must be RigidBodyDynamics or nothing"))
        D in (2, 3) && SimMetaData.Periodicity === nothing ||
            throw(ArgumentError("native multibody dynamics requires nonperiodic, single-resolution 2D or 3D"))
        SimTimeStepping isa DualSPHysicsSymplectic && throw(ArgumentError("native multibody dynamics requires the standard symplectic or single-neighbor integrator"))
        SimRigidBodyDynamics.max_timestep === nothing || SimMetaData.GPUTimestepDiagnosticsEvery == 0 ||
            throw(ArgumentError("SPH acoustic/force timestep diagnostics do not support the native rigid timestep controller"))
    end
    if SimMetaData.GPUTensileInstabilityControl && (SimTimeStepping isa DualSPHysicsSymplectic)
        throw(ArgumentError("GPUTensileInstabilityControl requires uniform-resolution SymplecticTimeStepping, SingleNeighborTimeStepping, or RK4TimeStepping"))
    end
    SimRotation === nothing || (D == 2 && BMode === NoMDBC && SimMetaData.Periodicity === nothing) ||
        throw(ArgumentError("SimRotation currently requires a nonperiodic 2D DBC case (NoMDBC)"))
    SimMotion === nothing || (D in (2, 3) &&
        (BMode === NoMDBC || BMode === SimpleMDBC || BMode <: ClonedPressureBoundary)) ||
        throw(ArgumentError("SimMotion requires 2D/3D DBC, SimpleMDBC or a cloned-pressure boundary"))
    SimMotion === nothing || !(BMode === SimpleMDBC) || validate_simple_mdbc_motion(SimMotion, BMode)
    validate_periodic_motion(SimMotion, SimMetaData.Periodicity)
    if SimTimeStepping isa DualSPHysicsSymplectic
        (BMode === NoMDBC && KMode === NoKernelOutput &&
            SimKernel.kernel isa WendlandC2 && SimViscosity isa Union{ArtificialViscosity, Laminar} &&
            SimDensityDiffusion isa AbstractFourtakasDiffusion && SimExternalForces === nothing &&
            !SimMetaData.GPUFixedGrid && !SimMetaData.GPUCacheInteractionFields &&
            !SimMetaData.GPUBoundaryForces && SimMetaData.GPULanesPerParticle == 1 &&
            SimMetaData.GPUTimestepDiagnosticsEvery == 0 &&
            SimMetaData.GPUDoublePosition && all(g -> g.Type != Floating && g.Motion === nothing, SimGeometry)) ||
            throw(ArgumentError("DualSPHysicsSymplectic requires double-position DBC, Wendland C2, artificial or laminar viscosity, Fourtakas inner diffusion, a dynamic grid, direct steps and no external forces/floating bodies"))
    end
    return nothing
end

function SPHCellList.run_dual_gpu(;
        SimDualGPU::DualGPUConfig,
        SimGeometry, SimMetaData, SimConstants, SimKernel, SimLogger, SimParticles,
        SimViscosity, SimDensityDiffusion, SimTimeStepping, ParticleNormalsPath = nothing,
        SimMeasurements = nothing, SimExternalForces = nothing, SimRigidBodyDynamics = nothing,
        SimOpenBoundaries = nothing, SimDamping = nothing, SimDivergenceCleaning = nothing,
        SimConservativePressure = nothing,
        SimDensityObserver = nothing, SimStateSampling = nothing, SimOutputClipTimes = nothing,
        SimRotation = nothing, SimMotion = nothing,
        ParaviewPressureRange = nothing, SimL2Policy = nothing,
        SimLiveViewer = nothing, SimRestart = nothing)

    if SimTimeStepping isa ISPHTimeStepping && SimTimeStepping.pressure_warm_start === :balanced_extrapolate
        throw(ArgumentError("ISPH pressure_warm_start = :balanced_extrapolate is not supported by the DualGPU solver"))
    end
    if SimRestart !== nothing && (SimRigidBodyDynamics !== nothing || any(g -> g.Type == Floating || g.Floating !== nothing, SimGeometry))
        throw(ArgumentError("Floating-body restart is not supported on dual GPU; use the single-GPU solver."))
    end

    # Delegate VariableResolution runs to the dedicated two-GPU coarse/fine VariableResolution backend!
    if SimMetaData.VariableResolution !== nothing
        return run_dual_variable_resolution(; SimDualGPU, SimGeometry, SimMetaData, SimConstants,
            SimKernel, SimLogger, SimParticles, SimViscosity, SimDensityDiffusion, SimTimeStepping,
            ParticleNormalsPath, SimMeasurements, SimExternalForces, SimDamping, SimRotation,
            SimMotion, ParaviewPressureRange, SimStateSampling, SimLiveViewer)
    end

    Dimensions, FloatType, SMode, KMode, BMode, LMode = typeof(SimMetaData).parameters
    is_isph = SimTimeStepping isa ISPHTimeStepping
    is_rk4 = SimTimeStepping isa RK4TimeStepping
    is_dual_symp = SimTimeStepping isa DualSPHysicsSymplectic
    if is_isph && !hasproperty(SimParticles, :Pressure)
        SimParticles = StructArray(merge(components(SimParticles), (; Pressure = zeros(FloatType, length(SimParticles)))))
    end
    if SimRestart !== nothing
        checkpoint = SimRestart isa AbstractString ? load_restart_checkpoint(SimRestart) : SimRestart
        prepare_restart!(SimParticles, SimMetaData, checkpoint;
            SimConstants, SimKernel, SimViscosity, SimDensityDiffusion, SimTimeStepping)
    end
    builder_cancel = get(task_local_storage(), :sph_builder_cancel, nothing)
    if builder_cancel === nothing || SimLiveViewer !== nothing
        SimLiveViewer = resolve_live_viewer(SimLiveViewer)
    end
    _validate_dual_gpu_run(SimDualGPU, SimGeometry, SimMetaData, SimKernel, SimViscosity,
        SimDensityDiffusion, SimParticles, SimTimeStepping, SimRigidBodyDynamics,
        SimOpenBoundaries, SimDivergenceCleaning, SimConservativePressure,
        SimDensityObserver, SimStateSampling, SimOutputClipTimes, SimRotation, SimMotion,
        SimExternalForces, SimDamping)

    dev_info = _resolve_dual_devices(SimDualGPU)
    dev0, dev1 = dev_info.devs
    ctx0, ctx1 = dev_info.ctxs
    transfer_mode = dev_info.transfer_mode

    SimulationLoggerConfiguration.start_runtime!(SimLogger, SimMetaData.TotalTime)
    initial_time = Float64(SimMetaData.TotalTime)
    initial_steps = Int(SimMetaData.Iteration)
    HourGlass = SimMetaData.HourGlass
    SimMetaData.TimeSteppingMode = SimTimeStepping
    StoreLogOutput = LMode === StoreLog
    PositionType = position_float_type(SimMetaData)
    HostPositionType = host_position_float_type(SimMetaData)
    NumberOfPoints = length(SimParticles)::Int
    UseMDBC = BMode !== NoMDBC
    is_salih = BMode === SalihBC
    need_ghost_geom = UseMDBC && !is_salih
    boundary_mode = BMode()
    cloned_boundary = BMode <: ClonedPressureBoundary
    no_penetration = BMode === UpdatedMDBCNoPenetration
    free_slip_contact = BMode === FreeSlipMDBCNoPenetration
    SingleNeighbor = SimTimeStepping isa SingleNeighborTimeStepping
    FlagKernel = Val(KMode === StoreKernelOutput)
    FlagShift = Val((SMode <: PlanarShifting || SMode <: ConsistentShifting) ? SMode : false)
    need_grad_c = (SMode !== NoShifting) || SimMetaData.GPUTensileInstabilityControl
    need_div_r = false
    consistent_shift = SMode <: ConsistentShifting
    antuono = SimDensityDiffusion isa AntuonoDensityDiffusion
    has_rotation = SimRotation !== nothing || SimMotion !== nothing
    has_floating_geom = any(g -> g.Type == Floating || g.Floating !== nothing, SimGeometry)
    has_floating = has_floating_geom || SimRigidBodyDynamics !== nothing
    has_cleaning = SimDivergenceCleaning !== nothing
    has_cp = SimConservativePressure !== nothing
    has_open = SimOpenBoundaries !== nothing
    GPUConservativePressure.validate_conservative_pressure(SimConservativePressure; dual_gpu = true,
        rk4 = SimTimeStepping isa RK4TimeStepping, open_boundaries = has_open)
    has_fixed_grid = SimMetaData.GPUFixedGrid
    has_frozen_support = has_fixed_grid || has_open || is_dual_symp || any(==(Frozen), SimParticles.Type)
    has_diagnostics = SimMetaData.GPUTimestepDiagnosticsEvery > 0
    sample_floating = SimStateSampling !== nothing && get(SimStateSampling, :floating_history, false)
    nu0_val = hasproperty(SimViscosity, :ν₀) ? SimViscosity.ν₀ : 0.0

    # Load mDBC boundary normals onto host particles (identical to single-GPU RunSimulation; skipped for SalihBC).
    if need_ghost_geom
        if ParticleNormalsPath === nothing
            all(geom -> !is_pressure_boundary(geom.Type) ||
                (hasproperty(geom.Particles, :GhostPoints) &&
                 hasproperty(geom.Particles, :GhostNormals)), SimGeometry) ||
                throw(ArgumentError("$(BMode) requires ParticleNormalsPath or geometry ghost fields."))
        else
            points, ghosts, normals = LoadBoundaryNormals(Val(Dimensions), HostPositionType, ParticleNormalsPath)
            if all(geom -> isempty(geom.CSVFile), SimGeometry)
                tol = Float64(SimConstants.dx) * 1e-3
                key(x) = ntuple(d -> round(Int, x[d] / tol), Dimensions)
                lookup = Dict(key(x) => i for (i, x) in enumerate(points))
                for i in eachindex(SimParticles.Position)
                    is_pressure_boundary(SimParticles.Type[i]) || continue
                    j = get(lookup, key(SimParticles.Position[i]), 0)
                    j > 0 || error("Boundary normals do not match generated particles.")
                    SimParticles.GhostPoints[i] = ghosts[j]
                    SimParticles.GhostNormals[i] = normals[j]
                end
            else
                for i in eachindex(ghosts)
                    SimParticles.GhostPoints[i] = ghosts[i]
                    SimParticles.GhostNormals[i] = normals[i]
                end
            end
        end
        if cloned_boundary
            for i in eachindex(SimParticles.Type)
                is_pressure_boundary(SimParticles.Type[i]) || continue
                normal = SimParticles.GhostNormals[i]
                ghost = SimParticles.GhostPoints[i]
                all(isfinite, normal) && norm(normal) > zero(FloatType) && all(isfinite, ghost) && !iszero(ghost) ||
                    error("$(BMode) requires a finite nonzero normal and ghost point for every wall particle (particle $i).")
            end
        end
    end

    # Validate & wrap initial periodic positions on host (identical to single-GPU RunSimulation).
    if SimMetaData.Periodicity !== nothing
        p = SimMetaData.Periodicity
        periodic_min_span(p) > 2 * SimKernel.H ||
            throw(ArgumentError("Periodic interval must exceed twice the kernel support radius"))
        for i in eachindex(SimParticles.Position)
            x = SimParticles.Position[i]
            if SimParticles.Type[i] == Fixed
                periodic_inside(x, p) || throw(ArgumentError("Fixed boundary particles must lie inside the periodic interval"))
                continue
            end
            SimParticles.Type[i] in (Floating, Frozen) && continue
            wrapped = wrap_periodic_position(x, p)
            SimParticles.Position[i] = wrapped
            if hasproperty(SimParticles, :GhostPoints) && !iszero(SimParticles.GhostPoints[i])
                SimParticles.GhostPoints[i] += wrapped - x
            end
        end
        for geom in SimGeometry
            geom.Type == Floating || continue
            positions = SimParticles.Position[(SimParticles.Type .== Floating) .& (SimParticles.GroupMarker .== geom.GroupMarker)]
            center = sum(positions) / length(positions)
            periodic_inside(center, p) || throw(ArgumentError("Initial floating body centers must lie inside the periodic interval"))
            radius = maximum(x -> norm(x - center), positions)
            2 * (radius + SimKernel.H) < periodic_min_span(p) ||
                throw(ArgumentError("Floating body diameter plus twice the support radius must be smaller than the periodic interval"))
        end
    end

    output_vars = resolve_output_variables!(SimMetaData)
    function _device_fields_for(vars)
        fs = Symbol[]
        for v in vars
            sym = Symbol(v)
            if sym === :Pressure
                if is_isph
                    push!(fs, :Pressure)
                else
                    push!(fs, :Density)
                end
            else
                push!(fs, sym)
            end
        end
        return unique!(fs)
    end
    measurement_raw = SimMeasurements === nothing || !has_measurements(SimMeasurements) ?
        Symbol[] : required_particle_fields(SimMeasurements)
    download_fields = Tuple(_device_fields_for(vcat(Symbol.(output_vars), measurement_raw)))
    if SimLiveViewer !== nothing
        lv_req = is_isph ? [:Velocity, :Density, :Pressure, :Type, :GroupMarker] : [:Velocity, :Density, :Type, :GroupMarker]
        download_fields = Tuple(unique(vcat(collect(download_fields), lv_req)))
    end
    all_final_fields = Tuple(unique(vcat(
        [:Velocity, :Density, :ID, :Type, :GroupMarker, :Acceleration],
        is_isph ? [:Pressure] : Symbol[],
        KMode === StoreKernelOutput ? [:Kernel, :KernelGradient] : Symbol[],
        need_ghost_geom ? [:GhostPoints, :GhostNormals] : Symbol[],
    )))

    # Shared coordinate origin across BOTH GPUs.
    use_origin_shift = origin_shift_enabled(SimMetaData) && !is_dual_symp && (SimStateSampling === nothing || sample_floating)
    origin = use_origin_shift ? compute_position_origin(SimParticles.Position) : zero(SVector{Dimensions, Float64})
    damping = prepare_damping(SimDamping, Val(Dimensions))
    device_damping = shift_damping(damping, origin)
    device_periodicity = if SimMetaData.Periodicity === nothing || iszero(origin)
        SimMetaData.Periodicity
    else
        shift_periodic_origin(SimMetaData.Periodicity, origin)
    end

    # Prescribed motion reference coordinates & initial placement (matching single-GPU t=TotalTime).
    motion_refs_host = has_rotation ? _dual_build_rotation_refs(SimRotation, SimMotion, SimGeometry, SimParticles, origin) : nothing
    if has_rotation && !is_dual_symp
        rot_init = CUDA.device!(dev0) do
            combine_motions(SimRotation, SimMotion, SimGeometry, SimParticles; origin)
        end
        if rot_init !== nothing
            CUDA.device!(dev0) do
                pos_tmp = CuArray([SVector{Dimensions, HostPositionType}(SVector{Dimensions, Float64}(x) - origin) for x in SimParticles.Position])
                vel_tmp = CuArray(SVector{Dimensions, FloatType}.(SimParticles.Velocity))
                typ_tmp = CuArray(SimParticles.Type)
                grp_tmp = CuArray(SimParticles.GroupMarker)
                id_tmp = CuArray(SimParticles.ID)
                launch_rotation!(rot_init, pos_tmp, vel_tmp, typ_tmp, grp_tmp, id_tmp, HostStep(zero(FloatType), initial_time))
                p_h = Array(pos_tmp); v_h = Array(vel_tmp)
                for i in 1:NumberOfPoints
                    SimParticles.Position[i] = iszero(origin) ? p_h[i] : SVector{Dimensions, HostPositionType}(SVector{Dimensions, Float64}(p_h[i]) + origin)
                    SimParticles.Velocity[i] = v_h[i]
                end
            end
        end
    end

    # Resolve split axis & initial cut (in shifted device coordinates).
    split_axis, cut_dev = _choose_initial_split(SimParticles, SimKernel, origin, SimDualGPU)
    per_plan = _dual_periodic_plan(device_periodicity, split_axis, Val(Dimensions))
    if per_plan.split_wraps
        cut_dev = clamp(cut_dev, per_plan.split_lo + Float64(SimKernel.H), per_plan.split_hi - Float64(SimKernel.H))
    end
    initial_cut_world = cut_dev + origin[split_axis]

    # Global fixed grid bounds when GPUFixedGrid = true
    fixed_grid_cfg = if has_fixed_grid
        exp_flags = periodic_expansion_flags(device_periodicity, SimMetaData.GPUGridExpansion)
        _build_global_fixed_grid(SimParticles, origin, PositionType, PositionType(SimKernel.H⁻¹),
            SimMetaData.GPUCellSubdivision, SimMetaData.GPUXCellSubdivision, exp_flags)
    else
        nothing
    end

    # Resolve GPU execution options cleanly (matching single-GPU configuration semantics).
    base_cfg = effective_configuration(SimMetaData, SimKernel, SimDensityDiffusion, SimViscosity;
        particle_count = cld(NumberOfPoints, 2))
    eff = base_cfg.effective
    has_motion_details = any(g -> g.Motion !== nothing, SimGeometry) && any(==(Moving), SimParticles.Type)
    motion_stub = (; active = has_motion_details)
    ext_stub = SimExternalForces === nothing ? () : (SimExternalForces,)
    flt_stub = has_floating ? (; active = true) : nothing
    rot_stub = has_rotation ? true : nothing
    open_stub = has_open ? true : nothing
    cln_stub = has_cleaning ? true : nothing
    cp_stub = has_cp ? true : nothing
    diag_stub = has_diagnostics ? true : nothing
    no_simple_extra = !is_isph && !is_rk4 && !is_dual_symp && !has_rotation && !has_floating &&
                      !has_cleaning && !has_cp && !has_open && !per_plan.active && !has_fixed_grid &&
                      !has_diagnostics && SimDensityObserver === nothing && SimOutputClipTimes === nothing &&
                      SimStateSampling === nothing
    fuse_predictor = no_simple_extra && predictor_fusion_enabled(SimMetaData;
        motion = motion_stub, floating = flt_stub, external_forces = ext_stub,
        rotation = rot_stub, open_boundary = open_stub, divergence_cleaning = cln_stub,
        conservative_pressure = cp_stub,
        symmetric_interactions = false, lanes = eff.lanes_per_particle, kernel = SimKernel)
    fuse_corrector = no_simple_extra && corrector_fusion_enabled(SimMetaData;
        motion = motion_stub, floating = flt_stub, external_forces = ext_stub,
        rotation = rot_stub, open_boundary = open_stub, damping = device_damping,
        divergence_cleaning = cln_stub, conservative_pressure = cp_stub,
        density_observer = SimDensityObserver, diagnostics = diag_stub,
        symmetric_interactions = false, lanes = eff.lanes_per_particle, kernel = SimKernel)
    can_map_both = dev_info.can_map_host_memory[1] && dev_info.can_map_host_memory[2]
    use_zero_copy_stats = SimDualGPU.zero_copy_stats &&
        (transfer_mode === :same_device || (transfer_mode === :host_staged && can_map_both))
    can_map_cp_dots = SimDualGPU.zero_copy_stats &&
        (transfer_mode === :same_device || can_map_both)
    has_rigid_contacts = SimRigidBodyDynamics !== nothing && SimRigidBodyDynamics.contacts !== nothing
    use_cp_graph = SimMetaData.GPUUseGraph &&
                   !SimMetaData.GPUSyncTimers &&
                   !is_isph && !is_rk4 && !is_dual_symp && !has_cleaning && !has_open &&
                   !per_plan.active && !has_fixed_grid && !has_diagnostics &&
                   !has_rigid_contacts && SimDensityObserver === nothing &&
                   SimOutputClipTimes === nothing && SimStateSampling === nothing &&
                   (!has_cp || can_map_cp_dots) &&
                   (has_cp || antuono || consistent_shift || has_rotation || has_floating) &&
                   (!has_cp || (SimConservativePressure.solve_every <= 1 &&
                                SimConservativePressure.pressure_projection_every <= 1))
    use_graph = (no_simple_extra && SimMetaData.GPUUseGraph && !SimMetaData.GPUSyncTimers && !antuono && !consistent_shift) || use_cp_graph
    # Advanced modes with per-step host checks (periodic wrap, open events, cleaning/uncaptured CP dots, rigid contacts, observer)
    # run 1 step per readback; standard direct/graph modes (and unified-graph modes) batch up to GPUMaxStepsPerSync steps!
    need_single_step_sync = SimMetaData.GPUSyncTimers || has_cleaning || (has_cp && !use_cp_graph) || has_open || per_plan.active ||
                            has_fixed_grid || (has_floating && !use_cp_graph) || SimDensityObserver !== nothing || is_rk4
    kmax = need_single_step_sync ? 1 : max(1, SimMetaData.GPUMaxStepsPerSync)
    dt_sync_every = (need_single_step_sync || use_cp_graph) ? 1 : SimDualGPU.dt_sync_every
    use_dt_accum = dt_sync_every > 1
    dt_margin = use_dt_accum ? SimDualGPU.dt_sync_margin : 1.0
    orientation_invariant_diff = eff.radial_interactions ||
        !(SimDensityDiffusion isa Union{LinearDensityDiffusion, ZeroGravityLinearDensityDiffusion})
    use_zone_grid = orientation_invariant_diff &&
                    !is_salih && !has_cp && !is_isph && !has_open && !per_plan.active &&
                    !is_dual_symp && !has_fixed_grid && SimRigidBodyDynamics === nothing

    sparse = SimMetaData.GPUSparseGrid && Dimensions == 3 && !is_dual_symp && !is_isph &&
             SimMetaData.Periodicity === nothing && SimRigidBodyDynamics === nothing &&
             !has_open && SimDensityObserver === nothing

    dual_fallbacks = NamedTuple[base_cfg.fallbacks...]
    for (opt, req, eff_v) in (
            (:GPUSymmetricInteractions, SimMetaData.GPUSymmetricInteractions, false),
            (:GPUFusePredictor, SimMetaData.GPUFusePredictor, fuse_predictor),
            (:GPUFuseCorrector, SimMetaData.GPUFuseCorrector, fuse_corrector),
            (:GPUUseGraph, SimMetaData.GPUUseGraph, use_graph),
            (:GPUSparseGrid, SimMetaData.GPUSparseGrid, sparse))
        req == eff_v || push!(dual_fallbacks, (; option = opt, requested = req, effective = eff_v, reason = :dual_gpu_backend))
    end

    pack_pos4 = !is_isph && !is_dual_symp && canonical_pos4_enabled(SimMetaData)
    pack_vr = !is_isph && !is_dual_symp && canonical_vel_rho_enabled(SimMetaData)
    pack_vrp = !is_isph && !is_dual_symp && !has_cp && canonical_vel_rho_p_enabled(SimMetaData)
    use_pos_cells = !is_isph && PositionType !== FloatType
    partitioned = SimMetaData.GPUPartitionedCellList && !is_dual_symp && SimDensityObserver === nothing &&
        !(Dimensions == 2 && BMode === NoMDBC && SimMetaData.GPUBoundaryForces && !is_isph) &&
        (SimRigidBodyDynamics === nothing || any(==(Fluid), SimParticles.Type))
    cache_fields = !is_isph && !is_dual_symp && SimMetaData.GPUCacheInteractionFields
    deterministic = SimMetaData.GPUDeterministicSort
    use_sph_clip = eff.spherical_row_clip && !per_plan.active && !is_dual_symp && SimDensityObserver === nothing
    use_net_disp_rebuild = eff.net_displacement_rebuild && !is_dual_symp && SimDensityObserver === nothing
    use_cell_overflow = use_sph_clip || use_net_disp_rebuild
    rebuild_skin = FloatType(eff.rebuild_skin)
    rebuild_limit = SimKernel.h
    halo_skin_trigger = Float64(SimDualGPU.halo_skin_factor) * Float64(SimKernel.h)
    halo_skin_actual = halo_skin_trigger + (use_dt_accum ? 0.5 : 0.25) * Float64(SimKernel.h)

    stationary_walls = !has_motion_details && !has_rotation && !has_floating &&
        all(i -> SimParticles.Type[i] == Fluid || (SimParticles.Type[i] == Fixed && iszero(SimParticles.Velocity[i])),
            eachindex(SimParticles.Type))

    id_type = SimMetaData.GPUCompactBuffers && NumberOfPoints <= typemax(Int32) &&
        all(id -> 0 <= id <= typemax(Int32), SimParticles.ID) ? Int32 : eltype(SimParticles.ID)
    grp_type = SimMetaData.GPUCompactBuffers &&
        all(g -> g <= typemax(UInt16), SimParticles.GroupMarker) ? UInt16 : eltype(SimParticles.GroupMarker)

    alloc_opts = (; pack_pos4, pack_vr, pack_vrp, use_pos_cells, use_mdbc = UseMDBC,
                    cloned_boundary, salih_bc = is_salih, no_penetration, free_slip_contact,
                    fluid_wall_normals = is_salih && !is_isph && SimViscosity isa Union{Laminar, LaminarSPS},
                    store_kernel = KMode === StoreKernelOutput,
                    need_grad_c, need_div_r, cache_fields, consistent_shift, antuono, deterministic,
                    has_rotation, has_cleaning, has_cp, has_rk4 = is_rk4,
                    split_periodic = per_plan.split_wraps)

    inter_opts = (;
        threads = SimMetaData.GPUInteractionThreads,
        lanes = Val(eff.lanes_per_particle),
        bforces = Val(SimMetaData.GPUBoundaryForces),
        radial = Val(eff.radial_interactions),
        scalar_sps = Val(eff.scalar_sps_viscosity),
        preload_types = Val(eff.preload_interaction_types),
        always_inline = eff.interaction_always_inline,
        fastmath = eff.interaction_fastmath,
        short_row_bit_walk = Val(eff.short_row_bit_walk),
        mdbc_threads = eff.mdbc_threads === nothing ? SimMetaData.GPUInteractionThreads : eff.mdbc_threads,
        mdbc_lanes = Val(eff.mdbc_lanes_per_ghost === nothing ? 1 : eff.mdbc_lanes_per_ghost),
        stationary_walls,
        use_cell_overflow,
        sph_clip = Val(use_sph_clip),
        tic = Val(eff.tensile_instability_control),
        overlap_communication = SimDualGPU.overlap_communication,
        frozen_particles = has_frozen_support,
        has_floating = has_floating,
    )

    # Pre-initialize floating velocities on SimParticles if any floating body has constraints / initial velocity.
    if has_floating
        flt_host_init = CUDA.device!(dev0) do
            f = FloatingArrays(SimGeometry, SimParticles, SimConstants; position_type = PositionType, time = initial_time, origin)
            if SimRigidBodyDynamics !== nothing
                f = attach_rigid_dynamics(f, SimRigidBodyDynamics, SimParticles, SimKernel; gravity = SimConstants.g)
                initialize_rigid_velocities!(f, initial_time)
            end
            if f.constrained || f.initial_velocity
                gpu_tmp = upload_particles(SimParticles, SimMetaData; origin)
                initialize_floating_velocities!(f, gpu_tmp)
                copyto!(SimParticles.Velocity, gpu_tmp.Velocity)
            end
            f
        end
    end

    # Partition initial host particles by `cut_dev` into Rank 1 (`x[axis] < cut_dev`) and Rank 2 (`x[axis] >= cut_dev`).
    GPType = need_ghost_geom ? SVector{Dimensions, PositionType} : Nothing
    GNType = need_ghost_geom ? SVector{Dimensions, FloatType} : Nothing
    SVType = consistent_shift ? SVector{Dimensions, FloatType} : Nothing
    RPType = has_rotation ? DualMotionRef{Dimensions} : Nothing
    PSIType = has_cleaning ? FloatType : Nothing
    CPLType = has_cp ? DualCPCarry{Dimensions, FloatType} : Nothing
    COType = (no_penetration || free_slip_contact) ? SVector{Dimensions, FloatType} : Nothing
    WNType = is_salih ? SVector{Dimensions, FloatType} : Nothing
    RecT = DualParticleRecord{Dimensions, FloatType, PositionType, id_type, grp_type, GPType, GNType, SVType, RPType, PSIType, CPLType}
    BStateT = HaloBoundaryState{Dimensions, FloatType, COType, WNType}
    recs1 = RecT[]
    recs2 = RecT[]
    sizehint!(recs1, cld(NumberOfPoints, 2) + 64)
    sizehint!(recs2, cld(NumberOfPoints, 2) + 64)
    has_host_gp = hasproperty(SimParticles, :GhostPoints)
    has_host_gn = hasproperty(SimParticles, :GhostNormals)
    cut_tp = PositionType(cut_dev)
    @inbounds for i in 1:NumberOfPoints
        x_dev = SVector{Dimensions, PositionType}(SVector{Dimensions, Float64}(SimParticles.Position[i]) - origin)
        v = SVector{Dimensions, FloatType}(SimParticles.Velocity[i])
        ρ = FloatType(SimParticles.Density[i])
        a = SVector{Dimensions, FloatType}(SimParticles.Acceleration[i])
        pid = id_type(SimParticles.ID[i])
        pt = SimParticles.Type[i]
        grp = grp_type(SimParticles.GroupMarker[i])
        gp = if !need_ghost_geom
            nothing
        elseif has_host_gp && !iszero(SimParticles.GhostPoints[i])
            SVector{Dimensions, PositionType}(SVector{Dimensions, Float64}(SimParticles.GhostPoints[i]) - origin)
        else
            zero(SVector{Dimensions, PositionType})
        end
        gn = !need_ghost_geom ? nothing : (has_host_gn ? SVector{Dimensions, FloatType}(SimParticles.GhostNormals[i]) : zero(SVector{Dimensions, FloatType}))
        sv = consistent_shift ? zero(SVector{Dimensions, FloatType}) : nothing
        rp = has_rotation ? motion_refs_host[i] : nothing
        psi0 = has_cleaning ? zero(FloatType) : nothing
        cp0 = has_cp ? DualCPCarry{Dimensions, FloatType}(zero(SVector{Dimensions, FloatType}), zero(FloatType), FloatType(SimConstants.m₀)) : nothing
        init_drho_or_p = (is_isph && hasproperty(SimParticles, :Pressure)) ? FloatType(SimParticles.Pressure[i]) : zero(FloatType)
        rec = RecT(x_dev, v, ρ, a, init_drho_or_p, pid, pt, grp, gp, gn, sv, rp, psi0, cp0)
        if x_dev[split_axis] < cut_tp
            push!(recs1, rec)
        else
            push!(recs2, rec)
        end
    end

    # Activate L2 persistence policy on both GPUs if requested.
    saved_l2_limits = ntuple(2) do r_idx
        CUDA.device!(dev_info.devs[r_idx]) do
            activate_l2_set_aside!(SimL2Policy)[2]
        end
    end

    # Allocate both rank states on their respective CUDA devices!
    ranks = @timeit HourGlass "00a Dual-GPU Setup & Upload" begin
        streams = ntuple(2) do r_idx
            CUDA.device!(dev_info.devs[r_idx]) do
                (CuStream(; flags = CUDA.STREAM_NON_BLOCKING),
                 CuStream(; flags = CUDA.STREAM_NON_BLOCKING))
            end
        end
        rank_events = ntuple(2) do r_idx
            CUDA.device!(dev_info.devs[r_idx]) do
                (CuEvent(CUDA.EVENT_DISABLE_TIMING),
                 CuEvent(CUDA.EVENT_DISABLE_TIMING),
                 CuEvent(CUDA.EVENT_DISABLE_TIMING),
                 CuEvent(CUDA.EVENT_DISABLE_TIMING),
                 CuEvent(CUDA.EVENT_DISABLE_TIMING),
                 CuEvent(CUDA.EVENT_DISABLE_TIMING))
            end
        end
        peer_free_evs = ntuple(2) do r_idx
            CUDA.device!(dev_info.devs[3 - r_idx]) do
                (CuEvent(CUDA.EVENT_DISABLE_TIMING),
                 CuEvent(CUDA.EVENT_DISABLE_TIMING))
            end
        end

        mapped_bufs = (use_zero_copy_stats && transfer_mode === :host_staged) ?
            (MappedHostStats{FloatType}(6), MappedHostStats{FloatType}(6)) :
            (MappedHostStats{FloatType}(0), MappedHostStats{FloatType}(0))
        cp_dot_mapped_bufs = (SimConservativePressure !== nothing && can_map_cp_dots) ?
            (MappedHostStats{Float64}(4), MappedHostStats{Float64}(4)) :
            (MappedHostStats{Float64}(0), MappedHostStats{Float64}(0))
        cp_dot_evs = ntuple(2) do r_idx
            CUDA.device!(dev_info.devs[r_idx]) do
                (CuEvent(CUDA.EVENT_DISABLE_TIMING), CuEvent(CUDA.EVENT_DISABLE_TIMING))
            end
        end

        init_counts = (length(recs1), length(recs2))
        init_ghosts = if is_salih
            (count(r -> is_pressure_boundary(r.ptype), recs1), count(r -> is_pressure_boundary(r.ptype), recs2))
        elseif need_ghost_geom
            (count(r -> !iszero(r.ghost_point), recs1), count(r -> !iszero(r.ghost_point), recs2))
        else
            (0, 0)
        end
        ntuple(2) do r_idx
            dev = dev_info.devs[r_idx]
            ctx = dev_info.ctxs[r_idx]
            CUDA.device!(dev) do
                est_n = max(64, ceil(Int, SimDualGPU.capacity_headroom * init_counts[r_idx]) + 512)
                est_g = UseMDBC ? max(32, ceil(Int, SimDualGPU.capacity_headroom * init_ghosts[r_idx]) + 64) : 0
                backing = _allocate_rank_backing(Val(Dimensions), FloatType, PositionType, id_type, grp_type,
                    est_n, est_g; alloc_opts...)
                cl = CellListWorkspace{Dimensions, PositionType}(est_n;
                    reach = SimMetaData.GPUCellSubdivision, x_reach = SimMetaData.GPUXCellSubdivision,
                    max_cells = SimMetaData.GPUMaxCells,
                    periodicity = per_plan.local_periodicity,
                    deterministic, partitioned, sparse)
                red = ReductionWorkspace{SVector{3, FloatType}}(est_n)
                ps = (SimMetaData.GPULegacyTimestep || is_dual_symp || is_isph) ? nothing : CUDA.zeros(FloatType, 1)
                mot = MotionArrays(SimGeometry, SimParticles)
                ext = prepare_external_forces(SimExternalForces, SimParticles, Val(Dimensions), FloatType; origin)
                rot = _dual_prepare_rank_rotation(SimRotation, SimMotion, SimGeometry, SimParticles, origin, dev)
                flt = if has_floating
                    f = FloatingArrays(SimGeometry, SimParticles, SimConstants;
                        position_type = PositionType, time = initial_time, origin)
                    if SimRigidBodyDynamics !== nothing
                        f = attach_rigid_dynamics(f, SimRigidBodyDynamics, SimParticles, SimKernel; gravity = SimConstants.g)
                        initialize_rigid_velocities!(f, initial_time)
                    end
                    f
                else
                    nothing
                end
                nf_force = (flt !== nothing && flt.active) ? length(flt.force) : 0
                flt_peer = nf_force > 0 ? CUDA.zeros(FloatType, nf_force) : nothing
                flt_host = PortableHostBuffer{FloatType}(nf_force)
                rk4_flt = (is_rk4 && flt !== nothing && flt.active) ? prepare_floating_rk4(flt) : nothing
                ob = _dual_prepare_open_boundary(SimOpenBoundaries, SimParticles, SimConstants, SimKernel, SimMetaData, origin, dev)
                ds = is_dual_symp ? GPUKernels.DualStepSupport{FloatType}(est_n; dimensions = Dimensions) : nothing
                st = StepState{FloatType}(; time = initial_time, iteration = initial_steps, dx = zero(FloatType))
                cstream, kstream = streams[r_idx]
                ev_pr, ev_sd, ev_hr, ev_ud, ev_sr, ev_ss = rank_events[r_idx]
                ev_hbf, ev_sf = peer_free_evs[r_idx]
                ev_chunks = ntuple(_ -> CuEvent(CUDA.EVENT_DISABLE_TIMING), 4)
                m_loc_dev = (use_zero_copy_stats && transfer_mode === :host_staged) ? mapped_device_view(mapped_bufs[r_idx]) : nothing
                m_peer_dev = (use_zero_copy_stats && transfer_mode === :host_staged) ? mapped_device_view(mapped_bufs[3 - r_idx]) : nothing
                cp_dot_mapped = cp_dot_mapped_bufs[r_idx]
                cp_dot_mapped_dev = cp_dot_mapped.capacity > 0 ? mapped_device_view(cp_dot_mapped) : nothing
                cp_dot_mapped_peer_dev = cp_dot_mapped_bufs[3 - r_idx].capacity > 0 ? mapped_device_view(cp_dot_mapped_bufs[3 - r_idx]) : nothing
                ev_cp_rdy, ev_cp_free = cp_dot_evs[r_idx]
                cp_dot_host = (SimConservativePressure !== nothing && cp_dot_mapped_dev === nothing) ?
                    PortableHostBuffer{Float64}(2) : PortableHostBuffer{Float64}(0)
                empty_ct = ContiguousTargets(Int32(0), Int32(0))
                DualRankState{Dimensions, FloatType, PositionType, id_type, grp_type, RecT, BStateT}(
                    r_idx, dev, ctx, cstream, kstream,
                    ev_pr, ev_sd, ev_hr, ev_ud, ev_sr, ev_ss, ev_hbf, ev_sf, ev_chunks,
                    backing, nothing, nothing, cl, red, ps, mot, ext, device_damping,
                    rot, nothing, flt, flt_peer, flt_host,
                    nothing, SimDivergenceCleaning,
                    nothing, SimConservativePressure, CUDA.zeros(Float64, 2),
                    cp_dot_mapped, cp_dot_mapped_dev, cp_dot_mapped_peer_dev, ev_cp_rdy, ev_cp_free, cp_dot_host,
                    ob,
                    nothing, nothing, nothing, nothing, rk4_flt,
                    ds, per_plan.local_periodicity,
                    CuVector{SVector{Dimensions, PositionType}}(undef, 1),
                    CuVector{Int32}(undef, 1),
                    CuVector{FloatType}(undef, 1), CuVector{FloatType}(undef, 1), PortableHostBuffer{FloatType}(0),
                    CuVector{UInt8}(undef, 1), CuVector{UInt8}(undef, 1), PortableHostBuffer{UInt8}(0),
                    CuVector{UInt8}(undef, 1), CuVector{UInt8}(undef, 1), PortableHostBuffer{UInt8}(0),
                    PortableHostBuffer{Int32}(4), 0, -1,
                    CuVector{Int32}(undef, 1), CuVector{Int32}(undef, 1), CuVector{SVector{Dimensions, PositionType}}(undef, 1),
                    0, 0,
                    st, CUDA.zeros(Float64, 1), CUDA.zeros(Float64, 1),
                    CUDA.zeros(FloatType, 6), PortableHostBuffer{FloatType}(6),
                    mapped_bufs[r_idx], m_loc_dev, m_peer_dev,
                    CuArray(FloatType[zero(FloatType), FloatType(Inf), zero(FloatType), zero(FloatType), zero(FloatType), zero(FloatType)]),
                    CUDA.zeros(Int32, 1), use_zero_copy_stats,
                    CUDA.zeros(SVector{4, FloatType}, fuse_corrector ? max(1, cld(est_n * eff.lanes_per_particle, SimMetaData.GPUInteractionThreads) + 4) : 1),
                    0, 0, nothing, nothing, nothing, nothing, 0, false, true,
                    nothing, nothing, false,
                    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                    CuVector{Int32}(undef, 0), CuVector{Int32}(undef, 0), CuVector{Int32}(undef, 0),
                    CuVector{Int32}(undef, 0), CuVector{Int32}(undef, 0),
                    empty_ct, empty_ct, empty_ct, empty_ct, false,
                    CuVector{Int32}(undef, 1), CuVector{Int32}(undef, 1),
                    CuVector{Int32}(undef, 1), CuVector{Int32}(undef, 1),
                    CuVector{Int32}(undef, 1), CuVector{Int32}(undef, 1),
                    CuVector{HaloStateRecord{Dimensions, FloatType, PositionType}}(undef, 1),
                    CuVector{HaloStateRecord{Dimensions, FloatType, PositionType}}(undef, 1),
                    CuVector{FloatType}(undef, 1), CuVector{FloatType}(undef, 1),
                    CuVector{BStateT}(undef, 1),
                    CuVector{BStateT}(undef, 1),
                    CuVector{SVector{Dimensions, FloatType}}(undef, 1),
                    CuVector{SVector{Dimensions, FloatType}}(undef, 1),
                    CuVector{RecT}(undef, 1),
                    CuVector{RecT}(undef, 1), CuVector{RecT}(undef, 1),
                    CuVector{RecT}(undef, 1), CuVector{RecT}(undef, 1),
                    CuVector{Int32}(undef, 1), CuVector{Int32}(undef, 1),
                    CuVector{Int32}(undef, 1), CuVector{Int32}(undef, 1), CuVector{Int32}(undef, 1),
                    CUDA.zeros(Int32, 4), CUDA.zeros(UInt32, 1), CUDA.zeros(Int32, 1),
                    CUDA.zeros(FloatType, 6), PortableHostBuffer{FloatType}(6),
                    PortableHostBuffer{HaloStateRecord{Dimensions, FloatType, PositionType}}(0),
                    PortableHostBuffer{FloatType}(0),
                    PortableHostBuffer{BStateT}(0),
                    PortableHostBuffer{SVector{Dimensions, FloatType}}(0),
                    PortableHostBuffer{RecT}(0),
                    CuVector{Int32}(undef, 1),
                    CuVector{SVector{Dimensions, PositionType}}(undef, 1),
                    CuVector{SVector{Dimensions, FloatType}}(undef, 1),
                    CuVector{FloatType}(undef, 1),
                    CuVector{id_type}(undef, 1),
                    CuVector{ParticleType}(undef, 1),
                    CuVector{grp_type}(undef, 1),
                    CuVector{SVector{Dimensions, PositionType}}(undef, 1),
                    CuVector{SVector{Dimensions, FloatType}}(undef, 1),
                    0, 0,
                    SimMetaData.GPUQuantizedStorage && FloatType === Float32,
                    PortableHostBuffer{HaloStateRecord16{Dimensions, PositionType}}(0),
                )
            end
        end
    end

    telemetry = DualSimTelemetry(0, 0, 0, 0, 0, 0, 0, 0, 0, nothing, 0, 0, 0)
    resolved_config = merge(base_cfg, (;
        effective = merge(eff, (;
            origin_shift = use_origin_shift,
            pair_coordinates = resolve_pair_coordinates(eff.pair_coordinates, use_origin_shift),
            interaction_kernel = :interaction_kernel!,
            symmetric_interactions = false,
            fuse_predictor,
            fuse_corrector,
            use_graph,
            max_steps_per_sync = kmax,
            partitioned_cell_list = partitioned,
            pack_vel_rho = pack_vr,
            pack_vel_rho_p = pack_vrp,
            pack_position = pack_pos4,
            spherical_row_clip = use_sph_clip,
            net_displacement_rebuild = use_net_disp_rebuild,
            sparse_grid = sparse,
            dual_gpu = (;
                devices = dev_info.ordinals,
                device_names = dev_info.names,
                same_device = dev_info.same_device,
                peer_access = dev_info.peer_access,
                can_map_host_memory = dev_info.can_map_host_memory,
                transfer_mode,
                zero_copy_stats = use_zero_copy_stats,
                dt_sync_every,
                dt_sync_margin = dt_margin,
                split_axis,
                initial_cut = initial_cut_world,
                overlap_communication = SimDualGPU.overlap_communication,
                rebalance_every = SimDualGPU.rebalance_every,
                rebalance_threshold = SimDualGPU.rebalance_threshold,
                halo_skin_factor = SimDualGPU.halo_skin_factor),
        )),
        fallbacks = Tuple(dual_fallbacks),
    ))
    if has_floating
        resolved_config = rigid_configuration(resolved_config, ranks[1].floating)
    end
    if has_cleaning
        resolved_config = merge(resolved_config, (; effective = merge(resolved_config.effective,
            (; divergence_cleaning = SimDivergenceCleaning))))
    end

    paraview_pressure_range = ParaviewPressureRange === nothing ?
        OpenExternalPrograms.hydrostatic_pressure_range(SimParticles, SimConstants) :
        ParaviewPressureRange

    initial_floating = has_floating ? floating_state(ranks[1].floating) : nothing
    floating_io, spring_io, floating_markers = _dual_open_floating_logs(SimMetaData, SimGeometry, ranks[1].floating, Val(Dimensions))
    has_floating && _dual_log_floating_state!(floating_io, spring_io, floating_markers, ranks[1].floating, initial_time, Val(Dimensions))

    diagnostic_path = joinpath(SimMetaData.SaveLocation, SimMetaData.SimulationName * "_Timestep.csv")
    if has_diagnostics
        open(diagnostic_path, "w") do io
            if is_isph
                GPUPPE.write_isph_timestep_diagnostic_header!(io)
            else
                println(io, "OutputTime,Iteration,Time,TimeStep,Criterion,ParticleID,ForceTimeStep,AcousticViscousTimeStep")
            end
        end
    end

    sim_metadata_json = build_simulation_metadata_json(
        SimGeometry, SimMetaData, SimConstants, SimKernel, SimParticles,
        SimViscosity, SimDensityDiffusion, SimTimeStepping;
        configuration = resolved_config,
        damping = damping,
        paraview_pressure_range = paraview_pressure_range,
        output_vars = Vector{String}(SimMetaData.OutputVariables),
    )

    output = SetupVTKOutput(
        SimMetaData, SimParticles, SimKernel, Dimensions;
        measurements = SimMeasurements, fluid_type = Fluid,
        constants = SimConstants, damping,
        floating_state = initial_floating, floating_markers,
        on_measurement_sample = SimLiveViewer === nothing ? nothing :
            (t, mw) -> publish_measurement_sample!(SimLiveViewer, t, mw),
        simulation_metadata = sim_metadata_json,
    )

    export_scale = typeof(SimKernel.H⁻¹)(SimMetaData.GPUCellSubdivision) * SimKernel.H⁻¹
    grid_schedule = GridExportSchedule(SimMetaData.GridOutputTimes, initial_time, Float64(SimMetaData.SimulationTime))
    grid_cells_scratch = CartesianIndex{Dimensions}[]
    grid_cells_seen = Set{CartesianIndex{Dimensions}}()

    if StoreLogOutput
        log_effective_configuration(SimLogger, resolved_config; phase = "startup, Dual-GPU resolved before launches")
        InitializeLogger(SimLogger, SimConstants, SimMetaData, SimKernel, SimViscosity,
            SimDensityDiffusion, SimGeometry, SimParticles)
        with_logger(SimLogger.Logger) do
            @info "Dual-GPU configuration" devices = dev_info.ordinals device_names = dev_info.names transfer_mode = transfer_mode peer_access = dev_info.peer_access split_axis = split_axis initial_cut = initial_cut_world initial_owned = (length(recs1), length(recs2)) overlap = SimDualGPU.overlap_communication rebalance_every = SimDualGPU.rebalance_every
        end
        LogStep(SimLogger, SimMetaData, HourGlass)
        SimMetaData.StepsTakenForLastOutput = SimMetaData.Iteration
    end

    if SimLiveViewer !== nothing
        begin_simulation!(SimLiveViewer, SimGeometry, SimMetaData, SimConstants, SimKernel,
            SimParticles, SimViscosity, SimDensityDiffusion, SimTimeStepping;
            configuration = resolved_config, damping, paraview_pressure_range,
            initial_floating, floating_markers,
            output_vars = output.variable_names,
            measurement_writer = output.measurement_writer)
    end

    # Write initial frame (t = initial_time), matching single-GPU OutputIterationCounter semantics.
    output_offset = SPHCellList._initial_output_offset(SimMetaData.OutputTimes, initial_time)
    SimMetaData.OutputIterationCounter = 1 + output_offset
    write_time = 0.0
    output_frames = 1
    frame_counter = 1
    t_write0 = time()
    output.save_particles(frame_counter; body_state = initial_floating)
    init_grid_cells = nothing
    if SimMetaData.ExportGridCells
        output.save_grid(frame_counter, CartesianIndex{Dimensions}[], SimParticles)
        if grid_export_due(grid_schedule, initial_time)
            advance_grid_export!(grid_schedule, initial_time)
        end
        if SimLiveViewer !== nothing
            init_grid_cells = occupied_cells_host(SimParticles.Position, export_scale, grid_cells_scratch, grid_cells_seen)
        end
    end
    write_time += time() - t_write0
    if SimLiveViewer !== nothing
        publish_host_frame!(SimLiveViewer, SimParticles;
            frame_index = frame_counter, iteration = Int(SimMetaData.Iteration),
            sim_time = Float64(SimMetaData.TotalTime), dt = Float64(SimMetaData.CurrentTimeStep),
            wall_time = SimulationLoggerConfiguration.elapsed_wall_time(SimLogger),
            grid_cells = init_grid_cells)
    end

    # Initial dual-GPU build (upload owned -> halo exchange -> local cell lists -> interior/interface split).
    @timeit HourGlass "02a Dual-GPU Initial Build" _dual_rebuild_and_migrate!(
        ranks, cut_dev, split_axis, SimKernel, SimConstants, boundary_mode,
        halo_skin_actual, transfer_mode, origin, alloc_opts, telemetry;
        initial_owned = (recs1, recs2),
        threads_i = SimMetaData.GPUInteractionThreads,
        K_i = eff.lanes_per_particle, fuse_corrector,
        per_plan, has_frozen_support, use_zone_grid)

    # Compute initial derivative (for SingleNeighbor, external forces, floating, or pairwise signal) & initial timestep!
    sim_time = initial_time
    iteration = initial_steps
    isph_diag = nothing
    dual_symp_diag = nothing
    frozen_extra = 0
    u_max = 0.0
    dx_accum = 0.0
    disp_last = 0.0
    cumulative_d4 = 0.0
    rebuild_count = 1
    run_status = "finished"
    next_unclipped_dt = 0.0
    current_dt = 0.0
    halo_accepted_fresh = true
    if !is_isph && !is_dual_symp
        init_step = HostStep(zero(FloatType), sim_time, zero(FloatType))
        if has_open
            _dual_open_boundary_values!(ranks, false, init_step, SimKernel, SimConstants, boundary_mode,
                transfer_mode, telemetry; use_cell_overflow)
        end
        need_init_deriv = SingleNeighbor || SimExternalForces !== nothing || !SimMetaData.GPULegacyTimestep || has_floating || has_cp
        if need_init_deriv
            @timeit HourGlass "00b Dual-GPU Initial Derivative" _dual_evaluate_forces!(
                ranks, false, init_step, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                FlagKernel, FlagShift, boundary_mode, inter_opts, transfer_mode, telemetry;
                exchange_state = false, run_mdbc = UseMDBC,
                include_gravity = Val(true), collect_pair_signal = !SimMetaData.GPULegacyTimestep,
                nu0 = nu0_val)
            if SingleNeighbor && has_floating
                for r_idx in 1:2
                    r = ranks[r_idx]
                    CUDA.device!(r.dev) do
                        CUDA.stream!(r.compute_stream) do
                            launch_floating_forces!(r.floating, r.gpu.Acceleration, r.gpu.Position,
                                r.gpu.Type, r.gpu.GroupMarker, r.floating.center, SimConstants.m₀, init_step)
                        end
                    end
                end
                _dual_exchange_and_sum_floating_forces!(ranks, transfer_mode)
                for r_idx in 1:2
                    r = ranks[r_idx]
                    CUDA.device!(r.dev) do
                        CUDA.stream!(r.compute_stream) do
                            launch_floating_derivative!(r.floating, init_step, SimConstants.g)
                        end
                    end
                end
            end
        end
        for r_idx in 1:2
            r = ranks[r_idx]
            CUDA.device!(r.dev) do
                CUDA.stream!(r.compute_stream) do
                    launch_step_reduction!(r.red, r.gpu.Position, r.gpu.Velocity, r.gpu.Acceleration,
                        r.gpu.Position, SimKernel;
                        cleaning_state = r.cleaning, density = r.gpu.Density, types = r.gpu.Type, constants = SimConstants,
                        pair_signal = r.pair_signal, target_indices = r.owned_indices)
                end
            end
        end
        init_stats = _dual_global_reduce!(ranks, use_cell_overflow, telemetry)
        u_max = SimMetaData.GPULegacyTimestep ? 0.0 : Float64(init_stats.visc)

        first_deadline = Float64(next_output_time(SimMetaData))
        next_unclipped_dt = _dual_compute_timestep(init_stats, SimKernel, SimConstants,
            SimMetaData.GPULegacyTimestep, sim_time, false, first_deadline)
        if has_floating
            next_unclipped_dt = min(next_unclipped_dt, Float64(ranks[1].floating.spring_dt))
            rctrl = rigid_timestep_controller(ranks[1].floating, SimConstants)
            if rctrl !== nothing
                rdt = CUDA.device!(ranks[1].dev) do
                    tmp = CUDA.zeros(Float64, 1)
                    @cuda threads=1 blocks=1 _dual_rigid_dt_init_kernel!(tmp, rctrl, FloatType(next_unclipped_dt))
                    Array(tmp)[1]
                end
                (isfinite(rdt) && rdt > 0.0) && (next_unclipped_dt = min(next_unclipped_dt, rdt))
            end
        end
        if has_cleaning
            clean_spd = _dual_cleaning_max_speed(ranks)
            cm = ranks[1].cleaning.model
            next_unclipped_dt = min(next_unclipped_dt, Float64(cm.courant) * Float64(SimKernel.h) / max(Float64(SimConstants.c₀), clean_spd))
        end
        if use_dt_accum
            next_unclipped_dt *= dt_margin
        end
        clip_init, clip_t_init = _dual_clip_deadline(SimMetaData, SimOutputClipTimes, first_deadline, sim_time)
        current_dt = clip_init ? min(next_unclipped_dt, clip_t_init - sim_time) : next_unclipped_dt
        SimMetaData.CurrentTimeStep = FloatType(current_dt)
    end

    # Exact per-step halo byte accounting helper for multi-step batches.
    rec_state_bytes = ranks[1].quantized_halo ?
        sizeof(HaloStateRecord16{Dimensions, PositionType}) :
        sizeof(HaloStateRecord{Dimensions, FloatType, PositionType})
    wall_rec_bytes = cloned_boundary ? sizeof(BStateT) : sizeof(FloatType)
    vec_rec_bytes = sizeof(SVector{Dimensions, FloatType})
    function _record_batch_halo_telemetry!(n_steps::Int, skipped_first_accepted::Bool)
        n_steps <= 0 && return nothing
        ns = ranks[1].n_send + ranks[2].n_send
        nw = ranks[1].n_send_walls + ranks[2].n_send_walls
        if ns > 0
            s1_exchanges = (!SingleNeighbor || UseMDBC) ? (skipped_first_accepted ? max(0, n_steps - 1) : n_steps) : 0
            s2_exchanges = n_steps
            telemetry.halo_exchanges += s1_exchanges + s2_exchanges
            telemetry.total_halo_bytes += (s1_exchanges + s2_exchanges) * ns * rec_state_bytes
            if consistent_shift
                telemetry.total_halo_bytes += (SingleNeighbor ? n_steps : 2 * n_steps) * ns * vec_rec_bytes
            end
            if antuono
                telemetry.total_halo_bytes += (SingleNeighbor ? n_steps : 2 * n_steps) * ns * vec_rec_bytes
            end
        end
        if UseMDBC && nw > 0
            w_stages = cloned_boundary ? 2 : 1
            telemetry.total_halo_bytes += n_steps * w_stages * nw * wall_rec_bytes
        end
        return nothing
    end

    dev_mem = (0, 0)
    host_mem = 0
    fluid_counts = (0, 0)
    final_floating = nothing
    final_rigid = nothing
    final_psi = nothing
    final_open = nothing
    sample_times = SimStateSampling === nothing ? Float64[] : Float64.(SimStateSampling.times)
    sample_index = 1
    if SimStateSampling !== nothing && !sample_floating
        SimStateSampling.sample(sim_time, SimParticles)
    end
    try
        if is_isph
            isph_res = _run_dual_gpu_isph_loop!(
                ranks, SimDualGPU, SimMetaData, SimConstants, SimKernel, SimLogger, SimParticles,
                SimViscosity, SimTimeStepping, boundary_mode, inter_opts, alloc_opts,
                transfer_mode, origin, split_axis, cut_dev, halo_skin_actual,
                per_plan, fixed_grid_cfg, floating_io, spring_io, floating_markers,
                diagnostic_path, has_diagnostics,
                output, grid_schedule, export_scale, grid_cells_scratch, grid_cells_seen,
                download_fields, all_final_fields, telemetry, StoreLogOutput, SimLiveViewer,
                SimStateSampling, builder_cancel,
            )
            sim_time = isph_res.sim_time
            iteration = isph_res.iteration
            cut_dev = isph_res.cut_dev
            output_frames = isph_res.output_frames
            write_time += isph_res.write_time
            run_status = isph_res.run_status
            isph_diag = isph_res.isph_diag
        elseif is_dual_symp
            ds_res = _run_dual_gpu_dualsphysics_loop!(
                ranks, SimDualGPU, SimMetaData, SimConstants, SimKernel, SimLogger, SimParticles,
                SimViscosity, SimDensityDiffusion, SimTimeStepping,
                FlagShift, inter_opts, alloc_opts, transfer_mode, origin,
                split_axis, cut_dev, halo_skin_actual, per_plan, fixed_grid_cfg,
                output, grid_schedule, export_scale, grid_cells_scratch, grid_cells_seen,
                download_fields, telemetry, StoreLogOutput, SimLiveViewer,
                SimStateSampling, builder_cancel,
            )
            sim_time = ds_res.sim_time
            iteration = ds_res.iteration
            cut_dev = ds_res.cut_dev
            output_frames = ds_res.output_frames
            write_time += ds_res.write_time
            run_status = ds_res.run_status
            frozen_extra = ds_res.frozen_particles
            dual_symp_diag = ds_res.timestep_criteria
        else
        while !GPUStepState.output_time_reached(sim_time, Float64(SimMetaData.SimulationTime), SimMetaData.GPUClipTimeStepToOutput)
            if (builder_cancel !== nothing && builder_cancel[]) ||
               (SimLiveViewer !== nothing && !wait_for_live_step!(SimLiveViewer))
                run_status = "cancelled"
                break
            end
            frame_deadline = Float64(next_output_time(SimMetaData))
            sample_deadline = sample_index <= length(sample_times) ? sample_times[sample_index] : Inf
            t_out = min(frame_deadline, sample_deadline)
            clip_out, t_clip = if sample_deadline < frame_deadline && sample_floating
                (true, sample_deadline)
            else
                _dual_clip_deadline(SimMetaData, SimOutputClipTimes, t_out, sim_time)
            end
            dt_start = clip_out ? min(next_unclipped_dt, t_clip - sim_time) : next_unclipped_dt
            _dual_sync_step_states!(ranks, dt_start, sim_time, dx_accum, disp_last,
                t_out, t_clip, u_max, iteration, clip_out, cumulative_d4, next_unclipped_dt)

            # Advance steps in K-step zero-sync batches until reaching `t_out`.
            @timeit HourGlass "00 Dual-GPU SimulationLoop" while true
                st1 = ranks[1].step_state
                K = _dual_batch_size(st1, cumulative_d4, Float64(rebuild_limit), halo_skin_trigger, t_out, kmax)
                iter_before = iteration
                skipped_first_accepted = false
                rem_reb_steps = disp_last > 0.0 ?
                    min(Float64(rebuild_limit) - dx_accum, 2.0 * halo_skin_trigger - cumulative_d4) / disp_last : Inf
                allow_relax = use_dt_accum && rem_reb_steps >= Float64(dt_sync_every + 1)

                if is_rk4
                    @timeit HourGlass "03 Dual-GPU RK4 Step" _dual_enqueue_one_rk4_step!(
                        ranks, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                        FlagKernel, FlagShift, boundary_mode, inter_opts, transfer_mode, telemetry;
                        exchange_accepted = !halo_accepted_fresh, UseMDBC, cloned_boundary, is_salih,
                        cache_final = cache_fields, legacy_timestep = SimMetaData.GPULegacyTimestep,
                        use_net_disp_rebuild, rebuild_limit, rebuild_skin, halo_skin_trigger,
                        nu0 = nu0_val, per_plan)
                    telemetry.direct_batches += 1
                    skipped_first_accepted = halo_accepted_fresh
                    halo_accepted_fresh = false
                elseif halo_accepted_fresh
                    sync_first = !allow_relax || (K == 1)
                    @timeit HourGlass "03 Dual-GPU Direct Step" _dual_enqueue_one_step_direct!(
                        ranks, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                        FlagKernel, FlagShift, boundary_mode, inter_opts, transfer_mode, telemetry;
                        exchange_accepted = false, SingleNeighbor, UseMDBC, cloned_boundary,
                        fuse_predictor, fuse_corrector, cache_final = cache_fields,
                        legacy_timestep = SimMetaData.GPULegacyTimestep, use_net_disp_rebuild,
                        rebuild_limit, rebuild_skin, halo_skin_trigger,
                        nu0 = nu0_val, per_plan, density_observer = SimDensityObserver,
                        SimParticles, origin, sync_stats = sync_first,
                        use_accum = use_dt_accum, dt_margin)
                    telemetry.direct_batches += 1
                    halo_accepted_fresh = false
                    skipped_first_accepted = true

                    if K > 1
                        if use_cp_graph
                            if !_dual_has_cp_graph(ranks) || ranks[1].graphs_dirty
                                @timeit HourGlass "03a Dual-GPU Capture CP Graph" _dual_capture_cp_step_graph!(
                                    ranks, () -> _dual_enqueue_one_step_direct!(
                                        ranks, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                        FlagKernel, FlagShift, boundary_mode, inter_opts, transfer_mode, telemetry;
                                        exchange_accepted = true, SingleNeighbor, UseMDBC, cloned_boundary,
                                        fuse_predictor, fuse_corrector, cache_final = cache_fields,
                                        legacy_timestep = SimMetaData.GPULegacyTimestep, use_net_disp_rebuild,
                                        rebuild_limit, rebuild_skin, halo_skin_trigger,
                                        nu0 = nu0_val, per_plan, density_observer = SimDensityObserver,
                                        SimParticles, origin, sync_stats = true,
                                        use_accum = false, dt_margin = 1.0),
                                    telemetry; transfer_mode)
                            end
                            if _dual_has_cp_graph(ranks) && !ranks[1].graphs_dirty
                                @timeit HourGlass "03b Dual-GPU CP Graph Batch" begin
                                    for _ in 2:K
                                        _dual_launch_cp_step_graph!(ranks)
                                    end
                                    telemetry.graph_batches += 1
                                end
                            else
                                @timeit HourGlass "03 Dual-GPU Direct Batch" begin
                                    for _ in 2:K
                                        _dual_enqueue_one_step_direct!(
                                            ranks, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                            FlagKernel, FlagShift, boundary_mode, inter_opts, transfer_mode, telemetry;
                                            exchange_accepted = true, SingleNeighbor, UseMDBC, cloned_boundary,
                                            fuse_predictor, fuse_corrector, cache_final = cache_fields,
                                            legacy_timestep = SimMetaData.GPULegacyTimestep, use_net_disp_rebuild,
                                            rebuild_limit, rebuild_skin, halo_skin_trigger,
                                            nu0 = nu0_val, per_plan, density_observer = SimDensityObserver,
                                            SimParticles, origin, sync_stats = true,
                                            use_accum = false, dt_margin = 1.0)
                                    end
                                    telemetry.direct_batches += 1
                                end
                            end
                        else
                        if use_graph && (ranks[1].graphs === nothing || ranks[1].graphs_dirty)
                            @timeit HourGlass "03a Dual-GPU Capture Graphs" _dual_capture_step_graphs!(
                                ranks, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                FlagKernel, FlagShift, boundary_mode, inter_opts, transfer_mode, telemetry;
                                SingleNeighbor, UseMDBC, cloned_boundary, fuse_predictor, fuse_corrector,
                                cache_final = cache_fields, legacy_timestep = SimMetaData.GPULegacyTimestep,
                                use_net_disp_rebuild, rebuild_limit, rebuild_skin, halo_skin_trigger,
                                use_accum = use_dt_accum, dt_margin)
                        end
                        if use_graph && ranks[1].graphs !== nothing && !ranks[1].graphs_dirty
                            @timeit HourGlass "03b Dual-GPU Graph Batch" begin
                                for step_k in 2:K
                                    sync_k = !allow_relax || (step_k % dt_sync_every == 0) || (step_k == K)
                                    _dual_launch_step_graphs!(ranks, transfer_mode; sync_stats = sync_k)
                                end
                                telemetry.graph_batches += 1
                            end
                        else
                            @timeit HourGlass "03 Dual-GPU Direct Batch" begin
                                for step_k in 2:K
                                    sync_k = !allow_relax || (step_k % dt_sync_every == 0) || (step_k == K)
                                    _dual_enqueue_one_step_direct!(
                                        ranks, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                        FlagKernel, FlagShift, boundary_mode, inter_opts, transfer_mode, telemetry;
                                        exchange_accepted = true, SingleNeighbor, UseMDBC, cloned_boundary,
                                        fuse_predictor, fuse_corrector, cache_final = cache_fields,
                                        legacy_timestep = SimMetaData.GPULegacyTimestep, use_net_disp_rebuild,
                                        rebuild_limit, rebuild_skin, halo_skin_trigger,
                                        nu0 = nu0_val, per_plan, density_observer = SimDensityObserver,
                                        SimParticles, origin, sync_stats = sync_k,
                                        use_accum = use_dt_accum, dt_margin)
                                end
                                telemetry.direct_batches += 1
                            end
                        end
                        end
                    end
                elseif use_cp_graph
                    if !_dual_has_cp_graph(ranks) || ranks[1].graphs_dirty
                        @timeit HourGlass "03a Dual-GPU Capture CP Graph" _dual_capture_cp_step_graph!(
                            ranks, () -> _dual_enqueue_one_step_direct!(
                                ranks, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                FlagKernel, FlagShift, boundary_mode, inter_opts, transfer_mode, telemetry;
                                exchange_accepted = true, SingleNeighbor, UseMDBC, cloned_boundary,
                                fuse_predictor, fuse_corrector, cache_final = cache_fields,
                                legacy_timestep = SimMetaData.GPULegacyTimestep, use_net_disp_rebuild,
                                rebuild_limit, rebuild_skin, halo_skin_trigger,
                                nu0 = nu0_val, per_plan, density_observer = SimDensityObserver,
                                SimParticles, origin, sync_stats = true,
                                use_accum = false, dt_margin = 1.0),
                            telemetry; transfer_mode)
                    end
                    if _dual_has_cp_graph(ranks) && !ranks[1].graphs_dirty
                        @timeit HourGlass "03b Dual-GPU CP Graph Batch" begin
                            for _ in 1:K
                                _dual_launch_cp_step_graph!(ranks)
                            end
                            telemetry.graph_batches += 1
                        end
                    else
                        @timeit HourGlass "03 Dual-GPU Direct Batch" begin
                            for _ in 1:K
                                _dual_enqueue_one_step_direct!(
                                    ranks, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                    FlagKernel, FlagShift, boundary_mode, inter_opts, transfer_mode, telemetry;
                                    exchange_accepted = true, SingleNeighbor, UseMDBC, cloned_boundary,
                                    fuse_predictor, fuse_corrector, cache_final = cache_fields,
                                    legacy_timestep = SimMetaData.GPULegacyTimestep, use_net_disp_rebuild,
                                    rebuild_limit, rebuild_skin, halo_skin_trigger,
                                    nu0 = nu0_val, per_plan, density_observer = SimDensityObserver,
                                    SimParticles, origin, sync_stats = true,
                                    use_accum = false, dt_margin = 1.0)
                            end
                            telemetry.direct_batches += 1
                        end
                    end
                else
                    if use_graph && (ranks[1].graphs === nothing || ranks[1].graphs_dirty)
                        @timeit HourGlass "03a Dual-GPU Capture Graphs" _dual_capture_step_graphs!(
                            ranks, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                            FlagKernel, FlagShift, boundary_mode, inter_opts, transfer_mode, telemetry;
                            SingleNeighbor, UseMDBC, cloned_boundary, fuse_predictor, fuse_corrector,
                            cache_final = cache_fields, legacy_timestep = SimMetaData.GPULegacyTimestep,
                            use_net_disp_rebuild, rebuild_limit, rebuild_skin, halo_skin_trigger,
                            use_accum = use_dt_accum, dt_margin)
                    end
                    if use_graph && ranks[1].graphs !== nothing && !ranks[1].graphs_dirty
                        @timeit HourGlass "03b Dual-GPU Graph Batch" begin
                            for step_k in 1:K
                                sync_k = !allow_relax || (step_k % dt_sync_every == 0) || (step_k == K)
                                _dual_launch_step_graphs!(ranks, transfer_mode; sync_stats = sync_k)
                            end
                            telemetry.graph_batches += 1
                        end
                    else
                        @timeit HourGlass "03 Dual-GPU Direct Batch" begin
                            for step_k in 1:K
                                sync_k = !allow_relax || (step_k % dt_sync_every == 0) || (step_k == K)
                                _dual_enqueue_one_step_direct!(
                                    ranks, SimDensityDiffusion, SimViscosity, SimKernel, SimConstants,
                                    FlagKernel, FlagShift, boundary_mode, inter_opts, transfer_mode, telemetry;
                                    exchange_accepted = true, SingleNeighbor, UseMDBC, cloned_boundary,
                                    fuse_predictor, fuse_corrector, cache_final = cache_fields,
                                    legacy_timestep = SimMetaData.GPULegacyTimestep, use_net_disp_rebuild,
                                    rebuild_limit, rebuild_skin, halo_skin_trigger,
                                    nu0 = nu0_val, per_plan, density_observer = SimDensityObserver,
                                    SimParticles, origin, sync_stats = sync_k,
                                    use_accum = use_dt_accum, dt_margin)
                            end
                            telemetry.direct_batches += 1
                        end
                    end
                end

                # ONE readback per K-step batch (on Rank 1; Rank 2 has the exact canonical mirror)!
                pending_w = 0
                @timeit HourGlass "12 Dual-GPU Batch Readback" begin
                    r1 = ranks[1]
                    CUDA.device!(r1.dev) do
                        CUDA.stream!(r1.compute_stream) do
                            readback!(r1.step_state)
                            ensure_capacity!(r1.cp_dot_host, 2)
                            GC.@preserve r1 begin
                                unsafe_copyto!(pointer(r1.cp_dot_host.arr, 1), pointer(r1.cum_d4_dev), 1;
                                    stream = r1.compute_stream, async = true)
                                unsafe_copyto!(pointer(r1.cp_dot_host.arr, 2), pointer(r1.next_dt_dev), 1;
                                    stream = r1.compute_stream, async = true)
                                if use_dt_accum
                                    unsafe_copyto!(pointer(r1.small_counts_host.arr), pointer(r1.window_steps_dev), 1;
                                        stream = r1.compute_stream, async = true)
                                end
                            end
                            CUDA.synchronize(r1.compute_stream)
                            cumulative_d4 = r1.cp_dot_host.arr[1]
                            next_unclipped_dt = r1.cp_dot_host.arr[2]
                            if use_dt_accum
                                pending_w = Int(r1.small_counts_host.arr[1])
                            end
                        end
                    end
                    telemetry.step_readbacks += 1
                end

                fh = ranks[1].step_state.fh
                ih = ranks[1].step_state.ih
                sim_time = fh[F_TIME]
                iteration = Int(ih[I_ITER])
                dx_accum = fh[F_DX]
                disp_last = fh[F_DISP]
                u_max = fh[F_UMAX]
                current_dt = fh[F_DT]
                stop = ih[I_STOP]

                # Flush any mid-window accumulated stats when `STOP_OUTPUT` landed on a non-sync step.
                if use_dt_accum && pending_w > 0
                    for r_idx in 1:2
                        r = ranks[r_idx]
                        CUDA.device!(r.dev) do
                            GC.@preserve r unsafe_copyto!(pointer(r.local_stats_host.arr), pointer(r.stats_accum_dev), 6;
                                stream = r.compute_stream, async = true)
                        end
                    end
                    for r_idx in 1:2
                        CUDA.device!(ranks[r_idx].dev) do
                            CUDA.synchronize(ranks[r_idx].compute_stream)
                        end
                    end
                    a1 = ranks[1].local_stats_host.arr
                    a2 = ranks[2].local_stats_host.arr
                    visc_f = max(a1[1], a2[1])
                    dt1_f = min(a1[2], a2[2])
                    maxdisp_f = max(a1[3], a2[3])
                    pm_f = max(a1[4], a2[4])
                    ov_f = max(a1[5], a2[5])
                    ac_f = SimMetaData.GPULegacyTimestep ?
                        (SimKernel.h / (SimConstants.c₀ + visc_f)) :
                        (SimKernel.h / (max(SimConstants.c₀, FloatType(10) * visc_f) + SimKernel.h * pm_f))
                    dt_f = Float64(SimConstants.CFL * min(dt1_f, ac_f)) * dt_margin
                    if isfinite(dt_f) && dt_f > 0.0
                        next_unclipped_dt = dt_f
                    end
                    wd4 = min(Float64(pending_w) * Float64(FloatType(4) * maxdisp_f), Float64(a1[6]) + Float64(a2[6]))
                    cumulative_d4 += wd4
                    if use_net_disp_rebuild && use_cell_overflow
                        dx_accum = max(dx_accum, Float64(FloatType(2) * ov_f))
                    else
                        dx_accum += wd4
                    end
                    disp_last = wd4 / Float64(pending_w)
                    u_max = SimMetaData.GPULegacyTimestep ? 0.0 : Float64(visc_f)
                    for r_idx in 1:2
                        CUDA.device!(ranks[r_idx].dev) do
                            CUDA.stream!(ranks[r_idx].compute_stream) do
                                _reset_stats_accum!(ranks[r_idx])
                            end
                        end
                    end
                end

                SimMetaData.TotalTime = sim_time
                SimMetaData.Iteration = iteration
                SimMetaData.CurrentTimeStep = FloatType(current_dt)
                _record_batch_halo_telemetry!(iteration - iter_before, skipped_first_accepted)

                # Fixed-grid escape check across both ranks when active
                if fixed_grid_cfg !== nothing
                    for r_idx in 1:2
                        CUDA.device!(ranks[r_idx].dev) do
                            CUDA.synchronize(ranks[r_idx].compute_stream)
                            CUDA.synchronize(ranks[r_idx].copy_stream)
                        end
                    end
                    if _dual_apply_fixed_grid_freeze!(ranks, fixed_grid_cfg, SimLogger, sim_time, iteration) > 0 && stop == STOP_NONE
                        stop = STOP_REBUILD
                    end
                end

                if stop == STOP_DUAL_ERROR
                    error("Dual-GPU computed nonfinite or nonpositive timestep (next_dt=$next_unclipped_dt) at time=$sim_time, step=$iteration.")
                elseif stop == STOP_OUTPUT || GPUStepState.output_time_reached(sim_time, t_out, clip_out)
                    for r_idx in 1:2
                        CUDA.device!(ranks[r_idx].dev) do
                            CUDA.synchronize(ranks[r_idx].compute_stream)
                            CUDA.synchronize(ranks[r_idx].copy_stream)
                        end
                    end
                    break
                elseif stop == STOP_REBUILD
                    for r_idx in 1:2
                        CUDA.device!(ranks[r_idx].dev) do
                            CUDA.synchronize(ranks[r_idx].compute_stream)
                            CUDA.synchronize(ranks[r_idx].copy_stream)
                        end
                    end
                    @timeit HourGlass "02 Dual-GPU Rebuild & Migrate" begin
                        if SimDualGPU.rebalance_every > 0 && rebuild_count % SimDualGPU.rebalance_every == 0
                            cut_dev = _maybe_rebalance_cut!(ranks, cut_dev, split_axis, Float64(SimKernel.H),
                                SimDualGPU, telemetry; per_plan)
                        end
                        _dual_rebuild_and_migrate!(ranks, cut_dev, split_axis, SimKernel, SimConstants,
                            boundary_mode, halo_skin_actual, transfer_mode, origin, alloc_opts, telemetry;
                            threads_i = SimMetaData.GPUInteractionThreads,
                            K_i = eff.lanes_per_particle, fuse_corrector,
                            per_plan, has_frozen_support, use_zone_grid)
                        rebuild_count += 1
                        dx_accum = 0.0
                        cumulative_d4 = 0.0
                        halo_accepted_fresh = true

                        if SingleNeighbor
                            rstep = HostStep(FloatType(next_unclipped_dt), sim_time, FloatType(u_max))
                            _dual_evaluate_forces!(ranks, false, rstep, SimDensityDiffusion, SimViscosity,
                                SimKernel, SimConstants, FlagKernel, FlagShift, boundary_mode,
                                inter_opts, transfer_mode, telemetry;
                                exchange_state = false, run_mdbc = UseMDBC,
                                include_gravity = Val(true), collect_pair_signal = false,
                                nu0 = nu0_val)
                            if has_floating
                                for r_idx in 1:2
                                    r = ranks[r_idx]
                                    CUDA.device!(r.dev) do
                                        CUDA.stream!(r.compute_stream) do
                                            launch_floating_forces!(r.floating, r.gpu.Acceleration, r.gpu.Position,
                                                r.gpu.Type, r.gpu.GroupMarker, r.floating.center, SimConstants.m₀, rstep)
                                        end
                                    end
                                end
                                _dual_exchange_and_sum_floating_forces!(ranks, transfer_mode)
                                for r_idx in 1:2
                                    r = ranks[r_idx]
                                    CUDA.device!(r.dev) do
                                        CUDA.stream!(r.compute_stream) do
                                            launch_floating_derivative!(r.floating, rstep, SimConstants.g)
                                        end
                                    end
                                end
                            end
                        end
                        dt_resume = clip_out ? min(next_unclipped_dt, t_clip - sim_time) : next_unclipped_dt
                        _dual_sync_step_states!(ranks, dt_resume, sim_time, 0.0, disp_last,
                            t_out, t_clip, u_max, iteration, clip_out, 0.0, next_unclipped_dt)
                    end
                end
            end

            # Handle optional SimStateSampling deadline
            if sample_index <= length(sample_times) && sim_time >= sample_deadline
                if sample_floating
                    has_floating && _dual_log_floating_state!(floating_io, spring_io, floating_markers, ranks[1].floating, sim_time, Val(Dimensions))
                else
                    _dual_gather_owned_to_host!(SimParticles, ranks, download_fields, origin)
                    SimStateSampling.sample(sim_time, SimParticles)
                end
                while sample_index <= length(sample_times) && sample_times[sample_index] <= sim_time
                    sample_index += 1
                end
                if sample_deadline < frame_deadline && !GPUStepState.output_time_reached(sim_time, frame_deadline, SimMetaData.GPUClipTimeStepToOutput)
                    continue
                end
            end

            # Output frame at accepted `sim_time`!
            if StoreLogOutput
                LogStep(SimLogger, SimMetaData, HourGlass)
                SimMetaData.StepsTakenForLastOutput = SimMetaData.Iteration
            end
            SimMetaData.OutputIterationCounter += 1
            frame_counter += 1
            output_frames += 1

            if has_diagnostics && (frame_counter - 1) % SimMetaData.GPUTimestepDiagnosticsEvery == 0
                open(diagnostic_path, "a") do io
                    _dual_write_timestep_diagnostic!(io, ranks, sim_time, iteration, sim_time, current_dt, SimKernel, SimConstants)
                end
            end

            @timeit HourGlass "13 Dual-GPU Output Stitch & Write" begin
                _dual_gather_owned_to_host!(SimParticles, ranks, download_fields, origin)
                body_now = has_floating ? _dual_log_floating_state!(floating_io, spring_io, floating_markers, ranks[1].floating, sim_time, Val(Dimensions)) : nothing
                t_w0 = time()
                output.save_particles(frame_counter, sim_time; body_state = body_now)
                frame_grid_cells = nothing
                if SimMetaData.ExportGridCells && grid_export_due(grid_schedule, sim_time)
                    cells = occupied_cells_host(SimParticles.Position, export_scale, grid_cells_scratch, grid_cells_seen)
                    SimMetaData.IndexCounter = length(cells)
                    output.save_grid(frame_counter, cells, SimParticles, sim_time)
                    advance_grid_export!(grid_schedule, sim_time)
                    frame_grid_cells = cells
                end
                write_time += time() - t_w0
                if SimLiveViewer !== nothing
                    wall_t = SimulationLoggerConfiguration.elapsed_wall_time(SimLogger)
                    publish_host_frame!(SimLiveViewer, SimParticles;
                        frame_index = frame_counter, iteration = iteration,
                        sim_time = sim_time, dt = Float64(SimMetaData.CurrentTimeStep),
                        wall_time = wall_t, grid_cells = frame_grid_cells)
                    lv_exec = telemetry.graph_batches > 0 ?
                        (telemetry.direct_batches > 0 ? :dual_gpu_mixed : :dual_gpu_graph) : :dual_gpu_direct
                    publish_telemetry!(SimLiveViewer;
                        frame = frame_counter, iteration = iteration,
                        sim_time = sim_time, dt = Float64(SimMetaData.CurrentTimeStep),
                        wall_time = wall_t,
                        cell_list_rebuilds = ranks[1].cl.nrebuilds + ranks[2].cl.nrebuilds,
                        grid_dims = Tuple(_dual_grid_origin_dims(ranks[1].cl)[2]),
                        frozen_particles = ranks[1].frozen_total + ranks[2].frozen_total,
                        readbacks = telemetry.step_readbacks,
                        captured_graphs = telemetry.total_captured_graphs,
                        execution_path = lv_exec,
                        floating_state = body_now, floating_markers)
                end
            end

            # If a rebuild also came due on the output-reaching step, run it cleanly before the next interval!
            if !GPUStepState.output_time_reached(sim_time, Float64(SimMetaData.SimulationTime), SimMetaData.GPUClipTimeStepToOutput) &&
                    (dx_accum >= Float64(rebuild_limit) || 0.5 * cumulative_d4 >= halo_skin_trigger)
                @timeit HourGlass "02 Dual-GPU Rebuild & Migrate" begin
                    if SimDualGPU.rebalance_every > 0 && rebuild_count % SimDualGPU.rebalance_every == 0
                        cut_dev = _maybe_rebalance_cut!(ranks, cut_dev, split_axis, Float64(SimKernel.H),
                            SimDualGPU, telemetry; per_plan)
                    end
                    _dual_rebuild_and_migrate!(ranks, cut_dev, split_axis, SimKernel, SimConstants,
                        boundary_mode, halo_skin_actual, transfer_mode, origin, alloc_opts, telemetry;
                        threads_i = SimMetaData.GPUInteractionThreads,
                        K_i = eff.lanes_per_particle, fuse_corrector,
                        per_plan, has_frozen_support, use_zone_grid)
                    rebuild_count += 1
                    dx_accum = 0.0
                    cumulative_d4 = 0.0
                    halo_accepted_fresh = true
                    if SingleNeighbor
                        rstep = HostStep(FloatType(next_unclipped_dt), sim_time, FloatType(u_max))
                        _dual_evaluate_forces!(ranks, false, rstep, SimDensityDiffusion, SimViscosity,
                            SimKernel, SimConstants, FlagKernel, FlagShift, boundary_mode,
                            inter_opts, transfer_mode, telemetry;
                            exchange_state = false, run_mdbc = UseMDBC,
                            include_gravity = Val(true), collect_pair_signal = false,
                            nu0 = nu0_val)
                    end
                end
            end
        end
        end
    catch e
        if e isa InterruptException
            @warn "Dual-GPU simulation interrupted; closing output files and returning latest state."
            run_status = "interrupted"
        else
            run_status = "failed"
            rethrow()
        end
    finally
        try
            if run_status != "failed"
                for r_idx in 1:2
                    CUDA.device!(ranks[r_idx].dev) do
                        CUDA.synchronize(ranks[r_idx].compute_stream)
                        CUDA.synchronize(ranks[r_idx].copy_stream)
                    end
                end
                @timeit HourGlass "13d Dual-GPU Final Download" begin
                    _dual_gather_owned_to_host!(SimParticles, ranks, all_final_fields, origin)
                    final_floating = has_floating ? floating_state(ranks[1].floating) : nothing
                    final_rigid = SimRigidBodyDynamics !== nothing ? rigid_dynamics_state(ranks[1].floating) : nothing
                    final_psi = has_cleaning ? _dual_gather_cleaning_psi(ranks, NumberOfPoints) : nothing
                    final_open = has_open ? _dual_open_boundary_state(ranks, SimParticles) : nothing
                end
            end
        finally
            output.close_files()
            floating_io !== nothing && isopen(floating_io) && close(floating_io)
            spring_io !== nothing && isopen(spring_io) && close(spring_io)
            for r_idx in 1:2
                r = ranks[r_idx]
                CUDA.device!(r.dev) do
                    CUDA.synchronize(r.compute_stream)
                    CUDA.synchronize(r.copy_stream)
                    restore_l2_set_aside!(saved_l2_limits[r_idx])
                end
                r.graphs = nothing
            end
            fluid_counts = ntuple(2) do r_idx
                r = ranks[r_idx]
                if r.cl.partitioned
                    length(r.interior_fluid_indices) + length(r.interface_fluid_indices)
                elseif r.n_owned == 0
                    0
                else
                    CUDA.device!(r.dev) do
                        count(==(Fluid), Array(r.gpu.Type[r.owned_indices]))
                    end
                end
            end
            dev_mem = (_rank_device_bytes(ranks[1]), _rank_device_bytes(ranks[2]))
            host_mem = _rank_host_staging_bytes(ranks[1]) + _rank_host_staging_bytes(ranks[2])
            for r_idx in 1:2
                r = ranks[r_idx]
                free_portable!(r.local_stats_host)
                free_portable!(r.host_stats_exchange)
                free_mapped!(r.mapped_stats)
                free_mapped!(r.cp_dot_mapped)
                free_portable!(r.cp_dot_host)
                free_portable!(r.host_state_stage)
                free_portable!(r.host_state16_stage)
                free_portable!(r.host_wall_rho_stage)
                free_portable!(r.host_bstate_stage)
                free_portable!(r.host_vec_stage)
                free_portable!(r.host_rec_stage)
                free_portable!(r.floating_force_host)
                free_portable!(r.host_scalar_stage)
                free_portable!(r.host_u8_stage)
                free_portable!(r.host_gen_stage)
                free_portable!(r.small_counts_host)
            end
            if StoreLogOutput
                LogFinal(SimLogger, HourGlass)
            end
        end
    end

    # Compute final diagnostics & SimulationResult
    steps = max(0, iteration - initial_steps)
    simulated_time = max(0.0, sim_time - initial_time)
    elapsed = SimulationLoggerConfiguration.elapsed_wall_time(SimLogger)

    final_cut_world = cut_dev + origin[split_axis]
    wall_counts = (ranks[1].n_owned - fluid_counts[1], ranks[2].n_owned - fluid_counts[2])

    # Union grid dims across both ranks (works for both dense CellGrid and 3D GPUSparseGrid)
    o1, d1 = _dual_grid_origin_dims(ranks[1].cl)
    o2, d2 = _dual_grid_origin_dims(ranks[2].cl)
    union_dims = ntuple(d -> Int(max(o1[d] + d1[d], o2[d] + d2[d]) - min(o1[d], o2[d])), Dimensions)

    final_state = (;
        particles = SimParticles,
        floating = final_floating,
        time = SimMetaData.TotalTime,
        iteration = SimMetaData.Iteration,
        timestep = SimMetaData.CurrentTimeStep,
        complete = run_status == "finished",
    )
    if final_psi !== nothing
        final_state = merge(final_state, (; divergence_cleaning = (; psi = final_psi, parameters = SimDivergenceCleaning)))
    end
    if final_rigid !== nothing
        final_state = merge(final_state, (; rigid = final_rigid))
    end
    if final_open !== nothing
        final_state = merge(final_state, (; open_boundary = final_open))
    end

    total_frozen = has_open ? count(==(Frozen), SimParticles.Type) :
        (ranks[1].frozen_total + ranks[2].frozen_total + frozen_extra)

    performance = (;
        steps,
        simulated_time,
        wall_time_seconds = elapsed,
        mean_timestep = steps > 0 ? simulated_time / steps : NaN,
        milliseconds_per_step = steps > 0 ? 1e3 * elapsed / steps : NaN,
        mparticle_steps_per_second = elapsed > 0 && steps > 0 ? (steps * NumberOfPoints / 1e6) / elapsed : NaN,
        output_write_seconds = write_time,
        phase_timings = copy(HourGlass),
        phase_timings_synchronized = SimMetaData.GPUSyncTimers,
    )
    int_frac = ntuple(2) do r_idx
        r = ranks[r_idx]
        n_int = length(r.interior_fluid_indices) + length(r.interior_wall_indices)
        r.n_owned > 0 ? n_int / r.n_owned : 1.0
    end
    dual_diag = (;
        devices = dev_info.ordinals,
        device_names = dev_info.names,
        same_device = dev_info.same_device,
        peer_access = dev_info.peer_access,
        can_map_host_memory = dev_info.can_map_host_memory,
        transfer_mode,
        zero_copy_stats = use_zero_copy_stats,
        dt_sync_every,
        dt_sync_margin = dt_margin,
        halo_skin_factor = SimDualGPU.halo_skin_factor,
        overlap_communication = SimDualGPU.overlap_communication,
        contiguous_interior = (ranks[1].contiguous_interior, ranks[2].contiguous_interior),
        interior_fraction = int_frac,
        graph_updates = telemetry.graph_updates,
        graph_instantiations = telemetry.graph_instantiations,
        split_axis,
        initial_cut = initial_cut_world,
        final_cut = final_cut_world,
        rebalances = telemetry.rebalances,
        final_owned_counts = (ranks[1].n_owned, ranks[2].n_owned),
        final_fluid_counts = fluid_counts,
        final_wall_counts = wall_counts,
        final_halo_counts = (ranks[1].n_halo, ranks[2].n_halo),
        peak_owned_counts = (ranks[1].peak_owned, ranks[2].peak_owned),
        peak_halo_counts = (ranks[1].peak_halo, ranks[2].peak_halo),
        total_migrated_particles = telemetry.total_migrated,
        halo_exchanges = telemetry.halo_exchanges,
        total_halo_bytes = telemetry.total_halo_bytes,
        total_migration_bytes = telemetry.total_migration_bytes,
        device_memory_bytes = dev_mem,
        host_staging_bytes = host_mem,
    )
    run_diagnostics = (;
        particle_count = NumberOfPoints,
        output_frames,
        cell_list_rebuilds = ranks[1].cl.nrebuilds,
        grid_dims = union_dims,
        periodic_source_rebuilds = 0,
        periodic_source_count = 0,
        frozen_particles = total_frozen,
        step_state_readbacks = telemetry.step_readbacks,
        grid_status_readbacks = ranks[1].cl.grid_status_readbacks + ranks[2].cl.grid_status_readbacks,
        capacity_growths = ranks[1].cl.capacity_growths + ranks[2].cl.capacity_growths,
        bbox_host_readbacks = ranks[1].cl.bbox_host_readbacks + ranks[2].cl.bbox_host_readbacks,
        captured_graphs = telemetry.total_captured_graphs,
        dual_gpu = dual_diag,
    )
    if isph_diag !== nothing
        run_diagnostics = merge(run_diagnostics, (; isph = isph_diag, pcg = isph_diag))
    end
    if dual_symp_diag !== nothing
        run_diagnostics = merge(run_diagnostics, (; timestep_criteria = dual_symp_diag))
    end
    exec_path = telemetry.graph_batches > 0 ?
        (telemetry.direct_batches > 0 ? :dual_gpu_mixed : :dual_gpu_graph) :
        (telemetry.direct_batches > 0 ? :dual_gpu_direct : :not_run)
    final_config = merge(resolved_config, (;
        execution = (;
            path = exec_path,
            graph_batches = telemetry.graph_batches,
            direct_batches = telemetry.direct_batches,
            graph_updates = telemetry.graph_updates,
            graph_instantiations = telemetry.graph_instantiations,
            graph_capture_failures = telemetry.graph_capture_failures,
            graph_capture_error = telemetry.graph_capture_error),
    ))
    termination_reason = run_status == "finished" ? :completed : Symbol(run_status)
    result = SimulationResult(final_state, performance, run_diagnostics, termination_reason, final_config)

    if SimLiveViewer !== nothing
        end_simulation!(SimLiveViewer, run_status == "finished" ? "completed" : run_status,
            SimParticles, performance, run_diagnostics, result.configuration, nothing, nothing;
            final_time = Float64(SimMetaData.TotalTime),
            final_iteration = Int(SimMetaData.Iteration),
            final_dt = Float64(SimMetaData.CurrentTimeStep),
            final_frame = Int(output_frames))
    end
    if SimMetaData.VisualizeInParaview
        OpenParaviewFile(SimMetaData.SaveLocation, SimMetaData.SimulationName, SimMetaData;
            pressure_range = paraview_pressure_range)
    end
    if StoreLogOutput && SimMetaData.OpenLogFile
        AutoOpenLogFile(SimLogger)
    end
    return result
end

function _dual_rigid_dt_init_kernel!(out::CuDeviceVector{Float64}, ctrl, dt_base::T) where {T}
    @inbounds out[1] = Float64(GPUStepState.controlled_timestep(ctrl, dt_base))
    return nothing
end

