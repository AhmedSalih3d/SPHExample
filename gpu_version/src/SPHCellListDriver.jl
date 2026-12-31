# Included in SPHCellList.jl

#---------------------------------------------------------------
# Driver
#---------------------------------------------------------------

include("GPUDualSymplecticDriver.jl")
include("GPUISPHDriver.jl")

function run_variable_resolution end
function run_dual_variable_resolution end
function run_dual_gpu end
function resolve_dual_gpu_config end
function dual_gpu_available end

"""
    RunSimulation(; SimGeometry, SimMetaData, SimConstants, SimKernel, SimLogger,
                    SimParticles, SimViscosity, SimDensityDiffusion, SimTimeStepping,
                    ParticleNormalsPath, SimMeasurements = nothing, SimExternalForces = nothing,
                    SimRotation = nothing,
                    SimMotion = nothing,
                    ParaviewPressureRange = nothing)

Run a complete simulation on the GPU. Same interface as the CPU version: the
shifting, kernel output, mDBC and log modes are the type parameters of
`SimMetaData`, the time stepping scheme is `SimTimeStepping`
(`SymplecticTimeStepping()` or `SingleNeighborTimeStepping()`). On return the
host `SimParticles` hold the final state (reordered by cell, like the CPU
version). Returns a [`SimulationResult`](@ref) with final host state,
performance statistics, diagnostics and a termination reason. Ignoring the
return value preserves existing usage. Interrupted runs return
`:interrupted` with `final_state.complete = false`; other errors propagate.
`DualSPHysicsSymplectic()` selects the separate reference DBC integration,
Float64 clock and neighbour-relative timestep limits. It requires direct
execution and the supported reference physics; see the wave-maker case guide.
`result.configuration` reports requested/supported/effective settings and
fallback reasons, plus observed graph/direct batch counts. It is available
with `NoLog` too; `StoreLog` prints the startup configuration before the progress
table and keeps subsequent configuration reports in the saved log only.

`SimMetaData.GPUClipTimeStepToOutput = true` clips adaptive steps to output
deadlines and ends exactly at `SimulationTime` in the metadata's precision.
The default `false` preserves full adaptive steps and strict overshoot.
Clipping changes trajectories and may change step counts.
`SimOutputClipTimes` can specify a subset of the output schedule
at which to clip in the standard symplectic solver. Other outputs sample
the first accepted step at or after their requested time.

With `SimMetaData.GPUDoublePosition` the positions (and ghost node
positions) are integrated in `Float64` while everything else stays in
`FloatType`; the pair loops then work on cell relative positions in
`FloatType` (see `GPUCellGrid`). Host particle arrays allocated with
`AllocateDataStructures(SimGeometry, SimMetaData)` already hold `Float64`
positions; other host arrays are converted on upload and download.

`SimMeasurements` optionally records selected pressure, velocity, water-column
and free-surface series at output times. With asynchronous output, samples are
computed by the output worker rather than the timestep kernels.

`SimExternalForces` accepts an `ExternalForce` or a tuple/vector of histories,
one per fluid `GroupMarker`. Forces are evaluated on the device at each
derivative evaluation, including startup/rebuilds and the predictor state at
half time. The single-neighbor scheme carries the previous evaluated total
acceleration into its next predictor. Gravity is applied once and the final
total acceleration participates in the adaptive timestep reduction.

`SimDamping` accepts `DampingZone`, `DampingBox`, `DampingCylinder`, or `UniformFlowZone` values,
individually or in a tuple/vector. Completed fluid velocities are damped or relaxed at
their accepted positions after integration; boundaries, floating bodies and
frozen particles are unchanged. This works with both CPU-style schemes, CUDA
graphs and `DualSPHysicsSymplectic`.

`SimMetaData.VariableResolution = VariableResolutionConfig(region; fine_geometry, ...)`
selects the two-domain GPU backend. The ordinary `SimGeometry`, `SimConstants`,
`SimKernel` and `SimParticles` describe its coarse domain. Fine constants/kernel
can be supplied or derived from the ratio. The normal output names, selected
fields, schedules, logger and `SimulationResult` are used; `SimParticles` is
resized to the final exported combined state. `final_state.resolution` contains
the two host domain snapshots. See `VariableResolutionConfig` for supported
models and boundary modes. `SimDamping` acts on both domains.

`SimRotation = RotationMotion(...)` prescribes physical rotation of one
`Moving` group in nonperiodic 2D DBC cases. The input geometry is the zero-angle
reference. Walls are placed absolutely at the start, predictor and accepted
times, with matching angular wall velocity and refreshed cell-relative
positions. Gravity remains in world coordinates; no external forces are implied.

`SimMotion = PrescribedMotion(...)` or `MotionSystem(...)` extends absolute
placement to translations, arbitrary-axis 3D rotations, circular translation,
sequences and hierarchical motion in nonperiodic 2D/3D DBC cases. Nonperiodic
Simple mDBC cases support translation-only motion; the moving ghost point is
rebuilt from its fixed wall-normal offset. Sampled histories and analytical
segments provide matching trajectory derivatives. Periodic DBC cases also
support independent translations with zero displacement along the periodic
axis; rotations and parent hierarchies remain unsupported.
`SimMotion`, `SimRotation` and `MotionDetails` must target disjoint groups.
These motion features do not imply numerical equivalence with DualSPHysics'
increment-based wall velocities or its event/XML system.

`ParaviewPressureRange = (min, max)` fixes the generated ParaView pressure color
scale in Pa. By default use zero through the hydrostatic pressure of the initial
fluid height plus one particle spacing. This scale stays fixed across frames;
use an explicit range for impacts or negative pressures.
"""
mutable struct _RunOutputState
    Dimensions::Int
    SimMetaData::Any
    SimConstants::Any
    SimParticles::Any
    SimKernel::Any
    SimLogger::SimulationLogger
    HourGlass::TimerOutput
    StoreLogOutput::Bool
    NumberOfPoints::Int
    initial_steps::Int
    damping::Any
    paraview_pressure_range::Any
    gpu::Any
    cl::Any
    state::Any
    floating::Any
    floating_markers::Any
    floating_log::Any
    has_floating::Bool
    sample_floating::Bool
    output::Any
    gpu_buffers::Any
    output_memory::Any
    staging::Any
    free::Any
    jobs::Any
    host_frames::Any
    ready::Any
    writer::Any
    collector::Any
    pipeline::Union{Nothing, OutputPipeline}
    measurement_fields::Any
    direct_writer_slabs::Bool
    reuse_output_order::Bool
    occ_ws::Union{Nothing, OccupiedCellsWorkspace}
    export_scale::Any
    current_grid_due::Bool
    write_time::Float64
    output_frames::Int
    grid_cells_scratch::Any
    grid_cells_seen::Any
    output_workers_stopped::Bool
    output_streams_closed::Bool
    output_finalized::Bool
    live_viewer::Union{Nothing, LiveViewer}
    isph_state::Any
    _RunOutputState() = new()
end

function _run_log_floating!(os::_RunOutputState, t, @nospecialize(s))
    os.floating_log === nothing && return nothing
    floating = os.floating
    floating_markers = os.floating_markers
    Dimensions = os.Dimensions
    for b in 1:Int(floating.nbodies)
        if Dimensions == 2
            row = (t, b, floating_markers[b], s.center[b]..., s.velocity[b]..., s.angle[b], s.omega[b], s.load_force[b]..., s.load_torque[b])
            if hasproperty(s, :constraint_force)
                total = s.load_force[b] + s.constraint_force[b] + s.gravity_force[b]
                row = (row..., s.constraint_force[b]..., s.constraint_torque[b], s.gravity_force[b]..., total...)
            end
            println(os.floating_log, join(row, ","))
        else
            row = (t, b, floating_markers[b], s.center[b]..., s.velocity[b]...,
                s.orientation[b]..., s.omega[b]..., s.load_force[b]..., s.load_torque[b]...)
            if hasproperty(s, :constraint_force)
                total = s.load_force[b] + s.constraint_force[b] + s.gravity_force[b]
                row = (row..., s.constraint_force[b]..., s.constraint_torque[b]..., s.gravity_force[b]..., total...)
            end
            println(os.floating_log, join(row, ","))
        end
    end
    flush(os.floating_log)
    return nothing
end

function _run_enqueue_frame!(os::_RunOutputState, @nospecialize(dl))
    return enqueue_download!(dl, os.gpu; floating = os.floating,
        rebuild_count = os.reuse_output_order ? os.cl.nrebuilds : nothing,
        occ_ws = os.occ_ws, grid = os.cl.grid, H = os.SimKernel.H,
        export_scale = os.export_scale, export_grid = os.current_grid_due,
        async_output = os.SimMetaData.GPUAsyncOutput,
        extra_pressure = os.isph_state === nothing ? nothing : os.isph_state.pressure,
        extra_free_surface = os.isph_state === nothing ? nothing : os.isph_state.ppe.free_surface)
end

@inline function _live_publish_collector!(os::_RunOutputState, @nospecialize(dl), @nospecialize(job::OutputFrameJob))
    lv = os.live_viewer
    lv === nothing && return nothing
    publish_download_frame!(lv, dl, job.counter, job.time, job.dt, job.wall_time, job.iteration;
        export_scale = os.export_scale)
    st = os.state
    cl = os.cl
    exec_path = st.graph_batches > 0 ? (st.direct_batches > 0 ? :mixed : :cuda_graph) :
        (st.direct_batches > 0 ? :direct : :not_run)
    flt = os.floating
    flt_masses = flt !== nothing ? Array(flt.mass) : nothing
    spr_forces = nothing
    spr_torques = nothing
    if flt !== nothing && hasproperty(flt, :springs) && !isempty(flt.springs)
        try
            nb = Int(flt.nbodies)
            sf = [zeros(Float64, 3) for _ in 1:nb]
            stq = [zeros(Float64, 3) for _ in 1:nb]
            for sp in floating_spring_state(flt)
                b = Int(sp.body)
                if 1 <= b <= nb
                    f = sp.force
                    sf[b][1] += Float64(f[1]); sf[b][2] += Float64(f[2])
                    length(f) >= 3 && (sf[b][3] += Float64(f[3]))
                    t = sp.torque
                    if t isa Number
                        stq[b][3] += Float64(t)
                    else
                        stq[b][1] += Float64(t[1]); stq[b][2] += Float64(t[2])
                        length(t) >= 3 && (stq[b][3] += Float64(t[3]))
                    end
                end
            end
            spr_forces = sf
            spr_torques = stq
        catch
        end
    end
    moving_forces = compute_moving_forces(dl, Float64(os.SimConstants.m₀), os.Dimensions, dl.origin)
    publish_telemetry!(lv;
        frame = job.counter,
        iteration = job.iteration,
        sim_time = job.time,
        dt = job.dt,
        wall_time = job.wall_time,
        cell_list_rebuilds = cl.nrebuilds,
        grid_dims = cl.grid.dims,
        frozen_particles = cl.frozen_total,
        readbacks = st.readbacks,
        captured_graphs = length(st.graphs) + (os.isph_state === nothing ? 0 : GPUPPE._captured_graph_count(os.isph_state.ppe)),
        execution_path = exec_path,
        floating_state = dl.floating,
        floating_markers = os.floating_markers,
        floating_masses = flt_masses,
        gravity_g = Float64(os.SimConstants.g),
        spring_forces = spr_forces,
        spring_torques = spr_torques,
        moving_forces = moving_forces,
        origin = dl.origin)
    return nothing
end

function _run_write_frame!(os::_RunOutputState, @nospecialize(job::OutputFrameJob))
    t0 = time()
    dl = job.download
    SimMetaData = os.SimMetaData
    SimParticles = os.SimParticles
    Dimensions = os.Dimensions
    if !SimMetaData.GPUAsyncOutput
        CUDA.synchronize(dl.event)
        _live_publish_collector!(os, dl, job)
    end
    UniqueCells = if os.measurement_fields === nothing && isempty(dl.cid)
        CartesianIndex{Dimensions}[]
    else
        apply_download!(dl, SimParticles, job.grid;
            fields = os.measurement_fields === nothing ? () : os.measurement_fields)
    end
    os.sample_floating || _run_log_floating!(os, job.time, dl.floating === nothing || iszero(dl.origin) ? dl.floating :
        merge(dl.floating, (; center = [SVector{Dimensions, Float64}(c) + dl.origin for c in dl.floating.center])))
    SimMetaData.IndexCounter = length(UniqueCells)
    os.output.save_particles(job.counter, job.time; download = dl, staged_slot = os.direct_writer_slabs)
    if SimMetaData.ExportGridCells && dl.grid_due
        grid_cells = if dl.grid_gpu_used && gpu_occupied_cells_valid(dl.grid_header, dl.grid_linear)
            decode_occupied_cells!(os.grid_cells_scratch, dl.grid_linear, Int(dl.grid_header[1]),
                dl.grid_box_origin, dl.grid_box_dims)
        elseif !isempty(dl.grid_fallback)
            dl.grid_fallback
        else
            occupied_cells_host(first(dl.buffers), os.export_scale,
                os.grid_cells_scratch, os.grid_cells_seen; origin = dl.origin)
        end
        SimMetaData.IndexCounter = length(grid_cells)
        os.output.save_grid(job.counter, grid_cells, SimParticles, job.time)
    end
    if !SimMetaData.GPUAsyncOutput
        put!(os.free, dl)
    end
    os.write_time += time() - t0
    os.output_frames += 1
    return nothing
end

function _run_writer_task!(os::_RunOutputState)
    for job in os.ready
        _run_write_frame!(os, job)
        put!(os.host_frames.free, job.download)
    end
    return nothing
end

function _run_collector_task!(os::_RunOutputState)
    D = os.Dimensions
    try
        for job in os.jobs
            frame = acquire_output_frame!(os.host_frames)
            collect_download!(frame, job.download; export_scale = os.export_scale)
            _live_publish_collector!(os, job.download, job)
            os.direct_writer_slabs && os.output.stage_particles(job.download)
            put!(os.free, job.download)
            put!(os.ready, OutputFrameJob{D}(frame, job.counter, job.time, job.grid, job.dt, job.wall_time, job.iteration))
        end
    finally
        close(os.ready)
    end
    return nothing
end

function _run_stop_output_workers!(os::_RunOutputState)
    os.output_workers_stopped && return nothing
    os.output_workers_stopped = true
    close(os.jobs)
    try
        os.collector === nothing || wait(os.collector)
    finally
        try
            os.writer === nothing || wait(os.writer)
        finally
            try
                CUDA.synchronize()
                foreach(free!, os.staging)
            finally
                os.floating_log === nothing || close(os.floating_log)
            end
        end
    end
    return nothing
end

function _run_close_output_streams!(os::_RunOutputState)
    os.output_streams_closed && return nothing
    @timeit os.HourGlass "13c Close Data Streams" begin
        try
            _run_stop_output_workers!(os)
        finally
            os.output.close_files()
        end
    end
    os.output_streams_closed = true
    return nothing
end

function _run_finalize_output!(os::_RunOutputState, status::String, exit_finalizer::Ref{Union{Nothing, Function}})
    os.output_finalized && return nothing
    _run_close_output_streams!(os)

    SimMetaData = os.SimMetaData
    SimLogger = os.SimLogger
    HourGlass = os.HourGlass
    cl = os.cl
    state = os.state
    pipeline = os.pipeline

    AutoOpenParaview(SimMetaData, os.SimConstants, os.output.variable_names;
        pressure_range = os.paraview_pressure_range,
        show_damping = !isempty(os.damping))
    AutoOpenLiveViewer(SimMetaData; viewer = os.live_viewer)

    if os.StoreLogOutput
        log_effective_configuration(SimLogger, configuration_snapshot(state); phase = "final", to_console = false)
        elapsed = SimulationLoggerConfiguration.elapsed_wall_time(SimLogger)
        steps_taken = max(0, SimMetaData.Iteration - os.initial_steps)
        physical_progress = max(0.0, Float64(SimMetaData.TotalTime) - SimLogger.clock.initial_time)
        ms_per_step = steps_taken > 0 ? 1e3 * elapsed / steps_taken : NaN
        mparticle_steps_per_s = elapsed > 0 && steps_taken > 0 ?
            (steps_taken * os.NumberOfPoints / 1e6) / elapsed : NaN
        mean_dt = steps_taken > 0 ? physical_progress / steps_taken : NaN
        log_lines = String[
            "Cell list rebuilds: $(cl.nrebuilds), grid dims: $(cl.grid.dims)",
        ]
        cl.fixed_grid && push!(log_lines, "Fixed-grid frozen particles (total): $(cl.frozen_total)")
        push!(log_lines, "Device grid status reads: $(cl.grid_status_readbacks), capacity growths: $(cl.capacity_growths), " *
              "bounding-box host partial reads: $(cl.bbox_host_readbacks)")
        captured_graphs_count = length(state.graphs) + (os.isph_state === nothing ? 0 : GPUPPE._captured_graph_count(os.isph_state.ppe))
        push!(log_lines, "Host read backs of the step state: $(state.readbacks) for $(SimMetaData.Iteration) steps, " *
              "captured step graphs: $(captured_graphs_count)")
        os.isph_state === nothing ||
            push!(log_lines, SimulationLoggerConfiguration.pcg_summary_line(
                GPUPPE.pcg_telemetry_summary(os.isph_state.ppe)))
        pipeline === nothing ||
            push!(log_lines, "Pipelined batches: $(pipeline.frames) output frames queued behind their batch, " *
                  "$(pipeline.discarded) queued downloads discarded")
        if steps_taken > 0 && isfinite(ms_per_step) && isfinite(mparticle_steps_per_s)
            push!(log_lines, @sprintf("Solver throughput: %.4f ms/step, %.4f M particle-steps/s, mean dt = %.6e s (%d steps)",
                           ms_per_step, mparticle_steps_per_s, mean_dt, steps_taken))
        end
        if !SimMetaData.GPUSyncTimers
            push!(log_lines, "TimerOutput note: GPUSyncTimers = false; phase timings reflect asynchronous host enqueue and readback wait boundaries rather than per-kernel GPU execution time.")
        end
        push!(log_lines, @sprintf("Output frame write time (%s): %.2f [s], %d frames buffered per file flush",
                       SimMetaData.GPUAsyncOutput ? "writer task, overlapped with GPU work" : "simulation thread",
                       os.write_time, os.output.frames_per_flush))
        SimulationLoggerConfiguration.emit_log_lines(SimLogger.Logger, log_lines)
        SimulationLoggerConfiguration.log_gpu_memory(SimLogger, os.gpu_buffers, os.NumberOfPoints;
            phase = "final, current cell-list capacity", output_memory = os.output_memory)
        LogFinal(SimLogger, HourGlass; status = status)

        close(SimLogger.LoggerIo)
        AutoOpenLogFile(SimLogger, SimMetaData)
    else
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
    end

    println(stdout, sprint(_format_timer_table, HourGlass))
    os.output_finalized = true
    exit_finalizer[] = nothing
    return nothing
end

struct _OutputAcquireFn; os::_RunOutputState; end
(f::_OutputAcquireFn)() = take!(f.os.free)
struct _OutputEnqueueFn; os::_RunOutputState; end
(f::_OutputEnqueueFn)(@nospecialize(dl)) = _run_enqueue_frame!(f.os, dl)
struct _OutputReleaseFn; os::_RunOutputState; end
(f::_OutputReleaseFn)(@nospecialize(dl)) = put!(f.os.free, dl)
struct _OutputWriterFn; os::_RunOutputState; end
(f::_OutputWriterFn)() = _run_writer_task!(f.os)
struct _OutputCollectorFn; os::_RunOutputState; end
(f::_OutputCollectorFn)() = _run_collector_task!(f.os)
struct _ExitFinalizerFn
    os::_RunOutputState
    ref::Ref{Union{Nothing, Function}}
end
function (f::_ExitFinalizerFn)()
    if !f.os.output_finalized
        @warn "Julia is exiting before the simulation completed; closing VTKHDF output, " *
              "finalizing the log, and opening ParaView for the data written so far."
        _run_finalize_output!(f.os, "stopped as Julia exited", f.ref)
    end
    return nothing
end

mutable struct _RunSimArgs
    SimGeometry::Any; SimMetaData::Any; SimConstants::Any
    SimKernel::Any; SimLogger::SimulationLogger; SimParticles::Any
    SimViscosity::Any; SimDensityDiffusion::Any; SimTimeStepping::Any
    ParticleNormalsPath::Union{Nothing, String}
    SimMeasurements::Union{Nothing, MeasurementConfig}
    SimExternalForces::Any; SimRigidBodyDynamics::Any; SimOpenBoundaries::Any
    SimDamping::Any; SimDivergenceCleaning::Any; SimConservativePressure::Any; SimDensityObserver::Any
    SimStateSampling::Any; SimOutputClipTimes::Union{Nothing, Vector{Float64}}
    SimRotation::Union{Nothing, RotationMotion}
    SimMotion::Union{Nothing, PrescribedMotion, MotionSystem}
    ParaviewPressureRange::Any; SimL2Policy::Union{Nothing, L2AccessPolicy}
    SimLiveViewer::Union{Nothing, LiveViewer}
    SimRestart::Union{Nothing, RestartCheckpoint, AbstractString}
    SimDualGPU::Any
    _RunSimArgs() = new()
end

"""
    RunSimulation(; SimGeometry, SimMetaData, SimConstants, SimKernel,
                    SimLogger, SimParticles, SimViscosity, SimDensityDiffusion,
                    SimTimeStepping, kwargs...) -> SimulationResult

Run a 2D or 3D SPH simulation on one or two NVIDIA CUDA GPUs and return a
[`SimulationResult`](@ref) containing final state, output paths, and runtime
diagnostics.

Optional keyword arguments enable mDBC normals (`ParticleNormalsPath`), probes
(`SimMeasurements`), external forces (`SimExternalForces`), rigid/floating body
constraints (`SimRigidBodyDynamics`), open boundaries (`SimOpenBoundaries`),
damping zones (`SimDamping`), divergence cleaning (`SimDivergenceCleaning`),
conservative pressure (`SimConservativePressure`), prescribed motions
(`SimRotation`, `SimMotion`), live streaming (`SimLiveViewer`), restart
checkpoints (`SimRestart`), and dual-GPU execution (`SimDualGPU`).
"""
function RunSimulation(; SimGeometry::AbstractVector,
    SimMetaData::SimulationMetaData,
    SimConstants::SimulationConstants,
    SimKernel::SPHKernelInstance,
    SimLogger::SimulationLogger,
    SimParticles::StructArray,
    SimViscosity::SPHViscosity,
    SimDensityDiffusion::SPHDensityDiffusion,
    SimTimeStepping::TimeSteppingMode,
    ParticleNormalsPath::Union{Nothing, String} = nothing,
    SimMeasurements::Union{Nothing, MeasurementConfig} = nothing,
    SimExternalForces = nothing,
    SimRigidBodyDynamics = nothing,
    SimOpenBoundaries = nothing,
    SimDamping = nothing,
    SimDivergenceCleaning = nothing,
    SimConservativePressure::Union{Nothing, ConservativePressure} = nothing,
    # Opt-in synchronous stage observer; see validation case density_budget.jl.
    SimDensityObserver = nothing,
    SimStateSampling = nothing,
    SimOutputClipTimes::Union{Nothing,Vector{Float64}} = nothing,
    SimRotation::Union{Nothing,RotationMotion} = nothing,
    SimMotion::Union{Nothing,PrescribedMotion,MotionSystem} = nothing,
    ParaviewPressureRange = nothing,
    SimL2Policy::Union{Nothing, L2AccessPolicy} = nothing,
    SimLiveViewer::Union{Nothing, LiveViewer} = nothing,
    SimRestart::Union{Nothing, RestartCheckpoint, AbstractString} = nothing,
    SimDualGPU = nothing,
    )
    a = _RunSimArgs()
    a.SimGeometry = SimGeometry; a.SimMetaData = SimMetaData
    a.SimConstants = SimConstants; a.SimKernel = SimKernel; a.SimLogger = SimLogger
    a.SimParticles = SimParticles; a.SimViscosity = SimViscosity
    a.SimDensityDiffusion = SimDensityDiffusion; a.SimTimeStepping = SimTimeStepping
    a.ParticleNormalsPath = ParticleNormalsPath; a.SimMeasurements = SimMeasurements
    a.SimExternalForces = SimExternalForces; a.SimRigidBodyDynamics = SimRigidBodyDynamics
    a.SimOpenBoundaries = SimOpenBoundaries; a.SimDamping = SimDamping
    a.SimDivergenceCleaning = SimDivergenceCleaning; a.SimConservativePressure = SimConservativePressure; a.SimDensityObserver = SimDensityObserver
    a.SimStateSampling = SimStateSampling; a.SimOutputClipTimes = SimOutputClipTimes
    a.SimRotation = SimRotation; a.SimMotion = SimMotion
    a.ParaviewPressureRange = ParaviewPressureRange; a.SimL2Policy = SimL2Policy
    a.SimLiveViewer = SimLiveViewer; a.SimRestart = SimRestart; a.SimDualGPU = SimDualGPU
    return _run_simulation_body!(a)
end

@noinline function _run_simulation_body!(a::_RunSimArgs)
    (; SimGeometry, SimMetaData, SimConstants, SimKernel, SimLogger, SimParticles,
       SimViscosity, SimDensityDiffusion, SimTimeStepping, ParticleNormalsPath, SimMeasurements,
       SimExternalForces, SimRigidBodyDynamics, SimOpenBoundaries, SimDamping, SimDivergenceCleaning, SimConservativePressure,
       SimDensityObserver, SimStateSampling, SimOutputClipTimes, SimRotation, SimMotion,
       ParaviewPressureRange, SimL2Policy, SimLiveViewer, SimRestart, SimDualGPU) = a
    effective_dual_spec = SimDualGPU !== nothing ? SimDualGPU : SimMetaData.GPUDualGPU
    dual_cfg = resolve_dual_gpu_config(effective_dual_spec)
    if dual_cfg !== nothing
        if dual_cfg.fallback_single_gpu && dual_cfg.devices === nothing && !dual_gpu_available()
            @info "DualGPU (:auto): fewer than 2 CUDA devices detected; running on single GPU."
        else
            return run_dual_gpu(; SimDualGPU = dual_cfg, SimGeometry, SimMetaData, SimConstants, SimKernel, SimLogger,
                SimParticles, SimViscosity, SimDensityDiffusion, SimTimeStepping, ParticleNormalsPath,
                SimMeasurements, SimExternalForces, SimRigidBodyDynamics, SimOpenBoundaries, SimDamping,
                SimDivergenceCleaning, SimConservativePressure, SimDensityObserver, SimStateSampling, SimOutputClipTimes,
                SimRotation, SimMotion, ParaviewPressureRange, SimL2Policy,
                SimLiveViewer, SimRestart)
        end
    end
    Dimensions, FloatType, SMode, KMode, BMode, LMode = typeof(SimMetaData).parameters
    if SimTimeStepping isa ISPHTimeStepping && !hasproperty(SimParticles, :Pressure)
        SimParticles = StructArray(merge(StructArrays.components(SimParticles), (; Pressure = zeros(FloatType, length(SimParticles)))))
    end
    has_floating_geom = any(g -> g.Type == Floating || g.Floating !== nothing, SimGeometry)
    restart_floating = nothing
    if SimRestart !== nothing
        checkpoint = SimRestart isa AbstractString ? load_restart_checkpoint(SimRestart) : SimRestart
        restart_floating = checkpoint.floating
        if has_floating_geom || restart_floating !== nothing
            SimRigidBodyDynamics === nothing && SimMetaData.VariableResolution === nothing &&
                !hasproperty(restart_floating, :constraint_force) ||
                throw(ArgumentError("Floating-body restart does not support native multibody dynamics or variable resolution."))
            has_floating_geom && restart_floating !== nothing ||
                throw(ArgumentError("Floating-body restart requires the original floating geometry and a checkpoint with body state."))
            if hasproperty(restart_floating, :group_markers)
                markers = [g.GroupMarker for g in SimGeometry if g.Type == Floating]
                restart_floating.group_markers == markers ||
                    throw(ArgumentError("Floating-body restart requires the original order of floating group markers."))
            end
        end
        prepare_restart!(SimParticles, SimMetaData, checkpoint;
            SimConstants, SimKernel, SimViscosity, SimDensityDiffusion, SimTimeStepping)
    end
    # Background sweep workers share cancellation but must not attach to the default viewer.
    builder_cancel = get(task_local_storage(), :sph_builder_cancel, nothing)
    if builder_cancel === nothing || SimLiveViewer !== nothing
        SimLiveViewer = resolve_live_viewer(SimLiveViewer)
    end
    SimGeometry isa Vector{SPHGeometry{Dimensions, FloatType}} ||
        throw(MethodError(RunSimulation, (SimGeometry, SimMetaData)))

    validate_shifting(SMode, SimTimeStepping, SimMetaData.VariableResolution)
    sample_floating = SimStateSampling !== nothing && get(SimStateSampling, :floating_history, false)
    if SimStateSampling !== nothing
        times = SimStateSampling.times
        independent_body_history = Dimensions == 3 && sample_floating && SimMetaData.GPUClipTimeStepToOutput
        (SimMetaData.VariableResolution === nothing || independent_body_history) && !isempty(times) &&
            all(isfinite, times) && all(>(0), diff(times)) && SimMetaData.TotalTime < first(times) &&
            last(times) <= SimMetaData.SimulationTime ||
            throw(ArgumentError("State sampling requires strictly increasing deadlines within the run; variable resolution supports only clipped 3D floating histories"))
    end
    CUDA.functional() || error("CUDA is not functional on this machine; use the CPU package SPHExample instead.")
    if SimOutputClipTimes !== nothing
        outputs = SimMetaData.OutputTimes
        SimMetaData.GPUClipTimeStepToOutput && SimTimeStepping isa SymplecticTimeStepping &&
            SimMetaData.VariableResolution === nothing && SimOpenBoundaries === nothing &&
            outputs isa Vector{Float64} && !isempty(SimOutputClipTimes) &&
            all(>(0), diff(SimOutputClipTimes)) && first(SimOutputClipTimes) > 0 &&
            last(SimOutputClipTimes) == SimMetaData.SimulationTime && all(in(outputs), SimOutputClipTimes) ||
            throw(ArgumentError("SimOutputClipTimes requires standard clipped symplectic output and an increasing subset of OutputTimes ending at SimulationTime"))
    end
    if SimDensityObserver !== nothing
        !SimMetaData.GPUUseGraph && !SimMetaData.GPUFusePredictor &&
            !SimMetaData.GPUCacheInteractionFields && !SimMetaData.GPURadialInteractions &&
            !SimMetaData.GPUInteractionFastMath && SimMetaData.GPULanesPerParticle == 1 &&
            BMode === NoMDBC && SMode === NoShifting &&
            SimTimeStepping isa SymplecticTimeStepping && SimMetaData.VariableResolution === nothing &&
            SimMetaData.Periodicity === nothing && SimOpenBoundaries === nothing &&
            SimDivergenceCleaning === nothing && SimRigidBodyDynamics === nothing &&
            SimRotation === nothing && SimExternalForces === nothing && SimDamping === nothing &&
            all(g -> g.Type in (Fluid, Fixed, Moving), SimGeometry) &&
            SimDensityDiffusion isa Union{ZeroDensityDiffusion, ZeroGravityLinearDensityDiffusion, LinearDensityDiffusion} ||
            throw(ArgumentError("Density observer requires direct one-lane unfused uncached reference DBC/NoShifting symplectic stepping with no additional physics"))
    end
    !(SimTimeStepping isa ISPHTimeStepping) && !SimMetaData.GPULegacyTimestep && SimMetaData.GPUTimestepDiagnosticsEvery > 0 &&
        throw(ArgumentError("Pairwise timestep limiter provenance is not implemented; set GPULegacyTimestep=true for the legacy diagnostic"))
    validate_cleaning(SimDivergenceCleaning,SimMetaData,SimKernel,SimTimeStepping;
        open_boundary=SimOpenBoundaries,floating=any(g -> g.Type == Floating,SimGeometry))
    if BMode <: WallContactMDBC
        SimMetaData.VariableResolution === nothing && SimMetaData.Periodicity === nothing &&
            (SimTimeStepping isa SymplecticTimeStepping || SimTimeStepping isa ISPHTimeStepping) &&
            (SMode === NoShifting || SMode <: ConsistentShifting) ||
            throw(ArgumentError("$BMode requires uniform, nonperiodic symplectic or ISPH stepping with NoShifting or ConsistentShifting"))
    end
    if SimMetaData.VariableResolution !== nothing && SimTimeStepping isa DualSPHysicsSymplectic && SimTimeStepping.respect_stability_limits
        throw(ArgumentError("Current-stage timestep retries require uniform resolution; strict variable-resolution stepping is not implemented"))
    end
    if SimOpenBoundaries !== nothing
        is_isph_open = SimTimeStepping isa ISPHTimeStepping
        supported_open_mode = (SimOpenBoundaries isa OpenChannel{FloatType} && (BMode in (NoMDBC, SalihBC) || (is_isph_open && BMode in (SimpleMDBC, UpdatedMDBC, FreeSlipMDBC)))) ||
            (SimOpenBoundaries isa ImpingingJet{FloatType} && (BMode in (SimpleMDBC, UpdatedMDBC, SalihBC) || (is_isph_open && BMode in (NoMDBC, FreeSlipMDBC))))
        supported_open_mode |= SimOpenBoundaries isa SpinningInlet{FloatType} && !is_isph_open && BMode === NoMDBC
        valid_dims = SimOpenBoundaries isa SpinningInlet ? Dimensions == 3 : SimOpenBoundaries isa OpenChannel ? Dimensions in (2,3) : Dimensions == 2
        supported_open_mode && valid_dims && SMode === NoShifting &&
            SimMetaData.Periodicity === nothing && SimMetaData.VariableResolution === nothing && !SimMetaData.GPUFixedGrid &&
            !(SimTimeStepping isa DualSPHysicsSymplectic) && SimMetaData.TotalTime == 0 && SimMetaData.Iteration == 0 &&
            SimMotion === nothing && SimRotation === nothing &&
            SimExternalForces === nothing && SimDamping === nothing ||
            throw(ArgumentError("Open boundaries require matching precision, a nonperiodic expanding grid, no shifting and no prescribed/external particle motion. Use 3D WCSPH and NoMDBC for SpinningInlet, 2D/3D for OpenChannel or 2D for ImpingingJet. WCSPH channels use DBC or SalihBC and impinging jets require mDBC or SalihBC."))
    end
    custom_interaction_mass = any(g -> g.Floating !== nothing && g.Floating.InteractionMass !== nothing,SimGeometry)
    if custom_interaction_mass
        SimMetaData.Periodicity === nothing && SimMetaData.VariableResolution === nothing &&
            !(SimTimeStepping isa DualSPHysicsSymplectic) &&
            (SimDensityDiffusion isa ZeroDensityDiffusion || SimDensityDiffusion isa AbstractFourtakasDiffusion) ||
            throw(ArgumentError("custom floating InteractionMass requires nonperiodic single-resolution standard stepping and zero/Fourtakas diffusion"))
    end
    if SimRigidBodyDynamics !== nothing
        SimRigidBodyDynamics isa RigidBodyDynamics || throw(ArgumentError("SimRigidBodyDynamics must be RigidBodyDynamics or nothing"))
        Dimensions in (2,3) && SimMetaData.Periodicity === nothing && SimMetaData.VariableResolution === nothing ||
            throw(ArgumentError("native multibody dynamics requires nonperiodic, single-resolution 2D or 3D"))
        SimTimeStepping isa DualSPHysicsSymplectic && throw(ArgumentError("native multibody dynamics requires the standard symplectic or single-neighbor integrator"))
        SimRigidBodyDynamics.max_timestep === nothing || SimMetaData.GPUTimestepDiagnosticsEvery == 0 ||
            throw(ArgumentError("SPH acoustic/force timestep diagnostics do not support the native rigid timestep controller"))
    end
    if SimMetaData.GPUTensileInstabilityControl && (SimTimeStepping isa DualSPHysicsSymplectic || SimMetaData.VariableResolution !== nothing)
        throw(ArgumentError("GPUTensileInstabilityControl requires uniform-resolution SymplecticTimeStepping, SingleNeighborTimeStepping, or RK4TimeStepping"))
    end
    if SimTimeStepping isa RK4TimeStepping
        SimMetaData.VariableResolution === nothing ||
            throw(ArgumentError("RK4TimeStepping currently requires uniform resolution"))
    end
    validate_conservative_pressure(SimConservativePressure; rk4 = SimTimeStepping isa RK4TimeStepping,
        open_boundaries = SimOpenBoundaries !== nothing)
    if SimMetaData.VariableResolution !== nothing
        return run_variable_resolution(; SimGeometry,SimMetaData,SimConstants,SimKernel,SimLogger,SimParticles,
            SimViscosity,SimDensityDiffusion,SimTimeStepping,ParticleNormalsPath,SimMeasurements,SimExternalForces,
            SimDamping,SimRotation,SimMotion,ParaviewPressureRange,SimStateSampling,SimLiveViewer)
    end
    SimRotation === nothing || (Dimensions == 2 && BMode === NoMDBC && SimMetaData.Periodicity === nothing) ||
        throw(ArgumentError("SimRotation currently requires a nonperiodic 2D DBC case (NoMDBC)"))
    SimMotion === nothing || (Dimensions in (2,3) &&
        (BMode === NoMDBC || BMode === SimpleMDBC || BMode <: ClonedPressureBoundary)) ||
        throw(ArgumentError("SimMotion requires 2D/3D DBC, SimpleMDBC or a cloned-pressure boundary"))
    SimMotion === nothing || !(BMode === SimpleMDBC) ||
        validate_simple_mdbc_motion(SimMotion, BMode)
    validate_periodic_motion(SimMotion, SimMetaData.Periodicity)
    damping = prepare_damping(SimDamping, Val(Dimensions))
    SimMetaData.GPUTimestepDiagnosticsEvery >= 0 || throw(ArgumentError("GPUTimestepDiagnosticsEvery must be nonnegative"))
    SimulationLoggerConfiguration.start_runtime!(SimLogger, SimMetaData.TotalTime)
    initial_time = SimMetaData.TotalTime

    if SimMetaData.GPURadialInteractions
        if radial_interactions_supported(SimKernel, SimDensityDiffusion, SimViscosity)
            @warn "GPURadialInteractions uses symmetric reciprocal-density weighting for linear diffusion, changing the reference diffusion operator as well as rounding. Validate accuracy and convergence for this case."
        else
            @warn "GPURadialInteractions does not support this kernel/model combination; using reference interactions." kernel = typeof(SimKernel) diffusion = typeof(SimDensityDiffusion) viscosity = typeof(SimViscosity)
        end
    end
    if SimMetaData.GPUScalarSPSViscosity
        if scalar_sps_supported(SimKernel, SimViscosity)
            @warn "GPUScalarSPSViscosity uses experimental reassociated SPS stress arithmetic; validate accuracy and convergence for this case."
        else
            @warn "GPUScalarSPSViscosity requires a supported LaminarSPS configuration; scalar SPS is disabled and the supported viscosity path is retained." kernel = typeof(SimKernel) viscosity = typeof(SimViscosity)
        end
    end
    if SimMetaData.GPUPreloadInteractionTypes
        options = GPUKernels.interaction_options(SimKernel, SimDensityDiffusion, SimViscosity;
            radial = SimMetaData.GPURadialInteractions, preload_types = true)
        if !options.preload_types || SimMetaData.VariableResolution !== nothing
            @warn "GPUPreloadInteractionTypes requires reference LinearDensityDiffusion without variable resolution; using the selected diffusion path without type preloading."
        end
    end

    (; HourGlass) = SimMetaData

    SimMetaData.TimeSteppingMode = SimTimeStepping
    use_origin_shift = origin_shift_enabled(SimMetaData) &&
        (SimStateSampling === nothing || sample_floating)
    if SimTimeStepping isa DualSPHysicsSymplectic
        (BMode === NoMDBC && KMode === NoKernelOutput &&
            SimKernel.kernel isa WendlandC2 && SimViscosity isa Union{ArtificialViscosity,Laminar} &&
            SimDensityDiffusion isa AbstractFourtakasDiffusion && SimExternalForces === nothing &&
            !SimMetaData.GPUUseGraph && !SimMetaData.GPUFixedGrid && !SimMetaData.GPUCacheInteractionFields &&
            !SimMetaData.GPUBoundaryForces && SimMetaData.GPULanesPerParticle == 1 &&
            SimMetaData.GPUTimestepDiagnosticsEvery == 0 &&
            SimMetaData.GPUDoublePosition && all(g -> g.Type != Floating && g.Motion === nothing, SimGeometry)) ||
            throw(ArgumentError("DualSPHysicsSymplectic requires double-position DBC, Wendland C2, artificial or laminar viscosity, Fourtakas inner diffusion, a dynamic grid, direct steps and no external forces/floating bodies"))
    end
    if SimMetaData.GPUPeriodicCellCoordinates && !periodic_images_enabled(SimMetaData,SimKernel)
        (BMode === NoMDBC && SimMetaData.Periodicity !== nothing && position_float_type(SimMetaData) !== FloatType) ||
            throw(ArgumentError("GPUPeriodicCellCoordinates requires periodic DBC with mixed position precision"))
    end
    StoreLogOutput = LMode === StoreLog
    PositionType   = position_float_type(SimMetaData)
    HostPositionType = host_position_float_type(SimMetaData)
    paraview_pressure_range = ParaviewPressureRange === nothing ?
        OpenExternalPrograms.hydrostatic_pressure_range(SimParticles, SimConstants) :
        ParaviewPressureRange

    # Only the fields that end up in the output files are copied back from the
    # GPU at every output, plus any fields needed by the optional measurements.
    # Pressure is computed on the host from Density with EquationOfStateGamma7
    # when writing output frames or sampling pressure probes.
    output_vars = resolve_output_variables!(SimMetaData)
    function device_fields_for(vars)
        fields = Symbol[]
        for var in vars
            sym = Symbol(var)
            if sym === :Pressure
                if SimTimeStepping isa ISPHTimeStepping
                    push!(fields, :Pressure)
                else
                    push!(fields, :Density)
                end
            else
                push!(fields, sym)
            end
        end
        return unique!(fields)
    end
    measurement_raw = SimMeasurements === nothing || !has_measurements(SimMeasurements) ?
        Symbol[] : required_particle_fields(SimMeasurements)
    download_fields = Tuple(device_fields_for(vcat(Symbol.(output_vars), measurement_raw)))

    if BMode !== NoMDBC && BMode !== SalihBC
        if restart_floating !== nothing
            all(name -> hasproperty(checkpoint.particles, name), (:GhostPoints, :GhostNormals)) ||
                throw(ArgumentError("Floating-body restart with $BMode requires saved ghost points and normals."))
        elseif ParticleNormalsPath === nothing
            all(geom -> !is_pressure_boundary(geom.Type) ||
                (hasproperty(geom.Particles, :GhostPoints) &&
                 hasproperty(geom.Particles, :GhostNormals)), SimGeometry) ||
                throw(ArgumentError("$(BMode) requires ParticleNormalsPath or geometry ghost fields."))
        else
            # Directions use working precision; ghost positions use host position precision
            # so offset world coordinates are preserved before subtracting the origin on upload.
            points, ghosts, normals = LoadBoundaryNormals(
                Val(Dimensions), HostPositionType, ParticleNormalsPath)
            if all(geom -> isempty(geom.CSVFile), SimGeometry)
                # Generated particles can have a different order from the CSV normals.
                tolerance = Float64(SimConstants.dx) * 1e-3
                key(x) = ntuple(d -> round(Int, x[d] / tolerance), Dimensions)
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
    end

    if BMode <: ClonedPressureBoundary
        if any(==(Floating), SimParticles.Type)
            BMode in (UpdatedMDBC, UpdatedMDBCWithImpedance, UpdatedMDBCNoPenetration, FreeSlipMDBC, FreeSlipMDBCNoPenetration, SalihBC) ||
                throw(ArgumentError("Floating cloned-pressure boundaries require an UpdatedMDBC, FreeSlipMDBC, or SalihBC mode"))
            if BMode !== SalihBC
                SimRigidBodyDynamics === nothing && SimMetaData.Periodicity === nothing ||
                    throw(ArgumentError("Floating cloned-pressure boundaries currently require nonperiodic ordinary rigid bodies"))
                supports_constraints(c) = c === nothing || !c.active ||
                    (Dimensions == 2 && !c.hinge && c.translation_free == SVector(false, true) &&
                     !c.rotation_free[1] && iszero(c.velocity) && iszero(c.omega))
                all(g -> g.Type != Floating || g.Floating === nothing ||
                    supports_constraints(g.Floating.Constraints), SimGeometry) ||
                    throw(ArgumentError("Floating cloned-pressure boundaries support free bodies or planar heave-only locks"))
            end
        end
        if BMode !== SalihBC
            for i in eachindex(SimParticles.Type)
                is_pressure_boundary(SimParticles.Type[i]) || continue
                normal = SimParticles.GhostNormals[i]
                ghost = SimParticles.GhostPoints[i]
                all(isfinite, normal) && norm(normal) > zero(FloatType) && all(isfinite, ghost) && !iszero(ghost) ||
                    error("$(BMode) requires a finite nonzero normal and ghost point for every wall particle (particle $i).")
            end
        end
    end

    NumberOfPoints = length(SimParticles)::Int

    if SimMetaData.Periodicity !== nothing
        p = SimMetaData.Periodicity
        periodic_min_span(p) > 2SimKernel.H || throw(ArgumentError("Periodic interval must exceed twice the kernel support radius"))
        if p isa PeriodicBox && !periodic_images_enabled(SimMetaData, SimKernel) && !(SimTimeStepping isa ISPHTimeStepping)
            torus_search_enabled(SimMetaData, SimKernel) && all(==(Fluid), SimParticles.Type) && SimDensityObserver === nothing &&
                SimDivergenceCleaning === nothing ||
                throw(ArgumentError("PeriodicBox requires GPUPeriodicImages = true and NoMDBC. GPUPeriodicImages = false is " *
                    "available for all-fluid SymplecticTimeStepping cases with GPUDoublePosition = false and " *
                    "GPUBoundaryForces = false, without particle shifting, kernel output or divergence cleaning"))
        end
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
            2(radius + SimKernel.H) < periodic_min_span(p) ||
                throw(ArgumentError("Floating body diameter plus twice the support radius must be smaller than the periodic interval"))
        end
    end

    # Device side data
    @timeit HourGlass "00a Upload To GPU" begin
        gpu_origin = use_origin_shift ? compute_position_origin(SimParticles.Position) : zero(SVector{Dimensions, Float64})
        symmetric_pre = SimMetaData.GPUSymmetricInteractions && !SimMetaData.GPUTensileInstabilityControl && SimMetaData.GPURadialInteractions &&
            radial_interactions_supported(SimKernel, SimDensityDiffusion, SimViscosity) &&
            symmetric_interactions_supported(SimKernel, SimDensityDiffusion, SimViscosity) &&
            FloatType === Float32 && PositionType === Float32 && Dimensions in (2, 3) &&
            SMode === NoShifting && KMode === NoKernelOutput && (BMode === NoMDBC || BMode === SimpleMDBC) &&
            SimMetaData.Periodicity === nothing && SimMetaData.VariableResolution === nothing &&
            !(SimTimeStepping isa DualSPHysicsSymplectic) &&
            !(SimTimeStepping isa ISPHTimeStepping) &&
            !SimMetaData.GPUSparseGrid &&
            SimExternalForces === nothing && SimRotation === nothing && SimMotion === nothing &&
            SimOpenBoundaries === nothing && SimDivergenceCleaning === nothing &&
            SimConservativePressure === nothing &&
            SimDensityObserver === nothing && SimRigidBodyDynamics === nothing &&
            !any(g -> g.Type == Floating, SimGeometry)
        partitioned = SimMetaData.GPUPartitionedCellList && SimMetaData.VariableResolution === nothing &&
            !(SimTimeStepping isa DualSPHysicsSymplectic) &&
            !(Dimensions == 2 && symmetric_pre) &&
            !(Dimensions == 2 && BMode === NoMDBC && SimMetaData.GPUBoundaryForces && !(SimTimeStepping isa ISPHTimeStepping)) &&
            SimDensityObserver === nothing &&
            (SimRigidBodyDynamics === nothing || any(==(Fluid), SimParticles.Type))
        n_fluid_initial = partitioned ? count(==(Fluid), SimParticles.Type) : NumberOfPoints
        partitioned_salih = BMode === SalihBC && partitioned && !SimMetaData.GPUFixedGrid &&
            SimOpenBoundaries === nothing && SimMetaData.GPUCompactBuffers
        gpu    = upload_particles(SimParticles, SimMetaData; origin = gpu_origin, partitioned_salih, rho0 = SimConstants.ρ₀)
        red    = SimTimeStepping isa ISPHTimeStepping ? nothing : ReductionWorkspace{SVector{3, FloatType}}(NumberOfPoints)
        divergence_cleaning = CleaningWorkspace(SimDivergenceCleaning,NumberOfPoints,FloatType)
        diagnostics = if SimMetaData.GPUTimestepDiagnosticsEvery == 0
            nothing
        elseif SimTimeStepping isa ISPHTimeStepping
            GPUPPE.ISPHTimestepDiagnostics{FloatType, eltype(gpu.ID)}(NumberOfPoints)
        else
            GPUKernels.TimestepDiagnostics{FloatType, eltype(gpu.ID)}(NumberOfPoints)
        end
        device_periodicity = if SimMetaData.Periodicity === nothing || iszero(gpu.origin)
            SimMetaData.Periodicity
        else
            shift_periodic_origin(SimMetaData.Periodicity, gpu.origin)
        end
        sparse = SimMetaData.GPUSparseGrid && Dimensions == 3 && SimMetaData.VariableResolution === nothing &&
            !(SimTimeStepping isa DualSPHysicsSymplectic) && !(SimTimeStepping isa ISPHTimeStepping) && SimMetaData.Periodicity === nothing &&
            SimRigidBodyDynamics === nothing && SimOpenBoundaries === nothing && SimDensityObserver === nothing
        can_alias_reorder_acc = SimMetaData.GPUCompactBuffers &&
            !(SimTimeStepping isa ISPHTimeStepping) &&
            SimConservativePressure === nothing &&
            !has_floating_geom && SimRigidBodyDynamics === nothing &&
            SimOpenBoundaries === nothing &&
            (SimMetaData.OutputVariables === nothing || !(:Acceleration in SimMetaData.OutputVariables))
        cl     = CellListWorkspace{Dimensions, PositionType}(NumberOfPoints;
                     reach = SimMetaData.GPUCellSubdivision, x_reach = SimMetaData.GPUXCellSubdivision,
                     max_cells = SimMetaData.GPUMaxCells,
                     fixed_grid = SimMetaData.GPUFixedGrid, expansion = SimMetaData.GPUGridExpansion,
                     periodicity = device_periodicity,
                     deterministic = SimMetaData.GPUDeterministicSort,
                     partitioned, sparse,
                     multi_cells = cell_id_multi_cells_alias(gpu.CellID),
                     reorder_scratch = can_alias_reorder_acc ? acceleration_reorder_scratch_alias(gpu) : nothing)
        if partitioned
            cl.n_fluid = n_fluid_initial
        end
        external_forces = prepare_external_forces(SimExternalForces, SimParticles, Val(Dimensions), FloatType; origin = gpu.origin)
        device_damping = shift_damping(damping, gpu.origin)
        motion = MotionArrays(SimGeometry, SimParticles)
        rotation = combine_motions(SimRotation, SimMotion, SimGeometry, SimParticles; origin = gpu.origin)
        if rotation !== nothing && !(SimTimeStepping isa DualSPHysicsSymplectic)
            launch_rotation!(rotation, gpu.Position, gpu.Velocity, gpu.Type, gpu.GroupMarker, gpu.ID,
                HostStep(zero(FloatType), SimMetaData.TotalTime))
            _download_unshifted!(SimParticles.Position, gpu.Position, gpu.origin)
            copyto!(SimParticles.Velocity, gpu.Velocity)
        end
        floating = (has_floating_geom || SimRigidBodyDynamics !== nothing) ?
            FloatingArrays(SimGeometry, SimParticles, SimConstants; position_type = PositionType,
                           time = SimMetaData.TotalTime, origin = gpu.origin, restarting = restart_floating !== nothing) : nothing
        open_boundary = prepare_open_boundary(SimOpenBoundaries,SimParticles,SimConstants,SimKernel,SimMetaData; origin = gpu.origin)
        if SimRigidBodyDynamics !== nothing
            floating = attach_rigid_dynamics(floating, SimRigidBodyDynamics, SimParticles, SimKernel; gravity = SimConstants.g)
            initialize_rigid_velocities!(floating, SimMetaData.TotalTime)
        end
        has_floating = floating !== nothing && floating.active
        if restart_floating !== nothing
            restore_floating_state!(floating, restart_floating)
        elseif floating !== nothing && (floating.constrained || floating.initial_velocity)
            initialize_floating_velocities!(floating, gpu)
            copyto!(SimParticles.Velocity, gpu.Velocity)
        end
        symmetric_interactions = symmetric_interactions_enabled(SimMetaData, SimKernel, SimDensityDiffusion, SimViscosity;
            floating, external_forces, rotation, open_boundary, divergence_cleaning, conservative_pressure = SimConservativePressure, density_observer = SimDensityObserver)
        fc_lanes = SimMetaData.GPULanesPerParticle <= 0 ? choose_lanes(NumberOfPoints, Val(Dimensions); conservative_pressure = SimConservativePressure !== nothing) : SimMetaData.GPULanesPerParticle
        fuse_predictor = predictor_fusion_enabled(SimMetaData;
            motion, floating, external_forces, rotation, open_boundary, divergence_cleaning, conservative_pressure = SimConservativePressure,
            viscosity = SimViscosity,
            symmetric_interactions, lanes = fc_lanes, kernel = SimKernel)
        fuse_corrector = corrector_fusion_enabled(SimMetaData;
            motion, floating, external_forces, rotation, open_boundary, damping = device_damping,
            divergence_cleaning, conservative_pressure = SimConservativePressure, viscosity = SimViscosity, density_observer = SimDensityObserver, diagnostics,
            symmetric_interactions, lanes = fc_lanes, kernel = SimKernel)
        pack_vel_rho = gpu.VelRho isa CuVector{VelRho{Dimensions, FloatType}}
        pack_vel_rho_p = has_canonical_vel_rho_p(gpu)
        pack_position = has_canonical_pos4(gpu)
        fc_blocks = if fuse_corrector
            cld(NumberOfPoints * fc_lanes, choose_interaction_threads(NumberOfPoints, SimMetaData.GPUInteractionThreads; conservative_pressure = SimConservativePressure !== nothing)) + (cl.partitioned ? 1 : 0)
        else
            0
        end
        sup = GPUSupportArrays{Dimensions, FloatType}(gpu, SimMetaData; kernel=SimKernel, fuse_predictor,
            fuse_corrector, fused_corrector_blocks = fc_blocks,
            symmetric_interactions, pack_vel_rho, pack_vel_rho_p, pack_position, partitioned_images = cl.partitioned,
            antuono_diffusion = SimDensityDiffusion isa AntuonoDensityDiffusion,
            periodic_pmass = _cp_uses_var_mass(SimConservativePressure),
            partitioned_salih,
            omit_salih_velocity = SimMetaData.GPUCompactBuffers && BMode === SalihBC,
            fluid_wall_normals = SimViscosity isa Union{Laminar, LaminarSPS} && (!(SimTimeStepping isa ISPHTimeStepping) || BMode <: ClonedPressureBoundary),
            n_fluid = n_fluid_initial)
        conservative_pressure = if SimConservativePressure === nothing
            nothing
        else
            nu0_cp = hasproperty(SimViscosity, :ν₀) ? Float64(SimViscosity.ν₀) : 0.0
            cp_has_visc = SimConservativePressure.conservative_viscosity > zero(SimConservativePressure.conservative_viscosity) && nu0_cp > 0.0
            cp_fluid_only = partitioned && open_boundary === nothing && sup.PeriodicImages === nothing
            n_cp = cp_fluid_only ? n_fluid_initial : NumberOfPoints
            cp_fused_setup = open_boundary === nothing &&
                !SimConservativePressure.apply_to_density &&
                !SimConservativePressure.coarse_grid &&
                !SimConservativePressure.mixed_precision &&
                !cp_has_visc &&
                !(SimTimeStepping isa DualSPHysicsSymplectic)
            cp_can_fuse_apply = cp_fluid_only &&
                !SimConservativePressure.apply_to_density &&
                !cp_has_visc &&
                sup.FreeSurfaceMasks === nothing &&
                !(SimTimeStepping isa DualSPHysicsSymplectic)
            cp_r_scratch = (SimMetaData.GPUCompactBuffers && cp_can_fuse_apply && isempty(gpu.scratch.Acceleration)) ?
                (gpu.AccRate !== nothing ? gpu.AccRate : gpu.Acceleration) : nothing
            cp_reorder_scratch = (SimMetaData.GPUCompactBuffers && open_boundary === nothing && !(SimTimeStepping isa DualSPHysicsSymplectic)) ?
                cl.ReorderScratch : nothing
            cp_p_scratch = (SimMetaData.GPUCompactBuffers && cp_fluid_only && open_boundary === nothing &&
                !isempty(gpu.scratch.Position) && !(gpu.scratch.Position isa PosDelta16View) && !(SimTimeStepping isa DualSPHysicsSymplectic)) ?
                (has_canonical_pos4(gpu) ? gpu.scratch.Pos4 : gpu.scratch.Position) : nothing
            cp_dmat_scale = Float32(SimConstants.m₀ * (SimConstants.m₀ / SimConstants.ρ₀) / SimKernel.h)
            cp_sub = max(1, Int(SimMetaData.GPUCellSubdivision))
            cp_xsub = max(cp_sub, Int(SimMetaData.GPUXCellSubdivision))
            cp_rm_rows = (cp_fused_setup && cl.periodicity === nothing &&
                SimConservativePressure.iterations >= 2 &&
                (Dimensions == 2 || cp_xsub >= 2)) ? (Dimensions == 2 ? (2 * cp_sub + 1) : (2 * cp_sub + 1)^2) : 0
            ConservativePressureState(SimConservativePressure, Val(Dimensions), FloatType, n_cp;
                n_tau = NumberOfPoints, n_total = NumberOfPoints,
                prefer_fused = cp_fused_setup,
                r_scratch = cp_r_scratch, reorder_scratch = cp_reorder_scratch, p_scratch = cp_p_scratch,
                quantized = SimMetaData.GPUQuantizedStorage && FloatType === Float32,
                dmat_scale = cp_dmat_scale,
                row_mask_rows = cp_rm_rows,
                canonical_pos4 = has_canonical_pos4(gpu))
        end
        if conservative_pressure !== nothing && !isempty(conservative_pressure.ws.pmass)
            fill!(conservative_pressure.ws.pmass, FloatType(SimConstants.m₀))
            fill!(conservative_pressure.ws.pmass_half, FloatType(SimConstants.m₀))
            conservative_pressure.ws.pmass_ready = true
        end
        launch_refresh_vel_rho_p!(gpu.VelRho, SimConstants)
        if sup.dual_state !== nothing && sup.dual_state.images !== nothing &&
            all(isfinite,SimTimeStepping.domain_min) && all(isfinite,SimTimeStepping.domain_max)
            initialize_periodic_images!(sup.dual_state.images,SimMetaData.Periodicity,SimTimeStepping,SimKernel)
        end
        # Device resident loop state. The displacement bound starts above `h`
        # so that the cell list is built before the first step.
        state = StepState{FloatType}(; time = SimMetaData.TotalTime, iteration = SimMetaData.Iteration,
            dx = one(FloatType) + SimKernel.h)
        state.configuration = effective_configuration(SimMetaData, SimKernel, SimDensityDiffusion, SimViscosity;
            particle_count = NumberOfPoints, conservative_pressure = SimConservativePressure !== nothing)
        state.configuration = rigid_configuration(state.configuration, floating)
        state.configuration = cleaning_configuration(state.configuration,divergence_cleaning)
        effective_vel_rho = (gpu.VelRho isa CuVector{VelRho{Dimensions, FloatType}}) &&
            (sup.PeriodicImages === nothing || sup.PeriodicImages.sorted.VelRho !== nothing)
        effective_vel_rho_p = has_canonical_vel_rho_p(gpu)
        effective_pos4 = has_canonical_pos4(gpu) &&
            (sup.PeriodicImages === nothing || sup.PeriodicImages.sorted.Pos4 !== nothing)
        effective_sph_clip = state.configuration.effective.spherical_row_clip &&
            (cl.periodicity === nothing || sup.PeriodicImages !== nothing) &&
            SimDensityObserver === nothing
        effective_net_disp_rebuild = state.configuration.effective.net_displacement_rebuild &&
            SimDensityObserver === nothing
        state.configuration = merge(state.configuration,
            (; effective = merge(state.configuration.effective,
                (; origin_shift = use_origin_shift,
                   pair_coordinates = resolve_pair_coordinates(state.configuration.effective.pair_coordinates, use_origin_shift),
                   interaction_kernel = symmetric_interactions ? :symmetric_interaction_kernel! : state.configuration.effective.interaction_kernel,
                   symmetric_interactions,
                   fuse_predictor, fuse_corrector, partitioned_cell_list = cl.partitioned,
                   pack_vel_rho = effective_vel_rho, pack_vel_rho_p = effective_vel_rho_p, pack_position = effective_pos4, spherical_row_clip = effective_sph_clip,
                   net_displacement_rebuild = effective_net_disp_rebuild,
                   sparse_grid = is_sparse(cl),
                   rebuild_skin = (effective_sph_clip || effective_net_disp_rebuild) ? state.configuration.effective.rebuild_skin : 0.0))))
        stationary_walls = !motion.active && rotation === nothing && !has_floating &&
            all(i -> SimParticles.Type[i] == Fluid || (SimParticles.Type[i] == Fixed && iszero(SimParticles.Velocity[i])),
                eachindex(SimParticles.Type))
        # Split hybrid GhostQueryCache: compact boundary slots keep permanent
        # slot numbers across rebuilds, so Fixed ghosts use the lean 68-reg cached
        # kernel while Moving/Floating ghosts run in a tiny separate dynamic pass.
        ghost_cache = if BMode !== NoMDBC && BMode !== SalihBC &&
                SimMetaData.Periodicity === nothing &&
                open_boundary === nothing && !isempty(gpu.GhostIndex) &&
                !(SimTimeStepping isa DualSPHysicsSymplectic) &&
                (2 * SimMetaData.GPUCellSubdivision + 1)^(Dimensions - 1) <= 31
            if stationary_walls
                GPUKernels.GhostQueryCache{Dimensions, FloatType}(length(gpu.GhostIndex); pos_cells = uses_pos_cells(sup))
            elseif gpu.BoundarySlot !== nothing
                ghost_owners_host = Int32.(Array(gpu.GhostIndex))
                pt_host = SimParticles.Type
                n_fixed_g = 0
                dyn_owners = Int32[]
                for (slot_g, pid) in enumerate(ghost_owners_host)
                    if pt_host[pid] == Fixed
                        n_fixed_g += 1
                    else
                        push!(dyn_owners, Int32(slot_g))
                    end
                end
                n_fixed_g > 0 ? GPUKernels.GhostQueryCache{Dimensions, FloatType}(length(gpu.GhostIndex);
                    pos_cells = uses_pos_cells(sup), dynamic_owners = isempty(dyn_owners) ? nothing : dyn_owners) : nothing
            else
                nothing
            end
        else
            nothing
        end
        n_wall_init = count(t -> t != Fluid, SimParticles.Type)
        active_walls = if get(ENV, "SPH_ACTIVE_WALL_CULLING", "1") != "0" &&
                cl.partitioned && SimMetaData.Periodicity === nothing && !is_sparse(cl) &&
                open_boundary === nothing && !(SimTimeStepping isa DualSPHysicsSymplectic) &&
                n_wall_init >= 512 && n_wall_init < NumberOfPoints
            GPUKernels.ActiveWallWorkspace(n_wall_init, length(gpu.GhostIndex))
        else
            nothing
        end
        CUDA.synchronize()
    end

    pair_signal = simulation_pair_signal(sup.PairSignal, NumberOfPoints, state.configuration.effective, red === nothing ? 0 : red.nblocks;
        dynamic_partition = open_boundary !== nothing)
    occ_ws = SimMetaData.ExportGridCells ? OccupiedCellsWorkspace(NumberOfPoints) : nothing
    gpu_buffers = (; particles = gpu, support = sup, cells = cl,
        auxiliary = (motion, rotation, external_forces, floating, open_boundary, divergence_cleaning, conservative_pressure, red === nothing ? nothing : red.partial, state.raw_dev, state.blocks_done, diagnostics, pair_signal, ghost_cache, active_walls, occ_ws))

    initial_floating = has_floating ? floating_state(floating) : nothing
    floating_markers = [geom.GroupMarker for geom in SimGeometry if geom.Type == Floating]
    sim_metadata_json = build_simulation_metadata_json(
        SimGeometry, SimMetaData, SimConstants, SimKernel, SimParticles,
        SimViscosity, SimDensityDiffusion, SimTimeStepping;
        configuration = state.configuration,
        gpu_buffers = gpu_buffers,
        damping = damping,
        paraview_pressure_range = paraview_pressure_range,
        initial_floating = initial_floating,
        floating_markers = floating_markers,
        output_vars = Vector{String}(SimMetaData.OutputVariables),
    )
    output = SetupVTKOutput(
        SimMetaData, SimParticles, SimKernel, Dimensions;
        measurements = SimMeasurements, fluid_type = Fluid,
        constants = SimConstants,
        damping,
        floating_state = initial_floating, floating_markers,
        on_measurement_sample = SimLiveViewer === nothing ? nothing :
            (t, mw) -> publish_measurement_sample!(SimLiveViewer, t, mw),
        simulation_metadata = sim_metadata_json,
    )

    # Motion of the floating bodies at every output time, one row per body.
    floating_log = nothing
    if has_floating
        floating_log = open(joinpath(SimMetaData.SaveLocation, SimMetaData.SimulationName * "_Floating.csv"), "w")
        if Dimensions == 2
            header = "Time,Body,GroupMarker,Center:0,Center:1,Velocity:0,Velocity:1,Angle,Omega,Force:0,Force:1,Torque"
            if SimRigidBodyDynamics !== nothing
                header *= ",ConstraintForce:0,ConstraintForce:1,ConstraintTorque,GravityForce:0,GravityForce:1,TotalForce:0,TotalForce:1"
            end
            println(floating_log,header)
        else
            header = "Time,Body,GroupMarker,Center:0,Center:1,Center:2," *
                                "Velocity:0,Velocity:1,Velocity:2,Orientation:0,Orientation:1," *
                                "Orientation:2,Orientation:3,Omega:0,Omega:1,Omega:2,Force:0,Force:1,Force:2,Torque:0,Torque:1,Torque:2"
            if SimRigidBodyDynamics !== nothing
                header *= ",ConstraintForce:0,ConstraintForce:1,ConstraintForce:2,ConstraintTorque:0,ConstraintTorque:1,ConstraintTorque:2," *
                    "GravityForce:0,GravityForce:1,GravityForce:2,TotalForce:0,TotalForce:1,TotalForce:2"
            end
            println(floating_log, header)
        end
    end
    os = _RunOutputState()
    os.Dimensions = Dimensions
    os.SimMetaData = SimMetaData
    os.SimConstants = SimConstants
    os.SimParticles = SimParticles
    os.SimKernel = SimKernel
    os.SimLogger = SimLogger
    os.HourGlass = HourGlass
    os.StoreLogOutput = StoreLogOutput
    os.NumberOfPoints = NumberOfPoints
    os.initial_steps = 0
    os.damping = damping
    os.paraview_pressure_range = paraview_pressure_range
    os.gpu = gpu
    os.cl = cl
    os.state = state
    os.floating = floating
    os.floating_markers = floating_markers
    os.floating_log = floating_log
    os.has_floating = has_floating
    os.sample_floating = sample_floating
    os.output = output
    os.gpu_buffers = gpu_buffers
    os.output_memory = nothing
    os.staging = nothing
    os.free = nothing
    os.jobs = nothing
    os.host_frames = nothing
    os.ready = nothing
    os.writer = nothing
    os.collector = nothing
    os.pipeline = nothing
    os.measurement_fields = nothing
    os.direct_writer_slabs = false
    os.reuse_output_order = false
    os.occ_ws = occ_ws
    os.export_scale = nothing
    os.current_grid_due = false
    os.write_time = 0.0
    os.output_frames = 1
    os.grid_cells_scratch = CartesianIndex{Dimensions}[]
    os.grid_cells_seen = Set{CartesianIndex{Dimensions}}()
    os.output_workers_stopped = false
    os.output_streams_closed = false
    os.output_finalized = false
    os.live_viewer = SimLiveViewer
    isph_state = if SimTimeStepping isa ISPHTimeStepping
        allocate_isph_state(gpu, SimViscosity;
            initial_pressure = hasproperty(SimParticles, :Pressure) ? SimParticles.Pressure : nothing,
            shifting = SimTimeStepping.shifting_strength > 0.0 && SimTimeStepping.max_shift_fraction > 0.0,
            reorder_scratch = cl.ReorderScratch,
            compact = SimMetaData.GPUCompactBuffers)
    else
        nothing
    end
    os.isph_state = isph_state
    has_floating && _run_log_floating!(os, SimMetaData.TotalTime, initial_floating)

    # When LiveViewer is active, ensure Velocity, Density, Type, and GroupMarker
    # (plus Pressure for ISPH) are included in device-to-host staging downloads
    # without altering the OutputVariables written to VTKHDF. Zero-viewer runs
    # keep download_fields untouched.
    if SimLiveViewer !== nothing
        want_live = any(==(Moving), SimParticles.Type) ?
            (:Velocity, :Density, :Type, :GroupMarker, :Acceleration) :
            (:Velocity, :Density, :Type, :GroupMarker)
        live_extras = Symbol[f for f in want_live
                             if hasproperty(gpu, f) && !isempty(getproperty(gpu, f))]
        if isph_state !== nothing
            push!(live_extras, :Pressure)
            push!(live_extras, :FreeSurface)
        end
        download_fields = Tuple(unique(vcat(collect(download_fields), live_extras)))
    end

    # Two pinned download buffers feed a collector, which copies completed
    # frames into a reusable, memory-budgeted host queue. The disk writer owns
    # SimParticles and consumes queued frames in order. Staging buffers return
    # before any HDF5 work; backpressure occurs only when the host queue fills.
    staging = OutputDownload{Dimensions}[OutputDownload(gpu, download_fields; cells = false,
                                         gpu_grid = SimMetaData.ExportGridCells, floating,
                                         extra_pressure = isph_state === nothing ? nothing : isph_state.pressure,
                                         extra_free_surface = isph_state === nothing ? nothing : isph_state.ppe.free_surface)
                                         for _ in 1:(SimMetaData.GPUAsyncOutput ? OUTPUT_STAGING_FRAMES : 1)]
    prototype = first(staging)
    measurement_fields = isempty(measurement_raw) ?
        nothing : Tuple(unique(vcat(:Position, device_fields_for(measurement_raw))))
    direct_writer_slabs = SimMetaData.GPUAsyncOutput && output.frame_writer !== nothing
    has_ghost_measurements = measurement_fields !== nothing &&
        any(f -> f in (:GhostPoints, :GhostNormals), measurement_fields)
    pooled_fields = if direct_writer_slabs
        needed = Symbol[]
        measurement_fields === nothing || append!(needed, measurement_fields)
        unique!(needed)
    else
        copy(prototype.fields)
    end
    _buffer_bytes(buf) = buf isa Vector ? sizeof(buf) : 0
    pinned_frame_bytes = sum(_buffer_bytes, prototype.buffers; init = 0) +
        (prototype.vel_rho === nothing ? 0 : sizeof(prototype.vel_rho)) + sizeof(prototype.cid) +
        sizeof(prototype.grid_linear) + sizeof(prototype.grid_header) +
        (prototype.ghost_index === nothing ? 0 : sizeof(prototype.ghost_index)) +
        (prototype.floating === nothing ? 0 : sum(sizeof, prototype.floating))
    need_pooled_vr = prototype.vel_rho !== nothing && any(f -> f in (:Velocity, :Density), pooled_fields)
    pooled_frame_bytes = sum(_buffer_bytes(buf) for (f, buf) in zip(prototype.fields, prototype.buffers) if f in pooled_fields; init = 0) +
        (need_pooled_vr ? sizeof(prototype.vel_rho) : 0) + sizeof(prototype.cid) +
        sizeof(prototype.grid_linear) + sizeof(prototype.grid_header) +
        ((!direct_writer_slabs || has_ghost_measurements) && prototype.ghost_index !== nothing ? sizeof(prototype.ghost_index) : 0) +
        (prototype.floating === nothing ? 0 : sum(sizeof, prototype.floating))
    queue_frames = if !SimMetaData.GPUAsyncOutput
        0
    elseif direct_writer_slabs
        1
    else
        max(1, div(SimMetaData.GPUOutputQueueBytes, max(pooled_frame_bytes, 1)))
    end
    output_memory = (;
        pinned_bytes = length(staging) * pinned_frame_bytes,
        queue_bytes = queue_frames * pooled_frame_bytes,
        queue_frames = queue_frames,
        writer_bytes = output.writer_buffer_bytes,
    )

    os.output_memory = output_memory
    os.staging = staging
    os.measurement_fields = measurement_fields
    os.direct_writer_slabs = direct_writer_slabs

    if StoreLogOutput
        log_effective_configuration(SimLogger, state.configuration; phase = "startup, resolved before launches")
        InitializeLogger(SimLogger, SimConstants, SimMetaData, SimKernel, SimViscosity,
            SimDensityDiffusion, SimGeometry, SimParticles; gpu_buffers, output_memory)
        LogStep(SimLogger, SimMetaData, HourGlass)
        SimMetaData.StepsTakenForLastOutput = SimMetaData.Iteration
    end

    initial_steps = SimMetaData.Iteration
    os.initial_steps = initial_steps

    if SimLiveViewer !== nothing
        begin_simulation!(SimLiveViewer, SimGeometry, SimMetaData, SimConstants, SimKernel,
            SimParticles, SimViscosity, SimDensityDiffusion, SimTimeStepping;
            configuration = state.configuration, gpu_buffers, output_memory,
            damping, paraview_pressure_range, initial_floating, floating_markers,
            output_vars = output.variable_names,
            measurement_writer = output.measurement_writer)
    end

    # Save initial state, use 1 else this cannot be used to index fid vector
    output_offset = _initial_output_offset(SimMetaData.OutputTimes, Float64(initial_time))
    SimMetaData.OutputIterationCounter = 1 + output_offset
    frame_counter = 1
    output.save_particles(frame_counter; body_state = initial_floating)
    output.save_grid(frame_counter, CartesianIndex{Dimensions}[], SimParticles)

    free    = Channel{OutputDownload{Dimensions}}(length(staging))
    jobs    = Channel{OutputFrameJob{Dimensions}}(length(staging))
    foreach(dl -> put!(free, dl), staging)
    # These modes can change particle types or expose device arrays between rebuilds.
    reuse_output_order = !cl.fixed_grid && open_boundary === nothing &&
        !(SimTimeStepping isa DualSPHysicsSymplectic) && SimStateSampling === nothing && SimDensityObserver === nothing
    export_scale = typeof(SimKernel.H⁻¹)(SimMetaData.GPUCellSubdivision) * SimKernel.H⁻¹
    grid_schedule = GridExportSchedule(SimMetaData.GridOutputTimes, Float64(initial_time), Float64(SimMetaData.SimulationTime))
    os.free = free
    os.jobs = jobs
    os.reuse_output_order = reuse_output_order
    os.export_scale = export_scale
    os.current_grid_due = false
    pipeline = if SimMetaData.GPUAsyncOutput && !SimMetaData.GPUSyncTimers && !SimMetaData.GPUClipTimeStepToOutput &&
            SimStateSampling === nothing && SimOutputClipTimes === nothing && diagnostics === nothing &&
            SimDensityObserver === nothing && !(SimTimeStepping isa DualSPHysicsSymplectic) &&
            !(SimTimeStepping isa ISPHTimeStepping) &&
            open_boundary === nothing && !has_floating && cl.periodicity === nothing &&
            sup.PeriodicImages === nothing
        OutputPipeline(state, _OutputAcquireFn(os), _OutputEnqueueFn(os), _OutputReleaseFn(os))
    else
        nothing
    end
    os.pipeline = pipeline
    if SimMetaData.GPUAsyncOutput
        host_frames = OutputFramePool(prototype, queue_frames;
            fields = direct_writer_slabs ? pooled_fields : nothing)
        ready = Channel{OutputFrameJob{Dimensions}}(queue_frames)
        os.host_frames = host_frames
        os.ready = ready
        writer = spawn_writer(_OutputWriterFn(os))
        os.writer = writer
        bind(host_frames.free, writer)
        bind(ready, writer)
        collector = spawn_collector(_OutputCollectorFn(os))
        os.collector = collector
        bind(free, collector)
        bind(jobs, collector)
    end

    exit_finalizer = Ref{Union{Nothing, Function}}(nothing)
    exit_fn = _ExitFinalizerFn(os, exit_finalizer)
    exit_finalizer[] = () -> exit_fn()
    atexit() do
        finalizer = exit_finalizer[]
        finalizer === nothing || finalizer()
    end
    Base.exit_on_sigint(false)

    run_status = "finished"
    wall_dispatch = cl.partitioned && !SimMetaData.GPUSyncTimers ?
        (; stream = CuStream(; flags = CUDA.STREAM_NON_BLOCKING),
           fork = CuEvent(CUDA.EVENT_DISABLE_TIMING),
           join = CuEvent(CUDA.EVENT_DISABLE_TIMING)) : nothing
    active_l2_policy, saved_l2_limit = activate_l2_set_aside!(SimL2Policy)

    final_floating = nothing
    rk4_state = if SimTimeStepping isa RK4TimeStepping
        allocate_rk4_state(gpu, sup, divergence_cleaning, floating; fuse_stages = fuse_predictor)
    else
        nothing
    end
    state.reuse_loop_context = SimStateSampling === nothing && SimDensityObserver === nothing &&
        cl.periodicity === nothing && sup.PeriodicImages === nothing &&
        !(SimTimeStepping isa DualSPHysicsSymplectic) && !(SimTimeStepping isa ISPHTimeStepping)
    state.cached_loop_state = nothing
    try
        diagnostic_path = joinpath(SimMetaData.SaveLocation, SimMetaData.SimulationName * "_Timestep.csv")
        if diagnostics !== nothing
            open(diagnostic_path, "w") do io
                if diagnostics isa GPUPPE.ISPHTimestepDiagnostics
                    GPUPPE.write_isph_timestep_diagnostic_header!(io)
                else
                    println(io, "OutputTime,Iteration,Time,TimeStep,Criterion,ParticleID,ForceTimeStep,AcousticViscousTimeStep")
                end
            end
        end
        sample_times = SimStateSampling === nothing ? () : SimStateSampling.times
        sample_index = 1
        if SimStateSampling !== nothing && !sample_floating
            SimStateSampling.sample(SimMetaData.TotalTime, SimParticles)
        end
        while true
            if (builder_cancel !== nothing && builder_cancel[]) ||
               (SimLiveViewer !== nothing && !wait_for_live_step!(SimLiveViewer))
                run_status = "cancelled"
                break
            end
            frame_deadline = next_output_time(SimMetaData)
            sample_deadline = sample_index <= length(sample_times) ? sample_times[sample_index] : Inf
            os.current_grid_due = SimMetaData.ExportGridCells && grid_export_due(grid_schedule, Float64(frame_deadline))
            if pipeline !== nothing
                # The interval after this one, if the run continues past this frame.
                pipeline.deadline = frame_deadline < SimMetaData.SimulationTime ?
                    Float64(output_deadline(SimMetaData, SimMetaData.OutputIterationCounter + 1)) : NaN
            end
            @timeit HourGlass "00 SimulationLoop" SimulationLoop(SimDensityDiffusion, SimViscosity, SimKernel, SimMetaData,
                                                                 SimConstants, gpu, cl, sup, red, motion, state;
                                                                 floating = floating, external_forces, damping = device_damping, divergence_cleaning, conservative_pressure, rotation, open_boundary, logger = SimLogger, diagnostics,
                                                                 density_observer = SimDensityObserver, output_clip_times = SimOutputClipTimes,
                                                                 sample_deadline, clip_to_sample = sample_floating, pair_signal, pipeline, stationary_walls, ghost_cache, active_walls, wall_dispatch,
                                                                 l2_policy = active_l2_policy, rk4_state, isph_state)
            accepted_time = SimMetaData.TotalTime
            if sample_index <= length(sample_times) && accepted_time >= sample_deadline
                if sample_floating
                    has_floating && _run_log_floating!(os, accepted_time, floating_state(floating))
                else
                    SimStateSampling.sample(accepted_time, gpu)
                end
                while sample_index <= length(sample_times) && sample_times[sample_index] <= accepted_time
                    sample_index += 1
                end
            end
            if sample_deadline < frame_deadline
                frame_reached = (SimTimeStepping isa DualSPHysicsSymplectic || SimTimeStepping isa ISPHTimeStepping) ? accepted_time >= frame_deadline :
                    GPUStepState.output_time_reached(accepted_time, frame_deadline, SimMetaData.GPUClipTimeStepToOutput)
                frame_reached || continue
            end

            # Publish progress immediately, independently of the queued disk writes.
            if StoreLogOutput
                if isph_state !== nothing
                    LogStep(SimLogger, SimMetaData, HourGlass;
                        pcg = GPUPPE.consume_pcg_interval_telemetry!(isph_state.ppe))
                else
                    LogStep(SimLogger, SimMetaData, HourGlass)
                end
                SimMetaData.StepsTakenForLastOutput = SimMetaData.Iteration
            end

            SimMetaData.OutputIterationCounter += 1
            frame_counter += 1
            counter = frame_counter
            t_out   = SimMetaData.TotalTime
            grid    = cl.grid
            if diagnostics !== nothing && (counter - 1) % SimMetaData.GPUTimestepDiagnosticsEvery == 0
                open(diagnostic_path, "a") do io
                    if diagnostics isa GPUPPE.ISPHTimestepDiagnostics
                        GPUPPE.write_isph_timestep_diagnostic!(io, diagnostics, t_out)
                    else
                        GPUKernels.write_timestep_diagnostic!(io, diagnostics, t_out)
                    end
                end
            end

            @timeit HourGlass "13 Output Frame" begin
                grid_due_now = SimMetaData.ExportGridCells && grid_export_due(grid_schedule, Float64(t_out))
                dl = if pipeline !== nothing && pipeline.download !== nothing
                    # Already copied behind the batch that reached this frame.
                    queued = pipeline.download
                    pipeline.download = nothing
                    pipeline.frames += 1
                    if grid_due_now && !queued.grid_due
                        queued.grid_due = true
                        queued.grid_gpu_used = false
                    elseif !grid_due_now && queued.grid_due
                        queued.grid_due = false
                        queued.grid_gpu_used = false
                    end
                    queued
                else
                    staged = @timeit HourGlass "13a Wait For Staging Buffers" take!(free)
                    os.current_grid_due = grid_due_now
                    _run_enqueue_frame!(os, staged)
                end
                grid_due_now && advance_grid_export!(grid_schedule, Float64(t_out))
                job = OutputFrameJob{Dimensions}(dl, counter, Float64(t_out), grid,
                    Float64(SimMetaData.CurrentTimeStep),
                    SimulationLoggerConfiguration.elapsed_wall_time(SimLogger),
                    Int(SimMetaData.Iteration))
                if SimMetaData.GPUAsyncOutput
                    put!(jobs, job)
                else
                    @timeit HourGlass "13b Write Frame" _run_write_frame!(os, job)
                end
            end

            if GPUStepState.output_time_reached(
                SimMetaData.TotalTime, SimMetaData.SimulationTime,
                SimMetaData.GPUClipTimeStepToOutput || (SimTimeStepping isa DualSPHysicsSymplectic) || (SimTimeStepping isa ISPHTimeStepping),
            )
                break
            end
        end
    catch e
        if e isa InterruptException
            @warn "Simulation interrupted; closing VTKHDF output, finalizing the log, " *
                  "and opening ParaView for the data written so far."
            run_status = "interrupted"
        else
            run_status = "failed"
            rethrow()
        end
    finally
        try
            if run_status != "failed"
                _run_close_output_streams!(os)
                if run_status == "interrupted"
                    # Work queued before the interrupt may have committed more steps.
                    readback!(state)
                    sync_meta_data!(SimMetaData, state)
                end
                # Drain writers before refreshing all allocated host particle fields.
                @timeit HourGlass "13d Final Download From GPU" begin
                    download_particles!(SimParticles, gpu, host_cell_grid(cl);
                        cells = hasproperty(SimParticles, :Cells) && cl.nrebuilds > 0)
                    if isph_state !== nothing && hasproperty(SimParticles, :Pressure)
                        _download!(SimParticles.Pressure, isph_state.pressure)
                    end
                    final_floating = has_floating ? merge(floating_state(floating), (; group_markers = floating_markers)) : nothing
                end
            end
        catch
            run_status = "failed"
            rethrow()
        finally
            state.reuse_loop_context = false
            state.cached_loop_state = nothing
            restore_l2_set_aside!(saved_l2_limit)
            _run_finalize_output!(os, run_status, exit_finalizer)
        end
    end

    periodic_images = sup.PeriodicImages
    periodic_source_count = periodic_images === nothing ? 0 : Int(only(Array(periodic_images.count)))
    periodic_source_rebuilds = periodic_images === nothing ? 0 : Int(only(Array(periodic_images.builds)))
    periodic_images === nothing || (periodic_images.cl.nrebuilds = periodic_source_rebuilds)
    steps = max(0, SimMetaData.Iteration - initial_steps)
    simulated_time = max(0.0, Float64(SimMetaData.TotalTime) - Float64(initial_time))
    final_state = (; particles = SimParticles, floating = final_floating,
        time = SimMetaData.TotalTime, iteration = SimMetaData.Iteration,
        timestep = SimMetaData.CurrentTimeStep, complete = run_status == "finished")
    if divergence_cleaning !== nothing
        final_state = merge(final_state,(; divergence_cleaning = (; psi = Array(divergence_cleaning.psi),
            parameters = divergence_cleaning.model)))
    end
    if SimRigidBodyDynamics !== nothing
        final_state = merge(final_state, (; rigid = rigid_dynamics_state(floating)))
    end
    if open_boundary !== nothing
        final_state = merge(final_state,(;open_boundary = open_boundary_state(open_boundary,SimParticles)))
    end
    elapsed = SimulationLoggerConfiguration.elapsed_wall_time(SimLogger)
    performance = (; steps, simulated_time, wall_time_seconds = elapsed,
        mean_timestep = steps > 0 ? simulated_time / steps : NaN,
        milliseconds_per_step = steps > 0 ? 1e3 * elapsed / steps : NaN,
        mparticle_steps_per_second = elapsed > 0 && steps > 0 ? (steps * NumberOfPoints / 1e6) / elapsed : NaN,
        output_write_seconds = os.write_time, phase_timings = copy(HourGlass),
        phase_timings_synchronized = SimMetaData.GPUSyncTimers)
    run_diagnostics = (; particle_count = NumberOfPoints, output_frames = os.output_frames,
        cell_list_rebuilds = cl.nrebuilds, grid_dims = Tuple(cl.grid.dims),
        periodic_source_rebuilds,
        periodic_source_count,
        frozen_particles = open_boundary === nothing ? cl.frozen_total : count(==(Frozen),SimParticles.Type), step_state_readbacks = state.readbacks,
        grid_status_readbacks = cl.grid_status_readbacks, capacity_growths = cl.capacity_growths,
        bbox_host_readbacks = cl.bbox_host_readbacks,
        captured_graphs = length(state.graphs) + (isph_state === nothing ? 0 : GPUPPE._captured_graph_count(isph_state.ppe)))
    if sup.dual_state !== nothing && SimTimeStepping.respect_stability_limits
        clock = sup.dual_state
        run_diagnostics = merge(run_diagnostics,(; timestep_criteria = (;
            proposed_limit_ratio_max = clock.proposed_limit_ratio,
            accepted_limit_ratio_max = clock.accepted_limit_ratio,timestep_retries = clock.timestep_retries)))
    end
    if isph_state !== nothing
        run_diagnostics = merge(run_diagnostics, (; pcg = GPUPPE.pcg_telemetry_summary(isph_state.ppe)))
    end
    termination_reason = run_status == "finished" ? :completed : Symbol(run_status)
    result = SimulationResult(final_state, performance, run_diagnostics, termination_reason, configuration_snapshot(state))
    if SimLiveViewer !== nothing
        end_simulation!(SimLiveViewer, run_status == "finished" ? "completed" : run_status,
            SimParticles, performance, run_diagnostics, result.configuration, gpu_buffers, output_memory;
            final_time = Float64(SimMetaData.TotalTime),
            final_iteration = Int(SimMetaData.Iteration),
            final_dt = Float64(SimMetaData.CurrentTimeStep),
            final_frame = Int(os.output_frames))
    end
    return result
end

