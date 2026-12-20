module TunerModule

Base.Experimental.@optlevel 1

using Printf
using CUDA
using StaticArrays
using StructArrays: StructArray

using ..SimulationMetaDataConfiguration:
    SimulationMetaData,
    NoMDBC,
    NoShifting,
    NoKernelOutput,
    NoLog,
    TimeSteppingMode,
    SymplecticTimeStepping,
    SingleNeighborTimeStepping,
    RK4TimeStepping,
    DualSPHysicsSymplectic,
    ISPHTimeStepping
using ..SimulationConstantsConfiguration: SimulationConstants
using ..SPHKernels: SPHKernelInstance
using ..SimulationGeometry: SPHGeometry, ParticleType, Fluid, Fixed, Moving, Floating
using ..SimulationLoggerConfiguration: SimulationLogger
using ..PreProcess: AllocateDataStructures
using ..SPHCellList: RunSimulation
using ..LiveViewerModule: LiveViewer, TUNER_REQUEST_HANDLER, to_json, _http_response, _http_json_error,
                          _json_extract_string, _json_extract_number, _json_extract_bool,
                          with_live_viewer_suppressed

export TuneMode, TuneForSpeed, TuneForPrecision,
       TuneCandidate, TuneParameterDiff, TuneResult,
       auto_tune, tune_result_to_dict, handle_tuner_request!

abstract type TuneMode end
struct TuneForSpeed <: TuneMode end
struct TuneForPrecision <: TuneMode end

struct TuneCandidate
    name::String
    description::String
    params::Dict{String, Any}
    steps::Int
    elapsed_ms::Float64
    ms_per_step::Float64
    steps_per_second::Float64
    speedup::Float64
    status::String      # "ok", "skipped_budget", "failed"
    error::String
end

struct TuneParameterDiff
    parameter::String
    label::String
    current::Any
    suggested::Any
    reason::String
end

struct TuneResult
    mode::String
    elapsed_seconds::Float64
    budget_seconds::Float64
    particle_count::Int
    dimensions::Int
    baseline::TuneCandidate
    recommended::TuneCandidate
    current_params::Dict{String, Any}
    suggested_params::Dict{String, Any}
    changes::Vector{TuneParameterDiff}
    candidates::Vector{TuneCandidate}
    julia_snippet::String
    summary::String
end

function _normalize_tune_mode(mode)::Tuple{TuneMode, String}
    if mode isa TuneForSpeed || mode === :speed || (mode isa AbstractString && lowercase(strip(mode)) == "speed")
        return (TuneForSpeed(), "speed")
    elseif mode isa TuneForPrecision || mode === :precision || (mode isa AbstractString && lowercase(strip(mode)) == "precision")
        return (TuneForPrecision(), "precision")
    else
        throw(ArgumentError("Unsupported tune mode $(repr(mode)). Expected :speed or :precision."))
    end
end

function _timestepping_name(ts::TimeSteppingMode)::String
    if ts isa SingleNeighborTimeStepping
        return "SingleNeighborTimeStepping"
    elseif ts isa RK4TimeStepping
        return "RK4TimeStepping"
    elseif ts isa DualSPHysicsSymplectic
        return "DualSPHysicsSymplectic"
    elseif ts isa ISPHTimeStepping
        return "ISPHTimeStepping"
    else
        return "SymplecticTimeStepping"
    end
end

function _resolve_timestepping(name::String, fallback::TimeSteppingMode)::TimeSteppingMode
    if name == "SingleNeighborTimeStepping"
        return SingleNeighborTimeStepping()
    elseif name == "RK4TimeStepping"
        return RK4TimeStepping()
    elseif name == "DualSPHysicsSymplectic"
        return fallback isa DualSPHysicsSymplectic ? fallback : DualSPHysicsSymplectic()
    elseif name == "ISPHTimeStepping"
        return fallback isa ISPHTimeStepping ? fallback : ISPHTimeStepping()
    elseif name == "SymplecticTimeStepping"
        return SymplecticTimeStepping()
    end
    return fallback
end

function _extract_tunable_params(meta::SimulationMetaData{D, T}, ts::TimeSteppingMode)::Dict{String, Any} where {D, T}
    return Dict{String, Any}(
        "floatType" => string(nameof(T)),
        "timeStepping" => _timestepping_name(ts),
        "GPUCellSubdivision" => Int(meta.GPUCellSubdivision),
        "GPUXCellSubdivision" => Int(meta.GPUXCellSubdivision),
        "GPUUseGraph" => Bool(meta.GPUUseGraph),
        "GPUDoublePosition" => Bool(meta.GPUDoublePosition),
        "GPUOriginShift" => Bool(meta.GPUOriginShift),
        "GPUInteractionFastMath" => Bool(meta.GPUInteractionFastMath),
        "GPUFuseCorrector" => Bool(meta.GPUFuseCorrector),
        "GPUSymmetricInteractions" => Bool(meta.GPUSymmetricInteractions),
        "GPURadialInteractions" => Bool(meta.GPURadialInteractions),
        "GPUPackVelRhoP" => Bool(meta.GPUPackVelRhoP),
        "GPUPackPosition" => Bool(meta.GPUPackPosition),
        "GPUSphericalRowClip" => Bool(meta.GPUSphericalRowClip),
    )
end

function _params_key(p::Dict{String, Any})::String
    keys_sorted = sort!(collect(keys(p)))
    return join(["$(k)=$(p[k])" for k in keys_sorted], ";")
end

function _clone_metadata_for_bench(
    meta::SimulationMetaData{D, T, SMode, KMode, BMode, LMode},
    params::Dict{String, Any},
    save_dir::String,
    sim_time::Float64,
) where {D, T, SMode, KMode, BMode, LMode}
    r_sub = max(1, Int(get(params, "GPUCellSubdivision", meta.GPUCellSubdivision)))
    rx_sub = max(r_sub, Int(get(params, "GPUXCellSubdivision", meta.GPUXCellSubdivision)))
    return SimulationMetaData{D, T, SMode, NoKernelOutput, BMode, NoLog}(
        SimulationName = "AutoTuneBench",
        SaveLocation = save_dir,
        SimulationTime = sim_time,
        OutputTimes = sim_time * 100.0,
        OutputVariables = ["Velocity", "Density", "Type"],
        ExportSingleVTKHDF = false,
        ExportGridCells = false,
        VisualizeInParaview = false,
        OpenLogFile = false,
        GPUSyncTimers = false,
        GPUDeterministicSort = meta.GPUDeterministicSort,
        GPUMaxCells = meta.GPUMaxCells,
        GPUInteractionThreads = meta.GPUInteractionThreads,
        GPULanesPerParticle = meta.GPULanesPerParticle,
        GPUMDBCThreads = meta.GPUMDBCThreads,
        GPUMDBCLanesPerGhost = meta.GPUMDBCLanesPerGhost,
        GPUShortRowBitWalk = meta.GPUShortRowBitWalk,
        GPUInteractionAlwaysInline = meta.GPUInteractionAlwaysInline,
        GPUInteractionFastMath = Bool(get(params, "GPUInteractionFastMath", meta.GPUInteractionFastMath)),
        GPURadialInteractions = Bool(get(params, "GPURadialInteractions", meta.GPURadialInteractions)),
        GPUSymmetricInteractions = Bool(get(params, "GPUSymmetricInteractions", meta.GPUSymmetricInteractions)),
        GPUTensileInstabilityControl = meta.GPUTensileInstabilityControl,
        GPUScalarSPSViscosity = meta.GPUScalarSPSViscosity,
        GPUPreloadInteractionTypes = meta.GPUPreloadInteractionTypes,
        GPUBoundaryForces = meta.GPUBoundaryForces,
        GPUAsyncOutput = false,
        GPUMaxStepsPerSync = meta.GPUMaxStepsPerSync,
        GPUUseGraph = Bool(get(params, "GPUUseGraph", meta.GPUUseGraph)),
        GPULegacyTimestep = meta.GPULegacyTimestep,
        GPUClipTimeStepToOutput = false,
        GPUCellSubdivision = r_sub,
        GPUXCellSubdivision = rx_sub,
        GPUPartitionedCellList = meta.GPUPartitionedCellList,
        GPUPackVelRho = meta.GPUPackVelRho,
        GPUPackVelRhoP = Bool(get(params, "GPUPackVelRhoP", meta.GPUPackVelRhoP)),
        GPUPackPosition = Bool(get(params, "GPUPackPosition", meta.GPUPackPosition)),
        GPUSphericalRowClip = Bool(get(params, "GPUSphericalRowClip", meta.GPUSphericalRowClip)),
        GPURebuildSkin = meta.GPURebuildSkin,
        GPUNetDisplacementRebuild = meta.GPUNetDisplacementRebuild,
        GPUSparseGrid = meta.GPUSparseGrid,
        GPUFixedGrid = meta.GPUFixedGrid,
        GPUGridExpansion = meta.GPUGridExpansion,
        Periodicity = meta.Periodicity,
        GPUDoublePosition = Bool(get(params, "GPUDoublePosition", meta.GPUDoublePosition)),
        GPUOriginShift = Bool(get(params, "GPUOriginShift", meta.GPUOriginShift)),
        GPUPeriodicCellCoordinates = meta.GPUPeriodicCellCoordinates,
        GPUPeriodicImages = meta.GPUPeriodicImages,
        GPUCacheInteractionFields = meta.GPUCacheInteractionFields,
        GPUFusePredictor = meta.GPUFusePredictor,
        GPUFuseCorrector = Bool(get(params, "GPUFuseCorrector", meta.GPUFuseCorrector)),
        GPUCompactBuffers = meta.GPUCompactBuffers,
    )
end

function _build_candidates(
    mode::TuneMode,
    meta::SimulationMetaData{D, T, SMode, KMode, BMode, LMode},
    ts::TimeSteppingMode,
    total_n::Int,
    base_params::Dict{String, Any},
)::Vector{Tuple{String, String, Dict{String, Any}}} where {D, T, SMode, KMode, BMode, LMode}
    cands = Tuple{String, String, Dict{String, Any}}[]
    seen = Set{String}()

    function add_cand!(name::String, desc::String, overrides::Dict{String, Any})
        p = copy(base_params)
        for (k, v) in overrides
            p[k] = v
        end
        # Enforce internal consistency
        if Bool(p["GPUDoublePosition"])
            p["GPUOriginShift"] = false
        end
        if Int(p["GPUXCellSubdivision"]) < Int(p["GPUCellSubdivision"])
            p["GPUXCellSubdivision"] = Int(p["GPUCellSubdivision"])
        end
        key = _params_key(p)
        key in seen && return
        push!(seen, key)
        push!(cands, (name, desc, p))
    end

    # Always include baseline first
    add_cand!("Current (Baseline)", "Your current simulation parameters.", Dict{String, Any}())

    is_periodic = meta.Periodicity !== nothing
    is_no_mdbc = BMode === NoMDBC
    is_no_shift = SMode === NoShifting
    is_f32 = T === Float32
    has_tic = meta.GPUTensileInstabilityControl

    if mode isa TuneForSpeed
        # 1. Fast default: CUDA Graph + FastMath + OriginShift + R=1, Rx=4
        add_cand!(
            "Graph + FastMath (R=1, Rx=4)",
            "CUDA graph batching, relaxed fastmath, origin-shifted Float32 positions, and R=1/Rx=4 grid.",
            Dict{String, Any}(
                "GPUUseGraph" => true,
                "GPUInteractionFastMath" => true,
                "GPUDoublePosition" => false,
                "GPUOriginShift" => true,
                "GPUCellSubdivision" => 1,
                "GPUXCellSubdivision" => 4,
                "GPUSymmetricInteractions" => false,
                "GPUFuseCorrector" => false,
            ),
        )

        # 2. Fused Corrector (when eligible)
        if !is_periodic && is_no_mdbc && is_no_shift && !meta.GPULegacyTimestep
            add_cand!(
                "Fused Corrector (R=1, Rx=4)",
                "Fuses final integration into the corrector interaction kernel to cut launch & bandwidth overhead.",
                Dict{String, Any}(
                    "GPUUseGraph" => true,
                    "GPUInteractionFastMath" => true,
                    "GPUDoublePosition" => false,
                    "GPUOriginShift" => true,
                    "GPUCellSubdivision" => 1,
                    "GPUXCellSubdivision" => 4,
                    "GPUSymmetricInteractions" => false,
                    "GPUFuseCorrector" => true,
                ),
            )
        end

        # 3. Subdivided grid R=2, Rx=4 + SphericalRowClip (especially effective in 3D)
        add_cand!(
            "Subdivided Grid (R=2, Rx=4 + SphClip)",
            "Finer H/2 neighbor cells with spherical row clipping to reduce rejected pair checks.",
            Dict{String, Any}(
                "GPUUseGraph" => true,
                "GPUInteractionFastMath" => true,
                "GPUDoublePosition" => false,
                "GPUOriginShift" => true,
                "GPUCellSubdivision" => 2,
                "GPUXCellSubdivision" => 4,
                "GPUSphericalRowClip" => true,
                "GPUSymmetricInteractions" => false,
            ),
        )

        # 4. 2D Packed VelRhoP or 3D Packed Pos4
        if D == 2 && is_f32
            add_cand!(
                "2D Packed VelRhoP (16B)",
                "Packs (vx, vy, ρ, P) into 16-byte 128-bit loads and eliminates pair-loop EOS recomputation.",
                Dict{String, Any}(
                    "GPUUseGraph" => true,
                    "GPUInteractionFastMath" => true,
                    "GPUDoublePosition" => false,
                    "GPUOriginShift" => true,
                    "GPUCellSubdivision" => 1,
                    "GPUXCellSubdivision" => 4,
                    "GPUPackVelRhoP" => true,
                    "GPUSymmetricInteractions" => false,
                ),
            )
        elseif D == 3 && is_f32
            add_cand!(
                "3D Packed Pos4 (16B)",
                "Packs 3D Float32 positions into 16-byte 128-bit LDG.E.128 loads at R=1, Rx=4.",
                Dict{String, Any}(
                    "GPUUseGraph" => true,
                    "GPUInteractionFastMath" => true,
                    "GPUDoublePosition" => false,
                    "GPUOriginShift" => true,
                    "GPUCellSubdivision" => 1,
                    "GPUXCellSubdivision" => 4,
                    "GPUPackPosition" => true,
                    "GPUSymmetricInteractions" => false,
                ),
            )
        end

        # 5. Symmetric N3L interactions (when eligible & fits L2 well)
        if !is_periodic && is_no_mdbc && is_no_shift && !has_tic && is_f32 && total_n <= 150_000
            add_cand!(
                "Symmetric N3L Interactions",
                "Newton's 3rd law half-stencil interaction kernel; strong when active state fits in GPU L2 cache.",
                Dict{String, Any}(
                    "GPUUseGraph" => true,
                    "GPUInteractionFastMath" => true,
                    "GPUDoublePosition" => false,
                    "GPUOriginShift" => true,
                    "GPUCellSubdivision" => 1,
                    "GPUXCellSubdivision" => 4,
                    "GPUSymmetricInteractions" => true,
                    "GPURadialInteractions" => true,
                    "GPUFuseCorrector" => false,
                ),
            )
        end

        # 6. SingleNeighbor time stepping (1 interaction pass per step instead of 2)
        if !(ts isa SingleNeighborTimeStepping)
            add_cand!(
                "SingleNeighbor TimeStepping",
                "Evaluates neighbor interactions once per step (faster than 2-stage Symplectic/4-stage RK4).",
                Dict{String, Any}(
                    "timeStepping" => "SingleNeighborTimeStepping",
                    "GPUUseGraph" => true,
                    "GPUInteractionFastMath" => true,
                    "GPUDoublePosition" => false,
                    "GPUOriginShift" => true,
                    "GPUCellSubdivision" => 1,
                    "GPUXCellSubdivision" => 4,
                ),
            )
        end
    else
        # TuneForPrecision
        prec_ts = (ts isa SingleNeighborTimeStepping) ? "SymplecticTimeStepping" : _timestepping_name(ts)
        add_cand!(
            "High Precision (Float64 Pos + Strict Math)",
            "Float64 position integration, strict IEEE-754 interaction math, reference R=1 neighbor grid, and deterministic gather.",
            Dict{String, Any}(
                "timeStepping" => prec_ts,
                "GPUDoublePosition" => true,
                "GPUOriginShift" => false,
                "GPUInteractionFastMath" => false,
                "GPUCellSubdivision" => 1,
                "GPUXCellSubdivision" => 4,
                "GPUFuseCorrector" => false,
                "GPUSymmetricInteractions" => false,
                "GPURadialInteractions" => false,
                "GPUUseGraph" => true,
            ),
        )
        # Also test RK4 if currently Symplectic/SingleNeighbor and particle count is modest
        if !(ts isa RK4TimeStepping) && total_n <= 50_000
            add_cand!(
                "Reference Precision (RK4 + Float64 Pos + Strict Math)",
                "4th-order RK4 time integration with Float64 positions, strict math, and reference R=1 grid.",
                Dict{String, Any}(
                    "timeStepping" => "RK4TimeStepping",
                    "GPUDoublePosition" => true,
                    "GPUOriginShift" => false,
                    "GPUInteractionFastMath" => false,
                    "GPUCellSubdivision" => 1,
                    "GPUXCellSubdivision" => 4,
                    "GPUFuseCorrector" => false,
                    "GPUSymmetricInteractions" => false,
                    "GPURadialInteractions" => false,
                    "GPUUseGraph" => true,
                ),
            )
        end
    end

    return cands
end

function _benchmark_one_candidate(
    name::String,
    desc::String,
    params::Dict{String, Any},
    SimGeometry,
    SimMetaData::SimulationMetaData{D, T},
    SimConstants::SimulationConstants,
    SimKernel::SPHKernelInstance,
    SimViscosity,
    SimDensityDiffusion,
    SimTimeStepping::TimeSteppingMode,
    dt_est::Float64,
    warmup_steps::Int,
    bench_steps::Int,
    deadline::Float64;
    SimExternalForces = nothing,
    SimRigidBodyDynamics = nothing,
    SimOpenBoundaries = nothing,
    SimDamping = nothing,
    SimDivergenceCleaning = nothing,
    SimRotation = nothing,
    SimMotion = nothing,
)::TuneCandidate where {D, T}
    if time() >= deadline
        return TuneCandidate(name, desc, params, 0, 0.0, NaN, 0.0, 1.0, "skipped_budget", "Skipped to stay within time budget.")
    end

    ts_cand = _resolve_timestepping(String(get(params, "timeStepping", _timestepping_name(SimTimeStepping))), SimTimeStepping)

    tmpdir = mktempdir(; prefix = "sph_tune_", cleanup = false)
    try
        # Warmup run (2-3 steps) to compile/capture CUDA graphs without polluting timed measurement
        warm_time = dt_est * max(1, warmup_steps) * 1.05
        meta_warm = _clone_metadata_for_bench(SimMetaData, params, tmpdir, warm_time)
        particles_warm = AllocateDataStructures(SimGeometry, meta_warm)
        logger_warm = SimulationLogger(tmpdir)
        RunSimulation(
            SimGeometry = SimGeometry,
            SimMetaData = meta_warm,
            SimConstants = SimConstants,
            SimKernel = SimKernel,
            SimLogger = logger_warm,
            SimParticles = particles_warm,
            SimViscosity = SimViscosity,
            SimDensityDiffusion = SimDensityDiffusion,
            SimTimeStepping = ts_cand,
            SimExternalForces = SimExternalForces,
            SimRigidBodyDynamics = SimRigidBodyDynamics,
            SimOpenBoundaries = SimOpenBoundaries,
            SimDamping = SimDamping,
            SimDivergenceCleaning = SimDivergenceCleaning,
            SimRotation = SimRotation,
            SimMotion = SimMotion,
            SimLiveViewer = nothing,
        )
        CUDA.synchronize()

        if time() >= deadline
            return TuneCandidate(name, desc, params, 0, 0.0, NaN, 0.0, 1.0, "skipped_budget", "Time budget reached after warmup.")
        end

        # Timed benchmark run
        bench_time = dt_est * max(4, bench_steps) * 1.05
        meta_bench = _clone_metadata_for_bench(SimMetaData, params, tmpdir, bench_time)
        particles_bench = AllocateDataStructures(SimGeometry, meta_bench)
        logger_bench = SimulationLogger(tmpdir)

        CUDA.synchronize()
        t0 = time_ns()
        res = RunSimulation(
            SimGeometry = SimGeometry,
            SimMetaData = meta_bench,
            SimConstants = SimConstants,
            SimKernel = SimKernel,
            SimLogger = logger_bench,
            SimParticles = particles_bench,
            SimViscosity = SimViscosity,
            SimDensityDiffusion = SimDensityDiffusion,
            SimTimeStepping = ts_cand,
            SimExternalForces = SimExternalForces,
            SimRigidBodyDynamics = SimRigidBodyDynamics,
            SimOpenBoundaries = SimOpenBoundaries,
            SimDamping = SimDamping,
            SimDivergenceCleaning = SimDivergenceCleaning,
            SimRotation = SimRotation,
            SimMotion = SimMotion,
            SimLiveViewer = nothing,
        )
        CUDA.synchronize()
        wall_ms = (time_ns() - t0) / 1e6

        steps = Int(res.performance.steps)
        if res.termination_reason !== :completed || steps <= 0
            return TuneCandidate(name, desc, params, steps, wall_ms, NaN, 0.0, 1.0, "failed", "Simulation did not complete cleanly.")
        end

        ms_per_step = isfinite(res.performance.milliseconds_per_step) && res.performance.milliseconds_per_step > 0 ?
            Float64(res.performance.milliseconds_per_step) :
            (wall_ms / steps)
        steps_per_sec = ms_per_step > 0 ? (1000.0 / ms_per_step) : 0.0

        return TuneCandidate(name, desc, params, steps, wall_ms, ms_per_step, steps_per_sec, 1.0, "ok", "")
    catch err
        msg = sprint(showerror, err)
        return TuneCandidate(name, desc, params, 0, 0.0, NaN, 0.0, 1.0, "failed", msg)
    finally
        try
            rm(tmpdir; recursive = true, force = true)
        catch
        end
    end
end

const _PARAM_META = Dict{String, Tuple{String, String, String}}(
    "floatType" => ("Float Precision", "Float32 gives ~2× bandwidth and faster GPU throughput.", "Higher floating-point precision reduces rounding error."),
    "timeStepping" => ("Time Stepping", "SingleNeighbor halves interaction passes per step.", "Symplectic / RK4 improves temporal accuracy and stability."),
    "GPUCellSubdivision" => ("GPUCellSubdivision (R)", "Tuned neighbor cell subdivision minimizes rejected pair checks.", "R = 1 matches the CPU reference neighbor ordering."),
    "GPUXCellSubdivision" => ("GPUXCellSubdivision (Rx)", "Finer x-subcells tighten contiguous row ranges.", "Rx = 4 keeps x-axis row ranges compact without changing R=1."),
    "GPUUseGraph" => ("GPUUseGraph", "CUDA graph batching eliminates per-step host launch overhead.", "CUDA graphs preserve numerical results while accelerating execution."),
    "GPUDoublePosition" => ("GPUDoublePosition", "Disabling Float64 positions reduces position traffic and register pressure.", "Float64 positions eliminate Float32 coordinate drift over long runs."),
    "GPUOriginShift" => ("GPUOriginShift", "Origin-centered Float32 positions keep high precision at Float32 speed.", "Disabled automatically when GPUDoublePosition = true."),
    "GPUInteractionFastMath" => ("GPUInteractionFastMath", "Relaxed CUDA fastmath speeds up inner pair-loop arithmetic.", "Strict IEEE-754 math avoids fastmath rounding differences."),
    "GPUFuseCorrector" => ("GPUFuseCorrector", "Fuses final integration into the corrector kernel to save memory traffic.", "Keeping corrector separate preserves strict-math integration."),
    "GPUSymmetricInteractions" => ("GPUSymmetricInteractions", "Newton's 3rd law half-stencil cuts pair evaluations in half.", "Deterministic gather avoids relaxed atomic scatter-add ordering."),
    "GPURadialInteractions" => ("GPURadialInteractions", "Scalar radial Wendland arithmetic reduces pair-loop FLOPs.", "Standard vector formulation preserves reference density diffusion."),
    "GPUPackVelRhoP" => ("GPUPackVelRhoP", "16-byte (vx, vy, ρ, P) loads avoid pair-loop EOS recomputation in 2D.", "Unpacked fields preserve reference EOS evaluation."),
    "GPUPackPosition" => ("GPUPackPosition", "16-byte Pos4 enables 128-bit LDG.E.128 loads in 3D.", "Standard position layout avoids extra padding traffic."),
    "GPUSphericalRowClip" => ("GPUSphericalRowClip", "Clips R≥2 stencil rows to the exact H sphere to skip empty corners.", "Preserves every accepted neighbor."),
)

const _PARAM_ORDER = [
    "timeStepping",
    "GPUCellSubdivision",
    "GPUXCellSubdivision",
    "GPUUseGraph",
    "GPUDoublePosition",
    "GPUOriginShift",
    "GPUInteractionFastMath",
    "GPUFuseCorrector",
    "GPUSymmetricInteractions",
    "GPURadialInteractions",
    "GPUPackVelRhoP",
    "GPUPackPosition",
    "GPUSphericalRowClip",
]

function _compute_diffs(current::Dict{String, Any}, suggested::Dict{String, Any}, mode_str::String)::Vector{TuneParameterDiff}
    diffs = TuneParameterDiff[]
    for k in _PARAM_ORDER
        cur = get(current, k, nothing)
        sug = get(suggested, k, nothing)
        cur == sug && continue
        meta = get(_PARAM_META, k, (k, "Improves simulation speed.", "Improves numerical precision."))
        reason = mode_str == "speed" ? meta[2] : meta[3]
        push!(diffs, TuneParameterDiff(k, meta[1], cur, sug, reason))
    end
    return diffs
end

function _build_julia_snippet(suggested::Dict{String, Any}, diffs::Vector{TuneParameterDiff})::String
    io = IOBuffer()
    println(io, "# Suggested SimulationMetaData GPU parameters:")
    println(io, "SimMetaData = SimulationMetaData{...}(")
    for k in _PARAM_ORDER
        k == "timeStepping" && continue
        v = get(suggested, k, nothing)
        v === nothing && continue
        println(io, "    $(k) = $(repr(v)),")
    end
    println(io, ")")
    ts_name = get(suggested, "timeStepping", "SymplecticTimeStepping")
    println(io, "SimTimeStepping = $(ts_name)()")
    return String(take!(io))
end

"""
    auto_tune(SimGeometry, SimMetaData, SimConstants, SimKernel,
              SimViscosity, SimDensityDiffusion, SimTimeStepping;
              mode = :speed, enforce_time_budget = true, max_seconds = 10.0, ...) -> TuneResult

Run a GPU auto-tuning sweep for either `:speed` (`TuneForSpeed()`) or `:precision`
(`TuneForPrecision()`).

When `enforce_time_budget = true` (default), tuning is capped to `max_seconds`
(default `10.0`s) and skips remaining candidates once the budget is reached.
Set `enforce_time_budget = false` (or `max_seconds = nothing` / `Inf`) to benchmark
every candidate without a time limit.
"""
function auto_tune(
    SimGeometry,
    SimMetaData::SimulationMetaData{D, T},
    SimConstants::SimulationConstants,
    SimKernel::SPHKernelInstance,
    SimViscosity,
    SimDensityDiffusion,
    SimTimeStepping::TimeSteppingMode;
    mode = :speed,
    enforce_time_budget::Bool = true,
    max_seconds::Union{Nothing, Real} = 10.0,
    steps_per_candidate::Int = 12,
    warmup_steps::Int = 2,
    SimExternalForces = nothing,
    SimRigidBodyDynamics = nothing,
    SimOpenBoundaries = nothing,
    SimDamping = nothing,
    SimDivergenceCleaning = nothing,
    SimRotation = nothing,
    SimMotion = nothing,
)::TuneResult where {D, T}
    t_start = time()
    use_budget = enforce_time_budget && max_seconds !== nothing && isfinite(Float64(max_seconds))
    budget = use_budget ? clamp(Float64(max_seconds), 2.0, 600.0) : Inf
    # Leave a small safety margin so total elapsed time stays <= max_seconds when budgeted
    deadline = use_budget ? (t_start + max(1.0, budget - 0.8)) : Inf

    tune_mode, mode_str = _normalize_tune_mode(mode)
    total_n = sum(g -> length(g.Particles), SimGeometry; init = 0)
    base_params = _extract_tunable_params(SimMetaData, SimTimeStepping)
    dt_est = max(1e-6, Float64(SimConstants.CFL) * Float64(SimKernel.H) / max(Float64(SimConstants.c₀), 1.0))

    cand_specs = _build_candidates(tune_mode, SimMetaData, SimTimeStepping, total_n, base_params)

    results = TuneCandidate[]
    with_live_viewer_suppressed() do
        for (idx, (cname, cdesc, cparams)) in enumerate(cand_specs)
            # Always allow baseline (idx == 1) to run; gate subsequent candidates on remaining budget
            cand_deadline = use_budget ? (idx == 1 ? (t_start + budget) : deadline) : Inf
            cand = _benchmark_one_candidate(
                cname, cdesc, cparams,
                SimGeometry, SimMetaData, SimConstants, SimKernel,
                SimViscosity, SimDensityDiffusion, SimTimeStepping,
                dt_est, warmup_steps, steps_per_candidate, cand_deadline;
                SimExternalForces, SimRigidBodyDynamics, SimOpenBoundaries,
                SimDamping, SimDivergenceCleaning, SimRotation, SimMotion,
            )
            push!(results, cand)
        end
    end

    baseline = results[1]
    base_sps = baseline.status == "ok" && baseline.steps_per_second > 0 ? baseline.steps_per_second : NaN

    # Recompute speedup relative to baseline
    scored = TuneCandidate[]
    for c in results
        sp = (c.status == "ok" && isfinite(base_sps) && base_sps > 0) ? (c.steps_per_second / base_sps) : 1.0
        push!(scored, TuneCandidate(c.name, c.description, c.params, c.steps, c.elapsed_ms,
                                    c.ms_per_step, c.steps_per_second, sp, c.status, c.error))
    end
    baseline = scored[1]

    # Pick recommended candidate
    ok_cands = filter(c -> c.status == "ok", scored)
    recommended = if isempty(ok_cands)
        baseline
    elseif tune_mode isa TuneForSpeed
        best = ok_cands[argmax([c.steps_per_second for c in ok_cands])]
        # Require at least 1.5% measured gain over baseline to recommend changing from baseline
        (baseline.status == "ok" && best.speedup < 1.015) ? baseline : best
    else
        # Precision mode: prefer the first non-baseline precision candidate that ran cleanly
        # (High Precision: Float64 Pos + Strict Math + R=1), falling back to baseline if already optimal
        prec_ok = filter(c -> c.name != baseline.name, ok_cands)
        isempty(prec_ok) ? baseline : prec_ok[1]
    end

    suggested_params = recommended.params
    changes = _compute_diffs(base_params, suggested_params, mode_str)
    snippet = _build_julia_snippet(suggested_params, changes)
    elapsed_s = time() - t_start

    summary = if isempty(ok_cands)
        err_detail = isempty(baseline.error) ? "unknown error" : baseline.error
        @sprintf("Auto-tuning failed for all candidates: %s (%.1fs).", err_detail, elapsed_s)
    elseif isempty(changes)
        @sprintf("Your current parameters are already optimal for %s (%.2f ms/step, %.0f steps/s; tuned in %.1fs).",
                 mode_str, baseline.ms_per_step, baseline.steps_per_second, elapsed_s)
    elseif tune_mode isa TuneForSpeed
        @sprintf("Found %s: %.2f× faster (%.2f → %.2f ms/step, %d parameter change%s; tuned in %.1fs).",
                 recommended.name, recommended.speedup, baseline.ms_per_step, recommended.ms_per_step,
                 length(changes), length(changes) == 1 ? "" : "s", elapsed_s)
    else
        @sprintf("Recommended %s (%d parameter change%s; %.2f → %.2f ms/step; tuned in %.1fs).",
                 recommended.name, length(changes), length(changes) == 1 ? "" : "s",
                 baseline.ms_per_step, recommended.ms_per_step, elapsed_s)
    end

    return TuneResult(
        mode_str,
        elapsed_s,
        budget,
        total_n,
        D,
        baseline,
        recommended,
        base_params,
        suggested_params,
        changes,
        scored,
        snippet,
        summary,
    )
end

function _cand_to_dict(c::TuneCandidate)::Dict{String, Any}
    return Dict{String, Any}(
        "name" => c.name,
        "description" => c.description,
        "params" => c.params,
        "steps" => c.steps,
        "elapsedMs" => round(c.elapsed_ms; digits = 2),
        "msPerStep" => isfinite(c.ms_per_step) ? round(c.ms_per_step; digits = 4) : nothing,
        "stepsPerSecond" => isfinite(c.steps_per_second) ? round(c.steps_per_second; digits = 1) : nothing,
        "speedup" => isfinite(c.speedup) ? round(c.speedup; digits = 3) : 1.0,
        "status" => c.status,
        "error" => c.error,
    )
end

function tune_result_to_dict(r::TuneResult)::Dict{String, Any}
    return Dict{String, Any}(
        "mode" => r.mode,
        "elapsedSeconds" => round(r.elapsed_seconds; digits = 2),
        "enforceTimeBudget" => isfinite(r.budget_seconds),
        "budgetSeconds" => isfinite(r.budget_seconds) ? r.budget_seconds : nothing,
        "particleCount" => r.particle_count,
        "dimensions" => r.dimensions,
        "baseline" => _cand_to_dict(r.baseline),
        "recommended" => _cand_to_dict(r.recommended),
        "currentParams" => r.current_params,
        "suggestedParams" => r.suggested_params,
        "changes" => [
            Dict{String, Any}(
                "parameter" => d.parameter,
                "label" => d.label,
                "current" => d.current,
                "suggested" => d.suggested,
                "reason" => d.reason,
            ) for d in r.changes
        ],
        "candidates" => [_cand_to_dict(c) for c in r.candidates],
        "juliaSnippet" => r.julia_snippet,
        "summary" => r.summary,
    )
end

const _TUNER_LOCK = ReentrantLock()
const _TUNER_RUNNING = Threads.Atomic{Bool}(false)

function handle_tuner_request!(v::LiveViewer, method::AbstractString, target::AbstractString,
                               headers::AbstractDict, body::AbstractVector{UInt8}, sock)::Bool
    path_only = first(split(String(target), '?'))
    startswith(path_only, "/api/tune") || return false

    if method == "OPTIONS"
        _http_response(sock, "204 No Content", "text/plain; charset=utf-8", UInt8[])
        return true
    end

    if path_only == "/api/tune/status" && method == "GET"
        payload = Dict{String, Any}(
            "running" => _TUNER_RUNNING[],
            "hasSimulation" => v.last_sim_context !== nothing,
        )
        _http_response(sock, "200 OK", "application/json; charset=utf-8", Vector{UInt8}(to_json(payload)))
        return true
    end

    if path_only == "/api/tune" && method == "POST"
        ctx = v.last_sim_context
        if ctx === nothing
            _http_json_error(sock, "400 Bad Request",
                "No simulation has been loaded in LiveViewer yet. Run a simulation or use Case Builder's Auto-Tune.")
            return true
        end
        if Threads.atomic_cas!(_TUNER_RUNNING, false, true) !== false
            _http_json_error(sock, "409 Conflict", "Auto-tuning is already in progress.")
            return true
        end
        try
            body_str = String(body)
            mode_str = something(_json_extract_string(body_str, "mode"), "speed")
            enforce_budget = something(_json_extract_bool(body_str, "enforceTimeBudget"), true)
            max_sec_raw = _json_extract_number(body_str, "maxSeconds")
            max_sec = max_sec_raw === nothing ? 10.0 : clamp(Float64(max_sec_raw), 2.0, 600.0)
            res = auto_tune(
                ctx.SimGeometry,
                ctx.SimMetaData,
                ctx.SimConstants,
                ctx.SimKernel,
                ctx.SimViscosity,
                ctx.SimDensityDiffusion,
                ctx.SimTimeStepping;
                mode = mode_str,
                enforce_time_budget = enforce_budget,
                max_seconds = max_sec,
            )
            _http_response(sock, "200 OK", "application/json; charset=utf-8",
                           Vector{UInt8}(to_json(tune_result_to_dict(res))))
        catch err
            _http_json_error(sock, "500 Internal Server Error", sprint(showerror, err))
        finally
            _TUNER_RUNNING[] = false
        end
        return true
    end

    _http_json_error(sock, "404 Not Found", "Unknown tuner route: $(method) $(path_only)")
    return true
end

TUNER_REQUEST_HANDLER[] = handle_tuner_request!

end # module TunerModule
