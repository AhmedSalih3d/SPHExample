"""
Utility helpers for logging simulation progress and timings.
"""
module SimulationLoggerConfiguration
    Base.Experimental.@optlevel 1

    using TimerOutputs
    using Logging, LoggingExtras
    using Printf
    using Dates
    using InteractiveUtils
    using Base.Threads
    using CUDA
    using StructArrays: components

    using ..SimulationGeometry
    using ..SimulationMetaDataConfiguration: position_float_type

    export SimulationLogger, generate_format_string, InitializeLogger, LogSimulationDetails, LogStep, step_log_line, log_line, LogFinal, emit_log_lines

    const _LOG_DATE_FORMAT = dateformat"dd-mm-yyyy HH:MM:SS"

    function emit_log_lines(logger::AbstractLogger, lines::Vector{String})
        with_logger(logger) do
            for line in lines
                @info line
            end
        end
        return nothing
    end

    """
        generate_format_string(values; padding=10)

    Generate a printf compatible format string where each column is padded to
    the length of the corresponding entry in `values` plus `padding` spaces.
    This is used to print nicely aligned progress information.
    """
    function generate_format_string(values; padding=10)
        lengths = [length(string(value)) + padding for value in values]
        format_specifiers = ["%-$(len)s" for len in lengths]
        return join(format_specifiers, " ")
    end

    mutable struct RuntimeClock
        start_ns::UInt64
        initial_time::Float64
    end

    """
    `SimulationLogger(save_location; filename="SimulationOutput.log", to_console=false)`

    Container holding the loggers and formatting information used during a
    simulation run. By default logging output is written to
    `joinpath(save_location, filename)`. If `to_console` is `true`, log messages
    are also echoed to the Julia REPL via a [`TeeLogger`](https://github.com/JuliaLogging/LoggingExtras.jl).
    When `to_console` is `false`, the code can instead display a terminal
    progress bar.
    """
    struct SimulationLogger
        LoggerIo::IOStream           # handle to the log file
        Logger::AbstractLogger       # may be a TeeLogger or FormatLogger
        FormatStr::String            # format used for progress lines
        Format::Any                  # pre-parsed Printf.Format matching FormatStr
        ValuesToPrint::String        # header line describing logged values
        ValuesToPrintC::String       # separator line below the header
        CurrentDate::DateTime        # start time of the simulation
        CurrentDataStr::String       # preformatted start time string
        clock::RuntimeClock          # elapsed wall time and physical time at run entry

        function SimulationLogger(SaveLocation::String; filename="SimulationOutput.log")
            io_logger = open(joinpath(SaveLocation, filename), "w")
            file_logger = FormatLogger(io_logger) do io, args
                msg = string(args.message)
                println(stdout, msg)
                println(io, msg)
            end

            values        = ("PART [-]", "PartTime [s]", "TotalSteps [-] ", "Steps  [-] ", "Run Time [s]", "Time/Sec [-]", "Remaining Time [Date]")
            values_eq     = map(x -> repeat("=", length(x)), values)
            format_string = generate_format_string(values)

            fmt = Printf.Format(format_string)
            ValuesToPrint  = Printf.format(fmt, values...)
            ValuesToPrintC = Printf.format(fmt, values_eq...)

            # This should not be hardcoded here.
            CurrentDate    = now()
            CurrentDataStr = Dates.format(CurrentDate, _LOG_DATE_FORMAT)

            new(io_logger, file_logger, format_string, fmt, ValuesToPrint, ValuesToPrintC,
                CurrentDate, CurrentDataStr, RuntimeClock(time_ns(), 0.0))
        end
    end

    function start_runtime!(logger::SimulationLogger, initial_time)
        logger.clock.start_ns = time_ns()
        logger.clock.initial_time = Float64(initial_time)
        return nothing
    end

    elapsed_wall_time(logger::SimulationLogger) = (time_ns() - logger.clock.start_ns) / 1e9

    function host_particle_bytes(@nospecialize(particles))
        seen = Base.IdSet()
        total = 0
        for buffer in components(particles)
            buffer in seen && continue
            push!(seen, buffer)
            total += sizeof(buffer)
        end
        return total
    end

    function memory_usage_line(label::AbstractString, bytes::Integer, particles::Integer)
        per_particle = particles == 0 ? "n/a" : @sprintf("%.2f", bytes / particles)
        return @sprintf("%s: %d bytes (%.4f MiB; %s bytes/particle)",
            label, bytes, bytes / 2.0^20, per_particle)
    end

    function _cuarray_storage_key_and_bytes(x::CuArray)
        data = getfield(x, :data)
        if hasproperty(data, :rc)
            rc = getfield(data, :rc)
            if hasproperty(rc, :finalizer) && getfield(rc, :finalizer) isa Base.Returns{Nothing}
                return nothing, 0
            end
            if hasproperty(rc, :obj)
                obj = getfield(rc, :obj)
                return obj, Int(sizeof(obj))
            end
        end
        return UInt(pointer(x)), length(x) * sizeof(eltype(x))
    end

    """
        device_buffer_bytes(x, seen = Base.IdSet())

    Count live `CuArray` payload bytes in data containers without downloading
    their contents. Shared allocations (including reinterpret/subarray views of
    the same backing `DeviceMemory`) are counted once; host arrays with inline
    elements, allocator reservations and allocation overhead are excluded.
    """
    device_buffer_bytes(@nospecialize(x)) = device_buffer_bytes(x, Base.IdSet{Any}())
    function device_buffer_bytes(@nospecialize(x), seen::Base.IdSet{Any})
        (x === nothing || isbitstype(typeof(x))) && return 0
        x in seen && return 0
        push!(seen, x)
        if x isa CuArray
            isempty(x) && return 0
            key, nbytes = _cuarray_storage_key_and_bytes(x)
            key in seen && return 0
            push!(seen, key)
            return nbytes
        elseif x isa AbstractArray
            p = parent(x)
            p !== x && return device_buffer_bytes(p, seen)
            isbitstype(eltype(x)) && return 0
            total = 0
            for v in x
                total += device_buffer_bytes(v, seen)
            end
            return total
        elseif x isa Tuple
            total = 0
            for i in 1:length(x)
                total += device_buffer_bytes(x[i], seen)
            end
            return total
        end
        total = 0
        T = typeof(x)
        for i in 1:fieldcount(T)
            isdefined(x, i) && (total += device_buffer_bytes(getfield(x, i), seen))
        end
        return total
    end

    function gpu_memory_bytes(@nospecialize(buffers))
        seen = Base.IdSet()
        return (; particles = device_buffer_bytes(buffers.particles, seen),
            support = device_buffer_bytes(buffers.support, seen),
            cells = device_buffer_bytes(buffers.cells, seen),
            auxiliary = device_buffer_bytes(buffers.auxiliary, seen))
    end

    function cuda_pool_memory_line()
        CUDA.functional() || return "CUDA pool: unavailable (CUDA is not functional)"
        used = CUDA.used_memory()
        reserved = CUDA.cached_memory()
        free_vram = CUDA.free_memory()
        return @sprintf("CUDA pool: %.4f MiB used / %.4f MiB reserved (%.4f MiB free device VRAM)",
            used / 2.0^20, reserved / 2.0^20, free_vram / 2.0^20)
    end

    function output_pipeline_memory_line(@nospecialize(output_memory))
        return @sprintf("Output staging & buffer capacity: %.4f MiB pinned + %.4f MiB queue (up to %d frames) + %.4f MiB HDF5 writer buffer",
            output_memory.pinned_bytes / 2.0^20,
            output_memory.queue_bytes / 2.0^20,
            output_memory.queue_frames,
            output_memory.writer_bytes / 2.0^20)
    end

    function log_gpu_memory(logger::SimulationLogger, @nospecialize(buffers), particles::Integer; phase::AbstractString, @nospecialize(output_memory = nothing))
        bytes = gpu_memory_bytes(buffers)
        lines = String[
            "GPU live-buffer memory ($phase):",
            memory_usage_line("GPU particle arrays (state + reorder)", bytes.particles, particles),
            memory_usage_line("GPU support arrays", bytes.support, particles),
            memory_usage_line("GPU cell-list workspace", bytes.cells, particles),
            memory_usage_line("GPU auxiliary arrays (motion, reductions, step state, floating)", bytes.auxiliary, particles),
            memory_usage_line("GPU accounted buffers total", sum(bytes), particles),
            cuda_pool_memory_line(),
        ]
        output_memory === nothing || push!(lines, output_pipeline_memory_line(output_memory))
        push!(lines, "GPU memory scope: live array payload; shared arrays counted once. Excludes output/staging buffers, CUDA context/JIT/graphs, allocator reservations and allocation overhead; not process or peak VRAM.")
        emit_log_lines(logger.Logger, lines)
        return nothing
    end

    """
        LogSimulationDetails(logger, geometries, particles; sort_by=:GroupMarker)

    Print information about all geometries involved in the simulation and a
    summary of particle counts, precision and host particle-array payload.
    Shared array objects are counted once. The optional `sort_by` argument
    controls how the group marker statistics are ordered.
    """
    function LogSimulationDetails(SimLogger::SimulationLogger, @nospecialize(SimGeometry::AbstractVector), @nospecialize(SimParticles); sort_by::Symbol = :GroupMarker)
        Dimensions = length(eltype(SimParticles.Position))
        lines = String[]
        # Calculate the maximum lengths for alignment
        max_csv_len = maximum(length(isempty(geom.CSVFile) ? "generated particles" : geom.CSVFile)
                              for geom in SimGeometry) + 2
        max_group_marker_len = maximum(length(string(geom.GroupMarker)) for geom in SimGeometry) + 2
        max_type_len = maximum(length(string(geom.Type)) for geom in SimGeometry) + 2

        push!(lines, "Simulation SPHGeometry Details:")
        for geom in SimGeometry
            csv_file = isempty(geom.CSVFile) ? "generated particles" : geom.CSVFile
            group_marker = geom.GroupMarker
            particle_type = geom.Type
            motion = if geom.Motion === nothing "None" else string(geom.Motion) end

            formatted_csv_file = rpad(csv_file, max_csv_len)
            formatted_group_marker = rpad(string(group_marker), max_group_marker_len)
            formatted_type = rpad(string(particle_type), max_type_len)
            formatted_motion = motion  # No padding necessary if motion detail is to start immediately after type

            push!(lines, "Particle Source -> $formatted_csv_file, Group Marker -> $formatted_group_marker, Type -> $formatted_type, Motion -> $formatted_motion")
        end

        # Handling particle types and counts
        push!(lines, "Particle Types and Counts:")
        pt = SimParticles.Type
        type_counts = [(t, count(==(t), pt)) for t in unique(pt)]
        sort!(type_counts, by=x -> Int(x[1]))
        for (type, cnt) in type_counts
            formatted_type = rpad(string(type), max_type_len)
            formatted_count = lpad(string(cnt), 6)  # Right-aligned count for numerical clarity
            push!(lines, "Type $formatted_type: $formatted_count particles")
        end

        total_particles = length(pt)
        push!(lines, "Total number of particles: $total_particles")
        push!(lines, "Simulation dimensions: $Dimensions")
        push!(lines, "Particle precision: physics $(eltype(SimParticles.Density)); CPU positions $(eltype(eltype(SimParticles.Position)))")
        push!(lines, memory_usage_line("CPU particle arrays", host_particle_bytes(SimParticles), total_particles))
        push!(lines, "CPU particle memory scope: array payload only; excludes geometry inputs, output/staging buffers, array headers and unused capacity.")

        if sort_by == :GroupMarker
            push!(lines, "Group Markers and Counts (Sorted):")
            gm = SimParticles.GroupMarker
            marker_counts = sort([(marker, count(==(marker), gm)) for marker in unique(gm)])
            for (marker, cnt) in marker_counts
                formatted_marker = rpad(string(marker), max_group_marker_len)
                formatted_count = lpad(string(cnt), 6)
                push!(lines, "Marker $formatted_marker: $formatted_count particles")
            end
        end
        push!(lines, "")
        emit_log_lines(SimLogger.Logger, lines)
        return nothing
    end
    
    
    """
        InitializeLogger(logger, constants, metadata, kernel, viscosity,
                         densitydiffusion, SPHGeometry, particles;
                         gpu_buffers = nothing, output_memory = nothing)

    Log the configuration, CUDA toolchain and active device, particle counts,
    precision and CPU particle-array payload. `RunSimulation` supplies
    `gpu_buffers = (; particles, support, cells, auxiliary)` for an alias-aware
    device-buffer breakdown after allocation, before the first cell-list rebuild,
    and `output_memory = (; pinned_bytes, queue_bytes, queue_frames, writer_bytes)`
    for the host output staging/queue/writer capacity.
    Host-only callers may omit these buffers; GPU memory is then explicitly
    marked as unreported.
    """
    const _CACHED_JULIA_VERSIONINFO = Ref{String}("")
    const _CACHED_CUDA_VERSIONINFO = Ref{String}("")
    const _CACHED_CUDA_PKGVERSION = Ref{String}("")

    _is_precompiling() = ccall(:jl_generating_output, Cint, ()) != 0

    function _julia_versioninfo_string()
        _is_precompiling() && return "Julia $(VERSION)"
        s = _CACHED_JULIA_VERSIONINFO[]
        if isempty(s)
            s = sprint(InteractiveUtils.versioninfo)
            _CACHED_JULIA_VERSIONINFO[] = s
        end
        return s
    end

    function _cuda_versioninfo_string()
        _is_precompiling() && return "CUDA information: (precompile)"
        s = _CACHED_CUDA_VERSIONINFO[]
        if isempty(s)
            s = "CUDA information:\n$(sprint(CUDA.versioninfo))"
            _CACHED_CUDA_VERSIONINFO[] = s
        end
        return s
    end

    function _cuda_pkgversion_string()
        _is_precompiling() && return "precompile"
        s = _CACHED_CUDA_PKGVERSION[]
        if isempty(s)
            s = string(pkgversion(CUDA))
            _CACHED_CUDA_PKGVERSION[] = s
        end
        return s
    end

    function InitializeLogger(SimLogger::SimulationLogger, @nospecialize(SimConstants), @nospecialize(SimMetaData), @nospecialize(SimKernel), @nospecialize(SimViscosity), @nospecialize(SimDensityDiffusion), @nospecialize(SimGeometry), @nospecialize(SimParticles); @nospecialize(gpu_buffers = nothing), @nospecialize(output_memory = nothing))
        lines = String[
            _julia_versioninfo_string(),
            "Julia threads: $(Threads.nthreads())",
        ]
        if CUDA.functional()
            push!(lines, _cuda_versioninfo_string())
            dev = CUDA.device()
            push!(lines, "GPU: $(CUDA.name(dev)), compute capability $(CUDA.capability(dev)), " *
                  "$(CUDA.totalmem(dev)) bytes total VRAM, CUDA.jl $(_cuda_pkgversion_string())")
            push!(lines, "GPU float type: $(eltype(SimParticles.Density))")
            push!(lines, "GPU position type: $(position_float_type(SimMetaData))")
        else
            push!(lines, "CUDA information: unavailable (CUDA is not functional)")
        end
        push!(lines, string(SimConstants))
        push!(lines, string(SimMetaData))
        push!(lines, string(SimKernel))
        push!(lines, string(SimViscosity))
        push!(lines, string(SimDensityDiffusion))
        push!(lines, "Logger Start Time: " * SimLogger.CurrentDataStr)
        emit_log_lines(SimLogger.Logger, lines)

        LogSimulationDetails(SimLogger, SimGeometry, SimParticles)

        if gpu_buffers === nothing
            emit_log_lines(SimLogger.Logger, String["GPU buffer memory: not reported (device buffers not supplied)"])
        else
            log_gpu_memory(SimLogger, gpu_buffers, length(SimParticles);
                phase = "startup, before first cell-list rebuild", output_memory)
        end

        emit_log_lines(SimLogger.Logger, String[SimLogger.ValuesToPrint, SimLogger.ValuesToPrintC])
        return nothing
    end


    function _pcg_step_suffix(@nospecialize(pcg))
        pcg === nothing && return ""
        mean_it = Float64(pcg.mean_iterations)
        mean_str = isfinite(mean_it) ? @sprintf("%.2f", mean_it) : "n/a"
        max_res = Float64(pcg.max_residual)
        res_str = isfinite(max_res) ? @sprintf("%.3e", max_res) : "n/a"
        fs = Int(pcg.free_surface_particles)
        return " | PCG mean_iter=$(mean_str), max_res=$(res_str), free_surface=$(fs)"
    end

    """
        pcg_summary_line(pcg) -> String

    Format a single-line run-wide ISPH PCG telemetry summary from a telemetry
    named tuple (`solves`, `total_iterations`, `mean_iterations`,
    `max_residual`, `free_surface_particles`, `mean_free_surface_particles`,
    `max_free_surface_particles`).
    """
    function pcg_summary_line(@nospecialize(pcg))
        solves = Int(pcg.solves)
        total_it = Int(pcg.total_iterations)
        mean_it = Float64(pcg.mean_iterations)
        mean_str = isfinite(mean_it) ? @sprintf("%.2f", mean_it) : "n/a"
        max_res = Float64(pcg.max_residual)
        res_str = isfinite(max_res) ? @sprintf("%.3e", max_res) : "n/a"
        fs_last = Int(pcg.free_surface_particles)
        fs_mean = Float64(pcg.mean_free_surface_particles)
        fs_mean_str = isfinite(fs_mean) ? @sprintf("%.1f", fs_mean) : "n/a"
        fs_max = Int(pcg.max_free_surface_particles)
        return "ISPH PCG telemetry: $(solves) solves, mean $(mean_str) iters/solve ($(total_it) total), max residual = $(res_str), free-surface particles = $(fs_last) (mean $(fs_mean_str), max $(fs_max))"
    end

    """
        step_log_line(SimLogger, SimMetaData, HourGlass; pcg = nothing) -> String

    The log line of one output ("Part_0001 ..."), formatted from the current
    meta data and elapsed wall time from the run's monotonic clock. Formatting is separate from the
    emission (`log_line`). Progress is emitted by the simulation thread while
    the values belong to the current frame, independently of disk output.
    When `pcg` is supplied (ISPH runs), interval PCG telemetry (mean iterations,
    max residual, free-surface particle count) is appended.
    """
    function step_log_line(SimLogger::SimulationLogger, @nospecialize(SimMetaData), HourGlass; @nospecialize(pcg = nothing))
        output_counter           = Int(SimMetaData.OutputIterationCounter)
        total_time               = Float64(SimMetaData.TotalTime)
        iteration                = Int(SimMetaData.Iteration)
        last_steps               = Int(SimMetaData.StepsTakenForLastOutput)
        sim_time                 = Float64(SimMetaData.SimulationTime)

        PartNumber               = "Part_" * lpad(output_counter, 4, "0")
        PartTime                 = @sprintf("%-.6f", total_time)
        PartTotalSteps           = string(iteration)
        CurrentSteps             = string(iteration - last_steps)

        elapsed_time_            = elapsed_wall_time(SimLogger)
        TimeUptillNow            = @sprintf("%-.3f", elapsed_time_)
        physical_progress        = total_time - SimLogger.clock.initial_time
        time_per_physical_second = physical_progress > 0 ? elapsed_time_ / physical_progress : NaN
        TimePerPhysicalSecond    = isfinite(time_per_physical_second) ?
                                   @sprintf("%-.2f", time_per_physical_second) : missing

        SecondsToFinish          = max(0.0, sim_time - total_time) * time_per_physical_second
        if !isfinite(SecondsToFinish)
            ExpectedFinishTimeString = missing
        else
            ExpectedFinishTime       = now() + Second(ceil(Int, SecondsToFinish))
            ExpectedFinishTimeString = Dates.format(ExpectedFinishTime, _LOG_DATE_FORMAT)
        end

        base = Printf.format(
            SimLogger.Format,
            PartNumber,
            PartTime,
            PartTotalSteps,
            CurrentSteps,
            TimeUptillNow,
            TimePerPhysicalSecond,
            ExpectedFinishTimeString,
        )
        return pcg === nothing ? base : base * _pcg_step_suffix(pcg)
    end

    """
        log_line(SimLogger, line)

    Emit a preformatted line and flush the file and optional console output.
    """
    function log_line(SimLogger, line::AbstractString)
        with_logger(SimLogger.Logger) do
            @info line
        end
        flush(SimLogger.LoggerIo)
        return nothing
    end

    """
        LogStep(SimLogger, SimMetaData, HourGlass; pcg = nothing)

    Format and emit the log line of the current output (see `step_log_line`).
    """
    LogStep(SimLogger::SimulationLogger, @nospecialize(SimMetaData), HourGlass; @nospecialize(pcg = nothing)) =
        log_line(SimLogger, step_log_line(SimLogger, SimMetaData, HourGlass; pcg))
    

    """
        LogFinal(logger, timer; status="finished", pcg=nothing)

    Print the simulation status, elapsed wall time and collected [`TimerOutput`]
    information when output is finalized.
    """
    function LogFinal(SimLogger, HourGlass; status::String = "finished", @nospecialize(pcg = nothing))
        elapsed = elapsed_wall_time(SimLogger)
        with_logger(SimLogger.Logger) do
            pcg === nothing || @info pcg_summary_line(pcg)
            # Get the current date and time
            current_time = now()
            # Format the current date and time
            formatted_time = "\n Simulation $(status) at: " *
                             Dates.format(current_time, "dd-mm-yyyy HH:MM:SS")

            @info formatted_time
            @info "\n Simulation took " * @sprintf("%-.2f", elapsed) * "[s]"
            show(SimLogger.LoggerIo, HourGlass)
        end
    end

end
