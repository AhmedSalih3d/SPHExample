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
    using StructArrays: components

    using ..SimulationGeometry

    export SimulationLogger, generate_format_string, InitializeLogger, LogSimulationDetails, LogStep, LogFinal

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
        ValuesToPrint::String        # header line describing logged values
        ValuesToPrintC::String       # separator line below the header
        CurrentDate::DateTime        # start time of the simulation
        CurrentDataStr::String       # preformatted start time string
        ToConsole::Bool              # whether log output is echoed to REPL


        function SimulationLogger(SaveLocation::String; filename="SimulationOutput.log", to_console::Bool=false)
            io_logger = open(joinpath(SaveLocation, filename), "w")
            file_logger = FormatLogger(io_logger) do io, args
                println(io, args.message)
            end
            logger = if to_console
                console_logger = FormatLogger(stdout) do io, args
                    println(io, args.message)
                end
                TeeLogger(file_logger, console_logger)
            else
                file_logger
            end

            values        = ("PART [-]", "PartTime [s]", "TotalSteps [-] ", "Steps  [-] ", "Run Time [s]", "Time/Sec [-]", "Remaining Time [Date]")
            values_eq     = map(x -> repeat("=", length(x)), values)
            format_string = generate_format_string(values)

            fmt = Printf.Format(format_string)
            ValuesToPrint  = Printf.format(fmt, values...)
            ValuesToPrintC = Printf.format(fmt, values_eq...)

            # This should not be hardcoded here.
            CurrentDate    = now()
            CurrentDataStr = Dates.format(CurrentDate, "dd-mm-yyyy HH:MM:SS")

            new(io_logger, logger, format_string, ValuesToPrint, ValuesToPrintC, CurrentDate, CurrentDataStr, to_console)
        end
    end

    function emit_log_lines(logger::AbstractLogger, lines::Vector{String})
        with_logger(logger) do
            for line in lines
                @info line
            end
        end
        return nothing
    end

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
        max_csv_len = maximum(length(geom.CSVFile) for geom in SimGeometry) + 2
        max_group_marker_len = maximum(length(string(geom.GroupMarker)) for geom in SimGeometry) + 2
        max_type_len = maximum(length(string(geom.Type)) for geom in SimGeometry) + 2

        push!(lines, "Simulation Geometry Details:")
        for geom in SimGeometry
            csv_file = geom.CSVFile
            group_marker = geom.GroupMarker
            particle_type = geom.Type
            motion = if geom.Motion === nothing "None" else string(geom.Motion) end

            formatted_csv_file = rpad(csv_file, max_csv_len)
            formatted_group_marker = rpad(string(group_marker), max_group_marker_len)
            formatted_type = rpad(string(particle_type), max_type_len)
            formatted_motion = motion

            push!(lines, "CSV File -> $formatted_csv_file, Group Marker -> $formatted_group_marker, Type -> $formatted_type, Motion -> $formatted_motion")
        end

        push!(lines, "Particle Types and Counts:")
        pt = SimParticles.Type
        type_counts = [(t, count(==(t), pt)) for t in unique(pt)]
        sort!(type_counts, by=x -> Int(x[1]))
        for (type, cnt) in type_counts
            formatted_type = rpad(string(type), max_type_len)
            formatted_count = lpad(string(cnt), 6)
            push!(lines, "Type $formatted_type: $formatted_count particles")
        end

        total_particles = length(pt)
        push!(lines, "Total number of particles: $total_particles")
        push!(lines, "Simulation dimensions: $Dimensions")
        push!(lines, "Particle precision: physics $(eltype(SimParticles.Density)); CPU positions $(eltype(eltype(SimParticles.Position)))")
        push!(lines, memory_usage_line("CPU particle arrays", host_particle_bytes(SimParticles), total_particles))
        push!(lines, "CPU particle memory scope: array payload only; excludes geometry inputs, support/threaded/sorting arrays, output buffers, array headers and unused capacity.")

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
                         densitydiffusion, geometry, particles)

    Write a short summary of the simulation configuration to the log file and
    store the start time. This is typically called once before the time stepping
    loop begins.
    """
    function InitializeLogger(SimLogger::SimulationLogger, @nospecialize(SimConstants), @nospecialize(SimMetaData), @nospecialize(SimKernel), @nospecialize(SimViscosity), @nospecialize(SimDensityDiffusion), @nospecialize(SimGeometry), @nospecialize(SimParticles))
        lines = String[
            sprint(InteractiveUtils.versioninfo),
            "Julia threads: $(Threads.nthreads())",
            string(SimConstants),
            string(SimMetaData),
            string(SimKernel),
            string(SimViscosity),
            string(SimDensityDiffusion),
            "Logger Start Time: " * SimLogger.CurrentDataStr,
        ]
        emit_log_lines(SimLogger.Logger, lines)
        LogSimulationDetails(SimLogger, SimGeometry, SimParticles)
        emit_log_lines(SimLogger.Logger, String[SimLogger.ValuesToPrint, SimLogger.ValuesToPrintC])
        return nothing
    end


    """
        LogStep(logger, metadata, timer)

    Record information about the current iteration such as physical time,
    wall-clock time and an estimate of the remaining run time.
    """
    function LogStep(SimLogger, SimMetaData, HourGlass)
        with_logger(SimLogger.Logger) do
            PartNumber               = "Part_" * lpad(SimMetaData.OutputIterationCounter, 4, "0")
            PartTime                 = string(@sprintf("%-.6f", SimMetaData.TotalTime))
            PartTotalSteps           = string(SimMetaData.Iteration)
            CurrentSteps             = string(SimMetaData.Iteration - SimMetaData.StepsTakenForLastOutput)
    
            elapsed_time_            = TimerOutputs.tottime(HourGlass) / 1e9
            TimeUptillNow            = string(@sprintf("%-.3f", elapsed_time_))
            TimePerPhysicalSecond    = string(@sprintf("%-.2f", elapsed_time_ / SimMetaData.TotalTime))
    
            SecondsToFinish          = (SimMetaData.SimulationTime - SimMetaData.TotalTime) * (elapsed_time_ / SimMetaData.TotalTime)
            if isnan(SecondsToFinish)
                SecondsToFinish = 0.0
                ExpectedFinishTime       = now() + Second(ceil(Int, SecondsToFinish))
                ExpectedFinishTimeString = missing
            else
                ExpectedFinishTime       = now() + Second(ceil(Int, SecondsToFinish))
                ExpectedFinishTimeString = Dates.format(ExpectedFinishTime, "dd-mm-yyyy HH:MM:SS")
            end
            
            formatted_line = Printf.format(
                Printf.Format(SimLogger.FormatStr),
                PartNumber,
                PartTime,
                PartTotalSteps,
                CurrentSteps,
                TimeUptillNow,
                TimePerPhysicalSecond,
                ExpectedFinishTimeString,
            )
            @info formatted_line
        end
    end
    

    """
        LogFinal(logger, timer)

    Called once the simulation loop ends. Prints total run time and a summary of
    the collected [`TimerOutput`] information.
    """
    function LogFinal(SimLogger, HourGlass)
        with_logger(SimLogger.Logger) do
            # Get the current date and time
            current_time = now()
            # Format the current date and time
            formatted_time = "\n Simulation finished at: " * Dates.format(current_time, "dd-mm-yyyy HH:MM:SS")

            @info formatted_time
            @info "\n Simulation took " * @sprintf("%-.2f", TimerOutputs.tottime(HourGlass)/1e9) * "[s]"
            show(SimLogger.LoggerIo, HourGlass,sortby=:name)
            @info "\n Sorted by time \n"
            show(SimLogger.LoggerIo, HourGlass)
        end
    end

end
