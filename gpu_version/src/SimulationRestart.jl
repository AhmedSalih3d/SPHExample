module SimulationRestart

Base.Experimental.@optlevel 1

using HDF5
using StaticArrays
using StructArrays

using ..SimulationGeometry: ParticleType
using ..SimulationMetaDataConfiguration: SimulationMetaData
using ..SimulationConstantsConfiguration: SimulationConstants
using ..SPHKernels: SPHKernelInstance
using ..SPHViscosityModels: SPHViscosity
using ..SPHDensityDiffusionModels: SPHDensityDiffusion
using ..SimulationResults: SimulationResult

export RestartCheckpoint,
       extract_base_parameters,
       capture_restart_checkpoint,
       save_restart_checkpoint,
       load_restart_checkpoint,
       validate_restart_parameters,
       prepare_restart!

"""
    RestartCheckpoint

Snapshot of a physical SPH simulation state at a specific time-step, together
with the canonical base parameters of the initial simulation. A checkpoint can
be created at any time-step via [`capture_restart_checkpoint`](@ref), saved and
reloaded with [`save_restart_checkpoint`](@ref) and
[`load_restart_checkpoint`](@ref) (which also reads any saved frame from a
single-file `.vtkhdf` output), and passed to `RunSimulation(; SimRestart = ...)`.
"""
struct RestartCheckpoint
    time::Float64
    iteration::Int
    timestep::Float64
    base_parameters::NamedTuple
    particles::NamedTuple
    floating::Any
end

function extract_base_parameters(;
    SimMetaData::SimulationMetaData,
    SimConstants::SimulationConstants,
    SimKernel::SPHKernelInstance,
    SimViscosity::SPHViscosity,
    SimDensityDiffusion::SPHDensityDiffusion,
    SimTimeStepping,
    particle_count::Integer,
)
    Dimensions, FloatType, SMode, _KMode, BMode, _LMode = typeof(SimMetaData).parameters
    return (
        dimensions = Int(Dimensions),
        float_type = string(FloatType),
        shifting_mode = string(SMode),
        boundary_mode = string(BMode),
        constants = (
            ρ₀ = Float64(SimConstants.ρ₀),
            dx = Float64(SimConstants.dx),
            m₀ = Float64(SimConstants.m₀),
            g = Float64(SimConstants.g),
            c₀ = Float64(SimConstants.c₀),
            γ = Float64(SimConstants.γ),
            δᵩ = Float64(SimConstants.δᵩ),
            CFL = Float64(SimConstants.CFL),
            BackgroundPressure = Float64(SimConstants.BackgroundPressure),
        ),
        kernel_type = string(typeof(SimKernel.kernel)),
        kernel_h = Float64(SimKernel.h),
        kernel_H = Float64(SimKernel.H),
        viscosity = repr(SimViscosity),
        density_diffusion = repr(SimDensityDiffusion),
        time_stepping = string(typeof(SimTimeStepping)),
        periodicity = repr(SimMetaData.Periodicity),
        particle_count = Int(particle_count),
    )
end

function _copy_particle_snapshot(SimParticles::StructArray)
    fields = Dict{Symbol, Any}()
    for name in (:Position, :Velocity, :Density, :Pressure, :ID, :Type, :GroupMarker,
                 :GhostPoints, :GhostNormals, :Acceleration, :dρdt)
        if hasproperty(SimParticles, name)
            arr = getproperty(SimParticles, name)
            isempty(arr) && continue
            fields[name] = copy(arr)
        end
    end
    keys_ordered = Tuple(sort!(collect(keys(fields))))
    vals_ordered = Tuple(fields[k] for k in keys_ordered)
    return NamedTuple{keys_ordered}(vals_ordered)
end

"""
    capture_restart_checkpoint(; SimParticles, SimMetaData, SimConstants, SimKernel,
                               SimViscosity, SimDensityDiffusion, SimTimeStepping,
                               time = SimMetaData.TotalTime,
                               iteration = SimMetaData.Iteration,
                               timestep = SimMetaData.CurrentTimeStep,
                               floating = nothing) -> RestartCheckpoint

Capture an in-memory [`RestartCheckpoint`](@ref) from the current host particle
state and simulation metadata at any time-step.
"""
function capture_restart_checkpoint(;
    SimParticles::StructArray,
    SimMetaData::SimulationMetaData,
    SimConstants::SimulationConstants,
    SimKernel::SPHKernelInstance,
    SimViscosity::SPHViscosity,
    SimDensityDiffusion::SPHDensityDiffusion,
    SimTimeStepping,
    time::Real = SimMetaData.TotalTime,
    iteration::Integer = SimMetaData.Iteration,
    timestep::Real = SimMetaData.CurrentTimeStep,
    floating = nothing,
)
    base_params = extract_base_parameters(;
        SimMetaData, SimConstants, SimKernel, SimViscosity,
        SimDensityDiffusion, SimTimeStepping,
        particle_count = length(SimParticles),
    )
    particles = _copy_particle_snapshot(SimParticles)
    return RestartCheckpoint(
        Float64(time),
        Int(iteration),
        Float64(timestep),
        base_params,
        particles,
        floating === nothing ? nothing : deepcopy(floating),
    )
end

"""
    capture_restart_checkpoint(result::SimulationResult; SimMetaData, SimConstants,
                               SimKernel, SimViscosity, SimDensityDiffusion,
                               SimTimeStepping) -> RestartCheckpoint

Capture a [`RestartCheckpoint`](@ref) from the final state of a completed or
interrupted [`SimulationResult`](@ref).
"""
function capture_restart_checkpoint(
    result::SimulationResult;
    SimMetaData::SimulationMetaData,
    SimConstants::SimulationConstants,
    SimKernel::SPHKernelInstance,
    SimViscosity::SPHViscosity,
    SimDensityDiffusion::SPHDensityDiffusion,
    SimTimeStepping,
)
    fs = result.final_state
    return capture_restart_checkpoint(;
        SimParticles = fs.particles,
        SimMetaData, SimConstants, SimKernel, SimViscosity,
        SimDensityDiffusion, SimTimeStepping,
        time = fs.time,
        iteration = fs.iteration,
        timestep = fs.timestep,
        floating = fs.floating,
    )
end

function _svector_to_matrix(v::AbstractVector{SVector{D, T}}) where {D, T}
    n = length(v)
    m = Matrix{T}(undef, D, n)
    @inbounds for i in 1:n
        s = v[i]
        for d in 1:D
            m[d, i] = s[d]
        end
    end
    return m
end

function _matrix_to_svector(m::AbstractMatrix{T}, ::Val{D}) where {D, T}
    n = size(m, 2)
    v = Vector{SVector{D, T}}(undef, n)
    @inbounds for i in 1:n
        v[i] = SVector{D, T}(ntuple(d -> m[d, i], Val(D)))
    end
    return v
end

"""
    save_restart_checkpoint(filepath::AbstractString, checkpoint::RestartCheckpoint) -> String
    save_restart_checkpoint(filepath::AbstractString; kwargs...) -> String

Save a [`RestartCheckpoint`](@ref) to an HDF5 file so the simulation can be
restarted later from the saved time-step.
"""
function save_restart_checkpoint(filepath::AbstractString, checkpoint::RestartCheckpoint)
    dir = dirname(String(filepath))
    !isempty(dir) && mkpath(dir)
    HDF5.h5open(String(filepath), "w") do file
        root = HDF5.create_group(file, "SPHRestart")
        HDF5.attributes(root)["format_version"] = Int32(1)
        HDF5.attributes(root)["time"] = Float64(checkpoint.time)
        HDF5.attributes(root)["iteration"] = Int64(checkpoint.iteration)
        HDF5.attributes(root)["timestep"] = Float64(checkpoint.timestep)

        bp_grp = HDF5.create_group(root, "BaseParameters")
        bp = checkpoint.base_parameters
        HDF5.attributes(bp_grp)["dimensions"] = Int32(bp.dimensions)
        HDF5.attributes(bp_grp)["float_type"] = String(bp.float_type)
        HDF5.attributes(bp_grp)["shifting_mode"] = String(bp.shifting_mode)
        HDF5.attributes(bp_grp)["boundary_mode"] = String(bp.boundary_mode)
        HDF5.attributes(bp_grp)["kernel_type"] = String(bp.kernel_type)
        HDF5.attributes(bp_grp)["kernel_h"] = Float64(bp.kernel_h)
        HDF5.attributes(bp_grp)["kernel_H"] = Float64(bp.kernel_H)
        HDF5.attributes(bp_grp)["viscosity"] = String(bp.viscosity)
        HDF5.attributes(bp_grp)["density_diffusion"] = String(bp.density_diffusion)
        HDF5.attributes(bp_grp)["time_stepping"] = String(bp.time_stepping)
        HDF5.attributes(bp_grp)["periodicity"] = String(bp.periodicity)
        HDF5.attributes(bp_grp)["particle_count"] = Int64(bp.particle_count)

        c = bp.constants
        HDF5.attributes(bp_grp)["const_rho0"] = Float64(c.ρ₀)
        HDF5.attributes(bp_grp)["const_dx"] = Float64(c.dx)
        HDF5.attributes(bp_grp)["const_m0"] = Float64(c.m₀)
        HDF5.attributes(bp_grp)["const_g"] = Float64(c.g)
        HDF5.attributes(bp_grp)["const_c0"] = Float64(c.c₀)
        HDF5.attributes(bp_grp)["const_gamma"] = Float64(c.γ)
        HDF5.attributes(bp_grp)["const_delta_phi"] = Float64(c.δᵩ)
        HDF5.attributes(bp_grp)["const_CFL"] = Float64(c.CFL)
        HDF5.attributes(bp_grp)["const_BackgroundPressure"] = Float64(c.BackgroundPressure)

        p_grp = HDF5.create_group(root, "Particles")
        for (name, arr) in pairs(checkpoint.particles)
            key = String(name)
            if eltype(arr) <: SVector
                p_grp[key] = _svector_to_matrix(arr)
            elseif eltype(arr) === ParticleType
                p_grp[key] = Int8.(arr)
            else
                p_grp[key] = arr
            end
        end
        if checkpoint.floating !== nothing
            body_grp = HDF5.create_group(root, "Floating")
            for (name, arr) in pairs(checkpoint.floating)
                body_grp[String(name)] = eltype(arr) <: SVector ? _svector_to_matrix(arr) : arr
            end
        end
    end
    return String(filepath)
end

function save_restart_checkpoint(filepath::AbstractString; kwargs...)
    ckpt = capture_restart_checkpoint(; kwargs...)
    return save_restart_checkpoint(filepath, ckpt)
end

function _load_sph_restart_group(root::HDF5.Group)
    time = Float64(HDF5.read(HDF5.attributes(root)["time"]))
    iteration = Int(HDF5.read(HDF5.attributes(root)["iteration"]))
    timestep = Float64(HDF5.read(HDF5.attributes(root)["timestep"]))

    bp_grp = root["BaseParameters"]
    attrs = HDF5.attributes(bp_grp)
    dims = Int(HDF5.read(attrs["dimensions"]))
    base_params = (
        dimensions = dims,
        float_type = String(HDF5.read(attrs["float_type"])),
        shifting_mode = String(HDF5.read(attrs["shifting_mode"])),
        boundary_mode = String(HDF5.read(attrs["boundary_mode"])),
        constants = (
            ρ₀ = Float64(HDF5.read(attrs["const_rho0"])),
            dx = Float64(HDF5.read(attrs["const_dx"])),
            m₀ = Float64(HDF5.read(attrs["const_m0"])),
            g = Float64(HDF5.read(attrs["const_g"])),
            c₀ = Float64(HDF5.read(attrs["const_c0"])),
            γ = Float64(HDF5.read(attrs["const_gamma"])),
            δᵩ = Float64(HDF5.read(attrs["const_delta_phi"])),
            CFL = Float64(HDF5.read(attrs["const_CFL"])),
            BackgroundPressure = Float64(HDF5.read(attrs["const_BackgroundPressure"])),
        ),
        kernel_type = String(HDF5.read(attrs["kernel_type"])),
        kernel_h = Float64(HDF5.read(attrs["kernel_h"])),
        kernel_H = Float64(HDF5.read(attrs["kernel_H"])),
        viscosity = String(HDF5.read(attrs["viscosity"])),
        density_diffusion = String(HDF5.read(attrs["density_diffusion"])),
        time_stepping = String(HDF5.read(attrs["time_stepping"])),
        periodicity = String(HDF5.read(attrs["periodicity"])),
        particle_count = Int(HDF5.read(attrs["particle_count"])),
    )

    p_grp = root["Particles"]
    fields = Dict{Symbol, Any}()
    for key in keys(p_grp)
        sym = Symbol(key)
        raw = HDF5.read(p_grp[key])
        if raw isa AbstractMatrix
            fields[sym] = _matrix_to_svector(raw, Val(dims))
        elseif sym === :Type
            fields[sym] = ParticleType.(raw)
        else
            fields[sym] = raw
        end
    end
    keys_ordered = Tuple(sort!(collect(keys(fields))))
    vals_ordered = Tuple(fields[k] for k in keys_ordered)
    particles = NamedTuple{keys_ordered}(vals_ordered)
    floating = if haskey(root, "Floating")
        body_grp = root["Floating"]
        names = Tuple(Symbol.(keys(body_grp)))
        NamedTuple{names}(map(names) do name
            raw = HDF5.read(body_grp[String(name)])
            raw isa AbstractMatrix ? _matrix_to_svector(raw, Val(size(raw, 1))) : raw
        end)
    else
        nothing
    end
    return RestartCheckpoint(time, iteration, timestep, base_params, particles, floating)
end

function _load_vtkhdf_restart(file::HDF5.File; step::Union{Nothing, Int} = nothing, time::Union{Nothing, Real} = nothing)
    vtk = file["VTKHDF"]
    # Support both single-block PolyData and MultiBlockDataset ("Particles" block).
    root = haskey(vtk, "Points") ? vtk : vtk["Particles"]
    steps_grp = root["Steps"]
    times = Float64.(HDF5.read(steps_grp["Values"]))
    nsteps = length(times)
    nsteps > 0 || throw(ArgumentError("VTKHDF file contains no saved time-steps."))

    idx = if step !== nothing
        1 <= step <= nsteps || throw(ArgumentError("Requested step $step is out of range 1:$nsteps."))
        step
    elseif time !== nothing
        argmin(abs.(times .- Float64(time)))
    else
        nsteps
    end

    selected_time = times[idx]
    npts_arr = HDF5.read(root["NumberOfPoints"])
    offsets_arr = HDF5.read(steps_grp["PointOffsets"])
    npts = Int(npts_arr[idx])
    offset = Int(offsets_arr[idx])
    rng = (offset + 1):(offset + npts)

    pts_3d = root["Points"][:, rng]
    pd = root["PointData"]

    # Infer dimensions from z-coordinate variation if not otherwise known.
    # Callers restoring into 2D/3D SimParticles will slice to SimMetaData's Dimensions.
    is_3d = any(!iszero, @view pts_3d[3, :])
    dims = is_3d ? 3 : 2
    pos = _matrix_to_svector(pts_3d[1:dims, :], Val(dims))

    fields = Dict{Symbol, Any}(:Position => pos)
    for (name, sym) in (("Velocity", :Velocity), ("Density", :Density), ("Pressure", :Pressure),
                        ("ID", :ID), ("Type", :Type), ("GroupMarker", :GroupMarker),
                        ("GhostPoints", :GhostPoints), ("GhostNormals", :GhostNormals))
        haskey(pd, name) || continue
        ds = pd[name]
        if ndims(ds) == 2
            raw = ds[:, rng]
            fields[sym] = _matrix_to_svector(raw[1:dims, :], Val(dims))
        else
            raw = ds[rng]
            fields[sym] = sym === :Type ? ParticleType.(raw) : raw
        end
    end

    float_type_str = haskey(fields, :Density) ? string(eltype(fields[:Density])) :
                     haskey(fields, :Pressure) ? string(eltype(fields[:Pressure])) : nothing
    base_params = (
        dimensions = nothing,
        float_type = float_type_str,
        shifting_mode = nothing,
        boundary_mode = nothing,
        constants = nothing,
        kernel_type = nothing,
        kernel_h = nothing,
        kernel_H = nothing,
        viscosity = nothing,
        density_diffusion = nothing,
        time_stepping = nothing,
        periodicity = nothing,
        particle_count = npts,
    )
    keys_ordered = Tuple(sort!(collect(keys(fields))))
    vals_ordered = Tuple(fields[k] for k in keys_ordered)
    particles = NamedTuple{keys_ordered}(vals_ordered)
    return RestartCheckpoint(selected_time, 0, 0.0, base_params, particles, nothing)
end

"""
    load_restart_checkpoint(filepath::AbstractString;
                            step::Union{Nothing, Int} = nothing,
                            time::Union{Nothing, Real} = nothing) -> RestartCheckpoint

Load a [`RestartCheckpoint`](@ref) from a checkpoint HDF5 file created by
[`save_restart_checkpoint`](@ref), or from any saved frame in a single-file
`.vtkhdf` simulation output (selecting by 1-based `step` index, nearest `time`,
or defaulting to the last saved frame).
"""
function load_restart_checkpoint(filepath::AbstractString;
    step::Union{Nothing, Int} = nothing,
    time::Union{Nothing, Real} = nothing,
)
    isfile(filepath) || throw(ArgumentError("Restart file not found: $filepath"))
    return HDF5.h5open(String(filepath), "r") do file
        if haskey(file, "SPHRestart")
            return _load_sph_restart_group(file["SPHRestart"])
        elseif haskey(file, "VTKHDF")
            return _load_vtkhdf_restart(file; step, time)
        else
            throw(ArgumentError("Unrecognized restart file format in $filepath (expected SPHRestart or VTKHDF group)."))
        end
    end
end

"""
    validate_restart_parameters(checkpoint::RestartCheckpoint;
                                SimMetaData, SimConstants, SimKernel,
                                SimViscosity, SimDensityDiffusion,
                                SimTimeStepping, SimParticles = nothing)

Verify that the restarted simulation uses the same base parameters as the
initial simulation recorded in `checkpoint`. Throws an `ArgumentError` listing
every mismatched parameter.
"""
function validate_restart_parameters(
    checkpoint::RestartCheckpoint;
    SimMetaData::SimulationMetaData,
    SimConstants::SimulationConstants,
    SimKernel::SPHKernelInstance,
    SimViscosity::SPHViscosity,
    SimDensityDiffusion::SPHDensityDiffusion,
    SimTimeStepping,
    SimParticles = nothing,
)
    npts = SimParticles === nothing ? checkpoint.base_parameters.particle_count : length(SimParticles)
    current = extract_base_parameters(;
        SimMetaData, SimConstants, SimKernel, SimViscosity,
        SimDensityDiffusion, SimTimeStepping,
        particle_count = npts,
    )
    saved = checkpoint.base_parameters
    mismatches = String[]

    for field in (:dimensions, :float_type, :shifting_mode, :boundary_mode,
                  :kernel_type, :viscosity, :density_diffusion,
                  :time_stepping, :periodicity, :particle_count)
        sv = getproperty(saved, field)
        sv === nothing && continue
        cv = getproperty(current, field)
        if sv != cv
            push!(mismatches, "$field: initial=$sv, restarted=$cv")
        end
    end

    for field in (:kernel_h, :kernel_H)
        sv = getproperty(saved, field)
        sv === nothing && continue
        cv = getproperty(current, field)
        if !isapprox(sv, cv; rtol = 1e-6, atol = 1e-12)
            push!(mismatches, "$field: initial=$sv, restarted=$cv")
        end
    end

    if saved.constants !== nothing
        for field in keys(current.constants)
            sv = getproperty(saved.constants, field)
            cv = getproperty(current.constants, field)
            if !isapprox(sv, cv; rtol = 1e-6, atol = 1e-12)
                push!(mismatches, "SimConstants.$field: initial=$sv, restarted=$cv")
            end
        end
    end

    isempty(mismatches) || throw(ArgumentError(
        "Restart base parameters do not match the initial simulation:\n  - " *
        join(mismatches, "\n  - ")
    ))
    return nothing
end

function _restore_svector_field!(dst::AbstractVector{SVector{D, TD}}, src::AbstractVector{SVector{DS, TS}}) where {D, TD, DS, TS}
    length(dst) == length(src) || throw(DimensionMismatch("Particle count mismatch: expected $(length(dst)), got $(length(src))"))
    @inbounds for i in eachindex(dst, src)
        s = src[i]
        dst[i] = SVector{D, TD}(ntuple(d -> d <= DS ? TD(s[d]) : zero(TD), Val(D)))
    end
    return dst
end

"""
    prepare_restart!(SimParticles, SimMetaData, checkpoint::RestartCheckpoint;
                     SimConstants, SimKernel, SimViscosity,
                     SimDensityDiffusion, SimTimeStepping) -> RestartCheckpoint

Validate base parameters, restore particle state into `SimParticles`, and
update `SimMetaData` (`TotalTime`, `Iteration`, `CurrentTimeStep`) so that
`RunSimulation` continues from `checkpoint.time`.
"""
function prepare_restart!(
    SimParticles::StructArray,
    SimMetaData::SimulationMetaData,
    checkpoint::RestartCheckpoint;
    SimConstants::SimulationConstants,
    SimKernel::SPHKernelInstance,
    SimViscosity::SPHViscosity,
    SimDensityDiffusion::SPHDensityDiffusion,
    SimTimeStepping,
)
    validate_restart_parameters(checkpoint;
        SimMetaData, SimConstants, SimKernel, SimViscosity,
        SimDensityDiffusion, SimTimeStepping, SimParticles,
    )
    SimMetaData.SimulationTime >= checkpoint.time || throw(ArgumentError(
        "Restart SimulationTime ($(SimMetaData.SimulationTime)) must be >= checkpoint time ($(checkpoint.time))."
    ))

    p = checkpoint.particles
    for name in (:Position, :Velocity, :GhostPoints, :GhostNormals, :Acceleration)
        hasproperty(p, name) && hasproperty(SimParticles, name) || continue
        dst = getproperty(SimParticles, name)
        src = getproperty(p, name)
        isempty(dst) && continue
        _restore_svector_field!(dst, src)
    end
    for name in (:Density, :Pressure, :ID, :Type, :GroupMarker, :dρdt)
        hasproperty(p, name) && hasproperty(SimParticles, name) || continue
        dst = getproperty(SimParticles, name)
        src = getproperty(p, name)
        isempty(dst) && continue
        length(dst) == length(src) || throw(DimensionMismatch("Particle count mismatch for $name: expected $(length(dst)), got $(length(src))"))
        T = eltype(dst)
        @inbounds for i in eachindex(dst, src)
            v = src[i]
            dst[i] = v isa T ? v : T(v)
        end
    end
    if hasproperty(SimParticles, :Pressure) && !hasproperty(p, :Pressure)
        fill!(SimParticles.Pressure, zero(eltype(SimParticles.Pressure)))
    end

    FloatType = typeof(SimMetaData).parameters[2]
    SimMetaData.TotalTime = Float64(checkpoint.time)
    SimMetaData.Iteration = Int(checkpoint.iteration)
    SimMetaData.CurrentTimeStep = FloatType(checkpoint.timestep)
    return checkpoint
end

end # module
