module SPHMeasurements

Base.Experimental.@optlevel 1

using HDF5
using LinearAlgebra: det
using ..HDF5Append: extend! as _extend!, extend_columns! as _extend_columns!,
    append_slice! as _append!, append_columns! as _append_columns!
using ..SimulationEquations: EquationOfStateGamma7
using ..SPHKernels: SPHKernelInstance, Wᵢⱼ
using ..PeriodicBoundaries: PeriodicBox, wrap_periodic_position
using StaticArrays: SVector, SMatrix

export MeasurementProbe, WaterColumnProbe, FreeSurfaceDomain, MeasurementConfig,
    mdbc_surface_stress_force

"""
    MeasurementProbe(name, location; trajectory = nothing)

Describe a pressure or velocity probe. `location` has one coordinate per
simulation dimension. Values use normalized SPH interpolation over fluid
particles within the simulation kernel's support, with weights `W / ρ`.
The common particle mass cancels in the normalization. The simulation's kernel,
smoothing length and periodic boundaries are used; empty support returns `NaN`.
Optional `trajectory(time)` returns its world-coordinate location for that
output frame. Moving probe coordinates are saved with each frame, including
frames that repeat a previous sampled value via `sample_every`.
"""
const _PROBE_METHODS = (:shepard, :sph, :nearest, :mean)
const _COLUMN_METHODS = (:max, :mean)

function _validate_probe_method(method::Symbol)
    method in _PROBE_METHODS || throw(ArgumentError(
        "probe method must be one of $(_PROBE_METHODS); got :$method",
    ))
    return method
end

function _validate_column_method(method::Symbol)
    method in _COLUMN_METHODS || throw(ArgumentError(
        "water-column method must be one of $(_COLUMN_METHODS); got :$method",
    ))
    return method
end

struct MeasurementProbe
    name::String
    location::Tuple{Vararg{Float64}}
    trajectory::Union{Nothing,Function}
    method::Symbol
    radius::Union{Nothing,Float64}
    function MeasurementProbe(name::AbstractString, location;
                              trajectory::Union{Nothing,Function} = nothing,
                              method::Symbol = :shepard,
                              radius = nothing)
        r = radius === nothing ? nothing : Float64(radius)
        if r !== nothing && (!isfinite(r) || r <= 0)
            throw(ArgumentError("probe radius must be finite and positive"))
        end
        return new(
            _measurement_name(name),
            _coordinates(location),
            trajectory,
            _validate_probe_method(method),
            r,
        )
    end
end

"""
    WaterColumnProbe(name, location; radius = nothing, method = :max)

Measure the fluid height above `location`'s vertical coordinate. The optional
`radius` selects particles within this horizontal distance; by default the
kernel support radius is used. `method` selects `:max` (highest fluid particle,
default) or `:mean` (mean vertical position of fluid particles in the column).
The result is zero when the surface lies below the probe and `NaN` when no
fluid particle is found within the radius.
"""
struct WaterColumnProbe
    name::String
    location::Tuple{Vararg{Float64}}
    radius::Union{Nothing, Float64}
    method::Symbol
    function WaterColumnProbe(name::AbstractString, location;
                              radius = nothing, method::Symbol = :max)
        column_radius = radius === nothing ? nothing : Float64(radius)
        if column_radius !== nothing &&
           (!isfinite(column_radius) || column_radius < 0)
            throw(ArgumentError("water-column radius must be finite and nonnegative"))
        end
        return new(
            _measurement_name(name),
            _coordinates(location),
            column_radius,
            _validate_column_method(method),
        )
    end
end

"""
    FreeSurfaceDomain(lower, upper, spacing)

Track the highest fluid particle in each horizontal bin of the domain.
`lower` and `upper` have one coordinate per simulation dimension; the
vertical-axis bounds are ignored.
"""
struct FreeSurfaceDomain
    lower::Tuple{Vararg{Float64}}
    upper::Tuple{Vararg{Float64}}
    spacing::Float64
    function FreeSurfaceDomain(lower, upper, spacing::Real)
        lo = _coordinates(lower)
        hi = _coordinates(upper)
        length(lo) == length(hi) ||
            throw(ArgumentError("free-surface bounds must have matching dimensions"))
        step = Float64(spacing)
        isfinite(step) && step > 0 ||
            throw(ArgumentError("free-surface spacing must be finite and positive"))
        return new(lo, hi, step)
    end
end

"""
    MeasurementConfig(; pressure_probes = [], velocity_probes = [],
                        water_column_probes = [], free_surface = nothing,
                        vertical_axis = nothing, sample_every = 1)

Select the measurements to record. Pressure and velocity use
`MeasurementProbe`s, water heights use `WaterColumnProbe`s, and free-surface
tracking is enabled by passing a `FreeSurfaceDomain`. Measurements are sampled
at the initial frame and then every `sample_every` output frames.

The default vertical axis is the last simulation axis (axis 2 in 2D and axis 3
in 3D). Only requested measurement groups are written.
"""
struct MeasurementConfig
    pressure_probes::Vector{MeasurementProbe}
    velocity_probes::Vector{MeasurementProbe}
    water_column_probes::Vector{WaterColumnProbe}
    free_surface::Union{Nothing, FreeSurfaceDomain}
    vertical_axis::Union{Nothing, Int}
    sample_every::Int
    function MeasurementConfig(
            pressure_probes::Vector{MeasurementProbe},
            velocity_probes::Vector{MeasurementProbe},
            water_column_probes::Vector{WaterColumnProbe},
            free_surface::Union{Nothing, FreeSurfaceDomain},
            vertical_axis::Union{Nothing, Int},
            sample_every::Int,
        )
        sample_every >= 1 ||
            throw(ArgumentError("sample_every must be at least 1"))
        vertical_axis === nothing || vertical_axis >= 1 ||
            throw(ArgumentError("vertical_axis must be positive"))
        return new(
            pressure_probes, velocity_probes, water_column_probes,
            free_surface, vertical_axis, sample_every,
        )
    end
end

function MeasurementConfig(;
        pressure_probes = MeasurementProbe[],
        velocity_probes = MeasurementProbe[],
        water_column_probes = WaterColumnProbe[],
        free_surface = nothing,
        vertical_axis = nothing,
        sample_every::Integer = 1,
    )
    sample_every >= 1 ||
        throw(ArgumentError("sample_every must be at least 1"))
    axis = if vertical_axis === nothing
        nothing
    elseif vertical_axis isa Integer && !(vertical_axis isa Bool) && vertical_axis >= 1
        Int(vertical_axis)
    else
        throw(ArgumentError("vertical_axis must be a positive integer or nothing"))
    end
    domain = if free_surface === nothing || free_surface isa FreeSurfaceDomain
        free_surface
    else
        throw(ArgumentError("free_surface must be a FreeSurfaceDomain or nothing"))
    end

    pressure = _measurement_list(
        MeasurementProbe, pressure_probes, "pressure_probes",
    )
    velocity = _measurement_list(
        MeasurementProbe, velocity_probes, "velocity_probes",
    )
    columns = _measurement_list(
        WaterColumnProbe, water_column_probes, "water_column_probes",
    )
    return MeasurementConfig(
        pressure, velocity, columns, domain, axis, Int(sample_every),
    )
end

struct ResolvedMeasurements
    dimension::Int
    vertical_axis::Int
    sample_every::Int
    pressure_names::Vector{String}
    pressure_locations::Matrix{Float64}
    pressure_trajectories::Vector{Union{Nothing,Function}}
    pressure_methods::Vector{Symbol}
    pressure_radii::Vector{Float64}
    velocity_names::Vector{String}
    velocity_locations::Matrix{Float64}
    velocity_trajectories::Vector{Union{Nothing,Function}}
    velocity_methods::Vector{Symbol}
    velocity_radii::Vector{Float64}
    column_names::Vector{String}
    column_locations::Matrix{Float64}
    column_radii::Vector{Float64}
    column_methods::Vector{Symbol}
    surface_shape::Vector{Int}
    surface_axes::Vector{Int}
    surface_strides::Vector{Int}
    surface_lower::Vector{Float64}
    surface_upper::Vector{Float64}
    surface_spacing::Float64
    surface_locations::Matrix{Float64}
end

function _measurement_name(name::AbstractString)
    value = String(name)
    isempty(strip(value)) && throw(ArgumentError("measurement names cannot be empty"))
    occursin('\n', value) &&
        throw(ArgumentError("measurement names cannot contain newlines"))
    occursin('\r', value) &&
        throw(ArgumentError("measurement names cannot contain newlines"))
    return value
end

function _coordinates(values)
    (values isa Tuple || values isa AbstractVector) ||
        throw(ArgumentError("measurement locations must be tuples or vectors"))
    coordinates = Tuple(Float64(value) for value in values)
    length(coordinates) in (2, 3) ||
        throw(ArgumentError("measurement locations must have 2 or 3 coordinates"))
    all(isfinite, coordinates) ||
        throw(ArgumentError("measurement locations must be finite"))
    return coordinates
end

function _measurement_list(::Type{T}, values, label) where {T}
    values === nothing && return T[]
    result = T[]
    for value in values
        value isa T ||
            throw(ArgumentError("$label must contain only $(T) values"))
        push!(result, value)
    end
    names = Set{String}()
    for value in result
        value.name in names &&
            throw(ArgumentError("$label contains duplicate name `$(value.name)`"))
        push!(names, value.name)
    end
    return result
end

has_measurements(config::MeasurementConfig) =
    !isempty(config.pressure_probes) ||
    !isempty(config.velocity_probes) ||
    !isempty(config.water_column_probes) ||
    config.free_surface !== nothing

function required_particle_fields(config::Union{Nothing, MeasurementConfig})
    config === nothing && return Symbol[]
    has_measurements(config) || return Symbol[]

    fields = Symbol[:Type]
    if !isempty(config.pressure_probes) || !isempty(config.velocity_probes)
        push!(fields, :Density)
    end
    isempty(config.pressure_probes) || push!(fields, :Pressure)
    isempty(config.velocity_probes) || push!(fields, :Velocity)
    return fields
end

function _locations(probes, dimension)
    locations = Matrix{Float64}(undef, dimension, length(probes))
    for (index, probe) in enumerate(probes)
        length(probe.location) == dimension ||
            throw(ArgumentError(
                "measurement `$(probe.name)` has $(length(probe.location)) " *
                "coordinates; expected $dimension",
            ))
        for axis in 1:dimension
            locations[axis, index] = probe.location[axis]
        end
    end
    return locations
end

function resolve_measurements(
        config::MeasurementConfig, dimension::Integer, default_column_radius::Real,
    )
    dimension in (2, 3) ||
        throw(ArgumentError("measurements support 2D and 3D simulations"))
    vertical_axis = something(config.vertical_axis, Int(dimension))
    1 <= vertical_axis <= dimension ||
        throw(ArgumentError(
            "vertical_axis must be between 1 and $dimension",
        ))
    default_radius = Float64(default_column_radius)
    isfinite(default_radius) && default_radius > 0 ||
        throw(ArgumentError("kernel support radius must be finite and positive"))

    pressure_locations = _locations(config.pressure_probes, dimension)
    velocity_locations = _locations(config.velocity_probes, dimension)
    column_locations = _locations(config.water_column_probes, dimension)
    column_radii = Float64[
        something(probe.radius, default_radius)
        for probe in config.water_column_probes
    ]

    surface_shape = Int[]
    surface_axes = Int[]
    surface_lower = zeros(Float64, dimension)
    surface_upper = zeros(Float64, dimension)
    surface_spacing = 0.0
    surface_locations = Matrix{Float64}(undef, max(dimension - 1, 0), 0)
    if config.free_surface !== nothing
        domain = config.free_surface
        length(domain.lower) == dimension ||
            throw(ArgumentError(
                "free-surface bounds have $(length(domain.lower)) coordinates; " *
                "expected $dimension",
            ))
        surface_lower .= domain.lower
        surface_upper .= domain.upper
        surface_spacing = domain.spacing
        for axis in 1:dimension
            axis == vertical_axis && continue
            upper = surface_upper[axis]
            lower = surface_lower[axis]
            upper > lower ||
                throw(ArgumentError(
                    "free-surface upper bound must exceed lower bound on axis $axis",
                ))
            push!(surface_axes, axis)
            push!(surface_shape, ceil(Int, (upper - lower) / surface_spacing))
        end

        number_of_bins = foldl(Base.checked_mul, surface_shape; init = 1)
        surface_locations = Matrix{Float64}(
            undef, length(surface_axes), number_of_bins,
        )
        for linear_index in 1:number_of_bins
            remaining = linear_index - 1
            for (horizontal_axis, axis) in enumerate(surface_axes)
                bin_index = rem(remaining, surface_shape[horizontal_axis]) + 1
                remaining = div(remaining, surface_shape[horizontal_axis])
                bin_lower = surface_lower[axis] +
                            (bin_index - 1) * surface_spacing
                bin_upper = min(
                    bin_lower + surface_spacing, surface_upper[axis],
                )
                surface_locations[horizontal_axis, linear_index] =
                    (bin_lower + bin_upper) / 2
            end
        end
    end

    return ResolvedMeasurements(
        Int(dimension),
        vertical_axis,
        config.sample_every,
        [probe.name for probe in config.pressure_probes],
        pressure_locations,
        Union{Nothing,Function}[probe.trajectory for probe in config.pressure_probes],
        Symbol[probe.method for probe in config.pressure_probes],
        Float64[something(probe.radius, 0.0) for probe in config.pressure_probes],
        [probe.name for probe in config.velocity_probes],
        velocity_locations,
        Union{Nothing,Function}[probe.trajectory for probe in config.velocity_probes],
        Symbol[probe.method for probe in config.velocity_probes],
        Float64[something(probe.radius, 0.0) for probe in config.velocity_probes],
        [probe.name for probe in config.water_column_probes],
        column_locations,
        column_radii,
        Symbol[probe.method for probe in config.water_column_probes],
        surface_shape,
        surface_axes,
        _strides(surface_shape),
        surface_lower,
        surface_upper,
        surface_spacing,
        surface_locations,
    )
end

function _strides(shape)
    strides = Int[]
    stride = 1
    for bins in shape
        push!(strides, stride)
        stride *= bins
    end
    return strides
end


# ---------------------------------------------------------------------------
# VTKHDF output
# ---------------------------------------------------------------------------
#
# Measurements are stored in the particle `.vtkhdf` file as blocks of a
# `MultiBlockDataSet` (VTKHDF specification, section
# "PartitionedDataSetCollection and MultiBlockDataSet"). Every measurement
# category is one temporal `PolyData` block of vertices with one point per
# probe (or free-surface bin), so the standard VTKHDF reader loads it next to
# the particle block (`ProduceHDFVTK` links the blocks into the `Assembly`):
#
#   /VTKHDF/PressureProbes     PointData: Pressure, Sampled, SampleTime
#   /VTKHDF/VelocityProbes     PointData: Velocity, Sampled, SampleTime
#   /VTKHDF/WaterColumnProbes  PointData: WaterColumnHeight, Radius, Sampled, SampleTime
#   /VTKHDF/FreeSurface        PointData: FreeSurfaceHeight, Sampled, SampleTime
#
# The reader requires every block of a temporal composite to have the same
# number of steps and the same time values, so a block receives one frame per
# output frame of the particles even when `sample_every > 1`: frames between
# samples repeat the previous sample with `Sampled == 0` and `SampleTime`
# equal to the time of that sample; sampled frames carry `Sampled == 1`.
#
# Pressure and velocity probe locations and static metadata (`Radius`, probe
# names, and free-surface grid shape/spacing) are written once. Water-column
# and free-surface points move vertically to their latest measured height;
# unsampled frames repeat the last sampled point locations.
# Frame data and moving points are buffered in host memory and written
# `capacity` frames at a time by `flush_measurements!`.

const BLOCK_VERSION = Int32[2, 3]
const IdType = Int64

const PRESSURE_BLOCK = "PressureProbes"
const VELOCITY_BLOCK = "VelocityProbes"
const WATER_COLUMN_BLOCK = "WaterColumnProbes"
const FREE_SURFACE_BLOCK = "FreeSurface"

"""
    measurement_block_names(plan) -> Vector{String}

Names of the VTKHDF blocks written for `plan`, in writing order.
"""
function measurement_block_names(plan::ResolvedMeasurements)
    names = String[]
    isempty(plan.pressure_names) || push!(names, PRESSURE_BLOCK)
    isempty(plan.velocity_names) || push!(names, VELOCITY_BLOCK)
    isempty(plan.column_names) || push!(names, WATER_COLUMN_BLOCK)
    isempty(plan.surface_axes) || push!(names, FREE_SURFACE_BLOCK)
    return names
end

function _write_ascii_attribute(group, name, value::AbstractString)
    dtype = HDF5.datatype(value)
    HDF5.API.h5t_set_cset(dtype.id, HDF5.API.H5T_CSET_ASCII)
    attribute = HDF5.create_attribute(group, name, dtype, HDF5.dataspace(value))
    HDF5.write_attribute(attribute, dtype, value)
    return group
end

function _write_attribute(group, name, value::AbstractString)
    return _write_ascii_attribute(group, name, value)
end

function _write_attribute(group, name, value)
    HDF5.attrs(group)[name] = value
    return group
end

_step_dataset(group, name, ::Type{T}, capacity) where {T} =
    HDF5.create_dataset(group, name, T, ((0,), (-1,)), chunk = (capacity,))

_step_columns(group, name, rows, capacity) =
    HDF5.create_dataset(
        group, name, IdType, ((rows, 0), (rows, -1)), chunk = (rows, capacity),
    )

"""
A temporal point data array of a block: the dataset, its step offsets and the
frame buffer (`n × capacity` for scalars, `3 × n × capacity` for vectors).
"""
struct FrameArray{A <: AbstractArray}
    dataset::HDF5.Dataset
    offsets::HDF5.Dataset
    buffer::A
end

frame_slot(array::FrameArray{<:AbstractMatrix}, slot) = view(array.buffer, :, slot)
frame_slot(array::FrameArray{<:AbstractArray{<:Any, 3}}, slot) =
    view(array.buffer, :, :, slot)

_flush!(array::FrameArray{<:AbstractMatrix}, count) =
    _append!(array.dataset, vec(array.buffer[:, 1:count]))

function _flush!(array::FrameArray{<:AbstractArray{<:Any, 3}}, count)
    npoints = size(array.buffer, 2)
    return _append_columns!(
        array.dataset, reshape(array.buffer[:, :, 1:count], 3, npoints * count),
    )
end

"""
One temporal `PolyData` block under `/VTKHDF/<name>`. Holds the handles of
the datasets that grow by one entry per frame, grouped by the value they receive.
"""
struct MeasurementBlock
    name::String
    npoints::Int
    points::Matrix{Float64}
    points_dataset::Union{Nothing, HDF5.Dataset}
    points_buffer::Union{Nothing, Matrix{Float64}}
    dynamic_points::Bool
    nsteps::HDF5.Attribute
    step_values::HDF5.Dataset           # Steps/Values: the frame times
    part_offsets::HDF5.Dataset          # Steps/PartOffsets: the frame index
    point_offsets::HDF5.Dataset         # Steps/PointOffsets
    frame_counts::Vector{Pair{HDF5.Dataset, IdType}}
    part_counts::Vector{HDF5.Dataset}   # Steps/NumberOfParts: one part per frame
    zero_entries::Vector{HDF5.Dataset}  # offsets into static data, empty topologies
    zero_columns::Vector{HDF5.Dataset}  # Steps/CellOffsets, ConnectivityIdOffsets
    field_sizes::Vector{Pair{HDF5.Dataset, Vector{IdType}}} # Steps/FieldDataSizes
    frame_arrays::Vector{FrameArray}    # values, Sampled, SampleTime
end

"""
    MeasurementBlock(root, name, points, arrays, static_arrays, field_arrays,
                     attributes, capacity)

Create the block `name` in the composite group `root`. `points` (`3 x n`) are
the geometry points. `arrays` lists the temporal point arrays as
`name => (eltype, components)`, `static_arrays` the point arrays and
`field_arrays` the field arrays written once as `name => values`.
`attributes` are descriptive HDF5 attributes of the block group.
Set `dynamic_points = true` to store a point geometry frame and offset for
every output frame. Static line cells can be added with zero-based
`line_connectivity` and cumulative `line_offsets`; set `vertices = false` for
line-only geometry blocks.
"""
function MeasurementBlock(
        root::HDF5.Group, name::AbstractString, points::AbstractMatrix{Float64},
        arrays, static_arrays, field_arrays, attributes, capacity::Integer;
        dynamic_points::Bool = false,
        vertices::Bool = true,
        line_connectivity::AbstractVector{<:Integer} = Int64[],
        line_offsets::AbstractVector{<:Integer} = Int64[0],
    )
    size(points, 1) == 3 || throw(ArgumentError("block points must be 3 x n"))
    npoints = size(points, 2)
    npoints >= 1 || throw(ArgumentError("block `$name` needs at least one point"))
    if isempty(line_connectivity)
        length(line_offsets) == 1 && first(line_offsets) == 0 ||
            throw(ArgumentError("empty line connectivity requires offsets [0]"))
    else
        length(line_offsets) >= 2 && first(line_offsets) == 0 &&
            last(line_offsets) == length(line_connectivity) ||
            throw(ArgumentError("line offsets must start at zero and end at the connectivity length"))
        all(diff(line_offsets) .>= 2) ||
            throw(ArgumentError("each line cell must contain at least two points"))
        all(index -> 0 <= index < npoints, line_connectivity) ||
            throw(ArgumentError("line connectivity indices must address points in the block"))
    end

    block = HDF5.create_group(root, name)
    HDF5.attrs(block)["Version"] = BLOCK_VERSION
    _write_ascii_attribute(block, "Type", "PolyData")
    for (key, value) in attributes
        _write_attribute(block, key, value)
    end

    points_data = if dynamic_points
        HDF5.create_dataset(
            block,
            "Points",
            Float64,
            ((3, 0), (3, -1)),
            chunk = (3, npoints * capacity),
        )
    else
        block["Points"] = Matrix{Float64}(points)
        nothing
    end
    points_buffer = dynamic_points ?
        Matrix{Float64}(undef, 3, npoints * capacity) : nothing
    frame_counts = Pair{HDF5.Dataset, IdType}[
        _step_dataset(block, "NumberOfPoints", IdType, capacity) => IdType(npoints),
    ]
    zero_entries = HDF5.Dataset[]
    for topology in ("Vertices", "Lines", "Polygons", "Strips")
        group = HDF5.create_group(block, topology)
        cells = _step_dataset(group, "NumberOfCells", IdType, capacity)
        ids = _step_dataset(group, "NumberOfConnectivityIds", IdType, capacity)
        if topology == "Vertices" && vertices
            group["Connectivity"] = collect(IdType, 0:(npoints - 1))
            group["Offsets"] = collect(IdType, 0:npoints)
            push!(frame_counts, cells => IdType(npoints), ids => IdType(npoints))
        elseif topology == "Lines" && !isempty(line_connectivity)
            group["Connectivity"] = collect(IdType, line_connectivity)
            group["Offsets"] = collect(IdType, line_offsets)
            push!(
                frame_counts,
                cells => IdType(length(line_offsets) - 1),
                ids => IdType(length(line_connectivity)),
            )
        else
            group["Connectivity"] = IdType[]
            group["Offsets"] = IdType[0]
            push!(zero_entries, cells, ids)
        end
    end

    steps = HDF5.create_group(block, "Steps")
    nsteps, _ = HDF5.create_attribute(steps, "NSteps", Int32)
    HDF5.write_attribute(nsteps, HDF5.datatype(Int32), Int32(0))
    step_values = _step_dataset(steps, "Values", Float64, capacity)
    part_offsets = _step_dataset(steps, "PartOffsets", IdType, capacity)
    part_counts = HDF5.Dataset[_step_dataset(steps, "NumberOfParts", IdType, capacity)]
    point_offsets = _step_dataset(steps, "PointOffsets", IdType, capacity)
    zero_columns = HDF5.Dataset[
        _step_columns(steps, "CellOffsets", 4, capacity),
        _step_columns(steps, "ConnectivityIdOffsets", 4, capacity),
    ]

    point_data = HDF5.create_group(block, "PointData")
    point_data_offsets = HDF5.create_group(steps, "PointDataOffsets")
    frame_arrays = FrameArray[]
    for (array_name, (T, components)) in arrays
        components in (1, 3) ||
            throw(ArgumentError("point arrays must have 1 or 3 components"))
        dataset, buffer = if components == 1
            HDF5.create_dataset(
                point_data, array_name, T, ((0,), (-1,)),
                chunk = (npoints * capacity,),
            ), Matrix{T}(undef, npoints, capacity)
        else
            HDF5.create_dataset(
                point_data, array_name, T, ((3, 0), (3, -1)),
                chunk = (3, npoints * capacity),
            ), Array{T, 3}(undef, 3, npoints, capacity)
        end
        offsets = _step_dataset(point_data_offsets, array_name, IdType, capacity)
        push!(frame_arrays, FrameArray(dataset, offsets, buffer))
    end
    for (array_name, values) in static_arrays
        length(values) == npoints ||
            throw(DimensionMismatch("static array `$array_name` needs one value per point"))
        point_data[array_name] = values
        push!(
            zero_entries,
            _step_dataset(point_data_offsets, array_name, IdType, capacity),
        )
    end

    field_sizes = Pair{HDF5.Dataset, Vector{IdType}}[]
    if !isempty(field_arrays)
        field_data = HDF5.create_group(block, "FieldData")
        field_offsets = HDF5.create_group(steps, "FieldDataOffsets")
        sizes = HDF5.create_group(steps, "FieldDataSizes")
        for (array_name, values) in field_arrays
            field_data[array_name] = values
            push!(zero_entries, _step_dataset(field_offsets, array_name, IdType, capacity))
            push!(
                field_sizes,
                _step_columns(sizes, array_name, 2, capacity) =>
                    IdType[1, length(values)],
            )
        end
    end

    return MeasurementBlock(
        String(name), npoints, Matrix{Float64}(points), points_data,
        points_buffer, dynamic_points, nsteps, step_values, part_offsets,
        point_offsets, frame_counts, part_counts, zero_entries, zero_columns,
        field_sizes, frame_arrays,
    )
end

# Write `count` buffered frames with the times `times` to the block, the
# first being frame `first_frame` (zero based) of the file.
function _flush_block!(block::MeasurementBlock, times::AbstractVector{Float64},
                       first_frame::Integer)
    count = length(times)
    frames = collect(IdType, first_frame:(first_frame + count - 1))
    _append!(block.step_values, times)
    _append!(block.part_offsets, frames)
    if block.dynamic_points
        ncolumns = block.npoints * count
        _append_columns!(
            block.points_dataset::HDF5.Dataset,
            view(block.points_buffer::Matrix{Float64}, :, 1:ncolumns),
        )
        _append!(block.point_offsets, frames .* block.npoints)
    else
        _append!(block.point_offsets, zeros(IdType, count))
    end
    for (dataset, value) in block.frame_counts
        _append!(dataset, fill(value, count))
    end
    foreach(ds -> _append!(ds, ones(IdType, count)), block.part_counts)
    foreach(ds -> _extend!(ds, count), block.zero_entries)
    foreach(ds -> _extend_columns!(ds, count), block.zero_columns)
    for (ds, column) in block.field_sizes
        _append_columns!(ds, repeat(column, 1, count))
    end
    for array in block.frame_arrays
        _append!(array.offsets, frames .* block.npoints)
        _flush!(array, count)
    end
    HDF5.write_attribute(block.nsteps, HDF5.datatype(Int32), Int32(first_frame + count))
    return block
end

# The `3 × n` point coordinates of probe `locations` (`dimension × n`).
function _points3d(locations::AbstractMatrix)
    points = zeros(Float64, 3, size(locations, 2))
    points[1:size(locations, 1), :] = locations
    return points
end

# The `3 × n` coordinates of the free-surface bins: bin centres on the
# horizontal axes and the lower domain bound on the vertical axis.
function _surface_points3d(plan::ResolvedMeasurements)
    points = zeros(Float64, 3, size(plan.surface_locations, 2))
    for axis in 1:plan.dimension
        if axis == plan.vertical_axis
            points[axis, :] .= plan.surface_lower[axis]
        else
            horizontal = findfirst(==(axis), plan.surface_axes)
            points[axis, :] = plan.surface_locations[horizontal, :]
        end
    end
    return points
end

"""
Writer of the measurement blocks (see the section comment above). Keeps the
latest sample of every series so that output frames between samples repeat
it, and buffers `capacity` frames before writing.
"""
mutable struct MeasurementWriter{F,K,P}
    plan::ResolvedMeasurements
    fluid_type::F
    kernel::K
    periodicity::P
    blocks::Vector{MeasurementBlock}
    pressure::Union{Nothing, MeasurementBlock}
    velocity::Union{Nothing, MeasurementBlock}
    column_height::Union{Nothing, MeasurementBlock}
    surface_height::Union{Nothing, MeasurementBlock}
    pressure_values::Vector{Float64}   # latest sample per probe
    velocity_values::Matrix{Float64}   # `3 × probes`, latest sample
    column_values::Vector{Float64}
    surface_values::Vector{Float64}
    pressure_weights::Vector{Float64}
    velocity_weights::Vector{Float64}
    column_maximum::Vector{Float64}
    column_counts::Vector{Int}
    surface_maximum::Vector{Float64}
    time_buffer::Vector{Float64}
    capacity::Int
    c₀::Float64
    ρ₀::Float64
    m₀::Float64
    last_sample_time::Float64
    pending::Int
    frames_written::Int
    output_frames_seen::Int
end

"""
    MeasurementWriter(root, plan, fluid_type; kernel = nothing, periodicity = nothing,
                      capacity = 4, constants = nothing)

Create the measurement blocks of `plan` in the `MultiBlockDataSet` group
`root` (`/VTKHDF`) and buffer `capacity` frames before a write. The caller
links the blocks named by `measurement_block_names(plan)` into the `Assembly`
group. Pressure and velocity probes require the simulation's `SPHKernelInstance`
as `kernel`; height-only measurements do not require one.
"""
function MeasurementWriter(root::HDF5.Group, plan::ResolvedMeasurements, fluid_type;
                           kernel = nothing, periodicity = nothing,
                           capacity::Integer = 4, constants = nothing)
    capacity >= 1 ||
        throw(ArgumentError("measurement buffer capacity must be at least 1"))
    if !isempty(plan.pressure_names) || !isempty(plan.velocity_names)
        kernel isa SPHKernelInstance ||
            throw(ArgumentError("pressure and velocity probes require the simulation kernel"))
        _validate_kernel(kernel, plan.dimension)
    end
    c₀ = constants === nothing ? sqrt(9.81 * 2) * 20 : Float64(constants.c₀)
    ρ₀ = constants === nothing ? 1000.0 : Float64(constants.ρ₀)
    m₀ = constants === nothing ? 1.0 : Float64(constants.m₀)

    common = Pair{String, Any}[
        "SampleEveryOutputFrames" => Int32(plan.sample_every),
        "UnsampledFrames" => "repeat previous sample (Sampled = 0)",
        "CoordinateDimension" => Int32(plan.dimension),
        "VerticalAxis" => Int32(plan.vertical_axis),
    ]
    probe_attributes(names, extra...) =
        [common; "Names" => join(names, "\n"); extra...]
    interpolation_attributes() = Pair{String,Any}[
        "Sampling" => "normalized SPH interpolation",
        "Kernel" => string(nameof(typeof(kernel.kernel))),
        "SmoothingLength" => Float64(kernel.h),
        "SupportRadius" => Float64(kernel.H),
        "Weighting" => "W / density (uniform particle mass cancels)",
    ]
    sampled_arrays = ["Sampled" => (UInt8, 1), "SampleTime" => (Float64, 1)]
    none = Pair{String, Vector{Float64}}[]

    blocks = MeasurementBlock[]
    pressure = velocity = column_height = surface_height = nothing
    if !isempty(plan.pressure_names)
        pressure = MeasurementBlock(
            root, PRESSURE_BLOCK, _points3d(plan.pressure_locations),
            ["Pressure" => (Float64, 1); sampled_arrays], none,
            ["Names" => plan.pressure_names],
            probe_attributes(
                plan.pressure_names, interpolation_attributes()...,
            ),
            capacity; dynamic_points = any(!isnothing, plan.pressure_trajectories),
        )
        push!(blocks, pressure)
    end
    if !isempty(plan.velocity_names)
        velocity = MeasurementBlock(
            root, VELOCITY_BLOCK, _points3d(plan.velocity_locations),
            ["Velocity" => (Float64, 3); sampled_arrays], none,
            ["Names" => plan.velocity_names],
            probe_attributes(
                plan.velocity_names, interpolation_attributes()...,
            ),
            capacity; dynamic_points = any(!isnothing, plan.velocity_trajectories),
        )
        push!(blocks, velocity)
    end
    if !isempty(plan.column_names)
        column_height = MeasurementBlock(
            root, WATER_COLUMN_BLOCK, _points3d(plan.column_locations),
            ["WaterColumnHeight" => (Float64, 1); sampled_arrays],
            ["Radius" => plan.column_radii],
            ["Names" => plan.column_names],
            probe_attributes(
                plan.column_names,
                "Definition" => "maximum fluid-particle height minus probe height",
            ),
            capacity;
            dynamic_points = true,
        )
        push!(blocks, column_height)
    end
    if !isempty(plan.surface_axes)
        surface_height = MeasurementBlock(
            root, FREE_SURFACE_BLOCK, _surface_points3d(plan),
            ["FreeSurfaceHeight" => (Float64, 1); sampled_arrays], none,
            [
                "GridShape" => Int64.(plan.surface_shape),
                "HorizontalAxes" => Int32.(plan.surface_axes),
                "Spacing" => [plan.surface_spacing],
                "DomainLower" => plan.surface_lower,
                "DomainUpper" => plan.surface_upper,
            ],
            [
                common
                "Ordering" => "first horizontal axis varies fastest"
                "Definition" => "maximum fluid-particle height in each horizontal bin"
            ],
            capacity;
            dynamic_points = true,
        )
        push!(blocks, surface_height)
    end

    return MeasurementWriter(
        plan,
        fluid_type,
        kernel,
        periodicity,
        blocks,
        pressure,
        velocity,
        column_height,
        surface_height,
        fill(NaN, length(plan.pressure_names)),
        fill(NaN, 3, length(plan.velocity_names)),
        fill(NaN, length(plan.column_names)),
        fill(NaN, size(plan.surface_locations, 2)),
        Vector{Float64}(undef, length(plan.pressure_names)),
        Vector{Float64}(undef, length(plan.velocity_names)),
        Vector{Float64}(undef, length(plan.column_names)),
        Vector{Int}(undef, length(plan.column_names)),
        Vector{Float64}(undef, size(plan.surface_locations, 2)),
        Vector{Float64}(undef, capacity),
        Int(capacity),
        c₀,
        ρ₀,
        m₀,
        NaN,
        0,
        0,
        0,
    )
end

"""Number of frames written to the file so far."""
frames_written(writer::MeasurementWriter) = writer.frames_written

"""Number of frames buffered and not yet written."""
frames_pending(writer::MeasurementWriter) = writer.pending

function _validate_kernel(kernel::SPHKernelInstance{K,D}, dimension) where {K,D}
    D == dimension || throw(DimensionMismatch("measurement kernel must match the simulation dimension"))
    isfinite(kernel.h) && kernel.h > 0 && isfinite(kernel.H) && kernel.H > 0 ||
        throw(ArgumentError("measurement kernel smoothing length and support radius must be finite and positive"))
    return nothing
end

@inline function _kernel_weight(kernel::SPHKernelInstance{K,D,T}, displacement) where {K,D,T}
    # Match the solver's pair arithmetic, including mixed-precision positions.
    delta = SVector{D,T}(displacement)
    distance² = sum(abs2, delta)
    distance² <= kernel.H² || return 0.0
    return Float64(Wᵢⱼ(kernel, sqrt(distance²) * kernel.h⁻¹))
end

@inline function _probe_displacement(periodicity, position, locations, probe, ::Val{D}) where {D}
    point = SVector{D,Float64}(ntuple(axis -> locations[axis, probe], Val(D)))
    delta = wrap_periodic_position(SVector{D,Float64}(position), periodicity) -
            wrap_periodic_position(point, periodicity)
    if periodicity isa PeriodicBox
        delta = SVector{D,Float64}(ntuple(Val(D)) do d
            L = Float64(periodicity.lengths[d])
            delta[d] - round(delta[d] / L) * L
        end)
    end
    return delta
end

@inline function _probe_dist2(periodicity, position, locations, probe, ::Val{D}) where {D}
    delta = _probe_displacement(periodicity, position, locations, probe, Val(D))
    d2 = sum(abs2, delta)
    if periodicity !== nothing && !(periodicity isa PeriodicBox)
        d2 = min(d2, sum(abs2, delta + periodicity.translation))
        d2 = min(d2, sum(abs2, delta - periodicity.translation))
    end
    return d2
end

@inline function _probe_weight(kernel::SPHKernelInstance{K,D}, periodicity,
                               position, locations, probe, custom_radius::Float64 = 0.0) where {K,D}
    delta = _probe_displacement(periodicity, position, locations, probe, Val(D))
    if custom_radius > 0.0
        scale = Float64(kernel.H) / custom_radius
        scaled_delta = delta * scale
        if periodicity isa PeriodicBox
            return _kernel_weight(kernel, scaled_delta) * (scale^D)
        end
        weight = _kernel_weight(kernel, scaled_delta)
        if periodicity !== nothing
            weight += _kernel_weight(kernel, (delta + periodicity.translation) * scale)
            weight += _kernel_weight(kernel, (delta - periodicity.translation) * scale)
        end
        return weight * (scale^D)
    end
    if periodicity isa PeriodicBox
        return _kernel_weight(kernel, delta)
    end
    weight = _kernel_weight(kernel, delta)
    if periodicity !== nothing
        weight += _kernel_weight(kernel, delta + periodicity.translation)
        weight += _kernel_weight(kernel, delta - periodicity.translation)
    end
    return weight
end

function _accumulate_samples!(writer, particles)
    plan = writer.plan
    fill!(writer.pressure_values, 0.0)
    fill!(writer.velocity_values, 0.0)
    for i in eachindex(writer.pressure_weights)
        writer.pressure_weights[i] = plan.pressure_methods[i] === :nearest ? Inf : 0.0
    end
    for i in eachindex(writer.velocity_weights)
        writer.velocity_weights[i] = plan.velocity_methods[i] === :nearest ? Inf : 0.0
    end
    for i in eachindex(writer.column_maximum)
        writer.column_maximum[i] = plan.column_methods[i] === :mean ? 0.0 : -Inf
        writer.column_counts[i] = 0
    end
    fill!(writer.surface_maximum, -Inf)

    vertical_axis = plan.vertical_axis
    surface_lower = plan.surface_lower
    surface_upper = plan.surface_upper
    surface_spacing = plan.surface_spacing
    positions = particles.Position
    has_probes = !isempty(writer.pressure_weights) || !isempty(writer.velocity_weights)
    has_pressure = hasproperty(particles, :Pressure)
    H_default = writer.kernel === nothing ? 0.0 : Float64(writer.kernel.H)
    dim_val = Val(plan.dimension)

    @inbounds for particle in eachindex(positions)
        particles.Type[particle] == writer.fluid_type || continue
        position = positions[particle]
        inverse_density = 0.0
        if has_probes
            density = particles.Density[particle]
            isfinite(density) && density > 0 ||
                throw(ArgumentError("SPH probe interpolation requires finite, positive fluid densities"))
            inverse_density = inv(Float64(density))
        end

        for probe in eachindex(writer.pressure_weights)
            method = plan.pressure_methods[probe]
            rad = plan.pressure_radii[probe]
            r_eff = rad > 0.0 ? rad : H_default
            if method === :nearest
                d2 = _probe_dist2(writer.periodicity, position, plan.pressure_locations, probe, dim_val)
                (d2 <= r_eff * r_eff && d2 < writer.pressure_weights[probe]) || continue
                pressure = if has_pressure
                    Float64(particles.Pressure[particle])
                else
                    ρ = particles.Density[particle]
                    T = typeof(ρ)
                    Float64(EquationOfStateGamma7(ρ, T(writer.c₀), T(writer.ρ₀)))
                end
                writer.pressure_weights[probe] = d2
                writer.pressure_values[probe] = pressure
            elseif method === :mean
                d2 = _probe_dist2(writer.periodicity, position, plan.pressure_locations, probe, dim_val)
                d2 <= r_eff * r_eff || continue
                pressure = if has_pressure
                    Float64(particles.Pressure[particle])
                else
                    ρ = particles.Density[particle]
                    T = typeof(ρ)
                    Float64(EquationOfStateGamma7(ρ, T(writer.c₀), T(writer.ρ₀)))
                end
                writer.pressure_weights[probe] += 1.0
                writer.pressure_values[probe] += pressure
            else
                w_k = _probe_weight(writer.kernel, writer.periodicity,
                    position, plan.pressure_locations, probe, rad)
                w_k > 0 || continue
                weight = method === :sph ? (writer.m₀ * inverse_density * w_k) : (inverse_density * w_k)
                pressure = if has_pressure
                    Float64(particles.Pressure[particle])
                else
                    ρ = particles.Density[particle]
                    T = typeof(ρ)
                    Float64(EquationOfStateGamma7(ρ, T(writer.c₀), T(writer.ρ₀)))
                end
                writer.pressure_weights[probe] += weight
                writer.pressure_values[probe] += weight * pressure
            end
        end

        for probe in eachindex(writer.velocity_weights)
            method = plan.velocity_methods[probe]
            rad = plan.velocity_radii[probe]
            r_eff = rad > 0.0 ? rad : H_default
            if method === :nearest
                d2 = _probe_dist2(writer.periodicity, position, plan.velocity_locations, probe, dim_val)
                (d2 <= r_eff * r_eff && d2 < writer.velocity_weights[probe]) || continue
                writer.velocity_weights[probe] = d2
                for axis in 1:plan.dimension
                    writer.velocity_values[axis, probe] = Float64(particles.Velocity[particle][axis])
                end
            elseif method === :mean
                d2 = _probe_dist2(writer.periodicity, position, plan.velocity_locations, probe, dim_val)
                d2 <= r_eff * r_eff || continue
                writer.velocity_weights[probe] += 1.0
                for axis in 1:plan.dimension
                    writer.velocity_values[axis, probe] += Float64(particles.Velocity[particle][axis])
                end
            else
                w_k = _probe_weight(writer.kernel, writer.periodicity,
                    position, plan.velocity_locations, probe, rad)
                w_k > 0 || continue
                weight = method === :sph ? (writer.m₀ * inverse_density * w_k) : (inverse_density * w_k)
                writer.velocity_weights[probe] += weight
                for axis in 1:plan.dimension
                    writer.velocity_values[axis, probe] += weight * Float64(particles.Velocity[particle][axis])
                end
            end
        end

        for probe in eachindex(writer.column_maximum)
            distance² = 0.0
            for axis in 1:plan.dimension
                axis == vertical_axis && continue
                difference =
                    Float64(position[axis]) - plan.column_locations[axis, probe]
                distance² += difference * difference
            end
            if distance² <= plan.column_radii[probe]^2
                zval = Float64(position[vertical_axis])
                if plan.column_methods[probe] === :mean
                    writer.column_maximum[probe] += zval
                    writer.column_counts[probe] += 1
                else
                    writer.column_maximum[probe] = max(writer.column_maximum[probe], zval)
                end
            end
        end

        if !isempty(plan.surface_shape)
            bin = 1
            inside = true
            for (horizontal_axis, axis) in enumerate(plan.surface_axes)
                coordinate = Float64(position[axis])
                if coordinate < surface_lower[axis] ||
                   coordinate > surface_upper[axis]
                    inside = false
                    break
                end
                bin_index = min(
                    floor(Int, (coordinate - surface_lower[axis]) / surface_spacing) + 1,
                    plan.surface_shape[horizontal_axis],
                )
                bin += (bin_index - 1) * plan.surface_strides[horizontal_axis]
            end
            if inside
                writer.surface_maximum[bin] =
                    max(writer.surface_maximum[bin], Float64(position[vertical_axis]))
            end
        end
    end

    return nothing
end

function _update_height_points!(writer::MeasurementWriter)
    vertical_axis = writer.plan.vertical_axis
    if writer.column_height !== nothing
        for probe in eachindex(writer.column_values)
            height = writer.column_values[probe]
            location = writer.plan.column_locations[vertical_axis, probe]
            writer.column_height.points[vertical_axis, probe] =
                isfinite(height) ? location + height : location
        end
    end
    if writer.surface_height !== nothing
        lower = writer.plan.surface_lower[vertical_axis]
        for bin in eachindex(writer.surface_values)
            height = writer.surface_values[bin]
            writer.surface_height.points[vertical_axis, bin] =
                isfinite(height) ? height : lower
        end
    end
    return nothing
end

function _buffer_points!(block::MeasurementBlock, slot::Integer)
    block.dynamic_points || return nothing
    first_column = (slot - 1) * block.npoints + 1
    columns = first_column:(first_column + block.npoints - 1)
    (block.points_buffer::Matrix{Float64})[:, columns] = block.points
    return nothing
end


function _validate_particles(writer::MeasurementWriter, particles)
    hasproperty(particles, :Position) ||
        throw(ArgumentError("measurements require particle positions"))
    hasproperty(particles, :Type) ||
        throw(ArgumentError("measurements require particle types"))
    positions = particles.Position
    length(positions) == length(particles.Type) ||
        throw(DimensionMismatch("particle positions and types must have matching lengths"))
    if !isempty(positions) &&
       length(positions[firstindex(positions)]) != writer.plan.dimension
        throw(DimensionMismatch(
            "particle positions do not match the measurement dimension",
        ))
    end
    if !isempty(writer.pressure_weights) || !isempty(writer.velocity_weights)
        hasproperty(particles, :Density) ||
            throw(ArgumentError("SPH pressure and velocity probes require the Density particle field"))
        length(particles.Density) == length(positions) ||
            throw(DimensionMismatch("particle density and positions must have matching lengths"))
    end
    if !isempty(writer.pressure_weights)
        if hasproperty(particles, :Pressure)
            length(particles.Pressure) == length(positions) ||
                throw(DimensionMismatch(
                    "particle pressure and positions must have matching lengths",
                ))
        end
    end
    if !isempty(writer.velocity_weights)
        hasproperty(particles, :Velocity) ||
            throw(ArgumentError("velocity probes require the Velocity particle field"))
        length(particles.Velocity) == length(positions) ||
            throw(DimensionMismatch(
                "particle velocity and positions must have matching lengths",
            ))
    end
    return nothing
end

# Sample every series from `particles` into the writer's latest-value arrays.
function _sample!(writer::MeasurementWriter, particles)
    _accumulate_samples!(writer, particles)
    plan = writer.plan

    values = writer.pressure_values
    for probe in eachindex(writer.pressure_weights)
        method = plan.pressure_methods[probe]
        weight = writer.pressure_weights[probe]
        if method === :nearest
            values[probe] = isfinite(weight) ? values[probe] : NaN
        elseif method === :sph
            values[probe] = weight > 0 ? values[probe] : NaN
        else
            values[probe] = weight > 0 ? values[probe] / weight : NaN
        end
    end

    velocity = writer.velocity_values
    for probe in eachindex(writer.velocity_weights)
        method = plan.velocity_methods[probe]
        weight = writer.velocity_weights[probe]
        if method === :nearest
            if !isfinite(weight)
                for axis in 1:3
                    velocity[axis, probe] = NaN
                end
            end
        elseif method === :sph
            if !(weight > 0)
                for axis in 1:3
                    velocity[axis, probe] = NaN
                end
            end
        else
            for axis in 1:3
                velocity[axis, probe] = weight > 0 ? velocity[axis, probe] / weight : NaN
            end
        end
    end

    heights = writer.column_values
    fill!(heights, NaN)
    for probe in eachindex(writer.column_maximum)
        if plan.column_methods[probe] === :mean
            cnt = writer.column_counts[probe]
            if cnt > 0
                mean_h = writer.column_maximum[probe] / cnt
                heights[probe] = max(0.0, mean_h - plan.column_locations[plan.vertical_axis, probe])
            end
        else
            height = writer.column_maximum[probe]
            isfinite(height) &&
                (heights[probe] = max(
                    0.0, height - plan.column_locations[plan.vertical_axis, probe],
                ))
        end
    end

    surface = writer.surface_values
    for bin in eachindex(writer.surface_maximum)
        height = writer.surface_maximum[bin]
        surface[bin] = isfinite(height) ? height : NaN
    end
    return nothing
end

function update_probe_locations!(block, locations, trajectories, time)
    block === nothing && return nothing
    for (probe, trajectory) in enumerate(trajectories)
        trajectory === nothing && continue
        point = _coordinates(trajectory(time))
        length(point) == size(locations, 1) || throw(DimensionMismatch("probe trajectory must match simulation dimensions"))
        for axis in eachindex(point)
            locations[axis, probe] = point[axis]
            block.points[axis, probe] = point[axis]
        end
    end
    return nothing
end

"""
    append_measurements!(writer, time, particles)

Record an output frame, evaluating probe trajectories at this frame's time.
Sample on the first frame and every `sample_every` frames thereafter; other
frames repeat previous values with `Sampled = 0` while probe points still move.
"""
function append_measurements!(writer::MeasurementWriter, time, particles)
    update_probe_locations!(writer.pressure, writer.plan.pressure_locations, writer.plan.pressure_trajectories, time)
    update_probe_locations!(writer.velocity, writer.plan.velocity_locations, writer.plan.velocity_trajectories, time)
    writer.output_frames_seen += 1
    sampled = mod(writer.output_frames_seen - 1, writer.plan.sample_every) == 0
    if sampled
        _validate_particles(writer, particles)
        _sample!(writer, particles)
        writer.last_sample_time = Float64(time)
    end
    _update_height_points!(writer)

    slot = writer.pending + 1
    writer.time_buffer[slot] = Float64(time)
    flag = UInt8(sampled)
    for block in writer.blocks
        _buffer_points!(block, slot)
        fill!(frame_slot(block.frame_arrays[2], slot), flag)
        fill!(frame_slot(block.frame_arrays[3], slot), writer.last_sample_time)
    end
    # The first frame array of a block holds the measured values.
    store!(block, values) = copyto!(frame_slot(block.frame_arrays[1], slot), values)
    writer.pressure === nothing || store!(writer.pressure, writer.pressure_values)
    writer.velocity === nothing || store!(writer.velocity, writer.velocity_values)
    writer.column_height === nothing ||
        store!(writer.column_height, writer.column_values)
    writer.surface_height === nothing ||
        store!(writer.surface_height, writer.surface_values)

    writer.pending += 1
    writer.pending == writer.capacity && flush_measurements!(writer)
    return writer
end

"""
    flush_measurements!(writer)

Write the buffered frames to every measurement block.
"""
function flush_measurements!(writer::MeasurementWriter)
    count = writer.pending
    count == 0 && return writer
    times = writer.time_buffer[1:count]
    for block in writer.blocks
        _flush_block!(block, times, writer.frames_written)
    end
    writer.frames_written += count
    writer.pending = 0
    return writer
end

"""
    mdbc_surface_stress_force(positions, velocities, densities, types, markers,
                              ghost_normals, body_marker, kernel, constants;
                              dynamic_viscosity, fluid_type = 1, body_type = nothing)

Integrate the fluid pressure and viscous stress tensor
``\\mathbf{F} = \\int_{\\partial\\Omega} (-p\\mathbf{I} + \\mu(\\nabla\\mathbf{v} + \\nabla\\mathbf{v}^T))\\cdot\\hat{\\mathbf{n}}\\,dS``
over the wall surface reconstructed from mDBC boundary-to-ghost displacement
vectors `ghost_normals` (`x_g - x_b`).

Each first-layer boundary particle (`0 < ||n_b|| < 2 * dx`) defines a wall
surface point `x_w = x_b + 0.5 * n_b`, outward unit normal
`n_hat = n_b / ||n_b||` pointing into the fluid, and surface area element
`dS = dx^(D - 1)`. The fluid velocity gradient `∇v(x_w)` is evaluated from
fluid neighbors within `kernel.H` using 1st-order Moving Least Squares (MLS).

Returns `(pressure_force, viscous_force, surface_count)`.
"""
function mdbc_surface_stress_force(
    positions::AbstractVector{<:SVector{D}},
    velocities::AbstractVector{<:SVector{D}},
    densities::AbstractVector,
    types::AbstractVector,
    markers::AbstractVector,
    ghost_normals::AbstractVector{<:SVector{D}},
    body_marker,
    kernel::SPHKernelInstance{<:Any, D},
    constants;
    dynamic_viscosity::Real,
    fluid_type = 1,
    body_type = nothing,
) where {D}
    n = length(positions)
    length(velocities) == n || throw(DimensionMismatch("velocities length must match positions"))
    length(densities) == n || throw(DimensionMismatch("densities length must match positions"))
    length(types) == n || throw(DimensionMismatch("types length must match positions"))
    length(markers) == n || throw(DimensionMismatch("markers length must match positions"))
    length(ghost_normals) == n || throw(DimensionMismatch("ghost_normals length must match positions"))

    dx = Float64(constants.dx)
    H = Float64(kernel.H)
    H2 = H * H
    inv_h = Float64(kernel.h⁻¹)
    m0 = Float64(constants.m₀)
    c0 = Float64(constants.c₀)
    rho0 = Float64(constants.ρ₀)
    inv_rho0 = inv(rho0)
    bg_p = hasproperty(constants, :BackgroundPressure) ? Float64(constants.BackgroundPressure) : 0.0
    mu = Float64(dynamic_viscosity)
    dS = dx^(D - 1)
    fluid_code = Int(fluid_type)
    body_code = body_type === nothing ? nothing : Int(body_type)

    cell_of(x) = ntuple(d -> floor(Int, Float64(x[d]) / H), Val(D))
    fluid_cells = Dict{NTuple{D, Int}, Vector{Int}}()
    for j in eachindex(types)
        if Int(types[j]) == fluid_code
            push!(get!(() -> Int[], fluid_cells, cell_of(positions[j])), j)
        end
    end

    N = D + 1
    neighbor_offsets = CartesianIndices(ntuple(_ -> -1:1, Val(D)))
    fp = zero(SVector{D, Float64})
    fv = zero(SVector{D, Float64})
    surface_count = 0

    for i in eachindex(types)
        markers[i] == body_marker || continue
        (body_code === nothing || Int(types[i]) == body_code) || continue
        off = SVector{D, Float64}(ghost_normals[i])
        off_n = sqrt(sum(abs2, off))
        (1e-12 < off_n < 2.0 * dx) || continue

        surface_count += 1
        n_hat = off / off_n
        xw = SVector{D, Float64}(positions[i]) + 0.5 * off

        pi = EquationOfStateGamma7(Float64(densities[i]), c0, rho0, inv_rho0, bg_p)
        fp += (-pi * n_hat) * dS

        base_cell = cell_of(xw)
        M = zero(SMatrix{N, N, Float64})
        R = zero(SMatrix{N, D, Float64})
        for dcell in neighbor_offsets
            c = ntuple(d -> base_cell[d] + dcell[d], Val(D))
            nbs = get(fluid_cells, c, nothing)
            nbs === nothing && continue
            for j in nbs
                dxj = SVector{D, Float64}(positions[j]) - xw
                d2 = sum(abs2, dxj)
                (0.0 < d2 < H2) || continue
                q = sqrt(d2) * inv_h
                wj = Float64(Wᵢⱼ(kernel, q)) * (m0 / Float64(densities[j]))
                p = SVector{N, Float64}(1.0, dxj...)
                vj = SVector{D, Float64}(velocities[j])
                M += wj * (p * p')
                R += wj * (p * vj')
            end
        end

        if abs(det(M)) > 1e-24
            sol = inv(M) * R
            # sol[k + 1, a] = ∂v_a / ∂x_k, so grad_v[a, k] = sol[k + 1, a]
            grad_v = SMatrix{D, D, Float64}(ntuple(idx -> begin
                a = mod1(idx, D)
                k = cld(idx, D)
                sol[k + 1, a]
            end, Val(D * D)))
            tau = mu * (grad_v + grad_v')
            fv += (tau * n_hat) * dS
        end
    end

    return (pressure_force = fp, viscous_force = fv, surface_count = surface_count)
end

end
