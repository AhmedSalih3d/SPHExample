
module ProduceHDFVTK

Base.Experimental.@optlevel 1

"""
Utility functions for exporting simulation data to the VTKHDF file format.

Two modes are supported:

* **Static** – every simulation step is written to a new file.
* **Transient** – a single file is kept open and new steps are appended.

The functions in this module are fairly low level.  `SetupVTKOutput` is
the main entry point and returns closures for saving particle and grid
data during a simulation run.
"""

export SaveVTKHDF, GenerateGeometryStructure, GenerateStepStructure,
       AppendVTKHDFData, SavePolygonVTKHDF, SavePolygonMotionSequence,
       SaveCellGridVTKHDF, AppendVTKHDFGridData,
       GridGeometryBuffers, fill_grid_geometry!, GridFrameWriter, append_grid_frame!,
       PolyDataFrameWriter, append_frame!, flush_frames!, frames_written, frames_pending,
       buffered_frames, MAX_BUFFERED_FRAMES, fill_field!, fill_boundary_field!,
       SetupVTKOutput

    using HDF5
    using Meshes
    using StaticArrays
    using LinearAlgebra: cross, dot, norm

    using ..AuxiliaryFunctions: to_3d, to_3d!, components!
    using ..HDF5Append: extend!, extend_columns!, append_slice!, append_columns!
    using ..PolygonDrawing: ExtrudedPolygon, PolygonSurface, translate
    using ..SimulationGeometry: MotionDetails
    using ..SimulationMetaDataConfiguration: SimulationMetaData, NoMDBC, ClonedPressureBoundary
    using ..SimulationConstantsConfiguration: SimulationConstants
    using ..SimulationEquations: EquationOfStateGamma7, particle_pressure
    using ..DampingZones: DampingZone, DampingBox, DampingCylinder, UniformFlowZone, normalized_damping
    using ..SPHMeasurements: MeasurementConfig, has_measurements,
        resolve_measurements, MeasurementWriter, append_measurements!,
        flush_measurements!, measurement_block_names, MeasurementBlock,
        _flush_block!


    const idType = Int64
    const fType = Float64
    const DAMPING_ZONE_BLOCK = "DampingZones"
    const DAMPING_PROFILE_BLOCK = "DampingProfiles"
    const DAMPING_BLOCK_NAMES = (DAMPING_ZONE_BLOCK, DAMPING_PROFILE_BLOCK)

    # Name of the particle block when the file is a composite dataset.
    const PARTICLE_BLOCK = "Particles"
    const FLOATING_BLOCK = "FloatingBodies"
    const FLOATING_VARIABLES = ["Body", "GroupMarker", "Velocity", "Force", "Torque", "ForceMagnitude"]
    floating_output_variables(state) = hasproperty(state, :constraint_force) ?
        [FLOATING_VARIABLES; "ConstraintForce"; "ConstraintTorque"; "GravityForce"; "TotalForce";
            "ConstraintForceMagnitude"; "GravityForceMagnitude"; "TotalForceMagnitude"] : FLOATING_VARIABLES
    floating_3d(v::SVector{D,T}) where {D,T} = SVector{3,T}(ntuple(d -> d <= D ? v[d] : zero(T), 3))

    function floating_output_fields(state, markers)
        force = state.load_force
        torque = eltype(state.load_torque) <: Real ?
            [SVector(zero(t), zero(t), t) for t in state.load_torque] : state.load_torque
        fields = (collect(Int32, eachindex(markers)), markers, floating_3d.(state.velocity),
                floating_3d.(force), torque, norm.(force))
        if hasproperty(state, :constraint_force)
            total = force + state.constraint_force + state.gravity_force
            reaction_torque = eltype(state.constraint_torque) <: Real ?
                [SVector(zero(t),zero(t),t) for t in state.constraint_torque] : state.constraint_torque
            return (fields..., floating_3d.(state.constraint_force), reaction_torque, floating_3d.(state.gravity_force), floating_3d.(total),
                norm.(state.constraint_force), norm.(state.gravity_force), norm.(total))
        end
        return fields
    end

    function create_floating_block!(collection, state, markers)
        root = create_block(collection, FLOATING_BLOCK)
        fields = floating_output_fields(state, markers)
        variables = floating_output_variables(state)
        GenerateGeometryStructure(root, variables, fields...)
        GenerateStepStructure(root, variables, fields...)
        return root
    end

    function append_floating_frame!(root, time, state, markers)
        AppendVTKHDFData(root, time, floating_3d.(state.center), floating_output_variables(state),
            floating_output_fields(state, markers)...)
        return nothing
    end

    """Write an ASCII attribute `name => value` to `grp`."""
    function write_ascii_attribute(grp, name, value)
        dtype = HDF5.datatype(value)
        HDF5.API.h5t_set_cset(dtype.id, HDF5.API.H5T_CSET_ASCII)
        dspace = HDF5.dataspace(value)
        attr = HDF5.create_attribute(grp, name, dtype, dspace)
        HDF5.write_attribute(attr, dtype, value)
    end

    #---------------------------------------------------------------
    # Composite (MultiBlockDataSet) files
    #---------------------------------------------------------------
    #
    # With measurements, damping geometry or floating bodies the file holds several datasets, so
    # `/VTKHDF` becomes a `MultiBlockDataSet`: every dataset is a block group
    # directly below `/VTKHDF` with its own `Type` and `Version` attributes, and the
    # `Assembly` group describes the hierarchy with soft links to the blocks
    # (a plain subgroup is a nested multiblock). The specification requires
    # `/VTKHDF`, `Assembly` and its nodes to track link creation order, which
    # the reader uses to order the blocks. `MultiBlockDataSet` is used rather
    # than `PartitionedDataSetCollection` because ParaView 6.1's reader
    # produces an empty `Plot Data Over Time` for temporal collections.

    """
        create_collection_root(file) -> HDF5.Group

    Create `/VTKHDF` as a `MultiBlockDataSet` in `file`.
    """
    function create_collection_root(file::HDF5.File)
        root = HDF5.create_group(file, "VTKHDF"; track_order = true)
        HDF5.attrs(root)["Version"] = Int32.([2, 3])
        write_ascii_attribute(root, "Type", "MultiBlockDataSet")
        return root
    end

    """
        create_block(root, name) -> HDF5.Group

    Create the block group `name` in the composite `root`. The caller writes
    the `Type` and `Version` attributes of the block (see
    `GenerateGeometryStructure`).
    """
    function create_block(root::HDF5.Group, name::AbstractString)
        return HDF5.create_group(root, name)
    end

    # Soft link `name` in the assembly node `node` to the block `/VTKHDF/name`.
    function link_block!(node::HDF5.Group, name::AbstractString)
        HDF5.API.h5l_create_soft(
            "/VTKHDF/" * name, node, name, HDF5.API.H5P_DEFAULT, HDF5.API.H5P_DEFAULT,
        )
        return node
    end

    """
        write_assembly!(root, particle_block, measurement_blocks)

    Write the `Assembly` of the collection `root`: the particle block at the
    top level, geometry blocks alongside it, and measurement blocks below a
    `Measurements` node.
    """
    function write_assembly!(root::HDF5.Group, particle_block::AbstractString,
                             measurement_blocks; geometry_blocks = String[])
        assembly = HDF5.create_group(root, "Assembly"; track_order = true)
        try
            link_block!(assembly, particle_block)
            foreach(name -> link_block!(assembly, name), geometry_blocks)
            if !isempty(measurement_blocks)
                node = HDF5.create_group(assembly, "Measurements"; track_order = true)
                try
                    foreach(name -> link_block!(node, name), measurement_blocks)
                finally
                    close(node)
                end
            end
        finally
            close(assembly)
        end
        return root
    end

    # Point data arguments are either vectors (of scalars or `SVector`s) or a
    # preallocated `3 × N` component matrix (see `components!`). These helpers
    # give the number of points, the components per point, the component type
    # and the data in the layout of the file for both forms; `component_view`
    # reinterprets a vector without copying (whole dataset writes),
    # `component_data` copies a vector of `SVector`s (hyperslab writes).
    npoints(arg::AbstractMatrix)        = size(arg, 2)
    npoints(arg::AbstractVector)        = length(arg)
    ncomponents(arg::AbstractMatrix)    = size(arg, 1)
    ncomponents(arg::AbstractVector)    = eltype(arg) <: StaticVector ? 3 : 1
    component_type(arg::AbstractArray)  = eltype(eltype(arg))
    component_view(arg::AbstractMatrix) = arg
    component_view(arg::AbstractVector) = reinterpret(reshape, component_type(arg), arg)
    component_data(arg::AbstractMatrix) = arg
    component_data(arg::AbstractVector) = ncomponents(arg) == 3 ? stack(arg) : arg

    # Edge length of the exported cells: `H` divided by the number of cells
    # per support radius of the GPU grid (`GPUCellSubdivision`).
    grid_cell_edge(SimKernel, SimMetaData) = SimKernel.H / SimMetaData.GPUCellSubdivision

    """
    Compute points and connectivity for a nonempty vector of 2D or 3D cells.
    Returns `(points, connectivity, offsets, cell_types, cell_data, dims)`, with
    `points::Vector{SVector{3, Float64}}`, using `fill_grid_geometry!` for the
    geometry calculations.
    """
    function compute_grid_geometry(cell_edge::Real, UniqueCells::AbstractVector{CartesianIndex{D}}) where {D}
        isempty(UniqueCells) && throw(ArgumentError("UniqueCells must not be empty"))
        buf = GridGeometryBuffers()
        fill_grid_geometry!(buf, cell_edge, UniqueCells)
        points = collect(reinterpret(SVector{3, Float64}, vec(buf.points)))
        return points, buf.connectivity, buf.offsets, buf.types, buf.cell_data, D
    end

    function SaveVTKHDF(fid_vector, index, filepath, points, variable_names = String[], args...;
                        damping_geometry = nothing, floating_frame = nothing,
                        simulation_metadata::Union{Nothing, String} = nothing)
        @assert length(variable_names) == length(args) "Same number of variable_names as args is necessary"
        io = h5open(filepath, "w")
        try
            collection = nothing
            gtop = if damping_geometry === nothing && floating_frame === nothing
                HDF5.create_group(io, "VTKHDF")
            else
                collection = create_collection_root(io)
                create_block(collection, PARTICLE_BLOCK)
            end
            if simulation_metadata !== nothing
                HDF5.attributes(collection === nothing ? gtop : collection)["SPHExampleMetaData"] = simulation_metadata
            end

            HDF5.attrs(gtop)["Version"] = [2, 3]
            write_ascii_attribute(gtop, "Type", "PolyData")

            # Points
            np = npoints(points)
            gtop["NumberOfPoints"] = [np]
            gtop["Points"] = component_view(points)

            # Point data
            let g = HDF5.create_group(gtop, "PointData")
                for i ∈ eachindex(variable_names)
                    g[variable_names[i]] = component_view(args[i])
                end
            end

            # Vertices: 1 point per cell
            let g = HDF5.create_group(gtop, "Vertices")
                g["NumberOfCells"] = [np]
                g["NumberOfConnectivityIds"] = [np]
                g["Connectivity"] = collect(0:(np - 1))
                g["Offsets"] = collect(0:np)
                close(g)
            end

            # Empty groups for unused cell types
            for type ∈ ("Lines", "Polygons", "Strips")
                gempty = HDF5.create_group(gtop, type)
                gempty["NumberOfCells"] = [0]
                gempty["NumberOfConnectivityIds"] = [0]
                gempty["Connectivity"] = Int[]
                gempty["Offsets"] = [0]
                close(gempty)
            end

            if damping_geometry !== nothing
                _write_static_lines_block!(
                    collection, DAMPING_ZONE_BLOCK,
                    damping_geometry.zone_points, damping_geometry.zone_connectivity,
                    damping_geometry.zone_offsets,
                    [
                        "NormalizedDamping" => damping_geometry.zone_weights,
                        "ZoneId" => damping_geometry.zone_ids,
                    ],
                    damping_geometry.zone_attributes,
                )
                _write_static_lines_block!(
                    collection, DAMPING_PROFILE_BLOCK,
                    damping_geometry.profile_points, damping_geometry.profile_connectivity,
                    damping_geometry.profile_offsets,
                    [
                        "NormalizedDamping" => damping_geometry.profile_weights,
                        "ZoneId" => damping_geometry.profile_zone_ids,
                    ],
                    damping_geometry.profile_attributes,
                )
            end

            if floating_frame !== nothing
                (; state, markers, time) = floating_frame
                root = create_floating_block!(collection, state, markers)
                append_floating_frame!(root, time, state, markers)
                close(root)
            end
            if collection !== nothing
                blocks = damping_geometry === nothing ? String[] : collect(DAMPING_BLOCK_NAMES)
                floating_frame === nothing || push!(blocks, FLOATING_BLOCK)
                write_assembly!(collection, PARTICLE_BLOCK, String[]; geometry_blocks = blocks)
            end

            fid_vector[index] = io
        catch
            isopen(io) && close(io)
            rethrow()
        end
    end

    """
        SaveVTKHDF(filepath, points, variable_names = String[], args...)

    Write one static `PolyData` file of vertices (one cell per point) with the
    point data `variable_names => args` and close it. Returns `filepath`.
    """
    function SaveVTKHDF(filepath::AbstractString, points, variable_names = String[], args...;
                        damping_geometry = nothing)
        files = Vector{HDF5.File}(undef, 1)
        SaveVTKHDF(files, 1, filepath, points, variable_names, args...;
            damping_geometry)
        close(files[1])
        return filepath
    end

    """
        SavePolygonVTKHDF(filepath, regions)

    Write the polygons of the named tuple `regions` as one static VTKHDF
    `PolyData` file. Every region is a `PolyArea`, a `Multi` of `PolyArea`s, an
    `ExtrudedPolygon` (see `prism`), `PolygonSurface`, or a tuple or vector of those. Convex
    polygons without holes are written as single polygon cells. Concave
    polygons and polygons with holes are triangulated with constrained
    Delaunay to preserve their actual area. Prisms are written as closed
    surfaces with polygonal caps when convex, triangulated caps otherwise, and
    quad sides. The cells carry the position of their region in the tuple in
    the cell data array `Region`. 2D coordinates are written in the XY plane
    with `z = 0`. Returns `filepath`.
    """
    function SavePolygonVTKHDF(filepath::AbstractString, @nospecialize(regions::NamedTuple))
        isempty(regions) && throw(ArgumentError("at least one polygon region is required"))
        return _save_polygon_vtkhdf_impl(String(filepath), Any[r for r in values(regions)])
    end

    @noinline function _save_polygon_vtkhdf_impl(filepath::String, regions::Vector{Any})
        points, connectivity, offsets, region_ids = polygonal_regions(regions)

        mkpath(dirname(abspath(filepath)))
        h5open(filepath, "w") do io
            root = HDF5.create_group(io, "VTKHDF")
            HDF5.attrs(root)["Version"] = Int32[2, 3]
            write_ascii_attribute(root, "Type", "PolyData")
            root["NumberOfPoints"] = [length(points)]
            root["Points"]         = stack(points)

            write_polydata_cells(root, "Polygons", connectivity, offsets)
            for cell_type in ("Vertices", "Lines", "Strips")
                write_polydata_cells(root, cell_type, Int64[], Int64[0])
            end
            HDF5.create_group(root, "CellData")["Region"] = region_ids
        end
        return filepath
    end

    """
        SavePolygonMotionSequence(filepath, regions; motions, times,
            block_name=nothing, cell_fields=(;))

    Write a transient VTKHDF `PolyData` file containing polygon regions at
    `times`. `filepath` must end in `.vtkhdf`.
    `regions` is a named tuple of polygon geometries accepted by
    `SavePolygonVTKHDF`; `motions` maps the names of translating regions to
    `MotionDetails` or a callable `(reference_position, time) -> position`.
    Callables receive a three-component reference point (flat polygons use
    the XY plane) and return two or three finite world coordinates. This
    supports rigid rotations, histories and hierarchies without coupling the
    geometry writer to a particular motion model. Unmapped regions remain fixed.

    `cell_fields` maps array names to callables `(region_name, time) -> value`.
    A value is a finite real scalar or a two/three-component real vector;
    two-component vectors are padded with zero in Z. Each value is repeated
    over that region's cells at the given frame. These temporal cell arrays
    support force colouring and other geometry diagnostics. `Region` is reserved.

    `MotionDetails` positions follow the prescribed constant velocity from simulation time
    zero, clipped to each motion's start time and duration. Regions whose
    motion has `MoveParticles = false` remain stationary. This previews the
    commanded geometry motion without running the solver or predicting fluid
    interactions. `times` must contain at least two finite, nonnegative,
    strictly increasing simulation times. With `block_name`, add the geometry
    to an existing temporal particle file as a named multiblock. Its times must
    match the particle frames exactly; particle datasets are moved within the
    file without copying. Existing blocks are preserved. Returns `filepath`.
    """
    function SavePolygonMotionSequence(filepath::AbstractString, @nospecialize(regions::NamedTuple);
                                       @nospecialize(motions::NamedTuple),
                                       times::AbstractVector{<:Real},
                                       block_name::Union{Nothing,AbstractString} = nothing,
                                       @nospecialize(cell_fields::NamedTuple = (;)))
        isempty(regions) && throw(ArgumentError("at least one polygon region is required"))
        isempty(motions) && throw(ArgumentError("at least one moving region is required"))
        region_keys = Symbol[k for k in keys(regions)]
        region_vals = Any[v for v in values(regions)]
        motion_map = Dict{Symbol, Any}(k => v for (k, v) in pairs(motions))
        cf_pairs = Pair{Symbol, Any}[k => v for (k, v) in pairs(cell_fields)]
        return _save_polygon_motion_impl(String(filepath), region_keys, region_vals, motion_map,
                                         Float64.(times), block_name === nothing ? nothing : String(block_name), cf_pairs)
    end

    @noinline function _save_polygon_motion_impl(filepath::String, region_keys::Vector{Symbol}, region_vals::Vector{Any},
                                                 motion_map::Dict{Symbol, Any}, frame_times::Vector{Float64},
                                                 block_name::Union{Nothing, String}, cf_pairs::Vector{Pair{Symbol, Any}})
        lowercase(splitext(filepath)[2]) == ".vtkhdf" ||
            throw(ArgumentError("motion sequence filepath must have a .vtkhdf extension"))

        length(frame_times) >= 2 ||
            throw(ArgumentError("at least two frame times are required"))
        previous_time = -Inf
        for time in frame_times
            isfinite(time) ||
                throw(ArgumentError("frame times must be finite, got $time"))
            time >= 0 ||
                throw(ArgumentError("frame times must be nonnegative, got $time"))
            time > previous_time ||
                throw(ArgumentError("frame times must be strictly increasing"))
            previous_time = time
        end

        region_key_set = Set(region_keys)
        for (name, motion) in motion_map
            name in region_key_set ||
                throw(ArgumentError("motion refers to unknown region `$(name)`"))
            if motion isa MotionDetails
                validate_preview_motion(name, motion)
            elseif !applicable(motion, SVector(0.0, 0.0, 0.0), first(frame_times))
                throw(ArgumentError("motion for region `$(name)` must be MotionDetails or a callable (reference_position, time)"))
            end
        end

        point_regions = Int[]
        points, connectivity, offsets, region_ids = polygonal_regions(region_vals; point_regions)
        npoints = length(points)
        ncells = length(region_ids)
        nconnectivity = length(connectivity)
        nsteps = length(frame_times)
        positions = Matrix{Float64}(undef, 3, npoints * nsteps)
        step_connectivity = Vector{Int64}(undef, nconnectivity * nsteps)
        step_offsets = Vector{Int64}(undef, length(offsets) * nsteps)
        step_regions = Vector{Int32}(undef, ncells * nsteps)
        field_data = Dict{String,Union{Vector{Float64},Matrix{Float64}}}()
        for (name, field) in cf_pairs
            array_name = String(name)
            !isempty(array_name) && !occursin('/',array_name) && array_name != "Region" ||
                throw(ArgumentError("cell field names must be nonempty, contain no slash and differ from Region"))
            applicable(field,first(region_keys),first(frame_times)) ||
                throw(ArgumentError("cell field `$name` must be callable as (region_name, time)"))
            sample = preview_cell_field(field(first(region_keys),first(frame_times)),name,first(frame_times))
            field_data[array_name] = sample isa Real ? Vector{Float64}(undef,ncells*nsteps) : Matrix{Float64}(undef,3,ncells*nsteps)
        end

        for (step, time) in enumerate(frame_times)
            frame_points = copy(points)
            for i in eachindex(points)
                region = point_regions[i]
                region == 0 && continue
                name = region_keys[region]
                haskey(motion_map, name) || continue
                motion = motion_map[name]
                value = if motion isa MotionDetails
                    displacement = motion.MoveParticles ? preview_displacement(motion, time) : zero(motion.Direction)
                    points[i] + preview_point(displacement, name, time)
                else
                    preview_point(motion(points[i], time), name, time)
                end
                all(isfinite, value) || throw(ArgumentError("motion for region `$name` is nonfinite at time $time"))
                frame_points[i] = value
            end

            point_columns = ((step - 1) * npoints + 1):(step * npoints)
            connectivity_rows = ((step - 1) * nconnectivity + 1):(step * nconnectivity)
            offset_rows = ((step - 1) * length(offsets) + 1):(step * length(offsets))
            region_rows = ((step - 1) * ncells + 1):(step * ncells)
            positions[:, point_columns] = stack(frame_points)
            step_connectivity[connectivity_rows] = connectivity
            step_offsets[offset_rows] = offsets
            step_regions[region_rows] = region_ids
            for (name, field) in cf_pairs
                samples = [preview_cell_field(field(region,time),name,time) for region in region_keys]
                data = field_data[String(name)]
                all(value -> (value isa Real) == (data isa Vector),samples) ||
                    throw(ArgumentError("cell field `$name` must keep the same scalar/vector shape at every region and time"))
                if data isa Vector
                    data[region_rows] = samples[region_ids]
                else
                    data[:,region_rows] = stack(samples[region_ids])
                end
            end
        end

        output_path = abspath(filepath)
        mkpath(dirname(output_path))
        h5open(output_path, block_name === nothing ? "w" : "r+") do io
            root = block_name === nothing ? HDF5.create_group(io, "VTKHDF") :
                add_temporal_geometry_block!(io, block_name, frame_times)
            HDF5.attrs(root)["Version"] = Int64[2, 5]
            write_ascii_attribute(root, "Type", "PolyData")
            root["Points"] = positions
            root["NumberOfPoints"] = fill(Int64(npoints), nsteps)

            empty_offsets = zeros(Int64, nsteps)
            write_temporal_polydata_cells(
                root, "Vertices", 0, 0, Int64[], empty_offsets, nsteps,
            )
            write_temporal_polydata_cells(
                root, "Lines", 0, 0, Int64[], empty_offsets, nsteps,
            )
            write_temporal_polydata_cells(
                root, "Polygons", ncells, nconnectivity, step_connectivity,
                step_offsets, nsteps,
            )
            write_temporal_polydata_cells(
                root, "Strips", 0, 0, Int64[], empty_offsets, nsteps,
            )

            cell_data = HDF5.create_group(root, "CellData")
            cell_data["Region"] = step_regions
            for (name, data) in field_data
                cell_data[name] = data
            end

            steps = HDF5.create_group(root, "Steps")
            HDF5.attrs(steps)["NSteps"] = Int64(nsteps)
            steps["Values"] = frame_times
            steps["PointOffsets"] = Int64.(0:npoints:(nsteps - 1) * npoints)
            steps["PartOffsets"] = zeros(Int64, nsteps)
            steps["CellOffsets"] = zeros(Int64, 4, nsteps)
            connectivity_offsets = zeros(Int64, 4, nsteps)
            for step in 1:nsteps
                connectivity_offsets[3, step] = (step - 1) * nconnectivity
            end
            steps["ConnectivityIdOffsets"] = connectivity_offsets

            cell_data_offsets = HDF5.create_group(steps, "CellDataOffsets")
            cell_data_offsets["Region"] = Int64.(0:ncells:(nsteps - 1) * ncells)
            for name in keys(field_data)
                cell_data_offsets[name] = Int64.(0:ncells:(nsteps - 1) * ncells)
            end
        end
        return filepath
    end

    function preview_cell_field(value,name,time)
        if value isa Real
            scalar = Float64(value)
            isfinite(scalar) || throw(ArgumentError("cell field `$name` is nonfinite at time $time"))
            return scalar
        end
        value isa Union{Tuple,AbstractVector} && length(value) in (2,3) && all(x -> x isa Real,value) ||
            throw(ArgumentError("cell field `$name` must return a real scalar or a two/three-component real vector"))
        vector = length(value) == 2 ? SVector{3,Float64}(value[1],value[2],0) : SVector{3,Float64}(value)
        all(isfinite,vector) || throw(ArgumentError("cell field `$name` is nonfinite at time $time"))
        return vector
    end

    function add_temporal_geometry_block!(io, name, frame_times)
        if isempty(name) || occursin('/', name) || name in (PARTICLE_BLOCK, "Assembly")
            throw(ArgumentError("geometry block name must be a nonempty, unreserved group name"))
        end
        root = io["VTKHDF"]
        kind = HDF5.read_attribute(root, "Type")
        kind in ("PolyData", "MultiBlockDataSet") ||
            throw(ArgumentError("geometry requires a temporal particle PolyData or MultiBlockDataSet file"))
        particle_root = kind == "PolyData" ? root : root[PARTICLE_BLOCK]
        read(particle_root["Steps/Values"]) == frame_times ||
            throw(ArgumentError("geometry times must match the saved particle frames"))
        if kind == "PolyData"
            close(root)
            HDF5.move_link(io, "VTKHDF", io, "_ParticleGeometry")
            root = create_collection_root(io)
            HDF5.move_link(io, "_ParticleGeometry", root, PARTICLE_BLOCK)
            write_assembly!(root, PARTICLE_BLOCK, String[])
        else
            close(particle_root)
            haskey(root, name) && throw(ArgumentError("geometry block `$name` already exists"))
        end
        block = create_block(root, name)
        assembly = root["Assembly"]
        link_block!(assembly, name)
        close(assembly)
        close(root)
        return block
    end

    function preview_point(value, name, time)
        (value isa Tuple || value isa AbstractVector) && length(value) in (2, 3) &&
            all(x -> x isa Real && isfinite(x), value) ||
            throw(ArgumentError("motion for region `$name` must return two or three finite coordinates at time $time"))
        return length(value) == 2 ? SVector{3,Float64}(value[1], value[2], 0.0) : SVector{3,Float64}(value)
    end

    function validate_preview_motion(name, motion::MotionDetails)
        velocity = Float64(motion.Velocity)
        start_time = Float64(motion.StartTime)
        duration = Float64(motion.Duration)
        all(isfinite, (velocity, start_time, duration)) ||
            throw(ArgumentError("motion for region `$(name)` must use finite values"))
        duration >= 0 ||
            throw(ArgumentError("motion duration for region `$(name)` must be nonnegative"))
        isfinite(start_time + duration) ||
            throw(ArgumentError("motion end time for region `$(name)` must be finite"))
        length(motion.Direction) in (2, 3) ||
            throw(ArgumentError("motion direction for region `$(name)` must have 2 or 3 components"))
        all(component -> isfinite(Float64(component)), motion.Direction) ||
            throw(ArgumentError("motion direction for region `$(name)` must be finite"))
        return nothing
    end

    function polygon_regions_at_time(regions::NamedTuple, motions::NamedTuple, time)
        shapes = map(keys(regions)) do name
            shape = getproperty(regions, name)
            if !hasproperty(motions, name)
                shape
            else
                motion = getproperty(motions, name)
                motion.MoveParticles ?
                    translate_polygon_region(shape, preview_displacement(motion, time)) :
                    shape
            end
        end
        return NamedTuple{keys(regions)}(shapes)
    end

    function write_temporal_polydata_cells(
        root, name, ncells, nconnectivity, connectivity, offsets, nsteps,
    )
        group = HDF5.create_group(root, name)
        group["NumberOfCells"] = fill(Int64(ncells), nsteps)
        group["NumberOfConnectivityIds"] = fill(Int64(nconnectivity), nsteps)
        group["Connectivity"] = connectivity
        group["Offsets"] = offsets
        return group
    end

    function preview_displacement(motion::MotionDetails, time)
        start_time = Float64(motion.StartTime)
        end_time = start_time + Float64(motion.Duration)
        active_start = max(start_time, 0.0)
        elapsed = max(0.0, min(time, end_time) - active_start)
        return (Float64(motion.Velocity) * elapsed) .* Float64.(motion.Direction)
    end

    function translate_polygon_region(region, displacement)
        if region isa Tuple || region isa AbstractVector
            return map(shape -> translate_polygon_region(shape, displacement), region)
        end
        return translate(region, displacement)
    end

    const _TRIANGULATOR = Ref{Any}(discretize)

    @noinline function _triangulate_polygon(@nospecialize(polygon))
        return _TRIANGULATOR[](polygon, DelaunayTriangulation())
    end

    """
    Convert the polygons of all `regions` into one point list with VTK style
    (zero based) connectivity and offsets. Convex polygons without holes are
    kept as single cells; concave or holed polygons are triangulated with
    constrained Delaunay. Convex prism caps are single cells, while concave or
    holed caps are triangulated; prism sides are quads.
    """
    @noinline function polygonal_regions(@nospecialize(regions); point_regions = nothing)
        points       = SVector{3, Float64}[]
        connectivity = Int64[]
        offsets      = Int64[0]
        region_ids   = Int32[]

        add_cell!(ids, id) = begin
            append!(connectivity, ids .- 1)
            push!(offsets, length(connectivity))
            push!(region_ids, id)
        end
        record_points!(start, id) = point_regions === nothing ? nothing :
            append!(point_regions, fill(id, length(points)-start))

        for (id, region) in enumerate(regions), (polygon, z) in surfaces_of(region)
            surface_start = length(points)
            if polygon isa PolygonSurface
                first_point = length(points)
                append!(points, polygon.points)
                for face in polygon.faces
                    add_cell!(first_point .+ face, id)
                end
                record_points!(surface_start, id)
                continue
            end
            polygon_rings = collect(rings(polygon))
            base_z      = z === nothing ? 0.0 : z[1]

            if length(polygon_rings) == 1 && isconvex(polygon)
                ring = only(polygon_rings)
                if z === nothing
                    ids = append_ring_points!(points, ring, base_z)
                    add_cell!(counter_clockwise(points, ids), id)
                    record_points!(surface_start, id)
                    continue
                end

                bottom_ids = append_ring_points!(points, ring, z[1])
                top_ids = append_ring_points!(points, ring, z[2])
                add_cell!(reverse(counter_clockwise(points, bottom_ids)), id)
                add_cell!(counter_clockwise(points, top_ids), id)
                for i in eachindex(bottom_ids)
                    next = mod1(i + 1, length(bottom_ids))
                    add_cell!([bottom_ids[i], bottom_ids[next], top_ids[next],
                               top_ids[i]], id)
                end
                record_points!(surface_start, id)
                continue
            end

            # Constrained triangulation keeps concavities and holes empty.
            mesh        = _triangulate_polygon(polygon)
            first_point = length(points)
            for vertex in vertices(mesh)
                x, y = Meshes.ustrip.(to(vertex))
                push!(points, SVector(x, y, base_z))
            end
            for triangle in elements(topology(mesh))
                ids = first_point .+ collect(indices(triangle))
                nondegenerate_cell(points, ids) || continue
                ids = counter_clockwise(points, ids)
                # A prism's bottom lid faces down.
                add_cell!(z === nothing ? ids : reverse(ids), id)
            end
            if z === nothing
                record_points!(surface_start, id)
                continue
            end

            # Prism: a triangulated top lid and one quad per outline edge.
            top_first = length(points)
            for k in 1:nvertices(mesh)
                bottom = points[first_point + k]
                push!(points, SVector(bottom[1], bottom[2], z[2]))
            end
            for triangle in elements(topology(mesh))
                ids = top_first .+ collect(indices(triangle))
                nondegenerate_cell(points, ids) || continue
                add_cell!(counter_clockwise(points, ids), id)
            end
            for ring in rings(polygon), segment in segments(ring)
                a, b = (Meshes.ustrip.(to(v)) for v in vertices(segment))
                corner = length(points)
                push!(points, SVector(a[1], a[2], z[1]), SVector(b[1], b[2], z[1]),
                              SVector(b[1], b[2], z[2]), SVector(a[1], a[2], z[2]))
                add_cell!(corner .+ [1, 2, 3, 4], id)
            end
            record_points!(surface_start, id)
        end
        isempty(points) && throw(ArgumentError("polygon regions have no points"))
        return points, connectivity, offsets, region_ids
    end

    function append_ring_points!(points, ring, z)
        first_point = length(points)
        for vertex in vertices(ring)
            x, y = Meshes.ustrip.(to(vertex))
            push!(points, SVector(x, y, z))
        end
        return collect((first_point + 1):length(points))
    end

    # `(polygon, nothing)` for flat polygons, `(polygon, (bottom, top))` for prisms.
    surfaces_of(region::PolyArea) = ((region, nothing),)
    surfaces_of(region::PolygonSurface) = ((region, nothing),)
    surfaces_of(region::Multi) =
        ((p, nothing) for p in polygons_of_multi(parent(region)))
    surfaces_of(region::ExtrudedPolygon) =
        ((p, (region.bottom, region.top)) for (p, _) in surfaces_of(region.base))
    function surfaces_of(region::Union{Tuple, AbstractVector})
        isempty(region) && throw(ArgumentError("polygon regions cannot be empty"))
        return Iterators.flatten(map(surfaces_of, collect(region)))
    end
    surfaces_of(region) =
        throw(ArgumentError("each region must be a PolyArea, a Multi of PolyAreas, an " *
                            "ExtrudedPolygon, PolygonSurface or a tuple or vector of those, got $(typeof(region))"))

    function polygons_of_multi(polygons)
        isempty(polygons) && throw(ArgumentError("polygon regions cannot be empty"))
        all(p -> p isa PolyArea, polygons) ||
            throw(ArgumentError("Multi regions may only contain PolyAreas"))
        return polygons
    end

    function twice_signed_area(points, ids)
        return sum(
            points[ids[i]][1] * points[ids[mod1(i + 1, length(ids))]][2] -
            points[ids[mod1(i + 1, length(ids))]][1] * points[ids[i]][2]
            for i in eachindex(ids)
        )
    end

    # Bridge triangulation can leave zero-area slivers that are not valid VTK cells.
    function nondegenerate_cell(points, ids)
        twice_area = twice_signed_area(points, ids)
        origin = points[first(ids)][1:2]
        scale = maximum(maximum(abs, points[id][1:2] - origin) for id in ids)
        return abs(twice_area) > 64 * eps(Float64) * scale^2
    end

    # One based polygon `ids` into `points`, reversed if its XY area is clockwise.
    function counter_clockwise(points, ids)
        twice_area = twice_signed_area(points, ids)
        return twice_area < 0 ? reverse(ids) : ids
    end

    """Write one PolyData connectivity group (`Vertices`, `Lines`, `Polygons` or `Strips`)."""
    function write_polydata_cells(root, name, connectivity, offsets)
        group = HDF5.create_group(root, name)
        group["NumberOfCells"]           = [length(offsets) - 1]
        group["NumberOfConnectivityIds"] = [length(connectivity)]
        group["Connectivity"]            = connectivity
        group["Offsets"]                 = offsets
        return group
    end

    function _write_static_lines_block!(
            root::HDF5.Group, name::AbstractString, points::AbstractMatrix,
            connectivity, offsets, point_arrays, attributes,
        )
        block = create_block(root, name)
        try
            HDF5.attrs(block)["Version"] = Int32[2, 3]
            write_ascii_attribute(block, "Type", "PolyData")
            for (key, value) in attributes
                value isa AbstractString ?
                    write_ascii_attribute(block, key, value) :
                    (HDF5.attrs(block)[key] = value)
            end
            block["NumberOfPoints"] = [size(points, 2)]
            block["Points"] = points

            for topology in ("Vertices", "Lines", "Polygons", "Strips")
                cells = topology == "Lines" ? connectivity : Int64[]
                cell_offsets = topology == "Lines" ? offsets : Int64[0]
                close(write_polydata_cells(block, topology, cells, cell_offsets))
            end

            point_data = HDF5.create_group(block, "PointData")
            try
                for (array_name, values) in point_arrays
                    point_data[array_name] = values
                end
            finally
                close(point_data)
            end
        finally
            close(block)
        end
        return root
    end


    function GenerateGeometryStructure(root, variable_names = String[], args...; chunk_size = 100, vtk_file_type = "PolyData", idType = Int64, fType = Float64,
                                       count_chunk_size = 1000)
        @assert length(variable_names) == length(args) "Same number of variable_names as args is necessary"
        # Write version of VTKHDF format as an attribute
        HDF5.attrs(root)["Version"] = Int32.([2, 3])

        write_ascii_attribute(root, "Type", vtk_file_type)

        # `chunk_size` chunks the per point datasets; the datasets with one
        # entry per frame (the point counts and the connectivity groups of the
        # PolyData) take `count_chunk_size`, since a chunk is stored whole even
        # when only a few entries are used.
        NumberOfPoints = HDF5.create_dataset(root, "NumberOfPoints" , idType , ((0,),(-1,)), chunk=(count_chunk_size,))
        Points         = HDF5.create_dataset(root, "Points"         , fType  , ((3,0), (3,-1)), chunk=(3,chunk_size))

        if vtk_file_type == "PolyData"
            connectivities = ["Vertices", "Lines", "Polygons", "Strips"]
            for connect in connectivities
                group = HDF5.create_group(root, connect)

                NumberOfConnectivityIds = HDF5.create_dataset(group, "NumberOfConnectivityIds", idType, ((0,),(-1,)), chunk=(count_chunk_size,) )
                NumberOfCells           = HDF5.create_dataset(group, "NumberOfCells", idType, ((0,),(-1,)), chunk=(count_chunk_size,) )
                Offsets                 = HDF5.create_dataset(group, "Offsets", idType, ((0,),(-1,)), chunk=(count_chunk_size,) )
                Connectivity            = HDF5.create_dataset(group, "Connectivity", idType, ((0,),(-1,)), chunk=(count_chunk_size,) )
            end

            pData = HDF5.create_group(root, "PointData")

            for i ∈ eachindex(variable_names)
                var_name = variable_names[i]
                arg      = args[i]
                arg_val_type   = component_type(arg)
                arg_val_length = ncomponents(arg)

                if arg_val_length == 3
                    HDF5.create_dataset(pData, var_name, arg_val_type, ((3,0),(3,-1)), chunk=(3,chunk_size))
                else
                    HDF5.create_dataset(pData, var_name, arg_val_type, ((0,),(-1,)), chunk=(chunk_size,))
                end
            end
        elseif vtk_file_type == "UnstructuredGrid"
            HDF5.create_dataset(root, "Connectivity" , idType , ((0,),(-1,)), chunk=(chunk_size,))
            HDF5.create_dataset(root, "NumberOfCells" , idType , ((0,),(-1,)), chunk=(chunk_size,))
            HDF5.create_dataset(root, "NumberOfConnectivityIds" , idType , ((0,),(-1,)), chunk=(chunk_size,))
            HDF5.create_dataset(root, "Offsets" , idType , ((0,),(-1,)), chunk=(chunk_size,))
            HDF5.create_dataset(root, "Types" , UInt8 , ((0,),(-1,)), chunk=(chunk_size,)) #Must be UInt8
            
            FieldData = HDF5.create_group(root, "FieldData") #Currently just empty group

            CellData = HDF5.create_group(root, "CellData")
            HDF5.create_dataset(CellData, "CellData" , idType , ((0,),(-1,)), chunk=(chunk_size,))
        end

        return nothing
    end

    function GenerateStepStructure(root,  variable_names = String[], args...; vtk_file_type = "PolyData", chunk_size = 1000)
        steps = HDF5.create_group(root, "Steps")
    
        NSteps, _ = HDF5.create_attribute(steps, "NSteps", Int32)
    
        Values = HDF5.create_dataset(steps, "Values", fType , ((0,),(-1,)), chunk=(chunk_size,))
    
        singleDSs = ["PartOffsets", "NumberOfParts", "PointOffsets"]
        for name in singleDSs
            HDF5.create_dataset(steps, name, idType, ((0,),(-1,)), chunk=(chunk_size,))
        end
    
        if vtk_file_type == "PolyData"
            nTopoDSs = ["CellOffsets", "ConnectivityIdOffsets"]
            for name in nTopoDSs
                HDF5.create_dataset(steps, name, idType, ((4,0),(4, -1)), chunk=(4, chunk_size))
            end
        elseif vtk_file_type == "UnstructuredGrid"
            nTopoDSs = ["CellOffsets", "ConnectivityIdOffsets"]
            for name in nTopoDSs
                HDF5.create_dataset(steps, name, idType, ((0,),(-1,)), chunk=(chunk_size,))
            end
        end
            
        pData = HDF5.create_group(steps, "PointDataOffsets")


        for i ∈ eachindex(variable_names)
            var_name = variable_names[i]

            HDF5.create_dataset(pData, var_name, idType, ((0,),(-1,)), chunk=(chunk_size,))
        end
    
    end

    function AppendVTKHDFData(root, newStep, Positions, variable_names, args...)
        steps = root["Steps"]

        # To update attributes, this is the best way I've found so far
        old_NSteps = HDF5.read_attribute(steps, "NSteps")
        steps_attr_dict = attributes(steps)
        NSteps = steps_attr_dict["NSteps"]
        write_attribute(NSteps,HDF5.datatype(idType), old_NSteps + 1)

        HDF5.set_extent_dims(steps["Values"], (length(steps["Values"]) + 1,))
        steps["Values"][end] = newStep

        PointsStartIndex = size(root["Points"])[2] + 1
        PositionLength   = npoints(Positions)

        HDF5.set_extent_dims(root["Points"], (ncomponents(Positions), size(root["Points"])[2] + PositionLength))
        root["Points"][:, PointsStartIndex:(PointsStartIndex+PositionLength-1)] = component_data(Positions)

        HDF5.set_extent_dims(steps["PointOffsets"], (length(steps["PointOffsets"]) + 1,))
        steps["PointOffsets"][end] = PointsStartIndex - 1

        HDF5.set_extent_dims(root["NumberOfPoints"], (length(root["NumberOfPoints"]) + 1,))
        root["NumberOfPoints"][end] = PositionLength

        NumberOfPartsStartIndex = length(steps["NumberOfParts"]) + 1
        HDF5.set_extent_dims(steps["NumberOfParts"], (length(steps["NumberOfParts"]) + 1,))
        steps["NumberOfParts"][NumberOfPartsStartIndex] = 1

        PartOffsetsStartIndex = length(steps["PartOffsets"]) + 1
        PartOffsetsLength     = length(steps["PartOffsets"]) + 1
        HDF5.set_extent_dims(steps["PartOffsets"], (PartOffsetsLength,))
        steps["PartOffsets"][PartOffsetsStartIndex] = PartOffsetsLength - 1

        CellOffsetsStartIndex = size(steps["CellOffsets"])[2] + 1
        HDF5.set_extent_dims(steps["CellOffsets"], (4, CellOffsetsStartIndex))
        # steps["CellOffsets"][:, CellOffsetsStartIndex] = zeros(4) # When you extent dimensions, it autofills with zero values

        ConnectivityIdOffsetsStartIndex = size(steps["ConnectivityIdOffsets"])[2] + 1
        HDF5.set_extent_dims(steps["ConnectivityIdOffsets"], (4, ConnectivityIdOffsetsStartIndex))
        # steps["ConnectivityIdOffsets"][:, ConnectivityIdOffsetsStartIndex] = zeros(4) # When you extent dimensions, it autofills with zero values

        for point_data_name in keys(steps["PointDataOffsets"])
            HDF5.set_extent_dims(steps["PointDataOffsets"][point_data_name], (length(steps["PointDataOffsets"][point_data_name]) + 1,))
            steps["PointDataOffsets"][point_data_name][end] = Int(PointsStartIndex - 1)
        end

        for i ∈ eachindex(variable_names)
            var_name = variable_names[i]
            arg      = args[i]
            arg_val_type   = component_type(arg)
            arg_val_length = ncomponents(arg)


            if arg_val_length == 3
                HDF5.set_extent_dims(root["PointData"][var_name], (arg_val_length, size(root["PointData"][var_name], 2) + PositionLength))
                root["PointData"][var_name][:, PointsStartIndex:(PointsStartIndex + PositionLength - 1)] = component_data(arg)
            else
                HDF5.set_extent_dims(root["PointData"][var_name], (length(root["PointData"][var_name]) + PositionLength,))
                root["PointData"][var_name][PointsStartIndex:(PointsStartIndex + PositionLength - 1)] = arg
            end
        end
        

        connectivities = ["Vertices", "Lines", "Polygons", "Strips"]
        for connect in connectivities
            for dataset in ["NumberOfCells", "NumberOfConnectivityIds", "Offsets", "Connectivity"]
                HDF5.set_extent_dims(root[connect][dataset], (length(root[connect][dataset]) + 1,))
                # root[connect][dataset][end] = idType(0) # When you extent dimensions, it autofills with zero values
            end
        end
    end

    #---------------------------------------------------------------
    # Buffered transient writers
    #---------------------------------------------------------------
    #
    # Appending one frame to a transient file with `AppendVTKHDFData` or
    # `AppendVTKHDFGridData` costs some 35 tiny HDF5 operations next to the
    # writes of the frame data: every bookkeeping dataset (step values,
    # offsets, counts, the four empty connectivity groups) is looked up by
    # name, extended by one element and written, and the step count
    # attribute is read and rewritten. At about 20 µs each this bookkeeping
    # was most of the cost of a small frame, and with an output interval of
    # a few milliseconds of GPU time the writer could not keep up. The
    # buffered writers below keep the dataset handles open, collect
    # `capacity` frames in host memory and write them in one go: one extent
    # and one hyperslab write per dataset, whole slices for the bookkeeping.
    # Frames still pending at the end are written by `flush_frames!`, which
    # `SetupVTKOutput`'s `close_files` calls.

    """
    Upper bound on the frames a buffered writer holds before a flush. The
    flush blocks the writer, and the simulation thread once every set of
    staging buffers is in flight: on the RTX A1000 a flush of 16 frames of the
    2D still wedge (3 027 particles) hides behind an output interval of
    2.3 ms of GPU time, a flush of 39 frames stalls the simulation. Larger
    batches hardly reduce the cost per frame any further.
    """
    const MAX_BUFFERED_FRAMES = 16

    """
        buffered_frames(bytes_per_frame, budget_bytes) -> Int

    Frames to hold in memory for a host memory budget: the budget divided by
    the size of a frame, rounded down to a power of two, at least 1 and at
    most `MAX_BUFFERED_FRAMES`. Small batches use a whole chunk per flush;
    large batches span bounded chunks independently of the frame capacity.
    """
    buffered_frames(bytes_per_frame::Integer, budget_bytes::Integer) =
        prevpow(2, clamp(budget_bytes ÷ max(bytes_per_frame, 1), 1, MAX_BUFFERED_FRAMES))

    # Keep small batches in one chunk, but split large ones independently of
    # buffering: frame-sized chunks make HDF5 writes much slower.
    const MAX_PARTICLE_CHUNK_BYTES = 2^20
    particle_chunk_size(points_per_flush::Integer, bytes_per_point::Integer) =
        min(points_per_flush, max(1, MAX_PARTICLE_CHUNK_BYTES ÷ bytes_per_point))

    set_nsteps!(attr::HDF5.Attribute, n::Integer) = HDF5.write_attribute(attr, HDF5.datatype(idType), idType(n))

    # Fill a frame slot of a buffer from a particle field: the `3 × N`
    # component layout for vectors of `SVector`s, an element-wise conversion
    # (`Type` to `Int8`, or the identity) for scalars.
    fill_field!(dest::AbstractMatrix, src::AbstractVector{<:SVector}) = components!(dest, src)
    fill_field!(dest::AbstractMatrix, src::AbstractMatrix)            = copyto!(dest, src)
    fill_field!(dest::AbstractVector{T}, src::AbstractVector) where {T} = map!(T, dest, src)

    function fill_shifted_field!(dest::AbstractMatrix{T}, src::AbstractVector{SVector{D, S}},
                                 origin::SVector{D, Float64}; skip_zero::Bool = false) where {T, D, S}
        iszero(origin) && return components!(dest, src)
        size(dest) == (3, length(src)) || throw(DimensionMismatch("expected a 3 × $(length(src)) matrix, got $(size(dest))"))
        @inbounds for i in eachindex(src)
            v = src[i]
            if skip_zero && iszero(v)
                dest[1, i] = zero(T)
                dest[2, i] = zero(T)
                dest[3, i] = zero(T)
            else
                dest[1, i] = T(Float64(v[1]) + origin[1])
                dest[2, i] = T(Float64(v[2]) + origin[2])
                dest[3, i] = D == 3 ? T(Float64(v[3]) + origin[3]) : zero(T)
            end
        end
        return dest
    end

    function fill_pressure!(dest::AbstractVector{T}, density::AbstractVector,
                            c₀::Real, ρ₀::Real, boundary_mode = NoMDBC(), types = nothing, p_bg::Real = zero(T)) where {T}
        c0 = T(c₀)
        rho0 = T(ρ₀)
        inv_rho0 = inv(rho0)
        bg = T(p_bg)
        @inbounds for i in eachindex(dest, density)
            dest[i] = EquationOfStateGamma7(T(density[i]), c0, rho0, inv_rho0, bg)
        end
        return dest
    end

    _metadata_float_type(::SimulationMetaData{D, T}) where {D, T} = T
    _metadata_boundary_mode(::SimulationMetaData{D, T, S, K, B}) where {D, T, S, K, B} = B()

    """
        fill_boundary_field!(dest, src, owners)

    Expand a compact boundary-only vector `src` (indexed by `owners`) into the
    `3 × N` component matrix `dest`, zeroing non-owner columns.
    """
    function fill_boundary_field!(dest::AbstractMatrix{T}, src::AbstractVector{SVector{D, S}},
                                  owners::AbstractVector{<:Integer};
                                  origin::Union{Nothing, SVector{D, Float64}} = nothing) where {T, D, S}
        size(dest, 1) == 3 || throw(DimensionMismatch("expected a 3 × N matrix, got $(size(dest))"))
        fill!(dest, zero(T))
        shifted = origin !== nothing && !iszero(origin)
        @inbounds for slot in eachindex(owners)
            col = owners[slot]
            v = src[slot]
            if shifted
                dest[1, col] = T(Float64(v[1]) + origin[1])
                dest[2, col] = T(Float64(v[2]) + origin[2])
                if D == 3
                    dest[3, col] = T(Float64(v[3]) + origin[3])
                end
            else
                dest[1, col] = v[1]
                dest[2, col] = v[2]
                if D == 3
                    dest[3, col] = v[3]
                end
            end
        end
        return dest
    end

    """
    Buffered writer of particle frames to a transient PolyData file created
    with `GenerateGeometryStructure` and `GenerateStepStructure`. Holds the
    dataset handles and up to `capacity` frames of `n` points each in host
    memory (`positions` and one array per point data variable, laid out
    frame after frame so that a flush writes one hyperslab per dataset). The
    buffers have the element types of the file (the positions `fType`), so
    that a full flush hands the arrays to HDF5 without a conversion or copy.
    Produces the same file as `AppendVTKHDFData` called once per frame.
    """
    mutable struct PolyDataFrameWriter
        const root::HDF5.Group
        const nsteps::HDF5.Attribute
        const points::HDF5.Dataset
        const number_of_points::HDF5.Dataset
        const values::HDF5.Dataset
        const point_offsets::HDF5.Dataset
        const number_of_parts::HDF5.Dataset
        const part_offsets::HDF5.Dataset
        const topology_offsets::Vector{HDF5.Dataset}   # `4 × NSteps` CellOffsets and ConnectivityIdOffsets, all zero
        const zero_counts::Vector{HDF5.Dataset}        # the datasets of the four connectivity groups, all zero
        const point_data::Vector{HDF5.Dataset}         # one per variable
        const point_data_offsets::Vector{HDF5.Dataset} # one per variable
        const n::Int                                    # points per frame
        const capacity::Int                             # frames held before a flush
        const times::Vector{Float64}                    # step value of every pending frame
        const positions::Matrix{fType}                  # `3 × (capacity · n)`
        const data::Vector{Array}                       # per variable `3 × (capacity · n)` or `capacity · n`
        pending::Int                                    # frames in the buffers
        nframes::Int                                    # frames in the file
    end

    """
        PolyDataFrameWriter(root, Positions, variable_names, args...; capacity = 1)

    Writer for the file structure below `root`; `Positions` and `args` are
    the arrays of the first frame and only provide the point count, the
    component counts and the element types.
    """
    function PolyDataFrameWriter(root::HDF5.Group, Positions, variable_names, args...; capacity::Integer = 1)
        length(variable_names) == length(args) || throw(ArgumentError("one array per variable name is required"))
        capacity >= 1 || throw(ArgumentError("capacity must be at least 1, got $capacity"))
        n     = npoints(Positions)
        steps = root["Steps"]
        pdata = root["PointData"]
        poffs = steps["PointDataOffsets"]
        data  = Array[ncomponents(a) == 3 ? Matrix{component_type(a)}(undef, 3, capacity * n) :
                                            Vector{component_type(a)}(undef, capacity * n) for a in args]
        zero_counts = HDF5.Dataset[root[c][d] for c in ("Vertices", "Lines", "Polygons", "Strips")
                                             for d in ("NumberOfCells", "NumberOfConnectivityIds", "Offsets", "Connectivity")]
        return PolyDataFrameWriter(root, attributes(steps)["NSteps"], root["Points"], root["NumberOfPoints"],
                                   steps["Values"], steps["PointOffsets"], steps["NumberOfParts"], steps["PartOffsets"],
                                   HDF5.Dataset[steps["CellOffsets"], steps["ConnectivityIdOffsets"]], zero_counts,
                                   HDF5.Dataset[pdata[v] for v in variable_names], HDF5.Dataset[poffs[v] for v in variable_names],
                                   n, capacity, Float64[], Matrix{fType}(undef, 3, capacity * n), data, 0, 0)
    end

    # Buffer columns of the frame that is appended next.
    next_columns(w::PolyDataFrameWriter) = (w.pending * w.n + 1):((w.pending + 1) * w.n)

    """
        append_frame!(writer, newStep, Positions, args...)

    Buffer the frame at time `newStep` (`Positions` and one array per variable,
    in the order of the writer's variable names) and write the buffered frames
    to the file once `capacity` frames are pending.
    """
    function append_frame!(w::PolyDataFrameWriter, newStep, Positions, args...)
        length(args) == length(w.data) || throw(ArgumentError("expected $(length(w.data)) point data arrays, got $(length(args))"))
        npoints(Positions) == w.n || throw(DimensionMismatch("frame of $(npoints(Positions)) points for a writer of $(w.n) points"))
        cols = next_columns(w)
        fill_field!(view(w.positions, :, cols), Positions)
        for (buf, arg) in zip(w.data, args)
            fill_field!(buf isa AbstractMatrix ? view(buf, :, cols) : view(buf, cols), arg)
        end
        push!(w.times, Float64(newStep))
        w.pending += 1
        w.pending == w.capacity && flush_frames!(w)
        return w
    end

    """
        flush_frames!(writer)

    Write the pending frames to the file: one hyperslab write per point
    dataset and whole slices of the bookkeeping datasets. A full buffer is
    handed to HDF5 as is (HDF5.jl copies any other array type); the partial
    buffer of a final flush is copied once.
    """
    function flush_frames!(w::PolyDataFrameWriter)
        k = w.pending
        k == 0 && return w
        n, f0   = w.n, w.nframes
        full    = k == w.capacity
        cols    = 1:(k * n)
        frames  = f0:(f0 + k - 1)
        offsets = collect(frames .* n)
        append_columns!(w.points, full ? w.positions : w.positions[:, cols])
        for (ds, buf) in zip(w.point_data, w.data)
            if buf isa AbstractMatrix
                append_columns!(ds, full ? buf : buf[:, cols])
            else
                append_slice!(ds, full ? buf : buf[cols])
            end
        end
        append_slice!(w.values, w.times)
        append_slice!(w.point_offsets, offsets)
        append_slice!(w.number_of_points, fill(idType(n), k))
        append_slice!(w.number_of_parts, fill(idType(1), k))
        append_slice!(w.part_offsets, collect(frames))
        foreach(ds -> append_slice!(ds, offsets), w.point_data_offsets)
        foreach(ds -> extend_columns!(ds, k), w.topology_offsets)  # new columns are zero
        foreach(ds -> extend!(ds, k), w.zero_counts)               # new entries are zero
        set_nsteps!(w.nsteps, f0 + k)
        w.nframes += k
        w.pending  = 0
        empty!(w.times)
        return w
    end

    frames_written(w::PolyDataFrameWriter) = w.nframes
    frames_pending(w::PolyDataFrameWriter) = w.pending

    """
    Preallocated SPHGeometry of one cell grid frame in the layout of the file
    (see `fill_grid_geometry!`): the corner points as a `3 × (corners · cells)`
    matrix, the connectivity, the cell offsets, the VTK cell types and the
    cell ids. Active sizes match each frame; storage capacity is retained for reuse.
    """
    mutable struct GridGeometryBuffers
        points::Matrix{Float64}
        connectivity::Vector{Int}
        offsets::Vector{Int}
        types::Vector{UInt8}
        cell_data::Vector{Int}
    end
    GridGeometryBuffers() = GridGeometryBuffers(Matrix{Float64}(undef, 3, 0), Int[], Int[], UInt8[], Int[])

    """
        fill_grid_geometry!(buf, cell_edge, UniqueCells) -> npoints

    Fill `buf` with the SPHGeometry of the cells `UniqueCells` (edge length
    `cell_edge`): the same corners, connectivity, offsets, types and ids as
    `compute_grid_geometry`, without allocating per cell. Returns the number
    of corner points; `buf.points` has exactly that many columns.
    """
    function fill_grid_geometry!(buf::GridGeometryBuffers, cell_edge::Real, UniqueCells::AbstractVector{CartesianIndex{D}}) where {D}
        D == 2 || D == 3 || error("Dimensionality of UniqueCells must be 2 or 3, got $D")
        ncells   = length(UniqueCells)
        ncorners = 2^D
        npts     = ncorners * ncells
        if size(buf.points, 2) != npts
            # Reshape a resized vector to retain capacity while exposing only active columns.
            buf.points = reshape(resize!(vec(buf.points), 3 * npts), 3, npts)
        end
        resize!(buf.connectivity, npts)
        resize!(buf.offsets, ncells + 1)
        resize!(buf.types, ncells)
        resize!(buf.cell_data, ncells)
        buf.offsets[1] = 0
        ncells == 0 && return 0

        mins_v = UniqueCells[1].I
        maxs_v = mins_v
        @inbounds for c in 2:ncells
            ci = UniqueCells[c].I
            mins_v = min.(mins_v, ci)
            maxs_v = max.(maxs_v, ci)
        end
        mins = mins_v
        maxs = maxs_v
        nx   = maxs[1] - mins[1] + 1
        ny   = D == 3 ? maxs[2] - mins[2] + 1 : 1
        edge = Float64(cell_edge)
        vtk_type = D == 2 ? UInt8(9) : UInt8(12)   # QUAD or HEXAHEDRON

        @inbounds for c in 1:ncells
            cell = UniqueCells[c]
            base = (c - 1) * ncorners
            id = if D == 2
                (cell[2] - mins[2]) * nx + (cell[1] - mins[1]) + 1
            else
                (cell[3] - mins[3]) * (nx * ny) + (cell[2] - mins[2]) * nx + (cell[1] - mins[1]) + 1
            end
            # Shared faces use the same half-integer coordinate in adjacent cells.
            xmin, xmax = (cell[1] - 0.5) * edge, (cell[1] + 0.5) * edge
            ymin, ymax = (cell[2] - 0.5) * edge, (cell[2] + 0.5) * edge
            zmin = D == 3 ? (cell[3] - 0.5) * edge : 0.0
            zmax = D == 3 ? (cell[3] + 0.5) * edge : 0.0
            # corner order per layer: (-,-), (+,-), (+,+), (-,+); the second layer (3D) is at z+
            for k in 0:ncorners - 1
                kk = k & 3
                pt = base + k + 1
                buf.points[1, pt] = (kk == 1 || kk == 2) ? xmax : xmin
                buf.points[2, pt] = kk >= 2 ? ymax : ymin
                buf.points[3, pt] = k >= 4 ? zmax : zmin
                buf.connectivity[pt] = pt - 1
            end
            buf.offsets[c + 1] = base + ncorners
            buf.types[c]       = vtk_type
            buf.cell_data[c]   = id
        end
        return npts
    end

    grid_frame_bytes(ncells, dimensions) =
        ncells * (2^dimensions * (3 * sizeof(Float64) + sizeof(Int)) + 2 * sizeof(Int) + sizeof(UInt8)) +
        3 * sizeof(Int) + sizeof(Float64)

    """
    Buffered writer of cell grid frames to the transient (single file) grid
    output. Holds the dataset handles, the SPHGeometry buffers of the frame being
    appended and up to `capacity` pending frames (their SPHGeometry appended to
    growing host arrays, since the cell count varies per frame) together with
    the totals of the file (the `PointOffsets` and `CellOffsets` of the next
    frame). Produces the same file as `AppendVTKHDFGridData` called once per
    frame, without allocating per cell or re-reading previous frames.
    `budget_bytes` also limits pending frame data: a frame larger than the
    budget is written immediately instead of accumulating several dense grids.
    """
    mutable struct GridFrameWriter
        const root::HDF5.Group
        const nsteps::HDF5.Attribute
        const points::HDF5.Dataset
        const number_of_points::HDF5.Dataset
        const number_of_cells::HDF5.Dataset
        const number_of_connectivity_ids::HDF5.Dataset
        const connectivity::HDF5.Dataset
        const offsets::HDF5.Dataset
        const types::HDF5.Dataset
        const cell_data::HDF5.Dataset
        const values::HDF5.Dataset
        const point_offsets::HDF5.Dataset
        const number_of_parts::HDF5.Dataset
        const part_offsets::HDF5.Dataset
        const cell_offsets::HDF5.Dataset
        const connectivity_id_offsets::HDF5.Dataset
        const buf::GridGeometryBuffers      # SPHGeometry of the frame being appended
        const capacity::Int                 # frames held before a flush
        const budget_bytes::Int
        # pending frames: per frame values and the concatenated SPHGeometry
        const times::Vector{Float64}
        const frame_npts::Vector{Int}
        const frame_ncells::Vector{Int}
        const pts::Vector{Float64}          # `3 × Σ npts` column major
        const conn::Vector{Int}
        const offs::Vector{Int}
        const typ::Vector{UInt8}
        const cdata::Vector{Int}
        pending::Int                        # frames in the buffers
        pending_bytes::Int
        nframes::Int                        # frames in the file
        npts_total::Int                     # points in the file
        ncells_total::Int                   # cells in the file
    end

    function GridFrameWriter(root::HDF5.Group; capacity::Integer = 1, budget_bytes::Integer = typemax(Int))
        capacity >= 1 || throw(ArgumentError("capacity must be at least 1, got $capacity"))
        budget_bytes >= 0 || throw(ArgumentError("budget_bytes must be nonnegative, got $budget_bytes"))
        steps = root["Steps"]
        return GridFrameWriter(root, attributes(steps)["NSteps"], root["Points"], root["NumberOfPoints"], root["NumberOfCells"],
                               root["NumberOfConnectivityIds"], root["Connectivity"], root["Offsets"], root["Types"],
                               root["CellData"]["CellData"], steps["Values"], steps["PointOffsets"], steps["NumberOfParts"],
                               steps["PartOffsets"], steps["CellOffsets"], steps["ConnectivityIdOffsets"],
                               GridGeometryBuffers(), capacity, budget_bytes,
                               Float64[], Int[], Int[], Float64[], Int[], Int[], UInt8[], Int[], 0, 0, 0, 0, 0)
    end

    """
        append_grid_frame!(writer, newStep, cell_edge, UniqueCells)

    Buffer the cells `UniqueCells` at time `newStep` as one frame of the
    transient grid file (same layout as `AppendVTKHDFGridData`) and write the
    buffered frames once `capacity` frames are pending or their data reaches
    `budget_bytes`.
    """
    function append_grid_geometry_direct!(pts::Vector{Float64}, conn::Vector{Int}, offs::Vector{Int},
                                          typ::Vector{UInt8}, cdata::Vector{Int},
                                          cell_edge::Real, UniqueCells::AbstractVector{CartesianIndex{D}}) where {D}
        D == 2 || D == 3 || error("Dimensionality of UniqueCells must be 2 or 3, got $D")
        ncells   = length(UniqueCells)
        ncorners = 2^D
        npts     = ncorners * ncells
        p0 = length(pts)
        c0 = length(conn)
        o0 = length(offs)
        t0 = length(typ)
        d0 = length(cdata)
        resize!(pts,   p0 + 3 * npts)
        resize!(conn,  c0 + npts)
        resize!(offs,  o0 + ncells + 1)
        resize!(typ,   t0 + ncells)
        resize!(cdata, d0 + ncells)
        @inbounds offs[o0 + 1] = 0
        ncells == 0 && return 0

        mins_v = UniqueCells[1].I
        maxs_v = mins_v
        @inbounds for c in 2:ncells
            ci = UniqueCells[c].I
            mins_v = min.(mins_v, ci)
            maxs_v = max.(maxs_v, ci)
        end
        mins = mins_v
        maxs = maxs_v
        nx   = maxs[1] - mins[1] + 1
        ny   = D == 3 ? maxs[2] - mins[2] + 1 : 1
        edge = Float64(cell_edge)
        vtk_type = D == 2 ? UInt8(9) : UInt8(12)

        @inbounds for c in 1:ncells
            cell = UniqueCells[c]
            base = (c - 1) * ncorners
            id = if D == 2
                (cell[2] - mins[2]) * nx + (cell[1] - mins[1]) + 1
            else
                (cell[3] - mins[3]) * (nx * ny) + (cell[2] - mins[2]) * nx + (cell[1] - mins[1]) + 1
            end
            xmin, xmax = (cell[1] - 0.5) * edge, (cell[1] + 0.5) * edge
            ymin, ymax = (cell[2] - 0.5) * edge, (cell[2] + 0.5) * edge
            zmin = D == 3 ? (cell[3] - 0.5) * edge : 0.0
            zmax = D == 3 ? (cell[3] + 0.5) * edge : 0.0
            pidx = p0 + 3 * base
            for k in 0:ncorners - 1
                kk = k & 3
                pt = base + k + 1
                pts[pidx + 1] = (kk == 1 || kk == 2) ? xmax : xmin
                pts[pidx + 2] = kk >= 2 ? ymax : ymin
                pts[pidx + 3] = k >= 4 ? zmax : zmin
                pidx += 3
                conn[c0 + pt] = pt - 1
            end
            offs[o0 + c + 1] = base + ncorners
            typ[t0 + c]      = vtk_type
            cdata[d0 + c]    = id
        end
        return npts
    end

    function append_grid_frame!(w::GridFrameWriter, newStep, cell_edge::Real, UniqueCells::AbstractVector{CartesianIndex{D}}) where {D}
        frame_bytes = grid_frame_bytes(length(UniqueCells), D)
        if w.pending > 0 && frame_bytes > w.budget_bytes - w.pending_bytes
            flush_frames!(w)
        end
        npts = append_grid_geometry_direct!(w.pts, w.conn, w.offs, w.typ, w.cdata, cell_edge, UniqueCells)
        push!(w.times, Float64(newStep))
        push!(w.frame_npts, npts)
        push!(w.frame_ncells, length(UniqueCells))
        w.pending += 1
        w.pending_bytes += frame_bytes
        (w.pending == w.capacity || w.pending_bytes >= w.budget_bytes) && flush_frames!(w)
        return nothing
    end

    """
        flush_frames!(writer)

    Write the pending grid frames to the file.
    """
    function flush_frames!(w::GridFrameWriter)
        k = w.pending
        k == 0 && return w
        f0     = w.nframes
        frames = f0:(f0 + k - 1)
        # offsets of every pending frame into the point and cell datasets
        point_offsets = w.npts_total   .+ [0; cumsum(w.frame_npts)[1:end - 1]]
        cell_offsets  = w.ncells_total .+ [0; cumsum(w.frame_ncells)[1:end - 1]]
        append_columns!(w.points, reshape(w.pts, 3, :))
        append_slice!(w.connectivity, w.conn)
        append_slice!(w.offsets, w.offs)
        append_slice!(w.types, w.typ)
        append_slice!(w.cell_data, w.cdata)
        append_slice!(w.number_of_points, w.frame_npts)
        append_slice!(w.number_of_cells, w.frame_ncells)
        append_slice!(w.number_of_connectivity_ids, w.frame_npts)
        append_slice!(w.values, w.times)
        append_slice!(w.point_offsets, point_offsets)
        append_slice!(w.number_of_parts, fill(idType(1), k))
        append_slice!(w.part_offsets, collect(frames))
        append_slice!(w.connectivity_id_offsets, point_offsets)
        append_slice!(w.cell_offsets, cell_offsets)
        set_nsteps!(w.nsteps, f0 + k)
        w.nframes      += k
        w.npts_total   += sum(w.frame_npts)
        w.ncells_total += sum(w.frame_ncells)
        w.pending = 0
        w.pending_bytes = 0
        foreach(empty!, (w.times, w.frame_npts, w.frame_ncells, w.pts, w.conn, w.offs, w.typ, w.cdata))
        return w
    end

    frames_written(w::GridFrameWriter) = w.nframes
    frames_pending(w::GridFrameWriter) = w.pending

    function AppendVTKHDFGridData(root, newStep, cell_edge::Real, UniqueCells, SimParticles)
        points, connectivity, offsets, cell_types, cell_data, _ = compute_grid_geometry(cell_edge, UniqueCells)
        vtk_type = first(cell_types)

        

        Positions = points

        steps = root["Steps"]

        # To update attributes, this is the best way I've found so far
        old_NSteps = HDF5.read_attribute(steps, "NSteps")
        steps_attr_dict = attributes(steps)
        NSteps = steps_attr_dict["NSteps"]
        write_attribute(NSteps,HDF5.datatype(idType), old_NSteps + 1)

        HDF5.set_extent_dims(steps["Values"], (length(steps["Values"]) + 1,))
        steps["Values"][end] = newStep

        PointsStartIndex = size(root["Points"])[2] + 1
        PositionLength   = length(Positions)

        ExtendedPositionLength = size(root["Points"])[2] + PositionLength
        HDF5.set_extent_dims(root["Points"], (length(first(Positions)), ExtendedPositionLength))
        root["Points"][:, PointsStartIndex:(PointsStartIndex+PositionLength-1)] = stack(Positions)

        HDF5.set_extent_dims(steps["PointOffsets"], (length(steps["PointOffsets"]) + 1,))
        steps["PointOffsets"][end] = PointsStartIndex - 1

        HDF5.set_extent_dims(steps["NumberOfParts"], (length(steps["NumberOfParts"]) + 1,))
        steps["NumberOfParts"][end] = 1

        PartOffsetsStartIndex = length(steps["PartOffsets"]) + 1
        PartOffsetsLength     = length(steps["PartOffsets"]) + 1
        HDF5.set_extent_dims(steps["PartOffsets"], (PartOffsetsLength,))
        steps["PartOffsets"][PartOffsetsStartIndex] = PartOffsetsLength - 1



        HDF5.set_extent_dims(steps["ConnectivityIdOffsets"], (length(steps["ConnectivityIdOffsets"]) + 1,))
        steps["ConnectivityIdOffsets"][end] = PointsStartIndex - 1

        ##             
        HDF5.set_extent_dims(root["NumberOfPoints"], (length(root["NumberOfPoints"]) + 1,))
        root["NumberOfPoints"][end] = PositionLength

        HDF5.set_extent_dims(root["NumberOfCells"], (length(root["NumberOfCells"]) + 1,))
        root["NumberOfCells"][end] = length(UniqueCells)

        ## Update data
        HDF5.set_extent_dims(root["Connectivity"], (ExtendedPositionLength,))
        root["Connectivity"][PointsStartIndex:end] = (PointsStartIndex:ExtendedPositionLength) .- PointsStartIndex

        HDF5.set_extent_dims(root["NumberOfConnectivityIds"], (length(root["NumberOfConnectivityIds"]) + 1,))
        root["NumberOfConnectivityIds"][end] = PositionLength



        HDF5.set_extent_dims(steps["CellOffsets"], (length(steps["CellOffsets"]) + 1,)) #For first value, it becomes 0

        if length(steps["CellOffsets"]) == 1
            LastCellOffset = 0
        else
            LastCellOffset = sum(root["NumberOfCells"][:]) - length(UniqueCells)
        end

        steps["CellOffsets"][end] = LastCellOffset

        OffsetStartIndex = length(root["Offsets"])  + 1
        OffsetsLength    = length(root["Offsets"]) + length(UniqueCells) + 1
        HDF5.set_extent_dims(root["Offsets"], (OffsetsLength,))
        root["Offsets"][OffsetStartIndex:end] = offsets

        TypesStartIndex = length(root["Types"]) + 1
        HDF5.set_extent_dims(root["Types"], (length(root["Types"]) + length(UniqueCells),))
        root["Types"][TypesStartIndex:end] = vtk_type

        CellDataStartIndex = length(root["CellData"]["CellData"]) + 1
        HDF5.set_extent_dims(root["CellData"]["CellData"], (length(root["CellData"]["CellData"]) + length(UniqueCells),))
        root["CellData"]["CellData"][CellDataStartIndex:end] = cell_data

        return nothing
    end

    function SaveCellGridVTKHDF(FilePath, cell_edge::Real, UniqueCells)
        points, connectivity, offsets, cell_types, cell_data, _ = compute_grid_geometry(cell_edge, UniqueCells)

        h5open(FilePath, "w") do io
            gtop = HDF5.create_group(io, "VTKHDF")

            HDF5.attrs(gtop)["Version"] = [2, 3]
            write_ascii_attribute(gtop, "Type", "UnstructuredGrid")

            gtop["NumberOfPoints"]          = [length(points)]
            gtop["NumberOfCells"]           = [length(cell_types)]
            gtop["NumberOfConnectivityIds"] = [length(connectivity)]

            gtop["Points"] = reinterpret(reshape, eltype(eltype(points)), points)

            gtop["Connectivity"] = connectivity
            gtop["Offsets"] = offsets
            gtop["Types"] = cell_types

            let cell_group = HDF5.create_group(gtop, "CellData")
                cell_group["CellData"] = cell_data
                close(cell_group)
            end

            create_group(gtop, "FieldData")
        end
        return nothing
    end

    struct DampingVisualizationGeometry
        zone_points::Matrix{Float64}
        zone_connectivity::Vector{Int64}
        zone_offsets::Vector{Int64}
        zone_ids::Vector{Int32}
        zone_weights::Vector{Float64}
        profile_points::Matrix{Float64}
        profile_connectivity::Vector{Int64}
        profile_offsets::Vector{Int64}
        profile_weights::Vector{Float64}
        profile_zone_ids::Vector{Int32}
        zone_attributes::Vector{Pair{String, Any}}
        profile_attributes::Vector{Pair{String, Any}}
    end

    mutable struct DampingBlockWriter
        blocks::Vector{MeasurementBlock}
        frames_written::Int
    end

    function _output_damping_zones(damping)
        damping === nothing && return ()
        damping isa Tuple && return damping
        damping isa AbstractVector && return Tuple(damping)
        return (damping,)
    end

    _damping_transverse_basis(direction::SVector{2, Float64}) =
        (SVector(-direction[2], direction[1]),)

    function _damping_transverse_basis(direction::SVector{3, Float64})
        vertical = SVector{3, Float64}(0, 1, 0)
        first_axis = vertical - dot(vertical, direction) * direction
        if norm(first_axis) <= 64eps(Float64)
            axis = argmin(abs.(direction))
            reference = SVector{3, Float64}(
                ntuple(index -> index == axis ? 1.0 : 0.0, 3),
            )
            first_axis = reference - dot(reference, direction) * direction
        end
        first_axis /= norm(first_axis)
        return (first_axis, cross(direction, first_axis))
    end

    function _damping_bounds(positions, origin, basis, fallback_width)
        lower = Inf
        upper = -Inf
        for position in positions
            point = typeof(origin)(position)
            projection = dot(point - origin, basis)
            isfinite(projection) ||
                throw(ArgumentError("damping visualization requires finite particle positions"))
            lower = min(lower, projection)
            upper = max(upper, projection)
        end
        isfinite(lower) ||
            throw(ArgumentError("damping visualization requires at least one particle position"))
        if !(upper > lower)
            lower -= fallback_width / 2
            upper += fallback_width / 2
        end
        return (lower, upper)
    end

    function _damping_point3(point::SVector{D, Float64}) where D
        return SVector{3, Float64}(
            ntuple(axis -> axis <= D ? point[axis] : 0.0, Val(3)),
        )
    end

    function _zone_world_point(zone, distance, basis, transverse)
        point = zone.origin + distance * zone.direction
        for axis in eachindex(basis)
            point += transverse[axis] * basis[axis]
        end
        all(isfinite, point) ||
            throw(ArgumentError("damping visualization coordinates must be finite"))
        return _damping_point3(point)
    end

    function _append_damping_point!(points, zone_ids, point, zone_id)
        push!(points, point)
        push!(zone_ids, Int32(zone_id))
        return length(points)
    end

    function _append_damping_line!(connectivity, offsets, point_indices)
        length(point_indices) >= 2 ||
            throw(ArgumentError("damping visualization lines need at least two points"))
        append!(connectivity, (Int64(index - 1) for index in point_indices))
        push!(offsets, Int64(length(connectivity)))
        return nothing
    end

    function _damping_profile_distances(length, overlimit)
        active_end = length + overlimit
        isfinite(active_end) ||
            throw(ArgumentError("damping zone visualization extent must be finite"))
        distances = collect(range(0.0, stop = length, length = 33))
        if active_end > length
            append!(
                distances,
                collect(range(length, stop = active_end, length = 9))[2:end],
            )
        end
        return distances
    end
    _damping_profile_distances(zone::DampingZone) =
        _damping_profile_distances(zone.length, zone.overlimit)

    function _append_zone_wireframe!(
            points, connectivity, offsets, zone_ids, zone_weights, zone, zone_id,
            positions, fallback_width,
        )
        active_end = zone.length + zone.overlimit
        isfinite(active_end) ||
            throw(ArgumentError("damping zone visualization extent must be finite"))
        basis = _damping_transverse_basis(zone.direction)
        bounds = map(
            axis -> _damping_bounds(positions, zone.origin, axis, fallback_width),
            basis,
        )
        distances = _damping_profile_distances(zone)
        cross_sections = active_end > zone.length ?
            (0.0, zone.length, active_end) : (0.0, zone.length)
        transverse_count = length(basis)
        corner_count = 1 << transverse_count
        corners = [
            ntuple(
                axis -> bounds[axis][((mask >> (axis - 1)) & 1) + 1],
                transverse_count,
            ) for mask in 0:(corner_count - 1)
        ]
        point_indices = Matrix{Int}(undef, length(distances), corner_count)
        for (plane, distance) in enumerate(distances), corner in 1:corner_count
            point = _zone_world_point(zone, distance, basis, corners[corner])
            weight = min(distance / zone.length, 1.0)^2
            point_indices[plane, corner] =
                _append_damping_point!(points, zone_ids, point, zone_id)
            push!(zone_weights, weight)
        end

        for corner in 1:corner_count
            _append_damping_line!(connectivity, offsets, view(point_indices, :, corner))
        end
        for plane in eachindex(distances), axis in 1:transverse_count,
            mask in 0:(corner_count - 1)
            any(==(distances[plane]), cross_sections) || continue
            ((mask >> (axis - 1)) & 1) == 0 || continue
            neighbor = mask | (1 << (axis - 1))
            _append_damping_line!(
                connectivity, offsets,
                (point_indices[plane, mask + 1], point_indices[plane, neighbor + 1]),
            )
        end
        return basis, bounds
    end

    function _append_zone_profile!(
            points, connectivity, offsets, weights, zone_ids, zone, zone_id,
            basis, bounds,
        )
        active_end = zone.length + zone.overlimit
        for level in (0.0, 1.0)
            transverse = ntuple(
                axis -> axis == 1 ?
                    bounds[axis][1] + level * (bounds[axis][2] - bounds[axis][1]) :
                    bounds[axis][1],
                length(basis),
            )
            indices = Int[]
            for distance in (0.0, active_end)
                point = _zone_world_point(zone, distance, basis, transverse)
                push!(indices, _append_damping_point!(points, zone_ids, point, zone_id))
                push!(weights, level)
            end
            _append_damping_line!(connectivity, offsets, indices)
        end

        distances = _damping_profile_distances(zone)
        curve = Int[]
        for distance in distances
            weight = min(distance / zone.length, 1.0)^2
            transverse = ntuple(
                axis -> axis == 1 ?
                    bounds[axis][1] + weight * (bounds[axis][2] - bounds[axis][1]) :
                    bounds[axis][1],
                length(basis),
            )
            point = _zone_world_point(zone, distance, basis, transverse)
            push!(curve, _append_damping_point!(points, zone_ids, point, zone_id))
            push!(weights, weight)
        end
        _append_damping_line!(connectivity, offsets, curve)
        return nothing
    end

    function _box_zone_bounds(zone::DampingBox{D}) where D
        outer_min = SVector{D,Float64}(ntuple(
            axis -> (zone.directions[axis] & 0x01) != 0 ?
                zone.maximum_min[axis] : zone.minimum_min[axis], D,
        ))
        outer_max = SVector{D,Float64}(ntuple(
            axis -> (zone.directions[axis] & 0x02) != 0 ?
                zone.maximum_max[axis] : zone.minimum_max[axis], D,
        ))
        over_min = SVector{D,Float64}(ntuple(
            axis -> (zone.directions[axis] & 0x01) != 0 ?
                outer_min[axis] - zone.overlimit : outer_min[axis], D,
        ))
        over_max = SVector{D,Float64}(ntuple(
            axis -> (zone.directions[axis] & 0x02) != 0 ?
                outer_max[axis] + zone.overlimit : outer_max[axis], D,
        ))
        return outer_min, outer_max, over_min, over_max
    end

    function _box_corners(lower::SVector{D}, upper::SVector{D}) where D
        return [
            SVector{D,Float64}(ntuple(
                axis -> (mask & (1 << (axis - 1))) == 0 ? lower[axis] : upper[axis], D,
            ))
            for mask in 0:((1 << D) - 1)
        ]
    end

    function _append_box_wireframe!(
            points, connectivity, offsets, zone_ids, zone_weights, zone, zone_id,
            lower, upper,
        )
        corners = _box_corners(lower, upper)
        point_indices = [
            _append_damping_point!(points, zone_ids, _damping_point3(point), zone_id)
            for point in corners
        ]
        append!(zone_weights, normalized_damping.(Ref(zone), corners))
        for mask in 0:(length(corners) - 1), axis in 1:length(lower)
            (mask & (1 << (axis - 1))) == 0 || continue
            neighbor = mask | (1 << (axis - 1))
            _append_damping_line!(
                connectivity, offsets,
                (point_indices[mask + 1], point_indices[neighbor + 1]),
            )
        end
        return corners
    end

    function _append_box_connector!(
            points, connectivity, offsets, zone_ids, zone_weights, zone, zone_id,
            from_corners, to_corners,
        )
        for corner in eachindex(from_corners)
            indices = Int[]
            for fraction in range(0.0, 1.0; length = 17)
                point = (1 - fraction) * from_corners[corner] +
                        fraction * to_corners[corner]
                push!(
                    indices,
                    _append_damping_point!(
                        points, zone_ids, _damping_point3(point), zone_id,
                    ),
                )
                push!(zone_weights, normalized_damping(zone, point))
            end
            _append_damping_line!(connectivity, offsets, indices)
        end
        return nothing
    end

    function _append_box_wireframe!(
            points, connectivity, offsets, zone_ids, zone_weights, zone, zone_id,
        )
        outer_min, outer_max, over_min, over_max = _box_zone_bounds(zone)
        inner_corners = _append_box_wireframe!(
            points, connectivity, offsets, zone_ids, zone_weights, zone, zone_id,
            zone.minimum_min, zone.minimum_max,
        )
        outer_corners = _append_box_wireframe!(
            points, connectivity, offsets, zone_ids, zone_weights, zone, zone_id,
            outer_min, outer_max,
        )
        _append_box_connector!(
            points, connectivity, offsets, zone_ids, zone_weights, zone, zone_id,
            inner_corners, outer_corners,
        )
        if zone.overlimit > 0
            over_corners = _append_box_wireframe!(
                points, connectivity, offsets, zone_ids, zone_weights, zone, zone_id,
                over_min, over_max,
            )
            _append_box_connector!(
                points, connectivity, offsets, zone_ids, zone_weights, zone, zone_id,
                outer_corners, over_corners,
            )
        end
        return nothing
    end

    function _append_box_profile!(
            points, connectivity, offsets, weights, zone_ids, zone::DampingBox{D}, zone_id,
        ) where D
        center = (zone.minimum_min + zone.minimum_max) / 2
        for axis in 1:D
            bits = zone.directions[axis]
            for lower_side in (true, false)
                active = lower_side ? (bits & 0x01) != 0 : (bits & 0x02) != 0
                active || continue
                start = lower_side ? zone.minimum_min[axis] : zone.minimum_max[axis]
                limit = lower_side ? zone.maximum_min[axis] : zone.maximum_max[axis]
                width = abs(limit - start)
                distances = _damping_profile_distances(width, zone.overlimit)
                curve = Int[]
                for distance in distances
                    coordinate = lower_side ? start - distance : start + distance
                    point = SVector{D,Float64}(ntuple(
                        dimension -> dimension == axis ? coordinate : center[dimension], D,
                    ))
                    push!(
                        curve,
                        _append_damping_point!(
                            points, zone_ids, _damping_point3(point), zone_id,
                        ),
                    )
                    push!(weights, normalized_damping(zone, point))
                end
                _append_damping_line!(connectivity, offsets, curve)

                transverse = axis == 1 ? 2 : 1
                for (level, coordinate) in ((0.0, start), (1.0, limit))
                    reference = Int[]
                    for endpoint in 0:1
                        point = setindex(
                            center,
                            endpoint == 0 ? zone.minimum_min[transverse] :
                                zone.minimum_max[transverse],
                            transverse,
                        )
                        point = setindex(point, coordinate, axis)
                        push!(
                            reference,
                            _append_damping_point!(
                                points, zone_ids, _damping_point3(point), zone_id,
                            ),
                        )
                        push!(weights, level)
                    end
                    _append_damping_line!(connectivity, offsets, reference)
                end
            end
        end
        return nothing
    end

    function _cylinder_transverse_basis(direction)
        reference = abs(direction[1]) < 0.8 ?
            SVector(1.0, 0.0, 0.0) : SVector(0.0, 1.0, 0.0)
        first_axis = cross(direction, reference)
        first_axis /= norm(first_axis)
        return first_axis, cross(direction, first_axis)
    end

    function _cylinder_world_point(zone, axial, radius, angle, basis)
        return zone.axis_origin + axial * zone.axis_direction +
               radius * (cos(angle) * basis[1] + sin(angle) * basis[2])
    end

    function _cylinder_visual_bounds(zone, positions, fallback_width)
        axial = _damping_bounds(
            positions, zone.axis_origin, zone.axis_direction, fallback_width,
        )
        basis = _cylinder_transverse_basis(zone.axis_direction)
        radii = zone.overlimit > 0 ?
            (zone.radius_min, zone.radius_max, zone.radius_max + zone.overlimit) :
            (zone.radius_min, zone.radius_max)
        return axial, basis, radii
    end

    function _append_cylinder_wireframe!(
            points, connectivity, offsets, zone_ids, zone_weights, zone, zone_id,
            positions, fallback_width,
        )
        axial, basis, radii = _cylinder_visual_bounds(zone, positions, fallback_width)
        angles = range(0.0, 2pi; length = 33)
        for radius in radii
            for coordinate in axial
                indices = Int[]
                for angle in angles
                    point = _cylinder_world_point(
                        zone, coordinate, radius, angle, basis,
                    )
                    push!(
                        indices,
                        _append_damping_point!(points, zone_ids, point, zone_id),
                    )
                    push!(zone_weights, normalized_damping(zone, point))
                end
                _append_damping_line!(connectivity, offsets, indices)
            end
            for angle in range(0.0, 2pi; length = 9)[1:8]
                indices = Int[]
                for coordinate in axial
                    point = _cylinder_world_point(
                        zone, coordinate, radius, angle, basis,
                    )
                    push!(
                        indices,
                        _append_damping_point!(points, zone_ids, point, zone_id),
                    )
                    push!(zone_weights, normalized_damping(zone, point))
                end
                _append_damping_line!(connectivity, offsets, indices)
            end
        end
        for coordinate in axial, angle in range(0.0, 2pi; length = 9)[1:8]
            indices = Int[]
            for radius in radii
                point = _cylinder_world_point(zone, coordinate, radius, angle, basis)
                push!(
                    indices,
                    _append_damping_point!(points, zone_ids, point, zone_id),
                )
                push!(zone_weights, normalized_damping(zone, point))
            end
            _append_damping_line!(connectivity, offsets, indices)
        end
        return axial, basis
    end

    function _append_cylinder_profile!(
            points, connectivity, offsets, weights, zone_ids, zone, zone_id,
            axial, basis,
        )
        axial_middle = (axial[1] + axial[2]) / 2
        for (level, radius) in ((0.0, zone.radius_min), (1.0, zone.radius_max))
            reference = Int[]
            for coordinate in axial
                point = _cylinder_world_point(zone, coordinate, radius, 0.0, basis)
                push!(
                    reference,
                    _append_damping_point!(points, zone_ids, point, zone_id),
                )
                push!(weights, level)
            end
            _append_damping_line!(connectivity, offsets, reference)
        end
        curve = Int[]
        width = zone.radius_max - zone.radius_min
        for distance in _damping_profile_distances(width, zone.overlimit)
            point = _cylinder_world_point(
                zone, axial_middle, zone.radius_min + distance, 0.0, basis,
            )
            push!(
                curve,
                _append_damping_point!(points, zone_ids, point, zone_id),
            )
            push!(weights, normalized_damping(zone, point))
        end
        _append_damping_line!(connectivity, offsets, curve)
        return nothing
    end

    function _damping_zone_parameters(zone::DampingZone, index)
        return "$index: plane origin=$(Tuple(zone.origin)), direction=$(Tuple(zone.direction)), " *
               "length=$(zone.length), overlimit=$(zone.overlimit), " *
               "rate=$(zone.rate), factors=$(Tuple(zone.factors))"
    end

    function _damping_zone_parameters(zone::DampingBox, index)
        directions = String[]
        for axis in eachindex(zone.directions)
            bits = zone.directions[axis]
            lower = axis == 1 ? "left" : axis == length(zone.directions) ? "bottom" : "front"
            upper = axis == 1 ? "right" : axis == length(zone.directions) ? "top" : "back"
            (bits & 0x01) != 0 && push!(directions, lower)
            (bits & 0x02) != 0 && push!(directions, upper)
        end
        return "$index: box minimum=$(Tuple(zone.minimum_min))..$(Tuple(zone.minimum_max)), " *
               "maximum=$(Tuple(zone.maximum_min))..$(Tuple(zone.maximum_max)), " *
               "directions=$(join(directions, ',')), overlimit=$(zone.overlimit), " *
               "rate=$(zone.rate), factors=$(Tuple(zone.factors))"
    end

    function _damping_zone_parameters(zone::DampingCylinder, index)
        return "$index: cylinder axis=$(Tuple(zone.axis_origin))->$(Tuple(zone.axis_origin + zone.axis_direction)), " *
               "radii=$(zone.radius_min)-$(zone.radius_max), overlimit=$(zone.overlimit), " *
               "rate=$(zone.rate), factors=$(Tuple(zone.factors))"
    end

    function _damping_zone_parameters(zone::UniformFlowZone, index)
        return "$index: uniform flow box=$(Tuple(zone.lower))..$(Tuple(zone.upper)), " *
               "direction=$(Tuple(zone.direction)), times=$(zone.times), speeds=$(zone.speeds), " *
               "coefdt=$(zone.coefdt), psi=$(zone.psi), beta=$(zone.beta)"
    end

    function _append_flow_profile!(points, connectivity, offsets, weights, zone_ids,
            zone::UniformFlowZone{D}, zone_id) where D
        center = (zone.lower + zone.upper) / 2
        curve = Int[]
        for fraction in range(0.0, 1.0; length = 65)
            point = setindex(center,
                zone.lower[zone.axis] + fraction * (zone.upper[zone.axis] - zone.lower[zone.axis]),
                zone.axis)
            push!(curve, _append_damping_point!(points, zone_ids, _damping_point3(point), zone_id))
            push!(weights, normalized_damping(zone, point))
        end
        _append_damping_line!(connectivity, offsets, curve)
        return nothing
    end

    function _points_matrix(points::Vector{SVector{3, Float64}})
        matrix = Matrix{Float64}(undef, 3, length(points))
        for (index, point) in enumerate(points)
            matrix[:, index] = point
        end
        return matrix
    end

    function _damping_visualization_geometry(zones, positions, kernel, dimension)
        isempty(zones) && return nothing
        isempty(positions) &&
            throw(ArgumentError("damping visualization requires particle positions"))
        isfinite(kernel.H) && kernel.H > 0 ||
            throw(ArgumentError("damping visualization requires a finite positive support radius"))

        zone_points = SVector{3, Float64}[]
        zone_connectivity = Int64[]
        zone_offsets = Int64[0]
        zone_ids = Int32[]
        zone_weights = Float64[]
        profile_points = SVector{3, Float64}[]
        profile_connectivity = Int64[]
        profile_offsets = Int64[0]
        profile_weights = Float64[]
        profile_zone_ids = Int32[]
        fallback_width = Float64(kernel.H)

        for (zone_id, zone) in enumerate(zones)
            if zone isa UniformFlowZone
                length(zone.lower) == dimension ||
                    throw(DimensionMismatch("uniform flow dimension must match the simulation"))
                _append_box_wireframe!(
                    zone_points, zone_connectivity, zone_offsets, zone_ids, zone_weights,
                    zone, zone_id, zone.lower, zone.upper,
                )
                _append_flow_profile!(
                    profile_points, profile_connectivity, profile_offsets,
                    profile_weights, profile_zone_ids, zone, zone_id,
                )
            elseif zone isa DampingZone
                length(zone.origin) == dimension ||
                    throw(DimensionMismatch("damping zone dimension must match the simulation"))
                basis, bounds = _append_zone_wireframe!(
                    zone_points, zone_connectivity, zone_offsets, zone_ids, zone_weights,
                    zone, zone_id, positions, fallback_width,
                )
                _append_zone_profile!(
                    profile_points, profile_connectivity, profile_offsets,
                    profile_weights, profile_zone_ids, zone, zone_id, basis, bounds,
                )
            elseif zone isa DampingBox
                length(zone.minimum_min) == dimension ||
                    throw(DimensionMismatch("damping box dimension must match the simulation"))
                _append_box_wireframe!(
                    zone_points, zone_connectivity, zone_offsets, zone_ids, zone_weights,
                    zone, zone_id,
                )
                _append_box_profile!(
                    profile_points, profile_connectivity, profile_offsets,
                    profile_weights, profile_zone_ids, zone, zone_id,
                )
            elseif zone isa DampingCylinder
                dimension == 3 ||
                    throw(DimensionMismatch("cylinder damping requires a 3D simulation"))
                axial, basis = _append_cylinder_wireframe!(
                    zone_points, zone_connectivity, zone_offsets, zone_ids, zone_weights,
                    zone, zone_id, positions, fallback_width,
                )
                _append_cylinder_profile!(
                    profile_points, profile_connectivity, profile_offsets,
                    profile_weights, profile_zone_ids, zone, zone_id, axial, basis,
                )
            else
                throw(ArgumentError("unsupported damping visualization for $(typeof(zone))"))
            end
        end

        zone_parameters = join(
            [_damping_zone_parameters(zone, index) for (index, zone) in enumerate(zones)],
            "\n",
        )
        intensity_definition = any(zone -> zone isa UniformFlowZone, zones) ?
            "Uniform flow uses a normalized double-tanh blending profile; damping zones use squared ramps." :
            all(zone -> zone isa DampingZone, zones) ?
            "NormalizedDamping = min(s / length, 1)^2" :
            "NormalizedDamping is the squared, clamped ramp defined by each zone."
        zone_attributes = Pair{String, Any}[
            "CoordinateDimension" => Int32(dimension),
            "Definition" =>
                "Planar and cylindrical wireframes use initial particle bounds " *
                "along unbounded axes; box zones use their configured bounds.",
            "IntensityDefinition" => intensity_definition,
            "ZoneParameters" => zone_parameters,
        ]
        profile_attributes = Pair{String, Any}[
            "CoordinateDimension" => Int32(dimension),
            "Definition" => intensity_definition *
                " Damping multiplies velocity by max(0, 1 - dt * rate * profile * factors[d]); " *
                "uniform flow blends towards its target with min(1, dt * coefdt * profile), " *
                "or profile directly when coefdt is zero.",
            "ReferenceLines" => "NormalizedDamping = 0 and 1",
            "ZoneParameters" => zone_parameters,
        ]
        return DampingVisualizationGeometry(
            _points_matrix(zone_points), zone_connectivity, zone_offsets, zone_ids,
            zone_weights,
            _points_matrix(profile_points), profile_connectivity, profile_offsets,
            profile_weights, profile_zone_ids, zone_attributes, profile_attributes,
        )
    end

    function DampingBlockWriter(root::HDF5.Group, geometry, capacity)
        no_arrays = Pair{String, Any}[]
        no_fields = Pair{String, Any}[]
        blocks = MeasurementBlock[
            MeasurementBlock(
                root, DAMPING_ZONE_BLOCK, geometry.zone_points,
                no_arrays,
                [
                    "NormalizedDamping" => geometry.zone_weights,
                    "ZoneId" => geometry.zone_ids,
                ],
                no_fields,
                geometry.zone_attributes, capacity;
                vertices = false,
                line_connectivity = geometry.zone_connectivity,
                line_offsets = geometry.zone_offsets,
            ),
            MeasurementBlock(
                root, DAMPING_PROFILE_BLOCK, geometry.profile_points,
                no_arrays,
                [
                    "NormalizedDamping" => geometry.profile_weights,
                    "ZoneId" => geometry.profile_zone_ids,
                ],
                no_fields, geometry.profile_attributes, capacity;
                vertices = false,
                line_connectivity = geometry.profile_connectivity,
                line_offsets = geometry.profile_offsets,
            ),
        ]
        return DampingBlockWriter(blocks, 0)
    end

    function append_damping_frame!(writer::DampingBlockWriter, time)
        times = Float64[time]
        for block in writer.blocks
            _flush_block!(block, times, writer.frames_written)
        end
        writer.frames_written += 1
        return writer
    end

    """
        SetupVTKOutput(SimMetaData, SimParticles, SimKernel, Dimensions;
                       measurements = nothing, fluid_type = nothing, damping = (),
                       floating_state = nothing, floating_markers = Int[])

    Prepare VTK/HDF5 output. Returns a named tuple with `save_particles`,
    `save_grid` and `close_files` functions. Uses single or multi-file mode
    depending on `SimMetaData.ExportSingleVTKHDF`.

    In single file mode the frames pass through the buffered writers
    (`PolyDataFrameWriter`, `GridFrameWriter`): up to `frames_per_flush` frames are
    held in host memory and written together, the number following from
    `SimMetaData.GPUOutputBufferBytes` and the size of a frame (see
    `buffered_frames`). Dense grid frames are also checked against their
    remaining byte budget and may flush sooner. `close_files` writes the
    frames still pending.

    Without measurements, damping or floating bodies the combined file is a temporal `PolyData`
    at `/VTKHDF`. Otherwise output uses a `MultiBlockDataSet`:
    particles are written to `/VTKHDF/Particles`, measurement categories and
    damping geometry are sibling blocks, and every block shares the same time
    steps and is linked from `/VTKHDF/Assembly`. Damping geometry is also
    included in each numbered file when multi-file output is selected.
    Measurements cannot be requested in multi-file mode.

    Supplying an initial `floating_state` and its `floating_markers` adds a
    `FloatingBodies` block with one point per body at its centre of mass.
    Every `save_particles` call must supply the matching `body_state` (or a
    download containing it). Body forces and torques are saved by default,
    independently of particle `OutputVariables`.

    `variable_count=true` accepts changing host-frame lengths. Particle data
    is appended directly to temporal datasets (or written per numbered file),
    with current point counts and offsets; fixed-size staging is disabled.
    """
    mutable struct VTKOutputState
        SimMetaData::Any
        SimParticles::Any
        SimKernel::Any
        output_vars::Vector{String}
        multi_file::Bool
        variable_count::Bool
        composite_output::Bool
        has_host_pressure::Bool
        has_floating::Bool
        boundary_mode::Any
        c₀::Any
        ρ₀::Any
        p_bg::Any
        particle_savepath::String
        grid_savepath::String
        pos_buf::Any
        vec_bufs::Dict{String, Matrix}
        type_buf::Any
        press_buf::Any
        frame_writer::Union{Nothing, PolyDataFrameWriter}
        grid_writer::Union{Nothing, GridFrameWriter}
        measurement_writer::Any
        damping_writer::Any
        damping_geometry::Any
        floating_root::Any
        floating_markers::Any
        file_handles::Any
        on_measurement_sample::Any
        simulation_metadata::Union{Nothing, String}
    end

    @inline _vtk_particle_filename(s::VTKOutputState, iter) = "$(s.particle_savepath)_$(lpad(iter, 6, "0")).vtkhdf"
    @inline _vtk_grid_filename(s::VTKOutputState, iter) = "$(s.grid_savepath)_$(lpad(iter, 6, "0")).vtkhdf"
    @inline _vtk_field_source(s::VTKOutputState, name::AbstractString) = getproperty(s.SimParticles, Symbol(name))

    function _vtk_download_field_index(@nospecialize(download))
        d = Dict{Symbol, Int}()
        fields = download.fields
        for i in eachindex(fields)
            d[fields[i]] = i
        end
        return d
    end

    function _vtk_unshift_body_state(@nospecialize(bs), @nospecialize(origin))
        (bs === nothing || iszero(origin)) && return bs
        D = length(origin)
        return merge(bs, (; center = [SVector{D, Float64}(c) + origin for c in bs.center]))
    end

    function _vtk_default_body_state(s::VTKOutputState, @nospecialize(download))
        return s.has_floating && download !== nothing ?
            _vtk_unshift_body_state(download.floating, download.origin) : nothing
    end

    function _vtk_output_field(s::VTKOutputState, name::AbstractString)
        name == "Type" && return map!(Int8, s.type_buf, s.SimParticles.Type)
        if name == "Pressure" && !s.has_host_pressure
            return fill_pressure!(s.press_buf, s.SimParticles.Density, s.c₀, s.ρ₀, s.boundary_mode, nothing, s.p_bg)
        end
        src = _vtk_field_source(s, name)
        buf = get(s.vec_bufs, name, nothing)
        buf === nothing && return src
        return components!(buf, src)
    end

    @inline function _vtk_find_field(fields::AbstractVector{Symbol}, sym::Symbol)::Int
        @inbounds for i in eachindex(fields)
            fields[i] === sym && return i
        end
        return 0
    end

    function _vtk_stage_particle_slot(s::VTKOutputState, @nospecialize(download))
        fw = s.frame_writer
        fw === nothing && return nothing
        fields = download.fields::Vector{Symbol}
        buffers = download.buffers::AbstractVector
        pos_idx = _vtk_find_field(fields, :Position)
        positions = buffers[pos_idx]
        owners = download.ghost_index
        dl_origin = hasproperty(download, :origin) ? download.origin : nothing
        cols = next_columns(fw)
        if dl_origin === nothing
            fill_field!(view(fw.positions, :, cols), positions)
        else
            fill_shifted_field!(view(fw.positions, :, cols), positions, dl_origin)
        end
        dens_idx = 0
        for (buf, name) in zip(fw.data, s.output_vars)
            sym = Symbol(name)
            idx = _vtk_find_field(fields, sym)
            if sym === :Pressure && idx == 0
                dens_idx == 0 && (dens_idx = _vtk_find_field(fields, :Density))
                density = buffers[dens_idx]
                fill_pressure!(view(buf, cols), density, s.c₀, s.ρ₀, s.boundary_mode, nothing, s.p_bg)
                continue
            end
            src = buffers[idx]
            if buf isa AbstractMatrix
                dest = view(buf, :, cols)
                if owners !== nothing && sym in (:GhostPoints, :GhostNormals)
                    fill_boundary_field!(dest, src, owners; origin = sym === :GhostPoints ? dl_origin : nothing)
                elseif sym === :GhostPoints && dl_origin !== nothing && !iszero(dl_origin)
                    fill_shifted_field!(dest, src, dl_origin; skip_zero = true)
                else
                    fill_field!(dest, src)
                end
            else
                fill_field!(view(buf, cols), src)
            end
        end
        return nothing
    end

    function _vtk_save_particle_data(s::VTKOutputState, iteration, time = s.SimMetaData.TotalTime;
                                     @nospecialize(download = nothing), staged_slot::Bool = false,
                                     @nospecialize(body_state = _vtk_default_body_state(s, download)))
        s.has_floating && body_state === nothing &&
            throw(ArgumentError("Floating-body output requires the body state matching this particle frame"))
        floating_frame = s.has_floating ? (; state = body_state, markers = s.floating_markers, time) : nothing
        output_vars = s.output_vars
        SimParticles = s.SimParticles
        fw = s.frame_writer
        if s.variable_count
            download === nothing && !staged_slot || throw(ArgumentError("variable-count output requires a completed host frame"))
            data = Vector{Any}(undef, length(output_vars))
            for i in eachindex(output_vars)
                name = output_vars[i]
                src = _vtk_field_source(s, name)
                data[i] = name == "Type" ? Int8.(src) : ncomponents(src) == 3 ?
                    components!(Matrix{component_type(src)}(undef, 3, length(src)), src) : src
            end
            if s.multi_file
                SaveVTKHDF(s.file_handles.particle_files, iteration, _vtk_particle_filename(s, iteration),
                    components!(Matrix{Float64}(undef, 3, length(SimParticles.Position)), SimParticles.Position), output_vars, data...;
                    damping_geometry = s.damping_geometry, floating_frame)
            else
                root = s.file_handles.particle_files[s.composite_output ? "VTKHDF/Particles" : "VTKHDF"]
                try
                    AppendVTKHDFData(root, time, components!(Matrix{Float64}(undef, 3, length(SimParticles.Position)), SimParticles.Position), output_vars, data...)
                finally
                    close(root)
                end
            end
        elseif staged_slot
            push!(fw.times, Float64(time))
            fw.pending += 1
            fw.pending == fw.capacity && flush_frames!(fw)
        elseif download === nothing
            if s.multi_file
                output_data = Vector{Any}(undef, length(output_vars))
                for i in eachindex(output_vars)
                    output_data[i] = _vtk_output_field(s, output_vars[i])
                end
                SaveVTKHDF(s.file_handles.particle_files, iteration, _vtk_particle_filename(s, iteration),
                           components!(s.pos_buf, SimParticles.Position), output_vars, output_data...;
                           damping_geometry = s.damping_geometry, floating_frame,
                           simulation_metadata = s.simulation_metadata)
            elseif s.has_host_pressure || !("Pressure" in output_vars)
                srcs = Vector{Any}(undef, length(output_vars))
                for i in eachindex(output_vars)
                    srcs[i] = _vtk_field_source(s, output_vars[i])
                end
                append_frame!(fw, time, SimParticles.Position, srcs...)
            else
                cols = next_columns(fw)
                fill_field!(view(fw.positions, :, cols), SimParticles.Position)
                for (buf, name) in zip(fw.data, output_vars)
                    if name == "Pressure"
                        fill_pressure!(view(buf, cols), SimParticles.Density, s.c₀, s.ρ₀, s.boundary_mode, nothing, s.p_bg)
                    else
                        src = _vtk_field_source(s, name)
                        if buf isa AbstractMatrix
                            fill_field!(view(buf, :, cols), src)
                        else
                            fill_field!(view(buf, cols), src)
                        end
                    end
                end
                push!(fw.times, Float64(time))
                fw.pending += 1
                fw.pending == fw.capacity && flush_frames!(fw)
            end
        else
            fidx = _vtk_download_field_index(download)
            positions = download.buffers[fidx[:Position]]
            owners = download.ghost_index
            dl_origin = download.origin
            if s.multi_file
                fill_shifted_field!(s.pos_buf, positions, dl_origin)
                output_data = Vector{Any}(undef, length(output_vars))
                for i in eachindex(output_vars)
                    name = output_vars[i]
                    sym = Symbol(name)
                    if sym === :Pressure && !haskey(fidx, :Pressure)
                        density = download.buffers[fidx[:Density]]
                        output_data[i] = fill_pressure!(s.press_buf, density, s.c₀, s.ρ₀, s.boundary_mode, nothing, s.p_bg)
                        continue
                    end
                    src = download.buffers[fidx[sym]]
                    if name == "Type"
                        output_data[i] = map!(Int8, s.type_buf, src)
                        continue
                    end
                    buf = get(s.vec_bufs, name, nothing)
                    if buf === nothing
                        fsrc = _vtk_field_source(s, name)
                        output_data[i] = src isa Vector && eltype(src) === eltype(fsrc) ? src : copyto!(fsrc, src)
                        continue
                    end
                    if owners !== nothing && sym in (:GhostPoints, :GhostNormals)
                        output_data[i] = fill_boundary_field!(buf, src, owners; origin = sym === :GhostPoints ? dl_origin : nothing)
                    elseif sym === :GhostPoints && !iszero(dl_origin)
                        output_data[i] = fill_shifted_field!(buf, src, dl_origin; skip_zero = true)
                    else
                        output_data[i] = components!(buf, src)
                    end
                end
                SaveVTKHDF(s.file_handles.particle_files, iteration, _vtk_particle_filename(s, iteration),
                           s.pos_buf, output_vars, output_data...;
                           damping_geometry = s.damping_geometry, floating_frame,
                           simulation_metadata = s.simulation_metadata)
            else
                _vtk_stage_particle_slot(s, download)
                push!(fw.times, Float64(time))
                fw.pending += 1
                fw.pending == fw.capacity && flush_frames!(fw)
            end
        end
        if s.measurement_writer !== nothing
            append_measurements!(s.measurement_writer, time, SimParticles)
            s.on_measurement_sample === nothing ||
                s.on_measurement_sample(Float64(time), s.measurement_writer)
        end
        s.damping_writer === nothing ||
            append_damping_frame!(s.damping_writer, time)
        s.floating_root === nothing ||
            append_floating_frame!(s.floating_root, time, body_state, s.floating_markers)
        return nothing
    end

    function _vtk_save_cell_grid(s::VTKOutputState, iteration, @nospecialize(cells), @nospecialize(SimParticles), time = s.SimMetaData.TotalTime)
        if s.SimMetaData.ExportGridCells
            isempty(cells) && return nothing
            cell_edge = grid_cell_edge(s.SimKernel, s.SimMetaData)
            if s.multi_file
                SaveCellGridVTKHDF(_vtk_grid_filename(s, iteration), cell_edge, cells)
            else
                append_grid_frame!(s.grid_writer, time, cell_edge, cells)
            end
        end
        return nothing
    end

    function _vtk_close_files(s::VTKOutputState)
        if s.multi_file
            for i in eachindex(s.file_handles.particle_files)
                isassigned(s.file_handles.particle_files, i) || continue
                f = s.file_handles.particle_files[i]
                isopen(f) && close(f)
            end
        else
            if isopen(s.file_handles.particle_files)
                s.frame_writer === nothing || flush_frames!(s.frame_writer)
                s.measurement_writer === nothing ||
                    flush_measurements!(s.measurement_writer)
                s.floating_root === nothing || close(s.floating_root)
                close(s.file_handles.particle_files)
            end
            if s.file_handles.grid_files !== nothing && isopen(s.file_handles.grid_files)
                flush_frames!(s.grid_writer)
                close(s.file_handles.grid_files)
            end
        end
        return nothing
    end

    struct _SaveParticlesFn
        state::VTKOutputState
    end
    (f::_SaveParticlesFn)(iteration, time = f.state.SimMetaData.TotalTime;
                          @nospecialize(download = nothing), staged_slot::Bool = false,
                          @nospecialize(body_state = _vtk_default_body_state(f.state, download))) =
        _vtk_save_particle_data(f.state, iteration, time; download, staged_slot, body_state)

    struct _StageParticlesFn
        state::VTKOutputState
    end
    (f::_StageParticlesFn)(@nospecialize(download)) = _vtk_stage_particle_slot(f.state, download)

    struct _SaveGridFn
        state::VTKOutputState
    end
    (f::_SaveGridFn)(iteration, @nospecialize(cells), @nospecialize(SimParticles), time = f.state.SimMetaData.TotalTime) =
        _vtk_save_cell_grid(f.state, iteration, cells, SimParticles, time)

    struct _CloseFilesFn
        state::VTKOutputState
    end
    (f::_CloseFilesFn)() = _vtk_close_files(f.state)

    @noinline function SetupVTKOutput(
            @nospecialize(SimMetaData), @nospecialize(SimParticles), @nospecialize(SimKernel), Dimensions::Int;
            @nospecialize(measurements::Union{Nothing, MeasurementConfig} = nothing),
            @nospecialize(fluid_type = nothing),
            @nospecialize(constants = nothing),
            @nospecialize(damping = ()),
            variable_count::Bool = false,
            @nospecialize(floating_state = nothing),
            @nospecialize(floating_markers = Int[]),
            @nospecialize(on_measurement_sample = nothing),
            simulation_metadata::Union{Nothing, String} = nothing,
        )
        measurement_plan = if measurements === nothing ||
                              !has_measurements(measurements)
            nothing
        else
            SimMetaData.ExportSingleVTKHDF ||
                throw(ArgumentError(
                    "SPH measurements require ExportSingleVTKHDF = true so " *
                    "they can be stored in the combined VTKHDF file",
                ))
            fluid_type === nothing &&
                throw(ArgumentError("SPH measurements require a fluid particle type"))
            resolve_measurements(measurements, Dimensions, SimKernel.H)
        end
        damping_zones = _output_damping_zones(damping)
        damping_geometry = isempty(damping_zones) ? nothing :
            _damping_visualization_geometry(
                damping_zones, SimParticles.Position, SimKernel, Dimensions,
            )
        has_floating = floating_state !== nothing
        has_floating && length(floating_markers) != length(floating_state.center) &&
            throw(DimensionMismatch("one group marker is required per floating body"))
        composite_output = measurement_plan !== nothing || damping_geometry !== nothing || has_floating

        # Generate save locations
        particle_savepath = joinpath(SimMetaData.SaveLocation, SimMetaData.SimulationName)
        grid_savepath = joinpath(SimMetaData.SaveLocation, "CellGrid_$(SimMetaData.SimulationName)")

        # File naming functions
        output_vars = Vector{String}(SimMetaData.OutputVariables)
        multi_file  = !SimMetaData.ExportSingleVTKHDF
        n = length(SimParticles.Position)
        FloatType = _metadata_float_type(SimMetaData)
        boundary_mode = _metadata_boundary_mode(SimMetaData)
        has_host_pressure = hasproperty(SimParticles, :Pressure)
        sim_constants = constants === nothing ? SimulationConstants{FloatType}() : constants
        c₀ = FloatType(sim_constants.c₀)
        ρ₀ = FloatType(sim_constants.ρ₀)
        p_bg = FloatType(sim_constants.BackgroundPressure)

        # Multi file mode: host arrays written for the output variables.
        pos_buf  = multi_file && !variable_count ? Matrix{component_type(SimParticles.Position)}(undef, 3, n) : nothing
        vec_bufs = Dict{String, Matrix}()
        if multi_file && !variable_count
            for name in output_vars
                (name == "Pressure" && !has_host_pressure) && continue
                src = getproperty(SimParticles, Symbol(name))
                if ncomponents(src) == 3
                    vec_bufs[name] = Matrix{component_type(src)}(undef, 3, n)
                end
            end
        end
        type_buf = multi_file && !variable_count && "Type" in output_vars ? Vector{Int8}(undef, n) : nothing
        press_buf = multi_file && !variable_count && "Pressure" in output_vars && !has_host_pressure ? Vector{FloatType}(undef, n) : nothing

        # Initialize storage for file handles and the frame writers of the single file mode
        frame_writer = nothing
        grid_writer  = nothing
        measurement_writer = nothing
        damping_writer = nothing
        floating_root = nothing
        frames_per_flush = 1
        writer_buffer_bytes = multi_file ?
            (pos_buf === nothing ? 0 : sizeof(pos_buf)) +
            sum(sizeof, values(vec_bufs); init = 0) +
            (type_buf === nothing ? 0 : sizeof(type_buf)) +
            (press_buf === nothing ? 0 : sizeof(press_buf)) : 0
        file_handles = if multi_file
            # Multi-file mode: vector for particle files
            # Frames written: the initial state plus one per output deadline.
            # Deadlines are clamped to `SimulationTime` (see `next_output_time`),
            # so a final frame lands on the end time even when it is not a
            # multiple of the interval or not listed in the schedule. One spare
            # slot guards against floating point rounding of the ratio;
            # `close_files` skips unassigned slots.
            n_outputs = if SimMetaData.OutputTimes isa AbstractVector
                count(t -> t < SimMetaData.SimulationTime, SimMetaData.OutputTimes) + 2
            else
                ceil(Int, SimMetaData.SimulationTime / SimMetaData.OutputTimes) + 2
            end
            (
                particle_files = Vector{HDF5.File}(undef, n_outputs),
                grid_files = nothing,
            )
        else
            descriptors = Vector{Any}(undef, length(output_vars))
            for i in eachindex(output_vars)
                name = output_vars[i]
                if name == "Type"
                    descriptors[i] = Int8[]
                elseif name == "Pressure" && !has_host_pressure
                    descriptors[i] = FloatType[]
                else
                    src = getproperty(SimParticles, Symbol(name))
                    descriptors[i] = ncomponents(src) == 3 ? Matrix{component_type(src)}(undef, 3, 0) : src
                end
            end

            # Frames held in host memory before a flush: the memory budget
            # divided by the size of a frame. A particle frame holds the
            # positions and the output variables. The grid estimate uses one
            # occupied cell per particle; its writer also checks actual frame
            # bytes against the remaining grid output budget.
            particle_frame_bytes = variable_count ? 0 : n * (3 * sizeof(fType) +
                               sum(d -> ncomponents(d) * sizeof(component_type(d)), descriptors; init = 0))
            frame_bytes = particle_frame_bytes
            if SimMetaData.ExportGridCells
                frame_bytes += grid_frame_bytes(n, Dimensions)
            end
            planned_frames = if SimMetaData.OutputTimes isa AbstractVector
                count(t -> t < SimMetaData.SimulationTime, SimMetaData.OutputTimes) + 2
            elseif isfinite(SimMetaData.OutputTimes) && SimMetaData.OutputTimes > 0
                ceil(Int, SimMetaData.SimulationTime / SimMetaData.OutputTimes) + 2
            else
                MAX_BUFFERED_FRAMES
            end
            frames_per_flush = variable_count ? 1 : min(buffered_frames(frame_bytes, SimMetaData.GPUOutputBufferBytes), max(1, planned_frames))

            # Single-file mode: handles for both files. With measurements the
            # particles are one block of a multiblock, otherwise the file is
            # the PolyData itself.
            OutputVTKHDF = h5open("$(particle_savepath).vtkhdf", "w")
            collection = nothing
            root = if !composite_output
                HDF5.create_group(OutputVTKHDF, "VTKHDF")
            else
                collection = create_collection_root(OutputVTKHDF)
                create_block(collection, PARTICLE_BLOCK)
            end
            if simulation_metadata !== nothing
                HDF5.attributes(collection === nothing ? root : collection)["SPHExampleMetaData"] = simulation_metadata
            end

            # Match small batches to a chunk. Large batches span chunks of
            # at most 1 MiB per dataset, including Float64 point positions.
            max_point_bytes = max(3 * sizeof(fType),
                maximum(d -> ncomponents(d) * sizeof(component_type(d)), descriptors; init = 0))
            chunk_size = particle_chunk_size(frames_per_flush * n, max_point_bytes)
            GenerateGeometryStructure(root, output_vars, descriptors...; chunk_size)
            GenerateStepStructure(root, output_vars, descriptors...)
            frame_writer = variable_count ? nothing :
                PolyDataFrameWriter(root, SimParticles.Position, output_vars, descriptors...; capacity = frames_per_flush)
            if composite_output
                if measurement_plan !== nothing
                    measurement_writer = MeasurementWriter(
                        collection, measurement_plan, fluid_type;
                        kernel = SimKernel, periodicity = SimMetaData.Periodicity,
                        capacity = frames_per_flush, constants = sim_constants,
                    )
                end
                damping_geometry === nothing ||
                    (damping_writer = DampingBlockWriter(
                        collection, damping_geometry, frames_per_flush,
                    ))
                has_floating && (floating_root = create_floating_block!(collection, floating_state, floating_markers))
                geometry_blocks = damping_geometry === nothing ? String[] : collect(DAMPING_BLOCK_NAMES)
                has_floating && push!(geometry_blocks, FLOATING_BLOCK)
                write_assembly!(
                    collection, PARTICLE_BLOCK,
                    measurement_plan === nothing ?
                        String[] : measurement_block_names(measurement_plan);
                    geometry_blocks,
                )
            end

            # Initialize grid file if needed
            if SimMetaData.ExportGridCells
                OutputVTKHDFGrid = h5open("$(particle_savepath)_GridCells.vtkhdf", "w")
                root_grid = HDF5.create_group(OutputVTKHDFGrid, "VTKHDF")
                GenerateGeometryStructure(root_grid; vtk_file_type="UnstructuredGrid", chunk_size = 2^13)
                GenerateStepStructure(root_grid; vtk_file_type="UnstructuredGrid")
                remaining_budget = max(0, SimMetaData.GPUOutputBufferBytes - frames_per_flush * particle_frame_bytes)
                grid_budget = variable_count ? 0 : min(remaining_budget, frames_per_flush * grid_frame_bytes(n, Dimensions))
                grid_writer = GridFrameWriter(root_grid; capacity = frames_per_flush, budget_bytes = grid_budget)
                writer_buffer_bytes = frames_per_flush * particle_frame_bytes + grid_budget

                (particle_files = OutputVTKHDF, grid_files = OutputVTKHDFGrid)
            else
                writer_buffer_bytes = frames_per_flush * particle_frame_bytes
                (particle_files = OutputVTKHDF, grid_files = nothing)
            end
        end

        state = VTKOutputState(
            SimMetaData, SimParticles, SimKernel, output_vars, multi_file, variable_count,
            composite_output, has_host_pressure, has_floating, boundary_mode, c₀, ρ₀, p_bg,
            particle_savepath, grid_savepath, pos_buf, vec_bufs, type_buf, press_buf,
            frame_writer, grid_writer, measurement_writer, damping_writer, damping_geometry,
            floating_root, floating_markers, file_handles, on_measurement_sample, simulation_metadata,
        )

        # Return interface functions and handles
        return (
            save_particles = _SaveParticlesFn(state),
            stage_particles = _StageParticlesFn(state),
            frame_writer = frame_writer,
            measurement_writer = measurement_writer,
            save_grid = _SaveGridFn(state),
            close_files = _CloseFilesFn(state),
            file_handles = file_handles,  # For advanced access if needed
            variable_names = output_vars,
            frames_per_flush = frames_per_flush,
            writer_buffer_bytes = writer_buffer_bytes,
        )
    end
end
