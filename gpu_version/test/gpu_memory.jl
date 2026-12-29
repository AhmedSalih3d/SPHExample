module GPUMemoryTests

using Test, SPHExampleGPU, CUDA, StaticArrays, HDF5, LinearAlgebra

include(joinpath(@__DIR__, "..", "benchmark", "memory_buffers.jl"))
include(joinpath(@__DIR__, "..", "benchmark", "cases.jl"))

const DRIVER = SPHExampleGPU.SPHCellList

function fixture(D, T; double_position = false, shifting = NoShifting,
                 kernel_output = NoKernelOutput, boundary = NoMDBC)
    points = vec([SVector{D, T}(ntuple(d -> T(Tuple(index)[d]) * T(0.02), D))
                  for index in CartesianIndices(ntuple(_ -> 0:3, D))])
    geometry = [SPHGeometry{D, T}(points; Density = 1000, GroupMarker = 1, Type = Fluid)]
    metadata = SimulationMetaData{D, T, shifting, kernel_output, boundary}(
        SimulationName = "Memory", SaveLocation = tempdir(), GPUDoublePosition = double_position)
    host = AllocateDataStructures(geometry, metadata)
    return (; host, metadata, geometry)
end

function hdf_datasets(path)
    datasets = Dict{String, Any}()
    function visit(group, prefix)
        for name in keys(group)
            item = group[name]
            key = prefix * "/" * name
            if item isa HDF5.Group
                visit(item, key)
            else
                data = read(item)
                datasets[key] = (eltype(data), size(data), data)
            end
            close(item)
        end
    end
    h5open(path, "r") do file
        visit(file, "")
    end
    return datasets
end

function simulate(build, T; compact, double_position, graph, async, scheme, queue_bytes = 1024^2)
    return mktempdir() do save
        kwargs = build(T, save)
        metadata = kwargs.SimMetaData
        metadata.GPUCompactBuffers = compact
        metadata.GPUFusePredictor = false # Keep exact allocation comparisons on the same arithmetic path.
        metadata.GPUDoublePosition = double_position
        metadata.GPUUseGraph = graph
        metadata.GPUAsyncOutput = async
        metadata.GPUOutputQueueBytes = queue_bytes
        metadata.SimulationTime = T(0.006)
        metadata.OutputTimes = T(0.002)
        metadata.ExportGridCells = true
        host = AllocateDataStructures(kwargs.SimGeometry, metadata)
        logger = SimulationLogger(save)
        try
            redirect_stdout(devnull) do
                RunSimulation(; merge(kwargs, (; SimTimeStepping = scheme))...,
                    SimParticles = host, SimLogger = logger)
            end
        finally
            close(logger.LoggerIo)
        end
        order = sortperm(host.ID)
        active_fields = filter(name -> !(name in DRIVER.OPTIONAL_PARTICLE_FIELDS && !hasproperty(host, name)),
            DRIVER.DOWNLOADABLE_FIELDS)
        fields = Dict(name => (eltype(getproperty(host, name)), getproperty(host, name)[order])
            for name in active_fields)
        return (; steps = metadata.Iteration, time = metadata.TotalTime,
            position = (eltype(host.Position), host.Position[order]), fields,
            particles = hdf_datasets(joinpath(save, metadata.SimulationName * ".vtkhdf")),
            cells = hdf_datasets(joinpath(save, metadata.SimulationName * "_GridCells.vtkhdf")))
    end
end

function updated_case(T, save)
    normal = SVector{2, T}(0, 0.1)
    wall = SVector{2, T}(0.5, 0)
    ghost = wall + normal
    fluid = [ghost + SVector{2, T}(T(i) * T(0.04), T(j) * T(0.04)) for i in -2:2 for j in -2:2]
    geometry = [
        SPHGeometry{2, T}(Particles = particle_struct_array([wall], T(1000);
            GhostPoints = [ghost], GhostNormals = [normal]), GroupMarker = 1, Type = Moving,
            Motion = MotionDetails{2, T}(Velocity = T(0.1), StartTime = -one(T), Duration = one(T),
                Direction = SVector{2, T}(1, 0))),
        SPHGeometry{2, T}(fluid; Density = 999, GroupMarker = 2, Type = Fluid),
    ]
    constants = SimulationConstants{T}(dx = T(0.04), c₀ = T(20), g = zero(T))
    metadata = SimulationMetaData{2, T, PlanarShifting, StoreKernelOutput, UpdatedMDBC}(
        SimulationName = "MemoryUpdated", SaveLocation = save,
        VisualizeInParaview = false, OpenLogFile = false)
    return (; SimGeometry = geometry, SimMetaData = metadata, SimConstants = constants,
        SimKernel = SPHKernelInstance{2, T}(WendlandC2(); dx = constants.dx),
        SimViscosity = Laminar(), SimDensityDiffusion = ZeroDensityDiffusion())
end

function floating_case(T, save; D)
    points = [SVector{D, T}(ntuple(d -> one(T) + T((i >> (d - 1)) & 1) * T(0.02), D))
              for i in 0:(2^D - 1)]
    geometry = [SPHGeometry{D, T}(points; Density = 1000, GroupMarker = 1, Type = Floating,
        Floating = FloatingDetails{T}(RelativeWeight = T(1.2)))]
    constants = SimulationConstants{T}(dx = T(0.02), c₀ = T(20))
    metadata = SimulationMetaData{D, T}(SimulationName = "MemoryFloating", SaveLocation = save,
        VisualizeInParaview = false, OpenLogFile = false)
    return (; SimGeometry = geometry, SimMetaData = metadata, SimConstants = constants,
        SimKernel = SPHKernelInstance{D, T}(WendlandC2(); dx = constants.dx),
        SimViscosity = ArtificialViscosity(), SimDensityDiffusion = ZeroDensityDiffusion())
end

@testset "GPU compact buffers" begin
    @testset "low-level defaults and exact allocation savings" begin
        for D in (2, 3), T in (Float32, Float64), double_position in (false, true)
            f = fixture(D, T; double_position)
            full = upload_particles(f.host; position_type = position_float_type(f.metadata))
            full_support = GPUSupportArrays{D, T}(length(f.host);
                position_type = position_float_type(f.metadata))
            compact = upload_particles(f.host, f.metadata)
            support = GPUSupportArrays{D, T}(length(f.host), f.metadata)
            @test eltype(full.ID) === Int
            @test eltype(full.GroupMarker) === UInt
            @test eltype(compact.ID) === Int32
            @test eltype(compact.GroupMarker) === UInt8
            @test eltype(f.host.ID) === Int32
            @test eltype(f.host.GroupMarker) === UInt8
            wrapped = GPUParticles{D, T, position_float_type(f.metadata), typeof(full.scratch)}(
                (getproperty(full, field) for field in fieldnames(typeof(full)))...)
            @test typeof(wrapped) === typeof(full)
            @test wrapped.ID === full.ID
            for field in (:GhostPoints, :GhostNormals, :Kernel, :KernelGradient)
                @test length(getproperty(full, field)) == length(f.host)
                @test isempty(getproperty(compact, field))
            end
            @test isempty(compact.GhostIndex)
            @test isempty(compact.scratch.GhostPoints)
            @test isempty(compact.scratch.GhostNormals)
            @test isempty(compact.scratch.Acceleration)
            @test !hasproperty(compact, :Pressure) && !hasproperty(full, :Pressure)
            @test !hasproperty(compact.scratch, :Pressure) && !hasproperty(full.scratch, :Pressure)
            @test !hasproperty(f.host, :Pressure)
            @test length(full.scratch.Acceleration) == length(f.host)
            @test isempty(support.∇Cᵢ) && isempty(support.∇◌rᵢ)
            @test length(full_support.∇Cᵢ) == length(f.host)
            @test length(full_support.∇◌rᵢ) == length(f.host)
            @test support.boundary_data === nothing
            @test support.InvDensity === nothing && support.Pressure === nothing
            @test full_support.InvDensity === nothing && full_support.Pressure === nothing
            @test support.InvDensityₙ⁺ === nothing && support.Pressureₙ⁺ === nothing
            @test !support.FusePredictor
            @test uses_pos_cells(support) == (position_float_type(f.metadata) !== T)
            n = length(f.host)
            @test full_support.PairSignal === nothing
            @test length(support.PairSignal) == 1
            pair_signal_bytes = sizeof(T)
            vel_rho_active = D == 3 && T === Float32
            @test full.VelRho === nothing
            @test full_support.VelRho === nothing && full_support.VelRhoₙ⁺ === nothing
            @test support.VelRho === nothing
            if vel_rho_active
                @test compact.VelRho !== nothing && compact.scratch.VelRho !== nothing
                @test compact.Velocity isa SPHExampleGPU.GPUCellGrid.VelRhoVelView
                @test compact.Density isa SPHExampleGPU.GPUCellGrid.VelRhoRhoView
                @test support.VelRhoₙ⁺ !== nothing
                @test support.Velocityₙ⁺ isa SPHExampleGPU.GPUCellGrid.VelRhoVelView
                @test support.ρₙ⁺ isa SPHExampleGPU.GPUCellGrid.VelRhoRhoView
            else
                @test compact.VelRho === nothing && isempty(compact.scratch.VelRho)
                @test support.VelRhoₙ⁺ === nothing
            end
            support_bytes = n * (2 * sizeof(T) + sizeof(SVector{D, T}) +
                sizeof(SVector{D, position_float_type(f.metadata)})) + pair_signal_bytes
            if uses_pos_cells(support)
                @test support.PosCells === support.PosCellsₙ⁺
                @test full_support.PosCells !== full_support.PosCellsₙ⁺
                support_bytes += n * sizeof(PosCell{D, T})
            end
            @test GPUMemoryBenchmark.device_buffer_bytes(support) == support_bytes
            expected = n * (2 * sizeof(eltype(full.GhostPoints)) + 2 * sizeof(eltype(full.GhostNormals)) +
                sizeof(T) + sizeof(SVector{D, T}) + sizeof(T) + sizeof(SVector{D, T}) +
                2 * (sizeof(Int) - sizeof(Int32)) + 2 * (sizeof(UInt) - sizeof(UInt8)) +
                sizeof(Int32) + sizeof(ParticleType) + sizeof(UInt8) +
                sizeof(SVector{D, T}) +
                (uses_pos_cells(support) ? sizeof(Int32) : 0) -
                (vel_rho_active ? sizeof(T) : 0)) - pair_signal_bytes
            full_bytes = GPUMemoryBenchmark.device_buffer_bytes((full, full_support))
            compact_bytes = GPUMemoryBenchmark.device_buffer_bytes((compact, support))
            @test full_bytes - compact_bytes == expected
            @test compact_bytes < 0.75 * full_bytes
            device_support = GPUSupportArrays{D, T}(compact, f.metadata)
            if uses_pos_cells(device_support)
                @test compact.CellID isa SPHExampleGPU.GPUCellGrid.CuPosCellIDView{D, T}
                @test parent(compact.CellID) === device_support.PosCells
                @test GPUMemoryBenchmark.device_buffer_bytes((compact, support)) -
                      GPUMemoryBenchmark.device_buffer_bytes((compact, device_support)) ==
                      n * (sizeof(PosCell{D, T}) + sizeof(SVector{D, position_float_type(f.metadata)}) +
                           sizeof(SVector{D, T}) + (vel_rho_active ? sizeof(T) + sizeof(T) : 0))
            else
                @test compact.CellID isa CuVector{Int32}
            end
            cl_aliased = SPHExampleGPU.GPUCellGrid.CellListWorkspace{D, position_float_type(f.metadata)}(n;
                deterministic = true,
                multi_cells = SPHExampleGPU.SPHCellList.cell_id_multi_cells_alias(compact.CellID))
            cl_standalone = SPHExampleGPU.GPUCellGrid.CellListWorkspace{D, position_float_type(f.metadata)}(n;
                deterministic = true)
            @test Base.mightalias(cl_aliased.MultiCells, compact.CellID)
            @test GPUMemoryBenchmark.device_buffer_bytes((compact, device_support, cl_standalone)) -
                  GPUMemoryBenchmark.device_buffer_bytes((compact, device_support, cl_aliased)) ==
                  max(1, cld(n, 2)) * sizeof(Int32)
            @test device_support.VelRho === nothing && device_support.VelRhoₙ⁺ === nothing
            @test isempty(device_support.ρₙ⁺) == vel_rho_active
            f.metadata.GPUPackVelRho = false
            unpacked_support = GPUSupportArrays{D, T}(n, f.metadata)
            @test unpacked_support.VelRho === nothing && unpacked_support.VelRhoₙ⁺ === nothing
            @test GPUMemoryBenchmark.device_buffer_bytes(unpacked_support) == support_bytes
            unpacked_gpu = upload_particles(f.host, f.metadata)
            unpacked_device_support = GPUSupportArrays{D, T}(unpacked_gpu, f.metadata)
            @test GPUMemoryBenchmark.device_buffer_bytes((unpacked_gpu, unpacked_device_support)) -
                  GPUMemoryBenchmark.device_buffer_bytes((compact, device_support)) == (vel_rho_active ? n * sizeof(T) : 0)
            f.metadata.GPUPackVelRho = true
            f.metadata.GPUCompactBuffers = false
            full_host = AllocateDataStructures(f.geometry, f.metadata)
            @test eltype(full_host.ID) === Int
            @test eltype(full_host.GroupMarker) === UInt
            legacy = upload_particles(full_host, f.metadata)
            legacy_support = GPUSupportArrays{D, T}(n, f.metadata)
            @test legacy_support.VelRho === nothing
            @test (legacy_support.VelRhoₙ⁺ !== nothing) == vel_rho_active
            @test GPUMemoryBenchmark.device_buffer_bytes((legacy, legacy_support)) ==
                full_bytes + pair_signal_bytes + (vel_rho_active ? 2 * n * sizeof(T) : 0)
            HTP = host_position_float_type(f.metadata)
            @test !hasproperty(f.host, :Cells)
            @test !hasproperty(f.host, :Kernel) && !hasproperty(f.host, :KernelGradient)
            @test !hasproperty(f.host, :GhostPoints) && !hasproperty(f.host, :GhostNormals)
            for field in (:Cells, :Kernel, :KernelGradient, :GhostPoints, :GhostNormals)
                @test hasproperty(full_host, field)
            end
            expected_host_saving = n * (sizeof(CartesianIndex{D}) + sizeof(T) + sizeof(SVector{D, T}) +
                sizeof(SVector{D, HTP}) + sizeof(SVector{D, T}) +
                (sizeof(Int) - sizeof(Int32)) + (sizeof(UInt) - sizeof(UInt8)))
            @test GPUMemoryBenchmark.host_particle_bytes(full_host) -
                  GPUMemoryBenchmark.host_particle_bytes(f.host) == expected_host_saving
        end
    end

    @testset "planar shifting allocates only the concentration gradient when compact" begin
        for (D, T) in ((2, Float32), (3, Float64))
            f = fixture(D, T; shifting = typeof(PlanarShifting(0.1)))
            ordinary = fixture(D, T)
            planar = fixture(D, T; shifting = PlanarShifting)
            for input in (length(f.host), upload_particles(f.host, f.metadata))
                baseline = GPUMemoryBenchmark.device_buffer_bytes(GPUSupportArrays{D,T}(input, ordinary.metadata))
                classic = GPUMemoryBenchmark.device_buffer_bytes(GPUSupportArrays{D,T}(input, f.metadata))
                complete = GPUMemoryBenchmark.device_buffer_bytes(GPUSupportArrays{D,T}(input, planar.metadata))
                @test classic - baseline == length(f.host) * sizeof(SVector{D,T})
                @test complete == classic
            end
        end
    end

    @testset "active modes retain required buffers" begin
        for D in (2, 3), T in (Float32, Float64), boundary in (SimpleMDBC, UpdatedMDBC)
            f = fixture(D, T; double_position = true, shifting = PlanarShifting,
                kernel_output = StoreKernelOutput, boundary)
            @test !hasproperty(f.host, :Cells)
            for field in (:Kernel, :KernelGradient, :GhostPoints, :GhostNormals)
                @test hasproperty(f.host, field)
            end
            f.metadata.ExportGridCells = true
            with_cells = AllocateDataStructures(f.geometry, f.metadata)
            @test hasproperty(with_cells, :Cells)
            gpu = upload_particles(f.host, f.metadata)
            support = GPUSupportArrays{D, T}(gpu, f.metadata)
            for field in (:Kernel, :KernelGradient)
                @test length(getproperty(gpu, field)) == length(f.host)
            end
            @test isempty(gpu.GhostPoints) && isempty(gpu.GhostNormals)
            @test isempty(gpu.scratch.GhostPoints) && isempty(gpu.scratch.GhostNormals)
            @test length(gpu.BoundarySlot) == length(f.host)
            @test all(iszero, Array(gpu.BoundarySlot))
            @test length(support.∇Cᵢ) == length(f.host)
            @test isempty(support.∇◌rᵢ)
            @test (support.boundary_data !== nothing) == (boundary === UpdatedMDBC)
            if boundary === UpdatedMDBC
                @test isempty(support.boundary_data.active)
                @test isempty(support.boundary_data.velocity)
                @test isempty(support.boundary_data.tangent_velocity)
                @test support.boundary_data.slots === gpu.BoundarySlot
            end
        end
    end

    @testset "boundary slots, exact savings and frame-local ghost downloads" begin
        for D in (2, 3), T in (Float32, Float64), TP in unique((T, Float64)),
            updated in (false, true)
            V = SVector{D, TP}
            normal = SVector{D, T}(ntuple(d -> d == D ? T(0.1) : zero(T), D))
            points = [V(ntuple(d -> d == 1 ? TP(k) / 10 : zero(TP), D)) for k in 10:-1:1]
            geometry = [SPHGeometry{D, T}(points; Density = 1000, GroupMarker = 1, Type = Fluid)]
            metadata = SimulationMetaData{D, T, NoShifting, NoKernelOutput, SimpleMDBC}(
                SimulationName = "BoundarySlots", SaveLocation = tempdir(), GPUDoublePosition = TP !== T)
            host = AllocateDataStructures(geometry, metadata)
            host.Type[[2, 7, 9]] .= Fixed
            host.GhostPoints[[2, 7, 9]] = points[[2, 7, 9]] .+ Ref(V(normal))
            host.GhostNormals[[2, 7, 9]] .= Ref(normal)
            full = upload_particles(host; position_type = TP)
            gpu = upload_particles(host; position_type = TP, boundary_only = true)
            dense_support = GPUSupportArrays{D, T}(length(host); position_type = TP, updated_mdbc = updated)
            support = GPUSupportArrays{D, T}(length(host); position_type = TP, updated_mdbc = updated,
                boundary_slots = gpu.BoundarySlot, boundary_count = length(gpu.GhostIndex))
            n, b = length(host), length(gpu.GhostIndex)
            ghost_bytes = sizeof(V) + sizeof(normal)
            state_bytes = updated ? sizeof(Bool) + 2 * sizeof(normal) : 0
            expected = (2n - b) * ghost_bytes + (n - b) * state_bytes - 2n * sizeof(Int32)
            @test GPUMemoryBenchmark.device_buffer_bytes((full, dense_support)) -
                GPUMemoryBenchmark.device_buffer_bytes((gpu, support)) == expected
            @test length(gpu.GhostPoints) == b == 3
            @test isempty(gpu.scratch.GhostPoints) && isempty(gpu.scratch.GhostNormals)
            map_pointer = UInt(pointer(gpu.BoundarySlot))
            ghost_pointer = UInt(pointer(gpu.GhostPoints))
            owner_pointer = UInt(pointer(gpu.GhostIndex))
            cells = CellListWorkspace{D, TP}(n)
            for _ in 1:3
                grid = DRIVER.rebuild_cell_list!(gpu, cells, T(2))
                owners, slots = Array(gpu.GhostIndex), Array(gpu.BoundarySlot)
                @test slots[owners] == Int32.(1:b)
                @test all(iszero, slots[Array(gpu.Type) .== Fluid])
                @test UInt(pointer(gpu.BoundarySlot)) == map_pointer
                @test UInt(pointer(gpu.GhostPoints)) == ghost_pointer
                @test UInt(pointer(gpu.GhostIndex)) == owner_pointer
                back = deepcopy(host)
                download_particles!(back, gpu, grid)
                @test back.GhostPoints[sortperm(back.ID)] == host.GhostPoints[sortperm(host.ID)]
                @test back.GhostNormals[sortperm(back.ID)] == host.GhostNormals[sortperm(host.ID)]
                download = DRIVER.OutputDownload(gpu, (:ID, :GhostPoints, :GhostNormals); cells = false)
                try
                    DRIVER.enqueue_download!(download, gpu)
                    # Mutate/rebuild after capture: the writer must use this frame's owners.
                    copyto!(gpu.Position, reverse(Array(gpu.Position)))
                    DRIVER.rebuild_cell_list!(gpu, cells, T(2))
                    async_back = deepcopy(host)
                    DRIVER.finish_download!(download, async_back, grid)
                    @test async_back.ID == back.ID
                    @test async_back.GhostPoints == back.GhostPoints
                    @test async_back.GhostNormals == back.GhostNormals
                finally
                    DRIVER.free!(download)
                end
            end
        end
    end

    @testset "guarded metadata, reordering and both download paths" begin
        for wide_id in (false, true), group_type in (UInt8, UInt16, UInt32, UInt)
            f = fixture(2, Float32; double_position = true)
            f.metadata.GPUCompactBuffers = false
            host = AllocateDataStructures(f.geometry, f.metadata)
            f.metadata.GPUCompactBuffers = true
            host.ID[1] = Int(typemax(Int32)) + Int(wide_id)
            host.GroupMarker[1] = group_type === UInt8  ? UInt(typemax(UInt8)) :
                                  group_type === UInt16 ? UInt(typemax(UInt8)) + UInt(1) :
                                  group_type === UInt32 ? UInt(typemax(UInt16)) + UInt(1) :
                                                          UInt(typemax(UInt32)) + UInt(1)
            gpu = upload_particles(host, f.metadata)
            @test eltype(gpu.ID) === (wide_id ? Int : Int32)
            @test eltype(gpu.GroupMarker) === group_type
            @test eltype(gpu.scratch.ID) === eltype(gpu.ID)
            @test eltype(gpu.scratch.GroupMarker) === eltype(gpu.GroupMarker)
            cells = CellListWorkspace{2, Float64}(length(host))
            for _ in 1:2
                grid = DRIVER.rebuild_cell_list!(gpu, cells, 10f0; constants = SimulationConstants{Float32}(dx = 0.02))
                back = deepcopy(host)
                download_particles!(back, gpu, grid)
                original_order, order = sortperm(host.ID), sortperm(back.ID)
                for field in (:ID, :GroupMarker, :Position, :Velocity, :Density)
                    @test getproperty(back, field)[order] == getproperty(host, field)[original_order]
                    @test eltype(getproperty(back, field)) === eltype(getproperty(host, field))
                end
                @test_throws ArgumentError download_particles!(back, gpu, grid, (:Kernel,))
                @test_throws ArgumentError DRIVER.OutputDownload(gpu, (:GhostPoints,); cells = false)
                download = DRIVER.OutputDownload(gpu, (:ID, :GroupMarker); cells = true)
                try
                    DRIVER.enqueue_download!(download, gpu)
                    DRIVER.finish_download!(download, back, grid)
                    @test back.ID == Array(gpu.ID)
                    @test back.GroupMarker == Array(gpu.GroupMarker)
                    @test eltype(back.ID) === Int
                    @test eltype(back.GroupMarker) === UInt
                finally
                    DRIVER.free!(download)
                end
            end
        end
        f = fixture(2, Float32)
        f.metadata.GPUCompactBuffers = false
        host = AllocateDataStructures(f.geometry, f.metadata)
        f.metadata.GPUCompactBuffers = true
        host.ID[1] = typemax(Int)
        host.GroupMarker[1] = typemax(UInt)
        gpu = upload_particles(host, f.metadata)
        @test Array(gpu.ID) == host.ID
        @test Array(gpu.GroupMarker) == host.GroupMarker
        @test DRIVER.metadata_storage_type(Int32, Int, Int[typemin(Int32), typemax(Int32)]) === Int32
        @test DRIVER.metadata_storage_type(Int32, Int, Int[typemin(Int32) - Int(1)]) === Int
        @test DRIVER.metadata_storage_type(Int32, Int, Int[]) === Int32
        @test DRIVER.group_marker_storage_type(UInt[1, 255]) === UInt8
        @test DRIVER.group_marker_storage_type(UInt[1, 256]) === UInt16
        @test DRIVER.group_marker_storage_type(UInt[1, 65536]) === UInt32
        @test DRIVER.group_marker_storage_type(UInt[UInt(typemax(UInt32)) + UInt(1)]) === UInt
    end

    @testset "missing mode buffers fail before launching steps" begin
        f = fixture(2, Float32)
        gpu = upload_particles(f.host, f.metadata)
        gpu.Density = similar(gpu.Density, length(f.host) - 1)
        back = deepcopy(f.host)
        @test_throws ArgumentError download_particles!(back, gpu, CellGrid{2}())
        @test back == f.host
        for options in ((; kernel_output = StoreKernelOutput), (; shifting = PlanarShifting),
                (; shifting = typeof(PlanarShifting(0.1))), (; boundary = SimpleMDBC))
            f = fixture(2, Float32; options...)
            gpu = upload_particles(f.host; kernel_output = false, ghost_data = false)
            support = GPUSupportArrays{2, Float32}(length(f.host); shifting = false)
            cells = CellListWorkspace{2, Float32}(length(f.host))
            reduction = ReductionWorkspace{SVector{3, Float32}}(length(f.host))
            motion = MotionArrays(f.geometry, f.host)
            constants = SimulationConstants{Float32}(dx = 0.02)
            kernel = SPHKernelInstance{2, Float32}(WendlandC2(); dx = constants.dx)
            @test_throws ArgumentError SimulationLoop(ZeroDensityDiffusion(), ZeroViscosity(),
                kernel, f.metadata, constants, gpu, cells, support, reduction, motion, StepState{Float32}())
        end
    end

    @testset "compact ghost exports match full buffers in both output modes" begin
        function ghost_output_case(T, save)
            kwargs = updated_case(T, save)
            kwargs.SimMetaData.OutputVariables = ["ID", "Type", "GhostPoints", "GhostNormals"]
            return kwargs
        end
        for double_position in (false, true),
            scheme in (SymplecticTimeStepping(), SingleNeighborTimeStepping())
            reference = simulate(ghost_output_case, Float32; compact = false,
                double_position, graph = true, async = false, scheme)
            for async in (false, true)
                result = simulate(ghost_output_case, Float32; compact = true,
                    double_position, graph = true, async, scheme, queue_bytes = 0)
                @test result.steps == reference.steps
                @test result.time == reference.time
                @test result.position == reference.position
                @test result.cells == reference.cells
                for name in keys(result.fields)
                    if name in (:ID, :GroupMarker)
                        @test result.fields[name][2] == reference.fields[name][2]
                    else
                        @test result.fields[name] == reference.fields[name]
                    end
                end
                for key in keys(reference.particles)
                    if key in ("/VTKHDF/PointData/ID", "/VTKHDF/PointData/GroupMarker")
                        @test result.particles[key][2] == reference.particles[key][2]
                        @test result.particles[key][3] == reference.particles[key][3]
                    else
                        @test result.particles[key] == reference.particles[key]
                    end
                end
                types = result.particles["/VTKHDF/PointData/Type"][3]
                @test length(types) > length(result.position[2])
                fluid = vec(types .== Int8(Fluid))
                wall = vec(types .== Int8(Moving))
                for name in ("GhostPoints", "GhostNormals")
                    ghosts = result.particles["/VTKHDF/PointData/$name"][3]
                    @test all(iszero, ghosts[:, fluid])
                    @test any(!iszero, ghosts[:, wall])
                end
            end
        end
    end

    @testset "full simulations and exported datasets remain exact" begin
        builders = (
            (GPUMemoryBenchmark.generated_wedge_case, Float32, true, true, true),
            (still_wedge_mdbc, Float32, false, false, false),
            (moving_square_2d, Float64, false, false, false),
            (dambreak_3d, Float32, true, true, false),
            (updated_case, Float64, false, true, true),
            ((T, save) -> floating_case(T, save; D = 2), Float32, true, true, true),
            ((T, save) -> floating_case(T, save; D = 3), Float32, true, false, false),
        )
        for (build, T, double_position, graph, async) in builders,
            scheme in (SymplecticTimeStepping(), SingleNeighborTimeStepping())
            reference = simulate(build, T; compact = false, double_position, graph, async, scheme)
            result = simulate(build, T; compact = true, double_position, graph, async, scheme)
            @test reference.steps > 1
            @test result.steps == reference.steps
            @test result.time == reference.time
            @test result.position == reference.position
            @test result.cells == reference.cells
            for key in keys(reference.particles)
                if endswith(key, "/PointData/ID") || endswith(key, "/PointData/GroupMarker")
                    @test result.particles[key][2] == reference.particles[key][2]
                    @test result.particles[key][3] == reference.particles[key][3]
                else
                    @test result.particles[key] == reference.particles[key]
                end
            end
            @test issubset(keys(result.fields), keys(reference.fields))
            for name in keys(result.fields)
                if name in (:ID, :GroupMarker)
                    @test result.fields[name][2] == reference.fields[name][2]
                else
                    @test result.fields[name] == reference.fields[name]
                end
            end
            for name in setdiff(keys(reference.fields), keys(result.fields))
                @test all(iszero, reference.fields[name][2])
            end
        end
    end

    @testset "on-demand pressure output and probes without stored Pressure" begin
        for single_file in (true, false), async in (false, true)
            mktempdir() do save
                kwargs = updated_case(Float32, save)
                meta = kwargs.SimMetaData
                meta.ExportSingleVTKHDF = single_file
                meta.GPUAsyncOutput = async
                meta.SimulationTime = 0.004f0
                meta.OutputTimes = 0.002f0
                meta.OutputVariables = ["Pressure"]
                measurements = single_file ? MeasurementConfig(
                    pressure_probes = [MeasurementProbe("probe", (0.5, 0.1))],
                ) : nothing
                host = AllocateDataStructures(kwargs.SimGeometry, meta)
                @test !hasproperty(host, :Pressure)
                logger = SimulationLogger(save)
                try
                    redirect_stdout(devnull) do
                        RunSimulation(; kwargs..., SimTimeStepping = SymplecticTimeStepping(),
                            SimParticles = host, SimLogger = logger, SimMeasurements = measurements)
                    end
                finally
                    close(logger.LoggerIo)
                end
                @test !hasproperty(host, :Pressure)
                n = length(host)
                wall = findfirst(==(Moving), host.Type)
                expected_last = [particle_pressure(host.Density[i], host.Type[i],
                    kwargs.SimConstants.c₀, kwargs.SimConstants.ρ₀, UpdatedMDBC()) for i in eachindex(host)]
                if single_file
                    data = hdf_datasets(joinpath(save, meta.SimulationName * ".vtkhdf"))
                    pressures = data["/VTKHDF/Particles/PointData/Pressure"][3]
                    @test length(pressures) >= 2 * n
                    @test pressures[(end - n + 1):end] ≈ expected_last rtol = 1f-5
                    @test pressures[end - n + wall] < 0
                    probe_series = vec(data["/VTKHDF/PressureProbes/PointData/Pressure"][3])
                    @test length(probe_series) >= 2 && all(isfinite, probe_series)
                else
                    files = sort(filter(f -> endswith(f, ".vtkhdf"), readdir(save; join = true)))
                    @test length(files) >= 2
                    last_data = hdf_datasets(last(files))
                    pressures = last_data["/VTKHDF/PointData/Pressure"][3]
                    @test collect(keys(last_data)) ⊇ ["/VTKHDF/PointData/Pressure"]
                    @test !haskey(last_data, "/VTKHDF/PointData/Density")
                    @test pressures ≈ expected_last rtol = 1f-5
                    @test pressures[wall] < 0
                end
            end
        end
    end

    @testset "SalihBC + ConservativePressure (:conservative_ale) compact buffers" begin
        cp_ale = ConservativePressure(;
            iterations = 2, solve_every = 2, free_surface_threshold = 0.0,
            max_correction_ratio = 0.5, apply_to_density = false, bulk_viscosity = 0.15,
            shifting_pressure_coeff = 0.001, shifting_flow_coeff = 12.0,
            shifting_mode = :conservative_ale, conservative_viscosity = 0.0,
            salih_consistent_operators = true, velocity_filter = 0.10, edge_weight = :kernel)

        for D in (2, 3)
            dx = 0.05f0
            half = D == 2 ? 4 : 2
            pts_f = SVector{D, Float32}[]
            pts_w = SVector{D, Float32}[]
            for idx in Iterators.product(ntuple(_ -> (-half - 1):(half + 1), D)...)
                p = SVector{D, Float32}(Tuple(idx)) * dx
                if all(c -> abs(c) <= half, idx)
                    push!(pts_f, p)
                else
                    push!(pts_w, p)
                end
            end
            n_fluid = length(pts_f)
            n_total = n_fluid + length(pts_w)
            geom = [
                SPHGeometry{D, Float32}(pts_w; Density = 1000f0, GroupMarker = 1, Type = Fixed),
                SPHGeometry{D, Float32}(pts_f; Density = 1000f0, GroupMarker = 2, Type = Fluid),
            ]
            consts = SimulationConstants{Float32}(D; dx = dx, c₀ = 20f0, g = 0f0, δᵩ = 0.1f0, CFL = 0.2f0)
            kern = SPHKernelInstance{D, Float32}(WendlandC2(); dx = dx)

            # 1. Exact allocation & alias-aware accounting checks
            meta_c = SimulationMetaData{D, Float32, NoShifting, NoKernelOutput, SalihBC, NoLog}(
                SimulationName = "SalihCPMem", SaveLocation = tempdir(),
                GPUCompactBuffers = true, GPUCacheInteractionFields = (D == 2),
                GPUBoundaryForces = false, GPUFuseCorrector = true)
            host_c = AllocateDataStructures(geom, meta_c)
            gpu_c = upload_particles(host_c, meta_c; partitioned_salih = true)
            cl_c = CellListWorkspace{D, Float32}(n_total; partitioned = true,
                multi_cells = DRIVER.cell_id_multi_cells_alias(gpu_c.CellID))
            cl_c.n_fluid = n_fluid
            sup_c = GPUSupportArrays{D, Float32}(gpu_c, meta_c; kernel = kern,
                fuse_predictor = false, fuse_corrector = true,
                pack_vel_rho = gpu_c.VelRho isa CuVector{SPHExampleGPU.GPUCellGrid.VelRho{D, Float32}},
                partitioned_salih = true, omit_salih_velocity = true, n_fluid = n_fluid)
            cp_c = ConservativePressureState(cp_ale, Val(D), Float32, n_fluid;
                n_tau = n_total, n_total = n_total, prefer_fused = true,
                r_scratch = gpu_c.AccRate !== nothing ? gpu_c.AccRate : gpu_c.Acceleration,
                reorder_scratch = cl_c.ReorderScratch)

            @test gpu_c.BoundarySlot === nothing
            @test isempty(gpu_c.scratch.BoundarySlot)
            @test isempty(gpu_c.GhostIndex)
            @test sup_c.boundary_data.slots isa SPHExampleGPU.GPUKernels.PartitionedWallSlots
            @test sup_c.boundary_data.velocity === nothing
            if D == 2
                @test sup_c.InvDensity === sup_c.InvDensityₙ⁺
                @test sup_c.Pressure === sup_c.Pressureₙ⁺
            end
            @test !hasfield(typeof(cp_c.ws), :binv)
            @test !hasfield(typeof(cp_c.ws), :p_bulk_next)
            @test length(cp_c.ws.lambda) == n_fluid
            @test length(cp_c.ws.vel_grad) == n_fluid
            @test length(cp_c.ws.pmass) == n_fluid
            @test cp_c.ws.dm_dt.data.rc.obj === cp_c.ws.Ap.data.rc.obj
            @test cp_c.ws.r.data.rc.obj === (gpu_c.AccRate !== nothing ? gpu_c.AccRate : gpu_c.Acceleration).data.rc.obj
            @test cl_c.Perm.data.rc.obj === cl_c.ReorderScratch.data.rc.obj
            @test cl_c.CellIDScratch.data.rc.obj === cl_c.ReorderScratch.data.rc.obj

            # Non-zero-offset slices of ReorderScratch must not double-count in device_buffer_bytes
            @test GPUMemoryBenchmark.device_buffer_bytes((cl_c.Perm, cl_c.CellIDScratch)) ==
                  sizeof(cl_c.ReorderScratch)
            cp_full = ConservativePressureState(cp_ale, Val(D), Float32, n_total)
            @test GPUMemoryBenchmark.device_buffer_bytes((gpu_c, sup_c, cl_c, cp_c)) <
                  GPUMemoryBenchmark.device_buffer_bytes((gpu_c, sup_c, cl_c, cp_full))

            # 2. End-to-end RunSimulation parity (compact vs non-compact) + zero lazy auxiliary growth
            run_cp(compact::Bool) = mktempdir() do save
                m = SimulationMetaData{D, Float32, NoShifting, NoKernelOutput, SalihBC, StoreLog}(
                    SimulationName = "SalihCPParity", SaveLocation = save,
                    SimulationTime = 0.004f0, OutputTimes = [0.004f0],
                    VisualizeInParaview = false, ExportSingleVTKHDF = false,
                    ExportGridCells = false, OpenLogFile = false,
                    GPUCompactBuffers = compact, GPUCacheInteractionFields = (D == 2),
                    GPUBoundaryForces = false, GPUFusePredictor = false, GPUFuseCorrector = true)
                h = AllocateDataStructures(geom, m)
                for i in eachindex(h.Position)
                    if h.Type[i] == Fluid
                        x = h.Position[i]
                        h.Velocity[i] = SVector{D, Float32}(ntuple(d -> d == 1 ? 0.2f0 * sin(10f0 * x[2]) : 0f0, D))
                    end
                end
                logger = SimulationLogger(save)
                try
                    redirect_stdout(devnull) do
                        RunSimulation(; SimGeometry = geom, SimMetaData = m, SimConstants = consts,
                            SimKernel = kern, SimLogger = logger, SimParticles = h,
                            SimViscosity = Laminar(ν₀ = 1f-3), SimDensityDiffusion = LinearDensityDiffusion(),
                            SimTimeStepping = SymplecticTimeStepping(), SimConservativePressure = cp_ale)
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
                logtxt = read(joinpath(save, "SimulationOutput.log"), String)
                aux_matches = collect(eachmatch(r"GPU auxiliary arrays[^:]*: (\d+) bytes", logtxt))
                tot_matches = collect(eachmatch(r"GPU accounted buffers total: (\d+) bytes", logtxt))
                order = sortperm(h.ID)
                return (; steps = m.Iteration, pos = h.Position[order], vel = h.Velocity[order],
                    rho = h.Density[order],
                    aux_start = parse(Int, first(aux_matches).captures[1]),
                    aux_final = parse(Int, last(aux_matches).captures[1]),
                    tot_final = parse(Int, last(tot_matches).captures[1]))
            end

            ref = run_cp(false)
            cmp = run_cp(true)
            @test cmp.steps == ref.steps && cmp.steps > 1
            @test cmp.aux_start == cmp.aux_final # zero lazy auxiliary allocation on fused path
            @test cmp.tot_final < ref.tot_final
            @test maximum(norm, cmp.pos .- ref.pos) < 1f-5
            @test maximum(norm, cmp.vel .- ref.vel) < 1f-4
            @test maximum(abs, cmp.rho .- ref.rho) < 1f-2
        end
    end

    @testset "ISPH PPEWorkspace scratch aliasing and simulation parity" begin
        for D in (2, 3)
            dx = 0.05f0
            pts = D == 2 ?
                [SVector{2, Float32}((i + 0.5f0) * dx, (j + 0.5f0) * dx) for j in 0:9 for i in 0:9] :
                [SVector{3, Float32}((i + 0.5f0) * dx, (j + 0.5f0) * dx, (k + 0.5f0) * dx) for k in 0:4 for j in 0:4 for i in 0:4]
            n = length(pts)
            geom = [SPHGeometry{D, Float32}(pts; Density = 1000, GroupMarker = 1, Type = Fluid)]
            scheme = ISPHTimeStepping(; rtol = 1e-4, maxiter = 80, shifting_strength = 0.5, max_shift_fraction = 0.05)
            meta_full = SimulationMetaData{D, Float32}(SimulationName = "ISPHFull", SaveLocation = tempdir(),
                GPUCompactBuffers = false, GPUDoublePosition = false, TimeSteppingMode = scheme)
            meta_comp = SimulationMetaData{D, Float32}(SimulationName = "ISPHComp", SaveLocation = tempdir(),
                GPUCompactBuffers = true, GPUDoublePosition = false, TimeSteppingMode = scheme)
            g_f = upload_particles(AllocateDataStructures(geom, meta_full), meta_full)
            g_c = upload_particles(AllocateDataStructures(geom, meta_comp), meta_comp)
            cl_f = SPHExampleGPU.GPUCellGrid.CellListWorkspace{D, Float32}(n)
            cl_c = SPHExampleGPU.GPUCellGrid.CellListWorkspace{D, Float32}(n;
                multi_cells = SPHExampleGPU.SPHCellList.cell_id_multi_cells_alias(g_c.CellID))
            st_f = SPHExampleGPU.SPHCellList.allocate_isph_state(g_f, ArtificialViscosity();
                shifting = true, reorder_scratch = cl_f.ReorderScratch, compact = false)
            st_c = SPHExampleGPU.SPHCellList.allocate_isph_state(g_c, ArtificialViscosity();
                shifting = true, reorder_scratch = cl_c.ReorderScratch, compact = true)
            # Trigger lazy_pcg allocation on full workspace for fair comparison
            isempty(st_f.ppe.z) && (st_f.ppe.z = CUDA.zeros(Float32, n))
            isempty(st_f.ppe.d_alt) && (st_f.ppe.d_alt = CUDA.zeros(Float32, n))
            @test length(st_c.ppe.Ad) == n
            @test UInt(pointer(st_c.ppe.Ad)) == UInt(pointer(st_c.acc_proj))
            b_f = GPUMemoryBenchmark.device_buffer_bytes((g_f, cl_f, st_f))
            b_c = GPUMemoryBenchmark.device_buffer_bytes((g_c, cl_c, st_c))
            aliased_vecs = D == 3 ? 8 : 6
            @test g_c.Density isa SPHExampleGPU.GPUCellGrid.ConstScalarVector{Float32}
            @test isempty(g_c.scratch.Position)
            @test isempty(g_c.scratch.Velocity)
            @test b_f - b_c >= n * (aliased_vecs * sizeof(Float32) + 2 * sizeof(SVector{D, Float32}) + sizeof(Float32) + sizeof(Int32) + sizeof(ParticleType) + sizeof(UInt8))
        end

        # End-to-end 2D ISPH simulation parity between GPUCompactBuffers=false and true
        dx = 0.05f0
        fpts = [SVector{2, Float32}((i + 0.5f0) * dx, (j + 0.5f0) * dx) for j in 0:7 for i in 0:7]
        wpts = SVector{2, Float32}[]
        for layer in 1:2
            for i in -2:9; push!(wpts, SVector{2, Float32}((i + 0.5f0) * dx, (0.5f0 - layer) * dx)); end
            for j in 0:9
                push!(wpts, SVector{2, Float32}((0.5f0 - layer) * dx, (j + 0.5f0) * dx))
                push!(wpts, SVector{2, Float32}((7.5f0 + layer) * dx, (j + 0.5f0) * dx))
            end
        end
        c = SimulationConstants{Float32}(; dx = dx, ρ₀ = 1000f0, c₀ = 20f0, g = 9.81f0, CFL = 0.2f0)
        k = SPHKernelInstance{2, Float32}(WendlandC2(); dx = c.dx)
        scheme = ISPHTimeStepping(; rtol = 1e-5, maxiter = 100, fixed_dt = 0.0005, shifting_strength = 0.5, max_shift_fraction = 0.05)
        geom = [
            SPHGeometry{2, Float32}(wpts; Density = c.ρ₀, GroupMarker = 1, Type = Fixed),
            SPHGeometry{2, Float32}(fpts; Density = c.ρ₀, GroupMarker = 2, Type = Fluid),
        ]
        function run_isph(compact::Bool)
            sv = mktempdir()
            meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(;
                SimulationName = "ISPHMemParity", SaveLocation = sv,
                SimulationTime = 0.003, OutputTimes = 0.003,
                VisualizeInParaview = false, OpenLogFile = false,
                GPUCompactBuffers = compact, GPUDoublePosition = false,
            )
            p = AllocateDataStructures(geom, meta)
            l = SimulationLogger(sv)
            try
                res = RunSimulation(; SimGeometry = geom, SimMetaData = meta, SimConstants = c, SimKernel = k,
                    SimLogger = l, SimParticles = p, SimViscosity = Laminar(ν₀ = 1e-2),
                    SimDensityDiffusion = ZeroDensityDiffusion(), SimTimeStepping = scheme)
                fp = res.final_state.particles; ord = sortperm(fp.ID)
                return (steps = res.performance.steps, pos = copy(fp.Position[ord]), vel = copy(fp.Velocity[ord]))
            finally
                isopen(l.LoggerIo) && close(l.LoggerIo)
            end
        end
        r_full = run_isph(false)
        r_comp = run_isph(true)
        @test r_comp.steps == r_full.steps && r_comp.steps == 6
        @test maximum(norm, r_comp.pos .- r_full.pos) < 1f-6
        @test maximum(norm, r_comp.vel .- r_full.vel) < 1f-5
    end

    @testset "WCSPH ReorderScratch aliasing & vectorized SymMatF16View" begin
        pts3 = [SVector{3, Float32}(0.02f0 * i, 0.02f0 * j, 0.02f0 * k) for i in 0:3, j in 0:3, k in 0:3] |> vec
        geom3 = [SPHGeometry{3, Float32}(pts3; Density = 1000, GroupMarker = 1, Type = Fluid)]
        m3 = SimulationMetaData{3, Float32}(SimulationName = "Alias3D", SaveLocation = tempdir(),
            GPUCompactBuffers = true, GPUDoublePosition = false, GPUQuantizedStorage = true)
        g3 = upload_particles(AllocateDataStructures(geom3, m3), m3; rho0 = 1000f0)
        n3 = length(g3)
        alias = SPHExampleGPU.SPHCellList.acceleration_reorder_scratch_alias(g3)
        @test alias !== nothing && length(alias) == 2 * n3
        cl_own = SPHExampleGPU.GPUCellGrid.CellListWorkspace{3, Float32}(n3;
            multi_cells = SPHExampleGPU.SPHCellList.cell_id_multi_cells_alias(g3.CellID))
        cl_aliased = SPHExampleGPU.GPUCellGrid.CellListWorkspace{3, Float32}(n3;
            multi_cells = SPHExampleGPU.SPHCellList.cell_id_multi_cells_alias(g3.CellID),
            reorder_scratch = alias)
        @test GPUMemoryBenchmark.device_buffer_bytes((g3, cl_own)) - GPUMemoryBenchmark.device_buffer_bytes((g3, cl_aliased)) == 2 * n3 * sizeof(Int32)

        # Verify aligned UInt64 (2D) and 3×UInt32 (3D) SymMatF16View GPU round-trip
        s2_ref = [SVector{3, Float32}(1.25f-4 * i, -0.75f-4 * i, 2.5f-4 * i) for i in 1:16]
        v2 = SPHExampleGPU.GPUCellGrid.SymMatF16View{3, CuVector{SPHExampleGPU.GPUCellGrid.SymMatF16_2D}}(
            CUDA.zeros(SPHExampleGPU.GPUCellGrid.SymMatF16_2D, 16), 1.0f-3, 1.0f3)
        @cuda threads=16 blocks=1 ((dst, src) -> begin
            i = threadIdx().x
            @inbounds dst[i] = src[i]
            return nothing
        end)(v2, CuArray(s2_ref))
        out2 = CUDA.zeros(SVector{3, Float32}, 16)
        @cuda threads=16 blocks=1 ((dst, src) -> begin
            i = threadIdx().x
            @inbounds dst[i] = src[i]
            return nothing
        end)(out2, v2)
        @test maximum(norm, Array(out2) .- s2_ref) < 2f-6

        s3_ref = [SVector{6, Float32}(1f-4*i, -2f-4*i, 3f-4*i, -4f-4*i, 5f-4*i, 6f-4*i) for i in 1:16]
        v3 = SPHExampleGPU.GPUCellGrid.SymMatF16View{6, CuVector{SPHExampleGPU.GPUCellGrid.SymMatF16{6}}}(
            CUDA.zeros(SPHExampleGPU.GPUCellGrid.SymMatF16{6}, 16), 1.0f-3, 1.0f3)
        @cuda threads=16 blocks=1 ((dst, src) -> begin
            i = threadIdx().x
            @inbounds dst[i] = src[i]
            return nothing
        end)(v3, CuArray(s3_ref))
        out3 = CUDA.zeros(SVector{6, Float32}, 16)
        @cuda threads=16 blocks=1 ((dst, src) -> begin
            i = threadIdx().x
            @inbounds dst[i] = src[i]
            return nothing
        end)(out3, v3)
        @test maximum(norm, Array(out3) .- s3_ref) < 5f-6
    end

    @testset "GPUQuantizedStorage 3D VelRho16 + AccRate16 savings and accuracy" begin
        dx = 0.03f0
        fpts = [SVector{3, Float32}((i + 0.5f0) * dx, (j + 0.5f0) * dx, (k + 0.5f0) * dx)
                for k in 0:5 for j in 0:5 for i in 0:7]
        wpts = SVector{3, Float32}[]
        for k in -2:7, j in -2:7, i in -2:9
            if (k < 0) || (i < 0) || (i > 7) || (j < 0) || (j > 5)
                push!(wpts, SVector{3, Float32}((i + 0.5f0) * dx, (j + 0.5f0) * dx, (k + 0.5f0) * dx))
            end
        end
        c = SimulationConstants{Float32}(; dx = dx, ρ₀ = 1000f0, m₀ = 1000f0 * dx^3, c₀ = 35f0, δᵩ = 0.1f0, CFL = 0.2f0, g = 9.81f0)
        k = SPHKernelInstance{3, Float32}(WendlandC2(); dx = c.dx)
        geom = [
            SPHGeometry{3, Float32}(wpts; Density = c.ρ₀, GroupMarker = 1, Type = Fixed),
            SPHGeometry{3, Float32}(fpts; Density = c.ρ₀, GroupMarker = 2, Type = Fluid),
        ]
        n = length(fpts) + length(wpts)

        # Exact -24 B/particle savings (VelRho 16->8, scratch.VelRho 16->8, AccRate 16->8)
        m_c = SimulationMetaData{3, Float32}(SimulationName = "QC", SaveLocation = tempdir(),
            GPUCompactBuffers = true, GPUDoublePosition = false, GPUQuantizedStorage = false)
        m_q = SimulationMetaData{3, Float32}(SimulationName = "QQ", SaveLocation = tempdir(),
            GPUCompactBuffers = true, GPUDoublePosition = false, GPUQuantizedStorage = true)
        g_c = upload_particles(AllocateDataStructures(geom, m_c), m_c; rho0 = c.ρ₀)
        g_q = upload_particles(AllocateDataStructures(geom, m_q), m_q; rho0 = c.ρ₀)
        @test g_q.VelRho isa SPHExampleGPU.GPUCellGrid.VelRho16Array{3, Float32}
        @test g_q.AccRate isa CuVector{SPHExampleGPU.GPUCellGrid.AccRate16{3, Float32}}
        @test g_q.scratch.Position isa SPHExampleGPU.GPUCellGrid.PosDelta16View{3}
        s_c = GPUSupportArrays{3, Float32}(g_c, m_c)
        s_q = GPUSupportArrays{3, Float32}(g_q, m_q)
        @test GPUMemoryBenchmark.device_buffer_bytes((g_c, s_c)) -
              GPUMemoryBenchmark.device_buffer_bytes((g_q, s_q)) == 30 * n

        # End-to-end 3D simulation accuracy vs Float32
        function run_q3d(quant::Bool)
            sv = mktempdir()
            meta = SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(;
                SimulationName = "Q3DTest", SaveLocation = sv,
                SimulationTime = 0.015, OutputTimes = 0.015,
                VisualizeInParaview = false, OpenLogFile = false,
                GPUCompactBuffers = true, GPUDoublePosition = false,
                GPUQuantizedStorage = quant, GPUFuseCorrector = true,
            )
            p = AllocateDataStructures(geom, meta); l = SimulationLogger(sv)
            try
                res = RunSimulation(; SimGeometry = geom, SimMetaData = meta, SimConstants = c, SimKernel = k,
                    SimLogger = l, SimParticles = p, SimViscosity = ArtificialViscosity(α = 0.05),
                    SimDensityDiffusion = LinearDensityDiffusion(), SimTimeStepping = SymplecticTimeStepping())
                fp = res.final_state.particles; ord = sortperm(fp.ID)
                return (steps = res.performance.steps, pos = copy(fp.Position[ord]),
                        vel = copy(fp.Velocity[ord]), rho = copy(fp.Density[ord]))
            finally
                isopen(l.LoggerIo) && close(l.LoggerIo)
            end
        end
        r32 = run_q3d(false)
        r16 = run_q3d(true)
        @test r16.steps == r32.steps && r16.steps > 10
        @test maximum(norm, r16.pos .- r32.pos) < 1f-3 * dx
        @test maximum(abs, r16.rho .- r32.rho) < 0.2f0

        # 2D GPUQuantizedStorage exact -18 B/p savings (unpacked 2D: 2*12+12 -> 2*6+6 = -18 B/p)
        pts2 = [SVector{2, Float32}((i + 0.5f0) * dx, (j + 0.5f0) * dx) for j in 0:7 for i in 0:7]
        geom2 = [SPHGeometry{2, Float32}(pts2; Density = 1000f0, GroupMarker = 1, Type = Fluid)]
        m2_c = SimulationMetaData{2, Float32}(SimulationName = "Q2C", SaveLocation = tempdir(),
            GPUCompactBuffers = true, GPUDoublePosition = false, GPUQuantizedStorage = false)
        m2_q = SimulationMetaData{2, Float32}(SimulationName = "Q2Q", SaveLocation = tempdir(),
            GPUCompactBuffers = true, GPUDoublePosition = false, GPUQuantizedStorage = true)
        g2_c = upload_particles(AllocateDataStructures(geom2, m2_c), m2_c; rho0 = 1000f0)
        g2_q = upload_particles(AllocateDataStructures(geom2, m2_q), m2_q; rho0 = 1000f0)
        @test g2_q.VelRho isa SPHExampleGPU.GPUCellGrid.VelRho16Array{2, Float32}
        @test g2_q.AccRate isa CuVector{SPHExampleGPU.GPUCellGrid.AccRate16{2, Float32}}
        @test g2_q.scratch.Position isa SPHExampleGPU.GPUCellGrid.PosDelta16View{2}
        s2_c = GPUSupportArrays{2, Float32}(g2_c, m2_c)
        s2_q = GPUSupportArrays{2, Float32}(g2_q, m2_q)
        @test GPUMemoryBenchmark.device_buffer_bytes((g2_c, s2_c)) -
              GPUMemoryBenchmark.device_buffer_bytes((g2_q, s2_q)) == 22 * length(pts2)

        # ISPH GPUQuantizedStorage exact -8 B/p (2D) / -12 B/p (3D) savings via VecF16View
        for D in (2, 3)
            pts_i = D == 2 ? pts2 : fpts
            geom_i = [SPHGeometry{D, Float32}(pts_i; Density = 1000f0, GroupMarker = 1, Type = Fluid)]
            mi_c = SimulationMetaData{D, Float32}(SimulationName = "IQ_C", SaveLocation = tempdir(),
                GPUCompactBuffers = true, GPUDoublePosition = false, GPUQuantizedStorage = false,
                TimeSteppingMode = ISPHTimeStepping())
            mi_q = SimulationMetaData{D, Float32}(SimulationName = "IQ_Q", SaveLocation = tempdir(),
                GPUCompactBuffers = true, GPUDoublePosition = false, GPUQuantizedStorage = true,
                TimeSteppingMode = ISPHTimeStepping())
            gi_c = upload_particles(AllocateDataStructures(geom_i, mi_c), mi_c)
            gi_q = upload_particles(AllocateDataStructures(geom_i, mi_q), mi_q)
            @test gi_q.Velocity isa SPHExampleGPU.GPUCellGrid.VecF16View{D}
            @test gi_q.Acceleration isa SPHExampleGPU.GPUCellGrid.VecF16View{D}
            @test GPUMemoryBenchmark.device_buffer_bytes(gi_c) -
                  GPUMemoryBenchmark.device_buffer_bytes(gi_q) == 2 * D * sizeof(Float16) * length(pts_i)
        end
    end
end

end
