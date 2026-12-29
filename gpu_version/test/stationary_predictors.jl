module StationaryPredictorTests

using Test, SPHExampleGPU, CUDA, StaticArrays, LinearAlgebra

include(joinpath(@__DIR__, "..", "benchmark", "memory_buffers.jl"))

const DRIVER = SPHExampleGPU.SPHCellList
const FLOATING = SPHExampleGPU.GPUFloating
const STEP = SPHExampleGPU.GPUStepState

function fixture(D, T; double_position = false, types = (Fixed, Fluid, Moving, Floating),
                 move_particles = true)
    point(x) = SVector{D, T}(ntuple(d -> d == 1 ? T(x) : T(0.02), D))
    velocity = SVector{D, T}(ntuple(d -> d == 1 ? T(-0.1) : zero(T), D))
    body = [point(0.06) + SVector{D, T}(ntuple(d -> T((i >> (d - 1)) & 1) * T(0.02), D))
            for i in 0:(2^D - 1)]
    geometry = SPHGeometry{D, T}[]
    for (group, type) in enumerate(types)
        positions = type == Floating ? body :
                    type == Fixed ? [point(0.12), point(0)] :
                    type == Moving ? [point(0.10)] : [point(0.02), point(0.04)]
        motion = type == Moving ? MotionDetails{D, T}(Velocity = T(0.1), StartTime = -one(T),
            Duration = one(T), Direction = SVector{D, T}(ntuple(d -> d == 1 ? one(T) : zero(T), D)),
            MoveParticles = move_particles) : nothing
        floating = type == Floating ? FloatingDetails{T}(RelativeWeight = T(1.2)) : nothing
        push!(geometry, SPHGeometry{D, T}(Particles = particle_struct_array(positions, T(1020);
            Velocity = fill(velocity, length(positions))), GroupMarker = group, Type = type,
            Motion = motion, Floating = floating))
    end
    metadata = SimulationMetaData{D, T, PlanarShifting, StoreKernelOutput}(
        SimulationName = "StationaryPredictors", SaveLocation = tempdir(),
        GPUDoublePosition = double_position)
    host = AllocateDataStructures(geometry, metadata)
    constants = SimulationConstants{T}(dx = T(0.02), c₀ = T(20), g = zero(T), m₀ = T(1000 * 0.02^D))
    kernel = SPHKernelInstance{D, T}(WendlandC2(); dx = constants.dx)
    return (; host, metadata, geometry, constants, kernel)
end

function context(f, D, T; compact, forces, single, lanes, cache = false)
    f.metadata.GPUCompactBuffers = compact
    f.metadata.GPUCacheInteractionFields = cache
    gpu = upload_particles(f.host, f.metadata)
    cl = CellListWorkspace{D, position_float_type(f.metadata)}(length(f.host))
    sup = GPUSupportArrays{D, T}(gpu, f.metadata)
    red = ReductionWorkspace{SVector{3, T}}(length(f.host))
    motion = MotionArrays(f.geometry, f.host)
    floating = FLOATING.FloatingArrays(f.geometry, f.host, f.constants;
        position_type = position_float_type(f.metadata))
    DRIVER.rebuild_cell_list!(gpu, cl, f.kernel.H⁻¹; support = sup, floating, kernel = f.kernel,
        constants = f.constants, preserve_pressure = true)
    state = StepState{T}()
    STEP.set_output_time!(state, one(T))
    DRIVER.launch_step_reduction!(red, gpu.Position, gpu.Velocity, gpu.Acceleration, gpu.Position, f.kernel)
    ctx = (; gpu, cl, sup, red, motion, floating, state, SimKernel = f.kernel, SimConstants = f.constants,
        SimDensityDiffusion = LinearDensityDiffusion(), SimViscosity = LaminarSPS(),
        FlagKernel = Val(true), FlagShift = Val(PlanarShifting), UseMDBC = false, SingleNeighbor = single,
        threads = 128, lanes = Val(lanes), bforces = Val(forces), HourGlass = f.metadata.HourGlass,
        boundary_mode = NoMDBC(), radial = Val(forces), scalar_sps = Val(forces))
    if single
        DRIVER.enqueue_state_derivative!(ctx, HostStep(T(1e-4), zero(T)), false, "mdbc", "initial")
    end
    return ctx
end

function snapshot(ctx)
    gpu = ctx.gpu
    order = sortperm(Array(gpu.ID))
    fields = (:Position, :Velocity, :Density, :Acceleration, :Kernel, :KernelGradient,
              :ID, :Type, :GroupMarker)
    state = NamedTuple{fields}(Tuple(Array(getproperty(gpu, field))[order] for field in fields))
    return (; state, density_rate = Array(ctx.sup.dρdtI)[order],
        density_half = Array(DRIVER.predictor_density(ctx.sup, gpu))[order],
        reduction = Array(ctx.red.partial), time = Array(ctx.state.f), flags = Array(ctx.state.i),
        body = FLOATING.floating_state(ctx.floating))
end

@testset "stationary boundary predictors" begin
    @testset "graph kernel preparation preserves live state, scratch and rigid bodies" begin
        for D in (2, 3), T in (Float32, Float64), single in (false, true)
            f = fixture(D, T; double_position = true)
            ctx = context(f, D, T; compact = true, forces = true, single, lanes = 4, cache = true)
            seed = SVector{D,T}(ntuple(d -> T(d / 10), D))
            fill!(ctx.floating.force, T(3))
            fill!(ctx.floating.acceleration, seed)
            fill!(ctx.floating.angular_acceleration, D == 2 ? T(2) : seed)
            STEP.set_slot!(ctx.state.f, ctx.state.fh, STEP.F_DT, T(0.001))
            STEP.set_slot!(ctx.state.f, ctx.state.fh, STEP.F_TIME, T(0.2))
            STEP.set_slot!(ctx.state.i, ctx.state.ih, STEP.I_ITER, Int32(17))
            saved() = (; simulation = snapshot(ctx), inverse = Array(ctx.sup.InvDensity),
                pressure = Array(ctx.sup.Pressure), force = Array(ctx.floating.force),
                acceleration = Array(ctx.floating.acceleration), angular = Array(ctx.floating.angular_acceleration))
            before = saved()
            for _ in 1:2
                DRIVER.prepare_step_graph!(ctx)
                @test isequal(saved(), before)
                @test ctx.state.graph_kernels_prepared
                @test ctx.state.graph_batches == ctx.state.direct_batches == ctx.state.graph_capture_failures == 0
                @test ctx.state.readbacks == 0
            end
            STEP.invalidate_graphs!(ctx.state)
            @test !ctx.state.graph_kernels_prepared
            DRIVER.prepare_step_graph!(ctx)
            @test isequal(saved(), before)
        end
    end

    @testset "cached reciprocals follow prediction, sorting and graph replay" begin
        for D in (2, 3), T in (Float32, Float64), double_position in (false, true),
            compact in (false, true), single in (false, true)
            f = fixture(D, T; double_position)
            reference = context(f, D, T; compact, single, forces = true, lanes = 4)
            cached = context(f, D, T; compact, single, forces = true, lanes = 4, cache = true)
            @test reference.sup.InvDensity === nothing && reference.sup.Pressure === nothing
            @test length(cached.sup.InvDensity) == length(f.host)
            @test length(cached.sup.Pressure) == length(f.host)
            bytes = GPUMemoryBenchmark.device_buffer_bytes
            @test bytes(cached.sup) - bytes(reference.sup) == 2 * length(f.host) * sizeof(T)
            @test length(GPUSupportArrays{D, T}(length(f.host), f.metadata).InvDensity) == length(f.host)
            @test length(GPUSupportArrays{D, T}(length(f.host), f.metadata).Pressure) == length(f.host)
            for pass in 1:2
                for _ in 1:3
                    DRIVER.launch_step_graph!(reference)
                    DRIVER.launch_step_graph!(cached)
                end
                a, b = snapshot(cached), snapshot(reference)
                for field in keys(a.state)
                    if field in (:ID, :Type, :GroupMarker)
                        @test a.state[field] == b.state[field]
                    else
                        @test a.state[field] ≈ b.state[field] rtol = 50eps(T) atol = 50eps(T)
                    end
                end
                @test a.density_rate ≈ b.density_rate rtol = 50eps(T) atol = 50eps(T)
                for field in keys(a.body)
                    @test a.body[field] ≈ b.body[field] rtol = 50eps(T) atol = 50eps(T)
                end
                @test a.flags == b.flags
                # The final integration changes full density; the cache still belongs
                # to the predictor evaluated by the corrector.
                cached_half = Array(DRIVER.predictor_density(cached.sup, cached.gpu))
                @test Array(cached.sup.InvDensity) ≈ inv.(cached_half) rtol = 2eps(T)
                @test Array(cached.sup.Pressure) ≈ EquationOfStateGamma7.(cached_half, f.constants.c₀, f.constants.ρ₀) rtol = 10eps(T) atol = 10eps(T)
                for ctx in (reference, cached)
                    DRIVER.rebuild_cell_list!(ctx.gpu, ctx.cl, f.kernel.H⁻¹;
                        support = ctx.sup, floating = ctx.floating, constants = f.constants, kernel = f.kernel,
                        discard_acceleration = true)
                    if single
                        DRIVER.enqueue_state_derivative!(ctx, ctx.state, false, "mdbc", "rebuild")
                    end
                end
            end
            @test !isempty(cached.state.graphs)
        end
    end

    @testset "exact predictor savings by sharing reorder scratch" begin
        for D in (2, 3), T in (Float32, Float64), double_position in (false, true),
            types in ((Fixed,), (Fluid,), (Moving,), (Fixed, Fluid, Moving, Floating), ())
            f = fixture(D, T; double_position, types)
            n = length(f.host)
            cells = CellListWorkspace{D, position_float_type(f.metadata)}(n)
            gpu = upload_particles(f.host, f.metadata)
            compact = GPUSupportArrays{D, T}(gpu, f.metadata)
            full = GPUSupportArrays{D, T}(n, f.metadata)
            fixed = count(==(Fixed), f.host.Type)
            @test isempty(compact.Positionₙ⁺)
            @test isempty(compact.Velocityₙ⁺)
            canonical_vr = DRIVER.has_canonical_vel_rho(gpu)
            @test length(compact.ρₙ⁺) == (canonical_vr ? 0 : n)
            @test length(compact.dρdtI) == n
            @test compact.ReusePredictors
            half_position, half_velocity = DRIVER.predictor_arrays(compact, gpu)
            @test half_position === gpu.scratch.Position
            @test half_velocity === gpu.scratch.Velocity
            @test DRIVER.predictor_density(compact, gpu) === (canonical_vr ? gpu.scratch.Density : compact.ρₙ⁺)
            bytes = GPUMemoryBenchmark.device_buffer_bytes
            canonical_ar = DRIVER.has_canonical_acc_rate(gpu)
            packed_pc = gpu.CellID isa SPHExampleGPU.GPUCellGrid.CuPosCellIDView
            saving = n * (sizeof(eltype(full.Positionₙ⁺)) + sizeof(eltype(full.Velocityₙ⁺)) +
                (canonical_vr ? sizeof(eltype(full.ρₙ⁺)) : 0) +
                (canonical_ar ? sizeof(T) : 0) +
                (packed_pc ? sizeof(eltype(full.PosCells)) : 0))
            @test bytes((gpu, full, cells)) - bytes((gpu, compact, cells)) == saving
            if D == 3 && T == Float32 && double_position
                @test saving == (40 + 4 + 16) * n
                @test saving >= 40 * fixed
            end
            f.metadata.GPUCompactBuffers = false
            legacy = GPUSupportArrays{D, T}(gpu, f.metadata)
            @test !legacy.ReusePredictors
            @test length(legacy.Positionₙ⁺) == n
            @test length(legacy.Velocityₙ⁺) == n
        end
        f = fixture(2, Float32; types = (Fixed, Fluid))
        gpu = upload_particles(f.host, f.metadata)
        f.metadata.GPUDoublePosition = true
        @test_throws ArgumentError GPUSupportArrays{2, Float32}(gpu, f.metadata)
    end

    @testset "shared predictors follow repeated cell reorders" begin
        points = [SVector{3, Float64}(0.02i, 0.02j, 0.02k) for i in 0:15 for j in 0:15 for k in 0:15]
        moving = [i % 3 == 0 for i in eachindex(points)]
        geometry = [SPHGeometry{3, Float32}(points[moving]; Density = 1000, GroupMarker = 1, Type = Fluid),
                    SPHGeometry{3, Float32}(points[.!moving]; Density = 1000, GroupMarker = 2, Type = Fixed)]
        metadata = SimulationMetaData{3, Float32}(SimulationName = "PredictorMap", SaveLocation = tempdir(),
            GPUDoublePosition = true)
        particles = AllocateDataStructures(geometry, metadata)
        gpu = upload_particles(particles, metadata)
        cells = CellListWorkspace{3, Float64}(length(particles))
        support = GPUSupportArrays{3, Float32}(gpu, metadata)
        for _ in 1:3
            DRIVER.rebuild_cell_list!(gpu, cells, 10f0; support, constants = SimulationConstants{Float32}(dx = 0.02),
                kernel = (; H = 0.1f0))
            types = Array(gpu.Type)
            position_half, velocity_half = DRIVER.predictor_arrays(support, gpu)
            @test position_half === gpu.scratch.Position
            @test velocity_half === gpu.scratch.Velocity
            @test Array(position_half)[types .== Fixed] == Array(gpu.Position)[types .== Fixed]
            @test Array(velocity_half)[types .== Fixed] == Array(gpu.Velocity)[types .== Fixed]
            @test Array(gpu.Position) == particles.Position[Array(gpu.ID)]
        end
    end

    @testset "half step skips fixed predictor writes but advances DBC density" begin
        f = fixture(3, Float32; double_position = true, types = (Fixed, Fluid))
        ctx = context(f, 3, Float32; compact = true, forces = true, single = false, lanes = 1)
        (; gpu, sup, cl, motion) = ctx
        position_half, velocity_half = DRIVER.predictor_arrays(sup, gpu)
        density_half = DRIVER.predictor_density(sup, gpu)
        position_before = Array(gpu.Position)
        velocity_before = Array(gpu.Velocity)
        fixed = findall(==(Fixed), Array(gpu.Type))
        fluid = findall(==(Fluid), Array(gpu.Type))
        sentinel_position = SVector{3, Float64}(-99, -99, -99)
        sentinel_velocity = SVector{3, Float32}(-88, -88, -88)
        fill!(position_half, sentinel_position)
        fill!(velocity_half, sentinel_velocity)
        fill!(sup.dρdtI, 100f0)
        DRIVER.launch_half_step!(position_half, velocity_half, density_half,
            gpu.Position, gpu.Velocity, gpu.Acceleration, gpu.Density, sup.dρdtI,
            gpu.Type, gpu.GroupMarker, motion, HostStep(1f-4, 0f0), f.constants;
            pos_cells = sup.PosCellsₙ⁺, CellID = gpu.CellID, grid = cl.grid_dev, SimKernel = f.kernel,
            boundary_mode = NoMDBC(), reuse_predictors = true)
        @test all(==(sentinel_position), Array(position_half)[fixed])
        @test all(==(sentinel_velocity), Array(velocity_half)[fixed])
        @test all(!=(sentinel_position), Array(position_half)[fluid])
        @test all(!=(sentinel_velocity), Array(velocity_half)[fluid])
        @test all(Array(density_half)[fixed] .> Array(gpu.Density)[fixed])
        @test Array(gpu.Position) == position_before
        @test Array(gpu.Velocity) == velocity_before
    end

    @testset "DBC density, forces, motion, floating, sorting and graphs" begin
        for D in (2, 3), T in (Float32, Float64), double_position in (false, true),
            forces in (false, true), single in (false, true)
            f = fixture(D, T; double_position, move_particles = !single)
            full = context(f, D, T; compact = false, forces, single, lanes = single ? 4 : 1)
            compact = context(f, D, T; compact = true, forces, single, lanes = single ? 4 : 1)
            original_position = copy(f.host.Position)
            original_velocity = copy(f.host.Velocity)
            for pass in 1:2
                for _ in 1:3
                    if single
                        DRIVER.launch_step_graph!(full)
                        DRIVER.launch_step_graph!(compact)
                    else
                        DRIVER.enqueue_step!(full, false)
                        DRIVER.enqueue_step!(compact, false)
                    end
                end
                result = snapshot(compact)
                reference = snapshot(full)
                for field in (:state, :density_rate, :density_half, :time, :flags, :body)
                    @test result[field] == reference[field]
                end
                @test result.reduction == reference.reduction
                fixed = findall(==(Fixed), result.state.Type)
                @test result.state.Position[fixed] == original_position[fixed]
                @test result.state.Velocity[fixed] == original_velocity[fixed]
                @test any(!=(T(1020)), result.state.Density[fixed])
                @test any(!iszero, result.density_rate[fixed])
                @test any(!iszero, result.state.Acceleration[fixed]) == forces
                for ctx in (full, compact)
                    DRIVER.rebuild_cell_list!(ctx.gpu, ctx.cl, f.kernel.H⁻¹;
                        support = ctx.sup, floating = ctx.floating, constants = f.constants, kernel = f.kernel,
                        discard_acceleration = true)
                    if single
                        DRIVER.enqueue_state_derivative!(ctx, ctx.state, false, "mdbc", "rebuild")
                    end
                end
                types = Array(compact.gpu.Type)
                position_half, velocity_half = DRIVER.predictor_arrays(compact.sup, compact.gpu)
                @test Array(position_half)[types .== Fixed] == Array(compact.gpu.Position)[types .== Fixed]
                @test Array(velocity_half)[types .== Fixed] == Array(compact.gpu.Velocity)[types .== Fixed]
                @test sort(Array(compact.gpu.ID)) == f.host.ID
            end
            if single
                @test !isempty(compact.state.graphs)
            end
        end

        @testset "entirely stationary input needs no predictor slots" begin
            for D in (2, 3), T in (Float32, Float64), double_position in (false, true)
                f = fixture(D, T; double_position, types = (Fixed,))
                full = context(f, D, T; compact = false, forces = true, single = false, lanes = 1)
                compact = context(f, D, T; compact = true, forces = true, single = false, lanes = 1)
                DRIVER.enqueue_step!(full, false)
                DRIVER.enqueue_step!(compact, false)
                @test snapshot(compact) == snapshot(full)
                @test isempty(compact.sup.Positionₙ⁺)
                @test isempty(compact.sup.Velocityₙ⁺)
            end
        end
    end
end

end
