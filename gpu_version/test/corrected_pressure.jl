module CorrectedPressureTests

using Test, CUDA, LinearAlgebra, StaticArrays, SPHExampleGPU

const GK = SPHExampleGPU.GPUKernels
const SM = SPHExampleGPU.SimulationMetaDataConfiguration
const Corrected = typeof(ConsistentShifting(corrected_pressure = true))

@testset "Corrected pressure policy" begin
    @test !SM.corrected_pressure_enabled(Val(ConsistentShifting))
    @test !SM.corrected_pressure_enabled(Val(typeof(ConsistentShifting())))
    @test SM.corrected_pressure_enabled(Val(Corrected))
    @test_throws ArgumentError ConsistentShifting(free_surface = false, corrected_pressure = true)
    @test typeof(ConsistentShifting{0.5,2.0,0.2,true}()) == typeof(ConsistentShifting())
    for T in (Float32, Float64), D in (2, 3)
        mode = Val(Corrected)
        z = zero(SVector{D,T})
        base = SVector{D,T}(ntuple(d -> T(d), D))
        for scale in T[0.0, 0.7, 1.0], p in T[12000, -2000]
            a = GK._init_shift_acc(Val(D), T, mode)
            symmetric = z
            for d in 1:D
                x = SVector{D,T}(ntuple(i -> T(i == d), D))
                g = -scale * x
                pj = p - dot(x, base)
                a, term = GK._pressure_pair(a, mode, true, p, pj, one(T), g)
                @test iszero(term)
                a = GK._accum_shift_grad(a, x, g, one(T), one(T))
                symmetric -= (p + pj) * g
            end
            # Keep unrelated acceleration intact, including when TIC is requested.
            result = GK._finish_pressure(base, a, true, p, one(T), mode, Val(true))
            @test result ≈ (scale == 1 ? z : base + symmetric)
            # Wall neighbors can produce a full-rank matrix on a one-sided fluid stencil.
            wall = GK._FreeSurfaceShiftAcc(a.grad, a.grad_plain, base, a.B, a.pressure_diff)
            @test GK._finish_pressure(base, wall, true, p, one(T), mode, Val(false)) ≈ base + symmetric
            contact = (; free_slip_contact = Val(true))
            wall_result = GK._finish_pressure(base, wall, true, p, one(T), mode, Val(false), contact, one(T))
            if scale == 1
                # The correction at a contacted wall adds only a normal reaction.
                @test wall_result ≈ base * (dot(base, base + symmetric) / (dot(base, base) + T(0.01)))
            else
                @test wall_result ≈ base + symmetric
            end
        end
    end
end

@testset "Free-slip normal contact" begin
    data = (; free_slip_contact = Val(true))
    for T in (Float32, Float64), D in (2, 3)
        normal = SVector{D,T}(ntuple(d -> T(d == D), D))
        tangent = SVector{D,T}(ntuple(d -> T(d == 1), D))
        contact(offset, separation, velocity) = GK.normal_contact_rate(data, offset, separation, velocity, one(T), T(20))
        @test iszero(contact(normal, normal, tangent))
        @test iszero(contact(normal, T(1.8) * normal, -normal))
        @test iszero(contact(2 * normal, normal, -normal))
        overlap = T(0.9) * normal
        spring = contact(normal, overlap, tangent)
        @test spring ≈ T(2.5) * normal
        @test contact(normal, overlap, tangent + normal) == spring
        @test dot(contact(normal, overlap, tangent - normal), normal) > dot(spring, normal)
    end
end

function check_gather(D, T, partitioned)
    dx = 0.05
    c = SimulationConstants{T}(D; dx = T(dx), ρ₀ = T(1000), c₀ = T(20), g = zero(T))
    k = SPHKernelInstance{D,T}(WendlandC2(); h = T(1.5 * dx))
    # Displace the centre to break lattice symmetry and expose constant-pressure errors.
    points = [SVector{D,Float64}(Tuple(i)) * dx for i in CartesianIndices(ntuple(_ -> -3:3, D))] |> vec
    points[findfirst(iszero, points)] = SVector{D,Float64}(ntuple(i -> i * dx * 0.03, D))
    density = T[1005 + 15 * p[1] for p in points]
    geom = [SPHGeometry{D,T}(points; Density = density, GroupMarker = 1, Type = Fluid)]
    meta = SimulationMetaData{D,T,Corrected,NoKernelOutput,NoMDBC,NoLog}(
        SimulationName = "Gradient", SaveLocation = tempdir(), GPUPartitionedCellList = partitioned,
        GPUDoublePosition = true, GPUInteractionFastMath = false)
    gpu = upload_particles(AllocateDataStructures(geom, meta), meta)
    cl = CellListWorkspace{D,Float64}(length(gpu); reach = 1, x_reach = 1, partitioned = partitioned)
    sup = GPUSupportArrays{D,T}(gpu, meta; kernel = k, partitioned_images = false)
    SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cl, k.H⁻¹; support = sup, constants = c, kernel = k)
    function gather(mode)
        launch_interactions!(
            sup.dρdtI, gpu.Acceleration, gpu.Kernel, gpu.KernelGradient, sup.∇Cᵢ, sup.∇◌rᵢ,
            gpu.Position, gpu.Density, gpu.Velocity, gpu.Type, cl.CellStart, gpu.CellID,
            SPHExampleGPU.GPUCellGrid.kernel_grid(cl), HostStep(T(0.001), zero(T)),
            ZeroDensityDiffusion(), ZeroViscosity(), k, c, Val(false), mode;
            lanes = Val(partitioned ? 2 : 1), boundary_forces = Val(false), fastmath = false,
            pos_cells = sup.PosCells,
            wall_cell_start = partitioned ? SPHExampleGPU.GPUCellGrid.wall_cell_start(cl) : nothing,
            wall_row_mask = partitioned ? SPHExampleGPU.GPUCellGrid.wall_row_mask(cl) : nothing,
            n_fluid_dev = partitioned ? cl.n_fluid_dev : nothing,
            n_fluid = partitioned ? cl.n_fluid : nothing)
        return Array(gpu.Acceleration)
    end
    baseline = gather(Val(ConsistentShifting))
    actual = gather(Val(Corrected))
    pos, rho = Array(gpu.Position), Array(gpu.Density)
    pressures = [EquationOfStateGamma7(r, c.c₀, c.ρ₀) for r in rho]
    tol = T == Float32 ? 3e-4 : 1e-10
    i = argmin(norm.(pos))
    B = zeros(T, D, D)
    rhs = zeros(T, D)
    for j in eachindex(pos)
        x = SVector{D,T}(pos[i] - pos[j])
        0 < norm(x) <= k.H || continue
        grad = (c.m₀ / rho[j]) * ∇Wᵢⱼ(k, norm(x) * k.h⁻¹, x)
        B .-= grad * x'
        rhs .-= (pressures[j] - pressures[i]) * grad / rho[i]
    end
    @test eigmin(Symmetric(B)) > 0.9
    @test actual[i] ≈ B \ rhs rtol = tol atol = tol
    @test norm(actual[i] - baseline[i]) > 0.01
    corner = argmax(norm.(pos))
    @test actual[corner] ≈ baseline[corner] rtol = tol atol = tol
    # In a closed set of fluid pairs only the original operator guarantees cancellation.
    imbalance(a) = norm(sum(a)) / sum(norm, a)
    @test imbalance(baseline) < tol
    @test imbalance(actual) < 0.003  # bound for this particular asymmetric lattice
    @info "Relative net pressure force" D T partitioned symmetric=imbalance(baseline) corrected=imbalance(actual)
    fill!(gpu.Density, T(1005))
    @test iszero(gather(Val(Corrected))[i])
end

if CUDA.functional()
    @testset "Corrected pressure GPU gathers" begin
        for D in (2,3), T in (Float32, Float64), partitioned in (false,true)
            check_gather(D, T, partitioned)
        end
    end

    @testset "Free-slip contact in the GPU wall gather" begin
        dx = 0.1f0
        c = SimulationConstants{Float32}(2; dx, c₀ = 20, g = 0)
        k = SPHKernelInstance{2,Float32}(WendlandC2(); h = 1.3f0 * dx)
        offset = SVector(0f0, dx)
        wall = SVector(0f0, -dx / 2)
        fluid = SVector(0f0, 0.4f0 * dx)
        velocity = SVector(0.7f0, -0.5f0)
        geom = [
            SPHGeometry{2,Float32}(Particles = particle_struct_array([wall], c.ρ₀;
                GhostPoints = [wall + offset], GhostNormals = [offset]), GroupMarker = 1, Type = Fixed),
            SPHGeometry{2,Float32}(Particles = particle_struct_array([fluid], c.ρ₀; Velocity = [velocity]),
                GroupMarker = 2, Type = Fluid),
        ]
        meta = SimulationMetaData{2,Float32,Corrected,NoKernelOutput,FreeSlipMDBCNoPenetration,NoLog}(
            SimulationName = "FreeSlipContact", SaveLocation = tempdir(), GPUPartitionedCellList = true)
        gpu = upload_particles(AllocateDataStructures(geom, meta), meta)
        cl = CellListWorkspace{2,Float32}(length(gpu); reach = 1, x_reach = 1, partitioned = true)
        sup = GPUSupportArrays{2,Float32}(gpu, meta; kernel = k, partitioned_images = false)
        SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cl, k.H⁻¹; support = sup, constants = c, kernel = k)
        fill!(sup.boundary_data.contact_offsets, offset)
        launch_interactions!(
            sup.dρdtI, gpu.Acceleration, gpu.Kernel, gpu.KernelGradient, sup.∇Cᵢ, sup.∇◌rᵢ,
            gpu.Position, gpu.Density, gpu.Velocity, gpu.Type, cl.CellStart, gpu.CellID,
            SPHExampleGPU.GPUCellGrid.kernel_grid(cl), HostStep(0.001f0, 0f0),
            ZeroDensityDiffusion(), ZeroViscosity(), k, c, Val(false), Val(Corrected);
            lanes = Val(1), boundary_forces = Val(false), fastmath = false, pos_cells = sup.PosCells,
            boundary_data = sup.boundary_data, boundary_mode = FreeSlipMDBCNoPenetration(),
            wall_cell_start = SPHExampleGPU.GPUCellGrid.wall_cell_start(cl),
            wall_row_mask = SPHExampleGPU.GPUCellGrid.wall_row_mask(cl),
            n_fluid_dev = cl.n_fluid_dev, n_fluid = cl.n_fluid)
        fluid_index = only(findall(==(Fluid), Array(gpu.Type)))
        separation = fluid - wall
        weight = (c.m₀ / c.ρ₀) * Wᵢⱼ(k, norm(separation) * k.h⁻¹)
        expected = weight * GK.normal_contact_rate(sup.boundary_data, offset, separation, velocity, dx, c.c₀)
        @test expected[2] > 0
        @test Array(gpu.Acceleration)[fluid_index] ≈ expected rtol = 1f-5
    end
end

end
