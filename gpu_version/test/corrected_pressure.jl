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

    # Multi-wall normal tensor M_w decouples orthogonal walls at a corner:
    # a pure floor error (0, Δz) must not leak into x, and a corner suppresses
    # both wall-normal shifting directions instead of projecting along 45°.
    for T in (Float32, Float64)
        mode = Val(Corrected)
        contact = (; free_slip_contact = Val(true))
        B_id = SVector{3, T}(one(T), zero(T), one(T))
        wall_M_corner = SVector{3, T}(T(0.2), zero(T), T(0.3))
        gp = SVector{2, T}(zero(T), T(1))
        pdiff = SVector{2, T}(T(5), T(10))
        acc_c = GK._FreeSurfaceShiftAcc(gp, gp, SVector{2, T}(-one(T), -one(T)), B_id, pdiff, wall_M_corner)
        p = T(100)
        res = GK._finish_pressure(zero(SVector{2, T}), acc_c, true, p, one(T), mode, Val(false), contact, one(T))
        # x-component has symmetric_x = pdiff[1] = 5, corrected_x = 5 -> exact 5 (no leak from z!).
        @test res[1] ≈ -T(5)
        # z-component blends between corrected_z = 10 and symmetric_z = 210 with ε / (0.3 + ε).
        ε = T(0.03)
        expected_z = -(T(210) + (ε / (T(0.3) + ε)) * (T(10) - T(210)))
        @test res[2] ≈ expected_z
        # Smooth ramp at λ = 0.85 gives β = 0.5 in the interior (wall_M = 0).
        B_mid = SVector{3, T}(T(0.85), zero(T), one(T))
        acc_mid = GK._FreeSurfaceShiftAcc(gp, gp, zero(SVector{2, T}), B_mid, pdiff, SVector{3, T}(zero(T), zero(T), zero(T)))
        res_mid = GK._finish_pressure(zero(SVector{2, T}), acc_mid, true, p, one(T), mode, Val(false), contact, one(T))
        @test res_mid[2] ≈ -(T(210) + T(0.5) * (T(10) - T(210)))
        # Multi-wall shifting projection suppresses both normal components at a corner.
        g_shift = GK.project_free_surface_gradient(SVector{2, T}(one(T), -one(T)), gp, SVector{2, T}(-one(T), -one(T)), B_id, wall_M_corner)
        @test abs(g_shift[1]) < T(0.05) && abs(g_shift[2]) < T(0.05)
        # Non-ALE mode (`ale = false`) zeroes free-surface shifting (λ_min < 0.90)
        # and uses Ricci's interior Fickian displacement capped at min(0.1 dx, 0.01 / |∇C|).
        @test SM.shifting_ale(Val(ConsistentShifting))
        @test !SM.shifting_ale(Val(typeof(ConsistentShifting(corrected_pressure = true, ale = false))))
        @test SM.shifting_ale(Val(typeof(ConsistentShifting(corrected_pressure = true, ale = :ricci))))
        @test SM.shifting_ricci(Val(typeof(ConsistentShifting(corrected_pressure = true, ale = :ricci))))
        @test !SM.shifting_ricci(Val(ConsistentShifting))
        @test SM.corrected_pressure_enabled(Val(typeof(ConsistentShifting(corrected_pressure = true, ale = false))))
        @test iszero(GK.project_free_surface_gradient(SVector{2, T}(one(T), one(T)), gp, zero(SVector{2, T}), B_mid, nothing, false))
        dv_ricci = GK.consistent_shifting_velocity(SVector{2, T}(T(0.1), zero(T)), zero(SVector{2, T}), zero(T), T(400), T(0.001), T(1.0), T(0.5), 0.5, 2.0, false)
        @test dv_ricci ≈ SVector{2, T}(T(-1.0), zero(T))
        # In the 2h free-surface zone (`in_fs_zone = true`), non-ALE mode falls back
        # to symmetric pressure and zeroes shifting even when λ_min >= 0.90.
        mode_noale = Val(typeof(ConsistentShifting(corrected_pressure = true, ale = false)))
        res_fs = GK._finish_pressure(zero(SVector{2, T}), acc_c, true, p, one(T), mode_noale, Val(false), contact, one(T), true)
        @test res_fs ≈ -(pdiff + (2 * p) * gp)
        @test iszero(GK._finalize_shift_grad(acc_c, mode_noale, true))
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

if CUDA.functional()
    @testset "Non-ALE shifting is corrector-only" begin
        T = Float64
        V = SVector{2, T}
        mode = typeof(ConsistentShifting(0.5; strength = 0.75, repulsion = 0.0, free_surface = true, corrected_pressure = true, ale = false))
        c = SimulationConstants{T}(2; dx = T(0.5), ρ₀ = T(1000), c₀ = T(400), g = zero(T))
        k = SPHKernelInstance{2, T}(WendlandC2(); h = T(1.0))
        dt = T(1e-3)
        pos0 = CuArray([V(1.0, 2.0)])
        vel0 = CuArray([V(0.4, -0.2)])
        acc0 = CuArray([V(0.0, 0.0)])
        rho0 = CuArray([T(1000)])
        drdt = CuArray([T(0)])
        types = CuArray([Fluid])
        groups = CuArray([Int32(1)])
        pos_h = CuArray([V(0.0, 0.0)])
        vel_h = CuArray([V(0.0, 0.0)])
        rho_h = CuArray([T(0)])
        # Stale predictor shift velocity must NOT move the predictor when ale = false.
        sv_stale = CuArray([V(50.0, -50.0)])
        sv_out = CuArray([V(99.0, 99.0)])
        grad_c = CuArray([V(0.2, -0.1)])
        div_r = CuArray([T(2.0)])
        step = HostStep(dt, T(0))
        GK.launch_half_step!(pos_h, vel_h, rho_h, pos0, vel0, acc0, rho0, drdt, types, groups,
            nothing, step, c; SimKernel = k, boundary_mode = NoMDBC(),
            shift_velocity = sv_stale, ∇Cᵢ = grad_c, flag_shift = Val(mode), shift_velocity_out = sv_out)
        @test Array(pos_h)[1] ≈ V(1.0, 2.0) + V(0.4, -0.2) * (dt / 2)
        # Corrector applies the fresh corrector ∇Cᵢ displacement directly.
        red = SPHExampleGPU.GPUReductions.ReductionWorkspace{SVector{3, T}}(1)
        GK.launch_final_step!(pos0, vel0, acc0, rho0, drdt, rho_h, pos_h, vel_h, types,
            grad_c, div_r, step, k, c, red, Val(mode); boundary_mode = NoMDBC(),
            shift_velocity = sv_stale, shift_velocity_in = sv_out)
        expected_dv = GK.consistent_shifting_velocity(V(0.2, -0.1), V(0.4, -0.2), T(0), c.c₀, dt, k.h, c.dx, 0.5, 0.75, false)
        @test Array(pos0)[1] ≈ V(1.0, 2.0) + (V(0.4, -0.2) + expected_dv) * dt
    end
end

end
