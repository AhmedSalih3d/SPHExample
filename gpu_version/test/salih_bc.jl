using Test
using CUDA
using StaticArrays
using LinearAlgebra
using SPHExampleGPU

@testset "SalihBC tangential pressure projection at a flat wall" begin
    for D in (2, 3), partitioned in (false, true)
        dx = 0.05
        rho0 = 1000.0
        consts = SimulationConstants{Float64}(D; dx, ρ₀ = rho0, c₀ = 40.0, g = 0.0)
        kern = SPHKernelInstance{D, Float64}(WendlandC2(); h = 1.5 * dx)
        wall_pts = SVector{D, Float64}[]
        fluid_pts = SVector{D, Float64}[]
        ranges = ntuple(d -> d == D ? (-3:8) : (0:15), D)
        for index in Iterators.product(ranges...)
            x = SVector{D, Float64}(index) * dx .+ dx / 2
            push!(index[D] < 0 ? wall_pts : fluid_pts, x)
        end
        geom = [
            SPHGeometry{D, Float64}(wall_pts; Density = rho0, GroupMarker = 1, Type = Fixed),
            SPHGeometry{D, Float64}(fluid_pts; Density = rho0, GroupMarker = 2, Type = Fluid),
        ]
        meta = SimulationMetaData{D, Float64, NoShifting, NoKernelOutput, SalihBC, NoLog}(
            SimulationName = "SalihBC_Neumann", SaveLocation = mktempdir(),
            VisualizeInParaview = false, OpenLogFile = false, GPUCacheInteractionFields = true)
        particles = AllocateDataStructures(geom, meta)
        cell_list = SPHExampleGPU.SPHCellList
        cp = SPHExampleGPU.GPUConservativePressure
        gpu = cell_list.upload_particles(particles, meta)
        cl = cell_list.CellListWorkspace{D, Float64}(length(particles); partitioned)
        sup = cell_list.GPUSupportArrays{D, Float64}(gpu, meta; kernel = kern)
        cell_list.rebuild_cell_list!(gpu, cl, kern.H⁻¹; boundary_mode = SalihBC(), support = sup, kernel = kern)
        grid = cell_list.kernel_grid(cl)
        step = SPHExampleGPU.GPUStepState.StepState{Float64}()
        SPHExampleGPU.GPUKernels.launch_salih_bc!(
            gpu.Density, gpu.Position, gpu.Velocity, gpu.GhostIndex, gpu.Type, cl.CellStart,
            grid, step, kern, consts, sup.boundary_data; fluid_only = Val(partitioned))
        CUDA.synchronize()

        positions = Array(gpu.Position)
        types = Array(gpu.Type)
        gradient = 2000.0
        dt = 0.001
        omega = 0.5
        dp = CuArray([types[i] == Fluid ? gradient * positions[i][1] : 0.0 for i in eachindex(types)])
        active = CuArray(UInt8.(types .== Fluid))
        n = Int32(partitioned ? length(fluid_pts) : length(particles))
        drho = CUDA.zeros(Float64, n)
        scalars = CUDA.zeros(Float64, 8)
        velocity = CUDA.zeros(SVector{D, Float64}, length(particles))
        interior = findall(i -> types[i] == Fluid && positions[i][D] < dx &&
            all(2 * kern.H < positions[i][d] < 16 * dx - 2 * kern.H for d in 1:(D - 1)), eachindex(types))
        @test !isempty(interior)
        expected = SVector{D, Float64}(ntuple(d -> d == 1 ? -omega * dt * gradient / rho0 : 0.0, D))
        for boundary_data in (nothing, sup.boundary_data)
            fill!(velocity, zero(eltype(velocity)))
            CUDA.@cuda threads=128 blocks=cld(n, 128) cp._cp_ppe_apply_kernel!(
                velocity, drho, dp, active, scalars, gpu.Position, gpu.Density, nothing, gpu.Type,
                cl.CellStart, cl.WallCellStart, gpu.CellID, boundary_data, grid, nothing, kern,
                consts.m₀, consts.c₀, consts.ρ₀, omega, 0.0, 1.0, dt, n, nothing, nothing,
                Val(partitioned), Val(false), Val(false), Val(false), Val(boundary_data !== nothing))
            measured = Array(velocity)
            error = maximum(norm(measured[i] - expected) for i in interior)
            if boundary_data === nothing
                @test error > 0.1 * norm(expected)
            else
                @test error < 1e-10
            end
        end

        # Zero-lag Stokes bulk pressure p_bulk = -(α_bulk ρ c₀ h) tr(B_i⁻¹ ∇v_i) at a flat
        # SalihBC wall: zero on quiescent / divergence-free Couette shear, and exact to machine
        # precision on a constant-divergence linear tangential velocity field right up to the wall.
        cfg = ConservativePressure(; iterations = 1, apply_to_density = false,
            bulk_viscosity = 0.15, conservative_viscosity = 0.5, salih_consistent_operators = true)
        state = cp.ConservativePressureState(cfg, Val(D), Float64, length(particles))
        fill!(velocity, zero(eltype(velocity)))
        cp.launch_conservative_pressure_delta!(
            state, velocity, gpu.Position, gpu.Density, gpu.Type, cl.CellStart, cl.WallCellStart,
            grid, kern, consts, partitioned ? length(fluid_pts) : nothing;
            boundary_data = sup.boundary_data, Velocity = gpu.Velocity, nu0 = 0.01)
        @test all(iszero, Array(state.ws.p_bulk))
        @test all(iszero, Array(state.ws.tau))

        # Pure incompressible wall shear v = (γ * x_D, 0, ...) must produce zero p_bulk at the wall.
        shear_vel = CuArray([SVector{D, Float64}(ntuple(d -> d == 1 ? 2.5 * positions[i][D] : 0.0, D)) for i in eachindex(positions)])
        fill!(velocity, zero(eltype(velocity)))
        cp.launch_conservative_pressure_delta!(
            state, velocity, gpu.Position, gpu.Density, gpu.Type, cl.CellStart, cl.WallCellStart,
            grid, kern, consts, partitioned ? length(fluid_pts) : nothing;
            boundary_data = sup.boundary_data, Velocity = shear_vel, nu0 = 0.01)
        p_bulk_shear = Array(state.ws.p_bulk)
        @test maximum(abs(p_bulk_shear[i]) for i in interior) < 1e-10

        # Uniform tangential dilatation v = (α * x_1, 0, ...) has ∇·v = α everywhere;
        # p_bulk must match -(α_bulk ρ₀ c₀ h) * α right next to the SalihBC wall.
        div_rate = 1.75
        div_vel = CuArray([SVector{D, Float64}(ntuple(d -> d == 1 ? div_rate * positions[i][1] : 0.0, D)) for i in eachindex(positions)])
        fill!(velocity, zero(eltype(velocity)))
        cp.launch_conservative_pressure_delta!(
            state, velocity, gpu.Position, gpu.Density, gpu.Type, cl.CellStart, cl.WallCellStart,
            grid, kern, consts, partitioned ? length(fluid_pts) : nothing;
            boundary_data = sup.boundary_data, Velocity = div_vel, nu0 = 0.01)
        p_bulk_div = Array(state.ws.p_bulk)
        expected_p_bulk = -(0.15 * rho0 * consts.c₀ * kern.h) * div_rate
        @test maximum(abs(p_bulk_div[i] - expected_p_bulk) for i in interior) / abs(expected_p_bulk) < 1e-11
    end
end

@testset "SalihBC deviatoric stress" begin
    cp = SPHExampleGPU.GPUConservativePressure
    @test ConservativePressure().salih_consistent_operators
    for D in (2, 3), T in (Float32, Float64)
        unit_matrix = one(SMatrix{D, D, T, D * D})
        expansion = T(0.3) * unit_matrix
        @test norm(cp._cp_var_tau(expansion, unit_matrix, T(2), Val(true))) <= 8 * eps(T)
        @test norm(cp._cp_var_tau(expansion, unit_matrix, T(2))) > T(0.1)
        shear = SMatrix{D, D, T, D * D}(ntuple(i -> i == D + 1 ? T(0.8) : zero(T), D * D))
        @test cp._cp_var_tau(shear, unit_matrix, T(2), Val(true)) ==
            cp._cp_var_tau(shear, unit_matrix, T(2))
        rotation = shear - shear'
        @test iszero(cp._cp_var_tau(rotation, unit_matrix, T(2), Val(true)))
    end
end

@testset "SalihBC linearized Helmholtz damping gain" begin
    cp = SPHExampleGPU.GPUConservativePressure
    for T in (Float32, Float64), omega in (T(0.5), T(2))
        step_ratio = T(0.002)
        density, velocity = cp._cp_helmholtz_gains(omega, step_ratio, Val(true))
        damping_ratio = (velocity / step_ratio) / (T(4) * sqrt(one(T) + density / (T(2) * step_ratio)))
        @test damping_ratio ≈ omega / T(2)
        @test cp._cp_helmholtz_gains(omega, step_ratio, Val(false)) == (density, density)
        @test all(x -> zero(T) <= x <= one(T), cp._cp_helmholtz_gains(omega, T(10), Val(true)))
    end
end

@testset "SalihBC geometry-free cloned-pressure and depth-ratio no-slip boundary" begin
    @test SalihBC <: SPHExampleGPU.SimulationMetaDataConfiguration.ClonedPressureBoundary

    # 1) Exact 2D & 3D hydrostatic equilibrium with ZERO GhostPoints / GhostNormals (including 90° tank corners)
    for D in (2, 3)
        dx = D == 2 ? 0.05 : 0.1
        h = 1.5 * dx
        c0 = 30.0
        rho0 = 1000.0
        g = 9.81
        consts = SimulationConstants{Float64}(D; dx = dx, ρ₀ = rho0, g = g, c₀ = c0, δᵩ = 0.1, CFL = 0.2)
        kern = SPHKernelInstance{D, Float64}(WendlandC2(); h = h)
        nx = D == 2 ? 10 : 6
        ny = D == 2 ? 10 : 6
        nz = D == 3 ? 6 : 1
        layers = 3
        wall_pts = SVector{D, Float64}[]
        fluid_pts = SVector{D, Float64}[]
        fluid_rho = Float64[]
        z_top = (D == 2 ? ny : nz) * dx
        if D == 2
            for j in -layers:(ny - 1), i in -layers:(nx + layers - 1)
                p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
                if 0 <= i < nx && 0 <= j < ny
                    p_hyd = rho0 * g * (z_top - p[2])
                    r_hyd, _ = SPHExampleGPU.GPUKernels.inverse_equation_of_state_gamma7_clamped(p_hyd, c0, rho0)
                    push!(fluid_pts, p); push!(fluid_rho, r_hyd)
                else
                    push!(wall_pts, p)
                end
            end
        else
            for k in -layers:(nz - 1), j in -layers:(ny + layers - 1), i in -layers:(nx + layers - 1)
                p = SVector((i + 0.5) * dx, (j + 0.5) * dx, (k + 0.5) * dx)
                if 0 <= i < nx && 0 <= j < ny && 0 <= k < nz
                    p_hyd = rho0 * g * (z_top - p[3])
                    r_hyd, _ = SPHExampleGPU.GPUKernels.inverse_equation_of_state_gamma7_clamped(p_hyd, c0, rho0)
                    push!(fluid_pts, p); push!(fluid_rho, r_hyd)
                else
                    push!(wall_pts, p)
                end
            end
        end
        # Note: ZERO GhostPoints and ZERO GhostNormals provided!
        geom = [
            SPHGeometry{D, Float64}(wall_pts; Density = rho0, GroupMarker = 1, Type = Fixed),
            SPHGeometry{D, Float64}(fluid_pts; Density = fluid_rho, GroupMarker = 2, Type = Fluid),
        ]
        meta = SimulationMetaData{D, Float64, NoShifting, NoKernelOutput, SalihBC, NoLog}(
            SimulationName = "SalihBC_Hydro_$D", SaveLocation = mktempdir(),
            SimulationTime = 0.01, OutputTimes = [0.01],
            VisualizeInParaview = false, ExportSingleVTKHDF = false, OpenLogFile = false,
            GPUCacheInteractionFields = true)
        particles = AllocateDataStructures(geom, meta)
        @test !hasproperty(particles, :GhostPoints)
        @test !hasproperty(particles, :GhostNormals)

        gpu = SPHExampleGPU.SPHCellList.upload_particles(particles, meta)
        @test isempty(gpu.GhostPoints)
        @test isempty(gpu.GhostNormals)
        @test length(gpu.GhostIndex) == length(wall_pts)

        cl = SPHExampleGPU.SPHCellList.CellListWorkspace{D, Float64}(length(particles))
        sup = SPHExampleGPU.SPHCellList.GPUSupportArrays{D, Float64}(gpu, meta; kernel = kern)
        SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cl, kern.H⁻¹; boundary_mode = SalihBC(), support = sup, kernel = kern)
        step = SPHExampleGPU.GPUStepState.StepState{Float64}()
        SPHExampleGPU.GPUKernels.launch_salih_bc!(
            gpu.Density, gpu.Position, gpu.Velocity, gpu.GhostIndex, gpu.Type, cl.CellStart,
            SPHExampleGPU.SPHCellList.kernel_grid(cl), step, kern, consts, sup.boundary_data;
            inverse_density = sup.InvDensity, pressure = sup.Pressure)
        CUDA.synchronize()

        pos_h = Array(gpu.Position); prs_h = Array(sup.Pressure); typ_h = Array(gpu.Type)
        act_h = Array(sup.boundary_data.active); gidx_h = Array(gpu.GhostIndex)
        # Check every active wall particle (including 90° concave tank corners!) matches exact hydrostatic pressure
        errs = Float64[]
        for slot in eachindex(gidx_h)
            act_h[slot] || continue
            i = gidx_h[slot]
            @test typ_h[i] == Fixed
            p_exact = rho0 * g * (z_top - pos_h[i][D])
            push!(errs, abs(prs_h[i] - p_exact) / max(rho0 * g * z_top, 1.0))
        end
        @test !isempty(errs)
        @test maximum(errs) < 1e-2  # small γ=7 compressibility variation in ρ_j vs ρ_0
    end

    # 2) Linear Couette exact per-layer no-slip depth extrapolation (ZERO GhostPoints / GhostNormals)
    begin
        dx = 0.025; h = 2.0 * sqrt(2) * dx; c0 = 40.0; rho0 = 1000.0; Uw = 1.0; S = 10.0
        consts = SimulationConstants{Float64}(2; dx = dx, ρ₀ = rho0, g = 0.0, c₀ = c0, δᵩ = 0.1, CFL = 0.2)
        kern = SPHKernelInstance{2, Float64}(WendlandC2(); h = h)
        nx = 24; ny_w = 6; ny_f = 10
        wall_pts = SVector{2, Float64}[]; wall_vel = SVector{2, Float64}[]
        fluid_pts = SVector{2, Float64}[]; fluid_vel = SVector{2, Float64}[]
        for j in (-ny_w):-1, i in 0:(nx - 1)
            push!(wall_pts, SVector((i + 0.5) * dx, (j + 0.5) * dx))
            push!(wall_vel, SVector(Uw, 0.0))
        end
        for j in 0:(ny_f - 1), i in 0:(nx - 1)
            y = (j + 0.5) * dx
            push!(fluid_pts, SVector((i + 0.5) * dx, y))
            push!(fluid_vel, SVector(Uw - S * y, 0.0))
        end
        w_part = particle_struct_array(wall_pts, rho0; Velocity = wall_vel)
        f_part = particle_struct_array(fluid_pts, rho0; Velocity = fluid_vel)
        geom = [
            SPHGeometry{2, Float64}(Particles = w_part, GroupMarker = 1, Type = Fixed),
            SPHGeometry{2, Float64}(Particles = f_part, GroupMarker = 2, Type = Fluid),
        ]
        meta = SimulationMetaData{2, Float64, NoShifting, NoKernelOutput, SalihBC, NoLog}(
            SimulationName = "SalihBC_Couette", SaveLocation = mktempdir(),
            SimulationTime = 0.01, OutputTimes = [0.01],
            VisualizeInParaview = false, ExportSingleVTKHDF = false, OpenLogFile = false,
            GPUCacheInteractionFields = true)
        particles = AllocateDataStructures(geom, meta)
        gpu = SPHExampleGPU.SPHCellList.upload_particles(particles, meta)
        cl = SPHExampleGPU.SPHCellList.CellListWorkspace{2, Float64}(length(particles))
        sup = SPHExampleGPU.SPHCellList.GPUSupportArrays{2, Float64}(gpu, meta; kernel = kern)
        SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cl, kern.H⁻¹; boundary_mode = SalihBC(), support = sup, kernel = kern)
        step = SPHExampleGPU.GPUStepState.StepState{Float64}()
        SPHExampleGPU.GPUKernels.launch_salih_bc!(
            gpu.Density, gpu.Position, gpu.Velocity, gpu.GhostIndex, gpu.Type, cl.CellStart,
            SPHExampleGPU.SPHCellList.kernel_grid(cl), step, kern, consts, sup.boundary_data;
            inverse_density = sup.InvDensity, pressure = sup.Pressure)
        CUDA.synchronize()

        pos_h = Array(gpu.Position); tvel_h = Array(sup.boundary_data.tangent_velocity)
        vel_h = Array(sup.boundary_data.velocity); gidx_h = Array(gpu.GhostIndex)
        # Interior x columns (away from x edges): Layer 1 matches exact linear continuation,
        # Layer 2 obeys the bounded odd-reflection cap (beta <= 1.0, never exceeding 2*Uw - vf_avg).
        l1_errs = Float64[]; l2_vals = Float64[]
        for slot in eachindex(gidx_h)
            i = gidx_h[slot]
            x, y = pos_h[i]
            (0.20 < x < 0.40) || continue
            @test vel_h[slot] ≈ SVector(Uw, 0.0)
            v_exact = Uw - S * y  # exact linear continuation into y < 0
            if abs(y + 0.5 * dx) < 1e-6
                push!(l1_errs, abs(tvel_h[slot][1] - v_exact))
            elseif abs(y + 1.5 * dx) < 1e-6
                push!(l2_vals, tvel_h[slot][1])
            end
        end
        @test !isempty(l1_errs) && maximum(l1_errs) < 0.02
        @test !isempty(l2_vals) && all(v -> Uw < v <= Uw + S * 2.5 * dx, l2_vals)
        # Verify stored wall_normals point straight into fluid (+y) on flat bottom wall
        wn_h = Array(sup.boundary_data.wall_normals)
        flat_wn = [wn_h[slot] for slot in eachindex(gidx_h) if 0.20 < pos_h[gidx_h[slot]][1] < 0.40 && abs(pos_h[gidx_h[slot]][2] + 0.5 * dx) < 1e-6]
        @test !isempty(flat_wn) && all(n -> isapprox(n[1], 0.0; atol = 1e-6) && isapprox(n[2], 1.0; atol = 1e-6), flat_wn)
    end

    # 2b) Tangential-only wall laminar viscosity:
    #     (a) On pure wall-normal uniform flow (v_fluid = (0, Vn), v_wall = (0, 0), uniform pressure, g = 0),
    #         fluid-wall laminar viscous force must vanish identically on flat wall interior (∂v_n/∂n = 0).
    #     (b) On oblique fluid + Floating wall flow, total fluid + floating linear momentum is conserved to < 1e-10.
    let
        dx = 0.05; h = 1.5 * dx; rho0 = 1000.0; c0 = 20.0
        consts = SimulationConstants{Float64}(2; dx = dx, ρ₀ = rho0, g = 0.0, c₀ = c0, δᵩ = 0.0, CFL = 0.2)
        kern = SPHKernelInstance{2, Float64}(WendlandC2(); h = h)
        wall_pts = SVector{2, Float64}[]; fluid_pts = SVector{2, Float64}[]
        for j in -3:5, i in 0:15
            p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
            j < 0 ? push!(wall_pts, p) : push!(fluid_pts, p)
        end
        # (a) Pure wall-normal velocity Vn = 0.5 on uniform-density fluid above stationary wall
        geom_n = [
            SPHGeometry{2, Float64}(Particles = particle_struct_array(wall_pts, rho0;
                Velocity = fill(SVector(0.0, 0.0), length(wall_pts))), GroupMarker = 1, Type = Floating),
            SPHGeometry{2, Float64}(Particles = particle_struct_array(fluid_pts, rho0;
                Velocity = fill(SVector(0.0, 0.5), length(fluid_pts))), GroupMarker = 2, Type = Fluid),
        ]
        meta_n = SimulationMetaData{2, Float64, NoShifting, NoKernelOutput, SalihBC, NoLog}(
            SimulationName = "SalihBC_TangOnly", SaveLocation = mktempdir(),
            SimulationTime = 0.01, OutputTimes = [0.01],
            VisualizeInParaview = false, ExportSingleVTKHDF = false, OpenLogFile = false,
            GPUCacheInteractionFields = true)
        pa_n = AllocateDataStructures(geom_n, meta_n)
        gpu_n = SPHExampleGPU.SPHCellList.upload_particles(pa_n, meta_n)
        cl_n = SPHExampleGPU.SPHCellList.CellListWorkspace{2, Float64}(length(pa_n))
        sup_n = SPHExampleGPU.SPHCellList.GPUSupportArrays{2, Float64}(gpu_n, meta_n; kernel = kern)
        step_n = SPHExampleGPU.GPUStepState.StepState{Float64}()
        SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu_n, cl_n, kern.H⁻¹; boundary_mode = SalihBC(), support = sup_n, kernel = kern)
        SPHExampleGPU.GPUKernels.launch_salih_bc!(
            gpu_n.Density, gpu_n.Position, gpu_n.Velocity, gpu_n.GhostIndex, gpu_n.Type, cl_n.CellStart,
            SPHExampleGPU.SPHCellList.kernel_grid(cl_n), step_n, kern, consts, sup_n.boundary_data)
        fill!(gpu_n.Acceleration, zero(SVector{2, Float64}))
        fill!(sup_n.dρdtI, 0.0)
        SPHExampleGPU.GPUKernels.launch_interactions!(
            sup_n.dρdtI, gpu_n.Acceleration, gpu_n.Kernel, gpu_n.KernelGradient, sup_n.∇Cᵢ, sup_n.∇◌rᵢ,
            gpu_n.Position, gpu_n.Density, gpu_n.Velocity, gpu_n.Type,
            cl_n.CellStart, gpu_n.CellID, SPHExampleGPU.SPHCellList.kernel_grid(cl_n), step_n,
            ZeroDensityDiffusion(), Laminar(ν₀ = 0.05), kern, consts, Val(false), Val(false);
            boundary_data = sup_n.boundary_data, boundary_forces = Val(true))
        CUDA.synchronize()
        pos_n = Array(gpu_n.Position); acc_n = Array(gpu_n.Acceleration); typ_n = Array(gpu_n.Type)
        # Interior fluid particles >2H from x edges (so all wall neighbors within H also have vertical n_hat):
        # zero pressure gradient + zero tangential shear => zero normal viscous acceleration!
        int_fl_a = [norm(acc_n[i]) for i in eachindex(typ_n) if typ_n[i] == Fluid && 0.35 < pos_n[i][1] < 0.45 && pos_n[i][2] < 2.5 * dx]
        @test !isempty(int_fl_a) && maximum(int_fl_a) < 1e-12

        # Replacing all of Morris viscosity must also leave a pure wall-normal
        # velocity difference force-free on the flat wall.
        cp = SPHExampleGPU.GPUConservativePressure
        cfg = ConservativePressure(; iterations = 4, apply_to_density = false, bulk_viscosity = 0.0,
            conservative_viscosity = 1.0, salih_consistent_operators = true, shifting = :off)
        state = cp.ConservativePressureState(cfg, Val(2), Float64, length(pa_n))
        floating = (; active = true, indices = gpu_n.GhostIndex, interaction_mass = nothing)
        grid = SPHExampleGPU.SPHCellList.kernel_grid(cl_n)
        cp.launch_conservative_pressure_delta!(
            state, gpu_n.Acceleration, gpu_n.Position, gpu_n.Density, gpu_n.Type, cl_n.CellStart,
            nothing, grid, kern, consts, nothing;
            boundary_data = sup_n.boundary_data, Velocity = gpu_n.Velocity, nu0 = 0.05,
            GroupMarker = gpu_n.GroupMarker, floating)
        corrected = Array(gpu_n.Acceleration)
        @test maximum(norm, (corrected[i] for i in eachindex(typ_n) if
            typ_n[i] == Fluid && 0.35 < pos_n[i][1] < 0.45 && pos_n[i][2] < 2.5 * dx)) < 1e-10
        @test norm(sum(corrected)) < 1e-10

        # Exact fluid + floating total linear momentum conservation on oblique shear + normal flow!
        vel_ob = [typ_n[i] == Fluid ? SVector(0.8 * pos_n[i][2] + 0.3, 0.5) : SVector(0.0, 0.0) for i in eachindex(typ_n)]
        copyto!(gpu_n.Velocity, vel_ob)
        SPHExampleGPU.GPUKernels.launch_salih_bc!(
            gpu_n.Density, gpu_n.Position, gpu_n.Velocity, gpu_n.GhostIndex, gpu_n.Type, cl_n.CellStart,
            SPHExampleGPU.SPHCellList.kernel_grid(cl_n), step_n, kern, consts, sup_n.boundary_data)
        fill!(gpu_n.Acceleration, zero(SVector{2, Float64}))
        fill!(sup_n.dρdtI, 0.0)
        SPHExampleGPU.GPUKernels.launch_interactions!(
            sup_n.dρdtI, gpu_n.Acceleration, gpu_n.Kernel, gpu_n.KernelGradient, sup_n.∇Cᵢ, sup_n.∇◌rᵢ,
            gpu_n.Position, gpu_n.Density, gpu_n.Velocity, gpu_n.Type,
            cl_n.CellStart, gpu_n.CellID, SPHExampleGPU.SPHCellList.kernel_grid(cl_n), step_n,
            ZeroDensityDiffusion(), Laminar(ν₀ = 0.05), kern, consts, Val(false), Val(false);
            boundary_data = sup_n.boundary_data, boundary_forces = Val(true))
        CUDA.synchronize()
        acc_ob = Array(gpu_n.Acceleration)
        @test maximum(norm, acc_ob) > 0.1
        @test norm(sum(acc_ob)) < 1e-10
        cp.launch_conservative_pressure_delta!(
            state, gpu_n.Acceleration, gpu_n.Position, gpu_n.Density, gpu_n.Type, cl_n.CellStart,
            nothing, grid, kern, consts, nothing;
            boundary_data = sup_n.boundary_data, Velocity = gpu_n.Velocity, nu0 = 0.05,
            GroupMarker = gpu_n.GroupMarker, floating)
        stress_acc = Array(gpu_n.Acceleration)
        @test maximum(norm, stress_acc) > 0.1
        @test norm(sum(stress_acc)) < 1e-10
    end

    # 3) Full CUDA-graph RunSimulation integration on Symplectic AND RK4 with ConservativePressure + Helmholtz PPE
    dx = 0.05; h = 1.5 * dx; rho0 = 1000.0; c0 = 30.0
    consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = rho0, g = 9.81, c₀ = c0, δᵩ = 0.1, CFL = 0.2)
    kern = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(h))
    wall_pts = SVector{2, Float64}[]; fluid_pts = SVector{2, Float64}[]
    for j in -3:9, i in -3:12
        p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
        if 0 <= i < 10 && 0 <= j < 8
            push!(fluid_pts, p)
        elseif !(0 <= i < 10 && j >= 8)
            push!(wall_pts, p)
        end
    end
    geom = [
        SPHGeometry{2, Float32}(wall_pts; Density = rho0, GroupMarker = 1, Type = Fixed),
        SPHGeometry{2, Float32}(fluid_pts; Density = rho0, GroupMarker = 2, Type = Fluid),
    ]
    for ts_mode in (SymplecticTimeStepping(), RK4TimeStepping())
        mktempdir() do out_dir
            meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, SalihBC, NoLog}(
                SimulationName = "SalihBC_Graph", SaveLocation = out_dir,
                SimulationTime = 0.01, OutputTimes = [0.01],
                VisualizeInParaview = false, ExportSingleVTKHDF = false, OpenLogFile = false,
                GPUCacheInteractionFields = true)
            meta.TimeSteppingMode = ts_mode
            logger = SimulationLogger(out_dir)
            particles = AllocateDataStructures(geom, meta)
            res = try
                RunSimulation(SimGeometry = geom, SimMetaData = meta, SimConstants = consts, SimKernel = kern,
                    SimLogger = logger, SimParticles = particles,
                    SimViscosity = Laminar(ν₀ = 0.01),
                    SimDensityDiffusion = AntuonoDensityDiffusion(),
                    SimTimeStepping = ts_mode,
                    SimConservativePressure = ConservativePressure(; free_surface_threshold = 0.85,
                        bulk_viscosity = 0.15, conservative_viscosity = 0.5, salih_consistent_operators = true,
                        pressure_projection = 0.25, pressure_projection_every = 2,
                        pressure_projection_iterations = 4, pressure_projection_coarse = true,
                        shifting = ts_mode isa RK4TimeStepping ? :off : :conservative_ale))
            finally
                isopen(logger.LoggerIo) && close(logger.LoggerIo)
            end
            @test res.configuration.execution.path == :cuda_graph
            @test all(isfinite, particles.Density)
            @test all(p -> all(isfinite, p), particles.Position)
        end
    end

    # 4) Regression: GPUDoublePosition = true (Float64 positions, Float32 physics) + MotionDetails
    mktempdir() do out_dir
        lid_pts = [SVector((i + 0.5) * dx, (8 + j + 0.5) * dx) for j in 0:2, i in -3:12]
        lid_motion = MotionDetails{2, Float32}(Velocity = 1.0f0, StartTime = 0.0f0, Duration = 1.0f0,
            Direction = SVector(1.0f0, 0.0f0), MoveParticles = false)
        geom_dp = [
            SPHGeometry{2, Float32}(wall_pts; Density = rho0, GroupMarker = 1, Type = Fixed),
            SPHGeometry{2, Float32}(vec(lid_pts); Density = rho0, GroupMarker = 2, Type = Moving, Motion = lid_motion),
            SPHGeometry{2, Float32}(fluid_pts; Density = rho0, GroupMarker = 3, Type = Fluid),
        ]
        meta_dp = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, SalihBC, NoLog}(
            SimulationName = "SalihBC_DoublePos", SaveLocation = out_dir,
            SimulationTime = 0.005, OutputTimes = [0.005],
            GPUDoublePosition = true,
            VisualizeInParaview = false, ExportSingleVTKHDF = false, OpenLogFile = false)
        logger = SimulationLogger(out_dir)
        parts_dp = AllocateDataStructures(geom_dp, meta_dp)
        try
            RunSimulation(SimGeometry = geom_dp, SimMetaData = meta_dp, SimConstants = consts, SimKernel = kern,
                SimLogger = logger, SimParticles = parts_dp,
                SimViscosity = Laminar(ν₀ = 0.01), SimDensityDiffusion = LinearDensityDiffusion(),
                SimTimeStepping = SymplecticTimeStepping())
        finally
            isopen(logger.LoggerIo) && close(logger.LoggerIo)
        end
        @test all(isfinite, parts_dp.Density)
        @test all(p -> all(isfinite, p), parts_dp.Position)
    end

    # 5) Regression: Floating body under SalihBC with empty GhostPoints/GhostNormals
    mktempdir() do out_dir
        fl_body = [SVector((i + 0.5) * dx, (j + 0.5) * dx) for j in 5:7, i in 4:5]
        fluid_nf = [p for p in fluid_pts if !(4 * dx <= p[1] <= 6 * dx && 5 * dx <= p[2] <= 8 * dx)]
        floating = FloatingDetails{Float32}(RelativeWeight = 0.6f0, Center = (5.0f0 * dx, 6.5f0 * dx))
        geom_fl = [
            SPHGeometry{2, Float32}(wall_pts; Density = rho0, GroupMarker = 1, Type = Fixed),
            SPHGeometry{2, Float32}(fluid_nf; Density = rho0, GroupMarker = 2, Type = Fluid),
            SPHGeometry{2, Float32}(vec(fl_body); Density = rho0, GroupMarker = 3, Type = Floating, Floating = floating),
        ]
        meta_fl = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, SalihBC, NoLog}(
            SimulationName = "SalihBC_Floating", SaveLocation = out_dir,
            SimulationTime = 0.005, OutputTimes = [0.005],
            VisualizeInParaview = false, ExportSingleVTKHDF = false, OpenLogFile = false)
        logger = SimulationLogger(out_dir)
        parts_fl = AllocateDataStructures(geom_fl, meta_fl)
        @test !hasproperty(parts_fl, :GhostPoints)
        try
            RunSimulation(SimGeometry = geom_fl, SimMetaData = meta_fl, SimConstants = consts, SimKernel = kern,
                SimLogger = logger, SimParticles = parts_fl,
                SimViscosity = Laminar(ν₀ = 0.01), SimDensityDiffusion = LinearDensityDiffusion(),
                SimTimeStepping = SymplecticTimeStepping())
        finally
            isopen(logger.LoggerIo) && close(logger.LoggerIo)
        end
        @test all(isfinite, parts_fl.Density)
        @test all(p -> all(isfinite, p), parts_fl.Position)
    end

    # 6) Normal-only wall acceleration: tangential wall acceleration adds zero spurious pressure,
    #    while normal wall acceleration produces exact inertial pressure gradient.
    begin
        dx6 = 0.05; rho6 = 1000.0; c6 = 40.0
        consts6 = SimulationConstants{Float64}(2; dx = dx6, ρ₀ = rho6, g = 0.0, c₀ = c6, δᵩ = 0.1, CFL = 0.2)
        kern6 = SPHKernelInstance{2, Float64}(WendlandC2(); h = 1.5 * dx6)
        # Asymmetric fluid patch on x > 0 (y in [0, 7*dx]) beside a vertical moving wall at x < 0
        # so interior wall particles at j = 3 have symmetric y neighbors (n_hat == (1, 0), V₀*wsum ≈ 0.25)
        # while particles near the top/bottom have asymmetric y neighbors.
        w6 = [SVector((i + 0.5) * dx6, (j + 0.5) * dx6) for j in 0:8, i in -3:-1]
        f6 = [SVector((i + 0.5) * dx6, (j + 0.5) * dx6) for j in 0:6, i in 0:5]
        geom6 = [
            SPHGeometry{2, Float64}(vec(w6); Density = rho6, GroupMarker = 1, Type = Moving),
            SPHGeometry{2, Float64}(vec(f6); Density = rho6, GroupMarker = 2, Type = Fluid),
        ]
        meta6 = SimulationMetaData{2, Float64, NoShifting, NoKernelOutput, SalihBC, NoLog}(
            SimulationName = "SalihBC_NormalAcc", SaveLocation = mktempdir(),
            VisualizeInParaview = false, OpenLogFile = false, GPUCacheInteractionFields = true)
        parts6 = AllocateDataStructures(geom6, meta6)
        cell_list = SPHExampleGPU.SPHCellList
        gpu6 = cell_list.upload_particles(parts6, meta6)
        cl6 = cell_list.CellListWorkspace{2, Float64}(length(parts6))
        sup6 = cell_list.GPUSupportArrays{2, Float64}(gpu6, meta6; kernel = kern6)
        cell_list.rebuild_cell_list!(gpu6, cl6, kern6.H⁻¹; boundary_mode = SalihBC(), support = sup6, kernel = kern6)
        step6 = SPHExampleGPU.GPUStepState.StepState{Float64}()
        CUDA.@allowscalar begin
            step6.f[SPHExampleGPU.GPUStepState.F_DT] = 1.0e-3
            step6.f[SPHExampleGPU.GPUStepState.F_TIME] = 1.0e-3
        end
        # Tangential acceleration along +y: a_b = (0, 20.0), wall particles at j = 1..2 have n_hat ≈ (1, 0)
        mot_tang = (; active = true, has = CuArray([true, false]), velocity = CuArray([0.02, 0.0]),
            start = CuArray([0.5e-3, 0.0]), duration = CuArray([1.0, 0.0]),
            direction = CuArray([SVector(0.0, 1.0), SVector(0.0, 0.0)]), move_particles = CuArray([true, false]))
        copyto!(gpu6.Velocity, [t == Moving ? SVector(0.0, 0.02) : SVector(0.0, 0.0) for t in Array(gpu6.Type)])
        SPHExampleGPU.GPUKernels.launch_salih_bc!(
            gpu6.Density, gpu6.Position, gpu6.Velocity, gpu6.GhostIndex, gpu6.Type, cl6.CellStart,
            cell_list.kernel_grid(cl6), step6, kern6, consts6, sup6.boundary_data;
            motion = mot_tang, groups = gpu6.GroupMarker, inverse_density = sup6.InvDensity, pressure = sup6.Pressure)
        CUDA.synchronize()
        pos6 = Array(gpu6.Position); prs6 = Array(sup6.Pressure); gidx6 = Array(gpu6.GhostIndex)
        n6 = Array(sup6.boundary_data.wall_normals); act6 = Array(sup6.boundary_data.active)
        # Interior vertical-wall particles (|n_y| < 1e-12) must have exact zero pressure under purely tangential acceleration
        flat_slots = [s for s in eachindex(gidx6) if act6[s] && abs(n6[s][2]) < 1e-12]
        @test !isempty(flat_slots)
        @test maximum(abs(prs6[gidx6[s]]) for s in flat_slots) < 1e-10
        # Normal acceleration along +x: a_b = (20.0, 0.0) pushing into fluid must produce positive inertial pressure
        mot_norm = (; active = true, has = CuArray([true, false]), velocity = CuArray([0.02, 0.0]),
            start = CuArray([0.5e-3, 0.0]), duration = CuArray([1.0, 0.0]),
            direction = CuArray([SVector(1.0, 0.0), SVector(0.0, 0.0)]), move_particles = CuArray([true, false]))
        copyto!(gpu6.Velocity, [t == Moving ? SVector(0.02, 0.0) : SVector(0.0, 0.0) for t in Array(gpu6.Type)])
        SPHExampleGPU.GPUKernels.launch_salih_bc!(
            gpu6.Density, gpu6.Position, gpu6.Velocity, gpu6.GhostIndex, gpu6.Type, cl6.CellStart,
            cell_list.kernel_grid(cl6), step6, kern6, consts6, sup6.boundary_data;
            motion = mot_norm, groups = gpu6.GroupMarker, inverse_density = sup6.InvDensity, pressure = sup6.Pressure)
        CUDA.synchronize()
        prs6_n = Array(sup6.Pressure)
        @test all(prs6_n[gidx6[s]] > 100.0 for s in flat_slots)
    end

    # 7) Regression: SalihBC with GhostPoints/GhostNormals already present in SimParticles
    #    must not fail in final download_particles!, and NoLog must close SimLogger.LoggerIo.
    mktempdir() do out_dir
        gp7 = [SVector(p[1], p[2] + dx) for p in wall_pts]
        gn7 = [SVector(0.0f0, dx) for _ in wall_pts]
        geom7 = [
            SPHGeometry{2, Float32}(Particles = particle_struct_array(wall_pts, rho0; GhostPoints = gp7, GhostNormals = gn7), GroupMarker = 1, Type = Fixed),
            SPHGeometry{2, Float32}(Particles = particle_struct_array(fluid_pts, rho0), GroupMarker = 2, Type = Fluid),
        ]
        meta7 = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, SalihBC, NoLog}(
            SimulationName = "SalihBC_WithGhosts", SaveLocation = out_dir,
            SimulationTime = 1e-4, OutputTimes = [1e-4],
            VisualizeInParaview = false, ExportSingleVTKHDF = false, OpenLogFile = false)
        logger7 = SimulationLogger(out_dir)
        parts7 = AllocateDataStructures(geom7, meta7)
        RunSimulation(SimGeometry = geom7, SimMetaData = meta7, SimConstants = consts, SimKernel = kern,
            SimLogger = logger7, SimParticles = parts7,
            SimViscosity = Laminar(ν₀ = 0.01), SimDensityDiffusion = LinearDensityDiffusion(),
            SimTimeStepping = SymplecticTimeStepping())
        @test !isopen(logger7.LoggerIo)
        @test all(isfinite, parts7.Density)
    end

    # 8) Non-clamping free-surface wall anti-sticking correction:
    #    - Zero away from walls (g_wall == 0)
    #    - Zero on submerged walls (g_fluid + g_wall ≈ 0) so internal boundary layers are untouched
    #    - Cancels inward wall adhesion on free-surface walls without clamping pressure
    #    - Never boosts outward wall repulsion when wall pressure force is already repulsive
    let anti = SPHExampleGPU.GPUKernels.salih_anti_stick_accel
        g_wall = SVector(0.0, -40.0) # Σ V_w ∇_i W_iw points into the wall (-y)
        # Away from walls: exact zero
        @test anti(SVector(0.0, -5.0), SVector(0.0, -5.0), SVector(0.0, 20.0), SVector(0.0, 0.0)) == SVector(0.0, 0.0)
        # Submerged wall (g_fluid ≈ -g_wall => proj <= 0): exact zero even under negative pressure
        @test anti(SVector(0.0, -5.0), SVector(0.0, -5.0), SVector(0.0, 40.0), g_wall) == SVector(0.0, 0.0)
        # Free-surface wall (no opposing fluid, g_fluid = 0) with inward suction into wall (a_wall_p along g_wall):
        # cancels the full inward normal pull so a_wall_p + da has zero normal adhesion
        a_pull = SVector(1.0, -8.0)
        da = anti(a_pull, a_pull, SVector(0.0, 0.0), g_wall)
        @test abs((a_pull + da)[2]) < 1e-12
        @test da[1] == 0.0
        # Outward repulsive wall force (a_wall_p opposite to g_wall): exact zero (no amplification / no runaway)
        a_push = SVector(1.0, 8.0)
        @test anti(a_push, a_push, SVector(0.0, 0.0), g_wall) == SVector(0.0, 0.0)
        # Partial free-surface shielding when total pressure acceleration is already repulsive: exact zero
        @test anti(SVector(0.0, 2.0), SVector(0.0, -5.0), SVector(0.0, 0.0), g_wall) == SVector(0.0, 0.0)
        # Projected scalar helper matches vector salih_anti_stick_accel identically
        anti_p = SPHExampleGPU.GPUKernels.salih_anti_stick_accel_proj
        for (af, aw, gf) in (
            (SVector(0.5, -1.0), SVector(1.0, -8.0), SVector(0.2, 5.0)),
            (SVector(0.5, 4.0), SVector(1.0, -8.0), SVector(0.2, 35.0)),
            (SVector(0.0, 2.0), SVector(0.0, 5.0), SVector(0.0, 0.0)),
            (SVector(-0.3, -2.5), SVector(0.4, -3.0), SVector(0.1, 45.0)),
        )
            gw2 = dot(g_wall, g_wall)
            @test anti_p(dot(aw, g_wall), dot(af, g_wall), dot(gf, g_wall), gw2, g_wall) ≈ anti(af + aw, aw, gf, g_wall) atol = 1e-13
        end
    end
end

@testset "SalihBC laminar friction along the wall seen by the fluid" begin
    cell_list = SPHExampleGPU.SPHCellList
    kernels = SPHExampleGPU.GPUKernels
    dx = 0.05
    rho0 = 1000.0
    for (D, T, tol) in ((2, Float64, 1e-12), (3, Float32, 2e-5))
        # Fluid in uniform motion past a floating cube: wall friction is the only force.
        consts = SimulationConstants{T}(D; dx, ρ₀ = rho0, c₀ = 40.0, g = 0.0)
        kern = SPHKernelInstance{D, T}(WendlandC2(); h = T(1.5 * dx))
        body = SVector{D, T}[]
        fluid = SVector{D, T}[]
        for index in Iterators.product(ntuple(_ -> -7:6, D)...)
            push!(all(-3 .<= index .<= 2) ? body : fluid, SVector{D, T}((index .+ 0.5) .* dx))
        end
        stream = SVector{D, T}(ntuple(d -> 0.3 / d, D))
        geom = [
            SPHGeometry{D, T}(body; Density = T(rho0), GroupMarker = 1, Type = Floating),
            SPHGeometry{D, T}(Particles = particle_struct_array(fluid, T(rho0);
                Velocity = fill(stream, length(fluid))), GroupMarker = 2, Type = Fluid),
        ]
        meta = SimulationMetaData{D, T, NoShifting, NoKernelOutput, SalihBC, NoLog}(
            SimulationName = "SalihBC_Edges_$D", SaveLocation = mktempdir(),
            VisualizeInParaview = false, OpenLogFile = false)
        particles = AllocateDataStructures(geom, meta)
        step = SPHExampleGPU.GPUStepState.StepState{T}()
        normals = map((false, true)) do partitioned
            gpu = cell_list.upload_particles(particles, meta)
            cl = cell_list.CellListWorkspace{D, T}(length(particles); partitioned)
            sup = cell_list.GPUSupportArrays{D, T}(gpu, meta; kernel = kern, fluid_wall_normals = true)
            cell_list.rebuild_cell_list!(gpu, cl, kern.H⁻¹; boundary_mode = SalihBC(), support = sup, kernel = kern)
            grid = cell_list.kernel_grid(cl)
            kernels.launch_fluid_wall_normals!(sup.boundary_data, gpu.Position, gpu.Type, gpu.CellID,
                partitioned ? cell_list.wall_cell_start(cl) : cl.CellStart, grid, step, kern;
                wall_row_mask = cell_list.wall_row_mask(cl))
            n_fluid = Array(sup.boundary_data.fluid_wall_normals)
            if !partitioned
                kernels.launch_salih_bc!(gpu.Density, gpu.Position, gpu.Velocity, gpu.GhostIndex, gpu.Type,
                    cl.CellStart, grid, step, kern, consts, sup.boundary_data)
                fill!(gpu.Acceleration, zero(SVector{D, T}))
                kernels.launch_interactions!(
                    sup.dρdtI, gpu.Acceleration, gpu.Kernel, gpu.KernelGradient, sup.∇Cᵢ, sup.∇◌rᵢ,
                    gpu.Position, gpu.Density, gpu.Velocity, gpu.Type, cl.CellStart, gpu.CellID, grid, step,
                    ZeroDensityDiffusion(), Laminar(ν₀ = 0.01), kern, consts, Val(false), Val(false);
                    boundary_data = sup.boundary_data, boundary_forces = Val(true))
                acceleration = Array(gpu.Acceleration)
                types = Array(gpu.Type)
                rubbed = [i for i in eachindex(types) if types[i] == Fluid && !iszero(acceleration[i])]
                positions = Array(gpu.Position)
                at_edge = [i for i in rubbed if count(>(0.15), abs.(positions[i])) > 1]
                @test !isempty(at_edge)
                scale = maximum(norm, acceleration)
                @test maximum(abs(dot(acceleration[i], n_fluid[i])) for i in rubbed) < tol * scale
                @test dot(sum(acceleration[rubbed]), stream) < 0
                @test norm(sum(acceleration)) < tol * sum(norm, acceleration)
            end
            ids = Array(gpu.ID)
            Dict(ids[i] => n_fluid[i] for i in eachindex(ids) if checkbounds(Bool, n_fluid, i) && !iszero(n_fluid[i]))
        end
        @test keys(normals[1]) == keys(normals[2])
        @test all(isapprox(normals[1][id], normals[2][id]; atol = tol) for id in keys(normals[1]))
    end
end

@testset "SalihBC laminar friction in a resolution domain" begin
    resolution = SPHExampleGPU.VariableResolution
    dx = 0.05
    consts = SimulationConstants{Float32}(2; dx, ρ₀ = 1000.0, c₀ = 40.0, g = 0.0)
    kern = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(1.5 * dx))
    inside(index) = all(-3 .<= index .<= 2)
    points = [index => SVector{2, Float64}((index .+ 0.5) .* dx) for index in Iterators.product(-7:6, -7:6)]
    fluid = [x for (index, x) in points if !inside(index)]
    geom = [
        SPHGeometry{2, Float32}([x for (index, x) in points if inside(index)]; Density = consts.ρ₀, GroupMarker = 1, Type = Fixed),
        SPHGeometry{2, Float32}(Particles = particle_struct_array(fluid, consts.ρ₀;
            Velocity = fill(SVector(0.3f0, 0.15f0), length(fluid))), GroupMarker = 2, Type = Fluid),
    ]
    limits = resolution.resolution_limits(VariableResolutionBox((10, 10), (12, 12)), Float64(kern.h), Float64(kern.h) / 2)
    for compact in (false, true), partitioned in (false, true)
        domain = resolution.make_resolution_domain(geom, consts, kern, limits, false, 16; resident = true, standard = true,
            boundary_mode = SalihBC(), compact, partitioned, fluid_wall_normals = true)
        state = resolution.initialize_resident_domains!((domain,))
        resolution.resident_force_stage!(domain, resolution.ResolutionStep(state, domain, 0);
            density_diffusion = ZeroDensityDiffusion(), viscosity = Laminar(ν₀ = 0.01), scheme = SymplecticTimeStepping())
        acceleration = Array(domain.particles.Acceleration)
        types = Array(domain.particles.Type)
        normals = Array(domain.support.boundary_data.fluid_wall_normals)
        rubbed = [i for i in eachindex(types) if types[i] == Fluid && !iszero(acceleration[i])]
        @test count(i -> all(!iszero, normals[i]), rubbed) > 0
        @test maximum(abs(dot(acceleration[i], normals[i])) for i in rubbed) < 2e-5 * maximum(norm, acceleration[rubbed])
    end
end

@testset "SalihBC walls are uniform across a periodic seam" begin
    cell_list = SPHExampleGPU.SPHCellList
    kernels = SPHExampleGPU.GPUKernels
    dx = 0.05
    for D in (2, 3), use_bounds in (false, true)
        consts = SimulationConstants{Float64}(D; dx, ρ₀ = 1000.0, c₀ = 40.0, g = 0.0)
        kern = SPHKernelInstance{D, Float64}(WendlandC2(); h = 1.5 * dx)
        wall = SVector{D, Float64}[]
        fluid = SVector{D, Float64}[]
        for index in Iterators.product(ntuple(d -> d == D ? (-3:5) : (0:11), D)...)
            push!(index[D] < 0 ? wall : fluid, SVector{D, Float64}((index .+ 0.5) .* dx))
        end
        shear = [SVector{D, Float64}(ntuple(d -> d == 1 ? x[D] : 0.0, D)) for x in fluid]
        geom = [
            SPHGeometry{D, Float64}(wall; Density = 1000.0, GroupMarker = 1, Type = Fixed),
            SPHGeometry{D, Float64}(Particles = particle_struct_array(fluid, 1000.0; Velocity = shear), GroupMarker = 2, Type = Fluid),
        ]
        periodicity = PeriodicBoundary{D, Float64}(1; min = 0.0, max = 12 * dx)
        meta = SimulationMetaData{D, Float64, NoShifting, NoKernelOutput, SalihBC, NoLog}(
            SimulationName = "SalihBC_Seam_$D", SaveLocation = mktempdir(),
            VisualizeInParaview = false, OpenLogFile = false, Periodicity = periodicity)
        particles = AllocateDataStructures(geom, meta)
        gpu = cell_list.upload_particles(particles, meta)
        cl = cell_list.CellListWorkspace{D, Float64}(length(particles); periodicity)
        sup = cell_list.GPUSupportArrays{D, Float64}(gpu, meta; kernel = kern, fluid_wall_normals = true)
        cell_list.rebuild_cell_list!(gpu, cl, kern.H⁻¹; boundary_mode = SalihBC(), support = sup, kernel = kern)
        grid = cell_list.kernel_grid(cl)
        step = SPHExampleGPU.GPUStepState.StepState{Float64}()
        periodic_bounds = use_bounds ? sup.PeriodicBounds : nothing
        use_bounds && kernels.launch_periodic_halo!(periodic_bounds, gpu.Position, gpu.CellID, grid, kern.H, step)
        kernels.launch_fluid_wall_normals!(sup.boundary_data, gpu.Position, gpu.Type, gpu.CellID, cl.CellStart, grid, step, kern;
            periodicity, periodic_bounds)
        kernels.launch_salih_bc!(gpu.Density, gpu.Position, gpu.Velocity, gpu.GhostIndex, gpu.Type, cl.CellStart, grid, step,
            kern, consts, sup.boundary_data; periodicity, periodic_bounds)
        positions = Array(gpu.Position)
        owners = Array(gpu.GhostIndex)
        inside(x) = D == 2 || 0.2 < x[2] < 12 * dx - 0.2
        up = SVector{D, Float64}(ntuple(d -> d == D ? 1.0 : 0.0, D))
        row = [s for s in eachindex(owners) if positions[owners[s]][D] > -dx && inside(positions[owners[s]])]
        velocity = Array(sup.boundary_data.tangent_velocity)[row]
        @test all(v -> isapprox(v, first(velocity); atol = 1e-12), velocity)
        @test all(n -> isapprox(n, up; atol = 1e-12), Array(sup.boundary_data.wall_normals)[row])
        types = Array(gpu.Type)
        first_row = [i for i in eachindex(types) if types[i] == Fluid && positions[i][D] < dx && inside(positions[i])]
        @test all(n -> isapprox(n, up; atol = 1e-12), Array(sup.boundary_data.fluid_wall_normals)[first_row])
    end
end

@testset "SalihBC free-surface floating pressure & momentum conservation" begin
    cell_list = SPHExampleGPU.SPHCellList
    kernels = SPHExampleGPU.GPUKernels
    dx = 0.02
    h = 1.5 * dx
    rho0 = 1000.0
    c0 = 25.0
    g = 9.81
    consts = SimulationConstants{Float64}(2; dx, ρ₀ = rho0, c₀ = c0, g, δᵩ = 0.0, CFL = 0.2)
    kern = SPHKernelInstance{2, Float64}(WendlandC2(); h)

    # Half-submerged floating box in free-surface hydrostatic water (waterline at y = 0).
    # Above-waterline hull particles (y > 0) must not get sub-atmospheric suction (P_wall >= 0),
    # and fluid-floating interaction must obey Newton's 3rd law even when fluid has P < 0.
    box = [SVector((i + 0.5) * dx, (j + 0.5) * dx) for j in -3:3, i in -2:2]
    fluid = [SVector((i + 0.5) * dx, (j + 0.5) * dx) for j in -8:-1, i in -7:6 if !(j >= -3 && -2 <= i <= 2)]
    hydro_f = hydrostatic_density(fluid, consts; water_level = 0.0)
    # Perturb fluid slightly below rho0 near the hull to trigger negative fluid pressure (heave-up suction)
    neg_fluid_rho = [p[2] > -2 * dx ? rho0 * 0.9995 : r for (p, r) in zip(fluid, hydro_f)]
    geom = [
        SPHGeometry{2, Float64}(vec(box); Density = rho0, GroupMarker = 1, Type = Floating),
        SPHGeometry{2, Float64}(fluid; Density = neg_fluid_rho, GroupMarker = 2, Type = Fluid),
    ]
    meta = SimulationMetaData{2, Float64, NoShifting, NoKernelOutput, SalihBC, NoLog}(
        SimulationName = "SalihBC_FloatFS", SaveLocation = mktempdir(),
        VisualizeInParaview = false, OpenLogFile = false, GPUCacheInteractionFields = true)
    parts = AllocateDataStructures(geom, meta)
    step = SPHExampleGPU.GPUStepState.StepState{Float64}()

    for partitioned in (false, true)
        gpu = cell_list.upload_particles(parts, meta)
        cl = cell_list.CellListWorkspace{2, Float64}(length(parts); partitioned)
        sup = cell_list.GPUSupportArrays{2, Float64}(gpu, meta; kernel = kern)
        cell_list.rebuild_cell_list!(gpu, cl, kern.H⁻¹; boundary_mode = SalihBC(), support = sup, kernel = kern)
        grid = cell_list.kernel_grid(cl)
        kernels.launch_salih_bc!(gpu.Density, gpu.Position, gpu.Velocity, gpu.GhostIndex, gpu.Type, cl.CellStart,
            grid, step, kern, consts, sup.boundary_data; inverse_density = sup.InvDensity, pressure = sup.Pressure)
        fill!(gpu.Acceleration, zero(SVector{2, Float64}))
        fill!(sup.dρdtI, 0.0)
        kernels.launch_interactions!(
            sup.dρdtI, gpu.Acceleration, gpu.Kernel, gpu.KernelGradient, sup.∇Cᵢ, sup.∇◌rᵢ,
            gpu.Position, gpu.Density, gpu.Velocity, gpu.Type, cl.CellStart, gpu.CellID, grid, step,
            ZeroDensityDiffusion(), Laminar(ν₀ = 1e-6), kern, consts, Val(false), Val(false);
            boundary_data = sup.boundary_data, boundary_forces = Val(true), has_floating = Val(true),
            wall_cell_start = partitioned ? cell_list.wall_cell_start(cl) : nothing,
            wall_row_mask = partitioned ? cell_list.wall_row_mask(cl) : nothing,
            n_fluid_dev = partitioned ? cl.n_fluid_dev : nothing,
            n_fluid = partitioned ? cl.n_fluid : nothing)
        CUDA.synchronize()
        pos_h = Array(gpu.Position); typ_h = Array(gpu.Type); prs_h = Array(sup.Pressure); acc_h = Array(gpu.Acceleration)
        dry_hull_p = [prs_h[i] for i in eachindex(typ_h) if typ_h[i] == Floating && pos_h[i][2] > 0.0]
        @test !isempty(dry_hull_p) && all(>=(0.0), dry_hull_p)
        # Exact fluid + floating linear momentum conservation (no one-sided anti-stick imbalance)
        @test norm(sum(acc_h)) < 1e-10
    end

    # Grazing neighbor at d = H - 1e-6 has V₀ * wsum <= 1e-5 and must stay inactive;
    # submerged g = 0 negative-pressure wake must still preserve P_wall < 0.
    consts_ng = SimulationConstants{Float64}(2; dx, ρ₀ = rho0, c₀ = c0, g = 0.0, δᵩ = 0.0, CFL = 0.2)
    w_pts = [SVector(0.0, 0.0), SVector(0.0, 10 * dx)]
    f_pts = [SVector(kern.H - 1e-6, 0.0), SVector(dx, 10 * dx)]
    geom_g = [
        SPHGeometry{2, Float64}(w_pts; Density = rho0, GroupMarker = 1, Type = Fixed),
        SPHGeometry{2, Float64}(f_pts; Density = fill(rho0 * 0.998, 2), GroupMarker = 2, Type = Fluid),
    ]
    parts_g = AllocateDataStructures(geom_g, meta)
    gpu_g = cell_list.upload_particles(parts_g, meta)
    cl_g = cell_list.CellListWorkspace{2, Float64}(length(parts_g))
    sup_g = cell_list.GPUSupportArrays{2, Float64}(gpu_g, meta; kernel = kern)
    cell_list.rebuild_cell_list!(gpu_g, cl_g, kern.H⁻¹; boundary_mode = SalihBC(), support = sup_g, kernel = kern)
    kernels.launch_salih_bc!(gpu_g.Density, gpu_g.Position, gpu_g.Velocity, gpu_g.GhostIndex, gpu_g.Type, cl_g.CellStart,
        cell_list.kernel_grid(cl_g), step, kern, consts_ng, sup_g.boundary_data;
        inverse_density = sup_g.InvDensity, pressure = sup_g.Pressure)
    CUDA.synchronize()
    pos_g = Array(gpu_g.Position); gidx_g = Array(gpu_g.GhostIndex)
    act_g = Array(sup_g.boundary_data.active); prs_g = Array(sup_g.Pressure)
    grazing_slot = only([s for s in eachindex(gidx_g) if abs(pos_g[gidx_g[s]][2]) < 1e-9])
    submerged_slot = only([s for s in eachindex(gidx_g) if abs(pos_g[gidx_g[s]][2] - 10 * dx) < 1e-9])
    @test !act_g[grazing_slot]
    @test act_g[submerged_slot] && prs_g[gidx_g[submerged_slot]] < -100.0

    # ArtificialViscosity under SalihBC must use physical wall_velocity (not mirrored tangent_velocity)
    # while preserving exact fluid-floating linear momentum conservation.
    vel_sh = [SVector(0.5, 0.0) for _ in fluid]
    geom_av = [
        SPHGeometry{2, Float64}(vec(box); Density = rho0, GroupMarker = 1, Type = Floating),
        SPHGeometry{2, Float64}(Particles = particle_struct_array(fluid, rho0; Velocity = vel_sh), GroupMarker = 2, Type = Fluid),
    ]
    parts_av = AllocateDataStructures(geom_av, meta)
    gpu_av = cell_list.upload_particles(parts_av, meta)
    cl_av = cell_list.CellListWorkspace{2, Float64}(length(parts_av))
    sup_av = cell_list.GPUSupportArrays{2, Float64}(gpu_av, meta; kernel = kern)
    cell_list.rebuild_cell_list!(gpu_av, cl_av, kern.H⁻¹; boundary_mode = SalihBC(), support = sup_av, kernel = kern)
    grid_av = cell_list.kernel_grid(cl_av)
    kernels.launch_salih_bc!(gpu_av.Density, gpu_av.Position, gpu_av.Velocity, gpu_av.GhostIndex, gpu_av.Type, cl_av.CellStart,
        grid_av, step, kern, consts_ng, sup_av.boundary_data)
    # Compare ArtificialViscosity acceleration with SalihBC's mirrored tangent_velocity intact vs zeroed to wall_velocity:
    # they must be identical because ArtificialViscosity uses physical wall_velocity.
    fill!(gpu_av.Acceleration, zero(SVector{2, Float64}))
    fill!(sup_av.dρdtI, 0.0)
    kernels.launch_interactions!(
        sup_av.dρdtI, gpu_av.Acceleration, gpu_av.Kernel, gpu_av.KernelGradient, sup_av.∇Cᵢ, sup_av.∇◌rᵢ,
        gpu_av.Position, gpu_av.Density, gpu_av.Velocity, gpu_av.Type, cl_av.CellStart, gpu_av.CellID, grid_av, step,
        ZeroDensityDiffusion(), ArtificialViscosity(α = 0.02), kern, consts_ng, Val(false), Val(false);
        boundary_data = sup_av.boundary_data, boundary_forces = Val(true))
    acc_av1 = Array(gpu_av.Acceleration)
    @test norm(sum(acc_av1)) < 1e-10
    fill!(sup_av.boundary_data.tangent_velocity, zero(SVector{2, Float64}))
    fill!(gpu_av.Acceleration, zero(SVector{2, Float64}))
    fill!(sup_av.dρdtI, 0.0)
    kernels.launch_interactions!(
        sup_av.dρdtI, gpu_av.Acceleration, gpu_av.Kernel, gpu_av.KernelGradient, sup_av.∇Cᵢ, sup_av.∇◌rᵢ,
        gpu_av.Position, gpu_av.Density, gpu_av.Velocity, gpu_av.Type, cl_av.CellStart, gpu_av.CellID, grid_av, step,
        ZeroDensityDiffusion(), ArtificialViscosity(α = 0.02), kern, consts_ng, Val(false), Val(false);
        boundary_data = sup_av.boundary_data, boundary_forces = Val(true))
    acc_av2 = Array(gpu_av.Acceleration)
    @test acc_av1 == acc_av2
end

@testset "SalihBC directed normal contact & ExternalForce hydrostatic balance" begin
    cell_list = SPHExampleGPU.SPHCellList
    kernels = SPHExampleGPU.GPUKernels
    dx = 0.01
    c0 = 20.0
    n_x = SVector(1.0, 0.0)
    n_corner = SVector(1.0 / sqrt(2.0), 1.0 / sqrt(2.0))
    # Zero at equilibrium lattice spacing (1.0 dx), 45-degree convex corners, and submerged stagnation compression (0.70 dx)
    @test iszero(kernels.salih_normal_contact_rate(n_x, SVector(dx, 0.0), SVector(-1.0, 0.0), dx, c0))
    @test iszero(kernels.salih_normal_contact_rate(n_corner, SVector(0.0, dx), SVector(-1.0, 0.0), dx, c0))
    @test iszero(kernels.salih_normal_contact_rate(n_x, SVector(0.70 * dx, 0.0), SVector(-1.0, 0.0), dx, c0))
    # Positive directed +n_hat damping & elastic repulsion strictly inside the physical wall plane (< 0.50 dx)
    f_damp = kernels.salih_normal_contact_rate(n_x, SVector(0.45 * dx, 0.0), SVector(-1.0, 0.0), dx, c0)
    @test f_damp[1] > 0.0 && f_damp[2] == 0.0
    f_spring = kernels.salih_normal_contact_rate(n_x, SVector(0.35 * dx, 0.0), SVector(0.0, 0.0), dx, c0)
    @test f_spring[1] > 0.0 && f_spring[2] == 0.0

    # SalihBC must include ExternalForce(global_gravity = false) lateral acceleration in wall pressure
    h = 1.5 * dx
    rho0 = 1000.0
    consts = SimulationConstants{Float64}(2; dx, ρ₀ = rho0, c₀ = c0, g = 9.81, δᵩ = 0.0, CFL = 0.2)
    kern = SPHKernelInstance{2, Float64}(WendlandC2(); h)
    # Wall particle at x = -dx/2, fluid at x = +dx/2; lateral body force (-5.0, 0.0) pushes fluid into left wall
    geom_ef = [
        SPHGeometry{2, Float64}([SVector(-0.5 * dx, 0.0)]; Density = rho0, GroupMarker = 1, Type = Fixed),
        SPHGeometry{2, Float64}([SVector(+0.5 * dx, 0.0)]; Density = rho0, GroupMarker = 2, Type = Fluid),
    ]
    meta_ef = SimulationMetaData{2, Float64, NoShifting, NoKernelOutput, SalihBC, NoLog}(
        SimulationName = "SalihBC_ExtForce", SaveLocation = mktempdir(),
        VisualizeInParaview = false, OpenLogFile = false, GPUCacheInteractionFields = true)
    parts_ef = AllocateDataStructures(geom_ef, meta_ef)
    ext = ExternalForce{2, Float64}(2; times = [0.0, 1.0],
        linear_acceleration = [SVector(-5.0, 0.0), SVector(-5.0, 0.0)],
        global_gravity = false)
    ext_dev = SPHExampleGPU.ExternalForces.prepare_external_forces(ext, parts_ef, Val(2), Float64)
    gpu_ef = cell_list.upload_particles(parts_ef, meta_ef)
    cl_ef = cell_list.CellListWorkspace{2, Float64}(length(parts_ef))
    sup_ef = cell_list.GPUSupportArrays{2, Float64}(gpu_ef, meta_ef; kernel = kern)
    cell_list.rebuild_cell_list!(gpu_ef, cl_ef, kern.H⁻¹; boundary_mode = SalihBC(), support = sup_ef, kernel = kern)
    step = SPHExampleGPU.GPUStepState.StepState{Float64}()
    kernels.launch_salih_bc!(gpu_ef.Density, gpu_ef.Position, gpu_ef.Velocity, gpu_ef.GhostIndex, gpu_ef.Type, cl_ef.CellStart,
        cell_list.kernel_grid(cl_ef), step, kern, consts, sup_ef.boundary_data;
        inverse_density = sup_ef.InvDensity, pressure = sup_ef.Pressure, external_forces = ext_dev)
    CUDA.synchronize()
    prs_ef = Array(sup_ef.Pressure)
    w_idx = only(Array(gpu_ef.GhostIndex))
    # Hydrostatic boost on left wall: p_wall = 0 + rho0 * (-5.0) * (-dx) = +50.0 Pa
    @test isapprox(prs_ef[w_idx], rho0 * 5.0 * dx; rtol = 1e-4)
end

@testset "Low-dissipation compressive-only Riemann shock pressure" begin
    vm = SPHExampleGPU.SPHViscosityModels
    @test_throws ArgumentError Laminar(ν₀ = 1e-6; riemann_dissipation = -0.1)
    @test_throws ArgumentError LaminarSPS(ν₀ = 1e-6; riemann_dissipation = -0.1)
    m_lam = Laminar(ν₀ = 1e-6; riemann_dissipation = 0.25)
    m_sps = LaminarSPS(ν₀ = 1e-6; riemann_dissipation = 0.25)
    @test vm.riemann_eta(Laminar(ν₀ = 1e-6)) == 0.0
    @test vm.riemann_eta(m_lam) == 0.25
    @test vm.riemann_eta(m_sps) == 0.25
    # Zero on separating (v_dot_x > 0) and hydrostatic / pure tangential shear (v_dot_x == 0) pairs
    @test vm.riemann_shock_pressure(m_sps, 0.0, 0.01, 1000.0, 1000.0, 20.0) == 0.0
    @test vm.riemann_shock_pressure(m_sps, +0.02, 0.01, 1000.0, 1000.0, 20.0) == 0.0
    # Subsonic approaching pair: 2*Δp* = 0.5*(ρᵢ+ρⱼ)*η*u_in² — strictly positive and c₀-independent!
    p_c20 = vm.riemann_shock_pressure(m_sps, -0.02, 0.01, 1000.0, 1000.0, 20.0)
    p_c80 = vm.riemann_shock_pressure(m_sps, -0.02, 0.01, 1000.0, 1000.0, 80.0)
    @test p_c20 ≈ 0.5 * 2000.0 * 0.25 * 2.0^2 rtol = 1e-12
    @test p_c20 == p_c80
    # Supersonic cap at acoustic impedance 0.5*(ρᵢ+ρⱼ)*c₀*u_in
    p_sup = vm.riemann_shock_pressure(LaminarSPS(ν₀ = 1e-6; riemann_dissipation = 3.0), -0.10, 0.01, 1000.0, 1000.0, 20.0)
    @test p_sup ≈ 0.5 * 2000.0 * 20.0 * 10.0 rtol = 1e-12
end

