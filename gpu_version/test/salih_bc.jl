using Test
using CUDA
using StaticArrays
using LinearAlgebra
using SPHExampleGPU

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
                        pressure_projection = 0.25, pressure_projection_every = 2,
                        pressure_projection_iterations = 4, pressure_projection_coarse = true))
            finally
                isopen(logger.LoggerIo) && close(logger.LoggerIo)
            end
            @test res.configuration.execution.path == :cuda_graph
            @test all(isfinite, particles.Density)
            @test all(p -> all(isfinite, p), particles.Position)
        end
    end
end
