module AntuonoDensityDiffusionTests

using Test
using SPHExampleGPU
using CUDA
using StaticArrays
using LinearAlgebra
using Statistics

@testset "AntuonoDensityDiffusion configuration" begin
    @test AntuonoDensityDiffusion <: SPHDensityDiffusion
    meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
        SimulationName = "AntuonoCfg",
        SaveLocation = tempdir(),
        GPUSymmetricInteractions = true,
        GPURadialInteractions = true,
    )
    c = SimulationConstants{Float32}(2; dx = 0.02, c₀ = 20.0, g = 0.0, δᵩ = 0.1)
    k = SPHKernelInstance{2, Float32}(WendlandC2(); dx = c.dx)
    cfg = effective_configuration(meta, k, AntuonoDensityDiffusion(), ZeroViscosity(); particle_count = 64)
    @test cfg.effective.density_diffusion_model === AntuonoDensityDiffusion
    @test cfg.effective.density_diffusion_operator === :antuono_renormalized
    @test !cfg.effective.symmetric_interactions
    @test !cfg.effective.radial_interactions
end

if CUDA.functional()
    @testset "AntuonoDensityDiffusion exact linear & quadratic annihilation (2D/3D, Float32/Float64)" begin
        for D in (2, 3), T in (Float32, Float64), partitioned in (false, true)
            dx = 0.05
            c = SimulationConstants{T}(D; dx = T(dx), ρ₀ = T(1000.0), c₀ = T(20.0), g = zero(T), δᵩ = T(0.1))
            k = SPHKernelInstance{D, T}(WendlandC2(); h = T(1.5 * dx))

            # Build a nonperiodic interior block (7^D, extended to 9^D in 2D for full-support
            # neighbor stencils on the quadratic test) plus an isolated fluid droplet and Fixed wall.
            n_side = D == 2 ? 9 : 7
            positions = SVector{D, Float64}[]
            densities_lin = T[]
            densities_quad = T[]
            types = SPHExampleGPU.SimulationGeometry.ParticleType[]
            grad_lin = D == 2 ? SVector(12.5, -7.25) : SVector(12.5, -7.25, 5.5)
            center = SVector{D, Float64}(ntuple(_ -> 0.5 * (n_side - 1) * dx, D))
            H_quad = D == 2 ? SMatrix{2, 2, Float64}(80.0, 15.0, 15.0, -60.0) :
                              SMatrix{3, 3, Float64}(80.0, 15.0, -10.0, 15.0, -60.0, 12.0, -10.0, 12.0, 40.0)

            ranges = ntuple(_ -> 0:(n_side - 1), D)
            for idx in Iterators.product(ranges...)
                x = SVector{D, Float64}(ntuple(d -> idx[d] * dx, D))
                r = x - center
                push!(positions, x)
                push!(densities_lin, T(1000.0 + dot(grad_lin, r)))
                push!(densities_quad, T(1000.0 + 0.5 * dot(r, H_quad * r)))
                push!(types, Fluid)
            end
            # Isolated fluid particle far from the block (zero neighbors -> B = 0 -> grad = 0).
            push!(positions, SVector{D, Float64}(ntuple(_ -> 5.0, D)))
            push!(densities_lin, T(1005.0))
            push!(densities_quad, T(1005.0))
            push!(types, Fluid)
            # Fixed wall particle adjacent to the block (must not contribute to Antuono fluid-fluid diffusion).
            push!(positions, SVector{D, Float64}(ntuple(d -> d == 1 ? -dx : center[d], D)))
            push!(densities_lin, T(1050.0))
            push!(densities_quad, T(1050.0))
            push!(types, Fixed)

            fluid_idx = findall(==(Fluid), types)
            wall_idx = findall(==(Fixed), types)
            geom = [
                SPHGeometry{D, T}(Particles = particle_struct_array(positions[fluid_idx], c.ρ₀; Density = densities_lin[fluid_idx]), GroupMarker = 1, Type = Fluid),
                SPHGeometry{D, T}(Particles = particle_struct_array(positions[wall_idx], c.ρ₀; Density = densities_lin[wall_idx]), GroupMarker = 2, Type = Fixed),
            ]
            meta = SimulationMetaData{D, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "AntuonoExact",
                SaveLocation = tempdir(),
                GPUPartitionedCellList = partitioned,
                GPUBoundaryForces = false,
                GPUInteractionFastMath = false,
                GPUDoublePosition = true,
            )

            function eval_antuono(rho_vec)
                g_loc = [
                    SPHGeometry{D, T}(Particles = particle_struct_array(positions[fluid_idx], c.ρ₀; Density = rho_vec[fluid_idx]), GroupMarker = 1, Type = Fluid),
                    SPHGeometry{D, T}(Particles = particle_struct_array(positions[wall_idx], c.ρ₀; Density = rho_vec[wall_idx]), GroupMarker = 2, Type = Fixed),
                ]
                host = AllocateDataStructures(g_loc, meta)
                gpu = upload_particles(host, meta)
                cl = CellListWorkspace{D, Float64}(length(gpu); reach = 1, x_reach = 1, partitioned = partitioned)
                sup = GPUSupportArrays{D, T}(gpu, meta; kernel = k, partitioned_images = false, antuono_diffusion = true)
                SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cl, k.H⁻¹; support = sup, constants = c, kernel = k)
                step = SPHExampleGPU.GPUStepState.HostStep(T(0.001), zero(T))
                SPHExampleGPU.GPUKernels.launch_renormalized_density_gradient!(
                    sup.DensityGradient, gpu.Position, gpu.Density, gpu.Type,
                    cl.CellStart, gpu.CellID, SPHExampleGPU.GPUCellGrid.kernel_grid(cl), step, k, c;
                    pos_cells = sup.PosCells, fastmath = false)
                fill!(sup.dρdtI, zero(T))
                fill!(gpu.Acceleration, zero(SVector{D, T}))
                SPHExampleGPU.GPUKernels.launch_interactions!(
                    sup.dρdtI, gpu.Acceleration, gpu.Kernel, gpu.KernelGradient,
                    sup.∇Cᵢ, sup.∇◌rᵢ, gpu.Position, gpu.Density, gpu.Velocity, gpu.Type,
                    cl.CellStart, gpu.CellID, SPHExampleGPU.GPUCellGrid.kernel_grid(cl), step,
                    AntuonoDensityDiffusion(), ZeroViscosity(), k, c, Val(false), Val(false);
                    lanes = Val(1), boundary_forces = Val(false), fastmath = false,
                    pos_cells = sup.PosCells,
                    wall_cell_start = partitioned ? SPHExampleGPU.GPUCellGrid.wall_cell_start(cl) : nothing,
                    wall_row_mask = partitioned ? SPHExampleGPU.GPUCellGrid.wall_row_mask(cl) : nothing,
                    n_fluid_dev = partitioned ? cl.n_fluid_dev : nothing,
                    n_fluid = partitioned ? cl.n_fluid : nothing,
                    density_gradient = sup.DensityGradient)
                return Array(gpu.Position), Array(gpu.Type), Array(sup.DensityGradient), Array(sup.dρdtI)
            end

            # 1) Linear density profile: ⟨∇ρ⟩ᴸ == grad_lin everywhere in the block,
            #    isolated droplet has ⟨∇ρ⟩ᴸ == 0, and dρdt == 0 identically!
            pos_l, typ_l, grad_l, dr_l = eval_antuono(densities_lin)
            tol_g = T === Float32 ? 1e-3 : 1e-10
            tol_d = T === Float32 ? 5e-3 : 1e-10
            for i in eachindex(pos_l)
                if typ_l[i] == Fixed
                    @test grad_l[i] == zero(SVector{D, T})
                    @test dr_l[i] == zero(T)
                elseif pos_l[i][1] > 4.0
                    # Isolated fluid droplet
                    @test grad_l[i] == zero(SVector{D, T})
                    @test dr_l[i] == zero(T)
                else
                    @test grad_l[i] ≈ SVector{D, T}(grad_lin) rtol = tol_g atol = tol_g
                    @test abs(dr_l[i]) <= tol_d
                end
            end

            # 2) Pure quadratic density profile (0.5 r' H r): at the symmetric center particle,
            #    ⟨∇ρ⟩ᴸ == 0 and Antuono dρdt cancels the Laplacian (whereas Molteni-Colagrossi
            #    produces δ_φ h c₀ tr(H) ≈ 3.0 in 2D and 9.0 in 3D).
            pos_q, typ_q, grad_q, dr_q = eval_antuono(densities_quad)
            ic = argmin([norm(p - center) for p in pos_q])
            @test norm(grad_q[ic]) <= tol_g
            # In 2D (9^2), every neighbor within 2h = 3dx has full support so cancellation is exact;
            # in 3D (7^3), outer neighbors at distance 3dx see the block face, still >30x below Laplacian diffusion.
            @test abs(dr_q[ic]) <= (D == 2 ? T(5e-3) : T(0.3))

            # 3) High-frequency spike at center: must be strongly damped (dρdt < 0).
            densities_spike = fill(T(1000.0), length(positions))
            ic_orig = argmin([norm(p - center) for p in positions])
            densities_spike[ic_orig] = T(1010.0)
            pos_s, _, _, dr_s = eval_antuono(densities_spike)
            ic_s = argmin([norm(p - center) for p in pos_s])
            @test dr_s[ic_s] < -one(T)
        end
    end

    @testset "AntuonoDensityDiffusion periodic-box simulation parity (Symplectic + RK4 + ConsistentShifting)" begin
        L = 1.0; N = 24; dx = L / N; ρ0 = 1000.0; c0 = 10.0; ν = 0.01
        positions = SVector{2, Float64}[]
        velocities = SVector{2, Float32}[]
        densities = Float32[]
        for j in 0:N-1, i in 0:N-1
            x = (i + 0.5) * dx
            y = (j + 0.5) * dx
            u = sin(2π * x) * cos(2π * y)
            v = -cos(2π * x) * sin(2π * y)
            p = 0.25 * ρ0 * (cos(4π * x) + cos(4π * y))
            rho = ρ0 * (1.0 + 7.0 * p / (ρ0 * c0^2))^(1.0 / 7.0)
            push!(positions, SVector(x, y))
            push!(velocities, SVector{2, Float32}(u, v))
            push!(densities, Float32(rho))
        end
        SimConstants = SimulationConstants{Float32}(2; dx = dx, ρ₀ = ρ0, g = 0.0, c₀ = c0, δᵩ = 0.1, CFL = 0.2)
        SimKernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(2.0 * dx))
        Water = SPHGeometry{2, Float32}(
            Particles = particle_struct_array(positions, SimConstants.ρ₀; Velocity = velocities, Density = densities),
            GroupMarker = 1, Type = Fluid)
        CS = typeof(ConsistentShifting(0.5; strength = 4.0, repulsion = 0.2, free_surface = false))
        dens_by_scheme = Dict{DataType, Vector{Float64}}()
        for scheme in (SymplecticTimeStepping(), RK4TimeStepping())
            tmp = mktempdir()
            try
                meta = SimulationMetaData{2, Float32, CS, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "AntuonoTGV",
                    SaveLocation = tmp,
                    SimulationTime = 0.05,
                    OutputTimes = 0.025,
                    OutputVariables = ["Velocity", "Pressure", "Density"],
                    Periodicity = PeriodicBox{2}((0.0, 0.0), (L, L)),
                    GPUDoublePosition = true,
                    GPUTensileInstabilityControl = true,
                    GPUUseGraph = true,
                    ExportSingleVTKHDF = false,
                    VisualizeInParaview = false,
                    OpenLogFile = false,
                )
                logger = SimulationLogger(tmp)
                parts = AllocateDataStructures([Water], meta)
                res = try
                    RunSimulation(
                        SimGeometry = [Water],
                        SimMetaData = meta,
                        SimConstants = SimConstants,
                        SimLogger = logger,
                        SimParticles = parts,
                        SimKernel = SimKernel,
                        SimViscosity = Laminar(ν₀ = ν),
                        SimDensityDiffusion = AntuonoDensityDiffusion(),
                        SimTimeStepping = scheme,
                    )
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
                @test res.configuration.effective.density_diffusion_operator === :antuono_renormalized
                @test all(isfinite, parts.Density)
                @test all(v -> all(isfinite, v), parts.Velocity)
                @test abs(mean(Float64.(parts.Density)) - ρ0) < 1.0
                dens_by_scheme[typeof(scheme)] = sort(Float64.(parts.Density))
            finally
                rm(tmp; recursive = true, force = true)
            end
        end
        @test abs(mean(dens_by_scheme[SymplecticTimeStepping]) - mean(dens_by_scheme[RK4TimeStepping])) < 0.01
    end

    @testset "frozen density gradient follows the per-stage gradient" begin
        # A closed swirling tank. With ConservativePressure the frozen gradient comes from the
        # pressure gradient of its setup pass instead of a separate neighbor pass.
        dx = 0.05f0; ρ0 = 1000.0f0
        c = SimulationConstants{Float32}(2; dx, ρ₀ = ρ0, c₀ = 20.0f0, g = 0.0f0, δᵩ = 0.1f0, CFL = 0.2f0)
        k = SPHKernelInstance{2, Float32}(WendlandC2(); h = 1.5f0 * dx)
        inside(p) = 0 < p[1] < 0.6 && 0 < p[2] < 0.6
        points = [SVector((i + 0.5f0) * dx, (j + 0.5f0) * dx) for i in -4:15 for j in -4:15]
        swirl = [SVector{2, Float32}(sinpi(p[1] / 0.6) * cospi(p[2] / 0.6), -cospi(p[1] / 0.6) * sinpi(p[2] / 0.6)) for p in filter(inside, points)]
        density = [ρ0 * (1.0f0 + 5.0f-4 * Float32(cospi(2p[1] / 0.6) + cospi(2p[2] / 0.6))) for p in filter(inside, points)]
        geometry = [SPHGeometry{2, Float32}(filter(!inside, points); Density = ρ0, GroupMarker = 1, Type = Fixed),
            SPHGeometry{2, Float32}(Particles = particle_struct_array(filter(inside, points), ρ0; Velocity = swirl, Density = density), GroupMarker = 2, Type = Fluid)]
        pressure = ConservativePressure(; iterations = 2, apply_to_density = false, bulk_viscosity = 0.15,
            shifting_pressure_coeff = 0.001, shifting_flow_coeff = 12.0, shifting_mode = :conservative_ale)
        run_tank(model, cp) = mktempdir() do save
            meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, SalihBC, NoLog}(SimulationName = "FrozenGradient",
                SaveLocation = save, SimulationTime = 0.05, OutputTimes = 0.05, VisualizeInParaview = false,
                ExportSingleVTKHDF = false, OpenLogFile = false, GPUCacheInteractionFields = true)
            host = AllocateDataStructures(geometry, meta); logger = SimulationLogger(save)
            try
                RunSimulation(SimGeometry = geometry, SimMetaData = meta, SimConstants = c, SimKernel = k, SimLogger = logger,
                    SimParticles = host, SimViscosity = Laminar(ν₀ = 0.01f0), SimDensityDiffusion = model,
                    SimTimeStepping = SymplecticTimeStepping(), SimConservativePressure = cp)
            finally
                isopen(logger.LoggerIo) && close(logger.LoggerIo)
            end
            return host[sortperm(host.ID)]
        end
        for cp in (nothing, pressure)
            current = run_tank(AntuonoDensityDiffusion(), cp)
            frozen = run_tank(AntuonoDensityDiffusion(; frozen = true), cp)
            # Reference scale: the same tank without any gradient correction.
            uncorrected = run_tank(ZeroGravityLinearDensityDiffusion(), cp)
            deviation(a) = norm(Float64.(a.Density) .- Float64.(current.Density))
            @test 0 < deviation(frozen) < 0.05 * deviation(uncorrected)
            @test maximum(norm.(frozen.Position .- current.Position)) < 1e-3 * dx
        end
    end

    @testset "renormalized_density_gradient_kernel! FluidOnly, SphClip, and multi-lane parity" begin
        for D in (2, 3)
            dx = 0.05
            n_side = D == 2 ? 10 : 6
            walls = SVector{D, Float64}[]
            fluid = SVector{D, Float64}[]
            if D == 2
                for j in -2:n_side+1, i in -2:n_side+1
                    p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
                    (i < 0 || i >= n_side || j < 0) ? push!(walls, p) : push!(fluid, p)
                end
            else
                for kz in -2:n_side+1, jy in -2:n_side+1, ix in -2:n_side+1
                    p = SVector((ix + 0.5) * dx, (jy + 0.5) * dx, (kz + 0.5) * dx)
                    (ix < 0 || ix >= n_side || jy < 0 || jy >= n_side || kz < 0) ? push!(walls, p) : push!(fluid, p)
                end
            end
            c = SimulationConstants{Float32}(D; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 25.0, δᵩ = 0.1, CFL = 0.2)
            k = SPHKernelInstance{D, Float32}(WendlandC2(); h = Float32(1.5 * dx))
            grad_lin = D == 2 ? SVector{2, Float32}(4.0f0, -9.0f0) : SVector{3, Float32}(4.0f0, -6.0f0, 8.0f0)
            rho_f = [Float32(1000.0 + dot(grad_lin, SVector{D, Float32}(p))) for p in fluid]
            geom = [
                SPHGeometry{D, Float32}(walls; Density = 1000.0f0, GroupMarker = 1, Type = Fixed),
                SPHGeometry{D, Float32}(fluid; Density = rho_f, GroupMarker = 2, Type = Fluid),
            ]
            meta = SimulationMetaData{D, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "RenormParity", SaveLocation = mktempdir(), SimulationTime = 0.01,
                OutputTimes = 0.01, OutputVariables = String[], GPUCellSubdivision = 2,
                GPUXCellSubdivision = 4, GPUSphericalRowClip = true,
                ExportSingleVTKHDF = false, VisualizeInParaview = false, OpenLogFile = false)
            parts = AllocateDataStructures(geom, meta)
            gpu = SPHExampleGPU.SPHCellList.upload_particles(parts, meta)
            cl = SPHExampleGPU.GPUCellGrid.CellListWorkspace{D, Float32}(length(gpu); reach = 2, x_reach = 4, partitioned = true)
            sup = SPHExampleGPU.SPHCellList.GPUSupportArrays{D, Float32}(gpu, meta; kernel = k, antuono_diffusion = true)
            SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cl, k.H⁻¹; support = sup, constants = c, kernel = k)
            step = SPHExampleGPU.GPUStepState.HostStep(0.001f0, 0.0)
            grid = SPHExampleGPU.GPUCellGrid.kernel_grid(cl)
            nf = cl.n_fluid

            fill!(sup.DensityGradient, zero(SVector{D, Float32}))
            SPHExampleGPU.GPUKernels.launch_renormalized_density_gradient!(
                sup.DensityGradient, gpu.Position, gpu.Density, gpu.Type,
                cl.CellStart, gpu.CellID, grid, step, k, c;
                threads = 128, lanes = Val(1), pos_cells = sup.PosCells,
                fluid_only = Val(false), cell_overflow = nothing,
                spherical_row_clip = Val(false), short_row_bit_walk = Val(false), fastmath = false)
            ref = Array(sup.DensityGradient)[1:nf]

            for lanes in (Val(1), Val(4))
                fill!(sup.DensityGradient, zero(SVector{D, Float32}))
                SPHExampleGPU.GPUKernels.launch_renormalized_density_gradient!(
                    sup.DensityGradient, gpu.Position, gpu.Density, gpu.Type,
                    cl.CellStart, gpu.CellID, grid, step, k, c;
                    threads = 128, lanes = lanes, pos_cells = sup.PosCells,
                    fluid_only = Val(true), n_fluid_dev = cl.n_fluid_dev, n_fluid = nf,
                    cell_overflow = cl.cell_overflow, spherical_row_clip = Val(true),
                    short_row_bit_walk = Val(false), vel_rho = gpu.VelRho, fastmath = true)
                got = Array(sup.DensityGradient)[1:nf]
                @test maximum(i -> maximum(abs, got[i] - ref[i]), 1:nf) < 1e-3
            end
        end
    end
end

end
