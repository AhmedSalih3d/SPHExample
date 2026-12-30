using Test
using SPHExampleGPU
using CUDA
using StaticArrays
using StructArrays
using LinearAlgebra

@testset "Active-Wall Culling" begin
    @testset "Launch capacity hysteresis bucketing" begin
        f = SPHExampleGPU.GPUKernels._next_wall_launch_cap
        # Below threshold (<25% dry or small wall count) -> disabled (0)
        @test f(100, 100, 0) == 0
        @test f(800, 1000, 0) == 0
        @test f(750, 1000, 0) == 0
        # Above threshold -> bucketed with ~25% headroom rounded up to 256
        cap = f(3000, 50000, 0)
        @test cap > 3000 && cap % 256 == 0 && cap < 50000
        # Hysteresis: stays stable within [cap/2, cap]
        @test f(cap, 50000, cap) == cap
        @test f(cap ÷ 2, 50000, cap) == cap
        # Grows when exceeding cap, shrinks when below cap/2
        @test f(cap + 1, 50000, cap) > cap
        @test f(cap ÷ 4, 50000, cap) < cap
        # Zero wet walls still returns a 1-block cap when n_total >= 256
        @test f(0, 1000, 0) == 256
    end

    if CUDA.functional()
        # Compact wall-heavy 3D tank (~87% walls, ~13% fluid) so tests run in seconds
        dp = 0.02
        rho0 = 998.0
        g = 9.81
        h = 1.30 * sqrt(3.0) * dp
        c0 = 20.0 * sqrt(g * 0.08)
        xmin, xmax = -0.20, 0.20
        ymin, ymax = -0.04, 0.04
        zmin, zmax =  0.00, 0.36
        n_layers = 3

        wall_pos = SVector{3, Float64}[]
        fluid_pos = SVector{3, Float64}[]
        nx_in = round(Int, (xmax - xmin) / dp)
        ny_in = round(Int, (ymax - ymin) / dp)
        nz_in = round(Int, (zmax - zmin) / dp)
        nz_water = 3
        for iz in -n_layers:(nz_in + n_layers - 1)
            z = zmin + (iz + 0.5) * dp
            in_z = 0 <= iz < nz_in
            for iy in -n_layers:(ny_in + n_layers - 1)
                y = ymin + (iy + 0.5) * dp
                in_y = 0 <= iy < ny_in
                for ix in -n_layers:(nx_in + n_layers - 1)
                    x = xmin + (ix + 0.5) * dp
                    in_x = 0 <= ix < nx_in
                    if in_x && in_y && in_z
                        iz < nz_water && push!(fluid_pos, SVector(x, y, z))
                    else
                        push!(wall_pos, SVector(x, y, z))
                    end
                end
            end
        end
        wall_ghosts = [2.0 * SVector(clamp(p[1], xmin, xmax), clamp(p[2], ymin, ymax), clamp(p[3], zmin, zmax)) - p for p in wall_pos]
        wall_normals = wall_ghosts .- wall_pos

        sc = SimulationConstants{Float32}(3; dx = dp, ρ₀ = rho0, c₀ = c0, γ = 7.0, g = g, CFL = 0.2, δᵩ = 0.1)
        sk = SPHKernelInstance{3, Float32}(WendlandC2(); h = Float32(h))
        fd = hydrostatic_density(fluid_pos, sc; water_level = maximum(last, fluid_pos))

        function run_wall_heavy(BMode, use_cp::Bool, use_isph::Bool, cull::Bool; rotating::Bool = false, dur::Float64 = 0.03)
            save_dir = mktempdir()
            wt = rotating ? Moving : Fixed
            fb = BMode === SalihBC ?
                SPHGeometry{3, Float32}(Particles = particle_struct_array(wall_pos, sc.ρ₀), GroupMarker = 1, Type = wt, Motion = nothing) :
                SPHGeometry{3, Float32}(Particles = particle_struct_array(wall_pos, sc.ρ₀; GhostPoints = wall_ghosts, GhostNormals = wall_normals), GroupMarker = 1, Type = wt, Motion = nothing)
            w = SPHGeometry{3, Float32}(Particles = StructArray((Position = [SVector{3, Float32}(p) for p in fluid_pos], Density = fd)), GroupMarker = 2, Type = Fluid, Motion = nothing)
            geom = [fb, w]
            meta = SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, BMode, NoLog}(
                SimulationName = "ActiveWallsTest", SaveLocation = save_dir, SimulationTime = dur,
                OutputTimes = [dur + 1.0], VisualizeInParaview = false, ExportSingleVTKHDF = false,
                ExportGridCells = false, OpenLogFile = false, GPUCacheInteractionFields = false,
                GPUBoundaryForces = false, GPUFuseCorrector = true, GPUTensileInstabilityControl = false,
                GPURebuildSkin = use_isph ? 0.04 : 0.0, GPUSyncTimers = false, GPUUseGraph = true,
            )
            visc = ArtificialViscosity(α = 0.01f0; boundary_factor = 1)
            diff = use_isph ? ZeroDensityDiffusion() : FourtakasDensityDiffusion(; full = true)
            ts = use_isph ? ISPHTimeStepping(rtol = 2e-3, maxiter = 80, free_surface = true, free_surface_detection = :geometric, density_invariant = true, boundary_pressure_bc = :adami, shifting_strength = 0.2, max_shift_fraction = 0.05) : SymplecticTimeStepping()
            meta.TimeSteppingMode = ts
            cp_cfg = use_cp ? ConservativePressure(; iterations = 2, solve_every = 2, free_surface_threshold = 0.85, max_correction_ratio = 0.5, apply_to_density = false, bulk_viscosity = 0.15, shifting_pressure_coeff = 0.0005, shifting_flow_coeff = 8.0, shifting_mode = :conservative_ale, conservative_viscosity = 0.0, salih_consistent_operators = (BMode === SalihBC)) : nothing
            pm = rotating ? PrescribedMotion(1; rotation = SampledTrajectory([0.0, 0.5, 1.0], [0.0, 0.08, 0.0]), axis = (0.0, 1.0, 0.0), center = (0.0, 0.0, 0.0)) : nothing
            parts = AllocateDataStructures(geom, meta)
            return withenv("SPH_ACTIVE_WALL_CULLING" => (cull ? "1" : "0")) do
                redirect_stdout(devnull) do
                    RunSimulation(SimGeometry = geom, SimMetaData = meta, SimParticles = parts, SimConstants = sc, SimKernel = sk, SimLogger = SimulationLogger(save_dir), SimTimeStepping = ts, SimViscosity = visc, SimDensityDiffusion = diff, SimConservativePressure = cp_cfg, SimMotion = pm)
                end
            end
        end

        function state_diffs(ra, rb)
            pa = ra.final_state.particles; pb = rb.final_state.particles
            ia = sortperm(pa.ID); ib = sortperm(pb.ID)
            dp_m = maximum(norm(pa.Position[ia[k]] - pb.Position[ib[k]]) for k in eachindex(ia))
            dv_m = maximum(norm(pa.Velocity[ia[k]] - pb.Velocity[ib[k]]) for k in eachindex(ia))
            dr_m = maximum(abs(pa.Density[ia[k]] - pb.Density[ib[k]]) for k in eachindex(ia))
            return dp_m, dv_m, dr_m
        end

        @testset "SalihBC + ConservativePressure bit-for-bit parity" begin
            ro = run_wall_heavy(SalihBC, true, false, false)
            rn = run_wall_heavy(SalihBC, true, false, true)
            dp_m, dv_m, dr_m = state_diffs(ro, rn)
            @test ro.performance.steps == rn.performance.steps
            @test dp_m == 0.0 && dv_m == 0.0 && dr_m == 0.0
        end

        @testset "UpdatedMDBC + ConservativePressure bit-for-bit parity" begin
            ro = run_wall_heavy(UpdatedMDBCNoPenetration, true, false, false)
            rn = run_wall_heavy(UpdatedMDBCNoPenetration, true, false, true)
            dp_m, dv_m, dr_m = state_diffs(ro, rn)
            @test ro.performance.steps == rn.performance.steps
            @test dp_m == 0.0 && dv_m == 0.0 && dr_m == 0.0
        end

        @testset "SimpleMDBC bit-for-bit parity" begin
            ro = run_wall_heavy(SimpleMDBC, false, false, false)
            rn = run_wall_heavy(SimpleMDBC, false, false, true)
            dp_m, dv_m, dr_m = state_diffs(ro, rn)
            @test ro.performance.steps == rn.performance.steps
            @test dp_m == 0.0 && dv_m == 0.0 && dr_m == 0.0
        end

        @testset "Rotating Moving walls + SalihBC bit-for-bit parity" begin
            ro = run_wall_heavy(SalihBC, true, false, false; rotating = true)
            rn = run_wall_heavy(SalihBC, true, false, true; rotating = true)
            dp_m, dv_m, dr_m = state_diffs(ro, rn)
            @test ro.performance.steps == rn.performance.steps
            @test dp_m == 0.0 && dv_m == 0.0 && dr_m == 0.0
        end

        @testset "ISPH UpdatedMDBC + Adami parity" begin
            ro = run_wall_heavy(UpdatedMDBCNoPenetration, false, true, false; dur = 0.04)
            rn = run_wall_heavy(UpdatedMDBCNoPenetration, false, true, true; dur = 0.04)
            dp_m, dv_m, dr_m = state_diffs(ro, rn)
            @test ro.performance.steps == rn.performance.steps
            @test dp_m < 1e-5 && dv_m < 1e-5 && dr_m == 0.0
        end
    end
end
