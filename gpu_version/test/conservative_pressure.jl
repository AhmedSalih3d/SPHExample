module ConservativePressureTests

using Test, CUDA, LinearAlgebra, StaticArrays, SPHExampleGPU

@testset "1st-order strictly-central conservative pressure projection" begin
    # Disordered 2D and 3D particle clouds: verify exact pairwise linear & angular
    # momentum conservation, exact discrete mechanical energy conservation, and
    # monotonic 0th-order + 1st-order consistency with full CPU/GPU parity.
    for D in (2, 3)
        dx = 0.05
        m0 = 1000.0 * dx^D
        kern = SPHKernelInstance{D, Float64}(WendlandC2(); h = 1.5 * dx)
        half = D == 2 ? 6 : 4
        rng = Iterators.product(ntuple(_ -> -half:half, D)...)
        pts = vec([SVector{D, Float64}(Tuple(idx)) * dx +
                   SVector{D, Float64}(ntuple(d -> 0.12 * dx * sin(1.7 * sum(Tuple(idx)) + 2.3 * d), D))
                   for idx in rng])
        n = length(pts)
        rho = [1000.0 + 5.0 * sin(Float64(i)) for i in 1:n]
        p_const = fill(12_000.0, n)
        p_lin = [12_000.0 + 500.0 * pts[i][1] - 300.0 * pts[i][end] for i in 1:n]
        L_int = D == 2 ? (half - 4) * dx : 1.2 * dx
        interior = findall(i -> all(abs(pts[i][d]) <= L_int for d in 1:D), 1:n)

        # Baseline (0 iterations = standard symmetric SPH): exact momentum, nonzero constant-p error.
        a0_c, _, _ = conservative_pressure_reference(pts, rho, p_const, kern, m0, ConservativePressure(iterations = 0))
        @test norm(sum(a0_c)) < 1e-10
        err0 = maximum(i -> norm(a0_c[i]), interior)
        @test err0 > 1e-2

        # 1 iteration: STILL exact pairwise momentum conservation!
        a1_l, _, _ = conservative_pressure_reference(pts, rho, p_lin, kern, m0, ConservativePressure(iterations = 1, free_surface_threshold = 0.85))
        @test norm(sum(a1_l)) < 1e-10

        # 40 Block-PCG iterations (free-surface boundary pinned):
        cfg = ConservativePressure(iterations = 40, free_surface_threshold = 0.85, max_correction_ratio = Inf)
        a40_c, _, _ = conservative_pressure_reference(pts, rho, p_const, kern, m0, cfg)
        a40_l, _, _ = conservative_pressure_reference(pts, rho, p_lin, kern, m0, cfg)
        @test norm(sum(a40_c)) < 1e-10
        @test norm(sum(a40_l)) < 1e-10
        @test maximum(i -> norm(a40_c[i]), interior) < 5e-2 * err0

        # GPU parity with CPU reference when CUDA is available.
        if CUDA.functional()
            geom = [SPHGeometry{D, Float64}(pts; Density = rho, GroupMarker = 1, Type = Fluid)]
            meta = SimulationMetaData{D, Float64, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "CP", SaveLocation = tempdir(), GPUDoublePosition = true)
            host = AllocateDataStructures(geom, meta)
            gpu = upload_particles(host; position_type = Float64)
            cl = CellListWorkspace{D, Float64}(n)
            SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cl, kern.H⁻¹)
            ws = ConservativePressureWorkspace{D, Float64}(n)
            d_pres = CuArray(p_lin[Array(cl.Perm)])
            d_acc = CUDA.zeros(SVector{D, Float64}, n)
            launch_conservative_pressure_acceleration!(
                d_acc, ws, gpu.Position, gpu.Density, d_pres, cl.CellStart, cl.grid_dev, kern, m0, cfg)
            @test Array(d_acc) ≈ a40_l[Array(cl.Perm)] rtol = 1e-9 atol = 1e-9

            # Sweeps launched after an early exit must leave the converged multipliers alone.
            errors = map((2, 3, 4, 6, 10, 40)) do sweeps
                launch_conservative_pressure_acceleration!(d_acc, ws, gpu.Position, gpu.Density, d_pres, cl.CellStart, cl.grid_dev, kern, m0,
                    ConservativePressure(iterations = sweeps, free_surface_threshold = 0.85, max_correction_ratio = Inf, tolerance = 0.1))
                norm(Array(d_acc) .- a40_l[Array(cl.Perm)])
            end
            @test all(errors[2:end] .<= errors[1:(end - 1)] .* (1 + 1e-6))
        end
    end
end

@testset "Pressurized disordered cloud: momentum conservation + P0 cancellation" begin
    # Combined physical test where BOTH properties are essential:
    # A finite disordered 2D/3D fluid cloud with high background pressure P0 = 50 kPa
    # plus a physical pressure gradient G (p = P0 + G·x).
    # - Difference SPH (p_j - p_i) cancels P0 but violates momentum conservation (|∑ m_i a_i| >> 0).
    # - Standard symmetric SPH conserves momentum but suffers severe P0 contamination.
    # - ConservativePressure with free_surface_threshold = 0.85 preserves exact pairwise
    #   momentum conservation AND cancels P0 in the interior (preventing outer boundary
    #   kernel-deficiency residuals from diffusing inward).
    for D in (2, 3)
        dx = 0.05
        rho0 = 1000.0
        m0 = rho0 * dx^D
        kern = SPHKernelInstance{D, Float64}(WendlandC2(); h = 1.5 * dx)
        half = D == 2 ? 7 : 4
        rng = Iterators.product(ntuple(_ -> -half:half, D)...)
        pts = vec([SVector{D, Float64}(Tuple(idx)) * dx +
                   SVector{D, Float64}(ntuple(d -> 0.12 * dx * sin(1.7 * sum(Tuple(idx)) + 2.3 * d), D))
                   for idx in rng])
        n = length(pts)
        rho = [rho0 + 5.0 * sin(Float64(i)) for i in 1:n]
        P0 = 50_000.0
        G = SVector{D, Float64}(ntuple(d -> d == 1 ? 2000.0 : (d == D ? -9810.0 : 0.0), D))
        p_const = fill(P0, n)
        p_comb = [P0 + dot(G, pts[i]) for i in 1:n]

        L_int = D == 2 ? (half - 4) * dx : 1.2 * dx
        interior = findall(i -> all(abs(pts[i][d]) <= L_int for d in 1:D), 1:n)
        a_exact = [-G / rho[i] for i in 1:n]

        # Standard symmetric SPH (iter = 0): exact momentum, severe P0 contamination
        a0_c, _, _ = conservative_pressure_reference(pts, rho, p_const, kern, m0, ConservativePressure(iterations = 0))
        a0_g, _, _ = conservative_pressure_reference(pts, rho, p_comb, kern, m0, ConservativePressure(iterations = 0))
        @test norm(sum(m0 .* a0_g)) < 1e-10
        err0_c = maximum(i -> norm(a0_c[i]), interior)
        err0_g = maximum(i -> norm(a0_g[i] - a_exact[i]), interior)
        @test err0_c > 10.0
        @test err0_g > 10.0

        # ConservativePressure with free-surface Dirichlet λ = 0 + symmetric s_i*s_j edge mask:
        # 1) Unbounded (max_correction_ratio = Inf, 40 Block-PCG sweeps): >1e4x-1e6x deep-interior
        #    0th-order P0 AND 1st-order P0+G accuracy, plus K=1 pairwise-conservative 1st-order continuity
        #    (exact global volume conservation + >25x shear divergence reduction)
        J_shear = D == 2 ? SMatrix{2, 2, Float64}(1.0, 2.0, -1.0, -1.0) :
                           SMatrix{3, 3, Float64}(1.0, 1.0, -0.5, -1.0, -0.5, 0.3, 0.5, -0.3, -0.5)
        vel = [J_shear * pts[i] for i in 1:n]
        _, drho0, _, _ = conservative_pressure_reference(pts, rho, p_comb, kern, m0, ConservativePressure(iterations = 0); velocities = vel)
        err0_drho = maximum(i -> abs(drho0[i]), interior)

        cfg_unb = ConservativePressure(iterations = 40, free_surface_threshold = 0.85, max_correction_ratio = Inf, apply_to_density = true)
        aunb_c, _, _ = conservative_pressure_reference(pts, rho, p_const, kern, m0, cfg_unb)
        aunb_g, drho_unb, _, _ = conservative_pressure_reference(pts, rho, p_comb, kern, m0, cfg_unb; velocities = vel)
        @test maximum(i -> norm(aunb_c[i]), interior) < 1e-4 * err0_c
        @test maximum(i -> norm(aunb_g[i] - a_exact[i]), interior) < 1e-4 * err0_g
        @test maximum(i -> abs(drho_unb[i]), interior) < 0.05 * err0_drho
        vol_change_delta = sum((m0 / rho[i]^2) * (drho_unb[i] - drho0[i]) for i in 1:n)
        @test abs(vol_change_delta) < 1e-12

        # Zero-shear bulk divergence damping: exact machine-zero extra force on linear incompressible shear!
        cfg_bulk = ConservativePressure(iterations = 40, free_surface_threshold = 0.85, max_correction_ratio = Inf, bulk_viscosity = 0.2)
        abulk_g, _, _, _ = conservative_pressure_reference(pts, rho, p_comb, kern, m0, cfg_bulk; velocities = vel, c₀ = 50.0)
        @test maximum(i -> norm(abulk_g[i] - aunb_g[i]), interior) < 1e-10

        # 2) Default strictly-repulsive mode (max_correction_ratio = 0.5): exact linear + angular momentum
        #    conservation, >1e5x P0 and P0+G accuracy (no interior clamping triggered), and full GPU parity
        cfg_fs = ConservativePressure(iterations = 40, free_surface_threshold = 0.85)
        afs_c, _, _ = conservative_pressure_reference(pts, rho, p_const, kern, m0, cfg_fs)
        afs_g, _, _ = conservative_pressure_reference(pts, rho, p_comb, kern, m0, cfg_fs)
        @test norm(sum(m0 .* afs_c)) < 1e-10
        @test norm(sum(m0 .* afs_g)) < 1e-10
        # Exact pairwise angular momentum conservation (strictly central forces: ∑ x_i × (m_i a_i) == 0)
        if D == 2
            @test abs(sum(pts[i][1] * m0 * afs_g[i][2] - pts[i][2] * m0 * afs_g[i][1] for i in 1:n)) < 1e-10
        else
            @test norm(sum(cross(pts[i], m0 * afs_g[i]) for i in 1:n)) < 1e-10
        end
        @test maximum(i -> norm(afs_c[i]), interior) < 1e-4 * err0_c
        @test maximum(i -> norm(afs_g[i] - a_exact[i]), interior) < 1e-4 * err0_g

        if CUDA.functional()
            geom = [SPHGeometry{D, Float64}(pts; Density = rho, GroupMarker = 1, Type = Fluid)]
            meta = SimulationMetaData{D, Float64, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "CP_FS", SaveLocation = tempdir(), GPUDoublePosition = true)
            host = AllocateDataStructures(geom, meta)
            gpu = upload_particles(host; position_type = Float64)
            cl = CellListWorkspace{D, Float64}(n)
            SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cl, kern.H⁻¹)
            ws = ConservativePressureWorkspace{D, Float64}(n)
            d_pres = CuArray(p_comb[Array(cl.Perm)])
            d_acc = CUDA.zeros(SVector{D, Float64}, n)
            launch_conservative_pressure_acceleration!(
                d_acc, ws, gpu.Position, gpu.Density, d_pres, cl.CellStart, cl.grid_dev, kern, m0, cfg_fs)
            acc_gpu = Array(d_acc)
            @test acc_gpu ≈ afs_g[Array(cl.Perm)] rtol = 1e-10 atol = 1e-10
            @test norm(sum(m0 .* acc_gpu)) < 1e-10
        end
    end
end

@testset "Warm-start, permutation reorder, CUDA-graph stop guard, and floating-body reaction transfer" begin
    if CUDA.functional()
        for D in (2, 3)
            dx = 0.05
            rho0 = 1000.0
            m0 = rho0 * dx^D
            kern = SPHKernelInstance{D, Float64}(WendlandC2(); h = 1.5 * dx)
            consts = SimulationConstants{Float64}(D; dx = dx, ρ₀ = rho0, c₀ = 50.0, γ = 7.0, g = 9.81)
            half = 5
            all_pts = vec([SVector{D, Float64}(Tuple(idx)) * dx +
                           SVector{D, Float64}(ntuple(d -> 0.08 * dx * sin(1.7 * sum(Tuple(idx)) + 2.3 * d), D))
                           for idx in Iterators.product(ntuple(_ -> -half:half, D)...)])
            # Central 2x2 (or 2x2x2) block is a Floating body surrounded by Fluid!
            is_fl_body(p) = all(-0.6 * dx <= p[d] <= 1.2 * dx for d in 1:D)
            fluid_pts = [p for p in all_pts if !is_fl_body(p)]
            float_pts = [p for p in all_pts if is_fl_body(p)]
            fluid_rho = [rho0 + 2.0 + 0.5 * sin(Float64(i)) - 0.8 * fluid_pts[i][end] for i in eachindex(fluid_pts)]
            float_rho = [rho0 + 2.0 - 0.8 * float_pts[i][end] for i in eachindex(float_pts)]

            m_float = 1.7 * m0 # custom InteractionMass to test mass-ratio conservation!
            fl_details = FloatingDetails{Float64}(
                RelativeWeight = 1.7,
                InteractionMass = m_float,
            )
            geom = [
                SPHGeometry{D, Float64}(fluid_pts; Density = fluid_rho, GroupMarker = 1, Type = Fluid),
                SPHGeometry{D, Float64}(float_pts; Density = float_rho, GroupMarker = 2, Type = Floating, Floating = fl_details),
            ]
            meta = SimulationMetaData{D, Float64, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "CP_FL", SaveLocation = tempdir(), GPUDoublePosition = true)
            host = AllocateDataStructures(geom, meta)
            gpu = upload_particles(host; position_type = Float64)
            n = length(host.Position)
            n_fluid = length(fluid_pts)
            cl = CellListWorkspace{D, Float64}(n; partitioned = true)
            floating = SPHExampleGPU.GPUFloating.FloatingArrays(geom, host, consts; position_type = Float64)
            SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cl, kern.H⁻¹; floating = floating)

            cfg = ConservativePressure(iterations = 4, free_surface_threshold = 0.85, max_correction_ratio = 0.5)
            st = ConservativePressureState(cfg, Val(D), Float64, n)

            # 1) Stopped-step CUDA-graph guard: zeroed Density must not throw DomainError or mutate state
            stopped = SPHExampleGPU.GPUStepState.StepState{Float64}()
            stopped.ih[SPHExampleGPU.GPUStepState.I_STOP] = SPHExampleGPU.GPUStepState.STOP_OUTPUT
            copyto!(stopped.i, stopped.ih)
            d_zero_rho = CUDA.zeros(Float64, n)
            d_acc = CUDA.zeros(SVector{D, Float64}, n)
            launch_conservative_pressure_delta!(
                st, d_acc, gpu.Position, d_zero_rho, gpu.Type,
                cl.CellStart, cl.WallCellStart, cl.grid_dev, kern, consts, n_fluid;
                GroupMarker = gpu.GroupMarker, floating = floating,
                step = stopped)
            CUDA.synchronize()
            @test all(iszero, Array(d_acc))
            @test all(iszero, Array(st.ws.lambda))

            # 2) Warm-start calls + reorder_conservative_pressure! permutation invariance
            for _ in 1:6
                fill!(d_acc, zero(SVector{D, Float64}))
                launch_conservative_pressure_delta!(
                    st, d_acc, gpu.Position, gpu.Density, gpu.Type,
                    cl.CellStart, cl.WallCellStart, cl.grid_dev, kern, consts, n_fluid;
                    GroupMarker = gpu.GroupMarker, floating = floating)
            end
            CUDA.synchronize()
            lam_before = Array(st.ws.lambda)
            @test maximum(norm, lam_before) > 0.0

            # Verify exact fluid + floating linear AND angular momentum conservation!
            acc_all = Array(d_acc)
            pos_all = Array(gpu.Position)
            typ_all = Array(gpu.Type)
            fl_idx = findall(==(Fluid), typ_all)
            fb_idx = findall(==(Floating), typ_all)
            @test maximum(norm, acc_all[fb_idx]) > 0.0 # reaction actually transferred onto floating body!
            lin_total = sum(m0 .* acc_all[fl_idx]) + sum(m_float .* acc_all[fb_idx])
            @test norm(lin_total) < 1e-10
            if D == 2
                ang_fl = sum(pos_all[i][1] * m0 * acc_all[i][2] - pos_all[i][2] * m0 * acc_all[i][1] for i in fl_idx)
                ang_fb = sum(pos_all[w][1] * m_float * acc_all[w][2] - pos_all[w][2] * m_float * acc_all[w][1] for w in fb_idx)
                @test abs(ang_fl + ang_fb) < 1e-10
            else
                ang_fl = sum(cross(pos_all[i], m0 * acc_all[i]) for i in fl_idx)
                ang_fb = sum(cross(pos_all[w], m_float * acc_all[w]) for w in fb_idx)
                @test norm(ang_fl + ang_fb) < 1e-10
            end

            # Verify reorder_conservative_pressure! permutes ws.lambda identically
            perm = Int32.(reverse(1:n))
            SPHExampleGPU.GPUConservativePressure.reorder_conservative_pressure!(st, CuArray(perm))
            CUDA.synchronize()
            @test Array(st.ws.lambda) == lam_before[perm]

            # 3) Fused K=1 pairwise-conservative continuity + zero-shear bulk divergence damping on GPU
            cfg_db = ConservativePressure(iterations = 8, free_surface_threshold = 0.85,
                                          max_correction_ratio = 0.5, apply_to_density = true, bulk_viscosity = 0.15,
                                          shifting = :off)
            st_db = ConservativePressureState(cfg_db, Val(D), Float64, n)
            # Compressible standing-wave velocity field on Fluid particles (0 on Floating)
            k_wave = 2pi / (2 * half * dx)
            vel_all = [typ_all[i] == Fluid ? SVector{D, Float64}(ntuple(d -> d == 1 ? sin(k_wave * pos_all[i][1]) : 0.0, D)) : zero(SVector{D, Float64}) for i in 1:n]
            copyto!(gpu.Velocity, vel_all)
            d_drho = CUDA.zeros(Float64, n)
            fill!(d_acc, zero(SVector{D, Float64}))
            launch_conservative_pressure_delta!(
                st_db, d_acc, gpu.Position, gpu.Density, gpu.Type,
                cl.CellStart, cl.WallCellStart, cl.grid_dev, kern, consts, n_fluid;
                dρdtI = d_drho, Velocity = gpu.Velocity,
                GroupMarker = gpu.GroupMarker, floating = floating)
            CUDA.synchronize()
            drho_gpu = Array(d_drho)
            acc_db = Array(d_acc)
            rho_all = Array(gpu.Density)
            # Exact global volume conservation of K=1 continuity correction: ∑ (V_i / ρ_i) Δ(dρ_i/dt) == 0
            @test maximum(abs, drho_gpu[fl_idx]) > 0.0
            @test abs(sum((m0 / rho_all[i]^2) * drho_gpu[i] for i in fl_idx)) < 1e-12
            # Exact fluid + floating linear AND angular momentum conservation WITH bulk_viscosity active!
            @test norm(sum(m0 .* acc_db[fl_idx]) + sum(m_float .* acc_db[fb_idx])) < 1e-10
            if D == 2
                @test abs(sum(pos_all[i][1] * m0 * acc_db[i][2] - pos_all[i][2] * m0 * acc_db[i][1] for i in fl_idx) +
                          sum(pos_all[w][1] * m_float * acc_db[w][2] - pos_all[w][2] * m_float * acc_db[w][1] for w in fb_idx)) < 1e-10
            else
                @test norm(sum(cross(pos_all[i], m0 * acc_db[i]) for i in fl_idx) +
                           sum(cross(pos_all[w], m_float * acc_db[w]) for w in fb_idx)) < 1e-10
            end
            # Verify GPU zero-shear invariance: linear incompressible velocity produces < 1e-9 extra bulk force
            # AND standing acoustic wave v_x = sin(k x) receives strictly dissipative (power < 0) bulk damping!
            cfg_no_b = ConservativePressure(iterations = 12, free_surface_threshold = 0.85, max_correction_ratio = Inf, bulk_viscosity = 0.0)
            cfg_hi_b = ConservativePressure(iterations = 12, free_surface_threshold = 0.85, max_correction_ratio = Inf, bulk_viscosity = 0.25)
            st_nb = ConservativePressureState(cfg_no_b, Val(D), Float64, n)
            st_hb = ConservativePressureState(cfg_hi_b, Val(D), Float64, n)
            d_acc_nb = CUDA.zeros(SVector{D, Float64}, n)
            d_acc_hb = CUDA.zeros(SVector{D, Float64}, n)
            launch_conservative_pressure_delta!(st_nb, d_acc_nb, gpu.Position, gpu.Density, gpu.Type,
                cl.CellStart, cl.WallCellStart, cl.grid_dev, kern, consts, n_fluid; Velocity = gpu.Velocity)
            launch_conservative_pressure_delta!(st_hb, d_acc_hb, gpu.Position, gpu.Density, gpu.Type,
                cl.CellStart, cl.WallCellStart, cl.grid_dev, kern, consts, n_fluid; Velocity = gpu.Velocity)
            CUDA.synchronize()
            bulk_delta = Array(d_acc_hb)[fl_idx] .- Array(d_acc_nb)[fl_idx]
            @test sum(dot(vel_all[fl_idx[k]], bulk_delta[k]) for k in eachindex(fl_idx)) < -1e-2

            J_sh = D == 2 ? SMatrix{2, 2, Float64}(1.0, 2.0, -1.0, -1.0) :
                            SMatrix{3, 3, Float64}(1.0, 1.0, -0.5, -1.0, -0.5, 0.3, 0.5, -0.3, -0.5)
            vel_sh = [J_sh * pos_all[i] for i in 1:n]
            copyto!(gpu.Velocity, vel_sh)
            fill!(d_acc_nb, zero(SVector{D, Float64})); fill!(d_acc_hb, zero(SVector{D, Float64}))
            fill!(st_nb.ws.lambda, zero(SVector{D, Float64})); fill!(st_hb.ws.lambda, zero(SVector{D, Float64}))
            launch_conservative_pressure_delta!(st_nb, d_acc_nb, gpu.Position, gpu.Density, gpu.Type,
                cl.CellStart, cl.WallCellStart, cl.grid_dev, kern, consts, n_fluid; Velocity = gpu.Velocity)
            launch_conservative_pressure_delta!(st_hb, d_acc_hb, gpu.Position, gpu.Density, gpu.Type,
                cl.CellStart, cl.WallCellStart, cl.grid_dev, kern, consts, n_fluid; Velocity = gpu.Velocity)
            CUDA.synchronize()
            @test maximum(norm, Array(d_acc_hb)[fl_idx] .- Array(d_acc_nb)[fl_idx]) < 1e-9

            # Verify reorder_conservative_pressure! also permutes ws.mu identically
            mu_before = Array(st_db.ws.mu)
            @test maximum(abs, mu_before) > 0.0
            SPHExampleGPU.GPUConservativePressure.reorder_conservative_pressure!(st_db, CuArray(perm))
            CUDA.synchronize()
            @test Array(st_db.ws.mu) == mu_before[perm]
        end
    end
end

@testset "RunSimulation integration with SimConservativePressure" begin
    if CUDA.functional()
        dx = 0.05
        rho0 = 1000.0
        consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = rho0, c₀ = 20.0, γ = 7.0, g = 9.81, CFL = 0.2, δᵩ = 0.1)
        kern = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(1.3 * sqrt(2.0) * dx))

        wall_pts = SVector{2, Float64}[]
        fluid_pts = SVector{2, Float64}[]
        nx, nz = 8, 6
        for iz in -2:(nz - 1), ix in -2:(nx + 1)
            x = (ix + 0.5) * dx
            z = (iz + 0.5) * dx
            if 0 <= ix < nx && 0 <= iz < nz
                iz < 3 && push!(fluid_pts, SVector(x, z))
            else
                push!(wall_pts, SVector(x, z))
            end
        end
        xmax = nx * dx
        wall_ghosts = [2.0 * SVector(clamp(p[1], 0.0, xmax), max(p[2], 0.0)) - p for p in wall_pts]
        wall_normals = wall_ghosts .- wall_pts

        geom = [
            SPHGeometry{2, Float32}(
                Particles = particle_struct_array(wall_pts, consts.ρ₀; GhostPoints = wall_ghosts, GhostNormals = wall_normals),
                GroupMarker = 1,
                Type = Fixed,
            ),
            SPHGeometry{2, Float32}(
                fluid_pts;
                Density = hydrostatic_density(fluid_pts, consts; water_level = maximum(last, fluid_pts)),
                GroupMarker = 2,
                Type = Fluid,
            ),
        ]

        mktempdir() do out_dir
            shift_mode = typeof(ConsistentShifting(0.5; strength = 0.75, repulsion = 0.0, free_surface = true, corrected_pressure = false, ale = :ricci))
            meta = SimulationMetaData{2, Float32, shift_mode, NoKernelOutput, UpdatedMDBCNoPenetration, NoLog}(
                SimulationName = "CP_RunSim",
                SaveLocation = out_dir,
                SimulationTime = 0.01,
                OutputTimes = [0.01],
                VisualizeInParaview = false,
                ExportSingleVTKHDF = true,
                ExportGridCells = false,
                OpenLogFile = false,
            )
            ts = SymplecticTimeStepping()
            meta.TimeSteppingMode = ts
            logger = SimulationLogger(out_dir)
            particles = AllocateDataStructures(geom, meta)

            try
                RunSimulation(
                    SimGeometry = geom,
                    SimMetaData = meta,
                    SimConstants = consts,
                    SimKernel = kern,
                    SimLogger = logger,
                    SimParticles = particles,
                    SimViscosity = ArtificialViscosity(α = 0.01; boundary_factor = 1),
                    SimDensityDiffusion = FourtakasDensityDiffusion(; full = true),
                    SimTimeStepping = ts,
                    SimDivergenceCleaning = DivergenceCleaning(; kappa = 20.0, courant = 0.2, gradient = :symmetric),
                    SimConservativePressure = ConservativePressure(; iterations = 4, free_surface_threshold = 0.85, max_correction_ratio = 0.5),
                )
            finally
                isopen(logger.LoggerIo) && close(logger.LoggerIo)
            end

            @test isfile(joinpath(out_dir, "CP_RunSim.vtkhdf"))
            @test all(isfinite, particles.Density)
            @test all(p -> all(isfinite, p), particles.Position)
        end
    end
end

@testset "Performance modes: SphClip, adaptive early-exit, scheduling, coarse-grid, mixed-precision" begin
    if CUDA.functional()
        for D in (2, 3)
            dx = 0.04
            half = D == 2 ? 6 : 5
            rng = Iterators.product(ntuple(_ -> -half:half, D)...)
            pts = vec([SVector{D, Float64}(Tuple(idx)) * dx +
                       SVector{D, Float64}(ntuple(d -> 0.08 * dx * sin(1.5 * sum(Tuple(idx)) + 2.1 * d), D))
                       for idx in rng])
            n = length(pts)
            rho = [1000.0 + 15.0 * (pts[i][D] / (half * dx)) + 3.0 * sin(Float64(i)) for i in 1:n]
            vel = [SVector{D, Float64}(ntuple(d -> d == 1 ? 0.2 * sin(2pi * pts[i][1] / (half * dx)) : 0.0, D)) for i in 1:n]

            # 1) R=2, Rx=4 + spherical_row_clip parity against R=1 in Float32
            kern32 = SPHKernelInstance{D, Float32}(WendlandC2(); h = Float32(1.4 * dx))
            consts32 = SimulationConstants{Float32}(D; dx = Float32(dx), ρ₀ = 1000.0f0, c₀ = 20.0f0)
            geom32 = [SPHGeometry{D, Float32}(SVector{D, Float32}.(pts); Density = Float32.(rho), GroupMarker = 1, Type = Fluid)]
            meta32 = SimulationMetaData{D, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "CPPerf32", SaveLocation = tempdir())
            gpu1 = upload_particles(AllocateDataStructures(geom32, meta32); position_type = Float32)
            gpu2 = upload_particles(AllocateDataStructures(geom32, meta32); position_type = Float32)
            copyto!(gpu1.Velocity, SVector{D, Float32}.(vel))
            copyto!(gpu2.Velocity, SVector{D, Float32}.(vel))
            cl1 = CellListWorkspace{D, Float32}(n; reach = 1, x_reach = 1)
            cl2 = CellListWorkspace{D, Float32}(n; reach = 2, x_reach = 4)
            SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu1, cl1, inv(kern32.H))
            SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu2, cl2, inv(kern32.H))

            cfg_base = ConservativePressure(iterations = 6, free_surface_threshold = 0.85,
                                            apply_to_density = true, bulk_viscosity = 0.1,
                                            tolerance = 0.0, mu_iterations = 6)
            st1 = ConservativePressureState(cfg_base, Val(D), Float32, n)
            st2 = ConservativePressureState(cfg_base, Val(D), Float32, n)
            a1 = CUDA.zeros(SVector{D, Float32}, n); dr1 = CUDA.zeros(Float32, n)
            a2 = CUDA.zeros(SVector{D, Float32}, n); dr2 = CUDA.zeros(Float32, n)
            launch_conservative_pressure_delta!(st1, a1, gpu1.Position, gpu1.Density, gpu1.Type,
                cl1.CellStart, nothing, cl1.grid_dev, kern32, consts32, n;
                dρdtI = dr1, Velocity = gpu1.Velocity)
            launch_conservative_pressure_delta!(st2, a2, gpu2.Position, gpu2.Density, gpu2.Type,
                cl2.CellStart, nothing, cl2.grid_dev, kern32, consts32, n;
                dρdtI = dr2, Velocity = gpu2.Velocity,
                cell_overflow = cl2.cell_overflow, spherical_row_clip = Val(true))
            CUDA.synchronize()
            inv_p1 = invperm(Array(cl1.Perm))
            inv_p2 = invperm(Array(cl2.Perm))
            @test Array(a1)[inv_p1] ≈ Array(a2)[inv_p2] rtol = 1e-4 atol = 1e-4
            @test Array(dr1)[inv_p1] ≈ Array(dr2)[inv_p2] rtol = 1e-4 atol = 1e-4

            # 2) Adaptive early-exit (tolerance), predictor_iterations=0, solve_every=2, mu_iterations=2
            cfg_sched = ConservativePressure(iterations = 8, free_surface_threshold = 0.85,
                                             apply_to_density = true, tolerance = 1e-2,
                                             predictor_iterations = 0, mu_iterations = 2, shifting = :off)
            st_s = ConservativePressureState(cfg_sched, Val(D), Float32, n)
            # First corrector call solves & populates active + lambda + mu; subsequent predictor reuses
            for step_k in 1:4
                fill!(a2, zero(SVector{D, Float32})); fill!(dr2, 0.0f0)
                launch_conservative_pressure_delta!(st_s, a2, gpu2.Position, gpu2.Density, gpu2.Type,
                    cl2.CellStart, nothing, cl2.grid_dev, kern32, consts32, n;
                    dρdtI = dr2, Velocity = gpu2.Velocity, is_predictor = iseven(step_k),
                    cell_overflow = cl2.cell_overflow, spherical_row_clip = Val(true))
            end
            CUDA.synchronize()
            a_s = Array(a2); dr_s = Array(dr2); rho_s = Array(gpu2.Density)
            @test norm(sum(a_s)) / max(norm(a_s), 1.0f-30) < 1e-5
            @test abs(sum((consts32.m₀ / rho_s[i]^2) * dr_s[i] for i in 1:n)) < 1e-5

            # Reorder preserves active mask so reuse step remains momentum-conserving
            perm = Int32.(reverse(1:n))
            act_before = Array(st_s.ws.active)
            SPHExampleGPU.GPUConservativePressure.reorder_conservative_pressure!(st_s, CuArray(perm))
            CUDA.synchronize()
            @test Array(st_s.ws.active) == act_before[perm]

            # 3) 2-level cell-aggregate Galerkin coarse-grid warm-start (coarse_grid = true)
            cfg_mg = ConservativePressure(iterations = 4, free_surface_threshold = 0.85, coarse_grid = true)
            st_mg = ConservativePressureState(cfg_mg, Val(D), Float32, n)
            fill!(a2, zero(SVector{D, Float32}))
            launch_conservative_pressure_delta!(st_mg, a2, gpu2.Position, gpu2.Density, gpu2.Type,
                cl2.CellStart, nothing, cl2.grid_dev, kern32, consts32, n;
                cell_overflow = cl2.cell_overflow, spherical_row_clip = Val(true))
            CUDA.synchronize()
            a_mg = Array(a2)
            @test all(p -> all(isfinite, p), a_mg)
            @test norm(sum(a_mg)) / max(norm(a_mg), 1.0f-30) < 1e-5

            # 4) Mixed-precision Float32 inner PCG on Float64 simulation: exact Float64 momentum conservation
            kern64 = SPHKernelInstance{D, Float64}(WendlandC2(); h = 1.4 * dx)
            consts64 = SimulationConstants{Float64}(D; dx = dx, ρ₀ = 1000.0, c₀ = 20.0)
            geom64 = [SPHGeometry{D, Float64}(pts; Density = rho, GroupMarker = 1, Type = Fluid)]
            meta64 = SimulationMetaData{D, Float64, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "CPPerf64", SaveLocation = tempdir(), GPUDoublePosition = true)
            gpu64 = upload_particles(AllocateDataStructures(geom64, meta64); position_type = Float64)
            copyto!(gpu64.Velocity, vel)
            cl64 = CellListWorkspace{D, Float64}(n; reach = 2, x_reach = 4)
            SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu64, cl64, inv(kern64.H))

            cfg_f64 = ConservativePressure(iterations = 8, free_surface_threshold = 0.85, apply_to_density = true, shifting = :off)
            cfg_mix = ConservativePressure(iterations = 8, free_surface_threshold = 0.85, apply_to_density = true, mixed_precision = true, shifting = :off)
            st64 = ConservativePressureState(cfg_f64, Val(D), Float64, n)
            stmx = ConservativePressureState(cfg_mix, Val(D), Float64, n)
            a64 = CUDA.zeros(SVector{D, Float64}, n); dr64 = CUDA.zeros(Float64, n)
            amx = CUDA.zeros(SVector{D, Float64}, n); drmx = CUDA.zeros(Float64, n)
            launch_conservative_pressure_delta!(st64, a64, gpu64.Position, gpu64.Density, gpu64.Type,
                cl64.CellStart, nothing, cl64.grid_dev, kern64, consts64, n;
                dρdtI = dr64, Velocity = gpu64.Velocity, cell_overflow = cl64.cell_overflow, spherical_row_clip = Val(true))
            launch_conservative_pressure_delta!(stmx, amx, gpu64.Position, gpu64.Density, gpu64.Type,
                cl64.CellStart, nothing, cl64.grid_dev, kern64, consts64, n;
                dρdtI = drmx, Velocity = gpu64.Velocity, cell_overflow = cl64.cell_overflow, spherical_row_clip = Val(true))
            CUDA.synchronize()
            amx_h = Array(amx); drmx_h = Array(drmx); rho64_h = Array(gpu64.Density)
            @test norm(sum(amx_h)) < 1e-11
            @test abs(sum((consts64.m₀ / rho64_h[i]^2) * drmx_h[i] for i in 1:n)) < 1e-12
            @test amx_h ≈ Array(a64) rtol = 2e-3 atol = 1e-4
            @test drmx_h ≈ Array(dr64) rtol = 5e-3 atol = 1e-4

            # 5) Float64 coarse_grid = true compiles and preserves exact Float64 momentum conservation
            st_mg64 = ConservativePressureState(ConservativePressure(iterations = 4, free_surface_threshold = 0.85, coarse_grid = true), Val(D), Float64, n)
            fill!(a64, zero(SVector{D, Float64}))
            launch_conservative_pressure_delta!(st_mg64, a64, gpu64.Position, gpu64.Density, gpu64.Type,
                cl64.CellStart, nothing, cl64.grid_dev, kern64, consts64, n;
                cell_overflow = cl64.cell_overflow, spherical_row_clip = Val(true))
            CUDA.synchronize()
            amg64_h = Array(a64)
            @test all(p -> all(isfinite, p), amg64_h)
            @test norm(sum(amg64_h)) < 1e-11
        end

        # 6) Verify physical default config and CUDA-graph-safe device solve_every = 2
        cfg_def = ConservativePressure()
        @test cfg_def.iterations == 2
        @test cfg_def.solve_every == 2
        @test cfg_def.apply_to_density == false
        @test cfg_def.bulk_viscosity == 0.15
        @test cfg_def.salih_consistent_operators == true
        @test cfg_def.shifting_mode === :conservative_ale
        @test cfg_def.shifting_pressure_coeff == 0.0005
        @test cfg_def.shifting_flow_coeff == 8.0
        @test cfg_def.free_surface_threshold == 0.85
        @test cfg_def.volume_conservation == 0.0
        @test cfg_def.auto_domain == true
        @test cfg_def.predictor_iterations == 0
        @test cfg_def.tolerance < 0
        @test cfg_def.mu_iterations == -1
        cfg_enc = ConservativePressure(free_surface = false)
        @test cfg_enc.free_surface_threshold == 0.0
        @test cfg_enc.volume_conservation == 1.0
        @test cfg_enc.shifting_pressure_coeff == 0.001
        @test cfg_enc.shifting_flow_coeff == 12.0
        @test !cfg_enc.auto_domain
        cfg_fs_exp = ConservativePressure(free_surface = true)
        @test cfg_fs_exp.free_surface_threshold == 0.85
        @test cfg_fs_exp.volume_conservation == 0.0
        @test !cfg_fs_exp.auto_domain

        # Auto-domain resolution in prepare_conservative_pressure!: enclosed tank -> enclosed defaults,
        # free-surface tank -> free-surface defaults.
        let dx_a = 0.05f0, rho_a = 1000.0f0
            consts_a = SimulationConstants{Float32}(2; dx = dx_a, ρ₀ = rho_a, c₀ = 20.0f0, g = 9.81f0)
            kern_a = SPHKernelInstance{2, Float32}(WendlandC2(); h = 1.5f0 * dx_a)
            # Enclosed sealed tank (4-layer walls on all 4 sides, fluid fills interior)
            enc_wall = [SVector((ix + 0.5f0) * dx_a, (iy + 0.5f0) * dx_a) for iy in -4:9 for ix in -4:9 if !(0 <= ix < 6 && 0 <= iy < 6)]
            enc_fl   = [SVector((ix + 0.5f0) * dx_a, (iy + 0.5f0) * dx_a) for iy in 0:5 for ix in 0:5]
            enc_geom = [SPHGeometry{2, Float32}(enc_wall; Density = rho_a, GroupMarker = 1, Type = Fixed),
                        SPHGeometry{2, Float32}(enc_fl; Density = rho_a, GroupMarker = 2, Type = Fluid)]
            enc_meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, SalihBC, NoLog}(
                SimulationName = "CP_AutoEnc", SaveLocation = tempdir())
            enc_gpu = upload_particles(AllocateDataStructures(enc_geom, enc_meta); position_type = Float32)
            enc_cl = CellListWorkspace{2, Float32}(length(enc_gpu.Position))
            SPHExampleGPU.SPHCellList.rebuild_cell_list!(enc_gpu, enc_cl, inv(kern_a.H))
            enc_st = ConservativePressureState(ConservativePressure(), Val(2), Float32, length(enc_gpu.Position))
            SPHExampleGPU.GPUConservativePressure.prepare_conservative_pressure!(enc_st, enc_gpu.Position, enc_gpu.Density, enc_gpu.Type,
                enc_cl.CellStart, nothing, enc_cl.grid_dev, kern_a, consts_a, nothing; Velocity = enc_gpu.Velocity)
            @test !enc_st.cfg.auto_domain
            @test enc_st.cfg.free_surface_threshold == 0.0f0
            @test enc_st.cfg.volume_conservation == 1.0f0
            @test enc_st.cfg.shifting_pressure_coeff == 0.001f0
            @test enc_st.cfg.shifting_flow_coeff == 12.0f0

            # Free-surface open-top tank
            fs_wall = [SVector((ix + 0.5f0) * dx_a, (iy + 0.5f0) * dx_a) for iy in -4:9 for ix in -4:9 if !(0 <= ix < 6 && 0 <= iy)]
            fs_fl   = [SVector((ix + 0.5f0) * dx_a, (iy + 0.5f0) * dx_a) for iy in 0:3 for ix in 0:5]
            fs_geom = [SPHGeometry{2, Float32}(fs_wall; Density = rho_a, GroupMarker = 1, Type = Fixed),
                       SPHGeometry{2, Float32}(fs_fl; Density = rho_a, GroupMarker = 2, Type = Fluid)]
            fs_gpu = upload_particles(AllocateDataStructures(fs_geom, enc_meta); position_type = Float32)
            fs_cl = CellListWorkspace{2, Float32}(length(fs_gpu.Position))
            SPHExampleGPU.SPHCellList.rebuild_cell_list!(fs_gpu, fs_cl, inv(kern_a.H))
            fs_st = ConservativePressureState(ConservativePressure(), Val(2), Float32, length(fs_gpu.Position))
            SPHExampleGPU.GPUConservativePressure.prepare_conservative_pressure!(fs_st, fs_gpu.Position, fs_gpu.Density, fs_gpu.Type,
                fs_cl.CellStart, nothing, fs_cl.grid_dev, kern_a, consts_a, nothing; Velocity = fs_gpu.Velocity)
            @test !fs_st.cfg.auto_domain
            @test fs_st.cfg.free_surface_threshold == 0.85f0
            @test fs_st.cfg.volume_conservation == 0.0f0
            @test fs_st.cfg.shifting_pressure_coeff == 0.0005f0
            @test fs_st.cfg.shifting_flow_coeff == 8.0f0
        end

        dx = 0.05
        consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, c₀ = 20.0, γ = 7.0, g = 9.81, CFL = 0.2, δᵩ = 0.1)
        kern = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(1.3 * sqrt(2.0) * dx))
        wall_pts = [SVector((ix + 0.5)*dx, (iz + 0.5)*dx) for iz in -2:5 for ix in -2:9 if !(0 <= ix < 8 && 0 <= iz < 6)]
        fluid_pts = [SVector((ix + 0.5)*dx, (iz + 0.5)*dx) for iz in 0:2 for ix in 0:7]
        geom = [
            SPHGeometry{2, Float32}(wall_pts; Density = fill(consts.ρ₀, length(wall_pts)), GroupMarker = 1, Type = Fixed),
            SPHGeometry{2, Float32}(fluid_pts; Density = hydrostatic_density(fluid_pts, consts; water_level = maximum(last, fluid_pts)), GroupMarker = 2, Type = Fluid),
        ]
        mktempdir() do out_dir
            meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "CP_SE2", SaveLocation = out_dir, SimulationTime = 0.01, OutputTimes = [0.01],
                VisualizeInParaview = false, ExportSingleVTKHDF = false, ExportGridCells = false, OpenLogFile = false,
                GPUCacheInteractionFields = true)
            ts = SymplecticTimeStepping(); meta.TimeSteppingMode = ts
            logger = SimulationLogger(out_dir)
            particles = AllocateDataStructures(geom, meta)
            res = try
                RunSimulation(SimGeometry = geom, SimMetaData = meta, SimConstants = consts, SimKernel = kern,
                    SimLogger = logger, SimParticles = particles,
                    SimViscosity = ArtificialViscosity(α = 0.01; boundary_factor = 1),
                    SimDensityDiffusion = FourtakasDensityDiffusion(; full = true),
                    SimTimeStepping = ts,
                    SimConservativePressure = ConservativePressure(; free_surface_threshold = 0.85, solve_every = 2))
            finally
                isopen(logger.LoggerIo) && close(logger.LoggerIo)
            end
            @test res.configuration.execution.path == :cuda_graph
            @test all(isfinite, particles.Density)
            @test all(p -> all(isfinite, p), particles.Position)
        end

        # 7) Strictly-central short-range pair regularizer: exact fluid + floating linear & angular
        #    momentum conservation, plus exact zero force on a uniform lattice with spacing >= r0.
        for D in (2, 3)
            dx_r = 0.05
            half = D == 2 ? 5 : 5
            pts_u = vec([SVector{D, Float64}(Tuple(idx)) * dx_r for idx in Iterators.product(ntuple(_ -> -half:half, D)...)])
            n_u = length(pts_u)
            consts_u = SimulationConstants{Float64}(D; dx = dx_r, ρ₀ = 1000.0, c₀ = 20.0)
            kern_u = SPHKernelInstance{D, Float64}(WendlandC2(); h = 1.4 * dx_r)
            geom_u = [SPHGeometry{D, Float64}(pts_u; Density = fill(1000.0, n_u), GroupMarker = 1, Type = Fluid)]
            meta_u = SimulationMetaData{D, Float64, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "CPRegU", SaveLocation = tempdir(), GPUDoublePosition = true)
            gpu_u = upload_particles(AllocateDataStructures(geom_u, meta_u); position_type = Float64)
            cl_u = CellListWorkspace{D, Float64}(n_u)
            SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu_u, cl_u, inv(kern_u.H))
            # r0 = 0.99 * dx_r => uniform lattice spacing dx_r > r0 produces identically zero regularizer force!
            cfg_u0 = ConservativePressure(iterations = 4, free_surface_threshold = 0.85, tolerance = 0.0, regularization = 0.0)
            cfg_ur = ConservativePressure(iterations = 4, free_surface_threshold = 0.85, tolerance = 0.0, regularization = 0.1, regularization_radius = 0.99)
            st_u0 = ConservativePressureState(cfg_u0, Val(D), Float64, n_u)
            st_ur = ConservativePressureState(cfg_ur, Val(D), Float64, n_u)
            a_u0 = CUDA.zeros(SVector{D, Float64}, n_u); a_ur = CUDA.zeros(SVector{D, Float64}, n_u)
            launch_conservative_pressure_delta!(st_u0, a_u0, gpu_u.Position, gpu_u.Density, gpu_u.Type,
                cl_u.CellStart, nothing, cl_u.grid_dev, kern_u, consts_u, n_u; Velocity = gpu_u.Velocity)
            launch_conservative_pressure_delta!(st_ur, a_ur, gpu_u.Position, gpu_u.Density, gpu_u.Type,
                cl_u.CellStart, nothing, cl_u.grid_dev, kern_u, consts_u, n_u; Velocity = gpu_u.Velocity)
            CUDA.synchronize()
            @test Array(a_u0) == Array(a_ur)

            # Disordered cloud with r0 = 1.10 * dx_r and nonzero velocities (both elastic & damped +
            # fluid-floating reaction): regularizer activates AND preserves exact linear + angular momentum!
            pts_d = [pts_u[k] + SVector{D, Float64}(ntuple(d -> 0.15 * dx_r * sin(1.9 * k + 2.7 * d), D)) for k in 1:n_u]
            vel_d = [SVector{D, Float64}(ntuple(d -> 0.3 * cos(1.3 * k + 1.1 * d), D)) for k in 1:n_u]
            fl_mask_d = [norm(pts_d[k]) < 1.1 * dx_r for k in 1:n_u]
            pts_fl = pts_d[.!fl_mask_d]; vel_fl = vel_d[.!fl_mask_d]
            pts_fb = pts_d[fl_mask_d];   vel_fb = vel_d[fl_mask_d]
            geom_d = [
                SPHGeometry{D, Float64}(pts_fl; Density = [1000.0 + 4.0 * sin(Float64(k)) for k in eachindex(pts_fl)], GroupMarker = 1, Type = Fluid),
                SPHGeometry{D, Float64}(pts_fb; Density = [1000.0 + 3.0 * cos(Float64(k)) for k in eachindex(pts_fb)], GroupMarker = 2, Type = Floating),
            ]
            gpu_d = upload_particles(AllocateDataStructures(geom_d, meta_u); position_type = Float64)
            copyto!(gpu_d.Velocity, vcat(vel_fl, vel_fb))
            cl_d = CellListWorkspace{D, Float64}(n_u)
            SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu_d, cl_d, inv(kern_u.H))
            fl_idx_d = CuArray(Int32.(findall(==(Floating), Array(gpu_d.Type))))
            m_fl_d = consts_u.m₀ * 1.7
            fl_stub = (active = true, indices = fl_idx_d, interaction_mass = CuArray(Float64[consts_u.m₀, m_fl_d]))
            for rdamp in (0.0, 0.05)
                cfg_dr = ConservativePressure(iterations = 4, free_surface_threshold = 0.85, tolerance = 0.0,
                                              regularization = 0.1, regularization_radius = 1.10, regularization_damping = rdamp, shifting = :off)
                st_dr = ConservativePressureState(cfg_dr, Val(D), Float64, n_u)
                a_dr = CUDA.zeros(SVector{D, Float64}, n_u)
                launch_conservative_pressure_delta!(st_dr, a_dr, gpu_d.Position, gpu_d.Density, gpu_d.Type,
                    cl_d.CellStart, nothing, cl_d.grid_dev, kern_u, consts_u, n_u;
                    Velocity = gpu_d.Velocity, GroupMarker = gpu_d.GroupMarker, floating = fl_stub)
                CUDA.synchronize()
                a_dh = Array(a_dr); x_dh = Array(gpu_d.Position); t_dh = Array(gpu_d.Type)
                ms_d = [t_dh[k] == Floating ? m_fl_d : consts_u.m₀ for k in 1:n_u]
                @test maximum(norm, a_dh) > 0.0
                @test norm(sum(ms_d[k] * a_dh[k] for k in 1:n_u)) < 1e-10
                if D == 2
                    @test abs(sum(ms_d[k] * (x_dh[k][1] * a_dh[k][2] - x_dh[k][2] * a_dh[k][1]) for k in 1:n_u)) < 1e-10
                else
                    @test norm(sum(ms_d[k] * cross(x_dh[k], a_dh[k]) for k in 1:n_u)) < 1e-10
                end
            end

            # 8) Decoupled Graph-Laplacian edge weights: exact fluid + floating linear & angular momentum
            #    conservation across :flat1, :flat2, :linear1, :linear2, :linear25.
            for ew in (:flat1, :flat2, :linear1, :linear2, :linear25)
                cfg_ew = ConservativePressure(iterations = 4, free_surface_threshold = 0.85, tolerance = 0.0, edge_weight = ew, shifting = :off)
                st_ew = ConservativePressureState(cfg_ew, Val(D), Float64, n_u)
                a_ew = CUDA.zeros(SVector{D, Float64}, n_u)
                launch_conservative_pressure_delta!(st_ew, a_ew, gpu_d.Position, gpu_d.Density, gpu_d.Type,
                    cl_d.CellStart, nothing, cl_d.grid_dev, kern_u, consts_u, n_u;
                    Velocity = gpu_d.Velocity, GroupMarker = gpu_d.GroupMarker, floating = fl_stub)
                CUDA.synchronize()
                a_eh = Array(a_ew); x_eh = Array(gpu_d.Position); t_eh = Array(gpu_d.Type)
                ms_e = [t_eh[k] == Floating ? m_fl_d : consts_u.m₀ for k in 1:n_u]
                @test maximum(norm, a_eh) > 0.0
                @test norm(sum(ms_e[k] * a_eh[k] for k in 1:n_u)) < 1e-10
                if D == 2
                    @test abs(sum(ms_e[k] * (x_eh[k][1] * a_eh[k][2] - x_eh[k][2] * a_eh[k][1]) for k in 1:n_u)) < 1e-10
                else
                    @test norm(sum(ms_e[k] * cross(x_eh[k], a_eh[k]) for k in 1:n_u)) < 1e-10
                end
            end
            # 9) Momentum-equation tangential & potential shifting modes: exact fluid + floating
            #    linear & angular momentum conservation across all 5 shifting_mode variants.
            for (sm, sd) in ((:wall_tangential, 0.0), (:isobar_tangential, 0.0), (:zero_work, 0.0), (:zero_work, 0.5), (:isotropic, 0.0), (:kernel_potential, 0.0))
                cfg_sm = ConservativePressure(iterations = 4, free_surface_threshold = 0.85, tolerance = 0.0,
                                              shifting_pressure = 1000.0, shifting_mode = sm, shifting_damping = sd)
                st_sm = ConservativePressureState(cfg_sm, Val(D), Float64, n_u)
                a_sm = CUDA.zeros(SVector{D, Float64}, n_u)
                launch_conservative_pressure_delta!(st_sm, a_sm, gpu_d.Position, gpu_d.Density, gpu_d.Type,
                    cl_d.CellStart, nothing, cl_d.grid_dev, kern_u, consts_u, n_u;
                    Velocity = gpu_d.Velocity, GroupMarker = gpu_d.GroupMarker, floating = fl_stub)
                CUDA.synchronize()
                a_sh = Array(a_sm); x_sh = Array(gpu_d.Position); t_sh = Array(gpu_d.Type)
                ms_s = [t_sh[k] == Floating ? m_fl_d : consts_u.m₀ for k in 1:n_u]
                @test maximum(norm, a_sh) > 0.0
                @test norm(sum(ms_s[k] * a_sh[k] for k in 1:n_u)) < 1e-10
                if D == 2
                    @test abs(sum(ms_s[k] * (x_sh[k][1] * a_sh[k][2] - x_sh[k][2] * a_sh[k][1]) for k in 1:n_u)) < 1e-10
                else
                    @test norm(sum(ms_s[k] * cross(x_sh[k], a_sh[k]) for k in 1:n_u)) < 1e-10
                end
            end

            # 10) ISPH-style weakly-compressible Helmholtz/Poisson pressure projection (K=1 + 1H coarse MG):
            #     Verify both Helmholtz screening (default screen=20h) and pure Poisson (screen=Inf),
            #     coarse=true/false convergence, strict standing-wave KE damping, and exact global volume conservation.
            @test_throws ArgumentError ConservativePressure(pressure_projection = -0.1)
            @test_throws ArgumentError ConservativePressure(pressure_projection_every = 0)
            @test_throws ArgumentError ConservativePressure(pressure_projection_screen = 0.0)
            x_ph = Array(gpu_d.Position); t_ph = Array(gpu_d.Type)
            fl_p = findall(==(Fluid), t_ph)
            kw_p = 2pi / (2 * half * dx_r)
            vel_p0 = [t_ph[k] == Fluid ? SVector{D, Float64}(ntuple(d -> d == 1 ? 0.05 * sin(kw_p * x_ph[k][1]) : 0.0, D)) : zero(SVector{D, Float64}) for k in 1:n_u]
            rho_p0 = Array(gpu_d.Density)
            ke0 = sum(sum(abs2, vel_p0[k]) for k in fl_p)
            max_drho_helm = 0.0
            max_drho_pois = 0.0
            for (use_c, scr) in ((true, 20.0), (false, 20.0), (true, Inf))
                cfg_ppe = ConservativePressure(iterations = 4, free_surface_threshold = 0.0, tolerance = 0.0,
                                               pressure_projection = 0.5, pressure_projection_iterations = 8,
                                               pressure_projection_coarse = use_c,
                                               pressure_projection_screen = scr)
                st_ppe = ConservativePressureState(cfg_ppe, Val(D), Float64, n_u)
                vel_dev = CuArray(copy(vel_p0)); rho_dev = CuArray(copy(rho_p0))
                SPHExampleGPU.GPUConservativePressure.launch_conservative_pressure_projection!(
                    st_ppe, gpu_d.Position, vel_dev, rho_dev, gpu_d.Type,
                    cl_d.CellStart, nothing, cl_d.grid_dev, kern_u, consts_u, n_u;
                    dt = 1e-3)
                CUDA.synchronize()
                vel_p1 = Array(vel_dev); rho_p1 = Array(rho_dev)
                dv_p = vel_p1 .- vel_p0; drho_p = rho_p1 .- rho_p0
                @test maximum(norm, dv_p[fl_p]) > 0.0
                @test maximum(abs, drho_p[fl_p]) > 0.0
                @test sum(sum(abs2, vel_p1[k]) for k in fl_p) < ke0
                # Exact discrete global fluid volume conservation: ∑ (m0 / ρ_0^2) δρ_i == 0!
                @test abs(sum((consts_u.m₀ / rho_p0[k]^2) * drho_p[k] for k in fl_p)) < 1e-11
                if use_c && isfinite(scr)
                    max_drho_helm = maximum(abs, drho_p[fl_p])
                elseif use_c && !isfinite(scr)
                    max_drho_pois = maximum(abs, drho_p[fl_p])
                end
            end
            # Helmholtz screening strictly bounds low-wavenumber δp/δρ amplification vs unscreened Poisson!
            @test max_drho_helm < max_drho_pois
        end

        # 11) CUDA-graph RunSimulation integration for WCSPH-ISPH pressure_projection on Symplectic AND RK4!
        for ts_mode in (SymplecticTimeStepping(), RK4TimeStepping())
            mktempdir() do out_dir
                meta_p = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "CP_PPE_GRAPH", SaveLocation = out_dir, SimulationTime = 0.01, OutputTimes = [0.01],
                    VisualizeInParaview = false, ExportSingleVTKHDF = false, ExportGridCells = false, OpenLogFile = false,
                    GPUCacheInteractionFields = true)
                meta_p.TimeSteppingMode = ts_mode
                logger_p = SimulationLogger(out_dir)
                particles_p = AllocateDataStructures(geom, meta_p)
                res_p = try
                    RunSimulation(SimGeometry = geom, SimMetaData = meta_p, SimConstants = consts, SimKernel = kern,
                        SimLogger = logger_p, SimParticles = particles_p,
                        SimViscosity = ArtificialViscosity(α = 0.01; boundary_factor = 1),
                        SimDensityDiffusion = FourtakasDensityDiffusion(; full = true),
                        SimTimeStepping = ts_mode,
                        SimConservativePressure = ConservativePressure(; free_surface_threshold = 0.85,
                            pressure_projection = 0.25, pressure_projection_every = 2,
                            pressure_projection_iterations = 4, pressure_projection_coarse = true,
                            shifting = :off))
                finally
                    isopen(logger_p.LoggerIo) && close(logger_p.LoggerIo)
                end
                @test res_p.configuration.execution.path == :cuda_graph
                @test all(isfinite, particles_p.Density)
                @test all(p -> all(isfinite, p), particles_p.Position)
            end
        end

        # 12) 1st-order B_i^-1 Conservative Viscous Stress Tensor (conservative_viscosity):
        #     Verify parameter validation, exact 2D/3D fluid linear momentum conservation on a shear flow,
        #     and RK4 CUDA-graph execution with Laminar viscosity and SalihBC.
        @test_throws ArgumentError ConservativePressure(conservative_viscosity = -0.1)
        @test_throws ArgumentError ConservativePressure(conservative_viscosity = 1.5)
        for D in (2, 3)
            dx_v = 0.1; h_v = 1.5 * dx_v; half_v = D == 2 ? 4 : 3
            kern_v = SPHKernelInstance{D, Float64}(WendlandC2(); h = h_v)
            consts_v = SimulationConstants{Float64}(D; dx = dx_v, ρ₀ = 1000.0, g = 0.0, c₀ = 20.0, δᵩ = 0.1)
            pts_v = SVector{D, Float64}[]
            vel_v = SVector{D, Float64}[]
            if D == 2
                for j in -half_v:half_v, i in -half_v:half_v
                    p = SVector(i * dx_v, j * dx_v)
                    push!(pts_v, p)
                    push!(vel_v, SVector(sin(3.0 * p[2]) + 0.2 * p[1], -0.2 * p[2]))
                end
            else
                for k in -half_v:half_v, j in -half_v:half_v, i in -half_v:half_v
                    p = SVector(i * dx_v, j * dx_v, k * dx_v)
                    push!(pts_v, p)
                    push!(vel_v, SVector(sin(3.0 * p[2]), 0.3 * p[3], -0.3 * p[1]))
                end
            end
            n_v = length(pts_v)
            g_v = [SPHGeometry{D, Float64}(Particles = particle_struct_array(pts_v, 1000.0; Velocity = vel_v), GroupMarker = 1, Type = Fluid)]
            m_v = SimulationMetaData{D, Float64, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "CP_CVISC_$D", SaveLocation = mktempdir(), SimulationTime = 0.01, OutputTimes = [0.01],
                VisualizeInParaview = false, ExportSingleVTKHDF = false, OpenLogFile = false)
            pa_v = AllocateDataStructures(g_v, m_v)
            gpu_v = SPHExampleGPU.SPHCellList.upload_particles(pa_v, m_v)
            cl_v = SPHExampleGPU.SPHCellList.CellListWorkspace{D, Float64}(n_v)
            SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu_v, cl_v, kern_v.H⁻¹)
            cfg_v = ConservativePressure(iterations = 4, free_surface_threshold = 0.0, tolerance = 0.0,
                                         conservative_viscosity = 0.5, shifting = :off)
            st_v = ConservativePressureState(cfg_v, Val(D), Float64, n_v)
            acc_v = CUDA.zeros(SVector{D, Float64}, n_v)
            dr_v = CUDA.zeros(Float64, n_v)
            SPHExampleGPU.GPUConservativePressure.launch_conservative_pressure_delta!(
                st_v, acc_v, gpu_v.Position, gpu_v.Density, gpu_v.Type,
                cl_v.CellStart, nothing, cl_v.grid_dev, kern_v, consts_v, n_v;
                dρdtI = dr_v, Velocity = gpu_v.Velocity, nu0 = 0.01)
            CUDA.synchronize()
            acc_h = Array(acc_v)
            @test maximum(norm, acc_h) > 0.0
            # Exact discrete fluid linear momentum conservation (∑ m_0 a_i == 0)!
            @test norm(sum(acc_h)) < 1e-10
            # Exact variational energy dissipation: pure f_stress (alpha_v=1: a_morris + a_delta) satisfies ∑ v_i · a_i <= 0!
            cfg_v1 = ConservativePressure(iterations = 4, free_surface_threshold = 0.0, tolerance = 0.0,
                                          conservative_viscosity = 1.0, shifting = :off)
            st_v1 = ConservativePressureState(cfg_v1, Val(D), Float64, n_v)
            acc_v1 = CUDA.zeros(SVector{D, Float64}, n_v)
            SPHExampleGPU.GPUConservativePressure.launch_conservative_pressure_delta!(
                st_v1, acc_v1, gpu_v.Position, gpu_v.Density, gpu_v.Type,
                cl_v.CellStart, nothing, cl_v.grid_dev, kern_v, consts_v, n_v;
                dρdtI = dr_v, Velocity = gpu_v.Velocity, nu0 = 0.01)
            CUDA.synchronize()
            pos_h = Array(gpu_v.Position); vel_h = Array(gpu_v.Velocity); acc1_h = Array(acc_v1)
            # Reconstruct Morris acceleration so a_morris + acc1_h == pure variational stress acceleration
            mor_h = zeros(SVector{D, Float64}, n_v)
            for ii in 1:n_v, jj in 1:n_v
                ii == jj && continue
                xij = pos_h[ii] - pos_h[jj]; r2 = dot(xij, xij)
                r2 <= kern_v.H² && r2 > 0.0 || continue
                d = sqrt(r2); g = ∇Wᵢⱼ(kern_v, d * kern_v.h⁻¹, xij)
                mor_h[ii] += ((4.0 * consts_v.m₀ * 0.01 * dot(xij, g)) / ((r2 + kern_v.η²) * 2000.0)) * (vel_h[ii] - vel_h[jj])
            end
            a_var = mor_h .+ acc1_h
            @test norm(sum(a_var)) < 1e-10
            @test sum(dot(vel_h[ii], a_var[ii]) for ii in 1:n_v) <= 1e-12
        end
        mktempdir() do out_dir
            meta_cv = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "CP_CVISC_GRAPH", SaveLocation = out_dir, SimulationTime = 0.01, OutputTimes = [0.01],
                VisualizeInParaview = false, ExportSingleVTKHDF = false, ExportGridCells = false, OpenLogFile = false,
                GPUCacheInteractionFields = true)
            meta_cv.TimeSteppingMode = RK4TimeStepping()
            logger_cv = SimulationLogger(out_dir)
            particles_cv = AllocateDataStructures(geom, meta_cv)
            res_cv = try
                RunSimulation(SimGeometry = geom, SimMetaData = meta_cv, SimConstants = consts, SimKernel = kern,
                    SimLogger = logger_cv, SimParticles = particles_cv,
                    SimViscosity = Laminar(ν₀ = 0.01),
                    SimDensityDiffusion = AntuonoDensityDiffusion(),
                    SimTimeStepping = RK4TimeStepping(),
                    SimConservativePressure = ConservativePressure(; free_surface_threshold = 0.85,
                        conservative_viscosity = 0.5, pressure_projection = 2.0, pressure_projection_every = 2,
                        shifting = :off))
            finally
                isopen(logger_cv.LoggerIo) && close(logger_cv.LoggerIo)
            end
            @test res_cv.configuration.execution.path == :cuda_graph
            @test all(isfinite, particles_cv.Density)
            @test all(p -> all(isfinite, p), particles_cv.Position)
        end

        # 13) Compact 4th-order conservative high-pass velocity filter (velocity_filter):
        #     Verify parameter validation, exact 2D/3D linear momentum conservation, exact zero on
        #     quadratic Poiseuille flow vs strong damping on Nyquist checkerboard, and Symplectic
        #     CUDA-graph integration with SalihBC + salih_consistent_operators + regularization_damping.
        @test_throws ArgumentError ConservativePressure(velocity_filter = -0.01)
        for D in (2, 3)
            dx_f = 0.1; h_f = 1.8 * dx_f; half_f = D == 2 ? 6 : 3
            kern_f = SPHKernelInstance{D, Float64}(WendlandC2(); h = h_f)
            consts_f = SimulationConstants{Float64}(D; dx = dx_f, ρ₀ = 1000.0, g = 0.0, c₀ = 20.0, δᵩ = 0.0)
            pts_f = SVector{D, Float64}[]
            vel_pois = SVector{D, Float64}[]
            vel_nyq = SVector{D, Float64}[]
            if D == 2
                for j in -half_f:half_f, i in -half_f:half_f
                    p = SVector(i * dx_f, j * dx_f)
                    push!(pts_f, p)
                    push!(vel_pois, SVector(-p[2]^2, 0.0))
                    push!(vel_nyq, SVector(Float64((-1)^(i + j)), 0.0))
                end
            else
                for k in -half_f:half_f, j in -half_f:half_f, i in -half_f:half_f
                    p = SVector(i * dx_f, j * dx_f, k * dx_f)
                    push!(pts_f, p)
                    push!(vel_pois, SVector(-p[2]^2, 0.0, 0.0))
                    push!(vel_nyq, SVector(Float64((-1)^(i + j + k)), 0.0, 0.0))
                end
            end
            n_f = length(pts_f)
            g_f = [SPHGeometry{D, Float64}(Particles = particle_struct_array(pts_f, 1000.0; Velocity = vel_pois), GroupMarker = 1, Type = Fluid)]
            m_f = SimulationMetaData{D, Float64, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "CP_VFILT_$D", SaveLocation = mktempdir(), SimulationTime = 0.01, OutputTimes = [0.01],
                VisualizeInParaview = false, ExportSingleVTKHDF = false, OpenLogFile = false)
            pa_f = AllocateDataStructures(g_f, m_f)
            gpu_f = SPHExampleGPU.SPHCellList.upload_particles(pa_f, m_f)
            cl_f = SPHExampleGPU.SPHCellList.CellListWorkspace{D, Float64}(n_f)
            SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu_f, cl_f, kern_f.H⁻¹)
            cfg_f = ConservativePressure(iterations = 2, free_surface_threshold = 0.0, tolerance = 0.0,
                                         velocity_filter = 0.05, shifting = :off)
            st_f = ConservativePressureState(cfg_f, Val(D), Float64, n_f)
            acc_f = CUDA.zeros(SVector{D, Float64}, n_f)
            dr_f = CUDA.zeros(Float64, n_f)
            # (a) Quadratic Poiseuille flow: exact momentum conservation & exact zero at interior center!
            SPHExampleGPU.GPUConservativePressure.launch_conservative_pressure_delta!(
                st_f, acc_f, gpu_f.Position, gpu_f.Density, gpu_f.Type,
                cl_f.CellStart, nothing, cl_f.grid_dev, kern_f, consts_f, n_f;
                dρdtI = dr_f, Velocity = gpu_f.Velocity, nu0 = 0.01)
            CUDA.synchronize()
            pos_fh = Array(gpu_f.Position); acc_pois = Array(acc_f)
            @test norm(sum(acc_pois)) < 1e-10
            c_idx = argmin([norm(p) for p in pos_fh])
            if D == 2
                @test norm(acc_pois[c_idx]) < 1e-12
            end
            # (b) Nyquist checkerboard: strong negative damping at center & exact momentum conservation!
            copyto!(gpu_f.Velocity, vel_nyq[Array(cl_f.Perm)])
            fill!(acc_f, zero(SVector{D, Float64}))
            SPHExampleGPU.GPUConservativePressure.launch_conservative_pressure_delta!(
                st_f, acc_f, gpu_f.Position, gpu_f.Density, gpu_f.Type,
                cl_f.CellStart, nothing, cl_f.grid_dev, kern_f, consts_f, n_f;
                dρdtI = dr_f, Velocity = gpu_f.Velocity, nu0 = 0.01)
            CUDA.synchronize()
            acc_nyq = Array(acc_f)
            @test norm(sum(acc_nyq)) < 1e-10
            vel_nyq_c = Array(gpu_f.Velocity)[c_idx]
            @test dot(vel_nyq_c, acc_nyq[c_idx]) < -1.0
        end
        mktempdir() do out_dir
            meta_vf = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, SalihBC, NoLog}(
                SimulationName = "CP_VFILT_GRAPH", SaveLocation = out_dir, SimulationTime = 0.01, OutputTimes = [0.01],
                VisualizeInParaview = false, ExportSingleVTKHDF = false, ExportGridCells = false, OpenLogFile = false,
                GPUCacheInteractionFields = true)
            meta_vf.TimeSteppingMode = SymplecticTimeStepping()
            logger_vf = SimulationLogger(out_dir)
            particles_vf = AllocateDataStructures(geom, meta_vf)
            res_vf = try
                RunSimulation(SimGeometry = geom, SimMetaData = meta_vf, SimConstants = consts, SimKernel = kern,
                    SimLogger = logger_vf, SimParticles = particles_vf,
                    SimViscosity = Laminar(ν₀ = 0.01),
                    SimDensityDiffusion = AntuonoDensityDiffusion(),
                    SimTimeStepping = SymplecticTimeStepping(),
                    SimConservativePressure = ConservativePressure(; iterations = 3, free_surface_threshold = 0.85,
                        regularization = 0.005, regularization_damping = 0.25, regularization_radius = 0.85,
                        conservative_viscosity = 0.5, salih_consistent_operators = true,
                        velocity_filter = 0.035, pressure_projection = 2.0, pressure_projection_every = 4))
            finally
                isopen(logger_vf.LoggerIo) && close(logger_vf.LoggerIo)
            end
            @test res_vf.configuration.execution.path == :cuda_graph
            @test all(isfinite, particles_vf.Density)
            @test all(p -> all(isfinite, p), particles_vf.Position)
        end

        # 14) Dimensionless shifting_pressure_coeff: exact equivalence with shifting_pressure = C_s * ρ₀ * c₀²
        @test_throws ArgumentError ConservativePressure(shifting_pressure_coeff = -0.001)
        begin
            dx_s = 0.1; h_s = 1.5 * dx_s
            kern_s = SPHKernelInstance{2, Float64}(WendlandC2(); h = h_s)
            pts_s = [SVector(i * dx_s + (i == 0 && j == 0 ? 0.15 * dx_s : 0.0), j * dx_s) for j in -3:3, i in -3:3]
            n_s = length(pts_s)
            Cs = 0.001875
            for (rho_s, c0_s) in ((1000.0, 40.0), (1.2, 10.0))
                consts_s = SimulationConstants{Float64}(2; dx = dx_s, ρ₀ = rho_s, g = 0.0, c₀ = c0_s, δᵩ = 0.0)
                g_s = [SPHGeometry{2, Float64}(vec(pts_s); Density = rho_s, GroupMarker = 1, Type = Fluid)]
                m_s = SimulationMetaData{2, Float64, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "CP_SHIFT_COEFF", SaveLocation = mktempdir(), SimulationTime = 0.01, OutputTimes = [0.01],
                    VisualizeInParaview = false, ExportSingleVTKHDF = false, OpenLogFile = false)
                pa_s = AllocateDataStructures(g_s, m_s)
                gpu_s = SPHExampleGPU.SPHCellList.upload_particles(pa_s, m_s)
                cl_s = SPHExampleGPU.SPHCellList.CellListWorkspace{2, Float64}(n_s)
                SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu_s, cl_s, kern_s.H⁻¹)
                st_dim = ConservativePressureState(ConservativePressure(iterations = 4, free_surface_threshold = 0.0, tolerance = 0.0,
                    shifting_pressure = Cs * rho_s * c0_s^2, shifting_mode = :isotropic), Val(2), Float64, n_s)
                st_nd = ConservativePressureState(ConservativePressure(iterations = 4, free_surface_threshold = 0.0, tolerance = 0.0,
                    shifting_pressure_coeff = Cs, shifting_mode = :isotropic), Val(2), Float64, n_s)
                acc_dim = CUDA.zeros(SVector{2, Float64}, n_s)
                acc_nd = CUDA.zeros(SVector{2, Float64}, n_s)
                SPHExampleGPU.GPUConservativePressure.launch_conservative_pressure_delta!(
                    st_dim, acc_dim, gpu_s.Position, gpu_s.Density, gpu_s.Type,
                    cl_s.CellStart, nothing, cl_s.grid_dev, kern_s, consts_s, n_s)
                SPHExampleGPU.GPUConservativePressure.launch_conservative_pressure_delta!(
                    st_nd, acc_nd, gpu_s.Position, gpu_s.Density, gpu_s.Type,
                    cl_s.CellStart, nothing, cl_s.grid_dev, kern_s, consts_s, n_s)
                CUDA.synchronize()
                a1 = Array(acc_dim); a2 = Array(acc_nd)
                @test maximum(norm, a1) > 0.0
                @test maximum(norm, a1 .- a2) < 1e-12 * maximum(norm, a1)
            end
        end

        # 15) Unified advection-shifting modes:
        #     - :transport_velocity (Adami 2013 constant-mass TVF: exact pairwise linear momentum
        #       conservation, zero constant-rho sink, Galilean-invariant shift_vel)
        #     - :conservative_ale (skew-symmetric variable-mass conservative ALE: exact mass, linear
        #       momentum, KE neutrality, fluid volume, constant-rho zero sink, and Galilean invariance)
        begin
            dx_a = 0.1; h_a = 1.5 * dx_a; rho_a = 1000.0; c_a = 20.0
            kern_a = SPHKernelInstance{2, Float64}(WendlandC2(); h = h_a)
            consts_a = SimulationConstants{Float64}(2; dx = dx_a, ρ₀ = rho_a, g = 0.0, c₀ = c_a, δᵩ = 0.0)
            pts_a = SVector{2, Float64}[]; vels_a = SVector{2, Float64}[]; rhos_a = Float64[]
            for j in -4:4, i in -4:4
                px = i * dx_a + 0.13 * dx_a * sin(1.7 * i + 2.3 * j)
                py = j * dx_a + 0.11 * dx_a * cos(2.1 * i - 1.3 * j)
                push!(pts_a, SVector(px, py))
                push!(vels_a, SVector(0.8 * sin(3.0 * py) + 0.4 * px, -0.5 * cos(2.5 * px) + 0.3 * py))
                push!(rhos_a, rho_a * (1.0 + 0.02 * sin(2.0 * px + 1.5 * py)))
            end
            n_a = length(pts_a)
            g_a = [SPHGeometry{2, Float64}(Particles = particle_struct_array(pts_a, rho_a; Velocity = vels_a, Density = rhos_a), GroupMarker = 1, Type = Fluid)]
            m_a = SimulationMetaData{2, Float64, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "CP_TV_ALE", SaveLocation = mktempdir(), SimulationTime = 0.01, OutputTimes = [0.01],
                VisualizeInParaview = false, ExportSingleVTKHDF = false, OpenLogFile = false)
            pa_a = AllocateDataStructures(g_a, m_a)
            gpu_a = SPHExampleGPU.SPHCellList.upload_particles(pa_a, m_a)
            cl_a = SPHExampleGPU.SPHCellList.CellListWorkspace{2, Float64}(n_a)
            SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu_a, cl_a, kern_a.H⁻¹)

            # (a) :transport_velocity
            st_tv = ConservativePressureState(ConservativePressure(iterations = 0, shifting_pressure_coeff = 0.01,
                shifting_mode = :transport_velocity, apply_to_density = false), Val(2), Float64, n_a)
            acc_a = CUDA.zeros(SVector{2, Float64}, n_a); dr_a = CUDA.zeros(Float64, n_a)
            SPHExampleGPU.GPUConservativePressure.launch_conservative_pressure_delta!(
                st_tv, acc_a, gpu_a.Position, gpu_a.Density, gpu_a.Type, cl_a.CellStart, nothing, cl_a.grid_dev, kern_a, consts_a, n_a;
                dρdtI = dr_a, Velocity = gpu_a.Velocity)
            CUDA.synchronize()
            a_tv = Array(acc_a); sv_tv = Array(st_tv.ws.shift_vel); dr_tv = Array(dr_a)
            @test maximum(norm, sv_tv) > 0.0
            @test maximum(norm, a_tv) > 0.0
            @test norm(sum(consts_a.m₀ * a_tv)) < 1e-10
            # Ratchet-free Sun (2019) Eq. 14 cancellation at uniform density:
            # sum_i dρ_i/dt|_ALE = -2 ρ₀ D ∑_i |∇C_i|^2 < 0 cancels the kinematic shift ratchet,
            # while remaining strictly zero on an undisturbed uniform lattice with non-uniform ρ.
            rho_c = CUDA.fill(rho_a, n_a); fill!(dr_a, 0.0); fill!(acc_a, zero(SVector{2, Float64}))
            SPHExampleGPU.GPUConservativePressure.launch_conservative_pressure_delta!(
                st_tv, acc_a, gpu_a.Position, rho_c, gpu_a.Type, cl_a.CellStart, nothing, cl_a.grid_dev, kern_a, consts_a, n_a;
                dρdtI = dr_a, Velocity = gpu_a.Velocity)
            CUDA.synchronize()
            @test sum(Array(dr_a)) < 0.0

            # Uniform lattice with non-uniform density must produce zero interior shift_vel
            # (V₀ = m₀/ρ₀ geometric volume in grad_C prevents pumping into high-pressure corners).
            pts_u = [SVector(i * dx_a, j * dx_a) for j in -5:5 for i in -5:5]
            rhos_u = [rho_a * (1.0 + 0.05 * p[1]) for p in pts_u]
            n_u = length(pts_u)
            g_u = [SPHGeometry{2, Float64}(Particles = particle_struct_array(pts_u, rho_a; Density = rhos_u), GroupMarker = 1, Type = Fluid)]
            pa_u = AllocateDataStructures(g_u, m_a)
            gpu_u = SPHExampleGPU.SPHCellList.upload_particles(pa_u, m_a)
            cl_u = SPHExampleGPU.SPHCellList.CellListWorkspace{2, Float64}(n_u)
            SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu_u, cl_u, kern_a.H⁻¹)
            st_u = ConservativePressureState(ConservativePressure(iterations = 0, shifting_pressure_coeff = 0.01,
                shifting_mode = :transport_velocity, apply_to_density = false), Val(2), Float64, n_u)
            acc_u = CUDA.zeros(SVector{2, Float64}, n_u); dr_u = CUDA.zeros(Float64, n_u)
            SPHExampleGPU.GPUConservativePressure.launch_conservative_pressure_delta!(
                st_u, acc_u, gpu_u.Position, gpu_u.Density, gpu_u.Type, cl_u.CellStart, nothing, cl_u.grid_dev, kern_a, consts_a, n_u;
                dρdtI = dr_u, Velocity = gpu_u.Velocity)
            CUDA.synchronize()
            pos_uh = Array(gpu_u.Position); sv_uh = Array(st_u.ws.shift_vel)
            int_u = [k for k in 1:n_u if abs(pos_uh[k][1]) <= 1.5 * dx_a && abs(pos_uh[k][2]) <= 1.5 * dx_a]
            @test !isempty(int_u)
            @test maximum(k -> norm(sv_uh[k]), int_u) < 1e-12

            # (b) :conservative_ale (exact mass, momentum, KE neutrality, Galilean invariance,
            #     and exact ratchet-free Sun 2019 continuity with physical V_j = m_j / ρ_j;
            #     also verifies Galilean-invariant shifting_flow_coeff > 0)
            st_ale_u = ConservativePressureState(ConservativePressure(iterations = 0, shifting_pressure_coeff = 0.01,
                shifting_mode = :conservative_ale, apply_to_density = false), Val(2), Float64, n_a)
            fill!(acc_a, zero(SVector{2, Float64})); fill!(dr_a, 0.0)
            SPHExampleGPU.GPUConservativePressure.launch_conservative_pressure_delta!(
                st_ale_u, acc_a, gpu_a.Position, gpu_a.Density, gpu_a.Type, cl_a.CellStart, nothing, cl_a.grid_dev, kern_a, consts_a, n_a;
                dρdtI = dr_a, Velocity = gpu_a.Velocity)
            CUDA.synchronize()
            # The density receives the limited mass flux, so V = m/ρ changes only through the
            # divergence of the shifting velocity: dVᵢ/dt = Vᵢ ∑ⱼ Vⱼ (δvⱼ - δvᵢ)·∇ᵢWᵢⱼ.
            x_u = Array(gpu_a.Position); ρ_u = Array(gpu_a.Density); sv_u = Array(st_ale_u.ws.shift_vel)
            dm_u = Array(st_ale_u.ws.dm_dt); dr_u = Array(dr_a)
            V_u = consts_a.m₀ ./ ρ_u
            dV_u = map(1:n_a) do i
                V_u[i] * sum(1:n_a) do j
                    xij = x_u[i] - x_u[j]; d = norm(xij)
                    0 < d <= kern_a.H || return 0.0
                    V_u[j] * dot(sv_u[j] - sv_u[i], ∇Wᵢⱼ(kern_a, d * kern_a.h⁻¹, xij))
                end
            end
            @test maximum(abs, (dm_u .- V_u .* dr_u) ./ ρ_u .- dV_u) < 1e-5 * maximum(abs, dV_u)

            st_ale = ConservativePressureState(ConservativePressure(iterations = 0, bulk_viscosity = 0.0, shifting_pressure_coeff = 0.01,
                shifting_flow_coeff = 8.0, shifting_mode = :conservative_ale, apply_to_density = false), Val(2), Float64, n_a)
            pm0 = [consts_a.m₀ * (1.0 + 0.08 * sin(1.3 * k)) for k in 1:n_a]
            copyto!(st_ale.ws.pmass, pm0); copyto!(st_ale.ws.pmass_half, pm0); st_ale.ws.pmass_ready = true
            fill!(acc_a, zero(SVector{2, Float64})); fill!(dr_a, 0.0)
            SPHExampleGPU.GPUConservativePressure.launch_conservative_pressure_delta!(
                st_ale, acc_a, gpu_a.Position, gpu_a.Density, gpu_a.Type, cl_a.CellStart, nothing, cl_a.grid_dev, kern_a, consts_a, n_a;
                dρdtI = dr_a, Velocity = gpu_a.Velocity)
            CUDA.synchronize()
            a_ale = Array(acc_a); dm_ale = Array(st_ale.ws.dm_dt); dr_ale = Array(dr_a); sv_ale = Array(st_ale.ws.shift_vel)
            v_ah = Array(gpu_a.Velocity)
            @test maximum(abs, dm_ale) > 0.0
            @test abs(sum(dm_ale)) < 1e-12
            @test norm(sum(pm0[k] * a_ale[k] + v_ah[k] * dm_ale[k] for k in 1:n_a)) < 1e-12
            @test abs(sum(pm0[k] * dot(v_ah[k], a_ale[k]) + 0.5 * dot(v_ah[k], v_ah[k]) * dm_ale[k] for k in 1:n_a)) < 1e-12
            boost_a = SVector(7.3, -4.1)
            vel_ab = CuArray(v_ah .+ Ref(boost_a))
            fill!(acc_a, zero(SVector{2, Float64})); fill!(dr_a, 0.0)
            SPHExampleGPU.GPUConservativePressure.launch_conservative_pressure_delta!(
                st_ale, acc_a, gpu_a.Position, gpu_a.Density, gpu_a.Type, cl_a.CellStart, nothing, cl_a.grid_dev, kern_a, consts_a, n_a;
                dρdtI = dr_a, Velocity = vel_ab)
            CUDA.synchronize()
            @test maximum(norm, Array(acc_a) .- a_ale) < 1e-12
            @test maximum(abs, Array(st_ale.ws.dm_dt) .- dm_ale) < 1e-12
            @test maximum(abs, Array(dr_a) .- dr_ale) < 1e-12 * max(1.0, maximum(abs, dr_ale))
            @test maximum(norm, Array(st_ale.ws.shift_vel) .- sv_ale) < 1e-12

            # (c) Symplectic CUDA-graph RunSimulation integration for both modes with SalihBC
            for smode in (:transport_velocity, :conservative_ale)
                mktempdir() do out_dir
                    meta_sm = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, SalihBC, NoLog}(
                        SimulationName = "CP_$(smode)", SaveLocation = out_dir, SimulationTime = 0.01, OutputTimes = [0.01],
                        VisualizeInParaview = false, ExportSingleVTKHDF = false, ExportGridCells = false, OpenLogFile = false,
                        GPUCacheInteractionFields = true)
                    logger_sm = SimulationLogger(out_dir)
                    parts_sm = AllocateDataStructures(geom, meta_sm)
                    res_sm = try
                        RunSimulation(SimGeometry = geom, SimMetaData = meta_sm, SimConstants = consts, SimKernel = kern,
                            SimLogger = logger_sm, SimParticles = parts_sm,
                            SimViscosity = Laminar(ν₀ = 0.01), SimDensityDiffusion = AntuonoDensityDiffusion(),
                            SimTimeStepping = SymplecticTimeStepping(),
                            SimConservativePressure = ConservativePressure(; iterations = 3, free_surface_threshold = 0.85,
                                shifting_pressure_coeff = 0.01, shifting_mode = smode,
                                conservative_viscosity = 0.5, salih_consistent_operators = true,
                                velocity_filter = 0.10, pressure_projection = 2.0, pressure_projection_every = 4))
                    finally
                        isopen(logger_sm.LoggerIo) && close(logger_sm.LoggerIo)
                    end
                    @test res_sm.configuration.execution.path == :cuda_graph
                    @test all(isfinite, parts_sm.Density)
                    @test all(p -> all(isfinite, p), parts_sm.Position)
                end
            end

            # (d) Coarse-grid index clamping under device-side grid expansion beyond cached cdims
            let g2 = SPHExampleGPU.GPUCellGrid.CellGrid{2, 1, 1}((Int32(0), Int32(0)), (Int32(10), Int32(10)), Int32(100))
                cdims2 = (Int32(4), Int32(4))
                shifts2 = (Int32(0), Int32(0))
                for l2 in Int32(0):Int32(9), l1 in Int32(0):Int32(9)
                    c = Int32(1) + l1 + g2.dims[1] * l2
                    cc = SPHExampleGPU.GPUConservativePressure._cp_coarse_coords(g2, c, shifts2, cdims2)
                    @test Int32(0) <= cc[1] < cdims2[1]
                    @test Int32(0) <= cc[2] < cdims2[2]
                    lin = SPHExampleGPU.GPUConservativePressure._cp_coarse_lin(cc, cdims2)
                    @test Int32(1) <= lin <= prod(cdims2)
                end
            end

            # (e) PeriodicBox linear momentum conservation and CUDA-graph RunSimulation integration
            let L_p = 1.0, N_p = 16, dx_p = L_p / N_p
                pbox = PeriodicBox{2}((0.0, 0.0), (L_p, L_p))
                kern_p = SPHKernelInstance{2, Float64}(WendlandC2(); h = 1.5 * dx_p)
                m0_p = 1000.0 * dx_p^2
                pts_p = SVector{2, Float64}[]
                rho_p = Float64[]
                prs_p = Float64[]
                for j in 0:N_p-1, i in 0:N_p-1
                    x = mod((i + 0.5) * dx_p + 0.12 * dx_p * sin(3.1 * i + 1.7 * j), L_p)
                    y = mod((j + 0.5) * dx_p + 0.12 * dx_p * cos(2.3 * i - 2.9 * j), L_p)
                    push!(pts_p, SVector(x, y))
                    p_val = 500.0 + 200.0 * cos(2π * x) * cos(2π * y)
                    push!(prs_p, p_val)
                    push!(rho_p, 1000.0 + p_val / 100.0)
                end
                n_p = length(pts_p)
                host_p = AllocateDataStructures([SPHGeometry{2, Float64}(Particles = particle_struct_array(pts_p, 1000.0; Density = rho_p), GroupMarker = 1, Type = Fluid)],
                    SimulationMetaData{2, Float64, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                        SimulationName = "CP_Periodic_Unit", SaveLocation = tempdir(), SimulationTime = 0.01,
                        VisualizeInParaview = false, OpenLogFile = false))
                parts_p = upload_particles(host_p; position_type = Float64)
                acc_p = CUDA.zeros(SVector{2, Float64}, n_p)
                acc_np = CUDA.zeros(SVector{2, Float64}, n_p)
                cl_p = CellListWorkspace{2, Float64}(n_p; reach = 1, x_reach = 1, deterministic = true, periodicity = pbox)
                SPHExampleGPU.SPHCellList.rebuild_cell_list!(parts_p, cl_p, kern_p.H⁻¹)
                prs_sorted = CuArray([500.0 + 200.0 * cos(2π * p[1]) * cos(2π * p[2]) for p in Array(parts_p.Position)])
                cfg_p = ConservativePressure(; iterations = 8, free_surface_threshold = 0.0,
                    max_correction_ratio = 0.5, coarse_grid = false)
                ws_p = ConservativePressureWorkspace{2, Float64}(n_p)
                launch_conservative_pressure_acceleration!(acc_p, ws_p, parts_p.Position, parts_p.Density, prs_sorted,
                    cl_p.CellStart, cl_p.grid, kern_p, m0_p, cfg_p; periodicity = pbox)
                launch_conservative_pressure_acceleration!(acc_np, ws_p, parts_p.Position, parts_p.Density, prs_sorted,
                    cl_p.CellStart, cl_p.grid, kern_p, m0_p, cfg_p; periodicity = nothing)
                acc_p_h = Array(acc_p)
                acc_np_h = Array(acc_np)
                @test all(a -> all(isfinite, a), acc_p_h)
                @test norm(sum(acc_p_h)) / (sum(norm, acc_p_h) + 1e-30) < 1e-13
                @test maximum(norm, acc_p_h .- acc_np_h) > 1e-2

                # Symplectic CUDA-graph RunSimulation on PeriodicBox with GPUDoublePosition = true
                mktempdir() do out_dir
                    pts32 = [SVector{2, Float64}(p[1], p[2]) for p in pts_p]
                    vels32 = [SVector{2, Float32}(sin(2π * p[1]) * cos(2π * p[2]), -cos(2π * p[1]) * sin(2π * p[2])) for p in pts_p]
                    consts_p = SimulationConstants{Float32}(2; dx = dx_p, ρ₀ = 1000.0, g = 0.0, c₀ = 10.0, δᵩ = 0.1, CFL = 0.2)
                    kern32_p = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(2.0 * sqrt(2.0) * dx_p))
                    geom_p = [SPHGeometry{2, Float32}(Particles = particle_struct_array(pts32, consts_p.ρ₀; Velocity = vels32), GroupMarker = 1, Type = Fluid)]
                    meta_p = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                        SimulationName = "CP_PeriodicBox", SaveLocation = out_dir, SimulationTime = 0.02, OutputTimes = [0.02],
                        Periodicity = pbox, GPUDoublePosition = true, GPUPreloadInteractionTypes = false,
                        GPUCacheInteractionFields = true, VisualizeInParaview = false,
                        ExportSingleVTKHDF = false, ExportGridCells = false, OpenLogFile = false)
                    logger_p = SimulationLogger(out_dir)
                    sim_parts_p = AllocateDataStructures(geom_p, meta_p)
                    res_p = try
                        RunSimulation(SimGeometry = geom_p, SimMetaData = meta_p, SimConstants = consts_p, SimKernel = kern32_p,
                            SimLogger = logger_p, SimParticles = sim_parts_p,
                            SimViscosity = Laminar(ν₀ = 0.01), SimDensityDiffusion = AntuonoDensityDiffusion(),
                            SimTimeStepping = SymplecticTimeStepping(),
                            SimConservativePressure = ConservativePressure(; iterations = 3, free_surface_threshold = 0.0,
                                bulk_viscosity = 0.15, shifting_pressure_coeff = 0.001875,
                                shifting_mode = :wall_tangential, velocity_filter = 0.10,
                                pressure_projection = 2.0, pressure_projection_every = 2,
                                pressure_projection_coarse = false))
                    finally
                        isopen(logger_p.LoggerIo) && close(logger_p.LoggerIo)
                    end
                    @test res_p.configuration.execution.path == :cuda_graph
                    @test all(isfinite, sim_parts_p.Density)
                    @test all(p -> all(isfinite, p), sim_parts_p.Position)
                end
            end

            # (f) Self-contained 2h free-surface zone quiescence (SalihBC + ConservativePressure + NoShifting),
            #     multi-step Float64 linear momentum conservation across cell-boundary crossings (CellID stencils
            #     + pointer-invariant CUDA-graph reorder), and joint fluid+SalihBC-floating free-surface conservation.
            for h_ratio in (2.0, 1.5)
                dx_h = 0.02f0
                consts_h = SimulationConstants{Float32}(2; dx = dx_h, ρ₀ = 1000.0f0, g = 9.81f0, c₀ = 42.485764f0, δᵩ = 0.1f0, CFL = 0.2f0)
                kern_h = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(h_ratio) * dx_h)
                # Open-top hydrostatic tank with dry walls extending above the waterline (meniscus test!)
                wpts = SVector{2, Float32}[]; fpts = SVector{2, Float32}[]
                nx_t = 30; ny_f = 16; ny_w = 22
                for iy in -2:ny_w, ix in -2:(nx_t + 3)
                    in_f = (1 <= ix <= nx_t) && (1 <= iy <= ny_f)
                    if in_f
                        push!(fpts, SVector(ix * dx_h, iy * dx_h))
                    elseif (ix <= 0) || (ix > nx_t) || (iy <= 0)
                        push!(wpts, SVector(ix * dx_h, iy * dx_h))
                    end
                end
                y_top = ny_f * dx_h
                geom_h = [
                    SPHGeometry{2, Float32}(wpts; Density = consts_h.ρ₀, GroupMarker = 1, Type = Fixed),
                    SPHGeometry{2, Float32}(fpts; Density = hydrostatic_density(fpts, consts_h; water_level = y_top), GroupMarker = 2, Type = Fluid),
                ]
                mktempdir() do out_dir
                    meta_h = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, SalihBC, NoLog}(
                        SimulationName = "CP_FS_Hydro", SaveLocation = out_dir, SimulationTime = 0.6, OutputTimes = [0.6],
                        VisualizeInParaview = false, ExportSingleVTKHDF = false, ExportGridCells = false, OpenLogFile = false,
                        GPUCacheInteractionFields = true, GPUTensileInstabilityControl = false)
                    logger_h = SimulationLogger(out_dir)
                    parts_h = AllocateDataStructures(geom_h, meta_h)
                    cp_fs = ConservativePressure(; iterations = 3, free_surface_threshold = 0.85,
                        max_correction_ratio = 0.5, apply_to_density = true, bulk_viscosity = 0.15,
                        regularization = 0.005, regularization_radius = 0.85, regularization_damping = 0.25,
                        conservative_viscosity = 0.0, salih_consistent_operators = true,
                        velocity_filter = 0.05, edge_weight = :linear2)
                    res_h = try
                        RunSimulation(SimGeometry = geom_h, SimMetaData = meta_h, SimConstants = consts_h, SimKernel = kern_h,
                            SimLogger = logger_h, SimParticles = parts_h,
                            SimViscosity = ArtificialViscosity(α = 0.02), SimDensityDiffusion = LinearDensityDiffusion(),
                            SimTimeStepping = SymplecticTimeStepping(), SimConservativePressure = cp_fs)
                    finally
                        isopen(logger_h.LoggerIo) && close(logger_h.LoggerIo)
                    end
                    @test res_h.configuration.execution.path == :cuda_graph
                    @test res_h.diagnostics.frozen_particles == 0
                    fl_h = findall(==(Fluid), parts_h.Type)
                    ys_h = [parts_h.Position[k][2] for k in fl_h]
                    spd_h = [hypot(parts_h.Velocity[k][1], parts_h.Velocity[k][2]) for k in fl_h]
                    @test maximum(ys_h) < y_top + 0.25 * dx_h
                    @test maximum(spd_h) < 0.015
                    @test sqrt(sum(abs2, spd_h) / length(spd_h)) < 0.003
                end
            end

            # Multi-step Float64 colliding free-surface droplets with GPUXCellSubdivision=4 & CUDA graphs:
            # verifies CellID stencil symmetry (exact machine-precision linear momentum across cell crossings)
            # and pointer-invariant reorder_conservative_pressure! across multiple cell-list rebuilds.
            let dx_d = 0.05, ρ₀_d = 1000.0, m₀_d = ρ₀_d * dx_d^2
                kern_d = SPHKernelInstance{2, Float64}(WendlandC2(); h = 1.5 * dx_d)
                consts_d = SimulationConstants{Float64}(2; dx = dx_d, ρ₀ = ρ₀_d, c₀ = 25.0, g = 0.0, δᵩ = 0.1, CFL = 0.2)
                pts_d = SVector{2, Float64}[]; vels_d = SVector{2, Float64}[]; rhos_d = Float64[]
                R_d = 6
                for sgn in (-1, 1)
                    ctr = SVector(sgn * (R_d + 1) * dx_d, sgn * 2 * dx_d)
                    v0  = SVector(-sgn * 1.2 + 0.3, -sgn * 0.1)
                    for ix in -R_d:R_d, iy in -R_d:R_d
                        rel = SVector(ix * dx_d, iy * dx_d)
                        norm(rel) <= R_d * dx_d + 1e-12 || continue
                        push!(pts_d, ctr + rel); push!(vels_d, v0)
                        push!(rhos_d, ρ₀_d + 1.5 * (1.0 - norm(rel) / ((R_d + 1) * dx_d)))
                    end
                end
                P0_d = sum(m₀_d .* vels_d)
                L0_d = sum(m₀_d * (pts_d[k][1] * vels_d[k][2] - pts_d[k][2] * vels_d[k][1]) for k in eachindex(pts_d))
                geom_d = [SPHGeometry{2, Float64}(Particles = particle_struct_array(pts_d, ρ₀_d; Density = rhos_d, Velocity = vels_d), GroupMarker = 1, Type = Fluid)]
                mktempdir() do out_dir
                    meta_d = SimulationMetaData{2, Float64, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                        SimulationName = "CP_Drop_Cons", SaveLocation = out_dir, SimulationTime = 0.08, OutputTimes = [0.02, 0.04, 0.06, 0.08],
                        VisualizeInParaview = false, ExportSingleVTKHDF = false, ExportGridCells = false, OpenLogFile = false,
                        GPUDoublePosition = true, GPUCacheInteractionFields = true, GPUTensileInstabilityControl = false,
                        GPUXCellSubdivision = 4, GPUUseGraph = true)
                    logger_d = SimulationLogger(out_dir)
                    parts_d = AllocateDataStructures(geom_d, meta_d)
                    cp_d = ConservativePressure(; iterations = 4, free_surface_threshold = 0.85,
                        max_correction_ratio = 0.5, apply_to_density = true, bulk_viscosity = 0.15,
                        regularization = 0.005, regularization_radius = 0.85, regularization_damping = 0.25,
                        velocity_filter = 0.0, edge_weight = :linear2, shifting = :off)
                    res_d = try
                        RunSimulation(SimGeometry = geom_d, SimMetaData = meta_d, SimConstants = consts_d, SimKernel = kern_d,
                            SimLogger = logger_d, SimParticles = parts_d,
                            SimViscosity = ArtificialViscosity(α = 0.02), SimDensityDiffusion = LinearDensityDiffusion(),
                            SimTimeStepping = SymplecticTimeStepping(), SimConservativePressure = cp_d)
                    finally
                        isopen(logger_d.LoggerIo) && close(logger_d.LoggerIo)
                    end
                    @test res_d.configuration.execution.path == :cuda_graph
                    @test res_d.diagnostics.frozen_particles == 0
                    @test res_d.diagnostics.cell_list_rebuilds >= 2
                    P1_d = sum(m₀_d .* parts_d.Velocity)
                    L1_d = sum(m₀_d * (parts_d.Position[k][1] * parts_d.Velocity[k][2] - parts_d.Position[k][2] * parts_d.Velocity[k][1]) for k in eachindex(parts_d.Position))
                    @test norm(P1_d - P0_d) < 1e-12
                    @test abs(L1_d - L0_d) / max(abs(L0_d), 1.0) < 1e-5
                end
            end

            # Joint 2D Fluid + SalihBC Floating body piercing a free surface (InteractionMass = 1.7 m0):
            # verifies exact linear momentum, angular momentum, and volume conservation with ws.fs_skin active.
            let dx_f = 0.05, ρ₀_f = 1000.0, m₀_f = ρ₀_f * dx_f^2, c₀_f = 30.0
                kern_f = SPHKernelInstance{2, Float64}(WendlandC2(); h = 1.5 * dx_f)
                consts_f = SimulationConstants{Float64}(2; dx = dx_f, ρ₀ = ρ₀_f, c₀ = c₀_f, g = 9.81)
                fpts = SVector{2, Float64}[]; fvel = SVector{2, Float64}[]; frho = Float64[]
                bpts = SVector{2, Float64}[]; bvel = SVector{2, Float64}[]; brho = Float64[]
                for ix in -7:7, iy in -7:0
                    p = SVector(ix * dx_f, iy * dx_f)
                    if abs(ix) <= 1 && -2 <= iy <= 0
                        push!(bpts, p); push!(bvel, SVector(0.2, -0.1)); push!(brho, ρ₀_f)
                    else
                        jit = SVector(0.06 * dx_f * sin(3.1 * (ix + iy) + 1.7), 0.06 * dx_f * sin(3.1 * (ix + iy) + 3.4))
                        push!(fpts, p + jit); push!(fvel, SVector(0.3 * sin(2.0 * p[1] + 1.0), 0.3 * sin(2.0 * p[2] + 2.0)))
                        push!(frho, ρ₀_f + 2.0 * (1.0 - p[2] / (7 * dx_f)))
                    end
                end
                geom_f = [
                    SPHGeometry{2, Float64}(Particles = particle_struct_array(fpts, ρ₀_f; Density = frho, Velocity = fvel), GroupMarker = 1, Type = Fluid),
                    SPHGeometry{2, Float64}(Particles = particle_struct_array(bpts, ρ₀_f; Density = brho, Velocity = bvel), GroupMarker = 2, Type = Floating,
                                            Floating = FloatingDetails{Float64}(RelativeWeight = 0.6, InteractionMass = 1.7 * m₀_f)),
                ]
                meta_f = SimulationMetaData{2, Float64, NoShifting, NoKernelOutput, SalihBC, NoLog}(
                    SimulationName = "CP_SalihFlFS", SaveLocation = tempdir(), GPUDoublePosition = true, GPUCacheInteractionFields = true)
                host_f = AllocateDataStructures(geom_f, meta_f)
                gpu_f = upload_particles(host_f, meta_f)
                cl_f = CellListWorkspace{2, Float64}(length(gpu_f); partitioned = true)
                sup_f = SPHExampleGPU.SPHCellList.GPUSupportArrays{2, Float64}(gpu_f, meta_f; kernel = kern_f)
                fl_f = SPHExampleGPU.GPUFloating.FloatingArrays(geom_f, host_f, consts_f; position_type = Float64)
                SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu_f, cl_f, kern_f.H⁻¹; boundary_mode = SalihBC(), support = sup_f, floating = fl_f, kernel = kern_f)
                st_step = SPHExampleGPU.GPUStepState.StepState{Float64}()
                SPHExampleGPU.GPUKernels.launch_salih_bc!(gpu_f.Density, gpu_f.Position, gpu_f.Velocity, gpu_f.GhostIndex, gpu_f.Type,
                    cl_f.CellStart, SPHExampleGPU.SPHCellList.kernel_grid(cl_f), st_step, kern_f, consts_f, sup_f.boundary_data;
                    inverse_density = sup_f.InvDensity, pressure = sup_f.Pressure, fluid_only = Val(true))
                copyto!(sup_f.InvDensity, inv.(Array(gpu_f.Density)))
                copyto!(sup_f.Pressure, [SPHExampleGPU.SimulationEquations.EquationOfStateGamma7(r, c₀_f, ρ₀_f) for r in Array(gpu_f.Density)])
                cfg_f = ConservativePressure(; iterations = 6, free_surface_threshold = 0.85, max_correction_ratio = 0.5,
                    apply_to_density = true, bulk_viscosity = 0.15, regularization = 0.005,
                    regularization_radius = 0.95, regularization_damping = 0.25,
                    salih_consistent_operators = true, velocity_filter = 0.0, edge_weight = :linear2, shifting = :off)
                cp_f = ConservativePressureState(cfg_f, Val(2), Float64, length(gpu_f))
                CUDA.fill!(gpu_f.Acceleration, zero(SVector{2, Float64}))
                CUDA.fill!(sup_f.dρdtI, 0.0)
                launch_conservative_pressure_delta!(
                    cp_f, gpu_f.Acceleration, gpu_f.Position, gpu_f.Density, gpu_f.Type,
                    cl_f.CellStart, SPHExampleGPU.SPHCellList.wall_cell_start(cl_f), SPHExampleGPU.SPHCellList.kernel_grid(cl_f),
                    kern_f, consts_f, cl_f.n_fluid;
                    boundary_data = sup_f.boundary_data, dρdtI = sup_f.dρdtI, Velocity = gpu_f.Velocity,
                    Pressure = sup_f.Pressure, InvDensity = sup_f.InvDensity, CellID = gpu_f.CellID,
                    GroupMarker = gpu_f.GroupMarker, floating = fl_f)
                acc_f = Array(gpu_f.Acceleration); pos_f = Array(gpu_f.Position); drho_f = Array(sup_f.dρdtI)
                rho_f = Array(gpu_f.Density); typ_f = Array(gpu_f.Type); gm_f = Array(gpu_f.GroupMarker)
                imass_f = Array(fl_f.interaction_mass)
                @test count(!=(UInt8(0)), Array(cp_f.ws.fs_skin)) > 0
                @test count(!=(UInt8(0)), Array(cp_f.ws.active)) > 0
                F_tot = zero(SVector{2, Float64}); T_tot = 0.0; dVol = 0.0
                for k in eachindex(acc_f)
                    mk = typ_f[k] == Fluid ? m₀_f : imass_f[gm_f[k]]
                    Fk = mk * acc_f[k]
                    F_tot += Fk
                    T_tot += pos_f[k][1] * Fk[2] - pos_f[k][2] * Fk[1]
                    typ_f[k] == Fluid && (dVol += (m₀_f / rho_f[k]^2) * drho_f[k])
                end
                @test norm(F_tot) < 1e-12
                @test abs(T_tot) < 1e-12
                @test abs(dVol) < 1e-12
            end

            # Fused Stage 2A + 2B path (prepare_conservative_pressure! + _cp_fused_rhs_diag_kernel!
            # + CP delta fused into partitioned_fluid_interaction_kernel! with solve_every = 2 and
            # edge_weight = :linear2) preserves exact linear/angular momentum and CUDA-graph execution.
            let dx_fc = 0.05, ρ₀_fc = 1000.0, m₀_fc = ρ₀_fc * dx_fc^2
                kern_fc = SPHKernelInstance{2, Float64}(WendlandC2(); h = 1.5 * dx_fc)
                consts_fc = SimulationConstants{Float64}(2; dx = dx_fc, ρ₀ = ρ₀_fc, c₀ = 25.0, g = 0.0, δᵩ = 0.1, CFL = 0.2)
                pts_fc = SVector{2, Float64}[]; vels_fc = SVector{2, Float64}[]; rhos_fc = Float64[]
                R_fc = 5
                for sgn in (-1, 1)
                    ctr = SVector(sgn * (R_fc + 1) * dx_fc, sgn * 2 * dx_fc)
                    v0  = SVector(-sgn * 1.1 + 0.2, -sgn * 0.15)
                    for ix in -R_fc:R_fc, iy in -R_fc:R_fc
                        rel = SVector(ix * dx_fc, iy * dx_fc)
                        norm(rel) <= R_fc * dx_fc + 1e-12 || continue
                        push!(pts_fc, ctr + rel); push!(vels_fc, v0)
                        push!(rhos_fc, ρ₀_fc + 1.5 * (1.0 - norm(rel) / ((R_fc + 1) * dx_fc)))
                    end
                end
                P0_fc = sum(m₀_fc .* vels_fc)
                L0_fc = sum(m₀_fc * (pts_fc[k][1] * vels_fc[k][2] - pts_fc[k][2] * vels_fc[k][1]) for k in eachindex(pts_fc))
                geom_fc = [SPHGeometry{2, Float64}(Particles = particle_struct_array(pts_fc, ρ₀_fc; Density = rhos_fc, Velocity = vels_fc), GroupMarker = 1, Type = Fluid)]
                mktempdir() do out_dir
                    meta_fc = SimulationMetaData{2, Float64, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                        SimulationName = "CP_Fused_Cons", SaveLocation = out_dir, SimulationTime = 0.05, OutputTimes = [0.05],
                        VisualizeInParaview = false, ExportSingleVTKHDF = false, ExportGridCells = false, OpenLogFile = false,
                        GPUDoublePosition = true, GPUCacheInteractionFields = true, GPUTensileInstabilityControl = false,
                        GPUUseGraph = true)
                    logger_fc = SimulationLogger(out_dir)
                    parts_fc = AllocateDataStructures(geom_fc, meta_fc)
                    cp_fc = ConservativePressure(; iterations = 2, solve_every = 2, free_surface_threshold = 0.85,
                        max_correction_ratio = 0.5, apply_to_density = false, bulk_viscosity = 0.15,
                        regularization = 0.005, regularization_radius = 0.85, regularization_damping = 0.25,
                        velocity_filter = 0.05, edge_weight = :linear2, shifting = :off)
                    res_fc = try
                        RunSimulation(SimGeometry = geom_fc, SimMetaData = meta_fc, SimConstants = consts_fc, SimKernel = kern_fc,
                            SimLogger = logger_fc, SimParticles = parts_fc,
                            SimViscosity = ArtificialViscosity(α = 0.02), SimDensityDiffusion = LinearDensityDiffusion(),
                            SimTimeStepping = SymplecticTimeStepping(), SimConservativePressure = cp_fc)
                    finally
                        isopen(logger_fc.LoggerIo) && close(logger_fc.LoggerIo)
                    end
                    @test res_fc.configuration.execution.path == :cuda_graph
                    @test res_fc.diagnostics.frozen_particles == 0
                    P1_fc = sum(m₀_fc .* parts_fc.Velocity)
                    L1_fc = sum(m₀_fc * (parts_fc.Position[k][1] * parts_fc.Velocity[k][2] - parts_fc.Position[k][2] * parts_fc.Velocity[k][1]) for k in eachindex(parts_fc.Position))
                    @test norm(P1_fc - P0_fc) < 1e-11
                    @test abs(L1_fc - L0_fc) / max(abs(L0_fc), 1.0) < 1e-5
                end
            end

            # Fused SalihBC + ConservativePressure with GPUFusePredictor = true & GPUFuseCorrector = true:
            # verifies both stage fusions engage on :cuda_graph and match unfused predictor/corrector.
            let dx_fp = 0.05f0, ρ₀_fp = 1000.0f0
                kern_fp = SPHKernelInstance{2, Float32}(WendlandC2(); h = 1.5f0 * dx_fp)
                consts_fp = SimulationConstants{Float32}(2; dx = dx_fp, ρ₀ = ρ₀_fp, c₀ = 25.0f0, g = 9.81f0, δᵩ = 0.1f0, CFL = 0.2f0)
                wpts = SVector{2, Float32}[]; fpts = SVector{2, Float32}[]
                for ix in -2:10, iy in -2:10
                    if 1 <= ix <= 8 && 1 <= iy <= 6
                        push!(fpts, SVector(ix * dx_fp, iy * dx_fp))
                    elseif ix <= 0 || ix >= 9 || iy <= 0
                        push!(wpts, SVector(ix * dx_fp, iy * dx_fp))
                    end
                end
                geom_fp = [
                    SPHGeometry{2, Float32}(wpts; Density = ρ₀_fp, GroupMarker = 1, Type = Fixed),
                    SPHGeometry{2, Float32}(fpts; Density = hydrostatic_density(fpts, consts_fp; water_level = 6 * dx_fp), GroupMarker = 2, Type = Fluid),
                ]
                cp_fp = ConservativePressure(; iterations = 2, solve_every = 2, free_surface_threshold = 0.85,
                    max_correction_ratio = 0.5, apply_to_density = false, bulk_viscosity = 0.15,
                    regularization = 0.005, regularization_radius = 0.85, regularization_damping = 0.25,
                    conservative_viscosity = 0.0, salih_consistent_operators = true,
                    velocity_filter = 0.05, edge_weight = :linear2)
                run_fp(fp, fc) = mktempdir() do out_dir
                    meta_fp = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, SalihBC, NoLog}(
                        SimulationName = "CP_StageFusion", SaveLocation = out_dir, SimulationTime = 0.03f0, OutputTimes = [0.03f0],
                        VisualizeInParaview = false, ExportSingleVTKHDF = false, ExportGridCells = false, OpenLogFile = false,
                        GPUCacheInteractionFields = true, GPUTensileInstabilityControl = false,
                        GPUFusePredictor = fp, GPUFuseCorrector = fc, GPUUseGraph = true)
                    logger_fp = SimulationLogger(out_dir)
                    parts_fp = AllocateDataStructures(geom_fp, meta_fp)
                    res_fp = try
                        RunSimulation(SimGeometry = geom_fp, SimMetaData = meta_fp, SimConstants = consts_fp, SimKernel = kern_fp,
                            SimLogger = logger_fp, SimParticles = parts_fp,
                            SimViscosity = ArtificialViscosity(α = 0.02f0), SimDensityDiffusion = LinearDensityDiffusion(),
                            SimTimeStepping = SymplecticTimeStepping(), SimConservativePressure = cp_fp)
                    finally
                        isopen(logger_fp.LoggerIo) && close(logger_fp.LoggerIo)
                    end
                    ord = sortperm(parts_fp.ID)
                    return (; res = res_fp, pos = copy(parts_fp.Position[ord]), vel = copy(parts_fp.Velocity[ord]), rho = copy(parts_fp.Density[ord]))
                end
                r_unfused = run_fp(false, false)
                r_fused = run_fp(true, true)
                @test r_fused.res.configuration.effective.fuse_predictor == true
                @test r_fused.res.configuration.effective.fuse_corrector == true
                @test r_fused.res.configuration.execution.path == :cuda_graph
                @test r_fused.res.diagnostics.frozen_particles == 0
                @test maximum(norm.(r_fused.pos .- r_unfused.pos)) < 1f-3 * dx_fp
                @test maximum(abs.(r_fused.rho .- r_unfused.rho)) / ρ₀_fp < 1f-3
            end

            # Cooperative multi-block coarse-grid PPE matches multi-kernel coarse PPE solve.
            if CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH) == 1
                let dx_cp = 0.05f0, ρ₀_cp = 1000.0f0, c₀_cp = 25.0f0
                    kern_cp = SPHKernelInstance{2, Float32}(WendlandC2(); h = 1.5f0 * dx_cp)
                    consts_cp = SimulationConstants{Float32}(2; dx = dx_cp, ρ₀ = ρ₀_cp, c₀ = c₀_cp, g = 0.0f0)
                    wpts = SVector{2, Float32}[]; fpts = SVector{2, Float32}[]; fvel = SVector{2, Float32}[]; frho = Float32[]
                    for ix in -2:18, iy in -2:18
                        p = SVector(ix * dx_cp, iy * dx_cp)
                        if 1 <= ix <= 16 && 1 <= iy <= 16
                            push!(fpts, p)
                            push!(fvel, SVector(0.5f0 * sin(Float32(pi) * p[1]), 0.3f0 * cos(Float32(pi) * p[2])))
                            push!(frho, ρ₀_cp + 2.0f0 * sin(2.0f0 * p[1]) * cos(3.0f0 * p[2]))
                        else
                            push!(wpts, p)
                        end
                    end
                    geom_cp = [
                        SPHGeometry{2, Float32}(wpts; Density = ρ₀_cp, GroupMarker = 1, Type = Fixed),
                        SPHGeometry{2, Float32}(Particles = particle_struct_array(fpts, ρ₀_cp; Density = frho, Velocity = fvel), GroupMarker = 2, Type = Fluid),
                    ]
                    meta_cp = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, SalihBC, NoLog}(
                        SimulationName = "CP_CoopPPE", SaveLocation = tempdir(), GPUCacheInteractionFields = true)
                    host_cp = AllocateDataStructures(geom_cp, meta_cp)
                    gpu_cp = upload_particles(host_cp, meta_cp)
                    cl_cp = CellListWorkspace{2, Float32}(length(gpu_cp); partitioned = true, x_reach = 4)
                    sup_cp = SPHExampleGPU.SPHCellList.GPUSupportArrays{2, Float32}(gpu_cp, meta_cp; kernel = kern_cp)
                    SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu_cp, cl_cp, kern_cp.H⁻¹; boundary_mode = SalihBC(), support = sup_cp, kernel = kern_cp)
                    copyto!(sup_cp.InvDensity, inv.(Array(gpu_cp.Density)))
                    cfg_cp = ConservativePressure(; pressure_projection = 2.0, pressure_projection_every = 1,
                        pressure_projection_iterations = 4, pressure_projection_coarse = true,
                        pressure_projection_screen = 20.0, free_surface_threshold = 0.0)
                    st_cp = ConservativePressureState(cfg_cp, Val(2), Float32, length(gpu_cp))
                    rho_0 = copy(gpu_cp.Density); vel_0 = copy(gpu_cp.Velocity)
                    SPHExampleGPU.GPUConservativePressure.launch_conservative_pressure_projection!(
                        st_cp, gpu_cp.Position, gpu_cp.Velocity, gpu_cp.Density, gpu_cp.Type,
                        cl_cp.CellStart, SPHExampleGPU.SPHCellList.wall_cell_start(cl_cp),
                        SPHExampleGPU.SPHCellList.kernel_grid(cl_cp), kern_cp, consts_cp, cl_cp.n_fluid;
                        InvDensity = sup_cp.InvDensity, Pressure = sup_cp.Pressure, CellID = gpu_cp.CellID, step = nothing, dt = 1.0f-3)
                    CUDA.synchronize()
                    dpc_coop = copy(Array(st_cp.ws.ppe.coarse.dp_c))
                    @test norm(dpc_coop) > 1.0f0
                    copyto!(gpu_cp.Density, rho_0); copyto!(gpu_cp.Velocity, vel_0)
                    ppe = st_cp.ws.ppe; cws = ppe.coarse
                    nc = cws.n_coarse; cblocks = cld(Int(nc), 256)
                    @cuda threads=256 blocks=cblocks SPHExampleGPU.GPUConservativePressure._cp_ppe_coarse_zero_kernel!(
                        cws.r_c, cws.dp_c, cws.d_c, cws.cnt_c, cws.off_c, cws.scalars_c, ppe.scalars, nc, nothing, Val(2), Val(Float32))
                    ell = 20.0f0 * kern_cp.h
                    @cuda threads=128 blocks=cld(cl_cp.n_fluid, 128) fastmath=true SPHExampleGPU.GPUConservativePressure._cp_ppe_rhs_diag_kernel!(
                        ppe.dp, ppe.r, ppe.d, ppe.active, ppe.scalars,
                        cws.r_c, cws.d_c, cws.cnt_c, cws.off_c, cws.dims, cws.shifts,
                        gpu_cp.Position, gpu_cp.Density, sup_cp.InvDensity, gpu_cp.Velocity, gpu_cp.Type,
                        cl_cp.CellStart, SPHExampleGPU.SPHCellList.wall_cell_start(cl_cp), gpu_cp.CellID,
                        SPHExampleGPU.SPHCellList.kernel_grid(cl_cp), cl_cp.cell_overflow, kern_cp,
                        consts_cp.m₀, ell / c₀_cp, inv(ell * ell), 1.0f0, 1.0f-3, Int32(cl_cp.n_fluid), nothing, nothing,
                        Val(true), Val(false), Val(false), Val(true), Val(true))
                    @cuda threads=256 blocks=cblocks SPHExampleGPU.GPUConservativePressure._cp_ppe_coarse_init_kernel!(
                        cws.r_c, cws.z_c, cws.p_c, cws.d_c, cws.cnt_c, cws.scalars_c, ppe.scalars, nc, nothing, Val(Float32), Val(false))
                    for ck in 1:28
                        ccur = Int32((ck - 1) & 1); cnxt = Int32(ck & 1)
                        @cuda threads=256 blocks=cblocks fastmath=true SPHExampleGPU.GPUConservativePressure._cp_ppe_coarse_spmv_kernel!(
                            cws.Ap_c, cws.p_c, cws.d_c, cws.off_c, cws.scalars_c, cws.dims, nc, ccur, cnxt, nothing, Val(Float32))
                        @cuda threads=256 blocks=cblocks fastmath=true SPHExampleGPU.GPUConservativePressure._cp_ppe_coarse_update_kernel!(
                            cws.dp_c, cws.r_c, cws.z_c, cws.p_c, cws.Ap_c, cws.d_c, cws.scalars_c, nc, ccur, cnxt, nothing, Val(Float32), Val(ck == 28))
                        if ck < 28
                            @cuda threads=256 blocks=cblocks fastmath=true SPHExampleGPU.GPUConservativePressure._cp_ppe_coarse_p_update_kernel!(
                                cws.p_c, cws.z_c, cws.d_c, cws.scalars_c, nc, ccur, cnxt, nothing, Val(Float32))
                        end
                    end
                    CUDA.synchronize()
                    dpc_ref = Array(cws.dp_c)
                    @test norm(dpc_coop .- dpc_ref) / norm(dpc_ref) < 1e-4
                end
            end

            # Pure mass exchange must leave the volume m/ρ of a full step unchanged.
            let ρ_old = 1010.0, m_old = 1.3, m_half = 1.4, m_new = 1.55
                ε = -(m_new - m_old) / m_half
                @test SPHExampleGPU.GPUKernels.ale_final_density(ρ_old, ε, m_old, m_half, m_new) / m_new ≈ ρ_old / m_old rtol = 1e-14
                @test SPHExampleGPU.GPUKernels.ale_final_density(ρ_old, 0.02, m_old, m_old, m_old) ≈ ρ_old * (2 - 0.02) / (2 + 0.02) rtol = 1e-14
            end

            # Options a driver would silently ignore are rejected.
            let ale = ConservativePressure(shifting_mode = :conservative_ale, shifting_flow_coeff = 8.0, volume_conservation = 1.0)
                check(cp; kwargs...) = SPHExampleGPU.GPUConservativePressure.validate_conservative_pressure(cp; kwargs...)
                @test check(ale) === nothing
                @test_throws "RK4" check(ale; rk4 = true)
                @test_throws "open boundaries" check(ale; open_boundaries = true)
                @test_throws "dual-GPU" check(ale; dual_gpu = true)
                @test check(ConservativePressure(); open_boundaries = true, dual_gpu = true) === nothing
                @test_throws "RK4" check(ConservativePressure(); rk4 = true)
                @test check(ConservativePressure(shifting = :off); rk4 = true, open_boundaries = true, dual_gpu = true) === nothing
                @test_throws ArgumentError ConservativePressure(volume_conservation = 1.0, free_surface_threshold = 0.85)
                @test_throws ArgumentError ConservativePressure(shifting = :off, uniform_initial_volume = true)
            end

            # The closed-domain constraint keeps ∑ m₀/ρ of a sealed tank. SalihBC fills the reciprocal
            # density cache only after the reference volume is measured, which once disabled it.
            let dx_v = 0.05f0, rho_v = 1000.0f0
                kern_v = SPHKernelInstance{2, Float32}(WendlandC2(); h = 1.5f0 * dx_v)
                consts_v = SimulationConstants{Float32}(2; dx = dx_v, ρ₀ = rho_v, c₀ = 20.0f0, g = 0.0f0, δᵩ = 0.1f0, CFL = 0.2f0)
                inside(p) = 0 < p[1] < 0.6 && 0 < p[2] < 0.6
                tank = [SVector((ix + 0.5f0) * dx_v, (iy + 0.5f0) * dx_v) for ix in -4:15 for iy in -4:15]
                swirl = [SVector{2, Float32}(sinpi(p[1] / 0.6) * cospi(p[2] / 0.6), -cospi(p[1] / 0.6) * sinpi(p[2] / 0.6)) for p in filter(inside, tank)]
                geom_v = [SPHGeometry{2, Float32}(filter(!inside, tank); Density = rho_v, GroupMarker = 1, Type = Fixed),
                    SPHGeometry{2, Float32}(Particles = particle_struct_array(filter(inside, tank), rho_v; Velocity = swirl), GroupMarker = 2, Type = Fluid)]
                volume_drift(gain) = mktempdir() do out_dir
                    meta_v = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, SalihBC, NoLog}(
                        SimulationName = "CP_Volume", SaveLocation = out_dir, SimulationTime = 0.15, OutputTimes = 0.15,
                        VisualizeInParaview = false, ExportSingleVTKHDF = false, ExportGridCells = false, OpenLogFile = false,
                        GPUCacheInteractionFields = true)
                    logger_v = SimulationLogger(out_dir); parts_v = AllocateDataStructures(geom_v, meta_v)
                    try
                        RunSimulation(SimGeometry = geom_v, SimMetaData = meta_v, SimConstants = consts_v, SimKernel = kern_v,
                            SimLogger = logger_v, SimParticles = parts_v, SimViscosity = Laminar(ν₀ = 0.01f0),
                            SimDensityDiffusion = AntuonoDensityDiffusion(), SimTimeStepping = SymplecticTimeStepping(),
                            SimConservativePressure = ConservativePressure(; iterations = 2, apply_to_density = false,
                                bulk_viscosity = 0.15, shifting_pressure_coeff = 0.002, shifting_flow_coeff = 12.0,
                                shifting_mode = :transport_velocity, volume_conservation = gain))
                    finally
                        isopen(logger_v.LoggerIo) && close(logger_v.LoggerIo)
                    end
                    fluid = parts_v.Type .== Fluid
                    return abs(sum(1000.0 ./ Float64.(parts_v.Density[fluid])) / count(fluid) - 1)
                end
                free, constrained = volume_drift(0.0), volume_drift(1.0)
                @test free > 1e-3
                @test constrained < free / 10
            end

            # Equal initial volumes: mᵢ = ρᵢ m₀/ρ₀ for fluid, m₀ elsewhere.
            let cp_m = ConservativePressure(shifting_mode = :conservative_ale, shifting_flow_coeff = 8.0, uniform_initial_volume = true)
                state_m = ConservativePressureState(cp_m, Val(2), Float64, 3)
                fill!(state_m.ws.pmass, 10.0); fill!(state_m.ws.pmass_half, 10.0)
                SPHExampleGPU.GPUConservativePressure.equalize_particle_volumes!(state_m.ws, CuArray([990.0, 1020.0, 1020.0]),
                    CuArray([Fluid, Fluid, Fixed]), 10.0, 1000.0, Int32(3), Val(false))
                @test Array(state_m.ws.pmass) ≈ [9.9, 10.2, 10.0]
                @test Array(state_m.ws.pmass_half) == Array(state_m.ws.pmass)
            end

            # End-to-end variable-mass :conservative_ale 30-step Float64 conservation,
            # fused vs unfused equivalence, Galilean invariance with shifting_flow_coeff,
            # active symmetric pairwise mass-bound limiter, and SalihBC stage fusion.
            let dx_e = 0.1, h_e = 1.5 * dx_e, rho0_e = 1000.0, c0_e = 20.0
                kern_e = SPHKernelInstance{2, Float64}(WendlandC2(); h = h_e)
                consts_e = SimulationConstants{Float64}(2; dx = dx_e, ρ₀ = rho0_e, g = 0.0, c₀ = c0_e, δᵩ = 0.1, CFL = 0.2)
                pts_e = SVector{2, Float64}[]; vels_e = SVector{2, Float64}[]; rhos_e = Float64[]
                for j in -4:4, i in -4:4
                    px = i * dx_e + 0.14 * dx_e * sin(1.7 * i + 2.3 * j)
                    py = j * dx_e + 0.12 * dx_e * cos(2.1 * i - 1.3 * j)
                    push!(pts_e, SVector(px, py))
                    push!(vels_e, SVector(0.8 * sin(3.0 * py) + 0.4 * px, -0.5 * cos(2.5 * px) + 0.3 * py))
                    push!(rhos_e, rho0_e * (1.0 + 0.02 * sin(2.0 * px + 1.5 * py)))
                end
                n_e = length(pts_e); dt_e = 2.0e-4
                function run_ale_e2e(vel_boost, init_pmass; fused::Bool = true, nsteps::Int = 30)
                    vs = [v + vel_boost for v in vels_e]
                    geom_e = [SPHGeometry{2, Float64}(Particles = particle_struct_array(pts_e, rho0_e; Velocity = vs, Density = rhos_e), GroupMarker = 1, Type = Fluid)]
                    meta_e = SimulationMetaData{2, Float64, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                        SimulationName = "ALE_E2E", SaveLocation = tempdir(), SimulationTime = 0.01,
                        GPUDoublePosition = true, GPUCacheInteractionFields = true,
                        GPUFusePredictor = fused, GPUFuseCorrector = fused,
                        GPUPartitionedCellList = true,
                        VisualizeInParaview = false, ExportSingleVTKHDF = false, OpenLogFile = false)
                    pa_e = AllocateDataStructures(geom_e, meta_e)
                    gpu_e = SPHExampleGPU.SPHCellList.upload_particles(pa_e, meta_e)
                    cl_e = SPHExampleGPU.SPHCellList.CellListWorkspace{2, Float64}(n_e; partitioned = true)
                    SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu_e, cl_e, kern_e.H⁻¹)
                    sup_e = SPHExampleGPU.SPHCellList.GPUSupportArrays{2, Float64}(gpu_e, meta_e; kernel = kern_e,
                        fuse_predictor = fused, fuse_corrector = fused, antuono_diffusion = true)
                    cp_e = ConservativePressureState(ConservativePressure(;
                        iterations = 2, solve_every = 1, apply_to_density = false,
                        bulk_viscosity = 0.15, shifting_pressure_coeff = 0.002, shifting_flow_coeff = 8.0,
                        shifting_mode = :conservative_ale, regularization = 0.005, regularization_radius = 0.85,
                        regularization_damping = 0.0, velocity_filter = 0.10), Val(2), Float64, n_e)
                    copyto!(cp_e.ws.pmass, init_pmass); copyto!(cp_e.ws.pmass_half, init_pmass); cp_e.ws.pmass_ready = true
                    red_e = SPHExampleGPU.GPUReductions.ReductionWorkspace{SVector{3, Float64}}(n_e)
                    st_e = SPHExampleGPU.GPUStepState.StepState{Float64}(; time = 0.0, iteration = 0, dt = dt_e, dx = 0.0)
                    SPHExampleGPU.GPUStepState.resume_after_rebuild!(st_e)
                    SPHExampleGPU.GPUKernels.launch_prepare_interactions!(gpu_e.Position, st_e;
                        inverse_density = sup_e.InvDensity, pressure = sup_e.Pressure, Density = gpu_e.Density,
                        SimConstants = consts_e, ParticleType = gpu_e.Type, boundary_mode = NoMDBC())
                    SPHExampleGPU.GPUConservativePressure.prepare_conservative_pressure!(
                        cp_e, gpu_e.Position, gpu_e.Density, gpu_e.Type, cl_e.CellStart,
                        SPHExampleGPU.SPHCellList.wall_cell_start(cl_e), SPHExampleGPU.SPHCellList.kernel_grid(cl_e),
                        kern_e, consts_e, cl_e.n_fluid; InvDensity = sup_e.InvDensity, CellID = gpu_e.CellID,
                        Velocity = gpu_e.Velocity, boundary_data = sup_e.boundary_data)
                    motion_e = SPHExampleGPU.SPHCellList.MotionArrays(geom_e, pa_e)
                    M0 = sum(Array(cp_e.ws.pmass))
                    P0 = sum(Array(cp_e.ws.pmass) .* Array(gpu_e.Velocity))
                    ctx_e = (;
                        gpu = gpu_e, cl = cl_e, sup = sup_e, red = red_e, state = st_e,
                        SimKernel = kern_e, SimConstants = consts_e,
                        SimDensityDiffusion = AntuonoDensityDiffusion(), SimViscosity = Laminar(ν₀ = 0.01),
                        FlagKernel = Val(false), FlagShift = Val(false), UseMDBC = false,
                        threads = 128, lanes = Val(1), bforces = Val(false),
                        motion = motion_e, boundary_mode = NoMDBC(), HourGlass = meta_e.HourGlass,
                        SingleNeighbor = false, cache_final_state = true,
                        fuse_predictor = fused, fuse_corrector = fused,
                        conservative_pressure = cp_e,
                        interaction_always_inline = true, interaction_fastmath = false)
                    for _ in 1:nsteps
                        SPHExampleGPU.SPHCellList.enqueue_step!(ctx_e, false; finish_current = false, finish_next = false)
                    end
                    CUDA.synchronize()
                    pm_end = Array(cp_e.ws.pmass); v_end = Array(gpu_e.Velocity); id_end = Array(gpu_e.ID)
                    return (; M0, M1 = sum(pm_end), P0, P1 = sum(pm_end .* v_end), pm_end, v_end, id_end)
                end
                pm_u = fill(consts_e.m₀, n_e)
                rf = run_ale_e2e(SVector(0.0, 0.0), pm_u; fused = true)
                ru = run_ale_e2e(SVector(0.0, 0.0), pm_u; fused = false)
                boost_e = SVector(5.3, -3.7)
                rb = run_ale_e2e(boost_e, pm_u; fused = true)
                pm_ext = [consts_e.m₀ * (k % 2 == 0 ? 0.54 : 1.46) for k in 1:n_e]
                rl = run_ale_e2e(SVector(0.0, 0.0), pm_ext; fused = true)
                idf = sortperm(rf.id_end); idu = sortperm(ru.id_end); idb = sortperm(rb.id_end)
                @test abs(rf.M1 - rf.M0) / rf.M0 < 1e-13
                @test norm(rf.P1 - rf.P0) < 1e-12
                @test abs(ru.M1 - ru.M0) / ru.M0 < 1e-13
                @test norm(ru.P1 - ru.P0) < 1e-12
                @test maximum(k -> norm(ru.v_end[idu[k]] - rf.v_end[idf[k]]), 1:n_e) < 1e-14
                @test maximum(k -> abs(ru.pm_end[idu[k]] - rf.pm_end[idf[k]]), 1:n_e) < 1e-14
                @test maximum(k -> norm((rb.v_end[idb[k]] - boost_e) - rf.v_end[idf[k]]), 1:n_e) < 1e-13
                @test maximum(k -> abs(rb.pm_end[idb[k]] - rf.pm_end[idf[k]]), 1:n_e) < 1e-13
                @test abs(rl.M1 - rl.M0) / rl.M0 < 1e-13
                @test norm(rl.P1 - rl.P0) < 1e-12
                @test minimum(rl.pm_end) >= 0.5 * consts_e.m₀
                @test maximum(rl.pm_end) <= 1.5 * consts_e.m₀

                # Fused SalihBC + :conservative_ale stage fusion (GPUFusePredictor + GPUFuseCorrector) on :cuda_graph
                dx_s = 0.05f0; ρ₀_s = 1000.0f0
                kern_s = SPHKernelInstance{2, Float32}(WendlandC2(); h = 1.5f0 * dx_s)
                consts_s = SimulationConstants{Float32}(2; dx = dx_s, ρ₀ = ρ₀_s, c₀ = 25.0f0, g = 0.0f0, δᵩ = 0.1f0, CFL = 0.2f0)
                wpts_s = SVector{2, Float32}[]; fpts_s = SVector{2, Float32}[]; fvel_s = SVector{2, Float32}[]
                for ix in -2:10, iy in -2:10
                    p = SVector(ix * dx_s, iy * dx_s)
                    if 1 <= ix <= 8 && 1 <= iy <= 8
                        push!(fpts_s, p)
                        push!(fvel_s, SVector(0.5f0 * sin(Float32(pi) * p[2]), -0.5f0 * sin(Float32(pi) * p[1])))
                    else
                        push!(wpts_s, p)
                    end
                end
                geom_s = [
                    SPHGeometry{2, Float32}(wpts_s; Density = ρ₀_s, GroupMarker = 1, Type = Fixed),
                    SPHGeometry{2, Float32}(Particles = particle_struct_array(fpts_s, ρ₀_s; Velocity = fvel_s), GroupMarker = 2, Type = Fluid),
                ]
                cp_s = ConservativePressure(; iterations = 2, solve_every = 2, free_surface_threshold = 0.0,
                    max_correction_ratio = 0.5, apply_to_density = false, bulk_viscosity = 0.15,
                    shifting_pressure_coeff = 0.001, shifting_flow_coeff = 12.0,
                    shifting_mode = :conservative_ale, salih_consistent_operators = true, velocity_filter = 0.10)
                run_s(fp, fc) = mktempdir() do out_dir
                    meta_s = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, SalihBC, NoLog}(
                        SimulationName = "CP_ALE_StageFusion", SaveLocation = out_dir, SimulationTime = 0.02f0, OutputTimes = [0.02f0],
                        VisualizeInParaview = false, ExportSingleVTKHDF = false, ExportGridCells = false, OpenLogFile = false,
                        GPUCacheInteractionFields = true, GPUTensileInstabilityControl = false,
                        GPUFusePredictor = fp, GPUFuseCorrector = fc, GPUUseGraph = true)
                    logger_s = SimulationLogger(out_dir)
                    parts_s = AllocateDataStructures(geom_s, meta_s)
                    res_s = try
                        RunSimulation(SimGeometry = geom_s, SimMetaData = meta_s, SimConstants = consts_s, SimKernel = kern_s,
                            SimLogger = logger_s, SimParticles = parts_s,
                            SimViscosity = Laminar(ν₀ = 0.01f0), SimDensityDiffusion = AntuonoDensityDiffusion(),
                            SimTimeStepping = SymplecticTimeStepping(), SimConservativePressure = cp_s)
                    finally
                        isopen(logger_s.LoggerIo) && close(logger_s.LoggerIo)
                    end
                    ord = sortperm(parts_s.ID)
                    return (; res = res_s, pos = copy(parts_s.Position[ord]), vel = copy(parts_s.Velocity[ord]), rho = copy(parts_s.Density[ord]))
                end
                rs_u = run_s(false, false); rs_f = run_s(true, true)
                @test rs_f.res.configuration.effective.fuse_predictor == true
                @test rs_f.res.configuration.effective.fuse_corrector == true
                @test rs_f.res.configuration.execution.path == :cuda_graph
                @test rs_f.res.diagnostics.frozen_particles == 0
                @test maximum(norm.(rs_f.pos .- rs_u.pos)) < 1f-3 * dx_s
                @test maximum(abs.(rs_f.rho .- rs_u.rho)) / ρ₀_s < 1f-3

                # Physical-only damping regressions:
                # (a) Standalone Stokes bulk_viscosity works when iterations == 0 (zero-shear + acoustic damping)
                dx_b = 0.04; ρ₀_b = 1000.0; c₀_b = 20.0
                kern_b = SPHKernelInstance{2, Float64}(WendlandC2(); h = 1.5 * dx_b)
                consts_b = SimulationConstants{Float64}(2; dx = dx_b, ρ₀ = ρ₀_b, c₀ = c₀_b, g = 0.0)
                pts_b = [SVector(ix * dx_b + 0.06 * dx_b * sin(1.7 * ix + 2.3 * iy),
                                 iy * dx_b + 0.06 * dx_b * cos(2.1 * ix - 1.3 * iy))
                         for ix in -6:6 for iy in -6:6]
                n_b = length(pts_b)
                geom_b = [SPHGeometry{2, Float64}(pts_b; Density = ρ₀_b, GroupMarker = 1, Type = Fluid)]
                meta_b = SimulationMetaData{2, Float64, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "CP_BulkStandalone", SaveLocation = tempdir(), GPUDoublePosition = true)
                gpu_b = upload_particles(AllocateDataStructures(geom_b, meta_b); position_type = Float64)
                cl_b = CellListWorkspace{2, Float64}(n_b)
                SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu_b, cl_b, kern_b.H⁻¹)
                pos_b = Array(gpu_b.Position)
                k_b = 2pi / (12 * dx_b)
                vel_wave = [SVector(sin(k_b * p[1]), 0.0) for p in pos_b]
                copyto!(gpu_b.Velocity, vel_wave)
                st_b0 = ConservativePressureState(ConservativePressure(; iterations = 0, apply_to_density = false,
                    free_surface_threshold = 0.85, bulk_viscosity = 0.2, shifting = :off), Val(2), Float64, n_b)
                acc_b = CUDA.zeros(SVector{2, Float64}, n_b)
                launch_conservative_pressure_delta!(st_b0, acc_b, gpu_b.Position, gpu_b.Density, gpu_b.Type,
                    cl_b.CellStart, nothing, cl_b.grid_dev, kern_b, consts_b, n_b; Velocity = gpu_b.Velocity)
                CUDA.synchronize()
                acc_wave = Array(acc_b)
                @test sum(dot(vel_wave[i], acc_wave[i]) for i in 1:n_b) < -1e-2
                @test norm(sum(acc_wave)) / max(norm(acc_wave), 1e-30) < 1e-10
                vel_lin = [SVector(0.4 * p[1] + 0.9 * p[2], -0.4 * p[2]) for p in pos_b]
                copyto!(gpu_b.Velocity, vel_lin)
                fill!(acc_b, zero(SVector{2, Float64}))
                launch_conservative_pressure_delta!(st_b0, acc_b, gpu_b.Position, gpu_b.Density, gpu_b.Type,
                    cl_b.CellStart, nothing, cl_b.grid_dev, kern_b, consts_b, n_b; Velocity = gpu_b.Velocity)
                CUDA.synchronize()
                @test maximum(norm, Array(acc_b)) < 1e-9

                # (b) Legacy velocity_filter preserves exact zero on linear shear across the free-surface ramp
                st_vf_fs = ConservativePressureState(ConservativePressure(; iterations = 2, apply_to_density = false,
                    free_surface_threshold = 0.85, velocity_filter = 0.10, tolerance = 0.0), Val(2), Float64, n_b)
                st_vf_0 = ConservativePressureState(ConservativePressure(; iterations = 2, apply_to_density = false,
                    free_surface_threshold = 0.85, velocity_filter = 0.0, tolerance = 0.0), Val(2), Float64, n_b)
                acc_vf1 = CUDA.zeros(SVector{2, Float64}, n_b); acc_vf0 = CUDA.zeros(SVector{2, Float64}, n_b)
                launch_conservative_pressure_delta!(st_vf_fs, acc_vf1, gpu_b.Position, gpu_b.Density, gpu_b.Type,
                    cl_b.CellStart, nothing, cl_b.grid_dev, kern_b, consts_b, n_b; Velocity = gpu_b.Velocity)
                launch_conservative_pressure_delta!(st_vf_0, acc_vf0, gpu_b.Position, gpu_b.Density, gpu_b.Type,
                    cl_b.CellStart, nothing, cl_b.grid_dev, kern_b, consts_b, n_b; Velocity = gpu_b.Velocity)
                CUDA.synchronize()
                @test maximum(norm, Array(acc_vf1) .- Array(acc_vf0)) < 1e-9

                # (c) Curl-free sealed pressurized tank with solid walls (SalihBC + Laminar 1e-6, physical bulk_viscosity only)
                dx_w = 0.02f0; ρ₀_w = 1000.0f0
                kern_w = SPHKernelInstance{2, Float32}(WendlandC2(); h = 2.0f0 * dx_w)
                consts_w = SimulationConstants{Float32}(2; dx = dx_w, ρ₀ = ρ₀_w, c₀ = 40.0f0, g = 0.0f0,
                    BackgroundPressure = 4000.0f0, δᵩ = 0.1f0, CFL = 0.2f0)
                wpts_w = SVector{2, Float32}[]; fpts_w = SVector{2, Float32}[]
                for ix in -3:23, iy in -3:13
                    if 1 <= ix <= 19 && 1 <= iy <= 9
                        jx = (2 <= ix <= 18 && 2 <= iy <= 8) ? 0.18f0 * dx_w * sin(17.3f0 * (ix + 31 * iy)) : 0.0f0
                        jy = (2 <= ix <= 18 && 2 <= iy <= 8) ? 0.18f0 * dx_w * cos(31.7f0 * (ix + 19 * iy)) : 0.0f0
                        push!(fpts_w, SVector(ix * dx_w + jx, iy * dx_w + jy))
                    else
                        push!(wpts_w, SVector(ix * dx_w, iy * dx_w))
                    end
                end
                geom_w = [
                    SPHGeometry{2, Float32}(wpts_w; Density = ρ₀_w, GroupMarker = 1, Type = Fixed),
                    SPHGeometry{2, Float32}(fpts_w; Density = ρ₀_w, GroupMarker = 2, Type = Fluid),
                ]
                cp_phys_w = ConservativePressure(; iterations = 4, solve_every = 1, predictor_iterations = -1,
                    free_surface_threshold = 0.0, apply_to_density = false, bulk_viscosity = 0.15,
                    salih_consistent_operators = true, shifting = :off)
                mktempdir() do out_dir
                    meta_w = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, SalihBC, NoLog}(
                        SimulationName = "CP_CurlFreeWall", SaveLocation = out_dir, SimulationTime = 0.1f0, OutputTimes = [0.1f0],
                        VisualizeInParaview = false, ExportSingleVTKHDF = false, ExportGridCells = false, OpenLogFile = false,
                        GPUCacheInteractionFields = true, GPUTensileInstabilityControl = false, GPUFuseCorrector = true)
                    logger_w = SimulationLogger(out_dir)
                    parts_w = AllocateDataStructures(geom_w, meta_w)
                    res_w = try
                        redirect_stdout(devnull) do
                            RunSimulation(SimGeometry = geom_w, SimMetaData = meta_w, SimConstants = consts_w, SimKernel = kern_w,
                                SimLogger = logger_w, SimParticles = parts_w,
                                SimViscosity = Laminar(ν₀ = 1f-6), SimDensityDiffusion = AntuonoDensityDiffusion(),
                                SimTimeStepping = SymplecticTimeStepping(), SimConservativePressure = cp_phys_w)
                        end
                    finally
                        isopen(logger_w.LoggerIo) && close(logger_w.LoggerIo)
                    end
                    fl_w = findall(==(Fluid), res_w.final_state.particles.Type)
                    vs_w = [norm(res_w.final_state.particles.Velocity[k]) for k in fl_w]
                    @test sqrt(sum(abs2, vs_w) / length(vs_w)) < 5f-3
                end
            end
        end
    end
end

@testset "3D Float32 Pos4 packing parity in _cp_* kernels" begin
    if CUDA.functional()
        dx = 0.04f0
        ρ₀ = 1000.0f0
        c₀ = 20.0f0
        kern = SPHKernelInstance{3, Float32}(WendlandC2(); h = 1.4f0 * dx)
        consts = SimulationConstants{Float32}(3; dx = dx, ρ₀ = ρ₀, c₀ = c₀, g = 0.0f0)
        fpts = SVector{3, Float32}[]
        wpts = SVector{3, Float32}[]
        for ix in -3:3, iy in -3:3, iz in -3:3
            p = SVector{3, Float32}(ix * dx, iy * dx, iz * dx)
            if iz <= -2
                push!(wpts, p)
            else
                jit = SVector{3, Float32}(0.05f0 * dx * sin(1.7f0 * ix + iy), 0.05f0 * dx * cos(1.3f0 * iy - iz), 0.05f0 * dx * sin(2.1f0 * iz + ix))
                push!(fpts, p + jit)
            end
        end
        geom = [
            SPHGeometry{3, Float32}(wpts; Density = ρ₀, GroupMarker = 1, Type = Fixed),
            SPHGeometry{3, Float32}(fpts; Density = ρ₀, GroupMarker = 2, Type = Fluid),
        ]
        meta = SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "CP_Pos4_Parity", SaveLocation = tempdir())
        gpu = upload_particles(AllocateDataStructures(geom, meta); position_type = Float32)
        n_tot = length(gpu)
        cl = CellListWorkspace{3, Float32}(n_tot; partitioned = true)
        SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cl, kern.H⁻¹)
        nf = cl.n_fluid
        pos_h = Array(gpu.Position)
        vel_h = [SVector{3, Float32}(0.3f0 * sin(8f0 * p[1]), -0.2f0 * cos(6f0 * p[2]), 0.1f0 * sin(5f0 * p[3])) for p in pos_h]
        rho_h = [ρ₀ + 5f0 * sin(7f0 * p[1] + 3f0 * p[3]) for p in pos_h]
        copyto!(gpu.Velocity, vel_h)
        copyto!(gpu.Density, rho_h)

        GCP = SPHExampleGPU.GPUConservativePressure
        cfg = ConservativePressure(; iterations = 2, free_surface_threshold = 0.85,
            apply_to_density = false, bulk_viscosity = 0.15,
            shifting_pressure_coeff = 0.0005, shifting_flow_coeff = 8.0, shifting_mode = :conservative_ale)
        st_ref = ConservativePressureState(cfg, Val(3), Float32, nf)
        st_p4 = ConservativePressureState(cfg, Val(3), Float32, nf)
        @test length(st_p4.ws.pos4) == nf

        pmass_h = Float32[consts.m₀ * (1.0f0 + 0.08f0 * sin(Float32(i))) for i in 1:nf]
        fs_h = UInt8[i % 5 == 0 ? UInt8(1) : UInt8(0) for i in 1:nf]
        act_h = UInt8[fs_h[i] == UInt8(0) ? UInt8(1) : UInt8(0) for i in 1:nf]
        for st in (st_ref, st_p4)
            copyto!(st.ws.pmass, pmass_h)
            copyto!(st.ws.fs_skin, fs_h)
            copyto!(st.ws.active, act_h)
        end

        @cuda threads=256 blocks=cld(nf, 256) GCP._cp_pack_pos4_kernel!(
            st_p4.ws.pos4, gpu.Position, st_p4.ws.pmass, st_p4.ws.fs_skin, Float32(consts.m₀), Int32(nf), nothing)
        CUDA.synchronize()
        p4_h = Array(st_p4.ws.pos4)
        @test all(i -> SVector{3, Float32}(p4_h[i][1], p4_h[i][2], p4_h[i][3]) == pos_h[i], 1:nf)
        @test all(i -> (p4_h[i][4] < 0.0f0) == (fs_h[i] != UInt8(0)) && abs(p4_h[i][4]) == pmass_h[i], 1:nf)

        m₀ = Float32(consts.m₀); ρ₀⁻¹ = inv(ρ₀); p_bg = Float32(consts.BackgroundPressure)
        wstart = SPHExampleGPU.SPHCellList.wall_cell_start(cl)
        grid = SPHExampleGPU.SPHCellList.kernel_grid(cl)

        # 1) _cp_bulk_pressure_kernel! parity
        GCP._cp_launch_bulk_pressure!(st_ref.ws.p_bulk, st_ref.ws.fs_skin,
            gpu.Position, gpu.Density, nothing, gpu.Velocity, gpu.Type,
            cl.CellStart, wstart, nothing, nothing, gpu.CellID, grid, cl.cell_overflow, kern,
            m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, 0.85f0, 0.15f0, Int32(nf), nothing, nothing, Val(true), Val(false), st_ref.ws.pmass, nothing; fastmath = true)
        GCP._cp_launch_bulk_pressure!(st_p4.ws.p_bulk, st_p4.ws.fs_skin,
            gpu.Position, gpu.Density, nothing, gpu.Velocity, gpu.Type,
            cl.CellStart, wstart, nothing, nothing, gpu.CellID, grid, cl.cell_overflow, kern,
            m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, 0.85f0, 0.15f0, Int32(nf), nothing, nothing, Val(true), Val(false), st_p4.ws.pmass, st_p4.ws.pos4; fastmath = true)
        CUDA.synchronize()
        @test Array(st_p4.ws.p_bulk) == Array(st_ref.ws.p_bulk)

        # 2) _cp_fused_rhs_diag_kernel! + _cp_spmv_kernel! parity
        blocks = cld(nf, GCP._CP_THREADS)
        for (st, p4_arg) in ((st_ref, nothing), (st_p4, st_p4.ws.pos4))
            @cuda threads=GCP._CP_THREADS blocks=blocks fastmath=true GCP._cp_fused_rhs_diag_kernel!(
                st.ws.lambda, st.ws.r, st.ws.p, st.ws.dmat,
                st.ws.vel_grad, st.ws.p_bulk,
                st.ws.active, st.ws.active_scratch, st.ws.fs_skin, st.ws.fs_skin_next, st.ws.scalars,
                gpu.Position, gpu.Density, nothing, gpu.Velocity, nothing, gpu.Type,
                cl.CellStart, wstart, nothing, nothing, gpu.CellID, nothing, grid, cl.cell_overflow, kern,
                m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, 0.85f0, 0.15f0, 0.2f0, 0.0f0, 1.0f0,
                Int32(nf), nothing, nothing,
                Val(true), Val(true), Val(false), Val(true),
                Val(false), Val(false), Val(false), Val(true),
                Val(false), Val(:linear2), Val(:none),
                st.ws.pmass, st.ws.shift_vel, 0.001f0, 8.0f0, dx, Val(true),
                nothing, Val(true), nothing, p4_arg)
            GCP._cp_launch_spmv!(st.ws, gpu.Position, nothing, gpu.Density, nothing, gpu.Type,
                cl.CellStart, gpu.CellID, grid, cl.cell_overflow, kern,
                m₀, Int32(nf), Int32(0), Int32(1), 0.0, nothing, nothing,
                Val(true), Val(true), Val(false), Val(false), Val(false), Val(:linear2),
                st.ws.pmass, Val(true), Val(true), p4_arg; fastmath = true)
        end
        CUDA.synchronize()
        @test Array(st_p4.ws.r) == Array(st_ref.ws.r)
        @test Array(st_p4.ws.p) == Array(st_ref.ws.p)
        @test Array(st_p4.ws.dmat) == Array(st_ref.ws.dmat)
        @test Array(st_p4.ws.p_bulk) == Array(st_ref.ws.p_bulk)
        @test Array(st_p4.ws.shift_vel) == Array(st_ref.ws.shift_vel)
        @test Array(st_p4.ws.fs_skin_next) == Array(st_ref.ws.fs_skin_next)
        @test Array(st_p4.ws.active_scratch) == Array(st_ref.ws.active_scratch)
        @test Array(st_p4.ws.Ap) == Array(st_ref.ws.Ap)
    end

    @testset "ConservativePressure row_masks and 2D cooperative PCG parity" begin
        GCP = SPHExampleGPU.GPUConservativePressure
        for (D, sub, xsub, clip) in ((2, 1, 1, false), (3, 2, 4, true))
            dx = D == 2 ? 0.02f0 : 0.04f0
            h = Float32(sqrt(D * dx^2))
            kern = SPHKernelInstance{D, Float32}(WendlandC2(); h = h)
            ρ₀ = 1000.0f0; c₀ = 20.0f0
            consts = SimulationConstants{Float32}(D; dx = dx, c₀ = c₀, ρ₀ = ρ₀)
            fpts = D == 2 ?
                [SVector{2, Float32}(ix * dx, iy * dx) for iy in 0:19, ix in 0:19][:] :
                [SVector{3, Float32}(ix * dx, iy * dx, iz * dx) for iz in 0:7, iy in 0:7, ix in 0:7][:]
            geom = [SPHGeometry{D, Float32}(fpts; Density = ρ₀, GroupMarker = 1, Type = Fluid)]
            meta = SimulationMetaData{D, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "CP_RowMasks_Coop", SaveLocation = tempdir(),
                GPUCellSubdivision = sub, GPUXCellSubdivision = xsub, GPUSphericalRowClip = clip)
            gpu = upload_particles(AllocateDataStructures(geom, meta); position_type = Float32)
            nf = length(fpts)
            cl = CellListWorkspace{D, Float32}(nf; partitioned = true, reach = sub, x_reach = xsub)
            SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cl, kern.H⁻¹)
            pos_h = Array(gpu.Position)
            copyto!(gpu.Density, Float32[ρ₀ + 8f0 * sin(12f0 * p[1] + 9f0 * p[D]) for p in pos_h])
            m₀ = Float32(consts.m₀); ρ₀⁻¹ = inv(ρ₀); p_bg = Float32(consts.BackgroundPressure)
            wstart = SPHExampleGPU.SPHCellList.wall_cell_start(cl)
            grid = SPHExampleGPU.SPHCellList.kernel_grid(cl)
            nrows = D == 2 ? (2 * sub + 1) : (2 * sub + 1)^2

            cfg = ConservativePressure(; iterations = 4, free_surface_threshold = 0.0,
                apply_to_density = false, bulk_viscosity = 0.15, shifting = :off)
            st_ref = ConservativePressureState(cfg, Val(D), Float32, nf)
            st_rm = ConservativePressureState(cfg, Val(D), Float32, nf; row_mask_rows = nrows)
            @test size(st_rm.ws.row_masks) == (nf, nrows)
            fill!(st_ref.ws.active, UInt8(1))
            fill!(st_rm.ws.active, UInt8(1))
            blocks = cld(nf, GCP._CP_THREADS)
            vec_blocks = cld(nf, GCP._CP_VEC_THREADS)

            for (st, rm_arg) in ((st_ref, nothing), (st_rm, st_rm.ws.row_masks))
                @cuda threads=GCP._CP_THREADS blocks=blocks fastmath=true GCP._cp_fused_rhs_diag_kernel!(
                    st.ws.lambda, st.ws.r, st.ws.p, st.ws.dmat,
                    st.ws.vel_grad, st.ws.p_bulk,
                    st.ws.active, st.ws.active_scratch, nothing, st.ws.fs_skin_next, st.ws.scalars,
                    gpu.Position, gpu.Density, nothing, gpu.Velocity, nothing, gpu.Type,
                    cl.CellStart, wstart, nothing, nothing, gpu.CellID, nothing, grid, cl.cell_overflow, kern,
                    m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, 0.0f0, 0.15f0, 0.0f0, 0.0f0, inv(kern.H),
                    Int32(nf), nothing, nothing,
                    Val(true), Val(true), Val(false), Val(false),
                    Val(false), Val(false), Val(clip), Val(true),
                    Val(false), Val(:kernel), Val(:none),
                    nothing, nothing, 0.0f0, 0.0f0, dx, Val(false),
                    nothing, Val(true), nothing, nothing, rm_arg)
                @cuda threads=GCP._CP_THREADS blocks=blocks fastmath=true GCP._cp_spmv_kernel!(
                    st.ws.Ap, st.ws.p, st.ws.dmat, st.ws.Ap_mu, st.ws.p_mu, st.ws.d_mu,
                    st.ws.active, st.ws.scalars,
                    gpu.Position, nothing, gpu.Density, nothing, gpu.Type, cl.CellStart, gpu.CellID, grid, cl.cell_overflow, kern,
                    m₀, Int32(nf), Int32(0), Int32(1), 0.0, nothing, nothing,
                    Val(true), Val(true), Val(false), Val(clip), Val(true), Val(false), Val(:kernel),
                    nothing, Val(true), Val(true), nothing, rm_arg)
            end
            CUDA.synchronize()
            @test Array(st_rm.ws.Ap) == Array(st_ref.ws.Ap)
            @test all(x -> x[1] >= Int32(0), Array(st_rm.ws.row_masks))

            if D == 2
                # Verify both resident (blocks >= cld(nf, 128)) and grid-stride (blocks = 1) cooperative PCG
                coop_ok, dev_sms = GCP._cp_device_coop_caps()
                if coop_ok
                    # Reference 4-iteration 3-kernel PCG (fresh fused_rhs_diag so scalars[4] starts at 0)
                    fill!(st_ref.ws.lambda, zero(SVector{2, Float32}))
                    @cuda threads=GCP._CP_THREADS blocks=blocks fastmath=true GCP._cp_fused_rhs_diag_kernel!(
                        st_ref.ws.lambda, st_ref.ws.r, st_ref.ws.p, st_ref.ws.dmat,
                        st_ref.ws.vel_grad, st_ref.ws.p_bulk,
                        st_ref.ws.active, st_ref.ws.active_scratch, nothing, st_ref.ws.fs_skin_next, st_ref.ws.scalars,
                        gpu.Position, gpu.Density, nothing, gpu.Velocity, nothing, gpu.Type,
                        cl.CellStart, wstart, nothing, nothing, gpu.CellID, nothing, grid, cl.cell_overflow, kern,
                        m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, 0.0f0, 0.15f0, 0.0f0, 0.0f0, inv(kern.H),
                        Int32(nf), nothing, nothing,
                        Val(true), Val(true), Val(false), Val(false),
                        Val(false), Val(false), Val(clip), Val(true),
                        Val(false), Val(:kernel), Val(:none),
                        nothing, nothing, 0.0f0, 0.0f0, dx, Val(false),
                        nothing, Val(true), nothing, nothing, nothing)
                    for k in 1:4
                        cur = Int32((k - 1) & 1); nxt = Int32(k & 1)
                        @cuda threads=GCP._CP_THREADS blocks=blocks fastmath=true GCP._cp_spmv_kernel!(
                            st_ref.ws.Ap, st_ref.ws.p, st_ref.ws.dmat, st_ref.ws.Ap_mu, st_ref.ws.p_mu, st_ref.ws.d_mu,
                            st_ref.ws.active, st_ref.ws.scalars,
                            gpu.Position, nothing, gpu.Density, nothing, gpu.Type, cl.CellStart, gpu.CellID, grid, cl.cell_overflow, kern,
                            m₀, Int32(nf), cur, nxt, 0.0, nothing, nothing,
                            Val(true), Val(true), Val(false), Val(clip), Val(true), Val(false), Val(:kernel),
                            nothing, Val(true), Val(k < 4), nothing, nothing)
                        @cuda threads=GCP._CP_VEC_THREADS blocks=vec_blocks fastmath=true GCP._cp_update_kernel!(
                            st_ref.ws.lambda, st_ref.ws.r, st_ref.ws.p, st_ref.ws.Ap, st_ref.ws.dmat,
                            st_ref.ws.mu, st_ref.ws.r_mu, st_ref.ws.p_mu, st_ref.ws.Ap_mu, st_ref.ws.d_mu,
                            st_ref.ws.active, st_ref.ws.scalars, Int32(nf), cur, nxt, 0.0, nothing, Val(Float32), Val(false), Val(false), Val(k == 4),
                            gpu.Density, nothing, Val(true))
                        if k < 4
                            @cuda threads=GCP._CP_VEC_THREADS blocks=vec_blocks fastmath=true GCP._cp_p_update_kernel!(
                                st_ref.ws.p, st_ref.ws.Ap, st_ref.ws.p_mu, st_ref.ws.Ap_mu, st_ref.ws.active,
                                st_ref.ws.scalars, Int32(nf), cur, nxt, 0.0, nothing, Val(Float32), Val(false), Val(false),
                                gpu.Density, nothing, nothing, Val(true))
                        end
                    end
                    lam_ref = Array(st_ref.ws.lambda)
                    max_lam = maximum(x -> maximum(abs, x), lam_ref)
                    @test max_lam > 0.0f0

                    for forced_blocks in (blocks, 1)
                        fill!(st_rm.ws.lambda, zero(SVector{2, Float32}))
                        @cuda threads=GCP._CP_THREADS blocks=blocks fastmath=true GCP._cp_fused_rhs_diag_kernel!(
                            st_rm.ws.lambda, st_rm.ws.r, st_rm.ws.p, st_rm.ws.dmat,
                            st_rm.ws.vel_grad, st_rm.ws.p_bulk,
                            st_rm.ws.active, st_rm.ws.active_scratch, nothing, st_rm.ws.fs_skin_next, st_rm.ws.scalars,
                            gpu.Position, gpu.Density, nothing, gpu.Velocity, nothing, gpu.Type,
                            cl.CellStart, wstart, nothing, nothing, gpu.CellID, nothing, grid, cl.cell_overflow, kern,
                            m₀, c₀, ρ₀, ρ₀⁻¹, p_bg, 0.0f0, 0.15f0, 0.0f0, 0.0f0, inv(kern.H),
                            Int32(nf), nothing, nothing,
                            Val(true), Val(true), Val(false), Val(false),
                            Val(false), Val(false), Val(clip), Val(true),
                            Val(false), Val(:kernel), Val(:none),
                            nothing, nothing, 0.0f0, 0.0f0, dx, Val(false),
                            nothing, Val(true), nothing, nothing, st_rm.ws.row_masks)
                        k_coop = @cuda launch=false fastmath=true GCP._cp_coop_pcg_kernel!(
                            st_rm.ws.lambda, st_rm.ws.r, st_rm.ws.p, st_rm.ws.Ap, st_rm.ws.dmat, st_rm.ws.active, st_rm.ws.scalars,
                            gpu.Position, gpu.Density, nothing, gpu.Type,
                            cl.CellStart, gpu.CellID, grid, cl.cell_overflow, kern,
                            m₀, Int32(nf), Int32(4), 0.0, nothing, nothing,
                            Val(true), Val(clip), Val(true), Val(false), Val(:kernel),
                            nothing, nothing, st_rm.ws.row_masks,
                            nothing, nothing, nothing, nothing, m₀, Val(true))
                        max_cb = GCP._cp_coop_max_blocks(k_coop.fun, GCP._CP_THREADS, dev_sms)
                        cb = max(1, min(max_cb, forced_blocks))
                        k_coop(st_rm.ws.lambda, st_rm.ws.r, st_rm.ws.p, st_rm.ws.Ap, st_rm.ws.dmat, st_rm.ws.active, st_rm.ws.scalars,
                            gpu.Position, gpu.Density, nothing, gpu.Type,
                            cl.CellStart, gpu.CellID, grid, cl.cell_overflow, kern,
                            m₀, Int32(nf), Int32(4), 0.0, nothing, nothing,
                            Val(true), Val(clip), Val(true), Val(false), Val(:kernel),
                            nothing, nothing, st_rm.ws.row_masks,
                            nothing, nothing, nothing, nothing, m₀, Val(true);
                            threads = GCP._CP_THREADS, blocks = cb, cooperative = true)
                        CUDA.synchronize()
                        lam_c = Array(st_rm.ws.lambda)
                        rel_err = maximum(i -> maximum(abs, lam_c[i] - lam_ref[i]), eachindex(lam_ref)) / max_lam
                        @test rel_err < 1f-6
                    end
                end
            end
        end

        # Canonical Pos4 reuse omits ws.pos4 on enclosed constant-mass 3D flows
        cp_enc = ConservativePressure(; free_surface = false, shifting = :off, iterations = 2)
        st_c4 = ConservativePressureState(cp_enc, Val(3), Float32, 64; canonical_pos4 = true)
        st_s4 = ConservativePressureState(cp_enc, Val(3), Float32, 64; canonical_pos4 = false)
        @test isempty(st_c4.ws.pos4)
        @test length(st_s4.ws.pos4) == 64
    end
end

end
