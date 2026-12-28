using Test
using CUDA
using LinearAlgebra: norm, dot, cross, Diagonal, diag, I, Symmetric, isposdef
using Random: MersenneTwister
using Statistics: mean
using StaticArrays
using SPHExampleGPU
using SPHExampleGPU.GPUCellGrid: CellListWorkspace, update_cell_list!
using SPHExampleGPU.ProduceHDFVTK.HDF5: h5open

@testset "GPU Matrix-Free PPE & ISPHTimeStepping" begin
    @test CUDA.functional()

    @testset "ISPH timestep reduction finalizes on a device scalar" begin
        T = Float32
        kernel = SPHKernelInstance{2, T}(WendlandC2(); h = T(0.1))
        constants = SimulationConstants{T}(2; dx = T(0.05), c₀ = T(20), g = T(9.81))
        velocity = CuArray(SVector{2, T}[SVector(T(0.2), T(0.1)), SVector(T(-0.4), T(0.3)), zero(SVector{2, T})])
        acceleration = CuArray(SVector{2, T}[SVector(T(0.5), T(-0.3)), SVector(T(0.1), T(0.2)), zero(SVector{2, T})])
        particle_type = CuArray(Int32[Int32(Fluid), Int32(Fluid), Int32(Fixed)])
        viscosity = Laminar(ν₀ = 0.01)
        scheme = ISPHTimeStepping()
        ws = SPHExampleGPU.GPUPPE.PPEWorkspace{T}(length(velocity))
        dt_device = CUDA.zeros(Float64, 1)

        expected = SPHExampleGPU.GPUPPE.compute_isph_dt(
            ws, velocity, acceleration, particle_type, kernel, constants, viscosity, scheme,
        )
        SPHExampleGPU.GPUPPE.compute_isph_dt_device!(
            ws, dt_device, velocity, acceleration, particle_type, kernel, constants, viscosity, scheme,
        )
        @test only(Array(dt_device)) ≈ expected rtol = 2e-7

        fixed_scheme = ISPHTimeStepping(fixed_dt = T(0.002))
        SPHExampleGPU.GPUPPE.compute_isph_dt_device!(
            ws, dt_device, velocity, acceleration, particle_type, kernel, constants, viscosity, fixed_scheme;
            dt_limit = 0.001,
        )
        @test only(Array(dt_device)) == 0.001
    end

    @testset "Low-level PCG divergence projection (2D closed box)" begin
        dx = 0.05f0
        h = 1.5f0 * dx
        kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = h)
        consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0f0, c₀ = 10.0f0)

        pos = SVector{2, Float32}[]
        vel = SVector{2, Float32}[]
        ptype = Int32[]
        for j in -3:23, i in -3:23
            x = i * dx
            y = j * dx
            is_fluid = (0 <= i <= 20) && (0 <= j <= 20)
            push!(pos, SVector{2, Float32}(x, y))
            s = is_fluid ? Float32(sin(pi * x) * sin(pi * y)) : 0.0f0
            push!(vel, SVector{2, Float32}(s, s))
            push!(ptype, is_fluid ? Int32(Fluid) : Int32(Fixed))
        end

        n = length(pos)
        d_pos = CuArray(pos)
        d_vel = CuArray(vel)
        d_ptype = CuArray(ptype)
        d_pos_s = similar(d_pos)
        d_vel_s = similar(d_vel)
        d_ptype_s = similar(d_ptype)
        d_acc = CUDA.zeros(SVector{2, Float32}, n)
        d_p = CUDA.zeros(Float32, n)

        grid_ws = CellListWorkspace{2, Float32}(n)
        update_cell_list!(grid_ws, d_pos, kernel.H⁻¹, (d_pos, d_vel, d_ptype), (d_pos_s, d_vel_s, d_ptype_s))
        d_pos, d_vel, d_ptype = d_pos_s, d_vel_s, d_ptype_s

        ws = PPEWorkspace{Float32}(n)
        dt = 0.005f0

        iters, rel_res = solve_ppe!(
            d_p, ws, d_pos, d_vel, d_ptype, grid_ws.CellStart, grid_ws.grid_dev,
            kernel, consts, dt; rtol = 1e-4, maxiter = 300,
        )
        @test iters > 0
        @test rel_res <= 1e-4

        d_inc_zero = CUDA.zeros(Float32, n)
        ws_inc_zero = PPEWorkspace{Float32}(n)
        inc_iters, inc_rel_res = solve_ppe!(
            d_inc_zero, ws_inc_zero, d_pos, d_vel, d_ptype, grid_ws.CellStart, grid_ws.grid_dev,
            kernel, consts, dt; rtol = 1e-4, maxiter = 300, incremental = true,
        )
        @test inc_iters > 0
        @test inc_rel_res <= 1e-4

        d_inc_warm = copy(d_inc_zero)
        ws_inc_warm = PPEWorkspace{Float32}(n)
        warm_iters, warm_rel_res = solve_ppe!(
            d_inc_warm, ws_inc_warm, d_pos, d_vel, d_ptype, grid_ws.CellStart, grid_ws.grid_dev,
            kernel, consts, dt; rtol = 1e-4, maxiter = 300,
            incremental = true, incremental_guess_is_zero = false,
        )
        @test warm_iters < inc_iters
        @test warm_rel_res <= 1e-4
        @test Array(d_inc_warm) ≈ Array(d_inc_zero) rtol = 2e-4 atol = 2e-5

        div_before = sqrt(Float64(sum(abs2, ws.b)))
        launch_ppe_project!(d_acc, d_p, d_pos, d_ptype, grid_ws.CellStart, grid_ws.grid_dev, kernel, consts.m₀, consts.ρ₀)
        @. d_vel = d_vel + dt * d_acc
        launch_ppe_rhs!(ws, d_pos, d_vel, d_ptype, grid_ws.CellStart, grid_ws.grid_dev, kernel, consts.m₀, consts.ρ₀, dt)
        div_after = sqrt(Float64(sum(abs2, ws.b)))

        @info "GPU PPE projection test" iters rel_res div_before div_after reduction = div_before / div_after
        @test div_after < 0.25 * div_before
    end

    @testset "ISPH temporal pressure guesses and adaptive tolerances" begin
        driver = SPHExampleGPU.SPHCellList
        @test ISPHTimeStepping().pressure_warm_start === :value
        for fused in (true, false)
            old = CuArray(Float32[2, 3, 4, 1f8])
            new = CuArray(Float32[1, -5, 7, 1])
            mask = CuArray(UInt8[0, 0, 1, 0])
            @cuda threads=32 driver._isph_add_pressure_increment_kernel!(new, old, mask, true, Int32(4), fused)
            @test Array(new) == Float32[3, 0, 0, 1f8]
            @test Array(old) == (fused ? Float32[1, -3, -4, 0] : Float32[2, 3, 4, 1f8])
        end
        tag_type = driver.ISPHParticleHistoryTag{Int32, UInt32}
        n = 3
        d_pressure = CuArray(Float32[10, -5, 2])
        d_history = CuArray(Float32[8, -10, 5])
        d_guess = CUDA.zeros(Float32, n)
        d_id = CuArray(Int32[1, 2, 3])
        d_type = CuArray([Fluid, Fluid, Fluid])
        d_group = CuArray(UInt32[1, 2, 3])
        d_tags = CuArray(tag_type[
            tag_type(Int32(1), Fluid, UInt32(1)),
            tag_type(Int32(2), Fluid, UInt32(99)),
            tag_type(Int32(30), Fluid, UInt32(3)),
        ])

        @cuda threads=32 blocks=1 driver._isph_full_pressure_guess_kernel!(
            d_guess, d_pressure, d_history, d_tags, d_id, d_type, d_group,
            0.5f0, true, true, Int32(n),
        )
        @test Array(d_guess) ≈ Float32[11, 0, 2]
        @test Array(d_history) == Float32[10, -5, 2]
        tags_after = Array(d_tags)
        @test tags_after[2].group_marker == UInt32(2)
        @test tags_after[3].id == Int32(3)

        d_increment_history = CuArray(Float32[4, -2, 10])
        d_increment_guess = CUDA.zeros(Float32, n)
        @cuda threads=32 blocks=1 driver._isph_incremental_pressure_guess_kernel!(
            d_increment_guess, d_increment_history, d_tags, d_id, d_type, d_group,
            0.5f0, true, Int32(n),
        )
        @test Array(d_increment_guess) ≈ Float32[2, -1, 5]

        @cuda threads=32 blocks=1 driver._isph_incremental_pressure_guess_kernel!(
            d_increment_guess, d_increment_history, d_tags, d_id, d_type, d_group,
            0.5f0, false, Int32(n),
        )
        @test all(iszero, Array(d_increment_guess))

        @testset "Balanced incremental pressure guesses" begin
            increments = Float32[5, 7, -3, 9, 9, 9, NaN, 4]
            d_retained = CuArray(Float32[5, 5, -2, 2, 2, 2, 2, Inf])
            d_scratch = CuArray(increments)
            ids = Int32.(eachindex(increments))
            types = fill(Fluid, length(increments))
            groups = UInt32.(ids)
            d_ids, d_types, d_groups = CuArray(ids), CuArray(types), CuArray(groups)
            tags = tag_type.(ids, types, groups)
            previous_tags = copy(tags)
            previous_tags[4] = tag_type(Int32(99), Fluid, groups[4])
            previous_tags[5] = tag_type(ids[5], Fixed, groups[5])
            previous_tags[6] = tag_type(ids[6], Fluid, UInt32(99))
            d_history_tags = CuArray(previous_tags)
            function balanced_guess(ratio; history_valid = true, device_dt = nothing, previous_dt = 1f0, records = nothing, slot = 0)
                copyto!(d_scratch, increments)
                copyto!(d_history_tags, previous_tags)
                @cuda threads=32 blocks=1 driver._isph_incremental_pressure_guess_kernel!(
                    d_scratch, d_scratch, d_history_tags, d_ids, d_types, d_groups,
                    ratio, history_valid, Int32(length(increments)), device_dt, previous_dt, records, slot, d_retained,
                )
                return Array(d_scratch)
            end
            @test all(iszero, balanced_guess(1f0; history_valid = false))
            @test Array(d_history_tags) == tags
            @test balanced_guess(0.25f0) == Float32[5, 6, -2.5, 0, 0, 0, 0, 0]
            live_dt = CuArray([0.375])
            @test balanced_guess(0.25f0; device_dt = live_dt, previous_dt = 0.25f0) == Float32[5, 11, -5, 0, 0, 0, 0, 0]
            records = CuArray([SPHExampleGPU.GPUPPE.ISPHStepRecord(dt, 0.0, 1, 1, 0) for dt in (0.5, 0.125, 0.375)])
            @test balanced_guess(0.25f0; device_dt = live_dt, previous_dt = 0.25f0, records, slot = 3) == Float32[5, 17, -8, 0, 0, 0, 0, 0]
            @test all(iszero, balanced_guess(1f0; device_dt = live_dt, previous_dt = Inf32))
            @test all(iszero, balanced_guess(1f0; device_dt = CuArray([NaN])))
        end

        mktempdir() do tmpdir
            dx_ws = 0.05f0
            pts_f = [SVector(x, y) for x in dx_ws:dx_ws:6*dx_ws for y in dx_ws:dx_ws:4*dx_ws]
            pts_w = vcat(
                [SVector(x, y) for x in -dx_ws:dx_ws:8*dx_ws for y in (-dx_ws, 0.0f0)],
                [SVector(x, y) for x in (-dx_ws, 0.0f0, 7*dx_ws, 8*dx_ws) for y in dx_ws:dx_ws:6*dx_ws],
            )
            geoms_ws = [
                SPHGeometry{2, Float32}(pts_w; Density = 1000.0f0, GroupMarker = 1, Type = Fixed),
                SPHGeometry{2, Float32}(pts_f; Density = 1000.0f0, GroupMarker = 2, Type = Fluid),
            ]
            consts_ws = SimulationConstants{Float32}(2; dx = dx_ws, ρ₀ = 1000.0f0, g = 9.81f0, c₀ = 20.0f0, CFL = 0.2f0)
            kern_ws = SPHKernelInstance{2, Float32}(WendlandC2(); dx = dx_ws)
            meta_check = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "ws_lazy", SaveLocation = tmpdir, SimulationTime = 0.01, OutputTimes = 0.01,
                VisualizeInParaview = false, OpenLogFile = false, TimeSteppingMode = ISPHTimeStepping(),
            )
            sp_check = AllocateDataStructures(geoms_ws, meta_check)
            gpu_check = upload_particles(sp_check, meta_check)
            st_check = driver.allocate_isph_state(gpu_check, Laminar(ν₀ = 1e-3); shifting = false)
            @test isempty(st_check.pressure_history)
            @test isempty(st_check.pressure_history_tags)

            # Incremental extrapolation keeps the last projection in scratch across sorts.
            m = length(gpu_check)
            perm = Int32.(circshift(1:m, 3))
            tags = driver.ISPHParticleHistoryTag.(Array(gpu_check.ID), Array(gpu_check.Type), Array(gpu_check.GroupMarker))
            st_check.pressure_history_tags = CuArray(tags)
            st_check.pressure_history_tags_scratch = similar(st_check.pressure_history_tags)
            st_check.pressure_history_valid = true
            copyto!(st_check.pressure, Float32.(1:m))
            copyto!(st_check.pressure_scratch, -Float32.(1:m))
            driver._reorder_isph_pressure!(st_check, CuArray(perm))
            @test Array(st_check.pressure) == perm
            @test Array(st_check.pressure_scratch) == -perm
            sorted_tags = tags[perm]
            @test Array(st_check.pressure_history_tags) == sorted_tags
            @test isempty(st_check.pressure_history)
            sorted_ids, sorted_types, sorted_groups = map(f -> CuArray(getproperty.(sorted_tags, f)), (:id, :particle_type, :group_marker))
            @cuda threads=32 blocks=cld(m, 32) driver._isph_incremental_pressure_guess_kernel!(
                st_check.pressure_scratch, st_check.pressure_scratch, st_check.pressure_history_tags,
                sorted_ids, sorted_types, sorted_groups, 2f0, true, Int32(m), nothing, 1f0, nothing, 0, st_check.pressure,
            )
            @test Array(st_check.pressure_scratch) == -7 .* perm

            for (ws_mode, inc_mode) in (
                (:value, false), (:value, true), (:extrapolate, false), (:extrapolate, true), (:balanced_extrapolate, true),
            )
                run_dir = joinpath(tmpdir, "$(ws_mode)_$(inc_mode)")
                mkpath(run_dir)
                balanced = ws_mode === :balanced_extrapolate
                end_time = balanced ? 0.007 : 0.008
                ts_ws = ISPHTimeStepping(
                    rtol = 1e-4, maxiter = 150, free_surface = true,
                    boundary_pressure_bc = :adami, shifting_strength = 0.0, fixed_dt = 0.002,
                    pressure_warm_start = ws_mode, pressure_incremental = inc_mode,
                    incremental_pressure_weight = balanced ? 0.5 : 1.0,
                )
                m_ws = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "ws_$(ws_mode)", SaveLocation = run_dir,
                    SimulationTime = end_time, OutputTimes = end_time,
                    VisualizeInParaview = false, OpenLogFile = false,
                    GPUUseGraph = true, GPUClipTimeStepToOutput = true, TimeSteppingMode = ts_ws,
                )
                sp_ws = AllocateDataStructures(geoms_ws, m_ws)
                log_ws = SimulationLogger(run_dir)
                res_ws = try
                    RunSimulation(
                        SimGeometry = geoms_ws, SimMetaData = m_ws, SimConstants = consts_ws,
                        SimLogger = log_ws, SimParticles = sp_ws, SimKernel = kern_ws,
                        SimViscosity = Laminar(ν₀ = 1e-3), SimDensityDiffusion = ZeroDensityDiffusion(),
                        SimTimeStepping = ts_ws,
                    )
                finally
                    isopen(log_ws.LoggerIo) && close(log_ws.LoggerIo)
                end
                @test res_ws.diagnostics.pcg.solves >= 4
                @test all(isfinite, sp_ws.Pressure)
            end

            balanced_opts = (pressure_warm_start = :balanced_extrapolate, fixed_dt = 0.002)
            balanced_scheme = ISPHTimeStepping(; balanced_opts..., pressure_incremental = true, incremental_pressure_weight = 0.5)
            refinement = VariableResolutionConfig(VariableResolutionBox((0.05, 0.05), (0.3, 0.2)); fine_geometry = geoms_ws)
            rejected = (
                (ISPHTimeStepping(fixed_dt = 0.002, pressure_warm_start = :invalid_mode), nothing, nothing, "Unsupported ISPH pressure_warm_start"),
                (ISPHTimeStepping(; balanced_opts..., incremental_pressure_weight = 0.5), nothing, nothing, "requires pressure_incremental = true"),
                (ISPHTimeStepping(; balanced_opts..., pressure_incremental = true), nothing, nothing, "incremental_pressure_weight = 0.5"),
                (balanced_scheme, DualGPUConfig(devices = (0, 0)), nothing, "not supported by the DualGPU solver"),
                (balanced_scheme, nothing, refinement, "not supported by variable-resolution ISPH"),
            )
            for (j, (ts_bad, dual, vr, expected)) in enumerate(rejected)
                bad_dir = joinpath(tmpdir, "bad_ws_$j")
                mkpath(bad_dir)
                m_bad = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "ws_bad", SaveLocation = bad_dir,
                    SimulationTime = 0.004, OutputTimes = 0.004,
                    VisualizeInParaview = false, OpenLogFile = false, TimeSteppingMode = ts_bad, VariableResolution = vr,
                )
                sp_bad = AllocateDataStructures(geoms_ws, m_bad)
                log_bad = SimulationLogger(bad_dir)
                try
                    @test_throws expected RunSimulation(
                        SimGeometry = geoms_ws, SimMetaData = m_bad, SimConstants = consts_ws,
                        SimLogger = log_bad, SimParticles = sp_bad, SimKernel = kern_ws,
                        SimViscosity = Laminar(ν₀ = 1e-3), SimDensityDiffusion = ZeroDensityDiffusion(),
                        SimTimeStepping = ts_bad, SimDualGPU = dual,
                    )
                finally
                    isopen(log_bad.LoggerIo) && close(log_bad.LoggerIo)
                end
            end
        end

        adaptive_rtol = driver._isph_effective_rtol
        base_rtol = 1e-4
        relaxed_rtol = 10 * base_rtol
        @test adaptive_rtol(base_rtol, NaN, 0, 0.5, 1.0) ≈ relaxed_rtol
        @test adaptive_rtol(base_rtol, 5e-4, 3, 0.5, 1.0) ≈ relaxed_rtol
        steady_rtol = adaptive_rtol(base_rtol, 5e-4, 3, 1.0, 1.0)
        @test base_rtol < steady_rtol < relaxed_rtol
        @test adaptive_rtol(base_rtol, 2e-3, 3, 1.0, 1.0) == base_rtol
    end

    @testset "WCSPH zero-overhead Pressure buffer check" begin
        pts = [SVector(0.0f0, 0.0f0), SVector(0.1f0, 0.0f0)]
        geoms = [SPHGeometry{2, Float32}(pts; Density = 1000.0f0, GroupMarker = 1, Type = Fluid)]
        meta_wc = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "wc_check", SaveLocation = mktempdir(),
        )
        sp_wc = AllocateDataStructures(geoms, meta_wc)
        @test !hasproperty(sp_wc, :Pressure)
        gpu_wc = upload_particles(sp_wc, meta_wc)
        @test !hasproperty(gpu_wc, :Pressure)
        @test !hasproperty(gpu_wc.scratch, :Pressure)
    end

    @testset "RunSimulation 2D Hydrostatic Free-Surface Tank + Adami BC + Probe + VTKHDF" begin
        dx = 0.05
        h = 1.5 * dx
        nx, ny = 12, 10
        walls = SVector{2, Float64}[]
        fluid = SVector{2, Float64}[]
        for j in -3:(ny + 4), i in -3:(nx + 2)
            p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
            if j < 0 || i < 0 || i >= nx
                j <= ny + 2 && push!(walls, p)
            elseif j < ny
                push!(fluid, p)
            end
        end
        geoms = [
            SPHGeometry{2, Float32}(fluid; Density = 1000.0f0, GroupMarker = 1, Type = Fluid),
            SPHGeometry{2, Float32}(walls; Density = 1000.0f0, GroupMarker = 2, Type = Fixed),
        ]
        save_dir = mktempdir()
        meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "isph_hydro",
            SaveLocation = save_dir,
            SimulationTime = 0.05,
            OutputTimes = 0.025,
            OutputVariables = ["Density", "Pressure", "Velocity", "Acceleration", "Type", "GroupMarker"],
            ExportSingleVTKHDF = true,
            VisualizeInParaview = false,
            OpenLogFile = false,
            GPUClipTimeStepToOutput = true,
            TimeSteppingMode = ISPHTimeStepping(
                rtol = 1e-4,
                maxiter = 200,
                free_surface = true,
                free_surface_threshold = 0.75,
                density_invariant = true,
                density_relaxation = 0.01,
                boundary_pressure_bc = :adami,
                shifting_strength = 0.2,
                fixed_dt = 0.005,
            ),
        )
        consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 10.0)
        kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(h))
        logger = SimulationLogger(save_dir)
        sp = AllocateDataStructures(geoms, meta)
        @test hasproperty(sp, :Pressure)
        probes = MeasurementConfig(
            pressure_probes = [MeasurementProbe("BottomCenter", SVector(0.3, 0.075))],
        )
        res = RunSimulation(
            SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
            SimLogger = logger, SimParticles = sp, SimKernel = kernel,
            SimViscosity = Laminar(ν₀ = 0.01),
            SimDensityDiffusion = ZeroDensityDiffusion(),
            SimTimeStepping = meta.TimeSteppingMode,
            SimMeasurements = probes,
        )
        isopen(logger.LoggerIo) && close(logger.LoggerIo)
        @test res.final_state.iteration >= 10
        vtk_path = joinpath(save_dir, "isph_hydro.vtkhdf")
        @test isfile(vtk_path)
        h5open(vtk_path, "r") do f
            root = haskey(f, "VTKHDF/Particles") ? f["VTKHDF/Particles"] : f["VTKHDF"]
            p_all = read(root["PointData/Pressure"])
            t_all = read(root["PointData/Type"])
            pts = read(root["Points"])
            n_last = Int(read(root["NumberOfPoints"])[end])
            off = Int(read(root["Steps/PointOffsets"])[end])
            cols = (off + 1):(off + n_last)
            p_f = [p_all[k] for k in cols if t_all[k] == Int(Fluid)]
            y_f = [pts[2, k] for k in cols if t_all[k] == Int(Fluid)]
            @test all(isfinite, p_f)
            # Hydrostatic pressure at bottom (~1000 * 9.81 * 0.45 ≈ 4414 Pa) > top (~0 Pa)
            p_bot = sum(p for (p, y) in zip(p_f, y_f) if y < 0.12) / count(<(0.12), y_f)
            p_top = sum(p for (p, y) in zip(p_f, y_f) if y > 0.42) / count(>(0.42), y_f)
            @info "ISPH 2D Hydrostatic check" p_bot p_top expected_bot = 1000.0 * 9.81 * 0.425
            @test p_bot > 2500.0
            @test abs(p_top) < 800.0
            @test p_bot > p_top
        end
    end

    @testset "RunSimulation 2D PeriodicBox + All Viscosity Models" begin
        dx = 0.1
        h = 1.5 * dx
        nx, ny = 10, 10
        fluid = [SVector((i + 0.5) * dx, (j + 0.5) * dx) for j in 0:(ny - 1), i in 0:(nx - 1)] |> vec
        vels = [SVector(Float32(sin(2pi * p[1]) * cos(2pi * p[2])),
                        Float32(-cos(2pi * p[1]) * sin(2pi * p[2]))) for p in fluid]
        for visc in (ZeroViscosity(), Laminar(ν₀ = 0.01), MonaghanGingold(ν₀ = 0.01),
                     ArtificialViscosity(α = 0.05), LaminarSPS(ν₀ = 0.01))
            geoms = [SPHGeometry{2, Float32}(fluid; Density = 1000.0f0, GroupMarker = 1, Type = Fluid)]
            save_dir = mktempdir()
            meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "isph_per",
                SaveLocation = save_dir,
                SimulationTime = 0.02,
                OutputTimes = 0.02,
                OutputVariables = ["Pressure", "Velocity"],
                ExportSingleVTKHDF = true,
                VisualizeInParaview = false,
                OpenLogFile = false,
                GPUClipTimeStepToOutput = true,
                Periodicity = PeriodicBox{2}((0.0, 0.0), (1.0, 1.0)),
            )
            consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 0.0, c₀ = 10.0)
            kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(h))
            logger = SimulationLogger(save_dir)
            sp = AllocateDataStructures(geoms, meta)
            sp.Velocity .= vels
            res = RunSimulation(
                SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
                SimLogger = logger, SimParticles = sp, SimKernel = kernel,
                SimViscosity = visc,
                SimDensityDiffusion = ZeroDensityDiffusion(),
                SimTimeStepping = ISPHTimeStepping(rtol = 1e-3, maxiter = 80, fixed_dt = 0.005),
            )
            isopen(logger.LoggerIo) && close(logger.LoggerIo)
            @test res.final_state.iteration >= 4
            @test all(v -> all(isfinite, v), sp.Velocity)
        end
    end

    @testset "RunSimulation 2D SimMotion + GPUBoundaryForces + ExportGridCells" begin
        dx = 0.1
        h = 1.5 * dx
        nx, ny = 12, 8
        walls = SVector{2, Float64}[]
        fluid = SVector{2, Float64}[]
        body = SVector{2, Float64}[]
        for j in -3:(ny + 2), i in -3:(nx + 2)
            p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
            if !(0 <= i < nx && 0 <= j < ny)
                push!(walls, p)
            elseif 3 <= i <= 4 && 3 <= j <= 4
                push!(body, p)
            else
                push!(fluid, p)
            end
        end
        geoms = [
            SPHGeometry{2, Float32}(fluid; Density = 1000.0f0, GroupMarker = 1, Type = Fluid),
            SPHGeometry{2, Float32}(walls; Density = 1000.0f0, GroupMarker = 2, Type = Fixed),
            SPHGeometry{2, Float32}(body; Density = 1000.0f0, GroupMarker = 3, Type = Moving),
        ]
        motion = PrescribedMotion(
            3;
            translation = SampledTrajectory([0.0, 0.1], [SVector(0.0, 0.0), SVector(0.05, 0.0)];
                velocities = [SVector(0.5, 0.0), SVector(0.5, 0.0)]),
        )
        save_dir = mktempdir()
        meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "isph_motion",
            SaveLocation = save_dir,
            SimulationTime = 0.02,
            OutputTimes = 0.02,
            OutputVariables = ["Pressure", "Velocity", "Acceleration", "Type", "GroupMarker"],
            ExportSingleVTKHDF = true,
            ExportGridCells = true,
            GPUBoundaryForces = true,
            VisualizeInParaview = false,
            OpenLogFile = false,
            GPUClipTimeStepToOutput = true,
        )
        consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 0.0, c₀ = 10.0)
        kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(h))
        logger = SimulationLogger(save_dir)
        sp = AllocateDataStructures(geoms, meta)
        res = RunSimulation(
            SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
            SimLogger = logger, SimParticles = sp, SimKernel = kernel,
            SimViscosity = Laminar(ν₀ = 0.01),
            SimDensityDiffusion = ZeroDensityDiffusion(),
            SimMotion = motion,
            SimTimeStepping = ISPHTimeStepping(rtol = 1e-3, maxiter = 100, fixed_dt = 0.005),
        )
        isopen(logger.LoggerIo) && close(logger.LoggerIo)
        @test res.final_state.iteration >= 4
        # Body particles moved and experienced nonzero drag acceleration
        body_idx = findall(==(Moving), sp.Type)
        @test !isempty(body_idx)
        body_fx = sum(sp.Acceleration[i][1] for i in body_idx)
        @test isfinite(body_fx) && body_fx < 0.0
    end

    @testset "RunSimulation 3D Free-Surface Gravity Box + Density-Invariant + Adami BC" begin
        dx = 0.1
        h = 1.5 * dx
        nx, ny, nz = 5, 5, 5
        walls = SVector{3, Float64}[]
        fluid = SVector{3, Float64}[]
        for k in -2:(nz + 1), j in -2:(ny + 1), i in -2:(nx + 1)
            p = SVector((i + 0.5) * dx, (j + 0.5) * dx, (k + 0.5) * dx)
            if k < 0 || i < 0 || i >= nx || j < 0 || j >= ny
                k <= nz && push!(walls, p)
            elseif k < nz
                push!(fluid, p)
            end
        end
        geoms = [
            SPHGeometry{3, Float32}(fluid; Density = 1000.0f0, GroupMarker = 1, Type = Fluid),
            SPHGeometry{3, Float32}(walls; Density = 1000.0f0, GroupMarker = 2, Type = Fixed),
        ]
        save_dir = mktempdir()
        meta = SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "isph_3d",
            SaveLocation = save_dir,
            SimulationTime = 0.02,
            OutputTimes = 0.02,
            OutputVariables = ["Pressure", "Velocity", "Type"],
            ExportSingleVTKHDF = true,
            VisualizeInParaview = false,
            OpenLogFile = false,
            GPUClipTimeStepToOutput = true,
        )
        consts = SimulationConstants{Float32}(3; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 10.0)
        kernel = SPHKernelInstance{3, Float32}(WendlandC2(); h = Float32(h))
        logger = SimulationLogger(save_dir)
        sp = AllocateDataStructures(geoms, meta)
        res = RunSimulation(
            SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
            SimLogger = logger, SimParticles = sp, SimKernel = kernel,
            SimViscosity = Laminar(ν₀ = 0.01),
            SimDensityDiffusion = ZeroDensityDiffusion(),
            SimTimeStepping = ISPHTimeStepping(
                rtol = 1e-3, maxiter = 100, free_surface = true,
                density_invariant = true, boundary_pressure_bc = :adami, fixed_dt = 0.005,
            ),
        )
        isopen(logger.LoggerIo) && close(logger.LoggerIo)
        @test res.final_state.iteration >= 4
        @test all(v -> all(isfinite, v), sp.Velocity)
    end

    @testset "RunSimulation 2D Floating Rigid Body in ISPH" begin
        dx = 0.05
        h = 1.5 * dx
        nx, ny = 12, 10
        walls = SVector{2, Float64}[]
        fluid = SVector{2, Float64}[]
        flt = SVector{2, Float64}[]
        for j in -3:(ny + 2), i in -3:(nx + 2)
            p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
            if j < 0 || i < 0 || i >= nx
                push!(walls, p)
            elseif 5 <= i <= 6 && 6 <= j <= 7
                push!(flt, p)
            elseif j < ny
                push!(fluid, p)
            end
        end
        geoms = [
            SPHGeometry{2, Float32}(fluid; Density = 1000.0f0, GroupMarker = 1, Type = Fluid),
            SPHGeometry{2, Float32}(walls; Density = 1000.0f0, GroupMarker = 2, Type = Fixed),
            SPHGeometry{2, Float32}(flt; Density = 500.0f0, GroupMarker = 3, Type = Floating,
                Floating = FloatingDetails(RelativeWeight = 0.5f0)),
        ]
        save_dir = mktempdir()
        meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "isph_float",
            SaveLocation = save_dir,
            SimulationTime = 0.025,
            OutputTimes = 0.025,
            OutputVariables = ["Pressure", "Velocity", "Type"],
            ExportSingleVTKHDF = true,
            VisualizeInParaview = false,
            OpenLogFile = false,
            GPUClipTimeStepToOutput = true,
        )
        consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 10.0)
        kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(h))
        logger = SimulationLogger(save_dir)
        sp = AllocateDataStructures(geoms, meta)
        res = RunSimulation(
            SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
            SimLogger = logger, SimParticles = sp, SimKernel = kernel,
            SimViscosity = Laminar(ν₀ = 0.01),
            SimDensityDiffusion = ZeroDensityDiffusion(),
            SimTimeStepping = ISPHTimeStepping(
                rtol = 1e-3, maxiter = 120, free_surface = true,
                boundary_pressure_bc = :adami, fixed_dt = 0.005,
            ),
        )
        isopen(logger.LoggerIo) && close(logger.LoggerIo)
        @test res.final_state.iteration >= 5
        @test all(x -> all(isfinite, x), sp.Position)
        @test all(v -> all(isfinite, v), sp.Velocity)
    end

    @testset "2nd-order Taylor velocity correction on ISPH shifting (2D/3D, Float32/Float64)" begin
        for D in (2, 3), T in (Float32, Float64)
            rng = MersenneTwister(42)
            dx = T(0.1)
            h = T(1.5) * dx
            kernel = SPHKernelInstance{D, T}(WendlandC2(); h = h)
            consts = SimulationConstants{T}(D; dx = dx, ρ₀ = T(1000.0), c₀ = T(10.0))
            N = D == 2 ? 12 : 7
            pos = SVector{D, T}[]
            ptype = Int32[]
            if D == 2
                for j in -3:(N + 2), i in -3:(N + 2)
                    is_f = (0 <= i < N) && (0 <= j < N)
                    jit = is_f ? SVector{2, T}(T(0.18 * (rand(rng) - 0.5)) * dx, T(0.18 * (rand(rng) - 0.5)) * dx) : zero(SVector{2, T})
                    push!(pos, SVector{2, T}((i + T(0.5)) * dx, (j + T(0.5)) * dx) + jit)
                    push!(ptype, is_f ? Int32(Fluid) : Int32(Fixed))
                end
            else
                for k in -2:(N + 1), j in -2:(N + 1), i in -2:(N + 1)
                    is_f = (0 <= i < N) && (0 <= j < N) && (0 <= k < N)
                    jit = is_f ? SVector{3, T}(T(0.18 * (rand(rng) - 0.5)) * dx, T(0.18 * (rand(rng) - 0.5)) * dx, T(0.18 * (rand(rng) - 0.5)) * dx) : zero(SVector{3, T})
                    push!(pos, SVector{3, T}((i + T(0.5)) * dx, (j + T(0.5)) * dx, (k + T(0.5)) * dx) + jit)
                    push!(ptype, is_f ? Int32(Fluid) : Int32(Fixed))
                end
            end
            A = D == 2 ? SMatrix{2, 2, T}(T(1.3), T(-0.7), T(2.1), T(-1.3)) :
                         SMatrix{3, 3, T}(T(1.2), T(-0.5), T(0.4), T(0.8), T(-0.9), T(0.3), T(-0.6), T(0.7), T(-0.3))
            v0 = D == 2 ? SVector{2, T}(T(0.4), T(-0.2)) : SVector{3, T}(T(0.4), T(-0.2), T(0.1))
            vel = [v0 + A * p for p in pos]
            n = length(pos)
            grid_ws = CellListWorkspace{D, T}(n)
            d_pos0 = CuArray(pos); d_vel0 = CuArray(vel); d_pt0 = CuArray(ptype)
            d_pos_s = similar(d_pos0); d_vel_s = similar(d_vel0); d_pt_s = similar(d_pt0)
            update_cell_list!(grid_ws, d_pos0, kernel.H⁻¹, (d_pos0, d_vel0, d_pt0), (d_pos_s, d_vel_s, d_pt_s))
            ws = PPEWorkspace{T}(n)
            d_sh = CUDA.zeros(SVector{D, T}, n)
            d_vsh = CUDA.zeros(SVector{D, T}, n)
            sc = T(0.5) * h * h
            ms = T(0.1) * dx

            # 1st-order (no velocity correction) vs 2nd-order Taylor correction
            dp0 = copy(d_pos_s); dv0 = copy(d_vel_s)
            launch_isph_shift!(d_sh, d_vsh, ws, dp0, dv0, d_pt_s, grid_ws.CellStart, grid_ws.grid_dev,
                kernel, consts.m₀, consts.ρ₀, sc, ms; velocity_correction = false)
            dp1 = copy(d_pos_s); dv1 = copy(d_vel_s)
            launch_isph_shift!(d_sh, d_vsh, ws, dp1, dv1, d_pt_s, grid_ws.CellStart, grid_ws.grid_dev,
                kernel, consts.m₀, consts.ρ₀, sc, ms; velocity_correction = true)

            hp0 = Array(dp0); hv0 = Array(dv0)
            hp1 = Array(dp1); hv1 = Array(dv1)
            hp_ref = Array(d_pos_s); hv_ref = Array(d_vel_s); hpt = Array(d_pt_s)
            fidx = findall(==(Int32(Fluid)), hpt)
            widx = findall(!=(Int32(Fluid)), hpt)
            err_no_corr = maximum(norm(hv0[k] - (v0 + A * hp0[k])) for k in fidx)
            err_taylor = maximum(norm(hv1[k] - (v0 + A * hp1[k])) for k in fidx)
            @test err_no_corr > T(1e-3)
            @test err_taylor < (T === Float32 ? 1e-5 : 1e-12)
            # Non-fluid particles must stay bit-exact unchanged
            @test all(k -> hp1[k] == hp_ref[k] && hv1[k] == hv_ref[k], widx)
        end

        # Backward-compatible 11-arg signature shifts positions without requiring Velocity
        dx = 0.1f0; h = 1.5f0 * dx
        kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = h)
        consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0f0, c₀ = 10.0f0)
        pos_b = [SVector{2, Float32}((i + 0.5f0 + (i == 4 && j == 4 ? 0.2f0 : 0.0f0)) * dx, (j + 0.5f0) * dx) for j in 0:7, i in 0:7] |> vec
        pt_b = fill(Int32(Fluid), length(pos_b))
        d_pb = CuArray(pos_b); d_ptb = CuArray(pt_b)
        d_pbs = similar(d_pb); d_ptbs = similar(d_ptb)
        gws = CellListWorkspace{2, Float32}(length(pos_b))
        update_cell_list!(gws, d_pb, kernel.H⁻¹, (d_pb, d_ptb), (d_pbs, d_ptbs))
        d_pb_before = copy(d_pbs)
        ws_b = PPEWorkspace{Float32}(length(pos_b))
        d_shb = CUDA.zeros(SVector{2, Float32}, length(pos_b))
        launch_isph_shift!(d_shb, ws_b, d_pbs, d_ptbs, gws.CellStart, gws.grid_dev,
            kernel, consts.m₀, consts.ρ₀, 0.5f0 * h * h, 0.1f0 * dx)
        @test maximum(norm, Array(d_pbs) .- Array(d_pb_before)) > 1e-4

        # Spatial refinement on smooth nonlinear periodic Taylor-Green field: +2 orders with Taylor remap
        v_tg(x) = SVector{2, Float64}(sin(2pi * x[1]) * cos(2pi * x[2]), -cos(2pi * x[1]) * sin(2pi * x[2]))
        rmses = Dict{Bool, Vector{Float64}}(false => Float64[], true => Float64[])
        for vc in (false, true), N in (16, 32, 64)
            dx_n = 1.0 / N; h_n = 1.5 * dx_n
            kn = SPHKernelInstance{2, Float64}(WendlandC2(); h = h_n)
            cn = SimulationConstants{Float64}(2; dx = dx_n, ρ₀ = 1000.0, c₀ = 10.0)
            per_n = PeriodicBox{2}((0.0, 0.0), (1.0, 1.0))
            pts = [SVector{2, Float64}((i + 0.5 + 0.2 * sin(2pi * (i + 0.5) / N)) * dx_n,
                                       (j + 0.5 + 0.2 * cos(2pi * (j + 0.5) / N)) * dx_n)
                   for j in 0:(N - 1), i in 0:(N - 1)] |> vec
            vels = [v_tg(p) for p in pts]
            pt = fill(Int32(Fluid), length(pts))
            g = CellListWorkspace{2, Float64}(length(pts))
            dp = CuArray(pts); dv = CuArray(vels); dpt = CuArray(pt)
            dps = similar(dp); dvs = similar(dv); dpts = similar(dpt)
            update_cell_list!(g, dp, kn.H⁻¹, (dp, dv, dpt), (dps, dvs, dpts))
            w = PPEWorkspace{Float64}(length(pts))
            sh = CUDA.zeros(SVector{2, Float64}, length(pts))
            vsh = CUDA.zeros(SVector{2, Float64}, length(pts))
            launch_isph_shift!(sh, vsh, w, dps, dvs, dpts, g.CellStart, g.grid_dev,
                kn, cn.m₀, cn.ρ₀, 0.5 * h_n * h_n, 0.2 * dx_n;
                velocity_correction = vc, periodicity = per_n)
            hp = Array(dps); hv = Array(dvs)
            push!(rmses[vc], sqrt(mean(sum(abs2, hv[k] - v_tg(hp[k])) for k in eachindex(hp))))
        end
        order_1st = log2(rmses[false][2] / rmses[false][3])
        order_2nd = log2(rmses[true][2] / rmses[true][3])
        @test order_2nd > order_1st + 1.5
        @test rmses[true][3] < 0.01 * rmses[false][3]
    end

    @testset "Clearance-aware wall-normal projection near boundaries (2D & 3D)" begin
        for D in (2, 3)
            T = Float32
            dx = T(0.05)
            h = T(1.5) * dx
            kernel = SPHKernelInstance{D, T}(WendlandC2(); h = h)
            consts = SimulationConstants{T}(D; dx = dx, ρ₀ = T(1000.0), c₀ = T(10.0))
            pos = SVector{D, T}[]
            ptype = Int32[]
            if D == 2
                # Thin 1-layer floor at j=-1 creates raw shift into wall (-y); perturb (i=6, j=0) in x
                for j in -1:8, i in 0:12
                    xoff = (j == 0 && i == 6) ? T(0.25) * dx : zero(T)
                    push!(pos, SVector{2, T}((i + T(0.5)) * dx + xoff, (j + T(0.5)) * dx))
                    push!(ptype, j >= 0 ? Int32(Fluid) : Int32(Fixed))
                end
            else
                for k in -1:6, j in 0:8, i in 0:8
                    xoff = (k == 0 && i == 4 && j == 4) ? T(0.25) * dx : zero(T)
                    push!(pos, SVector{3, T}((i + T(0.5)) * dx + xoff, (j + T(0.5)) * dx, (k + T(0.5)) * dx))
                    push!(ptype, k >= 0 ? Int32(Fluid) : Int32(Fixed))
                end
            end
            vel = [D == 2 ? SVector{2, T}(T(5) * p[2], zero(T)) : SVector{3, T}(T(5) * p[3], zero(T), zero(T)) for p in pos]
            n = length(pos)
            gws = CellListWorkspace{D, T}(n)
            dp0 = CuArray(pos); dv0 = CuArray(vel); dpt0 = CuArray(ptype)
            dps = similar(dp0); dvs = similar(dv0); dpts = similar(dpt0)
            update_cell_list!(gws, dp0, kernel.H⁻¹, (dp0, dv0, dpt0), (dps, dvs, dpts))
            ws = PPEWorkspace{T}(n)
            d_sh = CUDA.zeros(SVector{D, T}, n)
            d_vsh = CUDA.zeros(SVector{D, T}, n)
            target = D == 2 ? SVector{2, T}(T(6.75) * dx, T(0.5) * dx) : SVector{3, T}(T(4.75) * dx, T(4.5) * dx, T(0.5) * dx)
            hp_ref = Array(dps)
            idx = argmin([norm(hp_ref[k] - target) for k in eachindex(hp_ref)])

            dp_raw = copy(dps); dv_raw = copy(dvs)
            launch_isph_shift!(d_sh, d_vsh, ws, dp_raw, dv_raw, dpts, gws.CellStart, gws.grid_dev,
                kernel, consts.m₀, consts.ρ₀, T(0.5) * h * h, T(0.1) * dx;
                velocity_correction = true, wall_normal_projection = false)
            sh_raw = Array(d_sh)[idx]

            dp_prj = copy(dps); dv_prj = copy(dvs)
            launch_isph_shift!(d_sh, d_vsh, ws, dp_prj, dv_prj, dpts, gws.CellStart, gws.grid_dev,
                kernel, consts.m₀, consts.ρ₀, T(0.5) * h * h, T(0.1) * dx;
                velocity_correction = true, wall_normal_projection = true)
            sh_prj = Array(d_sh)[idx]
            v_prj = Array(dv_prj)[idx]
            p_prj = Array(dp_prj)[idx]

            # Raw shift dives into the thin floor; projection kills inward normal shift while keeping tangential shift
            @test sh_raw[D] < -1e-3
            @test abs(sh_prj[D]) < 1e-4 * abs(sh_raw[D]) + 1e-5
            @test abs(sh_prj[1]) > 1e-3
            # Remapped Couette velocity matches exact linear shear at shifted position
            v_exact_prj = D == 2 ? SVector{2, T}(T(5) * p_prj[2], zero(T)) : SVector{3, T}(T(5) * p_prj[3], zero(T), zero(T))
            @test norm(v_prj - v_exact_prj) < 1e-4
        end

        # Compressed particle (d_n = 0.7 dx) next to a full wall keeps restorative outward shift (+y)
        dx = 0.05f0; h = 1.5f0 * dx
        kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = h)
        consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0f0, c₀ = 10.0f0)
        pos_c = SVector{2, Float32}[]; pt_c = Int32[]
        for j in -3:8, i in 0:12
            y = (j == 0 && i == 6) ? 0.2f0 * dx : (j + 0.5f0) * dx # 0.7 dx from j=-1 wall at -0.5 dx
            push!(pos_c, SVector{2, Float32}((i + 0.5f0) * dx, y))
            push!(pt_c, j >= 0 ? Int32(Fluid) : Int32(Fixed))
        end
        vel_c = [SVector{2, Float32}(2.0f0 * p[2], 0.0f0) for p in pos_c]
        gws_c = CellListWorkspace{2, Float32}(length(pos_c))
        dpc = CuArray(pos_c); dvc = CuArray(vel_c); dptc = CuArray(pt_c)
        dpcs = similar(dpc); dvcs = similar(dvc); dptcs = similar(dptc)
        update_cell_list!(gws_c, dpc, kernel.H⁻¹, (dpc, dvc, dptc), (dpcs, dvcs, dptcs))
        wsc = PPEWorkspace{Float32}(length(pos_c))
        d_shc = CUDA.zeros(SVector{2, Float32}, length(pos_c))
        d_vshc = CUDA.zeros(SVector{2, Float32}, length(pos_c))
        hp_c0 = Array(dpcs)
        ic = argmin([norm(hp_c0[k] - SVector{2, Float32}(6.5f0 * dx, 0.2f0 * dx)) for k in eachindex(hp_c0)])
        launch_isph_shift!(d_shc, d_vshc, wsc, dpcs, dvcs, dptcs, gws_c.CellStart, gws_c.grid_dev,
            kernel, consts.m₀, consts.ρ₀, 0.5f0 * h * h, 0.1f0 * dx;
            velocity_correction = true, wall_normal_projection = true)
        @test Array(d_shc)[ic][2] > 1e-3
        # Free-surface marked particle gets zero position and zero velocity shift
        fill!(wsc.free_surface, UInt8(1))
        dp_fs0 = copy(dpcs); dv_fs0 = copy(dvcs)
        launch_isph_shift!(d_shc, d_vshc, wsc, dpcs, dvcs, dptcs, gws_c.CellStart, gws_c.grid_dev,
            kernel, consts.m₀, consts.ρ₀, 0.5f0 * h * h, 0.1f0 * dx;
            free_surface = true, velocity_correction = true, wall_normal_projection = true)
        @test Array(dpcs) == Array(dp_fs0)
        @test Array(dvcs) == Array(dv_fs0)
    end

    @testset "RunSimulation ISPH Open Boundaries (OpenChannel 2D/3D + ImpingingJet)" begin
        # 1. 2D uniform OpenChannel (p_out = 0, Float32) & pressurized duct (p_out = 500 Pa, Float64, emission on final step)
        let
            dx = 0.01; h = 0.02
            water = [SVector(Float64(x), Float64(y)) for x in 0.005:0.01:0.995 for y in 0.01:0.01:0.2]
            inlet = [SVector(-0.005, Float64(y)) for y in 0.01:0.01:0.2]
            outlet = [SVector(1.005, Float64(y)) for y in 0.01:0.01:0.2]
            geom0 = [SPHGeometry{2, Float32}(pts; Density = 1000, Type = Fluid, GroupMarker = m)
                     for (m, pts) in enumerate((water, inlet, outlet))]
            flow = OpenChannel{Float32}(Inlet = -0.005, Outlet = 1.005, WaterLevel = 0.2, Velocity = 1.0,
                Spacing = dx, Duration = 0.055, OutletLayers = 5)
            geoms = open_channel_geometry(geom0, flow)
            dir = mktempdir()
            meta = SimulationMetaData{2, Float32}(SimulationName = "isph_open_u0", SaveLocation = dir,
                SimulationTime = 0.055, OutputTimes = 0.055, VisualizeInParaview = false, OpenLogFile = false,
                GPUClipTimeStepToOutput = true, GPUDoublePosition = true,
                TimeSteppingMode = ISPHTimeStepping(rtol = 1e-4, maxiter = 150, shifting_strength = 0.0, fixed_dt = 0.0025))
            consts = SimulationConstants{Float32}(2; dx = dx, g = 0.0, c₀ = 20.0)
            kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(h))
            logger = SimulationLogger(dir)
            sp = AllocateDataStructures(geoms, meta)
            res = redirect_stdout(devnull) do
                RunSimulation(SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
                    SimParticles = sp, SimLogger = logger, SimKernel = kernel,
                    SimViscosity = ZeroViscosity(), SimDensityDiffusion = ZeroDensityDiffusion(),
                    SimTimeStepping = meta.TimeSteppingMode, SimOpenBoundaries = flow)
            end
            isopen(logger.LoggerIo) && close(logger.LoggerIo)
            st = res.final_state.open_boundary
            p = res.final_state.particles
            fl = findall(==(Fluid), p.Type)
            @test res.final_state.complete
            @test st.emitted_particles == 100
            @test st.retired_particles > 0
            @test st.active_fluid == st.initial_active_fluid + st.emitted_particles - st.retired_particles
            @test maximum(norm(v - SVector{2, Float32}(1, 0)) for v in p.Velocity[fl]) < 1e-6
            @test maximum(abs, p.Pressure[fl]) < 1e-4
            @test all(k -> p.Position[k][1] <= flow.outlet + flow.outlet_layers * flow.spacing + 1e-8, fl)
        end

        let
            dx = 0.02; h = 1.5 * dx; H = 0.2; L = 0.6; U = 1.0
            ys = [(j + 0.5) * dx for j in 0:9]
            water = [SVector(Float64(x), y) for x in dx:dx:(L - dx) for y in ys]
            inlet = [SVector(0.0, y) for y in ys]
            outlet = [SVector(L, y) for y in ys]
            geom0 = [
                SPHGeometry{2, Float64}(water; Density = 1000, Type = Fluid, GroupMarker = 1),
                SPHGeometry{2, Float64}(inlet; Density = 1000, Type = Fluid, GroupMarker = 2),
                SPHGeometry{2, Float64}(outlet; Density = 1000, Type = Fluid, GroupMarker = 3),
            ]
            flow = OpenChannel{Float64}(Inlet = 0.0, Outlet = L, WaterLevel = H, Velocity = U,
                Spacing = dx, Duration = 0.1, InletLayers = 5, OutletLayers = 6, OutletPressure = 500.0)
            geoms = open_channel_geometry(geom0, flow)
            dir = mktempdir()
            meta = SimulationMetaData{2, Float64}(SimulationName = "isph_open_p500", SaveLocation = dir,
                SimulationTime = 0.04, OutputTimes = 0.04, VisualizeInParaview = false, OpenLogFile = false,
                GPUClipTimeStepToOutput = true,
                TimeSteppingMode = ISPHTimeStepping(rtol = 1e-7, maxiter = 600, shifting_strength = 0.0,
                    pressure_gradient = :difference, fixed_dt = 0.005))
            consts = SimulationConstants{Float64}(2; dx = dx, g = 0.0, c₀ = 20.0)
            kernel = SPHKernelInstance{2, Float64}(WendlandC2(); h = h)
            logger = SimulationLogger(dir)
            sp = AllocateDataStructures(geoms, meta)
            res = redirect_stdout(devnull) do
                RunSimulation(SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
                    SimParticles = sp, SimLogger = logger, SimKernel = kernel,
                    SimViscosity = ZeroViscosity(), SimDensityDiffusion = ZeroDensityDiffusion(),
                    SimTimeStepping = meta.TimeSteppingMode, SimOpenBoundaries = flow)
            end
            isopen(logger.LoggerIo) && close(logger.LoggerIo)
            p = res.final_state.particles
            fl = findall(==(Fluid), p.Type)
            fz = findall(==(Frozen), p.Type)
            out_i = [k for k in fl if p.GroupMarker[k] == flow.outlet_marker]
            @test res.final_state.open_boundary.emitted_particles == 20
            @test all(k -> p.Pressure[k] == 500.0, out_i)
            @test maximum(abs(p.Pressure[k] - 500.0) for k in fl) < 1e-3
            @test maximum(norm(p.Velocity[k] - SVector(1.0, 0.0)) for k in fl) < 1e-6
            @test all(k -> p.Pressure[k] == 0.0, fz)
        end

        # 2. 2D Poiseuille OpenChannel (Dirichlet p_out = 250 Pa, Neumann inlet, parabolic velocity)
        let
            dx = 0.02; h = 1.5 * dx; H = 0.2; L = 1.0; U = 1.0
            walls = [SVector(ix * dx, (jw + 0.5) * dx) for ix in -6:58 for jw in (-3, -2, -1, 10, 11, 12)]
            ys = [(j + 0.5) * dx for j in 0:9]
            water = [SVector(Float64(x), y) for x in dx:dx:(L - dx) for y in ys]
            inlet = [SVector(0.0, y) for y in ys]
            outlet = [SVector(L, y) for y in ys]
            geom0 = [
                SPHGeometry{2, Float32}(water; Density = 1000, Type = Fluid, GroupMarker = 1),
                SPHGeometry{2, Float32}(inlet; Density = 1000, Type = Fluid, GroupMarker = 2),
                SPHGeometry{2, Float32}(outlet; Density = 1000, Type = Fluid, GroupMarker = 3),
                SPHGeometry{2, Float32}(walls; Density = 1000, Type = Fixed, GroupMarker = 10),
            ]
            flow = OpenChannel{Float32}(Inlet = 0.0, Outlet = L, WaterLevel = H, Velocity = U,
                Spacing = dx, Duration = 0.35, InletLayers = 5, OutletLayers = 6, OutletPressure = 250.0f0)
            geoms = open_channel_geometry(geom0, flow)
            dir = mktempdir()
            meta = SimulationMetaData{2, Float32}(SimulationName = "isph_open_pois", SaveLocation = dir,
                SimulationTime = 0.25, OutputTimes = 0.25, VisualizeInParaview = false, OpenLogFile = false,
                GPUClipTimeStepToOutput = true,
                TimeSteppingMode = ISPHTimeStepping(rtol = 1e-4, maxiter = 250, shifting_strength = 0.2,
                    boundary_pressure_bc = :adami, fixed_dt = 0.002))
            consts = SimulationConstants{Float32}(2; dx = dx, g = 0.0, c₀ = 20.0)
            kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(h))
            logger = SimulationLogger(dir)
            sp = AllocateDataStructures(geoms, meta)
            res = redirect_stdout(devnull) do
                RunSimulation(SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
                    SimParticles = sp, SimLogger = logger, SimKernel = kernel,
                    SimViscosity = Laminar(ν₀ = 0.05), SimDensityDiffusion = ZeroDensityDiffusion(),
                    SimTimeStepping = meta.TimeSteppingMode, SimOpenBoundaries = flow)
            end
            isopen(logger.LoggerIo) && close(logger.LoggerIo)
            p = res.final_state.particles
            fl = findall(==(Fluid), p.Type)
            in_i = [k for k in fl if p.GroupMarker[k] == 2]
            out_i = [k for k in fl if p.GroupMarker[k] == 3]
            int_i = [k for k in fl if p.GroupMarker[k] == 1]
            @test all(k -> p.Pressure[k] == 250.0f0, out_i)
            @test maximum(norm(p.Velocity[k] - SVector{2, Float32}(U, 0)) for k in in_i) < 1e-6
            p_left = sum(p.Pressure[k] for k in int_i if 0.05 <= p.Position[k][1] <= 0.15) / count(k -> 0.05 <= p.Position[k][1] <= 0.15, int_i)
            p_mid = sum(p.Pressure[k] for k in int_i if 0.45 <= p.Position[k][1] <= 0.55) / count(k -> 0.45 <= p.Position[k][1] <= 0.55, int_i)
            p_right = sum(p.Pressure[k] for k in int_i if 0.85 <= p.Position[k][1] <= 0.95) / count(k -> 0.85 <= p.Position[k][1] <= 0.95, int_i)
            @test p_left > p_mid > p_right > 250.0f0
            vx_center = sum(p.Velocity[k][1] for k in int_i if 0.55 <= p.Position[k][1] <= 0.85 && 0.08 <= p.Position[k][2] <= 0.12) /
                        count(k -> 0.55 <= p.Position[k][1] <= 0.85 && 0.08 <= p.Position[k][2] <= 0.12, int_i)
            vx_wall = sum(p.Velocity[k][1] for k in int_i if 0.55 <= p.Position[k][1] <= 0.85 && p.Position[k][2] <= 0.025) /
                      count(k -> 0.55 <= p.Position[k][1] <= 0.85 && p.Position[k][2] <= 0.025, int_i)
            @test vx_center > 1.15f0 * U
            @test vx_wall < 0.75f0 * U
        end

        # 3. 2D Hydrostatic Gravity OpenChannel (g = 9.81, free_surface = true, hydrostatic outlet Dirichlet)
        let
            dx = 0.02; h = 1.5 * dx; H = 0.2; L = 0.8; U = 0.5
            walls = [SVector(ix * dx, (jw + 0.5) * dx) for ix in -6:48 for jw in (-3, -2, -1)]
            ys = [(j + 0.5) * dx for j in 0:9]
            water = [SVector(Float64(x), y) for x in dx:dx:(L - dx) for y in ys]
            inlet = [SVector(0.0, y) for y in ys]
            outlet = [SVector(L, y) for y in ys]
            geom0 = [
                SPHGeometry{2, Float32}(water; Density = 1000, Type = Fluid, GroupMarker = 1),
                SPHGeometry{2, Float32}(inlet; Density = 1000, Type = Fluid, GroupMarker = 2),
                SPHGeometry{2, Float32}(outlet; Density = 1000, Type = Fluid, GroupMarker = 3),
                SPHGeometry{2, Float32}(walls; Density = 1000, Type = Fixed, GroupMarker = 10),
            ]
            flow = OpenChannel{Float32}(Inlet = 0.0, Outlet = L, WaterLevel = H, Velocity = U,
                Spacing = dx, Duration = 0.15, InletLayers = 5, OutletLayers = 6)
            geoms = open_channel_geometry(geom0, flow)
            dir = mktempdir()
            meta = SimulationMetaData{2, Float32}(SimulationName = "isph_open_hydro", SaveLocation = dir,
                SimulationTime = 0.10, OutputTimes = 0.10, VisualizeInParaview = false, OpenLogFile = false,
                GPUClipTimeStepToOutput = true,
                TimeSteppingMode = ISPHTimeStepping(rtol = 1e-4, maxiter = 200, free_surface = true,
                    free_surface_threshold = 0.80, density_invariant = true, density_relaxation = 0.01,
                    boundary_pressure_bc = :adami, shifting_strength = 0.2, fixed_dt = 0.002))
            consts = SimulationConstants{Float32}(2; dx = dx, g = 9.81, c₀ = 20.0)
            kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(h))
            logger = SimulationLogger(dir)
            sp = AllocateDataStructures(geoms, meta)
            res = redirect_stdout(devnull) do
                RunSimulation(SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
                    SimParticles = sp, SimLogger = logger, SimKernel = kernel,
                    SimViscosity = Laminar(ν₀ = 0.005), SimDensityDiffusion = ZeroDensityDiffusion(),
                    SimTimeStepping = meta.TimeSteppingMode, SimOpenBoundaries = flow)
            end
            isopen(logger.LoggerIo) && close(logger.LoggerIo)
            p = res.final_state.particles
            fl = findall(==(Fluid), p.Type)
            int_i = [k for k in fl if p.GroupMarker[k] == 1]
            out_i = [k for k in fl if p.GroupMarker[k] == 3]
            @test all(isfinite, p.Pressure[fl])
            @test all(k -> isapprox(p.Pressure[k], 1000.0f0 * 9.81f0 * max(0.0f0, Float32(H - p.Position[k][2])); atol = 1e-2), out_i)
            p_bot = sum(p.Pressure[k] for k in int_i if 0.1 <= p.Position[k][1] <= 0.7 && p.Position[k][2] < 0.04) /
                    count(k -> 0.1 <= p.Position[k][1] <= 0.7 && p.Position[k][2] < 0.04, int_i)
            p_top = sum(p.Pressure[k] for k in int_i if 0.1 <= p.Position[k][1] <= 0.7 && p.Position[k][2] > 0.16) /
                    count(k -> 0.1 <= p.Position[k][1] <= 0.7 && p.Position[k][2] > 0.16, int_i)
            @test p_bot > 1400.0f0
            @test p_top < 350.0f0
            @test p_bot > p_top
        end

        # 4. 3D OpenChannel in ISPH
        let
            positions(xs) = [SVector(Float64(x), y, z) for x in xs for y in (0.02, 0.04, 0.06) for z in (0.02, 0.04, 0.06)]
            geom0 = [SPHGeometry{3, Float32}(pts; Density = 1000, Type = Fluid, GroupMarker = m)
                     for (m, pts) in enumerate((positions(0.02:0.02:0.38), positions((0.0,)), positions((0.4,))))]
            flow = OpenChannel{Float32}(Inlet = 0, Outlet = 0.4, WaterLevel = 0.06, Velocity = 1,
                Spacing = 0.02, Duration = 0.055, OutletLayers = 5)
            geoms = open_channel_geometry(geom0, flow)
            dir = mktempdir()
            meta = SimulationMetaData{3, Float32}(SimulationName = "isph_open_3d", SaveLocation = dir,
                SimulationTime = 0.055, OutputTimes = 0.055, VisualizeInParaview = false, OpenLogFile = false,
                GPUClipTimeStepToOutput = true, GPUDoublePosition = true,
                TimeSteppingMode = ISPHTimeStepping(rtol = 1e-4, maxiter = 150, shifting_strength = 0.0, fixed_dt = 0.005))
            consts = SimulationConstants{Float32}(3; dx = 0.02, g = 0.0, c₀ = 20.0)
            kernel = SPHKernelInstance{3, Float32}(WendlandC2(); h = 0.02f0)
            logger = SimulationLogger(dir)
            sp = AllocateDataStructures(geoms, meta)
            res = redirect_stdout(devnull) do
                RunSimulation(SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
                    SimParticles = sp, SimLogger = logger, SimKernel = kernel,
                    SimViscosity = ZeroViscosity(), SimDensityDiffusion = ZeroDensityDiffusion(),
                    SimTimeStepping = meta.TimeSteppingMode, SimOpenBoundaries = flow)
            end
            isopen(logger.LoggerIo) && close(logger.LoggerIo)
            st = res.final_state.open_boundary
            p = res.final_state.particles
            fl = findall(==(Fluid), p.Type)
            @test st.emitted_particles == 18
            @test st.retired_particles > 0
            @test st.active_fluid == st.initial_active_fluid + st.emitted_particles - st.retired_particles
            @test maximum(norm(v - SVector{3, Float32}(1, 0, 0)) for v in p.Velocity[fl]) < 1e-6
        end

        # 5. 2D ImpingingJet in ISPH (NoMDBC, free surface, stagnation peak + Dirichlet p_out = 0)
        let
            dx = 0.0025; h = Float32(sqrt(2) * dx); Vjet = 20.0f0; duration = 0.008
            inlet_h = 0.125; plate_hw = 0.2; out_h = 0.03; layers = 4; jet_hw = 0.015
            flow = ImpingingJet{Float32}(Spacing = dx, Duration = duration, Velocity = Vjet,
                Inlet = (-jet_hw, jet_hw, inlet_h), Outlets = (-plate_hw, plate_hw),
                OutletHeight = out_h, Layers = layers,
                VerticalLimits = (-layers * dx, inlet_h + 0.1 * (inlet_h + (layers - 1) * dx)),
                OutletPressure = 0.0f0)
            pts(xs, ys) = [SVector{2, Float64}(x, y) for x in xs for y in ys]
            reg(p, m, k; vel = zero(SVector{2, Float32})) = SPHGeometry{2, Float32}(
                Particles = particle_struct_array(p, 1000.0f0; Velocity = fill(vel, length(p))),
                GroupMarker = Int(m), Type = k)
            wall_pts = pts((-plate_hw - 6 * dx):dx:(plate_hw + 5 * dx), (-(layers - 1) * dx):dx:0.0)
            noz_x = collect((-jet_hw):dx:jet_hw)
            events = ceil(Int, duration * Float64(Vjet) / dx) + 1
            reserve = [SVector{2, Float64}(x, inlet_h + (layers - 1) * dx) for _ in 1:events for x in noz_x]
            geoms = [
                reg(wall_pts, 10, Fixed),
                reg(pts(noz_x, 0.12:dx:(inlet_h - dx)), 1, Fluid; vel = SVector{2, Float32}(0, -Vjet)),
                reg(pts(noz_x, inlet_h:dx:(inlet_h + (layers - 1) * dx)), 2, Fluid; vel = SVector{2, Float32}(0, -Vjet)),
                reg(pts((-plate_hw - (layers - 1) * dx):dx:(-plate_hw), dx:dx:out_h), 3, Fluid),
                reg(pts(plate_hw:dx:(plate_hw + (layers - 1) * dx), dx:dx:out_h), 4, Fluid),
                reg(reserve, flow.reserve_marker, Frozen),
            ]
            dir = mktempdir()
            meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "isph_open_jet", SaveLocation = dir, SimulationTime = duration,
                OutputTimes = duration, VisualizeInParaview = false, OpenLogFile = false,
                GPUClipTimeStepToOutput = true,
                TimeSteppingMode = ISPHTimeStepping(rtol = 1e-3, maxiter = 150, free_surface = true,
                    free_surface_threshold = 0.75, density_invariant = false,
                    boundary_pressure_bc = :adami, shifting_strength = 0.2, cfl_convective = 0.1))
            consts = SimulationConstants{Float32}(2; dx = dx, g = 9.81, c₀ = 230.0)
            kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = h)
            logger = SimulationLogger(dir)
            sp = AllocateDataStructures(geoms, meta)
            res = redirect_stdout(devnull) do
                RunSimulation(SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
                    SimParticles = sp, SimLogger = logger, SimKernel = kernel,
                    SimViscosity = Laminar(ν₀ = 0.005), SimDensityDiffusion = ZeroDensityDiffusion(),
                    SimTimeStepping = meta.TimeSteppingMode, SimOpenBoundaries = flow)
            end
            isopen(logger.LoggerIo) && close(logger.LoggerIo)
            st = res.final_state.open_boundary
            p = res.final_state.particles
            fl = findall(==(Fluid), p.Type)
            int_i = [k for k in fl if p.GroupMarker[k] == 1]
            in_i = [k for k in fl if p.GroupMarker[k] == 2]
            out_i = [k for k in fl if p.GroupMarker[k] in (3, 4)]
            wall_c = [k for k in eachindex(p.Type) if p.Type[k] == Fixed && abs(p.Position[k][1]) <= 0.02 && p.Position[k][2] > -0.001]
            @test res.final_state.complete
            @test st.emitted_particles > 0
            @test st.active_fluid == st.initial_active_fluid + st.emitted_particles - st.retired_particles
            @test all(isfinite, p.Pressure[fl])
            @test maximum(norm(p.Velocity[k] - SVector{2, Float32}(0, -Vjet)) for k in in_i) < 1e-5
            @test all(k -> p.Pressure[k] == 0.0f0, out_i)
            @test minimum(p.Position[k][2] for k in int_i) > 0.0
            @test maximum(abs(p.Position[k][1]) for k in int_i) > 0.05
            @test maximum(p.Pressure[wall_c]) > 50_000.0f0
        end
    end

    @testset "Adami wall pressure moving/floating wall-acceleration term (-ρ₀ a_w ⋅ x_wf)" begin
        CL = SPHExampleGPU.SPHCellList
        PM = SPHExampleGPU.PrescribedMotions
        PR = SPHExampleGPU.PrescribedRotation

        # 1. Exact analytical check across 2D/3D, Float32/Float64, and GPUDoublePosition (TP != T)
        for D in (2, 3), (T, TP) in ((Float32, Float32), (Float32, Float64), (Float64, Float64))
            dx = T(0.05)
            h = T(1.5) * dx
            kernel = SPHKernelInstance{D, T}(WendlandC2(); h = h)
            consts = SimulationConstants{T}(D; dx = dx, ρ₀ = T(1000.0), g = T(9.81), c₀ = T(10.0))
            V = SVector{D, TP}
            W = SVector{D, T}
            wall_x = V(ntuple(d -> d == D ? zero(TP) : TP(0.5), D))
            fluid_pts = if D == 2
                [V(TP(0.5) + TP(ix) * TP(dx), TP(iy) * TP(dx)) for ix in -3:3 for iy in 1:3]
            else
                [V(TP(0.5) + TP(ix) * TP(dx), TP(0.5) + TP(iy) * TP(dx), TP(iz) * TP(dx)) for ix in -2:2 for iy in -2:2 for iz in 1:3]
            end
            P0 = T(1000.0)
            pos = vcat([wall_x], fluid_pts)
            ptype = vcat([Int32(Moving)], fill(Int32(Fluid), length(fluid_pts)))
            press = vcat([zero(T)], fill(P0, length(fluid_pts)))
            n = length(pos)
            gws = CellListWorkspace{D, TP}(n)
            dp0 = CuArray(pos); dpt0 = CuArray(ptype); dpr0 = CuArray(press)
            dps = similar(dp0); dpts = similar(dpt0); dprs = similar(dpr0)
            update_cell_list!(gws, dp0, kernel.H⁻¹, (dp0, dpt0, dpr0), (dps, dpts, dprs))
            w_idx = only(findall(==(Int32(Moving)), Array(dpts)))
            hp = Array(dps); hpt = Array(dpts)
            # Compute exact weighted mean x_wf = x_w - x_f over fluid neighbors
            x_num = zero(W); w_den = zero(T)
            for j in eachindex(hp)
                hpt[j] == Int32(Fluid) || continue
                xij = W(hp[w_idx] - hp[j])
                d2 = sum(abs2, xij)
                (zero(T) < d2 < kernel.H²) || continue
                w = Wᵢⱼ(kernel, sqrt(d2) * kernel.h⁻¹)
                x_num += xij * w
                w_den += w
            end
            xwf_bar = x_num / w_den
            grav = W(ntuple(d -> d == D ? -consts.g : zero(T), D))
            tol = T === Float32 ? T(5e-3) : T(1e-10)

            # Advancing upward (+e_D, into fluid): increases wall pressure
            a_adv = W(ntuple(d -> d == D ? T(6.0) : zero(T), D))
            d_aw = CuArray(fill(a_adv, n))
            launch_adami_wall_pressure!(dprs, dps, dpts, gws.CellStart, gws.grid_dev, kernel, consts; WallAcceleration = d_aw)
            p_adv = Array(dprs)[w_idx]
            p_adv_ref = P0 + consts.ρ₀ * dot(grav - a_adv, xwf_bar)
            p_hydro_ref = P0 + consts.ρ₀ * dot(grav, xwf_bar)
            @test isapprox(p_adv, p_adv_ref; atol = tol, rtol = tol)
            @test p_adv > p_hydro_ref

            # Free-fall equivalence (a_w == g): cancels gravity term identically
            d_aw_ff = CuArray(fill(grav, n))
            launch_adami_wall_pressure!(dprs, dps, dpts, gws.CellStart, gws.grid_dev, kernel, consts; WallAcceleration = d_aw_ff)
            @test isapprox(Array(dprs)[w_idx], P0; atol = tol, rtol = tol)

            # Strongly receding downward (-e_D): lowers wall pressure (negative) and clamps when requested
            a_rec = W(ntuple(d -> d == D ? -T(35.0) : zero(T), D))
            d_aw_rec = CuArray(fill(a_rec, n))
            launch_adami_wall_pressure!(dprs, dps, dpts, gws.CellStart, gws.grid_dev, kernel, consts;
                WallAcceleration = d_aw_rec, clamp_negative = false)
            p_rec = Array(dprs)[w_idx]
            @test isapprox(p_rec, P0 + consts.ρ₀ * dot(grav - a_rec, xwf_bar); atol = tol, rtol = tol)
            @test p_rec < zero(T)
            launch_adami_wall_pressure!(dprs, dps, dpts, gws.CellStart, gws.grid_dev, kernel, consts;
                WallAcceleration = d_aw_rec, clamp_negative = true)
            @test Array(dprs)[w_idx] == zero(T)

            # DimensionMismatch guard on bad WallAcceleration length
            @test_throws DimensionMismatch launch_adami_wall_pressure!(
                dprs, dps, dpts, gws.CellStart, gws.grid_dev, kernel, consts;
                WallAcceleration = CUDA.zeros(W, n + 1),
            )
        end

        # 2. PrescribedMotion (translation + rotation), RotationMotion (centripetal), and MotionDetails
        let
            T = Float64
            dx = 0.05; h = 1.5 * dx
            kernel = SPHKernelInstance{2, T}(WendlandC2(); h = h)
            consts = SimulationConstants{T}(2; dx = dx, ρ₀ = 1000.0, g = 0.0, c₀ = 10.0)
            w_mov = SVector(0.5, 0.0)
            w_fix = SVector(0.5, 0.5)
            fluid_m = [SVector(0.5 + ix * dx, iy * dx) for ix in -3:3 for iy in 1:3]
            fluid_f = [SVector(0.5 + ix * dx, 0.5 - iy * dx) for ix in -3:3 for iy in 1:3]
            geoms = [
                SPHGeometry{2, T}([w_mov]; Density = 1000.0, GroupMarker = 3, Type = Moving),
                SPHGeometry{2, T}([w_fix]; Density = 1000.0, GroupMarker = 2, Type = Fixed),
                SPHGeometry{2, T}(vcat(fluid_m, fluid_f); Density = 1000.0, GroupMarker = 1, Type = Fluid),
            ]
            host = AllocateDataStructures(geoms)
            gpu = upload_particles(host)
            cl = CellListWorkspace{2, T}(length(gpu))
            CL.rebuild_cell_list!(gpu, cl, kernel.H⁻¹)
            d_p = CuArray([t == Fluid ? 500.0 : 0.0 for t in Array(gpu.Type)])
            hp = Array(gpu.Position); hpt = Array(gpu.Type)
            im = only(findall(==(Moving), hpt))
            ifx = only(findall(==(Fixed), hpt))
            # Exact weighted x_wf for the moving wall particle
            xnum = zero(SVector{2, T}); wden = 0.0
            for j in eachindex(hp)
                hpt[j] == Fluid || continue
                xij = hp[im] - hp[j]
                d2 = sum(abs2, xij)
                (0.0 < d2 < kernel.H²) || continue
                w = Wᵢⱼ(kernel, sqrt(d2) * kernel.h⁻¹)
                xnum += xij * w; wden += w
            end
            xwf_bar = xnum / wden

            # (a) PrescribedMotion with combined translation + rotation (Euler + centripetal acceleration)
            pm = PrescribedMotion(3;
                center = (0.2, -0.1),
                translation = MotionSequence([KinematicSegment(1.0; velocity = (0.0, 0.0), acceleration = (2.0, 4.0))]),
                rotation = MotionSequence([KinematicSegment(1.0; velocity = 2.0, acceleration = 3.0)]),
            )
            prep_pm = PM.prepare_prescribed_motion(pm, geoms, host)
            CL.update_rotation_indices!(prep_pm, cl)
            step_t = HostStep(0.01, 0.0)
            @test_throws ArgumentError launch_adami_wall_pressure!(
                d_p, gpu.Position, gpu.Type, cl.CellStart, cl.grid_dev, kernel, consts;
                GroupMarker = gpu.GroupMarker, prescribed_motion = prep_pm, prepared = false,
            )
            launch_adami_wall_pressure!(
                d_p, gpu.Position, gpu.Type, cl.CellStart, cl.grid_dev, kernel, consts;
                GroupMarker = gpu.GroupMarker, step = step_t, prescribed_motion = prep_pm,
                prepared = false, fraction = 0.0,
            )
            a_exact = motion_acceleration(pm, w_mov, 0.0)
            @test Array(d_p)[im] ≈ 500.0 - 1000.0 * dot(a_exact, xwf_bar) atol = 1e-10
            @test Array(d_p)[ifx] ≈ 500.0 atol = 1e-10 # Fixed wall unaffected

            # (b) Legacy RotationMotion centripetal acceleration -ω² (x_w - center)
            rm = RotationMotion(3; times = [0.0, 1.0], angles = [0.0, 4.0], center = (0.5, -0.25))
            prep_rm = PR.prepare_rotation(rm, geoms, host)
            CL.update_rotation_indices!(prep_rm, cl)
            launch_adami_wall_pressure!(
                d_p, gpu.Position, gpu.Type, cl.CellStart, cl.grid_dev, kernel, consts;
                GroupMarker = gpu.GroupMarker, step = step_t, prescribed_motion = prep_rm,
                prepared = false, fraction = 0.0,
            )
            a_cent = -(4.0^2) * (w_mov - SVector(0.5, -0.25))
            @test Array(d_p)[im] ≈ 500.0 - 1000.0 * dot(a_cent, xwf_bar) atol = 1e-10

            # (c) MotionDetails startup impulse vs constant velocity vs velocity-only (MoveParticles = false)
            geoms_md = [
                SPHGeometry{2, T}([w_mov]; Density = 1000.0, GroupMarker = 3, Type = Moving,
                    Motion = MotionDetails{2, T}(Velocity = 0.5, StartTime = 0.0, Duration = 1.0, Direction = SVector(0.0, 1.0))),
                SPHGeometry{2, T}([w_fix]; Density = 1000.0, GroupMarker = 2, Type = Fixed),
                SPHGeometry{2, T}(vcat(fluid_m, fluid_f); Density = 1000.0, GroupMarker = 1, Type = Fluid),
            ]
            m_arr = CL.MotionArrays(geoms_md, host)
            h_vel = Array(gpu.Velocity); h_vel[im] = SVector(0.0, 0.5); copyto!(gpu.Velocity, h_vel)
            # At t=0, previous_time = -dt < StartTime -> startup impulse a = (0, 0.5 / 0.01) = (0, 50)
            launch_adami_wall_pressure!(
                d_p, gpu.Position, gpu.Type, cl.CellStart, cl.grid_dev, kernel, consts;
                Velocity = gpu.Velocity, GroupMarker = gpu.GroupMarker, step = HostStep(0.01, 0.0), motion = m_arr,
            )
            @test Array(d_p)[im] ≈ 500.0 - 1000.0 * dot(SVector(0.0, 50.0), xwf_bar) atol = 1e-10
            # At t=0.05, previous_time = 0.04 in [0, 1] -> constant velocity, a = 0
            launch_adami_wall_pressure!(
                d_p, gpu.Position, gpu.Type, cl.CellStart, cl.grid_dev, kernel, consts;
                Velocity = gpu.Velocity, GroupMarker = gpu.GroupMarker, step = HostStep(0.01, 0.05), motion = m_arr,
            )
            @test Array(d_p)[im] ≈ 500.0 atol = 1e-10
            # Velocity-only (MoveParticles = false) -> zero normal wall acceleration
            geoms_vo = [
                SPHGeometry{2, T}([w_mov]; Density = 1000.0, GroupMarker = 3, Type = Moving,
                    Motion = MotionDetails{2, T}(Velocity = 0.5, StartTime = 0.0, Duration = 1.0, Direction = SVector(0.0, 1.0), MoveParticles = false)),
                SPHGeometry{2, T}([w_fix]; Density = 1000.0, GroupMarker = 2, Type = Fixed),
                SPHGeometry{2, T}(vcat(fluid_m, fluid_f); Density = 1000.0, GroupMarker = 1, Type = Fluid),
            ]
            m_vo = CL.MotionArrays(geoms_vo, host)
            launch_adami_wall_pressure!(
                d_p, gpu.Position, gpu.Type, cl.CellStart, cl.grid_dev, kernel, consts;
                Velocity = gpu.Velocity, GroupMarker = gpu.GroupMarker, step = HostStep(0.01, 0.0), motion = m_vo,
            )
            @test Array(d_p)[im] ≈ 500.0 atol = 1e-10
        end

        # 3. Floating rigid-body linear + angular + centripetal acceleration (2D & 3D) and pause hold
        for D in (2, 3)
            T = Float64
            dx = 0.05; h = 1.5 * dx
            kernel = SPHKernelInstance{D, T}(WendlandC2(); h = h)
            consts = SimulationConstants{T}(D; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 10.0)
            V = SVector{D, T}
            xw = V(ntuple(d -> d == D ? 0.0 : 0.5, D))
            center = xw - V(ntuple(d -> d == 1 ? 0.15 : 0.0, D))
            fluid_pts = if D == 2
                [V(0.5 + ix * dx, iy * dx) for ix in -3:3 for iy in 1:3]
            else
                [V(0.5 + ix * dx, 0.5 + iy * dx, iz * dx) for ix in -2:2 for iy in -2:2 for iz in 1:3]
            end
            geoms = [
                SPHGeometry{D, T}([xw]; Density = 1000.0, GroupMarker = 3, Type = Floating,
                    Floating = FloatingDetails{T}(RelativeWeight = 1.0)),
                SPHGeometry{D, T}(fluid_pts; Density = 1000.0, GroupMarker = 1, Type = Fluid),
            ]
            host = AllocateDataStructures(geoms)
            gpu = upload_particles(host)
            cl = CellListWorkspace{D, T}(length(gpu))
            CL.rebuild_cell_list!(gpu, cl, kernel.H⁻¹)
            d_p = CuArray([t == Fluid ? 800.0 : 0.0 for t in Array(gpu.Type)])
            hp = Array(gpu.Position); hpt = Array(gpu.Type)
            ifl = only(findall(==(Floating), hpt))
            xnum = zero(V); wden = 0.0
            for j in eachindex(hp)
                hpt[j] == Fluid || continue
                xij = hp[ifl] - hp[j]
                d2 = sum(abs2, xij)
                (0.0 < d2 < kernel.H²) || continue
                w = Wᵢⱼ(kernel, sqrt(d2) * kernel.h⁻¹)
                xnum += xij * w; wden += w
            end
            xwf_bar = xnum / wden
            a_cm = V(ntuple(d -> 0.5 * d, D))
            omega = D == 2 ? 2.5 : SVector(0.5, -1.0, 2.0)
            alpha = D == 2 ? 3.0 : SVector(-0.7, 1.2, 2.5)
            body = CuArray(Int32[0, 0, 1])
            pose = (; groups = gpu.GroupMarker, body)
            flt_state = (; pose, center = CuArray([center]),
                omega = CuArray([omega]), acceleration = CuArray([a_cm]),
                angular_acceleration = CuArray([alpha]), pause = CuArray([0.0]))
            launch_adami_wall_pressure!(
                d_p, gpu.Position, gpu.Type, cl.CellStart, cl.grid_dev, kernel, consts;
                step = HostStep(0.01, 0.1), floating_state = flt_state,
            )
            r = xw - center
            aw_ref = D == 2 ?
                (a_cm + SVector(-alpha * r[2], alpha * r[1]) - (omega^2) * r) :
                (a_cm + cross(alpha, r) + cross(omega, cross(omega, r)))
            grav = V(ntuple(d -> d == D ? -consts.g : 0.0, D))
            @test Array(d_p)[ifl] ≈ 800.0 + 1000.0 * dot(grav - aw_ref, xwf_bar) atol = 1e-10
            # Holding the body via pause > t zeroes wall acceleration (leaves pure hydrostatic term)
            copyto!(flt_state.pause, [1.0])
            launch_adami_wall_pressure!(
                d_p, gpu.Position, gpu.Type, cl.CellStart, cl.grid_dev, kernel, consts;
                step = HostStep(0.01, 0.1), floating_state = flt_state,
            )
            @test Array(d_p)[ifl] ≈ 800.0 + 1000.0 * dot(grav, xwf_bar) atol = 1e-10
        end

        # 4. End-to-end RunSimulation: accelerating SimMotion piston + buoyant Floating body
        let
            dx = 0.05; h = 1.5 * dx
            nx, ny = 10, 6
            walls = SVector{2, Float64}[]; fluid = SVector{2, Float64}[]; piston = SVector{2, Float64}[]
            for j in -3:(ny + 2), i in -3:(nx + 2)
                p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
                if i < 0 && 0 <= j < ny
                    push!(piston, p)
                elseif !(0 <= i < nx && 0 <= j < ny)
                    push!(walls, p)
                else
                    push!(fluid, p)
                end
            end
            geoms = [
                SPHGeometry{2, Float32}(fluid; Density = 1000.0f0, GroupMarker = 1, Type = Fluid),
                SPHGeometry{2, Float32}(walls; Density = 1000.0f0, GroupMarker = 2, Type = Fixed),
                SPHGeometry{2, Float32}(piston; Density = 1000.0f0, GroupMarker = 3, Type = Moving),
            ]
            # Piston accelerates into the fluid along +x at 10 m/s² (g = 0)
            pm = PrescribedMotion(3; translation = MotionSequence([KinematicSegment(0.2; velocity = (0.0, 0.0), acceleration = (10.0, 0.0))]))
            save_dir = mktempdir()
            meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "isph_piston_aw", SaveLocation = save_dir,
                SimulationTime = 0.015, OutputTimes = 0.015,
                OutputVariables = ["Pressure", "Velocity", "Type"],
                ExportSingleVTKHDF = true, VisualizeInParaview = false, OpenLogFile = false,
                GPUClipTimeStepToOutput = true,
            )
            consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 0.0, c₀ = 10.0)
            kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(h))
            logger = SimulationLogger(save_dir)
            sp = AllocateDataStructures(geoms, meta)
            res = redirect_stdout(devnull) do
                RunSimulation(
                    SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
                    SimLogger = logger, SimParticles = sp, SimKernel = kernel,
                    SimViscosity = ZeroViscosity(), SimDensityDiffusion = ZeroDensityDiffusion(),
                    SimMotion = pm,
                    SimTimeStepping = ISPHTimeStepping(
                        rtol = 1e-4, maxiter = 150, boundary_pressure_bc = :adami,
                        shifting_strength = 0.0, fixed_dt = 0.005,
                    ),
                )
            end
            isopen(logger.LoggerIo) && close(logger.LoggerIo)
            @test res.final_state.complete
            p_final = res.final_state.particles
            # Inner piston face (closest to fluid) has higher pressure than adjacent first fluid column
            mov_x_max = maximum(p_final.Position[k][1] for k in eachindex(p_final.Type) if p_final.Type[k] == Moving)
            p_piston_face = mean(p_final.Pressure[k] for k in eachindex(p_final.Type) if p_final.Type[k] == Moving &&
                p_final.Position[k][1] > mov_x_max - 0.5 * dx && 0.1 <= p_final.Position[k][2] <= 0.2)
            p_fluid_adj = mean(p_final.Pressure[k] for k in eachindex(p_final.Type) if p_final.Type[k] == Fluid &&
                p_final.Position[k][1] < mov_x_max + 1.5 * dx && 0.1 <= p_final.Position[k][2] <= 0.2)
            @test isfinite(p_piston_face) && isfinite(p_fluid_adj)
            @test p_piston_face > p_fluid_adj + 200.0f0 # -ρ₀ a_w ⋅ x_wf ≈ +1000 * 10 * 0.05 = +500 Pa
        end

        # Buoyant submerged light floating block (RelativeWeight = 0.5): must receive positive upward load_force
        let
            dx = 0.05; h = 1.5 * dx
            nx, ny = 12, 10
            walls = SVector{2, Float64}[]; fluid = SVector{2, Float64}[]; flt = SVector{2, Float64}[]
            for j in -3:(ny + 2), i in -3:(nx + 2)
                p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
                if j < 0 || i < 0 || i >= nx
                    push!(walls, p)
                elseif 5 <= i <= 6 && 3 <= j <= 4
                    push!(flt, p)
                elseif j < ny
                    push!(fluid, p)
                end
            end
            geoms = [
                SPHGeometry{2, Float32}(fluid; Density = 1000.0f0, GroupMarker = 1, Type = Fluid),
                SPHGeometry{2, Float32}(walls; Density = 1000.0f0, GroupMarker = 2, Type = Fixed),
                SPHGeometry{2, Float32}(flt; Density = 500.0f0, GroupMarker = 3, Type = Floating,
                    Floating = FloatingDetails(RelativeWeight = 0.5f0)),
            ]
            save_dir = mktempdir()
            meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "isph_buoyant_flt", SaveLocation = save_dir,
                SimulationTime = 0.02, OutputTimes = 0.02,
                OutputVariables = ["Pressure", "Velocity", "Type"],
                ExportSingleVTKHDF = true, VisualizeInParaview = false, OpenLogFile = false,
                GPUClipTimeStepToOutput = true,
            )
            consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 10.0)
            kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(h))
            logger = SimulationLogger(save_dir)
            sp = AllocateDataStructures(geoms, meta)
            res = redirect_stdout(devnull) do
                RunSimulation(
                    SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
                    SimLogger = logger, SimParticles = sp, SimKernel = kernel,
                    SimViscosity = Laminar(ν₀ = 0.01), SimDensityDiffusion = ZeroDensityDiffusion(),
                    SimTimeStepping = ISPHTimeStepping(
                        rtol = 1e-4, maxiter = 200, free_surface = true,
                        free_surface_threshold = 0.85, density_invariant = true,
                        boundary_pressure_bc = :adami, shifting_strength = 0.2, fixed_dt = 0.002,
                    ),
                )
            end
            isopen(logger.LoggerIo) && close(logger.LoggerIo)
            @test res.final_state.complete
            fs = res.final_state.floating
            @test fs !== nothing
            # Hydrodynamic upward buoyancy force must be recorded and exceed block weight (v_y > 0)
            @test fs.load_force[1][2] > 50.0f0
            @test fs.velocity[1][2] > 0.05f0
        end

        # 5. Fluid-adjacent wall_fluid_stamp early-exit + hoisted wall acceleration + wraparound reset
        let
            P = SPHExampleGPU.GPUPPE
            for (D, T) in ((2, Float32), (2, Float64), (3, Float32), (3, Float64))
                dx = T(0.05); h = T(1.5) * dx
                kernel = SPHKernelInstance{D, T}(WendlandC2(); h = h)
                consts = SimulationConstants{T}(D; dx = dx, ρ₀ = T(1000.0), g = T(9.81), c₀ = T(10.0))
                pos = SVector{D, T}[]; vel = SVector{D, T}[]; pt = ParticleType[]
                nw_l = 5
                if D == 2
                    nx, ny = 12, 10
                    for j in -nw_l:(ny - 1), i in -nw_l:(nx + nw_l - 1)
                        is_fl = (0 <= i < nx) && (0 <= j < ny)
                        push!(pos, SVector{2, T}((i + T(0.5)) * dx, (j + T(0.5)) * dx))
                        push!(pt, is_fl ? Fluid : ((i == -1 && j == 2) ? Moving : (i == -nw_l && j == 0 ? Frozen : Fixed)))
                        push!(vel, zero(SVector{2, T}))
                    end
                else
                    nx, ny, nz = 8, 8, 6
                    for k in -nw_l:(nz - 1), j in -nw_l:(ny + nw_l - 1), i in -nw_l:(nx + nw_l - 1)
                        is_fl = (0 <= i < nx) && (0 <= j < ny) && (0 <= k < nz)
                        push!(pos, SVector{3, T}((i + T(0.5)) * dx, (j + T(0.5)) * dx, (k + T(0.5)) * dx))
                        push!(pt, is_fl ? Fluid : ((i == -1 && j == 2 && k == 2) ? Moving : (i == -nw_l && j == 0 && k == 0 ? Frozen : Fixed)))
                        push!(vel, zero(SVector{3, T}))
                    end
                end
                n = length(pos)
                cl = CellListWorkspace{D, T}(n; reach = (D == 3 ? 2 : 1), x_reach = (D == 3 ? 4 : 1), partitioned = true)
                d_p0 = CuArray(pos); d_v0 = CuArray(vel); d_t0 = CuArray(pt)
                d_p = similar(d_p0); d_v = similar(d_v0); d_t = similar(d_t0); d_cid = CUDA.zeros(Int32, n)
                update_cell_list!(cl, d_p0, kernel.H⁻¹, (d_p0, d_v0, d_t0, cl.CellIDScratch),
                    (d_p, d_v, d_t, d_cid); particle_types = d_t0)
                nf = Int(only(Array(cl.n_fluid_dev)))
                ws = PPEWorkspace{T}(n)
                dp_ref = CUDA.zeros(T, n)
                solve_ppe!(dp_ref, ws, d_p, d_v, d_t, cl.CellStart, cl.grid_dev, kernel, consts, T(0.004);
                    free_surface = true, free_surface_detection = :geometric, density_invariant = true,
                    WallCellStart = cl.WallCellStart, WallRowMask = cl.WallRowMask, CellID = d_cid,
                    n_fluid_dev = cl.n_fluid_dev, n_fluid = nf, host_grid = cl.grid,
                    sph_clip = (D == 3), preconditioner = :multigrid, rtol = (T === Float32 ? 1e-4 : 1e-7), maxiter = 200)
                wacc = CuArray([SVector{D, T}(ntuple(d -> T(2.5) * T(d), D)) for _ in 1:n])
                p_unstamped = copy(dp_ref); p_stamped = copy(dp_ref)
                CUDA.fill!(view(p_stamped, (nf + 1):n), T(12345.0))
                CUDA.fill!(view(p_unstamped, (nf + 1):n), T(12345.0))
                P.launch_adami_wall_pressure!(p_unstamped, d_p, d_t, cl.CellStart, cl.grid_dev, kernel, consts;
                    clamp_negative = true, WallAcceleration = wacc, CellID = d_cid,
                    n_fluid_dev = cl.n_fluid_dev, n_fluid = nf, partitioned = true, sph_clip = (D == 3),
                    fastmath = true)
                P.launch_adami_wall_pressure!(p_stamped, d_p, d_t, cl.CellStart, cl.grid_dev, kernel, consts;
                    clamp_negative = true, WallAcceleration = wacc, CellID = d_cid,
                    n_fluid_dev = cl.n_fluid_dev, n_fluid = nf, partitioned = true, sph_clip = (D == 3),
                    fastmath = true, wall_stamp = ws.wall_fluid_stamp, stamp_val = ws.wall_fluid_stamp_val)
                hu = Array(p_unstamped)[(nf + 1):n]
                hs = Array(p_stamped)[(nf + 1):n]
                @test hs == hu
                @test count(iszero, hs) > length(hs) ÷ 2
                @test all(iszero, hs[Array(d_t)[(nf + 1):n] .== Frozen])
                ws.wall_fluid_stamp_val = typemax(Int32)
                @test P._advance_wall_stamp!(ws, n) == Int32(1)
                @test all(iszero, Array(ws.wall_fluid_stamp))
                ws_nostamp = PPEWorkspace{T}(n)
                dp_ns = CUDA.zeros(T, n)
                solve_ppe!(dp_ns, ws_nostamp, d_p, d_v, d_t, cl.CellStart, cl.grid_dev, kernel, consts, T(0.004);
                    free_surface = true, free_surface_detection = :geometric, density_invariant = true,
                    WallCellStart = cl.WallCellStart, WallRowMask = cl.WallRowMask, CellID = d_cid,
                    n_fluid_dev = cl.n_fluid_dev, n_fluid = nf, host_grid = cl.grid,
                    sph_clip = (D == 3), preconditioner = :multigrid, rtol = (T === Float32 ? 1e-4 : 1e-7),
                    maxiter = 200, stamp_walls = false)
                @test isempty(ws_nostamp.wall_fluid_stamp)
                @test ws_nostamp.wall_fluid_stamp_val == Int32(0)
            end
        end
    end

    @testset "ISPH :neumann does not run Adami wall pressure extrapolation" begin
        mktempdir() do tmpdir
            dx = 0.05
            consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 20.0, CFL = 0.2)
            kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(1.5 * dx))
            nx, ny = 8, 8
            walls = SVector{2, Float64}[]
            fluid = SVector{2, Float64}[]
            for j in -2:(ny - 1), i in -2:(nx + 1)
                p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
                if 0 <= i < nx && 0 <= j < ny
                    push!(fluid, p)
                elseif j < ny
                    push!(walls, p)
                end
            end
            geoms = [
                SPHGeometry{2, Float32}(walls; Density = consts.ρ₀, GroupMarker = 1, Type = Fixed),
                SPHGeometry{2, Float32}(fluid; Density = consts.ρ₀, GroupMarker = 2, Type = Fluid),
            ]
            meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "NeumannWallZero",
                SaveLocation = tmpdir,
                SimulationTime = 0.004,
                OutputTimes = 0.004,
                OutputVariables = ["Pressure", "Type"],
                GPUDoublePosition = false,
                GPUClipTimeStepToOutput = true,
                ExportSingleVTKHDF = true,
                VisualizeInParaview = false,
                TimeSteppingMode = ISPHTimeStepping(
                    rtol = 1e-4, maxiter = 150,
                    free_surface = true, boundary_pressure_bc = :neumann,
                    fixed_dt = 0.002,
                ),
            )
            logger = SimulationLogger(tmpdir)
            parts = AllocateDataStructures(geoms, meta)
            RunSimulation(
                SimGeometry = geoms,
                SimMetaData = meta,
                SimConstants = consts,
                SimLogger = logger,
                SimParticles = parts,
                SimKernel = kernel,
                SimViscosity = Laminar(ν₀ = 1e-3),
                SimDensityDiffusion = ZeroDensityDiffusion(),
                SimTimeStepping = meta.TimeSteppingMode,
            )
            isopen(logger.LoggerIo) && close(logger.LoggerIo)
            vtk_path = joinpath(tmpdir, "NeumannWallZero.vtkhdf")
            @test isfile(vtk_path)
            h5open(vtk_path, "r") do f
                root = haskey(f, "VTKHDF/Particles") ? f["VTKHDF/Particles"] : f["VTKHDF"]
                p_all = read(root["PointData/Pressure"])
                t_all = read(root["PointData/Type"])
                n_last = Int(read(root["NumberOfPoints"])[end])
                off = Int(read(root["Steps/PointOffsets"])[end])
                cols = (off + 1):(off + n_last)
                p_last = p_all[cols]
                t_last = t_all[cols]
                wall_idx = findall(==(Int(Fixed)), t_last)
                fluid_idx = findall(==(Int(Fluid)), t_last)
                @test !isempty(wall_idx)
                @test all(iszero, p_last[wall_idx])
                @test maximum(p_last[fluid_idx]) > 0.0f0
            end
        end
    end

    @testset "FreeSlipMDBC & UpdatedMDBC ghost-velocity mirroring in isph_viscous_kernel!" begin
        CL = SPHExampleGPU.SPHCellList

        # 1. Uniform tangential flow & Couette shear across 2D/3D, Float32/Float64, compact/non-compact
        for D in (2, 3), T in (Float32, Float64), compact in (true, false)
            dx = T(0.05)
            h = T(1.5) * dx
            kernel = SPHKernelInstance{D, T}(WendlandC2(); h = h)
            consts = SimulationConstants{T}(D; dx = dx, ρ₀ = T(1000.0), g = zero(T), c₀ = T(10.0))
            V = SVector{D, T}
            # Physical wall surface at x_D = 0; 3 wall layers at -0.5, -1.5, -2.5 dx with reflected ghosts
            nx = D == 2 ? 10 : 7
            ny = D == 2 ? 6 : 6
            wall_pos = V[]; wall_gp = V[]; wall_gn = V[]
            fluid_pos = V[]
            if D == 2
                for j in -3:(ny - 1), i in 0:(nx - 1)
                    x = V((i + T(0.5)) * dx, (j + T(0.5)) * dx)
                    if j < 0
                        gp = V(x[1], -x[2])
                        push!(wall_pos, x); push!(wall_gp, gp); push!(wall_gn, gp - x)
                    else
                        push!(fluid_pos, x)
                    end
                end
            else
                for k in -3:4, j in 0:(nx - 1), i in 0:(nx - 1)
                    x = V((i + T(0.5)) * dx, (j + T(0.5)) * dx, (k + T(0.5)) * dx)
                    if k < 0
                        gp = V(x[1], x[2], -x[3])
                        push!(wall_pos, x); push!(wall_gp, gp); push!(wall_gn, gp - x)
                    else
                        push!(fluid_pos, x)
                    end
                end
            end
            per = D == 2 ? PeriodicBoundary{2, T}(1; min = zero(T), max = T(nx) * dx) :
                           PeriodicBox{3, T}((zero(T), zero(T), -T(10)), (T(nx) * dx, T(nx) * dx, T(10)))

            # (a) Uniform tangential flow v_f = (1.5, 0[, 0]), stationary wall v_w = 0
            U_tan = V(ntuple(d -> d == 1 ? T(1.5) : zero(T), D))
            geoms_u = [
                SPHGeometry{D, T}(Particles = particle_struct_array(wall_pos, T(1000);
                    Velocity = fill(zero(V), length(wall_pos)), GhostPoints = wall_gp, GhostNormals = wall_gn),
                    GroupMarker = 2, Type = Fixed),
                SPHGeometry{D, T}(Particles = particle_struct_array(fluid_pos, T(1000);
                    Velocity = fill(U_tan, length(fluid_pos))),
                    GroupMarker = 1, Type = Fluid),
            ]
            host_u = AllocateDataStructures(geoms_u)
            gpu_u = upload_particles(host_u; boundary_only = compact)
            cl_u = CellListWorkspace{D, T}(length(gpu_u); periodicity = per)
            CL.rebuild_cell_list!(gpu_u, cl_u, kernel.H⁻¹)
            sup_u = GPUSupportArrays{D, T}(length(gpu_u); updated_mdbc = true,
                boundary_slots = gpu_u.BoundarySlot,
                boundary_count = compact ? length(gpu_u.GhostIndex) : length(gpu_u))
            ws_u = PPEWorkspace{T}(length(gpu_u); sps = true)
            tol = T === Float32 ? T(1e-4) : T(1e-11)

            # FreeSlipMDBC -> zero tangential viscous acceleration across ALL viscosity models
            for visc in (Laminar(ν₀ = T(0.05)), MonaghanGingold(ν₀ = T(0.05)),
                         ArtificialViscosity(α = T(0.1)), LaminarSPS(ν₀ = T(0.05)))
                launch_isph_viscous!(gpu_u.Acceleration, ws_u, gpu_u.Position, gpu_u.Velocity, gpu_u.Type,
                    cl_u.CellStart, cl_u.grid_dev, kernel, consts, visc;
                    boundary_forces = true, periodicity = per,
                    boundary_mode = FreeSlipMDBC(), boundary_data = sup_u.boundary_data,
                    GhostPoints = gpu_u.GhostPoints, GhostNormals = gpu_u.GhostNormals,
                    GhostIndex = gpu_u.GhostIndex, compact_ghosts = Val(compact))
                @test maximum(norm, Array(gpu_u.Acceleration)) < tol
                if visc isa LaminarSPS
                    @test maximum(abs, Array(ws_u.strain_rate)) < tol
                end
            end
            # Check FreeSlipMDBC tangent_velocity == U_tan on active wall slots
            h_act = Array(sup_u.boundary_data.active)
            h_tv = Array(sup_u.boundary_data.tangent_velocity)
            owners = Array(gpu_u.GhostIndex)
            for slot_idx in eachindex(owners)
                ss = compact ? slot_idx : Int(owners[slot_idx])
                @test h_act[ss]
                @test norm(h_tv[ss] - U_tan) < tol
            end

            # Compare NoMDBC vs UpdatedMDBC vs DBCPlus on Laminar viscosity
            launch_isph_viscous!(gpu_u.Acceleration, ws_u, gpu_u.Position, gpu_u.Velocity, gpu_u.Type,
                cl_u.CellStart, cl_u.grid_dev, kernel, consts, Laminar(ν₀ = T(0.05));
                boundary_forces = true, periodicity = per, boundary_mode = NoMDBC())
            acc_no = Array(gpu_u.Acceleration)
            launch_isph_viscous!(gpu_u.Acceleration, ws_u, gpu_u.Position, gpu_u.Velocity, gpu_u.Type,
                cl_u.CellStart, cl_u.grid_dev, kernel, consts, Laminar(ν₀ = T(0.05));
                boundary_forces = true, periodicity = per,
                boundary_mode = DBCPlus(), boundary_data = sup_u.boundary_data)
            @test Array(gpu_u.Acceleration) == acc_no # DBCPlus ignores stale boundary_data

            launch_isph_viscous!(gpu_u.Acceleration, ws_u, gpu_u.Position, gpu_u.Velocity, gpu_u.Type,
                cl_u.CellStart, cl_u.grid_dev, kernel, consts, Laminar(ν₀ = T(0.05));
                boundary_forces = true, periodicity = per,
                boundary_mode = UpdatedMDBC(), boundary_data = sup_u.boundary_data,
                GhostPoints = gpu_u.GhostPoints, GhostNormals = gpu_u.GhostNormals,
                GhostIndex = gpu_u.GhostIndex, compact_ghosts = Val(compact))
            acc_upd = Array(gpu_u.Acceleration)
            hpt_u = Array(gpu_u.Type)
            f_drag_no = sum(acc_no[k][1] for k in eachindex(hpt_u) if hpt_u[k] == Fluid)
            f_drag_upd = sum(acc_upd[k][1] for k in eachindex(hpt_u) if hpt_u[k] == Fluid)
            @test f_drag_no < -T(1.0)
            @test f_drag_upd < T(1.5) * f_drag_no # mirrored velocity gives ~2× stronger drag
            # Exact Newton's 3rd law (fluid + wall total acceleration sums to zero)
            @test norm(sum(acc_upd)) <= (T === Float32 ? T(1e-3) : T(1e-10)) * max(one(T), sum(norm, acc_upd))
            # Check UpdatedMDBC tangent_velocity == -U_tan on active wall slots
            h_tv_upd = Array(sup_u.boundary_data.tangent_velocity)
            for slot_idx in eachindex(owners)
                ss = compact ? slot_idx : Int(owners[slot_idx])
                @test norm(h_tv_upd[ss] + U_tan) < tol
            end

            # Missing boundary_data and GhostPoints for FreeSlipMDBC / UpdatedMDBC must fail explicitly
            @test_throws ArgumentError launch_isph_viscous!(
                gpu_u.Acceleration, ws_u, gpu_u.Position, gpu_u.Velocity, gpu_u.Type,
                cl_u.CellStart, cl_u.grid_dev, kernel, consts, Laminar(ν₀ = T(0.05));
                boundary_mode = FreeSlipMDBC(),
            )

            # (b) Linear Couette shear v_x = γ x_D (exact ∇²v = 0 with no-slip at x_D = 0):
            # UpdatedMDBC mirrors every wall layer to v_x = γ x_D, giving near-zero viscous residual!
            γ = T(4.0)
            h_pos_c = Array(gpu_u.Position)
            h_vel_c = [hpt_u[k] == Fluid ? V(ntuple(d -> d == 1 ? γ * h_pos_c[k][D] : zero(T), D)) : zero(V)
                       for k in eachindex(hpt_u)]
            copyto!(gpu_u.Velocity, h_vel_c)
            launch_isph_viscous!(gpu_u.Acceleration, ws_u, gpu_u.Position, gpu_u.Velocity, gpu_u.Type,
                cl_u.CellStart, cl_u.grid_dev, kernel, consts, Laminar(ν₀ = T(0.05));
                boundary_forces = true, periodicity = per, boundary_mode = NoMDBC())
            acc_couette_no = Array(gpu_u.Acceleration)
            launch_isph_viscous!(gpu_u.Acceleration, ws_u, gpu_u.Position, gpu_u.Velocity, gpu_u.Type,
                cl_u.CellStart, cl_u.grid_dev, kernel, consts, Laminar(ν₀ = T(0.05));
                boundary_forces = true, periodicity = per,
                boundary_mode = UpdatedMDBC(), boundary_data = sup_u.boundary_data,
                GhostPoints = gpu_u.GhostPoints, GhostNormals = gpu_u.GhostNormals,
                GhostIndex = gpu_u.GhostIndex, compact_ghosts = Val(compact))
            acc_couette_upd = Array(gpu_u.Acceleration)
            h_tv_c = Array(sup_u.boundary_data.tangent_velocity)
            for slot_idx in eachindex(owners)
                k = Int(owners[slot_idx])
                ss = compact ? slot_idx : k
                # Mirrored wall velocity equals exact linear continuation γ * x_D at wall particle
                expected_v = V(ntuple(d -> d == 1 ? γ * h_pos_c[k][D] : zero(T), D))
                @test norm(h_tv_c[ss] - expected_v) < (T === Float32 ? T(5e-4) : T(1e-11))
            end
            # Near-wall fluid row (x_D = 0.5 dx) has dramatically smaller spurious Laplacian error under UpdatedMDBC
            row0 = [k for k in eachindex(hpt_u) if hpt_u[k] == Fluid && h_pos_c[k][D] < dx]
            err_no = mean(abs(acc_couette_no[k][1]) for k in row0)
            err_upd = mean(abs(acc_couette_upd[k][1]) for k in row0)
            @test err_no > T(0.1)
            @test err_upd < T(0.02) * err_no
            @test norm(sum(acc_couette_upd)) <= (T === Float32 ? T(1e-3) : T(1e-10)) * max(one(T), sum(norm, acc_couette_upd))
        end

        # 2. Galilean invariance, normal-velocity projection, dry-wall fallback & rotating co-moving affine flow
        let
            T = Float64
            dx = 0.04; h = 1.5 * dx
            kernel = SPHKernelInstance{2, T}(WendlandC2(); h = h)
            consts = SimulationConstants{T}(2; dx = dx, ρ₀ = 1000.0, g = 0.0, c₀ = 20.0)
            nvec = SVector(2 * dx, 0.0)
            xw = SVector(0.0, 0.5)
            xg = xw + nvec
            fluid = [xg + SVector(dx * ix, dx * iy) for ix in 0:2, iy in -2:2] |> vec
            Uw = SVector(0.75, -0.35)
            du = SVector(0.12, 0.24) # normal (+x) + tangential (+y) relative perturbation
            geoms = [
                SPHGeometry{2, T}(Particles = particle_struct_array([xw], 1000.0;
                    Velocity = [Uw], GhostPoints = [xg], GhostNormals = [nvec]), GroupMarker = 3, Type = Moving),
                SPHGeometry{2, T}(Particles = particle_struct_array(fluid, 1000.0;
                    Velocity = fill(Uw + du, length(fluid))), GroupMarker = 2, Type = Fluid),
            ]
            host = AllocateDataStructures(geoms)
            gpu = upload_particles(host; boundary_only = true)
            cl = CellListWorkspace{2, T}(length(gpu))
            CL.rebuild_cell_list!(gpu, cl, kernel.H⁻¹)
            sup = GPUSupportArrays{2, T}(length(gpu); updated_mdbc = true,
                boundary_slots = gpu.BoundarySlot, boundary_count = length(gpu.GhostIndex))

            # UpdatedMDBC: tangential mirrors (Uw[2] - du[2]), normal stays physical Uw[1]
            launch_isph_wall_velocity!(sup.boundary_data, gpu.Position, gpu.Velocity,
                gpu.GhostPoints, gpu.GhostNormals, gpu.GhostIndex, gpu.Type,
                cl.CellStart, cl.grid_dev, kernel, consts;
                boundary_mode = UpdatedMDBC(), compact_ghosts = Val(true))
            @test only(Array(sup.boundary_data.velocity)) ≈ Uw atol = 1e-12
            @test only(Array(sup.boundary_data.tangent_velocity)) ≈ SVector(Uw[1], Uw[2] - du[2]) atol = 1e-11

            # FreeSlipMDBC: tangential matches fluid (Uw[2] + du[2]), normal stays physical Uw[1]
            launch_isph_wall_velocity!(sup.boundary_data, gpu.Position, gpu.Velocity,
                gpu.GhostPoints, gpu.GhostNormals, gpu.GhostIndex, gpu.Type,
                cl.CellStart, cl.grid_dev, kernel, consts;
                boundary_mode = FreeSlipMDBC(), compact_ghosts = Val(true))
            @test only(Array(sup.boundary_data.tangent_velocity)) ≈ SVector(Uw[1], Uw[2] + du[2]) atol = 1e-11

            # Rotating floating body with co-rotating affine fluid -> zero false shear under UpdatedMDBC
            center = xw - SVector(0.1, 0.0)
            omega = 2.0
            v_rot(p) = SVector(0.2, 0.2) + SVector(-omega * (p[2] - center[2]), omega * (p[1] - center[1]))
            geoms_r = [
                SPHGeometry{2, T}(Particles = particle_struct_array([xw], 1000.0;
                    Velocity = [v_rot(xw)], GhostPoints = [xg], GhostNormals = [nvec]),
                    GroupMarker = 3, Type = Floating, Floating = FloatingDetails{T}(RelativeWeight = 1.0)),
                SPHGeometry{2, T}(Particles = particle_struct_array(fluid, 1000.0;
                    Velocity = v_rot.(fluid)), GroupMarker = 2, Type = Fluid),
            ]
            host_r = AllocateDataStructures(geoms_r)
            gpu_r = upload_particles(host_r; boundary_only = true)
            CL.rebuild_cell_list!(gpu_r, cl, kernel.H⁻¹)
            pose_r = (; groups = gpu_r.GroupMarker, body = CuArray(Int32[0, 0, 1]),
                angle = CuArray([0.0]), turn = nothing)
            flt_r = (; pose = pose_r, center = CuArray([center]), omega = CuArray([omega]),
                acceleration = CuArray([zero(SVector{2, T})]), angular_acceleration = CuArray([0.0]),
                pause = CuArray([0.0]))
            launch_isph_wall_velocity!(sup.boundary_data, gpu_r.Position, gpu_r.Velocity,
                gpu_r.GhostPoints, gpu_r.GhostNormals, gpu_r.GhostIndex, gpu_r.Type,
                cl.CellStart, cl.grid_dev, kernel, consts;
                boundary_mode = UpdatedMDBC(), compact_ghosts = Val(true), floating_state = flt_r)
            @test only(Array(sup.boundary_data.tangent_velocity)) ≈ v_rot(xw) atol = 1e-11

            # Dry wall (fluid far away): active == false and tangent_velocity falls back to wall_velocity
            fluid_dry = [p + SVector(10.0, 0.0) for p in fluid]
            geoms_d = [
                SPHGeometry{2, T}(Particles = particle_struct_array([xw], 1000.0;
                    Velocity = [Uw], GhostPoints = [xg], GhostNormals = [nvec]), GroupMarker = 3, Type = Fixed),
                SPHGeometry{2, T}(Particles = particle_struct_array(fluid_dry, 1000.0;
                    Velocity = fill(Uw + du, length(fluid_dry))), GroupMarker = 2, Type = Fluid),
            ]
            gpu_d = upload_particles(AllocateDataStructures(geoms_d); boundary_only = true)
            CL.rebuild_cell_list!(gpu_d, cl, kernel.H⁻¹)
            launch_isph_wall_velocity!(sup.boundary_data, gpu_d.Position, gpu_d.Velocity,
                gpu_d.GhostPoints, gpu_d.GhostNormals, gpu_d.GhostIndex, gpu_d.Type,
                cl.CellStart, cl.grid_dev, kernel, consts;
                boundary_mode = FreeSlipMDBC(), compact_ghosts = Val(true))
            @test !only(Array(sup.boundary_data.active))
            @test only(Array(sup.boundary_data.tangent_velocity)) == Uw
        end

        # 3. End-to-end RunSimulation: Periodic 2D channel under FreeSlipMDBC vs UpdatedMDBC vs NoMDBC
        let
            dx = 0.05; h = 1.5 * dx
            nx, ny = 8, 6
            H_chan = ny * dx
            U0 = 1.0f0
            wall_pos = SVector{2, Float64}[]; wall_gp = SVector{2, Float64}[]; wall_gn = SVector{2, Float32}[]
            fluid_pos = SVector{2, Float64}[]
            for j in -3:(ny + 2), i in 0:(nx - 1)
                x = SVector((i + 0.5) * dx, (j + 0.5) * dx)
                if j < 0
                    gp = SVector(x[1], -x[2])
                    push!(wall_pos, x); push!(wall_gp, gp); push!(wall_gn, SVector{2, Float32}(gp - x))
                elseif j >= ny
                    gp = SVector(x[1], 2.0 * H_chan - x[2])
                    push!(wall_pos, x); push!(wall_gp, gp); push!(wall_gn, SVector{2, Float32}(gp - x))
                else
                    push!(fluid_pos, x)
                end
            end
            function run_channel(::Type{BM}) where {BM <: MDBCMode}
                geoms = [
                    SPHGeometry{2, Float32}(Particles = particle_struct_array(fluid_pos, 1000.0f0;
                        Velocity = fill(SVector{2, Float32}(U0, 0.0f0), length(fluid_pos))),
                        GroupMarker = 1, Type = Fluid),
                    SPHGeometry{2, Float32}(Particles = particle_struct_array(wall_pos, 1000.0f0;
                        GhostPoints = wall_gp, GhostNormals = wall_gn),
                        GroupMarker = 2, Type = Fixed),
                ]
                dir = mktempdir()
                meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, BM, NoLog}(
                    SimulationName = "isph_chan_$(nameof(BM))", SaveLocation = dir,
                    SimulationTime = 0.02, OutputTimes = 0.02,
                    OutputVariables = ["Density", "Pressure", "Velocity", "Type"],
                    ExportSingleVTKHDF = true, VisualizeInParaview = false, OpenLogFile = false,
                    GPUClipTimeStepToOutput = true,
                    Periodicity = PeriodicBoundary{2}(1; min = 0.0, max = nx * dx),
                )
                consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 0.0, c₀ = 10.0)
                kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(h))
                logger = SimulationLogger(dir)
                sp = AllocateDataStructures(geoms, meta)
                res = redirect_stdout(devnull) do
                    RunSimulation(
                        SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
                        SimLogger = logger, SimParticles = sp, SimKernel = kernel,
                        SimViscosity = Laminar(ν₀ = 0.05), SimDensityDiffusion = ZeroDensityDiffusion(),
                        SimTimeStepping = ISPHTimeStepping(
                            rtol = 1e-4, maxiter = 120, shifting_strength = 0.0, fixed_dt = 0.005,
                        ),
                    )
                end
                isopen(logger.LoggerIo) && close(logger.LoggerIo)
                @test res.final_state.complete
                return res.final_state.particles
            end
            p_fs = run_channel(FreeSlipMDBC)
            p_no = run_channel(NoMDBC)
            p_up = run_channel(UpdatedMDBC)

            fl_fs = findall(==(Fluid), p_fs.Type)
            fl_no = findall(==(Fluid), p_no.Type)
            fl_up = findall(==(Fluid), p_up.Type)
            # FreeSlipMDBC preserves uniform plug flow with zero tangential wall drag
            @test maximum(abs(p_fs.Velocity[k][1] - U0) for k in fl_fs) < 1e-3
            @test maximum(abs(p_fs.Velocity[k][2]) for k in fl_fs) < 1e-3
            # UpdatedMDBC enforces no-slip at the physical wall surface -> stronger near-wall retardation than NoMDBC
            vx_wall_no = mean(p_no.Velocity[k][1] for k in fl_no if p_no.Position[k][2] < dx)
            vx_wall_up = mean(p_up.Velocity[k][1] for k in fl_up if p_up.Position[k][2] < dx)
            @test vx_wall_no < 0.95f0 * U0
            @test vx_wall_up < vx_wall_no - 0.05f0 * U0
            # ISPH ghost velocity kernel never corrupts wall Density with WCSPH EOS values
            w_up = findall(==(Fixed), p_up.Type)
            @test all(k -> p_up.Density[k] == 1000.0f0, w_up)
        end

        # 4. End-to-end RunSimulation: FreeSlipMDBC with Floating rigid body & SimMotion ghost tracking
        let
            dx = 0.05; h = 1.5 * dx
            nx, ny = 10, 8
            w_pos = SVector{2, Float64}[]; w_gp = SVector{2, Float64}[]; w_gn = SVector{2, Float32}[]
            f_pos = SVector{2, Float64}[]
            flt_pos = SVector{2, Float64}[]; flt_gp = SVector{2, Float64}[]; flt_gn = SVector{2, Float32}[]
            for j in -2:(ny + 1), i in -2:(nx + 1)
                p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
                if j < 0 || i < 0 || i >= nx
                    gp = SVector(clamp(p[1], 0.5 * dx, (nx - 0.5) * dx), max(p[2], 0.5 * dx))
                    if norm(gp - p) < 1e-8
                        gp = p + SVector(0.0, dx)
                    end
                    push!(w_pos, p); push!(w_gp, gp); push!(w_gn, SVector{2, Float32}(gp - p))
                elseif 4 <= i <= 5 && 3 <= j <= 4
                    n_out = SVector(i == 4 ? -dx : dx, j == 3 ? -dx : dx)
                    push!(flt_pos, p); push!(flt_gp, p + n_out); push!(flt_gn, SVector{2, Float32}(n_out))
                elseif j < ny
                    push!(f_pos, p)
                end
            end
            geoms = [
                SPHGeometry{2, Float32}(f_pos; Density = 1000.0f0, GroupMarker = 1, Type = Fluid),
                SPHGeometry{2, Float32}(Particles = particle_struct_array(w_pos, 1000.0f0;
                    GhostPoints = w_gp, GhostNormals = w_gn), GroupMarker = 2, Type = Fixed),
                SPHGeometry{2, Float32}(Particles = particle_struct_array(flt_pos, 500.0f0;
                    GhostPoints = flt_gp, GhostNormals = flt_gn), GroupMarker = 3, Type = Floating,
                    Floating = FloatingDetails(RelativeWeight = 0.5f0)),
            ]
            dir = mktempdir()
            meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, FreeSlipMDBC, NoLog}(
                SimulationName = "isph_flt_freeslip", SaveLocation = dir,
                SimulationTime = 0.015, OutputTimes = 0.015,
                OutputVariables = ["Pressure", "Velocity", "GhostPoints", "GhostNormals", "Type"],
                ExportSingleVTKHDF = true, VisualizeInParaview = false, OpenLogFile = false,
                GPUClipTimeStepToOutput = true,
            )
            consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 10.0)
            kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(h))
            logger = SimulationLogger(dir)
            sp = AllocateDataStructures(geoms, meta)
            res = redirect_stdout(devnull) do
                RunSimulation(
                    SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
                    SimLogger = logger, SimParticles = sp, SimKernel = kernel,
                    SimViscosity = Laminar(ν₀ = 0.01), SimDensityDiffusion = ZeroDensityDiffusion(),
                    SimTimeStepping = ISPHTimeStepping(
                        rtol = 1e-4, maxiter = 120, free_surface = true,
                        boundary_pressure_bc = :adami, fixed_dt = 0.005,
                    ),
                )
            end
            isopen(logger.LoggerIo) && close(logger.LoggerIo)
            @test res.final_state.complete
            pf = res.final_state.particles
            @test all(v -> all(isfinite, v), pf.Velocity)
            @test all(isfinite, pf.Pressure)
            flt_i = findall(==(Floating), pf.Type)
            @test !isempty(flt_i)
            # GhostPoints must track the moved floating body at exact rotated GhostNormals distance
            for k in flt_i
                @test norm(pf.GhostPoints[k] - pf.Position[k]) ≈ norm(pf.GhostNormals[k]) atol = 1e-5
            end
        end
    end

    @testset "Two-Step Geometric Free-Surface Detection (Marrone 2010 / Lind 2012)" begin
        CL = SPHExampleGPU.SPHCellList

        # 1. 2D hydrostatic tank + isolated splash droplet + thin 1-particle jet
        let
            T = Float32
            dx = T(0.05)
            h = T(1.5) * dx
            kernel = SPHKernelInstance{2, T}(WendlandC2(); h = h)
            consts = SimulationConstants{T}(2; dx = dx, ρ₀ = T(1000.0), g = T(9.81), c₀ = T(10.0))
            nx, ny = 10, 8
            walls = SVector{2, T}[]
            fluid = SVector{2, T}[]
            for j in -3:(ny + 2), i in -3:(nx + 2)
                p = SVector{2, T}((i + T(0.5)) * dx, (j + T(0.5)) * dx)
                if j < 0 || i < 0 || i >= nx
                    push!(walls, p)
                elseif j < ny
                    push!(fluid, p)
                end
            end
            # Isolated splash droplet well above the free surface
            droplet = SVector{2, T}(T(5.0) * dx, T(ny + 5) * dx)
            push!(fluid, droplet)
            # Thin 1-particle-wide vertical jet rising from the surface
            for k in 0:3
                push!(fluid, SVector{2, T}(T(2.5) * dx, (ny + k + T(0.5)) * dx))
            end

            geoms = [
                SPHGeometry{2, T}(fluid; Density = T(1000.0), GroupMarker = 1, Type = Fluid),
                SPHGeometry{2, T}(walls; Density = T(1000.0), GroupMarker = 2, Type = Fixed),
            ]
            host = AllocateDataStructures(geoms)
            gpu = upload_particles(host)
            cl = CellListWorkspace{2, T}(length(gpu))
            CL.rebuild_cell_list!(gpu, cl, kernel.H⁻¹)
            ws = PPEWorkspace{T}(length(gpu))
            d_p = CUDA.zeros(T, length(gpu))

            solve_ppe!(
                d_p, ws, gpu.Position, gpu.Velocity, gpu.Type,
                cl.CellStart, cl.grid_dev, kernel, consts, T(0.005);
                free_surface = true,
                free_surface_detection = :geometric,
                free_surface_lambda_low = 0.20,
                free_surface_lambda_high = 0.75,
                rtol = 1e-4, maxiter = 150,
            )

            hpos = Array(gpu.Position)
            htype = Array(gpu.Type)
            hfs = Array(ws.free_surface)
            hlmin = Array(ws.lambda_min)
            hp = Array(d_p)

            # No unresolved candidate flags (3) may remain after Step 2
            @test all(f -> f == UInt8(0) || f == UInt8(1), hfs)

            # Deep interior fluid particles (well below free surface, away from jet) must be interior (0) with λ_min > 0.75
            deep = [k for k in eachindex(htype) if htype[k] == Fluid && 2 * dx < hpos[k][1] < (nx - 2) * dx && dx < hpos[k][2] < (ny - 3) * dx]
            @test !isempty(deep)
            @test all(k -> hfs[k] == UInt8(0) && hlmin[k] >= T(0.75), deep)

            # Top free-surface row (away from walls & jet) must be free surface (1) with p == 0
            top_row = [k for k in eachindex(htype) if htype[k] == Fluid && 4 * dx < hpos[k][1] < (nx - 2) * dx && abs(hpos[k][2] - (ny - T(0.5)) * dx) < T(0.1) * dx]
            @test !isempty(top_row)
            @test all(k -> hfs[k] == UInt8(1) && hp[k] == zero(T), top_row)

            # Isolated droplet must be free surface (1) with λ_min <= 0.20 and p == 0
            drop_idx = only(findall(k -> htype[k] == Fluid && norm(hpos[k] - droplet) < T(1e-4), eachindex(htype)))
            @test hfs[drop_idx] == UInt8(1)
            @test hlmin[drop_idx] <= T(0.20)
            @test hp[drop_idx] == zero(T)

            # Thin jet particles strictly above the surface must all be classified as free surface (1)
            jet_idx = [k for k in eachindex(htype) if htype[k] == Fluid && abs(hpos[k][1] - T(2.5) * dx) < T(0.1) * dx && hpos[k][2] > (ny + 1) * dx]
            @test length(jet_idx) == 3
            @test all(k -> hfs[k] == UInt8(1) && hp[k] == zero(T), jet_idx)
        end

        # 2. 3D free-surface tank + isolated droplet
        let
            T = Float32
            dx = T(0.1)
            h = T(1.5) * dx
            kernel = SPHKernelInstance{3, T}(WendlandC2(); h = h)
            consts = SimulationConstants{T}(3; dx = dx, ρ₀ = T(1000.0), g = T(9.81), c₀ = T(10.0))
            nx, ny, nz = 6, 6, 6
            walls = SVector{3, T}[]
            fluid = SVector{3, T}[]
            for k in -2:(nz - 1), j in -2:(ny + 1), i in -2:(nx + 1)
                p = SVector{3, T}((i + T(0.5)) * dx, (j + T(0.5)) * dx, (k + T(0.5)) * dx)
                if k < 0 || i < 0 || i >= nx || j < 0 || j >= ny
                    push!(walls, p)
                else
                    push!(fluid, p)
                end
            end
            droplet = SVector{3, T}(T(3.0) * dx, T(3.0) * dx, T(nz + 4) * dx)
            push!(fluid, droplet)
            geoms = [
                SPHGeometry{3, T}(fluid; Density = T(1000.0), GroupMarker = 1, Type = Fluid),
                SPHGeometry{3, T}(walls; Density = T(1000.0), GroupMarker = 2, Type = Fixed),
            ]
            host = AllocateDataStructures(geoms)
            gpu = upload_particles(host)
            cl = CellListWorkspace{3, T}(length(gpu))
            CL.rebuild_cell_list!(gpu, cl, kernel.H⁻¹)
            ws = PPEWorkspace{T}(length(gpu))
            d_p = CUDA.zeros(T, length(gpu))

            solve_ppe!(
                d_p, ws, gpu.Position, gpu.Velocity, gpu.Type,
                cl.CellStart, cl.grid_dev, kernel, consts, T(0.005);
                free_surface = true,
                free_surface_detection = :geometric,
                rtol = 1e-4, maxiter = 100,
            )
            hpos = Array(gpu.Position); htype = Array(gpu.Type); hfs = Array(ws.free_surface)
            @test all(f -> f == UInt8(0) || f == UInt8(1), hfs)
            drop_idx = only(findall(k -> htype[k] == Fluid && norm(hpos[k] - droplet) < T(1e-4), eachindex(htype)))
            @test hfs[drop_idx] == UInt8(1)
            top_mid = [k for k in eachindex(htype) if htype[k] == Fluid && 2 * dx <= hpos[k][1] <= 4 * dx && 2 * dx <= hpos[k][2] <= 4 * dx && abs(hpos[k][3] - (nz - T(0.5)) * dx) < T(0.1) * dx]
            @test !isempty(top_mid) && all(k -> hfs[k] == UInt8(1), top_mid)
            bot_mid = [k for k in eachindex(htype) if htype[k] == Fluid && 2 * dx <= hpos[k][1] <= 4 * dx && 2 * dx <= hpos[k][2] <= 4 * dx && hpos[k][3] < 2 * dx]
            @test !isempty(bot_mid) && all(k -> hfs[k] == UInt8(0), bot_mid)
        end

        # 3. Exact parity between fused (GeoFS Step 1 + RHS + Step 2 finalize + prepare/coarse_id)
        #    and unfused kernels across 2D/3D with & without renormalization, plus isolated droplet
        let
            P = SPHExampleGPU.GPUPPE
            for (D, T) in ((2, Float32), (2, Float64), (3, Float32))
                dx = T(0.05)
                h = T(1.5) * dx
                kernel = SPHKernelInstance{D, T}(WendlandC2(); h = h)
                consts = SimulationConstants{T}(D; dx = dx, ρ₀ = T(1000.0), g = T(9.81), c₀ = T(10.0))
                m0 = T(consts.m₀); rho0 = T(consts.ρ₀); dt = T(0.005)
                pos = SVector{D, T}[]; vel = SVector{D, T}[]; pt = ParticleType[]
                if D == 2
                    nx, ny = 10, 8
                    for j in -2:(ny - 1), i in -2:(nx + 1)
                        p = SVector{2, T}((i + T(0.5)) * dx, (j + T(0.5)) * dx)
                        is_fl = (0 <= i < nx) && (0 <= j < ny)
                        push!(pos, p)
                        push!(vel, is_fl ? SVector{2, T}(T(0.02) * sin(p[1]), -T(0.03) * cos(p[2])) : zero(SVector{2, T}))
                        push!(pt, is_fl ? Fluid : Fixed)
                    end
                    push!(pos, SVector{2, T}(T(5.0) * dx, T(ny + 5) * dx))
                    push!(vel, zero(SVector{2, T}))
                    push!(pt, Fluid)
                else
                    nx, ny, nz = 6, 6, 6
                    for k in -2:(nz - 1), j in -2:(ny + 1), i in -2:(nx + 1)
                        p = SVector{3, T}((i + T(0.5)) * dx, (j + T(0.5)) * dx, (k + T(0.5)) * dx)
                        is_fl = (0 <= i < nx) && (0 <= j < ny) && (0 <= k < nz)
                        push!(pos, p)
                        push!(pt, is_fl ? Fluid : Fixed)
                        push!(vel, is_fl ? SVector{3, T}(T(0.02) * sin(p[1]), T(0.01) * cos(p[2]), -T(0.03)) : zero(SVector{3, T}))
                    end
                    push!(pos, SVector{3, T}(T(3.0) * dx, T(3.0) * dx, T(nz + 4) * dx))
                    push!(vel, zero(SVector{3, T}))
                    push!(pt, Fluid)
                end
                n = length(pos)
                cl = CellListWorkspace{D, T}(n; reach = (D == 3 ? 2 : 1), x_reach = (D == 3 ? 4 : 1), partitioned = true)
                d_pos0 = CuArray(pos); d_vel0 = CuArray(vel); d_pt0 = CuArray(pt)
                d_pos = similar(d_pos0); d_vel = similar(d_vel0); d_pt = similar(d_pt0)
                d_cid = CUDA.zeros(Int32, n)
                update_cell_list!(cl, d_pos0, kernel.H⁻¹, (d_pos0, d_vel0, d_pt0, cl.CellIDScratch),
                    (d_pos, d_vel, d_pt, d_cid); particle_types = d_pt0)
                nf = Int(only(Array(cl.n_fluid_dev)))
                fb = max(1, cld(nf, 128)); ab = cld(n, 128)
                clip = Val(D == 3)
                cmeta = P._compute_coarse_meta(cl.grid, T, 0, nothing, kernel.H)
                for renorm in (false, true)
                    ws_ref = PPEWorkspace{T}(n); d_ref = CUDA.zeros(T, n); p_ref = CUDA.zeros(T, n)
                    ws_fus = PPEWorkspace{T}(n); d_fus = CUDA.zeros(T, n); p_fus = CUDA.zeros(T, n)
                    mg_ref = P._ensure_mg_workspace!(ws_ref, Val(D), n, Int(cmeta.ncoarse))
                    mg_fus = P._ensure_mg_workspace!(ws_fus, Val(D), n, Int(cmeta.ncoarse))
                    @cuda threads=1 blocks=1 P._store_mg_meta_kernel!(mg_ref.meta_dev, cmeta)
                    @cuda threads=1 blocks=1 P._store_mg_meta_kernel!(mg_fus.meta_dev, cmeta)

                    @cuda threads=1 blocks=1 P.ppe_reset_state_kernel!(ws_ref.pcg_scalars, ws_ref.pcg_flags, 1e-8, 1e-6, Int32(100))
                    P.launch_ppe_geometric_free_surface!(ws_ref, d_pos, d_pt, cl.CellStart, cl.grid_dev, kernel, m0, rho0;
                        WallCellStart = cl.WallCellStart, WallRowMask = cl.WallRowMask, CellID = d_cid,
                        n_fluid_dev = cl.n_fluid_dev, n_fluid = nf, sph_clip = (D == 3), fastmath = false, threads = 128)
                    P.launch_ppe_rhs!(ws_ref, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev, kernel, m0, rho0, dt;
                        Density = d_ref, free_surface = true, precomputed_fs = true, density_invariant = true,
                        update_density = true, kernel_gradient_renormalization = renorm, g = T(9.81),
                        WallCellStart = cl.WallCellStart, WallRowMask = cl.WallRowMask, CellID = d_cid,
                        n_fluid_dev = cl.n_fluid_dev, n_fluid = nf, sph_clip = (D == 3), fastmath = false,
                        accumulate_stats = true, threads = 128)
                    @cuda threads=128 blocks=ab P.ppe_prepare_kernel!(
                        p_ref, ws_ref.b, ws_ref.diag, ws_ref.inv_diag, ws_ref.free_surface, d_pt, nothing,
                        cl.n_fluid_dev, nothing, T(1e-6), ws_ref.pcg_scalars, ws_ref.pcg_flags,
                    )
                    @cuda threads=128 blocks=fb P.mg_assign_coarse_id_kernel!(
                        mg_ref.coarse_id, mg_ref.meta_dev, ws_ref.free_surface, d_pos, d_pt, nothing,
                        d_cid, cl.n_fluid_dev, cl.grid_dev, kernel.H⁻¹, nothing, ws_ref.pcg_flags, Val(true),
                    )

                    @cuda threads=1 blocks=1 P.ppe_reset_state_kernel!(ws_fus.pcg_scalars, ws_fus.pcg_flags, 1e-8, 1e-6, Int32(100))
                    P.launch_ppe_rhs!(ws_fus, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev, kernel, m0, rho0, dt;
                        Density = d_fus, free_surface = true, precomputed_fs = false, density_invariant = true,
                        update_density = true, kernel_gradient_renormalization = renorm, g = T(9.81),
                        WallCellStart = cl.WallCellStart, WallRowMask = cl.WallRowMask, CellID = d_cid,
                        n_fluid_dev = cl.n_fluid_dev, n_fluid = nf, sph_clip = (D == 3), fastmath = false,
                        accumulate_stats = true, geo_fs = true, lambda_low = 0.20, lambda_high = 0.75, threads = 128)
                    @cuda always_inline=true fastmath=false threads=128 blocks=fb P.ppe_geometric_fs_step2_kernel!(
                        ws_fus.free_surface, ws_fus.fs_normal, d_pos, d_pt,
                        cl.CellStart, cl.WallCellStart, cl.WallRowMask, d_cid, cl.n_fluid_dev, cl.grid_dev,
                        kernel, nothing, clip, ws_fus.b, ws_fus.diag, ws_fus.pcg_scalars, ws_fus.pcg_flags,
                    )
                    @cuda threads=128 blocks=ab P.ppe_prepare_kernel!(
                        p_fus, ws_fus.b, ws_fus.diag, ws_fus.inv_diag, ws_fus.free_surface, d_pt, nothing,
                        cl.n_fluid_dev, nothing, T(1e-6), ws_fus.pcg_scalars, ws_fus.pcg_flags,
                        mg_fus.coarse_id, mg_fus.meta_dev, d_pos, d_cid, cl.grid_dev, kernel.H⁻¹,
                    )

                    @test Array(ws_fus.free_surface) == Array(ws_ref.free_surface)
                    @test Array(mg_fus.coarse_id)[1:nf] == Array(mg_ref.coarse_id)[1:nf]
                    @test Array(ws_fus.pcg_flags) == Array(ws_ref.pcg_flags)
                    rtol_cmp = T === Float32 ? 1f-5 : 1e-12
                    @test isapprox(Array(ws_fus.lambda_min), Array(ws_ref.lambda_min); rtol = rtol_cmp, atol = rtol_cmp)
                    @test isapprox(Array(ws_fus.b), Array(ws_ref.b); rtol = rtol_cmp, atol = rtol_cmp)
                    @test isapprox(Array(ws_fus.diag), Array(ws_ref.diag); rtol = rtol_cmp, atol = rtol_cmp)
                    @test isapprox(Array(ws_fus.inv_diag), Array(ws_ref.inv_diag); rtol = rtol_cmp, atol = rtol_cmp)
                    @test isapprox(Array(d_fus), Array(d_ref); rtol = rtol_cmp, atol = rtol_cmp)
                    sc_ref = Array(ws_ref.pcg_scalars); sc_fus = Array(ws_fus.pcg_scalars)
                    @test isapprox(sc_fus[P.SC_SUM], sc_ref[P.SC_SUM]; rtol = 1e-5, atol = 1e-5)
                    @test isapprox(sc_fus[P.SC_B2], sc_ref[P.SC_B2]; rtol = 1e-5, atol = 1e-5)
                end
            end
        end
    end

    @testset "Nonperiodic multigrid stencil at edges and in thin grids" begin
        P = SPHExampleGPU.GPUPPE
        for dims in ((4, 3), (1, 5), (4, 3, 3), (1, 2, 3))
            D = length(dims)
            meta = P._make_coarse_meta(Int32.(one.(dims)), Int32.(zero.(dims)), Int32.(dims))
            n = meta.ncoarse
            u = Float64.(1:n)
            diag = fill(100.0, n)
            off = zeros(n, 3^D - 1)
            cells = CartesianIndices(dims)
            for (i, cell) in enumerate(cells)
                expected = diag[i] * u[i]
                slot = 0
                for delta in CartesianIndices(ntuple(_ -> -1:1, D))
                    iszero(delta) && continue
                    slot += 1
                    neighbor = cell + delta
                    checkbounds(Bool, cells, neighbor) || continue
                    off[i, slot] = slot
                    expected -= slot * u[LinearIndices(cells)[neighbor]]
                end

                @test P._coarse_apply_at(u, Int32(i), meta, diag, off, n, Val(D)) == expected
            end
        end
    end

    @testset "Periodic multigrid edges and corners" begin
        P = SPHExampleGPU.GPUPPE
        for periodic in ((true, false), (false, true), (true, true))
            dims = (Int32(5), Int32(3))
            meta = P._make_coarse_meta(one.(dims), zero.(dims), dims, periodic)
            n = meta.ncoarse
            u = Float64.(1:n) .^ 2
            diag = fill(100.0, n)
            off = zeros(n, 8)
            for i in Int32(1):n
                x, y = P._coarse_coords_from_id(meta, i)
                expected = diag[i] * u[i]
                for dy in Int32(-1):Int32(1), dx in Int32(-1):Int32(1)
                    dx == dy == 0 && continue
                    j = P._coarse_neighbor_id(meta, x, y, dx, dy)
                    j == 0 && continue
                    slot = P._coarse_slot(dx, dy)
                    off[i, slot] = slot
                    expected -= slot * u[j]
                end
                @test P._coarse_apply_at(u, i, meta, diag, off, n, Val(2)) == expected
            end
        end
    end

    @testset "ISPH graph replay across alternating buffers and eviction" begin
        ws = PPEWorkspace{Float32}(4)
        arrays = ntuple(_ -> CUDA.zeros(Float32, 4), 3)
        captures = Ref(0)
        key = (; kind = :test_swap)
        fill!(arrays[1], 1f0)
        for i in (1, 2, 1, 2, 3, 2, 3)
            a = arrays[i]
            fill!(a, 0f0)
            enqueue = () -> begin
                captures[] += 1
                fill!(a, Float32(i))
            end
            @test GPUPPE._launch_or_update_pcg_graph!(ws, key, (UInt(pointer(a)),), enqueue)
            @test all(==(Float32(i)), Array(a))
        end
        @test captures[] == 3
        @test length(ws.graph_alternates) == 1
        @test GPUPPE._captured_graph_count(ws) == 2

        pipeline = (; kind = :solve_pipeline)
        sources = (CUDA.ones(Float32, 4), CUDA.fill(2f0, 4))
        captures[] = 0
        for (i, j) in ((1, 1), (2, 1), (2, 2), (1, 2), (1, 1), (2, 1), (2, 2), (1, 2), (3, 2))
            dst = arrays[i]
            src = sources[j]
            fill!(dst, 0f0)
            enqueue = () -> begin
                captures[] += 1
                copyto!(dst, src)
            end
            @test GPUPPE._launch_or_update_pcg_graph!(ws, pipeline, (UInt(pointer(dst)), UInt(pointer(src))), enqueue)
            @test all(==(Float32(j)), Array(dst))
        end
        @test captures[] == 5
        @test GPUPPE._captured_graph_count(ws) == 6
    end

    @testset "Fixed-step ISPH phase graphs ignore the clock but respect clipped dt" begin
        CL = SPHExampleGPU.SPHCellList
        T = Float32
        dt = 1 / 1024
        dx = 0.05f0
        constants = SimulationConstants{T}(2; dx, ρ₀ = 1000f0, g = 0f0, c₀ = 10f0)
        kernel = SPHKernelInstance{2, T}(WendlandC2(); h = 1.3f0 * dx)
        points = [SVector(i * dx, j * dx) for i in 1:8 for j in 1:8]
        geoms = [SPHGeometry{2, T}(points; Density = 1000f0, GroupMarker = 1, Type = Fluid)]
        scheme = ISPHTimeStepping(fixed_dt = dt, shifting_strength = 0.0)
        meta = SimulationMetaData{2, T}(SimulationName = "phase_replay", SaveLocation = tempdir(),
            SimulationTime = 6.5dt, OutputTimes = 4dt, GPUClipTimeStepToOutput = true,
            GPURebuildSkin = 0.04, GPUUseGraph = true, TimeSteppingMode = scheme)
        particles = AllocateDataStructures(geoms, meta)
        gpu = upload_particles(particles, meta)
        cl = CellListWorkspace{2, T}(length(gpu); partitioned = true)
        sup = CL.GPUSupportArrays{2, T}(gpu, meta; kernel)
        motion = CL.MotionArrays(geoms, particles)
        state = SPHExampleGPU.GPUStepState.StepState{T}(; time = 0.0, iteration = 0, dx = 1f0 + kernel.h)
        st = CL.allocate_isph_state(gpu, ZeroViscosity())
        st.ppe.l2_bytes = 0
        for frame in 1:2
            meta.OutputIterationCounter = frame
            CL.isph_simulation_loop!(ZeroViscosity(), kernel, meta, constants, gpu, cl, sup,
                motion, nothing, nothing, nothing, nothing, state, st)
            for kind in (:isph_predictor, :isph_project_shift)
                key = only(k for k in keys(st.ppe.graphs) if k.kind === kind)
                @test haskey(st.ppe.graph_alternates, key) == (frame == 2)
                kind === :isph_project_shift && @test key.masked
                kind === :isph_project_shift && @test !key.device_dt_step
            end
        end
        @test meta.Iteration == 7
        @test meta.CurrentTimeStep == dt / 2
        @test st.ppe.graph_capture_failures == 0
    end

    @testset "Adaptive ISPH project-shift graph consumes device dt" begin
        T = Float32
        P = SPHExampleGPU.GPUPPE
        d_pos = CuArray(SVector{2, T}[zero(SVector{2, T})])
        d_vel = CUDA.zeros(SVector{2, T}, 1)
        d_acc = CuArray(SVector{2, T}[SVector{2, T}(1, 0)])
        d_type = CuArray([Fluid])
        d_dt = CuArray([0.5])
        P.launch_isph_corrector_update!(d_pos, d_vel, d_acc, d_type, zero(T); device_dt = d_dt)
        @test Array(d_vel)[1] ≈ SVector{2, T}(0.5, 0)
        @test Array(d_pos)[1] ≈ SVector{2, T}(0.125, 0)
        graph = CUDA.capture() do
            P.launch_isph_corrector_update!(d_pos, d_vel, d_acc, d_type, zero(T); device_dt = d_dt)
        end
        exec = CUDA.instantiate(graph)
        for step in (0.25, 0.125)
            fill!(d_dt, step)
            fill!(d_pos, zero(SVector{2, T}))
            fill!(d_vel, zero(SVector{2, T}))
            CUDA.launch(exec)
            @test Array(d_vel)[1][1] == step
            @test Array(d_pos)[1][1] == step^2 / 2
        end

        CL = SPHExampleGPU.SPHCellList
        dt = 1 / 1024
        dx = 0.05f0
        constants = SimulationConstants{T}(2; dx, ρ₀ = 1000f0, g = 0f0, c₀ = 10f0)
        kernel = SPHKernelInstance{2, T}(WendlandC2(); h = 1.3f0 * dx)
        points = [SVector(i * dx, j * dx) for i in 1:8 for j in 1:8]
        geoms = [SPHGeometry{2, T}(points; Density = 1000f0, GroupMarker = 1, Type = Fluid)]
        scheme = ISPHTimeStepping(max_dt = dt)
        meta = SimulationMetaData{2, T}(SimulationName = "adaptive_phase_replay", SaveLocation = tempdir(),
            SimulationTime = 6.5dt, OutputTimes = 4dt, GPUClipTimeStepToOutput = false,
            GPURebuildSkin = 0.04, GPUUseGraph = true, TimeSteppingMode = scheme)
        particles = AllocateDataStructures(geoms, meta)
        gpu = upload_particles(particles, meta)
        cl = CellListWorkspace{2, T}(length(gpu); partitioned = true)
        sup = CL.GPUSupportArrays{2, T}(gpu, meta; kernel)
        motion = CL.MotionArrays(geoms, particles)
        state = SPHExampleGPU.GPUStepState.StepState{T}(; time = 0.0, iteration = 0, dx = 1f0 + kernel.h)
        st = CL.allocate_isph_state(gpu, ZeroViscosity())
        st.ppe.l2_bytes = 0
        for frame in 1:2
            meta.OutputIterationCounter = frame
            CL.isph_simulation_loop!(ZeroViscosity(), kernel, meta, constants, gpu, cl, sup,
                motion, nothing, nothing, nothing, nothing, state, st)
            project_key = only(k for k in keys(st.ppe.graphs) if k.kind === :isph_project_shift)
            @test project_key.device_dt_step
        end
        @test st.ppe.graph_capture_failures == 0
    end

    @testset "Galerkin parent diagonal on incomplete grids" begin
        P = SPHExampleGPU.GPUPPE
        for dims in ((3, 3), (3, 3, 3))
            D = length(dims)
            n = prod(dims)
            meta = P._make_coarse_meta(ntuple(_ -> Int32(1), D), ntuple(_ -> Int32(0), D), Int32.(dims))
            r = Float32.(1:n)
            diag = fill(4f0, n)
            off = zeros(Float32, n * (3^D - 1))
            # A single internal edge cancels twice in the first parent's diagonal.
            off[1 + n * (P._coarse_slot(Int32(1), Int32(0), ntuple(_ -> Int32(0), D-2)...) - 1)] = 1
            off[2 + n * (P._coarse_slot(Int32(-1), Int32(0), ntuple(_ -> Int32(0), D-2)...) - 1)] = 1
            diag[end] = 0
            u = CUDA.zeros(Float32, n)
            @cuda threads=32 blocks=1 P._parent_correction_kernel!(u, CuArray(r), CuArray(diag), CuArray(off), Int32(n), CuArray([meta]))
            result = Array(u)
            children = vec(LinearIndices(dims)[ntuple(_ -> 1:2, D)...])
            @test all(≈(sum(r[children]) / (4 * length(children) - 2)), result[children])
            @test result[3] ≈ sum(r[children[1:2:end] .+ 2]) / (4 * length(children) ÷ 2)
            @test iszero(result[end])
        end
    end

    @testset "Resident ISPH step batches preserve outputs and convergence telemetry" begin
        CL = SPHExampleGPU.SPHCellList
        SS = SPHExampleGPU.GPUStepState
        clock = SS.StepState{Float32}(; dx = 0.05f0)
        t = 4096.125
        for (first_step, dt) in ((true, 0.00113), (false, 0.00084), (false, 0.00121), (true, 0.00017))
            first_step && (t += 0.125)
            @cuda threads=1 blocks=1 CL._isph_motion_clock_kernel!(clock.f, clock.i, CuArray([dt]), t, first_step)
            step = SS.DeviceStep{Float32}(Array(clock.f), Array(clock.i))
            @test SS.step_active(step)
            @test SS.step_time(step) == t
            @test SS.step_dt(step) == Float32(dt)
            t += dt
        end
        function run_batch(enabled, fixed, clip; combined = false, preconditioner = :multigrid_persistent, warm_start = :extrapolate)
            dx = 0.05f0
            kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = 1.3f0 * dx)
            constants = SimulationConstants{Float32}(2; dx, ρ₀ = 1000f0, g = 0f0, c₀ = 10f0)
            points = [SVector(i * dx, j * dx) for i in 1:12 for j in 1:12]
            data = particle_struct_array(points, 1000f0; Velocity = [0.02f0 * sin.(p) for p in points])
            geoms = [SPHGeometry{2, Float32}(Particles = data, GroupMarker = 1, Type = Fluid)]
            scheme = ISPHTimeStepping(max_dt = 1 / 1024, fixed_dt = fixed, batch_steps = enabled,
                pressure_gradient = :difference, incremental_pressure_weight = 0.5, trapezoidal_predictor = true,
                shifting_strength = 0.0,
                pressure_warm_start = warm_start, pressure_incremental = true, predictor_ab2 = combined,
                preconditioner = combined ? :multigrid_threelevel : preconditioner)
            meta = SimulationMetaData{2, Float32}(SimulationName = "step_batch", SaveLocation = tempdir(),
                SimulationTime = 24.5 / 1024, OutputTimes = 12.25 / 1024, GPUClipTimeStepToOutput = clip,
                GPURebuildSkin = 0.04, GPUMaxStepsPerSync = 4, GPUUseGraph = true, TimeSteppingMode = scheme)
            particles = AllocateDataStructures(geoms, meta)
            gpu = upload_particles(particles, meta)
            cl = CellListWorkspace{2, Float32}(length(gpu); partitioned = true)
            sup = CL.GPUSupportArrays{2, Float32}(gpu, meta; kernel)
            motion = CL.MotionArrays(geoms, particles)
            state = SPHExampleGPU.GPUStepState.StepState{Float32}(; dx = 1f0 + kernel.h)
            st = CL.allocate_isph_state(gpu, ZeroViscosity())
            for frame in 1:2
                meta.OutputIterationCounter = frame
                CL.isph_simulation_loop!(ZeroViscosity(), kernel, meta, constants, gpu, cl, sup,
                    motion, nothing, nothing, nothing, nothing, state, st)
                @test meta.Iteration == st.ppe.total_steps == st.ppe.interval_steps
                @test st.ppe.graph_capture_failures == 0
                @test st.time >= frame * 12.25 / 1024
            end
            order = sortperm(Array(gpu.ID))
            return (; st, x = Array(gpu.Position)[order], v = Array(gpu.Velocity)[order], rebuilds = cl.nrebuilds)
        end
        if CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH) == 1
            @test_throws ArgumentError run_batch(true, nothing, true)
            @test_throws ArgumentError run_batch(true, -1.0, false)
            combined = run_batch(true, nothing, false; combined = true)
            @test only(Array(combined.st.ab2_dt)) == Float32(combined.st.dt)
            @test combined.st.ppe.readbacks < combined.st.ppe.total_steps
            function compare_batch(fixed, clip; kwargs...)
                ref = run_batch(false, fixed, clip; kwargs...)
                bat = run_batch(true, fixed, clip; kwargs...)
                @test bat.st.time == ref.st.time
                @test bat.st.ppe.readbacks < ref.st.ppe.readbacks
                @test bat.st.ppe.total_steps == ref.st.ppe.total_steps
                @test bat.st.ppe.total_pcg_iters > 0
                @test bat.rebuilds == ref.rebuilds
                @test bat.x ≈ ref.x rtol = 1f-5
                @test bat.v ≈ ref.v rtol = 1f-3
            end
            for (fixed, clip) in ((nothing, false), (1 / 1024, false), (1 / 1024, true))
                compare_batch(fixed, clip)
            end
            for preconditioner in (:multigrid_complement, :multigrid_folded)
                compare_batch(nothing, false; preconditioner, warm_start = :balanced_extrapolate)
            end
        end
    end

    @testset "GPU PPE / PCG Optimizations: Pipelining, Partitioned, 3D SphClip, Graphs, Chebyshev & Multigrid" begin
        CL = SPHExampleGPU.SPHCellList
        P = SPHExampleGPU.GPUPPE
        @test P._first_pcg_chunk(true, 11, 8, 400) == 14
        @test P._first_pcg_chunk(true, 11, 8, 13) == 13
        @test P._first_pcg_chunk(true, 0, 8, 400) == 8
        @test P._first_pcg_chunk(false, 11, 8, 400) == 8
        @test P._first_pcg_chunk(true, 11, 8, 0) == 0

        # 1. Pipelined chunk sizes (even & odd), exact early exits (zero-RHS, warm-start iter-0, maxiter=0/1),
        #    and SPD preconditioner equivalence (:jacobi, :chebyshev, :multigrid) across 2D/3D and Float32/Float64
        for (D, T) in ((2, Float32), (2, Float64), (3, Float32), (3, Float64))
            dx = T(0.05)
            h = T(1.5) * dx
            kernel = SPHKernelInstance{D, T}(WendlandC2(); h = h)
            consts = SimulationConstants{T}(D; dx = dx, ρ₀ = T(1000.0), g = zero(T), c₀ = T(10.0))
            pos = SVector{D, T}[]
            vel = SVector{D, T}[]
            ptype = ParticleType[]
            if D == 2
                nx, ny = 36, 18
                for j in -3:(ny + 2), i in -3:(nx + 2)
                    x = (i + T(0.5)) * dx; y = (j + T(0.5)) * dx
                    is_fl = (0 <= i < nx) && (0 <= j < ny)
                    push!(pos, SVector{2, T}(x, y))
                    s = is_fl ? T(sin(pi * Float64(x) / (nx * Float64(dx))) * sin(pi * Float64(y) / (ny * Float64(dx)))) : zero(T)
                    push!(vel, SVector{2, T}(s, T(0.5) * s))
                    push!(ptype, is_fl ? Fluid : Fixed)
                end
            else
                nx3, ny3, nz3 = 28, 10, 10
                for k in -2:(nz3 + 1), j in -2:(ny3 + 1), i in -2:(nx3 + 1)
                    x = (i + T(0.5)) * dx; y = (j + T(0.5)) * dx; z = (k + T(0.5)) * dx
                    is_fl = (0 <= i < nx3) && (0 <= j < ny3) && (0 <= k < nz3)
                    push!(pos, SVector{3, T}(x, y, z))
                    s = (is_fl && i < 3) ? one(T) : zero(T)
                    push!(vel, SVector{3, T}(s, zero(T), zero(T)))
                    push!(ptype, is_fl ? Fluid : Fixed)
                end
            end

            n = length(pos)
            R = D == 3 ? 2 : 1
            Rx = 4
            cl = CellListWorkspace{D, T}(n; reach = R, x_reach = Rx, partitioned = true)
            d_pos0 = CuArray(pos); d_vel0 = CuArray(vel); d_pt0 = CuArray(ptype)
            d_pos = similar(d_pos0); d_vel = similar(d_vel0); d_pt = similar(d_pt0)
            d_cid = CUDA.zeros(Int32, n)
            update_cell_list!(cl, d_pos0, kernel.H⁻¹, (d_pos0, d_vel0, d_pt0, cl.CellIDScratch),
                (d_pos, d_vel, d_pt, d_cid); particle_types = d_pt0)
            nf = Int(only(Array(cl.n_fluid_dev)))
            @test nf == count(==(Fluid), ptype)
            ws = PPEWorkspace{T}(n)
            @test eltype(ws.pcg_scalars) === T
            dt = T(0.005)
            rtol = T === Float32 ? 1e-4 : 1e-7
            common = (;
                rtol, maxiter = 400,
                WallCellStart = cl.WallCellStart, WallRowMask = cl.WallRowMask, CellID = d_cid,
                n_fluid_dev = cl.n_fluid_dev, n_fluid = nf, host_grid = cl.grid,
                sph_clip = (D == 3), fastmath = true, use_graph = true,
                graph_generation = Int(cl.generation),
            )

            # Reference Jacobi check_every = 1 (strict IEEE, direct)
            p_ref = CUDA.zeros(T, n)
            it_ref, res_ref = solve_ppe!(p_ref, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev,
                kernel, consts, dt; common..., fastmath = false, use_graph = false,
                preconditioner = :jacobi, check_every = 1)
            @test it_ref > 5
            @test res_ref <= rtol
            hp_ref = Array(p_ref)
            p_scale = max(1.0, sqrt(mean(abs2, hp_ref[1:nf])))

            # Pipelined check_every = 4, 5 (odd!), 8 with CUDA graphs must match exact iter count & pressure
            for chk in (4, 5, 8)
                p_chk = CUDA.zeros(T, n)
                it_chk, res_chk = solve_ppe!(p_chk, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev,
                    kernel, consts, dt; common..., preconditioner = :jacobi, check_every = chk)
                @test res_chk <= rtol
                @test abs(it_chk - it_ref) <= 1
                @test sqrt(mean(abs2, Array(p_chk)[1:nf] .- hp_ref[1:nf])) / p_scale < (T === Float32 ? 2e-3 : 1e-6)
                @test all(iszero, Array(p_chk)[(nf + 1):n])
            end
            @test ws.graph_batches > 0
            @test ws.graph_capture_failures == 0
            if D == 2 && T === Float32
                ws.last_pcg_iters = 11
                p_a = CUDA.zeros(T, n)
                it_a, res_a = solve_ppe!(
                    p_a, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev,
                    kernel, consts, dt; common..., preconditioner = :jacobi, check_every = 8,
                )
                @test it_a > 0
                @test res_a <= rtol
                graph_count = length(ws.graphs)
                pipeline_key = only(filter(
                    key -> key.kind === :solve_pipeline && key.chunk_size == 6 && !key.finalizes,
                    collect(keys(ws.graphs)),
                ))
                p_b = CUDA.zeros(T, n)
                ws.last_pcg_iters = 11
                it_b, res_b = solve_ppe!(
                    p_b, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev,
                    kernel, consts, dt; common..., preconditioner = :jacobi, check_every = 8,
                )
                @test it_b == it_a
                @test res_b <= rtol
                @test length(ws.graphs) == graph_count
                @test ws.graph_signatures[pipeline_key][1][1] == UInt(pointer(p_b))
                @test last(ws.graph_alternates[pipeline_key])[2][1][1] == UInt(pointer(p_a))
                fill!(p_a, zero(T))
                ws.last_pcg_iters = 11
                _, res_swap = solve_ppe!(
                    p_a, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev,
                    kernel, consts, dt; common..., preconditioner = :jacobi, check_every = 8,
                )
                @test res_swap <= rtol
                @test Array(p_a) ≈ Array(p_b) rtol = 2e-3

                # A much longer first batch reuses the same six-phase cycle.
                # Early convergence must not finalize pressure on every replay.
                fill!(p_a, zero(T))
                ws.last_pcg_iters = 100
                before = ws.readbacks
                it_long, res_long = solve_ppe!(
                    p_a, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev,
                    kernel, consts, dt; common..., preconditioner = :jacobi, check_every = 8,
                )
                @test it_long == it_a
                @test res_long <= rtol
                @test ws.readbacks == before + 1
                @test Array(p_a) ≈ Array(p_b) rtol = 2e-3
                @test all(k.chunk_size <= 6 for k in keys(ws.graphs) if k.kind === :solve_pipeline)
            end

            # Warm-start iter-0 early exit & maxiter=0 / maxiter=1 / zero-RHS edge cases
            it_warm, res_warm = solve_ppe!(p_ref, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev,
                kernel, consts, dt; common..., preconditioner = :jacobi, check_every = 8)
            @test it_warm == 0
            @test res_warm <= rtol

            p_m1 = CUDA.zeros(T, n)
            it_m1, _ = solve_ppe!(p_m1, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev,
                kernel, consts, dt; common..., maxiter = 1, preconditioner = :jacobi, check_every = 8)
            @test it_m1 == 1

            p_zero = copy(p_ref)
            it_z, res_z = solve_ppe!(p_zero, ws, d_pos, CUDA.zeros(SVector{D, T}, n), d_pt,
                cl.CellStart, cl.grid_dev, kernel, consts, dt; common..., preconditioner = :multigrid, check_every = 8)
            @test it_z == 0 && res_z == 0.0
            @test all(iszero, Array(p_zero))

            # :chebyshev and :multigrid (2-level cell-grid exact Galerkin) converge to same pressure
            p_cheb = CUDA.zeros(T, n)
            it_cheb, res_cheb = solve_ppe!(p_cheb, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev,
                kernel, consts, dt; common..., preconditioner = :chebyshev, check_every = 4)
            @test it_cheb < it_ref
            @test res_cheb <= rtol
            @test iszero(ws.pcg_scalars_host[P._bank_rz(Val(it_cheb % 3))])
            @test sqrt(mean(abs2, Array(p_cheb)[1:nf] .- hp_ref[1:nf])) / p_scale < (T === Float32 ? 2e-3 : 1e-6)

            p_mg = CUDA.zeros(T, n)
            it_mg, res_mg = solve_ppe!(p_mg, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev,
                kernel, consts, dt; common..., preconditioner = :multigrid, check_every = 8)
            @test res_mg <= rtol
            # The final bank has the reduced residual but no unused preconditioner dot product.
            final_bank = Val(it_mg % 3)
            @test iszero(ws.pcg_scalars_host[P._bank_rz(final_bank)])
            @test ws.pcg_scalars_host[P.SC_LAST_R2] == ws.pcg_scalars_host[P._bank_r2(final_bank)]
            # 2-level cell-grid multigrid must cut PCG iterations significantly vs Jacobi
            @test it_mg <= (D == 2 ? (it_ref ÷ 2) : floor(Int, 0.75 * it_ref))
            @test sqrt(mean(abs2, Array(p_mg)[1:nf] .- hp_ref[1:nf])) / p_scale < (T === Float32 ? 2e-3 : 1e-6)

            if D == 2 && T === Float64
                p_zero_mixed = CUDA.zeros(Float64, n)
                mixed_common = merge(common, (; rtol = 1e-4, use_graph = false))
                it_zero_mixed, res_zero_mixed = solve_ppe!(
                    p_zero_mixed, ws, d_pos, CUDA.zeros(SVector{D, T}, n), d_pt,
                    cl.CellStart, cl.grid_dev, kernel, consts, dt;
                    mixed_common..., preconditioner = :multigrid, check_every = 8,
                    mixed_precision = true,
                )
                @test it_zero_mixed == 0 && res_zero_mixed == 0.0
                @test ws.mixed === nothing

                p_mixed = CUDA.zeros(Float64, n)
                it_mixed, res_mixed = solve_ppe!(
                    p_mixed, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev,
                    kernel, consts, dt;
                    mixed_common..., preconditioner = :multigrid, check_every = 8,
                    mixed_precision = true,
                )
                @test it_mixed > 0
                @test res_mixed <= 1e-4
                @test isapprox(Array(p_mixed)[1:nf], hp_ref[1:nf]; rtol = 2e-3, atol = 1e-5)
                @test ws.mixed !== nothing
                @test eltype(ws.mixed.solver.pcg_scalars) === Float32
            end
        end

        # Float64 residual checks must exclude the copied free-surface Dirichlet rows.
        let
            T = Float64
            dx = 0.05
            kernel = SPHKernelInstance{2, T}(WendlandC2(); h = 1.5 * dx)
            constants = SimulationConstants{T}(2; dx)
            positions = SVector{2, T}[]
            velocities = SVector{2, T}[]
            types = ParticleType[]
            for j in -2:9, i in -2:13
                p = SVector{2, T}((i + 0.5) * dx, (j + 0.5) * dx)
                fluid = 0 <= i < 12 && 0 <= j < 10
                wall = (j < 0 || i < 0 || i >= 12) && j < 10
                (fluid || wall) || continue
                push!(positions, p)
                push!(velocities, fluid ? SVector{2, T}(0.01 * sin(p[1]), 0.02 * cos(p[2])) : zero(SVector{2, T}))
                push!(types, fluid ? Fluid : Fixed)
            end
            n = length(positions)
            n_fluid = count(==(Fluid), types)
            d_pos = CuArray(positions); d_vel = CuArray(velocities); d_type = CuArray(types)
            d_pos_s = similar(d_pos); d_vel_s = similar(d_vel); d_type_s = similar(d_type)
            cells = CellListWorkspace{2, T}(n)
            update_cell_list!(cells, d_pos, inv(kernel.H), (d_pos, d_vel, d_type), (d_pos_s, d_vel_s, d_type_s))
            p_strict = CUDA.zeros(T, n); p_mixed = CUDA.zeros(T, n)
            ws_strict = PPEWorkspace{T}(n); ws_mixed = PPEWorkspace{T}(n)
            common = (;
                rtol = 1e-3, maxiter = 150, use_graph = false, preconditioner = :multigrid,
                host_grid = cells.grid, free_surface = true, free_surface_detection = :kernel_sum,
                free_surface_threshold = 0.9,
            )
            _, res_strict = solve_ppe!(
                p_strict, ws_strict, d_pos_s, d_vel_s, d_type_s, cells.CellStart, cells.grid_dev,
                kernel, constants, 0.005; common...,
            )
            _, res_mixed = solve_ppe!(
                p_mixed, ws_mixed, d_pos_s, d_vel_s, d_type_s, cells.CellStart, cells.grid_dev,
                kernel, constants, 0.005; common..., mixed_precision = true,
            )
            fs = Array(ws_mixed.free_surface)
            @test res_strict <= 1e-3 && res_mixed <= 1e-3
            @test any(==(UInt8(1)), fs)
            @test isapprox(Array(p_mixed)[1:n_fluid], Array(p_strict)[1:n_fluid]; rtol = 2e-3, atol = 1e-5)
        end

        # 2. Invalid preconditioner and pcg_check_every validation
        let
            dx = 0.1f0; kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = 1.5f0 * dx)
            consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0f0, c₀ = 10.0f0)
            pts = CuArray([SVector(0.0f0, 0.0f0), SVector(dx, 0.0f0)])
            vels = CUDA.zeros(SVector{2, Float32}, 2)
            pts_s = similar(pts); vels_s = similar(vels)
            pt0 = CuArray([Fluid, Fluid]); pt = similar(pt0)
            cl = CellListWorkspace{2, Float32}(2)
            update_cell_list!(cl, pts, kernel.H⁻¹, (pts, vels, pt0), (pts_s, vels_s, pt))
            ws = PPEWorkspace{Float32}(2)
            p = CUDA.zeros(Float32, 2)
            @test_throws ArgumentError solve_ppe!(p, ws, pts_s, vels_s, pt, cl.CellStart, cl.grid_dev,
                kernel, consts, 0.005f0; preconditioner = :invalid_prec)
            @test_throws ArgumentError solve_ppe!(p, ws, pts_s, vels_s, pt, cl.CellStart, cl.grid_dev,
                kernel, consts, 0.005f0; check_every = 0)
        end

        # 3. End-to-end 3D RunSimulation with partitioned + R=2 SphClip + CUDA graphs + :multigrid + :geometric FS
        let
            dx = 0.05; h = 1.5 * dx; nx, ny, nz = 10, 10, 10
            walls = SVector{3, Float64}[]; fluid = SVector{3, Float64}[]
            for k in -2:(nz + 1), j in -2:(ny + 1), i in -2:(nx + 1)
                p = SVector((i + 0.5) * dx, (j + 0.5) * dx, (k + 0.5) * dx)
                if k < 0 || i < 0 || i >= nx || j < 0 || j >= ny
                    k <= nz && push!(walls, p)
                elseif k < nz
                    push!(fluid, p)
                end
            end
            consts = SimulationConstants{Float32}(3; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 10.0)
            kernel = SPHKernelInstance{3, Float32}(WendlandC2(); h = Float32(h))
            T = Float32
            constants = consts
            geoms = [
                SPHGeometry{3, Float32}(fluid; Density = 1000.0f0, GroupMarker = 1, Type = Fluid),
                SPHGeometry{3, Float32}(walls; Density = 1000.0f0, GroupMarker = 2, Type = Fixed),
            ]
            function run_3d_opt(; part::Bool, ug::Bool, prec::Symbol, fm::Bool)
                geoms = [
                    SPHGeometry{3, Float32}(fluid; Density = 1000.0f0, GroupMarker = 1, Type = Fluid),
                    SPHGeometry{3, Float32}(walls; Density = 1000.0f0, GroupMarker = 2, Type = Fixed),
                ]
                dir = mktempdir()
                ts = ISPHTimeStepping(
                    rtol = 1e-4, maxiter = 200, free_surface = true,
                    free_surface_detection = :geometric,
                    boundary_pressure_bc = :adami, shifting_strength = 0.2, fixed_dt = 0.005,
                    preconditioner = prec, pcg_check_every = 8,
                )
                meta = SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "isph_3d_opt", SaveLocation = dir,
                    SimulationTime = 0.02, OutputTimes = 0.02,
                    OutputVariables = ["ID", "Pressure", "Velocity", "Type"],
                    ExportSingleVTKHDF = false, VisualizeInParaview = false, OpenLogFile = false,
                    GPUClipTimeStepToOutput = true,
                    GPUCellSubdivision = 2, GPUXCellSubdivision = 4,
                    GPUPartitionedCellList = part, GPUSphericalRowClip = part,
                    GPUUseGraph = ug, GPUInteractionFastMath = fm,
                    TimeSteppingMode = ts,
                )
                sp = AllocateDataStructures(geoms, meta)
                logger = SimulationLogger(dir)
                res = redirect_stdout(devnull) do
                    RunSimulation(;
                        SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
                        SimLogger = logger, SimParticles = sp, SimKernel = kernel,
                        SimViscosity = Laminar(ν₀ = 0.01), SimDensityDiffusion = ZeroDensityDiffusion(),
                        SimTimeStepping = ts,
                    )
                end
                isopen(logger.LoggerIo) && close(logger.LoggerIo)
                rm(dir; force = true, recursive = true)
                return res
            end

            r_ref = run_3d_opt(; part = false, ug = false, prec = :jacobi, fm = false)
            r_mg  = run_3d_opt(; part = true,  ug = true,  prec = :multigrid, fm = true)
            @test r_mg.configuration.effective.partitioned_cell_list == true
            @test r_mg.configuration.effective.spherical_row_clip == true
            @test r_mg.configuration.execution.path === :cuda_graph
            @test r_mg.configuration.execution.graph_batches > 0
            @test r_mg.configuration.execution.graph_capture_failures == 0
            @test r_mg.diagnostics.captured_graphs >= 1
            @test r_mg.performance.steps == r_ref.performance.steps

            p1 = r_ref.final_state.particles; p2 = r_mg.final_state.particles
            o1 = sortperm(p1.ID); o2 = sortperm(p2.ID)
            fl = [k for k in eachindex(o1) if p1.Type[o1[k]] == Fluid]
            @test maximum(norm(p1.Position[o1[k]] - p2.Position[o2[k]]) for k in fl) < 1e-4
            @test maximum(norm(p1.Velocity[o1[k]] - p2.Velocity[o2[k]]) for k in fl) < 5e-3
            @test sqrt(mean(abs2, p1.Pressure[o1[k]] - p2.Pressure[o2[k]] for k in fl)) < 15.0

            # Compare skin-reused graphs against direct per-step rebuilds with identical time integration.
            function run_skin_case(; skin::Float64, use_graph::Bool)
                dir = mktempdir()
                meta = SimulationMetaData{3, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = use_graph ? "ISPH_3D_Skin" : "ISPH_3D_SkinReference",
                    SaveLocation = dir,
                    SimulationTime = 0.015,
                    OutputTimes = 0.015,
                    VisualizeInParaview = false,
                    OpenLogFile = false,
                    GPUUseGraph = use_graph,
                    GPUCellSubdivision = 2,
                    GPUPartitionedCellList = true,
                    GPUSphericalRowClip = false,
                    GPURebuildSkin = skin,
                    GPUInteractionFastMath = true,
                    GPUInteractionAlwaysInline = true,
                    GPUAsyncOutput = false,
                    GPUSyncTimers = false,
                )
                logger = SimulationLogger(dir)
                pts = AllocateDataStructures(geoms, meta)
                res = redirect_stdout(devnull) do
                    RunSimulation(
                        SimGeometry = geoms,
                        SimMetaData = meta,
                        SimConstants = constants,
                        SimKernel = kernel,
                        SimLogger = logger,
                        SimParticles = pts,
                        SimViscosity = Laminar(ν₀ = 0.01),
                        SimDensityDiffusion = ZeroDensityDiffusion(),
                        SimTimeStepping = ISPHTimeStepping(
                            rtol = 1e-4, maxiter = 200, free_surface = true,
                            free_surface_detection = :geometric,
                            density_invariant = true, density_relaxation = 0.01,
                            boundary_pressure_bc = :adami,
                            shifting_strength = 0.2, max_shift_fraction = 0.05,
                            fixed_dt = 0.0025,
                            preconditioner = :multigrid,
                        ),
                    )
                end
                isopen(logger.LoggerIo) && close(logger.LoggerIo)
                rm(dir; force = true, recursive = true)
                return res
            end
            r_skin_ref = run_skin_case(; skin = 0.0, use_graph = false)
            r_skin = run_skin_case(; skin = 0.04, use_graph = true)
            @test r_skin.performance.steps == r_skin_ref.performance.steps
            @test r_skin.diagnostics.cell_list_rebuilds < r_skin_ref.diagnostics.cell_list_rebuilds
            @test r_skin.diagnostics.captured_graphs >= 3
            @test r_skin.configuration.execution.graph_capture_failures == 0
            @test r_skin.configuration.effective.rebuild_skin == 0.04
            p_ref_skin = r_skin_ref.final_state.particles
            p_skin = r_skin.final_state.particles
            o_ref_skin = sortperm(p_ref_skin.ID)
            o_skin = sortperm(p_skin.ID)
            fl_skin = [k for k in eachindex(o_ref_skin) if p_ref_skin.Type[o_ref_skin[k]] == Fluid]
            @test maximum(norm(p_ref_skin.Position[o_ref_skin[k]] - p_skin.Position[o_skin[k]]) for k in fl_skin) < 1e-4
            @test maximum(norm(p_ref_skin.Velocity[o_ref_skin[k]] - p_skin.Velocity[o_skin[k]]) for k in fl_skin) < 5e-3
            @test sqrt(mean(abs2, p_ref_skin.Pressure[o_ref_skin[k]] - p_skin.Pressure[o_skin[k]] for k in fl_skin)) < 15.0
        end
    end

    @testset "ISPH Diagnostics & Output Polish (StoreKernelOutput, _Timestep.csv, PCG telemetry)" begin
        function brute_kernel_sums(pos::Vector{SVector{D, TP}}, ptype, kernel::SPHKernelInstance{<:Any, D, T};
                                   periodicity = nothing) where {D, T, TP}
            n = length(pos)
            wsum = zeros(T, n)
            gwsum = zeros(SVector{D, T}, n)
            shifts = if periodicity === nothing
                [zero(SVector{D, TP})]
            elseif periodicity isa PeriodicBox{3}
                L = periodicity.lengths
                [SVector{3, TP}(ox * L[1], oy * L[2], oz * L[3]) for oz in -1:1, oy in -1:1, ox in -1:1] |> vec
            elseif periodicity isa PeriodicBox{2}
                L = periodicity.lengths
                [SVector{2, TP}(ox * L[1], oy * L[2]) for oy in -1:1, ox in -1:1] |> vec
            else
                tr = SVector{D, TP}(periodicity.translation)
                [zero(SVector{D, TP}), -tr, tr]
            end
            for i in 1:n
                ptype[i] == Frozen && continue
                xi = pos[i]
                wi = zero(T)
                gwi = zero(SVector{D, T})
                for sh in shifts
                    xq = xi + sh
                    same_img = iszero(sh)
                    for j in 1:n
                        (same_img && j == i) && continue
                        ptype[j] == Frozen && continue
                        xij = SVector{D, T}(xq - pos[j])
                        d2 = sum(abs2, xij)
                        (zero(T) < d2 < kernel.H²) || continue
                        dij = sqrt(d2)
                        q = dij * kernel.h⁻¹
                        wi += Wᵢⱼ(kernel, q)
                        gwi += ∇Wᵢⱼ(kernel, q, xij, dij)
                    end
                end
                wsum[i] = wi
                gwsum[i] = gwi
            end
            return wsum, gwsum
        end

        @testset "StoreKernelOutput in 2D Float32 (origin-shifted, partitioned, shifting, VTKHDF) & trajectory invariance" begin
            dx = 0.05
            h = 1.5 * dx
            nx, ny = 8, 6
            # Offset domain away from origin to exercise GPUOriginShift = true
            offset = SVector(10.0, 20.0)
            walls = SVector{2, Float64}[]
            fluid = SVector{2, Float64}[]
            for j in -2:(ny + 1), i in -2:(nx + 1)
                p = offset + SVector((i + 0.5) * dx, (j + 0.5) * dx)
                if j < 0 || i < 0 || i >= nx
                    push!(walls, p)
                elseif j < ny
                    push!(fluid, p)
                end
            end
            geoms = [
                SPHGeometry{2, Float32}(fluid; Density = 1000.0f0, GroupMarker = 1, Type = Fluid),
                SPHGeometry{2, Float32}(walls; Density = 1000.0f0, GroupMarker = 2, Type = Fixed),
            ]
            consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 10.0)
            kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(h))
            scheme = ISPHTimeStepping(
                rtol = 1e-4, maxiter = 150, free_surface = true,
                boundary_pressure_bc = :adami, shifting_strength = 0.3, fixed_dt = 0.005,
            )

            function run_kmode(::Type{KMode}) where {KMode}
                dir = mktempdir()
                out_vars = KMode === StoreKernelOutput ?
                    ["Pressure", "Velocity", "Kernel", "KernelGradient", "Type"] :
                    ["Pressure", "Velocity", "Type"]
                meta = SimulationMetaData{2, Float32, NoShifting, KMode, NoMDBC, NoLog}(
                    SimulationName = "isph_kout", SaveLocation = dir,
                    SimulationTime = 0.015, OutputTimes = 0.015,
                    OutputVariables = out_vars, ExportSingleVTKHDF = true,
                    VisualizeInParaview = false, OpenLogFile = false,
                    GPUClipTimeStepToOutput = true, GPUCompactBuffers = true,
                    GPUOriginShift = true, GPUPartitionedCellList = true,
                    TimeSteppingMode = scheme,
                )
                sp = AllocateDataStructures(geoms, meta)
                logger = SimulationLogger(dir)
                res = try
                    redirect_stdout(devnull) do
                        RunSimulation(
                            SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
                            SimLogger = logger, SimParticles = sp, SimKernel = kernel,
                            SimViscosity = Laminar(ν₀ = 0.01),
                            SimDensityDiffusion = ZeroDensityDiffusion(),
                            SimTimeStepping = scheme,
                        )
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
                vtk = joinpath(dir, "isph_kout.vtkhdf")
                vtk_k, vtk_kg = if KMode === StoreKernelOutput
                    h5open(vtk, "r") do f
                        root = haskey(f, "VTKHDF/Particles") ? f["VTKHDF/Particles"] : f["VTKHDF"]
                        n_last = Int(read(root["NumberOfPoints"])[end])
                        off = Int(read(root["Steps/PointOffsets"])[end])
                        cols = (off + 1):(off + n_last)
                        (read(root["PointData/Kernel"])[cols], read(root["PointData/KernelGradient"])[:, cols])
                    end
                else
                    (Float32[], zeros(Float32, 3, 0))
                end
                return (; res, sp, vtk_k, vtk_kg)
            end

            ref = run_kmode(NoKernelOutput)
            krun = run_kmode(StoreKernelOutput)
            @test !hasproperty(ref.sp, :Kernel)
            @test hasproperty(krun.sp, :Kernel) && hasproperty(krun.sp, :KernelGradient)

            # Bitwise trajectory & rebuild invariance
            o_ref = sortperm(ref.sp.ID)
            o_k = sortperm(krun.sp.ID)
            @test krun.res.final_state.iteration == ref.res.final_state.iteration
            @test krun.res.diagnostics.cell_list_rebuilds == ref.res.diagnostics.cell_list_rebuilds
            @test krun.sp.Position[o_k] == ref.sp.Position[o_ref]
            @test krun.sp.Velocity[o_k] == ref.sp.Velocity[o_ref]
            @test krun.sp.Pressure[o_k] == ref.sp.Pressure[o_ref]

            # Exact agreement with brute-force sums at final positions (both host and VTKHDF)
            w_exp, gw_exp = brute_kernel_sums(krun.sp.Position, krun.sp.Type, kernel)
            @test maximum(abs.(krun.sp.Kernel .- w_exp)) < 1e-3
            @test maximum(norm.(krun.sp.KernelGradient .- gw_exp)) < 2e-2
            @test all(>(0.0f0), krun.sp.Kernel)
            @test krun.vtk_k == krun.sp.Kernel
            for i in eachindex(krun.sp.KernelGradient)
                @test krun.vtk_kg[1, i] == krun.sp.KernelGradient[i][1]
                @test krun.vtk_kg[2, i] == krun.sp.KernelGradient[i][2]
                @test krun.vtk_kg[3, i] == 0.0f0
            end
        end

        @testset "StoreKernelOutput in 3D Float64 PeriodicBox + Frozen particle zeroing" begin
            dx = 0.25
            h = 1.5 * dx
            nx = 7
            L = nx * dx
            fluid = [SVector((i + 0.5) * dx, (j + 0.5) * dx, (k + 0.5) * dx)
                     for k in 0:(nx - 1), j in 0:(nx - 1), i in 0:(nx - 1)] |> vec
            per = PeriodicBox{3}((0.0, 0.0, 0.0), (L, L, L))
            geoms = [SPHGeometry{3, Float64}(fluid; Density = 1000.0, GroupMarker = 1, Type = Fluid)]
            dir = mktempdir()
            meta = SimulationMetaData{3, Float64, NoShifting, StoreKernelOutput, NoMDBC, NoLog}(
                SimulationName = "isph_kout_3d", SaveLocation = dir,
                SimulationTime = 0.01, OutputTimes = 0.01,
                OutputVariables = ["Pressure", "Kernel", "KernelGradient"],
                ExportSingleVTKHDF = true, VisualizeInParaview = false, OpenLogFile = false,
                GPUClipTimeStepToOutput = true, GPUPartitionedCellList = false,
                Periodicity = per,
                TimeSteppingMode = ISPHTimeStepping(rtol = 1e-4, maxiter = 60, fixed_dt = 0.005),
            )
            consts = SimulationConstants{Float64}(3; dx = dx, ρ₀ = 1000.0, g = 0.0, c₀ = 10.0)
            kernel = SPHKernelInstance{3, Float64}(WendlandC2(); h = h)
            sp = AllocateDataStructures(geoms, meta)
            sp.Velocity .= [SVector(sin(2pi * p[1] / L), cos(2pi * p[2] / L), 0.0) for p in sp.Position]
            logger = SimulationLogger(dir)
            res = try
                redirect_stdout(devnull) do
                    RunSimulation(
                        SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
                        SimLogger = logger, SimParticles = sp, SimKernel = kernel,
                        SimViscosity = ZeroViscosity(), SimDensityDiffusion = ZeroDensityDiffusion(),
                        SimTimeStepping = meta.TimeSteppingMode,
                    )
                end
            finally
                isopen(logger.LoggerIo) && close(logger.LoggerIo)
            end
            @test res.final_state.complete
            w_exp, gw_exp = brute_kernel_sums(sp.Position, sp.Type, kernel; periodicity = per)
            @test maximum(abs.(sp.Kernel .- w_exp)) < 1e-11
            @test maximum(norm.(sp.KernelGradient .- gw_exp)) < 1e-10

            # Direct launch_isph_kernel_output! zeroes Frozen particles and excludes them as neighbors
            CL = SPHExampleGPU.SPHCellList
            sp_fz = AllocateDataStructures(geoms, meta)
            sp_fz.Type[1] = Frozen
            gpu_fz = upload_particles(sp_fz, meta)
            cl_fz = CellListWorkspace{3, Float64}(length(gpu_fz); periodicity = per, partitioned = false)
            CL.rebuild_cell_list!(gpu_fz, cl_fz, kernel.H⁻¹)
            CUDA.fill!(gpu_fz.Kernel, 999.0)
            CUDA.fill!(gpu_fz.KernelGradient, SVector(9.0, 9.0, 9.0))
            launch_isph_kernel_output!(
                gpu_fz.Kernel, gpu_fz.KernelGradient, gpu_fz.Position, gpu_fz.Type,
                cl_fz.CellStart, cl_fz.grid_dev, kernel; periodicity = per,
            )
            hpos = Array(gpu_fz.Position); htype = Array(gpu_fz.Type)
            hk = Array(gpu_fz.Kernel); hkg = Array(gpu_fz.KernelGradient)
            fz_i = only(findall(==(Frozen), htype))
            @test hk[fz_i] == 0.0
            @test hkg[fz_i] == zero(SVector{3, Float64})
            w_fz, gw_fz = brute_kernel_sums(hpos, htype, kernel; periodicity = per)
            @test maximum(abs.(hk .- w_fz)) < 1e-11
            @test maximum(norm.(hkg .- gw_fz)) < 1e-10
        end

        @testset "GPUTimestepDiagnosticsEvery (_Timestep.csv) & criteria + Int64 IDs + trajectory invariance" begin
            expected_header = "OutputTime,Iteration,Time,TimeStep,Criterion,ParticleID,ConvectiveTimeStep,ViscousTimeStep,ForceTimeStep,MaxTimeStep,PCGIterations,PCGRelResidual,FreeSurfaceParticles"
            dx = 0.05
            h = 1.5 * dx
            nx, ny = 8, 6
            walls = SVector{2, Float64}[]
            fluid = SVector{2, Float64}[]
            for j in -2:(ny + 1), i in -2:(nx + 1)
                p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
                if j < 0 || i < 0 || i >= nx
                    push!(walls, p)
                elseif j < ny
                    push!(fluid, p)
                end
            end
            geoms = [
                SPHGeometry{2, Float32}(fluid; Density = 1000.0f0, GroupMarker = 1, Type = Fluid),
                SPHGeometry{2, Float32}(walls; Density = 1000.0f0, GroupMarker = 2, Type = Fixed),
            ]
            consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 10.0)
            kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(h))

            function run_dt_diag(; every = 0, scheme, visc = Laminar(ν₀ = 0.01),
                                 output_times = [0.004, 0.008, 0.012, 0.016],
                                 clip = false, init_vel_fn = nothing, id_offset = Int64(2)^54)
                dir = mktempdir()
                meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "isph_dt", SaveLocation = dir,
                    SimulationTime = last(output_times), OutputTimes = output_times,
                    OutputVariables = ["Pressure", "Velocity", "Type"],
                    ExportSingleVTKHDF = true, VisualizeInParaview = false, OpenLogFile = false,
                    GPUTimestepDiagnosticsEvery = every,
                    GPULegacyTimestep = false,
                    GPUOriginShift = true,
                    GPUClipTimeStepToOutput = clip,
                    GPUCompactBuffers = false,
                    TimeSteppingMode = scheme,
                )
                sp = AllocateDataStructures(geoms, meta)
                # Assign Int64 IDs above 2^54 (outside exact Float32/Float64 range) in reverse order
                n = length(sp)
                sp.ID .= [id_offset + (n + 1 - i) for i in 1:n]
                if init_vel_fn !== nothing
                    init_vel_fn(sp)
                end
                logger = SimulationLogger(dir)
                res = try
                    redirect_stdout(devnull) do
                        RunSimulation(
                            SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
                            SimLogger = logger, SimParticles = sp, SimKernel = kernel,
                            SimViscosity = visc, SimDensityDiffusion = ZeroDensityDiffusion(),
                            SimTimeStepping = scheme,
                        )
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
                csv_path = joinpath(dir, "isph_dt_Timestep.csv")
                rows = isfile(csv_path) ? readlines(csv_path) : String[]
                ord = sortperm(sp.ID)
                st = (; iter = res.final_state.iteration, time = res.final_state.time, dt = res.final_state.timestep,
                      pos = sp.Position[ord], vel = sp.Velocity[ord], p = sp.Pressure[ord])
                return (; res, rows, st, sp)
            end

            # 1. Adaptive convective-limited run (fast interior fluid particle): every=0 vs 1 vs 2 invariance
            scheme_conv = ISPHTimeStepping(
                rtol = 1e-4, maxiter = 150, free_surface = true, free_surface_threshold = 0.85,
                boundary_pressure_bc = :adami, cfl_convective = 0.05, cfl_viscous = 0.25, cfl_force = 0.8,
            )
            r0 = run_dt_diag(; every = 0, scheme = scheme_conv, visc = ZeroViscosity(),
                             init_vel_fn = sp -> begin
                                 fidx = findall(==(Fluid), sp.Type)
                                 sp.Velocity[fidx[5]] = SVector(5.0f0, 0.0f0)
                             end)
            r1 = run_dt_diag(; every = 1, scheme = scheme_conv, visc = ZeroViscosity(),
                             init_vel_fn = sp -> begin
                                 fidx = findall(==(Fluid), sp.Type)
                                 sp.Velocity[fidx[5]] = SVector(5.0f0, 0.0f0)
                             end)
            r2 = run_dt_diag(; every = 2, scheme = scheme_conv, visc = ZeroViscosity(),
                             init_vel_fn = sp -> begin
                                 fidx = findall(==(Fluid), sp.Type)
                                 sp.Velocity[fidx[5]] = SVector(5.0f0, 0.0f0)
                             end)
            @test isempty(r0.rows)
            @test r1.st == r0.st == r2.st
            @test length(r1.rows) == 5
            @test r1.rows[1] == expected_header
            @test r2.rows == r1.rows[[1, 3, 5]]
            for line in r1.rows[2:end]
                cols = split(line, ',')
                @test length(cols) == 13
                @test cols[5] == "convective"
                pid = parse(Int64, cols[6])
                @test pid > Int64(2)^54
                @test parse(Float64, cols[4]) ≈ parse(Float64, cols[7])
                @test parse(Float64, cols[1]) ≈ parse(Float64, cols[3]) + parse(Float64, cols[4]) atol = 1e-6
                @test parse(Int, cols[11]) >= 0
                @test parse(Float64, cols[12]) <= 1e-4 + 1e-9
                @test parse(Int, cols[13]) > 0
            end
            # Final row matches last_iterations / last_residual / free_surface_particles in diagnostics.pcg
            last_cols = split(r1.rows[end], ',')
            @test parse(Int, last_cols[2]) == r1.res.final_state.iteration
            @test parse(Int, last_cols[11]) == r1.res.diagnostics.pcg.last_iterations
            @test parse(Float64, last_cols[12]) ≈ r1.res.diagnostics.pcg.last_residual
            @test parse(Int, last_cols[13]) == r1.res.diagnostics.pcg.free_surface_particles

            # 2. Direct unit test of compute_isph_dt_with_diagnostics criteria & lowest-ID tie-breaking
            let
                CL = SPHExampleGPU.SPHCellList
                T = Float32
                n = 6
                vel = fill(SVector{2, T}(0, 0), n)
                acc = fill(SVector{2, T}(0, 0), n)
                vel[2] = SVector{2, T}(10, 0)
                vel[5] = SVector{2, T}(10, 0) # tie -> lowest stable ID wins
                acc[3] = SVector{2, T}(0, 1e6)
                acc[4] = SVector{2, T}(0, 1e6) # tie -> lowest stable ID wins
                ptype = ParticleType[Fluid, Fluid, Fluid, Fluid, Moving, Fixed]
                ids = Int64[Int64(2)^54 + k for k in (6, 5, 4, 2, 1, 3)]
                ws_d = PPEWorkspace{T}(n)
                diag_d = GPUPPE.ISPHTimestepDiagnostics{T, Int64}(n)
                d_v = CuArray(vel); d_a = CuArray(acc); d_t = CuArray(ptype); d_id = CuArray(ids)
                # Force-limited (huge acc) -> ties at index 3 (id +4) and index 4 (id +2) -> +2 wins
                dt_f, info_f = GPUPPE.compute_isph_dt_with_diagnostics(
                    ws_d, diag_d, d_v, d_a, d_t, d_id, kernel, consts, ZeroViscosity(),
                    ISPHTimeStepping(cfl_convective = 0.25, cfl_force = 0.25))
                @test info_f.criterion === :force
                @test info_f.has_particle && info_f.particle_id == Int64(2)^54 + 2
                @test dt_f == GPUPPE.compute_isph_dt(ws_d, d_v, d_a, d_t, kernel, consts, ZeroViscosity(),
                    ISPHTimeStepping(cfl_convective = 0.25, cfl_force = 0.25))
                # Convective-limited -> ties at index 2 (Fluid, id +5) and index 5 (Moving, id +1) -> +1 wins
                d_a0 = CUDA.zeros(SVector{2, T}, n)
                dt_c, info_c = GPUPPE.compute_isph_dt_with_diagnostics(
                    ws_d, diag_d, d_v, d_a0, d_t, d_id, kernel, consts, ZeroViscosity(),
                    ISPHTimeStepping(cfl_convective = 0.25, cfl_force = 0.25))
                @test info_c.criterion === :convective
                @test info_c.has_particle && info_c.particle_id == Int64(2)^54 + 1
                # Viscous-limited (large ν₀) -> blank particle ID
                dt_v, info_v = GPUPPE.compute_isph_dt_with_diagnostics(
                    ws_d, diag_d, d_v, d_a0, d_t, d_id, kernel, consts, Laminar(ν₀ = 10.0),
                    ISPHTimeStepping(cfl_convective = 0.25, cfl_viscous = 0.125))
                @test info_v.criterion === :viscous && !info_v.has_particle
                # max_dt-limited -> blank particle ID
                dt_m, info_m = GPUPPE.compute_isph_dt_with_diagnostics(
                    ws_d, diag_d, d_v, d_a0, d_t, d_id, kernel, consts, ZeroViscosity(),
                    ISPHTimeStepping(max_dt = 1e-6))
                @test info_m.criterion === :max_dt && !info_m.has_particle && dt_m == 1e-6
            end

            # 3. Fixed dt (exact multiple -> "fixed") vs clipped irregular output deadline ("output")
            r_fix = run_dt_diag(; every = 1,
                scheme = ISPHTimeStepping(rtol = 1e-4, maxiter = 100, free_surface = true, fixed_dt = 0.005),
                output_times = [0.010, 0.013], clip = true)
            @test length(r_fix.rows) == 3
            cols_exact = split(r_fix.rows[2], ',')
            cols_clip = split(r_fix.rows[3], ',')
            @test cols_exact[5] == "fixed" && cols_exact[6] == ""
            @test cols_clip[5] == "output" && cols_clip[6] == ""
            @test parse(Float64, cols_clip[4]) ≈ 0.003 atol = 1e-6
        end

        @testset "PCG telemetry in SimulationLogger (StoreLog), SimulationResult.diagnostics.pcg, OpenChannel & Report" begin
            dx = 0.05
            h = 1.5 * dx
            nx, ny = 8, 6
            walls = SVector{2, Float64}[]
            fluid = SVector{2, Float64}[]
            for j in -2:(ny + 1), i in -2:(nx + 1)
                p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
                if j < 0 || i < 0 || i >= nx
                    push!(walls, p)
                elseif j < ny
                    push!(fluid, p)
                end
            end
            geoms = [
                SPHGeometry{2, Float32}(fluid; Density = 1000.0f0, GroupMarker = 1, Type = Fluid),
                SPHGeometry{2, Float32}(walls; Density = 1000.0f0, GroupMarker = 2, Type = Fixed),
            ]
            consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 10.0)
            kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(h))
            scheme_fs = ISPHTimeStepping(
                rtol = 1e-4, maxiter = 150, free_surface = true, free_surface_threshold = 0.85,
                boundary_pressure_bc = :adami, fixed_dt = 0.005,
            )

            function run_logged(::Type{LMode}, scheme) where {LMode}
                dir = mktempdir()
                meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, LMode}(
                    SimulationName = "isph_log", SaveLocation = dir,
                    SimulationTime = 0.02, OutputTimes = [0.01, 0.02],
                    OutputVariables = ["Pressure", "Velocity", "Type"],
                    ExportSingleVTKHDF = true, VisualizeInParaview = false, OpenLogFile = false,
                    GPUClipTimeStepToOutput = true, TimeSteppingMode = scheme,
                )
                sp = AllocateDataStructures(geoms, meta)
                logger = SimulationLogger(dir)
                res = try
                    redirect_stdout(devnull) do
                        RunSimulation(
                            SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
                            SimLogger = logger, SimParticles = sp, SimKernel = kernel,
                            SimViscosity = Laminar(ν₀ = 0.01),
                            SimDensityDiffusion = ZeroDensityDiffusion(),
                            SimTimeStepping = scheme,
                        )
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
                log_text = read(joinpath(dir, "SimulationOutput.log"), String)
                return (; dir, meta, res, log_text)
            end

            r_store = run_logged(StoreLog, scheme_fs)
            r_nolog = run_logged(NoLog, scheme_fs)
            pcg = r_store.res.diagnostics.pcg
            @test pcg == r_nolog.res.diagnostics.pcg
            @test pcg.solves == r_store.res.performance.steps == 4
            @test pcg.total_iterations > 0
            @test pcg.mean_iterations ≈ pcg.total_iterations / pcg.solves
            @test 0.0 <= pcg.max_residual <= 1e-4 + 1e-9
            @test pcg.last_iterations >= 0
            @test pcg.last_residual <= pcg.max_residual + 1e-12
            @test pcg.free_surface_particles > 0
            @test pcg.mean_free_surface_particles > 0.0
            @test pcg.max_free_surface_particles >= pcg.free_surface_particles

            # Check SimulationLogger per-interval and final summary PCG telemetry lines
            @test occursin(r"Part_0000\b[^\n]*missing\s*$"m, r_store.log_text)
            @test !occursin(r"Part_0000[^\n]*PCG mean_iter=", r_store.log_text)
            part_pcg_lines = collect(eachmatch(r"^Part_000[12]\b[^\n]*\| PCG mean_iter=\d+\.\d{2}, max_res=\d+\.\d{3}e[+-]\d+, free_surface=(\d+)"m, r_store.log_text))
            @test length(part_pcg_lines) == 2
            @test parse(Int, part_pcg_lines[end].captures[1]) == pcg.free_surface_particles
            @test occursin(r"^ISPH PCG telemetry: 4 solves, mean \d+\.\d{2} iters/solve \(\d+ total\), max residual = \d+\.\d{3}e[+-]\d+, free-surface particles = \d+ \(mean \d+\.\d, max \d+\)"m, r_store.log_text)

            # Typst report generation works with ISPH StoreLog and includes PCG rows
            rep = write_simulation_report(
                r_store.res, consts;
                output_dir = r_store.dir, simulation_time = 0.02,
                metadata = r_store.meta, geometry = geoms, kernel = kernel,
                viscosity = Laminar(ν₀ = 0.01), density_diffusion = ZeroDensityDiffusion(),
                compile_pdf = false,
            )
            typ_src = read(rep.typ_path, String)
            @test occursin("ISPH PCG solves", typ_src)
            @test occursin("ISPH PCG mean iterations", typ_src)
            @test occursin("ISPH PCG max residual", typ_src)
            @test occursin("ISPH free-surface particles", typ_src)

            # Geometric free-surface detector also reports exact free-surface particle count
            scheme_geo = ISPHTimeStepping(
                rtol = 1e-4, maxiter = 150, free_surface = true,
                free_surface_detection = :geometric,
                boundary_pressure_bc = :adami, fixed_dt = 0.005,
            )
            r_geo = run_logged(NoLog, scheme_geo)
            @test r_geo.res.diagnostics.pcg.solves == 4
            @test r_geo.res.diagnostics.pcg.free_surface_particles >= nx - 2
            @test r_geo.res.diagnostics.pcg.max_free_surface_particles >= r_geo.res.diagnostics.pcg.free_surface_particles

            # Closed domain (free_surface = false) reports 0 free-surface particles
            scheme_closed = ISPHTimeStepping(rtol = 1e-4, maxiter = 100, free_surface = false, fixed_dt = 0.005)
            r_closed = run_logged(NoLog, scheme_closed)
            @test r_closed.res.diagnostics.pcg.solves == 4
            @test r_closed.res.diagnostics.pcg.free_surface_particles == 0
            @test r_closed.res.diagnostics.pcg.mean_free_surface_particles == 0.0
            @test r_closed.res.diagnostics.pcg.max_free_surface_particles == 0

            # OpenChannel (outlet Dirichlet UInt8(2), free_surface = false) must NOT count outlet buffers as free-surface
            let
                dx_o = 0.02; h_o = 0.04
                water = [SVector(Float64(x), Float64(y)) for x in 0.01:0.02:0.39 for y in 0.02:0.02:0.16]
                inlet = [SVector(-0.01, Float64(y)) for y in 0.02:0.02:0.16]
                outlet = [SVector(0.41, Float64(y)) for y in 0.02:0.02:0.16]
                geom0 = [SPHGeometry{2, Float32}(pts; Density = 1000, Type = Fluid, GroupMarker = m)
                         for (m, pts) in enumerate((water, inlet, outlet))]
                flow = OpenChannel{Float32}(Inlet = -0.01, Outlet = 0.41, WaterLevel = 0.16, Velocity = 1.0,
                    Spacing = dx_o, Duration = 0.01, OutletLayers = 5)
                geoms_o = open_channel_geometry(geom0, flow)
                dir_o = mktempdir()
                meta_o = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "isph_open_fs0", SaveLocation = dir_o,
                    SimulationTime = 0.01, OutputTimes = 0.01,
                    VisualizeInParaview = false, OpenLogFile = false,
                    GPUClipTimeStepToOutput = true,
                    TimeSteppingMode = ISPHTimeStepping(rtol = 1e-4, maxiter = 100, free_surface = false,
                        shifting_strength = 0.0, fixed_dt = 0.005),
                )
                consts_o = SimulationConstants{Float32}(2; dx = dx_o, g = 0.0, c₀ = 20.0)
                kernel_o = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(h_o))
                sp_o = AllocateDataStructures(geoms_o, meta_o)
                logger_o = SimulationLogger(dir_o)
                res_o = try
                    redirect_stdout(devnull) do
                        RunSimulation(
                            SimGeometry = geoms_o, SimMetaData = meta_o, SimConstants = consts_o,
                            SimParticles = sp_o, SimLogger = logger_o, SimKernel = kernel_o,
                            SimViscosity = ZeroViscosity(), SimDensityDiffusion = ZeroDensityDiffusion(),
                            SimTimeStepping = meta_o.TimeSteppingMode, SimOpenBoundaries = flow,
                        )
                    end
                finally
                    isopen(logger_o.LoggerIo) && close(logger_o.LoggerIo)
                end
                @test res_o.diagnostics.pcg.solves >= 2
                @test res_o.diagnostics.pcg.free_surface_particles == 0
                @test res_o.diagnostics.pcg.max_free_surface_particles == 0
            end
        end
    end

    @testset "Bonet & Lok (1999) Kernel-Gradient Renormalization" begin
        # 1. Exact 1st-order linear velocity divergence & pressure gradient on disordered
        #    particles near walls across 2D/3D, Float32/Float64, unpartitioned & partitioned
        #    (both WallRowMask and full-row wall walk), plus non-radial CubicSpline.
        for (D, T, ktype, part, use_mask) in (
            (2, Float32, WendlandC2(),     false, false),
            (2, Float32, WendlandC2(),     true,  true),
            (2, Float32, WendlandC2(),     true,  false),
            (2, Float64, WendlandC2(),     false, false),
            (2, Float64, WendlandC2(),     true,  true),
            (2, Float64, CubicSpline(0.05), false, false),
            (2, Float64, CubicSpline(0.05), true,  true),
            (3, Float32, WendlandC2(),     false, false),
            (3, Float32, WendlandC2(),     true,  true),
            (3, Float64, WendlandC2(),     false, false),
            (3, Float64, WendlandC2(),     true,  true),
        )
            rng = MersenneTwister(1999 + 17 * D + (T === Float64 ? 1 : 0))
            dx = T(D == 2 ? 0.05 : 0.1)
            h = T(1.5) * dx
            kernel = SPHKernelInstance{D, T}(ktype; h = h)
            consts = SimulationConstants{T}(D; dx = dx, ρ₀ = T(1000.0), c₀ = T(10.0))

            pos = SVector{D, T}[]
            vel = SVector{D, T}[]
            prs = T[]
            ptype = ParticleType[]

            if D == 2
                A = @SMatrix T[1.7 -2.3; 0.9 -0.5] # true div = 1.2 (non-symmetric shear + expansion)
                v0 = SVector{2, T}(0.4, -0.8)
                c_p = SVector{2, T}(350.0, -210.0)
                p0 = T(1200.0)
                for j in -3:13, i in -3:13
                    is_fl = (0 <= i <= 10) && (0 <= j <= 10)
                    jit = is_fl ? SVector{2, T}(T(0.26 * (2 * rand(rng) - 1)) * dx,
                                                T(0.26 * (2 * rand(rng) - 1)) * dx) : zero(SVector{2, T})
                    x = SVector{2, T}(i * dx, j * dx) + jit
                    push!(pos, x); push!(vel, v0 + A * x); push!(prs, p0 + dot(c_p, x))
                    push!(ptype, is_fl ? Fluid : Fixed)
                end
                true_div = Float64(A[1, 1] + A[2, 2])
                expected_ap = -SVector{2, Float64}(c_p) / Float64(consts.ρ₀)
            else
                A = @SMatrix T[1.3 -1.9 0.7; 0.6 -0.8 1.5; -1.1 0.4 0.9] # true div = 1.4
                v0 = SVector{3, T}(0.2, -0.3, 0.5)
                c_p = SVector{3, T}(250.0, -180.0, 410.0)
                p0 = T(900.0)
                for k in -3:7, j in -3:7, i in -3:7
                    is_fl = (0 <= i <= 4) && (0 <= j <= 4) && (0 <= k <= 4)
                    jit = is_fl ? SVector{3, T}(T(0.24 * (2 * rand(rng) - 1)) * dx,
                                                T(0.24 * (2 * rand(rng) - 1)) * dx,
                                                T(0.24 * (2 * rand(rng) - 1)) * dx) : zero(SVector{3, T})
                    x = SVector{3, T}(i * dx, j * dx, k * dx) + jit
                    push!(pos, x); push!(vel, v0 + A * x); push!(prs, p0 + dot(c_p, x))
                    push!(ptype, is_fl ? Fluid : Fixed)
                end
                true_div = Float64(A[1, 1] + A[2, 2] + A[3, 3])
                expected_ap = -SVector{3, Float64}(c_p) / Float64(consts.ρ₀)
            end

            n = length(pos)
            d_pos = CuArray(pos); d_vel = CuArray(vel); d_prs = CuArray(prs); d_pt = CuArray(ptype)
            d_pos_s = similar(d_pos); d_vel_s = similar(d_vel); d_prs_s = similar(d_prs); d_pt_s = similar(d_pt)
            cl = CellListWorkspace{D, T}(n; partitioned = part)
            if part
                update_cell_list!(cl, d_pos, kernel.H⁻¹, (d_pos, d_vel, d_prs, d_pt),
                                  (d_pos_s, d_vel_s, d_prs_s, d_pt_s); particle_types = d_pt)
            else
                update_cell_list!(cl, d_pos, kernel.H⁻¹, (d_pos, d_vel, d_prs, d_pt),
                                  (d_pos_s, d_vel_s, d_prs_s, d_pt_s))
            end
            d_pos, d_vel, d_prs, d_pt = d_pos_s, d_vel_s, d_prs_s, d_pt_s

            ws = PPEWorkspace{T}(n)
            dt = T(0.01)
            wcs = part ? cl.WallCellStart : nothing
            wrm = (part && use_mask && !isempty(cl.WallRowMask)) ? cl.WallRowMask : nothing
            nfd = part ? cl.n_fluid_dev : nothing
            nfh = part ? Int(Array(cl.n_fluid_dev)[1]) : -1

            launch_ppe_rhs!(ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev, kernel, consts.m₀, consts.ρ₀, dt;
                kernel_gradient_renormalization = false, WallCellStart = wcs, WallRowMask = wrm,
                n_fluid_dev = nfd, n_fluid = nfh, fastmath = false)
            b_raw = Array(ws.b)
            launch_ppe_rhs!(ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev, kernel, consts.m₀, consts.ρ₀, dt;
                kernel_gradient_renormalization = true, WallCellStart = wcs, WallRowMask = wrm,
                n_fluid_dev = nfd, n_fluid = nfh, fastmath = false)
            b_ren = Array(ws.b)

            h_pt = Array(d_pt)
            fidx = findall(==(Fluid), h_pt)
            widx = findall(==(Fixed), h_pt)
            expected_rhs = -Float64(consts.ρ₀ / dt) * true_div
            err_div_raw = maximum(abs.(Float64.(b_raw[fidx]) .- expected_rhs)) / abs(expected_rhs)
            err_div_ren = maximum(abs.(Float64.(b_ren[fidx]) .- expected_rhs)) / abs(expected_rhs)
            tol = T === Float32 ? 1e-5 : 1e-12
            @test err_div_raw > 0.05
            @test err_div_ren < tol

            d_ap_raw = CUDA.zeros(SVector{D, T}, n)
            d_ap_ren = CUDA.zeros(SVector{D, T}, n)
            launch_ppe_project!(d_ap_raw, d_prs, d_pos, d_pt, cl.CellStart, cl.grid_dev, kernel, consts.m₀, consts.ρ₀;
                pressure_gradient = :difference, boundary_pressure_bc = :adami, boundary_forces = true,
                kernel_gradient_renormalization = false, WallCellStart = wcs, WallRowMask = wrm,
                n_fluid_dev = nfd, n_fluid = nfh, fastmath = false)
            launch_ppe_project!(d_ap_ren, d_prs, d_pos, d_pt, cl.CellStart, cl.grid_dev, kernel, consts.m₀, consts.ρ₀;
                pressure_gradient = :difference, boundary_pressure_bc = :adami, boundary_forces = true,
                kernel_gradient_renormalization = true, WallCellStart = wcs, WallRowMask = wrm,
                n_fluid_dev = nfd, n_fluid = nfh, fastmath = false)
            ap_raw = Array(d_ap_raw); ap_ren = Array(d_ap_ren)
            err_p_raw = maximum(norm(SVector{D, Float64}(ap_raw[k]) - expected_ap) for k in fidx) / norm(expected_ap)
            err_p_ren = maximum(norm(SVector{D, Float64}(ap_ren[k]) - expected_ap) for k in fidx) / norm(expected_ap)
            @test err_p_raw > 0.05
            @test err_p_ren < tol

            # Wall/body surface pressure force must NOT be rescaled by half-space Bᵢ
            @test ap_ren[widx] == ap_raw[widx]
        end

        # 2. Pure divergence-free wall shear v = (γ y, 0) on disordered particles + truncated
        #    free-surface linear pressure + ill-conditioned fallback (Lᵢ = I) & validation
        let
            T = Float64
            rng = MersenneTwister(2026)
            dx = 0.05; h = 1.5 * dx
            kernel = SPHKernelInstance{2, T}(WendlandC2(); h = h)
            consts = SimulationConstants{T}(2; dx = dx, ρ₀ = 1000.0, c₀ = 10.0)
            pos = SVector{2, T}[]; vel = SVector{2, T}[]; prs = T[]; ptype = ParticleType[]
            # Open top (truncated support at y = 8*dx) + walls on bottom/sides
            for j in -3:8, i in -3:11
                is_fl = (0 <= i <= 8) && (0 <= j <= 8)
                jit = is_fl ? SVector{2, T}(0.2 * (2 * rand(rng) - 1) * dx, 0.2 * (2 * rand(rng) - 1) * dx) : zero(SVector{2, T})
                x = SVector{2, T}(i * dx, j * dx) + jit
                push!(pos, x)
                push!(vel, SVector{2, T}(3.0 * x[2], 0.0)) # pure Couette shear: exact div(v) = 0
                push!(prs, 1000.0 * 9.81 * (0.45 - x[2]))  # exact hydrostatic linear pressure
                push!(ptype, is_fl ? Fluid : Fixed)
            end
            # Add an isolated splash droplet (Bᵢ = 0 -> λ_min = 0 -> must safely fall back to Lᵢ = I)
            droplet_pos = SVector{2, T}(0.2, 2.0)
            push!(pos, droplet_pos); push!(vel, SVector{2, T}(1.0, -2.0)); push!(prs, 0.0); push!(ptype, Fluid)

            n = length(pos)
            d_pos = CuArray(pos); d_vel = CuArray(vel); d_prs = CuArray(prs); d_pt = CuArray(ptype)
            d_pos_s = similar(d_pos); d_vel_s = similar(d_vel); d_prs_s = similar(d_prs); d_pt_s = similar(d_pt)
            cl = CellListWorkspace{2, T}(n)
            update_cell_list!(cl, d_pos, kernel.H⁻¹, (d_pos, d_vel, d_prs, d_pt), (d_pos_s, d_vel_s, d_prs_s, d_pt_s))
            d_pos, d_vel, d_prs, d_pt = d_pos_s, d_vel_s, d_prs_s, d_pt_s
            ws = PPEWorkspace{T}(n)
            dt = 0.01

            launch_ppe_rhs!(ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev, kernel, consts.m₀, consts.ρ₀, dt;
                kernel_gradient_renormalization = false, fastmath = false)
            b_raw = Array(ws.b)
            launch_ppe_rhs!(ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev, kernel, consts.m₀, consts.ρ₀, dt;
                kernel_gradient_renormalization = true, fastmath = false)
            b_ren = Array(ws.b)
            # High min_eigenvalue forces fallback Lᵢ = I everywhere -> exact match to unrenormalized
            launch_ppe_rhs!(ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev, kernel, consts.m₀, consts.ρ₀, dt;
                kernel_gradient_renormalization = true, renormalization_min_eigenvalue = 10.0, fastmath = false)
            b_fb = Array(ws.b)

            h_pos = Array(d_pos); h_pt = Array(d_pt)
            bulk_fl = [k for k in eachindex(h_pt) if h_pt[k] == Fluid && h_pos[k][2] < 1.0]
            drop_k = only(findall(k -> h_pt[k] == Fluid && h_pos[k][2] > 1.5, eachindex(h_pt)))
            @test maximum(abs.(b_raw[bulk_fl])) > 1e3 # raw shear produces large spurious RHS
            @test maximum(abs.(b_ren[bulk_fl])) < 1e-8 # Bonet-Lok eliminates shear-to-divergence coupling
            @test b_ren[drop_k] == 0.0 && isfinite(b_ren[drop_k])
            @test maximum(abs.(b_fb[bulk_fl] .- b_raw[bulk_fl])) < 1e-10

            # Truncated top free-surface layer still recovers exact hydrostatic -∇p/ρ₀ = (0, +9.81)
            d_ap_raw = CUDA.zeros(SVector{2, T}, n)
            d_ap_ren = CUDA.zeros(SVector{2, T}, n)
            d_ap_fb  = CUDA.zeros(SVector{2, T}, n)
            launch_ppe_project!(d_ap_raw, d_prs, d_pos, d_pt, cl.CellStart, cl.grid_dev, kernel, consts.m₀, consts.ρ₀;
                pressure_gradient = :difference, boundary_pressure_bc = :adami,
                kernel_gradient_renormalization = false, fastmath = false)
            launch_ppe_project!(d_ap_ren, d_prs, d_pos, d_pt, cl.CellStart, cl.grid_dev, kernel, consts.m₀, consts.ρ₀;
                pressure_gradient = :difference, boundary_pressure_bc = :adami,
                kernel_gradient_renormalization = true, fastmath = false)
            launch_ppe_project!(d_ap_fb, d_prs, d_pos, d_pt, cl.CellStart, cl.grid_dev, kernel, consts.m₀, consts.ρ₀;
                pressure_gradient = :difference, boundary_pressure_bc = :adami,
                kernel_gradient_renormalization = true, renormalization_min_eigenvalue = 10.0, fastmath = false)
            ap_raw = Array(d_ap_raw); ap_ren = Array(d_ap_ren); ap_fb = Array(d_ap_fb)
            top_fl = [k for k in bulk_fl if h_pos[k][2] > 6.5 * dx]
            @test !isempty(top_fl)
            @test maximum(norm(ap_raw[k] - SVector(0.0, 9.81)) for k in top_fl) > 1.0 # severely truncated
            @test maximum(norm(ap_ren[k] - SVector(0.0, 9.81)) for k in bulk_fl) < 1e-11 # exact even at truncated top!
            @test ap_ren[drop_k] == zero(SVector{2, T})
            @test ap_fb == ap_raw

            # Validation rejects non-positive / non-finite renormalization_min_eigenvalue
            for bad_eig in (0.0, -0.1, NaN, Inf)
                @test_throws ArgumentError launch_ppe_rhs!(
                    ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev, kernel, consts.m₀, consts.ρ₀, dt;
                    kernel_gradient_renormalization = true, renormalization_min_eigenvalue = bad_eig)
                @test_throws ArgumentError launch_ppe_project!(
                    d_ap_ren, d_prs, d_pos, d_pt, cl.CellStart, cl.grid_dev, kernel, consts.m₀, consts.ρ₀;
                    kernel_gradient_renormalization = true, renormalization_min_eigenvalue = bad_eig)
                @test_throws ArgumentError solve_ppe!(
                    d_prs, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev, kernel, consts, dt;
                    kernel_gradient_renormalization = true, renormalization_min_eigenvalue = bad_eig)
            end
        end

        # 3. End-to-end RunSimulation integration: 2D hydrostatic free-surface tank &
        #    3D closed box with GPUSphericalRowClip + GPUCellSubdivision = 2 + Renorm
        let
            # 2D hydrostatic free-surface tank with :difference + :adami + Bonet-Lok renorm
            dx = 0.05; h = 1.5 * dx; nx = 10; ny = 8
            walls = SVector{2, Float64}[]; fluid = SVector{2, Float64}[]
            for j in -3:(ny + 2), i in -3:(nx + 2)
                p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
                if j < 0 || i < 0 || i >= nx
                    push!(walls, p)
                elseif j < ny
                    push!(fluid, p)
                end
            end
            geoms = [
                SPHGeometry{2, Float32}(fluid; Density = 1000.0f0, GroupMarker = 1, Type = Fluid),
                SPHGeometry{2, Float32}(walls; Density = 1000.0f0, GroupMarker = 2, Type = Fixed),
            ]
            dir = mktempdir()
            scheme = ISPHTimeStepping(
                rtol = 1e-4, maxiter = 150, free_surface = true,
                pressure_gradient = :difference, boundary_pressure_bc = :adami,
                kernel_gradient_renormalization = true, renormalization_min_eigenvalue = 0.25,
                shifting_strength = 0.2, fixed_dt = 0.005,
            )
            meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "isph_bl_hydro", SaveLocation = dir,
                SimulationTime = 0.025, OutputTimes = 0.025,
                OutputVariables = ["Pressure", "Velocity", "Type"],
                ExportSingleVTKHDF = true, VisualizeInParaview = false, OpenLogFile = false,
                GPUClipTimeStepToOutput = true, TimeSteppingMode = scheme,
            )
            consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 10.0)
            kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(h))
            sp = AllocateDataStructures(geoms, meta)
            logger = SimulationLogger(dir)
            res = try
                redirect_stdout(devnull) do
                    RunSimulation(
                        SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
                        SimLogger = logger, SimParticles = sp, SimKernel = kernel,
                        SimViscosity = Laminar(ν₀ = 0.01), SimDensityDiffusion = ZeroDensityDiffusion(),
                        SimTimeStepping = scheme,
                    )
                end
            finally
                isopen(logger.LoggerIo) && close(logger.LoggerIo)
            end
            @test res.final_state.complete
            fl = findall(==(Fluid), sp.Type)
            @test all(isfinite, sp.Pressure[fl])
            @test all(v -> all(isfinite, v), sp.Velocity[fl])
            p_bot = mean(sp.Pressure[k] for k in fl if sp.Position[k][2] < 2 * dx)
            p_top = mean(sp.Pressure[k] for k in fl if sp.Position[k][2] > (ny - 1.5) * dx)
            @test p_bot > 2000.0f0 && p_bot > p_top
            @test maximum(norm, sp.Velocity[fl]) < 0.25f0
        end

        let
            # 3D closed box with GPUCellSubdivision = 2 + GPUSphericalRowClip = true + Renorm
            dx = 0.1; h = 1.5 * dx; nx = 6
            walls = SVector{3, Float64}[]; fluid = SVector{3, Float64}[]
            for k in -2:(nx + 1), j in -2:(nx + 1), i in -2:(nx + 1)
                p = SVector((i + 0.5) * dx, (j + 0.5) * dx, (k + 0.5) * dx)
                if 0 <= i < nx && 0 <= j < nx && 0 <= k < nx
                    push!(fluid, p)
                else
                    push!(walls, p)
                end
            end
            geoms = [
                SPHGeometry{3, Float32}(fluid; Density = 1000.0f0, GroupMarker = 1, Type = Fluid),
                SPHGeometry{3, Float32}(walls; Density = 1000.0f0, GroupMarker = 2, Type = Fixed),
            ]
            dir = mktempdir()
            scheme = ISPHTimeStepping(
                rtol = 1e-4, maxiter = 100,
                pressure_gradient = :difference, boundary_pressure_bc = :adami,
                kernel_gradient_renormalization = true,
                preconditioner = :multigrid, fixed_dt = 0.005,
            )
            meta = SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "isph_bl_3d", SaveLocation = dir,
                SimulationTime = 0.015, OutputTimes = 0.015,
                OutputVariables = ["Pressure", "Velocity", "Type"],
                ExportSingleVTKHDF = true, VisualizeInParaview = false, OpenLogFile = false,
                GPUClipTimeStepToOutput = true, GPUCellSubdivision = 2,
                GPUSphericalRowClip = true, GPUPartitionedCellList = true,
                TimeSteppingMode = scheme,
            )
            consts = SimulationConstants{Float32}(3; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 10.0)
            kernel = SPHKernelInstance{3, Float32}(WendlandC2(); h = Float32(h))
            sp = AllocateDataStructures(geoms, meta)
            logger = SimulationLogger(dir)
            res = try
                redirect_stdout(devnull) do
                    RunSimulation(
                        SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
                        SimLogger = logger, SimParticles = sp, SimKernel = kernel,
                        SimViscosity = Laminar(ν₀ = 0.01), SimDensityDiffusion = ZeroDensityDiffusion(),
                        SimTimeStepping = scheme,
                    )
                end
            finally
                isopen(logger.LoggerIo) && close(logger.LoggerIo)
            end
            @test res.final_state.complete
            fl = findall(==(Fluid), sp.Type)
            @test all(isfinite, sp.Pressure[fl])
            @test all(v -> all(isfinite, v), sp.Velocity[fl])
            p_bot = mean(sp.Pressure[k] for k in fl if sp.Position[k][3] < 1.5 * dx)
            p_top = mean(sp.Pressure[k] for k in fl if sp.Position[k][3] > (nx - 1.5) * dx)
            @test p_bot > p_top + 1000.0f0
        end
    end

    @testset "Van Kan (1986) Pressure-Incremental 2nd-Order Projection" begin
        dx = 0.05; h = 1.5 * dx; nx, ny = 8, 8
        walls = SVector{2, Float64}[]; fluid = SVector{2, Float64}[]
        for j in -2:(ny + 1), i in -2:(nx + 1)
            p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
            if j < 0 || i < 0 || i >= nx
                push!(walls, p)
            elseif j < ny
                push!(fluid, p)
            end
        end
        geoms = [
            SPHGeometry{2, Float64}(fluid; Density = 1000.0, GroupMarker = 1, Type = Fluid),
            SPHGeometry{2, Float64}(walls; Density = 1000.0, GroupMarker = 2, Type = Fixed),
        ]
        consts = SimulationConstants{Float64}(2; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 10.0)
        kernel = SPHKernelInstance{2, Float64}(WendlandC2(); h = h)

        function run_vk(; incremental, renorm, partitioned = true, boundary_forces = false)
            dir = mktempdir()
            scheme = ISPHTimeStepping(
                rtol = 1e-6, maxiter = 300, free_surface = true,
                boundary_pressure_bc = :adami, shifting_strength = 0.0, fixed_dt = 0.002,
                pressure_incremental = incremental,
                kernel_gradient_renormalization = renorm,
            )
            meta = SimulationMetaData{2, Float64}(
                SimulationName = "isph_vankan", SaveLocation = dir,
                SimulationTime = 0.04, OutputTimes = 0.04,
                VisualizeInParaview = false, OpenLogFile = false,
                GPUClipTimeStepToOutput = true,
                GPUPartitionedCellList = partitioned,
                GPUBoundaryForces = boundary_forces,
                TimeSteppingMode = scheme,
            )
            sp = AllocateDataStructures(geoms, meta)
            logger = SimulationLogger(dir)
            res = try
                redirect_stdout(devnull) do
                    RunSimulation(
                        SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
                        SimLogger = logger, SimParticles = sp, SimKernel = kernel,
                        SimViscosity = Laminar(ν₀ = 0.01), SimDensityDiffusion = ZeroDensityDiffusion(),
                        SimTimeStepping = scheme,
                    )
                end
            finally
                isopen(logger.LoggerIo) && close(logger.LoggerIo)
                rm(dir; force = true, recursive = true)
            end
            return res
        end

        r_std = run_vk(; incremental = false, renorm = false)
        r_vk  = run_vk(; incremental = true,  renorm = false, boundary_forces = true)
        r_vkr = run_vk(; incremental = true,  renorm = true)
        r_vk_np = run_vk(; incremental = true, renorm = false, partitioned = false, boundary_forces = true)

        @test r_vk.final_state.complete
        @test r_vkr.final_state.complete
        @test r_vk_np.final_state.complete

        for r in (r_vk, r_vkr, r_vk_np)
            p = r.final_state.particles
            fl = findall(==(Fluid), p.Type)
            @test all(isfinite, p.Pressure[fl])
            @test all(v -> all(isfinite, v), p.Velocity[fl])
            p_bot = mean(p.Pressure[k] for k in fl if p.Position[k][2] < 2 * dx)
            p_top = mean(p.Pressure[k] for k in fl if p.Position[k][2] > (ny - 1.5) * dx)
            @test p_bot > 2000.0 && p_bot > p_top
        end

        # Van Kan reduces spurious hydrostatic velocity compared to 1st-order non-incremental projection
        @test maximum(norm, r_vk.final_state.particles.Velocity) < maximum(norm, r_std.final_state.particles.Velocity)
        @test maximum(norm, r_vkr.final_state.particles.Velocity) < maximum(norm, r_std.final_state.particles.Velocity)
        # Wall pressure forces from full p^{n+1} are finite and non-zero
        w_idx = findall(==(Fixed), r_vk.final_state.particles.Type)
        @test any(a -> norm(a) > 0.0, r_vk.final_state.particles.Acceleration[w_idx])
        @test all(a -> all(isfinite, a), r_vk.final_state.particles.Acceleration[w_idx])

        # Incremental solve skips fill!(ws.Ad, 0): poisoned NaN in ws.Ad must not leak into r_0 or solution
        let
            P = SPHExampleGPU.GPUPPE
            kernel_vk = SPHKernelInstance{2, Float64}(WendlandC2(); h = h)
            consts_vk = SimulationConstants{Float64}(2; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 10.0)
            pos_v = [SVector{2, Float64}(p[1], p[2]) for p in vcat(fluid, walls)]
            vel_v = [k <= length(fluid) ? SVector{2, Float64}(0.05 * sin(pos_v[k][1]), -0.05 * cos(pos_v[k][2])) : zero(SVector{2, Float64}) for k in eachindex(pos_v)]
            pt_v = [k <= length(fluid) ? Fluid : Fixed for k in eachindex(pos_v)]
            n_v = length(pos_v)
            cl_v = CellListWorkspace{2, Float64}(n_v; partitioned = true)
            d_p0 = CuArray(pos_v); d_v0 = CuArray(vel_v); d_t0 = CuArray(pt_v)
            d_p1 = similar(d_p0); d_v1 = similar(d_v0); d_t1 = similar(d_t0); d_cid = CUDA.zeros(Int32, n_v)
            update_cell_list!(cl_v, d_p0, kernel_vk.H⁻¹, (d_p0, d_v0, d_t0, cl_v.CellIDScratch),
                (d_p1, d_v1, d_t1, d_cid); particle_types = d_t0)
            nf_v = Int(only(Array(cl_v.n_fluid_dev)))
            for prec in (:jacobi, :chebyshev, :multigrid)
                ws_v = PPEWorkspace{Float64}(n_v)
                fill!(ws_v.Ad, NaN)
                dp_v = CUDA.zeros(Float64, n_v)
                it_v, res_v = solve_ppe!(
                    dp_v, ws_v, d_p1, d_v1, d_t1, cl_v.CellStart, cl_v.grid_dev,
                    kernel_vk, consts_vk, 0.002;
                    rtol = 1e-6, maxiter = 200, free_surface = true,
                    free_surface_detection = :geometric, incremental = true,
                    preconditioner = prec, WallCellStart = cl_v.WallCellStart,
                    WallRowMask = cl_v.WallRowMask, CellID = d_cid,
                    n_fluid_dev = cl_v.n_fluid_dev, n_fluid = nf_v, host_grid = cl_v.grid,
                )
                @test it_v > 0 && res_v <= 1e-6
                @test all(isfinite, Array(dp_v))
                @test all(isfinite, Array(ws_v.r))
            end
        end
    end

    @testset "Balanced incremental projection cancels Chorin energy loss" begin
        N = 32
        L = 1.0
        dx = L / N
        pts = [SVector((i + 0.5) * dx, (j + 0.5) * dx) for j in 0:(N - 1) for i in 0:(N - 1)]
        vels0 = [SVector{2, Float64}(sin(2π * p[1]) * cos(2π * p[2]), -cos(2π * p[1]) * sin(2π * p[2])) for p in pts]
        p0 = [250.0 * (cos(4π * p[1]) + cos(4π * p[2])) for p in pts]
        consts = SimulationConstants{Float64}(2; dx = dx, ρ₀ = 1000.0, g = 0.0, c₀ = 10.0)
        kernel = SPHKernelInstance{2, Float64}(WendlandC2(); h = 2.0 * sqrt(2.0) * dx)
        pbox = PeriodicBox{2}((0.0, 0.0), (L, L))

        function run_tgv(scheme)
            dir = mktempdir()
            sa = particle_struct_array(pts, consts.ρ₀; Velocity = copy(vels0))
            geoms = [SPHGeometry{2, Float64}(Particles = sa, GroupMarker = 1, Type = Fluid)]
            meta = SimulationMetaData{2, Float64}(
                SimulationName = "isph_balanced_tgv", SaveLocation = dir,
                SimulationTime = 0.3, OutputTimes = 0.3,
                VisualizeInParaview = false, OpenLogFile = false,
                Periodicity = pbox, TimeSteppingMode = scheme,
            )
            sp = AllocateDataStructures(geoms, meta)
            sp.Pressure .= p0
            logger = SimulationLogger(dir)
            res = try
                redirect_stdout(devnull) do
                    RunSimulation(
                        SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
                        SimLogger = logger, SimParticles = sp, SimKernel = kernel,
                        SimViscosity = ZeroViscosity(), SimDensityDiffusion = ZeroDensityDiffusion(),
                        SimTimeStepping = scheme,
                    )
                end
            finally
                isopen(logger.LoggerIo) && close(logger.LoggerIo)
                rm(dir; force = true, recursive = true)
            end
            return res
        end
        ke(res) = 0.5 * mean(v -> sum(abs2, v), res.final_state.particles.Velocity)

        ke0 = 0.5 * mean(v -> sum(abs2, v), vels0)
        common = (; pressure_gradient = :difference, rtol = 1e-6, maxiter = 300, fixed_dt = 0.005)
        r_chorin = run_tgv(ISPHTimeStepping(; common...))
        r_bal = run_tgv(ISPHTimeStepping(; common..., pressure_incremental = true,
            incremental_pressure_weight = 0.5, trapezoidal_predictor = true))
        @test r_chorin.final_state.complete && r_bal.final_state.complete
        @test all(v -> all(isfinite, v), r_bal.final_state.particles.Velocity)
        loss_chorin = (ke0 - ke(r_chorin)) / ke0
        loss_bal = abs(ke0 - ke(r_bal)) / ke0
        # Chorin projection dissipates about 4.6 % here; θ = ½ removes most of that (about 1.0 % left at N = 32).
        @test 0.03 < loss_chorin < 0.06
        @test loss_bal < 0.3 * loss_chorin

        @test_throws ArgumentError run_tgv(ISPHTimeStepping(; common..., incremental_pressure_weight = 0.5))
        @test_throws ArgumentError run_tgv(ISPHTimeStepping(; common..., pressure_incremental = true,
            incremental_pressure_weight = 1.5))
    end

    @testset "PPE fluid row masks refresh between solves and retain crowded rows" begin
        P = SPHExampleGPU.GPUPPE
        T = Float32
        dx = 0.025f0
        kernel = SPHKernelInstance{2, T}(WendlandC2(); h = 1.5f0 * dx)
        consts = SimulationConstants{T}(2; dx, g = 0.0, c₀ = 10.0)
        points = [SVector{2, T}(i, j) * dx for (i, j) in Tuple.(vec(collect(CartesianIndices((24, 12)))))]
        n = length(points)
        src = (CuArray(points), CuArray([sin.(p) for p in points]), CUDA.fill(Fluid, n))
        pos, vel, pt = map(similar, src)
        cid = CUDA.zeros(Int32, n)
        cl = CellListWorkspace{2, T}(n; partitioned = true, reach = 1, x_reach = 4)
        update_cell_list!(cl, src[1], kernel.H⁻¹, (src..., cl.CellIDScratch), (pos, vel, pt, cid); particle_types = src[3])
        ws = PPEWorkspace{T}(n)
        ws.l2_bytes = 0
        p = CUDA.zeros(T, n)
        function pressure(cache)
            fill!(p, zero(T))
            _, res = solve_ppe!(p, ws, pos, vel, pt, cl.CellStart, cl.grid_dev, kernel, consts, 1f-3;
                WallCellStart = cl.WallCellStart, WallRowMask = cl.WallRowMask, CellID = cid,
                n_fluid_dev = cl.n_fluid_dev, n_fluid = n, host_grid = cl.grid, cache_weights = cache,
                rtol = 1e-5, maxiter = 200, preconditioner = :multigrid, use_graph = true)
            @test res <= 1e-5
            @test ws.row_masks_active == (cache === nothing)
            return Array(p)
        end
        @test pressure(nothing) ≈ pressure(false) rtol = 2e-4
        before = Array(ws.row_masks)
        shifted = Array(pos)
        shifted[1] += SVector(0.01f0, 0f0)
        copyto!(pos, shifted)
        @test pressure(nothing) ≈ pressure(false) rtol = 2e-4
        @test before != Array(ws.row_masks)
        @test ws.graph_capture_failures == 0

        # Replay a nonzero guess after the bins were reused. Surface rows must
        # still be masked before the initial operator application.
        for surface in (false, true)
            guess = CuArray(T[sin(T(i)) for i in 1:n])
            reference = similar(p)
            for cache in (false, nothing, nothing)
                copyto!(p, guess)
                fill!(ws.Ad, T(NaN))
                _, res = solve_ppe!(p, ws, pos, vel, pt, cl.CellStart, cl.grid_dev, kernel, consts, 1f-3;
                    WallCellStart = cl.WallCellStart, CellID = cid, n_fluid_dev = cl.n_fluid_dev, n_fluid = n,
                    host_grid = cl.grid, cache_weights = cache, free_surface = surface, gauge = 0.01,
                    rtol = 1e-5, maxiter = 200, preconditioner = :multigrid, use_graph = true)
                @test res <= 1e-5
                if cache === false
                    copyto!(reference, p)
                else
                    @test Array(p) ≈ Array(reference) rtol = 2e-4
                end
            end
        end
        @test ws.graph_capture_failures == 0

        # Synthetic cell starts put all candidates in the target cell, including bit 31.
        for width in (32, 33)
            grid = P.CellGrid{2, 1, 1}((Int32(0), Int32(0)), (Int32(3), Int32(3)), Int32(9))
            starts = CuArray(Int32[i <= 5 ? 0 : width for i in 1:10])
            dense = CuArray([SVector(i * 0.001f0, 0f0) for i in 1:width])
            rows = CuMatrix{Tuple{Int32, UInt32}}(undef, width, 3)
            ids = CUDA.fill(Int32(5), width)
            @cuda threads=64 P.ppe_build_row_masks_kernel!(rows, dense, starts, ids, nothing, CuArray([grid]), kernel)
            @test Array(rows)[1, 2] == (width == 32 ? (Int32(1), 0xfffffffe) : (Int32(-1), UInt32(33)))
            x = CUDA.zeros(T, width)
            fill!(view(x, width:width), one(T))
            projected = similar(dense)
            types = CUDA.fill(Fluid, width)
            grid_dev = CuArray([grid])
            args = (; WallCellStart = CUDA.fill(Int32(width), length(starts)),
                CellID = ids, n_fluid_dev = CuArray(Int32[width]), n_fluid = width,
                pressure_gradient = :difference, has_active_walls = false)
            P.launch_ppe_project!(projected, x, dense, types, starts, grid_dev, kernel, 1f0, 1f0; args...)
            reference = Array(projected)
            @test !iszero(reference[1])
            P.launch_ppe_project!(projected, x, dense, types, starts, grid_dev, kernel, 1f0, 1f0; args..., _row_masks = rows)
            @test Array(projected) ≈ reference
        end
    end

    @testset "Pressure history batches match independent current-operator products" begin
        P = SPHExampleGPU.GPUPPE
        n = 33
        kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = 0.05f0)
        grid = CuArray([P.CellGrid{2, 1, 1}((Int32(0), Int32(0)), (Int32(3), Int32(3)), Int32(9))])
        pos = CuArray([SVector(0.1f0 + i * 0.002f0, 0.12f0) for i in 1:n])
        starts = CuArray(Int32[i <= 5 ? 0 : n for i in 1:10])
        ids = CUDA.fill(Int32(5), n)
        pt = CUDA.fill(Fluid, n)
        ws = PPEWorkspace{Float32}(n)
        fill!(ws.pcg_flags, Int32(0))
        fill!(ws.pcg_scalars, 0)
        fill!(ws.free_surface, UInt8(0))
        for k in (3, 4)
            xs = ntuple(j -> CuArray([sin(Float32(j * i)) for i in 1:n]), k)
            ys = map(similar, xs)
            @cuda threads=64 P.ppe_apply_batch_kernel!(ys, xs, ws.free_surface, pos, pt, starts, ids,
                nothing, grid, kernel, -1f-4, ws.pcg_scalars, ws.pcg_flags, Val(false))
            for (x, y) in zip(xs, ys)
                @cuda threads=64 P.ppe_apply_kernel!(ws.Ad, x, ws.free_surface, pos, pt, nothing, starts, ids, nothing,
                    grid, kernel, -1f-4, 0f0, false, nothing, nothing, ws.pcg_scalars, ws.pcg_flags, Val(true), Val(false))
                @test !iszero(Array(ws.Ad))
                @test Array(y) ≈ Array(ws.Ad)
            end
        end
    end

    @testset "3D PPE row masks preserve high bits and overflow neighbours" begin
        P = SPHExampleGPU.GPUPPE
        grid = P.CellGrid{3, 1, 1}(ntuple(_ -> Int32(0), 3), ntuple(_ -> Int32(3), 3), Int32(27))
        kernel = SPHKernelInstance{3, Float32}(WendlandC2(); h = 0.05f0)
        for n in (64, 65)
            starts = CuArray(Int32[i <= 14 ? 0 : n for i in 1:28])
            pos = CuArray([SVector(i * 0.001f0, 0f0, 0f0) for i in 1:n])
            ids = CUDA.fill(Int32(14), n)
            masks = CuMatrix{UInt64}(undef, n, 9)
            @cuda threads=128 P.ppe_build_row_masks_kernel!(masks, pos, starts, ids, nothing, CuArray([grid]), kernel)
            @test Array(masks)[1, 5] == (n == 64 ? typemax(UInt64) - 1 : typemax(UInt64))
            x = CUDA.zeros(Float32, n)
            fill!(view(x, n:n), 1f0)
            fs = CUDA.zeros(UInt8, n)
            pt = CUDA.fill(Fluid, n)
            function apply_rows(cells)
                y = similar(x)
                @cuda threads=128 P.ppe_apply_kernel!(y, x, fs, pos, pt, nothing, starts, cells, nothing,
                    CuArray([grid]), kernel, -1f-4, 0f0, false, nothing, nothing, nothing, nothing, Val(true), Val(false))
                return Array(y)
            end
            ref = apply_rows(ids)
            @test !iszero(ref[1])
            @test apply_rows((; ids, masks)) ≈ ref

            force = similar(pos)
            grid_dev = CuArray([grid])
            args = (; WallCellStart = CUDA.fill(Int32(n), length(starts)),
                CellID = ids, n_fluid_dev = CuArray(Int32[n]), n_fluid = n, has_active_walls = false)
            P.launch_ppe_project!(force, x, pos, pt, starts, grid_dev, kernel, 1f0, 1f0; args...)
            reference = Array(force)
            @test !iszero(reference[1])
            P.launch_ppe_project!(force, x, pos, pt, starts, grid_dev, kernel, 1f0, 1f0; args..., _row_masks = masks)
            @test Array(force) ≈ reference
        end
    end

    @testset "Fluid-only SELL-32 PPE neighbor cache (Float32 & Float16)" begin
        T = Float32
        for n in (65535, 65536)
            ws = PPEWorkspace{T}(n)
            GPUPPE._ensure_ppe_cache_entries!(ws, 32, false)
            fill!(ws.nbr_j, n)
            @test all(==(n), Array(ws.nbr_j))
            @test sizeof(ws.nbr_j) == 32 * (n == 65535 ? 2 : 4)
        end
        # Small dx = 0.002 m so raw w ~ 1/h^2 > 1e5 would overflow unscaled Float16
        dx = T(0.002)
        h = T(1.3) * dx
        rho0 = T(1000.0)
        for (D, n_side, n_wall, kmax) in ((2, 24, 2, 40), (3, 10, 2, 96))
            m0 = rho0 * dx^D
            consts = (; ρ₀ = rho0, m₀ = m0, g = T(9.81))
            kernel = SPHKernelInstance{D, T}(WendlandC2(); h = h)
            f_pos = SVector{D, T}[]
            w_pos = SVector{D, T}[]
            if D == 2
                for iy in -n_wall:(n_side + n_wall - 1), ix in -n_wall:(n_side + n_wall - 1)
                    p = SVector{2, T}(ix * dx, iy * dx)
                    (0 <= ix < n_side && 0 <= iy < n_side) ? push!(f_pos, p) : push!(w_pos, p)
                end
            else
                for iz in -n_wall:(n_side + n_wall - 1), iy in -n_wall:(n_side + n_wall - 1), ix in -n_wall:(n_side + n_wall - 1)
                    p = SVector{3, T}(ix * dx, iy * dx, iz * dx)
                    (0 <= ix < n_side && 0 <= iy < n_side && 0 <= iz < n_side) ? push!(f_pos, p) : push!(w_pos, p)
                end
            end
            nf = length(f_pos)
            nw = length(w_pos)
            n = nf + nw
            pos_h = vcat(f_pos, w_pos)
            vel_h = [i <= nf ? SVector{D, T}(ntuple(d -> T(0.1) * sin(T(50.0) * pos_h[i][d]), D)) : zero(SVector{D, T}) for i in 1:n]
            pt_h = vcat(fill(Fluid, nf), fill(Fixed, nw))

            d_pos0 = CuArray(pos_h); d_vel0 = CuArray(vel_h); d_pt0 = CuArray(pt_h)
            d_pos = similar(d_pos0); d_vel = similar(d_vel0); d_pt = similar(d_pt0)
            cl = CellListWorkspace{D, T}(n; partitioned = true)
            cid = CUDA.zeros(Int32, n)
            update_cell_list!(cl, d_pos0, kernel.H⁻¹, (d_pos0, d_vel0, d_pt0, cl.CellIDScratch), (d_pos, d_vel, d_pt, cid); particle_types = d_pt0)
            ws = PPEWorkspace{T}(n)
            dt = T(1e-4)

            p_ref = CUDA.zeros(T, n)
            it_ref, _ = solve_ppe!(p_ref, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev,
                kernel, consts, dt;
                WallCellStart = cl.WallCellStart, WallRowMask = cl.WallRowMask,
                n_fluid_dev = cl.n_fluid_dev, n_fluid = nf, host_grid = cl.grid,
                preconditioner = :multigrid, rtol = 1e-6, maxiter = 200, use_graph = true,
                cache_weights = false)

            if D == 3
                ws.l2_bytes = 0
                p_mask = CUDA.zeros(T, n)
                _, res_mask = solve_ppe!(p_mask, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev,
                    kernel, consts, dt; CellID = cid, WallCellStart = cl.WallCellStart, WallRowMask = cl.WallRowMask,
                    n_fluid_dev = cl.n_fluid_dev, n_fluid = nf, host_grid = cl.grid,
                    preconditioner = :multigrid, rtol = 1e-6, maxiter = 200, use_graph = true)
                @test size(ws.row_masks) == (nf, 9)
                @test res_mask <= 1e-6
                @test Array(p_mask) ≈ Array(p_ref) rtol = 1e-4
                @test_throws ArgumentError solve_ppe!(p_mask, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev,
                    kernel, consts, dt; WallCellStart = cl.WallCellStart, n_fluid_dev = cl.n_fluid_dev,
                    n_fluid = nf, host_grid = cl.grid, preconditioner = :multigrid_folded)
                if CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH) == 1
                    p_comp = CUDA.zeros(T, n)
                    _, res_comp = solve_ppe!(p_comp, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev,
                        kernel, consts, dt; CellID = cid, WallCellStart = cl.WallCellStart, WallRowMask = cl.WallRowMask,
                        n_fluid_dev = cl.n_fluid_dev, n_fluid = nf, host_grid = cl.grid, reassemble_coarse = false,
                        preconditioner = :multigrid_complement, rtol = 1e-6, maxiter = 200, use_graph = true)
                    @test res_comp <= 1e-6
                    @test Array(p_comp) ≈ Array(p_ref) rtol = 1e-4
                end
                force = similar(d_pos)
                args = (; WallCellStart = cl.WallCellStart, WallRowMask = cl.WallRowMask,
                    CellID = cid, n_fluid_dev = cl.n_fluid_dev, n_fluid = nf,
                    boundary_forces = true, kernel_gradient_renormalization = true)
                GPUPPE.launch_ppe_project!(force, p_mask, d_pos, d_pt, cl.CellStart, cl.grid_dev, kernel, m0, rho0; args...)
                reference = Array(force)
                @test any(v -> !iszero(v), @view(reference[nf+1:end]))
                GPUPPE.launch_ppe_project!(force, p_mask, d_pos, d_pt, cl.CellStart, cl.grid_dev, kernel, m0, rho0;
                    args..., _row_masks = ws.row_masks)
                @test Array(force) ≈ reference
            end

            p_f32 = CUDA.zeros(T, n)
            CUDA.allowscalar(false)
            it_f32, _ = solve_ppe!(p_f32, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev,
                kernel, consts, dt;
                WallCellStart = cl.WallCellStart, WallRowMask = cl.WallRowMask,
                n_fluid_dev = cl.n_fluid_dev, n_fluid = nf, host_grid = cl.grid,
                preconditioner = :multigrid, rtol = 1e-6, maxiter = 200, use_graph = true,
                cache_weights = true, cache_weights_fp16 = false)

            # Fluid-only allocation, upper-bound capacity, and SELL-32 compaction vs uniform ELLPACK
            @test length(ws.nbr_count) == nf
            @test length(ws.nbr_slice_ptr) == cld(nf, 32) + 1
            actual_entries = Int(only(Array(@view(ws.nbr_slice_ptr[end:end]))))
            @test actual_entries > 0
            @test actual_entries < n * kmax ÷ 2
            @test ws.nbr_total_entries == cld(nf, 32) * 32 * kmax
            @test sizeof(ws.nbr_j) == 2 * ws.nbr_total_entries
            @test length(ws.nbr_w) >= ws.nbr_total_entries

            h_ref = Array(p_ref)[1:nf]
            h_f32 = Array(p_f32)[1:nf]
            @test all(isfinite, h_f32)
            @test norm(h_f32 .- h_ref) / max(norm(h_ref), eps(T)) < 5e-3

            # Dirty pooled memory must never leak NaN/Inf into SELL-32 Float16 padding slots
            dirty = CUDA.fill(UInt16(0x7e00), ws.nbr_total_entries)
            CUDA.unsafe_free!(dirty)
            p_f16 = CUDA.zeros(T, n)
            CUDA.allowscalar(false)
            solve_ppe!(p_f16, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev,
                kernel, consts, dt;
                WallCellStart = cl.WallCellStart, WallRowMask = cl.WallRowMask,
                n_fluid_dev = cl.n_fluid_dev, n_fluid = nf, host_grid = cl.grid,
                preconditioner = :multigrid, rtol = 1e-6, maxiter = 200, use_graph = true,
                cache_weights = true, cache_weights_fp16 = true)
            h_f16 = Array(p_f16)[1:nf]
            @test length(ws.nbr_w16) >= ws.nbr_total_entries
            @test all(isfinite, Array(@view(ws.nbr_w16[1:actual_entries])))
            @test all(isfinite, h_f16)
            @test norm(h_f16 .- h_ref) / max(norm(h_ref), eps(T)) < 5e-2

            if D == 3
                # Default auto-selection: 3D Float32 with rtol >= 1e-4 activates SELL-32 FP16
                scheme_default = ISPHTimeStepping()
                @test scheme_default.cache_weights === nothing
                @test scheme_default.cache_weights_fp16 === nothing

                ws_auto = PPEWorkspace{T}(n)
                p_auto = CUDA.zeros(T, n)
                solve_ppe!(p_auto, ws_auto, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev,
                    kernel, consts, dt;
                    CellID = cid, WallCellStart = cl.WallCellStart, WallRowMask = cl.WallRowMask,
                    n_fluid_dev = cl.n_fluid_dev, n_fluid = nf, host_grid = cl.grid,
                    preconditioner = :multigrid, rtol = 1e-4, maxiter = 200, use_graph = true)
                @test length(ws_auto.nbr_w16) >= ws_auto.nbr_total_entries > 0
                @test !ws_auto.row_masks_active
                @test norm(Array(p_auto)[1:nf] .- h_ref) / max(norm(h_ref), eps(T)) < 5e-2

                # Strict tolerance (< 1e-4) skips automatic FP16 weights to preserve precision
                ws_strict = PPEWorkspace{T}(n)
                p_strict = CUDA.zeros(T, n)
                solve_ppe!(p_strict, ws_strict, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev,
                    kernel, consts, dt;
                    CellID = cid, WallCellStart = cl.WallCellStart, WallRowMask = cl.WallRowMask,
                    n_fluid_dev = cl.n_fluid_dev, n_fluid = nf, host_grid = cl.grid,
                    preconditioner = :multigrid, rtol = 1e-5, maxiter = 200, use_graph = true)
                @test isempty(ws_strict.nbr_w16)

                # Explicit opt-out: cache_weights_fp16 = false disables FP16 even at rtol >= 1e-4
                ws_nofp16 = PPEWorkspace{T}(n)
                p_nofp16 = CUDA.zeros(T, n)
                solve_ppe!(p_nofp16, ws_nofp16, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev,
                    kernel, consts, dt;
                    CellID = cid, WallCellStart = cl.WallCellStart, WallRowMask = cl.WallRowMask,
                    n_fluid_dev = cl.n_fluid_dev, n_fluid = nf, host_grid = cl.grid,
                    preconditioner = :multigrid, rtol = 1e-4, maxiter = 200, use_graph = true,
                    cache_weights_fp16 = false)
                @test isempty(ws_nofp16.nbr_w16)
            end
        end
    end

    @testset "Resident PCG staging candidates before occupancy checks" begin
        candidates = SPHExampleGPU.GPUPPE._persistent_stage_candidates
        @test candidates(2, 512, 1536) == [3, 2, 1]
        @test candidates(2, 512, 1535) == [2, 1]
        @test candidates(2, 512, 1023) == [1]
        @test isempty(candidates(2, 512, 511))
        @test candidates(3, 512, 1536) == [3]
        @test isempty(candidates(3, 512, 1535))
    end

    @testset "Complementary correction keeps Jacobi on unsupported cells" begin
        D = Diagonal(Float32[2, 3, 4, 5, 6])
        P = Float32[1 0 0 0; 1 0 0 0; 0 1 0 0; 0 1 0 0; 0 0 1 0]
        B = Float32[0.08 0.02 0 0.01; 0.02 0.09 0 0; 0 0 0 0; 0.01 0 0 0.1]
        S = diag(P' * D * P)
        inv_coarse = Float32[1, 1, 0, 1]
        Z = mapreduce(hcat, eachcol(Matrix{Float32}(I, 5, 5))) do r
            rc = P' * r
            uc = GPUPPE._complement_coarse_value.(B * rc, rc, S, inv_coarse)
            D \ r + P * uc
        end
        @test Z ≈ inv(D) + P * (B - Diagonal(Float32[inv(S[1]), inv(S[2]), 0, 0])) * P'
        @test isposdef(Symmetric(Z))
    end

    @testset "Multigrid coarse operator reuse between rebuilds" begin
        T = Float32
        dx = T(0.05)
        consts = SimulationConstants{T}(2; dx = dx, ρ₀ = T(1000), c₀ = T(10), g = T(0))
        kernel = SPHKernelInstance{2, T}(WendlandC2(); h = T(2.0 * sqrt(2) * dx))
        f_pos = [SVector{2, T}(i * dx, j * dx) for i in 1:10 for j in 1:10]
        w_pos = vcat(
            [SVector{2, T}(i * dx, j * dx) for i in -3:14 for j in -3:0],
            [SVector{2, T}(i * dx, j * dx) for i in -3:14 for j in 11:14],
            [SVector{2, T}(i * dx, j * dx) for i in -3:0 for j in 1:10],
            [SVector{2, T}(i * dx, j * dx) for i in 11:14 for j in 1:10],
        )
        nf = length(f_pos)
        n = nf + length(w_pos)
        pos_h = vcat(f_pos, w_pos)
        vel_h = [i <= nf ? SVector{2, T}(T(0.1) * sin(T(10) * pos_h[i][1]), T(0.1) * cos(T(10) * pos_h[i][2])) : zero(SVector{2, T}) for i in 1:n]
        pt_h = vcat(fill(Fluid, nf), fill(Fixed, length(w_pos)))

        d_pos0 = CuArray(pos_h); d_vel0 = CuArray(vel_h); d_pt0 = CuArray(pt_h)
        d_pos = similar(d_pos0); d_vel = similar(d_vel0); d_pt = similar(d_pt0)
        cl = CellListWorkspace{2, T}(n; partitioned = true)
        update_cell_list!(cl, d_pos0, kernel.H⁻¹, (d_pos0, d_vel0, d_pt0), (d_pos, d_vel, d_pt); particle_types = d_pt0)
        ws = PPEWorkspace{T}(n)
        dt = T(1e-3)

        # First call must assemble even when reassemble_coarse = false
        p_first = CUDA.zeros(T, n)
        solve_ppe!(p_first, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev, kernel, consts, dt;
            WallCellStart = cl.WallCellStart, WallRowMask = cl.WallRowMask,
            n_fluid_dev = cl.n_fluid_dev, n_fluid = nf, host_grid = cl.grid,
            preconditioner = :multigrid, rtol = 1e-5, maxiter = 200, reassemble_coarse = false)
        @test ws.coarse_assemblies == 1
        @test ws.coarse_reuses == 0

        # Dirty r_c simulates an early exit / leftover residual before reuse
        CUDA.fill!(ws.mg.r_c, T(12345.0))
        p_reuse = CUDA.zeros(T, n)
        solve_ppe!(p_reuse, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev, kernel, consts, dt;
            WallCellStart = cl.WallCellStart, WallRowMask = cl.WallRowMask,
            n_fluid_dev = cl.n_fluid_dev, n_fluid = nf, host_grid = cl.grid,
            preconditioner = :multigrid, rtol = 1e-5, maxiter = 200, reassemble_coarse = false)
        @test ws.coarse_assemblies == 1
        @test ws.coarse_reuses == 1
        @test norm(Array(p_reuse)[1:nf] .- Array(p_first)[1:nf]) / max(norm(Array(p_first)[1:nf]), eps(T)) < 1e-4

        # Changing gauge invalidates the cached coarse operator automatically
        p_gauge = CUDA.zeros(T, n)
        solve_ppe!(p_gauge, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev, kernel, consts, dt;
            WallCellStart = cl.WallCellStart, WallRowMask = cl.WallRowMask,
            n_fluid_dev = cl.n_fluid_dev, n_fluid = nf, host_grid = cl.grid,
            preconditioner = :multigrid, gauge = 1e-5, rtol = 1e-5, maxiter = 200, reassemble_coarse = false)
        @test ws.coarse_assemblies == 2
        @test ws.coarse_reuses == 1

        # Explicit reassemble_coarse = true refreshes A_c
        p_refresh = CUDA.zeros(T, n)
        solve_ppe!(p_refresh, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev, kernel, consts, dt;
            WallCellStart = cl.WallCellStart, WallRowMask = cl.WallRowMask,
            n_fluid_dev = cl.n_fluid_dev, n_fluid = nf, host_grid = cl.grid,
            preconditioner = :multigrid, gauge = 1e-5, rtol = 1e-5, maxiter = 200, reassemble_coarse = true)
        @test ws.coarse_assemblies == 3
        @test ws.coarse_reuses == 1
        @test norm(Array(p_refresh)[1:nf] .- Array(p_gauge)[1:nf]) / max(norm(Array(p_gauge)[1:nf]), eps(T)) < 1e-4

        # An additive early exit leaves the restricted residual in the coarse buffer.
        p_add = similar(p_refresh)
        for _ in 1:2
            fill!(p_add, zero(T))
            _, res = solve_ppe!(p_add, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev, kernel, consts, dt;
                WallCellStart = cl.WallCellStart, WallRowMask = cl.WallRowMask,
                n_fluid_dev = cl.n_fluid_dev, n_fluid = nf, host_grid = cl.grid,
                preconditioner = :multigrid_additive, gauge = 1e-5, rtol = 1e-5, maxiter = 200,
                reassemble_coarse = false, use_graph = true)
            @test res <= 1e-5
            @test Array(p_add)[1:nf] ≈ Array(p_refresh)[1:nf] rtol = 1e-4
        end
        @test ws.coarse_assemblies == 3 && ws.coarse_reuses == 3
        @test ws.graph_capture_failures == 0

        if CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH) == 1
            opts = (; WallCellStart = cl.WallCellStart, n_fluid_dev = cl.n_fluid_dev,
                n_fluid = nf, host_grid = cl.grid, preconditioner = :multigrid_persistent,
                gauge = 1e-5, rtol = 1e-5, check_every = 1)
            ws = PPEWorkspace{T}(n; lazy_pcg = true)
            ws.l2_bytes = 0  # also exercise on-chip staging on large-L2 GPUs
            for preconditioner in (:multigrid_persistent, :multigrid_threelevel, :multigrid_complement, :multigrid_folded, :multigrid_smoothed), use_graph in (false, true, true)
                fill!(p_add, zero(T))
                before = ws.readbacks
                it, res = solve_ppe!(p_add, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev,
                    kernel, consts, dt; opts..., preconditioner, use_graph, maxiter = 200)
                @test it > 1 && res <= opts.rtol
                @test ws.readbacks == before + 1
                @test Array(p_add)[1:nf] ≈ Array(p_refresh)[1:nf] rtol = 1e-4
                SPHExampleGPU.GPUPPE.launch_ppe_apply!(ws.Ad, p_add, ws, d_pos, d_pt, cl.CellStart,
                    cl.grid_dev, kernel, consts.m₀, consts.ρ₀; gauge = T(opts.gauge),
                    n_fluid_dev = cl.n_fluid_dev, n_fluid = nf)
                rhs = Array(ws.b)[1:nf]
                @test norm(rhs - Array(ws.Ad)[1:nf]) / norm(rhs) <= 2 * opts.rtol
                @test isempty(ws.d_alt) && isempty(ws.z) == (preconditioner !== :multigrid_smoothed)
            end
            # Change modes on the same workspace, then replay the resident graph.
            for preconditioner in (:multigrid_additive, :multigrid_persistent)
                fill!(p_add, zero(T))
                _, res = solve_ppe!(p_add, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev,
                    kernel, consts, dt; opts..., preconditioner, use_graph = true, maxiter = 200)
                @test res <= opts.rtol && length(ws.d_alt) == n
                @test Array(p_add)[1:nf] ≈ Array(p_refresh)[1:nf] rtol = 1e-4
            end
            fill!(p_add, zero(T))
            it, res = solve_ppe!(p_add, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev,
                kernel, consts, dt; opts..., use_graph = true, maxiter = 1)
            @test it == 1 && res > opts.rtol
            @test norm(Array(ws.r)[1:nf]) / norm(Array(ws.b)[1:nf]) ≈ res rtol = 1e-5
            global_ws = PPEWorkspace{T}(n; lazy_pcg = true)
            global_ws.l2_bytes = typemax(Int)
            p_global = CUDA.zeros(T, n)
            solve_ppe!(p_global, global_ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev,
                kernel, consts, dt; opts..., use_graph = false, maxiter = 1)
            @test Array(p_global)[1:nf] ≈ Array(p_add)[1:nf] rtol = 1e-4
            @test Array(global_ws.r)[1:nf] ≈ Array(ws.r)[1:nf] rtol = 1e-4
            @test ws.graph_capture_failures == 0
            @test_throws ArgumentError solve_ppe!(p_add, ws, d_pos, d_vel, d_pt, cl.CellStart,
                cl.grid_dev, kernel, consts, dt; opts..., cache_weights = true)

            # Compare the first direction at zero initial pressure. Moving a particle
            # changes the fine diagonal, but must not force a new Galerkin matrix.
            @test global_ws.mg.complement_diag === nothing
            original = Array(d_pos)
            moved = copy(original)
            moved[1] += SVector(dx / 10, zero(T))
            function first_direction(preconditioner; reassemble_coarse = false, mg_coarse_iters = 0)
                fill!(p_global, zero(T))
                solve_ppe!(p_global, global_ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev,
                    kernel, consts, dt; opts..., preconditioner, maxiter = 1, use_graph = true, reassemble_coarse, mg_coarse_iters)
                return Array(global_ws.d)[1:nf]
            end
            last_sums = nothing
            for positions in (original, moved)
                copyto!(d_pos, positions)
                initial_d = first_direction(:multigrid_persistent)
                complement_d = first_direction(:multigrid_complement)
                mg = global_ws.mg
                ids = Array(mg.coarse_id)[1:nf]
                diagonal = inv.(Float64.(Array(global_ws.inv_diag)[1:nf]))
                b = Array(global_ws.b)
                sums, rc = zeros(Float64, mg.meta.ncoarse), zeros(Float64, mg.meta.ncoarse)
                for i in 1:nf
                    sums[ids[i]] += diagonal[i]
                    rc[ids[i]] += b[i]
                end
                @test sums ≈ Array(mg.complement_diag)[1:length(sums)] rtol = 2e-6
                @test complement_d ≈ initial_d - rc[ids] ./ sums[ids] rtol = 2e-5
                if last_sums !== nothing
                    @test !isapprox(sums, last_sums; rtol = 1e-6)
                end
                last_sums = sums
            end
            copyto!(d_pos, original)
            @test global_ws.coarse_assemblies == 1 && global_ws.coarse_reuses == 4

            @test_throws ArgumentError first_direction(:multigrid_folded; mg_coarse_iters = 9)
            @test global_ws.mg.folded_stencil === nothing
            reference = first_direction(:multigrid_persistent)
            for _ in 1:3
                @test first_direction(:multigrid_folded) ≈ reference rtol = 2e-5
            end
            @test global_ws.coarse_assemblies == 2 && global_ws.coarse_reuses == 7
            # An intervening ordinary assembly makes the old two-hop stencil invalid.
            fill!(global_ws.mg.folded_stencil, NaN32)
            reference = first_direction(:multigrid_persistent; reassemble_coarse = true)
            @test first_direction(:multigrid_folded) ≈ reference rtol = 2e-5
            @test global_ws.coarse_assemblies == 4
            @test global_ws.graph_capture_failures == 0

            # A distant wall forces more coarse rows than resident threads.
            pos_h[end] = SVector{2, T}(20, 20)
            copyto!(d_pos0, pos_h)
            update_cell_list!(cl, d_pos0, kernel.H⁻¹, (d_pos0, d_vel0, d_pt0), (d_pos, d_vel, d_pt); particle_types = d_pt0)
            for (p, preconditioner) in ((p_refresh, :multigrid_additive), (p_add, :multigrid_persistent),
                                        (p_add, :multigrid_complement), (p_add, :multigrid_folded))
                fill!(p, zero(T))
                _, res = solve_ppe!(p, ws, d_pos, d_vel, d_pt, cl.CellStart, cl.grid_dev, kernel, consts, dt;
                    opts..., preconditioner, WallCellStart = cl.WallCellStart, host_grid = cl.grid,
                    mg_coarse_iters = preconditioner === :multigrid_folded ? 10 : 9, maxiter = 200, use_graph = true)
                @test res <= opts.rtol
                if p === p_add
                    @test Array(p_add)[1:nf] ≈ Array(p_refresh)[1:nf] rtol = 1e-4
                end
            end
            @test ws.mg.meta.ncoarse > cld(n, 128) * 128
        end
    end

    @testset "Residual history and recycled directions use the current PPE" begin
        T = Float32
        P = SPHExampleGPU.GPUPPE
        dx = 0.025f0
        kernel = SPHKernelInstance{2, T}(WendlandC2(); h = 1.5f0 * dx)
        consts = SimulationConstants{T}(2; dx, g = 0.0, c₀ = 10.0)
        points = [SVector{2, T}(i, j) * dx for i in 1:24 for j in 1:12]
        n = length(points)
        src = (CuArray(points), CuArray([sin.(p) for p in points]), CUDA.fill(Fluid, n))
        pos, vel, pt = map(similar, src)
        cl = CellListWorkspace{2, T}(n; partitioned = true)
        update_cell_list!(cl, src[1], kernel.H⁻¹, src, (pos, vel, pt); particle_types = src[3])
        for (recycle, col) in ((false, 3), (true, 4))
            ws = PPEWorkspace{T}(n)
            ws.subspace = P.PressureSubspace{T}(n, recycle)
            p = CUDA.zeros(T, n)
            function solve()
                fill!(p, zero(T))
                solve_ppe!(p, ws, pos, vel, pt, cl.CellStart, cl.grid_dev, kernel, consts, 1f-3;
                    WallCellStart = cl.WallCellStart, n_fluid_dev = cl.n_fluid_dev, n_fluid = n,
                    host_grid = cl.grid, rtol = 1e-3, use_graph = true, preconditioner = :multigrid_additive)
            end
            it, res = solve()
            ref = Array(p)
            @test it > 1 && res <= 1e-3
            copyto!(ws.subspace.basis[col], 2f0 .* ref)
            it2, res2 = solve()
            @test it2 < it && res2 <= 1e-3
            @test Array(p) ≈ ref rtol = 0.002
            @test ws.graph_capture_failures == 0
        end
    end

    @testset "Implicit viscous ISPH predictor (θ-method)" begin
        # 1. Timestep consistency across compute_isph_dt, compute_isph_dt_device!, and compute_isph_dt_with_diagnostics
        let
            dx = 0.05
            consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 0.0, c₀ = 10.0)
            kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(1.5 * dx))
            n = 32
            vel = CUDA.zeros(SVector{2, Float32}, n)
            acc = CUDA.zeros(SVector{2, Float32}, n)
            pt  = CuArray(fill(Fluid, n))
            ids = CuArray(Int32.(1:n))
            ws  = PPEWorkspace{Float32}(n)
            diag = SPHExampleGPU.GPUPPE.ISPHTimestepDiagnostics{Float32, Int32}(n)
            dt_dev = CUDA.zeros(Float64, 1)

            visc_lam = Laminar(ν₀ = 1.0)
            dt_conv = 0.1 * dx / 1.0
            dt_visc_exp = 0.125 * Float64(kernel.h)^2 / 1.0
            @assert dt_visc_exp < dt_conv

            s_exp = ISPHTimeStepping(implicit_viscous = false)
            s_cn  = ISPHTimeStepping(implicit_viscous = true, implicit_viscous_theta = 0.5, implicit_viscous_iters = 4)
            s_sub = ISPHTimeStepping(implicit_viscous = true, implicit_viscous_theta = 0.25, implicit_viscous_iters = 4)
            s_z   = ISPHTimeStepping(implicit_viscous = true, implicit_viscous_theta = 0.5, implicit_viscous_iters = 0)

            for (scheme, visc, expect_dt, expect_visc_inf) in (
                (s_exp, visc_lam, dt_visc_exp, false),
                (s_cn,  visc_lam, dt_conv, true),
                (s_sub, visc_lam, min(dt_conv, 2.0 * dt_visc_exp), false),
                (s_z,   visc_lam, dt_visc_exp, false),
                (s_cn,  LaminarSPS(ν₀ = 1.0), dt_visc_exp, false),
                (s_cn,  ArtificialViscosity(α = 0.1), min(dt_conv, 0.125 * Float64(kernel.h)^2 / (0.125 * 0.1 * Float64(kernel.h) * 10.0)), false),
            )
                dt_h = SPHExampleGPU.GPUPPE.compute_isph_dt(ws, vel, acc, pt, kernel, consts, visc, scheme)
                SPHExampleGPU.GPUPPE.compute_isph_dt_device!(ws, dt_dev, vel, acc, pt, kernel, consts, visc, scheme)
                dt_d = only(Array(dt_dev))
                dt_diag, info = SPHExampleGPU.GPUPPE.compute_isph_dt_with_diagnostics(ws, diag, vel, acc, pt, ids, kernel, consts, visc, scheme)
                @test isapprox(dt_h, expect_dt; rtol = 1e-6)
                @test isapprox(dt_d, expect_dt; rtol = 1e-6)
                @test isapprox(dt_diag, expect_dt; rtol = 1e-6)
                @test isinf(info.dt_visc) == expect_visc_inf
            end
        end

        # 2. Periodic sinusoidal shear decay verifies exact (1 - θ) explicit / θ implicit split (no (1 + θ) double viscosity)
        let
            dx = 0.05
            nx, ny = 16, 16
            L = nx * dx
            pts = [SVector((i + 0.5) * dx, (j + 0.5) * dx) for j in 0:(ny - 1) for i in 0:(nx - 1)]
            vels0 = [SVector{2, Float64}(sin(2π * p[2] / L), 0.0) for p in pts]
            consts = SimulationConstants{Float64}(2; dx = dx, ρ₀ = 1000.0, g = 0.0, c₀ = 10.0)
            kernel = SPHKernelInstance{2, Float64}(WendlandC2(); h = 1.5 * dx)
            pbox = PeriodicBox{2}((0.0, 0.0), (L, L))
            nu = 0.05

            function run_decay(; implicit, theta = 0.5, iters = 6, dt = 0.002, use_graph = false)
                dir = mktempdir()
                sa = particle_struct_array(pts, consts.ρ₀; Velocity = copy(vels0))
                geoms = [SPHGeometry{2, Float64}(Particles = sa, GroupMarker = 1, Type = Fluid)]
                scheme = ISPHTimeStepping(
                    rtol = 1e-6, maxiter = 100, shifting_strength = 0.0, fixed_dt = dt,
                    implicit_viscous = implicit, implicit_viscous_theta = theta,
                    implicit_viscous_iters = iters,
                )
                meta = SimulationMetaData{2, Float64}(
                    SimulationName = "isph_imp_decay", SaveLocation = dir,
                    SimulationTime = 0.02, OutputTimes = 0.02,
                    VisualizeInParaview = false, OpenLogFile = false,
                    Periodicity = pbox, GPURebuildSkin = 0.04, GPUUseGraph = use_graph,
                    TimeSteppingMode = scheme,
                )
                sp = AllocateDataStructures(geoms, meta)
                logger = SimulationLogger(dir)
                res = try
                    redirect_stdout(devnull) do
                        RunSimulation(
                            SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
                            SimLogger = logger, SimParticles = sp, SimKernel = kernel,
                            SimViscosity = Laminar(ν₀ = nu), SimDensityDiffusion = ZeroDensityDiffusion(),
                            SimTimeStepping = scheme,
                        )
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                    rm(dir; force = true, recursive = true)
                end
                return maximum(v -> abs(v[1]), res.final_state.particles.Velocity)
            end

            u_exp = run_decay(; implicit = false)
            u_cn  = run_decay(; implicit = true, theta = 0.5, iters = 6, use_graph = true)
            u_be  = run_decay(; implicit = true, theta = 1.0, iters = 6)
            u_2x  = let
                # Reference with 1.5x viscosity (what the old buggy 1.0 + 0.5 split produced)
                dir = mktempdir()
                sa = particle_struct_array(pts, consts.ρ₀; Velocity = copy(vels0))
                geoms = [SPHGeometry{2, Float64}(Particles = sa, GroupMarker = 1, Type = Fluid)]
                scheme = ISPHTimeStepping(rtol = 1e-6, maxiter = 100, shifting_strength = 0.0, fixed_dt = 0.002)
                meta = SimulationMetaData{2, Float64}(
                    SimulationName = "isph_imp_ref15", SaveLocation = dir,
                    SimulationTime = 0.02, OutputTimes = 0.02,
                    VisualizeInParaview = false, OpenLogFile = false,
                    Periodicity = pbox, TimeSteppingMode = scheme,
                )
                sp = AllocateDataStructures(geoms, meta)
                logger = SimulationLogger(dir)
                res = try
                    redirect_stdout(devnull) do
                        RunSimulation(
                            SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
                            SimLogger = logger, SimParticles = sp, SimKernel = kernel,
                            SimViscosity = Laminar(ν₀ = 1.5 * nu), SimDensityDiffusion = ZeroDensityDiffusion(),
                            SimTimeStepping = scheme,
                        )
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                    rm(dir; force = true, recursive = true)
                end
                maximum(v -> abs(v[1]), res.final_state.particles.Velocity)
            end
            @test isapprox(u_cn, u_exp; rtol = 0.02)
            @test isapprox(u_be, u_exp; rtol = 0.05)
            @test abs(u_cn - u_exp) < 0.25 * abs(u_2x - u_exp)
        end

        # 3. Moving body + wall velocity preservation (odd/even iters, partitioned/unpartitioned) + high-viscosity stability
        let
            dx = 0.1
            consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 0.0, c₀ = 10.0)
            kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(2.0 * sqrt(2) * dx))
            nx, ny = 30, 16
            layers = ceil(Int, Float64(kernel.H) / dx) + 1
            walls = SVector{2, Float64}[]; fluid = SVector{2, Float64}[]; body = SVector{2, Float64}[]
            for j in -layers:(ny + layers - 1), i in -layers:(nx + layers - 1)
                p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
                if !(0 <= i < nx && 0 <= j < ny)
                    push!(walls, p)
                elseif 6 <= i < 10 && 6 <= j < 10
                    push!(body, p)
                else
                    push!(fluid, p)
                end
            end
            geoms = [
                SPHGeometry{2, Float32}(walls; Density = consts.ρ₀, GroupMarker = 1, Type = Fixed),
                SPHGeometry{2, Float32}(fluid; Density = consts.ρ₀, GroupMarker = 2, Type = Fluid),
                SPHGeometry{2, Float32}(body;  Density = consts.ρ₀, GroupMarker = 3, Type = Moving),
            ]
            motion = PrescribedMotion(3;
                translation = SampledTrajectory([0.0, 1.0], [SVector(0.0, 0.0), SVector(1.0, 0.0)];
                    velocities = [SVector(1.0, 0.0), SVector(1.0, 0.0)]),
            )

            function run_mv(; nu, implicit, theta = 0.5, iters = 4, partitioned = true, duration = 0.08)
                dir = mktempdir()
                scheme = ISPHTimeStepping(
                    rtol = 1e-3, maxiter = 150, shifting_strength = 0.5, max_shift_fraction = 0.05,
                    preconditioner = :multigrid,
                    implicit_viscous = implicit, implicit_viscous_theta = theta,
                    implicit_viscous_iters = iters,
                )
                meta = SimulationMetaData{2, Float32}(
                    SimulationName = "isph_imp_mv", SaveLocation = dir,
                    SimulationTime = duration, OutputTimes = duration,
                    VisualizeInParaview = false, OpenLogFile = false,
                    GPURebuildSkin = 0.04, GPUPartitionedCellList = partitioned,
                    GPUBoundaryForces = true, TimeSteppingMode = scheme,
                )
                sp = AllocateDataStructures(geoms, meta)
                logger = SimulationLogger(dir)
                res = try
                    redirect_stdout(devnull) do
                        RunSimulation(
                            SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
                            SimLogger = logger, SimParticles = sp, SimKernel = kernel,
                            SimViscosity = Laminar(ν₀ = nu), SimDensityDiffusion = ZeroDensityDiffusion(),
                            SimTimeStepping = scheme, SimMotion = motion,
                        )
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                    rm(dir; force = true, recursive = true)
                end
                return res
            end

            r_exp  = run_mv(; nu = 0.02, implicit = false)
            r_cn4  = run_mv(; nu = 0.02, implicit = true, theta = 0.5, iters = 4, partitioned = true)
            r_cn3  = run_mv(; nu = 0.02, implicit = true, theta = 0.5, iters = 3, partitioned = true)
            r_np3  = run_mv(; nu = 0.02, implicit = true, theta = 0.5, iters = 3, partitioned = false)
            for r in (r_cn4, r_cn3, r_np3)
                p = r.final_state.particles
                fl = findall(==(Fluid), p.Type)
                mv = findall(==(Moving), p.Type)
                fx = findall(==(Fixed), p.Type)
                @test r.final_state.complete
                @test all(v -> all(isfinite, v), p.Velocity)
                @test all(a -> all(isfinite, a), p.Acceleration)
                @test maximum(v -> norm(v - SVector{2, Float32}(1.0f0, 0.0f0)), p.Velocity[mv]) < 1f-5
                @test maximum(norm, p.Velocity[fx]) == 0.0f0
                @test maximum(norm, p.Acceleration[mv]) > 0.0f0
                @test isapprox(maximum(norm, p.Velocity[fl]),
                    maximum(norm, r_exp.final_state.particles.Velocity[findall(==(Fluid), r_exp.final_state.particles.Type)]);
                    rtol = 0.05)
            end

            # High-viscosity stability: dt >> explicit dt_visc
            r_hi_exp = run_mv(; nu = 5.0, implicit = false, duration = 0.08)
            r_hi_imp = run_mv(; nu = 5.0, implicit = true, theta = 1.0, iters = 6, duration = 0.08)
            @test r_hi_imp.final_state.complete
            @test r_hi_imp.final_state.iteration < r_hi_exp.final_state.iteration ÷ 2
            fl_hi = findall(==(Fluid), r_hi_imp.final_state.particles.Type)
            @test all(v -> all(isfinite, v), r_hi_imp.final_state.particles.Velocity[fl_hi])
            @test maximum(norm, r_hi_imp.final_state.particles.Velocity[fl_hi]) < 3.0f0
        end
    end
end

