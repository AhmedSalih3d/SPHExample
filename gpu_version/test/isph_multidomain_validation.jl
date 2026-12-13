module ISPHMultiDomainValidationTests

using Test
using SPHExampleGPU
using CUDA
using StaticArrays
using StructArrays
using LinearAlgebra
using Statistics
using HDF5
using CSV

const VALIDATION_DIR = joinpath(@__DIR__, "..", "validation cases")

function _vr_build_tank(dx, ::Type{T} = Float32; L_tank = 1.60, H_tank = 0.80, H_water = 0.60, x_max_water = L_tank, closed = false) where {T}
    consts = SimulationConstants{T}(2; dx = dx, ρ₀ = 1000.0, g = closed ? 0.0 : 9.81, c₀ = 20.0)
    kern = SPHKernelInstance{2, T}(WendlandC2(); h = T(1.5 * dx))
    layers = ceil(Int, Float64(kern.H) / dx) + 1
    nx = round(Int, L_tank / dx)
    ny = round(Int, H_tank / dx)
    walls = SVector{2, Float64}[]
    fluid = SVector{2, Float64}[]
    j_hi = closed ? (ny + layers - 1) : ny
    for j in -layers:j_hi, i in -layers:(nx + layers - 1)
        p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
        if j < 0 || i < 0 || i >= nx || (closed && j >= ny)
            push!(walls, p)
        elseif p[1] <= x_max_water && p[2] <= H_water
            push!(fluid, p)
        end
    end
    geom = [
        SPHGeometry{2, T}(walls; Density = consts.ρ₀, GroupMarker = 1, Type = Fixed),
        SPHGeometry{2, T}(fluid; Density = consts.ρ₀, GroupMarker = 2, Type = Fluid),
    ]
    return (; consts, kern, geom)
end

function _dual_dambreak_2d(::Type{T}; dx = 0.04, x_water = 0.60, y_water = 0.40, L = 1.60, H = 0.80, closed = false) where {T}
    consts = SimulationConstants{T}(2; dx = dx, ρ₀ = 1000.0, g = closed ? 0.0 : 9.81, c₀ = 20.0)
    kern = SPHKernelInstance{2, T}(WendlandC2(); h = T(1.5 * dx))
    layers = 3
    nx = round(Int, L / dx)
    ny = round(Int, H / dx)
    walls = SVector{2, Float64}[]
    fluid = SVector{2, Float64}[]
    j_hi = closed ? (ny + layers - 1) : ny
    for j in -layers:j_hi, i in -layers:(nx + layers - 1)
        p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
        if j < 0 || i < 0 || i >= nx || (closed && j >= ny)
            push!(walls, p)
        elseif p[1] <= x_water && p[2] <= y_water
            push!(fluid, p)
        end
    end
    geom = [
        SPHGeometry{2, T}(walls; Density = consts.ρ₀, GroupMarker = 1, Type = Fixed),
        SPHGeometry{2, T}(fluid; Density = consts.ρ₀, GroupMarker = 2, Type = Fluid),
    ]
    return (; consts, kern, geom)
end

function _dual_box_3d(::Type{T}; dx = 0.05) where {T}
    consts = SimulationConstants{T}(3; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 20.0)
    kern = SPHKernelInstance{3, T}(WendlandC2(); h = T(1.5 * dx))
    layers = 2
    nx, ny, nz = 8, 6, 6
    walls = SVector{3, Float64}[]
    fluid = SVector{3, Float64}[]
    for k in -layers:nz, j in -layers:(ny + layers - 1), i in -layers:(nx + layers - 1)
        p = SVector((i + 0.5) * dx, (j + 0.5) * dx, (k + 0.5) * dx)
        if k < 0 || i < 0 || i >= nx || j < 0 || j >= ny
            push!(walls, p)
        elseif k < 4
            push!(fluid, p)
        end
    end
    geom = [
        SPHGeometry{3, T}(walls; Density = consts.ρ₀, GroupMarker = 1, Type = Fixed),
        SPHGeometry{3, T}(fluid; Density = consts.ρ₀, GroupMarker = 2, Type = Fluid),
    ]
    return (; consts, kern, geom)
end

function _planar_pendulum_reference(time)
    theta, omega, t = 0.0, 0.0, 0.0
    accel(th) = -9.81 * 0.2 * cos(th) / (0.2^2 + 0.05^2 / 2)
    while t < time
        dt = min(1e-5, time - t)
        k1 = SVector(omega, accel(theta))
        k2 = SVector(omega + 0.5 * dt * k1[2], accel(theta + 0.5 * dt * k1[1]))
        k3 = SVector(omega + 0.5 * dt * k2[2], accel(theta + 0.5 * dt * k2[1]))
        k4 = SVector(omega + dt * k3[2], accel(theta + dt * k3[1]))
        theta, omega = SVector(theta, omega) + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        t += dt
    end
    return SVector(0.2 * cos(theta), 1.0 + 0.2 * sin(theta)), theta, omega
end

function _square_pts(center; spacing = 0.05)
    return [SVector{2, Float64}(center) + spacing * SVector(i, j) / 2 for i in (-1, 1) for j in (-1, 1)]
end

function _cube_pts(center; spacing = 0.05)
    return [SVector{3, Float64}(center) + spacing * SVector(i, j, k) / 2
            for i in (-1, 1), j in (-1, 1), k in (-1, 1)][:]
end

if CUDA.functional()
    CUDA.allowscalar(false)

    @testset "ISPH Multi-Domain, Multi-GPU & Free-Surface Validation" begin

        # ---------------------------------------------------------------------
        # 1. VariableResolution + ISPHTimeStepping
        # ---------------------------------------------------------------------
        @testset "VariableResolution ISPH: Hydrostatic pressure continuity across coarse/fine interface" begin
            dx_c, dx_f = 0.04, 0.02
            H_water = 0.60
            region = VariableResolutionBox((0.40, -0.08), (1.20, 0.44); ratio = 2)
            coarse = _vr_build_tank(dx_c, Float32; H_water)
            fine = _vr_build_tank(dx_f, Float32; H_water)
            mktempdir() do dir
                vr_cfg = VariableResolutionConfig(region; fine_geometry = fine.geom,
                    fine_constants = fine.consts, fine_kernel = fine.kern, particle_reserve = 2048)
                scheme = ISPHTimeStepping(
                    rtol = 1e-4, maxiter = 150,
                    free_surface = true, density_invariant = true,
                    boundary_pressure_bc = :adami,
                    shifting_strength = 0.2, max_shift_fraction = 0.05,
                )
                meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "VR_ISPH_Hydro",
                    SaveLocation = dir,
                    SimulationTime = 0.05,
                    OutputTimes = 0.025,
                    OutputVariables = ["Velocity", "Density", "Pressure", "Type", "Resolution", "Owned"],
                    TimeSteppingMode = scheme,
                    VariableResolution = vr_cfg,
                    ExportSingleVTKHDF = true,
                    VisualizeInParaview = false,
                    OpenLogFile = false,
                )
                particles = AllocateDataStructures(coarse.geom, meta)
                logger = SimulationLogger(dir)
                res = try
                    redirect_stdout(devnull) do
                        RunSimulation(;
                            SimGeometry = coarse.geom, SimMetaData = meta, SimConstants = coarse.consts,
                            SimKernel = coarse.kern, SimParticles = particles, SimLogger = logger,
                            SimViscosity = Laminar(ν₀ = 1e-3), SimDensityDiffusion = ZeroDensityDiffusion(),
                            SimTimeStepping = scheme,
                        )
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end

                @test res.termination_reason == :completed
                @test res.final_state.complete
                @test res.performance.steps >= 10
                @test res.diagnostics.isph.coarse_ppe_solves > 0
                @test res.diagnostics.isph.fine_ppe_solves > 0
                @test res.diagnostics.isph.max_rel_res < 2e-4

                c_snap = res.final_state.resolution.coarse
                f_snap = res.final_state.resolution.fine
                @test all(isfinite, c_snap.Pressure) && all(>=(0.0f0), c_snap.Pressure)
                @test all(isfinite, f_snap.Pressure) && all(>=(0.0f0), f_snap.Pressure)

                c_idx = findall(i -> c_snap.Type[i] == Fluid && c_snap.Owned[i] == 1 && 0.08 < c_snap.Position[i][2] < 0.35, eachindex(c_snap.Type))
                f_idx = findall(i -> f_snap.Type[i] == Fluid && f_snap.Owned[i] == 1 && 0.08 < f_snap.Position[i][2] < 0.35, eachindex(f_snap.Type))
                @test !isempty(c_idx) && !isempty(f_idx)
                p_c = Float64.(c_snap.Pressure[c_idx])
                p_c_ref = [1000.0 * 9.81 * (H_water - c_snap.Position[i][2]) for i in c_idx]
                p_f = Float64.(f_snap.Pressure[f_idx])
                p_f_ref = [1000.0 * 9.81 * (H_water - f_snap.Position[i][2]) for i in f_idx]
                @test sqrt(mean((p_c .- p_c_ref).^2)) / mean(p_c_ref) < 0.08
                @test sqrt(mean((p_f .- p_f_ref).^2)) / mean(p_f_ref) < 0.06
                @test abs(mean(p_f) - mean(p_c)) < 250.0
                @test maximum(i -> norm(f_snap.Velocity[i]), f_idx) < 0.1

                @test isfile(joinpath(dir, "VR_ISPH_Hydro.vtkhdf"))
                @test isfile(res.diagnostics.resolution.history_path)
                h5open(joinpath(dir, "VR_ISPH_Hydro.vtkhdf"), "r") do io
                    root = haskey(io, "VTKHDF/Particles") ? io["VTKHDF/Particles"] : io["VTKHDF"]
                    pts_p = read(root["PointData/Pressure"])
                    @test all(isfinite, pts_p)
                    @test maximum(pts_p) > 4000.0
                end
            end
        end

        @testset "VariableResolution ISPH: Dam break mass-flux transfer & closed Neumann box" begin
            dx_c, dx_f = 0.04, 0.02
            # Water column in [0, 0.72] x [0, 0.50] straddles and rushes into fine box [0.52, 1.32] x [-0.08, 0.56]
            region = VariableResolutionBox((0.52, -0.08), (1.32, 0.56); ratio = 2)
            coarse = _vr_build_tank(dx_c, Float32; L_tank = 1.80, H_tank = 0.80, H_water = 0.50, x_max_water = 0.72)
            fine = _vr_build_tank(dx_f, Float32; L_tank = 1.80, H_tank = 0.80, H_water = 0.50, x_max_water = 0.72)
            mktempdir() do dir
                vr_cfg = VariableResolutionConfig(region; fine_geometry = fine.geom,
                    fine_constants = fine.consts, fine_kernel = fine.kern, particle_reserve = 4096)
                scheme = ISPHTimeStepping(
                    rtol = 1e-3, maxiter = 150,
                    free_surface = true, free_surface_detection = :geometric,
                    density_invariant = false, boundary_pressure_bc = :adami,
                    shifting_strength = 0.2, max_shift_fraction = 0.05,
                )
                meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "VR_ISPH_DamBreak",
                    SaveLocation = dir,
                    SimulationTime = 0.16,
                    OutputTimes = 0.08,
                    OutputVariables = ["Velocity", "Density", "Pressure", "Type", "Resolution", "Owned"],
                    TimeSteppingMode = scheme,
                    VariableResolution = vr_cfg,
                    ExportSingleVTKHDF = true,
                    VisualizeInParaview = false,
                    OpenLogFile = false,
                )
                particles = AllocateDataStructures(coarse.geom, meta)
                logger = SimulationLogger(dir)
                res = try
                    redirect_stdout(devnull) do
                        RunSimulation(;
                            SimGeometry = coarse.geom, SimMetaData = meta, SimConstants = coarse.consts,
                            SimKernel = coarse.kern, SimParticles = particles, SimLogger = logger,
                            SimViscosity = ArtificialViscosity(α = 0.02), SimDensityDiffusion = ZeroDensityDiffusion(),
                            SimTimeStepping = scheme,
                        )
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
                @test res.termination_reason == :completed
                events = res.diagnostics.resolution.events
                # Fine domain created particles as the dam-break wave rushed across the interface!
                @test events[2][1] > 0
                @test events[1][4] == 0 && events[2][4] == 0
                rows = collect(CSV.File(res.diagnostics.resolution.history_path))
                m0 = rows[1].represented_fluid_mass
                m_end = rows[end].represented_fluid_mass
                @test abs(m_end - m0) / m0 < 0.08
                @test all(isfinite, res.final_state.particles.Pressure)
                @test all(>=(0.0f0), res.final_state.particles.Pressure)
            end

            # Closed-box global Neumann pressure gauge test
            region_cl = VariableResolutionBox((0.36, 0.12), (1.16, 0.68); ratio = 2)
            c_cl = _vr_build_tank(dx_c, Float32; L_tank = 1.52, H_tank = 0.80, H_water = 0.80, closed = true)
            f_cl = _vr_build_tank(dx_f, Float32; L_tank = 1.52, H_tank = 0.80, H_water = 0.80, closed = true)
            # Impose small initial divergence in both domains
            for lvl in (c_cl, f_cl)
                fl = lvl.geom[2].Particles
                vels = [SVector{2, Float32}(0.1f0 * sin(Float32(pi) * Float32(p[1] / 1.52)), 0.0f0) for p in fl.Position]
                lvl.geom[2] = SPHGeometry{2, Float32}(;
                    Particles = StructArray((; Position = fl.Position, Density = fl.Density, Velocity = vels)),
                    GroupMarker = 2, Type = Fluid,
                )
            end
            mktempdir() do dir
                vr_cfg = VariableResolutionConfig(region_cl; fine_geometry = f_cl.geom,
                    fine_constants = f_cl.consts, fine_kernel = f_cl.kern, particle_reserve = 2048)
                scheme = ISPHTimeStepping(rtol = 1e-4, maxiter = 150, free_surface = false, boundary_pressure_bc = :adami)
                meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "VR_ISPH_Closed",
                    SaveLocation = dir,
                    SimulationTime = 0.015,
                    OutputTimes = 0.015,
                    TimeSteppingMode = scheme,
                    VariableResolution = vr_cfg,
                    ExportSingleVTKHDF = true,
                    VisualizeInParaview = false,
                    OpenLogFile = false,
                )
                particles = AllocateDataStructures(c_cl.geom, meta)
                logger = SimulationLogger(dir)
                res = try
                    redirect_stdout(devnull) do
                        RunSimulation(;
                            SimGeometry = c_cl.geom, SimMetaData = meta, SimConstants = c_cl.consts,
                            SimKernel = c_cl.kern, SimParticles = particles, SimLogger = logger,
                            SimViscosity = Laminar(ν₀ = 1e-2), SimDensityDiffusion = ZeroDensityDiffusion(),
                            SimTimeStepping = scheme,
                        )
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
                @test res.termination_reason == :completed
                p_all = res.final_state.particles
                fl_idx = findall(==(Fluid), p_all.Type)
                @test all(isfinite, p_all.Pressure[fl_idx])
                @test abs(mean(Float64.(p_all.Pressure[fl_idx]))) < 1e-1

                # Unsupported VR ISPH options reject cleanly
                bad_cfg = VariableResolutionConfig(region_cl; fine_geometry = f_cl.geom, follow = 3)
                meta_bad = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "VR_ISPH_Bad", SaveLocation = dir, SimulationTime = 0.01, OutputTimes = 0.01,
                    VariableResolution = bad_cfg, VisualizeInParaview = false, OpenLogFile = false,
                )
                p_bad = AllocateDataStructures(c_cl.geom, meta_bad)
                log_bad = SimulationLogger(dir)
                try
                    @test_throws ArgumentError RunSimulation(;
                        SimGeometry = c_cl.geom, SimMetaData = meta_bad, SimConstants = c_cl.consts,
                        SimKernel = c_cl.kern, SimParticles = p_bad, SimLogger = log_bad,
                        SimViscosity = Laminar(ν₀ = 1e-2), SimDensityDiffusion = ZeroDensityDiffusion(),
                        SimTimeStepping = scheme,
                    )
                finally
                    isopen(log_bad.LoggerIo) && close(log_bad.LoggerIo)
                end
            end
        end

        # ---------------------------------------------------------------------
        # 2. SimDualGPU + ISPHTimeStepping
        # ---------------------------------------------------------------------
        @testset "SimDualGPU ISPH: Exact Float64 parity (overlapped, host-staged, geometric FS)" begin
            case = _dual_dambreak_2d(Float64)
            function run_dual_cmp(scheme; sim_dual = nothing, simtime = 0.04)
                mktempdir() do dir
                    meta = SimulationMetaData{2, Float64, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                        SimulationName = "DualISPH",
                        SaveLocation = dir,
                        SimulationTime = simtime,
                        OutputTimes = simtime / 2,
                        OutputVariables = ["Velocity", "Pressure", "Density", "Type"],
                        TimeSteppingMode = scheme,
                        ExportSingleVTKHDF = true,
                        VisualizeInParaview = false,
                        OpenLogFile = false,
                        GPUUseGraph = false,
                        GPUInteractionFastMath = false,
                        GPUDeterministicSort = true,
                    )
                    particles = AllocateDataStructures(case.geom, meta)
                    logger = SimulationLogger(dir)
                    res = try
                        redirect_stdout(devnull) do
                            RunSimulation(;
                                SimGeometry = case.geom, SimMetaData = meta, SimConstants = case.consts,
                                SimKernel = case.kern, SimParticles = particles, SimLogger = logger,
                                SimViscosity = Laminar(ν₀ = 1e-3), SimDensityDiffusion = ZeroDensityDiffusion(),
                                SimTimeStepping = scheme, SimDualGPU = sim_dual,
                            )
                        end
                    finally
                        isopen(logger.LoggerIo) && close(logger.LoggerIo)
                    end
                    p = res.final_state.particles
                    ord = sortperm(p.ID)
                    return res, p[ord]
                end
            end

            scheme_ks = ISPHTimeStepping(
                rtol = 1e-8, maxiter = 300, pcg_check_every = 1,
                free_surface = true, free_surface_detection = :kernel_sum,
                density_invariant = true, boundary_pressure_bc = :adami,
                shifting_strength = 0.2, max_shift_fraction = 0.05,
            )
            r1, p1 = run_dual_cmp(scheme_ks; sim_dual = nothing)
            r2, p2 = run_dual_cmp(scheme_ks; sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x, overlap_communication = true, rebalance_every = 4))
            r3, p3 = run_dual_cmp(scheme_ks; sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x, transfer_mode = :host_staged, overlap_communication = false))

            for (r, p) in ((r2, p2), (r3, p3))
                @test r.termination_reason == :completed
                @test r.performance.steps == r1.performance.steps
                @test maximum(norm.(p.Position .- p1.Position)) < 1e-12
                @test maximum(norm.(p.Velocity .- p1.Velocity)) < 1e-12
                @test maximum(abs.(p.Pressure .- p1.Pressure)) / max(maximum(abs.(p1.Pressure)), 1.0) < 1e-11
                @test r.diagnostics.dual_gpu.halo_exchanges > 0
                @test r.diagnostics.isph.total_ppe_solves == r1.performance.steps
                @test r.diagnostics.isph.max_rel_res < 1e-7
            end
            # Overlapped and host-staged must agree to machine precision
            @test maximum(norm.(p2.Position .- p3.Position)) < 1e-14
            @test maximum(abs.(p2.Pressure .- p3.Pressure)) < 1e-11

            # Two-step geometric free-surface detection parity
            scheme_geo = ISPHTimeStepping(
                rtol = 1e-8, maxiter = 300, pcg_check_every = 1,
                free_surface = true, free_surface_detection = :geometric,
                density_invariant = false, boundary_pressure_bc = :adami,
                shifting_strength = 0.2, max_shift_fraction = 0.05,
            )
            rg1, pg1 = run_dual_cmp(scheme_geo; sim_dual = nothing)
            rg2, pg2 = run_dual_cmp(scheme_geo; sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x, overlap_communication = true))
            @test rg2.performance.steps == rg1.performance.steps
            @test maximum(norm.(pg2.Position .- pg1.Position)) < 1e-12
            @test maximum(norm.(pg2.Velocity .- pg1.Velocity)) < 1e-12
            @test maximum(abs.(pg2.Pressure .- pg1.Pressure)) / max(maximum(abs.(pg1.Pressure)), 1.0) < 1e-11
        end

        @testset "SimDualGPU ISPH: Migration, closed Neumann gauge, 3D parity & probe/VTKHDF output" begin
            # 2D dam break crossing an explicit cut at x = 0.56 so particles migrate Rank 1 -> Rank 2
            case2 = _dual_dambreak_2d(Float32; dx = 0.04, x_water = 0.60, y_water = 0.44)
            scheme2 = ISPHTimeStepping(
                rtol = 1e-4, maxiter = 150,
                free_surface = true, free_surface_detection = :geometric,
                density_invariant = false, boundary_pressure_bc = :adami,
                shifting_strength = 0.2, max_shift_fraction = 0.05,
            )
            mktempdir() do dir
                probes = MeasurementConfig(pressure_probes = [MeasurementProbe("P_bot", (0.20, 0.08))])
                meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "DualISPHMigrate",
                    SaveLocation = dir,
                    SimulationTime = 0.14,
                    OutputTimes = 0.07,
                    OutputVariables = ["Velocity", "Pressure", "Density", "Type"],
                    TimeSteppingMode = scheme2,
                    ExportSingleVTKHDF = true,
                    VisualizeInParaview = false,
                    OpenLogFile = false,
                )
                particles = AllocateDataStructures(case2.geom, meta)
                logger = SimulationLogger(dir)
                res = try
                    redirect_stdout(devnull) do
                        RunSimulation(;
                            SimGeometry = case2.geom, SimMetaData = meta, SimConstants = case2.consts,
                            SimKernel = case2.kern, SimParticles = particles, SimLogger = logger,
                            SimViscosity = ArtificialViscosity(α = 0.02), SimDensityDiffusion = ZeroDensityDiffusion(),
                            SimTimeStepping = scheme2, SimMeasurements = probes,
                            SimDualGPU = DualGPUConfig(devices = (0, 0), split_axis = :x, cut = 0.56, overlap_communication = true),
                        )
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
                @test res.termination_reason == :completed
                @test res.diagnostics.dual_gpu.total_migrated_particles > 0
                @test sum(res.diagnostics.dual_gpu.final_owned_counts) == length(particles)
                @test all(isfinite, res.final_state.particles.Pressure)
                @test all(>=(0.0f0), res.final_state.particles.Pressure)
                h5open(joinpath(dir, "DualISPHMigrate.vtkhdf"), "r") do io
                    p_pr = read(io["VTKHDF/PressureProbes/PointData/Pressure"])
                    @test all(isfinite, p_pr)
                    @test maximum(p_pr) > 500.0
                end
            end

            # 3D Dual-GPU ISPH parity vs 1-GPU 3D ISPH
            case3 = _dual_box_3d(Float32; dx = 0.05)
            scheme3 = ISPHTimeStepping(rtol = 1e-5, maxiter = 150, pcg_check_every = 1,
                free_surface = true, density_invariant = true, boundary_pressure_bc = :adami)
            p3_runs = map((nothing, DualGPUConfig(devices = (0, 0), split_axis = :x, overlap_communication = true))) do dcfg
                mktempdir() do dir
                    meta = SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                        SimulationName = "DualISPH3D",
                        SaveLocation = dir,
                        SimulationTime = 0.02,
                        OutputTimes = 0.02,
                        TimeSteppingMode = scheme3,
                        ExportSingleVTKHDF = true,
                        VisualizeInParaview = false,
                        OpenLogFile = false,
                        GPUUseGraph = false,
                        GPUInteractionFastMath = false,
                        GPUDeterministicSort = true,
                    )
                    particles = AllocateDataStructures(case3.geom, meta)
                    logger = SimulationLogger(dir)
                    res = try
                        redirect_stdout(devnull) do
                            RunSimulation(;
                                SimGeometry = case3.geom, SimMetaData = meta, SimConstants = case3.consts,
                                SimKernel = case3.kern, SimParticles = particles, SimLogger = logger,
                                SimViscosity = Laminar(ν₀ = 1e-2), SimDensityDiffusion = ZeroDensityDiffusion(),
                                SimTimeStepping = scheme3, SimDualGPU = dcfg,
                            )
                        end
                    finally
                        isopen(logger.LoggerIo) && close(logger.LoggerIo)
                    end
                    p = res.final_state.particles
                    res, p[sortperm(p.ID)]
                end
            end
            r3_1, p3_1 = p3_runs[1]
            r3_2, p3_2 = p3_runs[2]
            @test r3_2.performance.steps == r3_1.performance.steps
            @test maximum(norm.(p3_2.Position .- p3_1.Position)) < 1e-5
            @test maximum(norm.(p3_2.Velocity .- p3_1.Velocity)) < 1e-4
            @test maximum(abs.(p3_2.Pressure .- p3_1.Pressure)) / max(maximum(abs.(p3_1.Pressure)), 1.0) < 1e-3
        end

        # ---------------------------------------------------------------------
        # 3. Dedicated Free-Surface SPHERIC Validation (Tests 05 & 10) + Guard
        # ---------------------------------------------------------------------
        @testset "Free-Surface SPHERIC ISPH Validation: Disconnected droplet guard, Test 05 & Test 10" begin
            # 3a. Disconnected fluid droplet touching a wall (zero fluid neighbors -> must NOT blow up PCG)
            dx = 0.05f0
            consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 20.0)
            kern = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(1.5 * dx))
            walls = [SVector{2, Float64}(i * dx, j * dx) for i in -3:3, j in -3:3 if !(i == 0 && j == 0)][:]
            # Single fluid particle completely surrounded by walls (zero fluid neighbors, λ_min ≈ 1) + a bulk block far away
            bulk = [SVector{2, Float64}(2.0 + i * dx, j * dx) for i in 0:5, j in 0:5][:]
            fluid = vcat([SVector{2, Float64}(0.0, 0.0)], bulk)
            geom = [
                SPHGeometry{2, Float32}(walls; Density = consts.ρ₀, GroupMarker = 1, Type = Fixed),
                SPHGeometry{2, Float32}(fluid; Density = consts.ρ₀, GroupMarker = 2, Type = Fluid),
            ]
            scheme_drop = ISPHTimeStepping(rtol = 1e-4, maxiter = 150, free_surface = true, free_surface_detection = :geometric)
            mktempdir() do dir
                meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "IsolatedDroplet", SaveLocation = dir, SimulationTime = 0.01, OutputTimes = 0.01,
                    TimeSteppingMode = scheme_drop, ExportSingleVTKHDF = true, VisualizeInParaview = false, OpenLogFile = false,
                )
                particles = AllocateDataStructures(geom, meta)
                logger = SimulationLogger(dir)
                res = try
                    redirect_stdout(devnull) do
                        RunSimulation(;
                            SimGeometry = geom, SimMetaData = meta, SimConstants = consts,
                            SimKernel = kern, SimParticles = particles, SimLogger = logger,
                            SimViscosity = Laminar(ν₀ = 1e-3), SimDensityDiffusion = ZeroDensityDiffusion(),
                            SimTimeStepping = scheme_drop,
                        )
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
                @test res.termination_reason == :completed
                @test all(isfinite, res.final_state.particles.Pressure)
                @test res.diagnostics.pcg.max_residual < 2e-3
                iso_idx = findfirst(i -> res.final_state.particles.Type[i] == Fluid && res.final_state.particles.Position[i][1] < 0.5,
                    eachindex(res.final_state.particles.Type))
                @test iso_idx !== nothing
                @test res.final_state.particles.Pressure[iso_idx] == 0.0f0
            end

            # 3b. SPHERIC Test 05 (WetBedDamBreak.jl) with SPH_ISPH=true vs Janosi et al. (2004) snapshots 1..4
            withenv("SPH_ISPH" => "true", "SPH_FS_DETECTION" => "geometric") do
                script_path = joinpath(VALIDATION_DIR, "spheric_test_05", "WetBedDamBreak.jl")
                mktempdir() do tmpdir
                    src = read(script_path, String)
                    src = replace(src,
                        "open_paraview = true" => "open_paraview = false",
                        "OpenLogFile = true" => "OpenLogFile = false",
                        "dx = 0.002" => "dx = 0.008",
                        "duration = wet_depth_mm == 38 ? 0.62 : 0.56" => "duration = 0.35",
                        r"SaveLocation = joinpath\(@__DIR__,[^\n]+" => "SaveLocation = $(repr(tmpdir)),",
                        "@__DIR__" => repr(dirname(script_path)),
                        "pvpython !== nothing && run" => "false && run",
                    )
                    sandbox = Module()
                    particles = redirect_stdout(devnull) do
                        Base.include_string(sandbox, src, script_path)
                    end
                    @test length(particles) > 500
                    @test hasproperty(particles, :Pressure)
                    @test all(isfinite, particles.Pressure) && all(>=(0.0f0), particles.Pressure)
                    @test all(x -> all(isfinite, x), particles.Position)
                    @test isfile(joinpath(tmpdir, "WetBedComparison_d18.py"))
                    # Quantitative free-surface envelope error against Janosi et al. (2004) snapshots 1..4
                    maes_mm = Float64[]
                    for s_i in 1:4
                        sim_tbl = CSV.File(joinpath(tmpdir, "snap$(s_i)_sim.csv"))
                        exp_tbl = CSV.File(joinpath(tmpdir, "snap$(s_i)_exp_env.csv"))
                        sim_map = Dict(round(Float64(x); digits = 5) => Float64(y) for (x, y) in zip(sim_tbl.x_m, sim_tbl.y_m))
                        errs = [abs(sim_map[round(Float64(x); digits = 5)] - Float64(y)) for (x, y) in zip(exp_tbl.x_m, exp_tbl.y_m)
                                if haskey(sim_map, round(Float64(x); digits = 5))]
                        @test !isempty(errs)
                        push!(maes_mm, 1000.0 * mean(errs))
                    end
                    @test mean(maes_mm) < 22.0
                end
            end

            # 3c. SPHERIC Test 10 (SloshingImpact.jl) with SPH_ISPH=true vs CEHINAV-UPM Sensor 1
            withenv("SPH_ISPH" => "true", "SPH_FS_DETECTION" => "geometric") do
                script_path = joinpath(VALIDATION_DIR, "spheric_test_10", "SloshingImpact.jl")
                mktempdir() do tmpdir
                    src = read(script_path, String)
                    src = replace(src,
                        "open_paraview = true" => "open_paraview = false",
                        "OpenLogFile = true" => "OpenLogFile = false",
                        "dx = 0.002" => "dx = 0.006",
                        "sim_duration = min(cfg.duration, last(ref_times))" => "sim_duration = 0.60",
                        r"SaveLocation = joinpath\(@__DIR__,[^\n]+" => "SaveLocation = $(repr(tmpdir)),",
                        "@__DIR__" => repr(dirname(script_path)),
                        "pvpython !== nothing && run" => "false && run",
                    )
                    sandbox = Module()
                    particles = redirect_stdout(devnull) do
                        Base.include_string(sandbox, src, script_path)
                    end
                    @test length(particles) > 500
                    @test hasproperty(particles, :Pressure)
                    @test all(isfinite, particles.Pressure) && all(>=(0.0f0), particles.Pressure)
                    @test isfile(joinpath(tmpdir, "SloshingComparison_lateral_water.py"))
                    sim_csv = CSV.File(joinpath(tmpdir, "pressure_sim.csv"))
                    exp_csv = CSV.File(joinpath(tmpdir, "pressure_exp.csv"))
                    @test length(sim_csv.pressure_pa) > 20
                    @test all(isfinite, sim_csv.pressure_pa)
                    # Interpolate experimental trace at exact simulated timestamps
                    et = Float64.(exp_csv.time_s)
                    ep = Float64.(exp_csv.pressure_pa)
                    st_t = Float64.(sim_csv.time_s)
                    sp = Float64.(sim_csv.pressure_pa)
                    ep_at_sim = [begin
                        idx = clamp(searchsortedlast(et, t), 1, length(et) - 1)
                        w = clamp((t - et[idx]) / max(et[idx + 1] - et[idx], 1e-12), 0.0, 1.0)
                        (1.0 - w) * ep[idx] + w * ep[idx + 1]
                    end for t in st_t]
                    @test maximum(sp) < 2500.0
                    @test mean(abs.(sp .- ep_at_sim)) < 200.0
                end
            end
        end

        # ---------------------------------------------------------------------
        # 4. SimRigidBodyDynamics Joint & Contact Regression under ISPHTimeStepping
        # ---------------------------------------------------------------------
        @testset "SimRigidBodyDynamics ISPH: 2D planar hinge pendulum, fluid-coupled joint & floor contact" begin
            # 4a. Analytical 2D planar hinge pendulum under ISPHTimeStepping (validates midpoint rigid stage & MaxTimeStep!)
            target_c, target_th, target_om = _planar_pendulum_reference(0.12)
            geom_pend = [SPHGeometry{2, Float64}(_square_pts((0.2, 1.0)); Density = 1000, GroupMarker = 1, Type = Floating,
                Floating = FloatingDetails{Float64}(RelativeWeight = 1))]
            dyn_pend = RigidBodyDynamics(Joints = (HingeJoint(1; Anchor = (0, 0, 1), Axis = (0, 1, 0)),), MaxTimeStep = 0.001)
            scheme_rigid = ISPHTimeStepping(rtol = 1e-4, maxiter = 100, free_surface = false)
            mktempdir() do dir
                consts = SimulationConstants{Float64}(2; dx = 0.05, g = 9.81, c₀ = 20.0)
                meta = SimulationMetaData{2, Float64}(
                    SimulationName = "PlanarPendulumISPH", SaveLocation = dir,
                    SimulationTime = 0.12, OutputTimes = 0.06,
                    TimeSteppingMode = scheme_rigid,
                    GPUDoublePosition = true, GPUClipTimeStepToOutput = true,
                    GPUBoundaryForces = false, VisualizeInParaview = false, OpenLogFile = false,
                )
                particles = AllocateDataStructures(geom_pend, meta)
                logger = SimulationLogger(dir)
                res = try
                    redirect_stdout(devnull) do
                        RunSimulation(;
                            SimGeometry = geom_pend, SimMetaData = meta, SimConstants = consts,
                            SimParticles = particles, SimLogger = logger,
                            SimKernel = SPHKernelInstance{2, Float64}(WendlandC2(); h = 0.10),
                            SimViscosity = ZeroViscosity(), SimDensityDiffusion = ZeroDensityDiffusion(),
                            SimTimeStepping = scheme_rigid, SimRigidBodyDynamics = dyn_pend,
                        )
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
                st = res.final_state.floating
                @test res.termination_reason == :completed
                @test res.performance.steps >= 120 # MaxTimeStep = 0.001 was honored!
                @test only(st.center) ≈ target_c atol = 1e-4
                @test only(st.angle) ≈ target_th atol = 5e-4
                @test only(st.omega) ≈ target_om atol = 5e-3
                @test only(rigid_joint_errors(dyn_pend, geom_pend, st)).translation_error < 1e-7
                @test all(v -> all(isfinite, v), res.final_state.rigid.reaction_force)
                @test norm(only(res.final_state.rigid.reaction_force)) > 1.0
                h5open(joinpath(dir, "PlanarPendulumISPH.vtkhdf"), "r") do io
                    data = io["VTKHDF/FloatingBodies/PointData"]
                    @test read(data["TotalForce"]) ≈ read(data["Force"]) + read(data["ConstraintForce"]) + read(data["GravityForce"])
                end
            end

            # 4b. 2D fluid-coupled hinged body + falling block landing on fixed tank floor with RigidContacts!
            dx = 0.04
            consts_2d = SimulationConstants{Float64}(2; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 20.0)
            kern_2d = SPHKernelInstance{2, Float64}(WendlandC2(); h = 2.0 * dx)
            walls = SVector{2, Float64}[]
            fluid = SVector{2, Float64}[]
            hinge_box = SVector{2, Float64}[]
            fall_box = SVector{2, Float64}[]
            nx, ny = 24, 16
            for j in -2:ny, i in -2:(nx + 1)
                p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
                if j < 0 || i < 0 || i >= nx
                    push!(walls, p)
                elseif 0.24 <= p[1] <= 0.36 && 0.16 <= p[2] <= 0.28
                    push!(hinge_box, p)
                elseif 0.64 <= p[1] <= 0.76 && 0.04 <= p[2] <= 0.16
                    push!(fall_box, p)
                elseif p[2] <= 0.36
                    push!(fluid, p)
                end
            end
            geom_2d = [
                SPHGeometry{2, Float64}(walls; Density = 1000.0, GroupMarker = 1, Type = Fixed),
                SPHGeometry{2, Float64}(fluid; Density = 1000.0, GroupMarker = 2, Type = Fluid),
                SPHGeometry{2, Float64}(hinge_box; Density = 1000.0, GroupMarker = 3, Type = Floating,
                    Floating = FloatingDetails{Float64}(RelativeWeight = 1.5)),
                SPHGeometry{2, Float64}(fall_box; Density = 1000.0, GroupMarker = 4, Type = Floating,
                    Floating = FloatingDetails{Float64}(RelativeWeight = 2.5)),
            ]
            hinge_anchor = (0.16, 0.0, 0.22) # off-centre world hinge in (x, y_3d=0, z_3d=y_2d)
            dyn_2d = RigidBodyDynamics(
                Joints = (HingeJoint(3; Anchor = hinge_anchor, Axis = (0, 1, 0)),),
                Contacts = RigidContacts(ParticleDiameter = dx, FixedGroups = (1,), Friction = 0.2, Restitution = 0.0),
            )
            scheme_fs = ISPHTimeStepping(rtol = 1e-4, maxiter = 150, free_surface = true,
                boundary_pressure_bc = :adami, shifting_strength = 0.1, max_shift_fraction = 0.05)
            mktempdir() do dir
                meta = SimulationMetaData{2, Float64}(
                    SimulationName = "FluidRigid2DISPH", SaveLocation = dir,
                    SimulationTime = 0.12, OutputTimes = 0.06,
                    TimeSteppingMode = scheme_fs,
                    GPUDoublePosition = true, GPUClipTimeStepToOutput = true,
                    VisualizeInParaview = false, OpenLogFile = false,
                )
                particles = AllocateDataStructures(geom_2d, meta)
                logger = SimulationLogger(dir)
                res = try
                    redirect_stdout(devnull) do
                        RunSimulation(;
                            SimGeometry = geom_2d, SimMetaData = meta, SimConstants = consts_2d,
                            SimParticles = particles, SimLogger = logger,
                            SimKernel = kern_2d, SimViscosity = Laminar(ν₀ = 1e-2),
                            SimDensityDiffusion = ZeroDensityDiffusion(),
                            SimTimeStepping = scheme_fs, SimRigidBodyDynamics = dyn_2d,
                        )
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
                @test res.termination_reason == :completed
                st = res.final_state.floating
                # Joint error stays tight under hydrodynamic loading
                @test only(rigid_joint_errors(dyn_2d, geom_2d, st)).translation_error < 1e-6
                @test abs(st.omega[1]) > 0.05 # off-centre heavy hinged block swung under gravity + fluid
                # Falling heavy block (marker 4, RelativeWeight = 2.5) contacted the tank floor instead of falling through!
                fall_pts = [res.final_state.particles.Position[i][2] for i in eachindex(res.final_state.particles.Type)
                            if res.final_state.particles.GroupMarker[i] == 4]
                @test minimum(fall_pts) > -0.5 * dx
                @test all(v -> all(isfinite, v), res.final_state.rigid.reaction_force)
                @test norm(res.final_state.rigid.reaction_force[1]) > 0.0
                @test norm(res.final_state.rigid.reaction_force[2]) > 0.0
                @test all(isfinite, res.final_state.particles.Pressure)
                @test all(>=(0.0), res.final_state.particles.Pressure)
            end
        end

        @testset "SimRigidBodyDynamics ISPH: 3D multibody HingeJoint + fluid-coupled RigidContacts" begin
            # 3a. 3D off-centre world hinge under ISPHTimeStepping
            center, anchor = SVector(0.2, 0.0, 1.0), SVector(0.0, 0.0, 1.0)
            geom_3d = [SPHGeometry{3, Float64}(_cube_pts(center); Density = 1000, GroupMarker = 1, Type = Floating,
                Floating = FloatingDetails{Float64}(RelativeWeight = 1))]
            dyn_3d = RigidBodyDynamics(Joints = (HingeJoint(1; Anchor = anchor, Axis = (0, 1, 0)),), MaxTimeStep = 0.002)
            scheme_3d = ISPHTimeStepping(rtol = 1e-4, maxiter = 100, free_surface = false)
            mktempdir() do dir
                consts = SimulationConstants{Float64}(3; dx = 0.05, g = 9.81, c₀ = 20.0)
                meta = SimulationMetaData{3, Float64}(
                    SimulationName = "Hinge3DISPH", SaveLocation = dir,
                    SimulationTime = 0.12, OutputTimes = 0.12,
                    TimeSteppingMode = scheme_3d,
                    GPUDoublePosition = true, GPUClipTimeStepToOutput = true,
                    GPUBoundaryForces = false, VisualizeInParaview = false, OpenLogFile = false,
                )
                particles = AllocateDataStructures(geom_3d, meta)
                logger = SimulationLogger(dir)
                res = try
                    redirect_stdout(devnull) do
                        RunSimulation(;
                            SimGeometry = geom_3d, SimMetaData = meta, SimConstants = consts,
                            SimParticles = particles, SimLogger = logger,
                            SimKernel = SPHKernelInstance{3, Float64}(WendlandC2(); h = 0.10),
                            SimViscosity = ZeroViscosity(), SimDensityDiffusion = ZeroDensityDiffusion(),
                            SimTimeStepping = scheme_3d, SimRigidBodyDynamics = dyn_3d,
                        )
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
                st = res.final_state.floating
                errs = only(rigid_joint_errors(dyn_3d, geom_3d, st))
                @test res.termination_reason == :completed
                @test errs.translation_error < 1e-7
                @test errs.rotation_error < 1e-7
                @test st.center[1][3] < 0.99
                @test st.omega[1][2] > 0.1
                @test abs(st.omega[1][1]) + abs(st.omega[1][3]) < 1e-7
                @test norm(st.center[1] - anchor) ≈ 0.2 atol = 1e-7
            end

            # 3b. 3D fluid-coupled rigid block with floor RigidContacts + BallJoint under free-surface ISPH
            dx = 0.05
            consts_f3 = SimulationConstants{Float64}(3; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 20.0)
            kern_f3 = SPHKernelInstance{3, Float64}(WendlandC2(); h = 2.0 * dx)
            walls3 = SVector{3, Float64}[]
            fluid3 = SVector{3, Float64}[]
            block3 = SVector{3, Float64}[]
            nx, ny, nz = 8, 6, 6
            for k in -2:nz, j in -2:(ny + 1), i in -2:(nx + 1)
                p = SVector((i + 0.5) * dx, (j + 0.5) * dx, (k + 0.5) * dx)
                if k < 0 || i < 0 || i >= nx || j < 0 || j >= ny
                    push!(walls3, p)
                elseif 0.15 <= p[1] <= 0.25 && 0.10 <= p[2] <= 0.20 && 0.0 <= p[3] <= 0.10
                    push!(block3, p)
                elseif p[3] <= 0.20
                    push!(fluid3, p)
                end
            end
            geom_f3 = [
                SPHGeometry{3, Float64}(walls3; Density = 1000.0, GroupMarker = 1, Type = Fixed),
                SPHGeometry{3, Float64}(fluid3; Density = 1000.0, GroupMarker = 2, Type = Fluid),
                SPHGeometry{3, Float64}(block3; Density = 1000.0, GroupMarker = 3, Type = Floating,
                    Floating = FloatingDetails{Float64}(RelativeWeight = 2.5)),
            ]
            dyn_f3 = RigidBodyDynamics(
                Contacts = RigidContacts(ParticleDiameter = dx, FixedGroups = (1,), Friction = 0.2, Restitution = 0.0),
            )
            scheme_f3 = ISPHTimeStepping(rtol = 1e-4, maxiter = 150, free_surface = true, boundary_pressure_bc = :adami)
            mktempdir() do dir
                meta = SimulationMetaData{3, Float64}(
                    SimulationName = "FluidContact3DISPH", SaveLocation = dir,
                    SimulationTime = 0.08, OutputTimes = 0.04,
                    TimeSteppingMode = scheme_f3,
                    GPUDoublePosition = true, GPUClipTimeStepToOutput = true,
                    VisualizeInParaview = false, OpenLogFile = false,
                )
                particles = AllocateDataStructures(geom_f3, meta)
                logger = SimulationLogger(dir)
                res = try
                    redirect_stdout(devnull) do
                        RunSimulation(;
                            SimGeometry = geom_f3, SimMetaData = meta, SimConstants = consts_f3,
                            SimParticles = particles, SimLogger = logger,
                            SimKernel = kern_f3, SimViscosity = Laminar(ν₀ = 1e-2),
                            SimDensityDiffusion = ZeroDensityDiffusion(),
                            SimTimeStepping = scheme_f3, SimRigidBodyDynamics = dyn_f3,
                        )
                    end
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
                @test res.termination_reason == :completed
                blk_z = [res.final_state.particles.Position[i][3] for i in eachindex(res.final_state.particles.Type)
                         if res.final_state.particles.GroupMarker[i] == 3]
                @test minimum(blk_z) > -0.5 * dx
                @test all(v -> all(isfinite, v), res.final_state.rigid.reaction_force)
                @test res.final_state.rigid.reaction_force[1][3] > 0.0 # upward floor contact reaction
                @test all(isfinite, res.final_state.particles.Pressure)
                @test all(>=(0.0), res.final_state.particles.Pressure)
            end
        end
    end
end

end # module
