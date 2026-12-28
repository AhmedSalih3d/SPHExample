using Test
using SPHExampleGPU
using CUDA
using StaticArrays
using StructArrays
using LinearAlgebra
using HDF5

if !@isdefined(still_wedge_dbc)
    include(joinpath(@__DIR__, "..", "benchmark", "cases.jl"))
end

function _dual_sorted_particles(p)
    ord = sortperm(p.ID)
    return p[ord]
end

function _dual_run_case(build_fn, ::Type{T}; simtime, output_each = simtime,
                        sim_dual = nothing, time_stepping = nothing,
                        sim_damping = nothing, sim_external_forces = nothing,
                        sim_measurements = nothing, meta_kwargs...) where {T}
    save = mktempdir()
    kw = build_fn(T, save)
    if time_stepping !== nothing
        kw = merge(kw, (; SimTimeStepping = time_stepping))
    end
    kw.SimMetaData.SimulationTime = Float64(simtime)
    kw.SimMetaData.OutputTimes = Float64(output_each)
    kw.SimMetaData.VisualizeInParaview = false
    kw.SimMetaData.OpenLogFile = false
    for (k, v) in meta_kwargs
        setproperty!(kw.SimMetaData, k, v)
    end
    particles = AllocateDataStructures(kw.SimGeometry, kw.SimMetaData)
    logger = SimulationLogger(save)
    res = try
        RunSimulation(; kw...,
            SimParticles = particles,
            SimLogger = logger,
            SimDualGPU = sim_dual,
            SimDamping = sim_damping,
            SimExternalForces = sim_external_forces,
            SimMeasurements = sim_measurements)
    finally
        isopen(logger.LoggerIo) && close(logger.LoggerIo)
    end
    return res, _dual_sorted_particles(res.final_state.particles), save
end

function _make_2d_dambreak_generated(::Type{T}, save; dx = 0.04, boundary_mode = NoMDBC,
                                     shifting_mode = NoShifting, kernel_output = NoKernelOutput,
                                     diffusion = LinearDensityDiffusion()) where {T}
    D = 2
    consts = SimulationConstants{T}(dx = dx, c₀ = 35.0, δᵩ = 0.1, CFL = 0.2)
    kernel = SPHKernelInstance{D, T}(WendlandC2(); dx = consts.dx)
    # 2D rectangular tank [0, 1.6] x [0, 0.8] with left water column [0, 0.6] x [0, 0.4]
    w_pos = SVector{2, Float64}[]
    f_pos = SVector{2, Float64}[]
    # 3-layer tank walls
    nx_t = round(Int, 1.6 / dx)
    ny_t = round(Int, 0.8 / dx)
    for ix in -2:(nx_t + 2), iy in -2:ny_t
        if iy < 0 || ix < 0 || ix > nx_t
            push!(w_pos, SVector(ix * dx, iy * dx))
        end
    end
    nx_f = round(Int, 0.6 / dx)
    ny_f = round(Int, 0.4 / dx)
    for ix in 0:nx_f, iy in 0:ny_f
        push!(f_pos, SVector(ix * dx + 0.5 * dx, iy * dx + 0.5 * dx))
    end
    geom = [
        SPHGeometry{D, T}(w_pos; Density = consts.ρ₀, GroupMarker = 1, Type = Fixed),
        SPHGeometry{D, T}(f_pos; Density = hydrostatic_density(f_pos, consts), GroupMarker = 2, Type = Fluid),
    ]
    meta = SimulationMetaData{D, T, shifting_mode, kernel_output, boundary_mode, NoLog}(
        SimulationName = "DualDamBreak2D",
        SaveLocation = save,
        SimulationTime = 0.08,
        OutputTimes = 0.04,
        VisualizeInParaview = false,
        OpenLogFile = false,
        ExportSingleVTKHDF = true,
        ExportGridCells = false,
        GPURadialInteractions = true,
    )
    return (SimGeometry = geom, SimMetaData = meta, SimConstants = consts,
            SimKernel = kernel, SimViscosity = ArtificialViscosity(α = 0.05),
            SimDensityDiffusion = diffusion, SimTimeStepping = SymplecticTimeStepping(),
            ParticleNormalsPath = nothing)
end

function _still_wedge_with_mode(::Type{BMode}) where {BMode <: MDBCMode}
    return function (::Type{T}, save) where {T}
        base = still_wedge_mdbc(T, save; dx = 0.02)
        m0 = base.SimMetaData
        meta = SimulationMetaData{2, T, NoShifting, NoKernelOutput, BMode, NoLog}(
            SimulationName = "StillWedge_$(BMode)",
            SaveLocation = save,
            SimulationTime = m0.SimulationTime,
            OutputTimes = m0.OutputTimes,
            VisualizeInParaview = false,
            OpenLogFile = false,
            ExportSingleVTKHDF = true,
            ExportGridCells = false,
            GPURadialInteractions = true,
        )
        return merge(base, (; SimMetaData = meta))
    end
end

@testset "Dual-GPU domain decomposition" begin
    @testset "Float32 distributed PCG reductions" begin
        P = SPHExampleGPU.GPUDualDevice
        red = CUDA.zeros(Float32, 6)
        b = CuArray(Float32[2, -3, 4])
        Ad = CuArray(Float32[0.5, 1, -1])
        r = CUDA.zeros(Float32, 3)
        z = CUDA.zeros(Float32, 3)
        d = CUDA.zeros(Float32, 3)
        inv_diag = CuArray(Float32[2, 0.5, 0.25])
        owned = CUDA.ones(UInt8, 3)
        @cuda threads=32 blocks=1 P.dual_isph_pcg_init_kernel!(
            red, b, Ad, r, z, d, inv_diag, owned, Int32(3),
        )
        red_h = Array(red)
        @test red_h[1] ≈ 43.25f0
        @test red_h[2] ≈ 18.75f0
    end

    @testset "Config validation & device discovery" begin
        c_default = DualGPUConfig()
        @test c_default.devices === nothing
        @test c_default.split_axis === :auto
        @test c_default.transfer_mode === :auto
        @test c_default.overlap_communication == true
        @test c_default.rebalance_every == 8

        c_explicit = DualGPUConfig(devices = (0, 0), split_axis = 1, cut = 1.1,
            transfer_mode = :host_staged, overlap_communication = false)
        @test c_explicit.devices == (0, 0)
        @test c_explicit.split_axis === :x
        @test c_explicit.cut == 1.1
        @test c_explicit.rebalance_every == 0

        @test_throws ArgumentError DualGPUConfig(devices = (0,))
        @test_throws ArgumentError DualGPUConfig(devices = (-1, 0))
        @test_throws ArgumentError DualGPUConfig(split_axis = :w)
        @test_throws ArgumentError DualGPUConfig(transfer_mode = :nvlink)
        @test_throws ArgumentError DualGPUConfig(rebalance_every = -1)
        @test_throws ArgumentError DualGPUConfig(rebalance_threshold = 0.0)
        @test_throws ArgumentError DualGPUConfig(halo_skin_factor = 0.2)
        @test_throws ArgumentError DualGPUConfig(capacity_headroom = 1.0)

        info = dual_gpu_devices()
        @test info.count >= 1
        @test length(info.devices) == info.count
        @test size(info.peer_access_matrix) == (info.count, info.count)
        @test info.peer_access_matrix[1, 1] == true

        link = benchmark_dual_gpu_link(; devices = (0, 0), bytes = 1024^2, rounds = 2)
        @test link.same_device == true
        @test link.devices == (0, 0)
        @test isfinite(link.bidirectional_p2p_gb_s) && link.bidirectional_p2p_gb_s > 0
        @test isfinite(link.bidirectional_host_staged_gb_s) && link.bidirectional_host_staged_gb_s > 0

        # Ergonomic DualGPU alias, constructors, shorthands, and metadata integration
        @test DualGPU === DualGPUConfig
        @test DualGPU(0, 0).devices == (0, 0)
        @test DualGPU(:auto).fallback_single_gpu == true
        @test DualGPU(:virtual).virtual_single_gpu == true
        @test DualGPU(:virtual).devices === nothing
        @test DualGPU(:x).split_axis === :x
        @test DualGPU(true) isa DualGPU
        @test DualGPU(false) === nothing
        @test dual_gpu_available() == (info.count >= 2)
        @test occursin("DualGPU(", sprint(show, DualGPU(0, 0; cut = 1.1)))

        # :virtual shorthand, tuple shorthand, GPUDualGPU metadata field, and SimDualGPU=false override
        r_v, _, _ = _dual_run_case(still_wedge_dbc, Float32; simtime = 0.004, output_each = 0.004, sim_dual = :virtual)
        @test r_v.diagnostics.dual_gpu.same_device == true
        r_t, _, _ = _dual_run_case(still_wedge_dbc, Float32; simtime = 0.004, output_each = 0.004, sim_dual = (0, 0))
        @test r_t.diagnostics.dual_gpu.devices == (0, 0)
        r_m, _, _ = _dual_run_case(still_wedge_dbc, Float32; simtime = 0.004, output_each = 0.004,
            GPUDualGPU = :virtual, sim_dual = nothing)
        @test r_m.diagnostics.dual_gpu.same_device == true
        r_off, _, _ = _dual_run_case(still_wedge_dbc, Float32; simtime = 0.004, output_each = 0.004,
            GPUDualGPU = :virtual, sim_dual = false)
        @test !hasproperty(r_off.diagnostics, :dual_gpu)
        if info.count == 1
            r_auto, _, _ = _dual_run_case(still_wedge_dbc, Float32; simtime = 0.004, output_each = 0.004, sim_dual = :auto)
            @test !hasproperty(r_auto.diagnostics, :dual_gpu)
        end

        # Invalid device / strict single-GPU rejections
        @test_throws ArgumentError _dual_run_case(still_wedge_dbc, Float32;
            simtime = 0.01, sim_dual = DualGPUConfig(devices = (0, 999)))
        if info.count == 1
            @test_throws ArgumentError _dual_run_case(still_wedge_dbc, Float32;
                simtime = 0.01, sim_dual = DualGPUConfig())
        end
    end

    @testset "2D StillWedge (NoMDBC) parity, overlap, host_staged & grid export" begin
        res1, p1, save1 = _dual_run_case(still_wedge_dbc, Float32;
            simtime = 0.02, output_each = 0.01,
            GPURadialInteractions = true, GPUFusePredictor = false, GPUFuseCorrector = false,
            GPUUseGraph = false, ExportGridCells = true, GPUCellSubdivision = 2, GPUXCellSubdivision = 4)

        res2, p2, save2 = _dual_run_case(still_wedge_dbc, Float32;
            simtime = 0.02, output_each = 0.01,
            GPURadialInteractions = true, ExportGridCells = true, GPUCellSubdivision = 2, GPUXCellSubdivision = 4,
            sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x, cut = 1.1,
                transfer_mode = :auto, overlap_communication = true))

        res3, p3, _ = _dual_run_case(still_wedge_dbc, Float32;
            simtime = 0.02, output_each = 0.01,
            GPURadialInteractions = true, ExportGridCells = false, GPUCellSubdivision = 2, GPUXCellSubdivision = 4,
            sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x, cut = 1.1,
                transfer_mode = :host_staged, overlap_communication = false))

        @test res2.termination_reason === :completed
        @test res2.final_state.complete
        @test res2.diagnostics.dual_gpu.transfer_mode === :same_device
        @test res3.diagnostics.dual_gpu.transfer_mode === :host_staged
        @test sum(res2.diagnostics.dual_gpu.final_owned_counts) == length(p1)
        @test res2.diagnostics.dual_gpu.final_owned_counts[1] > 0
        @test res2.diagnostics.dual_gpu.final_owned_counts[2] > 0
        @test res2.diagnostics.dual_gpu.halo_exchanges > 0
        @test res2.diagnostics.dual_gpu.total_halo_bytes > 0
        @test res3.diagnostics.dual_gpu.host_staging_bytes > 0

        # Exact ID conservation and zero duplicates
        @test p1.ID == p2.ID
        @test p1.ID == p3.ID
        @test length(unique(p2.ID)) == length(p2)

        # Numerical parity against single-GPU
        @test abs(res2.performance.steps - res1.performance.steps) <= 1
        @test maximum(norm.(p1.Position .- p2.Position)) < 5f-5
        @test maximum(norm.(p1.Velocity .- p2.Velocity)) < 5f-3
        @test maximum(abs.(p1.Density .- p2.Density)) < 5f-2
        # Fixed walls remain stationary
        fixed_mask = p2.Type .== Fixed
        @test all(iszero, p2.Velocity[fixed_mask])
        @test maximum(norm.(p1.Position[fixed_mask] .- p2.Position[fixed_mask])) < 1f-6

        # Same-device overlap vs host-staged non-overlap are bitwise identical under deterministic sort!
        @test p2.Position == p3.Position
        @test p2.Velocity == p3.Velocity
        @test p2.Density == p3.Density

        # VTKHDF particle & occupied-cell grid export parity
        h5_p1 = joinpath(save1, "StillWedgeDBC.vtkhdf")
        h5_p2 = joinpath(save2, "StillWedgeDBC.vtkhdf")
        h5_g1 = joinpath(save1, "StillWedgeDBC_GridCells.vtkhdf")
        h5_g2 = joinpath(save2, "StillWedgeDBC_GridCells.vtkhdf")
        @test isfile(h5_p1) && isfile(h5_p2) && isfile(h5_g1) && isfile(h5_g2)
        h5open(h5_p1, "r") do f1
            h5open(h5_p2, "r") do f2
                @test read_attribute(f1["VTKHDF/Steps"], "NSteps") == read_attribute(f2["VTKHDF/Steps"], "NSteps")
                @test read(f1["VTKHDF/NumberOfPoints"]) == read(f2["VTKHDF/NumberOfPoints"])
            end
        end
        h5open(h5_g1, "r") do g1
            h5open(h5_g2, "r") do g2
                @test read_attribute(g1["VTKHDF/Steps"], "NSteps") == read_attribute(g2["VTKHDF/Steps"], "NSteps")
                c1 = read(g1["VTKHDF/NumberOfCells"])
                c2 = read(g2["VTKHDF/NumberOfCells"])
                @test length(c1) == length(c2)
                @test c1[1] == c2[1]
                @test maximum(abs.(c1 .- c2)) <= 2
            end
        end
    end

    @testset "2D StillWedge SimpleMDBC & UpdatedMDBC across cut" begin
        for BMode in (SimpleMDBC, UpdatedMDBC)
            builder = _still_wedge_with_mode(BMode)
            res1, p1, _ = _dual_run_case(builder, Float32; simtime = 0.03, output_each = 0.03)
            res2, p2, _ = _dual_run_case(builder, Float32; simtime = 0.03, output_each = 0.03,
                sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x, cut = 1.1))
            @test p1.ID == p2.ID
            @test abs(res2.performance.steps - res1.performance.steps) <= 1
            @test maximum(norm.(p1.Position .- p2.Position)) < 5f-5
            @test maximum(norm.(p1.Velocity .- p2.Velocity)) < 5f-3
            @test maximum(abs.(p1.Density .- p2.Density)) < 5f-2
        end
    end

    @testset "2D DamBreak active migration & dynamic load balancing" begin
        res_ref, p_ref, _ = _dual_run_case(_make_2d_dambreak_generated, Float32;
            simtime = 0.16, output_each = 0.08)

        # Static cut right near the collapsing water front -> guaranteed migration!
        res_mig, p_mig, _ = _dual_run_case(_make_2d_dambreak_generated, Float32;
            simtime = 0.16, output_each = 0.08,
            sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x, cut = 0.56,
                rebalance_every = 0))
        @test p_ref.ID == p_mig.ID
        @test length(unique(p_mig.ID)) == length(p_mig)
        @test res_mig.diagnostics.dual_gpu.total_migrated_particles > 0
        @test res_mig.diagnostics.dual_gpu.rebalances == 0
        @test maximum(norm.(p_ref.Position .- p_mig.Position)) < 5f-4
        @test maximum(abs.(p_ref.Density .- p_mig.Density)) < 5f-1

        # Skewed initial cut + dynamic load balancing -> cut shifts automatically!
        res_bal, p_bal, _ = _dual_run_case(_make_2d_dambreak_generated, Float32;
            simtime = 0.16, output_each = 0.08,
            sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x, cut = 0.24,
                rebalance_every = 1, rebalance_threshold = 0.05))
        @test p_ref.ID == p_bal.ID
        @test res_bal.diagnostics.dual_gpu.rebalances > 0
        @test res_bal.diagnostics.dual_gpu.final_cut > res_bal.diagnostics.dual_gpu.initial_cut
        @test res_bal.diagnostics.dual_gpu.total_migrated_particles > 0
        @test maximum(norm.(p_ref.Position .- p_bal.Position)) < 5f-4
    end

    @testset "3D DamBreak (R=2, Rx=4, SphClip, VelRho, P2P & host_staged)" begin
        res1, p1, _ = _dual_run_case(dambreak_3d, Float32;
            simtime = 0.015, output_each = 0.015,
            GPURadialInteractions = true, GPUCellSubdivision = 2, GPUXCellSubdivision = 4,
            GPUSphericalRowClip = true, GPUPackVelRho = true)

        for (tmode, ax) in ((:auto, :auto), (:host_staged, :y))
            res2, p2, _ = _dual_run_case(dambreak_3d, Float32;
                simtime = 0.015, output_each = 0.015,
                GPURadialInteractions = true, GPUCellSubdivision = 2, GPUXCellSubdivision = 4,
                GPUSphericalRowClip = true, GPUPackVelRho = true,
                sim_dual = DualGPUConfig(devices = (0, 0), split_axis = ax, transfer_mode = tmode))
            @test p1.ID == p2.ID
            @test abs(res2.performance.steps - res1.performance.steps) <= 1
            @test maximum(norm.(p1.Position .- p2.Position)) < 5f-5
            @test maximum(norm.(p1.Velocity .- p2.Velocity)) < 5f-3
            @test maximum(abs.(p1.Density .- p2.Density)) < 1f-1
        end
    end

    @testset "SingleNeighbor, DoublePosition, MotionDetails, Damping, ExternalForces, Antuono, Shifting & Measurements" begin
        # SingleNeighbor + SimpleMDBC
        res1_sn, p1_sn, _ = _dual_run_case(still_wedge_mdbc, Float32;
            simtime = 0.02, output_each = 0.02, time_stepping = SingleNeighborTimeStepping(),
            GPURadialInteractions = true)
        res2_sn, p2_sn, _ = _dual_run_case(still_wedge_mdbc, Float32;
            simtime = 0.02, output_each = 0.02, time_stepping = SingleNeighborTimeStepping(),
            GPURadialInteractions = true,
            sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x, cut = 1.1))
        @test p1_sn.ID == p2_sn.ID
        @test maximum(norm.(p1_sn.Position .- p2_sn.Position)) < 5f-5
        @test maximum(abs.(p1_sn.Density .- p2_sn.Density)) < 5f-2

        # GPUDoublePosition (cell-relative PosCell across the cut)
        res1_dp, p1_dp, _ = _dual_run_case(still_wedge_dbc, Float32;
            simtime = 0.015, output_each = 0.015, GPUDoublePosition = true, GPURadialInteractions = true)
        res2_dp, p2_dp, _ = _dual_run_case(still_wedge_dbc, Float32;
            simtime = 0.015, output_each = 0.015, GPUDoublePosition = true, GPURadialInteractions = true,
            sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x, cut = 1.1))
        @test p1_dp.ID == p2_dp.ID
        @test maximum(norm.(p1_dp.Position .- p2_dp.Position)) < 5e-5
        @test maximum(abs.(p1_dp.Density .- p2_dp.Density)) < 5f-2

        # MovingSquare2D: MotionDetails + PlanarShifting + LaminarSPS + ZeroGravityLinearDensityDiffusion
        res1_ms, p1_ms, _ = _dual_run_case(moving_square_2d, Float32;
            simtime = 0.015, output_each = 0.015)
        res2_ms, p2_ms, _ = _dual_run_case(moving_square_2d, Float32;
            simtime = 0.015, output_each = 0.015,
            sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x))
        @test p1_ms.ID == p2_ms.ID
        @test maximum(norm.(p1_ms.Position .- p2_ms.Position)) < 1f-4
        @test maximum(norm.(p1_ms.Velocity .- p2_ms.Velocity)) < 2f-2

        # AntuonoDensityDiffusion + ConsistentShifting + Damping + ExternalForce + Clipped output + Measurements
        damp = DampingZone(SVector(1.1, 0.0), SVector(1.6, 0.0); rate = 2.0)
        extf = ExternalForce{2, Float32}(2; times = [0.0, 1.0],
            linear_acceleration = [SVector(0.5f0, 0.0f0), SVector(0.5f0, 0.0f0)])
        probe = MeasurementProbe("MidTank", (0.4, 0.2))
        meas = MeasurementConfig(; pressure_probes = [probe], velocity_probes = [probe])
        builder_adv = (T, s) -> _make_2d_dambreak_generated(T, s;
            shifting_mode = ConsistentShifting,
            kernel_output = StoreKernelOutput,
            diffusion = AntuonoDensityDiffusion())
        res1_a, p1_a, save1_a = _dual_run_case(builder_adv, Float32;
            simtime = 0.04, output_each = 0.02,
            GPUClipTimeStepToOutput = true, GPUTensileInstabilityControl = true,
            sim_damping = damp, sim_external_forces = extf, sim_measurements = meas)
        res2_a, p2_a, save2_a = _dual_run_case(builder_adv, Float32;
            simtime = 0.04, output_each = 0.02,
            GPUClipTimeStepToOutput = true, GPUTensileInstabilityControl = true,
            sim_damping = damp, sim_external_forces = extf, sim_measurements = meas,
            sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x, cut = 0.35))
        @test p1_a.ID == p2_a.ID
        @test isapprox(res1_a.final_state.time, 0.04; atol = 1e-6)
        @test isapprox(res2_a.final_state.time, 0.04; atol = 1e-6)
        @test maximum(norm.(p1_a.Position .- p2_a.Position)) < 2f-4
        @test maximum(abs.(p1_a.Density .- p2_a.Density)) < 2f-1
        @test maximum(abs.(p1_a.Kernel .- p2_a.Kernel)) < 2f-3
        m1 = joinpath(save1_a, "DualDamBreak2D.vtkhdf")
        m2 = joinpath(save2_a, "DualDamBreak2D.vtkhdf")
        @test isfile(m1) && isfile(m2)
        h5open(m1, "r") do f1
            h5open(m2, "r") do f2
                @test isapprox(read(f1["VTKHDF/PressureProbes/PointData/Pressure"]),
                               read(f2["VTKHDF/PressureProbes/PointData/Pressure"]); rtol = 1e-2, atol = 50.0)
                @test isapprox(read(f1["VTKHDF/VelocityProbes/PointData/Velocity"]),
                               read(f2["VTKHDF/VelocityProbes/PointData/Velocity"]); rtol = 1e-2, atol = 5e-3)
            end
        end
    end

    @testset "Fusion (GPUFusePredictor + GPUFuseCorrector) & CUDA Graphs (zero-sync K-step batches)" begin
        # 2D StillWedge DBC: full fusion + CUDA graph replay (both same_device and host_staged)
        res_s, p_s, _ = _dual_run_case(still_wedge_dbc, Float32;
            simtime = 0.02, output_each = 0.02,
            GPURadialInteractions = true, GPUFusePredictor = true, GPUFuseCorrector = true,
            GPUUseGraph = true, GPUCellSubdivision = 2, GPUXCellSubdivision = 4, GPUSphericalRowClip = true)
        res_g1, p_g1, _ = _dual_run_case(still_wedge_dbc, Float32;
            simtime = 0.02, output_each = 0.02,
            GPURadialInteractions = true, GPUFusePredictor = true, GPUFuseCorrector = true,
            GPUUseGraph = true, GPUCellSubdivision = 2, GPUXCellSubdivision = 4, GPUSphericalRowClip = true,
            sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x, cut = 1.1, transfer_mode = :auto))
        res_g2, p_g2, _ = _dual_run_case(still_wedge_dbc, Float32;
            simtime = 0.02, output_each = 0.02,
            GPURadialInteractions = true, GPUFusePredictor = true, GPUFuseCorrector = true,
            GPUUseGraph = true, GPUCellSubdivision = 2, GPUXCellSubdivision = 4, GPUSphericalRowClip = true,
            sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x, cut = 1.1, transfer_mode = :host_staged))

        @test res_g1.configuration.effective.fuse_predictor == true
        @test res_g1.configuration.effective.fuse_corrector == true
        @test res_g1.configuration.effective.use_graph == true
        @test res_g1.configuration.execution.graph_batches > 0
        @test res_g1.configuration.execution.graph_capture_failures == 0
        @test res_g1.diagnostics.captured_graphs > 0
        @test res_g1.diagnostics.step_state_readbacks < res_g1.performance.steps ÷ 5
        @test res_g2.configuration.execution.graph_batches > 0
        @test res_g2.configuration.execution.graph_capture_failures == 0
        @test p_s.ID == p_g1.ID
        @test res_s.performance.steps == res_g1.performance.steps
        @test maximum(norm.(p_s.Position .- p_g1.Position)) < 5f-5
        @test maximum(abs.(p_s.Density .- p_g1.Density)) < 5f-2
        @test p_g1.Position == p_g2.Position
        @test p_g1.Velocity == p_g2.Velocity
        @test p_g1.Density == p_g2.Density

        # UpdatedMDBC + SimpleMDBC with full fusion + CUDA Graphs
        for BMode in (SimpleMDBC, UpdatedMDBC)
            builder = _still_wedge_with_mode(BMode)
            r1, pm1, _ = _dual_run_case(builder, Float32; simtime = 0.03, output_each = 0.03,
                GPUFusePredictor = true, GPUFuseCorrector = true, GPUUseGraph = true)
            r2, pm2, _ = _dual_run_case(builder, Float32; simtime = 0.03, output_each = 0.03,
                GPUFusePredictor = true, GPUFuseCorrector = true, GPUUseGraph = true,
                sim_dual = DualGPUConfig(devices = (0, 0), split_axis = :x, cut = 1.1))
            @test r2.configuration.effective.fuse_predictor == true
            @test r2.configuration.effective.fuse_corrector == true
            @test r2.configuration.effective.use_graph == true
            @test r2.configuration.execution.graph_batches > 0
            @test r2.configuration.execution.graph_capture_failures == 0
            @test pm1.ID == pm2.ID
            @test maximum(norm.(pm1.Position .- pm2.Position)) < 5f-5
            @test maximum(abs.(pm1.Density .- pm2.Density)) < 5f-2
        end

        # 3D DamBreak + SingleNeighbor with fused corrector + CUDA Graphs
        r3_s, p3_s, _ = _dual_run_case(dambreak_3d, Float32; simtime = 0.02, output_each = 0.02,
            time_stepping = SingleNeighborTimeStepping(),
            GPURadialInteractions = true, GPUFuseCorrector = true, GPUUseGraph = true,
            GPUCellSubdivision = 2, GPUXCellSubdivision = 4, GPUSphericalRowClip = true, GPUPackVelRho = true)
        r3_d, p3_d, _ = _dual_run_case(dambreak_3d, Float32; simtime = 0.02, output_each = 0.02,
            time_stepping = SingleNeighborTimeStepping(),
            GPURadialInteractions = true, GPUFuseCorrector = true, GPUUseGraph = true,
            GPUCellSubdivision = 2, GPUXCellSubdivision = 4, GPUSphericalRowClip = true, GPUPackVelRho = true,
            sim_dual = DualGPUConfig(devices = (0, 0), transfer_mode = :host_staged))
        @test r3_d.configuration.effective.fuse_corrector == true
        @test r3_d.configuration.effective.use_graph == true
        @test r3_d.configuration.execution.graph_batches > 0
        @test r3_d.configuration.execution.graph_capture_failures == 0
        @test r3_d.diagnostics.step_state_readbacks < r3_d.performance.steps ÷ 5
        @test p3_s.ID == p3_d.ID
        @test maximum(norm.(p3_s.Position .- p3_d.Position)) < 5f-5
        @test maximum(abs.(p3_s.Density .- p3_d.Density)) < 1f-1
    end

    @testset "All-physics Dual-GPU parity" begin
        function _run_custom(geom, meta, consts, kernel, visc, diff, ts; sim_dual = nothing, kw_extra = (;))
            meta.TimeSteppingMode = ts
            p = AllocateDataStructures(geom, meta)
            log = SimulationLogger(meta.SaveLocation)
            res = try
                RunSimulation(;
                    SimGeometry = geom, SimMetaData = meta, SimConstants = consts, SimKernel = kernel,
                    SimLogger = log, SimParticles = p, SimViscosity = visc, SimDensityDiffusion = diff,
                    SimTimeStepping = ts, SimDualGPU = sim_dual, kw_extra...)
            finally
                isopen(log.LoggerIo) && close(log.LoggerIo)
            end
            pf = res.final_state.particles
            return res, pf[sortperm(pf.ID)]
        end

        @testset "SalihBC, 3D GPUSparseGrid, GPUFixedGrid & aux driver hooks" begin
            # SalihBC parity + CUDA graph capture
            function _mk_salih(save)
                dx = 0.03
                c = SimulationConstants{Float32}(dx = dx, c₀ = 30.0, δᵩ = 0.1, CFL = 0.2)
                k = SPHKernelInstance{2, Float32}(WendlandC2(); dx = c.dx)
                w = [SVector(ix * dx, iy * dx) for ix in -2:22 for iy in -2:12 if iy < 0 || ix < 0 || ix > 20]
                f = [SVector((ix + 0.5) * dx, (iy + 0.5) * dx) for ix in 0:19 for iy in 0:8]
                g = [SPHGeometry{2, Float32}(w; Density = c.ρ₀, GroupMarker = 1, Type = Fixed),
                     SPHGeometry{2, Float32}(f; Density = hydrostatic_density(f, c), GroupMarker = 2, Type = Fluid)]
                m = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, SalihBC, NoLog}(
                    SimulationName = "SalihDual", SaveLocation = save, SimulationTime = 0.015, OutputTimes = 0.015,
                    VisualizeInParaview = false, OpenLogFile = false)
                return g, m, c, k
            end
            g1, m1, c1, k1 = _mk_salih(mktempdir())
            g2, m2, c2, k2 = _mk_salih(mktempdir())
            _, ps1 = _run_custom(g1, m1, c1, k1, Laminar(ν₀ = 1e-2), LinearDensityDiffusion(), SymplecticTimeStepping())
            rs2, ps2 = _run_custom(g2, m2, c2, k2, Laminar(ν₀ = 1e-2), LinearDensityDiffusion(), SymplecticTimeStepping();
                sim_dual = DualGPU(0, 0; cut = 0.3))
            @test maximum(norm.(ps1.Position .- ps2.Position)) < 5f-5
            @test rs2.configuration.execution.graph_batches > 0

            # 3D GPUSparseGrid
            r_sp1, p_sp1, _ = _dual_run_case(dambreak_3d, Float32; simtime = 0.01, output_each = 0.01,
                GPUSparseGrid = true, GPUCellSubdivision = 2, GPUXCellSubdivision = 4)
            r_sp2, p_sp2, _ = _dual_run_case(dambreak_3d, Float32; simtime = 0.01, output_each = 0.01,
                GPUSparseGrid = true, GPUCellSubdivision = 2, GPUXCellSubdivision = 4, sim_dual = (0, 0))
            @test r_sp2.configuration.effective.sparse_grid == true
            @test maximum(norm.(p_sp1.Position .- p_sp2.Position)) < 5f-5

            # GPUFixedGrid + GPUGridExpansion
            r_fg1, p_fg1, _ = _dual_run_case(still_wedge_dbc, Float32; simtime = 0.01, output_each = 0.01,
                GPUFixedGrid = true, GPUGridExpansion = ((true, true), (true, true)))
            r_fg2, p_fg2, _ = _dual_run_case(still_wedge_dbc, Float32; simtime = 0.01, output_each = 0.01,
                GPUFixedGrid = true, GPUGridExpansion = ((true, true), (true, true)), sim_dual = (0, 0))
            @test maximum(norm.(p_fg1.Position .- p_fg2.Position)) < 5f-5

            # GPUTimestepDiagnosticsEvery, SimOutputClipTimes, SimStateSampling, SimDensityObserver
            r_dg, _, save_dg = _dual_run_case(still_wedge_dbc, Float32; simtime = 0.008, output_each = 0.004,
                sim_dual = (0, 0), GPULegacyTimestep = true, GPUTimestepDiagnosticsEvery = 1)
            @test isfile(joinpath(save_dg, "StillWedgeDBC_Timestep.csv"))

            sampled_t = Float64[]
            save_ss = mktempdir()
            kw_ss = still_wedge_dbc(Float32, save_ss)
            kw_ss.SimMetaData.SimulationTime = 0.012
            kw_ss.SimMetaData.OutputTimes = [0.006, 0.012]
            kw_ss.SimMetaData.GPUClipTimeStepToOutput = true
            kw_ss.SimMetaData.VisualizeInParaview = false
            kw_ss.SimMetaData.OpenLogFile = false
            p_ss = AllocateDataStructures(kw_ss.SimGeometry, kw_ss.SimMetaData)
            l_ss = SimulationLogger(save_ss)
            r_ss = try
                RunSimulation(; kw_ss..., SimParticles = p_ss, SimLogger = l_ss, SimDualGPU = (0, 0),
                    SimOutputClipTimes = [0.012],
                    SimStateSampling = (; times = [0.004, 0.008], sample = (t, _) -> push!(sampled_t, t)))
            finally
                isopen(l_ss.LoggerIo) && close(l_ss.LoggerIo)
            end
            @test isapprox(r_ss.final_state.time, 0.012; atol = 1e-6)
            @test length(sampled_t) >= 2

            obs_stages = Symbol[]
            save_ob = mktempdir()
            kw_ob = still_wedge_dbc(Float32, save_ob)
            kw_ob.SimMetaData.SimulationTime = 0.002
            kw_ob.SimMetaData.OutputTimes = 0.002
            kw_ob.SimMetaData.VisualizeInParaview = false
            kw_ob.SimMetaData.OpenLogFile = false
            kw_ob.SimMetaData.GPUUseGraph = false
            kw_ob.SimMetaData.GPUFusePredictor = false
            kw_ob.SimMetaData.GPUFuseCorrector = false
            kw_ob.SimMetaData.GPURadialInteractions = false
            kw_ob.SimMetaData.GPUInteractionFastMath = false
            kw_ob.SimMetaData.GPULanesPerParticle = 1
            p_ob = AllocateDataStructures(kw_ob.SimGeometry, kw_ob.SimMetaData)
            l_ob = SimulationLogger(save_ob)
            try
                RunSimulation(; kw_ob..., SimParticles = p_ob, SimLogger = l_ob, SimDualGPU = (0, 0),
                    SimDensityObserver = (stage, _, _) -> push!(obs_stages, stage))
            finally
                isopen(l_ob.LoggerIo) && close(l_ob.LoggerIo)
            end
            @test :predictor_rate in obs_stages && :corrector_stored in obs_stages
        end

        @testset "SimRotation, SimMotion & SimDivergenceCleaning" begin
            function _mk_rot(save)
                dx = 0.04
                c = SimulationConstants{Float32}(dx = dx, c₀ = 30.0, δᵩ = 0.1, CFL = 0.2)
                k = SPHKernelInstance{2, Float32}(WendlandC2(); dx = c.dx)
                w = [SVector(ix * dx, iy * dx) for ix in -2:22 for iy in -2:10 if iy < 0 || ix < 0 || ix > 20]
                m_pts = [SVector(0.4 + (ix - 1) * dx, 0.2 + (iy - 1) * dx) for ix in 0:2 for iy in 0:2]
                f = [SVector((ix + 0.5) * dx, (iy + 0.5) * dx) for ix in 0:19 for iy in 0:7
                     if !(0.32 <= (ix + 0.5) * dx <= 0.48 && 0.12 <= (iy + 0.5) * dx <= 0.28)]
                g = [SPHGeometry{2, Float32}(w; Density = c.ρ₀, GroupMarker = 1, Type = Fixed),
                     SPHGeometry{2, Float32}(m_pts; Density = c.ρ₀, GroupMarker = 2, Type = Moving),
                     SPHGeometry{2, Float32}(f; Density = hydrostatic_density(f, c), GroupMarker = 3, Type = Fluid)]
                m = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "RotDual", SaveLocation = save, SimulationTime = 0.015, OutputTimes = 0.015,
                    VisualizeInParaview = false, OpenLogFile = false)
                return g, m, c, k
            end
            rot = RotationMotion(2; times = [0.0, 0.1], angles = [0.0, 0.5], center = (0.4, 0.2))
            g1, m1, c1, k1 = _mk_rot(mktempdir()); g2, m2, c2, k2 = _mk_rot(mktempdir())
            _, pr1 = _run_custom(g1, m1, c1, k1, ArtificialViscosity(α = 0.05), LinearDensityDiffusion(), SymplecticTimeStepping();
                kw_extra = (; SimRotation = rot))
            _, pr2 = _run_custom(g2, m2, c2, k2, ArtificialViscosity(α = 0.05), LinearDensityDiffusion(), SymplecticTimeStepping();
                sim_dual = DualGPU(0, 0; cut = 0.4), kw_extra = (; SimRotation = rot))
            @test maximum(norm.(pr1.Position .- pr2.Position)) < 5f-5

            pmot = PrescribedMotion(2; translation = MotionSequence([SinusoidalSegment(0.1; amplitude = (0.05, 0.0), frequency = (5.0, 0.0))]), center = (0.4, 0.2))
            g1, m1, c1, k1 = _mk_rot(mktempdir()); g2, m2, c2, k2 = _mk_rot(mktempdir())
            _, pm1 = _run_custom(g1, m1, c1, k1, ArtificialViscosity(α = 0.05), LinearDensityDiffusion(), SymplecticTimeStepping();
                kw_extra = (; SimMotion = pmot))
            _, pm2 = _run_custom(g2, m2, c2, k2, ArtificialViscosity(α = 0.05), LinearDensityDiffusion(), SymplecticTimeStepping();
                sim_dual = DualGPU(0, 0; cut = 0.4), kw_extra = (; SimMotion = pmot))
            @test maximum(norm.(pm1.Position .- pm2.Position)) < 5f-5

            # DivergenceCleaning (Float64 exactness)
            dc = DivergenceCleaning(; kappa = 10.0, sigma = 1.0, courant = 0.1)
            function _run_dc(dual)
                sv = mktempdir()
                kw = still_wedge_dbc(Float64, sv)
                kw.SimMetaData.SimulationTime = 0.008
                kw.SimMetaData.OutputTimes = 0.008
                kw.SimMetaData.VisualizeInParaview = false
                kw.SimMetaData.OpenLogFile = false
                pt = AllocateDataStructures(kw.SimGeometry, kw.SimMetaData)
                lg = SimulationLogger(sv)
                res = try
                    RunSimulation(; kw..., SimParticles = pt, SimLogger = lg, SimDivergenceCleaning = dc, SimDualGPU = dual)
                finally
                    isopen(lg.LoggerIo) && close(lg.LoggerIo)
                end
                ord = sortperm(res.final_state.particles.ID)
                return res, res.final_state.particles[ord], res.final_state.divergence_cleaning.psi[ord]
            end
            _, pdc1, psi1 = _run_dc(nothing)
            rdc2, pdc2, psi2 = _run_dc(DualGPU(0, 0; cut = 1.1))
            @test hasproperty(rdc2.final_state, :divergence_cleaning)
            @test maximum(norm.(pdc1.Position .- pdc2.Position)) < 1e-10
            @test maximum(abs.(psi1 .- psi2)) < 1e-6
        end

        @testset "Floating bodies & 2D/3D RigidBodyDynamics across cut" begin
            function _mk_flt2d(save; BMode = NoMDBC, spring = false, imass = nothing)
                dx = 0.04
                c = SimulationConstants{Float32}(dx = dx, c₀ = 35.0, δᵩ = 0.1, CFL = 0.2)
                k = SPHKernelInstance{2, Float32}(WendlandC2(); dx = c.dx)
                w = [SVector(ix * dx, iy * dx) for ix in -2:26 for iy in -2:14 if iy < 0 || ix < 0 || ix > 24]
                b = [SVector(0.42 + ix * dx, 0.24 + iy * dx) for ix in 0:3 for iy in 0:3]
                f = [SVector((ix + 0.5) * dx, (iy + 0.5) * dx) for ix in 0:23 for iy in 0:8
                     if !(0.38 <= (ix + 0.5) * dx <= 0.60 && 0.20 <= (iy + 0.5) * dx <= 0.42)]
                sp = spring ? (LinearSpring{2, Float32}(Anchor = (0.48, 0.55), Attachment = (0.48, 0.36), Stiffness = 50.0, Damping = 1.0, RestLength = 0.19),) : ()
                g = [SPHGeometry{2, Float32}(w; Density = c.ρ₀, GroupMarker = 1, Type = Fixed),
                     SPHGeometry{2, Float32}(b; Density = c.ρ₀, GroupMarker = 2, Type = Floating,
                         Floating = FloatingDetails(; RelativeWeight = 0.6, Springs = sp, InteractionMass = imass)),
                     SPHGeometry{2, Float32}(f; Density = hydrostatic_density(f, c), GroupMarker = 3, Type = Fluid)]
                m = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, BMode, NoLog}(
                    SimulationName = "Flt2D", SaveLocation = save, SimulationTime = 0.015, OutputTimes = 0.015,
                    VisualizeInParaview = false, OpenLogFile = false)
                return g, m, c, k
            end
            for (kw_f, diff_f) in (((; BMode = NoMDBC, spring = true), LinearDensityDiffusion()),
                                   ((; BMode = NoMDBC, imass = 0.8f0 * 1000f0 * 0.04f0^2), FourtakasDensityDiffusion()),
                                   ((; BMode = SalihBC), LinearDensityDiffusion()))
                g1, m1, c1, k1 = _mk_flt2d(mktempdir(); kw_f...)
                g2, m2, c2, k2 = _mk_flt2d(mktempdir(); kw_f...)
                r1, p1 = _run_custom(g1, m1, c1, k1, ArtificialViscosity(α = 0.05), diff_f, SymplecticTimeStepping())
                r2, p2 = _run_custom(g2, m2, c2, k2, ArtificialViscosity(α = 0.05), diff_f, SymplecticTimeStepping();
                    sim_dual = DualGPU(0, 0; cut = 0.48))
                @test norm(r1.final_state.floating.center[1] - r2.final_state.floating.center[1]) < 1e-4
                @test maximum(norm.(p1.Position .- p2.Position)) < 5f-5
            end

            # 2D RigidBodyDynamics (HingeJoint + RigidContacts) across cut
            dx2 = 0.04
            rb2 = RigidBodyDynamics(;
                Joints = (HingeJoint(2; Anchor = (0.48, 0.0, 0.36), Axis = (0.0, 1.0, 0.0)),),
                Contacts = RigidContacts(; ParticleDiameter = dx2, Friction = 0.2, Restitution = 0.1),
                Iterations = 12)
            g1, m1, c1, k1 = _mk_flt2d(mktempdir())
            g2, m2, c2, k2 = _mk_flt2d(mktempdir())
            r1, p1 = _run_custom(g1, m1, c1, k1, ArtificialViscosity(α = 0.05), LinearDensityDiffusion(), SymplecticTimeStepping(); kw_extra = (; SimRigidBodyDynamics = rb2))
            r2, p2 = _run_custom(g2, m2, c2, k2, ArtificialViscosity(α = 0.05), LinearDensityDiffusion(), SymplecticTimeStepping();
                sim_dual = DualGPU(0, 0; cut = 0.48), kw_extra = (; SimRigidBodyDynamics = rb2))
            @test hasproperty(r2.final_state, :rigid)
            @test norm(r1.final_state.floating.center[1] - r2.final_state.floating.center[1]) < 1e-4

            # 3D Floating + 3D RigidBodyDynamics contacts across cut (Float64 exactness)
            dx3 = 0.05
            c3 = SimulationConstants{Float64}(dx = dx3, c₀ = 25.0, δᵩ = 0.1, CFL = 0.2)
            k3 = SPHKernelInstance{3, Float64}(WendlandC2(); dx = c3.dx)
            w3 = [SVector(ix * dx3, iy * dx3, iz * dx3) for ix in -4:14 for iy in -4:10 for iz in -4:8 if iz <= 0 || ix <= 0 || ix >= 10 || iy <= 0 || iy >= 6]
            b3 = [SVector(0.25 + (ix - 1) * dx3, 0.15 + (iy - 1) * dx3, 0.20 + (iz - 1) * dx3) for ix in 0:2 for iy in 0:2 for iz in 0:2]
            f3 = [SVector(ix * dx3, iy * dx3, iz * dx3) for ix in 1:9 for iy in 1:5 for iz in 1:5
                  if !(0.18 <= ix * dx3 <= 0.32 && 0.08 <= iy * dx3 <= 0.22 && 0.13 <= iz * dx3 <= 0.27)]
            rb3 = RigidBodyDynamics(; Contacts = RigidContacts(; ParticleDiameter = dx3, Restitution = 0.2, Friction = 0.3))
            _mk3(sv) = ([SPHGeometry{3, Float64}(w3; Density = c3.ρ₀, GroupMarker = 1, Type = Fixed),
                         SPHGeometry{3, Float64}(b3; Density = c3.ρ₀, GroupMarker = 2, Type = Floating, Floating = FloatingDetails(RelativeWeight = 0.6)),
                         SPHGeometry{3, Float64}(f3; Density = hydrostatic_density(f3, c3), GroupMarker = 3, Type = Fluid)],
                        SimulationMetaData{3, Float64, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                            SimulationName = "Flt3D", SaveLocation = sv, SimulationTime = 0.008, OutputTimes = 0.008,
                            VisualizeInParaview = false, OpenLogFile = false))
            g3a, m3a = _mk3(mktempdir()); g3b, m3b = _mk3(mktempdir())
            r3a, p3a = _run_custom(g3a, m3a, c3, k3, ArtificialViscosity(α = 0.05), LinearDensityDiffusion(), SymplecticTimeStepping(); kw_extra = (; SimRigidBodyDynamics = rb3))
            r3b, p3b = _run_custom(g3b, m3b, c3, k3, ArtificialViscosity(α = 0.05), LinearDensityDiffusion(), SymplecticTimeStepping();
                sim_dual = DualGPU(0, 0; cut = 0.25, halo_skin_factor = 3.0), kw_extra = (; SimRigidBodyDynamics = rb3))
            @test norm(r3a.final_state.floating.center[1] - r3b.final_state.floating.center[1]) < 1e-10
            @test maximum(norm.(p3a.Position .- p3b.Position)) < 1e-10
        end

        @testset "Periodicity (PeriodicBoundary & PeriodicBox 2D/3D)" begin
            dx = 0.05
            c = SimulationConstants{Float32}(dx = dx, c₀ = 20.0, δᵩ = 0.1, CFL = 0.2, g = 0.0)
            k = SPHKernelInstance{2, Float32}(WendlandC2(); dx = c.dx)
            pos = [SVector((ix + 0.5) * dx, (iy + 0.5) * dx) for ix in 0:19 for iy in 0:11]
            vel = [SVector(Float32(0.4 * sin(2pi * p[2] / 0.6)), Float32(0.2 * cos(2pi * p[1] / 1.0))) for p in pos]
            _mkp(sv, per) = ([SPHGeometry{2, Float32}(; Particles = particle_struct_array(pos, c.ρ₀; Velocity = vel), GroupMarker = 1, Type = Fluid)],
                             SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                                 SimulationName = "Per2D", SaveLocation = sv, SimulationTime = 0.012, OutputTimes = 0.012,
                                 VisualizeInParaview = false, OpenLogFile = false, Periodicity = per))
            per_x = PeriodicBoundary{2}(1; min = 0.0, max = 1.0)
            for sax in (:y, :x)
                g1, m1 = _mkp(mktempdir(), per_x); g2, m2 = _mkp(mktempdir(), per_x)
                _, p1 = _run_custom(g1, m1, c, k, Laminar(ν₀ = 1e-2), LinearDensityDiffusion(), SymplecticTimeStepping())
                _, p2 = _run_custom(g2, m2, c, k, Laminar(ν₀ = 1e-2), LinearDensityDiffusion(), SymplecticTimeStepping();
                    sim_dual = DualGPU(0, 0; split_axis = sax))
                @test maximum(norm.(p1.Position .- p2.Position)) < 5f-5
            end
            pbox2 = PeriodicBox{2}((0.0, 0.0), (1.0, 0.6))
            g1, m1 = _mkp(mktempdir(), pbox2); g2, m2 = _mkp(mktempdir(), pbox2)
            _, p1 = _run_custom(g1, m1, c, k, Laminar(ν₀ = 1e-2), LinearDensityDiffusion(), SymplecticTimeStepping())
            _, p2 = _run_custom(g2, m2, c, k, Laminar(ν₀ = 1e-2), LinearDensityDiffusion(), SymplecticTimeStepping();
                sim_dual = DualGPU(0, 0; split_axis = :x))
            @test maximum(norm.(p1.Position .- p2.Position)) < 5f-5

            # 3D PeriodicBox{3}
            dx3 = 0.1; L3 = 1.0
            c3 = SimulationConstants{Float32}(dx = dx3, c₀ = 20.0, δᵩ = 0.1, CFL = 0.2, g = 0.0)
            k3 = SPHKernelInstance{3, Float32}(WendlandC2(); dx = c3.dx)
            pos3 = [SVector((ix + 0.5) * dx3, (iy + 0.5) * dx3, (iz + 0.5) * dx3) for ix in 0:9 for iy in 0:9 for iz in 0:9]
            vel3 = [SVector(Float32(0.3 * sin(2pi * p[2] / L3)), Float32(0.2 * cos(2pi * p[3] / L3)), 0f0) for p in pos3]
            pbox3 = PeriodicBox{3}((0.0, 0.0, 0.0), (L3, L3, L3))
            _mkp3(sv) = ([SPHGeometry{3, Float32}(; Particles = particle_struct_array(pos3, c3.ρ₀; Velocity = vel3), GroupMarker = 1, Type = Fluid)],
                         SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                             SimulationName = "Per3D", SaveLocation = sv, SimulationTime = 0.012, OutputTimes = 0.012,
                             VisualizeInParaview = false, OpenLogFile = false, Periodicity = pbox3))
            g1, m1 = _mkp3(mktempdir()); g2, m2 = _mkp3(mktempdir())
            _, p1 = _run_custom(g1, m1, c3, k3, Laminar(ν₀ = 1e-2), LinearDensityDiffusion(), SymplecticTimeStepping())
            _, p2 = _run_custom(g2, m2, c3, k3, Laminar(ν₀ = 1e-2), LinearDensityDiffusion(), SymplecticTimeStepping();
                sim_dual = DualGPU(0, 0; split_axis = :x))
            @test maximum(norm.(p1.Position .- p2.Position)) < 5f-5
        end

        @testset "Open Boundaries (OpenChannel, ImpingingJet, SpinningInlet)" begin
            # OpenChannel 2D WCSPH
            dx = 0.05
            c = SimulationConstants{Float32}(dx = dx, c₀ = 20.0, δᵩ = 0.1, CFL = 0.2)
            k = SPHKernelInstance{2, Float32}(WendlandC2(); dx = c.dx)
            flow = OpenChannel{Float32}(; Inlet = 0.0, Outlet = 1.0, WaterLevel = 0.3, Velocity = 1.0, Spacing = dx, Duration = 0.1,
                InletLayers = 5, OutletLayers = 5, FluidMarker = 1, InletMarker = 2, OutletMarker = 3, ReserveMarker = 4)
            w = [SVector(ix * dx, iy * dx) for ix in -5:25 for iy in -2:-1]
            in_p = [SVector(0.0, iy * dx) for iy in 0:6]
            out_p = [SVector(1.0, iy * dx) for iy in 0:6]
            fl_p = [SVector(ix * dx, iy * dx) for ix in 1:19 for iy in 0:6]
            base_oc = [SPHGeometry{2, Float32}(w; Density = c.ρ₀, GroupMarker = 10, Type = Fixed),
                       SPHGeometry{2, Float32}(in_p; Density = hydrostatic_density(in_p, c), GroupMarker = 2, Type = Fluid),
                       SPHGeometry{2, Float32}(out_p; Density = hydrostatic_density(out_p, c), GroupMarker = 3, Type = Fluid),
                       SPHGeometry{2, Float32}(fl_p; Density = hydrostatic_density(fl_p, c), GroupMarker = 1, Type = Fluid)]
            _mkoc(sv) = (open_channel_geometry(base_oc, flow),
                         SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                             SimulationName = "Open2D", SaveLocation = sv, SimulationTime = 0.06, OutputTimes = 0.06,
                             VisualizeInParaview = false, OpenLogFile = false))
            g1, m1 = _mkoc(mktempdir()); g2, m2 = _mkoc(mktempdir())
            r1, p1 = _run_custom(g1, m1, c, k, ArtificialViscosity(α = 0.05), LinearDensityDiffusion(), SymplecticTimeStepping(); kw_extra = (; SimOpenBoundaries = flow))
            r2, p2 = _run_custom(g2, m2, c, k, ArtificialViscosity(α = 0.05), LinearDensityDiffusion(), SymplecticTimeStepping();
                sim_dual = DualGPU(0, 0; cut = 0.5), kw_extra = (; SimOpenBoundaries = flow))
            @test r2.final_state.open_boundary.emitted_particles == r1.final_state.open_boundary.emitted_particles
            @test r2.final_state.open_boundary.emitted_particles > 0
            @test maximum(norm.(p1.Position .- p2.Position)) < 5f-4

            # ImpingingJet 2D (SimpleMDBC)
            dxj = 0.01
            cj = SimulationConstants{Float32}(dx = dxj, c₀ = 40.0, δᵩ = 0.1, CFL = 0.2)
            kj = SPHKernelInstance{2, Float32}(WendlandC2(); dx = cj.dx)
            jet = ImpingingJet{Float32}(; Spacing = dxj, Duration = 0.02, Velocity = 5.0,
                Inlet = (-0.03, 0.03, 0.12), Outlets = (-0.20, 0.20), OutletHeight = 0.04,
                Layers = 5, VerticalLimits = (-0.03, 0.20))
            wj = [SVector(ix * dxj, iy * dxj) for ix in -24:24 for iy in -3:-1]
            wsa = particle_struct_array(wj, cj.ρ₀; GhostPoints = [SVector(p[1], -p[2]) for p in wj], GhostNormals = [SVector(0f0, 1f0) for _ in wj])
            base_j = [SPHGeometry{2, Float32}(; Particles = wsa, GroupMarker = 10, Type = Fixed)]
            _mkj(sv) = (inlet_geometry(base_j, jet, cj),
                        SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, SimpleMDBC, NoLog}(
                            SimulationName = "Jet2D", SaveLocation = sv, SimulationTime = 0.008, OutputTimes = 0.008,
                            VisualizeInParaview = false, OpenLogFile = false))
            g1, m1 = _mkj(mktempdir()); g2, m2 = _mkj(mktempdir())
            r1, p1 = _run_custom(g1, m1, cj, kj, ArtificialViscosity(α = 0.05), LinearDensityDiffusion(), SymplecticTimeStepping(); kw_extra = (; SimOpenBoundaries = jet))
            r2, p2 = _run_custom(g2, m2, cj, kj, ArtificialViscosity(α = 0.05), LinearDensityDiffusion(), SymplecticTimeStepping();
                sim_dual = DualGPU(0, 0; cut = 0.0), kw_extra = (; SimOpenBoundaries = jet))
            @test r2.final_state.open_boundary.emitted_particles == r1.final_state.open_boundary.emitted_particles
            @test maximum(norm.(p1.Position .- p2.Position)) < 5f-5

            # SpinningInlet 3D
            dxs = 0.04
            cs = SimulationConstants{Float32}(dx = dxs, c₀ = 25.0, δᵩ = 0.1, CFL = 0.2)
            ks = SPHKernelInstance{3, Float32}(WendlandC2(); dx = cs.dx)
            spray = SpinningInlet{Float32}(; Center = (0.0, 0.0, 0.4), Radius = 0.08, RPM = 120.0, Diameter = 0.08, Velocity = 2.0,
                Spacing = dxs, Duration = 0.05, Nozzles = 2, FluidMarker = 1, ReserveMarker = 2)
            ws = [SVector(ix * dxs, iy * dxs, iz * dxs) for ix in -8:8 for iy in -8:8 for iz in -2:0]
            base_s = [SPHGeometry{3, Float32}(ws; Density = cs.ρ₀, GroupMarker = 10, Type = Fixed)]
            _mks(sv) = (inlet_geometry(base_s, spray, cs),
                        SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                            SimulationName = "Spray3D", SaveLocation = sv, SimulationTime = 0.025, OutputTimes = 0.025,
                            VisualizeInParaview = false, OpenLogFile = false))
            g1, m1 = _mks(mktempdir()); g2, m2 = _mks(mktempdir())
            r1, p1 = _run_custom(g1, m1, cs, ks, ArtificialViscosity(α = 0.05), LinearDensityDiffusion(), SymplecticTimeStepping(); kw_extra = (; SimOpenBoundaries = spray))
            r2, p2 = _run_custom(g2, m2, cs, ks, ArtificialViscosity(α = 0.05), LinearDensityDiffusion(), SymplecticTimeStepping();
                sim_dual = DualGPU(0, 0; cut = 0.0), kw_extra = (; SimOpenBoundaries = spray))
            @test r2.final_state.open_boundary.emitted_particles == r1.final_state.open_boundary.emitted_particles
            @test r2.final_state.open_boundary.emitted_particles > 0
            @test maximum(norm.(p1.Position .- p2.Position)) < 5f-4
        end

        @testset "ConservativePressure, RK4, DualSPHysicsSymplectic, ISPH & VariableResolution" begin
            # ConservativePressure (Block-PCG + SalihBC + Visc + VFilt + TVF + Helmholtz PPE, plus :conservative_ale)
            dx = 0.03
            c = SimulationConstants{Float32}(dx = dx, c₀ = 35.0, δᵩ = 0.1, CFL = 0.2)
            k = SPHKernelInstance{2, Float32}(WendlandC2(); dx = c.dx)
            w = [SVector(ix * dx, iy * dx) for ix in -2:22 for iy in -2:12 if iy < 0 || ix < 0 || ix > 20]
            f = [SVector((ix + 0.5) * dx, (iy + 0.5) * dx) for ix in 0:19 for iy in 0:8]
            _mkcp(sv) = ([SPHGeometry{2, Float32}(w; Density = c.ρ₀, GroupMarker = 1, Type = Fixed),
                          SPHGeometry{2, Float32}(f; Density = hydrostatic_density(f, c), GroupMarker = 2, Type = Fluid)],
                         SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, SalihBC, NoLog}(
                             SimulationName = "CPDual", SaveLocation = sv, SimulationTime = 0.012, OutputTimes = 0.012,
                             VisualizeInParaview = false, OpenLogFile = false))
            for cp_cfg in (
                    ConservativePressure(; iterations = 4, apply_to_density = true, conservative_viscosity = 0.5,
                        velocity_filter = 0.02, salih_consistent_operators = true,
                        shifting_pressure_coeff = 0.002, shifting_mode = :transport_velocity,
                        pressure_projection = 0.2, pressure_projection_iterations = 4, pressure_projection_coarse = false),
                    ConservativePressure(; iterations = 4, shifting_pressure_coeff = 0.002,
                        shifting_mode = :conservative_ale, salih_consistent_operators = true))
                g1, m1 = _mkcp(mktempdir()); g2, m2 = _mkcp(mktempdir())
                _, p1 = _run_custom(g1, m1, c, k, Laminar(ν₀ = 1e-2), LinearDensityDiffusion(), SymplecticTimeStepping(); kw_extra = (; SimConservativePressure = cp_cfg))
                _, p2 = _run_custom(g2, m2, c, k, Laminar(ν₀ = 1e-2), LinearDensityDiffusion(), SymplecticTimeStepping();
                    sim_dual = DualGPU(0, 0; cut = 0.3), kw_extra = (; SimConservativePressure = cp_cfg))
                @test maximum(norm.(p1.Position .- p2.Position)) < 5f-5
                if cp_cfg.pressure_projection > 0
                    g3, m3 = _mkcp(mktempdir())
                    _, p3 = _run_custom(g3, m3, c, k, Laminar(ν₀ = 1e-2), LinearDensityDiffusion(), SymplecticTimeStepping();
                        sim_dual = DualGPU(0, 0; cut = 0.3, zero_copy_stats = false), kw_extra = (; SimConservativePressure = cp_cfg))
                    @test maximum(norm.(p2.Position .- p3.Position)) < 1f-6
                    @test maximum(abs.(p2.Density .- p3.Density)) < 1f-4

                    # Real 2-GPU (dev0 != dev1) segmented per-rank CP+PPE CUDA Graph capture
                    g4, m4 = _mkcp(mktempdir())
                    SPHExampleGPU.GPUDualDevice._DUAL_FORCE_SEGMENTED_CP_GRAPH[] = true
                    r4, p4 = try
                        _run_custom(g4, m4, c, k, Laminar(ν₀ = 1e-2), LinearDensityDiffusion(), SymplecticTimeStepping();
                            sim_dual = DualGPU(0, 0; cut = 0.3, zero_copy_stats = true), kw_extra = (; SimConservativePressure = cp_cfg))
                    finally
                        SPHExampleGPU.GPUDualDevice._DUAL_FORCE_SEGMENTED_CP_GRAPH[] = false
                    end
                    @test r4.configuration.execution.graph_capture_failures == 0
                    @test r4.configuration.execution.graph_batches > 0
                    @test r4.diagnostics.captured_graphs >= 4
                    @test maximum(norm.(p2.Position .- p4.Position)) < 1f-6
                    @test maximum(abs.(p2.Density .- p4.Density)) < 1f-4
                end
            end

            # Float64 strict IEEE-754 + ConsALE variable-mass (pmass) Dual-GPU CP parity
            c64 = SimulationConstants{Float64}(dx = 0.05, c₀ = 35.0, δᵩ = 0.1, CFL = 0.2)
            k64 = SPHKernelInstance{2, Float64}(WendlandC2(); dx = c64.dx)
            w64 = [SVector(ix * 0.05, iy * 0.05) for ix in -2:14 for iy in -2:8 if iy < 0 || ix < 0 || ix > 12]
            f64 = [SVector((ix + 0.5) * 0.05, (iy + 0.5) * 0.05) for ix in 0:11 for iy in 0:4]
            _mkcp64(sv) = ([SPHGeometry{2, Float64}(w64; Density = c64.ρ₀, GroupMarker = 1, Type = Fixed),
                            SPHGeometry{2, Float64}(f64; Density = hydrostatic_density(f64, c64), GroupMarker = 2, Type = Fluid)],
                           SimulationMetaData{2, Float64, NoShifting, NoKernelOutput, SalihBC, NoLog}(
                               SimulationName = "CPDual64", SaveLocation = sv, SimulationTime = 0.004, OutputTimes = 0.004,
                               VisualizeInParaview = false, OpenLogFile = false))
            cp64 = ConservativePressure(; iterations = 4, predictor_iterations = 4, bulk_viscosity = 0.15,
                apply_to_density = true, shifting_pressure_coeff = 0.002, shifting_mode = :conservative_ale,
                salih_consistent_operators = true)
            g64_1, m64_1 = _mkcp64(mktempdir()); g64_2, m64_2 = _mkcp64(mktempdir())
            _, p64_1 = _run_custom(g64_1, m64_1, c64, k64, ArtificialViscosity(α = 0.02), LinearDensityDiffusion(), SymplecticTimeStepping();
                kw_extra = (; SimConservativePressure = cp64))
            _, p64_2 = _run_custom(g64_2, m64_2, c64, k64, ArtificialViscosity(α = 0.02), LinearDensityDiffusion(), SymplecticTimeStepping();
                sim_dual = DualGPU(0, 0; cut = 0.3), kw_extra = (; SimConservativePressure = cp64))
            @test maximum(norm.(p64_1.Position .- p64_2.Position)) < 1e-10
            @test maximum(abs.(p64_1.Density .- p64_2.Density)) < 1e-6

            # RK4TimeStepping (SalihBC + Floating)
            dxf = 0.04
            cf = SimulationConstants{Float32}(dx = dxf, c₀ = 35.0, δᵩ = 0.1, CFL = 0.2)
            kf = SPHKernelInstance{2, Float32}(WendlandC2(); dx = cf.dx)
            wf = [SVector(ix * dxf, iy * dxf) for ix in -2:26 for iy in -2:14 if iy < 0 || ix < 0 || ix > 24]
            bf = [SVector(0.42 + ix * dxf, 0.24 + iy * dxf) for ix in 0:3 for iy in 0:3]
            ff = [SVector((ix + 0.5) * dxf, (iy + 0.5) * dxf) for ix in 0:23 for iy in 0:8
                  if !(0.38 <= (ix + 0.5) * dxf <= 0.60 && 0.20 <= (iy + 0.5) * dxf <= 0.42)]
            _mkrk(sv; BMode = SalihBC) = ([SPHGeometry{2, Float32}(wf; Density = cf.ρ₀, GroupMarker = 1, Type = Fixed),
                                           SPHGeometry{2, Float32}(bf; Density = cf.ρ₀, GroupMarker = 2, Type = Floating, Floating = FloatingDetails(RelativeWeight = 0.6)),
                                           SPHGeometry{2, Float32}(ff; Density = hydrostatic_density(ff, cf), GroupMarker = 3, Type = Fluid)],
                                          SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, BMode, NoLog}(
                                              SimulationName = "RK4Dual", SaveLocation = sv, SimulationTime = 0.015, OutputTimes = 0.015,
                                              VisualizeInParaview = false, OpenLogFile = false))
            g1, m1 = _mkrk(mktempdir()); g2, m2 = _mkrk(mktempdir())
            r1, p1 = _run_custom(g1, m1, cf, kf, Laminar(ν₀ = 1e-3), LinearDensityDiffusion(), RK4TimeStepping())
            r2, p2 = _run_custom(g2, m2, cf, kf, Laminar(ν₀ = 1e-3), LinearDensityDiffusion(), RK4TimeStepping(); sim_dual = DualGPU(0, 0; cut = 0.48))
            @test maximum(norm.(p1.Position .- p2.Position)) < 5f-5
            @test norm(r1.final_state.floating.center[1] - r2.final_state.floating.center[1]) < 5e-5

            # DualSPHysicsSymplectic (PeriodicBoundary + respect_stability_limits)
            dxp = 0.05
            cp = SimulationConstants{Float32}(dx = dxp, c₀ = 20.0, δᵩ = 0.1, CFL = 0.2, g = 0.0)
            kp = SPHKernelInstance{2, Float32}(WendlandC2(); dx = cp.dx)
            posp = [SVector((ix + 0.5) * dxp, (iy + 0.5) * dxp) for ix in 0:19 for iy in 0:11]
            velp = [SVector(Float32(0.4 * sin(2pi * p[2] / 0.6)), Float32(0.2 * cos(2pi * p[1] / 1.0))) for p in posp]
            per_ds = PeriodicBoundary{2}(1; min = 0.0, max = 1.0)
            _mkds(sv; use_graph = false) = ([SPHGeometry{2, Float32}(; Particles = particle_struct_array(posp, cp.ρ₀; Velocity = velp), GroupMarker = 1, Type = Fluid)],
                         SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                             SimulationName = "DSDual", SaveLocation = sv, SimulationTime = 0.012, OutputTimes = 0.012,
                             VisualizeInParaview = false, OpenLogFile = false, Periodicity = per_ds,
                             GPUDoublePosition = true, GPUBoundaryForces = false, GPULanesPerParticle = 1, GPUUseGraph = use_graph))
            ds_ts = DualSPHysicsSymplectic(; respect_stability_limits = true)
            g1, m1 = _mkds(mktempdir()); g2, m2 = _mkds(mktempdir()); g2g, m2g = _mkds(mktempdir(); use_graph = true)
            _, p1 = _run_custom(g1, m1, cp, kp, ArtificialViscosity(α = 0.05), FourtakasDensityDiffusion(), ds_ts)
            r2, p2 = _run_custom(g2, m2, cp, kp, ArtificialViscosity(α = 0.05), FourtakasDensityDiffusion(), ds_ts;
                sim_dual = DualGPU(0, 0; split_axis = :x))
            r2g, p2g = _run_custom(g2g, m2g, cp, kp, ArtificialViscosity(α = 0.05), FourtakasDensityDiffusion(), ds_ts;
                sim_dual = DualGPU(0, 0; split_axis = :x))
            @test maximum(norm.(p1.Position .- p2.Position)) < 5f-5
            @test hasproperty(r2.diagnostics, :timestep_criteria)
            @test r2g.diagnostics.dual_gpu.graph_instantiations >= 1
            @test r2g.diagnostics.step_state_readbacks < r2.diagnostics.step_state_readbacks
            @test maximum(norm.(p2.Position .- p2g.Position)) == 0.0
            @test maximum(abs.(p2.Density .- p2g.Density)) == 0.0

            # Upgraded ISPH: PeriodicBox{2} + StoreKernelOutput + pressure_incremental + diag, plus Floating
            pbox_i = PeriodicBox{2}((0.0, 0.0), (1.0, 0.6))
            _mkisph_p(sv) = ([SPHGeometry{2, Float32}(; Particles = particle_struct_array(posp, cp.ρ₀; Velocity = velp), GroupMarker = 1, Type = Fluid)],
                             SimulationMetaData{2, Float32, NoShifting, StoreKernelOutput, NoMDBC, NoLog}(
                                 SimulationName = "ISPHDual", SaveLocation = sv, SimulationTime = 0.012, OutputTimes = 0.012,
                                 VisualizeInParaview = false, OpenLogFile = false, Periodicity = pbox_i, GPUTimestepDiagnosticsEvery = 1))
            isph_inc = ISPHTimeStepping(; rtol = 1e-4, maxiter = 150, pressure_incremental = true, shifting_strength = 0.0)
            g1, m1 = _mkisph_p(mktempdir()); g2, m2 = _mkisph_p(mktempdir())
            _, p1 = _run_custom(g1, m1, cp, kp, Laminar(ν₀ = 1e-2), ZeroDensityDiffusion(), isph_inc)
            r2, p2 = _run_custom(g2, m2, cp, kp, Laminar(ν₀ = 1e-2), ZeroDensityDiffusion(), isph_inc;
                sim_dual = DualGPU(0, 0; split_axis = :x))
            @test maximum(norm.(p1.Position .- p2.Position)) < 5f-4
            @test maximum(abs.(p1.Kernel .- p2.Kernel)) < 5f-3
            @test hasproperty(r2.diagnostics, :pcg)
            @test r2.diagnostics.dual_gpu.graph_instantiations >= 1
            @test isfile(joinpath(m2.SaveLocation, "ISPHDual_Timestep.csv"))
            g3, m3 = _mkisph_p(mktempdir())
            _, p3 = _run_custom(g3, m3, cp, kp, Laminar(ν₀ = 1e-2), ZeroDensityDiffusion(), isph_inc;
                sim_dual = DualGPU(0, 0; split_axis = :x, zero_copy_stats = false))
            @test maximum(norm.(p2.Position .- p3.Position)) < 1f-6
            @test maximum(norm.(p2.Velocity .- p3.Velocity)) < 1f-5
            # Segmented per-rank CUDA Graph PCG (real 2-GPU dev0 != dev1 path forced on 1 GPU)
            g4, m4 = _mkisph_p(mktempdir())
            r4, p4 = begin
                SPHExampleGPU.GPUDualDevice._DUAL_ISPH_FORCE_SEGMENTED_GRAPH[] = true
                try
                    _run_custom(g4, m4, cp, kp, Laminar(ν₀ = 1e-2), ZeroDensityDiffusion(), isph_inc;
                        sim_dual = DualGPU(0, 0; split_axis = :x, transfer_mode = :host_staged))
                finally
                    SPHExampleGPU.GPUDualDevice._DUAL_ISPH_FORCE_SEGMENTED_GRAPH[] = false
                end
            end
            @test maximum(norm.(p2.Position .- p4.Position)) < 1f-6
            @test maximum(norm.(p2.Velocity .- p4.Velocity)) < 1f-5
            @test r4.diagnostics.dual_gpu.graph_instantiations >= 1
            @test r4.diagnostics.captured_graphs >= 1

            # ISPH Floating across cut (default :auto exercises rank-local 2-level MG + CUDA Graph PCG)
            isph_fl = ISPHTimeStepping(; free_surface = true, boundary_pressure_bc = :adami, rtol = 1e-3, maxiter = 150)
            g1, m1 = _mkrk(mktempdir(); BMode = NoMDBC); g2, m2 = _mkrk(mktempdir(); BMode = NoMDBC)
            r1, _ = _run_custom(g1, m1, cf, kf, Laminar(ν₀ = 1e-2), ZeroDensityDiffusion(), isph_fl)
            r2, p2_fl = _run_custom(g2, m2, cf, kf, Laminar(ν₀ = 1e-2), ZeroDensityDiffusion(), isph_fl; sim_dual = DualGPU(0, 0; cut = 0.48))
            @test norm(r1.final_state.floating.center[1] - r2.final_state.floating.center[1]) < 2e-3
            @test r2.diagnostics.dual_gpu.graph_instantiations >= 1
            isph_fl_j = ISPHTimeStepping(; free_surface = true, boundary_pressure_bc = :adami, preconditioner = :jacobi, rtol = 1e-3, maxiter = 150)
            g3, m3 = _mkrk(mktempdir(); BMode = NoMDBC)
            r3_fl, p3_fl = _run_custom(g3, m3, cf, kf, Laminar(ν₀ = 1e-2), ZeroDensityDiffusion(), isph_fl_j; sim_dual = DualGPU(0, 0; cut = 0.48))
            @test maximum(norm.(p2_fl.Position .- p3_fl.Position)) < 5f-4
            @test r2.diagnostics.pcg.total_iterations <= r3_fl.diagnostics.pcg.total_iterations

            # Exact-hit fixed_dt regression: SimulationTime == N * fixed_dt with GPUClipTimeStepToOutput = false
            # must terminate cleanly after N steps and 2 output frames (no infinite duplicate-frame loop).
            dt_exact = 0.00125
            t_exact = 5 * dt_exact
            isph_exact = ISPHTimeStepping(; free_surface = true, boundary_pressure_bc = :adami,
                fixed_dt = dt_exact, rtol = 1e-3, maxiter = 50, shifting_strength = 0.0)
            for sd in (nothing, DualGPU(0, 0; cut = 0.48))
                ge, me = _mkrk(mktempdir(); BMode = NoMDBC)
                me.SimulationTime = t_exact
                me.OutputTimes = t_exact
                me.GPUClipTimeStepToOutput = false
                re, _ = _run_custom(ge, me, cf, kf, Laminar(ν₀ = 1e-2), ZeroDensityDiffusion(), isph_exact; sim_dual = sd)
                @test re.performance.steps == 5
                @test re.diagnostics.output_frames == 2
            end

            # VariableResolution on DualGPU (:vr_coarse_fine_split + cross-GPU shadow builder)
            dx_c = 0.04; dx_f = 0.02
            cc = SimulationConstants{Float32}(dx = dx_c, c₀ = 35.0, δᵩ = 0.1, CFL = 0.2)
            kc = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(1.2 * dx_c))
            reg = VariableResolutionBox((0.2, 0.0), (0.6, 0.4); ratio = 2)
            wc = [SVector(ix * dx_c, iy * dx_c) for ix in -2:22 for iy in -2:12 if iy < 0 || ix < 0 || ix > 20]
            fc = [SVector((ix + 0.5) * dx_c, (iy + 0.5) * dx_c) for ix in 0:19 for iy in 0:7]
            wf_vr = [SVector(ix * dx_f, iy * dx_f) for ix in 0:30 for iy in -2:-1 if 0.1 <= ix * dx_f <= 0.7]
            ff_vr = [SVector((ix + 0.5) * dx_f, (iy + 0.5) * dx_f) for ix in 4:28 for iy in 0:15 if 0.1 <= (ix + 0.5) * dx_f <= 0.7 && 0.0 <= (iy + 0.5) * dx_f <= 0.35]
            gc_vr = [SPHGeometry{2, Float32}(wc; Density = cc.ρ₀, GroupMarker = 1, Type = Fixed),
                     SPHGeometry{2, Float32}(fc; Density = hydrostatic_density(fc, cc), GroupMarker = 2, Type = Fluid)]
            gf_vr = [SPHGeometry{2, Float32}(wf_vr; Density = cc.ρ₀, GroupMarker = 1, Type = Fixed),
                     SPHGeometry{2, Float32}(ff_vr; Density = hydrostatic_density(ff_vr, cc), GroupMarker = 2, Type = Fluid)]
            vrc = VariableResolutionConfig(reg; fine_geometry = gf_vr)
            m_vr = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "VRDual", SaveLocation = mktempdir(), SimulationTime = 0.01, OutputTimes = 0.01,
                VisualizeInParaview = false, OpenLogFile = false, VariableResolution = vrc)
            r_vr, _ = _run_custom(gc_vr, m_vr, cc, kc, ArtificialViscosity(α = 0.05), LinearDensityDiffusion(), SymplecticTimeStepping();
                sim_dual = DualGPU(0, 0))
            @test r_vr.final_state.complete
            @test r_vr.diagnostics.dual_gpu.mode === :vr_coarse_fine_split
            iface = (; pos = ff_vr[1:8], vel = fill(SVector{2, Float32}(0, 0), 8), rho = fill(1000f0, 8),
                       typ = fill(Fluid, 8), id = collect(Int64, 1:8), grp = fill(UInt64(2), 8),
                       constants = cc, kernel = kc, fine = true)
            sh = SPHExampleGPU.VariableResolution._vr_build_shadow_source(iface, SVector(0.0, 0.0), Float64, Float32, 4, true)
            @test sh !== nothing && length(sh.particles) == 8

            # Device-compacted DualVRExchangeWorkspace: growth, steady-state reuse, exact parity vs direct exchange, and cleanup
            VRmod = SPHExampleGPU.VariableResolution
            cf_vr, kf_vr = VRmod.fine_resolution_parameters(vrc, cc, kc)
            lim_vr = VRmod.resolution_limits(reg, Float64(kc.h), Float64(kf_vr.h))
            c_orig = SVector(0.05, -0.02)
            f_orig = SVector(0.20, 0.0)
            function _make_vr_pair()
                dc = VRmod.make_resolution_domain(gc_vr, cc, kc, lim_vr, false, 1024;
                    resident = false, standard = false, pairwise_timestep = false,
                    shifting = false, boundary_mode = NoMDBC(), x_reach = 4, partitioned = true,
                    pack_vel_rho = false, position_type = Float64, origin = c_orig, compact = false)
                df = VRmod.make_resolution_domain(gf_vr, cf_vr, kf_vr, lim_vr, true, 1024;
                    resident = false, standard = false, pairwise_timestep = false,
                    shifting = false, boundary_mode = NoMDBC(), x_reach = 4, partitioned = true,
                    pack_vel_rho = false, position_type = Float64, origin = f_orig, compact = false)
                VRmod.retire_particles!(dc, lim_vr); VRmod.rebuild_domain!(dc)
                VRmod.retire_particles!(df, lim_vr); VRmod.rebuild_domain!(df)
                return dc, df
            end
            dc_ref, df_ref = _make_vr_pair()
            VRmod._dual_vr_exchange_and_transfer!(dc_ref, df_ref, CUDA.device(), CUDA.device(), true,
                lim_vr, 0.0, Val(2), Float64, Float32, 4, true)
            pc_ref = sortperm(Array(dc_ref.particles.ID))
            pf_ref = sortperm(Array(df_ref.particles.ID))
            ref_c_rho = Array(dc_ref.particles.Density)[pc_ref]
            ref_c_vel = Array(dc_ref.particles.Velocity)[pc_ref]
            ref_f_rho = Array(df_ref.particles.Density)[pf_ref]
            ref_f_vel = Array(df_ref.particles.Velocity)[pf_ref]

            for tmode in (:host_staged, :p2p)
                dc_s, df_s = _make_vr_pair()
                ws_ex = VRmod.DualVRExchangeWorkspace{2, Float32, Float64}(CUDA.device(), CUDA.device(), tmode;
                    initial_cap = 16, x_reach = 4, partitioned = true)
                try
                    cl_c2f = ws_ex.c2f.cells
                    cl_f2c = ws_ex.f2c.cells
                    VRmod._dual_vr_exchange_and_transfer!(dc_s, df_s, CUDA.device(), CUDA.device(), false,
                        lim_vr, 0.0, Val(2), Float64, Float32, 4, true; exchange_ws = ws_ex)
                    @test ws_ex.c2f.peak_count > 0 && ws_ex.f2c.peak_count > 0
                    pc_s = sortperm(Array(dc_s.particles.ID))
                    pf_s = sortperm(Array(df_s.particles.ID))
                    @test maximum(abs.(Array(dc_s.particles.Density)[pc_s] .- ref_c_rho)) <= 1f-4
                    @test maximum(norm.(Array(dc_s.particles.Velocity)[pc_s] .- ref_c_vel)) < 1f-5
                    @test maximum(abs.(Array(df_s.particles.Density)[pf_s] .- ref_f_rho)) <= 1f-4
                    @test maximum(norm.(Array(df_s.particles.Velocity)[pf_s] .- ref_f_vel)) < 1f-5

                    # Steady-state reuse: second exchange must not grow buffers and must reuse the same CellListWorkspace
                    g_before = ws_ex.c2f.growths + ws_ex.f2c.growths
                    rb_before = cl_c2f.nrebuilds + cl_f2c.nrebuilds
                    VRmod._dual_vr_exchange_and_transfer!(dc_s, df_s, CUDA.device(), CUDA.device(), false,
                        lim_vr, 0.0, Val(2), Float64, Float32, 4, true; exchange_ws = ws_ex)
                    @test ws_ex.c2f.growths + ws_ex.f2c.growths == g_before
                    @test ws_ex.c2f.cells === cl_c2f && ws_ex.f2c.cells === cl_f2c
                    @test cl_c2f.nrebuilds + cl_f2c.nrebuilds == rb_before + 2
                    # Empty shadow count returns nothing cleanly
                    @test VRmod._vr_transfer_and_build_shadow!(ws_ex.c2f, 0, kc, cc, false, f_orig) === nothing
                finally
                    VRmod.free_dual_vr_exchange!(ws_ex)
                end
                @test ws_ex.c2f.host_stage.capacity == 0 && ws_ex.f2c.host_stage.capacity == 0
            end
        end
    end

    @testset "Throughput levers: zero-copy stats, relaxed dt sync, contiguous interior & cuGraphExecUpdate" begin
        # Config defaults & validation
        c_def = DualGPUConfig()
        @test c_def.halo_skin_factor == 1.5
        @test c_def.dt_sync_every == 1
        @test c_def.dt_sync_margin == 0.95
        @test c_def.zero_copy_stats == true
        @test_throws ArgumentError DualGPUConfig(dt_sync_every = 0)
        @test_throws ArgumentError DualGPUConfig(dt_sync_margin = 0.4)
        @test_throws ArgumentError DualGPUConfig(dt_sync_margin = 1.1)

        # Enhanced PCIe unidirectional + 24B stats round-trip link diagnostic
        link = benchmark_dual_gpu_link(; devices = (0, 0), bytes = 1024^2, rounds = 2)
        @test all(isfinite, link.unidirectional_h2d_gb_s) && all(>(0), link.unidirectional_h2d_gb_s)
        @test all(isfinite, link.unidirectional_d2h_gb_s) && all(>(0), link.unidirectional_d2h_gb_s)
        @test isfinite(link.host_staged_stats_latency_us) && link.host_staged_stats_latency_us > 0
        if all(link.can_map_host_memory)
            @test isfinite(link.mapped_stats_latency_us) && link.mapped_stats_latency_us > 0
        end

        # 2D :x (SplitXCellGrid) & :y (CellGrid) with unified kernel (GPUBoundaryForces = false) + multi-rebuild cuGraphExecUpdate
        r2_ref, p2_ref, _ = _dual_run_case(_make_2d_dambreak_generated, Float32;
            simtime = 0.14, output_each = 0.07,
            GPURadialInteractions = true, GPUFusePredictor = true, GPUFuseCorrector = true,
            GPUUseGraph = true, GPUBoundaryForces = false,
            GPUCellSubdivision = 2, GPUXCellSubdivision = 4, GPUSphericalRowClip = true, GPUPackVelRho = true)

        r2_zc, p2_zc, _ = _dual_run_case(_make_2d_dambreak_generated, Float32;
            simtime = 0.14, output_each = 0.07,
            GPURadialInteractions = true, GPUFusePredictor = true, GPUFuseCorrector = true,
            GPUUseGraph = true, GPUBoundaryForces = false,
            GPUCellSubdivision = 2, GPUXCellSubdivision = 4, GPUSphericalRowClip = true, GPUPackVelRho = true,
            sim_dual = DualGPU(0, 0; split_axis = :x, transfer_mode = :host_staged, zero_copy_stats = true))
        r2_nozc, p2_nozc, _ = _dual_run_case(_make_2d_dambreak_generated, Float32;
            simtime = 0.14, output_each = 0.07,
            GPURadialInteractions = true, GPUFusePredictor = true, GPUFuseCorrector = true,
            GPUUseGraph = true, GPUBoundaryForces = false,
            GPUCellSubdivision = 2, GPUXCellSubdivision = 4, GPUSphericalRowClip = true, GPUPackVelRho = true,
            sim_dual = DualGPU(0, 0; split_axis = :x, transfer_mode = :host_staged, zero_copy_stats = false))

        @test r2_zc.diagnostics.dual_gpu.contiguous_interior == (true, true)
        @test r2_zc.diagnostics.dual_gpu.zero_copy_stats == all(link.can_map_host_memory)
        @test r2_nozc.diagnostics.dual_gpu.zero_copy_stats == false
        @test r2_zc.diagnostics.dual_gpu.graph_updates > 0
        @test r2_zc.configuration.execution.graph_updates == r2_zc.diagnostics.dual_gpu.graph_updates
        @test r2_zc.configuration.execution.graph_capture_failures == 0
        @test maximum(norm.(p2_ref.Position .- p2_zc.Position)) < 5f-4
        @test maximum(abs.(p2_ref.Density .- p2_zc.Density)) < 5f-1
        # Zero-copy mapped stats matches host-staged DMA bit-for-bit!
        @test p2_zc.Position == p2_nozc.Position
        @test p2_zc.Density == p2_nozc.Density

        # Relaxed dt_sync_every = 4 with conservative dt_sync_margin = 0.95 across output & rebuild boundaries
        r2_rel, p2_rel, _ = _dual_run_case(_make_2d_dambreak_generated, Float32;
            simtime = 0.14, output_each = 0.07,
            GPURadialInteractions = true, GPUFusePredictor = true, GPUFuseCorrector = true,
            GPUUseGraph = true, GPUBoundaryForces = false,
            GPUCellSubdivision = 2, GPUXCellSubdivision = 4, GPUSphericalRowClip = true, GPUPackVelRho = true,
            sim_dual = DualGPU(0, 0; split_axis = :x, transfer_mode = :host_staged,
                dt_sync_every = 4, dt_sync_margin = 0.95))
        @test r2_rel.final_state.complete
        @test r2_rel.diagnostics.dual_gpu.dt_sync_every == 4
        @test r2_rel.diagnostics.dual_gpu.graph_updates > 0
        @test r2_rel.configuration.execution.graph_capture_failures == 0
        @test maximum(norm.(p2_ref.Position .- p2_rel.Position)) < 2f-3
        @test maximum(abs.(p2_ref.Density .- p2_rel.Density)) < 1.5f0

        # 3D contiguous interior across :y (YMajorCellGrid), :x (SplitXCellGrid), :z (CellGrid) & GPUSparseGrid
        r3_ref, p3_ref, _ = _dual_run_case(dambreak_3d, Float32;
            simtime = 0.02, output_each = 0.02,
            GPURadialInteractions = true, GPUFusePredictor = true, GPUFuseCorrector = true,
            GPUUseGraph = true, GPUBoundaryForces = false,
            GPUCellSubdivision = 2, GPUXCellSubdivision = 4, GPUSphericalRowClip = true, GPUPackVelRho = true)
        for (ax, sp) in ((:y, false), (:x, false), (:z, false), (:x, true))
            r3, p3, _ = _dual_run_case(dambreak_3d, Float32;
                simtime = 0.02, output_each = 0.02,
                GPURadialInteractions = true, GPUFusePredictor = true, GPUFuseCorrector = true,
                GPUUseGraph = true, GPUBoundaryForces = false,
                GPUCellSubdivision = 2, GPUXCellSubdivision = 4, GPUSphericalRowClip = true, GPUPackVelRho = true,
                GPUSparseGrid = sp,
                sim_dual = DualGPU(0, 0; split_axis = ax, transfer_mode = :host_staged))
            @test r3.final_state.complete
            @test r3.diagnostics.dual_gpu.contiguous_interior == (true, true)
            @test r3.configuration.execution.graph_capture_failures == 0
            @test p3_ref.ID == p3.ID
            @test maximum(norm.(p3_ref.Position .- p3.Position)) < 5f-5
            @test maximum(abs.(p3_ref.Density .- p3.Density)) < 1f-1
        end
    end

    if length(CUDA.devices()) >= 2
        @testset "Real Dual-GPU hardware (devices = (0, 1))" begin
            link_hw = benchmark_dual_gpu_link(; devices = (0, 1), bytes = 4 * 1024^2, rounds = 3)
            @test !link_hw.same_device
            @test link_hw.devices == (0, 1)
            @test isfinite(link_hw.bidirectional_host_staged_gb_s)
            @test all(isfinite, link_hw.unidirectional_h2d_gb_s)
            @test all(isfinite, link_hw.unidirectional_d2h_gb_s)

            res1, p1, _ = _dual_run_case(dambreak_3d, Float32;
                simtime = 0.02, output_each = 0.02,
                GPURadialInteractions = true, GPUFusePredictor = true, GPUFuseCorrector = true,
                GPUUseGraph = true, GPUCellSubdivision = 2, GPUXCellSubdivision = 4,
                GPUSphericalRowClip = true, GPUPackVelRho = true)
            for tmode in (:auto, :host_staged)
                res2, p2, _ = _dual_run_case(dambreak_3d, Float32;
                    simtime = 0.02, output_each = 0.02,
                    GPURadialInteractions = true, GPUFusePredictor = true, GPUFuseCorrector = true,
                    GPUUseGraph = true, GPUCellSubdivision = 2, GPUXCellSubdivision = 4,
                    GPUSphericalRowClip = true, GPUPackVelRho = true,
                    sim_dual = DualGPUConfig(devices = nothing, transfer_mode = tmode))
                @test res2.diagnostics.dual_gpu.devices == (0, 1)
                @test !res2.diagnostics.dual_gpu.same_device
                @test res2.diagnostics.dual_gpu.contiguous_interior == (true, true)
                @test res2.configuration.effective.fuse_predictor == true
                @test res2.configuration.effective.fuse_corrector == true
                @test res2.configuration.effective.use_graph == true
                @test res2.configuration.execution.graph_batches > 0
                @test res2.configuration.execution.graph_capture_failures == 0
                @test p1.ID == p2.ID
                @test maximum(norm.(p1.Position .- p2.Position)) < 5f-5
                @test maximum(abs.(p1.Density .- p2.Density)) < 1f-1
            end
        end
    end
end
