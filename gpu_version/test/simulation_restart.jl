using Test
using SPHExampleGPU
using CUDA
using StaticArrays
using LinearAlgebra
using SPHExampleGPU.ProduceHDFVTK.HDF5: h5open

function _build_restart_dambreak_case(save_dir::AbstractString;
    T::Type = Float32,
    sim_time::Float64 = 0.08,
    output_each::Float64 = 0.02,
    dx_val = 0.02,
    rho0_val = 1000.0,
    visc_alpha = 0.01,
    kernel = WendlandC2,
    diffusion = LinearDensityDiffusion(),
    time_stepping = SymplecticTimeStepping(),
    clip_to_output::Bool = true,
)
    dx = T(dx_val)
    SimConstants = SimulationConstants{T}(2; ρ₀ = T(rho0_val), dx = dx, c₀ = T(20.0))
    SimKernel = SPHKernelInstance{2, T}(kernel === CubicSpline ? CubicSpline{T}() : kernel(); h = T(1.2) * dx)
    SimMetaData = SimulationMetaData{2, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
        SimulationName = "RestartDamBreak2D",
        SaveLocation = String(save_dir),
        SimulationTime = sim_time,
        OutputEach = output_each,
        VisualizeInParaview = false,
        OpenLogFile = false,
        GPUClipTimeStepToOutput = clip_to_output,
        GPUAsyncOutput = false,
    )

    # Small 2D dam-break tank with fluid column and fixed walls
    wall_pts = SVector{2, T}[]
    for x in 0.0:dx_val:0.60, y in 0.0:dx_val:0.04
        push!(wall_pts, SVector{2, T}(x, y))
    end
    for x in (0.0, dx_val, 0.56, 0.56 + dx_val), y in (0.04 + dx_val):dx_val:0.40
        push!(wall_pts, SVector{2, T}(x, y))
    end
    fluid_pts = SVector{2, T}[]
    for x in 0.06:dx_val:0.24, y in 0.06:dx_val:0.24
        push!(fluid_pts, SVector{2, T}(x, y))
    end

    SimGeometry = SPHGeometry{2, T}[
        SPHGeometry{2, T}(;
            Particles = particle_struct_array(wall_pts, SimConstants.ρ₀),
            Type = Fixed,
            GroupMarker = 1,
        ),
        SPHGeometry{2, T}(;
            Particles = particle_struct_array(fluid_pts, SimConstants.ρ₀),
            Type = Fluid,
            GroupMarker = 2,
        ),
    ]
    SimParticles = AllocateDataStructures(SimGeometry, SimMetaData)
    SimLogger = SimulationLogger(String(save_dir))
    return (;
        SimGeometry,
        SimMetaData,
        SimConstants,
        SimKernel,
        SimLogger,
        SimParticles,
        SimViscosity = ArtificialViscosity(; α = T(visc_alpha)),
        SimDensityDiffusion = diffusion,
        SimTimeStepping = time_stepping,
    )
end

function _compare_particles_by_id(p1, p2)
    @test length(p1) == length(p2)
    idx2 = Dict{Int, Int}()
    for (j, id) in enumerate(p2.ID)
        idx2[Int(id)] = j
    end
    max_pos_diff = 0.0
    max_vel_diff = 0.0
    max_rho_diff = 0.0
    for (i, id) in enumerate(p1.ID)
        j = idx2[Int(id)]
        @test p1.Type[i] == p2.Type[j]
        @test p1.GroupMarker[i] == p2.GroupMarker[j]
        max_pos_diff = max(max_pos_diff, norm(Float64.(p1.Position[i]) - Float64.(p2.Position[j])))
        max_vel_diff = max(max_vel_diff, norm(Float64.(p1.Velocity[i]) - Float64.(p2.Velocity[j])))
        max_rho_diff = max(max_rho_diff, abs(Float64(p1.Density[i]) - Float64(p2.Density[j])))
    end
    return (; max_pos_diff, max_vel_diff, max_rho_diff)
end

function _build_restart_isph_case(save_dir::AbstractString;
    T::Type = Float32,
    sim_time::Float64 = 0.04,
    output_each::Float64 = 0.02,
    fixed_dt::Float64 = 0.002,
    maxiter::Int = 200,
    rtol::Float64 = 1e-4,
    output_vars::Vector{String} = ["Density", "Pressure", "Velocity", "ID", "Type", "GroupMarker"],
    preallocate_pressure::Bool = true,
)
    dx = 0.05
    h = 1.5 * dx
    nx, ny = 10, 8
    walls = SVector{2, Float64}[]
    fluid = SVector{2, Float64}[]
    for j in -3:(ny + 3), i in -3:(nx + 2)
        p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
        if j < 0 || i < 0 || i >= nx
            j <= ny + 1 && push!(walls, p)
        elseif j < ny
            push!(fluid, p)
        end
    end
    SimGeometry = SPHGeometry{2, T}[
        SPHGeometry{2, T}(fluid; Density = T(1000.0), GroupMarker = 1, Type = Fluid),
        SPHGeometry{2, T}(walls; Density = T(1000.0), GroupMarker = 2, Type = Fixed),
    ]
    scheme = ISPHTimeStepping(
        rtol = rtol,
        maxiter = maxiter,
        free_surface = true,
        free_surface_threshold = 0.75,
        density_invariant = false,
        boundary_pressure_bc = :adami,
        shifting_strength = 0.0,
        fixed_dt = fixed_dt,
    )
    meta_kwargs = (
        SimulationName = "RestartISPH2D",
        SaveLocation = String(save_dir),
        SimulationTime = sim_time,
        OutputEach = output_each,
        OutputVariables = copy(output_vars),
        ExportSingleVTKHDF = true,
        VisualizeInParaview = false,
        OpenLogFile = false,
        GPUClipTimeStepToOutput = true,
        GPUAsyncOutput = false,
    )
    SimMetaData = if preallocate_pressure
        SimulationMetaData{2, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(; meta_kwargs..., TimeSteppingMode = scheme)
    else
        SimulationMetaData{2, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(; meta_kwargs...)
    end
    SimConstants = SimulationConstants{T}(2; dx = T(dx), ρ₀ = T(1000.0), g = T(9.81), c₀ = T(10.0))
    SimKernel = SPHKernelInstance{2, T}(WendlandC2(); h = T(h))
    SimParticles = AllocateDataStructures(SimGeometry, SimMetaData)
    SimLogger = SimulationLogger(String(save_dir))
    return (;
        SimGeometry,
        SimMetaData,
        SimConstants,
        SimKernel,
        SimLogger,
        SimParticles,
        SimViscosity = Laminar(ν₀ = T(0.01)),
        SimDensityDiffusion = ZeroDensityDiffusion(),
        SimTimeStepping = scheme,
    )
end

function _compare_isph_particles_by_id(p1, p2)
    base = _compare_particles_by_id(p1, p2)
    idx2 = Dict{Int, Int}(Int(id) => j for (j, id) in enumerate(p2.ID))
    max_p_diff = 0.0
    for (i, id) in enumerate(p1.ID)
        j = idx2[Int(id)]
        max_p_diff = max(max_p_diff, abs(Float64(p1.Pressure[i]) - Float64(p2.Pressure[j])))
    end
    return merge(base, (; max_p_diff))
end

function _read_vtkhdf_frame_pressure(vtk_path::AbstractString, step::Int)
    return h5open(String(vtk_path), "r") do f
        root = haskey(f, "VTKHDF/Particles") ? f["VTKHDF/Particles"] : f["VTKHDF"]
        npts = Int(read(root["NumberOfPoints"])[step])
        off = Int(read(root["Steps/PointOffsets"])[step])
        return read(root["PointData/Pressure"])[(off + 1):(off + npts)]
    end
end

function _build_floating_restart_case(dir, D, end_time)
    T = Float32
    dx = T(0.05)
    constants = SimulationConstants{T}(D; dx, c₀ = T(20))
    center = SVector{D, Float64}(ntuple(d -> 10.0 + d, D))
    points = [center + SVector{D, Float64}(ntuple(d -> ((i >> (d - 1)) & 1) * d * dx, D))
        for i in 0:(2^D - 1)]
    constraints = FloatingConstraints{D, T}(PrescribedOmega = D == 2 ? (0.7,) : (0.3, 0.4, 0.5))
    geometry = [
        SPHGeometry{D, T}(points; Density = constants.ρ₀, Type = Floating, GroupMarker = 1,
            Floating = FloatingDetails{T}(RelativeWeight = one(T), Constraints = constraints)),
        SPHGeometry{D, T}([center .+ 0.5]; Density = constants.ρ₀, Type = Fluid, GroupMarker = 2),
    ]
    meta = SimulationMetaData{D, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
        SimulationName = "FloatingRestart", SaveLocation = dir, SimulationTime = end_time,
        OutputEach = 0.01, GPUClipTimeStepToOutput = true, GPUAsyncOutput = false, GPUUseGraph = false,
        VisualizeInParaview = false, OpenLogFile = false,
    )
    return (;
        SimGeometry = geometry, SimMetaData = meta, SimConstants = constants,
        SimKernel = SPHKernelInstance{D, T}(WendlandC2(); h = T(1.2) * dx),
        SimLogger = SimulationLogger(dir), SimParticles = AllocateDataStructures(geometry, meta),
        SimViscosity = Laminar(), SimDensityDiffusion = ZeroDensityDiffusion(),
        SimTimeStepping = SymplecticTimeStepping(),
    )
end

@testset "Floating-body restart" begin
    if CUDA.functional()
        @testset "Translated and rotated $D-D body" for D in (2, 3)
            mktempdir() do dir
                build(name, end_time) = _build_floating_restart_case(mkdir(joinpath(dir, name)), D, end_time)
                reference = RunSimulation(; build("reference", 0.02)...)
                first_leg = build("first_leg", 0.01)
                split = RunSimulation(; first_leg...)
                (; SimMetaData, SimConstants, SimKernel, SimViscosity, SimDensityDiffusion, SimTimeStepping) = first_leg
                checkpoint = capture_restart_checkpoint(split;
                    SimMetaData, SimConstants, SimKernel, SimViscosity, SimDensityDiffusion, SimTimeStepping)
                @test only(checkpoint.floating.velocity)[D] < -0.05
                pose = D == 2 ? :angle : :orientation
                @test abs(D == 2 ? only(checkpoint.floating.angle) : norm(only(checkpoint.floating.orientation)[2:4])) > 1e-3
                path = save_restart_checkpoint(joinpath(dir, "checkpoint.h5"), checkpoint)
                loaded = load_restart_checkpoint(path)
                for (field, values) in pairs(checkpoint.floating)
                    @test getproperty(loaded.floating, field) == values
                end

                for (name, source) in (("memory", checkpoint), ("disk", path))
                    resumed = RunSimulation(; build(name, 0.02)..., SimRestart = source)
                    @test resumed.termination_reason == :completed
                    @test resumed.final_state.time ≈ reference.final_state.time
                    for field in (:center, :velocity, :omega, pose)
                        @test only(getproperty(resumed.final_state.floating, field)) ≈
                            only(getproperty(reference.final_state.floating, field)) atol = 2e-6
                    end
                    diffs = _compare_particles_by_id(resumed.final_state.particles, reference.final_state.particles)
                    @test diffs.max_pos_diff < 2e-6
                    @test diffs.max_vel_diff < 2e-6
                end

                if D == 2
                    particles_only = capture_restart_checkpoint(;
                        SimParticles = split.final_state.particles,
                        SimMetaData, SimConstants, SimKernel, SimViscosity, SimDensityDiffusion, SimTimeStepping)
                    invalid_case = build("missing_state", 0.02)
                    try
                        @test_throws ArgumentError RunSimulation(; invalid_case..., SimRestart = particles_only)
                    finally
                        close(invalid_case.SimLogger.LoggerIo)
                    end
                end
            end
        end
    else
        @warn "Skipping floating-body restart tests because CUDA is not functional."
    end
end

@testset "Simulation restart" begin
    if !CUDA.functional()
        @warn "Skipping GPU simulation restart tests because CUDA is not functional."
    else
        @testset "Restart from arbitrary mid-run time-step matches uninterrupted run" begin
            t_end = 0.08
            t_split = 0.037 # Arbitrary non-output-aligned time-step

            # 1. Uninterrupted reference run: 0 -> t_end
            dir_ref = mktempdir()
            ref_case = _build_restart_dambreak_case(dir_ref; sim_time = t_end, output_each = 0.02)
            res_ref = RunSimulation(; ref_case...)
            @test res_ref.termination_reason == :completed
            @test isapprox(res_ref.final_state.time, t_end; atol = 1e-6)

            # 2. First leg: 0 -> t_split, save checkpoint to disk
            dir_part1 = mktempdir()
            part1_case = _build_restart_dambreak_case(dir_part1; sim_time = t_split, output_each = 0.02)
            res_part1 = RunSimulation(; part1_case...)
            @test res_part1.termination_reason == :completed
            @test isapprox(res_part1.final_state.time, t_split; atol = 1e-6)

            ckpt = capture_restart_checkpoint(res_part1;
                SimMetaData = part1_case.SimMetaData,
                SimConstants = part1_case.SimConstants,
                SimKernel = part1_case.SimKernel,
                SimViscosity = part1_case.SimViscosity,
                SimDensityDiffusion = part1_case.SimDensityDiffusion,
                SimTimeStepping = part1_case.SimTimeStepping,
            )
            ckpt_path = joinpath(dir_part1, "checkpoint.h5")
            save_restart_checkpoint(ckpt_path, ckpt)
            @test isfile(ckpt_path)

            # 3. Second leg: restart from checkpoint file (t_split -> t_end)
            dir_part2 = mktempdir()
            part2_case = _build_restart_dambreak_case(dir_part2; sim_time = t_end, output_each = 0.02)
            res_part2 = RunSimulation(; part2_case..., SimRestart = ckpt_path)
            @test res_part2.termination_reason == :completed
            @test isapprox(res_part2.final_state.time, t_end; atol = 1e-6)
            @test res_part2.final_state.iteration > res_part1.final_state.iteration

            # Compare uninterrupted vs restarted particle states
            diffs = _compare_particles_by_id(res_ref.final_state.particles, res_part2.final_state.particles)
            dx = Float64(ref_case.SimConstants.dx)
            @test diffs.max_pos_diff < 1e-3 * dx
            @test diffs.max_vel_diff < 5e-3
            @test diffs.max_rho_diff < 0.5
        end

        @testset "Restart from any saved VTKHDF frame matches uninterrupted run" begin
            t_end = 0.08
            dir_ref = mktempdir()
            ref_case = _build_restart_dambreak_case(dir_ref; sim_time = t_end, output_each = 0.02)
            res_ref = RunSimulation(; ref_case...)

            vtk_path = joinpath(dir_ref, "RestartDamBreak2D.vtkhdf")
            @test isfile(vtk_path)

            # Restart from frame 3 (t = 0.04)
            ckpt_vtk = load_restart_checkpoint(vtk_path; step = 3)
            @test isapprox(ckpt_vtk.time, 0.04; atol = 1e-5)

            dir_restart = mktempdir()
            restart_case = _build_restart_dambreak_case(dir_restart; sim_time = t_end, output_each = 0.02)
            res_restart = RunSimulation(; restart_case..., SimRestart = ckpt_vtk)
            @test res_restart.termination_reason == :completed
            @test isapprox(res_restart.final_state.time, t_end; atol = 1e-6)
            @test !hasproperty(res_restart.final_state.particles, :Pressure)

            diffs = _compare_particles_by_id(res_ref.final_state.particles, res_restart.final_state.particles)
            dx = Float64(ref_case.SimConstants.dx)
            @test diffs.max_pos_diff < 1e-3 * dx
            @test diffs.max_vel_diff < 5e-3
            @test diffs.max_rho_diff < 0.5
        end

        @testset "Base parameter mismatch validation" begin
            dir1 = mktempdir()
            c1 = _build_restart_dambreak_case(dir1; sim_time = 0.02, output_each = 0.02)
            res1 = RunSimulation(; c1...)
            ckpt = capture_restart_checkpoint(res1;
                SimMetaData = c1.SimMetaData,
                SimConstants = c1.SimConstants,
                SimKernel = c1.SimKernel,
                SimViscosity = c1.SimViscosity,
                SimDensityDiffusion = c1.SimDensityDiffusion,
                SimTimeStepping = c1.SimTimeStepping,
            )

            # Different reference density
            c_rho = _build_restart_dambreak_case(mktempdir(); sim_time = 0.04, rho0_val = 1025.0)
            @test_throws ArgumentError RunSimulation(; c_rho..., SimRestart = ckpt)

            # Different viscosity parameter
            c_visc = _build_restart_dambreak_case(mktempdir(); sim_time = 0.04, visc_alpha = 0.05)
            @test_throws ArgumentError RunSimulation(; c_visc..., SimRestart = ckpt)

            # Different kernel
            c_kern = _build_restart_dambreak_case(mktempdir(); sim_time = 0.04, kernel = CubicSpline)
            @test_throws ArgumentError RunSimulation(; c_kern..., SimRestart = ckpt)

            # Different density diffusion
            c_diff = _build_restart_dambreak_case(mktempdir(); sim_time = 0.04, diffusion = ZeroDensityDiffusion())
            @test_throws ArgumentError RunSimulation(; c_diff..., SimRestart = ckpt)

            # Different time stepping
            c_ts = _build_restart_dambreak_case(mktempdir(); sim_time = 0.04, time_stepping = SingleNeighborTimeStepping())
            @test_throws ArgumentError RunSimulation(; c_ts..., SimRestart = ckpt)

            # SimulationTime < checkpoint.time
            c_time = _build_restart_dambreak_case(mktempdir(); sim_time = 0.01)
            @test_throws ArgumentError RunSimulation(; c_time..., SimRestart = ckpt)
        end

        @testset "ISPH restart warm-starts Pressure from VTKHDF and HDF5 checkpoints" begin
            t_end = 0.04
            t_split = 0.02

            # 1. Uninterrupted ISPH reference run: 0 -> t_end
            dir_ref = mktempdir()
            ref_case = _build_restart_isph_case(dir_ref; sim_time = t_end, output_each = t_split)
            res_ref = RunSimulation(; ref_case...)
            @test res_ref.termination_reason == :completed
            @test isapprox(res_ref.final_state.time, t_end; atol = 1e-6)

            vtk_path = joinpath(dir_ref, "RestartISPH2D.vtkhdf")
            @test isfile(vtk_path)

            # 2. Load VTKHDF frame 2 (t = 0.02) and verify PointData/Pressure is reloaded
            ckpt_vtk = load_restart_checkpoint(vtk_path; step = 2)
            @test isapprox(ckpt_vtk.time, t_split; atol = 1e-5)
            @test hasproperty(ckpt_vtk.particles, :Pressure)
            raw_p_frame2 = _read_vtkhdf_frame_pressure(vtk_path, 2)
            @test any(!iszero, raw_p_frame2)
            @test ckpt_vtk.particles.Pressure == raw_p_frame2

            # 3. Restart from VTKHDF even when SimParticles did not preallocate :Pressure
            dir_vtk_restart = mktempdir()
            vtk_case = _build_restart_isph_case(dir_vtk_restart; sim_time = t_end, output_each = t_split,
                preallocate_pressure = false)
            @test !hasproperty(vtk_case.SimParticles, :Pressure)
            res_vtk = RunSimulation(; vtk_case..., SimRestart = ckpt_vtk)
            @test res_vtk.termination_reason == :completed
            @test isapprox(res_vtk.final_state.time, t_end; atol = 1e-6)
            @test hasproperty(res_vtk.final_state.particles, :Pressure)

            # Initial output frame of restarted run must preserve restored Pressure (not zero)
            restart_vtk_path = joinpath(dir_vtk_restart, "RestartISPH2D.vtkhdf")
            @test _read_vtkhdf_frame_pressure(restart_vtk_path, 1) == raw_p_frame2

            diffs_vtk = _compare_isph_particles_by_id(res_ref.final_state.particles, res_vtk.final_state.particles)
            dx = Float64(ref_case.SimConstants.dx)
            @test diffs_vtk.max_pos_diff < 1e-3 * dx
            @test diffs_vtk.max_vel_diff < 5e-3
            @test diffs_vtk.max_p_diff < 50.0

            # 4. Direct proof that step 1 warm-starts PCG (fewer iterations than cold Pressure = 0)
            function _one_step_pcg_iters(use_warm_pressure::Bool)
                c = _build_restart_isph_case(mktempdir(); sim_time = 0.022, output_each = 0.022)
                prepare_restart!(c.SimParticles, c.SimMetaData, ckpt_vtk;
                    SimConstants = c.SimConstants, SimKernel = c.SimKernel,
                    SimViscosity = c.SimViscosity, SimDensityDiffusion = c.SimDensityDiffusion,
                    SimTimeStepping = c.SimTimeStepping)
                c.SimMetaData.TimeSteppingMode = c.SimTimeStepping
                c.SimMetaData.OutputIterationCounter = 1 + SPHExampleGPU.SPHCellList._initial_output_offset(
                    c.SimMetaData.OutputTimes, Float64(c.SimMetaData.TotalTime))
                gpu = upload_particles(c.SimParticles, c.SimMetaData)
                cl = SPHExampleGPU.GPUCellGrid.CellListWorkspace{2, Float32}(length(gpu))
                sup = SPHExampleGPU.SPHCellList.GPUSupportArrays{2, Float32}(gpu, c.SimMetaData; kernel = c.SimKernel)
                motion = SPHExampleGPU.SPHCellList.MotionArrays(c.SimGeometry, c.SimParticles)
                state = SPHExampleGPU.GPUStepState.StepState{Float32}(; time = c.SimMetaData.TotalTime,
                    iteration = c.SimMetaData.Iteration, dx = 1.0f0 + c.SimKernel.h)
                isph_st = SPHExampleGPU.SPHCellList.allocate_isph_state(gpu, c.SimViscosity;
                    initial_pressure = use_warm_pressure ? c.SimParticles.Pressure : nothing)
                SPHExampleGPU.SPHCellList.isph_simulation_loop!(
                    c.SimViscosity, c.SimKernel, c.SimMetaData, c.SimConstants,
                    gpu, cl, sup, motion, nothing, nothing, nothing, nothing,
                    state, isph_st,
                )
                return isph_st.ppe.total_pcg_iters
            end
            warm_iters = _one_step_pcg_iters(true)
            cold_iters = _one_step_pcg_iters(false)
            @test warm_iters < cold_iters

            # 5. End-to-end RunSimulation step-1 check with maxiter = 1: warm-start vastly beats cold-start
            t_one_step = 0.022
            c_ref1 = _build_restart_isph_case(mktempdir(); sim_time = t_one_step, output_each = t_one_step, maxiter = 200)
            res_ref1 = RunSimulation(; c_ref1..., SimRestart = ckpt_vtk)
            c_warm1 = _build_restart_isph_case(mktempdir(); sim_time = t_one_step, output_each = t_one_step, maxiter = 1)
            res_warm1 = RunSimulation(; c_warm1..., SimRestart = ckpt_vtk)
            cold_fields = NamedTuple{Tuple(k for k in keys(ckpt_vtk.particles) if k !== :Pressure)}(
                Tuple(getproperty(ckpt_vtk.particles, k) for k in keys(ckpt_vtk.particles) if k !== :Pressure),
            )
            ckpt_cold = RestartCheckpoint(ckpt_vtk.time, ckpt_vtk.iteration, ckpt_vtk.timestep,
                ckpt_vtk.base_parameters, cold_fields, ckpt_vtk.floating)
            c_cold1 = _build_restart_isph_case(mktempdir(); sim_time = t_one_step, output_each = t_one_step, maxiter = 1)
            res_cold1 = RunSimulation(; c_cold1..., SimRestart = ckpt_cold)
            @test res_ref1.performance.steps == 1
            @test res_warm1.performance.steps == 1
            @test res_cold1.performance.steps == 1
            warm_err = _compare_isph_particles_by_id(res_ref1.final_state.particles, res_warm1.final_state.particles).max_p_diff
            cold_err = _compare_isph_particles_by_id(res_ref1.final_state.particles, res_cold1.final_state.particles).max_p_diff
            @test warm_err < 0.25 * cold_err

            # 6. HDF5 RestartCheckpoint capture/save/load preserves Pressure at arbitrary mid-run time
            t_mid = 0.026
            dir_h5_1 = mktempdir()
            h5_case1 = _build_restart_isph_case(dir_h5_1; sim_time = t_mid, output_each = t_split)
            res_h5_1 = RunSimulation(; h5_case1...)
            ckpt_h5 = capture_restart_checkpoint(res_h5_1;
                SimMetaData = h5_case1.SimMetaData,
                SimConstants = h5_case1.SimConstants,
                SimKernel = h5_case1.SimKernel,
                SimViscosity = h5_case1.SimViscosity,
                SimDensityDiffusion = h5_case1.SimDensityDiffusion,
                SimTimeStepping = h5_case1.SimTimeStepping,
            )
            @test hasproperty(ckpt_h5.particles, :Pressure)
            @test any(!iszero, ckpt_h5.particles.Pressure)
            h5_path = joinpath(dir_h5_1, "isph_checkpoint.h5")
            save_restart_checkpoint(h5_path, ckpt_h5)
            ckpt_h5_loaded = load_restart_checkpoint(h5_path)
            @test hasproperty(ckpt_h5_loaded.particles, :Pressure)
            @test ckpt_h5_loaded.particles.Pressure == res_h5_1.final_state.particles.Pressure

            dir_h5_2 = mktempdir()
            h5_case2 = _build_restart_isph_case(dir_h5_2; sim_time = t_end, output_each = t_split)
            res_h5_2 = RunSimulation(; h5_case2..., SimRestart = h5_path)
            @test res_h5_2.termination_reason == :completed
            diffs_h5 = _compare_isph_particles_by_id(res_ref.final_state.particles, res_h5_2.final_state.particles)
            @test diffs_h5.max_pos_diff < 1e-3 * dx
            @test diffs_h5.max_vel_diff < 5e-3
            @test diffs_h5.max_p_diff < 50.0

            # 7. Edge cases: stale Pressure zeroed when checkpoint lacks Pressure,
            #    and Pressure-only VTKHDF (no Density) still infers float_type
            c_stale = _build_restart_isph_case(mktempdir(); sim_time = t_end, output_each = t_split)
            fill!(c_stale.SimParticles.Pressure, 1234.5f0)
            prepare_restart!(c_stale.SimParticles, c_stale.SimMetaData, ckpt_cold;
                SimConstants = c_stale.SimConstants, SimKernel = c_stale.SimKernel,
                SimViscosity = c_stale.SimViscosity, SimDensityDiffusion = c_stale.SimDensityDiffusion,
                SimTimeStepping = c_stale.SimTimeStepping)
            @test all(iszero, c_stale.SimParticles.Pressure)

            dir_nodens = mktempdir()
            nodens_case = _build_restart_isph_case(dir_nodens; sim_time = t_split, output_each = t_split,
                output_vars = ["Pressure", "Velocity", "ID", "Type", "GroupMarker"])
            RunSimulation(; nodens_case...)
            ckpt_nodens = load_restart_checkpoint(joinpath(dir_nodens, "RestartISPH2D.vtkhdf"))
            @test hasproperty(ckpt_nodens.particles, :Pressure)
            @test !hasproperty(ckpt_nodens.particles, :Density)
            @test ckpt_nodens.base_parameters.float_type == "Float32"
            c_f64 = _build_restart_isph_case(mktempdir(); T = Float64, sim_time = t_end, output_each = t_split)
            @test_throws ArgumentError RunSimulation(; c_f64..., SimRestart = ckpt_nodens)
        end
    end
end
