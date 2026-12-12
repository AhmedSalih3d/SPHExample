using Test
using SPHExampleGPU
using CUDA
using StaticArrays

@testset "16-byte Pos4 packing (GPUPackPosition)" begin
    T = Float32
    dx = 0.04
    constants = SimulationConstants{T}(3; dx = dx, c₀ = 25.0, CFL = 0.2)
    kernel = SPHKernelInstance{3, T}(WendlandC2(); h = T(sqrt(3) * dx))
    off = SVector(50.0, -20.0, 12.0)

    wall_pts = SVector{3, Float64}[]
    fluid_pts = SVector{3, Float64}[]
    for ix in -1:9, iy in -1:5, iz in -1:6
        p = off + SVector(ix * dx, iy * dx, iz * dx)
        if ix <= 0 || ix >= 8 || iy <= 0 || iy >= 4 || iz <= 0
            push!(wall_pts, p)
        elseif ix <= 4 && iz <= 4
            push!(fluid_pts, p)
        end
    end
    geom = [
        SPHGeometry{3, T}(wall_pts; Density = constants.ρ₀, GroupMarker = 1, Type = Fixed),
        SPHGeometry{3, T}(fluid_pts; Density = constants.ρ₀, GroupMarker = 2, Type = Fluid),
    ]

    # Default is opt-in (false); allocation & gating checks
    meta_default = SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
        SimulationName = "Pos4Default", SaveLocation = tempdir(), SimulationTime = 0.01, OutputTimes = [0.01],
        VisualizeInParaview = false, OpenLogFile = false)
    @test !meta_default.GPUPackPosition
    @test !effective_configuration(meta_default, kernel, LinearDensityDiffusion(), ArtificialViscosity();
        particle_count = length(wall_pts) + length(fluid_pts)).effective.pack_position

    meta_on = SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
        SimulationName = "Pos4On", SaveLocation = tempdir(), SimulationTime = 0.01, OutputTimes = [0.01],
        VisualizeInParaview = false, OpenLogFile = false, GPUPackPosition = true)
    @test effective_configuration(meta_on, kernel, LinearDensityDiffusion(), ArtificialViscosity();
        particle_count = length(wall_pts) + length(fluid_pts)).effective.pack_position

    # Inactive with GPUDoublePosition = true, Float64, or 2D
    meta_dp = SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
        SimulationName = "Pos4DP", SaveLocation = tempdir(), GPUPackPosition = true, GPUDoublePosition = true)
    @test !effective_configuration(meta_dp, kernel, LinearDensityDiffusion(), ArtificialViscosity();
        particle_count = 100).effective.pack_position
    meta_2d = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
        SimulationName = "Pos4_2D", SaveLocation = tempdir(), GPUPackPosition = true)
    kernel_2d = SPHKernelInstance{2, T}(WendlandC2(); h = T(sqrt(2) * dx))
    @test !effective_configuration(meta_2d, kernel_2d, LinearDensityDiffusion(), ArtificialViscosity();
        particle_count = 100).effective.pack_position

    # Buffer allocation contracts (compact vs non-compact)
    host_p = AllocateDataStructures(geom, meta_on)
    gpu_compact = upload_particles(host_p, meta_on)
    @test gpu_compact.Pos4 !== nothing && !isempty(gpu_compact.scratch.Pos4)
    @test gpu_compact.Position isa SPHExampleGPU.GPUCellGrid.Pos4PosView
    sup_compact = GPUSupportArrays{3, Float32}(gpu_compact, meta_on; kernel)
    @test sup_compact.Pos4ₙ⁺ === nothing
    meta_full = SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
        SimulationName = "Pos4Full", SaveLocation = tempdir(), GPUPackPosition = true, GPUCompactBuffers = false)
    gpu_full = upload_particles(host_p, meta_full)
    sup_full = GPUSupportArrays{3, Float32}(gpu_full, meta_full; kernel)
    @test sup_full.Pos4ₙ⁺ !== nothing
    @test sup_full.Positionₙ⁺ isa SPHExampleGPU.GPUCellGrid.Pos4PosView

    # Bit-for-bit parity between GPUPackPosition = false and true (R=1, R=2+SphClip, ExportGridCells)
    function run_pos4_case(pack_pos::Bool; R::Int = 1, export_grid::Bool = false)
        save = mktempdir()
        logger = SimulationLogger(save)
        try
            meta = SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "Pos4Parity",
                SaveLocation = save,
                SimulationTime = 0.03,
                OutputTimes = [0.015, 0.03],
                VisualizeInParaview = false,
                OpenLogFile = false,
                ExportGridCells = export_grid,
                GPUCellSubdivision = R,
                GPUXCellSubdivision = 4,
                GPUSphericalRowClip = (R >= 2),
                GPUPackPosition = pack_pos,
                GPUAsyncOutput = true,
            )
            p = AllocateDataStructures(geom, meta)
            res = RunSimulation(
                SimGeometry = geom, SimMetaData = meta, SimConstants = constants,
                SimKernel = kernel, SimLogger = logger, SimParticles = p,
                SimViscosity = ArtificialViscosity(), SimDensityDiffusion = LinearDensityDiffusion(),
                SimTimeStepping = SymplecticTimeStepping(),
            )
            return (; res, pos = copy(p.Position), vel = copy(p.Velocity), rho = copy(p.Density))
        finally
            close(logger.LoggerIo)
            try rm(save; recursive = true, force = true) catch end
        end
    end

    for (R, export_grid) in ((1, true), (2, false))
        a = run_pos4_case(false; R, export_grid)
        b = run_pos4_case(true; R, export_grid)
        @test !a.res.configuration.effective.pack_position
        @test b.res.configuration.effective.pack_position
        @test b.res.configuration.execution.graph_capture_failures == 0
        @test a.res.final_state.iteration == b.res.final_state.iteration
        @test a.res.diagnostics.cell_list_rebuilds == b.res.diagnostics.cell_list_rebuilds
        @test a.pos == b.pos
        @test a.vel == b.vel
        @test a.rho == b.rho
    end
end

@testset "Native rigid-body fast-path stack (3D & 2D)" begin
    # 1. 3D coupled fluid + hinged floating body + contacts on translated domain
    T = Float32
    dx = 0.04
    constants = SimulationConstants{T}(3; dx = dx, c₀ = 30.0, CFL = 0.2)
    kernel = SPHKernelInstance{3, T}(WendlandC2(); h = T(sqrt(3) * dx))
    off = SVector(12.0, -7.0, 3.0)
    wall_pts = SVector{3, Float64}[]
    fluid_pts = SVector{3, Float64}[]
    box_pts = SVector{3, Float64}[]
    for ix in -1:11, iy in -1:6, iz in -1:7
        p = off + SVector(ix * dx, iy * dx, iz * dx)
        if ix <= 0 || ix >= 10 || iy <= 0 || iy >= 5 || iz <= 0
            push!(wall_pts, p)
        elseif ix <= 4 && iz <= 4
            push!(fluid_pts, p)
        end
    end
    for ix in 0:2, iy in 0:2, iz in 0:2
        push!(box_pts, off + SVector(0.24 + ix * dx, 0.08 + iy * dx, 0.12 + iz * dx))
    end
    geom3 = [
        SPHGeometry{3, T}(wall_pts; Density = constants.ρ₀, GroupMarker = 1, Type = Fixed),
        SPHGeometry{3, T}(fluid_pts; Density = constants.ρ₀, GroupMarker = 2, Type = Fluid),
        SPHGeometry{3, T}(box_pts; Density = constants.ρ₀, GroupMarker = 3, Type = Floating,
            Floating = FloatingDetails(RelativeWeight = 0.8)),
    ]
    hinge3 = HingeJoint(3, 0; Anchor = Tuple(off + SVector(0.28, 0.12, 0.24)), Axis = (0.0, 1.0, 0.0))
    contacts3 = RigidContacts(ParticleDiameter = dx, Margin = dx / 2, Friction = 0.3, Restitution = 0.2)
    dyn3 = RigidBodyDynamics(Joints = (hinge3,), Contacts = contacts3, Iterations = 16)

    function run_rigid3(fast::Bool; R::Int = 1)
        save = mktempdir()
        logger = SimulationLogger(save)
        try
            meta = SimulationMetaData{3, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "RigidFast3D", SaveLocation = save,
                SimulationTime = 0.04, OutputTimes = [0.04],
                VisualizeInParaview = false, OpenLogFile = false,
                GPUBoundaryForces = false, GPUCellSubdivision = R, GPUXCellSubdivision = 4,
                GPUPartitionedCellList = fast, GPUOriginShift = fast,
                GPUDoublePosition = !fast, GPUNetDisplacementRebuild = fast,
                GPUSphericalRowClip = fast && (R >= 2),
            )
            p = AllocateDataStructures(geom3, meta)
            return RunSimulation(
                SimGeometry = geom3, SimMetaData = meta, SimConstants = constants,
                SimKernel = kernel, SimLogger = logger, SimParticles = p,
                SimViscosity = ArtificialViscosity(), SimDensityDiffusion = LinearDensityDiffusion(),
                SimTimeStepping = SymplecticTimeStepping(), SimRigidBodyDynamics = dyn3,
            )
        finally
            close(logger.LoggerIo)
            try rm(save; recursive = true, force = true) catch end
        end
    end

    r3_ref = run_rigid3(false; R = 1)
    r3_fast = run_rigid3(true; R = 1)
    r3_r2 = run_rigid3(true; R = 2)
    for (r, expect_clip) in ((r3_fast, false), (r3_r2, true))
        eff = r.configuration.effective
        @test eff.origin_shift
        @test eff.partitioned_cell_list
        @test eff.net_displacement_rebuild
        @test eff.pack_vel_rho
        @test eff.spherical_row_clip == expect_clip
        @test r.configuration.execution.graph_capture_failures == 0
        errs = rigid_joint_errors(dyn3, geom3, r.final_state.floating)
        @test errs[1].translation_error < 1e-4
        @test errs[1].rotation_error < 1e-4
        @test maximum(abs, r.final_state.floating.center[1] - r3_ref.final_state.floating.center[1]) < 2e-3
    end

    # 2. Solid-only native rigid body skips empty fluid partition while retaining OriginShift + NetDisp
    geom_solid = [geom3[1], geom3[3]]
    save_s = mktempdir()
    logger_s = SimulationLogger(save_s)
    try
        meta_s = SimulationMetaData{3, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "RigidSolidOnly", SaveLocation = save_s,
            SimulationTime = 0.02, OutputTimes = [0.02],
            VisualizeInParaview = false, OpenLogFile = false,
            GPUPartitionedCellList = true, GPUOriginShift = true, GPUNetDisplacementRebuild = true,
        )
        p_s = AllocateDataStructures(geom_solid, meta_s)
        res_s = RunSimulation(
            SimGeometry = geom_solid, SimMetaData = meta_s, SimConstants = constants,
            SimKernel = kernel, SimLogger = logger_s, SimParticles = p_s,
            SimViscosity = ArtificialViscosity(), SimDensityDiffusion = ZeroDensityDiffusion(),
            SimTimeStepping = SymplecticTimeStepping(), SimRigidBodyDynamics = dyn3,
        )
        @test !res_s.configuration.effective.partitioned_cell_list
        @test res_s.configuration.effective.origin_shift
        @test res_s.configuration.effective.net_displacement_rebuild
        errs_s = rigid_joint_errors(dyn3, geom_solid, res_s.final_state.floating)
        @test errs_s[1].translation_error < 1e-4
    finally
        close(logger_s.LoggerIo)
        try rm(save_s; recursive = true, force = true) catch end
    end

    # 3. 2D planar coupled fluid + hinged body + contacts with translated origin
    dx2 = 0.04
    c2 = SimulationConstants{T}(2; dx = dx2, c₀ = 25.0, CFL = 0.2)
    k2 = SPHKernelInstance{2, T}(WendlandC2(); h = T(sqrt(2) * dx2))
    off2 = SVector(25.0, -8.0)
    w2 = SVector{2, Float64}[]
    f2 = SVector{2, Float64}[]
    b2 = SVector{2, Float64}[]
    for ix in -1:13, iz in -1:8
        p = off2 + SVector(ix * dx2, iz * dx2)
        if ix <= 0 || ix >= 12 || iz <= 0
            push!(w2, p)
        elseif ix <= 5 && iz <= 5
            push!(f2, p)
        end
    end
    for ix in 0:2, iz in 0:2
        push!(b2, off2 + SVector(0.30 + ix * dx2, 0.12 + iz * dx2))
    end
    geom2 = [
        SPHGeometry{2, T}(w2; Density = c2.ρ₀, GroupMarker = 1, Type = Fixed),
        SPHGeometry{2, T}(f2; Density = c2.ρ₀, GroupMarker = 2, Type = Fluid),
        SPHGeometry{2, T}(b2; Density = c2.ρ₀, GroupMarker = 3, Type = Floating,
            Floating = FloatingDetails(RelativeWeight = 0.8)),
    ]
    hinge2 = HingeJoint(3, 0; Anchor = (off2[1] + 0.34, 0.0, off2[2] + 0.24), Axis = (0.0, 1.0, 0.0))
    contacts2 = RigidContacts(ParticleDiameter = dx2, Margin = 0.25 * dx2, Friction = 0.3, Restitution = 0.2)
    dyn2 = RigidBodyDynamics(Joints = (hinge2,), Contacts = contacts2, Iterations = 16)

    function run_rigid2(fast::Bool)
        save = mktempdir()
        logger = SimulationLogger(save)
        try
            meta = SimulationMetaData{2, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "RigidFast2D", SaveLocation = save,
                SimulationTime = 0.04, OutputTimes = [0.04],
                VisualizeInParaview = false, OpenLogFile = false,
                GPUBoundaryForces = false,
                GPUPartitionedCellList = fast, GPUOriginShift = fast,
                GPUDoublePosition = !fast, GPUNetDisplacementRebuild = fast,
            )
            p = AllocateDataStructures(geom2, meta)
            return RunSimulation(
                SimGeometry = geom2, SimMetaData = meta, SimConstants = c2,
                SimKernel = k2, SimLogger = logger, SimParticles = p,
                SimViscosity = ArtificialViscosity(), SimDensityDiffusion = LinearDensityDiffusion(),
                SimTimeStepping = SymplecticTimeStepping(), SimRigidBodyDynamics = dyn2,
            )
        finally
            close(logger.LoggerIo)
            try rm(save; recursive = true, force = true) catch end
        end
    end

    r2_ref = run_rigid2(false)
    r2_fast = run_rigid2(true)
    @test r2_fast.configuration.effective.origin_shift
    @test r2_fast.configuration.effective.partitioned_cell_list
    @test r2_fast.configuration.effective.net_displacement_rebuild
    @test r2_fast.configuration.execution.graph_capture_failures == 0
    errs2 = rigid_joint_errors(dyn2, geom2, r2_fast.final_state.floating)
    @test errs2[1].translation_error < 1e-4
    @test maximum(abs, r2_fast.final_state.floating.center[1] - r2_ref.final_state.floating.center[1]) < 2e-3
end
