using Test
using CUDA
using LinearAlgebra: norm
using Random: MersenneTwister
using StaticArrays
using SPHExampleGPU
using SPHExampleGPU.GPUCellGrid: CellListWorkspace, update_cell_list!

@testset "ISPH shift checks post-shift overflow including moving walls" begin
    P = SPHExampleGPU.GPUPPE
    grid = CuArray([P.CellGrid{2, 1, 1}((Int32(0), Int32(0)), (Int32(3), Int32(3)), Int32(9))])
    ids = CUDA.fill(Int32(5), 65)
    types = CuArray([fill(Fluid, 64); Moving])
    nf = CuArray(Int32[64])
    shift = CUDA.fill(SVector(0.75f0, 0f0), 64)
    for n in (64, 65)
        x = CuArray([fill(SVector(1f0, 1f0), 64); [SVector(2.5f0, 1f0)]])
        ov = (; out = CUDA.zeros(UInt32, 1), ids, grid, H = 1f0, n = Int32(n))
        @cuda threads=64 blocks=2 P.isph_apply_shift_kernel!(x, nothing, shift, nothing, types,
            nothing, nf, nothing, nothing, ov)
        @test Array(x)[end] == SVector(2.5f0, 1f0)
        @test reinterpret(Float32, only(Array(ov.out))) == (n == 64 ? 0.25f0 : 1f0)
    end
end

@testset "3D ISPH skin reuse keeps spherical clipping active" begin
    T = Float32
    dx = T(0.1)
    nx = 3
    fluid = SVector{3, T}[]
    walls = SVector{3, T}[]
    for k in -2:(nx + 1), j in -2:(nx + 1), i in -2:(nx + 1)
        p = SVector{3, T}((i + 0.5f0) * dx, (j + 0.5f0) * dx, (k + 0.5f0) * dx)
        if i < 0 || i >= nx || j < 0 || j >= nx || k < 0 || k >= nx
            push!(walls, p)
        else
            push!(fluid, p)
        end
    end
    geometry = [
        SPHGeometry{3, T}(fluid; Density = T(1000), GroupMarker = 1, Type = Fluid),
        SPHGeometry{3, T}(walls; Density = T(1000), GroupMarker = 2, Type = Fixed),
    ]
    constants = SimulationConstants{T}(3; dx, ρ₀ = T(1000), g = zero(T), c₀ = T(20))
    kernel = SPHKernelInstance{3, T}(WendlandC2(); h = T(1.5) * dx)
    scheme = ISPHTimeStepping(
        rtol = 1e-4, maxiter = 40, free_surface = false, shifting_strength = 0.0,
        max_shift_fraction = 0.0, fixed_dt = T(0.001), preconditioner = :jacobi,
    )

    function run_skin_case(skin)
        save = mktempdir()
        meta = SimulationMetaData{3, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "ISPH3DSkin", SaveLocation = save,
            SimulationTime = 0.005, OutputTimes = 0.005,
            VisualizeInParaview = false, OpenLogFile = false,
            GPUCellSubdivision = 2, GPUXCellSubdivision = 2,
            GPUSphericalRowClip = true, GPURebuildSkin = skin,
            GPUMaxStepsPerSync = 4, GPUUseGraph = false, GPUAsyncOutput = false,
            TimeSteppingMode = scheme,
        )
        logger = SimulationLogger(save)
        try
            particles = AllocateDataStructures(geometry, meta)
            return redirect_stdout(devnull) do
                RunSimulation(
                    SimGeometry = geometry, SimMetaData = meta, SimConstants = constants,
                    SimKernel = kernel, SimLogger = logger, SimParticles = particles,
                    SimViscosity = ZeroViscosity(), SimDensityDiffusion = ZeroDensityDiffusion(),
                    SimTimeStepping = scheme,
                )
            end
        finally
            isopen(logger.LoggerIo) && close(logger.LoggerIo)
            rm(save; force = true, recursive = true)
        end
    end

    reference = run_skin_case(0.0)
    skinned = run_skin_case(0.04)
    @test reference.final_state.complete && skinned.final_state.complete
    @test skinned.configuration.effective.spherical_row_clip
    @test skinned.configuration.effective.rebuild_skin == 0.04
    @test skinned.performance.steps == reference.performance.steps == 5
    @test skinned.diagnostics.cell_list_rebuilds < reference.diagnostics.cell_list_rebuilds
    p_ref = reference.final_state.particles
    p_skin = skinned.final_state.particles
    o_ref, o_skin = sortperm(p_ref.ID), sortperm(p_skin.ID)
    @test p_ref.Position[o_ref] == p_skin.Position[o_skin]
    @test p_ref.Velocity[o_ref] == p_skin.Velocity[o_skin]
    @test p_ref.Density[o_ref] == p_skin.Density[o_skin]
end

@testset "3D ISPH spherical clipping keeps pairs of drifted particles" begin
    T = Float32
    dx = T(0.05)
    kernel = SPHKernelInstance{3, T}(WendlandC2(); h = T(1.5) * dx)
    consts = SimulationConstants{T}(3; dx, ρ₀ = T(1000), g = zero(T), c₀ = T(10))
    rng = MersenneTwister(7)
    pos = SVector{3, T}[]; prs = T[]; ptype = ParticleType[]
    for k in -3:9, j in -3:9, i in -3:9
        is_fl = (0 <= i <= 6) && (0 <= j <= 6) && (0 <= k <= 6)
        push!(pos, SVector{3, T}((i + T(0.5)) * dx, (j + T(0.5)) * dx, (k + T(0.5)) * dx))
        push!(prs, T(900) + T(250) * pos[end][1] - T(180) * pos[end][2] + T(410) * pos[end][3])
        push!(ptype, is_fl ? Fluid : Fixed)
    end
    n = length(pos)
    cl = CellListWorkspace{3, T}(n; reach = 2, x_reach = 4, partitioned = true)
    d_pos0 = CuArray(pos); d_prs0 = CuArray(prs); d_pt0 = CuArray(ptype)
    d_pos = similar(d_pos0); d_prs = similar(d_prs0); d_pt = similar(d_pt0)
    d_cid = CUDA.zeros(Int32, n)
    update_cell_list!(cl, d_pos0, kernel.H⁻¹, (d_pos0, d_prs0, d_pt0, cl.CellIDScratch),
        (d_pos, d_prs, d_pt, d_cid); particle_types = d_pt0)
    nf = Int(only(Array(cl.n_fluid_dev)))

    # Move fluid particles away from their bins without rebuilding, as between ISPH rebuilds.
    h_pos = Array(d_pos); h_pt = Array(d_pt)
    for i in eachindex(h_pos)
        h_pt[i] == Fluid || continue
        h_pos[i] += SVector{3, T}(ntuple(_ -> T(0.35) * kernel.H * T(2 * rand(rng) - 1), 3))
    end
    copyto!(d_pos, h_pos)
    CUDA.fill!(cl.cell_overflow, UInt32(0))
    SPHExampleGPU.SPHCellList._isph_update_cell_overflow!(cl, (; Position = d_pos, CellID = d_cid), kernel.H, false)
    clip_grid = SPHExampleGPU.GPUCellGrid.ClipOverflowGrid(cl.grid_dev, cl.cell_overflow)
    @test only(Array(cl.cell_overflow)[1:1]) != 0

    function project(grid, clip)
        acc = CUDA.zeros(SVector{3, T}, n)
        launch_ppe_project!(acc, d_prs, d_pos, d_pt, cl.CellStart, grid, kernel, consts.m₀, consts.ρ₀;
            WallCellStart = cl.WallCellStart, CellID = d_cid, n_fluid_dev = cl.n_fluid_dev, n_fluid = nf,
            boundary_forces = true, sph_clip = clip, fastmath = false)
        return Array(acc)
    end
    reference = project(cl.grid_dev, false)
    scale = maximum(norm, reference)
    @test maximum(norm.(project(clip_grid, true) .- reference)) <= 1e-5 * scale
    # A δ = 0 clip on the same drifted positions drops genuine neighbours.
    @test maximum(norm.(project(cl.grid_dev, true) .- reference)) > 1e-3 * scale
end
