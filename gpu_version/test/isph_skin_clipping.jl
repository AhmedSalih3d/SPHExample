using Test
using StaticArrays
using SPHExampleGPU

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
