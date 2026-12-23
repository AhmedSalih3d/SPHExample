using Test, SPHExampleGPU
using CUDA
include("square_drag.jl")

@testset "Moving square ghost offsets after translation and sorting" begin
    for n in (20, 40, 41)
        dx = 1.0 / n
        body_size = SVector(1.0, 1.0)
        origin = SVector(1.5, 2.5)
        points = [origin + dx * SVector(i - (n + 1) / 2, j - (n + 1) / 2) for i in 1:n, j in 1:n]
        # Reference the original wall construction before Float32 translation.
        offsets = map(points) do p
            rel = p - origin
            gap = body_size / 2 - abs.(rel)
            SVector{2, Float32}(ntuple(d -> isapprox(gap[d], minimum(gap); atol = 1e-12) ?
                2 * (rel[d] >= 0 ? 1 : -1) * gap[d] : 0.0, 2))
        end
        order = reverse(eachindex(vec(points)))
        moved = [SVector{2, Float64}(Float32.(points[i]) + SVector(6.12345f0, 0f0)) for i in order]
        center = sum(moved) / length(moved)
        for table in (offsets, nothing)
            recovered = [square_ghost_offset(x, center, body_size, dx, table) for x in moved]
            @test recovered == offsets[order]
            @test count(v -> all(!iszero, v), recovered) == 2n - isodd(n)
        end
    end
end

if CUDA.functional()
    @testset "SalihBC drag reconstruction matches the conservative viscous wall reaction" begin
        dx = 0.1
        rho0 = 1000.0
        body_size = SVector(4 * dx, 4 * dx)
        consts = SimulationConstants{Float64}(2; dx, ρ₀ = rho0, c₀ = 40.0, g = 0.0)
        kern = SPHKernelInstance{2, Float64}(WendlandC2(); h = 1.5 * dx)
        wall_pts = SVector{2, Float64}[]
        fluid_pts = SVector{2, Float64}[]
        for j in -8:7, i in -8:7
            x = dx * SVector(i + 0.5, j + 0.5)
            push!((-2 <= i <= 1 && -2 <= j <= 1) ? wall_pts : fluid_pts, x)
        end
        geom = [
            SPHGeometry{2, Float64}(Particles = particle_struct_array(wall_pts, rho0;
                Velocity = fill(SVector(0.2, 0.0), length(wall_pts))), GroupMarker = 1, Type = Floating),
            SPHGeometry{2, Float64}(Particles = particle_struct_array(fluid_pts, rho0;
                Velocity = [SVector(0.15 * sin(3 * x[1]) + 0.4 * x[2], 0.2 * cos(2 * x[2])) for x in fluid_pts]),
                GroupMarker = 2, Type = Fluid),
        ]
        meta = SimulationMetaData{2, Float64, NoShifting, NoKernelOutput, SalihBC, NoLog}(
            SimulationName = "SalihBC_Drag", SaveLocation = mktempdir(), VisualizeInParaview = false,
            OpenLogFile = false, GPUCacheInteractionFields = true)
        cell_list = SPHExampleGPU.SPHCellList
        cp = SPHExampleGPU.GPUConservativePressure
        kernels = SPHExampleGPU.GPUKernels
        particles = AllocateDataStructures(geom, meta)
        gpu = cell_list.upload_particles(particles, meta)
        cl = cell_list.CellListWorkspace{2, Float64}(length(particles))
        sup = cell_list.GPUSupportArrays{2, Float64}(gpu, meta; kernel = kern, fluid_wall_normals = true)
        cell_list.rebuild_cell_list!(gpu, cl, kern.H⁻¹; boundary_mode = SalihBC(), support = sup, kernel = kern)
        grid = cell_list.kernel_grid(cl)
        step = SPHExampleGPU.GPUStepState.StepState{Float64}()
        kernels.launch_fluid_wall_normals!(sup.boundary_data, gpu.Position, gpu.Type, gpu.CellID, cl.CellStart, grid, step, kern)
        kernels.launch_salih_bc!(gpu.Density, gpu.Position, gpu.Velocity, gpu.GhostIndex, gpu.Type,
            cl.CellStart, grid, step, kern, consts, sup.boundary_data)
        viscosity = Laminar(ν₀ = 0.01)
        alpha = 0.5
        fill!(gpu.Acceleration, zero(eltype(gpu.Acceleration)))
        fill!(sup.dρdtI, 0.0)
        kernels.launch_interactions!(
            sup.dρdtI, gpu.Acceleration, gpu.Kernel, gpu.KernelGradient, sup.∇Cᵢ, sup.∇◌rᵢ,
            gpu.Position, gpu.Density, gpu.Velocity, gpu.Type, cl.CellStart, gpu.CellID, grid, step,
            ZeroDensityDiffusion(), viscosity, kern, consts, Val(false), Val(false);
            boundary_data = sup.boundary_data, boundary_forces = Val(true))
        cfg = ConservativePressure(; apply_to_density = false, conservative_viscosity = alpha,
            salih_consistent_operators = true)
        state = cp.ConservativePressureState(cfg, Val(2), Float64, length(particles))
        floating = (; active = true, indices = gpu.GhostIndex, interaction_mass = nothing)
        cp.launch_conservative_pressure_delta!(
            state, gpu.Acceleration, gpu.Position, gpu.Density, gpu.Type, cl.CellStart,
            nothing, grid, kern, consts, nothing;
            boundary_data = sup.boundary_data, Velocity = gpu.Velocity, nu0 = viscosity.ν₀,
            GroupMarker = gpu.GroupMarker, floating)

        types = Array(gpu.Type)
        wall = findall(==(Floating), types)
        acceleration = Array(gpu.Acceleration)
        coefficient = -2 * consts.m₀ * sum(acceleration[i][1] for i in wall) / (rho0 * body_size[1])
        # A floating square exposes the wall reaction of the same operator used
        # by the prescribed-motion square's drag measurement.
        moving_types = [Int(t == Floating ? Moving : t) for t in types]
        measured = square_drag_frame(0.0, reduce(hcat, Array(gpu.Position)), reduce(hcat, Array(gpu.Velocity)),
            Array(gpu.Density), zeros(length(types)), moving_types, Array(gpu.GroupMarker),
            consts, kern, viscosity, 1, body_size, dx, false, false;
            salih_bc = true, conservative_viscosity = alpha, salih_consistent_operators = true)
        @test abs(coefficient) > 1e-6
        # The GPU stress path uses fast-math neighbor sums, while the
        # reconstruction uses ordinary Float64 arithmetic.
        @test measured.cd_viscous ≈ coefficient atol=2e-10 rtol=2e-6
    end
end
