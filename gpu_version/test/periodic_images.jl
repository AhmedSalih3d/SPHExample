module PeriodicImageTests
using Test, SPHExampleGPU, CUDA, StaticArrays, LinearAlgebra
using StructArrays: StructArray
const CL = SPHExampleGPU.SPHCellList
const GRID = SPHExampleGPU.GPUCellGrid
const GK = SPHExampleGPU.GPUKernels

# Neighbour count and offset sum of every particle through both torus search interfaces.
function torus_probe_kernel!(iterated, direct, X, starts, grid::GRID.CellGrid{D}, cells, H::T, torus, overflow, n::Int32) where {D,T}
    i = GK.thread_index()
    i > n && return nothing
    @inbounds begin
        x = X[i]; s = GRID.cell_size(grid, H); H² = H * H
        total = zero(SVector{D + 1,T})
        for row in GK.neighbor_rows(torus, grid, cells[i], s, x, overflow, i)
            lo, hi = GK.periodic_row_range(grid, starts, row)
            for j in lo:hi
                d = (x - X[j]) + row.shift
                j != i && dot(d, d) <= H² && (total += SVector{D + 1,T}(one(T), d...))
            end
        end
        iterated[i] = total
        total = zero(SVector{D + 1,T})
        R = GRID.reach(grid) + Int32(1)
        for image in Int32(0):(GK.torus_image_count(torus) - Int32(1))
            active, shift = GK.torus_image(torus, x, image)
            active || continue
            for dz in (D == 3 ? (-R:R) : (Int32(0):Int32(0))), dy in -R:R
                lo, hi = GK.torus_row_range(grid, starts, x + shift, dy, dz, overflow, H)
                for j in lo:hi
                    d = (x + shift) - X[j]
                    j != i && dot(d, d) <= H² && (total += SVector{D + 1,T}(one(T), d...))
                end
            end
        end
        direct[i] = total
    end
    return nothing
end

@testset "periodic copies are the DBC default" begin
    kernel=SPHKernelInstance{2,Float32}(WendlandC2();h=0.04f0)
    function metadata(;kwargs...)
        SimulationMetaData{2,Float32}(SimulationName="DefaultImages",SaveLocation=tempdir(),GPULanesPerParticle=1;kwargs...)
    end
    resolve(meta)=effective_configuration(meta,kernel,ComplexDensityDiffusion(),ArtificialViscosity();particle_count=5)
    periodic=PeriodicBoundary{2}(1;min=0,max=1,shift=(0,0.2))
    plain=metadata()
    @test plain.GPUPeriodicImages
    @test !resolve(plain).effective.periodic_images
    default=metadata(Periodicity=periodic)
    @test resolve(default).effective.periodic_images
    @test resolve(default).effective.time_stepping===typeof(plain.TimeSteppingMode)
    @test resolve(default).effective.density_diffusion_model===ComplexDensityDiffusion
    @test !resolve(metadata(Periodicity=periodic,GPUPeriodicImages=false)).effective.periodic_images
    narrow=metadata(Periodicity=PeriodicBoundary{2}(1;min=0,max=0.1))
    periodic_fallback(meta) = only(filter(f -> f.option === :GPUPeriodicImages,resolve(meta).fallbacks))
    @test periodic_fallback(narrow).reason===:period_not_larger_than_twice_support
    mdbc=SimulationMetaData{2,Float32,NoShifting,NoKernelOutput,SimpleMDBC}(
        SimulationName="Fallback",SaveLocation=tempdir(),Periodicity=periodic,GPULanesPerParticle=1)
    @test !resolve(mdbc).effective.periodic_images
    @test periodic_fallback(mdbc).reason===:unsupported_boundary_mode
    @test DualSPHysicsSymplectic().periodic_images
end

if CUDA.functional()
    @testset "standard diffusion keeps reference pair orientation" begin
        for D in (2,3), T in (Float32,Float64), cache in (false,true)
            point(a,b)=SVector{D,Float64}(ntuple(d->d==1 ? a : d==2 ? b : 0.2,D))
            periodic=PeriodicBoundary{D}(1;min=0,max=1,shift=ntuple(d->d==2 ? 0.2 : 0.0,D))
            positions=[point(0.01,0.4),point(0.99,0.2),point(0.98,0.22),point(0.025,0.425),point(0.5,0.3)]
            geometry=[SPHGeometry{D,T}(Particles=particle_struct_array(positions,T(1000);
                Density=T[1002,1003,1005,1001,1004],Velocity=[SVector{D,T}(ntuple(d->T(0.02*(i-d)),D)) for i in 1:5]),GroupMarker=1,Type=Fluid)]
            constants=SimulationConstants{T}(D;dx=0.02,c₀=20,g=9.81)
            kernel=SPHKernelInstance{D,T}(WendlandC2();h=T(0.04))
            for diffusion in (LinearDensityDiffusion(),ComplexDensityDiffusion(),FourtakasDensityDiffusion()),
                viscosity in (ArtificialViscosity(),LaminarSPS())
                results=map((false,true)) do images
                    meta=SimulationMetaData{D,T}(SimulationName="OrderedImages",SaveLocation=tempdir(),
                        Periodicity=periodic,GPUDoublePosition=true,GPUCellSubdivision=2,
                        GPUPeriodicImages=images,GPUCacheInteractionFields=cache)
                    gpu=upload_particles(AllocateDataStructures(geometry,meta),meta)
                    sup=GPUSupportArrays{D,T}(gpu,meta;kernel)
                    cl=CellListWorkspace{D,Float64}(5;reach=2,periodicity=periodic)
                    CL.rebuild_cell_list!(gpu,cl,kernel.H⁻¹;support=sup,constants,kernel)
                    images && CL.configure_periodic_images!(sup.PeriodicImages,periodic,cl.grid,kernel)
                    ctx=(;gpu,sup,cl,SimKernel=kernel,SimConstants=constants,SimDensityDiffusion=diffusion,
                        SimViscosity=viscosity,FlagKernel=Val(false),FlagShift=Val(false),threads=128,lanes=Val(1),bforces=Val(true))
                    snapshots=Any[]
                    for fraction in (0.0,1.0)
                        # Keep old cell anchors while the evaluated positions cross
                        # cells and a shifted seam; density and velocity change too.
                        x=CuArray(Array(gpu.Position) .+ Ref(point(-0.02fraction,0.003fraction)))
                        v=CuArray(Array(gpu.Velocity) .* T(1+fraction))
                        rho=CuArray(Array(gpu.Density) .+ T(2fraction))
                        step=SPHExampleGPU.GPUStepState.HostStep(0.001,0.0)
                        GK.launch_pos_cells!(sup.PosCells,x,gpu.CellID,cl.grid_dev,step,kernel)
                        CL.prepare_periodic_bounds!(ctx,x,step)
                        GK.launch_prepare_interactions!(x,step;Density=rho,ParticleType=gpu.Type,SimConstants=constants,
                            inverse_density=sup.InvDensity,pressure=sup.Pressure)
                        CL.launch_solver_interactions!(ctx,x,rho,v,sup.PosCells,step)
                        push!(snapshots,(;rate=Array(sup.dρdtI),acceleration=Array(gpu.Acceleration)))
                    end
                    snapshots
                end
                tolerance=T===Float32 ? 3e-4 : 2e-10
                for (a,b) in zip(results...)
                    @test b.rate ≈ a.rate rtol=tolerance atol=tolerance
                    @test b.acceleration ≈ a.acceleration rtol=tolerance atol=tolerance
                end
            end
        end
    end
    @testset "dense periodic sources use the evaluated state" begin
        for D in (2,3), T in (Float32,Float64), R in (1,2), axis in 1:D
            transverse=mod1(axis+1,D)
            point(a,b)=SVector{D,Float64}(ntuple(d->d==axis ? a : d==transverse ? b : 0.2,D))
            periodic=PeriodicBoundary{D}(axis;min=0,max=1,shift=ntuple(d->d==transverse ? 0.2 : 0.0,D))
            positions=[point(0.01,0.4),point(0.99,0.2),point(0.98,0.22),point(0.025,0.425),point(0.5,0.3)]
            velocity=[SVector{D,T}(ntuple(d->T(0.02*(i-d)),D)) for i in 1:5]
            geometry=[SPHGeometry{D,T}(Particles=particle_struct_array(positions,T(1000);
                Density=T[1002,1003,1005,1001,1004],Velocity=velocity),GroupMarker=1,Type=Fluid)]
            constants=SimulationConstants{T}(D;dx=0.02,c₀=20,g=0)
            kernel=SPHKernelInstance{D,T}(WendlandC2();h=T(0.04))
            results=map((false,true)) do images
                meta=SimulationMetaData{D,T,NoShifting,NoKernelOutput,NoMDBC,NoLog}(
                    SimulationName="ImageSources",SaveLocation=tempdir(),Periodicity=periodic,
                    GPUDoublePosition=true,GPUCellSubdivision=R,GPUBoundaryForces=false)
                scheme=DualSPHysicsSymplectic(;domain_min=(-1.,-1.,-1.),domain_max=(2.,2.,2.),periodic_images=images)
                meta.TimeSteppingMode=scheme
                gpu=upload_particles(AllocateDataStructures(geometry,meta),meta)
                copyto!(gpu.Type,[Fluid,Fluid,Moving,Fixed,Frozen])
                sup=GPUSupportArrays{D,T}(gpu,meta)
                cl=CellListWorkspace{D,Float64}(5;reach=R,periodicity=periodic)
                CL.rebuild_cell_list!(gpu,cl,kernel.H⁻¹;support=sup,constants,kernel)
                function evaluate(x,v,rho)
                    dt=CL.dual_force_stage!(x,v,rho,sup.PosCells,gpu,cl,sup,kernel,constants,
                        FourtakasDensityDiffusion(),ArtificialViscosity(),meta,SPHExampleGPU.GPUStepState.HostStep(0.001,0.0))
                    order=sortperm(Array(gpu.ID))
                    (;dt,acceleration=Array(gpu.Acceleration)[order],rate=Array(sup.dρdtI)[order],
                        viscous=Array(sup.dual_state.viscous)[order])
                end
                initial=evaluate(gpu.Position,gpu.Velocity,gpu.Density)
                # A continuous predictor crosses the seam. Its velocity and density
                # differ from the original state, including the moving wall.
                xp=CuArray(Array(gpu.Position) .+ Ref(point(-0.02,0.0)))
                vp=CuArray(Array(gpu.Velocity) .* T(1.7))
                rp=CuArray(Array(gpu.Density) .+ T(2))
                predictor=evaluate(xp,vp,rp)
                if images
                    workspace=sup.dual_state.images
                    @test only(Array(workspace.count))==9
                    @test only(Array(workspace.invalid))==0
                    @test length(unique(Array(workspace.targets)))==5
                    @test length(gpu)==5
                    dense=workspace.sorted
                    targets=Array(workspace.targets)
                    @test Array(dense.Density)[targets] == Array(rp)
                    @test Array(dense.Velocity)[targets] == Array(vp)
                    @test Array(dense.Type)[targets] == Array(gpu.Type)
                    broken=copy(xp)
                    copyto!(broken,fill(point(0.2,10.0),5))
                    @test_throws ArgumentError evaluate(broken,vp,rp)
                end
                (;initial,predictor)
            end
            for state in (:initial,:predictor)
                a,b=getproperty.(results,state)
                tolerance=T===Float32 ? 2e-4 : 2e-11
                @test b.dt ≈ a.dt rtol=tolerance
                @test b.acceleration ≈ a.acceleration rtol=tolerance atol=tolerance
                @test b.rate ≈ a.rate rtol=tolerance atol=tolerance
                @test b.viscous ≈ a.viscous rtol=tolerance atol=tolerance
            end
        end
    end
    @testset "periodic image allocation contracts" begin
        @test_throws ArgumentError GPUSupportArrays{3,Float32}(2;periodic_images=true)
        @test_throws ArgumentError GPUSupportArrays{3,Float32}(2;periodic=true,dual_time_stepping=true,
            periodic_images=true,cache_periodic_queries=true)
        images=CL.PeriodicImageWorkspace{3,Float32,Float64}(2)
        periodic=PeriodicBoundary{3}(2;min=0,max=1)
        kernel=SPHKernelInstance{3,Float32}(WendlandC2();h=0.04f0)
        @test_throws ArgumentError CL.initialize_periodic_images!(images,periodic,DualSPHysicsSymplectic(),kernel)
        narrow=PeriodicBoundary{3}(2;min=0,max=0.1)
        @test_throws ArgumentError CL.initialize_periodic_images!(images,narrow,
            DualSPHysicsSymplectic(domain_min=(-1.,-1.,-1.),domain_max=(1.,1.,1.)),kernel)
    end
    @testset "source failure stops integration and survives batch grid checks" begin
        periodic=PeriodicBoundary{2}(1;min=0,max=1,shift=(0,0.2))
        geometry=[SPHGeometry{2,Float32}([SVector(0.99,0.2),SVector(0.02,0.4)];Density=1000,GroupMarker=1,Type=Fluid)]
        meta=SimulationMetaData{2,Float32}(SimulationName="InvalidSources",SaveLocation=tempdir(),Periodicity=periodic)
        constants=SimulationConstants{Float32}(2;dx=0.02,c₀=20)
        kernel=SPHKernelInstance{2,Float32}(WendlandC2();h=0.04f0)
        gpu=upload_particles(AllocateDataStructures(geometry,meta),meta)
        sup=GPUSupportArrays{2,Float32}(gpu,meta;kernel)
        cl=CellListWorkspace{2,Float32}(2;periodicity=periodic)
        CL.rebuild_cell_list!(gpu,cl,kernel.H⁻¹;support=sup,constants,kernel)
        CL.configure_periodic_images!(sup.PeriodicImages,periodic,cl.grid,kernel)
        state=SPHExampleGPU.GPUStepState.StepState{Float32}()
        ctx=(;gpu,sup,cl,SimKernel=kernel,SimConstants=constants,SimDensityDiffusion=ComplexDensityDiffusion(),
            SimViscosity=ArtificialViscosity(),FlagKernel=Val(false),FlagShift=Val(false),threads=128,lanes=Val(1),bforces=Val(true))
        fill!(gpu.Acceleration,SVector(3f0,4f0))
        broken=CuArray([SVector(0.5f0,100f0),SVector(0.5f0,100f0)])
        CL.launch_solver_interactions!(ctx,broken,gpu.Density,gpu.Velocity,sup.PosCells,state)
        SPHExampleGPU.GPUStepState.readback!(state)
        @test state.ih[SPHExampleGPU.GPUStepState.I_STOP] == SPHExampleGPU.GPUStepState.STOP_PERIODIC_IMAGES
        @test Array(gpu.Acceleration) == fill(SVector(3f0,4f0),2)
        copyto!(gpu.Position,[SVector(1.01f0,0.2f0),SVector(0.02f0,0.4f0)])
        GRID.prepare_cell_grid!(cl,gpu.Position,kernel.H⁻¹;step=state,periodic_state=CL.periodic_particle_state(gpu,nothing))
        SPHExampleGPU.GPUStepState.readback!(state)
        @test state.ih[SPHExampleGPU.GPUStepState.I_STOP] == SPHExampleGPU.GPUStepState.STOP_PERIODIC_IMAGES
        @test only(Array(sup.PeriodicImages.builds)) == 1
    end
    @testset "torus search finds every periodic pair with stale bins ($(D)D, R=$R, Rx=$Rx)" for
            (D, R, Rx) in ((2, 1, 4), (2, 2, 2), (3, 1, 4)), drift in (0.0f0, 0.2f0)
        T = Float32
        lower = SVector{D,T}(ntuple(d -> (-0.31f0, 0.113f0, 0.2f0)[d], D))
        lengths = SVector{D,T}(ntuple(d -> (0.97f0, 0.713f0, 0.83f0)[d], D)) .* (D == 2 ? 1 : 0.6f0)
        dx = D == 2 ? 0.04f0 : 0.06f0; H = 3dx
        noise(k) = T(mod(sinpi(12.9898k) * 43758.5453, 1.0))
        cells_per_side = ntuple(d -> round(Int, lengths[d] / dx), D)
        points = [lower + SVector{D,T}(ntuple(d -> mod((I[d] - noise(17q + d)) * dx, lengths[d]), D)) for (q, I) in enumerate(vec(collect(CartesianIndices(cells_per_side))))]
        box = PeriodicBox{D,T}(Tuple(lower), Tuple(lower + lengths)); n = length(points)
        cl = CellListWorkspace{D,T}(n; reach = R, x_reach = Rx, periodicity = box)
        GRID.prepare_cell_grid!(cl, CuArray(points), inv(H)); GRID.sync_cell_grid!(cl)
        grid = cl.grid
        cells = [GRID.linear_cell(grid, GRID.cell_coords(x, GRID.bin_scale(grid, inv(H)))) for x in points]
        order = sortperm(cells); points = points[order]; cells = Int32.(cells[order])
        starts = zeros(Int32, prod(Int, grid.dims) + 2)
        foreach(c -> starts[c + 1] += 1, cells); cumsum!(starts, starts)
        # Drift without rebinning: only the overflow bound tells the search about it.
        moved = [x + drift * H / sqrt(T(D)) * SVector{D,T}(ntuple(d -> 2noise(31q + d) - 1, D)) for (q, x) in enumerate(points)]
        s = GRID.cell_size(grid, H)
        overflow = maximum(GRID.cell_overflow_distance(GRID.pos_cell(moved[i], cells[i], grid, s).rel, s) for i in 1:n)
        iterated = CUDA.zeros(SVector{D + 1,T}, n); direct = similar(iterated)
        CUDA.@sync @cuda threads = 128 blocks = cld(n, 128) torus_probe_kernel!(iterated, direct, CuArray(moved), CuArray(starts),
            grid, CuArray(cells), H, GK.TorusSearch(box, H, grid), CuArray(UInt32[reinterpret(UInt32, overflow), 0]), Int32(n))
        reference = map(1:n) do i
            sum(1:n) do j
                d = Float64.(moved[i]) - Float64.(moved[j])
                d -= lengths .* round.(d ./ lengths)
                i != j && dot(d, d) <= Float64(H)^2 ? SVector{D + 1,Float64}(1.0, d...) : zero(SVector{D + 1,Float64})
            end
        end
        for found in (Array(iterated), Array(direct))
            @test first.(found) == first.(reference)
            @test maximum(norm.(found .- reference)) < 1e-4 * H * maximum(first, reference)
        end
    end
    @testset "torus search matches periodic images with fused conservative pressure ($(D)D)" for D in (2, 3)
        side = D == 2 ? 20 : 9; dx = 1.0 / side
        c = SimulationConstants{Float32}(D; dx, ρ₀ = 1000.0, g = 0.0, c₀ = 10.0, δᵩ = 0.1, CFL = 0.2)
        k = SPHKernelInstance{D,Float32}(WendlandC2(); h = Float32((D == 2 ? 2.0 : 1.5) * dx))
        lattice = vec(collect(Iterators.product(ntuple(_ -> 0:(side - 1), D)...)))
        points = [SVector{D,Float64}(ntuple(d -> mod((I[d] + 0.5 + 0.15sin(3.1q + 1.7d)) * dx, 1.0), D)) for (q, I) in enumerate(lattice)]
        velocity = [SVector{D,Float32}(ntuple(d -> d == 1 ? sinpi(2x[1]) * cospi(2x[2]) : d == 2 ? -cospi(2x[1]) * sinpi(2x[2]) : 0.0, D)) for x in points]
        density = [Float32(1000.0 * (1.0 + 0.07 * 0.25 * (cospi(4x[1]) + cospi(4x[2])))^(1 / 7)) for x in points]
        geometry = [SPHGeometry{D,Float32}(Particles = particle_struct_array(points, 1000.0f0; Velocity = velocity, Density = density), GroupMarker = 1, Type = Fluid)]
        pressure = ConservativePressure(; iterations = 2, apply_to_density = false, bulk_viscosity = 0.5,
            shifting_pressure_coeff = 0.001, shifting_flow_coeff = 16.0, shifting_mode = :conservative_ale,
            velocity_filter = 0.1, volume_conservation = 1.0, uniform_initial_volume = true)
        run_box(images; scheme = SymplecticTimeStepping()) = mktempdir() do save
            meta = SimulationMetaData{D,Float32,NoShifting,NoKernelOutput,NoMDBC,NoLog}(SimulationName = "TorusParity", SaveLocation = save,
                SimulationTime = 0.05, OutputTimes = 0.05, OutputVariables = ["Velocity", "Density"], Periodicity = PeriodicBox{D}(ntuple(_ -> 0.0, D), ntuple(_ -> 1.0, D)),
                GPUPeriodicImages = images, GPUDoublePosition = false, GPUBoundaryForces = false, GPUCacheInteractionFields = true,
                GPUFuseCorrector = true, ExportSingleVTKHDF = true, VisualizeInParaview = false, OpenLogFile = false)
            host = AllocateDataStructures(geometry, meta); logger = SimulationLogger(save)
            try
                result = redirect_stdout(devnull) do
                    RunSimulation(; SimGeometry = geometry, SimMetaData = meta, SimConstants = c, SimKernel = k, SimLogger = logger,
                        SimParticles = host, SimViscosity = Laminar(ν₀ = 0.01), SimDensityDiffusion = AntuonoDensityDiffusion(),
                        SimTimeStepping = scheme, SimConservativePressure = scheme isa SymplecticTimeStepping ? pressure : nothing)
                end
                return host[sortperm(host.ID)], meta.Iteration, result.configuration.effective
            finally
                isopen(logger.LoggerIo) && close(logger.LoggerIo)
            end
        end
        images, image_steps, _ = run_box(true)
        torus, torus_steps, effective = run_box(false)
        @test effective.torus_search && effective.fuse_predictor && effective.fuse_corrector
        @test image_steps == torus_steps
        @test maximum(d -> norm(d .- round.(d)), images.Position .- torus.Position) < 1e-4dx
        @test maximum(norm.(images.Velocity .- torus.Velocity)) < 2e-4
        @test maximum(abs.(images.Density .- torus.Density)) < 2e-3
        @test_throws "SymplecticTimeStepping" run_box(false; scheme = RK4TimeStepping())
    end
    @testset "bulk viscosity damps box-scale sound at its continuum rate (periodic images = $images)" for images in (true, false)
        side = 128; rows = 16; dx = 1 / side; α = 0.5; c₀ = 10.0; amplitude = 0.01; duration = 0.5
        c = SimulationConstants{Float32}(2; dx, ρ₀ = 1000.0, g = 0.0, c₀, δᵩ = 0.1, CFL = 0.4)
        k = SPHKernelInstance{2,Float32}(WendlandC2(); h = Float32(2dx))
        points = [SVector((i + 0.5) * dx, (j + 0.5) * dx) for i in 0:(side - 1) for j in 0:(rows - 1)]
        velocity = [SVector{2,Float32}(amplitude * sinpi(2x[1]), 0) for x in points]
        geometry = [SPHGeometry{2,Float32}(Particles = particle_struct_array(points, 1000.0f0; Velocity = velocity), GroupMarker = 1, Type = Fluid)]
        host = mktempdir() do save
            meta = SimulationMetaData{2,Float32,NoShifting,NoKernelOutput,NoMDBC,NoLog}(SimulationName = "Sound", SaveLocation = save,
                SimulationTime = duration, OutputTimes = duration, OutputVariables = ["Velocity", "Density"], Periodicity = PeriodicBox{2}((0.0, 0.0), (1.0, rows * dx)),
                GPUPeriodicImages = images, GPUDoublePosition = false, GPUBoundaryForces = false, ExportSingleVTKHDF = true, VisualizeInParaview = false, OpenLogFile = false)
            particles = AllocateDataStructures(geometry, meta); logger = SimulationLogger(save)
            try
                redirect_stdout(devnull) do
                    RunSimulation(; SimGeometry = geometry, SimMetaData = meta, SimConstants = c, SimKernel = k, SimLogger = logger, SimParticles = particles,
                        SimViscosity = ZeroViscosity(), SimDensityDiffusion = AntuonoDensityDiffusion(), SimTimeStepping = SymplecticTimeStepping(),
                        SimConservativePressure = ConservativePressure(; iterations = 2, apply_to_density = false, bulk_viscosity = α))
                end
                particles
            finally
                isopen(logger.LoggerIo) && close(logger.LoggerIo)
            end
        end
        # Velocity and pressure are a quarter period apart, so their combined amplitude has no phase.
        x = first.(host.Position); mode(f) = 2sum(f) / length(f)
        wave = hypot(mode(first.(host.Velocity) .* sinpi.(2 .* x)), mode(c₀ .* (host.Density ./ 1000 .- 1) .* cospi.(2 .* x)))
        @test log(amplitude / wave) ≈ 0.5 * α * c₀ * k.h * (2π)^2 * duration rtol = 0.03
    end
    @testset "periodic image fused predictor and corrector parity (PeriodicBox + ConsistentShifting + TIC)" begin
        n_side = 16; L = 1.0; dx = L / n_side
        c = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 0.0, c₀ = 20.0, δᵩ = 0.1, CFL = 0.25)
        k = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(1.5 * dx))
        pts = SVector{2, Float64}[]; vels = SVector{2, Float32}[]; rhos = Float32[]
        for j in 0:(n_side - 1), i in 0:(n_side - 1)
            x = (i + 0.5) * dx; y = (j + 0.5) * dx
            push!(pts, SVector(x, y))
            push!(vels, SVector{2, Float32}(-cos(2pi * x) * sin(2pi * y), sin(2pi * x) * cos(2pi * y)))
            p = -0.25 * c.ρ₀ * (cos(4pi * x) + cos(4pi * y))
            push!(rhos, Float32(c.ρ₀ * (1.0 + p / c.Cb)^(1.0 / c.γ)))
        end
        geom = [SPHGeometry{2, Float32}(Particles = StructArray((; Position = pts, Velocity = vels, Density = rhos)),
            GroupMarker = 1, Type = Fluid)]
        pbox = PeriodicBox{2}((0.0, 0.0), (L, L))
        function run_tgv_fuse(scheme; fp::Bool, fc::Bool)
            mktempdir() do save
                meta = SimulationMetaData{2, Float32, ConsistentShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "TGVFuse", SaveLocation = save, SimulationTime = 0.02,
                    OutputTimes = 0.02, OutputVariables = String[], GPUDoublePosition = false,
                    Periodicity = pbox, GPUPeriodicImages = true, GPULanesPerParticle = 1,
                    GPUTensileInstabilityControl = true, GPUFusePredictor = fp, GPUFuseCorrector = fc,
                    GPUBoundaryForces = false, ExportSingleVTKHDF = true,
                    VisualizeInParaview = false, OpenLogFile = false,
                )
                host = AllocateDataStructures(geom, meta); logger = SimulationLogger(save)
                try
                    res = redirect_stdout(devnull) do
                        RunSimulation(SimGeometry = geom, SimMetaData = meta, SimConstants = c, SimKernel = k,
                            SimLogger = logger, SimParticles = host, SimViscosity = Laminar(ν₀ = 0.01),
                            SimDensityDiffusion = ZeroGravityLinearDensityDiffusion(), SimTimeStepping = scheme)
                    end
                    return host, meta.Iteration, res.configuration.effective
                finally
                    isopen(logger.LoggerIo) && close(logger.LoggerIo)
                end
            end
        end
        for scheme in (SymplecticTimeStepping(), SingleNeighborTimeStepping())
            hu, su, cu = run_tgv_fuse(scheme; fp = false, fc = false)
            hf, sf, cf = run_tgv_fuse(scheme; fp = true,  fc = true)
            @test !cu.fuse_predictor && !cu.fuse_corrector && cu.periodic_images
            @test cf.fuse_corrector && cf.periodic_images && cf.tensile_instability_control
            @test (scheme isa SymplecticTimeStepping) == cf.fuse_predictor
            @test su == sf
            i1 = sortperm(hu.ID); i2 = sortperm(hf.ID)
            @test maximum(i -> norm(hu.Position[i1[i]] - hf.Position[i2[i]]), eachindex(i1)) < 1e-4
            @test maximum(i -> abs(hu.Density[i1[i]] - hf.Density[i2[i]]), eachindex(i1)) < 5e-2
        end
    end
end
end
