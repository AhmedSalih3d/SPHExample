module VariableResolutionSolverTests
using Test, SPHExampleGPU, CUDA, StaticArrays, StructArrays, HDF5, LinearAlgebra
const VR = SPHExampleGPU.VariableResolution
include(joinpath(@__DIR__,"..","example","VResolutionDamBreak2d","Setup.jl"))

struct ScaledLinearDiffusion{T} <: SPHDensityDiffusion
    scale::T
end

@inline function SPHExampleGPU.compute_density_diffusion(model::ScaledLinearDiffusion,args...)
    first,second = compute_density_diffusion(LinearDensityDiffusion(),args...)
    return model.scale*first,model.scale*second
end

function moving_case()
    case = vresolution_dambreak_case(dx=0.05,region=VariableResolutionBox((0.5,-0.3),(1.8,1.5)))
    for level in (case.coarse,case.fine)
        fluid = level.geometry[2]
        data = StructArray((;Position=fluid.Particles.Position,Density=fluid.Particles.Density,
            Velocity=fill(SVector(1f0,0f0),length(fluid.Particles))))
        level.geometry[2] = SPHGeometry{2,Float32}(;Particles=data,Type=Fluid,GroupMarker=2)
    end
    return case
end

function run_case(case; single=true,graphs=true,clip=true,duration=0.003,output_times=[0.001,0.002],
        scheme=SymplecticTimeStepping(),diffusion=LinearDensityDiffusion(),viscosity=ArtificialViscosity(),boundary=SimpleMDBC,
        damping=nothing,include_buffers=false,grid=false,logging=false,particle_setup=identity,kwargs...)
    directory = mktempdir()
    config = VariableResolutionConfig(case.region;fine_geometry=case.fine.geometry,
        fine_constants=case.fine.constants,fine_kernel=case.fine.kernel,particle_reserve=2048,include_buffers)
    L = logging ? StoreLog : NoLog
    T = typeof(case.coarse.constants.dx)
    variables = ["Velocity","Density","Pressure","Acceleration","Type","ID","GroupMarker","Resolution","Spacing","Mass","Owned","IsBuffer"]
    boundary === SimpleMDBC && push!(variables,"GhostPoints")
    meta = SimulationMetaData{2,T,NoShifting,NoKernelOutput,boundary,L}(;
        SimulationName="MetadataRefinement",SaveLocation=directory,SimulationTime=duration,OutputTimes=output_times,
        VariableResolution=config,GPUUseGraph=graphs,GPUClipTimeStepToOutput=clip,GPUMaxStepsPerSync=16,
        ExportSingleVTKHDF=single,ExportGridCells=grid,VisualizeInParaview=false,OpenLogFile=false,
        OutputVariables=variables,kwargs...)
    particles = AllocateDataStructures(case.coarse.geometry,meta)
    particle_setup(particles)
    logger = SimulationLogger(directory)
    result = try
        redirect_stdout(devnull) do
            RunSimulation(;SimGeometry=case.coarse.geometry,SimMetaData=meta,SimConstants=case.coarse.constants,
                SimKernel=case.coarse.kernel,SimParticles=particles,SimLogger=logger,
                SimViscosity=viscosity,SimDensityDiffusion=diffusion,
                SimTimeStepping=scheme,SimDamping=damping)
        end
    finally
        isopen(logger.LoggerIo) && close(logger.LoggerIo)
    end
    return (;result,meta,particles,directory)
end

function isolated_domains(::Type{T}; gravity=9.81) where T
    region = VariableResolutionBox((2,-1),(4,1))
    function level(dx,positions,density)
        constants = SimulationConstants{T}(2;dx,c₀=45,γ=7,g=gravity)
        kernel = SPHKernelInstance{2,T}(WendlandC2();h=T(1.5dx))
        geometry = [SPHGeometry{2,T}(positions;Density=T.(density),Type=Fluid,GroupMarker=2)]
        return (;constants,kernel,geometry)
    end
    coarse = level(0.05,[SVector(0.2,0.5),SVector(0.25,0.5)],[1010,1000])
    fine = level(0.025,[SVector(3.0,0.3),SVector(3.025,0.3)],[1000,1005])
    return (;coarse,fine,region)
end

function uniform_step(level,scheme)
    T = typeof(level.constants.dx)
    directory = mktempdir()
    meta = SimulationMetaData{2,T,NoShifting,NoKernelOutput,SimpleMDBC,NoLog}(
        SimulationName="UniformStep",SaveLocation=directory,SimulationTime=0.0001,OutputTimes=0.0001,
        GPUDoublePosition=true,GPUClipTimeStepToOutput=true,GPULanesPerParticle=1,GPUXCellSubdivision=1,
        GPUInteractionFastMath=false,GPUBoundaryForces=false,VisualizeInParaview=false,OpenLogFile=false)
    particles = AllocateDataStructures(level.geometry,meta)
    logger = SimulationLogger(directory)
    try
        redirect_stdout(devnull) do
            RunSimulation(;SimGeometry=level.geometry,SimMetaData=meta,SimConstants=level.constants,
                SimKernel=level.kernel,SimParticles=particles,SimLogger=logger,
                SimViscosity=ArtificialViscosity(),SimDensityDiffusion=LinearDensityDiffusion(),SimTimeStepping=scheme)
        end
    finally
        isopen(logger.LoggerIo) && close(logger.LoggerIo)
    end
    @test meta.Iteration == 1
    return particles
end

@testset "metadata refinement configuration" begin
    case = vresolution_dambreak_case(dx=0.05)
    config = VariableResolutionConfig(case.region;fine_geometry=case.fine.geometry)
    @test_throws ArgumentError VariableResolutionConfig(case.region;fine_geometry=[])
    @test_throws ArgumentError VariableResolutionConfig(case.region;fine_geometry=case.fine.geometry,particle_reserve=0)
    @test_throws ArgumentError SimulationMetaData{3,Float32}(SimulationName="bad",SaveLocation=".",VariableResolution=config)
    meta = SimulationMetaData{2,Float32}(SimulationName="metadata",SaveLocation=".")
    @test meta.VariableResolution === nothing
    meta.VariableResolution = config
    @test position_float_type(meta) === Float32
    @test host_position_float_type(meta) === Float64
    meta.GPUDoublePosition = true
    @test position_float_type(meta) === Float64
    meta.GPUDoublePosition = false
    meta.TimeSteppingMode = DualSPHysicsSymplectic()
    @test position_float_type(meta) === Float64
    meta.TimeSteppingMode = SymplecticTimeStepping()
    fine,kernel = VR.fine_resolution_parameters(config,case.coarse.constants,case.coarse.kernel)
    @test fine.dx == case.fine.constants.dx
    @test fine.m₀ == case.fine.constants.m₀
    @test fine.c₀ == case.coarse.constants.c₀
    @test kernel.h == case.fine.kernel.h
    @test kernel.η² ≈ case.fine.kernel.η²
    meta.OutputVariables = ["Mass","Resolution"]
    @test resolve_output_variables!(meta) == ["Mass","Resolution"]
    meta.VariableResolution = nothing
    @test_throws ArgumentError resolve_output_variables!(meta)
    @test length(sprint(show,config)) < 500

    meta_shift = SimulationMetaData{2,Float32,PlanarShifting,NoKernelOutput,SimpleMDBC,NoLog}(
        SimulationName="metadata_shift",SaveLocation=".",VariableResolution=config)
    @test meta_shift.VariableResolution === config
    bg_coarse = SimulationConstants{Float32}(2; dx=case.coarse.constants.dx, c₀=case.coarse.constants.c₀, BackgroundPressure=1500)
    fine_bg, _ = VR.fine_resolution_parameters(config, bg_coarse, case.coarse.kernel)
    @test fine_bg.BackgroundPressure == Float32(1500)
    bad_fine = SimulationConstants{Float32}(2; dx=case.fine.constants.dx, c₀=case.fine.constants.c₀, BackgroundPressure=500)
    bad_cfg = VariableResolutionConfig(case.region; fine_geometry=case.fine.geometry, fine_constants=bad_fine)
    @test_throws ArgumentError VR.fine_resolution_parameters(bad_cfg, bg_coarse, case.coarse.kernel)
end

@testset "readable variable-resolution example uses the normal API" begin
    mktempdir() do directory
        scope = Module(gensym(:ReadableResolutionExample))
        Core.eval(scope,quote
            captured = Ref{Any}(nothing)
            RunSimulation(;kwargs...) = (captured[] = (;kwargs...))
        end)
        path = joinpath(@__DIR__,"..","example","VResolutionDamBreak2d.jl")
        source = replace(read(path,String),r"SaveLocation\s*=\s*joinpath\([^\n]+" => "SaveLocation = $(repr(directory)),")
        redirect_stdout(devnull) do
            Base.include_string(scope,source,path)
        end
        inputs = Base.invokelatest(getproperty,scope,:captured)[]
        @test inputs.SimDensityDiffusion isa LinearDensityDiffusion
        @test inputs.SimTimeStepping isa SymplecticTimeStepping
        @test inputs.SimConstants.γ == 7
        @test inputs.SimMetaData.VariableResolution isa VariableResolutionConfig
        config = inputs.SimMetaData.VariableResolution
        @test config.fine_constants === nothing
        constants,kernel = VR.fine_resolution_parameters(config,inputs.SimConstants,inputs.SimKernel)
        @test constants.dx == inputs.SimConstants.dx/config.region.ratio
        @test constants.Cb === inputs.SimConstants.Cb
        @test !isopen(inputs.SimLogger.LoggerIo)
        reference = vresolution_dambreak_case(γ=7)
        for (geometry,expected) in ((inputs.SimGeometry,reference.coarse.geometry),
                (inputs.SimMetaData.VariableResolution.fine_geometry,reference.fine.geometry))
            @test getproperty.(geometry,:Type) == [Fixed,Fluid]
            for (actual,wanted) in zip(geometry,expected)
                @test actual.Particles.Position == wanted.Particles.Position
                @test actual.Particles.Density ≈ wanted.Particles.Density rtol=eps(Float32)
            end
        end
        @test isfile(joinpath(directory,"DamBreak2D_VRes_Geometry.vtkhdf"))
    end
end

if CUDA.functional()
    @testset "scripted helper model and timestep selection" begin
        for options in ((;),(;density_diffusion=ZeroDensityDiffusion(),time_stepping=SingleNeighborTimeStepping()))
            result = redirect_stdout(devnull) do
                run_vresolution_dambreak_solver(;dx=0.05,duration=0.0001,output_interval=0.0001,
                    save_location=mktempdir(),options...)
            end
            @test result.final_state.complete
            @test result.configuration.effective.density_diffusion_model === typeof(get(options,:density_diffusion,LinearDensityDiffusion()))
            @test result.configuration.effective.time_stepping === typeof(get(options,:time_stepping,SymplecticTimeStepping()))
        end
    end

    @testset "normal viscosity selection and DBC boundaries" begin
        case = moving_case()
        for (i,level) in enumerate((case.coarse,case.fine))
            particles = level.geometry[2].Particles
            for j in eachindex(particles.Position)
                particles.Velocity[j] = SVector(particles.Position[j][1] < (i == 1 ? 0.25 : 0.8) ? 1f0 : -1f0,0f0)
            end
        end
        states = Dict()
        for viscosity in (ZeroViscosity(),ArtificialViscosity(boundary_factor=0),Laminar(),LaminarSPS())
            direct = run_case(case;viscosity,graphs=false,duration=0.0001,output_times=0.0001)
            graph = run_case(case;viscosity,duration=0.0001,output_times=0.0001)
            @test graph.result.configuration.effective.viscosity_model === typeof(viscosity)
            for field in (:Position,:Velocity,:Density,:Acceleration)
                @test getproperty(direct.particles,field) == getproperty(graph.particles,field)
            end
            states[typeof(viscosity)] = graph.particles.Velocity
        end
        @test states[ZeroViscosity] != states[ArtificialViscosity]
        @test_throws ArgumentError run_case(case;scheme=DualSPHysicsSymplectic(),viscosity=Laminar())

        dbc_case = vresolution_dambreak_case(dx=0.05,γ=7)
        for level in (dbc_case.coarse,dbc_case.fine)
            wall = level.geometry[1]
            level.geometry[1] = SPHGeometry{2,Float32}(wall.Particles.Position;
                Density=wall.Particles.Density,Type=Fixed,GroupMarker=1)
        end
        direct = run_case(dbc_case;boundary=NoMDBC,graphs=false)
        graph = run_case(dbc_case;boundary=NoMDBC)
        @test graph.result.configuration.effective.boundary_mode === NoMDBC
        for field in (:Position,:Velocity,:Density,:Acceleration)
            @test getproperty(direct.particles,field) == getproperty(graph.particles,field)
        end
    end

    @testset "normal timestep schemes reuse ordinary solver numerics" begin
        for T in (Float32,Float64), scheme in (SymplecticTimeStepping(),SingleNeighborTimeStepping())
            case = isolated_domains(T)
            run = run_case(case;scheme,duration=0.0001,output_times=0.0001,
                GPUDoublePosition=true,GPUXCellSubdivision=1,GPUInteractionFastMath=false)
            @test run.meta.Iteration == 1
            @test run.result.configuration.effective.time_stepping === typeof(scheme)
            for (actual,level) in zip(run.result.final_state.resolution,(case.coarse,case.fine))
                expected = uniform_step(level,scheme)
                order = sortperm(actual.Position;by=first)
                reference_order = sortperm(expected.Position;by=first)
                for field in (:Position,:Velocity,:Density)
                    @test getproperty(actual,field)[order] == getproperty(expected,field)[reference_order]
                end
            end
        end
        case = vresolution_dambreak_case(dx=0.05,γ=7)
        direct = run_case(case;scheme=SingleNeighborTimeStepping(),graphs=false)
        graph = run_case(case;scheme=SingleNeighborTimeStepping())
        for field in (:Position,:Velocity,:Density,:Acceleration)
            @test getproperty(direct.particles,field) == getproperty(graph.particles,field)
        end
        reference = run_case(case;scheme=DualSPHysicsSymplectic(fast_math=false),duration=0.0001,output_times=0.0001)
        @test reference.meta.TotalTime == 0.0001
        strong_force = isolated_domains(Float32;gravity=1e8)
        single = run_case(strong_force;scheme=SingleNeighborTimeStepping(),duration=1e-5,output_times=1e-5)
        @test single.meta.Iteration > 1
        @test single.meta.TotalTime == 1e-5
    end

    @testset "selectable density diffusion in both resolution domains" begin
        case = moving_case()
        for (i,level) in enumerate((case.coarse,case.fine))
            target = i == 1 ? SVector(0.2,1.0) : SVector(0.8,0.8)
            particles = level.geometry[2].Particles
            particles.Density[argmin(sum(abs2,x-target) for x in particles.Position)] += 30
        end
        states = Dict()
        for diffusion in (ZeroDensityDiffusion(),ZeroGravityLinearDensityDiffusion(),LinearDensityDiffusion(),
                ComplexDensityDiffusion(),
                FourtakasDensityDiffusion(),FourtakasDensityDiffusion(full=true),ScaledLinearDiffusion(0f0),ScaledLinearDiffusion(2f0))
            direct = run_case(case;diffusion,graphs=false,duration=0.0001,output_times=0.0001)
            graph = run_case(case;diffusion,duration=0.0001,output_times=0.0001)
            @test graph.result.configuration.effective.density_diffusion_model === typeof(diffusion)
            @test graph.result.configuration.effective.density_diffusion_operator ===
                (diffusion isa ZeroDensityDiffusion ? :disabled : diffusion isa FourtakasDensityDiffusion ?
                    (diffusion.full ? :fourtakas_full : :fourtakas_inner) : :reference)
            for (a,b) in zip(graph.result.final_state.resolution,direct.result.final_state.resolution)
                for field in (:Position,:Velocity,:Density,:Acceleration)
                    @test getproperty(a,field) == getproperty(b,field)
                end
            end
            states[diffusion] = graph.result.final_state.resolution
        end
        for level in 1:2
            @test states[LinearDensityDiffusion()][level].Density != states[ZeroDensityDiffusion()][level].Density
            @test states[ScaledLinearDiffusion(0f0)][level].Density == states[ZeroDensityDiffusion()][level].Density
            @test states[ScaledLinearDiffusion(2f0)][level].Density != states[LinearDensityDiffusion()][level].Density
        end
    end

    @testset "normal solver metadata, schedules, output and result" begin
        case = vresolution_dambreak_case(dx=0.05)
        direct = run_case(case;graphs=false)
        graph = run_case(case;logging=true,GPUMDBCThreads=64,GPUMDBCLanesPerGhost=1)
        @test direct.result isa SPHExampleGPU.SimulationResult
        @test graph.result.final_state.particles === graph.particles
        @test graph.result.final_state.complete
        @test graph.result.termination_reason === :completed
        @test graph.meta.TotalTime == 0.003
        @test graph.result.diagnostics.output_frames == 4
        @test graph.result.configuration.execution.path === :cuda_graph
        @test direct.result.configuration.execution.path === :direct
        @test graph.result.configuration.effective.variable_resolution.method === :two_domain_mls
        @test graph.result.configuration.effective.density_diffusion_model === LinearDensityDiffusion
        @test direct.result.configuration.effective.mdbc_threads == 128
        @test graph.result.configuration.effective.mdbc_threads == 64
        @test graph.result.configuration.effective.mdbc_lanes_per_ghost == 1
        @test graph.result.configuration.effective.interaction_threads == 128
        @test graph.result.configuration.effective.async_output
        @test graph.result.configuration.effective.interaction_fastmath
        @test graph.result.configuration.effective.x_cell_subdivision == 4
        @test graph.result.configuration.effective.partitioned_cell_list
        @test graph.result.configuration.effective.position_type === Float32
        @test graph.result.configuration.effective.origin_shift
        @test graph.result.configuration.effective.pair_coordinates === :origin_shifted
        @test graph.result.configuration.effective.compact_buffers
        @test graph.result.diagnostics.frozen_particles == 0
        for field in (:Position,:Velocity,:Density,:ID,:Type,:Acceleration)
            @test getproperty(graph.particles,field) == getproperty(direct.particles,field)
        end
        @test graph.meta.Iteration == direct.meta.Iteration
        @test all(all(isfinite,a) for a in graph.particles.Acceleration)
        h5open(joinpath(graph.directory,"MetadataRefinement.vtkhdf"),"r") do file
            root = file["VTKHDF"]
            @test read(root["Steps/Values"]) == [0.,0.001,0.002,0.003]
            counts = read(root["NumberOfPoints"])
            @test length(counts) == 4
            @test size(root["Points"],2) == sum(counts)
            @test Set(keys(root["PointData"])) == Set(graph.meta.OutputVariables)
            @test all(==(1),read(root["PointData/Owned"]))
            @test all(isfinite,read(root["PointData/Pressure"]))
        end
        @test isfile(graph.result.diagnostics.resolution.history_path)
        log = read(joinpath(graph.directory,"SimulationOutput.log"),String)
        @test occursin("Variable resolution:",log)
        @test occursin("Simulation finished",log)
        overshoot = run_case(case;clip=false,duration=0.001,output_times=0.0005)
        @test overshoot.meta.TotalTime > 0.001
        @test overshoot.result.final_state.time == overshoot.meta.TotalTime
        @test_throws ArgumentError run_case(case;GPUCellSubdivision=2)
        @test_throws ArgumentError run_case(case;GPUFixedGrid=true)
        @test_throws ArgumentError run_case(case;GPUTimestepDiagnosticsEvery=1)
        f64 = run_case(vresolution_dambreak_case(dx=0.05,FloatType=Float64);duration=0.0001,output_times=0.0001)
        @test f64.meta.TotalTime == 0.0001
        @test f64.result.configuration.effective.pair_coordinates === :absolute
        edited = run_case(case;duration=0.0001,output_times=0.0001,
            particle_setup=p -> (p.GroupMarker[p.Type .== Fluid] .= 7))
        @test all(==(7),edited.particles.GroupMarker[edited.particles.Type .== Fluid])
    end

    @testset "creation changes normal single-file frame sizes" begin
        run = run_case(vresolution_dambreak_case(dx=0.05);duration=0.65,output_times=[0.2,0.45])
        @test sum(e[1] for e in run.result.diagnostics.resolution.events) > 0
        h5open(joinpath(run.directory,"MetadataRefinement.vtkhdf"),"r") do file
            root = file["VTKHDF"]
            counts = read(root["NumberOfPoints"])
            @test length(unique(counts)) > 1
            @test read(root["Steps/PointOffsets"]) == [0;cumsum(counts)[1:end-1]]
            @test length(root["PointData/ID"]) == sum(counts)
            offsets = read(root["Steps/PointOffsets"])
            ids = read(root["PointData/ID"])
            for i in eachindex(counts)
                @test length(unique(ids[offsets[i]+1:offsets[i]+counts[i]])) == counts[i]
            end
        end
    end

    @testset "normal damping, numbered frames, and current grid export" begin
        damping = DampingZone((-0.5,0.0),(0.0,0.0);overlimit=20,rate=100000)
        case = moving_case()
        run = run_case(case;single=false,duration=0.001,output_times=0.0005,
            damping,include_buffers=true,grid=true)
        @test run.result.diagnostics.output_frames == 3
        @test all(iszero,run.particles.Velocity[run.particles.Type .== Fluid])
        @test isfile(joinpath(run.directory,"MetadataRefinement.vtkhdf.series"))
        h5open(joinpath(run.directory,"MetadataRefinement_000003.vtkhdf"),"r") do file
            @test haskey(file,"VTKHDF/Particles/PointData/Resolution")
            @test haskey(file,"VTKHDF/DampingZones")
        end
        @test isfile(joinpath(run.directory,"CellGrid_MetadataRefinement_000003.vtkhdf"))
        h5open(joinpath(run.directory,"CellGrid_MetadataRefinement_000003.vtkhdf"),"r") do file
            occupied = unique(VR.cell_coords(x,case.coarse.kernel.H⁻¹) for x in run.particles.Position)
            @test only(read(file["VTKHDF/NumberOfCells"])) == length(occupied)
        end
        combined = run_case(case;duration=0.001,output_times=0.0005,damping)
        h5open(joinpath(combined.directory,"MetadataRefinement.vtkhdf"),"r") do file
            times = read(file["VTKHDF/Particles/Steps/Values"])
            @test times == read(file["VTKHDF/DampingZones/Steps/Values"])
            @test times == read(file["VTKHDF/DampingProfiles/Steps/Values"])
        end
    end

    @testset "variable-resolution fast-path configuration, parity, and async output" begin
        case2d = moving_case()
        config2d = VariableResolutionConfig(case2d.region; fine_geometry = case2d.fine.geometry,
            fine_constants = case2d.fine.constants, fine_kernel = case2d.fine.kernel)
        meta2d = SimulationMetaData{2,Float32,NoShifting,NoKernelOutput,SimpleMDBC,NoLog}(;
            SimulationName = "VResCfg2D", SaveLocation = tempdir(), VariableResolution = config2d)
        cfg2d = effective_configuration(meta2d, case2d.coarse.kernel, LinearDensityDiffusion(), ArtificialViscosity();
            particle_count = 100)
        @test cfg2d.effective.x_cell_subdivision == 4
        @test cfg2d.effective.partitioned_cell_list
        @test !cfg2d.effective.pack_vel_rho
        @test cfg2d.effective.interaction_fastmath
        @test cfg2d.effective.force_fusion
        @test cfg2d.effective.async_output
        @test !cfg2d.effective.boundary_forces

        meta2d_ref = SimulationMetaData{2,Float32,NoShifting,NoKernelOutput,SimpleMDBC,NoLog}(;
            SimulationName = "VResCfg2DRef", SaveLocation = tempdir(), VariableResolution = config2d,
            TimeSteppingMode = DualSPHysicsSymplectic())
        cfg2d_ref = effective_configuration(meta2d_ref, case2d.coarse.kernel, LinearDensityDiffusion(), ArtificialViscosity();
            particle_count = 100)
        @test cfg2d_ref.effective.x_cell_subdivision == 4
        @test !cfg2d_ref.effective.partitioned_cell_list
        @test !cfg2d_ref.effective.interaction_fastmath
        @test cfg2d_ref.effective.async_output
        @test any(f -> f.option === :GPUPartitionedCellList && f.reason === :variable_resolution_backend, cfg2d_ref.fallbacks)
        @test any(f -> f.option === :GPUInteractionFastMath && f.reason === :variable_resolution_backend, cfg2d_ref.fallbacks)

        box3d = VariableResolutionBox((-0.4,-0.4,-0.4),(0.4,0.4,0.4))
        dummy3d = [SPHGeometry{3,Float32}([SVector(0f0,0f0,0f0)]; Density = 1000f0, Type = Fluid, GroupMarker = 2)]
        cfg3d_vr = VariableResolutionConfig(box3d; fine_geometry = dummy3d)
        meta3d = SimulationMetaData{3,Float32,NoShifting,NoKernelOutput,UpdatedMDBC,NoLog}(;
            SimulationName = "VResCfg3D", SaveLocation = tempdir())
        meta3d.VariableResolution = cfg3d_vr
        k3d = SPHKernelInstance{3,Float32}(WendlandC2(); h = 0.05f0)
        eff3d = effective_configuration(meta3d, k3d, LinearDensityDiffusion(), Laminar(); particle_count = 100).effective
        @test eff3d.x_cell_subdivision == 4
        @test eff3d.partitioned_cell_list
        @test eff3d.pack_vel_rho
        @test eff3d.interaction_fastmath
        @test eff3d.async_output
        @test !eff3d.boundary_forces

        # 2D fast-path parity vs legacy toggles, and sync vs async bit-exactness
        legacy2d = run_case(case2d; duration = 0.003, output_times = [0.001, 0.002],
            GPUXCellSubdivision = 1, GPUPartitionedCellList = false, GPUInteractionFastMath = false, GPUAsyncOutput = false)
        fast2d_sync = run_case(case2d; duration = 0.003, output_times = [0.001, 0.002],
            GPUXCellSubdivision = 4, GPUPartitionedCellList = true, GPUInteractionFastMath = true, GPUAsyncOutput = false)
        fast2d_async = run_case(case2d; duration = 0.003, output_times = [0.001, 0.002],
            GPUXCellSubdivision = 4, GPUPartitionedCellList = true, GPUInteractionFastMath = true, GPUAsyncOutput = true)
        @test !legacy2d.result.configuration.effective.partitioned_cell_list
        @test legacy2d.result.configuration.effective.x_cell_subdivision == 1
        @test !legacy2d.result.configuration.effective.interaction_fastmath
        @test !legacy2d.result.configuration.effective.async_output
        @test fast2d_async.result.configuration.effective.partitioned_cell_list
        @test fast2d_async.result.configuration.effective.x_cell_subdivision == 4
        @test fast2d_async.result.configuration.effective.interaction_fastmath
        @test fast2d_async.result.configuration.effective.async_output
        # Async output must be bit-exact with synchronous output.
        for field in (:Position, :Velocity, :Density, :Acceleration, :ID, :Type)
            @test getproperty(fast2d_async.particles, field) == getproperty(fast2d_sync.particles, field)
        end
        @test read(fast2d_async.result.diagnostics.resolution.history_path, String) ==
              read(fast2d_sync.result.diagnostics.resolution.history_path, String)
        # Fast-path physics closely matches legacy settings.
        ord_l = sortperm(legacy2d.particles.ID)
        ord_f = sortperm(fast2d_async.particles.ID)
        @test legacy2d.particles.ID[ord_l] == fast2d_async.particles.ID[ord_f]
        @test maximum(norm.(legacy2d.particles.Position[ord_l] .- fast2d_async.particles.Position[ord_f])) < 1e-6
        @test maximum(norm.(legacy2d.particles.Velocity[ord_l] .- fast2d_async.particles.Velocity[ord_f])) < 5e-4
        @test maximum(abs.(legacy2d.particles.Density[ord_l] .- fast2d_async.particles.Density[ord_f])) < 5e-2

        # 3D UpdatedMDBC VRes with VelRho4, Rx=4, partitioned cell lists, GhostQueryCache, fastmath, and async output
        function run_3d_vr(; fast::Bool, async::Bool)
            dx_c = 0.08f0
            dx_f = 0.04f0
            c_c = SimulationConstants{Float32}(3; dx = dx_c, ρ₀ = 1000f0, g = 9.81f0, c₀ = 20f0, CFL = 0.2f0, δᵩ = 0.1f0)
            k_c = SPHKernelInstance{3,Float32}(WendlandC2(); h = dx_c)
            c_f = SimulationConstants{Float32}(3; dx = dx_f, ρ₀ = 1000f0, g = 9.81f0, c₀ = 20f0, CFL = 0.2f0, δᵩ = 0.1f0)
            k_f = SPHKernelInstance{3,Float32}(WendlandC2(); h = dx_f)
            region3 = VariableResolutionBox((-0.24, -0.24, -0.24), (0.24, 0.24, 0.24))
            function make_3d_box(dx, lo, hi, wall_z)
                fl = [SVector{3,Float64}(x, y, z) for x in lo:dx:hi for y in lo:dx:hi for z in (wall_z + dx):dx:0.16]
                wl = [SVector{3,Float64}(x, y, wall_z) for x in (lo - dx):dx:(hi + dx) for y in (lo - dx):dx:(hi + dx)]
                gp = [w + SVector(0.0, 0.0, 0.5 * Float64(dx)) for w in wl]
                gn = fill(SVector{3,Float32}(0f0, 0f0, 0.5f0 * dx), length(wl))
                return [
                    SPHGeometry{3,Float32}(; Particles = particle_struct_array(wl, 1000f0; GhostPoints = gp, GhostNormals = gn), Type = Fixed, GroupMarker = 1),
                    SPHGeometry{3,Float32}(fl; Density = 1000f0, Type = Fluid, GroupMarker = 2),
                ]
            end
            g_c = make_3d_box(dx_c, -0.40, 0.40, -0.40)
            g_f = make_3d_box(dx_f, -0.32, 0.32, -0.32)
            cfg3 = VariableResolutionConfig(region3; fine_geometry = g_f, fine_constants = c_f, fine_kernel = k_f, particle_reserve = 2048)
            dir = mktempdir()
            m3 = SimulationMetaData{3,Float32,NoShifting,NoKernelOutput,UpdatedMDBC,NoLog}(;
                SimulationName = "VRes3D", SaveLocation = dir, SimulationTime = 0.004, OutputTimes = [0.002, 0.004],
                GPUUseGraph = true, GPUClipTimeStepToOutput = true, GPUMaxStepsPerSync = 8,
                GPUXCellSubdivision = fast ? 4 : 1, GPUPartitionedCellList = fast, GPUPackVelRho = fast,
                GPUInteractionFastMath = fast, GPUAsyncOutput = async,
                ExportSingleVTKHDF = true, VisualizeInParaview = false, OpenLogFile = false,
                OutputVariables = ["Velocity", "Density", "Pressure", "Type", "ID", "Resolution"])
            m3.VariableResolution = cfg3
            p3 = AllocateDataStructures(g_c, m3)
            log3 = SimulationLogger(dir)
            r3 = try
                redirect_stdout(devnull) do
                    RunSimulation(; SimGeometry = g_c, SimMetaData = m3, SimConstants = c_c, SimKernel = k_c,
                        SimParticles = p3, SimLogger = log3, SimViscosity = Laminar(),
                        SimDensityDiffusion = LinearDensityDiffusion(), SimTimeStepping = SymplecticTimeStepping())
                end
            finally
                isopen(log3.LoggerIo) && close(log3.LoggerIo)
            end
            return (; result = r3, particles = p3)
        end

        r3_leg = run_3d_vr(; fast = false, async = false)
        r3_sync = run_3d_vr(; fast = true, async = false)
        r3_async = run_3d_vr(; fast = true, async = true)
        @test r3_async.result.configuration.effective.x_cell_subdivision == 4
        @test r3_async.result.configuration.effective.partitioned_cell_list
        @test r3_async.result.configuration.effective.pack_vel_rho
        @test r3_async.result.configuration.effective.interaction_fastmath
        @test r3_async.result.configuration.effective.async_output
        for field in (:Position, :Velocity, :Density, :ID, :Type)
            @test getproperty(r3_async.particles, field) == getproperty(r3_sync.particles, field)
        end
        o_l = sortperm(r3_leg.particles.ID)
        o_f = sortperm(r3_async.particles.ID)
        @test r3_leg.particles.ID[o_l] == r3_async.particles.ID[o_f]
        @test maximum(norm.(r3_leg.particles.Position[o_l] .- r3_async.particles.Position[o_f])) < 1e-6
        @test maximum(norm.(r3_leg.particles.Velocity[o_l] .- r3_async.particles.Velocity[o_f])) < 1e-4
        @test maximum(abs.(r3_leg.particles.Density[o_l] .- r3_async.particles.Density[o_f])) < 1e-2
    end

    @testset "per-box GPUOriginShift, compact buffers, and predictor-free VRISPH" begin
        # 1. Alias-aware live GPU buffer savings on 3D Float32 (WCSPH UpdatedMDBC & VRISPH NoMDBC)
        dx3 = 0.08f0
        c3 = SimulationConstants{Float32}(3; dx = dx3, ρ₀ = 1000f0, g = 9.81f0, c₀ = 20f0, CFL = 0.2f0, δᵩ = 0.1f0)
        k3 = SPHKernelInstance{3, Float32}(WendlandC2(); h = dx3)
        reg3 = VariableResolutionBox((10_000.0, 20_000.0, 5_000.0), (10_000.64, 20_000.64, 5_000.64))
        lim3 = VR.resolution_limits(reg3, Float64(k3.h), Float64(k3.h) / 2)
        orig3 = VR.resolution_box_origin(reg3, true)
        @test orig3 ≈ SVector(10_000.32, 20_000.32, 5_000.32)
        fl3 = [SVector{3, Float64}(10_000.0 + 0.08 * i, 20_000.0 + 0.08 * j, 5_000.08 + 0.08 * k)
               for i in 0:7 for j in 0:7 for k in 0:7]
        wl3 = [SVector{3, Float64}(10_000.0 + 0.08 * i, 20_000.0 + 0.08 * j, 5_000.0)
               for i in 0:7 for j in 0:7]
        gp3 = [w + SVector(0.0, 0.0, 0.04) for w in wl3]
        gn3 = fill(SVector{3, Float32}(0f0, 0f0, 0.04f0), length(wl3))
        geom3_mdbc = [
            SPHGeometry{3, Float32}(; Particles = particle_struct_array(wl3, 1000f0; GhostPoints = gp3, GhostNormals = gn3), Type = Fixed, GroupMarker = 1),
            SPHGeometry{3, Float32}(fl3; Density = 1000f0, Type = Fluid, GroupMarker = 2),
        ]
        geom3_dbc = [
            SPHGeometry{3, Float32}(wl3; Density = 1000f0, Type = Fixed, GroupMarker = 1),
            SPHGeometry{3, Float32}(fl3; Density = 1000f0, Type = Fluid, GroupMarker = 2),
        ]
        d_wcsph_old = VR.make_resolution_domain(geom3_mdbc, c3, k3, lim3, true, 512;
            resident = true, standard = true, boundary_mode = UpdatedMDBC(),
            x_reach = 4, partitioned = true, pack_vel_rho = true,
            position_type = Float64, origin = zero(SVector{3, Float64}), compact = false)
        d_wcsph_new = VR.make_resolution_domain(geom3_mdbc, c3, k3, lim3, true, 512;
            resident = true, standard = true, boundary_mode = UpdatedMDBC(),
            x_reach = 4, partitioned = true, pack_vel_rho = true,
            position_type = Float32, origin = orig3, compact = true)
        n3 = length(d_wcsph_new.particles)
        @test eltype(eltype(d_wcsph_new.particles.Position)) === Float32
        @test d_wcsph_new.particles.origin == orig3
        @test d_wcsph_new.support.PosCells === nothing
        @test d_wcsph_new.predictor.support.PosCells === nothing
        @test d_wcsph_new.particles.BoundarySlot !== nothing
        @test d_wcsph_new.pool.owners === d_wcsph_new.particles.BoundarySlot
        @test d_wcsph_new.support.ReusePredictors
        @test eltype(d_wcsph_new.particles.GroupMarker) === UInt8
        @test eltype(d_wcsph_new.predictor.particles.ID) === Int32
        b_wcsph_old = SPHExampleGPU.SimulationLoggerConfiguration.device_buffer_bytes(
            (d_wcsph_old.particles, d_wcsph_old.support, d_wcsph_old.pool,
             d_wcsph_old.predictor.particles, d_wcsph_old.predictor.support, d_wcsph_old.predictor.pool))
        b_wcsph_new = SPHExampleGPU.SimulationLoggerConfiguration.device_buffer_bytes(
            (d_wcsph_new.particles, d_wcsph_new.support, d_wcsph_new.pool,
             d_wcsph_new.predictor.particles, d_wcsph_new.predictor.support, d_wcsph_new.predictor.pool))
        @test (b_wcsph_old - b_wcsph_new) / n3 >= 350.0

        d_isph_old = VR.make_resolution_domain(geom3_dbc, c3, k3, lim3, true, 512;
            resident = false, standard = true, pairwise_timestep = false, boundary_mode = NoMDBC(),
            x_reach = 4, partitioned = true, position_type = Float64, compact = false,
            allocate_predictor = true, isph = false)
        d_isph_new = VR.make_resolution_domain(geom3_dbc, c3, k3, lim3, true, 512;
            resident = false, standard = true, pairwise_timestep = false, boundary_mode = NoMDBC(),
            x_reach = 4, partitioned = true, position_type = Float32, origin = orig3, compact = true,
            allocate_predictor = false, isph = true)
        @test d_isph_new.predictor === nothing
        @test d_isph_new.support === nothing
        @test isempty(d_isph_new.particles.GhostPoints)
        @test eltype(eltype(d_isph_new.particles.Position)) === Float32
        b_isph_old = SPHExampleGPU.SimulationLoggerConfiguration.device_buffer_bytes(
            (d_isph_old.particles, d_isph_old.support, d_isph_old.predictor.particles, d_isph_old.predictor.support))
        b_isph_new = SPHExampleGPU.SimulationLoggerConfiguration.device_buffer_bytes(
            (d_isph_new.particles, d_isph_new.support))
        @test (b_isph_old - b_isph_new) / n3 >= 250.0
        @test b_isph_new <= 0.35 * b_isph_old

        # 2. Far-offset 2D WCSPH (+50_000, +120_000 m) with per-box origins, SimpleMDBC, damping, grid export
        offset2 = SVector{2, Float64}(50_000.0, 120_000.0)
        function shift_vr_geom(geoms::Vector{SPHGeometry{2, Float32}}, off::SVector{2, Float64})
            out = SPHGeometry{2, Float32}[]
            for g in geoms
                pts = [SVector{2, Float64}(x) + off for x in g.Particles.Position]
                fields = Dict{Symbol, Any}()
                for name in propertynames(g.Particles)
                    name in (:Position, :Density) && continue
                    col = getproperty(g.Particles, name)
                    if name === :GhostPoints
                        fields[name] = [iszero(v) ? zero(SVector{2, Float64}) : SVector{2, Float64}(v) + off for v in col]
                    else
                        fields[name] = copy(col)
                    end
                end
                sa = particle_struct_array(pts, g.Particles.Density[1]; fields...)
                sa.Density .= g.Particles.Density
                push!(out, SPHGeometry{2, Float32}(; Particles = sa, GroupMarker = g.GroupMarker, Type = g.Type))
            end
            return out
        end
        base_case = moving_case()
        shifted_region = VariableResolutionBox(base_case.region.lower + offset2, base_case.region.upper + offset2;
            ratio = base_case.region.ratio, buffer_h = base_case.region.buffer_h, overlap_h = base_case.region.overlap_h)
        shifted_case = (;
            coarse = (; constants = base_case.coarse.constants, kernel = base_case.coarse.kernel,
                geometry = shift_vr_geom(base_case.coarse.geometry, offset2)),
            fine = (; constants = base_case.fine.constants, kernel = base_case.fine.kernel,
                geometry = shift_vr_geom(base_case.fine.geometry, offset2)),
            region = shifted_region,
        )
        @test VR.resolution_coarse_origin(shifted_case.coarse.geometry, shifted_region, true) !=
              VR.resolution_box_origin(shifted_region, true)
        shifted_damping = DampingZone(Tuple(SVector(-0.5, 0.0) + offset2), Tuple(SVector(0.0, 0.0) + offset2);
            overlimit = 20, rate = 500)
        r_dbl = run_case(shifted_case; duration = 0.002, output_times = [0.001, 0.002],
            damping = shifted_damping, grid = true, GPUDoublePosition = true, GPUOriginShift = false)
        r_shf = run_case(shifted_case; duration = 0.002, output_times = [0.001, 0.002],
            damping = shifted_damping, grid = true, GPUDoublePosition = false, GPUOriginShift = true)
        @test r_shf.result.configuration.effective.origin_shift
        @test r_shf.result.configuration.effective.position_type === Float32
        @test r_shf.result.configuration.effective.pair_coordinates === :origin_shifted
        @test r_shf.result.configuration.effective.compact_buffers
        @test !r_dbl.result.configuration.effective.origin_shift
        @test r_dbl.result.configuration.effective.position_type === Float64
        o_d = sortperm(r_dbl.particles.ID)
        o_s = sortperm(r_shf.particles.ID)
        @test r_dbl.particles.ID[o_d] == r_shf.particles.ID[o_s]
        @test maximum(norm.(r_dbl.particles.Position[o_d] .- r_shf.particles.Position[o_s])) < 1e-5
        @test maximum(norm.(r_dbl.particles.Velocity[o_d] .- r_shf.particles.Velocity[o_s])) < 5e-4
        @test maximum(abs.(r_dbl.particles.Density[o_d] .- r_shf.particles.Density[o_s])) < 0.2
        @test maximum(norm.(r_dbl.particles.GhostPoints[o_d] .- r_shf.particles.GhostPoints[o_s])) < 1e-5
        h5open(joinpath(r_shf.directory, "MetadataRefinement.vtkhdf"), "r") do file
            pts = read(file["VTKHDF/Particles/Points"])
            @test minimum(pts[1, :]) > 49_990.0 && minimum(pts[2, :]) > 119_990.0
        end

        # 3. Far-offset 2D VRISPH (+50_000, +120_000 m) with predictor-free compact Float32 domains
        function run_vr_isph_shifted(; double_pos::Bool)
            dx_c, dx_f = 0.04, 0.02
            H_water = 0.60
            function build_tank(dx)
                consts = SimulationConstants{Float32}(2; dx, ρ₀ = 1000.0, g = 9.81, c₀ = 20.0)
                kern = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(1.5 * dx))
                layers = ceil(Int, Float64(kern.H) / dx) + 1
                nx, ny = round(Int, 1.60 / dx), round(Int, 0.80 / dx)
                walls, fluid = SVector{2, Float64}[], SVector{2, Float64}[]
                for j in -layers:ny, i in -layers:(nx + layers - 1)
                    p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
                    if j < 0 || i < 0 || i >= nx
                        push!(walls, p + offset2)
                    elseif p[2] <= H_water
                        push!(fluid, p + offset2)
                    end
                end
                geom = [
                    SPHGeometry{2, Float32}(walls; Density = consts.ρ₀, GroupMarker = 1, Type = Fixed),
                    SPHGeometry{2, Float32}(fluid; Density = consts.ρ₀, GroupMarker = 2, Type = Fluid),
                ]
                return (; consts, kern, geom)
            end
            c_t, f_t = build_tank(dx_c), build_tank(dx_f)
            reg = VariableResolutionBox(SVector(0.40, -0.08) + offset2, SVector(1.20, 0.44) + offset2; ratio = 2)
            vr_cfg = VariableResolutionConfig(reg; fine_geometry = f_t.geom,
                fine_constants = f_t.consts, fine_kernel = f_t.kern, particle_reserve = 2048)
            scheme = ISPHTimeStepping(rtol = 1e-4, maxiter = 150, free_surface = true,
                density_invariant = true, boundary_pressure_bc = :adami, preconditioner = :multigrid,
                shifting_strength = 0.2, max_shift_fraction = 0.05)
            dir = mktempdir()
            m = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(;
                SimulationName = "VR_ISPH_Off", SaveLocation = dir, SimulationTime = 0.01, OutputTimes = 0.01,
                OutputVariables = ["Velocity", "Density", "Pressure", "Type", "Resolution", "Owned"],
                TimeSteppingMode = scheme, VariableResolution = vr_cfg,
                GPUDoublePosition = double_pos, GPUOriginShift = !double_pos,
                ExportSingleVTKHDF = true, VisualizeInParaview = false, OpenLogFile = false)
            host = AllocateDataStructures(c_t.geom, m)
            lg = SimulationLogger(dir)
            res = try
                redirect_stdout(devnull) do
                    RunSimulation(; SimGeometry = c_t.geom, SimMetaData = m, SimConstants = c_t.consts,
                        SimKernel = c_t.kern, SimParticles = host, SimLogger = lg,
                        SimViscosity = Laminar(ν₀ = 1e-3), SimDensityDiffusion = ZeroDensityDiffusion(),
                        SimTimeStepping = scheme)
                end
            finally
                isopen(lg.LoggerIo) && close(lg.LoggerIo)
            end
            return res, host
        end
        ri_dbl, pi_dbl = run_vr_isph_shifted(; double_pos = true)
        ri_shf, pi_shf = run_vr_isph_shifted(; double_pos = false)
        @test ri_shf.final_state.complete
        @test ri_shf.configuration.effective.origin_shift
        @test ri_shf.configuration.effective.position_type === Float32
        @test ri_shf.configuration.effective.compact_buffers
        oi_d, oi_s = sortperm(pi_dbl.ID), sortperm(pi_shf.ID)
        @test pi_dbl.ID[oi_d] == pi_shf.ID[oi_s]
        @test maximum(norm.(pi_dbl.Position[oi_d] .- pi_shf.Position[oi_s])) < 1e-4
        @test maximum(norm.(pi_dbl.Velocity[oi_d] .- pi_shf.Velocity[oi_s])) < 0.1
        @test all(p -> p[1] > 49_990.0 && p[2] > 119_990.0, pi_shf.Position)
    end
end
end
