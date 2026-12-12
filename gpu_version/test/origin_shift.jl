module OriginShiftTests

using Test
using SPHExampleGPU
using CUDA
using StaticArrays
using HDF5
using LinearAlgebra: norm
using Statistics: mean

const REPO_ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const TEST_CASES_LOADED = isdefined(Main, :BENCH_CASES)
if !TEST_CASES_LOADED
    include(joinpath(@__DIR__, "..", "benchmark", "cases.jl"))
end

function shift_geometry(geoms::Vector{SPHGeometry{D, T}}, offset::SVector{D, Float64}) where {D, T}
    out = SPHGeometry{D, T}[]
    for g in geoms
        pts = [SVector{D, Float64}(x) + offset for x in g.Particles.Position]
        fields = Dict{Symbol, Any}()
        for name in propertynames(g.Particles)
            name in (:Position, :Density) && continue
            col = getproperty(g.Particles, name)
            if name === :GhostPoints
                fields[name] = [iszero(v) ? zero(SVector{D, Float64}) : SVector{D, Float64}(v) + offset for v in col]
            else
                fields[name] = copy(col)
            end
        end
        sa = particle_struct_array(pts, g.Particles.Density[1]; fields...)
        sa.Density .= g.Particles.Density
        push!(out, SPHGeometry{D, T}(; Particles = sa, GroupMarker = g.GroupMarker, Type = g.Type,
            Motion = g.Motion, Floating = g.Floating))
    end
    return out
end

function shifted_normals_file(path::String, ::Val{D}, offset::SVector{D, Float64}, dir::String) where {D}
    out = joinpath(dir, "shifted_normals.csv")
    lines = readlines(path)
    open(out, "w") do io
        println(io, first(lines))
        header = split(first(lines), ',')
        ix = findfirst(==("\"Points:0\""), header); ix === nothing && (ix = findfirst(==("Points:0"), header))
        iy = findfirst(==("\"Points:1\""), header); iy === nothing && (iy = findfirst(==("Points:1"), header))
        iz = findfirst(==("\"Points:2\""), header); iz === nothing && (iz = findfirst(==("Points:2"), header))
        for line in @view lines[2:end]
            isempty(strip(line)) && continue
            cols = split(line, ',')
            if D == 2
                cols[ix] = repr(parse(Float64, cols[ix]) + offset[1])
                cols[iz] = repr(parse(Float64, cols[iz]) + offset[2])
            else
                cols[ix] = repr(parse(Float64, cols[ix]) + offset[1])
                cols[iy] = repr(parse(Float64, cols[iy]) + offset[2])
                cols[iz] = repr(parse(Float64, cols[iz]) + offset[3])
            end
            println(io, join(cols, ','))
        end
    end
    return out
end

function read_vtkhdf_last_points(path::String)
    return h5open(path, "r") do f
        root = haskey(f["VTKHDF"], "Particles") ? f["VTKHDF/Particles"] : f["VTKHDF"]
        pts = read(root["Points"])
        n = read(root["NumberOfPoints"])[end]
        return pts[:, (end - n + 1):end]
    end
end

@testset "GPUOriginShift configuration and defaults" begin
    kernel = SPHKernelInstance{3, Float32}(WendlandC2(); dx = 0.02f0)
    diff = LinearDensityDiffusion()
    visc = ArtificialViscosity()

    # Enabled by default on Float32
    m_shift = SimulationMetaData{3, Float32}(SimulationName = "Shift", SaveLocation = tempdir())
    @test m_shift.GPUOriginShift == true
    @test position_float_type(m_shift) === Float32
    @test host_position_float_type(m_shift) === Float64
    cfg = SPHExampleGPU.GPUConfiguration.effective_configuration(m_shift, kernel, diff, visc; particle_count = 1000)
    @test cfg.requested.origin_shift == true
    @test cfg.effective.origin_shift == true
    @test cfg.effective.position_type === Float32
    @test cfg.effective.pair_coordinates === :origin_shifted
    @test isempty(cfg.fallbacks)

    m_off = SimulationMetaData{3, Float32}(SimulationName = "Off", SaveLocation = tempdir(),
        GPUOriginShift = false)
    @test position_float_type(m_off) === Float32
    @test host_position_float_type(m_off) === Float32
    cfg_off = SPHExampleGPU.GPUConfiguration.effective_configuration(m_off, kernel, diff, visc; particle_count = 1000)
    @test cfg_off.effective.origin_shift == false
    @test cfg_off.effective.pair_coordinates === :absolute

    m_dbl = SimulationMetaData{3, Float32}(SimulationName = "Dbl", SaveLocation = tempdir(),
        GPUDoublePosition = true)
    @test position_float_type(m_dbl) === Float64
    @test host_position_float_type(m_dbl) === Float64
    cfg_dbl = SPHExampleGPU.GPUConfiguration.effective_configuration(m_dbl, kernel, diff, visc; particle_count = 1000)
    @test cfg_dbl.effective.origin_shift == false
    @test isempty(cfg_dbl.fallbacks)

    m_f64 = SimulationMetaData{3, Float64}(SimulationName = "F64", SaveLocation = tempdir())
    cfg_f64 = SPHExampleGPU.GPUConfiguration.effective_configuration(m_f64,
        SPHKernelInstance{3, Float64}(WendlandC2(); dx = 0.02), diff, visc; particle_count = 1000)
    @test cfg_f64.effective.origin_shift == false
    @test isempty(cfg_f64.fallbacks)

    # Enabled by default for ISPHTimeStepping on Float32 (nonperiodic and periodic)
    m_isph = SimulationMetaData{2, Float32}(SimulationName = "ISPHShift", SaveLocation = tempdir(),
        TimeSteppingMode = ISPHTimeStepping())
    @test m_isph.GPUOriginShift == true
    @test position_float_type(m_isph) === Float32
    @test host_position_float_type(m_isph) === Float64
    k2 = SPHKernelInstance{2, Float32}(WendlandC2(); dx = 0.02f0)
    cfg_isph = SPHExampleGPU.GPUConfiguration.effective_configuration(m_isph, k2, ZeroDensityDiffusion(), Laminar(ν₀ = 0.01); particle_count = 1000)
    @test cfg_isph.effective.origin_shift == true
    @test cfg_isph.effective.position_type === Float32
    @test cfg_isph.effective.pair_coordinates === :origin_shifted
    @test !any(f -> f.option === :GPUOriginShift, cfg_isph.fallbacks)

    m_isph_per = SimulationMetaData{2, Float32}(SimulationName = "ISPHPer", SaveLocation = tempdir(),
        TimeSteppingMode = ISPHTimeStepping(),
        Periodicity = PeriodicBox{2}((0.0, 0.0), (1.0, 1.0)))
    cfg_isph_per = SPHExampleGPU.GPUConfiguration.effective_configuration(m_isph_per, k2, ZeroDensityDiffusion(), Laminar(ν₀ = 0.01); particle_count = 1000)
    @test cfg_isph_per.effective.origin_shift == true
    @test cfg_isph_per.effective.pair_coordinates === :periodic_origin_shifted
    @test !any(f -> f.option === :GPUOriginShift, cfg_isph_per.fallbacks)

    m_isph_dbl = SimulationMetaData{2, Float32}(SimulationName = "ISPHDbl", SaveLocation = tempdir(),
        TimeSteppingMode = ISPHTimeStepping(), GPUDoublePosition = true)
    cfg_isph_dbl = SPHExampleGPU.GPUConfiguration.effective_configuration(m_isph_dbl, k2, ZeroDensityDiffusion(), Laminar(ν₀ = 0.01); particle_count = 1000)
    @test cfg_isph_dbl.effective.origin_shift == false
    @test cfg_isph_dbl.effective.position_type === Float64
    @test !any(f -> f.option === :GPUOriginShift, cfg_isph_dbl.fallbacks)

    m_isph_off = SimulationMetaData{2, Float32}(SimulationName = "ISPHOff", SaveLocation = tempdir(),
        TimeSteppingMode = ISPHTimeStepping(), GPUOriginShift = false)
    cfg_isph_off = SPHExampleGPU.GPUConfiguration.effective_configuration(m_isph_off, k2, ZeroDensityDiffusion(), Laminar(ν₀ = 0.01); particle_count = 1000)
    @test cfg_isph_off.effective.origin_shift == false
    @test cfg_isph_off.effective.pair_coordinates === :absolute
    @test !any(f -> f.option === :GPUOriginShift, cfg_isph_off.fallbacks)
end

@testset "GPUOriginShift saves VRAM vs GPUDoublePosition on 3D Float32" begin
    points = vec([SVector{3, Float64}(10_000.0 + 0.02 * i, 20_000.0 + 0.02 * j, 5_000.0 + 0.02 * k)
                  for i in 0:15, j in 0:15, k in 0:15])
    n = length(points)
    geom = [SPHGeometry{3, Float32}(points; Density = 1000.0f0, GroupMarker = 1, Type = Fluid)]
    kernel = SPHKernelInstance{3, Float32}(WendlandC2(); dx = 0.02f0)
    constants = SimulationConstants{Float32}(dx = 0.02f0)

    function live_bytes(; double_pos, origin_shift, fuse_pred)
        meta = SimulationMetaData{3, Float32}(SimulationName = "Mem", SaveLocation = tempdir(),
            GPUDoublePosition = double_pos, GPUOriginShift = origin_shift,
            GPUCompactBuffers = true, GPUFusePredictor = fuse_pred)
        host = AllocateDataStructures(geom, meta)
        gpu = upload_particles(host, meta)
        cl = CellListWorkspace{3, position_float_type(meta)}(n; partitioned = true)
        sup = GPUSupportArrays{3, Float32}(gpu, meta; kernel, fuse_predictor = fuse_pred)
        @test uses_pos_cells(sup) == double_pos
        SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cl, kernel.H⁻¹; support = sup, constants, kernel)
        CUDA.synchronize()
        return SPHExampleGPU.SimulationLoggerConfiguration.device_buffer_bytes((gpu, sup))
    end

    for (fuse_pred, min_saved_per_p) in ((false, 40), (true, 56))
        b_dbl = live_bytes(; double_pos = true, origin_shift = false, fuse_pred)
        b_shf = live_bytes(; double_pos = false, origin_shift = true, fuse_pred)
        saved_per_p = (b_dbl - b_shf) / n
        @test saved_per_p >= min_saved_per_p
    end
end

@testset "GPUOriginShift recovers accuracy on far-offset 2D mDBC and 3D DBC domains" begin
    # 2D SimpleMDBC shifted by (50_000, 120_000) m
    offset2 = SVector{2, Float64}(50_000.0, 120_000.0)
    function run_wedge_shifted(; double_pos = false, origin_shift = false, single_file = true,
                               export_grid = false, async_out = true, ws = nothing)
        dir = mktempdir()
        kw = still_wedge_mdbc(Float32, dir; dx = 0.02)
        geom = shift_geometry(kw.SimGeometry, offset2)
        npath = shifted_normals_file(kw.ParticleNormalsPath, Val(2), offset2, dir)
        meta = kw.SimMetaData
        meta.SimulationTime = 0.02
        meta.OutputTimes = 0.01
        meta.GPUDoublePosition = double_pos
        meta.GPUOriginShift = origin_shift
        meta.ExportSingleVTKHDF = single_file
        meta.ExportGridCells = export_grid
        meta.GPUAsyncOutput = async_out
        meta.OutputVariables = ["Velocity", "Density", "Pressure", "ID", "Type", "GroupMarker", "GhostPoints"]
        host = AllocateDataStructures(geom, meta)
        logger = SimulationLogger(dir)
        res = RunSimulation(; SimGeometry = geom, SimMetaData = meta, SimConstants = kw.SimConstants,
            SimKernel = kw.SimKernel, SimLogger = logger, SimParticles = host,
            SimViscosity = kw.SimViscosity, SimDensityDiffusion = kw.SimDensityDiffusion,
            SimTimeStepping = kw.SimTimeStepping, ParticleNormalsPath = npath)
        return res, dir
    end

    res_dbl, dir_dbl = run_wedge_shifted(; double_pos = true, export_grid = true)
    res_shf, dir_shf = run_wedge_shifted(; origin_shift = true, export_grid = true)
    res_shf_multi, dir_shf_multi = run_wedge_shifted(; origin_shift = true, single_file = false, async_out = false)

    @test res_shf.configuration.effective.origin_shift == true
    @test res_shf.configuration.effective.position_type === Float32
    @test res_shf.performance.steps == res_dbl.performance.steps

    # Compare particle states sorted by ID
    function sort_by_id(p)
        ord = sortperm(p.ID)
        gp = hasproperty(p, :GhostPoints) ? p.GhostPoints[ord] : nothing
        return p.Position[ord], p.Velocity[ord], p.Density[ord], gp
    end
    pos_d, vel_d, rho_d, gp_d = sort_by_id(res_dbl.final_state.particles)
    pos_s, vel_s, rho_s, gp_s = sort_by_id(res_shf.final_state.particles)
    pos_m, vel_m, rho_m, gp_m = sort_by_id(res_shf_multi.final_state.particles)

    @test maximum(norm.(pos_s .- pos_d)) < 1e-5
    @test maximum(norm.(vel_s .- vel_d)) < 5e-4
    @test maximum(abs.(rho_s .- rho_d)) < 5e-2
    @test maximum(norm.(gp_s .- gp_d)) < 1e-5
    @test pos_m == pos_s && vel_m == vel_s && rho_m == rho_s

    # Verify VTKHDF Points and GridCells are in world coordinates (~50_000, ~120_000)
    vtk_pts_d = read_vtkhdf_last_points(joinpath(dir_dbl, "StillWedgeMDBC.vtkhdf"))
    vtk_pts_s = read_vtkhdf_last_points(joinpath(dir_shf, "StillWedgeMDBC.vtkhdf"))
    @test mean(vtk_pts_s[1, :]) ≈ mean(vtk_pts_d[1, :]) atol = 1e-4
    @test mean(vtk_pts_s[2, :]) ≈ mean(vtk_pts_d[2, :]) atol = 1e-4
    @test mean(vtk_pts_s[1, :]) > 49_990.0 && mean(vtk_pts_s[2, :]) > 119_990.0

    h5open(joinpath(dir_shf, "StillWedgeMDBC_GridCells.vtkhdf"), "r") do f
        gpts = read(f["VTKHDF/Points"])
        @test minimum(gpts[1, :]) > 49_990.0
        @test minimum(gpts[2, :]) > 119_990.0
    end

    # 3D DamBreak shifted by (100_000, -80_000, 25_000) m
    offset3 = SVector{3, Float64}(100_000.0, -80_000.0, 25_000.0)
    function run_db3_shifted(; double_pos = false, origin_shift = false)
        dir = mktempdir()
        kw = dambreak_3d(Float32, dir; dx = 0.02)
        geom = shift_geometry(kw.SimGeometry, offset3)
        meta = kw.SimMetaData
        meta.SimulationTime = 0.01
        meta.OutputTimes = 0.005
        meta.GPUDoublePosition = double_pos
        meta.GPUOriginShift = origin_shift
        host = AllocateDataStructures(geom, meta)
        logger = SimulationLogger(dir)
        res = RunSimulation(; SimGeometry = geom, SimMetaData = meta, SimConstants = kw.SimConstants,
            SimKernel = kw.SimKernel, SimLogger = logger, SimParticles = host,
            SimViscosity = kw.SimViscosity, SimDensityDiffusion = kw.SimDensityDiffusion,
            SimTimeStepping = kw.SimTimeStepping, ParticleNormalsPath = nothing)
        return res, dir
    end
    db_d, _ = run_db3_shifted(; double_pos = true)
    db_s, dir_db_s = run_db3_shifted(; origin_shift = true)
    @test db_s.configuration.effective.origin_shift == true
    @test db_s.configuration.effective.pack_vel_rho == true
    p3d, v3d, r3d, _ = sort_by_id(db_d.final_state.particles)
    p3s, v3s, r3s, _ = sort_by_id(db_s.final_state.particles)
    @test maximum(norm.(p3s .- p3d)) < 1e-4
    @test maximum(norm.(v3s .- v3d)) < 5e-3
    @test maximum(abs.(r3s .- r3d)) < 0.5
    pts3 = read_vtkhdf_last_points(joinpath(dir_db_s, "DamBreak3D.vtkhdf"))
    @test abs(mean(pts3[1, :]) - 100_000.0) < 5.0
    @test abs(mean(pts3[2, :]) + 80_000.0) < 5.0
    @test abs(mean(pts3[3, :]) - 25_000.0) < 5.0
end

@testset "GPUOriginShift with damping, external force, floating body, and validation" begin
    offset = SVector{2, Float64}(25_000.0, -40_000.0)
    dx = 0.02f0
    consts = SimulationConstants{Float32}(dx = dx, c₀ = 20.0f0, CFL = 0.2f0)
    kernel = SPHKernelInstance{2, Float32}(WendlandC2(); dx = dx)

    function run_aux(; double_pos = false, origin_shift = false)
        dir = mktempdir()
        fluid_pts = [SVector{2, Float64}(offset[1] + 0.02 * i, offset[2] + 0.02 * j) for i in 1:6 for j in 1:6]
        body_pts  = [SVector{2, Float64}(offset[1] + 0.02 * i, offset[2] + 0.02 * j) for i in 2:3 for j in 8:9]
        wall_pts  = [SVector{2, Float64}(offset[1] + 0.02 * i, offset[2] + 0.0) for i in 0:7]
        geom = [
            SPHGeometry{2, Float32}(wall_pts; Density = 1000.0f0, GroupMarker = 1, Type = Fixed),
            SPHGeometry{2, Float32}(fluid_pts; Density = 1000.0f0, GroupMarker = 2, Type = Fluid),
            SPHGeometry{2, Float32}(body_pts; Density = 1000.0f0, GroupMarker = 3, Type = Floating,
                Floating = FloatingDetails{Float32}(RelativeWeight = 0.8f0,
                    Springs = (LinearSpring{2, Float32}(Anchor = Tuple(offset .+ SVector(0.05, 0.3)),
                        Attachment = Tuple(offset .+ SVector(0.05, 0.17)), Stiffness = 10.0f0, Damping = 0.1f0),))),
        ]
        damp = DampingZone(Tuple(offset .+ SVector(0.08, 0.0)), Tuple(offset .+ SVector(0.14, 0.0)); rate = 5.0)
        eforce = ExternalForce{2, Float32}(2; times = [0.0f0, 1.0f0],
            angular_acceleration = [0.5f0, 0.5f0], center = Tuple(offset .+ SVector(0.06, 0.06)))
        meta = SimulationMetaData{2, Float32}(SimulationName = "AuxShift", SaveLocation = dir,
            SimulationTime = 0.004, OutputTimes = 0.002,
            VisualizeInParaview = false, OpenLogFile = false,
            GPUDoublePosition = double_pos, GPUOriginShift = origin_shift)
        host = AllocateDataStructures(geom, meta)
        logger = SimulationLogger(dir)
        res = RunSimulation(; SimGeometry = geom, SimMetaData = meta, SimConstants = consts,
            SimKernel = kernel, SimLogger = logger, SimParticles = host,
            SimViscosity = ArtificialViscosity(), SimDensityDiffusion = LinearDensityDiffusion(),
            SimTimeStepping = SymplecticTimeStepping(), SimDamping = damp, SimExternalForces = eforce)
        return res, dir
    end

    r_dbl, _ = run_aux(; double_pos = true)
    r_shf, dir_shf = run_aux(; origin_shift = true)
    @test norm(r_shf.final_state.floating.center[1] - r_dbl.final_state.floating.center[1]) < 1e-5
    @test r_shf.final_state.floating.center[1][1] > 24_999.0
    @test r_shf.final_state.floating.center[1][2] < -39_999.0
    # Verify _Floating.csv logged world-space centers
    csv_lines = readlines(joinpath(dir_shf, "AuxShift_Floating.csv"))
    last_cols = split(csv_lines[end], ',')
    @test parse(Float64, last_cols[4]) > 24_999.0
    @test parse(Float64, last_cols[5]) < -39_999.0

    # GPULegacyTimestep = true automatically disables origin shifting (no error).
    dir = mktempdir()
    pts = [SVector{2, Float64}(0.02 * i, 0.0) for i in 1:4]
    geom = [SPHGeometry{2, Float32}(pts; Density = 1000.0f0, GroupMarker = 1, Type = Fluid)]
    meta = SimulationMetaData{2, Float32}(SimulationName = "LegacyAutoOff", SaveLocation = dir,
        SimulationTime = 0.001, OutputTimes = 0.001, VisualizeInParaview = false, OpenLogFile = false,
        GPUOriginShift = true, GPULegacyTimestep = true)
    host = AllocateDataStructures(geom, meta)
    res_leg = RunSimulation(; SimGeometry = geom, SimMetaData = meta,
        SimConstants = consts, SimKernel = kernel, SimLogger = SimulationLogger(dir),
        SimParticles = host, SimViscosity = ArtificialViscosity(),
        SimDensityDiffusion = LinearDensityDiffusion(), SimTimeStepping = SymplecticTimeStepping())
    @test res_leg.configuration.effective.origin_shift == false
    @test res_leg.configuration.effective.pair_coordinates === :absolute
end

@testset "GPUOriginShift baseline in ISPHTimeStepping (2D/3D, periodic, probes, auxiliaries)" begin
    function sort_isph_by_id(p)
        ord = sortperm(p.ID)
        return p.Position[ord], p.Velocity[ord], p.Pressure[ord]
    end

    # 1. VRAM savings in 2D and 3D under ISPHTimeStepping
    for (D, min_saved) in ((2, 24), (3, 40))
        pts = D == 2 ?
            vec([SVector{2, Float64}(10_000.0 + 0.02 * i, 20_000.0 + 0.02 * j) for i in 0:31, j in 0:31]) :
            vec([SVector{3, Float64}(10_000.0 + 0.02 * i, 20_000.0 + 0.02 * j, 5_000.0 + 0.02 * k) for i in 0:9, j in 0:9, k in 0:9])
        n = length(pts)
        geom = [SPHGeometry{D, Float32}(pts; Density = 1000.0f0, GroupMarker = 1, Type = Fluid)]
        kernel = SPHKernelInstance{D, Float32}(WendlandC2(); dx = 0.02f0)
        consts = SimulationConstants{Float32}(D; dx = 0.02f0, c₀ = 10.0f0)
        function isph_live_bytes(; double_pos, origin_shift)
            meta = SimulationMetaData{D, Float32}(SimulationName = "ISPHMem", SaveLocation = tempdir(),
                GPUDoublePosition = double_pos, GPUOriginShift = origin_shift,
                GPUCompactBuffers = true, TimeSteppingMode = ISPHTimeStepping())
            host = AllocateDataStructures(geom, meta)
            gpu = upload_particles(host, meta)
            cl = CellListWorkspace{D, position_float_type(meta)}(n; partitioned = false)
            sup = GPUSupportArrays{D, Float32}(gpu, meta; kernel)
            @test uses_pos_cells(sup) == double_pos
            SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cl, kernel.H⁻¹; support = sup, constants = consts, kernel)
            CUDA.synchronize()
            return SPHExampleGPU.SimulationLoggerConfiguration.device_buffer_bytes((gpu, sup))
        end
        b_dbl = isph_live_bytes(; double_pos = true, origin_shift = false)
        b_shf = isph_live_bytes(; double_pos = false, origin_shift = true)
        @test (b_dbl - b_shf) / n >= min_saved
    end

    # 2. Far-offset 2D ISPH: hydrostatic free-surface + Adami BC + probes + grid export + motion + damping + ext force + floating
    offset2 = SVector{2, Float64}(50_000.0, 120_000.0)
    dx2 = 0.05
    h2 = 1.5 * dx2
    nx2, ny2 = 14, 10
    walls2 = SVector{2, Float64}[]
    fluid2 = SVector{2, Float64}[]
    mov2 = SVector{2, Float64}[]
    flt2 = SVector{2, Float64}[]
    for j in -3:(ny2 + 3), i in -3:(nx2 + 2)
        p = offset2 + SVector((i + 0.5) * dx2, (j + 0.5) * dx2)
        if j < 0 || i < 0 || i >= nx2
            j <= ny2 + 2 && push!(walls2, p)
        elseif 2 <= i <= 3 && 3 <= j <= 4
            push!(mov2, p)
        elseif 9 <= i <= 10 && 6 <= j <= 7
            push!(flt2, p)
        elseif j < ny2
            push!(fluid2, p)
        end
    end
    consts2 = SimulationConstants{Float32}(2; dx = dx2, ρ₀ = 1000.0, g = 9.81, c₀ = 10.0)
    kernel2 = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(h2))
    scheme2 = ISPHTimeStepping(
        rtol = 1e-4, maxiter = 200, free_surface = true, free_surface_threshold = 0.80,
        density_invariant = true, density_relaxation = 0.01,
        boundary_pressure_bc = :adami, shifting_strength = 0.2, fixed_dt = 0.005,
    )

    function run_isph_2d(; double_pos = false, origin_shift = true, preset_ts = true)
        dir = mktempdir()
        geoms = [
            SPHGeometry{2, Float32}(fluid2; Density = 1000.0f0, GroupMarker = 1, Type = Fluid),
            SPHGeometry{2, Float32}(walls2; Density = 1000.0f0, GroupMarker = 2, Type = Fixed),
            SPHGeometry{2, Float32}(mov2; Density = 1000.0f0, GroupMarker = 3, Type = Moving),
            SPHGeometry{2, Float32}(flt2; Density = 500.0f0, GroupMarker = 4, Type = Floating,
                Floating = FloatingDetails{Float32}(RelativeWeight = 0.5f0,
                    Springs = (LinearSpring{2, Float32}(
                        Anchor = Tuple(offset2 + SVector(0.5, 0.7)),
                        Attachment = Tuple(offset2 + SVector(0.5, 0.35)),
                        Stiffness = 10.0f0, Damping = 0.1f0),))),
        ]
        motion = PrescribedMotion(3;
            translation = SampledTrajectory([0.0, 0.1], [SVector(0.0, 0.0), SVector(0.04, 0.0)];
                velocities = [SVector(0.4, 0.0), SVector(0.4, 0.0)]))
        damp = DampingZone(Tuple(offset2 + SVector(0.55, 0.0)), Tuple(offset2 + SVector(0.7, 0.0)); rate = 2.0)
        eforce = ExternalForce{2, Float32}(1; times = [0.0f0, 1.0f0],
            angular_acceleration = [0.2f0, 0.2f0], center = Tuple(offset2 + SVector(0.35, 0.25)))
        probes = MeasurementConfig(
            pressure_probes = [MeasurementProbe("BottomCenter", offset2 + SVector(0.35, 0.075))],
        )
        meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "ISPHShift2D", SaveLocation = dir,
            SimulationTime = 0.02, OutputTimes = 0.01,
            OutputVariables = ["Density", "Pressure", "Velocity", "Acceleration", "ID", "Type", "GroupMarker"],
            ExportSingleVTKHDF = true, ExportGridCells = true,
            GPUBoundaryForces = true, GPUClipTimeStepToOutput = true,
            VisualizeInParaview = false, OpenLogFile = false,
            GPUDoublePosition = double_pos, GPUOriginShift = origin_shift,
            TimeSteppingMode = preset_ts ? scheme2 : SymplecticTimeStepping(),
        )
        sp = AllocateDataStructures(geoms, meta)
        logger = SimulationLogger(dir)
        res = RunSimulation(;
            SimGeometry = geoms, SimMetaData = meta, SimConstants = consts2,
            SimLogger = logger, SimParticles = sp, SimKernel = kernel2,
            SimViscosity = Laminar(ν₀ = 0.01), SimDensityDiffusion = ZeroDensityDiffusion(),
            SimTimeStepping = scheme2, SimMotion = motion, SimDamping = damp,
            SimExternalForces = eforce, SimMeasurements = probes,
        )
        isopen(logger.LoggerIo) && close(logger.LoggerIo)
        return res, dir
    end

    r2_dbl, dir2_dbl = run_isph_2d(; double_pos = true, origin_shift = false)
    r2_shf, dir2_shf = run_isph_2d(; double_pos = false, origin_shift = true, preset_ts = true)
    r2_shf_kw, _ = run_isph_2d(; double_pos = false, origin_shift = true, preset_ts = false)

    @test r2_shf.configuration.effective.origin_shift == true
    @test r2_shf.configuration.effective.position_type === Float32
    @test r2_shf.configuration.effective.pair_coordinates === :origin_shifted
    @test !any(f -> f.option === :GPUOriginShift, r2_shf.configuration.fallbacks)
    @test r2_shf_kw.configuration.effective.origin_shift == true
    @test r2_shf.performance.steps == r2_dbl.performance.steps

    p_d, v_d, pr_d = sort_isph_by_id(r2_dbl.final_state.particles)
    p_s, v_s, pr_s = sort_isph_by_id(r2_shf.final_state.particles)
    p_k, v_k, pr_k = sort_isph_by_id(r2_shf_kw.final_state.particles)

    @test maximum(norm.(p_s .- p_d)) < 5e-5
    @test maximum(norm.(v_s .- v_d)) < 5e-3
    @test maximum(abs.(pr_s .- pr_d)) < 10.0
    @test maximum(norm.(p_k .- p_s)) < 1e-6
    @test maximum(norm.(v_k .- v_s)) < 1e-5
    @test maximum(abs.(pr_k .- pr_s)) < 1.0

    # Unshifted Float32 degrades badly at (50_000, 120_000) m (~0.008 m Float32 ULP vs dx = 0.05 m)
    r2_off, _ = run_isph_2d(; double_pos = false, origin_shift = false, preset_ts = true)
    @test r2_off.configuration.effective.origin_shift == false
    p_o, _, _ = sort_isph_by_id(r2_off.final_state.particles)
    @test maximum(norm.(p_o .- p_d)) > 50 * maximum(norm.(p_s .- p_d))

    # World-space floating centers, VTKHDF points, GridCells, _Floating.csv, and Pressure probe
    @test norm(r2_shf.final_state.floating.center[1] - r2_dbl.final_state.floating.center[1]) < 5e-5
    @test r2_shf.final_state.floating.center[1][1] > 49_990.0
    @test r2_shf.final_state.floating.center[1][2] > 119_990.0
    csv_cols = split(readlines(joinpath(dir2_shf, "ISPHShift2D_Floating.csv"))[end], ',')
    @test parse(Float64, csv_cols[4]) > 49_990.0
    @test parse(Float64, csv_cols[5]) > 119_990.0

    vtk_d = read_vtkhdf_last_points(joinpath(dir2_dbl, "ISPHShift2D.vtkhdf"))
    vtk_s = read_vtkhdf_last_points(joinpath(dir2_shf, "ISPHShift2D.vtkhdf"))
    @test mean(vtk_s[1, :]) ≈ mean(vtk_d[1, :]) atol = 1e-4
    @test mean(vtk_s[2, :]) ≈ mean(vtk_d[2, :]) atol = 1e-4
    @test mean(vtk_s[1, :]) > 49_990.0 && mean(vtk_s[2, :]) > 119_990.0

    h5open(joinpath(dir2_shf, "ISPHShift2D_GridCells.vtkhdf"), "r") do f
        gpts = read(f["VTKHDF/Points"])
        @test minimum(gpts[1, :]) > 49_990.0
        @test minimum(gpts[2, :]) > 119_990.0
    end

    p_probe_d = h5open(joinpath(dir2_dbl, "ISPHShift2D.vtkhdf"), "r") do f
        read(f["VTKHDF/PressureProbes/PointData/Pressure"])[end]
    end
    p_probe_s = h5open(joinpath(dir2_shf, "ISPHShift2D.vtkhdf"), "r") do f
        read(f["VTKHDF/PressureProbes/PointData/Pressure"])[end]
    end
    @test isfinite(p_probe_s) && p_probe_s > 2000.0
    @test abs(p_probe_s - p_probe_d) < 10.0

    # 3. Far-offset 2D PeriodicBox ISPH
    offset_p = SVector{2, Float64}(30_000.0, -45_000.0)
    dxp = 0.1
    hp = 1.5 * dxp
    fluid_p = vec([offset_p + SVector((i + 0.5) * dxp, (j + 0.5) * dxp) for j in 0:9, i in 0:9])
    vels_p = [SVector(Float32(sin(2pi * (x[1] - offset_p[1])) * cos(2pi * (x[2] - offset_p[2]))),
                      Float32(-cos(2pi * (x[1] - offset_p[1])) * sin(2pi * (x[2] - offset_p[2])))) for x in fluid_p]
    constsp = SimulationConstants{Float32}(2; dx = dxp, ρ₀ = 1000.0, g = 0.0, c₀ = 10.0)
    kernelp = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(hp))
    function run_isph_periodic(; double_pos = false, origin_shift = true)
        dir = mktempdir()
        geoms = [SPHGeometry{2, Float32}(fluid_p; Density = 1000.0f0, GroupMarker = 1, Type = Fluid)]
        meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "ISPHPerShift", SaveLocation = dir,
            SimulationTime = 0.02, OutputTimes = 0.02,
            OutputVariables = ["Pressure", "Velocity", "ID"],
            ExportSingleVTKHDF = true, VisualizeInParaview = false, OpenLogFile = false,
            GPUClipTimeStepToOutput = true,
            GPUDoublePosition = double_pos, GPUOriginShift = origin_shift,
            Periodicity = PeriodicBox{2}(Tuple(offset_p), Tuple(offset_p + SVector(1.0, 1.0))),
        )
        sp = AllocateDataStructures(geoms, meta)
        sp.Velocity .= vels_p
        logger = SimulationLogger(dir)
        res = RunSimulation(;
            SimGeometry = geoms, SimMetaData = meta, SimConstants = constsp,
            SimLogger = logger, SimParticles = sp, SimKernel = kernelp,
            SimViscosity = Laminar(ν₀ = 0.01), SimDensityDiffusion = ZeroDensityDiffusion(),
            SimTimeStepping = ISPHTimeStepping(rtol = 1e-4, maxiter = 100, fixed_dt = 0.005),
        )
        isopen(logger.LoggerIo) && close(logger.LoggerIo)
        return res
    end
    rp_dbl = run_isph_periodic(; double_pos = true, origin_shift = false)
    rp_shf = run_isph_periodic(; double_pos = false, origin_shift = true)
    @test rp_shf.configuration.effective.origin_shift == true
    @test rp_shf.configuration.effective.pair_coordinates === :periodic_origin_shifted
    pp_d, vp_d, prp_d = sort_isph_by_id(rp_dbl.final_state.particles)
    pp_s, vp_s, prp_s = sort_isph_by_id(rp_shf.final_state.particles)
    @test maximum(norm.(pp_s .- pp_d)) < 1e-5
    @test maximum(norm.(vp_s .- vp_d)) < 5e-4
    @test maximum(abs.(prp_s .- prp_d)) < 1.0

    # 4. Far-offset 3D ISPH free-surface gravity box
    offset3 = SVector{3, Float64}(100_000.0, -80_000.0, 25_000.0)
    dx3 = 0.1
    h3 = 1.5 * dx3
    nx3, ny3, nz3 = 5, 5, 5
    walls3 = SVector{3, Float64}[]
    fluid3 = SVector{3, Float64}[]
    for k in -2:(nz3 + 1), j in -2:(ny3 + 1), i in -2:(nx3 + 1)
        p = offset3 + SVector((i + 0.5) * dx3, (j + 0.5) * dx3, (k + 0.5) * dx3)
        if k < 0 || i < 0 || i >= nx3 || j < 0 || j >= ny3
            k <= nz3 && push!(walls3, p)
        elseif k < nz3
            push!(fluid3, p)
        end
    end
    consts3 = SimulationConstants{Float32}(3; dx = dx3, ρ₀ = 1000.0, g = 9.81, c₀ = 10.0)
    kernel3 = SPHKernelInstance{3, Float32}(WendlandC2(); h = Float32(h3))
    function run_isph_3d(; double_pos = false, origin_shift = true)
        dir = mktempdir()
        geoms = [
            SPHGeometry{3, Float32}(fluid3; Density = 1000.0f0, GroupMarker = 1, Type = Fluid),
            SPHGeometry{3, Float32}(walls3; Density = 1000.0f0, GroupMarker = 2, Type = Fixed),
        ]
        meta = SimulationMetaData{3, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
            SimulationName = "ISPHShift3D", SaveLocation = dir,
            SimulationTime = 0.02, OutputTimes = 0.02,
            OutputVariables = ["Pressure", "Velocity", "ID", "Type"],
            ExportSingleVTKHDF = true, VisualizeInParaview = false, OpenLogFile = false,
            GPUClipTimeStepToOutput = true,
            GPUDoublePosition = double_pos, GPUOriginShift = origin_shift,
        )
        sp = AllocateDataStructures(geoms, meta)
        logger = SimulationLogger(dir)
        res = RunSimulation(;
            SimGeometry = geoms, SimMetaData = meta, SimConstants = consts3,
            SimLogger = logger, SimParticles = sp, SimKernel = kernel3,
            SimViscosity = Laminar(ν₀ = 0.01), SimDensityDiffusion = ZeroDensityDiffusion(),
            SimTimeStepping = ISPHTimeStepping(
                rtol = 1e-4, maxiter = 120, free_surface = true,
                density_invariant = true, boundary_pressure_bc = :adami, fixed_dt = 0.005,
            ),
        )
        isopen(logger.LoggerIo) && close(logger.LoggerIo)
        return res, dir
    end
    r3_dbl, _ = run_isph_3d(; double_pos = true, origin_shift = false)
    r3_shf, dir3_shf = run_isph_3d(; double_pos = false, origin_shift = true)
    @test r3_shf.configuration.effective.origin_shift == true
    @test r3_shf.configuration.effective.position_type === Float32
    p3_d, v3_d, pr3_d = sort_isph_by_id(r3_dbl.final_state.particles)
    p3_s, v3_s, pr3_s = sort_isph_by_id(r3_shf.final_state.particles)
    @test maximum(norm.(p3_s .- p3_d)) < 5e-5
    @test maximum(norm.(v3_s .- v3_d)) < 5e-3
    @test maximum(abs.(pr3_s .- pr3_d)) < 15.0
    pts3 = read_vtkhdf_last_points(joinpath(dir3_shf, "ISPHShift3D.vtkhdf"))
    @test abs(mean(pts3[1, :]) - 100_000.0) < 5.0
    @test abs(mean(pts3[2, :]) + 80_000.0) < 5.0
    @test abs(mean(pts3[3, :]) - 25_000.0) < 5.0
end

end # module
