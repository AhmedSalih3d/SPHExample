module GPUMemoryBenchmark

using SPHExampleGPU, CUDA, StaticArrays, Printf
using SPHExampleGPU.SimulationLoggerConfiguration: device_buffer_bytes, host_particle_bytes

let path = joinpath(@__DIR__, "..", "example", "StillWedgeMDBC.jl")
    source = read(path, String)
    source = replace(source, r"\r?\n# Including this file starts the simulation\.[\s\S]*\z" => "\n")
    include_string(@__MODULE__, source, path)
end

function generated_wedge_case(::Type{T}, save; dx = 0.02) where {T}
    constants = SimulationConstants{T}(; dx, c₀ = 42.48576250492629, δᵩ = 0.1, CFL = 0.5)
    polygons = still_wedge_2d_polygons()
    sampled = sample_particles([ParticleRegion("Bound", polygons.tank, Fixed),
                                ParticleRegion("Fluid", polygons.water, Fluid)], constants.dx)
    geometry = [SPHGeometry{2, T}(region.positions;
        Density = region.type == Fluid ? hydrostatic_density(region.positions, constants) : constants.ρ₀,
        GroupMarker = index, Type = region.type) for (index, region) in enumerate(sampled)]
    metadata = SimulationMetaData{2, T}(SimulationName = "StillWedge", SaveLocation = save,
        VisualizeInParaview = false, OpenLogFile = false)
    return (; SimGeometry = geometry, SimMetaData = metadata, SimConstants = constants,
        SimKernel = SPHKernelInstance{2, T}(WendlandC2(); dx = constants.dx),
        SimViscosity = ArtificialViscosity(), SimDensityDiffusion = LinearDensityDiffusion(),
        ParticleNormalsPath = nothing)
end

function allocation_bytes(geometry::Vector{SPHGeometry{D, T}}, metadata, kernel, constants) where {D, T}
    host = AllocateDataStructures(geometry, metadata)
    gpu = upload_particles(host, metadata)
    cells = CellListWorkspace{D, position_float_type(metadata)}(length(host);
        multi_cells = metadata.GPUCompactBuffers ? SPHExampleGPU.SPHCellList.cell_id_multi_cells_alias(gpu.CellID) : nothing)
    support = GPUSupportArrays{D, T}(gpu, metadata)
    SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cells, kernel.H⁻¹; support, constants, kernel)
    CUDA.synchronize()
    return (; particles = length(host), host_bytes = host_particle_bytes(host),
        bytes = device_buffer_bytes((gpu, support, cells)))
end

function report(geometry, metadata, kernel, constants, label)
    metadata.GPUDoublePosition = true
    metadata.GPUCompactBuffers = false
    full = allocation_bytes(geometry, metadata, kernel, constants)
    GC.gc()
    CUDA.reclaim()
    metadata.GPUCompactBuffers = true
    compact = allocation_bytes(geometry, metadata, kernel, constants)
    GC.gc()
    CUDA.reclaim()
    @printf("%-28s %9d %12.4f %12.4f %9.2f %12.4f %12.4f %9.2f\n", label, full.particles,
        full.host_bytes / 2.0^20, compact.host_bytes / 2.0^20, 100 * (1 - compact.host_bytes / full.host_bytes),
        full.bytes / 2.0^20, compact.bytes / 2.0^20, 100 * (1 - compact.bytes / full.bytes))
end

function report_salih_cp_ale(D::Int, n_fluid::Int, n_wall::Int, label::AbstractString; double_position::Bool = false)
    T = Float32
    pts_f = [SVector{D, T}(ntuple(d -> T(0.01) * T((i + d) % 50), D)) for i in 1:n_fluid]
    pts_w = [SVector{D, T}(ntuple(d -> T(-0.05) - T(0.01) * T((i + d) % 50), D)) for i in 1:n_wall]
    geometry = [
        SPHGeometry{D, T}(pts_w; Density = 1000, GroupMarker = 1, Type = Fixed),
        SPHGeometry{D, T}(pts_f; Density = 1000, GroupMarker = 2, Type = Fluid),
    ]
    constants = SimulationConstants{T}(; dx = T(0.01))
    kernel = SPHKernelInstance{D, T}(WendlandC2(); dx = constants.dx)
    cp_cfg = ConservativePressure(;
        iterations = 2, solve_every = 2, free_surface_threshold = 0.0,
        max_correction_ratio = 0.5, apply_to_density = false, bulk_viscosity = 0.15,
        shifting_pressure_coeff = 0.001, shifting_flow_coeff = 12.0,
        shifting_mode = :conservative_ale, conservative_viscosity = 0.0,
        salih_consistent_operators = true, velocity_filter = 0.0, edge_weight = :kernel)
    n_total = n_fluid + n_wall

    meta_full = SimulationMetaData{D, T, NoShifting, NoKernelOutput, SalihBC}(
        SimulationName = "SalihCPFull", SaveLocation = tempdir(),
        GPUDoublePosition = double_position, GPUCompactBuffers = false,
        GPUCacheInteractionFields = (D == 2), GPUBoundaryForces = false, GPUFuseCorrector = true)
    host_full = AllocateDataStructures(geometry, meta_full)
    gpu_full = upload_particles(host_full, meta_full)
    cl_full = CellListWorkspace{D, position_float_type(meta_full)}(n_total; partitioned = true)
    sup_full = GPUSupportArrays{D, T}(gpu_full, meta_full; kernel, fuse_predictor = false, fuse_corrector = true)
    cp_full = ConservativePressureState(cp_cfg, Val(D), T, n_total)
    full_bytes = device_buffer_bytes((gpu_full, sup_full, cl_full, cp_full))
    full_host = host_particle_bytes(host_full)
    GC.gc(); CUDA.reclaim()

    meta_comp = SimulationMetaData{D, T, NoShifting, NoKernelOutput, SalihBC}(
        SimulationName = "SalihCPComp", SaveLocation = tempdir(),
        GPUDoublePosition = double_position, GPUCompactBuffers = true,
        GPUCacheInteractionFields = (D == 2), GPUBoundaryForces = false, GPUFuseCorrector = true)
    host_comp = AllocateDataStructures(geometry, meta_comp)
    gpu_comp = upload_particles(host_comp, meta_comp; partitioned_salih = true)
    cl_comp = CellListWorkspace{D, position_float_type(meta_comp)}(n_total; partitioned = true,
        multi_cells = SPHExampleGPU.SPHCellList.cell_id_multi_cells_alias(gpu_comp.CellID))
    cl_comp.n_fluid = n_fluid
    sup_comp = GPUSupportArrays{D, T}(gpu_comp, meta_comp; kernel, fuse_predictor = false, fuse_corrector = true,
        partitioned_salih = true, omit_salih_velocity = true, n_fluid = n_fluid)
    cp_comp = ConservativePressureState(cp_cfg, Val(D), T, n_fluid;
        n_tau = n_total, n_total = n_total, prefer_fused = true,
        r_scratch = gpu_comp.AccRate !== nothing ? gpu_comp.AccRate : gpu_comp.Acceleration,
        reorder_scratch = cl_comp.ReorderScratch,
        p_scratch = gpu_comp.scratch.Position)
    comp_bytes = device_buffer_bytes((gpu_comp, sup_comp, cl_comp, cp_comp))
    comp_host = host_particle_bytes(host_comp)
    GC.gc(); CUDA.reclaim()

    @printf("%-28s %9d %12.4f %12.4f %9.2f %12.4f %12.4f %9.2f\n", label, n_total,
        full_host / 2.0^20, comp_host / 2.0^20, 100 * (1 - comp_host / full_host),
        full_bytes / 2.0^20, comp_bytes / 2.0^20, 100 * (1 - comp_bytes / full_bytes))
end

function main()
    println("GPU: ", CUDA.name(CUDA.device()), "; Float32 physics / Float64 positions")
    println("Host SimParticles and live GPU particle, reorder, support and rebuilt cell-grid buffers; excludes output, motion, reductions and allocator pool.")
    @printf("%-28s %9s %12s %12s %9s %12s %12s %9s\n",
        "case", "particles", "host full", "host comp", "host %", "gpu full", "gpu comp", "gpu %")
    for dx in (0.02, 0.005)
        case = generated_wedge_case(Float32, tempdir(); dx)
        report(case.SimGeometry, case.SimMetaData, case.SimKernel, case.SimConstants, "StillWedge dx=$dx")
    end
    points = vec([SVector{3, Float32}(0.02f0 * i, 0.02f0 * j, 0.02f0 * k)
                  for i in 0:63, j in 0:63, k in 0:63])
    geometry = [SPHGeometry{3, Float32}(points; Density = 1000, GroupMarker = 1, Type = Fluid)]
    metadata = SimulationMetaData{3, Float32}(SimulationName = "Memory3D", SaveLocation = tempdir())
    kernel = SPHKernelInstance{3, Float32}(WendlandC2(); dx = 0.02f0)
    report(geometry, metadata, kernel, SimulationConstants{Float32}(dx = 0.02), "Uniform3D 64^3")
    println("\nSalihBC + ConservativePressure (:conservative_ale, pre-rebuild GPU particle + support + cell-list + CP buffers):")
    @printf("%-28s %9s %12s %12s %9s %12s %12s %9s\n",
        "case", "particles", "host full", "host comp", "host %", "gpu full", "gpu comp", "gpu %")
    report_salih_cp_ale(2, 80_000, 20_000, "Salih+CP ALE 2D F32 80/20"; double_position = false)
    report_salih_cp_ale(3, 80_000, 20_000, "Salih+CP ALE 3D F32 80/20"; double_position = false)
    report_salih_cp_ale(3, 60_000, 40_000, "Salih+CP ALE 3D F32 60/40"; double_position = false)
    report_salih_cp_ale(3, 80_000, 20_000, "Salih+CP ALE 3D dbl 80/20"; double_position = true)

    println("\nQuantized 16-bit Storage (GPUQuantizedStorage = true, Float32 device positions):")
    @printf("%-28s %9s %12s %12s %9s\n", "case", "particles", "gpu comp", "gpu Q16", "Q16 %")
    for (D, n, label, isph) in (
        (3, 64^3, "WCSPH 3D 64^3", false),
        (3, 64^3, "ISPH 3D 64^3 (MG+shift)", true),
        (2, 100_000, "ISPH 2D 100k (MG+shift)", true),
    )
        pts_q = [SVector{D, Float32}(ntuple(d -> 0.02f0 * ((i + d) % 64), D)) for i in 1:n]
        geom_q = [SPHGeometry{D, Float32}(pts_q; Density = 1000, GroupMarker = 1, Type = Fluid)]
        kq = SPHKernelInstance{D, Float32}(WendlandC2(); dx = 0.02f0)
        cq = SimulationConstants{Float32}(dx = 0.02)
        ts = isph ? ISPHTimeStepping(; preconditioner = :multigrid, shifting_strength = 0.5) : SymplecticTimeStepping()
        bs = Float64[]
        for quant in (false, true)
            mq = SimulationMetaData{D, Float32}(SimulationName = "MQ", SaveLocation = tempdir(),
                GPUCompactBuffers = true, GPUDoublePosition = false, GPUQuantizedStorage = quant, TimeSteppingMode = ts)
            gq = upload_particles(AllocateDataStructures(geom_q, mq), mq; rho0 = cq.ρ₀)
            clq = CellListWorkspace{D, Float32}(n;
                multi_cells = SPHExampleGPU.SPHCellList.cell_id_multi_cells_alias(gq.CellID),
                reorder_scratch = isph ? nothing : SPHExampleGPU.SPHCellList.acceleration_reorder_scratch_alias(gq))
            sq = GPUSupportArrays{D, Float32}(gq, mq)
            if isph
                stq = SPHExampleGPU.SPHCellList.allocate_isph_state(gq, ArtificialViscosity();
                    shifting = true, reorder_scratch = clq.ReorderScratch, compact = true)
                isempty(stq.ppe.z) && (stq.ppe.z = CUDA.zeros(Float32, n))
                isempty(stq.ppe.d_alt) && (stq.ppe.d_alt = CUDA.zeros(Float32, n))
                SPHExampleGPU.SPHCellList.rebuild_cell_list!(gq, clq, kq.H⁻¹; support = sq, constants = cq, kernel = kq, position_scratch = stq.acc_proj)
                push!(bs, device_buffer_bytes((gq, sq, clq, stq)))
            else
                SPHExampleGPU.SPHCellList.rebuild_cell_list!(gq, clq, kq.H⁻¹; support = sq, constants = cq, kernel = kq)
                push!(bs, device_buffer_bytes((gq, sq, clq)))
            end
            GC.gc(); CUDA.reclaim()
        end
        @printf("%-28s %9d %12.4f %12.4f %9.2f\n", label, n, bs[1]/2^20, bs[2]/2^20, 100*(1 - bs[2]/bs[1]))
    end
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    GPUMemoryBenchmark.main()
end
