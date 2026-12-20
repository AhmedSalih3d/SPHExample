module PackedVelRhoAndSphClipTests

using Test, SPHExampleGPU, CUDA, StaticArrays, LinearAlgebra

const G = SPHExampleGPU.GPUCellGrid

include(joinpath(@__DIR__, "..", "benchmark", "cases.jl"))

function vel_rho_roundtrip_kernel!(dst, src_v, src_r, out_v, out_r, n::Int32)
    i = G.thread_index()
    i > n && return nothing
    @inbounds begin
        G.store_vel_rho!(dst, i, src_v[i], src_r[i])
        vr = G.load_vel_rho(dst, i)
        out_v[i] = vr.vel
        out_r[i] = vr.rho
    end
    return nothing
end

function fastmath_nonfinite_clip_kernel!(out_lo, out_hi, out_bits, rels, deltas, grid, s, H, H², H⁻¹, n::Int32)
    i = G.thread_index()
    i > n && return nothing
    row = G.CellRow(Int32(0), Int32(0), Int32(0))
    @inbounds begin
        lo, hi = G.spherical_row_xbounds(grid, row, rels[i], s, H, H², H⁻¹, deltas[i])
        out_lo[i] = lo
        out_hi[i] = hi
        out_bits[i] = G.overflow_bits(deltas[i])
    end
    return nothing
end

function coherent_overflow_last_block_kernel!(ov_dev, done, out_val, target_ov::Float32)
    tid = threadIdx().x
    # Mirror `final_step_kernel!` -> `complete_final_step!` -> `finish_kernel!`:
    # every block reads `ov_dev[1]` before the fence (potentially caching 0 in L1),
    # block 1 publishes a larger overflow via `block_update_cell_overflow!`,
    # and the last block to finish reads `load_cell_overflow_coherent` after `threadfence()`.
    _ = @inbounds ov_dev[1]
    local_ov = (blockIdx().x == Int32(1) && tid == Int32(1)) ? target_ov : 0.0f0
    G.block_update_cell_overflow!(ov_dev, local_ov, Int32(1))
    sync_threads()
    last = CuStaticSharedArray(Int32, 1)
    if tid == Int32(1)
        CUDA.threadfence()
        ticket = CUDA.atomic_add!(pointer(done), Int32(1))
        is_last = ticket == gridDim().x - Int32(1)
        is_last && CUDA.threadfence()
        @inbounds last[1] = Int32(is_last)
    end
    sync_threads()
    if (@inbounds last[1]) != Int32(0) && tid == Int32(1)
        @inbounds out_val[1] = G.load_cell_overflow_coherent(ov_dev, Float32)
    end
    return nothing
end

function run_bench_case(build, ::Type{T}; R = 1, Rx = 4, bf = true, part = true,
                        pack_vr = true, sph_clip = true, skin = 0.0,
                        double_pos = true, fuse = true, lanes = 1,
                        scheme = SymplecticTimeStepping(), sim_time = 0.006,
                        damping = nothing) where {T}
    return mktempdir() do save
        kw = build(T, save)
        meta = kw.SimMetaData
        meta.GPUCellSubdivision = R
        meta.GPUXCellSubdivision = Rx
        meta.GPUBoundaryForces = bf
        meta.GPUPartitionedCellList = part
        meta.GPUPackVelRho = pack_vr
        meta.GPUSphericalRowClip = sph_clip
        meta.GPURebuildSkin = skin
        meta.GPUDoublePosition = double_pos
        meta.GPUFusePredictor = fuse
        meta.GPULanesPerParticle = lanes
        meta.GPUUseGraph = true
        meta.GPUAsyncOutput = false
        meta.SimulationTime = sim_time
        meta.OutputTimes = sim_time
        host = AllocateDataStructures(kw.SimGeometry, meta)
        logger = SimulationLogger(save)
        res = try
            redirect_stdout(devnull) do
                RunSimulation(; merge(kw, (; SimTimeStepping = scheme, SimDamping = damping))...,
                    SimParticles = host, SimLogger = logger)
            end
        finally
            close(logger.LoggerIo)
        end
        ord = sortperm(host.ID)
        return (; pos = copy(host.Position[ord]), vel = copy(host.Velocity[ord]),
                  rho = copy(host.Density[ord]), steps = meta.Iteration,
                  rebuilds = res.diagnostics.cell_list_rebuilds,
                  cfg = res.configuration.effective)
    end
end

function run_synthetic_3d_updated_mdbc(; R = 2, Rx = 4, pack_vr = true, sph_clip = true,
                                       skin = 0.0, lanes = 1, bf = false)
    return mktempdir() do save
        T = Float32
        dx = T(0.04)
        wall_pts = SVector{3, T}[]
        ghost_pts = SVector{3, T}[]
        normals = SVector{3, T}[]
        for i in 0:5, j in 0:5
            w = SVector{3, T}(i * dx, j * dx, zero(T))
            nrm = SVector{3, T}(zero(T), zero(T), dx)
            push!(wall_pts, w)
            push!(ghost_pts, w + nrm)
            push!(normals, nrm)
        end
        fluid_pts = [SVector{3, T}(i * dx, j * dx, k * dx) for i in 1:4 for j in 1:4 for k in 1:4]
        geom = [
            SPHGeometry{3, T}(Particles = particle_struct_array(wall_pts, T(1000);
                GhostPoints = ghost_pts, GhostNormals = normals),
                GroupMarker = 1, Type = Moving,
                Motion = MotionDetails{3, T}(Velocity = T(0.25), StartTime = zero(T), Duration = one(T),
                    Direction = SVector{3, T}(1, 0, 0))),
            SPHGeometry{3, T}(fluid_pts; Density = 1002, GroupMarker = 2, Type = Fluid),
        ]
        consts = SimulationConstants{T}(dx = dx, c₀ = T(20), g = T(9.81), m₀ = T(1000) * dx^3)
        meta = SimulationMetaData{3, T, NoShifting, NoKernelOutput, UpdatedMDBC}(
            SimulationName = "Synth3DUpdatedMDBC", SaveLocation = save,
            SimulationTime = 0.006, OutputTimes = 0.006,
            VisualizeInParaview = false, OpenLogFile = false,
            GPUCellSubdivision = R, GPUXCellSubdivision = Rx,
            GPUBoundaryForces = bf, GPUPackVelRho = pack_vr,
            GPUSphericalRowClip = sph_clip, GPURebuildSkin = skin,
            GPUDoublePosition = true, GPULanesPerParticle = lanes,
            GPUUseGraph = true, GPUAsyncOutput = false)
        host = AllocateDataStructures(geom, meta)
        logger = SimulationLogger(save)
        res = try
            redirect_stdout(devnull) do
                RunSimulation(SimGeometry = geom, SimMetaData = meta, SimConstants = consts,
                    SimKernel = SPHKernelInstance{3, T}(WendlandC2(); dx = dx),
                    SimLogger = logger, SimParticles = host,
                    SimViscosity = ArtificialViscosity(),
                    SimDensityDiffusion = LinearDensityDiffusion(),
                    SimTimeStepping = SymplecticTimeStepping())
            end
        finally
            close(logger.LoggerIo)
        end
        ord = sortperm(host.ID)
        return (; pos = copy(host.Position[ord]), vel = copy(host.Velocity[ord]),
                  rho = copy(host.Density[ord]), steps = meta.Iteration,
                  cfg = res.configuration.effective)
    end
end

function run_synthetic_3d_floating(; R = 2, Rx = 4, pack_vr = true, sph_clip = true, lanes = 1)
    return mktempdir() do save
        T = Float32
        dx = T(0.04)
        fluid_pts = [SVector{3, T}(i * dx, j * dx, k * dx) for i in 0:5 for j in 0:5 for k in 0:3]
        float_pts = [SVector{3, T}((2 + i) * dx, (2 + j) * dx, (4 + k) * dx) for i in 0:1 for j in 0:1 for k in 0:1]
        geom = [
            SPHGeometry{3, T}(fluid_pts; Density = 1000, GroupMarker = 1, Type = Fluid),
            SPHGeometry{3, T}(float_pts; Density = 1000, GroupMarker = 2, Type = Floating,
                Floating = FloatingDetails{T}(RelativeWeight = T(0.8))),
        ]
        consts = SimulationConstants{T}(dx = dx, c₀ = T(20), g = T(9.81), m₀ = T(1000) * dx^3)
        meta = SimulationMetaData{3, T}(
            SimulationName = "Synth3DFloating", SaveLocation = save,
            SimulationTime = 0.006, OutputTimes = 0.006,
            VisualizeInParaview = false, OpenLogFile = false,
            GPUCellSubdivision = R, GPUXCellSubdivision = Rx,
            GPUPackVelRho = pack_vr, GPUSphericalRowClip = sph_clip,
            GPUDoublePosition = true, GPULanesPerParticle = lanes,
            GPUUseGraph = true, GPUAsyncOutput = false)
        host = AllocateDataStructures(geom, meta)
        logger = SimulationLogger(save)
        res = try
            redirect_stdout(devnull) do
                RunSimulation(SimGeometry = geom, SimMetaData = meta, SimConstants = consts,
                    SimKernel = SPHKernelInstance{3, T}(WendlandC2(); dx = dx),
                    SimLogger = logger, SimParticles = host,
                    SimViscosity = ArtificialViscosity(),
                    SimDensityDiffusion = LinearDensityDiffusion(),
                    SimTimeStepping = SymplecticTimeStepping())
            end
        finally
            close(logger.LoggerIo)
        end
        ord = sortperm(host.ID)
        return (; pos = copy(host.Position[ord]), vel = copy(host.Velocity[ord]),
                  rho = copy(host.Density[ord]), steps = meta.Iteration,
                  cfg = res.configuration.effective)
    end
end

@testset "Packed VelRho4 and spherical row-range clipping" begin
    @testset "ISPH spherical clip padding expands candidate rows only" begin
        T = Float32
        kernel = SPHKernelInstance{3, T}(WendlandC2(); h = T(0.5))
        padded_kernel = SPHKernelInstance{3, T}(
            WendlandC2(); h = T(0.5), sph_clip_padding = T(0.1),
        )
        grid = G.CellGrid{3, 2, 2}(
            ntuple(_ -> Int32(0), 3), ntuple(_ -> Int32(16), 3), Int32(16^3),
        )
        s = G.cell_size(grid, kernel.H)
        rel = zero(SVector{3, T})
        r_z², ok_dz = SPHExampleGPU.GPUPPE._ppe_sph_clip_dz_r2(
            rel, true, s, kernel, Int32(2),
        )
        lo, hi = SPHExampleGPU.GPUPPE._ppe_sph_clip_row_xbounds(
            grid, rel, true, s, kernel, Int32(2), r_z², ok_dz,
        )
        r_z²_pad, ok_dz_pad = SPHExampleGPU.GPUPPE._ppe_sph_clip_dz_r2(
            rel, true, s, padded_kernel, Int32(2),
        )
        lo_pad, hi_pad = SPHExampleGPU.GPUPPE._ppe_sph_clip_row_xbounds(
            grid, rel, true, s, padded_kernel, Int32(2), r_z²_pad, ok_dz_pad,
        )
        @test kernel.H == padded_kernel.H
        @test kernel.H² == padded_kernel.H²
        @test lo > hi
        @test lo_pad <= hi_pad
        @test_throws ArgumentError SPHKernelInstance{3, T}(
            WendlandC2(); h = T(0.5), sph_clip_padding = T(-0.1),
        )
    end

    @testset "VelRho4 layout, canonical views and 128-bit device round-trip" begin
        @test sizeof(G.VelRho{3, Float32}) == 16
        n = 64
        v_h = [SVector{3, Float32}(Float32(i) * -0.37f0, Float32(i) * 1.25f0, i == 7 ? Float32(1e-40) : Float32(-0.5f0)) for i in 1:n]
        r_h = Float32[995.0f0 + 0.13f0 * i for i in 1:n]
        vr_d = CuVector{G.VelRho{3, Float32}}(undef, n)
        out_v = CuVector{SVector{3, Float32}}(undef, n)
        out_r = CuVector{Float32}(undef, n)
        @cuda threads=64 blocks=1 vel_rho_roundtrip_kernel!(vr_d, CuArray(v_h), CuArray(r_h), out_v, out_r, Int32(n))
        @test Array(out_v) == v_h
        @test Array(out_r) == r_h

        # Component views read/write independently without extra device memory or cross-field clobbering.
        vv = G.VelRhoVelView(vr_d)
        rv = G.VelRhoRhoView(vr_d)
        @test G.vel_rho_pair(vv, rv) === vr_d
        @test Base.mightalias(vv, vr_d) && Base.mightalias(rv, vr_d) && Base.mightalias(vv, rv)
        @test !Base.mightalias(vv, out_v)
        @test Array(vv) == v_h
        @test Array(rv) == r_h
        @test SPHExampleGPU.SimulationLoggerConfiguration.device_buffer_bytes((vr_d, vv, rv)) == n * 16
        fill!(rv, 1005.25f0)
        @test Array(vv) == v_h
        @test all(==(1005.25f0), Array(rv))
        rv .+= 2.5f0
        @test all(==(1007.75f0), Array(rv))
        @test Array(vv) == v_h
        copyto!(vv, fill(SVector{3, Float32}(1f0, -2f0, 3f0), n))
        @test all(==(SVector{3, Float32}(1f0, -2f0, 3f0)), Array(vv))
        @test all(==(1007.75f0), Array(rv))
        v_copy = copy(vv)
        r_copy = copy(rv)
        @test v_copy isa CuVector{SVector{3, Float32}} && Array(v_copy) == Array(vv)
        @test r_copy isa CuVector{Float32} && Array(r_copy) == Array(rv)
    end

    @testset "overflow bit encoding is conservative for Float32, Float64 and nonfinite values" begin
        @test G.overflow_bits(0.0f0) == UInt32(0)
        @test G.overflow_bits(-1.0f0) == UInt32(0)
        @test G.overflow_bits(0.0) == UInt32(0)
        @test G.overflow_bits(-0.5) == UInt32(0)

        x32 = 0.0375f0
        @test reinterpret(Float32, G.overflow_bits(x32)) == x32
        x64 = 0.0375 + 1e-12
        b64 = G.overflow_bits(x64)
        @test Float64(reinterpret(Float32, b64)) >= x64

        @test isinf(reinterpret(Float32, G.overflow_bits(Inf32)))
        @test isinf(reinterpret(Float32, G.overflow_bits(NaN32)))
        @test isinf(reinterpret(Float32, G.overflow_bits(Inf)))
        @test isinf(reinterpret(Float32, G.overflow_bits(NaN)))
    end

    @testset "spherical_row_xbounds never excludes any point within H (2D and 3D)" begin
        for (D, R, Rx) in ((2, 2, 4), (3, 2, 4), (3, 2, 2)), T in (Float32, Float64)
            H = T(0.1)
            H² = H * H
            H⁻¹ = inv(H)
            grid = CellGrid{D, R, Rx}(ntuple(_ -> Int32(0), D), ntuple(_ -> Int32(16), D), Int32(16^D))
            s = cell_size(grid, H)
            sx = G.axis_scale(s, 1)
            sy = G.axis_scale(s, 2)
            sz = D == 3 ? G.axis_scale(s, 3) : zero(T)

            for δ in (zero(T), T(0.04) * H, T(0.12) * H)
                skipped = 0
                total_rows = 0
                for rel in (
                    SVector{D, T}(ntuple(_ -> zero(T), D)),
                    SVector{D, T}(ntuple(d -> T(0.5) * G.axis_scale(s, d) + δ, D)),
                    SVector{D, T}(ntuple(d -> -T(0.5) * G.axis_scale(s, d) - δ, D)),
                )
                    for row in G.cell_rows(grid)
                        total_rows += 1
                        dx_lo, dx_hi = G.spherical_row_xbounds(grid, row, rel, s, H, H², H⁻¹, δ)
                        if dx_lo > dx_hi
                            skipped += 1
                        else
                            @test -Int32(Rx) <= dx_lo <= dx_hi <= Int32(Rx)
                        end
                        # Check closest possible point in every subcell dx in -Rx:Rx.
                        for dx in -Int32(Rx):Int32(Rx)
                            ux = abs(rel[1] - T(dx) * sx)
                            uy = abs(rel[2] - T(row.dy) * sy)
                            uz = D == 3 ? abs(rel[3] - T(row.dz) * sz) : zero(T)
                            mx = max(zero(T), ux - (T(0.5) * sx + δ))
                            my = max(zero(T), uy - (T(0.5) * sy + δ))
                            mz = D == 3 ? max(zero(T), uz - (T(0.5) * sz + δ)) : zero(T)
                            if mx * mx + my * my + mz * mz <= H²
                                @test dx_lo <= dx <= dx_hi
                            end
                        end
                    end
                end
                # Corner rows at R=2 must actually be pruned for small δ.
                if D == 3 && δ <= T(0.04) * H
                    @test skipped > 0
                end
            end

            # Non-finite overflow or relative coordinates fall back to full [-Rx, Rx] box.
            nonfinite_cases = (
                (zero(SVector{D, T}), T(Inf)),
                (zero(SVector{D, T}), T(NaN)),
                (SVector{D, T}(ntuple(d -> d == 1 ? T(NaN) : zero(T), D)), zero(T)),
                (SVector{D, T}(ntuple(d -> d == 1 ? T(Inf) : zero(T), D)), T(Inf)),
                (SVector{D, T}(ntuple(d -> d == 2 ? T(NaN) : zero(T), D)), zero(T)),
            )
            for (rel_bad, δ_bad) in nonfinite_cases
                for row in G.cell_rows(grid)
                    dx_lo, dx_hi = G.spherical_row_xbounds(grid, row, rel_bad, s, H, H², H⁻¹, δ_bad)
                    @test dx_lo == -Int32(Rx) && dx_hi == Int32(Rx)
                end
            end
        end

        # Verify bitwise finiteness guards survive GPU fastmath=true compilation.
        grid3 = CellGrid{3, 2, 4}((Int32(0), Int32(0), Int32(0)), (Int32(16), Int32(16), Int32(16)), Int32(16^3))
        H3 = 0.1f0
        s3 = cell_size(grid3, H3)
        rels_h = SVector{3, Float32}[
            SVector(NaN32, 0f0, 0f0),
            SVector(Inf32, 0f0, 0f0),
            SVector(0f0, NaN32, 0f0),
            SVector(0f0, 0f0, -Inf32),
            SVector(0f0, 0f0, 0f0),
        ]
        deltas_h = Float32[0f0, Inf32, 0f0, 0f0, NaN32]
        out_lo = CUDA.zeros(Int32, length(rels_h))
        out_hi = CUDA.zeros(Int32, length(rels_h))
        out_bits = CUDA.zeros(UInt32, length(rels_h))
        @cuda fastmath=true threads=32 blocks=1 fastmath_nonfinite_clip_kernel!(
            out_lo, out_hi, out_bits, CuArray(rels_h), CuArray(deltas_h), grid3, s3, H3, H3 * H3, inv(H3), Int32(length(rels_h)))
        @test all(==(-Int32(4)), Array(out_lo))
        @test all(==(Int32(4)), Array(out_hi))
        bits_h = Array(out_bits)
        @test bits_h[2] == reinterpret(UInt32, Inf32)
        @test bits_h[5] == reinterpret(UInt32, Inf32)
    end

    @testset "two-slot cell_overflow, coherent finish read, and launch guards" begin
        # Cross-block coherent read after threadfence sees block 1's update even when last block cached 0.
        ov_dev = CUDA.zeros(UInt32, 2)
        done = CUDA.zeros(Int32, 1)
        out_val = CUDA.zeros(Float32, 1)
        target_ov = 0.03125f0
        @cuda threads=256 blocks=16 coherent_overflow_last_block_kernel!(ov_dev, done, out_val, target_ov)
        @test only(Array(out_val)) == target_ov

        # Fused prediction with threads=512 (block_update_cell_overflow! > 256 threads) writes slot 2
        # without mutating slot 1, and rejects 1-slot cell_overflow buffers.
        kw = dambreak_3d(Float32, tempdir())
        meta = kw.SimMetaData
        meta.GPUCellSubdivision = 2
        meta.GPUXCellSubdivision = 4
        meta.GPUDoublePosition = true
        host = AllocateDataStructures(kw.SimGeometry, meta)
        gpu = upload_particles(host, meta)
        cl = CellListWorkspace{3, Float64}(length(host); reach = 2, x_reach = 4, partitioned = true)
        @test length(cl.cell_overflow) == G.CELL_OVERFLOW_SLAB_LEN
        cl_r1 = CellListWorkspace{3, Float64}(length(host); reach = 1, x_reach = 4, partitioned = true)
        @test length(cl_r1.cell_overflow) == 2
        sup = GPUSupportArrays{3, Float32}(gpu, meta; fuse_predictor = true)
        @test gpu.VelRho !== nothing && gpu.scratch.VelRho !== nothing
        @test sup.VelRho === nothing && sup.VelRhoₙ⁺ === nothing && isempty(sup.ρₙ⁺)
        SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cl, kw.SimKernel.H⁻¹; support = sup, constants = kw.SimConstants, kernel = kw.SimKernel)
        pos_half, vel_half = SPHExampleGPU.SPHCellList.predictor_arrays(sup, gpu)
        rho_half = SPHExampleGPU.SPHCellList.predictor_density(sup, gpu)
        vr_acc = SPHExampleGPU.SPHCellList.accepted_vel_rho(gpu)
        vr_half = SPHExampleGPU.SPHCellList.predictor_vel_rho(sup, gpu)
        @test vr_acc === gpu.VelRho && vr_half === gpu.scratch.VelRho
        @test !Base.mightalias(vr_acc, vr_half)
        step = SPHExampleGPU.GPUStepState.HostStep(Float64(0.001), 0.0)
        pred_out = (; position = pos_half, velocity = vel_half, density = rho_half,
            source_position = gpu.Position, source_velocity = gpu.Velocity, source_density = gpu.Density,
            source_vel_rho = vr_acc,
            types = gpu.Type, pos_cells = sup.PosCellsₙ⁺, cell_ids = gpu.CellID, grid = cl.grid_dev,
            H = kw.SimKernel.H, inverse_density = sup.InvDensityₙ⁺, pressure = sup.Pressureₙ⁺,
            vel_rho = vr_half, cell_overflow = cl.cell_overflow, reuse_predictors = Val(sup.ReusePredictors))
        @test_throws DimensionMismatch SPHExampleGPU.GPUKernels.launch_interactions!(
            sup.dρdtI, gpu.Acceleration, gpu.Kernel, gpu.KernelGradient, sup.∇Cᵢ, sup.∇◌rᵢ,
            gpu.Position, gpu.Density, gpu.Velocity, gpu.Type, cl.CellStart, gpu.CellID, cl.grid_dev, step,
            kw.SimDensityDiffusion, kw.SimViscosity, kw.SimKernel, kw.SimConstants, Val(false), Val(false);
            threads = 128, lanes = Val(1), pos_cells = sup.PosCells, predictor_output = merge(pred_out, (; cell_overflow = CUDA.zeros(UInt32, 1))),
            wall_cell_start = cl.WallCellStart, n_fluid_dev = cl.n_fluid_dev,
            vel_rho = vr_acc, cell_overflow = cl.cell_overflow, spherical_row_clip = Val(true))

        fill!(cl.cell_overflow, UInt32(0))
        SPHExampleGPU.GPUKernels.launch_interactions!(
            sup.dρdtI, gpu.Acceleration, gpu.Kernel, gpu.KernelGradient, sup.∇Cᵢ, sup.∇◌rᵢ,
            gpu.Position, gpu.Density, gpu.Velocity, gpu.Type, cl.CellStart, gpu.CellID, cl.grid_dev, step,
            kw.SimDensityDiffusion, kw.SimViscosity, kw.SimKernel, kw.SimConstants, Val(false), Val(false);
            threads = 512, lanes = Val(1), pos_cells = sup.PosCells, predictor_output = pred_out,
            wall_cell_start = cl.WallCellStart, n_fluid_dev = cl.n_fluid_dev,
            vel_rho = vr_acc, cell_overflow = cl.cell_overflow, spherical_row_clip = Val(true))
        CUDA.synchronize()
        ov_slots = Array(cl.cell_overflow)
        @test ov_slots[1] == UInt32(0)
        @test all(iszero, @view ov_slots[3:66])

        # Hoisted dz-plane pruning matches spherical_row_xbounds across all (dy, dz) rows.
        grid3 = cl.grid
        H3 = Float32(kw.SimKernel.H)
        H3² = H3 * H3
        H3⁻¹ = inv(H3)
        s3 = G.cell_size(grid3, H3)
        for rel in (SVector{3, Float32}(0.001f0, 0.002f0, 0.001f0),
                    SVector{3, Float32}(G.axis_scale(s3, 1) * 0.95f0, G.axis_scale(s3, 2) * 0.05f0, G.axis_scale(s3, 3) * 0.98f0),
                    SVector{3, Float32}(NaN32, 0.0f0, 0.0f0)),
            δ in (0.0f0, 0.004f0, 0.02f0, NaN32)
            rel_ok = G._rel_finite(rel)
            for dz in Int32(-2):Int32(2)
                r_z², ok_dz = G.sph_clip_dz_r2(rel, rel_ok, s3, H3, δ, dz)
                if ok_dz && r_z² > H3²
                    for dy in Int32(-2):Int32(2)
                        row = G.CellRow(Int32(0), dy, dz)
                        lo_ref, hi_ref = G.spherical_row_xbounds(grid3, row, rel, s3, H3, H3², H3⁻¹, δ)
                        @test lo_ref > hi_ref
                    end
                else
                    for dy in Int32(-2):Int32(2)
                        row = G.CellRow(Int32(0), dy, dz)
                        lo_ref, hi_ref = G.spherical_row_xbounds(grid3, row, rel, s3, H3, H3², H3⁻¹, δ)
                        lo_h, hi_h = G.sph_clip_row_xbounds(grid3, rel, rel_ok, s3, H3, H3², H3⁻¹, δ, dy, r_z², ok_dz)
                        @test (lo_h > hi_h) == (lo_ref > hi_ref)
                        if lo_ref <= hi_ref
                            @test lo_h == lo_ref && hi_h == hi_ref
                        end
                    end
                end
            end
        end

        # Localized per-z-slab overflow isolates distant splashes from calm slabs,
        # while 2-slot fallback arrays still return the global overflow.
        ov_slab = zeros(UInt32, G.CELL_OVERFLOW_SLAB_LEN)
        ov_slab[1] = reinterpret(UInt32, 0.03f0)
        ov_slab[3 + (25 & 63)] = reinterpret(UInt32, 0.03f0)
        @test G.load_slab_overflow(ov_slab, Int32(25), Float32, Val(false)) == 0.03f0
        @test G.load_slab_overflow(ov_slab, Int32(2), Float32, Val(false)) == 0.0f0
        ov_slab[67 + (2 & 63)] = reinterpret(UInt32, 0.01f0)
        @test G.load_slab_overflow(ov_slab, Int32(2), Float32, Val(true)) == 0.0f0
        @test G.load_slab_overflow(ov_slab, Int32(2), Float32, Val(false)) == 0.01f0
        ov_fallback = UInt32[reinterpret(UInt32, 0.02f0), reinterpret(UInt32, 0.05f0)]
        @test G.load_slab_overflow(ov_fallback, Int32(2), Float32, Val(true)) == 0.02f0
        @test G.load_slab_overflow(ov_fallback, Int32(2), Float32, Val(false)) == 0.05f0

        # Canonical OutputDownload stages VelRho in a single pinned buffer and unpacks cleanly.
        dl = SPHExampleGPU.SPHCellList.OutputDownload(gpu, (:ID, :Velocity, :Density); cells = false)
        try
            @test dl.vel_rho !== nothing
            @test length(dl.vel_rho) == length(gpu)
            SPHExampleGPU.SPHCellList.enqueue_download!(dl, gpu)
            back = deepcopy(host)
            SPHExampleGPU.SPHCellList.finish_download!(dl, back, cl.grid)
            @test back.Velocity == Array(gpu.Velocity)
            @test back.Density == Array(gpu.Density)
        finally
            SPHExampleGPU.SPHCellList.free!(dl)
        end

        # launch_mdbc! with a non-canonical external vel_rho still requires Velocity,
        # while canonical VelRhoRhoView updates gpu.VelRho in place without needing Velocity.
        unpacked_rho = copy(gpu.Density)
        @test_throws ArgumentError SPHExampleGPU.GPUKernels.launch_mdbc!(
            unpacked_rho, gpu.Position, CUDA.zeros(SVector{3, Float64}, 1), CuArray(Int32[1]),
            gpu.Type, cl.CellStart, cl.grid_dev, step, kw.SimKernel, kw.SimConstants;
            vel_rho = vr_acc)
        SPHExampleGPU.GPUKernels.launch_mdbc!(
            gpu.Density, gpu.Position, CUDA.zeros(SVector{3, Float64}, 1), CuArray(Int32[1]),
            gpu.Type, cl.CellStart, cl.grid_dev, step, kw.SimKernel, kw.SimConstants;
            vel_rho = vr_acc)
        CUDA.synchronize()
    end

    @testset "metadata validation and effective_configuration" begin
        @test_throws ArgumentError SimulationMetaData{3, Float32}(SimulationName = "x", SaveLocation = tempdir(), GPURebuildSkin = -0.01)
        @test_throws ArgumentError SimulationMetaData{3, Float32}(SimulationName = "x", SaveLocation = tempdir(), GPURebuildSkin = NaN)
        @test_throws ArgumentError SimulationMetaData{3, Float32}(SimulationName = "x", SaveLocation = tempdir(), GPURebuildSkin = Inf)

        k3 = SPHKernelInstance{3, Float32}(WendlandC2(); dx = 0.02f0)
        m_r1 = SimulationMetaData{3, Float32}(SimulationName = "x", SaveLocation = tempdir())
        @test_throws ArgumentError (m_r1.GPURebuildSkin = -0.1)
        c_r1 = effective_configuration(m_r1, k3, LinearDensityDiffusion(), ArtificialViscosity(); particle_count = 64)
        @test c_r1.effective.pack_vel_rho
        @test !c_r1.effective.spherical_row_clip
        @test c_r1.effective.rebuild_skin == 0.0

        m_r2 = SimulationMetaData{3, Float32}(SimulationName = "x", SaveLocation = tempdir(),
            GPUCellSubdivision = 2, GPUXCellSubdivision = 4, GPURebuildSkin = 0.04)
        c_r2 = effective_configuration(m_r2, k3, LinearDensityDiffusion(), ArtificialViscosity(); particle_count = 64)
        @test c_r2.effective.pack_vel_rho
        @test c_r2.effective.spherical_row_clip
        @test c_r2.effective.rebuild_skin == 0.04

        k2 = SPHKernelInstance{2, Float32}(WendlandC2(); dx = 0.02f0)
        m_2d = SimulationMetaData{2, Float32}(SimulationName = "x", SaveLocation = tempdir(), GPUCellSubdivision = 2)
        c_2d = effective_configuration(m_2d, k2, LinearDensityDiffusion(), ArtificialViscosity(); particle_count = 64)
        @test !c_2d.effective.pack_vel_rho
        @test c_2d.effective.spherical_row_clip

        k3_64 = SPHKernelInstance{3, Float64}(WendlandC2(); dx = 0.02)
        m_64 = SimulationMetaData{3, Float64}(SimulationName = "x", SaveLocation = tempdir(), GPUCellSubdivision = 2)
        c_64 = effective_configuration(m_64, k3_64, LinearDensityDiffusion(), ArtificialViscosity(); particle_count = 64)
        @test !c_64.effective.pack_vel_rho
        @test c_64.effective.spherical_row_clip
    end

    @testset "GPUPackVelRho is bit-exact across 3D Float32 modes" begin
        # DBC fused/unfused, partitioned/unpartitioned, single-neighbor, damping
        damp = DampingZone(SVector{3, Float32}(0.5f0, 0f0, 0f0), SVector{3, Float32}(1.5f0, 0f0, 0f0);
            rate = 1.0)
        for (fuse, part, double_pos, scheme, dmp) in (
            (true,  true,  true,  SymplecticTimeStepping(),     nothing),
            (false, true,  true,  SymplecticTimeStepping(),     damp),
            (true,  false, false, SymplecticTimeStepping(),     nothing),
            (false, true,  true,  SingleNeighborTimeStepping(), nothing),
        )
            a = run_bench_case(dambreak_3d, Float32; R = 1, Rx = 4, pack_vr = false, sph_clip = false,
                fuse, part, double_pos, scheme, damping = dmp, sim_time = 0.006)
            b = run_bench_case(dambreak_3d, Float32; R = 1, Rx = 4, pack_vr = true, sph_clip = false,
                fuse, part, double_pos, scheme, damping = dmp, sim_time = 0.006)
            @test !a.cfg.pack_vel_rho && b.cfg.pack_vel_rho
            @test a.steps == b.steps > 1
            @test a.pos == b.pos
            @test a.vel == b.vel
            @test a.rho == b.rho
        end

        # SimpleMDBC
        a_m = run_bench_case(duckling_3d_mdbc, Float32; R = 1, Rx = 4, pack_vr = false, sph_clip = false, sim_time = 0.004)
        b_m = run_bench_case(duckling_3d_mdbc, Float32; R = 1, Rx = 4, pack_vr = true, sph_clip = false, sim_time = 0.004)
        @test a_m.steps == b_m.steps > 1
        @test a_m.pos == b_m.pos && a_m.vel == b_m.vel && a_m.rho == b_m.rho

        # UpdatedMDBC + moving wall
        a_u = run_synthetic_3d_updated_mdbc(; R = 2, Rx = 4, pack_vr = false, sph_clip = true)
        b_u = run_synthetic_3d_updated_mdbc(; R = 2, Rx = 4, pack_vr = true, sph_clip = true)
        @test a_u.steps == b_u.steps > 1
        @test a_u.pos == b_u.pos && a_u.vel == b_u.vel && a_u.rho == b_u.rho

        # 3D Floating body
        a_f = run_synthetic_3d_floating(; R = 2, Rx = 4, pack_vr = false, sph_clip = true)
        b_f = run_synthetic_3d_floating(; R = 2, Rx = 4, pack_vr = true, sph_clip = true)
        @test a_f.steps == b_f.steps > 1
        @test a_f.pos == b_f.pos && a_f.vel == b_f.vel && a_f.rho == b_f.rho
    end

    @testset "GPUSphericalRowClip preserves exact neighbor set and GPURebuildSkin triggers cleanly" begin
        for (build, T, double_pos, part) in (
            (dambreak_3d,      Float32, true,  true),
            (dambreak_3d,      Float32, false, true),
            (dambreak_3d,      Float64, false, false),
            (duckling_3d_mdbc, Float32, true,  true),
            (still_wedge_mdbc, Float32, true,  true),
        )
            a = run_bench_case(build, T; R = 2, Rx = 4, sph_clip = false, skin = 0.0,
                double_pos, part, lanes = 1, sim_time = 0.006)
            b = run_bench_case(build, T; R = 2, Rx = 4, sph_clip = true, skin = 0.0,
                double_pos, part, lanes = 1, sim_time = 0.006)
            @test !a.cfg.spherical_row_clip && b.cfg.spherical_row_clip
            @test a.steps == b.steps > 1
            @test a.rebuilds == b.rebuilds
            tol = T === Float32 ? 1e-6 : 1e-12
            @test maximum(norm.(a.pos .- b.pos)) <= tol
            @test maximum(norm.(a.vel .- b.vel)) <= 10 * tol
            @test maximum(abs.(a.rho .- b.rho)) <= 1000 * tol
        end

        # UpdatedMDBC + moving wall and Floating body with SphClip
        a_u = run_synthetic_3d_updated_mdbc(; R = 2, Rx = 4, sph_clip = false)
        b_u = run_synthetic_3d_updated_mdbc(; R = 2, Rx = 4, sph_clip = true)
        @test a_u.steps == b_u.steps > 1
        @test maximum(norm.(a_u.pos .- b_u.pos)) == 0
        @test maximum(abs.(a_u.rho .- b_u.rho)) == 0

        a_f = run_synthetic_3d_floating(; R = 2, Rx = 4, sph_clip = false)
        b_f = run_synthetic_3d_floating(; R = 2, Rx = 4, sph_clip = true)
        @test a_f.steps == b_f.steps > 1
        @test maximum(norm.(a_f.pos .- b_f.pos)) == 0
        @test maximum(abs.(a_f.rho .- b_f.rho)) == 0

        # GPURebuildSkin triggers rebuilds once overflow reaches skin*H while matching physics.
        base = run_bench_case(dambreak_3d, Float32; R = 2, Rx = 4, sph_clip = true, skin = 0.0,
            lanes = 1, sim_time = 0.04)
        tight = run_bench_case(dambreak_3d, Float32; R = 2, Rx = 4, sph_clip = true, skin = 0.02,
            lanes = 1, sim_time = 0.04)
        @test tight.rebuilds > base.rebuilds
        @test tight.steps == base.steps
        @test maximum(norm.(tight.pos .- base.pos)) < 1e-5
        @test maximum(abs.(tight.rho .- base.rho)) < 1e-2
    end

    @testset "GPUNetDisplacementRebuild tracks live cell overflow and cuts rebuilds" begin
        S = SPHExampleGPU.GPUStepState
        K = SPHExampleGPU.GPUKernels
        k2 = SPHKernelInstance{2, Float32}(WendlandC2(); dx = 0.02f0)
        consts = SimulationConstants{Float32}(dx = 0.02f0, c₀ = 20.0f0, CFL = 0.2f0)
        red = SPHExampleGPU.GPUReductions.ReductionWorkspace{SVector{3, Float32}}(64)
        # Single-block reduction reporting non-zero per-step displacement r[3] = 0.4 * h
        fill!(red.partial, SVector{3, Float32}(0.0f0, 1.0f0, 0.4f0 * k2.h))
        ov = CUDA.zeros(UInt32, 2)

        # 1. Host-forced rebuild (F_DX = 1 + h) still triggers even with ov == 0.
        st = S.StepState{Float32}(; dt = 1f-4, time = 0.0, dx = 1.0f0 + k2.h)
        S.set_output_time!(st, 1.0)
        K.launch_finish!(st, red, k2, consts; cell_overflow = ov, net_disp_rebuild = true)
        S.readback!(st)
        @test st.ih[S.I_STOP] == S.STOP_REBUILD

        # 2. After rebuild (F_DX = 0, ov = 0), repeated large per-step r[3] does NOT
        # trigger rebuild when actual cell overflow stays 0.
        S.resume_after_rebuild!(st)
        S.set_slot!(st.i, st.ih, S.I_PHASE, S.PHASE_NEED_DT)
        K.launch_finish!(st, red, k2, consts; cell_overflow = ov, net_disp_rebuild = true)
        S.readback!(st)
        @test st.ih[S.I_STOP] == S.STOP_NONE
        @test st.fh[S.F_DX] == 0.0

        # 3. Once cell overflow reaches 0.5 * h (2 * ov >= h), STOP_REBUILD fires.
        copyto!(ov, UInt32[G.overflow_bits(0.5f0 * k2.h), UInt32(0)])
        S.set_slot!(st.i, st.ih, S.I_PHASE, S.PHASE_NEED_DT)
        K.launch_finish!(st, red, k2, consts; cell_overflow = ov, net_disp_rebuild = true)
        S.readback!(st)
        @test st.ih[S.I_STOP] == S.STOP_REBUILD
        @test st.fh[S.F_DX] ≈ Float64(k2.h)

        # 4. End-to-end: MovingSquare2D takes strictly fewer rebuilds with net-displacement rebuild.
        function run_ms(net_disp::Bool; skin = 0.0)
            dir = mktempdir()
            kw = moving_square_2d(Float32, dir; dx = 0.04)
            meta = kw.SimMetaData
            meta.SimulationTime = 0.08
            meta.OutputTimes = 0.08
            meta.GPUDoublePosition = true
            meta.GPUNetDisplacementRebuild = net_disp
            meta.GPURebuildSkin = skin
            host = AllocateDataStructures(kw.SimGeometry, meta)
            res = RunSimulation(; kw..., SimLogger = SimulationLogger(dir), SimParticles = host)
            rm(dir; recursive = true, force = true)
            return res
        end
        r_cum = run_ms(false)
        r_net = run_ms(true)
        r_skin = run_ms(true; skin = 0.05)
        @test !r_cum.configuration.effective.net_displacement_rebuild
        @test r_net.configuration.effective.net_displacement_rebuild
        @test r_net.diagnostics.cell_list_rebuilds < r_cum.diagnostics.cell_list_rebuilds
        @test r_skin.diagnostics.cell_list_rebuilds > r_net.diagnostics.cell_list_rebuilds
    end
end

end # module
