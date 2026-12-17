module ConservativePressureTests

using Test, CUDA, LinearAlgebra, StaticArrays, SPHExampleGPU

@testset "Graph-Laplacian antisymmetric pressure projection" begin
    # Disordered 2D and 3D particle clouds: verify BOTH exact pairwise momentum
    # conservation (∑ m_i a_i == 0 to machine precision, even for 1 iteration)
    # AND monotonic constant-pressure cancellation (max |a_i(p = c)| -> 0).
    for D in (2, 3)
        dx = 0.05
        m0 = 1000.0 * dx^D
        kern = SPHKernelInstance{D, Float64}(WendlandC2(); h = 1.5 * dx)
        rng = Iterators.product(ntuple(_ -> -2:2, D)...)
        pts = [SVector{D, Float64}(Tuple(idx)) * dx +
               SVector{D, Float64}(ntuple(d -> 0.12 * dx * sin(1.7 * sum(Tuple(idx)) + 2.3 * d), D))
               for idx in rng]
        n = length(pts)
        rho = [1000.0 + 5.0 * sin(Float64(i)) for i in 1:n]
        p_const = fill(12_000.0, n)
        p_lin = [12_000.0 + 500.0 * pts[i][1] - 300.0 * pts[i][end] for i in 1:n]

        # Baseline (0 iterations = standard symmetric SPH): exact momentum, nonzero constant-p error.
        a0_c, _, _ = conservative_pressure_reference(pts, rho, p_const, kern, m0, ConservativePressure(iterations = 0))
        @test norm(sum(a0_c)) < 1e-11
        err0 = maximum(norm, a0_c)
        @test err0 > 1e-3

        # 1 iteration: STILL exact pairwise momentum conservation!
        a1_l, _, _ = conservative_pressure_reference(pts, rho, p_lin, kern, m0, ConservativePressure(iterations = 1))
        @test norm(sum(a1_l)) < 1e-11

        # 40 iterations: exact momentum AND >100x reduction in constant-pressure error.
        cfg = ConservativePressure(iterations = 40, omega = 2 / 3, free_surface_threshold = 0.0)
        a40_c, _, _ = conservative_pressure_reference(pts, rho, p_const, kern, m0, cfg)
        a40_l, _, _ = conservative_pressure_reference(pts, rho, p_lin, kern, m0, cfg)
        @test norm(sum(a40_c)) < 1e-11
        @test norm(sum(a40_l)) < 1e-11
        @test maximum(norm, a40_c) < 1e-2 * err0

        # GPU parity with CPU reference when CUDA is available.
        if CUDA.functional()
            geom = [SPHGeometry{D, Float64}(pts; Density = rho, GroupMarker = 1, Type = Fluid)]
            meta = SimulationMetaData{D, Float64, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "CP", SaveLocation = tempdir(), GPUDoublePosition = true)
            host = AllocateDataStructures(geom, meta)
            gpu = upload_particles(host; position_type = Float64)
            cl = CellListWorkspace{D, Float64}(n)
            SPHExampleGPU.SPHCellList.rebuild_cell_list!(gpu, cl, kern.H⁻¹)
            ws = ConservativePressureWorkspace{D, Float64}(n)
            d_pres = CuArray(p_lin[Array(cl.Perm)])
            d_acc = CUDA.zeros(SVector{D, Float64}, n)
            launch_conservative_pressure_acceleration!(
                d_acc, ws, gpu.Position, gpu.Density, d_pres, cl.CellStart, cl.grid_dev, kern, m0, cfg)
            @test Array(d_acc) ≈ a40_l[Array(cl.Perm)] rtol = 1e-10 atol = 1e-10
        end
    end
end

end
