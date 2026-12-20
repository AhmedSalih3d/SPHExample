using Test
using SPHExample
using StaticArrays
using StructArrays
using LinearAlgebra

include("logging.jl")
include("measurements.jl")
measurement_output_tests(SPHExample)

@testset "viscosity models" begin
    @test ArtificialViscosity().α === 0.01
    @test ArtificialViscosity(0.02).α === 0.02
    @test ArtificialViscosity(α = 0.03).α === 0.03
    @test ArtificialViscosity(alpha = 0.04).α === 0.04
    @test ArtificialViscosity(0).α === 0.0
    @test_throws ArgumentError ArtificialViscosity(-0.01)
    @test_throws ArgumentError ArtificialViscosity(NaN)
    @test_throws ArgumentError ArtificialViscosity(α = 0.01, alpha = 0.02)

    @test Laminar().ν₀ === 1e-6
    @test Laminar(0.3).ν₀ === 0.3
    @test Laminar(ν₀ = 0.2).ν₀ === 0.2
    @test Laminar(ν = 0.25).ν₀ === 0.25
    @test Laminar(nu = 0.35).ν₀ === 0.35
    @test Laminar(0).ν₀ === 0.0
    @test_throws ArgumentError Laminar(-1e-6)
    @test_throws ArgumentError Laminar(Inf)
    @test_throws ArgumentError Laminar(ν₀ = 1e-6, nu = 1e-6)
    @test_throws ArgumentError Laminar(ν = 1e-6, nu = 1e-6)

    sps_default = LaminarSPS()
    @test sps_default.ν₀ === 1e-6
    @test sps_default.SmagorinskyConstant === 0.12
    @test sps_default.BlinConstant === 0.0066
    @test LaminarSPS(5e-5).ν₀ === 5e-5
    @test LaminarSPS(nu = 5e-5, SmagorinskyConstant = 0.15, BlinConstant = 0.005) === LaminarSPS(5e-5, 0.15, 0.005)
    @test_throws ArgumentError LaminarSPS(-1e-6)
    @test_throws ArgumentError LaminarSPS(ν₀ = 1e-6, nu = 1e-6)
    @test_throws ArgumentError LaminarSPS(1e-6; SmagorinskyConstant = -0.1)
    @test_throws ArgumentError LaminarSPS(1e-6; BlinConstant = -0.1)

    @test_throws MethodError SimulationConstants{Float64}(α = 0.02)
    @test_throws MethodError SimulationConstants{Float64}(ν₀ = 1e-6)

    T = Float64
    sc = SimulationConstants{T}(m₀ = 2)
    ker = SPHKernelInstance{2,T}(WendlandC2(); dx = sc.dx)
    particles = (Density = T[1000, 1200], Velocity = [SVector{2,T}(1, 2), SVector{2,T}(0, 0)])
    x = SVector{2,T}(0.5, 0)
    v = SVector{2,T}(1, 2)
    grad = SVector{2,T}(-3, 0)
    d² = sum(abs2, x)

    lam = Laminar(ν₀ = 0.3)
    force, reaction = compute_viscosity(lam, ker, sc, particles, x, v, grad, d², 1, 2)
    factor = (4 * sc.m₀ * lam.ν₀ * dot(x, grad)) /
             ((particles.Density[1] + particles.Density[2]) * (d² + ker.η²))
    @test force ≈ factor * v
    @test reaction == -force

    av1 = ArtificialViscosity(α = 0.02)
    av2 = ArtificialViscosity(α = 0.04)
    v_approach = SVector{2,T}(-1, 0)
    f1, r1 = compute_viscosity(av1, ker, sc, particles, x, v_approach, grad, d², 1, 2)
    f2, r2 = compute_viscosity(av2, ker, sc, particles, x, v_approach, grad, d², 1, 2)
    @test f2 ≈ 2 * f1
    @test r1 == -f1

    sps_lo = LaminarSPS(ν₀ = 0.1)
    sps_hi = LaminarSPS(ν₀ = 0.3)
    fs_lo, _ = compute_viscosity(sps_lo, ker, sc, particles, x, v, grad, d², 1, 2)
    fs_hi, _ = compute_viscosity(sps_hi, ker, sc, particles, x, v, grad, d², 1, 2)
    fl_lo, _ = compute_viscosity(Laminar(0.1), ker, sc, particles, x, v, grad, d², 1, 2)
    fl_hi, _ = compute_viscosity(Laminar(0.3), ker, sc, particles, x, v, grad, d², 1, 2)
    @test fs_hi - fs_lo ≈ fl_hi - fl_lo
end

@testset "time stepping" begin
    pos = [SVector{2,Float64}(0.0, 0.0), SVector{2,Float64}(1.0, 0.0)]
    vel = [SVector{2,Float64}(0.0, 0.0), SVector{2,Float64}(0.0, 0.0)]
    acc = [SVector{2,Float64}(0.0, 0.0), SVector{2,Float64}(0.0, -9.81)]
    sc = SimulationConstants{Float64}()
    ker = SPHKernelInstance{2, Float64}(WendlandC2(); dx=sc.dx)
    dt  = Δt(pos, vel, acc, sc, ker)
    @test dt > 0
    alloc = @allocated Δt(pos, vel, acc, sc, ker)
    @test alloc == 0
end

@testset "wall-wall continuity is excluded" begin
    T = Float64
    dx = 0.02
    constants = SimulationConstants{T}(; dx, c₀ = 20, g = 0)
    kernel = SPHKernelInstance{2, T}(WendlandC2(); dx)
    metadata = SimulationMetaData{2, T}(SimulationName = "wall-pairs", SaveLocation = ".")
    positions = [SVector{2, T}(0, 0), SVector{2, T}(dx, 0)]
    density = fill(constants.ρ₀, 2)
    pressure = zeros(T, 2)
    velocity = [SVector{2, T}(0, 0), SVector{2, T}(1, 0)]
    scratch = (
        dρdtIThreaded = [zeros(T, 2)],
        AccelerationThreaded = [zeros(SVector{2, T}, 2)],
    )

    # A fixed wall next to a sliding wall: their prescribed velocities differ,
    # but their positions do not change relative to one another.
    SPHExample.SPHCellList.ComputeInteractions!(
        ZeroGravityLinearDensityDiffusion(), ZeroViscosity(), kernel, metadata, constants,
        (; Density = density), scratch, positions, density, pressure, velocity, 1, 2, T[0, 0], 1,
    )
    @test all(iszero, only(scratch.dρdtIThreaded))

    # A wall-fluid pair still participates in continuity.
    fill!(only(scratch.dρdtIThreaded), 0)
    SPHExample.SPHCellList.ComputeInteractions!(
        ZeroGravityLinearDensityDiffusion(), ZeroViscosity(), kernel, metadata, constants,
        (; Density = density), scratch, positions, density, pressure, velocity, 1, 2, T[0, 1], 1,
    )
    @test any(!iszero, only(scratch.dρdtIThreaded))
end

@testset "prescribed wall velocity without translation" begin
    meta = SimulationMetaData{2,Float64}(SimulationName="motion", SaveLocation=".")
    positions = [SVector{2,Float64}(0.5, 1.0)]
    velocities = [SVector{2,Float64}(0.0, 0.0)]
    types = [Moving]
    groups = UInt[1]
    stationary = [MotionDetails{2,Float64}(
        Velocity=1.0, StartTime=0.0, Duration=1.0,
        Direction=SVector{2,Float64}(1.0, 0.0), MoveParticles=false,
    )]

    SPHExample.SPHCellList.ProgressMotion(positions, velocities, types, groups,
                                          0.01, stationary, meta)
    @test positions[1] == SVector{2,Float64}(0.5, 1.0)
    @test velocities[1] == SVector{2,Float64}(1.0, 0.0)

    translating = [MotionDetails{2,Float64}(
        Velocity=1.0, StartTime=0.0, Duration=1.0,
        Direction=SVector{2,Float64}(1.0, 0.0),
    )]
    SPHExample.SPHCellList.ProgressMotion(positions, velocities, types, groups,
                                          0.01, translating, meta)
    @test isapprox(positions[1][1], 0.51; atol=eps(Float64))
end

@testset "isolated particle" begin
    D = 2
    T = Float64
    sc = SimulationConstants{T}()
    ker = SPHKernelInstance{D,T}(WendlandC2(); dx=sc.dx)
    meta = SimulationMetaData{D,T}(SimulationName="iso", SaveLocation=".")

    pos = [SVector{D,T}(0, 0)]
    vel = [SVector{D,T}(0, 0)]
    acc = [SVector{D,T}(0, 0)]
    dens = [sc.ρ₀]
    press = [0.0]
    gf = [-1.0]
    limiter = [1.0]
    bound = UInt8[0]
    id = [1]
    typ = [Fluid]
    group = UInt[1]
    kernel_val = [0.0]
    kernel_grad = [SVector{D,T}(0, 0)]
    cell = [CartesianIndex(0, 0)]
    chunk = [0]
    gpoint = [SVector{D,T}(0, 0)]
    gnorm = [SVector{D,T}(0, 0)]

    particles = StructArray((
        Cells=cell, ChunkID=chunk, Kernel=kernel_val, KernelGradient=kernel_grad,
        Position=pos, Acceleration=acc, Velocity=vel, Density=dens, Pressure=press,
        GravityFactor=gf, MotionLimiter=limiter, BoundaryBool=bound, ID=id,
        Type=typ, GroupMarker=group, GhostPoints=gpoint, GhostNormals=gnorm,
    ))

    dρdtI, vel_n, pos_n, ρ_n, ∇C, ∇r =
        AllocateSupportDataStructures(particles.Position)

    for _ in 1:1000
        ResetArrays!(dρdtI, particles.Acceleration)
        dt = Δt(particles.Position, particles.Velocity, particles.Acceleration,
                 sc, ker)
        dt2 = dt / 2

        SPHExample.SPHCellList.HalfTimeStep(meta, sc, particles, pos_n, vel_n,
                                           ρ_n, dρdtI, dt2)
        LimitDensityAtBoundary!(ρ_n, sc.ρ₀, particles.MotionLimiter)
        Pressure!(press, ρ_n, sc)
        SPHExample.SPHCellList.FullTimeStep(meta, ker, sc, particles, ∇C, ∇r, dt)
        DensityEpsi!(dens, dρdtI, ρ_n, dt)
        LimitDensityAtBoundary!(dens, sc.ρ₀, particles.MotionLimiter)
        SPHExample.SPHCellList.UpdateMetaData!(meta, dt)

        @test isapprox(dens[1], sc.ρ₀; atol=1e-10)
        @test isapprox(press[1], 0; atol=1e-10)
    end

    @test particles.Position[1][1] == 0
    @test particles.Velocity[1][1] == 0
    @test particles.Velocity[1][2] < 0
end

@testset "TaylorComplexDensityDiffusion" begin
    T = Float64
    sc = SimulationConstants{T}(dx = 0.02, c₀ = 33.14)
    ker = SPHKernelInstance{2, T}(WendlandC2(); dx = sc.dx)
    particles = (Density = T[1002.0, 999.5],)
    x = SVector{2, T}(0.015, 0.02)
    d2 = sum(abs2, x)
    grad = ∇Wᵢⱼ(ker, sqrt(d2) * ker.h⁻¹, x)
    d_ref = compute_density_diffusion(ComplexDensityDiffusion(), ker, sc, particles, x, grad, d2, 1, 2, T[1, 1])
    d_tay = compute_density_diffusion(TaylorComplexDensityDiffusion(), ker, sc, particles, x, grad, d2, 1, 2, T[1, 1])
    @test isapprox(d_tay[1], d_ref[1]; rtol = 1e-8)
    @test d_tay[2] == -d_tay[1]
end

@testset "all exported symbols are defined" begin
    @test isempty([sym for sym in names(SPHExample) if !isdefined(SPHExample, sym)])
end