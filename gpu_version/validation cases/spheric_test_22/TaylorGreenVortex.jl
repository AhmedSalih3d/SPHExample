# 2D Taylor-Green vortex with I-SPH or SPHERIC Test 22 WCSPH (SPH_ISPH=false)
# (Antuono & Marrone, Studies in Applied Mathematics, 2024).
# Requires an NVIDIA GPU with CUDA.
#
# Run from the repository root with:
#     julia --project=gpu_version "gpu_version/validation cases/spheric_test_22/TaylorGreenVortex.jl"
using SPHExampleGPU

let
    SVector = SPHExampleGPU.SVector
    AutoOpenParaview = SPHExampleGPU.AutoOpenParaview
    h5open = SPHExampleGPU.ProduceHDFVTK.HDF5.h5open
    CSV = SPHExampleGPU.SimulationGeometry.CSV

    Dimensions = 2
    FloatType = Float32

    Re = 100.0                     # Reynolds number (e.g. 100.0, 1000.0, or Inf for inviscid)
    Ma = 0.1                       # Mach number U₀ / c₀ (ε = Ma²)
    N = 100                        # Particles per side on [0, 1]² (dx = 1 / N)
    duration = 1.5                 # Physical simulation time [s] (t* = t U₀ / L)
    use_isph = parse(Bool, get(ENV, "SPH_ISPH", "true"))
    weakly_compressible_ic = !use_isph
    stepping = use_isph ? ISPHTimeStepping(pressure_gradient = :difference) : RK4TimeStepping()
    lattice_jitter = 0.25          # Initial deterministic perturbation before isotropic packing relaxation
    relax_iterations = 15          # Colagrossi et al. (2012) periodic packing passes (breaks Cartesian lock-in with near-zero initial ∇C)
    open_paraview = get(ENV, "TGV_OPEN_PARAVIEW", "true") == "true" # Open animated vortex + analytical KE & center-pressure charts in ParaView
    open_live_viewer = get(ENV, "SPH_LIVE_VIEWER", "false") == "true"

    L = 1.0
    U0 = 1.0
    ρ0 = 1000.0
    c0 = U0 / Ma
    ε = Ma^2
    ν = isfinite(Re) ? U0 * L / Re : 0.0
    dx = L / N
    p_bg = 0.0 # Zero background pressure; TIC + ConsistentShifting (Sun et al. 2019 δ⁺-SPH) handles negative vortex cores cleanly

    # SPHERIC Test 22 weakly-compressible analytical solution on D = [0, 1]².
    function tg_state(x, y, t)
        F = isfinite(Re) ? exp(-8 * π^2 * (ν / (U0 * L)) * (U0 * t / L)) : 1.0
        s2x, c2x = sin(2π * x), cos(2π * x)
        s2y, c2y = sin(2π * y), cos(2π * y)
        s4x, c4x = sin(4π * x), cos(4π * x)
        s4y, c4y = sin(4π * y), cos(4π * y)
        c8x, c8y = cos(8π * x), cos(8π * y)

        u0 = F * s2x * c2y
        v0 = -F * c2x * s2y
        p0 = 0.25 * F^2 * (c4x + c4y)

        ν_nd = isfinite(Re) ? 1.0 / Re : 0.0
        u1 = ν_nd * π * F^2 * s4x - (F^3 / 16.0) * s2x * c2y * (c4x - 5.0 * c4y + 5.0)
        v1 = ν_nd * π * F^2 * s4y + (F^3 / 16.0) * c2x * s2y * (-5.0 * c4x + c4y + 5.0)
        p1 = (F^4 / 64.0) * (-5.0 * c4x - 5.0 * c4y + c8x + c8y + 12.0 * c4x * c4y - c8x * c4y - c4x * c8y)

        if weakly_compressible_ic
            u = U0 * (u0 + ε * u1)
            v = U0 * (v0 + ε * v1)
            p = ρ0 * U0^2 * (p0 + ε * p1)
        else
            u = U0 * u0
            v = U0 * v0
            p = ρ0 * U0^2 * p0
        end
        return SVector(u, v), p
    end

    SimConstants = SimulationConstants{FloatType}(Dimensions;
        dx = dx,
        ρ₀ = ρ0,
        g = 0.0,
        c₀ = c0,
        δᵩ = 0.1,
        CFL = 0.2,
        BackgroundPressure = p_bg,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(2.0 * sqrt(2.0) * dx),
    )

    # Packed, isotropic particle distribution on the bi-periodic torus [0, L)²:
    # start from a deterministically jittered lattice and run lightweight O(N)
    # kernel-gradient relaxation (Colagrossi et al. 2012) so Cartesian stagnation-line
    # rows are broken while initial ∑ Vⱼ ∇Wᵢⱼ ≈ 0 (preventing t = 0⁺ acoustic shocks).
    @inline function jitter_unit(i::Int, j::Int, salt::UInt64)
        z = hash((UInt64(i), UInt64(j), salt))
        return 2.0 * (Float64(z & 0x001f_ffff_ffff_ffff) / Float64(0x0020_0000_0000_0000)) - 1.0
    end
    function relax_periodic_particles!(pts::Vector{SVector{2, Float64}}, L::Float64, dx::Float64, h::Float64, iters::Int)
        iters <= 0 && return pts
        n = length(pts)
        H = 2.0 * h
        H2 = H * H
        inv_h = 1.0 / h
        inv_h2 = inv_h * inv_h
        half_L = 0.5 * L
        αD = 7.0 / (4.0 * π * h * h)
        q_dx = dx * inv_h
        t_dx = 1.0 - 0.5 * q_dx
        inv_W_dx = inv(αD * (t_dx * t_dx * t_dx * t_dx) * (1.0 + 2.0 * q_dx))
        vol = dx * dx
        step_coeff = -0.25 * h * h
        max_disp = 0.2 * dx
        nc = max(3, floor(Int, L / H))
        cs = L / nc
        inv_cs = 1.0 / cs
        head = Vector{Int}(undef, nc * nc)
        next = Vector{Int}(undef, n)
        disps = Vector{SVector{2, Float64}}(undef, n)
        @inbounds for _ in 1:iters
            fill!(head, 0)
            for i in 1:n
                cx = clamp(floor(Int, pts[i][1] * inv_cs), 0, nc - 1)
                cy = clamp(floor(Int, pts[i][2] * inv_cs), 0, nc - 1)
                c = cy * nc + cx + 1
                next[i] = head[c]
                head[c] = i
            end
            for i in 1:n
                xi = pts[i][1]
                yi = pts[i][2]
                cx = clamp(floor(Int, xi * inv_cs), 0, nc - 1)
                cy = clamp(floor(Int, yi * inv_cs), 0, nc - 1)
                gx = 0.0
                gy = 0.0
                for dy_c in -1:1
                    ny = cy + dy_c
                    ny = ny < 0 ? ny + nc : (ny >= nc ? ny - nc : ny)
                    row_off = ny * nc + 1
                    for dx_c in -1:1
                        nx = cx + dx_c
                        nx = nx < 0 ? nx + nc : (nx >= nc ? nx - nc : nx)
                        j = head[row_off + nx]
                        while j != 0
                            if j != i
                                rx = xi - pts[j][1]
                                ry = yi - pts[j][2]
                                rx = rx > half_L ? rx - L : (rx < -half_L ? rx + L : rx)
                                ry = ry > half_L ? ry - L : (ry < -half_L ? ry + L : ry)
                                r2 = rx * rx + ry * ry
                                if r2 < H2 && r2 > 0.0
                                    r = sqrt(r2)
                                    q = r * inv_h
                                    t = 1.0 - 0.5 * q
                                    t2 = t * t
                                    w = αD * (t2 * t2) * (1.0 + 2.0 * q)
                                    wr = w * inv_W_dx
                                    wr2 = wr * wr
                                    w_rep = 1.0 + 0.2 * (wr2 * wr2)
                                    rf = (-5.0 * αD * inv_h2) * (t2 * t) * vol * w_rep
                                    gx += rf * rx
                                    gy += rf * ry
                                end
                            end
                            j = next[j]
                        end
                    end
                end
                ux = step_coeff * gx
                uy = step_coeff * gy
                u2 = ux * ux + uy * uy
                if u2 > max_disp * max_disp
                    sc = max_disp / sqrt(u2)
                    ux *= sc
                    uy *= sc
                end
                disps[i] = SVector(ux, uy)
            end
            for i in 1:n
                nx = pts[i][1] + disps[i][1]
                ny = pts[i][2] + disps[i][2]
                nx = nx >= L ? nx - L : (nx < 0.0 ? nx + L : nx)
                ny = ny >= L ? ny - L : (ny < 0.0 ? ny + L : ny)
                pts[i] = SVector(nx, ny)
            end
        end
        return pts
    end

    positions = SVector{2, Float64}[]
    for j in 0:N-1, i in 0:N-1
        jx = lattice_jitter > 0.0 ? lattice_jitter * dx * jitter_unit(i, j, 0x1a2b3c4d5e6f7081) : 0.0
        jy = lattice_jitter > 0.0 ? lattice_jitter * dx * jitter_unit(i, j, 0x9182736455463728) : 0.0
        push!(positions, SVector(mod((i + 0.5) * dx + jx, L), mod((j + 0.5) * dx + jy, L)))
    end
    relax_periodic_particles!(positions, L, dx, Float64(SimKernel.h), relax_iterations)

    velocities = SVector{2, FloatType}[]
    densities = FloatType[]
    for pos in positions
        vel, p_init = tg_state(pos[1] / L, pos[2] / L, 0.0)
        # Only WCSPH encodes pressure through the inverse Tait EOS.
        rho_init = use_isph ? ρ0 : ρ0 * (1.0 + 7.0 * p_init / (ρ0 * c0^2))^(1.0 / 7.0)
        push!(velocities, SVector{2, FloatType}(vel[1], vel[2]))
        push!(densities, FloatType(rho_init))
    end

    fluid_particles = particle_struct_array(positions, SimConstants.ρ₀;
        Velocity = velocities,
        Density = densities,
    )
    Water = SPHGeometry{Dimensions, FloatType}(Particles = fluid_particles, GroupMarker = 1, Type = Fluid)
    SimulationGeometry = [Water]

    re_tag = isfinite(Re) ? "Re$(round(Int, Re))" : "inviscid"
    ic_tag = weakly_compressible_ic ? "WC" : "incomp"
    run_tag = use_isph ? "$(re_tag)_N$(N)_ISPH" : "$(re_tag)_Ma$(Ma)_N$(N)_$(ic_tag)"
    title = use_isph ? "Taylor-Green I-SPH ($(re_tag), N=$(N))" : "SPHERIC Test 22 ($(re_tag), Ma=$(Ma), N=$(N), $(ic_tag) IC)"
    # I-SPH applies its own shift after projection.
    ShiftingMode = use_isph ? NoShifting : typeof(ConsistentShifting(0.5; strength = 8.0, repulsion = 0.2, free_surface = false))
    SimMetaData = SimulationMetaData{
        Dimensions,
        FloatType,
        ShiftingMode,
        NoKernelOutput,
        NoMDBC,
        StoreLog,
    }(
        SimulationName = "TaylorGreenVortex",
        SaveLocation = joinpath(@__DIR__, "runs", run_tag),
        TimeSteppingMode = stepping,
        GPUPreloadInteractionTypes = false,
        SimulationTime = duration,
        OutputTimes = 0.005,
        OutputVariables = ["Velocity", "Pressure", "Density"],
        Periodicity = PeriodicBox{Dimensions}((0.0, 0.0), (L, L)),
        GPUDoublePosition = true,
        GPUTensileInstabilityControl = !use_isph,
        ExportSingleVTKHDF = true,
        VisualizeInParaview = false,
        OpenLogFile = true,
    )

    SimViscosity = isfinite(Re) ? Laminar(ν₀ = ν) : ZeroViscosity()
    SimDensityDiffusion = use_isph ? ZeroDensityDiffusion() : AntuonoDensityDiffusion()
    SimMeasurements = MeasurementConfig(
        pressure_probes = [MeasurementProbe("center", (0.5 * L, 0.5 * L))],
    )

    mkpath(SimMetaData.SaveLocation)
    CleanUpSimulationFolder(SimMetaData.SaveLocation)

    SimLogger = SimulationLogger(SimMetaData.SaveLocation)
    SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)
    if use_isph
        for (i, pos) in enumerate(positions)
            SimParticles.Pressure[i] = last(tg_state(pos[1] / L, pos[2] / L, 0.0))
        end
    end
    SimLiveViewer = open_live_viewer ? LiveViewer(; title = SimMetaData.SimulationName) : nothing

    try
        RunSimulation(
            SimGeometry = SimulationGeometry,
            SimMetaData = SimMetaData,
            SimConstants = SimConstants,
            SimLogger = SimLogger,
            SimParticles = SimParticles,
            SimKernel = SimKernel,
            SimViscosity = SimViscosity,
            SimDensityDiffusion = SimDensityDiffusion,
            SimTimeStepping = stepping,
            SimMeasurements = SimMeasurements,
            SimLiveViewer = SimLiveViewer,
        )
    finally
        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)
        if SimLiveViewer !== nothing && !isinteractive() && !(stdin isa Base.TTY)
            close(SimLiveViewer)
        end
    end

    # Compare mean kinetic energy and domain-center pressure against SPHERIC Test 22 analytical curves.
    AutoOpenParaview(SimMetaData, SimConstants, SimMetaData.OutputVariables;
        color_variable = "Velocity", velocity_range = (0.0, U0),
        run_annotation = title)

    times, ke_sim, p_center_sim = h5open(joinpath(SimMetaData.SaveLocation, "TaylorGreenVortex.vtkhdf"), "r") do file
        pgrp = file["VTKHDF/Particles"]
        ts = Float64.(read(pgrp["Steps/Values"]))
        offs = read(pgrp["Steps/PointOffsets"])
        cnts = read(pgrp["NumberOfPoints"])
        kes = Float64[]
        offsets = zeros(length(ts))
        for f in eachindex(ts)
            cols = offs[f] + 1 : offs[f] + cnts[f]
            vel = pgrp["PointData/Velocity"][:, cols]
            ek = 0.5 * sum(abs2, vel) / cnts[f]
            push!(kes, ek)
            # Periodic PPE pressure is defined up to a constant. Match the zero-mean reference.
            if use_isph
                offsets[f] = sum(Float64, pgrp["PointData/Pressure"][cols]) / cnts[f]
            end
        end
        mgrp = file["VTKHDF/PressureProbes"]
        p_probe = vec(Float64.(read(mgrp["PointData/Pressure"])))
        ts, kes, p_probe .- offsets
    end

    ke_exact = Float64[]
    p_center_exact = Float64[]
    p_rel_err = Float64[]
    for (f, t) in enumerate(times)
        F = isfinite(Re) ? exp(-8 * π^2 * (ν / (U0 * L)) * (U0 * t / L)) : 1.0
        push!(ke_exact, 0.25 * U0^2 * F^2 * (1.0 - (weakly_compressible_ic ? ε * F^2 / 4.0 : 0.0)))
        _, p_ex = tg_state(0.5, 0.5, t)
        p_nd_ex = p_ex / (ρ0 * U0^2)
        p_nd_sim = p_center_sim[f] / (ρ0 * U0^2)
        push!(p_center_exact, p_nd_ex)
        push!(p_rel_err, p_nd_sim - p_nd_ex)
    end

    CSV.write(joinpath(SimMetaData.SaveLocation, "taylor_green_comparison.csv"), (;
        time = times,
        (use_isph ? (;) : (; acoustic_time = times .* (c0 / L)))...,
        ke_sim = ke_sim,
        ke_exact = ke_exact,
        p_center_sim = p_center_sim ./ (ρ0 * U0^2),
        p_center_exact = p_center_exact,
        p_error = p_rel_err,
    ))
    CSV.write(joinpath(SimMetaData.SaveLocation, "ke_sim.csv"), (; time_s = times, ke_sim = ke_sim))
    CSV.write(joinpath(SimMetaData.SaveLocation, "ke_exact.csv"), (; time_s = times, ke_exact = ke_exact))
    pressure_time = use_isph ? (; time_s = times) : (; acoustic_time = times .* (c0 / L))
    CSV.write(joinpath(SimMetaData.SaveLocation, "p_center_sim.csv"), (; pressure_time..., p_center_sim = p_center_sim ./ (ρ0 * U0^2)))
    CSV.write(joinpath(SimMetaData.SaveLocation, "p_center_exact.csv"), (; pressure_time..., p_center_exact))

    ke_rmse = sqrt(sum(abs2, ke_sim .- ke_exact) / length(times))
    p_rmse = sqrt(sum(abs2, p_rel_err) / length(times))
    println("\n=== $title ===")
    println("  KE(0) = $(round(ke_sim[1]; digits=5)) (exact $(round(ke_exact[1]; digits=5))), KE(end) = $(round(ke_sim[end]; digits=5)) (exact $(round(ke_exact[end]; digits=5)))")
    println("  KE RMSE = $(round(ke_rmse; digits=6)) m²/s², Center pressure RMSE = $(round(p_rmse; digits=5)) (max |ε_p| = $(round(maximum(abs, p_rel_err); digits=5)))")

    py_path(p) = repr(replace(abspath(p), '\\' => '/'))
    state_file = joinpath(SimMetaData.SaveLocation, "TaylorGreenComparison.py")
    write(state_file, """
from pathlib import Path
from types import SimpleNamespace
import runpy

args = SimpleNamespace(
    results=Path($(py_path(SimMetaData.SaveLocation))),
    output=Path($(py_path(SimMetaData.SaveLocation))),
    simulation_state=Path($(py_path(joinpath(SimMetaData.SaveLocation, "TaylorGreenVortex_SingleVTKHDFStateFile.py")))),
    title=$(repr(title)),
    isph=$(use_isph ? "True" : "False"),
    dx=$dx,
)
runpy.run_path($(py_path(joinpath(@__DIR__, "paraview_taylor_green.py"))))["make_tg_plot"](args)
""")

    pvpython = Sys.which("pvpython")
    if pvpython !== nothing
        run(`$pvpython --force-offscreen-rendering $state_file`)
        pvsm_file = joinpath(SimMetaData.SaveLocation, "TaylorGreenComparison.pvsm")
        isfile(pvsm_file) && (state_file = pvsm_file)
    end

    if open_paraview
        paraview = Sys.which("paraview")
        if paraview === nothing
            @warn "paraview not found on PATH; load $state_file in ParaView."
        else
            run(`$paraview --state=$state_file`; wait = false)
        end
    end

    return SimParticles
end
