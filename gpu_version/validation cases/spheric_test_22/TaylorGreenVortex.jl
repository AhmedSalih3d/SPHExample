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

    Re = parse(Float64, get(ENV, "SPH_RE", "1000.0")) # Reynolds number (e.g. 100.0, 1000.0, or Inf for inviscid)
    Ma = parse(Float64, get(ENV, "SPH_MA", "0.1"))   # Mach number U₀ / c₀ (ε = Ma²)
    N = 100                        # Particles per side on [0, 1]² (dx = 1 / N)
    N = parse(Int, get(ENV, "SPH_N", string(N)))
    duration = 1.5                 # Physical simulation time [s] (t* = t U₀ / L)
    duration = parse(Float64, get(ENV, "SPH_DURATION", string(duration)))
    use_isph = parse(Bool, get(ENV, "SPH_ISPH", "true"))
    use_cp = !use_isph && lowercase(strip(get(ENV, "SPH_CONSERVATIVE_PRESSURE", "0"))) in ("1", "true")
    no_shifting = !use_isph && let raw = lowercase(strip(get(ENV, "SPH_NO_SHIFTING", "")))
        isempty(raw) ? use_cp : (raw in ("1", "true"))
    end
    dd_name = let raw = lowercase(strip(get(ENV, "SPH_DENSITY_DIFFUSION", "")))
        isempty(raw) ? (use_isph ? "zero" : "antuono") : raw
    end
    SimDensityDiffusion = if dd_name in ("zero", "none", "off", "0")
        ZeroDensityDiffusion()
    elseif dd_name == "antuono"
        AntuonoDensityDiffusion(; frozen = use_cp)
    elseif dd_name in ("linear", "zero_gravity_linear")
        ZeroGravityLinearDensityDiffusion()
    elseif dd_name == "fourtakas"
        FourtakasDensityDiffusion()
    elseif dd_name == "complex"
        ComplexDensityDiffusion()
    else
        throw(ArgumentError("Unsupported SPH_DENSITY_DIFFUSION=$(dd_name); use zero, antuono, linear, fourtakas, or complex"))
    end
    weakly_compressible_ic = !use_isph
    stepping = if use_isph
        # "balanced" keeps half of pⁿ in the predictor, cancelling the U² Δt / 8 numerical
        # viscosity of the plain Chorin projection ("chorin").
        projection = lowercase(strip(get(ENV, "SPH_ISPH_PROJECTION", "balanced")))
        if projection == "balanced"
            ISPHTimeStepping(pressure_gradient = :difference, pressure_incremental = true,
                incremental_pressure_weight = 0.5, trapezoidal_predictor = true, pressure_warm_start = :extrapolate)
        elseif projection == "chorin"
            ISPHTimeStepping(pressure_gradient = :difference)
        else
            throw(ArgumentError("Unsupported SPH_ISPH_PROJECTION=$(projection); use balanced or chorin"))
        end
    else
        step_raw = lowercase(strip(get(ENV, "SPH_STEPPING", "")))
        if isempty(step_raw)
            use_cp ? SymplecticTimeStepping() : RK4TimeStepping()
        elseif step_raw == "symplectic"
            SymplecticTimeStepping()
        elseif step_raw == "rk4"
            RK4TimeStepping()
        else
            throw(ArgumentError("Unsupported SPH_STEPPING=$(step_raw); use symplectic or rk4"))
        end
    end
    use_tic = let raw = lowercase(strip(get(ENV, "SPH_TIC", "")))
        isempty(raw) ? (!use_isph && !(use_cp && no_shifting)) : (raw in ("1", "true"))
    end
    cp_iters = parse(Int, get(ENV, "SPH_CP_ITERS", "2"))
    cp_solve_every = parse(Int, get(ENV, "SPH_CP_SOLVE_EVERY", "1"))
    cp_density = lowercase(strip(get(ENV, "SPH_CP_DENSITY", "0"))) in ("1", "true")
    cp_bulk = parse(Float64, get(ENV, "SPH_CP_BULK", "0.5"))
    cp_shift_mode = Symbol(strip(get(ENV, "SPH_CP_SHIFT_MODE", "conservative_ale")))
    cp_advect = cp_shift_mode in (:conservative_ale, :transport_velocity)
    cp_shift_coeff = parse(Float64, get(ENV, "SPH_CP_SHIFT_COEFF", no_shifting ? (cp_advect ? "0.001" : "0.001875") : "0.0"))
    cp_flow_coeff = parse(Float64, get(ENV, "SPH_CP_FLOW_COEFF", (no_shifting && cp_advect) ? "16.0" : "0.0"))
    cp_shift_damping = parse(Float64, get(ENV, "SPH_CP_SHIFT_DAMPING", "0.0"))
    cp_reg = parse(Float64, get(ENV, "SPH_CP_REG", (no_shifting && !cp_advect) ? "0.005" : "0.0"))
    cp_reg_radius = parse(Float64, get(ENV, "SPH_CP_REG_RADIUS", "0.85"))
    cp_reg_damping = parse(Float64, get(ENV, "SPH_CP_REG_DAMP", (no_shifting && !cp_advect) ? "0.25" : "0.0"))
    cp_ppe = parse(Float64, get(ENV, "SPH_CP_PPE", "0.0"))
    cp_ppe_every = parse(Int, get(ENV, "SPH_CP_PPE_EVERY", "4"))
    cp_ppe_iters = parse(Int, get(ENV, "SPH_CP_PPE_ITERS", "4"))
    cp_visc = parse(Float64, get(ENV, "SPH_CP_VISC", "0.0"))
    cp_vel_filter = parse(Float64, get(ENV, "SPH_CP_VEL_FILTER", "0.10"))
    cp_volume = parse(Float64, get(ENV, "SPH_CP_VOLUME", "1.0")) # Closed-domain volume constraint gain (0 disables)
    cp_equal_volumes = cp_shift_mode === :conservative_ale && lowercase(strip(get(ENV, "SPH_CP_EQUAL_VOLUMES", "1"))) in ("1", "true")
    # Search the periodic box directly in fused Float32 passes instead of building image particles.
    use_torus = use_cp && no_shifting && stepping isa SymplecticTimeStepping &&
        lowercase(strip(get(ENV, "SPH_TORUS_SEARCH", "1"))) in ("1", "true")
    # Particle packing (Colagrossi et al. 2012) from a perturbed lattice (`lattice_jitter` in dx).
    # WCSPH needs a disordered packing: a nearly Cartesian one collapses everywhere at once near
    # t U₀/L = 0.15 and the pressure pulse rings through the box.
    lattice_jitter = parse(Float64, get(ENV, "SPH_LATTICE_JITTER", use_isph ? "0.25" : "1.0"))
    relax_iterations = parse(Int, get(ENV, "SPH_RELAX_ITERATIONS", use_isph ? "15" : "150"))
    open_paraview = lowercase(strip(get(ENV, "TGV_OPEN_PARAVIEW", get(ENV, "SPH_OPEN_PARAVIEW", "true")))) in ("1", "true", "yes") # Open animated vortex + analytical KE & center-pressure charts in ParaView
    open_log_file = lowercase(strip(get(ENV, "SPH_OPEN_LOG", string(open_paraview)))) in ("1", "true", "yes")
    open_live_viewer = get(ENV, "SPH_LIVE_VIEWER", "false") == "true"

    L = 1.0
    U0 = 1.0
    ρ0 = 1000.0
    c0 = U0 / Ma
    ε = Ma^2
    ν = isfinite(Re) ? U0 * L / Re : 0.0
    dx = L / N
    p_bg = 0.0 # Zero background pressure; TIC + ConsistentShifting (Sun et al. 2019 δ⁺-SPH) handles negative vortex cores cleanly

    # SPHERIC Test 22 weakly-compressible analytical solution on D = [0, 1]². It assumes the
    # linear equation of state p = c₀²(ρ - ρ₀). The solver's Tait equation (γ = 7) is stiffer in
    # compression, so conserving mass lowers the mean pressure by (γ - 1)/2 ε (⟨p₀²⟩(0) - ⟨p₀²⟩(t)).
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
            p = ρ0 * U0^2 * (p0 + ε * (p1 - 3.0 / 16.0 * (1.0 - F^4)))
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
        CFL = parse(Float64, get(ENV, "SPH_CFL", use_cp ? "0.4" : "0.2")),
        BackgroundPressure = p_bg,
    )

    SimKernel = SPHKernelInstance{Dimensions, FloatType}(
        WendlandC2();
        h = FloatType(2.0 * sqrt(2.0) * dx),
    )

    # Packed, isotropic particle distribution on the bi-periodic torus [0, L)²:
    # start from a deterministically jittered lattice and run O(N) kernel-gradient
    # relaxation (Colagrossi et al. 2012) until ∑ Vⱼ ∇Wᵢⱼ ≈ 0 (no t = 0⁺ acoustic shock).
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
            Threads.@threads for i in 1:n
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
    dd_tag = (use_isph || dd_name == "antuono") ? "" : "_dd_$(dd_name)"
    cp_tag = use_cp ? "_CP_$(cp_shift_mode)" : ""
    run_tag = use_isph ? "$(re_tag)_N$(N)_ISPH" : "$(re_tag)_Ma$(Ma)_N$(N)_$(ic_tag)$(cp_tag)$(dd_tag)"
    title = use_isph ? "Taylor-Green I-SPH ($(re_tag), N=$(N))" :
        "SPHERIC Test 22 ($(re_tag), Ma=$(Ma), N=$(N), $(use_cp ? "CP:$(cp_shift_mode)" : "WCSPH"), dd=$(dd_name))"
    # I-SPH applies its own shift after projection; CP optionally replaces ConsistentShifting with momentum/ALE shifting.
    ShiftingMode = (use_isph || no_shifting) ? NoShifting : typeof(ConsistentShifting(0.5; strength = 8.0, repulsion = 0.2, free_surface = false))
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
        OutputTimes = min(0.005, duration),
        OutputVariables = ["Velocity", "Pressure", "Density"],
        Periodicity = PeriodicBox{Dimensions}((0.0, 0.0), (L, L)),
        GPUPeriodicImages = !use_torus,
        GPUDoublePosition = !use_torus,
        GPUTensileInstabilityControl = use_tic,
        GPUCacheInteractionFields = use_cp,
        GPUBoundaryForces = false,
        GPUFuseCorrector = use_cp,
        ExportSingleVTKHDF = true,
        VisualizeInParaview = open_paraview,
        OpenLogFile = open_log_file,
    )
    custom_out_dir = strip(get(ENV, "SPH_OUTPUT_DIR", ""))
    isempty(custom_out_dir) || (SimMetaData.SaveLocation = abspath(custom_out_dir))

    SimViscosity = isfinite(Re) ? Laminar(ν₀ = ν) : ZeroViscosity()
    default_ppe_screen = round((L / π) / Float64(SimKernel.h); digits = 2)
    cp_ppe_screen = parse(Float64, get(ENV, "SPH_CP_PPE_SCREEN", string(default_ppe_screen)))
    SimConservativePressure = use_cp ? ConservativePressure(;
        iterations = cp_iters,
        solve_every = cp_solve_every,
        free_surface_threshold = 0.0,
        max_correction_ratio = 0.5,
        apply_to_density = cp_density,
        bulk_viscosity = cp_bulk,
        shifting_pressure_coeff = cp_shift_coeff,
        shifting_flow_coeff = cp_flow_coeff,
        shifting_mode = cp_shift_mode,
        shifting_damping = cp_shift_damping,
        regularization = cp_reg,
        regularization_radius = cp_reg_radius,
        regularization_damping = cp_reg_damping,
        pressure_projection = cp_ppe,
        pressure_projection_every = cp_ppe_every,
        pressure_projection_iterations = cp_ppe_iters,
        pressure_projection_coarse = false,
        pressure_projection_screen = cp_ppe_screen,
        conservative_viscosity = cp_visc,
        velocity_filter = cp_vel_filter,
        volume_conservation = cp_volume,
        uniform_initial_volume = cp_equal_volumes,
    ) : nothing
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
            SimConservativePressure = SimConservativePressure,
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

    times, ke_sim, p_center_sim, u_field_rmse_end, p_field_rmse_end, rho_min_end, rho_max_end, rho_mean_end =
        h5open(joinpath(SimMetaData.SaveLocation, "TaylorGreenVortex.vtkhdf"), "r") do file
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

        # Final-frame particle-wise L2 errors vs analytical solution (exposes checkerboard pressure/density noise).
        f_end = length(ts)
        t_end = ts[f_end]
        cols_end = offs[f_end] + 1 : offs[f_end] + cnts[f_end]
        pts_end = pgrp["Points"][:, cols_end]
        vel_end = pgrp["PointData/Velocity"][:, cols_end]
        p_end = Float64.(pgrp["PointData/Pressure"][cols_end]) .- offsets[f_end]
        rho_end = Float64.(pgrp["PointData/Density"][cols_end])
        u_err2 = 0.0
        p_err2 = 0.0
        n_end = cnts[f_end]
        for k in 1:n_end
            v_ex, p_ex = tg_state(pts_end[1, k] / L, pts_end[2, k] / L, t_end)
            du = Float64(vel_end[1, k]) - v_ex[1]
            dv = Float64(vel_end[2, k]) - v_ex[2]
            u_err2 += du * du + dv * dv
            dp_nd = (p_end[k] - p_ex) / (ρ0 * U0^2)
            p_err2 += dp_nd * dp_nd
        end
        u_rmse = sqrt(u_err2 / (2 * n_end))
        p_f_rmse = sqrt(p_err2 / n_end)
        ts, kes, p_probe .- offsets, u_rmse, p_f_rmse, minimum(rho_end), maximum(rho_end), sum(rho_end) / n_end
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
    println("  Final field RMSE: u = $(round(u_field_rmse_end; digits=6)) m/s, p/(ρ₀U₀²) = $(round(p_field_rmse_end; digits=5)), ρ ∈ [$(round(rho_min_end; digits=3)), $(round(rho_max_end; digits=3))] (mean $(round(rho_mean_end; digits=3)))")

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
