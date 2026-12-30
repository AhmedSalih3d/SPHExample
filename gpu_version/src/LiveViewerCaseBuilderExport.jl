# Included in LiveViewerCaseBuilder.jl

# ------------------------------------------------------------------------------
# 4. Validation-Case Script Generator
# ------------------------------------------------------------------------------
function _fmt_num(x::Real)::String
    f = Float64(x)
    if isinteger(f) && abs(f) < 1e9
        return @sprintf("%.1f", f)
    end
    return repr(round(f; sigdigits = 10))
end

function _fmt_pt2(p)::String
    return "($(_fmt_num(p[1])), $(_fmt_num(p[2])))"
end

function _sanitize_ident(s::AbstractString, fallback::String)::String
    cleaned = replace(strip(s), r"[^A-Za-z0-9_]" => "_")
    isempty(cleaned) && return fallback
    isdigit(first(cleaned)) && (cleaned = "_" * cleaned)
    return cleaned
end

function _shape_expr_julia(sd::AbstractDict, dims::Int)::String
    kind = lowercase(_get_str(sd, "kind", ""))
    if kind == "stl"
        path = strip(_get_str(sd, "path", ""))
        scale_val = _get_f64(sd, "scale", 1.0)
        tx = _get_f64(sd, "tx", 0.0)
        ty = _get_f64(sd, "ty", 0.0)
        tz = _get_f64(sd, "tz", 0.0)
        rx = _get_f64(sd, "rx", 0.0)
        ry = _get_f64(sd, "ry", 0.0)
        rz = _get_f64(sd, "rz", 0.0)
        check_closed = _get_bool(sd, "checkClosed", true)
        has_rot = abs(rx) > 1e-12 || abs(ry) > 1e-12 || abs(rz) > 1e-12
        kw = String[]
        abs(scale_val - 1.0) > 1e-12 && push!(kw, "scale = $(_fmt_num(scale_val))")
        if !has_rot && (abs(tx) > 1e-12 || abs(ty) > 1e-12 || abs(tz) > 1e-12)
            push!(kw, "translation = ($(_fmt_num(tx)), $(_fmt_num(ty)), $(_fmt_num(tz)))")
        end
        !check_closed && push!(kw, "check_closed = false")
        kw_str = isempty(kw) ? "" : "; " * join(kw, ", ")
        expr = "load_stl($(repr(path))$kw_str)"
        if has_rot
            abs(rx) > 1e-12 && (expr = "rotate($expr, deg2rad($(_fmt_num(rx))); axis = (1.0, 0.0, 0.0))")
            abs(ry) > 1e-12 && (expr = "rotate($expr, deg2rad($(_fmt_num(ry))); axis = (0.0, 1.0, 0.0))")
            abs(rz) > 1e-12 && (expr = "rotate($expr, deg2rad($(_fmt_num(rz))); axis = (0.0, 0.0, 1.0))")
            if abs(tx) > 1e-12 || abs(ty) > 1e-12 || abs(tz) > 1e-12
                expr = "translate($expr, ($(_fmt_num(tx)), $(_fmt_num(ty)), $(_fmt_num(tz))))"
            end
        end
        return expr
    end
    expr2d = if kind == "rectangle"
        x = _get_f64(sd, "x", 0.0)
        y = _get_f64(sd, "y", 0.0)
        w = _get_f64(sd, "width", 1.0)
        h = _get_f64(sd, "height", 1.0)
        angle = _get_f64(sd, "angle", 0.0)
        centered = _get_bool(sd, "centered", false)
        kw = String[]
        abs(angle) > 1e-12 && push!(kw, "angle = $(_fmt_num(angle))")
        centered && push!(kw, "centered = true")
        kw_str = isempty(kw) ? "" : "; " * join(kw, ", ")
        "rectangle(($(_fmt_num(x)), $(_fmt_num(y))), $(_fmt_num(w)), $(_fmt_num(h))$kw_str)"
    elseif kind == "circle"
        cx = _get_f64(sd, "cx", 0.0)
        cy = _get_f64(sd, "cy", 0.0)
        r  = _get_f64(sd, "radius", 0.2)
        segs = haskey(sd, "segments") && sd["segments"] !== nothing ?
               _get_int(sd, "segments", 64) : _get_int(sd, "n", 64)
        "circle(($(_fmt_num(cx)), $(_fmt_num(cy))), $(_fmt_num(r)); segments = $segs)"
    elseif kind == "regular_polygon"
        cx = _get_f64(sd, "cx", 0.0)
        cy = _get_f64(sd, "cy", 0.0)
        r  = _get_f64(sd, "radius", 0.2)
        sides = _get_int(sd, "sides", 6)
        angle = _get_f64(sd, "angle", 0.0)
        kw_str = abs(angle) > 1e-12 ? "; angle = $(_fmt_num(angle))" : ""
        "regular_polygon(($(_fmt_num(cx)), $(_fmt_num(cy))), $(_fmt_num(r)), $sides$kw_str)"
    elseif kind == "polygon"
        pts = get(sd, "vertices", Any[])
        pts_str = join([_fmt_pt2(p) for p in pts], ", ")
        raw_holes = get(sd, "holes", nothing)
        if raw_holes isa AbstractVector && !isempty(raw_holes)
            valid_holes = [h for h in raw_holes if h isa AbstractVector && length(h) >= 3]
            if !isempty(valid_holes)
                holes_str = join(["[" * join([_fmt_pt2(p) for p in h], ", ") * "]" for h in valid_holes], ", ")
                "polygon([$pts_str]; holes = [$holes_str])"
            else
                "polygon([$pts_str])"
            end
        else
            "polygon([$pts_str])"
        end
    elseif kind == "polyline"
        pts = get(sd, "points", Any[])
        pts_str = join([_fmt_pt2(p) for p in pts], ", ")
        thick = _get_f64(sd, "thickness", 0.04)
        closed = _get_bool(sd, "closed", false)
        side_str = _get_str(sd, "side", closed ? "outward" : "right")
        mode, side_sym = _normalize_polyline_side(side_str, closed)
        if mode === :outline
            "outline([$pts_str]; thickness = $(_fmt_num(thick)), side = :$side_sym)"
        else
            cl_str = closed ? ", closed = true" : ""
            "polyline([$pts_str]; thickness = $(_fmt_num(thick)), side = :$side_sym$cl_str)"
        end
    else
        throw(ArgumentError("Unsupported shape kind '$kind'"))
    end

    if dims == 3
        zmin = _get_f64(sd, "zMin", 0.0)
        zmax = _get_f64(sd, "zMax", 0.4)
        return "prism($expr2d, $(_fmt_num(zmin)), $(_fmt_num(zmax)))"
    end
    return expr2d
end

function _allows_dry_inlet(spec)
    cfg = get(spec, "inlet", nothing)
    return cfg isa AbstractDict && get(cfg, "mode", "") in ("spinning", "ports")
end

function _builder_inlet(spec, dims, T, dx, duration, kernel = nothing)
    cfg = get(spec, "inlet", nothing)
    cfg === nothing && return nothing
    cfg isa AbstractDict || throw(ArgumentError("Expected inlet settings."))
    mode = _get_str(cfg, "mode", "off")
    mode == "off" && return nothing
    jet = mode == "jet"
    spinning = mode == "spinning"
    jet || spinning || mode in ("channel", "ports") || throw(ArgumentError("Unknown inlet mode."))
    spinning && dims != 3 && throw(ArgumentError("Spinning inlets require a 3D case."))
    jet && dims != 2 && throw(ArgumentError("The downward jet requires a 2D case."))
    _get_str(spec, "shiftingMode", "NoShifting") == "NoShifting" || throw(ArgumentError("Inlets require NoShifting."))
    periodic = get(spec, "periodicity", nothing)
    periodic === nothing || _get_str(periodic, "mode", "off") == "off" ||
        throw(ArgumentError("Turn off periodic boundaries before enabling an inlet."))
    scheme = _resolve_time_stepping_name(spec)
    scheme == "DualSPHysicsSymplectic" && throw(ArgumentError("DualSPHysicsSymplectic does not support inlets."))
    isph = scheme == "ISPHTimeStepping"
    spinning && isph && throw(ArgumentError("Spinning inlets require WCSPH stepping."))
    boundary = _get_str(spec, "boundaryMode", "NoMDBC")
    allowed = isph ? ("NoMDBC", "SimpleMDBC", "UpdatedMDBC", "FreeSlipMDBC") :
        jet ? ("SimpleMDBC", "UpdatedMDBC", "SalihBC") : ("NoMDBC", "SalihBC")
    boundary in allowed || throw(ArgumentError("Choose BoundaryMode $(join(allowed, " or ")) for this inlet."))
    markers = Int[]
    fluid = Int[]
    for (i, shape) in enumerate(spec["shapes"])
        marker = _get_int(shape, "groupMarker", i)
        push!(markers, marker)
        kind = lowercase(_get_str(shape, "type", "Fixed"))
        kind == "fluid" && push!(fluid, marker)
        jet && (kind == "fluid" ? marker != 1 : marker <= 5) &&
            throw(ArgumentError("Use group marker 1 for jet fluid and markers above 5 for walls."))
        motion = get(shape, "motion", nothing)
        kind == "moving" && motion isa AbstractDict && get(motion, "mode", "") == "prescribed" &&
            throw(ArgumentError("Inlets cannot be combined with prescribed SimMotion."))
    end
    _allows_dry_inlet(spec) && isempty(fluid) && push!(fluid, maximum(markers; init=0) + 1)
    length(unique(fluid)) == 1 || throw(ArgumentError("Draw initial fluid with one shared fluid group marker."))
    root = _sph_root()
    kernel === nothing && (kernel = _build_kernel(root, spec, dims, T, dx))
    function number(key)
        v = get(cfg, key, nothing)
        v isa Real && !(v isa Bool) && isfinite(v) || throw(ArgumentError("Enter a finite inlet value for $key."))
        return Float64(v)
    end
    function layers(key)
        n = number(key)
        isinteger(n) && 2 <= n <= typemax(Int32) && (n - 1) * dx >= kernel.H ||
            throw(ArgumentError("$key must be an integer covering the kernel support (at least $(ceil(Int, kernel.H / dx) + 1) layers)."))
        return Int(n)
    end
    if spinning
        options = (; Center = (number("hubX"), number("hubY"), number("hubZ")),
            Radius = number("armRadius"), RPM = number("rpm"), Diameter = number("diameter"),
            Velocity = number("velocity"), Nozzles = number("nozzles"), Elevation = number("elevation"),
            Phase = number("phase"), FluidMarker = first(fluid), ReserveMarker = maximum(markers; init=first(fluid))+1)
        flow = root.SpinningInlet{T}(; Spacing = dx, Duration = duration, options...)
        return (; flow, name = "SpinningInlet", options, seeds = (;))
    end
    common = (; Velocity = number("velocity"), OutletPressure = isph ? _get_f64(cfg, "outletPressure", 0.0) : 0.0)
    if jet
        n = layers("inletLayers")
        h = number("height")
        options = (; common..., Inlet = (number("nozzleMin"), number("nozzleMax"), h),
            Outlets = (number("left"), number("right")), OutletHeight = number("outletHeight"),
            Layers = n, VerticalLimits = (-n * dx, h + n * dx))
        flow = root.ImpingingJet{T}(; Spacing = dx, Duration = duration, options...)
        return (; flow, name = "ImpingingJet", options, seeds = (;))
    end
    m = maximum(markers; init=first(fluid))
    function opening(prefix)
        center = ntuple(i -> number(prefix * ("X","Y","Z")[i]), dims)
        return (; center, angle = number(prefix*"Angle"), span = number(prefix*"Span"),
            tilt = dims == 3 ? number(prefix*"Tilt") : 0.0, width = dims == 3 ? number(prefix*"Width") : 0.0)
    end
    planes = mode == "ports" ?
        (; Ports = (; inlet = opening("in"), outlet = opening("out"), outletSpeed = isph ? common.Velocity : number("outSpeed"))) :
        (; Inlet = number("left"), Outlet = number("right"))
    options = (; common..., planes..., WaterLevel = number("level"),
        InletLayers = layers("inletLayers"), OutletLayers = layers("outletLayers"),
        HydrostaticCorrection = _get_bool(cfg, "hydrostatic", false),
        FluidMarker = first(fluid), InletMarker = m+1, OutletMarker = m+2, ReserveMarker = m+3)
    flow = root.OpenChannel{T}(; Spacing = dx, Duration = duration, options...)
    mode == "ports" && return (; flow, name = "OpenChannel", options, seeds = (;))
    seeds = (; first_height = number("firstHeight"), lateral = dims == 3 ? (number("yMin"), number("yMax")) : nothing)
    seeds.first_height <= flow.water_level || throw(ArgumentError("First inlet height exceeds the water level."))
    dims == 3 && seeds.lateral[1] > seeds.lateral[2] && throw(ArgumentError("Inlet Y limits are reversed."))
    return (; flow, name = "OpenChannel", options, seeds)
end

function _builder_periodicity(spec, dims, kernel = nothing)
    cfg = get(spec, "periodicity", nothing)
    cfg === nothing && return nothing
    cfg isa AbstractDict || throw(ArgumentError("Expected a periodicity object"))
    mode = _get_str(cfg, "mode", "off")
    mode == "off" && return nothing
    dims in (2, 3) || throw(ArgumentError("Periodic boundaries require 2D or 3D"))
    axes = ("x", "y", "z")
    axis = findfirst(==(mode), axes)
    mode == "box" || (axis !== nothing && axis <= dims) ||
        throw(ArgumentError("Invalid periodic axis '$mode' for a $dims-dimensional case"))
    boundary = _get_str(spec, "boundaryMode", "NoMDBC")
    boundary == "UpdatedMDBCNoPenetration" &&
        throw(ArgumentError("UpdatedMDBCNoPenetration requires a nonperiodic domain."))
    if mode == "box" && boundary != "NoMDBC" && _resolve_time_stepping_name(spec) != "ISPHTimeStepping"
        throw(ArgumentError("A WCSPH periodic box requires BoundaryMode = NoMDBC."))
    end
    function component(i, key, fallback = nothing)
        row = get(cfg, axes[i], nothing)
        row === nothing || row isa AbstractDict || throw(ArgumentError("Invalid periodic settings for $(axes[i])"))
        v = row === nothing ? fallback : get(row, key, fallback)
        v isa Real && !(v isa Bool) && isfinite(v) ||
            throw(ArgumentError("Enter a finite periodic $key for $(uppercase(axes[i]))."))
        return Float64(v)
    end
    root = _sph_root()
    p = if mode == "box"
        root.PeriodicBox{dims}(ntuple(i -> component(i, "min"), dims), ntuple(i -> component(i, "max"), dims))
    else
        shift = ntuple(i -> i == axis ? 0.0 : component(i, "shift", 0.0), dims)
        root.PeriodicBoundary{dims}(axis; min = component(axis, "min"), max = component(axis, "max"), shift)
    end
    if kernel === nothing
        T = _resolve_float_type(_get_str(spec, "floatType", "Float32"))
        kernel = _build_kernel(root, spec, dims, T, _get_f64(spec, "dx", 0.02))
    end
    root.PeriodicBoundaries.periodic_min_span(p) > 2 * kernel.H ||
        throw(ArgumentError("Each periodic span must exceed twice the kernel support radius ($(2 * kernel.H) m)."))
    return p
end

function _periodicity_code(p, dims)
    if hasproperty(p, :axis)
        shift = ntuple(i -> i == p.axis ? 0.0 : p.translation[i], dims)
        return "PeriodicBoundary{$dims}($(p.axis); min = $(p.lower), max = $(p.upper), shift = $shift)"
    end
    return "PeriodicBox{$dims}($(Tuple(p.lower)), $(Tuple(p.upper)))"
end

function _builder_dual_gpu(spec::AbstractDict)
    gpu = get(spec, "gpu", nothing)
    gpu isa AbstractDict || return nothing
    raw = get(gpu, "dualGPU", false)
    if raw isa Bool
        raw || return nothing
        return _sph_root().DualGPU()
    elseif raw isa AbstractString
        s = lowercase(strip(raw))
        (isempty(s) || s == "false" || s == "off") && return nothing
        s == "auto" && return _sph_root().DualGPU(:auto)
        s == "virtual" && return _sph_root().DualGPU(:virtual)
        s == "true" && return _sph_root().DualGPU()
        throw(ArgumentError("Unknown dualGPU mode '$raw'. Use false, true, \"auto\", or \"virtual\"."))
    end
    throw(ArgumentError("Invalid dualGPU setting: expected boolean or mode string."))
end

"""
    generate_case_script(spec::Dict) -> String

Generate a self-contained, directly runnable Julia script formatted in the
exact `SPHExampleGPU` validation-case layout (`using SPHExampleGPU`, `let ... end`).
"""
function generate_case_script(spec::AbstractDict)::String
    dual_gpu = _builder_dual_gpu(spec)
    dims = _get_int(spec, "dimensions", 2)
    periodicity = _builder_periodicity(spec, dims)
    ft_str = _get_str(spec, "floatType", "Float32")
    _resolve_float_type(ft_str)
    sim_name = _get_str(spec, "simulationName", "CustomSPHCase")
    safe_file = _sanitize_ident(sim_name, "CustomSPHCase")
    dx = _get_f64(spec, "dx", 0.02)
    sim_time = _get_f64(spec, "simulationTime", 2.0)
    out_times = _get_f64(spec, "outputTimes", 0.02)
    save_loc = _get_str(spec, "saveLocation", "")
    inlet = _builder_inlet(spec, dims, _resolve_float_type(ft_str), dx, sim_time)

    c = get(spec, "constants", Dict{String, Any}())
    c isa AbstractDict || (c = Dict{String, Any}())
    rho0  = _get_f64(c, "rho0", 1000.0)
    g     = _get_f64(c, "g", 9.81)
    c0    = _get_f64(c, "c0", 35.0)
    density_settings = _density_settings(spec, rho0)
    ifield = _parse_initial_field(spec)
    gamma = _get_f64(c, "gamma", 7.0)
    cfl   = _get_f64(c, "CFL", 0.2)
    dphi  = _get_f64(c, "deltaPhi", 0.1)
    pbg   = _get_f64(c, "backgroundPressure", 0.0)

    kd = get(spec, "kernel", Dict{String, Any}())
    kd isa AbstractDict || (kd = Dict{String, Any}())
    ktype = _get_str(kd, "type", "WendlandC2")
    kctor = ktype == "CubicSpline" ? "CubicSpline{FloatType}()" : "WendlandC2()"
    h_mode = lowercase(_get_str(kd, "hMode", "factor"))
    h_expr = if h_mode == "dx"
        "dx = SimConstants.dx"
    elseif h_mode == "explicit" && get(kd, "h", nothing) !== nothing
        "h = FloatType($(_fmt_num(_get_f64(kd, "h", 1.3 * sqrt(dims) * dx))))"
    else
        "h = FloatType($(_fmt_num(_get_f64(kd, "hFactor", 1.3))) * sqrt($dims) * dx)"
    end

    bmode_str = _get_str(spec, "boundaryMode", "NoMDBC")
    shift_str = _get_str(spec, "shiftingMode", "NoShifting")
    ts_str    = _resolve_time_stepping_name(spec)
    ts_expr   = _format_time_stepping_code(spec)

    vd = get(spec, "viscosity", Dict{String, Any}())
    vd isa AbstractDict || (vd = Dict{String, Any}())
    vtype = _get_str(vd, "type", "ArtificialViscosity")
    nu0_mode = lowercase(_get_str(vd, "nu0Mode", "nu0"))
    nu0_expr = if nu0_mode == "reynolds"
        re = _get_f64(vd, "reynolds", 100.0)
        u_ref = _get_f64(vd, "characteristicVelocity", 1.0)
        l_ref = _get_f64(vd, "characteristicLength", 1.0)
        "($(_fmt_num(u_ref)) * $(_fmt_num(l_ref))) / $(_fmt_num(re))"
    else
        _fmt_num(_get_f64(vd, "nu0", 1e-6))
    end
    riemann_d = max(0.0, _get_f64_any(vd, ("riemannDissipation", "riemann_dissipation"), 0.0))
    riemann_kw = riemann_d > 0.0 ? "; riemann_dissipation = $(_fmt_num(riemann_d))" : ""
    visc_expr = if vtype == "ArtificialViscosity"
        bf = _get_f64(vd, "boundaryFactor", 1.0)
        bf_kw = abs(bf - 1.0) > 1e-12 ? "; boundary_factor = $(_fmt_num(bf))" : ""
        "ArtificialViscosity(α = $(_fmt_num(_get_f64(vd, "alpha", 0.02)))$bf_kw)"
    elseif vtype == "Laminar"
        "Laminar(ν₀ = $nu0_expr$riemann_kw)"
    elseif vtype == "MonaghanGingold"
        "MonaghanGingold(ν₀ = $nu0_expr)"
    elseif vtype == "LaminarSPS"
        r_tail = riemann_d > 0.0 ? ", riemann_dissipation = $(_fmt_num(riemann_d))" : ""
        "LaminarSPS(ν₀ = $nu0_expr; SmagorinskyConstant = $(_fmt_num(_get_f64(vd, "smagorinsky", 0.12))), BlinConstant = $(_fmt_num(_get_f64(vd, "blin", 0.0066)))$r_tail)"
    else
        "ZeroViscosity()"
    end

    dd = get(spec, "densityDiffusion", Dict{String, Any}())
    dtype = dd isa AbstractDict ? _get_str(dd, "type", "LinearDensityDiffusion") : String(dd)

    gpu_cfg = get(spec, "gpu", Dict{String, Any}())
    gpu_cfg isa AbstractDict || (gpu_cfg = Dict{String, Any}())
    r_sub   = max(1, _get_int(gpu_cfg, "cellSubdivision", 1))
    rx_sub  = max(1, _get_int(gpu_cfg, "xCellSubdivision", 4))
    use_gr  = _get_bool(gpu_cfg, "useGraph", true)
    dbl_pos = _get_bool(gpu_cfg, "doublePosition", false)
    orig_sh = _get_bool(gpu_cfg, "originShift", true)
    tic     = _get_bool(gpu_cfg, "tensileInstabilityControl", false)
    s_vtk   = _get_bool(gpu_cfg, "exportSingleVTKHDF", true)
    g_cells = _get_bool(gpu_cfg, "exportGridCells", false)
    b_force = _get_bool(gpu_cfg, "boundaryForces", false)
    ts_diag = max(0, _get_int(gpu_cfg, "timestepDiagnosticsEvery", 0))
    raw_out = get(gpu_cfg, "outputVariables", ["Velocity", "Pressure", "Density", "Type", "GroupMarker"])
    out_vars = String[string(v) for v in raw_out]
    if bmode_str == "NoMDBC" || bmode_str == "SalihBC"
        filter!(v -> v != "GhostPoints" && v != "GhostNormals", out_vars)
    end
    isempty(out_vars) && (out_vars = ["Velocity", "Pressure", "Type"])
    kmode_str = any(v -> v == "Kernel" || v == "KernelGradient", out_vars) ? "StoreKernelOutput" : "NoKernelOutput"

    raw_shapes = get(spec, "shapes", Any[])
    raw_probes = get(spec, "probes", Any[])

    io = IOBuffer()
    println(io, "# $(sim_name) ($(dims)D SPH simulation generated by SPHExampleGPU Case Builder).")
    notes_str = strip(_get_str(spec, "notes", ""))
    if !isempty(notes_str)
        for line in split(notes_str, '\n')
            println(io, "# ", rstrip(line))
        end
    end
    println(io, dual_gpu === nothing ? "# Requires an NVIDIA GPU with CUDA." : "# Requires two NVIDIA GPUs with CUDA.")
    println(io, "#")
    println(io, "# Run from the repository root with:")
    println(io, "#     julia --project=gpu_version $(safe_file).jl")
    println(io, "using SPHExampleGPU")
    println(io)
    println(io, "let")
    println(io, "    SVector = SPHExampleGPU.SVector")
    println(io, "    StructArray = SPHExampleGPU.StructArray")
    println(io)
    println(io, "    Dimensions = $(dims)")
    println(io, "    FloatType = $(ft_str)")
    println(io)
    println(io, "    dx = $(_fmt_num(dx))                   # Particle spacing [m]")
    println(io, "    duration = $(_fmt_num(sim_time))             # Simulation duration [s]")
    println(io, "    boundary_mode = $(bmode_str)  # NoMDBC, SimpleMDBC, UpdatedMDBC, SalihBC, or DBCPlus")
    println(io, "    open_paraview = false")
    println(io, "    open_live_viewer = true")
    println(io)
    println(io, "    SimConstants = SimulationConstants{FloatType}(Dimensions;")
    println(io, "        dx = dx,")
    println(io, "        ρ₀ = $(_fmt_num(rho0)),")
    println(io, "        g = $(_fmt_num(g)),")
    println(io, "        c₀ = $(_fmt_num(c0)),")
    if abs(gamma - 7.0) > 1e-12
        println(io, "        γ = $(_fmt_num(gamma)),")
    end
    println(io, "        δᵩ = $(_fmt_num(dphi)),")
    println(io, "        CFL = $(_fmt_num(cfl)),")
    if abs(pbg) > 1e-12
        println(io, "        BackgroundPressure = $(_fmt_num(pbg)),")
    end
    println(io, "    )")
    println(io)
    println(io, "    SimKernel = SPHKernelInstance{Dimensions, FloatType}(")
    println(io, "        $(kctor);")
    println(io, "        $(h_expr),")
    println(io, "    )")
    println(io)

    # Geometry & ParticleRegions
    println(io, "    # Geometry definitions (PolygonDrawing) and particle sampling (ParticleGenerator)")
    shape_vars = String[]
    region_names = String[]
    for (idx, s) in enumerate(raw_shapes)
        sd = Dict{String, Any}(string(k) => v for (k, v) in s)
        rname = _get_str(sd, "name", "Region_$idx")
        var = "shape_$(idx)_$(_sanitize_ident(rname, "r$idx"))"
        push!(shape_vars, var)
        push!(region_names, rname)
        println(io, "    $(var) = $(_shape_expr_julia(sd, dims))")
    end
    println(io)
    println(io, "    regions = [")
    for (idx, s) in enumerate(raw_shapes)
        sd = Dict{String, Any}(string(k) => v for (k, v) in s)
        rname = region_names[idx]
        ptype_str = _get_str(sd, "type", "Fixed")
        inc_surf = _get_bool(sd, "includeSurface", lowercase(ptype_str) != "fluid")
        offset = _get_f64(sd, "offset", 0.0)
        samp = lowercase(_get_str(sd, "sampling", "lattice"))
        if samp == "conforming" && dims == 3
            samp = "lattice"
        end
        kw = String[]
        push!(kw, "include_surface = $(inc_surf)")
        abs(offset) > 1e-12 && push!(kw, "offset = $(_fmt_num(offset))")
        samp == "conforming" && push!(kw, "sampling = :conforming")
        nmode = _parse_normal_mode(sd)
        if nmode !== :auto && lowercase(ptype_str) != "fluid"
            push!(kw, "normal_mode = :$(nmode)")
        end
        println(io, "        ParticleRegion($(repr(rname)), $(shape_vars[idx]), $(ptype_str); $(join(kw, ", "))),")
    end
    println(io, "    ]")
    println(io, "    sampled = sample_particles(regions, dx)")
    if density_settings.shared && g > 0
        println(io, "    highest_fluid = maximum((last(p) for r in sampled for p in r.positions if r.type == Fluid); init = -Inf)")
    end
    println(io)

    # Compute mDBC ghost nodes using the shared ParticleGenerator API
    if bmode_str != "NoMDBC" && bmode_str != "SalihBC"
        println(io, "    # Compute mDBC ghost nodes & normals (honors each region's normal_mode)")
        println(io, "    mdbc_ghosts = generate_mdbc_ghosts(regions, sampled, dx)")
        has_polyline_override = any(raw_shapes) do s
            sd = Dict{String, Any}(string(k) => v for (k, v) in s)
            lowercase(_get_str(sd, "type", "Fixed")) != "fluid" &&
                lowercase(_get_str(sd, "kind", "")) == "polyline" &&
                (_parse_normal_mode(sd) in (:auto, :left, :right))
        end
        if has_polyline_override
            println(io, "    fluid_geoms = [r.geometry for r in regions if r.type == Fluid]")
            println(io, "    all_pts = reduce(vcat, (r.positions for r in sampled); init = SVector{Dimensions, Float64}[])")
            println(io, "    fluid_pts = reduce(vcat, (r.positions for r in sampled if r.type == Fluid); init = SVector{Dimensions, Float64}[])")
            println(io, "    dom_bounds = isempty(all_pts) ? nothing : (reduce((a, b) -> min.(a, b), all_pts), reduce((a, b) -> max.(a, b), all_pts))")
            println(io, "    fl_bounds = isempty(fluid_pts) ? dom_bounds : (reduce((a, b) -> min.(a, b), fluid_pts), reduce((a, b) -> max.(a, b), fluid_pts))")
        end
        println(io)
    end

    # Construct SPHGeometry list
    geom_vars = String[]
    prescribed_motion_lines = String[]
    for (idx, s) in enumerate(raw_shapes)
        sd = Dict{String, Any}(string(k) => v for (k, v) in s)
        rname = region_names[idx]
        gvar = "geom_$(idx)_$(_sanitize_ident(rname, "g$idx"))"
        push!(geom_vars, gvar)
        ptype_str = _get_str(sd, "type", "Fixed")
        gm = _get_int(sd, "groupMarker", idx)
        use_hydro = _get_bool(sd, "hydrostatic", lowercase(ptype_str) == "fluid" && g > 0.0)
        wl_raw = get(sd, "waterLevel", nothing)

        dens_expr = if use_hydro && g > 0.0
            if wl_raw !== nothing && wl_raw != ""
                "hydrostatic_density(sampled[$idx].positions, SimConstants; water_level = $(_fmt_num(Float64(wl_raw))))"
            elseif density_settings.shared && lowercase(ptype_str) == "fluid"
                "hydrostatic_density(sampled[$idx].positions, SimConstants; water_level = highest_fluid)"
            else
                "hydrostatic_density(sampled[$idx].positions, SimConstants)"
            end
        else
            "fill(SimConstants.ρ₀, length(sampled[$idx].positions))"
        end

        if lowercase(ptype_str) == "fluid" && density_settings.limit !== nothing
            dens_expr = "min.($dens_expr, $(repr(density_settings.limit)))"
        end
        motion_kw = ""
        if lowercase(ptype_str) == "moving"
            md = get(sd, "motion", Dict{String, Any}())
            md isa AbstractDict || (md = Dict{String, Any}())
            mmode = lowercase(_get_str(md, "mode", "linear"))
            if mmode == "prescribed"
                push!(prescribed_motion_lines, _format_prescribed_motion_code(md, gm, dims, sim_time, g))
            else
                vel = _get_f64(md, "velocity", 1.0)
                st  = _get_f64(md, "startTime", 0.0)
                dur = _get_f64(md, "duration", sim_time)
                dx_dir = _get_f64(md, "dirX", 1.0)
                dy_dir = _get_f64(md, "dirY", 0.0)
                dz_dir = _get_f64(md, "dirZ", 0.0)
                mv_pts = _get_bool(md, "moveParticles", true)
                dir_vec = dims == 2 ?
                    "SVector{2, FloatType}(FloatType($(_fmt_num(dx_dir))), FloatType($(_fmt_num(dy_dir))))" :
                    "SVector{3, FloatType}(FloatType($(_fmt_num(dx_dir))), FloatType($(_fmt_num(dy_dir))), FloatType($(_fmt_num(dz_dir))))"
                motion_kw = "\n        Motion = MotionDetails{Dimensions, FloatType}(Velocity = FloatType($(_fmt_num(vel))), StartTime = FloatType($(_fmt_num(st))), Duration = FloatType($(_fmt_num(dur))), Direction = $(dir_vec), MoveParticles = $(mv_pts)),"
            end
        end

        float_kw = ""
        if lowercase(ptype_str) == "floating"
            fd = get(sd, "floating", Dict{String, Any}())
            fd isa AbstractDict || (fd = Dict{String, Any}())
            float_kw = "\n        Floating = $(_format_floating_details_code(fd, dims)),"
        end

        if bmode_str != "NoMDBC" && bmode_str != "SalihBC" && lowercase(ptype_str) != "fluid"
            nmode = _parse_normal_mode(sd)
            if lowercase(_get_str(sd, "kind", "")) == "polyline" && (nmode in (:auto, :left, :right))
                pk = _polyline_ghost_kwargs(sd)
                pts_literal = "[" * join(["($(_fmt_num(p[1])), $(_fmt_num(p[2])))" for p in pk.path_points], ", ") * "]"
                println(io, "    ghosts_$(idx) = generate_mdbc_ghosts($(shape_vars[idx]), sampled[$idx].positions, dx; normal_mode = :$(nmode), fluid_geometries = fluid_geoms, domain_bounds = dom_bounds, fluid_bounds = fl_bounds, path_points = $(pts_literal), path_closed = $(pk.path_closed), wall_side = :$(pk.wall_side))")
            else
                println(io, "    ghosts_$(idx) = mdbc_ghosts[$idx]")
            end
            println(io, "    $(gvar) = SPHGeometry{Dimensions, FloatType}(")
            println(io, "        Particles = StructArray((;")
            println(io, "            Position = sampled[$idx].positions,")
            println(io, "            Density = FloatType.($(dens_expr)),")
            println(io, "            GhostPoints = ghosts_$(idx).ghost_points,")
            println(io, "            GhostNormals = SVector{Dimensions, FloatType}.(ghosts_$(idx).ghost_normals),")
            println(io, "        )),")
            println(io, "        GroupMarker = $(gm), Type = $(ptype_str),$(motion_kw)$(float_kw)")
            println(io, "    )")
        else
        if ptype_str == "Fluid" && ifield.mode != "none"
            if ifield.mode == "taylor_green"
                println(io, "    # Superimpose Taylor-Green Vortex initial velocity & pressure/density field")
                println(io, "    $(gvar)_vel = map(sampled[$idx].positions) do p")
                println(io, "        _x = Float64(p[1]) / $(_fmt_num(ifield.L)); _y = Float64(p[2]) / $(_fmt_num(ifield.L))")
                println(io, "        _u = $(_fmt_num(ifield.U0)) * sin(2π * _x) * cos(2π * _y)")
                println(io, "        _v = -$(_fmt_num(ifield.U0)) * cos(2π * _x) * sin(2π * _y)")
                println(io, dims == 2 ? "        SVector{2, FloatType}(FloatType(_u), FloatType(_v))" : "        SVector{3, FloatType}(FloatType(_u), FloatType(_v), zero(FloatType))")
                println(io, "    end")
                println(io, "    $(gvar)_rho = map(sampled[$idx].positions) do p")
                println(io, "        _x = Float64(p[1]) / $(_fmt_num(ifield.L)); _y = Float64(p[2]) / $(_fmt_num(ifield.L))")
                println(io, "        _p = 0.25 * Float64(SimConstants.ρ₀) * $(_fmt_num(ifield.U0))^2 * (cos(4π * _x) + cos(4π * _y))")
                println(io, "        _rp = Float64(SimConstants.ρ₀) * max(1.0 + 7.0 * (_p - Float64(SimConstants.BackgroundPressure)) / (Float64(SimConstants.ρ₀) * Float64(SimConstants.c₀)^2), 0.1)^(1.0 / 7.0)")
                println(io, "        FloatType(_rp)")
                println(io, "    end")
                println(io, "    $(gvar) = SPHGeometry{Dimensions, FloatType}(;")
                println(io, "        Particles = StructArray((; Position = sampled[$idx].positions, Velocity = $(gvar)_vel, Density = $(gvar)_rho)),")
                println(io, "        GroupMarker = $(gm), Type = $(ptype_str),$(motion_kw)$(float_kw)")
                println(io, "    )")
            elseif ifield.mode == "uniform_velocity"
                v_lit = dims == 2 ? "SVector{2, FloatType}(FloatType($(_fmt_num(ifield.vx))), FloatType($(_fmt_num(ifield.vy))))" :
                                    "SVector{3, FloatType}(FloatType($(_fmt_num(ifield.vx))), FloatType($(_fmt_num(ifield.vy))), FloatType($(_fmt_num(ifield.vz))))"
                println(io, "    $(gvar) = SPHGeometry{Dimensions, FloatType}(;")
                println(io, "        Particles = StructArray((; Position = sampled[$idx].positions, Velocity = fill($(v_lit), length(sampled[$idx].positions)), Density = $(dens_expr))),")
                println(io, "        GroupMarker = $(gm), Type = $(ptype_str),$(motion_kw)$(float_kw)")
                println(io, "    )")
            elseif ifield.mode == "shear_flow"
                println(io, "    $(gvar)_vel = [$(dims == 2 ? "SVector{2, FloatType}(FloatType($(_fmt_num(ifield.U0)) * sin(2π * Float64(p[2]) / $(_fmt_num(ifield.L)))), zero(FloatType))" : "SVector{3, FloatType}(FloatType($(_fmt_num(ifield.U0)) * sin(2π * Float64(p[2]) / $(_fmt_num(ifield.L)))), zero(FloatType), zero(FloatType))") for p in sampled[$idx].positions]")
                println(io, "    $(gvar) = SPHGeometry{Dimensions, FloatType}(;")
                println(io, "        Particles = StructArray((; Position = sampled[$idx].positions, Velocity = $(gvar)_vel, Density = $(dens_expr))),")
                println(io, "        GroupMarker = $(gm), Type = $(ptype_str),$(motion_kw)$(float_kw)")
                println(io, "    )")
            elseif ifield.mode == "vortex"
                println(io, "    $(gvar)_vel = map(sampled[$idx].positions) do p")
                println(io, "        _dx = Float64(p[1]) - $(_fmt_num(ifield.cx)); _dy = Float64(p[2]) - $(_fmt_num(ifield.cy))")
                println(io, "        _f = $(_fmt_num(ifield.U0)) * exp(-(_dx^2 + _dy^2) / (2.0 * $(_fmt_num(ifield.radius))^2)) / $(_fmt_num(ifield.radius))")
                println(io, dims == 2 ? "        SVector{2, FloatType}(FloatType(-_f * _dy), FloatType(_f * _dx))" : "        SVector{3, FloatType}(FloatType(-_f * _dy), FloatType(_f * _dx), zero(FloatType))")
                println(io, "    end")
                println(io, "    $(gvar) = SPHGeometry{Dimensions, FloatType}(;")
                println(io, "        Particles = StructArray((; Position = sampled[$idx].positions, Velocity = $(gvar)_vel, Density = $(dens_expr))),")
                println(io, "        GroupMarker = $(gm), Type = $(ptype_str),$(motion_kw)$(float_kw)")
                println(io, "    )")
            end
        else
            println(io, "    $(gvar) = SPHGeometry{Dimensions, FloatType}(sampled[$idx].positions;")
            println(io, "        Density = $(dens_expr),")
            println(io, "        GroupMarker = $(gm), Type = $(ptype_str),$(motion_kw)$(float_kw)")
            println(io, "    )")
        end
        end
    end
    println(io, "    SimulationGeometry = [$(join(geom_vars, ", "))]")
    if inlet !== nothing
        println(io, "    SimOpenBoundaries = $(inlet.name){FloatType}(; Spacing = dx, Duration = duration,")
        for (key, value) in pairs(inlet.options)
            println(io, "        $key = $(repr(value)),")
        end
        println(io, "    )")
        seed_args = isempty(inlet.seeds) ? "" : "; " * join(("$k = $(repr(v))" for (k,v) in pairs(inlet.seeds)), ", ")
        println(io, "    SimulationGeometry = inlet_geometry(SimulationGeometry, SimOpenBoundaries, SimConstants$seed_args)")
    end
    has_sim_motion = !isempty(prescribed_motion_lines)
    if has_sim_motion
        println(io, "    SimMotion = MotionSystem([")
        for mline in prescribed_motion_lines
            println(io, "        $(mline),")
        end
        println(io, "    ])")
    end
    println(io)

    # Measurement probes
    p_lines = String[]; v_lines = String[]; w_lines = String[]
    for (idx, pr) in enumerate(raw_probes)
        pr isa AbstractDict || continue
        pname = _get_str(pr, "name", "Probe_$idx")
        ptype = lowercase(_get_str(pr, "probeType", "pressure"))
        x = _get_f64(pr, "x", 0.0)
        y = _get_f64(pr, "y", 0.0)
        loc_str = dims == 2 ? "($(_fmt_num(x)), $(_fmt_num(y)))" : "($(_fmt_num(x)), $(_fmt_num(y)), $(_fmt_num(_get_f64(pr, "z", 0.0))))"
        rad_raw = get(pr, "radius", nothing)
        rad = (rad_raw === nothing || rad_raw == "") ? nothing : Float64(rad_raw)
        if ptype == "pressure" || ptype == "velocity"
            meth = lowercase(_get_str(pr, "method", "shepard"))
            kws = String[]
            meth != "shepard" && push!(kws, "method = :$(meth)")
            rad !== nothing && push!(kws, "radius = $(_fmt_num(rad))")
            kw_str = isempty(kws) ? "" : "; " * join(kws, ", ")
            line = "            MeasurementProbe($(repr(pname)), $(loc_str)$(kw_str)),"
            push!(ptype == "pressure" ? p_lines : v_lines, line)
        elseif ptype == "water_column"
            meth = lowercase(_get_str(pr, "method", "max"))
            kws = String[]
            rad !== nothing && push!(kws, "radius = $(_fmt_num(rad))")
            meth != "max" && push!(kws, "method = :$(meth)")
            kw_str = isempty(kws) ? "" : "; " * join(kws, ", ")
            push!(w_lines, "            WaterColumnProbe($(repr(pname)), $(loc_str)$(kw_str)),")
        end
    end
    has_meas = !isempty(p_lines) || !isempty(v_lines) || !isempty(w_lines)
    if has_meas
        println(io, "    SimMeasurements = MeasurementConfig(")
        if !isempty(p_lines)
            println(io, "        pressure_probes = [")
            foreach(l -> println(io, l), p_lines)
            println(io, "        ],")
        end
        if !isempty(v_lines)
            println(io, "        velocity_probes = [")
            foreach(l -> println(io, l), v_lines)
            println(io, "        ],")
        end
        if !isempty(w_lines)
            println(io, "        water_column_probes = [")
            foreach(l -> println(io, l), w_lines)
            println(io, "        ],")
        end
        println(io, "    )")
        println(io)
    end

    save_expr = isempty(strip(save_loc)) ?
        "joinpath(@__DIR__, \"runs\", \"$(safe_file)_\$(nameof(boundary_mode))_dx\$(dx)\")" :
        repr(strip(save_loc))
    out_vars_str = "[" * join([repr(v) for v in out_vars], ", ") * "]"

    println(io, "    SimMetaData = SimulationMetaData{")
    println(io, "        Dimensions,")
    println(io, "        FloatType,")
    println(io, "        $(_shifting_mode_code(shift_str)),")
    println(io, "        $(kmode_str),")
    println(io, "        boundary_mode,")
    println(io, "        StoreLog,")
    println(io, "    }(")
    if _builder_refinement(spec) !== nothing
        builder = "SPHExampleGPU.LiveViewerModule.CaseBuilder"
        println(io, "        VariableResolution = $builder._builder_refinement($builder.parse_json($(repr(_encode_json(spec))))),")
    end
    println(io, "        SimulationName = $(repr(sim_name)),")
    println(io, "        SaveLocation = $(save_expr),")
    println(io, "        SimulationTime = duration,")
    println(io, "        OutputTimes = $(_fmt_num(out_times)),")
    println(io, "        OutputVariables = $(out_vars_str),")
    periodicity === nothing || println(io, "        Periodicity = $(_periodicity_code(periodicity, dims)),")
    println(io, "        GPUCellSubdivision = $(r_sub),")
    println(io, "        GPUXCellSubdivision = $(rx_sub),")
    rebuild_skin = max(0.0, _get_f64(gpu_cfg, "rebuildSkin", 0.0))
    if rebuild_skin > 0.0
        println(io, "        GPURebuildSkin = $(_fmt_num(rebuild_skin)),")
    end
    println(io, "        GPUUseGraph = $(use_gr),")
    println(io, "        GPUDoublePosition = $(dbl_pos),")
    println(io, "        GPUOriginShift = $(orig_sh),")
    println(io, "        GPUTensileInstabilityControl = $(tic),")
    cache_fields = _get_bool(gpu_cfg, "cacheInteractionFields", dims == 2 && _conservative_pressure_code(spec) !== nothing)
    if cache_fields
        println(io, "        GPUCacheInteractionFields = true,")
    end
    if _get_bool(gpu_cfg, "fuseCorrector", false)
        println(io, "        GPUFuseCorrector = true,")
    end
    if b_force
        println(io, "        GPUBoundaryForces = true,")
    elseif haskey(gpu_cfg, "boundaryForces")
        println(io, "        GPUBoundaryForces = false,")
    end
    if ts_diag > 0
        println(io, "        GPUTimestepDiagnosticsEvery = $(ts_diag),")
    end
    println(io, "        ExportSingleVTKHDF = $(s_vtk),")
    println(io, "        ExportGridCells = $(g_cells),")
    println(io, "        VisualizeInParaview = open_paraview,")
    println(io, "        OpenLogFile = false,")
    println(io, "    )")
    println(io)
    println(io, "    SimViscosity = $(visc_expr)")
    println(io, "    SimDensityDiffusion = $(dtype)()")
    println(io, "    SimTimeStepping = $(ts_expr)")
    if ts_str == "ISPHTimeStepping"
        println(io, "    SimMetaData.TimeSteppingMode = SimTimeStepping")
    end
    println(io)
    println(io, "    mkpath(SimMetaData.SaveLocation)")
    println(io, "    CleanUpSimulationFolder(SimMetaData.SaveLocation)")
    println(io)
    println(io, "    SimLogger = SimulationLogger(SimMetaData.SaveLocation)")
    println(io, "    SimParticles = AllocateDataStructures(SimulationGeometry, SimMetaData)")
    println(io, "    SimLiveViewer = open_live_viewer ? LiveViewer(; title = $(repr(sim_name)), open_browser = true) : nothing")
    println(io)
    println(io, "    try")
    println(io, "        RunSimulation(")
    println(io, "            SimGeometry = SimulationGeometry,")
    println(io, "            SimMetaData = SimMetaData,")
    println(io, "            SimConstants = SimConstants,")
    println(io, "            SimLogger = SimLogger,")
    println(io, "            SimParticles = SimParticles,")
    println(io, "            SimKernel = SimKernel,")
    println(io, "            SimViscosity = SimViscosity,")
    println(io, "            SimDensityDiffusion = SimDensityDiffusion,")
    println(io, "            SimTimeStepping = SimTimeStepping,")
    dual_gpu === nothing || println(io, "            SimDualGPU = ",
        dual_gpu.fallback_single_gpu ? "DualGPU(:auto)," :
        dual_gpu.virtual_single_gpu ? "DualGPU(:virtual)," : "DualGPU(),")
    inlet === nothing || println(io, "            SimOpenBoundaries = SimOpenBoundaries,")
    joints = _builder_joints(spec, dims)
    damping = _builder_damping(spec, dims)
    damping.zones === nothing || println(io, "            SimDamping = ($(damping.code),),")
    dc_code = _divergence_cleaning_code(spec)
    dc_code === nothing || println(io, "            SimDivergenceCleaning = $(dc_code),")
    cp_code = _conservative_pressure_code(spec)
    cp_code === nothing || println(io, "            SimConservativePressure = $(cp_code),")
    joints === nothing || println(io, "            SimRigidBodyDynamics = $(joints.code),")
    if has_meas
        println(io, "            SimMeasurements = SimMeasurements,")
    end
    if has_sim_motion
        println(io, "            SimMotion = SimMotion,")
    end
    println(io, "            SimLiveViewer = SimLiveViewer,")
    println(io, "        )")
    println(io, "    finally")
    println(io, "        isopen(SimLogger.LoggerIo) && close(SimLogger.LoggerIo)")
    println(io, "    end")
    println(io)
    println(io, "    return SimParticles")
    println(io, "end")
    return String(take!(io))
end

# ------------------------------------------------------------------------------
# FloatingDetails & PrescribedMotion helpers (shared by script export & live run)
# ------------------------------------------------------------------------------
function _opt_f64(v)
    (v === nothing || v == "") && return nothing
    val = Float64(v)
    isfinite(val) || throw(ArgumentError("Numeric value must be finite, got $v"))
    return val
end

function _opt_tuple_f64(raw, n::Int)
    raw === nothing && return nothing
    if raw isa AbstractVector
        vals = [_opt_f64(i <= length(raw) ? raw[i] : nothing) for i in 1:n]
        all(isnothing, vals) && return nothing
        return ntuple(i -> something(vals[i], 0.0), n)
    elseif raw isa AbstractDict
        keys_xyz = ("x", "y", "z")
        vals = [_opt_f64(get(raw, keys_xyz[i], nothing)) for i in 1:n]
        all(isnothing, vals) && return nothing
        return ntuple(i -> something(vals[i], 0.0), n)
    end
    return nothing
end

function _parse_floating_spec(fd::AbstractDict, dims::Int)
    rw = _get_f64(fd, "relativeWeight", 0.8)
    pt = _get_f64(fd, "pauseTime", 0.0)
    imass = _opt_f64(get(fd, "interactionMass", nothing))
    init_vel = _opt_tuple_f64(get(fd, "initialVelocity", nothing), dims)
    center = _opt_tuple_f64(get(fd, "center", nothing), dims)

    raw_inertia = get(fd, "inertia", nothing)
    inertia = nothing
    if raw_inertia !== nothing && raw_inertia != ""
        if dims == 2
            inertia = raw_inertia isa AbstractVector ? _opt_f64(first(raw_inertia)) : _opt_f64(raw_inertia)
        else
            inertia = _opt_tuple_f64(raw_inertia, 3)
        end
    end

    cmode = lowercase(_get_str(fd, "constraintMode", "free"))
    rot_n = dims == 2 ? 1 : 3
    constraints_spec = nothing
    if cmode == "components"
        raw_tl = get(fd, "translationLocks", nothing)
        raw_rl = get(fd, "rotationLocks", nothing)
        raw_pv = get(fd, "prescribedVelocity", nothing)
        raw_po = get(fd, "prescribedOmega", nothing)
        tlocks = ntuple(i -> (raw_tl isa AbstractVector && i <= length(raw_tl)) ? _bool(raw_tl[i], false) : false, dims)
        rlocks = ntuple(i -> (raw_rl isa AbstractVector && i <= length(raw_rl)) ? _bool(raw_rl[i], false) : false, rot_n)
        pvel = ntuple(i -> tlocks[i] ? nothing : ((raw_pv isa AbstractVector && i <= length(raw_pv)) ? _opt_f64(raw_pv[i]) : nothing), dims)
        pomega = ntuple(i -> rlocks[i] ? nothing : ((raw_po isa AbstractVector && i <= length(raw_po)) ? _opt_f64(raw_po[i]) : nothing), rot_n)
        if any(tlocks) || any(rlocks) || any(!isnothing, pvel) || any(!isnothing, pomega)
            constraints_spec = (; mode = :components, tlocks, rlocks, pvel, pomega)
        end
    elseif cmode == "hinge"
        hpt = _opt_tuple_f64(get(fd, "hingePoint", nothing), dims)
        hpt === nothing && (hpt = ntuple(_ -> 0.0, dims))
        hax = dims == 3 ? something(_opt_tuple_f64(get(fd, "hingeAxis", nothing), 3), (0.0, 0.0, 1.0)) : nothing
        hvel = _opt_f64(get(fd, "hingeVelocity", nothing))
        constraints_spec = (; mode = :hinge, hpt, hax, hvel)
    end
    return (; rw, pt, imass, init_vel, center, inertia, constraints_spec)
end

# Use the same validated arguments for native construction and Julia export.
function _builder_joints(spec, dims)
    rows = get(spec, "joints", Any[])
    rows isa AbstractVector || throw(ArgumentError("Joints must be a list."))
    isempty(rows) && return nothing
    root = _sph_root()
    _builder_periodicity(spec, dims) === nothing || throw(ArgumentError("Joints require a nonperiodic case."))
    _resolve_time_stepping_name(spec) in ("SingleNeighborTimeStepping", "SymplecticTimeStepping") ||
        throw(ArgumentError("Use Single Neighbor or Symplectic time stepping for joints."))
    markers = Set{Int}()
    for (i, shape) in enumerate(spec["shapes"])
        lowercase(_get_str(shape, "type", "")) == "floating" || continue
        fd = get(shape, "floating", nothing)
        if fd isa AbstractDict && _parse_floating_spec(fd, dims).constraints_spec !== nothing
            throw(ArgumentError("Set all floating bodies to Free before adding native joints."))
        end
        push!(markers, _get_int(shape, "groupMarker", i))
    end
    joints = Any[]
    expressions = String[]
    for (i, row) in enumerate(rows)
        row isa AbstractDict || throw(ArgumentError("Invalid joint $i."))
        kind = get(row, "kind", "")
        a, b = get(row, "a", nothing), get(row, "b", 0)
        a isa Integer && b isa Integer && a in markers && (b == 0 || b in markers) ||
            throw(ArgumentError("Joint $i refers to a missing floating group."))
        function vector(key)
            v = get(row, key, nothing)
            v isa AbstractVector && length(v) >= dims && all(x -> x isa Real && isfinite(x), v[1:dims]) ||
                throw(ArgumentError("Joint $i needs a finite $key."))
            # The planar native solver embeds builder X-Y in world X-Z.
            return dims == 2 ? (Float64(v[1]), 0.0, Float64(v[2])) : Tuple(Float64.(v[1:3]))
        end
        args = (a, b)
        if kind == "ball"
            name, kwargs = :BallJoint, (; Anchor = vector("anchor"))
        elseif kind == "hinge"
            axis = dims == 2 ? (0.0, 1.0, 0.0) : vector("axis")
            name = :HingeJoint
            kwargs = (; Anchor = vector("anchor"), Axis = axis, Stiffness = Float64(get(row, "stiffness", 0)),
                Damping = Float64(get(row, "damping", 0)), RestAngle = Float64(get(row, "restAngle", 0)))
        elseif kind == "line"
            b == 0 || throw(ArgumentError("A sliding guide must attach to the world."))
            lock = _get_bool(row, "lockRotation", false)
            lock && dims != 2 && throw(ArgumentError("Rotation locking on a sliding guide requires 2D."))
            args = (a,)
            name = :PointLineJoint
            kwargs = (; Point = vector("anchor"), Direction = vector("axis"),
                Attachment = haskey(row, "attachment") ? vector("attachment") : vector("anchor"), LockRotation = lock)
        elseif kind == "pulley"
            dims == 2 && b > 0 || throw(ArgumentError("A pulley requires two planar floating bodies."))
            name, kwargs = :PulleyJoint, (; Ratio = Float64(get(row, "ratio", 1)))
        else
            throw(ArgumentError("Unknown joint type at row $i."))
        end
        push!(joints, getproperty(root, name)(args...; kwargs...))
        keywords = join(("$k = $(repr(v))" for (k,v) in pairs(kwargs)), ", ")
        push!(expressions, "$name($(join(args, ", ")); $keywords)")
    end
    iterations = get(spec, "jointIterations", 32)
    iterations isa Integer || throw(ArgumentError("Joint iterations must be an integer."))
    dynamics = root.RigidBodyDynamics(; Joints = joints, Iterations = iterations)
    code = "RigidBodyDynamics(Joints = ($(join(expressions, ", ")),), Iterations = $iterations)"
    return (; dynamics, code)
end

function _build_floating_details(root, fd::AbstractDict, dims::Int, ::Type{T}) where {T}
    SG = root.SimulationGeometry
    p = _parse_floating_spec(fd, dims)
    constraints = nothing
    if p.constraints_spec !== nothing
        cs = p.constraints_spec
        if cs.mode === :components
            constraints = SG.FloatingConstraints{dims, T}(;
                TranslationLocks = cs.tlocks,
                RotationLocks = cs.rlocks,
                PrescribedVelocity = cs.pvel,
                PrescribedOmega = cs.pomega,
            )
        else
            constraints = SG.FloatingConstraints{dims, T}(;
                HingePoint = cs.hpt,
                HingeAxis = cs.hax,
                HingeVelocity = cs.hvel,
            )
        end
    end
    return SG.FloatingDetails{T}(;
        RelativeWeight = T(p.rw),
        PauseTime = T(p.pt),
        Constraints = constraints,
        InitialVelocity = p.init_vel,
        Center = p.center,
        Inertia = p.inertia,
        InteractionMass = p.imass,
    )
end

function _fmt_tuple_opt(t)
    parts = [v === nothing ? "nothing" : _fmt_num(v) for v in t]
    return length(parts) == 1 ? "($(parts[1]),)" : "($(join(parts, ", ")))"
end

function _fmt_tuple_bool(t)
    parts = [b ? "true" : "false" for b in t]
    return length(parts) == 1 ? "($(parts[1]),)" : "($(join(parts, ", ")))"
end

function _format_floating_details_code(fd::AbstractDict, dims::Int)::String
    p = _parse_floating_spec(fd, dims)
    args = String[
        "RelativeWeight = FloatType($(_fmt_num(p.rw)))",
        "PauseTime = FloatType($(_fmt_num(p.pt)))",
    ]
    if p.imass !== nothing
        push!(args, "InteractionMass = FloatType($(_fmt_num(p.imass)))")
    end
    if p.init_vel !== nothing
        push!(args, "InitialVelocity = $(_fmt_tuple_opt(p.init_vel))")
    end
    if p.center !== nothing
        push!(args, "Center = $(_fmt_tuple_opt(p.center))")
    end
    if p.inertia !== nothing
        if dims == 2
            push!(args, "Inertia = FloatType($(_fmt_num(p.inertia)))")
        else
            push!(args, "Inertia = $(_fmt_tuple_opt(p.inertia))")
        end
    end
    if p.constraints_spec !== nothing
        cs = p.constraints_spec
        if cs.mode === :components
            cargs = String[
                "TranslationLocks = $(_fmt_tuple_bool(cs.tlocks))",
                "RotationLocks = $(_fmt_tuple_bool(cs.rlocks))",
            ]
            if any(!isnothing, cs.pvel)
                push!(cargs, "PrescribedVelocity = $(_fmt_tuple_opt(cs.pvel))")
            end
            if any(!isnothing, cs.pomega)
                push!(cargs, "PrescribedOmega = $(_fmt_tuple_opt(cs.pomega))")
            end
            push!(args, "Constraints = FloatingConstraints{Dimensions, FloatType}($(join(cargs, ", ")))")
        else
            cargs = String["HingePoint = $(_fmt_tuple_opt(cs.hpt))"]
            if cs.hax !== nothing
                push!(cargs, "HingeAxis = $(_fmt_tuple_opt(cs.hax))")
            end
            if cs.hvel !== nothing
                push!(cargs, "HingeVelocity = $(_fmt_num(cs.hvel))")
            end
            push!(args, "Constraints = FloatingConstraints{Dimensions, FloatType}($(join(cargs, ", ")))")
        end
    end
    return "FloatingDetails{FloatType}($(join(args, ", ")))"
end

function _paddle_settings(md, dims, sim_time, gravity)
    start = _get_f64(md, "startTime", 0.0)
    start < sim_time || throw(ArgumentError("Start the paddle before the simulation ends."))
    dir = _get_str(md, "waveDirection", "+X")
    dir in ("+X", "-X") || (dims == 3 && dir in ("+Y", "-Y")) ||
        throw(ArgumentError("Choose a horizontal paddle direction."))
    axis = endswith(dir, "X") ? 1 : 2
    direction = ntuple(i -> i == axis ? (startswith(dir, "-") ? -1.0 : 1.0) : 0.0, dims)
    return (; height = _get_f64(md, "waveHeight", 0.06), period = _get_f64(md, "wavePeriod", 1.2),
        depth = _get_f64(md, "waveDepth", 0.4), duration = _get_f64(md, "duration", sim_time-start),
        gravity, start, ramp = _get_f64(md, "waveRamp", 0.0), order = _get_f64(md, "waveOrder", 1.0), direction)
end

function _paddle_preview(payload)
    MT = _sph_root().MotionTrajectories
    args = _paddle_settings(payload["motion"], _get_int(payload, "dimensions", 2),
        _get_f64(payload, "simulationTime", 4.0), _get_f64(payload, "gravity", 9.81))
    p = MT.piston_parameters(; args...)
    span = min(p.duration, 5p.period)
    curve = [first(MT.piston_state(p, t)) for t in range(0.0, span; length = 401)]
    return Dict("wavelength" => p.wavelength, "amplitude" => p.a1, "harmonic" => p.a2,
        "span" => span, "curve" => curve)
end

function _build_prescribed_motion(root, md::AbstractDict, gm::Int, dims::Int, sim_time::Float64, gravity = 9.81)
    MT = root.MotionTrajectories
    PM = root.PrescribedMotions
    if _get_bool(md, "wavePaddle", false)
        params = _paddle_settings(md, dims, sim_time, gravity)
        return PM.PrescribedMotion(gm; translation = MT.piston_wave_trajectory(; params...), center = ntuple(_ -> 0.0, dims))
    end
    st = max(0.0, _get_f64(md, "startTime", 0.0))
    dur = max(1e-6, _get_f64(md, "duration", sim_time))
    center = something(_opt_tuple_f64(get(md, "center", nothing), dims), ntuple(_ -> 0.0, dims))
    axis = dims == 3 ? something(_opt_tuple_f64(get(md, "axis", nothing), 3), (0.0, 0.0, 1.0)) : (0.0, 0.0, 1.0)

    tmode = lowercase(_get_str(md, "translationMode", "none"))
    trans = nothing
    if tmode == "linear"
        vel = something(_opt_tuple_f64(get(md, "transVelocity", nothing), dims), ntuple(i -> i == 1 ? 0.5 : 0.0, dims))
        acc = something(_opt_tuple_f64(get(md, "transAcceleration", nothing), dims), ntuple(_ -> 0.0, dims))
        seq = MT.MotionSequence([MT.KinematicSegment(dur; velocity = vel, acceleration = acc)])
        trans = st > 0.0 ? MT.TrajectoryWindow(seq; start_time = st) : seq
    elseif tmode == "sinusoidal"
        amp = something(_opt_tuple_f64(get(md, "transAmplitude", nothing), dims), ntuple(i -> i == 1 ? 0.1 : 0.0, dims))
        freq = max(0.0, _get_f64(md, "transFrequency", 0.5))
        phase = _get_f64(md, "transPhase", 0.0)
        freq_t = ntuple(_ -> freq, dims)
        phase_t = ntuple(_ -> phase, dims)
        seq = MT.MotionSequence([MT.SinusoidalSegment(dur; amplitude = amp, frequency = freq_t, phase = phase_t)])
        trans = st > 0.0 ? MT.TrajectoryWindow(seq; start_time = st) : seq
    end

    rmode = lowercase(_get_str(md, "rotationMode", "none"))
    rot = nothing
    if rmode == "linear"
        omega = _get_f64(md, "rotOmega", 1.0)
        alpha = _get_f64(md, "rotAlpha", 0.0)
        seq = MT.MotionSequence([MT.KinematicSegment(dur; velocity = omega, acceleration = alpha)])
        rot = st > 0.0 ? MT.TrajectoryWindow(seq; start_time = st) : seq
    elseif rmode == "sinusoidal"
        amp = _get_f64(md, "rotAmplitude", 0.3)
        freq = max(0.0, _get_f64(md, "rotFrequency", 0.5))
        phase = _get_f64(md, "rotPhase", 0.0)
        seq = MT.MotionSequence([MT.SinusoidalSegment(dur; amplitude = amp, frequency = freq, phase = phase)])
        rot = st > 0.0 ? MT.TrajectoryWindow(seq; start_time = st) : seq
    end

    return PM.PrescribedMotion(gm; group_marker = gm, translation = trans, rotation = rot, center = center, axis = axis)
end

function _format_prescribed_motion_code(md::AbstractDict, gm::Int, dims::Int, sim_time::Float64, gravity = 9.81)::String
    if _get_bool(md, "wavePaddle", false)
        params = _paddle_settings(md, dims, sim_time, gravity)
        _sph_root().MotionTrajectories.piston_parameters(; params...)
        keywords = join(("$k = $(repr(v))" for (k,v) in pairs(params)), ", ")
        return "PrescribedMotion($gm; translation = piston_wave_trajectory(; $keywords), center = $(ntuple(_ -> 0.0, dims)))"
    end
    st = max(0.0, _get_f64(md, "startTime", 0.0))
    dur = max(1e-6, _get_f64(md, "duration", sim_time))
    center = something(_opt_tuple_f64(get(md, "center", nothing), dims), ntuple(_ -> 0.0, dims))
    axis = dims == 3 ? something(_opt_tuple_f64(get(md, "axis", nothing), 3), (0.0, 0.0, 1.0)) : (0.0, 0.0, 1.0)

    args = String["group_marker = $(gm)", "center = $(_fmt_tuple_opt(center))"]
    if dims == 3
        push!(args, "axis = $(_fmt_tuple_opt(axis))")
    end

    tmode = lowercase(_get_str(md, "translationMode", "none"))
    if tmode == "linear"
        vel = something(_opt_tuple_f64(get(md, "transVelocity", nothing), dims), ntuple(i -> i == 1 ? 0.5 : 0.0, dims))
        acc = something(_opt_tuple_f64(get(md, "transAcceleration", nothing), dims), ntuple(_ -> 0.0, dims))
        seq_str = "MotionSequence([KinematicSegment($(_fmt_num(dur)); velocity = $(_fmt_tuple_opt(vel)), acceleration = $(_fmt_tuple_opt(acc)))])"
        t_str = st > 0.0 ? "TrajectoryWindow($(seq_str); start_time = $(_fmt_num(st)))" : seq_str
        push!(args, "translation = $(t_str)")
    elseif tmode == "sinusoidal"
        amp = something(_opt_tuple_f64(get(md, "transAmplitude", nothing), dims), ntuple(i -> i == 1 ? 0.1 : 0.0, dims))
        freq = max(0.0, _get_f64(md, "transFrequency", 0.5))
        phase = _get_f64(md, "transPhase", 0.0)
        freq_t = ntuple(_ -> freq, dims)
        phase_t = ntuple(_ -> phase, dims)
        seq_str = "MotionSequence([SinusoidalSegment($(_fmt_num(dur)); amplitude = $(_fmt_tuple_opt(amp)), frequency = $(_fmt_tuple_opt(freq_t)), phase = $(_fmt_tuple_opt(phase_t)))])"
        t_str = st > 0.0 ? "TrajectoryWindow($(seq_str); start_time = $(_fmt_num(st)))" : seq_str
        push!(args, "translation = $(t_str)")
    end

    rmode = lowercase(_get_str(md, "rotationMode", "none"))
    if rmode == "linear"
        omega = _get_f64(md, "rotOmega", 1.0)
        alpha = _get_f64(md, "rotAlpha", 0.0)
        seq_str = "MotionSequence([KinematicSegment($(_fmt_num(dur)); velocity = $(_fmt_num(omega)), acceleration = $(_fmt_num(alpha)))])"
        r_str = st > 0.0 ? "TrajectoryWindow($(seq_str); start_time = $(_fmt_num(st)))" : seq_str
        push!(args, "rotation = $(r_str)")
    elseif rmode == "sinusoidal"
        amp = _get_f64(md, "rotAmplitude", 0.3)
        freq = max(0.0, _get_f64(md, "rotFrequency", 0.5))
        phase = _get_f64(md, "rotPhase", 0.0)
        seq_str = "MotionSequence([SinusoidalSegment($(_fmt_num(dur)); amplitude = $(_fmt_num(amp)), frequency = $(_fmt_num(freq)), phase = $(_fmt_num(phase)))])"
        r_str = st > 0.0 ? "TrajectoryWindow($(seq_str); start_time = $(_fmt_num(st)))" : seq_str
        push!(args, "rotation = $(r_str)")
    end

    return "PrescribedMotion($(gm); $(join(args, ", ")))"
end

# ------------------------------------------------------------------------------
# 5. Live Run Launcher (direct in-memory GPU launch wired into LiveViewer)
# ------------------------------------------------------------------------------
mutable struct BuilderRunState
    lock::ReentrantLock
    running::Threads.Atomic{Bool}
    simulationName::String
    lastError::Union{Nothing, String}
    saveLocation::String
    startedAt::String
    particleCount::Int
    task::Union{Nothing, Task}
    run_id::Int
    cancel_requested::Threads.Atomic{Bool}
    cancelled::Bool
    viewer::Any
end

const BUILDER_RUN_STATE = BuilderRunState(
    ReentrantLock(),
    Threads.Atomic{Bool}(false),
    "",
    nothing,
    "",
    "",
    0,
    nothing,
    0,
    Threads.Atomic{Bool}(false),
    false,
    nothing,
)

function cancel_builder_case!(viewer, run_id)
    state = BUILDER_RUN_STATE
    lock(state.lock) do
        state.running[] && state.viewer === viewer && run_id == state.run_id ||
            throw(ArgumentError("This simulation is no longer active."))
        state.cancel_requested[] = true
        if viewer !== nothing
            lock(viewer.pause_cond) do
                notify(viewer.pause_cond; all = true)
            end
        end
        return builder_run_status()
    end
end

function builder_run_status()
    return lock(BUILDER_RUN_STATE.lock) do
        Dict{String, Any}(
            "running" => BUILDER_RUN_STATE.running[],
            "runId" => BUILDER_RUN_STATE.run_id,
            "cancelling" => BUILDER_RUN_STATE.running[] && BUILDER_RUN_STATE.cancel_requested[],
            "cancelled" => BUILDER_RUN_STATE.cancelled,
            "simulationName" => BUILDER_RUN_STATE.simulationName,
            "lastError" => BUILDER_RUN_STATE.lastError,
            "saveLocation" => BUILDER_RUN_STATE.saveLocation,
            "startedAt" => BUILDER_RUN_STATE.startedAt,
            "particleCount" => BUILDER_RUN_STATE.particleCount,
        )
    end
end

function _builder_damping(spec, dims)
    root = _sph_root()
    zones = Any[]
    code = String[]
    for z in get(spec, "dampingZones", [])
        a, b = Tuple(Float64.(z["from"])), Tuple(Float64.(z["to"]))
        length(a) == length(b) == dims || throw(ArgumentError("Redraw damping zones after changing dimensions."))
        rate = _get_f64(z, "rate", 10.0)
        extra = _get_f64(z, "overlimit", 0.0)
        push!(zones, root.DampingZone(a, b; rate, overlimit = extra))
        push!(code, "DampingZone($a, $b; rate = $rate, overlimit = $extra)")
    end
    return (; zones = isempty(zones) ? nothing : Tuple(zones), code = join(code, ", "))
end

function _builder_refinement(spec)
    boxes = get(spec, "refinement", [])
    isempty(boxes) && return nothing
    root = _sph_root()
    dims = _get_int(spec, "dimensions", 2)
    all(s -> s["type"] in ("Fluid","Fixed"), spec["shapes"]) &&
        isempty(get(spec,"probes",[])) && isempty(get(spec,"joints",[])) ||
        throw(ArgumentError("Stationary refinement needs only Fluid and Fixed regions and no measurement probes or joints."))
    inlet = get(spec, "inlet", nothing)
    _builder_periodicity(spec,dims) === nothing &&
        (inlet === nothing || get(inlet, "mode", "off") in ("off","none")) ||
        throw(ArgumentError("Refinement requires a nonperiodic case without inlets."))
    gpu = get(spec, "gpu", Dict())
    _get_int(gpu, "cellSubdivision", 1) == 1 && _get_int(gpu, "timestepDiagnosticsEvery", 0) == 0 &&
        !_get_bool(gpu, "tensileInstabilityControl", false) ||
        throw(ArgumentError("Refinement needs cell subdivision 1, timestep diagnostics off and tensile instability control off."))
    boundary = get(spec,"boundaryMode","NoMDBC")
    scheme = _resolve_time_stepping_name(spec)
    if dims == 3
        length(boxes) == 1 && boundary in ("UpdatedMDBC", "SalihBC") && scheme == "SymplecticTimeStepping" ||
            throw(ArgumentError("3D refinement requires one box, UpdatedMDBC or SalihBC, and Symplectic time stepping."))
    elseif scheme == "ISPHTimeStepping"
        length(boxes) == 1 && boundary in ("NoMDBC","SimpleMDBC") ||
            throw(ArgumentError("2D ISPH refinement requires one box and NoMDBC or SimpleMDBC."))
    else
        boundary in ("NoMDBC","SimpleMDBC","SalihBC") && scheme in ("SymplecticTimeStepping","SingleNeighborTimeStepping") ||
            throw(ArgumentError("2D refinement requires NoMDBC, SimpleMDBC, or SalihBC and Symplectic, Single Neighbor or ISPH stepping."))
    end
    get(spec,"shiftingMode","NoShifting") == "NoShifting" && get(get(spec,"kernel",Dict()),"type","WendlandC2") == "WendlandC2" ||
        throw(ArgumentError("Select No Shifting and Wendland C2 for stationary refinement."))
    fine = deepcopy(spec)
    delete!(fine, "refinement")
    levels = Any[]
    for zone in boxes
        box = root.VariableResolutionBox(zone["lower"], zone["upper"]; ratio = zone["ratio"])
        length(box.lower) == dims || throw(ArgumentError("Refinement dimension mismatch."))
        fine["dx"] /= box.ratio
        kernel = get(fine, "kernel", Dict())
        get(kernel,"hMode","") == "explicit" && get(kernel,"h",nothing) !== nothing && (kernel["h"] /= box.ratio)
        built = _build_simulation_objects(fine; patch = box)
        isempty(built.sim_geometries) && throw(ArgumentError("Draw the refinement box over fluid or a fixed wall."))
        push!(levels, (box, built.sim_geometries, built.sim_kernel))
    end
    child = nothing
    for (box, geometry, kernel) in reverse(levels)
        child = root.VariableResolutionConfig(box; fine_geometry = geometry, fine_kernel = kernel, child)
    end
    return child
end

function _linear_motion(root, md, dims, T, duration)
    direction = SVector{dims,T}(ntuple(i -> T(_get_f64(md, ("dirX","dirY","dirZ")[i], i == 1 ? 1.0 : 0.0)), dims))
    return root.SimulationGeometry.MotionDetails{dims,T}(
        Velocity = T(_get_f64(md, "velocity", 1.0)),
        StartTime = T(_get_f64(md, "startTime", 0.0)),
        Duration = T(_get_f64(md, "duration", duration)),
        Direction = direction, MoveParticles = _get_bool(md, "moveParticles", true))
end

function _motion_preview(spec)
    root = _sph_root()
    dims = _get_int(spec,"dimensions",2)
    duration = _get_f64(spec,"simulationTime",2.0)
    gravity = _get_f64(spec["constants"],"g",9.81)
    tracks = Dict{String,Any}()
    for (i,s) in enumerate(spec["shapes"])
        s["type"] == "Moving" || continue
        md = get(s,"motion",nothing)
        md isa AbstractDict || continue
        if lowercase(get(md,"mode","linear")) != "prescribed"
            linear = _linear_motion(root, md, dims, Float64, duration)
            linear.MoveParticles || continue
            identity_matrix = ntuple(i -> Float64((i-1) % (dims+1) == 0), dims*dims)
            tracks[s["id"]] = map(range(0.0,duration; length = 601)) do t
                offset = root.ProduceHDFVTK.preview_displacement(linear, t)
                [Tuple(offset)..., identity_matrix...]
            end
            continue
        end
        motion = _build_prescribed_motion(root, md, _get_int(s,"groupMarker",i), dims, duration, gravity)
        tracks[s["id"]] = map(range(0.0,duration; length = 601)) do t
            pose = root.PrescribedMotions.motion_state(motion,t)
            [Tuple(pose.offset)..., Tuple(pose.rotation)...]
        end
    end
    return tracks
end

function _build_simulation_objects(spec::AbstractDict; patch = nothing)
    root = _sph_root()
    sim_dual_gpu = _builder_dual_gpu(spec)
    PG = root.ParticleGenerator
    SG = root.SimulationGeometry
    SM = root.SimulationMetaDataConfiguration

    res = _sample_spec_regions(spec; enforce_preview_budget = patch !== nothing)
    res.preview_skipped && throw(ArgumentError("Fine lattice exceeds builder sampling budget. Increase spacing or reduce the ratio."))
    (; dims, dx, shapes_specs, geoms, sampled) = res
    isempty(sampled) && throw(ArgumentError("Cannot launch simulation with zero shapes."))

    T = _resolve_float_type(_get_str(spec, "floatType", "Float32"))
    sim_name = _get_str(spec, "simulationName", "CustomSPHCase")
    sim_time = _get_f64(spec, "simulationTime", 2.0)
    out_times = _get_f64(spec, "outputTimes", 0.02)
    (isfinite(sim_time) && sim_time > 0.0) || throw(ArgumentError("simulationTime must be positive"))
    (isfinite(out_times) && out_times > 0.0) || throw(ArgumentError("outputTimes must be positive"))

    sim_constants = _build_constants(root, spec, dims, T)
    sim_constants_f64 = _build_constants(root, spec, dims, Float64)
    density_settings = _density_settings(spec, sim_constants_f64.ρ₀)
    sim_kernel = _build_kernel(root, spec, dims, T, dx)
    bmode_str = _get_str(spec, "boundaryMode", "NoMDBC")
    BMode = _resolve_boundary_mode(root, bmode_str)
    SMode = _resolve_shifting_mode(root, _get_str(spec, "shiftingMode", "NoShifting"))
    sim_visc = _build_viscosity(root, spec)
    sim_dd   = _build_density_diffusion(root, spec)
    sim_ts   = _build_time_stepping(root, spec)
    sim_meas = _build_measurements(root, spec, dims)

    # Bounds and fluid geometries for mDBC ghost computation
    dom_lo = fill(Inf, dims)
    dom_hi = fill(-Inf, dims)
    fl_lo  = fill(Inf, dims)
    fl_hi  = fill(-Inf, dims)
    fluid_geoms = Any[]
    total_n = 0
    fluid_n = 0
    for (idx, reg) in enumerate(sampled)
        pts = reg.positions
        total_n += length(pts)
        if reg.type == SG.Fluid
            fluid_n += length(pts)
            push!(fluid_geoms, geoms[idx])
            for p in pts
                for d in 1:dims
                    v = Float64(p[d])
                    v < fl_lo[d] && (fl_lo[d] = v)
                    v > fl_hi[d] && (fl_hi[d] = v)
                    v < dom_lo[d] && (dom_lo[d] = v)
                    v > dom_hi[d] && (dom_hi[d] = v)
                end
            end
        else
            for p in pts
                for d in 1:dims
                    v = Float64(p[d])
                    v < dom_lo[d] && (dom_lo[d] = v)
                    v > dom_hi[d] && (dom_hi[d] = v)
                end
            end
        end
    end
    total_n > 0 || throw(ArgumentError("Discretization produced 0 particles."))
    fluid_n > 0 || _allows_dry_inlet(spec) || throw(ArgumentError("Simulation requires at least one Fluid particle."))

    use_mdbc = BMode !== SM.NoMDBC && BMode !== SM.SalihBC
    ifield = _parse_initial_field(spec)
    sim_geometries = SG.SPHGeometry{dims, T}[]
    prescribed_motions = Any[]
    for (idx, reg) in enumerate(sampled)
        pts = reg.positions
        if patch !== nothing
            margin = patch.buffer_h * sim_kernel.h + (reg.type == SG.Fluid ? 0 : sim_kernel.H)
            pts = filter(p -> all(patch.lower .- margin .<= p) && all(p .<= patch.upper .+ margin), pts)
        end
        isempty(pts) && continue
        sd = shapes_specs[idx]
        gm = _get_int(sd, "groupMarker", idx)
        densities_f64 = _initial_densities(PG, pts, sd, reg.type == SG.Fluid, sim_constants_f64, fl_hi[end], density_settings)
        init_vels = nothing
        if reg.type == SG.Fluid && ifield.mode != "none"
            vels_f64, densities_f64 = _apply_initial_field(pts, densities_f64, sim_constants_f64, dims, ifield)
            init_vels = SVector{dims, T}.(vels_f64)
        end
        densities = T.(densities_f64)

        motion_obj = nothing
        if reg.type == SG.Moving
            md = get(sd, "motion", Dict{String, Any}())
            md isa AbstractDict || (md = Dict{String, Any}())
            mmode = lowercase(_get_str(md, "mode", "linear"))
            if mmode == "prescribed"
                push!(prescribed_motions, _build_prescribed_motion(root, md, gm, dims, sim_time, sim_constants_f64.g))
            else
                motion_obj = _linear_motion(root, md, dims, T, sim_time)
            end
        end

        floating_obj = nothing
        if reg.type == SG.Floating
            fd = get(sd, "floating", Dict{String, Any}())
            fd isa AbstractDict || (fd = Dict{String, Any}())
            floating_obj = _build_floating_details(root, fd, dims, T)
        end

        if use_mdbc && reg.type != SG.Fluid
            ghosts = _compute_region_ghosts(sd, geoms[idx], pts, dims, dx, fluid_geoms, dom_lo, dom_hi, fl_lo, fl_hi)
            gnormals = SVector{dims, T}.(ghosts .- pts)
            sa = StructArray((;
                Position = pts,
                Density = densities,
                GhostPoints = ghosts,
                GhostNormals = gnormals,
            ))
            push!(sim_geometries, SG.SPHGeometry{dims, T}(;
                Particles = sa,
                GroupMarker = gm,
                Type = reg.type,
                Motion = motion_obj,
                Floating = floating_obj,
            ))
        else
            if init_vels !== nothing
                sa = StructArray((;
                    Position = pts,
                    Velocity = init_vels,
                    Density = densities,
                ))
                push!(sim_geometries, SG.SPHGeometry{dims, T}(;
                    Particles = sa,
                    GroupMarker = gm,
                    Type = reg.type,
                    Motion = motion_obj,
                    Floating = floating_obj,
                ))
            else
                push!(sim_geometries, SG.SPHGeometry{dims, T}(pts;
                    Density = densities,
                    GroupMarker = gm,
                    Type = reg.type,
                    Motion = motion_obj,
                    Floating = floating_obj,
                ))
            end
        end
    end

    inlet = _builder_inlet(spec, dims, T, dx, sim_time, sim_kernel)
    sim_open = inlet === nothing ? nothing : inlet.flow
    if inlet !== nothing
        sim_geometries = root.inlet_geometry(sim_geometries, sim_open, sim_constants; inlet.seeds...)
        total_n = sum(g -> length(g.Particles.Position), sim_geometries)
    end
    req_save = strip(_get_str(spec, "saveLocation", ""))
    save_dir = isempty(req_save) ?
        joinpath(mktempdir(; prefix = "sph_builder_", cleanup = false), _sanitize_ident(sim_name, "Case")) :
        String(req_save)

    gpu_cfg = get(spec, "gpu", Dict{String, Any}())
    gpu_cfg isa AbstractDict || (gpu_cfg = Dict{String, Any}())
    raw_out = get(gpu_cfg, "outputVariables", ["Velocity", "Pressure", "Density", "Type", "GroupMarker"])
    out_vars = String[string(v) for v in raw_out]
    if !use_mdbc
        filter!(v -> v != "GhostPoints" && v != "GhostNormals", out_vars)
    end
    isempty(out_vars) && (out_vars = ["Velocity", "Pressure", "Type"])
    KMode = any(v -> v == "Kernel" || v == "KernelGradient", out_vars) ? SM.StoreKernelOutput : SM.NoKernelOutput

    sim_conservative_pressure = _build_conservative_pressure(root, spec)
    sim_meta = SM.SimulationMetaData{dims, T, SMode, KMode, BMode, SM.StoreLog}(
        SimulationName = sim_name,
        SaveLocation = save_dir,
        SimulationTime = sim_time,
        OutputTimes = out_times,
        OutputVariables = out_vars,
        VariableResolution = _builder_refinement(spec),
        Periodicity = _builder_periodicity(spec, dims, sim_kernel),
        TimeSteppingMode = sim_ts,
        GPUCellSubdivision = max(1, _get_int(gpu_cfg, "cellSubdivision", 1)),
        GPUXCellSubdivision = max(1, _get_int(gpu_cfg, "xCellSubdivision", 4)),
        GPURebuildSkin = max(0.0, _get_f64(gpu_cfg, "rebuildSkin", 0.0)),
        GPUUseGraph = _get_bool(gpu_cfg, "useGraph", true),
        GPUDoublePosition = _get_bool(gpu_cfg, "doublePosition", false),
        GPUOriginShift = _get_bool(gpu_cfg, "originShift", true),
        GPUCacheInteractionFields = _get_bool(gpu_cfg, "cacheInteractionFields", dims == 2 && sim_conservative_pressure !== nothing),
        GPUFuseCorrector = _get_bool(gpu_cfg, "fuseCorrector", false),
        GPUTensileInstabilityControl = _get_bool(gpu_cfg, "tensileInstabilityControl", false),
        GPUBoundaryForces = _get_bool(gpu_cfg, "boundaryForces", false),
        GPUTimestepDiagnosticsEvery = max(0, _get_int(gpu_cfg, "timestepDiagnosticsEvery", 0)),
        ExportSingleVTKHDF = _get_bool(gpu_cfg, "exportSingleVTKHDF", true),
        ExportGridCells = _get_bool(gpu_cfg, "exportGridCells", false),
        VisualizeInParaview = false,
        OpenLogFile = false,
    )

    joints = _builder_joints(spec, dims)
    sim_damping = _builder_damping(spec, dims).zones
    sim_divergence_cleaning = _build_divergence_cleaning(root, spec)
    sim_rigid = joints === nothing ? nothing : joints.dynamics
    sim_motion = isempty(prescribed_motions) ? nothing : root.PrescribedMotions.MotionSystem(prescribed_motions)

    return (;
        sim_name, save_dir, total_n,
        sim_geometries, sim_meta, sim_constants, sim_kernel,
        sim_visc, sim_dd, sim_ts, sim_meas, sim_motion, sim_rigid, sim_damping, sim_divergence_cleaning, sim_conservative_pressure, sim_dual_gpu, sim_open,
    )
end

const SWEEP_ROOT = normpath(joinpath(@__DIR__, "..", "output", "sweeps"))

# Browser paths use zero-based array indices. Resolve only existing case fields.
function _sweep_target(spec, path)
    node = spec
    for (i, part) in enumerate(path)
        if node isa AbstractDict
            part in ("sweep", "saveLocation", "simulationName", "exportSingleVTKHDF", "id", "name", "path", "wcsphTimeStepping") &&
                throw(ArgumentError("Reserved sweep field: $part"))
            haskey(node, part) || throw(ArgumentError("Missing sweep field: $part"))
            index = part
        elseif node isa AbstractVector
            n = tryparse(Int, part)
            n !== nothing && 0 <= n < length(node) || throw(ArgumentError("Invalid sweep index: $part"))
            index = n + 1
        else
            throw(ArgumentError("Invalid sweep path"))
        end
        i == length(path) && return node, index
        node = node[index]
    end
    throw(ArgumentError("Empty sweep path"))
end

function _check_sweep_values(key, path, current, values)
    if current isa Bool
        all(x -> x isa Bool, values) || throw(ArgumentError("Use true or false for $key"))
    elseif current isa AbstractString
        all(x -> x isa AbstractString && !isempty(strip(x)), values) ||
            throw(ArgumentError("Enter nonempty text values for $key"))
    elseif current isa Real || current === nothing
        all(x -> x isa Real && !(x isa Bool) && isfinite(x), values) ||
            throw(ArgumentError("Enter finite numbers for $key"))
        field = last(path)
        if field in ("dimensions", "segments", "n", "sides", "groupMarker", "iterations", "maxiter", "maxIter",
                     "pcg_check_every", "pcgCheckEvery", "cellSubdivision", "xCellSubdivision", "timestepDiagnosticsEvery")
            all(isinteger, values) || throw(ArgumentError("Enter whole numbers for $key"))
        end
        if field in ("dx", "CFL", "c0", "rho0", "simulationTime", "outputTimes", "cellSubdivision", "xCellSubdivision", "h", "hFactor",
                     "reynolds", "characteristicVelocity", "characteristicLength")
            all(>(0), values) || throw(ArgumentError("Enter positive values for $key"))
        elseif field in ("alpha", "nu0", "g", "deltaPhi", "iterations", "timestepDiagnosticsEvery")
            all(>=(0), values) || throw(ArgumentError("Enter nonnegative values for $key"))
        end
        field == "dimensions" && !all(x -> x in (2, 3), values) && throw(ArgumentError("Dimensions must be 2 or 3"))
    else
        throw(ArgumentError("Select an individual field within $key"))
    end
end

function _sweep_axis(spec, sweep)
    sweep isa AbstractDict || throw(ArgumentError("Invalid parameter row"))
    key = get(sweep, "parameter", "")
    values = get(sweep, "values", nothing)
    values isa AbstractVector && length(values) >= 2 || throw(ArgumentError("Enter at least two values"))
    key isa AbstractString && !isempty(key) || throw(ArgumentError("Select a sweep parameter"))
    # Keep accepting the short names from existing browser clients.
    full_key = key in ("alpha", "nu0", "reynolds") ? "viscosity.$key" :
               key in ("CFL", "c0", "rho0", "g", "deltaPhi") ? "constants.$key" : key
    path = split(full_key, '.')
    node, index = _sweep_target(spec, path)
    _check_sweep_values(key, path, node[index], values)
    visc_dict = get(spec, "viscosity", Dict())
    model = get(visc_dict, "type", "ArtificialViscosity")
    nu0_mode = lowercase(string(get(visc_dict, "nu0Mode", "nu0")))
    full_key in ("viscosity.alpha", "viscosity.boundaryFactor") && model != "ArtificialViscosity" && throw(ArgumentError("Select ArtificialViscosity under Physics"))
    full_key == "viscosity.nu0" && !(model in ("Laminar", "LaminarSPS")) && throw(ArgumentError("Select Laminar or LaminarSPS under Physics for ν₀"))
    full_key == "viscosity.nu0" && nu0_mode == "reynolds" && throw(ArgumentError("Select Direct (ν₀) viscosity mode under Physics to sweep ν₀"))
    full_key in ("viscosity.reynolds", "viscosity.characteristicVelocity", "viscosity.characteristicLength") && !(model in ("Laminar", "LaminarSPS")) && throw(ArgumentError("Select Laminar or LaminarSPS under Physics for Reynolds number"))
    full_key in ("viscosity.reynolds", "viscosity.characteristicVelocity", "viscosity.characteristicLength") && nu0_mode != "reynolds" && throw(ArgumentError("Select Reynolds (Re) viscosity mode under Physics to sweep Reynolds parameters"))
    full_key in ("viscosity.smagorinsky", "viscosity.blin") && model != "LaminarSPS" && throw(ArgumentError("Select LaminarSPS under Physics"))
    return (; key, full_key, path, values)
end

function _sweep_plan(spec, sweep; root = SWEEP_ROOT)
    rows = get(sweep, "parameters", [sweep])
    rows isa AbstractVector && !isempty(rows) || throw(ArgumentError("Select at least one parameter"))
    axes = [_sweep_axis(spec, row) for row in rows]
    fields = [axis.full_key for axis in axes]
    allunique(fields) || throw(ArgumentError("Select each parameter only once"))
    count = 1
    for axis in axes
        count = Base.checked_mul(count, length(axis.values))
    end
    name = _sanitize_ident(_get_str(spec, "simulationName", "Case"), "Case")
    all_gpus = _get_bool(sweep, "allGPUs", false)
    all_gpus && ("gpu.dualGPU" in fields || _get_bool(get(spec, "gpu", Dict()), "dualGPU", false)) &&
        throw(ArgumentError("Disable Dual-GPU under GPU to distribute separate runs across devices."))
    cuda = _sph_root().CUDA
    devices = all_gpus && cuda.functional() ? collect(cuda.devices()) : []
    all_gpus && isempty(devices) && throw(ArgumentError("No visible CUDA devices"))
    tag = length(axes) == 1 ? _sanitize_ident(first(axes).key, "field") : "$(count)runs"
    dir = mktempdir(mkpath(root); prefix = "sweep-$(name)-$(tag)-", cleanup = false)
    return (; axes, count, name, dir, devices)
end

# Decode one combination on demand, with the last parameter varying fastest.
function _sweep_values(plan, i)
    ordinal = i - 1
    values = Vector{Any}(undef, length(plan.axes))
    for j in reverse(eachindex(plan.axes))
        choices = plan.axes[j].values
        ordinal, offset = divrem(ordinal, length(choices))
        values[j] = choices[offset + 1]
    end
    return values
end

function _sweep_case(spec, plan, i)
    variant = deepcopy(spec)
    for (axis, value) in zip(plan.axes, _sweep_values(plan, i))
        group, index = _sweep_target(variant, axis.path)
        group[index] = value
    end
    variant["simulationName"] = plan.name
    variant["saveLocation"] = joinpath(plan.dir, "run-$i")
    get!(variant, "gpu", Dict{String,Any}())["exportSingleVTKHDF"] = true
    return variant
end

function _saved_sweeps(root = SWEEP_ROOT)
    isdir(root) || return String[]
    dirs = filter(d -> startswith(d, "sweep-") && isfile(joinpath(root, d, "sweep.json")), readdir(root))
    return sort!(dirs; by = d -> mtime(joinpath(root, d, "sweep.json")), rev = true)
end

function _saved_sweep_dir(root, folder)
    folder isa AbstractString || throw(ArgumentError("Invalid sweep name"))
    folder in _saved_sweeps(root) || throw(ArgumentError("Unknown sweep"))
    dir = joinpath(realpath(root), folder)
    !islink(dir) && realpath(dir) == dir || throw(ArgumentError("Invalid sweep directory"))
    return dir
end

function _delete_saved_sweep!(viewer, folder; root = SWEEP_ROOT)
    state = BUILDER_RUN_STATE
    lock(state.lock) do
        dir = _saved_sweep_dir(root, folder)
        if state.running[] && isdir(state.saveLocation) && realpath(state.saveLocation) == dir
            throw(ArgumentError("Wait for this sweep to finish or cancel it first."))
        end
        for (base, dirs, files) in walkdir(dir)
            for name in Iterators.flatten((dirs, files))
                path = joinpath(base, name)
                !islink(path) && realpath(path) == path || throw(ArgumentError("Cannot delete linked sweep data"))
                if base == dir && name != "sweep.json" && !(isdir(path) && occursin(r"^run-[0-9]+$", name))
                    throw(ArgumentError("Unexpected item in sweep directory"))
                end
            end
        end
        lock(viewer.vtkhdf_lock) do
            for (id, session) in collect(viewer.vtkhdf_sessions)
                path = session.filepath
                isfile(path) && dirname(dirname(realpath(path))) == dir || continue
                parentmodule(@__MODULE__)._close_vtkhdf_session!(session)
                delete!(viewer.vtkhdf_sessions, id)
            end
            rm(dir; recursive = true)
        end
    end
    return nothing
end

function _open_saved_sweep(viewer, folder; root = SWEEP_ROOT)
    pm = parentmodule(@__MODULE__)
    dir = _saved_sweep_dir(root, folder)
    entries = parse_json(read(joinpath(dir, "sweep.json"), String))
    return map(entries) do entry
        path = realpath(joinpath(dir, entry["file"]))
        dirname(dirname(path)) == dir && endswith(path, ".vtkhdf") || throw(ArgumentError("Invalid sweep output"))
        lock(viewer.vtkhdf_lock) do
            for session in values(viewer.vtkhdf_sessions)
                session.filepath == path && session.filename == entry["label"] && return session.id
            end
            pm.open_vtkhdf_session!(viewer, path; display_name = entry["label"]).id
        end
    end
end

function _run_sweep(viewer, spec, plan, built)
    state = BUILDER_RUN_STATE
    cuda = _sph_root().CUDA
    count = plan.count
    workers = clamp(length(plan.devices), 1, count)
    next = Threads.Atomic{Int}(workers + 1)
    entries = Dict{Int, NamedTuple}()
    function work(worker)
        task_local_storage(:sph_builder_cancel, state.cancel_requested)
        # Only one stream owns the browser's live frame and measurement buffers.
        live = worker == 1 ? viewer : nothing
        i = worker
        while i <= count && !state.cancel_requested[]
            current = i == 1 ? built : _build_simulation_objects(_sweep_case(spec, plan, i))
            settings = [(; parameter = axis.key, value) for (axis, value) in zip(plan.axes, _sweep_values(plan, i))]
            label = join(("$(s.parameter) = $(s.value)" for s in settings), " · ")
            gpu = Int(cuda.deviceid(cuda.device()))
            lock(state.lock) do
                state.simulationName = workers == 1 ? "$i/$count · $label" : "$workers GPUs · $(length(entries))/$count complete"
                state.particleCount = current.total_n
                state.saveLocation = plan.dir
            end
            state.cancel_requested[] && break
            _run_one_case(live, current) && break
            file = joinpath(current.save_dir, current.sim_name * ".vtkhdf")
            isfile(file) || error("Missing output for $label")
            lock(state.lock) do
                entries[i] = (; label, settings, file = relpath(file, plan.dir), gpu)
                ordered = [entries[j] for j in sort!(collect(keys(entries)))]
                write(joinpath(plan.dir, "sweep.json"), _encode_json(ordered))
                workers > 1 && (state.simulationName = "$workers GPUs · $(length(entries))/$count complete")
            end
            i = Threads.atomic_add!(next, 1)
        end
    end
    if workers == 1
        work(1)
    else
        @sync for worker in 1:workers
            Threads.@spawn try
                cuda.device!(plan.devices[worker]) do
                    work(worker)
                end
            catch
                state.cancel_requested[] = true
                if viewer !== nothing
                    lock(viewer.pause_cond) do
                        notify(viewer.pause_cond; all = true)
                    end
                end
                rethrow()
            end
        end
    end
    return length(entries) < count
end

function _run_one_case(viewer, built)
    root = _sph_root()
    SL = root.SimulationLoggerConfiguration
    PP = root.PreProcess
    AF = root.AuxiliaryFunctions
    CL = root.SPHCellList
    sim_logger = nothing
    try
        mkpath(built.save_dir)
        AF.CleanUpSimulationFolder(built.save_dir)
        sim_logger = SL.SimulationLogger(built.save_dir)
        sim_particles = PP.AllocateDataStructures(built.sim_geometries, built.sim_meta)
        kwargs = Dict{Symbol, Any}(
            :SimGeometry => built.sim_geometries,
            :SimMetaData => built.sim_meta,
            :SimConstants => built.sim_constants,
            :SimLogger => sim_logger,
            :SimParticles => sim_particles,
            :SimKernel => built.sim_kernel,
            :SimViscosity => built.sim_visc,
            :SimDensityDiffusion => built.sim_dd,
            :SimTimeStepping => built.sim_ts,
            :SimDualGPU => built.sim_dual_gpu,
            :SimOpenBoundaries => built.sim_open,
            :SimLiveViewer => viewer,
        )
        if built.sim_meas !== nothing
            kwargs[:SimMeasurements] = built.sim_meas
        end
        if built.sim_motion !== nothing
            kwargs[:SimMotion] = built.sim_motion
        end
        built.sim_damping === nothing || (kwargs[:SimDamping] = built.sim_damping)
        built.sim_divergence_cleaning === nothing || (kwargs[:SimDivergenceCleaning] = built.sim_divergence_cleaning)
        built.sim_conservative_pressure === nothing || (kwargs[:SimConservativePressure] = built.sim_conservative_pressure)
        built.sim_rigid === nothing || (kwargs[:SimRigidBodyDynamics] = built.sim_rigid)
        result = CL.RunSimulation(; kwargs...)
        return result.termination_reason === :cancelled
    finally
        sim_logger !== nothing && isopen(sim_logger.LoggerIo) && close(sim_logger.LoggerIo)
    end
end

"""
    run_builder_case!(viewer, spec::Dict)

Validate and build the SPH case from `spec` in memory and launch
`RunSimulation(...; SimLiveViewer = viewer)` asynchronously on the GPU.
Guarded against concurrent runs by `BUILDER_RUN_STATE`.
"""
function run_builder_case!(viewer, spec::AbstractDict; sweep_root = SWEEP_ROOT)
    root = _sph_root()
    setup_json = viewer === nothing ? nothing : _encode_json(spec)
    plan = haskey(spec, "sweep") ? _sweep_plan(spec, spec["sweep"]; root = sweep_root) : nothing
    built = _build_simulation_objects(plan === nothing ? spec : _sweep_case(spec, plan, 1))
    if built.sim_dual_gpu !== nothing &&
            !built.sim_dual_gpu.fallback_single_gpu &&
            !built.sim_dual_gpu.virtual_single_gpu &&
            !(root.CUDA.functional() && length(root.CUDA.devices()) >= 2)
        throw(ArgumentError("Dual-GPU mode requires two visible CUDA devices. Disable Dual-GPU mode or use \"auto\" to run on one GPU."))
    end

    run_id = lock(BUILDER_RUN_STATE.lock) do
        if BUILDER_RUN_STATE.running[]
            throw(ArgumentError("A simulation ('$(BUILDER_RUN_STATE.simulationName)') is already running. Wait for it to finish before launching another."))
        end
        if viewer !== nothing
            lock(viewer.msg_lock) do
                viewer.builder_setup_json = setup_json
            end
        end
        BUILDER_RUN_STATE.running[] = true
        BUILDER_RUN_STATE.cancel_requested[] = false
        BUILDER_RUN_STATE.cancelled = false
        BUILDER_RUN_STATE.viewer = viewer
        BUILDER_RUN_STATE.simulationName = built.sim_name
        BUILDER_RUN_STATE.lastError = nothing
        BUILDER_RUN_STATE.saveLocation = built.save_dir
        BUILDER_RUN_STATE.startedAt = string(Dates.now())
        BUILDER_RUN_STATE.particleCount = built.total_n
        BUILDER_RUN_STATE.run_id += 1
    end

    t = Threads.@spawn begin
        cancelled = false
        try
            task_local_storage(:sph_builder_cancel, BUILDER_RUN_STATE.cancel_requested)
            if plan === nothing
                cancelled = _run_one_case(viewer, built)
            else
                cancelled = _run_sweep(viewer, spec, plan, built)
            end
        catch err
            msg = sprint(showerror, err)
            @error "CaseBuilder live simulation failed" simulation = built.sim_name exception = (err, catch_backtrace())
            lock(BUILDER_RUN_STATE.lock) do
                BUILDER_RUN_STATE.lastError = msg
            end
        finally
            lock(BUILDER_RUN_STATE.lock) do
                BUILDER_RUN_STATE.running[] = false
                BUILDER_RUN_STATE.cancelled = cancelled
                BUILDER_RUN_STATE.viewer = nothing
            end
        end
    end

    lock(BUILDER_RUN_STATE.lock) do
        BUILDER_RUN_STATE.run_id == run_id && (BUILDER_RUN_STATE.task = t)
    end

    pm = parentmodule(@__MODULE__)
    viewer_url = (viewer !== nothing && isdefined(pm, :live_viewer_url)) ? pm.live_viewer_url(viewer) : "/"
    return Dict{String, Any}(
        "started" => true,
        "runId" => run_id,
        "simulationName" => built.sim_name,
        "particleCount" => built.total_n,
        "saveLocation" => built.save_dir,
        "viewerUrl" => viewer_url,
    )
end

