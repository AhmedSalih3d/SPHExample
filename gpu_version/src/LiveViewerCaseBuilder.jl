# Interactive GUI Case Builder backend for SPHExampleGPU LiveViewer.
#
# Designed to be `include`d inside `module LiveViewerModule` (or loaded
# standalone in tests). Avoids top-level `using ..ParticleGenerator` and
# `using ..SPHCellList` so load order inside `SPHExampleGPU.jl` never fails.

module CaseBuilder

Base.Experimental.@optlevel 1

using Base64
using SHA
using Sockets
using Printf
using Dates
using LinearAlgebra: dot, norm
using StaticArrays
using StructArrays
using Meshes

export parse_json,
       build_shape_from_spec,
       discretize_builder_case,
       generate_case_script,
       run_builder_case!,
       builder_templates,
       handle_builder_request!,
       BUILDER_RUN_STATE

const MAX_PREVIEW_LATTICE_NODES = 2_000_000
const MAX_PREVIEW_PARTICLES     = 80_000
const MAX_PREVIEW_GHOSTS        = 5_000

# ------------------------------------------------------------------------------
# Runtime parent-module resolution (load-order safe)
# ------------------------------------------------------------------------------
function _sph_root()
    m = @__MODULE__
    for _ in 1:5
        if isdefined(m, :PolygonDrawing) && isdefined(m, :ParticleGenerator) && isdefined(m, :SPHCellList)
            return m
        end
        p = parentmodule(m)
        p === m && break
        m = p
    end
    if isdefined(Main, :SPHExampleGPU)
        return Main.SPHExampleGPU
    end
    error("SPHExampleGPU module could not be resolved from CaseBuilder")
end

function _encode_json(x)::String
    pm = parentmodule(@__MODULE__)
    if isdefined(pm, :to_json)
        return pm.to_json(x)
    end
    return _fallback_to_json(x)
end

function _fallback_json_escape(io::IO, s::AbstractString)
    write(io, '"')
    for c in s
        if c == '"'
            write(io, "\\\"")
        elseif c == '\\'
            write(io, "\\\\")
        elseif c == '\n'
            write(io, "\\n")
        elseif c == '\r'
            write(io, "\\r")
        elseif c == '\t'
            write(io, "\\t")
        elseif codepoint(c) < 0x20
            @printf(io, "\\u%04x", UInt32(codepoint(c)))
        else
            write(io, c)
        end
    end
    write(io, '"')
    return nothing
end

function _fallback_write_json(io::IO, x)
    if x === nothing
        write(io, "null")
    elseif x isa Bool
        write(io, x ? "true" : "false")
    elseif x isa Integer
        print(io, x)
    elseif x isa AbstractFloat
        isfinite(x) ? print(io, x) : write(io, "null")
    elseif x isa AbstractString
        _fallback_json_escape(io, x)
    elseif x isa Symbol
        _fallback_json_escape(io, String(x))
    elseif x isa Enum
        _fallback_json_escape(io, string(x))
    elseif x isa Union{AbstractVector, Tuple}
        write(io, '[')
        first_item = true
        for item in x
            first_item || write(io, ',')
            first_item = false
            _fallback_write_json(io, item)
        end
        write(io, ']')
    elseif x isa NamedTuple
        write(io, '{')
        first_item = true
        for (k, v) in pairs(x)
            first_item || write(io, ',')
            first_item = false
            _fallback_json_escape(io, String(k))
            write(io, ':')
            _fallback_write_json(io, v)
        end
        write(io, '}')
    elseif x isa AbstractDict
        write(io, '{')
        first_item = true
        for (k, v) in x
            first_item || write(io, ',')
            first_item = false
            _fallback_json_escape(io, string(k))
            write(io, ':')
            _fallback_write_json(io, v)
        end
        write(io, '}')
    else
        _fallback_json_escape(io, string(x))
    end
    return nothing
end

function _fallback_to_json(x)::String
    io = IOBuffer()
    _fallback_write_json(io, x)
    return String(take!(io))
end

# ------------------------------------------------------------------------------
# 1. Zero-dependency recursive descent JSON parser
# ------------------------------------------------------------------------------
mutable struct _JsonParser
    bytes::Vector{UInt8}
    pos::Int
    len::Int
end

_JsonParser(s::AbstractString) = (b = Vector{UInt8}(codeunits(String(s))); _JsonParser(b, 1, length(b)))

@inline function _skip_ws!(p::_JsonParser)
    b = p.bytes
    n = p.len
    i = p.pos
    @inbounds while i <= n
        c = b[i]
        if c == 0x20 || c == 0x09 || c == 0x0a || c == 0x0d
            i += 1
        else
            break
        end
    end
    p.pos = i
    return nothing
end

function _parse_hex4(p::_JsonParser)::UInt32
    p.pos + 3 <= p.len || throw(ArgumentError("Truncated \\uXXXX escape at byte $(p.pos)"))
    val = UInt32(0)
    @inbounds for k in 0:3
        c = p.bytes[p.pos + k]
        d = if 0x30 <= c <= 0x39
            UInt32(c - 0x30)
        elseif 0x41 <= c <= 0x46
            UInt32(c - 0x41 + 10)
        elseif 0x61 <= c <= 0x66
            UInt32(c - 0x61 + 10)
        else
            throw(ArgumentError("Invalid hex digit in \\u escape at byte $(p.pos + k)"))
        end
        val = (val << 4) | d
    end
    p.pos += 4
    return val
end

function _parse_string!(p::_JsonParser)::String
    p.pos <= p.len && p.bytes[p.pos] == 0x22 ||
        throw(ArgumentError("Expected '\"' at byte $(p.pos)"))
    p.pos += 1
    io = IOBuffer()
    b = p.bytes
    n = p.len
    while p.pos <= n
        c = @inbounds b[p.pos]
        if c == 0x22 # '"'
            p.pos += 1
            return String(take!(io))
        elseif c == 0x5c # '\\'
            p.pos += 1
            p.pos <= n || throw(ArgumentError("Unterminated escape sequence"))
            esc = @inbounds b[p.pos]
            p.pos += 1
            if esc == 0x22
                write(io, '"')
            elseif esc == 0x5c
                write(io, '\\')
            elseif esc == 0x2f
                write(io, '/')
            elseif esc == 0x62
                write(io, '\b')
            elseif esc == 0x66
                write(io, '\f')
            elseif esc == 0x6e
                write(io, '\n')
            elseif esc == 0x72
                write(io, '\r')
            elseif esc == 0x74
                write(io, '\t')
            elseif esc == 0x75
                u1 = _parse_hex4(p)
                if 0xd800 <= u1 <= 0xdbff
                    # UTF-16 surrogate pair
                    if p.pos + 1 <= n && b[p.pos] == 0x5c && b[p.pos + 1] == 0x75
                        p.pos += 2
                        u2 = _parse_hex4(p)
                        (0xdc00 <= u2 <= 0xdfff) || throw(ArgumentError("Invalid low surrogate in \\u escape"))
                        cp = 0x10000 + ((u1 - 0xd800) << 10) + (u2 - 0xdc00)
                        print(io, Char(cp))
                    else
                        throw(ArgumentError("Missing low surrogate after high surrogate"))
                    end
                else
                    print(io, Char(u1))
                end
            else
                throw(ArgumentError("Invalid escape character '\\$(Char(esc))' at byte $(p.pos - 1)"))
            end
        elseif c < 0x20
            throw(ArgumentError("Unescaped control character in JSON string at byte $(p.pos)"))
        else
            write(io, c)
            p.pos += 1
        end
    end
    throw(ArgumentError("Unterminated JSON string"))
end

function _parse_number!(p::_JsonParser)
    start = p.pos
    b = p.bytes
    n = p.len
    is_float = false
    if p.pos <= n && b[p.pos] == 0x2d # '-'
        p.pos += 1
    end
    p.pos <= n || throw(ArgumentError("Unexpected end of number"))
    if b[p.pos] == 0x30 # '0'
        p.pos += 1
        if p.pos <= n && (0x30 <= b[p.pos] <= 0x39)
            throw(ArgumentError("Leading zeros not allowed in JSON number at byte $start"))
        end
    elseif 0x31 <= b[p.pos] <= 0x39
        p.pos += 1
        while p.pos <= n && (0x30 <= b[p.pos] <= 0x39)
            p.pos += 1
        end
    else
        throw(ArgumentError("Invalid JSON number at byte $start"))
    end
    if p.pos <= n && b[p.pos] == 0x2e # '.'
        is_float = true
        p.pos += 1
        (p.pos <= n && 0x30 <= b[p.pos] <= 0x39) || throw(ArgumentError("Expected digit after '.' at byte $(p.pos)"))
        while p.pos <= n && (0x30 <= b[p.pos] <= 0x39)
            p.pos += 1
        end
    end
    if p.pos <= n && (b[p.pos] == 0x65 || b[p.pos] == 0x45) # 'e' or 'E'
        is_float = true
        p.pos += 1
        if p.pos <= n && (b[p.pos] == 0x2b || b[p.pos] == 0x2d)
            p.pos += 1
        end
        (p.pos <= n && 0x30 <= b[p.pos] <= 0x39) || throw(ArgumentError("Expected exponent digits at byte $(p.pos)"))
        while p.pos <= n && (0x30 <= b[p.pos] <= 0x39)
            p.pos += 1
        end
    end
    num_str = String(@view b[start:(p.pos - 1)])
    if !is_float
        v = tryparse(Int64, num_str)
        v !== nothing && return v
    end
    f = tryparse(Float64, num_str)
    f !== nothing || throw(ArgumentError("Failed to parse JSON number: $num_str"))
    return f
end

function _parse_array!(p::_JsonParser)::Vector{Any}
    p.pos += 1 # skip '['
    arr = Any[]
    _skip_ws!(p)
    if p.pos <= p.len && p.bytes[p.pos] == 0x5d # ']'
        p.pos += 1
        return arr
    end
    while true
        push!(arr, _parse_value!(p))
        _skip_ws!(p)
        p.pos <= p.len || throw(ArgumentError("Unterminated JSON array"))
        c = p.bytes[p.pos]
        if c == 0x2c # ','
            p.pos += 1
        elseif c == 0x5d # ']'
            p.pos += 1
            return arr
        else
            throw(ArgumentError("Expected ',' or ']' in JSON array at byte $(p.pos)"))
        end
    end
end

function _parse_object!(p::_JsonParser)::Dict{String, Any}
    p.pos += 1 # skip '{'
    obj = Dict{String, Any}()
    _skip_ws!(p)
    if p.pos <= p.len && p.bytes[p.pos] == 0x7d # '}'
        p.pos += 1
        return obj
    end
    while true
        _skip_ws!(p)
        key = _parse_string!(p)
        _skip_ws!(p)
        (p.pos <= p.len && p.bytes[p.pos] == 0x3a) || throw(ArgumentError("Expected ':' after object key at byte $(p.pos)"))
        p.pos += 1
        obj[key] = _parse_value!(p)
        _skip_ws!(p)
        p.pos <= p.len || throw(ArgumentError("Unterminated JSON object"))
        c = p.bytes[p.pos]
        if c == 0x2c # ','
            p.pos += 1
        elseif c == 0x7d # '}'
            p.pos += 1
            return obj
        else
            throw(ArgumentError("Expected ',' or '}' in JSON object at byte $(p.pos)"))
        end
    end
end

function _match_literal!(p::_JsonParser, lit::String)::Bool
    m = ncodeunits(lit)
    p.pos + m - 1 <= p.len || return false
    @inbounds for k in 1:m
        p.bytes[p.pos + k - 1] == codeunit(lit, k) || return false
    end
    p.pos += m
    return true
end

function _parse_value!(p::_JsonParser)
    _skip_ws!(p)
    p.pos <= p.len || throw(ArgumentError("Unexpected end of JSON input"))
    c = @inbounds p.bytes[p.pos]
    if c == 0x7b # '{'
        return _parse_object!(p)
    elseif c == 0x5b # '['
        return _parse_array!(p)
    elseif c == 0x22 # '"'
        return _parse_string!(p)
    elseif c == 0x74 # 't'
        _match_literal!(p, "true") && return true
        throw(ArgumentError("Invalid literal at byte $(p.pos)"))
    elseif c == 0x66 # 'f'
        _match_literal!(p, "false") && return false
        throw(ArgumentError("Invalid literal at byte $(p.pos)"))
    elseif c == 0x6e # 'n'
        _match_literal!(p, "null") && return nothing
        throw(ArgumentError("Invalid literal at byte $(p.pos)"))
    elseif c == 0x2d || (0x30 <= c <= 0x39)
        return _parse_number!(p)
    else
        throw(ArgumentError("Unexpected character '$(Char(c))' at byte $(p.pos)"))
    end
end

"""
    parse_json(str::AbstractString)

Zero-dependency RFC 8259 JSON parser returning `Dict{String, Any}`,
`Vector{Any}`, `String`, `Int64`, `Float64`, `Bool`, or `nothing`.
"""
function parse_json(str::AbstractString)
    p = _JsonParser(str)
    val = _parse_value!(p)
    _skip_ws!(p)
    p.pos == p.len + 1 || throw(ArgumentError("Unexpected trailing content at byte $(p.pos)"))
    return val
end

# ------------------------------------------------------------------------------
# Spec extraction helpers
# ------------------------------------------------------------------------------
_f64(x, default::Float64 = 0.0)::Float64 = x === nothing ? default : Float64(x)
_int(x, default::Int = 0)::Int = x === nothing ? default : round(Int, Float64(x))
_bool(x, default::Bool = false)::Bool = x === nothing ? default : Bool(x)
_str(x, default::String = "")::String = x === nothing ? default : String(x)

function _get_f64(d::AbstractDict, key::String, default::Float64)::Float64
    v = get(d, key, nothing)
    v === nothing && return default
    val = Float64(v)
    isfinite(val) || throw(ArgumentError("Field '$key' must be finite, got $v"))
    return val
end

function _get_int(d::AbstractDict, key::String, default::Int)::Int
    v = get(d, key, nothing)
    v === nothing && return default
    return round(Int, Float64(v))
end

function _get_bool(d::AbstractDict, key::String, default::Bool)::Bool
    v = get(d, key, nothing)
    v === nothing && return default
    return Bool(v)
end

function _get_str(d::AbstractDict, key::String, default::String)::String
    v = get(d, key, nothing)
    v === nothing && return default
    return String(v)
end

function _parse_point2(pt)
    length(pt) >= 2 || throw(ArgumentError("Expected 2D point [x, y], got $(repr(pt))"))
    x, y = Float64(pt[1]), Float64(pt[2])
    (isfinite(x) && isfinite(y)) || throw(ArgumentError("Point coordinates must be finite"))
    return (x, y)
end

function _parse_particle_type(root, s::AbstractString)
    SG = root.SimulationGeometry
    low = lowercase(strip(s))
    low == "fluid"    && return SG.Fluid
    low == "fixed"    && return SG.Fixed
    low == "moving"   && return SG.Moving
    low == "floating" && return SG.Floating
    throw(ArgumentError("Unsupported particle type '$s' (expected Fixed, Fluid, Moving, or Floating)"))
end

function _resolve_boundary_mode(root, name::AbstractString)
    SM = root.SimulationMetaDataConfiguration
    s = strip(name)
    s == "NoMDBC"                    && return SM.NoMDBC
    s == "SimpleMDBC"                && return SM.SimpleMDBC
    s == "UpdatedMDBC"               && return SM.UpdatedMDBC
    s == "UpdatedMDBCNoPenetration"  && return SM.UpdatedMDBCNoPenetration
    s == "FreeSlipMDBC"              && return SM.FreeSlipMDBC
    s == "FreeSlipMDBCNoPenetration" && return SM.FreeSlipMDBCNoPenetration
    s == "SalihBC"                   && return SM.SalihBC
    s == "DBCPlus"                   && return SM.DBCPlus
    s == "DBCPlusImpedance"          && return SM.DBCPlusImpedance
    s == "UpdatedMDBCWithImpedance"  && return SM.UpdatedMDBCWithImpedance
    throw(ArgumentError("Unsupported boundary mode '$name'"))
end

function _resolve_shifting_mode(root, name::AbstractString)
    SM = root.SimulationMetaDataConfiguration
    s = strip(name)
    s == "NoShifting"                 && return SM.NoShifting
    s == "PlanarShifting"             && return SM.PlanarShifting
    s == "ConsistentShifting"         && return SM.ConsistentShifting
    s == "ConsistentShiftingRicciALE" && return typeof(SM.ConsistentShifting(0.5; strength = 0.75, repulsion = 0.0, free_surface = true, corrected_pressure = true, ale = :ricci))
    s == "ConsistentShiftingRicci"    && return typeof(SM.ConsistentShifting(0.5; strength = 0.75, repulsion = 0.0, free_surface = true, corrected_pressure = true, ale = false))
    throw(ArgumentError("Unsupported shifting mode '$name'"))
end

function _shifting_mode_code(name::AbstractString)
    s = strip(name)
    s == "ConsistentShiftingRicciALE" && return "typeof(ConsistentShifting(0.5; strength = 0.75, repulsion = 0.0, free_surface = true, corrected_pressure = true, ale = :ricci))"
    s == "ConsistentShiftingRicci"    && return "typeof(ConsistentShifting(0.5; strength = 0.75, repulsion = 0.0, free_surface = true, corrected_pressure = true, ale = false))"
    return s
end

function _build_divergence_cleaning(root, spec::AbstractDict)
    dc = get(spec, "divergenceCleaning", nothing)
    dc isa AbstractDict || return nothing
    _get_bool(dc, "enabled", false) || return nothing
    kappa = _get_f64(dc, "kappa", 20.0)
    courant = _get_f64(dc, "courant", 0.2)
    grad_str = lowercase(strip(_get_str(dc, "gradient", "symmetric")))
    grad = grad_str == "symmetric" ? :symmetric : grad_str == "difference" ? :difference :
        throw(ArgumentError("Unsupported divergenceCleaning gradient '$grad_str' (expected symmetric or difference)"))
    return root.GPUDivergenceCleaning.DivergenceCleaning(; kappa = kappa, courant = courant, gradient = grad)
end

function _divergence_cleaning_code(spec::AbstractDict)
    dc = get(spec, "divergenceCleaning", nothing)
    dc isa AbstractDict || return nothing
    _get_bool(dc, "enabled", false) || return nothing
    kappa = _get_f64(dc, "kappa", 20.0)
    courant = _get_f64(dc, "courant", 0.2)
    grad_str = lowercase(strip(_get_str(dc, "gradient", "symmetric")))
    grad_str in ("symmetric", "difference") ||
        throw(ArgumentError("Unsupported divergenceCleaning gradient '$grad_str' (expected symmetric or difference)"))
    return "DivergenceCleaning(; kappa = $(_fmt_num(kappa)), courant = $(_fmt_num(courant)), gradient = :$(grad_str))"
end

function _cp_get(cp::AbstractDict, camel::AbstractString, snake::AbstractString, default)
    haskey(cp, camel) && return cp[camel]
    haskey(cp, snake) && return cp[snake]
    return default
end

function _cp_parse_fields(cp::AbstractDict)
    iters = max(0, round(Int, Float64(_cp_get(cp, "iterations", "iterations", 4))))
    solve_every = max(1, round(Int, Float64(_cp_get(cp, "solveEvery", "solve_every", 1))))
    fs = max(0.0, Float64(_cp_get(cp, "freeSurfaceThreshold", "free_surface_threshold", 0.85)))
    beta = Float64(_cp_get(cp, "maxCorrectionRatio", "max_correction_ratio", 0.5))
    apply_rho = Bool(_cp_get(cp, "applyToDensity", "apply_to_density", true))
    bulk = max(0.0, Float64(_cp_get(cp, "bulkViscosity", "bulk_viscosity", 0.0)))
    shift_p = max(0.0, Float64(_cp_get(cp, "shiftingPressure", "shifting_pressure", 0.0)))
    shift_coeff = max(0.0, Float64(_cp_get(cp, "shiftingPressureCoeff", "shifting_pressure_coeff", 0.0)))
    shift_flow = max(0.0, Float64(_cp_get(cp, "shiftingFlowCoeff", "shifting_flow_coeff", 0.0)))
    shift_mode = Symbol(lowercase(strip(string(_cp_get(cp, "shiftingMode", "shifting_mode", "wall_tangential")))))
    reg = max(0.0, Float64(_cp_get(cp, "regularization", "regularization", 0.0)))
    reg_r = Float64(_cp_get(cp, "regularizationRadius", "regularization_radius", 1.05))
    reg_damp = max(0.0, Float64(_cp_get(cp, "regularizationDamping", "regularization_damping", 0.0)))
    ppe = max(0.0, Float64(_cp_get(cp, "pressureProjection", "pressure_projection", 0.0)))
    ppe_every = max(1, round(Int, Float64(_cp_get(cp, "pressureProjectionEvery", "pressure_projection_every", 1))))
    ppe_iters = max(0, round(Int, Float64(_cp_get(cp, "pressureProjectionIterations", "pressure_projection_iterations", 4))))
    ppe_coarse = Bool(_cp_get(cp, "pressureProjectionCoarse", "pressure_projection_coarse", true))
    ppe_screen = Float64(_cp_get(cp, "pressureProjectionScreen", "pressure_projection_screen", 20.0))
    cvisc = Float64(_cp_get(cp, "conservativeViscosity", "conservative_viscosity", 0.0))
    salih_ops = Bool(_cp_get(cp, "salihConsistentOperators", "salih_consistent_operators", false))
    vfilt = max(0.0, Float64(_cp_get(cp, "velocityFilter", "velocity_filter", 0.0)))
    ew = Symbol(lowercase(strip(string(_cp_get(cp, "edgeWeight", "edge_weight", "kernel")))))
    return (; iters, solve_every, fs, beta, apply_rho, bulk, shift_p, shift_coeff, shift_flow, shift_mode,
        reg, reg_r, reg_damp, ppe, ppe_every, ppe_iters, ppe_coarse, ppe_screen,
        cvisc, salih_ops, vfilt, ew)
end

function _build_conservative_pressure(root, spec::AbstractDict)
    cp = get(spec, "conservativePressure", nothing)
    cp isa AbstractDict || return nothing
    _get_bool(cp, "enabled", false) || return nothing
    f = _cp_parse_fields(cp)
    return root.GPUConservativePressure.ConservativePressure(;
        iterations = f.iters, solve_every = f.solve_every, free_surface_threshold = f.fs,
        max_correction_ratio = f.beta, apply_to_density = f.apply_rho,
        bulk_viscosity = f.bulk,
        shifting_pressure = f.shift_p,
        shifting_pressure_coeff = f.shift_coeff,
        shifting_flow_coeff = f.shift_flow,
        shifting_mode = f.shift_mode,
        regularization = f.reg,
        regularization_radius = f.reg_r,
        regularization_damping = f.reg_damp,
        pressure_projection = f.ppe,
        pressure_projection_every = f.ppe_every,
        pressure_projection_iterations = f.ppe_iters,
        pressure_projection_coarse = f.ppe_coarse,
        pressure_projection_screen = f.ppe_screen,
        conservative_viscosity = f.cvisc,
        salih_consistent_operators = f.salih_ops,
        velocity_filter = f.vfilt,
        edge_weight = f.ew)
end

function _conservative_pressure_code(spec::AbstractDict)
    cp = get(spec, "conservativePressure", nothing)
    cp isa AbstractDict || return nothing
    _get_bool(cp, "enabled", false) || return nothing
    f = _cp_parse_fields(cp)
    parts = String[
        "iterations = $(f.iters)",
        "free_surface_threshold = $(_fmt_num(f.fs))",
        "max_correction_ratio = $(_fmt_num(f.beta))",
        "apply_to_density = $(f.apply_rho)",
    ]
    f.solve_every > 1 && insert!(parts, 2, "solve_every = $(f.solve_every)")
    f.bulk > 0.0 && push!(parts, "bulk_viscosity = $(_fmt_num(f.bulk))")
    f.shift_p > 0.0 && push!(parts, "shifting_pressure = $(_fmt_num(f.shift_p))")
    f.shift_coeff > 0.0 && push!(parts, "shifting_pressure_coeff = $(_fmt_num(f.shift_coeff))")
    f.shift_flow > 0.0 && push!(parts, "shifting_flow_coeff = $(_fmt_num(f.shift_flow))")
    (f.shift_p > 0.0 || f.shift_coeff > 0.0 || f.shift_flow > 0.0 || f.shift_mode !== :wall_tangential) &&
        push!(parts, "shifting_mode = :$(f.shift_mode)")
    if f.reg > 0.0 || f.reg_damp > 0.0
        push!(parts, "regularization = $(_fmt_num(f.reg))")
        push!(parts, "regularization_radius = $(_fmt_num(f.reg_r))")
        push!(parts, "regularization_damping = $(_fmt_num(f.reg_damp))")
    end
    if f.ppe > 0.0
        push!(parts, "pressure_projection = $(_fmt_num(f.ppe))")
        push!(parts, "pressure_projection_every = $(f.ppe_every)")
        push!(parts, "pressure_projection_iterations = $(f.ppe_iters)")
        push!(parts, "pressure_projection_coarse = $(f.ppe_coarse)")
        push!(parts, "pressure_projection_screen = $(_fmt_num(f.ppe_screen))")
    end
    f.cvisc > 0.0 && push!(parts, "conservative_viscosity = $(_fmt_num(f.cvisc))")
    f.salih_ops && push!(parts, "salih_consistent_operators = true")
    f.vfilt > 0.0 && push!(parts, "velocity_filter = $(_fmt_num(f.vfilt))")
    f.ew !== :kernel && push!(parts, "edge_weight = :$(f.ew)")
    return "ConservativePressure(; $(join(parts, ", ")))"
end

function _resolve_float_type(name::AbstractString)
    s = strip(name)
    s == "Float32" && return Float32
    s == "Float64" && return Float64
    throw(ArgumentError("Unsupported FloatType '$name' (expected Float32 or Float64)"))
end

# ------------------------------------------------------------------------------
# 2. Shape Builder: JSON descriptor -> PolygonDrawing geometry (2D or 3D prism)
# ------------------------------------------------------------------------------
function _normalize_polyline_side(side_str::AbstractString, closed::Bool)
    s = lowercase(strip(side_str))
    if closed
        s == "outward" && return (:outline, :outward)
        s == "inward"  && return (:outline, :inward)
        (s == "both" || s == "center") && return (:outline, :center)
        s == "left"    && return (:polyline, :left)
        s == "right"   && return (:polyline, :right)
        throw(ArgumentError("Invalid closed polyline side '$side_str'"))
    else
        (s == "both" || s == "center") && return (:polyline, :center)
        s == "left"    && return (:polyline, :left)
        s == "right"   && return (:polyline, :right)
        throw(ArgumentError("Invalid polyline side '$side_str' (expected left, right, or both)"))
    end
end

"""
    build_shape_from_spec(shape_dict, dims::Int)

Build a `PolygonDrawing` geometry (`PolyArea` / `Multi` in 2D, or
`ExtrudedPolygon` via `prism` in 3D) from a JSON shape dictionary.
"""
function build_shape_from_spec(shape_dict::AbstractDict, dims::Int)
    dims in (2, 3) || throw(ArgumentError("dimensions must be 2 or 3, got $dims"))
    root = _sph_root()
    PD = root.PolygonDrawing
    kind = lowercase(_get_str(shape_dict, "kind", ""))

    if kind == "stl"
        dims == 3 || throw(ArgumentError("STL geometry requires 3D mode (dimensions = 3)"))
        STL = root.STLDiscretization
        path = strip(_get_str(shape_dict, "path", ""))
        isempty(path) && throw(ArgumentError("STL shape requires a non-empty 'path'"))
        isfile(path) || throw(ArgumentError("STL file not found: $path"))
        scale_val = _get_f64(shape_dict, "scale", 1.0)
        tx = _get_f64(shape_dict, "tx", 0.0)
        ty = _get_f64(shape_dict, "ty", 0.0)
        tz = _get_f64(shape_dict, "tz", 0.0)
        rx = _get_f64(shape_dict, "rx", 0.0)
        ry = _get_f64(shape_dict, "ry", 0.0)
        rz = _get_f64(shape_dict, "rz", 0.0)
        check_closed = _get_bool(shape_dict, "checkClosed", true)
        has_rot = abs(rx) > 1e-12 || abs(ry) > 1e-12 || abs(rz) > 1e-12
        mesh = if has_rot
            m = STL.load_stl(path; scale = scale_val, translation = (0.0, 0.0, 0.0), check_closed = check_closed)
            abs(rx) > 1e-12 && (m = PD.rotate(m, deg2rad(rx); axis = (1.0, 0.0, 0.0)))
            abs(ry) > 1e-12 && (m = PD.rotate(m, deg2rad(ry); axis = (0.0, 1.0, 0.0)))
            abs(rz) > 1e-12 && (m = PD.rotate(m, deg2rad(rz); axis = (0.0, 0.0, 1.0)))
            (abs(tx) > 1e-12 || abs(ty) > 1e-12 || abs(tz) > 1e-12) && (m = PD.translate(m, (tx, ty, tz)))
            m
        else
            STL.load_stl(path; scale = scale_val, translation = (tx, ty, tz), check_closed = check_closed)
        end
        return mesh
    end

    shape2d = if kind == "rectangle"
        x = _get_f64(shape_dict, "x", 0.0)
        y = _get_f64(shape_dict, "y", 0.0)
        w = _get_f64(shape_dict, "width", 0.0)
        h = _get_f64(shape_dict, "height", 0.0)
        angle = _get_f64(shape_dict, "angle", 0.0)
        centered = _get_bool(shape_dict, "centered", false)
        PD.rectangle((x, y), w, h; angle = angle, centered = centered)
    elseif kind == "circle"
        cx = _get_f64(shape_dict, "cx", 0.0)
        cy = _get_f64(shape_dict, "cy", 0.0)
        r  = _get_f64(shape_dict, "radius", 0.0)
        segs = haskey(shape_dict, "segments") && shape_dict["segments"] !== nothing ?
               _get_int(shape_dict, "segments", 48) :
               _get_int(shape_dict, "n", 48)
        segs >= 3 || throw(ArgumentError("circle segments must be >= 3, got $segs"))
        PD.circle((cx, cy), r; segments = segs)
    elseif kind == "regular_polygon"
        cx = _get_f64(shape_dict, "cx", 0.0)
        cy = _get_f64(shape_dict, "cy", 0.0)
        r  = _get_f64(shape_dict, "radius", 0.0)
        sides = _get_int(shape_dict, "sides", 6)
        angle = _get_f64(shape_dict, "angle", 0.0)
        PD.regular_polygon((cx, cy), r, sides; angle = angle)
    elseif kind == "polygon"
        raw_verts = get(shape_dict, "vertices", nothing)
        raw_verts isa AbstractVector || throw(ArgumentError("polygon requires a 'vertices' array"))
        pts = [_parse_point2(v) for v in raw_verts]
        raw_holes = get(shape_dict, "holes", nothing)
        if raw_holes isa AbstractVector && !isempty(raw_holes)
            hole_rings = [[_parse_point2(v) for v in h] for h in raw_holes if h isa AbstractVector && length(h) >= 3]
            isempty(hole_rings) ? PD.polygon(pts) : PD.polygon(pts; holes = hole_rings)
        else
            PD.polygon(pts)
        end
    elseif kind == "polyline"
        raw_pts = get(shape_dict, "points", nothing)
        raw_pts isa AbstractVector || throw(ArgumentError("polyline requires a 'points' array"))
        pts = [_parse_point2(v) for v in raw_pts]
        thick = _get_f64(shape_dict, "thickness", 0.04)
        closed = _get_bool(shape_dict, "closed", false)
        side_str = _get_str(shape_dict, "side", closed ? "outward" : "right")
        mode, side_sym = _normalize_polyline_side(side_str, closed)
        if mode === :outline
            PD.outline(pts; thickness = thick, side = side_sym)
        else
            PD.polyline(pts; thickness = thick, side = side_sym, closed = closed)
        end
    else
        throw(ArgumentError("Unsupported shape kind '$kind'"))
    end

    if dims == 3
        zmin = _get_f64(shape_dict, "zMin", 0.0)
        zmax = _get_f64(shape_dict, "zMax", 0.4)
        zmax > zmin || throw(ArgumentError("3D shape '$(_get_str(shape_dict, "name", kind))' requires zMax > zMin (got $zmin .. $zmax)"))
        return PD.prism(shape2d, zmin, zmax)
    end
    return shape2d
end

# ------------------------------------------------------------------------------
# Geometric mDBC ghost point & normal computation (delegates to ParticleGenerator)
# ------------------------------------------------------------------------------
function _parse_normal_mode(shape_dict::AbstractDict)
    root = _sph_root()
    PG = root.ParticleGenerator
    raw = lowercase(strip(_get_str(shape_dict, "normalMode", "auto")))
    isempty(raw) && return :auto
    mode = Symbol(raw)
    mode in PG.MDBC_NORMAL_MODES ||
        throw(ArgumentError("Unsupported normalMode '$raw'; expected one of $(PG.MDBC_NORMAL_MODES)"))
    return mode
end

function _polyline_ghost_kwargs(shape_dict::AbstractDict)
    kind = lowercase(_get_str(shape_dict, "kind", ""))
    kind == "polyline" || return (; path_points = nothing, path_closed = false, wall_side = nothing)
    raw_pts = get(shape_dict, "points", Any[])
    pts = SVector{2, Float64}[SVector{2, Float64}(Float64(v[1]), Float64(v[2])) for v in raw_pts]
    closed = _get_bool(shape_dict, "closed", false)
    side_str = lowercase(_get_str(shape_dict, "side", closed ? "outward" : "right"))
    return (; path_points = pts, path_closed = closed, wall_side = Symbol(side_str))
end

function _compute_region_ghosts(shape_dict::AbstractDict, geom, positions::AbstractVector,
                                dims::Int, dx::Float64, fluid_geoms,
                                domain_lo::AbstractVector{Float64},
                                domain_hi::AbstractVector{Float64},
                                fluid_lo::AbstractVector{Float64} = domain_lo,
                                fluid_hi::AbstractVector{Float64} = domain_hi)
    root = _sph_root()
    PG = root.ParticleGenerator
    nmode = _parse_normal_mode(shape_dict)
    pk = _polyline_ghost_kwargs(shape_dict)
    dom_bounds = (all(isfinite, domain_lo) && all(isfinite, domain_hi)) ? (domain_lo, domain_hi) : nothing
    fl_bounds = (all(isfinite, fluid_lo) && all(isfinite, fluid_hi)) ? (fluid_lo, fluid_hi) : dom_bounds
    res = PG.generate_mdbc_ghosts(
        geom, positions, dx;
        normal_mode = nmode,
        fluid_geometries = fluid_geoms,
        domain_bounds = dom_bounds,
        fluid_bounds = fl_bounds,
        path_points = pk.path_points,
        path_closed = pk.path_closed,
        wall_side = pk.wall_side,
    )
    return res.ghost_points
end

# ------------------------------------------------------------------------------
# Common spec -> SPHExampleGPU objects builder
# ------------------------------------------------------------------------------
function _build_constants(root, spec::AbstractDict, dims::Int, ::Type{T}) where {T <: AbstractFloat}
    SC = root.SimulationConstantsConfiguration
    dx = _get_f64(spec, "dx", 0.02)
    (isfinite(dx) && dx > 0.0) || throw(ArgumentError("dx must be finite and positive, got $dx"))
    c = get(spec, "constants", Dict{String, Any}())
    c isa AbstractDict || (c = Dict{String, Any}())
    rho0  = _get_f64(c, "rho0", 1000.0)
    g     = _get_f64(c, "g", 9.81)
    c0    = _get_f64(c, "c0", 35.0)
    gamma = _get_f64(c, "gamma", 7.0)
    cfl   = _get_f64(c, "CFL", 0.2)
    dphi  = _get_f64(c, "deltaPhi", 0.1)
    pbg   = _get_f64(c, "backgroundPressure", 0.0)
    rho0 > 0.0 || throw(ArgumentError("rho0 must be positive"))
    c0 > 0.0 || throw(ArgumentError("c0 must be positive"))
    cfl > 0.0 || throw(ArgumentError("CFL must be positive"))
    return SC.SimulationConstants{T}(dims;
        dx = T(dx),
        ρ₀ = T(rho0),
        g = T(g),
        c₀ = T(c0),
        γ = T(gamma),
        δᵩ = T(dphi),
        CFL = T(cfl),
        BackgroundPressure = T(pbg),
    )
end

function _build_kernel(root, spec::AbstractDict, dims::Int, ::Type{T}, dx::Float64) where {T <: AbstractFloat}
    SK = root.SPHKernels
    kd = get(spec, "kernel", Dict{String, Any}())
    kd isa AbstractDict || (kd = Dict{String, Any}())
    ktype = _get_str(kd, "type", "WendlandC2")
    kernel_obj = if ktype == "WendlandC2"
        SK.WendlandC2()
    elseif ktype == "CubicSpline"
        SK.CubicSpline{T}()
    else
        throw(ArgumentError("Unsupported kernel type '$ktype'"))
    end
    h_mode = lowercase(_get_str(kd, "hMode", "factor"))
    if h_mode == "dx"
        return SK.SPHKernelInstance{dims, T}(kernel_obj; dx = T(dx))
    elseif h_mode == "explicit" && get(kd, "h", nothing) !== nothing
        h_val = _get_f64(kd, "h", 1.3 * sqrt(dims) * dx)
        h_val > 0.0 || throw(ArgumentError("Kernel smoothing length h must be positive"))
        return SK.SPHKernelInstance{dims, T}(kernel_obj; h = T(h_val))
    else
        h_factor = _get_f64(kd, "hFactor", 1.3)
        h_factor > 0.0 || throw(ArgumentError("Kernel hFactor must be positive"))
        return SK.SPHKernelInstance{dims, T}(kernel_obj; h = T(h_factor * sqrt(dims) * dx))
    end
end

function _resolve_viscosity_nu0(vd::AbstractDict)
    mode = lowercase(_get_str(vd, "nu0Mode", "nu0"))
    if mode == "reynolds"
        re = _get_f64(vd, "reynolds", 100.0)
        u_ref = _get_f64(vd, "characteristicVelocity", 1.0)
        l_ref = _get_f64(vd, "characteristicLength", 1.0)
        re > 0 || throw(ArgumentError("Reynolds number must be positive (got $re)"))
        u_ref > 0 || throw(ArgumentError("Characteristic velocity U must be positive (got $u_ref)"))
        l_ref > 0 || throw(ArgumentError("Characteristic length L must be positive (got $l_ref)"))
        return (u_ref * l_ref) / re
    elseif mode == "nu0"
        return _get_f64(vd, "nu0", 1e-6)
    else
        throw(ArgumentError("Unsupported viscosity nu0Mode '$mode' (expected \"nu0\" or \"reynolds\")"))
    end
end

function _build_viscosity(root, spec::AbstractDict)
    SV = root.SPHViscosityModels
    vd = get(spec, "viscosity", Dict{String, Any}())
    vd isa AbstractDict || (vd = Dict{String, Any}())
    vtype = _get_str(vd, "type", "ArtificialViscosity")
    if vtype == "ArtificialViscosity"
        alpha = _get_f64(vd, "alpha", 0.02)
        bf = _get_f64(vd, "boundaryFactor", 1.0)
        return SV.ArtificialViscosity(α = alpha, boundary_factor = bf)
    elseif vtype == "Laminar"
        return SV.Laminar(ν₀ = _resolve_viscosity_nu0(vd))
    elseif vtype == "LaminarSPS"
        return SV.LaminarSPS(
            ν₀ = _resolve_viscosity_nu0(vd),
            SmagorinskyConstant = _get_f64(vd, "smagorinsky", 0.12),
            BlinConstant = _get_f64(vd, "blin", 0.0066),
        )
    elseif vtype == "ZeroViscosity"
        return SV.ZeroViscosity()
    else
        throw(ArgumentError("Unsupported viscosity model '$vtype'"))
    end
end

function _build_density_diffusion(root, spec::AbstractDict)
    DD = root.SPHDensityDiffusionModels
    dd = get(spec, "densityDiffusion", Dict{String, Any}())
    dtype = dd isa AbstractDict ? _get_str(dd, "type", "LinearDensityDiffusion") : String(dd)
    dtype == "LinearDensityDiffusion"            && return DD.LinearDensityDiffusion()
    dtype == "ZeroGravityLinearDensityDiffusion" && return DD.ZeroGravityLinearDensityDiffusion()
    dtype == "ComplexDensityDiffusion"           && return DD.ComplexDensityDiffusion()
    dtype == "FourtakasDensityDiffusion"         && return DD.FourtakasDensityDiffusion()
    dtype == "AntuonoDensityDiffusion"           && return DD.AntuonoDensityDiffusion()
    dtype == "ZeroDensityDiffusion"              && return DD.ZeroDensityDiffusion()
    throw(ArgumentError("Unsupported density diffusion model '$dtype'"))
end

function _get_any(d::AbstractDict, keys::Tuple{Vararg{String}})
    for k in keys
        v = get(d, k, nothing)
        v !== nothing && return (k, v)
    end
    return ("", nothing)
end

function _get_f64_any(d::AbstractDict, keys::Tuple{Vararg{String}}, default::Float64)::Float64
    k, v = _get_any(d, keys)
    (v === nothing || v == "") && return default
    val = Float64(v)
    isfinite(val) || throw(ArgumentError("Field '$k' must be finite, got $v"))
    return val
end

function _get_int_any(d::AbstractDict, keys::Tuple{Vararg{String}}, default::Int)::Int
    k, v = _get_any(d, keys)
    (v === nothing || v == "") && return default
    val = Float64(v)
    isfinite(val) || throw(ArgumentError("Field '$k' must be finite, got $v"))
    return round(Int, val)
end

function _get_bool_any(d::AbstractDict, keys::Tuple{Vararg{String}}, default::Bool)::Bool
    _, v = _get_any(d, keys)
    v === nothing && return default
    return Bool(v)
end

function _get_str_any(d::AbstractDict, keys::Tuple{Vararg{String}}, default::String)::String
    _, v = _get_any(d, keys)
    (v === nothing || v == "") && return default
    return string(v)
end

function _resolve_time_stepping_name(spec::AbstractDict)::String
    raw = get(spec, "timeStepping", "SymplecticTimeStepping")
    ts = if raw isa AbstractDict
        _get_str(raw, "type", "SymplecticTimeStepping")
    elseif raw === nothing
        "SymplecticTimeStepping"
    else
        strip(String(raw))
    end
    ts in (
        "SymplecticTimeStepping",
        "SingleNeighborTimeStepping",
        "RK4TimeStepping",
        "DualSPHysicsSymplectic",
        "ISPHTimeStepping",
    ) || throw(ArgumentError("Unsupported time stepping mode '$ts'"))
    return ts
end

function _parse_isph_symbol(raw::AbstractString, field::String, allowed::Tuple{Vararg{Symbol}})::Symbol
    cleaned = lowercase(strip(raw))
    startswith(cleaned, ":") && (cleaned = cleaned[2:end])
    sym = Symbol(cleaned)
    sym in allowed || throw(ArgumentError("Unsupported ISPH $field '$raw'; expected one of $allowed"))
    return sym
end

function _builder_isph_backend(spec::AbstractDict)::Symbol
    refinement = get(spec, "refinement", nothing)
    refinement isa AbstractVector && !isempty(refinement) && return :variable_resolution

    gpu = get(spec, "gpu", nothing)
    raw_dual = gpu isa AbstractDict ? get(gpu, "dualGPU", false) : false
    raw_dual isa Bool && raw_dual && return :dual_gpu
    if raw_dual isa AbstractString
        mode = lowercase(strip(raw_dual))
        !isempty(mode) && mode != "false" && mode != "off" && return :dual_gpu
    end
    return :single_gpu
end

function _parse_isph_spec(spec::AbstractDict)
    raw_isph = get(spec, "isph", nothing)
    d = if raw_isph isa AbstractDict
        raw_isph
    else
        raw_ts = get(spec, "timeStepping", nothing)
        raw_ts isa AbstractDict ? raw_ts : Dict{String, Any}()
    end
    single_gpu = _builder_isph_backend(spec) === :single_gpu
    default_preconditioner = single_gpu ? "auto" : "multigrid"
    default_incremental = single_gpu

    rtol = _get_f64_any(d, ("rtol",), 1e-3)
    rtol > 0.0 || throw(ArgumentError("ISPH rtol must be positive, got $rtol"))
    maxiter = _get_int_any(d, ("maxiter", "maxIter"), 150)
    maxiter >= 1 || throw(ArgumentError("ISPH maxiter must be >= 1, got $maxiter"))
    gauge = _get_f64_any(d, ("gauge",), 1e-6)
    gauge >= 0.0 || throw(ArgumentError("ISPH gauge must be nonnegative, got $gauge"))

    free_surface = _get_bool_any(d, ("free_surface", "freeSurface"), false)
    free_surface_detection = _parse_isph_symbol(
        _get_str_any(d, ("free_surface_detection", "freeSurfaceDetection"), "kernel_sum"),
        "free_surface_detection",
        (:kernel_sum, :geometric),
    )
    free_surface_threshold = _get_f64_any(d, ("free_surface_threshold", "freeSurfaceThreshold"), 0.75)
    free_surface_threshold > 0.0 || throw(ArgumentError("ISPH free_surface_threshold must be positive, got $free_surface_threshold"))
    free_surface_lambda_low = _get_f64_any(d, ("free_surface_lambda_low", "freeSurfaceLambdaLow"), 0.20)
    free_surface_lambda_high = _get_f64_any(d, ("free_surface_lambda_high", "freeSurfaceLambdaHigh"), 0.75)
    (0.0 <= free_surface_lambda_low < free_surface_lambda_high <= 1.5) ||
        throw(ArgumentError("ISPH free_surface_lambda_low ($free_surface_lambda_low) must satisfy 0 <= low < high <= 1.5 (high=$free_surface_lambda_high)"))

    density_invariant = _get_bool_any(d, ("density_invariant", "densityInvariant"), free_surface)
    density_relaxation = _get_f64_any(d, ("density_relaxation", "densityRelaxation"), 0.01)
    density_relaxation >= 0.0 || throw(ArgumentError("ISPH density_relaxation must be nonnegative, got $density_relaxation"))

    shifting_strength = _get_f64_any(d, ("shifting_strength", "shiftingStrength"), 0.5)
    shifting_strength >= 0.0 || throw(ArgumentError("ISPH shifting_strength must be nonnegative, got $shifting_strength"))
    max_shift_fraction = _get_f64_any(d, ("max_shift_fraction", "maxShiftFraction"), 0.05)
    max_shift_fraction >= 0.0 || throw(ArgumentError("ISPH max_shift_fraction must be nonnegative, got $max_shift_fraction"))

    cfl_convective = _get_f64_any(d, ("cfl_convective", "cflConvective"), 0.1)
    cfl_convective > 0.0 || throw(ArgumentError("ISPH cfl_convective must be positive, got $cfl_convective"))
    cfl_viscous = _get_f64_any(d, ("cfl_viscous", "cflViscous"), 0.125)
    cfl_viscous > 0.0 || throw(ArgumentError("ISPH cfl_viscous must be positive, got $cfl_viscous"))
    cfl_force = _get_f64_any(d, ("cfl_force", "cflForce"), 0.25)
    cfl_force > 0.0 || throw(ArgumentError("ISPH cfl_force must be positive, got $cfl_force"))

    _, raw_fixed_dt = _get_any(d, ("fixed_dt", "fixedDt"))
    fixed_dt = if raw_fixed_dt === nothing || raw_fixed_dt == ""
        nothing
    else
        v = Float64(raw_fixed_dt)
        (isfinite(v) && v > 0.0) || throw(ArgumentError("ISPH fixed_dt must be finite and positive, got $raw_fixed_dt"))
        v
    end

    _, raw_max_dt = _get_any(d, ("max_dt", "maxDt"))
    max_dt = if raw_max_dt === nothing || raw_max_dt == ""
        Inf
    else
        v = Float64(raw_max_dt)
        (!isnan(v) && v > 0.0) || throw(ArgumentError("ISPH max_dt must be positive, got $raw_max_dt"))
        v
    end

    pressure_gradient = _parse_isph_symbol(
        _get_str_any(d, ("pressure_gradient", "pressureGradient"), "symmetric"),
        "pressure_gradient",
        (:symmetric, :difference),
    )
    boundary_pressure_bc = _parse_isph_symbol(
        _get_str_any(d, ("boundary_pressure_bc", "boundaryPressureBC", "boundaryPressureBc"), "neumann"),
        "boundary_pressure_bc",
        (:neumann, :adami),
    )
    preconditioner = _parse_isph_symbol(
        _get_str_any(d, ("preconditioner",), default_preconditioner),
        "preconditioner",
        (:auto, :jacobi, :chebyshev, :multigrid),
    )
    mixed_precision = _get_bool_any(d, ("mixed_precision", "mixedPrecision"), false)
    pcg_check_every = _get_int_any(d, ("pcg_check_every", "pcgCheckEvery"), 8)
    pcg_check_every >= 1 || throw(ArgumentError("ISPH pcg_check_every must be >= 1, got $pcg_check_every"))
    kernel_gradient_renormalization = _get_bool_any(
        d, ("kernel_gradient_renormalization", "kernelGradientRenormalization"), false,
    )
    renormalization_min_eigenvalue = _get_f64_any(
        d, ("renormalization_min_eigenvalue", "renormalizationMinEigenvalue"), 0.25,
    )
    (isfinite(renormalization_min_eigenvalue) && renormalization_min_eigenvalue > 0.0) ||
        throw(ArgumentError("ISPH renormalization_min_eigenvalue must be finite and positive, got $renormalization_min_eigenvalue"))
    pressure_incremental = _get_bool_any(
        d, ("pressure_incremental", "pressureIncremental"), default_incremental,
    )

    return (;
        rtol, maxiter, gauge,
        free_surface, free_surface_detection, free_surface_threshold,
        free_surface_lambda_low, free_surface_lambda_high,
        density_invariant, density_relaxation,
        shifting_strength, max_shift_fraction,
        cfl_convective, cfl_viscous, cfl_force,
        fixed_dt, max_dt,
        pressure_gradient, boundary_pressure_bc,
        preconditioner, mixed_precision, pcg_check_every,
        kernel_gradient_renormalization, renormalization_min_eigenvalue,
        pressure_incremental,
    )
end

function _build_time_stepping(root, spec::AbstractDict)
    SM = root.SimulationMetaDataConfiguration
    ts = _resolve_time_stepping_name(spec)
    ts == "SymplecticTimeStepping"     && return SM.SymplecticTimeStepping()
    ts == "SingleNeighborTimeStepping" && return SM.SingleNeighborTimeStepping()
    ts == "RK4TimeStepping"            && return SM.RK4TimeStepping()
    ts == "DualSPHysicsSymplectic"     && return SM.DualSPHysicsSymplectic()
    if ts == "ISPHTimeStepping"
        p = _parse_isph_spec(spec)
        return root.isph_case_time_stepping(;
            backend = _builder_isph_backend(spec),
            rtol = p.rtol,
            maxiter = p.maxiter,
            gauge = p.gauge,
            free_surface = p.free_surface,
            free_surface_detection = p.free_surface_detection,
            free_surface_threshold = p.free_surface_threshold,
            free_surface_lambda_low = p.free_surface_lambda_low,
            free_surface_lambda_high = p.free_surface_lambda_high,
            density_invariant = p.density_invariant,
            density_relaxation = p.density_relaxation,
            shifting_strength = p.shifting_strength,
            max_shift_fraction = p.max_shift_fraction,
            cfl_convective = p.cfl_convective,
            cfl_viscous = p.cfl_viscous,
            cfl_force = p.cfl_force,
            fixed_dt = p.fixed_dt,
            max_dt = p.max_dt,
            pressure_gradient = p.pressure_gradient,
            boundary_pressure_bc = p.boundary_pressure_bc,
            preconditioner = p.preconditioner,
            mixed_precision = p.mixed_precision,
            pcg_check_every = p.pcg_check_every,
            kernel_gradient_renormalization = p.kernel_gradient_renormalization,
            renormalization_min_eigenvalue = p.renormalization_min_eigenvalue,
            pressure_incremental = p.pressure_incremental,
        )
    end
    throw(ArgumentError("Unsupported time stepping mode '$ts'"))
end

function _format_time_stepping_code(spec::AbstractDict)::String
    ts = _resolve_time_stepping_name(spec)
    ts != "ISPHTimeStepping" && return "$(ts)()"
    p = _parse_isph_spec(spec)
    lines = String[
        "backend = :$(_builder_isph_backend(spec))",
        "rtol = $(_fmt_num(p.rtol))",
        "maxiter = $(p.maxiter)",
        "free_surface = $(p.free_surface)",
    ]
    p.free_surface_detection !== :kernel_sum &&
        push!(lines, "free_surface_detection = :$(p.free_surface_detection)")
    abs(p.free_surface_threshold - 0.75) > 1e-12 &&
        push!(lines, "free_surface_threshold = $(_fmt_num(p.free_surface_threshold))")
    abs(p.free_surface_lambda_low - 0.20) > 1e-12 &&
        push!(lines, "free_surface_lambda_low = $(_fmt_num(p.free_surface_lambda_low))")
    abs(p.free_surface_lambda_high - 0.75) > 1e-12 &&
        push!(lines, "free_surface_lambda_high = $(_fmt_num(p.free_surface_lambda_high))")
    push!(lines, "density_invariant = $(p.density_invariant)")
    abs(p.density_relaxation - 0.01) > 1e-12 &&
        push!(lines, "density_relaxation = $(_fmt_num(p.density_relaxation))")
    push!(lines, "boundary_pressure_bc = :$(p.boundary_pressure_bc)")
    p.pressure_gradient !== :symmetric &&
        push!(lines, "pressure_gradient = :$(p.pressure_gradient)")
    p.preconditioner !== :jacobi &&
        push!(lines, "preconditioner = :$(p.preconditioner)")
    p.mixed_precision &&
        push!(lines, "mixed_precision = true")
    p.pcg_check_every != 8 &&
        push!(lines, "pcg_check_every = $(p.pcg_check_every)")
    p.kernel_gradient_renormalization &&
        push!(lines, "kernel_gradient_renormalization = true")
    abs(p.renormalization_min_eigenvalue - 0.25) > 1e-12 &&
        push!(lines, "renormalization_min_eigenvalue = $(_fmt_num(p.renormalization_min_eigenvalue))")
    p.pressure_incremental &&
        push!(lines, "pressure_incremental = true")
    abs(p.shifting_strength - 0.5) > 1e-12 &&
        push!(lines, "shifting_strength = $(_fmt_num(p.shifting_strength))")
    abs(p.max_shift_fraction - 0.05) > 1e-12 &&
        push!(lines, "max_shift_fraction = $(_fmt_num(p.max_shift_fraction))")
    abs(p.gauge - 1e-6) > 1e-15 &&
        push!(lines, "gauge = $(_fmt_num(p.gauge))")
    abs(p.cfl_convective - 0.1) > 1e-12 &&
        push!(lines, "cfl_convective = $(_fmt_num(p.cfl_convective))")
    abs(p.cfl_viscous - 0.125) > 1e-12 &&
        push!(lines, "cfl_viscous = $(_fmt_num(p.cfl_viscous))")
    abs(p.cfl_force - 0.25) > 1e-12 &&
        push!(lines, "cfl_force = $(_fmt_num(p.cfl_force))")
    p.fixed_dt !== nothing &&
        push!(lines, "fixed_dt = $(_fmt_num(p.fixed_dt))")
    isfinite(p.max_dt) &&
        push!(lines, "max_dt = $(_fmt_num(p.max_dt))")
    return "isph_case_time_stepping(\n        " * join(lines, ",\n        ") * ",\n    )"
end

function _build_measurements(root, spec::AbstractDict, dims::Int)
    MEAS = root.SPHMeasurements
    raw_probes = get(spec, "probes", Any[])
    (raw_probes isa AbstractVector && !isempty(raw_probes)) || return nothing
    p_probes = MEAS.MeasurementProbe[]
    v_probes = MEAS.MeasurementProbe[]
    w_probes = MEAS.WaterColumnProbe[]
    for (idx, pr) in enumerate(raw_probes)
        pr isa AbstractDict || continue
        name = _get_str(pr, "name", "Probe_$idx")
        ptype = lowercase(_get_str(pr, "probeType", "pressure"))
        x = _get_f64(pr, "x", 0.0)
        y = _get_f64(pr, "y", 0.0)
        loc = dims == 2 ? (x, y) : (x, y, _get_f64(pr, "z", 0.0))
        rad_raw = get(pr, "radius", nothing)
        rad = (rad_raw === nothing || rad_raw == "") ? nothing : Float64(rad_raw)
        if ptype == "pressure"
            meth = Symbol(lowercase(_get_str(pr, "method", "shepard")))
            push!(p_probes, MEAS.MeasurementProbe(name, loc; method = meth, radius = rad))
        elseif ptype == "velocity"
            meth = Symbol(lowercase(_get_str(pr, "method", "shepard")))
            push!(v_probes, MEAS.MeasurementProbe(name, loc; method = meth, radius = rad))
        elseif ptype == "water_column"
            meth = Symbol(lowercase(_get_str(pr, "method", "max")))
            push!(w_probes, MEAS.WaterColumnProbe(name, loc; radius = rad, method = meth))
        else
            throw(ArgumentError("Unsupported probeType '$ptype'"))
        end
    end
    (isempty(p_probes) && isempty(v_probes) && isempty(w_probes)) && return nothing
    return MEAS.MeasurementConfig(
        pressure_probes = p_probes,
        velocity_probes = v_probes,
        water_column_probes = w_probes,
    )
end

function _estimate_lattice_count(PG, regions, dx::Float64, dims::Int)::Int64
    lo = fill(Inf, dims)
    hi = fill(-Inf, dims)
    for r in regions
        blo, bhi = PG.geometry_bounds(r.geometry)
        growth = max(-r.offset, 0.0)
        for d in 1:dims
            lo[d] = min(lo[d], blo[d] - growth)
            hi[d] = max(hi[d], bhi[d] + growth)
        end
    end
    total = Int64(1)
    for d in 1:dims
        span = max(0.0, ceil(hi[d] / dx) * dx - floor(lo[d] / dx) * dx)
        ratio = span / dx
        if !isfinite(ratio) || ratio >= Float64(typemax(Int64) - 1)
            return typemax(Int64)
        end
        cnt = Int64(round(Int64, ratio) + 1)
        if cnt > 0 && total > div(typemax(Int64), max(cnt, Int64(1)))
            return typemax(Int64)
        end
        total *= max(cnt, Int64(1))
    end
    return total
end

function _estimate_vram_bytes(total_n::Int, bound_n::Int, dims::Int, ::Type{T},
                              double_pos::Bool, bmode_str::String, shift_str::String,
                              ts_str::String, H::Float64, r_sub::Int,
                              dom_lo::Vector{Float64}, dom_hi::Vector{Float64})::Int64 where {T}
    total_n == 0 && return Int64(0)
    S = sizeof(T)
    posS = double_pos ? 8 : S
    # Position (state + scratch + predictor), Velocity/Density/Acc (state + scratch + predictor), metadata
    per_particle = (dims * posS * 2) +
                   ((2 * dims + 1) * S * 2) +
                   ((dims + 1) * S) +
                   (double_pos ? 16 : 0) +
                   24
    if shift_str != "NoShifting"
        per_particle += 2 * dims * S
    end
    if ts_str == "RK4TimeStepping"
        per_particle += (dims + 2) * S
    elseif ts_str == "ISPHTimeStepping"
        per_particle += (10 + 2 * dims) * S + 1
    end
    bytes = Int64(total_n) * Int64(per_particle)
    if bmode_str != "NoMDBC" && bound_n > 0
        bytes += Int64(bound_n) * Int64(dims * posS + dims * S + 16)
    end
    # Estimate uniform grid cell table
    cell_edge = max(H / max(1, r_sub), 1e-6)
    ncells = Int64(1)
    for d in 1:dims
        span = max(dom_hi[d] - dom_lo[d], cell_edge) + 2.0 * H
        ncells *= clamp(Int64(ceil(span / cell_edge)), Int64(1), Int64(4096))
    end
    bytes += min(ncells, Int64(50_000_000)) * Int64(8)
    return bytes
end

const _SAMPLE_CACHE_LOCK = ReentrantLock()
const _SAMPLE_CACHE_MAX_ENTRIES = 4
const _SAMPLE_CACHE_MAX_BYTES = 64 * 1024 * 1024 # 64 MiB

struct _SampleCacheEntry
    key::String
    geoms::Vector{Any}
    positions::Vector{Any}
    warnings::Vector{String}
    lattice_estimate::Int64
    preview_skipped::Bool
    bytes::Int
end

const _SAMPLE_CACHE = _SampleCacheEntry[]

function _shape_sampling_fingerprint(io::IO, sd::AbstractDict, dims::Int, inc_surf::Bool,
                                     offset::Float64, sampling::Symbol, layers, stl_cfg)
    kind = lowercase(_get_str(sd, "kind", ""))
    print(io, "|k=", kind, ";s=", inc_surf, ";o=", offset, ";m=", sampling, ";l=", layers, ";c=", stl_cfg)
    if kind == "stl"
        path = strip(_get_str(sd, "path", ""))
        ap = isempty(path) ? "" : abspath(path)
        sig = if !isempty(ap) && isfile(ap)
            st = stat(ap)
            if st.size <= 32 * 1024 * 1024
                bytes2hex(open(sha1, ap))
            else
                "$(st.size):$(st.mtime)"
            end
        else
            "missing"
        end
        print(io, ";p=", ap, ";h=", sig,
              ";sc=", _get_f64(sd, "scale", 1.0),
              ";t=", _get_f64(sd, "tx", 0.0), ",", _get_f64(sd, "ty", 0.0), ",", _get_f64(sd, "tz", 0.0),
              ";r=", _get_f64(sd, "rx", 0.0), ",", _get_f64(sd, "ry", 0.0), ",", _get_f64(sd, "rz", 0.0),
              ";cc=", _get_bool(sd, "checkClosed", true))
        return nothing
    elseif kind == "rectangle"
        print(io, ";x=", _get_f64(sd, "x", 0.0), ";y=", _get_f64(sd, "y", 0.0),
              ";w=", _get_f64(sd, "width", 0.0), ";h=", _get_f64(sd, "height", 0.0),
              ";a=", _get_f64(sd, "angle", 0.0), ";ce=", _get_bool(sd, "centered", false))
    elseif kind == "circle"
        segs = haskey(sd, "segments") && sd["segments"] !== nothing ?
               _get_int(sd, "segments", 48) : _get_int(sd, "n", 48)
        print(io, ";cx=", _get_f64(sd, "cx", 0.0), ";cy=", _get_f64(sd, "cy", 0.0),
              ";r=", _get_f64(sd, "radius", 0.0), ";n=", segs)
    elseif kind == "regular_polygon"
        print(io, ";cx=", _get_f64(sd, "cx", 0.0), ";cy=", _get_f64(sd, "cy", 0.0),
              ";r=", _get_f64(sd, "radius", 0.0), ";si=", _get_int(sd, "sides", 6),
              ";a=", _get_f64(sd, "angle", 0.0))
    elseif kind == "polygon"
        print(io, ";v=", _encode_json(get(sd, "vertices", Any[])),
              ";ho=", _encode_json(get(sd, "holes", Any[])))
    elseif kind == "polyline"
        closed = _get_bool(sd, "closed", false)
        side_str = _get_str(sd, "side", closed ? "outward" : "right")
        print(io, ";pt=", _encode_json(get(sd, "points", Any[])),
              ";th=", _get_f64(sd, "thickness", 0.04),
              ";cl=", closed, ";sd=", lowercase(strip(side_str)))
    else
        # Unknown kind: bypass cache safely by letting build_shape_from_spec validate/throw
        print(io, ";raw=", _encode_json(sd))
    end
    if dims == 3
        print(io, ";z0=", _get_f64(sd, "zMin", 0.0), ";z1=", _get_f64(sd, "zMax", 0.4))
    end
    return nothing
end

function _sample_cache_get(key::String)
    lock(_SAMPLE_CACHE_LOCK) do
        for idx in length(_SAMPLE_CACHE):-1:1
            e = _SAMPLE_CACHE[idx]
            if e.key == key
                if idx != length(_SAMPLE_CACHE)
                    deleteat!(_SAMPLE_CACHE, idx)
                    push!(_SAMPLE_CACHE, e)
                end
                return e
            end
        end
        return nothing
    end
end

function _sample_cache_put!(entry::_SampleCacheEntry)
    ccall(:jl_generating_output, Cint, ()) != 0 && return nothing
    entry.bytes > _SAMPLE_CACHE_MAX_BYTES && return nothing
    lock(_SAMPLE_CACHE_LOCK) do
        filter!(e -> e.key != entry.key, _SAMPLE_CACHE)
        push!(_SAMPLE_CACHE, entry)
        total = sum(e -> e.bytes, _SAMPLE_CACHE; init = 0)
        while length(_SAMPLE_CACHE) > 1 && (length(_SAMPLE_CACHE) > _SAMPLE_CACHE_MAX_ENTRIES || total > _SAMPLE_CACHE_MAX_BYTES)
            old = popfirst!(_SAMPLE_CACHE)
            total -= old.bytes
        end
    end
    return nothing
end

function _sample_spec_regions(spec::AbstractDict; enforce_preview_budget::Bool = true)
    root = _sph_root()
    PG = root.ParticleGenerator
    SG = root.SimulationGeometry
    dims = _get_int(spec, "dimensions", 2)
    dims in (2, 3) || throw(ArgumentError("dimensions must be 2 or 3, got $dims"))
    dx = _get_f64(spec, "dx", 0.02)
    (isfinite(dx) && dx > 0.0) || throw(ArgumentError("dx must be finite and positive, got $dx"))

    raw_shapes = get(spec, "shapes", Any[])
    raw_shapes isa AbstractVector || throw(ArgumentError("'shapes' must be an array"))

    shapes_specs = Dict{String, Any}[]
    names_list = String[]
    ptypes_list = Any[]
    inc_surfs = Bool[]
    offsets = Float64[]
    samplings = Symbol[]
    layers_list = Any[]
    nmodes_list = Symbol[]
    packed_stl = Dict{Int, NamedTuple{(:layers, :iterations), Tuple{Union{Nothing, Int}, Int}}}()
    warnings = String[]
    key_io = IOBuffer()
    print(key_io, "d=", dims, ";dx=", dx, ";b=", enforce_preview_budget)

    for (idx, s) in enumerate(raw_shapes)
        s isa AbstractDict || throw(ArgumentError("Shape #$idx must be an object"))
        sd = Dict{String, Any}(string(k) => v for (k, v) in s)
        name = _get_str(sd, "name", "Region_$idx")
        ptype = _parse_particle_type(root, _get_str(sd, "type", "Fixed"))
        inc_surf = _get_bool(sd, "includeSurface", ptype != SG.Fluid)
        offset = _get_f64(sd, "offset", 0.0)
        kind = lowercase(_get_str(sd, "kind", ""))
        samp_str = lowercase(_get_str(sd, "sampling", "lattice"))
        stl_cfg = nothing
        if kind == "stl" && (samp_str == "packed" || samp_str == "solid")
            layers_raw = get(sd, "layers", nothing)
            stl_layers = (layers_raw === nothing || layers_raw == "") ? nothing : max(1, _int(layers_raw, 1))
            stl_iters = max(0, _get_int(sd, "iterations", 30))
            stl_cfg = (; layers = stl_layers, iterations = stl_iters)
            packed_stl[idx] = stl_cfg
            sampling = :lattice
            layers = nothing
        else
            sampling = samp_str == "conforming" ? :conforming : :lattice
            if sampling === :conforming && dims == 3
                push!(warnings, "Region '$name': conforming sampling is 2D-only; falling back to lattice in 3D.")
                sampling = :lattice
            end
            layers_raw = get(sd, "layers", nothing)
            layers = (sampling === :conforming && layers_raw !== nothing) ? _int(layers_raw, 1) : nothing
        end
        nmode = _parse_normal_mode(sd)
        _shape_sampling_fingerprint(key_io, sd, dims, inc_surf, offset, sampling, layers, stl_cfg)
        push!(shapes_specs, sd)
        push!(names_list, name)
        push!(ptypes_list, ptype)
        push!(inc_surfs, inc_surf)
        push!(offsets, offset)
        push!(samplings, sampling)
        push!(layers_list, layers)
        push!(nmodes_list, nmode)
    end

    if isempty(shapes_specs)
        return (; dims, dx, shapes_specs, geoms = Any[], regions = PG.ParticleRegion[],
                  sampled = Any[], warnings, lattice_estimate = Int64(0), preview_skipped = false)
    end

    cache_key = String(take!(key_io))
    cached = _sample_cache_get(cache_key)
    if cached !== nothing
        regions = PG.ParticleRegion[
            PG.ParticleRegion(names_list[i], cached.geoms[i], ptypes_list[i];
                include_surface = inc_surfs[i], offset = offsets[i],
                sampling = samplings[i], layers = layers_list[i], normal_mode = nmodes_list[i])
            for i in eachindex(shapes_specs)
        ]
        sampled = cached.preview_skipped ? Any[] : Any[
            (; name = names_list[i], type = ptypes_list[i], positions = cached.positions[i])
            for i in eachindex(shapes_specs)
        ]
        merged_warnings = vcat(warnings, cached.warnings)
        return (; dims, dx, shapes_specs, geoms = cached.geoms, regions, sampled,
                  warnings = merged_warnings, lattice_estimate = cached.lattice_estimate,
                  preview_skipped = cached.preview_skipped)
    end

    geoms = Any[build_shape_from_spec(sd, dims) for sd in shapes_specs]
    regions = PG.ParticleRegion[
        PG.ParticleRegion(names_list[i], geoms[i], ptypes_list[i];
            include_surface = inc_surfs[i], offset = offsets[i],
            sampling = samplings[i], layers = layers_list[i], normal_mode = nmodes_list[i])
        for i in eachindex(shapes_specs)
    ]

    sample_warnings = String[]
    lattice_est = _estimate_lattice_count(PG, regions, dx, dims)
    if enforce_preview_budget && lattice_est > MAX_PREVIEW_LATTICE_NODES
        push!(sample_warnings,
            "Live preview skipped: estimated lattice has $(lattice_est) nodes (preview limit $(MAX_PREVIEW_LATTICE_NODES)). " *
            "dx = $(dx) is preserved for script export and simulation runs."
        )
        _sample_cache_put!(_SampleCacheEntry(cache_key, geoms, Any[], sample_warnings, lattice_est, true, 0))
        return (; dims, dx, shapes_specs, geoms, regions, sampled = Any[],
                  warnings = vcat(warnings, sample_warnings),
                  lattice_estimate = lattice_est, preview_skipped = true)
    elseif lattice_est > 500_000
        push!(sample_warnings, "Large lattice (~$(lattice_est) nodes); preview striding active.")
    end

    if isempty(packed_stl)
        sampled = PG.sample_particles(regions, dx)
    else
        STL = root.STLDiscretization
        lattice_indices = [i for i in eachindex(regions) if !haskey(packed_stl, i)]
        lattice_sampled = isempty(lattice_indices) ? Any[] : PG.sample_particles(regions[lattice_indices], dx)
        sampled = Vector{Any}(undef, length(regions))
        for (pos, idx) in enumerate(lattice_indices)
            sampled[idx] = lattice_sampled[pos]
        end
        for (idx, cfg) in packed_stl
            reg = regions[idx]
            res_solid = STL.sample_solid(geoms[idx], dx; layers = cfg.layers, iterations = cfg.iterations)
            sampled[idx] = (; name = reg.name, type = reg.type, positions = res_solid.positions)
        end
    end
    pos_list = Any[reg.positions for reg in sampled]
    est_bytes = sum(p -> length(p) * sizeof(eltype(p)), pos_list; init = 0)
    _sample_cache_put!(_SampleCacheEntry(cache_key, geoms, pos_list, sample_warnings, lattice_est, false, est_bytes))
    return (; dims, dx, shapes_specs, geoms, regions, sampled,
              warnings = vcat(warnings, sample_warnings),
              lattice_estimate = lattice_est, preview_skipped = false)
end

# ------------------------------------------------------------------------------
# 3. Discretization Engine
# ------------------------------------------------------------------------------
function _density_settings(spec, rho0)
    reference = _get_str(spec, "densityReference", "highest")
    reference in ("highest", "region") || throw(ArgumentError("Unknown hydrostatic density reference."))
    limit = get(spec, "maxInitialDensity", nothing)
    if limit !== nothing
        limit isa Real && !(limit isa Bool) && isfinite(limit) && limit >= rho0 ||
            throw(ArgumentError("Maximum initial density must be finite and at least ρ₀ ($rho0 kg/m³)."))
        limit = Float64(limit)
    end
    return (; shared = reference == "highest", limit)
end

function _initial_densities(PG, pts, sd, fluid, constants, highest, settings)
    if constants.g <= 0 || !_get_bool(sd, "hydrostatic", fluid)
        return fill(constants.ρ₀, length(pts))
    end
    level = get(sd, "waterLevel", nothing)
    if level === nothing || level == ""
        level = fluid && settings.shared ? highest : maximum(last, pts)
    end
    densities = PG.hydrostatic_density(pts, constants; water_level = Float64(level))
    if fluid && settings.limit !== nothing
        densities .= min.(densities, settings.limit)
    end
    return densities
end

function _parse_initial_field(spec::AbstractDict)
    raw = get(spec, "initialField", nothing)
    raw isa AbstractDict || return (; mode = "none")
    mode = lowercase(strip(_get_str(raw, "mode", "none")))
    (isempty(mode) || mode == "none") && return (; mode = "none")
    mode in ("taylor_green", "uniform_velocity", "shear_flow", "vortex") ||
        throw(ArgumentError("Unsupported initialField mode '$mode'"))
    return (;
        mode = mode,
        U0 = _get_f64(raw, "U0", 1.0),
        L = max(1e-6, _get_f64(raw, "L", 1.0)),
        Re = _get_f64(raw, "Re", 100.0),
        Ma = max(1e-4, _get_f64(raw, "Ma", 0.1)),
        weaklyCompressible = _get_bool(raw, "weaklyCompressible", false),
        vx = _get_f64(raw, "vx", 0.0),
        vy = _get_f64(raw, "vy", 0.0),
        vz = _get_f64(raw, "vz", 0.0),
        cx = _get_f64(raw, "cx", 0.5),
        cy = _get_f64(raw, "cy", 0.5),
        radius = max(1e-6, _get_f64(raw, "radius", 0.25)),
    )
end

function _apply_initial_field(pts::AbstractVector, densities::AbstractVector, constants, dims::Int, ifield)
    ifield.mode == "none" && return (nothing, densities)
    n = length(pts)
    vels = Vector{SVector{dims, Float64}}(undef, n)
    rho_out = Float64.(densities)
    rho0 = Float64(constants.ρ₀)
    c0 = Float64(constants.c₀)
    p_bg = Float64(constants.BackgroundPressure)
    inv_B = 7.0 / max(rho0 * c0 * c0, 1e-12)

    if ifield.mode == "taylor_green"
        U0 = ifield.U0
        inv_L = 1.0 / ifield.L
        eps_wc = ifield.Ma * ifield.Ma
        nu_nd = (isfinite(ifield.Re) && ifield.Re > 0.0) ? (1.0 / ifield.Re) : 0.0
        wc = ifield.weaklyCompressible
        @inbounds for k in 1:n
            x = Float64(pts[k][1]) * inv_L
            y = Float64(pts[k][2]) * inv_L
            s2x, c2x = sin(2π * x), cos(2π * x)
            s2y, c2y = sin(2π * y), cos(2π * y)
            s4x, c4x = sin(4π * x), cos(4π * x)
            s4y, c4y = sin(4π * y), cos(4π * y)
            u0 = s2x * c2y
            v0 = -c2x * s2y
            p0 = 0.25 * (c4x + c4y)
            if wc
                c8x, c8y = cos(8π * x), cos(8π * y)
                u1 = nu_nd * π * s4x - (1.0 / 16.0) * s2x * c2y * (c4x - 5.0 * c4y + 5.0)
                v1 = nu_nd * π * s4y + (1.0 / 16.0) * c2x * s2y * (-5.0 * c4x + c4y + 5.0)
                p1 = (1.0 / 64.0) * (-5.0 * c4x - 5.0 * c4y + c8x + c8y + 12.0 * c4x * c4y - c8x * c4y - c4x * c8y)
                u = U0 * (u0 + eps_wc * u1)
                v = U0 * (v0 + eps_wc * v1)
                p = rho0 * U0 * U0 * (p0 + eps_wc * p1)
            else
                u = U0 * u0
                v = U0 * v0
                p = rho0 * U0 * U0 * p0
            end
            vels[k] = dims == 2 ? SVector{2, Float64}(u, v) : SVector{3, Float64}(u, v, 0.0)
            rho_p = rho0 * max(1.0 + (p - p_bg) * inv_B, 0.1)^(1.0 / 7.0)
            rho_out[k] = rho_out[k] + (rho_p - rho0)
        end
    elseif ifield.mode == "uniform_velocity"
        vvec = dims == 2 ? SVector{2, Float64}(ifield.vx, ifield.vy) : SVector{3, Float64}(ifield.vx, ifield.vy, ifield.vz)
        fill!(vels, vvec)
    elseif ifield.mode == "shear_flow"
        U0 = ifield.U0
        inv_L = 1.0 / ifield.L
        @inbounds for k in 1:n
            u = U0 * sin(2π * Float64(pts[k][2]) * inv_L)
            vels[k] = dims == 2 ? SVector{2, Float64}(u, 0.0) : SVector{3, Float64}(u, 0.0, 0.0)
        end
    elseif ifield.mode == "vortex"
        U0 = ifield.U0
        cx, cy = ifield.cx, ifield.cy
        rad = ifield.radius
        inv_2r2 = 1.0 / (2.0 * rad * rad)
        inv_r = 1.0 / rad
        @inbounds for k in 1:n
            dx_v = Float64(pts[k][1]) - cx
            dy_v = Float64(pts[k][2]) - cy
            fac = U0 * exp(-(dx_v * dx_v + dy_v * dy_v) * inv_2r2) * inv_r
            vels[k] = dims == 2 ? SVector{2, Float64}(-fac * dy_v, fac * dx_v) : SVector{3, Float64}(-fac * dy_v, fac * dx_v, 0.0)
        end
    end
    return (vels, rho_out)
end

@inline _support_cell(x::SVector{D}, H) where {D} = CartesianIndex(ntuple(d -> floor(Int, x[d] / H), Val(D)))

function _support_sum(x::SVector{D}, positions, volumes, heads, links, kernel, weight) where {D}
    cell = _support_cell(x, kernel.H)
    total = 0.0
    for offset in CartesianIndices(ntuple(_ -> -1:1, Val(D)))
        j = get(heads, cell + offset, 0)
        while j != 0
            r = positions[j] - x
            r² = dot(r, r)
            if r² < kernel.H^2
                total += volumes[j] * weight(kernel, sqrt(r²) * kernel.h⁻¹)
            end
            j = links[j]
        end
    end
    return total
end

# Stride only the queries. Every real particle (including the query itself)
# contributes its initial volume, even when it is absent from the preview.
function _kernel_completeness(positions::Vector{SVector{D, Float64}}, volumes, kernel, stride,
                              periodicity, weight, wrap_position) where {D}
    heads = Dict{CartesianIndex{D}, Int}()
    links = Vector{Int}(undef, length(positions))
    for i in eachindex(positions)
        if periodicity !== nothing
            positions[i] = wrap_position(positions[i], periodicity)
        end
        cell = _support_cell(positions[i], kernel.H)
        links[i] = get(heads, cell, 0)
        heads[cell] = i
    end
    values = Vector{Float64}(undef, cld(length(positions), stride))
    for (k, i) in enumerate(1:stride:length(positions))
        x = positions[i]
        total = _support_sum(x, positions, volumes, heads, links, kernel, weight)
        # _builder_periodicity requires spans > 2H, so each neighbour can
        # contribute through at most one image, including at box corners.
        if periodicity !== nothing
            p = periodicity
            if hasproperty(p, :axis)
                a = x[p.axis]
                if a - p.lower < kernel.H || p.upper - a < kernel.H
                    image = a - p.lower < kernel.H ? x - p.translation : x + p.translation
                    total += _support_sum(image, positions, volumes, heads, links, kernel, weight)
                end
            else
                ranges = ntuple(Val(D)) do d
                    x[d] - p.lower[d] < kernel.H ? (0:1) : p.upper[d] - x[d] < kernel.H ? (-1:0) : (0:0)
                end
                for shift in CartesianIndices(ranges)
                    iszero(shift) && continue
                    image = x + p.lengths .* SVector(Tuple(shift))
                    total += _support_sum(image, positions, volumes, heads, links, kernel, weight)
                end
            end
        end
        values[k] = total
    end
    return values
end

"""
    discretize_builder_case(spec::Dict)

Discretize a GUI case specification using `PolygonDrawing` + `ParticleGenerator`,
compute hydrostatic densities/pressures and optional mDBC ghost nodes, and
return a JSON-serializable summary and strided preview arrays. Set
`previewCompleteness = true` to include the dimensionless initial kernel sum
Σⱼ (ρ₀ Δxᴰ / ρⱼ) Wᵢⱼ for each preview particle, excluding mDBC ghost markers.
"""
function discretize_builder_case(spec::AbstractDict)
    root = _sph_root()
    PG = root.ParticleGenerator
    SG = root.SimulationGeometry
    SE = root.SimulationEquations

    res = _sample_spec_regions(spec; enforce_preview_budget = true)
    (; dims, dx, shapes_specs, geoms, regions, sampled, warnings, lattice_estimate, preview_skipped) = res
    T = _resolve_float_type(_get_str(spec, "floatType", "Float32"))
    sim_constants = _build_constants(root, spec, dims, Float64)
    density_settings = _density_settings(spec, sim_constants.ρ₀)
    ifield = _parse_initial_field(spec)
    sim_kernel = _build_kernel(root, spec, dims, Float64, dx)
    bmode_str = _get_str(spec, "boundaryMode", "NoMDBC")
    _resolve_boundary_mode(root, bmode_str) # validate
    shift_str = _get_str(spec, "shiftingMode", "NoShifting")
    ts_str = _resolve_time_stepping_name(spec)
    _build_time_stepping(root, spec) # validate timeStepping & ISPH parameters
    gpu_cfg = get(spec, "gpu", Dict{String, Any}())
    gpu_cfg isa AbstractDict || (gpu_cfg = Dict{String, Any}())
    double_pos = _get_bool(gpu_cfg, "doublePosition", false)
    r_sub = max(1, _get_int(gpu_cfg, "cellSubdivision", 1))

    if preview_skipped
        dom_lo = fill(Inf, dims)
        dom_hi = fill(-Inf, dims)
        fluid_lo_v = Inf
        fluid_hi_v = -Inf
        for r in regions
            blo, bhi = PG.geometry_bounds(r.geometry)
            for d in 1:dims
                dom_lo[d] = min(dom_lo[d], Float64(blo[d]))
                dom_hi[d] = max(dom_hi[d], Float64(bhi[d]))
            end
            if r.type == SG.Fluid
                fluid_lo_v = min(fluid_lo_v, Float64(blo[dims]))
                fluid_hi_v = max(fluid_hi_v, Float64(bhi[dims]))
            end
        end
        if !all(isfinite, dom_lo) || !all(isfinite, dom_hi)
            dom_lo = zeros(dims)
            dom_hi = dims == 2 ? [4.0, 3.0] : [4.0, 3.0, 1.0]
        end
        water_depth = isfinite(fluid_hi_v) && isfinite(fluid_lo_v) ? max(0.0, fluid_hi_v - fluid_lo_v) : 0.0
        recommended_c0 = if sim_constants.g > 0.0 && water_depth > 0.0
            round(max(16.0 * sqrt(sim_constants.g * water_depth), 10.0); digits = 2)
        else
            20.0
        end
        return Dict{String, Any}(
            "dimensions" => dims,
            "dx" => dx,
            "h" => Float64(sim_kernel.h),
            "H" => Float64(sim_kernel.H),
            "totalParticles" => 0,
            "stride" => 0,
            "previewCount" => 0,
            "previewSkipped" => true,
            "latticeEstimate" => lattice_estimate,
            "previewLimit" => MAX_PREVIEW_LATTICE_NODES,
            "typeCounts" => Dict("Fluid" => 0, "Fixed" => 0, "Moving" => 0, "Floating" => 0),
            "regionSummaries" => Any[],
            "bounds" => Dict("min" => dom_lo, "max" => dom_hi),
            "estimatedVramBytes" => 0,
            "recommendedC0" => recommended_c0,
            "warnings" => warnings,
            "particles" => Dict(
                "x" => Float64[], "y" => Float64[], "z" => Float64[],
                "type" => Int[], "group" => Int[], "rho" => Float64[], "pressure" => Float64[],
            ),
            "ghosts" => Dict("px" => Float64[], "py" => Float64[], "pz" => Float64[],
                             "gx" => Float64[], "gy" => Float64[], "gz" => Float64[]),
        )
    end

    if isempty(sampled)
        return Dict{String, Any}(
            "dimensions" => dims,
            "dx" => dx,
            "h" => Float64(sim_kernel.h),
            "H" => Float64(sim_kernel.H),
            "totalParticles" => 0,
            "stride" => 1,
            "previewCount" => 0,
            "previewSkipped" => false,
            "typeCounts" => Dict("Fluid" => 0, "Fixed" => 0, "Moving" => 0, "Floating" => 0),
            "regionSummaries" => Any[],
            "bounds" => Dict("min" => zeros(dims), "max" => dims == 2 ? [4.0, 3.0] : [4.0, 3.0, 1.0]),
            "estimatedVramBytes" => 0,
            "recommendedC0" => 20.0,
            "warnings" => warnings,
            "particles" => Dict(
                "x" => Float64[], "y" => Float64[], "z" => Float64[],
                "type" => Int[], "group" => Int[], "rho" => Float64[], "pressure" => Float64[],
            ),
            "ghosts" => Dict("px" => Float64[], "py" => Float64[], "pz" => Float64[],
                             "gx" => Float64[], "gy" => Float64[], "gz" => Float64[]),
        )
    end

    # Collect bounds & fluid height
    dom_lo = fill(Inf, dims)
    dom_hi = fill(-Inf, dims)
    fl_lo  = fill(Inf, dims)
    fl_hi  = fill(-Inf, dims)
    fluid_lo_v = Inf
    fluid_hi_v = -Inf
    fluid_geoms = Any[]
    total_n = 0
    bound_n = 0
    type_counts = Dict{String, Int}("Fluid" => 0, "Fixed" => 0, "Moving" => 0, "Floating" => 0)

    for (idx, reg) in enumerate(sampled)
        pts = reg.positions
        cnt = length(pts)
        total_n += cnt
        tname = string(reg.type)
        type_counts[tname] = get(type_counts, tname, 0) + cnt
        if reg.type == SG.Fluid
            push!(fluid_geoms, geoms[idx])
            for p in pts
                v = Float64(last(p))
                v < fluid_lo_v && (fluid_lo_v = v)
                v > fluid_hi_v && (fluid_hi_v = v)
                for d in 1:dims
                    c = Float64(p[d])
                    c < fl_lo[d] && (fl_lo[d] = c)
                    c > fl_hi[d] && (fl_hi[d] = c)
                    c < dom_lo[d] && (dom_lo[d] = c)
                    c > dom_hi[d] && (dom_hi[d] = c)
                end
            end
        else
            bound_n += cnt
            for p in pts
                for d in 1:dims
                    c = Float64(p[d])
                    c < dom_lo[d] && (dom_lo[d] = c)
                    c > dom_hi[d] && (dom_hi[d] = c)
                end
            end
        end
    end

    if total_n == 0
        dom_lo = zeros(dims)
        dom_hi = dims == 2 ? [4.0, 3.0] : [4.0, 3.0, 1.0]
        push!(warnings, "All regions produced 0 particles at dx = $dx. Check shape sizes and spacing.")
    end

    # Compute densities, pressures, and optional mDBC ghosts per region
    stride = total_n > MAX_PREVIEW_PARTICLES ? cld(total_n, MAX_PREVIEW_PARTICLES) : 1
    ghost_stride = bound_n > MAX_PREVIEW_GHOSTS ? cld(bound_n, MAX_PREVIEW_GHOSTS) : 1
    est_preview = total_n > 0 ? cld(total_n, stride) : 0
    completeness = _get_bool(spec, "previewCompleteness", false)
    positions = completeness ? Vector{SVector{dims, Float64}}(undef, total_n) : nothing
    volumes = completeness ? Vector{Float64}(undef, total_n) : nothing
    est_ghosts = (bmode_str != "NoMDBC" && bmode_str != "SalihBC" && bound_n > 0) ? cld(bound_n, ghost_stride) : 0

    px_out = Float64[]; sizehint!(px_out, est_preview)
    py_out = Float64[]; sizehint!(py_out, est_preview)
    pz_out = Float64[]; sizehint!(pz_out, est_preview)
    ty_out = Int[];     sizehint!(ty_out, est_preview)
    owners = Int[]; ghost_owners = Int[]
    gr_out = Int[];     sizehint!(gr_out, est_preview)
    rho_out = Float64[]; sizehint!(rho_out, est_preview)
    pr_out = Float64[];  sizehint!(pr_out, est_preview)
    g_px = Float64[]; sizehint!(g_px, est_ghosts)
    g_py = Float64[]; sizehint!(g_py, est_ghosts)
    g_pz = Float64[]; sizehint!(g_pz, est_ghosts)
    g_gx = Float64[]; sizehint!(g_gx, est_ghosts)
    g_gy = Float64[]; sizehint!(g_gy, est_ghosts)
    g_gz = Float64[]; sizehint!(g_gz, est_ghosts)
    region_summaries = Dict{String, Any}[]
    sizehint!(region_summaries, length(sampled))

    rho0 = Float64(sim_constants.ρ₀)
    c0   = Float64(sim_constants.c₀)
    inv_rho0 = inv(rho0)
    pbg  = Float64(sim_constants.BackgroundPressure)
    use_mdbc = bmode_str != "NoMDBC" && bmode_str != "SalihBC"

    global_idx = 0
    ghost_global_idx = 0
    max_fluid_density = -Inf

    for (idx, reg) in enumerate(sampled)
        sd = shapes_specs[idx]
        pts = reg.positions
        cnt = length(pts)
        gm = _get_int(sd, "groupMarker", idx)
        id_str = _get_str(sd, "id", "region_$idx")

        push!(region_summaries, Dict{String, Any}(
            "id" => id_str,
            "name" => reg.name,
            "type" => string(reg.type),
            "groupMarker" => gm,
            "count" => cnt,
        ))
        cnt == 0 && continue

        densities = _initial_densities(PG, pts, sd, reg.type == SG.Fluid, sim_constants, fluid_hi_v, density_settings)
        if reg.type == SG.Fluid
            if ifield.mode != "none"
                _, densities = _apply_initial_field(pts, densities, sim_constants, dims, ifield)
            end
            max_fluid_density = max(max_fluid_density, maximum(densities))
        end

        if completeness
            indices = (global_idx + 1):(global_idx + cnt)
            copyto!(positions, global_idx + 1, pts, 1, cnt)
            all(ρ -> isfinite(ρ) && ρ > 0, densities) || throw(ArgumentError("Kernel completeness requires positive finite densities."))
            volumes[indices] .= (rho0 * dx^dims) ./ densities
        end
        tcode = Int(UInt8(reg.type))
        for k in 1:cnt
            global_idx += 1
            if (global_idx - 1) % stride == 0
                p = pts[k]
                ρ = Float64(densities[k])
                P = Float64(SE.EquationOfStateGamma7(ρ, c0, rho0, inv_rho0, pbg))
                push!(px_out, Float64(p[1]))
                push!(py_out, Float64(p[2]))
                push!(pz_out, dims == 3 ? Float64(p[3]) : 0.0)
                push!(ty_out, tcode)
                push!(owners, idx)
                push!(gr_out, gm)
                push!(rho_out, ρ)
                push!(pr_out, P)
            end
        end

        if use_mdbc && reg.type != SG.Fluid
            if ghost_stride == 1
                ghosts = _compute_region_ghosts(sd, geoms[idx], pts, dims, dx, fluid_geoms, dom_lo, dom_hi, fl_lo, fl_hi)
                for k in 1:cnt
                    ghost_global_idx += 1
                    p = pts[k]
                    g = ghosts[k]
                    push!(ghost_owners, idx); push!(g_px, Float64(p[1]))
                    push!(g_py, Float64(p[2]))
                    push!(g_pz, dims == 3 ? Float64(p[3]) : 0.0)
                    push!(g_gx, Float64(g[1]))
                    push!(g_gy, Float64(g[2]))
                    push!(g_gz, dims == 3 ? Float64(g[3]) : 0.0)
                end
            else
                # Only compute mDBC ghosts for the strided subset shown in the preview.
                first_k = rem(ghost_stride - rem(ghost_global_idx, ghost_stride), ghost_stride) + 1
                if first_k <= cnt
                    sub_pts = pts[first_k:ghost_stride:cnt]
                    ghosts = _compute_region_ghosts(sd, geoms[idx], sub_pts, dims, dx, fluid_geoms, dom_lo, dom_hi, fl_lo, fl_hi)
                    for m in eachindex(sub_pts)
                        p = sub_pts[m]
                        g = ghosts[m]
                        push!(ghost_owners, idx); push!(g_px, Float64(p[1]))
                        push!(g_py, Float64(p[2]))
                        push!(g_pz, dims == 3 ? Float64(p[3]) : 0.0)
                        push!(g_gx, Float64(g[1]))
                        push!(g_gy, Float64(g[2]))
                        push!(g_gz, dims == 3 ? Float64(g[3]) : 0.0)
                    end
                end
                ghost_global_idx += cnt
            end
        end
    end

    water_depth = isfinite(fluid_hi_v) && isfinite(fluid_lo_v) ? max(0.0, fluid_hi_v - fluid_lo_v) : 0.0
    recommended_c0 = if sim_constants.g > 0.0 && water_depth > 0.0
        round(max(16.0 * sqrt(sim_constants.g * water_depth), 10.0); digits = 2)
    else
        20.0
    end
    if type_counts["Fluid"] == 0 && total_n > 0 && !_allows_dry_inlet(spec)
        push!(warnings, "No Fluid particles generated — add a Fluid region before running.")
    end
    if sim_constants.g > 0.0 && water_depth > 0.0 && c0 < 10.0 * sqrt(sim_constants.g * water_depth)
        push!(warnings, "c₀ = $(round(c0; digits=1)) m/s may be too low for water depth $(round(water_depth; digits=2)) m (recommended ≥ $(recommended_c0) m/s).")
    end

    est_vram = _estimate_vram_bytes(total_n, bound_n, dims, T, double_pos, bmode_str,
                                    shift_str, ts_str, Float64(sim_kernel.H), r_sub, dom_lo, dom_hi)

    particles = Dict{String, Any}(
        "owner" => owners, "x" => px_out, "y" => py_out, "z" => pz_out,
        "type" => ty_out, "group" => gr_out, "rho" => rho_out, "pressure" => pr_out,
    )
    if completeness
        particles["completeness"] = _kernel_completeness(positions, volumes, sim_kernel, stride,
            _builder_periodicity(spec, dims, sim_kernel), root.SPHKernels.Wᵢⱼ, root.PeriodicBoundaries.wrap_periodic_position)
    end
    return Dict{String, Any}(
        "dimensions" => dims,
        "dx" => dx,
        "h" => Float64(sim_kernel.h),
        "H" => Float64(sim_kernel.H),
        "totalParticles" => total_n,
        "highestFluidElevation" => isfinite(fluid_hi_v) ? fluid_hi_v : nothing,
        "maxInitialDensity" => isfinite(max_fluid_density) ? max_fluid_density : nothing,
        "stride" => stride,
        "previewCount" => length(px_out),
        "previewSkipped" => false,
        "typeCounts" => type_counts,
        "regionSummaries" => region_summaries,
        "bounds" => Dict("min" => dom_lo, "max" => dom_hi),
        "estimatedVramBytes" => est_vram,
        "recommendedC0" => recommended_c0,
        "warnings" => warnings,
        "particles" => particles,
        "ghosts" => Dict(
            "owner" => ghost_owners, "px" => g_px, "py" => g_py, "pz" => g_pz,
            "gx" => g_gx, "gy" => g_gy, "gz" => g_gz,
        ),
    )
end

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
    visc_expr = if vtype == "ArtificialViscosity"
        bf = _get_f64(vd, "boundaryFactor", 1.0)
        bf_kw = abs(bf - 1.0) > 1e-12 ? "; boundary_factor = $(_fmt_num(bf))" : ""
        "ArtificialViscosity(α = $(_fmt_num(_get_f64(vd, "alpha", 0.02)))$bf_kw)"
    elseif vtype == "Laminar"
        "Laminar(ν₀ = $nu0_expr)"
    elseif vtype == "LaminarSPS"
        "LaminarSPS(ν₀ = $nu0_expr; SmagorinskyConstant = $(_fmt_num(_get_f64(vd, "smagorinsky", 0.12))), BlinConstant = $(_fmt_num(_get_f64(vd, "blin", 0.0066))))"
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

# ------------------------------------------------------------------------------
# 6. Starter Case Templates (7 ready-to-edit presets)
# ------------------------------------------------------------------------------
function _base_gpu_cfg(; double_pos = false, tic = false, r_sub = 1, rx_sub = 4, grid_cells = false)
    return Dict{String, Any}(
        "cellSubdivision" => r_sub,
        "dualGPU" => false,
        "xCellSubdivision" => rx_sub,
        "useGraph" => true,
        "doublePosition" => double_pos,
        "originShift" => true,
        "tensileInstabilityControl" => tic,
        "exportSingleVTKHDF" => true,
        "exportGridCells" => grid_cells,
        "outputVariables" => ["Velocity", "Pressure", "Density", "Type", "GroupMarker"],
    )
end

function _base_constants(; rho0 = 1000.0, g = 9.81, c0 = 35.0, gamma = 7.0,
                           cfl = 0.2, delta_phi = 0.1, p_bg = 0.0)
    return Dict{String, Any}(
        "rho0" => rho0,
        "g" => g,
        "c0" => c0,
        "gamma" => gamma,
        "CFL" => cfl,
        "deltaPhi" => delta_phi,
        "backgroundPressure" => p_bg,
    )
end

"""
    builder_templates() -> Vector{Dict{String, Any}}

Return starter case presets for the GUI Case Builder.
"""
function builder_templates()
    templates = Dict{String, Any}[
        # 1. 2D Dam Break (mDBC)
        Dict{String, Any}(
            "id" => "dam_break_2d",
            "title" => "2D Dam Break (mDBC)",
            "description" => "Classic 2D dam break in an open tank with hydrostatic water column, SimpleMDBC walls, and impact/wave probes.",
            "spec" => Dict{String, Any}(
                "simulationName" => "DamBreak2D",
                "dimensions" => 2,
                "floatType" => "Float32",
                "dx" => 0.02,
                "simulationTime" => 1.6,
                "outputTimes" => 0.01,
                "saveLocation" => "",
                "constants" => _base_constants(; c0 = 35.0, cfl = 0.2),
                "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.3, "h" => nothing),
                "boundaryMode" => "SimpleMDBC",
                "viscosity" => Dict{String, Any}("type" => "ArtificialViscosity", "alpha" => 0.02, "boundaryFactor" => 1.0, "nu0" => 1e-6, "smagorinsky" => 0.12, "blin" => 0.0066),
                "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
                "shiftingMode" => "NoShifting",
                "timeStepping" => "SymplecticTimeStepping",
                "gpu" => _base_gpu_cfg(),
                "shapes" => Any[
                    Dict{String, Any}(
                        "id" => "tank", "name" => "Tank", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "polyline",
                        "points" => Any[[0.0, 1.0], [0.0, 0.0], [1.6, 0.0], [1.6, 1.0]],
                        "thickness" => 0.06, "side" => "right", "closed" => false,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "water", "name" => "WaterColumn", "type" => "Fluid", "groupMarker" => 2,
                        "kind" => "rectangle", "x" => 0.0, "y" => 0.0, "width" => 0.6, "height" => 0.3,
                        "angle" => 0.0, "centered" => false,
                        "sampling" => "lattice", "includeSurface" => false, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => true, "waterLevel" => nothing,
                    ),
                ],
                "probes" => Any[
                    Dict{String, Any}("id" => "p1", "name" => "P1_Wall", "probeType" => "pressure", "x" => 1.56, "y" => 0.06, "z" => 0.0, "radius" => nothing),
                    Dict{String, Any}("id" => "h1", "name" => "H1_Mid", "probeType" => "water_column", "x" => 0.9, "y" => 0.0, "z" => 0.0, "radius" => nothing),
                    Dict{String, Any}("id" => "h2", "name" => "H2_Far", "probeType" => "water_column", "x" => 1.3, "y" => 0.0, "z" => 0.0, "radius" => nothing),
                ],
            ),
        ),

        # 2. 2D Still Wedge Tank
        Dict{String, Any}(
            "id" => "still_wedge_2d",
            "title" => "2D Still Wedge Tank",
            "description" => "Hydrostatic still tank with a central 45° triangular wedge obstacle, UpdatedMDBC, and pressure sensors.",
            "spec" => Dict{String, Any}(
                "simulationName" => "StillWedge2D",
                "dimensions" => 2,
                "floatType" => "Float32",
                "dx" => 0.02,
                "simulationTime" => 2.0,
                "outputTimes" => 0.02,
                "saveLocation" => "",
                "constants" => _base_constants(; c0 = 42.5, cfl = 0.2),
                "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.2, "h" => nothing),
                "boundaryMode" => "UpdatedMDBC",
                "viscosity" => Dict{String, Any}("type" => "ArtificialViscosity", "alpha" => 0.01, "boundaryFactor" => 1.0, "nu0" => 1e-6, "smagorinsky" => 0.12, "blin" => 0.0066),
                "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
                "shiftingMode" => "NoShifting",
                "timeStepping" => "SymplecticTimeStepping",
                "gpu" => _base_gpu_cfg(),
                "shapes" => Any[
                    Dict{String, Any}(
                        "id" => "tank", "name" => "Tank", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "polyline",
                        "points" => Any[[0.0, 0.7], [0.0, 0.0], [2.2, 0.0], [2.2, 0.7]],
                        "thickness" => 0.06, "side" => "right", "closed" => false,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "wedge", "name" => "Wedge", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "polygon",
                        "vertices" => Any[[0.84, 0.0], [1.36, 0.0], [1.10, 0.26]],
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "water", "name" => "Water", "type" => "Fluid", "groupMarker" => 2,
                        "kind" => "rectangle", "x" => 0.0, "y" => 0.0, "width" => 2.2, "height" => 0.5,
                        "angle" => 0.0, "centered" => false,
                        "sampling" => "lattice", "includeSurface" => false, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => true, "waterLevel" => nothing,
                    ),
                ],
                "probes" => Any[
                    Dict{String, Any}("id" => "p_floor", "name" => "P_Floor", "probeType" => "pressure", "x" => 0.45, "y" => 0.04, "z" => 0.0, "radius" => nothing),
                    Dict{String, Any}("id" => "p_wedge", "name" => "P_Apex", "probeType" => "pressure", "x" => 1.10, "y" => 0.30, "z" => 0.0, "radius" => nothing),
                ],
            ),
        ),

        # 3. 2D Sloped Beach Wave Flume
        Dict{String, Any}(
            "id" => "wave_tank_2d",
            "title" => "2D Sloped Beach Wave Flume",
            "description" => "Wave flume with a moving piston wavemaker, 1:4 sloping beach, and three wave elevation gauges.",
            "spec" => Dict{String, Any}(
                "simulationName" => "WaveTank2D",
                "dimensions" => 2,
                "floatType" => "Float32",
                "dx" => 0.02,
                "simulationTime" => 4.0,
                "outputTimes" => 0.02,
                "saveLocation" => "",
                "constants" => _base_constants(; c0 = 30.0, cfl = 0.2),
                "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.2, "h" => nothing),
                "boundaryMode" => "NoMDBC",
                "viscosity" => Dict{String, Any}("type" => "ArtificialViscosity", "alpha" => 0.02, "boundaryFactor" => 0.0, "nu0" => 1e-6, "smagorinsky" => 0.12, "blin" => 0.0066),
                "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
                "shiftingMode" => "NoShifting",
                "timeStepping" => "SymplecticTimeStepping",
                "gpu" => _base_gpu_cfg(),
                "shapes" => Any[
                    Dict{String, Any}(
                        "id" => "flume", "name" => "FlumeBeach", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "polyline",
                        "points" => Any[[0.0, 0.9], [0.0, 0.0], [3.0, 0.0], [5.0, 0.55], [5.0, 0.9]],
                        "thickness" => 0.06, "side" => "right", "closed" => false,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "piston", "name" => "Piston", "type" => "Moving", "groupMarker" => 3,
                        "kind" => "rectangle", "x" => 0.14, "y" => 0.02, "width" => 0.06, "height" => 0.80,
                        "angle" => 0.0, "centered" => false,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => false, "waterLevel" => nothing,
                        "motion" => Dict{String, Any}(
                            "velocity" => 0.45, "startTime" => 0.2, "duration" => 1.2,
                            "dirX" => 1.0, "dirY" => 0.0, "dirZ" => 0.0, "moveParticles" => true,
                        ),
                    ),
                    Dict{String, Any}(
                        "id" => "water", "name" => "Water", "type" => "Fluid", "groupMarker" => 2,
                        "kind" => "polygon",
                        "vertices" => Any[[0.20, 0.0], [3.0, 0.0], [4.45, 0.40], [0.20, 0.40]],
                        "sampling" => "lattice", "includeSurface" => false, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => true, "waterLevel" => nothing,
                    ),
                ],
                "probes" => Any[
                    Dict{String, Any}("id" => "wg1", "name" => "WG1", "probeType" => "water_column", "x" => 1.2, "y" => 0.0, "z" => 0.0, "radius" => nothing),
                    Dict{String, Any}("id" => "wg2", "name" => "WG2", "probeType" => "water_column", "x" => 2.4, "y" => 0.0, "z" => 0.0, "radius" => nothing),
                    Dict{String, Any}("id" => "wg3", "name" => "WG3", "probeType" => "water_column", "x" => 3.6, "y" => 0.16, "z" => 0.0, "radius" => nothing),
                ],
            ),
        ),

        # 4. 2D Floating Cylinder (conforming)
        Dict{String, Any}(
            "id" => "floating_cylinder_2d",
            "title" => "2D Floating Cylinder",
            "description" => "Conforming-sampled buoyant cylinder half-submerged in a 2D tank with LaminarSPS viscosity.",
            "spec" => Dict{String, Any}(
                "simulationName" => "FloatingCylinder2D",
                "dimensions" => 2,
                "floatType" => "Float32",
                "dx" => 0.025,
                "simulationTime" => 4.0,
                "outputTimes" => 0.02,
                "saveLocation" => "",
                "constants" => _base_constants(; c0 = 35.0, cfl = 0.2),
                "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.2, "h" => nothing),
                "boundaryMode" => "NoMDBC",
                "viscosity" => Dict{String, Any}("type" => "LaminarSPS", "alpha" => 0.01, "boundaryFactor" => 1.0, "nu0" => 1e-6, "smagorinsky" => 0.12, "blin" => 0.0066),
                "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
                "shiftingMode" => "NoShifting",
                "timeStepping" => "SingleNeighborTimeStepping",
                "gpu" => _base_gpu_cfg(),
                "shapes" => Any[
                    Dict{String, Any}(
                        "id" => "cyl", "name" => "Cylinder", "type" => "Floating", "groupMarker" => 3,
                        "kind" => "circle", "cx" => 1.5, "cy" => 1.2, "radius" => 0.25, "n" => 64,
                        "sampling" => "conforming", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => false, "waterLevel" => nothing,
                        "floating" => Dict{String, Any}("relativeWeight" => 0.65, "pauseTime" => 0.3),
                    ),
                    Dict{String, Any}(
                        "id" => "tank", "name" => "Tank", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "polyline",
                        "points" => Any[[0.0, 1.8], [0.0, 0.0], [3.0, 0.0], [3.0, 1.8]],
                        "thickness" => 0.075, "side" => "right", "closed" => false,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "water", "name" => "Water", "type" => "Fluid", "groupMarker" => 2,
                        "kind" => "rectangle", "x" => 0.0, "y" => 0.0, "width" => 3.0, "height" => 1.2,
                        "angle" => 0.0, "centered" => false,
                        "sampling" => "lattice", "includeSurface" => false, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => true, "waterLevel" => nothing,
                    ),
                ],
                "probes" => Any[
                    Dict{String, Any}("id" => "wg_l", "name" => "WG_Left", "probeType" => "water_column", "x" => 0.6, "y" => 0.0, "z" => 0.0, "radius" => nothing),
                    Dict{String, Any}("id" => "wg_r", "name" => "WG_Right", "probeType" => "water_column", "x" => 2.4, "y" => 0.0, "z" => 0.0, "radius" => nothing),
                ],
            ),
        ),

        # 5. 2D Lid-Driven Cavity
        Dict{String, Any}(
            "id" => "lid_driven_cavity_2d",
            "title" => "2D Lid-Driven Cavity (Re=100)",
            "description" => "Zero-gravity Re=100 cavity with velocity-only moving lid, SimpleMDBC, ConsistentShifting, RK4, and centerline velocity probes.",
            "spec" => Dict{String, Any}(
                "simulationName" => "LidDrivenCavity2D",
                "dimensions" => 2,
                "floatType" => "Float32",
                "dx" => 0.02,
                "simulationTime" => 10.0,
                "outputTimes" => 0.05,
                "saveLocation" => "",
                "constants" => _base_constants(; rho0 = 1000.0, g = 0.0, c0 = 10.0, cfl = 0.2),
                "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.3, "h" => nothing),
                "boundaryMode" => "SimpleMDBC",
                "viscosity" => Dict{String, Any}("type" => "Laminar", "alpha" => 0.01, "boundaryFactor" => 1.0, "nu0" => 0.01, "smagorinsky" => 0.12, "blin" => 0.0066),
                "densityDiffusion" => Dict{String, Any}("type" => "ZeroGravityLinearDensityDiffusion"),
                "shiftingMode" => "ConsistentShifting",
                "timeStepping" => "RK4TimeStepping",
                "gpu" => _base_gpu_cfg(; double_pos = true, tic = true),
                "shapes" => Any[
                    Dict{String, Any}(
                        "id" => "walls", "name" => "Walls", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "polyline",
                        "points" => Any[[0.0, 1.0], [0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
                        "thickness" => 0.06, "side" => "right", "closed" => false,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "lid", "name" => "MovingLid", "type" => "Moving", "groupMarker" => 2,
                        "kind" => "polyline",
                        "points" => Any[[-0.06, 1.0], [1.06, 1.0]],
                        "thickness" => 0.06, "side" => "left", "closed" => false,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => false, "waterLevel" => nothing,
                        "motion" => Dict{String, Any}(
                            "velocity" => 1.0, "startTime" => 0.0, "duration" => 10.0,
                            "dirX" => 1.0, "dirY" => 0.0, "dirZ" => 0.0, "moveParticles" => false,
                        ),
                    ),
                    Dict{String, Any}(
                        "id" => "fluid", "name" => "CavityFluid", "type" => "Fluid", "groupMarker" => 3,
                        "kind" => "rectangle", "x" => 0.0, "y" => 0.0, "width" => 1.0, "height" => 1.0,
                        "angle" => 0.0, "centered" => false,
                        "sampling" => "lattice", "includeSurface" => false, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.4, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                ],
                "probes" => Any[
                    Dict{String, Any}("id" => "u_top", "name" => "U_Top", "probeType" => "velocity", "x" => 0.5, "y" => 0.85, "z" => 0.0, "radius" => nothing),
                    Dict{String, Any}("id" => "u_mid", "name" => "U_Center", "probeType" => "velocity", "x" => 0.5, "y" => 0.5, "z" => 0.0, "radius" => nothing),
                    Dict{String, Any}("id" => "u_bot", "name" => "U_Bottom", "probeType" => "velocity", "x" => 0.5, "y" => 0.15, "z" => 0.0, "radius" => nothing),
                ],
            ),
        ),

        # 6. 3D Dam Break with Box Obstacle
        Dict{String, Any}(
            "id" => "dam_break_3d",
            "title" => "3D Dam Break with Obstacle",
            "description" => "3D prism-extruded dam break impacting a box obstacle (MARIN-inspired), UpdatedMDBC, and impact/height probes.",
            "spec" => Dict{String, Any}(
                "simulationName" => "DamBreak3DObstacle",
                "dimensions" => 3,
                "floatType" => "Float32",
                "dx" => 0.04,
                "simulationTime" => 2.0,
                "outputTimes" => 0.02,
                "saveLocation" => "",
                "constants" => _base_constants(; c0 = 35.0, cfl = 0.2),
                "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.3, "h" => nothing),
                "boundaryMode" => "UpdatedMDBC",
                "viscosity" => Dict{String, Any}("type" => "ArtificialViscosity", "alpha" => 0.01, "boundaryFactor" => 0.0, "nu0" => 1e-6, "smagorinsky" => 0.12, "blin" => 0.0066),
                "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
                "shiftingMode" => "NoShifting",
                "timeStepping" => "SymplecticTimeStepping",
                "gpu" => _base_gpu_cfg(; r_sub = 1, rx_sub = 4),
                "shapes" => Any[
                    Dict{String, Any}(
                        "id" => "walls", "name" => "TankWalls", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "polyline",
                        "points" => Any[[0.0, 0.0], [1.6, 0.0], [1.6, 0.6], [0.0, 0.6]],
                        "thickness" => 0.08, "side" => "outward", "closed" => true,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => -0.08, "zMax" => 0.60, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "floor", "name" => "TankFloor", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "rectangle", "x" => -0.08, "y" => -0.08, "width" => 1.76, "height" => 0.76,
                        "angle" => 0.0, "centered" => false,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => -0.08, "zMax" => 0.0, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "obstacle", "name" => "BoxObstacle", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "rectangle", "x" => 1.08, "y" => 0.18, "width" => 0.16, "height" => 0.24,
                        "angle" => 0.0, "centered" => false,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.16, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "water", "name" => "WaterBlock", "type" => "Fluid", "groupMarker" => 2,
                        "kind" => "rectangle", "x" => 0.0, "y" => 0.0, "width" => 0.60, "height" => 0.60,
                        "angle" => 0.0, "centered" => false,
                        "sampling" => "lattice", "includeSurface" => false, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.36, "hydrostatic" => true, "waterLevel" => nothing,
                    ),
                ],
                "probes" => Any[
                    Dict{String, Any}("id" => "p1", "name" => "P1_Impact", "probeType" => "pressure", "x" => 1.04, "y" => 0.30, "z" => 0.04, "radius" => nothing),
                    Dict{String, Any}("id" => "h1", "name" => "H1_Channel", "probeType" => "water_column", "x" => 0.90, "y" => 0.30, "z" => 0.0, "radius" => nothing),
                    Dict{String, Any}("id" => "h2", "name" => "H2_Reservoir", "probeType" => "water_column", "x" => 0.30, "y" => 0.30, "z" => 0.0, "radius" => nothing),
                ],
            ),
        ),

        # 7. Blank 2D Canvas
        Dict{String, Any}(
            "id" => "blank_2d",
            "title" => "Blank 2D Canvas (4m × 3m)",
            "description" => "Clean empty 4 m × 3 m coordinate grid ready to draw custom SPH geometry from scratch.",
            "spec" => Dict{String, Any}(
                "simulationName" => "CustomCase2D",
                "dimensions" => 2,
                "floatType" => "Float32",
                "dx" => 0.02,
                "simulationTime" => 2.0,
                "outputTimes" => 0.02,
                "saveLocation" => "",
                "constants" => _base_constants(; c0 = 35.0, cfl = 0.2),
                "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.3, "h" => nothing),
                "boundaryMode" => "NoMDBC",
                "viscosity" => Dict{String, Any}("type" => "ArtificialViscosity", "alpha" => 0.02, "boundaryFactor" => 1.0, "nu0" => 1e-6, "smagorinsky" => 0.12, "blin" => 0.0066),
                "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
                "shiftingMode" => "NoShifting",
                "timeStepping" => "SymplecticTimeStepping",
                "gpu" => _base_gpu_cfg(),
                "shapes" => Any[],
                "probes" => Any[],
            ),
        ),

        # 8. 3D Still Tank (Open Box)
        Dict{String, Any}(
            "id" => "still_tank_3d",
            "title" => "3D Still Tank (Open Box)",
            "description" => "3D open rectangular tank with floor, walls, hydrostatic water box, and a floor pressure sensor.",
            "spec" => Dict{String, Any}(
                "simulationName" => "StillTank3D",
                "dimensions" => 3,
                "floatType" => "Float32",
                "dx" => 0.04,
                "simulationTime" => 1.5,
                "outputTimes" => 0.02,
                "saveLocation" => "",
                "constants" => _base_constants(; c0 = 25.0, cfl = 0.2),
                "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.2, "h" => nothing),
                "boundaryMode" => "NoMDBC",
                "viscosity" => Dict{String, Any}("type" => "ArtificialViscosity", "alpha" => 0.02, "boundaryFactor" => 1.0, "nu0" => 1e-6, "smagorinsky" => 0.12, "blin" => 0.0066),
                "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
                "shiftingMode" => "NoShifting",
                "timeStepping" => "SymplecticTimeStepping",
                "gpu" => _base_gpu_cfg(),
                "shapes" => Any[
                    Dict{String, Any}(
                        "id" => "floor3d", "name" => "TankFloor", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "rectangle", "x" => -0.08, "y" => -0.08, "width" => 1.36, "height" => 0.96,
                        "angle" => 0.0, "centered" => false,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => -0.08, "zMax" => 0.0, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "walls3d", "name" => "TankWalls", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "polyline",
                        "points" => Any[[0.0, 0.0], [1.2, 0.0], [1.2, 0.8], [0.0, 0.8]],
                        "thickness" => 0.08, "side" => "outward", "closed" => true,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.6, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "water3d", "name" => "WaterBox", "type" => "Fluid", "groupMarker" => 2,
                        "kind" => "rectangle", "x" => 0.0, "y" => 0.0, "width" => 1.2, "height" => 0.8,
                        "angle" => 0.0, "centered" => false,
                        "sampling" => "lattice", "includeSurface" => false, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.36, "hydrostatic" => true, "waterLevel" => nothing,
                    ),
                ],
                "probes" => Any[
                    Dict{String, Any}("id" => "p3d_floor", "name" => "P_Floor", "probeType" => "pressure", "x" => 0.6, "y" => 0.4, "z" => 0.04, "radius" => nothing),
                ],
            ),
        ),

        # 9. 3D Dam Break with STL Boat Hull
        Dict{String, Any}(
            "id" => "stl_hull_3d",
            "title" => "3D Dam Break with STL Boat Hull",
            "description" => "3D dam break impacting a pre-loaded *.STL boat hull (principal_hull.stl) discretized directly into particles.",
            "spec" => Dict{String, Any}(
                "simulationName" => "STLHullDamBreak3D",
                "dimensions" => 3,
                "floatType" => "Float32",
                "dx" => 0.03,
                "simulationTime" => 2.0,
                "outputTimes" => 0.02,
                "saveLocation" => "",
                "constants" => _base_constants(; c0 = 30.0, cfl = 0.2),
                "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.2, "h" => nothing),
                "boundaryMode" => "NoMDBC",
                "viscosity" => Dict{String, Any}("type" => "ArtificialViscosity", "alpha" => 0.02, "boundaryFactor" => 1.0, "nu0" => 1e-6, "smagorinsky" => 0.12, "blin" => 0.0066),
                "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
                "shiftingMode" => "NoShifting",
                "timeStepping" => "SymplecticTimeStepping",
                "gpu" => _base_gpu_cfg(),
                "shapes" => Any[
                    Dict{String, Any}(
                        "id" => "floor_stl3d", "name" => "TankFloor", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "rectangle", "x" => -0.06, "y" => -0.06, "width" => 2.32, "height" => 0.92,
                        "angle" => 0.0, "centered" => false,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => -0.06, "zMax" => 0.0, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "walls_stl3d", "name" => "TankWalls", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "polyline",
                        "points" => Any[[0.0, 0.0], [2.2, 0.0], [2.2, 0.8], [0.0, 0.8]],
                        "thickness" => 0.06, "side" => "outward", "closed" => true,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.7, "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "hull_stl3d", "name" => "BoatHullSTL", "type" => "Fixed", "groupMarker" => 1,
                        "kind" => "stl",
                        "path" => normpath(joinpath(@__DIR__, "..", "example", "data", "current_hull", "principal_hull.stl")),
                        "scale" => 1.0,
                        "tx" => 1.35, "ty" => 0.40, "tz" => 0.08,
                        "rx" => 0.0, "ry" => 0.0, "rz" => 0.0,
                        "checkClosed" => true,
                        "sampling" => "lattice", "includeSurface" => true, "offset" => 0.0,
                        "layers" => nothing, "iterations" => 30,
                        "triangleCount" => 2478,
                        "stlBounds" => Dict{String, Any}(
                            "min" => Any[-0.509424, -0.127808, 0.022770],
                            "max" => Any[0.540039, 0.127808, 0.173844],
                        ),
                        "hydrostatic" => false, "waterLevel" => nothing,
                    ),
                    Dict{String, Any}(
                        "id" => "water_stl3d", "name" => "WaterColumn", "type" => "Fluid", "groupMarker" => 2,
                        "kind" => "rectangle", "x" => 0.0, "y" => 0.0, "width" => 0.65, "height" => 0.8,
                        "angle" => 0.0, "centered" => false,
                        "sampling" => "lattice", "includeSurface" => false, "offset" => 0.0,
                        "zMin" => 0.0, "zMax" => 0.45, "hydrostatic" => true, "waterLevel" => nothing,
                    ),
                ],
                "probes" => Any[
                    Dict{String, Any}("id" => "p_bow", "name" => "P_Bow", "probeType" => "pressure", "x" => 0.82, "y" => 0.40, "z" => 0.14, "radius" => nothing),
                    Dict{String, Any}("id" => "h_mid", "name" => "H_Mid", "probeType" => "water_column", "x" => 0.75, "y" => 0.40, "z" => 0.0, "radius" => nothing),
                ],
            ),
        ),

        # 10. Blank 3D Canvas
        Dict{String, Any}(
            "id" => "blank_3d",
            "title" => "Blank 3D Canvas (2m × 1m × 0.8m)",
            "description" => "Clean empty 3D workspace ready to build custom 3D SPH cases with Plan/Front/Side/3D views and Quick 3D Builders.",
            "spec" => Dict{String, Any}(
                "simulationName" => "CustomCase3D",
                "dimensions" => 3,
                "floatType" => "Float32",
                "dx" => 0.04,
                "simulationTime" => 2.0,
                "outputTimes" => 0.02,
                "saveLocation" => "",
                "constants" => _base_constants(; c0 = 30.0, cfl = 0.2),
                "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.2, "h" => nothing),
                "boundaryMode" => "NoMDBC",
                "viscosity" => Dict{String, Any}("type" => "ArtificialViscosity", "alpha" => 0.02, "boundaryFactor" => 1.0, "nu0" => 1e-6, "smagorinsky" => 0.12, "blin" => 0.0066),
                "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
                "shiftingMode" => "NoShifting",
                "timeStepping" => "SymplecticTimeStepping",
                "gpu" => _base_gpu_cfg(),
                "shapes" => Any[],
                "probes" => Any[],
            ),
        ),
    ]
    for jet in (false, true)
        spec = deepcopy(first(templates)["spec"])
        spec["simulationName"] = jet ? "InletJet2D" : "InletChannel2D"
        spec["boundaryMode"] = jet ? "SimpleMDBC" : "NoMDBC"
        spec["simulationTime"] = 0.5
        spec["probes"] = Any[]
        wall, water = spec["shapes"]
        merge!(wall, Dict("name" => "Floor", "groupMarker" => 10,
            "points" => [[-0.16, 0.0], [1.16, 0.0]], "thickness" => 0.08))
        merge!(water, Dict("name" => "Initial fluid", "groupMarker" => 1,
            "x" => jet ? 0.42 : 0.02, "y" => jet ? 0.3 : 0.02,
            "width" => jet ? 0.16 : 0.96, "height" => 0.18,
            "includeSurface" => true, "hydrostatic" => !jet, "waterLevel" => nothing))
        spec["inlet"] = Dict{String,Any}("mode" => jet ? "jet" : "channel",
            "left" => 0.0, "right" => 1.0, "velocity" => 0.5, "inletLayers" => 6,
            "outletLayers" => 8, "level" => 0.2, "firstHeight" => 0.02, "hydrostatic" => true,
            "nozzleMin" => 0.42, "nozzleMax" => 0.58, "height" => 0.5, "outletHeight" => 0.16)
        push!(templates, Dict("id" => jet ? "inlet_jet_2d" : "inlet_channel_2d",
            "title" => jet ? "2D Inlet · Downward jet" : "2D Inlet · Open channel",
            "description" => "Prescribed inlet velocity with generated outlet buffers.", "spec" => spec))
    end
    spray = deepcopy(only(t["spec"] for t in templates if t["id"] == "dam_break_3d"))
    spray["simulationName"] = "SpinningSpray3D"
    spray["boundaryMode"] = "NoMDBC"
    spray["simulationTime"] = 0.6
    spray["probes"] = Any[]
    filter!(s -> s["id"] in ("walls", "floor", "water"), spray["shapes"])
    water = only(s for s in spray["shapes"] if s["id"] == "water")
    merge!(water, Dict("name" => "Shallow pool", "width" => 1.6, "zMax" => 0.12))
    spray["inlet"] = Dict{String,Any}("mode" => "spinning", "hubX" => 0.8, "hubY" => 0.3,
        "hubZ" => 0.32, "armRadius" => 0.12, "rpm" => 60.0, "diameter" => 0.08,
        "velocity" => 1.5, "nozzles" => 2, "elevation" => 45.0, "phase" => 0.0)
    push!(templates, Dict("id" => "spinning_spray_3d", "title" => "3D Inlet · Spinning spray",
        "description" => "Two rotating nozzles above a shallow pool.", "spec" => spray))
    refined = deepcopy(only(t["spec"] for t in templates if t["id"] == "dam_break_2d"))
    refined["simulationName"] = "RefinedDamBreak2D"
    empty!(refined["probes"])
    refined["boundaryMode"] = "NoMDBC"
    refined["refinement"] = Any[Dict("lower"=>[0.15,0.05], "upper"=>[0.52,0.45], "ratio"=>2)]
    push!(templates, Dict("id"=>"refined_dam_break_2d", "title"=>"2D Dam Break · Local Refinement",
        "description"=>"Open Scene to edit the 2× refinement box. No measurement probes.", "spec"=>refined))
    tank = deepcopy(only(t["spec"] for t in templates if t["id"] == "wave_tank_2d"))
    tank["simulationName"] = "RegularWavePaddle2D"
    tank["simulationTime"] = 8.0
    paddle = only(s for s in tank["shapes"] if s["id"] == "piston")
    paddle["motion"] = Dict{String,Any}("mode"=>"prescribed", "wavePaddle"=>true, "waveHeight"=>0.06,
        "wavePeriod"=>1.2, "waveDepth"=>0.4, "waveRamp"=>1.2, "waveOrder"=>2,
        "waveDirection"=>"+X", "startTime"=>0.0, "duration"=>8.0)
    push!(templates, Dict("id"=>"wave_paddle_2d", "title"=>"2D Wave Paddle · Regular Waves",
        "description"=>"Second-order piston with a sloping beach and three wave gauges.", "spec"=>tank))
    for t in templates
        haskey(t, "category") || (t["category"] = "starter")
    end
    append!(templates, _spheric_validation_templates())
    base_templates = copy(templates)
    append!(templates, _isph_ported_templates(base_templates))
    append!(templates, _wcsph_salih_ported_templates(base_templates))
    return templates
end

const MAX_BUILDER_ISPH_BATCH = 5
const MAX_BUILDER_WCSPH_BATCH = 5

function _isph_ported_templates(base_templates::AbstractVector)
    enclosed_ids = Set(("lid_driven_cavity_2d", "spheric_test_03", "spheric_test_06", "spheric_test_22"))
    ported = Dict{String, Any}[]
    for t in base_templates
        base_id = _get_str(t, "id", "")
        raw_spec = get(t, "spec", nothing)
        raw_spec isa AbstractDict || continue
        shapes = get(raw_spec, "shapes", Any[])
        (shapes isa AbstractVector && !isempty(shapes)) || continue
        inlet = get(raw_spec, "inlet", nothing)
        if inlet isa AbstractDict && lowercase(_get_str(inlet, "mode", "off")) == "spinning"
            continue
        end

        spec = deepcopy(raw_spec)
        dims = _get_int(spec, "dimensions", 2)
        sim_name = _get_str(spec, "simulationName", "SPHCase")
        endswith(sim_name, "_ISPH") || (spec["simulationName"] = sim_name * "_ISPH")
        spec["timeStepping"] = "ISPHTimeStepping"
        spec["densityDiffusion"] = Dict{String, Any}("type" => "ZeroDensityDiffusion")
        spec["shiftingMode"] = "NoShifting"
        delete!(spec, "divergenceCleaning")
        delete!(spec, "conservativePressure")

        bmode = _get_str(spec, "boundaryMode", "NoMDBC")
        if bmode in ("SalihBC", "DBCPlus", "DBCPlusImpedance", "UpdatedMDBCWithImpedance",
                     "FreeSlipMDBCNoPenetration", "UpdatedMDBCNoPenetration")
            spec["boundaryMode"] = "SimpleMDBC"
        end

        gpu_cfg = get!(Dict{String, Any}, spec, "gpu")
        gpu_cfg["tensileInstabilityControl"] = false
        has_inlet = inlet isa AbstractDict && lowercase(_get_str(inlet, "mode", "off")) != "off"
        gpu_cfg["rebuildSkin"] = has_inlet ? 0.0 : 0.04

        if !(haskey(spec, "isph") && spec["isph"] isa AbstractDict &&
             _get_str(raw_spec, "timeStepping", "") == "ISPHTimeStepping")
            is_enclosed = base_id in enclosed_ids
            spec["isph"] = if is_enclosed
                Dict{String, Any}(
                    "rtol" => 1e-3,
                    "maxiter" => 100,
                    "free_surface" => false,
                    "free_surface_detection" => "kernel_sum",
                    "density_invariant" => false,
                    "boundary_pressure_bc" => base_id == "spheric_test_06" ? "adami" : "neumann",
                    "preconditioner" => "auto",
                    "shifting_strength" => base_id == "spheric_test_22" ? 0.0 : 0.5,
                    "max_shift_fraction" => 0.05,
                    "pressure_incremental" => true,
                )
            else
                is_hydrostatic = occursin("still", base_id) || occursin("hydrostatic", base_id)
                Dict{String, Any}(
                    "rtol" => dims == 2 ? 1.5e-3 : 2e-3,
                    "maxiter" => 120,
                    "free_surface" => true,
                    "free_surface_detection" => "geometric",
                    "density_invariant" => true,
                    "boundary_pressure_bc" => "adami",
                    "preconditioner" => "auto",
                    "shifting_strength" => 0.2,
                    "max_shift_fraction" => 0.05,
                    "pressure_incremental" => true,
                )
            end
        end

        base_cat = _get_str(t, "category", "starter")
        isph_group = if base_cat == "validation"
            "SPHERIC Validation (ISPH)"
        elseif dims == 3
            "3D Free-Surface & Hulls"
        elseif base_id in enclosed_ids || has_inlet
            "2D Enclosed & Open-Boundary"
        else
            "2D Free-Surface & Waves"
        end

        push!(ported, Dict{String, Any}(
            "id" => "isph_" * base_id,
            "category" => "isph",
            "group" => isph_group,
            "title" => "ISPH · " * _get_str(t, "title", base_id),
            "description" => "Ported ISPH preset: " * _get_str(t, "description", ""),
            "spec" => spec,
        ))
    end
    return ported
end

function _wcsph_salih_ported_templates(base_templates::AbstractVector)
    enclosed_ids = Set(("lid_driven_cavity_2d", "spheric_test_03", "spheric_test_06", "spheric_test_22"))
    cavity_ids = Set(("lid_driven_cavity_2d", "spheric_test_03"))
    ported = Dict{String, Any}[]
    for t in base_templates
        base_id = _get_str(t, "id", "")
        raw_spec = get(t, "spec", nothing)
        raw_spec isa AbstractDict || continue
        shapes = get(raw_spec, "shapes", Any[])
        (shapes isa AbstractVector && !isempty(shapes)) || continue
        inlet = get(raw_spec, "inlet", nothing)
        if inlet isa AbstractDict && lowercase(_get_str(inlet, "mode", "off")) == "spinning"
            continue
        end

        spec = deepcopy(raw_spec)
        dims = _get_int(spec, "dimensions", 2)
        sim_name = _get_str(spec, "simulationName", "SPHCase")
        endswith(sim_name, "_WCSPH") || (spec["simulationName"] = sim_name * "_WCSPH")
        spec["timeStepping"] = "SymplecticTimeStepping"
        spec["shiftingMode"] = "NoShifting"
        delete!(spec, "isph")
        delete!(spec, "divergenceCleaning")

        periodic = get(spec, "periodicity", nothing)
        is_periodic_box = periodic isa AbstractDict && lowercase(_get_str(periodic, "mode", "off")) == "box"
        has_refinement = haskey(spec, "refinement") && spec["refinement"] !== nothing
        spec["boundaryMode"] = is_periodic_box ? "NoMDBC" : "SalihBC"

        is_enclosed = base_id in enclosed_ids
        spec["densityDiffusion"] = Dict{String, Any}(
            "type" => is_enclosed ? "AntuonoDensityDiffusion" : "LinearDensityDiffusion",
        )

        gpu_cfg = get!(Dict{String, Any}, spec, "gpu")
        gpu_cfg["tensileInstabilityControl"] = false
        gpu_cfg["cacheInteractionFields"] = !has_refinement && dims == 2
        gpu_cfg["boundaryForces"] = false
        gpu_cfg["fuseCorrector"] = !has_refinement
        gpu_cfg["rebuildSkin"] = 0.0

        if !has_refinement
            spec["conservativePressure"] = if is_enclosed
                is_cavity = base_id in cavity_ids
                is_tgv = base_id == "spheric_test_22"
                Dict{String, Any}(
                    "enabled" => true,
                    "iterations" => 2,
                    "solveEvery" => 2,
                    "freeSurfaceThreshold" => 0.0,
                    "maxCorrectionRatio" => 0.5,
                    "applyToDensity" => false,
                    "bulkViscosity" => 0.15,
                    "shiftingPressureCoeff" => 0.001,
                    "shiftingFlowCoeff" => is_tgv ? 16.0 : 12.0,
                    "shiftingMode" => "conservative_ale",
                    "regularization" => 0.0,
                    "regularizationRadius" => 0.85,
                    "regularizationDamping" => 0.0,
                    "pressureProjection" => is_cavity ? 2.0 : 0.0,
                    "pressureProjectionEvery" => 8,
                    "pressureProjectionIterations" => 4,
                    "pressureProjectionCoarse" => true,
                    "pressureProjectionScreen" => 20.0,
                    "conservativeViscosity" => 0.0,
                    "salihConsistentOperators" => !is_periodic_box,
                    "velocityFilter" => 0.0,
                )
            else
                Dict{String, Any}(
                    "enabled" => true,
                    "iterations" => 2,
                    "solveEvery" => 2,
                    "freeSurfaceThreshold" => 0.85,
                    "maxCorrectionRatio" => 0.5,
                    "applyToDensity" => false,
                    "bulkViscosity" => 0.15,
                    "shiftingPressureCoeff" => 0.0005,
                    "shiftingFlowCoeff" => 8.0,
                    "shiftingMode" => "conservative_ale",
                    "regularization" => 0.0,
                    "regularizationRadius" => 0.85,
                    "regularizationDamping" => 0.0,
                    "conservativeViscosity" => 0.0,
                    "salihConsistentOperators" => true,
                    "velocityFilter" => 0.0,
                    "edgeWeight" => "kernel",
                )
            end
        else
            delete!(spec, "conservativePressure")
        end

        has_inlet = inlet isa AbstractDict && lowercase(_get_str(inlet, "mode", "off")) != "off"
        base_cat = _get_str(t, "category", "starter")
        wcsph_group = if base_cat == "validation"
            "SPHERIC Validation (SalihBC WCSPH)"
        elseif dims == 3
            "3D Free-Surface & Hulls"
        elseif is_enclosed || has_inlet
            "2D Enclosed & Open-Boundary"
        else
            "2D Free-Surface & Waves"
        end

        push!(ported, Dict{String, Any}(
            "id" => "wcsph_salih_" * base_id,
            "category" => "wcsph_salih",
            "group" => wcsph_group,
            "title" => "WCSPH (SalihBC) · " * _get_str(t, "title", base_id),
            "description" => "Improved WCSPH (SalihBC + ConservativePressure): " * _get_str(t, "description", ""),
            "spec" => spec,
        ))
    end
    return ported
end

function run_builder_batch!(viewer, raw_cases::AbstractVector)
    n = length(raw_cases)
    (1 <= n <= MAX_BUILDER_ISPH_BATCH) || throw(ArgumentError(
        "Select between 1 and $(MAX_BUILDER_ISPH_BATCH) ISPH cases at a time (got $n).",
    ))
    root = _sph_root()
    built_list = map(enumerate(raw_cases)) do (k, item)
        item isa AbstractDict || throw(ArgumentError("Batch entry $k must be a case specification object."))
        b = _build_simulation_objects(item)
        if b.sim_dual_gpu !== nothing &&
                !b.sim_dual_gpu.fallback_single_gpu &&
                !b.sim_dual_gpu.virtual_single_gpu &&
                !(root.CUDA.functional() && length(root.CUDA.devices()) >= 2)
            throw(ArgumentError("Dual-GPU mode in '$(b.sim_name)' requires two visible CUDA devices."))
        end
        b
    end
    first_spec_json = viewer === nothing ? nothing : _encode_json(raw_cases[1])
    total_pts = sum(b -> b.total_n, built_list)
    batch_kind = all(b -> b.sim_ts isa root.ISPHTimeStepping, built_list) ? "ISPH" :
        all(b -> !(b.sim_ts isa root.ISPHTimeStepping), built_list) ? "WCSPH" : "SPH"
    batch_title = n == 1 ? built_list[1].sim_name : "$(batch_kind) Batch (1/$n · $(built_list[1].sim_name))"

    run_id = lock(BUILDER_RUN_STATE.lock) do
        if BUILDER_RUN_STATE.running[]
            throw(ArgumentError("A simulation ('$(BUILDER_RUN_STATE.simulationName)') is already running. Wait for it to finish before launching another."))
        end
        if viewer !== nothing
            lock(viewer.msg_lock) do
                viewer.builder_setup_json = first_spec_json
            end
        end
        BUILDER_RUN_STATE.running[] = true
        BUILDER_RUN_STATE.cancel_requested[] = false
        BUILDER_RUN_STATE.cancelled = false
        BUILDER_RUN_STATE.viewer = viewer
        BUILDER_RUN_STATE.simulationName = batch_title
        BUILDER_RUN_STATE.lastError = nothing
        BUILDER_RUN_STATE.saveLocation = built_list[1].save_dir
        BUILDER_RUN_STATE.startedAt = string(Dates.now())
        BUILDER_RUN_STATE.particleCount = built_list[1].total_n
        BUILDER_RUN_STATE.run_id += 1
    end

    t = Threads.@spawn begin
        cancelled = false
        try
            task_local_storage(:sph_builder_cancel, BUILDER_RUN_STATE.cancel_requested)
            for (k, b) in enumerate(built_list)
                BUILDER_RUN_STATE.cancel_requested[] && (cancelled = true; break)
                lock(BUILDER_RUN_STATE.lock) do
                    BUILDER_RUN_STATE.simulationName = n == 1 ? b.sim_name : "$(batch_kind) Batch ($k/$n · $(b.sim_name))"
                    BUILDER_RUN_STATE.saveLocation = b.save_dir
                    BUILDER_RUN_STATE.particleCount = b.total_n
                end
                if _run_one_case(viewer, b)
                    cancelled = true
                    break
                end
                root.CUDA.functional() && root.CUDA.reclaim()
            end
        catch err
            msg = sprint(showerror, err)
            @error "CaseBuilder batch simulation failed" exception = (err, catch_backtrace())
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
        "batchCount" => n,
        "simulationName" => batch_title,
        "particleCount" => total_pts,
        "saveLocation" => built_list[1].save_dir,
        "viewerUrl" => viewer_url,
    )
end

function _spheric_validation_templates()
    val = Dict{String, Any}[]

    # SPHERIC Test 02: 3D Dam Break with Box Obstacle (MARIN / Kleefsman et al. 2005)
    push!(val, Dict{String, Any}(
        "id" => "spheric_test_02",
        "category" => "validation",
        "title" => "SPHERIC 02 · 3D Dam Break Obstacle (MARIN)",
        "description" => "3D dam break impacting a box obstacle vs MARIN / Kleefsman et al. (2005), with pressure and water-column probes.",
        "spec" => Dict{String, Any}(
            "simulationName" => "SPHERIC02_DamBreak3D",
            "dimensions" => 3,
            "floatType" => "Float32",
            "dx" => 0.02,
            "simulationTime" => 6.0,
            "outputTimes" => 0.02,
            "saveLocation" => "",
            "constants" => _base_constants(; c0 = round(16.0 * sqrt(9.81 * 0.55); digits = 2), cfl = 0.2),
            "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.3, "h" => nothing),
            "boundaryMode" => "UpdatedMDBC",
            "viscosity" => Dict{String, Any}("type" => "ArtificialViscosity", "alpha" => 0.02, "boundaryFactor" => 1.0),
            "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
            "shiftingMode" => "NoShifting",
            "timeStepping" => "SymplecticTimeStepping",
            "gpu" => _base_gpu_cfg(),
            "shapes" => Any[
                Dict{String, Any}(
                    "id" => "walls", "name" => "Tank Walls", "type" => "Fixed", "groupMarker" => 1,
                    "kind" => "polyline",
                    "points" => Any[Any[0.0, 0.0], Any[3.22, 0.0], Any[3.22, 1.0], Any[0.0, 1.0]],
                    "closed" => true, "thickness" => 0.08, "side" => "outward",
                    "zMin" => -0.08, "zMax" => 1.0,
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "auto",
                ),
                Dict{String, Any}(
                    "id" => "floor", "name" => "Tank Floor", "type" => "Fixed", "groupMarker" => 1,
                    "kind" => "rectangle", "x" => -0.08, "y" => -0.08, "width" => 3.38, "height" => 1.16,
                    "zMin" => -0.08, "zMax" => 0.0,
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "auto",
                ),
                Dict{String, Any}(
                    "id" => "obstacle", "name" => "Box Obstacle", "type" => "Fixed", "groupMarker" => 2,
                    "kind" => "rectangle", "x" => 2.3955, "y" => 0.2985, "width" => 0.161, "height" => 0.403,
                    "zMin" => 0.0, "zMax" => 0.161,
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "outward",
                ),
                Dict{String, Any}(
                    "id" => "water", "name" => "Water Column", "type" => "Fluid", "groupMarker" => 3,
                    "kind" => "rectangle", "x" => 0.04, "y" => 0.04, "width" => 1.188, "height" => 0.92,
                    "zMin" => 0.04, "zMax" => 0.55,
                    "sampling" => "lattice", "includeSurface" => false, "hydrostatic" => true, "waterLevel" => 0.55,
                ),
            ],
            "probes" => Any[
                Dict{String, Any}("id" => "p1", "name" => "P1", "probeType" => "pressure", "x" => 2.3955, "y" => 0.5, "z" => 0.021),
                Dict{String, Any}("id" => "h2", "name" => "H2", "probeType" => "water_column", "x" => 2.228, "y" => 0.5, "z" => 0.0),
                Dict{String, Any}("id" => "h4", "name" => "H4", "probeType" => "water_column", "x" => 0.582, "y" => 0.5, "z" => 0.0),
            ],
        ),
    ))

    # SPHERIC Test 03: 2D Lid-Driven Cavity (Ghia et al. 1982, Re = 1000)
    push!(val, Dict{String, Any}(
        "id" => "spheric_test_03",
        "category" => "validation",
        "title" => "SPHERIC 03 · 2D Lid-Driven Cavity (Re=1000)",
        "description" => "2D lid-driven square cavity without gravity vs Ghia et al. (1982) at Re = 1000.",
        "spec" => Dict{String, Any}(
            "simulationName" => "SPHERIC03_LidDrivenCavity",
            "dimensions" => 2,
            "floatType" => "Float32",
            "dx" => 0.01,
            "simulationTime" => 35.0,
            "outputTimes" => 0.2,
            "saveLocation" => "",
            "constants" => _base_constants(; g = 0.0, c0 = 10.0, cfl = 0.2),
            "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.3, "h" => nothing),
            "boundaryMode" => "SimpleMDBC",
            "viscosity" => Dict{String, Any}("type" => "Laminar", "nu0" => 0.001),
            "densityDiffusion" => Dict{String, Any}("type" => "ZeroGravityLinearDensityDiffusion"),
            "shiftingMode" => "ConsistentShifting",
            "timeStepping" => "SymplecticTimeStepping",
            "gpu" => _base_gpu_cfg(),
            "shapes" => Any[
                Dict{String, Any}(
                    "id" => "walls", "name" => "Cavity Walls", "type" => "Fixed", "groupMarker" => 1,
                    "kind" => "polyline",
                    "points" => Any[Any[0.0, 1.0], Any[0.0, 0.0], Any[1.0, 0.0], Any[1.0, 1.0]],
                    "closed" => false, "thickness" => 0.04, "side" => "right",
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "auto",
                ),
                Dict{String, Any}(
                    "id" => "lid", "name" => "Moving Lid", "type" => "Moving", "groupMarker" => 2,
                    "kind" => "rectangle", "x" => -0.04, "y" => 1.0, "width" => 1.08, "height" => 0.04,
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "auto",
                    "motion" => Dict{String, Any}("mode" => "linear", "velocity" => 1.0, "startTime" => 0.0, "duration" => 20.0, "dirX" => 1.0, "dirY" => 0.0, "moveParticles" => false),
                ),
                Dict{String, Any}(
                    "id" => "fluid", "name" => "Cavity Fluid", "type" => "Fluid", "groupMarker" => 3,
                    "kind" => "rectangle", "x" => 0.01, "y" => 0.01, "width" => 0.98, "height" => 0.98,
                    "sampling" => "lattice", "includeSurface" => false, "hydrostatic" => false,
                ),
            ],
            "probes" => Any[
                Dict{String, Any}("id" => "vc", "name" => "CenterVel", "probeType" => "velocity", "x" => 0.5, "y" => 0.5),
            ],
        ),
    ))

    # SPHERIC Test 05: 2D Wet-Bed Dam Break (Janosi et al. 2004)
    push!(val, Dict{String, Any}(
        "id" => "spheric_test_05",
        "category" => "validation",
        "title" => "SPHERIC 05 · 2D Wet-Bed Dam Break (Janosi 2004)",
        "description" => "2D dam break over a shallow wet bed (d = 18 mm) with rising gate vs Janosi et al. (2004).",
        "spec" => Dict{String, Any}(
            "simulationName" => "SPHERIC05_WetBedDamBreak",
            "dimensions" => 2,
            "floatType" => "Float32",
            "dx" => 0.002,
            "simulationTime" => 0.56,
            "outputTimes" => 0.01,
            "saveLocation" => "",
            "constants" => _base_constants(; c0 = round(20.0 * sqrt(9.81 * 0.15); digits = 2), cfl = 0.2),
            "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.3, "h" => nothing),
            "boundaryMode" => "NoMDBC",
            "viscosity" => Dict{String, Any}("type" => "ArtificialViscosity", "alpha" => 0.01, "boundaryFactor" => 1.0),
            "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
            "shiftingMode" => "NoShifting",
            "timeStepping" => "SymplecticTimeStepping",
            "gpu" => _base_gpu_cfg(),
            "shapes" => Any[
                Dict{String, Any}(
                    "id" => "tank", "name" => "Flume Tank", "type" => "Fixed", "groupMarker" => 1,
                    "kind" => "polyline",
                    "points" => Any[Any[0.0, 0.25], Any[0.0, 0.0], Any[2.0, 0.0], Any[2.0, 0.25]],
                    "closed" => false, "thickness" => 0.02, "side" => "right",
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "auto",
                ),
                Dict{String, Any}(
                    "id" => "gate", "name" => "Rising Gate", "type" => "Moving", "groupMarker" => 2,
                    "kind" => "rectangle", "x" => 0.38, "y" => 0.005, "width" => 0.015, "height" => 0.20,
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "outward",
                    "motion" => Dict{String, Any}("mode" => "linear", "velocity" => 1.5, "startTime" => 0.0, "duration" => 0.25, "dirX" => 0.0, "dirY" => 1.0, "moveParticles" => true),
                ),
                Dict{String, Any}(
                    "id" => "reservoir", "name" => "Reservoir Water", "type" => "Fluid", "groupMarker" => 3,
                    "kind" => "rectangle", "x" => 0.005, "y" => 0.005, "width" => 0.37, "height" => 0.145,
                    "sampling" => "lattice", "includeSurface" => false, "hydrostatic" => true, "waterLevel" => 0.15,
                ),
                Dict{String, Any}(
                    "id" => "wetbed", "name" => "Wet Bed Layer", "type" => "Fluid", "groupMarker" => 3,
                    "kind" => "rectangle", "x" => 0.40, "y" => 0.005, "width" => 1.59, "height" => 0.018,
                    "sampling" => "lattice", "includeSurface" => false, "hydrostatic" => true, "waterLevel" => 0.023,
                ),
            ],
            "probes" => Any[
                Dict{String, Any}("id" => "w1", "name" => "Wave_x08", "probeType" => "water_column", "x" => 0.8, "y" => 0.0),
                Dict{String, Any}("id" => "w2", "name" => "Wave_x12", "probeType" => "water_column", "x" => 1.2, "y" => 0.0),
            ],
        ),
    ))

    # SPHERIC Test 06: 2D Moving Square (Re = 100)
    push!(val, Dict{String, Any}(
        "id" => "spheric_test_06",
        "category" => "validation",
        "title" => "SPHERIC 06 · 2D Moving Square (Re=100)",
        "description" => "2D square body translating through a closed viscous tank at Re = 100 without gravity.",
        "spec" => Dict{String, Any}(
            "simulationName" => "SPHERIC06_MovingSquare",
            "dimensions" => 2,
            "floatType" => "Float32",
            "dx" => 0.0125,
            "simulationTime" => 8.0,
            "outputTimes" => 0.05,
            "saveLocation" => "",
            "constants" => _base_constants(; g = 0.0, c0 = 10.0, cfl = 0.2),
            "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 2.0, "h" => nothing),
            "boundaryMode" => "NoMDBC",
            "viscosity" => Dict{String, Any}("type" => "Laminar", "nu0" => 0.01),
            "densityDiffusion" => Dict{String, Any}("type" => "ZeroGravityLinearDensityDiffusion"),
            "shiftingMode" => "ConsistentShifting",
            "timeStepping" => "ISPHTimeStepping",
            "gpu" => _base_gpu_cfg(),
            "shapes" => Any[
                Dict{String, Any}(
                    "id" => "tank", "name" => "Closed Tank", "type" => "Fixed", "groupMarker" => 1,
                    "kind" => "polyline",
                    "points" => Any[Any[0.0, 0.0], Any[10.0, 0.0], Any[10.0, 5.0], Any[0.0, 5.0]],
                    "closed" => true, "thickness" => 0.2, "side" => "outward",
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "auto",
                ),
                Dict{String, Any}(
                    "id" => "square", "name" => "Moving Square", "type" => "Moving", "groupMarker" => 2,
                    "kind" => "rectangle", "x" => 1.0, "y" => 2.0, "width" => 1.0, "height" => 1.0,
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "outward",
                    "motion" => Dict{String, Any}("mode" => "linear", "velocity" => 1.0, "startTime" => 0.0, "duration" => 8.0, "dirX" => 1.0, "dirY" => 0.0, "moveParticles" => true),
                ),
                Dict{String, Any}(
                    "id" => "fluid", "name" => "Tank Fluid", "type" => "Fluid", "groupMarker" => 3,
                    "kind" => "rectangle", "x" => 0.05, "y" => 0.05, "width" => 9.9, "height" => 4.9,
                    "sampling" => "lattice", "includeSurface" => false, "hydrostatic" => false,
                ),
            ],
            "probes" => Any[],
        ),
    ))

    # SPHERIC Test 10: 2D Rolling Sloshing Tank Impact
    push!(val, Dict{String, Any}(
        "id" => "spheric_test_10",
        "category" => "validation",
        "title" => "SPHERIC 10 · 2D Sloshing Tank Impact",
        "description" => "2D rolling sloshing tank with prescribed sinusoidal rotation and impact wall pressure sensor.",
        "spec" => Dict{String, Any}(
            "simulationName" => "SPHERIC10_SloshingImpact",
            "dimensions" => 2,
            "floatType" => "Float32",
            "dx" => 0.002,
            "simulationTime" => 6.5,
            "outputTimes" => 0.02,
            "saveLocation" => "",
            "constants" => _base_constants(; rho0 = 998.0, c0 = round(20.0 * sqrt(9.81 * 0.093); digits = 2), cfl = 0.2),
            "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.3, "h" => nothing),
            "boundaryMode" => "UpdatedMDBC",
            "viscosity" => Dict{String, Any}("type" => "Laminar", "nu0" => 1.03e-6),
            "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
            "shiftingMode" => "NoShifting",
            "timeStepping" => "SymplecticTimeStepping",
            "gpu" => _base_gpu_cfg(),
            "shapes" => Any[
                Dict{String, Any}(
                    "id" => "tank", "name" => "Rolling Tank", "type" => "Moving", "groupMarker" => 1,
                    "kind" => "polyline",
                    "points" => Any[Any[-0.45, 0.0], Any[0.45, 0.0], Any[0.45, 0.508], Any[-0.45, 0.508]],
                    "closed" => true, "thickness" => 0.016, "side" => "outward",
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "auto",
                    "motion" => Dict{String, Any}(
                        "mode" => "prescribed", "startTime" => 0.0, "duration" => 4.0,
                        "center" => Any[0.0, 0.184],
                        "translationMode" => "none",
                        "rotationMode" => "sinusoidal", "rotAmplitude" => 0.0698, "rotFrequency" => 0.52, "rotPhase" => 0.0,
                    ),
                ),
                Dict{String, Any}(
                    "id" => "water", "name" => "Water Layer", "type" => "Fluid", "groupMarker" => 2,
                    "kind" => "rectangle", "x" => -0.446, "y" => 0.004, "width" => 0.892, "height" => 0.093,
                    "sampling" => "lattice", "includeSurface" => false, "hydrostatic" => true, "waterLevel" => 0.093,
                ),
            ],
            "probes" => Any[
                Dict{String, Any}("id" => "p1", "name" => "ImpactSensor", "probeType" => "pressure", "x" => -0.442, "y" => 0.093),
            ],
        ),
    ))

    # SPHERIC Test 12: 2D Floating Body in Waves (Hadzic et al. 2005)
    push!(val, Dict{String, Any}(
        "id" => "spheric_test_12",
        "category" => "validation",
        "title" => "SPHERIC 12 · 2D Floating Body in Waves",
        "description" => "2D wave flume with oscillating wavemaker paddle and freely floating rectangular box (Hadzic et al. 2005).",
        "spec" => Dict{String, Any}(
            "simulationName" => "SPHERIC12_FloatingWaves",
            "dimensions" => 2,
            "floatType" => "Float32",
            "dx" => 0.004,
            "simulationTime" => 10.0,
            "outputTimes" => 0.02,
            "saveLocation" => "",
            "constants" => _base_constants(; c0 = 25.0, cfl = 0.2),
            "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 1.3, "h" => nothing),
            "boundaryMode" => "NoMDBC",
            "viscosity" => Dict{String, Any}("type" => "ArtificialViscosity", "alpha" => 0.01, "boundaryFactor" => 1.0),
            "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
            "shiftingMode" => "NoShifting",
            "timeStepping" => "SymplecticTimeStepping",
            "gpu" => _base_gpu_cfg(),
            "shapes" => Any[
                Dict{String, Any}(
                    "id" => "flume", "name" => "Wave Flume", "type" => "Fixed", "groupMarker" => 1,
                    "kind" => "polyline",
                    "points" => Any[Any[0.0, 0.7], Any[0.0, 0.0], Any[4.5, 0.0], Any[5.5, 0.7]],
                    "closed" => false, "thickness" => 0.04, "side" => "right",
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "auto",
                ),
                Dict{String, Any}(
                    "id" => "paddle", "name" => "Wavemaker Paddle", "type" => "Moving", "groupMarker" => 2,
                    "kind" => "rectangle", "x" => 0.12, "y" => 0.01, "width" => 0.03, "height" => 0.65,
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "outward",
                    "motion" => Dict{String, Any}(
                        "mode" => "prescribed", "startTime" => 0.0, "duration" => 5.0,
                        "center" => Any[0.135, 0.335],
                        "translationMode" => "sinusoidal", "transAmplitude" => Any[0.04, 0.0], "transFrequency" => 1.0, "transPhase" => 0.0,
                        "rotationMode" => "none",
                    ),
                ),
                Dict{String, Any}(
                    "id" => "box", "name" => "Floating Box", "type" => "Floating", "groupMarker" => 3,
                    "kind" => "rectangle", "x" => 2.1, "y" => 0.35, "width" => 0.10, "height" => 0.05,
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "outward",
                    "floating" => Dict{String, Any}("relativeWeight" => 0.68, "pauseTime" => 0.0, "constraintMode" => "free"),
                ),
                Dict{String, Any}(
                    "id" => "water", "name" => "Flume Water", "type" => "Fluid", "groupMarker" => 4,
                    "kind" => "rectangle", "x" => 0.16, "y" => 0.01, "width" => 4.34, "height" => 0.39,
                    "sampling" => "lattice", "includeSurface" => false, "hydrostatic" => true, "waterLevel" => 0.40,
                ),
            ],
            "probes" => Any[
                Dict{String, Any}("id" => "wg1", "name" => "WaveGauge", "probeType" => "water_column", "x" => 1.5, "y" => 0.0),
            ],
        ),
    ))

    # SPHERIC Test 14: 2D Free Heave of Rounded Float
    push!(val, Dict{String, Any}(
        "id" => "spheric_test_14",
        "category" => "validation",
        "title" => "SPHERIC 14 · 2D Free Heave Float",
        "description" => "2D planar free heave decay of a floating cylinder released above equilibrium.",
        "spec" => Dict{String, Any}(
            "simulationName" => "SPHERIC14_FreeHeave2D",
            "dimensions" => 2,
            "floatType" => "Float32",
            "dx" => 0.0125,
            "simulationTime" => 4.0,
            "outputTimes" => 0.02,
            "saveLocation" => "",
            "constants" => _base_constants(; c0 = 25.0, cfl = 0.2),
            "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "explicit", "hFactor" => 1.3, "h" => 1.3 * 0.0125),
            "boundaryMode" => "UpdatedMDBC",
            "viscosity" => Dict{String, Any}("type" => "ArtificialViscosity", "alpha" => 0.01, "boundaryFactor" => 1.0),
            "densityDiffusion" => Dict{String, Any}("type" => "LinearDensityDiffusion"),
            "shiftingMode" => "NoShifting",
            "timeStepping" => "SymplecticTimeStepping",
            "gpu" => _base_gpu_cfg(),
            "shapes" => Any[
                Dict{String, Any}(
                    "id" => "tank", "name" => "Heave Tank", "type" => "Fixed", "groupMarker" => 1,
                    "kind" => "polyline",
                    "points" => Any[Any[-1.2, 1.4], Any[-1.2, 0.0], Any[1.2, 0.0], Any[1.2, 1.4]],
                    "closed" => false, "thickness" => 0.08, "side" => "right",
                    "sampling" => "lattice", "includeSurface" => true, "hydrostatic" => false, "normalMode" => "auto",
                ),
                Dict{String, Any}(
                    "id" => "float", "name" => "Heaving Float", "type" => "Floating", "groupMarker" => 2,
                    "kind" => "circle", "cx" => 0.0, "cy" => 0.92, "radius" => 0.16,
                    "sampling" => "conforming", "layers" => 3, "includeSurface" => true, "hydrostatic" => false, "normalMode" => "outward",
                    "floating" => Dict{String, Any}(
                        "relativeWeight" => 0.5, "pauseTime" => 0.0,
                        "constraintMode" => "components",
                        "translationLocks" => Any[true, false], "rotationLocks" => Any[true],
                    ),
                ),
                Dict{String, Any}(
                    "id" => "water", "name" => "Tank Water", "type" => "Fluid", "groupMarker" => 3,
                    "kind" => "rectangle", "x" => -1.18, "y" => 0.02, "width" => 2.36, "height" => 0.88,
                    "sampling" => "lattice", "includeSurface" => false, "hydrostatic" => true, "waterLevel" => 0.90,
                ),
            ],
            "probes" => Any[
                Dict{String, Any}("id" => "wg", "name" => "RadiatedWave", "probeType" => "water_column", "x" => 0.6, "y" => 0.0),
            ],
        ),
    ))

    # SPHERIC Test 22: 2D Taylor-Green Vortex (Bi-Periodic Torus)
    push!(val, Dict{String, Any}(
        "id" => "spheric_test_22",
        "category" => "validation",
        "title" => "SPHERIC 22 · 2D Taylor-Green Vortex (Periodic)",
        "description" => "2D weakly-compressible Taylor-Green vortex on a bi-periodic unit torus (Re = 100).",
        "spec" => Dict{String, Any}(
            "simulationName" => "SPHERIC22_TaylorGreen",
            "dimensions" => 2,
            "floatType" => "Float32",
            "dx" => 0.01,
            "simulationTime" => 1.5,
            "outputTimes" => 0.05,
            "saveLocation" => "",
            "constants" => _base_constants(; g = 0.0, c0 = 10.0, cfl = 0.2),
            "kernel" => Dict{String, Any}("type" => "WendlandC2", "hMode" => "factor", "hFactor" => 2.0, "h" => nothing),
            "boundaryMode" => "NoMDBC",
            "viscosity" => Dict{String, Any}("type" => "Laminar", "nu0" => 0.01),
            "densityDiffusion" => Dict{String, Any}("type" => "ZeroDensityDiffusion"),
            "shiftingMode" => "NoShifting",
            "timeStepping" => "ISPHTimeStepping",
            "isph" => Dict{String, Any}("pressure_gradient" => "difference"),
            "initialField" => Dict{String, Any}(
                "mode" => "taylor_green",
                "U0" => 1.0,
                "L" => 1.0,
                "Re" => 100.0,
                "Ma" => 0.1,
                "weaklyCompressible" => false,
            ),
            "periodicity" => Dict{String, Any}(
                "mode" => "box",
                "x" => Dict{String, Any}("min" => 0.0, "max" => 1.0, "shift" => 0.0),
                "y" => Dict{String, Any}("min" => 0.0, "max" => 1.0, "shift" => 0.0),
            ),
            "gpu" => _base_gpu_cfg(; tic = false),
            "shapes" => Any[
                Dict{String, Any}(
                    "id" => "fluid", "name" => "Periodic Fluid", "type" => "Fluid", "groupMarker" => 1,
                    "kind" => "rectangle", "x" => 0.005, "y" => 0.005, "width" => 0.99, "height" => 0.99,
                    "sampling" => "lattice", "includeSurface" => false, "hydrostatic" => false,
                ),
            ],
            "probes" => Any[
                Dict{String, Any}("id" => "p_center", "name" => "P_Center", "probeType" => "pressure", "x" => 0.5, "y" => 0.5, "z" => 0.0, "method" => "shepard", "radius" => nothing),
                Dict{String, Any}("id" => "u_peak", "name" => "U_Peak", "probeType" => "velocity", "x" => 0.25, "y" => 0.0, "z" => 0.0, "method" => "shepard", "radius" => nothing),
            ],
        ),
    ))

    return val
end

const _TEMPLATES_JSON_CACHE = Ref{Union{Nothing, String}}(nothing)
function _templates_json()::String
    cached = _TEMPLATES_JSON_CACHE[]
    if cached === nothing
        cached = _encode_json(Dict{String, Any}("templates" => builder_templates()))
        _TEMPLATES_JSON_CACHE[] = cached
    end
    return cached
end

# ------------------------------------------------------------------------------
# 6b. Persistent Saved Cases (save / list / reopen / delete)
# ------------------------------------------------------------------------------
const CASES_ROOT = joinpath(dirname(@__DIR__), "output", "builder_cases")

function _saved_cases(root = CASES_ROOT)
    isdir(root) || return Dict{String, Any}[]
    entries = Tuple{Float64, Dict{String, Any}}[]
    for fname in readdir(root)
        endswith(fname, ".json") || continue
        path = joinpath(root, fname)
        isfile(path) || continue
        id = first(splitext(fname))
        mt = mtime(path)
        meta = try
            raw = parse_json(read(path, String))
            spec = raw isa AbstractDict ? get(raw, "spec", raw) : Dict{String, Any}()
            spec isa AbstractDict || (spec = Dict{String, Any}())
            shapes = get(spec, "shapes", Any[])
            Dict{String, Any}(
                "id" => id,
                "name" => _get_str(raw isa AbstractDict ? raw : spec, "name", _get_str(spec, "simulationName", id)),
                "savedAt" => _get_str(raw isa AbstractDict ? raw : Dict{String, Any}(), "savedAt", ""),
                "dimensions" => _get_int(spec, "dimensions", 2),
                "dx" => _get_f64(spec, "dx", 0.02),
                "shapeCount" => shapes isa AbstractVector ? length(shapes) : 0,
            )
        catch
            Dict{String, Any}("id" => id, "name" => id, "savedAt" => "", "dimensions" => 2, "dx" => 0.0, "shapeCount" => 0)
        end
        push!(entries, (mt, meta))
    end
    sort!(entries; by = first, rev = true)
    return [e[2] for e in entries]
end

function _saved_case_path(root, id::AbstractString)
    clean = strip(String(id))
    !isempty(clean) && all(c -> isletter(c) || isdigit(c) || c in ('_', '-'), clean) ||
        throw(ArgumentError("Invalid saved case id '$id'"))
    path = joinpath(root, "$(clean).json")
    isfile(path) || throw(ArgumentError("Saved case not found: $clean"))
    return path
end

function _save_builder_case!(spec::AbstractDict; name::AbstractString = "", root = CASES_ROOT)
    mkpath(root)
    display_name = isempty(strip(name)) ? _get_str(spec, "simulationName", "CustomSPHCase") : strip(String(name))
    id = _sanitize_ident(display_name, "CustomSPHCase")
    saved_at = Dates.format(Dates.now(), "yyyy-mm-dd HH:MM:SS")
    record = Dict{String, Any}(
        "id" => id,
        "name" => display_name,
        "savedAt" => saved_at,
        "spec" => spec,
    )
    write(joinpath(root, "$(id).json"), _encode_json(record))
    shapes = get(spec, "shapes", Any[])
    return Dict{String, Any}(
        "id" => id,
        "name" => display_name,
        "savedAt" => saved_at,
        "dimensions" => _get_int(spec, "dimensions", 2),
        "dx" => _get_f64(spec, "dx", 0.02),
        "shapeCount" => shapes isa AbstractVector ? length(shapes) : 0,
    )
end

function _open_builder_case(id::AbstractString; root = CASES_ROOT)
    path = _saved_case_path(root, id)
    raw = parse_json(read(path, String))
    raw isa AbstractDict || throw(ArgumentError("Corrupted saved case file"))
    spec = get(raw, "spec", raw)
    spec isa AbstractDict || throw(ArgumentError("Saved case is missing 'spec'"))
    return Dict{String, Any}(
        "id" => strip(String(id)),
        "name" => _get_str(raw, "name", _get_str(spec, "simulationName", String(id))),
        "savedAt" => _get_str(raw, "savedAt", ""),
        "spec" => spec,
    )
end

function _delete_builder_case!(id::AbstractString; root = CASES_ROOT)
    path = _saved_case_path(root, id)
    rm(path; force = true)
    return Dict{String, Any}("deleted" => true, "id" => strip(String(id)))
end

# ------------------------------------------------------------------------------
# 6c. SPHERIC Validation Reference Data Loader (for Live Viewer overlay & RMSE)
# ------------------------------------------------------------------------------
const VALIDATION_CASES_ROOT = joinpath(dirname(@__DIR__), "validation cases")

function _validation_ref_specs()
    return [
        (; id = "spheric_02_h2", group = "SPHERIC 02 · MARIN 3D Dam Break", label = "MARIN Exp · H2 Water Height",
           file = joinpath("spheric_test_02", "reference", "marin_exp_200hz.csv"), xcol = 1, ycol = 3, xLabel = "Time (s)", yLabel = "Height (m)"),
        (; id = "spheric_02_h4", group = "SPHERIC 02 · MARIN 3D Dam Break", label = "MARIN Exp · H4 Water Height",
           file = joinpath("spheric_test_02", "reference", "marin_exp_200hz.csv"), xcol = 1, ycol = 5, xLabel = "Time (s)", yLabel = "Height (m)"),
        (; id = "spheric_02_p1", group = "SPHERIC 02 · MARIN 3D Dam Break", label = "MARIN Exp · P1 Impact Pressure",
           file = joinpath("spheric_test_02", "reference", "marin_exp_200hz.csv"), xcol = 1, ycol = 6, xLabel = "Time (s)", yLabel = "Pressure (Pa)"),
        (; id = "spheric_06_re50", group = "SPHERIC 06 · Moving Square", label = "SPHERIC 06 · Drag Force (Re=50)",
           file = joinpath("spheric_test_06", "reference", "Force_Re050.dat"), xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "Drag Force (N/m)"),
        (; id = "spheric_06_re100", group = "SPHERIC 06 · Moving Square", label = "SPHERIC 06 · Drag Force (Re=100)",
           file = joinpath("spheric_test_06", "reference", "Force_Re100.dat"), xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "Drag Force (N/m)"),
        (; id = "spheric_06_re150", group = "SPHERIC 06 · Moving Square", label = "SPHERIC 06 · Drag Force (Re=150)",
           file = joinpath("spheric_test_06", "reference", "Force_Re150.dat"), xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "Drag Force (N/m)"),
        (; id = "spheric_10_lateral_water", group = "SPHERIC 10 · Sloshing Impact", label = "CEHINAV Exp · Lateral Water P1",
           file = joinpath("spheric_test_10", "reference", "lateral_water.csv"), xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "Pressure (Pa)"),
        (; id = "spheric_10_lateral_oil", group = "SPHERIC 10 · Sloshing Impact", label = "CEHINAV Exp · Lateral Oil P1",
           file = joinpath("spheric_test_10", "reference", "lateral_oil.csv"), xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "Pressure (Pa)"),
        (; id = "spheric_10_roof_water", group = "SPHERIC 10 · Sloshing Impact", label = "CEHINAV Exp · Roof Water P3",
           file = joinpath("spheric_test_10", "reference", "roof_water.csv"), xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "Pressure (Pa)"),
        (; id = "spheric_12_elevation", group = "SPHERIC 12 · Floating Waves", label = "Hadzic Exp · Wave Elevation",
           file = joinpath("spheric_test_12", "reference", "Elevation.dat"), xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "Elevation (m)"),
        (; id = "spheric_12_heave", group = "SPHERIC 12 · Floating Waves", label = "Hadzic Exp · Box Heave",
           file = joinpath("spheric_test_12", "reference", "Motions.dat"), xcol = 1, ycol = 3, xLabel = "Time (s)", yLabel = "Heave (m)"),
        (; id = "spheric_12_rotation", group = "SPHERIC 12 · Floating Waves", label = "Hadzic Exp · Box Pitch/Roll",
           file = joinpath("spheric_test_12", "reference", "Rotation.dat"), xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "Angle (deg)"),
        (; id = "spheric_14_fl1_down", group = "SPHERIC 14 · Free Heave", label = "Exp · Float 1 (-74 mm Release)",
           file = joinpath("spheric_test_14", "reference", "Fl1-0p074.txt"), xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "Heave (m)"),
        (; id = "spheric_14_fl1_up", group = "SPHERIC 14 · Free Heave", label = "Exp · Float 1 (+76 mm Release)",
           file = joinpath("spheric_test_14", "reference", "Fl1+0p76.txt"), xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "Heave (m)"),
        (; id = "spheric_14_fl2_down", group = "SPHERIC 14 · Free Heave", label = "Exp · Float 2 (-88 mm Release)",
           file = joinpath("spheric_test_14", "reference", "Fl2-0p088.txt"), xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "Heave (m)"),
        (; id = "spheric_22_tgv_pcenter_re100", group = "SPHERIC 22 · Taylor-Green Vortex", label = "Analytical · Center Pressure p(0.5, 0.5) (Re=100)",
           file = "", xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "Pressure (Pa)"),
        (; id = "spheric_22_tgv_ke_re100", group = "SPHERIC 22 · Taylor-Green Vortex", label = "Analytical · Mean Kinetic Energy E_k (Re=100)",
           file = "", xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "E_k (J/kg)"),
        (; id = "spheric_22_tgv_re100", group = "SPHERIC 22 · Taylor-Green Vortex", label = "Analytical · Peak Velocity Decay (Re=100)",
           file = "", xcol = 1, ycol = 2, xLabel = "Time (s)", yLabel = "U_max (m/s)"),
    ]
end

function _validation_ref_catalog(root = VALIDATION_CASES_ROOT)
    out = Dict{String, Any}[]
    for sp in _validation_ref_specs()
        if !isempty(sp.file) && !isfile(joinpath(root, sp.file))
            continue
        end
        push!(out, Dict{String, Any}(
            "id" => sp.id,
            "group" => sp.group,
            "label" => sp.label,
            "xLabel" => sp.xLabel,
            "yLabel" => sp.yLabel,
        ))
    end
    return out
end

function _load_validation_ref(ref_id::AbstractString; root = VALIDATION_CASES_ROOT)
    clean = strip(String(ref_id))
    idx = findfirst(s -> s.id == clean, _validation_ref_specs())
    idx === nothing && throw(ArgumentError("Unknown validation reference '$clean'"))
    sp = _validation_ref_specs()[idx]

    xs = Float64[]
    ys = Float64[]
    if sp.id == "spheric_22_tgv_re100"
        for k in 0:150
            t = 0.01 * k
            push!(xs, t)
            push!(ys, exp(-8.0 * π^2 * 0.01 * t))
        end
    elseif sp.id == "spheric_22_tgv_pcenter_re100"
        # p(0.5, 0.5, t) = 0.5 * ρ0 * U0^2 * exp(-16 π² t / Re), ρ0 = 1000, U0 = 1, Re = 100
        for k in 0:150
            t = 0.01 * k
            push!(xs, t)
            push!(ys, 500.0 * exp(-16.0 * π^2 * 0.01 * t))
        end
    elseif sp.id == "spheric_22_tgv_ke_re100"
        # Mean kinetic energy E_k(t) = 0.25 * U0^2 * exp(-16 π² t / Re), U0 = 1, Re = 100
        for k in 0:150
            t = 0.01 * k
            push!(xs, t)
            push!(ys, 0.25 * exp(-16.0 * π^2 * 0.01 * t))
        end
    else
        path = joinpath(root, sp.file)
        isfile(path) || throw(ArgumentError("Reference file not found: $(sp.file)"))
        for line in eachline(path)
            s = strip(line)
            (isempty(s) || startswith(s, '#') || startswith(s, '%')) && continue
            parts = occursin(',', s) ? split(s, ',') : split(s)
            (length(parts) >= max(sp.xcol, sp.ycol)) || continue
            xv = tryparse(Float64, strip(parts[sp.xcol]))
            yv = tryparse(Float64, strip(parts[sp.ycol]))
            if xv !== nothing && yv !== nothing && isfinite(xv) && isfinite(yv)
                push!(xs, xv)
                push!(ys, yv)
            end
        end
        # Downsample very dense experimental logs (> 1200 pts) for smooth 60fps chart rendering
        if length(xs) > 1200
            step = cld(length(xs), 1200)
            xs = xs[1:step:end]
            ys = ys[1:step:end]
        end
    end
    return Dict{String, Any}(
        "id" => sp.id,
        "label" => sp.label,
        "xLabel" => sp.xLabel,
        "yLabel" => sp.yLabel,
        "x" => xs,
        "y" => ys,
    )
end

# ------------------------------------------------------------------------------
# 7. HTTP Request Handler for `/api/builder/*`
# ------------------------------------------------------------------------------
function _send_http(sock, status::String, content_type::String, body::String)
    pm = parentmodule(@__MODULE__)
    if isdefined(pm, :_http_response) && sock isa Sockets.TCPSocket
        return pm._http_response(sock, status, content_type, body)
    end
    bytes = Vector{UInt8}(codeunits(body))
    header = "HTTP/1.1 $(status)\r\n" *
             "Content-Type: $(content_type)\r\n" *
             "Content-Length: $(length(bytes))\r\n" *
             "Cache-Control: no-cache, no-store, must-revalidate\r\n" *
             "Access-Control-Allow-Origin: *\r\n" *
             "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" *
             "Access-Control-Allow-Headers: Content-Type\r\n" *
             "Connection: close\r\n\r\n"
    write(sock, header)
    isempty(bytes) || write(sock, bytes)
    return nothing
end

function _send_json(sock, status::String, payload)
    _send_http(sock, status, "application/json; charset=utf-8", _encode_json(payload))
end

function _parse_body_dict(body::AbstractVector{UInt8})::Dict{String, Any}
    isempty(body) && throw(ArgumentError("Request body is empty"))
    parsed = parse_json(String(body))
    parsed isa Dict{String, Any} || throw(ArgumentError("JSON body must be an object"))
    return parsed
end

"""
    handle_builder_request!(v, method, target, headers, body::AbstractVector{UInt8}, sock) -> Bool

Handle `/api/builder/*` HTTP requests. Returns `true` if handled, `false` if
`target` is not a builder API route. Never throws uncaught exceptions out to
the LiveViewer accept task.
"""
function _handle_upload_stl(payload::AbstractDict)
    root = _sph_root()
    STL = root.STLDiscretization
    content_b64 = _get_str(payload, "contentBase64", "")
    raw_path = strip(_get_str(payload, "path", ""))
    filename = strip(_get_str(payload, "filename", ""))

    stl_path = if !isempty(content_b64)
        bytes = Base64.base64decode(content_b64)
        isempty(bytes) && throw(ArgumentError("Uploaded STL file is empty"))
        upload_dir = joinpath(tempdir(), "sphexample_builder_stl")
        mkpath(upload_dir)
        base = isempty(filename) ? "uploaded.stl" : basename(filename)
        stem, ext = splitext(base)
        safe_stem = _sanitize_ident(stem, "mesh")
        safe_ext = isempty(ext) ? ".stl" : ext
        dest = joinpath(upload_dir, "$(safe_stem)_$(bytes2hex(reinterpret(UInt8, [hash(bytes)]))[1:8])$(safe_ext)")
        isfile(dest) || write(dest, bytes)
        dest
    elseif !isempty(raw_path)
        isfile(raw_path) || throw(ArgumentError("STL file not found: $raw_path"))
        abspath(raw_path)
    else
        throw(ArgumentError("Provide either 'contentBase64' or 'path'"))
    end

    closed = true
    warning_msg = ""
    mesh = try
        STL.load_stl(stl_path; check_closed = true)
    catch err
        closed = false
        warning_msg = sprint(showerror, err)
        STL.load_stl(stl_path; check_closed = false)
    end
    lo = mesh.nodes[1].lower
    hi = mesh.nodes[1].upper
    # Send the loader's accepted triangles once, without embedding vertex data in the case spec.
    vertices = Float32.(reinterpret(Float64, mesh.faces))
    all(isfinite, vertices) || throw(ArgumentError("STL coordinates exceed the preview range"))
    triangles = Base64.base64encode(reinterpret(UInt8, htol.(reinterpret(UInt32, vertices))))
    return Dict{String, Any}(
        "path" => stl_path,
        "trianglesF32LE" => triangles,
        "filename" => isempty(filename) ? basename(stl_path) : basename(filename),
        "triangleCount" => length(mesh.faces),
        "bounds" => Dict{String, Any}(
            "min" => Float64[lo[1], lo[2], lo[3]],
            "max" => Float64[hi[1], hi[2], hi[3]],
        ),
        "closed" => closed,
        "warning" => warning_msg,
    )
end

function handle_builder_request!(v, method::AbstractString, target::AbstractString,
                                 headers::AbstractDict, body::AbstractVector{UInt8}, sock)::Bool
    path_only = first(split(String(target), '?'))
    startswith(path_only, "/api/builder/") || return false

    if method == "OPTIONS"
        _send_http(sock, "204 No Content", "text/plain; charset=utf-8", "")
        return true
    end

    try
        if path_only == "/api/builder/templates" && method == "GET"
            _send_http(sock, "200 OK", "application/json; charset=utf-8", _templates_json())
        elseif path_only == "/api/builder/cases" && method == "GET"
            _send_json(sock, "200 OK", Dict{String, Any}("cases" => _saved_cases()))
        elseif path_only == "/api/builder/cases/save" && method == "POST"
            payload = _parse_body_dict(body)
            spec = get(payload, "spec", payload)
            spec isa AbstractDict || throw(ArgumentError("Expected JSON object with 'spec'"))
            cname = _get_str(payload, "name", "")
            _send_json(sock, "200 OK", _save_builder_case!(spec; name = cname))
        elseif path_only == "/api/builder/cases/open" && method == "POST"
            payload = _parse_body_dict(body)
            _send_json(sock, "200 OK", _open_builder_case(_get_str(payload, "id", "")))
        elseif path_only == "/api/builder/cases" && method == "DELETE"
            get(headers, "x-builder-delete", "") == "1" || throw(ArgumentError("Missing builder delete header"))
            payload = _parse_body_dict(body)
            _send_json(sock, "200 OK", _delete_builder_case!(_get_str(payload, "id", "")))
        elseif path_only == "/api/builder/validation_refs" && method == "GET"
            _send_json(sock, "200 OK", Dict{String, Any}("refs" => _validation_ref_catalog()))
        elseif path_only == "/api/builder/validation_ref" && method == "GET"
            qstr = occursin('?', String(target)) ? last(split(String(target), '?'; limit = 2)) : ""
            ref_id = ""
            for kv in split(qstr, '&')
                if startswith(kv, "id=")
                    ref_id = kv[4:end]
                    break
                end
            end
            _send_json(sock, "200 OK", _load_validation_ref(ref_id))
        elseif path_only == "/api/builder/setup" && method == "GET"
            # Require a same-origin request for case data including local paths.
            if get(headers, "x-builder-restore", "") != "1"
                _send_json(sock, "403 Forbidden", Dict("error" => "Missing builder restore header"))
            else
                setup = lock(v.msg_lock) do
                    v.builder_setup_json
                end
                _send_http(sock, "200 OK", "application/json; charset=utf-8", something(setup, "null"))
            end
        elseif path_only == "/api/builder/status" && method == "GET"
            _send_json(sock, "200 OK", builder_run_status())
        elseif path_only == "/api/builder/cancel" && method == "POST"
            payload = _parse_body_dict(body)
            _send_json(sock, "200 OK", cancel_builder_case!(v, get(payload, "runId", nothing)))
        elseif path_only == "/api/builder/motion_preview" && method == "POST"
            _send_json(sock, "200 OK", _motion_preview(_parse_body_dict(body)))
        elseif path_only == "/api/builder/paddle" && method == "POST"
            _send_json(sock, "200 OK", _paddle_preview(_parse_body_dict(body)))
        elseif path_only == "/api/builder/discretize" && method == "POST"
            spec = _parse_body_dict(body)
            result = discretize_builder_case(spec)
            _send_json(sock, "200 OK", result)
        elseif path_only == "/api/builder/upload_stl" && method == "POST"
            payload = _parse_body_dict(body)
            result = _handle_upload_stl(payload)
            _send_json(sock, "200 OK", result)
        elseif path_only == "/api/builder/export_script" && method == "POST"
            spec = _parse_body_dict(body)
            script = generate_case_script(spec)
            sim_name = _sanitize_ident(_get_str(spec, "simulationName", "CustomSPHCase"), "CustomSPHCase")
            _send_json(sock, "200 OK", Dict{String, Any}(
                "filename" => "$(sim_name).jl",
                "script" => script,
            ))
        elseif path_only == "/api/builder/sweeps" && method == "GET"
            _send_json(sock, "200 OK", _saved_sweeps())
        elseif path_only == "/api/builder/sweeps" && method == "DELETE"
            get(headers, "x-builder-delete", "") == "1" || throw(ArgumentError("Missing builder delete header"))
            _delete_saved_sweep!(v, get(_parse_body_dict(body), "folder", ""))
            _send_json(sock, "200 OK", Dict("deleted" => true))
        elseif path_only == "/api/builder/sweeps" && method == "POST"
            payload = _parse_body_dict(body)
            _send_json(sock, "200 OK", _open_saved_sweep(v, get(payload, "folder", "")))
        elseif path_only == "/api/builder/run" && method == "POST"
            spec = _parse_body_dict(body)
            res = run_builder_case!(v, spec)
            _send_json(sock, "200 OK", res)
        elseif path_only == "/api/builder/run_batch" && method == "POST"
            payload = _parse_body_dict(body)
            cases = get(payload, "cases", nothing)
            cases isa AbstractVector || throw(ArgumentError("Expected 'cases' array (1 to $(MAX_BUILDER_ISPH_BATCH) cases)."))
            res = run_builder_batch!(v, cases)
            _send_json(sock, "200 OK", res)
        elseif path_only == "/api/builder/tune" && method == "POST"
            payload = _parse_body_dict(body)
            spec = get(payload, "spec", payload)
            spec isa AbstractDict || throw(ArgumentError("Expected JSON object with 'spec'"))
            mode_str = _get_str(payload, "mode", "speed")
            enforce_budget = _get_bool(payload, "enforceTimeBudget", true)
            max_sec = clamp(_get_f64(payload, "maxSeconds", 10.0), 2.0, 600.0)
            objs = _build_simulation_objects(spec)
            root = _sph_root()
            tune_res = root.TunerModule.auto_tune(
                objs.sim_geometries,
                objs.sim_meta,
                objs.sim_constants,
                objs.sim_kernel,
                objs.sim_visc,
                objs.sim_dd,
                objs.sim_ts;
                mode = mode_str,
                enforce_time_budget = enforce_budget,
                max_seconds = max_sec,
                SimMotion = objs.sim_motion,
                SimRigidBodyDynamics = objs.sim_rigid,
                SimDamping = objs.sim_damping,
            )
            _send_json(sock, "200 OK", root.TunerModule.tune_result_to_dict(tune_res))
        else
            _send_json(sock, "404 Not Found", Dict{String, Any}(
                "error" => "Unknown builder route: $(method) $(path_only)",
            ))
        end
    catch err
        msg = sprint(showerror, err)
        status = err isa ArgumentError ? "400 Bad Request" : "500 Internal Server Error"
        _send_json(sock, status, Dict{String, Any}("error" => msg))
    end
    return true
end

end # module CaseBuilder

# Re-export clean builder symbols into enclosing module (`LiveViewerModule`)
using .CaseBuilder: parse_json,
                    build_shape_from_spec,
                    discretize_builder_case,
                    generate_case_script,
                    run_builder_case!,
                    builder_templates,
                    handle_builder_request!,
                    BUILDER_RUN_STATE

if @isdefined(BUILDER_REQUEST_HANDLER)
    BUILDER_REQUEST_HANDLER[] = handle_builder_request!
end
