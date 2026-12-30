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
    haskey(cp, camel) && cp[camel] !== nothing && return cp[camel]
    haskey(cp, snake) && cp[snake] !== nothing && return cp[snake]
    return default
end

function _cp_has(cp::AbstractDict, camel::AbstractString, snake::AbstractString)::Bool
    return (haskey(cp, camel) && cp[camel] !== nothing && cp[camel] != "") ||
           (haskey(cp, snake) && cp[snake] !== nothing && cp[snake] != "")
end

function _cp_parse_free_surface(raw)
    raw isa Bool && return raw
    s = lowercase(strip(string(raw)))
    (s == "auto" || s == ":auto" || isempty(s)) && return :auto
    (s == "true" || s == "free_surface" || s == "open") && return true
    (s == "false" || s == "enclosed" || s == "closed") && return false
    throw(ArgumentError("Unsupported conservativePressure freeSurface '$raw' (expected auto, true, or false)"))
end

function _cp_parse_fields(cp::AbstractDict)
    free_surface = _cp_parse_free_surface(_cp_get(cp, "freeSurface", "free_surface", "auto"))
    iters = max(0, round(Int, Float64(_cp_get(cp, "iterations", "iterations", 2))))
    solve_every = max(1, round(Int, Float64(_cp_get(cp, "solveEvery", "solve_every", 2))))
    fs = _cp_has(cp, "freeSurfaceThreshold", "free_surface_threshold") ?
        max(0.0, Float64(_cp_get(cp, "freeSurfaceThreshold", "free_surface_threshold", 0.85))) : nothing
    beta = Float64(_cp_get(cp, "maxCorrectionRatio", "max_correction_ratio", 0.5))
    apply_rho = Bool(_cp_get(cp, "applyToDensity", "apply_to_density", false))
    bulk = max(0.0, Float64(_cp_get(cp, "bulkViscosity", "bulk_viscosity", 0.15)))
    raw_shifting = _cp_get(cp, "shifting", "shifting", nothing)
    raw_shift_mode = _cp_get(cp, "shiftingMode", "shifting_mode", nothing)
    shifting_off = false
    shift_mode = :conservative_ale
    if raw_shifting !== nothing
        if raw_shifting isa Bool
            shifting_off = !raw_shifting
        else
            s = lowercase(strip(string(raw_shifting)))
            startswith(s, ":") && (s = s[2:end])
            if s in ("off", "false", "none")
                shifting_off = true
            else
                shift_mode = Symbol(s)
            end
        end
    end
    if raw_shift_mode !== nothing
        s = lowercase(strip(string(raw_shift_mode)))
        startswith(s, ":") && (s = s[2:end])
        if s in ("off", "false", "none")
            shifting_off = true
        else
            shifting_off = false
            shift_mode = Symbol(s)
        end
    end
    shift_p = max(0.0, Float64(_cp_get(cp, "shiftingPressure", "shifting_pressure", 0.0)))
    shift_coeff = _cp_has(cp, "shiftingPressureCoeff", "shifting_pressure_coeff") ?
        max(0.0, Float64(_cp_get(cp, "shiftingPressureCoeff", "shifting_pressure_coeff", 0.0))) : nothing
    shift_flow = _cp_has(cp, "shiftingFlowCoeff", "shifting_flow_coeff") ?
        max(0.0, Float64(_cp_get(cp, "shiftingFlowCoeff", "shifting_flow_coeff", 0.0))) : nothing
    vol_cons = _cp_has(cp, "volumeConservation", "volume_conservation") ?
        max(0.0, Float64(_cp_get(cp, "volumeConservation", "volume_conservation", 0.0))) : nothing
    reg = max(0.0, Float64(_cp_get(cp, "regularization", "regularization", 0.0)))
    reg_r = Float64(_cp_get(cp, "regularizationRadius", "regularization_radius", 1.05))
    reg_damp = max(0.0, Float64(_cp_get(cp, "regularizationDamping", "regularization_damping", 0.0)))
    ppe = max(0.0, Float64(_cp_get(cp, "pressureProjection", "pressure_projection", 0.0)))
    ppe_every = max(1, round(Int, Float64(_cp_get(cp, "pressureProjectionEvery", "pressure_projection_every", 1))))
    ppe_iters = max(0, round(Int, Float64(_cp_get(cp, "pressureProjectionIterations", "pressure_projection_iterations", 4))))
    ppe_coarse = Bool(_cp_get(cp, "pressureProjectionCoarse", "pressure_projection_coarse", true))
    ppe_screen = Float64(_cp_get(cp, "pressureProjectionScreen", "pressure_projection_screen", 20.0))
    cvisc = Float64(_cp_get(cp, "conservativeViscosity", "conservative_viscosity", 0.0))
    salih_ops = Bool(_cp_get(cp, "salihConsistentOperators", "salih_consistent_operators", true))
    vfilt = max(0.0, Float64(_cp_get(cp, "velocityFilter", "velocity_filter", 0.0)))
    ew = Symbol(lowercase(strip(string(_cp_get(cp, "edgeWeight", "edge_weight", "kernel")))))
    return (; free_surface, iters, solve_every, fs, beta, apply_rho, bulk,
        shifting_off, shift_p, shift_coeff, shift_flow, shift_mode, vol_cons,
        reg, reg_r, reg_damp, ppe, ppe_every, ppe_iters, ppe_coarse, ppe_screen,
        cvisc, salih_ops, vfilt, ew)
end

function _build_conservative_pressure(root, spec::AbstractDict)
    cp = get(spec, "conservativePressure", nothing)
    cp isa AbstractDict || return nothing
    _get_bool(cp, "enabled", false) || return nothing
    f = _cp_parse_fields(cp)
    return root.GPUConservativePressure.ConservativePressure(;
        free_surface = f.free_surface,
        iterations = f.iters, solve_every = f.solve_every, free_surface_threshold = f.fs,
        max_correction_ratio = f.beta, apply_to_density = f.apply_rho,
        bulk_viscosity = f.bulk,
        shifting = f.shifting_off ? :off : :conservative_ale,
        shifting_pressure = f.shift_p,
        shifting_pressure_coeff = f.shift_coeff,
        shifting_flow_coeff = f.shift_flow,
        shifting_mode = f.shifting_off ? nothing : f.shift_mode,
        volume_conservation = f.vol_cons,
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
    parts = String[]
    f.free_surface !== :auto && push!(parts, "free_surface = $(f.free_surface)")
    f.iters != 2 && push!(parts, "iterations = $(f.iters)")
    f.solve_every != 2 && push!(parts, "solve_every = $(f.solve_every)")
    f.fs !== nothing && push!(parts, "free_surface_threshold = $(_fmt_num(f.fs))")
    abs(f.beta - 0.5) > 1e-12 && push!(parts, "max_correction_ratio = $(_fmt_num(f.beta))")
    f.apply_rho && push!(parts, "apply_to_density = true")
    abs(f.bulk - 0.15) > 1e-12 && push!(parts, "bulk_viscosity = $(_fmt_num(f.bulk))")
    if f.shifting_off
        push!(parts, "shifting = :off")
    else
        f.shift_p > 0.0 && push!(parts, "shifting_pressure = $(_fmt_num(f.shift_p))")
        f.shift_coeff !== nothing && push!(parts, "shifting_pressure_coeff = $(_fmt_num(f.shift_coeff))")
        f.shift_flow !== nothing && push!(parts, "shifting_flow_coeff = $(_fmt_num(f.shift_flow))")
        f.shift_mode !== :conservative_ale && push!(parts, "shifting_mode = :$(f.shift_mode)")
    end
    f.vol_cons !== nothing && push!(parts, "volume_conservation = $(_fmt_num(f.vol_cons))")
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
    !f.salih_ops && push!(parts, "salih_consistent_operators = false")
    f.vfilt > 0.0 && push!(parts, "velocity_filter = $(_fmt_num(f.vfilt))")
    f.ew !== :kernel && push!(parts, "edge_weight = :$(f.ew)")
    return isempty(parts) ? "ConservativePressure()" : "ConservativePressure(; $(join(parts, ", ")))"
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
    riemann = max(0.0, _get_f64_any(vd, ("riemannDissipation", "riemann_dissipation"), 0.0))
    if vtype == "ArtificialViscosity"
        alpha = _get_f64(vd, "alpha", 0.02)
        bf = _get_f64(vd, "boundaryFactor", 1.0)
        return SV.ArtificialViscosity(α = alpha, boundary_factor = bf)
    elseif vtype == "Laminar"
        return SV.Laminar(ν₀ = _resolve_viscosity_nu0(vd), riemann_dissipation = riemann)
    elseif vtype == "MonaghanGingold"
        return SV.MonaghanGingold(ν₀ = _resolve_viscosity_nu0(vd))
    elseif vtype == "LaminarSPS"
        return SV.LaminarSPS(
            ν₀ = _resolve_viscosity_nu0(vd),
            SmagorinskyConstant = _get_f64(vd, "smagorinsky", 0.12),
            BlinConstant = _get_f64(vd, "blin", 0.0066),
            riemann_dissipation = riemann,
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
        (:auto, :jacobi, :chebyshev, :multigrid, :multigrid_additive, :multigrid_persistent),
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
    default_inc_weight = (single_gpu && pressure_incremental) ? 0.5 : 1.0
    incremental_pressure_weight = _get_f64_any(
        d, ("incremental_pressure_weight", "incrementalPressureWeight"), default_inc_weight,
    )
    (0.0 <= incremental_pressure_weight <= 1.0) ||
        throw(ArgumentError("ISPH incremental_pressure_weight must lie in [0, 1], got $incremental_pressure_weight"))
    default_warm_start = single_gpu ? "extrapolate" : "value"
    pressure_warm_start = _parse_isph_symbol(
        _get_str_any(d, ("pressure_warm_start", "pressureWarmStart"), default_warm_start),
        "pressure_warm_start",
        (:value, :extrapolate, :balanced_extrapolate, :residual_history, :recycle),
    )
    trapezoidal_predictor = _get_bool_any(
        d, ("trapezoidal_predictor", "trapezoidalPredictor"), single_gpu,
    )
    predictor_ab2 = _get_bool_any(
        d, ("predictor_ab2", "predictorAb2", "predictorAB2"), false,
    )
    implicit_viscous = _get_bool_any(
        d, ("implicit_viscous", "implicitViscous"), false,
    )
    implicit_viscous_theta = _get_f64_any(
        d, ("implicit_viscous_theta", "implicitViscousTheta"), 0.5,
    )
    (0.0 <= implicit_viscous_theta <= 1.0) ||
        throw(ArgumentError("ISPH implicit_viscous_theta must lie in [0, 1], got $implicit_viscous_theta"))
    implicit_viscous_iters = _get_int_any(
        d, ("implicit_viscous_iters", "implicitViscousIters"), 4,
    )
    implicit_viscous_iters >= 1 ||
        throw(ArgumentError("ISPH implicit_viscous_iters must be >= 1, got $implicit_viscous_iters"))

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
        pressure_incremental, incremental_pressure_weight,
        pressure_warm_start, trapezoidal_predictor, predictor_ab2,
        implicit_viscous, implicit_viscous_theta, implicit_viscous_iters,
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
            incremental_pressure_weight = p.incremental_pressure_weight,
            pressure_warm_start = p.pressure_warm_start,
            trapezoidal_predictor = p.trapezoidal_predictor,
            predictor_ab2 = p.predictor_ab2,
            implicit_viscous = p.implicit_viscous,
            implicit_viscous_theta = p.implicit_viscous_theta,
            implicit_viscous_iters = p.implicit_viscous_iters,
        )
    end
    throw(ArgumentError("Unsupported time stepping mode '$ts'"))
end

function _format_time_stepping_code(spec::AbstractDict)::String
    ts = _resolve_time_stepping_name(spec)
    ts != "ISPHTimeStepping" && return "$(ts)()"
    p = _parse_isph_spec(spec)
    backend = _builder_isph_backend(spec)
    single_gpu = backend === :single_gpu
    lines = String[
        "backend = :$(backend)",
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
    if p.pressure_incremental || single_gpu
        push!(lines, "pressure_incremental = $(p.pressure_incremental)")
    end
    default_inc_w = (single_gpu && p.pressure_incremental) ? 0.5 : 1.0
    if abs(p.incremental_pressure_weight - default_inc_w) > 1e-12
        push!(lines, "incremental_pressure_weight = $(_fmt_num(p.incremental_pressure_weight))")
    end
    default_ws = single_gpu ? :extrapolate : :value
    if p.pressure_warm_start !== default_ws
        push!(lines, "pressure_warm_start = :$(p.pressure_warm_start)")
    end
    if p.trapezoidal_predictor != single_gpu
        push!(lines, "trapezoidal_predictor = $(p.trapezoidal_predictor)")
    end
    p.predictor_ab2 &&
        push!(lines, "predictor_ab2 = true")
    if p.implicit_viscous
        push!(lines, "implicit_viscous = true")
        abs(p.implicit_viscous_theta - 0.5) > 1e-12 &&
            push!(lines, "implicit_viscous_theta = $(_fmt_num(p.implicit_viscous_theta))")
        p.implicit_viscous_iters != 4 &&
            push!(lines, "implicit_viscous_iters = $(p.implicit_viscous_iters)")
    end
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
    cp_cfg = get(spec, "conservativePressure", nothing)
    if ts_str == "ISPHTimeStepping" && cp_cfg isa AbstractDict && _get_bool(cp_cfg, "enabled", false)
        push!(warnings, "ConservativePressure applies to WCSPH only and is ignored when ISPH is selected.")
    end
    if ts_str == "ISPHTimeStepping"
        p_isph = _parse_isph_spec(spec)
        if _builder_isph_backend(spec) !== :single_gpu &&
           (p_isph.mixed_precision || p_isph.predictor_ab2 || p_isph.pressure_warm_start in (:balanced_extrapolate, :residual_history, :recycle))
            push!(warnings, "Mixed precision, AB2 predictor, and balanced/residual warm starts require single-GPU uniform ISPH.")
        end
    end
    vd_warn = get(spec, "viscosity", nothing)
    if ts_str == "ISPHTimeStepping" && vd_warn isa AbstractDict && _get_f64_any(vd_warn, ("riemannDissipation", "riemann_dissipation"), 0.0) > 0.0
        push!(warnings, "Riemann shock pressure applies to WCSPH Laminar/LaminarSPS runs, not ISPH.")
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

include(joinpath(@__DIR__, "LiveViewerCaseBuilderExport.jl"))
include(joinpath(@__DIR__, "LiveViewerCaseBuilderTemplates.jl"))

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
