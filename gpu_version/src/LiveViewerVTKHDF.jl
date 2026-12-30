# VTKHDF upload, local open, directory browse & on-demand binary frame playback
# Included inside `LiveViewerModule` from `LiveViewer.jl`.

const MAX_VTKHDF_UPLOAD_BYTES = Int64(4) * 1024 * 1024 * 1024 # 4 GiB
const VTKHDF_UPLOAD_CHUNK     = 65536
const VTKHDF_LIST_MAX_FILES   = 200
const VTKHDF_LIST_MAX_DEPTH   = 4
const MAX_VTKHDF_CACHE_BYTES  = 64 * 1024 * 1024 # 64 MiB per session LRU frame cache
const GPU_VERSION_ROOT        = normpath(joinpath(@__DIR__, ".."))

mutable struct VTKHDFSession <: AbstractVTKHDFSession
    id::String
    filename::String
    filepath::String
    owned_temp::Bool
    lock::ReentrantLock
    file::HDF5.File
    particle_group_path::String
    is_multiblock::Bool
    is_temporal::Bool
    dimensions::Int
    frame_count::Int
    times::Vector{Float64}
    point_offsets::Vector{Int64}
    point_counts::Vector{Int64}
    point_data_names::Vector{String}
    has_velocity::Bool
    has_density::Bool
    density_field_name::String
    has_pressure::Bool
    has_type::Bool
    has_group_marker::Bool
    has_acceleration::Bool
    pressure_only_mode::Bool
    direct_pressure_mode::Bool
    rho0::Float64
    c0::Float64
    gamma::Float64
    p_bg::Float64
    dx::Float64
    h::Float64
    H::Float64
    kernel_name::String
    initial_bounds::NamedTuple{(:min, :max), Tuple{Vector{Float64}, Vector{Float64}}}
    sim_init::Any
    measurement_history::Any
    floating_frames::Any
    cache_lock::ReentrantLock
    frame_cache::Dict{Tuple{Int, Int}, Vector{UInt8}}
    cache_order::Vector{Tuple{Int, Int}}
    cache_bytes::Int
    active_seeks::Threads.Atomic{Int}
end

function _close_vtkhdf_session!(sess::VTKHDFSession)
    lock(sess.cache_lock) do
        empty!(sess.frame_cache)
        empty!(sess.cache_order)
        sess.cache_bytes = 0
    end
    lock(sess.lock) do
        try
            isopen(sess.file) && close(sess.file)
        catch
        end
        if sess.owned_temp && isfile(sess.filepath)
            try
                rm(sess.filepath; force = true)
            catch
            end
        end
    end
    return nothing
end

function _close_all_vtkhdf_sessions!(v::LiveViewer)
    sessions = lock(v.vtkhdf_lock) do
        vals = collect(values(v.vtkhdf_sessions))
        empty!(v.vtkhdf_sessions)
        vals
    end
    for s in sessions
        _close_vtkhdf_session!(s)
    end
    return nothing
end

function _h5_attr_string(obj, name::String, default::String = "")::String
    attrs = HDF5.attrs(obj)
    haskey(attrs, name) || return default
    raw = HDF5.read_attribute(obj, name)
    s = raw isa AbstractString ? String(raw) : string(raw)
    return String(rstrip(s, '\0'))
end

function _h5_attr_number(obj, name::String, default::Float64 = NaN)::Float64
    attrs = HDF5.attrs(obj)
    haskey(attrs, name) || return default
    raw = HDF5.read_attribute(obj, name)
    val = raw isa AbstractArray ? (isempty(raw) ? default : Float64(first(raw))) : Float64(raw)
    return isfinite(val) ? val : default
end

function _h5_attr_int(obj, name::String, default::Int = 0)::Int
    attrs = HDF5.attrs(obj)
    haskey(attrs, name) || return default
    raw = HDF5.read_attribute(obj, name)
    val = raw isa AbstractArray ? (isempty(raw) ? default : Int(first(raw))) : Int(raw)
    return val
end

function _parse_json_ws(s::String, i::Int, n::Int)::Int
    @inbounds while i <= n
        c = codeunit(s, i)
        if c == 0x20 || c == 0x09 || c == 0x0a || c == 0x0d
            i += 1
        else
            break
        end
    end
    return i
end

function _parse_json_string(s::String, i::Int, n::Int)::Tuple{String, Int}
    i += 1 # skip opening '"'
    buf = IOBuffer()
    @inbounds while i <= n
        b = codeunit(s, i)
        if b == 0x22 # '"'
            return (String(take!(buf)), i + 1)
        elseif b == 0x5c # '\\'
            i += 1
            i <= n || error("Unterminated escape in JSON string")
            esc = codeunit(s, i)
            if esc == 0x22; write(buf, UInt8('"')); i += 1
            elseif esc == 0x5c; write(buf, UInt8('\\')); i += 1
            elseif esc == 0x2f; write(buf, UInt8('/')); i += 1
            elseif esc == 0x62; write(buf, UInt8('\b')); i += 1
            elseif esc == 0x66; write(buf, UInt8('\f')); i += 1
            elseif esc == 0x6e; write(buf, UInt8('\n')); i += 1
            elseif esc == 0x72; write(buf, UInt8('\r')); i += 1
            elseif esc == 0x74; write(buf, UInt8('\t')); i += 1
            elseif esc == 0x75 && i + 4 <= n # \uXXXX
                cp = parse(UInt32, s[(i + 1):(i + 4)]; base = 16)
                i += 5
                if 0xD800 <= cp <= 0xDBFF
                    if i + 5 <= n && codeunit(s, i) == 0x5c && codeunit(s, i + 1) == 0x75
                        lo = parse(UInt32, s[(i + 2):(i + 5)]; base = 16)
                        if 0xDC00 <= lo <= 0xDFFF
                            full_cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00)
                            write(buf, Char(full_cp))
                            i += 6
                        else
                            write(buf, '\uFFFD')
                        end
                    else
                        write(buf, '\uFFFD')
                    end
                elseif 0xDC00 <= cp <= 0xDFFF
                    write(buf, '\uFFFD')
                else
                    write(buf, Char(cp))
                end
            else
                write(buf, esc)
                i += 1
            end
        else
            write(buf, b)
            i += 1
        end
    end
    error("Unterminated JSON string")
end

function _parse_json_value(s::String, i::Int, n::Int)::Tuple{Any, Int}
    i = _parse_json_ws(s, i, n)
    i <= n || error("Unexpected end of JSON")
    b = @inbounds codeunit(s, i)
    if b == 0x22 # '"'
        return _parse_json_string(s, i, n)
    elseif b == 0x7b # '{'
        d = Dict{String, Any}()
        i = _parse_json_ws(s, i + 1, n)
        if i <= n && @inbounds(codeunit(s, i)) == 0x7d
            return (d, i + 1)
        end
        while i <= n
            i = _parse_json_ws(s, i, n)
            k, i = _parse_json_string(s, i, n)
            i = _parse_json_ws(s, i, n)
            (i <= n && @inbounds(codeunit(s, i)) == 0x3a) || error("Expected ':' in JSON object")
            v, i = _parse_json_value(s, i + 1, n)
            d[k] = v
            i = _parse_json_ws(s, i, n)
            if i <= n && @inbounds(codeunit(s, i)) == 0x2c # ','
                i += 1
            elseif i <= n && @inbounds(codeunit(s, i)) == 0x7d # '}'
                return (d, i + 1)
            else
                error("Expected ',' or '}' in JSON object")
            end
        end
        error("Unterminated JSON object")
    elseif b == 0x5b # '['
        arr = Any[]
        i = _parse_json_ws(s, i + 1, n)
        if i <= n && @inbounds(codeunit(s, i)) == 0x5d
            return (arr, i + 1)
        end
        while i <= n
            v, i = _parse_json_value(s, i, n)
            push!(arr, v)
            i = _parse_json_ws(s, i, n)
            if i <= n && @inbounds(codeunit(s, i)) == 0x2c # ','
                i += 1
            elseif i <= n && @inbounds(codeunit(s, i)) == 0x5d # ']'
                return (arr, i + 1)
            else
                error("Expected ',' or ']' in JSON array")
            end
        end
        error("Unterminated JSON array")
    elseif b == 0x74 && i + 3 <= n && s[i:(i + 3)] == "true"
        return (true, i + 4)
    elseif b == 0x66 && i + 4 <= n && s[i:(i + 4)] == "false"
        return (false, i + 5)
    elseif b == 0x6e && i + 3 <= n && s[i:(i + 3)] == "null"
        return (nothing, i + 4)
    else
        j = i
        is_float = false
        @inbounds while j <= n
            c = codeunit(s, j)
            if (c >= 0x30 && c <= 0x39) || c == 0x2d || c == 0x2b
                j += 1
            elseif c == 0x2e || c == 0x65 || c == 0x45
                is_float = true
                j += 1
            else
                break
            end
        end
        num_str = s[i:(j - 1)]
        val = is_float ? parse(Float64, num_str) : parse(Int64, num_str)
        return (val, j)
    end
end

function _parse_json(raw::AbstractString)
    s = String(raw)
    n = ncodeunits(s)
    val, _ = _parse_json_value(s, 1, n)
    return val
end

function _read_embedded_sim_metadata(top, pgrp)
    raw = _h5_attr_string(top, "SPHExampleMetaData", "")
    if isempty(raw) && pgrp !== top
        raw = _h5_attr_string(pgrp, "SPHExampleMetaData", "")
    end
    isempty(raw) && return nothing
    try
        parsed = _parse_json(raw)
        return parsed isa Dict{String, Any} ? parsed : nothing
    catch
        return nothing
    end
end

function _h5_point_data_offset(pgrp, name::String, f1::Int, default_off::Int)::Int
    if haskey(pgrp, "Steps")
        steps = pgrp["Steps"]
        if haskey(steps, "PointDataOffsets")
            pdo = steps["PointDataOffsets"]
            if haskey(pdo, name)
                ds = pdo[name]
                if f1 >= 1 && f1 <= length(ds)
                    return Int(ds[f1])
                end
            end
        end
    end
    return default_off
end

function _h5_read_1d_slice(pgrp, name::String, f1::Int, default_off::Int, n::Int)
    ds = pgrp["PointData"][name]
    n == 0 && return Float64[]
    off = _h5_point_data_offset(pgrp, name, f1, default_off)
    len = length(ds)
    if off + n <= len
        return ds[(off + 1):(off + n)]
    elseif n <= len
        return ds[1:n]
    else
        return ds[:]
    end
end

function _h5_read_vec3_slice(pgrp, name::String, f1::Int, default_off::Int, n::Int)
    ds = pgrp["PointData"][name]
    n == 0 && return zeros(Float64, 3, 0)
    off = _h5_point_data_offset(pgrp, name, f1, default_off)
    sz = size(ds)
    if length(sz) == 2 && sz[1] == 3
        if off + n <= sz[2]
            return ds[:, (off + 1):(off + n)]
        elseif n <= sz[2]
            return ds[:, 1:n]
        else
            return ds[:, :]
        end
    elseif length(sz) == 2 && sz[2] == 3
        sub = off + n <= sz[1] ? ds[(off + 1):(off + n), :] : ds[1:min(n, sz[1]), :]
        return permutedims(sub)
    end
    return zeros(Float64, 3, n)
end

function _h5_read_points_slice(pgrp, off::Int, n::Int)
    ds = pgrp["Points"]
    n == 0 && return zeros(Float64, 3, 0)
    sz = size(ds)
    if length(sz) == 2 && sz[1] == 3
        if off + n <= sz[2]
            return ds[:, (off + 1):(off + n)]
        elseif n <= sz[2]
            return ds[:, 1:n]
        else
            return ds[:, :]
        end
    elseif length(sz) == 2 && sz[2] == 3
        sub = off + n <= sz[1] ? ds[(off + 1):(off + n), :] : ds[1:min(n, sz[1]), :]
        return permutedims(sub)
    end
    return zeros(Float64, 3, n)
end

function _estimate_dx_from_points(pts::AbstractMatrix, D::Int)::Float64
    n = size(pts, 2)
    n < 2 && return 0.02

    # Collect up to 2000 consecutive finite particles so adjacent neighbors stay in-sample
    sample_cap = min(n, 2000)
    xs = Vector{Float64}(undef, sample_cap)
    ys = Vector{Float64}(undef, sample_cap)
    zs = Vector{Float64}(undef, sample_cap)
    m = 0
    @inbounds for i in 1:n
        x = Float64(pts[1, i])
        y = Float64(pts[2, i])
        z = D == 3 ? Float64(pts[3, i]) : 0.0
        if isfinite(x) && isfinite(y) && isfinite(z)
            m += 1
            xs[m] = x
            ys[m] = y
            zs[m] = z
            m == sample_cap && break
        end
    end
    m < 2 && return 0.02

    q_count = min(m, 384)
    q_stride = max(1, div(m, q_count))
    nn_dists = Float64[]
    sizehint!(nn_dists, q_count)

    @inbounds for qi in 1:q_stride:m
        qx = xs[qi]; qy = ys[qi]; qz = zs[qi]
        best_d2 = Inf
        for j in 1:m
            j == qi && continue
            dx = xs[j] - qx
            dy = ys[j] - qy
            dz = D == 3 ? (zs[j] - qz) : 0.0
            d2 = dx * dx + dy * dy + dz * dz
            if d2 > 1e-24 && d2 < best_d2
                best_d2 = d2
            end
        end
        if isfinite(best_d2) && best_d2 > 0.0
            push!(nn_dists, sqrt(best_d2))
        end
    end

    if isempty(nn_dists)
        span = max(maximum(@view xs[1:m]) - minimum(@view xs[1:m]),
                   maximum(@view ys[1:m]) - minimum(@view ys[1:m]),
                   D == 3 ? (maximum(@view zs[1:m]) - minimum(@view zs[1:m])) : 0.0)
        return (isfinite(span) && span > 0.0) ? max(span / 50.0, 1e-4) : 0.02
    end

    sort!(nn_dists)
    med = nn_dists[cld(length(nn_dists), 2)]
    return (isfinite(med) && med > 1e-9) ? med : 0.02
end

function _median_finite(vals::Vector{Float64}, default::Float64)::Float64
    f = filter(isfinite, vals)
    isempty(f) && return default
    sort!(f)
    return f[cld(length(f), 2)]
end

function _infer_vtkhdf_eos(
    pgrp,
    has_density::Bool,
    has_pressure::Bool,
    has_type::Bool,
    point_offsets::Vector{Int64},
    point_counts::Vector{Int64},
    frame_count::Int,
)
    # Case: ONLY Pressure present (no Density) -> exact linear EOS encoding
    if has_pressure && !has_density
        return (; rho0 = 1000.0, c0 = 100.0, gamma = 1.0, p_bg = 0.0, pressure_only = true, direct_pressure = false)
    end

    # Case: Neither Density nor Pressure
    if !has_density && !has_pressure
        return (; rho0 = 1000.0, c0 = 30.0, gamma = 7.0, p_bg = 0.0, pressure_only = false, direct_pressure = false)
    end

    # Collect fluid samples across up to 3 representative frames
    sample_frames = frame_count <= 1 ? [1] :
        (frame_count == 2 ? [1, 2] : [1, cld(frame_count, 2), frame_count])

    rhos = Float64[]
    pressures = Float64[]

    for f1 in sample_frames
        n = Int(point_counts[f1])
        n == 0 && continue
        off = Int(point_offsets[f1])
        dens_arr = _h5_read_1d_slice(pgrp, "Density", f1, off, n)
        pres_arr = has_pressure ? _h5_read_1d_slice(pgrp, "Pressure", f1, off, n) : nothing
        type_arr = has_type ? _h5_read_1d_slice(pgrp, "Type", f1, off, n) : nothing

        step = max(1, div(n, 1024))
        # Prefer fluid particles (Type == 1) when available
        fluid_found = false
        for i in 1:step:n
            if type_arr !== nothing && Int(type_arr[i]) != 1
                continue
            end
            r = Float64(dens_arr[i])
            if isfinite(r) && r > 0.0
                if pres_arr !== nothing
                    p = Float64(pres_arr[i])
                    if isfinite(p)
                        push!(rhos, r)
                        push!(pressures, p)
                        fluid_found = true
                    end
                else
                    push!(rhos, r)
                    fluid_found = true
                end
            end
        end
        if !fluid_found
            for i in 1:step:n
                r = Float64(dens_arr[i])
                if isfinite(r) && r > 0.0
                    if pres_arr !== nothing
                        p = Float64(pres_arr[i])
                        if isfinite(p)
                            push!(rhos, r)
                            push!(pressures, p)
                        end
                    else
                        push!(rhos, r)
                    end
                end
            end
        end
        length(rhos) >= 2048 && break
    end

    rho_med = _median_finite(rhos, 1000.0)
    if !has_pressure || isempty(pressures)
        rho0 = (10.0 <= rho_med <= 50000.0) ? (abs(rho_med - 1000.0) <= 50.0 ? 1000.0 : rho_med) : 1000.0
        return (; rho0, c0 = 30.0, gamma = 7.0, p_bg = 0.0, pressure_only = false, direct_pressure = false)
    end

    # Scaled OLS fit for Tait EOS: P = B * ((rho / rho0)^7 - 1) + p_bg
    # With u = (rho / rho_ref)^7, P = slope * u + intercept
    n_s = length(rhos)
    rho_ref = (isfinite(rho_med) && rho_med > 0.0) ? rho_med : 1000.0
    u_mean = 0.0
    y_mean = 0.0
    for i in 1:n_s
        u_mean += (rhos[i] / rho_ref)^7
        y_mean += pressures[i]
    end
    u_mean /= n_s
    y_mean /= n_s

    s_uu = 0.0
    s_uy = 0.0
    s_yy = 0.0
    for i in 1:n_s
        du = (rhos[i] / rho_ref)^7 - u_mean
        dy = pressures[i] - y_mean
        s_uu += du * du
        s_uy += du * dy
        s_yy += dy * dy
    end

    if s_uu > 1e-18
        r2 = s_yy > 1e-12 ? (s_uy * s_uy) / (s_uu * s_yy) : 1.0
        slope = s_uy / s_uu
        intercept = y_mean - slope * u_mean
        if slope > 0.0 && r2 >= 0.90
            B = -intercept
            if B > 0.0
                rho0 = rho_ref * (B / slope)^(1.0 / 7.0)
                c0 = sqrt(7.0 * B / rho0)
                if isfinite(rho0) && 10.0 <= rho0 <= 50000.0 && isfinite(c0) && 0.05 <= c0 <= 10000.0
                    # Snap near-exact 1000.0 to clean 1000.0 if very close
                    if abs(rho0 - 1000.0) < 1e-2
                        rho0 = 1000.0
                    end
                    return (; rho0, c0, gamma = 7.0, p_bg = 0.0, pressure_only = false, direct_pressure = false)
                end
            end
            # Fallback for nonzero BackgroundPressure with rho0 = 1000.0
            rho0_fb = (abs(rho_ref - 1000.0) <= 50.0) ? 1000.0 : rho_ref
            B_fb = slope * (rho0_fb / rho_ref)^7
            c0_fb = sqrt(7.0 * B_fb / rho0_fb)
            p_bg_fb = intercept + B_fb
            if isfinite(c0_fb) && 0.05 <= c0_fb <= 10000.0 && isfinite(p_bg_fb)
                return (; rho0 = rho0_fb, c0 = c0_fb, gamma = 7.0, p_bg = p_bg_fb, pressure_only = false, direct_pressure = false)
            end
        end
    end

    rho0 = (10.0 <= rho_med <= 50000.0) ? (abs(rho_med - 1000.0) <= 50.0 ? 1000.0 : rho_med) : 1000.0
    p_med = _median_finite(pressures, 0.0)
    return (; rho0, c0 = 30.0, gamma = 7.0, p_bg = abs(p_med) > 1.0 ? p_med : 0.0, pressure_only = false, direct_pressure = s_yy > 1e-6)
end

function _read_block_probe_names(blk, count::Int, prefix::String)::Vector{String}
    if haskey(blk, "FieldData") && haskey(blk["FieldData"], "Names")
        raw = read(blk["FieldData"]["Names"])
        names = String[String(rstrip(string(x), '\0')) for x in raw]
        length(names) == count && return names
    end
    attr_names = _h5_attr_string(blk, "Names", "")
    if !isempty(attr_names)
        parts = String[String(s) for s in split(attr_names, '\n')]
        length(parts) == count && return parts
    end
    return String["$(prefix)_$(i)" for i in 1:count]
end

function _extract_vtkhdf_measurements(root::HDF5.Group, default_times::Vector{Float64}, dims::Int)
    has_p  = haskey(root, "PressureProbes")
    has_v  = haskey(root, "VelocityProbes")
    has_wc = haskey(root, "WaterColumnProbes")
    has_fs = haskey(root, "FreeSurface")
    if !(has_p || has_v || has_wc || has_fs)
        return (; config = nothing, history = nothing, kernel_info = nothing, coord_dim = 0)
    end

    first_blk = has_p ? root["PressureProbes"] :
                (has_v ? root["VelocityProbes"] :
                (has_wc ? root["WaterColumnProbes"] : root["FreeSurface"]))

    coord_dim = _h5_attr_int(first_blk, "CoordinateDimension", 0)
    vertical_axis = _h5_attr_int(first_blk, "VerticalAxis", coord_dim > 0 ? coord_dim : dims)
    sample_every = max(1, _h5_attr_int(first_blk, "SampleEveryOutputFrames", 1))

    # Extract kernel metadata if present on PressureProbes or VelocityProbes
    kernel_info = nothing
    for kname in ("PressureProbes", "VelocityProbes")
        haskey(root, kname) || continue
        kblk = root[kname]
        ktype = _h5_attr_string(kblk, "Kernel", "")
        kh = _h5_attr_number(kblk, "SmoothingLength", NaN)
        kH = _h5_attr_number(kblk, "SupportRadius", NaN)
        if !isempty(ktype) && isfinite(kh) && kh > 0.0 && isfinite(kH) && kH > 0.0
            kernel_info = (; kernel_name = ktype, h = kh, H = kH)
            break
        end
    end

    times = if haskey(first_blk, "Steps") && haskey(first_blk["Steps"], "Values")
        Float64.(read(first_blk["Steps"]["Values"]))
    else
        copy(default_times)
    end
    nframes = length(times)

    # Read Sampled flags from first available block
    sampled = fill(true, nframes)
    if nframes > 0 && haskey(first_blk, "PointData") && haskey(first_blk["PointData"], "Sampled")
        npts0 = Int(first(read(first_blk["NumberOfPoints"])))
        raw_s = read(first_blk["PointData"]["Sampled"])
        if npts0 > 0 && length(raw_s) >= npts0 * nframes
            smat = reshape(raw_s[1:(npts0 * nframes)], npts0, nframes)
            sampled = Bool[smat[1, f] != 0 for f in 1:nframes]
        end
    end

    # 1. PressureProbes
    cfg_pressure = Any[]
    hist_pressure = nothing
    hist_pressure_locs = nothing
    if has_p && nframes > 0
        blk = root["PressureProbes"]
        np = Int(first(read(blk["NumberOfPoints"])))
        if np > 0
            names = _read_block_probe_names(blk, np, "P")
            pts = Float64.(read(blk["Points"]))
            poffs = haskey(blk, "Steps") && haskey(blk["Steps"], "PointOffsets") ?
                Int64.(read(blk["Steps"]["PointOffsets"])) : zeros(Int64, nframes)
            is_dynamic = size(pts, 2) >= np * nframes && any(!iszero, poffs)
            for i in 1:np
                push!(cfg_pressure, (;
                    name = names[i],
                    location = [pts[1, i], pts[2, i], pts[3, i]],
                    moving = is_dynamic,
                ))
            end
            raw_p = Float64.(read(blk["PointData"]["Pressure"]))
            if length(raw_p) >= np * nframes
                pmat = reshape(raw_p[1:(np * nframes)], np, nframes)
                hist_pressure = Vector{Vector{Float64}}(undef, nframes)
                hist_pressure_locs = Vector{Vector{NTuple{3, Float64}}}(undef, nframes)
                for f in 1:nframes
                    hist_pressure[f] = Float64[pmat[i, f] for i in 1:np]
                    o = is_dynamic ? Int(poffs[f]) : 0
                    hist_pressure_locs[f] = NTuple{3, Float64}[
                        (pts[1, o + i], pts[2, o + i], pts[3, o + i]) for i in 1:np
                    ]
                end
            end
        end
    end

    # 2. VelocityProbes
    cfg_velocity = Any[]
    hist_velocity = nothing
    hist_velocity_locs = nothing
    if has_v && nframes > 0
        blk = root["VelocityProbes"]
        nv = Int(first(read(blk["NumberOfPoints"])))
        if nv > 0
            names = _read_block_probe_names(blk, nv, "V")
            pts = Float64.(read(blk["Points"]))
            poffs = haskey(blk, "Steps") && haskey(blk["Steps"], "PointOffsets") ?
                Int64.(read(blk["Steps"]["PointOffsets"])) : zeros(Int64, nframes)
            is_dynamic = size(pts, 2) >= nv * nframes && any(!iszero, poffs)
            for i in 1:nv
                push!(cfg_velocity, (;
                    name = names[i],
                    location = [pts[1, i], pts[2, i], pts[3, i]],
                    moving = is_dynamic,
                ))
            end
            raw_v = Float64.(read(blk["PointData"]["Velocity"]))
            if size(raw_v, 1) == 3 && size(raw_v, 2) >= nv * nframes
                hist_velocity = Vector{Vector{NTuple{3, Float64}}}(undef, nframes)
                hist_velocity_locs = Vector{Vector{NTuple{3, Float64}}}(undef, nframes)
                for f in 1:nframes
                    base = (f - 1) * nv
                    hist_velocity[f] = NTuple{3, Float64}[
                        (raw_v[1, base + i], raw_v[2, base + i], raw_v[3, base + i]) for i in 1:nv
                    ]
                    o = is_dynamic ? Int(poffs[f]) : 0
                    hist_velocity_locs[f] = NTuple{3, Float64}[
                        (pts[1, o + i], pts[2, o + i], pts[3, o + i]) for i in 1:nv
                    ]
                end
            end
        end
    end

    # 3. WaterColumnProbes
    cfg_wc = Any[]
    hist_wc = nothing
    hist_wc_locs = nothing
    if has_wc && nframes > 0
        blk = root["WaterColumnProbes"]
        nc = Int(first(read(blk["NumberOfPoints"])))
        if nc > 0
            names = _read_block_probe_names(blk, nc, "WC")
            pts = Float64.(read(blk["Points"]))
            poffs = haskey(blk, "Steps") && haskey(blk["Steps"], "PointOffsets") ?
                Int64.(read(blk["Steps"]["PointOffsets"])) : zeros(Int64, nframes)
            is_dynamic = size(pts, 2) >= nc * nframes && (nframes == 1 || any(!iszero, poffs))
            radii = haskey(blk["PointData"], "Radius") ? Float64.(read(blk["PointData"]["Radius"])) : fill(0.0, nc)
            raw_h = Float64.(read(blk["PointData"]["WaterColumnHeight"]))
            if length(raw_h) >= nc * nframes
                hmat = reshape(raw_h[1:(nc * nframes)], nc, nframes)
                for i in 1:nc
                    loc = [pts[1, i], pts[2, i], pts[3, i]]
                    if 1 <= vertical_axis <= 3 && isfinite(hmat[i, 1])
                        loc[vertical_axis] -= hmat[i, 1]
                    end
                    push!(cfg_wc, (;
                        name = names[i],
                        location = loc,
                        radius = i <= length(radii) ? radii[i] : 0.0,
                    ))
                end
                hist_wc = Vector{Vector{Float64}}(undef, nframes)
                hist_wc_locs = Vector{Vector{NTuple{3, Float64}}}(undef, nframes)
                for f in 1:nframes
                    hist_wc[f] = Float64[hmat[i, f] for i in 1:nc]
                    o = is_dynamic ? Int(poffs[f]) : 0
                    hist_wc_locs[f] = NTuple{3, Float64}[
                        (pts[1, o + i], pts[2, o + i], pts[3, o + i]) for i in 1:nc
                    ]
                end
            end
        end
    end

    # 4. FreeSurface
    cfg_fs = nothing
    hist_fs = nothing
    if has_fs && nframes > 0
        blk = root["FreeSurface"]
        ns = Int(first(read(blk["NumberOfPoints"])))
        if ns > 0
            pts = Float64.(read(blk["Points"]))
            fd = haskey(blk, "FieldData") ? blk["FieldData"] : nothing
            lower = (fd !== nothing && haskey(fd, "DomainLower")) ? Float64.(read(fd["DomainLower"])) : Float64[]
            upper = (fd !== nothing && haskey(fd, "DomainUpper")) ? Float64.(read(fd["DomainUpper"])) : Float64[]
            spacing = (fd !== nothing && haskey(fd, "Spacing")) ? Float64(first(read(fd["Spacing"]))) : 0.0
            shape = (fd !== nothing && haskey(fd, "GridShape")) ? Int.(read(fd["GridShape"])) : Int[ns]
            axes = (fd !== nothing && haskey(fd, "HorizontalAxes")) ? Int.(read(fd["HorizontalAxes"])) : Int[1]
            fs_locs = Vector{Vector{Float64}}(undef, ns)
            for i in 1:ns
                loc = [pts[1, i], pts[2, i], pts[3, i]]
                if 1 <= vertical_axis <= length(lower)
                    loc[vertical_axis] = lower[vertical_axis]
                end
                fs_locs[i] = loc
            end
            cfg_fs = (;
                lower = lower,
                upper = upper,
                spacing = spacing,
                shape = shape,
                axes = axes,
                locations = fs_locs,
            )
            raw_fs = Float64.(read(blk["PointData"]["FreeSurfaceHeight"]))
            if length(raw_fs) >= ns * nframes
                fsmat = reshape(raw_fs[1:(ns * nframes)], ns, nframes)
                hist_fs = Vector{Vector{Float64}}(undef, nframes)
                for f in 1:nframes
                    hist_fs[f] = Float64[fsmat[i, f] for i in 1:ns]
                end
            end
        end
    end

    config = (;
        verticalAxis = vertical_axis,
        sampleEvery = sample_every,
        pressureProbes = cfg_pressure,
        velocityProbes = cfg_velocity,
        waterColumnProbes = cfg_wc,
        freeSurface = cfg_fs,
    )
    history = (;
        type = "measurement_history",
        config = config,
        times = times,
        sampled = sampled,
        pressure = hist_pressure,
        pressureLocations = hist_pressure_locs,
        velocity = hist_velocity,
        velocityLocations = hist_velocity_locs,
        waterColumn = hist_wc,
        waterColumnLocations = hist_wc_locs,
        freeSurface = hist_fs,
    )
    return (; config, history, kernel_info, coord_dim)
end

function _extract_vtkhdf_floating(root::HDF5.Group)
    haskey(root, "FloatingBodies") || return (; frames = nothing, markers = Int[])
    blk = root["FloatingBodies"]
    haskey(blk, "Points") || return (; frames = nothing, markers = Int[])
    pts = Float64.(read(blk["Points"]))
    npts_arr = haskey(blk, "NumberOfPoints") ? Int64.(read(blk["NumberOfPoints"])) : Int64[size(pts, 2)]
    poffs = haskey(blk, "Steps") && haskey(blk["Steps"], "PointOffsets") ?
        Int64.(read(blk["Steps"]["PointOffsets"])) : zeros(Int64, length(npts_arr))
    nframes = length(npts_arr)
    nframes == 0 && return (; frames = nothing, markers = Int[])

    pd = haskey(blk, "PointData") ? blk["PointData"] : nothing
    body_ids = (pd !== nothing && haskey(pd, "Body")) ? Int.(read(pd["Body"])) : nothing
    markers_arr = (pd !== nothing && haskey(pd, "GroupMarker")) ? Int.(read(pd["GroupMarker"])) : nothing
    vels = (pd !== nothing && haskey(pd, "Velocity")) ? Float64.(read(pd["Velocity"])) : nothing
    forces = (pd !== nothing && haskey(pd, "Force")) ? Float64.(read(pd["Force"])) : nothing
    torques = (pd !== nothing && haskey(pd, "Torque")) ? Float64.(read(pd["Torque"])) : nothing
    con_forces = (pd !== nothing && haskey(pd, "ConstraintForce")) ? Float64.(read(pd["ConstraintForce"])) : nothing
    con_torques = (pd !== nothing && haskey(pd, "ConstraintTorque")) ? Float64.(read(pd["ConstraintTorque"])) : nothing
    grav_forces = (pd !== nothing && haskey(pd, "GravityForce")) ? Float64.(read(pd["GravityForce"])) : nothing
    tot_forces = (pd !== nothing && haskey(pd, "TotalForce")) ? Float64.(read(pd["TotalForce"])) : nothing

    frames = Vector{Any}(undef, nframes)
    markers_out = Int[]
    for f in 1:nframes
        nb = Int(npts_arr[f])
        off = Int(poffs[f])
        bodies = Vector{Any}(undef, nb)
        for b in 1:nb
            idx = off + b
            gm = (markers_arr !== nothing && idx <= length(markers_arr)) ? markers_arr[idx] : b
            if f == 1
                push!(markers_out, gm)
            end
            load3 = (forces !== nothing && idx <= size(forces, 2)) ? [forces[1, idx], forces[2, idx], forces[3, idx]] : [0.0, 0.0, 0.0]
            grav3 = (grav_forces !== nothing && idx <= size(grav_forces, 2)) ? [grav_forces[1, idx], grav_forces[2, idx], grav_forces[3, idx]] : [0.0, 0.0, 0.0]
            con3 = (con_forces !== nothing && idx <= size(con_forces, 2)) ? [con_forces[1, idx], con_forces[2, idx], con_forces[3, idx]] : [0.0, 0.0, 0.0]
            net3 = (tot_forces !== nothing && idx <= size(tot_forces, 2)) ?
                [tot_forces[1, idx], tot_forces[2, idx], tot_forces[3, idx]] :
                [load3[1] + grav3[1] + con3[1], load3[2] + grav3[2] + con3[2], load3[3] + grav3[3] + con3[3]]
            tq3 = (torques !== nothing && idx <= size(torques, 2)) ? [torques[1, idx], torques[2, idx], torques[3, idx]] : [0.0, 0.0, 0.0]
            ctq3 = (con_torques !== nothing && idx <= size(con_torques, 2)) ? [con_torques[1, idx], con_torques[2, idx], con_torques[3, idx]] : [0.0, 0.0, 0.0]
            z3 = [0.0, 0.0, 0.0]
            bodies[b] = (;
                kind = "Floating",
                body = (body_ids !== nothing && idx <= length(body_ids)) ? body_ids[idx] : b,
                groupMarker = gm,
                center = [pts[1, idx], pts[2, idx], pts[3, idx]],
                velocity = (vels !== nothing && idx <= size(vels, 2)) ? [vels[1, idx], vels[2, idx], vels[3, idx]] : [0.0, 0.0, 0.0],
                force = load3,
                netForce = net3,
                torque = [tq3[1] + ctq3[1], tq3[2] + ctq3[2], tq3[3] + ctq3[3]],
                contributions = (; fluid = load3, gravity = grav3, spring = z3, constraint = con3),
                torqueContributions = (; fluid = tq3, spring = z3, constraint = ctq3),
            )
        end
        frames[f] = bodies
    end
    return (; frames, markers = markers_out)
end

function _extract_vtkhdf_damping(root::HDF5.Group, dims::Int)
    haskey(root, "DampingZones") || return Any[]
    blk = root["DampingZones"]
    haskey(blk, "Points") || return Any[]
    pts = Float64.(read(blk["Points"]))
    npts = haskey(blk, "NumberOfPoints") ? Int(first(read(blk["NumberOfPoints"]))) : size(pts, 2)
    npts <= 0 && return Any[]
    npts = min(npts, size(pts, 2))
    zone_ids = if haskey(blk, "PointData") && haskey(blk["PointData"], "ZoneId")
        raw = read(blk["PointData"]["ZoneId"])
        Int[Int(raw[i]) for i in 1:min(npts, length(raw))]
    else
        ones(Int, npts)
    end
    bounds = Dict{Int, Tuple{Vector{Float64}, Vector{Float64}}}()
    for i in 1:length(zone_ids)
        zid = zone_ids[i]
        p = [Float64(pts[k, i]) for k in 1:dims]
        all(isfinite, p) || continue
        if haskey(bounds, zid)
            lo, hi = bounds[zid]
            for k in 1:dims
                p[k] < lo[k] && (lo[k] = p[k])
                p[k] > hi[k] && (hi[k] = p[k])
            end
        else
            bounds[zid] = (copy(p), copy(p))
        end
    end
    out = Any[]
    for zid in sort!(collect(keys(bounds)))
        lo, hi = bounds[zid]
        push!(out, (; id = zid, kind = "box", minPoint = lo, maxPoint = hi, rate = 0.0))
    end
    return out
end

function _vtkhdf_alphaD(kernel_name::String, D::Int, h::Float64)::Float64
    if occursin("CubicSpline", kernel_name)
        return D == 2 ? (10.0 / (7.0 * pi * h^2)) : (1.0 / (pi * h^3))
    else
        return D == 2 ? (7.0 / (4.0 * pi * h^2)) : (21.0 / (16.0 * pi * h^3))
    end
end

function _index_vtkhdf_file(filepath::String, display_name::String; owned_temp::Bool = false)::VTKHDFSession
    f = h5open(filepath, "r")
    try
        haskey(f, "VTKHDF") || error("HDF5 file does not contain a /VTKHDF group")
        top = f["VTKHDF"]
        top_type = _h5_attr_string(top, "Type", "PolyData")

        is_multiblock = (top_type == "MultiBlockDataSet" || top_type == "PartitionedDataSetCollection")
        particle_group_path = if is_multiblock
            if haskey(top, "Particles")
                "/VTKHDF/Particles"
            else
                reserved = Set(["Assembly", "PressureProbes", "VelocityProbes", "WaterColumnProbes",
                                "FreeSurface", "FloatingBodies", "DampingZones", "DampingProfiles"])
                found = ""
                for k in keys(top)
                    k in reserved && continue
                    child = top[k]
                    if child isa HDF5.Group && haskey(child, "Points")
                        found = "/VTKHDF/" * k
                        break
                    end
                end
                isempty(found) && error("MultiBlockDataSet does not contain a particle PolyData block")
                found
            end
        else
            "/VTKHDF"
        end

        pgrp = f[particle_group_path]
        haskey(pgrp, "Points") || error("VTKHDF particle group has no Points dataset")

        is_temporal = haskey(pgrp, "Steps")
        local times::Vector{Float64}
        local point_offsets::Vector{Int64}
        local point_counts::Vector{Int64}
        if is_temporal
            steps = pgrp["Steps"]
            times = haskey(steps, "Values") ? Float64.(read(steps["Values"])) : Float64[]
            frame_count = length(times)
            if frame_count == 0
                np_static = haskey(pgrp, "NumberOfPoints") ? Int64(first(read(pgrp["NumberOfPoints"]))) : Int64(size(pgrp["Points"], 2))
                times = [0.0]
                point_offsets = Int64[0]
                point_counts = Int64[np_static]
                frame_count = 1
                is_temporal = false
            else
                raw_offsets = haskey(steps, "PointOffsets") ? Int64.(read(steps["PointOffsets"])) : zeros(Int64, frame_count)
                raw_counts = haskey(pgrp, "NumberOfPoints") ? Int64.(read(pgrp["NumberOfPoints"])) : fill(Int64(size(pgrp["Points"], 2)), frame_count)
                fallback_offset = isempty(raw_offsets) ? Int64(0) : last(raw_offsets)
                fallback_count = isempty(raw_counts) ? Int64(size(pgrp["Points"], 2)) : last(raw_counts)
                point_offsets = length(raw_offsets) >= frame_count ? raw_offsets[1:frame_count] : vcat(raw_offsets, fill(fallback_offset, frame_count - length(raw_offsets)))
                point_counts = length(raw_counts) >= frame_count ? raw_counts[1:frame_count] : vcat(raw_counts, fill(fallback_count, frame_count - length(raw_counts)))
            end
        else
            frame_count = 1
            times = [0.0]
            np_static = haskey(pgrp, "NumberOfPoints") ? Int64(first(read(pgrp["NumberOfPoints"]))) : Int64(size(pgrp["Points"], 2))
            point_offsets = Int64[0]
            point_counts = Int64[np_static]
        end

        point_data_names = haskey(pgrp, "PointData") ? collect(String, keys(pgrp["PointData"])) : String[]
        has_velocity     = "Velocity" in point_data_names
        density_field_name = ("Density" in point_data_names) ? "Density" : (("Rhop" in point_data_names) ? "Rhop" : "")
        has_density      = !isempty(density_field_name)
        has_pressure     = "Pressure" in point_data_names
        has_type         = "Type" in point_data_names
        has_group_marker = "GroupMarker" in point_data_names
        has_acceleration = "Acceleration" in point_data_names

        # Read Frame 1 positions (and Type) for dimensionality, bounds, typeCounts & dx
        n1 = Int(point_counts[1])
        off1 = Int(point_offsets[1])
        pts1 = _h5_read_points_slice(pgrp, off1, n1)
        type1 = has_type && n1 > 0 ? _h5_read_1d_slice(pgrp, "Type", 1, off1, n1) : nothing

        # Extract auxiliary multiblock info first (may provide CoordinateDimension & Kernel attrs)
        meas = is_multiblock ? _extract_vtkhdf_measurements(top, times, 3) :
            (; config = nothing, history = nothing, kernel_info = nothing, coord_dim = 0)
        flt = is_multiblock ? _extract_vtkhdf_floating(top) : (; frames = nothing, markers = Int[])

        # Detect 2D vs 3D from Frame 1 z coordinates (or CoordinateDimension attr)
        z_min = Inf; z_max = -Inf
        has_finite_z = false
        for i in 1:size(pts1, 2)
            z = Float64(pts1[3, i])
            isfinite(z) || continue
            has_finite_z = true
            z < z_min && (z_min = z)
            z > z_max && (z_max = z)
        end
        dimensions = if meas.coord_dim in (2, 3)
            meas.coord_dim
        elseif !has_finite_z
            3
        elseif max(abs(z_min), abs(z_max)) < 1e-9 && (z_max - z_min) < 1e-9
            2
        else
            3
        end

        damping_zones = is_multiblock ? _extract_vtkhdf_damping(top, dimensions) : Any[]

        # Initial bounds (ignoring non-finite coords and Frozen particles unless all are Frozen) & typeCounts
        a_min = [Inf, Inf, dimensions == 3 ? Inf : 0.0]
        a_max = [-Inf, -Inf, dimensions == 3 ? -Inf : 0.0]
        f_min = [Inf, Inf, dimensions == 3 ? Inf : 0.0]
        f_max = [-Inf, -Inf, dimensions == 3 ? -Inf : 0.0]
        has_active = false
        has_frozen = false
        n_fluid = 0; n_fixed = 0; n_moving = 0; n_floating = 0; n_frozen = 0

        @inbounds for i in 1:size(pts1, 2)
            tc = type1 === nothing ? 1 : Int(type1[i])
            if tc == 1
                n_fluid += 1
            elseif tc == 2
                n_fixed += 1
            elseif tc == 3
                n_moving += 1
            elseif tc == 4
                n_floating += 1
            elseif tc == 5
                n_frozen += 1
            end

            x = Float64(pts1[1, i])
            y = Float64(pts1[2, i])
            z = dimensions == 3 ? Float64(pts1[3, i]) : 0.0
            (isfinite(x) && isfinite(y) && isfinite(z)) || continue

            if tc != 5
                has_active = true
                x < a_min[1] && (a_min[1] = x); x > a_max[1] && (a_max[1] = x)
                y < a_min[2] && (a_min[2] = y); y > a_max[2] && (a_max[2] = y)
                if dimensions == 3
                    z < a_min[3] && (a_min[3] = z); z > a_max[3] && (a_max[3] = z)
                end
            else
                has_frozen = true
                x < f_min[1] && (f_min[1] = x); x > f_max[1] && (f_max[1] = x)
                y < f_min[2] && (f_min[2] = y); y > f_max[2] && (f_max[2] = y)
                if dimensions == 3
                    z < f_min[3] && (f_min[3] = z); z > f_max[3] && (f_max[3] = z)
                end
            end
        end
        bmin, bmax = if has_active
            (a_min, a_max)
        elseif has_frozen
            (f_min, f_max)
        else
            ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        end

        embedded_meta = _read_embedded_sim_metadata(top, pgrp)
        embedded_consts = (embedded_meta !== nothing && get(embedded_meta, "constants", nothing) isa Dict{String, Any}) ?
            embedded_meta["constants"]::Dict{String, Any} : nothing
        embedded_models = (embedded_meta !== nothing && get(embedded_meta, "models", nothing) isa Dict{String, Any}) ?
            embedded_meta["models"]::Dict{String, Any} : nothing
        is_isph_meta = embedded_models !== nothing &&
            occursin("ISPHTimeStepping", string(get(embedded_models, "timeStepping", "")))

        dx = if embedded_consts !== nothing && get(embedded_consts, "dx", nothing) isa Number
            Float64(embedded_consts["dx"])
        else
            _estimate_dx_from_points(pts1, dimensions)
        end
        if embedded_consts !== nothing &&
           get(embedded_consts, "h", nothing) isa Number &&
           get(embedded_consts, "H", nothing) isa Number
            kernel_name = string(get(embedded_consts, "kernelType", "WendlandC2"))
            h = Float64(embedded_consts["h"])
            H = Float64(embedded_consts["H"])
        elseif meas.kernel_info !== nothing
            kernel_name = meas.kernel_info.kernel_name
            h = meas.kernel_info.h
            H = meas.kernel_info.H
        else
            kernel_name = "WendlandC2"
            h = 1.3 * sqrt(Float64(dimensions)) * dx
            H = 2.0 * h
        end
        k_val = h > 0.0 ? H / h : 2.0
        alphaD = _vtkhdf_alphaD(kernel_name, dimensions, h)
        eta2 = (0.01 * h)^2

        eos = if embedded_consts !== nothing &&
                 get(embedded_consts, "rho0", nothing) isa Number &&
                 get(embedded_consts, "c0", nothing) isa Number &&
                 get(embedded_consts, "gamma", nothing) isa Number
            (;
                rho0 = Float64(embedded_consts["rho0"]),
                c0 = Float64(embedded_consts["c0"]),
                gamma = Float64(embedded_consts["gamma"]),
                p_bg = Float64(get(embedded_consts, "backgroundPressure", 0.0)),
                pressure_only = false,
                direct_pressure = has_pressure && (is_isph_meta || !has_density),
            )
        else
            _infer_vtkhdf_eos(pgrp, has_density, has_pressure, has_type, point_offsets, point_counts, frame_count)
        end
        m0 = eos.rho0 * dx^dimensions

        type_counts = (;
            Fluid = n_fluid,
            Fixed = n_fixed,
            Moving = n_moving,
            Floating = n_floating,
            Frozen = n_frozen,
        )

        # Build sim_init: prefer embedded SPHExampleMetaData when present, falling back to inferred metadata
        sim_name = first(splitext(basename(display_name)))
        sim_init = if embedded_meta !== nothing
            merged = copy(embedded_meta)
            merged["type"] = "sim_init"
            merged["source"] = "vtkhdf"
            if isempty(string(get(merged, "simulationName", "")))
                merged["simulationName"] = sim_name
            end
            merged["saveLocation"] = owned_temp ? "" : dirname(filepath)
            merged["dimensions"] = dimensions
            merged["initialTime"] = first(times)
            merged["simulationTime"] = last(times)
            merged["particleCount"] = n1
            merged["typeCounts"] = type_counts
            merged["initialBounds"] = (; min = bmin, max = bmax)
            merged["outputVariables"] = point_data_names
            merged["hasFloating"] = flt.frames !== nothing
            if !isempty(flt.markers)
                merged["floatingMarkers"] = flt.markers
            end
            if meas.config !== nothing
                merged["measurements"] = meas.config
            end
            if !isempty(damping_zones) && get(merged, "dampingZones", nothing) === nothing
                merged["dampingZones"] = damping_zones
            end
            merged["viewerConfig"] = (; maxFps = 60.0, maxParticles = 0)
            merged
        else
            (;
                type = "sim_init",
                source = "vtkhdf",
                simulationName = sim_name,
                saveLocation = owned_temp ? "" : dirname(filepath),
                dimensions = dimensions,
                floatType = "Float32",
                positionFloatType = "Float64",
                hostPositionFloatType = "Float64",
                initialTime = first(times),
                simulationTime = last(times),
                outputSchedule = "$(frame_count) frames",
                particleCount = n1,
                constants = (;
                    dx = dx,
                    h = h,
                    H = H,
                    k = k_val,
                    alphaD = alphaD,
                    eta2 = eta2,
                    kernelType = kernel_name,
                    rho0 = eos.rho0,
                    c0 = eos.c0,
                    gamma = eos.gamma,
                    g = 9.81,
                    CFL = 0.2,
                    m0 = m0,
                    deltaPhi = 0.1,
                    backgroundPressure = eos.p_bg,
                ),
                models = (;
                    kernel = kernel_name,
                    viscosity = "VTKHDF Replay",
                    densityDiffusion = "VTKHDF Replay",
                    timeStepping = is_temporal ? "Temporal VTKHDF" : "Static VTKHDF",
                    boundaryMode = "VTKHDF",
                    clonedPressureBoundary = false,
                    shiftingMode = "None",
                    kernelOutputMode = "NoKernelOutput",
                    logMode = "NoLog",
                    variableResolution = length(unique(point_counts)) > 1,
                ),
                gpuConfig = nothing,
                gpuInfo = nothing,
                geometries = Any[],
                typeCounts = type_counts,
                initialBounds = (; min = bmin, max = bmax),
                pressureRange = nothing,
                outputVariables = point_data_names,
                hasFloating = flt.frames !== nothing,
                floatingMarkers = flt.markers,
                exportGridCells = false,
                cellEdge = H,
                periodicity = nothing,
                dampingZones = damping_zones,
                measurements = meas.config,
                viewerConfig = (; maxFps = 60.0, maxParticles = 0),
            )
        end

        sid = bytes2hex(sha1(string(time_ns(), ":", rand(UInt64), ":", filepath)))[1:16]
        return VTKHDFSession(
            sid,
            basename(display_name),
            filepath,
            owned_temp,
            ReentrantLock(),
            f,
            particle_group_path,
            is_multiblock,
            is_temporal,
            dimensions,
            frame_count,
            times,
            point_offsets,
            point_counts,
            point_data_names,
            has_velocity,
            has_density,
            density_field_name,
            has_pressure,
            has_type,
            has_group_marker,
            has_acceleration,
            eos.pressure_only,
            eos.direct_pressure,
            eos.rho0,
            eos.c0,
            eos.gamma,
            eos.p_bg,
            dx,
            h,
            H,
            kernel_name,
            (; min = bmin, max = bmax),
            sim_init,
            meas.history,
            flt.frames,
            ReentrantLock(),
            Dict{Tuple{Int, Int}, Vector{UInt8}}(),
            Tuple{Int, Int}[],
            0,
            Threads.Atomic{Int}(0),
        )
    catch
        try
            isopen(f) && close(f)
        catch
        end
        rethrow()
    end
end

function open_vtkhdf_session!(v::LiveViewer, filepath::String; owned_temp::Bool = false, display_name::String = basename(filepath))::VTKHDFSession
    sess = _index_vtkhdf_file(filepath, display_name; owned_temp = owned_temp)
    lock(v.vtkhdf_lock) do
        v.vtkhdf_sessions[sess.id] = sess
    end
    return sess
end

function _vtkhdf_session_summary(sess::VTKHDFSession)
    return (;
        sessionId = sess.id,
        filename = sess.filename,
        filepath = sess.owned_temp ? nothing : sess.filepath,
        isTemporal = sess.is_temporal,
        isMultiblock = sess.is_multiblock,
        dimensions = sess.dimensions,
        frameCount = sess.frame_count,
        times = sess.times,
        pointCounts = sess.point_counts,
        pointDataNames = sess.point_data_names,
        pressureOnlyMode = sess.pressure_only_mode,
        directPressureMode = sess.direct_pressure_mode,
        simInit = sess.sim_init,
        measurementHistory = sess.measurement_history,
        floatingFrames = sess.floating_frames,
    )
end

function _pack_vtkhdf_frame_binary(sess::VTKHDFSession, frame0::Int, max_particles::Int)::Vector{UInt8}
    f1 = frame0 + 1
    local pts, vels, dens, pres, types, groups, accs, total_n, sim_time
    lock(sess.lock) do
        isopen(sess.file) || error("VTKHDF session has been closed")
        pgrp = sess.file[sess.particle_group_path]
        off = Int(sess.point_offsets[f1])
        total_n = Int(sess.point_counts[f1])
        sim_time = sess.times[f1]
        pts    = _h5_read_points_slice(pgrp, off, total_n)
        vels   = sess.has_velocity ? _h5_read_vec3_slice(pgrp, "Velocity", f1, off, total_n) : nothing
        dens   = sess.has_density ? _h5_read_1d_slice(pgrp, sess.density_field_name, f1, off, total_n) : nothing
        pres   = (sess.pressure_only_mode || sess.direct_pressure_mode) ? _h5_read_1d_slice(pgrp, "Pressure", f1, off, total_n) : nothing
        types  = sess.has_type ? _h5_read_1d_slice(pgrp, "Type", f1, off, total_n) : nothing
        groups = sess.has_group_marker ? _h5_read_1d_slice(pgrp, "GroupMarker", f1, off, total_n) : nothing
        accs   = sess.has_acceleration ? _h5_read_vec3_slice(pgrp, "Acceleration", f1, off, total_n) : nothing
    end

    D = sess.dimensions
    n_avail = min(total_n, size(pts, 2))
    stride = (max_particles > 0 && n_avail > max_particles) ? cld(n_avail, max_particles) : 1
    out_n = n_avail == 0 ? 0 : cld(n_avail, stride)
    has_vel = vels !== nothing && size(vels, 2) >= n_avail
    has_rho = dens !== nothing && length(dens) >= n_avail
    has_pre = pres !== nothing && length(pres) >= n_avail
    has_typ = types !== nothing && length(types) >= n_avail
    has_grp = groups !== nothing && length(groups) >= n_avail
    has_acc = accs !== nothing && size(accs, 2) >= n_avail
    has_direct_prs = sess.direct_pressure_mode && has_pre
    acc_bytes = has_acc ? out_n * sizeof(Float32) : 0
    prs_bytes = has_direct_prs ? out_n * sizeof(Float32) : 0

    buf = Vector{UInt8}(undef, SPHV_HEADER_BYTES + out_n * sizeof(LiveParticleRecord) + acc_bytes + prs_bytes)

    min_x = typemax(Float32); min_y = typemax(Float32); min_z = D == 3 ? typemax(Float32) : 0.0f0
    max_x = -typemax(Float32); max_y = -typemax(Float32); max_z = D == 3 ? -typemax(Float32) : 0.0f0
    fmin_x = typemax(Float32); fmin_y = typemax(Float32); fmin_z = D == 3 ? typemax(Float32) : 0.0f0
    fmax_x = -typemax(Float32); fmax_y = -typemax(Float32); fmax_z = D == 3 ? -typemax(Float32) : 0.0f0
    has_active = false
    has_frozen = false
    max_v2 = 0.0f0

    start_byte = SPHV_HEADER_BYTES + 1
    GC.@preserve buf begin
        dst = Ptr{LiveParticleRecord}(pointer(buf, start_byte))
        idx = 1
        @inbounds for out_i in 1:out_n
            px = Float32(pts[1, idx])
            py = Float32(pts[2, idx])
            pz = D == 3 ? Float32(pts[3, idx]) : 0.0f0

            tcode = has_typ ? UInt32(clamp(Int(types[idx]), 0, 255)) : UInt32(1)
            gcode = has_grp ? (UInt32(max(0, Int(groups[idx]))) & UInt32(0xffff)) : UInt32(0)

            if isfinite(px) && isfinite(py) && isfinite(pz)
                if tcode != UInt32(5)
                    has_active = true
                    if px < min_x; min_x = px; end
                    if px > max_x; max_x = px; end
                    if py < min_y; min_y = py; end
                    if py > max_y; max_y = py; end
                    if D == 3
                        if pz < min_z; min_z = pz; end
                        if pz > max_z; max_z = pz; end
                    end
                else
                    has_frozen = true
                    if px < fmin_x; fmin_x = px; end
                    if px > fmax_x; fmax_x = px; end
                    if py < fmin_y; fmin_y = py; end
                    if py > fmax_y; fmax_y = py; end
                    if D == 3
                        if pz < fmin_z; fmin_z = pz; end
                        if pz > fmax_z; fmax_z = pz; end
                    end
                end
            end

            if has_vel
                vx = Float32(vels[1, idx])
                vy = Float32(vels[2, idx])
                vz = D == 3 ? Float32(vels[3, idx]) : 0.0f0
                v2 = vx * vx + vy * vy + vz * vz
                if isfinite(v2) && tcode != UInt32(5) && v2 > max_v2
                    max_v2 = v2
                end
            else
                vx = 0.0f0; vy = 0.0f0; vz = 0.0f0
            end

            rho = if has_rho
                Float32(dens[idx])
            elseif sess.pressure_only_mode && has_pre
                Float32(1000.0 + Float64(pres[idx]) / 10000.0)
            else
                Float32(sess.rho0)
            end

            meta = (tcode & UInt32(0xff)) | (gcode << 8)
            unsafe_store!(dst, LiveParticleRecord(px, py, pz, rho, vx, vy, vz, meta), out_i)
            idx += stride
        end
    end

    bmin, bmax = if has_active
        ((min_x, min_y, min_z), (max_x, max_y, max_z))
    elseif has_frozen
        ((fmin_x, fmin_y, fmin_z), (fmax_x, fmax_y, fmax_z))
    else
        ((0.0f0, 0.0f0, 0.0f0), (0.0f0, 0.0f0, 0.0f0))
    end

    if has_acc && out_n > 0
        acc_start = SPHV_HEADER_BYTES + out_n * sizeof(LiveParticleRecord) + 1
        GC.@preserve buf begin
            dst_acc = Ptr{Float32}(pointer(buf, acc_start))
            idx = 1
            @inbounds for out_i in 1:out_n
                ax = Float32(accs[1, idx])
                ay = Float32(accs[2, idx])
                az = D == 3 ? Float32(accs[3, idx]) : 0.0f0
                amag = sqrt(ax * ax + ay * ay + az * az)
                unsafe_store!(dst_acc, htol(isfinite(amag) ? amag : 0.0f0), out_i)
                idx += stride
            end
        end
    end

    if has_direct_prs && out_n > 0
        prs_start = SPHV_HEADER_BYTES + out_n * sizeof(LiveParticleRecord) + acc_bytes + 1
        _pack_pressure_typed!(buf, prs_start, pres, stride, out_n)
    end

    field_mask = UInt32(0)
    has_vel && (field_mask |= FIELD_VELOCITY)
    (has_rho || (sess.pressure_only_mode && has_pre)) && (field_mask |= FIELD_DENSITY)
    has_typ && (field_mask |= FIELD_TYPE)
    has_grp && (field_mask |= FIELD_GROUP_MARKER)
    has_acc && (field_mask |= FIELD_ACCELERATION)
    has_direct_prs && (field_mask |= FIELD_DIRECT_PRESSURE)

    flags = UInt32(0)
    frame0 == 0 && (flags |= FRAME_FLAG_INITIAL)
    frame0 == sess.frame_count - 1 && (flags |= FRAME_FLAG_FINAL)

    dt = if sess.frame_count > 1
        f1 > 1 ? max(0.0, sess.times[f1] - sess.times[f1 - 1]) : max(0.0, sess.times[2] - sess.times[1])
    else
        0.0
    end

    _pack_header_at!(
        buf, 1, D, f1, f1, out_n, n_avail, stride, field_mask,
        sim_time, dt, 0.0, 0, Float32(sess.H), bmin, bmax, sqrt(max_v2), flags,
    )
    return buf
end

# ------------------------------------------------------------------------------
# HTTP Route Handlers for /api/vtkhdf/*
# ------------------------------------------------------------------------------
function _handle_vtkhdf_upload!(v::LiveViewer, target::String, headers::Dict{String, String}, sock::TCPSocket)
    cl_str = get(headers, "content-length", "")
    cl = tryparse(Int64, strip(cl_str))
    if cl === nothing || cl < 0
        _http_json_error(sock, "400 Bad Request", "Missing or invalid Content-Length header")
        return nothing
    end
    if cl > MAX_VTKHDF_UPLOAD_BYTES
        _http_json_error(sock, "413 Payload Too Large", "Upload exceeds maximum allowed size of 4 GiB")
        return nothing
    end
    if cl == 0
        _http_json_error(sock, "400 Bad Request", "Empty upload body")
        return nothing
    end

    q = _parse_query(target)
    raw_name = get(q, "filename", "upload.vtkhdf")
    clean_name = basename(replace(raw_name, '\\' => '/'))
    isempty(clean_name) && (clean_name = "upload.vtkhdf")

    tmp_path = tempname() * "_liveviewer.vtkhdf"
    try
        open(tmp_path, "w") do io
            remaining = cl
            chunk_buf = Vector{UInt8}(undef, min(Int64(VTKHDF_UPLOAD_CHUNK), remaining))
            while remaining > 0
                want = Int(min(Int64(length(chunk_buf)), remaining))
                if !_read_exact!(sock, chunk_buf, want)
                    error("Premature EOF while receiving uploaded VTKHDF stream")
                end
                write(io, @view chunk_buf[1:want])
                remaining -= want
            end
        end
        sess = open_vtkhdf_session!(v, tmp_path; owned_temp = true, display_name = clean_name)
        _http_response(sock, "200 OK", "application/json; charset=utf-8", to_json(_vtkhdf_session_summary(sess)))
    catch e
        isfile(tmp_path) && try rm(tmp_path; force = true) catch end
        _http_json_error(sock, "400 Bad Request", "Failed to load uploaded VTKHDF file: " * sprint(showerror, e))
    end
    return nothing
end

function _handle_vtkhdf_open!(v::LiveViewer, body_bytes::Vector{UInt8}, sock::TCPSocket)
    body_str = String(copy(body_bytes))
    raw_path = _json_extract_string_unescaped(body_str, "path")
    if raw_path === nothing || isempty(strip(raw_path))
        _http_json_error(sock, "400 Bad Request", "Missing JSON field `path`")
        return nothing
    end
    filepath = abspath(strip(raw_path))
    if lowercase(splitext(filepath)[2]) != ".vtkhdf"
        _http_json_error(sock, "400 Bad Request", "File must have a .vtkhdf extension")
        return nothing
    end
    if !isfile(filepath)
        _http_json_error(sock, "404 Not Found", "File not found: $(filepath)")
        return nothing
    end
    try
        sess = open_vtkhdf_session!(v, filepath; owned_temp = false, display_name = basename(filepath))
        _http_response(sock, "200 OK", "application/json; charset=utf-8", to_json(_vtkhdf_session_summary(sess)))
    catch e
        _http_json_error(sock, "400 Bad Request", "Failed to open VTKHDF file: " * sprint(showerror, e))
    end
    return nothing
end

function _is_auxiliary_vtkhdf(filename::String)::Bool
    low = lowercase(filename)
    return endswith(low, "_grid.vtkhdf") ||
           endswith(low, "_gridcells.vtkhdf") ||
           endswith(low, "_geometry.vtkhdf") ||
           endswith(low, "_fixed.vtkhdf") ||
           startswith(low, "cellgrid_")
end

function _scan_vtkhdf_dir!(out::Vector{Any}, root::String, base_rel::String, category::String, depth::Int)
    (depth > VTKHDF_LIST_MAX_DEPTH || length(out) >= VTKHDF_LIST_MAX_FILES) && return nothing
    isdir(root) || return nothing
    entries = try
        readdir(root; join = false)
    catch
        return nothing
    end
    for name in entries
        length(out) >= VTKHDF_LIST_MAX_FILES && break
        startswith(name, ".") && continue
        full = joinpath(root, name)
        rel = isempty(base_rel) ? name : (base_rel * "/" * name)
        st = try
            stat(full)
        catch
            continue
        end
        if isdir(st)
            _scan_vtkhdf_dir!(out, full, rel, category, depth + 1)
        elseif isfile(st) && endswith(lowercase(name), ".vtkhdf") && !_is_auxiliary_vtkhdf(name)
            push!(out, (;
                name = name,
                path = normpath(full),
                relPath = rel,
                sizeBytes = Int64(st.size),
                mtime = Float64(st.mtime),
                category = category,
                kind = "simulation",
            ))
        end
    end
    return nothing
end

function _handle_vtkhdf_list!(v::LiveViewer, sock::TCPSocket)
    files = Any[]
    roots = (
        (joinpath(GPU_VERSION_ROOT, "output"), "output"),
        (joinpath(GPU_VERSION_ROOT, "validation cases"), "validation"),
    )
    for (dir, cat) in roots
        isdir(dir) || continue
        _scan_vtkhdf_dir!(files, dir, "", cat, 0)
    end
    sort!(files; by = x -> x.mtime, rev = true)
    if length(files) > VTKHDF_LIST_MAX_FILES
        resize!(files, VTKHDF_LIST_MAX_FILES)
    end
    _http_response(sock, "200 OK", "application/json; charset=utf-8", to_json((; files = files)))
    return nothing
end

function _get_vtkhdf_frame_binary(sess::VTKHDFSession, frame0::Int, max_particles::Int; cache::Bool = true)::Vector{UInt8}
    key = (frame0, max_particles)
    cached = lock(sess.cache_lock) do
        buf = get(sess.frame_cache, key, nothing)
        if buf !== nothing
            pos = findfirst(==(key), sess.cache_order)
            if pos !== nothing && pos != length(sess.cache_order)
                deleteat!(sess.cache_order, pos)
                push!(sess.cache_order, key)
            end
        end
        buf
    end
    cached !== nothing && return cached

    bin = _pack_vtkhdf_frame_binary(sess, frame0, max_particles)
    nb = sizeof(bin)
    if cache && nb > 0 && nb <= (MAX_VTKHDF_CACHE_BYTES ÷ 2)
        lock(sess.cache_lock) do
            if haskey(sess.frame_cache, key)
                sess.cache_bytes -= sizeof(sess.frame_cache[key])
                pos = findfirst(==(key), sess.cache_order)
                pos === nothing || deleteat!(sess.cache_order, pos)
            end
            while !isempty(sess.cache_order) && (sess.cache_bytes + nb > MAX_VTKHDF_CACHE_BYTES)
                oldest = popfirst!(sess.cache_order)
                old_buf = pop!(sess.frame_cache, oldest, nothing)
                old_buf === nothing || (sess.cache_bytes -= sizeof(old_buf))
            end
            sess.frame_cache[key] = bin
            push!(sess.cache_order, key)
            sess.cache_bytes += nb
        end
    end
    return bin
end

function _handle_vtkhdf_frame!(v::LiveViewer, target::String, sock::TCPSocket)
    q = _parse_query(target)
    sid = get(q, "id", "")
    frame_str = get(q, "frame", "0")
    maxp_str = get(q, "maxParticles", "0")
    isempty(sid) && return _http_json_error(sock, "400 Bad Request", "Missing query parameter `id`")

    sess = lock(v.vtkhdf_lock) do
        get(v.vtkhdf_sessions, sid, nothing)
    end
    sess === nothing && return _http_json_error(sock, "404 Not Found", "Unknown VTKHDF session: $(sid)")

    frame0 = tryparse(Int, frame_str)
    if frame0 === nothing || frame0 < 0 || frame0 >= sess.frame_count
        return _http_json_error(sock, "400 Bad Request", "Frame index out of range [0, $(sess.frame_count - 1)]")
    end
    max_p = something(tryparse(Int, maxp_str), 0)
    max_p < 0 && (max_p = 0)

    Threads.atomic_add!(sess.active_seeks, 1)
    try
        bin = _get_vtkhdf_frame_binary(sess, frame0, max_p; cache = true)
        _http_response(sock, "200 OK", "application/octet-stream", bin)
    catch e
        _http_json_error(sock, "500 Internal Server Error", "Failed to read VTKHDF frame: " * sprint(showerror, e))
    finally
        Threads.atomic_sub!(sess.active_seeks, 1)
    end
    return nothing
end

function _handle_vtkhdf_stream!(v::LiveViewer, target::String, sock::TCPSocket)
    q = _parse_query(target)
    sid = get(q, "id", "")
    maxp_str = get(q, "maxParticles", "0")
    start_str = get(q, "start", "0")
    count_str = get(q, "count", "0")
    isempty(sid) && return _http_json_error(sock, "400 Bad Request", "Missing query parameter `id`")

    sess = lock(v.vtkhdf_lock) do
        get(v.vtkhdf_sessions, sid, nothing)
    end
    sess === nothing && return _http_json_error(sock, "404 Not Found", "Unknown VTKHDF session: $(sid)")

    start_f = max(0, something(tryparse(Int, start_str), 0))
    req_count = something(tryparse(Int, count_str), 0)
    end_f = req_count > 0 ? min(sess.frame_count - 1, start_f + req_count - 1) : (sess.frame_count - 1)
    max_p = max(0, something(tryparse(Int, maxp_str), 0))

    if start_f > end_f || sess.frame_count == 0
        _http_response(sock, "200 OK", "application/octet-stream", UInt8[])
        return nothing
    end

    hdr = "HTTP/1.1 200 OK\r\n" *
          "Content-Type: application/octet-stream\r\n" *
          "Cache-Control: no-store\r\n" *
          "Connection: close\r\n\r\n"
    write(sock, hdr)

    len_buf = Vector{UInt8}(undef, 4)
    try
        for frame0 in start_f:end_f
            isopen(sock) || break
            # Let interactive single-frame seeks run ahead of background preload streaming.
            while sess.active_seeks[] > 0 && isopen(sock)
                sleep(0.002)
            end
            isopen(sock) || break
            bin = _get_vtkhdf_frame_binary(sess, frame0, max_p; cache = false)
            len_u32 = htol(UInt32(length(bin)))
            GC.@preserve len_buf begin
                unsafe_store!(Ptr{UInt32}(pointer(len_buf)), len_u32)
            end
            write(sock, len_buf)
            write(sock, bin)
        end
    catch
        # Client aborted or disconnected mid-stream
    end
    return nothing
end

function _handle_vtkhdf_get_session!(v::LiveViewer, target::String, sock::TCPSocket)
    q = _parse_query(target)
    sid = get(q, "id", "")
    isempty(sid) && return _http_json_error(sock, "400 Bad Request", "Missing query parameter `id`")
    sess = lock(v.vtkhdf_lock) do
        get(v.vtkhdf_sessions, sid, nothing)
    end
    sess === nothing && return _http_json_error(sock, "404 Not Found", "Unknown VTKHDF session: $(sid)")
    _http_response(sock, "200 OK", "application/json; charset=utf-8", to_json(_vtkhdf_session_summary(sess)))
    return nothing
end

function _handle_vtkhdf_delete!(v::LiveViewer, target::String, sock::TCPSocket)
    q = _parse_query(target)
    sid = get(q, "id", "")
    isempty(sid) && return _http_json_error(sock, "400 Bad Request", "Missing query parameter `id`")
    sess = lock(v.vtkhdf_lock) do
        pop!(v.vtkhdf_sessions, sid, nothing)
    end
    sess === nothing && return _http_json_error(sock, "404 Not Found", "Unknown VTKHDF session: $(sid)")
    _close_vtkhdf_session!(sess)
    _http_response(sock, "200 OK", "application/json; charset=utf-8", to_json((; closed = true, sessionId = sid)))
    return nothing
end

"""
    run_parameter_sweep(run_case, parameter, values; output_dir = "output", kwargs...)

Call `run_case(value, directory)` sequentially in fresh directories. Return the
simulation metadata or the path to its single VTKHDF file from each callback.
Viewer keywords go to `open_sweep_viewer`. Files persist after closing the viewer.
"""
function run_parameter_sweep(run_case, parameter, values; output_dir = "output", kwargs...)
    parameters = collect(values)
    isempty(parameters) && throw(ArgumentError("Supply at least one parameter value"))
    root = mktempdir(mkpath(abspath(output_dir)); prefix = "sweep-", cleanup = false)
    @info "Saving parameter sweep" root
    runs = Pair{String,String}[]
    for (i, value) in enumerate(parameters)
        dir = mkdir(joinpath(root, "run-$i"))
        label = "$parameter = $value"
        result = run_case(value, dir)
        path = result isa AbstractString ? abspath(result) :
            abspath(result.SaveLocation, result.SimulationName * ".vtkhdf")
        isfile(path) || throw(ArgumentError("Missing single VTKHDF output for $label at $path"))
        first(splitpath(relpath(realpath(path), realpath(dir)))) == ".." &&
            throw(ArgumentError("Save $label inside $dir to preserve earlier runs"))
        push!(runs, label => path)
        manifest = [(; label = name, file = relpath(file, root)) for (name, file) in runs]
        write(joinpath(root, "sweep.json"), to_json(manifest))
    end
    return open_sweep_viewer(runs; kwargs...)
end

"""
    open_sweep_viewer(runs; open_browser = true, kwargs...)

Open ordered `label => filepath` pairs or a saved sweep directory. Returns a named tuple with
`viewer`, `url` and `runs`. Call `close(result.viewer)` to release all sessions.
"""
function open_sweep_viewer(directory::AbstractString; kwargs...)
    manifest = CaseBuilder.parse_json(read(joinpath(directory, "sweep.json"), String))
    runs = [entry["label"] => joinpath(directory, entry["file"]) for entry in manifest]
    return open_sweep_viewer(runs; kwargs...)
end

function open_sweep_viewer(runs; open_browser::Bool = true, kwargs...)
    files = [string(label) => abspath(path) for (label, path) in runs]
    isempty(files) && throw(ArgumentError("Supply at least one result"))
    viewer = open_vtkhdf_viewer(; open_browser = false, kwargs...)
    try
        ids = [open_vtkhdf_session!(viewer, path; display_name = label).id for (label, path) in files]
        url = live_viewer_url(viewer) * "sweep.html?runs=" * join(ids, ",")
        if open_browser
            viewer.browser_opened = true
            _open_browser_url(url)
        end
        return (; viewer, url, runs = files)
    catch
        close(viewer)
        rethrow()
    end
end

"""
    open_vtkhdf_viewer(filepath = nothing; host = "127.0.0.1", port = 8088,
                       open_browser = true, keep_alive = true, title = nothing,
                       kwargs...) -> LiveViewer

Start a `LiveViewer` server for offline inspection of `.vtkhdf` results. When
`filepath` is supplied, the file is indexed immediately and opened as a replay
session; if `open_browser = true`, the default browser opens directly to that
session.
"""
function open_vtkhdf_viewer(
    filepath::Union{Nothing, AbstractString} = nothing;
    host::AbstractString = "127.0.0.1",
    port::Integer = 8088,
    open_browser::Bool = true,
    keep_alive::Bool = true,
    title::Union{Nothing, AbstractString} = nothing,
    kwargs...,
)::LiveViewer
    eff_title = title !== nothing ? String(title) : (filepath === nothing ? "VTKHDF Replay" : basename(String(filepath)))
    v = LiveViewer(; host, port, open_browser = false, keep_alive, auto_start = true, title = eff_title, kwargs...)
    url = live_viewer_url(v)
    if filepath !== nothing
        full = abspath(String(filepath))
        isfile(full) || (stop_live_viewer!(v); throw(ArgumentError("VTKHDF file not found: $(full)")))
        sess = open_vtkhdf_session!(v, full; owned_temp = false, display_name = basename(full))
        url = live_viewer_url(v) * "?vtkhdf=" * sess.id
    end
    if open_browser
        v.browser_opened = true
        _open_browser_url(url)
    end
    return v
end

"""
    AutoOpenLiveViewer(SimMetaData; viewer = nothing, host = "127.0.0.1",
                       port = nothing, open_browser = nothing,
                       keep_alive = true, wait_for_exit = true) -> Union{Nothing, LiveViewer}

Automatically open the full simulation's single-file `.vtkhdf` archive in
`LiveViewer` when `SimMetaData.VisualizeInLiveViewer == true`, so all saved
frames and physical data points can be inspected after the run completes.

If an active `viewer` (or `default_live_viewer()`) is already running, the
replay session is attached to that server; otherwise a new `LiveViewer` server
is started via [`open_vtkhdf_viewer`](@ref). When `port` or `open_browser` is
`nothing`, `ENV["SPH_LIVE_PORT"]` (default `8088`) and `ENV["SPH_LIVE_OPEN"]`
(default `true`) are respected.

When run from a non-interactive terminal script (`!isinteractive() && stdin isa Base.TTY`)
with `wait_for_exit = true` and `keep_alive = true`, an `atexit` hook keeps the
HTTP server alive until Enter is pressed so the browser can finish loading and
exploring the simulation.
"""
function AutoOpenLiveViewer(
    SimMetaData::SimulationMetaData;
    viewer::Union{Nothing, LiveViewer} = nothing,
    host::AbstractString = "127.0.0.1",
    port::Union{Nothing, Integer} = nothing,
    open_browser::Union{Nothing, Bool} = nothing,
    keep_alive::Bool = true,
    wait_for_exit::Bool = true,
)::Union{Nothing, LiveViewer}
    SimMetaData.VisualizeInLiveViewer || return nothing

    filepath = joinpath(SimMetaData.SaveLocation, "$(SimMetaData.SimulationName).vtkhdf")
    if !SimMetaData.ExportSingleVTKHDF
        @warn("VisualizeInLiveViewer = true requires ExportSingleVTKHDF = true; skipping LiveViewer auto-open")
        return nothing
    end
    if !isfile(filepath)
        @warn("VTKHDF output file not found at $(filepath); skipping LiveViewer auto-open")
        return nothing
    end

    eff_port = port !== nothing ? Int(port) : something(tryparse(Int, strip(get(ENV, "SPH_LIVE_PORT", "8088"))), 8088)
    eff_open = open_browser !== nothing ? open_browser : (lowercase(strip(get(ENV, "SPH_LIVE_OPEN", "true"))) != "false")

    existing = (viewer !== nothing && isopen(viewer)) ? viewer : default_live_viewer()
    v::LiveViewer = if existing !== nothing && isopen(existing)
        sess = open_vtkhdf_session!(existing, abspath(filepath); owned_temp = false, display_name = basename(filepath))
        url = live_viewer_url(existing) * "?vtkhdf=" * sess.id
        if eff_open
            existing.browser_opened = true
            _open_browser_url(url)
        end
        println("LiveViewer replay ready: ", url)
        flush(stdout)
        existing
    else
        started = open_vtkhdf_viewer(
            filepath;
            host = host,
            port = eff_port,
            open_browser = eff_open,
            keep_alive = keep_alive,
            title = SimMetaData.SimulationName,
        )
        sid = lock(started.vtkhdf_lock) do
            isempty(started.vtkhdf_sessions) ? "" : first(keys(started.vtkhdf_sessions))
        end
        url = isempty(sid) ? live_viewer_url(started) : live_viewer_url(started) * "?vtkhdf=" * sid
        println("LiveViewer replay ready: ", url)
        flush(stdout)
        started
    end

    if wait_for_exit && keep_alive && !isinteractive() && stdin isa Base.TTY
        atexit() do
            if v.running
                println("LiveViewer replay active at ", live_viewer_url(v), " — press Enter to close.")
                flush(stdout)
                try
                    readline()
                catch
                end
                stop_live_viewer!(v)
            end
        end
    end

    return v
end

