module LiveViewerModule

using Sockets
using SHA
using Base64
using Printf
using Dates
using StaticArrays
using CUDA
using HDF5
using StructArrays: StructArray

using ..SimulationGeometry: ParticleType, Fluid, Fixed, Moving, Floating, Frozen, SPHGeometry
using ..SimulationMetaDataConfiguration: SimulationMetaData, ClonedPressureBoundary, position_float_type, host_position_float_type
using ..SimulationConstantsConfiguration: SimulationConstants
using ..SPHKernels: SPHKernelInstance
using ..SPHMeasurements: MeasurementWriter
using ..SimulationLoggerConfiguration: gpu_memory_bytes
using ..GPUCellGrid: decode_occupied_cells!, gpu_occupied_cells_valid, occupied_cells_host
using ..DampingZones: DampingZone, DampingBox, DampingCylinder, UniformFlowZone
using ..PeriodicBoundaries: PeriodicBoundary, PeriodicBox

export LiveViewer, start_live_viewer!, stop_live_viewer!, live_viewer_url, live_viewer_stats,
       enable_live_viewer!, disable_live_viewer!, default_live_viewer, open_vtkhdf_viewer,
       run_parameter_sweep, open_sweep_viewer,
       AutoOpenLiveViewer, launch_case_builder, pause_simulation!, resume_simulation!,
       is_simulation_paused, wait_if_paused!, set_retain_frames!, clear_retained_frames!,
       build_simulation_metadata_json

const MAX_JSON_BODY_BYTES     = 32 * 1024 * 1024 # 32 MiB
const DEFAULT_RETAIN_MAX_BYTES = 128 * 1024 * 1024 # 128 MiB
const BUILDER_REQUEST_HANDLER = Ref{Any}(nothing)
const TUNER_REQUEST_HANDLER   = Ref{Any}(nothing)

abstract type AbstractVTKHDFSession end

# ------------------------------------------------------------------------------
# Binary wire protocol constants (little-endian, 16-byte aligned for WebGPU)
# ------------------------------------------------------------------------------
const WS_MAGIC_GUID       = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
const SPHV_MAGIC          = UInt32(0x53504856) # "SPHV" in LE
const SPHV_VERSION        = UInt16(1)
const SPHV_HEADER_BYTES   = 96
const WS_MAX_HEADER_BYTES = 10 # 2 + 8 bytes for 64-bit payload length
const MAX_GRID_CELLS_LIVE = 60_000

const FIELD_VELOCITY        = UInt32(1) << 0
const FIELD_DENSITY         = UInt32(1) << 1
const FIELD_TYPE            = UInt32(1) << 2
const FIELD_GROUP_MARKER    = UInt32(1) << 3
const FIELD_GRID_CELLS      = UInt32(1) << 4
const FIELD_CLONED_WALL_P   = UInt32(1) << 5
const FIELD_ACCELERATION    = UInt32(1) << 6
const FIELD_DIRECT_PRESSURE = UInt32(1) << 7
const FIELD_FREE_SURFACE    = UInt32(1) << 8

const FRAME_FLAG_FINAL    = UInt32(1) << 0
const FRAME_FLAG_INITIAL  = UInt32(1) << 1

const WEB_ROOT = normpath(joinpath(@__DIR__, "..", "web"))

# Exact 32-byte particle record matching WGSL `struct Particle` (16-byte aligned).
struct LiveParticleRecord
    px::Float32
    py::Float32
    pz::Float32
    rho::Float32
    vx::Float32
    vy::Float32
    vz::Float32
    meta::UInt32 # bits 0..7 = ParticleType, bits 8..23 = GroupMarker, bits 24..31 = flags
end

# Exact 16-byte cell center record matching WGSL `vec4<f32>`.
struct LiveGridCellRecord
    cx::Float32
    cy::Float32
    cz::Float32
    pad::Float32
end

@assert sizeof(LiveParticleRecord) == 32
@assert sizeof(LiveGridCellRecord) == 16

# ------------------------------------------------------------------------------
# Lightweight zero-dependency JSON encoder & minimal control-message parser
# ------------------------------------------------------------------------------
function _json_escape(io::IO, s::AbstractString)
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

function _write_json(io::IO, x::Nothing)
    write(io, "null")
end
function _write_json(io::IO, x::Bool)
    write(io, x ? "true" : "false")
end
function _write_json(io::IO, x::Integer)
    print(io, x)
end
function _write_json(io::IO, x::AbstractFloat)
    if isfinite(x)
        print(io, x)
    else
        write(io, "null")
    end
end
function _write_json(io::IO, x::AbstractString)
    _json_escape(io, x)
end
function _write_json(io::IO, x::Symbol)
    _json_escape(io, String(x))
end
function _write_json(io::IO, x::Enum)
    _json_escape(io, string(x))
end
function _write_json(io::IO, x::Vector{Float64})
    write(io, '[')
    n = length(x)
    @inbounds for i in 1:n
        i > 1 && write(io, ',')
        v = x[i]
        if isfinite(v)
            print(io, v)
        else
            write(io, "null")
        end
    end
    write(io, ']')
end
function _write_json(io::IO, x::Vector{Float32})
    write(io, '[')
    n = length(x)
    @inbounds for i in 1:n
        i > 1 && write(io, ',')
        v = x[i]
        if isfinite(v)
            print(io, v)
        else
            write(io, "null")
        end
    end
    write(io, ']')
end
function _write_json(io::IO, x::Vector{Int})
    write(io, '[')
    n = length(x)
    @inbounds for i in 1:n
        i > 1 && write(io, ',')
        print(io, x[i])
    end
    write(io, ']')
end
function _write_json(io::IO, x::Union{AbstractVector, Tuple})
    write(io, '[')
    first_item = true
    for item in x
        first_item || write(io, ',')
        first_item = false
        _write_json(io, item)
    end
    write(io, ']')
end
function _write_json(io::IO, x::NamedTuple)
    write(io, '{')
    first_item = true
    for (k, v) in pairs(x)
        first_item || write(io, ',')
        first_item = false
        _json_escape(io, String(k))
        write(io, ':')
        _write_json(io, v)
    end
    write(io, '}')
end
function _write_json(io::IO, x::AbstractDict)
    write(io, '{')
    first_item = true
    for (k, v) in x
        first_item || write(io, ',')
        first_item = false
        _json_escape(io, string(k))
        write(io, ':')
        _write_json(io, v)
    end
    write(io, '}')
end
function _write_json(io::IO, x)
    _json_escape(io, string(x))
end

function to_json(x)::String
    io = IOBuffer(; sizehint = 256)
    _write_json(io, x)
    return String(take!(io))
end

# Extract simple flat fields from small client JSON control messages without a
# full JSON parser dependency.
function _json_extract_string(msg::AbstractString, key::AbstractString)
    m = match(Regex("\"" * key * "\"\\s*:\\s*\"([^\"]*)\""), msg)
    return m === nothing ? nothing : String(m.captures[1])
end

function _json_extract_string_unescaped(msg::AbstractString, key::AbstractString)
    pat = Regex("\"" * key * "\"\\s*:\\s*\"")
    m = match(pat, msg)
    m === nothing && return nothing
    pos = nextind(msg, m.offset + ncodeunits(m.match) - 1)
    io = IOBuffer()
    escaped = false
    n_end = lastindex(msg)
    while pos <= n_end
        c = msg[pos]
        if escaped
            if c == '"'
                write(io, '"')
            elseif c == '\\'
                write(io, '\\')
            elseif c == '/'
                write(io, '/')
            elseif c == 'n'
                write(io, '\n')
            elseif c == 'r'
                write(io, '\r')
            elseif c == 't'
                write(io, '\t')
            elseif c == 'b'
                write(io, '\b')
            elseif c == 'f'
                write(io, '\f')
            elseif c == 'u'
                hex_chars = Char[]
                p2 = pos
                for _ in 1:4
                    p2 = nextind(msg, p2)
                    p2 <= n_end || break
                    push!(hex_chars, msg[p2])
                end
                if length(hex_chars) == 4
                    cp = tryparse(UInt32, String(hex_chars); base = 16)
                    pos = p2
                    if cp !== nothing
                        if 0xD800 <= cp <= 0xDBFF
                            # Decode UTF-16 surrogate pair if followed by \uXXXX low surrogate
                            p_next = nextind(msg, pos)
                            if p_next <= n_end && msg[p_next] == '\\'
                                p_u = nextind(msg, p_next)
                                if p_u <= n_end && msg[p_u] == 'u'
                                    lo_chars = Char[]
                                    p3 = p_u
                                    for _ in 1:4
                                        p3 = nextind(msg, p3)
                                        p3 <= n_end || break
                                        push!(lo_chars, msg[p3])
                                    end
                                    if length(lo_chars) == 4
                                        lo = tryparse(UInt32, String(lo_chars); base = 16)
                                        if lo !== nothing && 0xDC00 <= lo <= 0xDFFF
                                            full_cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00)
                                            write(io, Char(full_cp))
                                            pos = p3
                                            escaped = false
                                            pos = nextind(msg, pos)
                                            continue
                                        end
                                    end
                                end
                            end
                            write(io, '\uFFFD')
                        elseif 0xDC00 <= cp <= 0xDFFF
                            write(io, '\uFFFD')
                        else
                            write(io, Char(cp))
                        end
                    end
                end
            else
                write(io, c)
            end
            escaped = false
        elseif c == '\\'
            escaped = true
        elseif c == '"'
            return String(take!(io))
        else
            write(io, c)
        end
        pos = nextind(msg, pos)
    end
    return nothing
end

function _url_decode(s::AbstractString)::String
    bytes = UInt8[]
    cu = codeunits(String(s))
    i = 1
    n = length(cu)
    while i <= n
        b = cu[i]
        if b == UInt8('+')
            push!(bytes, UInt8(' '))
            i += 1
        elseif b == UInt8('%') && i + 2 <= n
            hi = tryparse(UInt8, String(cu[i+1:i+2]); base = 16)
            if hi !== nothing
                push!(bytes, hi)
                i += 3
            else
                push!(bytes, b)
                i += 1
            end
        else
            push!(bytes, b)
            i += 1
        end
    end
    return String(bytes)
end

function _parse_query(target::AbstractString)::Dict{String, String}
    q = Dict{String, String}()
    qidx = findfirst('?', target)
    qidx === nothing && return q
    qs = SubString(target, nextind(target, qidx))
    for part in split(qs, '&'; keepempty = false)
        eq = findfirst('=', part)
        if eq === nothing
            q[_url_decode(part)] = ""
        else
            k = _url_decode(SubString(part, firstindex(part), prevind(part, eq)))
            val = _url_decode(SubString(part, nextind(part, eq)))
            q[k] = val
        end
    end
    return q
end

function _json_extract_bool(msg::AbstractString, key::AbstractString)
    m = match(Regex("\"" * key * "\"\\s*:\\s*(true|false)"), msg)
    return m === nothing ? nothing : (m.captures[1] == "true")
end

function _json_extract_number(msg::AbstractString, key::AbstractString)
    m = match(Regex("\"" * key * "\"\\s*:\\s*(-?\\d+(?:\\.\\d+)?(?:[eE][+-]?\\d+)?)"), msg)
    return m === nothing ? nothing : tryparse(Float64, m.captures[1])
end

# ------------------------------------------------------------------------------
# Triple-buffered binary frame slot (pre-allocated, zero per-frame allocations)
# ------------------------------------------------------------------------------
mutable struct LiveFrameSlot
    buf::Vector{UInt8}
    ws_start::Int
    ws_end::Int
    frame_index::Int
    sim_time::Float64
    particle_count::Int
    grid_cell_count::Int
    flags::UInt32
end

LiveFrameSlot() = LiveFrameSlot(UInt8[], 1, 0, 0, 0.0, 0, 0, UInt32(0))

function _ensure_slot_capacity!(slot::LiveFrameSlot, payload_bytes::Int)
    needed = WS_MAX_HEADER_BYTES + payload_bytes
    if length(slot.buf) < needed
        resize!(slot.buf, needed)
    end
    return slot.buf
end

# Write RFC 6455 unmasked WebSocket frame header directly in front of payload
# starting at byte index `WS_MAX_HEADER_BYTES + 1`.
@inline function _finalize_ws_binary_frame!(slot::LiveFrameSlot, payload_bytes::Int)
    buf = slot.buf
    if payload_bytes < 126
        start_idx = WS_MAX_HEADER_BYTES - 1
        @inbounds buf[start_idx] = 0x82 # FIN + binary opcode 0x2
        @inbounds buf[start_idx + 1] = UInt8(payload_bytes)
    elseif payload_bytes <= 0xffff
        start_idx = WS_MAX_HEADER_BYTES - 3
        @inbounds buf[start_idx] = 0x82
        @inbounds buf[start_idx + 1] = 0x7e
        @inbounds buf[start_idx + 2] = UInt8((payload_bytes >> 8) & 0xff)
        @inbounds buf[start_idx + 3] = UInt8(payload_bytes & 0xff)
    else
        start_idx = 1
        len64 = UInt64(payload_bytes)
        @inbounds buf[1] = 0x82
        @inbounds buf[2] = 0x7f
        @inbounds buf[3] = UInt8((len64 >> 56) & 0xff)
        @inbounds buf[4] = UInt8((len64 >> 48) & 0xff)
        @inbounds buf[5] = UInt8((len64 >> 40) & 0xff)
        @inbounds buf[6] = UInt8((len64 >> 32) & 0xff)
        @inbounds buf[7] = UInt8((len64 >> 24) & 0xff)
        @inbounds buf[8] = UInt8((len64 >> 16) & 0xff)
        @inbounds buf[9] = UInt8((len64 >> 8) & 0xff)
        @inbounds buf[10] = UInt8(len64 & 0xff)
    end
    slot.ws_start = start_idx
    slot.ws_end = WS_MAX_HEADER_BYTES + payload_bytes
    return nothing
end

function _encode_ws_frame(opcode::UInt8, payload::AbstractVector{UInt8})::Vector{UInt8}
    n = length(payload)
    hdr_len = n < 126 ? 2 : (n <= 0xffff ? 4 : 10)
    out = Vector{UInt8}(undef, hdr_len + n)
    out[1] = 0x80 | (opcode & 0x0f)
    if n < 126
        out[2] = UInt8(n)
    elseif n <= 0xffff
        out[2] = 0x7e
        out[3] = UInt8((n >> 8) & 0xff)
        out[4] = UInt8(n & 0xff)
    else
        len64 = UInt64(n)
        out[2] = 0x7f
        for k in 0:7
            out[3 + k] = UInt8((len64 >> (56 - 8 * k)) & 0xff)
        end
    end
    n > 0 && copyto!(out, hdr_len + 1, payload, 1, n)
    return out
end

_encode_ws_text(s::String) = _encode_ws_frame(0x01, Vector{UInt8}(codeunits(s)))

# ------------------------------------------------------------------------------
# Connected browser client state
# ------------------------------------------------------------------------------
mutable struct LiveClient
    id::Int
    sock::TCPSocket
    write_lock::ReentrantLock
    paused::Bool
    send_grid::Bool
    max_fps::Float64
    max_particles::Int
    alive::Bool
    last_sent_ns::UInt64
end

struct _ViewerTaskRunner
    f::Any
end
(r::_ViewerTaskRunner)() = r.f()

function _spawn_viewer_task(@nospecialize(f))
    runner = _ViewerTaskRunner(f)
    here = Threads.threadpool()
    if here === :interactive && Threads.nthreads(:default) >= 1
        return Threads.@spawn :default runner()
    elseif here === :default && Threads.nthreads(:interactive) >= 1
        return Threads.@spawn :interactive runner()
    else
        return Threads.@spawn runner()
    end
end

# ------------------------------------------------------------------------------
# Main LiveViewer server & wait-free publisher handle
# ------------------------------------------------------------------------------
"""
    LiveViewer(; host = "127.0.0.1", port = 8088, max_fps = 20.0,
                 max_particles = 0, open_browser = true, keep_alive = true,
                 auto_start = true, title = nothing)

Non-blocking WebGPU live visualization server for `SPHExampleGPU`. Pass a
`LiveViewer` instance to `RunSimulation(...; SimLiveViewer = viewer)` to stream
particle states, optional occupied cell grids, floating-body states, and solver
metadata to a browser over WebSockets without stalling the CUDA simulation.

# Performance & zero-slowdown design
- Reuses frames already downloaded by the solver's asynchronous output pipeline
  (no extra CUDA kernels, no extra device synchronization, no extra PCIe reads).
- Wait-free, pre-allocated triple-buffered mailbox: if the browser or network
  falls behind, intermediate frames are silently dropped rather than applying
  backpressure to the solver or HDF5 writer.
- Zero work when no browser is connected (single atomic counter check).
- WebGPU frontend renders on demand (zero idle GPU work) and defaults to
  `powerPreference = "low-power"` so dual-GPU laptops keep the discrete NVIDIA
  GPU dedicated to CUDA.

# Keywords
- `host`: Bind address (default `"127.0.0.1"`).
- `port`: Preferred TCP port (default `8088`; pass `0` to let the OS choose a
  free port). If a positive port is already in use, `LiveViewer` automatically
  binds to the next available port.
- `max_fps`: Maximum binary particle frames pushed per second (default `20.0`).
- `max_particles`: Optional particle preview cap (`0` sends all particles; a
  positive integer applies deterministic uniform striding).
- `open_browser`: Launch the system default browser on startup (default `true`).
- `keep_alive`: Keep the server running after `RunSimulation` returns so you
  can continue orbiting/scrubbing the finished run or reuse the same tab for
  subsequent runs (default `true`). Close manually with `close(viewer)`.
- `auto_start`: Start listening immediately in the constructor (default `true`).
- `title`: Optional custom title displayed in the browser header.
"""
mutable struct LiveViewer
    host::String
    requested_port::Int
    actual_port::Int
    default_max_fps::Float64
    default_max_particles::Int
    open_browser::Bool
    keep_alive::Bool
    title::Union{Nothing, String}
    web_root::String
    open_path::String

    # Server lifecycle
    server::Union{Nothing, Sockets.TCPServer}
    accept_task::Union{Nothing, Task}
    broadcast_task::Union{Nothing, Task}
    running::Threads.Atomic{Bool}
    browser_opened::Bool
    started_ns::UInt64

    # Connected WebSocket clients
    clients_lock::ReentrantLock
    clients::Vector{LiveClient}
    next_client_id::Int
    client_count::Threads.Atomic{Int}
    active_client_count::Threads.Atomic{Int}
    grid_client_count::Threads.Atomic{Int}
    effective_min_interval_ns::Threads.Atomic{UInt64}
    effective_max_particles::Threads.Atomic{Int}

    # Wait-free triple-buffered binary frame mailbox
    mailbox_lock::Threads.SpinLock
    consumer_lock::ReentrantLock # protects slots[consumer_idx] & latest_ws_frame between broadcaster and late-join handshake
    slots::NTuple{3, LiveFrameSlot}
    latest_ws_frame::Union{Nothing, Vector{UInt8}}
    producer_idx::Int
    ready_idx::Int
    consumer_idx::Int
    published_seq::Int
    ready_seq::Int
    sent_seq::Int
    last_frame_ns::Threads.Atomic{UInt64}
    last_telemetry_ns::Threads.Atomic{UInt64}

    # Text message mailbox (latest telemetry + ordered lifecycle messages)
    msg_lock::ReentrantLock
    sim_status::String
    cached_init_json::Union{Nothing, String}
    cached_telemetry_json::Union{Nothing, String}
    cached_end_json::Union{Nothing, String}
    pending_text_msgs::Vector{String}
    pending_telemetry::Union{Nothing, String}

    # Measurement points & full-simulation history (protected by msg_lock)
    cached_measurements_config::Any
    measurement_times::Vector{Float64}
    measurement_sampled::Vector{Bool}
    measurement_pressure::Vector{Vector{Float64}}
    measurement_pressure_locs::Vector{Vector{NTuple{3, Float64}}}
    measurement_velocity::Vector{Vector{NTuple{3, Float64}}}
    measurement_velocity_locs::Vector{Vector{NTuple{3, Float64}}}
    measurement_water_column::Vector{Vector{Float64}}
    measurement_water_column_locs::Vector{Vector{NTuple{3, Float64}}}
    measurement_free_surface::Vector{Vector{Float64}}

    # VTKHDF replay sessions
    vtkhdf_lock::ReentrantLock
    vtkhdf_sessions::Dict{String, AbstractVTKHDFSession}

    # Wakeup signaling for broadcaster task (non-blocking)
    wake_pending::Threads.Atomic{Bool}
    wake_channel::Channel{Nothing}

    # Simulation pause/resume control (checked by solver loop between output frames)
    sim_paused::Threads.Atomic{Bool}
    sim_cancel::Threads.Atomic{Bool}
    sim_run_id::String
    builder_setup_json::Union{Nothing, String}  # Original editable input, guarded by msg_lock
    pause_cond::Threads.Condition

    # Opt-in in-memory frame retention for fast/small simulations (bounded by retain_max_bytes)
    retain_frames::Threads.Atomic{Bool}
    retain_max_bytes::Int
    retained_lock::ReentrantLock
    retained_frames::Vector{Vector{UInt8}}
    retained_meta::Vector{NamedTuple{(:frameIndex, :simTime, :particleCount, :byteLength), Tuple{Int, Float64, Int, Int}}}
    retained_bytes::Int
    retained_truncated::Bool

    # Pre-allocated grid decode scratch (used only on collector when grid streaming enabled)
    grid_scratch_2d::Vector{CartesianIndex{2}}
    grid_scratch_3d::Vector{CartesianIndex{3}}
    grid_seen_2d::Set{CartesianIndex{2}}
    grid_seen_3d::Set{CartesianIndex{3}}

    # Diagnostics & counters
    frames_published::Threads.Atomic{Int}
    frames_broadcast::Threads.Atomic{Int}
    frames_dropped::Threads.Atomic{Int}
    telemetry_sent::Threads.Atomic{Int}
    bytes_sent::Threads.Atomic{Int64}
    cloned_pressure_boundary::Bool
    sim_dimensions::Int
    sim_cell_edge::Float32
    sim_initial_time::Float64
    sim_end_time::Float64
    sim_particle_count::Int
    sim_start_ns::UInt64
    last_step_iteration::Int
    last_step_wall_ns::UInt64
    last_sim_context::Any
end

function LiveViewer(;
    host::AbstractString = "127.0.0.1",
    port::Integer = 8088,
    max_fps::Real = 20.0,
    max_particles::Integer = 0,
    open_browser::Bool = true,
    keep_alive::Bool = true,
    auto_start::Bool = true,
    title::Union{Nothing, AbstractString} = nothing,
    web_root::AbstractString = WEB_ROOT,
    open_path::AbstractString = "/",
    start_paused::Bool = false,
    retain_frames::Bool = false,
    retain_max_bytes::Integer = DEFAULT_RETAIN_MAX_BYTES,
)
    port >= 0 || throw(ArgumentError("port must be nonnegative, got $port"))
    fps = Float64(max_fps)
    (isfinite(fps) && fps > 0.0) || throw(ArgumentError("max_fps must be finite and positive, got $max_fps"))
    max_particles >= 0 || throw(ArgumentError("max_particles must be nonnegative, got $max_particles"))
    retain_max_bytes >= 0 || throw(ArgumentError("retain_max_bytes must be nonnegative, got $retain_max_bytes"))
    min_ns = UInt64(max(1, round(Int64, 1e9 / fps)))
    norm_open = isempty(open_path) ? "/" : (startswith(open_path, "/") ? String(open_path) : "/" * String(open_path))

    viewer = LiveViewer(
        String(host), Int(port), 0, fps, Int(max_particles), open_browser, keep_alive,
        title === nothing ? nothing : String(title), String(web_root), norm_open,
        nothing, nothing, nothing, Threads.Atomic{Bool}(false), false, time_ns(),
        ReentrantLock(), LiveClient[], 1,
        Threads.Atomic{Int}(0), Threads.Atomic{Int}(0), Threads.Atomic{Int}(0),
        Threads.Atomic{UInt64}(min_ns), Threads.Atomic{Int}(Int(max_particles)),
        Threads.SpinLock(), ReentrantLock(),
        (LiveFrameSlot(), LiveFrameSlot(), LiveFrameSlot()),
        nothing,
        1, 2, 3, 0, 0, 0,
        Threads.Atomic{UInt64}(0), Threads.Atomic{UInt64}(0),
        ReentrantLock(), "idle", nothing, nothing, nothing, String[], nothing,
        nothing, Float64[], Bool[],
        Vector{Float64}[], Vector{NTuple{3, Float64}}[],
        Vector{NTuple{3, Float64}}[], Vector{NTuple{3, Float64}}[],
        Vector{Float64}[], Vector{NTuple{3, Float64}}[],
        Vector{Float64}[],
        ReentrantLock(), Dict{String, AbstractVTKHDFSession}(),
        Threads.Atomic{Bool}(false), Channel{Nothing}(1),
        Threads.Atomic{Bool}(start_paused), Threads.Atomic{Bool}(false), "", nothing, Threads.Condition(),
        Threads.Atomic{Bool}(retain_frames), Int(retain_max_bytes),
        ReentrantLock(), Vector{UInt8}[],
        NamedTuple{(:frameIndex, :simTime, :particleCount, :byteLength), Tuple{Int, Float64, Int, Int}}[],
        0, false,
        CartesianIndex{2}[], CartesianIndex{3}[],
        Set{CartesianIndex{2}}(), Set{CartesianIndex{3}}(),
        Threads.Atomic{Int}(0), Threads.Atomic{Int}(0), Threads.Atomic{Int}(0),
        Threads.Atomic{Int}(0), Threads.Atomic{Int64}(0),
        false, 3, 0.0f0, 0.0, 0.0, 0, time_ns(), 0, time_ns(),
        nothing,
    )
    auto_start && start_live_viewer!(viewer)
    return viewer
end

Base.isopen(v::LiveViewer) = v.running[]
Base.close(v::LiveViewer) = stop_live_viewer!(v)

function live_viewer_url(v::LiveViewer)::String
    p = v.actual_port > 0 ? v.actual_port : v.requested_port
    h = v.host == "0.0.0.0" ? "127.0.0.1" : v.host
    return "http://$(h):$(p)/"
end

function live_viewer_stats(v::LiveViewer)
    ret_count, ret_bytes, ret_trunc = lock(v.retained_lock) do
        length(v.retained_frames), v.retained_bytes, v.retained_truncated
    end
    return (;
        running = v.running[],
        url = live_viewer_url(v),
        port = v.actual_port,
        status = v.sim_status,
        connected_clients = v.client_count[],
        active_clients = v.active_client_count[],
        frames_published = v.frames_published[],
        frames_broadcast = v.frames_broadcast[],
        frames_dropped = v.frames_dropped[],
        telemetry_sent = v.telemetry_sent[],
        bytes_sent = v.bytes_sent[],
        retain_frames = v.retain_frames[],
        retained_frames = ret_count,
        retained_bytes = ret_bytes,
        retained_max_bytes = v.retain_max_bytes,
        retained_truncated = ret_trunc,
    )
end

"""
    set_retain_frames!(v::LiveViewer, enabled::Bool) -> LiveViewer

Enable or disable in-memory frame retention for fast/small simulations on `v`.
When enabled, published output frames are retained up to `v.retain_max_bytes`
even if no browser client is connected or the solver runs faster than `max_fps`.
"""
function set_retain_frames!(v::LiveViewer, enabled::Bool)
    v.retain_frames[] = enabled
    return v
end

"""
    clear_retained_frames!(v::LiveViewer) -> LiveViewer

Release all retained binary frames currently stored in `v`.
"""
function clear_retained_frames!(v::LiveViewer)
    lock(v.retained_lock) do
        empty!(v.retained_frames)
        empty!(v.retained_meta)
        v.retained_bytes = 0
        v.retained_truncated = false
    end
    return v
end

function _retain_slot_payload!(v::LiveViewer, slot::LiveFrameSlot, payload_bytes::Int)
    v.retain_frames[] || return nothing
    lock(v.retained_lock) do
        v.retained_truncated && return nothing
        # If the final frame republishes the same frame_index as the last retained frame, replace it.
        if !isempty(v.retained_meta) && v.retained_meta[end].frameIndex == slot.frame_index
            old_bytes = v.retained_meta[end].byteLength
            if v.retained_bytes - old_bytes + payload_bytes <= v.retain_max_bytes
                raw = Vector{UInt8}(undef, payload_bytes)
                copyto!(raw, 1, slot.buf, WS_MAX_HEADER_BYTES + 1, payload_bytes)
                v.retained_frames[end] = raw
                v.retained_meta[end] = (;
                    frameIndex = slot.frame_index,
                    simTime = slot.sim_time,
                    particleCount = slot.particle_count,
                    byteLength = payload_bytes,
                )
                v.retained_bytes = v.retained_bytes - old_bytes + payload_bytes
            end
            return nothing
        end
        if v.retained_bytes + payload_bytes > v.retain_max_bytes
            v.retained_truncated = true
            return nothing
        end
        raw = Vector{UInt8}(undef, payload_bytes)
        copyto!(raw, 1, slot.buf, WS_MAX_HEADER_BYTES + 1, payload_bytes)
        push!(v.retained_frames, raw)
        push!(v.retained_meta, (;
            frameIndex = slot.frame_index,
            simTime = slot.sim_time,
            particleCount = slot.particle_count,
            byteLength = payload_bytes,
        ))
        v.retained_bytes += payload_bytes
    end
    return nothing
end

function _retained_frames_summary(v::LiveViewer)
    return lock(v.retained_lock) do
        (;
            enabled = v.retain_frames[],
            count = length(v.retained_frames),
            bytes = v.retained_bytes,
            maxBytes = v.retain_max_bytes,
            truncated = v.retained_truncated,
        )
    end
end

function Base.show(io::IO, v::LiveViewer)
    state = v.running[] ? "running at $(live_viewer_url(v))" : "stopped"
    print(io, "LiveViewer(", state, ", clients=", v.client_count[], ", status=", v.sim_status, ")")
end

@inline function _wake_broadcaster!(v::LiveViewer)
    if !Threads.atomic_cas!(v.wake_pending, false, true)
        try
            isopen(v.wake_channel) && put!(v.wake_channel, nothing)
        catch
        end
    end
    return nothing
end

function _recompute_client_preferences!(v::LiveViewer)
    # Caller must hold v.clients_lock
    n_total = 0
    n_active = 0
    n_grid = 0
    best_fps = 0.0
    max_p = -1 # -1 unset, 0 unlimited, >0 highest requested cap
    for c in v.clients
        c.alive || continue
        n_total += 1
        if !c.paused
            n_active += 1
            best_fps = max(best_fps, c.max_fps)
            c.send_grid && (n_grid += 1)
            if c.max_particles == 0
                max_p = 0
            elseif max_p != 0
                max_p = max(max_p, c.max_particles)
            end
        end
    end
    v.client_count[] = n_total
    v.active_client_count[] = n_active
    v.grid_client_count[] = n_grid
    eff_fps = best_fps > 0.0 ? best_fps : v.default_max_fps
    v.effective_min_interval_ns[] = UInt64(max(1, round(Int64, 1e9 / eff_fps)))
    v.effective_max_particles[] = max_p < 0 ? v.default_max_particles : max_p
    return nothing
end

function _open_browser_url(url::String)
    try
        if Sys.iswindows()
            run(`cmd /c start "" $(url)`; wait = false)
        elseif Sys.isapple()
            run(`open $(url)`; wait = false)
        else
            cmd = Sys.which("xdg-open")
            cmd === nothing || run(`$(cmd) $(url)`; wait = false)
        end
    catch e
        @warn "LiveViewer could not launch browser automatically; open $(url) manually." exception = e
    end
    return nothing
end

function _is_port_unavailable_error(e)
    return e isa Base.IOError && (e.code == Base.UV_EADDRINUSE || e.code == Base.UV_EACCES)
end

function _listen_with_fallback(addr, requested_port::Int; max_attempts::Int = 100)
    if requested_port == 0
        return Sockets.listen(addr, 0)
    end
    try
        return Sockets.listen(addr, requested_port)
    catch e
        _is_port_unavailable_error(e) || rethrow()
    end
    last_port = min(65535, requested_port + max_attempts)
    for candidate in (requested_port + 1):last_port
        try
            return Sockets.listen(addr, candidate)
        catch e
            _is_port_unavailable_error(e) || rethrow()
        end
    end
    return Sockets.listen(addr, 0)
end

function start_live_viewer!(v::LiveViewer)
    v.running[] && return v
    addr = Sockets.getaddrinfo(v.host)
    server = _listen_with_fallback(addr, v.requested_port)
    _, actual_port = Sockets.getsockname(server)
    v.server = server
    v.actual_port = Int(actual_port)
    if v.requested_port > 0 && v.actual_port != v.requested_port
        @info "Port $(v.requested_port) is already in use; LiveViewer bound to port $(v.actual_port) instead."
    end
    v.started_ns = time_ns()
    if !isopen(v.wake_channel)
        v.wake_channel = Channel{Nothing}(1)
    end
    v.wake_pending[] = false
    v.running[] = true
    v.broadcast_task = _spawn_viewer_task(() -> _broadcaster_loop!(v))
    v.accept_task = _spawn_viewer_task(() -> _accept_loop!(v, server))
    url = live_viewer_url(v)
    open_url = v.open_path == "/" ? url : (rstrip(url, '/') * v.open_path)
    @info "SPHExampleGPU WebGPU LiveViewer listening at $(open_url)"
    if v.open_browser && !v.browser_opened
        v.browser_opened = true
        _open_browser_url(open_url)
    end
    return v
end

function stop_live_viewer!(v::LiveViewer)
    was_running = Threads.atomic_xchg!(v.running, false)
    v.sim_paused[] = false
    lock(v.pause_cond) do
        notify(v.pause_cond; all = true)
    end
    srv = v.server
    v.server = nothing
    if srv !== nothing
        try
            close(srv)
        catch
        end
    end
    lock(v.clients_lock) do
        for c in v.clients
            c.alive = false
            try
                close(c.sock)
            catch
            end
        end
        empty!(v.clients)
        _recompute_client_preferences!(v)
    end
    try
        close(v.wake_channel)
    catch
    end
    if was_running
        bt = v.broadcast_task
        v.broadcast_task = nothing
        if bt !== nothing && bt !== current_task()
            try
                wait(bt)
            catch
            end
        end
        at = v.accept_task
        v.accept_task = nothing
        if at !== nothing && at !== current_task()
            try
                wait(at)
            catch
            end
        end
    end
    _close_all_vtkhdf_sessions!(v)
    return v
end

"""
    is_simulation_paused(v::LiveViewer) -> Bool

Return `true` if the simulation attached to `v` is currently paused.
"""
is_simulation_paused(v::LiveViewer)::Bool = v.sim_paused[]

"""
    pause_simulation!(v::LiveViewer) -> LiveViewer

Pause the simulation attached to `v` at the next output-frame boundary and
broadcast the updated status to connected browser clients.
"""
function pause_simulation!(v::LiveViewer)
    v.sim_paused[] = true
    lock(v.msg_lock) do
        if v.sim_status == "running"
            v.sim_status = "paused"
        end
        ctrl = to_json((; type = "control", paused = true, status = v.sim_status))
        push!(v.pending_text_msgs, ctrl)
    end
    _wake_broadcaster!(v)
    return v
end

"""
    resume_simulation!(v::LiveViewer) -> LiveViewer

Resume (or start) a paused simulation attached to `v` and broadcast the updated
status to connected browser clients.
"""
function resume_simulation!(v::LiveViewer)
    v.sim_paused[] = false
    lock(v.pause_cond) do
        notify(v.pause_cond; all = true)
    end
    lock(v.msg_lock) do
        if v.sim_status == "paused"
            v.sim_status = "running"
        end
        ctrl = to_json((; type = "control", paused = false, status = v.sim_status))
        push!(v.pending_text_msgs, ctrl)
    end
    _wake_broadcaster!(v)
    return v
end

"""
    wait_if_paused!(v::LiveViewer)

Fast-path no-op when not paused (single atomic load). When paused, blocks the
calling solver thread on `v.pause_cond` until `resume_simulation!(v)` or
`stop_live_viewer!(v)` is called.
"""
@inline function wait_if_paused!(v::LiveViewer)
    v.sim_paused[] || return nothing
    _wait_if_paused_slow!(v)
    return nothing
end

function request_live_cancel!(v::LiveViewer, run_id)
    lock(v.msg_lock) do
        isempty(run_id) && return false
        v.sim_run_id == run_id && v.sim_status in ("running", "paused") || return false
        v.sim_cancel[] = true
        lock(v.pause_cond) do
            notify(v.pause_cond; all = true)
        end
        return true
    end
end

function wait_for_live_step!(v::LiveViewer)
    token = v.sim_cancel
    if v.sim_paused[]
        lock(v.pause_cond) do
            while v.sim_paused[] && v.running[] && !token[]
                wait(v.pause_cond)
            end
        end
    end
    return !token[]
end

@noinline function _wait_if_paused_slow!(v::LiveViewer)
    lock(v.pause_cond) do
        while v.sim_paused[] && v.running[]
            wait(v.pause_cond)
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Global default viewer & ENV["SPH_LIVE_VIEWER"] universal auto-activation
# ------------------------------------------------------------------------------
const _DEFAULT_VIEWER_LOCK = ReentrantLock()
const _DEFAULT_VIEWER      = Ref{Union{Nothing, LiveViewer}}(nothing)

"""
    default_live_viewer() -> Union{Nothing, LiveViewer}

Return the active global default `LiveViewer` set by `enable_live_viewer!` or
`ENV["SPH_LIVE_VIEWER"]`, or `nothing` if none is running.
"""
function default_live_viewer()::Union{Nothing, LiveViewer}
    return lock(_DEFAULT_VIEWER_LOCK) do
        v = _DEFAULT_VIEWER[]
        (v !== nothing && isopen(v)) ? v : nothing
    end
end

"""
    enable_live_viewer!(; kwargs...) -> LiveViewer

Start (or return the already-running) global default `LiveViewer` used
automatically by all subsequent `RunSimulation` calls unless an explicit
`SimLiveViewer` is supplied.
"""
function enable_live_viewer!(; kwargs...)::LiveViewer
    return lock(_DEFAULT_VIEWER_LOCK) do
        v = _DEFAULT_VIEWER[]
        if v !== nothing && isopen(v)
            return v
        end
        v = LiveViewer(; kwargs...)
        _DEFAULT_VIEWER[] = v
        return v
    end
end

"""
    disable_live_viewer!()

Stop and clear the global default `LiveViewer`.
"""
function disable_live_viewer!()
    v = lock(_DEFAULT_VIEWER_LOCK) do
        old = _DEFAULT_VIEWER[]
        _DEFAULT_VIEWER[] = nothing
        old
    end
    v === nothing || stop_live_viewer!(v)
    return nothing
end

const _LIVE_VIEWER_SUPPRESSED = Threads.Atomic{Int}(0)

function with_live_viewer_suppressed(f)
    Threads.atomic_add!(_LIVE_VIEWER_SUPPRESSED, 1)
    try
        return f()
    finally
        Threads.atomic_sub!(_LIVE_VIEWER_SUPPRESSED, 1)
    end
end

function resolve_live_viewer(explicit::Union{Nothing, LiveViewer})::Union{Nothing, LiveViewer}
    explicit !== nothing && return explicit
    _LIVE_VIEWER_SUPPRESSED[] > 0 && return nothing
    return lock(_DEFAULT_VIEWER_LOCK) do
        v = _DEFAULT_VIEWER[]
        if v !== nothing && isopen(v)
            return v
        end
        flag = lowercase(strip(get(ENV, "SPH_LIVE_VIEWER", "false")))
        if flag in ("1", "true", "yes")
            open_browser = lowercase(strip(get(ENV, "SPH_LIVE_OPEN", "true"))) != "false"
            port = something(tryparse(Int, strip(get(ENV, "SPH_LIVE_PORT", "8088"))), 8088)
            v = LiveViewer(; open_browser = open_browser, keep_alive = true, port = port)
            _DEFAULT_VIEWER[] = v
            return v
        end
        return nothing
    end
end

# ------------------------------------------------------------------------------
# HTTP + RFC 6455 WebSocket server
# ------------------------------------------------------------------------------
const MIME_TYPES = Dict{String, String}(
    ".html" => "text/html; charset=utf-8",
    ".js"   => "application/javascript; charset=utf-8",
    ".css"  => "text/css; charset=utf-8",
    ".wgsl" => "text/plain; charset=utf-8",
    ".json" => "application/json; charset=utf-8",
    ".svg"  => "image/svg+xml",
    ".png"  => "image/png",
    ".ico"  => "image/x-icon",
)

function _http_response(sock::TCPSocket, status::String, content_type::String, body::AbstractVector{UInt8};
                        head_only::Bool = false, cache_control::String = "no-cache, no-store, must-revalidate",
                        etag::Union{Nothing, String} = nothing, content_length::Int = length(body))
    etag_line = etag === nothing ? "" : "ETag: $(etag)\r\n"
    header = "HTTP/1.1 $(status)\r\n" *
             "Content-Type: $(content_type)\r\n" *
             "Content-Length: $(content_length)\r\n" *
             "Cache-Control: $(cache_control)\r\n" *
             etag_line *
             "Access-Control-Allow-Origin: *\r\n" *
             "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n" *
             "Access-Control-Allow-Headers: Content-Type, X-Builder-Delete, X-Builder-Restore\r\n" *
             "Connection: close\r\n\r\n"
    write(sock, header)
    (!head_only && !isempty(body)) && write(sock, body)
    return nothing
end

_http_response(sock::TCPSocket, status::String, content_type::String, body::String;
               head_only::Bool = false, cache_control::String = "no-cache, no-store, must-revalidate",
               etag::Union{Nothing, String} = nothing, content_length::Int = ncodeunits(body)) =
    _http_response(sock, status, content_type, codeunits(body);
                   head_only = head_only, cache_control = cache_control, etag = etag, content_length = content_length)

_http_json_error(sock::TCPSocket, status::String, message::AbstractString) =
    _http_response(sock, status, "application/json; charset=utf-8", to_json((; error = String(message))))

function _read_http_body(sock::TCPSocket, headers::Dict{String, String}, max_bytes::Int)
    cl_str = strip(get(headers, "content-length", ""))
    isempty(cl_str) && return (:ok, UInt8[])
    cl = tryparse(Int64, cl_str)
    (cl === nothing || cl < 0) && return (:bad, UInt8[])
    cl > Int64(max_bytes) && return (:too_large, UInt8[])
    cl == 0 && return (:ok, UInt8[])
    buf = Vector{UInt8}(undef, Int(cl))
    _read_exact!(sock, buf, Int(cl)) || return (:bad, UInt8[])
    return (:ok, buf)
end

function _serve_static(v::LiveViewer, sock::TCPSocket, target::String,
                       headers::Dict{String, String} = Dict{String, String}(); head_only::Bool = false)
    path_only = _url_decode(String(first(split(target, '?'))))
    rel = if path_only == "/" || isempty(path_only)
        "index.html"
    elseif path_only == "/builder" || path_only == "/builder/"
        "builder.html"
    elseif path_only == "/help" || path_only == "/help/"
        "help.html"
    elseif path_only == "/sweep" || path_only == "/sweep/"
        "sweep.html"
    else
        lstrip(path_only, '/')
    end
    # Reject path traversal and null bytes
    if occursin("..", rel) || occursin('\\', rel) || occursin('\0', rel)
        _http_response(sock, "403 Forbidden", "text/plain; charset=utf-8", "Forbidden")
        return nothing
    end
    root_norm = normpath(v.web_root)
    sep = Base.Filesystem.path_separator
    root_prefix = endswith(root_norm, sep) ? root_norm : root_norm * sep
    full = normpath(joinpath(root_norm, rel))
    in_root = Sys.iswindows() ? startswith(lowercase(full), lowercase(root_prefix)) : startswith(full, root_prefix)
    if !in_root || !isfile(full)
        _http_response(sock, "404 Not Found", "text/plain; charset=utf-8", "Not found: $(path_only)")
        return nothing
    end
    st = stat(full)
    etag = "W/\"$(st.size)-$(round(Int64, st.mtime * 1000))\""
    if get(headers, "if-none-match", "") == etag
        hdr = "HTTP/1.1 304 Not Modified\r\n" *
              "ETag: $(etag)\r\n" *
              "Cache-Control: no-cache\r\n" *
              "Access-Control-Allow-Origin: *\r\n" *
              "Connection: close\r\n\r\n"
        write(sock, hdr)
        return nothing
    end
    ext = lowercase(splitext(full)[2])
    mime = get(MIME_TYPES, ext, "application/octet-stream")
    data = head_only ? UInt8[] : read(full)
    _http_response(sock, "200 OK", mime, data; head_only = head_only, cache_control = "no-cache",
                   etag = etag, content_length = Int(st.size))
    return nothing
end

function _send_client_raw!(v::LiveViewer, client::LiveClient, bytes::AbstractVector{UInt8})::Bool
    client.alive || return false
    ok = false
    lock(client.write_lock) do
        if client.alive && isopen(client.sock)
            try
                write(client.sock, bytes)
                Threads.atomic_add!(v.bytes_sent, Int64(length(bytes)))
                ok = true
            catch
                client.alive = false
                try
                    close(client.sock)
                catch
                end
            end
        end
    end
    return ok
end

function _send_client_text!(v::LiveViewer, client::LiveClient, json_str::String)::Bool
    return _send_client_raw!(v, client, _encode_ws_text(json_str))
end

function _read_exact!(sock::TCPSocket, buf::Vector{UInt8}, n::Int)::Bool
    got = 0
    while got < n
        isopen(sock) || return false
        b = read(sock, n - got)
        isempty(b) && return false
        copyto!(buf, got + 1, b, 1, length(b))
        got += length(b)
    end
    return true
end

function _read_ws_frame(sock::TCPSocket)
    hdr = Vector{UInt8}(undef, 2)
    _read_exact!(sock, hdr, 2) || return nothing
    opcode = hdr[1] & 0x0f
    masked = (hdr[2] & 0x80) != 0
    len7 = Int(hdr[2] & 0x7f)
    payload_len = if len7 < 126
        len7
    elseif len7 == 126
        b2 = Vector{UInt8}(undef, 2)
        _read_exact!(sock, b2, 2) || return nothing
        (Int(b2[1]) << 8) | Int(b2[2])
    else
        b8 = Vector{UInt8}(undef, 8)
        _read_exact!(sock, b8, 8) || return nothing
        val = UInt64(0)
        for k in 1:8
            val = (val << 8) | UInt64(b8[k])
        end
        Int(val)
    end
    # Protect against malformed huge client frames
    payload_len > 1_048_576 && return nothing
    mask_key = Vector{UInt8}(undef, 4)
    if masked
        _read_exact!(sock, mask_key, 4) || return nothing
    end
    payload = Vector{UInt8}(undef, payload_len)
    if payload_len > 0
        _read_exact!(sock, payload, payload_len) || return nothing
        if masked
            @inbounds for i in 1:payload_len
                payload[i] ⊻= mask_key[((i - 1) & 3) + 1]
            end
        end
    end
    return (opcode, payload)
end

function _handle_client_message!(v::LiveViewer, client::LiveClient, msg::String)
    kind = _json_extract_string(msg, "type")
    if kind == "config"
        paused = _json_extract_bool(msg, "paused")
        send_grid = _json_extract_bool(msg, "sendGrid")
        max_fps = _json_extract_number(msg, "maxFps")
        max_particles = _json_extract_number(msg, "maxParticles")
        retain_frames = _json_extract_bool(msg, "retainFrames")
        retain_frames === nothing || (v.retain_frames[] = retain_frames)
        lock(v.clients_lock) do
            paused === nothing || (client.paused = paused)
            send_grid === nothing || (client.send_grid = send_grid)
            if max_fps !== nothing && isfinite(max_fps) && max_fps >= 0.5 && max_fps <= 120.0
                client.max_fps = max_fps
            end
            if max_particles !== nothing && isfinite(max_particles) && max_particles >= 0.0
                client.max_particles = round(Int, max_particles)
            end
            _recompute_client_preferences!(v)
        end
    elseif kind == "sim_control"
        action = _json_extract_string(msg, "action")
        if action == "pause"
            pause_simulation!(v)
        elseif action == "resume" || action == "start"
            resume_simulation!(v)
        elseif action == "toggle"
            v.sim_paused[] ? resume_simulation!(v) : pause_simulation!(v)
        end
    elseif kind == "ping"
        t = _json_extract_number(msg, "t")
        reply = to_json((; type = "pong", t = t === nothing ? 0.0 : t, serverTimeNs = Float64(time_ns())))
        _send_client_text!(v, client, reply)
    end
    return nothing
end

function _handle_websocket!(v::LiveViewer, sock::TCPSocket, headers::Dict{String, String})
    key = get(headers, "sec-websocket-key", "")
    if isempty(key)
        _http_response(sock, "400 Bad Request", "text/plain; charset=utf-8", "Missing Sec-WebSocket-Key")
        return nothing
    end
    accept_val = base64encode(sha1(strip(key) * WS_MAGIC_GUID))
    handshake = "HTTP/1.1 101 Switching Protocols\r\n" *
                "Upgrade: websocket\r\n" *
                "Connection: Upgrade\r\n" *
                "Sec-WebSocket-Accept: $(accept_val)\r\n\r\n"
    try
        Sockets.nagle(sock, false)
    catch
    end
    write(sock, handshake)

    client = lock(v.clients_lock) do
        cid = v.next_client_id
        v.next_client_id += 1
        c = LiveClient(cid, sock, ReentrantLock(), false, false, v.default_max_fps, v.default_max_particles, true, UInt64(0))
        push!(v.clients, c)
        _recompute_client_preferences!(v)
        c
    end

    # Immediately hydrate newly connected client with server hello + cached init/frame/telemetry/end
    try
        hello = to_json((;
            type = "hello",
            serverVersion = "1.0",
            title = v.title,
            status = v.sim_status,
            paused = v.sim_paused[],
            defaultMaxFps = v.default_max_fps,
            defaultMaxParticles = v.default_max_particles,
        ))
        _send_client_text!(v, client, hello)

        init_json, meas_hist_json, telem_json, end_json = lock(v.msg_lock) do
            hist = isempty(v.measurement_times) ? nothing : _build_measurement_history_json_unlocked(v)
            (v.cached_init_json, hist, v.cached_telemetry_json, v.cached_end_json)
        end
        init_json === nothing || _send_client_text!(v, client, init_json)
        meas_hist_json === nothing || _send_client_text!(v, client, meas_hist_json)
        telem_json === nothing || _send_client_text!(v, client, telem_json)

        # Send latest cached binary frame outside consumer_lock so socket I/O never stalls broadcaster
        latest_frame = lock(v.consumer_lock) do
            v.latest_ws_frame
        end
        latest_frame === nothing || _send_client_raw!(v, client, latest_frame)
        end_json === nothing || _send_client_text!(v, client, end_json)

        # Read loop for incoming client control / ping / close frames
        while v.running[] && client.alive && isopen(sock)
            frame = _read_ws_frame(sock)
            frame === nothing && break
            opcode, payload = frame
            if opcode == 0x01 # Text
                _handle_client_message!(v, client, String(payload))
            elseif opcode == 0x08 # Close
                _send_client_raw!(v, client, _encode_ws_frame(0x08, UInt8[]))
                break
            elseif opcode == 0x09 # Ping -> Pong
                _send_client_raw!(v, client, _encode_ws_frame(0x0a, payload))
            end
        end
    catch
    finally
        client.alive = false
        try
            close(sock)
        catch
        end
        lock(v.clients_lock) do
            filter!(c -> c.id != client.id, v.clients)
            _recompute_client_preferences!(v)
        end
    end
    return nothing
end

function _handle_connection!(v::LiveViewer, sock::TCPSocket)
    is_ws = false
    try
        try
            Sockets.nagle(sock, false)
        catch
        end
        req_line = readline(sock)
        isempty(req_line) && return nothing
        parts = split(strip(req_line), ' ')
        length(parts) >= 2 || return nothing
        method = parts[1]
        target = String(parts[2])
        headers = Dict{String, String}()
        while true
            line = readline(sock)
            isempty(strip(line)) && break
            idx = findfirst(':', line)
            idx === nothing && continue
            k = lowercase(strip(line[1:idx-1]))
            val = strip(line[idx+1:end])
            headers[k] = val
        end

        upgrade = lowercase(get(headers, "upgrade", ""))
        path_only = String(first(split(target, '?')))
        if path_only == "/ws" && upgrade == "websocket"
            is_ws = true
            _handle_websocket!(v, sock, headers)
            return nothing
        end

        if method == "OPTIONS"
            _http_response(sock, "204 No Content", "text/plain; charset=utf-8", UInt8[])
            return nothing
        end

        if startswith(path_only, "/api/builder/")
            handler = BUILDER_REQUEST_HANDLER[]
            if handler === nothing
                _http_json_error(sock, "501 Not Implemented", "Case builder handler is not registered")
                return nothing
            end
            body_status, body_bytes = if method in ("POST", "PUT", "PATCH", "DELETE")
                _read_http_body(sock, headers, MAX_JSON_BODY_BYTES)
            else
                (:ok, UInt8[])
            end
            if body_status === :too_large
                _http_json_error(sock, "413 Payload Too Large", "Request body exceeds 32 MiB limit")
                return nothing
            elseif body_status !== :ok
                _http_json_error(sock, "400 Bad Request", "Invalid request body")
                return nothing
            end
            Base.invokelatest(handler, v, String(method), target, headers, body_bytes, sock)
            return nothing
        end

        if startswith(path_only, "/api/tune")
            handler = TUNER_REQUEST_HANDLER[]
            if handler === nothing
                _http_json_error(sock, "501 Not Implemented", "Auto-tuner handler is not registered")
                return nothing
            end
            body_status, body_bytes = if method in ("POST", "PUT", "PATCH", "DELETE")
                _read_http_body(sock, headers, MAX_JSON_BODY_BYTES)
            else
                (:ok, UInt8[])
            end
            if body_status === :too_large
                _http_json_error(sock, "413 Payload Too Large", "Request body exceeds 32 MiB limit")
                return nothing
            elseif body_status !== :ok
                _http_json_error(sock, "400 Bad Request", "Invalid request body")
                return nothing
            end
            Base.invokelatest(handler, v, String(method), target, headers, body_bytes, sock)
            return nothing
        end

        if method == "POST"
            if path_only == "/api/sim/cancel"
                accepted = request_live_cancel!(v, get(_parse_query(target), "runId", ""))
                _http_response(sock, accepted ? "200 OK" : "409 Conflict",
                    "application/json; charset=utf-8", to_json((; ok = accepted)))
                return nothing
            elseif path_only == "/api/sim/pause"
                pause_simulation!(v)
                body = to_json((; ok = true, paused = v.sim_paused[], status = v.sim_status))
                _http_response(sock, "200 OK", "application/json; charset=utf-8", body)
                return nothing
            elseif path_only == "/api/sim/resume" || path_only == "/api/sim/start"
                resume_simulation!(v)
                body = to_json((; ok = true, paused = v.sim_paused[], status = v.sim_status))
                _http_response(sock, "200 OK", "application/json; charset=utf-8", body)
                return nothing
            elseif path_only == "/api/sim/toggle"
                v.sim_paused[] ? resume_simulation!(v) : pause_simulation!(v)
                body = to_json((; ok = true, paused = v.sim_paused[], status = v.sim_status))
                _http_response(sock, "200 OK", "application/json; charset=utf-8", body)
                return nothing
            elseif path_only == "/api/vtkhdf/upload"
                _handle_vtkhdf_upload!(v, target, headers, sock)
                return nothing
            elseif path_only == "/api/vtkhdf/open"
                body_status, body_bytes = _read_http_body(sock, headers, MAX_JSON_BODY_BYTES)
                if body_status === :too_large
                    _http_json_error(sock, "413 Payload Too Large", "Request body exceeds 32 MiB limit")
                elseif body_status !== :ok
                    _http_json_error(sock, "400 Bad Request", "Invalid request body")
                else
                    _handle_vtkhdf_open!(v, body_bytes, sock)
                end
                return nothing
            else
                _http_json_error(sock, "404 Not Found", "Unknown POST route: $(path_only)")
                return nothing
            end
        elseif method == "DELETE"
            if path_only == "/api/vtkhdf/session"
                _handle_vtkhdf_delete!(v, target, sock)
                return nothing
            else
                _http_json_error(sock, "404 Not Found", "Unknown DELETE route: $(path_only)")
                return nothing
            end
        elseif method != "GET" && method != "HEAD"
            _http_response(sock, "405 Method Not Allowed", "text/plain; charset=utf-8", "Method Not Allowed")
            return nothing
        end

        head_only = (method == "HEAD")
        if path_only == "/api/status"
            ret = _retained_frames_summary(v)
            body = to_json((;
                running = v.running[],
                status = v.sim_status,
                paused = v.sim_paused[],
                url = live_viewer_url(v),
                port = v.actual_port,
                connectedClients = v.client_count[],
                activeClients = v.active_client_count[],
                framesPublished = v.frames_published[],
                framesBroadcast = v.frames_broadcast[],
                framesDropped = v.frames_dropped[],
                telemetrySent = v.telemetry_sent[],
                bytesSent = v.bytes_sent[],
                uptimeSeconds = (time_ns() - v.started_ns) / 1e9,
                retainedFrames = ret,
            ))
            _http_response(sock, "200 OK", "application/json; charset=utf-8", body; head_only = head_only)
        elseif path_only == "/api/live/frames"
            payload = lock(v.retained_lock) do
                frames_list = [(;
                    index = i - 1,
                    frameIndex = m.frameIndex,
                    simTime = m.simTime,
                    particleCount = m.particleCount,
                    byteLength = m.byteLength,
                ) for (i, m) in enumerate(v.retained_meta)]
                (;
                    enabled = v.retain_frames[],
                    count = length(v.retained_frames),
                    bytes = v.retained_bytes,
                    maxBytes = v.retain_max_bytes,
                    truncated = v.retained_truncated,
                    frames = frames_list,
                )
            end
            _http_response(sock, "200 OK", "application/json; charset=utf-8", to_json(payload); head_only = head_only)
        elseif path_only == "/api/live/frame"
            q = _parse_query(target)
            idx_str = get(q, "index", "")
            idx0 = tryparse(Int, idx_str)
            if idx0 === nothing || idx0 < 0
                _http_json_error(sock, "400 Bad Request", "Invalid frame index")
            else
                raw = lock(v.retained_lock) do
                    k = idx0 + 1
                    (1 <= k <= length(v.retained_frames)) ? v.retained_frames[k] : nothing
                end
                if raw === nothing
                    _http_json_error(sock, "404 Not Found", "Retained frame not found")
                else
                    _http_response(sock, "200 OK", "application/octet-stream", raw; head_only = head_only)
                end
            end
        elseif path_only == "/api/measurements"
            body = _build_measurement_history_json(v)
            _http_response(sock, "200 OK", "application/json; charset=utf-8", body; head_only = head_only)
        elseif path_only == "/api/vtkhdf/list"
            _handle_vtkhdf_list!(v, sock)
        elseif path_only == "/api/vtkhdf/session"
            _handle_vtkhdf_get_session!(v, target, sock)
        elseif path_only == "/api/vtkhdf/frame"
            _handle_vtkhdf_frame!(v, target, sock)
        elseif path_only == "/api/vtkhdf/stream"
            _handle_vtkhdf_stream!(v, target, sock)
        else
            _serve_static(v, sock, target, headers; head_only = head_only)
        end
    catch
    finally
        is_ws || try
            close(sock)
        catch
        end
    end
    return nothing
end

function _accept_loop!(v::LiveViewer, server::Sockets.TCPServer)
    while v.running[]
        sock = try
            Sockets.accept(server)
        catch
            break
        end
        if !v.running[]
            try
                close(sock)
            catch
            end
            break
        end
        _spawn_viewer_task(() -> _handle_connection!(v, sock))
    end
    return nothing
end

function _snapshot_clients(v::LiveViewer)::Vector{LiveClient}
    return lock(v.clients_lock) do
        copy(v.clients)
    end
end

function _prune_dead_clients!(v::LiveViewer)
    lock(v.clients_lock) do
        before = length(v.clients)
        filter!(c -> c.alive, v.clients)
        length(v.clients) == before || _recompute_client_preferences!(v)
    end
    return nothing
end

function _broadcaster_loop!(v::LiveViewer)
    while true
        # Drain pending work before blocking on wake_channel
        v.wake_pending[] = false

        # 1. Broadcast ordered lifecycle text messages (sim_init, sim_end)
        text_batch = String[]
        telemetry_msg = nothing
        lock(v.msg_lock) do
            if !isempty(v.pending_text_msgs)
                append!(text_batch, v.pending_text_msgs)
                empty!(v.pending_text_msgs)
            end
            if v.pending_telemetry !== nothing
                telemetry_msg = v.pending_telemetry
                v.pending_telemetry = nothing
            end
        end

        if !isempty(text_batch) || telemetry_msg !== nothing
            clients = _snapshot_clients(v)
            any_dead = false
            for msg in text_batch
                isempty(clients) && break
                encoded = _encode_ws_text(msg)
                for c in clients
                    _send_client_raw!(v, c, encoded) || (any_dead = true)
                end
            end
            if telemetry_msg !== nothing && !isempty(clients)
                encoded = _encode_ws_text(telemetry_msg)
                for c in clients
                    _send_client_raw!(v, c, encoded) || (any_dead = true)
                end
                Threads.atomic_add!(v.telemetry_sent, 1)
            end
            any_dead && _prune_dead_clients!(v)
        end

        # 2. Swap & snapshot latest binary particle frame under consumer_lock,
        #    then release consumer_lock BEFORE any socket I/O so stalled clients
        #    never block late-join handshakes or future slot swaps.
        frame_bytes = nothing
        must_send = false
        lock(v.consumer_lock) do
            has_new_frame = false
            lock(v.mailbox_lock)
            try
                if v.ready_seq != v.sent_seq
                    v.consumer_idx, v.ready_idx = v.ready_idx, v.consumer_idx
                    v.sent_seq = v.ready_seq
                    has_new_frame = true
                end
            finally
                unlock(v.mailbox_lock)
            end
            if has_new_frame
                slot = v.slots[v.consumer_idx]
                if slot.ws_end >= slot.ws_start && slot.particle_count > 0
                    frame_bytes = Vector{UInt8}(@view slot.buf[slot.ws_start:slot.ws_end])
                    v.latest_ws_frame = frame_bytes
                    must_send = (slot.flags & (FRAME_FLAG_INITIAL | FRAME_FLAG_FINAL)) != 0 || v.sim_status != "running"
                end
            end
        end

        if frame_bytes !== nothing
            clients = _snapshot_clients(v)
            if !isempty(clients)
                now_ns = time_ns()
                eligible = LiveClient[]
                for c in clients
                    c.paused && !must_send && continue
                    min_ns = UInt64(max(1, round(Int64, 1e9 / c.max_fps)))
                    # Always send initial/final frames; otherwise respect per-client FPS
                    if !must_send && c.last_sent_ns != 0 && (now_ns - c.last_sent_ns) < min_ns
                        continue
                    end
                    push!(eligible, c)
                end
                if length(eligible) == 1
                    c = eligible[1]
                    if _send_client_raw!(v, c, frame_bytes)
                        c.last_sent_ns = now_ns
                        Threads.atomic_add!(v.frames_broadcast, 1)
                    else
                        _prune_dead_clients!(v)
                    end
                elseif length(eligible) > 1
                    sent_any = Threads.Atomic{Bool}(false)
                    any_dead = Threads.Atomic{Bool}(false)
                    @sync for c in eligible
                        @async begin
                            if _send_client_raw!(v, c, frame_bytes)
                                c.last_sent_ns = now_ns
                                sent_any[] = true
                            else
                                any_dead[] = true
                            end
                        end
                    end
                    sent_any[] && Threads.atomic_add!(v.frames_broadcast, 1)
                    any_dead[] && _prune_dead_clients!(v)
                end
            end
        end

        # Check if more work arrived while we were sending
        more_work = lock(v.msg_lock) do
            !isempty(v.pending_text_msgs) || v.pending_telemetry !== nothing
        end
        if !more_work
            lock(v.mailbox_lock)
            try
                more_work = (v.ready_seq != v.sent_seq)
            finally
                unlock(v.mailbox_lock)
            end
        end
        more_work && continue

        v.running[] || break
        try
            take!(v.wake_channel)
        catch
            break
        end
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Fast, zero-allocation binary particle packing
# ------------------------------------------------------------------------------
@inline function _write_le!(buf::Vector{UInt8}, offset::Int, val::T) where {T}
    # offset is 1-based byte index into buf
    GC.@preserve buf begin
        ptr = Ptr{T}(pointer(buf, offset))
        unsafe_store!(ptr, htol(val))
    end
    return nothing
end

@inline function _pack_header_at!(
    buf::Vector{UInt8},
    base::Int,
    dimensions::Int,
    frame_index::Int,
    iteration::Int,
    particle_count::Int,
    total_particles::Int,
    stride::Int,
    field_mask::UInt32,
    sim_time::Float64,
    dt::Float64,
    wall_time::Float64,
    grid_cell_count::Int,
    cell_edge::Float32,
    bmin::NTuple{3, Float32},
    bmax::NTuple{3, Float32},
    max_speed::Float32,
    flags::UInt32,
)
    _write_le!(buf, base + 0,  SPHV_MAGIC)
    _write_le!(buf, base + 4,  SPHV_VERSION)
    _write_le!(buf, base + 6,  UInt16(dimensions))
    _write_le!(buf, base + 8,  UInt32(frame_index))
    _write_le!(buf, base + 12, UInt32(iteration))
    _write_le!(buf, base + 16, UInt32(particle_count))
    _write_le!(buf, base + 20, UInt32(total_particles))
    _write_le!(buf, base + 24, UInt32(stride))
    _write_le!(buf, base + 28, field_mask)
    _write_le!(buf, base + 32, sim_time)
    _write_le!(buf, base + 40, dt)
    _write_le!(buf, base + 48, wall_time)
    _write_le!(buf, base + 56, UInt32(grid_cell_count))
    _write_le!(buf, base + 60, cell_edge)
    _write_le!(buf, base + 64, bmin[1])
    _write_le!(buf, base + 68, bmin[2])
    _write_le!(buf, base + 72, bmin[3])
    _write_le!(buf, base + 76, bmax[1])
    _write_le!(buf, base + 80, bmax[2])
    _write_le!(buf, base + 84, bmax[3])
    _write_le!(buf, base + 88, max_speed)
    _write_le!(buf, base + 92, flags)
    return nothing
end

@inline function _pack_header!(
    buf::Vector{UInt8},
    dimensions::Int,
    frame_index::Int,
    iteration::Int,
    particle_count::Int,
    total_particles::Int,
    stride::Int,
    field_mask::UInt32,
    sim_time::Float64,
    dt::Float64,
    wall_time::Float64,
    grid_cell_count::Int,
    cell_edge::Float32,
    bmin::NTuple{3, Float32},
    bmax::NTuple{3, Float32},
    max_speed::Float32,
    flags::UInt32,
)
    return _pack_header_at!(
        buf, WS_MAX_HEADER_BYTES + 1,
        dimensions, frame_index, iteration, particle_count, total_particles,
        stride, field_mask, sim_time, dt, wall_time, grid_cell_count, cell_edge,
        bmin, bmax, max_speed, flags,
    )
end

# Specialized typed inner packing loop: zero allocations, computes bbox and maxSpeed
# in the exact same linear pass over L2/L3-hot downloaded arrays.
# Ignores non-finite coordinates and Frozen particles (type 5) for bounds when any
# active finite particles exist, so OpenBoundaries / fixed-grid sentinels cannot
# blow up camera bounds.
function _pack_particles_typed!(
    buf::Vector{UInt8},
    positions::AbstractVector{SVector{D, TP}},
    velocities,
    densities,
    types,
    groups,
    origin::SVector{D, Float64},
    stride::Int,
    out_count::Int,
    free_surface = nothing,
) where {D, TP}
    has_vel = velocities !== nothing
    has_rho = densities !== nothing
    has_type = types !== nothing
    has_group = groups !== nothing
    has_fs = free_surface !== nothing
    ox = origin[1]
    oy = origin[2]
    oz = D == 3 ? origin[3] : 0.0
    shifted = !(ox == 0.0 && oy == 0.0 && oz == 0.0)

    min_x = typemax(Float32); min_y = typemax(Float32); min_z = D == 3 ? typemax(Float32) : 0.0f0
    max_x = -typemax(Float32); max_y = -typemax(Float32); max_z = D == 3 ? -typemax(Float32) : 0.0f0
    fmin_x = typemax(Float32); fmin_y = typemax(Float32); fmin_z = D == 3 ? typemax(Float32) : 0.0f0
    fmax_x = -typemax(Float32); fmax_y = -typemax(Float32); fmax_z = D == 3 ? -typemax(Float32) : 0.0f0
    has_active = false
    has_frozen = false
    max_v2 = 0.0f0

    start_byte = WS_MAX_HEADER_BYTES + SPHV_HEADER_BYTES + 1
    GC.@preserve buf begin
        dst = Ptr{LiveParticleRecord}(pointer(buf, start_byte))
        idx = 1
        @inbounds for out_i in 1:out_count
            p = positions[idx]
            if shifted
                px = Float32(Float64(p[1]) + ox)
                py = Float32(Float64(p[2]) + oy)
                pz = D == 3 ? Float32(Float64(p[3]) + oz) : 0.0f0
            else
                px = Float32(p[1])
                py = Float32(p[2])
                pz = D == 3 ? Float32(p[3]) : 0.0f0
            end

            tcode = has_type ? UInt32(UInt8(types[idx])) : UInt32(1)
            gcode = has_group ? (UInt32(groups[idx]) & UInt32(0xffff)) : UInt32(0)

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
                v = velocities[idx]
                vx = Float32(v[1])
                vy = Float32(v[2])
                vz = D == 3 ? Float32(v[3]) : 0.0f0
                v2 = vx * vx + vy * vy + vz * vz
                if isfinite(v2) && tcode != UInt32(5) && v2 > max_v2
                    max_v2 = v2
                end
            else
                vx = 0.0f0; vy = 0.0f0; vz = 0.0f0
            end
            rho = has_rho ? Float32(densities[idx]) : 1000.0f0
            fscode = has_fs ? (UInt32(free_surface[idx]) & UInt32(0xff)) : UInt32(0)
            meta = (tcode & UInt32(0xff)) | (gcode << 8) | (fscode << 24)
            unsafe_store!(dst, LiveParticleRecord(px, py, pz, rho, vx, vy, vz, meta), out_i)
            idx += stride
        end
    end
    if has_active
        return (min_x, min_y, min_z), (max_x, max_y, max_z), sqrt(max_v2)
    elseif has_frozen
        return (fmin_x, fmin_y, fmin_z), (fmax_x, fmax_y, fmax_z), sqrt(max_v2)
    else
        return (0.0f0, 0.0f0, 0.0f0), (0.0f0, 0.0f0, 0.0f0), sqrt(max_v2)
    end
end

function _pack_grid_cells_typed!(
    buf::Vector{UInt8},
    byte_offset::Int,
    cells::AbstractVector{CartesianIndex{D}},
    cell_edge::Float32,
    max_cells::Int,
)::Int where {D}
    total = length(cells)
    total == 0 && return 0
    stride = total > max_cells ? cld(total, max_cells) : 1
    out_count = cld(total, stride)
    GC.@preserve buf begin
        dst = Ptr{LiveGridCellRecord}(pointer(buf, byte_offset))
        idx = 1
        @inbounds for out_i in 1:out_count
            c = cells[idx]
            cx = Float32(c[1]) * cell_edge
            cy = Float32(c[2]) * cell_edge
            cz = D == 3 ? Float32(c[3]) * cell_edge : 0.0f0
            unsafe_store!(dst, LiveGridCellRecord(cx, cy, cz, 0.0f0), out_i)
            idx += stride
        end
    end
    return out_count
end

function _commit_producer_slot!(v::LiveViewer)
    lock(v.mailbox_lock)
    try
        if v.ready_seq > v.sent_seq
            Threads.atomic_add!(v.frames_dropped, 1)
        end
        v.producer_idx, v.ready_idx = v.ready_idx, v.producer_idx
        v.published_seq += 1
        v.ready_seq = v.published_seq
    finally
        unlock(v.mailbox_lock)
    end
    Threads.atomic_add!(v.frames_published, 1)
    _wake_broadcaster!(v)
    return nothing
end

# ------------------------------------------------------------------------------
# Metadata extraction helpers (startup, live telemetry, final summary)
# ------------------------------------------------------------------------------
function _serialize_damping(damping, D::Int)
    zones = damping === nothing ? () : (damping isa Tuple || damping isa AbstractVector ? Tuple(damping) : (damping,))
    out = Any[]
    for (idx, z) in enumerate(zones)
        if z isa DampingBox
            push!(out, (;
                id = idx, kind = "box",
                minPoint = [Float64(z.maximum_min[k]) for k in 1:D],
                maxPoint = [Float64(z.maximum_max[k]) for k in 1:D],
                innerMin = [Float64(z.minimum_min[k]) for k in 1:D],
                innerMax = [Float64(z.minimum_max[k]) for k in 1:D],
                overlimit = Float64(z.overlimit),
                rate = Float64(z.rate),
            ))
        elseif z isa UniformFlowZone
            push!(out, (;
                id = idx, kind = "uniform_flow",
                minPoint = [Float64(z.lower[k]) for k in 1:D],
                maxPoint = [Float64(z.upper[k]) for k in 1:D],
                direction = [Float64(z.direction[k]) for k in 1:D],
                axis = Int(z.axis),
            ))
        elseif z isa DampingZone
            push!(out, (;
                id = idx, kind = "plane",
                origin = [Float64(z.origin[k]) for k in 1:D],
                direction = [Float64(z.direction[k]) for k in 1:D],
                length = Float64(z.length),
                overlimit = Float64(z.overlimit),
                rate = Float64(z.rate),
            ))
        elseif z isa DampingCylinder
            push!(out, (;
                id = idx, kind = "cylinder",
                origin = [Float64(z.axis_origin[k]) for k in 1:3],
                direction = [Float64(z.axis_direction[k]) for k in 1:3],
                radiusMin = Float64(z.radius_min),
                radiusMax = Float64(z.radius_max),
                overlimit = Float64(z.overlimit),
                rate = Float64(z.rate),
            ))
        end
    end
    return out
end

function _serialize_periodicity(p, D::Int)
    p === nothing && return nothing
    if p isa PeriodicBoundary
        return (;
            kind = "axis",
            axis = Int(p.axis),
            min = Float64(p.lower),
            max = Float64(p.upper),
            shift = [d == Int(p.axis) ? 0.0 : Float64(p.translation[d]) for d in 1:D],
        )
    elseif p isa PeriodicBox
        return (;
            kind = "box",
            min = [Float64(p.lower[d]) for d in 1:D],
            max = [Float64(p.upper[d]) for d in 1:D],
            lengths = [Float64(p.lengths[d]) for d in 1:D],
        )
    end
    return (; kind = string(typeof(p)))
end

function _serialize_grid_dims(gd)::Vector{Int}
    gd === nothing && return Int[]
    if gd isa NamedTuple
        vals = values(gd)
        isempty(vals) && return Int[]
        return _serialize_grid_dims(first(vals))
    elseif gd isa Tuple
        isempty(gd) && return Int[]
        if first(gd) isa Integer
            return Int[Int(x) for x in gd]
        else
            return _serialize_grid_dims(first(gd))
        end
    elseif gd isa AbstractVector
        isempty(gd) && return Int[]
        if first(gd) isa Integer
            return Int[Int(x) for x in gd]
        else
            return _serialize_grid_dims(first(gd))
        end
    end
    return Int[]
end

# ------------------------------------------------------------------------------
# Measurements configuration & full-simulation history streaming
# ------------------------------------------------------------------------------
function _serialize_measurements_config(@nospecialize(writer))
    writer === nothing && return nothing
    plan = writer.plan
    D = plan.dimension
    p_probes = [
        (;
            name = plan.pressure_names[i],
            location = [Float64(plan.pressure_locations[1, i]),
                        Float64(plan.pressure_locations[2, i]),
                        D == 3 ? Float64(plan.pressure_locations[3, i]) : 0.0],
            moving = plan.pressure_trajectories[i] !== nothing,
        ) for i in eachindex(plan.pressure_names)
    ]
    v_probes = [
        (;
            name = plan.velocity_names[i],
            location = [Float64(plan.velocity_locations[1, i]),
                        Float64(plan.velocity_locations[2, i]),
                        D == 3 ? Float64(plan.velocity_locations[3, i]) : 0.0],
            moving = plan.velocity_trajectories[i] !== nothing,
        ) for i in eachindex(plan.velocity_names)
    ]
    wc_probes = [
        (;
            name = plan.column_names[i],
            location = [Float64(plan.column_locations[1, i]),
                        Float64(plan.column_locations[2, i]),
                        D == 3 ? Float64(plan.column_locations[3, i]) : 0.0],
            radius = Float64(plan.column_radii[i]),
        ) for i in eachindex(plan.column_names)
    ]
    fs = if isempty(plan.surface_axes)
        nothing
    else
        n_bins = size(plan.surface_locations, 2)
        locs = Vector{Vector{Float64}}(undef, n_bins)
        for i in 1:n_bins
            pt = [0.0, 0.0, 0.0]
            for axis in 1:D
                if axis == plan.vertical_axis
                    pt[axis] = Float64(plan.surface_lower[axis])
                else
                    h_idx = findfirst(==(axis), plan.surface_axes)
                    pt[axis] = Float64(plan.surface_locations[h_idx, i])
                end
            end
            locs[i] = pt
        end
        (;
            lower = collect(Float64, plan.surface_lower),
            upper = collect(Float64, plan.surface_upper),
            spacing = Float64(plan.surface_spacing),
            shape = collect(Int, plan.surface_shape),
            axes = collect(Int, plan.surface_axes),
            locations = locs,
        )
    end
    return (;
        verticalAxis = Int(plan.vertical_axis),
        sampleEvery = Int(plan.sample_every),
        pressureProbes = p_probes,
        velocityProbes = v_probes,
        waterColumnProbes = wc_probes,
        freeSurface = fs,
    )
end

function _reset_measurement_history_unlocked!(v::LiveViewer, cfg)
    v.cached_measurements_config = cfg
    empty!(v.measurement_times)
    empty!(v.measurement_sampled)
    empty!(v.measurement_pressure)
    empty!(v.measurement_pressure_locs)
    empty!(v.measurement_velocity)
    empty!(v.measurement_velocity_locs)
    empty!(v.measurement_water_column)
    empty!(v.measurement_water_column_locs)
    empty!(v.measurement_free_surface)
    return nothing
end

function _build_measurement_history_json_unlocked(v::LiveViewer)::String
    payload = (;
        type = "measurement_history",
        config = v.cached_measurements_config,
        times = v.measurement_times,
        sampled = v.measurement_sampled,
        pressure = isempty(v.measurement_pressure) ? nothing : v.measurement_pressure,
        pressureLocations = isempty(v.measurement_pressure_locs) ? nothing : v.measurement_pressure_locs,
        velocity = isempty(v.measurement_velocity) ? nothing : v.measurement_velocity,
        velocityLocations = isempty(v.measurement_velocity_locs) ? nothing : v.measurement_velocity_locs,
        waterColumn = isempty(v.measurement_water_column) ? nothing : v.measurement_water_column,
        waterColumnLocations = isempty(v.measurement_water_column_locs) ? nothing : v.measurement_water_column_locs,
        freeSurface = isempty(v.measurement_free_surface) ? nothing : v.measurement_free_surface,
    )
    return to_json(payload)
end

function _build_measurement_history_json(v::LiveViewer)::String
    return lock(v.msg_lock) do
        _build_measurement_history_json_unlocked(v)
    end
end

@noinline function publish_measurement_sample!(v::LiveViewer, time::Float64, @nospecialize(writer))
    (v.running[] && writer !== nothing) || return nothing
    plan = writer.plan
    sampled = mod(writer.output_frames_seen - 1, plan.sample_every) == 0
    sample_time = Float64(writer.last_sample_time)

    p_vals = writer.pressure === nothing ? nothing : copy(writer.pressure_values)
    p_locs = if writer.pressure === nothing
        nothing
    else
        pts = writer.pressure.points
        NTuple{3, Float64}[(Float64(pts[1, i]), Float64(pts[2, i]), Float64(pts[3, i])) for i in 1:size(pts, 2)]
    end

    v_vals = if writer.velocity === nothing
        nothing
    else
        vm = writer.velocity_values
        NTuple{3, Float64}[(Float64(vm[1, i]), Float64(vm[2, i]), Float64(vm[3, i])) for i in 1:size(vm, 2)]
    end
    v_locs = if writer.velocity === nothing
        nothing
    else
        pts = writer.velocity.points
        NTuple{3, Float64}[(Float64(pts[1, i]), Float64(pts[2, i]), Float64(pts[3, i])) for i in 1:size(pts, 2)]
    end

    wc_vals = writer.column_height === nothing ? nothing : copy(writer.column_values)
    wc_locs = if writer.column_height === nothing
        nothing
    else
        pts = writer.column_height.points
        NTuple{3, Float64}[(Float64(pts[1, i]), Float64(pts[2, i]), Float64(pts[3, i])) for i in 1:size(pts, 2)]
    end

    fs_vals = writer.surface_height === nothing ? nothing : copy(writer.surface_values)

    should_wake = false
    lock(v.msg_lock) do
        if v.cached_measurements_config === nothing
            v.cached_measurements_config = _serialize_measurements_config(writer)
        end
        push!(v.measurement_times, Float64(time))
        push!(v.measurement_sampled, sampled)
        p_vals === nothing || push!(v.measurement_pressure, p_vals)
        p_locs === nothing || push!(v.measurement_pressure_locs, p_locs)
        v_vals === nothing || push!(v.measurement_velocity, v_vals)
        v_locs === nothing || push!(v.measurement_velocity_locs, v_locs)
        wc_vals === nothing || push!(v.measurement_water_column, wc_vals)
        wc_locs === nothing || push!(v.measurement_water_column_locs, wc_locs)
        fs_vals === nothing || push!(v.measurement_free_surface, fs_vals)

        if v.client_count[] > 0
            sample_idx = length(v.measurement_times) - 1
            msg = to_json((;
                type = "measurement_sample",
                index = sample_idx,
                time = Float64(time),
                sampled = sampled,
                sampleTime = sample_time,
                pressure = p_vals,
                pressureLocations = p_locs,
                velocity = v_vals,
                velocityLocations = v_locs,
                waterColumn = wc_vals,
                waterColumnLocations = wc_locs,
                freeSurface = fs_vals,
            ))
            push!(v.pending_text_msgs, msg)
            should_wake = true
        end
    end
    should_wake && _wake_broadcaster!(v)
    return nothing
end

function _serialize_floating_state(
    bs,
    markers,
    D::Int,
    origin;
    masses = nothing,
    gravity_g::Float64 = 9.81,
    spring_forces = nothing,
    spring_torques = nothing,
)
    bs === nothing && return nothing
    n = length(bs.center)
    n == 0 && return nothing
    bodies = Vector{Any}(undef, n)
    ox = origin === nothing ? 0.0 : Float64(origin[1])
    oy = origin === nothing ? 0.0 : Float64(origin[2])
    oz = (origin === nothing || D < 3) ? 0.0 : Float64(origin[3])
    has_grav = hasproperty(bs, :gravity_force)
    has_con  = hasproperty(bs, :constraint_force)
    has_ctq  = hasproperty(bs, :constraint_torque)
    for b in 1:n
        c = bs.center[b]
        vel = bs.velocity[b]
        f = bs.load_force[b]
        center3 = [Float64(c[1]) + ox, Float64(c[2]) + oy, D == 3 ? Float64(c[3]) + oz : 0.0]
        vel3 = [Float64(vel[1]), Float64(vel[2]), D == 3 ? Float64(vel[3]) : 0.0]
        load3 = [Float64(f[1]), Float64(f[2]), D == 3 ? Float64(f[3]) : 0.0]

        # Spring contribution (if provided by caller)
        spr3 = if spring_forces !== nothing && b <= length(spring_forces)
            sf = spring_forces[b]
            [Float64(sf[1]), Float64(sf[2]), length(sf) >= 3 ? Float64(sf[3]) : 0.0]
        else
            [0.0, 0.0, 0.0]
        end

        # Fluid / SPH hydrodynamic contribution = load_force - spring_force
        fluid3 = [load3[1] - spr3[1], load3[2] - spr3[2], load3[3] - spr3[3]]

        # Gravity contribution
        mass_b = (masses !== nothing && b <= length(masses)) ? Float64(masses[b]) : NaN
        grav3 = if has_grav && b <= length(bs.gravity_force)
            gf = bs.gravity_force[b]
            [Float64(gf[1]), Float64(gf[2]), D == 3 ? Float64(gf[3]) : 0.0]
        elseif isfinite(mass_b) && mass_b > 0.0
            D == 2 ? [0.0, -mass_b * gravity_g, 0.0] : [0.0, 0.0, -mass_b * gravity_g]
        else
            [0.0, 0.0, 0.0]
        end

        # Constraint / contact reaction contribution
        con3 = if has_con && b <= length(bs.constraint_force)
            cf = bs.constraint_force[b]
            [Float64(cf[1]), Float64(cf[2]), D == 3 ? Float64(cf[3]) : 0.0]
        else
            [0.0, 0.0, 0.0]
        end

        net3 = [
            fluid3[1] + grav3[1] + spr3[1] + con3[1],
            fluid3[2] + grav3[2] + spr3[2] + con3[2],
            fluid3[3] + grav3[3] + spr3[3] + con3[3],
        ]

        # Torque breakdown
        load_tq3 = if D == 2
            [0.0, 0.0, Float64(bs.load_torque[b])]
        else
            tq = bs.load_torque[b]
            [Float64(tq[1]), Float64(tq[2]), Float64(tq[3])]
        end
        spr_tq3 = if spring_torques !== nothing && b <= length(spring_torques)
            st = spring_torques[b]
            [Float64(st[1]), Float64(st[2]), length(st) >= 3 ? Float64(st[3]) : 0.0]
        else
            [0.0, 0.0, 0.0]
        end
        fluid_tq3 = [load_tq3[1] - spr_tq3[1], load_tq3[2] - spr_tq3[2], load_tq3[3] - spr_tq3[3]]
        con_tq3 = if has_ctq && b <= length(bs.constraint_torque)
            ct = bs.constraint_torque[b]
            D == 2 ? [0.0, 0.0, Float64(ct)] : [Float64(ct[1]), Float64(ct[2]), Float64(ct[3])]
        else
            [0.0, 0.0, 0.0]
        end
        net_tq3 = [
            fluid_tq3[1] + spr_tq3[1] + con_tq3[1],
            fluid_tq3[2] + spr_tq3[2] + con_tq3[2],
            fluid_tq3[3] + spr_tq3[3] + con_tq3[3],
        ]

        contributions = (; fluid = fluid3, gravity = grav3, spring = spr3, constraint = con3)
        torque_contributions = (; fluid = fluid_tq3, spring = spr_tq3, constraint = con_tq3)

        if D == 2
            bodies[b] = (;
                kind = "Floating",
                body = b,
                groupMarker = b <= length(markers) ? Int(markers[b]) : b,
                mass = isfinite(mass_b) ? mass_b : nothing,
                center = center3,
                velocity = vel3,
                angle = Float64(bs.angle[b]),
                omega = [0.0, 0.0, Float64(bs.omega[b])],
                force = load3,
                netForce = net3,
                torque = net_tq3,
                contributions = contributions,
                torqueContributions = torque_contributions,
            )
        else
            om = bs.omega[b]
            q = bs.orientation[b]
            bodies[b] = (;
                kind = "Floating",
                body = b,
                groupMarker = b <= length(markers) ? Int(markers[b]) : b,
                mass = isfinite(mass_b) ? mass_b : nothing,
                center = center3,
                velocity = vel3,
                orientation = [Float64(q[1]), Float64(q[2]), Float64(q[3]), Float64(q[4])],
                omega = [Float64(om[1]), Float64(om[2]), Float64(om[3])],
                force = load3,
                netForce = net3,
                torque = net_tq3,
                contributions = contributions,
                torqueContributions = torque_contributions,
            )
        end
    end
    return bodies
end

function compute_moving_forces(@nospecialize(dl), m0::Float64, D::Int, origin)
    dl === nothing && return nothing
    fields = dl.fields::Vector{Symbol}
    buffers = dl.buffers::AbstractVector
    pos_idx = _find_field_idx(fields, :Position)
    typ_idx = _find_field_idx(fields, :Type)
    grp_idx = _find_field_idx(fields, :GroupMarker)
    acc_idx = _find_field_idx(fields, :Acceleration)
    (pos_idx > 0 && typ_idx > 0 && grp_idx > 0 && acc_idx > 0) || return nothing

    positions = buffers[pos_idx]
    types     = buffers[typ_idx]
    groups    = buffers[grp_idx]
    accs      = buffers[acc_idx]
    n = length(positions)
    (n > 0 && length(accs) >= n) || return nothing

    vel_idx = _find_field_idx(fields, :Velocity)
    velocities = (vel_idx > 0 && length(buffers[vel_idx]) >= n) ? buffers[vel_idx] : nothing

    ox = origin === nothing ? 0.0 : Float64(origin[1])
    oy = origin === nothing ? 0.0 : Float64(origin[2])
    oz = (origin === nothing || D < 3) ? 0.0 : Float64(origin[3])

    # Accumulate per GroupMarker: (count, sx, sy, sz, svx, svy, svz, fx, fy, fz)
    counts = Dict{Int, Int}()
    pos_sum = Dict{Int, NTuple{3, Float64}}()
    vel_sum = Dict{Int, NTuple{3, Float64}}()
    frc_sum = Dict{Int, NTuple{3, Float64}}()

    @inbounds for i in 1:n
        types[i] === Moving || continue
        g = Int(groups[i])
        p = positions[i]
        px = Float64(p[1]) + ox
        py = Float64(p[2]) + oy
        pz = D == 3 ? Float64(p[3]) + oz : 0.0
        a = accs[i]
        fx = m0 * Float64(a[1])
        fy = m0 * Float64(a[2])
        fz = D == 3 ? m0 * Float64(a[3]) : 0.0
        vx = 0.0; vy = 0.0; vz = 0.0
        if velocities !== nothing
            v = velocities[i]
            vx = Float64(v[1]); vy = Float64(v[2]); vz = D == 3 ? Float64(v[3]) : 0.0
        end
        if haskey(counts, g)
            counts[g] += 1
            ps = pos_sum[g]; pos_sum[g] = (ps[1] + px, ps[2] + py, ps[3] + pz)
            vs = vel_sum[g]; vel_sum[g] = (vs[1] + vx, vs[2] + vy, vs[3] + vz)
            fs = frc_sum[g]; frc_sum[g] = (fs[1] + fx, fs[2] + fy, fs[3] + fz)
        else
            counts[g] = 1
            pos_sum[g] = (px, py, pz)
            vel_sum[g] = (vx, vy, vz)
            frc_sum[g] = (fx, fy, fz)
        end
    end

    isempty(counts) && return nothing

    # Second pass for torque about each Moving group's geometric center
    centers = Dict{Int, NTuple{3, Float64}}()
    trq_sum = Dict{Int, NTuple{3, Float64}}()
    for (g, cnt) in counts
        ps = pos_sum[g]
        inv_c = 1.0 / cnt
        centers[g] = (ps[1] * inv_c, ps[2] * inv_c, ps[3] * inv_c)
        trq_sum[g] = (0.0, 0.0, 0.0)
    end
    @inbounds for i in 1:n
        types[i] === Moving || continue
        g = Int(groups[i])
        c = centers[g]
        p = positions[i]
        rx = (Float64(p[1]) + ox) - c[1]
        ry = (Float64(p[2]) + oy) - c[2]
        rz = (D == 3 ? Float64(p[3]) + oz : 0.0) - c[3]
        a = accs[i]
        fx = m0 * Float64(a[1])
        fy = m0 * Float64(a[2])
        fz = D == 3 ? m0 * Float64(a[3]) : 0.0
        tx = ry * fz - rz * fy
        ty = rz * fx - rx * fz
        tz = rx * fy - ry * fx
        ts = trq_sum[g]
        trq_sum[g] = (ts[1] + tx, ts[2] + ty, ts[3] + tz)
    end

    sorted_groups = sort!(collect(keys(counts)))
    out = Vector{Any}(undef, length(sorted_groups))
    for (idx, g) in enumerate(sorted_groups)
        cnt = counts[g]
        inv_c = 1.0 / cnt
        c = centers[g]
        vs = vel_sum[g]
        fs = frc_sum[g]
        ts = trq_sum[g]
        fluid3 = [fs[1], fs[2], fs[3]]
        tq3 = [ts[1], ts[2], ts[3]]
        z3 = [0.0, 0.0, 0.0]
        out[idx] = (;
            kind = "Moving",
            body = idx,
            groupMarker = g,
            particleCount = cnt,
            mass = cnt * m0,
            center = [c[1], c[2], c[3]],
            velocity = [vs[1] * inv_c, vs[2] * inv_c, vs[3] * inv_c],
            force = fluid3,
            netForce = fluid3,
            torque = tq3,
            contributions = (; fluid = fluid3, gravity = z3, spring = z3, constraint = z3),
            torqueContributions = (; fluid = tq3, spring = z3, constraint = z3),
        )
    end
    return out
end

function _device_info_snapshot(gpu_buffers, output_memory; query_vram::Bool = false)
    dev_name = "CUDA Device"
    total_vram = Int64(0)
    free_vram = Int64(0)
    used_pool = Int64(0)
    if CUDA.functional()
        try
            dev = CUDA.device()
            dev_name = CUDA.name(dev)
            total_vram = Int64(CUDA.totalmem(dev))
            used_pool = Int64(CUDA.used_memory())
            if query_vram
                free_vram = Int64(CUDA.free_memory())
            end
        catch
        end
    end
    mem = if gpu_buffers === nothing
        nothing
    else
        b = gpu_memory_bytes(gpu_buffers)
        (;
            particlesBytes = Int64(b.particles),
            supportBytes = Int64(b.support),
            cellsBytes = Int64(b.cells),
            auxiliaryBytes = Int64(b.auxiliary),
            totalBytes = Int64(b.particles + b.support + b.cells + b.auxiliary),
            outputPinnedBytes = output_memory === nothing ? Int64(0) : Int64(output_memory.pinned_bytes),
            outputQueueBytes = output_memory === nothing ? Int64(0) : Int64(output_memory.queue_bytes),
            outputWriterBytes = output_memory === nothing ? Int64(0) : Int64(output_memory.writer_bytes),
        )
    end
    return (; deviceName = dev_name, totalVramBytes = total_vram, freeVramBytes = free_vram, cudaPoolUsedBytes = used_pool, buffers = mem)
end

@noinline function build_simulation_metadata_payload(
    @nospecialize(SimGeometry),
    @nospecialize(SimMetaData::SimulationMetaData),
    @nospecialize(SimConstants::SimulationConstants),
    @nospecialize(SimKernel::SPHKernelInstance),
    @nospecialize(SimParticles::StructArray),
    @nospecialize(SimViscosity),
    @nospecialize(SimDensityDiffusion),
    @nospecialize(SimTimeStepping);
    @nospecialize(configuration = nothing),
    @nospecialize(gpu_buffers = nothing),
    @nospecialize(output_memory = nothing),
    @nospecialize(damping = ()),
    @nospecialize(paraview_pressure_range = nothing),
    @nospecialize(initial_floating = nothing),
    floating_markers::Vector{Int} = Int[],
    output_vars::Vector{String} = String[],
    @nospecialize(measurement_writer = nothing),
    paused::Bool = false,
    viewer_config = nothing,
)
    D, T, SMode, KMode, BMode, LMode = typeof(SimMetaData).parameters
    n = length(SimParticles)
    sim_cell_edge = Float64(SimKernel.H) / Float64(SimMetaData.GPUCellSubdivision)

    # Compute initial bounds (ignoring non-finite & Frozen particles unless all are Frozen)
    # and type counts in a single pass
    pos = SimParticles.Position
    pt = SimParticles.Type
    a_min = MVector{3, Float64}(Inf, Inf, D == 3 ? Inf : 0.0)
    a_max = MVector{3, Float64}(-Inf, -Inf, D == 3 ? -Inf : 0.0)
    f_min = MVector{3, Float64}(Inf, Inf, D == 3 ? Inf : 0.0)
    f_max = MVector{3, Float64}(-Inf, -Inf, D == 3 ? -Inf : 0.0)
    has_active = false
    has_frozen = false
    n_fluid = 0; n_fixed = 0; n_moving = 0; n_floating = 0; n_frozen = 0
    @inbounds for i in eachindex(pos)
        ti = pt[i]
        if ti == Fluid
            n_fluid += 1
        elseif ti == Fixed
            n_fixed += 1
        elseif ti == Moving
            n_moving += 1
        elseif ti == Floating
            n_floating += 1
        elseif ti == Frozen
            n_frozen += 1
        end
        p = pos[i]
        x = Float64(p[1]); y = Float64(p[2]); z = D == 3 ? Float64(p[3]) : 0.0
        (isfinite(x) && isfinite(y) && isfinite(z)) || continue
        if ti != Frozen
            has_active = true
            x < a_min[1] && (a_min[1] = x); x > a_max[1] && (a_max[1] = x)
            y < a_min[2] && (a_min[2] = y); y > a_max[2] && (a_max[2] = y)
            if D == 3
                z < a_min[3] && (a_min[3] = z); z > a_max[3] && (a_max[3] = z)
            end
        else
            has_frozen = true
            x < f_min[1] && (f_min[1] = x); x > f_max[1] && (f_max[1] = x)
            y < f_min[2] && (f_min[2] = y); y > f_max[2] && (f_max[2] = y)
            if D == 3
                z < f_min[3] && (f_min[3] = z); z > f_max[3] && (f_max[3] = z)
            end
        end
    end
    bmin, bmax = if has_active
        (collect(a_min), collect(a_max))
    elseif has_frozen
        (collect(f_min), collect(f_max))
    else
        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    end

    type_counts = (;
        Fluid = n_fluid,
        Fixed = n_fixed,
        Moving = n_moving,
        Floating = n_floating,
        Frozen = n_frozen,
    )

    geoms = Any[]
    for g in SimGeometry
        push!(geoms, (;
            groupMarker = Int(g.GroupMarker),
            type = Int(UInt8(g.Type)),
            typeName = string(g.Type),
            count = length(g.Particles),
            source = isempty(g.CSVFile) ? "generated" : basename(g.CSVFile),
            hasMotion = g.Motion !== nothing,
            isFloating = g.Floating !== nothing,
        ))
    end

    eff = configuration === nothing ? nothing : get(configuration, :effective, nothing)
    gpu_cfg = (;
        cellSubdivision = Int(SimMetaData.GPUCellSubdivision),
        xCellSubdivision = Int(SimMetaData.GPUXCellSubdivision),
        useGraph = Bool(SimMetaData.GPUUseGraph),
        asyncOutput = Bool(SimMetaData.GPUAsyncOutput),
        partitionedCellList = eff === nothing ? Bool(SimMetaData.GPUPartitionedCellList) : Bool(get(eff, :partitioned_cell_list, SimMetaData.GPUPartitionedCellList)),
        packVelRho = eff === nothing ? Bool(SimMetaData.GPUPackVelRho) : Bool(get(eff, :pack_vel_rho, SimMetaData.GPUPackVelRho)),
        packVelRhoP = eff === nothing ? Bool(SimMetaData.GPUPackVelRhoP) : Bool(get(eff, :pack_vel_rho_p, SimMetaData.GPUPackVelRhoP)),
        packPosition = eff === nothing ? Bool(SimMetaData.GPUPackPosition) : Bool(get(eff, :pack_position, SimMetaData.GPUPackPosition)),
        originShift = eff === nothing ? Bool(SimMetaData.GPUOriginShift) : Bool(get(eff, :origin_shift, SimMetaData.GPUOriginShift)),
        doublePosition = Bool(SimMetaData.GPUDoublePosition),
        sparseGrid = eff === nothing ? Bool(SimMetaData.GPUSparseGrid) : Bool(get(eff, :sparse_grid, SimMetaData.GPUSparseGrid)),
        sphericalRowClip = eff === nothing ? Bool(SimMetaData.GPUSphericalRowClip) : Bool(get(eff, :spherical_row_clip, SimMetaData.GPUSphericalRowClip)),
        fusePredictor = eff === nothing ? Bool(SimMetaData.GPUFusePredictor) : Bool(get(eff, :fuse_predictor, SimMetaData.GPUFusePredictor)),
        fuseCorrector = eff === nothing ? Bool(SimMetaData.GPUFuseCorrector) : Bool(get(eff, :fuse_corrector, SimMetaData.GPUFuseCorrector)),
        symmetricInteractions = eff === nothing ? Bool(SimMetaData.GPUSymmetricInteractions) : Bool(get(eff, :symmetric_interactions, SimMetaData.GPUSymmetricInteractions)),
        radialInteractions = eff === nothing ? Bool(SimMetaData.GPURadialInteractions) : Bool(get(eff, :radial_interactions, SimMetaData.GPURadialInteractions)),
        fastMath = Bool(SimMetaData.GPUInteractionFastMath),
        compactBuffers = Bool(SimMetaData.GPUCompactBuffers),
        fixedGrid = Bool(SimMetaData.GPUFixedGrid),
        lanesPerParticle = eff === nothing ? Int(SimMetaData.GPULanesPerParticle) : Int(get(eff, :lanes_per_particle, SimMetaData.GPULanesPerParticle)),
        interactionThreads = Int(SimMetaData.GPUInteractionThreads),
        maxStepsPerSync = Int(SimMetaData.GPUMaxStepsPerSync),
        clipTimeStepToOutput = Bool(SimMetaData.GPUClipTimeStepToOutput),
        tensileInstabilityControl = Bool(SimMetaData.GPUTensileInstabilityControl),
    )

    out_schedule = SimMetaData.OutputTimes isa AbstractVector ?
        "$(length(SimMetaData.OutputTimes)) custom times" :
        "every $(SimMetaData.OutputTimes) s"
    meas_cfg = _serialize_measurements_config(measurement_writer)

    return (;
        type = "sim_init",
        paused = paused,
        simulationName = SimMetaData.SimulationName,
        saveLocation = SimMetaData.SaveLocation,
        dimensions = D,
        floatType = string(T),
        positionFloatType = string(position_float_type(SimMetaData)),
        hostPositionFloatType = string(host_position_float_type(SimMetaData)),
        initialTime = Float64(SimMetaData.TotalTime),
        simulationTime = Float64(SimMetaData.SimulationTime),
        outputSchedule = out_schedule,
        particleCount = n,
        constants = (;
            dx = Float64(SimConstants.dx),
            h = Float64(SimKernel.h),
            H = Float64(SimKernel.H),
            k = Float64(SimKernel.k),
            alphaD = Float64(SimKernel.αD),
            eta2 = Float64(SimKernel.η²),
            kernelType = string(nameof(typeof(SimKernel.kernel))),
            rho0 = Float64(SimConstants.ρ₀),
            c0 = Float64(SimConstants.c₀),
            gamma = Float64(SimConstants.γ),
            g = Float64(SimConstants.g),
            CFL = Float64(SimConstants.CFL),
            m0 = Float64(SimConstants.m₀),
            deltaPhi = Float64(SimConstants.δᵩ),
            backgroundPressure = Float64(SimConstants.BackgroundPressure),
        ),
        models = (;
            kernel = string(typeof(SimKernel.kernel)),
            viscosity = string(SimViscosity),
            densityDiffusion = string(SimDensityDiffusion),
            timeStepping = string(typeof(SimTimeStepping)),
            boundaryMode = string(BMode),
            clonedPressureBoundary = BMode <: ClonedPressureBoundary,
            shiftingMode = string(SMode),
            kernelOutputMode = string(KMode),
            logMode = string(LMode),
            variableResolution = SimMetaData.VariableResolution !== nothing,
        ),
        gpuConfig = gpu_cfg,
        gpuInfo = _device_info_snapshot(gpu_buffers, output_memory),
        geometries = geoms,
        typeCounts = type_counts,
        initialBounds = (; min = bmin, max = bmax),
        pressureRange = paraview_pressure_range === nothing ? nothing : [Float64(paraview_pressure_range[1]), Float64(paraview_pressure_range[2])],
        outputVariables = output_vars,
        hasFloating = initial_floating !== nothing,
        floatingMarkers = floating_markers,
        exportGridCells = Bool(SimMetaData.ExportGridCells),
        cellEdge = sim_cell_edge,
        periodicity = _serialize_periodicity(SimMetaData.Periodicity, D),
        dampingZones = _serialize_damping(damping, D),
        measurements = meas_cfg,
        viewerConfig = viewer_config === nothing ? (; maxFps = 60.0, maxParticles = 0) : viewer_config,
    )
end

@noinline function build_simulation_metadata_json(
    @nospecialize(SimGeometry),
    @nospecialize(SimMetaData::SimulationMetaData),
    @nospecialize(SimConstants::SimulationConstants),
    @nospecialize(SimKernel::SPHKernelInstance),
    @nospecialize(SimParticles::StructArray),
    @nospecialize(SimViscosity),
    @nospecialize(SimDensityDiffusion),
    @nospecialize(SimTimeStepping);
    kwargs...,
)::String
    payload = build_simulation_metadata_payload(
        SimGeometry, SimMetaData, SimConstants, SimKernel, SimParticles,
        SimViscosity, SimDensityDiffusion, SimTimeStepping;
        kwargs...,
    )
    return to_json(payload)
end

# ------------------------------------------------------------------------------
# Simulation lifecycle hooks (called by SPHCellList / VR drivers)
# ------------------------------------------------------------------------------
@noinline function begin_simulation!(
    v::LiveViewer,
    @nospecialize(SimGeometry),
    @nospecialize(SimMetaData::SimulationMetaData),
    @nospecialize(SimConstants::SimulationConstants),
    @nospecialize(SimKernel::SPHKernelInstance),
    @nospecialize(SimParticles::StructArray),
    @nospecialize(SimViscosity),
    @nospecialize(SimDensityDiffusion),
    @nospecialize(SimTimeStepping);
    @nospecialize(configuration = nothing),
    @nospecialize(gpu_buffers = nothing),
    @nospecialize(output_memory = nothing),
    @nospecialize(damping = ()),
    @nospecialize(paraview_pressure_range = nothing),
    @nospecialize(initial_floating = nothing),
    floating_markers::Vector{Int} = Int[],
    output_vars::Vector{String} = String[],
    @nospecialize(measurement_writer = nothing),
)
    v.running[] || start_live_viewer!(v)

    D, T, SMode, KMode, BMode, LMode = typeof(SimMetaData).parameters
    n = length(SimParticles)
    v.sim_dimensions = D
    v.cloned_pressure_boundary = BMode <: ClonedPressureBoundary
    v.sim_cell_edge = Float32(Float64(SimKernel.H) / Float64(SimMetaData.GPUCellSubdivision))
    v.sim_initial_time = Float64(SimMetaData.TotalTime)
    v.sim_end_time = Float64(SimMetaData.SimulationTime)
    v.sim_particle_count = n
    v.sim_start_ns = time_ns()
    v.last_step_iteration = Int(SimMetaData.Iteration)
    v.last_step_wall_ns = v.sim_start_ns
    v.last_frame_ns[] = UInt64(0)
    v.last_telemetry_ns[] = UInt64(0)
    clear_retained_frames!(v)
    v.last_sim_context = (;
        SimGeometry,
        SimMetaData,
        SimConstants,
        SimKernel,
        SimViscosity,
        SimDensityDiffusion,
        SimTimeStepping,
    )

    # Pre-allocate triple-buffer slots for zero per-frame allocations during the run
    base_bytes = SPHV_HEADER_BYTES + n * sizeof(LiveParticleRecord) +
        (hasproperty(SimParticles, :Pressure) ? n * sizeof(Float32) : 0)
    lock(v.consumer_lock) do
        v.latest_ws_frame = nothing
        for s in v.slots
            _ensure_slot_capacity!(s, base_bytes)
        end
    end

    init_payload = build_simulation_metadata_payload(
        SimGeometry, SimMetaData, SimConstants, SimKernel, SimParticles,
        SimViscosity, SimDensityDiffusion, SimTimeStepping;
        configuration,
        gpu_buffers,
        output_memory,
        damping,
        paraview_pressure_range,
        initial_floating,
        floating_markers,
        output_vars,
        measurement_writer,
        paused = v.sim_paused[],
        viewer_config = (;
            maxFps = v.default_max_fps,
            maxParticles = v.default_max_particles,
            retainFrames = v.retain_frames[],
            retainMaxBytes = v.retain_max_bytes,
        ),
    )
    run_id = string(time_ns())
    init_json = to_json(merge(init_payload, (; runId = run_id)))

    lock(v.msg_lock) do
        v.sim_run_id = run_id
        # A standalone solver run supersedes the previous builder case.
        haskey(task_local_storage(), :sph_builder_cancel) || (v.builder_setup_json = nothing)
        # Share the builder token so either control can wake the same paused run.
        v.sim_cancel = get(task_local_storage(), :sph_builder_cancel, Threads.Atomic{Bool}(false))
        v.sim_status = v.sim_paused[] ? "paused" : "running"
        v.cached_init_json = init_json
        v.cached_telemetry_json = nothing
        v.cached_end_json = nothing
        v.pending_telemetry = nothing
        _reset_measurement_history_unlocked!(v, init_payload.measurements)
        push!(v.pending_text_msgs, init_json)
    end
    _wake_broadcaster!(v)

    # Publish initial frame (t = initialTime) so clients immediately see geometry
    publish_host_frame!(
        v, SimParticles;
        frame_index = 1,
        iteration = Int(SimMetaData.Iteration),
        sim_time = Float64(SimMetaData.TotalTime),
        dt = Float64(SimMetaData.CurrentTimeStep),
        wall_time = 0.0,
        flags = FRAME_FLAG_INITIAL,
        force = true,
    )
    return nothing
end

@inline function _find_field_idx(fields::AbstractVector{Symbol}, sym::Symbol)::Int
    @inbounds for i in eachindex(fields)
        fields[i] === sym && return i
    end
    return 0
end

# Zero-blocking, zero-allocation hot-path tap called from `_run_collector_task!`
# (or `_run_write_frame!` when `!GPUAsyncOutput`).
function _pack_acceleration_typed!(
    buf::Vector{UInt8},
    byte_offset::Int,
    accelerations::AbstractVector,
    stride::Int,
    out_n::Int,
)
    out_n <= 0 && return nothing
    GC.@preserve buf begin
        dst = Ptr{Float32}(pointer(buf, byte_offset))
        idx = 1
        @inbounds for out_i in 1:out_n
            a = accelerations[idx]
            ax = Float32(a[1])
            ay = length(a) >= 2 ? Float32(a[2]) : 0.0f0
            az = length(a) >= 3 ? Float32(a[3]) : 0.0f0
            amag = sqrt(ax * ax + ay * ay + az * az)
            unsafe_store!(dst, htol(isfinite(amag) ? amag : 0.0f0), out_i)
            idx += stride
        end
    end
    return nothing
end

function _pack_pressure_typed!(
    buf::Vector{UInt8},
    byte_offset::Int,
    pressures::AbstractVector,
    stride::Int,
    out_n::Int,
)
    out_n <= 0 && return nothing
    GC.@preserve buf begin
        dst = Ptr{Float32}(pointer(buf, byte_offset))
        idx = 1
        @inbounds for out_i in 1:out_n
            p = Float32(pressures[idx])
            unsafe_store!(dst, htol(isfinite(p) ? p : 0.0f0), out_i)
            idx += stride
        end
    end
    return nothing
end

@noinline function publish_download_frame!(
    v::LiveViewer,
    @nospecialize(dl),
    frame_index::Int,
    sim_time::Float64,
    dt::Float64,
    wall_time::Float64,
    iteration::Int;
    export_scale = nothing,
    force::Bool = false,
)
    v.running[] || return nothing

    # Fast-path exit: literally ONE atomic load when no active browser client and retention is off!
    want_retain = v.retain_frames[] && !v.retained_truncated
    should_broadcast = force
    if !force
        if v.active_client_count[] > 0
            now_ns = time_ns()
            prev_ns = v.last_frame_ns[]
            if prev_ns != 0 && (now_ns - prev_ns) < v.effective_min_interval_ns[]
                want_retain || Threads.atomic_add!(v.frames_dropped, 1)
            else
                v.last_frame_ns[] = now_ns
                should_broadcast = true
            end
        end
        (should_broadcast || want_retain) || return nothing
    end

    fields = dl.fields::Vector{Symbol}
    buffers = dl.buffers::AbstractVector
    pos_idx = _find_field_idx(fields, :Position)
    pos_idx > 0 || return nothing
    positions = buffers[pos_idx]
    total_n = length(positions)

    vel_idx = _find_field_idx(fields, :Velocity)
    rho_idx = _find_field_idx(fields, :Density)
    typ_idx = _find_field_idx(fields, :Type)
    grp_idx = _find_field_idx(fields, :GroupMarker)
    acc_idx = _find_field_idx(fields, :Acceleration)
    prs_idx = _find_field_idx(fields, :Pressure)
    fs_idx  = _find_field_idx(fields, :FreeSurface)

    velocities    = vel_idx > 0 ? buffers[vel_idx] : nothing
    densities     = rho_idx > 0 ? buffers[rho_idx] : nothing
    types         = typ_idx > 0 ? buffers[typ_idx] : nothing
    groups        = grp_idx > 0 ? buffers[grp_idx] : nothing
    accelerations = (acc_idx > 0 && length(buffers[acc_idx]) >= total_n) ? buffers[acc_idx] : nothing
    pressures     = (prs_idx > 0 && length(buffers[prs_idx]) >= total_n) ? buffers[prs_idx] : nothing
    free_surface  = (fs_idx > 0 && length(buffers[fs_idx]) >= total_n) ? buffers[fs_idx] : nothing

    max_p = v.effective_max_particles[]
    stride = (max_p > 0 && total_n > max_p) ? cld(total_n, max_p) : 1
    out_n = total_n == 0 ? 0 : cld(total_n, stride)

    # Optional occupied grid cells (only computed & packed if a client requested grid!)
    D = v.sim_dimensions
    grid_cells = nothing
    if v.grid_client_count[] > 0
        inv_cell_scale = export_scale !== nothing ? export_scale : (v.sim_cell_edge > 0.0f0 ? 1.0 / Float64(v.sim_cell_edge) : nothing)
        if D == 2
            scratch = v.grid_scratch_2d
            if dl.grid_due && dl.grid_gpu_used && gpu_occupied_cells_valid(dl.grid_header, dl.grid_linear)
                grid_cells = decode_occupied_cells!(scratch, dl.grid_linear, Int(dl.grid_header[1]),
                    dl.grid_box_origin, dl.grid_box_dims)
            elseif dl.grid_due && !isempty(dl.grid_fallback)
                grid_cells = dl.grid_fallback
            elseif inv_cell_scale !== nothing
                grid_cells = occupied_cells_host(positions, inv_cell_scale, scratch, v.grid_seen_2d; origin = dl.origin)
            end
        elseif D == 3
            scratch = v.grid_scratch_3d
            if dl.grid_due && dl.grid_gpu_used && gpu_occupied_cells_valid(dl.grid_header, dl.grid_linear)
                grid_cells = decode_occupied_cells!(scratch, dl.grid_linear, Int(dl.grid_header[1]),
                    dl.grid_box_origin, dl.grid_box_dims)
            elseif dl.grid_due && !isempty(dl.grid_fallback)
                grid_cells = dl.grid_fallback
            elseif inv_cell_scale !== nothing
                grid_cells = occupied_cells_host(positions, inv_cell_scale, scratch, v.grid_seen_3d; origin = dl.origin)
            end
        end
    end

    est_grid_count = grid_cells === nothing ? 0 : min(length(grid_cells), MAX_GRID_CELLS_LIVE)
    acc_bytes = accelerations !== nothing ? out_n * sizeof(Float32) : 0
    prs_bytes = pressures !== nothing ? out_n * sizeof(Float32) : 0
    payload_bytes = SPHV_HEADER_BYTES + out_n * sizeof(LiveParticleRecord) + est_grid_count * sizeof(LiveGridCellRecord) + acc_bytes + prs_bytes
    slot = v.slots[v.producer_idx]
    buf = _ensure_slot_capacity!(slot, payload_bytes)

    bmin, bmax, max_speed = _pack_particles_typed!(
        buf, positions, velocities, densities, types, groups, dl.origin, stride, out_n, free_surface,
    )

    grid_n = 0
    if grid_cells !== nothing && !isempty(grid_cells)
        grid_offset = WS_MAX_HEADER_BYTES + SPHV_HEADER_BYTES + out_n * sizeof(LiveParticleRecord) + 1
        grid_n = _pack_grid_cells_typed!(buf, grid_offset, grid_cells, v.sim_cell_edge, MAX_GRID_CELLS_LIVE)
    end
    if accelerations !== nothing
        acc_offset = WS_MAX_HEADER_BYTES + SPHV_HEADER_BYTES + out_n * sizeof(LiveParticleRecord) + grid_n * sizeof(LiveGridCellRecord) + 1
        _pack_acceleration_typed!(buf, acc_offset, accelerations, stride, out_n)
    end
    if pressures !== nothing
        prs_offset = WS_MAX_HEADER_BYTES + SPHV_HEADER_BYTES + out_n * sizeof(LiveParticleRecord) + grid_n * sizeof(LiveGridCellRecord) + acc_bytes + 1
        _pack_pressure_typed!(buf, prs_offset, pressures, stride, out_n)
    end
    actual_payload_bytes = SPHV_HEADER_BYTES + out_n * sizeof(LiveParticleRecord) + grid_n * sizeof(LiveGridCellRecord) + acc_bytes + prs_bytes

    field_mask = UInt32(0)
    velocities !== nothing    && (field_mask |= FIELD_VELOCITY)
    densities  !== nothing    && (field_mask |= FIELD_DENSITY)
    types      !== nothing    && (field_mask |= FIELD_TYPE)
    groups     !== nothing    && (field_mask |= FIELD_GROUP_MARKER)
    grid_n > 0                && (field_mask |= FIELD_GRID_CELLS)
    v.cloned_pressure_boundary && (field_mask |= FIELD_CLONED_WALL_P)
    accelerations !== nothing && (field_mask |= FIELD_ACCELERATION)
    pressures  !== nothing    && (field_mask |= FIELD_DIRECT_PRESSURE)
    free_surface !== nothing  && (field_mask |= FIELD_FREE_SURFACE)

    _pack_header!(
        buf, D, frame_index, iteration, out_n, total_n, stride, field_mask,
        sim_time, dt, wall_time, grid_n, v.sim_cell_edge, bmin, bmax, max_speed, UInt32(0),
    )
    _finalize_ws_binary_frame!(slot, actual_payload_bytes)
    slot.frame_index = frame_index
    slot.sim_time = sim_time
    slot.particle_count = out_n
    slot.grid_cell_count = grid_n
    slot.flags = UInt32(0)

    want_retain && _retain_slot_payload!(v, slot, actual_payload_bytes)
    should_broadcast && _commit_producer_slot!(v)
    return nothing
end

# Publish from a host StructArray (`SimParticles`): used for t=0, final state,
# and variable-resolution frames.
@noinline function publish_host_frame!(
    v::LiveViewer,
    @nospecialize(SimParticles::StructArray);
    frame_index::Int,
    iteration::Int,
    sim_time::Float64,
    dt::Float64,
    wall_time::Float64,
    flags::UInt32 = UInt32(0),
    grid_cells = nothing,
    force::Bool = false,
)
    v.running[] || return nothing
    want_retain = v.retain_frames[] && !v.retained_truncated
    should_broadcast = force
    if !force
        if v.active_client_count[] > 0
            now_ns = time_ns()
            prev_ns = v.last_frame_ns[]
            if prev_ns != 0 && (now_ns - prev_ns) < v.effective_min_interval_ns[]
                want_retain || Threads.atomic_add!(v.frames_dropped, 1)
            else
                v.last_frame_ns[] = now_ns
                should_broadcast = true
            end
        end
        (should_broadcast || want_retain) || return nothing
    end

    positions = SimParticles.Position
    D = length(eltype(positions))
    total_n = length(positions)
    v.sim_particle_count = total_n
    velocities    = hasproperty(SimParticles, :Velocity) ? SimParticles.Velocity : nothing
    densities     = hasproperty(SimParticles, :Density) ? SimParticles.Density : nothing
    types         = hasproperty(SimParticles, :Type) ? SimParticles.Type : nothing
    groups        = hasproperty(SimParticles, :GroupMarker) ? SimParticles.GroupMarker : nothing
    accelerations = (hasproperty(SimParticles, :Acceleration) && length(SimParticles.Acceleration) >= total_n) ? SimParticles.Acceleration : nothing
    pressures     = (hasproperty(SimParticles, :Pressure) && length(SimParticles.Pressure) >= total_n) ? SimParticles.Pressure : nothing
    free_surface  = (hasproperty(SimParticles, :FreeSurface) && length(SimParticles.FreeSurface) >= total_n) ? SimParticles.FreeSurface : nothing

    max_p = v.effective_max_particles[]
    stride = (max_p > 0 && total_n > max_p) ? cld(total_n, max_p) : 1
    out_n = total_n == 0 ? 0 : cld(total_n, stride)

    if grid_cells === nothing && v.grid_client_count[] > 0 && v.sim_cell_edge > 0.0f0
        inv_cell_scale = 1.0 / Float64(v.sim_cell_edge)
        if D == 2
            grid_cells = occupied_cells_host(positions, inv_cell_scale, v.grid_scratch_2d, v.grid_seen_2d)
        elseif D == 3
            grid_cells = occupied_cells_host(positions, inv_cell_scale, v.grid_scratch_3d, v.grid_seen_3d)
        end
    end

    use_grid = grid_cells !== nothing && !isempty(grid_cells) && (force || v.grid_client_count[] > 0)
    est_grid_count = use_grid ? min(length(grid_cells), MAX_GRID_CELLS_LIVE) : 0
    acc_bytes = accelerations !== nothing ? out_n * sizeof(Float32) : 0
    prs_bytes = pressures !== nothing ? out_n * sizeof(Float32) : 0
    payload_bytes = SPHV_HEADER_BYTES + out_n * sizeof(LiveParticleRecord) + est_grid_count * sizeof(LiveGridCellRecord) + acc_bytes + prs_bytes
    slot = v.slots[v.producer_idx]
    buf = _ensure_slot_capacity!(slot, payload_bytes)

    zero_origin = zero(SVector{D, Float64})
    bmin, bmax, max_speed = _pack_particles_typed!(
        buf, positions, velocities, densities, types, groups, zero_origin, stride, out_n, free_surface,
    )

    grid_n = 0
    if use_grid
        grid_offset = WS_MAX_HEADER_BYTES + SPHV_HEADER_BYTES + out_n * sizeof(LiveParticleRecord) + 1
        grid_n = _pack_grid_cells_typed!(buf, grid_offset, grid_cells, v.sim_cell_edge, MAX_GRID_CELLS_LIVE)
    end
    if accelerations !== nothing
        acc_offset = WS_MAX_HEADER_BYTES + SPHV_HEADER_BYTES + out_n * sizeof(LiveParticleRecord) + grid_n * sizeof(LiveGridCellRecord) + 1
        _pack_acceleration_typed!(buf, acc_offset, accelerations, stride, out_n)
    end
    if pressures !== nothing
        prs_offset = WS_MAX_HEADER_BYTES + SPHV_HEADER_BYTES + out_n * sizeof(LiveParticleRecord) + grid_n * sizeof(LiveGridCellRecord) + acc_bytes + 1
        _pack_pressure_typed!(buf, prs_offset, pressures, stride, out_n)
    end
    actual_payload_bytes = SPHV_HEADER_BYTES + out_n * sizeof(LiveParticleRecord) + grid_n * sizeof(LiveGridCellRecord) + acc_bytes + prs_bytes

    field_mask = UInt32(0)
    velocities !== nothing    && (field_mask |= FIELD_VELOCITY)
    densities  !== nothing    && (field_mask |= FIELD_DENSITY)
    types      !== nothing    && (field_mask |= FIELD_TYPE)
    groups     !== nothing    && (field_mask |= FIELD_GROUP_MARKER)
    grid_n > 0                && (field_mask |= FIELD_GRID_CELLS)
    v.cloned_pressure_boundary && (field_mask |= FIELD_CLONED_WALL_P)
    accelerations !== nothing && (field_mask |= FIELD_ACCELERATION)
    pressures  !== nothing    && (field_mask |= FIELD_DIRECT_PRESSURE)
    free_surface !== nothing  && (field_mask |= FIELD_FREE_SURFACE)

    _pack_header!(
        buf, D, frame_index, iteration, out_n, total_n, stride, field_mask,
        sim_time, dt, wall_time, grid_n, v.sim_cell_edge, bmin, bmax, max_speed, flags,
    )
    _finalize_ws_binary_frame!(slot, actual_payload_bytes)
    slot.frame_index = frame_index
    slot.sim_time = sim_time
    slot.particle_count = out_n
    slot.grid_cell_count = grid_n
    slot.flags = flags

    want_retain && _retain_slot_payload!(v, slot, actual_payload_bytes)
    should_broadcast && _commit_producer_slot!(v)
    return nothing
end

@noinline function publish_telemetry!(
    v::LiveViewer;
    frame::Int,
    iteration::Int,
    sim_time::Float64,
    dt::Float64,
    wall_time::Float64,
    cell_list_rebuilds::Int = 0,
    grid_dims = (),
    frozen_particles::Int = 0,
    readbacks::Int = 0,
    captured_graphs::Int = 0,
    execution_path::Symbol = :unknown,
    floating_state = nothing,
    floating_markers::Vector{Int} = Int[],
    floating_masses = nothing,
    gravity_g::Float64 = 9.81,
    spring_forces = nothing,
    spring_torques = nothing,
    moving_forces = nothing,
    origin = nothing,
    force::Bool = false,
)
    v.running[] || return nothing
    if !force
        v.client_count[] > 0 || return nothing
        now_ns = time_ns()
        prev_ns = v.last_telemetry_ns[]
        # Throttle telemetry JSON to <= 25 Hz (40 ms)
        if prev_ns != 0 && (now_ns - prev_ns) < UInt64(40_000_000)
            return nothing
        end
        v.last_telemetry_ns[] = now_ns
    end

    now_ns = time_ns()
    delta_steps = max(0, iteration - v.last_step_iteration)
    delta_wall = max(1e-9, (now_ns - v.last_step_wall_ns) / 1e9)
    v.last_step_iteration = iteration
    v.last_step_wall_ns = now_ns

    sim_span = max(0.0, v.sim_end_time - v.sim_initial_time)
    done_span = max(0.0, sim_time - v.sim_initial_time)
    progress = sim_span > 0.0 ? clamp(done_span / sim_span, 0.0, 1.0) : 1.0
    steps_per_sec = wall_time > 0.0 ? iteration / wall_time : 0.0
    inst_steps_per_sec = delta_steps > 0 ? delta_steps / delta_wall : steps_per_sec
    ms_per_step = iteration > 0 && wall_time > 0.0 ? 1e3 * wall_time / iteration : NaN
    mp_per_sec = wall_time > 0.0 && iteration > 0 ? (iteration * v.sim_particle_count / 1e6) / wall_time : NaN
    inst_mp_per_sec = delta_steps > 0 ? (delta_steps * v.sim_particle_count / 1e6) / delta_wall : mp_per_sec
    mean_dt = iteration > 0 ? done_span / iteration : dt
    eta = (progress > 1e-4 && progress < 1.0 && wall_time > 0.0) ? wall_time * (1.0 - progress) / progress : 0.0

    telem = (;
        type = "telemetry",
        frame = frame,
        iteration = iteration,
        time = sim_time,
        dt = dt,
        meanDt = mean_dt,
        progress = progress,
        wallTime = wall_time,
        etaSeconds = eta,
        stepsPerSec = inst_steps_per_sec,
        avgStepsPerSec = steps_per_sec,
        msPerStep = ms_per_step,
        mparticleStepsPerSec = inst_mp_per_sec,
        avgMparticleStepsPerSec = mp_per_sec,
        cellListRebuilds = cell_list_rebuilds,
        gridDims = _serialize_grid_dims(grid_dims),
        frozenParticles = frozen_particles,
        readbacks = readbacks,
        capturedGraphs = captured_graphs,
        executionPath = string(execution_path),
        droppedFrames = v.frames_dropped[],
        publishedFrames = v.frames_published[],
        floating = _serialize_floating_state(
            floating_state, floating_markers, v.sim_dimensions, origin;
            masses = floating_masses, gravity_g = gravity_g,
            spring_forces = spring_forces, spring_torques = spring_torques,
        ),
        moving = moving_forces,
    )
    telem_json = to_json(telem)
    lock(v.msg_lock) do
        v.cached_telemetry_json = telem_json
        v.pending_telemetry = telem_json
    end
    _wake_broadcaster!(v)
    return nothing
end

@noinline function end_simulation!(
    v::LiveViewer,
    status::String,
    @nospecialize(SimParticles::StructArray),
    @nospecialize(performance),
    @nospecialize(diagnostics),
    @nospecialize(configuration),
    @nospecialize(gpu_buffers),
    @nospecialize(output_memory);
    final_time::Float64 = 0.0,
    final_iteration::Int = 0,
    final_dt::Float64 = 0.0,
    final_frame::Int = 1,
)
    v.running[] || return nothing

    # Always publish final frame (force = true) so browser ends on exact final state
    if status != "failed"
        publish_host_frame!(
            v, SimParticles;
            frame_index = final_frame,
            iteration = final_iteration,
            sim_time = final_time,
            dt = final_dt,
            wall_time = Float64(performance.wall_time_seconds),
            flags = FRAME_FLAG_FINAL,
            force = true,
        )
    end

    exec_info = configuration === nothing ? nothing : get(configuration, :execution, nothing)
    end_payload = (;
        type = "sim_end",
        status = status,
        performance = (;
            steps = Int(performance.steps),
            simulatedTime = Float64(performance.simulated_time),
            wallTimeSeconds = Float64(performance.wall_time_seconds),
            meanTimestep = Float64(performance.mean_timestep),
            millisecondsPerStep = Float64(performance.milliseconds_per_step),
            mparticleStepsPerSecond = Float64(performance.mparticle_steps_per_second),
            outputWriteSeconds = Float64(performance.output_write_seconds),
        ),
        diagnostics = (;
            particleCount = Int(diagnostics.particle_count),
            outputFrames = Int(diagnostics.output_frames),
            cellListRebuilds = Int(diagnostics.cell_list_rebuilds),
            gridDims = _serialize_grid_dims(diagnostics.grid_dims),
            frozenParticles = Int(diagnostics.frozen_particles),
            stepStateReadbacks = Int(diagnostics.step_state_readbacks),
            capturedGraphs = Int(diagnostics.captured_graphs),
        ),
        execution = exec_info === nothing ? nothing : (;
            path = string(get(exec_info, :path, :unknown)),
            graphBatches = Int(get(exec_info, :graph_batches, 0)),
            directBatches = Int(get(exec_info, :direct_batches, 0)),
        ),
        gpuInfo = _device_info_snapshot(gpu_buffers, output_memory; query_vram = true),
        viewerStats = (;
            framesPublished = v.frames_published[],
            framesBroadcast = v.frames_broadcast[],
            framesDropped = v.frames_dropped[],
        ),
        retainedFrames = _retained_frames_summary(v),
    )
    end_json = to_json(end_payload)
    v.sim_paused[] = false
    lock(v.pause_cond) do
        notify(v.pause_cond; all = true)
    end
    lock(v.msg_lock) do
        v.sim_status = status
        v.cached_end_json = end_json
        push!(v.pending_text_msgs, end_json)
    end
    _wake_broadcaster!(v)

    if !v.keep_alive
        # Allow a tiny grace period for the broadcaster to flush sim_end to active clients
        if v.client_count[] > 0
            sleep(0.05)
        end
        stop_live_viewer!(v)
    end
    return nothing
end

include("LiveViewerVTKHDF.jl")
include("LiveViewerCaseBuilder.jl")

"""
    launch_case_builder(; host = "127.0.0.1", port = 8088, open_browser = true,
                          keep_alive = true, title = "SPHExampleGPU Case Builder",
                          kwargs...) -> LiveViewer

Start the `LiveViewer` server and open the interactive browser-based Case
Builder GUI (`/builder.html`) for drawing SPH geometries on a grid, inspecting
exact particle discretization, configuring simulation parameters, exporting
runnable `.jl` scripts, and launching simulations live into the WebGPU viewer.
"""
function launch_case_builder(;
    host::AbstractString = "127.0.0.1",
    port::Integer = 8088,
    open_browser::Bool = true,
    keep_alive::Bool = true,
    title::AbstractString = "SPHExampleGPU Case Builder",
    kwargs...,
)::LiveViewer
    return LiveViewer(;
        host = host,
        port = port,
        open_browser = open_browser,
        keep_alive = keep_alive,
        auto_start = true,
        open_path = "/builder.html",
        title = title,
        kwargs...,
    )
end

end # module LiveViewerModule
