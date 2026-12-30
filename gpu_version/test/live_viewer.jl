using Test
using Sockets
using SHA
using Base64
using HDF5
using StaticArrays
using StructArrays
using CUDA
using SPHExampleGPU

function _http_request(host::String, port::Int, method::String, path::String;
                       body::Union{Vector{UInt8}, String} = UInt8[],
                       content_type::Union{Nothing, String} = nothing,
                       extra_headers::Vector{Pair{String, String}} = Pair{String, String}[])
    payload = body isa String ? Vector{UInt8}(codeunits(body)) : body
    sock = connect(host, port)
    try
        hdrs = "$(method) $(path) HTTP/1.1\r\n" *
               "Host: $(host):$(port)\r\n" *
               "Connection: close\r\n"
        if content_type !== nothing
            hdrs *= "Content-Type: $(content_type)\r\n"
        end
        if method in ("POST", "PUT", "PATCH") || !isempty(payload)
            hdrs *= "Content-Length: $(length(payload))\r\n"
        end
        for (k, val) in extra_headers
            hdrs *= "$(k): $(val)\r\n"
        end
        hdrs *= "\r\n"
        write(sock, hdrs)
        isempty(payload) || write(sock, payload)
        raw = read(sock)
        str = String(copy(raw))
        sep = findfirst("\r\n\r\n", str)
        sep === nothing && error("Malformed HTTP response")
        head = str[1:first(sep)-1]
        resp_body = raw[last(sep)+1:end]
        lines = split(head, "\r\n")
        status_line = lines[1]
        headers = Dict{String, String}()
        for l in lines[2:end]
            idx = findfirst(':', l)
            idx === nothing && continue
            headers[lowercase(strip(l[1:idx-1]))] = strip(l[idx+1:end])
        end
        return (status = status_line, headers = headers, body = resp_body)
    finally
        close(sock)
    end
end

_http_get(host::String, port::Int, path::String) = _http_request(host, port, "GET", path)

function _ws_connect(host::String, port::Int, path::String = "/ws")
    sock = connect(host, port)
    key = base64encode(rand(UInt8, 16))
    req = "GET $(path) HTTP/1.1\r\n" *
          "Host: $(host):$(port)\r\n" *
          "Upgrade: websocket\r\n" *
          "Connection: Upgrade\r\n" *
          "Sec-WebSocket-Key: $(key)\r\n" *
          "Sec-WebSocket-Version: 13\r\n\r\n"
    write(sock, req)
    status = readline(sock)
    headers = Dict{String, String}()
    while true
        line = readline(sock)
        isempty(strip(line)) && break
        idx = findfirst(':', line)
        idx === nothing && continue
        headers[lowercase(strip(line[1:idx-1]))] = strip(line[idx+1:end])
    end
    expected_accept = base64encode(sha1(key * "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
    return (sock = sock, status = status, headers = headers, expected_accept = expected_accept)
end

function _ws_send_masked_text(sock::TCPSocket, text::String)
    payload = Vector{UInt8}(codeunits(text))
    n = length(payload)
    mask = UInt8[0x37, 0xfa, 0x21, 0x3d]
    buf = IOBuffer()
    write(buf, UInt8(0x81)) # FIN + text
    if n < 126
        write(buf, UInt8(0x80 | n))
    elseif n <= 0xffff
        write(buf, UInt8(0x80 | 126))
        write(buf, hton(UInt16(n)))
    else
        write(buf, UInt8(0x80 | 127))
        write(buf, hton(UInt64(n)))
    end
    write(buf, mask)
    masked = similar(payload)
    for i in 1:n
        masked[i] = payload[i] ⊻ mask[((i - 1) & 3) + 1]
    end
    write(buf, masked)
    write(sock, take!(buf))
    return nothing
end

function _read_exact_test(sock::TCPSocket, n::Int)
    out = Vector{UInt8}(undef, n)
    got = 0
    while got < n
        chunk = read(sock, n - got)
        isempty(chunk) && error("Unexpected EOF while reading WebSocket frame")
        copyto!(out, got + 1, chunk, 1, length(chunk))
        got += length(chunk)
    end
    return out
end

function _ws_read_frame(sock::TCPSocket)
    hdr = _read_exact_test(sock, 2)
    opcode = hdr[1] & 0x0f
    len7 = Int(hdr[2] & 0x7f)
    plen = if len7 < 126
        len7
    elseif len7 == 126
        b2 = _read_exact_test(sock, 2)
        (Int(b2[1]) << 8) | Int(b2[2])
    else
        b8 = _read_exact_test(sock, 8)
        v = UInt64(0)
        for k in 1:8
            v = (v << 8) | UInt64(b8[k])
        end
        Int(v)
    end
    payload = plen > 0 ? _read_exact_test(sock, plen) : UInt8[]
    return (opcode = opcode, payload = payload)
end

function _parse_sphv_header(payload::Vector{UInt8})
    @assert length(payload) >= 96
    io = IOBuffer(payload)
    magic = ltoh(read(io, UInt32))
    version = ltoh(read(io, UInt16))
    dims = ltoh(read(io, UInt16))
    frame_index = ltoh(read(io, UInt32))
    iteration = ltoh(read(io, UInt32))
    particle_count = ltoh(read(io, UInt32))
    total_particles = ltoh(read(io, UInt32))
    stride = ltoh(read(io, UInt32))
    field_mask = ltoh(read(io, UInt32))
    sim_time = ltoh(read(io, Float64))
    dt = ltoh(read(io, Float64))
    wall_time = ltoh(read(io, Float64))
    grid_cell_count = ltoh(read(io, UInt32))
    cell_edge = ltoh(read(io, Float32))
    bmin = (ltoh(read(io, Float32)), ltoh(read(io, Float32)), ltoh(read(io, Float32)))
    bmax = (ltoh(read(io, Float32)), ltoh(read(io, Float32)), ltoh(read(io, Float32)))
    max_speed = ltoh(read(io, Float32))
    flags = ltoh(read(io, UInt32))
    return (; magic, version, dims, frame_index, iteration, particle_count, total_particles,
              stride, field_mask, sim_time, dt, wall_time, grid_cell_count, cell_edge,
              bmin, bmax, max_speed, flags)
end

function _make_tiny_box_case(D::Int, save_dir::String; sim_time::Float64 = 0.04, output_times::Float64 = 0.01)
    T = Float32
    dx = T(0.02)
    consts = SimulationConstants{T}(D; dx = dx, c₀ = T(30.0), CFL = T(0.2))
    kernel = SPHKernelInstance{D, T}(WendlandC2(); dx = dx)
    offset = D == 2 ? SVector{2, Float64}(5.0, 2.0) : SVector{3, Float64}(5.0, 2.0, 1.0)

    if D == 2
        wall_pos = [SVector{2, Float64}(i * 0.02, -l * 0.02) + offset for l in 0:1 for i in 0:11]
        fluid_pos = [SVector{2, Float64}(i * 0.02, k * 0.02) + offset for k in 1:4 for i in 2:9]
    else
        wall_pos = [SVector{3, Float64}(i * 0.02, j * 0.02, -l * 0.02) + offset for l in 0:1 for j in 0:5 for i in 0:5]
        fluid_pos = [SVector{3, Float64}(i * 0.02, j * 0.02, k * 0.02) + offset for k in 1:3 for j in 1:4 for i in 1:4]
    end

    g_wall = SPHGeometry{D, T}(wall_pos; Density = consts.ρ₀, GroupMarker = 1, Type = Fixed)
    g_fluid = SPHGeometry{D, T}(fluid_pos; Density = consts.ρ₀, GroupMarker = 2, Type = Fluid)
    geom = [g_wall, g_fluid]

    meta = SimulationMetaData{D, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
        SimulationName = "LiveViewerTest_$(D)D",
        SaveLocation = save_dir,
        SimulationTime = sim_time,
        OutputTimes = output_times,
        VisualizeInParaview = false,
        ExportSingleVTKHDF = true,
        ExportGridCells = true,
        OpenLogFile = false,
        GPUOriginShift = true,
        GPUAsyncOutput = true,
        GPUDeterministicSort = true,
    )
    particles = AllocateDataStructures(geom, meta)
    logger = SimulationLogger(save_dir)
    return (; SimGeometry = geom, SimMetaData = meta, SimConstants = consts, SimKernel = kernel,
              SimLogger = logger, SimParticles = particles,
              SimViscosity = ArtificialViscosity(α = 0.05),
              SimDensityDiffusion = LinearDensityDiffusion(),
              SimTimeStepping = SymplecticTimeStepping())
end

@testset "LiveViewer WebGPU Server & GPU Streaming" begin
    @testset "HTTP static assets, status API & traversal protection" begin
        v = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
        try
            @test isopen(v)
            st = live_viewer_stats(v)
            @test st.running
            @test st.port > 0
            @test st.connected_clients == 0
            @test startswith(live_viewer_url(v), "http://127.0.0.1:$(st.port)/")

            r_html = _http_get("127.0.0.1", st.port, "/")
            @test occursin("200 OK", r_html.status)
            @test occursin("text/html", r_html.headers["content-type"])
            html_src = String(r_html.body)
            @test occursin("SPHExampleGPU", html_src)
            @test occursin("/help.html", html_src)

            r_help = _http_get("127.0.0.1", st.port, "/help.html")
            @test occursin("200 OK", r_help.status)
            @test occursin("text/html", r_help.headers["content-type"])
            help_src = String(r_help.body)
            @test occursin("Help &amp; FAQ", help_src)
            @test occursin("href=\"/\"", help_src)
            @test occursin("href=\"/builder.html\"", help_src)

            r_js = _http_get("127.0.0.1", st.port, "/app.js")
            @test occursin("200 OK", r_js.status)
            @test occursin("javascript", r_js.headers["content-type"])
            @test occursin("WebGPURenderer", String(r_js.body))

            r_wgsl = _http_get("127.0.0.1", st.port, "/shaders.wgsl")
            @test occursin("200 OK", r_wgsl.status)
            wgsl_src = String(r_wgsl.body)
            @test occursin("vs_particle", wgsl_src)
            @test occursin("fs_particle", wgsl_src)
            @test occursin("particlePressure", wgsl_src)
            @test occursin("directPressure", wgsl_src)
            @test !occursin("    meta: u32", wgsl_src)

            r_css = _http_get("127.0.0.1", st.port, "/styles.css")
            @test occursin("200 OK", r_css.status)
            @test occursin("text/css", r_css.headers["content-type"])

            r_api = _http_get("127.0.0.1", st.port, "/api/status")
            @test occursin("200 OK", r_api.status)
            @test occursin("application/json", r_api.headers["content-type"])
            @test occursin("\"running\":true", String(r_api.body))

            r_trav = _http_get("127.0.0.1", st.port, "/../Project.toml")
            @test occursin("403 Forbidden", r_trav.status)

            r_404 = _http_get("127.0.0.1", st.port, "/does_not_exist.xyz")
            @test occursin("404 Not Found", r_404.status)
        finally
            close(v)
        end
        @test !isopen(v)
    end

    @testset "Automatic port fallback when requested port is already in use" begin
        v1 = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
        v2 = nothing
        try
            occupied_port = live_viewer_stats(v1).port
            @test occupied_port > 0
            v2 = LiveViewer(; port = occupied_port, open_browser = false, keep_alive = true)
            @test isopen(v2)
            st2 = live_viewer_stats(v2)
            @test st2.port > 0
            @test st2.port != occupied_port
            @test startswith(live_viewer_url(v2), "http://127.0.0.1:$(st2.port)/")
            r_api = _http_get("127.0.0.1", st2.port, "/api/status")
            @test occursin("200 OK", r_api.status)
        finally
            v2 === nothing || close(v2)
            close(v1)
        end
    end

    @testset "WebSocket RFC 6455 handshake & control messages" begin
        v = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
        try
            port = live_viewer_stats(v).port
            ws = _ws_connect("127.0.0.1", port)
            try
                @test occursin("101 Switching Protocols", ws.status)
                @test ws.headers["sec-websocket-accept"] == ws.expected_accept

                f_hello = _ws_read_frame(ws.sock)
                @test f_hello.opcode == 0x01
                hello_str = String(f_hello.payload)
                @test occursin("\"type\":\"hello\"", hello_str)

                # Test masked ping -> pong JSON control message
                _ws_send_masked_text(ws.sock, "{\"type\":\"ping\",\"t\":123.5}")
                f_pong = _ws_read_frame(ws.sock)
                @test f_pong.opcode == 0x01
                @test occursin("\"type\":\"pong\"", String(f_pong.payload))

                # Test client config update (paused = true)
                _ws_send_masked_text(ws.sock, "{\"type\":\"config\",\"paused\":true,\"sendGrid\":true,\"maxFps\":15}")
                sleep(0.08)
                st = live_viewer_stats(v)
                @test st.connected_clients == 1
                @test st.active_clients == 0

                _ws_send_masked_text(ws.sock, "{\"type\":\"config\",\"paused\":false,\"sendGrid\":true,\"maxFps\":60}")
                sleep(0.08)
                @test live_viewer_stats(v).active_clients == 1
            finally
                close(ws.sock)
            end
        finally
            close(v)
        end
    end

    if CUDA.functional()
        @testset "2D GPU RunSimulation live streaming & exact state parity" begin
            dir_ref = mktempdir()
            dir_live = mktempdir()
            kw_ref = _make_tiny_box_case(2, dir_ref; sim_time = 0.04, output_times = 0.01)
            kw_live = _make_tiny_box_case(2, dir_live; sim_time = 0.04, output_times = 0.01)

            res_ref = RunSimulation(; kw_ref...)

            v = LiveViewer(; port = 0, open_browser = false, keep_alive = true, max_fps = 60.0)
            received_text = String[]
            received_bin = Vector{UInt8}[]
            try
                port = live_viewer_stats(v).port
                ws = _ws_connect("127.0.0.1", port)
                _ws_read_frame(ws.sock) # consume hello
                _ws_send_masked_text(ws.sock, "{\"type\":\"config\",\"paused\":false,\"sendGrid\":true,\"maxFps\":60}")
                sleep(0.05)

                reader = @async begin
                    while isopen(ws.sock)
                        fr = try
                            _ws_read_frame(ws.sock)
                        catch
                            break
                        end
                        if fr.opcode == 0x01
                            push!(received_text, String(fr.payload))
                        elseif fr.opcode == 0x02
                            push!(received_bin, fr.payload)
                        elseif fr.opcode == 0x08
                            break
                        end
                    end
                end

                res_live = RunSimulation(; kw_live..., SimLiveViewer = v)

                # Wait briefly for final frames & sim_end to arrive over localhost
                t0 = time()
                while !any(s -> occursin("\"type\":\"sim_end\"", s), received_text) && (time() - t0) < 3.0
                    sleep(0.02)
                end
                close(ws.sock)
                wait(reader)

                # Exact solver parity: LiveViewer must not alter simulation physics or counts
                @test res_live.performance.steps == res_ref.performance.steps
                @test res_live.diagnostics.cell_list_rebuilds == res_ref.diagnostics.cell_list_rebuilds
                @test res_live.diagnostics.particle_count == res_ref.diagnostics.particle_count
                ord_ref = sortperm(kw_ref.SimParticles.ID)
                ord_live = sortperm(kw_live.SimParticles.ID)
                @test kw_live.SimParticles.Position[ord_live] == kw_ref.SimParticles.Position[ord_ref]
                @test kw_live.SimParticles.Velocity[ord_live] == kw_ref.SimParticles.Velocity[ord_ref]
                @test kw_live.SimParticles.Density[ord_live] == kw_ref.SimParticles.Density[ord_ref]

                # Verify protocol messages received
                @test any(s -> occursin("\"type\":\"sim_init\"", s) && occursin("LiveViewerTest_2D", s), received_text)
                @test any(s -> occursin("\"type\":\"sim_end\"", s) && occursin("\"status\":\"completed\"", s), received_text)
                @test length(received_bin) >= 2

                # Inspect final binary SPHV frame
                final_hdr = _parse_sphv_header(last(received_bin))
                @test final_hdr.magic == 0x53504856
                @test final_hdr.version == 1
                @test final_hdr.dims == 2
                @test final_hdr.particle_count == length(kw_live.SimParticles)
                @test final_hdr.total_particles == length(kw_live.SimParticles)
                @test final_hdr.stride == 1
                @test (final_hdr.flags & UInt32(1)) != 0 # FRAME_FLAG_FINAL
                # Origin shift (+5, +2) must be unshifted back into world coordinates!
                @test final_hdr.bmin[1] >= 4.9f0
                @test final_hdr.bmin[2] >= 1.9f0
                @test (final_hdr.field_mask & SPHExampleGPU.LiveViewerModule.FIELD_DIRECT_PRESSURE) == 0
                acc_bytes = (final_hdr.field_mask & UInt32(64)) != 0 ? Int(final_hdr.particle_count) * 4 : 0
                @test length(last(received_bin)) == 96 + Int(final_hdr.particle_count) * 32 + Int(final_hdr.grid_cell_count) * 16 + acc_bytes
            finally
                close(v)
            end
        end

        @testset "3D GPU RunSimulation with GPUPackVelRho & late-joining browser client" begin
            dir = mktempdir()
            kw = _make_tiny_box_case(3, dir; sim_time = 0.03, output_times = 0.01)
            v = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
            try
                # Run with ZERO clients connected (verifies zero-client fast path + final caching)
                res = RunSimulation(; kw..., SimLiveViewer = v)
                @test res.termination_reason == :completed
                sleep(0.05)

                # Connect a late-joining client AFTER completion and confirm full hydration
                port = live_viewer_stats(v).port
                ws = _ws_connect("127.0.0.1", port)
                try
                    got_init = false
                    got_bin = false
                    got_end = false
                    bin_payload = UInt8[]
                    for _ in 1:6
                        fr = _ws_read_frame(ws.sock)
                        if fr.opcode == 0x01
                            txt = String(fr.payload)
                            occursin("\"type\":\"sim_init\"", txt) && (got_init = true)
                            occursin("\"type\":\"sim_end\"", txt) && (got_end = true)
                        elseif fr.opcode == 0x02
                            got_bin = true
                            bin_payload = fr.payload
                        end
                        got_init && got_bin && got_end && break
                    end
                    @test got_init
                    @test got_bin
                    @test got_end
                    hdr = _parse_sphv_header(bin_payload)
                    @test hdr.magic == 0x53504856
                    @test hdr.dims == 3
                    @test hdr.particle_count == length(kw.SimParticles)
                    @test hdr.bmin[1] >= 4.9f0 && hdr.bmin[2] >= 1.9f0 && hdr.bmin[3] >= 0.9f0
                finally
                    close(ws.sock)
                end
            finally
                close(v)
            end
        end

        @testset "Opt-in frame retention (/api/live/frames & /api/live/frame)" begin
            dir = mktempdir()
            kw = _make_tiny_box_case(2, dir; sim_time = 0.03, output_times = 0.01)
            # Run with 0 clients connected and retain_frames = true
            v = LiveViewer(; port = 0, open_browser = false, keep_alive = true, retain_frames = true, retain_max_bytes = 16 * 1024 * 1024)
            try
                res = RunSimulation(; kw..., SimLiveViewer = v)
                @test res.termination_reason == :completed
                st = live_viewer_stats(v)
                @test st.retain_frames == true
                @test st.retained_frames >= 3
                @test st.retained_bytes > 0
                @test st.retained_truncated == false

                port = st.port
                r_list = _http_request("127.0.0.1", port, "GET", "/api/live/frames")
                @test occursin("200", r_list.status)
                body_str = String(r_list.body)
                @test occursin("\"enabled\":true", body_str)
                @test occursin("\"truncated\":false", body_str)

                r_f0 = _http_request("127.0.0.1", port, "GET", "/api/live/frame?index=0")
                @test occursin("200", r_f0.status)
                hdr0 = _parse_sphv_header(r_f0.body)
                @test hdr0.magic == 0x53504856
                @test hdr0.dims == 2
                @test hdr0.particle_count == length(kw.SimParticles)

                r_oob = _http_request("127.0.0.1", port, "GET", "/api/live/frame?index=9999")
                @test occursin("404", r_oob.status)

                # Test tight byte budget truncation
                v_small = LiveViewer(; port = 0, open_browser = false, keep_alive = true, retain_frames = true, retain_max_bytes = length(r_f0.body) + 10)
                try
                    RunSimulation(; kw..., SimLiveViewer = v_small)
                    st_small = live_viewer_stats(v_small)
                    @test st_small.retained_frames == 1
                    @test st_small.retained_truncated == true
                    clear_retained_frames!(v_small)
                    @test live_viewer_stats(v_small).retained_frames == 0
                    set_retain_frames!(v_small, false)
                    @test live_viewer_stats(v_small).retain_frames == false
                finally
                    close(v_small)
                end
            finally
                close(v)
            end
        end

        @testset "HTTP CORS, OPTIONS & /api/builder/* delegation hook" begin
            v = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
            try
                port = live_viewer_stats(v).port
                r_opt = _http_request("127.0.0.1", port, "OPTIONS", "/api/vtkhdf/open")
                @test occursin("204", r_opt.status)
                @test occursin("POST", get(r_opt.headers, "access-control-allow-methods", ""))
                @test occursin("DELETE", get(r_opt.headers, "access-control-allow-methods", ""))
                @test occursin("Content-Type", get(r_opt.headers, "access-control-allow-headers", ""))

                # Default registered CaseBuilder handler serves /api/builder/templates
                r_tpl = _http_request("127.0.0.1", port, "GET", "/api/builder/templates")
                @test occursin("200 OK", r_tpl.status)
                @test occursin("\"dam_break_2d\"", String(r_tpl.body))

                # Without handler registered -> 501; with custom handler -> delegates
                captured = Ref{Any}(nothing)
                old_handler = SPHExampleGPU.LiveViewerModule.BUILDER_REQUEST_HANDLER[]
                try
                    SPHExampleGPU.LiveViewerModule.BUILDER_REQUEST_HANDLER[] = nothing
                    r_501 = _http_request("127.0.0.1", port, "GET", "/api/builder/ping")
                    @test occursin("501", r_501.status)

                    SPHExampleGPU.LiveViewerModule.BUILDER_REQUEST_HANDLER[] = function (lv, method, target, headers, body_bytes, sock)
                        captured[] = (; method, target, body = String(copy(body_bytes)))
                        SPHExampleGPU.LiveViewerModule._http_response(sock, "200 OK", "application/json; charset=utf-8",
                            "{\"ok\":true,\"echo\":\"" * method * "\"}")
                    end
                    r_b = _http_request("127.0.0.1", port, "POST", "/api/builder/preview?dim=2";
                        body = "{\"dx\":0.02}", content_type = "application/json")
                    @test occursin("200 OK", r_b.status)
                    @test occursin("\"echo\":\"POST\"", String(r_b.body))
                    @test captured[].method == "POST"
                    @test captured[].target == "/api/builder/preview?dim=2"
                    @test captured[].body == "{\"dx\":0.02}"
                finally
                    SPHExampleGPU.LiveViewerModule.BUILDER_REQUEST_HANDLER[] = old_handler
                end

                # launch_case_builder opens server pointing at /builder.html
                v_cb = launch_case_builder(; port = 0, open_browser = false)
                try
                    @test isopen(v_cb)
                    @test v_cb.open_path == "/builder.html"
                    cb_port = live_viewer_stats(v_cb).port
                    r_bh = _http_get("127.0.0.1", cb_port, "/builder.html")
                    @test occursin("200 OK", r_bh.status)
                    @test occursin("Case Builder", String(r_bh.body))
                    # Clean route aliases (/builder, /help) & CORS headers & UTF-16 surrogate pair decoding
                    r_ba = _http_get("127.0.0.1", cb_port, "/builder")
                    @test occursin("200 OK", r_ba.status)
                    @test occursin("Case Builder", String(r_ba.body))
                    r_ha = _http_get("127.0.0.1", cb_port, "/help")
                    @test occursin("200 OK", r_ha.status)
                    r_trav = _http_get("127.0.0.1", cb_port, "/%2e%2e/Project.toml")
                    @test occursin("403", r_trav.status)
                    @test occursin("X-Builder-Delete", get(r_opt.headers, "access-control-allow-headers", ""))
                    @test SPHExampleGPU.LiveViewerModule._json_extract_string_unescaped("{\"s\":\"\\uD83D\\uDE00\"}", "s") == "😀"
                    @test SPHExampleGPU.LiveViewerModule._parse_json("{\"s\":\"\\uD83D\\uDE00\"}")["s"] == "😀"
                finally
                    close(v_cb)
                end
            finally
                close(v)
            end
        end

        @testset "Simulation pause and resume controls" begin
            v = LiveViewer(; port = 0, open_browser = false, keep_alive = true, start_paused = true)
            try
                port = live_viewer_stats(v).port
                @test is_simulation_paused(v)

                # GET /api/status reports paused = true
                r_st = _http_get("127.0.0.1", port, "/api/status")
                @test occursin("200 OK", r_st.status)
                @test occursin("\"paused\":true", String(r_st.body))

                # wait_if_paused! blocks until resumed via HTTP POST /api/sim/resume
                resumed_flag = Threads.Atomic{Bool}(false)
                waiter = Threads.@spawn begin
                    wait_if_paused!(v)
                    resumed_flag[] = true
                end
                sleep(0.05)
                @test !resumed_flag[]

                r_res = _http_request("127.0.0.1", port, "POST", "/api/sim/resume")
                @test occursin("200 OK", r_res.status)
                @test occursin("\"paused\":false", String(r_res.body))
                wait(waiter)
                @test resumed_flag[]
                @test !is_simulation_paused(v)

                # Pause and toggle via HTTP POST /api/sim/pause and /api/sim/toggle
                r_p = _http_request("127.0.0.1", port, "POST", "/api/sim/pause")
                @test occursin("200 OK", r_p.status)
                @test is_simulation_paused(v)

                r_t = _http_request("127.0.0.1", port, "POST", "/api/sim/toggle")
                @test occursin("200 OK", r_t.status)
                @test !is_simulation_paused(v)

                # Start a real RunSimulation paused, verify it waits, then resume and complete
                dir = mktempdir()
                kw = _make_tiny_box_case(2, dir; sim_time = 0.02, output_times = 0.01)
                pause_simulation!(v)
                sim_task = @async RunSimulation(; kw..., SimLiveViewer = v)
                sleep(0.15)
                @test !istaskdone(sim_task)
                resume_simulation!(v)
                res = fetch(sim_task)
                @test res.termination_reason == :completed
                @test !is_simulation_paused(v)

                previous = v.sim_run_id
                pause_simulation!(v)
                cancel_kw = _make_tiny_box_case(2, mktempdir())
                pending = Threads.@spawn RunSimulation(; cancel_kw..., SimLiveViewer = v)
                try
                    @test timedwait(() -> live_viewer_stats(v).status == "paused", 60) == :ok
                    init = SPHExampleGPU.LiveViewerModule.CaseBuilder.parse_json(v.cached_init_json)
                    route = "/api/sim/cancel?runId="
                    cancel(id) = _http_request("127.0.0.1", port, "POST", route * id)
                    @test occursin("409 Conflict", cancel(previous).status)
                    @test !istaskdone(pending)
                    @test occursin("200 OK", cancel(init["runId"]).status)
                    @test timedwait(() -> istaskdone(pending), 60) == :ok
                    @test live_viewer_stats(v).status == "cancelled"
                    @test !is_simulation_paused(v)
                    @test occursin("409 Conflict", cancel(init["runId"]).status)
                finally
                    istaskdone(pending) || resume_simulation!(v)
                end
                @test fetch(pending).termination_reason == :cancelled
            finally
                close(v)
            end
        end

        @testset "Bounding-box ignores Frozen outliers & non-finite coords" begin
            v = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
            try
                pos = SVector{2, Float64}[
                    SVector(0.0, 0.0),
                    SVector(1.0, 2.0),
                    SVector(1.0e6, -1.0e6), # Frozen sentinel outlier
                    SVector(NaN, 0.5),      # Non-finite coordinate
                ]
                vel = SVector{2, Float32}[
                    SVector(1.0f0, 0.0f0),
                    SVector(0.0f0, 2.0f0),
                    SVector(999.0f0, 0.0f0),
                    SVector(NaN32, 0.0f0),
                ]
                sp = StructArray((;
                    Position = pos,
                    Velocity = vel,
                    Density = Float32[1000, 1000, 1000, 1000],
                    Type = ParticleType[Fluid, Fixed, Frozen, Fluid],
                    GroupMarker = UInt[1, 2, 3, 1],
                ))
                SPHExampleGPU.LiveViewerModule.publish_host_frame!(v, sp;
                    frame_index = 1, iteration = 1, sim_time = 0.0, dt = 1e-4,
                    wall_time = 0.0, force = true)
                sleep(0.05)

                port = live_viewer_stats(v).port
                ws = _ws_connect("127.0.0.1", port)
                try
                    _ws_read_frame(ws.sock) # hello
                    fr = _ws_read_frame(ws.sock)
                    @test fr.opcode == 0x02
                    hdr = _parse_sphv_header(fr.payload)
                    @test hdr.bmin[1] ≈ 0.0f0
                    @test hdr.bmin[2] ≈ 0.0f0
                    @test hdr.bmax[1] ≈ 1.0f0
                    @test hdr.bmax[2] ≈ 2.0f0
                    @test hdr.max_speed ≈ 2.0f0
                finally
                    close(ws.sock)
                end

                # Fallback when ALL particles are Frozen
                sp_frozen = StructArray((;
                    Position = SVector{2, Float64}[SVector(-3.0, 4.0), SVector(5.0, 6.0)],
                    Velocity = SVector{2, Float32}[SVector(0.0f0, 0.0f0), SVector(0.0f0, 0.0f0)],
                    Density = Float32[1000, 1000],
                    Type = ParticleType[Frozen, Frozen],
                    GroupMarker = UInt[1, 1],
                ))
                SPHExampleGPU.LiveViewerModule.publish_host_frame!(v, sp_frozen;
                    frame_index = 2, iteration = 2, sim_time = 0.1, dt = 1e-4,
                    wall_time = 0.1, force = true)
                sleep(0.05)
                ws2 = _ws_connect("127.0.0.1", port)
                try
                    _ws_read_frame(ws2.sock) # hello
                    fr = _ws_read_frame(ws2.sock)
                    hdr = _parse_sphv_header(fr.payload)
                    @test hdr.bmin[1] ≈ -3.0f0 && hdr.bmax[1] ≈ 5.0f0
                    @test hdr.bmin[2] ≈ 4.0f0 && hdr.bmax[2] ≈ 6.0f0
                finally
                    close(ws2.sock)
                end
            finally
                close(v)
            end
        end

        @testset "PeriodicBoundary (shifted/unshifted) & PeriodicBox streaming" begin
            # 1. Shifted PeriodicBoundary{2}
            dir1 = mktempdir()
            T = Float32
            dx = T(0.02)
            consts = SimulationConstants{T}(2; dx = dx, c₀ = T(30.0), CFL = T(0.2))
            kernel = SPHKernelInstance{2, T}(WendlandC2(); dx = dx)
            p_axis = PeriodicBoundary{2}(1; min = 0.0, max = 0.4, shift = (0.0, 0.04))
            wall_pos = [SVector{2, Float64}(i * 0.02, -l * 0.02) for l in 0:1 for i in 0:19]
            fluid_pos = [SVector{2, Float64}(i * 0.02, k * 0.02) for k in 1:3 for i in 0:19]
            geom1 = [
                SPHGeometry{2, T}(wall_pos; Density = consts.ρ₀, GroupMarker = 1, Type = Fixed),
                SPHGeometry{2, T}(fluid_pos; Density = consts.ρ₀, GroupMarker = 2, Type = Fluid),
            ]
            meta1 = SimulationMetaData{2, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "PeriodicAxisLV", SaveLocation = dir1,
                SimulationTime = 0.01, OutputTimes = 0.005,
                Periodicity = p_axis, VisualizeInParaview = false, OpenLogFile = false,
                ExportSingleVTKHDF = true, ExportGridCells = false,
            )
            particles1 = AllocateDataStructures(geom1, meta1)
            logger1 = SimulationLogger(dir1)
            v1 = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
            try
                res1 = RunSimulation(; SimGeometry = geom1, SimMetaData = meta1, SimConstants = consts,
                    SimKernel = kernel, SimLogger = logger1, SimParticles = particles1,
                    SimViscosity = ArtificialViscosity(α = 0.05),
                    SimDensityDiffusion = LinearDensityDiffusion(),
                    SimTimeStepping = SymplecticTimeStepping(), SimLiveViewer = v1)
                @test res1.termination_reason == :completed
                init1 = v1.cached_init_json
                @test init1 !== nothing
                @test occursin("\"kind\":\"axis\"", init1)
                @test occursin("\"axis\":1", init1)
                @test occursin("\"min\":0.0", init1)
                @test occursin("\"max\":0.4", init1)
                @test occursin("\"shift\":[0.0,0.04]", init1)
                @test occursin("\"kernelType\":\"WendlandC2\"", init1)
                @test occursin("\"alphaD\":", init1)
                @test occursin("\"eta2\":", init1)
                @test occursin("\"k\":2.0", init1)
            finally
                close(v1)
            end

            # 2. PeriodicBox{2} (2D Taylor-Green torus with GPUPeriodicImages = true)
            dir2 = mktempdir()
            p_box = PeriodicBox{2}((0.0, 0.0), (0.4, 0.4))
            torus_pos = [SVector{2, Float64}((i + 0.5) * 0.02, (j + 0.5) * 0.02) for j in 0:19 for i in 0:19]
            geom2 = [SPHGeometry{2, T}(torus_pos; Density = consts.ρ₀, GroupMarker = 1, Type = Fluid)]
            meta2 = SimulationMetaData{2, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "PeriodicBoxLV", SaveLocation = dir2,
                SimulationTime = 0.01, OutputTimes = 0.005,
                Periodicity = p_box, GPUPeriodicImages = true,
                OutputVariables = ["Velocity", "Pressure", "Density"],
                VisualizeInParaview = false, OpenLogFile = false,
                ExportSingleVTKHDF = true, ExportGridCells = false,
            )
            particles2 = AllocateDataStructures(geom2, meta2)
            logger2 = SimulationLogger(dir2)
            v2 = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
            try
                res2 = RunSimulation(; SimGeometry = geom2, SimMetaData = meta2, SimConstants = consts,
                    SimKernel = kernel, SimLogger = logger2, SimParticles = particles2,
                    SimViscosity = ArtificialViscosity(α = 0.05),
                    SimDensityDiffusion = LinearDensityDiffusion(),
                    SimTimeStepping = SymplecticTimeStepping(), SimLiveViewer = v2)
                @test res2.termination_reason == :completed
                init2 = v2.cached_init_json
                @test init2 !== nothing
                @test occursin("\"kind\":\"box\"", init2)
                @test occursin("\"min\":[0.0,0.0]", init2)
                @test occursin("\"max\":[0.4,0.4]", init2)
                @test occursin("\"lengths\":[0.4,0.4]", init2)
            finally
                close(v2)
            end
        end

        @testset "DampingCylinder (3D) & DampingZone/DampingBox/UniformFlowZone serialization" begin
            # Direct serialization check for all 4 zone types
            dz = DampingZone((0.5, 0.0), (1.0, 0.0); overlimit = 0.2, rate = 12.0)
            db = DampingBox(((0.2, 0.2), (0.8, 0.8)), ((0.0, 0.0), (1.0, 1.0)); overlimit = 0.1, rate = 15.0)
            uf = UniformFlowZone((0.0, 0.0), (0.3, 0.4); direction = (1.0, 0.0), times = (0.0, 1.0), speeds = (0.5, 0.5))
            dc = DampingCylinder((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.2, 0.5; overlimit = 0.1, rate = 8.0)

            s2 = SPHExampleGPU.LiveViewerModule._serialize_damping((dz, db, uf), 2)
            @test length(s2) == 3
            @test s2[1].kind == "plane" && s2[1].length ≈ 0.5 && s2[1].overlimit ≈ 0.2
            @test s2[2].kind == "box"
            @test s2[2].minPoint == [0.0, 0.0] && s2[2].maxPoint == [1.0, 1.0]
            @test s2[2].innerMin == [0.2, 0.2] && s2[2].innerMax == [0.8, 0.8]
            @test s2[3].kind == "uniform_flow" && s2[3].minPoint == [0.0, 0.0] && s2[3].maxPoint == [0.3, 0.4]

            s3 = SPHExampleGPU.LiveViewerModule._serialize_damping(dc, 3)
            @test length(s3) == 1 && s3[1].kind == "cylinder"
            @test s3[1].radiusMin ≈ 0.2 && s3[1].radiusMax ≈ 0.5 && s3[1].overlimit ≈ 0.1

            # End-to-end 3D GPU run with DampingCylinder
            dir3 = mktempdir()
            kw3 = _make_tiny_box_case(3, dir3; sim_time = 0.01, output_times = 0.005)
            dc3 = DampingCylinder((5.0, 2.0, 1.0), (5.0, 2.0, 2.0), 0.05, 0.15; overlimit = 0.05, rate = 10.0)
            v3 = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
            try
                res3 = RunSimulation(; kw3..., SimDamping = dc3, SimLiveViewer = v3)
                @test res3.termination_reason == :completed
                @test occursin("\"kind\":\"cylinder\"", v3.cached_init_json)
                @test occursin("\"radiusMin\":0.05", v3.cached_init_json)
                @test occursin("\"radiusMax\":0.15", v3.cached_init_json)
            finally
                close(v3)
            end
        end

        @testset "VTKHDF embedded simulation metadata round-trip" begin
            dir = mktempdir()
            kw = _make_tiny_box_case(2, dir; sim_time = 0.01, output_times = 0.005)
            res = RunSimulation(; kw...)
            @test res.termination_reason == :completed

            vtk_path = joinpath(dir, kw.SimMetaData.SimulationName * ".vtkhdf")
            @test isfile(vtk_path)

            sess = SPHExampleGPU.LiveViewerModule._index_vtkhdf_file(vtk_path, basename(vtk_path))
            try
                si = sess.sim_init
                @test si isa Dict{String, Any}
                @test si["source"] == "vtkhdf"
                @test si["simulationName"] == kw.SimMetaData.SimulationName
                @test si["floatType"] == "Float32"
                @test si["constants"]["dx"] ≈ Float64(kw.SimConstants.dx)
                @test si["constants"]["c0"] ≈ Float64(kw.SimConstants.c₀)
                @test si["constants"]["CFL"] ≈ Float64(kw.SimConstants.CFL)
                @test occursin("ArtificialViscosity", si["models"]["viscosity"])
                @test occursin("LinearDensityDiffusion", si["models"]["densityDiffusion"])
                @test occursin("SymplecticTimeStepping", si["models"]["timeStepping"])
                @test si["gpuConfig"] isa Dict{String, Any}
                @test haskey(si["gpuConfig"], "cellSubdivision")
                @test si["gpuInfo"] isa Dict{String, Any}
                @test !isempty(si["geometries"])
            finally
                SPHExampleGPU.LiveViewerModule._close_vtkhdf_session!(sess)
            end
        end

        @testset "Slim OutputVariables still streams complete fields to LiveViewer" begin
            dir = mktempdir()
            kw = _make_tiny_box_case(2, dir; sim_time = 0.02, output_times = 0.01)
            kw.SimMetaData.OutputVariables = ["Velocity", "Pressure"]
            kw.SimMetaData.ExportGridCells = false
            v = LiveViewer(; port = 0, open_browser = false, keep_alive = true, max_fps = 60.0)
            received_bin = Vector{UInt8}[]
            received_text = String[]
            try
                port = live_viewer_stats(v).port
                ws = _ws_connect("127.0.0.1", port)
                _ws_read_frame(ws.sock) # hello
                reader = @async begin
                    while isopen(ws.sock)
                        fr = try _ws_read_frame(ws.sock) catch; break end
                        fr.opcode == 0x01 && push!(received_text, String(fr.payload))
                        fr.opcode == 0x02 && push!(received_bin, fr.payload)
                        fr.opcode == 0x08 && break
                    end
                end

                res = RunSimulation(; kw..., SimLiveViewer = v)
                @test res.termination_reason == :completed
                t0 = time()
                while !any(s -> occursin("\"type\":\"sim_end\"", s), received_text) && (time() - t0) < 3.0
                    sleep(0.02)
                end
                close(ws.sock)
                wait(reader)

                # LiveViewer frames (including mid-run download frames!) must carry Vel, Density, Type, GroupMarker
                @test length(received_bin) >= 2
                for payload in received_bin
                    hdr = _parse_sphv_header(payload)
                    @test (hdr.field_mask & UInt32(0x0f)) == UInt32(0x0f) # Vel | Rho | Type | Group
                    # Inspect particle records to verify both Fluid (1) & Fixed (2) types and GroupMarkers 1 & 2
                    recs = reinterpret(SPHExampleGPU.LiveViewerModule.LiveParticleRecord, payload[97:96 + Int(hdr.particle_count) * 32])
                    tset = Set(r.meta & UInt32(0xff) for r in recs)
                    gset = Set((r.meta >> 8) & UInt32(0xffff) for r in recs)
                    @test UInt32(1) in tset && UInt32(2) in tset
                    @test UInt32(1) in gset && UInt32(2) in gset
                end

                # Meanwhile VTKHDF file must ONLY contain Velocity & Pressure in PointData!
                h5path = joinpath(dir, kw.SimMetaData.SimulationName * ".vtkhdf")
                h5open(h5path, "r") do f
                    pkeys = sort(collect(keys(f["VTKHDF/PointData"])))
                    @test pkeys == ["Pressure", "Velocity"]
                end
            finally
                close(v)
            end
        end

        @testset "MeasurementConfig live streaming, moving probe, late-join & /api/measurements" begin
            dir = mktempdir()
            kw = _make_tiny_box_case(2, dir; sim_time = 0.03, output_times = 0.01)
            kw.SimMetaData.ExportGridCells = false
            meas_cfg = MeasurementConfig(;
                pressure_probes = [
                    MeasurementProbe("p_static", (5.10, 2.04)),
                    MeasurementProbe("p_moving", (5.08, 2.04); trajectory = t -> (5.08 + 0.5 * t, 2.04)),
                ],
                velocity_probes = [
                    MeasurementProbe("v_wet", (5.10, 2.04)),
                    MeasurementProbe("v_dry", (9.00, 9.00)), # out of support -> NaN -> JSON null
                ],
                water_column_probes = [
                    WaterColumnProbe("wc1", (5.10, 2.00)),
                ],
                free_surface = FreeSurfaceDomain((5.04, 2.00), (5.18, 2.10), 0.05),
                sample_every = 1,
            )

            v = LiveViewer(; port = 0, open_browser = false, keep_alive = true, max_fps = 60.0)
            received_text = String[]
            try
                port = live_viewer_stats(v).port
                ws = _ws_connect("127.0.0.1", port)
                _ws_read_frame(ws.sock) # hello
                reader = @async begin
                    while isopen(ws.sock)
                        fr = try _ws_read_frame(ws.sock) catch; break end
                        fr.opcode == 0x01 && push!(received_text, String(fr.payload))
                        fr.opcode == 0x08 && break
                    end
                end

                res = RunSimulation(; kw..., SimMeasurements = meas_cfg, SimLiveViewer = v)
                @test res.termination_reason == :completed
                t0 = time()
                while !any(s -> occursin("\"type\":\"sim_end\"", s), received_text) && (time() - t0) < 3.0
                    sleep(0.02)
                end
                close(ws.sock)
                wait(reader)

                # Verify sim_init includes serialized measurements config
                init_msgs = filter(s -> occursin("\"type\":\"sim_init\"", s), received_text)
                @test !isempty(init_msgs)
                @test occursin("\"measurements\":{", init_msgs[1])
                @test occursin("\"p_static\"", init_msgs[1])
                @test occursin("\"p_moving\"", init_msgs[1])
                @test occursin("\"moving\":true", init_msgs[1])
                @test occursin("\"v_wet\"", init_msgs[1])
                @test occursin("\"wc1\"", init_msgs[1])
                @test occursin("\"freeSurface\":{", init_msgs[1])

                # Verify live measurement_sample messages arrived for all frames (frame 1 + subsequent)
                sample_msgs = filter(s -> occursin("\"type\":\"measurement_sample\"", s), received_text)
                @test length(sample_msgs) == res.diagnostics.output_frames
                @test any(s -> occursin("null", s), sample_msgs) # dry probe NaN -> JSON null

                # Verify moving probe moved across recorded history
                @test length(v.measurement_times) == res.diagnostics.output_frames
                @test length(v.measurement_pressure_locs) == res.diagnostics.output_frames
                @test v.measurement_pressure_locs[end][2][1] > v.measurement_pressure_locs[1][2][1]

                # Verify REST GET /api/measurements returns full history
                r_m = _http_get("127.0.0.1", port, "/api/measurements")
                @test occursin("200 OK", r_m.status)
                m_body = String(r_m.body)
                @test occursin("\"type\":\"measurement_history\"", m_body)
                @test occursin("\"p_static\"", m_body)
                @test occursin("\"waterColumn\":", m_body)
                @test occursin("\"freeSurface\":", m_body)

                # Verify late-joining WS client receives full measurement_history on connect
                ws_late = _ws_connect("127.0.0.1", port)
                try
                    got_hist = false
                    for _ in 1:8
                        fr = _ws_read_frame(ws_late.sock)
                        if fr.opcode == 0x01 && occursin("\"type\":\"measurement_history\"", String(fr.payload))
                            got_hist = true
                            break
                        end
                    end
                    @test got_hist
                finally
                    close(ws_late.sock)
                end

                # Also verify the MultiBlock VTKHDF file produced here can be opened & replayed!
                h5path = joinpath(dir, kw.SimMetaData.SimulationName * ".vtkhdf")
                @test isfile(h5path)

                # Upload via POST /api/vtkhdf/upload (streaming from socket)
                raw_h5 = read(h5path)
                r_up = _http_request("127.0.0.1", port, "POST", "/api/vtkhdf/upload?filename=meas_replay.vtkhdf";
                    body = raw_h5, content_type = "application/octet-stream")
                @test occursin("200 OK", r_up.status)
                up_str = String(r_up.body)
                @test occursin("\"isMultiblock\":true", up_str)
                @test occursin("\"isTemporal\":true", up_str)
                @test occursin("\"kernelType\":\"WendlandC2\"", up_str)
                @test occursin("\"measurementHistory\":{", up_str)
                @test occursin("\"p_static\"", up_str)
                @test occursin("\"p_moving\"", up_str)
                @test occursin("\"wc1\"", up_str)
                @test occursin("\"freeSurface\":{", up_str)

                sid = SPHExampleGPU.LiveViewerModule._json_extract_string(up_str, "sessionId")
                @test sid !== nothing
                tmp_uploaded_path = lock(v.vtkhdf_lock) do
                    v.vtkhdf_sessions[sid].filepath
                end
                @test isfile(tmp_uploaded_path)

                # Fetch frame 0 & last frame binary payloads
                r_f0 = _http_get("127.0.0.1", port, "/api/vtkhdf/frame?id=$(sid)&frame=0")
                @test occursin("200 OK", r_f0.status)
                @test occursin("octet-stream", r_f0.headers["content-type"])
                hdr0 = _parse_sphv_header(r_f0.body)
                @test hdr0.magic == 0x53504856
                @test hdr0.dims == 2
                @test hdr0.particle_count == length(kw.SimParticles)
                @test (hdr0.flags & UInt32(2)) != 0 # FRAME_FLAG_INITIAL

                # Fetch strided frame with maxParticles=10
                r_fstride = _http_get("127.0.0.1", port, "/api/vtkhdf/frame?id=$(sid)&frame=0&maxParticles=10")
                @test occursin("200 OK", r_fstride.status)
                hdr_s = _parse_sphv_header(r_fstride.body)
                @test hdr_s.particle_count <= 10
                @test hdr_s.stride > 1
                @test hdr_s.total_particles == length(kw.SimParticles)

                # Delete uploaded session -> removes temp file & closes handle
                r_del = _http_request("127.0.0.1", port, "DELETE", "/api/vtkhdf/session?id=$(sid)")
                @test occursin("200 OK", r_del.status)
                @test occursin("\"closed\":true", String(r_del.body))
                @test !isfile(tmp_uploaded_path)
                r_gone = _http_get("127.0.0.1", port, "/api/vtkhdf/frame?id=$(sid)&frame=0")
                @test occursin("404", r_gone.status)
            finally
                close(v)
            end
        end

        @testset "RK4TimeStepping + ConsistentShifting + UpdatedMDBC streaming" begin
            dir = mktempdir()
            T = Float32
            dx = T(0.02)
            consts = SimulationConstants{T}(2; dx = dx, c₀ = T(30.0), CFL = T(0.2))
            kernel = SPHKernelInstance{2, T}(WendlandC2(); dx = dx)
            wall_pos = [SVector{2, Float64}(i * 0.02, -l * 0.02) for l in 0:1 for i in 0:9]
            wall_ghosts = [SVector{2, Float64}(p[1], 0.02 - p[2]) for p in wall_pos]
            wall_normals = [SVector{2, Float32}(0.0f0, 1.0f0) for _ in wall_pos]
            wall_sa = particle_struct_array(wall_pos, consts.ρ₀; GhostPoints = wall_ghosts, GhostNormals = wall_normals)
            fluid_pos = [SVector{2, Float64}(i * 0.02, k * 0.02) for k in 1:4 for i in 1:8]
            geom = [
                SPHGeometry{2, T}(; Particles = wall_sa, GroupMarker = 1, Type = Fixed),
                SPHGeometry{2, T}(fluid_pos; Density = consts.ρ₀, GroupMarker = 2, Type = Fluid),
            ]
            meta = SimulationMetaData{2, T, ConsistentShifting, NoKernelOutput, UpdatedMDBC, NoLog}(
                SimulationName = "RK4UpdatedMDBCLV", SaveLocation = dir,
                SimulationTime = 0.01, OutputTimes = 0.005,
                VisualizeInParaview = false, OpenLogFile = false,
                ExportSingleVTKHDF = true, ExportGridCells = false,
            )
            particles = AllocateDataStructures(geom, meta)
            logger = SimulationLogger(dir)
            v = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
            try
                res = RunSimulation(; SimGeometry = geom, SimMetaData = meta, SimConstants = consts,
                    SimKernel = kernel, SimLogger = logger, SimParticles = particles,
                    SimViscosity = ArtificialViscosity(α = 0.05),
                    SimDensityDiffusion = LinearDensityDiffusion(),
                    SimTimeStepping = RK4TimeStepping(), SimLiveViewer = v)
                @test res.termination_reason == :completed
                @test occursin("RK4TimeStepping", v.cached_init_json)
                @test occursin("ConsistentShifting", v.cached_init_json)
                @test occursin("UpdatedMDBC", v.cached_init_json)
                @test occursin("\"clonedPressureBoundary\":true", v.cached_init_json)

                port = live_viewer_stats(v).port
                ws = _ws_connect("127.0.0.1", port)
                try
                    got_bin = false
                    for _ in 1:6
                        fr = _ws_read_frame(ws.sock)
                        if fr.opcode == 0x02
                            hdr = _parse_sphv_header(fr.payload)
                            @test (hdr.field_mask & UInt32(32)) != 0 # FIELD_CLONED_WALL_P
                            got_bin = true
                            break
                        end
                    end
                    @test got_bin
                finally
                    close(ws.sock)
                end
            finally
                close(v)
            end
        end

        @testset "VisualizeInLiveViewer & AutoOpenLiveViewer" begin
            dir = mktempdir()
            kw = _make_tiny_box_case(2, dir; sim_time = 0.02, output_times = 0.01)
            @test kw.SimMetaData.VisualizeInLiveViewer == false
            @test AutoOpenLiveViewer(kw.SimMetaData; open_browser = false, wait_for_exit = false) === nothing

            # ExportSingleVTKHDF = false warns and returns nothing
            meta_multi = SimulationMetaData{2, Float32}(
                SimulationName = "MultiFileCase", SaveLocation = dir,
                SimulationTime = 0.01, VisualizeInParaview = false,
                VisualizeInLiveViewer = true, ExportSingleVTKHDF = false,
                OpenLogFile = false,
            )
            @test (@test_logs (:warn, r"ExportSingleVTKHDF") AutoOpenLiveViewer(meta_multi; open_browser = false, wait_for_exit = false)) === nothing

            # End-to-end RunSimulation with VisualizeInLiveViewer = true reuses active SimLiveViewer
            kw.SimMetaData.VisualizeInLiveViewer = true
            v = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
            prev_open = get(ENV, "SPH_LIVE_OPEN", nothing)
            ENV["SPH_LIVE_OPEN"] = "false"
            try
                res = RunSimulation(; kw..., SimLiveViewer = v)
                @test res.termination_reason == :completed
                sids = lock(v.vtkhdf_lock) do
                    collect(keys(v.vtkhdf_sessions))
                end
                @test length(sids) == 1
                sid = first(sids)
                port = live_viewer_stats(v).port
                r_f0 = _http_get("127.0.0.1", port, "/api/vtkhdf/frame?id=$(sid)&frame=0")
                @test occursin("200 OK", r_f0.status)
                hdr0 = _parse_sphv_header(r_f0.body)
                @test hdr0.particle_count == length(kw.SimParticles)
            finally
                close(v)
                if prev_open === nothing
                    delete!(ENV, "SPH_LIVE_OPEN")
                else
                    ENV["SPH_LIVE_OPEN"] = prev_open
                end
            end

            # Standalone AutoOpenLiveViewer starts a new LiveViewer server for the saved .vtkhdf
            v_auto = AutoOpenLiveViewer(kw.SimMetaData; port = 0, open_browser = false, wait_for_exit = false)
            @test v_auto isa LiveViewer
            try
                sids = lock(v_auto.vtkhdf_lock) do
                    collect(keys(v_auto.vtkhdf_sessions))
                end
                @test length(sids) == 1
                port = live_viewer_stats(v_auto).port
                r_f0 = _http_get("127.0.0.1", port, "/api/vtkhdf/frame?id=$(first(sids))&frame=0")
                @test occursin("200 OK", r_f0.status)
            finally
                close(v_auto)
            end
        end

        @testset "VariableResolution 2D two-domain streaming with SimLiveViewer" begin
            dir = mktempdir()
            T = Float32
            dx_c = T(0.05)
            dx_f = T(0.025)
            consts_c = SimulationConstants{T}(2; dx = dx_c, c₀ = T(30.0), CFL = T(0.2))
            consts_f = SimulationConstants{T}(2; dx = dx_f, c₀ = T(30.0), CFL = T(0.2))
            kernel_c = SPHKernelInstance{2, T}(WendlandC2(); h = T(1.5 * dx_c))
            kernel_f = SPHKernelInstance{2, T}(WendlandC2(); h = T(1.5 * dx_f))
            region = VariableResolutionBox((0.4, -0.15), (1.4, 0.8))

            # Simple coarse & fine fluid + floor blocks
            c_wall = [SVector{2, Float64}(i * 0.05, -l * 0.05) for l in 0:2 for i in 0:36]
            c_fluid = [SVector{2, Float64}(i * 0.05, k * 0.05) for k in 1:6 for i in 2:34]
            f_wall = [SVector{2, Float64}(0.25 + i * 0.025, -l * 0.025) for l in 0:2 for i in 0:52]
            f_fluid = [SVector{2, Float64}(0.25 + i * 0.025, k * 0.025) for k in 1:12 for i in 1:51]
            c_geom = [
                SPHGeometry{2, T}(c_wall; Density = consts_c.ρ₀, GroupMarker = 1, Type = Fixed),
                SPHGeometry{2, T}(c_fluid; Density = consts_c.ρ₀, GroupMarker = 2, Type = Fluid),
            ]
            f_geom = [
                SPHGeometry{2, T}(f_wall; Density = consts_f.ρ₀, GroupMarker = 1, Type = Fixed),
                SPHGeometry{2, T}(f_fluid; Density = consts_f.ρ₀, GroupMarker = 2, Type = Fluid),
            ]
            vr_cfg = VariableResolutionConfig(region; fine_geometry = f_geom,
                fine_constants = consts_f, fine_kernel = kernel_f, particle_reserve = 2048)
            meta = SimulationMetaData{2, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "VRLiveViewer2D", SaveLocation = dir,
                SimulationTime = 0.004, OutputTimes = [0.002],
                VariableResolution = vr_cfg, GPUUseGraph = false,
                GPUClipTimeStepToOutput = true, GPUAsyncOutput = true,
                ExportSingleVTKHDF = true, ExportGridCells = false,
                VisualizeInParaview = false, OpenLogFile = false,
            )
            particles = AllocateDataStructures(c_geom, meta)
            logger = SimulationLogger(dir)
            v = LiveViewer(; port = 0, open_browser = false, keep_alive = true, max_fps = 60.0)
            received_text = String[]
            received_bin = Vector{UInt8}[]
            try
                port = live_viewer_stats(v).port
                ws = _ws_connect("127.0.0.1", port)
                _ws_read_frame(ws.sock) # hello
                reader = @async begin
                    while isopen(ws.sock)
                        fr = try _ws_read_frame(ws.sock) catch; break end
                        fr.opcode == 0x01 && push!(received_text, String(fr.payload))
                        fr.opcode == 0x02 && push!(received_bin, fr.payload)
                        fr.opcode == 0x08 && break
                    end
                end
                res = RunSimulation(; SimGeometry = c_geom, SimMetaData = meta, SimConstants = consts_c,
                    SimKernel = kernel_c, SimLogger = logger, SimParticles = particles,
                    SimViscosity = ArtificialViscosity(α = 0.05),
                    SimDensityDiffusion = LinearDensityDiffusion(),
                    SimTimeStepping = SymplecticTimeStepping(), SimLiveViewer = v)
                @test res.termination_reason == :completed
                t0 = time()
                while !any(s -> occursin("\"type\":\"sim_end\"", s), received_text) && (time() - t0) < 3.0
                    sleep(0.02)
                end
                close(ws.sock)
                wait(reader)

                @test any(s -> occursin("\"type\":\"sim_init\"", s) && occursin("\"variableResolution\":true", s), received_text)
                @test any(s -> occursin("\"type\":\"sim_end\"", s) && occursin("\"status\":\"completed\"", s), received_text)
                @test length(received_bin) >= 2
                @test _parse_sphv_header(last(received_bin)).particle_count == length(particles)

                # Also verify VTKHDF replay on this VR output file via POST /api/vtkhdf/open!
                h5path = joinpath(dir, "VRLiveViewer2D.vtkhdf")
                @test isfile(h5path)
                escaped_path = replace(h5path, "\\" => "\\\\")
                r_open = _http_request("127.0.0.1", port, "POST", "/api/vtkhdf/open";
                    body = "{\"path\":\"$(escaped_path)\"}", content_type = "application/json")
                @test occursin("200 OK", r_open.status)
                open_str = String(r_open.body)
                @test occursin("\"isTemporal\":true", open_str)
                @test occursin("\"frameCount\":3", open_str)
                sid = SPHExampleGPU.LiveViewerModule._json_extract_string(open_str, "sessionId")
                r_f1 = _http_get("127.0.0.1", port, "/api/vtkhdf/frame?id=$(sid)&frame=1")
                @test occursin("200 OK", r_f1.status)
                @test _parse_sphv_header(r_f1.body).particle_count > 0
                r_del = _http_request("127.0.0.1", port, "DELETE", "/api/vtkhdf/session?id=$(sid)")
                @test occursin("200 OK", r_del.status)
                @test isfile(h5path) # Local file must NEVER be deleted!
            finally
                close(v)
            end
        end

        @testset "Universal LiveViewer auto-activation (enable_live_viewer! & ENV)" begin
            disable_live_viewer!()
            @test default_live_viewer() === nothing

            # 1. Global enable_live_viewer!
            v_global = enable_live_viewer!(; port = 0, open_browser = false, keep_alive = true)
            try
                @test default_live_viewer() === v_global
                dir = mktempdir()
                kw = _make_tiny_box_case(2, dir; sim_time = 0.01, output_times = 0.005)
                kw.SimMetaData.ExportGridCells = false
                res = RunSimulation(; kw...) # NO SimLiveViewer kwarg!
                @test res.termination_reason == :completed
                @test v_global.frames_published[] >= 2
                @test occursin("LiveViewerTest_2D", something(v_global.cached_init_json, ""))
            finally
                disable_live_viewer!()
            end
            @test default_live_viewer() === nothing

            # 2. ENV["SPH_LIVE_VIEWER"] = "true"
            old_lv   = get(ENV, "SPH_LIVE_VIEWER", nothing)
            old_open = get(ENV, "SPH_LIVE_OPEN", nothing)
            old_port = get(ENV, "SPH_LIVE_PORT", nothing)
            try
                ENV["SPH_LIVE_VIEWER"] = "true"
                ENV["SPH_LIVE_OPEN"]   = "false"
                ENV["SPH_LIVE_PORT"]   = "0"
                dir = mktempdir()
                kw = _make_tiny_box_case(2, dir; sim_time = 0.01, output_times = 0.005)
                kw.SimMetaData.ExportGridCells = false
                res = RunSimulation(; kw...)
                @test res.termination_reason == :completed
                v_env = default_live_viewer()
                @test v_env !== nothing
                @test isopen(v_env)
                @test v_env.frames_published[] >= 2
            finally
                disable_live_viewer!()
                old_lv === nothing ? delete!(ENV, "SPH_LIVE_VIEWER") : (ENV["SPH_LIVE_VIEWER"] = old_lv)
                old_open === nothing ? delete!(ENV, "SPH_LIVE_OPEN") : (ENV["SPH_LIVE_OPEN"] = old_open)
                old_port === nothing ? delete!(ENV, "SPH_LIVE_PORT") : (ENV["SPH_LIVE_PORT"] = old_port)
            end
        end

        @testset "VTKHDF Replay: Static pressure-only, variable-count, list & open_vtkhdf_viewer" begin
            dir = mktempdir()
            # 1. Static pressure-only PolyData (no Density, no Type, no Steps)
            pts_static = [SVector{3, Float64}(i * 0.05, j * 0.05, 0.0) for j in 0:3 for i in 0:4]
            press_static = Float32[1000.0f0 * k for k in eachindex(pts_static)]
            static_path = joinpath(dir, "pressure_only.vtkhdf")
            SaveVTKHDF(static_path, pts_static, ["Pressure"], press_static)

            # 2. Variable-count temporal PolyData with changing point counts per frame
            vr_path = joinpath(dir, "var_count.vtkhdf")
            h5open(vr_path, "w") do f
                root = HDF5.create_group(f, "VTKHDF")
                GenerateGeometryStructure(root, ["Density", "Pressure", "Type"], Float32[], Float32[], Int8[])
                GenerateStepStructure(root, ["Density", "Pressure", "Type"], Float32[], Float32[], Int8[])
                for (step, n) in enumerate((12, 18, 9))
                    pts = [SVector{3, Float64}(i * 0.02, step * 0.02, 0.0) for i in 1:n]
                    rho = Float32[1000.0f0 + Float32(i) for i in 1:n]
                    pres = Float32[Float32(EquationOfStateGamma7(r, 30.0f0, 1000.0f0)) for r in rho]
                    typ = fill(Int8(1), n)
                    AppendVTKHDFData(root, 0.01 * (step - 1), pts, ["Density", "Pressure", "Type"], rho, pres, typ)
                end
            end

            v = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
            try
                port = live_viewer_stats(v).port

                # Open static pressure-only file
                ep1 = replace(static_path, "\\" => "\\\\")
                r1 = _http_request("127.0.0.1", port, "POST", "/api/vtkhdf/open";
                    body = "{\"path\":\"$(ep1)\"}", content_type = "application/json")
                @test occursin("200 OK", r1.status)
                s1 = String(r1.body)
                @test occursin("\"isTemporal\":false", s1)
                @test occursin("\"frameCount\":1", s1)
                @test occursin("\"dimensions\":2", s1)
                @test occursin("\"pressureOnlyMode\":true", s1)
                @test occursin("\"gamma\":1.0", s1)
                @test occursin("\"c0\":100.0", s1)
                sid1 = SPHExampleGPU.LiveViewerModule._json_extract_string(s1, "sessionId")
                rf1 = _http_get("127.0.0.1", port, "/api/vtkhdf/frame?id=$(sid1)&frame=0")
                @test occursin("200 OK", rf1.status)
                hdr1 = _parse_sphv_header(rf1.body)
                @test hdr1.particle_count == length(pts_static)
                recs1 = reinterpret(SPHExampleGPU.LiveViewerModule.LiveParticleRecord, rf1.body[97:96 + length(pts_static) * 32])
                for k in eachindex(pts_static)
                    # Linear EOS in shader: 100^2 * (rho - 1000) == Pressure
                    @test 10000.0f0 * (recs1[k].rho - 1000.0f0) ≈ press_static[k] rtol = 1e-3
                    @test (recs1[k].meta & UInt32(0xff)) == UInt32(1) # defaulted to Fluid
                end

                # Open variable-count temporal PolyData & check EOS inference (c0 ≈ 30, rho0 ≈ 1000)
                ep2 = replace(vr_path, "\\" => "\\\\")
                r2 = _http_request("127.0.0.1", port, "POST", "/api/vtkhdf/open";
                    body = "{\"path\":\"$(ep2)\"}", content_type = "application/json")
                @test occursin("200 OK", r2.status)
                s2 = String(r2.body)
                @test occursin("\"frameCount\":3", s2)
                @test occursin("\"pointCounts\":[12,18,9]", s2)
                @test occursin("\"variableResolution\":true", s2)
                c0_inf = SPHExampleGPU.LiveViewerModule._json_extract_number(s2, "c0")
                @test c0_inf !== nothing && abs(c0_inf - 30.0) < 0.5
                sid2 = SPHExampleGPU.LiveViewerModule._json_extract_string(s2, "sessionId")
                for (f0, expected_n) in ((0, 12), (1, 18), (2, 9))
                    rf = _http_get("127.0.0.1", port, "/api/vtkhdf/frame?id=$(sid2)&frame=$(f0)")
                    @test occursin("200 OK", rf.status)
                    @test _parse_sphv_header(rf.body).particle_count == expected_n
                end

                # Directory list endpoint
                r_list = _http_get("127.0.0.1", port, "/api/vtkhdf/list")
                @test occursin("200 OK", r_list.status)
                list_str = String(r_list.body)
                @test occursin("\"files\":[", list_str)
                @test !occursin("_GridCells.vtkhdf", list_str)
            finally
                close(v)
            end

            # Test open_vtkhdf_viewer convenience entry point + GET /api/vtkhdf/session
            v_ov = open_vtkhdf_viewer(static_path; port = 0, open_browser = false)
            try
                @test isopen(v_ov)
                @test length(v_ov.vtkhdf_sessions) == 1
                port = live_viewer_stats(v_ov).port
                r_st = _http_get("127.0.0.1", port, "/api/status")
                @test occursin("200 OK", r_st.status)
                ov_sid = first(keys(v_ov.vtkhdf_sessions))
                r_gs = _http_get("127.0.0.1", port, "/api/vtkhdf/session?id=$(ov_sid)")
                @test occursin("200 OK", r_gs.status)
                gs_body = String(copy(r_gs.body))
                @test occursin("\"sessionId\":\"$(ov_sid)\"", gs_body)
                @test occursin("\"frameCount\":1", gs_body)
            finally
                close(v_ov)
            end
            @test !isopen(v_ov)
            @test isempty(v_ov.vtkhdf_sessions)
            @test isfile(static_path)
        end

        @testset "OpenBoundaries (Frozen reserves), DualSPHysicsSymplectic, & Floating VTKHDF replay" begin
            T = Float32

            # 1. OpenChannel with Frozen reserve particles -> finite non-exploding bounds
            dir_ob = mktempdir()
            water = [SVector(Float64(x), Float64(y)) for x in 0.02:0.02:0.38 for y in 0.02:0.02:0.12]
            inlet = [SVector(0.0, Float64(y)) for y in 0.02:0.02:0.12]
            outlet = [SVector(0.4, Float64(y)) for y in 0.02:0.02:0.12]
            ob_geom0 = [SPHGeometry{2, T}(pts; Density = 1000, Type = Fluid, GroupMarker = m)
                        for (m, pts) in enumerate((water, inlet, outlet))]
            flow = OpenChannel{T}(Inlet = 0.0, Outlet = 0.4, WaterLevel = 0.12, Velocity = 0.5, Spacing = 0.02, Duration = 0.01, InletLayers = 5, OutletLayers = 5)
            ob_geom = open_channel_geometry(ob_geom0, flow)
            ob_meta = SimulationMetaData{2, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "OpenBoundaryLV", SaveLocation = dir_ob,
                SimulationTime = 0.01, OutputTimes = 0.005,
                VisualizeInParaview = false, OpenLogFile = false,
                ExportSingleVTKHDF = true, ExportGridCells = false,
            )
            ob_particles = AllocateDataStructures(ob_geom, ob_meta)
            ob_consts = SimulationConstants{T}(2; dx = T(0.02), g = T(0.0), c₀ = T(20.0))
            ob_kernel = SPHKernelInstance{2, T}(WendlandC2(); h = T(0.03))
            ob_logger = SimulationLogger(dir_ob)
            v_ob = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
            try
                res_ob = RunSimulation(; SimGeometry = ob_geom, SimMetaData = ob_meta, SimConstants = ob_consts,
                    SimKernel = ob_kernel, SimLogger = ob_logger, SimParticles = ob_particles,
                    SimViscosity = ArtificialViscosity(α = 0.05),
                    SimDensityDiffusion = LinearDensityDiffusion(),
                    SimTimeStepping = SymplecticTimeStepping(),
                    SimOpenBoundaries = flow, SimLiveViewer = v_ob)
                @test res_ob.termination_reason == :completed
                @test res_ob.diagnostics.frozen_particles > 0
                port = live_viewer_stats(v_ob).port
                ws = _ws_connect("127.0.0.1", port)
                try
                    got_bin = false
                    for _ in 1:6
                        fr = _ws_read_frame(ws.sock)
                        if fr.opcode == 0x02
                            hdr = _parse_sphv_header(fr.payload)
                            @test isfinite(hdr.bmin[1]) && isfinite(hdr.bmax[1])
                            @test hdr.bmin[1] >= -0.5f0 && hdr.bmax[1] <= 1.0f0
                            got_bin = true
                            break
                        end
                    end
                    @test got_bin
                finally
                    close(ws.sock)
                end
            finally
                close(v_ob)
            end

            # 2. DualSPHysicsSymplectic streaming
            dir_ds = mktempdir()
            kw_ds = _make_tiny_box_case(2, dir_ds; sim_time = 0.005, output_times = 0.005)
            meta_ds = SimulationMetaData{2, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "DualSPHysicsLV", SaveLocation = dir_ds,
                SimulationTime = 0.005, OutputTimes = 0.005,
                GPUDoublePosition = true, GPUUseGraph = false, GPUFixedGrid = false,
                GPUCacheInteractionFields = false, GPUBoundaryForces = false,
                GPULanesPerParticle = 1, ExportSingleVTKHDF = true, ExportGridCells = false,
                VisualizeInParaview = false, OpenLogFile = false,
            )
            p_ds = AllocateDataStructures(kw_ds.SimGeometry, meta_ds)
            l_ds = SimulationLogger(dir_ds)
            v_ds = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
            try
                res_ds = RunSimulation(; SimGeometry = kw_ds.SimGeometry, SimMetaData = meta_ds,
                    SimConstants = kw_ds.SimConstants, SimKernel = kw_ds.SimKernel,
                    SimLogger = l_ds, SimParticles = p_ds,
                    SimViscosity = ArtificialViscosity(α = 0.05),
                    SimDensityDiffusion = FourtakasDensityDiffusion(),
                    SimTimeStepping = DualSPHysicsSymplectic(), SimLiveViewer = v_ds)
                @test res_ds.termination_reason == :completed
                @test occursin("DualSPHysicsSymplectic", v_ds.cached_init_json)
            finally
                close(v_ds)
            end

            # 3. FloatingBodies block extraction in VTKHDF replay
            dir_fl = mktempdir()
            dx = T(0.02)
            consts_fl = SimulationConstants{T}(2; dx = dx, c₀ = T(30.0), CFL = T(0.2))
            kernel_fl = SPHKernelInstance{2, T}(WendlandC2(); dx = dx)
            fl_wall = [SVector{2, Float64}(i * 0.02, -l * 0.02) for l in 0:1 for i in 0:9]
            fl_fluid = [SVector{2, Float64}(i * 0.02, k * 0.02) for k in 1:4 for i in 1:8]
            fl_body = [SVector{2, Float64}(0.08 + i * 0.02, 0.12 + k * 0.02) for k in 0:1 for i in 0:1]
            fl_geom = [
                SPHGeometry{2, T}(fl_wall; Density = consts_fl.ρ₀, GroupMarker = 1, Type = Fixed),
                SPHGeometry{2, T}(fl_fluid; Density = consts_fl.ρ₀, GroupMarker = 2, Type = Fluid),
                SPHGeometry{2, T}(fl_body; Density = consts_fl.ρ₀, GroupMarker = 3, Type = Floating,
                    Floating = FloatingDetails{T}(RelativeWeight = T(0.5))),
            ]
            fl_meta = SimulationMetaData{2, T, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                SimulationName = "FloatingReplayLV", SaveLocation = dir_fl,
                SimulationTime = 0.01, OutputTimes = 0.005,
                ExportSingleVTKHDF = true, ExportGridCells = false,
                VisualizeInParaview = false, OpenLogFile = false,
            )
            fl_particles = AllocateDataStructures(fl_geom, fl_meta)
            fl_logger = SimulationLogger(dir_fl)
            res_fl = RunSimulation(; SimGeometry = fl_geom, SimMetaData = fl_meta,
                SimConstants = consts_fl, SimKernel = kernel_fl, SimLogger = fl_logger,
                SimParticles = fl_particles, SimViscosity = ArtificialViscosity(α = 0.05),
                SimDensityDiffusion = LinearDensityDiffusion(),
                SimTimeStepping = SymplecticTimeStepping())
            @test res_fl.termination_reason == :completed

            fl_path = joinpath(dir_fl, "FloatingReplayLV.vtkhdf")
            v_fl = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
            try
                port = live_viewer_stats(v_fl).port
                ep = replace(fl_path, "\\" => "\\\\")
                r_fl = _http_request("127.0.0.1", port, "POST", "/api/vtkhdf/open";
                    body = "{\"path\":\"$(ep)\"}", content_type = "application/json")
                @test occursin("200 OK", r_fl.status)
                s_fl = String(r_fl.body)
                @test occursin("\"isMultiblock\":true", s_fl)
                @test occursin("\"hasFloating\":true", s_fl)
                @test occursin("\"floatingFrames\":[[", s_fl)
                @test occursin("\"groupMarker\":3", s_fl)
            finally
                close(v_fl)
            end
        end

        @testset "Compare mode assets and concurrent VTKHDF sessions" begin
            dir = mktempdir()
            path_a = joinpath(dir, "sim_a.vtkhdf")
            path_b = joinpath(dir, "sim_b.vtkhdf")
            pts_a = [SVector{3, Float64}(i * 0.05, j * 0.05, 0.0) for j in 0:2 for i in 0:3]
            pts_b = [SVector{3, Float64}(i * 0.05, j * 0.05, 0.0) for j in 0:3 for i in 0:4]
            SaveVTKHDF(path_a, pts_a, ["Pressure"], Float32[100.0f0 * k for k in eachindex(pts_a)])
            SaveVTKHDF(path_b, pts_b, ["Pressure"], Float32[200.0f0 * k for k in eachindex(pts_b)])

            v = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
            try
                port = live_viewer_stats(v).port
                r_idx = _http_get("127.0.0.1", port, "/index.html")
                @test occursin("200 OK", r_idx.status)
                @test haskey(r_idx.headers, "etag")
                r_head = _http_request("127.0.0.1", port, "HEAD", "/index.html")
                @test occursin("200 OK", r_head.status)
                @test isempty(r_head.body)
                @test parse(Int, r_head.headers["content-length"]) == length(r_idx.body)
                r_304 = _http_request("127.0.0.1", port, "GET", "/index.html";
                    extra_headers = ["If-None-Match" => r_idx.headers["etag"]])
                @test occursin("304 Not Modified", r_304.status)
                @test isempty(r_304.body)
                idx_html = String(r_idx.body)
                @test occursin("id=\"btnCompare\"", idx_html)
                @test occursin("id=\"compareBar\"", idx_html)
                @test occursin("id=\"compareDivider\"", idx_html)

                r_js = _http_get("127.0.0.1", port, "/compare_controller.js")
                @test occursin("200 OK", r_js.status)
                @test occursin("class CompareController", String(r_js.body))

                ep_a = replace(path_a, "\\" => "\\\\")
                ep_b = replace(path_b, "\\" => "\\\\")
                r_a = _http_request("127.0.0.1", port, "POST", "/api/vtkhdf/open";
                    body = "{\"path\":\"$(ep_a)\"}", content_type = "application/json")
                r_b = _http_request("127.0.0.1", port, "POST", "/api/vtkhdf/open";
                    body = "{\"path\":\"$(ep_b)\"}", content_type = "application/json")
                @test occursin("200 OK", r_a.status)
                @test occursin("200 OK", r_b.status)
                sid_a = SPHExampleGPU.LiveViewerModule._json_extract_string(String(r_a.body), "sessionId")
                sid_b = SPHExampleGPU.LiveViewerModule._json_extract_string(String(r_b.body), "sessionId")
                @test sid_a != sid_b
                @test length(v.vtkhdf_sessions) == 2

                fa = _http_get("127.0.0.1", port, "/api/vtkhdf/frame?id=$(sid_a)&frame=0")
                fb = _http_get("127.0.0.1", port, "/api/vtkhdf/frame?id=$(sid_b)&frame=0")
                @test occursin("200 OK", fa.status)
                # Second request hits server-side VTKHDF LRU frame cache with identical payload
                fa2 = _http_get("127.0.0.1", port, "/api/vtkhdf/frame?id=$(sid_a)&frame=0")
                @test occursin("200 OK", fa2.status)
                @test fa2.body == fa.body
                sess_a = v.vtkhdf_sessions[sid_a]
                @test !isempty(sess_a.frame_cache) && sess_a.cache_bytes > 0
                @test occursin("200 OK", fb.status)
                @test _parse_sphv_header(fa.body).particle_count == length(pts_a)
                @test _parse_sphv_header(fb.body).particle_count == length(pts_b)

                r_del_b = _http_request("127.0.0.1", port, "DELETE", "/api/vtkhdf/session?id=$(sid_b)")
                @test occursin("200 OK", r_del_b.status)
                @test length(v.vtkhdf_sessions) == 1
                fa2 = _http_get("127.0.0.1", port, "/api/vtkhdf/frame?id=$(sid_a)&frame=0")
                @test occursin("200 OK", fa2.status)
                @test _parse_sphv_header(fa2.body).particle_count == length(pts_a)
            finally
                close(v)
            end
        end

        @testset "ISPHTimeStepping FIELD_DIRECT_PRESSURE live streaming, slim OutputVariables & VTKHDF replay" begin
            @test SPHExampleGPU.LiveViewerModule.FIELD_DIRECT_PRESSURE == UInt32(128)

            function _decode_direct_pressures(payload::Vector{UInt8})
                hdr = _parse_sphv_header(payload)
                n = Int(hdr.particle_count)
                g = Int(hdr.grid_cell_count)
                has_acc = (hdr.field_mask & SPHExampleGPU.LiveViewerModule.FIELD_ACCELERATION) != 0
                has_prs = (hdr.field_mask & SPHExampleGPU.LiveViewerModule.FIELD_DIRECT_PRESSURE) != 0
                acc_bytes = has_acc ? n * 4 : 0
                prs_bytes = has_prs ? n * 4 : 0
                @test length(payload) == 96 + n * 32 + g * 16 + acc_bytes + prs_bytes
                has_prs || return Float32[]
                prs_off = 96 + n * 32 + g * 16 + acc_bytes
                return Float32[ltoh(x) for x in reinterpret(Float32, @view payload[(prs_off + 1):(prs_off + prs_bytes)])]
            end

            # 1. Host packing unit test: non-finite sanitization, Acceleration + Pressure ordering & striding
            v_unit = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
            try
                sp_u = StructArray((;
                    Position = SVector{2, Float64}[SVector(0.0, 0.0), SVector(0.1, 0.0), SVector(0.2, 0.0), SVector(0.3, 0.0)],
                    Velocity = SVector{2, Float32}[SVector(0.0f0, 0.0f0) for _ in 1:4],
                    Density = Float32[1000, 1000, 1000, 1000],
                    Acceleration = SVector{2, Float32}[SVector(3.0f0, 4.0f0), SVector(0.0f0, 2.0f0), SVector(1.0f0, 0.0f0), SVector(0.0f0, 0.0f0)],
                    Pressure = Float32[1250.5f0, -30.0f0, NaN32, 4200.25f0],
                    Type = ParticleType[Fluid, Fluid, Fixed, Fluid],
                    GroupMarker = UInt[1, 1, 2, 1],
                ))
                SPHExampleGPU.LiveViewerModule.publish_host_frame!(v_unit, sp_u;
                    frame_index = 1, iteration = 1, sim_time = 0.0, dt = 1e-3,
                    wall_time = 0.0, force = true)
                sleep(0.05)
                ws_u = _ws_connect("127.0.0.1", live_viewer_stats(v_unit).port)
                try
                    _ws_read_frame(ws_u.sock) # hello
                    fr = _ws_read_frame(ws_u.sock)
                    @test fr.opcode == 0x02
                    hdr = _parse_sphv_header(fr.payload)
                    @test (hdr.field_mask & SPHExampleGPU.LiveViewerModule.FIELD_ACCELERATION) != 0
                    @test (hdr.field_mask & SPHExampleGPU.LiveViewerModule.FIELD_DIRECT_PRESSURE) != 0
                    prs = _decode_direct_pressures(fr.payload)
                    @test prs == Float32[1250.5f0, -30.0f0, 0.0f0, 4200.25f0]
                    # Density in LiveParticleRecord must remain untouched (~1000)
                    recs = reinterpret(SPHExampleGPU.LiveViewerModule.LiveParticleRecord, fr.payload[97:(96 + 4 * 32)])
                    @test all(r -> r.rho == 1000.0f0, recs)
                finally
                    close(ws_u.sock)
                end
            finally
                close(v_unit)
            end

            # 2. Full 2D GPU ISPH hydrostatic tank: live streaming (Grid + Acc + DirectPressure) + VTKHDF replay
            dx = 0.05
            h = 1.5 * dx
            nx, ny = 12, 10
            walls = SVector{2, Float64}[]
            fluid = SVector{2, Float64}[]
            for j in -3:(ny + 4), i in -3:(nx + 2)
                p = SVector((i + 0.5) * dx, (j + 0.5) * dx)
                if j < 0 || i < 0 || i >= nx
                    j <= ny + 2 && push!(walls, p)
                elseif j < ny
                    push!(fluid, p)
                end
            end

            function _run_isph_live_case(out_vars::Vector{String}, export_grid::Bool)
                dir = mktempdir()
                geoms = [
                    SPHGeometry{2, Float32}(fluid; Density = 1000.0f0, GroupMarker = 1, Type = Fluid),
                    SPHGeometry{2, Float32}(walls; Density = 1000.0f0, GroupMarker = 2, Type = Fixed),
                ]
                ts = ISPHTimeStepping(
                    rtol = 1e-4,
                    maxiter = 200,
                    free_surface = true,
                    free_surface_threshold = 0.75,
                    density_invariant = true,
                    density_relaxation = 0.01,
                    boundary_pressure_bc = :adami,
                    shifting_strength = 0.2,
                    fixed_dt = 0.005,
                )
                meta = SimulationMetaData{2, Float32, NoShifting, NoKernelOutput, NoMDBC, NoLog}(
                    SimulationName = "ISPHLiveTest",
                    SaveLocation = dir,
                    SimulationTime = 0.04,
                    OutputTimes = 0.02,
                    OutputVariables = out_vars,
                    ExportSingleVTKHDF = true,
                    ExportGridCells = export_grid,
                    VisualizeInParaview = false,
                    OpenLogFile = false,
                    GPUClipTimeStepToOutput = true,
                    GPUAsyncOutput = true,
                    GPUDeterministicSort = true,
                    TimeSteppingMode = ts,
                )
                consts = SimulationConstants{Float32}(2; dx = dx, ρ₀ = 1000.0, g = 9.81, c₀ = 10.0)
                kernel = SPHKernelInstance{2, Float32}(WendlandC2(); h = Float32(h))
                logger = SimulationLogger(dir)
                sp = AllocateDataStructures(geoms, meta)
                v = LiveViewer(; port = 0, open_browser = false, keep_alive = true, max_fps = 60.0, retain_frames = true)
                received_text = String[]
                received_bin = Vector{UInt8}[]
                port = live_viewer_stats(v).port
                ws = _ws_connect("127.0.0.1", port)
                _ws_read_frame(ws.sock) # hello
                _ws_send_masked_text(ws.sock, "{\"type\":\"config\",\"paused\":false,\"sendGrid\":$(export_grid ? "true" : "false"),\"maxFps\":60}")
                sleep(0.05)
                reader = @async begin
                    while isopen(ws.sock)
                        fr = try _ws_read_frame(ws.sock) catch; break end
                        fr.opcode == 0x01 && push!(received_text, String(fr.payload))
                        fr.opcode == 0x02 && push!(received_bin, fr.payload)
                        fr.opcode == 0x08 && break
                    end
                end
                res = RunSimulation(
                    SimGeometry = geoms, SimMetaData = meta, SimConstants = consts,
                    SimLogger = logger, SimParticles = sp, SimKernel = kernel,
                    SimViscosity = Laminar(ν₀ = 0.01),
                    SimDensityDiffusion = ZeroDensityDiffusion(),
                    SimTimeStepping = ts,
                    SimLiveViewer = v,
                )
                isopen(logger.LoggerIo) && close(logger.LoggerIo)
                t0 = time()
                while !any(s -> occursin("\"type\":\"sim_end\"", s), received_text) && (time() - t0) < 3.0
                    sleep(0.02)
                end
                close(ws.sock)
                wait(reader)
                return (; dir, res, sp, v, received_text, received_bin)
            end

            # Case A: Full OutputVariables (Density, Pressure, Velocity, Acceleration, Type, GroupMarker) + GridCells
            case_a = _run_isph_live_case(["Density", "Pressure", "Velocity", "Acceleration", "Type", "GroupMarker"], true)
            mid_prs_a = Float32[]
            try
                @test case_a.res.termination_reason == :completed
                @test any(s -> occursin("\"type\":\"sim_init\"", s) && occursin("ISPHTimeStepping", s), case_a.received_text)
                @test length(case_a.received_bin) >= 3 # initial + mid-run download + final

                # Every streamed frame (initial, mid-run download, final) carries FIELD_DIRECT_PRESSURE
                for payload in case_a.received_bin
                    hdr = _parse_sphv_header(payload)
                    @test (hdr.field_mask & SPHExampleGPU.LiveViewerModule.FIELD_DIRECT_PRESSURE) != 0
                    @test (hdr.field_mask & SPHExampleGPU.LiveViewerModule.FIELD_ACCELERATION) != 0
                    prs = _decode_direct_pressures(payload)
                    @test length(prs) == Int(hdr.particle_count)
                    @test all(isfinite, prs)
                end

                # Final frame matches host SimParticles.Pressure bit-for-bit & carries non-zero PPE pressure field
                final_payload = last(case_a.received_bin)
                final_hdr = _parse_sphv_header(final_payload)
                @test (final_hdr.flags & UInt32(1)) != 0 # FRAME_FLAG_FINAL
                final_prs = _decode_direct_pressures(final_payload)
                @test final_prs == Float32.(case_a.sp.Pressure)
                @test maximum(abs, final_prs) > 100.0f0
                @test maximum(final_prs) - minimum(final_prs) > 100.0f0

                # Mid-run download frame (retained frame index 1 -> t = 0.02 s) matches VTKHDF frame 1 Pressure bit-for-bit
                port = live_viewer_stats(case_a.v).port
                r_mid = _http_get("127.0.0.1", port, "/api/live/frame?index=1")
                @test occursin("200 OK", r_mid.status)
                mid_hdr = _parse_sphv_header(r_mid.body)
                @test (mid_hdr.field_mask & SPHExampleGPU.LiveViewerModule.FIELD_DIRECT_PRESSURE) != 0
                mid_prs_a = _decode_direct_pressures(r_mid.body)
                @test maximum(abs, mid_prs_a) > 100.0f0

                # VTKHDF replay of the ISPH archive sets directPressureMode = true & streams FIELD_DIRECT_PRESSURE
                h5path = joinpath(case_a.dir, "ISPHLiveTest.vtkhdf")
                @test isfile(h5path)
                ep = replace(h5path, "\\" => "\\\\")
                r_open = _http_request("127.0.0.1", port, "POST", "/api/vtkhdf/open";
                    body = "{\"path\":\"$(ep)\"}", content_type = "application/json")
                @test occursin("200 OK", r_open.status)
                open_str = String(copy(r_open.body))
                @test occursin("\"directPressureMode\":true", open_str)
                @test occursin("\"pressureOnlyMode\":false", open_str)
                sid = SPHExampleGPU.LiveViewerModule._json_extract_string(open_str, "sessionId")
                r_f1 = _http_get("127.0.0.1", port, "/api/vtkhdf/frame?id=$(sid)&frame=1")
                @test occursin("200 OK", r_f1.status)
                @test _decode_direct_pressures(r_f1.body) == mid_prs_a
                r_last = _http_get("127.0.0.1", port, "/api/vtkhdf/frame?id=$(sid)&frame=2")
                @test occursin("200 OK", r_last.status)
                vtk_hdr = _parse_sphv_header(r_last.body)
                @test (vtk_hdr.field_mask & SPHExampleGPU.LiveViewerModule.FIELD_DIRECT_PRESSURE) != 0
                vtk_prs = _decode_direct_pressures(r_last.body)
                @test vtk_prs == Float32.(case_a.sp.Pressure)
            finally
                close(case_a.v)
            end

            # Case B: Slim ISPH OutputVariables (["Velocity", "Density"] — NO "Pressure") still streams
            # FIELD_DIRECT_PRESSURE to LiveViewer without adding Pressure to VTKHDF PointData!
            case_b = _run_isph_live_case(["Velocity", "Density"], false)
            try
                @test case_b.res.termination_reason == :completed
                port = live_viewer_stats(case_b.v).port
                r_mid = _http_get("127.0.0.1", port, "/api/live/frame?index=1")
                @test occursin("200 OK", r_mid.status)
                mid_hdr = _parse_sphv_header(r_mid.body)
                @test (mid_hdr.field_mask & SPHExampleGPU.LiveViewerModule.FIELD_DIRECT_PRESSURE) != 0
                mid_prs_b = _decode_direct_pressures(r_mid.body)
                @test mid_prs_b == mid_prs_a

                h5path = joinpath(case_b.dir, "ISPHLiveTest.vtkhdf")
                h5open(h5path, "r") do f
                    pkeys = sort(collect(keys(f["VTKHDF/PointData"])))
                    @test pkeys == ["Density", "Velocity"]
                end
            finally
                close(case_b.v)
            end

            # Case C: Constant-density + varying-pressure VTKHDF WITHOUT embedded metadata -> auto directPressureMode
            dir_c = mktempdir()
            raw_isph_path = joinpath(dir_c, "raw_isph_no_meta.vtkhdf")
            pts_c = [SVector{3, Float64}(i * 0.05, j * 0.05, 0.0) for j in 0:3 for i in 0:3]
            rho_c = fill(1000.0f0, length(pts_c))
            prs_c = Float32[9810.0f0 * (0.2f0 - Float32(p[2])) for p in pts_c]
            typ_c = fill(Int8(1), length(pts_c))
            SaveVTKHDF(raw_isph_path, pts_c, ["Density", "Pressure", "Type"], rho_c, prs_c, typ_c)
            v_c = LiveViewer(; port = 0, open_browser = false, keep_alive = true)
            try
                port = live_viewer_stats(v_c).port
                ep = replace(raw_isph_path, "\\" => "\\\\")
                r_c = _http_request("127.0.0.1", port, "POST", "/api/vtkhdf/open";
                    body = "{\"path\":\"$(ep)\"}", content_type = "application/json")
                @test occursin("200 OK", r_c.status)
                s_c = String(copy(r_c.body))
                @test occursin("\"directPressureMode\":true", s_c)
                sid_c = SPHExampleGPU.LiveViewerModule._json_extract_string(s_c, "sessionId")
                rf_c = _http_get("127.0.0.1", port, "/api/vtkhdf/frame?id=$(sid_c)&frame=0")
                @test occursin("200 OK", rf_c.status)
                @test _decode_direct_pressures(rf_c.body) == prs_c
            finally
                close(v_c)
            end
        end
    end
end
