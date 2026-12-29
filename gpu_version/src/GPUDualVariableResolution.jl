# Included in VariableResolution. Dual-GPU VariableResolution backend:
# - Places the coarse domain on GPU 0 (`dev0`) and the fine domain on GPU 1 (`dev1`)
#   for 2-domain WCSPH VariableResolution (exercised on both `(0, 1)` hardware and
#   virtual `(0, 0)` testing), overlapping coarse & fine force evaluations and splitting
#   VRAM across both devices, with device-compacted interface-zone exchange over P2P or
#   persistent portable pinned host staging (`MEMHOSTALLOC_PORTABLE`) and reused shadow
#   `CellListWorkspace` buffers on each peer GPU.
# - Nested hierarchies (`config.child !== nothing`), body-attached VR (`config.follow !== nothing`),
#   and VRISPH (`ISPHTimeStepping`) run cleanly on `dev0` with an explicit fallback recorded
#   in `result.configuration.fallbacks` and `result.diagnostics.dual_gpu`.

import ..GPUDualDevice as _DualDev

struct VRInterfaceParticle{D, T, TP}
    pos::SVector{D, TP}
    vel::SVector{D, T}
    rho::T
    p::T
    typ::ParticleType
end

@inline VRInterfaceParticle{D, T, TP}(pos::SVector{D, TP}, vel::SVector{D, T}, rho::T, typ::ParticleType) where {D, T, TP} =
    VRInterfaceParticle{D, T, TP}(pos, vel, rho, zero(T), typ)

struct VRShadowParticles{D, T, TP}
    Position::CuVector{SVector{D, TP}}
    Velocity::CuVector{SVector{D, T}}
    Density::CuVector{T}
    Type::CuVector{ParticleType}
    origin::SVector{D, Float64}
end

Base.length(p::VRShadowParticles) = length(p.Position)

mutable struct VRDirectionalExchange{D, T, TP, CL}
    src_dev::CuDevice
    dst_dev::CuDevice
    transfer_mode::Symbol
    deterministic::Bool
    has_pressure::Bool
    # Sender-side device buffers (on `src_dev`)
    count_dev::CuVector{Int32}
    count_host::_DualDev.PortableHostBuffer{Int32}
    send_buf::CuVector{VRInterfaceParticle{D, T, TP}}
    # Persistent portable pinned host staging (used only when `transfer_mode === :host_staged`)
    host_stage::_DualDev.PortableHostBuffer{VRInterfaceParticle{D, T, TP}}
    # Receiver-side persistent shadow buffers + reused CellListWorkspace (on `dst_dev`)
    recv_buf::CuVector{VRInterfaceParticle{D, T, TP}}
    pos_in::CuVector{SVector{D, TP}}
    pos_out::CuVector{SVector{D, TP}}
    vel_in::CuVector{SVector{D, T}}
    vel_out::CuVector{SVector{D, T}}
    rho_in::CuVector{T}
    rho_out::CuVector{T}
    p_in::CuVector{T}
    p_out::CuVector{T}
    typ_in::CuVector{ParticleType}
    typ_out::CuVector{ParticleType}
    cl_reorder_scratch::CuVector{Int32}
    cl_multi::CuVector{Int32}
    cells::CL
    shadow_cap::Int
    # Diagnostics
    growths::Int
    exchanges::Int
    peak_count::Int
end

function VRDirectionalExchange{D, T, TP}(src_dev::CuDevice, dst_dev::CuDevice, transfer_mode::Symbol;
                                         initial_cap::Int = 256, x_reach::Int = 1, partitioned::Bool = true,
                                         max_cells::Int = 2_000_000, deterministic::Bool = false,
                                         has_pressure::Bool = false) where {D, T, TP}
    cap = max(64, initial_cap)
    Rec = VRInterfaceParticle{D, T, TP}
    count_dev, send_buf = CUDA.device!(src_dev) do
        (CUDA.zeros(Int32, 1), CuVector{Rec}(undef, cap))
    end
    count_host = _DualDev.PortableHostBuffer{Int32}(1)
    host_stage = transfer_mode === :host_staged ?
        _DualDev.PortableHostBuffer{Rec}(cap) :
        _DualDev.PortableHostBuffer{Rec}(0)
    recv_buf, pos_in, pos_out, vel_in, vel_out, rho_in, rho_out, p_in, p_out, typ_in, typ_out, cl_reorder, cl_multi, cells =
        CUDA.device!(dst_dev) do
            cl = CellListWorkspace{D, TP}(cap; reach = 1, x_reach, partitioned, max_cells, deterministic)
            (CuVector{Rec}(undef, cap),
             CuVector{SVector{D, TP}}(undef, cap), CuVector{SVector{D, TP}}(undef, cap),
             CuVector{SVector{D, T}}(undef, cap),  CuVector{SVector{D, T}}(undef, cap),
             CuVector{T}(undef, cap),              CuVector{T}(undef, cap),
             CuVector{T}(undef, has_pressure ? cap : 0), CuVector{T}(undef, has_pressure ? cap : 0),
             CuVector{ParticleType}(undef, cap),   CuVector{ParticleType}(undef, cap),
             cl.ReorderScratch,                    cl.MultiCells,
             cl)
        end
    return VRDirectionalExchange{D, T, TP, typeof(cells)}(
        src_dev, dst_dev, transfer_mode, deterministic, has_pressure,
        count_dev, count_host, send_buf, host_stage,
        recv_buf, pos_in, pos_out, vel_in, vel_out, rho_in, rho_out, p_in, p_out, typ_in, typ_out,
        cl_reorder, cl_multi, cells, cap,
        0, 0, 0)
end

struct DualVRExchangeWorkspace{D, T, TP, CL}
    c2f::VRDirectionalExchange{D, T, TP, CL}
    f2c::VRDirectionalExchange{D, T, TP, CL}
end

function DualVRExchangeWorkspace{D, T, TP}(dev0::CuDevice, dev1::CuDevice, transfer_mode::Symbol;
                                           initial_cap::Int = 256, x_reach::Int = 1, partitioned::Bool = true,
                                           max_cells::Int = 2_000_000, deterministic::Bool = false,
                                           has_pressure::Bool = false) where {D, T, TP}
    c2f = VRDirectionalExchange{D, T, TP}(dev0, dev1, transfer_mode;
        initial_cap, x_reach, partitioned, max_cells, deterministic, has_pressure)
    f2c = VRDirectionalExchange{D, T, TP}(dev1, dev0, transfer_mode;
        initial_cap, x_reach, partitioned, max_cells, deterministic, has_pressure)
    return DualVRExchangeWorkspace(c2f, f2c)
end

function free_dual_vr_exchange!(ex::VRDirectionalExchange)
    _DualDev.free_portable!(ex.count_host)
    _DualDev.free_portable!(ex.host_stage)
    return nothing
end

function free_dual_vr_exchange!(ws::DualVRExchangeWorkspace)
    free_dual_vr_exchange!(ws.c2f)
    free_dual_vr_exchange!(ws.f2c)
    return nothing
end

free_dual_vr_exchange!(::Nothing) = nothing

function _vr_pack_interface_kernel!(send_buf::CuDeviceVector{VRInterfaceParticle{D, T, TP}},
                                    count_dev::CuDeviceVector{Int32},
                                    pos, vel, rho, press, typ,
                                    src_origin::SVector{D, Float64}, dst_origin::SVector{D, Float64},
                                    lo::SVector{D, Float64}, hi::SVector{D, Float64},
                                    n::Int32, cap::Int32) where {D, T, TP}
    i = thread_index()
    i > n && return nothing
    @inbounds if typ[i] != Frozen
        xw = SVector{D, Float64}(pos[i]) + src_origin
        if inside_box(xw, lo, hi)
            slot = CUDA.atomic_add!(pointer(count_dev, 1), Int32(1)) + Int32(1)
            if slot <= cap
                p_dst = SVector{D, TP}(xw - dst_origin)
                pval = press === nothing ? zero(T) : press[i]
                send_buf[slot] = VRInterfaceParticle{D, T, TP}(p_dst, vel[i], rho[i], pval, typ[i])
            end
        end
    end
    return nothing
end

function _vr_unpack_interface_kernel!(pos_in, vel_in, rho_in, p_in, typ_in,
                                      recv_buf::CuDeviceVector{VRInterfaceParticle{D, T, TP}},
                                      m::Int32) where {D, T, TP}
    i = thread_index()
    i > m && return nothing
    @inbounds begin
        rec = recv_buf[i]
        pos_in[i] = rec.pos
        vel_in[i] = rec.vel
        rho_in[i] = rec.rho
        if p_in !== nothing
            p_in[i] = rec.p
        end
        typ_in[i] = rec.typ
    end
    return nothing
end

function _vr_ensure_shadow_capacity!(ex::VRDirectionalExchange{D, T, TP}, m::Int) where {D, T, TP}
    m <= ex.shadow_cap && return nothing
    new_cap = max(m, ceil(Int, 1.35 * m), 256)
    Rec = VRInterfaceParticle{D, T, TP}
    ex.recv_buf = CuVector{Rec}(undef, new_cap)
    ex.pos_in   = CuVector{SVector{D, TP}}(undef, new_cap)
    ex.pos_out  = CuVector{SVector{D, TP}}(undef, new_cap)
    ex.vel_in   = CuVector{SVector{D, T}}(undef, new_cap)
    ex.vel_out  = CuVector{SVector{D, T}}(undef, new_cap)
    ex.rho_in   = CuVector{T}(undef, new_cap)
    ex.rho_out  = CuVector{T}(undef, new_cap)
    if ex.has_pressure
        ex.p_in  = CuVector{T}(undef, new_cap)
        ex.p_out = CuVector{T}(undef, new_cap)
    end
    ex.typ_in   = CuVector{ParticleType}(undef, new_cap)
    ex.typ_out  = CuVector{ParticleType}(undef, new_cap)
    ex.cl_reorder_scratch = CuVector{Int32}(undef, 2 * new_cap)
    ex.cells.ReorderScratch = ex.cl_reorder_scratch
    ex.cl_multi = ex.deterministic ? CuVector{Int32}(undef, max(1, cld(new_cap, 2))) : CuVector{Int32}(undef, 0)
    ex.shadow_cap = new_cap
    ex.growths += 1
    return nothing
end

function _vr_pack_interface_device!(ex::VRDirectionalExchange{D, T, TP},
                                    src_domain::ResolutionDomain, dst_origin::SVector{D, Float64},
                                    limits, src_is_fine::Bool, pad::Float64;
                                    src_pressure = nothing) where {D, T, TP}
    p = src_domain.particles
    n = Int32(length(p))
    base_lim = resolution_base(limits)
    lo = (src_is_fine ? base_lim.coarse_outer_lo : base_lim.fine_outer_lo) .- pad
    hi = (src_is_fine ? base_lim.coarse_outer_hi : base_lim.fine_outer_hi) .+ pad
    src_origin = p.origin
    threads = 256
    blocks = cld(Int(n), threads)

    fill!(ex.count_dev, Int32(0))
    if n > Int32(0)
        @cuda threads=threads blocks=blocks _vr_pack_interface_kernel!(
            ex.send_buf, ex.count_dev, p.Position, p.Velocity, p.Density, src_pressure, p.Type,
            src_origin, dst_origin, lo, hi, n, Int32(length(ex.send_buf)))
    end
    GC.@preserve ex unsafe_copyto!(pointer(ex.count_host.arr), pointer(ex.count_dev), 1; async = false)
    m = Int(ex.count_host.arr[1])
    if m > length(ex.send_buf)
        new_cap = max(m, ceil(Int, 1.35 * m), 256)
        ex.send_buf = CuVector{VRInterfaceParticle{D, T, TP}}(undef, new_cap)
        ex.growths += 1
        fill!(ex.count_dev, Int32(0))
        @cuda threads=threads blocks=blocks _vr_pack_interface_kernel!(
            ex.send_buf, ex.count_dev, p.Position, p.Velocity, p.Density, src_pressure, p.Type,
            src_origin, dst_origin, lo, hi, n, Int32(new_cap))
    end
    ex.exchanges += 1
    if m > ex.peak_count
        ex.peak_count = m
    end
    return m
end

function _vr_transfer_and_build_shadow!(ex::VRDirectionalExchange{D, T, TP}, m::Int,
                                        src_kernel, src_constants, src_fine::Bool,
                                        dst_origin::SVector{D, Float64}) where {D, T, TP}
    m == 0 && return nothing
    bytes = m * sizeof(VRInterfaceParticle{D, T, TP})

    CUDA.device!(ex.dst_dev) do
        _vr_ensure_shadow_capacity!(ex, m)
    end

    if ex.transfer_mode === :host_staged
        _DualDev.ensure_capacity!(ex.host_stage, m)
        CUDA.device!(ex.src_dev) do
            GC.@preserve ex unsafe_copyto!(pointer(ex.host_stage.arr), pointer(ex.send_buf), m; async = false)
        end
        CUDA.device!(ex.dst_dev) do
            GC.@preserve ex unsafe_copyto!(pointer(ex.recv_buf), pointer(ex.host_stage.arr), m; async = false)
        end
    elseif ex.src_dev == ex.dst_dev
        CUDA.device!(ex.dst_dev) do
            copyto!(view(ex.recv_buf, 1:m), view(ex.send_buf, 1:m))
        end
    else
        src_ctx = CUDA.device!(ex.src_dev) do; CUDA.context(); end
        dst_ctx = CUDA.device!(ex.dst_dev) do; CUDA.context(); end
        CUDA.device!(ex.src_dev) do
            s = CUDA.stream()
            CUDA.CUDACore.cuMemcpyPeerAsync(pointer(ex.recv_buf), dst_ctx, pointer(ex.send_buf), src_ctx, bytes, s)
            CUDA.synchronize(s)
        end
    end

    return CUDA.device!(ex.dst_dev) do
        pos_in_v  = _DualDev._subcu(ex.pos_in, m)
        pos_out_v = _DualDev._subcu(ex.pos_out, m)
        vel_in_v  = _DualDev._subcu(ex.vel_in, m)
        vel_out_v = _DualDev._subcu(ex.vel_out, m)
        rho_in_v  = _DualDev._subcu(ex.rho_in, m)
        rho_out_v = _DualDev._subcu(ex.rho_out, m)
        p_in_v    = ex.has_pressure ? _DualDev._subcu(ex.p_in, m) : nothing
        p_out_v   = ex.has_pressure ? _DualDev._subcu(ex.p_out, m) : nothing
        typ_in_v  = _DualDev._subcu(ex.typ_in, m)
        typ_out_v = _DualDev._subcu(ex.typ_out, m)

        @cuda threads=256 blocks=cld(m, 256) _vr_unpack_interface_kernel!(
            pos_in_v, vel_in_v, rho_in_v, p_in_v, typ_in_v, ex.recv_buf, Int32(m))

        cl = ex.cells
        cl.Perm = _DualDev._subcu(ex.cl_reorder_scratch, m)
        cl.CellIDScratch = _DualDev._subcu_offset(ex.cl_reorder_scratch, ex.shadow_cap, m)
        cl.MultiCells = ex.deterministic ?
            _DualDev._subcu(ex.cl_multi, max(1, cld(m, 2))) :
            CuVector{Int32}(undef, 0)

        if ex.has_pressure
            GPUCellGrid.update_cell_list!(cl, pos_in_v, src_kernel.H⁻¹,
                (pos_in_v, vel_in_v, rho_in_v, p_in_v, typ_in_v),
                (pos_out_v, vel_out_v, rho_out_v, p_out_v, typ_out_v);
                particle_types = typ_in_v)
            particles = VRShadowParticles{D, T, TP}(pos_out_v, vel_out_v, rho_out_v, typ_out_v, dst_origin)
            base = (; particles, cells = cl, kernel = src_kernel, constants = src_constants, fine = src_fine)
            return (; base, pressure = p_out_v)
        end

        GPUCellGrid.update_cell_list!(cl, pos_in_v, src_kernel.H⁻¹,
            (pos_in_v, vel_in_v, rho_in_v, typ_in_v),
            (pos_out_v, vel_out_v, rho_out_v, typ_out_v);
            particle_types = typ_in_v)

        particles = VRShadowParticles{D, T, TP}(pos_out_v, vel_out_v, rho_out_v, typ_out_v, dst_origin)
        return (; particles, cells = cl, kernel = src_kernel, constants = src_constants, fine = src_fine)
    end
end

function _dual_vr_isph_exchange_buffers!(
    target::VRISPHDomain, source::VRISPHDomain, limits,
    ex::Union{Nothing, VRDirectionalExchange}, dst_dev::CuDevice;
    update_vel_rho::Bool = true, update_pressure::Bool = true,
    pressure_dst = target.pressure, track_diff::Bool = false, clamp_neg_p::Bool = false,
)
    if ex === nothing
        return CUDA.device!(dst_dev) do
            _vr_isph_exchange_buffers!(target, source, limits;
                update_vel_rho, update_pressure, pressure_dst, track_diff, clamp_neg_p)
        end
    end
    sd = source.base
    pad = 2.0 * Float64(sd.kernel.H) + 2.0 * Float64(sd.constants.dx)
    m = CUDA.device!(ex.src_dev) do
        _vr_pack_interface_device!(ex, sd, target.base.particles.origin, limits, sd.fine, pad;
            src_pressure = source.pressure)
    end
    shadow = _vr_transfer_and_build_shadow!(ex, m, sd.kernel, sd.constants, sd.fine, target.base.particles.origin)
    shadow === nothing && return (0.0, 0.0)
    return CUDA.device!(dst_dev) do
        _vr_isph_exchange_buffers!(target, shadow, limits;
            update_vel_rho, update_pressure, pressure_dst, track_diff, clamp_neg_p)
    end
end

function _dual_vr_isph_transfer_particles!(
    target::VRISPHDomain, source::VRISPHDomain, limits, dt::Float64,
    ex::Union{Nothing, VRDirectionalExchange}, dst_dev::CuDevice;
    clamp_neg_p::Bool = false,
)
    if ex === nothing
        return CUDA.device!(dst_dev) do
            _vr_isph_transfer_particles!(target, source, limits, dt; clamp_neg_p)
        end
    end
    sd = source.base
    pad = 2.0 * Float64(sd.kernel.H) + 2.0 * Float64(sd.constants.dx)
    m = CUDA.device!(ex.src_dev) do
        _vr_pack_interface_device!(ex, sd, target.base.particles.origin, limits, sd.fine, pad;
            src_pressure = source.pressure)
    end
    shadow = _vr_transfer_and_build_shadow!(ex, m, sd.kernel, sd.constants, sd.fine, target.base.particles.origin)
    shadow === nothing && return false
    return CUDA.device!(dst_dev) do
        _vr_isph_transfer_particles!(target, shadow, limits, dt; clamp_neg_p)
    end
end

# Legacy host-side shadow builder retained for unit tests that supply host-resident `iface` tuples.
function _vr_build_shadow_source(iface, dst_origin::SVector{D, Float64}, ::Type{TP}, ::Type{T},
                                 x_reach::Int, partitioned::Bool) where {D, TP, T}
    m = length(iface.pos)
    m == 0 && return nothing
    dev = CUDA.device()
    ex = VRDirectionalExchange{D, T, TP}(dev, dev, :p2p; initial_cap = max(64, m), x_reach, partitioned)
    recs = Vector{VRInterfaceParticle{D, T, TP}}(undef, m)
    @inbounds for i in 1:m
        p_dst = SVector{D, TP}(SVector{D, Float64}(iface.pos[i]) - dst_origin)
        recs[i] = VRInterfaceParticle{D, T, TP}(p_dst, SVector{D, T}(iface.vel[i]), T(iface.rho[i]), iface.typ[i])
    end
    copyto!(view(ex.send_buf, 1:m), recs)
    return _vr_transfer_and_build_shadow!(ex, m, iface.kernel, iface.constants, iface.fine, dst_origin)
end

function _dual_vr_exchange_and_transfer!(coarse::ResolutionDomain, fine::ResolutionDomain,
                                         dev0::CuDevice, dev1::CuDevice, same_device::Bool,
                                         limits, dt::Float64, ::Val{D}, ::Type{TP}, ::Type{T},
                                         x_reach::Int, partitioned::Bool;
                                         exchange_ws::Union{Nothing, DualVRExchangeWorkspace} = nothing) where {D, TP, T}
    if same_device && exchange_ws === nothing
        return CUDA.device!(dev0) do
            created_c = transfer_particles!(coarse, fine, limits, dt)
            created_f = transfer_particles!(fine, coarse, limits, dt)
            exchange_buffers!(coarse, fine, limits)
            exchange_buffers!(fine, coarse, limits)
            created_c && rebuild_domain!(coarse)
            created_f && rebuild_domain!(fine)
            return (created_c, created_f)
        end
    end
    # Cross-GPU device-compacted interface-zone exchange (P2P or persistent portable pinned staging + reused shadow CellListWorkspace)
    ws = exchange_ws === nothing ?
        DualVRExchangeWorkspace{D, T, TP}(dev0, dev1, :host_staged; x_reach, partitioned) :
        exchange_ws
    try
        pad_c = 2.0 * Float64(coarse.kernel.H) + 2.0 * Float64(coarse.constants.dx)
        pad_f = 2.0 * Float64(fine.kernel.H) + 2.0 * Float64(fine.constants.dx)
        m_c = CUDA.device!(dev0) do
            _vr_pack_interface_device!(ws.c2f, coarse, fine.particles.origin, limits, false, pad_c)
        end
        m_f = CUDA.device!(dev1) do
            _vr_pack_interface_device!(ws.f2c, fine, coarse.particles.origin, limits, true, pad_f)
        end
        shadow_f = _vr_transfer_and_build_shadow!(ws.f2c, m_f, fine.kernel, fine.constants, fine.fine, coarse.particles.origin)
        shadow_c = _vr_transfer_and_build_shadow!(ws.c2f, m_c, coarse.kernel, coarse.constants, coarse.fine, fine.particles.origin)
        created_c = CUDA.device!(dev0) do
            if shadow_f !== nothing
                c = transfer_particles!(coarse, shadow_f, limits, dt)
                exchange_buffers!(coarse, shadow_f, limits)
                c && rebuild_domain!(coarse)
                return c
            end
            return false
        end
        created_f = CUDA.device!(dev1) do
            if shadow_c !== nothing
                f = transfer_particles!(fine, shadow_c, limits, dt)
                exchange_buffers!(fine, shadow_c, limits)
                f && rebuild_domain!(fine)
                return f
            end
            return false
        end
        return (created_c, created_f)
    finally
        exchange_ws === nothing && free_dual_vr_exchange!(ws)
    end
end

function _dual_vr_step_domain!(domain::ResolutionDomain, dev::CuDevice, limits, dt::Float64, sim_time::Float64,
                               SimDensityDiffusion, SimViscosity, damping, ::Type{T}) where {T}
    return CUDA.device!(dev) do
        p, s, c = domain.particles, domain.support, domain.constants
        GPUKernels.launch_dual_predictor!(s.Positionₙ⁺, s.Velocityₙ⁺, s.ρₙ⁺,
            p.Position, p.Velocity, p.Density, p.Acceleration, s.dρdtI, p.Type, dt, c)
        pl = predictor_force_stage!(domain, sim_time + dt / 2;
            density_diffusion = SimDensityDiffusion, viscosity = SimViscosity)
        GPUKernels.launch_dual_corrector!(p.Position, p.Velocity, p.Density, s.Positionₙ⁺,
            s.ρₙ⁺, p.Acceleration, s.dρdtI, p.Type, dt, c)
        !isempty(damping) && launch_damping!(shift_damping(damping, p.origin), p.Position, p.Velocity, p.Type, HostStep(T(dt), sim_time))
        retire_particles!(domain, limits)
        rebuild_domain!(domain)
        pl
    end
end

function SPHCellList.run_dual_variable_resolution(;
        SimDualGPU, SimGeometry, SimMetaData, SimConstants, SimKernel, SimLogger, SimParticles,
        SimViscosity, SimDensityDiffusion, SimTimeStepping, ParticleNormalsPath = nothing,
        SimMeasurements = nothing, SimExternalForces = nothing, SimDamping = nothing,
        SimRotation = nothing, SimMotion = nothing, ParaviewPressureRange = nothing,
        SimStateSampling = nothing, SimLiveViewer = nothing)
    dev_info = parentmodule(@__MODULE__).GPUDualDevice._resolve_dual_devices(SimDualGPU)
    dev0, dev1 = dev_info.devs
    meta = SimMetaData
    config = meta.VariableResolution
    D = length(eltype(SimParticles.Position))
    T = eltype(SimParticles.Density)
    validate_resolution_solver(meta, SimGeometry, SimParticles, SimViscosity, SimDensityDiffusion, SimTimeStepping,
        SimMeasurements, SimExternalForces, SimRotation, SimMotion)

    # For 2-domain VRISPH (no nested hierarchy or body attachment), split coarse (dev0) / fine (dev1)!
    if SimTimeStepping isa ISPHTimeStepping && config.child === nothing && config.follow === nothing
        return run_variable_resolution_isph(; SimGeometry, SimMetaData, SimConstants, SimKernel, SimLogger,
            SimParticles, SimViscosity, SimDensityDiffusion, SimTimeStepping, ParticleNormalsPath,
            SimMeasurements, SimExternalForces, SimDamping, SimRotation, SimMotion,
            ParaviewPressureRange, SimStateSampling, SimLiveViewer, dev_info)
    end

    # For nested hierarchies or body-attached VR, run cleanly on `dev0` with explicit fallback metadata.
    if config.child !== nothing || config.follow !== nothing
        res = CUDA.device!(dev0) do
            SPHCellList.run_variable_resolution(; SimGeometry, SimMetaData, SimConstants, SimKernel, SimLogger,
                SimParticles, SimViscosity, SimDensityDiffusion, SimTimeStepping, ParticleNormalsPath,
                SimMeasurements, SimExternalForces, SimDamping, SimRotation, SimMotion,
                ParaviewPressureRange, SimStateSampling, SimLiveViewer)
        end
        fb = (; option = :SimDualGPU, requested = SimDualGPU, effective = :single_gpu_vr_fallback,
                reason = config.child !== nothing ? :vr_nested_hierarchy_single_device : :vr_attached_body_single_device)
        cfg = merge(res.configuration, (;
            effective = merge(res.configuration.effective, (; dual_gpu = (; devices = dev_info.ordinals, mode = :vr_single_device_fallback))),
            fallbacks = (res.configuration.fallbacks..., fb)))
        diag = merge(res.diagnostics, (; dual_gpu = (;
            devices = dev_info.ordinals, device_names = dev_info.names, same_device = dev_info.same_device,
            peer_access = dev_info.peer_access, transfer_mode = dev_info.transfer_mode,
            mode = :vr_single_device_fallback)))
        return SimulationResult(res.final_state, res.performance, diag, res.termination_reason, cfg)
    end

    # True 2-GPU Coarse (dev0) + Fine (dev1) VariableResolution execution!
    # When `same_device` is true (e.g. `(0, 0)`), both domains run on `dev0`; on `(0, 1)`,
    # coarse lives on `dev0` and fine lives on `dev1` with concurrent force evaluation & VRAM split!
    fine_constants, fine_kernel = fine_resolution_parameters(config, SimConstants, SimKernel)
    limits = resolution_limits(config.region, Float64(SimKernel.h), Float64(fine_kernel.h))
    deadlines = resolution_output_deadlines(meta)
    resolve_output_variables!(meta)
    damping = prepare_damping(SimDamping, Val(D))
    meta.TimeSteppingMode = SimTimeStepping
    initial_time, initial_steps = Float64(meta.TotalTime), Int(meta.Iteration)
    cfg = effective_configuration(meta, SimKernel, SimDensityDiffusion, SimViscosity; particle_count = length(SimParticles))
    scheme = SimTimeStepping
    boundary_mode = typeof(meta).parameters[5]()
    shifting = typeof(meta).parameters[3] === PlanarShifting
    store_log = typeof(meta).parameters[6] === StoreLog
    x_reach = cfg.effective.x_cell_subdivision
    partitioned = cfg.effective.partitioned_cell_list
    use_origin_shift = cfg.effective.origin_shift
    LOGGER.start_runtime!(SimLogger, initial_time)
    timer = meta.HourGlass

    coarse_geometry = resolution_geometry(SimParticles, T; normals_path = ParticleNormalsPath, spacing = SimConstants.dx)
    reserves = map((SimConstants, fine_constants), (false, true)) do c, is_fine
        config.particle_reserve === nothing || return config.particle_reserve
        D == 2 && return max(1024, ceil(Int, 2 * prod(limits.fine_outer_hi - limits.fine_outer_lo) / c.dx^2))
        return max(1024, 2 * length(interface_points(limits, is_fine, Float64(c.dx)).points))
    end
    coarse_origin = resolution_coarse_origin(coarse_geometry, config.region, use_origin_shift)
    fine_origin = resolution_box_origin(config.region, use_origin_shift)

    # Allocate coarse domain on GPU 0 and fine domain on GPU 1!
    coarse = CUDA.device!(dev0) do
        d = make_resolution_domain(coarse_geometry, SimConstants, SimKernel, limits, false, reserves[1];
            resident = false, standard = false, pairwise_timestep = false,
            shifting, boundary_mode, x_reach, partitioned, pack_vel_rho = false,
            position_type = Float64, origin = coarse_origin, compact = false)
        d.cells.max_cells = meta.GPUMaxCells; d.cells.deterministic = meta.GPUDeterministicSort
        d.predictor.cells.max_cells = meta.GPUMaxCells; d.predictor.cells.deterministic = meta.GPUDeterministicSort
        retire_particles!(d, limits)
        rebuild_domain!(d)
        d
    end
    fine = CUDA.device!(dev1) do
        d = make_resolution_domain(config.fine_geometry, fine_constants, fine_kernel, limits, true, reserves[2];
            resident = false, standard = false, pairwise_timestep = false,
            shifting, boundary_mode, x_reach, partitioned, pack_vel_rho = false,
            position_type = Float64, origin = fine_origin, compact = false)
        d.cells.max_cells = meta.GPUMaxCells; d.cells.deterministic = meta.GPUDeterministicSort
        d.predictor.cells.max_cells = meta.GPUMaxCells; d.predictor.cells.deterministic = meta.GPUDeterministicSort
        retire_particles!(d, limits)
        rebuild_domain!(d)
        d
    end
    exchange_ws = dev_info.same_device ? nothing :
        DualVRExchangeWorkspace{D, T, Float64}(dev0, dev1, dev_info.transfer_mode;
            initial_cap = max(256, min(length(coarse.particles), length(fine.particles)) ÷ 4),
            x_reach, partitioned, max_cells = meta.GPUMaxCells, deterministic = meta.GPUDeterministicSort)
    output = nothing
    sim_time = initial_time
    iterations = initial_steps
    frames = 1
    write_seconds = 0.0
    previous_limit = Inf
    run_status = "finished"
    try
        _dual_vr_exchange_and_transfer!(coarse, fine, dev0, dev1, dev_info.same_device, limits, 0.0,
            Val(D), Float64, T, x_reach, partitioned; exchange_ws)

        snaps = (CUDA.device!(dev0) do; solver_resolution_snapshot(coarse, config.region, limits; include_buffers = config.include_buffers, scheme = DualSPHysicsSymplectic()); end,
                 CUDA.device!(dev1) do; solver_resolution_snapshot(fine, config.region, limits; include_buffers = config.include_buffers, scheme = DualSPHysicsSymplectic()); end)
        frame = vcat(snaps...)
        replace_resolution_particles!(SimParticles, frame)
        output = SetupVTKOutput(meta, frame, SimKernel, D; constants = SimConstants, damping, variable_count = true)
        output.save_particles(1, initial_time)
        meta.ExportGridCells && output.save_grid(1, CartesianIndex{D}[], frame, initial_time)
        store_log && LOGGER.InitializeLogger(SimLogger, SimConstants, meta, SimKernel, SimViscosity,
            SimDensityDiffusion, [coarse_geometry; config.fine_geometry], SimParticles)

        for deadline in deadlines
            while sim_time < deadline
                lim_c = CUDA.device!(dev0) do
                    p, s = coarse.particles, coarse.support
                    domain_force_stage!(coarse, p.Position, p.Velocity, p.Density, s.PosCells, sim_time;
                        density_diffusion = SimDensityDiffusion, viscosity = SimViscosity)
                end
                lim_f = CUDA.device!(dev1) do
                    p, s = fine.particles, fine.support
                    domain_force_stage!(fine, p.Position, p.Velocity, p.Density, s.PosCells, sim_time;
                        density_diffusion = SimDensityDiffusion, viscosity = SimViscosity)
                end
                dt = min(lim_c, lim_f, previous_limit)
                if meta.GPUClipTimeStepToOutput
                    dt = min(dt, deadline - sim_time)
                end
                (isfinite(dt) && dt > 0.0) || error("Nonpositive or nonfinite Dual-GPU VariableResolution timestep dt=$dt")
                previous_limit = Inf

                pred_c = _dual_vr_step_domain!(coarse, dev0, limits, dt, sim_time, SimDensityDiffusion, SimViscosity, damping, T)
                pred_f = _dual_vr_step_domain!(fine, dev1, limits, dt, sim_time, SimDensityDiffusion, SimViscosity, damping, T)
                previous_limit = min(pred_c, pred_f)

                _dual_vr_exchange_and_transfer!(coarse, fine, dev0, dev1, dev_info.same_device, limits, dt,
                    Val(D), Float64, T, x_reach, partitioned; exchange_ws)
                sim_time = (meta.GPUClipTimeStepToOutput && dt == deadline - sim_time) ? deadline : (sim_time + dt)
                iterations += 1
                meta.TotalTime = sim_time
                meta.Iteration = iterations
                meta.CurrentTimeStep = T(dt)
            end

            t_w0 = time()
            snaps = (CUDA.device!(dev0) do; solver_resolution_snapshot(coarse, config.region, limits; include_buffers = config.include_buffers, scheme = DualSPHysicsSymplectic()); end,
                     CUDA.device!(dev1) do; solver_resolution_snapshot(fine, config.region, limits; include_buffers = config.include_buffers, scheme = DualSPHysicsSymplectic()); end)
            replace_resolution_particles!(frame, vcat(snaps...))
            replace_resolution_particles!(SimParticles, frame)
            frames += 1
            meta.OutputIterationCounter = frames
            output.save_particles(frames, sim_time)
            if meta.ExportGridCells
                cells = occupied_cells_host(frame.Position, SimKernel.H⁻¹)
                output.save_grid(frames, cells, frame, sim_time)
            end
            write_seconds += time() - t_w0
            store_log && LogStep(SimLogger, meta, timer)
        end
    catch e
        if e isa InterruptException
            run_status = "interrupted"
        else
            run_status = "failed"
            rethrow()
        end
    finally
        output !== nothing && output.close_files()
        free_dual_vr_exchange!(exchange_ws)
        store_log && LogFinal(SimLogger, timer)
    end

    elapsed = LOGGER.elapsed_wall_time(SimLogger)
    steps = max(0, iterations - initial_steps)
    simulated_time = max(0.0, sim_time - initial_time)
    final_state = (; particles = SimParticles, floating = nothing, time = meta.TotalTime,
        iteration = meta.Iteration, timestep = meta.CurrentTimeStep, complete = run_status == "finished")
    performance = (; steps, simulated_time, wall_time_seconds = elapsed,
        mean_timestep = steps > 0 ? simulated_time / steps : NaN,
        milliseconds_per_step = steps > 0 ? 1e3 * elapsed / steps : NaN,
        mparticle_steps_per_second = elapsed > 0 && steps > 0 ? (steps * length(SimParticles) / 1e6) / elapsed : NaN,
        output_write_seconds = write_seconds, phase_timings = copy(timer), phase_timings_synchronized = meta.GPUSyncTimers)
    vr_exchange_diag = exchange_ws === nothing ?
        (; mode = :direct_same_device, peak_c2f = 0, peak_f2c = 0, capacity_growths = 0) :
        (; mode = dev_info.transfer_mode, peak_c2f = exchange_ws.c2f.peak_count,
           peak_f2c = exchange_ws.f2c.peak_count,
           capacity_growths = exchange_ws.c2f.growths + exchange_ws.f2c.growths)
    dual_diag = (; devices = dev_info.ordinals, device_names = dev_info.names,
        same_device = dev_info.same_device, peer_access = dev_info.peer_access,
        transfer_mode = dev_info.transfer_mode, mode = :vr_coarse_fine_split,
        domain_devices = (; coarse = dev_info.ordinals[1], fine = dev_info.ordinals[2]),
        vr_exchange = vr_exchange_diag)
    run_diagnostics = (; particle_count = length(SimParticles), output_frames = frames,
        cell_list_rebuilds = coarse.cells.nrebuilds + fine.cells.nrebuilds,
        grid_dims = Tuple(coarse.cells.grid.dims),
        periodic_source_rebuilds = 0, periodic_source_count = 0, frozen_particles = 0,
        step_state_readbacks = 0, grid_status_readbacks = 0, capacity_growths = 0,
        bbox_host_readbacks = 0, captured_graphs = 0, dual_gpu = dual_diag)
    final_cfg = merge(cfg, (; effective = merge(cfg.effective, (; dual_gpu = dual_diag))))
    return SimulationResult(final_state, performance, run_diagnostics,
        run_status == "finished" ? :completed : Symbol(run_status), final_cfg)
end
