# Included in GPUCellGrid.jl

#---------------------------------------------------------------
# Cell relative positions (DualSPHysics `poscell`)
#---------------------------------------------------------------

"""
    PosCell{D, T}

Position of a particle relative to the anchor of its cell list cell, in the
working precision `T`, together with the linear index of that cell. Built
from the (possibly higher precision) position by `pos_cell`; pair vectors are
formed with `pair_vector`. The anchor is `cell .* cellsize` in the global cell
coordinates, so the relative position is bounded by the cell edge plus the
displacement since the last rebuild, and rounding it to `T` costs an ulp of
the cell edge instead of an ulp of the position itself. In 3D the struct is
16 bytes, the `float4` of DualSPHysics.
"""
struct PosCell{D, T}
    rel::SVector{D, T}
    cell::Int32
end

@inline Base.zero(::Type{PosCell{D, T}}) where {D, T} = PosCell{D, T}(zero(SVector{D, T}), Int32(0))
@inline Base.zero(::PosCell{D, T}) where {D, T} = zero(PosCell{D, T})

"""
    cell_size(grid, H)

Edge of a cell of `grid` for the support radius `H` (in the precision of `H`;
exact for `R, Rx in (1, 2, 4)`): scalar `H / R` when `Rx == R`, or
`SVector{D, T}((H / Rx, H / R, ...))` when `Rx != R`. The pair vectors of
`PosCell`s are formed with this value, so it must be the same in `pos_cell`
and `pair_vector`.
"""
@inline cell_size(::AbstractCellGrid{D, R, R}, H::T) where {D, R, T} = H / T(R)
@inline cell_size(::AbstractCellGrid{D, R, Rx}, H::T) where {D, R, Rx, T} =
    SVector{D, T}(ntuple(d -> H / (d == 1 ? T(Rx) : T(R)), Val(D)))

"""
    cell_anchor(c, s, TP) -> SVector{D, TP}

Anchor point of the cell with global coordinates `c` and edge `s` (scalar or
per-axis vector/tuple), in the position precision `TP`: `c .* s` evaluated in
`TP`, exact for the cell counts of any realistic grid.
"""
@inline cell_anchor(c::NTuple{D, Int32}, s::T, ::Type{TP}) where {D, T <: Real, TP} =
    SVector{D, TP}(ntuple(d -> TP(c[d]) * TP(s), Val(D)))
@inline cell_anchor(c::NTuple{D, Int32}, s::Union{NTuple{D, T}, StaticVector{D, T}}, ::Type{TP}) where {D, T <: Real, TP} =
    SVector{D, TP}(ntuple(d -> TP(c[d]) * TP(@inbounds(s[d])), Val(D)))

"""
    pos_cell(x, c, grid, s) -> PosCell
    pos_cell(x, cg, s)      -> PosCell

Cell relative form of the position `x` for the linear cell `c` of `grid`
(the cell the particle was binned into) and cell edge `s`, or, for a point
that is not a particle (a ghost node), for the global cell coordinates `cg`
(the stored cell index is then meaningless and set to zero).
"""
@inline function pos_cell(x::SVector{D, TP}, c::Int32, grid::AbstractCellGrid{D}, s::Union{T, NTuple{D, T}, StaticVector{D, T}}) where {D, TP, T <: Real}
    return PosCell{D, T}(SVector{D, T}(x - cell_anchor(global_coords(grid, c), s, TP)), c)
end

@inline function pos_cell(x::SVector{D, TP}, cg::NTuple{D, Int32}, s::Union{T, NTuple{D, T}, StaticVector{D, T}}) where {D, TP, T <: Real}
    return PosCell{D, T}(SVector{D, T}(x - cell_anchor(cg, s, TP)), Int32(0))
end

@inline cell_shift(::Val{2}, δx::Int32, row::CellRow, ::Type{T}) where {T} = SVector{2, T}(T(δx), T(-row.dy))
@inline cell_shift(::Val{3}, δx::Int32, row::CellRow, ::Type{T}) where {T} =
    SVector{3, T}(T(δx), T(-row.dy), T(-row.dz))

"""
    pair_vector(pos, pᵢ, j, rowcell, row, s) -> xᵢ - xⱼ

Vector from particle `j` to the reference `pᵢ` (`pos[i]` for a particle),
where `j` lies in the stencil row `row` and `rowcell` is the linear index of
the cell of that row with the first coordinate of the reference. With plain
positions this is `pᵢ - pos[j]` (`rowcell`, `row` and `s` are ignored). With
`PosCell`s it is `(relᵢ - relⱼ) + s .* (cellᵢ - cellⱼ)`: the cell difference is
`(rowcell - cellⱼ, -row.dy, -row.dz)`, at most `(Rx, R, R)` per axis, so the
whole computation stays in the working precision.
"""
@inline load_vec(arr::AbstractVector, j::Integer) = @inbounds arr[j]
@inline function load_vec(arr::CuDeviceArray{SVector{2, Float32}, N, AS}, j::Integer) where {N, AS}
    V = NTuple{2, VecElement{UInt32}}
    v = unsafe_load(reinterpret(Core.LLVMPtr{V, AS}, pointer(arr)), j, Val(8))
    return SVector{2, Float32}(reinterpret(Float32, v[1].value), reinterpret(Float32, v[2].value))
end
@inline function load_vec(arr::CuDeviceArray{SVector{2, Float64}, N, AS}, j::Integer) where {N, AS}
    V = NTuple{2, VecElement{UInt64}}
    v = unsafe_load(reinterpret(Core.LLVMPtr{V, AS}, pointer(arr)), j, Val(16))
    return SVector{2, Float64}(reinterpret(Float64, v[1].value), reinterpret(Float64, v[2].value))
end

@inline function store_vec!(arr::AbstractVector, i::Integer, val)
    @inbounds arr[i] = val
    return nothing
end
@inline function store_vec!(arr::CuDeviceArray{SVector{2, Float32}, N, AS}, i::Integer, val::SVector{2, Float32}) where {N, AS}
    V = NTuple{2, VecElement{UInt32}}
    packed = (VecElement(reinterpret(UInt32, val[1])), VecElement(reinterpret(UInt32, val[2])))
    unsafe_store!(reinterpret(Core.LLVMPtr{V, AS}, pointer(arr)), packed, i, Val(8))
    return nothing
end
@inline function store_vec!(arr::CuDeviceArray{SVector{2, Float64}, N, AS}, i::Integer, val::SVector{2, Float64}) where {N, AS}
    V = NTuple{2, VecElement{UInt64}}
    packed = (VecElement(reinterpret(UInt64, val[1])), VecElement(reinterpret(UInt64, val[2])))
    unsafe_store!(reinterpret(Core.LLVMPtr{V, AS}, pointer(arr)), packed, i, Val(16))
    return nothing
end

@inline function pair_vector(Position::AbstractVector{<:SVector}, xᵢ::SVector, j::Int32, rowcell::Int32,
                             row::CellRow, s)
    return xᵢ - load_vec(Position, j)
end

@inline load_pos_cell(PosCells::AbstractVector{<:PosCell}, j::Integer) = @inbounds PosCells[j]

# `PosCell{3, Float32}` is 16 bytes, but Julia's composite struct alignment is 4 bytes.
# Explicit 16-byte aligned `v4.b32` device loads emit a single `LDG.E.128` transaction.
@inline function load_pos_cell(PosCells::CuDeviceArray{PosCell{3, Float32}, N, AS}, j::Integer) where {N, AS}
    V = NTuple{4, VecElement{UInt32}}
    v = unsafe_load(reinterpret(Core.LLVMPtr{V, AS}, pointer(PosCells)), j, Val(16))
    return PosCell{3, Float32}(
        SVector{3, Float32}(
            reinterpret(Float32, v[1].value),
            reinterpret(Float32, v[2].value),
            reinterpret(Float32, v[3].value),
        ),
        reinterpret(Int32, v[4].value),
    )
end

"""
    Pos4{D, T}

16-byte aligned packed position for 3D `Float32` simulations (`(x, y, z, 0)`).
Stores a 3D coordinate in a 16-byte slot so neighbor gathers, cell-list
reorders, and elementwise integration kernels issue single 128-bit
`LDG.E.128` / `STG.E.128` transactions (`v4.b32`) without straddling cache-line
boundaries, while `Pos4PosView` exposes a zero-allocation `AbstractVector{SVector{3, Float32}}`.
"""
struct Pos4{D, T}
    pos::SVector{D, T}
    pad::T
end
Pos4(pos::SVector{D, T}) where {D, T} = Pos4{D, T}(pos, zero(T))

struct Pos4PosView{D, T, A <: AbstractVector{Pos4{D, T}}} <: AbstractVector{SVector{D, T}}
    data::A
end

Adapt.adapt_structure(to, v::Pos4PosView{D, T}) where {D, T} = Pos4PosView(Adapt.adapt(to, v.data))

Base.parent(v::Pos4PosView) = v.data
Base.size(v::Pos4PosView) = size(v.data)
Base.IndexStyle(::Type{<:Pos4PosView}) = IndexLinear()
Base.pointer(v::Pos4PosView) = pointer(v.data)
Base.similar(v::Pos4PosView{D, T, <:CuArray}, ::Type{E}, dims::Dims) where {D, T, E} = CuArray{E}(undef, dims)

@inline load_pos4(arr::AbstractVector{Pos4{D, T}}, j::Integer) where {D, T} = (@inbounds arr[j]).pos
@inline function load_pos4(arr::CuDeviceArray{Pos4{3, Float32}, N, AS}, j::Integer) where {N, AS}
    V = NTuple{4, VecElement{UInt32}}
    v = unsafe_load(reinterpret(Core.LLVMPtr{V, AS}, pointer(arr)), j, Val(16))
    return SVector{3, Float32}(
        reinterpret(Float32, v[1].value),
        reinterpret(Float32, v[2].value),
        reinterpret(Float32, v[3].value),
    )
end

@inline function store_pos4!(arr::AbstractVector{Pos4{D, T}}, i::Integer, val) where {D, T}
    @inbounds arr[i] = Pos4{D, T}(SVector{D, T}(val), zero(T))
    return nothing
end
@inline function store_pos4!(arr::CuDeviceArray{Pos4{3, Float32}, N, AS}, i::Integer,
                             val::SVector{3, Float32}) where {N, AS}
    V = NTuple{4, VecElement{UInt32}}
    packed = (VecElement(reinterpret(UInt32, val[1])),
              VecElement(reinterpret(UInt32, val[2])),
              VecElement(reinterpret(UInt32, val[3])),
              VecElement(UInt32(0)))
    unsafe_store!(reinterpret(Core.LLVMPtr{V, AS}, pointer(arr)), packed, i, Val(16))
    return nothing
end

@inline load_vec(arr::Pos4PosView{3, Float32, CuDeviceArray{Pos4{3, Float32}, N, AS}}, j::Integer) where {N, AS} =
    load_pos4(arr.data, j)
@inline store_vec!(arr::Pos4PosView{3, Float32, CuDeviceArray{Pos4{3, Float32}, N, AS}}, i::Integer,
                   val::SVector{3, Float32}) where {N, AS} =
    store_pos4!(arr.data, i, val)

Base.@propagate_inbounds @inline function Base.getindex(v::Pos4PosView{3, Float32, <:CuDeviceArray{Pos4{3, Float32}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    return load_pos4(v.data, i)
end
Base.@propagate_inbounds @inline function Base.setindex!(v::Pos4PosView{3, Float32, <:CuDeviceArray{Pos4{3, Float32}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    store_pos4!(v.data, i, SVector{3, Float32}(val))
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::Pos4PosView{D, T}, i::Int) where {D, T}
    @boundscheck checkbounds(v.data, i)
    return @inbounds v.data[i].pos
end
Base.@propagate_inbounds @inline function Base.setindex!(v::Pos4PosView{D, T}, val, i::Int) where {D, T}
    @boundscheck checkbounds(v.data, i)
    @inbounds v.data[i] = Pos4{D, T}(SVector{D, T}(val), zero(T))
    return v
end

const CuPos4PosView{D, T} = Pos4PosView{D, T, <:CuVector}

function Base.Array(v::CuPos4PosView{D, T}) where {D, T}
    h = Array(v.data)
    out = Vector{SVector{D, T}}(undef, length(h))
    @inbounds for i in eachindex(h)
        out[i] = h[i].pos
    end
    return out
end
Base.collect(v::CuPos4PosView) = Array(v)

function Base.fill!(v::CuPos4PosView{D, T}, val) where {D, T}
    fill!(v.data, Pos4{D, T}(SVector{D, T}(val), zero(T)))
    return v
end
function Base.copy(v::CuPos4PosView{D, T}) where {D, T}
    out = CuVector{SVector{D, T}}(undef, length(v))
    copyto!(out, v)
    return out
end
function _host_copy_from_pos4_view!(dst::AbstractVector, src::CuPos4PosView)
    h = Array(src.data)
    length(dst) >= length(h) || throw(BoundsError(dst, length(h)))
    @inbounds for i in eachindex(h)
        dst[i] = h[i].pos
    end
    return dst
end
function _host_copy_to_pos4_view!(dst::CuPos4PosView{D, T}, src::AbstractVector) where {D, T}
    length(dst) >= length(src) || throw(BoundsError(dst, length(src)))
    isempty(src) && return dst
    buf = Vector{Pos4{D, T}}(undef, length(src))
    @inbounds for i in eachindex(src)
        buf[i] = Pos4{D, T}(SVector{D, T}(src[i]), zero(T))
    end
    copyto!(view(dst.data, 1:length(src)), buf)
    return dst
end
Base.copyto!(dst::CuVector, src::CuPos4PosView) = _device_copy_view!(dst, src)
Base.copyto!(dst::CuPos4PosView, src::CuVector) = _device_copy_view!(dst, src)
Base.copyto!(dst::CuPos4PosView, src::CuPos4PosView) = (copyto!(dst.data, src.data); dst)
Base.copyto!(dst::Vector, src::CuPos4PosView) = _host_copy_from_pos4_view!(dst, src)
Base.copyto!(dst::AbstractVector, src::CuPos4PosView) = _host_copy_from_pos4_view!(dst, src)
Base.copyto!(dst::CuPos4PosView, src::Vector) = _host_copy_to_pos4_view!(dst, src)
Base.copyto!(dst::CuPos4PosView, src::AbstractVector) = _host_copy_to_pos4_view!(dst, src)
Base.Broadcast.BroadcastStyle(::Type{Pos4PosView{D, T, A}}) where {D, T, A} = Base.Broadcast.BroadcastStyle(A)
function Base.copyto!(dst::CuPos4PosView, bc::Base.Broadcast.Broadcasted{Nothing})
    axes(dst) == axes(bc) || Base.Broadcast.throwdm(axes(dst), axes(bc))
    n = length(dst)
    n == 0 && return dst
    bc′ = Base.Broadcast.preprocess(dst, bc)
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _broadcast_vel_rho_view_kernel!(dst, bc′, Int32(n))
    return dst
end
function Base.copyto!(dst::CuPos4PosView, bc::Base.Broadcast.Broadcasted)
    return copyto!(dst, convert(Base.Broadcast.Broadcasted{Nothing}, bc))
end

"""
    PosCellIDView(data)

Zero-allocation `AbstractVector{Int32}` view of the `.cell` field of a
`PosCell{D, T}` array. Lets `GPUParticles.CellID` share storage with
`GPUSupportArrays.PosCells` in `GPUDoublePosition` WCSPH/ICSPH runs without
allocating a separate `CuVector{Int32}` cell-index buffer.
"""
struct PosCellIDView{D, T, A <: AbstractVector{PosCell{D, T}}} <: AbstractVector{Int32}
    data::A
end

Adapt.adapt_structure(to, v::PosCellIDView{D, T}) where {D, T} = PosCellIDView(Adapt.adapt(to, v.data))

Base.parent(v::PosCellIDView) = v.data
Base.size(v::PosCellIDView) = size(v.data)
Base.IndexStyle(::Type{<:PosCellIDView}) = IndexLinear()
Base.similar(v::PosCellIDView{D, T, <:CuArray}, ::Type{E}, dims::Dims) where {D, T, E} = CuArray{E}(undef, dims)

Base.@propagate_inbounds @inline function Base.getindex(v::PosCellIDView, i::Int)
    return v.data[i].cell
end

Base.@propagate_inbounds @inline function Base.setindex!(v::PosCellIDView{D, T}, val, i::Int) where {D, T}
    v.data[i] = PosCell{D, T}(v.data[i].rel, Int32(val))
    return v
end

const CuPosCellIDView{D, T} = PosCellIDView{D, T, <:CuVector}

function Base.Array(v::CuPosCellIDView)
    h = Array(v.data)
    out = Vector{Int32}(undef, length(h))
    @inbounds for i in eachindex(h)
        out[i] = h[i].cell
    end
    return out
end

Base.collect(v::CuPosCellIDView) = Array(v)

function _fill_poscell_id_view_kernel!(dst, val::Int32, n::Int32)
    i = thread_index()
    i <= n && (@inbounds dst[i] = val)
    return nothing
end

function Base.fill!(v::CuPosCellIDView, val)
    n = length(v)
    n == 0 && return v
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _fill_poscell_id_view_kernel!(v, Int32(val), Int32(n))
    return v
end

function Base.copy(v::CuPosCellIDView)
    out = CuVector{Int32}(undef, length(v))
    copyto!(out, v)
    return out
end

function _host_copy_from_poscell_id_view!(dst::AbstractVector, src::CuPosCellIDView)
    h = Array(src.data)
    length(dst) >= length(h) || throw(BoundsError(dst, length(h)))
    @inbounds for i in eachindex(h)
        dst[i] = h[i].cell
    end
    return dst
end

function _host_copy_to_poscell_id_view!(dst::CuPosCellIDView, src::AbstractVector)
    length(dst) == length(src) || throw(DimensionMismatch("destination length $(length(dst)) does not match source length $(length(src))"))
    src_dev = CuArray(Int32.(src))
    _device_copy_view!(dst, src_dev)
    return dst
end

Base.copyto!(dst::CuVector, src::CuPosCellIDView) = _device_copy_view!(dst, src)
Base.copyto!(dst::CuPosCellIDView, src::CuVector) = _device_copy_view!(dst, src)
Base.copyto!(dst::CuPosCellIDView, src::CuPosCellIDView) = _device_copy_view!(dst, src)
Base.copyto!(dst::Vector, src::CuPosCellIDView) = _host_copy_from_poscell_id_view!(dst, src)
Base.copyto!(dst::AbstractVector, src::CuPosCellIDView) = _host_copy_from_poscell_id_view!(dst, src)
Base.copyto!(dst::CuPosCellIDView, src::Vector) = _host_copy_to_poscell_id_view!(dst, src)
Base.copyto!(dst::CuPosCellIDView, src::AbstractVector) = _host_copy_to_poscell_id_view!(dst, src)
Base.Broadcast.BroadcastStyle(::Type{PosCellIDView{D, T, A}}) where {D, T, A} = Base.Broadcast.BroadcastStyle(A)
function Base.copyto!(dst::CuPosCellIDView, bc::Base.Broadcast.Broadcasted{Nothing})
    n = length(dst)
    n == 0 && return dst
    bc′ = Base.Broadcast.preprocess(dst, bc)
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _broadcast_vel_rho_view_kernel!(dst, bc′, Int32(n))
    return dst
end
function Base.copyto!(dst::CuPosCellIDView, bc::Base.Broadcast.Broadcasted)
    return copyto!(dst, convert(Base.Broadcast.Broadcasted{Nothing}, bc))
end

abstract type AbstractVelRho{D, T} end

"""
    VelRho{D, T}

Packed `(velocity, density)` pair for an evaluated particle state. In 3D
`Float32` the struct is 16 bytes, allowing a single 128-bit `LDG.E.128` /
`STG.E.128` transaction (`v4.b32`) per particle instead of separate 12-byte
velocity and 4-byte density accesses across two arrays.
"""
struct VelRho{D, T} <: AbstractVelRho{D, T}
    vel::SVector{D, T}
    rho::T
end

"""
    VelRhoP{D, T}

Packed `(velocity, density, pressure)` triple for a 2D evaluated particle state.
In 2D `Float32` the struct is 16 bytes `(vx, vy, ρ, P)` with zero padding waste,
allowing a single 128-bit `LDG.E.128` / `STG.E.128` transaction per particle so
neighbor gathers load `(vⱼ, ρⱼ, Pⱼ)` in one instruction without recomputing
`EquationOfStateGamma7` inside the pair loop.
"""
struct VelRhoP{D, T} <: AbstractVelRho{D, T}
    vel::SVector{D, T}
    rho::T
    p::T
end
VelRhoP{D, T}(vel::SVector{D, T}, rho::T) where {D, T} = VelRhoP{D, T}(vel, rho, zero(T))

@inline load_vel_rho(vr::AbstractVector{<:AbstractVelRho{D, T}}, j::Integer) where {D, T} = @inbounds vr[j]
@inline function load_vel_rho(vr::CuDeviceArray{VelRho{3, Float32}, N, AS}, j::Integer) where {N, AS}
    V = NTuple{4, VecElement{UInt32}}
    v = unsafe_load(reinterpret(Core.LLVMPtr{V, AS}, pointer(vr)), j, Val(16))
    return VelRho{3, Float32}(
        SVector{3, Float32}(
            reinterpret(Float32, v[1].value),
            reinterpret(Float32, v[2].value),
            reinterpret(Float32, v[3].value),
        ),
        reinterpret(Float32, v[4].value),
    )
end
@inline function load_vel_rho(vr::CuDeviceArray{VelRhoP{2, Float32}, N, AS}, j::Integer) where {N, AS}
    V = NTuple{4, VecElement{UInt32}}
    v = unsafe_load(reinterpret(Core.LLVMPtr{V, AS}, pointer(vr)), j, Val(16))
    return VelRhoP{2, Float32}(
        SVector{2, Float32}(
            reinterpret(Float32, v[1].value),
            reinterpret(Float32, v[2].value),
        ),
        reinterpret(Float32, v[3].value),
        reinterpret(Float32, v[4].value),
    )
end

@inline store_vel_rho!(::Nothing, i, v, ρ) = nothing
@inline function store_vel_rho!(vr::AbstractVector{VelRho{D, T}}, i::Integer, v, ρ) where {D, T}
    @inbounds vr[i] = VelRho{D, T}(SVector{D, T}(v), T(ρ))
    return nothing
end
@inline function store_vel_rho!(vr::AbstractVector{VelRhoP{D, T}}, i::Integer, v, ρ) where {D, T}
    @inbounds vr[i] = VelRhoP{D, T}(SVector{D, T}(v), T(ρ), vr[i].p)
    return nothing
end
@inline function store_vel_rho!(vr::CuDeviceArray{VelRho{3, Float32}, N, AS}, i::Integer,
                                v::SVector{3, Float32}, ρ::Float32) where {N, AS}
    V = NTuple{4, VecElement{UInt32}}
    packed = (VecElement(reinterpret(UInt32, v[1])),
              VecElement(reinterpret(UInt32, v[2])),
              VecElement(reinterpret(UInt32, v[3])),
              VecElement(reinterpret(UInt32, ρ)))
    unsafe_store!(reinterpret(Core.LLVMPtr{V, AS}, pointer(vr)), packed, i, Val(16))
    return nothing
end
@inline function store_vel_rho!(vr::CuDeviceArray{VelRhoP{2, Float32}, N, AS}, i::Integer,
                                v::SVector{2, Float32}, ρ::Float32) where {N, AS}
    old = load_vel_rho(vr, i)
    store_vel_rho_p!(vr, i, v, ρ, old.p)
    return nothing
end

@inline store_vel_rho_p!(::Nothing, i, v, ρ, p) = nothing
@inline store_vel_rho_p!(vr::AbstractVector{VelRho{D, T}}, i::Integer, v, ρ, p) where {D, T} =
    store_vel_rho!(vr, i, v, ρ)
@inline function store_vel_rho_p!(vr::AbstractVector{VelRhoP{D, T}}, i::Integer, v, ρ, p) where {D, T}
    @inbounds vr[i] = VelRhoP{D, T}(SVector{D, T}(v), T(ρ), T(p))
    return nothing
end
@inline function store_vel_rho_p!(vr::CuDeviceArray{VelRhoP{2, Float32}, N, AS}, i::Integer,
                                  v::SVector{2, Float32}, ρ::Float32, p::Float32) where {N, AS}
    V = NTuple{4, VecElement{UInt32}}
    packed = (VecElement(reinterpret(UInt32, v[1])),
              VecElement(reinterpret(UInt32, v[2])),
              VecElement(reinterpret(UInt32, ρ)),
              VecElement(reinterpret(UInt32, p)))
    unsafe_store!(reinterpret(Core.LLVMPtr{V, AS}, pointer(vr)), packed, i, Val(16))
    return nothing
end

"""
    AccRate{D, T}

Packed `(acceleration, dρdt)` pair for a particle's interaction derivatives.
In 3D `Float32` the struct is 16 bytes, allowing a single 128-bit `LDG.E.128` /
`STG.E.128` transaction (`v4.b32`) per particle instead of separate 12-byte
acceleration and 4-byte density-rate accesses across two arrays.
"""
struct AccRate{D, T}
    acc::SVector{D, T}
    rate::T
end

@inline Base.zero(::Type{AccRate{D, T}}) where {D, T} = AccRate{D, T}(zero(SVector{D, T}), zero(T))
@inline Base.zero(::AccRate{D, T}) where {D, T} = zero(AccRate{D, T})

struct AccRateAccView{D, T, A <: AbstractVector{AccRate{D, T}}} <: AbstractVector{SVector{D, T}}
    data::A
end

struct AccRateRateView{D, T, A <: AbstractVector{AccRate{D, T}}} <: AbstractVector{T}
    data::A
end

Adapt.adapt_structure(to, v::AccRateAccView{D, T}) where {D, T} = AccRateAccView(Adapt.adapt(to, v.data))
Adapt.adapt_structure(to, v::AccRateRateView{D, T}) where {D, T} = AccRateRateView(Adapt.adapt(to, v.data))

Base.parent(v::AccRateAccView) = v.data
Base.parent(v::AccRateRateView) = v.data
Base.size(v::AccRateAccView) = size(v.data)
Base.size(v::AccRateRateView) = size(v.data)
Base.IndexStyle(::Type{<:AccRateAccView}) = IndexLinear()
Base.IndexStyle(::Type{<:AccRateRateView}) = IndexLinear()

Base.similar(v::AccRateAccView{D, T, <:CuArray}, ::Type{E}, dims::Dims) where {D, T, E} = CuArray{E}(undef, dims)
Base.similar(v::AccRateRateView{D, T, <:CuArray}, ::Type{E}, dims::Dims) where {D, T, E} = CuArray{E}(undef, dims)

Base.@propagate_inbounds @inline function Base.getindex(v::AccRateAccView{3, Float32, <:CuDeviceArray{AccRate{3, Float32}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{Float32, AS}, pointer(v.data, i))
    return SVector{3, Float32}(unsafe_load(ptr, 1, Val(4)), unsafe_load(ptr, 2, Val(4)), unsafe_load(ptr, 3, Val(4)))
end
Base.@propagate_inbounds @inline function Base.setindex!(v::AccRateAccView{3, Float32, <:CuDeviceArray{AccRate{3, Float32}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    sv = SVector{3, Float32}(val)
    ptr = reinterpret(Core.LLVMPtr{Float32, AS}, pointer(v.data, i))
    unsafe_store!(ptr, sv[1], 1, Val(4))
    unsafe_store!(ptr, sv[2], 2, Val(4))
    unsafe_store!(ptr, sv[3], 3, Val(4))
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::AccRateRateView{3, Float32, <:CuDeviceArray{AccRate{3, Float32}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{Float32, AS}, pointer(v.data, i))
    return unsafe_load(ptr, 4, Val(4))
end
Base.@propagate_inbounds @inline function Base.setindex!(v::AccRateRateView{3, Float32, <:CuDeviceArray{AccRate{3, Float32}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{Float32, AS}, pointer(v.data, i))
    unsafe_store!(ptr, Float32(val), 4, Val(4))
    return v
end

Base.@propagate_inbounds @inline function Base.getindex(v::AccRateAccView{D, T}, i::Int) where {D, T}
    @boundscheck checkbounds(v.data, i)
    return @inbounds v.data[i].acc
end
Base.@propagate_inbounds @inline function Base.setindex!(v::AccRateAccView{D, T}, val, i::Int) where {D, T}
    @boundscheck checkbounds(v.data, i)
    @inbounds v.data[i] = AccRate{D, T}(SVector{D, T}(val), v.data[i].rate)
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::AccRateRateView{D, T}, i::Int) where {D, T}
    @boundscheck checkbounds(v.data, i)
    return @inbounds v.data[i].rate
end
Base.@propagate_inbounds @inline function Base.setindex!(v::AccRateRateView{D, T}, val, i::Int) where {D, T}
    @boundscheck checkbounds(v.data, i)
    @inbounds v.data[i] = AccRate{D, T}(v.data[i].acc, T(val))
    return v
end

const CuAccRateAccView{D, T} = AccRateAccView{D, T, <:CuVector}
const CuAccRateRateView{D, T} = AccRateRateView{D, T, <:CuVector}

function Base.Array(v::CuAccRateAccView{D, T}) where {D, T}
    h = Array(v.data)
    out = Vector{SVector{D, T}}(undef, length(h))
    @inbounds for i in eachindex(h)
        out[i] = h[i].acc
    end
    return out
end
function Base.Array(v::CuAccRateRateView{D, T}) where {D, T}
    h = Array(v.data)
    out = Vector{T}(undef, length(h))
    @inbounds for i in eachindex(h)
        out[i] = h[i].rate
    end
    return out
end
Base.collect(v::CuAccRateAccView) = Array(v)
Base.collect(v::CuAccRateRateView) = Array(v)

function Base.fill!(v::CuAccRateAccView{D, T}, val) where {D, T}
    n = length(v)
    n == 0 && return v
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _fill_vel_rho_view_kernel!(v, SVector{D, T}(val), Int32(n))
    return v
end
function Base.fill!(v::CuAccRateRateView{D, T}, val) where {D, T}
    n = length(v)
    n == 0 && return v
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _fill_vel_rho_view_kernel!(v, T(val), Int32(n))
    return v
end
function Base.fill!(v::SubArray{SVector{D, T}, 1, <:CuAccRateAccView{D, T}}, val) where {D, T}
    n = length(v)
    n == 0 && return v
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _fill_vel_rho_view_kernel!(v, SVector{D, T}(val), Int32(n))
    return v
end
function Base.fill!(v::SubArray{T, 1, <:CuAccRateRateView{D, T}}, val) where {D, T}
    n = length(v)
    n == 0 && return v
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _fill_vel_rho_view_kernel!(v, T(val), Int32(n))
    return v
end
function Base.copyto!(dst::Vector{SVector{D, T}}, src::CuAccRateAccView{D, T}) where {D, T}
    length(dst) == length(src) || throw(DimensionMismatch("destination and source lengths differ"))
    h = Array(src.data)
    @inbounds for i in eachindex(h)
        dst[i] = h[i].acc
    end
    return dst
end
function Base.copyto!(dst::Vector{T}, src::CuAccRateRateView{D, T}) where {D, T}
    length(dst) == length(src) || throw(DimensionMismatch("destination and source lengths differ"))
    h = Array(src.data)
    @inbounds for i in eachindex(h)
        dst[i] = h[i].rate
    end
    return dst
end
function Base.copyto!(dst::CuAccRateAccView{D, T}, src::AbstractVector) where {D, T}
    length(dst) == length(src) || throw(DimensionMismatch("destination and source lengths differ"))
    n = length(dst)
    n == 0 && return dst
    src_dev = src isa Union{CuArray, CuVelRhoVelView, CuAccRateAccView} ? src : CuArray(src)
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _copy_vel_rho_view_kernel!(dst, src_dev, Int32(n))
    return dst
end
function Base.copyto!(dst::CuAccRateRateView{D, T}, src::AbstractVector) where {D, T}
    length(dst) == length(src) || throw(DimensionMismatch("destination and source lengths differ"))
    n = length(dst)
    n == 0 && return dst
    src_dev = src isa Union{CuArray, CuVelRhoRhoView, CuAccRateRateView} ? src : CuArray(src)
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _copy_vel_rho_view_kernel!(dst, src_dev, Int32(n))
    return dst
end

@inline function load_acc_rate(Acceleration, dρdtI, i::Integer)
    return @inbounds (load_vec(Acceleration, i), dρdtI[i])
end
@inline function load_acc_rate(Acceleration::AccRateAccView{3, Float32, CuDeviceArray{AccRate{3, Float32}, N, AS}},
                               dρdtI::AccRateRateView{3, Float32, CuDeviceArray{AccRate{3, Float32}, N, AS}},
                               i::Integer) where {N, AS}
    if pointer(Acceleration.data) == pointer(dρdtI.data)
        V = NTuple{4, VecElement{UInt32}}
        v = unsafe_load(reinterpret(Core.LLVMPtr{V, AS}, pointer(Acceleration.data)), i, Val(16))
        acc = SVector{3, Float32}(reinterpret(Float32, v[1].value), reinterpret(Float32, v[2].value), reinterpret(Float32, v[3].value))
        return (acc, reinterpret(Float32, v[4].value))
    end
    return @inbounds (Acceleration[i], dρdtI[i])
end

@inline function store_acc_rate!(Acceleration, dρdtI, i::Integer, acc, rate)
    @inbounds begin
        store_vec!(Acceleration, i, acc)
        dρdtI[i] = rate
    end
    return nothing
end
@inline function store_acc_rate!(Acceleration::AccRateAccView{3, Float32, CuDeviceArray{AccRate{3, Float32}, N, AS}},
                                 dρdtI::AccRateRateView{3, Float32, CuDeviceArray{AccRate{3, Float32}, N, AS}},
                                 i::Integer, acc::SVector{3, Float32}, rate::Float32) where {N, AS}
    if pointer(Acceleration.data) == pointer(dρdtI.data)
        V = NTuple{4, VecElement{UInt32}}
        packed = (VecElement(reinterpret(UInt32, acc[1])),
                  VecElement(reinterpret(UInt32, acc[2])),
                  VecElement(reinterpret(UInt32, acc[3])),
                  VecElement(reinterpret(UInt32, rate)))
        unsafe_store!(reinterpret(Core.LLVMPtr{V, AS}, pointer(Acceleration.data)), packed, i, Val(16))
        return nothing
    end
    @inbounds begin
        Acceleration[i] = acc
        dρdtI[i] = rate
    end
    return nothing
end

@inline store_acc!(Acceleration, dρdtI, i::Integer, acc, rate) = store_vec!(Acceleration, i, acc)
@inline function store_acc!(Acceleration::AccRateAccView{3, Float32, CuDeviceArray{AccRate{3, Float32}, N, AS}},
                            dρdtI::AccRateRateView{3, Float32, CuDeviceArray{AccRate{3, Float32}, N, AS}},
                            i::Integer, acc::SVector{3, Float32}, rate::Float32) where {N, AS}
    return store_acc_rate!(Acceleration, dρdtI, i, acc, rate)
end

"""
    VelRhoVelView(data)

Zero-allocation `AbstractVector{SVector{D, T}}` view over the velocity component
of a canonical `VelRho{D, T}` buffer. On CUDA devices, element loads/stores
access bytes `0..11` directly without touching the density slot (`bytes 12..15`).
"""
struct VelRhoVelView{D, T, A <: AbstractVector{<:AbstractVelRho{D, T}}} <: AbstractVector{SVector{D, T}}
    data::A
end

"""
    VelRhoRhoView(data)

Zero-allocation `AbstractVector{T}` view over the density component of a
canonical `VelRho{D, T}` or `VelRhoP{D, T}` buffer. On CUDA devices, element
loads/stores access only the density slot without reading or writing velocity.
"""
struct VelRhoRhoView{D, T, A <: AbstractVector{<:AbstractVelRho{D, T}}} <: AbstractVector{T}
    data::A
end

Adapt.adapt_structure(to, v::VelRhoVelView{D, T}) where {D, T} = VelRhoVelView(Adapt.adapt(to, v.data))
Adapt.adapt_structure(to, v::VelRhoRhoView{D, T}) where {D, T} = VelRhoRhoView(Adapt.adapt(to, v.data))

Base.parent(v::VelRhoVelView) = v.data
Base.parent(v::VelRhoRhoView) = v.data
Base.size(v::VelRhoVelView) = size(v.data)
Base.size(v::VelRhoRhoView) = size(v.data)
Base.IndexStyle(::Type{<:VelRhoVelView}) = IndexLinear()
Base.IndexStyle(::Type{<:VelRhoRhoView}) = IndexLinear()

Base.similar(v::VelRhoVelView{D, T, <:CuArray}, ::Type{E}, dims::Dims) where {D, T, E} = CuArray{E}(undef, dims)
Base.similar(v::VelRhoRhoView{D, T, <:CuArray}, ::Type{E}, dims::Dims) where {D, T, E} = CuArray{E}(undef, dims)

Base.@propagate_inbounds @inline function Base.getindex(v::VelRhoVelView{3, Float32, <:CuDeviceArray{VelRho{3, Float32}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{Float32, AS}, pointer(v.data, i))
    return SVector{3, Float32}(unsafe_load(ptr, 1, Val(4)), unsafe_load(ptr, 2, Val(4)), unsafe_load(ptr, 3, Val(4)))
end
Base.@propagate_inbounds @inline function Base.setindex!(v::VelRhoVelView{3, Float32, <:CuDeviceArray{VelRho{3, Float32}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    sv = SVector{3, Float32}(val)
    ptr = reinterpret(Core.LLVMPtr{Float32, AS}, pointer(v.data, i))
    unsafe_store!(ptr, sv[1], 1, Val(4))
    unsafe_store!(ptr, sv[2], 2, Val(4))
    unsafe_store!(ptr, sv[3], 3, Val(4))
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::VelRhoRhoView{3, Float32, <:CuDeviceArray{VelRho{3, Float32}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{Float32, AS}, pointer(v.data, i))
    return unsafe_load(ptr, 4, Val(4))
end
Base.@propagate_inbounds @inline function Base.setindex!(v::VelRhoRhoView{3, Float32, <:CuDeviceArray{VelRho{3, Float32}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{Float32, AS}, pointer(v.data, i))
    unsafe_store!(ptr, Float32(val), 4, Val(4))
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::VelRhoVelView{2, Float32, <:CuDeviceArray{VelRhoP{2, Float32}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    V = NTuple{2, VecElement{UInt32}}
    p = unsafe_load(reinterpret(Core.LLVMPtr{V, AS}, pointer(v.data, i)), 1, Val(8))
    return SVector{2, Float32}(reinterpret(Float32, p[1].value), reinterpret(Float32, p[2].value))
end
Base.@propagate_inbounds @inline function Base.setindex!(v::VelRhoVelView{2, Float32, <:CuDeviceArray{VelRhoP{2, Float32}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    sv = SVector{2, Float32}(val)
    V = NTuple{2, VecElement{UInt32}}
    packed = (VecElement(reinterpret(UInt32, sv[1])), VecElement(reinterpret(UInt32, sv[2])))
    unsafe_store!(reinterpret(Core.LLVMPtr{V, AS}, pointer(v.data, i)), packed, 1, Val(8))
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::VelRhoRhoView{2, Float32, <:CuDeviceArray{VelRhoP{2, Float32}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{Float32, AS}, pointer(v.data, i))
    return unsafe_load(ptr, 3, Val(4))
end
Base.@propagate_inbounds @inline function Base.setindex!(v::VelRhoRhoView{2, Float32, <:CuDeviceArray{VelRhoP{2, Float32}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{Float32, AS}, pointer(v.data, i))
    unsafe_store!(ptr, Float32(val), 3, Val(4))
    return v
end

Base.@propagate_inbounds @inline function Base.getindex(v::VelRhoVelView{D, T}, i::Int) where {D, T}
    @boundscheck checkbounds(v.data, i)
    return @inbounds v.data[i].vel
end
Base.@propagate_inbounds @inline function Base.setindex!(v::VelRhoVelView{D, T, <:AbstractVector{VelRho{D, T}}}, val, i::Int) where {D, T}
    @boundscheck checkbounds(v.data, i)
    @inbounds v.data[i] = VelRho{D, T}(SVector{D, T}(val), v.data[i].rho)
    return v
end
Base.@propagate_inbounds @inline function Base.setindex!(v::VelRhoVelView{D, T, <:AbstractVector{VelRhoP{D, T}}}, val, i::Int) where {D, T}
    @boundscheck checkbounds(v.data, i)
    @inbounds v.data[i] = VelRhoP{D, T}(SVector{D, T}(val), v.data[i].rho, v.data[i].p)
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::VelRhoRhoView{D, T}, i::Int) where {D, T}
    @boundscheck checkbounds(v.data, i)
    return @inbounds v.data[i].rho
end
Base.@propagate_inbounds @inline function Base.setindex!(v::VelRhoRhoView{D, T, <:AbstractVector{VelRho{D, T}}}, val, i::Int) where {D, T}
    @boundscheck checkbounds(v.data, i)
    @inbounds v.data[i] = VelRho{D, T}(v.data[i].vel, T(val))
    return v
end
Base.@propagate_inbounds @inline function Base.setindex!(v::VelRhoRhoView{D, T, <:AbstractVector{VelRhoP{D, T}}}, val, i::Int) where {D, T}
    @boundscheck checkbounds(v.data, i)
    @inbounds v.data[i] = VelRhoP{D, T}(v.data[i].vel, T(val), v.data[i].p)
    return v
end

const CuVelRhoVelView{D, T} = VelRhoVelView{D, T, <:CuVector}
const CuVelRhoRhoView{D, T} = VelRhoRhoView{D, T, <:CuVector}

function Base.copyto!(dst::CuAccRateAccView{D, T}, src::CuVelRhoVelView{D, T}) where {D, T}
    length(dst) == length(src) || throw(DimensionMismatch("destination and source lengths differ"))
    n = length(dst)
    n == 0 && return dst
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _copy_vel_rho_view_kernel!(dst, src, Int32(n))
    return dst
end

function Base.Array(v::CuVelRhoVelView{D, T}) where {D, T}
    h = Array(v.data)
    out = Vector{SVector{D, T}}(undef, length(h))
    @inbounds for i in eachindex(h)
        out[i] = h[i].vel
    end
    return out
end
function Base.Array(v::CuVelRhoRhoView{D, T}) where {D, T}
    h = Array(v.data)
    out = Vector{T}(undef, length(h))
    @inbounds for i in eachindex(h)
        out[i] = h[i].rho
    end
    return out
end
Base.collect(v::CuVelRhoVelView) = Array(v)
Base.collect(v::CuVelRhoRhoView) = Array(v)

function _fill_vel_rho_view_kernel!(dst, val, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds dst[i] = val
    return nothing
end

function _copy_vel_rho_view_kernel!(dst, src, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds dst[i] = src[i]
    return nothing
end

function _broadcast_vel_rho_view_kernel!(dst, bc, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds dst[i] = bc[i]
    return nothing
end

function Base.fill!(v::CuVelRhoVelView{D, T}, val) where {D, T}
    n = length(v)
    n == 0 && return v
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _fill_vel_rho_view_kernel!(v, SVector{D, T}(val), Int32(n))
    return v
end
function Base.fill!(v::CuVelRhoRhoView{D, T}, val) where {D, T}
    n = length(v)
    n == 0 && return v
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _fill_vel_rho_view_kernel!(v, T(val), Int32(n))
    return v
end

function Base.copy(v::CuVelRhoVelView{D, T}) where {D, T}
    out = CuVector{SVector{D, T}}(undef, length(v))
    copyto!(out, v)
    return out
end
function Base.copy(v::CuVelRhoRhoView{D, T}) where {D, T}
    out = CuVector{T}(undef, length(v))
    copyto!(out, v)
    return out
end

function _device_copy_view!(dst, src)
    n = length(src)
    length(dst) >= n || throw(BoundsError(dst, n))
    n == 0 && return dst
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _copy_vel_rho_view_kernel!(dst, src, Int32(n))
    return dst
end

function _host_copy_from_vel_view!(dst::AbstractVector, src::CuVelRhoVelView)
    h = Array(src.data)
    length(dst) >= length(h) || throw(BoundsError(dst, length(h)))
    @inbounds for i in eachindex(h)
        dst[i] = h[i].vel
    end
    return dst
end
function _host_copy_from_rho_view!(dst::AbstractVector, src::CuVelRhoRhoView)
    h = Array(src.data)
    length(dst) >= length(h) || throw(BoundsError(dst, length(h)))
    @inbounds for i in eachindex(h)
        dst[i] = h[i].rho
    end
    return dst
end
function _host_copy_to_vel_view!(dst::CuVelRhoVelView{D, T}, src::AbstractVector) where {D, T}
    length(dst) >= length(src) || throw(BoundsError(dst, length(src)))
    isempty(src) && return dst
    tmp = CuArray(convert(Vector{SVector{D, T}}, src))
    return _device_copy_view!(dst, tmp)
end
function _host_copy_to_rho_view!(dst::CuVelRhoRhoView{D, T}, src::AbstractVector) where {D, T}
    length(dst) >= length(src) || throw(BoundsError(dst, length(src)))
    isempty(src) && return dst
    tmp = CuArray(convert(Vector{T}, src))
    return _device_copy_view!(dst, tmp)
end

Base.copyto!(dst::CuVector, src::CuVelRhoVelView) = _device_copy_view!(dst, src)
Base.copyto!(dst::CuVector, src::CuVelRhoRhoView) = _device_copy_view!(dst, src)
Base.copyto!(dst::CuVelRhoVelView, src::CuVector) = _device_copy_view!(dst, src)
Base.copyto!(dst::CuVelRhoRhoView, src::CuVector) = _device_copy_view!(dst, src)
Base.copyto!(dst::CuVelRhoVelView, src::CuVelRhoVelView) = _device_copy_view!(dst, src)
Base.copyto!(dst::CuVelRhoRhoView, src::CuVelRhoRhoView) = _device_copy_view!(dst, src)
Base.copyto!(dst::Vector, src::CuVelRhoVelView) = _host_copy_from_vel_view!(dst, src)
Base.copyto!(dst::Vector, src::CuVelRhoRhoView) = _host_copy_from_rho_view!(dst, src)
Base.copyto!(dst::AbstractVector, src::CuVelRhoVelView) = _host_copy_from_vel_view!(dst, src)
Base.copyto!(dst::AbstractVector, src::CuVelRhoRhoView) = _host_copy_from_rho_view!(dst, src)
Base.copyto!(dst::CuVelRhoVelView, src::Vector) = _host_copy_to_vel_view!(dst, src)
Base.copyto!(dst::CuVelRhoRhoView, src::Vector) = _host_copy_to_rho_view!(dst, src)
Base.copyto!(dst::CuVelRhoVelView, src::AbstractVector) = _host_copy_to_vel_view!(dst, src)
Base.copyto!(dst::CuVelRhoRhoView, src::AbstractVector) = _host_copy_to_rho_view!(dst, src)

Base.Broadcast.BroadcastStyle(::Type{VelRhoVelView{D, T, A}}) where {D, T, A} = Base.Broadcast.BroadcastStyle(A)
Base.Broadcast.BroadcastStyle(::Type{VelRhoRhoView{D, T, A}}) where {D, T, A} = Base.Broadcast.BroadcastStyle(A)

function Base.copyto!(dst::Union{CuVelRhoVelView, CuVelRhoRhoView},
                      bc::Base.Broadcast.Broadcasted{Nothing})
    axes(dst) == axes(bc) || Base.Broadcast.throwdm(axes(dst), axes(bc))
    n = length(dst)
    n == 0 && return dst
    bc′ = Base.Broadcast.preprocess(dst, bc)
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _broadcast_vel_rho_view_kernel!(dst, bc′, Int32(n))
    return dst
end
function Base.copyto!(dst::Union{CuVelRhoVelView, CuVelRhoRhoView},
                      bc::Base.Broadcast.Broadcasted)
    return copyto!(dst, convert(Base.Broadcast.Broadcasted{Nothing}, bc))
end

#---------------------------------------------------------------
# On-GPU 16-bit quantized VelRho16 & AccRate16 (GPUQuantizedStorage)
#---------------------------------------------------------------

"""
    VelRho16{3, Float32}

8-byte quantized `(vx, vy, vz, ρ - ρ₀)` in `Float16`, enabling a single 64-bit
`LDG.E.64` / `STG.E.64` transaction per particle and cutting `VelRho` + predictor
VRAM and global memory bandwidth in half (`16 B -> 8 B`).
"""
struct VelRho16{D, T} <: AbstractVelRho{D, T}
    vel::SVector{D, Float16}
    drho::Float16
end

struct VelRho16Array{D, T, A <: AbstractVector{VelRho16{D, T}}} <: AbstractVector{VelRho{D, T}}
    data::A
    rho0::T
end

struct VelRho16VelView{D, T, A <: AbstractVector{VelRho16{D, T}}} <: AbstractVector{SVector{D, T}}
    data::A
end

struct VelRho16RhoView{D, T, A <: AbstractVector{VelRho16{D, T}}} <: AbstractVector{T}
    data::A
    rho0::T
end

Adapt.adapt_structure(to, a::VelRho16Array{D, T}) where {D, T} = VelRho16Array(Adapt.adapt(to, a.data), a.rho0)
Adapt.adapt_structure(to, v::VelRho16VelView{D, T}) where {D, T} = VelRho16VelView(Adapt.adapt(to, v.data))
Adapt.adapt_structure(to, v::VelRho16RhoView{D, T}) where {D, T} = VelRho16RhoView(Adapt.adapt(to, v.data), v.rho0)

Base.parent(a::VelRho16Array) = a.data
Base.parent(v::VelRho16VelView) = v.data
Base.parent(v::VelRho16RhoView) = v.data
Base.size(a::VelRho16Array) = size(a.data)
Base.size(v::VelRho16VelView) = size(v.data)
Base.size(v::VelRho16RhoView) = size(v.data)
Base.IndexStyle(::Type{<:VelRho16Array}) = IndexLinear()
Base.IndexStyle(::Type{<:VelRho16VelView}) = IndexLinear()
Base.IndexStyle(::Type{<:VelRho16RhoView}) = IndexLinear()
Base.similar(a::VelRho16Array{D, T, <:CuArray}, ::Type{E}, dims::Dims) where {D, T, E} = CuArray{E}(undef, dims)
Base.similar(v::VelRho16VelView{D, T, <:CuArray}, ::Type{E}, dims::Dims) where {D, T, E} = CuArray{E}(undef, dims)
Base.similar(v::VelRho16RhoView{D, T, <:CuArray}, ::Type{E}, dims::Dims) where {D, T, E} = CuArray{E}(undef, dims)

@inline function _f16_to_f32_hw(u::UInt16)::Float32
    return Base.llvmcall("""
        %h = bitcast i16 %0 to half
        %f = fpext half %h to float
        ret float %f
    """, Float32, Tuple{UInt16}, u)
end
@inline function _f32_to_f16_hw(f::Float32)::UInt16
    return Base.llvmcall("""
        %h = fptrunc float %0 to half
        %u = bitcast half %h to i16
        ret i16 %u
    """, UInt16, Tuple{Float32}, f)
end

@inline function _unpack_u32_f16x2(w::UInt32)
    return Base.llvmcall("""
        %v2h = bitcast i32 %0 to <2 x half>
        %v2f = fpext <2 x half> %v2h to <2 x float>
        %f0 = extractelement <2 x float> %v2f, i32 0
        %f1 = extractelement <2 x float> %v2f, i32 1
        %r0 = insertvalue [2 x float] undef, float %f0, 0
        %r1 = insertvalue [2 x float] %r0, float %f1, 1
        ret [2 x float] %r1
    """, NTuple{2, Float32}, Tuple{UInt32}, w)
end
@inline function _pack_f16x2_u32(a::Float32, b::Float32)
    return Base.llvmcall("""
        %v0 = insertelement <2 x float> undef, float %0, i32 0
        %v1 = insertelement <2 x float> %v0, float %1, i32 1
        %v2h = fptrunc <2 x float> %v1 to <2 x half>
        %u = bitcast <2 x half> %v2h to i32
        ret i32 %u
    """, UInt32, Tuple{Float32, Float32}, a, b)
end

@inline function load_vel_rho(vr::VelRho16Array{3, Float32, <:CuDeviceArray{VelRho16{3, Float32}, N, AS}}, j::Integer) where {N, AS}
    V = NTuple{2, VecElement{UInt32}}
    p = unsafe_load(reinterpret(Core.LLVMPtr{V, AS}, pointer(vr.data)), j, Val(8))
    vx, vy = _unpack_u32_f16x2(p[1].value)
    vz, dr = _unpack_u32_f16x2(p[2].value)
    return VelRho{3, Float32}(SVector{3, Float32}(vx, vy, vz), vr.rho0 + dr)
end
@inline function store_vel_rho!(vr::VelRho16Array{3, Float32, <:CuDeviceArray{VelRho16{3, Float32}, N, AS}}, i::Integer, v, ρ) where {N, AS}
    sv = SVector{3, Float32}(v)
    V = NTuple{2, VecElement{UInt32}}
    packed = (VecElement(_pack_f16x2_u32(sv[1], sv[2])), VecElement(_pack_f16x2_u32(sv[3], Float32(ρ) - vr.rho0)))
    unsafe_store!(reinterpret(Core.LLVMPtr{V, AS}, pointer(vr.data)), packed, i, Val(8))
    return nothing
end

@inline function load_vel_rho(vr::VelRho16Array{2, Float32, <:CuDeviceArray{VelRho16{2, Float32}, N, AS}}, j::Integer) where {N, AS}
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(vr.data, j))
    vx = _f16_to_f32_hw(unsafe_load(ptr, 1, Val(2)))
    vy = _f16_to_f32_hw(unsafe_load(ptr, 2, Val(2)))
    dr = _f16_to_f32_hw(unsafe_load(ptr, 3, Val(2)))
    return VelRho{2, Float32}(SVector{2, Float32}(vx, vy), vr.rho0 + dr)
end
@inline function store_vel_rho!(vr::VelRho16Array{2, Float32, <:CuDeviceArray{VelRho16{2, Float32}, N, AS}}, i::Integer, v, ρ) where {N, AS}
    sv = SVector{2, Float32}(v)
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(vr.data, i))
    unsafe_store!(ptr, _f32_to_f16_hw(sv[1]), 1, Val(2))
    unsafe_store!(ptr, _f32_to_f16_hw(sv[2]), 2, Val(2))
    unsafe_store!(ptr, _f32_to_f16_hw(Float32(ρ) - vr.rho0), 3, Val(2))
    return nothing
end

Base.@propagate_inbounds @inline function Base.getindex(a::VelRho16Array{2, Float32, <:CuDeviceArray{VelRho16{2, Float32}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(a.data, i)
    return load_vel_rho(a, i)
end
Base.@propagate_inbounds @inline function Base.setindex!(a::VelRho16Array{2, Float32, <:CuDeviceArray{VelRho16{2, Float32}, N, AS}}, val::VelRho{2, Float32}, i::Int) where {N, AS}
    @boundscheck checkbounds(a.data, i)
    store_vel_rho!(a, i, val.vel, val.rho)
    return a
end
Base.@propagate_inbounds @inline function Base.getindex(v::VelRho16VelView{2, Float32, <:CuDeviceArray{VelRho16{2, Float32}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(v.data, i))
    return SVector{2, Float32}(_f16_to_f32_hw(unsafe_load(ptr, 1, Val(2))),
                               _f16_to_f32_hw(unsafe_load(ptr, 2, Val(2))))
end
Base.@propagate_inbounds @inline function Base.setindex!(v::VelRho16VelView{2, Float32, <:CuDeviceArray{VelRho16{2, Float32}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    sv = SVector{2, Float32}(val)
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(v.data, i))
    unsafe_store!(ptr, _f32_to_f16_hw(sv[1]), 1, Val(2))
    unsafe_store!(ptr, _f32_to_f16_hw(sv[2]), 2, Val(2))
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::VelRho16RhoView{2, Float32, <:CuDeviceArray{VelRho16{2, Float32}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(v.data, i))
    return v.rho0 + _f16_to_f32_hw(unsafe_load(ptr, 3, Val(2)))
end
Base.@propagate_inbounds @inline function Base.setindex!(v::VelRho16RhoView{2, Float32, <:CuDeviceArray{VelRho16{2, Float32}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(v.data, i))
    unsafe_store!(ptr, _f32_to_f16_hw(Float32(val) - v.rho0), 3, Val(2))
    return v
end

Base.@propagate_inbounds @inline function Base.getindex(a::VelRho16Array{3, Float32, <:CuDeviceArray{VelRho16{3, Float32}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(a.data, i)
    return load_vel_rho(a, i)
end
Base.@propagate_inbounds @inline function Base.setindex!(a::VelRho16Array{3, Float32, <:CuDeviceArray{VelRho16{3, Float32}, N, AS}}, val::VelRho{3, Float32}, i::Int) where {N, AS}
    @boundscheck checkbounds(a.data, i)
    store_vel_rho!(a, i, val.vel, val.rho)
    return a
end
Base.@propagate_inbounds @inline function Base.getindex(a::VelRho16Array{D, T}, i::Int) where {D, T}
    el = a.data[i]
    return VelRho{D, T}(SVector{D, T}(el.vel), a.rho0 + T(el.drho))
end
Base.@propagate_inbounds @inline function Base.setindex!(a::VelRho16Array{D, T}, val::VelRho{D, T}, i::Int) where {D, T}
    a.data[i] = VelRho16{D, T}(SVector{D, Float16}(val.vel), Float16(val.rho - a.rho0))
    return a
end
Base.@propagate_inbounds @inline function Base.getindex(v::VelRho16VelView{3, Float32, <:CuDeviceArray{VelRho16{3, Float32}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(v.data, i))
    return SVector{3, Float32}(_f16_to_f32_hw(unsafe_load(ptr, 1, Val(2))),
                               _f16_to_f32_hw(unsafe_load(ptr, 2, Val(2))),
                               _f16_to_f32_hw(unsafe_load(ptr, 3, Val(2))))
end
Base.@propagate_inbounds @inline function Base.setindex!(v::VelRho16VelView{3, Float32, <:CuDeviceArray{VelRho16{3, Float32}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    sv = SVector{3, Float32}(val)
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(v.data, i))
    unsafe_store!(ptr, _f32_to_f16_hw(sv[1]), 1, Val(2))
    unsafe_store!(ptr, _f32_to_f16_hw(sv[2]), 2, Val(2))
    unsafe_store!(ptr, _f32_to_f16_hw(sv[3]), 3, Val(2))
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::VelRho16RhoView{3, Float32, <:CuDeviceArray{VelRho16{3, Float32}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(v.data, i))
    return v.rho0 + _f16_to_f32_hw(unsafe_load(ptr, 4, Val(2)))
end
Base.@propagate_inbounds @inline function Base.setindex!(v::VelRho16RhoView{3, Float32, <:CuDeviceArray{VelRho16{3, Float32}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(v.data, i))
    unsafe_store!(ptr, _f32_to_f16_hw(Float32(val) - v.rho0), 4, Val(2))
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::VelRho16VelView{D, T}, i::Int) where {D, T}
    return SVector{D, T}(v.data[i].vel)
end
Base.@propagate_inbounds @inline function Base.setindex!(v::VelRho16VelView{D, T}, val, i::Int) where {D, T}
    sv = SVector{D, Float16}(val)
    old = v.data[i]
    v.data[i] = VelRho16{D, T}(sv, old.drho)
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::VelRho16RhoView{D, T}, i::Int) where {D, T}
    return v.rho0 + T(v.data[i].drho)
end
Base.@propagate_inbounds @inline function Base.setindex!(v::VelRho16RhoView{D, T}, val, i::Int) where {D, T}
    old = v.data[i]
    v.data[i] = VelRho16{D, T}(old.vel, Float16(T(val) - v.rho0))
    return v
end

const CuVelRho16Array{D, T} = VelRho16Array{D, T, <:CuVector}
const CuVelRho16VelView{D, T} = VelRho16VelView{D, T, <:CuVector}
const CuVelRho16RhoView{D, T} = VelRho16RhoView{D, T, <:CuVector}

function Base.Array(a::CuVelRho16Array{D, T}) where {D, T}
    raw = Array(a.data)
    out = Vector{VelRho{D, T}}(undef, length(raw))
    r0 = a.rho0
    @inbounds for i in eachindex(raw)
        out[i] = VelRho{D, T}(SVector{D, T}(raw[i].vel), r0 + T(raw[i].drho))
    end
    return out
end
function Base.Array(v::CuVelRho16VelView{D, T}) where {D, T}
    raw = Array(v.data)
    out = Vector{SVector{D, T}}(undef, length(raw))
    @inbounds for i in eachindex(raw); out[i] = SVector{D, T}(raw[i].vel); end
    return out
end
function Base.Array(v::CuVelRho16RhoView{D, T}) where {D, T}
    raw = Array(v.data)
    out = Vector{T}(undef, length(raw))
    r0 = v.rho0
    @inbounds for i in eachindex(raw); out[i] = r0 + T(raw[i].drho); end
    return out
end
Base.collect(v::CuVelRho16VelView) = Array(v)
Base.collect(v::CuVelRho16RhoView) = Array(v)

function Base.fill!(v::CuVelRho16VelView{D, T}, val) where {D, T}
    n = length(v); n == 0 && return v
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _fill_vel_rho_view_kernel!(v, SVector{D, T}(val), Int32(n))
    return v
end
function Base.fill!(v::CuVelRho16RhoView{D, T}, val) where {D, T}
    n = length(v); n == 0 && return v
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _fill_vel_rho_view_kernel!(v, T(val), Int32(n))
    return v
end
function Base.copyto!(dst::Vector{SVector{D, T}}, src::CuVelRho16VelView{D, T}) where {D, T}
    raw = Array(src.data)
    @inbounds for i in eachindex(raw); dst[i] = SVector{D, T}(raw[i].vel); end
    return dst
end
function Base.copyto!(dst::Vector{T}, src::CuVelRho16RhoView{D, T}) where {D, T}
    raw = Array(src.data); r0 = src.rho0
    @inbounds for i in eachindex(raw); dst[i] = r0 + T(raw[i].drho); end
    return dst
end
function Base.copyto!(dst::CuVelRho16VelView{D, T}, src::AbstractVector) where {D, T}
    n = length(dst); n == 0 && return dst
    src_dev = src isa Union{CuArray, CuVelRhoVelView, CuAccRateAccView, CuVelRho16VelView} ? src : CuArray(src)
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _copy_vel_rho_view_kernel!(dst, src_dev, Int32(n))
    return dst
end
function Base.copyto!(dst::CuVelRho16RhoView{D, T}, src::AbstractVector) where {D, T}
    n = length(dst); n == 0 && return dst
    src_dev = src isa Union{CuArray, CuVelRhoRhoView, CuAccRateRateView, CuVelRho16RhoView} ? src : CuArray(src)
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _copy_vel_rho_view_kernel!(dst, src_dev, Int32(n))
    return dst
end
Base.Broadcast.BroadcastStyle(::Type{VelRho16VelView{D, T, A}}) where {D, T, A} = Base.Broadcast.BroadcastStyle(A)
Base.Broadcast.BroadcastStyle(::Type{VelRho16RhoView{D, T, A}}) where {D, T, A} = Base.Broadcast.BroadcastStyle(A)
function Base.copyto!(dst::Union{CuVelRho16VelView, CuVelRho16RhoView}, bc::Base.Broadcast.Broadcasted{Nothing})
    axes(dst) == axes(bc) || Base.Broadcast.throwdm(axes(dst), axes(bc))
    n = length(dst); n == 0 && return dst
    bc′ = Base.Broadcast.preprocess(dst, bc)
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _broadcast_vel_rho_view_kernel!(dst, bc′, Int32(n))
    return dst
end
Base.copyto!(dst::Union{CuVelRho16VelView, CuVelRho16RhoView}, bc::Base.Broadcast.Broadcasted) =
    copyto!(dst, convert(Base.Broadcast.Broadcasted{Nothing}, bc))

"""
    AccRate16{3, Float32}

8-byte quantized `(ax, ay, az, (dρ/dt) / ρ₀)` in `Float16`, enabling a single
64-bit `LDG.E.64` / `STG.E.64` per particle and halving `AccRate` VRAM (`16 B -> 8 B`).
"""
struct AccRate16{D, T}
    acc::SVector{D, Float16}
    rate_scaled::Float16
end

struct AccRate16AccView{D, T, A <: AbstractVector{AccRate16{D, T}}} <: AbstractVector{SVector{D, T}}
    data::A
end

struct AccRate16RateView{D, T, A <: AbstractVector{AccRate16{D, T}}} <: AbstractVector{T}
    data::A
    rho0::T
    inv_rho0::T
end

Adapt.adapt_structure(to, v::AccRate16AccView{D, T}) where {D, T} = AccRate16AccView(Adapt.adapt(to, v.data))
Adapt.adapt_structure(to, v::AccRate16RateView{D, T}) where {D, T} = AccRate16RateView(Adapt.adapt(to, v.data), v.rho0, v.inv_rho0)

Base.parent(v::AccRate16AccView) = v.data
Base.parent(v::AccRate16RateView) = v.data
Base.size(v::AccRate16AccView) = size(v.data)
Base.size(v::AccRate16RateView) = size(v.data)
Base.IndexStyle(::Type{<:AccRate16AccView}) = IndexLinear()
Base.IndexStyle(::Type{<:AccRate16RateView}) = IndexLinear()
Base.similar(v::AccRate16AccView{D, T, <:CuArray}, ::Type{E}, dims::Dims) where {D, T, E} = CuArray{E}(undef, dims)
Base.similar(v::AccRate16RateView{D, T, <:CuArray}, ::Type{E}, dims::Dims) where {D, T, E} = CuArray{E}(undef, dims)

Base.@propagate_inbounds @inline function Base.getindex(v::AccRate16AccView{2, Float32, <:CuDeviceArray{AccRate16{2, Float32}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(v.data, i))
    return SVector{2, Float32}(_f16_to_f32_hw(unsafe_load(ptr, 1, Val(2))),
                               _f16_to_f32_hw(unsafe_load(ptr, 2, Val(2))))
end
Base.@propagate_inbounds @inline function Base.setindex!(v::AccRate16AccView{2, Float32, <:CuDeviceArray{AccRate16{2, Float32}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    sv = SVector{2, Float32}(val)
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(v.data, i))
    unsafe_store!(ptr, _f32_to_f16_hw(sv[1]), 1, Val(2))
    unsafe_store!(ptr, _f32_to_f16_hw(sv[2]), 2, Val(2))
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::AccRate16RateView{2, Float32, <:CuDeviceArray{AccRate16{2, Float32}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(v.data, i))
    return _f16_to_f32_hw(unsafe_load(ptr, 3, Val(2))) * v.rho0
end
Base.@propagate_inbounds @inline function Base.setindex!(v::AccRate16RateView{2, Float32, <:CuDeviceArray{AccRate16{2, Float32}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(v.data, i))
    unsafe_store!(ptr, _f32_to_f16_hw(Float32(val) * v.inv_rho0), 3, Val(2))
    return v
end
@inline function load_acc_rate(Acceleration::AccRate16AccView{2, Float32, CuDeviceArray{AccRate16{2, Float32}, N, AS}},
                               dρdtI::AccRate16RateView{2, Float32, CuDeviceArray{AccRate16{2, Float32}, N, AS}},
                               i::Integer) where {N, AS}
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(Acceleration.data, i))
    ax = _f16_to_f32_hw(unsafe_load(ptr, 1, Val(2)))
    ay = _f16_to_f32_hw(unsafe_load(ptr, 2, Val(2)))
    rs = _f16_to_f32_hw(unsafe_load(ptr, 3, Val(2)))
    return SVector{2, Float32}(ax, ay), rs * dρdtI.rho0
end
@inline function store_acc_rate!(Acceleration::AccRate16AccView{2, Float32, CuDeviceArray{AccRate16{2, Float32}, N, AS}},
                                 dρdtI::AccRate16RateView{2, Float32, CuDeviceArray{AccRate16{2, Float32}, N, AS}},
                                 i::Integer, a, r) where {N, AS}
    sv = SVector{2, Float32}(a)
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(Acceleration.data, i))
    unsafe_store!(ptr, _f32_to_f16_hw(sv[1]), 1, Val(2))
    unsafe_store!(ptr, _f32_to_f16_hw(sv[2]), 2, Val(2))
    unsafe_store!(ptr, _f32_to_f16_hw(Float32(r) * dρdtI.inv_rho0), 3, Val(2))
    return nothing
end
@inline function store_acc!(Acceleration::AccRate16AccView{2, Float32, CuDeviceArray{AccRate16{2, Float32}, N, AS}},
                            dρdtI::AccRate16RateView{2, Float32, CuDeviceArray{AccRate16{2, Float32}, N, AS}},
                            i::Integer, a) where {N, AS}
    sv = SVector{2, Float32}(a)
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(Acceleration.data, i))
    unsafe_store!(ptr, _f32_to_f16_hw(sv[1]), 1, Val(2))
    unsafe_store!(ptr, _f32_to_f16_hw(sv[2]), 2, Val(2))
    unsafe_store!(ptr, UInt16(0), 3, Val(2))
    return nothing
end

Base.@propagate_inbounds @inline function Base.getindex(v::AccRate16AccView{3, Float32, <:CuDeviceArray{AccRate16{3, Float32}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(v.data, i))
    return SVector{3, Float32}(_f16_to_f32_hw(unsafe_load(ptr, 1, Val(2))),
                               _f16_to_f32_hw(unsafe_load(ptr, 2, Val(2))),
                               _f16_to_f32_hw(unsafe_load(ptr, 3, Val(2))))
end
Base.@propagate_inbounds @inline function Base.setindex!(v::AccRate16AccView{3, Float32, <:CuDeviceArray{AccRate16{3, Float32}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    sv = SVector{3, Float32}(val)
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(v.data, i))
    unsafe_store!(ptr, _f32_to_f16_hw(sv[1]), 1, Val(2))
    unsafe_store!(ptr, _f32_to_f16_hw(sv[2]), 2, Val(2))
    unsafe_store!(ptr, _f32_to_f16_hw(sv[3]), 3, Val(2))
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::AccRate16RateView{3, Float32, <:CuDeviceArray{AccRate16{3, Float32}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(v.data, i))
    return _f16_to_f32_hw(unsafe_load(ptr, 4, Val(2))) * v.rho0
end
Base.@propagate_inbounds @inline function Base.setindex!(v::AccRate16RateView{3, Float32, <:CuDeviceArray{AccRate16{3, Float32}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(v.data, i))
    unsafe_store!(ptr, _f32_to_f16_hw(Float32(val) * v.inv_rho0), 4, Val(2))
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::AccRate16AccView{D, T}, i::Int) where {D, T}
    return SVector{D, T}(v.data[i].acc)
end
Base.@propagate_inbounds @inline function Base.setindex!(v::AccRate16AccView{D, T}, val, i::Int) where {D, T}
    old = v.data[i]
    v.data[i] = AccRate16{D, T}(SVector{D, Float16}(val), old.rate_scaled)
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::AccRate16RateView{D, T}, i::Int) where {D, T}
    return T(v.data[i].rate_scaled) * v.rho0
end
Base.@propagate_inbounds @inline function Base.setindex!(v::AccRate16RateView{D, T}, val, i::Int) where {D, T}
    old = v.data[i]
    v.data[i] = AccRate16{D, T}(old.acc, Float16(T(val) * v.inv_rho0))
    return v
end

const CuAccRate16AccView{D, T} = AccRate16AccView{D, T, <:CuVector}
const CuAccRate16RateView{D, T} = AccRate16RateView{D, T, <:CuVector}

function Base.Array(v::CuAccRate16AccView{D, T}) where {D, T}
    raw = Array(v.data)
    out = Vector{SVector{D, T}}(undef, length(raw))
    @inbounds for i in eachindex(raw); out[i] = SVector{D, T}(raw[i].acc); end
    return out
end
function Base.Array(v::CuAccRate16RateView{D, T}) where {D, T}
    raw = Array(v.data); r0 = v.rho0
    out = Vector{T}(undef, length(raw))
    @inbounds for i in eachindex(raw); out[i] = T(raw[i].rate_scaled) * r0; end
    return out
end
Base.collect(v::CuAccRate16AccView) = Array(v)
Base.collect(v::CuAccRate16RateView) = Array(v)

function Base.fill!(v::CuAccRate16AccView{D, T}, val) where {D, T}
    n = length(v); n == 0 && return v
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _fill_vel_rho_view_kernel!(v, SVector{D, T}(val), Int32(n))
    return v
end
function Base.fill!(v::CuAccRate16RateView{D, T}, val) where {D, T}
    n = length(v); n == 0 && return v
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _fill_vel_rho_view_kernel!(v, T(val), Int32(n))
    return v
end
function Base.fill!(v::SubArray{SVector{D, T}, 1, <:CuAccRate16AccView{D, T}}, val) where {D, T}
    n = length(v); n == 0 && return v
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _fill_vel_rho_view_kernel!(v, SVector{D, T}(val), Int32(n))
    return v
end
function Base.fill!(v::SubArray{T, 1, <:CuAccRate16RateView{D, T}}, val) where {D, T}
    n = length(v); n == 0 && return v
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _fill_vel_rho_view_kernel!(v, T(val), Int32(n))
    return v
end
function Base.copyto!(dst::Vector{SVector{D, T}}, src::CuAccRate16AccView{D, T}) where {D, T}
    raw = Array(src.data)
    @inbounds for i in eachindex(raw); dst[i] = SVector{D, T}(raw[i].acc); end
    return dst
end
function Base.copyto!(dst::Vector{T}, src::CuAccRate16RateView{D, T}) where {D, T}
    raw = Array(src.data); r0 = src.rho0
    @inbounds for i in eachindex(raw); dst[i] = T(raw[i].rate_scaled) * r0; end
    return dst
end
function Base.copyto!(dst::CuAccRate16AccView{D, T}, src::AbstractVector) where {D, T}
    n = length(dst); n == 0 && return dst
    src_dev = src isa Union{CuArray, CuVelRhoVelView, CuAccRateAccView, CuVelRho16VelView, CuAccRate16AccView} ? src : CuArray(src)
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _copy_vel_rho_view_kernel!(dst, src_dev, Int32(n))
    return dst
end
function Base.copyto!(dst::CuAccRate16RateView{D, T}, src::AbstractVector) where {D, T}
    n = length(dst); n == 0 && return dst
    src_dev = src isa Union{CuArray, CuVelRhoRhoView, CuAccRateRateView, CuVelRho16RhoView, CuAccRate16RateView} ? src : CuArray(src)
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _copy_vel_rho_view_kernel!(dst, src_dev, Int32(n))
    return dst
end

@inline function load_acc_rate(Acceleration::AccRate16AccView{3, Float32, CuDeviceArray{AccRate16{3, Float32}, N, AS}},
                               dρdtI::AccRate16RateView{3, Float32, CuDeviceArray{AccRate16{3, Float32}, N, AS}},
                               i::Integer) where {N, AS}
    V = NTuple{2, VecElement{UInt32}}
    p = unsafe_load(reinterpret(Core.LLVMPtr{V, AS}, pointer(Acceleration.data)), i, Val(8))
    ax, ay = _unpack_u32_f16x2(p[1].value)
    az, rs = _unpack_u32_f16x2(p[2].value)
    return SVector{3, Float32}(ax, ay, az), rs * dρdtI.rho0
end
@inline function store_acc_rate!(Acceleration::AccRate16AccView{3, Float32, CuDeviceArray{AccRate16{3, Float32}, N, AS}},
                                 dρdtI::AccRate16RateView{3, Float32, CuDeviceArray{AccRate16{3, Float32}, N, AS}},
                                 i::Integer, a, r) where {N, AS}
    sv = SVector{3, Float32}(a)
    V = NTuple{2, VecElement{UInt32}}
    packed = (VecElement(_pack_f16x2_u32(sv[1], sv[2])), VecElement(_pack_f16x2_u32(sv[3], Float32(r) * dρdtI.inv_rho0)))
    unsafe_store!(reinterpret(Core.LLVMPtr{V, AS}, pointer(Acceleration.data)), packed, i, Val(8))
    return nothing
end
@inline function store_acc!(Acceleration::AccRate16AccView{3, Float32, CuDeviceArray{AccRate16{3, Float32}, N, AS}},
                            dρdtI::AccRate16RateView{3, Float32, CuDeviceArray{AccRate16{3, Float32}, N, AS}},
                            i::Integer, a) where {N, AS}
    sv = SVector{3, Float32}(a)
    V = NTuple{2, VecElement{UInt32}}
    packed = (VecElement(_pack_f16x2_u32(sv[1], sv[2])), VecElement(_pack_f16x2_u32(sv[3], 0.0f0)))
    unsafe_store!(reinterpret(Core.LLVMPtr{V, AS}, pointer(Acceleration.data)), packed, i, Val(8))
    return nothing
end

"""
    VecF16{D}

Quantized `SVector{D, Float16}` (`4 B` in 2D, `6 B` in 3D) with transparent
`VecF16View{D}` presenting `AbstractVector{SVector{D, Float32}}` via hardware
LLVM `fpext`/`fptrunc` (used by `GPUQuantizedStorage = true` in ISPH).
"""
struct VecF16{D}
    val::SVector{D, Float16}
end
Base.zero(::Type{VecF16{D}}) where {D} = VecF16{D}(zero(SVector{D, Float16}))

struct VecF16View{D, A <: AbstractVector{VecF16{D}}} <: AbstractVector{SVector{D, Float32}}
    data::A
end

Adapt.adapt_structure(to, v::VecF16View{D}) where {D} = VecF16View{D, typeof(Adapt.adapt(to, v.data))}(Adapt.adapt(to, v.data))
Base.parent(v::VecF16View) = v.data
Base.size(v::VecF16View) = size(v.data)
Base.IndexStyle(::Type{<:VecF16View}) = IndexLinear()
Base.similar(v::VecF16View{D, <:CuArray}, ::Type{E}, dims::Dims) where {D, E} = CuArray{E}(undef, dims)

Base.@propagate_inbounds @inline function Base.getindex(v::VecF16View{2, <:CuDeviceArray{VecF16{2}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    w = unsafe_load(reinterpret(Core.LLVMPtr{UInt32, AS}, pointer(v.data, i)), 1, Val(4))
    a, b = _unpack_u32_f16x2(w)
    return SVector{2, Float32}(a, b)
end
Base.@propagate_inbounds @inline function Base.setindex!(v::VecF16View{2, <:CuDeviceArray{VecF16{2}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    sv = SVector{2, Float32}(val)
    unsafe_store!(reinterpret(Core.LLVMPtr{UInt32, AS}, pointer(v.data, i)), _pack_f16x2_u32(sv[1], sv[2]), 1, Val(4))
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::VecF16View{3, <:CuDeviceArray{VecF16{3}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(v.data, i))
    return SVector{3, Float32}(_f16_to_f32_hw(unsafe_load(ptr, 1, Val(2))),
                               _f16_to_f32_hw(unsafe_load(ptr, 2, Val(2))),
                               _f16_to_f32_hw(unsafe_load(ptr, 3, Val(2))))
end
Base.@propagate_inbounds @inline function Base.setindex!(v::VecF16View{3, <:CuDeviceArray{VecF16{3}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    sv = SVector{3, Float32}(val)
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(v.data, i))
    unsafe_store!(ptr, _f32_to_f16_hw(sv[1]), 1, Val(2))
    unsafe_store!(ptr, _f32_to_f16_hw(sv[2]), 2, Val(2))
    unsafe_store!(ptr, _f32_to_f16_hw(sv[3]), 3, Val(2))
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::VecF16View{D}, i::Int) where {D}
    return SVector{D, Float32}(v.data[i].val)
end
Base.@propagate_inbounds @inline function Base.setindex!(v::VecF16View{D}, val, i::Int) where {D}
    v.data[i] = VecF16{D}(SVector{D, Float16}(val))
    return v
end

const CuVecF16View{D} = VecF16View{D, <:CuVector}
function Base.Array(v::CuVecF16View{D}) where {D}
    raw = Array(v.data)
    out = Vector{SVector{D, Float32}}(undef, length(raw))
    @inbounds for i in eachindex(raw); out[i] = SVector{D, Float32}(raw[i].val); end
    return out
end
Base.collect(v::CuVecF16View) = Array(v)
function Base.fill!(v::CuVecF16View{D}, val) where {D}
    n = length(v); n == 0 && return v
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _fill_vel_rho_view_kernel!(v, SVector{D, Float32}(val), Int32(n))
    return v
end
function Base.copyto!(dst::Vector{SVector{D, Float32}}, src::CuVecF16View{D}) where {D}
    raw = Array(src.data)
    @inbounds for i in eachindex(raw); dst[i] = SVector{D, Float32}(raw[i].val); end
    return dst
end
function Base.copyto!(dst::CuVecF16View{D}, src::AbstractVector) where {D}
    n = length(dst); n == 0 && return dst
    src_dev = src isa Union{CuArray, CuVecF16View} ? src : CuArray(src)
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _copy_vel_rho_view_kernel!(dst, src_dev, Int32(n))
    return dst
end
function _copy_offset_view_kernel!(dst, doff::Int32, src, soff::Int32, n::Int32)
    i = thread_index()
    i <= n || return nothing
    @inbounds dst[doff + i - Int32(1)] = src[soff + i - Int32(1)]
    return nothing
end
function Base.copyto!(dst::CuVecF16View{D}, doff::Integer, src::AbstractVector, soff::Integer, n::Integer) where {D}
    n == 0 && return dst
    src_dev = src isa Union{CuArray, CuVecF16View} ? src : CuArray(src)
    @cuda threads=SORT_THREADS blocks=cld(Int(n), SORT_THREADS) _copy_offset_view_kernel!(dst, Int32(doff), src_dev, Int32(soff), Int32(n))
    return dst
end
Base.Broadcast.BroadcastStyle(::Type{VecF16View{D, A}}) where {D, A} = Base.Broadcast.BroadcastStyle(A)
function Base.copyto!(dst::CuVecF16View, bc::Base.Broadcast.Broadcasted{Nothing})
    axes(dst) == axes(bc) || Base.Broadcast.throwdm(axes(dst), axes(bc))
    n = length(dst); n == 0 && return dst
    bc′ = Base.Broadcast.preprocess(dst, bc)
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _broadcast_vel_rho_view_kernel!(dst, bc′, Int32(n))
    return dst
end
Base.copyto!(dst::CuVecF16View, bc::Base.Broadcast.Broadcasted) =
    copyto!(dst, convert(Base.Broadcast.Broadcasted{Nothing}, bc))

"""
    PosDelta16View{D}(base, delta)

Predictor position view storing `δx = Positionₙ⁺ - Position` in `VecF16{D}`
(`6 B/p` in 3D, `4 B/p` in 2D) relative to accepted `base::CuVector{SVector{D, Float32}}`.
Because `|δx| = |0.5 * v * dt| <= 0.05 * dx`, 10-bit `Float16` mantissa preserves
`~5e-5 dx` predictor accuracy for any domain size with zero CellGrid dependency.
"""
struct PosDelta16View{D, B <: AbstractVector{SVector{D, Float32}}, A <: AbstractVector{VecF16{D}}} <: AbstractVector{SVector{D, Float32}}
    base::B
    data::A
end

Adapt.adapt_structure(to, v::PosDelta16View{D}) where {D} = PosDelta16View(Adapt.adapt(to, v.base), Adapt.adapt(to, v.data))
Base.parent(v::PosDelta16View) = v.data
Base.size(v::PosDelta16View) = size(v.data)
Base.IndexStyle(::Type{<:PosDelta16View}) = IndexLinear()
Base.similar(v::PosDelta16View{D, <:Any, <:CuArray}, ::Type{E}, dims::Dims) where {D, E} = CuArray{E}(undef, dims)

Base.@propagate_inbounds @inline function Base.getindex(v::PosDelta16View{2, <:CuDeviceArray, <:CuDeviceArray{VecF16{2}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    w = unsafe_load(reinterpret(Core.LLVMPtr{UInt32, AS}, pointer(v.data, i)), 1, Val(4))
    dx, dy = _unpack_u32_f16x2(w)
    return v.base[i] + SVector{2, Float32}(dx, dy)
end
Base.@propagate_inbounds @inline function Base.setindex!(v::PosDelta16View{2, <:CuDeviceArray, <:CuDeviceArray{VecF16{2}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    d = SVector{2, Float32}(val) - v.base[i]
    unsafe_store!(reinterpret(Core.LLVMPtr{UInt32, AS}, pointer(v.data, i)), _pack_f16x2_u32(d[1], d[2]), 1, Val(4))
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::PosDelta16View{3, <:CuDeviceArray, <:CuDeviceArray{VecF16{3}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(v.data, i))
    d = SVector{3, Float32}(_f16_to_f32_hw(unsafe_load(ptr, 1, Val(2))),
                            _f16_to_f32_hw(unsafe_load(ptr, 2, Val(2))),
                            _f16_to_f32_hw(unsafe_load(ptr, 3, Val(2))))
    return v.base[i] + d
end
Base.@propagate_inbounds @inline function Base.setindex!(v::PosDelta16View{3, <:CuDeviceArray, <:CuDeviceArray{VecF16{3}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    d = SVector{3, Float32}(val) - v.base[i]
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(v.data, i))
    unsafe_store!(ptr, _f32_to_f16_hw(d[1]), 1, Val(2))
    unsafe_store!(ptr, _f32_to_f16_hw(d[2]), 2, Val(2))
    unsafe_store!(ptr, _f32_to_f16_hw(d[3]), 3, Val(2))
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::PosDelta16View{D}, i::Int) where {D}
    return v.base[i] + SVector{D, Float32}(v.data[i].val)
end
Base.@propagate_inbounds @inline function Base.setindex!(v::PosDelta16View{D}, val, i::Int) where {D}
    v.data[i] = VecF16{D}(SVector{D, Float16}(SVector{D, Float32}(val) - v.base[i]))
    return v
end
function Base.Array(v::PosDelta16View{D, <:CuVector, <:CuVector}) where {D}
    b = Array(v.base); raw = Array(v.data)
    out = Vector{SVector{D, Float32}}(undef, length(raw))
    @inbounds for i in eachindex(raw); out[i] = b[i] + SVector{D, Float32}(raw[i].val); end
    return out
end
Base.collect(v::PosDelta16View{D, <:CuVector, <:CuVector}) where {D} = Array(v)

"""
    ConstScalarVector{T}(val, len)

Zero-VRAM `AbstractVector{T}` returning constant `val` on both host and CUDA
device (used for `gpu.Density` in compact incompressible SPH, saving 4 B/particle
and eliminating density reorders on every cell-list rebuild).
"""
struct ConstScalarVector{T} <: AbstractVector{T}
    val::T
    len::Int
end
Adapt.adapt_structure(to, v::ConstScalarVector) = v
Base.size(v::ConstScalarVector) = (v.len,)
Base.IndexStyle(::Type{<:ConstScalarVector}) = IndexLinear()
Base.@propagate_inbounds @inline Base.getindex(v::ConstScalarVector, i::Int) = v.val
Base.@propagate_inbounds @inline Base.setindex!(v::ConstScalarVector, x, i::Int) = v
Base.Array(v::ConstScalarVector{T}) where {T} = fill(v.val, v.len)
Base.collect(v::ConstScalarVector) = Array(v)
Base.fill!(v::ConstScalarVector, x) = v
Base.copy(v::ConstScalarVector) = v
Base.similar(v::ConstScalarVector) = v
Base.similar(v::ConstScalarVector{T}, ::Type{T}, dims::Tuple{Int}) where {T} = ConstScalarVector{T}(v.val, dims[1])
Base.copyto!(dst::Vector, src::ConstScalarVector) = (fill!(dst, src.val); dst)
Base.copyto!(dst::ConstScalarVector, src::AbstractVector) = dst

"""
    SymMatF16{S} / SymMatF16View{S}(data, scale, inv_scale)

Scaled 16-bit symmetric matrix storage (`8 B` aligned `UInt64` for 2D `S=3`,
`12 B` aligned `3×UInt32` for 3D `S=6`) for the ConservativePressure
block-diagonal Jacobi preconditioner `dmat` under `GPUQuantizedStorage = true`.
Vectorized `<2 x half> ↔ <2 x float>` PTX loads/stores keep inner PCG kernels at
full throughput while cutting `dmat` VRAM by 33% (2D) to 50% (3D).
"""
struct SymMatF16{S}
    val::SVector{S, Float16}
end
Base.zero(::Type{SymMatF16{S}}) where {S} = SymMatF16{S}(zero(SVector{S, Float16}))

struct SymMatF16_2D
    w0::UInt32
    w1::UInt32
end
Base.zero(::Type{SymMatF16_2D}) = SymMatF16_2D(UInt32(0), UInt32(0))

struct SymMatF16View{S, A <: AbstractVector} <: AbstractVector{SVector{S, Float32}}
    data::A
    scale::Float32
    inv_scale::Float32
end
Adapt.adapt_structure(to, v::SymMatF16View{S}) where {S} = SymMatF16View{S, typeof(Adapt.adapt(to, v.data))}(Adapt.adapt(to, v.data), v.scale, v.inv_scale)
Base.parent(v::SymMatF16View) = v.data
Base.size(v::SymMatF16View) = size(v.data)
Base.IndexStyle(::Type{<:SymMatF16View}) = IndexLinear()
Base.similar(v::SymMatF16View{S, <:CuArray}, ::Type{E}, dims::Dims) where {S, E} = CuArray{E}(undef, dims)

Base.@propagate_inbounds @inline function Base.getindex(v::SymMatF16View{3, <:CuDeviceArray{SymMatF16_2D, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    u = unsafe_load(reinterpret(Core.LLVMPtr{UInt64, AS}, pointer(v.data, i)), 1, Val(8))
    w0 = (u & UInt64(0xffffffff)) % UInt32
    w1 = (u >> 32) % UInt32
    a, b = _unpack_u32_f16x2(w0)
    c, _ = _unpack_u32_f16x2(w1)
    s = v.scale
    return SVector{3, Float32}(a * s, b * s, c * s)
end
Base.@propagate_inbounds @inline function Base.setindex!(v::SymMatF16View{3, <:CuDeviceArray{SymMatF16_2D, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    sv = SVector{3, Float32}(val)
    is = v.inv_scale
    w0 = _pack_f16x2_u32(sv[1] * is, sv[2] * is)
    w1 = _pack_f16x2_u32(sv[3] * is, 0.0f0)
    u = UInt64(w0) | (UInt64(w1) << 32)
    unsafe_store!(reinterpret(Core.LLVMPtr{UInt64, AS}, pointer(v.data, i)), u, 1, Val(8))
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::SymMatF16View{6, <:CuDeviceArray{SymMatF16{6}, N, AS}}, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{UInt32, AS}, pointer(v.data, i))
    a, b = _unpack_u32_f16x2(unsafe_load(ptr, 1, Val(4)))
    c, d = _unpack_u32_f16x2(unsafe_load(ptr, 2, Val(4)))
    e, f = _unpack_u32_f16x2(unsafe_load(ptr, 3, Val(4)))
    s = v.scale
    return SVector{6, Float32}(a * s, b * s, c * s, d * s, e * s, f * s)
end
Base.@propagate_inbounds @inline function Base.setindex!(v::SymMatF16View{6, <:CuDeviceArray{SymMatF16{6}, N, AS}}, val, i::Int) where {N, AS}
    @boundscheck checkbounds(v.data, i)
    sv = SVector{6, Float32}(val)
    is = v.inv_scale
    ptr = reinterpret(Core.LLVMPtr{UInt32, AS}, pointer(v.data, i))
    unsafe_store!(ptr, _pack_f16x2_u32(sv[1] * is, sv[2] * is), 1, Val(4))
    unsafe_store!(ptr, _pack_f16x2_u32(sv[3] * is, sv[4] * is), 2, Val(4))
    unsafe_store!(ptr, _pack_f16x2_u32(sv[5] * is, sv[6] * is), 3, Val(4))
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::SymMatF16View{S, <:CuDeviceArray{SymMatF16{S}, N, AS}}, i::Int) where {S, N, AS}
    @boundscheck checkbounds(v.data, i)
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(v.data, i))
    s = v.scale
    return SVector{S, Float32}(ntuple(k -> _f16_to_f32_hw(unsafe_load(ptr, k, Val(2))) * s, Val(S)))
end
Base.@propagate_inbounds @inline function Base.setindex!(v::SymMatF16View{S, <:CuDeviceArray{SymMatF16{S}, N, AS}}, val, i::Int) where {S, N, AS}
    @boundscheck checkbounds(v.data, i)
    sv = SVector{S, Float32}(val)
    is = v.inv_scale
    ptr = reinterpret(Core.LLVMPtr{UInt16, AS}, pointer(v.data, i))
    ntuple(k -> unsafe_store!(ptr, _f32_to_f16_hw(sv[k] * is), k, Val(2)), Val(S))
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::SymMatF16View{3, <:AbstractVector{SymMatF16_2D}}, i::Int)
    e = v.data[i]
    h0 = reinterpret(Float16, (e.w0 & UInt32(0xffff)) % UInt16)
    h1 = reinterpret(Float16, (e.w0 >> 16) % UInt16)
    h2 = reinterpret(Float16, (e.w1 & UInt32(0xffff)) % UInt16)
    return SVector{3, Float32}(Float32(h0), Float32(h1), Float32(h2)) * v.scale
end
Base.@propagate_inbounds @inline function Base.setindex!(v::SymMatF16View{3, <:AbstractVector{SymMatF16_2D}}, val, i::Int)
    sv = SVector{3, Float32}(val) * v.inv_scale
    w0 = UInt32(reinterpret(UInt16, Float16(sv[1]))) | (UInt32(reinterpret(UInt16, Float16(sv[2]))) << 16)
    w1 = UInt32(reinterpret(UInt16, Float16(sv[3])))
    v.data[i] = SymMatF16_2D(w0, w1)
    return v
end
Base.@propagate_inbounds @inline function Base.getindex(v::SymMatF16View{S}, i::Int) where {S}
    return SVector{S, Float32}(v.data[i].val) * v.scale
end
Base.@propagate_inbounds @inline function Base.setindex!(v::SymMatF16View{S}, val, i::Int) where {S}
    v.data[i] = SymMatF16{S}(SVector{S, Float16}(SVector{S, Float32}(val) * v.inv_scale))
    return v
end
function Base.fill!(v::SymMatF16View{S, <:CuVector}, val) where {S}
    n = length(v); n == 0 && return v
    @cuda threads=SORT_THREADS blocks=cld(n, SORT_THREADS) _fill_vel_rho_view_kernel!(v, SVector{S, Float32}(val), Int32(n))
    return v
end

const PackedFieldView = Union{Pos4PosView, PosCellIDView, VelRhoVelView, VelRhoRhoView, AccRateAccView, AccRateRateView,
                              VelRho16Array, VelRho16VelView, VelRho16RhoView, AccRate16AccView, AccRate16RateView, VecF16View, PosDelta16View, SymMatF16View}
Base.mightalias(a::PackedFieldView, b::PackedFieldView) = Base.mightalias(a.data, b.data)
Base.mightalias(a::PackedFieldView, b::AbstractArray) = Base.mightalias(a.data, b)
Base.mightalias(a::AbstractArray, b::PackedFieldView) = Base.mightalias(a, b.data)

"""
    vel_rho_pair(Velocity, Density)

Return the backing `VelRho` array when `Velocity` and `Density` are canonical
views over the same `VelRho` buffer, or `nothing` otherwise.
"""
@inline vel_rho_pair(Velocity::VelRhoVelView, Density::VelRhoRhoView) =
    Velocity.data === Density.data ? Velocity.data : nothing
@inline vel_rho_pair(Velocity::VelRho16VelView, Density::VelRho16RhoView) =
    Velocity.data === Density.data ? VelRho16Array(Velocity.data, Density.rho0) : nothing
@inline vel_rho_pair(Velocity, Density) = nothing

"""
    is_canonical_vel_rho(vel_rho, Velocity, Density) -> Bool

Compile-time predicate indicating that `Velocity` and `Density` are canonical
views backed by `vel_rho`, so a single vectorized `store_vel_rho!` updates both
without separate `Velocity`/`Density` stores.
"""
@inline is_canonical_vel_rho(::Nothing, Velocity, Density) = false
@inline is_canonical_vel_rho(::AbstractVector{<:AbstractVelRho}, ::VelRhoVelView, ::VelRhoRhoView) = true
@inline is_canonical_vel_rho(::VelRho16Array, ::VelRho16VelView, ::VelRho16RhoView) = true
@inline is_canonical_vel_rho(vr, Velocity, Density) = false

@inline function pair_vector(PosCells::AbstractVector{PosCell{D, T}}, pᵢ::PosCell{D, T}, j::Int32,
                             rowcell::Int32, row::CellRow, s::T) where {D, T <: Real}
    pⱼ = load_pos_cell(PosCells, j)
    return (pᵢ.rel - pⱼ.rel) + s * cell_shift(Val(D), rowcell - pⱼ.cell, row, T)
end

@inline function pair_vector(PosCells::AbstractVector{PosCell{D, T}}, pᵢ::PosCell{D, T}, j::Int32,
                             rowcell::Int32, row::CellRow, s::SVector{D, T}) where {D, T <: Real}
    pⱼ = load_pos_cell(PosCells, j)
    return (pᵢ.rel - pⱼ.rel) + s .* cell_shift(Val(D), rowcell - pⱼ.cell, row, T)
end

@inline function pair_vector(PosCells::AbstractVector{PosCell{D, T}}, pᵢ::PosCell{D, T}, j::Int32,
                             rowcell::Int32, row::CellRow, s::NTuple{D, T}) where {D, T <: Real}
    return pair_vector(PosCells, pᵢ, j, rowcell, row, SVector{D, T}(s))
end

"""
Zero-overhead shifted view of the boundary partition inside a unified
`CellStart` buffer (`offset == grid.ncells`), keeping `ncells` in a register
inside interaction kernels.
"""
struct OffsetCellStart{A <: AbstractVector{Int32}} <: AbstractVector{Int32}
    data::A
    offset::Int32
end

Base.parent(o::OffsetCellStart) = o.data
Base.size(o::OffsetCellStart) = (max(0, length(o.data) - Int(o.offset)),)
Base.IndexStyle(::Type{<:OffsetCellStart}) = IndexLinear()
Base.@propagate_inbounds @inline Base.getindex(o::OffsetCellStart, i::Integer) =
    @inbounds o.data[o.offset + Int32(i)]

"""
Fixed-pointer view of the boundary-cell prefix sums (`CellStart[ncells+1 : 2*ncells+1]`)
inside a unified partitioned `CellStart` buffer. Because both `data` and
`grid_dev` pointers remain invariant across dynamic `ncells` changes, captured
CUDA graphs never need invalidation unless cell capacity grows.
"""
struct WallCellStartView{A <: AbstractVector{Int32}, G <: AbstractVector} <: AbstractVector{Int32}
    data::A
    grid_dev::G
    len::Int
end

Adapt.adapt_structure(to, w::WallCellStartView) =
    WallCellStartView(Adapt.adapt(to, w.data), Adapt.adapt(to, w.grid_dev), w.len)

Base.parent(w::WallCellStartView) = w.data
Base.size(w::WallCellStartView) = (w.len,)
Base.IndexStyle(::Type{<:WallCellStartView}) = IndexLinear()
Base.@propagate_inbounds @inline Base.getindex(w::WallCellStartView, i::Integer) =
    @inbounds w.data[w.grid_dev[1].ncells + Int32(i)]

function Base.Array(w::WallCellStartView{<:CuVector{Int32}})
    w.len == 0 && return Int32[]
    nc = Int(only(Array(w.grid_dev)).ncells)
    return Array(view(w.data, (nc + 1):(nc + w.len)))
end

function Base.Array(v::SubArray{Int32, 1, <:WallCellStartView{<:CuVector{Int32}}, Tuple{UnitRange{Int}}})
    w = parent(v)
    r = first(parentindices(v))
    isempty(r) && return Int32[]
    nc = Int(only(Array(w.grid_dev)).ncells)
    return Array(view(w.data, (nc + first(r)):(nc + last(r))))
end

@inline resolve_wall_cell_start(w::WallCellStartView, grid::Union{CellGrid, YMajorCellGrid, SplitXCellGrid}) = OffsetCellStart(w.data, grid.ncells)
@inline resolve_wall_cell_start(w::WallCellStartView, grid::LoadedBrickGrid) = OffsetCellStart(w.data, grid.meta.ncells)
@inline resolve_wall_cell_start(w, grid::AbstractCellGrid) = w

"""
Device-side Level-1 brick directory and Morton-ordering buffers for a sparse
2-level brick `CellListWorkspace`.
"""
mutable struct SparseBrickWorkspace{D, R, Rx}
    meta::BrickGridMeta{D, R, Rx}
    meta_dev::CuVector{BrickGridMeta{D, R, Rx}}
    dir_capacity::Int
    dir::CuVector{Int32}
    dir_ranks::CuVector{Int32}
    brick_capacity::Int
    coords::CuVector{NTuple{D, Int32}}
    morton_keys_a::CuVector{UInt64}
    morton_keys_b::CuVector{UInt64}
    morton_vals_a::CuVector{Int32}
    morton_vals_b::CuVector{Int32}
    radix_hist::CuVector{Int32}
    radix_offsets::CuVector{Int32}
    WallCellStart::WallCellStartView{<:CuVector{Int32}, <:CuVector{BrickGridMeta{D, R, Rx}}}
    active_bricks_host::Vector{Int32}
end

function SparseBrickWorkspace{D, R, Rx}(cell_start::CuVector{Int32}, cell_capacity::Int,
                                        partitioned::Bool;
                                        initial_dir::Int = 4096, initial_bricks::Int = 1024) where {D, R, Rx}
    meta = BrickGridMeta{D, R, Rx}()
    meta_dev = CuArray([meta])
    dcap = max(1, initial_dir)
    bcap = max(1, initial_bricks)
    rblocks = max(1, cld(bcap, SORT_THREADS))
    wall_start = WallCellStartView(cell_start, meta_dev, partitioned ? cell_capacity + 1 : 0)
    host_buf = zeros(Int32, 1)
    return SparseBrickWorkspace{D, R, Rx}(
        meta,
        meta_dev,
        dcap,
        CUDA.zeros(Int32, dcap),
        CuVector{Int32}(undef, dcap),
        bcap,
        CuVector{NTuple{D, Int32}}(undef, bcap),
        CuVector{UInt64}(undef, bcap),
        CuVector{UInt64}(undef, bcap),
        CuVector{Int32}(undef, bcap),
        CuVector{Int32}(undef, bcap),
        CuVector{Int32}(undef, 256 * rblocks),
        CuVector{Int32}(undef, 256 * rblocks),
        wall_start,
        host_buf,
    )
end

@inline sparse_grid_view(sp::SparseBrickWorkspace{D, R, Rx}) where {D, R, Rx} =
    SparseBrickGrid{D, R, Rx, typeof(sp.meta_dev), typeof(sp.dir), typeof(sp.coords)}(sp.meta_dev, sp.dir, sp.coords)

"""
Device side buffers of the cell list. Capacities grow on demand when the
bounding box of the particles grows; `generation` counts those
reallocations so that holders of raw device pointers (captured graphs) can
notice. `grid_dev` is a one element device copy of `grid` for the kernels.
The bounding-box reduction and grid validation finish on the device; the host
consumes the status/header through the necessary timestep readback, or through
a dedicated header read for standalone calls, before launching the histogram.
`T` is the element type of the positions that are binned (`Float64` with
`GPUDoublePosition`), used by the bounding box reduction.
`fixed_grid` retains the first consumed bounds and `expansion` enables growth
per side; `grid_initialized` distinguishes those bounds from the placeholder
header, including when conditional preparation skips the first launch.
"""
mutable struct CellListWorkspace{D, T, R, Rx, M <: Unsigned}
    grid::CellGrid{D, R, Rx}
    grid_dev::CuVector{CellGrid{D, R, Rx}}
    grid_state_dev::CuVector{GridBuildState{D, R, Rx}}
    grid_state_host::Vector{GridBuildState{D, R, Rx}}
    grid_prepared::Bool
    grid_initialized::Bool
    fixed_grid::Bool
    expansion::NTuple{D, Tuple{Bool, Bool}}
    periodicity::Union{Nothing, PeriodicBoundary{D, T}, PeriodicBox{D, T}}
    freeze_count::Union{Nothing, CuVector{Int32}}
    newly_frozen::Int
    frozen_total::Int
    generation::Int
    cell_capacity::Int               # max ncells before reallocation
    CellStart::CuVector{Int32}       # capacity >= ncells + 1 (or 2*ncells + 1 when partitioned)
    Counts::CuVector{Int32}          # capacity >= ncells (or 2*ncells when partitioned)
    partitioned::Bool
    WallCellStart::WallCellStartView{<:CuVector{Int32}, <:CuVector{CellGrid{D, R, Rx}}}
    WallRowMask::CuVector{M}         # dense partitioned per-cell wall-row bitmask (empty otherwise)
    n_fluid_dev::CuVector{Int32}     # 1-element live fluid count when partitioned, else empty
    n_fluid_host::Vector{Int32}      # reusable 1-element host staging for `n_fluid_dev`
    n_fluid::Int
    cell_overflow::CuVector{UInt32}  # 2-element live monotonic max cell overflow (slot 1: accepted, slot 2: fused predictor)
    ReorderScratch::CuVector{Int32}  # length 2n contiguous backing buffer for (Perm, CellIDScratch), idle between rebuilds
    Perm::CuVector{Int32}            # length n view into ReorderScratch[1:n], new index -> old index
    CellIDScratch::CuVector{Int32}   # length n view into ReorderScratch[n+1:2n], cell of particle (old order)
    MultiCells::CuVector{Int32}      # compact list of cells with count >= 2 (length <= cld(n, 2))
    MultiCellCount::CuVector{Int32}  # 1-element device count of cells in MultiCells
    bbox_ws::BoundingBoxWorkspace{D, T}
    scan_ws::IntScanWorkspace
    max_cells::Int
    deterministic::Bool
    sparse::Union{Nothing, SparseBrickWorkspace{D, R, Rx}}
    nrebuilds::Int
    grid_status_readbacks::Int
    capacity_growths::Int
    bbox_host_readbacks::Int
end

@inline is_sparse(ws::CellListWorkspace) = ws.sparse !== nothing
@inline kernel_grid(ws::CellListWorkspace) = ws.sparse === nothing ? ws.grid_dev : sparse_grid_view(ws.sparse)
@inline wall_cell_start(ws::CellListWorkspace) = ws.sparse === nothing ? ws.WallCellStart : ws.sparse.WallCellStart
@inline wall_row_mask(ws::CellListWorkspace) = isempty(ws.WallRowMask) ? nothing : ws.WallRowMask
@inline active_brick_count(ws::CellListWorkspace) = ws.sparse === nothing ? 0 : Int(ws.sparse.meta.n_bricks)
@inline active_cell_count(ws::CellListWorkspace) = ws.sparse === nothing ? Int(ws.grid.ncells) : Int(ws.sparse.meta.ncells)

function host_cell_grid(ws::CellListWorkspace{D, T, R, Rx}) where {D, T, R, Rx}
    ws.sparse === nothing && return ws.grid
    sp = ws.sparse
    nb = Int(sp.meta.n_bricks)
    coords = nb == 0 ? NTuple{D, Int32}[] : Array(view(sp.coords, 1:nb))
    return SparseHostGrid{D, R, Rx}(sp.meta, coords)
end

@inline sparse_max_dir_entries(ws::CellListWorkspace) = min(Int(0x0fffffff), max(MAX_SPARSE_DIR_ENTRIES, ws.max_cells))

"""
    CellListWorkspace{D, T}(n; reach = 1, x_reach = reach, max_cells, deterministic, fixed_grid = false, expansion, sparse = false)

Cell list buffers for `n` particles whose positions are `SVector{D, T}`.
`reach` selects the grid along axes `2..D` and `x_reach` along the contiguous
`x` axis: cells of edges `(H / x_reach, H / reach, ...)` and a
`(2 x_reach + 1) * (2 reach + 1)^(D-1)` stencil (see the module documentation).
With `sparse = true` (3D only), Level 1 stores a coarse brick directory of
power-of-two `~2H` bricks (e.g. `8 x 4 x 4 = 128` fine subcells for
`R = 2, Rx = 4`) and Level 2 allocates `CellStart`/`Counts` only for occupied
bricks ordered along a 3D Morton (Z-order) curve.
With `fixed_grid = true`, the first successfully consumed preparation sets the
initial bounds. Subsequent rebuilds retain them and grow only on sides enabled
by `expansion`, a tuple of `(negative, positive)` Boolean pairs in axis order.
All sides are locked by default. The simulation driver freezes escaped
particles before reordering. Raw position-only calls cannot freeze particle
state and report a locked-side error instead. The support radius must remain
constant for the lifetime of a fixed workspace.
"""
function CellListWorkspace{D, T}(n::Integer; reach::Integer = 1, x_reach::Integer = reach,
                                 max_cells::Integer = 50_000_000,
                                 deterministic::Bool = true, fixed_grid::Bool = false,
                                 expansion::NTuple{D, Tuple{Bool, Bool}} = ntuple(_ -> (false, false), D),
                                 periodicity::Union{Nothing, AbstractPeriodicBoundary{D}} = nothing,
                                 partitioned::Bool = false,
                                 sparse::Bool = false,
                                 multi_cells::Union{Nothing, CuVector{Int32}} = nothing,
                                 reorder_scratch::Union{Nothing, CuVector{Int32}} = nothing) where {D, T}
    reach >= 1 || throw(ArgumentError("the cell list reach must be at least 1, got $reach"))
    reach <= typemax(Int32) || throw(ArgumentError("the cell list reach is too large: $reach"))
    x_reach >= 1 || throw(ArgumentError("the cell list x_reach must be at least 1, got $x_reach"))
    x_reach <= typemax(Int32) || throw(ArgumentError("the cell list x_reach is too large: $x_reach"))
    0 <= n <= CELL_INDEX_LIMIT || throw(ArgumentError("the cell-list particle count must be between 0 and $CELL_INDEX_LIMIT, got $n"))
    max_cells >= 1 || throw(ArgumentError("GPUMaxCells must be at least 1, got $max_cells"))
    fixed_grid || !any(sides -> any(sides), expansion) ||
        throw(ArgumentError("grid expansion requires fixed_grid = true"))
    !sparse || (D == 3 && periodicity === nothing) ||
        throw(ArgumentError("sparse 2-level brick cell lists require nonperiodic 3D domains"))
    R = Int(reach)
    Rx = Int(x_reach)
    bbox_ws = BoundingBoxWorkspace{D, T}(n)
    grid = CellGrid{D, R, Rx}()
    grid_dev = CuArray([grid])
    counts_capacity = 1024
    cell_start = CuVector{Int32}(undef, (partitioned ? 2 * counts_capacity : counts_capacity) + 1)
    counts = CuVector{Int32}(undef, partitioned ? 2 * counts_capacity : counts_capacity)
    wall_start = WallCellStartView(cell_start, grid_dev, partitioned ? counts_capacity + 1 : 0)
    M = wall_row_mask_type(D, R)
    wall_mask = (partitioned && wall_row_mask_supported(D, R)) ? CuVector{M}(undef, counts_capacity) : CuVector{M}(undef, 0)
    sparse_ws = sparse ? SparseBrickWorkspace{D, R, Rx}(cell_start, counts_capacity, partitioned) : nothing
    multi_cells_buf = if !deterministic
        CuVector{Int32}(undef, 0)
    elseif multi_cells !== nothing
        n == 0 || length(multi_cells) >= max(1, cld(n, 2)) ||
            throw(ArgumentError("multi_cells alias has length $(length(multi_cells)), need at least $(max(1, cld(n, 2)))"))
        multi_cells
    else
        CuVector{Int32}(undef, max(1, cld(n, 2)))
    end
    reorder_scratch_buf = if reorder_scratch !== nothing
        n == 0 || length(reorder_scratch) >= 2 * n ||
            throw(ArgumentError("reorder_scratch alias has length $(length(reorder_scratch)), need at least $(2 * n)"))
        reorder_scratch
    else
        CuVector{Int32}(undef, 2 * n)
    end
    perm_view = n == 0 ? CuVector{Int32}(undef, 0) : view(reorder_scratch_buf, 1:n)
    cid_scratch_view = n == 0 ? CuVector{Int32}(undef, 0) : view(reorder_scratch_buf, (n + 1):(2 * n))
    grid_state = GridBuildState{D, R, Rx}(grid, GRID_NOT_NEEDED)
    return CellListWorkspace{D, T, R, Rx, M}(
        grid,
        grid_dev,
        CuArray([grid_state]),
        [grid_state],
        false,
        false,
        fixed_grid,
        periodic_expansion_flags(periodicity, expansion),
        periodicity === nothing ? nothing : convert(AbstractPeriodicBoundary{D, T}, periodicity),
        fixed_grid ? CUDA.zeros(Int32, 1) : nothing,
        0,
        0,
        0,
        counts_capacity,
        cell_start,
        counts,
        partitioned,
        wall_start,
        wall_mask,
        partitioned ? CUDA.zeros(Int32, 1) : CuVector{Int32}(undef, 0),
        zeros(Int32, 1),
        -1,
        CUDA.zeros(UInt32, (D == 3 && R >= 2) ? CELL_OVERFLOW_SLAB_LEN : 2),
        reorder_scratch_buf,
        perm_view,
        cid_scratch_view,
        multi_cells_buf,
        deterministic ? CUDA.zeros(Int32, 1) : CuVector{Int32}(undef, 0),
        bbox_ws,
        IntScanWorkspace(max(n, partitioned ? 2 * counts_capacity : counts_capacity)),
        Int(max_cells),
        deterministic,
        sparse_ws,
        0,
        0,
        0,
        0,
    )
end

@inline function read_n_fluid(ws::CellListWorkspace)
    copyto!(ws.n_fluid_host, ws.n_fluid_dev)
    return Int(@inbounds ws.n_fluid_host[1])
end

@inline request_periodic_rebuild!(::Nothing) = nothing
@inline function request_periodic_rebuild!(step::DeviceStep)
    @inbounds step.i[I_STOP] == STOP_PERIODIC_IMAGES || CUDA.atomic_xchg!(pointer(step.i, I_STOP), STOP_REBUILD)
    return nothing
end

function periodic_wrap_kernel!(Position, periodicity, step, state, n::Int32)
    i = thread_index()
    i > n && return nothing
    @inbounds begin
        state === nothing || !(state.types[i] in (Fixed, Frozen)) || return nothing
        x = Position[i]
        wrapped = if state !== nothing && state.floating !== nothing && state.types[i] == Floating
            body = state.floating
            b = body.body[state.groups[i]]
            center = body.center[b]
            x + (wrap_periodic_position(center, periodicity) - center)
        else
            wrap_periodic_position(x, periodicity)
        end
        if wrapped != x && all(isfinite, wrapped)
            Position[i] = wrapped
            request_periodic_rebuild!(step)
        end
        if state !== nothing && state.ghosts !== nothing
            slot = state.slots === nothing ? i : state.slots[i]
            if slot > 0 && !iszero(state.ghosts[slot])
                state.ghosts[slot] = state.types[i] == Moving ? wrapped + state.normals[slot] : state.ghosts[slot] + (wrapped - x)
            end
        end
    end
    return nothing
end

function periodic_wrap_bodies_kernel!(body, periodicity, step)
    b = thread_index()
    b > body.nbodies && return nothing
    @inbounds begin
        body.frozen[b] == 0 || return nothing
        center = body.center[b]
        delta = wrap_periodic_position(center, periodicity) - center
        if !iszero(delta) && all(isfinite, delta)
            body.center[b] += delta
            body.center_n[b] += delta
            body.center_half[b] += delta
            c = body.constraints[b]
            if c.hinge
                body.constraints[b] = typeof(c)(c.active, c.translation_free, c.velocity,
                    c.rotation_free, c.omega, c.hinge, c.point + delta, c.axis,
                    c.hinge_prescribed, c.hinge_velocity)
            end
            request_periodic_rebuild!(step)
        end
    end
    return nothing
end

