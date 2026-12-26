# Shared path, environment-override, metadata conversion, and ConservativePressure
# helpers for improved WCSPH (`SalihBC` + `ConservativePressure`) example cases.
const WCSPH_DIR = @__DIR__
const WCSPH_EXAMPLE_DIR = dirname(WCSPH_DIR)
const WCSPH_GPU_ROOT = dirname(WCSPH_EXAMPLE_DIR)
const WCSPH_REPO_ROOT = dirname(WCSPH_GPU_ROOT)

function wcsph_input_dir(subpath::AbstractString)
    gpu_candidate = joinpath(WCSPH_GPU_ROOT, "input", subpath)
    isdir(gpu_candidate) && return gpu_candidate
    return joinpath(WCSPH_REPO_ROOT, "input", subpath)
end

function wcsph_data_dir(subparts::AbstractString...)
    return joinpath(WCSPH_EXAMPLE_DIR, "data", subparts...)
end

function wcsph_save_location(folder::AbstractString)
    override = strip(get(ENV, "SPH_WCSPH_SAVE_DIR", ""))
    isempty(override) || return abspath(override)
    return joinpath(WCSPH_GPU_ROOT, "output", "wcsph", folder)
end

function wcsph_duration(default::Real)
    override = strip(get(ENV, "SPH_WCSPH_DURATION", ""))
    isempty(override) && return Float64(default)
    val = parse(Float64, override)
    (isfinite(val) && val > 0.0) || throw(ArgumentError("SPH_WCSPH_DURATION must be finite and positive, got $override"))
    return val
end

function _wcsph_env_bool(key::AbstractString, default::Bool)
    raw = lowercase(strip(get(ENV, key, "")))
    isempty(raw) && return default
    raw in ("1", "true", "yes", "on") && return true
    raw in ("0", "false", "no", "off") && return false
    throw(ArgumentError("$key must be a boolean value, got '$raw'"))
end

wcsph_visualize(default::Bool) = _wcsph_env_bool("SPH_WCSPH_VISUALIZE", default)
wcsph_open_log(default::Bool) = _wcsph_env_bool("SPH_WCSPH_OPEN_LOG", default)
wcsph_live_viewer() = _wcsph_env_bool("SPH_LIVE_VIEWER", false)

"""
    include_example_definitions!(mod::Module, rel_path::AbstractString)

Include definitions (functions, structs, constants, modules, imports) from an
existing script under `gpu_version/example/` while skipping top-level `run_*`
invocations, `if` auto-run guards, and `let` simulation blocks.
"""
function include_example_definitions!(mod::Module, rel_path::AbstractString)
    full_path = joinpath(WCSPH_EXAMPLE_DIR, rel_path)
    return Base.include(mod, full_path) do expr
        if expr isa Expr
            if expr.head === :call && !isempty(expr.args) && startswith(string(expr.args[1]), "run_")
                return nothing
            elseif expr.head === :if || expr.head === :let
                return nothing
            end
        end
        return expr
    end
end

"""
    with_salih_bc(meta::SimulationMetaData; kwargs...)

Clone `meta` into a `SimulationMetaData{D, T, NoShifting, K, SalihBC, L}`
configured for the improved WCSPH formulation (`SalihBC` + cached interaction
fields for `ConservativePressure`).
"""
function with_salih_bc(
    meta::SimulationMetaData{D, T, S, K, B, L};
    simulation_name::AbstractString = endswith(meta.SimulationName, "_WCSPH") ? meta.SimulationName : meta.SimulationName * "_WCSPH",
    cache_interaction_fields::Bool = (D == 2),
    tensile_instability_control::Bool = false,
    boundary_forces::Bool = false,
    fuse_corrector::Bool = true,
    rebuild_skin::Union{Nothing, Real} = nothing,
) where {D, T, S, K, B, L}
    fnames = fieldnames(typeof(meta))
    base = NamedTuple{fnames}(Tuple(getfield(meta, f) for f in fnames))
    updates = (;
        SimulationName = String(simulation_name),
        GPUCacheInteractionFields = cache_interaction_fields,
        GPUTensileInstabilityControl = tensile_instability_control,
        GPUBoundaryForces = boundary_forces,
        GPUFuseCorrector = fuse_corrector,
    )
    if rebuild_skin !== nothing
        updates = merge(updates, (; GPURebuildSkin = Float64(rebuild_skin)))
    end
    return SimulationMetaData{D, T, NoShifting, K, SalihBC, L}(; merge(base, updates)...)
end

"""
    wcsph_enclosed_cp(; kwargs...)

Default improved WCSPH `ConservativePressure` configuration for enclosed,
periodic, and moving-body internal flows paired with `SalihBC` using physical
concepts only:
- Strictly-central 1st-order momentum projection (`iterations = 2, solve_every = 2`)
  with standard symmetric SPH continuity (`apply_to_density = false`) and natural
  kernel edge weights (`edge_weight = :kernel`),
- Consistent `SalihBC` wall operators (`salih_consistent_operators = true`, `conservative_viscosity = 0.0`),
- Zero-lag physical Stokes bulk (dilatational) viscosity (`bulk_viscosity = 0.15`),
- End-to-end variable-mass `:conservative_ale` transport (`shifting_pressure_coeff = 0.001`,
  `shifting_flow_coeff = 12.0`, symmetric pairwise mass-bound limiter, exact global mass,
  finite-dt linear momentum, kinetic-energy neutrality, and Galilean invariance),
- Closed-domain geometric volume constraint (`volume_conservation = 1.0`),
- Zero non-physical numerical dampers (`velocity_filter = 0.0`, `regularization = 0.0`,
  `regularization_damping = 0.0`, `shifting_damping = 0.0`, `pressure_projection = 0.0`).
"""
function wcsph_enclosed_cp(;
    iterations::Int = 2,
    solve_every::Int = 2,
    max_correction_ratio::Real = 0.5,
    apply_to_density::Bool = false,
    bulk_viscosity::Real = 0.15,
    shifting_pressure_coeff::Real = 0.001,
    shifting_flow_coeff::Real = 12.0,
    shifting_mode::Symbol = :conservative_ale,
    regularization::Real = 0.0,
    regularization_radius::Real = 0.85,
    regularization_damping::Real = 0.0,
    pressure_projection::Real = 0.0,
    pressure_projection_every::Int = 8,
    pressure_projection_iterations::Int = 4,
    pressure_projection_coarse::Bool = true,
    pressure_projection_screen::Real = 20.0,
    conservative_viscosity::Real = 0.0,
    salih_consistent_operators::Bool = true,
    velocity_filter::Real = 0.0,
    volume_conservation::Real = 1.0,
    edge_weight::Symbol = :kernel,
)
    return ConservativePressure(;
        iterations = iterations,
        solve_every = solve_every,
        free_surface_threshold = 0.0,
        max_correction_ratio = max_correction_ratio,
        apply_to_density = apply_to_density,
        bulk_viscosity = bulk_viscosity,
        shifting_pressure_coeff = shifting_pressure_coeff,
        shifting_flow_coeff = shifting_flow_coeff,
        shifting_mode = shifting_mode,
        regularization = regularization,
        regularization_radius = regularization_radius,
        regularization_damping = regularization_damping,
        pressure_projection = pressure_projection,
        pressure_projection_every = pressure_projection_every,
        pressure_projection_iterations = pressure_projection_iterations,
        pressure_projection_coarse = pressure_projection_coarse,
        pressure_projection_screen = pressure_projection_screen,
        conservative_viscosity = conservative_viscosity,
        salih_consistent_operators = salih_consistent_operators,
        velocity_filter = velocity_filter,
        volume_conservation = volume_conservation,
        edge_weight = edge_weight,
    )
end

"""
    wcsph_free_surface_cp(; kwargs...)

Default improved WCSPH `ConservativePressure` configuration for free-surface,
wave, dam-break, sloshing, open-boundary, and floating-body flows paired with `SalihBC`
using physical concepts only (unified with `wcsph_enclosed_cp`):
- Strictly-central 1st-order momentum projection (`iterations = 2, solve_every = 2`) with
  C¹ free-surface ramp (`free_surface_threshold = 0.85`) and natural kernel edge weights
  (`edge_weight = :kernel`),
- Standard symmetric SPH continuity (`apply_to_density = false`),
- Consistent `SalihBC` wall operators (`salih_consistent_operators = true`, `conservative_viscosity = 0.0`),
- Zero-lag physical Stokes bulk (dilatational) viscosity (`bulk_viscosity = 0.15`),
- Exact continuum variable-mass `:conservative_ale` transport (`shifting_pressure_coeff = 0.0005`,
  `shifting_flow_coeff = 8.0`), smoothly ramping to purely Lagrangian `δv = 0` on free surfaces,
- Zero non-physical numerical dampers (`velocity_filter = 0.0`, `regularization = 0.0`,
  `regularization_damping = 0.0`, `shifting_damping = 0.0`, `pressure_projection = 0.0`).
"""
function wcsph_free_surface_cp(;
    iterations::Int = 2,
    solve_every::Int = 2,
    free_surface_threshold::Real = 0.85,
    max_correction_ratio::Real = 0.5,
    apply_to_density::Bool = false,
    bulk_viscosity::Real = 0.15,
    shifting_pressure_coeff::Real = 0.0005,
    shifting_flow_coeff::Real = 8.0,
    shifting_mode::Symbol = :conservative_ale,
    regularization::Real = 0.0,
    regularization_radius::Real = 0.85,
    regularization_damping::Real = 0.0,
    conservative_viscosity::Real = 0.0,
    salih_consistent_operators::Bool = true,
    velocity_filter::Real = 0.0,
    edge_weight::Symbol = :kernel,
    pressure_projection::Real = 0.0,
    pressure_projection_every::Int = 8,
    pressure_projection_iterations::Int = 4,
    pressure_projection_coarse::Bool = true,
    pressure_projection_screen::Real = 20.0,
)
    return ConservativePressure(;
        iterations = iterations,
        solve_every = solve_every,
        free_surface_threshold = free_surface_threshold,
        max_correction_ratio = max_correction_ratio,
        apply_to_density = apply_to_density,
        bulk_viscosity = bulk_viscosity,
        shifting_pressure_coeff = shifting_pressure_coeff,
        shifting_flow_coeff = shifting_flow_coeff,
        shifting_mode = shifting_mode,
        regularization = regularization,
        regularization_radius = regularization_radius,
        regularization_damping = regularization_damping,
        conservative_viscosity = conservative_viscosity,
        salih_consistent_operators = salih_consistent_operators,
        velocity_filter = velocity_filter,
        edge_weight = edge_weight,
        pressure_projection = pressure_projection,
        pressure_projection_every = pressure_projection_every,
        pressure_projection_iterations = pressure_projection_iterations,
        pressure_projection_coarse = pressure_projection_coarse,
        pressure_projection_screen = pressure_projection_screen,
    )
end
