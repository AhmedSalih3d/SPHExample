# Measure every run listed in runs/timings.csv, of both codes, with free_surface.jl. Needs no GPU.
#
#     julia --project=gpu_version "gpu_version/validation cases/spheric_test_05/score.jl"
#
# Reads frames/snapshot_k.csv of each run. Writes profiles.csv to the run folder, and scores.csv (one row per
# photograph) and summary.csv (one row per run) to SPH_OUTPUT_DIR (default runs/).
include(joinpath(@__DIR__, "case.jl"))

"""
The measurement used before: the highest water particle in bins of max(6 mm, 2.5 dx) against the highest digitised
point of the bin. It takes drops and spray for the surface. Kept only to show the effect of replacing it.
"""
function max_particle_rmse(depth_mm, k, x, y, dx)
    width = max(0.006, 2.5dx)
    bins = length(X_RANGE[1]:width:X_RANGE[2])
    function highest(px, py, empty)
        top = fill(Float64(empty), bins)
        for (a, b) in zip(px, py)
            X_RANGE[1] <= a <= X_RANGE[2] || continue
            bin = clamp(round(Int, (a - X_RANGE[1]) / width) + 1, 1, bins)
            (isnan(top[bin]) || b > top[bin]) && (top[bin] = b)
        end
        return top
    end
    simulated, measured = highest(x, y .+ dx / 2, 0.0), highest(experiment(depth_mm, k)..., NaN)
    keep = findall(!isnan, measured)
    return 1000 * rms(simulated[keep] - measured[keep])
end

pooled(rows, value, weight) = sqrt(sum(row -> isnan(row[value]) ? 0.0 : row[weight] * row[value]^2, rows) / sum(row -> row[weight], rows))

let
    output_dir = abspath(get(ENV, "SPH_OUTPUT_DIR", joinpath(@__DIR__, "runs")))
    runs = Dict(row.folder => row for row in CSV.File(joinpath(output_dir, "timings.csv")))   # the last row of a folder counts
    scores, summary = NamedTuple[], NamedTuple[]
    for folder in sort(collect(keys(runs)))
        run = runs[folder]
        dx, depth_mm = run.dx, run.depth_mm
        profiles = NamedTuple[]
        rows = map(enumerate(load_frames(joinpath(output_dir, folder), depth_mm))) do (k, frame)
            x, y = frame.x[frame.water], frame.y[frame.water]
            errors, profile = score(depth_mm, k, x, y, dx)
            keep = findall(!isnan, profile.measured)
            # Second definition: where the kernel sum of water and walls falls to one half.
            kernel = kernel_surface(frame.x, frame.y, dx)
            apart = abs.(kernel[keep] .- profile.simulated[keep]) ./ dx
            gap2 = bulk_surface(x, y, dx; gap = 2.0)
            append!(profiles, [(; snapshot = k, x = profile.x[b], simulated = profile.simulated[b], kernel = kernel[b], gap2 = gap2[b], measured = profile.measured[b],
                multi = profile.multi[b]) for b in eachindex(profile.x)])
            (; code = run.code, solver = run.solver, depth_mm, dx, gate_ramp = run.gate_ramp, snapshot = k, time = snapshot_times(depth_mm)[k], frame_time = frame.t,
                errors..., bins_single = errors.bins - errors.bins_multi, rmse_gap1_5_mm = score(depth_mm, k, x, y, dx; gap = 1.5)[1].rmse_mm,
                rmse_gap2_mm = score(depth_mm, k, x, y, dx; gap = 2.0)[1].rmse_mm, rmse_gap4_mm = score(depth_mm, k, x, y, dx; gap = 4.0)[1].rmse_mm, rmse_kernel_mm = 1000 * rms(kernel[keep] .- profile.measured[keep]),
                kernel_apart_mean_dx = sum(apart) / length(apart), kernel_apart_max_dx = maximum(apart), kernel_apart_share = count(>(1), apart) / length(apart),
                rmse_max_particle_mm = max_particle_rmse(depth_mm, k, x, y, dx))
        end
        CSV.write(joinpath(output_dir, folder, "profiles.csv"), profiles)
        append!(scores, rows)
        bins = sum(row -> row.bins, rows)
        push!(summary, (; (name => getproperty(run, name) for name in propertynames(run) if name != :folder)...,
            ms_per_step = 1000 * run.seconds / run.steps, rmse_mm = pooled(rows, :rmse_mm, :bins), rmse_worst_mm = maximum(row -> row.rmse_mm, rows),
            mae_mm = sum(row -> row.bins * row.mae_mm, rows) / bins, bias_mm = sum(row -> row.bins * row.bias_mm, rows) / bins,
            multi_share = sum(row -> row.bins_multi, rows) / bins, rmse_single_mm = pooled(rows, :rmse_single_mm, :bins_single),
            rmse_multi_mm = pooled(rows, :rmse_multi_mm, :bins_multi), rmse_gap1_5_mm = pooled(rows, :rmse_gap1_5_mm, :bins),
            rmse_gap2_mm = pooled(rows, :rmse_gap2_mm, :bins), rmse_gap4_mm = pooled(rows, :rmse_gap4_mm, :bins), rmse_kernel_mm = pooled(rows, :rmse_kernel_mm, :bins),
            kernel_apart_mean_dx = sum(row -> row.bins * row.kernel_apart_mean_dx, rows) / bins, kernel_apart_max_dx = maximum(row -> row.kernel_apart_max_dx, rows),
            kernel_apart_share = sum(row -> row.bins * row.kernel_apart_share, rows) / bins,
            rmse_max_particle_mm = sqrt(sum(row -> row.rmse_max_particle_mm^2, rows) / length(rows))))
        println(last(summary))
    end
    CSV.write(joinpath(output_dir, "scores.csv"), scores)
    CSV.write(joinpath(output_dir, "summary.csv"), summary)
end
