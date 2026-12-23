# Free surface of the wet-bed dam break and its error against the photographs of Janosi et al. (2004).
# Used by WetBedDamBreak.jl and, for both codes, by the comparison with DualSPHysics (score.jl).
#
# The surface is the top of the water that is connected to the bed. Drops and spray above it are not the surface.
# All lengths of the definition are multiples of the particle spacing, so it is the same at every resolution.

const X_RANGE = (0.38, 1.04)   # range of the digitised profiles [m]
const BIN_WIDTH = 2.0          # width of a bin, in particle spacings
const GAP = 3.0                # vertical gap that ends the water column, in particle spacings
const SMOOTHING = 1.3 * sqrt(2) # smoothing length of the case, in particle spacings
const MULTI_VALUED = 0.005     # outline branches further apart than this are different surfaces [m]
const STROKE = 0.06            # digitised points further apart than this are not joined [m]

bin_count(dx) = floor(Int, (X_RANGE[2] - X_RANGE[1]) / (BIN_WIDTH * dx) + 1e-9)
bin_centres(dx) = [X_RANGE[1] + (k - 0.5) * BIN_WIDTH * dx for k in 1:bin_count(dx)]
bin_index(x, dx) = floor(Int, (x - X_RANGE[1]) / (BIN_WIDTH * dx)) + 1

"""
    bulk_surface(x, y, dx; gap = GAP)

Height of the water surface in every bin of `bin_centres(dx)`, from the centres `x`, `y` of the water particles.

In each bin the particles are scanned upward from the bed. The column ends at the first vertical gap larger than
`gap * dx`; the bed counts as a particle half a spacing below it. Particles above the gap are drops, spray or an
overturning jet and are ignored. Stretched water has rows of particles up to two spacings apart, so a smaller gap
cuts through water that is whole; a hole of three spacings is a real void. Half a spacing is added to the highest particle of the column, because a particle
fills a cell of one spacing: the result is the surface and not a particle centre. A bin without water on the bed is 0.
"""
function bulk_surface(x, y, dx; gap = GAP)
    columns = [Float64[] for _ in 1:bin_count(dx)]
    for (px, py) in zip(x, y)
        k = bin_index(px, dx)
        1 <= k <= length(columns) && push!(columns[k], py)
    end
    return map(columns) do heights
        top = -dx / 2
        for height in sort!(heights)
            height - top > gap * dx && break
            top = height
        end
        top + dx / 2
    end
end

wendland(r, h) = r < 2h ? 7 / (4π * h^2) * (1 - r / 2h)^4 * (2r / h + 1) : 0.0

"""
    kernel_surface(x, y, dx; level = 0.5)

Second definition, to check `bulk_surface`: the height at which the kernel sum of the particle volumes falls below
`level`, going up from the bed in every bin centre. `x`, `y` must hold the water and the wall particles, so that the
sum is 1 at the bed. DualSPHysics MeasureTool defines the elevation by the same sum.
"""
function kernel_surface(x, y, dx; level = 0.5)
    h, step = SMOOTHING * dx, dx / 4
    heights = 0.0:step:maximum(y)+2h
    order = sortperm(x)
    xs, ys = x[order], y[order]
    return map(bin_centres(dx)) do centre
        fraction = zeros(length(heights))
        for j in searchsortedfirst(xs, centre - 2h):searchsortedlast(xs, centre + 2h)
            for k in max(1, ceil(Int, (ys[j] - 2h) / step) + 1):min(length(heights), floor(Int, (ys[j] + 2h) / step) + 1)
                fraction[k] += dx^2 * wendland(hypot(xs[j] - centre, ys[j] - heights[k]), h)
            end
        end
        k = findfirst(<(level), fraction)
        k === nothing ? last(heights) : k == 1 ? 0.0 : heights[k-1] + step * (fraction[k-1] - level) / (fraction[k-1] - fraction[k])
    end
end

"Digitised outline `k` in metres. The files hold centimetres, x from the back wall of the lock and y from the bed."
function experiment(depth_mm, k; folder = joinpath(@__DIR__, "reference"))
    rows = [parse.(Float64, split(line)) for line in eachline(joinpath(folder, "d$(depth_mm)_$k")) if !isempty(strip(line))]
    return first.(rows) ./ 100, last.(rows) ./ 100
end

"""
    experiment_surface(depth_mm, k, dx)

The photograph measured like `bulk_surface`. The digitised points trace the outline of the water in order, and where
the wave overturns or encloses air the outline is multi-valued: it runs over the jet, back along its underside and
on along the layer below, and air pockets are separate closed loops. Consecutive points are joined by straight lines
(not across jumps of more than `STROKE`), and in every bin centre the lowest crossing is the top of the water that
is connected to the bed. Returns that height (NaN without a crossing) and whether the bin is multi-valued, which is
when the highest crossing lies more than `MULTI_VALUED` above the lowest.
"""
function experiment_surface(depth_mm, k, dx)
    x, y = experiment(depth_mm, k)
    centres = bin_centres(dx)
    lowest, highest = fill(NaN, length(centres)), fill(NaN, length(centres))
    for j in 1:length(x)-1
        hypot(x[j+1] - x[j], y[j+1] - y[j]) <= STROKE && x[j] != x[j+1] || continue
        for b in max(1, bin_index(min(x[j], x[j+1]), dx)):min(length(centres), bin_index(max(x[j], x[j+1]), dx) + 1)
            (x[j] - centres[b]) * (x[j+1] - centres[b]) <= 0 || continue
            height = y[j] + (y[j+1] - y[j]) * (centres[b] - x[j]) / (x[j+1] - x[j])
            (isnan(lowest[b]) || height < lowest[b]) && (lowest[b] = height)
            (isnan(highest[b]) || height > highest[b]) && (highest[b] = height)
        end
    end
    return lowest, highest .- lowest .> MULTI_VALUED
end

rms(values) = isempty(values) ? NaN : sqrt(sum(abs2, values) / length(values))

"""
    score(depth_mm, k, x, y, dx; gap = GAP)

Error of the water surface of one frame against photograph `k`, over the bins that the outline crosses. `x`, `y` are
the centres of the water particles. `rmse_single_mm` and `rmse_multi_mm` split the bins into those where the
photograph has one surface and those where it is multi-valued. Also returns the two profiles.
"""
function score(depth_mm, k, x, y, dx; gap = GAP)
    simulated = bulk_surface(x, y, dx; gap)
    measured, multi = experiment_surface(depth_mm, k, dx)
    keep = findall(!isnan, measured)
    difference = 1000 .* (simulated[keep] .- measured[keep])
    return (; bins = length(keep), rmse_mm = rms(difference), mae_mm = sum(abs, difference) / length(keep), bias_mm = sum(difference) / length(keep),
        bins_multi = count(multi[keep]), rmse_single_mm = rms(difference[.!multi[keep]]), rmse_multi_mm = rms(difference[multi[keep]])),
        (; x = bin_centres(dx), simulated, measured, multi)
end
