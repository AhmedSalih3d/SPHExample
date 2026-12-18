# Specialize the particle loop on the concrete arrays returned by HDF5.
function gauge_height!(weights, levels, points, types, densities, h, mass, gauge_x, frame)
    fill!(weights, 0)
    for i in eachindex(types)
        types[i] == 1 || continue
        x, z = points[1, i] - gauge_x, points[2, i]
        abs(x) < 2h && abs(z) < 6 + 2h || continue
        factor = mass / densities[i] * 7 / (4pi * h^2)
        for j in searchsortedfirst(levels, z - 2h):searchsortedlast(levels, z + 2h)
            q = hypot(x, z - levels[j]) / h
            q < 2 && (weights[j] += factor * (1 - q/2)^4 * (1 + 2q))
        end
    end
    j = findlast(>=(0.4), weights)
    (isnothing(j) || j == length(levels)) && error("Gauge at x=$gauge_x outside range at frame $frame")
    return levels[j] + step(levels) * (weights[j] - 0.4) / (weights[j] - weights[j+1])
end
