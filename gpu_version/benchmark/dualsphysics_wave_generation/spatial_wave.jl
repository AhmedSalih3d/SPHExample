# Spatial diagnostics for the full, 25-period WaveGeneration benchmark.
using HDF5, LinearAlgebra, Printf, Statistics
include("GaugeSampling.jl")

function sample_array(path, stations)
    dp = 40 / 133
    h = 1.3 * sqrt(2.0) * dp
    levels = -6.0:0.01:5.99
    weights = zeros(length(levels))
    return h5open(path, "r") do file
        root = file["VTKHDF/Particles"]
        offsets = vec(read(root["Steps/PointOffsets"]))
        counts = vec(read(root["NumberOfPoints"]))
        times = vec(read(root["Steps/Values"]))
        length(times) == 1001 && all(counts .== 151083) &&
            maximum(abs, times .- (0:1000) .* 0.19) < 0.001 || error("Expected full wave benchmark output")
        points, types, densities = root["Points"], root["PointData/Type"], root["PointData/Density"]
        frames = [1; 601:2:999]
        heights = zeros(length(frames), length(stations))
        for (i, frame) in enumerate(frames)
            indices = (offsets[frame] + 1):(offsets[frame] + counts[frame])
            xyz, kind, rho = points[:, indices], types[indices], densities[indices]
            for (j, x) in enumerate(stations)
                heights[i, j] = gauge_height!(weights, levels, xyz, kind, rho, h, 1000dp^2, x, frame)
            end
        end
        return times[frames[2:end]], heights[2:end, :] .- heights[1:1, :]
    end
end

function fit_modes(x, z, wavenumbers)
    basis = cis.(-x .* transpose(wavenumbers))
    a = basis \ z
    return norm(basis * a - z), a
end

function spatial_report(path)
    # Interleave the fitting and check stations. The main gauge belongs to the fit.
    x = collect(-153.0:2.25:0.0)
    t, eta = sample_array(path, x)
    fit = 1:2:length(x)
    check = 10:2:length(x)
    omega = 2pi / 7.6
    k0 = 0.0701825146933463
    distance = 179.1638337704638
    phase = omega .* t .- k0 .* transpose(x .+ distance)
    target = 1.5 .* cos.(phase) .+ 0.081284883 .* cos.(2 .* phase)
    harmonic(y, n) = 2 .* (transpose(y) * cis.((-n * omega) .* t)) ./ length(t)
    first_mode, second_mode = harmonic(eta, 1), harmonic(eta, 2)
    k = argmin(q -> first(fit_modes(x[fit], first_mode[fit], [q, -q])), 0.068:0.000001:0.072)
    modes(q) = fit_modes(x[fit], second_mode[fit], [2k, -2k, q, -q])
    q = argmin(q -> first(modes(q)), 0.24:0.00001:0.31)
    residual, amplitudes = modes(q)
    @printf("%s\nk = %.6f, q = %.5f rad/m, bound and short amplitudes %.6f %.6f m, fit RMS %.6f m\n",
            path, k, q, abs(amplitudes[1]), abs(amplitudes[3]), residual / sqrt(length(fit)))
    # Use this estimate only on the delayed baseline. Assume a real transfer gain of two.
    correction = -amplitudes[3] * cis(q * distance + 2omega * 0.10466101848482032) / 2
    @printf("Delayed baseline estimate only: piston sine and cosine increments %.6f %.6f m\n",
            real(correction), imag(correction))
    rms(z) = sqrt(mean(abs2, z))
    @printf("30 check stations: elevation RMSE %.6f m, complex second-harmonic RMS error %.6f m\n",
            rms(eta[:, check] - target[:, check]), rms(second_mode[check] - harmonic(target, 2)[check]))
    @printf("Second harmonic amplitude range %.6f to %.6f m\n", extrema(abs.(second_mode[check]))...)
    return [rms(eta[:, j] - target[:, j]) for j in check]
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) && error("Pass one or more full WaveGeneration2D.vtkhdf paths")
    baseline = spatial_report(first(ARGS))
    for path in ARGS[2:end]
        errors = spatial_report(path)
        @printf("Lower elevation RMSE than first file at %d of %d check stations\n",
                count(errors .< baseline), length(errors))
    end
end
