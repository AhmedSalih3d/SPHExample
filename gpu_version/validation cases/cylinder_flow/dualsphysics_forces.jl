# Measure the DualSPHysics cylinder runs with the pair forces used for our own runs.
#
#     julia --project=gpu_version ".../dualsphysics_forces.jl" C:/DualSPHysics_v6.0 WORK_FOLDER 20:20 100:20    (reynolds:particles_per_diameter[:tank])
#
# ComputeForces evaluates the friction with the resting wall velocity, but the no-slip mDBC solver mirrors the velocity at the
# wall. Here the wall velocity is mirrored. Reads the last two thirds of each run and writes results/dualsphysics_forces.csv.
include(joinpath(@__DIR__, "CylinderFlow.jl"))

function dualsphysics_frame(path)
    lines = readlines(path)
    names = first.(split.(strip.(split(lines[4], ';')), ' '))
    index = [findfirst(==(name), names) for name in ("Pos.x", "Pos.z", "Vel.x", "Vel.z", "Rhop", "Press", "Type")]
    data = zeros(7, length(lines) - 4)
    for (k, line) in enumerate(@view lines[5:end])
        fields = split(line, ';')
        length(fields) >= maximum(index) || continue
        for (row, column) in enumerate(index)
            data[row, k] = parse(Float64, fields[column])
        end
    end
    return parse(Float64, first(split(lines[2], ';'))), data
end

function dualsphysics_forces(tools, folder, reynolds, n, tank)
    dx = D / n
    duration = reynolds < 47 ? 30 : 120
    c64 = SimulationConstants{Float64}(2; dx, ρ₀ = 1000.0, g = 0.0, c₀ = 15.0, CFL = 0.2)
    k64 = SPHKernelInstance{2, Float64}(WendlandC2(); h = 2dx)
    history, bins = NamedTuple[], range(D / 2, 6D; step = dx)
    total, count = zeros(length(bins)), zeros(length(bins))
    for k in round(Int, 2duration / 3):2duration
        run(pipeline(`$(joinpath(tools, "PartVTK_win64.exe")) -dirdata $(joinpath(folder, "data")) -savecsv $(joinpath(folder, "csv", "f"))
            -onlytype:all -vars:-all,+vel,+rhop,+press,+type -first:$k -last:$k`; stdout = devnull))
        path = joinpath(folder, "csv", "f_$(lpad(k, 4, '0')).csv")
        time, data = dualsphysics_frame(path)
        rm(path)
        data = data[:, findall(j -> D / 2 - 5dx < hypot(data[1, j], data[2, j]) < D / 2 + 8dx || (abs(data[2, j]) < dx && D / 2 < data[1, j] < 6D), axes(data, 2))]
        radius = hypot.(data[1, :], data[2, :])
        water = data[7, :] .== 3
        near = findall(<(D / 2 + 8dx), radius)
        types = [water[j] ? Int(Fluid) : Int(Moving) for j in near]
        force = square_drag_frame(time, data[1:2, near], data[3:4, near], data[5, near], data[6, near], types, [water[j] ? 3 : 1 for j in near],
            c64, k64, Laminar(ν₀ = D / reynolds), 1, SVector(D, D), dx, false, true; surface_offset = x -> 2 * (D / 2 / hypot(x...) - 1) * x, lift = true)
        push!(history, merge(map(-, force), (; time = time / D)))
        time / D > 2duration / 3 || continue
        for j in axes(data, 2)
            water[j] && abs(data[2, j]) < dx && D / 2 < data[1, j] < last(bins) || continue
            b = searchsortedlast(bins, data[1, j])
            total[b] += data[3, j]
            count[b] += 1
        end
    end
    filled = findall(>(0), count)
    profile = [(; x = (bins[b] + dx / 2) / D, u = total[b] / count[b]) for b in filled]
    CSV.write(joinpath(folder, "mirrored.csv"), history)
    return (; boundary = "mDBC no-slip", reynolds, n, tank, flow_measures(history, profile, duration, reynolds)...)
end

if abspath(PROGRAM_FILE) == @__FILE__
    rows = [dualsphysics_forces(joinpath(ARGS[1], "bin", "windows"), joinpath(ARGS[2], "Re$(re)_n$(n)" * (tank == 1 ? "" : "_tank$(tank)")), re, n, tank)
        for (re, n, tank) in (parse.(Int, split(a * ":1", ':')) for a in ARGS[3:end])]
    foreach(println, rows)
    path = joinpath(@__DIR__, "results", "dualsphysics_forces.csv")
    CSV.write(path, rows; append = isfile(path))
end
