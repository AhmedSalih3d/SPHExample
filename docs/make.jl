using Documenter
using SPHExample
using SPHExampleGPU

const REPO_ROOT = normpath(joinpath(@__DIR__, ".."))
const GPU_DOCS_DIR = joinpath(REPO_ROOT, "gpu_version", "docs")
const HAND_SRC_DIR = joinpath(@__DIR__, "src")
const DOCS_BRANCH = get(ENV, "DOCUMENTER_DEVBRANCH", "main")
const GITHUB_BLOB_BASE = "https://github.com/AhmedSalihNOV/SPHExample/blob/$(DOCS_BRANCH)/gpu_version/"
const GITHUB_TREE_BASE = "https://github.com/AhmedSalihNOV/SPHExample/tree/$(DOCS_BRANCH)/gpu_version/"

"""
    convert_gfm_math(line)

Convert GitHub-Flavored Markdown inline `\$...\$` math outside inline code spans
into Documenter's ```` ``...`` ```` math syntax.
"""
function convert_inline_math(line::AbstractString)
    # Split on backtick code spans so we never rewrite `$` inside `code`.
    parts = split(line, '`')
    for idx in 1:2:length(parts)
        parts[idx] = replace(parts[idx], r"(?<!\\)\$([^\$\n]+?)(?<!\\)\$" => s"``\1``")
    end
    return join(parts, '`')
end

"""
    transform_gpu_markdown(content)

Adapt a markdown document from `gpu_version/docs/` for Documenter.jl:
- Rewrites relative `../...` links to GitHub blob URLs under `gpu_version/`.
- Converts `\$...\$` and `\$\$...\$\$` math (outside fenced code blocks) to
  Documenter's native math syntax.
"""
function transform_gpu_markdown(content::AbstractString)
    # Rewrite relative angle-bracket links with spaces (e.g., <../validation cases/...>)
    content = replace(content, r"\]\(<\.\./([^>]+)>\)" => s -> begin
        target = match(r"\]\(<\.\./([^>]+)>\)", s).captures[1]
        "](" * GITHUB_BLOB_BASE * replace(target, " " => "%20") * ")"
    end)
    # Rewrite relative links targeting files outside gpu_version/docs/ (e.g., ../src/..., ../example/..., ../README.md)
    content = replace(content, r"\]\(\.\./([^)\s]+)\)" => s -> begin
        target = match(r"\]\(\.\./([^)\s]+)\)", s).captures[1]
        "](" * GITHUB_BLOB_BASE * target * ")"
    end)
    # Rewrite directory links under ./images/ to GitHub tree URLs
    content = replace(content, "](./images/salih_bc_validation)" => "](" * GITHUB_TREE_BASE * "docs/images/salih_bc_validation)")

    out = String[]
    in_fence = false
    in_display_math = false
    for raw_line in split(content, '\n')
        line = replace(raw_line, '\r' => "")
        stripped = lstrip(line)

        if startswith(stripped, "```")
            in_fence = !in_fence
            push!(out, line)
            continue
        end

        if in_fence
            push!(out, line)
            continue
        end

        # Ensure a blank line precedes pipe tables when immediately following text (e.g., inside list items)
        if startswith(stripped, "|") && !isempty(out)
            prev = strip(out[end])
            if !isempty(prev) && !startswith(prev, "|")
                push!(out, "")
            end
        end

        # Single-line display math: `  $$ ... $$`
        m_single = match(r"^(\s*)\$\$(.+?)\$\$\s*$", line)
        if m_single !== nothing && !in_display_math
            indent = m_single.captures[1]
            expr = strip(m_single.captures[2])
            push!(out, indent * "```math")
            push!(out, indent * expr)
            push!(out, indent * "```")
            continue
        end

        # Multi-line display math delimiter `$$`
        if strip(line) == "\$\$"
            indent = line[1:(length(line) - length(stripped))]
            if !in_display_math
                in_display_math = true
                push!(out, indent * "```math")
            else
                in_display_math = false
                push!(out, indent * "```")
            end
            continue
        end

        if in_display_math
            push!(out, line)
        else
            push!(out, convert_inline_math(line))
        end
    end

    return join(out, '\n')
end

function sync_dir!(src::AbstractString, dst::AbstractString)
    for (root, _, files) in walkdir(src)
        rel = relpath(root, src)
        dst_dir = rel == "." ? dst : joinpath(dst, rel)
        mkpath(dst_dir)
        for file in files
            src_file = joinpath(root, file)
            dst_file = joinpath(dst_dir, file)
            cp(src_file, dst_file; force = true)
        end
    end
end

"""
    stage_docs_source!(work_src)

Assemble the complete Documenter source tree inside `work_src` by copying
hand-authored pages from `docs/src/` and staging technical writeups and figures
from `gpu_version/docs/` into `work_src/generated/`. This keeps
`gpu_version/docs/` as the single source of truth without polluting `docs/src/`.
"""
function stage_docs_source!(work_src::AbstractString)
    for entry in readdir(HAND_SRC_DIR)
        entry == "generated" && continue
        src_entry = joinpath(HAND_SRC_DIR, entry)
        dst_entry = joinpath(work_src, entry)
        if isdir(src_entry)
            sync_dir!(src_entry, dst_entry)
        else
            cp(src_entry, dst_entry; force = true)
        end
    end

    staged_gpu = joinpath(work_src, "generated")
    mkpath(staged_gpu)

    # Copy image assets and interactive/SVG diagrams
    src_images = joinpath(GPU_DOCS_DIR, "images")
    if isdir(src_images)
        sync_dir!(src_images, joinpath(staged_gpu, "images"))
    end
    for asset in ("StillWedgeGPUFlow.svg", "StillWedgeGPUCodeTrace.html")
        src_asset = joinpath(GPU_DOCS_DIR, asset)
        if isfile(src_asset)
            cp(src_asset, joinpath(staged_gpu, asset); force = true)
        end
    end

    # Stage and transform markdown documents
    for entry in readdir(GPU_DOCS_DIR)
        endswith(entry, ".md") || continue
        src_path = joinpath(GPU_DOCS_DIR, entry)
        dst_path = joinpath(staged_gpu, entry)
        write(dst_path, transform_gpu_markdown(read(src_path, String)))
    end
end

DocMeta.setdocmeta!(SPHExample, :DocTestSetup, :(using SPHExample); recursive = true)
DocMeta.setdocmeta!(SPHExampleGPU, :DocTestSetup, :(using SPHExampleGPU); recursive = true)

mktempdir(@__DIR__; prefix = ".staged_") do work_src
    stage_docs_source!(work_src)

    makedocs(;
        sitename = "SPHExample.jl",
        authors = "Ahmed Salih and contributors",
        repo = Documenter.Remotes.GitHub("AhmedSalihNOV", "SPHExample"),
        root = @__DIR__,
        source = work_src,
        build = get(ENV, "DOCUMENTER_BUILD_DIR", joinpath(@__DIR__, "build")),
        modules = [SPHExample, SPHExampleGPU],
        doctest = false,
        checkdocs = :none,
        warnonly = [:missing_docs, :cross_references],
        format = Documenter.HTML(;
            prettyurls = get(ENV, "CI", nothing) == "true",
            canonical = "https://AhmedSalihNOV.github.io/SPHExample",
            edit_link = nothing,
            assets = ["assets/custom.css"],
            collapselevel = 1,
            size_threshold = nothing,
            size_threshold_warn = nothing,
            search_size_threshold_warn = nothing,
        ),
        pages = [
            "Home" => "index.md",
            "Getting Started" => "getting_started.md",
            "Physics & Solvers" => "physics_and_solvers.md",
            "Physics & BC Studies" => [
                "SalihBC + ConservativePressure Atlas" => "generated/salih_bc_validation.md",
                "Floating-Body Roll Resonance" => "generated/floating_roll_resonance.md",
            ],
            "GPU Guides & Architecture" => [
                "Dual-GPU Simulation" => "generated/dual_gpu_simulation.md",
                "GPU Performance Roadmap" => "generated/gpu_performance_roadmap.md",
                "StillWedge GPU Walkthrough" => "generated/StillWedgeGPUWalkthrough.md",
                "GPU Function Index" => "generated/StillWedgeGPUFunctionIndex.md",
            ],
            "Validation Studies" => [
                "Boat" => "generated/boat_validation.md",
                "Current Wheel & Pulley" => "generated/current_wheel_validation.md",
                "Dam-Break Solids" => "generated/dam_break_cubes_validation.md",
                "Demolisher" => "generated/demolisher_validation.md",
                "External Velocity" => "generated/external_velocity_validation.md",
                "Flexible Gate" => "generated/flexible_gate_validation.md",
                "OWSC" => "generated/owsc_validation.md",
                "Pelamis" => "generated/pelamis_validation.md",
                "Pendulum" => "generated/pendulum_validation.md",
                "Point Absorber" => "generated/point_absorber_validation.md",
                "Water Mill" => "generated/water_mill_validation.md",
                "ZipLine" => "generated/zipline_validation.md",
            ],
            "API Reference" => [
                "CPU (SPHExample)" => "api/cpu.md",
                "GPU (SPHExampleGPU)" => "api/gpu.md",
            ],
        ],
    )
end

deploydocs(;
    repo = "github.com/AhmedSalihNOV/SPHExample.git",
    devbranch = DOCS_BRANCH,
    push_preview = true,
)
