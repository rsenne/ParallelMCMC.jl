using ParallelMCMC
using LogDensityProblems
using Documenter
using Documenter.Remotes: GitHub

DocMeta.setdocmeta!(ParallelMCMC, :DocTestSetup, :(using ParallelMCMC); recursive=true)

# The home page is generated from the README.md, so edit the README rather than src/index.md
function readme_to_index(readme, index)
    out = [
        "```@meta",
        "CurrentModule = ParallelMCMC",
        "EditURL = \"../../README.md\"",
        "```",
        "",
    ]
    in_code = false
    in_html = false
    skip = false
    for line in readlines(readme)
        # The sidebar already lists the pages in "Useful docs".
        if !in_code && startswith(line, "## ")
            skip = line == "## Useful docs"
        end
        skip && continue
        if startswith(line, "```")
            if in_html
                push!(out, "```")
                in_html = false
            end
            in_code = !in_code
            line == "```julia" && (line = "```@example index")
        elseif !in_code
            line = replace(
                line,
                r"https://juliabayes\.org/ParallelMCMC\.jl/dev/([\w-]+)/" => s"\1.md",
                r"\]\((?!https?://|#|docs/src/)([^)]+)\)" =>
                    s"](https://github.com/JuliaBayes/ParallelMCMC.jl/blob/main/\1)",
                "docs/src/" => "",
            )
            is_html = startswith(lstrip(line), "<")
            is_html && !in_html && push!(out, "```@raw html")
            !is_html && in_html && push!(out, "```")
            in_html = is_html
        end
        push!(out, line)
    end
    in_html && push!(out, "```")
    text = join(out, "\n") * "\n"
    # Rewrite only on change, so a live preview does not rebuild in a loop.
    (isfile(index) && read(index, String) == text) || write(index, text)
    return nothing
end
readme_to_index(
    joinpath(dirname(@__DIR__), "README.md"), joinpath(@__DIR__, "src", "index.md")
)

const pages = [
    "Home" => "index.md",
    "Getting started" => "10-getting-started.md",
    "Defining models" => "12-models.md",
    "GPU execution" => "15-gpu.md",
    "Troubleshooting" => "16-troubleshooting.md",
    "How the algorithm works" => "20-algorithms.md",
    "API reference" => "95-reference.md",
    "Contributing" => [
        "Contributor guide" => "90-contributing.md",
        "Developer guide" => "91-developer.md",
    ],
]

makedocs(;
    modules=[ParallelMCMC, Base.get_extension(ParallelMCMC, :LogDensityProblemsExt)],
    authors="Ryan Senne <rsenne@bu.edu>",
    repo=GitHub("JuliaBayes", "ParallelMCMC.jl"),
    sitename="ParallelMCMC.jl",
    checkdocs=:none,
    format=Documenter.HTML(;
        canonical="https://juliabayes.org/ParallelMCMC.jl",
        repolink="https://github.com/JuliaBayes/ParallelMCMC.jl",
        edit_link="main",
    ),
    pages=pages,
)

deploydocs(;
    repo="github.com/JuliaBayes/ParallelMCMC.jl", devbranch="main", push_preview=true
)
