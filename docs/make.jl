ENV["PLOTS_TEST"] = "true"
ENV["GKSwstype"] = "100"
ENV["LINES"] = "9"
ENV["COLUMNS"] = "60"
using Documenter, ScatteringTransform, Plots
mkpath(joinpath(@__DIR__, "src", "figures"))
const ScatteringPlotsExt = Base.get_extension(ScatteringTransform, :ScatteringPlotsExt)

makedocs(
    sitename = "ScatteringTransform.jl",
    format = Documenter.HTML(),
    modules = [ScatteringTransform, ScatteringPlotsExt],
    authors="David Weber, Naoki Saito, Jared White",
    clean=true,
    checkdocs = :exports,
    # This ignores the ContinuousWavelets warnings during doctests
    doctestfilters = [
        r"┌ Warning:.*\n│.*\n└ @ ContinuousWavelets.*\n?"s,
        r"(?<=\d\.\d{3})\d+",
    ],
    pages = Any[
         "Home" => "index.md",
         "Scattering Transform" => Any[
            "scatteringTransform type" => "struct.md",
            "ScatteredOut type" => "out.md",
            "Subsampling Operators" => "subsampling.md",
            "Path Operations" => "pathLocs.md",
            "Utilities" => "utils.md",
            "Plotting Utilities" => "plots.md",
        ],
    ], # <--- This bracket closes the 'pages' list!
    
    warnonly = [:cross_references, :missing_docs], # <--- Now this is a separate argument
)

deploydocs(;
    repo = "github.com/BoundaryValueProblems/ScatteringTransform.jl.git",
    devbranch = "master",
    push_preview = true,
)
