module ScatteringTransform

using Core: @__doc__
using ChainRules
using Wavelets, ContinuousWavelets
using Zygote, Flux, LinearAlgebra, AbstractFFTs
using FourierFilterFlux
using MonogenicFilterFlux
using Adapt
using Functors
using RecipesBase
using Base: tail
using ChainRulesCore
using Statistics
using Dates

import Adapt: adapt
import ChainRules: rrule
import Zygote: has_chain_rrule, rrule
import Wavelets: eltypes
import Flux: gpu, cpu


include("shared.jl")
export scatteringTransform, stFlux, depth
include("pathLocs.jl")
export pathLocs
include("scattered.jl")
export Scattered, ScatteredFull, ScatteredOut, nonZeroPaths, cat, addNextPath
include("pool.jl")
export RationPool, nPoolDims, outputsize, poolSize
include("transform.jl")
export gpu, cpu

@doc """
     scatteringTransform(inputSize, m=2, backend::UnionAll=stFlux; kwargs...)
 The constructor for the abstract type scatteringTransform, with the concrete type specified by `backend`.
 """
function scatteringTransform(inputSize, m=2, backend::UnionAll=stFlux; kwargs...)
    backend(inputSize, m; kwargs...)
end

include("utilities.jl")
export getWavelets, flatten, roll, importantCoords, batchOff, getParameters, getMeanFreq, getPeakFreq, computeLoc
export roll, wrap, flatten, reshapeInputs
include("adjoints.jl")

const _PLOT_FUNCTIONS = [
    :plotInputSignal1D, :plotZerothLayer1D, :plotFirstLayer1DSingleWavelet,
    :gifFirstLayer1D, :plotFirstLayer1DAll, :plotFirstLayer1D,
    :plotSecondLayer1DSpecificPath, :gifSecondLayer1DSubset,
    :plotSecondLayer1DFixAndVary, :plotSecondLayer1D, :plotThirdLayer1D, :jointPlot1D,
    :plotInputSignal2D, :plotZerothLayer2D, :plotFirstLayer2DSingleWavelet,
    :visualizeFirstLayer2D, :plotFirstLayer2D, :plotFirstLayer2DAll,
    :plotSecondLayer2DSingleWavelet, :visualizeSecondLayer2D, :plotSecondLayer2D,
    :plotSecondLayer2DAll,
]

for f in _PLOT_FUNCTIONS
    doc = "`$f` is implemented in the `ScatteringPlotsExt` extension; run `using Plots` to load it."
    @eval begin
        @doc $doc function $f(args...; kwargs...)
            error("no method of `" * $(string(f)) * "` for these arguments. " *
                  "If Plots.jl is not loaded, run `using Plots`.")
        end
        export $f
    end
end

end # end Module