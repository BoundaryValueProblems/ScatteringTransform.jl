module ScatteringPlotsExt

using ScatteringTransform
using Plots
using FFTW: rfft, irfft, fft, ifft
using LinearAlgebra: norm

import ScatteringTransform: plotInputSignal1D, plotZerothLayer1D,
    plotFirstLayer1DSingleWavelet, gifFirstLayer1D, plotFirstLayer1DAll, plotFirstLayer1D,
    plotSecondLayer1DSpecificPath, gifSecondLayer1DSubset, plotSecondLayer1DFixAndVary,
    plotSecondLayer1D, plotThirdLayer1D, jointPlot1D,
    plotInputSignal2D, plotZerothLayer2D, plotFirstLayer2DSingleWavelet,
    visualizeFirstLayer2D, plotFirstLayer2D, plotFirstLayer2DAll,
    plotSecondLayer2DSingleWavelet, visualizeSecondLayer2D, plotSecondLayer2D,
    plotSecondLayer2DAll

include(joinpath(@__DIR__, "..", "src", "scatteringplots.jl"))

end