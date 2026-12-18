# =============================== 1D Input Signal ===============================

"""
    plotInputSignal1D(f; title="Input Signal", saveTo=nothing, index=1)
Function that plots the input signal at a specified example index. 
"""
function plotInputSignal1D(f; title="Input Signal", saveTo=nothing, index=1)
    plt = plot(f[:,1,index], title=title, legend=false, xlim=(0, length(f[:, 1, index])+1), color=:blue, margin=5Plots.mm, size=(720,480))
    if !isnothing(saveTo)
        mkpath(dirname(saveTo))
        savefig(plt, saveTo)
    end
    return plt
end

"""
    plotZerothLayer1D(sf; title="Zeroth Layer", saveTo=nothing, index=1)
Function that plots the zeroth layer of the scattering transform at a specified example index. 
"""
function plotZerothLayer1D(sf; title="Zeroth Layer", saveTo=nothing, index=1)
    plt = plot(sf[0][:, 1, index], title=title, legend=false, xlim=(0, length(sf[0][:, 1, index])+1), color=:blue, margin=5Plots.mm, size=(720,480))
    if !isnothing(saveTo)
        mkpath(dirname(saveTo))
        savefig(plt, saveTo)
    end
    return plt
end


# =============================== First layer ================================

"""
    plotFirstLayer1DSingleWavelet(j, stOut, inputSig; title="First Layer", saveTo=nothing, index=1)
The variable `j` specifies which wavelet results to plot from the first layer, `index` specifies which example in the batch to plot, 
`stOut` is the `ScatteredOut` object containing the scattering transform results, and `inputSig` is the input signal. 
It also includes heatmaps of the gradient wavelet in both the spatial and frequency domains. 
"""
function plotFirstLayer1DSingleWavelet(j, stOut, inputSig; title="First Layer", saveTo=nothing, index=1)
    space = plot(stOut[1][:, j, index], xlim=(0, length(stOut[1][:, j, index])+1), legend=false, 
        color=:red, title="$title - Gradient Wavelet $j - Varying Location")
    org = plot(inputSig[:,:,index], legend=false, color=:red, title="Input Signal", xlim=(0, length(inputSig[:,:,index])+1))
    ∇h = heatmap(stOut[1][:, j, index]', xlabel="space", 
        yticks=false, ylabel="", title="First Layer gradient - Wavelet j=$j")
    ∇̂h = heatmap(log.(abs.(rfft(stOut[1][:, j, index], 1)) .^ 2)', xlabel="frequency", 
        yticks=false, ylabel="", title="Log-power Frequency Domain - Wavelet j=$j")
    l = Plots.@layout [a; b{0.1h}; [b c]]
    plt = plot(space, org, ∇h, ∇̂h, layout=l, size=(1280, 720), margin=5Plots.mm)
    if !isnothing(saveTo)
        mkpath(dirname(saveTo))
        savefig(plt, saveTo)
    end
    return plt
end

"""
    gifFirstLayer1D(stOut, inputSig; fps=2, title="First Layer", saveTo=nothing, index=1)
Function to create a GIF visualizing all wavelets in the first layer across space for each example in the batch. 
The variable `stOut` is the `ScatteredOut` object containing the scattering transform results, `index` specifies which example in the batch to plot, 
`inputSig` is the input signal, `saveTo` specifies the file path to save the GIF, and `fps` sets the frames per second for the GIF animation. 
If `saveTo` is provided, the GIF is saved to that file path. The default `fps` is set to 2 frames per second. 
"""
function gifFirstLayer1D(stOut, inputSig; fps=2, title="First Layer", saveTo=nothing, index=1)
    anim = Animation()
    for j = 1:size(stOut[1])[end-1]
        plotFirstLayer1DSingleWavelet(j, stOut, inputSig; index=index)
        frame(anim)
    end
    filepath = isnothing(saveTo) ? "tmp.gif" : saveTo
    mkpath(dirname(filepath))
    return gif(anim, filepath, fps=fps)
end

"""
    plotFirstLayer1DAll(stOut, inputSig; title="First Layer", saveTo=nothing, index=1, cline=:darkrainbow)
Function that plots all first layer gradient wavelets for a specific example signal `index` across space, along with the input signal. 
It also includes heatmaps of the gradient wavelets in both the spatial and frequency domains. 
The variable `index` specifies which example in the batch to plot, `stOut` is the `ScatteredOut` object 
containing the scattering transform results, `inputSig` is the input signal, and `saveTo` is the file path to save the plot.
"""
function plotFirstLayer1DAll(stOut, inputSig; title="First Layer", saveTo=nothing, index=1, cline=:darkrainbow)
    space = plot(stOut[1][:, :, index], line_z=(1:size(stOut[1], 2))', xlim=(0, length(stOut[1][:, 1, index])+1), 
        legend=false, colorbar=true, color=cline, title="$title Gradient Wavelets")
    org = plot(inputSig[:,:,index], legend=false, color=:red, title="Input Signal", xlim=(0, length(inputSig[:,:,index])+1))
    ∇h = heatmap(stOut[1][:, 1:end, index]', xlabel="space",
        ylabel="wavelet index", title="First Layer gradients")
    ∇̂h = heatmap(log.(abs.(rfft(stOut[1][:, 1:end, index], 1)) .^ 2)', xlabel="frequency",
        ylabel="wavelet index", title="Log-power Frequency Domain")
    l = Plots.@layout [a; b{0.1h}; [b c]]
    plt = plot(space, org, ∇h, ∇̂h, layout=l, size=(1280, 720), margin=5Plots.mm)
    if !isnothing(saveTo)
        mkpath(dirname(saveTo))
        savefig(plt, saveTo)
    end
    return plt
end

"""
    plotFirstLayer1D(stw, St; title="First Layer", saveTo=nothing, index=1)
Function that creates a heatmap of the first layer scattering transform results at a specified example index. 
The variable `stw` is the scattered output, `St` is the scattering transform object, `saveTo` is the file 
path to save the plot, and `index` specifies which example in the batch to plot.
"""
function plotFirstLayer1D(stw, St; title="First Layer", saveTo=nothing, index=1)
    f1, f2, f3 = getMeanFreq(St) # the mean frequencies for the wavelets in each layer. 
    plt = heatmap(1:size(stw[1], 1), f1[1:end-1], stw[1][:, :, index]', 
            xlabel="time index", ylabel="Frequency (Hz)", margin=5Plots.mm,
            color=:viridis, title="$title", size=(1280, 720))
    if !isnothing(saveTo)
        mkpath(dirname(saveTo))
        savefig(plt, saveTo)
    end
    return plt
end


# =============================== Second layer ===============================

meanWave(wave) = sum(real.(range(0, stop=1, length=size(wave, 1)) .* wave), dims=1) ./ sum(real.(wave), dims=1)

"""
    plotSecondLayer1DSpecificPath(stw, St, firstLayerWaveletIndex, secondLayerWaveletIndex, inputSig; saveTo=nothing, index=1)
`stw` is the scattered output, `St` is the scattering transform object, `firstLayerWaveletIndex` and `secondLayerWaveletIndex` specify the path to plot, `inputSig` is the input signal, and `index` specifies 
which example in the batch to plot. This function creates a plot showing the input signal and the scattering result for the specified path. It also displays the mean frequencies associated with the 
selected wavelets. Finally, it displays the log-power norm of the second layer signal for the specified path. This value is used elsewhere to create heatmaps of the second layer scattering results. 
"""
function plotSecondLayer1DSpecificPath(stw, St, firstLayerWaveletIndex, secondLayerWaveletIndex, inputSig; saveTo=nothing, index=1)
    # Plot of input signal. 
    org = plot(inputSig[:,:,index], legend=false, color=:red, title="Input Signal", xlabel="time (samples)", ylabel="amplitude", xlims=(0, length(inputSig[:,:,index])+1))
    f1, f2, f3 = getMeanFreq(St)
    
    # Plot the signal for a specific path. 
    signalLayer1Freq = f1[firstLayerWaveletIndex]; signalLayer2Freq = f2[secondLayerWaveletIndex]
    plotsTitle = "Path: First Layer - wavelet $firstLayerWaveletIndex, Second Layer - wavelet $secondLayerWaveletIndex\n" *
                "First Layer Freq = $(round(signalLayer1Freq, sigdigits=3)) Hz | " * 
                "Second Layer Freq = $(round(signalLayer2Freq, sigdigits=3)) Hz"
    titlePlot = plot(title=plotsTitle, grid=false, showaxis=false, xticks=nothing, yticks=nothing, bottom_margin=-5Plots.px, titlefontsize=11)
    
    path_spatial = stw[2][:, secondLayerWaveletIndex, firstLayerWaveletIndex, index]
    ∇h = plot(path_spatial, xlabel="time (samples)", ylabel="amplitude", title="Second Layer Plot", legend=false, linewidth=1.5, frame=:box, fill=0, fillalpha=0.5, 
              xlims=(0, length(path_spatial)), ylims=(0, maximum(path_spatial)*1.01))

    secondLayerNorm = log10.(norm(stw[2][:, secondLayerWaveletIndex, firstLayerWaveletIndex, index]))
    normPlot = plot(title="Second Layer Signal norm (log-power) = $(round(secondLayerNorm, sigdigits=4))",
                    grid=false, showaxis=false, xticks=nothing, yticks=nothing, titlefontsize=11, framestyle=:none)
    l = Plots.@layout [a{0.4h}; title{0.05h}; c; d{0.05h}]
    plt = plot(org, titlePlot, ∇h, normPlot, layout=l, margin=4Plots.mm, size=(1080,720))
    if !isnothing(saveTo)
        mkpath(dirname(saveTo))
        savefig(plt, saveTo)
    end
    return plt
end

"""
    gifSecondLayer1DSubset(stw, St, firstLayerWavelets, secondLayerWavelets, inputSig; fps=2, saveTo=nothing, index=1)
Create a GIF visualizing the second layer scattering results for specified subsets of wavelets from the first and second layers. The variables `firstLayerWavelets` and `secondLayerWavelets` are arrays 
containing the indices of the wavelets to be visualized from the first and second layers, respectively. For example, to visualize all the wavelets from the first layer with respect to a specific 
wavelet from the second layer, you can set `firstLayerWavelets = 1:size(stw[1], 2)` and `secondLayerWavelets = k`, where `k` is the index of the desired second layer wavelet. Once again, the `index` 
parameter specifies which example in the batch to plot. It defaults to the first example in the batch. If `saveTo` is not provided, the GIF is saved to "tmp.gif".
"""
function gifSecondLayer1DSubset(stw, St, firstLayerWavelets, secondLayerWavelets, inputSig; fps=2, saveTo=nothing, index=1)
    anim = Animation()
    for j in firstLayerWavelets, k in secondLayerWavelets
        plt = plotSecondLayer1DSpecificPath(stw, St, j, k, inputSig; saveTo=nothing, index=index)
        frame(anim, plt)
    end
    filepath = isnothing(saveTo) ? "tmp.gif" : saveTo
    mkpath(dirname(filepath))
    return gif(anim, filepath, fps=fps)
end

"""
    plotSecondLayer1DFixAndVary(stw, St, firstLayerWavelets, secondLayerWavelets; fps=2, saveTo=nothing, index=1)
Create a GIF visualizing slices of the second layer scattering results by fixing one layer's wavelet and varying the other layer's wavelet. 
The variables `firstLayerWavelets` and `secondLayerWavelets` are arrays containing the indices of the wavelets to be visualized from the first and second layers, respectively. 
If `firstLayerWavelets` contains only one index, the function fixes that wavelet and varies the second layer wavelets, and vice versa.
If `saveTo` is not provided, the GIF is saved to "tmp.gif".
"""
function plotSecondLayer1DFixAndVary(stw, St, firstLayerWavelets, secondLayerWavelets; fps=2, saveTo=nothing, index=1)
    f1, f2, f3 = getMeanFreq(St)
    anim = Animation()

    if length(firstLayerWavelets) == 1
        # Fixed first layer, vary second layer. 
        fixedFirstIdx = firstLayerWavelets[1]
        for jj in secondLayerWavelets
            if jj > size(stw[2], 2)
                continue
            end
            toPlot = stw[2][:, jj, :, index]
            plt = heatmap(1:size(toPlot, 1), f1[1:end-1], toPlot', title="Second Layer Wavelet $jj, Frequency=$(round(f2[jj], sigdigits=4))Hz", 
                    xlabel="time (samples)", ylabel="First Layer Frequency (Hz)", c=cgrad(:viridis, scale=:exp), margin=5Plots.mm, size=(1080,720))
            frame(anim, plt)
        end
    else
        # Fixed second layer, vary first layer.
        for jj in firstLayerWavelets
            if jj > size(stw[2], 3)
                continue
            end
            toPlot = stw[2][:, :, jj, index]
            plt = heatmap(1:size(toPlot, 1), f2[1:end-1], toPlot', title="First Layer Wavelet $jj, Frequency=$(round(f1[jj], sigdigits=4))Hz", 
                    xlabel="time (samples)", ylabel="Second Layer Frequency (Hz)", c=cgrad(:viridis, scale=:exp), margin=5Plots.mm, size=(1080,720))
            frame(anim, plt)
        end
    end
    filepath = isnothing(saveTo) ? "tmp.gif" : saveTo
    mkpath(dirname(filepath))
    return gif(anim, filepath, fps=fps)
end

"""
    plotSecondLayer1D(stw::ScatteredOut, St; saveTo=nothing, index=1, kwargs...)

Select batch member `index` from a `ScatteredOut` and forward to the array method below,
which does the plotting and documents every keyword.
"""
function plotSecondLayer1D(stw::ScatteredOut, St; saveTo=nothing, index=1, kwargs...)
    secondLayerRes = stw[2]
    if ndims(secondLayerRes) > 3
        return plotSecondLayer1D(secondLayerRes[:, :, :, index], St; saveTo=saveTo, kwargs...)
    else
        return plotSecondLayer1D(secondLayerRes, St; saveTo=saveTo, kwargs...)
    end
end

"""
    plotSecondLayer1D(stw, St; saveTo=nothing, title="Second Layer results", logPower=true,
                      minLog=NaN, logDecades=NaN, transp=true, kwargs...)

Heatmap of the second layer over `(λ1, λ2)`, with each cell's time series inset over it.

`transp=true` (the default) puts layer-2 frequency on the x-axis and layer-1 on the y-axis;
`transp=false` swaps them. `toHeat` defaults to the per-path norm and may be supplied
directly. `threshold` suppresses insets whose maximum falls below it.

Log scaling, one of two floors at most:

  - `minLog` clamps `log10(toHeat)` at an absolute value.
  - `logDecades` clamps *relative* to the maximum, at `max/10^logDecades`. Preferable
    when the transform was built with `normalize = false`, since coefficients then sit at
    their natural magnitude and span many decades, so any fixed `minLog` is either below
    all the data or swallows all of it. `logDecades = 6` is a 120 dB window.
"""
function plotSecondLayer1D(stw, St; saveTo=nothing, title="Second Layer results", xVals=-1, yVals=-1, logPower=true, toHeat=nothing, c=cgrad(:viridis, [0, 0.9]), threshold=0, freqsigdigits=3, linePalette=:greys, minLog=NaN, logDecades=NaN, subClims=(Inf, -Inf), δt=1000, firstFreqSpacing=nothing, secondFreqSpacing=nothing, transp=true, labelRot=30, xlabel=nothing, ylabel=nothing, frameTypes=:box, miniFillAlpha=0.5, kwargs...)
    isnan(minLog) || isnan(logDecades) ||
        error("set at most one of minLog (absolute floor) and logDecades (relative floor)")
    n, m = size(stw)[2:3]
    freqs = getMeanFreq(St, δt)
    freqs = map(x -> round.(x, sigdigits=freqsigdigits), freqs)[1:2]
    gr(size=2.5 .* (280, 180))
    if !(typeof(c) <: PlotUtils.ContinuousColorGradient)
        c = cgrad(c)
    end
    if toHeat == nothing
        toHeat = [norm(stw[:, i, j, 1]) for i = 1:n, j = 1:m]
    end
    if firstFreqSpacing == nothing
        firstFreqSpacing = 1:m
    end
    if secondFreqSpacing == nothing
        secondFreqSpacing = 1:n
    end
    # transp means transpose so that the second layer frequency is along the x-axis. 
    if transp
        xTicksFreq = (secondFreqSpacing, freqs[2][secondFreqSpacing])
        yTicksFreq = (firstFreqSpacing, freqs[1][firstFreqSpacing])
        freqs = reverse(freqs)
        nTmp = n
        n = m
        m = nTmp
        toHeat = toHeat'
        xInd = 2
        yInd = 1
        stw = permutedims(stw, (1, 3, 2, (4:ndims(stw))...))
    else
        xTicksFreq = (firstFreqSpacing, freqs[1][firstFreqSpacing])
        yTicksFreq = (secondFreqSpacing, freqs[2][secondFreqSpacing])
        (1:m, freqs[1])
        xInd = 1
        yInd = 2
    end
    if xVals == -1 && title == ""
        xVals = (0.0105, 0.882)
    elseif xVals == -1
        xVals = (0.002, 0.880)
    end
    Δx = xVals[2] - xVals[1]
    xrange = range(xVals[1] + Δx / m - Δx / (m + 3),
        stop=xVals[2] - 2 * Δx / (m + 3) + Δx / m, length=m)
    if yVals == -1
        yVals = (0.0, 0.995)
    end
    Δy = yVals[2] - yVals[1]
    yrange = range(yVals[1] + Δy / n - Δy / (n + 3), stop=yVals[2] - 2 * Δy / (n + 3) + Δy / n, length=n)
    if logPower
        # Relative floor applied before the log, so it tracks the data's own scale.
        if !isnan(logDecades)
            top = maximum(toHeat)
            top > 0 && (toHeat = max.(toHeat, top * 10.0^(-logDecades)))
        end
        toHeat = log10.(toHeat)
        if !isnan(minLog)
            toHeat = max.(minLog, toHeat)
        end
    end
    bottom = min(minimum(toHeat), subClims[1])
    top = max(subClims[2], maximum(toHeat))
    totalRange = top - bottom
    # Substitute given x and y labels, if needed. 
    if isnothing(xlabel)
        xlabel = "Layer $(xInd) frequency (Hz)"
    end
    if isnothing(ylabel)
        ylabel = "Layer $(yInd) frequency (Hz)"
    end

    if title == ""
        plt = heatmap(toHeat; yticks=yTicksFreq, xticks=xTicksFreq, tick_direction=:out, rotation=labelRot,
            xlabel=xlabel, ylabel=ylabel, left_margin=5Plots.mm, bottom_margin=3Plots.mm, c=c, clims=(bottom, top), size=(1280,1080), kwargs...)
    else
        plt = heatmap(toHeat; yticks=yTicksFreq, xticks=xTicksFreq, tick_direction=:out, rotation=labelRot,
            title=title, xlabel=xlabel, ylabel=ylabel, left_margin=5Plots.mm, bottom_margin=3Plots.mm, c=c, clims=(bottom, top), size=(1280,1080), kwargs...)
    end
    nPlot = 2
    for i in 1:n, j in 1:m
        if maximum(abs.(stw[:, i, j, :])) > threshold
            plt = plot!(stw[:, i, j, :], legend=false, subplot=nPlot,
                bg_inside=c[(toHeat[i, j]-bottom)/totalRange],
                ticks=nothing, palette=linePalette, frame=frameTypes,
                inset=(1, bbox(xrange[j], yrange[i], Δx / (m + 10),
                    Δy / (n + 10), :bottom, :left)), fill=0, fillalpha=miniFillAlpha)
            nPlot += 1
        end
    end
    if !isnothing(saveTo)
        mkpath(dirname(saveTo))
        savefig(plt, saveTo)
    end
    return plt
end

"""
    jointPlot1D(thingToPlot, thingName, cSymbol, St, inputSig; saveTo=nothing, sharedColorScaling=:exp, targetExample=1, δt=1000, freqigdigits=3, sharedColorbar=false, allPositive=false, logPower=false)
Create a joint plot visualizing the zeroth, first, and second layer scattering results for a specified example. The variable `thingToPlot` is a tuple containing the scattering results for the 
zeroth, first, and second layers, `thingName` is the title for the plot, `cSymbol` specifies the color gradient to use, and `St` is the scattering transform object. The function allows for 
various customization options, including shared color scaling, target example selection, frequency digit rounding, and additional plotting options. In this implementation, `targetExample` is the 
same as `index` in other functions, specifying which example in the batch to plot. Finally, `inputSig` is the input signal to be displayed alongside the scattering results.
"""
function jointPlot1D(thingToPlot, thingName, cSymbol, St, inputSig; saveTo=nothing, sharedColorScaling=:exp, targetExample=1, δt=1000, freqigdigits=3, sharedColorbar=false, allPositive=false, logPower=false, kwargs...)
    if sharedColorbar
        clims = (min(minimum.(thingToPlot)...), max(maximum.(thingToPlot)...))
        climszero = clims
        climsfirst = clims
        climssecond = clims
        toHeat = [norm(thingToPlot[2][:, i, j, targetExample], Inf) for i = 1:size(thingToPlot[2], 2), j = 1:size(thingToPlot[2], 3)]
    else
        climszero = (min(minimum.(thingToPlot[0])...), max(maximum.(thingToPlot[0])...))
        climsfirst = (min(minimum.(thingToPlot[1])...), max(maximum.(thingToPlot[1])...))
        climssecond = (min(minimum.(thingToPlot[2])...), max(maximum.(thingToPlot[2])...))
        toHeat = [norm(thingToPlot[2][:, i, j, targetExample], Inf) for i = 1:size(thingToPlot[2], 2), j = 1:size(thingToPlot[2], 3)]
    end
    firstLay = thingToPlot[1][:, :, targetExample]'
    zeroLay = thingToPlot[0][:, :, targetExample]'
    toHeat[toHeat.==0] .= -Inf    # we would like zeroes to not actually render
    firstLay[firstLay.==0] .= -Inf # for either layer

    # adjust the other parts to be log if logPower is true
    if logPower && allPositive
        absThing = map(x -> abs.(x), (thingToPlot[0], thingToPlot[1], thingToPlot[2]))
        clims = (min(minimum.(absThing)...), max(maximum.(absThing)...))
        firstLay = log10.(firstLay)
        zeroLay = log10.(abs.(zeroLay))
        climszero = log10.(clims)
        climsfirst = log10.(clims)
        climssecond = log10.(clims)
    elseif logPower
        error("not currently plotting log power and negative values")
    end

    if allPositive
        c = cgrad(cSymbol, scale=sharedColorScaling)
        cSecond = cgrad(cSymbol)
    else
        zeroAt = -climssecond[1] / (climssecond[2] - climssecond[1]) # set the mid color switch to zero
        c = cgrad(cSymbol, [0, zeroAt], scale=sharedColorScaling)
        cSecond = cgrad(cSymbol, [0, zeroAt])
    end

    # define the spatial locations as they correspond to the input
    spaceLocs = range(1, size(St)[1], length=length(zeroLay))

    p2 = plotSecondLayer1D(thingToPlot[2][:, :, :, targetExample], St; title="Second Layer", toHeat=toHeat, logPower=logPower, c=c, clims=climssecond, subClims=climssecond, cbar=false, xVals=(0.000, 0.993), yVals=(0.0, 0.994), transp=true, kwargs...)
    freqs = getMeanFreq(St, δt)
    freqs = map(x -> round.(x, sigdigits=freqigdigits), freqs)
    p1 = heatmap(firstLay, c=c, title="First Layer", clims=climsfirst, cbar=false, yticks=((1:size(firstLay, 1)), ""), xticks=((1:size(firstLay, 2)), ""), bottom_margin=0Plots.px, left_margin=0Plots.mm)
    p0 = heatmap(spaceLocs, 1:1, zeroLay, c=c, xlabel="Zeroth Layer", clims=climszero, cbar=false, yticks=nothing, top_margin=6Plots.mm, xguidefontsize=12, left_margin=0Plots.mm)
    colorbarOnly = scatter([0, 0], [0, 1], zcolor=[0, 3], clims=climssecond, xlims=(1, 1.1), xshowaxis=false, yshowaxis=false, label="", c=c, grid=false, framestyle=:none)
    InputSignalPlot = plot(inputSig[:,1,targetExample], xlabel="Input Signal", legend=false, xlim=(0, length(inputSig[:,1,targetExample])+1), color=:blue, top_margin=6Plots.mm, xguidefontsize=12)
    titlePlot = plot(title=thingName, grid=false, showaxis=false, xticks=nothing, yticks=nothing, top_margin=0Plots.px, bottom_margin=0Plots.px)
    lay = Plots.@layout [o{0.01h}; [[a b; c{0.1h} d{0.1h}] cb{0.04w}]]
    plt = plot(titlePlot, p2, p1, InputSignalPlot, p0, colorbarOnly, layout=lay, size=(1920,1080), margin=5Plots.mm, left_margin=10Plots.mm)
    if !isnothing(saveTo)
        mkpath(dirname(saveTo))
        savefig(plt, saveTo)
    end
    return plt
end


# =============================== Third layer ===============================

const _LAYER_ALIASES = Dict(
    :layer1 => 1, :λ1 => 1, :l1 => 1,
    :layer2 => 2, :λ2 => 2, :l2 => 2,
    :layer3 => 3, :λ3 => 3, :l3 => 3,
)

function _layerNumber(s::Symbol)
    haskey(_LAYER_ALIASES, s) || error("unrecognized layer `$s` in `order`; use " *
                                       ":layer1/:λ1, :layer2/:λ2 or :layer3/:λ3")
    return _LAYER_ALIASES[s]
end

#=  stw for the third layer is indexed (time, λ3, λ2, λ1), so layer n lives on dimension
    5 - n. Time is dimension 1. =#
_layerDim(n::Int) = 5 - n

"""
    plotThirdLayer1D(stw::ScatteredOut, St; saveTo=nothing, index=1, kwargs...)

Select batch member `index` from a `ScatteredOut` and forward to the array method below,
which does the plotting and documents every keyword.
"""
function plotThirdLayer1D(stw::ScatteredOut, St; saveTo=nothing, index=1, kwargs...)
    thirdLayerRes = stw[3]
    if ndims(thirdLayerRes) > 4
        return plotThirdLayer1D(thirdLayerRes[:, :, :, :, index], St; saveTo=saveTo, kwargs...)
    else
        return plotThirdLayer1D(thirdLayerRes, St; saveTo=saveTo, kwargs...)
    end
end

"""
    plotThirdLayer1D(stw, St; saveTo=nothing, title="Third Layer results", logPower=true,
                     minLog=NaN, logDecades=NaN, order=(:layer1, :layer2, :layer3),
                     c=cgrad(:viridis, [0, 0.9]), δt=1000, freqsigdigits=3, kwargs...)

Plot the third layer as a single seamless heatmap.

The default arrangement extends `plotSecondLayer1D` with `transp=true` — layer-1 frequency
down the rows, layer-2 frequency across the columns, one cell per `(λ1, λ2)` path — and
fills each cell with that path's layer-3 output, layer 3 on the vertical axis and time on
the horizontal. White rules mark cell boundaries. 

`order` is `(outer rows, outer columns, inner rows)` and must be some permutation of the
three layers; time always occupies the inner horizontal axis. The default reproduces the
layout described above. `(:layer3, :layer2, :layer1)`, for instance, puts layer 3 on the
outer rows and layer 1 inside each cell. Both `:layerN` and `:λN` spellings work.

Log scaling, one of two floors at most:

  - `minLog` clamps `log10(|coefficient|)` at an absolute value.
  - `logDecades` clamps *relative* to the maximum, at `max/10^logDecades`. Preferable
    when the transform was built with `normalize = false`: the third layer can span from 
    ~1e-19 to ~1e-8, so any fixed `minLog` is either far below the data or swallows all of 
    it, and the heatmap renders as one flat color. `logDecades = 6` is a 120 dB window.

`δt` is passed to `getMeanFreq` and carries the same meaning as in `plotSecondLayer1D`.
"""
function plotThirdLayer1D(stw, St; saveTo=nothing, title="Third Layer results",
    logPower=true, minLog=NaN, logDecades=NaN, order=(:layer1, :layer2, :layer3),
    c=cgrad(:viridis, [0, 0.9]), δt=1000, freqsigdigits=3, labelRot=30,
    gridColor=:white, gridWidth=1.5, xlabel=nothing, ylabel=nothing, kwargs...)

    isnan(minLog) || isnan(logDecades) ||
        error("set at most one of minLog (absolute floor) and logDecades (relative floor)")

    length(order) == 3 || error("`order` needs three entries, got $(length(order))")
    rowLayer, colLayer, cellLayer = map(_layerNumber, Tuple(order))
    sort([rowLayer, colLayer, cellLayer]) == [1, 2, 3] ||
        error("`order` must be a permutation of the three layers; got $order")

    nTime = size(stw, 1)
    nRow  = size(stw, _layerDim(rowLayer))
    nCol  = size(stw, _layerDim(colLayer))
    nCell = size(stw, _layerDim(cellLayer))

    freqs = getMeanFreq(St, δt)
    freqs = map(x -> round.(x, sigdigits=freqsigdigits), freqs)[1:3]

    #=  Reorder to (inner rows, outer rows, time, outer columns) and flatten each pair, so
        every outer cell is contiguous. With the default `order` this is permutedims(stw,
        (2, 4, 1, 3)). =#
    perm   = (_layerDim(cellLayer), _layerDim(rowLayer), 1, _layerDim(colLayer))
    toHeat = reshape(permutedims(Float64.(stw), perm), nCell * nRow, nTime * nCol)

    if logPower
        toHeat = abs.(toHeat)
        if !isnan(logDecades)
            top = maximum(toHeat)
            top > 0 && (toHeat = max.(toHeat, top * 10.0^(-logDecades)))
        end
        toHeat = log10.(toHeat)
        isnan(minLog) || (toHeat = max.(minLog, toHeat))
    end

    #=  -Inf from exact zeros is intentional in this file — it leaves those cells
        unrendered — but it must not be allowed to set the color limits. =#
    finiteVals = filter(isfinite, toHeat)
    clims = isempty(finiteVals) ? (0.0, 1.0) : (minimum(finiteVals), maximum(finiteVals))

    isnothing(xlabel) && (xlabel = "Layer $colLayer frequency (Hz) × time")
    isnothing(ylabel) && (ylabel = "Layer $rowLayer frequency (Hz) × Layer $cellLayer")

    xTicksFreq = ([(j - 0.5) * nTime + 0.5 for j = 1:nCol], string.(freqs[colLayer][1:nCol]))
    yTicksFreq = ([(i - 0.5) * nCell + 0.5 for i = 1:nRow], string.(freqs[rowLayer][1:nRow]))

    plt = heatmap(1:(nTime*nCol), 1:(nCell*nRow), toHeat; xticks=xTicksFreq,
        yticks=yTicksFreq, tick_direction=:out, rotation=labelRot, title=title,
        xlabel=xlabel, ylabel=ylabel, c=c, clims=clims,
        left_margin=5Plots.mm, bottom_margin=3Plots.mm,
        colorbar_title=logPower ? "log10(|coefficient|)" : "coefficient",
        size=(1600, 1000), kwargs...)

    nRow > 1 && hline!(plt, [i * nCell + 0.5 for i = 1:(nRow-1)];
        color=gridColor, linewidth=gridWidth, label="")
    nCol > 1 && vline!(plt, [j * nTime + 0.5 for j = 1:(nCol-1)];
        color=gridColor, linewidth=gridWidth, label="")

    if !isnothing(saveTo)
        mkpath(dirname(saveTo))
        savefig(plt, saveTo)
    end
    return plt
end



# =============================== 2D Input Signal ===============================

"""
    plotInputSignal2D(inputSig; color=:grays, saveTo=nothing, index=1)
Function that plots the input signal `inputSig` and saves it to a desired location.  
"""
function plotInputSignal2D(inputSig; color=:grays, saveTo=nothing, index=1)
    plt = heatmap(inputSig[:,:,1,index], title="Input Signal", legend=false, axis=false, color=color, colorbar=false, margin=5Plots.mm, size=(720,480))
    if !isnothing(saveTo)
        mkpath(dirname(saveTo))
        savefig(plt, saveTo)
    end
    return plt
end

"""
    plotZerothLayer2D(sf; color=:grays, saveTo=nothing, index=1)
Function that plots the zeroth layer of the scattering transform at a specified example index. 
"""
function plotZerothLayer2D(sf; color=:grays, saveTo=nothing, index=1)
    plt = heatmap(sf[0][:,:,1,index], title="Zeroth Layer", legend=false, axis=false, color=color, margin=5Plots.mm, size=(720,480))
    if !isnothing(saveTo)
        mkpath(dirname(saveTo))
        savefig(plt, saveTo)
    end
    return plt
end

#=
    _channelScales(nChan, nchannel, which)
Number of scales given `nChan` channels in `nchannel`-sized groups.

`nchannel = 3` is the monogenic triple whose components the plots label `1`, `i` and `j`
— what `Monotype = GaussianLP()` produces. A bank with some other grouping needs the
keyword set, and gets told so rather than hitting `InexactError` inside `Int`.
=#
function _channelScales(nChan::Int, nchannel::Int, which::AbstractString)
    nChan % nchannel == 0 || error("$which has $nChan channels, which is not a multiple " *
        "of nchannel=$nchannel; pass the right grouping for this filter bank " *
        "(nchannel=3 is the monogenic 1/i/j triple)")
    return nChan ÷ nchannel
end


# =============================== First layer ================================

"""
    visualizeFirstLayer2D(sf; color=:grays, index=1, clims=nothing, colorScaling=false,
                          nchannel=3, kwargs...)

Grid of heatmaps of every first-layer channel for batch member `index`: one row per
scale, one column per channel component (`1`, `i`, `j` for a monogenic bank).

`colorScaling=true` applies one set of color limits to every panel, so brightness is
comparable across scales; `clims` supplies them, otherwise they are taken from the layer.
With `colorScaling=false` each panel autoscales independently, which shows faint
high-scale structure at the cost of cross-panel comparability.

Returns the plot without saving. `kwargs...` reach the final `plot` call, which is how
[`plotFirstLayer2D`](@ref) adds its title and size.
"""
function visualizeFirstLayer2D(sf; color=:grays, index=1, clims=nothing,
    colorScaling=false, nchannel=3, kwargs...)

    scale = _channelScales(size(sf[1], 3), nchannel, "the first layer")
    clims = isnothing(clims) ? (minimum(sf[1][:, :, :, index]),
                                maximum(sf[1][:, :, :, index])) : clims

    plots = []
    for scal = 1:scale, j = 1:nchannel
        o = sf[1][:, :, j + nchannel * (scal - 1), index]
        # Column headings on the top row only, scale number down the left column.
        attrs = Dict{Symbol,Any}(:color => color, :colorbar => false, :axis => false,
                                 :legend => false)
        scal == 1 && (attrs[:title] = ("1", "i", "j")[min(j, 3)])
        j == 1 && (attrs[:ylabel] = string(scal))
        colorScaling && (attrs[:clims] = clims)
        push!(plots, heatmap(o; attrs...))
    end
    finalAttrs = Dict{Symbol,Any}(:layout => (scale, nchannel), :size => (540, 1080))
    merge!(finalAttrs, Dict(kwargs))
    return plot(plots...; finalAttrs...)
end

"""
    plotFirstLayer2D(sf; color=:grays, saveTo=nothing, index=1, clims=nothing,
                     colorScaling=true, nchannel=3)

[`visualizeFirstLayer2D`](@ref) with a title, a wider aspect, and saving.
"""
function plotFirstLayer2D(sf; color=:grays, saveTo=nothing, index=1, clims=nothing,
    colorScaling=true, nchannel=3)

    plt = visualizeFirstLayer2D(sf; color=color, index=index, clims=clims,
        colorScaling=colorScaling, nchannel=nchannel,
        plot_title="First Layer", size=(1080, 960), margin=5Plots.mm)
    if !isnothing(saveTo)
        mkpath(dirname(saveTo))
        savefig(plt, saveTo)
    end
    return plt
end

"""
    plotFirstLayer2DAll(sf, inputSig; saveTo=nothing, index=1, color=:grays,
                        colorScaling=false, nchannel=3)

The first-layer grid beside the input signal. With `colorScaling=true` the limits span 
both the layer coefficients and the input, so the two halves are directly comparable. 
"""
function plotFirstLayer2DAll(sf, inputSig; saveTo=nothing, index=1, color=:grays,
    colorScaling=false, nchannel=3)

    clims = (min(minimum(sf[1][:, :, :, index]), minimum(inputSig[:, :, 1, index])),
             max(maximum(sf[1][:, :, :, index]), maximum(inputSig[:, :, 1, index])))

    space = visualizeFirstLayer2D(sf; color=color, index=index, nchannel=nchannel,
        clims=colorScaling ? clims : nothing, colorScaling=colorScaling)
    inputAttrs = Dict{Symbol,Any}(:title => "Input Signal", :legend => false,
                                  :axis => false, :color => color, :colorbar => false)
    colorScaling && (inputAttrs[:clims] = clims)
    inputPlot = heatmap(inputSig[:, :, 1, index]; inputAttrs...)

    plt = plot(space, inputPlot; layout=Plots.@layout([a b{1.0w}]),
        size=(1280, 960), margin=5Plots.mm)
    if !isnothing(saveTo)
        mkpath(dirname(saveTo))
        savefig(plt, saveTo)
    end
    return plt
end


# =============================== Second layer ===============================

"""
    plotSecondLayer2DSingleWavelet(firstLayerWaveletIndex, secondLayerWaveletIndex, sf,
                                   inputSig; color=:grays, saveTo=nothing, index=1)

One second-layer path beside the input signal. `firstLayerWaveletIndex` and 
`secondLayerWaveletIndex` name the path; `index` selects the batch member. 
"""
function plotSecondLayer2DSingleWavelet(firstLayerWaveletIndex, secondLayerWaveletIndex,
    sf, inputSig; color=:grays, saveTo=nothing, index=1)

    space = heatmap(sf[2][:, :, secondLayerWaveletIndex, firstLayerWaveletIndex, index],
        title="Second Layer - Path $firstLayerWaveletIndex -> $secondLayerWaveletIndex",
        legend=false, axis=false, color=color)
    inputPlot = heatmap(inputSig[:, :, 1, index], title="Input Signal", legend=false,
        axis=false, color=color)
    plt = plot(space, inputPlot; layout=Plots.@layout([a b]), size=(1280, 720),
        margin=5Plots.mm)
    if !isnothing(saveTo)
        mkpath(dirname(saveTo))
        savefig(plt, saveTo)
    end
    return plt
end

"""
    visualizeSecondLayer2D(sf; color=:grays, index=1, clims=nothing, colorScaling=true,
                           nchannel=3, kwargs...)

Grid of every second-layer path for batch member `index`: rows are
`(layer-2 scale, component)`, columns are `(layer-1 scale, component)`.

Column headings on the top row give the layer-1 component. `colorScaling=true` applies 
one set of limits to every panel.

Returns the plot without saving; `kwargs...` reach the final `plot` call.
"""
function visualizeSecondLayer2D(sf; color=:grays, index=1, clims=nothing,
    colorScaling=true, nchannel=3, kwargs...)

    nLayer1 = size(sf[2], 4)
    nLayer2 = size(sf[2], 3)
    scale1 = _channelScales(nLayer1, nchannel, "the second layer's layer-1 axis")
    scale2 = _channelScales(nLayer2, nchannel, "the second layer's layer-2 axis")

    clims = isnothing(clims) ? (minimum(sf[2][:, :, :, :, index]),
                                maximum(sf[2][:, :, :, :, index])) : clims

    colTitles = ("(1,:)", "(i,:)", "(j,:)")
    rowTitles = ("(:,1)", "(:,i)", "(:,j)")

    plots = []
    for scal2 = 1:scale2, k = 1:nchannel, scal1 = 1:scale1, j = 1:nchannel
        o = sf[2][:, :, k + nchannel * (scal2 - 1), j + nchannel * (scal1 - 1), index]
        attrs = Dict{Symbol,Any}(:color => color, :axis => false, :legend => false)
        (scal2 == 1 && k == 1) && (attrs[:title] = colTitles[min(j, 3)])
        (scal1 == 1 && j == 1) && (attrs[:ylabel] = "$scal2 $(rowTitles[min(k, 3)])")
        (scal2 == scale2 && k == nchannel) && (attrs[:xlabel] = string(scal1))
        colorScaling && (attrs[:clims] = clims)
        push!(plots, heatmap(o; attrs...))
    end
    #=  Push order has (scal1, j) varying fastest, so each row holds nLayer1 panels and
        the layout matches. Attributes merged so a caller's `size` or `margin` coming
        through kwargs does not collide with the defaults. =#
    finalAttrs = Dict{Symbol,Any}(:layout => (nLayer2, nLayer1), :margin => 2Plots.mm,
                                  :size => (2000, 2200))
    merge!(finalAttrs, Dict(kwargs))
    return plot(plots...; finalAttrs...)
end

"""
    plotSecondLayer2D(sf; color=:grays, saveTo=nothing, index=1, clims=nothing,
                      colorScaling=true, nchannel=3)

[`visualizeSecondLayer2D`](@ref) with a title and saving.
"""
function plotSecondLayer2D(sf; color=:grays, saveTo=nothing, index=1, clims=nothing,
    colorScaling=true, nchannel=3)

    plt = visualizeSecondLayer2D(sf; color=color, index=index, clims=clims,
        colorScaling=colorScaling, nchannel=nchannel,
        plot_title="Second Layer", dpi=150)
    if !isnothing(saveTo)
        mkpath(dirname(saveTo))
        savefig(plt, saveTo)
    end
    return plt
end

"""
    plotSecondLayer2DAll(sf, inputSig; saveTo=nothing, index=1, color=:grays,
                         colorScaling=false, nchannel=3)

The second-layer grid beside the input signal, the counterpart of [`plotFirstLayer2DAll`](@ref).

The input panel is given a narrow column, since the grid is `nLayer2 x nLayer1` panels and
would otherwise be squeezed.
"""
function plotSecondLayer2DAll(sf, inputSig; saveTo=nothing, index=1, color=:grays,
    colorScaling=false, nchannel=3)

    clims = (min(minimum(sf[2][:, :, :, :, index]), minimum(inputSig[:, :, 1, index])),
             max(maximum(sf[2][:, :, :, :, index]), maximum(inputSig[:, :, 1, index])))

    space = visualizeSecondLayer2D(sf; color=color, index=index, nchannel=nchannel,
        clims=colorScaling ? clims : nothing, colorScaling=true)
    inputAttrs = Dict{Symbol,Any}(:title => "Input Signal", :legend => false,
                                  :axis => false, :color => color, :colorbar => false)
    colorScaling && (inputAttrs[:clims] = clims)
    inputPlot = heatmap(inputSig[:, :, 1, index]; inputAttrs...)

    plt = plot(space, inputPlot; layout=Plots.@layout([a{0.82w} b]),
        size=(2400, 2200), margin=2Plots.mm, dpi=150)
    if !isnothing(saveTo)
        mkpath(dirname(saveTo))
        savefig(plt, saveTo)
    end
    return plt
end