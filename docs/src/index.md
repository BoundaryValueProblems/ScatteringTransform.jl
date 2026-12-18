# ScatteringTransform.jl

A Julia implementation of the scattering transform, which provides a prestructured alternative to a convolutional neural network.
In a similar vein to a CNN, it alternates between continuous wavelet transforms, nonlinear function applications, and subsampling.
This library is end-to-end differentiable and runs on the GPU; there is a companion package, [ParallelScattering.jl](https://github.com/dsweber2/ParallelScattering.jl/) that runs on parallelized CPUs.

This is achieved by creating differentiable wavelet Fourier filters using [FourierFilterFlux](https://dsweber2.github.io/FourierFilterFlux.jl/dev/), which are then interspersed with Subsampling Operators modified from Flux.jl, and pointwise nonlinear functions (in practice, this means absolute value or ReLU).

For a comparable package in python, see [Kymatio](https://www.kymat.io/).

```@contents

```

## Basic Example

```@example ex
using ScatteringTransform, ContinuousWavelets, Wavelets, Plots
nothing # hide
```

As an example signal, let's work with a doppler signal:

```@example ex
N = 2047
signal = testfunction(N, "Doppler")
plotInputSignal1D(signal, title="Doppler signal", saveTo="figures/rawDoppler.png")
nothing # hide
```

![](figures/rawDoppler.png)

First we need to make a `scatteringTransform` instance, which will create and store all of the necessary filters, subsampling operators, nonlinear functions, etc.
The parameters are described in the `scatteringTransform` type. The function `reshapeInputs` converts data matrices and vectors into a usable form and returns the reshaped array and its dimensions. It works for any shaped input signal. 
Since the Doppler signal is smooth, but with varying frequency, let's set the wavelet family `cw=Morlet(π)` specifies the mother wavelet to be a Morlet wavelet with mean frequency π, and frequency spacing `β=2`:

```@example ex
f, dims = reshapeInputs(signal)
St = scatteringTransform(dims, 2, cw=Morlet(π), β=2, σ=abs)
sf = St(f)
```

The results `sf` are stored in the `ScatteredOut` type; for a two layer scattering transform, it has three output matrices (zeroth, first and second layers).

### Zeroth Layer

The zeroth layer is simply a moving average of the input signal:

```@example ex
plotZerothLayer1D(sf, saveTo="figures/zerothLayer.png")
nothing # hide
```
![](figures/zerothLayer.png)

### First Layer

The first layer is the average of the absolute value of the scalogram:

```@example ex
plotFirstLayer1D(sf, St, saveTo="figures/firstLayer.png")
nothing # hide
```
![](figures/firstLayer.png)

With the plotting utilities included in this package, you are able to display the previous plot along with the input signal and the first layer wavelet gradients: 

```@example ex
plotFirstLayer1DAll(sf, f, saveTo="figures/firstLayerAll.png")
nothing # hide
```
![](figures/firstLayerAll.png)


### Second Layer

The second layer is where the scattering transform begins to get more involved, and reflects both the frequency of [the envelope](https://en.wikipedia.org/wiki/Analytic_signal#Instantaneous_amplitude_and_phase) surrounding the signal and the frequency of the signal itself.
With our plotting utilities, you can display the second layer with respect to specified wavelet paths from the first and second layer. After specifying the `sf` and `St` for your plot, provide an array of the desired wavelets from the first layer and an array of the desired wavelets from the second layer. 
To this end, lets make two gifs, the first with the _first_ layer frequency varying with time:

```@example ex
plotSecondLayer1DFixAndVary(sf, St, 1:30, 1, fps=1, saveTo="figures/sliceByFirst.gif")
nothing # hide
```
![](figures/sliceByFirst.gif)

By fixing the first layer frequency, we get the scalogram of a single line from the scalogram above.
As the first layer frequency increases, the energy concentrates to the beginning of the signal while the signal strength generally decreases.

The second has the _second_ layer frequency varying with time:

```@example ex
plotSecondLayer1DFixAndVary(sf, St, 1, 1:28, fps=1, saveTo="figures/sliceBySecond.gif")
nothing # hide
```
![](figures/sliceBySecond.gif)

If desired, this package allows one to plot the results of a specific path. Here is an example, where we are plotting the resulting plot if we were to use first layer wavelet 3 and second layer wavelet 1. 

```@example ex
plotSecondLayer1DSpecificPath(sf, St, 3, 1, f, saveTo="figures/specificPath.png")
nothing # hide
```
![](figures/specificPath.png)

For any fixed second layer frequency, we get approximately the curve in the first layer scalogram, with different portions emphasized, and the overall mass decreasing as the frequency increases, corresponding to the decreasing amplitude of the envelope for the doppler signal.
These plots can also be created using various plotting utilities defined in this package. 

For example, we can generate a denser representation with the `plotSecondLayer1D` function:

```@example ex
plotSecondLayer1D(sf, St, saveTo="figures/secondLayer.png")
nothing # hide
```
![](figures/secondLayer.png)

where the frequencies are along the axes, the heatmap gives the largest value across time for that path, and at each path is a small plot of the averaged timecourse.


### Joint Plot

Finally, we can constuct a joint plot of much of our prior information. This plot will display the input signal, zeroth layer, first layer and second layer information for a given example. 

```@example ex
jointPlot1D(sf, "Scattering Transform", :viridis, St, f, saveTo="figures/jointPlot.png")
nothing # hide
```
![](figures/jointPlot.png)


### Third Layer

```@example ex
St3 = scatteringTransform(dims, 3, cw=Morlet(π), β=2, σ=abs)
sf3 = St3(f)
plotThirdLayer1D(sf3, St3, saveTo="figures/thirdLayer.png")
nothing # hide
```
![](figures/thirdLayer.png)

The `order` keyword controls which scale index becomes the outer rows, the outer columns, and the inner rows; time is always the inner horizontal axis:

```@example ex
plotThirdLayer1D(sf3, St3, order=(:layer2, :layer1, :layer3),
                 saveTo="figures/thirdLayerReordered.png")
nothing # hide
```
![](figures/thirdLayerReordered.png)


## Future Updates

The 2D plotting utilities are available but not yet documented with examples here; a 2D joint plot and 2D gif support are planned. A different example will likely be explored for the third layer plot, since the Doppler signal may not be complex enough to showcase the informative aspects of the third layer output. 
