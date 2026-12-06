# Getting started

To illustrate how to use ParallelMCMC, this guide will sample from a two-dimensional banana-shaped density with parallel MALA.

Our goal is to sample from the following distribution:

```math
\log p(x) = -\frac{1}{2}\left(\frac{x_1^2}{100} + \left(x_2 + 0.1\, x_1^2 - 1\right)^2\right).
```

Its Hessian changes with $x$, so it tests the Hessian-vector products in a way that the Gaussian target [on the start page](@ref index-gaussian) would not, as a Gaussian's Hessian is constant in $x$.

## Setup

Before we can sample, we need to install the necessary packages.
We of course will need ParallelMCMC, but Parallel MALA also needs Hessian-vector products of the log-density.
You can write these yourself [like we did before](@ref index-gaussian), but often it is more convenient to get them from an automatic differentiation (AD) backend.

ParallelMCMC does not have a hard dependency on any AD package, so you must load the one you want; this guide uses ForwardDiff.

```julia-repl
pkg> add ParallelMCMC ADTypes ForwardDiff FlexiChains AbstractMCMC
```

ADTypes provides `AutoForwardDiff()`, FlexiChains provides `ess` and `rhat`, and AbstractMCMC provides `MCMCThreads()`.

```@example gs
using ParallelMCMC
using ADTypes, FlexiChains, ForwardDiff, Random
using AbstractMCMC: MCMCThreads
```

## Define the target

A [`DensityModel`](@ref) at minimum needs a log-density, a gradient, and the number of unconstrained parameters.
The log-density may omit its normalizing constant.

```@example gs
function banana_logdensity(x)
    a = x[2] + 0.1 * x[1]^2 - 1
    return -(x[1]^2 / 100 + a^2) / 2
end

function banana_gradient(x)
    a = x[2] + 0.1 * x[1]^2 - 1
    return [-x[1] / 100 - 0.2 * x[1] * a, -a]
end

model = DensityModel(banana_logdensity, banana_gradient, 2; param_names=[:x1, :x2])
nothing # hide
```

For now, we only specify the gradient (and not the HVP) as our immediate task is to tune the step size for MALA, which only requires the gradient.
The gradient here is written by hand, but it does not have to be.
[Defining models](@ref defining-models) shows how to get it from an AD backend instead.

## Tune the step size

MALA is sensitive to its step size, so it is important we use one that is properly tuned to our problem.
If the step size is too large, most proposals are rejected; if it is too small, the chain moves slowly and successive samples are highly correlated.
[`AdaptiveMALASampler`](@ref) tunes the step size during warmup, so we run it first and reuse the result.

```@example gs
tuning = sample(
    MersenneTwister(42),
    model,
    AdaptiveMALASampler(0.1),
    1;
    num_warmup=500,
    initial_params=zeros(2),
)

epsilon = last(vec(tuning[:step_size]))
```

The `num_warmup=500` keyword makes the sampler adapt its step size over 500 warmup transitions before it collects any draws (by default this is set to 1,000, so if you want fewer, set it!).
`sample` leaves the initial point and the warmup out of the chain, so `tuning` holds the single draw that we specified.
You might be curious why we ask for only a single sample.
The reasoning is that once we have run the adaptation part of the algorithm, the step size is fixed.
So, whether we draw 1, 2, or 1,000,000 samples, the tuned step size will always be the same.
At some point this workflow can (and likely should) be turned into a simple utility function that only requires you to specify the number of warmup samples, but until then, this workflow is reliable.

If you want to look at the warmup itself, pass `discard_initial=0`.
The chain then keeps the initial point and the warmup, and the number of samples counts them as well, so the same run needs 502 samples:

```julia
full = sample(MersenneTwister(42), model, AdaptiveMALASampler(0.1), 502;
              num_warmup=500, discard_initial=0, initial_params=zeros(2))
```

The first 501 samples have `:is_warmup` set, and `full[:step_size]` shows how the step size evolved over the run.

!!! tip "Check the tuned step size"
    A tuned step size that collapses toward zero usually means that the gradient is wrong or that the parameters have very different scales.
    Adaptation cannot fix either problem.

## Run parallel MALA

We can now pass the tuned step size to [`ParallelMALASampler`](@ref).
This is the point where we need to specify how to calculate the HVP.
Since the model has no hand-written HVP, we specify `backend=AutoForwardDiff()` to instruct the sampler to compute one by differentiating `banana_gradient`.

```@example gs
sampler = ParallelMALASampler(epsilon; T=64, backend=AutoForwardDiff())
chain = sample(MersenneTwister(43), model, sampler, 2_000; initial_params=zeros(2))
```

`T=64` sets how many transitions DEER solves together; this is independent of the total number of samples collected, which is still 2,000.

## Choose `T` and the DEER controls

Of the DEER settings, `T` matters most for speed.
Each DEER iteration updates all `T` states of a block at once, and the solve usually needs far fewer iterations than `T`.
In our tests on a logistic regression with 25 parameters, a block of 64 transitions took 12 to 16 iterations, while a block of 4096 took 23 to 31.
[Zoltowski et al. (2025)](https://arxiv.org/abs/2508.18413) saw the same thing on a GPU, where whole chains of up to 64,000 MALA transitions converged in tens of iterations.

This means that, *per sample,* a longer block needs far fewer sequential steps.
On a GPU the default `T=64` leaves most of the available parallelism unused.
Ultimately, we are limited by the memory and size of the GPU: once evaluating the model at `T` states takes noticeably longer than at one state, a longer block stops paying off.
(On the other hand, a CPU has much less room for parallel work, so there a long block mostly adds work.)

A simple way to choose `T` is to get the model sampling correctly with the default, then double `T` and time `sample` until it stops getting faster.
In exact arithmetic the solve finishes within `T` iterations, so `maxiter` only comes into play once `T` is larger than it.

The other keywords control the solve:

- `jacobian=:stoch_diag`, the default, estimates the diagonal of each transition's Jacobian with `probes` random vectors. Each extra probe makes the estimate less noisy and costs one more Jacobian-vector product per transition.
- `jacobian=:diag` computes the diagonal exactly with one Jacobian-vector product per parameter. Use it to check results on small models.
- `jacobian_damping` and `jacobian_clip` scale and clip the Jacobian diagonal before each scan. The defaults suit most targets; for multimodal targets, try `jacobian_damping=0.5`. See [Damping and clipping the Jacobian](@ref damping-clipping-jacobian).
- `maxiter`, `tol_abs`, and `tol_rel` decide when the solve stops. See [`ParallelMALASampler`](@ref) for the exact rule.

If a block reaches `maxiter` before it meets the tolerances, the sampler still returns its states as samples and logs one warning for the run.
[Troubleshooting](@ref troubleshooting) explains what to try in such a case.

## Use the returned chain

`sample` returns a [FlexiChains](https://juliabayes.org/FlexiChains.jl/) chain.
Index it with the parameter names from the model, as in `chain[:x1]`, and use `chain[:logp]` to get the log-density of each sample.

The chain numbers its iterations by the step at which each sample was taken, counting the initial point as step 1.
`tuning` above starts at iteration 502, because the initial point and 500 warmup transitions came first.

## Run several chains

To check convergence, run several chains and compare them with $\hat{R}$.

!!! warning "Multiple chains are experimental"
    Parallel MALA and multiple chains both get their speed from the same hardware.
    DEER does more total work than sequential MALA and only wins when that work runs in parallel on hardware that would otherwise sit idle.
    With many chains the hardware is already busy, so the extra work is no longer free, and plain sequential chains can end up faster.
    [Zoltowski et al. (2025)](https://arxiv.org/abs/2508.18413) observed this on a GPU: with 32 chains, sequential MALA was slightly faster than parallel MALA.
    How best to split resources between more chains and longer chains is still an open question.
    Run a few chains to compute diagnostics such as $\hat{R}$, not to sample faster.

Start Julia with several threads, for example `julia -t 4`, so that `MCMCThreads()` can run the chains at the same time:

```@example gs
chains = sample(
    model,
    sampler,
    MCMCThreads(),
    2_000,
    4;
    initial_params=fill(zeros(2), 4),
)

ess(chains)
```

```@example gs
rhat(chains)
```

When sampling with multiple chains, `initial_params` should now contain one starting point per chain.
Each chain runs on its own thread and still solves blocks of `T` transitions with DEER.
