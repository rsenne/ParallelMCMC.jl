# ParallelMCMC

<p align="center">
  <img src="docs/src/assets/logo.png" alt="ParallelMCMC logo" width="220">
</p>

[![Stable Documentation](https://img.shields.io/badge/docs-stable-blue.svg)](https://juliabayes.org/ParallelMCMC.jl/stable)
[![Development documentation](https://img.shields.io/badge/docs-dev-blue.svg)](https://juliabayes.org/ParallelMCMC.jl/dev)
[![Test workflow status](https://github.com/JuliaBayes/ParallelMCMC.jl/actions/workflows/Test.yml/badge.svg?branch=main)](https://github.com/JuliaBayes/ParallelMCMC.jl/actions/workflows/Test.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/JuliaBayes/ParallelMCMC.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/JuliaBayes/ParallelMCMC.jl)
[![Docs workflow Status](https://github.com/JuliaBayes/ParallelMCMC.jl/actions/workflows/Docs.yml/badge.svg?branch=main)](https://github.com/JuliaBayes/ParallelMCMC.jl/actions/workflows/Docs.yml?query=branch%3Amain)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](CODE_OF_CONDUCT.md)
[![All Contributors](https://img.shields.io/github/all-contributors/JuliaBayes/ParallelMCMC.jl?labelColor=5e1ec7&color=c0ffee&style=flat-square)](#contributors)
[![BestieTemplate](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/JuliaBesties/BestieTemplate.jl/main/docs/src/assets/badge.json)](https://github.com/JuliaBesties/BestieTemplate.jl)

<p align="center">
  <img src="docs/src/assets/deer_iterations.gif" alt="DEER iterations converging to a sequential MALA chain on a three-mode posterior shaped like the Julia logo" width="100%">
</p>

<p align="center">
  <em>DEER on a 2,000-step MALA chain targeting a mixture of three Gaussians placed like the Julia logo. The grey sequential chain and the blue parallel iterate share the same random numbers, and the bottom panel shows the distance between them at every step.</em>
</p>

## What this package does

ParallelMCMC.jl parallelizes Markov chain Monte Carlo *within* a single chain.
Its main sampler draws the random numbers for a block of MALA transitions in advance, then solves for every state in the block at once with DEER, a Newton method whose linear solves are parallel scans.
Running several chains at once also works, but it is experimental (see [Run several chains](https://juliabayes.org/ParallelMCMC.jl/dev/10-getting-started/#Run-several-chains)).

The method is described in:

> Zoltowski, D. M., Wu, S., Gonzalez, X., Kozachkov, L., & Linderman, S. W. (2025).
> **Parallelizing MCMC Across the Sequence Length.** *NeurIPS 2025.*
> [arXiv:2508.18413](https://arxiv.org/abs/2508.18413)

## Samplers

| Sampler | Role |
|---|---|
| [`ParallelMALASampler`](https://juliabayes.org/ParallelMCMC.jl/dev/95-reference/#ParallelMCMC.ParallelMALASampler) | MALA parallelized within the chain with DEER |
| [`AdaptiveMALASampler`](https://juliabayes.org/ParallelMCMC.jl/dev/95-reference/#ParallelMCMC.AdaptiveMALASampler) | Sequential MALA with step-size adaptation |
| [`MALASampler`](https://juliabayes.org/ParallelMCMC.jl/dev/95-reference/#ParallelMCMC.MALASampler) | Sequential MALA with a fixed step size |

All three implement the [AbstractMCMC](https://github.com/TuringLang/AbstractMCMC.jl) interface and return [FlexiChains](https://pysm.dev/FlexiChains.jl) objects.

## Install

ParallelMCMC supports Julia 1.10 and later.
Install it from the Julia REPL by pressing `]` and running:

```julia-repl
pkg> add ParallelMCMC
```

ParallelMCMC has no hard dependency on any AD backend or GPU package, so you only need to load the ones your model uses.
In the example below we write the derivatives by hand, so ParallelMCMC is all we need.

## A complete first run

As an illustrative example, let's sample a two-dimensional standard normal, $\log p(x) = -\tfrac{1}{2}\lVert x\rVert^2$.
To use `ParallelMALASampler`, we need two kinds of derivatives: the gradient, and the Hessian-vector product (HVP).

The gradient $\nabla \log p(x) = -x$ is used by MALA to propose each move.
Additionally, the DEER routine needs the derivative of each MALA transition, which involves the Hessian $\nabla^2 \log p(x)$.
It never builds the full Hessian, though, and only multiplies it by probe vectors.
So instead of a Hessian, the model takes a function `hvp(x, v)`, which returns $\nabla^2 \log p(x)\, v$ for whatever vector $v$ the sampler passes in.
The Hessian of a standard normal is $-I$ at every $x$, so the HVP is just $-v$.

```julia
using ParallelMCMC, Random

logdensity(x) = -sum(abs2, x) / 2
gradient(x) = -x
hvp(x, v) = -v

model = DensityModel(logdensity, gradient, 2; hvp=hvp, param_names=[:x1, :x2])
sampler = ParallelMALASampler(0.5; T=512)
chain = sample(MersenneTwister(42), model, sampler, 1_024; initial_params=zeros(2))
```

`0.5` is the MALA step size, and `T=512` makes DEER solve 512 transitions at a time.
`T` does not change the length of the chain: `sample` still returns 1,024 samples.
The draws should have a mean near 0 and a standard deviation near 1:

```julia
using Statistics
mean(chain[:x1]), std(chain[:x1])
```

When the derivatives are tedious to write by hand, an AD backend can compute the gradient and the HVP instead (see [Defining models](https://juliabayes.org/ParallelMCMC.jl/dev/12-models/)).

## Benchmark: German Credit

To see how this does on a real problem, we reran the German Credit logistic regression from Zoltowski et al. (2025, Section 5.2), which has a 25-dimensional posterior.
We timed one chain of $L$ samples three ways: parallel MALA on the GPU, sequential MALA on the CPU, and sequential MALA compiled for the GPU with Reactant.

<p align="center">
  <img src="docs/src/assets/german_credit.png" alt="Wall-clock time against chain length for parallel MALA on the GPU, sequential MALA compiled for the GPU, and sequential MALA on the CPU" width="560">
</p>

At $L = 64\,000$, parallel MALA is 4.6 times faster than the CPU chain and 2.8 times faster than the compiled GPU chain.
Both use the same random numbers, and the parallel chain stayed within $3 \times 10^{-4}$ of the sequential one at every step.
We ran these on one NVIDIA H200 NVL and 8 CPU cores, with [`german_credit.jl`](benchmarks/ParallelMCMCBenchmarks/scripts/german_credit.jl) and [`german_credit_reactant.jl`](benchmarks/ParallelMCMCBenchmarks/scripts/german_credit_reactant.jl).

## Useful docs

- [Getting started](https://juliabayes.org/ParallelMCMC.jl/dev/10-getting-started/) walks through step-size tuning, running parallel MALA, and reading the result.
- [Defining models](https://juliabayes.org/ParallelMCMC.jl/dev/12-models/) covers hand-written derivatives, automatic differentiation, batched functions, parameter names, and LogDensityProblems models.
- [GPU execution](https://juliabayes.org/ParallelMCMC.jl/dev/15-gpu/) explains when a GPU is worthwhile and shows a complete logistic regression example.
- [Troubleshooting](https://juliabayes.org/ParallelMCMC.jl/dev/16-troubleshooting/) covers common errors and failure modes.
- [How the algorithm works](https://juliabayes.org/ParallelMCMC.jl/dev/20-algorithms/) develops the DEER update and the diagonal parallel scan.
- [API reference](https://juliabayes.org/ParallelMCMC.jl/dev/95-reference/) lists constructors and low-level building blocks.

## How to cite

If you use ParallelMCMC.jl in your work, please cite using the reference given in [CITATION.cff](https://github.com/JuliaBayes/ParallelMCMC.jl/blob/main/CITATION.cff).

## Contributing

If you want to contribute, start with the [contributing guide](https://juliabayes.org/ParallelMCMC.jl/dev/90-contributing/).

---

### Contributors

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<table>
  <tbody>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/rsenne"><img src="https://avatars.githubusercontent.com/u/50930199?v=4&size=100" width="100px" height="100px" alt="Ryan Senne"/><br /><sub><b>Ryan Senne</b></sub></a><br /><a href="#code-rsenne" title="Code">💻</a> <a href="#maintenance-rsenne" title="Maintenance">🚧</a> <a href="#test-rsenne" title="Tests">⚠️</a> <a href="#ideas-rsenne" title="Ideas, Planning, & Feedback">🤔</a> <a href="#review-rsenne" title="Reviewed Pull Requests">👀</a> <a href="#doc-rsenne" title="Documentation">📖</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/penelopeysm"><img src="https://avatars.githubusercontent.com/u/122629585?v=4&size=100" width="100px" height="100px" alt="Penelope Yong"/><br /><sub><b>Penelope Yong</b></sub></a><br /><a href="#code-penelopeysm" title="Code">💻</a> <a href="#test-penelopeysm" title="Tests">⚠️</a> <a href="#ideas-penelopeysm" title="Ideas, Planning, & Feedback">🤔</a> <a href="#review-penelopeysm" title="Reviewed Pull Requests">👀</a> <a href="#doc-penelopeysm" title="Documentation">📖</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://gdalle.github.io/"><img src="https://avatars.githubusercontent.com/u/22795598?v=4&size=100" width="100px" height="100px" alt="Guillaume Dalle"/><br /><sub><b>Guillaume Dalle</b></sub></a><br /><a href="#review-gdalle" title="Reviewed Pull Requests">👀</a> <a href="#ideas-gdalle" title="Ideas, Planning, & Feedback">🤔</a></td>
      <td align="center" valign="top" width="14.28%"><a href="http://wsmoses.com"><img src="https://avatars.githubusercontent.com/u/1260124?v=4&size=100" width="100px" height="100px" alt="William Moses"/><br /><sub><b>William Moses</b></sub></a><br /><a href="#review-wsmoses" title="Reviewed Pull Requests">👀</a></td>
      <td align="center" valign="top" width="14.28%"><a href="http://birdsotherwi.se"><img src="https://avatars.githubusercontent.com/u/106233551?v=4&size=100" width="100px" height="100px" alt="Simon Steiger"/><br /><sub><b>Simon Steiger</b></sub></a><br /><a href="#doc-simonsteiger" title="Documentation">📖</a> <a href="#review-simonsteiger" title="Reviewed Pull Requests">👀</a></td>
    </tr>
  </tbody>
</table>

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->
