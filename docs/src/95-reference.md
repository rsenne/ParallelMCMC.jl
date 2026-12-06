# API reference

```@meta
CurrentModule = ParallelMCMC
```

This page collects the public API and the low-level DEER types that are useful for custom solvers.
For an end-to-end example, begin with [Getting started](10-getting-started.md).

## Model

```@docs
DensityModel
```

Loading LogDensityProblems adds a second constructor:

```@docs
DensityModel(::Any)
```

See [Defining models](@ref defining-models) for examples and the meanings of the derivative arguments.

## Samplers

```@docs
MALASampler
AdaptiveMALASampler
ParallelMALASampler
```

All three implement the AbstractMCMC interface.
The usual entry point is `sample(model, sampler, n; kwargs...)`, optionally with an RNG or an AbstractMCMC ensemble such as `MCMCThreads()`.
`sample` accepts AbstractMCMC's `num_warmup`, `discard_initial`, and `thinning` keywords, and `n` is always the number of samples in the returned chain.
With `num_warmup > 0`, `sample` drops the initial point and the `num_warmup` warmup transitions, so the chain starts after warmup.
Pass `discard_initial` to drop a different number of samples, for example `discard_initial=0` to keep everything.

[`AdaptiveMALASampler`](@ref) tunes its step size during warmup, and `num_warmup` defaults to 1,000.
[`MALASampler`](@ref) and [`ParallelMALASampler`](@ref) have nothing to tune, so `num_warmup` defaults to 0 and warmup is just burn-in.

## Transition and state types

These types are part of the AbstractMCMC protocol.
Most users receive them from `AbstractMCMC.step` and do not construct them directly.

```@docs
MALAState
MALATransition
AdaptiveMALAState
AdaptiveMALATransition
ParallelMALAState
ParallelMALATransition
MALATapeElement
```

## Device support

Loading CUDA activates the package extension for `CuArray` storage.
Loading Reactant activates `ADTypes.AutoReactant()` support for derivative arguments and the parallel sampler's `backend`.
The restrictions and backend comparison are documented in [GPU execution](15-gpu.md).

```@docs
ParallelMCMC.needs_host_staging
```

## Low-level DEER API

[`ParallelMALASampler`](@ref) builds on the types below.
Use them directly when solving a custom taped recursion or managing workspaces across repeated solves.

```@docs
DEER.TapedRecursion
DEER.DEERWorkspace
DEER.solve
DEER.DEERScan.AffineScanWorkspace
MALA.mala_step_surrogate_sigmoid
```

The in-place diagonal scan is `DEER.DEERScan.solve_affine_scan_diag!`.
[How the algorithm works](20-algorithms.md) explains what it computes.

## Index

```@index
Pages = ["95-reference.md"]
```
