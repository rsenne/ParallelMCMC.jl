# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- The repository moved to
  [JuliaBayes/ParallelMCMC.jl](https://github.com/JuliaBayes/ParallelMCMC.jl),
  and the docs now live at
  [juliabayes.org/ParallelMCMC.jl](https://juliabayes.org/ParallelMCMC.jl).

## [0.3.0] - 2026-12-08

### Upgrading from 0.2

Most code needs only a few changes:

- Turing models are no longer supported. Wrap the log-density in a
  `LogDensityProblems` object or a plain `DensityModel`, or stay on 0.2.
- `sample` returns a `VNChain` by default. Pass `chain_type=SymChain` for
  `Symbol` keys, and use `@vn` instead of `@varname` with FlexiChains 0.7.
- Give `sample` the warmup length of an `AdaptiveMALASampler` as `num_warmup`
  instead of giving the sampler `n_warmup`, and drop `discard_warmup`. `N` now
  counts only the draws after the warmup.
- Chains start at a different step. `ParallelMALASampler` now returns the
  initial point as its first sample, and with `num_warmup > 0` every sampler
  drops the initial point and the whole warmup.
- `ParallelMALASampler` now clips the Jacobian estimate (`jacobian_clip=1`)
  and no longer damps the iterate (`damping=1`). `damping` is deprecated; use
  `jacobian_damping` and `jacobian_clip`.
- `backend` no longer derives a batched gradient. Pass
  `grad_logdensity_batch`, or put a backend in `grad_logdensity`.
- `pmcmc_dot` and `pmcmc_dotsum` are gone. Use `dot` and `sum(A .* B)`.

### Added

- The derivative slots of `DensityModel` (`grad_logdensity`, `hvp`,
  `grad_logdensity_batch`, `hvp_batch`) now also accept
  `ADTypes.AbstractADType`. AD preparations are cached per model (#40, #52).
- `ParallelMALASampler`'s `backend` is optional when the model supplies its
  own HVPs (#52).
- `ParallelMALASampler`'s `backend` is also optional when `grad_logdensity` is
  an AD backend. The HVP then runs that backend's forward-mode counterpart
  (`DifferentiationInterface.forward_counterpart`) over the gradient, e.g.
  `AutoMooncakeForward()` over `AutoMooncake()`. Requires
  DifferentiationInterface 0.7.19 (#39).
- Batched gradients are derived from `logdensity_batch` when
  `grad_logdensity` is a backend (#52).
- HVP backends over AD-derived gradients now use
  `DifferentiationInterface.SecondOrder`; explicit `SecondOrder` backends
  respect both configured passes (#37).
- `ADTypes.AutoReactant()` can supply derivatives and sampler HVPs through
  Reactant.jl. It requires `using Reactant`, a traceable log-density, and
  `AutoReactant()` on both AD passes of an HVP (#37, #52).
- The `DensityModel` constructor in `LogDensityProblemsExt` now accepts `hvp`
  and the batched derivative slots.
- `jacobian_damping` and `jacobian_clip` on `ParallelMALASampler` and
  `DEER.solve` scale and clip the diagonal Jacobian estimate before each DEER
  step, as in Zoltowski et al. (2025, App. B). They stabilise DEER for
  multimodal targets and large step sizes (#19).
- `DensityModel` takes an optional `value_grad_hvp_batch`, a callable
  `(X, V) -> (logp, grad, Hv)` that replaces `grad_logdensity_batch` and
  `hvp_batch`. `ParallelMALASampler` then makes two batched model calls per DEER
  iteration instead of six, and a model can share work such as `X * B` between
  the three. The `LogDensityProblems` constructor forwards it (#86).
- `DEER.solve` warns when it reaches `maxiter` without converging; pass
  `warn=false` to silence it. `ParallelMALASampler` warns once per run with the
  number of blocks that did not converge (#78).

### Fixed

- `ParallelMCMC.DEERScan` and `ParallelMCMC.DEER.DEERScan` are now one module. They
  were separate copies, and `CUDAExt`'s scan method applied only to the second.
- `SecondOrder` now respects both configured backends.
- Backend normalization no longer picks a differentiation mode on the user's
  behalf (#62). `AutoEnzyme()` keeps its unset mode. Pass
  `AutoEnzyme(; mode=Enzyme.Forward)` to request forward mode explicitly.
- Invalid `AutoReactant` backend combinations are rejected before compilation.
- `MALASampler` and `AdaptiveMALASampler` keep the log-density and gradient of
  the current point in their state, so each step evaluates `logp` and
  `gradlogp` once, at the proposal, instead of three and two times. The chain
  is unchanged. A state passed to a different model now also takes that
  model's log-density instead of keeping the old one after a rejection.
- Calling an `AutoReactant` derivative with an input it cannot hold without
  losing precision, such as a `Float64` input to a slot compiled for `Float32`,
  now throws an `ArgumentError`. Staged inputs used to be narrowed silently. A prepared model
  can now also be shared between tasks: staging is locked, and the first call
  compiles once.
- `AutoReactant` derivatives are compiled with `HIGHEST` precision for matrix
  products and convolutions. On the GPU, XLA's default ran Float32 products in
  TF32, which left batched gradients and HVPs about 3e-4 off in relative terms
  and kept `ParallelMALASampler` from converging (#83).
- Chains from `MALASampler`, `AdaptiveMALASampler` and `ParallelMALASampler`
  number their iterations from `discard_initial + 1` in steps of `thinning`,
  as AbstractMCMC counts them. They used to run `1:N` whatever was discarded.
- `sample` no longer fails at the end when `MALASampler` or
  `AdaptiveMALASampler` runs on `CuArray`s, or when `ParallelMALASampler` does
  with a `callback` or `initial_state`. Each sample is now copied to the host
  before it goes into the chain.

### Changed

- With `AutoReactant()` batched derivatives, `ParallelMALASampler` compiles a
  whole DEER iteration into one XLA executable and keeps the trajectory on the
  device during a block. It compiles once per `sample` call, shared by the
  chains of an `MCMCThreads` or `MCMCSerial` call, and again if the step size,
  mass matrix or Jacobian options change. Before, each iteration made six
  separate model calls. On a German Credit-sized logistic regression
  (N = 1000, D = 25, T = 64 000) on GPU, a block solve's median time drops from
  about 250 ms to about 125 ms. The probes now come from Reactant's random
  number generator, so these chains differ from earlier releases after the
  first block (#86).
- `AutoReactant()` derivatives compile on their first call instead of when the
  model is prepared, so `ParallelMALASampler` no longer compiles the
  derivatives its compiled DEER iteration replaces (#86).
- `ParallelMALASampler` checks `maxiter`, `tol_abs`, `tol_rel` and `damping`
  when it is constructed, not at the first DEER solve (#86).
- `DEER.TapedRecursion`'s last type parameter is now the tape's type instead of
  its element type, so methods that dispatch on that parameter need updating
  (#86).
- `ParallelMALASampler` now returns the initial point as its first sample, as
  `MALASampler` and `AdaptiveMALASampler` do. Before, it started at the first
  transition, so its chain was the sequential chain shifted by one step (#85).
- `sample` takes the warmup length of an `AdaptiveMALASampler` as
  `num_warmup` (default 1000) instead of the sampler's `n_warmup`.
  `sample(model, AdaptiveMALASampler(ε), N)` now discards the initial point
  and the warmup and returns `N` draws, all taken with the tuned step size.
  Before, `N` counted the initial point and the warmup, so
  `discard_warmup=true` left `N - n_warmup - 1` draws. Pass `discard_initial=0`
  to keep the warmup in the chain. The chain state stores the warmup length,
  so a chain resumed with `initial_state` continues its own warmup and
  discards nothing by default. `AbstractMCMC.step` and `AbstractMCMC.steps`
  take `num_warmup` too, with a default of 0.
- With `num_warmup > 0`, `sample` drops the initial point and all `num_warmup`
  warmup transitions for `MALASampler` and `ParallelMALASampler` too, as it
  does for `AdaptiveMALASampler`. These two used AbstractMCMC's default,
  `discard_initial = num_warmup`, which kept the last warmup transition, so the
  same `num_warmup` started their chains one step earlier.
- FlexiChains compat is now `0.7`. FlexiChains 0.7 takes its `VarName` from
  VarNames.jl, so `VNChain` is a `FlexiChain{VarNames.VarName}`. The
  `@varname` macro is no longer exported there; use `@vn`.
- `sample` on a `DensityModel` now returns a `VNChain` by default. Pass
  `chain_type=Any` for the raw transition vector, or `chain_type=SymChain`
  for `Symbol` keys.
- CUDA compat widened to `5.11, 6`.
- Enzyme compat raised to `0.13.220`, the newest release that installs alongside
  Reactant: Enzyme 0.13.221 needs LLVM.jl 10, and Reactant 0.2 needs LLVM.jl 9.
  The Enzyme setup in the GPU guide was tested with 0.13.220 and 0.13.221.
- On `CuArray`s, each DEER iteration launches far fewer kernels. The affine scan
  is a three-kernel chunked scan instead of about four kernels per doubling
  level, the convergence test is one reduction, and the Hutchinson probes are
  drawn on the device. On a cheap 25-dimensional target with `T = 64 000` this
  takes `ParallelMALASampler` from 0.40 s to 0.14 s. Device probes are seeded
  from the caller's `rng`, so a GPU solve is still reproducible, but it no longer
  draws the same probes as the CPU path.
- CUDA is now a weak dependency behind the `CUDAExt` extension; `using CUDA`
  loads it (#59). The `CuArray` checks in the random fills are replaced by the
  `needs_host_staging` trait.
- The AD-HVP fallback now respects the backend's `hvp_mode`, so
  `AutoEnzyme(mode=Enzyme.Reverse)` uses reverse-on-grad (#38).
- Reverse-on-grad HVPs call `dot` and `sum(G .* V)` directly instead of
  `pmcmc_dot` and `pmcmc_dotsum`. With Enzyme 0.13.220 and later, reverse-mode
  Enzyme differentiates `*` on `CuArray`s, so
  `AutoEnzyme(; mode=Enzyme.set_runtime_activity(Enzyme.Reverse))` works with a
  gradient written with `*`. Forward mode still needs `pmcmc_matmul`.
- Deriving a batched gradient applies AD to `logdensity_batch`. Supply
  `grad_logdensity_batch` to avoid this.
- `ParallelMALASampler`'s `backend` no longer derives a batched gradient, only
  Hessian-vector products. Pass `grad_logdensity_batch` explicitly or use a
  backend in `grad_logdensity` to derive one.
- Batched derivative slots require `logdensity_batch`. An `hvp_batch` without
  a batched gradient now raises an error.
- `AutoReactant` stages device-array inputs through reused pinned host buffers,
  and copies results device-to-device when the XLA client is on the GPU (#73).
  The device-to-device path is covered by a GPU-gated testset that selects a
  CUDA XLA client; it skips where no GPU client exists (#73).
- `ParallelMALASampler` now clips the diagonal Jacobian estimate to `[-1, 1]`
  by default (`jacobian_clip=1`) and no longer relaxes the iterate by default
  (`damping=1`, was `0.5`). This matches the reference implementation. The
  samples are the same; the number of DEER iterations per block can change
  (#19).
- `DEER.solve`, `DEER.deer_update!` and `DEER.deer_update` also default to
  `jacobian_clip=1`, was `Inf`. With one-probe `:stoch_diag` estimates on
  correlated targets, the unclipped solve could run far past `T` iterations
  without converging. Pass `jacobian_clip=Inf` for the old behaviour (#84).

### Deprecated

- The `damping` keyword of `ParallelMALASampler`, `DEER.solve` and
  `DEER.deer_update`. Use `jacobian_damping` and `jacobian_clip` instead (#19).

### Removed

- Turing/DynamicPPL support (#74). `DynamicPPLExt` and the
  `DensityModel(::DynamicPPL.Model)` constructor are gone, since DynamicPPL
  models cannot run on the GPU. Use ParallelMCMC 0.2 for Turing models, or wrap
  the log-density in a `LogDensityProblems` object or a plain `DensityModel`.
- `MALA.run_mala_sequential_taped`, `MALA.mala_accept_indicator` and
  `MALA.mala_step_full`. Nothing in the package called them; they now live in
  the test suite as references. Use `MALA.mala_step_taped` or
  `MALA.mala_step_with_logα` instead.
- `pmcmc_dot` and `pmcmc_dotsum`, with their Enzyme rules. Use `dot` and
  `sum(A .* B)`. With runtime activity, Enzyme differentiates `sum(A .* B)` on
  `CuArray`s in both modes, and reverse mode also handles `dot`.
- `AdaptiveMALASampler`'s `n_warmup` keyword and the `discard_warmup` keyword
  of `sample`. Use `num_warmup`, and `discard_initial=0` to keep the warmup.
  Passing either keyword to `sample` with an `AdaptiveMALASampler` throws an
  `ArgumentError`, since `sample` would otherwise ignore it.

## [0.2.0] - 2026-06-29

### Changed

- **FlexiChains is now the default (and only built-in) chain type.**
  `sample(model, sampler, N; chain_type=...)` returns a
  `FlexiChains.FlexiChain` instead of an `MCMCChains.Chains`. Use
  `chain_type=SymChain` for `Symbol`-keyed chains or `chain_type=VNChain` for
  `VarName`-keyed chains (#44).
- DynamicPPL-backed models must use `VNChain`; requesting `SymChain` for a
  DynamicPPL model now throws an `ArgumentError` (#44).
- `param_names` handling is more forgiving: user-supplied names are wrapped in
  `FlexiChains.Parameter` automatically, `Symbol` names are upgraded to
  `VarName`s when a `VNChain` is requested, and better default names are
  generated when none are supplied (#44).
- `DynamicPPL` compat bumped to `0.41.6, 0.42` (#44).

### Added

- `FlexiChains` dependency; `DynamicPPLExt` now also loads on `FlexiChains`
  (#44).

### Removed

- `MCMCChains` dependency. Chains are now built entirely on FlexiChains; there
  is no longer any MCMCChains output (#44).

## [0.1.0] - 2026-06-17

### Added

- GPU support for DEER-based parallel sampling, including a dedicated guide
  (`docs/src/15-gpu.md`) and a Bayesian logistic-regression GPU example.
- `EnzymeExt` extension providing backend-specific reverse-mode Enzyme rules
  for the `pmcmc_*` wrappers, which work around the CUDA gc-transition abort
  Enzyme hits when differentiating matmul/reductions on GPU.
- Exported `pmcmc_matmul`, `pmcmc_dot`, and `pmcmc_dotsum` — `Base`-equivalent
  wrappers with stable function identities so the `EnzymeExt` AD rules fire.
  Use these in model code that must run Enzyme on GPU.
- Per-backend HVP strategy dispatch (`ForwardOnGrad` / `ReverseOnGrad`):
  forward-on-gradient for forward-capable backends (`AutoEnzyme`,
  `AutoForwardDiff`, forward Mooncake) and reverse-on-gradient routing for
  `AutoMooncake`, `AutoZygote`, `AutoReverseDiff`, and `AutoTracker`.
- DynamicPPL-backed `DensityModel`s now map samples back to the original
  (possibly constrained) parameter space, with names taken directly from the
  Turing model. This works correctly for distributions whose dimension changes
  under linking (e.g. `Dirichlet`, `LKJ`, `product_distribution` with
  `NamedTuple` keys).
- Chains from Turing models now expose `:logjoint`, `:logprior`, and
  `:loglikelihood` as separate columns.
- `hvp` keyword argument is now forwarded through the `LogDensityProblems`-based
  `DensityModel` constructor.
- Test coverage for GPU AD-HVP, GPU MALA, GPU performance, owned-matmul AD
  rules, and a Zygote backend.

### Changed

- `DifferentiationInterface` is now the single user-facing entry point into AD.
  Backends are passed as `ADTypes` AD types and HVP routing is resolved
  statically via singleton-trait dispatch, making the AD-HVP fallback
  type-stable.
- Enzyme is now an optional dependency loaded through `EnzymeExt` rather than a
  hard dependency; `Enzyme` compat bumped to `0.13.146`.
- `DynamicPPL` compat bumped to `0.40.6, 0.41`.
- Parameter names for Turing models are now derived by reevaluating the model
  via `DynamicPPL.ParamsWithStats` rather than extracted heuristically at
  construction time. The `param_names` field on `DensityModel` is no longer
  populated by the DynamicPPL convenience constructor.
- `model.logdensity` and `model.grad_logdensity` constructed from a
  `LogDensityProblems` object are now `LogDensityProblemPrimal` /
  `LogDensityProblemGradient` callable structs rather than anonymous closures.
  Calling behaviour is unchanged; only the concrete type differs.

### Removed

- `DEER.DEFAULT_BACKEND` / `DEFAULT_HVP_BACKEND` and the old default-Enzyme
  machinery. **`backend` is now a required keyword argument on
  `ParallelMALASampler`** — there is no implicit default. To reproduce the
  previous behaviour, load `Enzyme` and pass
  `backend=AutoEnzyme(; mode=Enzyme.Forward, function_annotation=Enzyme.Duplicated)`.
- Heuristic prior-based parameter-name extraction (`_try_extract_param_names`)
  and its warning fallback for dimension-changing bijectors.

## [0.0.1]

- Initial release.
