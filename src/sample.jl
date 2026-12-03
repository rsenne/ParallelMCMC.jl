#= `sample` on a `DensityModel` returns a `VNChain` unless `chain_type` says
otherwise. AbstractMCMC's own default is `Any`, which hands back the raw
transition vector; pass `chain_type=Any` to get that. =#
function AbstractMCMC.sample(
    rng::Random.AbstractRNG,
    model::DensityModel,
    sampler::Union{MALASampler,AdaptiveMALASampler,ParallelMALASampler},
    N_or_isdone;
    chain_type::Type=VNChain,
    kwargs...,
)
    return AbstractMCMC.mcmcsample(
        rng,
        model,
        sampler,
        N_or_isdone;
        chain_type,
        _warmup_kwargs(sampler, N_or_isdone; kwargs...)...,
    )
end

#= `AdaptiveMALASampler` defaults to 1000 warmup transitions after the initial
point, so discarding everything before the tuned step size takes
`num_warmup + 1` samples. AbstractMCMC's own default,
`discard_initial = num_warmup`, would keep the last warmup transition as the
first draw. =#
_warmup_kwargs(::Union{MALASampler,ParallelMALASampler}, _; kwargs...) = kwargs
function _warmup_kwargs(
    ::AdaptiveMALASampler,
    N;
    num_warmup::Union{Nothing,Int}=nothing,
    discard_initial::Union{Nothing,Int}=nothing,
    initial_state=nothing,
    kwargs...,
)
    haskey(kwargs, :discard_warmup) && throw(
        ArgumentError(
            "`discard_warmup` was removed: `sample` now discards the warmup of an " *
            "`AdaptiveMALASampler` by default. Pass `discard_initial=0` to keep it.",
        ),
    )
    haskey(kwargs, :n_warmup) && throw(
        ArgumentError("`n_warmup` was removed. Pass `num_warmup` to `sample` instead.")
    )
    # A resumed chain carries on with the warmup its state was started with.
    if initial_state !== nothing
        num_warmup in (nothing, 0) || throw(
            ArgumentError(
                "`num_warmup` cannot be combined with `initial_state`: the state " *
                "already holds its warmup length and continues it.",
            ),
        )
        discard_initial = something(discard_initial, 0)
        return (; num_warmup=0, discard_initial, initial_state, kwargs...)
    end
    if num_warmup === nothing
        num_warmup = 1000
        #= The warmup is the initial point plus `num_warmup` transitions. Reject a
        default warmup that fills the whole chain, and say the 1000 is a default. =#
        if discard_initial !== nothing && N isa Integer
            nsteps = get(kwargs, :thinning, 1) * (N - 1) + discard_initial + 1
            nsteps > num_warmup + 1 || throw(
                ArgumentError(
                    "`sample` defaults to `num_warmup=$num_warmup`, which leaves no " *
                    "draws after warmup in the $nsteps steps this chain takes with " *
                    "`discard_initial=$discard_initial`. Pass `num_warmup` explicitly.",
                ),
            )
        end
    end
    discard_initial = something(discard_initial, num_warmup > 0 ? num_warmup + 1 : 0)
    return (; num_warmup, discard_initial, kwargs...)
end

function AbstractMCMC.sample(
    rng::Random.AbstractRNG,
    model::DensityModel,
    sampler::Union{MALASampler,AdaptiveMALASampler,ParallelMALASampler},
    parallel::AbstractMCMC.AbstractMCMCEnsemble,
    N::Integer,
    nchains::Integer;
    chain_type::Type=VNChain,
    kwargs...,
)
    cache = sampler isa ParallelMALASampler ? SampleCache() : nothing
    return with(SAMPLE_CACHE => cache) do
        return AbstractMCMC.mcmcsample(
            rng,
            model,
            sampler,
            parallel,
            N,
            nchains;
            chain_type,
            _warmup_kwargs(sampler, N; kwargs...)...,
        )
    end
end
