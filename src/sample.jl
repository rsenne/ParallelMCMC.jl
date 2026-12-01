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
        rng, model, sampler, N_or_isdone; chain_type, _warmup_kwargs(sampler; kwargs...)...
    )
end

#= `AdaptiveMALASampler` adapts only in `step_warmup`, so it defaults to 1000
warmup transitions. The initial point comes from `step_warmup` too, so
discarding everything before the tuned step size takes `num_warmup + 1`
samples. AbstractMCMC's own default, `discard_initial = num_warmup`, would keep
the last warmup transition as the first draw. =#
_warmup_kwargs(::Union{MALASampler,ParallelMALASampler}; kwargs...) = kwargs
function _warmup_kwargs(
    ::AdaptiveMALASampler;
    num_warmup::Int=1000,
    discard_initial::Int=num_warmup > 0 ? num_warmup + 1 : 0,
    kwargs...,
)
    haskey(kwargs, :discard_warmup) && throw(
        ArgumentError(
            "`discard_warmup` was removed: `sample` now discards the warmup of an " *
            "`AdaptiveMALASampler` by default. Pass `discard_initial=0` to keep it.",
        ),
    )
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
            _warmup_kwargs(sampler; kwargs...)...,
        )
    end
end
