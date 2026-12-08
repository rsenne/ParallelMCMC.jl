# The chain's matrix is on the host, and a device sample such as a `CuArray` cannot be
# broadcast into it, so the samplers copy each one over first.
_on_host(x::AbstractArray) = needs_host_staging(x) ? Array(x) : x

function _construct_flexichain(
    ::Type{TKey},
    vals::AbstractMatrix{<:Real},
    internals::NamedTuple,
    param_names::Any,
    model::DensityModel;
    discard_initial::Integer=0,
    thinning::Integer=1,
) where {TKey}
    # Wrap user-supplied names in `Parameter`. This allows people to specify, e.g.,
    # `param_names=(:x, :y, :z=>(2,))` without faffing with `Parameter` themselves. Also
    # 'upgrade' symbol parameter names to VarNames if the user requested a VNChain.
    to_parameter(vn::VarName) = FlexiChains.Parameter(vn)
    to_parameter(s::Symbol) = FlexiChains.Parameter(TKey <: VarName ? VarName{s}() : s)

    N, D = size(vals)

    if param_names === nothing
        param_names = model.param_names
    end
    wrapped_param_names = if param_names === nothing
        # Wasn't defined either as `param_names` or `model.param_names`, so make some up
        (to_parameter(:x) => (D,),)
    else
        map(param_names) do n
            if n isa Pair
                to_parameter(n.first) => n.second
            elseif n isa TKey || n isa Symbol
                to_parameter(n)
            else
                throw(
                    ArgumentError(
                        "param_names must be a collection of Pairs, Symbols, or $TKey, got $(typeof(n))",
                    ),
                )
            end
        end
    end

    # Number iterations as AbstractMCMC counts steps, with the initial point as step 1.
    first_iter = Int(discard_initial) + 1
    iter_indices = if thinning == 1
        first_iter:(first_iter + N - 1)
    else
        range(first_iter; step=Int(thinning), length=N)
    end

    arr = reshape(vals, N, 1, D)
    param_chain = FlexiChains.FlexiChain{TKey}(
        arr, Tuple(wrapped_param_names); iter_indices
    )

    isempty(internals) && return param_chain

    #=
    The internals have mixed element types (e.g. `Bool` for `accepted`/`is_warmup`,
    `FP` for `logp`), so they cannot share a single stacked array without widening.
    Store each in its own column via the dict-of-arrays constructor, which preserves
    the natural element type (see issue #49), then merge with the parameters.
    =#
    extras = OrderedDict{FlexiChains.ParameterOrExtra{<:TKey},AbstractArray}(
        FlexiChains.Extra(name) => internals[name] for name in keys(internals)
    )
    extra_chain = FlexiChains.FlexiChain{TKey}(N, 1, extras; iter_indices)

    return merge(param_chain, extra_chain)
end
