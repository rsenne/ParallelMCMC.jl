module GPUChains

using Test
using Random
using ParallelMCMC
using CUDA: CUDA

# `CUDA.functional()` only checks that the library loads, so try an allocation.
const CUDA_AVAILABLE = try
    CUDA.CuArray([1.0f0])
    true
catch
    false
end

if !CUDA_AVAILABLE
    @info "No CUDA GPU detected, skipping the GPU chain tests."
else
    logp(x) = -sum(abs2, x) / 2
    gradlogp(x) = -x
    hvp(x, v) = -v

    # Broadcasting a `CuArray` sample into the chain's host matrix used to fail at the
    # end of `sample`.
    @testset "FlexiChain from CuArray samples with $(nameof(typeof(s)))" for (s, kw) in (
        (MALASampler(0.5f0), (;)),
        (AdaptiveMALASampler(0.5f0), (; num_warmup=16)),
        # A callback sends ParallelMALASampler through the step loop and `bundle_samples`.
        (ParallelMALASampler(0.5f0; T=16), (; callback=Returns(nothing))),
    )
        D, N = 3, 64
        model = DensityModel(logp, gradlogp, D; hvp=hvp)
        x0 = CUDA.zeros(Float32, D)
        raw = sample(
            MersenneTwister(7),
            model,
            s,
            N;
            chain_type=Any,
            initial_params=x0,
            progress=false,
            kw...,
        )
        chain = sample(
            MersenneTwister(7), model, s, N; initial_params=x0, progress=false, kw...
        )
        @test reduce(hcat, vec(chain[:x])) == reduce(hcat, [Array(t.x) for t in raw])
    end
end

end # module GPUChains
