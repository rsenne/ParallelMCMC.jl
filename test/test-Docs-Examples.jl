module DocsExamples

using Test
using Random
using LinearAlgebra
using Statistics
using ParallelMCMC
using ADTypes
using ForwardDiff
using Zygote

# "The example model"
const D = 50
const N = 1000
rng = MersenneTwister(0)
β_true = randn(rng, Float32, D)
X_cpu = randn(rng, Float32, N, D)
y_cpu = Float32.(rand(rng, N) .< 1 ./ (1 .+ exp.(-(X_cpu * β_true))))

softplus(z) = max(z, zero(z)) + log1p(exp(-abs(z)))
sigmoid(z) = 1 / (1 + exp(-z))

# "Hand-written derivatives", with `Array`s for `CuArray`s
const X = X_cpu
const y = y_cpu

logp(β) = (z=X * β; sum(y .* z .- softplus.(z)) - sum(abs2, β) / 2)
gradlogp(β) = X' * (y .- sigmoid.(X * β)) .- β
hvp(β, v) = (s=sigmoid.(X * β); -(X' * (s .* (1 .- s) .* (X * v))) .- v)

function logp_batch(B)
    Z = X * B
    return vec(sum(y .* Z .- softplus.(Z); dims=1)) .- vec(sum(abs2, B; dims=1)) ./ 2
end
gradlogp_batch(B) = X' * (y .- sigmoid.(X * B)) .- B
hvp_batch(B, V) = (S=sigmoid.(X * B); -(X' * (S .* (1 .- S) .* (X * V))) .- V)

# docs/src/12-models.md, "Value, gradient, and HVP in one call"
function value_grad_hvp_batch(B, V)
    Z = X * B
    S = sigmoid.(Z)
    lp = vec(sum(y .* Z .- softplus.(Z); dims=1)) .- vec(sum(abs2, B; dims=1)) ./ 2
    G = X' * (y .- S) .- B
    Hv = -(X' * (S .* (1 .- S) .* (X * V))) .- V
    return lp, G, Hv
end

draws(chain) = reduce(hcat, vec(chain[:x]))

# The page uses `T=1024`; a shorter block keeps the test fast on the CPU.
const T_TEST = 64
const NSAMP = 256

@testset "GPU page example on the CPU" begin
    model = DensityModel(
        logp,
        gradlogp,
        D;
        hvp=hvp,
        logdensity_batch=logp_batch,
        grad_logdensity_batch=gradlogp_batch,
        hvp_batch=hvp_batch,
    )
    sampler = ParallelMALASampler(0.005f0; T=T_TEST, maxiter=1_000)
    chain = sample(
        MersenneTwister(1), model, sampler, NSAMP; initial_params=zeros(Float32, D)
    )
    ref = draws(chain)
    @test size(ref) == (D, NSAMP)
    @test eltype(ref) == Float32
    @test all(isfinite, ref)

    # The page's fit check, on the second half of the chain.
    β_post = vec(mean(ref[:, (NSAMP ÷ 2 + 1):end]; dims=2))
    @test norm(β_post - β_true) / norm(β_true) < 0.3

    @testset "HVP from $(nameof(typeof(b)))" for b in (AutoForwardDiff(), AutoZygote())
        model_ad = DensityModel(
            logp,
            gradlogp,
            D;
            logdensity_batch=logp_batch,
            grad_logdensity_batch=gradlogp_batch,
        )
        sampler_ad = ParallelMALASampler(0.005f0; T=T_TEST, maxiter=1_000, backend=b)
        chain_ad = sample(
            MersenneTwister(1),
            model_ad,
            sampler_ad,
            NSAMP;
            initial_params=zeros(Float32, D),
        )
        @test isapprox(draws(chain_ad), ref; atol=1e-3)
    end

    @testset "value_grad_hvp_batch" begin
        model_fused = DensityModel(
            logp,
            gradlogp,
            D;
            hvp=hvp,
            logdensity_batch=logp_batch,
            value_grad_hvp_batch=value_grad_hvp_batch,
        )
        chain_fused = sample(
            MersenneTwister(1),
            model_fused,
            sampler,
            NSAMP;
            initial_params=zeros(Float32, D),
        )
        @test isapprox(draws(chain_fused), ref; atol=1e-3)
    end
end

end # module DocsExamples
