using Test
using Random
using LinearAlgebra
using Statistics
using FlexiChains

using ParallelMCMC
const MALA_iface = ParallelMCMC.MALA

logp_iface(x) = -0.5 * dot(x, x)
gradlogp_iface(x) = -x

@testset "AbstractMCMC interface" begin
    @testset "DensityModel construction" begin
        m = DensityModel(logp_iface, gradlogp_iface, 3)
        @test m isa ParallelMCMC.AbstractMCMC.AbstractModel
        @test m.dim == 3
        @test m.logdensity([0.0, 0.0, 0.0]) == 0.0
        @test m.grad_logdensity([1.0, 2.0, 3.0]) == [-1.0, -2.0, -3.0]
    end

    @testset "MALASampler construction" begin
        s = MALASampler(0.1)
        @test s isa ParallelMCMC.AbstractMCMC.AbstractSampler
        @test s.epsilon == 0.1
    end

    @testset "initial step draws from rng" begin
        rng = MersenneTwister(42)
        model = DensityModel(logp_iface, gradlogp_iface, 5)
        sampler = MALASampler(0.1)

        transition, state = ParallelMCMC.AbstractMCMC.step(rng, model, sampler)

        @test transition isa MALATransition
        @test state isa MALAState
        @test length(transition.x) == 5
        @test length(state.x) == 5
        @test transition.logp == logp_iface(transition.x)
        @test state.logp == transition.logp
        @test transition.accepted == true
        @test state.workspace isa MALA_iface.MALAWorkspace
    end

    @testset "initial step respects initial_params" begin
        rng = MersenneTwister(42)
        model = DensityModel(logp_iface, gradlogp_iface, 3)
        sampler = MALASampler(0.1)
        x0 = [1.0, 2.0, 3.0]

        transition, state = ParallelMCMC.AbstractMCMC.step(
            rng, model, sampler; initial_params=x0
        )

        @test transition.x == x0
        @test state.x == x0
        @test transition.logp == logp_iface(x0)
    end

    @testset "initial step does not mutate initial_params" begin
        rng = MersenneTwister(42)
        model = DensityModel(logp_iface, gradlogp_iface, 3)
        sampler = MALASampler(0.1)
        x0 = [1.0, 2.0, 3.0]
        x0_copy = copy(x0)

        ParallelMCMC.AbstractMCMC.step(rng, model, sampler; initial_params=x0)
        @test x0 == x0_copy
    end

    @testset "subsequent step produces valid transition" begin
        rng = MersenneTwister(42)
        model = DensityModel(logp_iface, gradlogp_iface, 4)
        sampler = MALASampler(0.1)

        t1, s1 = ParallelMCMC.AbstractMCMC.step(rng, model, sampler)
        t2, s2 = ParallelMCMC.AbstractMCMC.step(rng, model, sampler, s1)

        @test t2 isa MALATransition
        @test s2 isa MALAState
        @test length(t2.x) == 4
        @test t2.accepted isa Bool
        @test isfinite(t2.logp)
        @test s2.x == t2.x
        @test s2.logp == t2.logp
        @test s2.workspace === s1.workspace
    end

    @testset "step determinism with fixed rng" begin
        model = DensityModel(logp_iface, gradlogp_iface, 3)
        sampler = MALASampler(0.2)

        rng1 = MersenneTwister(999)
        t1a, s1a = ParallelMCMC.AbstractMCMC.step(rng1, model, sampler)
        t1b, s1b = ParallelMCMC.AbstractMCMC.step(rng1, model, sampler, s1a)

        rng2 = MersenneTwister(999)
        t2a, s2a = ParallelMCMC.AbstractMCMC.step(rng2, model, sampler)
        t2b, s2b = ParallelMCMC.AbstractMCMC.step(rng2, model, sampler, s2a)

        @test t1a.x == t2a.x
        @test t1b.x == t2b.x
        @test t1b.accepted == t2b.accepted
    end

    @testset "rejection preserves logp from state" begin
        model = DensityModel(logp_iface, gradlogp_iface, 3)
        sampler = MALASampler(0.5)

        # Run enough steps to hit a rejection
        rng = MersenneTwister(12345)
        _, state = ParallelMCMC.AbstractMCMC.step(rng, model, sampler)

        found_rejection = false
        for _ in 1:500
            t, state_new = ParallelMCMC.AbstractMCMC.step(rng, model, sampler, state)
            if !t.accepted
                # On rejection, x doesn't move and logp should match prior state
                @test t.x == state.x
                @test t.logp == state.logp
                found_rejection = true
                break
            end
            state = state_new
        end
        @test found_rejection
    end

    @testset "sample() runs end-to-end" begin
        model = DensityModel(logp_iface, gradlogp_iface, 3)
        sampler = MALASampler(0.1)

        chain = sample(model, sampler, 100; progress=false)
        @test chain isa VNChain
        @test FlexiChains.niters(chain) == 100
    end

    @testset "sample() with chain_type=Chains" begin
        model = DensityModel(logp_iface, gradlogp_iface, 2)
        sampler = MALASampler(0.15)

        chain = sample(model, sampler, 200; chain_type=VNChain, progress=false)

        @test chain isa VNChain
        @test FlexiChains.niters(chain) == 200

        # Parameter columns present
        @test only(FlexiChains.parameters(chain)) == @vn(x)

        # Internal columns present
        @test Set(FlexiChains.extras(chain)) == Set(FlexiChains.Extra.([:logp, :accepted]))

        # logp values should be finite
        @test all(isfinite, chain[:logp])

        # accepted is stored with its natural `Bool` type (issue #49)
        acc = chain[:accepted]
        @test eltype(acc) === Bool
        @test all(a -> a == false || a == true, acc)
    end

    @testset "chain element type follows sampler precision" begin
        # Scalar param names so `chain[:a]` is a scalar-valued column whose eltype is the
        # numeric type directly (a vector-valued param would nest inside a `Vector`).
        model = DensityModel(logp_iface, gradlogp_iface, 2)

        @testset "Float32 sampler → Float32 chain" begin
            sampler = MALASampler(0.1f0)
            @test sampler.epsilon isa Float32
            chain = sample(
                MersenneTwister(1),
                model,
                sampler,
                50;
                chain_type=SymChain,
                progress=false,
                param_names=[:a, :b],
            )
            @test eltype(chain[:a]) === Float32
            @test eltype(chain[:b]) === Float32
            @test eltype(chain[:logp]) === Float32
            @test eltype(chain[:accepted]) === Bool
        end

        @testset "Float64 sampler → Float64 chain" begin
            sampler = MALASampler(0.1)
            chain = sample(
                MersenneTwister(1),
                model,
                sampler,
                50;
                chain_type=SymChain,
                progress=false,
                param_names=[:a, :b],
            )
            @test eltype(chain[:a]) === Float64
            @test eltype(chain[:logp]) === Float64
        end
    end

    @testset "sample() with custom param_names" begin
        model = DensityModel(logp_iface, gradlogp_iface, 2)
        sampler = MALASampler(0.15)

        @testset "with scalar-valued symbols" begin
            chain = sample(
                model,
                sampler,
                50;
                chain_type=SymChain,
                progress=false,
                param_names=[:mu, :sigma],
            )

            @test chain isa SymChain
            @test FlexiChains.parameters(chain) == [:mu, :sigma]
        end

        @testset "symbol param names and VarName chain" begin
            chain = sample(
                model,
                sampler,
                50;
                chain_type=VNChain,
                progress=false,
                param_names=[:mu, :sigma],
            )

            @test chain isa VNChain
            @test FlexiChains.parameters(chain) == [@vn(mu), @vn(sigma)]
        end

        @testset "with vector-valued symbols" begin
            chain = sample(
                model,
                sampler,
                50;
                chain_type=SymChain,
                progress=false,
                param_names=[:param => (2,)],
            )

            @test chain isa SymChain
            @test FlexiChains.parameters(chain) == [:param]
            @test size(chain[:param, stack = true]) == (50, 1, 2)
        end

        @testset "with vector-valued varnames" begin
            chain = sample(
                model,
                sampler,
                50;
                chain_type=VNChain,
                progress=false,
                param_names=[@vn(param) => (2,)],
            )

            @test chain isa VNChain
            @test FlexiChains.parameters(chain) == [@vn(param)]
            @test size(chain[@vn(param), stack = true]) == (50, 1, 2)
        end
    end

    @testset "invalid param_names throws" begin
        model = DensityModel(logp_iface, gradlogp_iface, 2)
        @test_throws "param_names must be a collection" sample(
            model,
            MALASampler(0.15),
            50;
            chain_type=SymChain,
            progress=false,
            param_names=["mu", "sigma"],
        )
    end

    @testset "model.param_names used when sample() omits param_names" begin
        # Constructing the model with `param_names` and then calling `sample` *without*
        # the `param_names` keyword should fall back to `model.param_names`.
        model = DensityModel(logp_iface, gradlogp_iface, 2; param_names=[:mu, :sigma])
        sampler = MALASampler(0.15)

        @testset "SymChain" begin
            chain = sample(model, sampler, 50; chain_type=SymChain, progress=false)
            @test chain isa SymChain
            @test FlexiChains.parameters(chain) == [:mu, :sigma]
        end

        @testset "VNChain" begin
            chain = sample(model, sampler, 50; chain_type=VNChain, progress=false)
            @test chain isa VNChain
            @test FlexiChains.parameters(chain) == [@vn(mu), @vn(sigma)]
        end
    end

    @testset "stationary distribution via sample()" begin
        D = 3
        model = DensityModel(logp_iface, gradlogp_iface, D)
        sampler = MALASampler(0.3)

        chain = sample(
            MersenneTwister(2025),
            model,
            sampler,
            20_000;
            chain_type=VNChain,
            progress=false,
        )

        burn = 3_000
        post = Array(chain)[burn:end, :, :]  # (N-burn) × D

        mu = vec(mean(post; dims=1))
        @test maximum(abs.(mu)) < 0.1

        vars = vec(var(post; dims=1))
        @test maximum(abs.(vars .- 1.0)) < 0.15
    end

    @testset "num_warmup drops the same steps for every sampler" begin
        model = DensityModel(logp_iface, gradlogp_iface, 2; hvp=(x, v) -> -v)
        iters(chain) = collect(parent(FlexiChains.iter_indices(chain)))
        samplers = (
            MALASampler(0.2), AdaptiveMALASampler(0.2), ParallelMALASampler(0.2; T=8)
        )
        for sampler in samplers
            kw = (; initial_params=zeros(2), progress=false)
            chain = sample(MersenneTwister(16), model, sampler, 10; num_warmup=20, kw...)
            @test iters(chain) == 22:31

            # The kept draws are the last 10 of the run that keeps everything.
            full = sample(
                MersenneTwister(16),
                model,
                sampler,
                31;
                num_warmup=20,
                discard_initial=0,
                kw...,
            )
            @test vec(chain[:logp]) == vec(full[:logp])[22:31]

            chain = sample(MersenneTwister(16), model, sampler, 10; num_warmup=0, kw...)
            @test iters(chain) == 1:10
        end
    end
end
