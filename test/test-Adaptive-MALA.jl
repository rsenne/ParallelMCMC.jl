using Test
using Random
using LinearAlgebra
using Statistics
using FlexiChains

using ParallelMCMC
isdefined(@__MODULE__, :TestUtils) || include("utils.jl")
using .TestUtils
const MALA = ParallelMCMC.MALA

logp_adapt(x) = -0.5 * dot(x, x)
gradlogp_adapt(x) = -x

@testset "mala_step_with_logα returns same x_next and accepted as mala_step_full" begin
    rng = MersenneTwister(1)
    D = 4
    for _ in 1:20
        x = randn(rng, D)
        ξ = randn(rng, D)
        u = rand(rng) * 0.999 + 1e-15

        x1, a1 = mala_step_full(logp_adapt, gradlogp_adapt, x, 0.1, ξ, u)
        x2, a2, logα = MALA.mala_step_with_logα(logp_adapt, gradlogp_adapt, x, 0.1, ξ, u)

        @test x1 == x2
        @test a1 == a2
        @test isfinite(logα)
        # When accepted logα ≥ log(u), when rejected logα < log(u)
        @test a2 == (log(u) < logα)
    end
end

@testset "mala_step_with_logα! matches allocating wrapper" begin
    rng = MersenneTwister(2)
    D = 4
    x = randn(rng, D)
    ξ = randn(rng, D)
    u = rand(rng)

    x_ref, accepted_ref, logα_ref = MALA.mala_step_with_logα(
        logp_adapt, gradlogp_adapt, x, 0.1, ξ, u
    )

    ws = MALA.MALAWorkspace(x)
    x_next = similar(x)
    x_out, accepted, logα = MALA.mala_step_with_logα!(
        x_next, ws, logp_adapt, gradlogp_adapt, x, 0.1, ξ, u
    )

    @test x_out === x_next
    @test x_next == x_ref
    @test accepted == accepted_ref
    @test logα ≈ logα_ref
end

@testset "AdaptiveMALASampler construction" begin
    s = AdaptiveMALASampler(0.1)
    @test s isa ParallelMCMC.AbstractMCMC.AbstractSampler
    @test s.epsilon_init == 0.1
    @test s.target_accept ≈ 0.574
    @test s.gamma ≈ 0.05
    @test s.t0 ≈ 10.0
    @test s.kappa ≈ 0.75
    @test s.cholM === nothing

    s2 = AdaptiveMALASampler(0.05; target_accept=0.65)
    @test s2.target_accept ≈ 0.65
end

@testset "AdaptiveMALASampler initial step" begin
    rng = MersenneTwister(42)
    model = DensityModel(logp_adapt, gradlogp_adapt, 3)
    sampler = AdaptiveMALASampler(0.1)

    trans, state = ParallelMCMC.AbstractMCMC.step(rng, model, sampler; num_warmup=10)

    @test trans isa AdaptiveMALATransition
    @test state isa AdaptiveMALAState
    @test length(trans.x) == 3
    @test isfinite(trans.logp)
    @test trans.step_size == sampler.epsilon_init
    @test trans.is_warmup == true
    @test state.step == 0
    @test state.num_warmup == 10
    @test state.epsilon == sampler.epsilon_init
    @test state.epsilon_bar == sampler.epsilon_init
    @test state.workspace isa MALA.MALAWorkspace

    # Without warmup the initial point is an ordinary sample.
    trans0, state0 = ParallelMCMC.AbstractMCMC.step(MersenneTwister(42), model, sampler)
    @test trans0.is_warmup == false
    @test state0.num_warmup == 0
end

@testset "AdaptiveMALASampler initial step respects initial_params" begin
    rng = MersenneTwister(7)
    model = DensityModel(logp_adapt, gradlogp_adapt, 2)
    sampler = AdaptiveMALASampler(0.1)
    x0 = [1.0, -1.0]
    x0_copy = copy(x0)

    trans, state = ParallelMCMC.AbstractMCMC.step(rng, model, sampler; initial_params=x0)

    @test x0 == x0_copy   # not mutated
    @test trans.x == x0
end

@testset "step counter increments during warmup" begin
    rng = MersenneTwister(5)
    model = DensityModel(logp_adapt, gradlogp_adapt, 2)
    sampler = AdaptiveMALASampler(0.05)

    _, state = ParallelMCMC.AbstractMCMC.step(rng, model, sampler; num_warmup=10)

    for expected_step in 1:5
        _, state = ParallelMCMC.AbstractMCMC.step_warmup(rng, model, sampler, state)
        @test state.step == expected_step
    end
end

@testset "step size changes during warmup but freezes after" begin
    rng = MersenneTwister(11)
    model = DensityModel(logp_adapt, gradlogp_adapt, 3)
    n_w = 20
    sampler = AdaptiveMALASampler(0.1)

    _, state = ParallelMCMC.AbstractMCMC.step(rng, model, sampler; num_warmup=n_w)

    epsilons_warmup = Float64[]
    for _ in 1:n_w
        t, state = ParallelMCMC.AbstractMCMC.step_warmup(rng, model, sampler, state)
        push!(epsilons_warmup, t.step_size)
        @test t.is_warmup == true
    end

    # At least some epsilon change during warmup
    @test !all(==(epsilons_warmup[1]), epsilons_warmup)

    # First post-warmup step: is_warmup should be false, step_size should be frozen ε̄
    epsilon_bar_final = state.epsilon_bar
    t_post, state_post = ParallelMCMC.AbstractMCMC.step(rng, model, sampler, state)
    @test t_post.is_warmup == false
    @test t_post.step_size ≈ epsilon_bar_final

    # Subsequent post-warmup steps keep the same step_size
    _, state_post2 = ParallelMCMC.AbstractMCMC.step(rng, model, sampler, state_post)
    @test state_post2.epsilon_bar ≈ epsilon_bar_final
end

@testset "adapted step size targets acceptance rate" begin
    D = 5
    model = DensityModel(logp_adapt, gradlogp_adapt, D)
    n_w = 2_000
    sampler = AdaptiveMALASampler(0.5; target_accept=0.574)

    # Use a single persistent RNG throughout warmup and post-warmup.
    rng = MersenneTwister(42)
    _, state = ParallelMCMC.AbstractMCMC.step(rng, model, sampler; num_warmup=n_w)
    for _ in 1:n_w
        _, state = ParallelMCMC.AbstractMCMC.step_warmup(rng, model, sampler, state)
    end

    #=
    After warmup, ε̄ should yield acceptance near target.
    Run 500 post-warmup steps and measure actual rate.
    =#
    n_accept = 0
    for _ in 1:500
        t, state = ParallelMCMC.AbstractMCMC.step(rng, model, sampler, state)
        n_accept += t.accepted
    end
    accept_rate = n_accept / 500

    @test 0.35 < accept_rate < 0.80   # wide tolerance; adaptation is approximate
end

@testset "NaN log-density at a proposal does not poison the step size" begin
    # Standard normal, but the log-density and gradient are NaN for x[1] > 2.5.
    lp_nan(x) = x[1] > 2.5 ? NaN : logp_adapt(x)
    glp_nan(x) = x[1] > 2.5 ? fill(NaN, length(x)) : gradlogp_adapt(x)
    model = DensityModel(lp_nan, glp_nan, 2)
    sampler = AdaptiveMALASampler(1.0)
    n_w = 500

    rng = MersenneTwister(1)
    _, state = ParallelMCMC.AbstractMCMC.step(
        rng, model, sampler; initial_params=zeros(2), num_warmup=n_w
    )
    # With this seed the chain proposes into the NaN region within the first ~15 steps.
    states = map(1:n_w) do _
        state = ParallelMCMC.AbstractMCMC.step_warmup(rng, model, sampler, state)[2]
    end
    @test all(s -> isfinite(s.epsilon) && s.epsilon > 0, states)
    @test all(s -> isfinite(s.epsilon_bar) && s.epsilon_bar > 0, states)
    @test all(s -> isfinite(s.H_bar), states)
    @test all(s -> isfinite(s.logp), states)

    # The single NaN-α update counts as zero acceptance, like a rejection.
    ε, ε_bar, H_bar = ParallelMCMC._dual_average_update(1.0, 1.0, 0.0, 1, NaN, sampler)
    ε0, ε_bar0, H_bar0 = ParallelMCMC._dual_average_update(1.0, 1.0, 0.0, 1, -Inf, sampler)
    @test (ε, ε_bar, H_bar) == (ε0, ε_bar0, H_bar0)
end

@testset "sample() end-to-end with AdaptiveMALASampler" begin
    model = DensityModel(logp_adapt, gradlogp_adapt, 2)
    sampler = AdaptiveMALASampler(0.2)

    chain = sample(MersenneTwister(1), model, sampler, 100; num_warmup=50, progress=false)
    @test chain isa VNChain
    @test FlexiChains.niters(chain) == 100
    # Warmup is discarded, so every draw uses the tuned step size.
    @test !any(chain[:is_warmup])
    @test all(==(first(chain[:step_size])), chain[:step_size])
    @test first(chain[:step_size]) != sampler.epsilon_init

    # `num_warmup` defaults to 1000.
    chain = sample(MersenneTwister(1), model, sampler, 10; progress=false)
    @test FlexiChains.niters(chain) == 10
    @test !any(chain[:is_warmup])
    @test first(chain[:step_size]) != sampler.epsilon_init
end

@testset "sample() runs the initial point, num_warmup adaptive steps, then N fixed ones" begin
    AbstractMCMC = ParallelMCMC.AbstractMCMC
    model = DensityModel(logp_adapt, gradlogp_adapt, 2)
    sampler = AdaptiveMALASampler(0.2)
    n_w, N, x0 = 20, 5, [0.5, -0.5]

    rng = MersenneTwister(9)
    _, state = AbstractMCMC.step(rng, model, sampler; initial_params=x0, num_warmup=n_w)
    for _ in 1:n_w
        _, state = AbstractMCMC.step_warmup(rng, model, sampler, state)
    end
    expected = map(1:N) do _
        t, state = AbstractMCMC.step(rng, model, sampler, state)
        t
    end

    got = sample(
        MersenneTwister(9),
        model,
        sampler,
        N;
        num_warmup=n_w,
        initial_params=x0,
        chain_type=Any,
        progress=false,
    )
    @test [t.x for t in got] == [t.x for t in expected]
    @test [t.step_size for t in got] == [t.step_size for t in expected]
end

@testset "sample() with discard_initial=0 keeps the warmup" begin
    model = DensityModel(logp_adapt, gradlogp_adapt, 2)
    sampler = AdaptiveMALASampler(0.2)
    n_w = 30

    chain = sample(
        MersenneTwister(3),
        model,
        sampler,
        80;
        num_warmup=n_w,
        discard_initial=0,
        initial_params=zeros(2),
        progress=false,
    )
    @test FlexiChains.niters(chain) == 80
    is_wup = vec(chain[:is_warmup])
    # The initial point and the `n_w` warmup transitions, at the start.
    @test is_wup == [trues(n_w + 1); falses(80 - n_w - 1)]
    @test vec(chain[@vn(x)])[1] == zeros(2)
    post = vec(chain[:step_size])[.!is_wup]
    @test all(==(post[1]), post)
end

@testset "sample() with num_warmup=0 does not adapt" begin
    model = DensityModel(logp_adapt, gradlogp_adapt, 2)
    sampler = AdaptiveMALASampler(0.2)
    chain = sample(
        MersenneTwister(4),
        model,
        sampler,
        20;
        num_warmup=0,
        initial_params=ones(2),
        progress=false,
    )
    @test FlexiChains.niters(chain) == 20
    @test !any(chain[:is_warmup])
    @test all(==(sampler.epsilon_init), chain[:step_size])
    # The initial point is the first draw, as with `MALASampler`.
    @test vec(chain[@vn(x)])[1] == ones(2)
end

@testset "sample() rejects the removed warmup keywords" begin
    model = DensityModel(logp_adapt, gradlogp_adapt, 2)
    @test_throws "discard_warmup" sample(
        model, AdaptiveMALASampler(0.2), 10; discard_warmup=true, progress=false
    )
    @test_throws "n_warmup" sample(
        model, AdaptiveMALASampler(0.2), 10; n_warmup=5, progress=false
    )
end

@testset "sample() names the default warmup when the chain is too short for it" begin
    model = DensityModel(logp_adapt, gradlogp_adapt, 2)
    sampler = AdaptiveMALASampler(0.2)
    @test_throws "num_warmup=1000" sample(
        model, sampler, 50; discard_initial=0, progress=false
    )
    @test_throws "num_warmup=1000" sample(
        model, sampler, 50; discard_initial=20, progress=false
    )
    # The initial point and 1000 warmup transitions fill 1001 draws.
    @test_throws "num_warmup=1000" sample(
        model, sampler, 1001; discard_initial=0, progress=false
    )
    chain = sample(
        MersenneTwister(6), model, sampler, 1002; discard_initial=0, progress=false
    )
    @test count(!, chain[:is_warmup]) == 1
end

@testset "chains accept a non-Int thinning" begin
    # AbstractMCMC leaves `thinning` untyped, so it can reach `bundle_samples` as an Int32.
    model = DensityModel(logp_adapt, gradlogp_adapt, 2)
    chain = sample(
        MersenneTwister(16),
        model,
        MALASampler(0.2),
        5;
        discard_initial=3,
        thinning=Int32(2),
        progress=false,
    )
    @test collect(parent(FlexiChains.iter_indices(chain))) == 4:2:12
end

@testset "sample() resumes a tuned chain without warming up again" begin
    AbstractMCMC = ParallelMCMC.AbstractMCMC
    model = DensityModel(logp_adapt, gradlogp_adapt, 2)
    sampler = AdaptiveMALASampler(0.2)
    n_w, N = 20, 15

    # Later steps reuse the state's buffers, so build the tuned state twice.
    function tuned_chain()
        rng = MersenneTwister(12)
        _, state = AbstractMCMC.step(rng, model, sampler; num_warmup=n_w)
        for _ in 1:n_w
            _, state = AbstractMCMC.step(rng, model, sampler, state)
        end
        return rng, state
    end

    rng, state = tuned_chain()
    expected = map(1:N) do _
        t, state = AbstractMCMC.step(rng, model, sampler, state)
        t
    end

    rng, tuned = tuned_chain()
    got = sample(
        rng, model, sampler, N; initial_state=tuned, chain_type=Any, progress=false
    )
    @test length(got) == N
    @test !any(t.is_warmup for t in got)
    @test all(t.step_size == tuned.epsilon_bar for t in got)
    @test [t.x for t in got] == [t.x for t in expected]

    @test_throws "initial_state" sample(
        model, sampler, N; initial_state=tuned, num_warmup=5, progress=false
    )
end

@testset "sample() resumes a chain partway through its warmup" begin
    AbstractMCMC = ParallelMCMC.AbstractMCMC
    model = DensityModel(logp_adapt, gradlogp_adapt, 2)
    sampler = AdaptiveMALASampler(0.2)

    rng = MersenneTwister(13)
    _, state = AbstractMCMC.step(rng, model, sampler; num_warmup=10)
    for _ in 1:4
        _, state = AbstractMCMC.step(rng, model, sampler, state)
    end
    got = sample(
        rng, model, sampler, 12; initial_state=state, chain_type=Any, progress=false
    )
    @test [t.is_warmup for t in got] == [trues(6); falses(6)]
end

@testset "AbstractMCMC.steps adapts the step size" begin
    AbstractMCMC = ParallelMCMC.AbstractMCMC
    model = DensityModel(logp_adapt, gradlogp_adapt, 2)
    sampler = AdaptiveMALASampler(0.2)
    n_w = 20

    it = AbstractMCMC.steps(MersenneTwister(14), model, sampler; num_warmup=n_w)
    ts = collect(Iterators.take(it, n_w + 11))
    @test [t.is_warmup for t in ts] == [trues(n_w + 1); falses(10)]
    @test !all(==(sampler.epsilon_init), [t.step_size for t in ts[2:(n_w + 1)]])
    @test all(==(ts[end].step_size), [t.step_size for t in ts[(n_w + 2):end]])

    # Without `num_warmup` it does not adapt.
    ts = collect(Iterators.take(AbstractMCMC.steps(MersenneTwister(14), model, sampler), 5))
    @test !any(t.is_warmup for t in ts)
    @test all(t.step_size == sampler.epsilon_init for t in ts)
end

@testset "chain iterations count the discarded and thinned steps" begin
    model = DensityModel(logp_adapt, gradlogp_adapt, 2)
    iters(chain) = collect(parent(FlexiChains.iter_indices(chain)))

    chain = sample(
        MersenneTwister(15),
        model,
        AdaptiveMALASampler(0.2),
        10;
        num_warmup=20,
        progress=false,
    )
    @test iters(chain) == 22:31

    chain = sample(
        MersenneTwister(15),
        model,
        MALASampler(0.2),
        10;
        discard_initial=5,
        thinning=3,
        progress=false,
    )
    @test iters(chain) == 6:3:33

    chain = sample(MersenneTwister(15), model, MALASampler(0.2), 10; progress=false)
    @test iters(chain) == 1:10
end

@testset "sample() with chain_type=Chains" begin
    model = DensityModel(logp_adapt, gradlogp_adapt, 2)
    sampler = AdaptiveMALASampler(0.2)

    chain = sample(
        MersenneTwister(1),
        model,
        sampler,
        150;
        num_warmup=50,
        discard_initial=0,
        chain_type=SymChain,
        progress=false,
    )

    @test chain isa SymChain
    @test FlexiChains.niters(chain) == 150

    extras_names = FlexiChains.extras(chain)
    @test FlexiChains.Extra(:logp) in extras_names
    @test FlexiChains.Extra(:accepted) in extras_names
    @test FlexiChains.Extra(:step_size) in extras_names
    @test FlexiChains.Extra(:is_warmup) in extras_names

    @test all(isfinite, chain[:logp])
    # accepted / is_warmup keep their natural `Bool` type (issue #49)
    @test eltype(chain[:accepted]) === Bool
    @test eltype(chain[:is_warmup]) === Bool
    @test all(x -> x == false || x == true, chain[:accepted])
    @test all(s -> s > 0, chain[:step_size])

    # Warmup samples appear at the start
    @test chain[:is_warmup][1] == true
    # Post-warmup samples have is_warmup == false
    @test chain[:is_warmup][end] == false
end

@testset "AdaptiveMALASampler stationary distribution" begin
    D = 3
    model = DensityModel(logp_adapt, gradlogp_adapt, D)
    sampler = AdaptiveMALASampler(0.5)

    chain = sample(
        MersenneTwister(2025),
        model,
        sampler,
        5_000;
        num_warmup=1_000,
        chain_type=VNChain,
        progress=false,
    )

    post = Array(chain)   # 5000 × D, warmup already discarded

    mu = vec(mean(post; dims=1))
    vars = vec(var(post; dims=1))

    @test maximum(abs.(mu)) < 0.15
    @test maximum(abs.(vars .- 1.0)) < 0.25
end

@testset "AdaptiveMALASampler parallel chains via MCMCThreads" begin
    model = DensityModel(logp_adapt, gradlogp_adapt, 2)
    sampler = AdaptiveMALASampler(0.1)

    chains = sample(
        MersenneTwister(42),
        model,
        sampler,
        ParallelMCMC.AbstractMCMC.MCMCThreads(),
        60,
        2;
        num_warmup=20,
        chain_type=VNChain,
        progress=false,
    )

    @test chains isa VNChain
    @test FlexiChains.niters(chains) == 60
    @test FlexiChains.nchains(chains) == 2
    @test !any(chains[:is_warmup])
end
