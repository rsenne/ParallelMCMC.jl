using Test
using Random
using LinearAlgebra
using ADTypes
using Enzyme

using ParallelMCMC
isdefined(@__MODULE__, :TestUtils) || include("utils.jl")
using .TestUtils
const MALA = ParallelMCMC.MALA
const DEER = ParallelMCMC.DEER
const _AD = ADTypes.AutoEnzyme()

# Standard normal target in R^d
logp_stdnormal(x) = -0.5 * dot(x, x)
gradlogp_stdnormal(x) = -x

# Count MALA rejections explicitly from the tape using the MH indicator.
function count_mala_rejections(logp, gradlogp, x0, ϵ, ξs, us)
    x = copy(x0)
    rejects = 0
    T = length(ξs)
    @assert length(us) == T
    for t in 1:T
        a = mala_accept_indicator(logp, gradlogp, x, ϵ, ξs[t], us[t])  # 1.0 accept, 0.0 reject
        if a == 0.0
            rejects += 1
            # x unchanged on rejection
        else
            x = MALA.mala_step_taped(logp, gradlogp, x, ϵ, ξs[t], us[t])
        end
    end
    return rejects
end

function _make_rec(tape, ε)
    step_fwd =
        (x, tt) ->
            MALA.mala_step_taped(logp_stdnormal, gradlogp_stdnormal, x, ε, tt.ξ, tt.u)
    hvp_fn = (pt, dir) -> DEER._hvp_nopre(gradlogp_stdnormal, _AD, pt, dir)
    jvp =
        (x, tt, v) -> MALA.mala_step_surrogate_sigmoid_jvp(
            logp_stdnormal, gradlogp_stdnormal, x, ε, tt.ξ, tt.u, v, hvp_fn
        )
    fwd_and_jvp =
        (x, tt, v) -> MALA.mala_step_taped_and_jvp(
            logp_stdnormal, gradlogp_stdnormal, x, ε, tt.ξ, tt.u, v, hvp_fn
        )
    return DEER.TapedRecursion(step_fwd, jvp, tape; fwd_and_jvp=fwd_and_jvp)
end

@testset "MALA Rejections Occur" begin
    rng = MersenneTwister(12345)

    D = 3
    T = 32
    ϵ = 0.35

    x0 = randn(rng, D)
    ξs = [randn(rng, D) for _ in 1:T]
    us = rand(rng, T)

    # Ground truth: sequential taped MALA
    xs_seq = run_mala_sequential_taped(logp_stdnormal, gradlogp_stdnormal, x0, ϵ, ξs, us)
    @test length(xs_seq) == T + 1
    # Ensure we actually exercised the rejection (gate a=0) case at least once.
    rejects = count_mala_rejections(logp_stdnormal, gradlogp_stdnormal, x0, ϵ, ξs, us)
    @test rejects > 0
end

@testset "DEER recovers sequential taped MALA trajectory (:diag)" begin
    rng = MersenneTwister(12345)

    D = 3
    T = 32
    ϵ = 0.05

    x0 = randn(rng, D)
    ξs = [randn(rng, D) for _ in 1:T]
    us = rand(rng, T)

    # Ground truth: sequential taped MALA
    xs_seq = run_mala_sequential_taped(logp_stdnormal, gradlogp_stdnormal, x0, ϵ, ξs, us)
    @test length(xs_seq) == T + 1

    tape = [(ξ=ξs[t], u=us[t]) for t in 1:T]
    rec = _make_rec(tape, ϵ)

    S_deer, info = DEER.solve(
        rec, x0; jacobian=:diag, tol_abs=1e-10, tol_rel=1e-8, maxiter=200, return_info=true
    )

    @test info.converged
    @test size(S_deer) == (D, T)

    for t in 1:T
        @test isapprox(view(S_deer, :, t), xs_seq[t + 1]; rtol=1e-6, atol=1e-8)
    end
end

@testset "affine scan diag matches sequential recursion (matrix API)" begin
    rng = MersenneTwister(1)
    D = 5
    T = 64
    s0 = randn(rng, D)

    # Use matrices A,B with shape D×T
    A = Matrix{Float64}(undef, D, T)
    B = Matrix{Float64}(undef, D, T)
    for t in 1:T
        A[:, t] .= 0.9 .+ 0.02 .* randn(rng, D) # stable-ish
        B[:, t] .= 0.1 .* randn(rng, D)
    end

    # Sequential reference: s_t = A[:,t].*s_{t-1} + B[:,t]
    S_ref = Matrix{Float64}(undef, D, T)
    s_prev = copy(s0)
    for t in 1:T
        s_prev = view(A, :, t) .* s_prev .+ view(B, :, t)
        S_ref[:, t] .= s_prev
    end

    # Scan
    S_scan = DEER.solve_affine_scan_diag(A, B, s0)

    @test size(S_scan) == (D, T)
    @test isapprox(S_scan, S_ref; rtol=1e-12, atol=1e-12)
end

@testset "DEER.solve copies workspace result by default" begin
    D, T = 2, 4
    tape = collect(1:T)
    step_fwd = (x, t) -> x
    jvp = (x, t, v) -> v
    rec = DEER.TapedRecursion(step_fwd, jvp, tape)

    s0 = [1.0, -1.0]
    ws = DEER.DEERWorkspace(s0, T)

    S = DEER.solve(rec, s0; jacobian=:diag, workspace=ws)
    S_saved = copy(S)

    @test S !== ws.S_tmp

    DEER.solve(rec, [2.0, 3.0]; jacobian=:diag, workspace=ws)
    @test S == S_saved

    S_alias = DEER.solve(rec, s0; jacobian=:diag, workspace=ws, copy_result=false)
    @test S_alias === ws.S_tmp
end

@testset "DEER stochastic diagonal (Hutchinson) recovers MALA trajectory" begin
    rng = MersenneTwister(777)

    D = 3
    T = 32
    ϵ = 0.15

    x0 = randn(rng, D)
    ξs = [randn(rng, D) for _ in 1:T]
    us = rand(rng, T)

    # Ground truth: sequential taped MALA
    xs_seq = run_mala_sequential_taped(logp_stdnormal, gradlogp_stdnormal, x0, ϵ, ξs, us)
    @test length(xs_seq) == T + 1

    # Ensure at least one rejection occurred (so gating is exercised)
    n_reject = count(t -> xs_seq[t + 1] == xs_seq[t], 1:T)
    @test n_reject > 0

    tape = [(ξ=ξs[t], u=us[t]) for t in 1:T]
    rec = _make_rec(tape, ϵ)

    S_deer, info = DEER.solve(
        rec,
        x0;
        jacobian=:stoch_diag,
        probes=2,
        rng=MersenneTwister(42),
        tol_abs=1e-9,
        tol_rel=1e-7,
        maxiter=400,
        return_info=true,
    )

    @test info.converged
    @test size(S_deer) == (D, T)

    for t in 1:T
        @test isapprox(view(S_deer, :, t), xs_seq[t + 1]; rtol=1e-5, atol=1e-7)
    end

    # Verify jac_diag_via_jvps and jac_diag_stoch agree on an affine-like check.
    tcheck = 5
    xbar = xs_seq[tcheck]

    diag_exact = DEER.jac_diag_via_jvps(rec, xbar, tcheck)
    diag_est = DEER.jac_diag_stoch(
        rec, xbar, tcheck; probes=200, rng=MersenneTwister(123), zbuf=zeros(D)
    )

    @test isapprox(diag_est, diag_exact; rtol=0.15, atol=0.15)
end

@testset "DEER recovers MALA trajectory when proposals hit a NaN log-density" begin
    # Standard normal, but the log-density and its derivatives are NaN for x[1] > 1.5.
    cut = 1.5
    lp(x) = x[1] > cut ? NaN : logp_stdnormal(x)
    glp(x) = x[1] > cut ? fill(NaN, length(x)) : gradlogp_stdnormal(x)
    hvp(x, v) = x[1] > cut ? fill(NaN, length(x)) : -v
    lp_batch(X) = map(lp, eachcol(X))
    glp_batch(X) = reduce(hcat, map(glp, eachcol(X)))
    hvp_batch(X, V) = reduce(hcat, map(hvp, eachcol(X), eachcol(V)))

    rng = MersenneTwister(3)
    D, T, ε = 2, 64, 0.5
    x0 = zeros(D)
    ξs = [randn(rng, D) for _ in 1:T]
    us = rand(rng, T)

    xs_seq = run_mala_sequential_taped(lp, glp, x0, ε, ξs, us)
    S_seq = reduce(hcat, xs_seq[2:end])
    @test all(isfinite, S_seq)
    # The tape proposes into the NaN region, so the JVP guard is exercised.
    @test any(1:T) do t
        y = xs_seq[t] .+ ε .* glp(xs_seq[t]) .+ sqrt(2ε) .* ξs[t]
        y[1] > cut
    end

    tape = [ParallelMCMC.MALATapeElement(ξs[t], us[t]) for t in 1:T]
    per_step = DEER.TapedRecursion(
        (x, te) -> MALA.mala_step_taped(lp, glp, x, ε, te.ξ, te.u),
        (x, te, v) ->
            MALA.mala_step_surrogate_sigmoid_jvp(lp, glp, x, ε, te.ξ, te.u, v, hvp),
        tape;
        fwd_and_jvp=(x, te, v) ->
            MALA.mala_step_taped_and_jvp(lp, glp, x, ε, te.ξ, te.u, v, hvp),
    )
    model = DensityModel(
        lp,
        glp,
        D;
        hvp=hvp,
        logdensity_batch=lp_batch,
        grad_logdensity_batch=glp_batch,
        hvp_batch=hvp_batch,
    )
    prepped = ParallelMCMC._prepare_model(model, x0, T, nothing)
    batched = ParallelMCMC._build_mala_deer_rec(prepped, ε, tape, x0)
    @test batched.fwd_and_jvp_batch !== nothing

    for (rec, jacobian) in
        ((per_step, :diag), (per_step, :stoch_diag), (batched, :stoch_diag))
        S, info = DEER.solve(
            rec,
            x0;
            jacobian=jacobian,
            rng=MersenneTwister(42),
            tol_abs=1e-10,
            tol_rel=1e-8,
            maxiter=200,
            return_info=true,
            warn=false,
        )
        @test info.converged
        @test info.iters <= T
        @test isapprox(S, S_seq; rtol=1e-6, atol=1e-8)
    end

    # One NaN block would start every later block from NaN.
    chain = sample(
        MersenneTwister(3),
        model,
        ParallelMALASampler(ε; T=T),
        1_000;
        chain_type=Any,
        progress=false,
    )
    @test all(t -> all(isfinite, t.x), chain)
end
