# =============================================================================
#  What happens to a fixed ROM when the noise level shrinks?
#
#  The greedy ROM of mcmc_inversion.jl is built for one noise level (η ≤ τσ with σ = ε·max|F|,
#  ε = 1e-3); a smaller σ would make the greedy build a more accurate ROM. Here the ROM is kept
#  fixed at ε₀ = 1e-3 and the noise is generated with a smaller ε. The ROM error does not
#  change, but σ and the posterior sd do, so the error relative to σ grows like 1/ε.
#
#  For each ε (same noise seed as mcmc_inversion.jl, so the noise is the same draw scaled):
#    max ‖F - F₁‖/σ and max η/σ at the FOM's MAP (over the 8 frequencies);
#    the MAP of the ROM against the FOM's, in FOM posterior sd (Gauss–Newton from the prior
#    mean for both; no ROM information goes into the FOM);
#    the sd of the ROM posterior against the FOM's (Laplace);
#    the FOM's MAP against the truth, in FOM sd: when σ is small, the discretization error of
#    the FOM against the finer truth model becomes visible (not a ROM effect).
#
#  Run from the repository root:   julia -t auto --project=. exploratory/rom_sigma.jl
# =============================================================================

ENV["ROM_FAR"] = "none"            # rom_far.jl: only load its functions, no sweep
include(joinpath(@__DIR__, "..", "rom_far.jl"))              # far_setup, far_residual, far_map, F_fom, Fjac_rom, cfun

const SIGMA_EPS0 = 1e-3            # the noise level the ROM is built for
const SIGMA_TAU  = 0.6             # greedy tolerance η ≤ τσ, as ROM_TAU in mcmc_inversion.jl
const SIGMA_EPS  = [1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6]

function sigma_study()
    S0 = far_setup()
    truth = deserialize(joinpath(@__DIR__, "..", "results", "truth_sharp_robin_top.jls"))
    d_true = truth.F
    σ_of(ε) = [ε * maximum(abs, F) for F in d_true]
    # the greedy ROM, as make_rom in mcmc_inversion.jl
    rng = Xoshiro(1)
    Ξ = [[S0.μ .+ S0.σ_prior .* randn(rng, 3) for _ in 1:1000];
         vec([S0.μ .+ 3.5 .* S0.σ_prior .* [a, b, c] for a in (-1, 1), b in (-1, 1), c in (-1, 1)])]
    R = greedy_rom(S0.m, S0.L, Ξ, SIGMA_TAU .* σ_of(SIGMA_EPS0); verbose = false)[1]
    @printf("greedy ROM built for ε = %.0e, τ = %.1f: n = %d\n\n", SIGMA_EPS0, SIGMA_TAU, size(R.U, 2))
    Fjac_fom(S, θ) = [(sol.F, [-transpose(sol.U) * (S.m.Ai[i] * sol.U) for i in 1:3]) for sol in forward_data(S.L, S.m.W, S.m.op(cfun(θ)))]

    @printf("  %7s  %10s  %10s  %-9s  %-24s  %-22s  %-22s\n", "ε", "max err/σ", "max η/σ", "FOM sd θ₁", "ROM MAP - FOM MAP (FOM sd)",
            "ROM sd / FOM sd", "FOM MAP - truth (sd)")
    for ε in SIGMA_EPS
        σ = σ_of(ε)
        rng = Xoshiro(512)                                  # as noisy_data in mcmc_inversion.jl
        d = [d_true[ℓ] + σ[ℓ] * (randn(rng, 4, 4) + im * randn(rng, 4, 4)) / √2 for ℓ in eachindex(svals)]
        S = (; S0.m, S0.L, rn = (; d, σ), S0.σ_prior, S0.μ, S0.θ_true)
        θ_f, ok_f, J_f = far_map(S, θ -> Fjac_fom(S, θ))     # from the prior mean
        θ_r, ok_r, J_r = far_map(S, θ -> Fjac_rom(R, θ))
        Σ_f, Σ_r = inv(2 * (J_f' * J_f)), inv(2 * (J_r' * J_r))
        sd_f, sd_r = sqrt.(diag(Σ_f)), sqrt.(diag(Σ_r))
        est = rom_estimate(R, θ_f)
        Ff = F_fom(S, θ_f)
        err = maximum(opnorm(Ff[ℓ] - est.F1[ℓ]) / σ[ℓ] for ℓ in eachindex(svals))
        η = maximum(est.η ./ σ)
        @printf("  %7.0e  %10.2e  %10.2e  %-9.5f  %-24s  %-22s  %-22s%s\n", ε, err, η, sd_f[1],
                join([@sprintf("%+.2f", z) for z in (θ_r - θ_f) ./ sd_f], " "),
                join([@sprintf("%.2f", z) for z in sd_r ./ sd_f], " "),
                join([@sprintf("%+.1f", z) for z in (θ_f - S.θ_true) ./ sd_f], " "),
                (ok_f && ok_r) ? "" : "   (Gauss–Newton did not converge)")
    end
end

sigma_study()
