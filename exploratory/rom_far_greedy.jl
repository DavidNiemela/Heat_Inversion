# =============================================================================
#  Greedy ROM trained far from the posterior. Same greedy algorithm as mcmc_inversion.jl
#  (η ≤ τσ on a training set Ξ), but Ξ is centred at θ_true + shift·(1,1,1)/√3 instead of at
#  the prior mean μ: 1000 draws from N(center, σ_prior²) plus the 8 corners at center ± 3.5 σ_prior.
#  Is L1 still good? For each shift: the size n and the number of FOM solves of the greedy,
#  the ROM error and η at the FOM's MAP (in σ), the L1 MAP against the FOM MAP (FOM sd), and
#  an L1 chain against the saved FOM chain (offset of the mean, sd ratio, z of the truth, 90 % coverage).
#
#  Run from the repository root:   julia -t auto --project=. exploratory/rom_far_greedy.jl
# =============================================================================
ENV["ROM_FAR"] = "none"
include(joinpath(@__DIR__, "..", "rom_far.jl"))

const GREEDY_TAU = 0.6
const GREEDY_SHIFTS = parse.(Float64, split(get(ENV, "GREEDY_SHIFTS", "0.0,0.6,1.0,1.8,2.5"), ","))
const GREEDY_N = 20000

function far_greedy()
    S = far_setup(); rn = S.rn
    θ_fom, Σ = rn.θ_map_fom, rn.Σ_laplace_fom; sd = sqrt.(diag(Σ))
    Ff = F_fom(S, θ_fom)
    logprior(θ) = -0.5 * sum(((θ .- S.μ) ./ S.σ_prior) .^ 2)
    misfit(F) = sum(abs2(rn.d[ℓ][j, l] - F[ℓ][j, l]) / rn.σ[ℓ]^2 for ℓ in eachindex(svals), (j, l) in FAR_ENTRIES)
    cut(ch) = ch[:, ceil(Int, 0.1 * size(ch, 2)) + 1:end]
    ref = cut(rn.chain_fom); mref = vec(mean(ref, dims = 2))
    fmt(v, f) = join([Printf.format(Printf.Format(f), x) for x in v], " ")   # f is not a literal, so no @sprintf
    @printf("greedy ROM, τ = %.1f, Ξ = 1000 draws N(center, %.1f²) + 8 corners at ±3.5 sd; reference L0: saved FOM chain\n\n", GREEDY_TAU, S.σ_prior[1])
    @printf("%-6s %-5s %-6s %-9s %-9s %-26s %-6s | %-24s %-20s %-20s %s\n", "shift", "n", "solves", "err/σ", "η/σ", "MAP offset (FOM sd)", "|Δ|/sd",
            "L1 chain: offset", "sd ratio", "z of truth", "covers")
    for shift in GREEDY_SHIFTS
        center = S.θ_true .+ shift .* FAR_DIR
        rng = Xoshiro(1)
        Ξ = [[center .+ S.σ_prior .* randn(rng, 3) for _ in 1:1000];
             vec([center .+ 3.5 .* S.σ_prior .* [a, b, c] for a in (-1, 1), b in (-1, 1), c in (-1, 1)])]
        t = @elapsed (R, hist) = greedy_rom(S.m, S.L, Ξ, GREEDY_TAU .* rn.σ; verbose = false)
        est = rom_estimate(R, θ_fom)
        err = maximum(opnorm(Ff[ℓ] - est.F1[ℓ]) / rn.σ[ℓ] for ℓ in eachindex(svals))
        η = maximum(est.η ./ rn.σ)
        θ_r, ok, J = far_map(S, θ -> Fjac_rom(R, θ))
        Δ = θ_r - θ_fom
        row1 = @sprintf("%-6.1f %-5d %-6d %-9.2e %-9.2e %-26s %-6.2f", shift, size(R.U, 2), length(hist) - 1, err, η, fmt(Δ ./ sd, "%+.2f"), sqrt(Δ' * (Σ \ Δ)))
        if !ok
            println(row1, " | Gauss–Newton did not converge"); continue
        end
        Σ_lap = inv(2 * (J' * J))
        lp1(θ) = -misfit([rom_data(R, θ, s)[1] for s in svals]) + logprior(θ)
        ch, acc = far_rwm(lp1, θ_r, 2.38^2 / 3 * Σ_lap, GREEDY_N, Xoshiro(7))
        ch = cut(ch); m, s = vec(mean(ch, dims = 2)), vec(std(ch, dims = 2))
        cover = [(quantile(ch[i, :], 0.05) ≤ S.θ_true[i] ≤ quantile(ch[i, :], 0.95)) ? "y" : "n" for i in 1:3]
        @printf("%s | %-24s %-20s %-20s %s   (build %.0f s)\n", row1, fmt((m .- mref) ./ sd, "%+.2f"), fmt(s ./ vec(std(ref, dims = 2)), "%.2f"),
                fmt((S.θ_true .- m) ./ s, "%+.1f"), join(cover), t)
        flush(stdout)
    end
end
far_greedy()
