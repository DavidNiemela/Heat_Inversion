# =============================================================================
#  Is the ROM posterior (L1) overconfident? Compare the posterior standard deviations of
#  θ = log(k/k0) of the chains L0 (FOM), L1 (ROM), L2 (ROM + error estimate), with the
#  Laplace standard deviations (no sampling noise). Loads the latest run in
#  results/mcmc_inversion.jls, no sampling here.
#
#  The Monte Carlo error of a sample sd is sd / √(2 ESS) (Gaussian approximation),
#  with the batch-means ESS of mcmc_inversion.jl.
#
#  Run from the repository root:   julia --project=. exploratory/compare_posterior_sd.jl
# =============================================================================

using LinearAlgebra, Serialization, Statistics, Printf

function ess_batch(x)                       # as `ess` in mcmc_inversion.jl
    N = length(x); b = round(Int, √N); a = div(N, b)
    bm = [mean(x[(i - 1) * a + 1:i * a]) for i in 1:b]
    return N * var(x) / (a * var(bm))
end

function compare_sd(; burn = 0.1)
    file = joinpath(@__DIR__, "..", "results", "mcmc_inversion.jls")
    runs = filter(r -> hasproperty(r, :chain_rom2), Any[deserialize(file)...])
    rn = runs[argmax([r.computed for r in runs])]
    cut(ch) = ch[:, ceil(Int, burn * size(ch, 2)) + 1:end]
    chains = (L0 = cut(rn.chain_fom), L1 = cut(rn.chain_rom), L2 = cut(rn.chain_rom2))
    lap = (L0 = sqrt.(diag(rn.Σ_laplace_fom)), L1 = sqrt.(diag(rn.Σ_laplace_rom)))

    @printf("run computed %s, burn-in %.0f %%\n", rn.computed, 100 * burn)
    @printf("acceptance: L0 %.2f, L1 %.2f, L2 %.2f\n\n", rn.acc_fom, rn.acc_rom, rn.acc_rom2)
    @printf("sd of θᵢ (± Monte Carlo error), and ESS\n")
    @printf("  %-3s  %-17s %-17s %-17s  %-9s %-9s\n", "i", "L0 (FOM)", "L1 (ROM)", "L2 (ROM+η)", "Lap L0", "Lap L1")
    sds = zeros(3, 3); ess = zeros(3, 3)
    for i in 1:3
        for (k, name) in enumerate(keys(chains))
            x = chains[name][i, :]
            sds[i, k], ess[i, k] = std(x), ess_batch(x)
        end
        @printf("  %-3d  %.4f ± %.4f    %.4f ± %.4f    %.4f ± %.4f     %.4f    %.4f\n", i,
                (v for k in 1:3 for v in (sds[i, k], sds[i, k] / sqrt(2 * ess[i, k])))..., lap.L0[i], lap.L1[i])
    end
    @printf("  ESS:  %s\n", join([@sprintf("θ%d  L0 %.0f  L1 %.0f  L2 %.0f", i, ess[i, 1], ess[i, 2], ess[i, 3]) for i in 1:3], "  |  "))

    @printf("\nratios of sds (the 1 ± error is the Monte Carlo error of the ratio)\n")
    @printf("  %-3s  %-18s %-18s %-18s %-14s %-14s\n", "i", "L1 / L0", "L2 / L0", "L2 / L1", "L1 / Lap L0", "L0 / Lap L0")
    for i in 1:3
        rel(a, b) = sqrt(1 / (2 * ess[i, a]) + 1 / (2 * ess[i, b]))
        r10, r20, r21 = sds[i, 2] / sds[i, 1], sds[i, 3] / sds[i, 1], sds[i, 3] / sds[i, 2]
        @printf("  %-3d  %.3f ± %.3f      %.3f ± %.3f      %.3f ± %.3f      %.3f ± %.3f  %.3f ± %.3f\n", i,
                r10, r10 * rel(2, 1), r20, r20 * rel(3, 1), r21, r21 * rel(3, 2),
                sds[i, 2] / lap.L0[i], sds[i, 2] / lap.L0[i] / sqrt(2 * ess[i, 2]),
                sds[i, 1] / lap.L0[i], sds[i, 1] / lap.L0[i] / sqrt(2 * ess[i, 1]))
    end
    # the volume of the posterior: sqrt det of the sample covariance, relative to L0
    vol(ch) = sqrt(det(cov(ch')))
    @printf("\nsqrt(det cov) relative to L0:  L1 %.3f   L2 %.3f   Laplace L1 %.3f\n", vol(chains.L1) / vol(chains.L0),
            vol(chains.L2) / vol(chains.L0), sqrt(det(rn.Σ_laplace_rom)) / sqrt(det(rn.Σ_laplace_fom)))
    @printf("ROM check at the FOM's MAP, ‖F - F₁‖/σ per frequency: %s\n",
            join([@sprintf("%.1e", ch.err / rn.σ[ℓ]) for (ℓ, ch) in enumerate(rn.check)], "  "))
    @printf("                              η/σ:                       %s\n",
            join([@sprintf("%.1e", ch.η / rn.σ[ℓ]) for (ℓ, ch) in enumerate(rn.check)], "  "))
    @printf("ROM size n = %d\n", rn.rom_n)
end

compare_sd()
