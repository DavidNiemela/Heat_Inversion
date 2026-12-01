# =============================================================================
#  Report Section 4.4: the ROM posterior (L1) against the FOM posterior (L0) as the ROM improves.
#
#  The cheap non-greedy ROM of rom_tolerance.jl: snapshots at the 7-point cross μ ± 0.3 eᵢ
#  around the prior mean (7 FOM evaluations, no knowledge of the truth), compressed with
#  tolerance tol. For each tol: the basis size n, the ROM error at the FOM MAP (in σ), the
#  L1 MAP against the FOM MAP, and an L1 chain against the saved FOM chain (same data,
#  noise and prior: the latest run in results/mcmc_inversion.jls): offset of the mean
#  (FOM sd, and the Mahalanobis length in the L0 covariance), sd ratio, z of the truth,
#  90 % coverage, and the wall-clock time of the chain against N FOM evaluations.
#  Figure: 1D marginals and 2D marginals (90 % ellipses of each L1 chain) against L0's samples.
#
#  Run from this folder:   julia -t auto --project=. rom_tolerance_posterior.jl
#  Env: TOLPOST_N (chain length, default 40000), TOLPOST_TOLS (default "1e-1,3e-2,1e-2,1e-3,1e-4").
# =============================================================================

ENV["ROM_FAR"] = "none"
include("rom_far.jl")      # far_setup, far_map, far_rwm, F_fom, Fjac_rom, FAR_ENTRIES
using Plots
BLAS.set_num_threads(1)     # small n × n ROM systems: a threaded BLAS only adds overhead (and chains may run on threads)

const TP_N = parse(Int, get(ENV, "TOLPOST_N", "40000"))
# (not tol = 0: n ≈ 450, one ROM evaluation costs about as much as a FOM evaluation)
const TP_TOLS = parse.(Float64, split(get(ENV, "TOLPOST_TOLS", "1e-1,3e-2,1e-2,1e-3,1e-4"), ","))

function tol_posterior()
    S = far_setup(); rn = S.rn
    θ_fom, Σ = rn.θ_map_fom, rn.Σ_laplace_fom; sd = sqrt.(diag(Σ))
    Ff = F_fom(S, θ_fom)
    t_fom = (F_fom(S, θ_fom); @elapsed for _ in 1:5 F_fom(S, θ_fom) end) / 5
    logprior(θ) = -0.5 * sum(((θ .- S.μ) ./ S.σ_prior) .^ 2)
    misfit(F) = sum(abs2(rn.d[ℓ][j, l] - F[ℓ][j, l]) / rn.σ[ℓ]^2 for ℓ in eachindex(svals), (j, l) in FAR_ENTRIES)
    cut(ch) = ch[:, ceil(Int, 0.1 * size(ch, 2)) + 1:end]
    ref = cut(rn.chain_fom); mref, sref, Cref = vec(mean(ref, dims = 2)), vec(std(ref, dims = 2)), cov(ref')
    fmt(v, f) = join([Printf.format(Printf.Format(f), x) for x in v], " ")

    θ_train = [[S.μ]; [S.μ .+ δ .* (1:3 .== i) for i in 1:3 for δ in (-0.3, 0.3)]]
    build_rom(S.m, S.L, θ_train[1:1]; tol = 1e-2)                 # warm-up (compilation)
    t_snap = @elapsed (Z = rom_snapshots(S.m, S.L, θ_train))
    @printf("ROM: cross μ ± 0.3 eᵢ (7 FOM evaluations, %.1f s); one FOM evaluation %.3f s; L1 chains of %d steps\n",
            t_snap, t_fom, TP_N)
    @printf("reference L0: saved FOM chain (%d steps after burn-in)\n\n", size(ref, 2))
    @printf("%-7s %-4s %-9s %-9s %-19s %-6s | %-19s %-6s %-16s %-16s %-6s %s\n", "tol", "n", "err/σ", "η/σ", "MAP offset (sd)",
            "|Δ|_Σ", "L1 mean offset (sd)", "|Δ|_Σ", "sd ratio", "z of truth", "covers", "chain time")
    out = []
    for tol in TP_TOLS
        t_c = @elapsed (R = build_rom(S.m, S.L, θ_train; tol, Z))
        est = rom_estimate(R, θ_fom)
        err = maximum(opnorm(Ff[ℓ] - est.F1[ℓ]) / rn.σ[ℓ] for ℓ in eachindex(svals))
        η = maximum(est.η ./ rn.σ)
        θ_r, ok, J = far_map(S, θ -> Fjac_rom(R, θ))
        Δ = θ_r - θ_fom
        row1 = @sprintf("%-7.0e %-4d %-9.2e %-9.2e %-19s %-6.2f", tol, size(R.U, 2), err, η, fmt(Δ ./ sd, "%+.2f"), sqrt(Δ' * (Σ \ Δ)))
        if !ok
            println(row1, " | Gauss–Newton did not converge"); continue
        end
        Σ_lap = inv(2 * (J' * J))
        lp1(θ) = -misfit([rom_data(R, θ, s)[1] for s in svals]) + logprior(θ)
        t_ch = @elapsed ((ch, acc) = far_rwm(lp1, θ_r, 2.38^2 / 3 * Σ_lap, TP_N, Xoshiro(7)))
        ch = cut(ch); mc, sc = vec(mean(ch, dims = 2)), vec(std(ch, dims = 2))
        Δm = mc - mref
        cover = [(quantile(ch[i, :], 0.05) ≤ S.θ_true[i] ≤ quantile(ch[i, :], 0.95)) ? "y" : "n" for i in 1:3]
        @printf("%s | %-19s %-6.2f %-16s %-16s %-6s %.0f s (FOM: ≈ %.0f s), acc %.2f\n", row1, fmt(Δm ./ sref, "%+.2f"),
                sqrt(Δm' * (Cref \ Δm)), fmt(sc ./ sref, "%.2f"), fmt((S.θ_true .- mc) ./ sc, "%+.1f"), join(cover), t_ch,
                TP_N * t_fom, acc)
        flush(stdout)
        push!(out, (; tol, n = size(R.U, 2), err, η, θ_map = θ_r, t_off = t_snap + t_c, t_chain = t_ch, chain = ch))
    end
    serialize(joinpath(@__DIR__, "results", "rom_tolerance_posterior.jls"),
              (; tols = TP_TOLS, N = TP_N, t_fom, t_snap, out, θ_true = S.θ_true, θ_map_fom = θ_fom))

    # figure: 1D marginals (top row), 2D panels with 90 % ellipses (bottom row); the ROMs on a
    # sequential ramp, light (loosest tol, smallest n) to dark (tightest), L0 in orange
    ramp = cgrad(["#9ec5f0", "#08306b"])
    cols = [ramp[k / max(1, length(out) - 1)] for k in 0:length(out) - 1]
    models = [("L0 (FOM)", ref, "#eb6834", 3); [(@sprintf("L1, tol %.0e, n = %d", o.tol, o.n), o.chain, cols[k], 2)
                                                for (k, o) in enumerate(out)]]
    lab = ["θ₁", "θ₂", "θ₃"]
    panels = []
    for i in 1:3
        p = plot(; xlabel = lab[i], ylabel = "density", legend = i == 1 ? :topright : false, title = "marginal $(lab[i])",
                 legendfontsize = 7)
        for (name, ch, col, lw) in models
            stephist!(p, ch[i, :]; normalize = :pdf, bins = 60, color = col, lw = lw, label = name)
        end
        vline!(p, [S.θ_true[i]]; color = :black, ls = :dash, label = i == 1 ? "truth" : "")
        push!(panels, p)
    end
    for (i, j) in [(1, 2), (1, 3), (2, 3)]
        p = plot(; xlabel = lab[i], ylabel = lab[j], legend = false, title = "$(lab[i]) vs $(lab[j])")
        k = 1:max(1, size(ref, 2) ÷ 1500):size(ref, 2)
        scatter!(p, ref[i, k], ref[j, k]; ms = 1.5, alpha = 0.25, color = "#eb6834", markerstrokewidth = 0)
        for (name, ch, col, lw) in models
            m, C = vec(mean(ch, dims = 2)), cov(ch')
            Cc = cholesky(Symmetric(C[[i, j], [i, j]])).L; r = sqrt(-2 * log(0.1))
            pts = [m[[i, j]] + r * Cc * [cos(t), sin(t)] for t in range(0, 2π, length = 200)]
            plot!(p, first.(pts), last.(pts); color = col, lw = lw)
        end
        scatter!(p, [S.θ_true[i]], [S.θ_true[j]]; marker = :star5, ms = 9, color = :black)
        push!(panels, p)
    end
    plt = plot(panels...; layout = (2, 3), size = (1500, 850), margin = 4Plots.mm,
               plot_title = "Cheap ROM (7 FOM evaluations around μ) at decreasing tolerance: L1 against L0, 90% ellipses")
    out_png = joinpath(@__DIR__, "rom_tolerance_posterior.png")
    savefig(plt, out_png)
    println("\nsaved ", out_png, ", results/rom_tolerance_posterior.jls")
end

tol_posterior()
