# =============================================================================
#  Sample and compare the posteriors for a ROM trained far from the posterior (rom_far.jl).
#
#  For one shift of the training center (FAR_PLOT_SHIFT, default 0.6) the chains are:
#    L0            the saved FOM chain (reference)
#    L1            ROM, constant variance σ²
#    L2 cal        ROM + η, γ_ℓ calibrated on FOM solves at L1's MAP ± 3 Laplace sd
#    L2 cal (re)   the same, but γ_ℓ re-calibrated on FOM solves at draws from the L2 cal chain
#                  (checks whether the calibration region matters)
#  Figures: 1D marginals and 2D marginals (90 % ellipses of each chain) against L0's samples.
#  Chains and γ_ℓ are saved in results/rom_far_plot.jls.
#
#  Run from the repository root:   julia -t auto --project=. exploratory/rom_far_plot.jl
# =============================================================================

ENV["ROM_FAR"] = "none"
include(joinpath(@__DIR__, "..", "rom_far.jl"))      # far_setup, far_rom, far_map, far_rwm, far_calibrate, F_fom, Fjac_rom, ...
using Plots

const PLOT_SHIFT = parse(Float64, get(ENV, "FAR_PLOT_SHIFT", "0.6"))
const PLOT_N = parse(Int, get(ENV, "FAR_PLOT_N", "40000"))
const PLOT_SCALE = 3.0
const PLOT_GREEDY = get(ENV, "FAR_PLOT_ROM", "small") == "greedy"   # FAR_PLOT_ROM=greedy: greedy ROM instead of the 7-point one
const PLOT_TAG = PLOT_GREEDY ? "_greedy" : ""

function far_plot()
    S = far_setup(); rn = S.rn
    GAMMA = rn.settings.GAMMA
    logprior(θ) = -0.5 * sum(((θ .- S.μ) ./ S.σ_prior) .^ 2)
    function misfit(F, v)
        Φ = 0.0
        for ℓ in eachindex(svals), (j, l) in FAR_ENTRIES
            Φ += abs2(rn.d[ℓ][j, l] - F[ℓ][j, l]) / v[ℓ] + log(π * v[ℓ])
        end
        return Φ
    end
    cut(ch) = ch[:, ceil(Int, 0.1 * size(ch, 2)) + 1:end]
    center = S.θ_true .+ PLOT_SHIFT .* FAR_DIR
    if PLOT_GREEDY      # greedy ROM (as in rom_far_greedy.jl): Ξ = 1000 draws N(center, σ_prior²) + 8 corners at ±3.5 sd
        rngΞ = Xoshiro(1)
        Ξ = [[center .+ S.σ_prior .* randn(rngΞ, 3) for _ in 1:1000];
             vec([center .+ 3.5 .* S.σ_prior .* [a, b, c] for a in (-1, 1), b in (-1, 1), c in (-1, 1)])]
        R, _ = greedy_rom(S.m, S.L, Ξ, 0.6 .* rn.σ; verbose = false)
    else
        R = far_rom(S, center)
    end
    @printf("%s ROM trained around θ_true + %.1f·(1,1,1)/√3, n = %d\n", PLOT_GREEDY ? "greedy" : "small", PLOT_SHIFT, size(R.U, 2))
    θ_map, ok, J = far_map(S, θ -> Fjac_rom(R, θ))
    ok || error("Gauss–Newton did not converge")
    Σ_lap = inv(2 * (J' * J))
    rng = Xoshiro(512)
    lp1(θ) = -misfit([rom_data(R, θ, s)[1] for s in svals], rn.σ .^ 2) + logprior(θ)
    ch1, acc1 = far_rwm(lp1, θ_map, 2.38^2 / 3 * Σ_lap, PLOT_N, rng)
    @printf("L1: acc %.2f\n", acc1)

    function run_l2(γ)
        lp2 = θ -> (est = rom_estimate(R, θ); -misfit(est.F1, rn.σ .^ 2 .+ γ .* est.η .^ 2) + logprior(θ))
        pilot, _ = far_rwm(lp2, θ_map, 2.38^2 / 3 * Σ_lap, 3000, rng)
        ch, acc = far_rwm(lp2, vec(mean(pilot[:, 1500:end], dims = 2)), 2.38^2 / 3 * cov(pilot[:, 1500:end]'), PLOT_N, rng)
        return ch, acc
    end
    function calibrate_at(θs)
        return far_calibrate(S, R, θs, [F_fom(S, θ) for θ in θs])
    end
    C = cholesky(Symmetric(Σ_lap)).L
    rngc = Xoshiro(3)
    γ1 = calibrate_at([θ_map + PLOT_SCALE * (C * randn(rngc, 3)) for _ in 1:FAR_NCAL])
    ch2, acc2 = run_l2(γ1)
    @printf("L2 cal: acc %.2f\n", acc2)
    c2 = cut(ch2)
    γ2 = calibrate_at([c2[:, rand(rngc, 1:size(c2, 2))] for _ in 1:FAR_NCAL])
    ch3, acc3 = run_l2(γ2)
    @printf("L2 cal (re): acc %.2f\n", acc3)
    @printf("γ_ℓ at L1 MAP ± 3 sd : %s\nγ_ℓ at L2 cal draws  : %s\n", join([@sprintf("%.1e", g) for g in γ1], " "), join([@sprintf("%.1e", g) for g in γ2], " "))

    models = [("L0 (FOM)", cut(rn.chain_fom), "#eb6834"), ("L1 (ROM)", cut(ch1), "#2a78d6"),
              ("L2 cal", c2, "#5b2a86"), ("L2 cal (re)", cut(ch3), "#2a9d5b")]
    serialize(joinpath(@__DIR__, "..", "results", "rom_far_plot$(PLOT_TAG).jls"), (; shift = PLOT_SHIFT, models, γ1, γ2, θ_map, θ_true = S.θ_true))

    # numbers
    ref = models[1][2]; sdref = vec(std(ref, dims = 2)); mref = vec(mean(ref, dims = 2))
    @printf("\n  %-12s %-26s %-22s %-22s %s\n", "", "mean offset / FOM sd", "sd / FOM sd", "z of truth", "corr(θ1,θ2) (θ1,θ3) (θ2,θ3)")
    for (name, ch, _) in models
        m, s = vec(mean(ch, dims = 2)), vec(std(ch, dims = 2)); c = cor(ch')
        @printf("  %-12s %-26s %-22s %-22s %+.2f %+.2f %+.2f\n", name, join([@sprintf("%+.2f", z) for z in (m .- mref) ./ sdref], " "),
                join([@sprintf("%.2f", z) for z in s ./ sdref], " "), join([@sprintf("%+.1f", z) for z in (S.θ_true .- m) ./ s], " "),
                c[1, 2], c[1, 3], c[2, 3])
    end

    # figure: 1D marginals (top row), 2D panels with ellipses (bottom row)
    lab = ["θ₁", "θ₂", "θ₃"]
    panels = []
    for i in 1:3
        p = plot(; xlabel = lab[i], ylabel = "density", legend = i == 1 ? :topright : false, title = "marginal $(lab[i])")
        for (name, ch, col) in models
            stephist!(p, ch[i, :]; normalize = :pdf, bins = 60, color = col, lw = 2, label = name)
        end
        vline!(p, [S.θ_true[i]]; color = :black, ls = :dash, label = i == 1 ? "truth" : "")
        push!(panels, p)
    end
    for (i, j) in [(1, 2), (1, 3), (2, 3)]
        p = plot(; xlabel = lab[i], ylabel = lab[j], legend = false, title = "$(lab[i]) vs $(lab[j])")
        ref_ch = models[1][2]; k = 1:max(1, size(ref_ch, 2) ÷ 1500):size(ref_ch, 2)
        scatter!(p, ref_ch[i, k], ref_ch[j, k]; ms = 1.5, alpha = 0.25, color = models[1][3], markerstrokewidth = 0)
        for (name, ch, col) in models
            m, Σ = vec(mean(ch, dims = 2)), cov(ch')
            Cc = cholesky(Symmetric(Σ[[i, j], [i, j]])).L; r = sqrt(-2 * log(0.1))
            pts = [m[[i, j]] + r * Cc * [cos(t), sin(t)] for t in range(0, 2π, length = 200)]
            plot!(p, first.(pts), last.(pts); color = col, lw = 2)
        end
        scatter!(p, [S.θ_true[i]], [S.θ_true[j]]; marker = :star5, ms = 9, color = :black)
        push!(panels, p)
    end
    plt = plot(panels...; layout = (2, 3), size = (1500, 850), margin = 4Plots.mm,
               plot_title = @sprintf("%s ROM trained far from the posterior (shift %.1f, n = %d): L0 samples, 90%% ellipses of each chain",
                                     PLOT_GREEDY ? "Greedy" : "Small", PLOT_SHIFT, size(R.U, 2)))
    out = joinpath(@__DIR__, "rom_far_plot$(PLOT_TAG).png")
    savefig(plt, out)
    println("\nsaved ", out)
end

far_plot()
