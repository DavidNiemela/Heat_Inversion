# =============================================================================
#  Report Section 4.5: L1 against L2, with γ uncalibrated (γ = 1: η taken at face value) and
#  with γ_ℓ calibrated, for ROMs whose η sits below and above the noise level.
#
#    2a  non-greedy ROM: the 7-point cross μ ± 0.3 eᵢ around the prior mean, at tolerances tol
#    2b  greedy ROM (Algorithm 1, Ξ = 1000 prior draws + 8 corners), at tolerances τ (η ≤ τσ on Ξ)
#
#  For each ROM: η/σ and the true error/σ at the FOM MAP (largest over ℓ), then the chains
#    L1         ROM, variance σ²
#    L2 γ=1     ROM, variance σ² + η²            (uncalibrated: η overestimates the error)
#    L2 cal     ROM, variance σ² + γ_ℓ η²,  γ_ℓ = mean|F - F₁|² / mean η² on FAR_NCAL FOM
#               evaluations at L1's MAP ± 3 Laplace sd (per data set, as in exploratory/rom_far_plot.jl)
#  against the saved FOM chain L0 (same data, noise, prior; latest run of mcmc_inversion.jl;
#  for the other noise seeds the FOM Laplace approximation, see far_setup in rom_far.jl):
#  offset of the mean and sd ratio (in L0 sd), z of the truth, 90 % coverage.
#  Figure rom_l1l2.png: one row per ROM, 2D marginals with L0's samples and 90 % ellipses.
#
#  Run from this folder:   julia -t auto --project=. rom_l1l2.jl
#  Env: L1L2_ROMS (default "cross:3e-2,cross:1e-3,cross:1e-6,greedy:0.1,greedy:3"), L1L2_N (default 40000),
#  NOISE_SEEDS (noise draws, default "512"; e.g. "512:521": one run per data set, seeds other than
#  512 saved as results/seeds/rom_l1l2_seed<seed>.jls and .png).
# =============================================================================

ENV["ROM_FAR"] = "none"
include("rom_far.jl")      # far_setup, far_map, far_rwm, far_calibrate, F_fom, Fjac_rom, FAR_ENTRIES, FAR_NCAL
using Plots
BLAS.set_num_threads(1)     # small n × n ROM systems: a threaded BLAS only adds overhead (and chains may run on threads)

const LL_ROMS = [(kind = Symbol(split(s, ":")[1]), tol = parse(Float64, split(s, ":")[2]))
                 for s in split(get(ENV, "L1L2_ROMS", "cross:3e-2,cross:1e-3,cross:1e-6,greedy:0.1,greedy:3"), ",")]
const LL_N = parse(Int, get(ENV, "L1L2_N", "40000"))

function make_rom_ll(S, spec)
    if spec.kind == :cross
        θ_train = [[S.μ]; [S.μ .+ δ .* (1:3 .== i) for i in 1:3 for δ in (-0.3, 0.3)]]
        return build_rom(S.m, S.L, θ_train; tol = spec.tol), "cross, tol $(spec.tol)"
    end
    rng = Xoshiro(1)
    Ξ = [[S.μ .+ S.σ_prior .* randn(rng, 3) for _ in 1:1000];
         vec([S.μ .+ 3.5 .* S.σ_prior .* [a, b, c] for a in (-1, 1), b in (-1, 1), c in (-1, 1)])]
    R, _ = greedy_rom(S.m, S.L, Ξ, spec.tol .* S.rn.σ; verbose = false)
    return R, "greedy, τ = $(spec.tol)"
end

function l1l2(seed = 512)
    S = far_setup(seed); rn = S.rn
    θ_fom = rn.θ_map_fom
    Ff = F_fom(S, θ_fom)
    logprior(θ) = -0.5 * sum(((θ .- S.μ) ./ S.σ_prior) .^ 2)
    function misfit(F, v)
        Φ = 0.0
        for ℓ in eachindex(svals), (j, l) in FAR_ENTRIES
            Φ += abs2(rn.d[ℓ][j, l] - F[ℓ][j, l]) / v[ℓ] + log(π * v[ℓ])
        end
        return Φ
    end
    cut(ch) = ch[:, ceil(Int, 0.1 * size(ch, 2)) + 1:end]
    ref = cut(rn.chain_fom); mref, sref = vec(mean(ref, dims = 2)), vec(std(ref, dims = 2))
    fmt(v, f) = join([Printf.format(Printf.Format(f), x) for x in v], " ")
    @printf("noise seed %d; reference L0: %s (%d samples after burn-in); chains of %d steps; γ_ℓ calibrated on %d FOM evaluations\n",
            seed, S.l0, size(ref, 2), LL_N, FAR_NCAL)

    results = []
    for spec in LL_ROMS
        R, name = make_rom_ll(S, spec)
        est = rom_estimate(R, θ_fom)
        err = [opnorm(Ff[ℓ] - est.F1[ℓ]) / rn.σ[ℓ] for ℓ in eachindex(svals)]
        η = est.η ./ rn.σ
        @printf("\n=== %s: n = %d; at the FOM MAP, largest over ℓ: err/σ = %.2e, η/σ = %.2e ===\n", name, size(R.U, 2),
                maximum(err), maximum(η))
        @printf("  per ℓ  err/σ: %s\n         η/σ  : %s\n", fmt(err, "%.1e"), fmt(η, "%.1e"))
        θ_map, ok, J = far_map(S, θ -> Fjac_rom(R, θ))
        ok || (println("  Gauss–Newton did not converge, skipped"); continue)
        Σ_lap = inv(2 * (J' * J))
        rng = Xoshiro(512)
        lp1(θ) = -misfit([rom_data(R, θ, s)[1] for s in svals], rn.σ .^ 2) + logprior(θ)
        ch1, _ = far_rwm(lp1, θ_map, 2.38^2 / 3 * Σ_lap, LL_N, rng)
        C = cholesky(Symmetric(Σ_lap)).L
        rngc = Xoshiro(3)
        θcal = [θ_map + 3.0 * (C * randn(rngc, 3)) for _ in 1:FAR_NCAL]
        γcal = far_calibrate(S, R, θcal, [F_fom(S, θ) for θ in θcal])
        @printf("  calibrated γ_ℓ: %s\n", fmt(γcal, "%.1e"))
        chains = [("L1", cut(ch1))]
        for (vname, γ) in (("L2 γ=1", ones(length(svals))), ("L2 cal", γcal))
            lp2 = let γ = γ
                θ -> (e = rom_estimate(R, θ); -misfit(e.F1, rn.σ .^ 2 .+ γ .* e.η .^ 2) + logprior(θ))
            end
            pilot, _ = far_rwm(lp2, θ_map, 2.38^2 / 3 * Σ_lap, 3000, rng)
            P = pilot[:, 1500:end]
            ch2, _ = far_rwm(lp2, vec(mean(P, dims = 2)), 2.38^2 / 3 * cov(P'), LL_N, rng)
            push!(chains, (vname, cut(ch2)))
        end
        @printf("  %-8s %-22s %-18s %-18s %s\n", "", "offset / L0 sd", "sd / L0 sd", "z of truth", "covers")
        for (vname, ch) in chains
            mc, sc = vec(mean(ch, dims = 2)), vec(std(ch, dims = 2))
            cover = [(quantile(ch[i, :], 0.05) ≤ S.θ_true[i] ≤ quantile(ch[i, :], 0.95)) ? "y" : "n" for i in 1:3]
            @printf("  %-8s %-22s %-18s %-18s %s\n", vname, fmt((mc .- mref) ./ sref, "%+.2f"), fmt(sc ./ sref, "%.2f"),
                    fmt((S.θ_true .- mc) ./ sc, "%+.1f"), join(cover))
        end
        flush(stdout)
        push!(results, (; spec, name, n = size(R.U, 2), err, η, γcal, chains))
    end
    jls = far_out(joinpath(@__DIR__, "results", "rom_l1l2.jls"), seed)
    serialize(jls, (; roms = LL_ROMS, N = LL_N, results, θ_true = S.θ_true, seed))

    # figure: one row per ROM, the three 2D marginals
    cols = Dict("L1" => "#2a78d6", "L2 γ=1" => "#d62a5b", "L2 cal" => "#5b2a86")
    lab = ["θ₁", "θ₂", "θ₃"]
    panels = []
    for (r, res) in enumerate(results), (c, (i, j)) in enumerate([(1, 2), (1, 3), (2, 3)])
        p = plot(; xlabel = lab[i], ylabel = lab[j], legend = (r == 1 && c == 1) ? :topright : false, legendfontsize = 7,
                 title = c == 1 ? @sprintf("%s (n = %d), η/σ = %.1g, err/σ = %.1g", res.name, res.n, maximum(res.η),
                                           maximum(res.err)) : "", titlefontsize = 9, titlelocation = :left)
        k = 1:max(1, size(ref, 2) ÷ 1500):size(ref, 2)
        scatter!(p, ref[i, k], ref[j, k]; ms = 1.5, alpha = 0.25, color = "#eb6834", markerstrokewidth = 0, label = "L0 samples")
        for (vname, ch) in [("L0", ref); res.chains]
            m, Cv = vec(mean(ch, dims = 2)), cov(ch')
            Cc = cholesky(Symmetric(Cv[[i, j], [i, j]])).L; rr = sqrt(-2 * log(0.1))
            pts = [m[[i, j]] + rr * Cc * [cos(t), sin(t)] for t in range(0, 2π, length = 200)]
            plot!(p, first.(pts), last.(pts); color = get(cols, vname, "#eb6834"), lw = 2, label = vname)
        end
        scatter!(p, [S.θ_true[i]], [S.θ_true[j]]; marker = :star5, ms = 8, color = :black, label = "truth")
        push!(panels, p)
    end
    plt = plot(panels...; layout = (length(results), 3), size = (1400, 380 * length(results)), margin = 4Plots.mm,
               plot_title = "L1 against L2 (γ = 1 and calibrated γ_ℓ): 90% ellipses against L0")
    png = far_out(joinpath(@__DIR__, "rom_l1l2.png"), seed)
    savefig(plt, png)
    println("\nsaved ", relpath(png, @__DIR__), ", ", relpath(jls, @__DIR__))
end

foreach(l1l2, NOISE_SEEDS)
