# =============================================================================
#  Convergence of the greedy ROM (task T2) and effectivity of its error estimate η (T3).
#
#  T2: along the greedy (Algorithm 1, greedy_rom in rom.jl), the largest η/σ on the
#  training set Ξ, which the greedy drives below τ, and the largest true error ‖F - F₁‖/σ
#  on the test set, against the basis size n (rom_greedy.png).
#
#  T3: on a test set of prior draws, independent of the greedy's training set, compare the
#  true ROM error ‖F - F₁‖₂ with the Gauss–Radau estimate η = ‖F̃₂ - F₁‖₂ (rom.jl) at
#  every data frequency s_ℓ, for a few ROMs:
#    - the fraction of points above the diagonal (‖F - F₁‖ > η: η underestimates) and
#      the worst ratio ‖F - F₁‖/η, the practical cost of dropping κ(P) (slide 11);
#    - the Löwner bracket F₁ ⪯ F ⪯ F̃₂ at a few real s > 0, where it must hold.
#  Errors are in units of the noise level σ_ℓ = ε max|F_true(s_ℓ)| of mcmc_inversion.jl.
#
#  Run from the repository root:   julia -t auto --project=. exploratory/rom_effectivity.jl [--recompute]
#  Results in results/rom_effectivity.jls, the plots in rom_greedy.png (T2) and
#  rom_effectivity.png (T3).
# =============================================================================

const MAKE_PLOTS = true   # set to false to skip loading Plots

using LinearAlgebra, Printf, Random, Serialization, Statistics
using Dates: now
include(joinpath(@__DIR__, "..", "forward2d.jl"))   # model, heaters, svals, forward_data, solve_shifted
include(joinpath(@__DIR__, "..", "rom.jl"))         # build_rom, greedy_rom, rom_estimate

MAKE_PLOTS && using Plots

# ---- setup, as in mcmc_inversion.jl -------------------------------------------------
const FOM = (acc = 4, r = 1, method = :projection, basis = :lgl, walls = :robin)
m = targets_model(FOM.acc, FOM.r; method = FOM.method, basis = FOM.basis, walls = FOM.walls)
L = surface_loads(m)
truth_file = joinpath(@__DIR__, "..", "results", "truth_sharp_robin_top.jls")
isfile(truth_file) || error("run fom_inversion.jl first, it writes the truth data to $truth_file")
truth = deserialize(truth_file)
get(truth.settings, :a_heater, nothing) == a_heater ||
    error("the truth data in $truth_file are for other heaters: run fom_inversion.jl first")
const ε = 1e-3
σ_noise = [ε * maximum(abs, F) for F in truth.F]  # σ_ℓ
const μ = log.(1 .+ 0.9 .* c_true)                # prior mean (θ_nominal of mcmc_inversion.jl)
const σ_prior = fill(0.3, 3)

# ---- the ROMs and the test ----------------------------------------------------------
const ROMS = [(name = "greedy, τ = 0.1", build = :greedy, τ = 0.1),
              (name = "greedy, τ = 3", build = :greedy, τ = 3.0),
              (name = "fixed points, tol = 3e-2", build = :training, tol = 3e-2)]
const N_TRAIN, XI_SEED = 1000, 1                  # greedy's Ξ, as in mcmc_inversion.jl
const N_TEST, TEST_SEED = 100, 2                  # the test set: prior draws, own seed
const S_REAL = [0.1, 1.0, 10.0, 100.0]            # real s for the Löwner bracket
const N_BRACKET = 10                              # test points used for the bracket

# returns (ROM, history); the history (greedy only) gets `callback(R)` at every step
function make_rom(cfg; callback = nothing)
    if cfg.build == :training                     # 7 points: μ and ±0.3 in each θᵢ
        θ_train = [μ]
        for i in 1:3, δ in (-0.3, 0.3)
            push!(θ_train, μ .+ δ .* (1:3 .== i))
        end
        return build_rom(m, L, θ_train; tol = cfg.tol), []
    end
    rng = Xoshiro(XI_SEED)
    Ξ = [[μ .+ σ_prior .* randn(rng, 3) for _ in 1:N_TRAIN];
         vec([μ .+ 3.5 .* σ_prior .* [a, b, c] for a in (-1, 1), b in (-1, 1), c in (-1, 1)])]
    println("Greedy ROM, τ = $(cfg.τ):")
    return greedy_rom(m, L, Ξ, cfg.τ .* σ_noise; callback)
end

function compute()
    rng = Xoshiro(TEST_SEED)
    θs = [μ .+ σ_prior .* randn(rng, 3) for _ in 1:N_TEST]
    println("FOM data at the $N_TEST test points ...")
    F = [[sol.F for sol in forward_data(L, m.W, m.op(exp.(θ) .- 1))] for θ in θs]
    Freal = [[real(transpose(L) * solve_shifted(m.op(exp.(θ) .- 1), m.W, L, s)[1]) for s in S_REAL]
             for θ in θs[1:N_BRACKET]]
    # at every greedy step: the largest true error and η on the test set, per frequency (in σ)
    function on_test(R)
        est = [rom_estimate(R, θ) for θ in θs]
        err = [maximum(opnorm(F[k][ℓ] - est[k].F1[ℓ]) for k in 1:N_TEST) / σ_noise[ℓ] for ℓ in eachindex(svals)]
        return (; err, η = [maximum(est[k].η[ℓ] for k in 1:N_TEST) / σ_noise[ℓ] for ℓ in eachindex(svals)])
    end
    out = map(ROMS) do cfg
        R, history = make_rom(cfg; callback = on_test)
        est = [rom_estimate(R, θ) for θ in θs]
        err = [opnorm(F[k][ℓ] - est[k].F1[ℓ]) / σ_noise[ℓ] for k in 1:N_TEST, ℓ in eachindex(svals)]
        η = [est[k].η[ℓ] / σ_noise[ℓ] for k in 1:N_TEST, ℓ in eachindex(svals)]
        # Löwner bracket at real s: the smallest eigenvalues of F - F₁ and F̃₂ - F, relative
        # to ‖F‖, over the bracket points (both must be ≥ 0 up to rounding)
        lower, upper = zeros(length(S_REAL)), zeros(length(S_REAL))
        for (j, s) in enumerate(S_REAL)
            ev = map(1:N_BRACKET) do k
                e, Fk = rom_estimate(R, θs[k]; s = [s]), Freal[k][j]
                (eigmin(Symmetric(Fk - real(e.F1[1]))), eigmin(Symmetric(real(e.F2[1]) - Fk))) ./ opnorm(Fk)
            end
            lower[j], upper[j] = minimum(first.(ev)), minimum(last.(ev))
        end
        (; cfg.name, n = size(R.U, 2), err, η, lower, upper, history)
    end
    return (; θs, out)
end

sfmt(s) = real(s) == 0 ? @sprintf("%.4gi", imag(s)) : @sprintf("%.4g", real(s))

function report(R)
    @printf("Test set: %d prior draws (seed %d). Errors in units of the noise level σ_ℓ.\n", N_TEST, TEST_SEED)
    for r in R.out
        ratio = r.err ./ r.η
        @printf("\n%s: n = %d\n", r.name, r.n)
        @printf("  ‖F - F₁‖/η over all %d points: median %.1e, worst %.2e; above the diagonal (η too small): %.1f %%\n",
                length(ratio), median(ratio), maximum(ratio), 100 * mean(ratio .> 1))
        @printf("  %8s  %12s  %12s  %14s  %12s\n", "s", "max ‖F-F₁‖/σ", "max η/σ", "median ratio", "worst ratio")
        for ℓ in eachindex(svals)
            @printf("  %8s  %12.2e  %12.2e  %14.1e  %12.2e\n", sfmt(svals[ℓ]), maximum(r.err[:, ℓ]),
                    maximum(r.η[:, ℓ]), median(ratio[:, ℓ]), maximum(ratio[:, ℓ]))
        end
        println("  Löwner bracket F₁ ⪯ F ⪯ F̃₂ at real s (smallest eigenvalue / ‖F‖ over $N_BRACKET points):")
        for (j, s) in enumerate(S_REAL)
            ok = min(r.lower[j], r.upper[j]) >= -1e-12
            @printf("  %8s  F - F₁: %+.1e   F̃₂ - F: %+.1e   %s\n", sfmt(s), r.lower[j], r.upper[j],
                    ok ? "holds" : "VIOLATED")
        end
    end
end

function plot_effectivity(R)
    # the frequencies are ordered: one sequential hue, light (lowest ω) to dark (highest)
    ramp = cgrad(["#9ec5f0", "#08306b"])
    colors = [ramp[t] for t in range(0, 1, length = length(svals))]
    panels = map(enumerate(R.out)) do (k, r)
        ratio = r.err ./ r.η
        lo, hi = extrema([vec(r.err); vec(r.η); 1.0])
        lo, hi = lo / 3, hi * 3
        p = plot(xscale = :log10, yscale = :log10, xlims = (lo, hi), ylims = (lo, hi),
                 xlabel = "η / σ", ylabel = k == 1 ? "‖F - F₁‖ / σ" : "", framestyle = :box,
                 gridalpha = 0.15, legend = k == 1 ? :topleft : false, titlefontsize = 10,
                 title = @sprintf("%s, n = %d\n%.0f %% above the diagonal, worst ratio %.1e",
                                  r.name, r.n, 100 * mean(ratio .> 1), maximum(ratio)))
        plot!(p, [lo, hi], [lo, hi], color = :black, linewidth = 1, label = "‖F - F₁‖ = η")
        hline!(p, [1.0], color = "#8a8984", linewidth = 1, linestyle = :dash, label = "noise level σ")
        for ℓ in eachindex(svals)
            scatter!(p, r.η[:, ℓ], r.err[:, ℓ], color = colors[ℓ], markersize = 4,
                     markerstrokewidth = 0, alpha = 0.85, label = "s = " * sfmt(svals[ℓ]))
        end
        p
    end
    fig = plot(panels..., layout = (1, length(panels)), size = (1500, 500), left_margin = 6Plots.mm,
               bottom_margin = 6Plots.mm, top_margin = 3Plots.mm)
    savefig(fig, joinpath(@__DIR__, "rom_effectivity.png"))
    println("\nSaved rom_effectivity.png")
end

# T2: the greedy's convergence, from the longest greedy history (the smallest τ; with the
# same Ξ the greedy for a larger τ is the start of the same sequence)
function plot_greedy(R)
    k = argmax([length(r.history) for r in R.out])
    h, τs = R.out[k].history, [cfg.τ for cfg in ROMS if cfg.build == :greedy]
    n = [e.n for e in h]
    ηΞ = [e.ratio * ROMS[k].τ for e in h]                 # max η/σ on Ξ (the ratio is η/(τσ))
    errT = [maximum(e.info.err) for e in h]               # max true error/σ on the test set
    ηT = [maximum(e.info.η) for e in h]                   # max η/σ on the test set
    p1 = plot(yscale = :log10, xlabel = "basis size n", ylabel = "largest error / σ", framestyle = :box,
              gridalpha = 0.15, legend = :topright, title = "greedy (Algorithm 1): all frequencies",
              titlefontsize = 10)
    for τ in τs
        hline!(p1, [τ], color = "#8a8984", linewidth = 1, linestyle = :dash, label = "")
        annotate!(p1, n[1], τ, text("  τ = $τ", 8, "#8a8984", :left, :bottom))
    end
    hline!(p1, [1.0], color = "#8a8984", linewidth = 1, linestyle = :dot, label = "")
    annotate!(p1, n[1], 1.0, text("  noise level σ", 8, "#8a8984", :left, :top))
    plot!(p1, n, ηΞ, color = "#2a78d6", linewidth = 2, marker = :circle, markersize = 4, markerstrokewidth = 0,
          label = "η, training set Ξ (greedy's criterion)")
    plot!(p1, n, ηT, color = "#2a78d6", linewidth = 1.5, linestyle = :dash, label = "η, test set")
    plot!(p1, n, errT, color = "#eb6834", linewidth = 2, marker = :circle, markersize = 4, markerstrokewidth = 0,
          label = "true error ‖F - F₁‖, test set")
    # per frequency: the true error on the test set, light (lowest ω) to dark (highest)
    ramp = cgrad(["#9ec5f0", "#08306b"])
    p2 = plot(yscale = :log10, xlabel = "basis size n", ylabel = "largest ‖F - F₁‖ / σ, test set",
              framestyle = :box, gridalpha = 0.15, legend = :topright, title = "true error per frequency",
              titlefontsize = 10)
    hline!(p2, [1.0], color = "#8a8984", linewidth = 1, linestyle = :dot, label = "noise level σ")
    for ℓ in eachindex(svals)
        plot!(p2, n, [e.info.err[ℓ] for e in h], color = ramp[(ℓ - 1) / (length(svals) - 1)], linewidth = 2,
              label = "s = " * sfmt(svals[ℓ]))
    end
    fig = plot(p1, p2, layout = (1, 2), size = (1400, 520), left_margin = 6Plots.mm, bottom_margin = 6Plots.mm)
    savefig(fig, joinpath(@__DIR__, "rom_greedy.png"))
    println("Saved rom_greedy.png")
end

# -----------------------------------------------------------------------------
# Run: load the saved numbers if they match the settings, else compute and save
# -----------------------------------------------------------------------------
const RESULTS_FILE = joinpath(@__DIR__, "..", "results", "rom_effectivity.jls")
settings = (; FOM, a_heater, svals, c_true, xcuts, ycuts, target_blocks, ε, μ, σ_prior, ROMS, N_TRAIN, XI_SEED, N_TEST, TEST_SEED, S_REAL, N_BRACKET)
R = isfile(RESULTS_FILE) && !("--recompute" in ARGS) ? deserialize(RESULTS_FILE) : nothing
if R !== nothing && R.settings == settings && all(r -> hasproperty(r, :history), R.out)   # (older files: no history)
    println("Loaded the numbers from results/$(basename(RESULTS_FILE)) (computed $(R.computed))")
else
    R = (; settings, computed = string(now()), compute()...)
    mkpath(dirname(RESULTS_FILE))
    serialize(RESULTS_FILE, R)
    println("Saved the numbers to results/$(basename(RESULTS_FILE))")
end
report(R)
MAKE_PLOTS && (plot_greedy(R); plot_effectivity(R))
