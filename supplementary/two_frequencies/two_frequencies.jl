# =============================================================================
#  Inversion with only two of the eight frequencies (a test, not in the report).
#
#  The report's data set has 8 frequencies × 10 independent entries = 80 complex data. Here the
#  same noisy data (noise seed 512, ε = 1e-3: the draw of noisy_data in mcmc_inversion.jl) are
#  restricted to two frequencies in the middle of the range, by default ω₄ = 10^{9/7} ≈ 19.3
#  and ω₅ = 10^{12/7} ≈ 51.8 (20 complex data). FOM only, no ROM, the prior of the report.
#    1. Noise-free: the data-only standard deviation of each θᵢ, sqrt(diag((2JᵀJ)⁻¹)) with J the
#       Jacobian of the data weighted by 1/σ_ℓ at the truth, for each frequency alone, for the
#       two frequencies and for all eight (how well the data alone determine each target; the
#       prior sd is 0.3). Gauss–Newton on the noise-free data of the two frequencies, without
#       prior, from the nominal values and from k = k0, as in fom_inversion.jl.
#    2. Noisy: MAP and Laplace approximation with two and with eight frequencies, and a FOM
#       random-walk Metropolis chain with two frequencies (proposal 2.38²/3 times the Laplace
#       covariance, the first 10 % dropped), against the FOM chain of mcmc_inversion.jl (eight
#       frequencies) when results/mcmc_inversion.jls holds it for the same data.
#
#  Run from this folder:   julia -t 4 --project=../.. two_frequencies.jl [--recompute]
#  Needs ../../results/truth_sharp_robin_top.jls (fom_inversion.jl); uses the FOM chain in
#  ../../results/mcmc_inversion.jls (mcmc_inversion.jl) if it is there.
#  Env: TF_FREQS (indices into svals, default "4,5"; any number of them), TF_N (chain length,
#  default 2000).
#  Output: results/two_frequencies_<freqs>.jls (reused when the settings are unchanged) and
#  two_frequencies_<freqs>.png in this folder.
# =============================================================================

using LinearAlgebra, Printf, Random, Serialization, Statistics
using Dates: now
include(joinpath(@__DIR__, "..", "..", "forward2d.jl"))   # targets_model, surface_loads, solve_shifted, svals, c_true
using Plots
BLAS.set_num_threads(1)     # the frequencies run on the Julia threads

const TF_FREQS = parse.(Int, split(get(ENV, "TF_FREQS", "4,5"), ","))
const TF_N     = parse(Int, get(ENV, "TF_N", "2000"))
all(k -> 1 <= k <= length(svals), TF_FREQS) || error("TF_FREQS: indices from 1 to $(length(svals))")
const TF_TAG   = join(TF_FREQS, "_")
const ALL      = collect(eachindex(svals))
const ω        = imag.(svals)

# the setting of mcmc_inversion.jl
const ε, SEED  = 1e-3, 512
const θ_true   = log.(1 .+ c_true)
const μ        = log.(1 .+ (1.0 - 1e-1) .* c_true)  # prior mean: the manufacturing values (as written there)
const σ_prior  = fill(0.3, 3)
const entries  = [(j, l) for l in 1:4 for j in 1:l]  # upper triangle j ≤ l (F is symmetric)
const θ_starts = (("from the nominal values", log.([4.0, 0.6, 2.5])), ("from k = k0", zeros(3)))   # fom_inversion.jl
const tnames   = ["D₁ (depth 0.20–0.45)", "D₂ (depth 0.45–0.60)", "D₃ (depth 0.60–0.80)"]

m = targets_model(4, 1; method = :projection, basis = :lgl, walls = :robin)   # the FOM (LGL 4, h = 1/80)
L = surface_loads(m)
truth_file = joinpath(@__DIR__, "..", "..", "results", "truth_sharp_robin_top.jls")
isfile(truth_file) || error("run fom_inversion.jl first, it writes the truth data to $truth_file")
d_true = deserialize(truth_file).F
σ = [ε * maximum(abs, F) for F in d_true]            # σ_ℓ = ε max|F_true(s_ℓ)|
rng = Xoshiro(SEED)                                   # the draw of noisy_data in mcmc_inversion.jl
d = [d_true[ℓ] + σ[ℓ] * (randn(rng, 4, 4) + im * randn(rng, 4, 4)) / √2 for ℓ in ALL]

# FOM data at θ on the frequencies ks (threaded over ks); with `jac`, per frequency the pair
# (F, [∂F/∂c₁, ∂F/∂c₂, ∂F/∂c₃]) with ∂F/∂cᵢ = -Uᵀ Aᵢ U (as in fom_inversion.jl)
function fom(θ, ks; jac = false)
    A = m.op(exp.(θ) .- 1)
    out = Vector{Any}(undef, length(ks))
    Threads.@threads for i in eachindex(ks)
        U = solve_shifted(A, m.W, L, svals[ks[i]])[1]
        F = transpose(L) * U
        out[i] = jac ? (F, [-transpose(U) * (m.Ai[t] * U) for t in 1:3]) : F
    end
    return out
end

# the residuals of the data on ks weighted by 1/σ_ℓ and their Jacobian in θ (real and imaginary
# parts stacked); with `prior`, the rows (θ - μ)/(√2 σ_prior) appended, so that
# |r|² = Φ(θ) + ½ |(θ - μ)/σ_prior|² = -log posterior + const (as in mcmc_inversion.jl)
function residual(θ, ks, data; prior = true)
    rc, Jc = ComplexF64[], Vector{ComplexF64}[]
    for (k, (F, dF)) in zip(ks, fom(θ, ks; jac = true))
        for (j, l) in entries
            push!(rc, (F[j, l] - data[k][j, l]) / σ[k])
            push!(Jc, [dF[t][j, l] * exp(θ[t]) / σ[k] for t in 1:3])   # ∂cₜ/∂θₜ = e^θₜ
        end
    end
    J = permutedims(reduce(hcat, Jc))
    r, J = [real(rc); imag(rc)], [real(J); imag(J)]
    prior || return r, J
    return [r; (θ .- μ) ./ (√2 .* σ_prior)], [J; Diagonal(1 ./ (√2 .* σ_prior))]
end

# Gauss–Newton with Levenberg–Marquardt damping on |r|², as in fom_inversion.jl; stops when the
# step is below 1e-9 or after maxit steps. Returns the minimiser, |r|², J there and the steps.
function gauss_newton(θ0, ks, data; prior = true, maxit = 50)
    θ, λ = copy(θ0), 1e-3
    r, J = residual(θ, ks, data; prior)
    Φ, steps, done = sum(abs2, r), 0, false
    while !done && steps < maxit
        g, H = J' * r, J' * J
        while true
            Δ = -((H + λ * Diagonal(diag(H))) \ g)
            norm(Δ) < 1e-9 && (done = true; break)
            rn, Jn = residual(θ + Δ, ks, data; prior)
            Φn = sum(abs2, rn)
            if Φn < Φ
                θ, r, J, Φ, λ = θ + Δ, rn, Jn, Φn, max(λ / 10, 1e-12)
                steps += 1
                break
            end
            λ *= 10
        end
    end
    return (; θ, Φ, J, steps)
end

# log posterior with the FOM on ks (no derivatives), for the chain
function logpost(θ, ks)
    Φ = 0.0
    for (k, F) in zip(ks, fom(θ, ks))
        for (j, l) in entries
            Φ += abs2(d[k][j, l] - F[j, l]) / σ[k]^2
        end
    end
    return -Φ - 0.5 * sum(abs2, (θ .- μ) ./ σ_prior)
end

# random-walk Metropolis from θ0 with proposal covariance Σprop (as rwm in mcmc_inversion.jl)
function rwm(lp_fun, θ0, Σprop, N, rng)
    C = cholesky(Symmetric(Σprop)).L
    θ, lp = copy(θ0), lp_fun(θ0)
    chain, nacc = zeros(3, N), 0
    for i in 1:N
        θp = θ + C * randn(rng, 3)
        lpp = lp_fun(θp)
        if log(rand(rng)) < lpp - lp
            θ, lp = θp, lpp
            nacc += 1
        end
        chain[:, i] = θ
    end
    return chain, nacc / N
end

# effective sample size by batch means (as in mcmc_inversion.jl)
function ess(x)
    N = length(x); b = round(Int, √N); a = div(N, b)
    return N * var(x) / (a * var([mean(x[(i - 1) * a + 1:i * a]) for i in 1:b]))
end

# rows of the frequencies ks in a Jacobian over all frequencies (real parts, then imaginary parts)
function rows(ks)
    ne = length(entries)
    re = reduce(vcat, [(k - 1) * ne .+ (1:ne) for k in ks])
    return [re; length(ALL) * ne .+ re]
end
data_sd(J) = sqrt.(diag(inv(2 * (J' * J))))         # sd of θ from the data alone (no prior)

function compute()
    # 1. noise-free: data-only sd at the truth, one Jacobian over all frequencies
    t = @elapsed (J8 = residual(θ_true, ALL, d_true; prior = false)[2])
    @printf("one FOM evaluation with all 8 frequencies and the Jacobian: %.2f s\n", t)
    sd_single = reduce(vcat, [permutedims(data_sd(J8[rows([k]), :])) for k in ALL])   # 8 × 3
    sd_sel, sd_all = data_sd(J8[rows(TF_FREQS), :]), data_sd(J8)
    gn_free = map(θ_starts) do (name, θ0)
        (; name, gauss_newton(θ0, TF_FREQS, d_true; prior = false)...)
    end
    # 2. noisy data: MAP and Laplace with the selected and with all frequencies
    println("MAP with $(length(TF_FREQS)) frequencies ...")
    g_sel = gauss_newton(μ, TF_FREQS, d)
    println("MAP with all 8 frequencies ...")
    g_all = gauss_newton(g_sel.θ, ALL, d)
    map_sel = (θ = g_sel.θ, Σ = Symmetric(inv(2 * (g_sel.J' * g_sel.J))), steps = g_sel.steps)
    map_all = (θ = g_all.θ, Σ = Symmetric(inv(2 * (g_all.J' * g_all.J))), steps = g_all.steps)
    println("FOM chain with $(length(TF_FREQS)) frequencies, $TF_N steps ...")
    t = @elapsed ((chain, acc) = rwm(θ -> logpost(θ, TF_FREQS), map_sel.θ, 2.38^2 / 3 * map_sel.Σ, TF_N, Xoshiro(1)))
    @printf("  %.0f s, acceptance %.2f\n", t, acc)
    return (; sd_single, sd_sel, sd_all, gn_free, map_sel, map_all, chain = chain[:, (TF_N ÷ 10 + 1):end], acc)
end

# the FOM chain of mcmc_inversion.jl for these data (all 8 frequencies), if saved: the latest run
# with the same noisy data and prior, the first 10 % dropped
function reference_chain()
    file = joinpath(@__DIR__, "..", "..", "results", "mcmc_inversion.jls")
    isfile(file) || return nothing
    same(r) = hasproperty(r, :chain_fom) && hasproperty(r, :d) && length(r.d) == length(ALL) &&
              all(isapprox(r.d[ℓ], d[ℓ]; rtol = 1e-12) for ℓ in ALL) &&
              isapprox(r.settings.μ, μ) && isapprox(r.settings.σ_prior, σ_prior)
    runs = filter(same, Any[deserialize(file)...])
    isempty(runs) && return nothing
    c = runs[argmax([r.computed for r in runs])].chain_fom
    return c[:, (size(c, 2) ÷ 10 + 1):end]
end

# ---- Run: load the saved numbers if the settings match, else compute and save --------------
file = joinpath(@__DIR__, "results", "two_frequencies_$(TF_TAG).jls")
settings = (; TF_FREQS, TF_N, ε, SEED, μ, σ_prior, d_true)
saved = isfile(file) && !("--recompute" in ARGS) ? deserialize(file) : nothing
if saved !== nothing && saved.settings == settings
    R = saved
    println("Loaded the numbers from results/$(basename(file)) (computed $(R.computed))")
else
    R = (; settings, computed = string(now()), compute()...)
    mkpath(dirname(file))
    serialize(file, R)
    println("Saved the numbers to results/$(basename(file))")
end
ref = reference_chain()

fstr(ks) = join([@sprintf("%.3g", ω[k]) for k in ks], ", ")
nsel = length(TF_FREQS)
@printf("\nFrequencies used: ω = %s (indices %s): %d complex data, against %d with all 8\n",
        fstr(TF_FREQS), join(TF_FREQS, ","), nsel * length(entries), length(ALL) * length(entries))

println("\n1. Noise-free. Data-only sd of θᵢ = log(kᵢ/k0) at the truth, sqrt(diag((2JᵀJ)⁻¹)) (prior sd 0.3):")
@printf("  %-22s %10s %10s %10s\n", "", "D₁", "D₂", "D₃")
for k in ALL
    @printf("  ω = %-7.3g alone %s %10.3g %10.3g %10.3g\n", ω[k], k in TF_FREQS ? "*" : " ", R.sd_single[k, :]...)
end
@printf("  %-22s %10.3g %10.3g %10.3g\n", "ω = " * fstr(TF_FREQS), R.sd_sel...)
@printf("  %-22s %10.3g %10.3g %10.3g\n", "all 8 frequencies", R.sd_all...)
println("  Gauss–Newton on the noise-free data of the selected frequencies, no prior:")
for g in R.gn_free
    @printf("    %-24s %2d steps, k/k0 = %s (true 5, 0.5, 3), Φ = %.2g\n", g.name, g.steps,
            join([@sprintf("%.4f", k) for k in exp.(g.θ)], ", "), g.Φ)
end

println("\n2. Noisy data (seed $SEED, ε = $ε), prior N(μ, 0.3²). In θ = log(k/k0):")
@printf("  %-34s %22s %22s %22s\n", "", tnames...)
row(name, v) = @printf("  %-34s %s\n", name, join([@sprintf("%22s", x) for x in v]))
row("truth", [@sprintf("%.4f", x) for x in θ_true])
row("prior mean ± sd", [@sprintf("%.4f ± %.3f", μ[i], σ_prior[i]) for i in 1:3])
row("MAP ± Laplace sd, $nsel frequencies", [@sprintf("%.4f ± %.4f", R.map_sel.θ[i], sqrt(R.map_sel.Σ[i, i])) for i in 1:3])
row("MAP ± Laplace sd, all 8", [@sprintf("%.4f ± %.4f", R.map_all.θ[i], sqrt(R.map_all.Σ[i, i])) for i in 1:3])
row("chain mean ± sd, $nsel frequencies", [@sprintf("%.4f ± %.4f", mean(R.chain[i, :]), std(R.chain[i, :])) for i in 1:3])
ref === nothing || row("chain mean ± sd, all 8 (report)", [@sprintf("%.4f ± %.4f", mean(ref[i, :]), std(ref[i, :])) for i in 1:3])
row("90 % interval of k/k0, $nsel freq.", [(q = exp.(quantile(R.chain[i, :], [0.05, 0.95]));
                                            @sprintf("[%.3f, %.3f] %s", q..., q[1] <= exp(θ_true[i]) <= q[2] ? "in" : "out")) for i in 1:3])
row("ESS, $nsel frequencies", [@sprintf("%.0f", ess(R.chain[i, :])) for i in 1:3])
sd_ref = ref === nothing ? [sqrt(R.map_all.Σ[i, i]) for i in 1:3] : [std(ref[i, :]) for i in 1:3]
row("sd ratio, $nsel / 8 frequencies", [@sprintf("%.1f", std(R.chain[i, :]) / sd_ref[i]) for i in 1:3])
@printf("  acceptance %.2f; %d samples after burn-in; 8-frequency reference: %s\n", R.acc, size(R.chain, 2),
        ref === nothing ? "Laplace (no saved FOM chain for these data)" : "FOM chain of mcmc_inversion.jl ($(size(ref, 2)) samples)")

# ---- Figure: (a)–(c) the posteriors of θᵢ; (d) the data-only sd of each frequency alone ------
c_sel, c_all, c_pri = "#2a78d6", "#eb6834", "#8a8984"
gauss(x, m, s) = exp(-(x - m)^2 / (2s^2)) / (s * sqrt(2π))
# histogram edges over the samples and the highest bin density (for the y-range: none is cut off)
hedges(x, nb) = range(extrema(x)..., length = nb + 1)
hpeak(x, e) = maximum(count(v -> e[b] <= v < e[b + 1] || (b == length(e) - 1 && v == e[end]), x) for b in 1:length(e) - 1) /
              (length(x) * step(e))
top = map(1:3) do i
    x2 = R.chain[i, :]
    m2, s2 = R.map_sel.θ[i], sqrt(R.map_sel.Σ[i, i])
    m8, s8 = R.map_all.θ[i], sqrt(R.map_all.Σ[i, i])
    lo, hi = extrema([extrema(x2)..., m2 - 4s2, m2 + 4s2, m8 - 4s8, m8 + 4s8, θ_true[i]])
    δ = 0.05 * (hi - lo); lo, hi = lo - δ, hi + δ
    xs = range(lo, hi, length = 800)
    e2 = hedges(x2, 40)
    e8 = ref === nothing ? nothing : hedges(ref[i, :], 25)      # 900 samples: fewer bins
    ytop = maximum([hpeak(x2, e2); gauss(0, 0, s2); gauss(0, 0, s8); ref === nothing ? 0.0 : hpeak(ref[i, :], e8)])
    p = plot(; xlabel = "θ$i = log(k$i/k0)", ylabel = i == 1 ? "posterior density" : "", xlims = (lo, hi),
             ylims = (0, 1.08 * ytop), title = "($('a' + i - 1)) $(tnames[i])", titlelocation = :left,
             titlefontsize = 10, framestyle = :box, gridalpha = 0.15, legend = i == 3 ? :topleft : false,
             legendfontsize = 7)
    histogram!(p, x2; bins = e2, normalize = :pdf, color = c_sel, fillalpha = 0.35, linewidth = 0,
               label = "ω = $(fstr(TF_FREQS)): FOM chain")
    plot!(p, xs, gauss.(xs, m2, s2); color = c_sel, lw = 2, label = "ω = $(fstr(TF_FREQS)): Laplace")
    ref === nothing || stephist!(p, ref[i, :]; bins = e8, normalize = :pdf, color = c_all, lw = 2,
                                 label = "all 8 frequencies: FOM chain (report)")
    plot!(p, xs, gauss.(xs, m8, s8); color = c_all, lw = 2, ls = :dash, label = "all 8 frequencies: Laplace")
    plot!(p, xs, gauss.(xs, μ[i], σ_prior[i]); color = c_pri, lw = 1.5, ls = :dot, label = "prior")
    vline!(p, [θ_true[i]]; color = :black, lw = 1.5, label = "truth")
    p
end
ylo = minimum(R.sd_single) / 2
pd = plot(; xscale = :log10, yscale = :log10, xlabel = "frequency ω (used alone)", ylabel = "data-only sd of θᵢ",
          ylims = (ylo, 10), xticks = (ω, [@sprintf("%.3g", w) for w in ω]),
          title = "(d) How well each frequency alone determines each target (noise-free, at the truth; above 10: cut off, no information)",
          titlelocation = :left, titlefontsize = 10, framestyle = :box, gridalpha = 0.15, legend = :bottomright,
          legendfontsize = 7)
vline!(pd, ω[TF_FREQS]; color = c_sel, lw = 8, alpha = 0.25, label = "frequencies used")
hline!(pd, [σ_prior[1]]; color = c_pri, lw = 1.5, ls = :dot, label = "prior sd")
for (i, (ls, mk)) in enumerate(((:solid, :circle), (:dash, :rect), (:dashdot, :utriangle)))
    plot!(pd, ω, R.sd_single[:, i]; color = "#333333", lw = 1.5, ls, marker = mk, ms = 4, label = tnames[i])
end
plt = plot(top..., pd; layout = @layout([a b c; d]), size = (1500, 900), margin = 5Plots.mm,
           plot_title = "FOM posterior with ω = $(fstr(TF_FREQS)) only ($(nsel * length(entries)) complex data) " *
                        "against all 8 frequencies (80), noise seed $SEED, ε = $ε", plot_titlefontsize = 11)
savefig(plt, joinpath(@__DIR__, "two_frequencies_$(TF_TAG).png"))
println("\nSaved two_frequencies_$(TF_TAG).png")
