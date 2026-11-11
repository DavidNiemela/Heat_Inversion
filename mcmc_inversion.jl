# =============================================================================
#  Bayesian inversion by MCMC, first stochastic step (slides 5, 6 and 13): noisy
#  data, the manufacturing prior, and the posterior sampled with the full model
#  (L0, the reference) and with the ROM, its error ignored (L1).
#
#      data       d_ℓ = F_true(s_ℓ) + e_ℓ,   e_ℓ,jl ~ CN(0, σ_ℓ²),   σ_ℓ = ε max_jl |F_true(s_ℓ)|
#      prior      θᵢ = log(kᵢ/k0) ~ N(μᵢ, sᵢ²)
#      posterior  π(θ | d) ∝ exp(-Φ(θ)) · prior(θ)
#                 Φ(θ) = Σ_ℓ Σ_{j≤l} |d_ℓ,jl - F_jl(s_ℓ; θ)|² / σ_ℓ²
#      L0: F = the FOM,   L1: F = the ROM F₁
#
#  Sampler: random-walk Metropolis, with the proposal covariance from the Laplace
#  approximation at the MAP.
#
#  STATUS: OUTLINE. Section 1 is filled in; sections 2–8 are stubs that stop with
#  "TODO". Fill them in order: running the script stops at the next one to write.
#
#  Run from this folder:   julia -t auto --project=. mcmc_inversion.jl
#  Needs the truth data written by fom_inversion.jl.
# =============================================================================

using LinearAlgebra, Printf, Random, Serialization, Statistics
using Dates: now
include("forward2d.jl")   # model, heaters, svals, forward_data
include("rom.jl")         # build_rom, rom_data

const MAKE_PLOTS = true   # set to false to skip loading Plots
MAKE_PLOTS && using Plots

# ---- 1. Setup: full model, ROM, noise-free truth data ----------------------------
const FOM = (acc = 4, r = 1, method = :projection, basis = :lgl, walls = :robin)   # the FOM of fom_inversion.jl
m = targets_model(FOM.acc, FOM.r; method = FOM.method, basis = FOM.basis, walls = FOM.walls)
L = surface_loads(m)                              # heater loads, N × 4 (one column per heater)
truth_file = joinpath(@__DIR__, "results", "truth_sharp_robin_top.jls")
isfile(truth_file) || error("run fom_inversion.jl first, it writes the truth data to $truth_file")
d_true = deserialize(truth_file).F                # d_true[ℓ]: 4×4 noise-free data at s = svals[ℓ]
θ_true    = log.(1 .+ c_true)                     # parameters θᵢ = log(kᵢ/k0), so cᵢ = e^θᵢ - 1
θ_nominal = log.([4.8, 0.55, 2.85])                 # manufacturing values
c(θ) = exp.(θ) .- 1
entries = [(j, l) for l in 1:4 for j in 1:l]      # upper triangle j ≤ l (F is symmetric)

# the ROM of rom_inversion.jl: 7 training points around the nominal values
θ_train = [θ_nominal]
for i in 1:3, δ in (-0.3, 0.3)
    push!(θ_train, θ_nominal .+ δ .* (1:3 .== i))
end
const ROM_TOL = 3e-2     # 0: all snapshots (exact ROM); 1e-2 to 3e-2: loose, ROM error ≈ noise
ROM = build_rom(m, L, θ_train; tol = ROM_TOL)

# settings of the stochastic part
const ε       = 1e-3                              # noise level relative to max|F(s_ℓ)| (also try 1e-2)
const SEED    = 512                              # fixed seed: the same noise and chains every run
const μ       = θ_nominal                         # prior mean of θ: the manufacturing values
const σ_prior = fill(0.3, 3)                      # prior sd of θ (about 30 % in k)
const N_ROM   = 20000                              # chain lengths: ROM ≈ 5 ms per step,
const N_FOM   = 1000                            #                FOM ≈ 0.14 s per step

# ---- 2. Noisy data ----------------------------------------------------------------
# d_ℓ = d_true,ℓ + e_ℓ with complex Gaussian noise, one level per frequency:
#   σ_ℓ = ε · max_jl |d_true,ℓ|
#   e_ℓ,jl = σ_ℓ (randn(rng) + im * randn(rng)) / √2,   so that E|e|² = σ_ℓ²
# Only the entries j ≤ l (`entries`) are used later. For s = 10 the data are real;
# complex noise there is still consistent with the likelihood below.
# Returns (d, σ): d[ℓ] the noisy 4×4 data, σ[ℓ] the noise level of frequency ℓ.
function noisy_data(d_true, ε, rng)
    d, σ = Vector{Matrix{ComplexF64}}(), Float64[]
    for ℓ in eachindex(svals)
        σℓ = ε * maximum(abs, d_true[ℓ])
        push!(σ, σℓ)
        e = σℓ * (randn(rng, 4, 4) + im * randn(rng, 4, 4)) / √2
        push!(d, d_true[ℓ] + e)
    end
    return d, σ
end

# ---- 3. Prior ---------------------------------------------------------------------
# θ ~ N(μ, diag(sd_prior²)):   log prior(θ) = -½ Σᵢ ((θᵢ - μᵢ) / sd_priorᵢ)²   (+ const)
function logprior(θ)
    return -0.5 * sum(((θ .- μ) ./ σ_prior).^2)
end

# ---- 4. Likelihoods L0 (FOM) and L1 (ROM) ----------------------------------------------
# The data of each model at θ, as a vector over the frequencies of 4×4 matrices:
F_fom(θ) = [sol.F for sol in forward_data(L, m.W, m.op(c(θ)))]
F_rom(θ) = [rom_data(ROM, θ, s)[1] for s in svals]

# Φ = Σ_ℓ Σ_{(j,l) ∈ entries} |d[ℓ][j, l] - F[ℓ][j, l]|² / σ[ℓ]²
# (complex Gaussian noise: -log likelihood = Φ + const, with no factor ½)
function misfit(F, d, σ)
    Φ = 0.0
    for (ℓ, s) in enumerate(svals)
        for (j, l) in entries
            Φ += abs2(d[ℓ][j, l] - F[ℓ][j, l]) / σ[ℓ]^2
        end
    end
    return Φ
end

# log posterior(θ) = -Φ(θ) + log prior(θ), for the model Fmodel = F_fom (L0) or F_rom (L1)
function logpost(θ, Fmodel, d, σ)
    return -misfit(Fmodel(θ), d, σ) + logprior(θ)
end


function gauss_newton(ROM, θ, d, σ, σ_prior; maxit = 20)
    for it in 0:maxit
        r, J = residual(ROM, θ, d, σ, σ_prior)
        @printf("  step %2d   misfit %.3e   k/k0 = %s\n", it, sum(abs2, r),
                join([@sprintf("%.4f", k) for k in exp.(θ)], "  "))
        Δθ = -(J \ r)                             # least-squares solve of J Δθ = -r
        θ = θ + Δθ
        norm(Δθ) < 1e-10 && return θ, J
    end
    r, J = residual(ROM, θ, d, σ, σ_prior)
    return θ, J
end

function residual(ROM, θ, d, σ, σ_prior)
    r, J = ComplexF64[], Vector{ComplexF64}[]
    for (ℓ, s) in enumerate(svals)
        F1, dF = rom_data(ROM, θ, s)
        for (j, l) in entries
            push!(r, (F1[j, l] - d[ℓ][j, l]) / σ[ℓ])
            push!(J, [dF[i][j, l] * exp(θ[i]) / σ[ℓ] for i in 1:3])   # chain rule: ∂cᵢ/∂θᵢ = e^θᵢ
        end
    end
    J = permutedims(reduce(hcat, J))              # one row per residual
    return [real(r); imag(r); (θ - μ)./(√2*σ_prior)], [real(J); imag(J);Diagonal(1 ./ (√2*σ_prior)) ]
end

# ---- 5. MAP and Laplace approximation (with the ROM) --------------------------------
# Gauss–Newton as in rom_inversion.jl §5, Δθ = -(J̃ \ r̃), on the stacked residuals
#   r̃ = [ real and imaginary parts of (F₁[ℓ][j,l] - d[ℓ][j,l]) / σ[ℓ] over entries ;
#         (θ - μ) ./ (√2 sd_prior) ]
#   J̃ = [ their θ-derivatives: rom_data's ∂F₁/∂cᵢ · e^θᵢ / σ[ℓ] (chain rule) ;
#         Diagonal(1 ./ (√2 sd_prior)) ]
# so that |r̃|² = Φ(θ) + ½ |(θ - μ)/sd_prior|² = -log posterior (+ const). Start at μ.
# Laplace: posterior ≈ N(θ_map, Σ_laplace) with Σ_laplace = inv(2 J̃ᵀ J̃) at θ_map.
# Returns (θ_map, Σ_laplace).
function map_laplace(ROM, d, σ, σ_prior)
    θ_map, J = gauss_newton(ROM, μ, d, σ, σ_prior)
    Σ_laplace = inv(2 * (J' * J))
    return θ_map, Symmetric(Σ_laplace)
end

# ---- 6. Random-walk Metropolis ---------------------------------------------------------
# From θ0, N steps of
#   propose  θ' = θ + C z,   z = randn(rng, 3),   C = cholesky(Σprop).L
#   accept   if log(rand(rng)) < logpost(θ') - logpost(θ), else keep θ
# Keep logpost(θ) of the current state instead of recomputing it. Aim for an
# acceptance rate of about 0.2–0.4; drop the first 10 % as burn-in (here or in the
# driver below). Returns (chain, acceptance): chain is 3 × N, acceptance the
# fraction of accepted proposals.
function rwm(logpost, θ0, Σprop, N, rng)
    C = cholesky(Σprop).L
    θ, lp = copy(θ0), logpost(θ0)
    chain = zeros(eltype(θ), 3, N)
    naccept = 0
    for i in 1:N
        z = randn(rng, 3)
        θp = θ + C * z
        lpp = logpost(θp)
        if log(rand(rng)) < lpp - lp
            θ, lp = θp, lpp
            naccept += 1
        end
        chain[:, i] = θ
    end
    return chain, naccept / N
end

# ---- 7. Summaries ---------------------------------------------------------------------
# For one chain (3 × N, after burn-in), per target: the posterior mean and sd of θ,
# the 90 % credible interval of k/k0 = e^θ (the 5 % and 95 % quantiles), whether the
# truth exp(θ_true) lies inside, and the effective sample size. One line per target.
function summarize(name, chain)
    @printf("\n%s: %d samples\n", name, size(chain, 2))
    @printf("  target    mean k/k0      sd k/k0    90 %% interval of k/k0   true k/k0  inside    ESS\n")
    for i in 1:3
        x = (chain[i, :])                                # the samples of θᵢ
        lo, hi = exp.(quantile(x, [0.05, 0.95]))       # e^θ is increasing: quantiles of θ map to those of k/k0
        k_true = exp(θ_true[i])
        @printf("  %6d  %8.4f  %7.4f   [%8.4f, %8.4f]   %9.4f  %6s  %5.0f\n",
                i, mean(exp.(x)), std(exp.(x)), lo, hi, k_true, lo ≤ k_true ≤ hi ? "yes" : "no", ess(x))
    end
end

# Effective sample size of a scalar chain x by batch means: split x into b ≈ √N
# batches of length a; ESS = N · var(x) / (a · var(batch means)).
function ess(x)
    N = length(x)
    b = round(Int, √N)
    a = div(N, b)
    x̄ = mean(x)
    batch_means = [mean(x[(i - 1) * a + 1:i * a]) for i in 1:b]
    return N * var(x) / (a * var(batch_means))
end

# ---- 8. Cache and plot ------------------------------------------------------------------
# Cache: every run is saved in results/mcmc_inversion.jls with its settings and reloaded
# when they are unchanged (see the Run section below).
#
# Plot: one panel per target with histograms of k/k0 for L0 and L1, the Laplace
# Gaussian, the prior density and the truth; save mcmc_inversion.png.
function plot_posteriors(chain_fom, chain_rom, θ_map, Σ_laplace)
    # density of k/k0 = e^θ when θ ~ N(m, s²) (log-normal): N(log k; m, s²) / k
    lognormal(k, m, s) = exp(-(log(k) - m)^2 / (2s^2)) / (k * s * sqrt(2π))
    titles = ["target 1 (shallow)", "target 2 (deep)", "target 3 (deep)"]
    panels = map(1:3) do i
        kf, kr = exp.(chain_fom[i, :]), exp.(chain_rom[i, :])        # samples of k/k0
        # x range: where the samples are, with the truth inside, plus a margin
        lo, hi = extrema([quantile([kf; kr], [0.001, 0.999]); exp(θ_true[i])])
        lo, hi = max(lo - 0.15 * (hi - lo), lo / 2), hi + 0.15 * (hi - lo)
        edges, ks = range(lo, hi, length = 41), range(lo, hi, length = 400)
        p = plot(xlabel = "k / k0", ylabel = i == 1 ? "density" : "", title = titles[i], xlims = (lo, hi),
                 framestyle = :box, gridalpha = 0.15, legend = i == 3 ? :topright : false)
        histogram!(p, kr; bins = edges, normalize = :pdf, color = "#2a78d6", fillalpha = 0.35, linewidth = 0,
                   label = "L1 (ROM), $(length(kr)) samples")
        stephist!(p, kf; bins = edges, normalize = :pdf, color = "#eb6834", linewidth = 2,
                  label = "L0 (FOM), $(length(kf)) samples")
        plot!(p, ks, lognormal.(ks, θ_map[i], sqrt(Σ_laplace[i, i])), color = "#1baf7a", linewidth = 2,
              label = "Laplace N(θ_map, Σ_laplace)")
        plot!(p, ks, lognormal.(ks, μ[i], σ_prior[i]), color = "#8a8984", linewidth = 1.5, linestyle = :dash,
              label = "prior")
        vline!(p, [exp(θ_true[i])], color = :black, linewidth = 1.5, label = "truth")
        p
    end
    fig = plot(panels..., layout = (1, 3), size = (1400, 420), left_margin = 5Plots.mm, bottom_margin = 6Plots.mm)
    savefig(fig, joinpath(@__DIR__, "mcmc_inversion.png"))
    println("\nSaved mcmc_inversion.png")
end

# ---- Run ---------------------------------------------------------------------------------
# results/mcmc_inversion.jls keeps every run, one per setting. A run whose settings are
# already in the file is reloaded instead of recomputed; `--recompute` (in the REPL:
# push!(ARGS, "--recompute")) redoes it and replaces the saved one. The settings are what
# a run depends on, except the code: after changing the code, recompute.
const RESULTS_FILE = joinpath(@__DIR__, "results", "mcmc_inversion.jls")
settings = (; FOM, ε, SEED, μ, σ_prior, N_ROM, N_FOM, θ_train, d_true, ROM_TOL)
runs = isfile(RESULTS_FILE) ? deserialize(RESULTS_FILE) : []
# runs saved before ROM_TOL existed used the exact ROM: give them ROM_TOL = 0
runs = [hasproperty(r.settings, :ROM_TOL) ? r : merge(r, (; settings = merge(r.settings, (; ROM_TOL = 0.0)))) for r in runs]
saved = findfirst(r -> r.settings == settings, runs)

@printf("ROM: n = %d basis vectors (FOM: N = %d unknowns)\n", size(ROM.U, 2), size(ROM.U, 1))
if saved !== nothing && !("--recompute" in ARGS)
    (; d, σ, θ_map, Σ_laplace, chain_rom, acc_rom, chain_fom, acc_fom) = runs[saved]
    println("Loaded the run computed $(runs[saved].computed) from results/$(basename(RESULTS_FILE))")
else
    rng = Xoshiro(SEED)
    d, σ = noisy_data(d_true, ε, rng)                                                   # §2
    θ_map, Σ_laplace = map_laplace(ROM, d, σ, σ_prior)                                  # §5
    Σprop = 2.38^2 / 3 * Σ_laplace                                                       # RWM proposal
    chain_rom, acc_rom = rwm(θ -> logpost(θ, F_rom, d, σ), θ_map, Σprop, N_ROM, rng)     # §6, L1
    chain_fom, acc_fom = rwm(θ -> logpost(θ, F_fom, d, σ), θ_map, Σprop, N_FOM, rng)     # §6, L0
    filter!(r -> r.settings != settings, runs)                                           # §8: save
    push!(runs, (; settings, computed = string(now()), d, σ, θ_map, Σ_laplace, chain_rom, acc_rom, chain_fom, acc_fom))
    mkpath(dirname(RESULTS_FILE))
    serialize(RESULTS_FILE, runs)
    println("Saved the run to results/$(basename(RESULTS_FILE)) ($(length(runs)) runs in the file)")
end
summarize("L0 (FOM)", chain_fom)                                                     # §7
summarize("L1 (ROM)", chain_rom)
MAKE_PLOTS && plot_posteriors(chain_fom, chain_rom, θ_map, Σ_laplace)                 # §8
