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
θ_nominal = log.(1 .+ (1.0-1e-1).*c_true)                 # manufacturing values
c(θ) = exp.(θ) .- 1
entries = [(j, l) for l in 1:4 for j in 1:l]      # upper triangle j ≤ l (F is symmetric)

# the ROM of rom_inversion.jl: 7 training points around the nominal values
θ_train = [θ_nominal]
for i in 1:3, δ in (-0.3, 0.3)
    push!(θ_train, θ_nominal .+ δ .* (1:3 .== i))
end
const ROM_TOL = 1e-6     # 0: all snapshots (exact ROM); 1e-2 to 3e-2: loose, ROM error ≈ noise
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

# The same with the derivatives, for Gauss–Newton (§5): per frequency the pair
# (F, [∂F/∂c₁, ∂F/∂c₂, ∂F/∂c₃]). FOM: ∂F/∂cᵢ = -Uᵀ Aᵢ U from the forward states U
# (as in fom_inversion.jl); ROM: rom_data.
Fjac_fom(θ) = [(sol.F, [-transpose(sol.U) * (m.Ai[i] * sol.U) for i in 1:3]) for sol in forward_data(L, m.W, m.op(c(θ)))]
Fjac_rom(θ) = [rom_data(ROM, θ, s) for s in svals]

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


function gauss_newton(Fjac, θ, d, σ, σ_prior; maxit = 20)
    for it in 0:maxit
        r, J = residual(Fjac, θ, d, σ, σ_prior)
        @printf("  step %2d   misfit %.3e   k/k0 = %s\n", it, sum(abs2, r),
                join([@sprintf("%.4f", k) for k in exp.(θ)], "  "))
        Δθ = -(J \ r)                             # least-squares solve of J Δθ = -r
        θ = θ + Δθ
        norm(Δθ) < 1e-10 && return θ, J
    end
    r, J = residual(Fjac, θ, d, σ, σ_prior)
    return θ, J
end

function residual(Fjac, θ, d, σ, σ_prior)
    r, J = ComplexF64[], Vector{ComplexF64}[]
    for (ℓ, (F, dF)) in enumerate(Fjac(θ))
        for (j, l) in entries
            push!(r, (F[j, l] - d[ℓ][j, l]) / σ[ℓ])
            push!(J, [dF[i][j, l] * exp(θ[i]) / σ[ℓ] for i in 1:3])   # chain rule: ∂cᵢ/∂θᵢ = e^θᵢ
        end
    end
    J = permutedims(reduce(hcat, J))              # one row per residual
    return [real(r); imag(r); (θ - μ)./(√2*σ_prior)], [real(J); imag(J);Diagonal(1 ./ (√2*σ_prior)) ]
end

# ---- 5. MAP and Laplace approximation, for either model --------------------------------
# Gauss–Newton as in rom_inversion.jl §5, Δθ = -(J̃ \ r̃), on the stacked residuals
#   r̃ = [ real and imaginary parts of (F[ℓ][j,l] - d[ℓ][j,l]) / σ[ℓ] over entries ;
#         (θ - μ) ./ (√2 sd_prior) ]
#   J̃ = [ their θ-derivatives: ∂F/∂cᵢ · e^θᵢ / σ[ℓ] (chain rule) ;
#         Diagonal(1 ./ (√2 sd_prior)) ]
# so that |r̃|² = Φ(θ) + ½ |(θ - μ)/sd_prior|² = -log posterior (+ const).
# The model is Fjac = Fjac_rom (L1) or Fjac_fom (L0), started at θ0 (default μ).
# Laplace: posterior ≈ N(θ_map, Σ_laplace) with Σ_laplace = inv(2 J̃ᵀ J̃) at θ_map.
# Returns (θ_map, Σ_laplace).
function map_laplace(Fjac, d, σ, σ_prior; θ0 = μ)
    θ_map, J = gauss_newton(Fjac, θ0, d, σ, σ_prior)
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
# Plot: one column per target, in θ (top row) and in k/k0 (bottom row): histograms of
# L0 and L1, their Laplace approximations lap = (θ_map, Σ_laplace), the prior density
# and the truth; save mcmc_inversion.png.
function plot_posteriors(chain_fom, chain_rom, lap_fom, lap_rom)
    # densities when θ ~ N(m, s²): of θ, and of k/k0 = e^θ (log-normal): N(log k; m, s²) / k
    gauss(θ, m, s) = exp(-(θ - m)^2 / (2s^2)) / (s * sqrt(2π))
    lognormal(k, m, s) = gauss(log(k), m, s) / k
    titles = ["target 1 (shallow)", "target 2 (deep)", "target 3 (deep)"]
    # the panel of target i in the variable x = T(θ), whose density is f(x, m, s) when θ ~ N(m, s²)
    function panel(i, T, f, xlabel, ylabel, title, legend)
        xf, xr = T.(chain_fom[i, :]), T.(chain_rom[i, :])            # samples of x
        # x range: the whole prior (its 0.1 % to 99.9 % quantiles, μ ± 3.09 sd in θ), the
        # samples and the truth, plus a margin (k/k0 stays > 0)
        slo, shi = extrema([xf; xr])                                   # range of the samples
        lo, hi = extrema([slo, shi, T(μ[i] - 3.09 * σ_prior[i]), T(μ[i] + 3.09 * σ_prior[i]), T(θ_true[i])])
        δ = 0.05 * (hi - lo)
        lo, hi = (T === exp ? max(lo - δ, lo / 2) : lo - δ), hi + δ
        # histogram bins over the samples only, so a narrow posterior still gets 40 bins; the
        # curves on a grid over the whole axis, refined where the samples are
        edges = range(slo, shi, length = 41)
        xs = sort([range(lo, hi, length = 1000); range(slo, shi, length = 400)])
        p = plot(xlabel = xlabel, ylabel = i == 1 ? ylabel : "", title = title, xlims = (lo, hi),
                 framestyle = :box, gridalpha = 0.15, legend = legend)
        histogram!(p, xr; bins = edges, normalize = :pdf, color = "#2a78d6", fillalpha = 0.35, linewidth = 0,
                   label = "L1 (ROM), $(length(xr)) samples")
        stephist!(p, xf; bins = edges, normalize = :pdf, color = "#eb6834", linewidth = 2,
                  label = "L0 (FOM), $(length(xf)) samples")
        for ((θ_map, Σ_laplace), style, name) in ((lap_rom, :solid, "L1"), (lap_fom, :dash, "L0"))
            plot!(p, xs, f.(xs, θ_map[i], sqrt(Σ_laplace[i, i])), color = "#1baf7a", linewidth = 2,
                  linestyle = style, label = "Laplace, $name")
        end
        plot!(p, xs, f.(xs, μ[i], σ_prior[i]), color = "#8a8984", linewidth = 1.5, linestyle = :dash,
              label = "prior")
        vline!(p, [T(θ_true[i])], color = :black, linewidth = 1.5, label = "truth")
        return p
    end
    top = [panel(i, identity, gauss, "θ = log(k/k0)", "density of θ", titles[i], i == 3 ? :topleft : false) for i in 1:3]
    bottom = [panel(i, exp, lognormal, "k / k0", "density of k/k0", "", false) for i in 1:3]
    fig = plot(top..., bottom..., layout = (2, 3), size = (1400, 800), left_margin = 5Plots.mm, bottom_margin = 6Plots.mm)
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
# runs saved before ROM_TOL existed used the exact ROM: give them ROM_TOL = 0. Any[...]
# so that runs with other fields (e.g. θ_map_fom) can be pushed to the same vector.
runs = Any[hasproperty(r.settings, :ROM_TOL) ? r : merge(r, (; settings = merge(r.settings, (; ROM_TOL = 0.0)))) for r in runs]
# runs saved before L0 had its own MAP (no θ_map_fom) are recomputed
saved = findfirst(r -> r.settings == settings && hasproperty(r, :θ_map_fom), runs)

@printf("ROM: n = %d basis vectors (FOM: N = %d unknowns)\n", size(ROM.U, 2), size(ROM.U, 1))
if saved !== nothing && !("--recompute" in ARGS)
    (; d, σ, θ_map_rom, Σ_laplace_rom, θ_map_fom, Σ_laplace_fom, chain_rom, acc_rom, chain_fom, acc_fom) = runs[saved]
    println("Loaded the run computed $(runs[saved].computed) from results/$(basename(RESULTS_FILE))")
else
    rng = Xoshiro(SEED)
    d, σ = noisy_data(d_true, ε, rng)                                                   # §2
    # §5: each chain gets the MAP and Laplace covariance of its own model; the FOM's
    # Gauss–Newton starts at the ROM's MAP, which saves FOM solves
    println("MAP and Laplace with the ROM (L1), from the prior mean:")
    θ_map_rom, Σ_laplace_rom = map_laplace(Fjac_rom, d, σ, σ_prior)
    println("MAP and Laplace with the FOM (L0), from the ROM's MAP:")
    θ_map_fom, Σ_laplace_fom = map_laplace(Fjac_fom, d, σ, σ_prior; θ0 = θ_map_rom)
    # §6: RWM with the proposal covariance 2.38²/3 · Σ_laplace
    chain_rom, acc_rom = rwm(θ -> logpost(θ, F_rom, d, σ), θ_map_rom, 2.38^2 / 3 * Σ_laplace_rom, N_ROM, rng)   # L1
    chain_fom, acc_fom = rwm(θ -> logpost(θ, F_fom, d, σ), θ_map_fom, 2.38^2 / 3 * Σ_laplace_fom, N_FOM, rng)   # L0
    filter!(r -> r.settings != settings, runs)                                           # §8: save
    push!(runs, (; settings, computed = string(now()), d, σ, θ_map_rom, Σ_laplace_rom, θ_map_fom, Σ_laplace_fom,
                 chain_rom, acc_rom, chain_fom, acc_fom))
    mkpath(dirname(RESULTS_FILE))
    serialize(RESULTS_FILE, runs)
    println("Saved the run to results/$(basename(RESULTS_FILE)) ($(length(runs)) runs in the file)")
end
summarize("L0 (FOM)", chain_fom)                                                     # §7
summarize("L1 (ROM)", chain_rom)
MAKE_PLOTS && plot_posteriors(chain_fom, chain_rom, (θ_map_fom, Σ_laplace_fom), (θ_map_rom, Σ_laplace_rom))   # §8
