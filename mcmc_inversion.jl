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
include("forward2d.jl")   # model, heaters, svals, forward_data
include("rom.jl")         # build_rom, rom_data

const MAKE_PLOTS = true   # set to false to skip loading Plots
MAKE_PLOTS && using Plots

# ---- 1. Setup: full model, ROM, noise-free truth data ----------------------------
m = targets_model(4, 1; method = :projection, basis = :lgl, walls = :robin)   # the FOM of fom_inversion.jl
L = surface_loads(m)                              # heater loads, N × 4 (one column per heater)
truth_file = joinpath(@__DIR__, "results", "truth_sharp_robin_top.jls")
isfile(truth_file) || error("run fom_inversion.jl first, it writes the truth data to $truth_file")
d_true = deserialize(truth_file).F                # d_true[ℓ]: 4×4 noise-free data at s = svals[ℓ]
θ_true    = log.(1 .+ c_true)                     # parameters θᵢ = log(kᵢ/k0), so cᵢ = e^θᵢ - 1
θ_nominal = log.([4.0, 0.6, 2.5])                 # manufacturing values
c(θ) = exp.(θ) .- 1
entries = [(j, l) for l in 1:4 for j in 1:l]      # upper triangle j ≤ l (F is symmetric)

# the ROM of rom_inversion.jl: 7 training points around the nominal values
θ_train = [θ_nominal]
for i in 1:3, δ in (-0.3, 0.3)
    push!(θ_train, θ_nominal .+ δ .* (1:3 .== i))
end
R = build_rom(m, L, θ_train)

# settings of the stochastic part
const ε       = 1e-3                              # noise level relative to max|F(s_ℓ)| (also try 1e-2)
const SEED    = 1                                 # fixed seed: the same noise and chains every run
const μ       = θ_nominal                         # prior mean of θ: the manufacturing values
const s_prior = fill(0.3, 3)                      # prior sd of θ (about 30 % in k)
const N_ROM   = 50_000                            # chain lengths: ROM ≈ 5 ms per step,
const N_FOM   = 10_000                            #                FOM ≈ 0.14 s per step

# ---- 2. Noisy data ----------------------------------------------------------------
# d_ℓ = d_true,ℓ + e_ℓ with complex Gaussian noise, one level per frequency:
#   σ_ℓ = ε · max_jl |d_true,ℓ|
#   e_ℓ,jl = σ_ℓ (randn(rng) + im * randn(rng)) / √2,   so that E|e|² = σ_ℓ²
# Only the entries j ≤ l (`entries`) are used later. For s = 10 the data are real;
# complex noise there is still consistent with the likelihood below.
# Returns (d, σ): d[ℓ] the noisy 4×4 data, σ[ℓ] the noise level of frequency ℓ.
function noisy_data(d_true, ε, rng)
    error("TODO §2: noisy_data")
end

# ---- 3. Prior ---------------------------------------------------------------------
# θ ~ N(μ, diag(s_prior²)):   log prior(θ) = -½ Σᵢ ((θᵢ - μᵢ) / s_priorᵢ)²   (+ const)
function logprior(θ)
    error("TODO §3: logprior")
end

# ---- 4. Likelihoods L0 (FOM) and L1 (ROM) ----------------------------------------------
# The data of each model at θ, as a vector over the frequencies of 4×4 matrices:
#   FOM:  [sol.F for sol in forward_data(L, m.W, m.op(c(θ)))]
#   ROM:  [rom_data(R, θ, s)[1] for s in svals]
F_fom(θ) = error("TODO §4: F_fom")
F_rom(θ) = error("TODO §4: F_rom")

# Φ = Σ_ℓ Σ_{(j,l) ∈ entries} |d[ℓ][j, l] - F[ℓ][j, l]|² / σ[ℓ]²
# (complex Gaussian noise: -log likelihood = Φ + const, with no factor ½)
function misfit(F, d, σ)
    error("TODO §4: misfit")
end

# log posterior(θ) = -Φ(θ) + log prior(θ), for the model Fmodel = F_fom (L0) or F_rom (L1)
function logpost(θ, Fmodel, d, σ)
    error("TODO §4: logpost")
end

# ---- 5. MAP and Laplace approximation (with the ROM) --------------------------------
# Gauss–Newton as in rom_inversion.jl §5, Δθ = -(J̃ \ r̃), on the stacked residuals
#   r̃ = [ real and imaginary parts of (F₁[ℓ][j,l] - d[ℓ][j,l]) / σ[ℓ] over entries ;
#         (θ - μ) ./ (√2 s_prior) ]
#   J̃ = [ their θ-derivatives: rom_data's ∂F₁/∂cᵢ · e^θᵢ / σ[ℓ] (chain rule) ;
#         Diagonal(1 ./ (√2 s_prior)) ]
# so that |r̃|² = Φ(θ) + ½ |(θ - μ)/s_prior|² = -log posterior (+ const). Start at μ.
# Laplace: posterior ≈ N(θ_map, Σ_laplace) with Σ_laplace = inv(2 J̃ᵀ J̃) at θ_map.
# Returns (θ_map, Σ_laplace).
function map_laplace(d, σ)
    error("TODO §5: map_laplace")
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
    error("TODO §6: rwm")
end

# ---- 7. Summaries ---------------------------------------------------------------------
# For one chain (3 × N, after burn-in), per target: the posterior mean and sd of θ,
# the 90 % credible interval of k/k0 = e^θ (the 5 % and 95 % quantiles), whether the
# truth exp(θ_true) lies inside, and the effective sample size. One line per target.
function summarize(name, chain)
    error("TODO §7: summarize")
end

# Effective sample size of a scalar chain x by batch means: split x into b ≈ √N
# batches of length a; ESS = N · var(x) / (a · var(batch means)).
function ess(x)
    error("TODO §7: ess")
end

# ---- 8. Cache and plot ------------------------------------------------------------------
# The FOM chain takes about 25 min: save the chains with the settings to
# results/mcmc_inversion.jls and reload them when the settings are unchanged,
# with `--recompute` to force a rerun (the pattern at the end of fom_inversion.jl).
#
# Plot: one panel per target with histograms of k/k0 for L0 and L1, the Laplace
# Gaussian, the prior density and the truth; save mcmc_inversion.png.
function plot_posteriors(chain_fom, chain_rom, θ_map, Σ_laplace)
    error("TODO §8: plot_posteriors")
end

# ---- Run ---------------------------------------------------------------------------------
@printf("ROM: n = %d basis vectors (FOM: N = %d unknowns)\n", size(R.U, 2), size(R.U, 1))
rng = Xoshiro(SEED)
d, σ = noisy_data(d_true, ε, rng)                                                   # §2
θ_map, Σ_laplace = map_laplace(d, σ)                                                 # §5
Σprop = 2.38^2 / 3 * Σ_laplace                                                       # RWM proposal
chain_rom, acc_rom = rwm(θ -> logpost(θ, F_rom, d, σ), θ_map, Σprop, N_ROM, rng)     # §6, L1
chain_fom, acc_fom = rwm(θ -> logpost(θ, F_fom, d, σ), θ_map, Σprop, N_FOM, rng)     # §6, L0
summarize("L0 (FOM)", chain_fom)                                                     # §7
summarize("L1 (ROM)", chain_rom)
MAKE_PLOTS && plot_posteriors(chain_fom, chain_rom, θ_map, Σ_laplace)                # §8
