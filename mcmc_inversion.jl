# =============================================================================
#  Bayesian inversion by MCMC (report Sections 2.2, 3.4, 3.6): noisy data, the manufacturing
#  prior, and the posterior sampled with three likelihoods.
#
#      data       d_ℓ = F_true(s_ℓ) + e_ℓ,   e_ℓ,jl ~ CN(0, σ_ℓ²),   σ_ℓ = ε max_jl |F_true(s_ℓ)|
#      prior      θᵢ = log(kᵢ/k0) ~ N(μᵢ, sᵢ²)
#      posterior  π(θ | d) ∝ exp(-Φ(θ)) · prior(θ)
#      L0: the FOM,                Φ = Σ_ℓ Σ_{j≤l} |d_ℓ,jl - F_jl(s_ℓ; θ)|² / σ_ℓ²
#      L1: the ROM, error ignored, the same with F₁ for F
#      L2: the ROM + its error,    Φ = Σ_ℓ Σ_{j≤l} [ |d_ℓ,jl - F₁,jl|² / v_ℓ + log(π v_ℓ) ],
#                                  v_ℓ(θ) = σ_ℓ² + γ η_ℓ(θ)²
#  with η the Gauss–Radau error estimate of the ROM (rom.jl). The ROM is grown by the
#  greedy Algorithm 1 until η ≤ τσ on a training set (ROM_BUILD = :greedy), or built
#  from fixed training points (ROM_BUILD = :training).
#
#  Sampler: random-walk Metropolis, with the proposal covariance from the Laplace
#  approximation at the MAP of each likelihood (for L2 by Newton, since its log v term
#  makes -log π₂ not a sum of squares).
#
#  Run from this folder:   julia -t auto --project=. mcmc_inversion.jl
#  Needs the truth data written by fom_inversion.jl.
# =============================================================================

using LinearAlgebra, Printf, Random, Serialization, Statistics
using Dates: now
include("forward2d.jl")   # model, heaters, svals, forward_data
include("rom.jl")         # build_rom, greedy_rom, rom_data, rom_estimate

const MAKE_PLOTS = true   # set to false to skip loading Plots
MAKE_PLOTS && using Plots

# ---- 1. Setup: full model, ROM, noise-free truth data ----------------------------
const FOM = (acc = 4, r = 1, method = :projection, basis = :lgl, walls = :robin)   # the FOM of fom_inversion.jl
m = targets_model(FOM.acc, FOM.r; method = FOM.method, basis = FOM.basis, walls = FOM.walls)
L = surface_loads(m)                              # heater loads, N × 4 (one column per heater)
truth_file = joinpath(@__DIR__, "results", "truth_sharp_robin_top.jls")
isfile(truth_file) || error("run fom_inversion.jl first, it writes the truth data to $truth_file")
truth = deserialize(truth_file)
get(truth.settings, :a_heater, nothing) == a_heater ||
    error("the truth data in $truth_file are for other heaters: run fom_inversion.jl first")
d_true = truth.F                # d_true[ℓ]: 4×4 noise-free data at s = svals[ℓ]
θ_true    = log.(1 .+ c_true)                     # parameters θᵢ = log(kᵢ/k0), so cᵢ = e^θᵢ - 1
θ_nominal = log.(1 .+ (1.0-1e-1).*c_true)                 # manufacturing values
c(θ) = exp.(θ) .- 1
entries = [(j, l) for l in 1:4 for j in 1:l]      # upper triangle j ≤ l (F is symmetric)

# settings of the stochastic part
const ε       = 1e-3                              # noise level relative to max|F(s_ℓ)| (also try 1e-2)
const SEED    = 512                              # fixed seed: the same noise and chains every run
const μ       = θ_nominal                         # prior mean of θ: the manufacturing values
const σ_prior = fill(0.3, 3)                      # prior sd of θ (about 30 % in k)
const N_ROM   = 20000                             # chain lengths: L1 and L2 (ROM),
const N_FOM   = 1000                              #                L0 (FOM ≈ 0.15 s per step)
const GAMMA   = 0.5                               # L2: v = σ² + γη² (½: uniform on the disc of radius η)
σ_noise = [ε * maximum(abs, F) for F in d_true]  # σ_ℓ, known before the noise draw (= σ of noisy_data)

# The ROM, either
#   :greedy    Algorithm 1 (greedy_rom in rom.jl): grown until η(s_ℓ; θ) ≤ τ σ_ℓ on the
#              training set Ξ = N_TRAIN prior draws + the 8 corners of μ ± 3.5 σ_prior
#   :training  snapshots at 7 fixed points around the nominal values (build_rom), as in
#              rom_inversion.jl; ROM_TOL = 0 keeps all, > 0 truncates the pivoted QR
# It is built only when a run is computed (make_rom, called in the Run section).
const ROM_BUILD = :greedy
const ROM_TAU   = 0.6                             # greedy: η ≤ τσ (0.1: an order below the noise)
const N_TRAIN   = 1000                            # greedy: prior draws in Ξ
const XI_SEED   = 1                               # greedy: seed of Ξ (not SEED: the noise must not change the ROM)
θ_train = [θ_nominal]                             # training: θ_nominal and ±0.3 in each θᵢ
for i in 1:3, δ in (-0.3, 0.3)
    push!(θ_train, θ_nominal .+ δ .* (1:3 .== i))
end
const ROM_TOL = 1e-6                              # training: 0 all snapshots; 1e-2 to 3e-2 loose
rom_settings = ROM_BUILD == :greedy ? (; ROM_BUILD, ROM_TAU, N_TRAIN, XI_SEED) : (; ROM_BUILD, θ_train, ROM_TOL)

# returns (ROM, history); history is the greedy's (empty for :training)
function make_rom()
    ROM_BUILD == :training && return build_rom(m, L, θ_train; tol = ROM_TOL), []
    rng = Xoshiro(XI_SEED)
    Ξ = [[μ .+ σ_prior .* randn(rng, 3) for _ in 1:N_TRAIN];
         vec([μ .+ 3.5 .* σ_prior .* [a, b, c] for a in (-1, 1), b in (-1, 1), c in (-1, 1)])]
    println("Greedy ROM (Algorithm 1): η ≤ τσ with τ = $ROM_TAU on $(length(Ξ)) training points")
    return greedy_rom(m, L, Ξ, ROM_TAU .* σ_noise)
end

# ---- 2. Noisy data ----------------------------------------------------------------
# d_ℓ = d_true,ℓ + e_ℓ with complex Gaussian noise, one level per frequency:
#   σ_ℓ = ε · max_jl |d_true,ℓ|
#   e_ℓ,jl = σ_ℓ (randn(rng) + im * randn(rng)) / √2,   so that E|e|² = σ_ℓ²
# Only the entries j ≤ l (`entries`) are used later.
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

# ---- 4. Likelihoods L0 (FOM), L1 (ROM) and L2 (ROM + error estimate) --------------------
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

# L2: the ROM data F₁ with the error estimate η_ℓ(θ) (rom_estimate) as extra variance,
#   v_ℓ(θ) = σ_ℓ² + γ η_ℓ(θ)²,   Φ₂ = Σ_ℓ Σ_{(j,l) ∈ entries} [ |d - F₁|² / v_ℓ + log(π v_ℓ) ].
# The log term stays because v depends on θ (for L0 and L1 it is a constant and dropped).
function misfit2(est, d, σ)
    Φ = 0.0
    for ℓ in eachindex(svals)
        v = σ[ℓ]^2 + GAMMA * est.η[ℓ]^2
        for (j, l) in entries
            Φ += abs2(d[ℓ][j, l] - est.F1[ℓ][j, l]) / v + log(π * v)
        end
    end
    return Φ
end
logpost2(θ, d, σ) = -misfit2(rom_estimate(ROM, θ), d, σ) + logprior(θ)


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

# L2: -log π₂(θ) = Φ₂(θ) - log prior(θ) is not a sum of squares (the log v_ℓ(θ) term, which
# pulls towards small η), so Gauss–Newton does not apply. Damped Newton instead, with the
# gradient and Hessian by central differences (3 parameters, each evaluation one
# rom_estimate, no FOM solve), from θ0 (the L1 MAP). Laplace: Σ = inv(∇²(-log π₂)) at the
# MAP, the full Hessian (for L0 and L1 its Gauss–Newton part 2 J̃ᵀJ̃).
function fd_derivatives(f, θ; h = 1e-4)
    n = length(θ)
    e(i) = h .* (1:n .== i)
    fc = f(θ)
    fp, fm = [f(θ + e(i)) for i in 1:n], [f(θ - e(i)) for i in 1:n]
    g = (fp - fm) / 2h
    H = zeros(n, n)
    for i in 1:n, j in i:n
        H[i, j] = H[j, i] = i == j ? (fp[i] - 2 * fc + fm[i]) / h^2 :
            (f(θ + e(i) + e(j)) - f(θ + e(i) - e(j)) - f(θ - e(i) + e(j)) + f(θ - e(i) - e(j))) / 4h^2
    end
    return fc, g, Symmetric(H)
end

function map_laplace2(d, σ; θ0 = μ, maxit = 50)
    f(θ) = -logpost2(θ, d, σ)
    θ = copy(θ0)
    for it in 0:maxit
        f0, g, H = fd_derivatives(f, θ)
        @printf("  step %2d   -log π₂ %.6e   |∇| %.1e   k/k0 = %s\n", it, f0, norm(g),
                join([@sprintf("%.4f", k) for k in exp.(θ)], "  "))
        # Newton step where H > 0, else a step of 0.1 down the gradient; halve until f decreases
        Δθ = isposdef(H) ? -(H \ g) : -0.1 * g / norm(g)
        t = 1.0
        while f(θ + t * Δθ) >= f0 && t > 1e-6
            t /= 2
        end
        t > 1e-6 || break                         # no decrease: at the minimum to rounding
        θ = θ + t * Δθ
        norm(t * Δθ) < 1e-8 && break
    end
    H = fd_derivatives(f, θ)[3]
    isposdef(H) || error("L2: the Hessian at the end of Newton is not positive definite, not at a minimum")
    return θ, Symmetric(inv(H))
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
# L0, L1 and L2, their Laplace approximations lap = (θ_map, Σ_laplace), the
# prior density and the truth; save mcmc_inversion.png.
function plot_posteriors(chain_fom, chain_rom, chain_rom2, lap_fom, lap_rom, lap_rom2)
    # densities when θ ~ N(m, s²): of θ, and of k/k0 = e^θ (log-normal): N(log k; m, s²) / k
    gauss(θ, m, s) = exp(-(θ - m)^2 / (2s^2)) / (s * sqrt(2π))
    lognormal(k, m, s) = gauss(log(k), m, s) / k
    titles = ["target 1 (shallow)", "target 2 (middle)", "target 3 (deep)"]
    # the panel of target i in the variable x = T(θ), whose density is f(x, m, s) when θ ~ N(m, s²)
    function panel(i, T, f, xlabel, ylabel, title, legend)
        xf, xr, x2 = T.(chain_fom[i, :]), T.(chain_rom[i, :]), T.(chain_rom2[i, :])   # samples of x
        # x range: the whole prior (its 0.1 % to 99.9 % quantiles, μ ± 3.09 sd in θ), the
        # samples and the truth, plus a margin (k/k0 stays > 0)
        slo, shi = extrema([xf; xr; x2])                               # range of the samples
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
        stephist!(p, x2; bins = edges, normalize = :pdf, color = "#5b2a86", linewidth = 2,
                  label = "L2 (ROM + error), $(length(x2)) samples")
        for ((θ_map, Σ_laplace), style, name) in ((lap_rom, :solid, "L1"), (lap_fom, :dash, "L0"), (lap_rom2, :dot, "L2"))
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
settings = (; FOM, ε, SEED, μ, σ_prior, N_ROM, N_FOM, d_true, rom_settings, GAMMA)
runs = isfile(RESULTS_FILE) ? Any[deserialize(RESULTS_FILE)...] : []   # Any: runs of different layouts
# (runs saved before L2 had its own MAP, without θ_map_rom2, are recomputed and replaced)
saved = findfirst(r -> r.settings == settings && haskey(r, :θ_map_rom2), runs)

if saved !== nothing && !("--recompute" in ARGS)
    (; d, σ, θ_map_rom, Σ_laplace_rom, θ_map_fom, Σ_laplace_fom, θ_map_rom2, Σ_laplace_rom2, chain_rom, acc_rom,
       chain_fom, acc_fom, chain_rom2, acc_rom2, rom_n, rom_history, check) = runs[saved]
    println("Loaded the run computed $(runs[saved].computed) from results/$(basename(RESULTS_FILE))")
else
    ROM, rom_history = make_rom()                                                       # the ROM (§1)
    rom_n = size(ROM.U, 2)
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
    # L2 with its own MAP and Laplace covariance: η moves the mode and changes the shape
    # (no rng used, so the chains of L0 and L1 are as before)
    println("MAP and Laplace with the ROM + error (L2), from the ROM's MAP:")
    θ_map_rom2, Σ_laplace_rom2 = map_laplace2(d, σ; θ0 = θ_map_rom)
    chain_rom2, acc_rom2 = rwm(θ -> logpost2(θ, d, σ), θ_map_rom2, 2.38^2 / 3 * Σ_laplace_rom2, N_ROM, rng)     # L2
    # the error estimate against the true ROM error at the FOM's MAP (one FOM solve)
    est, Ff = rom_estimate(ROM, θ_map_fom), F_fom(θ_map_fom)
    check = [(; err = opnorm(Ff[ℓ] - est.F1[ℓ]), η = est.η[ℓ]) for ℓ in eachindex(svals)]
    filter!(r -> r.settings != settings, runs)                                           # §8: save
    push!(runs, (; settings, computed = string(now()), d, σ, θ_map_rom, Σ_laplace_rom, θ_map_fom, Σ_laplace_fom,
                 θ_map_rom2, Σ_laplace_rom2, chain_rom, acc_rom, chain_fom, acc_fom, chain_rom2, acc_rom2,
                 rom_n, rom_history, check))
    mkpath(dirname(RESULTS_FILE))
    serialize(RESULTS_FILE, runs)
    println("Saved the run to results/$(basename(RESULTS_FILE)) ($(length(runs)) runs in the file)")
end

# the ROM and its error estimate
@printf("\nROM (%s): n = %d basis vectors (FOM: N = %d unknowns)\n", ROM_BUILD, rom_n, length(m.x))
isempty(rom_history) ||
    @printf("  greedy: %d steps, max η/τσ on Ξ from %.1e down to %.2f\n", length(rom_history) - 1,
            first(rom_history).ratio, last(rom_history).ratio)
println("  at the FOM's MAP:   s   ‖F - F₁‖/σ        η/σ   ‖F - F₁‖/η")
for (ℓ, ch) in enumerate(check)
    @printf("  %19s  %10.2e  %10.2e  %10.2e\n", @sprintf("%.4gi", imag(svals[ℓ])), ch.err / σ[ℓ], ch.η / σ[ℓ], ch.err / ch.η)
end
println("\nMAP k/k0 (Laplace sd of θ) of each likelihood:")
for (name, θm, Σ) in (("L0", θ_map_fom, Σ_laplace_fom), ("L1", θ_map_rom, Σ_laplace_rom), ("L2", θ_map_rom2, Σ_laplace_rom2))
    @printf("  %s  %s\n", name, join([@sprintf("%8.4f (%.4f)", exp(θm[i]), sqrt(Σ[i, i])) for i in 1:3], "  "))
end
@printf("acceptance rates: L0 %.2f, L1 %.2f, L2 %.2f\n", acc_fom, acc_rom, acc_rom2)

summarize("L0 (FOM)", chain_fom)                                                     # §7
summarize("L1 (ROM)", chain_rom)
summarize("L2 (ROM + error)", chain_rom2)
MAKE_PLOTS && plot_posteriors(chain_fom, chain_rom, chain_rom2, (θ_map_fom, Σ_laplace_fom), (θ_map_rom, Σ_laplace_rom),
                              (θ_map_rom2, Σ_laplace_rom2))   # §8
