# =============================================================================
#  Bayesian inversion by MCMC (slides 5, 6, 12 and 13): noisy data, the manufacturing
#  prior, and the posterior sampled with three likelihoods.
#
#      data       d_ℓ = F_true(s_ℓ) + e_ℓ,   e_ℓ,jl ~ CN(0, σ_ℓ²),   σ_ℓ = ε max_jl |F_true(s_ℓ)|
#      prior      θᵢ = log(kᵢ/k0) ~ N(μᵢ, sᵢ²)
#      posterior  π(θ | d) ∝ exp(-Φ(θ)) · prior(θ)
#      L0: the FOM,                Φ = Σ_ℓ Σ_{j≤l} |d_ℓ,jl - F_jl(s_ℓ; θ)|² / σ_ℓ²
#      L1: the ROM, error ignored, the same with F₁ for F
#      L2: the ROM + its error,    Φ = Σ_ℓ Σ_{j≤l} [ |d_ℓ,jl - F₁,jl|² / v_ℓ + log(π v_ℓ) ],
#                                  v_ℓ(θ) = σ_ℓ² + γ_ℓ η_ℓ(θ)²
#  with η the Gauss–Radau error estimate of the ROM (rom.jl) and γ_ℓ one factor per
#  frequency (§4b). The ROM is grown by the greedy Algorithm 1 until η ≤ τσ on a training
#  set (ROM_BUILD = :greedy), or built from fixed training points (ROM_BUILD = :training).
#
#  Sampler: random-walk Metropolis, with the proposal covariance from the Laplace
#  approximation at the MAP of its own model. L0 and L1 use Gauss–Newton (their
#  objective is a sum of squares), both started at the prior mean; L2 has θ-dependent
#  variances v_ℓ(θ) and a log(π v) term, so its MAP and Laplace covariance come from
#  Newton's method with central finite differences (map_laplace_newton), started at the
#  prior mean.
#
#  Differences from mcmc_inversion.jl:
#    - γ_ℓ per frequency (GAMMA_MODE): :fixed is GAMMA at every frequency, as there;
#      :calibrated sets γ_ℓ = mean |F - F₁|² / mean η_ℓ² from N_CAL FOM solves (around
#      the L1 MAP, CAL_REGION = :laplace, or prior draws, :prior) and checks it on N_CAL
#      other points (§4b).
#    - L2 MAP: saddle-free Newton (|eigenvalues| of the Hessian where it is not positive
#      definite) with backtracking, from a list of starts keeping the best (here only the
#      prior mean); h = 1e-3, with the Laplace sd also from h/4 as a check; a Hessian at
#      the MAP that is not positive definite gives a warning and its positive part, not an
#      error. mcmc_inversion.jl: damped Newton from the L1 MAP, h = 1e-4.
#    - L0 Gauss–Newton starts at the prior mean, not at the L1 MAP, so L0 uses nothing
#      from the ROM.
#    - The L2 Laplace curve is magenta; the MAP table prints the truth.
#    - Results apart in results/mcmc_inversion0.jls, with the calibration settings in the
#      cache key and γ_ℓ and its check saved; the plot goes to mcmc_inversion0.png.
#
#  Run from the repository root:   julia -t auto --project=. exploratory/mcmc_inversion0.jl
#  Needs the truth data written by fom_inversion.jl.
# =============================================================================

using LinearAlgebra, Printf, Random, Serialization, Statistics
using Dates: now
include(joinpath(@__DIR__, "..", "forward2d.jl"))   # model, heaters, svals, forward_data
include(joinpath(@__DIR__, "..", "rom.jl"))         # build_rom, greedy_rom, rom_data, rom_estimate

const MAKE_PLOTS = true   # set to false to skip loading Plots
MAKE_PLOTS && using Plots

# ---- 1. Setup: full model, ROM, noise-free truth data ----------------------------
const FOM = (acc = 4, r = 1, method = :projection, basis = :lgl, walls = :robin)   # the FOM of fom_inversion.jl
m = targets_model(FOM.acc, FOM.r; method = FOM.method, basis = FOM.basis, walls = FOM.walls)
L = surface_loads(m)                              # heater loads, N × 4 (one column per heater)
truth_file = joinpath(@__DIR__, "..", "results", "truth_sharp_robin_top.jls")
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
# γ of L2 per frequency: :fixed uses GAMMA at every frequency; :calibrated matches the extra
# variance γ_ℓ η_ℓ² to the measured mean-square ROM error on N_CAL FOM solves (calibrate_gamma,
# §4b), checked on N_CAL other points. The points are θ_map(L1) + CAL_SCALE · Laplace sd
# (CAL_REGION = :laplace, where the posterior lives) or prior draws (:prior).
const GAMMA_MODE = :calibrated
const N_CAL      = 100
const CAL_SEED   = 3
const CAL_REGION = :laplace
const CAL_SCALE  = 3.0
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
const GAMMAS = Ref(fill(GAMMA, length(svals)))     # γ_ℓ used below (set in the Run section)
function misfit2(est, d, σ)
    Φ = 0.0
    γ = GAMMAS[]
    for ℓ in eachindex(svals)
        v = σ[ℓ]^2 + γ[ℓ] * est.η[ℓ]^2
        for (j, l) in entries
            Φ += abs2(d[ℓ][j, l] - est.F1[ℓ][j, l]) / v + log(π * v)
        end
    end
    return Φ
end
logpost2(θ, d, σ) = -misfit2(rom_estimate(ROM, θ), d, σ) + logprior(θ)

# ---- 4b. Calibration of γ_ℓ ---------------------------------------------------------------
# The extra variance of L2 should equal the mean-square error of the ROM, per data entry:
#   γ_ℓ = mean over points θₖ and entries (j,l) of |F_jl - F₁,jl|²  /  mean over θₖ of η_ℓ(θₖ)²
# (a ratio of means: a mean of ratios is dominated by the few points where η happens to be
# tiny). The errors are ROM against FOM, without measurement noise, so |e|² is compared with
# γ_ℓ η² alone, not with σ² + γ_ℓ η².
# Points where the calibration and the validation are done:
function calibration_points(seed, θ_map, Σ, n)
    rng = Xoshiro(seed)
    CAL_REGION == :prior && return [μ .+ σ_prior .* randn(rng, 3) for _ in 1:n]
    C = cholesky(Symmetric(Σ)).L
    return [θ_map + CAL_SCALE * (C * randn(rng, 3)) for _ in 1:n]
end

# the squared entry errors E2[k, e] = |F_jl - F₁,jl|² (point k, entry e) and η² per point, at frequency ℓ
function error_table(R, θs, Fs, ℓ)
    est = [rom_estimate(R, θ) for θ in θs]
    E2 = [abs2(Fs[k][ℓ][j, l] - est[k].F1[ℓ][j, l]) for k in eachindex(θs), (j, l) in entries]
    return E2, [est[k].η[ℓ]^2 for k in eachindex(θs)]
end

calibrate_gamma(R, θs, Fs) = [(t = error_table(R, θs, Fs, ℓ); mean(t[1]) / mean(t[2])) for ℓ in eachindex(svals)]

# Validation of γ at other points: per frequency, the mean of |e|²/(γη²) (≥ 1: the ratio of
# means is 1 on the calibration set, and the ratios vary), the fraction of entries with
# |e|² ≤ 2.30 γη² (0.90 if the error were complex Gaussian with variance γη²), and the slope of
# log |e|² (mean over the entries of a point) on log η² (1 if the error scales like η).
function check_gamma(R, θs, Fs, γ)
    map(eachindex(svals)) do ℓ
        E2, η2 = error_table(R, θs, Fs, ℓ)
        z = E2 ./ (γ[ℓ] .* η2)
        x, y = log.(η2), log.(vec(mean(E2, dims = 2)))
        (; mean_z = mean(z), within = mean(z .<= -log(0.1)), slope = cov(x, y) / var(x),
           ratio = median(sqrt.(vec(mean(E2, dims = 2)) ./ η2)))     # typical rms entry error / η
    end
end

function print_gamma(γ, gc)
    @printf("\nγ_ℓ of L2 (%s):\n", GAMMA_MODE)
    gc === nothing && return @printf("  γ = %.3g at every frequency, no calibration\n", γ[1])
    @printf("  %9s  %9s  %12s  %14s  %10s  %12s\n", "s", "γ_ℓ", "mean |e|²/γη²", "within 90 %", "slope", "rms err/η")
    for (ℓ, g) in enumerate(gc)
        @printf("  %9s  %9.2e  %12.2f  %14.2f  %10.2f  %12.2e\n", @sprintf("%.4gi", imag(svals[ℓ])), γ[ℓ],
                g.mean_z, g.within, g.slope, g.ratio)
    end
    println("  (validation on other points; targets: mean ≈ 1 or above, within 90 % ≈ 0.90, slope ≈ 1)")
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

# ---- 5b. MAP and Laplace approximation of L2: Newton with finite differences ------------------
# f(θ) = -log posterior (L2). Φ₂ is not a sum of squares (the variances v_ℓ(θ) = σ² + γη(θ)²
# depend on θ, and there is a log(π v) term), so Gauss–Newton does not apply. With only 3
# parameters and a ROM that costs about a millisecond per evaluation, Newton's method with
# central differences is cheap: the gradient and Hessian take 19 evaluations of f.
#   gradient   gᵢ   = (f(θ + h eᵢ) - f(θ - h eᵢ)) / 2h
#   Hessian    Hᵢᵢ  = (f(θ + h eᵢ) - 2 f(θ) + f(θ - h eᵢ)) / h²
#              Hᵢⱼ  = (f(++) - f(+-) - f(-+) + f(--)) / 4h²,  f(±±) = f(θ ± h eᵢ ± h eⱼ)
# Step: Δ = -H⁻¹ g, with H shifted by λ I until it is positive definite (far from a mode), and
# halved until f decreases. Laplace: Σ = inv(H) at the MAP (H is the Hessian of -log posterior;
# for L0 and L1 this is inv(2 J̃ᵀ J̃) of map_laplace).
function fd_derivatives(f, θ; h = 1e-3)
    n = length(θ)
    e(i) = h .* (1:n .== i)
    f0 = f(θ)
    fp = [f(θ + e(i)) for i in 1:n]
    fm = [f(θ - e(i)) for i in 1:n]
    g = (fp - fm) ./ 2h
    H = zeros(n, n)
    for i in 1:n
        H[i, i] = (fp[i] - 2 * f0 + fm[i]) / h^2        # (2f0 would be the Float32 literal 2.0)
        for j in i + 1:n
            H[i, j] = H[j, i] = (f(θ + e(i) + e(j)) - f(θ + e(i) - e(j)) -
                                 f(θ - e(i) + e(j)) + f(θ - e(i) - e(j))) / (4h^2)
        end
    end
    return f0, g, Symmetric(H)
end

# The positive definite matrix V |Λ| Vᵀ built from H = V Λ Vᵀ (eigenvalues below 1e-6 of the
# largest replaced by that floor): where H has negative curvature, a saddle-free Newton step
# still goes downhill in every direction. Returns (that matrix, whether H had to be changed).
function spd_part(H)
    ev, V = eigen(Symmetric(Matrix(H)))
    floor_ = 1e-6 * maximum(abs, ev)
    return Symmetric(V * Diagonal(max.(abs.(ev), floor_)) * V'), any(ev .< floor_)
end

# Newton from θ0; returns (θ, f(θ), H(θ), converged)
function newton_fd(f, θ0; h = 1e-3, maxit = 50, tol = 1e-6)
    θ = copy(θ0)
    for it in 0:maxit
        f0, g, H = fd_derivatives(f, θ; h)
        Hm, modified = spd_part(H)
        Δ = -(Hm \ g)
        α = 1.0
        while f(θ + α * Δ) > f0 && α > 1e-10            # backtracking: f must decrease
            α /= 2
        end
        θ_new = θ + α * Δ
        @printf("  step %2d   -log post %.6e   k/k0 = %s   |step| %.1e%s\n", it, f0,
                join([@sprintf("%.4f", k) for k in exp.(θ)], "  "), norm(α * Δ),
                modified ? "   (negative curvature)" : "")
        θ = θ_new
        if norm(α * Δ) < tol
            f1, _, H1 = fd_derivatives(f, θ; h)
            return θ, f1, H1, true
        end
    end
    f1, _, H1 = fd_derivatives(f, θ; h)
    return θ, f1, H1, false
end

# MAP and Laplace covariance of the model with negative log posterior f, the best result of
# Newton from every start in `starts`. Returns (θ_map, Σ_laplace).
function map_laplace_newton(f, starts; h = 1e-3)
    best = nothing
    for (k, θ0) in enumerate(starts)
        println(" start $k, k/k0 = ", join([@sprintf("%.4f", x) for x in exp.(θ0)], "  "), ":")
        θ, fθ, H, ok = newton_fd(f, θ0; h)
        ok || @warn "Newton did not converge from start $k"
        best === nothing || fθ < best.f || continue
        best = (; θ, f = fθ, H, ok)
    end
    Hm, modified = spd_part(best.H)
    modified && @warn "the Hessian at the L2 MAP is not positive definite (not a local minimum, or not accurate enough): " *
                      "the Laplace covariance below uses its positive part and is only a proposal, not an approximation"
    # the Hessian with a smaller step: if the sds change, the finite differences are not accurate
    Σ = inv(Hm)
    Σ4 = inv(spd_part(fd_derivatives(f, best.θ; h = h / 4)[3])[1])
    @printf("  Laplace sd of θ: %s;  with step h/4: %s\n", round.(sqrt.(diag(Σ)), sigdigits = 4),
            round.(sqrt.(diag(Σ4)), sigdigits = 4))
    return best.θ, Symmetric(Σ)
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
# L0, L1 and L2, the Laplace approximations lap = (θ_map, Σ_laplace) of L0 and L1, the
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
        for ((θ_map, Σ_laplace), style, color, name) in ((lap_rom, :solid, "#1baf7a", "L1"), (lap_fom, :dash, "#1baf7a", "L0"),
                                                          (lap_rom2, :dot, "#b0408f", "L2"))
            plot!(p, xs, f.(xs, θ_map[i], sqrt(Σ_laplace[i, i])), color = color, linewidth = 2,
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
    savefig(fig, joinpath(@__DIR__, "mcmc_inversion0.png"))
    println("\nSaved mcmc_inversion0.png")
end

# ---- Run ---------------------------------------------------------------------------------
# results/mcmc_inversion.jls keeps every run, one per setting. A run whose settings are
# already in the file is reloaded instead of recomputed; `--recompute` (in the REPL:
# push!(ARGS, "--recompute")) redoes it and replaces the saved one. The settings are what
# a run depends on, except the code: after changing the code, recompute.
const RESULTS_FILE = joinpath(@__DIR__, "..", "results", "mcmc_inversion0.jls")
settings = (; FOM, ε, SEED, μ, σ_prior, N_ROM, N_FOM, d_true, rom_settings, GAMMA,
            GAMMA_MODE, N_CAL, CAL_SEED, CAL_REGION, CAL_SCALE)
runs = isfile(RESULTS_FILE) ? Any[deserialize(RESULTS_FILE)...] : []   # Any: runs of different layouts
saved = findfirst(r -> r.settings == settings, runs)

if saved !== nothing && !("--recompute" in ARGS)
    (; d, σ, θ_map_rom, Σ_laplace_rom, θ_map_fom, Σ_laplace_fom, θ_map_rom2, Σ_laplace_rom2, chain_rom, acc_rom,
       chain_fom, acc_fom, chain_rom2, acc_rom2, rom_n, rom_history, check, γ_cal, gamma_check) = runs[saved]
    GAMMAS[] = γ_cal
    println("Loaded the run computed $(runs[saved].computed) from results/$(basename(RESULTS_FILE))")
else
    ROM, rom_history = make_rom()                                                       # the ROM (§1)
    rom_n = size(ROM.U, 2)
    rng = Xoshiro(SEED)
    d, σ = noisy_data(d_true, ε, rng)                                                   # §2
    # §5: each chain gets the MAP and Laplace covariance of its own model; the FOM's
    # Gauss–Newton uses nothing from the ROM: it starts at the prior mean, like the ROM's
    println("MAP and Laplace with the ROM (L1), from the prior mean:")
    θ_map_rom, Σ_laplace_rom = map_laplace(Fjac_rom, d, σ, σ_prior)
    println("MAP and Laplace with the FOM (L0), from the prior mean:")
    θ_map_fom, Σ_laplace_fom = map_laplace(Fjac_fom, d, σ, σ_prior)
    # γ_ℓ of L2 (§4b): calibrated on N_CAL FOM solves and validated on N_CAL others
    γ_cal, gamma_check = fill(GAMMA, length(svals)), nothing
    if GAMMA_MODE == :calibrated
        θ_cal = calibration_points(CAL_SEED, θ_map_rom, Σ_laplace_rom, N_CAL)
        θ_val = calibration_points(CAL_SEED + 1, θ_map_rom, Σ_laplace_rom, N_CAL)
        println("Calibration of γ_ℓ: FOM data at $N_CAL + $N_CAL points ($CAL_REGION) ...")
        F_cal, F_val = [F_fom(θ) for θ in θ_cal], [F_fom(θ) for θ in θ_val]
        γ_cal = calibrate_gamma(ROM, θ_cal, F_cal)
        gamma_check = check_gamma(ROM, θ_val, F_val, γ_cal)
    end
    GAMMAS[] = γ_cal
    println("MAP and Laplace with the ROM + error estimate (L2), Newton with finite differences:")
    θ_map_rom2, Σ_laplace_rom2 = map_laplace_newton(θ -> -logpost2(θ, d, σ), [μ]) # [θ_map_rom, μ]
    # §6: RWM with the proposal covariance 2.38²/3 · Σ_laplace
    chain_rom, acc_rom = rwm(θ -> logpost(θ, F_rom, d, σ), θ_map_rom, 2.38^2 / 3 * Σ_laplace_rom, N_ROM, rng)   # L1
    chain_fom, acc_fom = rwm(θ -> logpost(θ, F_fom, d, σ), θ_map_fom, 2.38^2 / 3 * Σ_laplace_fom, N_FOM, rng)   # L0
    # L2 from its own MAP with its own Laplace proposal (only the start and the proposal;
    # the chain samples the L2 posterior)
    chain_rom2, acc_rom2 = rwm(θ -> logpost2(θ, d, σ), θ_map_rom2, 2.38^2 / 3 * Σ_laplace_rom2, N_ROM, rng)     # L2
    # the error estimate against the true ROM error at the FOM's MAP (one FOM solve)
    est, Ff = rom_estimate(ROM, θ_map_fom), F_fom(θ_map_fom)
    check = [(; err = opnorm(Ff[ℓ] - est.F1[ℓ]), η = est.η[ℓ]) for ℓ in eachindex(svals)]
    filter!(r -> r.settings != settings, runs)                                           # §8: save
    push!(runs, (; settings, computed = string(now()), d, σ, θ_map_rom, Σ_laplace_rom, θ_map_fom, Σ_laplace_fom,
                 θ_map_rom2, Σ_laplace_rom2, chain_rom, acc_rom, chain_fom, acc_fom, chain_rom2, acc_rom2,
                 rom_n, rom_history, check, γ_cal, gamma_check))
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
print_gamma(γ_cal, gamma_check)
@printf("acceptance rates: L0 %.2f, L1 %.2f, L2 %.2f\n", acc_fom, acc_rom, acc_rom2)

# the three MAPs and Laplace sds (L0 and L1: Gauss–Newton, L2: Newton with finite differences)
println("\nMAP of k/k0 and Laplace sd of θ:")
@printf("  %-3s  %-26s  %-26s\n", "", "MAP k/k0", "Laplace sd of θ")
for (name, θm, Σ) in (("L0", θ_map_fom, Σ_laplace_fom), ("L1", θ_map_rom, Σ_laplace_rom), ("L2", θ_map_rom2, Σ_laplace_rom2))
    @printf("  %-3s  %-26s  %-26s\n", name, join([@sprintf("%.4f", k) for k in exp.(θm)], "  "),
            join([@sprintf("%.4f", sd) for sd in sqrt.(diag(Σ))], "  "))
end
@printf("  true %-22s\n", join([@sprintf("%.4f", k) for k in exp.(θ_true)], "  "))

summarize("L0 (FOM)", chain_fom)                                                     # §7
summarize("L1 (ROM)", chain_rom)
summarize("L2 (ROM + error)", chain_rom2)
MAKE_PLOTS && plot_posteriors(chain_fom, chain_rom, chain_rom2, (θ_map_fom, Σ_laplace_fom), (θ_map_rom, Σ_laplace_rom),
                              (θ_map_rom2, Σ_laplace_rom2))   # §8
