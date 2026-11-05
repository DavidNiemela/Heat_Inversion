# =============================================================================
#  Deterministic baseline with the full-order model (FOM), no ROM and no noise:
#  recover the three target conductivities from the truth data by Gauss–Newton on
#  the weighted least-squares misfit.
#
#  Run from this folder:
#      julia -t auto --project=../Project fom_inversion.jl               # report and plot
#      julia -t auto --project=../Project fom_inversion.jl --recompute   # recompute first
#  The truth data are saved in results/truth_sharp_robin_top.jls (about a minute,
#  once) and the inversions in results/fom_inversion.jls.
# =============================================================================
#
#  0. All walls lose heat to the surrounding air, -k ∂u/∂n = h_c u (Robin, h_c = 1).
#     The four heaters = sensors are Gaussian heat fluxes q_l into the top wall at
#     x = 0.2, 0.4, 0.6, 0.8 (forward2d.jl), -k ∂u/∂n = h_c u - q_l there; each
#     sensor reads the q_l-weighted surface temperature, so F_jl = L_jᵀ u_l with L
#     the boundary loads ∫ q_l v ds.
#  1. Truth: LGL 8 with SATs at h = 1/640 (data error about 1e-6) at c_true, the
#     stand-in for the experiment. The data are its F_true(s_ℓ), without noise.
#  2. FOM: LGL 4 by projection at h = 1/80 (forward2d.jl), 𝒜(c) = 𝒜₀ + Σ c_i 𝒜_i,
#     in the parameters θ_i = log(k_i/k0), so c_i = e^{θ_i} - 1.
#  3. Misfit, weighted per frequency with σ_ℓ = ε max_jl |F_true(s_ℓ)|, ε = 1e-3:
#         Φ(θ) = Σ_ℓ Σ_{j≤l} |F_jl(s_ℓ; θ) - d_ℓ,jl|² / σ_ℓ² = |r(θ)|²,
#     with r the real and imaginary parts of the weighted residuals stacked (F is
#     symmetric, so only its upper triangle). The weights put the frequencies on a
#     common relative scale; σ_ℓ is also the noise level the data would have in
#     the Bayesian part, so Φ is measured in noise units: Φ_min, about 0 here,
#     measures the FOM's own model error (Φ ≈ 50 would be the noise level).
#  4. Jacobian at no extra cost: with the forward states U = (𝒜 + sW)⁻¹ L and 𝒜
#     symmetric, ∂F/∂c_i = -Uᵀ 𝒜_i U (the adjoint states are the forward states),
#     and ∂c_i/∂θ_i = e^{θ_i}.
#  5. Gauss–Newton with Levenberg–Marquardt damping, from two initial guesses: the
#     nominal values and k = k0 everywhere.
#  6. Intervals without any noise: near the minimum Φ(θ) ≈ Φ_min + (θ - θ̂)ᵀ JᵀJ (θ - θ̂),
#     so (2JᵀJ)⁻¹ says how far θ can move while the data change by no more than
#     the noise level σ_ℓ. That is the spread the estimate would have if the data
#     had noise σ_ℓ (and the Laplace approximation of the posterior without a
#     prior): computed deterministically from the Jacobian at the minimum.
#  7. The prior as Tikhonov regularization: θ ~ N(μ, diag(s²)), μ the nominal
#     values, s = 0.3 (about 30 % manufacturing spread). The objective becomes
#     Φ + ½ |(θ - μ)/s|², whose minimiser is the MAP estimate, and the curvature
#     2JᵀJ + diag(1/s²), whose inverse is the Laplace approximation of the posterior
#     covariance. The prior adds the same information 1/s² in every direction, so
#     it changes little where the data are strong and caps the uncertainty where
#     they are weak. The weight of the data against the prior depends on the noise
#     level, so this is done for assumed noise levels of 0.1 % and 1 %, against
#     least squares with its intervals at the same level. The data stay noise-free:
#     the MAP's offset from the truth is then the bias the prior introduces.
# =============================================================================

const MAKE_PLOTS = true   # set to false to skip loading Plots

using Dates: now
using LinearAlgebra
using Printf
using Serialization
using SparseArrays
include("forward2d.jl")              # the test problem, targets_model, forward_data

MAKE_PLOTS && using Plots

const ε = 1e-3                                    # relative weight (noise level) per frequency
const θ_true = log.(1 .+ c_true)
const θ_nominal = log.([4.0, 0.6, 2.5])           # nominal k/k0 from manufacturing
const starts = (("from the nominal values", θ_nominal), ("from k = k0 everywhere", zeros(3)))
const prior = (μ = θ_nominal, s = fill(0.3, 3))    # θ ~ N(μ, s²): the Tikhonov term
const noise_levels = (1e-3, 1e-2)                 # assumed noise levels for the MAP and intervals
const TRUTH = (acc = 8, r = 4, method = :sat, basis = :lgl, walls = :robin)          # h = 1/640
const FOM = (acc = 4, r = 1, method = :projection, basis = :lgl, walls = :robin)     # h = 1/80
const pairs = [(j, l) for l in eachindex(heaters) for j in 1:l]       # upper triangle
const RESULTS_DIR = joinpath(@__DIR__, "results")
const sources = :top_surface                      # heaters = sensors on the top wall
const TRUTH_FILE = joinpath(RESULTS_DIR, "truth_sharp_$(TRUTH.walls)_top.jls")
const RESULTS_FILE = joinpath(RESULTS_DIR, "fom_inversion.jls")
const truth_settings = (; TRUTH, sources, c_true, xcuts, ycuts, target_blocks, heaters, w_heater, svals, κ, k0, h_c)
const settings = (; truth_settings, ε, starts, FOM, prior, noise_levels)

# the data of the truth model, solved once and saved
function truth_data()
    if isfile(TRUTH_FILE)
        saved = deserialize(TRUTH_FILE)
        saved.settings == truth_settings && return saved.F
    end
    println("Solving the truth model (LGL 8 with SATs, h = 1/640) once ...")
    m = targets_model(TRUTH.acc, TRUTH.r; method = TRUTH.method, basis = TRUTH.basis, walls = TRUTH.walls)
    F = [sol.F for sol in forward_data(surface_loads(m), m.W, m.op(c_true))]
    mkpath(RESULTS_DIR)
    serialize(TRUTH_FILE, (; settings = truth_settings, F))
    return F
end

# the weighted residuals r(θ) and their Jacobian dr/dθ, real and imaginary parts
# stacked; one FOM solve per frequency, the Jacobian from the same states
function residual(m, θ, d, σ)
    sols = forward_data(m.L, m.W, m.op(exp.(θ) .- 1))
    n = length(svals) * length(pairs)
    rc, Jc = zeros(ComplexF64, n), zeros(ComplexF64, n, length(θ))
    k = 0
    for (ℓ, sol) in enumerate(sols)
        dF = [-transpose(sol.U) * (m.Ai[i] * sol.U) for i in eachindex(θ)]   # ∂F/∂c_i
        for (j, l) in pairs
            k += 1
            rc[k] = (sol.F[j, l] - d[ℓ][j, l]) / σ[ℓ]
            Jc[k, :] = [dF[i][j, l] * exp(θ[i]) / σ[ℓ] for i in eachindex(θ)]
        end
    end
    return [real(rc); imag(rc)], [real(Jc); imag(Jc)]
end

# Gauss–Newton with Levenberg–Marquardt damping on Φ = |r|², or with `use_prior` on
# Φ + ½ |(θ - μ)/s|² (the MAP); cov is the inverse curvature at the minimum
function gauss_newton(m, d, σ, θ0; use_prior = false, maxit = 30, tol = 1e-10)
    penalty(θ) = use_prior ? sum(abs2, (θ .- prior.μ) ./ prior.s) / 2 : 0.0
    # gradient and Gauss–Newton Hessian of the objective
    gradhess(θ, r, J) = use_prior ?
        (2J' * r + (θ .- prior.μ) ./ prior.s .^ 2, 2J' * J + Diagonal(1 ./ prior.s .^ 2)) :
        (2J' * r, 2J' * J)
    θ, λ = copy(θ0), 1e-3
    r, J = residual(m, θ, d, σ)
    obj = sum(abs2, r) + penalty(θ)
    history = [(; θ = copy(θ), Φ = sum(abs2, r))]
    for _ in 1:maxit
        g, H = gradhess(θ, r, J)
        accepted = false
        while λ < 1e10
            θn = θ - (H + λ * Diagonal(diag(H))) \ g
            rn, Jn = residual(m, θn, d, σ)
            objn = sum(abs2, rn) + penalty(θn)
            if objn < obj
                decrease = (obj - objn) / obj
                θ, r, J, obj, λ = θn, rn, Jn, objn, max(λ / 10, 1e-12)
                push!(history, (; θ = copy(θ), Φ = sum(abs2, r)))
                accepted = decrease > tol
                break
            end
            λ *= 10
        end
        accepted || break
    end
    return (; θ, Φ = sum(abs2, r), cov = inv(Symmetric(gradhess(θ, r, J)[2])), history)
end

function compute()
    d = truth_data()
    σ = [ε * maximum(abs, F) for F in d]
    m = targets_model(FOM.acc, FOM.r; method = FOM.method, basis = FOM.basis, walls = FOM.walls)
    m = merge(m, (; L = surface_loads(m)))                   # the heater loads, fixed
    J0 = residual(m, θ_nominal, d, σ)[2]
    t = @elapsed residual(m, θ_nominal, d, σ)               # timed after compilation
    # the Jacobian against central finite differences
    δθ = 1e-5
    J_fd = reduce(hcat, [(residual(m, θ_nominal .+ δθ .* (1:3 .== i), d, σ)[1] -
                          residual(m, θ_nominal .- δθ .* (1:3 .== i), d, σ)[1]) / 2δθ for i in 1:3])
    runs = map(starts) do (name, θ0)
        (; name, gauss_newton(m, d, σ, θ0)...)
    end
    # the prior as Tikhonov regularization, at each assumed noise level ε′: the MAP
    # with its Laplace covariance, and least squares with its covariance at that level
    # (the weights σ_ℓ scale with the noise level, so the covariance with ε′²)
    levels = map(noise_levels) do ε′
        (; ε = ε′, ls_cov = runs[1].cov .* (ε′ / ε)^2,
         map = gauss_newton(m, d, σ .* (ε′ / ε), θ_nominal; use_prior = true))
    end
    return (; N = length(m.x), t_eval = t, jac_check = norm(J0 - J_fd) / norm(J_fd), runs, levels)
end

function report(R)
    @printf("\nWalls: %s (h_c = %g). FOM: LGL %d by projection at h = 1/%d, %d unknowns, %.2f s per misfit and Jacobian\n",
            FOM.walls, h_c, FOM.acc, round(Int, FOM.acc * FOM.r / 0.05), R.N, R.t_eval)
    @printf("Heaters = sensors: %d heat-flux patches on the top wall. Data: the truth model's F at %d frequencies × %d entries,\n",
            length(heaters), length(svals), length(pairs))
    @printf("no noise; weights σ_ℓ = %.0e max|F(s_ℓ)|\n", ε)
    @printf("True k/k0 = %s\n", join(round.(exp.(θ_true), digits = 3), ", "))
    @printf("Jacobian -Uᵀ𝒜ᵢU against central finite differences: relative difference %.1e\n", R.jac_check)
    for run in R.runs
        println("\n$(run.name): $(length(run.history) - 1) Gauss–Newton steps")
        @printf("   %4s  %11s  %s\n", "step", "Φ", "k/k0 of the three targets")
        for (it, h) in enumerate(run.history)
            @printf("   %4d  %11.4g  %s\n", it - 1, h.Φ, join([@sprintf("%.4f", k) for k in exp.(h.θ)], "  "))
        end
        sd = sqrt.(diag(run.cov))
        for i in eachindex(run.θ)
            @printf("   target %d: k/k0 = %.4f (true %.4f, error %+.2f %%); with %.1f %% noise: 95 %% interval [%.4f, %.4f]\n",
                    i, exp(run.θ[i]), exp(θ_true[i]), 100 * (exp(run.θ[i] - θ_true[i]) - 1), 100ε,
                    exp(run.θ[i] - 2sd[i]), exp(run.θ[i] + 2sd[i]))
        end
        corr = run.cov ./ (sd * sd')
        @printf("   correlations of θ: D₁–D₂ %+.2f, D₁–D₃ %+.2f, D₂–D₃ %+.2f\n", corr[1, 2], corr[1, 3], corr[2, 3])
        @printf("   final Φ = %.3g: the FOM's model error, %.1f %% of the noise level per datum\n",
                run.Φ, 100 * sqrt(run.Φ / (length(svals) * length(pairs))))
    end
    @printf("\nWith the prior as Tikhonov term: k/k0 ~ %s × e^{±%.1f} (1 sd); 95 %% intervals\n",
            join(round.(exp.(prior.μ), digits = 2), ", "), prior.s[1])
    ls = R.runs[1]
    for lev in R.levels
        @printf("   assumed noise %.1f %% (%d Gauss–Newton steps for the MAP):\n", 100lev.ε, length(lev.map.history) - 1)
        sd_ls, sd_map = sqrt.(diag(lev.ls_cov)), sqrt.(diag(lev.map.cov))
        for i in eachindex(ls.θ)
            @printf("     target %d (true %.2f): least squares %.3f [%.3f, %.3f]   MAP %.3f [%.3f, %.3f]\n",
                    i, exp(θ_true[i]), exp(ls.θ[i]), exp(ls.θ[i] - 2sd_ls[i]), exp(ls.θ[i] + 2sd_ls[i]),
                    exp(lev.map.θ[i]), exp(lev.map.θ[i] - 2sd_map[i]), exp(lev.map.θ[i] + 2sd_map[i]))
        end
    end
end

function plot_results(R)
    colors = ["#2a78d6", "#eb6834"]
    p1 = plot(yscale = :log10, xlabel = "Gauss–Newton step", ylabel = "misfit Φ", framestyle = :box,
              gridalpha = 0.15, legend = :topright, title = "misfit (noise-free data)")
    for (k, run) in enumerate(R.runs)
        plot!(p1, 0:(length(run.history) - 1), getfield.(run.history, :Φ), color = colors[k],
              lw = 2, marker = :circle, ms = 4, msw = 0, label = run.name)
    end
    hline!(p1, [length(svals) * length(pairs)], color = :gray, ls = :dot,
           label = "Φ = 50: the misfit of $(100ε) % noise")
    p2 = plot(xlabel = "target", ylabel = "k / k0", framestyle = :box, gridalpha = 0.15, yscale = :log10,
              xticks = (1:3, ["D₁ (shallow)", "D₂ (deep)", "D₃ (deep)"]), xlims = (0.5, 3.5), ylims = (0.1, 60),
              legend = :bottomleft, title = "estimates, 95 % intervals at assumed noise")
    lo, hi = exp.(prior.μ .- 2prior.s), exp.(prior.μ .+ 2prior.s)
    for i in 1:3
        plot!(p2, [i - 0.4, i + 0.4, i + 0.4, i - 0.4, i - 0.4], [lo[i], lo[i], hi[i], hi[i], lo[i]],
              seriestype = :shape, fillcolor = :gray92, linecolor = :gray75, label = i == 1 ? "prior 95 %" : "")
    end
    ls = R.runs[1]
    series = [(ls.θ, R.levels[1].ls_cov, "least squares, 0.1 % noise"), (R.levels[1].map.θ, R.levels[1].map.cov, "MAP, 0.1 % noise"),
              (ls.θ, R.levels[2].ls_cov, "least squares, 1 % noise"), (R.levels[2].map.θ, R.levels[2].map.cov, "MAP, 1 % noise")]
    pal = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
    for (k, (θ, cov, label)) in enumerate(series)
        sd = sqrt.(diag(cov))
        x = (1:3) .+ 0.13 * (k - 2.5)
        scatter!(p2, x, exp.(θ), yerror = (exp.(θ) .- exp.(θ .- 2sd), exp.(θ .+ 2sd) .- exp.(θ)), color = pal[k],
                 markerstrokecolor = pal[k], ms = 4, msw = 1, label = label)
    end
    scatter!(p2, 1:3, exp.(θ_true), color = :black, markershape = :star5, ms = 7, label = "truth")
    fig = plot(p1, p2, layout = (1, 2), size = (1300, 480), left_margin = 5Plots.mm, bottom_margin = 5Plots.mm)
    savefig(fig, joinpath(@__DIR__, "fom_inversion.png"))
    println("\nSaved fom_inversion.png")
end

# -----------------------------------------------------------------------------
# Run: load the saved numbers if they match the settings, else compute and save
# -----------------------------------------------------------------------------
R = isfile(RESULTS_FILE) && !("--recompute" in ARGS) ? deserialize(RESULTS_FILE) : nothing
if R !== nothing && R.settings == settings
    println("Loaded the numbers from results/$(basename(RESULTS_FILE)) (computed $(R.computed))")
else
    R = (; settings, computed = string(now()), compute()...)
    mkpath(RESULTS_DIR)
    serialize(RESULTS_FILE, R)
    println("Saved the numbers to results/$(basename(RESULTS_FILE))")
end
report(R)
MAKE_PLOTS && plot_results(R)
