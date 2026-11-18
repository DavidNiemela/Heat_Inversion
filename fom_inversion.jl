# =============================================================================
#  Deterministic baseline with the full-order model (FOM), no ROM and no noise:
#  recover the three target conductivities from the truth data by Gauss–Newton on
#  the weighted least-squares misfit.
#
#  Run from this folder:
#      julia -t auto --project=. fom_inversion.jl               # report and plot
#      julia -t auto --project=. fom_inversion.jl --recompute   # recompute first
#  The truth data are saved in results/truth_sharp_robin_top.jls (about a minute,
#  once) and the inversions in results/fom_inversion.jls.
# =============================================================================
#
#  0. All walls lose heat to the surrounding air, -k ∂u/∂n = h_c u (Robin, h_c = 1).
#     The four heaters = sensors are heat fluxes q_l into the top wall at
#     x = 0.2, 0.4, 0.6, 0.8 (forward2d.jl), -k ∂u/∂n = h_c u - q_l there; each
#     sensor reads the q_l-weighted surface temperature, so F_jl = L_jᵀ u_l with L
#     the boundary loads ∫ q_l v ds. Each q_l is cos² on [x_l - 0.1, x_l + 0.1], so
#     the four supports are disjoint and the loads exactly orthogonal.
#  1. Truth: LGL 8 with SATs at h = 1/640 (data error about 1e-6) at c_true, the
#     stand-in for the experiment. The data are its F_true(s_ℓ), without noise.
#  2. FOM: LGL 4 by projection at h = 1/80 (forward2d.jl), 𝒜(c) = 𝒜₀ + Σ c_i 𝒜_i,
#     in the parameters θ_i = log(k_i/k0), so c_i = e^{θ_i} - 1.
#  3. Misfit, each frequency weighted by its largest datum, w_ℓ = max_jl |F_true(s_ℓ)|:
#         Φ(θ) = Σ_ℓ Σ_{j≤l} |F_jl(s_ℓ; θ) - d_ℓ,jl|² / w_ℓ² = |r(θ)|²,
#     with r the real and imaginary parts of the weighted residuals stacked (F is
#     symmetric, so only its upper triangle). The weights put the frequencies on a
#     common relative scale, so √(Φ/n) over the n data is the RMS relative error;
#     Φ_min, about 0 here, measures the FOM's own model error.
#  4. Jacobian at no extra cost: with the forward states U = (𝒜 + sW)⁻¹ L and 𝒜
#     symmetric, ∂F/∂c_i = -Uᵀ 𝒜_i U (the adjoint states are the forward states),
#     and ∂c_i/∂θ_i = e^{θ_i}.
#  5. Gauss–Newton with Levenberg–Marquardt damping, from two initial guesses: the
#     nominal values and k = k0 everywhere.
# =============================================================================

const MAKE_PLOTS = true   # set to false to skip loading Plots

using Dates: now
using LinearAlgebra
using Printf
using Serialization
using SparseArrays
include("forward2d.jl")              # the test problem, targets_model, forward_data

MAKE_PLOTS && using Plots

const θ_true = log.(1 .+ c_true)
const θ_nominal = log.([4.0, 0.6, 2.5])           # nominal k/k0 from manufacturing
const starts = (("from the nominal values", θ_nominal), ("from k = k0 everywhere", zeros(3)))
const TRUTH = (acc = 8, r = 4, method = :sat, basis = :lgl, walls = :robin)          # h = 1/640
const FOM = (acc = 4, r = 1, method = :projection, basis = :lgl, walls = :robin)     # h = 1/80
const pairs = [(j, l) for l in eachindex(heaters) for j in 1:l]       # upper triangle
const RESULTS_DIR = joinpath(@__DIR__, "results")
const sources = :top_surface                      # heaters = sensors on the top wall
const TRUTH_FILE = joinpath(RESULTS_DIR, "truth_sharp_$(TRUTH.walls)_top.jls")
const RESULTS_FILE = joinpath(RESULTS_DIR, "fom_inversion.jls")
const truth_settings = (; TRUTH, sources, c_true, xcuts, ycuts, target_blocks, heaters, a_heater, svals, κ, k0, h_c)
const settings = (; truth_settings, starts, FOM)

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
function residual(m, θ, d, w)
    sols = forward_data(m.L, m.W, m.op(exp.(θ) .- 1))
    n = length(svals) * length(pairs)
    rc, Jc = zeros(ComplexF64, n), zeros(ComplexF64, n, length(θ))
    k = 0
    for (ℓ, sol) in enumerate(sols)
        dF = [-transpose(sol.U) * (m.Ai[i] * sol.U) for i in eachindex(θ)]   # ∂F/∂c_i
        for (j, l) in pairs
            k += 1
            rc[k] = (sol.F[j, l] - d[ℓ][j, l]) / w[ℓ]
            Jc[k, :] = [dF[i][j, l] * exp(θ[i]) / w[ℓ] for i in eachindex(θ)]
        end
    end
    return [real(rc); imag(rc)], [real(Jc); imag(Jc)]
end

# Gauss–Newton with Levenberg–Marquardt damping on Φ = |r|²
function gauss_newton(m, d, w, θ0; maxit = 30, tol = 1e-10)
    θ, λ = copy(θ0), 1e-3
    r, J = residual(m, θ, d, w)
    Φ = sum(abs2, r)
    history = [(; θ = copy(θ), Φ)]
    for _ in 1:maxit
        g, H = 2J' * r, 2J' * J                        # gradient and Gauss–Newton Hessian
        accepted = false
        while λ < 1e10
            θn = θ - (H + λ * Diagonal(diag(H))) \ g
            rn, Jn = residual(m, θn, d, w)
            Φn = sum(abs2, rn)
            if Φn < Φ
                decrease = (Φ - Φn) / Φ
                θ, r, J, Φ, λ = θn, rn, Jn, Φn, max(λ / 10, 1e-12)
                push!(history, (; θ = copy(θ), Φ))
                accepted = decrease > tol
                break
            end
            λ *= 10
        end
        accepted || break
    end
    return (; θ, Φ, history)
end

function compute()
    d = truth_data()
    w = [maximum(abs, F) for F in d]                          # weight of each frequency
    m = targets_model(FOM.acc, FOM.r; method = FOM.method, basis = FOM.basis, walls = FOM.walls)
    m = merge(m, (; L = surface_loads(m)))                   # the heater loads, fixed
    J0 = residual(m, θ_nominal, d, w)[2]
    t = @elapsed residual(m, θ_nominal, d, w)               # timed after compilation
    # the Jacobian against central finite differences
    δθ = 1e-5
    J_fd = reduce(hcat, [(residual(m, θ_nominal .+ δθ .* (1:3 .== i), d, w)[1] -
                          residual(m, θ_nominal .- δθ .* (1:3 .== i), d, w)[1]) / 2δθ for i in 1:3])
    runs = map(starts) do (name, θ0)
        (; name, gauss_newton(m, d, w, θ0)...)
    end
    return (; N = length(m.x), t_eval = t, jac_check = norm(J0 - J_fd) / norm(J_fd), runs)
end

function report(R)
    @printf("\nWalls: %s (h_c = %g). FOM: LGL %d by projection at h = 1/%d, %d unknowns, %.2f s per misfit and Jacobian\n",
            FOM.walls, h_c, FOM.acc, round(Int, FOM.acc * FOM.r / 0.05), R.N, R.t_eval)
    @printf("Heaters = sensors: %d heat-flux patches on the top wall. Data: the truth model's F at %d frequencies × %d entries,\n",
            length(heaters), length(svals), length(pairs))
    println("no noise; each frequency weighted by 1/max|F(s_ℓ)|")
    @printf("True k/k0 = %s\n", join(round.(exp.(θ_true), digits = 3), ", "))
    @printf("Jacobian -Uᵀ𝒜ᵢU against central finite differences: relative difference %.1e\n", R.jac_check)
    for run in R.runs
        println("\n$(run.name): $(length(run.history) - 1) Gauss–Newton steps")
        @printf("   %4s  %11s  %s\n", "step", "Φ", "k/k0 of the three targets")
        for (it, h) in enumerate(run.history)
            @printf("   %4d  %11.4g  %s\n", it - 1, h.Φ, join([@sprintf("%.4f", k) for k in exp.(h.θ)], "  "))
        end
        for i in eachindex(run.θ)
            @printf("   target %d: k/k0 = %.4f (true %.4f, error %+.2f %%)\n",
                    i, exp(run.θ[i]), exp(θ_true[i]), 100 * (exp(run.θ[i] - θ_true[i]) - 1))
        end
        @printf("   final Φ = %.3g: RMS relative error %.1e per datum, the FOM's model error\n",
                run.Φ, sqrt(run.Φ / (length(svals) * length(pairs))))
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
    p2 = plot(xlabel = "target", ylabel = "k / k0", framestyle = :box, gridalpha = 0.15, yscale = :log10,
              xticks = (1:3, ["D₁ (shallow)", "D₂ (middle)", "D₃ (deep)"]), xlims = (0.5, 3.5), ylims = (0.3, 10),
              legend = :bottomleft, title = "estimates")
    for (k, run) in enumerate(R.runs)
        scatter!(p2, (1:3) .+ 0.12 * (2k - 3), exp.(run.θ), color = colors[k], markerstrokecolor = colors[k],
                 ms = 5, msw = 1, label = run.name)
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
