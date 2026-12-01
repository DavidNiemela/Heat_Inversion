# =============================================================================
#  2D marginals of the sampled posteriors of mcmc_inversion.jl, in θ = log(k/k0).
#  Rows: L0 (FOM), L1 (ROM), L2 (ROM + error estimate). Columns: the pairs (θ₁,θ₂),
#  (θ₁,θ₃), (θ₂,θ₃). Each panel shows the samples, the 90 % ellipse of the Laplace
#  approximation (L0's for L0, L1's for L1 and L2, which is also their proposal), the
#  MAP and the truth. Axes are shared down each column, so the three models compare directly.
#
#  Loads the latest run saved in results/mcmc_inversion.jls (no sampling here).
#  Run from the repository root:   julia --project=. exploratory/plot_posterior_2d.jl
#  or in the REPL:         include("exploratory/plot_posterior_2d.jl")
# =============================================================================

using LinearAlgebra, Serialization, Statistics, Printf, Plots
include(joinpath(@__DIR__, "..", "forward2d.jl"))   # c_true

const BURN_FRACTION = 0.1   # first part of every chain dropped as burn-in

# the points of the `level` credible ellipse of N(m, Σ), in the coordinates (i, j)
function credible_ellipse(m, Σ, i, j; level = 0.9)
    C = cholesky(Symmetric(Σ[[i, j], [i, j]])).L
    r = sqrt(-2 * log(1 - level))                 # radius for χ² with 2 degrees of freedom
    pts = [m[[i, j]] + r * C * [cos(t), sin(t)] for t in range(0, 2π, length = 200)]
    return first.(pts), last.(pts)
end

function posterior_2d()
    file = joinpath(@__DIR__, "..", "results", "mcmc_inversion.jls")
    runs = filter(r -> hasproperty(r, :chain_rom2), Any[deserialize(file)...])
    isempty(runs) && error("no run with the three chains in $file: run mcmc_inversion.jl first")
    rn = runs[argmax([r.computed for r in runs])]
    θ_true = log.(1 .+ c_true)
    burn(ch) = ch[:, ceil(Int, BURN_FRACTION * size(ch, 2)) + 1:end]
    models = [("L0 (FOM)",          burn(rn.chain_fom),  (rn.θ_map_fom, rn.Σ_laplace_fom), "#eb6834", 0.35),
              ("L1 (ROM)",          burn(rn.chain_rom),  (rn.θ_map_rom, rn.Σ_laplace_rom), "#2a78d6", 0.10),
              ("L2 (ROM + error)",  burn(rn.chain_rom2), (rn.θ_map_rom, rn.Σ_laplace_rom), "#5b2a86", 0.10)]
    pairs = [(1, 2), (1, 3), (2, 3)]
    lab = ["θ₁ = log(k₁/k₀)", "θ₂ = log(k₂/k₀)", "θ₃ = log(k₃/k₀)"]

    # axis limits per parameter: all the samples and the truth, plus a margin
    lims = map(1:3) do i
        lo, hi = extrema([reduce(vcat, [vec(mdl[2][i, :]) for mdl in models]); θ_true[i]])
        δ = 0.05 * (hi - lo)
        (lo - δ, hi + δ)
    end

    @printf("run computed %s; %d / %d / %d samples after burn-in (L0 / L1 / L2)\n", rn.computed,
            size(models[1][2], 2), size(models[2][2], 2), size(models[3][2], 2))
    @printf("correlation of θ:   %-18s  (θ₁,θ₂)  (θ₁,θ₃)  (θ₂,θ₃)\n", "")
    for (name, ch, _, _, _) in models
        @printf("                    %-18s  %7.2f  %7.2f  %7.2f\n", name,
                (cor(ch[i, :], ch[j, :]) for (i, j) in pairs)...)
    end

    panels = []
    for (r, (name, ch, (θmap, Σ), color, alpha)) in enumerate(models), (c, (i, j)) in enumerate(pairs)
        p = plot(xlabel = r == 3 ? lab[i] : "", ylabel = c == 1 ? name * "\n" * lab[j] : lab[j],
                 xlims = lims[i], ylims = lims[j], framestyle = :box, gridalpha = 0.15,
                 legend = (r == 1 && c == 1) ? :topleft : false, titlefontsize = 10,
                 title = r == 1 ? "(θ$(i), θ$(j))" : "")
        scatter!(p, ch[i, :], ch[j, :], ms = 2, markerstrokewidth = 0, color = color, alpha = alpha,
                 label = "samples")
        ex, ey = credible_ellipse(θmap, Σ, i, j)
        plot!(p, ex, ey, color = "#1baf7a", linewidth = 2, label = "Laplace, 90 %")
        scatter!(p, [θmap[i]], [θmap[j]], marker = :circle, ms = 5, color = :white, markerstrokecolor = :black,
                 label = "MAP")
        scatter!(p, [θ_true[i]], [θ_true[j]], marker = :x, ms = 8, markerstrokewidth = 2, color = :red,
                 label = "truth")
        push!(panels, p)
    end
    fig = plot(panels..., layout = (3, 3), size = (1350, 1200), left_margin = 8Plots.mm,
               bottom_margin = 5Plots.mm)
    out = joinpath(@__DIR__, "plot_posterior_2d.png")
    savefig(fig, out); println(out)
    return fig
end

display(posterior_2d())
