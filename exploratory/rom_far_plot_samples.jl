# =============================================================================
#  2D marginals of every chain of rom_far_plot.jl (no sampling: loads results/rom_far_plot.jls).
#  Rows: L0, L1, L2 cal, L2 cal (re). Columns: (θ₁,θ₂), (θ₁,θ₃), (θ₂,θ₃). Each panel shows the
#  samples of that chain, its own 90 % ellipse (solid, in its color), L0's 90 % ellipse (dashed
#  orange, for reference) and the truth. Axes are shared down each column.
#
#  Run from the repository root:   julia --project=. exploratory/rom_far_plot_samples.jl
# =============================================================================

using LinearAlgebra, Serialization, Statistics, Printf, Plots

function ellipse(ch, i, j; level = 0.9)
    m, Σ = vec(mean(ch, dims = 2))[[i, j]], cov(ch')[[i, j], [i, j]]
    C = cholesky(Symmetric(Σ)).L; r = sqrt(-2 * log(1 - level))
    pts = [m + r * C * [cos(t), sin(t)] for t in range(0, 2π, length = 200)]
    return first.(pts), last.(pts)
end

function plot_samples()
    r = deserialize(joinpath(@__DIR__, "..", "results", "rom_far_plot.jls"))
    models, θ_true = r.models, r.θ_true
    lab = ["θ₁", "θ₂", "θ₃"]
    pairs = [(1, 2), (1, 3), (2, 3)]
    lims = map(1:3) do i
        lo = min(θ_true[i], minimum(minimum(ch[i, :]) for (_, ch, _) in models))
        hi = max(θ_true[i], maximum(maximum(ch[i, :]) for (_, ch, _) in models))
        (lo - 0.03 * (hi - lo), hi + 0.03 * (hi - lo))
    end
    ref = models[1][2]
    panels = []
    for (row, (name, ch, col)) in enumerate(models), (c, (i, j)) in enumerate(pairs)
        k = 1:max(1, size(ch, 2) ÷ 3000):size(ch, 2)             # thin to ~3000 points
        p = plot(; xlims = lims[i], ylims = lims[j], legend = false,
                 xlabel = row == length(models) ? lab[i] : "", ylabel = c == 1 ? "$name\n$(lab[j])" : lab[j],
                 title = row == 1 ? "$(lab[i]) vs $(lab[j])" : "")
        scatter!(p, ch[i, k], ch[j, k]; ms = 1.5, alpha = 0.2, color = col, markerstrokewidth = 0)
        if row > 1
            x, y = ellipse(ref, i, j); plot!(p, x, y; color = models[1][3], ls = :dash, lw = 2)
        end
        x, y = ellipse(ch, i, j); plot!(p, x, y; color = :black, lw = 1.5)
        scatter!(p, [θ_true[i]], [θ_true[j]]; marker = :star5, ms = 9, color = :black)
        push!(panels, p)
    end
    plt = plot(panels...; layout = (length(models), 3), size = (1400, 1100), margin = 3Plots.mm,
               plot_title = @sprintf("ROM trained far from the posterior (shift %.1f): samples, own 90%% ellipse (black), L0's 90%% ellipse (dashed)", r.shift))
    out = joinpath(@__DIR__, "rom_far_plot_samples.png")
    savefig(plt, out)
    println("saved ", out)
end

plot_samples()
