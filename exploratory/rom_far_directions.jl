# =============================================================================
#  Where do the ROM posteriors move? For the far-from-training ROMs of rom_far_seeds.jl:
#  the truth, the prior mean μ, the training centre, and the posterior means of L0, L1 and
#  L2 (calibrated γ), in the (θᵢ, θⱼ) planes, with arrows from L0's mean to those of L1 and L2.
#  Loads results/rom_far_seeds.jls and results/mcmc_inversion.jls (no sampling).
#  Run from the repository root:   julia --project=. exploratory/rom_far_directions.jl
# =============================================================================
using LinearAlgebra, Serialization, Statistics, Printf, Plots

function ellipse(ch, i, j; level = 0.9)
    m, Σ = vec(mean(ch, dims = 2))[[i, j]], cov(ch')[[i, j], [i, j]]
    C = cholesky(Symmetric(Σ)).L; r = sqrt(-2 * log(1 - level))
    pts = [m + r * C * [cos(t), sin(t)] for t in range(0, 2π, length = 200)]
    return first.(pts), last.(pts)
end

function directions()
    runs = filter(r -> hasproperty(r, :chain_rom2), Any[deserialize(joinpath(@__DIR__, "..", "results", "mcmc_inversion.jls"))...])
    rn = runs[argmax([r.computed for r in runs])]
    μ, S = rn.settings.μ, deserialize(joinpath(@__DIR__, "..", "results", "rom_far_seeds.jls"))
    θt, dir = S.θ_true, [1, 1, 1] / √3
    ref = rn.chain_fom[:, ceil(Int, 0.1 * size(rn.chain_fom, 2)) + 1:end]
    lab, pairs, shifts = ["θ₁", "θ₂", "θ₃"], [(1, 2), (1, 3), (2, 3)], sort(collect(keys(S.results)))
    panels = []
    for shift in shifts
        c = θt .+ shift .* dir
        out = S.results[shift]
        m1 = vec(mean(mean(o.ch1, dims = 2) for o in out)); m2 = vec(mean(mean(o.ch2, dims = 2) for o in out))
        m0 = vec(mean(ref, dims = 2))
        for (k, (i, j)) in enumerate(pairs)
            first = shift == shifts[1] && k == 1
            p = plot(; xlabel = lab[i], ylabel = lab[j], legend = first ? :bottomright : false, legendfontsize = 7,
                     title = "shift $shift: $(lab[i]) vs $(lab[j])")
            x, y = ellipse(ref, i, j); plot!(p, x, y; color = "#eb6834", lw = 2, label = "L0 90% ellipse")
            plot!(p, [θt[i], c[i]], [θt[j], c[j]]; color = :gray, ls = :dash, label = "truth → training centre")
            scatter!(p, [c[i]], [c[j]]; marker = :square, ms = 8, color = "#2a9d5b", label = "training centre")
            scatter!(p, [μ[i]], [μ[j]]; marker = :diamond, ms = 7, color = :gray, label = "prior mean μ")
            scatter!(p, [θt[i]], [θt[j]]; marker = :star5, ms = 10, color = :black, label = "truth")
            scatter!(p, [m0[i]], [m0[j]]; ms = 5, color = "#eb6834", label = "L0 mean")
            for (m, col, nm) in ((m1, "#2a78d6", "L1 mean"), (m2, "#5b2a86", "L2 cal mean"))
                plot!(p, [m0[i], m[i]], [m0[j], m[j]]; color = col, lw = 2, arrow = :closed, label = "")
                scatter!(p, [m[i]], [m[j]]; ms = 6, color = col, label = nm)
            end
            push!(panels, p)
        end
    end
    plt = plot(panels...; layout = (length(shifts), 3), size = (1500, 520 * length(shifts)), margin = 4Plots.mm,
               plot_title = "ROM trained far from the posterior: arrows from L0's mean to the means of L1 and L2")
    savefig(plt, joinpath(@__DIR__, "rom_far_directions.png"))
    println("saved rom_far_directions.png")
end
directions()
