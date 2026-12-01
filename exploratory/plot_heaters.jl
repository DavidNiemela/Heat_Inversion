using LinearAlgebra, SparseArrays, Plots
include(joinpath(@__DIR__, "..", "forward2d.jl"))

const SURFACE = false      # true: top-wall (Robin) heaters, false: interior heaters at y = 0.9

m = targets_model(4, 1; method = :projection, basis = :lgl, walls = :robin)
L = SURFACE ? surface_loads(m) : interior_loads(m.x, m.y, m.W)

if SURFACE
    # domain with targets and heaters, and the load profiles along the top wall y = 1
    top = findall(≈(1.0), m.y); p = sortperm(m.x[top]); top = top[p]
    pr = plot(layout = (2, 1), size = (800, 800))
    plot!(pr[1], xlim = (0, 1), ylim = (0, 1), aspect_ratio = 1, title = "Domain, targets, top heaters", legend = false)
    for (x0, x1, y0, y1) in targets
        plot!(pr[1], [x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], seriestype = :shape, fillalpha = 0.3, label = "")
    end
    scatter!(pr[1], [h[1] for h in heaters], fill(1.0, 4), marker = :star5, ms = 8, color = :red)
    for l in 1:4
        plot!(pr[2], m.x[top], L[top, l], label = "heater $l (x=$(heaters[l][1]))", xlabel = "x",
              ylabel = "load ∫ q_l v ds", title = "Top-wall heater loads")
    end
    name = "top_heaters.png"
else
    # one panel per heater: the load W b_l at every grid node
    pr = plot(layout = (2, 2), size = (900, 800), aspect_ratio = 1, xlim = (0, 1), ylim = (0, 1))
    for l in 1:4
        scatter!(pr[l], m.x, m.y, zcolor = L[:, l], ms = 3, markerstrokewidth = 0, c = :viridis,
                 title = "load W b_$l  (heater at x=$(heaters[l][1]))", legend = false, colorbar = true)
        for (x0, x1, y0, y1) in targets
            plot!(pr[l], [x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color = :white, lw = 1, label = "")
        end
    end
    name = "interior_heaters.png"
end

out = joinpath(@__DIR__, name)
savefig(pr, out); println(out)
display(pr)
