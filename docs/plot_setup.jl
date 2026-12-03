# =============================================================================
#  The test problem at a glance, for the README: docs/setup.png.
#
#  The unit box with conductivity k = k0, the three targets D₁, D₂, D₃ with their true k/k0,
#  and the four heaters on the top wall (their flux profiles q_l, drawn above the wall), which
#  are also the sensors. Geometry and values come from forward2d.jl; no model is assembled.
#
#  Run from the repository root:   julia --project=. docs/plot_setup.jl
# =============================================================================

include(joinpath(@__DIR__, "..", "forward2d.jl"))   # targets, heaters, c_true, surface_heater, svals
using Plots, Printf

rect(x0, x1, y0, y1) = Shape([x0, x1, x1, x0], [y0, y0, y1, y1])
ink, muted = "#222222", "#555555"
p = plot(; aspect_ratio = 1, xlims = (-0.03, 1.03), ylims = (-0.08, 1.22), framestyle = :none, legend = false,
         grid = false, size = (700, 780), titlefontsize = 11,
         title = @sprintf("Recover k/k₀ of D₁, D₂, D₃ from lock-in data at %d frequencies, ω = 1 … 10³", length(svals)))

# the box (k = k0) and the targets: conductive (k > k0) warm, insulating (k < k0) cool
plot!(p, rect(0, 1, 0, 1); fillcolor = "#f4f4f2", linecolor = ink, lw = 2)
annotate!(p, 0.72, 0.1, text("background k = k₀", 10, muted))
for (t, (x0, x1, y0, y1)) in enumerate(targets)
    kk = 1 + c_true[t]
    col = kk > 1 ? "#eb6834" : "#2a78d6"
    plot!(p, rect(x0, x1, y0, y1); fillcolor = col, fillalpha = 0.35, linecolor = col, lw = 1.5)
    annotate!(p, (x0 + x1) / 2, (y0 + y1) / 2,
              text(@sprintf("D%c   k/k₀ = %g\ndepth %.2f–%.2f", ('₁', '₂', '₃')[t], kk, 1 - y1, 1 - y0), 9, :center, ink))
end

# the heaters = sensors: the flux profiles q_l(x) on the top wall, drawn above it
xs = range(0, 1, length = 2001)
for (l, (xl, _)) in enumerate(heaters)
    q = surface_heater.(xs, xl)
    on = q .> 0
    plot!(p, Shape([xs[on]; reverse(xs[on])], [1 .+ 0.09 .* q[on]; fill(1.0, count(on))]);
          fillcolor = "#333333", fillalpha = 0.85, linecolor = "#333333")
    annotate!(p, xl, 1.125, text("$l", 10, ink))
end
annotate!(p, 0.5, 1.175, text("heaters 1–4 on the top wall, also the sensors", 10, ink))
annotate!(p, 0.5, -0.045, text("all walls lose heat to the surrounding air (Robin condition)", 10, muted))

savefig(p, joinpath(@__DIR__, "setup.png"))
println("saved docs/setup.png")
