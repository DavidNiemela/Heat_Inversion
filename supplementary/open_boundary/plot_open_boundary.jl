# =============================================================================
#  Pictures of the open boundary of open_boundary.jl (FD version), at the true conductivities:
#    open_boundary_grid.png       the grid: the whole domain, the first geometric steps, and the
#                                 step sizes h_j = h e^{jπ/√k} against a smoothly graded reference
#    open_boundary_fields.png     log₁₀|u| of heater 1 (x = 0.2, next to the left wall) at ω = 1 for
#                                 the bounded model, the k = 6 extension and the reference
#                                 open domain (graded, ratio 1.1, to 200 beyond each wall)
#    open_boundary_profiles.png   |u| along the top surface through the left wall and down x = 0.5
#                                 through the bottom wall (ω = 1 and ω = 51.8), and the data
#                                 difference ‖F - F_ref‖₂ / σ_ℓ against ω
#
#  Run from this folder:   julia -t auto --project=../.. plot_open_boundary.jl
# =============================================================================

include("open_boundary.jl")    # the models (the study runs only when open_boundary.jl is the script)

function graded(ratio, L)      # outward steps h·ratio^j until they reach L beyond the wall
    h, s = 0.05 / OB_R, Float64[]
    while sum(s; init = 0.0) < L
        push!(s, h * ratio^(length(s) + 1))
    end
    return s
end

const COL = Dict(:bounded => "#D55E00", :k4 => "#56B4E9", :k6 => "#0072B2", :k12 => "#009E73", :ref => "#222222")
θt = log.(1 .+ c_true)
ω = imag.(svals)
models = Dict(:bounded => fd_model(open = false), :k4 => fd_model(open = true, k = 4), :k6 => fd_model(open = true, k = 6),
              :k12 => fd_model(open = true, k = 12), :ref => fd_model(open = true, steps = graded(1.1, 200.0)))
sols = Dict(name => forward_data(m.L, m.W, m.op(exp.(θt) .- 1)) for (name, m) in models)
println("solved: ", join(["$name (N = $(m.N))" for (name, m) in models], ", "))

# ---- 1. the grid ------------------------------------------------------------------------------
m6 = models[:k6]
xs6, ys6 = sort(unique(m6.x)), sort(unique(m6.y))
xs6 = [minimum(m6.x) - m6.steps[end]; xs6; maximum(m6.x) + m6.steps[end]]   # the far-end (u = 0) lines too
ys6 = [minimum(m6.y) - m6.steps[end]; ys6]
function gridpanel(xl, yl, ttl)
    p = plot(xlims = xl, ylims = yl, aspect_ratio = :equal, framestyle = :box, legend = false, title = ttl,
             titlefontsize = 9, xlabel = "x", ylabel = "y", grid = false)
    xv = filter(x -> xl[1] <= x <= xl[2], xs6); yv = filter(y -> yl[1] <= y <= yl[2], ys6)
    for x in xv; plot!(p, [x, x], [max(yl[1], ys6[1]), min(yl[2], 1.0)], color = "#9a9a9a", lw = 0.4); end
    for y in yv; plot!(p, [max(xl[1], xs6[1]), min(xl[2], xs6[end])], [y, y], color = "#9a9a9a", lw = 0.4); end
    plot!(p, [0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color = "#D55E00", lw = 1.5)            # the unit square (old walls)
    scatter!(p, [hl[1] for hl in heaters], fill(1.0, 4), color = "#222222", ms = 3, msw = 0)   # heater centres
    p
end
gA = gridpanel((-40, 41), (-40, 3), "whole domain (k = 6): the unit square is the red box")
gB = gridpanel((-3.5, 4.5), (-3.5, 1.3), "zoom: the first steps 0.045, 0.16, 0.59, 2.1 beyond each wall")
gC = plot(yscale = :log10, xlabel = "step j beyond the wall", ylabel = "step size h_j", framestyle = :box,
          title = "step sizes (interior h = 1/80)", titlefontsize = 9, legend = :bottomright, legendfontsize = 7)
for (name, lab) in ((:k4, "k = 4"), (:k6, "k = 6"), (:k12, "k = 12"), (:ref, "reference, ratio 1.1"))
    s = models[name].steps
    plot!(gC, 1:length(s), s, color = COL[name], marker = name == :ref ? :none : :circle, ms = 3, msw = 0, lw = 1.5,
          label = @sprintf("%s: %d steps, reach %.0f", lab, length(s), sum(s)))
end
hline!(gC, [0.05 / OB_R], color = "#9a9a9a", ls = :dot, label = "interior h")
savefig(plot(gA, gB, gC, layout = (1, 3), size = (1500, 470), left_margin = 4Plots.mm, bottom_margin = 5Plots.mm),
        joinpath(@__DIR__, "open_boundary_grid.png"))

# ---- 2. the fields ----------------------------------------------------------------------------
# log₁₀|u| on the tensor grid of a model (NaN where the model has no unknown)
function field(m, u)
    xs, ys = sort(unique(m.x)), sort(unique(m.y))
    Z = fill(NaN, length(ys), length(xs))
    for p in eachindex(m.x)
        Z[searchsortedfirst(ys, m.y[p]), searchsortedfirst(xs, m.x[p])] = log10(abs(u[p]))
    end
    return xs, ys, Z
end
ℓ, l = 1, 1                                   # ω = 1, heater 1
win = ((-1.5, 2.5), (-1.5, 1.0))
umax = maximum(abs, sols[:ref][ℓ].U[:, l])
clim = (log10(umax) - 4, log10(umax))
fpanels = map([(:bounded, "bounded: Robin walls"), (:k6, "open, k = 6 geometric steps"), (:ref, "reference open domain")]) do (name, ttl)
    xs, ys, Z = field(models[name], sols[name][ℓ].U[:, l])
    p = heatmap(xs, ys, Z, xlims = win[1], ylims = win[2], clims = clim, aspect_ratio = :equal, framestyle = :box,
                c = cgrad(["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"]), colorbar = true,
                colorbar_title = "log₁₀|u|", title = ttl, titlefontsize = 10, xlabel = "x", ylabel = "y")
    plot!(p, [0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color = "#D55E00", lw = 1.2, label = "")
    scatter!(p, [heaters[l][1]], [1.0], color = "#D55E00", marker = :utriangle, ms = 6, msw = 0, label = "")
    p
end
savefig(plot(fpanels..., layout = (1, 3), size = (1500, 430), left_margin = 4Plots.mm, bottom_margin = 5Plots.mm,
             plot_title = "Temperature amplitude of heater 1 (x = 0.2) at ω = 1, true conductivities (red box: the old walls)",
             plot_titlefontsize = 11), joinpath(@__DIR__, "open_boundary_fields.png"))

# ---- 3. the profiles and the data ---------------------------------------------------------------
function cut(m, u; along)                    # |u| on the top surface y = 1 (along = :x) or on x = 0.5 (along = :y)
    sel = along == :x ? findall(abs.(m.y .- 1) .< 1e-9) : findall(abs.(m.x .- 0.5) .< 1e-9)
    c = along == :x ? m.x[sel] : m.y[sel]
    o = sortperm(c)
    return c[o], abs.(u[sel][o])
end
function profpanel(ℓ, along, xl, ttl)
    p = plot(yscale = :log10, xlims = xl, framestyle = :box, title = ttl, titlefontsize = 9, legendfontsize = 7,
             xlabel = along == :x ? "x on the top surface y = 1" : "y on the line x = 0.5", ylabel = "|u| of heater 1",
             legend = along == :x ? :bottomright : :topleft)
    vspan!(p, along == :x ? [xl[1], 0] : [xl[1], 0], color = "#eeeeee", label = "beyond the old wall")
    for (name, lab, mk) in ((:ref, "reference open domain", :none), (:k6, "k = 6 (its nodes)", :circle), (:bounded, "bounded", :none))
        c, a = cut(models[name], sols[name][ℓ].U[:, 1]; along)
        keep = xl[1] .<= c .<= xl[2]
        plot!(p, c[keep], a[keep], color = COL[name], lw = name == :ref ? 1.2 : 2, marker = mk, ms = 3.5, msw = 0, label = lab)
    end
    p
end
σ = [OB_EPS * maximum(abs, sol.F) for sol in sols[:ref]]
pD = plot(xscale = :log10, yscale = :log10, framestyle = :box, xlabel = "frequency ω", ylabel = "‖F − F_ref‖₂ / σ_ℓ",
          title = "data difference from the reference open domain", titlefontsize = 9, legendfontsize = 7, legend = :bottomleft)
hline!(pD, [1.0], color = "#9a9a9a", ls = :dot, label = "noise level σ")
for (name, lab) in ((:bounded, "bounded"), (:k4, "k = 4"), (:k6, "k = 6"), (:k12, "k = 12"))
    d = [opnorm(sols[name][k].F - sols[:ref][k].F) / σ[k] for k in eachindex(ω)]
    plot!(pD, ω, d, color = COL[name], lw = 2, marker = :circle, ms = 3, msw = 0, label = lab)
end
savefig(plot(profpanel(1, :x, (-6, 1), "ω = 1: along the top surface, through the left wall"),
             profpanel(1, :y, (-6, 1), "ω = 1: down x = 0.5, through the bottom wall"),
             profpanel(5, :x, (-1.5, 1), "ω = 51.8: along the top surface, through the left wall"), pD,
             layout = (2, 2), size = (1300, 900), left_margin = 5Plots.mm, bottom_margin = 5Plots.mm),
        joinpath(@__DIR__, "open_boundary_profiles.png"))
println("saved open_boundary_grid.png, open_boundary_fields.png, open_boundary_profiles.png")
