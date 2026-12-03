# =============================================================================
#  One summary figure of the open-boundary test (FD version), open_boundary_summary.png:
#    (a) the step sizes beyond the walls: h_j = h e^{jπ/√k} (k = 6, as suggested) against the
#        smoothly graded reference open domain (ratio 1.1, to about 200 beyond each wall)
#    (b) |u| of heater 1 along the top surface through the left wall at ω = 1, true
#        conductivities: bounded (Robin walls), k = 6, reference
#    (c) the effectivity η / ‖F - F₁‖₂ of the cross ROM (tol 1e-3, around μ) on the three domains:
#        median over 100 prior draws (seed 2) with the interquartile range
#
#  Run from this folder:   julia -t auto --project=../.. plot_summary.jl
#  The computed curves are cached in results/summary_data.jls (about 8 min to compute, mostly
#  the reference grid); OB_RECOMPUTE=1 recomputes them.
# =============================================================================

include("open_boundary.jl")    # the models (the study runs only when open_boundary.jl is the script)

function graded(ratio, L)      # outward steps h·ratio^j until they reach L beyond the wall
    h, s = 0.05 / OB_R, Float64[]
    while sum(s; init = 0.0) < L
        push!(s, h * ratio^(length(s) + 1))
    end
    return s
end

const COL = Dict(:bounded => "#D55E00", :k6 => "#0072B2", :ref => "#222222")
const LAB = Dict(:bounded => "bounded (Robin walls)", :k6 => "open, k = 6 geometric steps", :ref => "open reference (graded, ratio 1.1)")
const TOL = 1e-3
θt = log.(1 .+ c_true)
ω = imag.(svals)
names = (:bounded, :k6, :ref)
cache = joinpath(@__DIR__, "results", "summary_data.jls")

# per model: the steps beyond the walls, |u| of heater 1 on the top surface at ω = 1, and the
# effectivity of the cross ROM on 100 prior draws
function compute()
    models = Dict(:bounded => fd_model(open = false), :k6 => fd_model(open = true, k = 6),
                  :ref => fd_model(open = true, steps = graded(1.1, 200.0)))
    rng = Xoshiro(2)
    θtest = [OB_MU .+ OB_SP .* randn(rng, 3) for _ in 1:100]
    θcross = [[OB_MU]; [OB_MU .+ δ .* (1:3 .== i) for i in 1:3 for δ in (-0.3, 0.3)]]
    D = Dict{Symbol, Any}()
    for name in names
        m = models[name]
        t = @elapsed begin
            U = forward_data(m.L, m.W, m.op(exp.(θt) .- 1))[1].U[:, 1]
            sel = findall(abs.(m.y .- 1) .< 1e-9)
            o = sel[sortperm(m.x[sel])]
            R = build_rom(m, m.L, θcross; tol = TOL)
            E = zeros(length(θtest), length(ω))
            for (j, θ) in enumerate(θtest)
                F = [sol.F for sol in forward_data(m.L, m.W, m.op(exp.(θ) .- 1))]
                e = rom_estimate(R, θ)
                E[j, :] = [e.η[ℓ] / opnorm(F[ℓ] - e.F1[ℓ]) for ℓ in eachindex(ω)]
            end
        end
        D[name] = (; steps = m.steps, px = m.x[o], pu = abs.(U[o]), eff = E, n = size(R.U, 2), N = m.N)
        @printf("%-36s N = %5d, n = %3d, %4.0f s\n", LAB[name], m.N, size(R.U, 2), t)
    end
    mkpath(dirname(cache)); serialize(cache, D)
    return D
end
D = isfile(cache) && get(ENV, "OB_RECOMPUTE", "0") != "1" ? deserialize(cache) : compute()
for name in names
    @printf("%-36s n = %3d;  median η/err at ω = 1, 19.3, 1000: %.3g, %.3g, %.3g\n", LAB[name], D[name].n,
            median(D[name].eff[:, 1]), median(D[name].eff[:, 4]), median(D[name].eff[:, end]))
end

# (a) step sizes
pa = plot(yscale = :log10, xlabel = "step j beyond the wall", ylabel = "step size", framestyle = :box,
          title = "(a) grid beyond the walls", titlefontsize = 10, legend = :bottomright, legendfontsize = 7)
hline!(pa, [0.05 / OB_R], color = "#9a9a9a", ls = :dot, label = "interior step h = 1/80")
for name in (:k6, :ref)
    s = D[name].steps
    plot!(pa, 1:length(s), s, color = COL[name], lw = 2, marker = name == :k6 ? :circle : :none, ms = 4, msw = 0,
          label = name == :k6 ? @sprintf("h·exp(jπ/√6), j = 1…6: reach %.0f", sum(s)) :
                                @sprintf("reference h·1.1^j, %d steps: reach %.0f", length(s), sum(s)))
end

# (b) |u| along the top surface through the left wall, ω = 1, heater 1
pb = plot(yscale = :log10, xlims = (-4, 1), framestyle = :box, xlabel = "x on the top surface y = 1",
          ylabel = "|u| of heater 1 (x = 0.2)", title = "(b) temperature at ω = 1 through the left wall", titlefontsize = 10,
          legend = :bottomright, legendfontsize = 7)
vspan!(pb, [-4, 0], color = "#eeeeee", label = "beyond the old wall x = 0")
for name in (:ref, :k6, :bounded)
    keep = -4 .<= D[name].px .<= 1
    plot!(pb, D[name].px[keep], D[name].pu[keep], color = COL[name], lw = name == :ref ? 1.3 : 2,
          marker = name == :k6 ? :circle : :none, ms = 3.5, msw = 0, label = LAB[name])
end

# (c) effectivity of the cross ROM: median and interquartile range over the 100 draws
pc = plot(xscale = :log10, yscale = :log10, framestyle = :box, xlabel = "frequency ω", ylabel = "η / ‖F − F₁‖₂",
          title = @sprintf("(c) effectivity, cross ROM tol %.0e (100 prior draws)", TOL), titlefontsize = 10,
          legend = :topright, legendfontsize = 7, ylims = (0.5, 2e4))
hline!(pc, [1.0], color = "#9a9a9a", ls = :dot, label = "exact (η = error)")
for name in names
    E = D[name].eff
    q25, q50, q75 = ([quantile(E[:, ℓ], q) for ℓ in eachindex(ω)] for q in (0.25, 0.5, 0.75))
    plot!(pc, ω, q50, ribbon = (q50 .- q25, q75 .- q50), fillalpha = 0.15, color = COL[name], lw = 2, marker = :circle,
          ms = 3, msw = 0, label = "$(LAB[name]), n = $(D[name].n)")
end

savefig(plot(pa, pb, pc, layout = (1, 3), size = (1650, 540), left_margin = 8Plots.mm, bottom_margin = 10Plots.mm,
             plot_title = "Gauss–Radau error estimate with open boundaries: the walls removed, η still loose at low frequency",
             plot_titlefontsize = 11), joinpath(@__DIR__, "open_boundary_summary.png"))
println("saved open_boundary_summary.png")
