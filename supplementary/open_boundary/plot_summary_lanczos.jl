# =============================================================================
#  The summary figure of plot_summary.jl with the block Lanczos basis instead of the cross ROM,
#  and the errors of the two bases side by side: open_boundary_summary_lanczos.png
#    (a) the steps beyond the walls and (b) |u| through the left wall at ω = 1: as in
#        plot_summary.jl (from its cache results/summary_data.jls; run plot_summary.jl first)
#    (c) the effectivity η / ‖F - F₁‖₂ of the block Lanczos ROM (80 steps from the loads, n = 320,
#        built once at the prior mean μ, as lanczos_test.jl) on the three domains: median over
#        the 100 prior draws (seed 2) with the interquartile range
#    (d) the error ‖F - F₁‖₂ / σ_ℓ of that Lanczos ROM (solid) and of the cross ROM (tol 1e-3, the
#        rational basis of plot_summary.jl; dashed), median over the same draws
#  Away from μ the Lanczos basis is no longer a Krylov space of Ã(c), as for any ROM used over
#  the parameter range; lanczos_test.jl shows the setting of the theory, θ = μ.
#
#  Run from this folder:   julia -t auto --project=../.. plot_summary_lanczos.jl
#  The curves are cached in results/summary_lanczos_data.jls; OB_RECOMPUTE=1 recomputes them.
# =============================================================================

include("open_boundary.jl")    # the models (the study runs only when open_boundary.jl is the script)

function graded(ratio, L)      # outward steps h·ratio^j until they reach L beyond the wall
    h, s = 0.05 / OB_R, Float64[]
    while sum(s; init = 0.0) < L
        push!(s, h * ratio^(length(s) + 1))
    end
    return s
end

# block Lanczos from the loads at c, full reorthogonalisation (as in lanczos_test.jl)
function lanczos_Q(m, c, msteps)
    A, d = m.op(c), 1 ./ sqrt.(diag(m.W))
    Qb = Matrix(qr(d .* m.L).Q)
    Q = copy(Qb)
    for _ in 2:msteps
        Z = d .* (A * (d .* Qb))
        for _ in 1:2
            Z -= Q * (Q' * Z)
        end
        Qb = Matrix(qr(Z).Q)
        Q = [Q Qb]
    end
    return Q
end

const COL = Dict(:bounded => "#D55E00", :k6 => "#0072B2", :ref => "#222222")
const LAB = Dict(:bounded => "bounded (Robin walls)", :k6 => "open, k = 6 geometric steps", :ref => "open reference (graded, ratio 1.1)")
const LZM = [20, 80]                       # Lanczos steps evaluated (n = 80, 320); the figure uses 80
θt = log.(1 .+ c_true)
ω = imag.(svals)
names = (:bounded, :k6, :ref)
cache0 = joinpath(@__DIR__, "results", "summary_data.jls")
isfile(cache0) || error("run plot_summary.jl first (panels a and b come from its cache)")
D = deserialize(cache0)
cache = joinpath(@__DIR__, "results", "summary_lanczos_data.jls")

function compute()
    models = Dict(:bounded => fd_model(open = false), :k6 => fd_model(open = true, k = 6),
                  :ref => fd_model(open = true, steps = graded(1.1, 200.0)))
    rng = Xoshiro(2)
    θtest = [OB_MU .+ OB_SP .* randn(rng, 3) for _ in 1:100]
    θcross = [[OB_MU]; [OB_MU .+ δ .* (1:3 .== i) for i in 1:3 for δ in (-0.3, 0.3)]]
    out = Dict{Symbol, Any}()
    for name in names
        m = models[name]
        t = @elapsed begin
            BLAS.set_num_threads(1)                          # the FOM solves run on the Julia threads
            σ = [OB_EPS * maximum(abs, sol.F) for sol in forward_data(m.L, m.W, m.op(c_true))]
            Ftest = [[sol.F for sol in forward_data(m.L, m.W, m.op(exp.(θ) .- 1))] for θ in θtest]
            roms = Any[("cross, tol 1e-3", :cross, build_rom(m, m.L, θcross; tol = 1e-3))]
            BLAS.set_num_threads(min(8, Sys.CPU_THREADS))    # large QRs and eigendecompositions
            Qall = lanczos_Q(m, exp.(OB_MU) .- 1, maximum(LZM))
            for ms in LZM
                push!(roms, ("Lanczos, $ms steps", :lanczos, rom_matrices(m, m.L, (1 ./ sqrt.(diag(m.W))) .* Qall[:, 1:4ms])))
            end
            res = map(roms) do (lab, kind, R)
                err, η = zeros(length(θtest), length(ω)), zeros(length(θtest), length(ω))
                for (j, θ) in enumerate(θtest)
                    e = rom_estimate(R, θ)
                    err[j, :] = [opnorm(Ftest[j][ℓ] - e.F1[ℓ]) for ℓ in eachindex(ω)]
                    η[j, :] = e.η
                end
                (; lab, kind, n = size(R.U, 2), err, η)
            end
            BLAS.set_num_threads(1)
        end
        out[name] = (; σ, res)
        @printf("%-36s N = %5d, %4.0f s\n", LAB[name], m.N, t)
    end
    mkpath(dirname(cache)); serialize(cache, out)
    return out
end
L = isfile(cache) && get(ENV, "OB_RECOMPUTE", "0") != "1" ? deserialize(cache) : compute()

@printf("\nMedian over 100 prior draws (ROMs built at μ):\n  %-36s %-20s %4s   %-30s %s\n", "domain", "ROM", "n",
        "error/σ at ω = 1, 19.3, 1000", "η/error at ω = 1, 19.3, 1000")
for name in names, r in L[name].res
    σ = L[name].σ
    @printf("  %-36s %-20s %4d   %-30s %s\n", LAB[name], r.lab, r.n,
            join([@sprintf("%.2g", median(r.err[:, ℓ] ./ σ[ℓ])) for ℓ in (1, 4, 8)], "  "),
            join([@sprintf("%.2g", median(r.η[:, ℓ] ./ r.err[:, ℓ])) for ℓ in (1, 4, 8)], "  "))
end

# (a) step sizes, (b) temperature: as in plot_summary.jl
pa = plot(yscale = :log10, xlabel = "step j beyond the wall", ylabel = "step size", framestyle = :box,
          title = "(a) grid beyond the walls", titlefontsize = 10, legend = :bottomright, legendfontsize = 7)
hline!(pa, [0.05 / OB_R], color = "#9a9a9a", ls = :dot, label = "interior step h = 1/80")
for name in (:k6, :ref)
    s = D[name].steps
    plot!(pa, 1:length(s), s, color = COL[name], lw = 2, marker = name == :k6 ? :circle : :none, ms = 4, msw = 0,
          label = name == :k6 ? @sprintf("h·exp(jπ/√6), j = 1…6: reach %.0f", sum(s)) :
                                @sprintf("reference h·1.1^j, %d steps: reach %.0f", length(s), sum(s)))
end
pb = plot(yscale = :log10, xlims = (-4, 1), framestyle = :box, xlabel = "x on the top surface y = 1",
          ylabel = "|u| of heater 1 (x = 0.2)", title = "(b) temperature at ω = 1 through the left wall", titlefontsize = 10,
          legend = :bottomright, legendfontsize = 7)
vspan!(pb, [-4, 0], color = "#eeeeee", label = "beyond the old wall x = 0")
for name in (:ref, :k6, :bounded)
    keep = -4 .<= D[name].px .<= 1
    plot!(pb, D[name].px[keep], D[name].pu[keep], color = COL[name], lw = name == :ref ? 1.3 : 2,
          marker = name == :k6 ? :circle : :none, ms = 3.5, msw = 0, label = LAB[name])
end

# (c) effectivity of the Lanczos ROM (80 steps)
pc = plot(xscale = :log10, yscale = :log10, framestyle = :box, xlabel = "frequency ω", ylabel = "η / ‖F − F₁‖₂",
          title = "(c) effectivity, block Lanczos ROM, 80 steps (100 prior draws)", titlefontsize = 10,
          legend = :topright, legendfontsize = 7, ylims = (0.5, 2e4))
hline!(pc, [1.0], color = "#9a9a9a", ls = :dot, label = "exact (η = error)")
for name in names
    r = L[name].res[findfirst(r -> r.lab == "Lanczos, 80 steps", L[name].res)]
    E = r.η ./ r.err
    q25, q50, q75 = ([quantile(E[:, ℓ], q) for ℓ in eachindex(ω)] for q in (0.25, 0.5, 0.75))
    plot!(pc, ω, q50, ribbon = (q50 .- q25, q75 .- q50), fillalpha = 0.15, color = COL[name], lw = 2, marker = :circle,
          ms = 3, msw = 0, label = "$(LAB[name]), n = $(r.n)")
end

# (d) errors: Lanczos (solid) against the cross ROM (dashed)
pd = plot(xscale = :log10, yscale = :log10, framestyle = :box, xlabel = "frequency ω", ylabel = "‖F − F₁‖₂ / σ_ℓ",
          title = "(d) error: Lanczos, 80 steps (solid) against cross ROM, tol 1e-3 (dashed)", titlefontsize = 10,
          legend = :topright, legendfontsize = 7)
hline!(pd, [1.0], color = "#9a9a9a", ls = :dot, label = "noise level σ")
for name in names
    σ = L[name].σ
    for (lab, ls) in (("Lanczos, 80 steps", :solid), ("cross, tol 1e-3", :dash))
        r = L[name].res[findfirst(r -> r.lab == lab, L[name].res)]
        plot!(pd, ω, [median(r.err[:, ℓ] ./ σ[ℓ]) for ℓ in eachindex(ω)], color = COL[name], lw = 2, ls = ls,
              marker = :circle, ms = 3, msw = 0,
              label = "$(Dict(:bounded => "bounded", :k6 => "open k = 6", :ref => "open ref.")[name]): $(lab == "cross, tol 1e-3" ? "cross" : "Lanczos"), n = $(r.n)")
    end
end

savefig(plot(pa, pb, pc, pd, layout = (2, 2), size = (1500, 1050), left_margin = 8Plots.mm, bottom_margin = 8Plots.mm,
             plot_title = "Open boundaries with the block Lanczos basis (built at the prior mean, evaluated at 100 prior draws)",
             plot_titlefontsize = 11), joinpath(@__DIR__, "open_boundary_summary_lanczos.png"))
println("\nsaved open_boundary_summary_lanczos.png")
