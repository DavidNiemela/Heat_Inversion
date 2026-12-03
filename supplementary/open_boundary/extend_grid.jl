# =============================================================================
#  Does a longer geometric extension make η tighter at low frequency?
#
#  The open model of open_boundary.jl (FD version, u = 0 at the far ends) with k geometric steps
#  h_j = h e^{jπ/√k} beyond the left, right and bottom walls, for several k: a larger k gives
#  both more points and a much longer reach (k = 6: 38, k = 12: about 10³, k = 24: about 10⁵),
#  so the spectrum of the model extends further towards 0. For each k: the cross ROM around μ
#  (tol 1e-3, as in plot_summary.jl), and on SW_NTEST prior draws (seed 2, the first test points
#  of open_boundary.jl) the true error ‖F - F₁‖₂ and η per lock-in frequency s = iω, in σ_ℓ.
#
#  Run from this folder:   julia -t auto --project=../.. extend_grid.jl
#  Env: EG_KS (default "6,12,24"), EG_NTEST (default 30).
#  Output: results/extend_grid.jls and extend_grid.png in this folder.
# =============================================================================

include("open_boundary.jl")    # fd_model, λmin_est, OB_MU, OB_SP, OB_EPS (the study runs only when open_boundary.jl is the script)

const EG_KS    = parse.(Int, split(get(ENV, "EG_KS", "6,12,24"), ","))
const EG_NTEST = parse(Int, get(ENV, "EG_NTEST", "30"))
const EG_TOL   = 1e-3

rng = Xoshiro(2)
θtest = [OB_MU .+ OB_SP .* randn(rng, 3) for _ in 1:EG_NTEST]
θcross = [[OB_MU]; [OB_MU .+ δ .* (1:3 .== i) for i in 1:3 for δ in (-0.3, 0.3)]]
ω = imag.(svals)

res = map(EG_KS) do k
    t0 = time()
    m = fd_model(open = true, k = k)
    reach = sum(m.steps)
    σ = [OB_EPS * maximum(abs, sol.F) for sol in forward_data(m.L, m.W, m.op(c_true))]
    Ftest = [[sol.F for sol in forward_data(m.L, m.W, m.op(exp.(θ) .- 1))] for θ in θtest]
    R = build_rom(m, m.L, θcross; tol = EG_TOL)
    err, η = zeros(EG_NTEST, length(svals)), zeros(EG_NTEST, length(svals))
    for t in eachindex(θtest)
        e = rom_estimate(R, θtest[t])
        err[t, :] = [opnorm(Ftest[t][ℓ] - e.F1[ℓ]) for ℓ in eachindex(svals)] ./ σ
        η[t, :] = e.η ./ σ
    end
    λmin = λmin_est(m)
    @printf("k = %2d: reach %.3g, largest step %.3g, N = %d, n = %d, λ_min ≈ %.2g  (%.0f s)\n",
            k, reach, maximum(m.steps), m.N, size(R.U, 2), λmin, time() - t0)
    (; k, reach, steps = m.steps, N = m.N, n = size(R.U, 2), λmin, σ, F1 = Ftest[1], err, η)
end

# do the data see the longer extension? relative change of F at the first test point against the first k
println("\nRelative change of the data at the first test point, ‖F_k - F_$(EG_KS[1])‖ / ‖F_$(EG_KS[1])‖, per frequency:")
for r in res[2:end]
    @printf("  k = %2d: %s\n", r.k, join([@sprintf("%.1e", opnorm(r.F1[ℓ] - res[1].F1[ℓ]) / opnorm(res[1].F1[ℓ])) for ℓ in eachindex(svals)], " "))
end

med(A) = vec(median(A, dims = 1))
println("\nMedian over $(EG_NTEST) prior draws, cross ROM tol $(EG_TOL): error/σ, η/σ and η/error per frequency")
@printf("  %-6s %s\n", "", join([@sprintf("%9s", @sprintf("ω=%.3g", w)) for w in ω], ""))
for r in res
    @printf("  k = %-2d err %s\n", r.k, join([@sprintf("%9.2e", v) for v in med(r.err)], ""))
    @printf("  %-6s η   %s\n", "", join([@sprintf("%9.2e", v) for v in med(r.η)], ""))
    @printf("  %-6s η/e %s\n", "", join([@sprintf("%9.2g", v) for v in med(r.η ./ r.err)], ""))
end

mkpath(joinpath(@__DIR__, "results"))
serialize(joinpath(@__DIR__, "results", "extend_grid.jls"), (; ks = EG_KS, tol = EG_TOL, θtest, res))

# figure: (a) error and η against ω, (b) effectivity, one colour per k (light to dark: longer extension)
cols = ["#8fb8de", "#3b7dbf", "#0b3d7a", "#041e42"]
pa = plot(; xscale = :log10, yscale = :log10, xlabel = "frequency ω", ylabel = "median over the test points, in σ_ℓ",
          title = "(a) ROM error (solid) and η (dashed)", titlelocation = :left, legend = :bottomleft, legendfontsize = 7)
pb = plot(; xscale = :log10, yscale = :log10, xlabel = "frequency ω", ylabel = "η / ‖F - F₁‖₂ (median)",
          title = "(b) effectivity", titlelocation = :left, legend = :topright, legendfontsize = 7)
hline!(pb, [1.0]; color = :gray, ls = :dot, label = "exact (η = error)")
for (i, r) in enumerate(res)
    c = cols[min(i, length(cols))]
    lab = @sprintf("k = %d, reach %.2g, n = %d", r.k, r.reach, r.n)
    plot!(pa, ω, med(r.err); color = c, lw = 2, marker = :circle, ms = 3, label = lab)
    plot!(pa, ω, med(r.η); color = c, lw = 2, ls = :dash, label = "")
    plot!(pb, ω, med(r.η ./ r.err); color = c, lw = 2, marker = :circle, ms = 3, label = lab)
end
plt = plot(pa, pb; layout = (1, 2), size = (1300, 480), margin = 5Plots.mm,
           plot_title = "Open model with a longer geometric extension: cross ROM tol $(EG_TOL), $(EG_NTEST) prior draws")
savefig(plt, joinpath(@__DIR__, "extend_grid.png"))
println("\nsaved extend_grid.png, results/extend_grid.jls")
