# =============================================================================
#  Can the width of a target be told apart from its conductivity? For one square
#  target with a known centre, the data misfit over a grid of widths w and
#  contrasts K = k/k0, against the data at (w, K) = (0.25, 5).
#
#  Run from this folder:
#      julia -t auto --project=../Project width_identifiability.jl               # report and plot
#      julia -t auto --project=../Project width_identifiability.jl --recompute   # recompute first
#  and --projection for the multiblock conditions by projection instead of SATs.
#  The numbers (a few minutes) are saved in results/width_identifiability.jls.
# =============================================================================
#
#  Same box, heaters, frequencies and SBP-SAT multiblock solver as sbp_vs_fv_2d.jl
#  (forward2d.jl), with SBP 4 and h ≤ 1/80, where the data error is about 1e-4.
#  The 3 × 3 blocks are cut at the target edges c ± w/2 with a fixed number of
#  intervals per block, so the grid stretches with w and the data depend smoothly
#  on w. Two centres: shallow (0.5, 0.65) and deep (0.5, 0.4).
#
#  Misfit: the relative data difference of the convergence tests,
#      ε(w, K) = max_s max_jl |F_jl(s; w, K) - d_jl(s)| / max_jl |d_jl(s)|.
#  Parameters with ε below the relative noise level cannot be told apart from the
#  truth by these data.
# =============================================================================

const MAKE_PLOTS = true   # set to false to skip loading Plots

using Dates: now
using LinearAlgebra
using Printf
using Serialization
using SparseArrays
include("forward2d.jl")              # k0, heaters, svals, multiblock, forward_data

MAKE_PLOTS && using Plots

const centres = [(0.5, 0.65), (0.5, 0.4)]          # shallow, deep
const w_true, K_true = 0.25, 5.0
const widths = collect(range(0.1, 0.35, length = 20))
const Ks = exp.(range(log(1.5), log(20.0), length = 20))
const acc = 4
const h_max = 1 / 80
const levels = (1e-3, 1e-2)                         # relative noise levels
const METHOD = "--projection" in ARGS ? :projection : :sat    # multiblock interfaces and walls
const NAME = "width_identifiability" * (METHOD == :projection ? "_projection" : "")
const RESULTS_FILE = joinpath(@__DIR__, "results", NAME * ".jls")
# saved with the numbers; a change here makes the next run recompute
const settings = (; METHOD, centres, w_true, K_true, widths, Ks, acc, h_max, k0, heaters, w_heater, svals, κ)

# the square target of width w centred at c: 3 × 3 blocks cut at its edges, with
# enough intervals per block for h ≤ h_max at every width in `widths`
function target_model(c, w)
    wmin, wmax = extrema(widths)
    nint(len) = ceil(Int, len / h_max)
    nx = nint.([c[1] - wmin / 2, wmax, 1 - c[1] - wmin / 2])
    ny = nint.([c[2] - wmin / 2, wmax, 1 - c[2] - wmin / 2])
    m = multiblock(acc, [0, c[1] - w / 2, c[1] + w / 2, 1], [0, c[2] - w / 2, c[2] + w / 2, 1], nx, ny;
                   method = METHOD)
    G_bg = sum(m.G[b] for b in CartesianIndices(m.G) if b != CartesianIndex(2, 2))
    return (; m.x, m.y, m.W, A = K -> k0 * (G_bg + K * m.G[2, 2]))
end

misfit(sol, d) = maximum(maximum(abs, a.F - b.F) / maximum(abs, b.F) for (a, b) in zip(sol, d))

function compute()
    map(centres) do c
        time = @elapsed begin
            mt = target_model(c, w_true)
            d = forward_data(mt.x, mt.y, mt.W, mt.A(K_true); direct = true)
            ε = zeros(length(widths), length(Ks))
            for (i, w) in enumerate(widths)
                m = target_model(c, w)
                for (j, K) in enumerate(Ks)
                    ε[i, j] = misfit(forward_data(m.x, m.y, m.W, m.A(K); direct = true), d)
                end
            end
        end
        (; c, ε, N = length(mt.x), time)
    end
end

function report(R)
    @printf("\nTrue width %.2f, k/k0 = %.1f; grid of %d widths in [%.2f, %.2f] and %d values of k/k0 in [%.1f, %.1f]\n",
            w_true, K_true, length(widths), extrema(widths)..., length(Ks), extrema(Ks)...)
    for r in R.results
        @printf("Centre (%.2f, %.2f): %d unknowns, %.0f s\n", r.c..., r.N, r.time)
        for lev in levels
            idx = findall(<(lev), r.ε)
            if isempty(idx)
                @printf("   ε < %.0e: no grid point\n", lev)
            else
                ws, ks = widths[first.(Tuple.(idx))], Ks[last.(Tuple.(idx))]
                @printf("   ε < %.0e: %3d grid points, width %.2f to %.2f, k/k0 %.1f to %.1f\n",
                        lev, length(idx), extrema(ws)..., extrema(ks)...)
            end
        end
    end
end

function plot_results(R)
    kticks = [1.5, 2, 3, 5, 10, 20]
    panels = map(R.results) do r
        p = heatmap(widths, log10.(Ks), log10.(permutedims(r.ε)); color = :viridis, clims = (-4, 0),
                    xlabel = "width w", ylabel = "k / k0", framestyle = :box,
                    yticks = (log10.(kticks), string.(kticks)), colorbar_title = "log10 ε",
                    title = @sprintf("centre (%.2f, %.2f): misfit ε", r.c...))
        contour!(p, widths, log10.(Ks), log10.(permutedims(r.ε)), levels = [log10(levels[1])],
                 color = :white, lw = 2, colorbar_entry = false)
        contour!(p, widths, log10.(Ks), log10.(permutedims(r.ε)), levels = [log10(levels[2])],
                 color = :white, lw = 2, ls = :dash, colorbar_entry = false)
        scatter!(p, [w_true], [log10(K_true)], color = :red, markershape = :star5, ms = 9, msw = 0,
                 label = "")
        p
    end
    # the set-up: both targets at the true width, and the heaters
    sq(c, w) = ([c[1] - w / 2, c[1] + w / 2, c[1] + w / 2, c[1] - w / 2, c[1] - w / 2],
                [c[2] - w / 2, c[2] - w / 2, c[2] + w / 2, c[2] + w / 2, c[2] - w / 2])
    g = plot(aspect_ratio = :equal, xlims = (0, 1), ylims = (0, 1), framestyle = :box, legend = false,
             xlabel = "x", ylabel = "y", title = "two separate cases, w = $w_true; heaters (red)")
    for (r, name, fc) in zip(R.results, ("shallow", "deep"), (:gray80, :gray60))
        plot!(g, sq(r.c, w_true)..., seriestype = :shape, fillcolor = fc, linecolor = :black,
              linestyle = :dash)
        annotate!(g, r.c..., text(name, 8))
    end
    scatter!(g, first.(heaters), last.(heaters), color = :red, ms = 5, msw = 0)
    fig = plot(g, panels..., layout = Plots.grid(1, 3, widths = [0.26, 0.37, 0.37]), size = (1750, 540),
               left_margin = 8Plots.mm, right_margin = 6Plots.mm, bottom_margin = 6Plots.mm,
               plot_title = "contours: ε = 1e-3 (solid), 1e-2 (dashed); truth: red star")
    savefig(fig, joinpath(@__DIR__, NAME * ".png"))
    println("\nSaved $NAME.png")
end

# -----------------------------------------------------------------------------
# Run: load the saved numbers if they match the settings, else compute and save
# -----------------------------------------------------------------------------
R = isfile(RESULTS_FILE) && !("--recompute" in ARGS) ? deserialize(RESULTS_FILE) : nothing
if R !== nothing && R.settings == settings
    println("Loaded the numbers from results/$(basename(RESULTS_FILE)) (computed $(R.computed)); ",
            "add --recompute to recompute them")
else
    println("Computing ...")
    R = (; settings, computed = string(now()), results = compute())
    mkpath(dirname(RESULTS_FILE))
    serialize(RESULTS_FILE, R)
    println("Saved the numbers to results/$(basename(RESULTS_FILE))")
end
report(R)
MAKE_PLOTS && plot_results(R)
