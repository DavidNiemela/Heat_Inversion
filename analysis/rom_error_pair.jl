# =============================================================================
#  The ROM error of every source–receiver pair along a fine line of test frequencies.
#
#  F_ij(s; c) = L_iᵀ (A(c) + s W)⁻¹ L_j is the temperature response at heater i (the receiver)
#  to heater j (the source); F is symmetric, F_ij = F_ji. The ROM is built from snapshots at
#  the 8 data (training) frequencies s_ℓ = iω_ℓ only; here, for each pair, the true error
#  |F_ij - F₁,ij| and its estimate |F̃₂,ij - F₁,ij| (the (i, j) entry of the Gauss–Radau
#  correction, ROM only; the report's η = ‖F̃₂ - F₁‖₂ is the same over the whole 4 × 4 block)
#  are evaluated on a fine log grid of test frequencies ω ∈ [0.3, 3000] plus the 8 ω_ℓ, i.e.
#  in between and beyond the training frequencies. ROMs: the cross ROM around μ (snapshots at
#  μ and μ ± 0.3 eᵢ) compressed with tol 1e-3 and uncompressed (tol 0). The figure is at the
#  true conductivities; the printed summary also covers μ (a training point) and prior draws.
#  Errors are in units of the noise level σ(ω) = ε max|F(iω; c_true)| (ε = 1e-3, σ_ℓ of
#  mcmc_inversion.jl at the data frequencies).
#
#  Models (env PAIR_MODEL): report (default) the report's closed box, SBP/LGL with Robin walls;
#  open: the open-domain model of supplementary/open_boundary/open_boundary.jl (SBP FD, PAIR_K geometric steps
#  beyond the left, right and bottom walls, u = 0 at their far ends; default 24 as in
#  supplementary/open_boundary/omega_sweep.jl).
#
#  Run from the repository root:   julia -t auto --project=. analysis/rom_error_pair.jl [--recompute]
#  The FOM data are kept in results/rom_error_pair[_open].jls and reused when the settings match.
#  Env: PAIR_MODEL (report or open), PAIR_K (open model: steps, default 24), PAIR_NTEST (prior
#  draws, default 20), PAIR_NOMEGA (test frequencies, default 49).
#  Output: rom_error_pairs[_open]_tol<tol>.png in this folder, one 4 × 4 grid of pairs per ROM
#  (row: receiver i, column: source j).
# =============================================================================

using LinearAlgebra, Printf, Random, Serialization, Statistics

const MODEL = Symbol(get(ENV, "PAIR_MODEL", "report"))   # :report (the box of the report) or :open
MODEL in (:report, :open) || error("PAIR_MODEL must be report or open")
if MODEL == :open
    include(joinpath(@__DIR__, "..", "supplementary", "open_boundary", "open_boundary.jl"))   # fd_model; includes forward2d.jl and rom.jl
else
    include(joinpath(@__DIR__, "..", "forward2d.jl"))
    include(joinpath(@__DIR__, "..", "rom.jl"))
end
using Plots

const NTEST = parse(Int, get(ENV, "PAIR_NTEST", "20"))
const NOMEGA = parse(Int, get(ENV, "PAIR_NOMEGA", "49"))
const KOPEN = parse(Int, get(ENV, "PAIR_K", "24"))      # open model: geometric steps (as omega_sweep.jl)
const TOLS = [1e-3, 0.0]
const ε = 1e-3
const μ = log.(1 .+ 0.9 .* c_true)                # prior mean
const σ_prior = fill(0.3, 3)

if MODEL == :open
    # David's open model: SBP FD (order 4, h = 1/80) in the unit box, KOPEN geometric steps beyond
    # the left, right and bottom walls with u = 0 at their far ends, Robin heat loss on the top
    const FOM = (model = :open, k = KOPEN)
    m = fd_model(open = true, k = KOPEN)
    L = m.L
    const MDESC = @sprintf("open domain (FD, %d geometric steps, reach %.2g, N = %d)", KOPEN, sum(m.steps), m.N)
    const TAG = "_open"
else
    const FOM = (acc = 4, r = 1, method = :projection, basis = :lgl, walls = :robin)
    m = targets_model(FOM.acc, FOM.r; method = FOM.method, basis = FOM.basis, walls = FOM.walls)
    L = surface_loads(m)
    const MDESC = @sprintf("closed box (SBP/LGL, Robin walls, N = %d)", size(L, 1))
    const TAG = ""
end
nL = size(L, 2)

ωℓ = imag.(svals)
ωs = sort(unique([exp10.(range(log10(0.3), log10(3000), length = NOMEGA)); ωℓ]))
idata = [findfirst(w -> isapprox(w, v; rtol = 1e-12), ωs) for v in ωℓ]   # the training frequencies in ωs

# test points: the truth, μ (a training point of the cross ROM) and prior draws (seed 2, as the
# test set of rom_tolerance.jl)
θ_true = log.(1 .+ c_true)
rng = Xoshiro(2)
θs = [[θ_true, μ]; [μ .+ σ_prior .* randn(rng, 3) for _ in 1:NTEST]]

# FOM data F(iω; θ) (all 4 × 4 entries) at every test point and frequency, threaded over ω
file = joinpath(@__DIR__, "..", "results", "rom_error_pair$(TAG).jls")
settings = (; FOM, a_heater, ωs, θs)
saved = isfile(file) && !("--recompute" in ARGS) ? deserialize(file) : nothing
if saved !== nothing && saved.settings == settings
    F = saved.F
    println("FOM data loaded from results/", basename(file))
else
    println("FOM data: $(length(θs)) points × $(length(ωs)) frequencies (N = $(size(L, 1))) ...")
    t0 = time()
    F = map(θs) do θ
        A = m.op(exp.(θ) .- 1)
        out = Vector{Matrix{ComplexF64}}(undef, length(ωs))
        Threads.@threads for k in eachindex(ωs)
            U, _ = solve_shifted(A, m.W, L, im * ωs[k])
            out[k] = transpose(L) * U
        end
        out
    end
    @printf("FOM solves: %.0f s\n", time() - t0)
    mkpath(dirname(file))
    serialize(file, (; settings, F))
end

θcross = [[μ]; [μ .+ δ .* (1:3 .== i) for i in 1:3 for δ in (-0.3, 0.3)]]
Z = rom_snapshots(m, L, θcross)                    # one set of snapshots for both tolerances
roms = [(tol = tol, R = build_rom(m, L, θcross; tol, Z)) for tol in TOLS]

# err[t, k, i, j] = |F_ij - F₁,ij| / σ and est[t, k, i, j] = |F̃₂,ij - F₁,ij| / σ at point t, frequency k
σ = [ε * maximum(abs, F[1][k]) for k in eachindex(ωs)]   # noise level at the truth
res = map(roms) do r
    err, est = (zeros(length(θs), length(ωs), nL, nL) for _ in 1:2)
    for (t, θ) in enumerate(θs)
        e = rom_estimate(r.R, θ; s = im .* ωs)
        for k in eachindex(ωs)
            err[t, k, :, :] = abs.(F[t][k] - e.F1[k]) ./ σ[k]
            est[t, k, :, :] = abs.(e.F2[k] - e.F1[k]) ./ σ[k]
        end
    end
    (; r.tol, n = size(r.R.U, 2), err, est)
end

println("\nestimate / true error per pair (i receiver, j source), over all frequencies:")
for o in res
    @printf("cross ROM, tol %g (n = %d)\n  %-5s %-36s %-30s %s\n", o.tol, o.n, "i j", "truth: median  min … max",
            "all $(length(θs)) points: min … max", "largest error / σ (truth)")
    for i in 1:nL, j in i:nL
        r1 = o.est[1, :, i, j] ./ o.err[1, :, i, j]
        ra = vec(o.est[:, :, i, j] ./ o.err[:, :, i, j])
        @printf("  %d %d   %8.2g  %8.2g … %-10.2g         %8.2g … %-10.2g        %.1e\n", i, j, median(r1),
                extrema(r1)..., extrema(ra)..., maximum(o.err[1, :, i, j]))
    end
end

# figure, one per ROM: a 4 × 4 grid of pairs at the true conductivities, the training
# frequencies as vertical lines and as markers on both curves
fl(v) = max.(v, 1e-16)                             # the log axis cannot show exact zeros
cerr, cest = "#2a78d6", "#d62a5b"
# one y-range for every panel of both figures
yl = (minimum(minimum(fl(o.err[1, :, :, :])) for o in res) / 5,
      max(2.0, maximum(maximum(o.est[1, :, :, :]) for o in res) * 5))
for o in res
    panels = map([(i, j) for i in 1:nL for j in 1:nL]) do (i, j)   # row-major: row i (receiver), column j (source)
        first = i == 1 && j == 1
        p = plot(; xscale = :log10, yscale = :log10, ylims = yl, xticks = [1, 10, 100, 1000],
                 title = "heater $j → heater $i", titlefontsize = 9, tickfontsize = 7, legendfontsize = 7,
                 xlabel = i == nL ? "test frequency ω" : "", ylabel = j == 1 ? "error / σ(ω)" : "",
                 legend = first ? :bottomleft : false, framestyle = :box, gridalpha = 0.12)
        vline!(p, ωℓ; color = "#5a5a5a", lw = 0.8, alpha = 0.35, label = "")
        hline!(p, [1.0]; color = :black, lw = 1, ls = :dash, label = "noise level")
        plot!(p, ωs, fl(o.est[1, :, i, j]); color = cest, lw = 1.8, label = "estimate (ROM only)")
        plot!(p, ωs, fl(o.err[1, :, i, j]); color = cerr, lw = 2.2, label = "true error (needs the FOM)")
        scatter!(p, ωℓ, fl(o.est[1, idata, i, j]); color = cest, ms = 3.5, msw = 0, label = "")
        scatter!(p, ωℓ, fl(o.err[1, idata, i, j]); color = cerr, ms = 3.5, msw = 0,
                 label = "at the 8 training frequencies")
        p
    end
    name = o.tol == 0 ? "uncompressed, n = $(o.n)" : "compressed with tol $(o.tol), n = $(o.n)"
    plt = plot(panels...; layout = (nL, nL), size = (1500, 1280), margin = 3Plots.mm, left_margin = 7Plots.mm,
               plot_title = "ROM error per heater pair, true conductivities: $MDESC\n" *
                            "cross ROM $name (vertical lines and dots: the training frequencies)", plot_titlefontsize = 12)
    out = joinpath(@__DIR__, "rom_error_pairs$(TAG)_tol$(o.tol == 0 ? "0" : @sprintf("%.0e", o.tol)).png")
    savefig(plt, out)
    println("saved ", basename(out))
end
