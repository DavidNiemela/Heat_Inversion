# =============================================================================
#  Report Sections 4.2–4.3: accuracy and cost of the non-greedy ROM against its size.
#
#  1a  ROMs from snapshots at fixed training points around the prior mean μ (build_rom),
#      compressed by a pivoted QR with tolerance tol (a smaller tol keeps more snapshots).
#      For each tol: the basis size n and the data error ‖F(s_ℓ) - F₁(s_ℓ)‖₂ / σ_ℓ on a
#      test set of prior draws (mean and worst over the test set of the largest over ℓ),
#      the relative error ‖F - F₁‖/‖F‖, and η for reference. Two training sets: the
#      7-point cross μ ± 0.3 eᵢ (as in exploratory/rom_effectivity.jl) and the 27-point grid
#      μ + 0.3 {-1, 0, 1}³.
#  1b  wall-clock cost: one FOM evaluation (8 frequencies, 4 loads), one ROM evaluation
#      (F₁ only, as in L1; F₁ and η, as in L2), and the offline work (snapshot solves +
#      compression), with the speed-up t_FOM / t_ROM and the break-even number of
#      evaluations offline / (t_FOM - t_ROM). Greedy ROMs (τ = 0.6, 0.1) for reference.
#  1a' behaviour of η: the effectivity η / ‖F - F₁‖ per frequency (median over the test set)
#      against n (along the greedy, recorded at every step, and along the tol sweep) and
#      against the frequency ω; η and the true error against ω (rom_tolerance_eta.png).
#  Errors are in units of the noise level σ_ℓ = ε max|F_true(s_ℓ)| of mcmc_inversion.jl.
#
#  Run from this folder, on an otherwise idle machine (the timings):
#      julia -t auto --project=. rom_tolerance.jl [--recompute]
#  Results in results/rom_tolerance.jls, the figure in rom_tolerance.png.
# =============================================================================

using LinearAlgebra, Printf, Random, Serialization, Statistics
using Dates: now
include("forward2d.jl")   # model, heaters, svals, forward_data, solve_shifted
include("rom.jl")         # rom_snapshots, build_rom, greedy_rom, rom_data, rom_estimate
using Plots

# ---- setup, as in exploratory/rom_effectivity.jl ------------------------------------------------
const FOM = (acc = 4, r = 1, method = :projection, basis = :lgl, walls = :robin)
m = targets_model(FOM.acc, FOM.r; method = FOM.method, basis = FOM.basis, walls = FOM.walls)
L = surface_loads(m)
truth_file = joinpath(@__DIR__, "results", "truth_sharp_robin_top.jls")
isfile(truth_file) || error("run fom_inversion.jl first, it writes the truth data to $truth_file")
truth = deserialize(truth_file)
const ε = 1e-3
σ_noise = [ε * maximum(abs, F) for F in truth.F]  # σ_ℓ
const μ = log.(1 .+ 0.9 .* c_true)                # prior mean
const σ_prior = fill(0.3, 3)

# ---- the experiment -----------------------------------------------------------------
const TOLS = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 1e-6, 0.0]
const TRAIN = [(name = "cross (7 points)", θs = [[μ]; [μ .+ δ .* (1:3 .== i) for i in 1:3 for δ in (-0.3, 0.3)]]),
               (name = "grid (27 points)", θs = vec([μ .+ 0.3 .* [a, b, c] for a in -1:1, b in -1:1, c in -1:1]))]
const TAUS = [0.6, 0.1]                           # greedy ROMs, for reference
const N_TRAIN, XI_SEED = 1000, 1                  # greedy's Ξ, as in mcmc_inversion.jl
const N_TEST, TEST_SEED = 100, 2                  # test set: prior draws, as in exploratory/rom_effectivity.jl

fom(θ) = [sol.F for sol in forward_data(L, m.W, m.op(exp.(θ) .- 1))]           # frequencies threaded
fom_serial(θ) = [transpose(L) * solve_shifted(m.op(exp.(θ) .- 1), m.W, L, s)[1] for s in svals]

# mean wall-clock time of one call f(θ) over θs, after a warm-up call
function time_per_eval(f, θs)
    f(θs[1])
    return (@elapsed for θ in θs
        f(θ)
    end) / length(θs)
end

function compute()
    rng = Xoshiro(TEST_SEED)
    θs = [μ .+ σ_prior .* randn(rng, 3) for _ in 1:N_TEST]
    println("FOM data at the $N_TEST test points ...")
    fom(θs[1])
    t_fom = @elapsed (F = [fom(θ) for θ in θs])
    t_fom /= N_TEST
    t_fom_serial = time_per_eval(fom_serial, θs[1:10])

    function evaluate(R)
        est = [rom_estimate(R, θ) for θ in θs]
        K, ℓs = 1:N_TEST, eachindex(svals)
        err = [opnorm(F[k][ℓ] - est[k].F1[ℓ]) / σ_noise[ℓ] for k in K, ℓ in ℓs]
        rel = [opnorm(F[k][ℓ] - est[k].F1[ℓ]) / opnorm(F[k][ℓ]) for k in K, ℓ in ℓs]
        η = [est[k].η[ℓ] / σ_noise[ℓ] for k in K, ℓ in ℓs]
        # ROM timings with one BLAS thread: for n ≳ 100 a threaded BLAS spends more time
        # starting threads than solving the small n × n systems
        # (for the large uncompressed ROMs, n > 300, threaded BLAS pays off: keep it, and time on 5 points)
        n = size(R.U, 2)
        nb = BLAS.get_num_threads(); BLAS.set_num_threads(n > 300 ? nb : 1)
        θt = n > 300 ? θs[1:5] : θs
        t_L1 = time_per_eval(θ -> [rom_data(R, θ, s)[1] for s in svals], θt)
        t_L2 = time_per_eval(θ -> rom_estimate(R, θ), θt)
        BLAS.set_num_threads(nb)
        return (; n = size(R.U, 2), err, rel, η, t_L1, t_L2)
    end
    # effectivity η/err at every greedy step (callback of greedy_rom), per frequency over the test set
    t_cb = Ref(0.0)
    function effectivity(R)
        t = @elapsed begin
            est = [rom_estimate(R, θ) for θ in θs]
            ratio = [est[k].η[ℓ] / opnorm(F[k][ℓ] - est[k].F1[ℓ]) for k in 1:N_TEST, ℓ in eachindex(svals)]
            err = [opnorm(F[k][ℓ] - est[k].F1[ℓ]) / σ_noise[ℓ] for k in 1:N_TEST, ℓ in eachindex(svals)]
            η = [est[k].η[ℓ] / σ_noise[ℓ] for k in 1:N_TEST, ℓ in eachindex(svals)]
        end
        t_cb[] += t
        return (; n = size(R.U, 2), err, η, ratio)
    end

    build_rom(m, L, TRAIN[1].θs[1:1]; tol = 1e-2)    # warm-up (compilation)
    nongreedy = map(TRAIN) do tr
        println("Snapshots at the $(tr.name) ...")
        t_snap = @elapsed (Z = rom_snapshots(m, L, tr.θs))
        roms = map(TOLS) do tol
            t_c = @elapsed (R = build_rom(m, L, tr.θs; tol, Z))
            (; tol, t_off = t_snap + t_c, t_compress = t_c, evaluate(R)...)
        end
        (; tr.name, npts = length(tr.θs), t_snap, roms)
    end
    greedy = map(TAUS) do τ
        println("Greedy ROM, τ = $τ ...")
        rngΞ = Xoshiro(XI_SEED)
        Ξ = [[μ .+ σ_prior .* randn(rngΞ, 3) for _ in 1:N_TRAIN];
             vec([μ .+ 3.5 .* σ_prior .* [a, b, c] for a in (-1, 1), b in (-1, 1), c in (-1, 1)])]
        # the smallest τ records the effectivity at every step (the larger τ are prefixes of
        # the same sequence); the callback's time is not part of the offline cost
        cb = τ == minimum(TAUS) ? effectivity : nothing
        t_cb[] = 0.0
        t = @elapsed ((R, hist) = greedy_rom(m, L, Ξ, τ .* σ_noise; verbose = false, callback = cb))
        (; τ, t_off = t - t_cb[], solves = length(hist) - 1, hist = cb === nothing ? nothing : [e.info for e in hist],
         evaluate(R)...)
    end
    return (; θs, t_fom, t_fom_serial, nthreads = Threads.nthreads(), nongreedy, greedy)
end

# per ROM: over the test set, the largest error over the frequencies
worst_ℓ(A) = vec(maximum(A, dims = 2))

function report(R)
    @printf("FOM evaluation (8 frequencies × 4 loads, N = %d): %.3f s with %d threads (frequencies in parallel), %.3f s serial\n",
            size(m.W, 1), R.t_fom, R.nthreads, R.t_fom_serial)
    @printf("Test set: %d prior draws (seed %d). err, η: ‖·‖₂/σ_ℓ, largest over ℓ; mean and worst over the test set.\n",
            N_TEST, TEST_SEED)
    println("speed-up and break-even against the threaded FOM evaluation; ROM times are serial.")
    hdr() = @printf("  %-8s %5s %10s %10s %10s %10s %10s %10s %10s %9s %11s\n", "", "n", "mean err", "max err", "mean η",
                    "mean rel", "L1 (ms)", "L2 (ms)", "offline s", "speed-up", "break-even")
    row(lab, r) = @printf("  %-8s %5d %10.2e %10.2e %10.2e %10.2e %10.3f %10.3f %10.1f %9.0f %11.0f\n", lab, r.n,
                          mean(worst_ℓ(r.err)), maximum(r.err), mean(worst_ℓ(r.η)), mean(r.rel), 1e3 * r.t_L1, 1e3 * r.t_L2,
                          r.t_off, R.t_fom / r.t_L1, r.t_off / (R.t_fom - r.t_L1))
    for g in R.nongreedy
        @printf("\n%s: snapshot solves %d FOM evaluations, %.1f s\n", g.name, g.npts, g.t_snap)
        hdr()
        for r in g.roms
            row(@sprintf("%.0e", r.tol), r)
        end
    end
    println("\ngreedy (Ξ: 1000 prior draws + 8 corners)")
    hdr()
    for r in R.greedy
        row(@sprintf("τ=%.1f", r.τ), r)
        @printf("           (%d single-frequency FOM solves)\n", r.solves)
    end

    # effectivity of η, per frequency: median over the test set of η / ‖F - F₁‖
    println("\nEffectivity η/‖F - F₁‖ (median over the test set) per frequency, ω = ", join([@sprintf("%.3g", imag(s)) for s in svals], ", "))
    eff(r) = join([@sprintf("%9.1f", median(r.η[:, ℓ] ./ r.err[:, ℓ])) for ℓ in eachindex(svals)], " ")
    for g in R.nongreedy
        println("  ", g.name)
        for r in g.roms
            @printf("    tol %-6.0e n = %4d  %s\n", r.tol, r.n, eff(r))
        end
    end
    println("  greedy")
    for r in R.greedy
        @printf("    τ = %-5.1f n = %4d  %s\n", r.τ, r.n, eff(r))
    end
end

# η against the basis size n and against the frequency ω
function plot_eta(R)
    ramp = cgrad(["#9ec5f0", "#08306b"])
    ω = imag.(svals); nℓ = length(svals)
    fcol(ℓ) = ramp[(ℓ - 1) / (nℓ - 1)]
    med(A) = vec(median(A, dims = 1))
    flab(ℓ) = @sprintf("ω = %.3g", ω[ℓ])
    common = (yscale = :log10, framestyle = :box, gridalpha = 0.15, titlefontsize = 10, legendfontsize = 7)

    gh = R.greedy[findfirst(r -> r.hist !== nothing, R.greedy)].hist
    pa = plot(; xlabel = "basis size n", ylabel = "η / ‖F - F₁‖ (median over test set)", legend = :topleft,
              title = "(a) effectivity along the greedy (τ = $(minimum(TAUS)))", common...)
    for ℓ in 1:nℓ
        plot!(pa, [e.n for e in gh], [median(e.ratio[:, ℓ]) for e in gh], color = fcol(ℓ), lw = 2, label = flab(ℓ))
    end
    hline!(pa, [1.0], color = :black, lw = 1, ls = :dot, label = "η = error")

    cr = R.nongreedy[1]
    pb = plot(; xlabel = "basis size n", ylabel = "η / ‖F - F₁‖ (median over test set)", legend = false,
              title = "(b) effectivity, non-greedy $(cr.name), tol 1e-1 … 0", common...)
    for ℓ in 1:nℓ
        plot!(pb, [r.n for r in cr.roms], [median(r.η[:, ℓ] ./ r.err[:, ℓ]) for r in cr.roms], color = fcol(ℓ), lw = 2,
              marker = :circle, ms = 3, msw = 0)
    end
    hline!(pb, [1.0], color = :black, lw = 1, ls = :dot)
    xlims!(pb, (0, maximum(r.n for r in cr.roms if r.tol > 0) * 1.05))   # tol = 0 (n in the hundreds) off the axis

    # selected ROMs against ω: η (dashed) and the true error (solid), and their ratio
    sel = Any[(r, "cross, tol $(r.tol), n = $(r.n)") for r in cr.roms if r.tol in (1e-1, 1e-3, 1e-5)]   # Any: greedy rows differ
    append!(sel, [(r, "greedy, τ = $(r.τ), n = $(r.n)") for r in R.greedy])
    scol = cgrad(["#f2b591", "#7a2e0b"])
    sc(k) = scol[(k - 1) / max(1, length(sel) - 1)]
    pc = plot(; xscale = :log10, xlabel = "frequency ω", ylabel = "η / ‖F - F₁‖ (median over test set)", legend = :topright,
              title = "(c) effectivity against frequency", common...)
    pd = plot(; xscale = :log10, xlabel = "frequency ω", ylabel = "median over test set, in σ_ℓ", legend = :bottomleft,
              title = "(d) η (dashed) and true error ‖F - F₁‖ (solid) against frequency", common...)
    for (k, (r, lab)) in enumerate(sel)
        plot!(pc, ω, [median(r.η[:, ℓ] ./ r.err[:, ℓ]) for ℓ in 1:nℓ], color = sc(k), lw = 2, marker = :circle, ms = 3, msw = 0,
              label = lab)
        plot!(pd, ω, med(r.err), color = sc(k), lw = 2, label = lab)
        plot!(pd, ω, med(r.η), color = sc(k), lw = 2, ls = :dash, label = "")
    end
    hline!(pc, [1.0], color = :black, lw = 1, ls = :dot, label = "")
    hline!(pd, [1.0], color = "#8a8984", lw = 1, ls = :dot, label = "noise level σ")
    fig = plot(pa, pb, pc, pd, layout = (2, 2), size = (1400, 1000), left_margin = 6Plots.mm, bottom_margin = 5Plots.mm)
    savefig(fig, joinpath(@__DIR__, "rom_tolerance_eta.png"))
    println("Saved rom_tolerance_eta.png")
end

function plot_tolerance(R)
    cols = ["#2a78d6", "#eb6834"]
    gcol = "#5b2a86"
    p1 = plot(xscale = :log10, yscale = :log10, xflip = true, xlabel = "compression tolerance tol",
              ylabel = "data error / σ (largest over ℓ)", framestyle = :box, gridalpha = 0.15, legend = :topright,
              title = "(a) error against tol", titlefontsize = 10)
    p2 = plot(yscale = :log10, xlabel = "basis size n", ylabel = "data error / σ (largest over ℓ)", framestyle = :box,
              gridalpha = 0.15, legend = :topright, title = "(b) error against n", titlefontsize = 10)
    p3 = plot(yscale = :log10, xlabel = "basis size n", ylabel = "wall-clock time per evaluation (ms)", framestyle = :box,
              gridalpha = 0.15, legend = :right, title = "(c) cost of one evaluation", titlefontsize = 10)
    for p in (p1, p2)
        hline!(p, [1.0], color = "#8a8984", linewidth = 1, linestyle = :dot, label = "noise level σ")
    end
    for (g, col) in zip(R.nongreedy, cols)
        rs = [r for r in g.roms if r.tol > 0]                     # tol = 0 has no place on a log axis
        tol, n = [r.tol for r in rs], [r.n for r in rs]
        mE, xE = [mean(worst_ℓ(r.err)) for r in rs], [maximum(r.err) for r in rs]
        mη = [mean(worst_ℓ(r.η)) for r in rs]
        plot!(p1, tol, mE, color = col, lw = 2, marker = :circle, ms = 4, msw = 0, label = g.name * ", mean")
        plot!(p1, tol, xE, color = col, lw = 1.5, ls = :dash, label = g.name * ", worst")
        nall = [r.n for r in g.roms]
        plot!(p2, nall, [mean(worst_ℓ(r.err)) for r in g.roms], color = col, lw = 2, marker = :circle, ms = 4, msw = 0,
              label = g.name * ", mean")
        plot!(p2, nall, [maximum(r.err) for r in g.roms], color = col, lw = 1.5, ls = :dash, label = g.name * ", worst")
        plot!(p2, nall, [mean(worst_ℓ(r.η)) for r in g.roms], color = col, lw = 1, ls = :dot, label = g.name * ", mean η")
        plot!(p3, nall, 1e3 .* [r.t_L1 for r in g.roms], color = col, lw = 2, marker = :circle, ms = 4, msw = 0,
              label = g.name * ", F₁ (L1)")
        plot!(p3, nall, 1e3 .* [r.t_L2 for r in g.roms], color = col, lw = 1.5, ls = :dash, label = g.name * ", F₁ and η (L2)")
    end
    scatter!(p2, [r.n for r in R.greedy], [mean(worst_ℓ(r.err)) for r in R.greedy], color = gcol, marker = :star5, ms = 8,
             msw = 0, label = "greedy τ = " * join([string(r.τ) for r in R.greedy], ", ") * ", mean")
    scatter!(p3, [r.n for r in R.greedy], 1e3 .* [r.t_L1 for r in R.greedy], color = gcol, marker = :star5, ms = 8, msw = 0,
             label = "greedy, F₁")
    hline!(p3, [1e3 * R.t_fom], color = :black, lw = 1.5, label = @sprintf("FOM, %d threads", R.nthreads))
    hline!(p3, [1e3 * R.t_fom_serial], color = :black, lw = 1.5, ls = :dash, label = "FOM, serial")
    fig = plot(p1, p2, p3, layout = (1, 3), size = (1650, 520), left_margin = 6Plots.mm, bottom_margin = 6Plots.mm)
    savefig(fig, joinpath(@__DIR__, "rom_tolerance.png"))
    println("\nSaved rom_tolerance.png")
end

# -----------------------------------------------------------------------------
# Run: load the saved numbers if they match the settings, else compute and save
# -----------------------------------------------------------------------------
const RESULTS_FILE = joinpath(@__DIR__, "results", "rom_tolerance.jls")
settings = (; FOM, a_heater, svals, c_true, ε, μ, σ_prior, TOLS, TRAIN, TAUS, N_TRAIN, XI_SEED, N_TEST, TEST_SEED)
R = isfile(RESULTS_FILE) && !("--recompute" in ARGS) ? deserialize(RESULTS_FILE) : nothing
if R !== nothing && R.settings == settings && hasproperty(R.greedy[1], :hist)   # (older files: no greedy history)
    println("Loaded the numbers from results/$(basename(RESULTS_FILE)) (computed $(R.computed))")
else
    R = (; settings, computed = string(now()), compute()...)
    mkpath(dirname(RESULTS_FILE))
    serialize(RESULTS_FILE, R)
    println("Saved the numbers to results/$(basename(RESULTS_FILE))")
end
report(R)
plot_tolerance(R)
plot_eta(R)
