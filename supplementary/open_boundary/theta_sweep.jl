# =============================================================================
#  The ROM error and η along a line in the parameter, at fixed data frequencies.
#
#  The greedy and the MCMC evaluate η at θ that are not training points, at the data
#  frequencies (where every snapshot is taken). Here θ = μ + t e_dir runs along a line through
#  the training points of the cross ROM in direction dir (t = -0.3, 0, 0.3), at a few data
#  frequencies, after the p sweep of J. Zimmerling's parametric example. Without compression
#  error and η vanish at the training points; in between, the error may stay far below η.
#
#  Model: the open model of open_boundary.jl with TS_K geometric steps (FD, u = 0 at the far
#  ends). ROMs: the cross ROM around μ (snapshots at the 8 data frequencies), tol 1e-3 and 0.
#
#  Run from this folder:   julia -t 4 --project=../.. theta_sweep.jl [--recompute]
#  Env: TS_MODEL (open or bounded, default open; bounded: the closed box with Robin walls on all
#  sides, outputs with the suffix _bounded), TS_K (default 24), TS_DIR (1, 2 or 3, default 1), TS_FREQS (indices into svals,
#  default "1,4,8": ω = 1, 19.3, 1000), TS_NT (points on the line, default 81).
#  Output: results/theta_sweep.jls (with the FOM data, reused when the settings are unchanged)
#  and theta_sweep.png in this folder.
# =============================================================================

include("open_boundary.jl")    # fd_model, OB_MU, OB_SP, OB_EPS (the study runs only when open_boundary.jl is the script)

const TS_K     = parse(Int, get(ENV, "TS_K", "24"))
const TS_DIR   = parse(Int, get(ENV, "TS_DIR", "1"))
const TS_FREQS = parse.(Int, split(get(ENV, "TS_FREQS", "1,4,8"), ","))
const TS_NT    = parse(Int, get(ENV, "TS_NT", "81"))
const TS_TOLS  = [1e-3, 0.0]
const TS_MODEL = Symbol(get(ENV, "TS_MODEL", "open"))   # :open (geometric extension) or :bounded (Robin walls on all sides)
TS_MODEL in (:open, :bounded) || error("TS_MODEL must be open or bounded")
const TS_TAG   = TS_MODEL == :open ? "" : "_bounded"     # output names: theta_sweep[_bounded].png / .jls

ttrain = [-0.3, 0.0, 0.3]                                   # the training points on the line
ts = sort(unique([collect(range(-1, 1, length = TS_NT)); ttrain]))
istrain = [any(isapprox(t, u; atol = 1e-12) for u in ttrain) for t in ts]
θof(t) = OB_MU .+ t .* (1:3 .== TS_DIR)
ωsel = imag.(svals[TS_FREQS])

m = TS_MODEL == :open ? fd_model(open = true, k = TS_K) : fd_model(open = false)
mdesc = TS_MODEL == :open ? @sprintf("open model (k = %d)", TS_K) : "closed box (Robin walls on all sides)"
θcross = [[OB_MU]; [OB_MU .+ δ .* (1:3 .== i) for i in 1:3 for δ in (-0.3, 0.3)]]
Z = rom_snapshots(m, m.L, θcross)
roms = [(tol = tol, R = build_rom(m, m.L, θcross; tol, Z)) for tol in TS_TOLS]
@printf("%s, N = %d; line θ = μ + t e%d, %d points; ω = %s; ROMs: %s\n", mdesc, m.N, TS_DIR, length(ts),
        join([@sprintf("%.3g", w) for w in ωsel], ", "), join([@sprintf("tol %g (n = %d)", r.tol, size(r.R.U, 2)) for r in roms], ", "))

# FOM data at every (t, ω), threaded over t; reused from the results file when the settings match
file = joinpath(@__DIR__, "results", "theta_sweep$(TS_TAG).jls")
settings = (; k = TS_K, dir = TS_DIR, ts, ωsel)
saved = isfile(file) && !("--recompute" in ARGS) ? deserialize(file) : nothing
if saved !== nothing && hasproperty(saved, :F) && saved.settings == settings
    F = saved.F
    println("FOM data loaded from results/", basename(file))
else
    t0 = time()
    F = Vector{Vector{Matrix{ComplexF64}}}(undef, length(ts))
    Threads.@threads for i in eachindex(ts)
        A = m.op(exp.(θof(ts[i])) .- 1)
        F[i] = [transpose(m.L) * solve_shifted(A, m.W, m.L, im * w)[1] for w in ωsel]
    end
    @printf("FOM solves: %.0f s\n", time() - t0)
end

# scale: σ_ℓ = ε max|F(iω_ℓ)| with F at θ = μ (t = 0), for the units of the plot only
i0 = findfirst(t -> abs(t) < 1e-12, ts)
σ = [OB_EPS * maximum(abs, F[i0][j]) for j in eachindex(ωsel)]
out = map(roms) do r
    err = zeros(length(ts), length(ωsel)); η = similar(err)
    for i in eachindex(ts)
        e = rom_estimate(r.R, θof(ts[i]); s = im .* ωsel)
        err[i, :] = [opnorm(F[i][j] - e.F1[j]) for j in eachindex(ωsel)] ./ σ
        η[i, :] = e.η ./ σ
    end
    (; r.tol, n = size(r.R.U, 2), err, η)
end

println("\nerr/σ, η/σ and η/err at points on the line (training points: t = -0.3, 0, 0.3)")
show_t = [-0.6, -0.3, -0.15, 0.0, 0.15, 0.3, 0.6]
for o in out, (j, w) in enumerate(ωsel)
    @printf("  tol %-6g ω = %-6.3g", o.tol, w)
    for t in show_t
        i = argmin(abs.(ts .- t))
        @printf("  t=%+.2f: %.0e %.0e (%.2g)", ts[i], o.err[i, j], o.η[i, j], o.η[i, j] / o.err[i, j])
    end
    println()
end

mkpath(joinpath(@__DIR__, "results"))
serialize(file, (; settings, F, σ, istrain, out))

# figure: rows = ROMs, columns = frequencies; error (solid) and η (dashed) along t; the same y-range per column
cerr, ceta = "#2a78d6", "#d62a5b"
fl(v) = max.(v, 1e-16)
panels = []
for (r, o) in enumerate(out), (j, w) in enumerate(ωsel)
    vals = [fl(oo.err[:, j]) for oo in out] ∪ [fl(oo.η[:, j]) for oo in out]
    yl = (minimum(minimum.(vals)) / 2, maximum(maximum.(vals)) * 2)
    name = o.tol == 0 ? "full ROM, tol 0 (n = $(o.n))" : "tol $(o.tol) (n = $(o.n))"
    p = plot(; yscale = :log10, ylims = yl, xlabel = "t  (θ = μ + t e$(TS_DIR); prior sd 0.3)", ylabel = "in σ_ℓ",
             title = @sprintf("(%c) %s, ω = %.3g", 'a' + (r - 1) * length(ωsel) + j - 1, name, w),
             titlelocation = :left, titlefontsize = 10, legend = :bottomright, legendfontsize = 7)
    vline!(p, ttrain; color = :gray, ls = :dot, alpha = 0.7, label = "training points of the cross")
    plot!(p, ts, fl(o.err[:, j]); color = cerr, lw = 2, label = "ROM error ‖F - F₁‖₂")
    plot!(p, ts, fl(o.η[:, j]); color = ceta, lw = 2, ls = :dash, label = "η")
    push!(panels, p)
end
plt = plot(panels...; layout = (length(out), length(ωsel)), size = (1600, 470 * length(out)), margin = 5Plots.mm,
           plot_title = "Error and η along θ$(TS_DIR) at fixed data frequencies: $mdesc, cross ROM around μ")
savefig(plt, joinpath(@__DIR__, "theta_sweep$(TS_TAG).png"))
println("\nsaved theta_sweep$(TS_TAG).png, results/", basename(file))
