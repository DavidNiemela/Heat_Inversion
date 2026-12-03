# =============================================================================
#  The ROM error and η along a fine line of frequencies, not only at the 8 data frequencies.
#
#  The ROM's snapshots are taken at the data frequencies s_ℓ = iω_ℓ. Without compression the
#  ROM is exact at a training point θ* at every s_ℓ (the snapshot is in the basis), and so is
#  the Gauss–Radau extension (the residual of the exact solution vanishes): error and η should
#  both drop to rounding there. Here both are evaluated on a fine log grid of ω (plus the 8
#  ω_ℓ), after the s sweeps of J. Zimmerling's examples, for the compressed ROM (tol 1e-3) and
#  the full ROM (tol 0, every snapshot kept).
#
#  Model: the open model of open_boundary.jl with SW_K geometric steps (FD, u = 0 at the far
#  ends). ROMs: the cross ROM around μ (snapshots at the 8 data frequencies), tol SW_TOLS.
#  Points: θ = μ (a training point) and SW_NTEST prior draws (seed 2, as in open_boundary.jl).
#
#  Run from this folder:   julia -t 4 --project=../.. omega_sweep.jl [--recompute]
#  Env: SW_MODEL (open or bounded, default open; bounded: the closed box with Robin walls on all
#  sides, outputs with the suffix _bounded), SW_K (default 24), SW_NTEST (default 10),
#  SW_NOMEGA (default 49).
#  Output: results/omega_sweep.jls (with the FOM data, reused when the settings are unchanged)
#  and omega_sweep.png in this folder.
# =============================================================================

include("open_boundary.jl")    # fd_model, OB_MU, OB_SP, OB_EPS (the study runs only when open_boundary.jl is the script)

const SW_K      = parse(Int, get(ENV, "SW_K", "24"))
const SW_NTEST  = parse(Int, get(ENV, "SW_NTEST", "10"))
const SW_NOMEGA = parse(Int, get(ENV, "SW_NOMEGA", "49"))
const SW_TOLS   = [1e-3, 0.0]
const SW_MODEL  = Symbol(get(ENV, "SW_MODEL", "open"))   # :open (geometric extension) or :bounded (Robin walls on all sides)
SW_MODEL in (:open, :bounded) || error("SW_MODEL must be open or bounded")
const SW_TAG    = SW_MODEL == :open ? "" : "_bounded"     # output names: omega_sweep[_bounded].png / .jls

ωℓ = imag.(svals)
ωs = sort(unique([exp10.(range(log10(0.3), log10(3000), length = SW_NOMEGA)); ωℓ]))
isdata = [any(isapprox(w, v; rtol = 1e-12) for v in ωℓ) for w in ωs]

m = SW_MODEL == :open ? fd_model(open = true, k = SW_K) : fd_model(open = false)
mdesc = SW_MODEL == :open ? @sprintf("open model (k = %d, reach %.2g)", SW_K, sum(m.steps)) : "closed box (Robin walls on all sides)"
θcross = [[OB_MU]; [OB_MU .+ δ .* (1:3 .== i) for i in 1:3 for δ in (-0.3, 0.3)]]
Z = rom_snapshots(m, m.L, θcross)                     # one set of snapshots for both tolerances
roms = [(tol = tol, R = build_rom(m, m.L, θcross; tol, Z)) for tol in SW_TOLS]
rng = Xoshiro(2)
θs = [[OB_MU]; [OB_MU .+ OB_SP .* randn(rng, 3) for _ in 1:SW_NTEST]]
@printf("%s, N = %d; cross ROMs: %s; %d frequencies × %d points\n",
        mdesc, m.N, join([@sprintf("tol %g (n = %d)", r.tol, size(r.R.U, 2)) for r in roms], ", "),
        length(ωs), length(θs))

# FOM data at every (θ, ω), threaded over ω; reused from the results file when the settings match
file = joinpath(@__DIR__, "results", "omega_sweep$(SW_TAG).jls")
settings = (; k = SW_K, ωs, θs)
saved = isfile(file) && !("--recompute" in ARGS) ? deserialize(file) : nothing
if saved !== nothing && hasproperty(saved, :F) && saved.settings == settings
    F = saved.F
    println("FOM data loaded from results/", basename(file))
else
    t0 = time()
    F = map(θs) do θ
        A = m.op(exp.(θ) .- 1)
        out = Vector{Matrix{ComplexF64}}(undef, length(ωs))
        Threads.@threads for k in eachindex(ωs)
            U, _ = solve_shifted(A, m.W, m.L, im * ωs[k])
            out[k] = transpose(m.L) * U
        end
        out
    end
    @printf("FOM solves: %.0f s\n", time() - t0)
end

# scale: the noise model σ(ω) = ε max|F(iω)|, here with F at θ = μ (for the units of the plot only)
σ = [OB_EPS * maximum(abs, F[1][k]) for k in eachindex(ωs)]
med(A) = vec(median(A, dims = 1))
halfway = [argmin(abs.(log.(ωs) .- (log(ωℓ[l]) + log(ωℓ[l + 1])) / 2)) for l in 1:length(ωℓ) - 1]
out = map(roms) do r
    err = zeros(length(θs), length(ωs)); η = similar(err)
    for (t, θ) in enumerate(θs)
        e = rom_estimate(r.R, θ; s = im .* ωs)
        err[t, :] = [opnorm(F[t][k] - e.F1[k]) for k in eachindex(ωs)] ./ σ
        η[t, :] = e.η ./ σ
    end
    eff_μ, eff_t = η[1, :] ./ err[1, :], med(η[2:end, :] ./ err[2:end, :])
    @printf("\ncross ROM, tol %g (n = %d): at the data frequencies and halfway between them (log scale)\n", r.tol, size(r.R.U, 2))
    @printf("  %-9s %-28s %-28s\n", "ω", "θ = μ: err/σ  η/σ  η/err", "prior draws (median): same")
    for k in sort([findall(isdata); halfway])
        @printf("  %-9.3g %8.1e %8.1e %8.2g   %8.1e %8.1e %8.2g  %s\n", ωs[k], err[1, k], η[1, k], eff_μ[k],
                median(err[2:end, k]), median(η[2:end, k]), eff_t[k], isdata[k] ? "data frequency" : "halfway")
    end
    (; r.tol, n = size(r.R.U, 2), err, η, eff_μ, eff_t)
end

mkpath(joinpath(@__DIR__, "results"))
serialize(file, (; settings, F, σ, isdata, out = [(; o.tol, o.n, o.err, o.η) for o in out]))

# figure: one row per ROM; columns: error and η at θ = μ, the same over the prior draws, effectivity;
# the data (snapshot) frequencies as dotted vertical lines; the same y-range in each column
cerr, ceta = "#2a78d6", "#d62a5b"
fl(v) = max.(v, 1e-16)                              # the log axis cannot show exact zeros
rng_of(vs) = (minimum(minimum(fl.(v)) for v in vs) / 2, maximum(maximum(v) for v in vs) * 2)
yl_a = rng_of([[o.err[1, :] for o in out]; [o.η[1, :] for o in out]])
yl_b = rng_of([[med(o.err[2:end, :]) for o in out]; [med(o.η[2:end, :]) for o in out]])
yl_c = rng_of([[o.eff_μ for o in out]; [o.eff_t for o in out]])
function panel(title, e, h, yl; ylabel)
    p = plot(; xscale = :log10, yscale = :log10, ylims = yl, xlabel = "frequency ω", ylabel, title,
             titlelocation = :left, legend = :bottomleft, legendfontsize = 7, titlefontsize = 10)
    vline!(p, ωℓ; color = :gray, ls = :dot, alpha = 0.6, label = "data (snapshot) frequencies")
    plot!(p, ωs, fl(e); color = cerr, lw = 2, label = "ROM error ‖F - F₁‖₂")
    plot!(p, ωs, fl(h); color = ceta, lw = 2, ls = :dash, label = "η")
    return p
end
panels = []
for (i, o) in enumerate(out)
    name = o.tol == 0 ? "full ROM, tol 0 (n = $(o.n))" : "tol $(o.tol) (n = $(o.n))"
    c = 'a' + 3 * (i - 1)
    push!(panels, panel("($c) $name: θ = μ (a training point)", o.err[1, :], o.η[1, :], yl_a; ylabel = "in σ (at θ = μ)"))
    push!(panels, panel("($(c + 1)) $name: $(SW_NTEST) prior draws (median)", med(o.err[2:end, :]), med(o.η[2:end, :]), yl_b;
                        ylabel = "in σ (at θ = μ)"))
    pc = plot(; xscale = :log10, yscale = :log10, ylims = yl_c, xlabel = "frequency ω", ylabel = "η / ‖F - F₁‖₂",
              title = "($(c + 2)) $name: effectivity", titlelocation = :left, legend = :topright, legendfontsize = 7,
              titlefontsize = 10)
    vline!(pc, ωℓ; color = :gray, ls = :dot, alpha = 0.6, label = "data (snapshot) frequencies")
    hline!(pc, [1.0]; color = :black, ls = :dot, label = "exact")
    plot!(pc, ωs, fl(o.eff_μ); color = "#8fb8de", lw = 2, label = "θ = μ")
    plot!(pc, ωs, fl(o.eff_t); color = "#0b3d7a", lw = 2, label = "prior draws (median)")
    push!(panels, pc)
end
plt = plot(panels...; layout = (length(out), 3), size = (1600, 470 * length(out)), margin = 5Plots.mm,
           plot_title = "Error and η along ω: $mdesc, cross ROM around μ")
savefig(plt, joinpath(@__DIR__, "omega_sweep$(SW_TAG).png"))
println("\nsaved omega_sweep$(SW_TAG).png, results/", basename(file))
