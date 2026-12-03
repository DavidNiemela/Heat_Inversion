# =============================================================================
#  Is the looseness of the Gauss–Radau estimate η caused by the type of ROM basis?
#
#  The estimator of rom.jl (rom_matrices, rom_estimate) is used unchanged; only the basis U
#  changes. Everything is evaluated at θ₀ = μ (the prior mean), where the Lanczos basis is built.
#    snapshot bases (as in the report): the cross ROMs (tol 1e-1 … 1e-5) and the greedy ROMs
#      (τ = 0.6, 0.1): FOM solutions (Ã + sI)⁻¹B̃, a rational Krylov space
#    block Lanczos "from the loads": Q₁ = the orthonormalised loads B̃ = W^-½ L, then
#      Q_{j+1} = orthonormalised (Ã(c₀) Q_j minus its part in Q₁ … Q_j), full
#      reorthogonalisation; after m steps U = W^-½ [Q₁ … Q_m], n = 4m: a polynomial Krylov space.
#      At θ₀ the ROM data F₁ are then the m-step block Gauss rule and F̃₂ the (m+1)-step
#      Gauss–Radau rule, the setting the theory of η is made for.
#  For each basis: the true error ‖F - F₁‖₂ and η per frequency s = iω (in units of σ_ℓ), the
#  effectivity η/error, the same at real shifts s = ω > 0 (where Gauss–Radau brackets the
#  data), and a check of that bracketing, F₁ ⪯ F ⪯ F̃₂: the smallest eigenvalues of F - F₁ and
#  F̃₂ - F relative to ‖F‖ (≥ 0 up to rounding if the estimator is implemented correctly).
#
#  If the Lanczos effectivity is about 1–10 at all frequencies while the snapshot bases give
#  10³ at ω = 1, the basis type explains the looseness. If the Lanczos basis is as loose, look
#  at the estimator itself (complex s, the Radau node a = 0).
#
#  Run from this folder:   julia -t auto --project=../.. lanczos_test.jl
#  Env: LZ_MODELS (default "bounded,open": the bounded FD model and the open k = 6 model).
#  Output: results/lanczos_test.jls and lanczos_test.png in this folder.
# =============================================================================

include("open_boundary.jl")    # fd_model, OB_* constants, rom.jl (the study runs only when open_boundary.jl is the script)

const LZ_STEPS  = [2, 5, 10, 20, 40, 80, 150]               # Lanczos steps m (n = 4m)
const LZ_MODELS = Symbol.(split(get(ENV, "LZ_MODELS", "bounded,open"), ","))
const ωs   = imag.(svals)
const SHOW = [1, 4, 8]                                      # ω = 1, 19.3, 1000 in tables and figure

# block Lanczos from the loads at c, full reorthogonalisation: [Q₁ … Q_msteps], W-orthonormal after W^-½
function lanczos_Q(m, c, msteps)
    A, d = m.op(c), 1 ./ sqrt.(diag(m.W))
    Qb = Matrix(qr(d .* m.L).Q)                              # Q₁: the orthonormalised loads B̃
    Q = copy(Qb)
    for _ in 2:msteps
        Z = d .* (A * (d .* Qb))                             # Ã Q_j
        for _ in 1:2
            Z -= Q * (Q' * Z)                                # remove Q₁ … Q_j (twice, for stability)
        end
        Qb = Matrix(qr(Z).Q)
        Q = [Q Qb]
    end
    return Q
end

# the true error and η at s = iω and at real s, and the bracketing check at real s
function evaluate(R, θ, F, Freal, sreal)
    e, er = rom_estimate(R, θ), rom_estimate(R, θ; s = sreal)
    nF(ℓ) = opnorm(Freal[ℓ])
    return (; err = [opnorm(F[ℓ] - e.F1[ℓ]) for ℓ in eachindex(ωs)], η = e.η,
            errr = [opnorm(Freal[ℓ] - er.F1[ℓ]) for ℓ in eachindex(sreal)], ηr = er.η,
            lo = minimum(eigmin(Symmetric(Freal[ℓ] - er.F1[ℓ])) / nF(ℓ) for ℓ in eachindex(sreal)),   # F - F₁ ⪰ 0
            hi = minimum(eigmin(Symmetric(er.F2[ℓ] - Freal[ℓ])) / nF(ℓ) for ℓ in eachindex(sreal)))   # F̃₂ - F ⪰ 0
end

results = Dict{Symbol, Any}()
for name in LZ_MODELS
    m = fd_model(open = name == :open)
    c0 = exp.(OB_MU) .- 1
    A0c = m.op(c0)
    F = [sol.F for sol in forward_data(m.L, m.W, A0c)]
    sreal = abs.(svals)                                      # real shifts 1 … 1000
    Freal = [transpose(m.L) * solve_shifted(A0c, m.W, m.L, s)[1] for s in sreal]
    σ = [OB_EPS * maximum(abs, sol.F) for sol in forward_data(m.L, m.W, m.op(c_true))]
    rows = Any[]
    t = @elapsed begin
        # snapshot bases
        θcross = [[OB_MU]; [OB_MU .+ δ .* (1:3 .== i) for i in 1:3 for δ in (-0.3, 0.3)]]
        Z = rom_snapshots(m, m.L, θcross)
        for tol in OB_TOLS
            R = build_rom(m, m.L, θcross; tol, Z)
            push!(rows, merge((kind = :cross, label = @sprintf("cross, tol %.0e", tol), n = size(R.U, 2)), evaluate(R, OB_MU, F, Freal, sreal)))
        end
        rng = Xoshiro(1)
        Ξ = [[OB_MU .+ OB_SP .* randn(rng, 3) for _ in 1:1000];
             vec([OB_MU .+ 3.5 .* OB_SP .* [a, b, c] for a in (-1, 1), b in (-1, 1), c in (-1, 1)])]
        for τ in OB_TAUS
            R, _ = greedy_rom(m, m.L, Ξ, τ .* σ; verbose = false)
            push!(rows, merge((kind = :greedy, label = "greedy, τ = $τ", n = size(R.U, 2)), evaluate(R, OB_MU, F, Freal, sreal)))
        end
        # block Lanczos from the loads at θ₀ (BLAS threads help the large QRs here)
        BLAS.set_num_threads(min(8, Sys.CPU_THREADS))
        Qall = lanczos_Q(m, c0, maximum(LZ_STEPS))
        for ms in LZ_STEPS
            R = rom_matrices(m, m.L, (1 ./ sqrt.(diag(m.W))) .* Qall[:, 1:4ms])
            push!(rows, merge((kind = :lanczos, label = "Lanczos, $ms steps", n = 4ms), evaluate(R, OB_MU, F, Freal, sreal)))
        end
        BLAS.set_num_threads(1)
    end
    @printf("\n=== %s model (N = %d), at θ₀ = μ, %.0f s ===\n", name, m.N, t)
    @printf("  %-20s %4s  %-26s %-26s %-26s %s\n", "basis", "n", "error/σ at ω = 1, 19, 1000", "η/error (s = iω)",
            "η/error (real s = 1, 19, 1000)", "bracketing at real s: min eig(F-F₁), min eig(F̃₂-F) / ‖F‖")
    for r in rows
        @printf("  %-20s %4d  %-26s %-26s %-26s %+.1e  %+.1e\n", r.label, r.n,
                join([@sprintf("%.1e", r.err[ℓ] / σ[ℓ]) for ℓ in SHOW], " "), join([@sprintf("%.2g", r.η[ℓ] / r.err[ℓ]) for ℓ in SHOW], " "),
                join([@sprintf("%.2g", r.ηr[ℓ] / r.errr[ℓ]) for ℓ in SHOW], " "), r.lo, r.hi)
    end
    results[name] = (; N = m.N, σ, rows)
end
mkpath(joinpath(@__DIR__, "results"))
serialize(joinpath(@__DIR__, "results", "lanczos_test.jls"), (; ωs, steps = LZ_STEPS, results))

# figure: per model, (a) Lanczos error and η against n, (b) the same for the cross ROMs (greedy as
# points), (c) the effectivity of both against n; three frequencies
fcol = Dict(1 => "#6baed6", 4 => "#2171b5", 8 => "#08306b")
flab(ℓ) = @sprintf("ω = %.3g", ωs[ℓ])
panels = []
for name in LZ_MODELS
    R, σ = results[name].rows, results[name].σ
    lz, cr, gr = filter(r -> r.kind == :lanczos, R), filter(r -> r.kind == :cross, R), filter(r -> r.kind == :greedy, R)
    ttl(s) = "$(name == :open ? "open (k = 6)" : "bounded"): $s"
    pa = plot(xscale = :log10, yscale = :log10, xlabel = "basis size n", ylabel = "‖F − F₁‖₂ / σ (solid),  η / σ (dashed)",
              title = ttl("block Lanczos from the loads"), titlefontsize = 9, legend = :bottomleft, legendfontsize = 7, framestyle = :box)
    pb = plot(xscale = :log10, yscale = :log10, xlabel = "basis size n", ylabel = "‖F − F₁‖₂ / σ (solid),  η / σ (dashed)",
              title = ttl("snapshot bases (cross; greedy as points)"), titlefontsize = 9, legend = false, framestyle = :box)
    pc = plot(xscale = :log10, yscale = :log10, xlabel = "basis size n", ylabel = "η / ‖F − F₁‖₂",
              title = ttl("effectivity (Lanczos ●, cross ■, greedy ◆)"), titlefontsize = 9, legend = :topleft, legendfontsize = 7, framestyle = :box)
    hline!(pc, [1.0], color = "#9a9a9a", ls = :dot, label = "exact")
    for ℓ in SHOW
        for (p, rs) in ((pa, lz), (pb, cr))
            plot!(p, [r.n for r in rs], [r.err[ℓ] / σ[ℓ] for r in rs], color = fcol[ℓ], lw = 2, marker = :circle, ms = 3, msw = 0, label = flab(ℓ))
            plot!(p, [r.n for r in rs], [r.η[ℓ] / σ[ℓ] for r in rs], color = fcol[ℓ], lw = 1.5, ls = :dash, label = "")
        end
        scatter!(pb, [r.n for r in gr], [r.err[ℓ] / σ[ℓ] for r in gr], color = fcol[ℓ], marker = :diamond, ms = 5, msw = 0, label = "")
        scatter!(pb, [r.n for r in gr], [r.η[ℓ] / σ[ℓ] for r in gr], color = fcol[ℓ], marker = :diamond, ms = 5, msw = 1, msc = fcol[ℓ], mc = :white, label = "")
        plot!(pc, [r.n for r in lz], [r.η[ℓ] / r.err[ℓ] for r in lz], color = fcol[ℓ], lw = 2, marker = :circle, ms = 3, msw = 0, label = flab(ℓ))
        plot!(pc, [r.n for r in cr], [r.η[ℓ] / r.err[ℓ] for r in cr], color = fcol[ℓ], lw = 1.5, ls = :dash, marker = :rect, ms = 3, msw = 0, label = "")
        scatter!(pc, [r.n for r in gr], [r.η[ℓ] / r.err[ℓ] for r in gr], color = fcol[ℓ], marker = :diamond, ms = 5, msw = 0, label = "")
    end
    hline!(pa, [1.0], color = "#9a9a9a", ls = :dot, label = "noise level")
    hline!(pb, [1.0], color = "#9a9a9a", ls = :dot, label = "")
    append!(panels, [pa, pb, pc])
end
savefig(plot(panels..., layout = (length(LZ_MODELS), 3), size = (1650, 480 * length(LZ_MODELS)), left_margin = 8Plots.mm,
             bottom_margin = 8Plots.mm, plot_title = "Gauss–Radau estimate at θ₀ = μ: polynomial (Lanczos) basis against snapshot bases",
             plot_titlefontsize = 11), joinpath(@__DIR__, "lanczos_test.png"))
println("\nsaved supplementary/open_boundary/results/lanczos_test.jls and supplementary/open_boundary/lanczos_test.png")
