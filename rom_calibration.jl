# =============================================================================
#  Report Section 4.6: cost and sampling region of the γ_ℓ calibration of L2.
#
#  ROM: the 7-point cross ROM trained 0.6 away from the truth (rom_far.jl, shift 0.6,
#  tol 3e-2, n ≈ 29), where L1 is clearly biased. L2: variance σ_ℓ² + γ_ℓ η_ℓ(θ)², with
#      γ_ℓ = mean|F - F₁|² / mean η²     over M FOM evaluations at points θ⁽ᵐ⁾  (far_calibrate)
#  Each FOM evaluation is 8 single-frequency solves (4 loads); costs are counted in those.
#
#  Variants (one L1 or L2 chain each, against the saved FOM chain L0):
#    base        L1 on the ROM, no calibration
#    region      M = 100 at: offline (N(training centre, 0.3²I), once per ROM), and
#                L1's MAP + k · (Laplace of L1) for k = 1, 3, 8;
#                two-stage: re-calibrated on 100 draws of the L2 chain of k = 3 (cost 2M)
#    M sweep     k = 3 with M = 5, 10, 20, 50 (CAL_REPS random subsets of the 100 points each)
#    ℓ-select    k = 3, M = 100, but FOM solves only at the frequencies with η_ℓ(θ_MAP) ≥ 0.1σ_ℓ
#                (γ_ℓ = 0 elsewhere; the cost counts only those solves)
#    enrich      baseline: the same M FOM evaluations (k = 3 points) used as snapshots instead,
#                ROM rebuilt from cross + those points (same compression), then L1
#  Figure rom_calibration.png: offset of the mean (Mahalanobis, L0 covariance) and the largest
#  |z| of the truth against the FOM solves spent.
#  In report Section 4.6: the row "L2, k = 3, M = 100" (column Laplace: against the FOM MAP and
#  Laplace covariance, as Table 4) is the data-dependent calibration, ‖Δ‖_Σ₀ ≈ 5.0; the enrich rows
#  with M = 5 are the baseline (tol 3e-2 and 1e-3).
#
#  Run from this folder:   julia -t auto --project=. rom_calibration.jl
#  Env: CAL_N (chain length, default 40000).
# =============================================================================

ENV["ROM_FAR"] = "none"
include("rom_far.jl")      # far_setup, far_rom, far_map, far_rwm, far_calibrate, F_fom, Fjac_rom, FAR_*
using Plots
BLAS.set_num_threads(1)     # small n × n ROM systems: a threaded BLAS only adds overhead (and chains may run on threads)

const CAL_SHIFT = 0.6
const CAL_N = parse(Int, get(ENV, "CAL_N", "40000"))
const CAL_KS = [1.0, 3.0, 8.0]
const CAL_MS = [5, 10, 20, 50]
const CAL_REPS = 3
const CAL_ENRICH_M = [5, 20, 100]
const CAL_ENRICH_TOL = 1e-3
const CAL_NPTS = 100

function cal_study()
    S = far_setup(); rn = S.rn
    nℓ = length(svals)
    center = S.θ_true .+ CAL_SHIFT .* FAR_DIR
    θ_cross = [[center]; [center .+ δ .* (1:3 .== i) for i in 1:3 for δ in (-0.3, 0.3)]]
    R = build_rom(S.m, S.L, θ_cross; tol = FAR_TOL)
    logprior(θ) = -0.5 * sum(((θ .- S.μ) ./ S.σ_prior) .^ 2)
    function misfit(F, v)
        Φ = 0.0
        for ℓ in 1:nℓ, (j, l) in FAR_ENTRIES
            Φ += abs2(rn.d[ℓ][j, l] - F[ℓ][j, l]) / v[ℓ] + log(π * v[ℓ])
        end
        return Φ
    end
    cut(ch) = ch[:, ceil(Int, 0.1 * size(ch, 2)) + 1:end]
    ref = cut(rn.chain_fom); mref, sref, Cref = vec(mean(ref, dims = 2)), vec(std(ref, dims = 2)), cov(ref')
    θ0, Σ0 = rn.θ_map_fom, rn.Σ_laplace_fom      # the FOM Laplace approximation (the reference of report Table 4)
    fmt(v, f) = join([Printf.format(Printf.Format(f), x) for x in v], " ")

    θ_map, ok, J = far_map(S, θ -> Fjac_rom(R, θ))
    ok || error("Gauss–Newton did not converge")
    Σ_lap = inv(2 * (J' * J)); C = cholesky(Symmetric(Σ_lap)).L
    η_map = rom_estimate(R, θ_map).η ./ rn.σ
    @printf("ROM: cross around θ_true + %.1f·(1,1,1)/√3, n = %d; η/σ at L1's MAP: %s\n", CAL_SHIFT, size(R.U, 2), fmt(η_map, "%.1e"))

    function l1_chain(Rx, seed)
        θm, okx, Jx = far_map(S, θ -> Fjac_rom(Rx, θ))
        okx || return nothing
        lp = θ -> -misfit([rom_data(Rx, θ, s)[1] for s in svals], rn.σ .^ 2) + logprior(θ)
        return cut(far_rwm(lp, θm, 2.38^2 / 3 * inv(2 * (Jx' * Jx)), CAL_N, Xoshiro(seed))[1])
    end
    function l2_chain(γ, seed)
        lp = θ -> (e = rom_estimate(R, θ); -misfit(e.F1, rn.σ .^ 2 .+ γ .* e.η .^ 2) + logprior(θ))
        rng = Xoshiro(seed)
        pilot, _ = far_rwm(lp, θ_map, 2.38^2 / 3 * Σ_lap, 3000, rng)
        P = pilot[:, 1500:end]
        return cut(far_rwm(lp, vec(mean(P, dims = 2)), 2.38^2 / 3 * cov(P'), CAL_N, rng)[1])
    end

    # calibration points and their FOM data (each F_fom is threaded over the frequencies)
    rng = Xoshiro(3)
    regions = [("k = $(Int(k))", [θ_map + k * (C * randn(rng, 3)) for _ in 1:CAL_NPTS]) for k in CAL_KS]
    pushfirst!(regions, ("offline", [center .+ S.σ_prior .* randn(rng, 3) for _ in 1:CAL_NPTS]))
    println("FOM evaluations at $(length(regions)) × $CAL_NPTS calibration points ...")
    t_cal = @elapsed (Fs = [[F_fom(S, θ) for θ in pts] for (_, pts) in regions])
    @printf("  %.1f s, %.3f s per FOM evaluation\n", t_cal, t_cal / (length(regions) * CAL_NPTS))
    γ_of(r, idx = 1:CAL_NPTS) = far_calibrate(S, R, regions[r][2][idx], Fs[r][idx])
    r3 = findfirst(x -> x[1] == "k = 3", regions)
    γ3 = γ_of(r3)

    # two-stage: re-calibrate on draws of the L2 chain of k = 3
    println("L2 chain for the two-stage calibration ...")
    ch3 = l2_chain(γ3, 101)
    θ2 = [ch3[:, j] for j in rand(Xoshiro(5), 1:size(ch3, 2), CAL_NPTS)]
    γ2 = far_calibrate(S, R, θ2, [F_fom(S, θ) for θ in θ2])

    # the variants: (family, label, FOM single-frequency solves, γ or ROM, chain kind)
    V = []
    push!(V, (fam = :base, label = "L1, no calibration", solves = 0, γ = nothing, Rx = R))
    for (r, (name, _)) in enumerate(regions)
        push!(V, (fam = :region, label = "L2, $name, M = 100", solves = nℓ * CAL_NPTS, γ = r == r3 ? γ3 : γ_of(r), Rx = nothing))
    end
    push!(V, (fam = :region, label = "L2, two-stage, M = 100+100", solves = 2 * nℓ * CAL_NPTS, γ = γ2, Rx = nothing))
    rngM = Xoshiro(11)
    for M in CAL_MS, rep in 1:CAL_REPS
        push!(V, (fam = :msweep, label = "L2, k = 3, M = $M ($rep)", solves = nℓ * M,
                  γ = γ_of(r3, randperm(rngM, CAL_NPTS)[1:M]), Rx = nothing))
    end
    sel = η_map .≥ 0.1
    push!(V, (fam = :lselect, label = "L2, k = 3, M = 100, ℓ with η ≥ 0.1σ ($(count(sel)) of $nℓ)",
              solves = count(sel) * CAL_NPTS, γ = γ3 .* sel, Rx = nothing))
    # with the ROM's own compression tol the basis stays at n ≈ 30 whatever M is; with a smaller
    # tol the new snapshots are kept (the fair use of the M FOM evaluations)
    for etol in (FAR_TOL, CAL_ENRICH_TOL), M in CAL_ENRICH_M
        Rx = build_rom(S.m, S.L, [θ_cross; regions[r3][2][1:M]]; tol = etol)
        push!(V, (fam = etol == FAR_TOL ? :enrich : :enrich2,
                  label = "L1, ROM enriched with the M = $M points, tol $etol (n = $(size(Rx.U, 2)))",
                  solves = nℓ * M, γ = nothing, Rx))
    end

    println("$(length(V)) chains of $CAL_N steps on $(Threads.nthreads()) threads ...")
    chains = Vector{Any}(undef, length(V))
    Threads.@threads for i in eachindex(V)
        v = V[i]
        chains[i] = (v.label == "L2, k = 3, M = 100") ? ch3 :
                    v.γ === nothing ? l1_chain(v.Rx, 200 + i) : l2_chain(v.γ, 200 + i)
    end

    rows = []
    # |Δ|_Σ: offset of the mean from the FOM chain's mean in its covariance; Laplace: from the FOM MAP
    # in the FOM Laplace covariance (the reference of report Section 4.6, Table 4)
    @printf("\n%-62s %-7s %-20s %-6s %-7s %-16s %-16s %-6s %s\n", "variant", "solves", "offset / L0 sd", "|Δ|_Σ", "Laplace",
            "sd / L0 sd", "z of truth", "covers", "γ_ℓ (ℓ = 1…8)")
    for (v, ch) in zip(V, chains)
        if ch === nothing
            @printf("%-62s Gauss–Newton did not converge\n", v.label); continue
        end
        mc, sc = vec(mean(ch, dims = 2)), vec(std(ch, dims = 2)); Δ = mc - mref
        z = (S.θ_true .- mc) ./ sc
        cover = [(quantile(ch[i, :], 0.05) ≤ S.θ_true[i] ≤ quantile(ch[i, :], 0.95)) ? "y" : "n" for i in 1:3]
        dΣ = sqrt(Δ' * (Cref \ Δ))
        Δ0 = mc - θ0; dΣ0 = sqrt(Δ0' * (Σ0 \ Δ0))
        @printf("%-62s %-7d %-20s %-6.2f %-7.2f %-16s %-16s %-6s %s\n", v.label, v.solves, fmt(Δ ./ sref, "%+.2f"), dΣ, dΣ0,
                fmt(sc ./ sref, "%.2f"), fmt(z, "%+.1f"), join(cover), v.γ === nothing ? "" : fmt(v.γ, "%.0e"))
        push!(rows, (; v.fam, v.label, v.solves, dΣ, dΣ0, zmax = maximum(abs, z), sdr = sc ./ sref, γ = v.γ, mean = mc, sd = sc))
    end
    serialize(joinpath(@__DIR__, "results", "rom_calibration.jls"), (; shift = CAL_SHIFT, N = CAL_N, rows, θ_map, η_map))

    # figure: accuracy against FOM solves (the base L1 has none: a horizontal line)
    style = Dict(:region => ("#5b2a86", :diamond, "region (M = 100)"), :msweep => ("#2a78d6", :circle, "M sweep (k = 3)"),
                 :lselect => ("#d62a5b", :utriangle, "selected frequencies"), :enrich => ("#2a9d5b", :rect, "L1, enriched ROM, tol 3e-2"),
                 :enrich2 => ("#0b6b3a", :hexagon, "L1, enriched ROM, tol 1e-3"))
    base = rows[findfirst(r -> r.fam == :base, rows)]
    panels = map([(:dΣ, "offset of the mean from L0 (Mahalanobis, L0 cov.)"), (:zmax, "largest |z| of the truth")]) do (f, yl)
        p = plot(xscale = :log10, xlabel = "FOM single-frequency solves for the calibration", ylabel = yl, framestyle = :box,
                 gridalpha = 0.15, legend = f == :dΣ ? :topright : false, legendfontsize = 7)
        hline!(p, [getfield(base, f)], color = "#eb6834", lw = 1.5, ls = :dash, label = "L1, no calibration")
        f == :zmax && hline!(p, [1.645], color = "#8a8984", lw = 1, ls = :dot, label = "")
        for fam in (:region, :msweep, :lselect, :enrich, :enrich2)
            rs = filter(r -> r.fam == fam, rows); isempty(rs) && continue
            col, mk, lab = style[fam]
            scatter!(p, [r.solves for r in rs], [getfield(r, f) for r in rs], color = col, marker = mk, ms = 6, msw = 0, label = lab)
            if fam == :region
                for r in rs
                    annotate!(p, r.solves, getfield(r, f), text("  " * replace(split(r.label, ", M")[1], "L2, " => ""), 7, col, :left))
                end
            end
        end
        p
    end
    fig = plot(panels..., layout = (1, 2), size = (1400, 520), left_margin = 6Plots.mm, bottom_margin = 6Plots.mm,
               plot_title = @sprintf("Calibration of γ_ℓ: accuracy against cost (ROM trained %.1f away, n = %d)", CAL_SHIFT, size(R.U, 2)))
    savefig(fig, joinpath(@__DIR__, "rom_calibration.png"))
    println("\nsaved rom_calibration.png, results/rom_calibration.jls")
end

cal_study()
