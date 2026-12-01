# =============================================================================
#  Repeat the far-from-training posterior comparison (rom_far_plot.jl) over several seeds with
#  longer chains, to separate systematic differences from sampling variability.
#
#  Same data, same ROM and same L0 reference (saved FOM chain) for every seed. Per seed (and per
#  shift): the chains of L1 and of L2 with γ_ℓ calibrated on FAR_NCAL FOM solves at L1's MAP ± 3
#  Laplace sd (different draws for each seed); the proposal of L2 is adapted from a pilot chain.
#  Seeds run in parallel on threads.
#
#  Summary per model: across the seeds, mean ± sd of the offset from L0's posterior mean (in L0
#  sd), of the sd ratio and of the z of the truth; how many seeds cover the truth with their
#  90 % interval; the smallest effective sample size (batch means) of the chains.
#  Saved: results/rom_far_seeds.jls, rom_far_seeds.png.
#
#  Run from the repository root:   julia -t auto --project=. exploratory/rom_far_seeds.jl
#  Environment: FAR_SEEDS (default 8), FAR_SEEDS_N (default 100000), FAR_SEEDS_SHIFTS ("0.3,0.6").
# =============================================================================

ENV["ROM_FAR"] = "none"
include(joinpath(@__DIR__, "..", "rom_far.jl"))
using Plots

const SEEDS = 1:parse(Int, get(ENV, "FAR_SEEDS", "8"))
const SEEDS_N = parse(Int, get(ENV, "FAR_SEEDS_N", "100000"))
const SEEDS_SHIFTS = parse.(Float64, split(get(ENV, "FAR_SEEDS_SHIFTS", "0.3,0.6"), ","))
const SEEDS_SCALE = 3.0

# effective sample size by batch means
function ess_bm(x)
    n = length(x); b = floor(Int, √n); k = n ÷ b
    bm = [mean(@view x[(i - 1) * b + 1:i * b]) for i in 1:k]
    return n * var(x) / (b * var(bm))
end

function far_seeds()
    S = far_setup(); rn = S.rn
    GAMMA = rn.settings.GAMMA
    logprior(θ) = -0.5 * sum(((θ .- S.μ) ./ S.σ_prior) .^ 2)
    function misfit(F, v)
        Φ = 0.0
        for ℓ in eachindex(svals), (j, l) in FAR_ENTRIES
            Φ += abs2(rn.d[ℓ][j, l] - F[ℓ][j, l]) / v[ℓ] + log(π * v[ℓ])
        end
        return Φ
    end
    cut(ch) = ch[:, ceil(Int, 0.1 * size(ch, 2)) + 1:end]
    ref = cut(rn.chain_fom)
    mref, sdref = vec(mean(ref, dims = 2)), vec(std(ref, dims = 2))
    @printf("%d threads, %d seeds, %d steps per chain; reference L0: saved FOM chain (ESS min %.0f)\n", Threads.nthreads(), length(SEEDS), SEEDS_N,
            minimum(ess_bm(ref[i, :]) for i in 1:3))
    results = Dict{Float64, Any}()
    for shift in SEEDS_SHIFTS
        R = far_rom(S, S.θ_true .+ shift .* FAR_DIR)
        θ_map, ok, J = far_map(S, θ -> Fjac_rom(R, θ))
        ok || error("Gauss–Newton did not converge")
        Σ_lap = inv(2 * (J' * J)); C = cholesky(Symmetric(Σ_lap)).L
        lp1(θ) = -misfit([rom_data(R, θ, s)[1] for s in svals], rn.σ .^ 2) + logprior(θ)
        out = Vector{Any}(undef, length(SEEDS))
        t0 = time()
        Threads.@threads for si in eachindex(SEEDS)
            seed = SEEDS[si]
            rng = Xoshiro(1000 * seed + 7)
            ch1, acc1 = far_rwm(lp1, θ_map, 2.38^2 / 3 * Σ_lap, SEEDS_N, rng)
            θcal = [θ_map + SEEDS_SCALE * (C * randn(rng, 3)) for _ in 1:FAR_NCAL]
            γ = far_calibrate(S, R, θcal, [F_fom(S, θ) for θ in θcal])
            lp2 = θ -> (est = rom_estimate(R, θ); -misfit(est.F1, rn.σ .^ 2 .+ γ .* est.η .^ 2) + logprior(θ))
            pilot, _ = far_rwm(lp2, θ_map, 2.38^2 / 3 * Σ_lap, 5000, rng)
            Σp = cov(pilot[:, 2501:end]')
            ch2, acc2 = far_rwm(lp2, vec(mean(pilot[:, 2501:end], dims = 2)), 2.38^2 / 3 * Σp, SEEDS_N, rng)
            out[si] = (; seed, γ, ch1 = cut(ch1), acc1, ch2 = cut(ch2), acc2)
            @printf("  shift %.1f seed %d done (%.0f s)\n", shift, seed, time() - t0)
            flush(stdout)
        end
        results[shift] = out
    end

    # statistics per seed
    function stats(ch)
        m, s = vec(mean(ch, dims = 2)), vec(std(ch, dims = 2))
        cover = [quantile(ch[i, :], 0.05) ≤ S.θ_true[i] ≤ quantile(ch[i, :], 0.95) for i in 1:3]
        return (; off = (m .- mref) ./ sdref, ratio = s ./ sdref, z = (S.θ_true .- m) ./ s, cover, m, s, ess = minimum(ess_bm(ch[i, :]) for i in 1:3))
    end
    serialize(joinpath(@__DIR__, "..", "results", "rom_far_seeds.jls"), (; results, θ_true = S.θ_true, mref, sdref))
    ms(v) = @sprintf("%+.2f±%.2f", mean(v), std(v))
    for shift in SEEDS_SHIFTS
        out = results[shift]
        println("\n=== shift $shift ===")
        @printf("  %-4s %-3s  %-24s %-20s %-20s %-8s %-6s\n", "seed", "", "offset / L0 sd", "sd / L0 sd", "z of truth", "covers", "ESS")
        st = Dict(name => [stats(getfield(o, name)) for o in out] for name in (:ch1, :ch2))
        for (name, label) in ((:ch1, "L1"), (:ch2, "L2 cal"))
            for (k, s) in enumerate(st[name])
                @printf("  %-4d %-6s %-24s %-20s %-20s %-8s %-6.0f\n", SEEDS[k], label, join([@sprintf("%+.2f", z) for z in s.off], " "),
                        join([@sprintf("%.2f", z) for z in s.ratio], " "), join([@sprintf("%+.1f", z) for z in s.z], " "),
                        join([c ? "y" : "n" for c in s.cover], ""), s.ess)
            end
        end
        println("  across seeds (mean ± sd):")
        for (name, label) in ((:ch1, "L1"), (:ch2, "L2 cal"))
            s = st[name]
            @printf("  %-7s offset  %s   sd ratio  %s   z  %s   covers truth (seeds of %d): %s   min ESS %.0f\n", label,
                    join([ms([x.off[i] for x in s]) for i in 1:3], " "), join([ms([x.ratio[i] for x in s]) for i in 1:3], " "),
                    join([ms([x.z[i] for x in s]) for i in 1:3], " "), length(s), join([sum(x.cover[i] for x in s) for i in 1:3], "/"),
                    minimum(x.ess for x in s))
        end
        @printf("  mean acceptance L1 %.2f, L2 %.2f;  γ_ℓ (seed mean) = %s\n", mean(o.acc1 for o in out), mean(o.acc2 for o in out),
                join([@sprintf("%.1e", mean(o.γ[ℓ] for o in out)) for ℓ in eachindex(svals)], " "))
    end

    # figure: per seed posterior mean ± 1 sd, per parameter (columns) and shift (rows)
    lab = ["θ₁", "θ₂", "θ₃"]
    panels = []
    for shift in SEEDS_SHIFTS, i in 1:3
        out = results[shift]
        p = plot(; title = "$(lab[i]), shift $shift", legend = (shift == SEEDS_SHIFTS[1] && i == 1) ? :topleft : false, yticks = false, xlabel = lab[i])
        hspan!(p, [mref[i] - sdref[i], mref[i] + sdref[i]]; color = "#eb6834", alpha = 0.2, label = "L0 mean ± sd")
        for (k, o) in enumerate(out)
            for (name, off, col, lbl) in ((:ch1, -0.15, "#2a78d6", "L1"), (:ch2, 0.15, "#5b2a86", "L2 cal"))
                ch = getfield(o, name)
                m, s = mean(ch[i, :]), std(ch[i, :])
                scatter!(p, [k + off], [m]; yerror = [s], color = col, ms = 4, label = (k == 1 ? lbl : ""), markerstrokecolor = col)
            end
        end
        hline!(p, [S.θ_true[i]]; color = :black, ls = :dash, label = (shift == SEEDS_SHIFTS[1] && i == 1) ? "truth" : "")
        plot!(p; xlabel = "seed", ylabel = lab[i])
        push!(panels, p)
    end
    plt = plot(panels...; layout = (length(SEEDS_SHIFTS), 3), size = (1500, 420 * length(SEEDS_SHIFTS)), margin = 4Plots.mm,
               plot_title = "posterior mean ± sd of each chain, by seed")
    savefig(plt, joinpath(@__DIR__, "rom_far_seeds.png"))
    println("\nsaved rom_far_seeds.png, results/rom_far_seeds.jls")
end

far_seeds()
