# =============================================================================
#  Calibrate γ_ℓ once per ROM (offline, over the ROM's training region), or once per data set?
#
#  One small ROM (far_rom, centred at θ_true + shift·(1,1,1)/√3) serves the data set of rom_far.jl,
#  whose posterior lies `shift` away from the training centre. Variants of L2:
#    γ = ½                 fixed
#    off σ_c               γ_ℓ calibrated ONCE for the ROM, on M FOM solves at draws from
#                          N(center, σ_c² I) around the training centre, no data involved
#                          (σ_c ∈ OFFLINE_SIGMAS); reusable for every device
#    dev ±3                γ_ℓ calibrated PER DATA SET, on M FOM solves at L1's MAP ± 3 Laplace sd
#                          (as rom_far_seeds.jl)
#  Seeds vary the chains and the calibration draws (the data are the same for every seed).
#  Per shift and variant: across seeds, the mean ± sd of the offset of the posterior mean from L0's
#  (in L0 sd), the sd ratio, the z of the truth, and the number of seeds whose 90 % interval
#  covers the truth. FOM solves: M once for "off", M per data set for "dev".
#
#  Run from the repository root:   julia -t auto --project=. exploratory/rom_far_offline.jl
#  Environment: OFFLINE_SEEDS (4), OFFLINE_N (50000), OFFLINE_SHIFTS ("0.0,0.3,0.6").
# =============================================================================
ENV["ROM_FAR"] = "none"
include(joinpath(@__DIR__, "..", "rom_far.jl"))

const OFFLINE_SEEDS = 1:parse(Int, get(ENV, "OFFLINE_SEEDS", "4"))
const OFFLINE_N = parse(Int, get(ENV, "OFFLINE_N", "50000"))
const OFFLINE_SHIFTS = parse.(Float64, split(get(ENV, "OFFLINE_SHIFTS", "0.0,0.3,0.6"), ","))
const OFFLINE_SIGMAS = [0.15, 0.3]

function far_offline()
    S = far_setup(); rn = S.rn
    GAMMA = rn.settings.GAMMA
    logprior(θ) = -0.5 * sum(((θ .- S.μ) ./ S.σ_prior) .^ 2)
    misfit(F, v) = sum(abs2(rn.d[ℓ][j, l] - F[ℓ][j, l]) / v[ℓ] + log(π * v[ℓ]) for ℓ in eachindex(svals), (j, l) in FAR_ENTRIES)
    cut(ch) = ch[:, ceil(Int, 0.1 * size(ch, 2)) + 1:end]
    ref = cut(rn.chain_fom); mref, sdref = vec(mean(ref, dims = 2)), vec(std(ref, dims = 2))
    sdlap = sqrt.(diag(rn.Σ_laplace_fom))
    calib(R, θs) = far_calibrate(S, R, θs, [F_fom(S, θ) for θ in θs])
    fmt(v, f) = join([Printf.format(Printf.Format(f), x) for x in v], " ")
    ms(v) = @sprintf("%+.2f±%.2f", mean(v), std(v))
    variants = ["L1"; "L2 γ=½"; ["L2 off $(σc)" for σc in OFFLINE_SIGMAS]; "L2 dev ±3"]
    @printf("%d seeds, %d steps; reference L0: saved FOM chain\n", length(OFFLINE_SEEDS), OFFLINE_N)
    for shift in OFFLINE_SHIFTS
        center = S.θ_true .+ shift .* FAR_DIR
        R = far_rom(S, center)
        θ_map, ok, J = far_map(S, θ -> Fjac_rom(R, θ))
        ok || (println("shift $shift: Gauss–Newton did not converge"); continue)
        Σ_lap = inv(2 * (J' * J)); C = cholesky(Symmetric(Σ_lap)).L
        lp1(θ) = -misfit([rom_data(R, θ, s)[1] for s in svals], rn.σ .^ 2) + logprior(θ)
        res = Vector{Any}(undef, length(OFFLINE_SEEDS))
        Threads.@threads for si in eachindex(OFFLINE_SEEDS)
            seed = OFFLINE_SEEDS[si]; rng = Xoshiro(1000 * seed + 11)
            γs = Vector{Any}(undef, length(variants) - 1)
            γs[1] = fill(GAMMA, length(svals))
            for (k, σc) in enumerate(OFFLINE_SIGMAS)       # once per ROM: draws around the training centre, no data
                γs[1 + k] = calib(R, [center .+ σc .* randn(rng, 3) for _ in 1:FAR_NCAL])
            end
            γs[end] = calib(R, [θ_map + 3.0 * (C * randn(rng, 3)) for _ in 1:FAR_NCAL])   # per data set
            chains = Any[cut(far_rwm(lp1, θ_map, 2.38^2 / 3 * Σ_lap, OFFLINE_N, rng)[1])]
            for γ in γs
                lp2 = θ -> (est = rom_estimate(R, θ); -misfit(est.F1, rn.σ .^ 2 .+ γ .* est.η .^ 2) + logprior(θ))
                pilot, _ = far_rwm(lp2, θ_map, 2.38^2 / 3 * Σ_lap, 5000, rng)
                Σp = cov(pilot[:, 2501:end]')
                push!(chains, cut(far_rwm(lp2, vec(mean(pilot[:, 2501:end], dims = 2)), 2.38^2 / 3 * Σp, OFFLINE_N, rng)[1]))
            end
            res[si] = (; γs, chains)
            flush(stdout)
        end
        println("\n=== shift $shift (ROM n = $(size(R.U, 2)), centre $(round.(center, digits = 3))) ===")
        @printf("  mean γ_ℓ over seeds (ℓ = 1…8, ω = 1 … 1000):\n")
        for (k, name) in enumerate(variants[2:end])
            @printf("    %-12s %s\n", name, join([@sprintf("%.1e", mean(r.γs[k][ℓ] for r in res)) for ℓ in eachindex(svals)], " "))
        end
        @printf("  %-12s %-34s %-34s %-34s %s\n", "", "offset / L0 sd (θ₁ θ₂ θ₃)", "sd / L0 sd", "z of truth", "covers truth (seeds of $(length(OFFLINE_SEEDS)))")
        for (v, name) in enumerate(variants)
            st = [(m = vec(mean(r.chains[v], dims = 2)), s = vec(std(r.chains[v], dims = 2)),
                   cov = [quantile(r.chains[v][i, :], 0.05) ≤ S.θ_true[i] ≤ quantile(r.chains[v][i, :], 0.95) for i in 1:3]) for r in res]
            @printf("  %-12s %-34s %-34s %-34s %s\n", name,
                    join([ms([(x.m[i] - mref[i]) / sdref[i] for x in st]) for i in 1:3], " "),
                    join([ms([x.s[i] / sdref[i] for x in st]) for i in 1:3], " "),
                    join([ms([(S.θ_true[i] - x.m[i]) / x.s[i] for x in st]) for i in 1:3], " "),
                    join([sum(x.cov[i] for x in st) for i in 1:3], "/"))
        end
        flush(stdout)
    end
end
far_offline()
