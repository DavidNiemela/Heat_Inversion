# =============================================================================
#  Shared setup of the Section 4 scripts (rom_tolerance_posterior.jl, rom_l1l2.jl,
#  rom_calibration.jl, noise_coverage.jl, export_figdata.jl), which include this file with
#  ENV["ROM_FAR"] = "none" so that only its functions are loaded:
#    far_setup      the data set, the truth and the FOM posterior π₀ (MAP, Laplace, chain)
#                   from the latest run in results/mcmc_inversion.jls; run mcmc_inversion.jl first
#    far_rom        the 7-point cross ROM around a given centre
#    far_map, far_rwm, far_calibrate, F_fom, Fjac_rom, ...   MAP, sampler, γ_ℓ calibration, data
#
#  Run as a script, it is a stress test of the ROM posterior that is not in the report: train
#  the ROM far from where the posterior lives.
#
#  The data, the noise and the FOM posterior (MAP, Laplace) are those of the latest run in
#  results/mcmc_inversion.jls. The ROM is a small fixed-points ROM (build_rom) trained on a
#  cross of 7 points (center and ±0.3 in each θᵢ) around a center that is displaced from
#  θ_true by `shift` in θ along DIRECTION. The posterior stays near θ_true, so a larger
#  shift means the ROM extrapolates there.
#
#  Stage 1 (sweep): for each shift, the ROM error at the FOM's MAP in units of σ (true
#  error and η), and the MAP of the ROM against that of the FOM, in FOM posterior sd.
#
#  Run from this folder:   julia -t auto --project=. rom_far.jl
#  Env: FAR_TOL (the ROM truncation, default 3e-2; also the default of the scripts that include
#  this file), ROM_FAR (sweep, mcmc or all). The control of report Section 4.6 (the far ROM at
#  shift 0.6 for tol 3e-2, 1e-2, 1e-3, 1e-4) is the shift 0.6 row of
#      for tol in 3e-2 1e-2 1e-3 1e-4; do FAR_TOL=$tol ROM_FAR=sweep julia -t auto --project=. rom_far.jl; done
#  far_setup(seed) also gives other noise draws of the same noise model (used by rom_l1l2.jl with
#  env NOISE_SEEDS); this script itself uses the data set of mcmc_inversion.jl (seed 512).
# =============================================================================

using LinearAlgebra, Printf, Random, Serialization, Statistics
include("forward2d.jl")   # model, heaters, svals, forward_data
include("rom.jl")         # build_rom, rom_data, rom_estimate

const FAR_TOL    = parse(Float64, get(ENV, "FAR_TOL", "3e-2"))   # ROM truncation (n ≈ 30); 0 keeps every snapshot
const FAR_SHIFTS = [0.0, 0.3, 0.6, 1.0, 1.5, 2.0, 3.0]
const FAR_DIR    = [1.0, 1.0, 1.0] / √3          # direction of the displacement in θ
const FAR_ENTRIES = [(j, l) for l in 1:4 for j in 1:l]   # upper triangle j ≤ l (F is symmetric)

cfun(θ) = exp.(θ) .- 1

# Noise seeds of the data sets for scripts that loop over noise draws (env NOISE_SEEDS: "512",
# "512:521" or "512,515"; 512 is the data set of mcmc_inversion.jl).
const NOISE_SEEDS = (s = get(ENV, "NOISE_SEEDS", "512");
                     occursin(":", s) ? collect(range(parse.(Int, split(s, ":"))...)) : parse.(Int, split(s, ",")))

# The data set of noise seed `seed` and its FOM posterior. For the seed of the latest run in
# results/mcmc_inversion.jls (512): that run, with its saved FOM chain. For another seed: a new
# noise draw of the same noise model (noisy_data in mcmc_inversion.jl; σ_ℓ = ε max|F_true(s_ℓ)|
# does not depend on the draw), its FOM MAP and Laplace covariance (Gauss–Newton from μ) and, as
# L0's samples, 20000 independent draws from that Laplace approximation (there is no FOM chain
# for these data sets). S.l0 says which reference is used.
function far_setup(seed = 512)
    m = targets_model(4, 1; method = :projection, basis = :lgl, walls = :robin)
    L = surface_loads(m)
    file = joinpath(@__DIR__, "results", "mcmc_inversion.jls")
    runs = filter(r -> hasproperty(r, :chain_rom2), Any[deserialize(file)...])
    rn = runs[argmax([r.computed for r in runs])]
    S = (; m, L, rn, θ_true = log.(1 .+ c_true), μ = rn.settings.μ, σ_prior = rn.settings.σ_prior)
    seed == rn.settings.SEED && return merge(S, (; seed, l0 = "saved FOM chain of mcmc_inversion.jl"))
    d = far_data(rn, seed)
    Sd = merge(S, (; rn = (; rn.settings, rn.computed, d, rn.σ)))
    θ_map, ok, J = far_map(Sd, θ -> Fjac_fom(Sd, θ))
    ok || @warn "the FOM Gauss–Newton did not converge for noise seed $seed"
    Σ = inv(2 * (J' * J))
    chain_fom = θ_map .+ cholesky(Symmetric(Σ)).L * randn(Xoshiro(seed), 3, 20000)
    l0 = "FOM Laplace approximation (20000 independent draws; no FOM chain for this data set)"
    return merge(S, (; rn = (; rn.settings, rn.computed, d, rn.σ, θ_map_fom = θ_map, Σ_laplace_fom = Σ, chain_fom), seed, l0))
end

# noisy data of noise seed `seed`: the draws of noisy_data(d_true, ε, Xoshiro(seed)) in mcmc_inversion.jl
far_data(rn, seed) = (rng = Xoshiro(seed);
                      [rn.settings.d_true[ℓ] + rn.σ[ℓ] * (randn(rng, 4, 4) + im * randn(rng, 4, 4)) / √2 for ℓ in eachindex(svals)])

# output file for data set `seed`: the usual path for seed 512, else results/seeds/<name>_seed<seed>.<ext>
function far_out(file, seed)
    seed == 512 && return file
    dir = joinpath(@__DIR__, "results", "seeds")
    mkpath(dir)
    base, ext = splitext(basename(file))
    return joinpath(dir, "$(base)_seed$(seed)$(ext)")
end

# ROM trained on the cross around `center`
function far_rom(S, center; tol = FAR_TOL)
    θ_train = [center]
    for i in 1:3, δ in (-0.3, 0.3)
        push!(θ_train, center .+ δ .* (1:3 .== i))
    end
    return build_rom(S.m, S.L, θ_train; tol)
end

F_fom(S, θ) = [sol.F for sol in forward_data(S.L, S.m.W, S.m.op(cfun(θ)))]
Fjac_fom(S, θ) = [(sol.F, [-transpose(sol.U) * (S.m.Ai[i] * sol.U) for i in 1:3])      # as in mcmc_inversion.jl
                  for sol in forward_data(S.L, S.m.W, S.m.op(cfun(θ)))]
Fjac_rom(R, θ) = [rom_data(R, θ, s) for s in svals]

# stacked residual and Jacobian for Gauss–Newton, as in mcmc_inversion.jl (§5)
function far_residual(S, Fjac, θ)
    d, σ = S.rn.d, S.rn.σ
    r, J = ComplexF64[], Vector{ComplexF64}[]
    for (ℓ, (F, dF)) in enumerate(Fjac(θ))
        for (j, l) in FAR_ENTRIES
            push!(r, (F[j, l] - d[ℓ][j, l]) / σ[ℓ])
            push!(J, [dF[i][j, l] * exp(θ[i]) / σ[ℓ] for i in 1:3])
        end
    end
    J = permutedims(reduce(hcat, J))
    w = 1 ./ (√2 * S.σ_prior)
    return [real(r); imag(r); (θ - S.μ) .* w], [real(J); imag(J); Diagonal(w)]
end

# Gauss–Newton from the prior mean, silently. Returns (θ_map, converged, J at θ_map)
function far_map(S, Fjac; maxit = 30)
    θ = copy(S.μ)
    for _ in 1:maxit
        r, J = far_residual(S, Fjac, θ)
        Δθ = -(J \ r)
        θ += Δθ
        norm(Δθ) < 1e-10 && return θ, true, J
    end
    return θ, false, far_residual(S, Fjac, θ)[2]
end

function far_sweep()
    S = far_setup()
    rn = S.rn
    θ_fom, Σ = rn.θ_map_fom, rn.Σ_laplace_fom
    sd = sqrt.(diag(Σ))
    Ff = F_fom(S, θ_fom)
    @printf("FOM MAP: θ = %s  (truth %s),  sd = %s\n", round.(θ_fom, digits = 4), round.(S.θ_true, digits = 4), round.(sd, digits = 4))
    @printf("ROM: build_rom, tol = %.0e, cross ±0.3 around  θ_true + shift·(1,1,1)/√3\n\n", FAR_TOL)
    @printf("  %5s  %4s  %11s  %11s  %9s  %9s   %s\n", "shift", "n", "max err/σ", "max η/σ", "ROM MAP", "|Δ|/sd", "Δθ/sd per target")
    for shift in FAR_SHIFTS
        R = far_rom(S, S.θ_true .+ shift .* FAR_DIR)
        est = rom_estimate(R, θ_fom)
        err = [opnorm(Ff[ℓ] - est.F1[ℓ]) / rn.σ[ℓ] for ℓ in eachindex(svals)]
        η = est.η ./ rn.σ
        θ_rom, ok, _ = far_map(S, θ -> Fjac_rom(R, θ))
        Δ = θ_rom - θ_fom
        @printf("  %5.1f  %4d  %11.2e  %11.2e  %9s  %9.2f   %s\n", shift, size(R.U, 2), maximum(err), maximum(η),
                ok ? "converged" : "no conv.", sqrt(Δ' * (Σ \ Δ)), join([@sprintf("%+.2f", z) for z in Δ ./ sd], " "))
    end
end

# ---- Stage 2: chains L1 and L2 for a ROM trained far away, against the FOM posterior ----------
#  The reference L0 is the saved FOM chain (same data and prior) and the FOM Laplace
#  approximation, which has no sampling noise. For each shift: mean and sd of θᵢ of L1 and
#  L2, as the offset from the FOM posterior mean in FOM sd, the ratio of sds, and the
#  z-score of the truth, (θ_true - mean)/sd, which is ≈ N(0,1)-sized for a calibrated posterior.

const FAR_SHIFTS_MCMC = [0.0, 0.3, 0.6]
const FAR_N = 20000
const FAR_NCAL = 100                  # FOM solves for the calibration of γ_ℓ
const FAR_CAL_SCALES = [3.0, 8.0]     # calibration region: L1's MAP ± scale Laplace sd

# γ_ℓ = mean |F - F₁|² (over points and entries) / mean η_ℓ² (over points), per frequency ℓ
function far_calibrate(S, R, θs, Fs)
    est = [rom_estimate(R, θ) for θ in θs]
    return [mean(abs2(Fs[k][ℓ][j, l] - est[k].F1[ℓ][j, l]) for k in eachindex(θs), (j, l) in FAR_ENTRIES) /
            mean(est[k].η[ℓ]^2 for k in eachindex(θs)) for ℓ in eachindex(svals)]
end

function far_rwm(logpost, θ0, Σprop, N, rng)       # random-walk Metropolis, as rwm in mcmc_inversion.jl
    C = cholesky(Symmetric(Σprop)).L
    θ, lp = copy(θ0), logpost(θ0)
    chain, nacc = zeros(3, N), 0
    for i in 1:N
        θp = θ + C * randn(rng, 3)
        lpp = logpost(θp)
        if log(rand(rng)) < lpp - lp
            θ, lp, nacc = θp, lpp, nacc + 1
        end
        chain[:, i] = θ
    end
    return chain, nacc / N
end

function far_mcmc(shifts = FAR_SHIFTS_MCMC; N = FAR_N)
    S = far_setup(); rn = S.rn
    GAMMA = rn.settings.GAMMA
    logprior(θ) = -0.5 * sum(((θ .- S.μ) ./ S.σ_prior) .^ 2)
    function misfit(F, v)                            # Σ |d - F|² / v_ℓ (+ log π v_ℓ if `logv`)
        Φ = 0.0
        for ℓ in eachindex(svals), (j, l) in FAR_ENTRIES
            Φ += abs2(rn.d[ℓ][j, l] - F[ℓ][j, l]) / v[ℓ] + log(π * v[ℓ])
        end
        return Φ
    end
    cut(ch) = ch[:, ceil(Int, 0.1 * size(ch, 2)) + 1:end]
    ref = cut(rn.chain_fom)
    sdref = sqrt.(diag(rn.Σ_laplace_fom))
    @printf("reference L0: saved FOM chain, mean θ = %s, sd = %s;  truth θ = %s\n", round.(vec(mean(ref, dims = 2)), digits = 4),
            round.(vec(std(ref, dims = 2)), digits = 4), round.(S.θ_true, digits = 4))
    @printf("\n  %-5s %-8s %-4s  %-26s %-26s %-26s %-18s\n", "shift", "", "acc", "mean offset / FOM sd", "sd / FOM sd", "z of truth", "90 % covers truth")
    row(shift, name, acc, ch) = @printf("  %-5.1f %-8s %-4.2f  %-26s %-26s %-26s %-18s\n", shift, name, acc,
            join([@sprintf("%+.2f", z) for z in (vec(mean(ch, dims = 2)) .- vec(mean(ref, dims = 2))) ./ sdref], " "),
            join([@sprintf("%.2f", z) for z in vec(std(ch, dims = 2)) ./ sdref], " "),
            join([@sprintf("%+.1f", z) for z in (S.θ_true .- vec(mean(ch, dims = 2))) ./ vec(std(ch, dims = 2))], " "),
            join([(quantile(ch[i, :], 0.05) ≤ S.θ_true[i] ≤ quantile(ch[i, :], 0.95)) ? "yes" : "no" for i in 1:3], " "))
    row(NaN, "L0", NaN, ref)
    for shift in shifts
        R = far_rom(S, S.θ_true .+ shift .* FAR_DIR)
        θ_map, ok, J = far_map(S, θ -> Fjac_rom(R, θ))
        ok || (@printf("  %-5.1f the ROM's Gauss–Newton did not converge, skipped\n", shift); continue)
        Σ_lap = inv(2 * (J' * J))
        rng = Xoshiro(512)
        # L1: constant variance σ², so the log(π v) terms in `misfit` are constants and drop out
        lp1(θ) = -misfit([rom_data(R, θ, s)[1] for s in svals], rn.σ .^ 2) + logprior(θ)
        ch1, acc1 = far_rwm(lp1, θ_map, 2.38^2 / 3 * Σ_lap, N, rng)
        row(shift, "L1", acc1, cut(ch1))
        # L2 with γ = ½ and with γ_ℓ calibrated (as calibrate_gamma in exploratory/mcmc_inversion0.jl) on FAR_NCAL
        # FOM solves at points θ_map(L1) + scale · Laplace sd of L1, for each scale in FAR_CAL_SCALES
        variants = [("L2 γ=½", fill(GAMMA, length(svals)))]
        for scale in FAR_CAL_SCALES
            C = cholesky(Symmetric(Σ_lap)).L
            rngc = Xoshiro(3)
            θcal = [θ_map + scale * (C * randn(rngc, 3)) for _ in 1:FAR_NCAL]
            γ = far_calibrate(S, R, θcal, [F_fom(S, θ) for θ in θcal])
            @printf("  shift %.1f, calibration at ±%g sd: γ_ℓ = %s\n", shift, scale, join([@sprintf("%.1e", g) for g in γ], " "))
            push!(variants, ("L2 cal$(round(Int, scale))", γ))
        end
        for (name, γ) in variants
            lp2 = let γ = γ                               # closure over this variant's γ_ℓ
                θ -> (est = rom_estimate(R, θ); -misfit(est.F1, rn.σ .^ 2 .+ γ .* est.η .^ 2) + logprior(θ))
            end
            # L2 can be much wider than the Laplace of L1: adapt the proposal from a pilot chain
            pilot, _ = far_rwm(lp2, θ_map, 2.38^2 / 3 * Σ_lap, 3000, rng)
            ch2, acc2 = far_rwm(lp2, vec(mean(pilot[:, 1500:end], dims = 2)), 2.38^2 / 3 * cov(pilot[:, 1500:end]'), N, rng)
            row(shift, name, acc2, cut(ch2))
        end
    end
end

stage = get(ENV, "ROM_FAR", "all")
stage in ("sweep", "all") && far_sweep()
stage in ("mcmc", "all") && (println(); far_mcmc())
