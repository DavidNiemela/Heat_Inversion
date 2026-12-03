# =============================================================================
#  Data for the Overleaf note analysis.tex: ROM error, its estimate and the ROM posterior for
#  ROMs trained close to and far from the truth, compressed and uncompressed, on the closed
#  box of the report and on the open domain of supplementary/open_boundary/open_boundary.jl.
#
#  Domains:  closed  targets_model(4, 1; :projection, :lgl, :robin), N = 6561 (the report's)
#            open    fd_model(open = true, k = 24): SBP FD (h = 1/80) with 24 geometric steps
#                    beyond the left, right and bottom walls, u = 0 at their far ends
#  ROMs:     the 7-point cross (centre and ±0.3 in each θᵢ) around
#              close  μ = log(1 + 0.9 c_true) (the prior mean, as in the report)
#              far    θ_true + 0.6 (1,1,1)/√3 (as rom_far.jl)
#            compressed with tol 1e-3 or uncompressed (tol 0), snapshots at the 8 data frequencies
#  Error:    ‖F - F₁‖₂ and η at θ_true on test frequencies ω ∈ [0.3, 3000], in σ(ω) = ε max|F(iω; c_true)|
#  Data:     closed: the data set of mcmc_inversion.jl (noise seed 512); open: the same noise model,
#            F(θ_true) of the open model plus σ_ℓ (randn + i randn)/√2 with Xoshiro(512)
#  Posterior: prior N(μ, 0.3² I) on θ, the misfit of mcmc_inversion.jl (upper triangle of F, complex
#            Gaussian noise); L0 = the FOM Laplace approximation (Gauss–Newton MAP), L1 = random-walk
#            Metropolis with the ROM data F₁ (N_MCMC steps, 10 % burn-in), one chain per ROM, all in parallel
#
#  Run from the repository root:   julia -t auto --project=. analysis/analysis_data.jl OUTDIR [--recompute]
#  (OUTDIR: the Overleaf figures/data folder). Results cached in results/analysis_data.jls.
#  Writes an_err_<dom>.dat, an_post_<dom>_<i>.dat (i = 1, 2, 3) and an_tab_<dom>.tex to OUTDIR.
# =============================================================================

using LinearAlgebra, Printf, Random, Serialization, Statistics
include(joinpath(@__DIR__, "..", "supplementary", "open_boundary", "open_boundary.jl"))   # fd_model; includes forward2d.jl and rom.jl
BLAS.set_num_threads(1)

const OUT = ARGS[1]
const N_MCMC = parse(Int, get(ENV, "AN_N", "20000"))
const ε = 1e-3
const θ_true = log.(1 .+ c_true)
const DIR = [1.0, 1.0, 1.0] / √3
const ENTRIES = [(j, l) for l in 1:4 for j in 1:l]
const ROMS = [(key = "cc", centre = :close, tol = 1e-3), (key = "cu", centre = :close, tol = 0.0),
              (key = "fc", centre = :far, tol = 1e-3), (key = "fu", centre = :far, tol = 0.0)]
# the test frequencies of rom_error_pair.jl, so that its cached FOM data at θ_true are reused
ωs = sort(unique([exp10.(range(log10(0.3), log10(3000), length = 49)); imag.(svals)]))
function cached_Ftrue(tag)
    f = joinpath(@__DIR__, "..", "results", "rom_error_pair$(tag).jls")
    isfile(f) || return nothing
    s = deserialize(f)
    (s.settings.ωs == ωs && s.settings.θs[1] ≈ θ_true) || return nothing
    println("FOM data at θ_true from results/", basename(f))
    return s.F[1]
end

cross(c) = [[c]; [c .+ δ .* (1:3 .== i) for i in 1:3 for δ in (-0.3, 0.3)]]

# Gauss–Newton (as far_map of rom_far.jl) on the stacked residual of the misfit and the prior
function residual(P, Fjac, θ)
    r, J = ComplexF64[], Vector{ComplexF64}[]
    for (ℓ, (F, dF)) in enumerate(Fjac(θ)), (j, l) in ENTRIES
        push!(r, (F[j, l] - P.d[ℓ][j, l]) / P.σ[ℓ])
        push!(J, [dF[i][j, l] * exp(θ[i]) / P.σ[ℓ] for i in 1:3])
    end
    J = permutedims(reduce(hcat, J))
    w = 1 ./ (√2 * P.σ_prior)
    return [real(r); imag(r); (θ - P.μ) .* w], [real(J); imag(J); Diagonal(w)]
end
function gauss_newton(P, Fjac; maxit = 40)
    θ = copy(P.μ)
    for _ in 1:maxit
        r, J = residual(P, Fjac, θ)
        Δ = -(J \ r); θ += Δ
        norm(Δ) < 1e-10 && return θ, inv(2 * (J' * J)), true
    end
    J = residual(P, Fjac, θ)[2]
    return θ, inv(2 * (J' * J)), false
end
fom_jac(m, L, θ) = [(sol.F, [-transpose(sol.U) * (m.Ai[i] * sol.U) for i in 1:3]) for sol in forward_data(L, m.W, m.op(exp.(θ) .- 1))]
rom_jac(R, θ) = [rom_data(R, θ, s) for s in svals]
function rom_F1(R, θ)                      # F₁ at all data frequencies from one eigendecomposition
    c = exp.(θ) .- 1
    λ, V = eigen(Symmetric(R.H0 + sum(c[i] * R.Hi[i] for i in eachindex(c))))
    Y = V' * R.Br
    return [transpose(Y) * (Y ./ (λ .+ s)) for s in svals]
end
function logpost(P, F, θ)
    Φ = 0.0
    for ℓ in eachindex(svals), (j, l) in ENTRIES
        Φ += abs2(P.d[ℓ][j, l] - F[ℓ][j, l]) / P.σ[ℓ]^2
    end
    return -Φ - 0.5 * sum(((θ .- P.μ) ./ P.σ_prior) .^ 2)
end
function rwm(lp, θ0, Σ, N, rng)
    C = cholesky(Symmetric(Σ)).L
    θ, l = copy(θ0), lp(θ0)
    ch, nacc = zeros(3, N), 0
    for k in 1:N
        θp = θ + C * randn(rng, 3); lpp = lp(θp)
        if log(rand(rng)) < lpp - l
            θ, l, nacc = θp, lpp, nacc + 1
        end
        ch[:, k] = θ
    end
    return ch[:, N ÷ 10 + 1:end], nacc / N
end

# ---- per domain: model, data, FOM posterior, ROMs, errors ---------------------------------------
function setup(dom)
    if dom == :closed
        m = targets_model(4, 1; method = :projection, basis = :lgl, walls = :robin); L = surface_loads(m)
        runs = filter(r -> hasproperty(r, :chain_rom2), Any[deserialize(joinpath(@__DIR__, "..", "results", "mcmc_inversion.jls"))...])
        rn = runs[argmax([r.computed for r in runs])]
        P = (; d = rn.d, σ = rn.σ, μ = rn.settings.μ, σ_prior = rn.settings.σ_prior)
        chain_fom = rn.chain_fom
    else
        m = fd_model(open = true, k = 24); L = m.L
        Ftrue = [sol.F for sol in forward_data(L, m.W, m.op(c_true))]
        σℓ = [ε * maximum(abs, F) for F in Ftrue]
        rng = Xoshiro(512)
        d = [Ftrue[ℓ] + σℓ[ℓ] * (randn(rng, 4, 4) + im * randn(rng, 4, 4)) / √2 for ℓ in eachindex(svals)]
        P = (; d, σ = σℓ, μ = log.(1 .+ 0.9 .* c_true), σ_prior = fill(0.3, 3))
        chain_fom = nothing
    end
    θ_map, Σ_map, ok = gauss_newton(P, θ -> fom_jac(m, L, θ))
    ok || @warn "$dom: FOM Gauss–Newton did not converge"
    @printf("%s: N = %d, FOM MAP %s, sd %s\n", dom, size(L, 1), round.(θ_map, digits = 4), round.(sqrt.(diag(Σ_map)), digits = 4))
    # FOM data along the test frequencies at θ_true
    Ft = cached_Ftrue(dom == :closed ? "" : "_open")
    if Ft === nothing
        A = m.op(c_true)
        Ft = Vector{Matrix{ComplexF64}}(undef, length(ωs))
        Threads.@threads for k in eachindex(ωs)
            Ft[k] = transpose(L) * solve_shifted(A, m.W, L, im * ωs[k])[1]
        end
    end
    σω = [ε * maximum(abs, F) for F in Ft]
    centres = Dict(:close => P.μ, :far => θ_true .+ 0.6 .* DIR)
    Z = Dict(c => rom_snapshots(m, L, cross(centres[c])) for c in (:close, :far))
    roms = map(ROMS) do r
        R = build_rom(m, L, cross(centres[r.centre]); tol = r.tol, Z = Z[r.centre])
        e = rom_estimate(R, θ_true; s = im .* ωs)
        err = [opnorm(Ft[k] - e.F1[k]) / σω[k] for k in eachindex(ωs)]
        η = e.η ./ σω
        θr, Σr, okr = gauss_newton(P, θ -> rom_jac(R, θ))
        okr || @warn "$dom $(r.key): ROM Gauss–Newton did not converge"
        (; r..., R, n = size(R.U, 2), err, η, θr, Σr)
    end
    return (; dom, N = size(L, 1), P, θ_map, Σ_map, chain_fom, σω, roms)
end

file = joinpath(@__DIR__, "..", "results", "analysis_data.jls")
if isfile(file) && !("--recompute" in ARGS)
    D = deserialize(file)
    println("loaded results/analysis_data.jls")
else
    t0 = time()
    S = [setup(dom) for dom in (:closed, :open)]
    @printf("setup: %.0f s; chains: %d × %d steps in parallel ...\n", time() - t0, 2 * length(ROMS), N_MCMC)
    jobs = [(s, r) for s in eachindex(S) for r in eachindex(ROMS)]
    chains = Vector{Any}(undef, length(jobs))
    # the closed-box far uncompressed L1 chain exists (exploratory/rom_far_plot.jl, FAR_PLOT_TOL=0:
    # same data, prior and ROM, 40000 steps)
    fu_file = joinpath(@__DIR__, "..", "results", "rom_far_plot_tol0.jls")
    reuse = isfile(fu_file) ? deserialize(fu_file) : nothing
    t1 = time()
    @sync for (q, (s, r)) in enumerate(jobs)
        if S[s].dom == :closed && ROMS[r].key == "fu" && reuse !== nothing && reuse.shift == 0.6
            chains[q] = (reuse.models[2][2], NaN)
            println("closed fu: L1 chain from results/rom_far_plot_tol0.jls")
            continue
        end
        Threads.@spawn begin
            P, rom = S[s].P, S[s].roms[r]
            chains[q] = rwm(θ -> logpost(P, rom_F1(rom.R, θ), θ), rom.θr, 2.38^2 / 3 * rom.Σr, N_MCMC, Xoshiro(1000 + q))
        end
    end
    @printf("chains: %.0f s\n", time() - t1)
    D = map(eachindex(S)) do s
        roms = [(; (k => v for (k, v) in pairs(S[s].roms[r]) if k != :R)..., chain = chains[(s - 1) * length(ROMS) + r][1],
                 acc = chains[(s - 1) * length(ROMS) + r][2]) for r in eachindex(ROMS)]
        (; S[s].dom, S[s].N, S[s].P, S[s].θ_map, S[s].Σ_map, S[s].chain_fom, S[s].σω, roms)
    end
    serialize(file, D)
end

# ---- outputs for pgfplots -------------------------------------------------------------------------
mkpath(OUT)
fl(x) = max(x, 1e-16)
kde(x, g) = (h = 1.06 * std(x) * length(x)^(-1 / 5); [mean(exp.(-((x .- t) ./ h) .^ 2 ./ 2)) / (h * √(2π)) for t in g])
for d in D
    tag = String(d.dom)
    open(joinpath(OUT, "an_err_$tag.dat"), "w") do io
        println(io, "w ", join(["e$(r.key) h$(r.key)" for r in d.roms], " "))
        for k in eachindex(ωs)
            println(io, @sprintf("%.5e ", ωs[k]), join([@sprintf("%.4e %.4e", fl(r.err[k]), fl(r.η[k])) for r in d.roms], " "))
        end
    end
    sd0 = sqrt.(diag(d.Σ_map))
    for i in 1:3
        lo = minimum([d.θ_map[i] - 4.5 * sd0[i]; [quantile(r.chain[i, :], 0.001) for r in d.roms]])
        hi = maximum([d.θ_map[i] + 4.5 * sd0[i]; [quantile(r.chain[i, :], 0.999) for r in d.roms]])
        g = range(lo, hi, length = 300)
        p0 = exp.(-((g .- d.θ_map[i]) ./ sd0[i]) .^ 2 ./ 2) ./ (sd0[i] * √(2π))
        dens = [kde(r.chain[i, :], g) for r in d.roms]
        open(joinpath(OUT, "an_post_$(tag)_$i.dat"), "w") do io
            println(io, "x L0 ", join([r.key for r in d.roms], " "))
            for k in eachindex(g)
                println(io, @sprintf("%.6f %.5e ", g[k], p0[k]), join([@sprintf("%.5e", D_[k]) for D_ in dens], " "))
            end
        end
    end
    # table: n, max error and η at θ_true over the data frequencies, posterior mean offset and sd ratio
    idata = [findfirst(w -> isapprox(w, v; rtol = 1e-12), ωs) for v in imag.(svals)]
    name = Dict("cc" => "close, compressed", "cu" => "close, uncompressed", "fc" => "far, compressed", "fu" => "far, uncompressed")
    open(joinpath(OUT, "an_tab_$tag.tex"), "w") do io
        for r in d.roms
            m_, s_ = vec(mean(r.chain, dims = 2)), vec(std(r.chain, dims = 2))
            sci(x) = (e = floor(Int, log10(x)); @sprintf("\$%.1f\\cdot10^{%d}\$", x / 10.0^e, e))
            println(io, name[r.key], " & ", r.n, " & ", sci(maximum(r.err[idata])), " & ", sci(maximum(r.η[idata])), " & ",
                    join([@sprintf("\$%+.2f\$", z) for z in (m_ .- d.θ_map) ./ sd0], " & "), " & ",
                    join([@sprintf("%.2f", z) for z in s_ ./ sd0], " & "), " \\\\")
        end
    end
    @printf("\n%s (N = %d): FOM MAP %s, sd %s\n", tag, d.N, round.(d.θ_map, digits = 4), round.(sd0, digits = 4))
    if d.chain_fom !== nothing
        c0 = d.chain_fom[:, size(d.chain_fom, 2) ÷ 10 + 1:end]
        @printf("  saved FOM chain vs Laplace: mean offset/sd %s, sd ratio %s\n",
                join([@sprintf("%+.2f", z) for z in (vec(mean(c0, dims = 2)) .- d.θ_map) ./ sd0], " "),
                join([@sprintf("%.2f", z) for z in vec(std(c0, dims = 2)) ./ sd0], " "))
    end
    for r in d.roms
        @printf("  %s n = %3d  acc %.2f  max err/σ %.1e  max η/σ %.1e  ROM MAP offset/sd %s  chain mean offset/sd %s  sd ratio %s\n",
                r.key, r.n, r.acc, maximum(r.err[idata]), maximum(r.η[idata]),
                join([@sprintf("%+.2f", z) for z in (r.θr .- d.θ_map) ./ sd0], " "),
                join([@sprintf("%+.2f", z) for z in (vec(mean(r.chain, dims = 2)) .- d.θ_map) ./ sd0], " "),
                join([@sprintf("%.2f", z) for z in vec(std(r.chain, dims = 2)) ./ sd0], " "))
    end
end
println("\nwrote an_err_*.dat, an_post_*_*.dat, an_tab_*.tex to ", OUT)
