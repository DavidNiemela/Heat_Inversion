# =============================================================================
#  Data for analysis.tex, part 4: the greedy ROMs of the report (greedy_rom, τ = 0.6 and 0.1) in all
#  the views of analysis_data.jl / analysis_maps.jl / analysis_pairs.jl, on the closed and open domains.
#
#  Greedy training set Ξ as in rom_tolerance.jl and mcmc_inversion.jl: 1000 prior draws N(μ, 0.3² I)
#  (seed 1) and the 8 corners μ ± 3.5·0.3; tolerance η ≤ τ σ_ℓ at every point of Ξ and every data
#  frequency, with σ_ℓ the noise level of the domain's data set.
#  Reuses: results/analysis_data.jls (data, prior, FOM MAP and Laplace covariance), the FOM caches
#  results/rom_error_pair[_open].jls (θ_true, 57 test frequencies) and rom_error_map[_open].jls
#  (slices, 41 test frequencies). Run analysis_data.jl, analysis_maps.jl and analysis_pairs.jl first.
#
#  Run from the repository root:   julia -t auto --project=. analysis/analysis_greedy.jl OUTDIR
#  Writes to OUTDIR, with the ROM keys g6 (τ = 0.6) and g1 (τ = 0.1): an_err_greedy_<dom>.dat,
#  an_theta_greedy_<dom>_<i>.dat, an_map_<dom>_<key>_<i>.dat, an_pair_<dom>_<key>.dat,
#  an_avg_greedy_<dom>.dat, an_post_greedy_<dom>_<i>.dat (on the x grid of an_post_<dom>_<i>.dat)
#  and an_tab_greedy_<dom>.tex.
# =============================================================================

using LinearAlgebra, Printf, Random, Serialization, Statistics
include(joinpath(@__DIR__, "..", "supplementary", "open_boundary", "open_boundary.jl"))   # fd_model; includes forward2d.jl and rom.jl
BLAS.set_num_threads(1)

const OUT = ARGS[1]
const ε = 1e-3
const θ_true = log.(1 .+ c_true)
const TAUS = [(key = "g6", τ = 0.6), (key = "g1", τ = 0.1)]
const ENTRIES = [(j, l) for l in 1:4 for j in 1:l]
const PAIRS = [(i, j) for i in 1:4 for j in i:4]
fl(x) = max(x, 1e-16)
idx_of(ωs) = [findfirst(w -> isapprox(w, v; rtol = 1e-12), ωs) for v in imag.(svals)]

function rom_F1(R, θ)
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
kde(x, g) = (h = 1.06 * std(x) * length(x)^(-1 / 5); [mean(exp.(-((x .- t) ./ h) .^ 2 ./ 2)) / (h * √(2π)) for t in g])
readcol(file, col) = (lines = readlines(file); h = split(lines[1]); c = findfirst(==(col), h);
                      [parse(Float64, split(l)[c]) for l in lines[2:end] if !isempty(strip(l))])

D = deserialize(joinpath(@__DIR__, "..", "results", "analysis_data.jls"))
for (s, dom) in enumerate((:closed, :open))
    if dom == :closed
        m = targets_model(4, 1; method = :projection, basis = :lgl, walls = :robin); L = surface_loads(m); tag = ""
    else
        m = fd_model(open = true, k = 24); L = m.L; tag = "_open"
    end
    d = D[s]; P = d.P
    rngΞ = Xoshiro(1)
    Ξ = [[P.μ .+ P.σ_prior .* randn(rngΞ, 3) for _ in 1:1000];
         vec([P.μ .+ 3.5 .* P.σ_prior .* [a, b, c] for a in (-1, 1), b in (-1, 1), c in (-1, 1)])]
    roms = map(TAUS) do g
        t = @elapsed ((R, hist) = greedy_rom(m, L, Ξ, g.τ .* P.σ; verbose = false))
        @printf("%s greedy τ = %.1f: n = %d, %d FOM solves, %.0f s\n", dom, g.τ, size(R.U, 2), length(hist) - 1, t)
        (; g..., R, n = size(R.U, 2), nsolve = length(hist) - 1)
    end
    name = String(dom)
    # 1. against ω at θ_true, 4. per pair, 5. average (57 test frequencies)
    pf = deserialize(joinpath(@__DIR__, "..", "results", "rom_error_pair$(tag).jls"))
    ωs, Ft = pf.settings.ωs, pf.F[1]
    σω = [ε * maximum(abs, F) for F in Ft]
    E1 = map(roms) do r
        e = rom_estimate(r.R, θ_true; s = im .* ωs)
        (; err = [opnorm(Ft[k] - e.F1[k]) / σω[k] for k in eachindex(ωs)], η = e.η ./ σω,
         Ep = [abs.(Ft[k] - e.F1[k]) ./ σω[k] for k in eachindex(ωs)], Hp = [abs.(e.F2[k] - e.F1[k]) ./ σω[k] for k in eachindex(ωs)])
    end
    open(joinpath(OUT, "an_err_greedy_$name.dat"), "w") do io
        println(io, "w ", join(["e$(r.key) h$(r.key)" for r in roms], " "))
        for k in eachindex(ωs)
            println(io, @sprintf("%.5e ", ωs[k]), join([@sprintf("%.4e %.4e", fl(e.err[k]), fl(e.η[k])) for e in E1], " "))
        end
    end
    for (r, e) in zip(roms, E1)
        open(joinpath(OUT, "an_pair_$(name)_$(r.key).dat"), "w") do io
            println(io, "w ", join(["e$i$j h$i$j" for (i, j) in PAIRS], " "))
            for k in eachindex(ωs)
                println(io, @sprintf("%.5e ", ωs[k]), join([@sprintf("%.4e %.4e", fl(e.Ep[k][i, j]), fl(e.Hp[k][i, j])) for (i, j) in PAIRS], " "))
            end
        end
    end
    open(joinpath(OUT, "an_avg_greedy_$name.dat"), "w") do io
        println(io, "w ", join(["e$(r.key) h$(r.key)" for r in roms], " "))
        for k in eachindex(ωs)
            println(io, @sprintf("%.5e ", ωs[k]), join([@sprintf("%.4e %.4e", fl(mean(e.Ep[k])), fl(mean(e.Hp[k]))) for e in E1], " "))
        end
    end
    # 2. against θᵢ and 3. maps (slices, 41 test frequencies)
    mf = deserialize(joinpath(@__DIR__, "..", "results", "rom_error_map$(tag).jls"))
    ωm, DTH, Fs, Fts = mf.settings.ωs, mf.settings.DTH, mf.F, mf.Ftrue
    σm = [ε * maximum(abs, F) for F in Fts]
    im8 = idx_of(ωm)
    S = map(roms) do r
        err = [zeros(length(DTH), length(ωm)) for _ in 1:3]; η = deepcopy(err)
        for i in 1:3, (a, δ) in enumerate(DTH)
            e = rom_estimate(r.R, θ_true .+ δ .* (1:3 .== i); s = im .* ωm)
            err[i][a, :] = [opnorm(Fs[i][a][k] - e.F1[k]) / σm[k] for k in eachindex(ωm)]
            η[i][a, :] = e.η ./ σm
        end
        (; err, η)
    end
    for i in 1:3
        open(joinpath(OUT, "an_theta_greedy_$(name)_$i.dat"), "w") do io
            println(io, "x ", join(["e$(r.key) h$(r.key)" for r in roms], " "))
            for (a, δ) in enumerate(DTH)
                println(io, @sprintf("%.5f ", θ_true[i] + δ),
                        join([@sprintf("%.4e %.4e", fl(maximum(q.err[i][a, im8])), fl(maximum(q.η[i][a, im8]))) for q in S], " "))
            end
        end
        for (r, q) in zip(roms, S)
            open(joinpath(OUT, "an_map_$(name)_$(r.key)_$i.dat"), "w") do io
                println(io, "lw th z")
                for (a, δ) in enumerate(DTH)
                    for k in eachindex(ωm)
                        println(io, @sprintf("%.5f %.5f %.3f", log10(ωm[k]), θ_true[i] + δ, clamp(log10(fl(q.err[i][a, k])), -11, 3)))
                    end
                    println(io)
                end
            end
        end
    end
    # posterior: L1 chains with the greedy ROMs, from the ROM MAP (Gauss–Newton as analysis_data.jl)
    sd0 = sqrt.(diag(d.Σ_map))
    chains = Vector{Any}(undef, length(roms))
    Threads.@threads for q in eachindex(roms)
        R = roms[q].R
        chains[q] = rwm(θ -> logpost(P, rom_F1(R, θ), θ), d.θ_map, 2.38^2 / 3 * d.Σ_map, 20000, Xoshiro(2000 + q))
    end
    for i in 1:3
        g = readcol(joinpath(OUT, "an_post_$(name)_$i.dat"), "x")
        dens = [kde(c[1][i, :], g) for c in chains]
        open(joinpath(OUT, "an_post_greedy_$(name)_$i.dat"), "w") do io
            println(io, "x ", join([r.key for r in roms], " "))
            for k in eachindex(g)
                println(io, @sprintf("%.6f ", g[k]), join([@sprintf("%.5e", D_[k]) for D_ in dens], " "))
            end
        end
    end
    pid = idx_of(ωs)
    sci(x) = (e = floor(Int, log10(x)); @sprintf("\$%.1f\\cdot10^{%d}\$", x / 10.0^e, e))
    open(joinpath(OUT, "an_tab_greedy_$name.tex"), "w") do io
        for (r, e, c) in zip(roms, E1, chains)
            m_, s_ = vec(mean(c[1], dims = 2)), vec(std(c[1], dims = 2))
            println(io, @sprintf("greedy, \$\\tau=%.1f\$", r.τ), " & ", r.n, " & ", sci(maximum(e.err[pid])), " & ", sci(maximum(e.η[pid])), " & ",
                    join([@sprintf("\$%+.2f\$", z) for z in (m_ .- d.θ_map) ./ sd0], " & "), " & ",
                    join([@sprintf("%.2f", z) for z in s_ ./ sd0], " & "), " \\\\")
            @printf("  %s n = %3d  acc %.2f  max err/σ %.1e  max η/σ %.1e  mean offset/sd %s  sd ratio %s\n", r.key, r.n, c[2],
                    maximum(e.err[pid]), maximum(e.η[pid]), join([@sprintf("%+.2f", z) for z in (m_ .- d.θ_map) ./ sd0], " "),
                    join([@sprintf("%.2f", z) for z in s_ ./ sd0], " "))
        end
    end
end
println("wrote the greedy data to ", OUT)
