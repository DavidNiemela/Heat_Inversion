# =============================================================================
#  Data for analysis.tex, part 6: L2 posteriors with a calibrated estimate for the coarsely
#  compressed cross ROMs (tol 3e-2, close and far), on the closed and open domains.
#
#    L2:  |d - F₁|² / v_ℓ + log(π v_ℓ),   v_ℓ(θ) = σ_ℓ² + γ_ℓ η_ℓ(θ)²
#
#  γ_ℓ per data frequency from FOM solves at calibration points θ_k, fitted per entry:
#    γ_ℓ = mean_{k, j≤l} |F_jl - F₁,jl|² / mean_k η_ℓ²     (as far_calibrate in rom_far.jl)
#  with two calibration sets: the 7 training points of the ROM (Et), 20 prior draws (Ep, Xoshiro(2)).
#  Chains: L1, L2 Et, Ep for each ROM; random-walk Metropolis, two adaptive pilots of 4000 steps,
#  then 20000 steps (10 % burn-in). Data and FOM posterior: results/analysis_data.jls.
#
#  Run from the repository root:   julia -t auto --project=. analysis/analysis_l2.jl OUTDIR
#  Writes to OUTDIR: an_l2post_<dom>_<i>.dat (x, L0, and <c><key> for c = c (close), f (far) and
#  key = L1, Et, Ep; kernel density estimates), an_l2tab_<dom>.tex (table rows) and
#  an_l2gam_<dom>.tex (rows of √γ_ℓ). Chains in results/analysis_l2.jls.
# =============================================================================

using LinearAlgebra, Printf, Random, Serialization, Statistics
include(joinpath(@__DIR__, "..", "supplementary", "open_boundary", "open_boundary.jl"))   # fd_model; includes forward2d.jl and rom.jl
BLAS.set_num_threads(1)

const OUT = ARGS[1]
const θ_true = log.(1 .+ c_true)
const DIR = [1.0, 1.0, 1.0] / √3
const ENTRIES = [(j, l) for l in 1:4 for j in 1:l]
const KEYS = [:L1, :Et, :Ep]
cross(c) = [[c]; [c .+ δ .* (1:3 .== i) for i in 1:3 for δ in (-0.3, 0.3)]]
kde(x, g) = (h = 1.06 * std(x) * length(x)^(-1 / 5); [mean(exp.(-((x .- t) ./ h) .^ 2 ./ 2)) / (h * √(2π)) for t in g])
tex(x) = (e = floor(Int, log10(abs(x))); @sprintf("%.1f\\cdot10^{%d}", x / 10.0^e, e))

function rwm(lp, θ0, Σp, N, rng)
    C = cholesky(Symmetric(Σp)).L
    θ, l = copy(θ0), lp(θ0); ch = zeros(3, N); nacc = 0
    for k in 1:N
        θp = θ + C * randn(rng, 3); lpp = lp(θp)
        if log(rand(rng)) < lpp - l
            θ, l, nacc = θp, lpp, nacc + 1
        end
        ch[:, k] = θ
    end
    return ch, nacc / N
end
function sample(lp, θ0, Σ, rng)
    Σp, θs = 2.38^2 / 3 * Σ, θ0
    for _ in 1:2
        pil, _ = rwm(lp, θs, Σp, 4000, rng)
        tail = pil[:, 2001:end]
        θs, Σp = vec(mean(tail, dims = 2)), 2.38^2 / 3 * cov(tail') + 1e-12I
    end
    ch, acc = rwm(lp, θs, Σp, 20000, rng)
    return ch[:, 2001:end], acc
end

alld = deserialize(joinpath(@__DIR__, "..", "results", "analysis_data.jls"))
saved = Dict()
for (di, dom) in enumerate((:closed, :open))
    if dom == :closed
        m = targets_model(4, 1; method = :projection, basis = :lgl, walls = :robin); L = surface_loads(m)
    else
        m = fd_model(open = true, k = 24); L = m.L
    end
    D = alld[di]; P, θ_map, Σ = D.P, D.θ_map, D.Σ_map
    sd = sqrt.(diag(Σ))
    logprior(θ) = -0.5 * sum(((θ .- P.μ) ./ P.σ_prior) .^ 2)
    function misfit(F, v)
        Φ = 0.0
        for ℓ in eachindex(svals), (j, l) in ENTRIES
            Φ += abs2(P.d[ℓ][j, l] - F[ℓ][j, l]) / v[ℓ] + log(π * v[ℓ])
        end
        return Φ
    end
    centres = Dict(:c => P.μ, :f => θ_true .+ 0.6 .* DIR)
    roms = Dict(c => build_rom(m, L, cross(centres[c]); tol = 3e-2) for c in (:c, :f))
    rng = Xoshiro(2)
    θprior = [P.μ .+ P.σ_prior .* randn(rng, 3) for _ in 1:20]
    pts = unique([θprior; cross(centres[:c]); cross(centres[:f])])
    Fc = Dict(zip(pts, fetch.([Threads.@spawn [s.F for s in forward_data(L, m.W, m.op(exp.(θ) .- 1))] for θ in pts])))
    γ = Dict()
    for c in (:c, :f), (s, cal) in ((:t, cross(centres[c])), (:p, θprior))
        est = [rom_estimate(roms[c], θ) for θ in cal]
        γ[(c, Symbol(:E, s))] = [mean(abs2(Fc[θ][ℓ][j, l] - e.F1[ℓ][j, l]) for (θ, e) in zip(cal, est), (j, l) in ENTRIES) /
                                 mean(e.η[ℓ]^2 for e in est) for ℓ in eachindex(svals)]
    end
    runs = [(c, k) for c in (:c, :f) for k in KEYS]
    out = Vector{Any}(undef, length(runs))
    Threads.@threads for q in eachindex(runs)
        c, k = runs[q]; R = roms[c]
        lp = k == :L1 ? (θ -> -misfit(rom_estimate(R, θ).F1, P.σ .^ 2) + logprior(θ)) :
             (θ -> (e = rom_estimate(R, θ); -misfit(e.F1, P.σ .^ 2 .+ γ[(c, k)] .* e.η .^ 2) + logprior(θ)))
        # seeds of the chains in analysis.tex (computed together with two more L2 variants per ROM, since removed)
        ch, acc = sample(lp, θ_map, Σ, Xoshiro(400 + (c == :c ? 0 : 5) + findfirst(==(k), KEYS)))
        out[q] = (; c, k, ch, acc, n = size(R.U, 2))
    end
    saved[dom] = (; out, γ, θ_map, Σ)
    serialize(joinpath(@__DIR__, "..", "results", "analysis_l2.jls"), saved)

    # densities
    for i in 1:3
        lo = minimum([θ_map[i] - 4.5sd[i]; [quantile(o.ch[i, :], 0.002) for o in out]])
        hi = maximum([θ_map[i] + 4.5sd[i]; [quantile(o.ch[i, :], 0.998) for o in out]])
        g = range(lo, hi, length = 300)
        cols = [[exp.(-((g .- θ_map[i]) ./ sd[i]) .^ 2 ./ 2) ./ (sd[i] * √(2π))]; [kde(o.ch[i, :], g) for o in out]]
        open(joinpath(OUT, "an_l2post_$(dom)_$i.dat"), "w") do io
            println(io, "x L0 ", join(["$(o.c)$(o.k)" for o in out], " "))
            for a in eachindex(g)
                println(io, @sprintf("%.6f ", g[a]), join([@sprintf("%.5e", max(col[a], 1e-30)) for col in cols], " "))
            end
        end
    end
    # table rows
    name = Dict(:c => "close", :f => "far")
    lik = Dict(:L1 => "\$L_1\$", :Et => "\$L_2\$, training points", :Ep => "\$L_2\$, prior draws")
    open(joinpath(OUT, "an_l2tab_$dom.tex"), "w") do io
        for (q, o) in enumerate(out)
            mn, s, C = vec(mean(o.ch, dims = 2)), vec(std(o.ch, dims = 2)), cov(o.ch')
            mah = sqrt((θ_map - mn)' * (C \ (θ_map - mn)))
            q == length(KEYS) + 1 && println(io, "\\midrule")
            println(io, (o.k == :L1 ? "$(name[o.c]) ($(o.n))" : ""), " & ", lik[o.k], " & ",
                    join([@sprintf("\$%+.2f\$", z) for z in (mn .- θ_map) ./ sd], " & "), " & ",
                    join([@sprintf("%.2f", z) for z in s ./ sd], " & "), " & ", @sprintf("%.2f", mah), " \\\\")
            @printf("%s %-6s %-3s acc %.2f  offset %s  sd %s  Mahalanobis %.2f\n", dom, name[o.c], o.k, o.acc,
                    join([@sprintf("%+.2f", z) for z in (mn .- θ_map) ./ sd], " "), join([@sprintf("%.2f", z) for z in s ./ sd], " "), mah)
        end
    end
    open(joinpath(OUT, "an_l2gam_$dom.tex"), "w") do io
        for c in (:c, :f), k in (:Et, :Ep)
            e = rom_estimate(roms[c], θ_map)
            c == :f && k == :Et && println(io, "\\midrule")
            calname = Dict(:Et => "training points", :Ep => "prior draws")
            println(io, (k == :Et ? name[c] : ""), " & ", calname[k], " & ",
                    join(["\$" * tex(sqrt(x)) * "\$" for x in γ[(c, k)]], " & "), " & ",
                    @sprintf("%.2g", maximum(sqrt.(γ[(c, k)]) .* e.η ./ P.σ)), " \\\\")
        end
    end
end
serialize(joinpath(@__DIR__, "..", "results", "analysis_l2.jls"), saved)
println("wrote the L2 data to ", OUT)
