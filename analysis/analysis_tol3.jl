# =============================================================================
#  Data for analysis.tex, part 5: the coarsely compressed cross ROMs (tol 3e-2, as in rom_far.jl)
#  trained close (around μ) and far (θ_true + 0.6 (1,1,1)/√3), in the error views of analysis.tex,
#  on the closed and open domains.
#
#  Reuses the FOM caches results/rom_error_pair[_open].jls (θ_true, 57 test frequencies) and
#  results/rom_error_map[_open].jls (slices, 41 test frequencies); run analysis_maps.jl and
#  analysis_pairs.jl first.
#
#  Run from the repository root:   julia -t auto --project=. analysis/analysis_tol3.jl OUTDIR
#  Writes to OUTDIR, with the ROM keys c3 (close) and f3 (far): an_err_tol3_<dom>.dat,
#  an_theta_tol3_<dom>_<i>.dat, an_map_<dom>_<key>_<i>.dat, an_pair_<dom>_<key>.dat and
#  an_avg_tol3_<dom>.dat.
# =============================================================================

using LinearAlgebra, Printf, Serialization, Statistics
include(joinpath(@__DIR__, "..", "supplementary", "open_boundary", "open_boundary.jl"))   # fd_model; includes forward2d.jl and rom.jl

const OUT = ARGS[1]
const ε = 1e-3
const θ_true = log.(1 .+ c_true)
const μ = log.(1 .+ 0.9 .* c_true)
const DIR = [1.0, 1.0, 1.0] / √3
const ROMS = [(key = "c3", centre = μ), (key = "f3", centre = θ_true .+ 0.6 .* DIR)]
const TOL = 3e-2
const PAIRS = [(i, j) for i in 1:4 for j in i:4]
cross(c) = [[c]; [c .+ δ .* (1:3 .== i) for i in 1:3 for δ in (-0.3, 0.3)]]
fl(x) = max(x, 1e-16)
idx_of(ωs) = [findfirst(w -> isapprox(w, v; rtol = 1e-12), ωs) for v in imag.(svals)]

const DOMS = Symbol.(split(get(ENV, "AN_DOMS", "closed,open"), ","))   # e.g. AN_DOMS=closed
for dom in DOMS
    if dom == :closed
        m = targets_model(4, 1; method = :projection, basis = :lgl, walls = :robin); L = surface_loads(m); tag = ""
    else
        m = fd_model(open = true, k = 24); L = m.L; tag = "_open"
    end
    name = String(dom)
    roms = [(; r..., R = build_rom(m, L, cross(r.centre); tol = TOL)) for r in ROMS]
    # against ω at θ_true, per pair, average
    pf = deserialize(joinpath(@__DIR__, "..", "results", "rom_error_pair$(tag).jls"))
    ωs, Ft = pf.settings.ωs, pf.F[1]
    σω = [ε * maximum(abs, F) for F in Ft]
    E = map(roms) do r
        e = rom_estimate(r.R, θ_true; s = im .* ωs)
        (; err = [opnorm(Ft[k] - e.F1[k]) / σω[k] for k in eachindex(ωs)], η = e.η ./ σω,
         Ep = [abs.(Ft[k] - e.F1[k]) ./ σω[k] for k in eachindex(ωs)], Hp = [abs.(e.F2[k] - e.F1[k]) ./ σω[k] for k in eachindex(ωs)])
    end
    open(joinpath(OUT, "an_err_tol3_$name.dat"), "w") do io
        println(io, "w ", join(["e$(r.key) h$(r.key)" for r in roms], " "))
        for k in eachindex(ωs)
            println(io, @sprintf("%.5e ", ωs[k]), join([@sprintf("%.4e %.4e", fl(e.err[k]), fl(e.η[k])) for e in E], " "))
        end
    end
    for (r, e) in zip(roms, E)
        open(joinpath(OUT, "an_pair_$(name)_$(r.key).dat"), "w") do io
            println(io, "w ", join(["e$i$j h$i$j" for (i, j) in PAIRS], " "))
            for k in eachindex(ωs)
                println(io, @sprintf("%.5e ", ωs[k]), join([@sprintf("%.4e %.4e", fl(e.Ep[k][i, j]), fl(e.Hp[k][i, j])) for (i, j) in PAIRS], " "))
            end
        end
    end
    open(joinpath(OUT, "an_avg_tol3_$name.dat"), "w") do io
        println(io, "w ", join(["e$(r.key) h$(r.key)" for r in roms], " "))
        for k in eachindex(ωs)
            println(io, @sprintf("%.5e ", ωs[k]), join([@sprintf("%.4e %.4e", fl(mean(e.Ep[k])), fl(mean(e.Hp[k]))) for e in E], " "))
        end
    end
    # against θᵢ and maps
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
        open(joinpath(OUT, "an_theta_tol3_$(name)_$i.dat"), "w") do io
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
    pid = idx_of(ωs)
    for (r, e, q) in zip(roms, E, S)
        @printf("%s %s: n = %d, at θ_true max err/σ %.2g, max η/σ %.2g; on the slices max err/σ %.2g … %.2g\n", name, r.key,
                size(r.R.U, 2), maximum(e.err[pid]), maximum(e.η[pid]),
                minimum(minimum(maximum(E_[:, im8], dims = 2)) for E_ in q.err), maximum(maximum(E_[:, im8]) for E_ in q.err))
    end
end
println("wrote the tol 3e-2 data to ", OUT)
