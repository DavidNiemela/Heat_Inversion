# =============================================================================
#  Data for analysis.tex, part 2: the ROM error against θᵢ and over (ω, θᵢ), for the four ROMs of
#  analysis_data.jl (close/far × compressed 1e-3/uncompressed) on the closed and open domains.
#
#  Slices: θᵢ = θ_true,i + Δ, Δ ∈ [-1.2, 1.2] (25 values), the other two θ at the truth; test
#  frequencies: 33 log-spaced in [0.3, 3000] and the 8 data frequencies (the grid of
#  rom_error_map.jl, whose FOM caches results/rom_error_map[_open].jls are reused or written).
#  Errors ‖F - F₁‖₂ and η in units of σ(ω) = ε max|F(iω; c_true)|.
#
#  Run from the repository root:   julia -t auto --project=. analysis/analysis_maps.jl OUTDIR
#  Writes to OUTDIR: an_theta_<dom>_<i>.dat (x = θᵢ; e<key>, h<key>: the largest error and η over
#  the 8 data frequencies) and an_map_<dom>_<key>_<i>.dat (lw = log10 ω, th = θᵢ, z = log10 error,
#  one scanline per θᵢ for pgfplots).
# =============================================================================

using LinearAlgebra, Printf, Serialization, Statistics
include(joinpath(@__DIR__, "..", "supplementary", "open_boundary", "open_boundary.jl"))   # fd_model; includes forward2d.jl and rom.jl

const OUT = ARGS[1]
const ε = 1e-3
const θ_true = log.(1 .+ c_true)
const μ = log.(1 .+ 0.9 .* c_true)
const DIR = [1.0, 1.0, 1.0] / √3
const ROMS = [(key = "cc", centre = μ, tol = 1e-3), (key = "cu", centre = μ, tol = 0.0),
              (key = "fc", centre = θ_true .+ 0.6 .* DIR, tol = 1e-3), (key = "fu", centre = θ_true .+ 0.6 .* DIR, tol = 0.0)]
ωs = sort(unique([exp10.(range(log10(0.3), log10(3000), length = 33)); imag.(svals)]))
const DTH = range(-1.2, 1.2, length = 25)
slice(i, d) = θ_true .+ d .* (1:3 .== i)
cross(c) = [[c]; [c .+ δ .* (1:3 .== i) for i in 1:3 for δ in (-0.3, 0.3)]]
idata = [findfirst(w -> isapprox(w, v; rtol = 1e-12), ωs) for v in imag.(svals)]

for dom in (:closed, :open)
    if dom == :closed
        m = targets_model(4, 1; method = :projection, basis = :lgl, walls = :robin); L = surface_loads(m)
        MODEL, TAG = :report, ""
    else
        m = fd_model(open = true, k = 24); L = m.L
        MODEL, TAG = :open, "_open"
    end
    # FOM data on the slices, in the cache format of rom_error_map.jl
    function fom_F(θ)
        A = m.op(exp.(θ) .- 1)
        out = Vector{Matrix{ComplexF64}}(undef, length(ωs))
        Threads.@threads for k in eachindex(ωs)
            out[k] = transpose(L) * solve_shifted(A, m.W, L, im * ωs[k])[1]
        end
        return out
    end
    file = joinpath(@__DIR__, "..", "results", "rom_error_map$(TAG).jls")
    settings = (; MODEL, KOPEN = 24, ωs, DTH = collect(DTH), N = size(L, 1))
    saved = isfile(file) ? deserialize(file) : nothing
    if saved !== nothing && saved.settings == settings
        F, Ftrue = saved.F, saved.Ftrue
        println("$dom: FOM slice data from results/", basename(file))
    else
        t0 = time()
        Ftrue = fom_F(θ_true)
        F = [[fom_F(slice(i, d)) for d in DTH] for i in 1:3]
        @printf("%s: FOM slice data, %.0f s\n", dom, time() - t0)
        serialize(file, (; settings, F, Ftrue))
    end
    σ = [ε * maximum(abs, Ftrue[k]) for k in eachindex(ωs)]
    Z = Dict(r.key[1] => rom_snapshots(m, L, cross(r.centre)) for r in ROMS)
    res = map(ROMS) do r
        R = build_rom(m, L, cross(r.centre); tol = r.tol, Z = Z[r.key[1]])
        err = [zeros(length(DTH), length(ωs)) for _ in 1:3]; η = deepcopy(err)
        for i in 1:3, (a, d) in enumerate(DTH)
            e = rom_estimate(R, slice(i, d); s = im .* ωs)
            err[i][a, :] = [opnorm(F[i][a][k] - e.F1[k]) / σ[k] for k in eachindex(ωs)]
            η[i][a, :] = e.η ./ σ
        end
        (; r..., n = size(R.U, 2), err, η)
    end
    tag = String(dom)
    for i in 1:3
        open(joinpath(OUT, "an_theta_$(tag)_$i.dat"), "w") do io
            println(io, "x ", join(["e$(r.key) h$(r.key)" for r in res], " "))
            for (a, d) in enumerate(DTH)
                println(io, @sprintf("%.5f ", θ_true[i] + d),
                        join([@sprintf("%.4e %.4e", max(maximum(r.err[i][a, idata]), 1e-16), max(maximum(r.η[i][a, idata]), 1e-16)) for r in res], " "))
            end
        end
        for r in res
            open(joinpath(OUT, "an_map_$(tag)_$(r.key)_$i.dat"), "w") do io
                println(io, "lw th z")
                for (a, d) in enumerate(DTH)
                    for k in eachindex(ωs)
                        println(io, @sprintf("%.5f %.5f %.3f", log10(ωs[k]), θ_true[i] + d, clamp(log10(max(r.err[i][a, k], 1e-16)), -11, 3)))
                    end
                    println(io)
                end
            end
        end
    end
    println("\n$tag: largest error/σ and η/σ over the data frequencies, on the slices (|Δθ| ≤ 1.2)")
    for r in res
        @printf("  %s n = %3d  error %.1e … %.1e   η %.1e … %.1e\n", r.key, r.n,
                minimum(minimum(maximum(E[:, idata], dims = 2)) for E in r.err), maximum(maximum(E[:, idata]) for E in r.err),
                minimum(minimum(maximum(E[:, idata], dims = 2)) for E in r.η), maximum(maximum(E[:, idata]) for E in r.η))
    end
end
println("\nwrote an_theta_*.dat and an_map_*.dat to ", OUT)
