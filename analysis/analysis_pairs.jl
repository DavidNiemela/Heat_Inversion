# =============================================================================
#  Data for analysis.tex, part 3: the ROM error per source–receiver pair and its average over
#  the pairs, against the test frequency, at the true conductivities, for the four ROMs of
#  analysis_data.jl (close/far × compressed 1e-3/uncompressed) on the closed and open domains.
#
#  Per pair (i, j) (F is symmetric: the 10 pairs i ≤ j): the true error |F_ij - F₁,ij| and its
#  estimate |F̃₂,ij - F₁,ij| (the (i, j) entry of the Gauss–Radau correction, ROM only).
#  Average: the mean of both over all 16 pairs. Units: σ(ω) = ε max|F(iω; c_true)|.
#  FOM data at θ_true from the caches of rom_error_pair.jl (results/rom_error_pair[_open].jls,
#  57 test frequencies; computed here if missing).
#
#  Run from the repository root:   julia -t auto --project=. analysis/analysis_pairs.jl OUTDIR
#  Writes to OUTDIR: an_pair_<dom>_<key>.dat (w; e<i><j>, h<i><j> for i ≤ j) and
#  an_avg_<dom>.dat (w; e<key>, h<key>: the means over the 16 pairs).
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
ωs = sort(unique([exp10.(range(log10(0.3), log10(3000), length = 49)); imag.(svals)]))
cross(c) = [[c]; [c .+ δ .* (1:3 .== i) for i in 1:3 for δ in (-0.3, 0.3)]]
const PAIRS = [(i, j) for i in 1:4 for j in i:4]
fl(x) = max(x, 1e-16)

for dom in (:closed, :open)
    if dom == :closed
        m = targets_model(4, 1; method = :projection, basis = :lgl, walls = :robin); L = surface_loads(m); tag = ""
    else
        m = fd_model(open = true, k = 24); L = m.L; tag = "_open"
    end
    f = joinpath(@__DIR__, "..", "results", "rom_error_pair$(tag).jls")
    s = isfile(f) ? deserialize(f) : nothing
    if s !== nothing && s.settings.ωs == ωs && s.settings.θs[1] ≈ θ_true
        Ft = s.F[1]
        println("$dom: FOM data at θ_true from results/", basename(f))
    else
        A = m.op(c_true)
        Ft = Vector{Matrix{ComplexF64}}(undef, length(ωs))
        Threads.@threads for k in eachindex(ωs)
            Ft[k] = transpose(L) * solve_shifted(A, m.W, L, im * ωs[k])[1]
        end
    end
    σ = [ε * maximum(abs, F) for F in Ft]
    Z = Dict(r.key[1] => rom_snapshots(m, L, cross(r.centre)) for r in ROMS)
    avg = map(ROMS) do r
        R = build_rom(m, L, cross(r.centre); tol = r.tol, Z = Z[r.key[1]])
        e = rom_estimate(R, θ_true; s = im .* ωs)
        E = [abs.(Ft[k] - e.F1[k]) ./ σ[k] for k in eachindex(ωs)]       # 4 × 4 per frequency
        H = [abs.(e.F2[k] - e.F1[k]) ./ σ[k] for k in eachindex(ωs)]
        open(joinpath(OUT, "an_pair_$(dom)_$(r.key).dat"), "w") do io
            println(io, "w ", join(["e$i$j h$i$j" for (i, j) in PAIRS], " "))
            for k in eachindex(ωs)
                println(io, @sprintf("%.5e ", ωs[k]), join([@sprintf("%.4e %.4e", fl(E[k][i, j]), fl(H[k][i, j])) for (i, j) in PAIRS], " "))
            end
        end
        (; r.key, n = size(R.U, 2), e = [mean(E[k]) for k in eachindex(ωs)], h = [mean(H[k]) for k in eachindex(ωs)],
         ratio = [H[k][i, j] / E[k][i, j] for k in eachindex(ωs) for (i, j) in PAIRS])
    end
    open(joinpath(OUT, "an_avg_$(dom).dat"), "w") do io
        println(io, "w ", join(["e$(a.key) h$(a.key)" for a in avg], " "))
        for k in eachindex(ωs)
            println(io, @sprintf("%.5e ", ωs[k]), join([@sprintf("%.4e %.4e", fl(a.e[k]), fl(a.h[k])) for a in avg], " "))
        end
    end
    println("$dom: per-pair estimate / error, over the 10 pairs and 57 frequencies (median, min … max)")
    for a in avg
        @printf("  %s n = %3d  %8.2g  %8.2g … %-8.2g  (mean error over pairs: max %.1e σ)\n", a.key, a.n,
                median(a.ratio), extrema(a.ratio)..., maximum(a.e))
    end
end
println("wrote an_pair_*.dat and an_avg_*.dat to ", OUT)
