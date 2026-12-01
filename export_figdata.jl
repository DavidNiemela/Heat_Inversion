# =============================================================================
#  Export the data of the report's figures (Section 4) as whitespace-separated tables
#  for pgfplots. Reads the saved results of
#      rom_tolerance.jl            (1a, 1b, behaviour of η)
#      rom_tolerance_posterior.jl  (1c)
#      rom_l1l2.jl                 (2a, 2b)
#      rom_calibration.jl          (2c)
#  and the FOM chain L0 of mcmc_inversion.jl. Nothing is recomputed.
#
#  Run from this folder:   julia --project=. export_figdata.jl [OUTDIR]     (default: figdata)
# =============================================================================

ENV["ROM_FAR"] = "none"
include("rom_far.jl")      # far_setup (the data, θ_true and the FOM chain)

const OUT = length(ARGS) ≥ 1 ? ARGS[1] : joinpath(@__DIR__, "figdata")
mkpath(OUT)
res(f) = deserialize(joinpath(@__DIR__, "results", f))
cut(ch) = ch[:, ceil(Int, 0.1 * size(ch, 2)) + 1:end]

function write_table(name, header, rows)
    open(joinpath(OUT, name), "w") do io
        println(io, join(header, " "))
        for r in rows
            println(io, join([x isa AbstractString ? x : @sprintf("%.6g", x) for x in r], " "))
        end
    end
    println("  ", name)
end

# 90 % ellipse of the Gaussian fit of a chain in the planes (1,2), (1,3), (2,3): 200 points each
function write_ellipse(name, ch)
    m, C = vec(mean(ch, dims = 2)), cov(ch')
    r = sqrt(-2 * log(0.1))
    t = range(0, 2π, length = 200)
    cols = map([(1, 2), (1, 3), (2, 3)]) do (i, j)
        L = cholesky(Symmetric(C[[i, j], [i, j]])).L
        pts = [m[[i, j]] + r * L * [cos(s), sin(s)] for s in t]
        (first.(pts), last.(pts))
    end
    write_table(name, ["x12", "y12", "x13", "y13", "x23", "y23"],
                [(cols[1][1][k], cols[1][2][k], cols[2][1][k], cols[2][2][k], cols[3][1][k], cols[3][2][k]) for k in eachindex(t)])
end

println("writing to $OUT")
S = far_setup()
L0 = cut(S.rn.chain_fom)
write_table("truth.dat", ["t1", "t2", "t3"], [Tuple(S.θ_true)])
write_table("post_L0.dat", ["t1", "t2", "t3"], [Tuple(L0[:, k]) for k in 1:size(L0, 2)])
write_ellipse("ell_L0.dat", L0)

# ---- 1a, 1b: accuracy and cost against n ----------------------------------------------
T = res("rom_tolerance.jls")
worst_ℓ(A) = vec(maximum(A, dims = 2))
for (g, tag) in zip(T.nongreedy, ["cross", "grid"])
    write_table("acc_$tag.dat", ["n", "tol", "meanerr", "maxerr", "meaneta", "tLone", "tLtwo"],
                [(r.n, r.tol, mean(worst_ℓ(r.err)), maximum(r.err), mean(worst_ℓ(r.η)), 1e3 * r.t_L1, 1e3 * r.t_L2)
                 for r in g.roms if r.tol > 0])
end
write_table("acc_greedy.dat", ["tau", "n", "meanerr", "maxerr", "meaneta", "tLone", "tLtwo", "toff", "solves"],
            [(r.τ, r.n, mean(worst_ℓ(r.err)), maximum(r.err), mean(worst_ℓ(r.η)), 1e3 * r.t_L1, 1e3 * r.t_L2, r.t_off, r.solves)
             for r in T.greedy])
write_table("acc_fom.dat", ["n", "tfom", "tfomserial"], [(0, 1e3 * T.t_fom, 1e3 * T.t_fom_serial), (160, 1e3 * T.t_fom, 1e3 * T.t_fom_serial)])

# ---- behaviour of η: median η/err per frequency ------------------------------------------
nℓ = length(svals)
wcols = ["w$ℓ" for ℓ in 1:nℓ]
gh = T.greedy[findfirst(r -> r.hist !== nothing, T.greedy)].hist
write_table("eta_greedy.dat", ["n"; wcols], [(e.n, [median(e.ratio[:, ℓ]) for ℓ in 1:nℓ]...) for e in gh])
write_table("eta_cross.dat", ["n"; wcols],
            [(r.n, [median(r.η[:, ℓ] ./ r.err[:, ℓ]) for ℓ in 1:nℓ]...) for r in T.nongreedy[1].roms if r.tol > 0])
selc = [r for r in T.nongreedy[1].roms if r.tol in (1e-1, 1e-3, 1e-5)]
sel = [selc; T.greedy]
effω(r) = [median(r.η[:, ℓ] ./ r.err[:, ℓ]) for ℓ in 1:nℓ]
write_table("eta_omega.dat", ["omega", "crossA", "crossB", "crossC", "greedyA", "greedyB"],
            [(imag(svals[ℓ]), [effω(r)[ℓ] for r in sel]...) for ℓ in 1:nℓ])
println("  (eta_omega columns: ", join(["n = $(r.n)" for r in sel], ", "), ")")

# ---- 1c: L1 against L0 for the cross ROM at decreasing tol ---------------------------------
P = res("rom_tolerance_posterior.jls")
for o in P.out
    write_ellipse(@sprintf("ell_tol_%.0e.dat", o.tol), o.chain)
end

# ---- 2a, 2b: L1, L2 γ=1, L2 cal ------------------------------------------------------------
Q = res("rom_l1l2.jls")
for r in Q.results
    tag = r.spec.kind == :cross ? @sprintf("cross%.0e", r.spec.tol) : @sprintf("greedy%g", r.spec.tol)
    for (vname, ch) in r.chains
        vtag = Dict("L1" => "L1", "L2 γ=1" => "L2g1", "L2 cal" => "L2cal")[vname]
        write_ellipse("ell_$(tag)_$(vtag).dat", ch)
    end
end

# ---- 2c: calibration cost against accuracy -------------------------------------------------
C = res("rom_calibration.jls")
rlab(l) = Dict("offline" => "{offline}", "k = 1" => "{\$k=1\$}", "k = 3" => "{\$k=3\$}", "k = 8" => "{\$k=8\$}",
               "two-stage" => "{two-stage}")[replace(split(l, ", M")[1], "L2, " => "")]
for fam in (:region, :msweep, :lselect, :enrich, :enrich2)
    rs = filter(r -> r.fam == fam, C.rows)
    hdr = fam == :region ? ["solves", "dS", "zmax", "label"] : ["solves", "dS", "zmax"]
    write_table("cal_$(fam).dat", hdr,
                [fam == :region ? (r.solves, r.dΣ, r.zmax, rlab(r.label)) : (r.solves, r.dΣ, r.zmax) for r in rs])
end
b = C.rows[findfirst(r -> r.fam == :base, C.rows)]
write_table("cal_base.dat", ["solves", "dS", "zmax"], [(10, b.dΣ, b.zmax), (5000, b.dΣ, b.zmax)])
# the line of fig_cal_dS: mean offset over the three subsets per M, and the full M = 100 set (k = 3)
ms = filter(r -> r.fam == :msweep, C.rows)
k3 = C.rows[findfirst(r -> r.fam == :region && startswith(r.label, "L2, k = 3"), C.rows)]
write_table("cal_msweep_mean.dat", ["M", "dS"],
            [[(s ÷ 8, mean(r.dΣ for r in ms if r.solves == s)) for s in sort(unique(r.solves for r in ms))];
             [(k3.solves ÷ 8, k3.dΣ)]])
println("done")
