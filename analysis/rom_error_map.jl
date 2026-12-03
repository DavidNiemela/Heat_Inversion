# =============================================================================
#  Maps of the ROM error and its estimate over (test frequency ω, θᵢ), one θᵢ at a time with
#  the other two at the truth, for ROMs trained at different conductivities and frequencies.
#
#  Question: snapshots at larger conductivities reach further into the box, as do snapshots at
#  lower frequencies (decay length ~ √(2k/ω)); for a homogeneous medium u(αk, αω) = u(k, ω)/α
#  exactly. So a ROM trained at c > c_true (and high ω) might represent the true states well,
#  also at low ω. Four ROMs, all from the 7-point cross (centre and ±0.3 in each θᵢ):
#    A  around μ (the report's ROM), all 8 data frequencies
#    B  around θ_true + 0.6·(1,1,1)/√3 (larger c, the ROM of rom_far.jl), all 8 frequencies
#    C  the same larger-c cross, only the 4 highest frequencies (ω ≈ 52 … 1000)
#    D  around θ_true - 0.6·(1,1,1)/√3 (smaller c), only the 4 highest frequencies (control)
#  compressed with tol MAP_TOL (default 1e-3; 0 keeps every snapshot).
#  Shown: the true data error ‖F - F₁‖₂ and the estimate η (Gauss–Radau, ROM only), both of
#  the whole 4 × 4 block, in units of the noise level σ(ω) = ε max|F(iω; c_true)|, ε = 1e-3.
#
#  Run from the repository root:   julia -t auto --project=. analysis/rom_error_map.jl [--recompute]
#  Env: MAP_MODEL (report: the report's closed box, default; open: the open-domain model of
#  supplementary/open_boundary/open_boundary.jl with MAP_K = 24 geometric steps), MAP_TOL (default 1e-3).
#  Output: rom_error_map[_open]_tol<tol>.png (error) and rom_estimate_map[_open]_tol<tol>.png
#  (η); the FOM data in results/rom_error_map[_open].jls.
# =============================================================================

using LinearAlgebra, Printf, Serialization, Statistics

const MODEL = Symbol(get(ENV, "MAP_MODEL", "report"))
MODEL in (:report, :open) || error("MAP_MODEL must be report or open")
if MODEL == :open
    include(joinpath(@__DIR__, "..", "supplementary", "open_boundary", "open_boundary.jl"))   # fd_model; includes forward2d.jl and rom.jl
else
    include(joinpath(@__DIR__, "..", "forward2d.jl"))
    include(joinpath(@__DIR__, "..", "rom.jl"))
end
using Plots

const TOL = parse(Float64, get(ENV, "MAP_TOL", "1e-3"))
const KOPEN = parse(Int, get(ENV, "MAP_K", "24"))
const ε = 1e-3
const μ = log.(1 .+ 0.9 .* c_true)
const θ_true = log.(1 .+ c_true)
const DIR = [1.0, 1.0, 1.0] / √3

if MODEL == :open
    m = fd_model(open = true, k = KOPEN); L = m.L
    const MDESC = @sprintf("open domain (FD, %d geometric steps)", KOPEN)
    const TAG = "_open"
else
    m = targets_model(4, 1; method = :projection, basis = :lgl, walls = :robin); L = surface_loads(m)
    const MDESC = "closed box (SBP/LGL, Robin walls)"
    const TAG = ""
end

ωℓ = imag.(svals)
ωs = sort(unique([exp10.(range(log10(0.3), log10(3000), length = 33)); ωℓ]))
const DTH = range(-1.2, 1.2, length = 25)          # θᵢ - θ_true,i on the slices (prior sd 0.3)
slice(i, d) = θ_true .+ d .* (1:3 .== i)

# ---- FOM data on the three slices, all test frequencies (threaded over ω) ------------------------
function fom_F(θ)
    A = m.op(exp.(θ) .- 1)
    out = Vector{Matrix{ComplexF64}}(undef, length(ωs))
    Threads.@threads for k in eachindex(ωs)
        out[k] = transpose(L) * solve_shifted(A, m.W, L, im * ωs[k])[1]
    end
    return out
end
file = joinpath(@__DIR__, "..", "results", "rom_error_map$(TAG).jls")
settings = (; MODEL, KOPEN, ωs, DTH = collect(DTH), N = size(L, 1))
saved = isfile(file) && !("--recompute" in ARGS) ? deserialize(file) : nothing
if saved !== nothing && saved.settings == settings
    F, Ftrue = saved.F, saved.Ftrue
    println("FOM data loaded from results/", basename(file))
else
    println("FOM data: 3 slices × $(length(DTH)) values × $(length(ωs)) frequencies (N = $(size(L, 1))) ...")
    t0 = time()
    Ftrue = fom_F(θ_true)
    F = [[fom_F(slice(i, d)) for d in DTH] for i in 1:3]
    @printf("FOM solves: %.0f s\n", time() - t0)
    mkpath(dirname(file))
    serialize(file, (; settings, F, Ftrue))
end
σ = [ε * maximum(abs, Ftrue[k]) for k in eachindex(ωs)]

# ---- the ROMs -----------------------------------------------------------------------------------
cross(c) = [[c]; [c .+ δ .* (1:3 .== i) for i in 1:3 for δ in (-0.3, 0.3)]]
# scaled snapshots as rom_snapshots, but at the frequencies strain only
function snapshots(θ_train, strain)
    X = [m.W \ L]
    for θ in θ_train
        A = m.op(exp.(θ) .- 1)
        sols = Vector{Matrix{ComplexF64}}(undef, length(strain))
        Threads.@threads for k in eachindex(strain)
            sols[k] = solve_shifted(A, m.W, L, strain[k])[1]
        end
        foreach(U -> push!(X, real(U), imag(U)), sols)
    end
    Z = sqrt(m.W) * reduce(hcat, X)
    Z = Z[:, norm.(eachcol(Z)) .> 0]
    return Z ./ transpose(norm.(eachcol(Z)))
end
hi = svals[5:8]
specs = [(name = "A: around μ, all 8 frequencies", centre = μ, s = svals),
         (name = "B: larger c (θ_true + 0.6 d), all 8 frequencies", centre = θ_true .+ 0.6 .* DIR, s = svals),
         (name = "C: larger c (θ_true + 0.6 d), 4 highest frequencies", centre = θ_true .+ 0.6 .* DIR, s = hi),
         (name = "D: smaller c (θ_true - 0.6 d), 4 highest frequencies", centre = θ_true .- 0.6 .* DIR, s = hi)]
roms = map(specs) do sp
    θt = cross(sp.centre)
    R = build_rom(m, L, θt; tol = TOL, Z = snapshots(θt, sp.s))
    (; sp..., θt, R, n = size(R.U, 2))
end

# err[i][a, k], est[i][a, k]: slice i, value DTH[a], frequency ωs[k], in σ(ω)
res = map(roms) do r
    err = [zeros(length(DTH), length(ωs)) for _ in 1:3]; est = deepcopy(err)
    for i in 1:3, (a, d) in enumerate(DTH)
        e = rom_estimate(r.R, slice(i, d); s = im .* ωs)
        err[i][a, :] = [opnorm(F[i][a][k] - e.F1[k]) / σ[k] for k in eachindex(ωs)]
        est[i][a, :] = e.η ./ σ
    end
    (; r..., err, est)
end

# summary: worst error on the slices within ±2 prior sd (|Δθ| ≤ 0.6) and 1 ≤ ω ≤ 1000
inband = [1 ≤ w ≤ 1000 * (1 + 1e-9) for w in ωs]
near = abs.(DTH) .≤ 0.6 + 1e-9
@printf("\n%s, tol %g: largest ‖F - F₁‖₂/σ and η/σ on the slices, |Δθᵢ| ≤ 0.6, 1 ≤ ω ≤ 1000\n", MDESC, TOL)
for r in res
    me = maximum(maximum(E[near, inband]) for E in r.err)
    mη = maximum(maximum(E[near, inband]) for E in r.est)
    at_true = maximum(r.err[1][findfirst(==(0.0), collect(DTH)), inband])
    @printf("  %-56s n = %3d   error %.1e   η %.1e   (error at θ_true: %.1e)\n", r.name, r.n, me, mη, at_true)
end

# ---- figures: rows the ROMs, columns θ₁, θ₂, θ₃; colour log10 of the error in σ -----------------
lw = log10.(ωs)
const CL = (-8.0, 2.0)
function figure(field, what, out)
    panels = []
    for (row, r) in enumerate(res), i in 1:3
        V = log10.(max.(getfield(r, field)[i], 1e-16))
        p = heatmap(lw, θ_true[i] .+ DTH, clamp.(V, CL...); c = :viridis, clims = CL, colorbar = i == 3,
                    colorbar_title = i == 3 ? "log₁₀ $what / σ" : "", xticks = (0:3, ["1", "10", "100", "1000"]),
                    xlabel = row == length(res) ? "test frequency ω" : "", ylabel = "θ$('₀' + i)",
                    title = i == 2 ? "$(r.name), n = $(r.n)" : "", titlefontsize = 10, tickfontsize = 7,
                    framestyle = :box)
        contour!(p, lw, θ_true[i] .+ DTH, V; levels = [0.0], color = :white, lw = 1.5, colorbar_entry = false)
        vline!(p, log10.(imag.(r.s)); color = :white, ls = :dot, lw = 1, alpha = 0.8, label = "")
        hline!(p, unique(round.([θ[i] for θ in r.θt], digits = 10)); color = :orange, ls = :dash, lw = 1.2, label = "")
        hline!(p, [θ_true[i]]; color = :red, lw = 1.2, label = "")
        push!(panels, p)
    end
    plt = plot(panels...; layout = (length(res), 3), size = (1500, 330 * length(res)), margin = 4Plots.mm,
               legend = false, plot_titlefontsize = 12,
               plot_title = "$what / σ(ω) over (ω, θᵢ), other θ at the truth: $MDESC, tol $TOL\n" *
                            "white line: noise level; white dotted: training frequencies; orange dashed: training θᵢ; red: θ_true")
    savefig(plt, out)
    println("saved ", basename(out))
end
ttag = TOL == 0 ? "0" : @sprintf("%.0e", TOL)
figure(:err, "error ‖F - F₁‖₂", joinpath(@__DIR__, "rom_error_map$(TAG)_tol$(ttag).png"))
figure(:est, "estimate η", joinpath(@__DIR__, "rom_estimate_map$(TAG)_tol$(ttag).png"))
