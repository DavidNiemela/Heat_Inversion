# =============================================================================
#  Separate experiment (not part of the report's pipeline): the Gauss–Radau error estimate η
#  of rom.jl on a domain with "infinite" boundaries.
#
#  The Gauss–Radau bounds are designed to be tight for open (unbounded) domains, where the
#  solution does not feel the outer boundaries, only the one where the sources sit. Here the
#  three walls without sources (left, right, bottom) are pushed to "infinity" by k grid steps
#  of geometrically increasing size beyond the wall,
#      h_j = h · exp(j π / √k),   j = 1, …, k   (k = 6: growth factor e^{π/√6} ≈ 3.6),
#  ending in u = 0, with h the step of the interior grid. With h = 1/80 the steps grow from
#  0.045 to 27.5 and the extension reaches about 38 beyond each wall, far beyond the thermal
#  decay length √(k/ω) ≤ 1 for ω ≥ 1. The top wall keeps the heaters (sources and sensors) and
#  the heat loss to the air (Robin, h_c = 1), over the whole width.
#
#  Two versions of the discretization (env OB_SCHEME), each with a bounded and an open model:
#  OB_SCHEME = fd (default): the SBP finite-difference code of forward2d.jl (basis = :fd, the
#  operators of Mattsson & Nordström (2004) of order OB_ACC, interfaces by projection):
#    bounded  targets_model(OB_ACC, OB_R; basis = :fd, walls = :robin): the unit square with
#             Robin walls on all four sides, as in the report
#    open     the same blocks plus one extra block beyond the left, right and bottom walls
#             with the k geometric steps, a second-order SBP finite-difference operator on that
#             grid in the same form (H the trapezoidal weights, M the three-point stiffness),
#             coupled by the same projection (layout in forward2d.jl); u = 0 at the far ends.
#  OB_SCHEME = fv: a second-order finite-volume scheme on the whole tensor grid (interior and
#  extension alike): every cell [xᵢ, xᵢ₊₁] × [yⱼ, yⱼ₊₁] with its constant k adds k hy/(2hx) to
#  each of its horizontal edges and k hx/(2hy) to each vertical edge (the 5-point stencil) and
#  hx hy/4 to the lumped mass of each corner; Robin walls and loads lumped along the wall.
#    bounded  the unit square, Robin walls on all four sides
#    open     the grid extended by the k geometric steps on the left, right and bottom, u = 0
#             at the far ends
#
#  For each model: cross ROMs around μ at several tolerances and two greedy ROMs (rom.jl,
#  unchanged); on 100 prior draws (seed 2) the true error ‖F - F₁‖₂ and η per frequency, and
#  the effectivity η / ‖F - F₁‖₂ (1 = exact, > 1 = overestimate).
#
#  Run from this folder:   julia -t auto --project=../.. open_boundary.jl
#  Env: OB_SCHEME (fd or fv, default fd), OB_K (geometric steps, default 6), OB_ACC (order of the
#       interior FD operators, default 4), OB_R (intervals per 0.05, default 4: h = 1/80).
#  Output in this folder: results/open_boundary.jls and open_boundary.png (fd), or
#  results/open_boundary_fv.jls and open_boundary_fv.png (fv).
# =============================================================================

using LinearAlgebra, SparseArrays, Random, Statistics, Serialization, Printf
include(joinpath(@__DIR__, "..", "..", "forward2d.jl"))   # sbp_block, layout, targets_model, surface_loads, forward_data, svals, ...
include(joinpath(@__DIR__, "..", "..", "rom.jl"))         # rom_snapshots, build_rom, greedy_rom, rom_estimate
using Plots
BLAS.set_num_threads(1)     # small ROM matrices; the test points run on the Julia threads

const OB_K    = parse(Int, get(ENV, "OB_K", "6"))       # geometric steps beyond each source-free wall
const OB_ACC  = parse(Int, get(ENV, "OB_ACC", "4"))     # order of the interior SBP operators
const OB_R    = parse(Int, get(ENV, "OB_R", "4"))       # intervals per 0.05: h = 0.05 / OB_R
const OB_SCHEME = Symbol(get(ENV, "OB_SCHEME", "fd"))   # :fd (SBP finite differences) or :fv (finite volumes)
OB_SCHEME in (:fd, :fv) || error("OB_SCHEME must be fd or fv")
const OB_EPS  = 1e-3                                    # noise level (sets σ_ℓ and the greedy tolerances)
const OB_MU   = log.(1 .+ 0.9 .* c_true)                # prior mean, as in the report
const OB_SP   = 0.3                                     # prior sd
const OB_TOLS = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]          # cross ROMs
const OB_TAUS = [0.6, 0.1]                              # greedy ROMs

"""
    geom_block(z)

A 1D block on the nodes z (increasing, any spacing) in the form of sbp_block: the
second-order SBP finite-difference operator H D2 = -M - e₀d₀ᵀ + e_N d_Nᵀ with H the
trapezoidal weights, M = Σ_e (1/h_e)(e_a - e_b)(e_a - e_b)ᵀ the three-point stiffness and
d₀, d_N the one-sided first differences at the ends.
"""
function geom_block(z)
    hs, n = diff(z), length(z)
    H = zeros(n); H[1:end - 1] .+= hs ./ 2; H[2:end] .+= hs ./ 2
    I_, J_, V_ = Int[], Int[], Float64[]
    for e in 1:n - 1
        append!(I_, (e, e + 1, e, e + 1)); append!(J_, (e, e + 1, e + 1, e))
        append!(V_, (1, 1, -1, -1) ./ hs[e])
    end
    M = sparse(I_, J_, V_, n, n)
    d0 = zeros(n); d0[1:2] = [-1.0, 1.0] ./ hs[1]
    dN = zeros(n); dN[end - 1:end] = [-1.0, 1.0] ./ hs[end]
    return (; x = collect(z), H, M, d0, dN, β = borrowing(M, d0, dN))
end

"""
    fd_model(; open, k = OB_K, acc = OB_ACC, r = OB_R, steps = nothing, far = :dirichlet)

The SBP finite-difference model with Robin walls (`open = false`: targets_model and
surface_loads of forward2d.jl, unchanged) or with the k geometric steps beyond the left,
right and bottom walls and u = 0 at their far ends (`open = true`). Returns the interface of
targets_model that rom.jl uses (`W`, `A0`, `Ai`, `op`) and the loads `L`.
For the checks of check_open_boundary.jl: `steps` replaces the geometric steps by any outward
step sizes, and `far` sets the condition at the far ends: `:dirichlet` (u = 0, default),
`:neumann` (insulated) or `:robin` (heat loss h_c u).
"""
function fd_model(; open::Bool, k = OB_K, acc = OB_ACC, r = OB_R, steps = nothing, far = :dirichlet)
    h = 0.05 / r
    if !open
        m = targets_model(acc, r; method = :projection, basis = :fd, walls = :robin)
        return (; m.x, m.y, m.W, m.A0, m.Ai, m.op, L = surface_loads(m), open, k, h, N = length(m.x),
                xext = (0.0, 1.0), yext = 0.0, steps = Float64[])
    end
    units(cuts) = [round(Int, (cuts[i + 1] - cuts[i]) / 0.05) for i in 1:(length(cuts) - 1)]
    nx, ny = units(xcuts) .* r, units(ycuts) .* r
    ext = steps === nothing ? h .* exp.((1:k) .* (π / sqrt(k))) : collect(Float64, steps)   # h_j = h e^{jπ/√k}, outward
    out = [0.0; cumsum(ext)]                                      # distances from the wall
    bx = [geom_block(reverse(-out)); [sbp_block(acc, xcuts[i], xcuts[i + 1], nx[i]) for i in eachindex(nx)];
          geom_block(1 .+ out)]
    by = [geom_block(reverse(-out)); [sbp_block(acc, ycuts[j], ycuts[j + 1], ny[j]) for j in eachindex(ny)]]
    m = layout(bx, by; method = :projection, walls = :robin)     # Robin on every outer wall, then:
    A0 = k0 * sum(m.G) + m.R
    Ai = [k0 * m.G[i + 1, j + 1] for (i, j) in target_blocks]     # the blocks shift by the extension
    L = reduce(hcat, [m.wall[:ymax] .* surface_heater.(m.x, hl[1]) for hl in heaters])   # heaters on the top wall
    # u = 0 at the far ends of the extensions (left, right, bottom): drop those unknowns, which
    # also drops the Robin term there; the top wall keeps it over the whole width
    far in (:dirichlet, :neumann, :robin) || error("far must be :dirichlet, :neumann or :robin")
    if far == :dirichlet
        f = findall(.!((m.x .== minimum(m.x)) .| (m.x .== maximum(m.x)) .| (m.y .== minimum(m.y))))
    else                                   # keep the far nodes: Robin as assembled, or insulated
        f = collect(eachindex(m.x))
        far == :neumann && (A0 = A0 - h_c * Diagonal(m.wall[:xmin] + m.wall[:xmax] + m.wall[:ymin]))
    end
    A0f, Aif = A0[f, f], [A[f, f] for A in Ai]
    return (; x = m.x[f], y = m.y[f], W = Diagonal(m.W.diag[f]), A0 = A0f, Ai = Aif,
            op = c -> A0f + sum(c[t] * Aif[t] for t in eachindex(Aif)), L = L[f, :], open, k, h, N = length(f),
            xext = (minimum(m.x), maximum(m.x)), yext = minimum(m.y), steps = ext)
end

"""
    fv_model(; open, k = OB_K, r = OB_R)

The second-order finite-volume version on the tensor grid with step h = 0.05/r in the unit
square and, for `open`, the k geometric steps beyond the left, right and bottom walls with
u = 0 at their far ends. Every cell with conductivity k adds k hy/(2hx) to each of its two
horizontal edges and k hx/(2hy) to each vertical edge (the 5-point stencil) and hx hy/4 to
the mass of each corner. Robin walls add h_c × (half the segment length) to the diagonal; the
loads are ∫ q_l v ds on the top wall, lumped. Same interface as fd_model.
"""
function fv_model(; open::Bool, k = OB_K, r = OB_R)
    h = 0.05 / r
    ext = open ? h .* exp.((1:k) .* (π / sqrt(k))) : Float64[]
    inner = collect(range(0.0, 1.0, length = 20r + 1))
    xs = [reverse(-cumsum(ext)); inner; 1 .+ cumsum(ext)]
    ys = [reverse(-cumsum(ext)); inner]                 # the top wall y = 1 stays
    nx, ny = length(xs), length(ys)
    id(i, j) = (j - 1) * nx + i
    N = nx * ny
    I0, J0, V0 = Int[], Int[], Float64[]                # k = k0 everywhere
    It, Jt, Vt = [Int[] for _ in targets], [Int[] for _ in targets], [Float64[] for _ in targets]   # target t
    edge!(I, J, V, p, q, w) = (append!(I, (p, q, p, q)); append!(J, (p, q, q, p)); append!(V, (w, w, -w, -w)))
    mass = zeros(N)
    for j in 1:ny - 1, i in 1:nx - 1
        hx, hy = xs[i + 1] - xs[i], ys[j + 1] - ys[j]
        xc, yc = (xs[i] + xs[i + 1]) / 2, (ys[j] + ys[j + 1]) / 2
        t = findfirst(T -> T[1] < xc < T[2] && T[3] < yc < T[4], targets)
        ax, ay = k0 * hy / (2hx), k0 * hx / (2hy)
        for (p, q, w) in ((id(i, j), id(i + 1, j), ax), (id(i, j + 1), id(i + 1, j + 1), ax),
                          (id(i, j), id(i, j + 1), ay), (id(i + 1, j), id(i + 1, j + 1), ay))
            edge!(I0, J0, V0, p, q, w)
            t === nothing || edge!(It[t], Jt[t], Vt[t], p, q, w)
        end
        for p in (id(i, j), id(i + 1, j), id(i, j + 1), id(i + 1, j + 1))
            mass[p] += hx * hy / 4
        end
    end
    # Robin walls: the top always (over the whole width); left, right and bottom only when bounded
    rob = zeros(N)
    seg!(p, q, len) = (rob[p] += h_c * len / 2; rob[q] += h_c * len / 2)
    for i in 1:nx - 1
        seg!(id(i, ny), id(i + 1, ny), xs[i + 1] - xs[i])
        open || seg!(id(i, 1), id(i + 1, 1), xs[i + 1] - xs[i])
    end
    if !open
        for j in 1:ny - 1
            seg!(id(1, j), id(1, j + 1), ys[j + 1] - ys[j])
            seg!(id(nx, j), id(nx, j + 1), ys[j + 1] - ys[j])
        end
    end
    # heater loads on the top wall (the sensors read the same weights, so F is symmetric)
    wtop = [((i < nx ? xs[i + 1] - xs[i] : 0.0) + (i > 1 ? xs[i] - xs[i - 1] : 0.0)) / 2 for i in 1:nx]
    Lfull = zeros(N, length(heaters))
    for (l, hl) in enumerate(heaters), i in 1:nx
        Lfull[id(i, ny), l] = wtop[i] * surface_heater(xs[i], hl[1])
    end
    # unknowns: every node except u = 0 at the far ends of the extensions
    keep = trues(nx, ny)
    open && (keep[1, :] .= false; keep[nx, :] .= false; keep[:, 1] .= false)
    f = findall(vec(keep))
    A0 = (sparse(I0, J0, V0, N, N) + spdiagm(0 => rob))[f, f]
    Ai = [sparse(It[t], Jt[t], Vt[t], N, N)[f, f] for t in eachindex(targets)]
    return (; x = repeat(xs, 1, ny)[f], y = repeat(ys', nx, 1)[f], W = Diagonal(mass[f]), A0, Ai,
            op = c -> A0 + sum(c[t] * Ai[t] for t in eachindex(Ai)), L = Lfull[f, :], open, k, h,
            N = length(f), xext = (xs[1], xs[end]), yext = ys[1], steps = ext)
end

# smallest eigenvalue of W⁻¹A0 (inverse iteration): the lower end of the spectrum, below which
# the Radau node a = 0 sits
function λmin_est(m; its = 200)
    C = cholesky(Symmetric(m.A0))
    v, λ = randn(Xoshiro(0), m.N), 0.0
    for _ in 1:its
        v = C \ (m.W * v)
        v ./= sqrt(dot(v, m.W * v))
        λ = dot(v, m.A0 * v)
    end
    return λ
end

# ROMs, true errors and η on the test set
function study(m)
    Ftrue = [sol.F for sol in forward_data(m.L, m.W, m.op(c_true))]
    σ = [OB_EPS * maximum(abs, F) for F in Ftrue]
    rng = Xoshiro(2)
    θtest = [OB_MU .+ OB_SP .* randn(rng, 3) for _ in 1:100]
    Ftest = [[sol.F for sol in forward_data(m.L, m.W, m.op(exp.(θ) .- 1))] for θ in θtest]
    θcross = [[OB_MU]; [OB_MU .+ δ .* (1:3 .== i) for i in 1:3 for δ in (-0.3, 0.3)]]
    Z = rom_snapshots(m, m.L, θcross)
    roms = Any[(name = @sprintf("cross, tol %.0e", tol), kind = :cross, R = build_rom(m, m.L, θcross; tol, Z)) for tol in OB_TOLS]
    rng = Xoshiro(1)
    Ξ = [[OB_MU .+ OB_SP .* randn(rng, 3) for _ in 1:1000];
         vec([OB_MU .+ 3.5 .* OB_SP .* [a, b, c] for a in (-1, 1), b in (-1, 1), c in (-1, 1)])]
    for τ in OB_TAUS
        R, _ = greedy_rom(m, m.L, Ξ, τ .* σ; verbose = false)
        push!(roms, (name = "greedy, τ = $τ", kind = :greedy, R))
    end
    out = map(roms) do r
        err, η = zeros(length(θtest), length(svals)), zeros(length(θtest), length(svals))
        Threads.@threads for t in eachindex(θtest)
            e = rom_estimate(r.R, θtest[t])
            err[t, :] = [opnorm(Ftest[t][ℓ] - e.F1[ℓ]) for ℓ in eachindex(svals)]
            η[t, :] = e.η
        end
        (; r.name, r.kind, n = size(r.R.U, 2), err, η)
    end
    return (; σ, Ftrue, λmin = λmin_est(m), out)
end

if abspath(PROGRAM_FILE) == @__FILE__     # run the study; when included (check_open_boundary.jl), only the functions
ω = imag.(svals)
scheme_name =OB_SCHEME == :fd ? @sprintf("SBP finite differences of order %d", OB_ACC) : "second-order finite volumes"
@printf("%s, h = %.4g (interior); %d geometric steps h_j = h e^{jπ/√%d}\n", scheme_name, 0.05 / OB_R, OB_K, OB_K)
make_model = OB_SCHEME == :fd ? fd_model : fv_model
models = [(:bounded, make_model(open = false)), (:open, make_model(open = true))]
suffix = OB_SCHEME == :fd ? "" : "_fv"                    # the fd outputs keep their names
res = Dict{Symbol, Any}()
for (name, m) in models
    @printf("\n=== %s: N = %d unknowns, x ∈ [%.1f, %.1f], y ∈ [%.1f, 1]%s ===\n", name, m.N, m.xext..., m.yext,
            m.open ? @sprintf("; steps beyond the walls: %s", join([@sprintf("%.3g", s) for s in m.steps], ", ")) : "")
    t = @elapsed (r = study(m))
    @printf("  %.0f s;  λ_min(W⁻¹A₀) = %.3g;  σ_ℓ = %s\n", t, r.λmin, join([@sprintf("%.2g", s) for s in r.σ], " "))
    @printf("  %-18s %4s  %12s   median η/err at ω = %s   %s\n", "ROM", "n", "err/σ (mean)",
            join([@sprintf("%-7.3g", w) for w in ω], " "), "η < err")
    for o in r.out
        eff = o.η ./ o.err
        @printf("  %-18s %4d  %12.2e   %s%s   %d of %d\n", o.name, o.n, mean(maximum(o.err ./ r.σ', dims = 2)),
                " "^20, join([@sprintf("%-7.2g", median(eff[:, ℓ])) for ℓ in eachindex(ω)], " "), count(o.η .< o.err), length(o.η))
    end
    res[name] = (; r..., N = m.N, xext = m.xext, yext = m.yext, steps = m.steps)
end
F_b, F_o = res[:bounded].Ftrue, res[:open].Ftrue
@printf("\nEffect of the walls on the data at the truth, ‖F_open - F_bounded‖ / ‖F_bounded‖ per frequency:\n  %s\n",
        join([@sprintf("ω = %.3g: %.1e", ω[ℓ], opnorm(F_o[ℓ] - F_b[ℓ]) / opnorm(F_b[ℓ])) for ℓ in eachindex(ω)], ",  "))

mkpath(joinpath(@__DIR__, "results"))
serialize(joinpath(@__DIR__, "results", "open_boundary$(suffix).jls"), (; scheme = OB_SCHEME, k = OB_K, acc = OB_ACC, r = OB_R, ω, res))

# figure: median effectivity against ω, one panel per model, the same axes
crosscol = cgrad(["#9ec5ef", "#08306b"])                 # sequential: lighter = looser ROM
greedycol = ["#f0a35e", "#b4530a"]
effs = [median(o.η[:, ℓ] ./ o.err[:, ℓ]) for name in (:bounded, :open) for o in res[name].out for ℓ in eachindex(ω)]
yl = (10.0^floor(log10(minimum(effs)) - 0.2), 10.0^ceil(log10(maximum(effs)) + 0.2))
panels = map([(:bounded, "bounded: Robin walls on all sides"), (:open, "open: $(OB_K) geometric steps, u = 0 at the far ends")]) do (name, ttl)
    p = plot(xscale = :log10, yscale = :log10, ylims = yl, xlabel = "frequency ω", ylabel = "median η / ‖F − F₁‖₂",
             title = ttl, titlefontsize = 10, legend = name == :bounded ? :topright : false, legendfontsize = 7,
             framestyle = :box, gridalpha = 0.15)
    hline!(p, [1.0], color = "#8a8984", ls = :dot, lw = 1, label = "exact")
    nc = count(o -> o.kind == :cross, res[name].out)
    kc = kg = 0
    for o in res[name].out
        col = o.kind == :cross ? crosscol[(kc += 1; nc > 1 ? (kc - 1) / (nc - 1) : 1.0)] : greedycol[(kg += 1)]
        plot!(p, ω, [median(o.η[:, ℓ] ./ o.err[:, ℓ]) for ℓ in eachindex(ω)], color = col, lw = 2, marker = :circle, ms = 3,
              msw = 0, label = "$(o.name) (n = $(o.n))")
    end
    p
end
savefig(plot(panels..., layout = (1, 2), size = (1200, 460), left_margin = 5Plots.mm, bottom_margin = 5Plots.mm,
             plot_title = "Effectivity of the Gauss–Radau estimate, bounded against open walls ($scheme_name; median over 100 prior draws)",
             plot_titlefontsize = 11), joinpath(@__DIR__, "open_boundary$(suffix).png"))
println("\nsaved supplementary/open_boundary/results/open_boundary$(suffix).jls and supplementary/open_boundary/open_boundary$(suffix).png")
end
