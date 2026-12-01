# =============================================================================
#  2D test of the forward model for the thermal project: SBP-SAT against finite
#  volumes with arithmetic face averages. The 2D version of sbp_vs_fv_1d.jl.
#
#  Run from the repository root, for one of three variants:
#      julia -t auto --project=. exploratory/sbp_vs_fv_2d.jl            # sharp targets, SBP multiblock
#      julia -t auto --project=. exploratory/sbp_vs_fv_2d.jl --single   # sharp targets, SBP single block
#      julia -t auto --project=. exploratory/sbp_vs_fv_2d.jl --projection   # sharp, multiblock by projection
#      julia -t auto --project=. exploratory/sbp_vs_fv_2d.jl --smooth   # smooth targets, SBP single block
#  For the multiblock layout, --lgl uses Legendre–Gauss–Lobatto spectral elements
#  (degree 2, 4 and 8) instead of the finite-difference SBP operators (order 2, 4
#  and 6), and combines with --projection.
#  with --recompute to recompute the numbers. They take about 4 minutes and are
#  saved in results/sbp_vs_fv_2d[_single|_smooth]_results.jls, the reference
#  data in results/sbp_vs_fv_2d_reference_[sharp|smooth].jls; later runs load
#  them (unless the settings below have changed), so a replot needs no solves.
# =============================================================================
#
#  Problem (the slides' forward model in the frequency domain):
#      -∇·(k ∇u) + s u = b_l  in (0, 1)²,   u = 0 on the boundary,
#      k = k0 (1 + Σ_i c_i ψ_i),   c = (4, -0.5, 2),
#  with three targets: ψ_i = χ_{D_i} for rectangles D_i (sharp), or a C^∞
#  version of it that goes from 0 to 1 over a width δ = 0.1 centred on the edges
#  of D_i (smooth; the supports stay disjoint and ψ_i = 0 near the walls, so
#  k ≥ k0 min(1, min_i(1 + c_i)) still holds). Four heaters = sensors b_l (Gaussians at
#  y = 0.9, x = 0.2, 0.4, 0.6, 0.8) and the data F_jl(s) = ∫ b_j u_l, a symmetric
#  4 × 4 matrix. Symmetric form as in 1D:
#      (𝒜(c) + s W) u_l = W b_l,    F_jl = b_jᵀ W u_l.
#
#  FV:  N × N cells, cell value k = k0 (1 + Σ c_i φ_i) with φ_i the area fraction
#       of the cell inside D_i (sharp) or ψ_i at the cell centre (smooth),
#       arithmetic face averages, Dirichlet faces at h/2, W = h² I. The target
#       edges cut cells for every N used.
#  SBP, single block (smooth targets, or sharp with --single): on every grid
#       line in x and in y the variable-coefficient operator of Mattsson (2012)
#       for b = k along the line,
#           H D2^(b) = -M^(b) - b₀ e₀ d₀ᵀ + b_N e_N d_Nᵀ,
#       M^(b) linear in b and ⪰ 0 for b ≥ 0, with the Dirichlet SATs of 1D,
#       weighted by the norm across the lines, with b = k(x, y) at the nodes on
#       the diagonal: φ_i = ψ_i or χ_{D_i} (closed rectangles) in
#       k = k0 (1 + Σ c_i φ_i). Linear in k, so with
#       k/k0 = (1 - Σ φ_i) + Σ (1 + c_i) φ_i, both terms ≥ 0,
#           𝒜(c) = G[1 - Σφ] + Σ_i (1 + c_i) G[φ_i],   every G ⪰ 0.
#  SBP, multiblock (sharp targets): the box is cut along every target edge into 5 × 5 blocks with constant k
#       and tensor-product grids; neighbouring blocks share their grid along the
#       common side. Block b contributes
#           k_b uᵀ (H_y ⊗ M_x + M_y ⊗ H_x) v
#       and, on each side, the 1D SAT terms of sbp_vs_fv_1d.jl in the normal
#       direction, on every grid line across the side, weighted by the norm along
#       the side. The borrowing H_y ⊗ M_x ⪰ β_x H_y ⊗ (d₀d₀ᵀ + d_Nd_Nᵀ) works line
#       by line, so the 1D penalties carry over and again
#           𝒜(c) = k0 (G_background + Σ_i (1 + c_i) G_{D_i}),   every G_b ⪰ 0.
#       With --projection the walls (u = 0) and the interface continuity are
#       instead imposed by projection, u = Z ũ with shared interface unknowns, so
#       G_b = Zᵀ (H_y ⊗ M_x + M_y ⊗ H_x) Z and W = ZᵀWZ; flux continuity holds
#       naturally (see multiblock in forward2d.jl). The reference stays SAT.
#  Solves: sparse Cholesky of the real SPD 𝒜 + |s| W, exact for real s and a
#       preconditioner for GMRES for s = iω (the preconditioned spectrum
#       (λ + iω)/(λ + ω) lies in a half-disc away from 0).
#
#  New in 2D: at a corner of a sharp target the solution behaves like r^α with
#  α < 1. For one quadrant with conductivity K times that of the other three, α
#  is the smallest root of the transmission conditions in x = απ/4,
#      K sin x cos 3x + cos x sin 3x = 0   or   K sin 3x cos x + sin x cos 3x = 0.
#  On uniform grids this limits the data, a smooth functional, to about h^(2α)
#  (the rate for finite elements on quasi-uniform meshes) whatever the order.
#  Smooth targets have no such singularity.
#
#  Checks:
#    1. structure: affine, symmetric, every G ⪰ 0, the Gauss–Radau node bound;
#    2. convergence of F at the frequencies svals against a reference on a grid
#       twice as fine as the finest one tested (for sharp targets LGL 8 multiblock
#       with SATs, for smooth targets SBP 6 on one block); for the multiblock
#       layout also, as a control, on the same blocks without contrast (c = 0).
# =============================================================================

const MAKE_PLOTS = true   # set to false to skip loading Plots

using Dates: now
using LinearAlgebra
using Printf
using Serialization
using SparseArrays
include(joinpath(@__DIR__, "..", "forward2d.jl"))              # k0, heaters, svals, the test problem, multiblock, the solves

MAKE_PLOTS && using Plots

const PROFILE = "--smooth" in ARGS ? :smooth : :sharp                     # of the targets
const LAYOUT = PROFILE == :smooth || "--single" in ARGS ? :single : :blocks   # of the SBP grid
const METHOD = "--projection" in ARGS ? :projection : :sat    # multiblock interfaces and walls
METHOD == :projection && LAYOUT != :blocks && error("--projection is for the multiblock layout")
const BASIS = "--lgl" in ARGS ? :lgl : :fd                   # multiblock 1D operators
BASIS == :lgl && LAYOUT != :blocks && error("--lgl is for the multiblock layout")
const δ = 0.1                                     # transition width of smooth targets

unit_c(i) = [j == i ? 1.0 : 0.0 for j in eachindex(c_true)]

# C^∞ step from 0 (t ≤ 0) to 1 (t ≥ 1), and the smooth target profile for the
# rectangle t = (x₀, x₁, y₀, y₁): 1/2 on its edges, 1 at distance δ/2 inside
smoothstep(t) = t <= 0 ? 0.0 : t >= 1 ? 1.0 : (f = exp(-1 / t); f / (f + exp(-1 / (1 - t))))
ψ(x, y, t) = smoothstep((x - t[1]) / δ + 0.5) * smoothstep((t[2] - x) / δ + 0.5) *
             smoothstep((y - t[3]) / δ + 0.5) * smoothstep((t[4] - y) / δ + 0.5)

# A model is (; x, y, W, op, h): grid points, the diagonal norm, c ↦ 𝒜(c) and h.

# -----------------------------------------------------------------------------
# Finite volumes, arithmetic (or harmonic) face averages
# -----------------------------------------------------------------------------
function fv_model(N; average = :arithmetic)
    h = 1 / N
    xc = h .* ((1:N) .- 0.5)
    overlap(a, lo, hi) = max(0.0, min(a + h / 2, hi) - max(a - h / 2, lo)) / h
    φ = PROFILE == :sharp ?
        [[overlap(xc[i], t[1], t[2]) * overlap(xc[j], t[3], t[4]) for i in 1:N, j in 1:N] for t in targets] :
        [[ψ(xc[i], xc[j], t) for i in 1:N, j in 1:N] for t in targets]
    lin = LinearIndices((N, N))
    function op(c)
        kc = k0 .* (1 .+ sum(c[t] .* φ[t] for t in eachindex(targets)))
        avg(a, b) = average == :arithmetic ? (a + b) / 2 : 2a * b / (a + b)
        I_, J_, V_ = Int[], Int[], Float64[]
        face!(p, q, w) = (append!(I_, (p, q, p, q)); append!(J_, (p, q, q, p));
                          append!(V_, (w, w, -w, -w)))
        for j in 1:N, i in 1:N
            p = lin[i, j]
            i < N && face!(p, lin[i + 1, j], avg(kc[i, j], kc[i + 1, j]))
            j < N && face!(p, lin[i, j + 1], avg(kc[i, j], kc[i, j + 1]))
            nb = (i == 1) + (i == N) + (j == 1) + (j == N)    # Dirichlet faces at h/2
            nb > 0 && (push!(I_, p); push!(J_, p); push!(V_, 2nb * kc[i, j]))
        end
        return sparse(I_, J_, V_, N^2, N^2)
    end
    return (; x = vec([xc[i] for i in 1:N, j in 1:N]), y = vec([xc[j] for i in 1:N, j in 1:N]),
            W = Diagonal(fill(h^2, N^2)), op, h)
end

# SBP of order acc with r intervals per 0.05 (h = 0.05 / r), or with --lgl spectral
# elements of degree acc, r per 0.05 (h = 0.05 / (acc r) on average)
sbp_model(acc, r) = LAYOUT == :blocks ? sbp_blocks_model(acc, r) : sbp_single_model(acc, r)

# -----------------------------------------------------------------------------
# SBP-SAT on one block, variable coefficients
# -----------------------------------------------------------------------------
function sbp_single_model(acc, r)
    L = sbp_varcoef_block(acc, 0.0, 1.0, 20r)
    n1 = length(L.x)
    lin = LinearIndices((n1, n1))
    e0, eN = sparsevec([1], [1.0], n1), sparsevec([n1], [1.0], n1)
    d0, dN = sparse(L.d0), sparse(L.dN)
    S0, SN = e0 * d0' + d0 * e0', eN * dN' + dN * eN'
    P0, PN = e0 * e0', eN * eN'
    # 𝒜 for the coefficient K on the grid, linear in K: on every grid line the 1D
    # operator with the Dirichlet SATs of 1D, weighted by the norm across the lines
    function assemble(K)
        I_, J_, V_ = Int[], Int[], Float64[]
        for dir in 1:2, j in 1:n1
            b = dir == 1 ? K[:, j] : K[j, :]
            all(iszero, b) && continue
            idx = dir == 1 ? lin[:, j] : lin[j, :]
            A1 = (allequal(b) ? b[1] * L.M1 : L.M(b)) + b[1] * S0 + (κ * b[1] / L.β) * P0 -
                 b[end] * SN + (κ * b[end] / L.β) * PN
            ii, jj, vv = findnz(A1)
            append!(I_, idx[ii]); append!(J_, idx[jj]); append!(V_, L.H[j] .* vv)
        end
        return sparse(I_, J_, V_, n1^2, n1^2)
    end
    X, Y = [L.x[i] for i in 1:n1, j in 1:n1], [L.x[j] for i in 1:n1, j in 1:n1]
    # target weights at the nodes, no averaging: ψ_i, or for sharp targets the
    # indicator of the closed rectangle (nodes on an edge take the target value)
    tol = 1e-12
    inside(x, y, t) = t[1] - tol <= x <= t[2] + tol && t[3] - tol <= y <= t[4] + tol
    weight(x, y, t) = PROFILE == :smooth ? ψ(x, y, t) : Float64(inside(x, y, t))
    φs = [weight.(X, Y, Ref(t)) for t in targets]
    G = [assemble(k0 .* (1 .- sum(φs))), (assemble(k0 .* φ) for φ in φs)...]   # background, targets
    op(c) = G[1] + sum((1 + c[t]) * G[t + 1] for t in eachindex(targets))
    return (; x = vec(X), y = vec(Y), W = Diagonal(vec(L.H * L.H')), op, h = 0.05 / r, G,
            blocks = [(; x = L.x, y = L.x, idx = 1:(n1^2))], Z = I, assemble, φs)
end

# -----------------------------------------------------------------------------
# SBP-SAT multiblock, sharp targets
# -----------------------------------------------------------------------------
sbp_blocks_model(acc, r; method = METHOD, basis = BASIS) = targets_model(acc, r; method, basis)

# -----------------------------------------------------------------------------
# Solves and data
# -----------------------------------------------------------------------------
solve_data(m, c) = forward_data(m.x, m.y, m.W, m.op(c))

# max over s of the entrywise error in F, relative to max |F_ref| at that s
data_error(sol, ref) = maximum(maximum(abs, a.F - r.F) / maximum(abs, r.F) for (a, r) in zip(sol, ref))

# -----------------------------------------------------------------------------
# 1. Structure
# -----------------------------------------------------------------------------
# ‖𝒜(c) - 𝒜₀ - Σ c_i 𝒜_i‖/‖𝒜(c)‖; for the smooth SBP model, whose op is affine by
# construction, 𝒜(c) is assembled directly from k = k0 (1 + Σ c_i ψ_i)
function affine_defect(m, c)
    A0 = m.op(zero(c_true))
    lin = A0 + sum(c[i] * (m.op(unit_c(i)) - A0) for i in eachindex(c))
    A = hasproperty(m, :assemble) ? m.assemble(k0 .* (1 .+ sum(c .* m.φs))) : m.op(c)
    return norm(A - lin) / norm(A)
end

# λ_min / λ_max of a symmetric positive semidefinite candidate, on its support
function psd_ratio(G)
    idx = unique(rowvals(dropzeros(G)))
    λ = eigvals(Symmetric(Matrix(G[idx, idx])))
    return first(λ) / last(λ)
end

# λ_min(W⁻¹𝒜) by inverse iteration
function λmin_W(A, W)
    C = cholesky(Symmetric(A))
    x, λ = ones(size(A, 1)), Inf
    for _ in 1:500
        y = C \ (W * x)
        x = y / sqrt(dot(y, W * y))
        λnew = dot(x, A * x)
        abs(λnew - λ) <= 1e-13 * λnew && return λnew
        λ = λnew
    end
    return λ
end

function corner_exponent(K)
    f(α, mode) = (x = α * π / 4; mode == 1 ? K * sin(x) * cos(3x) + cos(x) * sin(3x) :
                                           K * sin(3x) * cos(x) + sin(x) * cos(3x))
    best = 2.0
    for mode in 1:2
        αs = range(0.01, 1.99, length = 2000)
        k = findfirst(k -> sign(f(αs[k], mode)) != sign(f(αs[k + 1], mode)), 1:(length(αs) - 1))
        k === nothing && continue
        a, b = αs[k], αs[k + 1]
        for _ in 1:60
            mid = (a + b) / 2
            sign(f(a, mode)) == sign(f(mid, mode)) ? (a = mid) : (b = mid)
        end
        best = min(best, (a + b) / 2)
    end
    return best
end


# -----------------------------------------------------------------------------
# Compute the numbers. The report and the plot use only what these return, so
# they are saved once and a replot needs no solves.
# -----------------------------------------------------------------------------
const NAME = "sbp_vs_fv_2d" * (PROFILE == :smooth ? "_smooth" : LAYOUT == :single ? "_single" : "") *
             (BASIS == :lgl ? "_lgl" : "") * (METHOD == :projection ? "_projection" : "")
const RESULTS_DIR = joinpath(@__DIR__, "..", "results")
const RESULTS_FILE = joinpath(RESULTS_DIR, NAME * "_results.jls")
const REF_FILE = joinpath(RESULTS_DIR, "sbp_vs_fv_2d_reference_$PROFILE.jls")
const r_tests = (4, 6, 8, 12, 16)
# the SBP methods of the convergence study: (name, order or degree, refinements r)
const SBP_RUNS = BASIS == :fd ? [("SBP $p", p, r_tests) for p in (2, 4, 6)] :
                 [("LGL 2", 2, (2, 3, 4, 6, 8)), ("LGL 4", 4, (1, 2, 3, 4)), ("LGL 8", 8, (1, 2))]
# the reference solver, at h = 1/640: for sharp targets LGL 8 multiblock with SATs
# (4 elements per 0.05), for smooth targets SBP 6 on one block
const REF = PROFILE == :sharp ? (name = "LGL 8 multiblock with SATs", acc = 8, r = 4) :
                                (name = "SBP 6 single block", acc = 6, r = 32)
const cs_affine = ([4.0, -0.5, 2.0], [-0.9, 3.0, 0.2])
const node_cs = ([-0.9, 0.0, 0.0], [-0.5, 1.0, 4.0], [1.0, 1.0, 1.0], [4.0, -0.5, 2.0], [4.0, 4.0, 4.0])
# saved with the numbers; a change here makes the next run recompute
const settings = (; PROFILE, LAYOUT, METHOD, BASIS, δ, k0, c_true, xcuts, ycuts, target_blocks, heaters, w_heater,
                  svals, κ, REF, SBP_RUNS)
const ref_settings = (; PROFILE, δ, k0, c_true, xcuts, ycuts, target_blocks, heaters, w_heater, svals, κ, REF)

# the reference data, from the most accurate solver for the targets (for sharp
# targets a multiblock one, whose blocks follow the jumps in k). Shared by the
# variants and saved in results/; recomputed only when its settings change.
function reference_data()
    if isfile(REF_FILE)
        saved = deserialize(REF_FILE)
        saved.settings == ref_settings && return saved.ref, saved.info
    end
    time_ref = @elapsed begin
        ref_model = PROFILE == :sharp ? sbp_blocks_model(REF.acc, REF.r; method = :sat, basis = :lgl) :
                                        sbp_single_model(REF.acc, REF.r)
        sol = solve_data(ref_model, c_true)
    end
    ref = [(; F = s.F) for s in sol]
    info = (; h = ref_model.h, N = length(ref_model.x), time = time_ref, its = maximum(getfield.(sol, :its)))
    mkpath(RESULTS_DIR)
    serialize(REF_FILE, (; settings = ref_settings, ref, info))
    return ref, info
end

# 1. structure (FV with 72 × 72 cells, the second and third SBP methods on their
#    coarsest grid)
function compute_structure()
    fv, fvh = fv_model(72), fv_model(72; average = :harmonic)
    (n2, p2, r2), (n3, p3, r3) = SBP_RUNS[2], SBP_RUNS[3]
    s2, s3 = sbp_model(p2, first(r2)), sbp_model(p3, first(r3))
    affine = [(name, [affine_defect(m, c) for c in cs_affine])
              for (name, m) in (("FV arithmetic", fv), ("FV harmonic", fvh), (n2, s2), (n3, s3))]
    models = map((("FV", fv), (n2, s2), (n3, s3))) do (name, m)
        A0 = m.op(zero(c_true))
        λ0 = λmin_W(A0, m.W)
        (; name, N = size(A0, 1), h = m.h, asym = norm(A0 - A0', Inf), λ0,
         A_ratio = [psd_ratio(m.op(unit_c(i)) - A0) for i in eachindex(c_true)],
         G_ratio = hasproperty(m, :G) ? (extrema(psd_ratio.(m.G))..., length(m.G)) : nothing,
         node = [λmin_W(m.op(c), m.W) / (min(1, minimum(1 .+ c)) * λ0) for c in node_cs])
    end
    return (; affine, models, αs = [corner_exponent(1 + c) for c in c_true])
end

# 2. convergence of the data, and the control without contrast
function compute_convergence()
    ref, ref_info = reference_data()
    conv = Dict{String, Any}()
    for (name, models) in (("FV", [() -> fv_model(N) for N in (36, 72, 144, 288, 576)]),
                           [(name, [() -> sbp_model(p, r) for r in rs]) for (name, p, rs) in SBP_RUNS]...)
        h, N, e, t = Float64[], Int[], Float64[], Float64[]
        for mk in models
            tsec = @elapsed begin
                m = mk()
                push!(e, data_error(solve_data(m, c_true), ref))
            end
            push!(h, m.h); push!(N, length(m.x)); push!(t, tsec)
        end
        conv[name] = (; h, N, eF = e, t)
    end
    # control for the multiblock layout: the same blocks without contrast (c = 0),
    # where the solution is smooth, against LGL 8 with SATs at h = 1/480
    LAYOUT == :blocks || return (; ref_info, conv)
    ref0 = solve_data(sbp_blocks_model(8, 3; method = :sat, basis = :lgl), zero(c_true))
    for (name, p, rs) in SBP_RUNS[2:3]
        h, e = Float64[], Float64[]
        for r in rs[1:max(2, end - 1)]
            m = sbp_model(p, r)
            push!(h, m.h); push!(e, data_error(solve_data(m, zero(c_true)), ref0))
        end
        conv["$name, c = 0"] = (; h, eF = e)
    end
    return (; ref_info, conv)
end

# one solution for the plot: heater 2, s = 10i, the second SBP method at h = 1/160
function compute_field()
    name, p, _ = SBP_RUNS[2]
    m = sbp_model(p, BASIS == :fd ? 8 : 2)
    k = findfirst(==(10im), svals)
    return (; u = m.Z * real(solve_data(m, c_true)[k].U[:, 2]), blocks = m.blocks, name,
            invh = round(Int, 1 / m.h))
end

# the block grid values on the global tensor grid (shared nodes once), for one heatmap
# however many blocks or elements there are
function gridded(u, blocks)
    key(v) = round.(v, digits = 12)
    xs = sort(unique(key(reduce(vcat, [b.x for b in blocks]))))
    ys = sort(unique(key(reduce(vcat, [b.y for b in blocks]))))
    U = fill(NaN, length(ys), length(xs))
    for b in blocks
        U[searchsortedfirst.(Ref(ys), key(b.y)), searchsortedfirst.(Ref(xs), key(b.x))] .=
            permutedims(reshape(u[b.idx], length(b.x), length(b.y)))
    end
    return xs, ys, U
end

# -----------------------------------------------------------------------------
# Report and plot from the numbers
# -----------------------------------------------------------------------------
rate(h, e) = [log(e[i] / e[i + 1]) / log(h[i] / h[i + 1]) for i in 1:(length(e) - 1)]

function report(R)
    S, C = R.structure, R.convergence
    println("\nTargets: ", PROFILE == :smooth ? "smooth, transition width δ = $δ" : "sharp",
            ", SBP ", LAYOUT == :single ? "single block" :
                      (BASIS == :fd ? "multiblock" : "multiblock with LGL elements") *
                      (METHOD == :sat ? " with SATs" : " by projection"))
    println("\n1. Structure")
    @printf("   affine defect ‖𝒜(c) - 𝒜₀ - Σ c_i 𝒜_i‖/‖𝒜(c)‖ at c = %s and %s:\n", cs_affine...)
    for (name, d) in S.affine
        @printf("     %-13s  %.1e  %.1e\n", name, d...)
    end
    for m in S.models
        @printf("   %-5s 1/h = %d, %d unknowns, symmetric to %.0e, λ_min(W⁻¹𝒜₀) = %.4f (2π² = %.4f)\n",
                m.name, round(Int, 1 / m.h), m.N, m.asym, m.λ0, 2π^2)
        @printf("         λ_min/λ_max of 𝒜_1, 𝒜_2, 𝒜_3: %s\n", join([@sprintf("%.1e", r) for r in m.A_ratio], ", "))
        m.G_ratio === nothing ||
            @printf("         λ_min/λ_max of the %d pieces G: between %.1e and %.1e\n",
                    m.G_ratio[3], m.G_ratio[1:2]...)
        @printf("         node bound λ_min(W⁻¹𝒜(c)) / (min(1, min_i(1+c_i)) λ_min(W⁻¹𝒜₀)): %s\n",
                join([@sprintf("%.3f", r) for r in m.node], ", "))
    end
    PROFILE == :sharp &&
        @printf("   corner exponents α for K = %s: %s, so the data converge at about h^%.2f at best\n",
                join(1 .+ c_true, ", "), join([@sprintf("%.3f", a) for a in S.αs], ", "), 2minimum(S.αs))

    println("\n2. Convergence, k / k0 = ", join(1 .+ c_true, ", "), " in the targets, s = ",
            join(string.(svals), ", "))
    r = C.ref_info
    @printf("   reference: %s at h = 1/%d, %d unknowns, %.0f s, GMRES iterations ≤ %d\n",
            REF.name, round(Int, 1 / r.h), r.N, r.time, r.its)
    for name in ("FV", first.(SBP_RUNS)...)
        c = C.conv[name]
        rF = rate(c.h, c.eF)
        println("   $name")
        @printf("     %6s  %9s  %10s  %6s  %7s\n", "1/h", "unknowns", "error F", "rate", "time")
        for i in eachindex(c.h)
            @printf("     %6d  %9d  %10.2e  %6s  %6.1fs\n", round(Int, 1 / c.h[i]), c.N[i], c.eF[i],
                    i == 1 ? "" : @sprintf("%.2f", rF[i - 1]), c.t[i])
        end
    end
    LAYOUT == :blocks || return
    println("   control, c = 0 (same 25 blocks, smooth solution), reference LGL 8 with SATs at h = 1/480")
    for (name, _, _) in SBP_RUNS[2:3]
        c = C.conv["$name, c = 0"]
        @printf("     %s at 1/h = %s: errors %s, rates %s\n", name, join(round.(Int, 1 ./ c.h), ", "),
                join([@sprintf("%.2e", x) for x in c.eF], ", "),
                join([@sprintf("%.2f", x) for x in rate(c.h, c.eF)], ", "))
    end
end

# the set-up, one solution, the convergence
function plot_results(R)
    conv, αs, field = R.convergence.conv, R.structure.αs, R.field
    names = first.(SBP_RUNS)
    colors = Dict("FV" => "#2a78d6", (names .=> ["#eb6834", "#1baf7a", "#eda100"])...)
    shapes = Dict("FV" => :circle, (names .=> [:utriangle, :diamond, :rect])...)
    box = (aspect_ratio = :equal, xlims = (0, 1), ylims = (0, 1), framestyle = :box,
           xlabel = "x", ylabel = "y")
    # set-up: k, block edges (sharp targets), heaters
    xs = range(0, 1, length = 401)
    profile(x, y, t) = PROFILE == :sharp ? Float64(t[1] < x < t[2] && t[3] < y < t[4]) : ψ(x, y, t)
    kxy(x, y) = k0 * (1 + sum(c_true[i] * profile(x, y, targets[i]) for i in eachindex(targets)))
    p1 = heatmap(xs, xs, [kxy(x, y) for y in xs, x in xs]; box..., color = :viridis,
                 title = LAYOUT == :blocks ? "k / k0, SBP blocks (dotted), heaters (red)" :
                                             "k / k0, one SBP block, heaters (red)")
    if LAYOUT == :blocks
        vline!(p1, xcuts[2:(end - 1)], color = :white, ls = :dot, label = "")
        hline!(p1, ycuts[2:(end - 1)], color = :white, ls = :dot, label = "")
    end
    scatter!(p1, first.(heaters), last.(heaters), color = :red, ms = 5, msw = 0, label = "")
    # one solution
    xg, yg, U = gridded(field.u, field.blocks)
    cl = maximum(abs, field.u)
    p2 = heatmap(xg, yg, U; box..., color = :balance, clims = (-cl, cl), colorbar = false,
                 title = "Re u, heater 2, s = 10i ($(field.name), h = 1/$(field.invh))")
    for t in targets
        plot!(p2, [t[1], t[2], t[2], t[1], t[1]], [t[3], t[3], t[4], t[4], t[3]], color = :black,
              lw = 1, label = "")
    end
    # convergence; rates are least-squares fits over the last three points
    mean(v) = sum(v) / length(v)
    fit_rate(h, e) = (k = max(1, length(h) - 2):length(h); X = log.(1 ./ h[k]);
                      -sum((X .- mean(X)) .* log.(e[k])) / sum((X .- mean(X)) .^ 2))
    ticks = [40, 80, 160, 320, 640]
    emin = floor(Int, log10(minimum(minimum(filter(>(0), c.eF)) for c in values(conv))))
    p3 = plot(xscale = :log10, yscale = :log10, xlabel = "1/h", ylabel = "relative error in F",
              legend = :bottomleft, gridalpha = 0.15, framestyle = :box, xlims = (30, 700),
              ylims = (10.0^emin, 3e-2), yticks = 10.0 .^ (emin:-2), xticks = (ticks, string.(ticks)),
              title = "data F(s), max over s and entries")
    for name in ("FV", names...)
        c = conv[name]
        plot!(p3, 1 ./ c.h, c.eF, color = colors[name], lw = 2, marker = shapes[name], ms = 5, msw = 0,
              label = @sprintf("%s (rate %.1f)", name, fit_rate(c.h, c.eF)))
    end
    LAYOUT == :blocks && for name in names[2:3]
        c = conv["$name, c = 0"]
        plot!(p3, 1 ./ c.h, c.eF, color = colors[name], lw = 2, ls = :dash, marker = shapes[name],
              ms = 4, msw = 0, label = @sprintf("%s, no contrast (rate %.1f)", name, fit_rate(c.h, c.eF)))
    end
    if LAYOUT == :blocks              # the corner rate, which limits the multiblock solver
        q = 2minimum(αs)
        hr = [1 / 600, 1 / 60]
        e0, h0 = conv[names[3]].eF[end], conv[names[3]].h[end]
        plot!(p3, 1 ./ hr, e0 .* (hr ./ h0) .^ q, color = :gray, ls = :dot, lw = 1.5,
              label = @sprintf("h^%.2f (corners)", q))
    end
    fig = plot(p1, p2, p3, layout = Plots.grid(1, 3, widths = [0.3, 0.27, 0.43]), size = (1750, 560),
               left_margin = 8Plots.mm, bottom_margin = 6Plots.mm)
    savefig(fig, joinpath(@__DIR__, NAME * ".png"))
    println("\nSaved $NAME.png")
end

# -----------------------------------------------------------------------------
# Run: load the saved numbers if they match the settings, else compute and save
# -----------------------------------------------------------------------------
R = isfile(RESULTS_FILE) && !("--recompute" in ARGS) ? deserialize(RESULTS_FILE) : nothing
if R !== nothing && R.settings == settings
    println("Loaded the numbers from results/$(basename(RESULTS_FILE)) (computed $(R.computed)); ",
            "add --recompute to recompute them")
else
    R !== nothing && println("The settings have changed since $(basename(RESULTS_FILE)) was saved")
    println("Computing (about 4 minutes) ...")
    R = (; settings, computed = string(now()), structure = compute_structure(),
         convergence = compute_convergence(), field = compute_field())
    mkpath(RESULTS_DIR)
    serialize(RESULTS_FILE, R)
    println("Saved the numbers to results/$(basename(RESULTS_FILE))")
end
report(R)
MAKE_PLOTS && plot_results(R)
