# =============================================================================
#  1D test of the forward model for the thermal project: SBP-SAT with blocks
#  aligned with the target, against finite volumes with arithmetic face averages.
#
#  Run from the repository root:
#      julia --project=. exploratory/sbp_vs_fv_1d.jl
# =============================================================================
#
#  Problem (the 1D version of the slides' forward model, in the frequency domain):
#      -(k u')' + s u = b_l(x)  on (0, 1),   u(0) = u(1) = 0,
#      k(x) = k0 (1 + c χ_D(x)),   D = (0.31, 0.68),
#  with two heaters = sensors b_1, b_2 (Gaussians at x = 0.15 and 0.85, outside D)
#  and the data
#      F_jl(s) = ∫ b_j u_l dx,   a symmetric 2 × 2 matrix.
#
#  Both discretizations are written in symmetric form,
#      (𝒜(c) + s W) u_l = W b_l,    F_jl = b_jᵀ W u_l,
#  with W the diagonal norm and 𝒜(c) = 𝒜₀ + c 𝒜₁, 𝒜₀ ≻ 0, 𝒜₁ ⪰ 0. The slides'
#  A_c is W⁻¹𝒜(c), self-adjoint in the W inner product.
#
#  FV:  N cells of size h, cell value k_i = k0 (1 + c φ_i) with φ_i the fraction
#       of cell i inside D, arithmetic face averages k_{i+½} = (k_i + k_{i+1})/2,
#       Dirichlet faces at distance h/2, W = h I. The target edges cut cells for
#       every N used here, as they will in 2D.
#  SBP: three blocks (0, 0.31), (0.31, 0.68), (0.68, 1) with constant k in each
#       and the second-derivative operators of Mattsson & Nordström (2004),
#           H D2 = -M - e₀ d₀ᵀ + e_N d_Nᵀ,   M = Mᵀ ⪰ 0,
#       coupled by symmetric (adjoint-consistent) SATs. The bilinear form is
#           Σ_b k_b vᵀ M_b u
#         + at a Dirichlet end:  ± k (v₀ d₀u + u₀ d₀v) + τ u₀ v₀,
#         + at an interface:     -{k u'}[v] - {k v'}[u] + τ [u][v],
#       with [u] = u_L - u_R and {k u'} = (k_L d_N^L u_L + k_R d₀^R u_R)/2.
#       The borrowing M ⪰ β (d₀d₀ᵀ + d_Nd_Nᵀ) (β = α h, computed per block)
#       gives positivity for τ ≥ k/β at a Dirichlet end, and for τ = τ_L + τ_R
#       with τ_side ≥ k_side/(4 β_side) at an interface. With these penalties
#       (times κ = 2) each term is linear in one block's k and positive
#       semidefinite on its own, so
#           𝒜(c) = Σ_b k_b G_b,   G_b ⪰ 0,   𝒜₁ = k0 G_target,
#       and λ_min(W⁻¹𝒜(c)) ≥ min(1, 1 + c) λ_min(W⁻¹𝒜₀): a Gauss–Radau node
#       a(c) > 0 that costs nothing online.
#
#  Checks:
#    1. structure: affine (harmonic face averages for comparison, which are not),
#       symmetric, G_b ⪰ 0 and 𝒜₁ ⪰ 0, the node bound;
#    2. convergence of F at lock-in frequencies s = iω and one real s, and of
#       the SBP solution, against SBP order 8 on a grid twice as fine as the
#       finest SBP grid tested (a finer reference is limited by round-off, since
#       cond(W⁻¹𝒜) grows like h⁻²).
# =============================================================================

const MAKE_PLOTS = true   # set to false to skip loading Plots

using LinearAlgebra
using Printf
using SparseArrays
include(joinpath(@__DIR__, "..", "sbp_operators.jl"))           # sbp_block

MAKE_PLOTS && using Plots

const k0 = 1.0
const c_true = 4.0                    # k = 5 k0 in the target
const target = (0.31, 0.68)
const heaters = (0.15, 0.85)          # centres of the Gaussian heaters = sensors
const w_heater = 0.04
const svals = [1.0im, 10.0im, 100.0im, 10.0]   # lock-in s = iω, and one real s
const κ = 2.0                         # safety factor on the minimal penalties

heater(x, xj) = exp(-(x - xj)^2 / (2w_heater^2))

# A model is (; x, W, op): grid points, the diagonal norm and c ↦ 𝒜(c).

# -----------------------------------------------------------------------------
# Finite volumes, arithmetic (or harmonic) face averages
# -----------------------------------------------------------------------------
function fv_model(N; average = :arithmetic)
    h = 1 / N
    x = h .* ((1:N) .- 0.5)
    φ = [max(0.0, min(xi + h / 2, target[2]) - max(xi - h / 2, target[1])) / h for xi in x]
    function op(c)
        kc = k0 .* (1 .+ c .* φ)
        I_, J_, V_ = Int[], Int[], Float64[]
        add!(i, j, v) = (push!(I_, i); push!(J_, j); push!(V_, v))
        for i in 1:(N - 1)
            kf = average == :arithmetic ? (kc[i] + kc[i + 1]) / 2 :
                 2kc[i] * kc[i + 1] / (kc[i] + kc[i + 1])
            add!(i, i, kf / h); add!(i + 1, i + 1, kf / h)
            add!(i, i + 1, -kf / h); add!(i + 1, i, -kf / h)
        end
        add!(1, 1, 2kc[1] / h); add!(N, N, 2kc[N] / h)   # Dirichlet faces at h/2
        return sparse(I_, J_, V_, N, N)
    end
    return (; x = collect(x), W = Diagonal(fill(h, N)), op)
end

# -----------------------------------------------------------------------------
# SBP-SAT, one block per constant-k piece
# -----------------------------------------------------------------------------
const edges = (0.0, target..., 1.0)
const blocks_n0 = (12, 15, 13)        # intervals per block on the coarsest grid, h ≈ 1/40

# the pieces G_b, with 𝒜(c) = k0 (G_1 + (1 + c) G_2 + G_3); `level` halves h
function sbp_model(acc, level)
    blocks = [sbp_block(acc, edges[b], edges[b + 1], blocks_n0[b] * 2^level) for b in 1:3]
    sizes = [length(B.x) for B in blocks]
    offs = cumsum([0; sizes[1:(end - 1)]])
    Ntot = sum(sizes)
    vec_in(b, idx, v) = dropzeros!(sparsevec(offs[b] .+ idx, v, Ntot))
    e_left(b) = vec_in(b, [1], [1.0])
    e_right(b) = vec_in(b, [sizes[b]], [1.0])
    sym(a, d) = a * d' + d * a'
    G = map(1:3) do b
        B = blocks[b]
        n1 = sizes[b]
        d0, dN = vec_in(b, 1:n1, B.d0), vec_in(b, 1:n1, B.dN)
        Gb = spzeros(Ntot, Ntot)
        Gb[offs[b] .+ (1:n1), offs[b] .+ (1:n1)] = B.M
        if b == 1                     # Dirichlet at x = 0
            Gb += sym(e_left(b), d0) + (κ / B.β) * e_left(b) * e_left(b)'
        else                          # interface, this block on the right side
            j = e_right(b - 1) - e_left(b)
            Gb += -sym(j, d0) / 2 + (κ / (4B.β)) * j * j'
        end
        if b == 3                     # Dirichlet at x = 1
            Gb += -sym(e_right(b), dN) + (κ / B.β) * e_right(b) * e_right(b)'
        else                          # interface, this block on the left side
            j = e_right(b) - e_left(b + 1)
            Gb += -sym(j, dN) / 2 + (κ / (4B.β)) * j * j'
        end
        Gb
    end
    op(c) = k0 * (G[1] + (1 + c) * G[2] + G[3])
    return (; x = reduce(vcat, [B.x for B in blocks]), W = Diagonal(reduce(vcat, [B.H for B in blocks])),
            op, G, sizes)
end

# -----------------------------------------------------------------------------
# Data F(s) and the states, for each s in svals
# -----------------------------------------------------------------------------
function solve_data(m, c)
    A = m.op(c)
    Bm = hcat([heater.(m.x, xj) for xj in heaters]...)
    WB = m.W * Bm
    map(svals) do s
        U = lu(A + s * m.W) \ WB
        (F = transpose(Bm) * (m.W * U), U = U)
    end
end

# max over s of the entrywise error in F, relative to max |F_ref| at that s
data_error(sol, ref) = maximum(maximum(abs, a.F - r.F) / maximum(abs, r.F) for (a, r) in zip(sol, ref))

# -----------------------------------------------------------------------------
# 1. Structure
# -----------------------------------------------------------------------------
affine_defect(m, c) = (A0 = m.op(0.0); A1 = m.op(1.0) - A0;
                       norm(m.op(c) - (A0 + c * A1)) / norm(m.op(c)))
# eigenvalues of W^{-1/2} 𝒜 W^{-1/2}, i.e. of W⁻¹𝒜
λ_W(m, A) = eigvals(Symmetric(Matrix(Diagonal(1 ./ sqrt.(m.W.diag)) * A * Diagonal(1 ./ sqrt.(m.W.diag)))))

println("\n1. Structure (FV with N = 80 cells, SBP at h ≈ 1/80)")
fv, fvh = fv_model(80), fv_model(80; average = :harmonic)
sb4, sb6 = sbp_model(4, 1), sbp_model(6, 1)
@printf("   affine defect ‖𝒜(c) - 𝒜₀ - c𝒜₁‖/‖𝒜(c)‖ at c = 4 and c = -0.9:\n")
for (name, m) in (("FV arithmetic", fv), ("FV harmonic  ", fvh), ("SBP 4        ", sb4), ("SBP 6        ", sb6))
    @printf("     %s  %.1e  %.1e\n", name, affine_defect(m, 4.0), affine_defect(m, -0.9))
end
for (name, m) in (("FV   ", fv), ("SBP 4", sb4), ("SBP 6", sb6))
    A0, A1 = m.op(0.0), m.op(1.0) - m.op(0.0)
    λ1 = eigvals(Symmetric(Matrix(A1)))
    @printf("   %s symmetric to %.0e, λ_min(𝒜₁)/λ_max(𝒜₁) = %.1e, λ_min(W⁻¹𝒜₀) = %.4f (π² = %.4f)\n",
            name, norm(A0 - A0', Inf), first(λ1) / last(λ1), first(λ_W(m, A0)), π^2)
    if hasproperty(m, :G)
        @printf("         each piece: λ_min(G_b)/λ_max(G_b) = %s\n",
                join([@sprintf("%.1e", (λ = eigvals(Symmetric(Matrix(Gb))); first(λ) / last(λ))) for Gb in m.G], ", "))
    end
    λ0 = first(λ_W(m, A0))
    ratios = [first(λ_W(m, m.op(c))) / (min(1, 1 + c) * λ0) for c in (-0.9, -0.5, 1.0, 4.0)]
    @printf("         node bound λ_min(W⁻¹𝒜(c)) / (min(1, 1+c) λ_min(W⁻¹𝒜₀)) at c = -0.9, -0.5, 1, 4: %s\n",
            join([@sprintf("%.3f", r) for r in ratios], ", "))
end

# -----------------------------------------------------------------------------
# 2. Convergence of the data and of the SBP solution
# -----------------------------------------------------------------------------
# SBP grids at levels 0, …, ref_level - 1 are tested; a finer reference than
# ref_level is limited by round-off (cond(W⁻¹𝒜) ∝ h⁻²)
const ref_level = 5
println("\n2. Convergence, k = $(k0 * (1 + c_true)) in the target, s = ",
        join(string.(svals), ", "))
time_ref = @elapsed begin
    ref_model = sbp_model(8, ref_level)
    ref = solve_data(ref_model, c_true)
end
ref_accuracy = data_error(solve_data(sbp_model(6, ref_level), c_true), ref)
@printf("   reference: SBP 8 with %d unknowns (%.1f s); SBP 6 on the same grid differs by %.1e\n",
        length(ref_model.x), time_ref, ref_accuracy)

# reference values on the points of a coarser SBP grid (the grids are nested)
function restrict_ref(level)
    stride = 2^(ref_level - level)
    offs = cumsum([0; ref_model.sizes[1:(end - 1)]])
    reduce(vcat, [offs[b] .+ (1:stride:ref_model.sizes[b]) for b in 1:3])
end

rate(N, e) = [log(e[i] / e[i + 1]) / log(N[i + 1] / N[i]) for i in 1:(length(e) - 1)]
results = Dict{String, Any}()

let N = Int[], e = Float64[]
    for k in 0:7
        m = fv_model(20 * 2^k)
        push!(N, length(m.x)); push!(e, data_error(solve_data(m, c_true), ref))
    end
    results["FV"] = (; N, eF = e)
end
for acc in (2, 4, 6)
    N, eF, eu = Int[], Float64[], Float64[]
    for level in 0:(ref_level - 1)
        m = sbp_model(acc, level)
        sol = solve_data(m, c_true)
        idx = restrict_ref(level)
        push!(N, length(m.x)); push!(eF, data_error(sol, ref))
        # solution error, heater 1, s = 10i (max norm, relative)
        push!(eu, maximum(abs, sol[2].U[:, 1] - ref[2].U[idx, 1]) / maximum(abs, ref[2].U[:, 1]))
    end
    results["SBP $acc"] = (; N, eF, eu)
end

for name in ("FV", "SBP 2", "SBP 4", "SBP 6")
    r = results[name]
    rF = rate(r.N, r.eF)
    println("   $name")
    @printf("     %8s  %10s  %6s", "unknowns", "error F", "rate")
    hasproperty(r, :eu) && @printf("  %10s  %6s", "error u", "rate")
    println()
    ru = hasproperty(r, :eu) ? rate(r.N, r.eu) : nothing
    for i in eachindex(r.N)
        @printf("     %8d  %10.2e  %6s", r.N[i], r.eF[i], i == 1 ? "" : @sprintf("%.2f", rF[i - 1]))
        if ru !== nothing
            @printf("  %10.2e  %6s", r.eu[i], i == 1 ? "" : @sprintf("%.2f", ru[i - 1]))
        end
        println()
    end
end

# -----------------------------------------------------------------------------
# Plot
# -----------------------------------------------------------------------------
if MAKE_PLOTS
    colors = Dict("FV" => "#2a78d6", "SBP 2" => "#eb6834", "SBP 4" => "#1baf7a", "SBP 6" => "#eda100")
    shapes = Dict("FV" => :circle, "SBP 2" => :utriangle, "SBP 4" => :diamond, "SBP 6" => :rect)
    # rate from the last two points clear of the reference's accuracy
    floor_rate = 3ref_accuracy
    last_rate(N, e) = (i = findlast(>(floor_rate), e);
                       i === nothing || i < 2 ? NaN : rate(N[(i - 1):i], e[(i - 1):i])[1])
    ticks = [20, 50, 100, 200, 500, 1000, 2000]
    common = (xscale = :log10, yscale = :log10, xlabel = "unknowns", legend = :bottomleft,
              gridalpha = 0.15, xlims = (15, 3500), ylims = (1e-12, 1),
              xticks = (ticks, string.(ticks)), framestyle = :box)
    p1 = plot(; common..., ylabel = "relative error", title = "data F(s), max over s and entries")
    p2 = plot(; common..., title = "SBP: data (solid) vs solution (dashed)")
    for (p, lab) in ((p1, "reference accuracy"), (p2, ""))
        hline!(p, [ref_accuracy], color = :gray, ls = :dot, lw = 1.5, label = lab)
    end
    for name in ("FV", "SBP 2", "SBP 4", "SBP 6")
        r = results[name]
        plot!(p1, r.N, max.(r.eF, 1e-16), color = colors[name], lw = 2, marker = shapes[name],
              ms = 5, msw = 0, label = @sprintf("%s (rate %.1f)", name, last_rate(r.N, r.eF)))
        name == "FV" && continue
        plot!(p2, r.N, max.(r.eF, 1e-16), color = colors[name], lw = 2, marker = shapes[name],
              ms = 5, msw = 0, label = @sprintf("%s data (%.1f)", name, last_rate(r.N, r.eF)))
        plot!(p2, r.N, r.eu, color = colors[name], lw = 2, ls = :dash, marker = shapes[name],
              ms = 5, msw = 0, label = @sprintf("%s solution (%.1f)", name, last_rate(r.N, r.eu)))
    end
    fig = plot(p1, p2, layout = (1, 2), size = (1150, 470), left_margin = 4Plots.mm,
               bottom_margin = 4Plots.mm)
    savefig(fig, joinpath(@__DIR__, "sbp_vs_fv_1d.png"))
    println("\nSaved sbp_vs_fv_1d.png")
end
