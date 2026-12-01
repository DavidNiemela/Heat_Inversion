# =============================================================================
#  Build the ROM of rom_inversion.jl and inspect the reduced space U:
#  its size, W-orthonormality (UᵀWU = I), whether the loads lie in span(U),
#  and the first basis vectors.
#
#  Run from the repository root:   julia -t auto --project=. exploratory/check_rom_basis.jl
#  or from the REPL:       include("exploratory/check_rom_basis.jl")
# =============================================================================

using LinearAlgebra, Printf, SparseArrays
include(joinpath(@__DIR__, "..", "forward2d.jl"))   # model, heaters, svals, forward_data
include(joinpath(@__DIR__, "..", "rom.jl"))         # build_rom, rom_data

const MAKE_PLOTS = true   # set to false to skip loading Plots
MAKE_PLOTS && using Plots

# ---- 1. Same setup as rom_inversion.jl --------------------------------------------
m = targets_model(4, 1; method = :projection, basis = :lgl, walls = :robin)
L = surface_loads(m)                              # N × 4
b = m.W \ L                                       # the heater profiles, the first snapshots
θ_nom = log.([4.0, 0.6, 2.5])
θ_train = [θ_nom]
for i in 1:3, δ in (-0.3, 0.3)
    push!(θ_train, θ_nom .+ δ .* (1:3 .== i))
end

# ---- 2. Checks on a basis U ----------------------------------------------------------
function check_basis(name, U)
    N, n = size(U)
    println("\n== $name ==")
    @printf("U is %d × %d  (%d training points × %d frequencies, real and imaginary parts)\n",
            N, n, length(θ_train), length(svals))
    G = U' * (m.W * U)                            # should be the identity
    @printf("‖UᵀWU − I‖_max          = %.2e   (W-orthonormal)\n", maximum(abs, G - I))
    Ge = U' * U
    @printf("‖UᵀU − I‖_max           = %.2e   (Euclidean: not expected to be small)\n", maximum(abs, Ge - I))
    P = U * (U' * (m.W * b))                      # W-projection of the loads' profiles onto span(U)
    @printf("‖b − U Uᵀ W b‖ / ‖b‖    = %.2e   (b ∈ span(U): the slide's B = U Br)\n", norm(b - P) / norm(b))
    @printf("cond(U)                 = %.2e\n", cond(U))
    @printf("non-finite entries      = %d\n", count(!isfinite, U))
    return G
end

R = build_rom(m, L, θ_train)                      # tol = 0: every snapshot kept

##
G = check_basis("tol = 0", R.U)

# a truncated basis: the loads always stay
R_tol = build_rom(m, L, θ_train; tol = 1e-8)
check_basis("tol = 1e-8", R_tol.U)

# are the first four columns of U the (normalised) heater profiles, as the QR gives?
U = R.U
println("\nfirst four columns of U against the normalised profiles b_l (W-normalised):")
for l in 1:4
    bl = b[:, l] / sqrt(b[:, l]' * (m.W * b[:, l]))
    @printf("  l = %d:  |uₗᵀ W b̂ₗ| = %.12f\n", l, abs(U[:, l]' * (m.W * bl)))
end

# ---- 2b. The R of the final QR in build_rom (the tol > 0 branch) -----------------------
# Rebuilds Z and repeats rom.jl lines 28-51, to look at R in qr([loads  chosen snapshots]).
const TOL_R = 1e-8
X = [b]
for θ in θ_train, sol in forward_data(L, m.W, m.op(exp.(θ) .- 1))
    push!(X, real(sol.U), imag(sol.U))
end
Z = sqrt(m.W) * reduce(hcat, X)
Z = Z[:, norm.(eachcol(Z)) .> 0]
Z ./= transpose(norm.(eachcol(Z)))
nL = size(L, 2)
QL = Matrix(qr(Z[:, 1:nL]).Q)
S = Z[:, nL+1:end] - QL * (QL' * Z[:, nL+1:end])
Pq = qr(S, ColumnNorm())                                  # pivoted QR of what the loads do not explain
kk = count(abs.(diag(Pq.R)) .> TOL_R)
Rf = qr([Z[:, 1:nL] Z[:, nL .+ Pq.p[1:kk]]]).R            # (nL+kk) × (nL+kk)
R11, R12, R22 = Rf[1:nL, 1:nL], Rf[1:nL, nL+1:end], Rf[nL+1:end, nL+1:end]
println("\n== R of the final QR, tol = $TOL_R:  size $(size(Rf)),  nL = $nL loads + k = $kk snapshots ==")
@printf("upper triangular: max |R_ij|, i > j          = %.2e\n", maximum(abs, tril(Rf, -1)))
@printf("loads block R11 (%d×%d): ‖|R11| − I‖_max      = %.2e   (loads orthogonal ⇒ R11 ≈ ±I)\n",
        nL, nL, maximum(abs, abs.(R11) - I))
@printf("coupling R12: max |entry|                    = %.2e   (load components of the snapshots)\n", maximum(abs, R12))
@printf("R22 (%d×%d) upper triangular, |diag| from %.2e down to %.2e\n", kk, kk, abs(R22[1, 1]), abs(R22[end, end]))
@printf("|diag(R22)| = |diag(R of the pivoted QR)|: max diff = %.2e\n",
        maximum(abs, abs.(diag(R22)) - abs.(diag(Pq.R))[1:kk]))
@printf("R22: largest off-diagonal / diagonal in a row    = %.2e\n",
        maximum(abs(R22[i, j]) / abs(R22[i, i]) for i in 1:kk for j in (i + 1):kk))

# ---- 2c. Data error of the ROM at the training (sample) points -------------------------
# relative error ‖F₁ − F‖ / ‖F‖ of the 4×4 data matrices, at each training point and frequency,
# and at θ_true (not a training point) for comparison
function data_error(Rom, θ)
    fom = forward_data(L, m.W, m.op(exp.(θ) .- 1))
    return [norm(rom_data(Rom, θ, s)[1] - fom[k].F) / norm(fom[k].F) for (k, s) in enumerate(svals)]
end
θ_true = log.(1 .+ c_true)
points = [["train $i" => θ for (i, θ) in enumerate(θ_train)]; ["θ_true" => θ_true]]
for (name, Rom) in (("R (line 43)", R), ("R_tol (tol = 1e-8)", R_tol))
    println("\n== relative data error ‖F₁ − F‖/‖F‖, $name, n = $(size(Rom.U, 2)) ==")
    @printf("%-9s", "")
    for s in svals; @printf("  s = %-9s", string(s)); end
    println()
    for (pname, θ) in points
        e = data_error(Rom, θ)
        @printf("%-9s", pname)
        for ek in e; @printf("  %-13.2e", ek); end
        println()
    end
end

# ---- 3. Plots ------------------------------------------------------------------------
if MAKE_PLOTS
    fig = plot(layout = (2, 4), size = (1300, 650), aspect_ratio = 1, xlim = (0, 1), ylim = (0, 1))
    for (p, k) in enumerate([1, 2, 5, 6, 10, 20, 40, min(80, size(U, 2))])
        scatter!(fig[p], m.x, m.y, zcolor = U[:, k], ms = 2, markerstrokewidth = 0, c = :balance,
                 title = "U[:, $k]", legend = false, colorbar = true)
    end
    savefig(fig, joinpath(@__DIR__, "rom_basis_modes.png"))

    gram = heatmap(log10.(abs.(G - I) .+ 1e-17), yflip = true, c = :viridis, title = "log₁₀ |UᵀWU − I|",
                   size = (600, 520), aspect_ratio = 1)
    savefig(gram, joinpath(@__DIR__, "rom_basis_gram.png"))

    

    # the R of the final QR: log₁₀ |R|, with the load block (first nL rows/columns) marked
    Rp = heatmap(log10.(abs.(Rf) .+ 1e-17), yflip = true, c = :viridis, aspect_ratio = 1, size = (700, 650),
                 title = "log₁₀ |R|  of qr([loads  chosen snapshots])")
    vline!(Rp, [nL + 0.5], color = :white, lw = 1, label = ""); hline!(Rp, [nL + 0.5], color = :white, lw = 1, label = "")
    savefig(Rp, joinpath(@__DIR__, "rom_basis_R.png"))
    display(fig); display(gram); display(Rp)
end
