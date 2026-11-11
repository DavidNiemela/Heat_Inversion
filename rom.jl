# =============================================================================
#  Parametric Galerkin ROM (slide 9), shared by rom_inversion.jl and mcmc_inversion.jl.
#
#      FOM:  F(s; c)  = Lᵀ (A(c) + s W)⁻¹ L        N unknowns
#      ROM:  F₁(s; c) = Brᵀ (H(c) + s I)⁻¹ Br      n unknowns
#
#  with A(c) = A₀ + Σᵢ cᵢ Aᵢ,  H(c) = H₀ + Σᵢ cᵢ Hᵢ,  Hᵢ = Uᵀ Aᵢ U,  Br = Uᵀ L.
#  L are the heater loads (the slide's B), W the diagonal mass matrix of the grid.
#  Include forward2d.jl (forward_data, svals) before this file.
# =============================================================================

using LinearAlgebra

"""
    build_rom(m, L, θ_train; tol = 0.0)

Offline: snapshots X = (A(c*) + s W)⁻¹ L at every training point θ* in `θ_train` and
every frequency in `svals` (one FOM solve each), a W-orthonormal basis U of them and
the small matrices. Returns `(; U, H0, Hi, Br)`.

`tol` loosens the ROM: with `tol = 0` every snapshot is kept; with `tol > 0` only as
many as needed to represent every snapshot to relative accuracy `tol` (in the W-norm),
so a larger `tol` gives a smaller basis and a less accurate ROM.
"""
function build_rom(m, L, θ_train; tol = 0.0)
    # Snapshots, split into real and imaginary parts so that U is real. W⁻¹L goes in
    # too: it is the slide's condition B = U Br (the loads lie in the span of U).
    X = [m.W \ L]
    for θ in θ_train, sol in forward_data(L, m.W, m.op(exp.(θ) .- 1))
        push!(X, real(sol.U), imag(sol.U))
    end

    # W-orthonormal basis, Uᵀ W U = I, so that Uᵀ (A + sW) U = H + sI as on the slide:
    # orthonormalise W^½ X by a QR
    sqW = sqrt(m.W)                               # W is diagonal
    Z = sqW * reduce(hcat, X)
    Z = Z[:, norm.(eachcol(Z)) .> 0]              # drop the zero imaginary parts (real s)
    Z ./= transpose(norm.(eachcol(Z)))            # unit columns: every snapshot counts equally
    if tol == 0
        Q = Matrix(qr(Z).Q)                       # all snapshots
    else
        # The loads (the first nL columns) always stay, so that B = U Br still holds. The
        # other snapshots are ranked by a pivoted QR of what the loads do not explain: it
        # picks the snapshot worst represented so far, |Rₖₖ| is its unexplained part, and
        # we stop when that is ≤ tol, i.e. when every snapshot is represented to accuracy tol.
        nL = size(L, 2)
        QL = Matrix(qr(Z[:, 1:nL]).Q)
        S = Z[:, nL+1:end] - QL * (QL' * Z[:, nL+1:end])
        P = qr(S, ColumnNorm())
        k = count(abs.(diag(P.R)) .> tol)
        Q = Matrix(qr([Z[:, 1:nL] Z[:, nL .+ P.p[1:k]]]).Q)   # loads + the k chosen snapshots
    end
    U = sqW \ Q                                   # N × n

    # the small matrices Hᵢ = Uᵀ Aᵢ U (all n × n) and the reduced loads Br = Uᵀ L (n × 4)
    return (; U, H0 = U' * m.A0 * U, Hi = [U' * Ai * U for Ai in m.Ai], Br = U' * L)
end

"""
    rom_data(R, θ, s)

Online, cost independent of N: Y = (H(c) + sI)⁻¹ Br, F₁ = Brᵀ Y and ∂F₁/∂cᵢ = -Yᵀ Hᵢ Y
(H is symmetric, so the adjoint states are the forward states Y, as in the FOM).
Returns `(F₁, [∂F₁/∂c₁, ∂F₁/∂c₂, ∂F₁/∂c₃])`, with c = e^θ - 1.
"""
function rom_data(R, θ, s)
    cθ = exp.(θ) .- 1
    H = R.H0 + sum(cθ[i] * R.Hi[i] for i in eachindex(cθ))
    Y = (H + s * I) \ R.Br
    return transpose(R.Br) * Y, [-transpose(Y) * R.Hi[i] * Y for i in eachindex(cθ)]
end
