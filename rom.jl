# =============================================================================
#  Parametric Galerkin ROM (slide 9), shared by rom_inversion.jl and mcmc_inversion.jl.
#
#      FOM:  F(s; c)  = Lᵀ (A(c) + s W)⁻¹ L        N unknowns
#      ROM:  F₁(s; c) = Brᵀ (H(c) + s I)⁻¹ Br      n unknowns
#
#  with A(c) = A₀ + Σᵢ cᵢ Aᵢ,  H(c) = H₀ + Σᵢ cᵢ Hᵢ,  Hᵢ = Uᵀ Aᵢ U,  Br = Uᵀ L.
#  L are the heater loads (the slide's B), W the diagonal mass matrix of the grid.
#  Include forward2d.jl (forward_data, solve_shifted, svals) before this file.
#
#  Error estimate (slides 10–11): the ROM is the first block Lanczos step started with
#  U, so F₁ is a block Gauss rule; the Gauss–Radau extension F̃₂ (node at 0) needs only
#  the residual block, and η(s; c) = ‖F̃₂ - F₁‖₂ estimates ‖F - F₁‖₂ without a FOM
#  solve. Everything is in the W inner product, i.e. in the scaled variables
#  Ã = W^-½ A W^-½, B̃ = W^-½ L, Q = W^½ U, in which F = B̃ᵀ (Ã + sI)⁻¹ B̃ and QᵀQ = I.
#
#  build_rom:   snapshots at fixed training points (rom_inversion.jl, and
#               mcmc_inversion.jl with ROM_BUILD = :training)
#  greedy_rom:  grown until η ≤ τσ on a training set (Algorithm 1 of the writeup)
# =============================================================================

using LinearAlgebra, Printf

"""
    rom_matrices(m, L, U)

The offline data of the ROM with the W-orthonormal basis U (Uᵀ W U = I): the small
matrices Hᵢ = Uᵀ Aᵢ U (i = 0, …, q), Br = Uᵀ L, and for the error estimate the blocks
Tᵢ of the residual: with R̃ᵢ = W^-½ (Aᵢ U - W U Hᵢ), the residual of the basis in the
scaled variables, a thin QR [R̃₀ … R̃_q] = Q̂ [T₀ … T_q]. Online R̃(c) = Σ cᵢ R̃ᵢ =
Q̂ Σ cᵢ Tᵢ, so only the small Σ cᵢ Tᵢ is needed. (Never form Uᵀ A² U - H²: it cancels
catastrophically for accurate ROMs.) Returns `(; U, H0, Hi, Br, T)`.
"""
function rom_matrices(m, L, U)
    sym(H) = (H + H') / 2
    A = [m.A0, m.Ai...]
    H = [sym(U' * (Ak * U)) for Ak in A]
    sqW = sqrt(m.W)
    Rt = reduce(hcat, [sqW \ (A[k] * U - m.W * (U * H[k])) for k in eachindex(A)])   # N × (q+1)n
    Rf = qr(Rt).R                                 # (q+1)n × (q+1)n
    n = size(U, 2)
    T = [Rf[:, (k - 1) * n + 1:k * n] for k in eachindex(A)]
    return (; U, H0 = H[1], Hi = H[2:end], Br = U' * L, T)
end

"""
    rom_snapshots(m, L, θ_train)

The offline FOM solves of `build_rom`: snapshots X = (A(c*) + s W)⁻¹ L at every θ* in
`θ_train` and every s in `svals`, split into real and imaginary parts so that U is real,
with W⁻¹L in front (the slide's condition B = U Br: the loads lie in the span of U).
Returns Z = W^½ X with the zero columns (Im X at real s) dropped and unit columns, so
that every snapshot counts equally in the QR of `build_rom`.
"""
function rom_snapshots(m, L, θ_train)
    X = [m.W \ L]
    for θ in θ_train, sol in forward_data(L, m.W, m.op(exp.(θ) .- 1))
        push!(X, real(sol.U), imag(sol.U))
    end
    Z = sqrt(m.W) * reduce(hcat, X)
    Z = Z[:, norm.(eachcol(Z)) .> 0]
    Z ./= transpose(norm.(eachcol(Z)))
    return Z
end

"""
    build_rom(m, L, θ_train; tol = 0.0, Z = rom_snapshots(m, L, θ_train))

Offline: snapshots X = (A(c*) + s W)⁻¹ L at every training point θ* in `θ_train` and
every frequency in `svals` (one FOM solve each), a W-orthonormal basis U of them and
the small matrices (`rom_matrices`). Returns `(; U, H0, Hi, Br, T)`.

`tol` loosens the ROM: with `tol = 0` every snapshot is kept; with `tol > 0` the
pivoted QR of the snapshots (with the loads projected out) is truncated where
|Rₖₖ| ≤ tol |R₁₁|, so a larger `tol` gives a smaller basis and a less accurate ROM.
"""
function build_rom(m, L, θ_train; tol = 0.0, Z = rom_snapshots(m, L, θ_train))
    # Z: the scaled snapshots (rom_snapshots); pass them in to compress the same
    # snapshots with several tolerances without new FOM solves
    sqW = sqrt(m.W)                               # W is diagonal
    if tol == 0
        Q = Matrix(qr(Z).Q)                       # all snapshots
    else
        # The loads (the first nL columns) always stay, so that B = U Br still holds. The
        # other snapshots are ranked by a pivoted QR of what the loads do not explain: it
        # picks the snapshot worst represented so far, |Rₖₖ| is its unexplained part, and
        # we stop when that is ≤ tol |R₁₁|, relative to the largest unexplained part.
        nL = size(L, 2)
        QL = Matrix(qr(Z[:, 1:nL]).Q)
        S = Z[:, nL+1:end]
        for _ in 1:2                                  # project out the loads twice, for stability
            S -= QL * (QL' * S)                       # (one pass loses orthogonality to rounding)
        end
        P = qr(S, ColumnNorm())
        k = count(abs.(diag(P.R)) .> tol * abs(P.R[1, 1]))
        Q = Matrix(qr([Z[:, 1:nL] Z[:, nL .+ P.p[1:k]]]).Q)   # loads + the k chosen snapshots
    end
    return rom_matrices(m, L, sqW \ Q)            # U = W^-½ Q, N × n
end

"""
    rom_estimate(R, θ; s = svals, a = 0.0)

Online, cost independent of N: for c = e^θ - 1 (and c₀ = 1) and every s in `s`, the
ROM data F₁ = Brᵀ (H + sI)⁻¹ Br, the Gauss–Radau data
    F̃₂ = [Br; 0]ᵀ ([H  Βᵀ; Β  aI + Β (H - aI)⁻¹ Βᵀ] + sI)⁻¹ [Br; 0],
and the error estimate η = ‖F̃₂ - F₁‖₂. Β(c) is the next block of block Lanczos,
R̃(c) = Q̂ Σ cᵢ Tᵢ = (Q̂ Q_c) Β with Σ cᵢ Tᵢ = Q_c Β a small QR. The 2n × 2n matrix has
the eigenvalue a n times (the Radau node): a = 0 as on the slides (then F̃₂ has a pole
at s = 0), or any lower bound of the spectrum of W⁻¹A(c), e.g. min(1, minᵢ e^θᵢ) ·
λ_min(W⁻¹A₀). Both rules are evaluated through the eigendecompositions of the real
symmetric H and H₂, once per θ for all s. Returns `(; F1, F2, η)`, vectors over `s`.
"""
function rom_estimate(R, θ; s = svals, a = 0.0)
    c = [1.0; exp.(θ) .- 1]
    H = R.H0 + sum(c[i + 1] * R.Hi[i] for i in eachindex(R.Hi))
    Tc = sum(c[k] * R.T[k] for k in eachindex(R.T))
    Βc = qr(Tc).R                                 # n × n, Β(c)
    λ1, V1 = eigen(Symmetric(H))
    BV = Βc * V1
    G = a * I + BV * Diagonal(1 ./ (λ1 .- a)) * BV'   # a I + Β (H - aI)⁻¹ Βᵀ: Radau node a
    λ2, V2 = eigen(Symmetric([H Βc'; Βc (G + G') / 2]))
    n = size(H, 1)
    Y1, Y2 = V1' * R.Br, V2[1:n, :]' * R.Br       # the loads in the two eigenbases
    F1 = [transpose(Y1) * (Y1 ./ (λ1 .+ sk)) for sk in s]
    F2 = [transpose(Y2) * (Y2 ./ (λ2 .+ sk)) for sk in s]
    return (; F1, F2, η = [opnorm(F2[k] - F1[k]) for k in eachindex(s)])
end

"""
    greedy_rom(m, L, Ξ, ηtol; maxit = 40, δ = 1e-10, verbose = true)

Algorithm 1 of the writeup, in the scaled variables: grow the ROM until
η(s_ℓ; θ) ≤ ηtol[ℓ] for every θ in the training set Ξ and every frequency s_ℓ in svals.
With a different noise level per frequency the worst point is the largest
η_ℓ / ηtol[ℓ] (with one tolerance for all ℓ, the largest η, as in the text).
  1. U ← B: the orthonormalised loads W^-½ L (they are orthogonal with equal norms, so
     this is W^-½ L / β up to signs); B stays the first block.
  2. Hᵢ, Tᵢ, Br (rom_matrices).
  4. (θ*, ℓ*) = the worst point over Ξ and ℓ (online cost only, threaded over Ξ);
  5. stop if η ≤ ηtol there;
  7. X = (A(c*) + s* W)⁻¹ L, one FOM solve;
  8. S = (I - Q Qᵀ) W^½ [Re X, Im X], twice;
  9. Q ← [Q, rank-revealing QR of S], dropping columns with |Rₖₖ| ≤ δ |R₁₁|;
 10. recompute Hᵢ, Tᵢ, Br.
Returns `(R, history)`; `history` has one entry per iteration with the basis size n,
the worst ratio max η/ηtol, where it occurred (θ, ℓ), and `info = callback(R)` if a
`callback` is given (e.g. the true error on a test set, for a convergence plot).
"""
function greedy_rom(m, L, Ξ, ηtol; maxit = 40, δ = 1e-10, verbose = true, callback = nothing)
    sqW = sqrt(m.W)
    Q = Matrix(qr(sqW \ L).Q)                     # 1: U ← B
    R = rom_matrices(m, L, sqW \ Q)               # 2
    history = []
    verbose && @printf("  %4s  %5s  %12s  %s\n", "step", "n", "max η/τσ", "at k/k0 and s")
    for it in 0:maxit
        ratio, where = zeros(length(Ξ)), zeros(Int, length(Ξ))   # 4: worst point
        Threads.@threads for j in eachindex(Ξ)
            ratio[j], where[j] = findmax(rom_estimate(R, Ξ[j]).η ./ ηtol)
        end
        r, j = findmax(ratio)
        θs, ℓ = Ξ[j], where[j]
        push!(history, (; n = size(Q, 2), ratio = r, θ = θs, ℓ,
                        info = callback === nothing ? nothing : callback(R)))
        verbose && @printf("  %4d  %5d  %12.3e  %s, s = %s\n", it, size(Q, 2), r,
                           join([@sprintf("%.3f", k) for k in exp.(θs)], " "), svals[ℓ])
        r <= 1 && return R, history               # 5
        it == maxit && break
        X = solve_shifted(m.op(exp.(θs) .- 1), m.W, L, svals[ℓ])[1]   # 7
        S = sqW * [real(X) imag(X)]               # 8
        S = S[:, norm.(eachcol(S)) .> 0]          # (Im X = 0 for real s)
        s0 = maximum(norm.(eachcol(S)))
        for _ in 1:2
            S -= Q * (Q' * S)
        end
        P = qr(S, ColumnNorm())                   # 9
        d = abs.(diag(P.R))
        if d[1] <= δ * s0
            @warn "greedy_rom: the snapshot adds nothing new to the basis; stopping"
            return R, history
        end
        Q = [Q Matrix(P.Q)[:, 1:count(d .> δ * d[1])]]
        R = rom_matrices(m, L, sqW \ Q)           # 10
    end
    @warn "greedy_rom: maxit = $maxit reached before η ≤ τσ"
    return R, history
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
