# =============================================================================
#  One SBP block in 1D, used by forward2d.jl and exploratory/sbp_vs_fv_*.jl (and a
#  Legendre–Gauss–Lobatto spectral element in the same form, lgl_block): the
#  second-derivative operator of Mattsson & Nordström (2004), and its variable-
#  coefficient version (Mattsson 2012) further down, in symmetric form,
#      H D2 = -M - e₀ d₀ᵀ + e_N d_Nᵀ,   M = Mᵀ ⪰ 0,
#  and the borrowing constant β (= α h), the largest β with
#      M ⪰ β (d₀d₀ᵀ + d_Nd_Nᵀ),
#  which sets the minimal SAT penalties.
# =============================================================================

using LinearAlgebra
using SparseArrays
using SummationByPartsOperators

# one block on [xl, xr] with n intervals: grid x, norm H (diagonal), M, boundary
# derivatives d₀ and d_N, and β
function sbp_block(acc, xl, xr, n)
    D = derivative_operator(MattssonNordström2004(), derivative_order = 2,
                            accuracy_order = acc, xmin = xl, xmax = xr, N = n + 1)
    H = mass_matrix(D)
    E = Matrix(1.0I, n + 1, n + 1)
    d0 = [derivative_left(D, E[:, i], Val{1}()) for i in 1:(n + 1)]
    dN = [derivative_right(D, E[:, i], Val{1}()) for i in 1:(n + 1)]
    M = -H * Matrix(D) + E[:, end] * dN' - E[:, 1] * d0'
    @assert norm(M - M') <= 1e-10 * norm(M)
    M = (M + M') / 2
    x = collect(SummationByPartsOperators.grid(D))   # Plots also exports `grid`
    return (; x, H = diag(H), M = sparse(M), d0, dN, β = borrowing(M, d0, dN))
end

"""
    lgl_block(p, xl, xr)

One spectral element of degree `p` on [xl, xr] in the form of sbp_block: the
p + 1 Legendre–Gauss–Lobatto nodes, H their quadrature weights, the dense first
derivative D₁ (exact for polynomials of degree p, SBP with H D₁ + D₁ᵀ H = e_N e_Nᵀ - e₀ e₀ᵀ),
M = D₁ᵀ H D₁ and d₀, d_N the first and last rows of D₁, so that
H D₁D₁ = -M - e₀ d₀ᵀ + e_N d_Nᵀ.
"""
function lgl_block(p, xl, xr)
    D = legendre_derivative_operator(xl, xr, p + 1)
    D1, H = Matrix(D), diag(mass_matrix(D))
    M = D1' * Diagonal(H) * D1
    M = (M + M') / 2
    d0, dN = D1[1, :], D1[end, :]
    x = collect(SummationByPartsOperators.grid(D))
    return (; x, H, M = sparse(M), d0, dN, β = borrowing(M, d0, dN))
end

# largest β with M ⪰ β (d₀d₀ᵀ + d_Nd_Nᵀ): 1/β = λ_max(Dᵀ M⁺ D), D = [d₀ d_N].
# d₀ and d_N annihilate constants, the null space of M, so M⁺D = (M + 11ᵀ)⁻¹D.
function borrowing(M, d0, dN)
    Dd = [d0 dN]
    return 1 / eigmax(Symmetric(Dd' * ((Matrix(M) + ones(size(M))) \ Dd)))
end

"""
    sbp_varcoef_block(acc, xl, xr, n)

One block with the variable-coefficient operators of Mattsson (2012),
    H D2^(b) = -M^(b) - b₀ e₀ d₀ᵀ + b_N e_N d_Nᵀ,
where M^(b) is symmetric, positive semidefinite for b ≥ 0 and linear in b, and
H, d₀, d_N and the grid are those of Mattsson & Nordström (2004). Returns the
grid `x`, `H` (diagonal), `d0`, `dN`, `M1` = M^(1), its borrowing `β` and
`M(b)`, the sparse M^(b) for a coefficient vector b on the grid.
"""
function sbp_varcoef_block(acc, xl, xr, n)
    c = sbp_block(acc, xl, xr, n)
    D = var_coef_derivative_operator(Mattsson2012(), 2, acc, xl, xr, n + 1, one)
    H = mass_matrix(D)
    @assert diag(H) ≈ c.H && collect(SummationByPartsOperators.grid(D)) ≈ c.x
    e0, eN = [1.0; zeros(n)], [zeros(n); 1.0]
    function M(b)
        D.b .= b
        Mb = -H * Matrix(D) - b[1] * e0 * c.d0' + b[end] * eN * c.dN'
        @assert norm(Mb - Mb') <= 1e-10 * norm(Mb)
        Mb = (Mb + Mb') / 2
        return droptol!(sparse(Mb), 1e-14 * maximum(abs, Mb))
    end
    M1 = M(ones(n + 1))
    return (; x = c.x, H = c.H, d0 = c.d0, dN = c.dN, M1, β = borrowing(M1, c.d0, c.dN), M)
end
